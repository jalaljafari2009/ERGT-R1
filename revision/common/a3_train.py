"""A3 training for ERGT and its kernel variants (revision pipeline).

The recipe is that of `review_controls/colab_a3_pilot.py` (`--recipe paper`,
physical batch 8, AdamW 2.5e-3, 1800 steps, field and boundary floors 0.5,
suffix policy uniform0_32, zero-recall check at step 900), re-using that
module's loss, probe and augmentation functions. Two options are added: a
learning-rate schedule for the last part of training (`--lr-schedule`) and the
transport kernel or world design (`--variant`).

Only the train split of the given seed is opened.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from .paths import REPO, setup_imports
from . import registry

setup_imports()

from review_controls import a3_dataset  # noqa: E402
from review_controls.a3_training_input import convert_row, fit_train_only_tokenizer  # noqa: E402
from review_controls.colab_a3_pilot import (  # noqa: E402
    append_probe_csv, fixed_probe_cohorts, loss_parts, reconcile_histories,
    teacher_weight_at, training_suffix)
from review_controls.paper_recipe_support import accumulated_backward, record_zero_recall_abort  # noqa: E402
from ergt_reviewer.matched_data import RawTokenInputContract  # noqa: E402
from ergt_reviewer.native_solver import ERGT43Config  # noqa: E402

from .kernels import VARIANTS, build_model, parameter_count  # noqa: E402

SCHEDULES = ("constant", "cosine_tail", "step_tail")
FLOOR = 0.5
SUFFIX_POLICY = "uniform0_32"
BATCH = 8
LEGACY_BATCH_FIELD = 2          # field kept so that review_controls evaluation scripts accept the checkpoint


def lr_multiplier(schedule: str, step: int, total: int) -> float:
    """constant: 1. cosine_tail: 1 for the first half, cosine to 0.1 at the end.
    step_tail: 1 for the first three quarters, then 0.1."""
    if schedule == "constant":
        return 1.0
    if schedule == "cosine_tail":
        start = total // 2
        if step <= start:
            return 1.0
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - start) / (total - start)))
    if schedule == "step_tail":
        return 1.0 if step <= (3 * total) // 4 else 0.1
    raise ValueError(f"unknown schedule {schedule}")


def make_config(tokenizer) -> ERGT43Config:
    return ERGT43Config(vocab_size=tokenizer.vocab_size, max_tokens=768,
                        raw_input_contract=RawTokenInputContract.from_tokenizer(tokenizer), max_hops=40)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=a3_dataset.STUDY_SEEDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="ergt")
    parser.add_argument("--lr-schedule", choices=SCHEDULES, default="constant")
    parser.add_argument("--phase", default="")
    parser.add_argument("--experiment", default="")
    parser.add_argument("--recipe", default="")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--probe-size", type=int, default=64)
    parser.add_argument("--probe-every", type=int, default=150)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="Pipeline test only: any step count, not eligible for evaluation, no protocol check")
    args = parser.parse_args()
    if not args.smoke:
        if args.steps != 1800 or args.probe_size != 64:
            parser.error("the reported models use 1800 steps and 64-row probes; use --smoke for shorter test runs")
    abort_step = 900 if args.steps > 900 else 0
    out = args.out if args.out.is_absolute() else REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, log_path, probe_csv = out / "checkpoint.pt", out / "losses.jsonl", out / "probe_history.csv"

    paper = json.loads((REPO / "configs/ergt_training_configuration.json").read_text(encoding="utf-8"))
    base_lr = float(paper["native_learning_rate"])
    if int(paper["batch_size"]) != BATCH:
        raise ValueError("paper configuration no longer describes batch 8")
    contract = dict(recipe="paper", teacher_policy="pilot_taper", learning_rate=base_lr,
                    accumulation_steps=1, effective_batch_size=BATCH,
                    abort_if_recall_zero_at_step=abort_step,
                    lr_schedule=args.lr_schedule, variant=args.variant)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rows = a3_dataset.load_split("train", purpose="training", seed=args.seed)
    train_hash = hashlib.sha256((a3_dataset.HERE / f"a3_seeds/seed_{args.seed}/train.jsonl").read_bytes()).hexdigest()
    master_hash = (a3_dataset.HERE / "MASTER_HASH.txt").read_text(encoding="utf-8").strip()
    tokenizer = fit_train_only_tokenizer(args.seed)
    examples = [convert_row(row, add_distractors=True) for row in rows]
    canonical = {example.example_id: example for example in (convert_row(row) for row in rows)}
    pools = {False: [x for x in examples if not x.base.metadata["bypass"]],
             True: [x for x in examples if x.base.metadata["bypass"]]}
    cohorts = fixed_probe_cohorts(examples, args.probe_size, seed=args.seed)
    probe_ids = {name: [x.example_id for x in cohort] for name, cohort in cohorts.items()}
    model = build_model(make_config(tokenizer), args.variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    rng, suffix_rng = random.Random(args.seed), random.Random(args.seed)
    suffix_counts = [0] * 33
    floors = dict(boundary_teacher_floor=FLOOR, field_teacher_floor=FLOOR, role_floor=0.0)
    start = 0
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if state["recipe_contract"] != contract or state["seed"] != args.seed:
            raise ValueError("checkpoint belongs to a different recipe, variant or seed")
        if state.get("early_aborted"):
            raise ValueError("an aborted run cannot be resumed")
        if (state["master_hash"], state["train_hash"]) != (master_hash, train_hash):
            raise ValueError("checkpoint data fingerprint mismatch")
        if state["token_to_id"] != dict(tokenizer.token_to_id) or state["probe_ids"] != probe_ids:
            raise ValueError("checkpoint tokenizer or probe mismatch")
        if state["planned_steps"] != args.steps:
            raise ValueError("checkpoint was planned for a different number of steps")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["python_rng"])
        suffix_rng.setstate(state["suffix_rng"])
        suffix_counts = state["suffix_counts"]
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start = int(state["step"])
        reconcile_histories(log_path, probe_csv, start)
    elif checkpoint.exists() or log_path.exists() or probe_csv.exists():
        raise FileExistsError(f"{out} already has training output; pass --resume or use a new directory")

    registry.update_run(out, kind="ergt_train", phase=args.phase, experiment=args.experiment,
                        variant=args.variant, recipe=args.recipe or args.lr_schedule,
                        lr_schedule=args.lr_schedule, seed=args.seed, steps=args.steps,
                        status="running", eligible=False, smoke=bool(args.smoke),
                        parameters=parameter_count(model), code_commit=registry.git_commit(),
                        started_utc=registry.now(), splits_read=["train"], **registry.environment())
    if start == 0:
        initial = append_probe_csv(probe_csv, 0, cohorts, model, tokenizer, device,
                                   teacher_weight=1.0, answer_weight=1.0, **floors)
        (out / "initial_probe.json").write_text(json.dumps(initial, indent=2) + "\n", encoding="utf-8")

    aborted = None
    for step in range(start + 1, args.steps + 1):
        model.train()
        teacher = teacher_weight_at(step, args.steps)
        multiplier = lr_multiplier(args.lr_schedule, step, args.steps)
        for group in optimizer.param_groups:
            group["lr"] = base_lr * multiplier
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        begin = time.perf_counter()
        sampled = tuple(rng.sample(pools[bool(step % 2)], BATCH))
        augmented = [training_suffix(canonical[x.example_id], SUFFIX_POLICY, suffix_rng, tokenizer)
                     for x in sampled]
        group_examples = tuple(x for x, _ in augmented)
        lengths = [length for _, length in augmented]
        for length in lengths:
            suffix_counts[length] += 1

        def micro_loss(group):
            loss, parts, _outputs, _batch = loss_parts(model, group, tokenizer, device,
                                                       teacher_weight=teacher, answer_weight=1.0, **floors)
            return loss, parts

        optimizer.zero_grad(set_to_none=True)
        mean_parts = accumulated_backward([group_examples], micro_loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        record = {"step": step, "seed": args.seed, "bypass_batch": bool(step % 2),
                  "suffix_lengths": lengths, "teacher_weight": teacher,
                  "learning_rate": base_lr * multiplier,
                  "effective_step_seconds": time.perf_counter() - begin, "losses": mean_parts}
        probed = step == args.steps or step % args.probe_every == 0 or step == abort_step
        if probed:
            record["fixed_train_probes"] = append_probe_csv(
                probe_csv, step, cohorts, model, tokenizer, device,
                teacher_weight=teacher, answer_weight=1.0, **floors)
        aborted = record_zero_recall_abort(out, step=step, target_step=abort_step,
                                           probes=record.get("fixed_train_probes", {}), seed=args.seed)
        record["early_abort"] = aborted
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        if aborted or probed or step % args.checkpoint_every == 0:
            state = {"seed": args.seed, "step": step, "planned_steps": args.steps,
                     "master_hash": master_hash, "train_hash": train_hash,
                     "recipe_contract": contract, "variant": args.variant,
                     "lr_schedule": args.lr_schedule, "early_aborted": bool(aborted),
                     "evaluation_eligible": step == args.steps and not aborted and not args.smoke,
                     "micro_batch_size": BATCH, "batch_size": LEGACY_BATCH_FIELD,
                     "token_to_id": dict(tokenizer.token_to_id), "probe_ids": probe_ids,
                     "suffix_policy": SUFFIX_POLICY, "suffix_rng": suffix_rng.getstate(),
                     "suffix_counts": suffix_counts, "boundary_teacher_floor": FLOOR,
                     "field_teacher_floor": FLOOR, "role_floor": 0.0,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "python_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(state, temporary)
            os.replace(temporary, checkpoint)
        if step % 50 == 0 or step == args.steps:
            print(f"[{args.variant}/{args.lr_schedule}/seed {args.seed}] step {step}/{args.steps} "
                  f"loss {mean_parts.get('total_loss', float('nan')):.4f} lr {base_lr * multiplier:.2e}",
                  flush=True)
        if aborted:
            break

    with probe_csv.open("r", encoding="utf-8", newline="") as handle:
        final_probe = [row for row in csv.DictReader(handle) if int(row["step"]) == args.steps]
    registry.update_run(out, status="aborted_zero_recall" if aborted else "complete",
                        eligible=not aborted and not args.smoke, finished_utc=registry.now(),
                        checkpoint_sha256=registry.sha256(checkpoint),
                        final_train_probe={row["cohort"]: {"accuracy": float(row["accuracy"]),
                                                           "abstain_rate": float(row["abstain_rate"])}
                                           for row in final_probe})
    print(f"finished: {out}", flush=True)


if __name__ == "__main__":
    main()
