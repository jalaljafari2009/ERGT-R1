"""A3 ERGT pilot for Colab: 1,800 steps by default, one seed, resumable.

Example in a Colab checkout: python -m review_controls.colab_a3_pilot --out /content/drive/MyDrive/a3_pilot
Only the train split is opened. This script is a training diagnostic; the
training used for the reported models is `revision/common/a3_train.py`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch

from .seed_config import add_seed_argument, validate_seed
from .paper_recipe_support import accumulated_backward, record_zero_recall_abort, timing_summary, paper_accumulation
from .role_supervision_floor import apply_role_floor, role_coefficient, validate_role_resume
from . import a3_dataset
from .event_readiness_metrics import event_readiness_rows
from .field_supervision_floor import (apply_field_floor, validate_field_resume, coefficients,
    probe_field_counts, finalize_counts, COUNTS, METRICS, COEFFICIENT_FIELDS)
from .a3_training_input import convert_row, fit_train_only_tokenizer
from ergt_reviewer.matched_data import RawTokenInputContract, collate_matched_topology_examples
from ergt_reviewer.fair_data_v9 import append_training_distractors
from ergt_reviewer.native_solver import (
    ERGT43Config, NativeGeometricBoundaryModel, native_geometric_training_loss,
    hard_solutions_from_outputs,
)

PROBE_COMPONENTS = (
    "relation_loss", "event_relation_loss", "event_source_loss", "event_target_loss",
    "endpoint_loss", "role_post_source_loss", "role_post_candidate_loss", "role_objective_delta_loss",
    "physical_action_loss", "physical_effective_action_loss",
    "physical_transmission_loss", "physical_boundary_deficit_loss",
    "event_chain_binding_loss", "multiscale_chain_support_loss",
    "boundary_loss", "boundary_token_loss",
    "boundary_supervision_extra_loss", "field_supervision_extra_loss",
    "registered_measurement_margin_loss",
)
BOUNDARY_PROBE_FIELDS = tuple(
    f"boundary_{side}_state_{state}_{metric}"
    for side in ("a", "b") for state in range(3)
    for metric in ("n", "correct", "accuracy")
)
PROBE_FIELDS = (
    "step", "cohort", "n", "teacher_weight", "boundary_teacher_floor",
    "boundary_loss_coefficient", "field_teacher_floor", "role_floor", "role_ce_coefficient", *COEFFICIENT_FIELDS,
    *METRICS, "accuracy", "abstain_rate",
    "answer_loss", "total_loss", "program_event_recall", *PROBE_COMPONENTS, *BOUNDARY_PROBE_FIELDS,
)


def boundary_probe_metrics(counts, correct):
    return {f"boundary_{side}_state_{state}_{metric}": value
            for index, side in enumerate(("a", "b")) for state in range(3)
            for metric, value in (
                ("n", counts[index][state]), ("correct", correct[index][state]),
                ("accuracy", correct[index][state] / counts[index][state]
                 if counts[index][state] else None))}


def teacher_weight_at(step: int, total_steps: int) -> float:
    """Full teacher for 300 steps, then linearly taper to zero at the end."""
    if step <= 300 or total_steps <= 300:
        return 1.0
    return max(0.0, (total_steps - step) / (total_steps - 300))


def fixed_probe_cohorts(examples, size: int = 64, *, seed):
    """Deterministic train-only probes, balanced across 16 strata per cohort."""
    validate_seed(seed)
    if size < 1:
        raise ValueError("probe size must be positive")
    cohorts = {"supported_bypass_0": [], "supported_bypass_1": [], "unsupported_mixed": []}
    for example in examples:
        meta = example.base.metadata
        if example.answer_id == 2:
            cohorts["unsupported_mixed"].append(example)
        elif meta["bypass"]:
            cohorts["supported_bypass_1"].append(example)
        else:
            cohorts["supported_bypass_0"].append(example)
    selected = {}
    for cohort, population in cohorts.items():
        strata = {}
        for example in population:
            meta = example.base.metadata
            mechanism = meta["scenario"] if cohort == "unsupported_mixed" else meta["scenario"]
            strata.setdefault((mechanism, meta["hops"]), []).append(example)
        if len(strata) != 16:
            raise ValueError(f"expected 16 train strata for {cohort}, found {len(strata)}")
        keys = sorted(strata)
        for key in keys:
            strata[key].sort(key=lambda item: item.example_id)
            random.Random(f"{seed}:{cohort}:{key}").shuffle(strata[key])
        ordered = []
        for index in range(max(map(len, strata.values()))):
            ordered.extend(strata[key][index] for key in keys if index < len(strata[key]))
        if len(ordered) < size:
            raise ValueError(f"only {len(ordered)} rows available for {cohort}")
        selected[cohort] = tuple(ordered[:size])
    return selected


def apply_boundary_floor(loss, parts, teacher_weight, boundary_teacher_floor):
    """Raise only the two direct boundary CE coefficients above teacher/6."""
    if not 0 <= boundary_teacher_floor <= 1:
        raise ValueError("boundary teacher floor must be in [0, 1]")
    extra_coefficient = max(0.0, boundary_teacher_floor - teacher_weight) / 6.0
    extra = extra_coefficient * (parts["boundary_loss"] + parts["boundary_token_loss"])
    total = loss + extra if extra_coefficient else loss
    return total, {**parts, "total_loss": total, "boundary_supervision_extra_loss": extra}


def validate_boundary_resume(state, boundary_teacher_floor):
    if float(state.get("boundary_teacher_floor", 0.0)) != boundary_teacher_floor:
        raise ValueError("checkpoint boundary teacher floor mismatch; use a new run directory")


def loss_parts(model, examples, tokenizer, device, *, teacher_weight: float,
               boundary_teacher_floor: float = 0.0, field_teacher_floor: float = 0.0, role_floor: float = 0.0, answer_weight: float = 1.0):
    batch = collate_matched_topology_examples(examples, tokenizer).to(device)
    outputs = model(**batch.model_inputs())
    loss, parts = native_geometric_training_loss(
        outputs, batch, config=model.config, teacher_weight=teacher_weight, answer_weight=answer_weight,
    )
    loss, parts = apply_boundary_floor(loss, parts, teacher_weight, boundary_teacher_floor)
    loss, parts = apply_field_floor(loss, parts, teacher_weight, field_teacher_floor)
    loss, parts = apply_role_floor(loss, parts, outputs, batch.base.supervision, teacher_weight, role_floor)
    return loss, parts, outputs, batch


def probe(model, examples, tokenizer, device, *, teacher_weight: float, batch_size: int = 4,
          boundary_teacher_floor: float = 0.0, field_teacher_floor: float = 0.0, role_floor: float = 0.0, answer_weight: float = 1.0):
    model.eval()
    with torch.no_grad():
        sums = {name: 0.0 for name in ("total_loss", "answer_loss", *PROBE_COMPONENTS)}
        correct = abstained = 0
        recall_sum = 0.0
        field_counts = dict.fromkeys(COUNTS, 0)
        boundary_n = [[0] * 3 for _ in range(2)]
        boundary_correct = [[0] * 3 for _ in range(2)]
        for offset in range(0, len(examples), batch_size):
            group = examples[offset:offset + batch_size]
            loss, parts, outputs, _batch = loss_parts(
                model, group, tokenizer, device, teacher_weight=teacher_weight,
                boundary_teacher_floor=boundary_teacher_floor, field_teacher_floor=field_teacher_floor, role_floor=role_floor, answer_weight=answer_weight,
            )
            counts = probe_field_counts(outputs, _batch, group, model.config.eps)
            for key, value in counts.items():
                field_counts[key] += value
            native, _generic = hard_solutions_from_outputs(outputs, model.config)
            recall_sum += sum(row["program_event_recall"] for row in event_readiness_rows(outputs, _batch, model.config))
            predictions = native.answer_ids.tolist()
            boundary_predictions = outputs["boundary_logits"].argmax(-1).tolist()
            for predicted, example in zip(boundary_predictions, group):
                for side, gold in enumerate(example.base.boundary_labels):
                    boundary_n[side][gold] += 1
                    boundary_correct[side][gold] += predicted[side] == gold
            correct += sum(int(prediction == example.answer_id)
                           for prediction, example in zip(predictions, group))
            abstained += sum(int(prediction == 2) for prediction in predictions)
            sums["total_loss"] += float(loss) * len(group)
            for name in ("answer_loss", *PROBE_COMPONENTS):
                value = ((parts["event_source_loss"] + parts["event_target_loss"]) / 2
                         if name == "endpoint_loss" else parts[name])
                sums[name] += float(value) * len(group)
    n = len(examples)
    return {"n": n, "accuracy": correct / n, "abstain_rate": abstained / n,
            "program_event_recall": recall_sum / n, **finalize_counts(field_counts),
            **boundary_probe_metrics(boundary_n, boundary_correct),
            **{name: value / n for name, value in sums.items()}}


def append_probe_csv(path: Path, step: int, cohorts, model, tokenizer, device,
                     teacher_weight: float, boundary_teacher_floor: float = 0.0, field_teacher_floor: float = 0.0, role_floor: float = 0.0, answer_weight: float = 1.0):
    # Old runs have no per-class probe metrics. Preserve their observations,
    # leaving newly added historical cells blank rather than inventing values.
    if path.exists() and path.stat().st_size:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = tuple(reader.fieldnames or ())
            old_rows = list(reader)
        if columns != PROBE_FIELDS:
            if not set(columns).issubset(PROBE_FIELDS):
                raise ValueError("unrecognized probe CSV schema")
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=PROBE_FIELDS)
                writer.writeheader()
                writer.writerows(old_rows)
    rows = []
    for name, examples in cohorts.items():
        metrics = probe(model, examples, tokenizer, device, teacher_weight=teacher_weight,
                        boundary_teacher_floor=boundary_teacher_floor, field_teacher_floor=field_teacher_floor, role_floor=role_floor, answer_weight=answer_weight)
        rows.append({"step": step, "cohort": name, "teacher_weight": teacher_weight,
                     "boundary_teacher_floor": boundary_teacher_floor,
                     "role_floor": role_floor, "role_ce_coefficient": role_coefficient(teacher_weight, role_floor) if role_floor else 0.,
                     "field_teacher_floor": field_teacher_floor, **coefficients(teacher_weight, field_teacher_floor),
                     "boundary_loss_coefficient": max(teacher_weight, boundary_teacher_floor) / 6,
                     **metrics})
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROBE_FIELDS)
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)
    return {row["cohort"]: {key: row[key] for key in PROBE_FIELDS if key not in ("step", "cohort")}
            for row in rows}


def reconcile_histories(log_path: Path, csv_path: Path, checkpoint_step: int):
    """Drop writes made after the last durable checkpoint before resuming."""
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines if int(json.loads(line)["step"]) <= checkpoint_step]
        if len(kept) != len(lines):
            log_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        kept = [row for row in rows if int(row["step"]) <= checkpoint_step]
        if len(kept) != len(rows):
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=PROBE_FIELDS)
                writer.writeheader()
                writer.writerows(kept)


def training_suffix(example, policy, rng, tokenizer):
    """Augment a canonical training row; separate RNG preserves row sampling."""
    if example.base.split != "train":
        raise ValueError("training suffix policy is train-only")
    if policy not in ("fixed16", "uniform0_32"):
        raise ValueError("unknown suffix policy")
    length = 16 if policy == "fixed16" else rng.randrange(33)
    result = append_training_distractors((example,), length)[0]
    if len(result.tokens) > 760:
        raise ValueError("training suffix exceeds 760 tokens")
    if any(token not in tokenizer.token_to_id for token in result.tokens[len(example.tokens):]):
        raise ValueError("suffix token absent from train tokenizer")
    return result, length


def validate_suffix_resume(state, policy):
    if state.get("suffix_policy", "fixed16") != policy:
        raise ValueError("checkpoint suffix policy mismatch; use a new run directory")
    if policy == "uniform0_32" and "suffix_rng" not in state:
        raise ValueError("checkpoint missing suffix RNG state")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_seed_argument(parser)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--probe-every", type=int, default=150)
    parser.add_argument("--probe-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--suffix-policy", choices=("fixed16", "uniform0_32"), default="fixed16")
    parser.add_argument("--boundary-teacher-floor", type=float, default=0.0,
                        help="Floor for boundary CE supervision only; 0 preserves the original objective")
    parser.add_argument("--field-teacher-floor", type=float, default=0.0,
                        help="Floor for event relation, local/effective action and measurement margin only")
    parser.add_argument("--role-floor", type=float, default=0.,
                        help="Actual minimum CE multiplier per source/A/B on post-gate logits; 0 disables")
    parser.add_argument("--recipe", choices=("pilot", "paper"), default="pilot")
    parser.add_argument("--micro-batch-size", type=int, default=2, help="Paper recipe: physical batch, divisor of effective batch 8")
    parser.add_argument("--timing-steps", type=int, default=0, help="Fresh timing run: pause at N updates; average steps 3..N; planned steps unchanged")
    parser.add_argument("--timing-only", action="store_true",
                        help="Run the first two updates, save a resumable checkpoint and timing, then stop; keep --steps 1800")
    parser.add_argument("--abort-if-recall-zero-at-step", type=int, default=None)
    args = parser.parse_args()
    if args.timing_steps and (args.timing_only or args.resume or not 3 <= args.timing_steps < args.steps):
        parser.error("timing-steps requires a fresh run, 3 <= N < planned steps, and no timing-only")
    if args.recipe != "paper" and args.micro_batch_size != 2:
        parser.error("micro-batch-size is only configurable for paper recipe")
    if args.timing_only and (args.resume or args.steps <= 2):
        parser.error("timing-only requires a fresh run with planned steps > 2; continue without this flag using --resume")
    if args.abort_if_recall_zero_at_step is None:
        args.abort_if_recall_zero_at_step = 900 if args.recipe == "paper" else 0
    if args.recipe == "paper" and args.abort_if_recall_zero_at_step != 900:
        parser.error("The paper optimization recipe requires the step-900 abort check")
    if args.recipe == "paper" and (args.role_floor != 0 or args.field_teacher_floor != .5 or args.boundary_teacher_floor != .5 or args.suffix_policy != "uniform0_32" or args.steps != 1800 or args.batch_size != 2):
        parser.error("paper adaptation requires role floor OFF, field/boundary .5, uniform0_32, 1800 steps, legacy --batch-size 2; use --micro-batch-size to choose physical batch")
    if not 0 <= args.abort_if_recall_zero_at_step < args.steps:
        parser.error("abort step must be 0 (disabled) or strictly before final step")
    paper_config = json.loads((Path(__file__).resolve().parents[1] / "configs/ergt_training_configuration.json").read_text()) if args.recipe == "paper" else {}
    learning_rate = float(paper_config["native_learning_rate"]) if paper_config else 3e-4
    micro_batch_size = args.micro_batch_size if paper_config else args.batch_size
    accumulation_steps = paper_accumulation(micro_batch_size) if paper_config else 1
    if paper_config and int(paper_config["batch_size"]) != 8:
        raise ValueError("Paper configuration no longer describes effective batch 8")
    def controls(step):
        return teacher_weight_at(step,args.steps), 1.
    recipe_contract = dict(recipe=args.recipe, teacher_policy="pilot_taper",
                           learning_rate=learning_rate, accumulation_steps=accumulation_steps,
                           effective_batch_size=micro_batch_size*accumulation_steps,
                           abort_if_recall_zero_at_step=args.abort_if_recall_zero_at_step)

    if not 0 <= args.role_floor <= 1:
        raise ValueError("role floor must be in [0, 1]")
    if not 0 <= args.field_teacher_floor <= 1:
        raise ValueError("field teacher floor must be in [0, 1]")
    if args.out is None:
        args.out = Path(f"review_controls/pilot_runs/seed_{args.seed}")
    if args.suffix_policy == "uniform0_32" and (
        args.boundary_teacher_floor != 0.5 or args.steps != 1800 or args.batch_size != 2
    ):
        raise ValueError("uniform0_32 comparison requires --boundary-teacher-floor 0.5 --steps 1800 --batch-size 2")
    if not 0 <= args.boundary_teacher_floor <= 1:
        raise ValueError("boundary teacher floor must be in [0, 1]")
    if args.steps < 1 or args.probe_size < 1 or args.batch_size < 1:
        raise ValueError("steps, probe size and batch size must be positive")
    if args.probe_every < 1 or args.checkpoint_every < 1:
        raise ValueError("probe and checkpoint intervals must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rows = a3_dataset.load_split("train", purpose="training", seed=args.seed)
    train_hash = hashlib.sha256((a3_dataset.HERE / f"a3_seeds/seed_{args.seed}/train.jsonl").read_bytes()).hexdigest()
    master_hash = (a3_dataset.HERE / "MASTER_HASH.txt").read_text(encoding="utf-8").strip()
    tokenizer = fit_train_only_tokenizer(args.seed)
    examples = [convert_row(row, add_distractors=True) for row in rows]
    canonical = {example.example_id: example for example in (convert_row(row) for row in rows)}
    train = [example for example in examples if not example.base.metadata["bypass"]]
    bypass = [example for example in examples if example.base.metadata["bypass"]]
    cohorts = fixed_probe_cohorts(examples, args.probe_size, seed=args.seed)
    probe_ids = {name: [example.example_id for example in cohort]
                 for name, cohort in cohorts.items()}
    config = ERGT43Config(
        vocab_size=tokenizer.vocab_size, max_tokens=768,
        raw_input_contract=RawTokenInputContract.from_tokenizer(tokenizer),
        max_hops=40,
    )
    model = NativeGeometricBoundaryModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    rng = random.Random(args.seed)
    suffix_rng = random.Random(args.seed)
    suffix_counts = [0] * 33
    checkpoint = args.out / "checkpoint.pt"
    log_path = args.out / "losses.jsonl"
    probe_csv = args.out / "probe_history.csv"
    start = 0
    if args.resume:
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        saved_contract = state.get("recipe_contract")
        if saved_contract is None:
            if args.recipe != "pilot" or args.abort_if_recall_zero_at_step:
                raise ValueError("Legacy checkpoint cannot resume with a new recipe/abort rule")
        elif saved_contract != recipe_contract:
            raise ValueError("Checkpoint recipe/abort contract mismatch")
        if state.get("early_aborted", False):
            raise ValueError("Early-aborted run cannot resume as a final run")
        validate_boundary_resume(state, args.boundary_teacher_floor)
        validate_field_resume(state, args.field_teacher_floor)
        validate_role_resume(state, args.role_floor)
        validate_suffix_resume(state, args.suffix_policy)
        if "suffix_rng" in state:
            suffix_rng.setstate(state["suffix_rng"])
        suffix_counts = state.get("suffix_counts", [0] * 33)
        if state["seed"] != args.seed or state["master_hash"] != master_hash or state["train_hash"] != train_hash:
            raise ValueError("checkpoint data/seed fingerprint mismatch")
        if state["token_to_id"] != dict(tokenizer.token_to_id):
            raise ValueError("checkpoint tokenizer mismatch")
        if state["probe_ids"] != probe_ids:
            raise ValueError("checkpoint fixed probe mismatch")
        if state["batch_size"] != args.batch_size:
            raise ValueError("checkpoint batch size mismatch")
        if state["planned_steps"] != args.steps:
            raise ValueError("checkpoint teacher schedule length mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start = int(state["step"])
        reconcile_histories(log_path, probe_csv, start)
    elif checkpoint.exists() or log_path.exists() or probe_csv.exists():
        raise FileExistsError("pilot output exists; use --resume or a new --out directory")
    if start == 0:
        initial_probe = append_probe_csv(
            probe_csv, 0, cohorts, model, tokenizer, device, teacher_weight=controls(0)[0], answer_weight=controls(0)[1],
            boundary_teacher_floor=args.boundary_teacher_floor, field_teacher_floor=args.field_teacher_floor, role_floor=args.role_floor,
        )
        (args.out / "initial_probe.json").write_text(
            json.dumps(initial_probe, indent=2) + "\n", encoding="utf-8",
        )
    for step in range(start + 1, args.steps + 1):
        model.train()
        teacher, answer_weight = controls(step)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        step_started = time.perf_counter()
        # Equal exposure to ordinary and stress rows, sampled only from train.
        population = bypass if step % 2 else train
        groups, lengths = [], []
        for _micro in range(accumulation_steps):
            group = tuple(rng.sample(population, micro_batch_size))
            augmented = [training_suffix(canonical[x.example_id], args.suffix_policy, suffix_rng, tokenizer) for x in group]
            groups.append(tuple(x for x, _length in augmented))
            lengths.extend(length for _x, length in augmented)
        for length in lengths:
            suffix_counts[length] += 1
        def micro_loss(group):
            loss, parts, _outputs, _batch = loss_parts(
                model, group, tokenizer, device, teacher_weight=teacher,
                boundary_teacher_floor=args.boundary_teacher_floor,
                field_teacher_floor=args.field_teacher_floor, role_floor=args.role_floor,
                answer_weight=answer_weight)
            return loss, parts
        optimizer.zero_grad(set_to_none=True)
        mean_parts = accumulated_backward(groups, micro_loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter()-step_started
        record = {"step": step, "seed": args.seed, "bypass_batch": bool(step % 2),
                  "suffix_policy": args.suffix_policy, "suffix_lengths": lengths,
                  "teacher_weight": teacher, "answer_weight": answer_weight,
                  "recipe_contract": recipe_contract, "effective_step_seconds": elapsed,
                  "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
                  "boundary_teacher_floor": args.boundary_teacher_floor,
                  "field_teacher_floor": args.field_teacher_floor, "role_floor": args.role_floor,
                  "boundary_loss_coefficient": max(teacher, args.boundary_teacher_floor) / 6,
                  "field_loss_coefficients": coefficients(teacher, args.field_teacher_floor),
                  "losses": mean_parts}
        if step == args.steps or step % args.probe_every == 0 or step == args.abort_if_recall_zero_at_step:
            record["fixed_train_probes"] = append_probe_csv(
                probe_csv, step, cohorts, model, tokenizer, device, teacher_weight=teacher, answer_weight=answer_weight,
                boundary_teacher_floor=args.boundary_teacher_floor, field_teacher_floor=args.field_teacher_floor, role_floor=args.role_floor,
            )
        abort = record_zero_recall_abort(args.out, step=step, target_step=args.abort_if_recall_zero_at_step,
                                        probes=record.get("fixed_train_probes", {}), seed=args.seed)
        record["early_abort"] = abort
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        if abort or (args.timing_only and step == 2) or step == args.timing_steps or step == args.steps or step % args.checkpoint_every == 0 or step % args.probe_every == 0:
            state = {"seed": args.seed, "step": step, "master_hash": master_hash,
                     "recipe_contract": recipe_contract, "early_aborted": bool(abort),
                     "evaluation_eligible": step == args.steps and not abort,
                     "micro_batch_size": micro_batch_size,
                     "train_hash": train_hash, "token_to_id": dict(tokenizer.token_to_id),
                     "probe_ids": probe_ids, "batch_size": args.batch_size,
                     "planned_steps": args.steps,
                     "suffix_policy": args.suffix_policy, "suffix_rng": suffix_rng.getstate(),
                     "suffix_counts": suffix_counts,
                     "boundary_teacher_floor": args.boundary_teacher_floor,
                  "field_teacher_floor": args.field_teacher_floor, "role_floor": args.role_floor,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "python_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(state, temporary)
            os.replace(temporary, checkpoint)
        if step == 2:
            first_two = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
            first_two = [r for r in first_two if r["step"] in (1,2)]
            seconds = sum(r["effective_step_seconds"] for r in first_two)/len(first_two)
            timing = dict(recipe_contract=recipe_contract, measured_steps=len(first_two), device=str(device),
                          seconds_per_effective_step=seconds, projected_1800_compute_hours=seconds*1800/3600,
                          peak_gpu_allocated_bytes=max((r["peak_gpu_allocated_bytes"] or 0 for r in first_two)) if device.type=="cuda" else None,
                          note="First two actual training steps; includes sampling/forward/backward/optimizer; excludes probes/checkpoint IO. Not a full-run wall-time estimate.")
            (args.out/"two_step_timing.json").write_text(json.dumps(timing,indent=2)+"\n",encoding="utf-8")
            print(json.dumps(timing, indent=2), flush=True)
            if args.timing_only:
                print("Timing pause at step 2; resume this checkpoint without --timing-only. Not eligible for final evaluation.", flush=True)
                return
        if args.timing_steps and step == args.timing_steps:
            records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
            timing = timing_summary(records, step)
            timing.update(recipe_contract=recipe_contract, device=str(device),
                          gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                          micro_batch_size=micro_batch_size, evaluation_eligible=False)
            (args.out / "timing_summary.json").write_text(json.dumps(timing, indent=2)+"\n", encoding="utf-8")
            print(json.dumps(timing, indent=2), flush=True)
            print("Timing pause; checkpoint is not eligible for final evaluation. No automatic continuation.", flush=True)
            return
        if abort:
            print(json.dumps(abort,indent=2),flush=True)
            return
    initial = json.loads((args.out / "initial_probe.json").read_text(encoding="utf-8"))
    with probe_csv.open("r", encoding="utf-8", newline="") as handle:
        latest = [row for row in csv.DictReader(handle) if int(row["step"]) == args.steps]
    if len(latest) != len(cohorts):
        raise RuntimeError("final probe history is incomplete")
    final = {row["cohort"]: {key: (None if value == "" else float(value) if key != "n" else int(value))
                              for key, value in row.items() if key not in ("step", "cohort")}
             for row in latest}
    bypass_initial = initial["supported_bypass_1"]
    bypass_final = final["supported_bypass_1"]
    report = {"seed": args.seed, "recipe_contract": recipe_contract, "steps_completed": args.steps, "device": str(device),
              "suffix_policy": args.suffix_policy, "suffix_counts_0_to_32": suffix_counts,
              "probe_suffix_policy": "fixed16 (unchanged fixed train probes)",
              "boundary_teacher_floor": args.boundary_teacher_floor,
              "field_teacher_floor": args.field_teacher_floor, "role_floor": args.role_floor,
              "probe": "three fixed, train-only cohorts; 64 rows per cohort by default",
              "initial": initial, "final": final,
              "fit_diagnostic": (bypass_final["answer_loss"] < bypass_initial["answer_loss"] and
                                 bypass_final["accuracy"] >= 0.90),
              "note": "Training fit diagnostic only; no test split was opened."}
    (args.out / "bypass_fit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
