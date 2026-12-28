"""Comparators, ERGT settings and decision thresholds: one job per call.

    seq-train     Mamba baseline training: `review_controls.colab_a3_baseline.train`, unchanged, with the
                  Mamba block plugged in (`r2_models.sequence_model`)
    seq-eval      `revision.common.baseline_eval`, unchanged, both read-outs (Arm A and Arm B)
    graph-train   graph Bellman-Ford network given the true graph (`r2_models.GraphBellmanFord`)
    graph-eval    its evaluation on one split
    ergt-train    `revision.common.a3_train`, unchanged, with one named setting changed (SENSITIVITY)
    ergt-eval     `revision.common.a3_eval`, unchanged, for such a run
    thresholds    the trained ERGT re-scored with other decision thresholds (THRESHOLDS); no training

Stored results: revision/results/comparators/ (Mamba, graph network), revision/results/ergt_settings/,
revision/results/decision_thresholds/. `python verify.py tables` pools them; `python verify.py rerun`
evaluates a checkpoint again into verify_out/ and compares every decision.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import os
import random
import sys
import textwrap
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .paths import REPO, setup_imports
from . import registry

setup_imports()

from review_controls import a3_dataset  # noqa: E402
from review_controls import colab_a3_baseline as cab  # noqa: E402
from ergt_reviewer import physics_core  # noqa: E402

from . import fresh_splits, kernels  # noqa: E402
from .metrics import decision_metrics  # noqa: E402
from .r2_models import GraphBellmanFord, collate_graphs, graph_of, parameter_count, sequence_model  # noqa: E402

TEST_SPLITS = ("test_id", "test_ood", "test_id_fresh", "test_ood_fresh")
GRAPH_BATCH = 8

# one changed setting per entry; reference = the run directory the change is compared with
SENSITIVITY = {
    "topk8":      {"variant": "kernel_identity", "config": {"sparse_top_k": 8}},
    "topk32":     {"variant": "kernel_identity", "config": {"sparse_top_k": 32}},
    "gamma0":     {"variant": "kernel_identity", "identity_gain": 0.0},
    # tau acts only in ERGT + neighbour transport (the main model moves no information over the graph); optional
    "nt_tau036":  {"variant": "ergt", "substrate": {"transport_temperature": 0.36}},
    "nt_tau144":  {"variant": "ergt", "substrate": {"transport_temperature": 1.44}},
    # Reviewer 4: answer labels only. Teacher weight 0 from the first update and no floors: the loss is the
    # answer loss through the soft-minimum solver plus the label-free geometric regulariser. The recipe's
    # zero-recall abort at update 900 is not applied (its outcome is reported from the probes instead).
    "answer_only": {"variant": "kernel_identity", "training": "answer_only"},
    # components removed in training as well: the evaluation intervention of the same name is applied in
    # every forward pass, in training and in evaluation.
    "retrain_no_closure":      {"variant": "kernel_identity", "intervention": "no_multiscale_backbone"},
    "retrain_no_memory":       {"variant": "kernel_identity", "intervention": "no_memory_geometry"},
    "retrain_no_backreaction": {"variant": "kernel_identity", "intervention": "no_event_backreaction"},
}
RETRAINED = tuple(n for n, spec in SENSITIVITY.items() if "intervention" in spec)
TAU = ("nt_tau036", "nt_tau144")
# decision thresholds at evaluation; labels stay those of the task (margin 0.20, payload 0.50, deficit 1.00)
THRESHOLDS = {
    "margin005": {"action_margin": 0.05}, "margin010": {"action_margin": 0.10},
    "margin030": {"action_margin": 0.30}, "margin050": {"action_margin": 0.50},
    "payload030": {"terminal_mass_floor": 0.30}, "payload070": {"terminal_mass_floor": 0.70},
    "deficit050": {"boundary_deficit_ceiling": 0.50}, "deficit150": {"boundary_deficit_ceiling": 1.50},
}


# ------------------------------------------------------------------------------ data
def require_lock(run_dir: Path) -> None:
    """No check in this package; kept because the evaluation modules call it."""


def load_rows(split: str, seed: int, run_dir: Path, note: str) -> list[dict]:
    if split.endswith("_fresh"):
        return fresh_splits.load_fresh(split, seed)
    return a3_dataset.load_split(split, purpose=a3_dataset.PURPOSE[split], seed=seed)


# ------------------------------------------------------------------------------ Mamba
def _implementation_hashes() -> dict:
    files = ("colab_a3_baseline.py", "a3_sequence_baselines.py", "a3_baseline_supervision.py")
    hashes = {name: hashlib.sha256((Path(cab.__file__).with_name(name)).read_bytes()).hexdigest() for name in files}
    hashes["r2_models.py"] = hashlib.sha256(Path(__file__).with_name("r2_models.py").read_bytes()).hexdigest()
    return hashes


def _patch_sequence() -> None:
    cab.SequenceBaseline = sequence_model
    cab.implementation_hashes = _implementation_hashes


def seq_train(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="r2_jobs seq-train")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="mamba")
    parser.add_argument("--supervision", choices=("S1", "S3"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--experiment", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.out = args.out if args.out.is_absolute() else REPO / args.out
    _patch_sequence()
    cab.train(args)
    report = json.loads((args.out / "baseline_training_report.json").read_text(encoding="utf-8"))
    registry.update_run(args.out, kind="baseline_train", experiment=args.experiment,
                        variant=args.model, supervision=args.supervision, recipe=args.out.parent.name,
                        seed=args.seed, steps=args.steps, lr=args.lr, width=args.width, layers=args.layers,
                        status="complete", eligible=True, parameters=report["parameters"],
                        device_name=report["device_name"], training_seconds=report["training_seconds"],
                        checkpoint_sha256=report["checkpoint_sha256"], finished_utc=registry.now())


def seq_eval(argv: list[str]) -> None:
    _patch_sequence()
    from . import baseline_eval
    baseline_eval.SequenceBaseline = sequence_model
    registry.require_final_lock = require_lock
    fresh_splits.require_fresh_lock = require_lock
    sys.argv = ["baseline_eval", *argv]
    baseline_eval.main()


# ------------------------------------------------------------------------------ graph network
def graph_train(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="r2_jobs graph-train")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--experiment", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    out = args.out if args.out.is_absolute() else REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, log = out / "checkpoint.pt", out / "graph_losses.jsonl"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rows = a3_dataset.load_split("train", purpose="training", seed=args.seed)
    items = [(graph_of(r), int(r["answer_id"]), bool(r["bypass"])) for r in rows]
    pools = {b: [x for x in items if x[2] == b] for b in (False, True)}
    model = GraphBellmanFord(args.width, args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed)
    contract = {"kind": "a3_graph_bellman_ford_v1", "seed": args.seed, "planned_steps": args.steps,
                "width": args.width, "layers": args.layers, "lr": args.lr, "batch_size": GRAPH_BATCH,
                "train_sha256": hashlib.sha256((a3_dataset.HERE / f"a3_seeds/seed_{args.seed}/train.jsonl").read_bytes()).hexdigest()}
    start, seconds = 0, 0.0
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if state["contract"] != contract:
            raise ValueError("checkpoint belongs to a different graph run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        start, seconds = state["step"], state["training_seconds"]
        if log.exists():
            kept = [line for line in log.read_text(encoding="utf-8").splitlines() if json.loads(line)["step"] <= start]
            log.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    elif checkpoint.exists():
        raise FileExistsError(f"{out} has a checkpoint; pass --resume")
    registry.update_run(out, kind="graph_train", experiment=args.experiment, variant="graph_bellman_ford",
                        recipe=out.parent.name, seed=args.seed, steps=args.steps, lr=args.lr, width=args.width,
                        layers=args.layers, status="running", eligible=False, parameters=parameter_count(model),
                        started_utc=registry.now(), splits_read=["train"], **registry.environment())
    for step in range(start + 1, args.steps + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        begin = time.perf_counter()
        sample = rng.sample(pools[bool(step % 2)], GRAPH_BATCH)
        batch = collate_graphs([g for g, _, _ in sample], device)
        labels = torch.tensor([a for _, a, _ in sample], device=device)
        loss = F.cross_entropy(model(batch), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds += time.perf_counter() - begin
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": step, "loss": float(loss.detach()), "training_seconds": seconds}) + "\n")
        if step % args.checkpoint_every == 0 or step == args.steps:
            state = {"contract": contract, "step": step, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "rng": rng.getstate(),
                     "torch_rng": torch.get_rng_state(), "training_seconds": seconds}
            torch.save(state, checkpoint.with_suffix(".tmp"))
            os.replace(checkpoint.with_suffix(".tmp"), checkpoint)
            print(f"[graph seed {args.seed}] step {step}/{args.steps} loss {float(loss.detach()):.4f}", flush=True)
    report = {"seed": args.seed, "steps": args.steps, "parameters": parameter_count(model),
              "training_seconds": seconds, "checkpoint_sha256": registry.sha256(checkpoint),
              "device_name": registry.environment()["device_name"]}
    (out / "graph_training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    registry.update_run(out, status="complete", eligible=True, finished_utc=registry.now(),
                        checkpoint_sha256=report["checkpoint_sha256"], training_seconds=seconds)


def graph_eval(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="r2_jobs graph-eval")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("dev_short", "dev_long", *TEST_SPLITS), default="dev_short")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="default: <run-dir>/eval")
    args = parser.parse_args(argv)
    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO / args.run_dir
    target = (args.out if args.out is None or args.out.is_absolute() else REPO / args.out)
    target = (run_dir / "eval" if target is None else target) / args.split
    if (target / "metrics.json").exists():
        print(f"{target / 'metrics.json'} exists; choose another --out")
        return
    if args.limit and args.split != "dev_short":
        parser.error("--limit is a quick check on dev_short")
    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    contract = state["contract"]
    if state["step"] != contract["planned_steps"] and not args.limit:
        raise ValueError("evaluation needs the final checkpoint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphBellmanFord(contract["width"], contract["layers"]).to(device)
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    seed = contract["seed"]
    rows = load_rows(args.split, seed, run_dir, "graph Bellman-Ford, true graph")
    if args.limit:
        rows = rows[::max(1, len(rows) // args.limit)][:args.limit]
    records = []
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            chunk = rows[start:start + 16]
            answers = model(collate_graphs([graph_of(r) for r in chunk], device)).argmax(-1).tolist()
            for row, answer in zip(chunk, answers):
                records.append({"example_id": row["pair_id"] + f":bypass_{int(row['bypass'])}",
                                "group_id": row["group_id"], "scenario": row["scenario"], "hops": int(row["hops"]),
                                "bypass": int(row["bypass"]), "gold": int(row["answer_id"]), "graph": int(answer)})
    target.mkdir(parents=True, exist_ok=True)
    (target / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    metrics = {"run_dir": registry.rel(run_dir), "seed": seed, "model": "graph_bellman_ford", "split": args.split,
               "n_rows": len(records), "checkpoint_sha256": registry.sha256(run_dir / "checkpoint.pt"),
               "smoke": bool(args.limit), "evaluated_utc": registry.now(), "parameters": parameter_count(model),
               "training_steps": contract["planned_steps"], "lr": contract["lr"],
               "graph": decision_metrics(records, "graph")}
    (target / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    cell, reject = metrics["graph"]["supported"]["all"], metrics["graph"]["unsupported"]["all"]
    print(f"{registry.rel(run_dir)} | {args.split} | graph: supported {cell['correct']}/{cell['n']} "
          f"(abstain {cell['abstain']}, wrong {cell['wrong']}); false accept "
          f"{reject['false_accept'] if reject else '-'}/{reject['n'] if reject else '-'}", flush=True)


# ------------------------------------------------------------------------------ ERGT with one setting changed
_GAIN = "identity_gain = 0.75 + 0.50 * torch.sigmoid(self.identity_initial_condition_gain_raw)"


def _r2_forward():
    source = textwrap.dedent(inspect.getsource(physics_core.PhysicsNativeSubstrate.forward))
    for old in (kernels._KERNEL_STATEMENT, _GAIN):
        if source.count(old) != 1:
            raise RuntimeError(f"runtime forward no longer contains exactly once: {old}")
    source = source.replace(kernels._KERNEL_STATEMENT, kernels._PATCHED_STATEMENT)
    source = source.replace(_GAIN, "identity_gain = self._r2_identity_gain()")
    namespace: dict = {}
    exec(compile(source, "<r2_forward>", "exec"), vars(physics_core), namespace)  # noqa: S102
    return namespace["forward"]


class R2Substrate(kernels.KernelSwapSubstrate):
    """Kernel-swap substrate whose identity gain can be fixed (gamma); otherwise identical."""

    forward = _r2_forward()

    def __init__(self, config, kernel: str, identity_gain: float | None = None) -> None:
        super().__init__(config, kernel)
        self.identity_gain_override = identity_gain

    def _r2_identity_gain(self):
        if self.identity_gain_override is None:
            return 0.75 + 0.50 * torch.sigmoid(self.identity_initial_condition_gain_raw)
        return self.identity_initial_condition_gain_raw.new_tensor(float(self.identity_gain_override))


def build(config, name: str):
    spec = SENSITIVITY[name]
    config = dataclasses.replace(config, **spec.get("config", {}))
    model = kernels.build_model(config, spec["variant"])
    kernel = "geometry" if spec["variant"] == "ergt" else spec["variant"].removeprefix("kernel_")
    substrate_config = dataclasses.replace(model.substrate.config, **spec.get("substrate", {}))
    substrate = R2Substrate(substrate_config, kernel, spec.get("identity_gain"))
    substrate.load_state_dict(model.substrate.state_dict(), strict=True)
    model.substrate = substrate
    model.revision_variant = spec["variant"]
    model.r2_setting = name
    if "intervention" in spec:
        import functools
        model.forward = functools.partial(model.forward_with_intervention, intervention=spec["intervention"],
                                          intervention_seed=911)
    return model


def _name(argv: list[str]) -> tuple[str, list[str]]:
    if len(argv) < 2 or argv[0] != "--name" or argv[1] not in SENSITIVITY:
        raise SystemExit(f"first arguments must be --name <one of {sorted(SENSITIVITY)}>")
    return argv[1], argv[2:]


def ergt_train(argv: list[str]) -> None:
    name, rest = _name(argv)
    from . import a3_train
    a3_train.build_model = lambda config, variant: build(config, name)
    if SENSITIVITY[name].get("training") == "answer_only":
        a3_train.teacher_weight_at = lambda step, total: 0.0
        a3_train.FLOOR = 0.0
        a3_train.record_zero_recall_abort = lambda *args, **kwargs: None
    sys.argv = ["a3_train", *rest]
    a3_train.main()
    out = Path(rest[rest.index("--out") + 1])
    out = out if out.is_absolute() else REPO / out
    registry.update_run(out, r2_setting=name, r2_change=SENSITIVITY[name])


def ergt_eval(argv: list[str]) -> None:
    name, rest = _name(argv)
    from . import a3_eval
    a3_eval.build_model = lambda config, variant: build(config, name)
    sys.argv = ["a3_eval", *rest]
    a3_eval.main()


# ------------------------------------------------------------------------------ decision thresholds
def thresholds(argv: list[str]) -> None:
    """One forward pass per row with the trained settings; the decision is then taken again with each
    changed threshold. Labels are those of the task. `task` repeats the reported decision as a check."""
    from . import a3_eval
    from review_controls.a3_decision_rules import decide_both
    from review_controls.a3_training_input import convert_row
    from ergt_reviewer.matched_data import collate_matched_topology_examples
    parser = argparse.ArgumentParser(prog="r2_jobs thresholds")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("dev_short", "dev_long"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO / args.run_dir
    out = (args.out if args.out.is_absolute() else REPO / args.out) / args.split
    if (out / "metrics.json").exists():
        print("already done")
        return
    model, tokenizer, seed, variant, device, digest = a3_eval.load_model(run_dir)
    settings = {"task": model.config, **{name: dataclasses.replace(model.config, **change)
                                         for name, change in THRESHOLDS.items()}}
    rows = load_rows(args.split, seed, run_dir, "decision thresholds")
    if args.limit:
        rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]
    records = []
    for row in rows:
        example = convert_row(row)
        batch = collate_matched_topology_examples((example,), tokenizer).to(device)
        with torch.inference_mode():
            outputs = model(**batch.model_inputs())
            record = {"example_id": example.example_id, "group_id": row["group_id"], "scenario": row["scenario"],
                      "hops": int(row["hops"]), "bypass": int(row["bypass"]), "gold": example.answer_id}
            for name, config in settings.items():
                decided = decide_both(outputs, config)
                record[f"{name}:single_path"] = int(decided.path_consistent[0])
                record[f"{name}:original"] = int(decided.original[0])
        records.append(record)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    metrics = {"run_dir": registry.rel(run_dir), "seed": seed, "variant": variant, "split": args.split,
               "checkpoint_sha256": digest, "smoke": bool(args.limit), "evaluated_utc": registry.now(),
               "changes": {"task": {}, **THRESHOLDS},
               "settings": {name: {rule: decision_metrics(records, f"{name}:{rule}") for rule in ("single_path", "original")}
                            for name in settings}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for name in settings:
        cell = metrics["settings"][name]["single_path"]["supported"]["all"]
        print(f"thresholds seed {seed} {args.split} {name}: {cell['correct']}/{cell['n']}", flush=True)


COMMANDS = {"seq-train": seq_train, "seq-eval": seq_eval, "graph-train": graph_train, "graph-eval": graph_eval,
            "ergt-train": ergt_train, "ergt-eval": ergt_eval, "thresholds": thresholds}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f"usage: python -m revision.common.r2_jobs {{{','.join(COMMANDS)}}} ...")
    COMMANDS[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
