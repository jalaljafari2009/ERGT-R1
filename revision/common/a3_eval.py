"""Evaluate one ERGT-family checkpoint on one A3 split.

Row-level evaluation is `review_controls.eval_checkpoint_rules.evaluate_group`,
which scores both decision rules: `single_path` (rule b, path-consistent; the
primary rule) and `original` (rule a, the original solver). Batch size is 1 (canonical, padding-free).

Splits: dev_short, dev_long, test_id, test_ood (`review_controls/a3_seeds/`) and the
fresh panels test_id_fresh, test_ood_fresh (`revision/data/a3_fresh/`, `fresh_splits.py`).

Output: <out>/<split>/<intervention>/rows.csv and metrics.json, where <out>
defaults to <run-dir>/eval.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from .paths import REPO, setup_imports
from . import registry
from .metrics import decision_metrics

setup_imports()

from review_controls import a3_dataset  # noqa: E402
from review_controls.a3_training_input import convert_row, fit_train_only_tokenizer  # noqa: E402
from review_controls.eval_checkpoint_rules import CSV_FIELDS, evaluate_group  # noqa: E402

from .a3_train import make_config  # noqa: E402
from .kernels import build_model  # noqa: E402
from . import fresh_splits  # noqa: E402

SPLITS = ("dev_short", "dev_long", "test_id", "test_ood", "test_id_fresh", "test_ood_fresh")
RULES = {"single_path": "pred_single_path", "original": "pred_original"}


class Intervened:
    """Callable view of a model under one registered intervention."""

    def __init__(self, model, intervention: str, seed: int = 911) -> None:
        self.model, self.config = model, model.config
        self.intervention, self.seed = intervention, seed

    def __call__(self, **inputs):
        if self.intervention == "full":
            return self.model(**inputs)
        return self.model.forward_with_intervention(
            **inputs, intervention=self.intervention, intervention_seed=self.seed)


def load_model(run_dir: Path, *, allow_ineligible: bool = False):
    checkpoint = run_dir / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    seed = int(state["seed"])
    if int(state["step"]) != int(state["planned_steps"]) and not allow_ineligible:
        raise ValueError("checkpoint is not the final training step")
    train_path = a3_dataset.HERE / f"a3_seeds/seed_{seed}/train.jsonl"
    master = (a3_dataset.HERE / "MASTER_HASH.txt").read_text(encoding="utf-8").strip()
    if state["train_hash"] != hashlib.sha256(train_path.read_bytes()).hexdigest() or state["master_hash"] != master:
        raise ValueError("checkpoint data fingerprint mismatch")
    tokenizer = fit_train_only_tokenizer(seed)
    if state["token_to_id"] != dict(tokenizer.token_to_id):
        raise ValueError("checkpoint tokenizer mismatch")
    variant = state.get("variant", "ergt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(make_config(tokenizer), variant).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval().requires_grad_(False)
    return model, tokenizer, seed, variant, device, registry.sha256(checkpoint)


def summarize(records: list[dict]) -> dict:
    rows = [{"gold": r["gold_answer"], "hops": int(r["hops"]), "bypass": int(r["bypass"]),
             "scenario": r["scenario"], "group_id": r["group_id"],
             **{rule: r[column] for rule, column in RULES.items()}} for r in records]
    result = {rule: decision_metrics(rows, rule) for rule in RULES}
    fields = {}
    for hops in ("all", *sorted({int(r["hops"]) for r in records})):
        part = [r for r in records if hops == "all" or int(r["hops"]) == hops]
        scored = sum(r["n_scored_edges"] for r in part)
        compared = sum(r["n_action_compared"] for r in part)
        fields[str(hops)] = {
            "n_rows": len(part), "n_scored_edges": scored,
            "action_exact_rate": sum(r["action_correct"] for r in part) / scored if scored else None,
            "action_mae": sum(r["action_absolute_error_sum"] for r in part) / compared if compared else None,
            "relation_exact_rate": sum(r["relation_correct"] for r in part) / scored if scored else None,
            "endpoint_exact_rate": sum(r["endpoint_correct"] for r in part) / scored if scored else None,
            "all_edges_correct_share": sum(r["all_edges_correct"] for r in part) / len(part),
            "missing_gold_events": sum(r["n_missing_edges"] for r in part),
            "extra_active_events": sum(r["n_extra_edges"] for r in part),
            "endpoint_errors": sum(r["n_endpoint_errors"] for r in part)}
    result["fields_by_hops"] = fields
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, default="dev_short")
    parser.add_argument("--interventions", nargs="+", default=["full"])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0, help="Quick check: N rows at an even stride, dev_short only")
    parser.add_argument("--force", action="store_true", help="Recompute metrics that already exist in --out")
    args = parser.parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO / args.run_dir
    out = (args.out if args.out is None or args.out.is_absolute() else REPO / args.out) or run_dir / "eval"
    if args.limit and args.split != "dev_short":
        parser.error("--limit is a quick check on dev_short")
    pending = [name for name in args.interventions
               if args.force or args.limit or not (out / args.split / name / "metrics.json").exists()]
    if not pending:
        print("nothing to do")
        return
    model, tokenizer, seed, variant, device, digest = load_model(run_dir, allow_ineligible=bool(args.limit))
    if args.split.endswith("_fresh"):
        rows = fresh_splits.load_fresh(args.split, seed)
    else:
        rows = a3_dataset.load_split(args.split, purpose=a3_dataset.PURPOSE[args.split], seed=seed)
    if args.limit:
        rows = sorted(rows, key=lambda r: (r["hops"], r["scenario"], r["bypass"], r["pair_id"]))
        rows = rows[::max(1, len(rows) // args.limit)][:args.limit]
    examples = tuple(convert_row(row) for row in rows)
    for name in pending:
        records = evaluate_group(Intervened(model, name), tokenizer, examples, args.split, device, 1)
        target = out / args.split / name
        target.mkdir(parents=True, exist_ok=True)
        with (target / "rows.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(records)
        metrics = {"run_dir": registry.rel(run_dir), "seed": seed, "variant": variant,
                   "split": args.split, "intervention": name, "n_rows": len(records),
                   "batch_size": 1, "checkpoint_sha256": digest, "smoke": bool(args.limit),
                   "evaluated_utc": registry.now(), "code_commit": registry.git_commit(),
                   **summarize(records)}
        (target / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        cell = metrics["single_path"]["supported"]["all"]
        false_accept = metrics["single_path"]["unsupported"]["all"]
        print(f"{registry.rel(run_dir)} | {args.split} | {name}: supported {cell['correct']}/{cell['n']} "
              f"(abstain {cell['abstain']}, wrong {cell['wrong']}); false accept "
              f"{false_accept['false_accept'] if false_accept else '-'}/{false_accept['n'] if false_accept else '-'}; "
              f"action MAE {metrics['fields_by_hops']['all']['action_mae']}", flush=True)


if __name__ == "__main__":
    main()
