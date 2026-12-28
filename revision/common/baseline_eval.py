"""Evaluate one sequence-baseline checkpoint with both read-outs (Arm A and Arm B).

The checkpoint comes from `review_controls/colab_a3_baseline.py` (ALiBi
Transformer or LRU, unchanged). Two answers are produced from the same forward
pass:

  arm_a  end-to-end: argmax of the model's three-way answer head.
  arm_b  parser + shared solver (supervision S3 only): the model's per-token
         field heads are decoded into an event graph, which is solved by the
         same path-consistent solver ERGT is scored with
         (`review_controls.constrained_replica`, rule b), with the same
         registered measurement of action, transmission, deficit and terminal
         mass (`ergt_reviewer.native_solver.registered_hard_measurements`).

Arm B decoding uses no gold information. An event is a token whose relation
head predicts a relation and whose cone head is open; its endpoints are the
tokens its two pointer heads select; a node is named by the token found at the
selected position. Source, candidates and boundary states come from the role
pointer and boundary heads.

Splits are those of `revision.common.a3_eval`. Output: <out>/<split>/rows.jsonl and metrics.json,
where <out> defaults to <run-dir>/eval.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .paths import REPO, setup_imports
from . import registry
from .metrics import decision_metrics
from . import fresh_splits

setup_imports()

from review_controls import a3_dataset  # noqa: E402
from review_controls.a3_decision_rules import ID_TO_A3, STATE_TO_A3  # noqa: E402
from review_controls.a3_sequence_baselines import BaselineConfig, SequenceBaseline, parameter_counts  # noqa: E402
from review_controls.a3_training_input import convert_row  # noqa: E402
from review_controls.colab_a3_baseline import token_batch, validate_checkpoint  # noqa: E402
from review_controls.constrained_replica import constrained_replica  # noqa: E402
from review_controls.prototype_benchmark import Edge  # noqa: E402
from ergt_reviewer.data_schema import TrainOnlyTokenizer  # noqa: E402
from ergt_reviewer.matched_data import RawTokenInputContract  # noqa: E402
from ergt_reviewer.native_solver import ERGT43Config, registered_hard_measurements  # noqa: E402

SPLITS = ("dev_short", "dev_long", "test_id", "test_ood", "test_id_fresh", "test_ood_fresh")
MAX_STATES = 200_000


def arm_b_answer(fields, tokens, solver_config) -> tuple[int, dict]:
    """Decode predicted fields of one row into a graph and solve it."""
    length = len(tokens)
    relation = fields["event_relation"][0, :length].argmax(-1)
    cone = torch.sigmoid(fields["cone"][0, :length]) >= 0.5
    active = (relation > 0) & cone
    measured = registered_hard_measurements(
        action=fields["action"][0, :length],
        transmission=torch.sigmoid(fields["transmission"][0, :length]),
        boundary_deficit=fields["deficit"][0, :length],
        terminal_mass=torch.sigmoid(fields["terminal"][0, :length]),
        config=solver_config)
    source_at = fields["event_source"][0, :length, :length].argmax(-1)
    target_at = fields["event_target"][0, :length, :length].argmax(-1)
    roles = fields["role_pointer"][0, :, :length].argmax(-1).tolist()
    source, pair = tokens[roles[0]], (tokens[roles[1]], tokens[roles[2]])
    boundaries = tuple(STATE_TO_A3[int(v)] for v in fields["boundary_final"][0].argmax(-1).tolist())
    edges = []
    for position in torch.where(active)[0].tolist():
        target = tokens[int(target_at[position])]
        edges.append(Edge(tokens[int(source_at[position])], target, ID_TO_A3[int(relation[position])],
                          float(measured["action"][position]),
                          float(measured["transmission"][position]),
                          float(measured["boundary_deficit"][position]),
                          float(measured["terminal_mass"][position]) if target in pair else 1.0))
    info = {"n_events": len(edges)}
    if pair[0] == pair[1]:
        return 2, {**info, "note": "identical candidates"}
    try:
        result = constrained_replica(
            edges, source, pair, boundaries,
            terminal_mass_floor=solver_config.terminal_mass_floor,
            boundary_deficit_ceiling=solver_config.boundary_deficit_ceiling,
            action_margin=solver_config.action_margin, max_hops=solver_config.max_hops,
            max_states=MAX_STATES)
    except RuntimeError:
        return 2, {**info, "note": "state budget exceeded"}
    return int(result["answer"]), info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, default="dev_short")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0, help="Quick check: N rows at an even stride (dev_short)")
    parser.add_argument("--allow-partial", action="store_true", help="Evaluate a checkpoint before its last step")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO / args.run_dir
    out = (args.out if args.out is None or args.out.is_absolute() else REPO / args.out) or run_dir / "eval"
    target = out / args.split
    if (target / "metrics.json").exists() and not args.force:
        print(f"{args.split} already evaluated in {target}; use --force or another --out")
        return
    checkpoint = run_dir / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    seed = int(state["seed"])
    validate_checkpoint(state, seed, final=not args.allow_partial)
    tokenizer = TrainOnlyTokenizer(state["token_to_id"], hash_bucket_count=state["hash_bucket_count"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SequenceBaseline(BaselineConfig(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    has_fields = state["supervision"] == "S3"
    solver_config = ERGT43Config(vocab_size=tokenizer.vocab_size, max_tokens=768,
                                 raw_input_contract=RawTokenInputContract.from_tokenizer(tokenizer), max_hops=40)
    if args.split.endswith("_fresh"):
        rows = fresh_splits.load_fresh(args.split, seed)
    else:
        rows = a3_dataset.load_split(args.split, purpose=a3_dataset.PURPOSE[args.split], seed=seed)
    if args.limit:
        if args.split != "dev_short":
            parser.error("--limit is a quick check on dev_short")
        rows = rows[::max(1, len(rows) // args.limit)][:args.limit]
    records = []
    with torch.inference_mode():
        for row in rows:
            example = convert_row(row)
            ids, mask = token_batch((example,), tokenizer, device)
            if has_fields:
                logits, fields = model(ids, mask, return_fields=True)
                arm_b, info = arm_b_answer(fields, example.tokens, solver_config)
            else:
                logits, arm_b, info = model(ids, mask), None, {}
            meta = example.base.metadata
            records.append({"example_id": example.example_id, "group_id": meta["group_id"],
                            "scenario": meta["scenario"], "hops": int(meta["hops"]),
                            "bypass": int(meta["bypass"]), "gold": example.answer_id,
                            "arm_a": int(logits[0].argmax()), "arm_b": arm_b, **info})
    target.mkdir(parents=True, exist_ok=True)
    (target / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    metrics = {"run_dir": registry.rel(run_dir), "seed": seed, "model": state["config"]["model"],
               "supervision": state["supervision"], "split": args.split, "n_rows": len(records),
               "batch_size": 1, "checkpoint_sha256": registry.sha256(checkpoint), "smoke": bool(args.limit),
               "evaluated_utc": registry.now(), "code_commit": registry.git_commit(),
               "training_steps": state["planned_steps"], "lr": state["lr"],
               **parameter_counts(model), "training_seconds": state.get("training_seconds"),
               "arm_a": decision_metrics(records, "arm_a")}
    if has_fields:
        metrics["arm_b"] = decision_metrics(records, "arm_b")
    (target / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for arm in ("arm_a", "arm_b"):
        if arm in metrics:
            cell, reject = metrics[arm]["supported"]["all"], metrics[arm]["unsupported"]["all"]
            print(f"{registry.rel(run_dir)} | {args.split} | {arm}: supported {cell['correct']}/{cell['n']} "
                  f"(abstain {cell['abstain']}, wrong {cell['wrong']}); false accept "
                  f"{reject['false_accept'] if reject else '-'}/{reject['n'] if reject else '-'}", flush=True)


if __name__ == "__main__":
    main()
