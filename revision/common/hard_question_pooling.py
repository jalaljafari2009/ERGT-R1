"""Does the soft question-role average affect any decision?

The field inducer reads the question with three probability-weighted averages
over tokens, each weighted by the probability that a token carries a question
role (`physics_core.py`: the anchor scores of roles 1, 2, 4, and the boundary
context and boundary token scores of roles 3, 5). This script replaces each
soft average by a hard selection and compares, row by row, the answers under
both decision rules, the edge errors and the arg-max of every logit output.

Two hard rules are tested:
  top_token   one token per role: the valid token with the highest probability
              of that role (the rule the final binder already uses forward)
  token_role  every token takes its most probable role; each role averages,
              with equal weight, the tokens assigned to it (falls back to
              top_token when no token is assigned)

    python -m revision.common.hard_question_pooling --out revision/results/hard_question_pooling

dev_short by default; --split dev_long is also available. Nothing is trained and
no checkpoint is changed on disk.
"""
from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import textwrap
from pathlib import Path

import torch

from .paths import REPO, setup_imports
from . import registry

setup_imports()

from review_controls import a3_dataset  # noqa: E402
from review_controls.a3_training_input import convert_row  # noqa: E402
from review_controls.eval_checkpoint_rules import evaluate_group  # noqa: E402
from ergt_reviewer import physics_core  # noqa: E402
from ergt_reviewer.matched_data import collate_matched_topology_examples  # noqa: E402

from .a3_eval import Intervened, load_model, summarize  # noqa: E402

CONFIGS = {"ergt": "revision/results/p2_kernel_swap/kernel_identity/seed_{seed}",
           "ergt_neighbour_transport": "revision/results/p1_action_recipe/r1_cosine_tail/seed_{seed}"}
RULES = ("top_token", "token_role")
COMPARED = ("pred_single_path", "pred_original", "n_endpoint_errors", "n_missing_edges", "n_extra_edges")
INDUCER = physics_core.RolePreservingGeometricFieldInducer
SOFT_WEIGHT = ("weight = question_role_probability[..., role_id] * "
               "valid_token_mask.to(question_role_probability.dtype)")
HARD_WEIGHT = "weight = _hard_role_weight(question_role_probability, role_id, valid_token_mask)"
_RULE = {"name": None}


def _hard_role_weight(probability: torch.Tensor, role_id: int, valid_token_mask: torch.Tensor) -> torch.Tensor:
    """Zero-one weight over tokens that replaces the soft role probability."""
    valid = valid_token_mask.bool()
    role = probability[..., role_id].masked_fill(~valid, -1.0)
    top = torch.zeros_like(role).scatter_(1, role.argmax(dim=1, keepdim=True), 1.0)
    if _RULE["name"] == "top_token":
        return top
    if _RULE["name"] == "token_role":
        assigned = ((probability.argmax(dim=-1) == role_id) & valid).to(probability.dtype)
        empty = assigned.sum(dim=1, keepdim=True) == 0
        return torch.where(empty, top, assigned)
    raise RuntimeError(f"unknown hard rule {_RULE['name']}")


def _hard_pooling(hidden, role_probability, role_id, valid_token_mask):
    weight = _hard_role_weight(role_probability, role_id, valid_token_mask).to(hidden.dtype)
    return torch.einsum("bt,bth->bh", weight, hidden) / weight.sum(dim=1, keepdim=True).clamp_min(1.0e-6)


def _hard_forward():
    source = textwrap.dedent(inspect.getsource(INDUCER.forward))
    if source.count(SOFT_WEIGHT) != 2 or source.count("self._question_role_pooling(") != 1:
        raise RuntimeError("inducer forward no longer has the expected soft question-role averages")
    namespace: dict = {}
    scope = {**vars(physics_core), "_hard_role_weight": _hard_role_weight}
    exec(compile(source.replace(SOFT_WEIGHT, HARD_WEIGHT), "<hard_question_pooling>", "exec"),  # noqa: S102
         scope, namespace)
    return namespace["forward"]


HARD_FORWARD = _hard_forward()


@contextlib.contextmanager
def hard_pooling(rule: str):
    soft_forward, soft_pooling = INDUCER.__dict__["forward"], INDUCER.__dict__["_question_role_pooling"]
    _RULE["name"] = rule
    INDUCER.forward = HARD_FORWARD
    INDUCER._question_role_pooling = staticmethod(_hard_pooling)
    try:
        yield
    finally:
        INDUCER.forward, INDUCER._question_role_pooling = soft_forward, soft_pooling
        _RULE["name"] = None


def _outputs(model, inputs):
    with torch.inference_mode():
        return model(**inputs)


def _compare_outputs(model, rule, rows, tokenizer, device) -> dict:
    """Arg-max changes of every logit output, and proof that the patch reached the logits."""
    changed: dict[str, int] = {}
    largest = {"pointer_logits": 0.0, "boundary_logits": 0.0}
    for row in rows:
        inputs = collate_matched_topology_examples((convert_row(row),), tokenizer).to(device).model_inputs()
        soft = _outputs(model, inputs)
        with hard_pooling(rule):
            hard = _outputs(model, inputs)
        for key, value in soft.items():
            if key.endswith("_logits") and torch.is_tensor(value) and value.dim() >= 2 and value.numel():
                if not torch.equal(value.argmax(dim=-1), hard[key].argmax(dim=-1)):
                    changed[key] = changed.get(key, 0) + 1
        for key in largest:
            if key in soft:
                valid = soft[key] > -1.0e3
                difference = (soft[key] - hard[key]).abs().masked_fill(~valid, 0.0).max().item()
                largest[key] = max(largest[key], difference)
    return {"logit_outputs_with_changed_argmax": changed, "largest_logit_change": largest}


def run(config: str, seed: int, limit: int, rules=RULES, compare_logits: bool = True,
        split: str = "dev_short") -> dict:
    run_dir = REPO / CONFIGS[config].format(seed=seed)
    model, tokenizer, seed, variant, device, digest = load_model(run_dir)
    rows = a3_dataset.load_split(split, purpose=a3_dataset.PURPOSE[split], seed=seed)
    if limit:
        rows = rows[:limit]
    examples = tuple(convert_row(row) for row in rows)
    soft = evaluate_group(Intervened(model, "full"), tokenizer, examples, split, device, 1)
    correct = lambda records: sum(r["pred_single_path"] == r["gold_single_path"] for r in records)  # noqa: E731
    report = {"config": config, "variant": variant, "seed": seed, "run_dir": registry.rel(run_dir),
              "checkpoint_sha256": digest, "split": split, "n_rows": len(rows),
              "compared_fields": list(COMPARED), "single_path_correct_soft": correct(soft),
              "metrics_soft": summarize(soft)["single_path"], "rules": {}}
    for rule in rules:
        with hard_pooling(rule):
            hard = evaluate_group(Intervened(model, "full"), tokenizer, examples, split, device, 1)
        differing = [a["example_id"] for a, b in zip(soft, hard, strict=True)
                     if any(a[field] != b[field] for field in COMPARED)]
        report["rules"][rule] = {"rows_with_any_difference": len(differing), "differing_example_ids": differing,
                                 "single_path_correct_hard": correct(hard),
                                 "metrics_hard": summarize(hard)["single_path"],
                                 **(_compare_outputs(model, rule, rows, tokenizer, device) if compare_logits else {})}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", choices=tuple(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[21101, 22307, 23509, 24733])
    parser.add_argument("--limit", type=int, default=0, help="pipeline test only: first N rows")
    parser.add_argument("--split", choices=("dev_short", "dev_long"), default="dev_short")
    parser.add_argument("--rules", nargs="+", choices=RULES, default=list(RULES))
    parser.add_argument("--light", action="store_true",
                        help="decisions only: skip the logit comparison (about a third of the work)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.limit and args.split != "dev_short":
        parser.error("--limit is a dev_short pipeline test")
    out = args.out if args.out.is_absolute() else REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    for config in args.configs:
        for seed in args.seeds:
            tag = "" if tuple(args.rules) == RULES and not args.light else "_" + "-".join(args.rules) + (
                "_light" if args.light else "")
            tag = ("" if args.split == "dev_short" else "_" + args.split) + tag
            target = out / f"{config}_seed_{seed}{tag}{'_smoke' if args.limit else ''}.json"
            if target.exists():
                continue
            report = {**run(config, seed, args.limit, tuple(args.rules), not args.light, args.split), "created_utc": registry.now(),
                      "code_commit": registry.git_commit(), "smoke": bool(args.limit)}
            target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            for rule, part in report["rules"].items():
                print(f"{config} seed {seed} {rule}: rows with any difference {part['rows_with_any_difference']}/"
                      f"{report['n_rows']}; correct {report['single_path_correct_soft']} -> "
                      f"{part['single_path_correct_hard']}; changed arg-max "
                      f"{part.get('logit_outputs_with_changed_argmax') or 'none'}; largest logit change "
                      f"{part.get('largest_logit_change', 'not computed')}", flush=True)


if __name__ == "__main__":
    main()
