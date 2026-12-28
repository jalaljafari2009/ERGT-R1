"""Do the dot-product-form probes of ERGT affect any decision? (dev_short only)

The field inducer has five linear layers that form bilinear scores between
token states (`BILINEAR_PROBES`). They choose a token and mix no value, and in
the final model they reach the decision only as a bounded residual behind the
exact token-identity gate. This script tests that claim directly: it sets
all five layers to zero in a trained checkpoint and compares, row by row, the
answers under both decision rules, the endpoint errors, and the arg-max of every
logit output of the model.

    python -m revision.common.probe_neutralization --seeds 21101 --out revision/results/probe_neutralization

Only dev_short is read. Nothing is trained and no checkpoint is changed on disk.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from .paths import REPO, setup_imports
from . import registry

setup_imports()

from review_controls import a3_dataset  # noqa: E402
from review_controls.a3_training_input import convert_row  # noqa: E402
from review_controls.eval_checkpoint_rules import evaluate_group  # noqa: E402
from ergt_reviewer.matched_data import collate_matched_topology_examples  # noqa: E402

from .a3_eval import Intervened, load_model  # noqa: E402

CONFIGS = {"ergt": "revision/results/p2_kernel_swap/kernel_identity/seed_{seed}",
           "ergt_neighbour_transport": "revision/results/p1_action_recipe/r1_cosine_tail/seed_{seed}"}
BILINEAR_PROBES = ("source_stencil_probe", "target_stencil_probe", "endpoint_signature",
                   "anchor_signature", "question_anchor_probe")
COMPARED = ("pred_single_path", "pred_original", "n_endpoint_errors", "n_missing_edges", "n_extra_edges")


def neutralized(model):
    clone = copy.deepcopy(model)
    inducer = clone.field_inducer
    with torch.no_grad():
        for name in BILINEAR_PROBES:
            layer = getattr(inducer, name)
            layer.weight.zero_()
            if layer.bias is not None:
                layer.bias.zero_()
    return clone.eval()


def _argmax_changes(reference, probe, rows, tokenizer, device) -> dict:
    changed: dict[str, int] = {}
    for row in rows:
        inputs = collate_matched_topology_examples((convert_row(row),), tokenizer).to(device).model_inputs()
        with torch.inference_mode():
            a, b = reference(**inputs), probe(**inputs)
        for key, value in a.items():
            if key.endswith("_logits") and torch.is_tensor(value) and value.dim() >= 2 and value.numel():
                if not torch.equal(value.argmax(dim=-1), b[key].argmax(dim=-1)):
                    changed[key] = changed.get(key, 0) + 1
    return changed


def run(config: str, seed: int, limit: int) -> dict:
    run_dir = REPO / CONFIGS[config].format(seed=seed)
    model, tokenizer, seed, variant, device, digest = load_model(run_dir)
    probe = neutralized(model)
    rows = a3_dataset.load_split("dev_short", purpose=a3_dataset.PURPOSE["dev_short"], seed=seed)
    if limit:
        rows = rows[:limit]
    examples = tuple(convert_row(row) for row in rows)
    full = evaluate_group(Intervened(model, "full"), tokenizer, examples, "dev_short", device, 1)
    zero = evaluate_group(Intervened(probe, "full"), tokenizer, examples, "dev_short", device, 1)
    differing = [a["example_id"] for a, b in zip(full, zero, strict=True)
                 if any(a[field] != b[field] for field in COMPARED)]
    correct = lambda records: sum(r["pred_single_path"] == r["gold_single_path"] for r in records)  # noqa: E731
    return {"config": config, "variant": variant, "seed": seed, "run_dir": registry.rel(run_dir),
            "checkpoint_sha256": digest, "split": "dev_short", "n_rows": len(rows),
            "neutralized_layers": list(BILINEAR_PROBES),
            "compared_fields": list(COMPARED),
            "rows_with_any_difference": len(differing), "differing_example_ids": differing,
            "single_path_correct_full": correct(full), "single_path_correct_neutralized": correct(zero),
            "logit_outputs_with_changed_argmax": _argmax_changes(model, probe, rows, tokenizer, device)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", choices=tuple(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[21101, 22307, 23509, 24733])
    parser.add_argument("--limit", type=int, default=0, help="pipeline test only: first N rows")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    for config in args.configs:
        for seed in args.seeds:
            target = out / f"{config}_seed_{seed}{'_smoke' if args.limit else ''}.json"
            if target.exists():
                continue
            report = {**run(config, seed, args.limit), "created_utc": registry.now(),
                      "code_commit": registry.git_commit(), "smoke": bool(args.limit)}
            target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"{config} seed {seed}: rows with any difference {report['rows_with_any_difference']}/"
                  f"{report['n_rows']}; correct {report['single_path_correct_full']} -> "
                  f"{report['single_path_correct_neutralized']}; changed arg-max "
                  f"{report['logit_outputs_with_changed_argmax'] or 'none'}", flush=True)


if __name__ == "__main__":
    main()
