"""Seven paired suffix controls on dev_short only, using a frozen checkpoint.

Tokenizer is reconstructed from checkpoint metadata, never fitted here.
No train/dev_long/test data are opened. Local-marker scores are diagnostics;
decision metrics use only the model's unchanged predicted fields.
"""
from __future__ import annotations

from .seed_config import add_seed_argument, validate_seed

import argparse
import csv
import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path

import torch

from . import a3_dataset
from .a3_training_input import convert_row
from .eval_boundary_channels import evaluate, summarize
from ergt_reviewer.data_schema import TrainOnlyTokenizer
from ergt_reviewer.matched_data import RawTokenInputContract
from ergt_reviewer.native_solver import ERGT43Config, NativeGeometricBoundaryModel


def suffix_variants(seed):
    noise = tuple(f"noise_{i:02d}" for i in range(16))
    variants = {f"original_{length}": tuple(noise[i % 16] for i in range(length))
                for length in (0, 4, 8, 16, 32)}
    shuffled = list(noise)
    random.Random(validate_seed(seed)).shuffle(shuffled)
    variants["shuffled_16"] = tuple(shuffled)
    variants["repeated_noise00_16"] = (noise[0],) * 16
    return variants


def add_suffix(example, suffix, tokenizer):
    if example.base.split != "dev_short":
        raise ValueError("suffix controls allow dev_short only")
    if any(token not in tokenizer.token_to_id for token in suffix):
        raise ValueError("suffix contains an unknown noise token")
    tokens = (*example.tokens, *suffix)
    if len(tokens) > 760:
        raise ValueError("suffix makes sequence longer than 760 tokens")
    return replace(example, base=replace(example.base, tokens=tokens, raw_text=" ".join(tokens)))


def load_dev_context(out, *, seed):
    validate_seed(seed)
    checkpoint = out / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    metadata = {key: state.get(key) for key in
                ("seed", "step", "planned_steps", "suffix_policy", "boundary_teacher_floor")}
    print(f"Checkpoint: {checkpoint.resolve()} | {json.dumps(metadata)}", flush=True)
    if (state.get("seed") != seed or state.get("step") is None
            or state.get("planned_steps") is None or state["step"] != state["planned_steps"]):
        raise ValueError(
            f"Expected final seed-{seed} pilot checkpoint at {checkpoint.resolve()}; "
            f"found {json.dumps(metadata)}. Check --out and the actual checkpoint.pt. "
            "A completed report does not establish that this checkpoint file is final. "
            "The final-checkpoint guard has not been bypassed."
        )
    master = (a3_dataset.HERE / "MASTER_HASH.txt").read_text(encoding="utf-8").strip()
    if state["master_hash"] != master:
        raise ValueError("checkpoint benchmark fingerprint mismatch")
    # Pilot runs use the converter's fixed default of 128 OOV buckets.
    tokenizer = TrainOnlyTokenizer(dict(state["token_to_id"]), hash_bucket_count=128)
    config = ERGT43Config(vocab_size=tokenizer.vocab_size, max_tokens=768,
                         raw_input_contract=RawTokenInputContract.from_tokenizer(tokenizer), max_hops=40)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NativeGeometricBoundaryModel(config).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    model.requires_grad_(False)
    rows = a3_dataset.load_split("dev_short", purpose="tuning", seed=seed)
    examples = tuple(convert_row(row) for row in rows)
    return model, tokenizer, examples, device, state


def flattened_summary(cells):
    rows = []
    for cell in cells:
        row = {key: cell[key] for key in ("cohort", "hops", "candidate", "n", "n_groups",
                                         "local_accuracy", "routed_accuracy", "final_accuracy")}
        row["supported_n"] = cell["single_path_supported_n"]
        row["single_path_supported_accuracy"] = cell["single_path_supported_accuracy"]
        row["unsupported_n"] = cell["single_path_unsupported_n"]
        acc = cell["single_path_unsupported_accuracy"]
        row["unsupported_false_accept"] = None if acc is None else 1 - acc
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_seed_argument(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    print(f"Evaluation batch size: {args.batch_size}", flush=True)
    checkpoint = args.out / "checkpoint.pt"
    before_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model, tokenizer, examples, device, state = load_dev_context(args.out, seed=args.seed)
    records = []
    variants = suffix_variants(args.seed)
    for name, suffix in variants.items():
        perturbed = tuple(add_suffix(example, suffix, tokenizer) for example in examples)
        records.extend(evaluate(model, tokenizer, perturbed, name, device, args.batch_size))
        print(f"Completed {name}: {len(perturbed)} dev_short rows", flush=True)
    after_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if before_hash != after_hash:
        raise AssertionError("checkpoint file changed during evaluation")
    if any(not torch.equal(value.detach().cpu(), state["model"][key])
           for key, value in model.state_dict().items()):
        raise AssertionError("in-memory model state changed during evaluation")
    cells = summarize(records)
    table = flattened_summary(cells)
    for filename, rows in (("suffix_control_rows.csv", records), ("suffix_control_summary.csv", table)):
        with (args.out / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    audit = {
        "checkpoint_sha256_before": before_hash, "checkpoint_sha256_after": after_hash,
        "in_memory_state_unchanged": True, "dataset_splits_read": ["dev_short"],
        "tokenizer": "checkpoint token_to_id; original fixed 128 OOV buckets; no fitting",
        "seed": state["seed"], "steps": state["step"],
        "boundary_teacher_floor": state.get("boundary_teacher_floor", 0),
        "suffix_tokens": variants, "shuffle_seed": args.seed, "batch_size": args.batch_size,
        "dev_short_sha256": hashlib.sha256((a3_dataset.HERE / f"a3_seeds/seed_{args.seed}/dev_short.jsonl").read_bytes()).hexdigest(),
        "training_change": {
            "entry": "review_controls.colab_a3_pilot.loss_parts -> native_geometric_training_loss -> apply_boundary_floor",
            "extra_loss": "max(0, floor - teacher_weight)/6 * (boundary_loss + boundary_token_loss)",
            "floor05_effect": "each boundary CE coefficient=max(teacher_weight,0.5)/6",
            "defaults": f"seed={args.seed}, AdamW lr=3e-4, batch=2, max_tokens=768, max_hops=40; train only",
            "weights": "The training run updates weights. This evaluation does not.",
        },
        "limits": "Local uses true marker positions diagnostically. Decisions never use gold boundaries. "
                  "One fixed shuffle and one repeated token; results do not establish invariance to every suffix. "
                  "This audit verifies this invocation, not unseen historical Colab activity.",
        "cells": cells,
    }
    (args.out / "suffix_control_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("Variant/hops/side: n; local/routed/final boundary accuracy; supported accuracy; false accept")
    for row in table:
        print(f"{row['cohort']}/h{row['hops']}/{row['candidate']} n={row['n']} "
              f"{row['local_accuracy']:.4f}/{row['routed_accuracy']:.4f}/{row['final_accuracy']:.4f} "
              f"supported={row['single_path_supported_accuracy']:.4f} "
              f"false_accept={row['unsupported_false_accept']:.4f}")
    print("Checkpoint hash and in-memory state unchanged; only dev_short dataset rows read.")


if __name__ == "__main__":
    main()
