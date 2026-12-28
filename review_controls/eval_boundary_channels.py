"""Diagnose boundary channels and paired dev_short distractor sensitivity.

No training. True query-marker positions are diagnostic information only.
The original and single-path decisions always use unmodified predicted fields.
"""
from __future__ import annotations

from .seed_config import add_seed_argument

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

from .a3_decision_rules import decide_both
from .eval_checkpoint_rules import load_evaluation_context
from ergt_reviewer.fair_data_v9 import append_training_distractors
from ergt_reviewer.matched_data import collate_matched_topology_examples


def channel_values(outputs, valid_token_mask, examples, eps):
    """Reconstruct the boundary readout's routed token term.

    final_logits = routed_token_logits + boundary_head(context). The context
    contribution below is recovered by subtraction; it is not a probability.
    """
    token = outputs["boundary_token_logits"]
    probability = outputs["question_role_logits"].softmax(-1)
    positions = torch.tensor([[example.tokens.index(role) for role in ("boundary_a", "boundary_b")]
                             for example in examples], device=token.device)
    local = token.gather(1, positions.unsqueeze(-1).expand(-1, -1, 3))
    routed, peaks, masses = [], [], []
    for side, role_id in enumerate((3, 5)):
        weight = probability[..., role_id] * valid_token_mask.to(probability.dtype)
        normalized = weight / weight.sum(-1, keepdim=True).clamp_min(eps)
        routed.append(torch.einsum("bt,btr->br", normalized, token))
        peaks.append(weight.argmax(-1))
        masses.append(normalized.gather(1, positions[:, side:side + 1]).squeeze(1))
    routed = torch.stack(routed, dim=1)
    return {
        "local": local, "routed": routed, "final": outputs["boundary_logits"],
        "context_residual": outputs["boundary_logits"] - routed,
        "marker_position": positions, "routing_peak": torch.stack(peaks, 1),
        "marker_mass": torch.stack(masses, 1),
    }


def augment_dev(examples):
    """Paired inference-only perturbation; exactly the singleton train suffix."""
    result = []
    for example in examples:
        if example.base.split != "dev_short":
            raise ValueError("distractor comparison is restricted to dev_short")
        augmented = append_training_distractors((example,), 16)[0]
        if len(augmented.tokens) > 760:
            raise ValueError("augmented dev row exceeds 760 tokens")
        assert augmented.tokens[:-16] == example.tokens
        assert augmented.base.edges == example.base.edges
        assert augmented.physical_edges == example.physical_edges
        assert augmented.base.boundary_labels == example.base.boundary_labels
        assert augmented.answer_id == example.answer_id
        result.append(augmented)
    return tuple(result)


def evaluate(model, tokenizer, examples, cohort, device, batch_size):
    records = []
    for offset in range(0, len(examples), batch_size):
        group = examples[offset:offset + batch_size]
        batch = collate_matched_topology_examples(group, tokenizer).to(device)
        with torch.inference_mode():
            outputs = model(**batch.model_inputs())
            channels = channel_values(outputs, batch.base.valid_token_mask, group, model.config.eps)
            decisions = decide_both(outputs, model.config)
        for row, example in enumerate(group):
            for side, candidate in enumerate(("a", "b")):
                record = {
                    "cohort": cohort, "example_id": example.example_id,
                    "group_id": example.base.metadata["group_id"],
                    "hops": example.base.metadata["hops"], "candidate": candidate,
                    "gold_state": example.base.boundary_labels[side],
                    "gold_answer": example.answer_id,
                    "original": decisions.original[row], "single_path": decisions.path_consistent[row],
                    "token_count": len(example.tokens),
                    "marker_position": int(channels["marker_position"][row, side]),
                    "routing_peak": int(channels["routing_peak"][row, side]),
                    "marker_mass": float(channels["marker_mass"][row, side]),
                }
                for channel in ("local", "routed", "final", "context_residual"):
                    values = channels[channel][row, side]
                    record[f"{channel}_logits"] = json.dumps(values.tolist())
                    if channel != "context_residual":
                        record[f"{channel}_prediction"] = int(values.argmax())
                records.append(record)
    return records


def summarize(records):
    cells = defaultdict(list)
    for row in records:
        for hops in ("all", row["hops"]):
            cells[row["cohort"], hops, row["candidate"]].append(row)
    summary = []
    for (cohort, hops, candidate), rows in cells.items():
        cell = {"cohort": cohort, "hops": hops, "candidate": candidate,
                "n": len(rows), "n_groups": len({r["group_id"] for r in rows})}
        for channel in ("local", "routed", "final"):
            matrix = [[0] * 3 for _ in range(3)]
            for row in rows:
                matrix[row["gold_state"]][row[f"{channel}_prediction"]] += 1
            cell[f"{channel}_accuracy"] = sum(matrix[i][i] for i in range(3)) / len(rows)
            cell[f"{channel}_confusion"] = matrix
        cell["routing_peak_correct_share"] = sum(r["marker_position"] == r["routing_peak"] for r in rows) / len(rows)
        cell["mean_marker_mass"] = sum(r["marker_mass"] for r in rows) / len(rows)
        cell["local_correct_routed_wrong"] = sum(r["local_prediction"] == r["gold_state"]
            and r["routed_prediction"] != r["gold_state"] for r in rows)
        cell["routed_correct_final_wrong"] = sum(r["routed_prediction"] == r["gold_state"]
            and r["final_prediction"] != r["gold_state"] for r in rows)
        cell["routed_wrong_final_correct"] = sum(r["routed_prediction"] != r["gold_state"]
            and r["final_prediction"] == r["gold_state"] for r in rows)
        # One candidate record per example in this cell, so no double counting.
        for rule in ("original", "single_path"):
            for population in ("supported", "unsupported"):
                subset = [r for r in rows if (r["gold_answer"] != 2) == (population == "supported")]
                cell[f"{rule}_{population}_n"] = len(subset)
                cell[f"{rule}_{population}_accuracy"] = (sum(r[rule] == r["gold_answer"] for r in subset) / len(subset)
                                                         if subset else None)
        summary.append(cell)
    return summary


def paired_changes(records):
    plain = {(r["example_id"], r["candidate"]): r for r in records if r["cohort"] == "dev_short_plain"}
    noisy = {(r["example_id"], r["candidate"]): r for r in records if r["cohort"] == "dev_short_plus16"}
    if plain.keys() != noisy.keys():
        raise AssertionError("dev pairs do not match")
    result = []
    for key, before in plain.items():
        after = noisy[key]
        if before["gold_answer"] != after["gold_answer"] or before["gold_state"] != after["gold_state"]:
            raise AssertionError("paired gold changed")
        result.append({"example_id": key[0], "candidate": key[1], "hops": before["hops"],
                       "gold_state": before["gold_state"], "gold_answer": before["gold_answer"],
                       **{f"{channel}_{variant}": row[f"{channel}_prediction"]
                          for channel in ("local", "routed", "final")
                          for variant, row in (("plain", before), ("plus16", after))},
                       **{f"{rule}_{variant}": row[rule] for rule in ("original", "single_path")
                          for variant, row in (("plain", before), ("plus16", after))}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_seed_argument(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    model, tokenizer, cohorts, device = load_evaluation_context(args.out, seed=args.seed)
    dev = cohorts.pop("dev_short")
    cohorts["dev_short_plain"] = dev
    cohorts["dev_short_plus16"] = augment_dev(dev)
    records = []
    for cohort, examples in cohorts.items():
        records.extend(evaluate(model, tokenizer, examples, cohort, device, args.batch_size))
    summary = summarize(records)
    pairs = paired_changes(records)
    for name, rows in (("boundary_channel_rows.csv", records), ("boundary_channel_pairs.csv", pairs)):
        with (args.out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.out / "boundary_channel_summary.json").write_text(json.dumps({
        "note": "Local uses true query-marker positions, not gold boundary values. Diagnostic only. "
                "Decisions use original predicted fields. Paired dev perturbation uses no training.",
        "cells": summary}, indent=2) + "\n", encoding="utf-8")
    print("Boundary channels: local at true marker / routed token / final; row-level accuracies")
    for cell in summary:
        print(f"{cell['cohort']}/h{cell['hops']}/{cell['candidate']} n={cell['n']} "
              f"local={cell['local_accuracy']:.3f} routed={cell['routed_accuracy']:.3f} "
              f"final={cell['final_accuracy']:.3f} marker_mass={cell['mean_marker_mass']:.3f} "
              f"local_correct->routed_wrong={cell['local_correct_routed_wrong']} "
              f"routed_correct->final_wrong={cell['routed_correct_final_wrong']}")
        if cell["candidate"] == "a":
            print("  Decisions:", {key: value for key, value in cell.items()
                                  if key.startswith(("original_", "single_path_"))})
    print(f"Rows, paired changes and summary saved in {args.out}")


if __name__ == "__main__":
    main()
