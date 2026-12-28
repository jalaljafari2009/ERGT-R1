"""Read-only checkpoint evaluation on A3 train probes and dev_short.

This program opens train and dev_short only.
It writes row-level and grouped CSVs to --out and prints compact tables.
It never trains or mutates the model/checkpoint.
"""

from __future__ import annotations

from .seed_config import add_seed_argument, validate_seed

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from . import a3_dataset
from .a3_decision_rules import decide_both, predicted_graph, single_path_gold
from .a3_training_input import convert_row, fit_train_only_tokenizer
from .colab_a3_pilot import fixed_probe_cohorts
from .prototype_benchmark import IDENTITY, compose
from ergt_reviewer.matched_data import RawTokenInputContract, collate_matched_topology_examples
from ergt_reviewer.native_solver import (
    ERGT43Config, NativeGeometricBoundaryModel, oracle_solutions_from_batch,
)

CSV_FIELDS = (
    "cohort", "example_id", "scenario", "hops", "bypass", "gold_answer",
    "pred_original", "pred_single_path", "gold_original", "gold_single_path",
    "pred_original_abstain_cause", "pred_single_path_abstain_cause",
    "pred_original_candidate_a_blockers", "pred_original_candidate_b_blockers",
    "pred_single_path_candidate_a_blockers", "pred_single_path_candidate_b_blockers",
    "gold_original_abstain_cause", "gold_single_path_abstain_cause",
    "n_gold_edges", "n_scored_edges", "n_missing_edges", "n_extra_edges",
    "n_endpoint_errors", "abstained_supported_missing_or_extra",
    "cost_tie_false_accept_rules", "pred_original_candidate_actions",
    "pred_single_path_candidate_actions", "gold_original_candidate_actions",
    "gold_single_path_candidate_actions",
    "n_action_compared", "action_absolute_error_sum",
    "relation_correct", "action_correct", "transmission_correct",
    "deficit_correct", "endpoint_correct", "all_edges_correct",
    "pred_roles", "gold_roles", "source_correct", "candidates_correct",
    "boundaries_correct", "role_contract_complete", "n_cone_errors",
    "n_world_gate_rejected_gold", "n_admissibility_errors", "n_terminal_errors",
    "n_candidate_terminal_errors", "gate_terminal_details",
    "pred_candidate_payload", "pred_candidate_deficit", "pred_candidate_supported",
    "group_id", "boundary_oracle_original", "boundary_oracle_single_path",
    "boundary_oracle_original_transition", "boundary_oracle_single_path_transition",
)
EVAL_PURPOSE = {"dev_short": "tuning"}
DECISION_COLUMNS = ("pred_original", "pred_single_path", "gold_original", "gold_single_path")
SUMMARY_FIELDS = (
    "section", "cohort", "rule", "mechanism", "hops", "n", "accuracy",
    "abstain_rate", "abstain_tie_n", "abstain_both_unsupported_n",
    "abstain_other_n", "false_accept_n", "false_accept_rate",
    "n_scored_edges", "action_exact_rate", "n_action_compared", "action_mae",
    "all_edges_correct_share",
    "missing_gold_events", "extra_active_events", "endpoint_errors",
    "missing_or_extra_abstain_share", "n_abstained_supported",
    "diagnostic", "count", "share",
)
BOUNDARY_SUMMARY_FIELDS = (
    "section", "cohort", "hops", "population", "rule", "n", "n_groups",
    "before_accuracy", "diagnostic_accuracy", "before_abstain_n", "after_abstain_n",
    "abstain_to_correct", "abstain_to_wrong", "abstain_to_abstain",
    "wrong_to_correct", "correct_to_wrong", "correct_to_abstain",
    "candidate", "gold_state", "predicted_state", "count",
)


def with_gold_boundaries(outputs, examples):
    """Diagnostic intervention after inference; preserve every other field.

    These labels are oracle information and must never be used as model scores
    or passed back into training. Neither outputs nor model state is mutated.
    """
    logits = outputs["boundary_logits"]
    labels = torch.tensor([example.base.boundary_labels for example in examples],
                          device=logits.device, dtype=torch.long)
    if logits.shape != (len(examples), 2, 3):
        raise ValueError("boundary_logits must have shape [batch, 2, 3]")
    replaced = torch.zeros_like(logits).scatter_(-1, labels.unsqueeze(-1), 1.0)
    return {**outputs, "boundary_logits": replaced}


def boundary_transition(before, after, gold):
    # Abstention takes precedence so correct unsupported abstentions remain
    # explicitly visible as abstain_to_abstain.
    old = "abstain" if before == 2 else ("correct" if before == gold else "wrong")
    new = "abstain" if after == 2 else ("correct" if after == gold else "wrong")
    return f"{old}_to_{new}"


def load_monitor_split(split: str, *, seed: int):
    validate_seed(seed)
    if split not in EVAL_PURPOSE:
        raise ValueError(f"evaluation split must be one of {tuple(EVAL_PURPOSE)}")
    return a3_dataset.load_split(split, purpose=EVAL_PURPOSE[split], seed=seed)


def abstain_cause(answer: int, supported, actions, margin: float) -> str:
    """Classify each actual abstention using that rule's candidate values."""
    if answer != 2:
        return ""
    if not any(supported):
        return "both_candidates_unsupported"
    if all(supported) and all(action is not None for action in actions):
        if abs(float(actions[0]) - float(actions[1])) < margin:
            return "tie_within_action_margin"
    return "other"


def candidate_blockers(graph, side: int, payload: float, deficit: float,
                       config) -> str:
    """Explain a candidate's lack of support on the decoded predicted graph.

    More than one physical threshold may fail; the pipe-separated result keeps
    both reasons. Reachability uses the same A3 composition as the decision rule.
    """
    edges, source, candidates, boundaries = graph
    target, boundary = candidates[side], boundaries[side]
    outgoing = defaultdict(list)
    for edge in edges:
        outgoing[edge.source].append(edge)
    frontier = {(source, IDENTITY)}
    has_path = typed_path = False
    for _ in range(config.max_hops + 1):
        for node, register in frontier:
            if node == target:
                has_path = True
                typed_path |= register == boundary
        if typed_path:
            break
        frontier = {(edge.target, compose(register, edge.relation))
                    for node, register in frontier for edge in outgoing[node]}
        if not frontier:
            break
    if not has_path:
        return "no_predicted_path"
    if not typed_path:
        return "register_never_equals_boundary"
    blockers = []
    if payload < config.terminal_mass_floor - 1e-6:
        blockers.append("payload_below_0.5")
    if deficit > config.boundary_deficit_ceiling + 1e-6:
        blockers.append("deficit_above_1")
    if not blockers:
        blockers.append("other")
    return "|".join(blockers)


def field_matches(outputs, row: int, example, config):
    """Match selected slots to gold anchors; penalize missing/extra active slots.

    Exact physical matches use the registered hard resolution consumed by the
    solver: action lattice, transmission full/attenuated, deficit clear/over.
    Thus a gold transport_30 is compared with the registered attenuated level,
    rather than with a continuous probability that can never equal 0.30 exactly.
    """
    selected = outputs["selected_event_indices"][row].tolist()
    presence = outputs["event_presence"][row]
    relation_full = torch.cat(((1.0 - presence).unsqueeze(-1),
                               outputs["event_relation_probability"][row]), dim=-1)
    relation = relation_full.argmax(dim=-1).tolist()
    active = {slot for slot, rel in enumerate(relation)
              if rel > 0 and float(presence[slot]) >= config.event_presence_floor}
    by_anchor = defaultdict(list)
    for slot, anchor in enumerate(selected):
        by_anchor[int(anchor)].append(slot)
    used = set()
    counts = Counter({key: 0 for key in ("relation", "action", "transmission", "deficit", "endpoint")})
    missing = 0
    action_abs_error = 0.0
    n_action_compared = 0
    endpoint_errors = 0
    all_correct = True
    for typed, gold in zip(example.base.edges, example.physical_edges):
        slots = by_anchor.get(gold.event_anchor_position, ())
        if not slots:
            missing += 1
            all_correct = False
            continue
        slot = max(slots, key=lambda index: float(presence[index]))
        if slot not in active:
            missing += 1
            all_correct = False
            continue
        used.add(slot)
        expected_transport = (1.0 if gold.transmission >= config.transmission_floor
                              else config.attenuated_mass_level)
        expected_deficit = (0.0 if gold.boundary_deficit <= config.boundary_deficit_ceiling
                            else 2.0 * config.boundary_deficit_ceiling)
        action_error = abs(float(outputs["event_hard_action"][row, slot]) - gold.action_cost)
        action_abs_error += action_error
        n_action_compared += 1
        hits = {
            "relation": relation[slot] == typed.relation_id,
            "action": action_error <= 1e-4,
            "transmission": abs(float(outputs["event_measured_transmission_pair"][row, slot])
                                - expected_transport) <= 1e-4,
            "deficit": abs(float(outputs["event_measured_boundary_deficit_pair"][row, slot])
                           - expected_deficit) <= 1e-4,
            "endpoint": (int(outputs["event_source_index"][row, slot]) == typed.source_position
                         and int(outputs["event_target_index"][row, slot]) == typed.target_position),
        }
        counts.update(key for key, hit in hits.items() if hit)
        endpoint_errors += not hits["endpoint"]
        all_correct &= all(hits.values())
    extra = len(active - used)
    all_correct &= extra == 0 and missing == 0
    return {
        "n_gold_edges": len(example.physical_edges),
        "n_scored_edges": len(example.physical_edges) + extra,
        "n_missing_edges": missing, "n_extra_edges": extra,
        "n_endpoint_errors": endpoint_errors,
        "n_action_compared": n_action_compared,
        "action_absolute_error_sum": action_abs_error,
        **{f"{key}_correct": counts[key] for key in counts},
        "all_edges_correct": int(all_correct),
    }


def solver_input_diagnostics(outputs, row: int, example, config):
    """Audit query roles and gates omitted from the original edge exact metric.

    World gates have no numerical gold target: report closed world gates on
    gold-admissible edges. Terminal comparisons use actual gold capacities.
    Gate/error counts are per gold anchor; absent anchors are counted by
    field_matches. JSON details retain each selected slot and all gate values.
    """
    base = example.base
    pred_roles = {
        "source": int(outputs["source_logits"][row].argmax(-1)),
        "candidates": outputs["candidate_logits"][row].argmax(-1).tolist(),
        "boundaries": outputs["boundary_logits"][row].argmax(-1).tolist(),
    }
    gold_roles = {"source": base.source_position,
                  "candidates": list(base.candidate_positions),
                  "boundaries": list(base.boundary_labels)}
    presence = outputs["event_presence"]
    relation = torch.cat(((1 - presence).unsqueeze(-1),
                          outputs["event_relation_probability"]), dim=-1).argmax(-1)
    present = (presence >= config.event_presence_floor) & (relation > 0)
    # Broadcast exactly as hard_solutions_from_outputs does, including a scalar
    # role_contract_complete flag shared across the model output.
    role_mask = torch.broadcast_to(outputs["role_contract_complete"].bool(), present.shape)
    admissible = present & (outputs["event_world_gate"] > 0)
    admissible &= (outputs["event_cone"] >= .5) & role_mask
    by_anchor = defaultdict(list)
    for slot, anchor in enumerate(outputs["selected_event_indices"][row].tolist()):
        by_anchor[anchor].append(slot)
    counts = dict.fromkeys(("n_cone_errors", "n_world_gate_rejected_gold",
                           "n_admissibility_errors", "n_terminal_errors",
                           "n_candidate_terminal_errors"), 0)
    details = []
    for typed, physical in zip(base.edges, example.physical_edges):
        slots = by_anchor.get(physical.event_anchor_position, [])
        for slot in slots:
            cone = float(outputs["event_cone"][row, slot])
            world = float(outputs["event_world_gate"][row, slot])
            terminal = float(outputs["event_measured_terminal_mass_pair"][row, slot])
            details.append({
                "anchor": physical.event_anchor_position, "slot": slot,
                "present": bool(present[row, slot]), "cone": cone,
                "gold_cone_open": bool(physical.cone_admissible), "world_gate": world,
                "role_complete": bool(role_mask[row, slot]),
                "admissible": bool(admissible[row, slot]),
                "terminal": terminal, "gold_terminal": physical.terminal_capacity,
                "gold_candidate_incoming": typed.target_position in base.candidate_positions,
                "pred_candidate_incoming": int(outputs["event_target_index"][row, slot]) in pred_roles["candidates"],
            })
        if not slots:
            continue
        slot = max(slots, key=lambda i: float(presence[row, i]))
        cone_open = float(outputs["event_cone"][row, slot]) >= .5
        terminal_error = abs(float(outputs["event_measured_terminal_mass_pair"][row, slot])
                             - physical.terminal_capacity) > 1e-4
        counts["n_cone_errors"] += cone_open != bool(physical.cone_admissible)
        counts["n_world_gate_rejected_gold"] += (bool(physical.cone_admissible)
                                                 and float(outputs["event_world_gate"][row, slot]) <= 0)
        counts["n_admissibility_errors"] += bool(admissible[row, slot]) != bool(physical.cone_admissible)
        counts["n_terminal_errors"] += terminal_error
        counts["n_candidate_terminal_errors"] += terminal_error and typed.target_position in base.candidate_positions
    return {
        "pred_roles": json.dumps(pred_roles), "gold_roles": json.dumps(gold_roles),
        "source_correct": int(pred_roles["source"] == gold_roles["source"]),
        "candidates_correct": int(pred_roles["candidates"] == gold_roles["candidates"]),
        "boundaries_correct": int(pred_roles["boundaries"] == gold_roles["boundaries"]),
        "role_contract_complete": int(role_mask[row].all()),
        **counts, "gate_terminal_details": json.dumps(details),
    }


def evaluate_group(model, tokenizer, examples, cohort: str, device, batch_size: int):
    records = []
    config = model.config
    for offset in range(0, len(examples), batch_size):
        group = examples[offset:offset + batch_size]
        batch = collate_matched_topology_examples(group, tokenizer).to(device)
        with torch.inference_mode():
            outputs = model(**batch.model_inputs())
            predicted = decide_both(outputs, config)
            boundary_oracle = decide_both(with_gold_boundaries(outputs, group), config)
            oracle, _generic = oracle_solutions_from_batch(batch, config)
        for row, example in enumerate(group):
            gold_path = single_path_gold(example, config)
            if gold_path["answer"] != example.answer_id:
                raise AssertionError(f"gold single-path mismatch: {example.example_id}")
            pred_original = predicted.original[row]
            pred_path = predicted.path_consistent[row]
            gold_original = int(oracle.answer_ids[row])
            gold_single = gold_path["answer"]
            pred_path_costs = predicted.path_candidate_valid_action[row]
            gold_path_costs = gold_path["candidate_valid_action"]
            metadata = example.base.metadata
            match = field_matches(outputs, row, example, config)
            supported = example.answer_id in (0, 1)
            original_cause = abstain_cause(
                pred_original, predicted.original_candidate_supported[row],
                predicted.original_candidate_action[row], config.action_margin)
            path_cause = abstain_cause(
                pred_path, tuple(value is not None for value in pred_path_costs),
                pred_path_costs, config.action_margin)
            graph = (predicted_graph(outputs, config, row) if supported and
                     "both_candidates_unsupported" in (original_cause, path_cause) else None)
            blockers = [candidate_blockers(
                graph, side, predicted.original_candidate_payload[row][side],
                predicted.original_candidate_deficit[row][side], config)
                for side in (0, 1)] if graph is not None else ["", ""]
            cost_tie_false_accept_rules = "|".join(
                rule for rule, answer in (("original", pred_original), ("single_path", pred_path))
                if metadata["scenario"] == "unsupported_cost_tie" and answer in (0, 1))
            records.append({
                "cohort": cohort, "example_id": example.example_id,
                "group_id": metadata["group_id"],
                "boundary_oracle_original": boundary_oracle.original[row],
                "boundary_oracle_single_path": boundary_oracle.path_consistent[row],
                "boundary_oracle_original_transition": boundary_transition(
                    pred_original, boundary_oracle.original[row], example.answer_id),
                "boundary_oracle_single_path_transition": boundary_transition(
                    pred_path, boundary_oracle.path_consistent[row], example.answer_id),
                "scenario": metadata["scenario"], "hops": metadata["hops"],
                "bypass": int(metadata["bypass"]), "gold_answer": example.answer_id,
                "pred_original": pred_original, "pred_single_path": pred_path,
                "gold_original": gold_original, "gold_single_path": gold_single,
                "pred_original_abstain_cause": original_cause,
                "pred_single_path_abstain_cause": path_cause,
                "pred_original_candidate_a_blockers": blockers[0] if original_cause == "both_candidates_unsupported" else "",
                "pred_original_candidate_b_blockers": blockers[1] if original_cause == "both_candidates_unsupported" else "",
                "pred_single_path_candidate_a_blockers": blockers[0] if path_cause == "both_candidates_unsupported" else "",
                "pred_single_path_candidate_b_blockers": blockers[1] if path_cause == "both_candidates_unsupported" else "",
                "gold_original_abstain_cause": abstain_cause(
                    gold_original, oracle.candidate_supported[row].tolist(),
                    oracle.candidate_action[row].tolist(), config.action_margin),
                "gold_single_path_abstain_cause": abstain_cause(
                    gold_single, tuple(value is not None for value in gold_path_costs),
                    gold_path_costs, config.action_margin),
                "abstained_supported_missing_or_extra": int(
                    supported and (pred_original == 2 or pred_path == 2)
                    and (match["n_missing_edges"] > 0 or match["n_extra_edges"] > 0)),
                "cost_tie_false_accept_rules": cost_tie_false_accept_rules,
                "pred_original_candidate_actions": json.dumps(predicted.original_candidate_action[row]) if cost_tie_false_accept_rules else "",
                "pred_single_path_candidate_actions": json.dumps(pred_path_costs) if cost_tie_false_accept_rules else "",
                "gold_original_candidate_actions": json.dumps(oracle.candidate_action[row].tolist()) if cost_tie_false_accept_rules else "",
                "gold_single_path_candidate_actions": json.dumps(gold_path_costs) if cost_tie_false_accept_rules else "",
                "pred_candidate_payload": json.dumps(predicted.original_candidate_payload[row]),
                "pred_candidate_deficit": json.dumps(predicted.original_candidate_deficit[row]),
                "pred_candidate_supported": json.dumps(predicted.original_candidate_supported[row]),
                **solver_input_diagnostics(outputs, row, example, config),
                **match,
            })
    return records


def summarize(records, monitored_split: str):
    """Build the rows printed below and written to the grouped CSV."""
    summary = []
    cohort_order = ("supported_bypass_0", "supported_bypass_1", "unsupported_mixed", monitored_split)
    for cohort in cohort_order:
        rows = [row for row in records if row["cohort"] == cohort]
        if not rows:
            raise ValueError(f"no rows for cohort {cohort}")
        n = len(rows)
        for rule in DECISION_COLUMNS:
            causes = Counter(row[f"{rule}_abstain_cause"] for row in rows
                             if row[rule] == 2)
            if sum(causes.values()) != sum(row[rule] == 2 for row in rows):
                raise AssertionError("an abstention has no cause")
            summary.append({
                "section": "decision_and_abstention_cause", "cohort": cohort,
                "rule": rule, "n": n,
                "accuracy": sum(row[rule] == row["gold_answer"] for row in rows) / n,
                "abstain_rate": sum(row[rule] == 2 for row in rows) / n,
                "abstain_tie_n": causes["tie_within_action_margin"],
                "abstain_both_unsupported_n": causes["both_candidates_unsupported"],
                "abstain_other_n": causes["other"],
            })
    for cohort in ("unsupported_mixed", monitored_split):
        unsupported = [row for row in records if row["cohort"] == cohort
                       and row["gold_answer"] == 2]
        mechanisms = sorted({row["scenario"].removeprefix("unsupported_")
                             for row in unsupported})
        for mechanism in mechanisms:
            rows = [row for row in unsupported
                    if row["scenario"] == f"unsupported_{mechanism}"]
            for rule in DECISION_COLUMNS:
                false_accepts = sum(row[rule] in (0, 1) for row in rows)
                summary.append({
                    "section": "unsupported_false_accept", "cohort": cohort,
                    "rule": rule, "mechanism": mechanism, "n": len(rows),
                    "false_accept_n": false_accepts,
                    "false_accept_rate": false_accepts / len(rows),
                })
    for cohort in cohort_order:
        hops_values = sorted({int(row["hops"]) for row in records if row["cohort"] == cohort})
        for hops in hops_values:
            rows = [row for row in records if row["cohort"] == cohort and int(row["hops"]) == hops]
            scored = sum(row["n_scored_edges"] for row in rows)
            compared = sum(row["n_action_compared"] for row in rows)
            summary.append({
                "section": "action_and_all_edges_by_hops", "cohort": cohort,
                "hops": hops, "n": len(rows), "n_scored_edges": scored,
                "action_exact_rate": (sum(row["action_correct"] for row in rows) / scored
                                      if scored else None),
                "n_action_compared": compared,
                "action_mae": (sum(row["action_absolute_error_sum"] for row in rows) / compared
                               if compared else None),
                "all_edges_correct_share": sum(row["all_edges_correct"] for row in rows) / len(rows),
                "missing_gold_events": sum(row["n_missing_edges"] for row in rows),
                "extra_active_events": sum(row["n_extra_edges"] for row in rows),
                "endpoint_errors": sum(row["n_endpoint_errors"] for row in rows),
            })
        supported = [row for row in records if row["cohort"] == cohort and row["gold_answer"] in (0, 1)]
        for hops in (None, *sorted({int(row["hops"]) for row in supported})):
            rows = [row for row in supported if hops is None or int(row["hops"]) == hops]
            if not rows:
                continue
            for rule in DECISION_COLUMNS:
                abstained = [row for row in rows if row[rule] == 2]
                summary.append({
                    "section": "supported_accuracy_and_event_errors", "cohort": cohort,
                    "rule": rule, "hops": "all" if hops is None else hops,
                    "n": len(rows),
                    "accuracy": sum(row[rule] == row["gold_answer"] for row in rows) / len(rows),
                    "abstain_rate": len(abstained) / len(rows),
                    "n_abstained_supported": len(abstained),
                    "missing_gold_events": sum(row["n_missing_edges"] for row in rows),
                    "extra_active_events": sum(row["n_extra_edges"] for row in rows),
                    "endpoint_errors": sum(row["n_endpoint_errors"] for row in rows),
                    "missing_or_extra_abstain_share": (
                        sum(row["n_missing_edges"] > 0 or row["n_extra_edges"] > 0
                            for row in abstained) / len(abstained) if abstained else None),
                })
    return summary


def print_table(summary, monitored_split: str):
    print(f"Split: {monitored_split} ({EVAL_PURPOSE[monitored_split]}); train probes are fixed and train-only")
    print("Decision/cause                 n    accuracy abstain    tie  both-unsp other")
    for row in summary:
        if row["section"] == "decision_and_abstention_cause":
            label = f"{row['cohort']}/{row['rule']}"
            print(f"{label:45} {row['n']:3d}   {row['accuracy']:.3f}    {row['abstain_rate']:.3f}"
                  f"    {row['abstain_tie_n']:3d}   {row['abstain_both_unsupported_n']:3d}    "
                  f"{row['abstain_other_n']:3d}")
    print("Unsupported false accepts     n    pred-orig pred-path gold-orig gold-path")
    grouped = defaultdict(dict)
    for row in summary:
        if row["section"] == "unsupported_false_accept":
            grouped[(row["cohort"], row["mechanism"])][row["rule"]] = row
    for (cohort, mechanism), rules in sorted(grouped.items()):
        n = next(iter(rules.values()))["n"]
        values = " ".join(f"{rules[rule]['false_accept_rate']:.3f}" for rule in DECISION_COLUMNS)
        print(f"{cohort}/{mechanism:26} {n:3d}    {values}")
    print("Action/rows by hops           n    action exact  action MAE  compared  all-edges")
    for row in summary:
        if row["section"] == "action_and_all_edges_by_hops":
            mae = "NA" if row["action_mae"] is None else f"{row['action_mae']:.3f}"
            print(f"{row['cohort']}/h{row['hops']:<20} {row['n']:3d}      "
                  f"{row['action_exact_rate']:.3f}       {mae:>6}       "
                  f"{row['n_action_compared']:4d}     {row['all_edges_correct_share']:.3f}")
    print("Action exact denominator: gold edges plus extra active slots. MAE uses anchor-matched active gold edges.")
    print("Supported only                 n   accuracy abstain  missing extra endpoint  abstain miss/extra")
    for row in summary:
        if row["section"] != "supported_accuracy_and_event_errors" or row["rule"] not in ("pred_original", "pred_single_path"):
            continue
        share = row["missing_or_extra_abstain_share"]
        share_text = "NA" if share is None else f"{share:.3f}"
        print(f"{row['cohort']}/{row['hops']}/{row['rule']:20} {row['n']:3d}  "
              f"{row['accuracy']:.3f}    {row['abstain_rate']:.3f}    "
              f"{row['missing_gold_events']:4d}  {row['extra_active_events']:4d}  "
              f"{row['endpoint_errors']:4d}       {share_text}")


def summarize_abstention_inputs(records):
    """Count overlapping diagnostics on supported abstentions, by cohort/hops."""
    grouped = defaultdict(list)
    for row in records:
        if row["gold_answer"] == 2:
            continue
        for rule in ("pred_original", "pred_single_path"):
            if row[rule] == 2:
                grouped[(row["cohort"], int(row["hops"]), rule)].append(row)
    summary = []
    for (cohort, hops, rule), rows in sorted(grouped.items()):
        diagnostics = Counter()
        for row in rows:
            diagnostics[f"abstain:{row[f'{rule}_abstain_cause']}"] += 1
            for side in ("a", "b"):
                for blocker in filter(None, row[f"{rule}_candidate_{side}_blockers"].split("|")):
                    diagnostics[f"candidate_{side}:{blocker}"] += 1
            for field in ("source", "candidates", "boundaries"):
                diagnostics[f"{field}_mismatch"] += not row[f"{field}_correct"]
            diagnostics["role_contract_incomplete"] += not row["role_contract_complete"]
            for field in ("cone_errors", "world_gate_rejected_gold", "admissibility_errors",
                          "terminal_errors", "candidate_terminal_errors"):
                diagnostics[f"row_with_{field}"] += row[f"n_{field}"] > 0
            diagnostics["legacy_all_edges_correct"] += bool(row["all_edges_correct"])
        for diagnostic, count in sorted(diagnostics.items()):
            summary.append({"section": "supported_abstention_input_diagnostics",
                            "cohort": cohort, "hops": hops, "rule": rule,
                            "diagnostic": diagnostic, "n": len(rows),
                            "count": count, "share": count / len(rows)})
    return summary


def print_abstention_inputs(summary, records):
    print("Supported abstention diagnostics (overlapping counts; mismatches are not causal proof)")
    for row in summary:
        if row["count"]:
            print(f"{row['cohort']}/h{row['hops']}/{row['rule']} "
                  f"{row['diagnostic']}: {row['count']}/{row['n']}")
    print("dev_short hop=8 supported abstentions, one row per example:")
    for row in records:
        if (row["cohort"] != "dev_short" or int(row["hops"]) != 8
                or row["gold_answer"] == 2
                or (row["pred_original"] != 2 and row["pred_single_path"] != 2)):
            continue
        print(f"  {row['example_id']} original={row['pred_original']} single={row['pred_single_path']} "
              f"cause={row['pred_single_path_abstain_cause']} "
              f"A={row['pred_single_path_candidate_a_blockers']} "
              f"B={row['pred_single_path_candidate_b_blockers']} "
              f"roles_pred={row['pred_roles']} roles_gold={row['gold_roles']} "
              f"payload={row['pred_candidate_payload']} deficit={row['pred_candidate_deficit']} "
              f"cone_errors={row['n_cone_errors']} world_rejects={row['n_world_gate_rejected_gold']} "
              f"terminal_errors={row['n_candidate_terminal_errors']}")


def summarize_boundary_intervention(records):
    """Row metrics with independent group counts; no test data or tuning."""
    summary = []
    for cohort in sorted({row["cohort"] for row in records}):
        cohort_rows = [row for row in records if row["cohort"] == cohort]
        for hops in ("all", *sorted({int(row["hops"]) for row in cohort_rows})):
            at_hop = [row for row in cohort_rows if hops == "all" or int(row["hops"]) == hops]
            for population in ("all", "supported", "unsupported"):
                rows = [row for row in at_hop if population == "all"
                        or (row["gold_answer"] != 2) == (population == "supported")]
                if not rows:
                    continue
                common = {"cohort": cohort, "hops": hops, "population": population,
                          "n": len(rows), "n_groups": len({row["group_id"] for row in rows})}
                for rule in ("original", "single_path"):
                    before, after = f"pred_{rule}", f"boundary_oracle_{rule}"
                    transitions = Counter(row[f"{after}_transition"] for row in rows)
                    summary.append({
                        **common, "section": "gold_boundary_diagnostic", "rule": rule,
                        "before_accuracy": sum(row[before] == row["gold_answer"] for row in rows) / len(rows),
                        "diagnostic_accuracy": sum(row[after] == row["gold_answer"] for row in rows) / len(rows),
                        "before_abstain_n": sum(row[before] == 2 for row in rows),
                        "after_abstain_n": sum(row[after] == 2 for row in rows),
                        **{key: transitions[key] for key in (
                            "abstain_to_correct", "abstain_to_wrong", "abstain_to_abstain",
                            "wrong_to_correct", "correct_to_wrong", "correct_to_abstain")},
                    })
                for side, candidate in enumerate(("a", "b")):
                    counts = Counter((json.loads(row["gold_roles"])["boundaries"][side],
                                      json.loads(row["pred_roles"])["boundaries"][side])
                                     for row in rows)
                    for gold in range(3):
                        for pred in range(3):
                            summary.append({**common, "section": "boundary_confusion",
                                            "candidate": candidate, "gold_state": gold,
                                            "predicted_state": pred, "count": counts[gold, pred]})
    return summary


def print_boundary_intervention(summary):
    print("GOLD-BOUNDARY DIAGNOSTIC ONLY: oracle labels; not model performance.")
    print("Accuracies below are row-level; group counts show matched-example dependence.")
    for row in summary:
        if row["section"] == "gold_boundary_diagnostic":
            print(f"{row['cohort']}/h{row['hops']}/{row['population']}/{row['rule']} "
                  f"n={row['n']} groups={row['n_groups']} "
                  f"acc={row['before_accuracy']:.3f}->{row['diagnostic_accuracy']:.3f} "
                  f"abstain={row['before_abstain_n']}->{row['after_abstain_n']} "
                  f"abstain->correct/wrong/abstain="
                  f"{row['abstain_to_correct']}/{row['abstain_to_wrong']}/{row['abstain_to_abstain']}")
    matrices = defaultdict(lambda: [[0] * 3 for _ in range(3)])
    for row in summary:
        if row["section"] == "boundary_confusion" and row["population"] == "all":
            matrices[row["cohort"], row["hops"], row["candidate"]][row["gold_state"]][row["predicted_state"]] = row["count"]
    print("Boundary confusion: rows=gold 0/1/2, columns=predicted 0/1/2; all rows.")
    for (cohort, hops, candidate), matrix in matrices.items():
        print(f"{cohort}/h{hops}/candidate_{candidate}: {matrix}")


def load_evaluation_context(out: Path, split="dev_short", *, seed):
    """Shared checkpoint verification; only fixed train probes and dev_short."""
    validate_seed(seed)
    if split not in EVAL_PURPOSE:
        raise ValueError("only dev_short is allowed")
    checkpoint = out / "checkpoint.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(state["step"]) != int(state["planned_steps"]):
        raise ValueError("checkpoint is not the final pilot step")
    if state["seed"] != seed:
        raise ValueError(f"checkpoint seed mismatch: expected {seed}, found {state['seed']}")
    train_path = a3_dataset.HERE / f"a3_seeds/seed_{seed}/train.jsonl"
    train_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()
    master_hash = (a3_dataset.HERE / "MASTER_HASH.txt").read_text(encoding="utf-8").strip()
    if state["train_hash"] != train_hash or state["master_hash"] != master_hash:
        raise ValueError("checkpoint data hash mismatch")
    tokenizer = fit_train_only_tokenizer(seed)
    if state["token_to_id"] != dict(tokenizer.token_to_id):
        raise ValueError("checkpoint tokenizer mismatch")
    train_rows = a3_dataset.load_split("train", purpose="training", seed=seed)
    train_examples = [convert_row(row, add_distractors=True) for row in train_rows]
    cohorts = fixed_probe_cohorts(train_examples, 64, seed=seed)
    expected_ids = {name: [example.example_id for example in group]
                    for name, group in cohorts.items()}
    if state["probe_ids"] != expected_ids:
        raise ValueError("checkpoint probe rows differ from the fixed 64-row cohorts")
    dev_rows = load_monitor_split(split, seed=seed)
    cohorts[split] = tuple(convert_row(row) for row in dev_rows)
    config = ERGT43Config(
        vocab_size=tokenizer.vocab_size, max_tokens=768,
        raw_input_contract=RawTokenInputContract.from_tokenizer(tokenizer), max_hops=40,
    )
    model = NativeGeometricBoundaryModel(config).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, tokenizer, cohorts, device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_seed_argument(parser)
    parser.add_argument("--out", type=Path, required=True, help="Pilot output directory containing checkpoint.pt")
    parser.add_argument("--split", choices=tuple(EVAL_PURPOSE), default="dev_short")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    print(f"Evaluation batch size: {args.batch_size}", flush=True)
    model, tokenizer, cohorts, device = load_evaluation_context(args.out, args.split, seed=args.seed)
    records = []
    for name, examples in cohorts.items():
        records.extend(evaluate_group(model, tokenizer, examples, name, device, args.batch_size))
    detail_csv = args.out / ("checkpoint_rule_eval.csv" if args.split == "dev_short"
                             else f"checkpoint_rule_eval_{args.split}.csv")
    with detail_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    summary = summarize(records, args.split)
    input_summary = summarize_abstention_inputs(records)
    summary.extend(input_summary)
    summary_csv = args.out / f"checkpoint_rule_summary_{args.split}.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print_table(summary, args.split)
    boundary_summary = summarize_boundary_intervention(records)
    boundary_csv = args.out / "checkpoint_boundary_diagnostic.csv"
    with boundary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=BOUNDARY_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(boundary_summary)
    print_boundary_intervention(boundary_summary)
    print_abstention_inputs(input_summary, records)
    focused_csv = args.out / "checkpoint_supported_abstentions.csv"
    with focused_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(row for row in records if row["gold_answer"] in (0, 1)
                         and (row["pred_original"] == 2 or row["pred_single_path"] == 2))
    cost_tie_false_accepts = [row for row in records if row["cost_tie_false_accept_rules"]]
    print(f"Cost-tie false accepts: {len(cost_tie_false_accepts)} rows (candidate totals in row CSV)")
    for row in cost_tie_false_accepts:
        print(f"  {row['cohort']}/{row['example_id']} rules={row['cost_tie_false_accept_rules']} "
              f"pred original={row['pred_original_candidate_actions']} "
              f"pred single={row['pred_single_path_candidate_actions']} "
              f"gold original={row['gold_original_candidate_actions']} "
              f"gold single={row['gold_single_path_candidate_actions']}")
    print(f"Row CSV: {detail_csv}")
    print(f"Table CSV: {summary_csv}")
    print(f"Supported abstention CSV: {focused_csv}")
    print(f"Gold-boundary diagnostic CSV (not model performance): {boundary_csv}")


if __name__ == "__main__":
    main()
