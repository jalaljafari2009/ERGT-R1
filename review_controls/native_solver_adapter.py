"""Audit the hard solver against prototype rows without changing runtime code.

The native call is restricted to rows whose complete S3 graph is in A3, the
cyclic subgroup that can be mapped faithfully to the runtime's Z3 register.
Unrepresentable rows are never coerced to Z3 or counted as evaluated.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

if __package__:
    from .prototype_benchmark import Edge, IDENTITY, compose, parse_raw, relation_name
    from .shortcut_audit import predict as original_shortcut
else:
    from prototype_benchmark import Edge, IDENTITY, compose, parse_raw, relation_name
    from shortcut_audit import predict as original_shortcut


ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).with_name("prototype_data.jsonl")
SUMMARY = Path(__file__).with_name("native_solver_audit.json")
WRONG = Path(__file__).with_name("native_solver_wrong_cases.jsonl")
SHORTCUT_FEATURES = Path(__file__).with_name("original_shortcut_answered_features.jsonl")
A3_TO_Z3 = {(0, 1, 2): (3, 0), (1, 2, 0): (1, 1), (2, 0, 1): (2, 2)}
RUNTIME_MODULE = "ergt_reviewer.native_solver"


def supported_by_z3(edges: list[Edge], boundaries: tuple[tuple[int, ...], tuple[int, ...]]) -> bool:
    return all(edge.relation in A3_TO_Z3 for edge in edges) and all(
        boundary in A3_TO_Z3 for boundary in boundaries
    )


def native_inputs(edges: list[Edge], source: str, candidates: tuple[str, str],
                  boundaries: tuple[tuple[int, ...], tuple[int, ...]], torch):
    """Build the exact hard solver arguments on CPU from gold graph fields."""
    if not supported_by_z3(edges, boundaries):
        raise ValueError("S3 graph is outside A3; no faithful Z3 mapping exists")
    names = sorted({source, *candidates, *(name for edge in edges for name in (edge.source, edge.target))})
    node_id = {name: index for index, name in enumerate(names)}
    ints = lambda values: torch.tensor([values], dtype=torch.long, device="cpu")
    floats = lambda values: torch.tensor([values], dtype=torch.float32, device="cpu")
    return {
        "event_source": ints([node_id[edge.source] for edge in edges]),
        "event_target": ints([node_id[edge.target] for edge in edges]),
        "event_relation": ints([A3_TO_Z3[edge.relation][0] for edge in edges]),
        "event_action": floats([edge.action for edge in edges]),
        "event_transmission": floats([edge.transmission for edge in edges]),
        "event_boundary_deficit": floats([edge.deficit for edge in edges]),
        "event_terminal_mass": floats([edge.terminal for edge in edges]),
        "event_admissible": torch.ones((1, len(edges)), dtype=torch.bool, device="cpu"),
        "source": ints([node_id[source]]).flatten(),
        "candidates": ints([node_id[name] for name in candidates]),
        "boundaries": ints([A3_TO_Z3[value][1] for value in boundaries]),
        "token_count": len(names),
        "max_hops": len(names),
        "action_margin": 0.20,
        "terminal_mass_floor": 0.50,
        "boundary_deficit_ceiling": 1.00,
    }


def load_native():
    import torch

    runtime = ROOT / "ergt_runtime"
    sys.path.insert(0, str(runtime))
    from ergt_reviewer.native_solver import hard_min_plus_typed_boundary_solve
    return torch, hard_min_plus_typed_boundary_solve


def native_prediction(edges, source, candidates, boundaries, torch, native_solve):
    with torch.no_grad():
        result = native_solve(**native_inputs(edges, source, candidates, boundaries, torch))
    return int(result.answer_ids[0].item()), {
        "candidate_supported": result.candidate_supported[0].tolist(),
        "candidate_action": result.candidate_action[0].tolist(),
        "candidate_payload_mass": result.candidate_payload_mass[0].tolist(),
        "candidate_boundary_deficit": result.candidate_boundary_deficit[0].tolist(),
        "failure_code": int(result.failure_code[0].item()),
    }


def cost_token_rule(edges: list[Edge], source: str, candidates: tuple[str, str]) -> int:
    """Pick the candidate with the least action cost; ignore all other fields."""
    outgoing = defaultdict(list)
    for edge in edges:
        outgoing[edge.source].append(edge)
    best = [float("inf"), float("inf")]
    stack = [(source, 0, frozenset((source,)))]
    while stack:
        node, action, visited = stack.pop()
        if node in candidates:
            side = candidates.index(node)
            best[side] = min(best[side], action)
            continue
        for edge in outgoing[node]:
            if edge.target not in visited:
                stack.append((edge.target, action + edge.action, visited | {edge.target}))
    return 2 if best[0] == best[1] else (0 if best[0] < best[1] else 1)


def witness_paths(edges: list[Edge], source: str, candidates: tuple[str, str],
                  boundaries: tuple[tuple[int, ...], tuple[int, ...]]) -> list[dict]:
    """Enumerate actual complete paths; locate each independent native reduction."""
    outgoing = defaultdict(list)
    for edge in edges:
        outgoing[edge.source].append(edge)
    paths = [[], []]
    stack = [(source, IDENTITY, 0, 1.0, 0, [source], [])]
    while stack:
        node, register, action, payload, deficit, nodes, events = stack.pop()
        if node in candidates:
            side = candidates.index(node)
            if register == boundaries[side]:
                paths[side].append({
                    "nodes": nodes, "edges": events, "action": action,
                    "payload": payload, "deficit": deficit,
                    "same_path_valid": payload >= 0.5 and deficit <= 1,
                })
            continue
        for edge in outgoing[node]:
            if edge.target not in nodes:
                # The original solver applies terminal mass only on incoming
                # candidate edges. Current prototype rows use terminal=1.
                mass_factor = edge.terminal if edge.target in candidates else 1.0
                stack.append((
                    edge.target, compose(register, edge.relation),
                    action + edge.action, payload * edge.transmission * mass_factor,
                    deficit + edge.deficit, [*nodes, edge.target],
                    [*events, {"source": edge.source, "target": edge.target,
                                "relation": relation_name(edge.relation),
                                "action": edge.action, "transmission": edge.transmission,
                                "deficit": edge.deficit, "terminal": edge.terminal}],
                ))
    result = []
    for side in (0, 1):
        typed = paths[side]
        if not typed:
            result.append({"candidate": candidates[side], "boundary": relation_name(boundaries[side]),
                           "typed_paths": 0, "action_path": None, "payload_path": None,
                           "deficit_path": None, "different_paths": False})
            continue
        action = min(typed, key=lambda path: path["action"])
        payload = max(typed, key=lambda path: path["payload"])
        deficit = min(typed, key=lambda path: path["deficit"])
        result.append({
            "candidate": candidates[side], "boundary": relation_name(boundaries[side]),
            "typed_paths": len(typed), "action_path": action,
            "payload_path": payload, "deficit_path": deficit,
            "different_paths": len({tuple(path["nodes"]) for path in (action, payload, deficit)}) > 1,
            "independently_combined_valid": payload["payload"] >= 0.5 and deficit["deficit"] <= 1,
            "best_same_path_valid_action": min((path["action"] for path in typed if path["same_path_valid"]), default=None),
        })
    return result


def empty_counts():
    return {"n": 0, "correct": 0, "abstained": 0, "answered": 0, "answered_correct": 0,
            "parsed": 0}


def add(counts, gold, prediction, *, parsed=True):
    counts["n"] += 1
    counts["correct"] += prediction == gold
    counts["parsed"] += parsed
    counts["abstained"] += prediction == 2
    counts["answered"] += prediction in (0, 1)
    counts["answered_correct"] += prediction in (0, 1) and prediction == gold


def rates(counts):
    n = counts["n"]
    answered = counts["answered"]
    return {
        "n": n, "accuracy": counts["correct"] / n if n else None,
        "abstain_coverage": counts["abstained"] / n if n else None,
        "accuracy_on_answered": counts["answered_correct"] / answered if answered else None,
        "n_answered": answered, "parse_coverage": counts["parsed"] / n if n else None,
    }


def shortcut_rule_branch(raw_text: str) -> dict:
    """Explain which unchanged shortcut_audit.predict branch returned an answer."""
    tokens = raw_text.split()
    names = tokens[1:tokens.index(";")]
    half = (len(names) - 1) // 2
    facts = tokens[tokens.index("facts") + 1:tokens.index("query")]
    abnormal = []
    for offset in range(0, len(facts), 9):
        event = facts[offset:offset + 9]
        if tuple(event[3:8]) != (
            "action_1", "cone_open", "transport_100", "deficit_0", "terminal_100"
        ):
            abnormal.append({
                "target": event[2],
                "header_half": 0 if names.index(event[2]) <= half else 1,
                "condition_tokens": event[3:8],
            })
    sides = sorted({item["header_half"] for item in abnormal})
    return {
        "rule_branch_fired": f"one_abnormal_header_half_{sides[0]}" if len(sides) == 1 else None,
        "abnormal_event_count": len(abnormal), "abnormal_sides": sides,
        "abnormal_events": abnormal,
    }


def threshold_comparison() -> dict:
    config_path = ROOT / "configs" / "ergt_training_configuration.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    # These are the defaults in the ERGT43Config, lines 149-152 of
    # native_solver.py. The immutable paper profile omits all three keys.
    values = {"action_margin": 0.20, "terminal_mass_floor": 0.50,
              "boundary_deficit_ceiling": 1.00}
    return {
        "config_file": str(config_path),
        "note": "the immutable configuration does not specify these keys; ERGT43Config defaults apply",
        "thresholds": {
            key: {
                "adapter": adapter,
                "immutable_config_explicit": config.get(key),
                "ERGT43Config_default": adapter,
                "adapter_minus_effective_config": adapter - float(config.get(key, adapter)),
            }
            for key, adapter in values.items()
        },
    }


def run(data: Path, summary_path: Path, wrong_path: Path,
        shortcut_features_path: Path = SHORTCUT_FEATURES) -> dict:
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines() if line]
    parsed_rows = []
    for row in rows:
        graph = parse_raw(row["raw_text"])
        parsed_rows.append((row, graph, supported_by_z3(graph[0], graph[3])))
    eligible = sum(item[2] for item in parsed_rows)
    torch = native_solve = None
    native_status = "no_Z3_expressible_rows" if not eligible else "evaluated"
    if eligible:
        try:
            torch, native_solve = load_native()
        except ImportError as exc:
            native_status = f"native_runtime_unavailable: {exc}"

    cells = defaultdict(lambda: {"n_total": 0, "n_expressible": 0,
                                "native": empty_counts(), "cost_token_rule": empty_counts(),
                                "original_shortcut": empty_counts()})
    totals = {name: empty_counts() for name in ("native", "cost_token_rule", "original_shortcut")}
    supported_bypass_cost = defaultdict(empty_counts)
    wrong = []
    shortcut_features = []
    for row, (edges, source, candidates, boundaries), expressible in parsed_rows:
        key = f"{row['family']}/{row['scenario']}/bypass_{int(row['bypass'])}"
        cell = cells[key]
        cell["n_total"] += 1
        cell["n_expressible"] += expressible
        gold = row["answer_id"]
        cost = cost_token_rule(edges, source, candidates)
        add(cell["cost_token_rule"], gold, cost)
        add(totals["cost_token_rule"], gold, cost)
        if row["bypass"] and not row["scenario"].startswith("unsupported_"):
            add(supported_bypass_cost[row["scenario"]], gold, cost)
        try:
            shortcut = original_shortcut(row["raw_text"])
            parsed = True
        except (ValueError, IndexError):
            shortcut, parsed = -1, False
        add(cell["original_shortcut"], gold, shortcut, parsed=parsed)
        add(totals["original_shortcut"], gold, shortcut, parsed=parsed)
        if shortcut in (0, 1):
            shortcut_features.append({
                "group_id": row["group_id"], "pair_id": row["pair_id"],
                "scenario": row["scenario"], "bypass": row["bypass"],
                "family": row["family"], "hops": row["hops"],
                "gold": gold, "prediction": shortcut,
                **shortcut_rule_branch(row["raw_text"]),
            })
        if expressible and native_solve is not None:
            pred, details = native_prediction(edges, source, candidates, boundaries, torch, native_solve)
            add(cell["native"], gold, pred)
            add(totals["native"], gold, pred)
            if pred != gold:
                wrong.append({
                    "group_id": row["group_id"], "pair_id": row["pair_id"],
                    "family": row["family"], "scenario": row["scenario"],
                    "bypass": row["bypass"], "hops": row["hops"],
                    "gold": gold, "native_prediction": pred,
                    "native_outputs": details,
                    "independent_path_witnesses": witness_paths(edges, source, candidates, boundaries),
                })
    summary = {
        "status": native_status,
        "torch_available": importlib.util.find_spec("torch") is not None,
        "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "n_total": len(rows), "n_expressible": eligible,
        "n_native_evaluated": totals["native"]["n"], "n_native_wrong": len(wrong),
        "register_contract": {
            "native": "Z3 additive register, states 0..2; relation IDs: plus_one=1, plus_two=2, hold=3",
            "prototype": "S3 permutation register by default; A3 mode uses the abelian rotation subgroup",
            "faithful_subset": "A3 rotations only: keeps/rel_012->hold, raises/rel_120->plus_one, shifts/rel_201->plus_two",
            "excluded": "every row containing an S3 transposition edge or boundary; no projection applied",
        },
        "input_contract": "CPU tensors from parse_raw(raw_text) gold fields; event_admissible=True for cone_open; max_hops=token_count; action_margin=0.20; floors 0.50/1.00",
        "terminal_note": "native terminal mass applies only to candidate-incoming edges; all prototype terminal values are 1.00",
        "cost_rule_definition": "minimum total action over source-to-candidate graph paths, ignoring relation, payload and deficit; tie or no path yields abstain",
        "cost_supported_bypass_by_scenario": {
            scenario: rates(counts) for scenario, counts in sorted(supported_bypass_cost.items())
        },
        "cost_supported_bypass_overall": rates({
            field: sum(counts[field] for counts in supported_bypass_cost.values())
            for field in empty_counts()
        }),
        "threshold_comparison": threshold_comparison(),
        "overall": {name: rates(counts) for name, counts in totals.items()},
        "by_family_scenario_bypass": {
            key: {"n_total": value["n_total"], "n_expressible": value["n_expressible"],
                  **{name: rates(value[name]) for name in totals}}
            for key, value in sorted(cells.items())
        },
        "wrong_cases_file": str(wrong_path),
        "original_shortcut_answered_features_file": str(shortcut_features_path),
        "original_shortcut_answered_feature_rows": len(shortcut_features),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with wrong_path.open("w", encoding="utf-8", newline="\n") as handle:
        for case in wrong:
            handle.write(json.dumps(case, sort_keys=True) + "\n")
    with shortcut_features_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in shortcut_features:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--wrong-cases", type=Path, default=WRONG)
    parser.add_argument("--shortcut-features", type=Path, default=SHORTCUT_FEATURES)
    args = parser.parse_args()
    result = run(args.data, args.summary, args.wrong_cases, args.shortcut_features)
    print(json.dumps({key: result[key] for key in (
        "status", "n_total", "n_expressible", "n_native_evaluated", "n_native_wrong", "overall"
    )}, indent=2))


if __name__ == "__main__":
    main()
