"""Independent S3 graph prototype with counterfactual bypass and cheap controls.

Only the generated graph passed to solve() supplies labels. Controls parse the
serialized text. This does not modify or evaluate the ERGT runtime.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

if __package__:
    from .shortcut_audit import predict as original_shortcut
else:
    from shortcut_audit import predict as original_shortcut


Permutation = tuple[int, int, int]
IDENTITY: Permutation = (0, 1, 2)
S3: tuple[Permutation, ...] = (
    (0, 1, 2), (0, 2, 1), (1, 0, 2),
    (1, 2, 0), (2, 0, 1), (2, 1, 0),
)
A3: tuple[Permutation, ...] = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
RELATIONS = {f"rel_{''.join(map(str, value))}": value for value in S3}
A3_SURFACES = {(0, 1, 2): "keeps", (1, 2, 0): "raises", (2, 0, 1): "shifts"}
SURFACE_RELATIONS = {surface: relation for relation, surface in A3_SURFACES.items()}
A3_STATES = {(0, 1, 2): 0, (1, 2, 0): 1, (2, 0, 1): 2}
STATE_RELATIONS = {state: relation for relation, state in A3_STATES.items()}
SCENARIOS = ("typed", "action", "payload", "deficit")
HOPS = (4, 8, 16, 32)
FAMILIES = ("two_corridors", "branching_dag_ood")
RADII = (1, 2, 4, 8, 16, 32, 64)
UNSUPPORTED_KINDS = ("disconnected", "register_mismatch", "deficit_overflow", "cost_tie")


def compose(left: Permutation, right: Permutation) -> Permutation:
    """S3 multiplication: apply right, then left."""
    return tuple(left[right[index]] for index in range(3))  # type: ignore[return-value]


def inverse(value: Permutation) -> Permutation:
    return tuple(value.index(index) for index in range(3))  # type: ignore[return-value]


def product(values: list[Permutation] | tuple[Permutation, ...]) -> Permutation:
    result = IDENTITY
    for value in values:
        result = compose(result, value)
    return result


def relation_name(value: Permutation) -> str:
    return "rel_" + "".join(map(str, value))


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    relation: Permutation
    action: int = 1
    transmission: float = 1.0
    deficit: int = 0
    terminal: float = 1.0

    def tokens(self, *, a3_surface: bool = False) -> list[str]:
        return [
            self.source, A3_SURFACES[self.relation] if a3_surface else relation_name(self.relation), self.target,
            f"action_{self.action}", "cone_open",
            f"transport_{round(100 * self.transmission):03d}",
            f"deficit_{self.deficit}", f"terminal_{round(100 * self.terminal):03d}", ";",
        ]


def solve(
    edges: list[Edge], source: str, candidates: tuple[str, str],
    boundaries: tuple[Permutation, Permutation], *, max_depth: int | None = None,
) -> int:
    """Enumerate complete admissible paths, keeping every constraint on one path."""
    outgoing: dict[str, list[Edge]] = defaultdict(list)
    for edge in edges:
        outgoing[edge.source].append(edge)
    best = [float("inf"), float("inf")]
    stack = [(source, IDENTITY, 0, 1.0, 0, 0, frozenset((source,)))]
    while stack:
        node, register, action, mass, deficit, depth, visited = stack.pop()
        if node in candidates:
            index = candidates.index(node)
            if register == boundaries[index] and mass >= 0.5 and deficit <= 1:
                best[index] = min(best[index], action)
            continue
        if max_depth is not None and depth >= max_depth:
            continue
        for edge in outgoing[node]:
            if edge.target not in visited:
                stack.append((
                    edge.target, compose(register, edge.relation),
                    action + edge.action, mass * edge.transmission * edge.terminal,
                    deficit + edge.deficit, depth + 1, visited | {edge.target},
                ))
    if best[0] == best[1]:
        return 2
    return 0 if best[0] < best[1] else 1


def path_states(
    edges: list[Edge], source: str, candidates: tuple[str, str],
) -> tuple[list[tuple[Permutation, int, float, int]], list[tuple[Permutation, int, float, int]]]:
    """Enumerate path witnesses for diagnostic controls, including invalid paths."""
    outgoing: dict[str, list[Edge]] = defaultdict(list)
    for edge in edges:
        outgoing[edge.source].append(edge)
    paths: tuple[list[tuple[Permutation, int, float, int]], list[tuple[Permutation, int, float, int]]] = ([], [])
    stack = [(source, IDENTITY, 0, 1.0, 0, frozenset((source,)))]
    while stack:
        node, register, action, mass, deficit, visited = stack.pop()
        if node in candidates:
            paths[candidates.index(node)].append((register, action, mass, deficit))
            continue
        for edge in outgoing[node]:
            if edge.target not in visited:
                stack.append((
                    edge.target, compose(register, edge.relation),
                    action + edge.action, mass * edge.transmission * edge.terminal,
                    deficit + edge.deficit, visited | {edge.target},
                ))
    return paths


def typed_action_tie(row: dict) -> bool:
    """Detect a candidate-cost tie before physical validity is considered."""
    if row["answer_id"] == 2 or not row["bypass"]:
        # Unsupported cost ties and equal-cost non-bypass control paths are intentional.
        return False
    edges, source, candidates, boundaries = parse_raw(row["raw_text"])
    paths = path_states(edges, source, candidates)
    minima = [min((action for register, action, _, _ in paths[side]
                   if register == boundaries[side]), default=float("inf"))
              for side in (0, 1)]
    return minima[0] == minima[1] and minima[0] != float("inf")


def make_a3_group(rng: random.Random, hops: int, scenario: str, family: str,
                  group_id: str) -> list[dict]:
    """Resample the whole matched group if a supported action tie appears."""
    for _ in range(1000):
        rows = make_group(rng, hops, scenario, family, group_id, A3)
        if not any(typed_action_tie(row) for row in rows):
            return rows
    raise RuntimeError(f"could not remove supported action tie: {group_id}")


def decoupled_recursion(
    edges: list[Edge], source: str, candidates: tuple[str, str],
    boundaries: tuple[Permutation, Permutation],
) -> int:
    """Reduce each path statistic independently, then test candidate validity."""
    paths = path_states(edges, source, candidates)
    costs = [float("inf"), float("inf")]
    for side in (0, 1):
        states = paths[side]
        if not states:
            continue
        action = min(state[1] for state in states)
        mass = max(state[2] for state in states)
        deficit = min(state[3] for state in states)
        has_register = any(state[0] == boundaries[side] for state in states)
        if has_register and mass >= 0.5 and deficit <= 1:
            costs[side] = action
    if costs[0] == costs[1]:
        return 2
    return 0 if costs[0] < costs[1] else 1


def different_order_sequences(
    rng: random.Random, hops: int, relations: tuple[Permutation, ...], scenario: str,
) -> tuple[list[Permutation], list[Permutation]]:
    """In S3 use noncommuting orders; in A3 typed pairs need distinct multisets."""
    for _ in range(200):
        first = [rng.choice(relations) for _ in range(hops)]
        if len(set(first)) < 2:
            continue
        second = first.copy()
        rng.shuffle(second)
        if second == first:
            continue
        if relations == A3:
            if scenario == "typed":
                index = rng.randrange(hops)
                second[index] = rng.choice([value for value in A3 if value != second[index]])
            return first, second
        if product(second) != product(first):
            return first, second
    raise RuntimeError("could not construct relation sequences")


def repair_relation(
    sequence: list[Permutation], special: int, boundary: Permutation,
) -> Permutation:
    """Relation needed on the bypass to reach this candidate's boundary."""
    prefix = product(sequence[:special])
    suffix = product(sequence[special + 1:])
    return compose(compose(inverse(prefix), boundary), inverse(suffix))


def serialize(
    edges: list[Edge], header: list[str], order: list[tuple[str, str]],
    source: str, candidates: tuple[str, str], boundaries: tuple[Permutation, Permutation],
    *, a3_surface: bool = False,
) -> str:
    by_key = {(edge.source, edge.target): edge for edge in edges}
    facts = [token for key in order if key in by_key for token in by_key[key].tokens(a3_surface=a3_surface)]
    state = (lambda value: f"state_{A3_STATES[value]}") if a3_surface else (
        lambda value: "state_" + "".join(map(str, value)))
    tokens = [
        "nodes", *header, ";", "facts", *facts, "query", "source", source,
        "candidate_a", candidates[0], "boundary_a", state(boundaries[0]),
        "candidate_b", candidates[1], "boundary_b", state(boundaries[1]),
    ]
    return " ".join(tokens)


def parse_raw(raw_text: str) -> tuple[list[Edge], str, tuple[str, str], tuple[Permutation, Permutation]]:
    """Control-side parser: reads raw text, never generator metadata or labels."""
    tokens = raw_text.split()
    header_end = tokens.index(";")
    if tokens[0] != "nodes" or tokens[header_end + 1] != "facts":
        raise ValueError("invalid serialization")
    query_start = tokens.index("query", header_end + 2)
    facts = tokens[header_end + 2:query_start]
    if len(facts) % 9:
        raise ValueError("invalid event width")
    edges = []
    for offset in range(0, len(facts), 9):
        event = facts[offset:offset + 9]
        if event[-1] != ";" or event[4] != "cone_open":
            raise ValueError("invalid event")
        relation = RELATIONS.get(event[1], SURFACE_RELATIONS.get(event[1]))
        if relation is None:
            raise ValueError(f"unknown relation: {event[1]}")
        edges.append(Edge(
            event[0], event[2], relation,
            int(event[3].removeprefix("action_")),
            int(event[5].removeprefix("transport_")) / 100,
            int(event[6].removeprefix("deficit_")),
            int(event[7].removeprefix("terminal_")) / 100,
        ))
    query = tokens[query_start:]
    if [query[index] for index in (0, 1, 3, 5, 7, 9)] != [
        "query", "source", "candidate_a", "boundary_a", "candidate_b", "boundary_b"
    ]:
        raise ValueError("invalid query")
    def boundary(token: str) -> Permutation:
        suffix = token.removeprefix("state_")
        return STATE_RELATIONS[int(suffix)] if len(suffix) == 1 else RELATIONS[f"rel_{suffix}"]
    boundaries = (boundary(query[6]), boundary(query[10]))
    return edges, query[2], (query[4], query[8]), boundaries


def make_group(
    rng: random.Random, hops: int, scenario: str, family: str, group_id: str,
    relations: tuple[Permutation, ...] = S3, legacy: bool = False,
) -> list[dict]:
    labels = rng.sample(range(512), 2 * hops + 11)
    names = [f"node_{value}" for value in labels]
    source = names[0]
    paths = [[source, *names[1:hops + 1]], [source, *names[hops + 1:2 * hops + 1]]]
    candidates = (paths[0][-1], paths[1][-1])
    first, second = different_order_sequences(rng, hops, relations, scenario)
    special = 0 if hops == 2 else rng.randrange(1, hops - 1)
    header = names.copy()
    rng.shuffle(header)
    branch_first = rng.choice(relations)

    # The OOD graph has additional fan-out/fan-in and a cross-corridor DAG edge.
    extra: list[Edge] = []
    if family == "branching_dag_ood":
        other = 0 if special != 0 else hops - 1
        for side, path in enumerate(paths):
            branch = names[2 * hops + 3 + side]
            extra.extend((
                Edge(path[other], branch, rng.choice(relations), action=3),
                Edge(branch, path[other + 1], rng.choice(relations), action=3),
            ))
        cross_hop = min(hops - 2, special + 1)
        if not (relations == A3 and hops == 32):
            extra.append(Edge(paths[0][cross_hop], paths[1][cross_hop + 1], rng.choice(relations), action=5))
    # At 32 hops these disconnected distractors can push the serialized
    # example beyond the paper's 768-token context after its 16 train tokens.
    if not (relations == A3 and family == "branching_dag_ood" and hops == 32):
        extra.extend((
            Edge(names[2 * hops + 5], names[2 * hops + 6], rng.choice(relations)),
            Edge(names[2 * hops + 7], names[2 * hops + 8], rng.choice(relations)),
        ))

    # Keep a shared fact order across all matched variants.
    all_keys = [(path[index], path[index + 1]) for path in paths for index in range(hops)]
    all_keys += [(path[special], names[2 * hops + 1 + side]) for side, path in enumerate(paths)]
    all_keys += [(names[2 * hops + 1 + side], path[special + 1]) for side, path in enumerate(paths)]
    all_keys += [(edge.source, edge.target) for edge in extra]
    rng.shuffle(all_keys)
    rows: list[dict] = []
    # Both sides use the same action distribution, independently of the
    # degraded side. The non-action scenarios cannot be solved by price alone.
    if legacy:
        cheap_actions = rng.choice(((0, 1), (1, 0), (0, 2), (2, 0), (1, 1)))
        expensive_actions = rng.choice(((3, 4), (4, 3), (4, 4), (3, 5)))
    elif relations == A3:
        # Reject the pair jointly: swapping sides leaves this distribution
        # unchanged, including after the unequal-total condition.
        while True:
            branch_actions_by_side = [tuple(rng.randint(1, 5) for _ in range(2)) for _ in range(2)]
            if sum(branch_actions_by_side[0]) != sum(branch_actions_by_side[1]):
                break
    else:
        branch_actions_by_side = [tuple(rng.randrange(5) for _ in range(2)) for _ in range(2)]
        while sum(branch_actions_by_side[0]) == sum(branch_actions_by_side[1]):
            branch_actions_by_side[1] = tuple(rng.randrange(5) for _ in range(2))
    for degraded in (0, 1):
        sequences = [first.copy(), second.copy()]
        if scenario == "typed" and degraded == 0:
            sequences.reverse()
        elif scenario == "typed" and degraded == 1:
            pass
        boundaries = (product(first), product(first)) if scenario == "typed" else (
            product(sequences[0]), product(sequences[1])
        )
        base = [
            Edge(path[index], path[index + 1], sequences[side][index],
                 action=3 if legacy else (11 if relations == A3 else 9))
            for side, path in enumerate(paths) for index in range(hops)
        ] + list(extra)
        if family == "branching_dag_ood" and not legacy:
            # OOD branches provide competing path statistics without changing
            # the intended same-path answer in the matched pair.
            base[2 * hops:] = [replace(edge, transmission=0.25) for edge in base[2 * hops:]]
        if family == "branching_dag_ood" and scenario in ("payload", "deficit"):
            # A cheap but invalid detour on the other candidate exposes the
            # decoupled min/max/min path-mixing error after bypass is enabled.
            other_side = 1 - degraded
            first_extra = 2 * hops + 2 * other_side
            for index in (first_extra, first_extra + 1):
                edge = base[index]
                base[index] = replace(
                    edge, action=1 if relations == A3 else 0,
                    transmission=0.25 if scenario == "payload" else edge.transmission,
                    deficit=2 if scenario == "deficit" else edge.deficit,
                )
        special_index = degraded * hops + special
        if scenario == "action":
            base[special_index] = replace(base[special_index],
                                          action=7 if legacy else (15 if relations == A3 else 13))
        elif scenario == "payload":
            base[special_index] = replace(base[special_index], transmission=0.25)
        elif scenario == "deficit":
            base[special_index] = replace(base[special_index], deficit=2)

        pair_id = f"{group_id}:degraded_{degraded}"
        for bypass in (False, True):
            edges = base.copy()
            if bypass:
                for side, path in enumerate(paths):
                    branch = names[2 * hops + 1 + side]
                    needed = repair_relation(sequences[side], special, boundaries[side])
                    branch_second = compose(inverse(branch_first), needed)
                    branch_actions = (
                        cheap_actions if side == degraded else expensive_actions
                    ) if legacy else branch_actions_by_side[side]
                    # A tempting path on the other side is invalid. Which side
                    # wins is set by this scenario's feature on the repaired
                    # bypass, independent of the two branch prices.
                    poison = side != degraded and not legacy
                    edges.extend((
                        Edge(path[special], branch, branch_first, action=branch_actions[0]),
                        Edge(branch, path[special + 1], branch_second, action=branch_actions[1],
                             transmission=0.25 if poison else 1.0,
                             deficit=2 if poison else 0),
                    ))
            answer = solve(edges, source, candidates, boundaries)
            expected = degraded if bypass else 1 - degraded
            if answer != expected:
                raise AssertionError((family, scenario, hops, degraded, bypass, answer, expected))
            if bypass and (not legacy or scenario in ("typed", "payload", "deficit")):
                # The bypass action alone must not flip the label: corrupting
                # this scenario's own branch feature restores the old answer.
                changed = list(edges)
                branch_edge = len(changed) - 1 if degraded == 1 else len(changed) - 3
                edge = changed[branch_edge]
                if scenario == "typed":
                    alternatives = [value for value in relations if value != edge.relation]
                    changed[branch_edge] = replace(edge, relation=alternatives[0])
                elif scenario == "action":
                    changed[branch_edge] = replace(edge, action=30)
                elif scenario == "payload":
                    changed[branch_edge] = replace(edge, transmission=0.25)
                else:
                    changed[branch_edge] = replace(edge, deficit=2)
                if solve(changed, source, candidates, boundaries) != 1 - degraded:
                    raise AssertionError("bypass feature is not decisive")
            rows.append({
                "pair_id": pair_id, "group_id": group_id, "family": family,
                "scenario": scenario, "hops": hops, "degraded_side": degraded,
                "bypass": bypass, "raw_text": serialize(edges, header, all_keys, source, candidates, boundaries,
                                                         a3_surface=relations == A3),
                "answer_id": answer,
            })

    # Four unsupported mechanisms share the same source/query grammar.
    unsupported_kind = UNSUPPORTED_KINDS[int(group_id.rsplit(":", 1)[1]) % len(UNSUPPORTED_KINDS)]
    sequences = [first, second]
    boundaries = (product(first), product(second))
    unsupported_base = [
        Edge(path[index], path[index + 1], sequences[side][index])
        for side, path in enumerate(paths) for index in range(hops)
    ] + extra
    for bypass in (False, True):
        edges = unsupported_base.copy()
        if bypass:
            for side, path in enumerate(paths):
                branch = names[2 * hops + 1 + side]
                needed = sequences[side][special]
                edges.extend((
                    Edge(path[special], branch, branch_first, action=3),
                    Edge(branch, path[special + 1], compose(inverse(branch_first), needed), action=3),
                ))
        if unsupported_kind == "disconnected":
            edges = [edge for edge in edges if edge.target not in candidates]
        elif unsupported_kind == "register_mismatch":
            observed = path_states(edges, source, candidates)
            missing = [next((value for value in relations if value not in {p[0] for p in side}), None)
                       for side in observed]
            if None in missing and family == "branching_dag_ood":
                # A three-state register may cover every state through OOD
                # detours. Remove only the extra reachable links needed to
                # make a genuinely absent boundary state.
                for extra_edge in reversed(extra[:5]):
                    edges = [edge for edge in edges if (edge.source, edge.target) !=
                             (extra_edge.source, extra_edge.target)]
                    observed = path_states(edges, source, candidates)
                    missing = [next((value for value in relations if value not in {p[0] for p in side}), None)
                               for side in observed]
                    if None not in missing:
                        break
            if None in missing:
                raise AssertionError("all register states reached; cannot make register mismatch")
            boundaries = (missing[0], missing[1])  # type: ignore[assignment]
        elif unsupported_kind == "deficit_overflow":
            edges = [replace(edge, deficit=2) if edge.target in candidates else edge for edge in edges]
        elif unsupported_kind != "cost_tie":
            raise AssertionError(unsupported_kind)
        answer = solve(edges, source, candidates, boundaries)
        if answer != 2:
            raise AssertionError("unsupported case has a valid answer")
        rows.append({
            "pair_id": f"{group_id}:unsupported", "group_id": group_id, "family": family,
            "scenario": f"unsupported_{unsupported_kind}", "unsupported_kind": unsupported_kind,
            "hops": hops, "degraded_side": None,
            "bypass": bypass, "raw_text": serialize(edges, header, all_keys, source, candidates, boundaries,
                                                     a3_surface=relations == A3),
            "answer_id": answer,
        })

    # A bag classifier cannot separate the two degraded-side variants at a
    # fixed bypass setting: each pair has the same normalized token multiset.
    for bypass in (False, True):
        a, b = (row for row in rows if row["scenario"] == scenario and row["bypass"] == bypass)
        if Counter(a["raw_text"].split()) != Counter(b["raw_text"].split()):
            raise AssertionError("supported side variants have different token bags")
    return rows


def normalized_bag(raw_text: str) -> tuple[tuple[str, int], ...]:
    tokens = ["NODE" if token.startswith("node_") else token for token in raw_text.split()]
    return tuple(sorted(Counter(tokens).items()))


def order_only(raw_text: str) -> int:
    """Use event order and operator/condition tokens, ignoring node identities."""
    tokens = raw_text.split()
    start = tokens.index("facts") + 1
    facts = tokens[start:tokens.index("query", start)]
    events = [facts[index:index + 9] for index in range(0, len(facts), 9)]
    markers = [index for index, event in enumerate(events) if event[3:8] != [
        "action_1", "cone_open", "transport_100", "deficit_0", "terminal_100"
    ]]
    if not markers:
        markers = [index for index, event in enumerate(events) if event[1] not in ("rel_012", "keeps")]
    return 0 if (markers and markers[0] < len(events) / 2) else 1


def adapted_shortcut(raw_text: str) -> int:
    """Header-half rule with rel_012/keeps as the default relation."""
    tokens = raw_text.split()
    header_end = tokens.index(";")
    names = tokens[1:header_end]
    if tokens[0] != "nodes" or len(names) < 3 or len(names) % 2 != 1:
        raise ValueError("unexpected node header")
    half = (len(names) - 1) // 2
    if tokens[header_end + 1] != "facts":
        raise ValueError("missing facts marker")
    facts = tokens[header_end + 2:tokens.index("query", header_end + 2)]
    if len(facts) % 9:
        raise ValueError("unexpected event width")
    events = [facts[index:index + 9] for index in range(0, len(facts), 9)]
    physical = [event for event in events if tuple(event[3:8]) != (
        "action_1", "cone_open", "transport_100", "deficit_0", "terminal_100"
    )]
    selected = physical or [event for event in events if event[1] not in ("rel_012", "keeps")]
    if not selected:
        raise ValueError("no nondefault event")
    # Multiple abnormal events can occur on both sides; use the first in raw
    # event order to make the layout hypothesis testable instead of abstaining.
    side = 0 if names.index(selected[0][2]) <= half else 1
    return 1 - side


def _counts() -> dict[str, object]:
    return {
        "examples": 0, "labels": Counter(), "correct": Counter(),
        "answered": Counter(), "answered_correct": Counter(),
        "abstained": Counter(), "parsed": Counter(),
    }


def _add(counts: dict[str, object], gold: int, predictions: dict[str, int], parsed: dict[str, bool]) -> None:
    counts["examples"] += 1
    counts["labels"][str(gold)] += 1
    for name, prediction in predictions.items():
        counts["correct"][name] += prediction == gold
        counts["parsed"][name] += parsed[name]
        if prediction == 2:
            counts["abstained"][name] += 1
        elif prediction in (0, 1):
            counts["answered"][name] += 1
            counts["answered_correct"][name] += prediction == gold


def _report(counts: dict[str, object], controls: tuple[str, ...]) -> dict[str, object]:
    count = counts["examples"]
    return {
        "examples": count,
        "labels": dict(counts["labels"]),
        "controls": {
            name: {
                "accuracy": counts["correct"][name] / count,
                "abstain_coverage": counts["abstained"][name] / count,
                "answered_examples": counts["answered"][name],
                "accuracy_on_answered": (
                    counts["answered_correct"][name] / counts["answered"][name]
                    if counts["answered"][name] else None
                ),
                "parse_coverage": counts["parsed"][name] / count,
            }
            for name in controls
        },
    }


def score(rows: list[dict]) -> dict[str, object]:
    controls = (
        "original_shortcut", "adapted_shortcut", "order_only", "decoupled_recursion",
        *(f"trace_r{radius}" for radius in RADII),
    )
    cells = defaultdict(_counts)
    bypass_cells = defaultdict(_counts)
    scenario_bypass = defaultdict(_counts)
    family_scenario_bypass = defaultdict(_counts)
    depth_cells = defaultdict(_counts)
    support_cells = defaultdict(_counts)
    overall = _counts()
    bags: dict[tuple[str, int, str], dict[tuple[tuple[str, int], ...], Counter]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    for row in rows:
        key = (row["family"], row["hops"], row["scenario"])
        gold = row["answer_id"]
        support = "unsupported" if row["scenario"].startswith("unsupported_") else "supported"
        predictions = {}
        parsed = {name: True for name in controls}
        try:
            predictions["original_shortcut"] = original_shortcut(row["raw_text"])
        except (ValueError, IndexError):
            predictions["original_shortcut"] = -1
            parsed["original_shortcut"] = False
        try:
            predictions["adapted_shortcut"] = adapted_shortcut(row["raw_text"])
        except (ValueError, IndexError):
            predictions["adapted_shortcut"] = -1
            parsed["adapted_shortcut"] = False
        predictions["order_only"] = order_only(row["raw_text"])
        edges, source, candidates, boundaries = parse_raw(row["raw_text"])
        predictions["decoupled_recursion"] = decoupled_recursion(edges, source, candidates, boundaries)
        for radius in RADII:
            predictions[f"trace_r{radius}"] = solve(
                edges, source, candidates, boundaries, max_depth=radius
            )
        if predictions["trace_r64"] != gold:
            raise AssertionError(("raw tracer disagrees with label", row["pair_id"]))
        for counts in (
            overall, cells[key], bypass_cells[(*key, row["bypass"])],
            scenario_bypass[(row["scenario"], row["bypass"])],
            family_scenario_bypass[(row["family"], row["scenario"], row["bypass"])],
            depth_cells[(row["family"], row["hops"], support)], support_cells[support],
        ):
            _add(counts, gold, predictions, parsed)
        bags[key][normalized_bag(row["raw_text"])][str(gold)] += 1
    by_cell = {}
    for (family, hops, scenario), counts in sorted(cells.items()):
        key = (family, hops, scenario)
        record = _report(counts, controls)
        record["bag_of_tokens_ceiling"] = (
            sum(max(labels.values()) for labels in bags[key].values()) / counts["examples"]
        )
        by_cell[f"{family}/hop_{hops}/{scenario}"] = record
    depth_curves = {}
    for (family, hops, support), counts in sorted(depth_cells.items()):
        report = _report(counts, controls)
        depth_curves[f"{family}/hop_{hops}/{support}"] = {
            "examples": report["examples"],
            "radii": {str(radius): report["controls"][f"trace_r{radius}"] for radius in RADII},
        }
    return {
        "examples": overall["examples"],
        "overall": _report(overall, controls),
        "by_support": {key: _report(value, controls) for key, value in sorted(support_cells.items())},
        "by_family_hops_scenario": by_cell,
        "by_family_hops_scenario_bypass": {
            f"{family}/hop_{hops}/{scenario}/bypass_{int(bypass)}": _report(counts, controls)
            for (family, hops, scenario, bypass), counts in sorted(bypass_cells.items())
        },
        "decoupled_by_scenario_bypass": {
            f"{scenario}/bypass_{int(bypass)}": _report(counts, controls)["controls"]["decoupled_recursion"]
            for (scenario, bypass), counts in sorted(scenario_bypass.items())
        },
        "decoupled_by_family_scenario_bypass": {
            f"{family}/{scenario}/bypass_{int(bypass)}": _report(counts, controls)["controls"]["decoupled_recursion"]
            for (family, scenario, bypass), counts in sorted(family_scenario_bypass.items())
        },
        "depth_curves_by_family_hops_support": depth_curves,
        "bag_ceiling_definition": "oracle majority within exact bags after replacing node IDs with NODE; evaluation-set upper bound, not a trained model",
        "original_shortcut_definition": "unchanged predict() from review_controls/shortcut_audit.py; parse coverage reported separately; unparsed rows count as incorrect",
        "adapted_shortcut_definition": "header-half rule using the first nondefault physical event, or first relation other than rel_012/keeps; resolves multiple markers by raw order",
        "decoupled_definition": "at each candidate: minimum action, maximum payload, minimum deficit over all paths plus independent existence of the requested S3 register; combine validity only at the candidate",
        "trace_definition": "raw-text parse plus exact S3/path solver limited to r edges; no metadata or gold labels",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42017)
    parser.add_argument("--groups-per-cell", type=int, default=8)
    parser.add_argument("--relations", choices=("s3", "a3"), default="s3")
    parser.add_argument("--legacy-costs", action="store_true",
                        help="reproduce the pre-cost-fix S3 file for shortcut audit")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--curves", type=Path)
    args = parser.parse_args()
    if args.legacy_costs and args.relations != "s3":
        parser.error("--legacy-costs is only available with S3")
    suffix = "_legacy" if args.legacy_costs else ("_a3" if args.relations == "a3" else "")
    args.output = args.output or Path(__file__).with_name(f"prototype_data{suffix}.jsonl")
    args.summary = args.summary or Path(__file__).with_name(f"prototype_summary{suffix}.json")
    args.curves = args.curves or Path(__file__).with_name(f"prototype_depth_curves{suffix}.csv")
    relations = A3 if args.relations == "a3" else S3
    rng = random.Random(args.seed)
    rows = []
    for family in FAMILIES:
        for hops in HOPS:
            for scenario in SCENARIOS:
                for index in range(args.groups_per_cell):
                    group_id = f"{family}:{hops}:{scenario}:{index}"
                    rows.extend(make_a3_group(rng, hops, scenario, family, group_id)
                                if args.relations == "a3" else
                                make_group(rng, hops, scenario, family, group_id,
                                           relations, args.legacy_costs))
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = {
        "status": "prototype_controls_only_not_an_ERGT_result",
        "seed": args.seed,
        "relations": args.relations,
        "legacy_costs": args.legacy_costs,
        "relation_design_note": (
            "A3 is abelian: typed pairs use different relation multisets because equal multisets cannot have different products"
            if args.relations == "a3" else
            "S3 pairs use equal relation multisets in different orders with different products"
        ),
        "groups_per_cell": args.groups_per_cell,
        "data_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        **score(rows),
    }
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    args.summary.write_text(rendered, encoding="utf-8")
    with args.curves.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "family", "hops", "support", "radius", "examples", "accuracy",
            "abstain_coverage", "answered_examples", "accuracy_on_answered", "parse_coverage",
        ))
        writer.writeheader()
        for family in FAMILIES:
            for hops in HOPS:
                for support in ("supported", "unsupported"):
                    cell = summary["depth_curves_by_family_hops_support"][f"{family}/hop_{hops}/{support}"]
                    for radius in RADII:
                        writer.writerow({
                            "family": family, "hops": hops, "support": support,
                            "radius": radius, "examples": cell["examples"],
                            **cell["radii"][str(radius)],
                        })
    print(json.dumps({
        "examples": summary["examples"],
        "data_sha256": summary["data_sha256"],
        "supported_controls": summary["by_support"]["supported"]["controls"],
        "decoupled_by_scenario_bypass": summary["decoupled_by_scenario_bypass"],
        "summary": str(args.summary),
    }, indent=2))


if __name__ == "__main__":
    main()
