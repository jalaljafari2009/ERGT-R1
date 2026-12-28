"""Path-consistent A3 solver with a discrete product state for payload.

This audit solver targets the prototype's finite DAGs. It retains min action
per (node, Z3 register, capped deficit, exact payload product). Candidate
nodes are absorbing, as in prototype_benchmark.solve().
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction

if __package__:
    from .native_solver_adapter import A3_TO_Z3
else:
    from native_solver_adapter import A3_TO_Z3


def constrained_replica(edges, source, candidates, boundaries, *,
                        terminal_mass_floor=0.50, boundary_deficit_ceiling=1.00,
                        action_margin=0.0, max_hops=None, max_states=None):
    names = {source, *candidates, *(name for edge in edges for name in (edge.source, edge.target))}
    outgoing = defaultdict(list)
    for edge in edges:
        if edge.action < 0 or edge.deficit < 0:
            raise ValueError("prototype requires nonnegative action and deficit")
        outgoing[edge.source].append(edge)
    deficit_cap = int(boundary_deficit_ceiling) + 1
    mass_floor = Fraction(str(terminal_mass_floor))
    initial = (source, 0, 0, Fraction(1))
    best = {initial: 0}
    frontier = {initial: 0}
    expanded = 0
    # On the prototype DAGs every simple source-to-candidate path has < N edges.
    for _ in range(len(names) - 1 if max_hops is None else min(max_hops, len(names) - 1)):
        next_frontier = {}
        for (node, register, deficit, payload), action in frontier.items():
            if node in candidates:
                continue
            for edge in outgoing[node]:
                expanded += 1
                target = (
                    edge.target,
                    (register + A3_TO_Z3[edge.relation][1]) % 3,
                    min(deficit_cap, deficit + edge.deficit),
                    payload * Fraction(str(edge.transmission)) * Fraction(str(edge.terminal)),
                )
                next_action = action + edge.action
                if next_action < best.get(target, float("inf")):
                    best[target] = next_action
                    next_frontier[target] = next_action
                    if max_states is not None and len(best) > max_states:
                        raise RuntimeError("path-consistent state budget exceeded")
        if not next_frontier:
            break
        frontier = next_frontier
    costs = [float("inf"), float("inf")]
    for (node, register, deficit, payload), action in best.items():
        for side, candidate in enumerate(candidates):
            if (node == candidate and register == A3_TO_Z3[boundaries[side]][1]
                    and deficit <= boundary_deficit_ceiling and payload >= mass_floor):
                costs[side] = min(costs[side], action)
    answer = 2 if (costs[0] == costs[1] or
                   (all(cost < float("inf") for cost in costs) and
                    abs(costs[0] - costs[1]) < action_margin)) else (0 if costs[0] < costs[1] else 1)
    levels = {state[3] for state in best}
    return {"answer": answer, "candidate_valid_action": [None if cost == float("inf") else cost
                                                        for cost in costs],
            "n_reachable_states": len(best), "n_payload_levels": len(levels),
            "grid_states": len(names) * 3 * (deficit_cap + 1) * len(levels),
            "n_expanded_edges": expanded}
