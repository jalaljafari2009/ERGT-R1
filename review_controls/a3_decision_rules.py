"""Apply the original and path-consistent decisions to identical model outputs."""

from __future__ import annotations

from dataclasses import dataclass

if __package__:
    from .a3_training_input import RUNTIME  # imports the ERGT runtime read-only
    from .constrained_replica import constrained_replica
    from .prototype_benchmark import Edge
else:
    from a3_training_input import RUNTIME
    from constrained_replica import constrained_replica
    from prototype_benchmark import Edge

from ergt_reviewer.native_solver import hard_solutions_from_outputs

ID_TO_A3 = {1: (1, 2, 0), 2: (2, 0, 1), 3: (0, 1, 2)}
STATE_TO_A3 = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


@dataclass(frozen=True)
class PairedDecisions:
    original: tuple[int, ...]
    path_consistent: tuple[int, ...]
    path_state_counts: tuple[int, ...]
    original_candidate_action: tuple[tuple[float, float], ...]
    original_candidate_supported: tuple[tuple[bool, bool], ...]
    original_candidate_payload: tuple[tuple[float, float], ...]
    original_candidate_deficit: tuple[tuple[float, float], ...]
    path_candidate_valid_action: tuple[tuple[float | None, float | None], ...]


def predicted_graph(outputs, config, row: int):
    """Decode exactly the active event graph used by the path-consistent rule."""
    import torch
    presence = outputs["event_presence"][row]
    relation_full = torch.cat(((1.0 - presence).unsqueeze(-1),
                               outputs["event_relation_probability"][row]), dim=-1)
    relation = relation_full.argmax(dim=-1)
    admissible = (presence >= config.event_presence_floor) & (relation > 0)
    admissible &= outputs["event_world_gate"][row] > 0.0
    admissible &= outputs["event_cone"][row] >= 0.5
    role_complete = outputs["role_contract_complete"].bool()
    admissible &= role_complete if role_complete.ndim == 0 else role_complete[row]
    names = lambda index: f"token_{int(index)}"
    source = names(outputs["source_logits"][row].argmax(dim=-1))
    pair = tuple(names(index) for index in outputs["candidate_logits"][row].argmax(dim=-1).tolist())
    boundaries = tuple(STATE_TO_A3[int(value)] for value in
                       outputs["boundary_logits"][row].argmax(dim=-1).tolist())
    edges = []
    for event in torch.where(admissible)[0].tolist():
        src = names(outputs["event_source_index"][row, event])
        dst = names(outputs["event_target_index"][row, event])
        action = float(outputs["event_hard_action"][row, event])
        transmission = float(outputs["event_measured_transmission_pair"][row, event])
        deficit = float(outputs["event_measured_boundary_deficit_pair"][row, event])
        terminal = float(outputs["event_measured_terminal_mass_pair"][row, event]) if dst in pair else 1.0
        if action < 0 or deficit < 0 or not 0 <= transmission <= 1 or not 0 <= terminal <= 1:
            raise ValueError("predicted physical field outside path-consistent solver domain")
        edges.append(Edge(src, dst, ID_TO_A3[int(relation[event])], action,
                          transmission, deficit, terminal))
    return edges, source, pair, boundaries


def decide_both(outputs, config, *, max_states=200_000) -> PairedDecisions:
    """Decode one output dictionary once, then run both decision semantics.

    `original` is the base model's exact hard decision. The second rule uses
    the same predicted events, role indices and measured physical fields, but
    preserves action, payload and deficit on one path. Gold labels are never
    consulted. A state-budget overflow is an explicit error, not an abstain.
    """
    import torch
    with torch.no_grad():
        native, _generic = hard_solutions_from_outputs(outputs, config)
        source = outputs["source_logits"].argmax(dim=-1)
        candidates = outputs["candidate_logits"].argmax(dim=-1)
        if candidates.ndim != 2 or candidates.shape[1] != 2:
            raise ValueError("candidate_logits must decode to [batch, 2]")
        answers, sizes, costs = [], [], []
        for row in range(source.shape[0]):
            edges, graph_source, pair, boundaries = predicted_graph(outputs, config, row)
            result = constrained_replica(
                edges, graph_source, pair, boundaries,
                terminal_mass_floor=config.terminal_mass_floor,
                boundary_deficit_ceiling=config.boundary_deficit_ceiling,
                action_margin=config.action_margin, max_hops=config.max_hops,
                max_states=max_states,
            )
            answers.append(result["answer"])
            sizes.append(result["n_reachable_states"])
            costs.append(tuple(result["candidate_valid_action"]))
        return PairedDecisions(
            original=tuple(native.answer_ids.tolist()),
            path_consistent=tuple(answers), path_state_counts=tuple(sizes),
            original_candidate_action=tuple(tuple(map(float, pair)) for pair in native.candidate_action.tolist()),
            original_candidate_supported=tuple(tuple(map(bool, pair)) for pair in native.candidate_supported.tolist()),
            original_candidate_payload=tuple(tuple(map(float, pair)) for pair in native.candidate_payload_mass.tolist()),
            original_candidate_deficit=tuple(tuple(map(float, pair)) for pair in native.candidate_boundary_deficit.tolist()),
            path_candidate_valid_action=tuple(costs),
        )


def single_path_gold(example, config):
    """Apply the same path-consistent rule to a gold sidecar, without a model."""
    base = example.base
    names = base.tokens
    pair = tuple(names[position] for position in base.candidate_positions)
    edges = []
    for typed, physical in zip(base.edges, example.physical_edges):
        if not physical.cone_admissible:
            continue
        target = names[typed.target_position]
        edges.append(Edge(
            names[typed.source_position], target, ID_TO_A3[typed.relation_id],
            physical.action_cost, physical.transmission, physical.boundary_deficit,
            physical.terminal_capacity if target in pair else 1.0,
        ))
    return constrained_replica(
        edges, names[base.source_position], pair,
        tuple(STATE_TO_A3[value] for value in base.boundary_labels),
        terminal_mass_floor=config.terminal_mass_floor,
        boundary_deficit_ceiling=config.boundary_deficit_ceiling,
        action_margin=config.action_margin, max_hops=config.max_hops,
    )
