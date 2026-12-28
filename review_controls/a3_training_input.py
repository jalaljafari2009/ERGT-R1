"""Convert A3 rows to the ERGT-43 *data* contract.

Only local event and physical targets are emitted. No chosen chain, predecessor,
or unique candidate-register target is created. The runtime package is imported
read-only; all adaptation stays in review_controls.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

if __package__:
    from . import a3_dataset
    from .prototype_benchmark import A3_STATES, parse_raw, path_states, solve
    from .native_solver_adapter import A3_TO_Z3
else:
    import a3_dataset
    from prototype_benchmark import A3_STATES, parse_raw, path_states, solve
    from native_solver_adapter import A3_TO_Z3

RUNTIME = Path(__file__).resolve().parents[1] / "ergt_runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from ergt_reviewer.data_schema import DynamicTypedEdge, ERGT35Example, TrainOnlyTokenizer
from ergt_reviewer.matched_data import MatchedTopologyExample, PhysicalEdgeCondition

SURFACE_TO_RELATION = {"raises": 1, "shifts": 2, "keeps": 3}
MAX_WITH_DISTRACTORS = 760


def convert_row(row: dict, *, add_distractors: bool = False) -> MatchedTopologyExample:
    raw = row["raw_text"]
    tokens = raw.split()
    if len(tokens) + (16 if add_distractors else 0) > MAX_WITH_DISTRACTORS:
        raise ValueError(f"A3 row exceeds {MAX_WITH_DISTRACTORS} tokens: {row['pair_id']}")
    header_end = tokens.index(";")
    if tokens[0] != "nodes" or tokens[header_end + 1] != "facts":
        raise ValueError("bad A3 header")
    header_names = tokens[1:header_end]
    if len(header_names) != len(set(header_names)):
        raise ValueError("duplicate canonical entity in A3 header")
    canonical = {name: index + 1 for index, name in enumerate(header_names)}
    edges, source, candidates, boundaries = parse_raw(row["raw_text"])
    if any(name not in canonical for name in (source, *candidates)):
        raise ValueError("query name missing from header")
    query_at = tokens.index("query", header_end + 2)
    fact_start = header_end + 2
    if (query_at - fact_start) != 9 * len(edges):
        raise ValueError("fact count mismatch")
    typed = []
    physical = []
    for index, edge in enumerate(edges):
        start = fact_start + index * 9
        event = tokens[start:start + 9]
        if event[0] != edge.source or event[2] != edge.target or event[-1] != ";":
            raise ValueError("fact parsing mismatch")
        relation_id = SURFACE_TO_RELATION[event[1]]
        if relation_id != A3_TO_Z3[edge.relation][0]:
            raise ValueError("A3 relation mapping mismatch")
        src, dst = canonical[edge.source], canonical[edge.target]
        typed.append(DynamicTypedEdge(src, dst, relation_id))
        physical.append(PhysicalEdgeCondition(
            source_position=src, target_position=dst, relation_id=relation_id,
            event_anchor_position=start + 1, action_cost=edge.action,
            cone_admissible=event[4] == "cone_open", transmission=edge.transmission,
            boundary_deficit=edge.deficit, terminal_capacity=edge.terminal,
        ))
    boundary_states = tuple(A3_TO_Z3[value][1] for value in boundaries)
    paths = path_states(edges, source, candidates)
    registers = tuple(
        boundary_states[side] if any(
            register == boundaries[side] and mass >= 0.5 and deficit <= 1
            for register, _action, mass, deficit in paths[side]
        ) else -1 for side in (0, 1)
    )
    gold = solve(edges, source, candidates, boundaries)
    if gold != row["answer_id"]:
        raise ValueError("row label differs from solve()")
    base = ERGT35Example(
        example_id=f"{row['pair_id']}:bypass_{int(row['bypass'])}",
        split=row["split"], raw_text=raw,
        tokens=tuple(tokens), entity_positions=tuple(range(1, header_end)),
        edges=tuple(typed), source_position=canonical[source],
        candidate_positions=tuple(canonical[name] for name in candidates),
        boundary_labels=boundary_states, answer_id=gold,
        candidate_registers=registers,
        metadata={key: row[key] for key in ("group_id", "family", "scenario", "hops", "bypass")},
    )
    topology = hashlib.sha256(repr(tuple((e.source_position, e.target_position) for e in typed)).encode()).hexdigest()
    operators = hashlib.sha256(repr(tuple((e.source_position, e.target_position, e.relation_id) for e in typed)).encode()).hexdigest()
    # The runtime scenario enumeration names its own generator, not A3's. Keep
    # the A3 scenario in metadata and use a valid wrapper tag solely for collation.
    result = MatchedTopologyExample(
        base=base, physical_edges=tuple(physical), pair_id=row["pair_id"],
        scenario="combined_long_horizon", counterfactual_variant=int(row["bypass"]),
        topology_sha256=topology, operator_sha256=operators,
    )
    if add_distractors:
        from ergt_reviewer.fair_data_v9 import append_training_distractors
        result = append_training_distractors((result,), 16)[0]
    return result


def fit_train_only_tokenizer(seed: int = a3_dataset.STUDY_SEEDS[0], *, hash_bucket_count: int = 128):
    """Fit from train only. This function cannot select a test filename."""
    rows = a3_dataset.load_split("train", purpose="training", seed=seed)
    examples = [convert_row(row, add_distractors=True).base for row in rows]
    return TrainOnlyTokenizer.fit(examples, hash_bucket_count=hash_bucket_count)


def load_converted_split(split: str, *, seed: int, purpose: str, add_distractors: bool = False):
    rows = a3_dataset.load_split(split, purpose=purpose, seed=seed)
    if add_distractors and split != "train":
        raise PermissionError("training distractor augmentation is train-only")
    return [convert_row(row, add_distractors=add_distractors) for row in rows]
