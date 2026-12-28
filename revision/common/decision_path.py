"""Decision path of ERGT: replay, fact edits, action resolution and the reachability gate.

Every number is computed from one forward pass per row of the four ERGT checkpoints
(revision/results/p2_kernel_swap/kernel_identity/seed_*), on dev_short and on the
32-hop rows of dev_long. Stored outputs: revision/results/decision_path/.

    python -m revision.common.decision_path summary                    # tables from the stored rows
    python -m revision.common.decision_path rows --seed 21101 --split dev_short
    python -m revision.common.decision_path rows --seed 21101 --split dev_long --hops 32 \
        --intervention no_multiscale_backbone
    python -m revision.common.decision_path edits --seed 21101
    python -m revision.common.decision_path summary --root verify_out/decision_path

`rows` and `edits` write to verify_out/decision_path/ unless --out is given, and never
overwrite the stored outputs. On CPU, dev_short takes about 5 minutes per seed and the
32-hop rows of dev_long about 50 minutes per seed.

Columns of rows.csv:
  pred                              decision of the path-consistent rule (the reported decision)
  replay_answer, replay_costs_match decision and both candidate costs of a separately written
                                    solver (explicit walk enumeration, S3 composition) run on the
                                    printed list of predicted facts
  gold_replay_matches               the same solver on the gold facts agrees with the label
  n_round_cell_moved_by_world       admitted events whose measured action differs from the
                                    measured local action (world term moved the action cell)
  pred_continuous_action            decision with the unrounded action (local + world term)
  pred_local_action_only            decision with the unrounded local action and no world term
  pred_world_gate_open              decision with every event's world reachability gate open
  closure_steps_executed, closure_fixed_point
                                    relaxation steps of the geodesic closure (budget 40) and
                                    whether it reached its fixed point
  remaining columns                 reading of each fact compared with the gold facts
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from .paths import REPO, RESULTS, SEEDS, setup_imports

setup_imports()

from review_controls import a3_dataset  # noqa: E402
from review_controls.a3_decision_rules import decide_both, predicted_graph, ID_TO_A3, STATE_TO_A3  # noqa: E402
from review_controls.a3_training_input import convert_row  # noqa: E402
from review_controls.eval_checkpoint_rules import field_matches  # noqa: E402
from review_controls.prototype_benchmark import A3_SURFACES, IDENTITY, compose, parse_raw, solve  # noqa: E402
from ergt_reviewer.matched_data import collate_matched_topology_examples  # noqa: E402
from . import a3_eval  # noqa: E402

MAIN = RESULTS / "p2_kernel_swap" / "kernel_identity"
STORED = RESULTS / "decision_path"
INF = float("inf")


def reference_solve(edges, source, pair, boundaries, *, max_hops, mass_floor, deficit_ceiling, margin,
                    budget=2_000_000):
    """Path-consistent solver by explicit enumeration of walks (candidates absorbing)."""
    names = {source, *pair, *(n for e in edges for n in (e.source, e.target))}
    limit = min(int(max_hops), len(names) - 1)
    out = defaultdict(list)
    for edge in edges:
        out[edge.source].append(edge)
    costs = [INF, INF]
    stack = [(source, IDENTITY, 0.0, 1.0, 0.0, 0)]
    expanded = 0
    while stack:
        node, relation, action, mass, deficit, depth = stack.pop()
        if depth > 0 and node in pair:
            for side in (0, 1):
                if (pair[side] == node and relation == boundaries[side] and mass >= mass_floor - 1e-9
                        and deficit <= deficit_ceiling + 1e-9):
                    costs[side] = min(costs[side], action)
            continue
        if depth == limit:
            continue
        for edge in out[node]:
            expanded += 1
            if expanded > budget:
                return {"answer": None, "costs": costs, "budget_exceeded": True}
            stack.append((edge.target, compose(edge.relation, relation), action + edge.action,
                          mass * edge.transmission * edge.terminal, deficit + edge.deficit, depth + 1))
    if costs[0] == costs[1] or (costs[0] < INF and costs[1] < INF and abs(costs[0] - costs[1]) < margin):
        answer = 2
    else:
        answer = 0 if costs[0] < costs[1] else 1
    return {"answer": answer, "costs": costs, "budget_exceeded": False}


def gold_facts(example):
    from review_controls.prototype_benchmark import Edge
    base = example.base
    names = base.tokens
    pair = tuple(names[p] for p in base.candidate_positions)
    edges = [Edge(names[t.source_position], names[t.target_position], ID_TO_A3[t.relation_id], p.action_cost,
                  p.transmission, p.boundary_deficit, p.terminal_capacity if names[t.target_position] in pair else 1.0)
             for t, p in zip(base.edges, example.physical_edges) if p.cone_admissible]
    return edges, names[base.source_position], pair, tuple(STATE_TO_A3[v] for v in base.boundary_labels)


def _variant(outputs, config, **changes):
    view = dict(outputs)
    view.update(changes)
    return decide_both(view, config).path_consistent[0]


def _admitted(outputs, config):
    presence = outputs["event_presence"][0]
    relation = torch.cat(((1.0 - presence).unsqueeze(-1), outputs["event_relation_probability"][0]), dim=-1).argmax(-1)
    return ((presence >= config.event_presence_floor) & (relation > 0) & (outputs["event_world_gate"][0] > 0.0)
            & (outputs["event_cone"][0] >= 0.5))


def _write(out_dir: Path, records: list[dict], meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "rows.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _target(args, name: str) -> Path:
    root = Path(args.out) if args.out else REPO / "verify_out" / "decision_path"
    target = root / name / f"seed_{args.seed}"
    if STORED in target.resolve().parents or target.resolve() == STORED:
        raise SystemExit("refusing to overwrite the stored outputs; pass another --out")
    return target


def cmd_rows(args) -> None:
    torch.set_num_threads(args.threads)
    model, tokenizer, seed, _variant_name, device, sha = a3_eval.load_model(MAIN / f"seed_{args.seed}")
    config = model.config
    rows = a3_dataset.load_split(args.split, purpose=a3_dataset.PURPOSE[args.split], seed=seed)
    if args.hops:
        rows = [r for r in rows if int(r["hops"]) in args.hops]
    if args.limit:
        rows = rows[:args.limit]
    runner = a3_eval.Intervened(model, args.intervention)
    name = args.split + (f"_hop{'_'.join(map(str, args.hops))}" if args.hops else "") + \
        ("" if args.intervention == "full" else f"_{args.intervention}")
    records, started = [], time.time()
    for raw in rows:
        example = convert_row(raw)
        batch = collate_matched_topology_examples([example], tokenizer).to(device)
        with torch.inference_mode():
            outputs = runner(**batch.model_inputs())
            main = decide_both(outputs, config)
            continuous = _variant(outputs, config, event_hard_action=outputs["event_action"].clamp_min(0.0))
            local = _variant(outputs, config, event_hard_action=outputs["event_local_action"].clamp_min(0.0))
            gate_open = _variant(outputs, config, event_world_gate=torch.ones_like(outputs["event_world_gate"]))
        admitted = _admitted(outputs, config)
        moved = (outputs["event_hard_action"][0] != outputs["event_local_registered_action"][0]) & admitted
        residual = outputs["event_world_hard_action_residual"][0][admitted]
        settings = dict(max_hops=config.max_hops, mass_floor=config.terminal_mass_floor,
                        deficit_ceiling=config.boundary_deficit_ceiling, margin=config.action_margin)
        replay = reference_solve(*predicted_graph(outputs, config, 0), **settings)
        gold_replay = reference_solve(*gold_facts(example), **settings)
        costs = main.path_candidate_valid_action[0]
        fields = {k: v for k, v in field_matches(outputs, 0, example, config).items()
                  if k not in ("gate_terminal_details", "pred_roles", "gold_roles")}
        records.append({
            "seed": seed, "split": args.split, "intervention": args.intervention,
            "example_id": example.example_id, "group_id": raw["group_id"], "scenario": raw["scenario"],
            "hops": int(raw["hops"]), "bypass": int(raw["bypass"]), "gold": example.answer_id,
            "pred": main.path_consistent[0], "pred_continuous_action": continuous,
            "pred_local_action_only": local, "pred_world_gate_open": gate_open,
            "n_admissible_events": int(admitted.sum()), "n_round_cell_moved_by_world": int(moved.sum()),
            "max_abs_world_residual_scaled": float((config.world_action_scale * residual.abs()).max())
            if residual.numel() else 0.0,
            "replay_answer": replay["answer"], "replay_budget_exceeded": int(replay["budget_exceeded"]),
            "replay_matches": int(replay["answer"] == main.path_consistent[0]),
            "replay_costs_match": int(all((a is None and b == INF) or (a is not None and b != INF and abs(a - b) < 1e-6)
                                          for a, b in zip(costs, replay["costs"]))),
            "gold_replay_answer": gold_replay["answer"],
            "gold_replay_matches": int(gold_replay["answer"] == example.answer_id),
            "cost_a": "" if costs[0] is None else costs[0], "cost_b": "" if costs[1] is None else costs[1],
            "closure_steps_executed": int(outputs["geodesic_closure_steps_executed"]),
            "closure_step_budget": int(outputs["geodesic_closure_step_budget"]),
            "closure_fixed_point": int(outputs["geodesic_closure_fixed_point_reached"]),
            **fields,
        })
    _write(_target(args, name), records, {"checkpoint_sha256": sha, "split": args.split, "hops": args.hops,
                                          "intervention": args.intervention, "rows": len(records),
                                          "seconds": round(time.time() - started, 1)})
    print(f"{name} seed {seed}: {len(records)} rows")


def _on_path(edges, source, pair):
    out, into = defaultdict(list), defaultdict(list)
    for i, e in enumerate(edges):
        out[e.source].append(i)
        into[e.target].append(i)
    reach, frontier = {source}, [source]
    while frontier:
        node = frontier.pop()
        if node in pair and node != source:
            continue
        for i in out[node]:
            if edges[i].target not in reach:
                reach.add(edges[i].target)
                frontier.append(edges[i].target)
    co, frontier = set(pair), list(pair)
    while frontier:
        node = frontier.pop()
        for i in into[node]:
            if edges[i].source not in co and edges[i].source not in pair:
                co.add(edges[i].source)
                frontier.append(edges[i].source)
    return [i for i, e in enumerate(edges) if e.source in reach and e.source not in pair and e.target in co]


def _edit(raw_text: str, fact: int, *, relation=None, action=None) -> str:
    tokens = raw_text.split()
    start = tokens.index(";") + 2 + 9 * fact
    if relation is not None:
        tokens[start + 1] = relation
    if action is not None:
        tokens[start + 3] = action
    return " ".join(tokens)


def cmd_edits(args) -> None:
    """Change one fact in the raw text; the new label comes from the control solver on the edited text."""
    torch.set_num_threads(args.threads)
    model, tokenizer, seed, *_ = a3_eval.load_model(MAIN / f"seed_{args.seed}")
    config = model.config
    rows = a3_dataset.load_split("dev_short", purpose=a3_dataset.PURPOSE["dev_short"], seed=seed)
    actions = sorted(int(t.removeprefix("action_")) for t in tokenizer.token_to_id
                     if t.startswith("action_") and t.removeprefix("action_").isdigit())
    rng = random.Random(seed + 17)
    surfaces = sorted(A3_SURFACES.values())

    def predict(row):
        example = convert_row(row)
        with torch.inference_mode():
            return decide_both(model(**collate_matched_topology_examples([example], tokenizer).model_inputs()),
                               config).path_consistent[0]

    records, started = [], time.time()
    for raw in rows:
        edges, source, pair, _bounds = parse_raw(raw["raw_text"])
        on_path = _on_path(edges, source, pair)
        off_path = [i for i in range(len(edges)) if i not in on_path]
        plans = []
        if on_path:
            i = rng.choice(on_path)
            plans.append(("on_path_relation", i, {"relation": rng.choice(
                [s for s in surfaces if s != A3_SURFACES[edges[i].relation]])}))
            j = rng.choice(on_path)
            other = [a for a in actions if a != edges[j].action and a != 0]
            plans.append(("on_path_action", j, {"action": f"action_{max(other)}" if edges[j].action < max(other)
                                                 else f"action_{min(other)}"}))
        if off_path:
            k = rng.choice(off_path)
            plans.append(("off_path_relation", k, {"relation": rng.choice(
                [s for s in surfaces if s != A3_SURFACES[edges[k].relation]])}))
        before = predict(raw) if plans else None
        for kind, fact, change in plans:
            text = _edit(raw["raw_text"], fact, **change)
            label = solve(*parse_raw(text))
            after = predict({**raw, "raw_text": text, "answer_id": label, "pair_id": raw["pair_id"] + f":edit_{kind}"})
            records.append({
                "seed": seed, "example_id": f"{raw['pair_id']}:edit_{kind}:bypass_{int(raw['bypass'])}", "scenario": raw["scenario"],
                "hops": int(raw["hops"]), "edit": kind, "fact_index": fact, "change": json.dumps(change),
                "gold_before": raw["answer_id"], "gold_after": label, "pred_before": before, "pred_after": after,
                "gold_changed": int(label != raw["answer_id"]), "pred_changed": int(after != before),
                "correct_after": int(after == label), "correct_before": int(before == raw["answer_id"]),
            })
    _write(_target(args, "edits_dev_short"), records, {"rows": len(records), "seconds": round(time.time() - started, 1)})
    print(f"edits seed {seed}: {len(records)} edited rows")


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def cmd_summary(args) -> None:
    root = Path(args.root) if args.root else STORED
    lines = [f"# Decision path of ERGT (from `{root}`)", ""]
    runs = sorted(p.name for p in root.glob("*") if p.is_dir() and not p.name.startswith("edits"))
    lines += ["| Rows | Seed | Rows | Supported correct | Replay = model (answer, costs) | Gold replay = label "
              "| Action cells moved by world term | Changed: continuous action | Changed: local action only "
              "| Changed: gate open | Supported correct, gate open | Closure fixed point (max steps) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in runs:
        for seed_dir in sorted((root / run).glob("seed_*")):
            rows = _read(seed_dir / "rows.csv")
            sup = [r for r in rows if r["gold"] in ("0", "1")]
            lines.append(
                f"| {run} | {seed_dir.name[5:]} | {len(rows)} | {sum(r['pred'] == r['gold'] for r in sup)}/{len(sup)} "
                f"| {sum(int(r['replay_matches']) for r in rows)}, {sum(int(r['replay_costs_match']) for r in rows)} "
                f"| {sum(int(r['gold_replay_matches']) for r in rows)} "
                f"| {sum(int(r['n_round_cell_moved_by_world']) for r in rows)} of {sum(int(r['n_admissible_events']) for r in rows)} "
                f"| {sum(r['pred_continuous_action'] != r['pred'] for r in rows)} "
                f"| {sum(r['pred_local_action_only'] != r['pred'] for r in rows)} "
                f"| {sum(r['pred_world_gate_open'] != r['pred'] for r in rows)} "
                f"| {sum(r['pred_world_gate_open'] == r['gold'] for r in sup)}/{len(sup)} "
                f"| {sum(int(r['closure_fixed_point']) for r in rows)}/{len(rows)} ({max(int(r['closure_steps_executed']) for r in rows)}) |")
    edits = root / "edits_dev_short"
    if edits.exists():
        lines += ["", "## Fact edits (dev_short; rows answered correctly before the edit)", "",
                  "| Edit | Seed | Label changed: model followed | Label not changed: model kept its answer |",
                  "| --- | ---: | ---: | ---: |"]
        for seed_dir in sorted(edits.glob("seed_*")):
            rows = _read(seed_dir / "rows.csv")
            for kind in ("on_path_relation", "on_path_action", "off_path_relation"):
                part = [r for r in rows if r["edit"] == kind and int(r["correct_before"])]
                changed = [r for r in part if int(r["gold_changed"])]
                kept = [r for r in part if not int(r["gold_changed"])]
                lines.append(f"| {kind} | {seed_dir.name[5:]} | {sum(int(r['correct_after']) for r in changed)}/{len(changed)} "
                             f"| {sum(int(r['correct_after']) for r in kept)}/{len(kept)} |")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--seed", type=int, required=True, choices=SEEDS)
    r.add_argument("--split", default="dev_short", choices=("dev_short", "dev_long"))
    r.add_argument("--intervention", default="full", choices=("full", "no_multiscale_backbone"))
    r.add_argument("--hops", type=int, nargs="*")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--out", default="")
    e = sub.add_parser("edits")
    e.add_argument("--seed", type=int, required=True, choices=SEEDS)
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--out", default="")
    s = sub.add_parser("summary")
    s.add_argument("--root", default="")
    args = parser.parse_args()
    {"rows": cmd_rows, "edits": cmd_edits, "summary": cmd_summary}[args.command](args)


if __name__ == "__main__":
    main()
