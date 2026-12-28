"""Reconstruct the four E9 tables from stored A3 development evaluations.

Run with Python 3.11+ from an extracted reviewer package. No model is run.
The default writes to verify_out/evidence/. Use --check to compare the
reconstructed tables with evidence/ in memory without writing any files.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("revision/results")
DATA = RESULTS / "decision_path"
HIST = RESULTS / "p5_supplementary/graph_interventions/kernel_identity"
SHORT = "dev_short"
LONG = "dev_long_hop32"
REMOVED = LONG + "_no_multiscale_backbone"
EDITS = "edits_dev_short"
SEEDS = ("21101", "22307", "23509", "24733")
KINDS = ("on_path_relation", "on_path_action", "off_path_relation")


def require(test, location):
    if not test:
        raise ValueError(f"Inconsistent stored data at {location}")


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(rows):
    result = {r["example_id"]: r for r in rows}
    require(len(result) == len(rows), "duplicate example ID")
    return result


def load(panel, seed):
    folder = DATA / panel / f"seed_{seed}"
    run = json.loads((ROOT / folder / "run.json").read_text(encoding="utf-8"))
    src = folder / "rows.csv"
    rows = read_csv(src)
    require(len(rows) == run["rows"] and all(r["seed"] == seed for r in rows), src)
    by_id = index(rows)
    for r in rows:
        r["_source"] = src.as_posix()
    if panel == EDITS:
        return by_id

    split = SHORT if panel == SHORT else "dev_long"
    mode = "no_multiscale_backbone" if panel == REMOVED else "full"
    require(run["split"] == split and run["intervention"] == mode, src)
    hist = HIST / f"seed_{seed}" / split / mode / "rows.csv"
    archived = index([r for r in read_csv(hist) if split == SHORT or r["hops"] == "32"])
    require(by_id.keys() == archived.keys(), hist)
    for key, r in by_id.items():
        h = archived[key]
        require((r["gold"], r["pred"]) == (h["gold_answer"], h["pred_single_path"]), key)
        require(r["all_edges_correct"] == h["all_edges_correct"] and
                h["role_contract_complete"] == "1", key)
        require((r["replay_answer"] == r["pred"]) == bool(int(r["replay_matches"])), key)
        require((r["gold_replay_answer"] == r["gold"]) == bool(int(r["gold_replay_matches"])), key)
        r["_roles_ok"] = all(h[k] == "1" for k in
                             ("source_correct", "candidates_correct", "boundaries_correct"))
        r["_rejected"] = int(h["n_world_gate_rejected_gold"]) > 0
        r["_hist"] = hist.as_posix()
    return by_id


def collect():
    groups = {p: [] for p in (SHORT, LONG, REMOVED, EDITS)}
    for seed in SEEDS:
        short, long, removed, edits = (load(p, seed) for p in groups)
        require(long.keys() == removed.keys(), seed)
        for k, r in removed.items():
            ref = long[k]
            require(r["gold"] == ref["gold"], k)
            r["_intact"] = ref["pred"]
            r["_reference"] = ref["_source"]
        for k, r in edits.items():
            require(r["edit"] in KINDS, k)
            identifier = k.replace(":edit_" + r["edit"] + ":", ":")
            r["_original"] = identifier
            orig = short[identifier]
            for item in ("pred", "gold"):
                require(r[item + "_before"] == orig[item], k)
                changed = r[item + "_before"] != r[item + "_after"]
                require(int(r[item + "_changed"]) == changed, k)
            for time in ("before", "after"):
                require(int(r["correct_" + time]) == (r["pred_" + time] == r["gold_" + time]), k)
        for panel, data in zip(groups, (short, long, removed, edits)):
            groups[panel].extend(data.values())
    return groups


def by_seed(rows):
    for s in SEEDS:
        yield s, [r for r in rows if r["seed"] == s]
    yield "pooled", rows


def path_if_single(rows, name="_source"):
    sources = {r[name] for r in rows}
    return next(iter(sources)) if len(sources) == 1 else ""


def replay(panel, seed, rows):
    return dict(panel=panel, seed=seed, evaluations=len(rows),
                inputs=len({(r["seed"], r["example_id"]) for r in rows}),
                decision_matches=sum(r["pred"] == r["replay_answer"] for r in rows),
                both_costs_match=sum(int(r["replay_costs_match"]) for r in rows),
                joint_matches=sum(r["pred"] == r["replay_answer"] and
                                  r["replay_costs_match"] == "1" for r in rows),
                budget_exceeded=sum(int(r["replay_budget_exceeded"]) for r in rows),
                gold_replay_matches_label=sum(r["gold_replay_answer"] == r["gold"] for r in rows),
                model_correct_including_rejections=sum(r["pred"] == r["gold"] for r in rows),
                source=path_if_single(rows))


def edits(kind, seed, rows):
    eligible = [r for r in rows if r["pred_before"] == r["gold_before"]]
    changed = [r for r in eligible if r["gold_after"] != r["gold_before"]]
    stable = [r for r in eligible if r["gold_after"] == r["gold_before"]]
    return dict(edit=kind, seed=seed, recorded=len(rows),
                base_inputs=len({r["_original"] for r in rows}),
                excluded_incorrect_before=len(rows) - len(eligible), eligible=len(eligible),
                eligible_inputs=len({r["_original"] for r in eligible}),
                label_changed=len(changed),
                followed_new_label=sum(r["pred_after"] == r["gold_after"] for r in changed),
                label_unchanged=len(stable),
                kept_correct_answer=sum(r["pred_after"] == r["pred_before"] for r in stable),
                source=path_if_single(rows))


def action(panel, seed, rows):
    changed = [r for r in rows if r["pred_continuous_action"] != r["pred"]]
    lost = [r for r in changed if r["pred"] == r["gold"]]
    return dict(panel=panel, seed=seed, evaluations=len(rows),
                admitted_events=sum(int(r["n_admissible_events"]) for r in rows),
                cells_moved=sum(int(r["n_round_cell_moved_by_world"]) for r in rows),
                max_abs_correction=max(float(r["max_abs_world_residual_scaled"]) for r in rows),
                local_only_changes=sum(r["pred_local_action_only"] != r["pred"] for r in rows),
                continuous_changes=len(changed), new_errors=len(lost),
                new_false_accepts=sum(r["gold"] == "2" for r in lost),
                new_wrong_candidates=sum(r["gold"] != "2" and r["pred_continuous_action"] != "2"
                                         for r in lost),
                new_abstentions=sum(r["pred_continuous_action"] == "2" for r in lost),
                errors_corrected=sum(r["pred_continuous_action"] == r["gold"] for r in changed),
                source=path_if_single(rows))


def gate(panel, seed, rows):
    sup = [r for r in rows if r["gold"] != "2"]
    failed = [r for r in rows if r["pred"] != r["gold"]]
    edges_ok = [r for r in failed if r["all_edges_correct"] == "1"]
    exact = [r for r in edges_ok if r["gold"] != "2" and r["_roles_ok"]]
    require(len({r["closure_step_budget"] for r in rows}) == 1, panel)
    return dict(panel=panel, seed=seed, evaluations=len(rows), supported=len(sup),
                supported_correct=sum(r["pred"] == r["gold"] for r in sup),
                supported_correct_gate_open=sum(r["pred_world_gate_open"] == r["gold"] for r in sup),
                decisions_changed_gate_open=sum(r["pred_world_gate_open"] != r["pred"] for r in rows),
                gate_open_matches_intact=sum(r["pred_world_gate_open"] == r.get("_intact", r["pred"])
                                             for r in rows),
                fixed_points=sum(int(r["closure_fixed_point"]) for r in rows),
                max_steps=max(int(r["closure_steps_executed"]) for r in rows),
                step_budget=int(rows[0]["closure_step_budget"]),
                all_errors=len(failed), errors_edges_ok=len(edges_ok),
                unsupported_errors_edges_ok=sum(r["gold"] == "2" for r in edges_ok),
                supported_errors_edges_ok_roles_wrong=sum(r["gold"] != "2" and not r["_roles_ok"]
                                                           for r in edges_ok),
                supported_errors=sum(r["gold"] != "2" for r in failed),
                supported_errors_exact_read=len(exact),
                exact_read_abstentions=sum(r["pred"] == "2" for r in exact),
                exact_read_wrong_candidates=sum(r["pred"] != "2" for r in exact),
                exact_read_rejected_reference=sum(r["_rejected"] for r in exact),
                source=path_if_single(rows), historical_source=path_if_single(rows, "_hist"),
                intact_source=path_if_single(rows, "_reference") if panel == REMOVED else path_if_single(rows))


def tables():
    data = collect()
    interventions = {p: data[p] for p in (SHORT, LONG, REMOVED)}
    panels = dict(interventions, intact_both=data[SHORT] + data[LONG],
                  all_evaluations=data[SHORT] + data[LONG] + data[REMOVED])
    edit_groups = {k: [r for r in data[EDITS] if r["edit"] == k] for k in KINDS}
    edit_groups["all_edits"] = data[EDITS]
    for name, groups, count in [
            ("decision_replay", panels, replay), ("fact_edits", edit_groups, edits),
            ("action_resolution", panels, action), ("reachability_gate", interventions, gate)]:
        yield "E9_" + name + ".csv", [count(label, seed, part)
                                      for label, rows in groups.items()
                                      for seed, part in by_seed(rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the distributed E9 tables")
    args = parser.parse_args()
    for filename, records in tables():
        if args.check:
            expected = read_csv(Path("evidence") / filename)
            computed = [{key: str(value) for key, value in row.items()} for row in records]
            require(computed == expected, filename)
            print(f"Verified {filename} ({len(records)} records)")
        else:
            dest = ROOT / "verify_out" / "evidence" / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            print(f"Wrote {dest.relative_to(ROOT)}")
        for row in records:
            if row["seed"] == "pooled":
                print("  " + "  ".join(f"{k}={v}" for k, v in row.items()
                                       if k != "seed" and not k.endswith("source")))


if __name__ == "__main__":
    main()
