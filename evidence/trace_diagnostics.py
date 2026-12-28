"""Recount archived decisions and reported B4 diagnostics. Python standard library only.

    python evidence/trace_diagnostics.py            # writes verify_out/evidence/
    python evidence/trace_diagnostics.py --check    # compares with evidence/ in memory; writes nothing

Run from an extracted release.
The pooled rows sum the four runs. For T1 the four runs use the same stories.
A3 boundary, edge and role errors may overlap. The exact-read subset requires all
three checks to pass. Gating is checked separately, as in eval_checkpoint_rules.py.
The reference for a frozen intervention is the full run of the same checkpoint.
Comparisons across retrained variants have no within-checkpoint change counts.
B4 correct totals include correct abstentions. Logit changes are per output
and are not added together as a count of distinct examples.
"""
import argparse
import csv
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "verify_out" / "evidence"
DISTRIBUTED = ROOT / "evidence"
GENERATED = {}
SEEDS = (21101, 22307, 23509, 24733)
MAIN = "ERGT"
NEIGHBOUR = "ERGT + neighbour transport"


def read_rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, records, keys):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in keys)].append(row)
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    for values, group in groups.items():
        if sorted(row["seed"] for row in group) != list(SEEDS):
            raise SystemExit(f"FAILED: seeds incomplete for {values}")
        writer.writerows(group)
        pooled = dict(zip(keys, values), seed="pooled", source="")
        for field in records[0]:
            if field not in pooled:
                counts = [row[field] for row in group]
                pooled[field] = "" if all(x == "" for x in counts) else sum(counts)
        writer.writerow(pooled)
    GENERATED[name] = f.getvalue()


def a3_counts(model, split, condition, seed, path, data, reference=None):
    def correct(r):
        return r["pred_single_path"] == r["gold_answer"]

    def roles_ok(r):
        return r["source_correct"] == r["candidates_correct"] == "1"

    assert all(r["gold_answer"] == r["gold_single_path"] for r in data)
    supported = [r for r in data if r["gold_answer"] != "2"]
    failures = [r for r in supported if not correct(r)]
    exact = [r for r in failures if roles_ok(r)
             and r["all_edges_correct"] == r["boundaries_correct"] == "1"]
    h32 = [r for r in supported if r["hops"] == "32"]
    abstain = sum(r["pred_single_path"] == "2" for r in failures)
    changed = lost = gained = exact_lost = ""
    if reference is not None:
        ref = {r["example_id"]: r for r in reference}
        assert len(ref) == len(data) == len({r["example_id"] for r in data})
        assert all(ref[r["example_id"]]["gold_answer"] == r["gold_answer"] for r in data)
        changed = sum(ref[r["example_id"]]["pred_single_path"] != r["pred_single_path"]
                      for r in data)
        lost = sum(correct(ref[r["example_id"]]) for r in failures)
        gained = sum(correct(r) and not correct(ref[r["example_id"]]) for r in supported)
        exact_lost = sum(correct(ref[r["example_id"]]) for r in exact)
    return dict(
        model=model, split=split, condition=condition, seed=seed,
        rows=len(data), supported=len(supported), correct=len(supported)-len(failures),
        abstain=abstain, wrong=len(failures)-abstain, failures=len(failures),
        unsupported=len(data)-len(supported),
        false_accept=sum(r["gold_answer"] == "2" and not correct(r) for r in data),
        h32_supported=len(h32), h32_correct=sum(map(correct, h32)),
        predictions_changed_all_vs_full=changed, supported_losses_vs_full=lost,
        supported_gains_vs_full=gained,
        failures_boundary_error=sum(r["boundaries_correct"] != "1" for r in failures),
        failures_edge_error=sum(r["all_edges_correct"] != "1" for r in failures),
        failures_role_error=sum(not roles_ok(r) for r in failures),
        failures_repaired_by_gold_boundaries=sum(
            r["boundary_oracle_single_path"] == r["gold_answer"] for r in failures),
        failures_exact_read=len(exact),
        exact_read_failures_previously_correct=exact_lost,
        exact_read_abstain=sum(r["pred_single_path"] == "2" for r in exact),
        exact_read_wrong=sum(r["pred_single_path"] != "2" for r in exact),
        exact_read_failures_with_gold_edge_rejected=sum(
            int(r["n_world_gate_rejected_gold"]) > 0 for r in exact),
        exact_read_failures_with_cone_error=sum(int(r["n_cone_errors"]) > 0 for r in exact),
        exact_read_failures_with_terminal_error=sum(int(r["n_terminal_errors"]) > 0 for r in exact),
        source=path.as_posix())


def a3():
    results = Path("revision/results")
    base = results / "p5_supplementary/graph_interventions"
    records = []
    for model, key in [(MAIN, "kernel_identity"), (NEIGHBOUR, "r1_cosine_tail")]:
        for seed in SEEDS:
            folder = base / key / f"seed_{seed}/dev_long"
            reference = read_rows(folder / "full/rows.csv")
            conditions = ["full", "random_geometry"]
            if model == MAIN:
                conditions += ["direct_world_gate", "no_multiscale_backbone",
                               "drop_world_6", "shuffled_geometry", "no_phi"]
            for cond in conditions:
                path = folder / cond / "rows.csv"
                data = reference if cond == "full" else read_rows(path)
                records.append(a3_counts(model, "dev_long", cond, seed, path, data, reference))
    variants = {
        MAIN: "p2_kernel_swap/kernel_identity",
        NEIGHBOUR: "p1_action_recipe/r1_cosine_tail",
        "ERGT alpha 0.25": "p5_supplementary/kernel_mix25",
        "ERGT alpha 0.50": "p5_supplementary/kernel_mix50",
        "ERGT one learned world": "p6_world_design/world_learned1",
        "ERGT distance-based potential": "p6_world_design/world_local1",
        "ERGT one combined world": "p6_world_design/world_mix1",
        "ERGT two combined worlds": "p6_world_design/world_mix2",
    }
    for model, folder in variants.items():
        for split in ("dev_long", "test_ood", "test_ood_fresh"):
            if model in (MAIN, NEIGHBOUR) and split == "dev_long":
                continue
            if folder.startswith("p6_") and split == "test_ood":
                continue
            if "kernel_mix" in folder and split == "test_ood_fresh":
                continue
            for seed in SEEDS:
                path = results / folder / f"seed_{seed}/eval" / split / "full/rows.csv"
                records.append(a3_counts(model, split, "full", seed, path, read_rows(path)))
    save("A3_error_sources.csv", records, ("model", "split", "condition"))


def nt3():
    records = []
    reference_stories = None
    edge_errors = ("missed_edges", "spurious_edges", "mislabelled_edges")

    def recovered(row):
        return all(int(row[k]) == 0 for k in edge_errors)

    for key, model in [("ergt_identity", MAIN), ("ergt", NEIGHBOUR),
                       ("ergt_identity_noedge", "ERGT without edge features"),
                       ("arm_b", "Transformer with shared solver")]:
        for seed in SEEDS:
            folder = Path("natural_text_nt3/results/final") / key / f"seed_{seed}/eval"
            for condition in ("full", "random_geometry", "shuffled_geometry", "no_phi"):
                panel = "t1" if condition == "full" else "t1__" + condition
                path = folder / panel / "rows.csv"
                if condition != "full" and not (ROOT / path).is_file():
                    continue
                data = read_rows(path)
                assert all(r["answerable"] == "1" for r in data)
                stories = {r["id"]: (r["target"], r["hops"]) for r in data}
                assert len(stories) == len(data), path
                if reference_stories is None:
                    reference_stories = stories
                assert stories == reference_stories, path
                assert all(int(r["graph_correct"]) == int(recovered(r)) for r in data), path
                long = [r for r in data if int(r["hops"]) in (5, 6, 7, 8, 9, 10, 12)]
                for band, part in [("all", data), ("5-10 and 12", long)]:
                    correct = sum(r["correct"] == "1" for r in part)
                    abstain = sum(r["status"] != "answered" for r in part)
                    records.append(dict(model=model, panel="t1", band=band, condition=condition,
                                        seed=seed, rows=len(part), correct=correct, abstain=abstain,
                                        wrong=len(part)-correct-abstain,
                                        graph_correct=sum(recovered(r) for r in part),
                                        source=path.as_posix()))
    save("NT3_geometry.csv", records, ("model", "panel", "band", "condition"))


def b4():
    records = []
    for key, model in [("ergt", MAIN), ("ergt_neighbour_transport", NEIGHBOUR)]:
        for seed in SEEDS:
            path = Path("revision/results/probe_neutralization") / f"{key}_seed_{seed}.json"
            item = json.loads((ROOT / path).read_text(encoding="utf-8-sig"))
            assert item["config"] == key and item["seed"] == seed and item["split"] == "dev_short"
            assert len(item["neutralized_layers"]) == 5
            assert set(item["compared_fields"]) == {
                "pred_single_path", "pred_original", "n_endpoint_errors",
                "n_missing_edges", "n_extra_edges"}
            counts = item["logit_outputs_with_changed_argmax"]
            records.append(dict(model=model, split=item["split"], seed=seed, rows=item["n_rows"],
                                changed_on_any_compared_field=item["rows_with_any_difference"],
                                correct_full=item["single_path_correct_full"],
                                correct_neutralized=item["single_path_correct_neutralized"],
                                changed_question_anchor_argmax=counts.get("question_anchor_logits", 0),
                                changed_relation_argmax=counts.get("relation_logits", 0),
                                changed_native_answer_argmax=counts.get("native_answer_logits", 0),
                                changed_pointer_training_argmax=counts.get("pointer_training_logits", 0),
                                source=path.as_posix()))
    save("B4_counts.csv", records, ("model", "split"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the distributed tables in evidence/")
    args = parser.parse_args()
    a3()
    nt3()
    b4()
    if args.check:
        bad = [n for n, text in GENERATED.items()
               if not (DISTRIBUTED / n).is_file()
               or (DISTRIBUTED / n).read_text(encoding="utf-8").replace("\r\n", "\n") != text]
        for n in GENERATED:
            print(f"{'DIFF' if n in bad else 'OK  '} {n}")
        print(f"{len(GENERATED) - len(bad)}/{len(GENERATED)} tables equal the distributed copies")
        return 1 if bad else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for n, text in GENERATED.items():
        (OUT / n).write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(GENERATED)} files written to verify_out/evidence/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
