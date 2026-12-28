"""Build fixed, structurally disjoint A3 prototype splits and audit them.

This is a prototype control dataset, not an ERGT training adapter. Only
dev_short is available for tuning; dev_long is monitoring-only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import math
from collections import Counter
from pathlib import Path
import shutil
import sys

if __package__:
    from .native_solver_adapter import cost_token_rule, shortcut_rule_branch
    from .prototype_benchmark import (HOPS, RADII, SCENARIOS, make_a3_group,
                                      parse_raw, score, solve, typed_action_tie)
    from .shortcut_audit import predict as original_shortcut
else:
    from native_solver_adapter import cost_token_rule, shortcut_rule_branch
    from prototype_benchmark import (HOPS, RADII, SCENARIOS, make_a3_group,
                                     parse_raw, score, solve, typed_action_tie)
    from shortcut_audit import predict as original_shortcut


HERE = Path(__file__).resolve().parent
STUDY_SEEDS = (21101, 22307, 23509, 24733)
SPLIT_OFFSETS = {"train": 0, "dev_short": 100_003, "dev_long": 200_003,
                 "test_id": 300_003, "test_ood": 400_003}
PLAN = {
    "train": (("two_corridors", (2, 4, 6, 8)),),
    "dev_short": (("two_corridors", (4, 8)),),
    "dev_long": (("two_corridors", (16, 32)),),
    "test_id": (("two_corridors", HOPS),),
    "test_ood": (("branching_dag_ood", HOPS),),
}
GROUPS_PER_CELL = {"train": 4, "dev_short": 4, "dev_long": 8,
                   "test_id": 8, "test_ood": 8}
PURPOSE = {"train": "training", "dev_short": "tuning", "dev_long": "monitoring",
           "test_id": "evaluation", "test_ood": "evaluation"}
MAX_TOKENS = 768
SAFE_LIMIT = 760
PAPER_DISTRACTOR_TOKENS = 16


def load_split(split: str, *, purpose: str, seed: int = STUDY_SEEDS[0],
               root: Path = HERE) -> list[dict]:
    """Read one split only for its designated phase, before opening the file."""
    if not isinstance(split, str) or split not in SPLIT_OFFSETS:
        raise ValueError(f"unknown split filename: {split!r}; allowed: {tuple(SPLIT_OFFSETS)}")
    if seed not in STUDY_SEEDS:
        raise ValueError(f"unknown study seed: {seed!r}")
    if purpose != PURPOSE[split]:
        raise PermissionError(f"{split} is reserved for {PURPOSE[split]}")
    path = root / "a3_seeds" / f"seed_{seed}" / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if any(row["split"] != split for row in rows):
        raise ValueError(f"split marker mismatch in {path}")
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_seed(seed: int) -> dict:
    out = HERE / "a3_seeds" / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    seeds = {split: seed + SPLIT_OFFSETS[split] for split in SPLIT_OFFSETS}
    splits: dict[str, list[dict]] = {}
    for split, cells in PLAN.items():
        rng = random.Random(seeds[split])
        rows: list[dict] = []
        for family, hops_values in cells:
            for hops in hops_values:
                for scenario in SCENARIOS:
                    for index in range(GROUPS_PER_CELL[split]):
                        group_id = f"seed_{seed}:{split}:{family}:{hops}:{scenario}:{index}"
                        for row in make_a3_group(rng, hops, scenario, family, group_id):
                            rows.append({**row, "split": split})
        write_jsonl(out / f"{split}.jsonl", rows)
        split_controls = {"status": "prototype_controls_only_not_an_ERGT_result",
                          "split": split, "seed": seeds[split], **score(rows)}
        (out / f"{split}_controls.json").write_text(
            json.dumps(split_controls, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        splits[split] = rows

    # Topology classes intentionally overlap for the in-distribution tests.
    # Independently seeded, uniquely identified groups and raw graphs do not.
    structures = {split: {f"{r['family']}/h{r['hops']}" for r in rows}
                  for split, rows in splits.items()}
    assert len(set(seeds.values())) == len(seeds)
    assert len({r["raw_text"] for rows in splits.values() for r in rows}) == sum(map(len, splits.values()))
    group_sets = {split: {r["group_id"] for r in split_rows} for split, split_rows in splits.items()}
    assert len(set.union(*group_sets.values())) == sum(map(len, group_sets.values()))

    # The loader's test guard is an executable contract, not just a comment.
    for split in SPLIT_OFFSETS:
        for purpose in ("training", "tuning", "monitoring", "evaluation"):
            if purpose != PURPOSE[split]:
                try:
                    load_split(split, purpose=purpose, seed=seed)
                except (ValueError, PermissionError):
                    pass
                else:
                    raise AssertionError(f"{split} loader guard failed for {purpose}")
    for split, purpose in PURPOSE.items():
        assert load_split(split, purpose=purpose, seed=seed) == splits[split]

    rows = [row for split in SPLIT_OFFSETS for row in splits[split]]
    assert not any(typed_action_tie(row) for row in rows)
    for row in rows:
        edges, source, candidates, boundaries = parse_raw(row["raw_text"])
        assert all(edge.action > 0 for edge in edges)
        tokens = row["raw_text"].split()
        start = tokens.index("facts") + 1
        assert all(tokens[start + 9 * i + 1] in ("keeps", "raises", "shifts")
                   for i in range(len(edges)))
        assert row["answer_id"] == solve(edges, source, candidates, boundaries)
    write_jsonl(out / "all.jsonl", rows)
    sanity = [row for row in rows if row["family"] == "two_corridors" and not row["bypass"]]
    write_jsonl(out / "sanity_no_bypass.jsonl", sanity)
    for name, source_rows in (("a3", rows), ("a3_sanity", sanity)):
        features = []
        for row in source_rows:
            try:
                prediction = original_shortcut(row["raw_text"])
            except (ValueError, IndexError):
                continue
            if prediction in (0, 1):
                features.append({"group_id": row["group_id"], "pair_id": row["pair_id"],
                                 "scenario": row["scenario"], "bypass": row["bypass"],
                                 "family": row["family"], "hops": row["hops"],
                                 "gold": row["answer_id"], "prediction": prediction,
                                 **shortcut_rule_branch(row["raw_text"])})
        write_jsonl(out / f"original_shortcut_{name}_answered_features.jsonl", features)
    control = {"status": "prototype_controls_only_not_an_ERGT_result",
               "relations": "a3", "study_seed": seed, "split_seeds": seeds,
               "groups_per_cell": GROUPS_PER_CELL,
               "data_sha256": sha(out / "all.jsonl"), **score(rows)}
    (out / "controls.json").write_text(
        json.dumps(control, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with (out / "depth_curves.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "family", "hops", "support", "radius", "examples", "accuracy",
            "abstain_coverage", "answered_examples", "accuracy_on_answered", "parse_coverage"))
        writer.writeheader()
        for cell_key, cell in sorted(control["depth_curves_by_family_hops_support"].items()):
                family, hop_label, support = cell_key.split("/")
                hops = int(hop_label.removeprefix("hop_"))
                for radius in RADII:
                    writer.writerow({"family": family, "hops": hops, "support": support,
                                     "radius": radius, "examples": cell["examples"],
                                     **cell["radii"][str(radius)]})

    supported = [r for r in rows if r["answer_id"] in (0, 1) and r["bypass"]]
    cost = {}
    for split in SPLIT_OFFSETS:
      for scenario in SCENARIOS:
        chosen = [r for r in supported if r["split"] == split and r["scenario"] == scenario]
        preds = [cost_token_rule(*parse_raw(r["raw_text"])[:3]) for r in chosen]
        cost[f"{split}/{scenario}"] = {"n": len(chosen), "accuracy": sum(p == r["answer_id"] for p, r in zip(preds, chosen)) / len(chosen),
                          "prediction_a": preds.count(0), "prediction_b": preds.count(1), "abstain": preds.count(2)}
    counts = Counter(f"{r['family']}/{r['scenario']}/hop_{r['hops']}/bypass_{int(r['bypass'])}" for r in rows)
    paths = [out / f"{split}.jsonl" for split in SPLIT_OFFSETS] + [
        out / f"{split}_controls.json" for split in SPLIT_OFFSETS] + [
        out / "all.jsonl", out / "sanity_no_bypass.jsonl", out / "controls.json",
        out / "original_shortcut_a3_answered_features.jsonl",
        out / "original_shortcut_a3_sanity_answered_features.jsonl",
        out / "depth_curves.csv"]
    split_composition = {}
    for split, split_rows in splits.items():
        n = len(split_rows)
        lengths = sorted(len(r["raw_text"].split()) for r in split_rows)
        with_distractors = [length + PAPER_DISTRACTOR_TOKENS for length in lengths]
        assert max(with_distractors) <= SAFE_LIMIT, (seed, split, max(with_distractors))
        group_counts = Counter(
            f"{r['family']}/{r['scenario']}/h{r['hops']}"
            for r in split_rows if r["pair_id"].endswith("degraded_0") and not r["bypass"]
        )
        assert sum(group_counts.values()) == len({r["group_id"] for r in split_rows})
        split_composition[split] = {
            "n": n,
            "n_groups": len(group_sets[split]),
            "groups_per_cell": dict(sorted(group_counts.items())),
            "token_lengths": {
                "without_paper_distractors": {"max": lengths[-1], "p99": lengths[math.ceil(.99 * n) - 1]},
                "with_16_paper_distractors": {"max": with_distractors[-1], "p99": with_distractors[math.ceil(.99 * n) - 1]},
                "max_tokens": MAX_TOKENS, "safe_limit": SAFE_LIMIT,
            },
            "hops_histogram": dict(sorted(Counter(str(r["hops"]) for r in split_rows).items())),
            "family": dict(sorted(Counter(r["family"] for r in split_rows).items())),
            "bypass_share": sum(r["bypass"] for r in split_rows) / n,
            "scenario_shares": {k: v / n for k, v in sorted(Counter(r["scenario"] for r in split_rows).items())},
            "label_balance": dict(sorted(Counter(str(r["answer_id"]) for r in split_rows).items())),
        }
    assert max(int(k) for k in split_composition["train"]["hops_histogram"]) <= 8
    assert len(splits["train"]) == 384
    assert {"16", "32"} <= set(split_composition["test_id"]["hops_histogram"])
    assert {"16", "32"} <= set(split_composition["test_ood"]["hops_histogram"])
    assert all(r["answer_id"] == 2 for r in rows if r["scenario"].startswith("unsupported_"))
    assert {r["unsupported_kind"] for r in rows if r["answer_id"] == 2} == {
        "disconnected", "register_mismatch", "deficit_overflow", "cost_tie"}
    manifest = {
        "kind": "A3 prototype only; in-distribution and structural OOD held-out tests",
        "study_seed": seed, "split_seeds": seeds, "groups_per_cell": GROUPS_PER_CELL,
        "split_structures": {k: sorted(v) for k, v in structures.items()},
        "split_composition": split_composition,
        "split_n": {k: len(v) for k, v in splits.items()},
        "hashes_sha256": {p.name: sha(p) for p in paths},
        "counts_family_scenario_hops_bypass": dict(sorted(counts.items())),
        "supported_bypass_typed_action_ties": sum(typed_action_tie(r) for r in rows),
        "bypass_action_sampler": "Each side independently draws two integer edge costs from 1..5; matched variants share draws. Entire groups with supported bypass typed-action ties are resampled. Non-bypass equal-cost controls and unsupported ties are retained.",
        "unsupported_cost_tie_rows": sum(r["scenario"] == "unsupported_cost_tie" for r in rows),
        "supported_bypass_cost_rule": cost,
        "split_contract": "train: corridors h2/4/6/8; dev_short: corridors h4/8 tuning; dev_long: corridors h16/32 monitoring only; test_id: corridors h4/8/16/32; test_ood: DAG h4/8/16/32. Only dev_short may tune.",
    }
    (out / "A3_DATASET_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if seed == STUDY_SEEDS[0]:
        aliases = {"all.jsonl": "prototype_data_a3.jsonl",
                   "sanity_no_bypass.jsonl": "prototype_data_a3_two_corridors_no_bypass.jsonl",
                   "controls.json": "prototype_summary_a3.json",
                   "depth_curves.csv": "prototype_depth_curves_a3.csv",
                   "A3_DATASET_MANIFEST.json": "A3_DATASET_MANIFEST.json"}
        aliases.update({f"{split}.jsonl": f"a3_{split}.jsonl" for split in SPLIT_OFFSETS})
        aliases.update({f"{split}_controls.json": f"a3_{split}_controls.json" for split in SPLIT_OFFSETS})
        for original, alias in aliases.items():
            shutil.copyfile(out / original, HERE / alias)
    return manifest


def main() -> None:
    if sys.argv[1:] == ["--reports-only"]:
        manifests = {seed: json.loads((HERE / "a3_seeds" / f"seed_{seed}" /
                                       "A3_DATASET_MANIFEST.json").read_text(encoding="utf-8"))
                     for seed in STUDY_SEEDS}
    else:
        assert not sys.argv[1:], sys.argv[1:]
        manifests = {seed: build_seed(seed) for seed in STUDY_SEEDS}
    all_split_seeds = [value for manifest in manifests.values() for value in manifest["split_seeds"].values()]
    assert len(all_split_seeds) == len(set(all_split_seeds))
    summary = {str(seed): {"data_sha256": manifest["hashes_sha256"]["all.jsonl"],
                            "split_composition": manifest["split_composition"],
                            "supported_bypass_cost_rule": manifest["supported_bypass_cost_rule"]}
               for seed, manifest in manifests.items()}
    (HERE / "A3_FOUR_SEED_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# Four-seed A3 split composition and token budget", "",
             "Each group has six matched rows. Token p99 uses the nearest-rank definition. "
             "The `+16` columns include the paper's training distractor tokens for every split.", "",
             "| Seed | Split | Rows | Groups | Hops (rows) | Family | Bypass | Scenarios (rows) | Labels A/B/abstain | Tokens max/p99 | Tokens +16 max/p99 |",
             "|---:|---|---:|---:|---|---|---:|---|---|---:|---:|"]
    for seed, manifest in manifests.items():
        for split, comp in manifest["split_composition"].items():
            hops = ", ".join(f"{k}:{v}" for k, v in comp["hops_histogram"].items())
            scenarios = ", ".join(f"{k}:{round(v * comp['n'])}" for k, v in comp["scenario_shares"].items())
            labels = "/".join(str(comp["label_balance"].get(str(i), 0)) for i in (0, 1, 2))
            tokens = comp["token_lengths"]
            bare = tokens["without_paper_distractors"]
            padded = tokens["with_16_paper_distractors"]
            lines.append(f"| {seed} | {split} | {comp['n']} | {comp['n_groups']} | {hops} | "
                         f"{', '.join(comp['family'])} | {comp['bypass_share']:.0%} | {scenarios} | "
                         f"{labels} | {bare['max']}/{bare['p99']} | {padded['max']}/{padded['p99']} |")
    lines.extend(["", "Every seed has the following **independent group counts per family/scenario/hops cell** "
                  "(all four scenarios are represented at each listed depth):", "",
                  "| Split | Family | Hops | Groups per scenario/hops cell | Total groups per seed |",
                  "|---|---|---|---:|---:|"])
    for split, cells in PLAN.items():
        for family, hops_values in cells:
            lines.append(f"| {split} | {family} | {', '.join(map(str, hops_values))} | "
                         f"{GROUPS_PER_CELL[split]} | {manifests[STUDY_SEEDS[0]]['split_composition'][split]['n_groups']} |")
    lines.extend(["", "The hard context is `max_tokens=768`; every row including the 16 paper "
                  "distractors is at most 760 tokens. Train has hops 2/4/6/8; both held-out "
                  "tests include hops 16 and 32. `dev_short` alone is available to tuning code. "
                  "All 20 split RNG seeds, group IDs, and serialized examples are disjoint; "
                  "the in-distribution splits intentionally share topology classes.", "",
                  "Independent group counts for every family/scenario/hops cell are stored in "
                  "each seed manifest under `split_composition.<split>.groups_per_cell`. "
                  "Accuracy helpers average rows within group, groups within seed, then seeds equally.", ""])
    (HERE / "A3_FOUR_SEED_COMPOSITION.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
