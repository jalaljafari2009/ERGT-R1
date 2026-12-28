"""Evaluation commands of NT3.

    python -m ergt_text.evaluate interventions   # interventions of the ERGT models on the validation split
    python -m ergt_text.evaluate panels          # test panels t1-t5 (generated from their seeds if absent),
                                                 # every final checkpoint, t1 also under the interventions
    python -m ergt_text.evaluate summary         # results/SUMMARY.md and results/VERDICTS_NT3.json

`--out-root DIR` writes the evaluations of `interventions` and `panels` to DIR/<model>/<seed>/eval/ instead
of the run directories, so stored results are not overwritten; `summary --results-root DIR` reads them there.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from . import anchors, data, generator, protocol
from .model import build_model
from .runtime import PACKAGE_ROOT
from .train import evaluate, write_eval

RESULTS = PACKAGE_ROOT / "results"
FINAL = RESULTS / ("_tiny_final" if protocol.TINY else "final")
SEEDS = protocol.SEEDS
MODELS = protocol.FINAL_MODELS
ERGT_MODELS = protocol.ERGT_FAMILY
MAIN_ERGT = ("ergt_identity", "ergt")
END_TO_END = ("arm_a_s1", "arm_a_s3")
INTERVENTIONS = ("random_geometry", "shuffled_geometry", "no_phi", "no_memory_geometry", "no_transport",
                 *(f"drop_world_{index}" for index in range(8)))
PANEL_INTERVENTIONS = ("random_geometry", "shuffled_geometry", "no_phi", "no_memory_geometry", "no_transport")
LONG = tuple(k for k in generator.T1_LENGTHS if k >= 5)      # primary band: beyond the training lengths 2-4
STRESS = generator.STRESS_LENGTHS
LABELS = {
    "ergt_identity": "ERGT",
    "ergt": "ERGT + neighbour transport",
    "ergt_identity_noedge": "ERGT, reader without edge weights (T8)",
    "arm_b": "Transformer reader + same solver",
    "arm_a_s1": "Transformer end to end, answer only",
    "arm_a_s3": "Transformer end to end, answer + reading targets",
}


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_dirs() -> list[Path]:
    return sorted(path for path in FINAL.glob("*/seed_*") if (path / "DONE").exists())


def load_run(run: Path, device):
    checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    vocabulary = data.Vocabulary(checkpoint["vocabulary"][len(data.SPECIALS):])
    model = build_model(checkpoint["model_name"], len(vocabulary), symbols=vocabulary.symbols,
                        **checkpoint["options"])
    model.load_state_dict(checkpoint["model"])
    rules = {(first, second): result for first, second, result in checkpoint["type_rules"]}
    return model.to(device).eval(), vocabulary, rules


def _target(run: Path, args) -> Path:
    return Path(args.out_root) / run.parent.name / run.name if args.out_root else run


def cmd_interventions(args) -> None:
    device = torch.device(args.device)
    stories = data.load_split("validation")
    if protocol.TINY:
        stories = stories[::max(1, len(stories) // 40)][:40]
    for run in run_dirs():
        if run.parent.name not in ERGT_MODELS:
            continue
        model, vocabulary, rules = load_run(run, device)
        for name in INTERVENTIONS:
            if (_target(run, args) / "eval" / f"validation__{name}" / "metrics.json").exists():
                continue
            summary, rows = evaluate(model, stories, vocabulary, rules, device, intervention=name)
            write_eval(_target(run, args), f"validation__{name}", summary, rows)
            print(run.parent.name, run.name, name, round(summary["all"]["accuracy"], 4), flush=True)


def cmd_panels(args) -> None:
    device = torch.device(args.device)
    for panel in generator.TEST_PANELS:
        stories = None
        for run in run_dirs():
            target = _target(run, args)
            wanted = ["full"] + (list(PANEL_INTERVENTIONS) if run.parent.name in ERGT_MODELS and panel == "t1"
                                 else [])
            todo = [item for item in wanted
                    if not (target / "eval" / (panel if item == "full" else f"{panel}__{item}") / "metrics.json").exists()]
            if not todo:
                continue
            if stories is None:
                stories = generator.load_generated(panel)
                info = generator.panel_info(panel)
                print(json.dumps({key: info[key] for key in ("panel", "stories", "by_length", "sha256")}), flush=True)
            model, vocabulary, rules = load_run(run, device)
            for item in todo:
                summary, rows = evaluate(model, stories, vocabulary, rules, device, intervention=item)
                write_eval(target, panel if item == "full" else f"{panel}__{item}", summary, rows)
                if item == "full" and panel == "t1":
                    anchored = anchors.analyse(model, stories, vocabulary, device)
                    if anchored is not None:
                        anchors.write(target, panel, *anchored)
                print(panel, run.parent.name, run.name, item, round(summary["all"]["accuracy"], 4), flush=True)


# ----------------------------------------------------------------------------------------------- summary
def _rows(model: str, seed: int, split: str) -> list[dict] | None:
    path = (READ_ROOT or FINAL) / model / f"seed_{seed}" / "eval" / split / "rows.csv"
    if READ_ROOT is not None and not path.exists():      # splits evaluated during training stay in the run directory
        path = FINAL / model / f"seed_{seed}" / "eval" / split / "rows.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _threshold(model: str, seed: int) -> float | None:
    """End-to-end abstention threshold on the answer confidence: the value that maximises correct behaviour
    (right answer on answerable stories, abstention on unanswerable ones) on dev_t1 + dev_t4 (free)."""
    rows = (_rows(model, seed, "dev_t1") or []) + (_rows(model, seed, "dev_t4") or [])
    if not rows:
        return None
    candidates = sorted({0.0, *(float(row["confidence"]) for row in rows)})

    def score(threshold: float) -> float:
        good = 0
        for row in rows:
            answered = float(row["confidence"]) >= threshold
            if row["answerable"] == "1":
                good += answered and row["prediction"] == row["target"]
            else:
                good += not answered
        return good / len(rows)
    return max(candidates, key=lambda value: (score(value), -value))


def _behaviour(row: dict, model: str, threshold: float | None) -> tuple[bool, bool]:
    """(answered, correct behaviour). End-to-end models abstain below their dev threshold."""
    if model in END_TO_END:
        answered = threshold is None or float(row["confidence"]) >= threshold
    else:
        answered = row["status"] == "answered"
    if row["answerable"] == "1":
        return answered, answered and row["prediction"] == row["target"]
    return answered, not answered


def _band(model: str, split: str, lengths, *, behaviour: bool = False, extra_split: str | None = None) -> dict | None:
    """Pooled over seeds: accuracy, lowest seed, abstentions, wrong answers, per-seed accuracies."""
    per_seed, total = [], defaultdict(int)
    for seed in SEEDS:
        rows = _rows(model, seed, split)
        if rows is None:
            continue
        if extra_split:
            rows = rows + (_rows(model, seed, extra_split) or [])
        rows = [row for row in rows if int(row["hops"]) in lengths]
        if not rows:
            continue
        threshold = _threshold(model, seed) if behaviour and model in END_TO_END else None
        correct = answered = right_answered = 0
        for row in rows:
            if behaviour:
                did_answer, good = _behaviour(row, model, threshold)
            else:
                did_answer, good = row["status"] == "answered", row["correct"] == "1"
            correct += good
            answered += did_answer
            right_answered += did_answer and row["answerable"] == "1" and row["prediction"] == row["target"]
        total["n"] += len(rows)
        total["correct"] += correct
        total["answered"] += answered
        total["right_answered"] += right_answered
        total["abstain"] += len(rows) - answered
        per_seed.append(correct / len(rows))
    if not per_seed:
        return None
    return {"accuracy": total["correct"] / total["n"], "min": min(per_seed), "seeds": per_seed, "n": total["n"],
            "abstain": total["abstain"], "wrong": total["n"] - total["correct"] - total["abstain"]
            if not behaviour else None,
            "precision_when_answering": total["right_answered"] / max(1, total["answered"]),
            "coverage": total["answered"] / total["n"]}


def _edges(model: str, split: str) -> dict | None:
    """Edge reading pooled over seeds: precision, recall, F1, spurious edges per story."""
    sums, stories = defaultdict(int), 0
    for seed in SEEDS:
        rows = _rows(model, seed, split)
        if not rows or "gold_pairs" not in rows[0]:
            continue
        for row in rows:
            gold, missed = int(row["gold_pairs"]), int(row["missed_edges"])
            wrong, spurious = int(row["mislabelled_edges"]), int(row["spurious_edges"])
            sums["right"] += gold - missed - wrong
            sums["gold"] += gold
            sums["read"] += gold - missed + spurious
            sums["spurious"] += spurious
            stories += 1
    if not stories:
        return None
    precision, recall = sums["right"] / max(1, sums["read"]), sums["right"] / max(1, sums["gold"])
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(1e-9, precision + recall),
            "spurious_per_story": sums["spurious"] / stories}


def _versus(ergt: dict | None, other: dict | None, *, big: float, small: float, kind: str) -> str:
    if not ergt or not other:
        return "missing"
    d = ergt["accuracy"] - other["accuracy"]
    if kind == "h1":
        return "supported" if d >= 0.10 and ergt["min"] > other["accuracy"] else "not supported" if d <= 0 \
            else "inconclusive"
    if d >= big and ergt["min"] >= other["accuracy"]:
        return "better"
    if abs(d) < small:
        return "equal"
    if d <= -big:
        return "worse"
    return "inconclusive"


def verdicts() -> dict:
    out: dict = {"primary_band": list(LONG), "stress_lengths": list(STRESS)}
    long = {model: _band(model, "t1", LONG) for model in MODELS}
    best_a = max((model for model in END_TO_END if long.get(model)), key=lambda m: long[m]["accuracy"], default=None)
    behaviour = {model: _band(model, "t1", STRESS, behaviour=True, extra_split="t4") for model in MODELS}
    best_ab = max((model for model in END_TO_END if behaviour.get(model)),
                  key=lambda m: behaviour[m]["accuracy"], default=None)
    for model in MAIN_ERGT:
        entry = {}
        entry["H1_long_horizon_vs_best_end_to_end"] = {
            "verdict": _versus(long[model], long.get(best_a), big=0.10, small=0.0, kind="h1"),
            "ergt": long[model], "best_end_to_end": best_a}
        entry["H2_reader_vs_arm_b"] = {"verdict": _versus(long[model], long.get("arm_b"), big=0.05, small=0.05,
                                                          kind="h2"), "ergt": long[model], "arm_b": long.get("arm_b")}
        entry["H3_abstention_vs_arm_b"] = {"verdict": _versus(behaviour[model], behaviour.get("arm_b"), big=0.05,
                                                              small=0.05, kind="h3"), "ergt": behaviour[model]}
        entry["H3_abstention_vs_best_end_to_end"] = {
            "verdict": _versus(behaviour[model], behaviour.get(best_ab), big=0.05, small=0.05, kind="h3"),
            "best_end_to_end": best_ab}
        drops = {}
        for name in (model, "arm_b"):
            clean, noisy = _band(name, "t1", STRESS), _band(name, "t3", STRESS)
            drops[name] = None if not clean or not noisy else clean["accuracy"] - noisy["accuracy"]
        if drops[model] is None or drops["arm_b"] is None:
            h4 = "missing"
        else:
            gap = drops["arm_b"] - drops[model]
            h4 = "more robust" if gap >= 0.05 else "less robust" if gap <= -0.05 else "equal"
        entry["H4_distractors_vs_arm_b"] = {"verdict": h4, "drop_ergt": drops[model], "drop_arm_b": drops["arm_b"]}
        out[model] = entry
    full, ablated = _band("ergt_identity", "t1", LONG), _band("ergt_identity_noedge", "t1", LONG)
    if full and ablated and len(full["seeds"]) == len(ablated["seeds"]):
        d = full["accuracy"] - ablated["accuracy"]
        each = [a - b for a, b in zip(full["seeds"], ablated["seeds"])]
        h5 = ("useful" if d >= 0.03 and all(x > 0 for x in each) else "no effect" if abs(d) < 0.03
              else "harmful" if d <= -0.03 and all(x < 0 for x in each) else "inconclusive")
        out["H5_edge_weights_in_the_reader"] = {"verdict": h5, "difference": d, "per_seed": each}
    else:
        out["H5_edge_weights_in_the_reader"] = {"verdict": "missing"}
    return out


def _fmt(entry: dict | None) -> str:
    if not entry:
        return "-"
    return f"{entry['accuracy']:.3f} ({entry['min']:.3f})"


READ_ROOT: Path | None = None


def cmd_summary(args) -> None:
    global READ_ROOT
    READ_ROOT = Path(args.results_root) if args.results_root else None
    lines = ["# NT3: ERGT on natural-language kinship stories: results (generated file)", "",
             f"Generated {_utc()} by `python -m ergt_text.evaluate summary`. "
             "Cells: accuracy pooled over seeds (lowest seed). Abstentions and wrong answers are counted separately. "
             "Training stories have 2 to 4 edges.", ""]
    panels = {name: generator.panel_info(name) for name in generator.TEST_PANELS if generator.panel_path(name).exists()}
    if panels:
        lines += ["## Panels as generated", "", "| Panel | stories | by length | SHA-256 |", "| --- | ---: | --- | --- |"]
        lines += [f"| {name} | {info['stories']} | {info['by_length']} | `{info['sha256'][:16]}` |"
                  for name, info in panels.items()]
        lines.append("")
    record = verdicts()
    lines += ["## Verdicts", "", "```", json.dumps(
        {model: {key: value["verdict"] for key, value in entry.items()} if isinstance(entry, dict) and model in MAIN_ERGT
         else entry for model, entry in record.items() if model in MAIN_ERGT or model.startswith("H5")},
        indent=1), "```", ""]
    for split, title in (("t1", "T1: new stories, unseen phrasing (primary)"),
                         ("t2", "T2: new stories, phrasing seen in training"),
                         ("t3", "T3: distractor sentences"), ("t5", "T5: sentences in random order")):
        lengths = sorted({int(row["hops"]) for model in MODELS for seed in SEEDS
                          for row in (_rows(model, seed, split) or [])})
        if not lengths:
            continue
        lines += [f"## {title}", "", "| Model | " + " | ".join(f"k={k}" for k in lengths)
                  + (" | k=5..12 | abstain | wrong | answered: precision | coverage |" if split == "t1" else " |"),
                  "| --- | " + " | ".join("---" for _ in lengths) + (" | --- | ---: | ---: | ---: | ---: |"
                                                                    if split == "t1" else " |")]
        for model in MODELS:
            cells = [_fmt(_band(model, split, (k,))) for k in lengths]
            if all(cell == "-" for cell in cells):
                continue
            tail = ""
            if split == "t1":
                band = _band(model, split, LONG)
                tail = (f" | {_fmt(band)} | {band['abstain']} | {band['wrong']} | "
                        f"{band['precision_when_answering']:.3f} | {band['coverage']:.3f}") if band else " | - | | | |"
            lines.append(f"| {LABELS[model]} | " + " | ".join(cells) + tail + " |")
        lines.append("")
    lines += ["## T4: correct behaviour on t1 (k = 4, 8, 10) + t4 (one link removed; right output = abstain)", "",
              "End-to-end models abstain below a confidence threshold chosen on dev_t1 + dev_t4 (free).", "",
              "| Model | correct behaviour | abstained on t4 | answered: precision | coverage |", "| --- | --- | ---: | ---: | ---: |"]
    for model in MODELS:
        both, only = _band(model, "t1", STRESS, behaviour=True, extra_split="t4"), _band(model, "t4", STRESS,
                                                                                         behaviour=True)
        if both:
            lines.append(f"| {LABELS[model]} | {_fmt(both)} | {only['accuracy'] if only else 0:.3f} | "
                         f"{both['precision_when_answering']:.3f} | {both['coverage']:.3f} |")
    lines += ["", "## T7: edge reading (pooled over seeds)", "",
              "| Model | panel | precision | recall | F1 | spurious edges per story |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for split in ("validation", "t1", "t2", "t3"):
        for model in MODELS:
            edges = _edges(model, split)
            if edges:
                lines.append(f"| {LABELS[model]} | {split} | {edges['precision']:.3f} | {edges['recall']:.3f} | "
                             f"{edges['f1']:.3f} | {edges['spurious_per_story']:.2f} |")
    lines += ["", "## Interventions (descriptive; a drop of 0.05 or more = the step is used)", "",
              "| Model | split | intervention | with | full |", "| --- | --- | --- | --- | --- |"]
    for model in ERGT_MODELS:
        for split, names in (("validation", INTERVENTIONS), ("t1", PANEL_INTERVENTIONS)):
            base = _band(model, split, range(0, 64))
            for name in names:
                band = _band(model, f"{split}__{name}", range(0, 64))
                if band and base:
                    lines.append(f"| {LABELS[model]} | {split} | {name} | {_fmt(band)} | {_fmt(base)} |")
    lines += ["", "## Validation (corrected labels, templates seen in training)", "", "| Model | accuracy |", "| --- | --- |"]
    for model in MODELS:
        lines.append(f"| {LABELS[model]} | {_fmt(_band(model, 'validation', range(0, 64)))} |")
    target = READ_ROOT or RESULTS
    target.mkdir(parents=True, exist_ok=True)
    (target / ("_tiny_VERDICTS_NT3.json" if protocol.TINY else "VERDICTS_NT3.json")).write_text(
        json.dumps(record, indent=2), encoding="utf-8")
    (target / ("_tiny_SUMMARY.md" if protocol.TINY else "SUMMARY.md")).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("interventions", "panels", "summary"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--results-root", default=None)
    args = parser.parse_args(argv)
    {"interventions": cmd_interventions, "panels": cmd_panels, "summary": cmd_summary}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
