"""Check the reported A3 results of ERGT from the files in this package.

    python verify.py tables                      # RESULTS_TABLES.md from the stored evaluations (no model run)
    python verify.py tables --check              # rebuild in memory and compare with RESULTS_TABLES.md; writes nothing
    python verify.py rerun --model ergt --seed 21101 --split dev_short --limit 16   # quick CPU check on a subset
    python verify.py rerun --model ergt --seed 21101 --split test_id               # one checkpoint, every row
    python verify.py rerun-all --split test_id    # every checkpoint of the chosen models (GPU recommended)
    python verify.py coverage                     # which model/split combinations have stored evaluations
    python verify.py commands                     # the training command of every final A3 model, from its run.json

Summary checks (`tables`, `tables --check`, `coverage`) read stored records only.
`rerun` and `rerun-all` load checkpoints and evaluate them again. Each rerun writes to a
new directory under verify_out/rerun/ and refuses to reuse an existing one. It then
compares the new decisions with the stored rows by example ID:
  * full check: the ID sets must be identical, unique and nonempty, and every expected
    prediction field must be present;
  * --limit N: the evaluator takes N rows of dev_short at an even stride
    (rows[::len(rows) // N][:N]); the check requires exactly that subset and says so.
A comparison of zero rows never counts as a success. Natural-text results (NT3) are
checked with `python -m ergt_text.evaluate summary` in natural_text_nt3/.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "revision" / "results"
SEEDS = (21101, 22307, 23509, 24733)
SPLITS = ("dev_short", "dev_long", "test_id", "test_ood", "test_id_fresh", "test_ood_fresh")
HOPS = ("4", "8", "16", "32")
FIRST_PANELS = ("dev_short", "dev_long", "test_id", "test_ood")
FRESH_DESIGN = ("dev_short", "dev_long", "test_id_fresh", "test_ood_fresh")
DEV = ("dev_short", "dev_long")

# key -> (run directory under revision/results, label, splits with stored evaluations for every seed)
ERGT_FAMILY = {
    "ergt": ("p2_kernel_swap/kernel_identity", "ERGT", SPLITS),
    "ergt_nt": ("p1_action_recipe/r1_cosine_tail", "ERGT + neighbour transport", SPLITS),
    "qk": ("p2_kernel_swap/kernel_qk", "ERGT with learned query-key neighbour scores (internal control)", FIRST_PANELS),
    "random": ("p2_kernel_swap/kernel_random", "ERGT with fixed random neighbour scores (internal control)", FIRST_PANELS),
    "mix25": ("p5_supplementary/kernel_mix25", "ERGT, neighbour fraction alpha = 0.25", FIRST_PANELS),
    "mix50": ("p5_supplementary/kernel_mix50", "ERGT, neighbour fraction alpha = 0.5", FIRST_PANELS),
    "world_mix1": ("p6_world_design/world_mix1", "World design: one combined world", FRESH_DESIGN),
    "world_mix2": ("p6_world_design/world_mix2", "World design: two combined worlds", FRESH_DESIGN),
    "world_learned1": ("p6_world_design/world_learned1", "World design: one learned world", FRESH_DESIGN),
    "world_local1": ("p6_world_design/world_local1", "World design: distance-only potential (control)", FRESH_DESIGN),
}
BASELINES = {
    "alibi_s1": ("p3_baselines/final/alibi_S1_t1", "ALiBi Transformer S1 (answer only), t1", SPLITS),
    "alibi_s3": ("p3_baselines/final/alibi_S3_t5", "ALiBi Transformer S3, t5", SPLITS),
    "lru_s1": ("p3_baselines/final/lru_S1_t1", "LRU S1 (answer only), t1", SPLITS),
    "lru_s3": ("p3_baselines/final/lru_S3_t2", "LRU S3, t2", SPLITS),
    "alibi_s3_x8": ("p3d_baseline_capacity/extended/alibi_S3_t5x8",
                    "ALiBi Transformer S3, 57,600 updates (8x the selected ALiBi budget of 7,200)", DEV),
    "lru_s3_x8": ("p3d_baseline_capacity/extended/lru_S3_t2x8",
                  "LRU S3, 57,600 updates (32x the selected LRU budget of 1,800)", DEV),
    "mamba_s1": ("comparators/mamba_S1_t1", "Mamba-style S1 (answer only), t1", SPLITS),
    "mamba_s3_a": ("comparators/mamba_S3_t1", "Mamba-style S3, t1", SPLITS),
    "mamba_s3_b": ("comparators/mamba_S3_t6", "Mamba-style S3, t6", SPLITS),
}
# Which read-out of each S3 Mamba configuration was selected on dev_short (comparators/SELECTION.json).
SELECTED_ARMS = {"mamba_s3_a": {"arm_a": "selected", "arm_b": "not selected"},
                 "mamba_s3_b": {"arm_a": "not selected", "arm_b": "selected"}}
GRAPH = {"graph": ("comparators/graph_t6",
                   "Graph network on parsed facts, t6 (reference with privileged input; own decision rule)", SPLITS)}
SETTINGS = {f"setting:{name}": (f"ergt_settings/{name}", label, DEV) for name, label in (
    ("topk8", "ERGT retrained, top-k 8"), ("topk32", "ERGT retrained, top-k 32"),
    ("gamma0", "ERGT retrained, identity-code gain 0 in the initial field (symbol matching kept)"),
    ("answer_only", "ERGT retrained on answer labels only"),
    ("retrain_no_closure", "ERGT retrained without multiscale links and their floor (closure iterations kept)"),
    ("retrain_no_memory", "ERGT retrained without edge memory"),
    ("retrain_no_backreaction", "ERGT retrained without event reinforcement"),
    ("nt_tau036", "ERGT + neighbour transport retrained, tau 0.36"),
    ("nt_tau144", "ERGT + neighbour transport retrained, tau 1.44"))}
ALL_MODELS = {**ERGT_FAMILY, **BASELINES, **GRAPH, **SETTINGS}
DEFAULT_RERUN = ("ergt", "ergt_nt", "alibi_s1", "alibi_s3", "lru_s1", "lru_s3")


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ------------------------------------------------------------------ tables
def _pool(cells: list[tuple[dict, dict | None]]) -> dict:
    out = {"n": 0, "correct": 0, "abstain": 0, "wrong": 0, "min": None,
           "hops": {h: [0, 0] for h in HOPS}, "fa": [0, 0]}
    for supported, unsupported in cells:
        a = supported["all"]
        out["n"] += a["n"]; out["correct"] += a["correct"]
        out["abstain"] += a["abstain"]; out["wrong"] += a["wrong"]
        out["min"] = a["accuracy"] if out["min"] is None else min(out["min"], a["accuracy"])
        for h in HOPS:
            if h in supported.get("by_hops", {}):
                out["hops"][h][0] += supported["by_hops"][h]["correct"]; out["hops"][h][1] += supported["by_hops"][h]["n"]
        if unsupported:
            out["fa"][0] += unsupported["all"].get("false_accept", 0); out["fa"][1] += unsupported["all"]["n"]
    return out


def _row(label: str, split: str, extra: str, pooled: dict, seeds: int) -> str:
    acc = pooled["correct"] / pooled["n"] if pooled["n"] else 0
    hops = " | ".join(f"{c / n:.3f}" if n else "-" for c, n in pooled["hops"].values())
    fa = f"{pooled['fa'][0]}/{pooled['fa'][1]}" if pooled["fa"][1] else "-"
    return (f"| {label} | {split} | {extra} | {seeds} | {pooled['correct']}/{pooled['n']} | {acc:.3f} | "
            f"{pooled['min']:.3f} | {pooled['abstain']} | {pooled['wrong']} | {hops} | {fa} |")


HEADER = ["| Model | Split | Intervention / read-out | Seeds | Correct | Accuracy (pooled) | Lowest seed | Abstain | Wrong "
          "| h4 | h8 | h16 | h32 | False accept |",
          "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]


def build_tables() -> tuple[list[str], list[str]]:
    """Return the lines of RESULTS_TABLES.md and the list of expected records that are absent."""
    missing: list[str] = []

    def cells_for(run: str, split: str, sub: str, part: str, label: str) -> list:
        found = []
        for s in SEEDS:
            path = RESULTS / run / f"seed_{s}" / sub / "metrics.json"
            record = _load(path)
            if record is None or not record.get(part):
                missing.append(f"{label}: {split} seed {s} ({path.relative_to(ROOT).as_posix()})")
            else:
                found.append(record[part])
        return found

    lines = ["# A3 results from the stored evaluations (generated by `python verify.py tables`)", "",
             "Accuracy is over supported rows, pooled over four seeds; an abstention on a supported row counts as an "
             "error and is also listed. ERGT family: path-consistent decision rule. False accept: an answer given on "
             "an unsupported row. `dev_short` (4 and 8 hops) was used for tuning and `dev_long` (16 and 32 hops) for "
             "monitoring; the four test panels were used for the final comparison. Source files: "
             "`<run>/seed_<s>/eval/<split>/<intervention>/metrics.json`.", "",
             "## ERGT family", "", *HEADER]
    for key, (run, label, splits) in ERGT_FAMILY.items():
        for split in splits:
            interventions = sorted({p.name for s in SEEDS for p in (RESULTS / run / f"seed_{s}" / "eval" / split).glob("*")
                                    if (p / "metrics.json").exists()} | {"full"}, key=lambda n: (n != "full", n))
            for iv in interventions:
                cells = cells_for(run, split, f"eval/{split}/{iv}", "single_path", label)
                if cells:
                    lines.append(_row(label, split, iv, _pool([(c["supported"], c["unsupported"]) for c in cells]), len(cells)))
    lines += ["", "## Sequence baselines and comparators", "",
              "Arm A: the model's own answer. Arm B: the model's predicted reading targets passed to the same "
              "path-consistent solver ERGT uses. S1: answer labels only; S3: answer and reading targets. "
              "Selection on dev_short of seed 21101: `p3_baselines/SELECTION.json` (ALiBi, LRU) and "
              "`comparators/SELECTION.json` (Mamba-style model, graph network). For Mamba S3, t1 supplies the "
              "selected direct result (Arm A) and t6 the selected solver result (Arm B). `train` rows are the fit "
              "of each checkpoint on its own training split (`<run>/seed_<s>/train_fit/metrics.json`).", "", *HEADER]
    for key, (run, label, splits) in BASELINES.items():
        for split in (("train",) if key.endswith("_x8") else ()) + tuple(splits):
            sub = "train_fit" if split == "train" else f"eval/{split}"
            for arm in ("arm_a", "arm_b"):
                if key.endswith("s1") and arm == "arm_b":
                    continue  # S1 has no reading targets, so no Arm B
                cells = cells_for(run, split, sub, arm, label)
                tag = arm + (f" ({SELECTED_ARMS[key][arm]})" if key in SELECTED_ARMS else "")
                if cells:
                    lines.append(_row(label, split, tag, _pool([(c["supported"], c.get("unsupported")) for c in cells]), len(cells)))
    lines += ["", "## Training fit of the selected ALiBi and LRU baselines (`revision/results/p3d_baseline_capacity/train_fit/final`)", "",
              "Each final checkpoint evaluated on its own training split. The S3 t1 entries are diagnostics of a "
              "setting that was not selected.", "", *HEADER]
    fit = RESULTS / "p3d_baseline_capacity" / "train_fit" / "final"
    for recipe in sorted(p.name for p in fit.glob("*")):
        for arm in ("arm_a", "arm_b"):
            if "_S1_" in recipe and arm == "arm_b":
                continue
            cells = cells_for(f"p3d_baseline_capacity/train_fit/final/{recipe}", "train", "", arm, recipe)
            if cells:
                lines.append(_row(recipe, "train", arm, _pool([(c["supported"], c.get("unsupported")) for c in cells]), len(cells)))
    lines += ["", "## Graph network on parsed facts (`revision/results/comparators/graph_t6`)", "",
              "A reference with privileged input: a parser supplies the stated graph, source, candidates and required "
              "registers. It does not read tokens and decides with its own learned answer head.", "", *HEADER]
    for key, (run, label, splits) in GRAPH.items():
        for split in splits:
            cells = cells_for(run, split, f"eval/{split}", "graph", label)
            if cells:
                lines.append(_row(label, split, "own decision", _pool([(c["supported"], c.get("unsupported")) for c in cells]), len(cells)))
    lines += ["", "## ERGT retrained with one setting changed (`revision/results/ergt_settings`)", "",
              "Each variant is a new model trained from scratch with the same recipe and seeds; it is not an "
              "intervention on fixed weights. These variants were evaluated on the development splits only.", "", *HEADER]
    for key, (run, label, splits) in SETTINGS.items():
        for split in splits:
            cells = cells_for(run, split, f"eval/{split}/full", "single_path", label)
            if cells:
                lines.append(_row(label, split, "full", _pool([(c["supported"], c["unsupported"]) for c in cells]), len(cells)))
    lines += ["", "## ERGT, decision thresholds changed at evaluation (`revision/results/decision_thresholds`)", "",
              "The four trained ERGT models decide again with one threshold changed; no retraining. Row-wise "
              "comparisons with each decoder's own default are in `evidence/E10_thresholds.csv`.", "", *HEADER]
    base = RESULTS / "decision_thresholds"
    for split in DEV:
        records = []
        for s in SEEDS:
            record = _load(base / f"seed_{s}" / split / "metrics.json")
            if record is None:
                missing.append(f"decision thresholds: {split} seed {s}")
            else:
                records.append(record)
        for name in (records[0]["settings"] if records else {}):
            cells = [m["settings"][name]["single_path"] for m in records]
            change = ", ".join(f"{k} {v}" for k, v in records[0]["changes"][name].items()) or "reported thresholds"
            lines.append(_row("ERGT", split, change, _pool([(c["supported"], c["unsupported"]) for c in cells]), len(cells)))
    for path in sorted((RESULTS / "scaling").glob("scaling_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        names = list(record["parameters"])
        device = record["gpu"] if record["device"] == "cuda" else "CPU, " + str(record["threads"]) + " threads"
        lines += ["", f"## Forward cost at batch 1, {device} (`revision/results/scaling/{path.name}`): median seconds (peak GiB)", "",
                  "Actual token counts after repeating nine-token fact blocks to just below each nominal length. ERGT "
                  "models use trained weights (seed 21101); the sequence models are untrained timing controls (two "
                  "layers, width 64). Forward pass only: discrete search is excluded. These runs give no accuracy result.", "",
                  "Parameters: " + ", ".join(f"{n} {record['parameters'][n]:,}" for n in names), "",
                  "| Tokens | " + " | ".join(names) + " |", "| ---: |" + " ---: |" * len(names)]
        for cell in record["lengths"].values():
            def show(c):
                if c.get("status") != "ok":
                    return c.get("status", "-")
                peak = c.get("peak_memory_gib")
                return f"{c['median_s']:.3f}" + (f" ({peak:.2f})" if isinstance(peak, (int, float)) and peak == peak else "")
            lines.append(f"| {cell['tokens']} | " + " | ".join(show(cell.get(n, {})) for n in names) + " |")
        width_tokens = record["lengths"].get(str(record["width_length"]), {}).get("tokens", record["width_length"])
        lines += ["", f"Untrained ERGT at {width_tokens} actual tokens (nominal {record['width_length']}):", "",
                  "| ERGT width | Parameters | Median s | Peak GiB |", "| ---: | ---: | ---: | ---: |"]
        for width, cell in record["widths"].items():
            peak = cell.get("peak_memory_gib")
            peak = f"{peak:.2f}" if isinstance(peak, (int, float)) and peak == peak else "-"
            time_s = f"{cell['median_s']:.3f}" if cell.get("status") == "ok" else cell.get("status", "-")
            lines.append(f"| {width} | {cell['parameters']:,} | {time_s} | {peak} |")
    lines += ["", "## Interventions on fixed weights (`revision/results/p5_supplementary/graph_interventions`)", "", *HEADER]
    base = RESULTS / "p5_supplementary" / "graph_interventions"
    names = {"kernel_identity": "ERGT", "r1_cosine_tail": "ERGT + neighbour transport"}
    for cfg in sorted(p.name for p in base.glob("*")):
        for split in SPLITS:
            ivs = sorted({p.name for p in base.glob(f"{cfg}/seed_*/{split}/*") if (p / "metrics.json").exists()})
            for iv in ivs:
                cells = [m["single_path"] for s in SEEDS if (m := _load(base / cfg / f"seed_{s}" / split / iv / "metrics.json"))]
                if len(cells) != len(SEEDS):
                    missing.append(f"graph intervention {cfg} {split} {iv}: {len(cells)} of {len(SEEDS)} seeds")
                lines.append(_row(names.get(cfg, cfg), split, iv, _pool([(c["supported"], c["unsupported"]) for c in cells]), len(cells)))
    lines += ["", "## Question-role read-out: soft average replaced by a hard choice (`revision/results/hard_question_pooling`)", "",
              "| File | Rows changed | Correct, soft | Correct, hard |", "| --- | ---: | ---: | ---: |"]
    for path in sorted((RESULTS / "hard_question_pooling").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        for rule, result in record["rules"].items():
            lines.append(f"| `{path.name}` ({record['split']}, {rule}) | {result.get('rows_with_any_difference')} "
                         f"| {record['single_path_correct_soft']} | {result.get('single_path_correct_hard')} |")
    return lines, missing


def cmd_tables(check: bool) -> int:
    lines, missing = build_tables()
    if missing:
        print("FAILED: expected stored records are absent:", file=sys.stderr)
        for item in missing:
            print("  " + item, file=sys.stderr)
        return 1
    text = "\n".join(lines) + "\n"
    target = ROOT / "RESULTS_TABLES.md"
    if check:
        same = target.exists() and target.read_text(encoding="utf-8").replace("\r\n", "\n") == text
        print(("OK: RESULTS_TABLES.md equals the tables rebuilt from the stored records" if same
               else "DIFF: RESULTS_TABLES.md differs from the tables rebuilt from the stored records")
              + f" ({len(lines)} lines)")
        return 0 if same else 1
    target.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote RESULTS_TABLES.md ({len(lines)} lines)")
    return 0


# ------------------------------------------------------------------ reruns
def _stored_rows(path: Path) -> list[dict]:
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fields(model: str, stored: list[dict]) -> tuple[str, ...]:
    if model in ERGT_FAMILY or model in SETTINGS:
        return ("pred_single_path", "pred_original")
    if model in GRAPH:
        return ("graph",)
    return tuple(f for f in ("arm_a", "arm_b") if any(r.get(f) is not None for r in stored))


def compare(model: str, stored_path: Path, new_path: Path, limit: int) -> tuple[bool, str]:
    stored = _stored_rows(stored_path)
    new = _stored_rows(new_path)
    stored_ids = [r["example_id"] for r in stored]
    new_ids = [r["example_id"] for r in new]
    if not stored_ids or len(set(stored_ids)) != len(stored_ids):
        return False, f"stored rows empty or with duplicate example IDs: {stored_path}"
    if not new_ids or len(set(new_ids)) != len(new_ids):
        return False, "new rows empty or with duplicate example IDs"
    if limit:
        order = stored
        if model in ERGT_FAMILY or model in SETTINGS:      # the order in which a3_eval takes its subset
            order = sorted(stored, key=lambda r: (int(r["hops"]), r["scenario"], int(r["bypass"]),
                                                  r["example_id"].rsplit(":bypass_", 1)[0]))
        ids = [r["example_id"] for r in order]
        expected = ids[:: max(1, len(ids) // limit)][:limit]
        scope = f"subset check, {len(expected)} of {len(stored_ids)} rows (even stride)"
    else:
        expected = stored_ids
        scope = f"full check, {len(stored_ids)} rows"
    if new_ids != expected and set(new_ids) != set(expected):
        return False, f"{scope}: the new rows do not cover the expected example IDs"
    fields = _fields(model, stored)
    by_id = {r["example_id"]: r for r in stored}
    differ = 0
    for row in new:
        for field in fields:
            if field not in row or row[field] in (None, ""):
                return False, f"{scope}: prediction field {field!r} absent in the new rows"
            if str(row[field]) != str(by_id[row["example_id"]][field]):
                differ += 1
                break
    return differ == 0, f"{scope}: {len(new) - differ}/{len(new)} rows give the stored decisions ({', '.join(fields)})"


def stored_rows_path(model: str, run: Path, split: str) -> Path:
    if model in ERGT_FAMILY or model in SETTINGS:
        return run / "eval" / split / "full" / "rows.csv"
    return run / "eval" / split / "rows.jsonl"


def rerun(model: str, seed: int, split: str, limit: int) -> str:
    """Return 'ok', 'failed', 'missing' or 'inapplicable'."""
    run_dir, label, splits = ALL_MODELS[model]
    if split not in splits:
        print(f"{model} seed {seed} {split}: inapplicable; {label} has no stored evaluation on {split} "
              f"(stored: {', '.join(splits)})")
        return "inapplicable"
    if limit and split != "dev_short":
        print(f"{model} seed {seed} {split}: --limit is a quick check on dev_short only")
        return "inapplicable"
    run = RESULTS / run_dir / f"seed_{seed}"
    stored = stored_rows_path(model, run, split)
    absent = [p for p in (run / "checkpoint.pt", run / "run.json", stored) if not p.exists()]
    if absent:
        print(f"{model} seed {seed} {split}: MISSING " + ", ".join(p.relative_to(ROOT).as_posix() for p in absent))
        return "missing"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", model)
    out = ROOT / "verify_out" / "rerun" / name / f"seed_{seed}" / f"{split}_{f'limit{limit}' if limit else 'full'}_{stamp}"
    if out.exists():
        print(f"{model} seed {seed} {split}: output directory exists, refusing to reuse {out}")
        return "failed"
    out.parent.mkdir(parents=True, exist_ok=True)
    if model in ERGT_FAMILY:
        command = [sys.executable, "-m", "revision.common.a3_eval", "--run-dir", str(run), "--split", split,
                   "--out", str(out), "--force"]
    elif model in SETTINGS:
        command = [sys.executable, "-m", "revision.common.r2_jobs", "ergt-eval", "--name", model.split(":", 1)[1],
                   "--run-dir", str(run), "--split", split, "--out", str(out), "--force"]
    elif model in GRAPH:
        command = [sys.executable, "-m", "revision.common.r2_jobs", "graph-eval", "--run-dir", str(run),
                   "--split", split, "--out", str(out)]
    elif model.startswith("mamba"):
        command = [sys.executable, "-m", "revision.common.r2_jobs", "seq-eval", "--run-dir", str(run),
                   "--split", split, "--out", str(out), "--force"]
    else:
        command = [sys.executable, "-m", "revision.common.baseline_eval", "--run-dir", str(run), "--split", split,
                   "--out", str(out), "--force"]
    if limit:
        command += ["--limit", str(limit)]
    print(" ".join(command[1:]), flush=True)
    started = time.time()
    result = subprocess.run(command, cwd=ROOT)
    new = out / split / ("full/rows.csv" if model in ERGT_FAMILY or model in SETTINGS else "rows.jsonl")
    if result.returncode != 0:
        print(f"{model} seed {seed} {split}: FAILED, evaluator exited with code {result.returncode}")
        return "failed"
    if not new.exists() or new.stat().st_mtime < started - 1:
        print(f"{model} seed {seed} {split}: FAILED, no fresh result at {new.relative_to(ROOT).as_posix()}")
        return "failed"
    ok, message = compare(model, stored, new, limit)
    print(f"{model} seed {seed} {split}: {'OK' if ok else 'FAILED'}, {message}", flush=True)
    return "ok" if ok else "failed"


# ------------------------------------------------------------------ training commands
def training_command(key: str, seed: int, out: Path) -> list[str]:
    run_dir = ALL_MODELS[key][0]
    info = json.loads((RESULTS / run_dir / f"seed_{seed}" / "run.json").read_text(encoding="utf-8"))
    if key in SETTINGS:
        return ["-m", "revision.common.r2_jobs", "ergt-train", "--name", key.split(":", 1)[1], "--seed", str(seed),
                "--out", out.as_posix(), "--variant", info["variant"], "--lr-schedule", info["lr_schedule"],
                "--recipe", info["recipe"]]
    if key in GRAPH:
        return ["-m", "revision.common.r2_jobs", "graph-train", "--seed", str(seed), "--out", out.as_posix(),
                "--steps", str(info["steps"]), "--width", str(info["width"]), "--layers", str(info["layers"]),
                "--lr", str(info["lr"])]
    if key.startswith("mamba"):
        return ["-m", "revision.common.r2_jobs", "seq-train", "--seed", str(seed), "--out", out.as_posix(),
                "--supervision", info["supervision"], "--lr", str(info["lr"]), "--width", str(info["width"]),
                "--layers", str(info["layers"]), "--steps", str(info["steps"])]
    if key in ERGT_FAMILY:
        return ["-m", "revision.common.a3_train", "--seed", str(seed), "--out", out.as_posix(),
                "--variant", info["variant"], "--lr-schedule", info["lr_schedule"], "--recipe", info["recipe"]]
    return ["-m", "review_controls.colab_a3_baseline", "train", "--seed", str(seed), "--out", out.as_posix(),
            "--model", info["variant"], "--supervision", info["supervision"], "--lr", str(info["lr"]),
            "--width", str(info["width"]), "--layers", str(info["layers"]), "--steps", str(info["steps"])]


def _dir_name(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", key)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    tables = sub.add_parser("tables")
    tables.add_argument("--check", action="store_true", help="compare with RESULTS_TABLES.md without writing")
    sub.add_parser("coverage")
    one = sub.add_parser("rerun")
    one.add_argument("--model", choices=tuple(ALL_MODELS), default="ergt")
    one.add_argument("--seed", type=int, choices=SEEDS, default=21101)
    one.add_argument("--split", choices=SPLITS, default="test_id")
    one.add_argument("--limit", type=int, default=0, help="N rows of dev_short at an even stride")
    every = sub.add_parser("rerun-all")
    every.add_argument("--split", choices=SPLITS, default="test_id")
    every.add_argument("--models", nargs="+", default=list(DEFAULT_RERUN),
                       help="model keys, or 'all' (default: ERGT, ERGT + neighbour transport and the four selected "
                            "ALiBi and LRU baselines)")
    commands = sub.add_parser("commands")
    commands.add_argument("--out-root", default="retrained")
    args = parser.parse_args()
    if args.command == "tables":
        return cmd_tables(args.check)
    if args.command == "coverage":
        for key, (run, label, splits) in ALL_MODELS.items():
            print(f"{key:28s} {run:48s} {' '.join(splits)}")
        return 0
    if args.command == "commands":
        for key in ALL_MODELS:
            for seed in SEEDS:
                if not (RESULTS / ALL_MODELS[key][0] / f"seed_{seed}" / "run.json").exists():
                    print(f"# missing run record: {ALL_MODELS[key][0]}/seed_{seed}", file=sys.stderr)
                    continue
                print("python " + " ".join(training_command(key, seed, Path(args.out_root) / _dir_name(key) / f"seed_{seed}")))
        return 0
    if args.command == "rerun":
        status = rerun(args.model, args.seed, args.split, args.limit)
        return 0 if status == "ok" else 1
    models = list(ALL_MODELS) if args.models == ["all"] else args.models
    unknown = [m for m in models if m not in ALL_MODELS]
    if unknown:
        parser.error(f"unknown model keys: {', '.join(unknown)}")
    planned = [(m, s) for m in models for s in SEEDS]
    print(f"planned: {len(planned)} checkpoint evaluations ({len(models)} models x {len(SEEDS)} seeds) on {args.split}")
    status = {key: rerun(key[0], key[1], args.split, 0) for key in planned}
    counts = {k: sum(v == k for v in status.values()) for k in ("ok", "failed", "missing", "inapplicable")}
    print(f"planned {len(planned)}: {counts['ok']} reproduce every stored decision, {counts['failed']} failed, "
          f"{counts['missing']} missing, {counts['inapplicable']} inapplicable")
    for (m, s), v in status.items():
        if v in ("failed", "missing"):
            print(f"  {v}: {m} seed {s}")
    return 0 if counts["failed"] == 0 and counts["missing"] == 0 and counts["ok"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
