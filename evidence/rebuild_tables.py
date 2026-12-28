"""Rebuild the E1-E8 and E10 evidence tables from the stored records of an extracted ERGT-reviewer folder.

    python evidence/rebuild_tables.py            # writes verify_out/evidence/
    python evidence/rebuild_tables.py --check    # rebuilds in memory and compares with evidence/; writes nothing

Python 3.11 or later, standard library only. No model is run. Inputs are the stored
metrics.json, rows, run.json, loss logs, probe histories and checkpoint bytes.
Each table names the source file of every record. A missing expected record stops the
script with an error; it is never filled in.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "verify_out" / "evidence"
DISTRIBUTED = PROJECT / "evidence"
SEEDS = (21101, 22307, 23509, 24733)
TEST_PANELS = ("test_id", "test_ood", "test_id_fresh", "test_ood_fresh")
ALL_A3 = ("dev_short", "dev_long", *TEST_PANELS)


class Missing(RuntimeError):
    pass


def require(test: bool, message: str) -> None:
    if not test:
        raise Missing(message)


NAMES = sorted(p.relative_to(PROJECT).as_posix() for d in ("natural_text_nt3/results", "revision/results")
               for p in (PROJECT / d).rglob("*") if p.is_file())
NAME_SET = set(NAMES)


def read(n: str) -> str:
    return (PROJECT / n).read_text(encoding="utf-8-sig")


def jo(n: str) -> dict:
    return json.loads(read(n))


def csv_rows(n: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(read(n))))


def jsonl(n: str) -> list[dict]:
    return [json.loads(line) for line in read(n).splitlines() if line.strip()]


def table_text(records: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buffer.getvalue()


def pct(x: float) -> float:
    return round(x * 100, 4)


def summarized(rr: list[dict], key: list[str], num: str, den: str) -> list[dict]:
    groups = defaultdict(list)
    for v in rr:
        groups[tuple(v[k] for k in key)].append(v)
    out = []
    for keys in sorted(groups):
        g = groups[keys]
        require(len({v["seed"] for v in g}) == len(g), f"duplicate seed in {keys}")
        acc = [v[num] / v[den] for v in g]
        totals = {k: sum(v[k] for v in g) for k in g[0]
                  if k not in key + ["seed", "source"] and all(type(v[k]) is int for v in g)}
        out.append({**dict(zip(key, keys)), "runs": len(g), "pooled_pct": pct(totals[num] / totals[den]),
                    "seed_sd_pp": pct(statistics.stdev(acc)) if len(g) > 1 else "", "min_seed_pct": pct(min(acc)),
                    **totals})
    return out


# ------------------------------------------------------------------ A3 evaluation records (E1, E2, E4)
LEGACY_TRAIN_FIT = "revision/results/p3d_baseline_capacity/train_fit/extended/"


def a3_records():
    a3, seq, graph, decoders, tuning = [], [], [], [], []
    for n in NAMES:
        if not (n.startswith("revision/results/") and n.endswith("/metrics.json")):
            continue
        if "/comparators/tuning/" in n:
            v = jo(n)
            trial = n.split("/comparators/tuning/")[1].split("/")
            for arm in ("arm_a", "arm_b", "graph"):
                if v.get(arm):
                    s, u = v[arm]["supported"]["all"], v[arm]["unsupported"]["all"]
                    tuning.append(dict(family=trial[0], trial=trial[1], readout=arm, seed=v["seed"],
                                       split=v["split"], steps=v["training_steps"], lr=v["lr"],
                                       parameters=v["parameters"], supported=s["n"], correct=s["correct"],
                                       abstain=s["abstain"], wrong=s["wrong"], unsupported=u["n"],
                                       correct_rejections=u["n"] - u["false_accept"],
                                       correct_all=s["correct"] + u["n"] - u["false_accept"], source=n))
            continue
        if n.startswith(LEGACY_TRAIN_FIT):
            # Same seed-21101 records as extended/<model>/seed_21101/train_fit/: verified equal, counted once.
            twin = n.replace("p3d_baseline_capacity/train_fit/extended/", "p3d_baseline_capacity/extended/")
            twin = twin.replace("/metrics.json", "").rsplit("/", 1)
            twin = f"{twin[0]}/{twin[1]}/train_fit/metrics.json"
            a, b = jo(n), jo(twin)
            require(all(a[k] == b[k] for k in ("arm_a", "arm_b", "seed", "split")), f"legacy record differs: {n}")
            require(read(n.replace("metrics.json", "rows.jsonl")) == read(twin.replace("metrics.json", "rows.jsonl")),
                    f"legacy rows differ: {n}")
            continue
        if not ("/eval/" in n or "/graph_interventions/" in n or "/train_fit/" in n):
            continue
        v = jo(n)
        if "/graph_interventions/" in n:
            section = "graph interventions"
        elif "/train_fit/" in n:
            section = "training fit"
        elif "/ergt_settings/" in n:
            section = "retrained setting (development only)"
        else:
            section = "evaluation"
        model = n.split("/seed_")[0].split("/")[-1]
        for rule in ("single_path", "arm_a", "arm_b", "graph"):
            if not v.get(rule):
                continue
            s, u = v[rule]["supported"]["all"], v[rule]["unsupported"]["all"]
            h = v[rule]["supported"]["by_hops"].get("32")
            record = dict(model=model, source_group=section, split=v["split"], intervention=v.get("intervention", "full"),
                          rule=rule, seed=v["seed"], supported=s["n"], correct=s["correct"], abstain=s["abstain"],
                          wrong=s["wrong"], unsupported=u["n"], false_accept=u["false_accept"],
                          h32_n=h["n"] if h else 0, h32_correct=h["correct"] if h else 0, source=n)
            require(record["correct"] + record["abstain"] + record["wrong"] == record["supported"], n)
            (a3 if rule == "single_path" else graph if rule == "graph" else seq).append(record)
            if section == "evaluation" and model == "kernel_identity" and record["intervention"] == "full":
                src = n[:-12] + "rows.csv"
                sup = [r for r in csv_rows(src) if r["gold_answer"] != "2"]
                d = dict(split=v["split"], seed=v["seed"], supported=len(sup))
                for k in ("gold_original", "gold_single_path", "pred_original", "pred_single_path"):
                    d[k + "_correct"] = sum(r[k] == r["gold_answer"] for r in sup)
                require(d["pred_single_path_correct"] == s["correct"], src)
                d["source"] = src
                decoders.append(d)
    return a3, seq, graph, decoders, tuning


# ------------------------------------------------------------------ E3 question read-out (unchanged method)
def question_records():
    pool = []
    for n in NAMES:
        if not (n.startswith("revision/results/hard_question_pooling/") and n.endswith(".json")):
            continue
        v = jo(n)
        if v["split"] == "dev_short" and "_light" in n:
            continue
        for rule, part in v["rules"].items():
            for desc, q in (("soft", v["metrics_soft"]), ("hard", part["metrics_hard"])):
                if desc == "soft" and rule != "top_token":
                    continue  # one baseline per checkpoint
                s, u = q["supported"]["all"], q["unsupported"]["all"]
                h = q["supported"]["by_hops"].get("32")
                correct = s["correct"] + u["n"] - u["false_accept"]
                require(correct == (v["single_path_correct_soft"] if desc == "soft" else part["single_path_correct_hard"]), n)
                pool.append(dict(model=v["config"], split=v["split"], readout="soft" if desc == "soft" else rule,
                                 seed=v["seed"], supported=s["n"], correct=s["correct"], abstain=s["abstain"],
                                 wrong=s["wrong"], unsupported=u["n"], false_accept=u["false_accept"],
                                 correct_all=correct, all_rows=v["n_rows"], h32_n=h["n"] if h else 0,
                                 h32_correct=h["correct"] if h else 0, source=n))
    return pool


# ------------------------------------------------------------------ E5, E6 NT3 (unchanged method)
def nt3_records():
    nt, t4 = [], []
    for n in NAMES:
        if not (n.startswith("natural_text_nt3/results/final/") and n.endswith("/rows.csv")):
            continue
        model, seed, split = n.split("/")[3], int(n.split("/")[4][5:]), n.split("/")[-2]
        if split not in ("validation", "t1", "t2", "t3", "t4", "t5", "dev_t4", "dev_t1"):
            continue
        data = csv_rows(n)
        if split in ("t4", "dev_t4"):
            if model.startswith("arm_a"):
                continue
            require(all(r["answerable"] == "0" for r in data), n)
            nr = sum(r["status"] != "answered" for r in data)
            t4.append(dict(model=model, panel=split, seed=seed, unanswerable=len(data), correct_abstentions=nr,
                           false_accepts=len(data) - nr, source=n))
            continue
        bands = [("all", data)] + ([("5-10 and 12", [r for r in data if int(r["hops"]) > 4])] if split == "t1" else [])
        for group, rr in bands:
            correct = sum(r["correct"] == "1" for r in rr)
            abstain = sum(r["status"] != "answered" for r in rr)
            nt.append(dict(model=model, panel=split, band=group, seed=seed, n=len(rr), correct=correct,
                           abstain=abstain, wrong=len(rr) - correct - abstain, source=n))
    return nt, t4


# ------------------------------------------------------------------ E7 timing and scaling
def timing_records():
    timing, scaling = [], []
    for n in NAMES:
        if n.startswith("revision/results/") and "/timing/" in n and n.endswith(".json"):
            v = jo(n)
            for length, c in v["lengths"].items():
                for model, obj in c.items():
                    timing.append(dict(device=v["gpu"] or "CPU", seed=v["seed"], length=length, configuration=model,
                                       repeats=v["repeats"], threads=v["threads"],
                                       median_ms=round(obj["median_s"] * 1000, 4), source=n))
        if n.startswith("revision/results/scaling/") and n.endswith(".json"):
            v = jo(n)
            device = v["gpu"] if v["device"] == "cuda" else f"CPU ({v['threads']} threads)"
            for nominal, cell in v["lengths"].items():
                for model in v["parameters"]:
                    c = cell.get(model, {})
                    peak = c.get("peak_memory_gib")
                    scaling.append(dict(series="length", device=device, nominal_tokens=nominal, actual_tokens=cell["tokens"],
                                        width="", model=model, trained_weights="yes" if model.startswith("ERGT") else "no",
                                        status=c.get("status", "not run"),
                                        median_ms=round(c["median_s"] * 1000, 4) if c.get("status") == "ok" else "",
                                        peak_gib=round(peak, 4) if isinstance(peak, (int, float)) and peak == peak else "",
                                        repeats=v["repeats"], source=n))
            for width, c in v["widths"].items():
                peak = c.get("peak_memory_gib")
                scaling.append(dict(series="width", device=device, nominal_tokens=v["width_length"],
                                    actual_tokens=v["lengths"].get(str(v["width_length"]), {}).get("tokens", ""),
                                    width=width, model="ERGT (untrained)", trained_weights="no",
                                    status=c.get("status", "not run"),
                                    median_ms=round(c["median_s"] * 1000, 4) if c.get("status") == "ok" else "",
                                    peak_gib=round(peak, 4) if isinstance(peak, (int, float)) and peak == peak else "",
                                    repeats=v["repeats"], source=n))
    return timing, scaling


# ------------------------------------------------------------------ E8 checkpoints, versions, inventory
DECLARED = {  # run group -> evaluated splits declared for every seed (intentional coverage)
    "p2_kernel_swap/kernel_identity": ALL_A3, "p1_action_recipe/r1_cosine_tail": ALL_A3,
    "p2_kernel_swap/kernel_qk": ("dev_short", "dev_long", "test_id", "test_ood"),
    "p2_kernel_swap/kernel_random": ("dev_short", "dev_long", "test_id", "test_ood"),
    "p5_supplementary/kernel_mix25": ("dev_short", "dev_long", "test_id", "test_ood"),
    "p5_supplementary/kernel_mix50": ("dev_short", "dev_long", "test_id", "test_ood"),
    **{f"p6_world_design/{m}": ("dev_short", "dev_long", "test_id_fresh", "test_ood_fresh")
       for m in ("world_mix1", "world_mix2", "world_learned1", "world_local1")},
    **{f"p3_baselines/final/{m}": ALL_A3 for m in ("alibi_S1_t1", "alibi_S3_t5", "lru_S1_t1", "lru_S3_t2")},
    **{f"p3d_baseline_capacity/extended/{m}": ("train", "dev_short", "dev_long") for m in ("alibi_S3_t5x8", "lru_S3_t2x8")},
    **{f"comparators/{m}": ALL_A3 for m in ("mamba_S1_t1", "mamba_S3_t1", "mamba_S3_t6", "graph_t6")},
    **{f"ergt_settings/{m}": ("dev_short", "dev_long") for m in (
        "topk8", "topk32", "gamma0", "answer_only", "retrain_no_closure", "retrain_no_memory",
        "retrain_no_backreaction", "nt_tau036", "nt_tau144")},
}
NT3_DECLARED = ("validation", "dev_t1", "dev_t4", "t1", "t2", "t3", "t4", "t5")


def checkpoint_records():
    meta, inventory = [], []
    for n in NAMES:
        if not (n.endswith("/run.json") and n[:-8] + "checkpoint.pt" in NAME_SET):
            continue
        v = jo(n)
        pt = n[:-8] + "checkpoint.pt"
        actual = hashlib.sha256((PROJECT / pt).read_bytes()).hexdigest()
        require(actual == v["checkpoint_sha256"], f"checkpoint bytes differ from run record: {pt}")
        nt3 = "natural_text_nt3" in n
        meta.append(dict(checkpoint=pt, sha256_in_run=v["checkpoint_sha256"], sha256_in_release=actual, seed=v["seed"],
                         gpu=v["device_name"], parameters=v["parameters"],
                         steps=v["recipe"]["steps"] if nt3 else v["steps"], run_record=n))
        folder = n[:-9]
        group = folder.rsplit("/seed_", 1)[0]
        if nt3:
            evaluated = sorted({x.split("/eval/")[1].split("/")[0] for x in NAMES
                                if x.startswith(folder + "/eval/") and x.endswith("/rows.csv")})
            declared = NT3_DECLARED
        else:
            key = group.removeprefix("revision/results/")
            declared = DECLARED.get(key)
            require(declared is not None, f"no declared coverage for {key}")
            evaluated = sorted({("train" if "/train_fit/" in x else x.split("/eval/")[1].split("/")[0])
                                for x in NAMES if x.startswith(folder + "/") and x.endswith("/metrics.json")
                                and ("/eval/" in x or "/train_fit/" in x)})
        missing = [s for s in declared if s not in evaluated]
        inventory.append(dict(study="NT3" if nt3 else "A3", run_group=group, seed=v["seed"], run_record=n,
                              checkpoint=pt, checkpoint_matches_record="yes", device=v["device_name"],
                              steps=meta[-1]["steps"], declared_splits=" ".join(declared),
                              evaluated_splits=" ".join(evaluated), missing_declared=" ".join(missing)))
        require(not missing, f"declared evaluation missing for {folder}: {missing}")
    for n in NAMES:  # tuning trials keep their records but no checkpoint
        if n.startswith("revision/results/comparators/tuning/") and n.endswith("/run.json"):
            folder = n[:-9]
            v = jo(n)
            evaluated = sorted({x.split("/eval/")[1].split("/")[0] for x in NAMES
                                if x.startswith(folder + "/eval/") and x.endswith("/metrics.json")})
            inventory.append(dict(study="A3", run_group=folder, seed=v["seed"], run_record=n,
                                  checkpoint="not distributed (tuning trial; selection record only)",
                                  checkpoint_matches_record="", device=v["device_name"], steps=v["steps"],
                                  declared_splits="dev_short", evaluated_splits=" ".join(evaluated),
                                  missing_declared="" if evaluated == ["dev_short"] else "dev_short"))
            require(evaluated == ["dev_short"], f"tuning evaluation missing for {folder}")
    groups = defaultdict(set)
    for row in inventory:
        if "/tuning/" not in row["run_group"]:
            groups[row["run_group"]].add(row["seed"])
    for group, seeds in groups.items():
        require(seeds == set(SEEDS), f"seed missing in {group}: {sorted(set(SEEDS) - seeds)}")
    prod = []
    for name in ("matched_data.py", "physics_core.py", "world_contract.py"):
        hist = {jo(m)["locked_runtime_sha256"][name] for m in NAMES
                if m.startswith("natural_text_nt3/results/final/") and m.endswith("/run.json")}
        require(len(hist) == 1, name)
        past = next(iter(hist))
        fn = "ergt_runtime/ergt_reviewer/" + name
        now = hashlib.sha256((PROJECT / fn).read_bytes()).hexdigest()
        prod.append(dict(file=fn, NT3_run_sha256=past, review_copy_sha256=now, byte_match="yes" if now == past else "no"))
    return meta, prod, inventory


# ------------------------------------------------------------------ E4 learning curves (CSV and static SVG)
CURVES = ("alibi_S1_t1", "alibi_S3_t5", "lru_S1_t1", "lru_S3_t2", "alibi_S3_t5x8", "lru_S3_t2x8",
          "mamba_S1_t1", "mamba_S3_t1", "mamba_S3_t6", "graph_t6")


def curve_records():
    data, coverage = [], []
    for recipe in CURVES:
        seeds_found = []
        for seed in SEEDS:
            hits = [n for n in NAMES if f"/{recipe}/seed_{seed}/" in n
                    and n.endswith(("/baseline_losses.jsonl", "/graph_losses.jsonl"))]
            if not hits:
                continue
            path = hits[0]
            log = jsonl(path)
            seeds_found.append(seed)
            width = max(1, len(log) // 60)
            for start in range(0, len(log), width):
                block = log[start:start + width]
                if "loss" in block[0]:  # graph network: answer loss only
                    values = [statistics.mean(x["loss"] for x in block), 0.0, statistics.mean(x["loss"] for x in block)]
                else:
                    values = [statistics.mean(x[k] for x in block) for k in ("answer_loss", "auxiliary_loss", "total_loss")]
                data.append(dict(recipe=recipe, seed=seed, first_step=start + 1, last_step=start + len(block),
                                 mean_answer_loss=values[0], mean_auxiliary_loss=values[1], mean_total_loss=values[2],
                                 source=path))
        final_runs = sorted({int(n.split("/seed_")[1].split("/")[0]) for n in NAMES
                             if f"/{recipe}/seed_" in n and n.endswith("/checkpoint.pt")})
        coverage.append(dict(recipe=recipe, final_runs=len(final_runs), loss_traces=len(seeds_found),
                             seeds_with_trace=" ".join(map(str, seeds_found)),
                             seeds_without_trace=" ".join(str(s) for s in final_runs if s not in seeds_found)))
    return data, coverage


def curves_svg(data: list[dict], coverage: list[dict]) -> str:
    """Small multiples: each seed a thin grey line, the mean across available seeds in blue."""
    cols, pw, ph, ml, mt, gap = 5, 230, 150, 46, 58, 34
    rows_n = (len(CURVES) + cols - 1) // cols
    width, height = cols * (pw + gap) + ml, rows_n * (ph + mt) + 60
    ymax = max(d["mean_answer_loss"] for d in data)
    ymax = max(1.0, round(ymax + 0.05, 1))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           'font-family="Helvetica, Arial, sans-serif" font-size="11">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text x="{ml}" y="20" font-size="14" fill="#191919">Answer loss during training, A3 baselines and comparators '
           '(mean per block of updates)</text>',
           f'<text x="{ml}" y="38" fill="#666666">Grey: one line per seed with a stored loss trace. Blue: mean over those seeds. '
           'Each panel has its own update axis. Source: E4_learning_curves.csv.</text>']
    cover = {c["recipe"]: c for c in coverage}
    for i, recipe in enumerate(CURVES):
        cx, cy = ml + (i % cols) * (pw + gap), 60 + (i // cols) * (ph + mt) + 22
        series = defaultdict(list)
        for d in data:
            if d["recipe"] == recipe:
                series[d["seed"]].append(((d["first_step"] + d["last_step"]) / 2, d["mean_answer_loss"]))
        c = cover[recipe]
        note = f'{c["loss_traces"]} of {c["final_runs"]} seeds'
        out.append(f'<text x="{cx}" y="{cy - 8}" fill="#191919" font-size="12">{recipe} · {note}</text>')
        if not series:
            continue
        xmax = max(x for pts in series.values() for x, _ in pts)
        def px(x): return cx + x / xmax * pw
        def py(y): return cy + ph - y / ymax * ph
        for frac in (0, 0.5, 1):
            y = py(frac * ymax)
            out.append(f'<line x1="{cx}" x2="{cx + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e4e4e4" stroke-width="1"/>')
            out.append(f'<text x="{cx - 4}" y="{y + 4:.1f}" text-anchor="end" fill="#666666">{frac * ymax:.2g}</text>')
        out.append(f'<text x="{cx + pw}" y="{cy + ph + 14}" text-anchor="end" fill="#666666">{int(xmax):,} updates</text>')
        out.append(f'<text x="{cx}" y="{cy + ph + 14}" fill="#666666">0</text>')
        for pts in series.values():
            path = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in pts)
            out.append(f'<polyline points="{path}" fill="none" stroke="#9c9c9c" stroke-width="1"/>')
        length = min(len(p) for p in series.values())
        mean = [(statistics.mean(p[k][0] for p in series.values()), statistics.mean(p[k][1] for p in series.values()))
                for k in range(length)]
        path = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in mean)
        out.append(f'<polyline points="{path}" fill="none" stroke="#257de0" stroke-width="2"/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ E10 additional A3 controls
SETTINGS = ("topk8", "topk32", "gamma0", "answer_only", "retrain_no_closure", "retrain_no_memory",
            "retrain_no_backreaction", "nt_tau036", "nt_tau144")


def threshold_records():
    out = []
    for seed in SEEDS:
        for split in ("dev_short", "dev_long"):
            base = f"revision/results/decision_thresholds/seed_{seed}/{split}"
            require(f"{base}/rows.jsonl" in NAME_SET, f"missing {base}/rows.jsonl")
            meta = jo(f"{base}/metrics.json")
            rows = jsonl(f"{base}/rows.jsonl")
            ids = [r["example_id"] for r in rows]
            require(len(ids) == len(set(ids)) and ids, f"duplicate or empty example IDs in {base}")
            stored = {r["example_id"]: r for r in csv_rows(
                f"revision/results/p2_kernel_swap/kernel_identity/seed_{seed}/eval/{split}/full/rows.csv")}
            require(set(stored) == set(ids), f"threshold rows differ from the stored evaluation: {base}")
            for decoder in ("single_path", "original"):
                default = {r["example_id"]: r[f"task:{decoder}"] for r in rows}
                matches = sum(int(stored[k][f"pred_{decoder}"]) == default[k] for k in ids)
                for setting in meta["settings"]:
                    pred = {r["example_id"]: r[f"{setting}:{decoder}"] for r in rows}
                    gold = {r["example_id"]: r["gold"] for r in rows}
                    sup = [k for k in ids if gold[k] != 2]
                    uns = [k for k in ids if gold[k] == 2]
                    changed = [k for k in ids if pred[k] != default[k]]
                    out.append(dict(setting=setting, decoder=decoder, split=split, seed=seed, rows=len(ids),
                                    supported=len(sup), correct=sum(pred[k] == gold[k] for k in sup),
                                    abstain=sum(pred[k] == 2 for k in sup),
                                    wrong=sum(pred[k] not in (2, gold[k]) for k in sup), unsupported=len(uns),
                                    false_accept=sum(pred[k] != 2 for k in uns),
                                    changed_vs_own_default=len(changed),
                                    changed_into_or_out_of_abstention=sum((pred[k] == 2) != (default[k] == 2) for k in changed),
                                    default_matches_stored_evaluation=matches, source=f"{base}/rows.jsonl"))
    return out


def probe_records():
    out = []
    for label, folder in (("answer_only", "revision/results/ergt_settings/answer_only"),
                          ("ERGT (reference)", "revision/results/p2_kernel_swap/kernel_identity")):
        for seed in SEEDS:
            path = f"{folder}/seed_{seed}/probe_history.csv"
            require(path in NAME_SET, f"missing {path}")
            rows = csv_rows(path)
            last = max(int(r["step"]) for r in rows)
            for r in rows:
                if int(r["step"]) == last:
                    out.append(dict(model=label, seed=seed, step=last, cohort=r["cohort"], n=int(r["n"]),
                                    teacher_weight=r["teacher_weight"],
                                    program_event_recall=round(float(r["program_event_recall"]), 6),
                                    boundary_final_accuracy=round(float(r["boundary_final_accuracy"]), 6),
                                    accuracy=round(float(r["accuracy"]), 6), abstain_rate=round(float(r["abstain_rate"]), 6),
                                    source=path))
        for seed in SEEDS:
            log = f"{folder}/seed_{seed}/losses.jsonl"
            weights = {json.loads(line)["teacher_weight"] for line in read(log).splitlines() if line.strip()}
            if label == "answer_only":
                require(weights == {0.0}, f"answer-only run used a nonzero teacher weight: {log}")
    return out


def settings_error_records():
    out = []
    for setting in SETTINGS:
        for seed in SEEDS:
            for split in ("dev_short", "dev_long"):
                path = f"revision/results/ergt_settings/{setting}/seed_{seed}/eval/{split}/full/rows.csv"
                require(path in NAME_SET, f"missing {path}")
                rows = csv_rows(path)
                require(len({r["example_id"] for r in rows}) == len(rows), f"duplicate IDs in {path}")
                for hop in sorted({r["hops"] for r in rows}, key=int):
                    sup = [r for r in rows if r["hops"] == hop and r["gold_answer"] != "2"]
                    fail = [r for r in sup if r["pred_single_path"] != r["gold_answer"]]
                    roles = lambda r: r["source_correct"] == r["candidates_correct"] == r["boundaries_correct"] == "1"
                    exact = [r for r in fail if roles(r) and r["all_edges_correct"] == "1"]
                    out.append(dict(setting=setting, split=split, hops=int(hop), seed=seed, supported=len(sup),
                                    correct=len(sup) - len(fail), abstain=sum(r["pred_single_path"] == "2" for r in fail),
                                    wrong=sum(r["pred_single_path"] != "2" for r in fail), failures=len(fail),
                                    failures_reference_event_rejected=sum(int(r["n_world_gate_rejected_gold"]) > 0 for r in fail),
                                    failures_boundary_misread=sum(r["boundaries_correct"] != "1" for r in fail),
                                    failures_scored_events_and_roles_correct=len(exact),
                                    exact_read_with_reference_event_rejected=sum(int(r["n_world_gate_rejected_gold"]) > 0
                                                                                 for r in exact),
                                    source=path))
    return out


def pooled(records: list[dict], key: tuple[str, ...]) -> list[dict]:
    groups = defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in key)].append(r)
    out = []
    for values in groups:
        g = groups[values]
        require(sorted(r["seed"] for r in g) == list(SEEDS), f"seeds incomplete for {values}")
        out.extend(g)
        row = dict(zip(key, values))
        for field in g[0]:
            if field in row:
                continue
            row[field] = "pooled" if field == "seed" else "" if field in ("source", "step", "teacher_weight") else (
                sum(r[field] for r in g) if all(isinstance(r[field], int) for r in g) else "")
        out.append(row)
    return out


# ------------------------------------------------------------------ main
def build() -> dict[str, str]:
    a3, seq, graph, decoders, tuning = a3_records()
    pool = question_records()
    nt, t4 = nt3_records()
    timing, scaling = timing_records()
    meta, prod, inventory = checkpoint_records()
    curves, coverage = curve_records()
    files = {
        "E1_decoders.csv": decoders,
        "E2_A3_by_seed.csv": a3, "E2_A3.csv": summarized(a3, ["model", "source_group", "split", "intervention", "rule"], "correct", "supported"),
        "E3_question_by_seed.csv": pool, "E3_question.csv": summarized(pool, ["model", "split", "readout"], "correct", "supported"),
        "E4_baselines_by_seed.csv": seq, "E4_baselines.csv": summarized(seq, ["model", "source_group", "split", "intervention", "rule"], "correct", "supported"),
        "E4_graph_reference_by_seed.csv": graph,
        "E4_graph_reference.csv": summarized(graph, ["model", "source_group", "split", "intervention", "rule"], "correct", "supported"),
        "E4_comparator_tuning.csv": tuning,
        "E4_learning_curves.csv": curves, "E4_learning_curve_coverage.csv": coverage,
        "E5_NT3_by_seed.csv": nt, "E5_NT3.csv": summarized(nt, ["model", "panel", "band"], "correct", "n"),
        "E6_rejection_by_seed.csv": t4, "E6_rejection.csv": summarized(t4, ["model", "panel"], "correct_abstentions", "unanswerable"),
        "E7_forward_only.csv": timing, "E7_scaling.csv": scaling,
        "E8_checkpoints.csv": meta, "E8_versions.csv": prod, "E8_inventory.csv": inventory,
        "E10_thresholds.csv": pooled(threshold_records(), ("setting", "decoder", "split")),
        "E10_training_probes.csv": probe_records(),
        "E10_setting_errors.csv": pooled(settings_error_records(), ("setting", "split", "hops")),
    }
    text = {name: table_text(records) for name, records in files.items()}
    text["E4_learning_curves.svg"] = curves_svg(curves, coverage)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the distributed tables in evidence/; write nothing")
    args = parser.parse_args()
    try:
        tables = build()
    except Missing as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    if args.check:
        bad = []
        for name, content in tables.items():
            path = DISTRIBUTED / name
            ok = path.is_file() and path.read_text(encoding="utf-8").replace("\r\n", "\n") == content
            print(f"{'OK  ' if ok else 'DIFF'} {name}")
            bad += [] if ok else [name]
        print(f"{len(tables) - len(bad)}/{len(tables)} tables equal the distributed copies")
        return 1 if bad else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in tables.items():
        (OUT / name).write_text(content, encoding="utf-8", newline="\n")
    print(f"{len(tables)} files written to {OUT.relative_to(PROJECT).as_posix()}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
