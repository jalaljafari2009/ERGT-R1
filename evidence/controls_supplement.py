"""Build evidence/A3_additional_controls.md from the distributed evidence tables.

Every number is read from the CSV tables in evidence/ (which `rebuild_tables.py --check` compares with the
stored records); nothing is typed by hand and no model is run.

    python evidence/controls_supplement.py            # write verify_out/evidence/A3_additional_controls.md
    python evidence/controls_supplement.py --check    # compare with evidence/A3_additional_controls.md
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
EV = PROJECT / "evidence"
CHECK = "--check" in sys.argv[1:]
OUT = EV / "A3_additional_controls.md" if CHECK else PROJECT / "verify_out" / "evidence" / "A3_additional_controls.md"
SEEDS = ("21101", "22307", "23509", "24733")
SPLITS = ("dev_short", "dev_long", "test_id", "test_ood", "test_id_fresh", "test_ood_fresh")


def rows(name):
    with open(EV / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def index(table):
    out = defaultdict(dict)
    for r in table:
        out[(r["model"], r["split"], r["rule"])][r["seed"]] = r
    return out


def frac(a, b):
    return f"{int(a):,}/{int(b):,}"


def group_dir(r):
    src = r["source"]
    return src.split("/seed_")[0] + "/"


L = []
w = L.append

w("# A3 · additional controls")
w("")
w("[Evidence index](../00_READ_FIRST.md)")
w("")
w("Each count is correct supported answers over supported rows. Abstentions and wrong answers on")
w("supported rows are given separately; false accepts are counted over the unsupported rows. Per-seed")
w("cells are in seed order 21101, 22307, 23509, 24733. Every number is read from the tables named in")
w("each section, which list the source file of every seed; `python evidence/rebuild_tables.py --check`")
w("rebuilds them from the stored records. Development (`dev_short`, `dev_long`), test (`test_id`,")
w("`test_ood`) and fresh test panels (`test_id_fresh`, `test_ood_fresh`) are kept apart, and settings")
w("evaluated only on development splits have no test rows.")
w("")


def table(idx, keys, h32=False, extra_label=None):
    head = "| Model | Read-out | Split | " + " | ".join(SEEDS) + " | Pooled | Abstain | Wrong | False accepts |"
    if h32:
        head += " 32 hops |"
    w(head)
    w("|" + " --- |" * 3 + " ---: |" * (len(SEEDS) + 4) + (" ---: |" if h32 else ""))
    for model, rule, label, readout in keys:
        for split in SPLITS + ("train",):
            cell = idx.get((model, split, rule))
            if not cell or "pooled" not in cell:
                continue
            p = cell["pooled"]
            seeds = " | ".join(frac(cell[s]["correct"], cell[s]["supported"]) for s in SEEDS)
            line = (f"| {label} | {readout} | {split} | {seeds} | {frac(p['correct'], p['supported'])} | "
                    f"{int(p['abstain']):,} | {int(p['wrong']):,} | {frac(p['false_accept'], p['unsupported'])} |")
            if h32:
                line += f" {frac(p['h32_correct'], p['h32_n'])} |" if int(p["h32_n"]) else " — |"
            w(line)


def merge(pooled, by_seed):
    idx = index(by_seed)
    for r in pooled:
        key = (r["model"], r["split"], r["rule"])
        if key in idx:
            idx[key]["pooled"] = r
    return idx


base = merge([r for r in rows("E4_baselines.csv") if r["intervention"] == "full"],
             [r for r in rows("E4_baselines_by_seed.csv") if r["intervention"] == "full"])

# ---------------------------------------------------------------- 1 Mamba-style
w("## 1. Mamba-style selective state-space model")
w("")
w("Sources: [E4_baselines.csv](E4_baselines.csv), [E4_baselines_by_seed.csv](E4_baselines_by_seed.csv);")
w("runs in `revision/results/comparators/mamba_*`; selection in [E4_selection.md](E4_selection.md).")
w("S1 is trained on the answer only. S3 is trained on the answer and the reading targets; setting t1 is")
w("the Arm A selection and t6 the Arm B selection. The readout not selected for a configuration is")
w("listed for completeness and marked as such.")
w("")
table(base, [
    ("mamba_S1_t1", "arm_a", "S1, t1", "Arm A (selected)"),
    ("mamba_S3_t1", "arm_a", "S3, t1", "Arm A (selected)"),
    ("mamba_S3_t6", "arm_b", "S3, t6", "Arm B (selected)"),
    ("mamba_S3_t1", "arm_b", "S3, t1", "Arm B (not selected)"),
    ("mamba_S3_t6", "arm_a", "S3, t6", "Arm A (not selected)"),
], h32=True)
w("")

# ---------------------------------------------------------------- 2 graph network
graph = merge(rows("E4_graph_reference.csv"), rows("E4_graph_reference_by_seed.csv"))
w("## 2. Graph network on the parsed facts (reference with privileged input)")
w("")
w("Sources: [E4_graph_reference.csv](E4_graph_reference.csv), [E4_graph_reference_by_seed.csv](E4_graph_reference_by_seed.csv);")
w("runs in `revision/results/comparators/graph_t6/`. The network receives the facts of each row parsed")
w("from the text and decides with its own rule (A, B or abstain); it does not read the text.")
w("")
table(graph, [("graph_t6", "graph", "Graph network, t6", "own rule")], h32=True)
w("")

# ---------------------------------------------------------------- 3 extended baselines
w("## 3. S3 baselines trained for 57,600 updates")
w("")
w("Sources: [E4_baselines.csv](E4_baselines.csv), [E4_baselines_by_seed.csv](E4_baselines_by_seed.csv);")
w("runs in `revision/results/p3d_baseline_capacity/extended/`. 57,600 updates are 8 times the selected")
w("ALiBi budget of 7,200 and 32 times the selected LRU budget of 1,800; settings otherwise as selected.")
w("`train` rows measure the fit on each seed's own training split (training fit, not evaluation).")
w("")
table(base, [
    ("alibi_S3_t5x8", "arm_a", "ALiBi S3, t5, 57,600 updates", "Arm A"),
    ("alibi_S3_t5x8", "arm_b", "ALiBi S3, t5, 57,600 updates", "Arm B"),
    ("lru_S3_t2x8", "arm_a", "LRU S3, t2, 57,600 updates", "Arm A"),
    ("lru_S3_t2x8", "arm_b", "LRU S3, t2, 57,600 updates", "Arm B"),
], h32=True)
w("")

# ---------------------------------------------------------------- 4 retrained settings
e2 = merge([r for r in rows("E2_A3.csv") if r["source_group"].startswith("retrained")],
           [r for r in rows("E2_A3_by_seed.csv") if r["source_group"].startswith("retrained")])
ref = merge([r for r in rows("E2_A3.csv") if r["source_group"] == "evaluation" and r["intervention"] == "full"],
            [r for r in rows("E2_A3_by_seed.csv") if r["source_group"] == "evaluation" and r["intervention"] == "full"])
SETTINGS = [
    ("kernel_identity", "ERGT as reported (reference)", ref),
    ("topk8", "top-k 8 (reported 16)", e2),
    ("topk32", "top-k 32", e2),
    ("gamma0", "symbol-code gain 0 in the initial field", e2),
    ("answer_only", "answer labels only", e2),
    ("retrain_no_closure", "multiscale links and floor removed", e2),
    ("retrain_no_memory", "edge memory removed", e2),
    ("retrain_no_backreaction", "event back-reaction removed", e2),
    ("r1_cosine_tail", "ERGT + neighbour transport as reported (reference)", ref),
    ("nt_tau036", "ERGT + neighbour transport, τ 0.36 (reported 0.72)", e2),
    ("nt_tau144", "ERGT + neighbour transport, τ 1.44", e2),
]
w("## 4. ERGT retrained with one setting changed (development splits only)")
w("")
w("Sources: [E2_A3.csv](E2_A3.csv), [E2_A3_by_seed.csv](E2_A3_by_seed.csv) (`retrained setting`);")
w("runs in `revision/results/ergt_settings/`. Each setting is a new model trained with the named change")
w("in every forward pass, evaluated on `dev_short` (tuning split) and `dev_long` (monitoring split). The")
w("reference rows are the reported models on the same splits. Single-path rule.")
w("")
w("| Setting | Split | " + " | ".join(SEEDS) + " | Pooled | Abstain | Wrong | False accepts | 32 hops |")
w("| --- | --- |" + " ---: |" * (len(SEEDS) + 5))
for model, label, idx in SETTINGS:
    for split in ("dev_short", "dev_long"):
        cell = idx.get((model, split, "single_path"))
        if not cell or "pooled" not in cell:
            raise SystemExit(f"missing {model} {split}")
        p = cell["pooled"]
        seeds = " | ".join(frac(cell[s]["correct"], cell[s]["supported"]) for s in SEEDS)
        h = frac(p["h32_correct"], p["h32_n"]) if int(p["h32_n"]) else "—"
        w(f"| {label} | {split} | {seeds} | {frac(p['correct'], p['supported'])} | {int(p['abstain']):,} | "
          f"{int(p['wrong']):,} | {frac(p['false_accept'], p['unsupported'])} | {h} |")
w("")

err = defaultdict(dict)
for r in rows("E10_setting_errors.csv"):
    err[(r["setting"], r["split"], r["hops"])][r["seed"]] = r
w("**Where the failures come from.** Source: [E10_setting_errors.csv](E10_setting_errors.csv), from")
w("the row files of each run. Supported failures (abstentions and wrong answers) by hop, pooled over")
w("seeds: how many have at least one reference event rejected by the reachability gate, how many misread")
w("the question boundary, and how many read the source, both candidates, the boundary and every scored")
w("event edge correctly. Only settings and splits with failures are listed.")
w("")
w("| Setting | Split | Hops | Failures | Abstain | Wrong | Reference event rejected | Boundary misread | Read correctly |")
w("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for (setting, split, hop), cell in err.items():
    p = cell["pooled"]
    if int(p["failures"]) == 0:
        continue
    w(f"| {setting} | {split} | {hop} | {int(p['failures']):,} | {int(p['abstain']):,} | {int(p['wrong']):,} | "
      f"{int(p['failures_reference_event_rejected']):,} | {int(p['failures_boundary_misread']):,} | "
      f"{int(p['failures_scored_events_and_roles_correct']):,} |")
w("")

# ---------------------------------------------------------------- 5 answer-only probes
w("## 5. Answer-only training: probes at the last logged step")
w("")
w("Source: [E10_training_probes.csv](E10_training_probes.csv), from each run's `probe_history.csv`. The")
w("teacher weight of the answer-only runs is 0 at every logged update (read from `losses.jsonl`). Probe")
w("cohorts have 64 rows each; `supported_bypass_0/1` are supported, `unsupported_mixed` is unsupported.")
w("")
w("| Model | Seed | Step | Cohort | Event recall | Boundary accuracy | Answer accuracy | Abstention rate |")
w("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
for r in rows("E10_training_probes.csv"):
    w(f"| {r['model']} | {r['seed']} | {r['step']} | {r['cohort']} | {float(r['program_event_recall']):.3f} | "
      f"{float(r['boundary_final_accuracy']):.3f} | {float(r['accuracy']):.3f} | {float(r['abstain_rate']):.3f} |")
w("")

# ---------------------------------------------------------------- 6 thresholds
thr = [r for r in rows("E10_thresholds.csv") if r["seed"] == "pooled"]
w("## 6. Decision thresholds changed at evaluation (frozen ERGT)")
w("")
w("Source: [E10_thresholds.csv](E10_thresholds.csv), from `revision/results/decision_thresholds/seed_*/<split>/rows.jsonl`.")
w("The four trained ERGT models decide every `dev_short` row (768) and every `dev_long` row (1,536) again,")
w("one threshold changed at a time, under both decision rules. Each row is compared with the same row under")
w("the default threshold of the same rule. The default setting (`task`) reproduces the stored evaluation in")
w("every row. No model is retrained.")
w("")
w("| Setting | Rule | Split | Rows | Correct supported | Abstain | Wrong | False accepts | Changed vs default | Into or out of abstention |")
w("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for r in thr:
    w(f"| {r['setting']} | {r['decoder']} | {r['split']} | {int(r['rows']):,} | {frac(r['correct'], r['supported'])} | "
      f"{int(r['abstain']):,} | {int(r['wrong']):,} | {frac(r['false_accept'], r['unsupported'])} | "
      f"{int(r['changed_vs_own_default']):,} | {int(r['changed_into_or_out_of_abstention']):,} |")
w("")
w("The original rule's lower supported counts (384/512 and 768/1,024) also occur when it is given the")
w("reference events ([E1](E1_decoders.csv)): they are a property of that rule on these rows and do not")
w("change with any threshold.")
w("")

TEXT = "\n".join(L)
if CHECK:
    if not OUT.exists() or OUT.read_text(encoding="utf-8") != TEXT:
        raise SystemExit(f"DIFFERS: {OUT.relative_to(PROJECT).as_posix()}")
    print("OK: A3_additional_controls.md matches the evidence tables")
else:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(TEXT, encoding="utf-8", newline="\n")
    print("wrote", OUT.relative_to(PROJECT).as_posix(), len(L), "lines")
