"""Read-only cross-check of the registered study. Python standard library only."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def text(path):
    return (ROOT / path).read_text(encoding="utf-8-sig")


def table(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise SystemExit("FAILED: " + message)


def run():
    config = json.loads(text("ergt_training_configuration.json"))
    manifest = json.loads(text("v8_1_selected_baseline_manifest.json"))
    recipe = manifest["selected_candidate"]["recipe"]
    pairs = list(zip(config["seeds"], config["data_seeds"]))
    require(len(set(pairs)) == len(pairs) == 4, "seed pairs")
    require(config["training_hop_pair_counts"] == {str(k): 28 for k in range(1, 9)},
            "registered ERGT training pool")
    require(config["id_hops"] == 1, "in-distribution split")
    require((config["native_readiness_min_hops"], config["native_readiness_max_hops"])
            == (2, 8), "ERGT readiness set")
    require(recipe["warmup_steps"] == 1400 and
            [(s["max_hop"], s["steps"]) for s in recipe["curriculum_stages"]]
            == [(2, 400), (4, 500), (8, 1400)], "Transformer schedule")
    points = [r for r in table("training_points.csv") if r["model"] == "direct_transformer"]
    resources = table("T12_resource_disclosure.csv")
    require(len(points) == 60 and len(resources) == 8, "row counts")
    log = text("excerpts/colab_log_transformer_lines.txt").splitlines()
    parsed = [dict(re.findall(r"(\w+)=(\S+)", line)) for line in log]
    log_signatures = Counter((r["candidate"], r["stage"], int(r["step"]), float(r["loss"]),
                              float(r["id"]), float(r["pair"]), r["stable"]) for r in parsed)
    csv_signatures = Counter((r["candidate"], r["stage"], int(r["step"]), float(r["loss"]),
                              float(r["id_accuracy"]), float(r["pair_exact"]),
                              r["stable_streak"] + "/" + r["stable_required"]) for r in points)
    require(log_signatures == csv_signatures, "training records and Colab excerpts")
    print("optimization_seed  data_seed  warmup_records  last_update  ERGT_freeze_update")
    for opt, seed in pairs:
        def belongs(r):
            return (int(r["optimization_seed"]), int(r["data_seed"])) == (opt, seed)
        series = [r for r in points if belongs(r)]
        steps = sorted(int(r["step"]) for r in series)
        require(steps == [1, *range(recipe["eval_interval"], recipe["warmup_steps"] + 1,
                                    recipe["eval_interval"])], f"training steps for {opt}")
        require(all(r["candidate"] == recipe["candidate_id"] and r["stage"] == "warmup"
                    and r["stable_streak"] == "0" and r["stable_required"] == "2"
                    for r in series), f"warm-up and stability for {opt}")
        runs = {r["model"]: r for r in resources if belongs(r)}
        tr = runs["Direct Transformer Baseline"]
        er = runs["ERGT Geometric Model"]
        require(int(tr["optimizer_steps"]) == int(tr["steps_completed"]) == steps[-1],
                f"Transformer counters in T12 for {opt}")
        frozen = int(float(er["selected_checkpoint_step"]))
        require(frozen == int(er["optimizer_steps"]) == {17117:700, 18313:700,
                19501:1000, 20707:1000}[opt], f"ERGT freeze update for {opt}")
        require(int(er["steps_completed"]) == frozen + 2, f"ERGT T12 counters for {opt}")
        print(f"{opt:17}  {seed:9}  {len(series):14}  {steps[-1]:11}  {frozen:18}")
    print("PASS. The 60 Transformer records agree with the log and T12.")
    print("All four runs ended in warm-up. See README.md for the sampler and field update.")


if __name__ == "__main__":
    run()
