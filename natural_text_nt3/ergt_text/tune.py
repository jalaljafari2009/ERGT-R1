"""Tuning of every model on development data.

    python -m ergt_text.tune            # run the grids (resumable), then choose
    python -m ergt_text.tune --choose   # only choose, from finished runs

Every model, the two ERGT models included, is trained with each setting of its
grid (`protocol.grid`) on the 2- and 3-edge stories of the training split that
use none of the held-out sentence templates (seed 1, not one of the final seeds).
It is scored on the 4-edge stories of the same split that are written mostly
(at least half of their sentences) with held-out templates: longer stories,
written in sentences the model has not seen, as in the test panels.

Rule: highest accuracy on those stories; ties by accuracy on the 4-edge stories
written only with seen templates, then by the setting name. The choice is
written to config/TUNING_NT3.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

from . import colab, protocol, train
from .runtime import PACKAGE_ROOT

TUNING_ROOT = PACKAGE_ROOT / "results" / ("_tiny_tuning" if protocol.TINY else "tuning")
RULE = ("max accuracy on held-out-template 4-edge stories; ties: seen-template 4-edge accuracy, "
        "then setting name")


def _run_dir(model: str, setting: str):
    return TUNING_ROOT / model / setting


def run_grid(device: str | None) -> None:
    for model, setting, arguments in protocol.tuning_jobs():
        out = _run_dir(model, setting)
        if (out / "DONE").exists():
            print(f"skip {model} {setting}: complete", flush=True)
            continue
        if out.exists():
            shutil.rmtree(out)
        command = ["--model", model, "--out", str(out), *arguments]
        if device:
            command += ["--device", device]
        train.main(command)
        colab.mirror()


def _score(model: str, setting: str) -> dict:
    run = json.loads((_run_dir(model, setting) / "run.json").read_text())
    results = run["results"]
    unseen = results["held_out_templates"]["all"]
    seen = results.get("seen_templates", {}).get("all", {"accuracy": 0.0})
    return {"setting": setting, "held_out_templates_4_edges": unseen["accuracy"],
            "held_out_templates_abstain": unseen["abstain"], "held_out_templates_wrong": unseen["wrong"],
            "held_out_templates_n": unseen["n"], "seen_templates_4_edges": seen["accuracy"],
            "validation": results["validation"]["all"]["accuracy"], "steps": run["recipe"]["steps"],
            "lr": run["recipe"]["lr"], "dropout": run["options"].get("dropout"),
            "layers": run["options"].get("layers"), "physics_weight": run["options"].get("physics_weight")}


def choose() -> dict:
    if protocol.TUNING_FILE.exists():
        raise SystemExit(f"{protocol.TUNING_FILE.name} exists; remove it to choose again")
    missing = [f"{model}/{setting}" for model, setting, _ in protocol.tuning_jobs()
               if not (_run_dir(model, setting) / "DONE").exists()]
    if missing:
        raise SystemExit("tuning runs missing: " + ", ".join(missing))
    table = {model: [_score(model, setting) for setting in protocol.grid(model)] for model in protocol.FINAL_MODELS}
    chosen = {model: max(sorted(rows, key=lambda row: row["setting"], reverse=True),
                         key=lambda row: (row["held_out_templates_4_edges"], row["seen_templates_4_edges"]))
              for model, rows in table.items()}
    record = {"chosen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tiny": protocol.TINY,
              "rule": RULE, "chosen": chosen, "grid": table}
    protocol.PROTOCOL.mkdir(parents=True, exist_ok=True)
    protocol.TUNING_FILE.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--choose", action="store_true", help="skip training; choose from finished runs")
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    if not args.choose:
        run_grid(args.device)
    record = choose()
    for model, row in record["chosen"].items():
        print(f"{model}: {row['setting']} (held-out templates, 4 edges {row['held_out_templates_4_edges']:.4f}; "
              f"seen templates {row['seen_templates_4_edges']:.4f}; validation {row['validation']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
