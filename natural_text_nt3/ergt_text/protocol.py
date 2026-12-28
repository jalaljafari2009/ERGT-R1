"""Configuration of NT3.

Every training command is built here, so that `tune.py` and `run_all.py` cannot disagree.

    every model      corrected training split (data/nt3/train.csv), pretrained word vectors (glove100_50k),
                     batch 32, 500 warm-up steps, 16 000 steps, anchor reader with a stencil of 3,
                     random position offset up to 384 tokens in training
    every model      one tuning grid of four settings, scored on free data only;
                     the chosen setting is in config/TUNING_NT3.json

ERGT_NT_TINY=1 turns every command into a pipeline test (20 steps, 200 training stories, 40 evaluation
stories, tiny generated panels).
"""
from __future__ import annotations

import json
import os

from .runtime import PACKAGE_ROOT

TINY = os.environ.get("ERGT_NT_TINY") == "1"
PROTOCOL = PACKAGE_ROOT / ("_tiny_config" if TINY else "config")
TUNING_FILE = PROTOCOL / "TUNING_NT3.json"

SEEDS = (21101, 22307, 23509, 24733)
TUNING_SEED = 1
TUNING_HOPS = "2,3"          # tuning: train on 2 and 3 edges without the held-out templates
FINAL_HOPS = "2,3,4"         # final: the whole corrected training split, every template

FINAL_MODELS = ("ergt_identity", "ergt", "ergt_identity_noedge", "arm_b", "arm_a_s1", "arm_a_s3")
ERGT_FAMILY = ("ergt_identity", "ergt", "ergt_identity_noedge")
BASELINES = ("arm_b", "arm_a_s1", "arm_a_s3")

STEPS = "16000"
COMMON = ["--reader", "anchor_stencil", "--max-position-offset", "384", "--word-vectors", "glove100_50k",
          "--batch", "32", "--warmup", "500", "--steps", STEPS]
ERGT_GRID = {f"lr{lr}_phys{weight}": ["--hidden-dim", "96", "--lr", lr, "--physics-weight", weight]
             for lr in ("0.001", "0.0025") for weight in ("0.5", "0.1")}
TRANSFORMER_GRID = {f"dropout{dropout}_layers{layers}": ["--lr", "0.0005", "--dropout", dropout, "--layers", layers]
                    for dropout in ("0.1", "0.3") for layers in ("2", "4")}


def grid(model: str) -> dict[str, list[str]]:
    return ERGT_GRID if model in ERGT_FAMILY else TRANSFORMER_GRID


TINY_ARGS = ["--steps", "20", "--batch", "4", "--warmup", "5", "--max-train-rows", "200", "--max-eval-rows", "40",
             "--log-every", "10"]


def _tiny(arguments: list[str]) -> list[str]:
    if not TINY:
        return arguments
    kept, skip = [], False
    for value in arguments:
        if skip:
            skip = False
            continue
        if value in ("--steps", "--batch", "--warmup"):
            skip = True
            continue
        kept.append(value)
    return kept + TINY_ARGS


def tuning_jobs() -> list[tuple[str, str, list[str]]]:
    """(model, setting, arguments) of every tuning run: every model, its whole grid."""
    return [(model, setting, _tiny(COMMON + extra + ["--train-hops", TUNING_HOPS, "--seed", str(TUNING_SEED),
                                                     "--template-split", "tuning"]))
            for model in FINAL_MODELS for setting, extra in grid(model).items()]


def chosen_setting(model: str) -> str:
    if not TUNING_FILE.exists():
        raise SystemExit("run `python -m ergt_text.tune` first: the settings are not chosen yet")
    return json.loads(TUNING_FILE.read_text())["chosen"][model]["setting"]


def final_arguments(model: str, seed: int) -> list[str]:
    return _tiny(COMMON + grid(model)[chosen_setting(model)]
                 + ["--train-hops", FINAL_HOPS, "--seed", str(seed), "--dev-panels"])
