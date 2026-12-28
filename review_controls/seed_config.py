"""Shared study seed CLI and validation; no dataset reads."""
from .a3_dataset import STUDY_SEEDS

DEFAULT_SEED = STUDY_SEEDS[0]


def validate_seed(seed):
    if seed not in STUDY_SEEDS:
        raise ValueError(f"seed must be one of {STUDY_SEEDS}, got {seed}")
    return seed


def add_seed_argument(parser):
    parser.add_argument("--seed", type=int, choices=STUDY_SEEDS, required=True)


def example_seed(example):
    return validate_seed(int(example.example_id.split(":", 1)[0].removeprefix("seed_")))
