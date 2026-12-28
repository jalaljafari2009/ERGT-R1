"""Fresh A3 test panels: two further test panels from the same generator with new seeds.

The panels are made by the A3 generator (`review_controls.prototype_benchmark.make_a3_group`)
with the same plan as `test_id` and `test_ood` (`review_controls.a3_dataset.PLAN`, eight groups per
cell) and new split seeds, `study seed + 700_003` and `study seed + 800_003` (the other splits use
offsets 0 to 400_003). Every raw text is new: its SHA-256 differs from that of every row of the five
other splits of the same study seed.

    python -m revision.common.fresh_splits make      # writes revision/data/a3_fresh/ (once; deterministic)
    python -m revision.common.fresh_splits verify    # re-generates and compares with the files on disk
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from .paths import REPO, REVISION, SEEDS, setup_imports
from . import registry

setup_imports()

from review_controls import a3_dataset  # noqa: E402
from review_controls.prototype_benchmark import SCENARIOS, make_a3_group  # noqa: E402

FRESH_ROOT = REVISION / "data" / "a3_fresh"
FRESH_SPLITS = {"test_id_fresh": ("test_id", 700_003), "test_ood_fresh": ("test_ood", 800_003)}


def _rows(split: str, seed: int) -> list[dict]:
    template, offset = FRESH_SPLITS[split]
    rng = random.Random(seed + offset)
    rows = []
    for family, hops_values in a3_dataset.PLAN[template]:
        for hops in hops_values:
            for scenario in SCENARIOS:
                for index in range(a3_dataset.GROUPS_PER_CELL[template]):
                    group_id = f"seed_{seed}:{split}:{family}:{hops}:{scenario}:{index}"
                    for row in make_a3_group(rng, hops, scenario, family, group_id):
                        rows.append({**row, "split": split})
    return rows


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make(check_only: bool = False) -> dict:
    report = {"created_utc": registry.now(), "splits": {}}
    for seed in SEEDS:
        registered = set()
        for split in a3_dataset.SPLIT_OFFSETS:
            path = a3_dataset.HERE / "a3_seeds" / f"seed_{seed}" / f"{split}.jsonl"
            for line in path.read_text(encoding="utf-8").splitlines():
                if line:
                    registered.add(_digest(json.loads(line)["raw_text"]))
        fresh_texts: set[str] = set()
        for split in FRESH_SPLITS:
            rows = _rows(split, seed)
            digests = {_digest(r["raw_text"]) for r in rows}
            if len(digests) != len(rows):
                raise AssertionError(f"{split} seed {seed}: duplicate raw text inside the panel")
            if digests & registered:
                raise AssertionError(f"{split} seed {seed}: {len(digests & registered)} rows repeat a registered split")
            if digests & fresh_texts:
                raise AssertionError(f"{split} seed {seed}: overlaps the other fresh panel")
            fresh_texts |= digests
            longest = max(len(r["raw_text"].split()) for r in rows) + a3_dataset.PAPER_DISTRACTOR_TOKENS
            if longest > a3_dataset.SAFE_LIMIT:
                raise AssertionError(f"{split} seed {seed}: {longest} tokens exceed the safe limit")
            path = FRESH_ROOT / f"seed_{seed}" / f"{split}.jsonl"
            text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
            if check_only:
                if path.read_text(encoding="utf-8") != text:
                    raise AssertionError(f"{registry.rel(path)} differs from the generator output")
            else:
                if path.exists():
                    raise FileExistsError(f"{registry.rel(path)} exists; fresh panels are made once")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8", newline="\n")
            report["splits"][f"seed_{seed}/{split}"] = {"rows": len(rows), "max_tokens_with_distractors": longest,
                                                        "sha256": hashlib.sha256(text.encode()).hexdigest()}
    if not check_only:
        (FRESH_ROOT / "MANIFEST.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def load_fresh(split: str, seed: int) -> list[dict]:
    if split not in FRESH_SPLITS:
        raise ValueError(f"unknown fresh panel {split}")
    manifest = json.loads((FRESH_ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    path = FRESH_ROOT / f"seed_{seed}" / f"{split}.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["splits"][f"seed_{seed}/{split}"]["sha256"]:
        raise ValueError(f"{registry.rel(path)} does not match MANIFEST.json")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("make", "verify"))
    args = parser.parse_args()
    make(check_only=args.command == "verify")


if __name__ == "__main__":
    main()
