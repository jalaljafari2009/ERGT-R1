"""Build the NT3 data from the public CLUTRR files (run once, when the package is made).

    python -m ergt_text.build_data

  data/nt3/train.csv, validation.csv   gen_train234 train / validation with reversed edges set to the text
  data/nt3/template_pools.json         checked one-edge templates: "train" (from train + validation) and
                                       "test" (from the two CLUTRR test files, minus every train template)
  data/nt3/names.json                  first names by gender, from every file
  data/nt3/BUILD_NT3.json              counts and SHA-256 of everything above
"""
from __future__ import annotations

import hashlib
import json

from . import kinship, templates
from .generator import NAMES, NT3_DATA, POOLS
from .runtime import PACKAGE_ROOT

SOURCES = {
    "train": PACKAGE_ROOT / "data" / "gen_train234_test2to10" / "train.csv",
    "validation": PACKAGE_ROOT / "data" / "gen_train234_test2to10" / "validation.csv",
    "test_234": PACKAGE_ROOT / "data" / "gen_train234_test2to10" / "test.csv",
    "test_23": PACKAGE_ROOT / "data" / "gen_train23_test2to10" / "test.csv",
}


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    raw = {name: templates.read_csv(path) for name, path in SOURCES.items()}
    rules = kinship.derive_type_rules(row["proof_state"] for row in raw["train"])
    report = {"sources_sha256": {name: _sha(path) for name, path in SOURCES.items()}}
    corrected = {}
    for name, rows in raw.items():
        corrected[name], report[f"correction_{name}"] = templates.correct_split(rows, rules)
    for name in ("train", "validation"):
        templates.write_csv(NT3_DATA / f"{name}.csv", corrected[name])
    train_pool = templates.harvest(corrected["train"] + corrected["validation"])
    seen = {template for value in train_pool.values() for template in value}
    test_pool = templates.harvest(corrected["test_234"] + corrected["test_23"])
    test_pool = {key: {t: n for t, n in value.items() if t not in seen} for key, value in test_pool.items()}
    test_pool = {key: value for key, value in test_pool.items() if value}
    templates.write_json(POOLS, {"train": train_pool, "test": test_pool})
    names = {"male": set(), "female": set()}
    for rows in raw.values():
        for row in rows:
            for item in row["genders"].split(","):
                name, gender = item.split(":")
                names[gender].add(name)
    templates.write_json(NAMES, {gender: sorted(values) for gender, values in names.items()})
    report["pools"] = {pool: {"templates": sum(len(v) for v in value.values()),
                              "keys": {key: len(v) for key, v in sorted(value.items())}}
                       for pool, value in (("train", train_pool), ("test", test_pool))}
    report["names"] = {gender: len(values) for gender, values in names.items()}
    report["files_sha256"] = {path.name: _sha(path) for path in
                              (NT3_DATA / "train.csv", NT3_DATA / "validation.csv", POOLS, NAMES)}
    (NT3_DATA / "BUILD_NT3.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "pools"}, indent=1))
    print({pool: value["templates"] for pool, value in report["pools"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
