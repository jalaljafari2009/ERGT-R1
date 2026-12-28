"""Audit a raw-text shortcut in the registered ERGT cohorts.

The prediction reads only the serialization. Gold labels are accessed after
prediction, solely to score it. No model, graph supervision, or metadata is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "canonical_registered_inputs.jsonl"
NORMAL = ("action_1", "cone_open", "transport_100", "deficit_0", "terminal_100")


def predict(raw_text: str) -> int:
    """Return candidate A (0), B (1), or abstention (2) from layout cues."""
    tokens = raw_text.split()
    if not tokens or tokens[0] != "nodes":
        raise ValueError("missing nodes header")
    header_end = tokens.index(";")
    names = tokens[1:header_end]
    if len(names) < 3 or len(names) % 2 != 1 or len(set(names)) != len(names):
        raise ValueError("unexpected node header")
    half = (len(names) - 1) // 2
    if tokens[header_end + 1] != "facts":
        raise ValueError("missing facts marker")
    query_start = tokens.index("query", header_end + 2)
    facts = tokens[header_end + 2 : query_start]
    if len(facts) % 9:
        raise ValueError("unexpected event width")

    abnormal_sides: set[int] = set()
    for offset in range(0, len(facts), 9):
        event = facts[offset : offset + 9]
        if event[-1] != ";":
            raise ValueError("unexpected event terminator")
        target = event[2]
        if tuple(event[3:8]) != NORMAL:
            position = names.index(target)
            if position == 0:
                raise ValueError("abnormal event targets the source")
            abnormal_sides.add(0 if position <= half else 1)
    if len(abnormal_sides) == 2:
        return 2
    if not abnormal_sides:
        raise ValueError("no abnormal event found")
    return 1 - next(iter(abnormal_sides))


def audit(path: Path) -> dict[str, object]:
    cohorts: dict[str, dict[str, int]] = defaultdict(lambda: {"examples": 0, "correct": 0})
    errors: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            predicted = predict(row["record"]["raw_text"])
            gold = int(row["record"]["supervision"]["answer_id"])
            cohort = str(row["cohort"])
            cohorts[cohort]["examples"] += 1
            cohorts[cohort]["correct"] += predicted == gold
            if predicted != gold and len(errors) < 10:
                errors.append({"line": line_number, "cohort": cohort, "prediction": predicted, "gold": gold})
    summary = {
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "method": "raw-text node-header half plus nondefault event condition; no graph traversal",
        "cohorts": dict(sorted(cohorts.items())),
        "total_examples": sum(item["examples"] for item in cohorts.values()),
        "total_correct": sum(item["correct"] for item in cohorts.values()),
        "first_errors": errors,
    }
    summary["accuracy"] = summary["total_correct"] / summary["total_examples"]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.input)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
