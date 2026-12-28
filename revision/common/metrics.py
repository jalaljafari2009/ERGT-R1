"""Compact decision metrics shared by every evaluator of the revision pipeline.

A row is a dict with: gold (0, 1 or 2 = abstain), hops, bypass, scenario,
group_id and one prediction column per decision rule. Abstaining on a supported
row is an error; any answer on an unsupported row is a false accept.
"""
from __future__ import annotations

from collections import defaultdict


def _supported(rows, key):
    n = len(rows)
    if not n:
        return None
    correct = sum(row[key] == row["gold"] for row in rows)
    abstain = sum(row[key] == 2 for row in rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(int(row[key] == row["gold"]))
    return {"n": n, "correct": correct, "accuracy": correct / n,
            "abstain": abstain, "abstain_rate": abstain / n,
            "wrong": n - correct - abstain, "wrong_rate": (n - correct - abstain) / n,
            "n_groups": len(groups),
            "group_accuracy": sum(sum(v) / len(v) for v in groups.values()) / len(groups)}


def _unsupported(rows, key):
    n = len(rows)
    if not n:
        return None
    accepted = sum(row[key] in (0, 1) for row in rows)
    return {"n": n, "false_accept": accepted, "false_accept_rate": accepted / n}


def decision_metrics(rows, key: str) -> dict:
    supported = [row for row in rows if row["gold"] in (0, 1)]
    unsupported = [row for row in rows if row["gold"] == 2]

    def split(population, field, function):
        values = sorted({row[field] for row in population}, key=str)
        return {str(value): function([row for row in population if row[field] == value], key)
                for value in values}

    return {
        "supported": {"all": _supported(supported, key),
                      "by_hops": split(supported, "hops", _supported),
                      "by_bypass": split(supported, "bypass", _supported),
                      "by_scenario": split(supported, "scenario", _supported)},
        "unsupported": {"all": _unsupported(unsupported, key),
                        "by_hops": split(unsupported, "hops", _unsupported),
                        "by_mechanism": split(unsupported, "scenario", _unsupported)},
    }
