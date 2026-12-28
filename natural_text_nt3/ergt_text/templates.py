"""Sentence templates with a checked direction, and text-consistent labels.

Direction rule. A phrase "[X] ... his/her (up to two words) R [Y]" or
"[X]'s (up to two words) R, [Y]" states "Y is the R of X", when R's gender is Y's gender. Every CLUTRR
edge is checked against such a phrase when the story has one:

  agree     the stored edge is the stated one;
  reversed  the stored edge has the inverse type of the stated one (a CLUTRR template error);
            the edge is set to the text;
  other     any other disagreement; the edge is kept.

One-edge templates. A sentence with exactly two names that states exactly one stored edge between them
becomes the template "{A} ... {B}" with the word w of "B is the w of A". It is `checked` when the rule
above finds a phrase in it and the (corrected) word agrees with it; unchecked templates are not used by
the panels.
"""
from __future__ import annotations

import ast
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import kinship

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORDS = "|".join(sorted(kinship.WORDS, key=len, reverse=True))
PHRASES = (
    re.compile(r"\[([^\]]+)\](?:'s\s+)?[^\[\]]*?\b(?:his|her)\s+(?:\w+\s+){0,2}?(" + _WORDS + r")s?\b,?\s+\[([^\]]+)\]"),
    re.compile(r"\[([^\]]+)\]'s\s+(?:\w+\s+){0,2}?(" + _WORDS + r")s?\b,?\s+\[([^\]]+)\]"),
)
SLOT_PHRASES = tuple(re.compile(p.pattern.replace(r"\[([^\]]+)\]", r"\{([AB])\}").replace(r"[^\[\]]", r"[^{}]"))
                     for p in PHRASES)


def _inverse(word: str, gender_of_source: str) -> str:
    return kinship.inverse_word(word, gender_of_source)


def stated_by_text(story: str, names: list[str], genders: list[str]) -> dict[tuple[int, int], str]:
    """(a, b) -> word for every explicit phrase of the story, both directions."""
    index = {name: position for position, name in enumerate(names)}
    stated: dict[tuple[int, int], str] = {}
    for pattern in PHRASES:
        for match in pattern.finditer(story):
            left, word, right = match.group(1), match.group(2), match.group(3)
            if left not in index or right not in index or left == right:
                continue
            a, b = index[left], index[right]
            if kinship.LEXICON[word][1] != genders[b]:
                continue
            stated[(a, b)] = word
            stated[(b, a)] = _inverse(word, genders[a])
    return stated


def correct_row(row: dict) -> tuple[dict, Counter]:
    """The row with every reversed edge set to the text, and counts of the check."""
    names, genders = zip(*(item.split(":") for item in row["genders"].split(",")))
    pairs = ast.literal_eval(row["story_edges"])
    words = [kinship.normalise(word) for word in ast.literal_eval(row["edge_types"])]
    stated = stated_by_text(row["story"], list(names), list(genders))
    counts: Counter = Counter()
    fixed = []
    for (a, b), word in zip(pairs, words):
        text = stated.get((a, b))
        if text is None:
            counts["unchecked"] += 1
            fixed.append(word)
        elif text == word:
            counts["agree"] += 1
            fixed.append(word)
        elif kinship.LEXICON[text][0] == kinship.INVERSE_TYPE[kinship.LEXICON[word][0]]:
            counts["reversed"] += 1
            fixed.append(text)
        else:
            counts["other"] += 1
            fixed.append(word)
    out = dict(row)
    out["edge_types"] = repr(fixed)
    return out, counts


def solve_target(row: dict, type_rules) -> dict:
    """Answer of the query on the stated graph of a row (both directions)."""
    names, genders = zip(*(item.split(":") for item in row["genders"].split(",")))
    pairs = ast.literal_eval(row["story_edges"])
    words = ast.literal_eval(row["edge_types"])
    edges = [(int(a), int(b), w) for (a, b), w in zip(pairs, words)]
    edges += [(b, a, _inverse(w, genders[a])) for a, b, w in edges]
    head, tail = ast.literal_eval(row["query_edge"])
    return kinship.solve(edges, int(head), int(tail), type_rules)


def correct_split(rows: list[dict], type_rules) -> tuple[list[dict], dict]:
    """Corrected rows; a story whose corrected graph has no unique answer is dropped; a changed answer is
    taken from the solver. Returns the rows and a report."""
    kept, report = [], Counter()
    for row in rows:
        fixed, counts = correct_row(row)
        report.update({f"edges_{key}": value for key, value in counts.items()})
        if not counts["reversed"]:
            kept.append(fixed)
            continue
        report["stories_corrected"] += 1
        solved = solve_target(fixed, type_rules)
        if solved["status"] != "answered":
            report["stories_dropped_no_unique_answer"] += 1
            continue
        if solved["answer"] != kinship.normalise(row["target_text"]):
            report["stories_answer_changed"] += 1
            fixed["target_text"] = solved["answer"]
        kept.append(fixed)
    report["stories_in"] = len(rows)
    report["stories_out"] = len(kept)
    return kept, dict(sorted(report.items()))


def harvest(rows: list[dict]) -> dict[str, dict[str, int]]:
    """"word|gender of A" -> {template: count}; only checked one-edge templates (rows must be corrected
    first). The gender of A is kept because a template's pronouns refer to A."""
    pool: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        names, genders = zip(*(item.split(":") for item in row["genders"].split(",")))
        index = {name: position for position, name in enumerate(names)}
        pairs = ast.literal_eval(row["story_edges"])
        words = ast.literal_eval(row["edge_types"])
        table = {}
        for (a, b), word in zip(pairs, words):
            table[(int(a), int(b))] = word
            table[(int(b), int(a))] = _inverse(word, genders[int(a)])
        for sentence in SENTENCE_SPLIT.split(row["story"]):
            found = re.findall(r"\[([^\]]+)\]", sentence)
            if len(found) != 2 or found[0] == found[1] or any(name not in index for name in found):
                continue
            a, b = index[found[0]], index[found[1]]
            if (a, b) not in table:
                continue
            word = table[(a, b)]
            template = sentence.strip().replace(f"[{found[0]}]", "{A}").replace(f"[{found[1]}]", "{B}")
            if "[" in template or template.count("{A}") != 1 or template.count("{B}") != 1:
                continue
            if not _checked(template, word):
                continue
            pool[f"{word}|{genders[a]}"][template] += 1
    return {word: dict(sorted(counter.items())) for word, counter in sorted(pool.items())}


def _checked(template: str, word: str) -> bool:
    """The direction rule applied to a template: "{A} ... his R {B}" must say that B is the `word` of A."""
    for pattern in SLOT_PHRASES:
        match = pattern.search(template)
        if not match or match.group(1) == match.group(3):
            continue
        stated = match.group(2)
        if match.group(1) == "A":
            return stated == word
        # "{B} ... his R {A}": A is the R of B, so B is the inverse type of R of A
        return kinship.LEXICON[word][0] == kinship.INVERSE_TYPE[kinship.LEXICON[stated][0]]
    return False


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True), encoding="utf-8")
