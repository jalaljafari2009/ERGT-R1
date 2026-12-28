"""Kinship relations of CLUTRR and the exact boundary solver over a read graph.

An edge (a, word, b) means "b is the `word` of a" (CLUTRR convention), for
example (Ashley, daughter, Lillian). A word is an abstract relation type and the
gender of b. The lexicon is the published one of CLUTRR
(`clutrr/store/relations_store.yaml`). The composition table over types is not
written by hand: `derive_type_rules` reads it from the proof states of the
training split, and `OFFICIAL_TYPE_RULES` (the published `rules_store.yaml`) is
kept only to check it.

The solver is a typed min-plus closure, the analogue of the boundary solver of
the A3 study: the state of a path is its composed relation (the register), the
cost of a path is the number of read edges it uses, and the answer is the
relation of the cheapest derivation from the query head to the query tail. It
abstains when no derivation exists or when the cheapest derivations disagree.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from typing import Iterable, Mapping

# word -> (abstract type, gender of the target entity)
LEXICON: dict[str, tuple[str, str]] = {
    "son": ("child", "male"), "daughter": ("child", "female"),
    "father": ("inv-child", "male"), "mother": ("inv-child", "female"),
    "husband": ("SO", "male"), "wife": ("SO", "female"),
    "brother": ("sibling", "male"), "sister": ("sibling", "female"),
    "grandson": ("grand", "male"), "granddaughter": ("grand", "female"),
    "grandfather": ("inv-grand", "male"), "grandmother": ("inv-grand", "female"),
    "son-in-law": ("in-law", "male"), "daughter-in-law": ("in-law", "female"),
    "father-in-law": ("inv-in-law", "male"), "mother-in-law": ("inv-in-law", "female"),
    "nephew": ("un", "male"), "niece": ("un", "female"),
    "uncle": ("inv-un", "male"), "aunt": ("inv-un", "female"),
}
WORDS: tuple[str, ...] = tuple(LEXICON)                    # class k + 1 of the reader; class 0 = no stated relation
WORD_INDEX = {word: index + 1 for index, word in enumerate(WORDS)}
NO_RELATION = 0
N_CLASSES = len(WORDS) + 1
WORD_OF = {value: key for key, value in LEXICON.items()}   # (type, gender) -> word
INVERSE_TYPE = {"child": "inv-child", "inv-child": "child", "sibling": "sibling", "SO": "SO",
                "grand": "inv-grand", "inv-grand": "grand", "un": "inv-un", "inv-un": "un",
                "in-law": "inv-in-law", "inv-in-law": "in-law"}

# Published composition rules (first edge type, second edge type) -> type. Check only.
OFFICIAL_TYPE_RULES: dict[tuple[str, str], str] = {
    ("child", "child"): "grand", ("child", "SO"): "in-law", ("child", "sibling"): "child",
    ("child", "inv-un"): "sibling", ("child", "inv-grand"): "inv-child",
    ("inv-child", "child"): "sibling", ("inv-child", "inv-child"): "inv-grand",
    ("inv-child", "sibling"): "inv-un",
    ("SO", "inv-child"): "inv-in-law", ("SO", "grand"): "grand", ("SO", "child"): "child",
    ("sibling", "sibling"): "sibling", ("sibling", "inv-grand"): "inv-grand",
    ("sibling", "child"): "un", ("sibling", "inv-child"): "inv-child",
    ("grand", "sibling"): "grand",
}


def normalise(word: str) -> str:
    return {"neice": "niece"}.get(word, word)


def inverse_word(word: str, source_gender: str) -> str:
    """(a, word, b) and the gender of a give (b, inverse, a)."""
    relation_type, _ = LEXICON[word]
    return WORD_OF[(INVERSE_TYPE[relation_type], source_gender)]


def derive_type_rules(proof_states: Iterable[str]) -> dict[tuple[str, str], str]:
    """Composition table over types, read from CLUTRR `proof_state` strings."""
    rules: dict[tuple[str, str], str] = {}
    for text in proof_states:
        for step in ast.literal_eval(text):
            for (head, word, tail), body in step.items():
                if len(body) != 2 or body[0][0] != head or body[1][2] != tail or body[0][2] != body[1][0]:
                    raise ValueError("unexpected proof step shape")
                first, second = normalise(body[0][1]), normalise(body[1][1])
                result = normalise(word)
                if LEXICON[result][1] != LEXICON[second][1]:
                    raise ValueError("composed relation does not keep the gender of the last edge")
                key = (LEXICON[first][0], LEXICON[second][0])
                value = LEXICON[result][0]
                if rules.setdefault(key, value) != value:
                    raise ValueError(f"composition is not a function at {key}")
    return rules


def compose(first: str, second: str, type_rules: Mapping[tuple[str, str], str]) -> str | None:
    result = type_rules.get((LEXICON[first][0], LEXICON[second][0]))
    return None if result is None else WORD_OF[(result, LEXICON[second][1])]


def solve(edges: Iterable[tuple[int, int, str]], head: int, tail: int,
          type_rules: Mapping[tuple[str, str], str], max_rounds: int = 64) -> dict:
    """Typed min-plus closure over the read edges.

    Returns {"answer": word or None, "status": "answered" | "no_path" | "tie",
    "cost": number of read edges on the cheapest derivation or None}.
    """
    cost: dict[tuple[int, int], dict[str, int]] = defaultdict(dict)
    for source, target, word in edges:
        if source == target:
            continue
        if cost[(source, target)].get(word, 10 ** 9) > 1:
            cost[(source, target)][word] = 1
    for _ in range(max_rounds):
        outgoing: dict[int, list[tuple[int, str, int]]] = defaultdict(list)
        for (source, target), words in cost.items():
            for word, value in words.items():
                outgoing[source].append((target, word, value))
        changed = False
        for (source, middle), words in list(cost.items()):
            for first, first_cost in list(words.items()):
                for target, second, second_cost in outgoing.get(middle, ()):
                    if target == source:
                        continue
                    result = compose(first, second, type_rules)
                    if result is None:
                        continue
                    total = first_cost + second_cost
                    if cost[(source, target)].get(result, 10 ** 9) > total:
                        cost[(source, target)][result] = total
                        changed = True
        if not changed:
            break
    found = cost.get((head, tail), {})
    if not found:
        return {"answer": None, "status": "no_path", "cost": None}
    best = min(found.values())
    winners = sorted(word for word, value in found.items() if value == best)
    if len(winners) > 1:
        return {"answer": None, "status": "tie", "cost": best}
    return {"answer": winners[0], "status": "answered", "cost": best}
