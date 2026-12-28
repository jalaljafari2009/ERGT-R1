"""New kinship stories in CLUTRR's language, with correct and unambiguous labels.

A story is a simple path of k stated edges through a random family tree, from the query head to the query
tail, as in CLUTRR. Each edge is written with one checked one-edge template (`templates.py`) of the pool
of the panel, with new names. A story is kept only when the relation of the tail to the head in the tree is
one of the 20 relation words and the typed min-plus solver, on the stated edges, gives exactly that answer.

Panels (generated from fixed seeds; files in data/nt3/panels/):

  dev_t1   training pool, k = 2..6                     development; calibration
  dev_t4   training pool, k = 4, 6, one link removed   calibration of end-to-end abstention
  t1       test pool, k = 2-10 and 12                  test; primary
  t2       training pool, same lengths                 test; phrasing seen, stories new
  t3       new test-pool stories (k = 4, 8, 10) + distractor sentences, in random order   test
  t4       new test-pool stories (k = 4, 8, 10) with one link removed: no answer in the text   test
  t5       new test-pool stories (k = 4, 8, 10) with the sentences in random order   test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import kinship
from .runtime import PACKAGE_ROOT

NT3_DATA = PACKAGE_ROOT / "data" / "nt3"
POOLS = NT3_DATA / "template_pools.json"
NAMES = NT3_DATA / "names.json"
STATED = ("son", "daughter", "father", "mother", "husband", "wife", "brother", "sister", "grandson",
          "granddaughter", "grandfather", "grandmother", "nephew", "niece", "uncle", "aunt")
OPPOSITE = {"male": "female", "female": "male"}

# Registered lengths, fixed from the feasibility gate (data/nt3/GATE_NT3.json) before any NT3 run: the
# twenty CLUTRR relation words cannot express most long paths, so stories of 16 or more edges with a unique
# answer are not found within the budget; the longest length is 12.
T1_LENGTHS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12)
GATE_LENGTHS = (2, 4, 6, 8, 10, 12, 16, 24)
STRESS_LENGTHS = (4, 8, 10)
PER_LENGTH = {12: 0.5}          # k = 12 is slow to generate: half the stories
PANELS = {
    "dev_t1": dict(pool="train", lengths=(2, 3, 4, 5, 6), per_length=100, seed=31001),
    "dev_t4": dict(pool="train", lengths=(4, 6), per_length=100, seed=31002, kind="unanswerable"),
    "t1": dict(pool="test", lengths=T1_LENGTHS, per_length=240, seed=41001),
    "t2": dict(pool="train", lengths=T1_LENGTHS, per_length=100, seed=42001),
    "t3": dict(pool="test", lengths=STRESS_LENGTHS, per_length=200, seed=43001, kind="distractors"),
    "t4": dict(pool="test", lengths=STRESS_LENGTHS, per_length=200, seed=44001, kind="unanswerable"),
    "t5": dict(pool="test", lengths=STRESS_LENGTHS, per_length=200, seed=45001, kind="shuffled"),
}
TEST_PANELS = ("t1", "t2", "t3", "t4", "t5")


@dataclass(eq=False)
class Person:
    id: int
    gender: str
    parents: list = field(default_factory=list)
    spouse: "Person | None" = None
    children: list = field(default_factory=list)


def build_family(rng: random.Random, generations: int = 5, children=(1, 2, 2, 3, 3, 4)) -> list[Person]:
    people: list[Person] = []

    def new(gender: str) -> Person:
        person = Person(len(people), gender)
        people.append(person)
        return person

    def marry(a: Person, b: Person) -> None:
        a.spouse, b.spouse = b, a

    father, mother = new("male"), new("female")
    marry(father, mother)
    couples = [(father, mother)]
    for generation in range(generations - 1):
        following = []
        for husband, wife in couples:
            for _ in range(rng.choice(children)):
                child = new(rng.choice(("male", "female")))
                child.parents = [husband, wife]
                husband.children.append(child)
                wife.children.append(child)
                if generation < generations - 2 and rng.random() < 0.8:
                    partner = new(OPPOSITE[child.gender])
                    marry(child, partner)
                    following.append((child, partner) if child.gender == "male" else (partner, child))
        couples = following
    return people


def _word(kind: str, person: Person) -> str:
    return kinship.WORD_OF[(kind, person.gender)]


def relation(a: Person, b: Person) -> str | None:
    """The word w of "b is the w of a" in the tree, or None when no relation word fits."""
    if a is b:
        return None
    if b in a.children:
        return _word("child", b)
    if b in a.parents:
        return _word("inv-child", b)
    if a.spouse is b:
        return _word("SO", b)
    if a.parents and b.parents and set(a.parents) == set(b.parents):
        return _word("sibling", b)
    if any(b in child.children for child in a.children):
        return _word("grand", b)
    if any(b in parent.parents for parent in a.parents):
        return _word("inv-grand", b)
    if any(b is not parent and b.parents and set(b.parents) == set(parent.parents) and parent.parents
           for parent in a.parents):
        return _word("inv-un", b)
    if any(b in sibling.children for sibling in _siblings(a)):
        return _word("un", b)
    if a.spouse is not None and b in a.spouse.parents:
        return _word("inv-in-law", b)
    if any(child.spouse is b for child in a.children):
        return _word("in-law", b)
    return None


def _siblings(a: Person) -> list[Person]:
    if not a.parents:
        return []
    return [child for child in a.parents[0].children if child is not a and set(child.parents) == set(a.parents)]


def stated_graph(people: list[Person]) -> dict[int, list[tuple[int, str]]]:
    graph: dict[int, list[tuple[int, str]]] = {person.id: [] for person in people}
    for a in people:
        for b in people:
            word = relation(a, b)
            if word in STATED:
                graph[a.id].append((b.id, word))
    return graph


def _distances(graph, target: int) -> dict[int, int]:
    distance, frontier = {target: 0}, [target]
    while frontier:
        following = []
        for node in frontier:
            for other, _ in graph[node]:
                if other not in distance:
                    distance[other] = distance[node] + 1
                    following.append(other)
        frontier = following
    return distance


def find_path(graph, start: int, end: int, length: int, rng: random.Random, budget: int = 4000,
              allowed: set[int] | None = None):
    """A random simple path of exactly `length` edges from start to end (or None). With `allowed`, every
    person on the path is in it (persons whose relation to the start has a word)."""
    distance = _distances(graph, end)
    if distance.get(start, 10 ** 9) > length:
        return None
    path, used, expansions = [start], {start}, 0

    def walk(node: int, left: int) -> bool:
        nonlocal expansions
        expansions += 1
        if expansions > budget:
            return False
        if left == 0:
            return node == end
        options = [other for other, _ in graph[node]
                   if other not in used and distance.get(other, 10 ** 9) <= left - 1 and (other != end or left == 1)
                   and (allowed is None or other in allowed)]
        rng.shuffle(options)
        for other in options:
            path.append(other)
            used.add(other)
            if walk(other, left - 1):
                return True
            path.pop()
            used.discard(other)
        return False

    return list(path) if walk(start, length) else None


class Generator:
    def __init__(self, pool: dict, names: dict, type_rules, rng: random.Random) -> None:
        self.pool = {key: sorted(value) for key, value in pool.items()}
        self.names = names
        self.rules = type_rules
        self.rng = rng

    def _template(self, word: str, gender_a: str) -> str | None:
        options = self.pool.get(f"{word}|{gender_a}")
        return self.rng.choice(options) if options else None

    def chain(self, length: int, tries: int | None = None):
        """(people, path persons, words, answer) of one accepted chain, or None."""
        for attempt in range(tries or 400 + 150 * length):
            if attempt % 25 == 0:          # one family serves 25 query pairs
                people = build_family(self.rng, generations=self.rng.choice((4, 5)))
                graph = stated_graph(people)
            start, end = self.rng.sample(people, 2)
            answer = relation(start, end)
            if answer is None:
                continue
            path = find_path(graph, start.id, end.id, length, self.rng)
            if path is None:
                continue
            words = [relation(people[a], people[b]) for a, b in zip(path, path[1:])]
            edges = [(i, i + 1, word) for i, word in enumerate(words)]
            genders = [people[node].gender for node in path]
            full = edges + [(b, a, kinship.inverse_word(word, genders[a])) for a, b, word in edges]
            solved = kinship.solve(full, 0, length, self.rules, max_rounds=2 * length + 8)
            if solved["status"] == "answered" and solved["answer"] == answer:
                return people, path, words, answer
        return None

    def sentence(self, word: str, a_name: str, a_gender: str, b_name: str, b_gender: str) -> str | None:
        """'b is the word of a', written forwards or with the inverse template, whichever exists (random)."""
        inverse = kinship.inverse_word(word, a_gender)
        choices = [(word, a_name, a_gender, b_name), (inverse, b_name, b_gender, a_name)]
        self.rng.shuffle(choices)
        for stated, first, first_gender, second in choices:
            template = self._template(stated, first_gender)
            if template:
                return template.replace("{A}", f"[{first}]").replace("{B}", f"[{second}]")
        return None

    def _names(self, genders: list[str]) -> list[str]:
        chosen, used = [], set()
        for gender in genders:
            name = self.rng.choice(self.names[gender])
            while name in used:
                name = self.rng.choice(self.names[gender])
            used.add(name)
            chosen.append(name)
        return chosen

    def story(self, length: int, panel: str, index: int, kind: str = "plain") -> dict | None:
        found = self.chain(length)
        if found is None:
            return None
        people, path, words, answer = found
        genders = [people[node].gender for node in path]
        extra_people: list[tuple[str, int]] = []         # (gender, attached path index or -1)
        extra_edges: list[tuple[int, int, str]] = []
        if kind == "distractors":
            path_set = set(path)
            graph = stated_graph(people)
            want = max(2, length // 2)
            attached = [(i, other, word) for i, node in enumerate(path) for other, word in graph[node]
                        if other not in path_set]
            self.rng.shuffle(attached)
            seen_people: dict[int, int] = {}
            for i, other, word in attached:
                if len(extra_edges) >= (want + 1) // 2:
                    break
                if other in seen_people:
                    continue
                seen_people[other] = len(path) + len(extra_people)
                extra_people.append((people[other].gender, i))
                extra_edges.append((i, seen_people[other], word))
            family = build_family(self.rng, generations=3)
            graph2 = stated_graph(family)
            pairs = [(a, b, word) for a in graph2 for b, word in graph2[a] if a < b]
            self.rng.shuffle(pairs)
            mapped: dict[int, int] = {}
            for a, b, word in pairs:
                if len(extra_edges) >= want:
                    break
                for node in (a, b):
                    if node not in mapped:
                        mapped[node] = len(path) + len(extra_people)
                        extra_people.append((family[node].gender, -1))
                extra_edges.append((mapped[a], mapped[b], word))
        all_genders = genders + [gender for gender, _ in extra_people]
        names = self._names(all_genders)
        edges = [(i, i + 1, word) for i, word in enumerate(words)] + extra_edges
        sentences = []
        for a, b, word in edges:
            text = self.sentence(word, names[a], all_genders[a], names[b], all_genders[b])
            if text is None:
                return None
            sentences.append(text)
        answerable = True
        if kind == "unanswerable":
            cut = self.rng.randrange(1, length - 1) if length > 2 else 0
            del sentences[cut]
            del edges[cut]
            answerable = False
        chain_sentences = len(sentences)
        if kind in ("distractors", "shuffled"):
            self.rng.shuffle(sentences)
        elif kind == "plain":
            pass
        query = (0, length)
        return {"id": f"{panel}-{length}-{index:04d}", "story": " ".join(sentences),
                "query": repr((names[query[0]], names[query[1]])), "target_text": answer,
                "story_edges": repr([(a, b) for a, b, _ in edges]), "edge_types": repr([w for _, _, w in edges]),
                "query_edge": repr(query), "genders": ",".join(f"{n}:{g}" for n, g in zip(names, all_genders)),
                "proof_state": "", "k": str(length), "answerable": "1" if answerable else "0", "kind": kind,
                "sentences": str(chain_sentences)}


def load_resources():
    from . import data
    pools = json.loads(POOLS.read_text(encoding="utf-8"))
    names = json.loads(NAMES.read_text(encoding="utf-8"))
    rules = kinship.derive_type_rules(row["proof_state"] for row in data.read_rows("train"))
    return pools, names, rules


def generate(panel: str, *, per_length: int | None = None, lengths=None, seed: int | None = None) -> list[dict]:
    spec = PANELS[panel]
    pools, names, rules = load_resources()
    rng = random.Random(spec["seed"] if seed is None else seed)
    generator = Generator(pools[spec["pool"]], names, rules, rng)
    kind = spec.get("kind", "plain")
    rows = []
    for length in (lengths or spec["lengths"]):
        made, attempts = 0, 0
        target = per_length or int(spec["per_length"] * PER_LENGTH.get(length, 1.0))
        while made < target and attempts < 3 * target:
            attempts += 1
            row = generator.story(length, panel, made, kind)
            if row is not None:
                rows.append(row)
                made += 1
    return rows


def panel_path(name: str) -> Path:
    from . import protocol
    return NT3_DATA / ("_tiny_panels" if protocol.TINY else "panels") / f"{name}.csv"


def load_generated(name: str, *, purpose: str = "development") -> list:
    """Stories of a generated panel; generated from its seed if the file is absent, and kept on disk.
    ERGT_NT_TINY=1 makes a tiny panel (3 stories for each of its first three lengths)."""
    from . import data, protocol, templates
    path = panel_path(name)
    if not path.exists():
        if protocol.TINY:
            rows = generate(name, per_length=3, lengths=PANELS[name]["lengths"][:3])
        else:
            rows = generate(name)
        templates.write_csv(path, rows)
    return [data.parse_row(row) for row in templates.read_csv(path)]


def panel_info(name: str) -> dict:
    path = panel_path(name)
    rows = []
    import csv
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {"panel": name, "file": path.relative_to(PACKAGE_ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "stories": len(rows),
            "spec": {key: value for key, value in PANELS[name].items()},
            "by_length": dict(sorted(Counter(int(row["k"]) for row in rows).items())),
            "answers": dict(Counter(row["target_text"] for row in rows).most_common())}


def panel_sha256(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()


def gate(per_length: int = 40, seed: int = 49001) -> dict:
    """Feasibility gate: can the test pool give stories of every length? Structure only:
    the stories are counted and the mix of edge types is recorded; no model reads them."""
    report = {}
    for length in GATE_LENGTHS:
        started = time.time()
        rows = generate("t1", per_length=per_length, lengths=(length,), seed=seed + length)
        types = Counter(kinship.LEXICON[w][0] for row in rows for w in eval(row["edge_types"]))  # noqa: S307
        total = sum(types.values()) or 1
        report[str(length)] = {"made": len(rows), "asked": per_length, "seconds": round(time.time() - started, 1),
                               "sibling_share": round(types["sibling"] / total, 3),
                               "answers": dict(Counter(row["target_text"] for row in rows).most_common(8))}
        print(length, report[str(length)], flush=True)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("gate",))
    parser.add_argument("--per-length", type=int, default=40)
    args = parser.parse_args(argv)
    report = gate(args.per_length)
    (NT3_DATA / "GATE_NT3.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
