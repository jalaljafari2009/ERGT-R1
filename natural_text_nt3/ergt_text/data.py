"""CLUTRR stories as input of the ERGT substrate, with reading targets.

Input contract (the same for ERGT and for every baseline):
  - words are lower-cased; punctuation marks are tokens;
  - every bracketed name `[Name]` is one token with the shared symbol `<ent>`;
    which person it is comes only from the identity fibre (the 64-bit identity
    charge of the A3 study) of a symbol that replaces the name. CLUTRR uses a
    separate pool of names, each with a fixed gender, for every story length, so
    a model that sees the names can learn "name -> gender" and fails on other
    pools. As in A3, identity must only say "the same person": every person gets
    a symbol `person_<n>`, drawn at random each time a story is presented in
    training and fixed by the story id at evaluation;
  - the vocabulary is fitted on the training split only.

Reading targets: for every ordered pair of persons (a, b), the word of the
stated relation "b is the ... of a", or class 0 when the story states none.
Both directions of a stated edge are targets; the inverse uses the gender of a,
which CLUTRR provides. The answer of the query is never a training target of
ERGT: it is produced by the solver from the read graph.

NT3: `train` and `validation` are the CLUTRR files of gen_train234_test2to10 with every reversed edge set
to the text (`templates.py`, built by `build_data`). Evaluation panels are generated (`generator.py`).
"""
from __future__ import annotations

import ast
import csv
import hashlib
import os
import json
import re
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

from . import kinship
from .runtime import PACKAGE_ROOT, identity_fibre

TASK = "gen_train234_test2to10"
SOURCE_URL = "https://raw.githubusercontent.com/kliang5/CLUTRR_huggingface_dataset/main/"
DATA_DIR = PACKAGE_ROOT / "data" / TASK
SPLITS = ("train", "validation")
# Sentence templates held out for model selection
TEMPLATE_SEED = 20261213
HELD_OUT_TEMPLATE_FRACTION = 0.3
HELD_OUT_SHARE = 0.5
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
EXPECTED_SHA256 = {
    "train": "a526b464e4130c3e148b8cd1d3812821bbe20bd74fb3b4ceaa99c8056713376a",
    "validation": "def9b8c777242ada5e8beb358732acee685f69b2f6704fc9fabd5767008cd1a1",
}
TOKEN_PATTERN = re.compile(r"\[[^\]]+\]|\w+|[^\w\s]")
PAD, UNK, ENT, QUERY = 0, 1, 2, 3
SPECIALS = ("<pad>", "<unk>", "<ent>", "<query>")
GENDER_SYMBOLS = {"male": "<ent_male>", "female": "<ent_female>"}
MAX_TOKENS = 1536


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def split_path(split: str) -> Path:
    return PACKAGE_ROOT / "data" / "nt3" / f"{split}.csv"


def download(splits: Sequence[str] = ("train", "validation")) -> dict[str, str]:
    """Check the corrected CSV files; returns their SHA-256."""
    hashes = {}
    for split in splits:
        path = split_path(split)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run `python -m ergt_text.build_data`")
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        if split in EXPECTED_SHA256 and hashes[split] != EXPECTED_SHA256[split]:
            raise RuntimeError(f"{split}.csv differs from the expected file")
    return hashes


@dataclass(frozen=True)
class Story:
    story_id: str
    hops: int                                   # number of edges of the story (CLUTRR k)
    tokens: tuple[str, ...]                     # raw symbols; names keep their string
    names: tuple[str, ...]                      # persons, index = entity id
    genders: tuple[str, ...]
    mention_positions: tuple[int, ...]          # token positions of bracketed names
    mention_entities: tuple[int, ...]           # entity id of each mention
    edges: tuple[tuple[int, int, str], ...]     # stated edges (a, b, word): b is the word of a
    query: tuple[int, int]                      # (head, tail)
    target: str                                 # word: tail is the target of head
    templates: tuple[str, ...] = ()             # sentences, lower-cased, every name replaced by X
    answerable: bool = True                     # NT3 panel t4: a link is missing, the right output is abstention
    kind: str = "clutrr"

    def reading_targets(self) -> list[list[int]]:
        """Class of every ordered pair of persons; 0 = no stated relation."""
        size = len(self.names)
        table = [[kinship.NO_RELATION] * size for _ in range(size)]
        for source, target, word in self.edges:
            table[source][target] = kinship.WORD_INDEX[word]
        for source, target, word in self.edges:
            if table[target][source] == kinship.NO_RELATION:
                table[target][source] = kinship.WORD_INDEX[kinship.inverse_word(word, self.genders[source])]
        return table

    def gold_edges(self, with_inverse: bool = True) -> list[tuple[int, int, str]]:
        table = self.reading_targets()
        if not with_inverse:
            return list(self.edges)
        return [(a, b, kinship.WORDS[table[a][b] - 1])
                for a in range(len(self.names)) for b in range(len(self.names)) if table[a][b]]


def parse_row(row: dict) -> Story:
    names, genders = zip(*(item.split(":") for item in row["genders"].split(",")))
    index = {name: position for position, name in enumerate(names)}
    tokens, mention_positions, mention_entities = [], [], []
    for raw in TOKEN_PATTERN.findall(row["story"]):
        if raw.startswith("[") and raw.endswith("]"):
            name = raw[1:-1]
            if name in index:
                mention_positions.append(len(tokens))
                mention_entities.append(index[name])
                tokens.append("[" + name + "]")
                continue
            raw = name
        tokens.append(raw.lower())
    if len(tokens) > MAX_TOKENS - 3:
        raise ValueError(f"story {row['id']} has {len(tokens)} tokens")
    pairs = ast.literal_eval(row["story_edges"])
    words = [kinship.normalise(word) for word in ast.literal_eval(row["edge_types"])]
    head, tail = ast.literal_eval(row["query_edge"])
    if (names[head], names[tail]) != tuple(ast.literal_eval(row["query"])):
        raise ValueError(f"query mismatch in {row['id']}")
    return Story(story_id=row["id"], hops=int(row.get("k") or len(words)), tokens=tuple(tokens), names=tuple(names),
                 genders=tuple(genders), mention_positions=tuple(mention_positions),
                 mention_entities=tuple(mention_entities),
                 edges=tuple((int(a), int(b), word) for (a, b), word in zip(pairs, words)),
                 query=(int(head), int(tail)), target=kinship.normalise(row["target_text"]),
                 templates=story_templates(row["story"]), answerable=row.get("answerable", "1") == "1",
                 kind=row.get("kind", "clutrr"))


def story_templates(text: str) -> tuple[str, ...]:
    masked = re.sub(r"\[[^\]]+\]", "X", text.lower())
    return tuple(sentence.strip() for sentence in SENTENCE_SPLIT.split(masked) if sentence.strip())


def held_out_templates(train: Sequence[Story]) -> frozenset[str]:
    """30 % of the distinct sentence templates of the training split, drawn with a fixed seed."""
    import random
    distinct = sorted({template for story in train for template in story.templates})
    random.Random(TEMPLATE_SEED).shuffle(distinct)
    return frozenset(distinct[:int(len(distinct) * HELD_OUT_TEMPLATE_FRACTION)])


def held_out_share(story: Story, held_out: frozenset[str]) -> float:
    return sum(template in held_out for template in story.templates) / max(1, len(story.templates))


def read_rows(split: str, *, purpose: str = "development") -> list[dict]:
    if split not in SPLITS:
        raise ValueError(split)
    path = split_path(split)
    if not path.exists():
        download((split,))
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_split(split: str, *, purpose: str = "development") -> list[Story]:
    return [parse_row(row) for row in read_rows(split, purpose=purpose)]


def load_panel(split: str, exclude: set[str] | None = None) -> tuple[list[Story], dict]:
    """A CLUTRR file as an evaluation panel. Rows that cannot be parsed, whose answer word is not one of
    the relation words, or whose story text (names masked) is in `exclude` are dropped and counted."""
    stories, dropped = [], Counter()
    for row in read_rows(split, purpose="final_evaluation"):
        if exclude is not None and story_templates(row["story"]) in exclude:
            dropped["duplicate_of_task_story"] += 1
            continue
        try:
            story = parse_row(row)
            kinship.WORD_INDEX[story.target]
            for _, _, word in story.edges:
                kinship.WORD_INDEX[word]
            story.reading_targets()          # inverse words need a known gender
        except (KeyError, ValueError, SyntaxError) as error:
            dropped[type(error).__name__] += 1
            continue
        stories.append(story)
    path = split_path(split)
    return stories, {"panel": split, "file": path.relative_to(PACKAGE_ROOT).as_posix(),
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "kept": len(stories),
                     "dropped": dict(dropped), "hops": dict(sorted(Counter(story.hops for story in stories).items()))}


class Vocabulary:
    """Word symbols fitted on the training split only."""

    def __init__(self, words: Sequence[str]) -> None:
        self.symbols = tuple(SPECIALS) + tuple(words)
        self.index = {symbol: position for position, symbol in enumerate(self.symbols)}

    @classmethod
    def fit(cls, stories: Sequence[Story], min_count: int = 2, gendered: bool = True,
            extra_words: Sequence[str] = ()) -> "Vocabulary":
        """`gendered` keeps what a first name tells a reader, its gender, as two person symbols.
        `extra_words`: the words of a pretrained word-vector table, so that a word absent from the training
        stories still has its vector."""
        counts = Counter(token for story in stories for token in story.tokens if not token.startswith("["))
        words = sorted({word for word, count in counts.items() if count >= min_count}
                       | {word for word in extra_words if word not in SPECIALS})
        return cls(words + list(GENDER_SYMBOLS.values()) if gendered else words)

    def __len__(self) -> int:
        return len(self.symbols)

    def encode(self, token: str) -> int:
        if token.startswith("["):
            return self.index.get(GENDER_SYMBOLS.get(token.split("_")[1], ""), ENT)
        return self.index.get(token, UNK)

    def sha256(self) -> str:
        return hashlib.sha256("\n".join(self.symbols).encode("utf-8")).hexdigest()


@dataclass
class Batch:
    token_ids: torch.Tensor            # [B, T]
    valid: torch.Tensor                # [B, T] bool
    fibre: torch.Tensor                # [B, T, 64]
    mention_positions: torch.Tensor    # [B, M] (0 where padded)
    mention_entities: torch.Tensor     # [B, M] (-1 where padded)
    entity_valid: torch.Tensor         # [B, E] bool
    pair_labels: torch.Tensor          # [B, E, E] class ids
    query: torch.Tensor                # [B, 2] entity ids
    query_positions: torch.Tensor      # [B, 2] token positions of the appended query names (or 0)
    answer: torch.Tensor               # [B] class id of the target word
    stories: tuple[Story, ...]

    def to(self, device) -> "Batch":
        for name in ("token_ids", "valid", "fibre", "mention_positions", "mention_entities",
                     "entity_valid", "pair_labels", "query", "query_positions", "answer"):
            setattr(self, name, getattr(self, name).to(device))
        return self


PERSON_SYMBOLS = 100_000


def person_symbols(story: Story, generator=None) -> list[str]:
    """Distinct identity symbols for the persons of a story (random with `generator`, else fixed by the id)."""
    if generator is None:
        import random
        generator = random.Random(int.from_bytes(hashlib.blake2b(story.story_id.encode("utf-8"),
                                                                 digest_size=8).digest(), "big"))
    numbers = generator.sample(range(PERSON_SYMBOLS), len(story.names))
    return [f"[person_{gender}_{number}]" for gender, number in zip(story.genders, numbers)]


def collate(stories: Sequence[Story], vocabulary: Vocabulary, *, append_query: bool = False,
            offset: int = 0, generator=None) -> Batch:
    """`append_query` adds `<query> [head] [tail]` after the story (end-to-end baselines only).

    `offset` puts that many masked padding positions before every story, so that the story sits at
    other absolute positions (training-time augmentation; 0 at evaluation).
    """
    sequences = []
    for story in stories:
        symbols = person_symbols(story, generator)
        tokens = list(story.tokens)
        for position, entity in zip(story.mention_positions, story.mention_entities):
            tokens[position] = symbols[entity]
        if any(token.startswith("[") and not token.startswith("[person_") for token in tokens):
            raise ValueError(f"unreplaced name in {story.story_id}")
        if append_query:
            tokens += ["<query>", symbols[story.query[0]], symbols[story.query[1]]]
        sequences.append(tokens)
    batch, length = len(stories), offset + max(len(tokens) for tokens in sequences)
    mentions = max(1, max(len(story.mention_positions) for story in stories))
    entities = max(len(story.names) for story in stories)
    token_ids = torch.zeros(batch, length, dtype=torch.long)
    valid = torch.zeros(batch, length, dtype=torch.bool)
    fibre = torch.zeros(batch, length, len(identity_fibre("x")), dtype=torch.float32)
    mention_positions = torch.zeros(batch, mentions, dtype=torch.long)
    mention_entities = torch.full((batch, mentions), -1, dtype=torch.long)
    entity_valid = torch.zeros(batch, entities, dtype=torch.bool)
    pair_labels = torch.zeros(batch, entities, entities, dtype=torch.long)
    query = torch.zeros(batch, 2, dtype=torch.long)
    query_positions = torch.zeros(batch, 2, dtype=torch.long)
    answer = torch.zeros(batch, dtype=torch.long)
    for row, (story, tokens) in enumerate(zip(stories, sequences)):
        size = len(tokens)
        for position, token in enumerate(tokens):
            token_ids[row, offset + position] = QUERY if token == "<query>" else vocabulary.encode(token)
        valid[row, offset:offset + size] = True
        fibre[row, offset:offset + size] = torch.tensor([identity_fibre(token) for token in tokens], dtype=torch.float32)
        count = len(story.mention_positions)
        mention_positions[row, :count] = torch.tensor(story.mention_positions, dtype=torch.long) + offset
        mention_entities[row, :count] = torch.tensor(story.mention_entities, dtype=torch.long)
        people = len(story.names)
        entity_valid[row, :people] = True
        pair_labels[row, :people, :people] = torch.tensor(story.reading_targets(), dtype=torch.long)
        query[row] = torch.tensor(story.query, dtype=torch.long)
        if append_query:
            query_positions[row] = torch.tensor((offset + size - 2, offset + size - 1), dtype=torch.long)
        answer[row] = kinship.WORD_INDEX[story.target]
    return Batch(token_ids, valid, fibre, mention_positions, mention_entities, entity_valid,
                 pair_labels, query, query_positions, answer, tuple(stories))
