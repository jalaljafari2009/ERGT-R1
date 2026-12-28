"""Pretrained word vectors, the same for every model.

`glove100_50k`: the 50 000 most frequent words of GloVe 6B, 100 dimensions
(glove.6B.100d.txt, first 50 000 lines), stored in data/word_vectors/. The table
is frozen; a model maps it to its own width with a learned linear map and adds
a learned per-word correction that starts at zero. A word that no training
story contains keeps its pretrained vector, so a sentence written with new
words is not read as a row of unknown symbols.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Sequence

import torch
from torch import nn

from .runtime import PACKAGE_ROOT

TABLES = {"glove100_50k": PACKAGE_ROOT / "data" / "word_vectors" / "glove.6B.100d.top50k.pt"}
EXPECTED_SHA256 = {"glove100_50k": "3faa1a464028755ec4b0b4da83501be3147ccc4218b1c0c6d22f7a915096625b"}


@lru_cache(maxsize=None)
def load(name: str) -> tuple[tuple[str, ...], torch.Tensor]:
    path = TABLES[name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED_SHA256[name]:
        raise RuntimeError(f"{path.name} differs from the registered word-vector table")
    table = torch.load(path, map_location="cpu", weights_only=True)
    vectors = table["vectors"].float()
    # scale so that a coordinate has unit variance on average, like a freshly initialised embedding
    vectors = vectors * (vectors.size(1) ** 0.5 / vectors.norm(dim=1).mean())
    return tuple(table["words"]), vectors


def words(name: str) -> tuple[str, ...]:
    return load(name)[0]


def aligned(name: str, symbols: Sequence[str]) -> torch.Tensor:
    """[len(symbols), d]: the pretrained vector of every vocabulary symbol, zero when it has none."""
    table_words, vectors = load(name)
    index = {word: row for row, word in enumerate(table_words)}
    out = torch.zeros(len(symbols), vectors.size(1))
    for position, symbol in enumerate(symbols):
        if symbol in index:
            out[position] = vectors[index[symbol]]
    return out


class PretrainedEmbedding(nn.Module):
    """token id -> W · frozen vector + learned correction (zero at the start)."""

    def __init__(self, vectors: torch.Tensor, hidden: int) -> None:
        super().__init__()
        self.register_buffer("vectors", vectors, persistent=False)
        self.project = nn.Linear(vectors.size(1), hidden, bias=False)
        self.correction = nn.Embedding(vectors.size(0), hidden)
        nn.init.zeros_(self.correction.weight)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.project(self.vectors[token_ids]) + self.correction(token_ids)
