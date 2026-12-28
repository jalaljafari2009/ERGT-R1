"""ERGT on natural text, and the baselines it is compared with.

ERGT-text
    the geometric substrate of ERGT (`runtime.KernelSubstrate`),
    reads the story; a pair reader classifies, for every ordered pair of persons,
    the stated relation from the field states of their name tokens and from the
    induced edge weights between them; the typed min-plus solver of `kinship`
    composes the read graph into the answer. No attention anywhere; the answer
    label is not a training target.

Baselines (same input contract, same identity fibre, same sinusoidal positions)
    arm_b      Transformer encoder + the same pair reader + the same solver
    arm_a_s1   Transformer encoder, end to end, answer label only
    arm_a_s3   Transformer encoder, end to end, answer label + reading targets
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from . import kinship
from .data import Batch
from .runtime import ERGT42Config, IDENTITY_FIBRE_BITS, KERNELS, KernelSubstrate
from .wordvec import PretrainedEmbedding

ERGT_MODELS = {"ergt": "geometry", "ergt_identity": "identity", "ergt_qk": "qk", "ergt_random": "random",
               # NT3 T8: ERGT whose reader does not receive the induced edge weights (trained as such)
               "ergt_identity_noedge": "identity"}
BASELINES = ("arm_b", "arm_a_s1", "arm_a_s3")
MODELS = tuple(ERGT_MODELS) + BASELINES
NONE_CLASS_WEIGHT = 1.0
DISTANCE_BUCKETS = 8           # log2 buckets of the token distance between two name tokens, per direction
DISTANCE_DIM = 16


class PairReader(nn.Module):
    """Relation of every ordered pair of persons, read from the states of their name tokens."""

    def __init__(self, hidden: int, edge_features: int = 0) -> None:
        super().__init__()
        width = 4 * hidden + 2 * edge_features + DISTANCE_DIM     # edge weights in both directions
        self.distance = nn.Embedding(2 * DISTANCE_BUCKETS + 1, DISTANCE_DIM)
        self.edge_features = edge_features
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * hidden), nn.SiLU(),
                                 nn.Linear(2 * hidden, len(kinship.WORDS)))

    def forward(self, states: torch.Tensor, batch: Batch, edge: torch.Tensor | None = None) -> torch.Tensor:
        """states [B, T, H]; edge [B, F, T, T] or None. Returns logits [B, E, E, classes]."""
        size, mentions = batch.mention_positions.shape
        hidden = states.size(-1)
        position = batch.mention_positions
        mention = states.gather(1, position[..., None].expand(-1, -1, hidden))
        left = mention[:, :, None].expand(size, mentions, mentions, hidden)
        right = mention[:, None].expand(size, mentions, mentions, hidden)
        offset = position[:, None, :] - position[:, :, None]                 # [B, M, M], target minus source
        features = [left, right, left * right, (left - right).abs(), self.distance(_distance_bucket(offset))]
        if self.edge_features:
            rows = position[:, None, :, None].expand(-1, edge.size(1), -1, edge.size(-1))
            picked = edge.gather(2, rows)                                    # [B, F, M, T]
            columns = position[:, None, None, :].expand(-1, edge.size(1), mentions, -1)
            forward_edge = picked.gather(3, columns)                         # [B, F, M, M]
            features.append(forward_edge.permute(0, 2, 3, 1))
            features.append(forward_edge.transpose(2, 3).permute(0, 2, 3, 1))
        logits = self.net(torch.cat(features, dim=-1))                       # [B, M, M, R]
        entities = batch.entity_valid.size(1)
        member = batch.mention_entities[:, None, :] == torch.arange(
            entities, device=states.device)[None, :, None]                   # [B, E, M]
        pair = member[:, :, None, :, None] & member[:, None, :, None, :]     # [B, E, E, M, M]
        scores = logits[:, None, None].masked_fill(~pair[..., None], float("-inf")).amax(dim=(3, 4))
        scores = scores.clamp_min(-1.0e4)
        return torch.cat((torch.zeros_like(scores[..., :1]), scores), dim=-1)


def _distance_bucket(offset: torch.Tensor) -> torch.Tensor:
    bucket = torch.log2(offset.abs().clamp_min(1).float()).floor().long().clamp_max(DISTANCE_BUCKETS - 1)
    bucket = torch.where(offset < 0, bucket + DISTANCE_BUCKETS, bucket)
    return torch.where(offset == 0, torch.full_like(bucket, 2 * DISTANCE_BUCKETS), bucket)


class AnchorReader(nn.Module):
    """Event reader in the style of the A3 study: an anchor token states a relation and points to its two ends.

    Every token is a candidate anchor. From its own state it gives the relation word; with two
    pointers over the name tokens it chooses the source and the target person. A pointer score
    between an anchor and a name token is computed from their two states, the induced edge weights
    between them (when a geometry is given) and their relative distance; nothing depends on an
    absolute position by construction of the reader. Which tokens are anchors is not supervised:
    the score of "b is the r of a" is the best anchor's score, and only the pair labels are trained.
    `slots` events can be stated by one anchor (a stated edge and its inverse).
    """

    stencil = 0

    def __init__(self, hidden: int, edge_features: int = 0, slots: int = 2) -> None:
        super().__init__()
        self.slots = slots
        self.edge_features = edge_features
        if self.stencil:
            self.context = nn.Linear((2 * self.stencil + 1) * hidden, hidden)
        self.relation = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 2 * hidden), nn.SiLU(),
                                      nn.Linear(2 * hidden, slots * len(kinship.WORDS)))
        width = 3 * hidden + 2 * edge_features + DISTANCE_DIM
        self.distance = nn.Embedding(2 * DISTANCE_BUCKETS + 1, DISTANCE_DIM)
        self.pointer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * hidden), nn.SiLU(),
                                     nn.Linear(2 * hidden, slots * 2))

    def forward(self, states: torch.Tensor, batch: Batch, edge: torch.Tensor | None = None,
                return_anchors: bool = False):
        size, length, hidden = states.shape
        position = batch.mention_positions
        mentions = position.size(1)
        words = len(kinship.WORDS)
        mention = states.gather(1, position[..., None].expand(-1, -1, hidden))            # [B, M, H]
        if self.stencil:
            # The anchor also sees the states of its neighbours at fixed relative offsets, in order
            # (the word order around "mother" tells who is the mother of whom).
            padded = F.pad(states * batch.valid[..., None], (0, 0, self.stencil, self.stencil))
            window = torch.cat([padded[:, shift:shift + length] for shift in range(2 * self.stencil + 1)], dim=-1)
            states = states + self.context(window)
        anchor = states[:, :, None].expand(size, length, mentions, hidden)
        name = mention[:, None].expand(size, length, mentions, hidden)
        offset = position[:, None, :] - torch.arange(length, device=states.device)[None, :, None]
        features = [anchor, name, anchor * name, self.distance(_distance_bucket(offset))]
        if self.edge_features:
            columns = position[:, None, None, :].expand(-1, edge.size(1), length, -1)
            features.append(edge.gather(3, columns).permute(0, 2, 3, 1))                  # anchor -> name
            rows = position[:, None, :, None].expand(-1, edge.size(1), -1, length)
            features.append(edge.gather(2, rows).permute(0, 3, 2, 1))                     # name -> anchor
        pointer = self.pointer(torch.cat(features, dim=-1))                               # [B, T, M, slots * 2]
        pointer = pointer.view(size, length, mentions, self.slots, 2)
        real = (batch.mention_entities >= 0)[:, None, :, None, None]
        pointer = torch.log_softmax(pointer.masked_fill(~real, -1.0e4), dim=2)
        entities = batch.entity_valid.size(1)
        member = batch.mention_entities[:, :, None] == torch.arange(
            entities, device=states.device)[None, None, :]                                # [B, M, E]
        spread = pointer[:, :, :, None].masked_fill(~member[:, None, :, :, None, None], -1.0e4)
        person = torch.logsumexp(spread, dim=2).clamp_min(-1.0e4)                         # [B, T, E, slots, 2]
        relation = self.relation(states).view(size, length, self.slots, words)            # [B, T, slots, R]
        source = person[..., 0].permute(0, 1, 3, 2)                                       # [B, T, slots, E]
        target = person[..., 1].permute(0, 1, 3, 2)
        score = (relation[:, :, :, None, None, :] + source[:, :, :, :, None, None]
                 + target[:, :, :, None, :, None])                                        # [B, T, slots, E, E, R]
        score = score.masked_fill(~batch.valid[:, :, None, None, None, None], float("-inf"))
        flat = score.flatten(1, 2)                                                        # [B, T * slots, E, E, R]
        best, where = flat.max(dim=1)
        logits = torch.cat((torch.zeros_like(best[..., :1]), best.clamp_min(-1.0e4)), dim=-1)
        if return_anchors:
            return logits, where // self.slots                                            # anchor token of each (a, b, r)
        return logits


class StencilAnchorReader(AnchorReader):
    """Anchor reader whose anchor reads a window of three tokens on each side (as the A3 reader's stencil)."""
    stencil = 3


READERS = {"pair": PairReader, "anchor": AnchorReader, "anchor_stencil": StencilAnchorReader}


def reading_loss(pair_logits: torch.Tensor, batch: Batch) -> torch.Tensor:
    valid = batch.entity_valid[:, :, None] & batch.entity_valid[:, None, :]
    valid = valid & ~torch.eye(valid.size(1), dtype=torch.bool, device=valid.device)[None]
    weight = pair_logits.new_ones(kinship.N_CLASSES)
    weight[kinship.NO_RELATION] = NONE_CLASS_WEIGHT
    return F.cross_entropy(pair_logits[valid], batch.pair_labels[valid], weight=weight)


class ERGTText(nn.Module):
    def __init__(self, vocab_size: int, *, kernel: str = "geometry", hidden_dim: int = 48,
                 field_steps: int = 3, sparse_top_k: int = 16, max_tokens: int = 1024,
                 reader: str = "pair", embedding: nn.Module | None = None, edge_features: bool = True,
                 physics_weight: float = 0.5) -> None:
        super().__init__()
        if kernel not in KERNELS:
            raise ValueError(kernel)
        config = ERGT42Config(vocab_size=vocab_size, max_tokens=max_tokens, hidden_dim=hidden_dim,
                              field_steps=field_steps, sparse_top_k=sparse_top_k)
        self.substrate = KernelSubstrate(config, kernel)
        if embedding is not None:
            # the word lookup in front of the substrate; the substrate's computation is not changed
            self.substrate.token_embedding = embedding
        self.reader = READERS[reader](hidden_dim, edge_features=config.n_worlds if edge_features else 0)
        self.physics_weight = physics_weight
        self.uses_solver = True
        self.append_query = False

    def forward(self, batch: Batch, intervention: str = "full") -> dict[str, torch.Tensor]:
        state = self.substrate(batch.token_ids, batch.valid, identity_fibre=batch.fibre,
                               intervention=intervention, intervention_seed=0)
        if isinstance(self.reader, AnchorReader):
            pair_logits, anchors = self.reader(state["psi"], batch, state["world_edge_weight"], return_anchors=True)
            return {"pair_logits": pair_logits, "anchor_tokens": anchors, "state": state}
        pair_logits = self.reader(state["psi"], batch, state["world_edge_weight"])
        return {"pair_logits": pair_logits, "state": state}

    def loss(self, batch: Batch) -> tuple[torch.Tensor, dict[str, float]]:
        out = self(batch)
        state = out["state"]
        read = reading_loss(out["pair_logits"], batch)
        valid = batch.valid
        conservation = ((state["world_transport"].sum(-1) - 1.0).abs()
                        * valid[:, None, :].to(read.dtype)).sum() / valid.sum().clamp_min(1) \
            / state["world_transport"].size(1)
        world_entropy = F.relu(0.45 - state["world_usage_entropy"]).square()
        diversity = F.relu(0.12 - state["world_geometry_diversity"]).square()
        physics = (state["bulk_boundary_loss"] + conservation + world_entropy + diversity) / 4.0
        total = read + self.physics_weight * physics
        return total, {"total_loss": total.item(), "reading_loss": read.item(), "physics_loss": physics.item()}


def _sinusoidal(length: int, dim: int, device) -> torch.Tensor:
    position = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    rate = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    table = torch.zeros(length, dim, device=device)
    table[:, 0::2] = torch.sin(position * rate)
    table[:, 1::2] = torch.cos(position * rate)
    return table


class TransformerText(nn.Module):
    """Attention baseline. mode: arm_b (reader + solver), arm_a_s1, arm_a_s3 (end to end)."""

    def __init__(self, vocab_size: int, mode: str, *, hidden_dim: int = 96, layers: int = 4,
                 heads: int = 4, dropout: float = 0.1, reader: str = "pair",
                 embedding: nn.Module | None = None) -> None:
        super().__init__()
        if mode not in BASELINES:
            raise ValueError(mode)
        self.mode = mode
        self.embedding = embedding if embedding is not None else nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.identity = nn.Sequential(nn.LayerNorm(IDENTITY_FIBRE_BITS),
                                      nn.Linear(IDENTITY_FIBRE_BITS, hidden_dim, bias=False))
        layer = nn.TransformerEncoderLayer(hidden_dim, heads, 4 * hidden_dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.uses_solver = mode == "arm_b"
        self.append_query = mode != "arm_b"
        self.reader = READERS[reader](hidden_dim) if mode != "arm_a_s1" else None
        self.answer = None if mode == "arm_b" else nn.Sequential(
            nn.Linear(2 * hidden_dim, 2 * hidden_dim), nn.GELU(), nn.Linear(2 * hidden_dim, len(kinship.WORDS)))

    def encode(self, batch: Batch) -> torch.Tensor:
        hidden = self.embedding(batch.token_ids) + self.identity(batch.fibre)
        hidden = hidden + _sinusoidal(hidden.size(1), hidden.size(2), hidden.device)[None]
        return self.norm(self.encoder(hidden, src_key_padding_mask=~batch.valid))

    def forward(self, batch: Batch, intervention: str = "full") -> dict[str, torch.Tensor]:
        states = self.encode(batch)
        out: dict[str, torch.Tensor] = {}
        if isinstance(self.reader, AnchorReader):
            out["pair_logits"], out["anchor_tokens"] = self.reader(states, batch, return_anchors=True)
        elif self.reader is not None:
            out["pair_logits"] = self.reader(states, batch)
        if self.answer is not None:
            picked = states.gather(1, batch.query_positions[..., None].expand(-1, -1, states.size(-1)))
            out["answer_logits"] = self.answer(picked.flatten(1))
        return out

    def loss(self, batch: Batch) -> tuple[torch.Tensor, dict[str, float]]:
        out = self(batch)
        total = next(self.parameters()).new_zeros(())
        parts: dict[str, float] = {}
        if "pair_logits" in out:
            read = reading_loss(out["pair_logits"], batch)
            total = total + read
            parts["reading_loss"] = read.item()
        if "answer_logits" in out:
            answer = F.cross_entropy(out["answer_logits"], batch.answer - 1)
            total = total + answer
            parts["answer_loss"] = answer.item()
        parts["total_loss"] = total.item()
        return total, parts


def build_model(name: str, vocab_size: int, *, symbols=None, word_vectors: str | None = None,
                **options) -> nn.Module:
    """`word_vectors` names a pretrained table (`wordvec.TABLES`); `symbols` is the vocabulary it is aligned to."""
    embedding = None
    if word_vectors:
        from .wordvec import aligned
        if symbols is None or len(symbols) != vocab_size:
            raise ValueError("word vectors need the vocabulary symbols")
        hidden = options.get("hidden_dim") or (48 if name in ERGT_MODELS else 96)
        embedding = PretrainedEmbedding(aligned(word_vectors, symbols), hidden)
    if name in ERGT_MODELS:
        if name.endswith("_noedge"):
            options = {**options, "edge_features": False}
        return ERGTText(vocab_size, kernel=ERGT_MODELS[name], embedding=embedding, **options)
    if name in BASELINES:
        return TransformerText(vocab_size, name, embedding=embedding, **options)
    raise ValueError(f"unknown model {name}; choose from {MODELS}")
