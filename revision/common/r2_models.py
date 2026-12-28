"""Comparators asked for by Reviewer 2: a selective state-space model and a graph network given the graph.

Mamba (`MambaSequenceBaseline`)
    Bidirectional Mamba blocks (selective state-space mixer: input-dependent step size, B and C;
    diagonal state of size 16; depth-wise causal convolution of width 4; gated output), written in
    plain PyTorch with a parallel prefix scan, so it needs no CUDA extension. It plugs into the
    existing sequence-baseline pipeline (`review_controls/colab_a3_baseline.py`) unchanged: same
    tokenizer, embeddings, nine-token layout encoding, pooling, three-way answer head and, under S3,
    the same auxiliary field heads. Only the block differs from the ALiBi and LRU baselines.

Graph Bellman-Ford network (`GraphBellmanFord`)
    A neural Bellman-Ford network in the style of NBFNet (Zhu et al., NeurIPS 2021) that is GIVEN THE
    TRUE GRAPH: the stated facts are parsed from the raw text by the control-side parser
    (`review_controls.prototype_benchmark.parse_raw`), so no reading is learned. The source node is
    initialised with a learned query vector (boundary condition, re-injected after every iteration);
    messages rotate the sender state by a learned per-relation phase (RotatE-style, able to represent
    the cyclic register group) and add an encoding of the edge's action, transmission, deficit and
    terminal factor; sum and max aggregation; one layer with shared weights applied for 40 iterations,
    the answer horizon of ERGT's closure. The answer head reads both candidates with their required
    register and returns A, B or abstain. This is a reference for what a graph model does when the
    reading problem is removed, not a model that reads tokens.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .paths import setup_imports

setup_imports()

from review_controls.a3_sequence_baselines import AuxiliaryFields, SequenceBaseline  # noqa: E402
from review_controls.prototype_benchmark import A3_STATES, parse_raw  # noqa: E402

GRAPH_ITERATIONS = 40
ACTION_SCALE = 11.0


# ---------------------------------------------------------------------------------------- Mamba
def selective_scan(decay: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
    """h[t] = decay[t] * h[t-1] + drive[t], h[-1] = 0, over dim 1; Hillis-Steele prefix scan."""
    a, b = decay, drive
    length, offset = a.shape[1], 1
    while offset < length:
        b = torch.cat((b[:, :offset], b[:, offset:] + a[:, offset:] * b[:, :-offset]), dim=1)
        a = torch.cat((a[:, :offset], a[:, offset:] * a[:, :-offset]), dim=1)
        offset *= 2
    return b


def sequential_scan(decay: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
    """Reference loop for the self-test."""
    state = torch.zeros_like(drive[:, 0])
    out = []
    for t in range(drive.shape[1]):
        state = decay[:, t] * state + drive[:, t]
        out.append(state)
    return torch.stack(out, dim=1)


class MambaMixer(nn.Module):
    def __init__(self, width: int, expand: int = 2, state: int = 16, conv: int = 4) -> None:
        super().__init__()
        inner = expand * width
        self.inner, self.state, self.rank = inner, state, max(1, math.ceil(width / 16))
        self.in_proj = nn.Linear(width, 2 * inner, bias=False)
        self.conv = nn.Conv1d(inner, inner, conv, groups=inner, padding=conv - 1)
        self.x_proj = nn.Linear(inner, self.rank + 2 * state, bias=False)
        self.dt_proj = nn.Linear(self.rank, inner)
        dt = torch.exp(torch.empty(inner).uniform_(math.log(1e-3), math.log(1e-1)))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))     # softplus^-1(dt)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, state + 1, dtype=torch.float32)).repeat(inner, 1))
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, width, bias=False)

    def forward(self, u: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        length = u.shape[1]
        valid = mask.unsqueeze(-1).to(u.dtype)
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = self.conv((x * valid).transpose(1, 2))[..., :length].transpose(1, 2)
        x = F.silu(x) * valid
        dt, b, c = self.x_proj(x).split((self.rank, self.state, self.state), dim=-1)
        dt = F.softplus(self.dt_proj(dt))                                   # (B, L, E)
        a = -torch.exp(self.A_log)                                          # (E, N)
        decay = torch.exp(dt.unsqueeze(-1) * a)                             # (B, L, E, N)
        drive = (dt * x).unsqueeze(-1) * b.unsqueeze(2) * valid.unsqueeze(-1)
        h = selective_scan(decay, drive)
        y = (h * c.unsqueeze(2)).sum(-1) + self.D * x
        return self.out_proj(y * F.silu(z))


class MambaBlock(nn.Module):
    """Bidirectional: one mixer reads left to right, a second reads the reversed sequence."""

    def __init__(self, cfg) -> None:
        super().__init__()
        d = cfg.width
        self.norm = nn.LayerNorm(d)
        self.forward_mixer, self.backward_mixer = MambaMixer(d), MambaMixer(d)
        self.drop = nn.Dropout(cfg.dropout)
        self.ff_norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        u = self.norm(x)
        left = self.forward_mixer(u, mask)
        right = self.backward_mixer(u.flip(1), mask.flip(1)).flip(1)
        x = x + self.drop(left + right)
        x = x + self.drop(self.ff(self.ff_norm(x)))
        return x * mask.unsqueeze(-1)


class MambaSequenceBaseline(SequenceBaseline):
    """`SequenceBaseline` with Mamba blocks; forward, pooling, heads and layout encoding are inherited."""

    def __init__(self, cfg) -> None:
        nn.Module.__init__(self)
        if cfg.model != "mamba":
            raise ValueError("MambaSequenceBaseline builds model 'mamba' only")
        if min(cfg.width, cfg.layers) < 1 or not 0 <= cfg.dropout < 1 or cfg.supervision not in ("S1", "S3"):
            raise ValueError("invalid Mamba baseline configuration")
        self.config = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.width, padding_idx=cfg.pad_id)
        self.layout_embedding = nn.Embedding(10, cfg.width, padding_idx=0)
        self.blocks = nn.ModuleList(MambaBlock(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.classifier = nn.Linear(2 * cfg.width, 3)
        if cfg.supervision == "S3":
            self.fields = AuxiliaryFields(cfg.width)


def sequence_model(cfg):
    """Any sequence baseline by name: alibi and lru from the original module, mamba from here."""
    return MambaSequenceBaseline(cfg) if cfg.model == "mamba" else SequenceBaseline(cfg)


# ---------------------------------------------------------------------------------------- graph
def graph_of(row: dict) -> dict:
    """True graph of one A3 row, read from its raw text by the control-side parser."""
    edges, source, candidates, boundaries = parse_raw(row["raw_text"])
    names = list(dict.fromkeys([source, *candidates, *(e.source for e in edges), *(e.target for e in edges)]))
    index = {name: i for i, name in enumerate(names)}
    return {"n_nodes": len(names), "source": index[source],
            "candidates": [index[candidates[0]], index[candidates[1]]],
            "boundaries": [A3_STATES[boundaries[0]], A3_STATES[boundaries[1]]],
            "edge_index": [[index[e.source] for e in edges], [index[e.target] for e in edges]],
            "edge_relation": [A3_STATES[e.relation] for e in edges],
            "edge_values": [[e.action / ACTION_SCALE, e.transmission, e.deficit / 2.0, e.terminal] for e in edges]}


def collate_graphs(graphs: list[dict], device) -> dict:
    offsets, total = [], 0
    for g in graphs:
        offsets.append(total)
        total += g["n_nodes"]
    src = torch.tensor([s + o for g, o in zip(graphs, offsets) for s in g["edge_index"][0]], dtype=torch.long)
    dst = torch.tensor([t + o for g, o in zip(graphs, offsets) for t in g["edge_index"][1]], dtype=torch.long)
    return {"n_nodes": total,
            "source": torch.tensor([g["source"] + o for g, o in zip(graphs, offsets)], device=device),
            "candidates": torch.tensor([[c + o for c in g["candidates"]] for g, o in zip(graphs, offsets)], device=device),
            "boundaries": torch.tensor([g["boundaries"] for g in graphs], device=device),
            "src": src.to(device), "dst": dst.to(device),
            "relation": torch.tensor([r for g in graphs for r in g["edge_relation"]], dtype=torch.long, device=device),
            "values": torch.tensor([v for g in graphs for v in g["edge_values"]], dtype=torch.float32,
                                   device=device).reshape(-1, 4)}


class GraphBellmanFord(nn.Module):
    def __init__(self, width: int = 64, mlp_layers: int = 2, iterations: int = GRAPH_ITERATIONS,
                 dropout: float = 0.1) -> None:
        super().__init__()
        if width % 2:
            raise ValueError("width must be even (complex rotation)")
        self.width, self.iterations = width, iterations
        self.query = nn.Parameter(torch.randn(width) / math.sqrt(width))
        self.phase = nn.Parameter(torch.empty(3, width // 2).uniform_(-math.pi, math.pi))
        self.edge_values = nn.Sequential(nn.Linear(4, width), nn.GELU(), nn.Linear(width, width))
        layers, size = [], 2 * width
        for _ in range(max(1, mlp_layers - 1)):
            layers += [nn.Linear(size, width), nn.GELU()]
            size = width
        self.message = nn.Sequential(*layers, nn.Linear(size, width))
        self.update = nn.Linear(3 * width, width)
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)
        self.boundary = nn.Embedding(3, width)
        self.head = nn.Sequential(nn.Linear(4 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, 3))

    def _rotate(self, h: torch.Tensor, relation: torch.Tensor) -> torch.Tensor:
        real, imag = h.chunk(2, dim=-1)
        angle = self.phase[relation]
        cos, sin = torch.cos(angle), torch.sin(angle)
        return torch.cat((real * cos - imag * sin, real * sin + imag * cos), dim=-1)

    def forward(self, batch: dict) -> torch.Tensor:
        n, width = batch["n_nodes"], self.width
        start = torch.zeros(n, width, device=self.query.device)
        start = start.index_add(0, batch["source"], self.query.expand(len(batch["source"]), -1))
        h = start
        edge_code = self.edge_values(batch["values"])
        for _ in range(self.iterations):
            sent = self.message(torch.cat((self._rotate(h[batch["src"]], batch["relation"]), edge_code), dim=-1))
            total = torch.zeros(n, width, device=h.device).index_add(0, batch["dst"], sent)
            peak = torch.full((n, width), -1e4, device=h.device).index_reduce(
                0, batch["dst"], sent, "amax", include_self=True)
            peak = torch.where(peak <= -1e4, torch.zeros_like(peak), peak)
            h = self.norm(h + self.drop(self.update(torch.cat((total, peak, h), dim=-1)))) + start
        a = torch.cat((h[batch["candidates"][:, 0]], self.boundary(batch["boundaries"][:, 0])), dim=-1)
        b = torch.cat((h[batch["candidates"][:, 1]], self.boundary(batch["boundaries"][:, 1])), dim=-1)
        return self.head(torch.cat((a, b), dim=-1))


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
