"""Arm A A/B/abstain classifiers: bidirectional ALiBi and diagonal LRU.

Forward accepts token IDs and a mask, never gold graph fields. S3 auxiliary
heads consume encoder representations; S1 has no auxiliary supervision.
Both use argmax over the same three learned classes.
The LRU uses complex diagonal stable recurrence with an associative PyTorch
scan, not attention and not a custom CUDA extension.
"""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class BaselineConfig:
    model: str
    vocab_size: int
    pad_id: int = 0
    width: int = 64
    layers: int = 2
    heads: int = 4
    dropout: float = .1
    supervision: str = "S1"
    facts_id: int = -1
    query_id: int = -1


def alibi_slopes(heads):
    def power_of_two(n):
        start = 2 ** (-2 ** -(math.log2(n)-3))
        return [start ** (i+1) for i in range(n)]
    n = 2 ** int(math.log2(heads))
    return power_of_two(n) + power_of_two(2*n)[::2][:heads-n]


class ALiBiBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads, self.width = cfg.heads, cfg.width
        self.norm = nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, 3*cfg.width)
        self.proj = nn.Linear(cfg.width, cfg.width)
        self.register_buffer("slopes", torch.tensor(alibi_slopes(cfg.heads)), persistent=True)
        self.drop = nn.Dropout(cfg.dropout)
        self.ff_norm = nn.LayerNorm(cfg.width)
        self.ff = nn.Sequential(nn.Linear(cfg.width,4*cfg.width), nn.GELU(),
                                nn.Dropout(cfg.dropout), nn.Linear(4*cfg.width,cfg.width))

    def forward(self, x, mask):
        b,t,d = x.shape
        q,k,v = self.qkv(self.norm(x)).reshape(b,t,3,self.heads,d//self.heads).unbind(2)
        q,k,v = (z.transpose(1,2) for z in (q,k,v))
        positions = torch.arange(t, device=x.device)
        distance = (positions[:,None]-positions[None,:]).abs()
        scores = q @ k.transpose(-1,-2) / math.sqrt(d//self.heads)
        scores = scores - self.slopes[None,:,None,None] * distance
        scores = scores.masked_fill(~mask[:,None,None,:], float("-inf"))
        weights = self.drop(scores.softmax(-1))
        x = x + self.drop(self.proj((weights@v).transpose(1,2).reshape(b,t,d)))
        x = x + self.drop(self.ff(self.ff_norm(x)))
        return x * mask.unsqueeze(-1)


def diagonal_scan(inputs, pole):
    """h[t]=pole*h[t-1]+inputs[t], h[-1]=0; parallel prefix scan."""
    states = inputs
    offset = 1
    power = pole
    while offset < inputs.shape[1]:
        states = torch.cat((states[:,:offset], states[:,offset:] + power*states[:,:-offset]), dim=1)
        power = power*power
        offset *= 2
    return states


class LRUBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        radius = torch.empty(d).uniform_(.9,.999)
        self.log_nu = nn.Parameter(torch.log(-radius.log()))
        self.phase = nn.Parameter(torch.empty(d).uniform_(0,math.pi))
        self.norm = nn.LayerNorm(d)
        self.input = nn.Linear(d,2*d,bias=False)
        self.output = nn.Linear(4*d,d)
        self.skip = nn.Parameter(torch.ones(d))
        self.gate = nn.Linear(d,d)
        self.drop = nn.Dropout(cfg.dropout)
        self.ff_norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))

    def forward(self, x, mask):
        u = self.norm(x)
        real,imag = self.input(u).chunk(2,-1)
        radius = torch.exp(-torch.exp(self.log_nu))
        pole = torch.polar(radius,self.phase)
        drive = torch.complex(real,imag) * (1-radius.square()).clamp_min(1e-8).sqrt()
        drive = drive * mask.unsqueeze(-1)
        forward = diagonal_scan(drive,pole)
        backward = diagonal_scan(drive.flip(1),pole).flip(1)
        mixed = self.output(torch.cat((forward.real,forward.imag,backward.real,backward.imag),-1))
        mixed = (mixed + self.skip*u) * torch.sigmoid(self.gate(u))
        x = x + self.drop(mixed)
        x = x + self.drop(self.ff(self.ff_norm(x)))
        return x * mask.unsqueeze(-1)


class SequenceBaseline(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.model not in ("alibi","lru") or min(cfg.width,cfg.layers,cfg.heads)<1:
            raise ValueError("Invalid baseline configuration")
        if cfg.width % cfg.heads or not 0 <= cfg.dropout < 1:
            raise ValueError("Width must divide into heads; dropout must be in [0,1)")
        self.config = cfg
        if cfg.supervision not in ("S1","S3"):
            raise ValueError("Arm A supports S1 and S3")
        self.embedding = nn.Embedding(cfg.vocab_size,cfg.width,padding_idx=cfg.pad_id)
        self.layout_embedding = nn.Embedding(10,cfg.width,padding_idx=0)
        block = ALiBiBlock if cfg.model == "alibi" else LRUBlock
        self.blocks = nn.ModuleList(block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.classifier = nn.Linear(2*cfg.width,3)
        if cfg.supervision == "S3":
            self.fields = AuxiliaryFields(cfg.width)

    def forward(self, token_ids, mask, *, return_fields=False):
        mask = mask.bool()
        lengths = mask.sum(-1)
        if (lengths==0).any() or token_ids.shape != mask.shape:
            raise ValueError("Need nonempty right-padded rows")
        expected = torch.arange(mask.shape[1],device=mask.device)[None,:] < lengths[:,None]
        if not torch.equal(mask,expected):
            raise ValueError("Mask must be right padded")
        layout = fact_layout(token_ids,mask,self.config.facts_id,self.config.query_id)
        x = (self.embedding(token_ids)+self.layout_embedding(layout)) * mask.unsqueeze(-1)
        for block in self.blocks:
            x = block(x,mask)
        x = self.norm(x)*mask.unsqueeze(-1)
        mean = x.sum(1)/lengths[:,None]
        last = x[torch.arange(len(x),device=x.device),lengths-1]
        logits = self.classifier(torch.cat((mean,last),-1))
        if return_fields:
            if self.config.supervision != "S3":
                raise ValueError("S1 has no auxiliary heads")
            return logits, self.fields(x,mask,mean)
        return logits


def fact_layout(ids, mask, facts_id, query_id):
    """Known 9-token grammar, derived exclusively from observed input tokens."""
    if facts_id < 0 or query_id < 0:
        return torch.zeros_like(ids)
    facts = (ids==facts_id)&mask
    query = (ids==query_id)&mask
    if not ((facts.sum(-1)==1)&(query.sum(-1)==1)).all():
        raise ValueError("Expected one facts marker and one query marker")
    start = facts.long().argmax(-1)+1
    end = query.long().argmax(-1)
    if not ((end>=start)&((end-start)%9==0)).all():
        raise ValueError("Invalid nine-token event layout")
    pos = torch.arange(ids.shape[1],device=ids.device)[None,:]
    return torch.where((pos>=start[:,None])&(pos<end[:,None])&mask,
                       (pos-start[:,None])%9+1,0)


class AuxiliaryFields(nn.Module):
    """Predict the converter's gold labels without reading them in forward."""
    def __init__(self, width):
        super().__init__()
        self.entity = nn.Linear(width,1)
        self.query_role = nn.Linear(width,6)
        self.relation = nn.Linear(width,4)
        self.boundary_token = nn.Linear(width,3)
        self.boundary_final = nn.Linear(width,6)
        self.physical = nn.Linear(width,5)
        self.keys = nn.Linear(width,16,bias=False)
        self.source = nn.Linear(width,16)
        self.target = nn.Linear(width,16)
        self.query_pointer = nn.Linear(width,16)
        self.query_roles_pointer = nn.Linear(width,48)
        self.pair_relation = nn.Linear(width,64)

    def forward(self, x, mask, pooled):
        keys=self.keys(x)
        def pointers(queries):
            return (queries@keys.transpose(-1,-2)/4).masked_fill(~mask[:,None,:],-1e4)
        physical=self.physical(x)
        return {"entity":self.entity(x).squeeze(-1),"query_role":self.query_role(x),
                "event_relation":self.relation(x),"event_source":pointers(self.source(x)),
                "event_target":pointers(self.target(x)),"query_pointer":pointers(self.query_pointer(x)),
                "role_pointer":pointers(self.query_roles_pointer(pooled).reshape(-1,3,16)),
                "pair_relation":torch.einsum("bsrd,btd->bstr",self.pair_relation(x).reshape(*x.shape[:2],4,16),keys)/4,
                "boundary_token":self.boundary_token(x),"boundary_final":self.boundary_final(pooled).reshape(-1,2,3),
                "action":.1+F.softplus(physical[...,0]),"cone":physical[...,1],
                "transmission":physical[...,2],"deficit":F.softplus(physical[...,3]),
                "terminal":physical[...,4]}


def parameter_counts(model):
    return {"parameters":sum(p.numel() for p in model.parameters()),
            "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)}
