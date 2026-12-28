"""Transport-kernel variants of ERGT.

The ERGT runtime is not edited. `PhysicsNativeSubstrate.forward` computes
the mixing weights in exactly one statement,

    transport = torch.softmax(transport_logits, dim=-1)

and the subclass below re-uses the runtime source of that method with only this
statement routed through `_mixing_kernel`. If the runtime source ever stops
containing that statement exactly once, the import fails. With kernel
"geometry" the subclass is numerically identical to the base class; this is
asserted by `python -m revision.common.kernels`.

Kernels (only the weights that mix token states change; everything else,
including the event heads and the boundary solver, is untouched):

  geometry      weights from the induced metric (ERGT + neighbour transport)
  identity      no mixing: every token keeps its own state (ERGT)
  qk            learned query-key dot-product attention over all valid tokens
  random        fixed random position-pair weights, not learned, content-blind
  mix25, mix50  graded transport between neighbours:
                (1 - alpha) * I + alpha * geometric with alpha = 0.25 or 0.5.
                alpha = 0 is `identity` and alpha = 1 is `geometry`. No new
                parameters; the graph is built exactly as in `geometry`.
"""
from __future__ import annotations

import inspect
import math
import textwrap

import torch
from torch import nn

from .paths import setup_imports

setup_imports()

from ergt_reviewer import physics_core  # noqa: E402
from ergt_reviewer.native_solver import NativeGeometricBoundaryModel  # noqa: E402

KERNELS = ("geometry", "identity", "qk", "random", "mix25", "mix50")
VARIANTS = ("ergt", "kernel_identity", "kernel_qk", "kernel_random", "kernel_mix25", "kernel_mix50",
            # world designs; built in `world_designs.py`, all with restricted transport
            "world_mix1", "world_learned1", "world_mix2", "world_local1")
WORLD_VARIANTS = VARIANTS[6:]
MIX_ALPHA = {"mix25": 0.25, "mix50": 0.5}
_KERNEL_STATEMENT = "transport = torch.softmax(transport_logits, dim=-1)"
_PATCHED_STATEMENT = ("transport = self._mixing_kernel(torch.softmax(transport_logits, dim=-1), "
                      "psi, valid_token_mask, identity_transport)")


def _patched_forward():
    source = textwrap.dedent(inspect.getsource(physics_core.PhysicsNativeSubstrate.forward))
    if source.count(_KERNEL_STATEMENT) != 1:
        raise RuntimeError("runtime substrate forward no longer has the expected single kernel statement")
    namespace: dict = {}
    exec(compile(source.replace(_KERNEL_STATEMENT, _PATCHED_STATEMENT),  # noqa: S102
                 "<kernel_swap_forward>", "exec"), vars(physics_core), namespace)
    return namespace["forward"]


class KernelSwapSubstrate(physics_core.PhysicsNativeSubstrate):
    """Runtime substrate with a selectable token-mixing kernel."""

    RANDOM_SEED = 20261123
    RANDOM_SCALE = 2.0

    def __init__(self, config, kernel: str = "geometry") -> None:
        super().__init__(config)
        if kernel not in KERNELS:
            raise ValueError(f"unknown kernel {kernel}")
        self.kernel = kernel
        if kernel == "qk":
            self.qk_dim = int(config.psi_rank)
            self.qk_query = nn.Linear(config.hidden_dim, config.n_worlds * self.qk_dim, bias=False)
            self.qk_key = nn.Linear(config.hidden_dim, config.n_worlds * self.qk_dim, bias=False)
        self._random_logits: torch.Tensor | None = None

    forward = _patched_forward()

    def _mixing_kernel(self, geometric, psi, valid_token_mask, identity_transport):
        if self.kernel == "geometry":
            return geometric
        batch, worlds, length, _ = geometric.shape
        if self.kernel == "identity":
            return identity_transport.to(psi.dtype).expand(batch, worlds, length, length)
        if self.kernel in MIX_ALPHA:
            alpha = MIX_ALPHA[self.kernel]
            own = identity_transport.to(psi.dtype).expand(batch, worlds, length, length)
            return (1.0 - alpha) * own + alpha * geometric
        keys = valid_token_mask[:, None, None, :]
        if self.kernel == "qk":
            query = self.qk_query(psi).view(batch, length, worlds, self.qk_dim).transpose(1, 2)
            key = self.qk_key(psi).view(batch, length, worlds, self.qk_dim).transpose(1, 2)
            logits = query @ key.transpose(-1, -2) / math.sqrt(self.qk_dim)
        else:
            if self._random_logits is None:
                generator = torch.Generator().manual_seed(self.RANDOM_SEED)
                self._random_logits = self.RANDOM_SCALE * torch.randn(
                    worlds, self.config.max_tokens, self.config.max_tokens, generator=generator)
            logits = self._random_logits[:, :length, :length].to(psi.device, psi.dtype)
            logits = logits.unsqueeze(0).expand(batch, -1, -1, -1)
        logits = logits.masked_fill(~keys, -1.0e4)
        return torch.softmax(logits, dim=-1)


def build_model(config, variant: str = "ergt"):
    """ERGT43 model with the requested mixing kernel; `ergt` is the base class itself."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}; choose from {VARIANTS}")
    if variant in WORLD_VARIANTS:
        from .world_designs import build_world_model
        return build_world_model(config, variant)
    model = NativeGeometricBoundaryModel(config)
    if variant != "ergt":
        substrate = KernelSwapSubstrate(model.substrate.config, variant.removeprefix("kernel_"))
        substrate.load_state_dict(model.substrate.state_dict(), strict=False)
        model.substrate = substrate
    model.revision_variant = variant
    return model


def parameter_count(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def self_test() -> dict:
    """Base class and kernel='geometry' subclass give identical outputs on real rows."""
    from review_controls import a3_dataset
    from review_controls.a3_training_input import convert_row, fit_train_only_tokenizer
    from ergt_reviewer.matched_data import RawTokenInputContract, collate_matched_topology_examples
    from ergt_reviewer.native_solver import ERGT43Config
    seed = 21101
    tokenizer = fit_train_only_tokenizer(seed)
    rows = a3_dataset.load_split("train", purpose="training", seed=seed)[:2]
    batch = collate_matched_topology_examples(tuple(convert_row(row) for row in rows), tokenizer)
    config = ERGT43Config(vocab_size=tokenizer.vocab_size, max_tokens=768,
                          raw_input_contract=RawTokenInputContract.from_tokenizer(tokenizer), max_hops=40)
    torch.manual_seed(7)
    base = NativeGeometricBoundaryModel(config).eval()
    swapped = NativeGeometricBoundaryModel(config).eval()
    swapped.load_state_dict(base.state_dict(), strict=True)
    substrate = KernelSwapSubstrate(base.substrate.config, "geometry")
    substrate.load_state_dict(base.substrate.state_dict(), strict=True)
    swapped.substrate = substrate.eval()
    with torch.inference_mode():
        a = base(**batch.model_inputs())
        b = swapped(**batch.model_inputs())
    worst = 0.0
    for key, value in a.items():
        if torch.is_tensor(value) and value.numel():
            worst = max(worst, float((value.float() - b[key].float()).abs().max()))
    if worst != 0.0:
        raise AssertionError(f"kernel='geometry' differs from the base model by {worst}")
    report = {"geometry_equivalence_max_abs_difference": worst, "compared_outputs": len(a),
              "parameters": {}}
    mask = batch.base.valid_token_mask.bool()
    for variant in VARIANTS:
        torch.manual_seed(7)
        model = build_model(config, variant).eval()
        with torch.inference_mode():
            out = model(**batch.model_inputs())
        worlds = model.config.n_worlds
        weights = out["world_transport"].sum(-1)[mask[:, None, :].expand(-1, worlds, -1)]
        if not torch.allclose(weights, torch.ones_like(weights), atol=1e-4):
            raise AssertionError(f"{variant}: mixing weights are not row-stochastic")
        report["parameters"][variant] = parameter_count(model)
    return report


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), indent=2))
