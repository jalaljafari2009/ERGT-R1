"""Access to the ERGT geometric substrate (`ergt_runtime/ergt_reviewer`), for natural text.

The substrate (`ergt_reviewer.physics_core.PhysicsNativeSubstrate`) is the whole
geometric chain of ERGT: tokens -> psi -> pair observables -> eight connection
laws and the Phi gate -> edge weights with memory -> sparsity -> lengths -log w
-> cone and action -> transport. It takes token ids, a valid-token mask and the
identity fibre, and knows nothing about the A3 data contract. Nothing in the
runtime is edited here.

`KernelSubstrate` re-uses the runtime source of `forward` with the single
statement that computes the transport weights routed through `_mixing_kernel`
(the same mechanism as `revision/common/kernels.py` of the revision package):

  geometry   weights from the induced metric (ERGT + neighbour transport)
  identity   no movement of information: every token keeps its own state
  qk         learned query-key dot-product attention over all valid tokens (control)
  random     fixed random position-pair weights, not learned (control)

With kernel "geometry" the subclass is numerically identical to the base
class; `python -m ergt_text.runtime` asserts this.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import os
import sys
import textwrap
from pathlib import Path

import torch
from torch import nn

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
KERNELS = ("geometry", "identity", "qk", "random")
_KERNEL_STATEMENT = "transport = torch.softmax(transport_logits, dim=-1)"
_PATCHED_STATEMENT = ("transport = self._mixing_kernel(torch.softmax(transport_logits, dim=-1), "
                      "psi, valid_token_mask, identity_transport)")


def runtime_dir() -> Path:
    """The directory that holds the `ergt_reviewer` package."""
    candidates = []
    if os.environ.get("ERGT_RUNTIME"):
        candidates.append(Path(os.environ["ERGT_RUNTIME"]))
    candidates.append(PACKAGE_ROOT.parent / "ergt_runtime")
    for candidate in candidates:
        if (candidate / "ergt_reviewer" / "physics_core.py").exists():
            return candidate
    raise FileNotFoundError("ERGT runtime not found; set ERGT_RUNTIME")


def setup_imports() -> Path:
    runtime = runtime_dir()
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    return runtime


setup_imports()

from ergt_reviewer import physics_core  # noqa: E402
from ergt_reviewer.matched_data import IDENTITY_FIBRE_BITS, _identity_fibre_vector  # noqa: E402

ERGT42Config = physics_core.ERGT42Config
INTERVENTIONS = physics_core.INTERVENTIONS


def runtime_fingerprint() -> dict[str, str]:
    """SHA-256 of the runtime files this package executes."""
    base = runtime_dir() / "ergt_reviewer"
    return {name: hashlib.sha256((base / name).read_bytes()).hexdigest()
            for name in ("physics_core.py", "matched_data.py", "world_contract.py")}


def identity_fibre(token: str) -> tuple[float, ...]:
    """The 64-bit identity charge of a raw symbol, exactly as in the A3 study."""
    return _identity_fibre_vector(token)


def _patched_forward():
    source = textwrap.dedent(inspect.getsource(physics_core.PhysicsNativeSubstrate.forward))
    if source.count(_KERNEL_STATEMENT) != 1:
        raise RuntimeError("substrate forward no longer has the expected single kernel statement")
    if "valid_token_mask" not in source:
        raise RuntimeError("substrate does not use the expected argument names")
    namespace: dict = {}
    exec(compile(source.replace(_KERNEL_STATEMENT, _PATCHED_STATEMENT),  # noqa: S102
                 "<kernel_substrate_forward>", "exec"), vars(physics_core), namespace)
    return namespace["forward"]


class KernelSubstrate(physics_core.PhysicsNativeSubstrate):
    """Runtime substrate with a selectable transport kernel."""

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


def self_test() -> dict:
    """kernel='geometry' equals the base class; every kernel is row-stochastic."""
    config = ERGT42Config(vocab_size=50, max_tokens=64)
    generator = torch.Generator().manual_seed(3)
    tokens = torch.randint(2, 50, (2, 23), generator=generator)
    mask = torch.ones(2, 23, dtype=torch.bool)
    mask[1, 17:] = False
    fibre = torch.tensor([[identity_fibre(f"t{int(t)}") for t in row] for row in tokens])
    torch.manual_seed(7)
    base = physics_core.PhysicsNativeSubstrate(config).eval()
    report: dict = {"runtime": str(runtime_dir()), "parameters": {}}
    for kernel in KERNELS:
        torch.manual_seed(7)
        swapped = KernelSubstrate(config, kernel).eval()
        with torch.inference_mode():
            out = swapped(tokens, mask, identity_fibre=fibre)
        rows = out["world_transport"].sum(-1)[mask[:, None, :].expand(-1, config.n_worlds, -1)]
        if not torch.allclose(rows, torch.ones_like(rows), atol=1e-4):
            raise AssertionError(f"{kernel}: transport weights are not row-stochastic")
        report["parameters"][kernel] = sum(p.numel() for p in swapped.parameters())
        if kernel == "geometry":
            swapped.load_state_dict(base.state_dict(), strict=True)
            with torch.inference_mode():
                a = base(tokens, mask, identity_fibre=fibre)
                b = swapped(tokens, mask, identity_fibre=fibre)
            worst = max(float((a[k].float() - b[k].float()).abs().max())
                        for k in a if torch.is_tensor(a[k]) and a[k].numel())
            if worst != 0.0:
                raise AssertionError(f"kernel='geometry' differs from the base substrate by {worst}")
            report["geometry_equivalence_max_abs_difference"] = worst
    return report


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), indent=2))
