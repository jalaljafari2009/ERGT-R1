"""World designs for ERGT: how many connection laws, and which.

ERGT computes eight hand-written connection laws ("worlds") from the same pair
observables, builds one graph per law, closes the event paths over the product of
these graphs and reads the question roles through a routing over the eight world
channels. The designs below ask which world design is best when the model is
trained with it.

Every design keeps the whole geometric chain of ERGT: tokens -> psi -> pair
observables -> connection law(s) and Phi gate -> edge weight with memory ->
sparsity -> length -log w -> cone and action -> multiscale geodesic closure ->
boundary solver. Transport between neighbours is restricted, as in the main model
(`kernel_identity` in `kernels.py`). Only the connection laws, their number K and
the role-world contract change:

  world_mix1      one combined world: a learned convex combination (in logit
                  space) of the eight laws. All roles read this world.
  world_learned1  one independent world: the law is learned from data, a small
                  per-pair network on the twelve pair observables; no hand-written law.
  world_mix2      two combined worlds: a relation world (entity, relation and
                  pointer roles; the event closure runs on it) and a question world
                  (question and boundary roles), each its own learned combination.
  world_local1    control: one world whose law is token distance only
                  (exp(-|i - j| / 5)); the edge weight carries no content.

The eight-world ERGT itself is `kernel_identity` (existing checkpoints).

The ERGT runtime is not edited. The world count is fixed at eight there by
two configuration checks and by the role-world contract; the model is built while
those three module constants are temporarily set for K worlds. With K = 1 the
three regularizers that only keep several worlds diverse and used (world-usage
entropy, role-routing balance, geometry diversity) are undefined; their inputs
are set to values that give zero loss, which is equivalent to removing them.

    python -m revision.common.world_designs        # self-test on two train rows (CPU)
"""
from __future__ import annotations

import contextlib
import dataclasses

import torch
from torch import nn

from .paths import setup_imports

setup_imports()

from ergt_reviewer import native_solver, physics_core  # noqa: E402
from ergt_reviewer.native_solver import NativeGeometricBoundaryModel  # noqa: E402

from .kernels import KernelSwapSubstrate  # noqa: E402

ROLES = ("entity", "relation", "pointer", "question", "boundary")   # physics_core TYPED_SLOT_NAMES
DESIGNS = {
    "world_mix1": dict(worlds=1, law="mix", contract={r: (0,) for r in ROLES}),
    "world_learned1": dict(worlds=1, law="learned", contract={r: (0,) for r in ROLES}),
    "world_mix2": dict(worlds=2, law="mix", contract={"entity": (0,), "relation": (0,), "pointer": (0,),
                                                      "question": (1,), "boundary": (1,)}),
    "world_local1": dict(worlds=1, law="local", contract={r: (0,) for r in ROLES}),
}
WORLD_VARIANTS = tuple(DESIGNS)
OBSERVABLES = ("locality", "coherence", "reconstruction", "identity_overlap", "stability", "bridge",
               "gradient_fit", "order", "novelty", "density_flow", "boundary_reconstructibility",
               "density_delta")
_CLAMP = (1.0e-5, 1.0 - 1.0e-5)


def registered_laws(obs, eps: float) -> torch.Tensor:
    """The eight connection laws of the runtime `_world_potentials`, before its scale and bias."""
    locality, coherence, reconstruction = obs["locality"], obs["coherence"], obs["reconstruction"]
    stability, bridge = obs["stability"], obs["bridge"]
    return torch.stack((
        locality * obs["gradient_fit"] * stability,
        torch.sqrt(coherence * obs["identity_overlap"]).clamp_min(eps) * obs["order"],
        reconstruction * obs["boundary_reconstructibility"],
        stability * obs["identity_overlap"] * (0.5 + 0.5 * locality),
        bridge * torch.maximum(coherence, obs["identity_overlap"]) * reconstruction,
        obs["density_delta"] * stability,
        obs["novelty"] * (0.5 + 0.5 * bridge),
        obs["density_flow"] * (0.5 + 0.5 * coherence),
    ), dim=1)


class WorldDesignSubstrate(KernelSwapSubstrate):
    """Restricted-transport ERGT substrate with K worlds and a design-specific law."""

    def __init__(self, config, design: str) -> None:
        super().__init__(config, "identity")
        self.design = design
        spec = DESIGNS[design]
        if spec["worlds"] != config.n_worlds:
            raise ValueError("substrate world count does not match the design")
        if spec["law"] == "mix":
            self.law_mix = nn.Parameter(torch.zeros(config.n_worlds, 8))
        elif spec["law"] == "learned":
            self.law_net = nn.Sequential(nn.Linear(len(OBSERVABLES), 16), nn.SiLU(), nn.Linear(16, 1))

    def _world_potentials(self, obs):
        law = DESIGNS[self.design]["law"]
        if law == "mix":
            logits = torch.logit(registered_laws(obs, self.config.eps).clamp(*_CLAMP))      # [B, 8, T, T]
            weights = torch.softmax(self.law_mix, dim=-1)                                     # [K, 8]
            z = torch.einsum("kl,bltu->bktu", weights, logits)
        elif law == "learned":
            features = torch.stack([obs[name] for name in OBSERVABLES], dim=-1)               # [B, T, T, 12]
            z = self.law_net(features).squeeze(-1).unsqueeze(1)                               # [B, 1, T, T]
        else:
            z = torch.logit(obs["locality"].clamp(*_CLAMP)).unsqueeze(1)
        scale = self.world_log_scale.exp().view(1, -1, 1, 1)
        bias = self.world_bias.view(1, -1, 1, 1)
        return torch.sigmoid(scale * z + bias)


_NEUTRAL_SINGLE_WORLD = {          # value at which each multi-world regularizer is exactly zero
    "world_usage_entropy": 1.0, "base_world_usage_entropy": 1.0,
    "world_geometry_diversity": 1.0, "base_world_geometry_diversity": 1.0,
    "program_world_usage_entropy": 1.0, "program_world_geometry_diversity": 1.0,
    "role_route_entropy": 1.0, "functional_world_usage_max": 0.45,
    "functional_world_usage_min": 1.0, "functional_world_usage_entropy": 1.0,
}


class WorldDesignModel(NativeGeometricBoundaryModel):
    def _forward_from_internal_state(self, *args, **kwargs):
        outputs = super()._forward_from_internal_state(*args, **kwargs)
        if self.config.n_worlds == 1:
            reference = outputs["native_answer_logits"]
            for key, value in _NEUTRAL_SINGLE_WORLD.items():
                if key in outputs:
                    outputs[key] = reference.new_tensor(value)
        return outputs


@contextlib.contextmanager
def _world_constants(worlds: int, contract: dict):
    names = tuple(f"world_{i}" for i in range(worlds))
    saved = (physics_core.WORLD_NAMES, native_solver.WORLD_NAMES, physics_core.ROLE_WORLD_ASSIGNMENTS)
    physics_core.WORLD_NAMES, native_solver.WORLD_NAMES = names, names
    physics_core.ROLE_WORLD_ASSIGNMENTS = contract
    try:
        yield
    finally:
        physics_core.WORLD_NAMES, native_solver.WORLD_NAMES, physics_core.ROLE_WORLD_ASSIGNMENTS = saved


def build_world_model(config, design: str):
    spec = DESIGNS[design]
    with _world_constants(spec["worlds"], spec["contract"]):
        world_config = dataclasses.replace(config, n_worlds=spec["worlds"])
        model = WorldDesignModel(world_config)
        model.substrate = WorldDesignSubstrate(model.substrate.config, design)
    model.revision_variant = design
    return model


def self_test() -> dict:
    """Each design runs forward and backward on two train rows with finite loss; laws match the runtime ones."""
    from review_controls import a3_dataset
    from review_controls.a3_training_input import convert_row, fit_train_only_tokenizer
    from ergt_reviewer.matched_data import collate_matched_topology_examples
    from .a3_train import make_config
    from .kernels import build_model, parameter_count

    seed = 21101
    tokenizer = fit_train_only_tokenizer(seed)
    rows = a3_dataset.load_split("train", purpose="training", seed=seed)[:2]
    batch = collate_matched_topology_examples(tuple(convert_row(row) for row in rows), tokenizer)
    config = make_config(tokenizer)
    report = {"parameters": {}}
    torch.manual_seed(7)
    base = build_model(config, "kernel_identity").eval()
    report["parameters"]["kernel_identity (eight worlds)"] = parameter_count(base)
    # the registered laws re-implemented here equal the runtime ones (scale 1, bias 0 at initialisation)
    with torch.inference_mode():
        out = base(**batch.model_inputs())
    psi_check = out["world_potential"] if "world_potential" in out else None
    if psi_check is not None:
        report["runtime_potential_shape"] = list(psi_check.shape)
    for design in WORLD_VARIANTS:
        torch.manual_seed(7)
        model = build_model(config, design).train()
        outputs = model(**batch.model_inputs())
        loss = sum(v.float().mean() for k, v in outputs.items()
                   if torch.is_tensor(v) and v.is_floating_point() and v.requires_grad and v.numel())
        loss.backward()
        bad = [k for k, v in outputs.items() if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()]
        if bad:
            raise AssertionError(f"{design}: non-finite outputs {bad[:8]}")
        report["parameters"][design] = parameter_count(model)
        report[design] = {"worlds": model.config.n_worlds,
                          "world_edge_weight_shape": list(outputs["world_edge_weight"].shape)
                          if "world_edge_weight" in outputs else None}
    return report


def law_equivalence_check() -> float:
    """`registered_laws` with scale 1 and bias 0 equals the runtime `_world_potentials` at initialisation."""
    from review_controls import a3_dataset
    from review_controls.a3_training_input import convert_row, fit_train_only_tokenizer
    from ergt_reviewer.matched_data import collate_matched_topology_examples
    from .a3_train import make_config
    seed = 21101
    tokenizer = fit_train_only_tokenizer(seed)
    rows = a3_dataset.load_split("train", purpose="training", seed=seed)[:1]
    batch = collate_matched_topology_examples(tuple(convert_row(row) for row in rows), tokenizer)
    torch.manual_seed(7)
    model = NativeGeometricBoundaryModel(make_config(tokenizer)).eval()
    captured = {}
    original = model.substrate._world_potentials

    def spy(obs):
        captured["obs"] = obs
        captured["out"] = original(obs)
        return captured["out"]

    model.substrate._world_potentials = spy
    with torch.inference_mode():
        model(**batch.model_inputs())
        mine = torch.sigmoid(torch.logit(registered_laws(captured["obs"], model.substrate.config.eps).clamp(*_CLAMP)))
    return float((mine - captured["out"]).abs().max())


if __name__ == "__main__":
    import json
    difference = law_equivalence_check()
    if difference > 1.0e-6:
        raise AssertionError(f"re-implemented laws differ from the runtime ones by {difference}")
    result = self_test()
    result["law_equivalence_max_abs_difference"] = difference
    print(json.dumps(result, indent=2))
