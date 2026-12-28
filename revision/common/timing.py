"""Compute cost of ERGT with and without transport between neighbours.

Three configurations, all loaded from the checkpoints of one seed:

  transport        ERGT + neighbour transport (`r1_cosine_tail`)
  no_transport     ERGT (`kernel_identity`) as trained and evaluated: it still
                   multiplies by an identity transport matrix
  no_transport_fast  the same weights with that multiplication removed: each token
                   takes its own world value directly, and the boundary-deficit
                   shells use psi directly. Outputs must equal `no_transport`
                   exactly; this is checked before any timing.

Inputs are dev_short rows (the only split this script reads). Longer inputs are
made by concatenating the raw tokens of several dev_short rows up to a target
length; content does not matter for timing. The ERGT runtime is not edited:
the forward source is re-used with two statements replaced, as in `kernels.py`.

    python -m revision.common.timing --seed 21101 --device cuda --out revision/results/p5_supplementary/timing
    python -m revision.common.timing --seed 21101 --device cpu  --out revision/results/p5_supplementary/timing

Names in the report: `transport` = ERGT + neighbour transport; `no_transport` and
`no_transport_fast` = ERGT (the main model) as evaluated and with the identity
multiplication removed.
"""
from __future__ import annotations

import argparse
import inspect
import json
import platform
import statistics
import textwrap
import time
from pathlib import Path

import torch

from .paths import REPO, setup_imports
from . import registry

setup_imports()

from ergt_reviewer import physics_core  # noqa: E402
from review_controls import a3_dataset  # noqa: E402
from review_controls.a3_training_input import convert_row  # noqa: E402
from ergt_reviewer.matched_data import collate_matched_topology_examples  # noqa: E402

from .a3_eval import load_model  # noqa: E402
from .kernels import KernelSwapSubstrate  # noqa: E402

_SOFTMAX = "transport = torch.softmax(transport_logits, dim=-1)"
_SOFTMAX_FAST = ("transport = identity_transport.to(psi.dtype).expand("
                 "token_ids.size(0), self.config.n_worlds, -1, -1)")
_STACK = "torch.bmm(transport[:, world], self.world_message_map[world](psi))"
_STACK_FAST = ("(self.world_message_map[world](psi) * valid_token_mask.unsqueeze(-1).to(psi.dtype))")


def _fast_forward():
    source = textwrap.dedent(inspect.getsource(physics_core.PhysicsNativeSubstrate.forward))
    for old in (_SOFTMAX, _STACK):
        if source.count(old) != 1:
            raise RuntimeError(f"runtime forward no longer contains: {old}")
    source = source.replace(_SOFTMAX, _SOFTMAX_FAST).replace(_STACK, _STACK_FAST)
    namespace: dict = {}
    exec(compile(source, "<no_transport_fast_forward>", "exec"), vars(physics_core), namespace)  # noqa: S102
    return namespace["forward"]


class NoTransportFastSubstrate(KernelSwapSubstrate):
    """`kernel_identity` with the identity multiplications removed."""

    forward = _fast_forward()

    def __init__(self, config) -> None:
        super().__init__(config, "identity")

    def _bulk_boundary_deficit(self, psi, transport, valid_token_mask):
        mask = valid_token_mask.unsqueeze(-1).to(psi.dtype)
        shell = psi * mask
        reconstructed = self.bulk_decoder(shell)
        deficit = (reconstructed - psi).square().mean(dim=-1)  # one and two shells are equal
        deficit = deficit * valid_token_mask.to(deficit.dtype)
        return deficit, deficit.sum() / valid_token_mask.sum().clamp_min(1)


def _fast_copy(model, device):
    substrate = NoTransportFastSubstrate(model.substrate.config)
    substrate.load_state_dict(model.substrate.state_dict(), strict=True)
    model.substrate = substrate.to(device).eval()
    return model


def _to(inputs, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _inputs(rows, tokenizer, length: int | None):
    if length is None:
        batch = collate_matched_topology_examples((convert_row(rows[0]),), tokenizer)
        return batch.model_inputs()
    pieces, total = [], 0
    for row in rows:
        ids = collate_matched_topology_examples((convert_row(row),), tokenizer).model_inputs()["raw_token_ids"][0]
        pieces.append(ids)
        total += ids.numel()
        if total >= length:
            break
    ids = torch.cat(pieces)[:length].unsqueeze(0)
    return {"raw_token_ids": ids, "valid_token_mask": torch.ones_like(ids, dtype=torch.bool)}


def _check_equal(reference, fast, rows, tokenizer, device) -> float:
    worst = 0.0
    for row in rows:
        inputs = _to(collate_matched_topology_examples((convert_row(row),), tokenizer).model_inputs(), device)
        with torch.inference_mode():
            a, b = reference(**inputs), fast(**inputs)
        for key, value in a.items():
            if torch.is_tensor(value) and value.is_floating_point() and value.numel():
                worst = max(worst, float((value - b[key]).abs().max()))
            elif torch.is_tensor(value) and value.numel() and not torch.equal(value, b[key]):
                worst = max(worst, float("inf"))
    return worst


def _time(model, inputs, repeats: int, device) -> list[float]:
    with torch.inference_mode():
        for _ in range(2):
            model(**inputs)
        times = []
        for _ in range(repeats):
            _sync(device)
            start = time.perf_counter()
            model(**inputs)
            _sync(device)
            times.append(time.perf_counter() - start)
    return times


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=21101)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 256, 512, 760])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--check-rows", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    results = REPO / "revision" / "results"
    geometry, tokenizer, seed, _, _, geometry_sha = load_model(
        results / f"p1_action_recipe/r1_cosine_tail/seed_{args.seed}")
    identity, _, _, _, _, identity_sha = load_model(results / f"p2_kernel_swap/kernel_identity/seed_{args.seed}")
    fast, _, _, _, _, _ = load_model(results / f"p2_kernel_swap/kernel_identity/seed_{args.seed}")
    geometry, identity = geometry.to(device), identity.to(device)
    fast = _fast_copy(fast.to(device), device)
    rows = a3_dataset.load_split("dev_short", purpose="tuning", seed=seed)

    difference = _check_equal(identity, fast, rows[: args.check_rows], tokenizer, device)
    if difference != 0.0:
        raise AssertionError(f"no_transport_fast differs from no_transport by {difference}")

    report = {"seed": seed, "threads": args.threads, "repeats": args.repeats,
              "device": args.device, "processor": platform.processor(), "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "checkpoints": {"transport": geometry_sha, "no_transport": identity_sha},
              "fast_equals_no_transport_max_abs_difference": difference,
              "fast_equivalence_rows": args.check_rows, "created_utc": registry.now(), "lengths": {}}
    for length in args.lengths:
        inputs = _to(_inputs(rows, tokenizer, length), device)
        cell = {}
        for name, model in (("transport", geometry), ("no_transport", identity), ("no_transport_fast", fast)):
            times = _time(model, inputs, args.repeats, device)
            cell[name] = {"median_s": statistics.median(times), "min_s": min(times), "max_s": max(times)}
            print(f"L={length} {name}: median {cell[name]['median_s']:.3f} s", flush=True)
        report["lengths"][str(length)] = cell

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"timing_{args.device}_seed_{seed}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
