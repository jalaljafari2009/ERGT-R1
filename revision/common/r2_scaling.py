"""How cost grows with input length and model width Nothing is trained.

Length series   ERGT and ERGT + neighbour transport with their trained weights (seed 21101) and the three
                sequence baselines (ALiBi, LRU, Mamba; width 64, two layers, untrained: timing does not
                depend on the weights), one forward pass at batch 1, lengths 128 to 8192. Inputs are the raw
                tokens of dev_short rows concatenated to the target length. For ERGT the time of the field
                substrate (pair observables, worlds, graph, lengths; `model.substrate`) is measured
                separately from the rest (event heads, binder, multiscale closure, measurements).
Width series    ERGT with hidden width 48 to 1536 (psi rank = width / 3), untrained, at 256 tokens:
                parameters, time and peak memory. The parameter count is reported for every width, also
                where one forward pass does not fit in memory.

Each cell records the median of the repeats, the peak allocated GPU memory, or "out of memory".

    python -m revision.common.r2_scaling --device cuda --out verify_out/scaling
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import statistics
import time
from pathlib import Path

import torch

from .paths import REPO, RESULTS, setup_imports
from . import registry

setup_imports()

from review_controls import a3_dataset  # noqa: E402
from review_controls.a3_sequence_baselines import BaselineConfig  # noqa: E402
from review_controls.a3_training_input import convert_row  # noqa: E402
from ergt_reviewer.matched_data import collate_matched_topology_examples  # noqa: E402

from .a3_eval import load_model  # noqa: E402
from .a3_train import make_config  # noqa: E402
from .kernels import build_model, parameter_count  # noqa: E402
from .r2_models import sequence_model  # noqa: E402

LENGTHS = (128, 256, 512, 1024, 2048, 4096, 8192)
WIDTHS = (48, 96, 192, 384, 768, 1536)
SEED = 21101


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _inputs(rows, tokenizer, length: int, device):
    """One row whose list of nine-token events is repeated until the input has about `length` tokens
    (a multiple of nine events between `facts` and `query`). Returns the ERGT encoding and the baseline
    encoding of the same token sequence. Repeated events make repeated node names: only the time is used."""
    example = convert_row(rows[0])
    tokens = list(example.tokens)
    start, end = tokens.index("facts") + 1, tokens.index("query")
    ergt = collate_matched_topology_examples((example,), tokenizer).model_inputs()["raw_token_ids"][0].tolist()
    base = tokenizer.encode(tokens)
    events = (end - start) // 9
    fixed = len(tokens) - (end - start)
    copies = max(1, (length - fixed) // 9)
    order = [k % events for k in range(copies)]
    def build(ids):
        body = [ids[start + 9 * k + j] for k in order for j in range(9)]
        return torch.tensor(ids[:start] + body + ids[end:], dtype=torch.long, device=device).unsqueeze(0)
    return build(ergt), build(base)


def _measure(call, repeats: int, device, stage_timer=None) -> dict:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    try:
        with torch.inference_mode():
            call()
            times, stages = [], []
            for _ in range(repeats):
                if stage_timer:
                    stage_timer.clear()
                _sync(device)
                start = time.perf_counter()
                call()
                _sync(device)
                times.append(time.perf_counter() - start)
                if stage_timer:
                    stages.append(sum(stage_timer))
    except torch.cuda.OutOfMemoryError:
        return {"status": "out of memory"}
    except RuntimeError as error:
        if "out of memory" in str(error).lower() or "not enough memory" in str(error).lower():
            return {"status": "out of memory"}
        raise
    cell = {"status": "ok", "median_s": statistics.median(times), "min_s": min(times)}
    if stages:
        cell["substrate_median_s"] = statistics.median(stages)
        cell["rest_median_s"] = cell["median_s"] - cell["substrate_median_s"]
    if device.type == "cuda":
        cell["peak_memory_gib"] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    return cell


def _substrate_timer(model, device):
    """Time spent inside model.substrate during one forward pass (synchronised hooks)."""
    spans, begin = [], {}

    def before(_module, _inputs):
        _sync(device)
        begin["t"] = time.perf_counter()

    def after(_module, _inputs, _output):
        _sync(device)
        spans.append(time.perf_counter() - begin["t"])

    model.substrate.register_forward_pre_hook(before)
    model.substrate.register_forward_hook(after)
    return spans


def _long_model(run_dir: Path, max_tokens: int, device):
    trained, tokenizer, _, variant, _, _ = load_model(run_dir)
    config = dataclasses.replace(make_config(tokenizer), max_tokens=max_tokens)
    model = build_model(config, variant)
    model.load_state_dict(trained.state_dict(), strict=True)
    return model.to(device).eval(), tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    parser.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    parser.add_argument("--width-length", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    out = args.out if args.out.is_absolute() else REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = a3_dataset.load_split("dev_short", purpose="tuning", seed=SEED)
    longest = max(args.lengths + [args.width_length])
    report = {"device": args.device, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "threads": args.threads, "repeats": args.repeats, "seed": SEED, "torch": torch.__version__,
              "created_utc": registry.now(), "width_length": args.width_length, "lengths": {}, "widths": {}}

    models = {}
    for name, run in (("ERGT", RESULTS / "p2_kernel_swap/kernel_identity" / f"seed_{SEED}"),
                      ("ERGT + neighbour transport", RESULTS / "p1_action_recipe/r1_cosine_tail" / f"seed_{SEED}")):
        model, tokenizer = _long_model(run, longest, device)
        models[name] = (model, _substrate_timer(model, device), parameter_count(model))
    for kind in ("alibi", "lru", "mamba"):
        cfg = BaselineConfig(kind, tokenizer.vocab_size, tokenizer.pad_id, 64, 2, 4, 0.1, "S1",
                             tokenizer.token_to_id["facts"], tokenizer.token_to_id["query"])
        model = sequence_model(cfg).to(device).eval()
        models[{"alibi": "ALiBi Transformer", "lru": "LRU", "mamba": "Mamba"}[kind]] = (model, None, parameter_count(model))
    report["parameters"] = {name: count for name, (_, _, count) in models.items()}

    for length in args.lengths:
        ids, base_ids = _inputs(rows, tokenizer, length, device)
        mask = torch.ones_like(ids, dtype=torch.bool)
        base_mask = torch.ones_like(base_ids, dtype=torch.bool)
        report["lengths"][str(length)] = {"tokens": ids.shape[1]}
        for name, (model, timer, _) in models.items():
            if name in report["lengths"][str(length)]:
                continue
            if name.startswith("ERGT"):
                call = lambda m=model: m(raw_token_ids=ids, valid_token_mask=mask)  # noqa: E731
            else:
                call = lambda m=model: m(base_ids, base_mask)  # noqa: E731
            cell = _measure(call, args.repeats, device, timer)
            report["lengths"][str(length)][name] = cell
            print(f"L={length} {name}: {cell.get('median_s', cell['status'])}", flush=True)
            (out / f"scaling_{args.device}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    del models

    ids, _ = _inputs(rows, tokenizer, args.width_length, device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    for width in args.widths:
        config = dataclasses.replace(make_config(tokenizer), hidden_dim=width, psi_rank=max(16, width // 3),
                                     max_tokens=max(768, args.width_length))
        try:
            model = build_model(config, "kernel_identity")
        except RuntimeError as error:
            report["widths"][str(width)] = {"status": f"not built: {error}"}
            continue
        count = parameter_count(model)
        try:
            model = model.to(device).eval()
            cell = _measure(lambda: model(raw_token_ids=ids, valid_token_mask=mask), args.repeats, device)
        except torch.cuda.OutOfMemoryError:
            cell = {"status": "out of memory"}
        report["widths"][str(width)] = {"parameters": count, **cell}
        print(f"width {width}: {count} parameters, {cell.get('median_s', cell['status'])}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        (out / f"scaling_{args.device}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # growth exponent between successive lengths: log(t2/t1) / log(L2/L1)
    report["growth_exponent"] = {}
    lengths = [str(n) for n in args.lengths]
    for name in report["parameters"]:
        exps = {}
        for a, b in zip(lengths, lengths[1:]):
            ca, cb = report["lengths"][a].get(name, {}), report["lengths"][b].get(name, {})
            if ca.get("status") == cb.get("status") == "ok":
                exps[f"{a}-{b}"] = math.log(cb["median_s"] / ca["median_s"]) / math.log(int(b) / int(a))
        report["growth_exponent"][name] = exps
    (out / f"scaling_{args.device}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {registry.rel(out / f'scaling_{args.device}.json')}", flush=True)


if __name__ == "__main__":
    main()
