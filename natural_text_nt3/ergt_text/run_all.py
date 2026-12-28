"""Run every final training of the natural-text study; resumable.

    python -m ergt_text.run_all                       # 5 models x 4 seeds, skips finished runs
    python -m ergt_text.run_all --models ergt --seeds 21101

Needs config/TUNING_NT3.json (from `tune`, included). A run is
finished when its directory has a DONE file; an interrupted run is started again
from step 0 (its partial files are removed first).
"""
from __future__ import annotations

import argparse
import shutil

from . import colab, protocol, train
from .evaluate import FINAL


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=protocol.FINAL_MODELS, default=list(protocol.FINAL_MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(protocol.SEEDS))
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    for model in args.models:
        for seed in args.seeds:
            out = FINAL / model / f"seed_{seed}"
            if (out / "DONE").exists():
                print(f"skip {model} seed {seed}: complete", flush=True)
                continue
            if out.exists():
                shutil.rmtree(out)
            command = ["--model", model, "--out", str(out), *protocol.final_arguments(model, seed)]
            if args.device:
                command += ["--device", args.device]
            train.main(command)
            colab.mirror()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
