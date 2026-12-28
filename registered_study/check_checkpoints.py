"""Check the checkpoints of the registered study against its stored records.

    python check_checkpoints.py curves
        compare every recorded training point of the eight models with the curves
        stored inside the checkpoints (seconds, no model is run)

    python check_checkpoints.py evaluate --seed 19501 --cohort hop_4
        rebuild the registered inputs, evaluate both models on one panel and compare
        with results/T04_horizon_matrix.csv or results/T06_unsupported_rejection.csv
        (hop_4, hop_8, hop_12, hop_16, hop_24, hop_32, unsupported_hop_4,
        unsupported_hop_16, unsupported_hop_32; about half a minute for hop_4 on a CPU,
        several minutes for hop_32, faster on a GPU)

Nothing in this directory is changed.
"""
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"
POINTS = ROOT / "results/raw/training_points.csv"
FILES = {"ergt": "native_ergt_training.pt", "transformer": "direct_transformer_training.pt"}


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def state(seed, data_seed, model):
    path = CHECKPOINTS / f"opt_{seed}_data_{data_seed}" / FILES[model]
    return torch.load(path, map_location="cpu", weights_only=True)


def configuration():
    return json.loads((CHECKPOINTS / "protocol.json").read_text(encoding="utf-8"))["config"]


def curves():
    config, points, compared, different = configuration(), table(POINTS), 0, 0
    names = {"ergt": (("loss", "train_loss", 4), ("id_accuracy", "id_tuning_supported_accuracy", 3),
                      ("ready_accuracy", "readiness_supported_accuracy", 3)),
             "transformer": (("loss", "train_loss", 4), ("id_accuracy", "tuning_supported_accuracy", 3),
                             ("pair_exact", "tuning_pair_exact", 3))}
    for seed, data_seed in zip(config["seeds"], config["data_seeds"]):
        for model, fields in names.items():
            stored = [r for r in points if r["optimization_seed"] == str(seed)
                      and ("transformer" in r["model"]) == (model == "transformer")]
            curve = state(seed, data_seed, model)["curves"]
            if [int(r["step"]) for r in stored] != [int(c["step"]) for c in curve]:
                raise SystemExit(f"FAILED: update numbers differ for seed {seed}, {model}")
            for row, point in zip(stored, curve):
                for column, key, digits in fields:
                    compared += 1
                    different += abs(float(row[column]) - float(point[key])) > 0.51 * 10 ** -digits
            print(f"seed {seed} {model}: {len(curve)} training points")
    print(f"{'OK' if not different else 'FAILED'}: {compared - different}/{compared} recorded values agree")
    return bool(different)


def evaluate(seed, cohort, device):
    sys.path.insert(0, str(ROOT / "ergt_four_seed/_locked_runtime"))
    import ergt_reviewer.suite_v9 as suite
    import ergt_reviewer.training_v9 as training
    from ergt_reviewer.evaluation_v9 import evaluate_native, evaluate_transformer

    config, seen = configuration(), set()
    for optimization_seed, data_seed in zip(config["seeds"], config["data_seeds"]):
        data = suite.build_dataset_bundle(config, data_seed, forbidden_raw_texts=seen)
        if optimization_seed == seed:
            break

    def load(name):
        def trainer(model, *args, **kwargs):      # stored weights in place of training
            saved = state(seed, data_seed, name)
            model.load_state_dict(saved["best_state"] or saved["model_state"])
            return [], {}
        return trainer

    training._train_native_v9 = load("ergt")
    training.train_transformer_staged_curriculum_candidate = load("transformer")
    with tempfile.TemporaryDirectory() as scratch:
        models = training.train_models(
            data.train, data.tuning, data.tokenizer, native_readiness=data.native_readiness,
            mechanism_tuning=data.mechanism_tuning, config=config, device=device, seed=seed,
            data_seed=data_seed, run_root=Path(scratch), resume=False)
    examples = {**data.hop_cohorts, **data.unsupported_cohorts}[cohort]
    options = {"device": device, "batch_size": int(config["eval_batch_size"]), "cohort": cohort}
    _, ergt, _ = evaluate_native(models.native, examples, data.tokenizer,
                                 max_pairwise_cells=int(config["max_pairwise_cells"]), **options)
    _, transformer = evaluate_transformer(models.transformer, examples, data.tokenizer, **options)
    failed = False
    for label, rows in (("ERGT Geometric Model", ergt), ("Direct Transformer Baseline", transformer)):
        if cohort.startswith("unsupported"):
            stored = next(float(r["accuracy"]) for r in table(ROOT / "results/T06_unsupported_rejection.csv")
                          if (r["optimization_seed"], r["cohort"], r["model"]) == (str(seed), cohort, label))
        else:
            stored = next(float(r["accuracy_" + cohort]) for r in table(ROOT / "results/T04_horizon_matrix.csv")
                          if (r["optimization_seed"], r["model"]) == (str(seed), label))
        correct = sum(bool(r["correct"]) for r in rows)
        agrees = abs(correct / len(rows) - stored) < 1e-3
        failed |= not agrees
        print(f"{'OK' if agrees else 'FAILED'}: {label}, seed {seed}, {cohort}: "
              f"{correct}/{len(rows)} = {correct / len(rows):.6f}, stored {stored:.6f}")
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("curves")
    one = commands.add_parser("evaluate")
    one.add_argument("--seed", type=int, required=True, choices=(17117, 18313, 19501, 20707))
    one.add_argument("--cohort", required=True, choices=[f"hop_{h}" for h in (4, 8, 12, 16, 24, 32)]
                     + [f"unsupported_hop_{h}" for h in (4, 16, 32)])
    one.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    sys.exit(curves() if args.command == "curves" else evaluate(args.seed, args.cohort, torch.device(args.device)))
