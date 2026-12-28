# Registered long-horizon study: code, inputs, checkpoints and result tables

> **Checkpoints and row-level outputs:** [download ERGT-reviewer-Final.zip](https://github.com/jalaljafari2009/ERGT-R1/releases/download/v1.0/ERGT-reviewer-Final.zip) (759 MB, [release v1.0](https://github.com/jalaljafari2009/ERGT-R1/releases/tag/v1.0)). Paths below that end in `checkpoint.pt`, `*.pt`, `rows.csv`, `rows.jsonl` or `*losses.jsonl` refer to that archive.

This directory covers the registered study of the manuscript (Sections 3.1-3.4, 4.1, 4.2, 4.3
and 4.4; Figure 5; Tables 8, 10, 15, 16 and 23). ERGT here uses neighbour transport and the
original decision rule.

| Path | Content |
| --- | --- |
| `checkpoints/opt_<seed>_data_<data seed>/` | final training states of ERGT (`native_ergt_training.pt`) and of the direct Transformer (`direct_transformer_training.pt`) for the four seed pairs, and the intermediate ERGT states `native_ergt_training_field_step_<update>.pt` |
| `checkpoints/*.json` | configuration, environment and audit files of the run that wrote these checkpoints |
| `results/` | stored result tables T01 to T13 |
| `results/raw/` | cohort metrics, training points, training log and stability log |
| `tests/` | tests of the code, inputs and freezing rule (`python -m pytest -q tests`) |
| `ergt_four_seed/`, `configs/`, `contracts/` | training and evaluation code with its configuration |
| `data/` | registered raw inputs and their fingerprints |
| `check_checkpoints.py` | checks of the checkpoints against the stored records |
| `run_four_seed_study.py` | training and evaluation from scratch (GPU) |
| `MANIFEST.sha256` | hashes of the code, configuration and input files |

| Manuscript | Table here |
| --- | --- |
| Table 8 | `T03_independent_convergence.csv`; freeze step in `T02_checkpoint_and_exposure_audit.csv` |
| Figure 5 | `T04_horizon_matrix.csv` |
| Fixed-context comparison, Section 4.2 | `T05_context_matrix.csv` |
| Table 10 | `T13_paired_statistics.csv` |
| Table 15 | `T06_unsupported_rejection.csv` |
| Table 16 | `T07_registered_mechanism_matrix.csv`, rows with panel `heldout_final` |
| Geometry and world controls, Section 4.3 | `T08_geometry_and_world_controls.csv` |
| Table 23 | `T11_curvature_and_spectrum_observers.csv`, cohorts `hop_4` and `hop_32`, mean across seeds |

## Check

```bash
python check_checkpoints.py curves                                  # seconds; no model is run
python check_checkpoints.py evaluate --seed 19501 --cohort hop_4    # about half a minute on a CPU
```

The first command compares the training curves stored in the eight checkpoints with every recorded
training point. The second rebuilds the registered inputs, evaluates both models on one panel and
compares the accuracies with the stored table. Other panels are `hop_8` to `hop_32` and
`unsupported_hop_4`, `_16` and `_32`; the longer ones take several minutes on a CPU.

## Train from scratch

```bash
python run_four_seed_study.py --output <directory>
```

This trains and evaluates both models for the four seed pairs and needs a GPU. NumPy and pandas are
required in addition to PyTorch (`requirements.lock.txt`).
