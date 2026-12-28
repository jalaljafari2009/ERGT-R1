# ERGT: code, data, checkpoints and results

This package accompanies the manuscript *ERGT: Attention-Free Native Geodesic Transport for Long-Horizon
Relational Reasoning*.
The manuscript is available through the journal's editorial system and is not part of this package.
It holds the code, the data, the run records and the result tables behind the reported results.

> **All checkpoints and row-level outputs:** [download ERGT-reviewer-Final.zip](https://github.com/jalaljafari2009/ERGT-R1/releases/download/v1.0/ERGT-reviewer-Final.zip)
> (759 MB). The archive has the same folders as this repository and adds the files `*.pt`, `rows.csv`,
> `rows.jsonl`, `*losses.jsonl` and `anchors.csv`. See [what runs where](#checkpoints-and-full-outputs).

ERGT reads facts from a token sequence, builds a graph from them and answers by searching for one
feasible path. The package lets you check the two central results of the manuscript:

- **Long-horizon reasoning.** Trained on paths of 2 to 8 hops, ERGT solves 510 of 512 supported problems
  at 32 base hops on fresh corridors and 492 of 512 on fresh branching graphs (Table 13).
- **Traceable decisions.** A second solver recovers both candidate costs and the decision in all 2,304
  replays, and the answer follows all 485 fact edits that change the correct response (Table 18).

**On this page:** [contents](#what-is-in-the-package) ·
[tables and figures](#where-each-table-and-figure-comes-from) · [how to use it](#how-to-use-the-package) ·
[model names](#model-names) · [A3 data](#the-a3-benchmark) · [models and outputs](#models-and-outputs) ·
[NT3](#natural-text-study-natural_text_nt3) · [requirements](#requirements)

## What is in the package

The manuscript reports three studies. Each has its own place here.

| Study | Manuscript | Folder | What you find there |
| --- | --- | --- | --- |
| **Registered long-horizon study**: ERGT with neighbour transport against a direct Transformer, 4 to 32 hops | Sections 3.1–3.4, 4.1–4.4 | [`registered_study/`](registered_study/README.md) | code, inputs, final checkpoints of both models for four seed pairs, result tables T01 to T13 |
| **A3, resource-constrained path selection**: ERGT, its variants and all baselines | Sections 3.5–3.7, 4.1.1, 4.2.1–4.2.2, 4.3.1–4.3.4, 4.5 | `revision/`, `review_controls/`, `ergt_runtime/` | `revision/results/`: checkpoints, run records and evaluations; `revision/common/`: training and evaluation code; `review_controls/`: data generator, data and solver; `ergt_runtime/`: the ERGT model |
| **NT3, kinship stories in controlled English** | Sections 3.8–3.9, 4.2.3, 4.3.5–4.3.6 | `natural_text_nt3/` | code, stories, checkpoints and results |

The remaining files serve all three studies.

| Path | Content |
| --- | --- |
| [`00_READ_FIRST.md`](00_READ_FIRST.md) | evidence guide: each question with its table, result folder, seeds, split, number of rows and checking command |
| `evidence/` | compact tables (CSV) computed from the stored results, and the scripts that rebuild them |
| [`RESULTS_TABLES.md`](RESULTS_TABLES.md) | all A3 results in one file: every model, split and intervention |
| `verify.py` | rebuilds the tables, evaluates a checkpoint again, prints the training commands |
| `notebooks/` | two Colab notebooks: evaluation of the checkpoints, and training from scratch |
| `configs/` | learning rate and batch size of ERGT training; every other setting is in the `run.json` of each run |
| `SHA256SUMS`, `requirements.txt` | hash of every file; Python requirements |
| [`LICENSES.md`](LICENSES.md) | licence of the package, and sources and licences of CLUTRR and GloVe |

Inside `ergt_runtime/ergt_reviewer/`, `physics_core.py` builds the geometry and `native_solver.py` reads the
events and closes the token graph. In `review_controls/`, `a3_decision_rules.py` and
`constrained_replica.py` hold the single-path search. In `revision/common/`, `kernels.py` defines the field
updates, `r2_models.py` the Mamba-style model and the graph network, `r2_jobs.py` their training and
evaluation, and `r2_scaling.py` the cost measurements.

## Where each table and figure comes from

Tables 1–4 and 26 are descriptive. For all others, open the file in the second column. The files in
`evidence/` give the counts per model and split; the `*_by_seed.csv` files give them for each seed.

| Manuscript | File | Rows to select |
| --- | --- | --- |
| Figures 1–4 (worked example), Figure 6 | [`evidence/E1_example.md`](evidence/E1_example.md) | the second `test_id` example of seed 21101, with its four paths |
| Table 5 (A3 data) | `review_controls/a3_seeds/`, `revision/data/a3_fresh/` | one folder per seed |
| Table 6 (selected settings) | [`evidence/E4_selection.md`](evidence/E4_selection.md) | all eight trials of each family |
| Table 7 (NT3 panels) | `natural_text_nt3/data/nt3/panels/` | `t1.csv` to `t5.csv` |
| Table 8 | `registered_study/results/T03_independent_convergence.csv` | freeze step in `T02_checkpoint_and_exposure_audit.csv` |
| Table 9 (training length) | [`evidence/E4_baselines.csv`](evidence/E4_baselines.csv) | splits `train` and `dev_short`; `x8` marks the extended runs |
| Table 10 | `registered_study/results/T13_paired_statistics.csv` | |
| Figure 5 | `registered_study/results/T04_horizon_matrix.csv` | |
| Table 11 (decision rules) | [`evidence/E1_decoders.csv`](evidence/E1_decoders.csv) | sum over the four seeds; gained and lost answers compare `pred_original` with `pred_single_path` in each `rows.csv` |
| Table 12 (main comparison) | [`evidence/E2_A3.csv`](evidence/E2_A3.csv), [`evidence/E4_baselines.csv`](evidence/E4_baselines.csv) | intervention `full`; ERGT is `kernel_identity`, the neighbour variant `r1_cosine_tail` |
| Supplied-graph network, Section 4.2.2 | [`evidence/E4_graph_reference.csv`](evidence/E4_graph_reference.csv) | |
| Table 13 (ERGT by panel) | [`evidence/E2_A3.csv`](evidence/E2_A3.csv) | `kernel_identity`, intervention `full` |
| Tables 14 and 21 (NT3) | [`evidence/E5_NT3.csv`](evidence/E5_NT3.csv), [`evidence/E6_rejection.csv`](evidence/E6_rejection.csv) | exact graphs in `NT3_geometry.csv`; T4 for the direct Transformers and the joint score in `natural_text_nt3/results/SUMMARY.md` |
| Table 15 | `registered_study/results/T06_unsupported_rejection.csv` | |
| Table 16 | `registered_study/results/T07_registered_mechanism_matrix.csv` | panel `heldout_final` |
| Table 17, Figure 7 (interventions) | [`evidence/A3_error_sources.csv`](evidence/A3_error_sources.csv) | split `dev_long`, seed `pooled` |
| Table 18, replay (Section 4.3.2) | [`evidence/E9_fact_edits.csv`](evidence/E9_fact_edits.csv), [`evidence/E9_decision_replay.csv`](evidence/E9_decision_replay.csv) | explained in [`E9_decision_path.md`](evidence/E9_decision_path.md) |
| Retraining without a component, Sections 4.3.2 and 4.3.4 | [`evidence/E10_setting_errors.csv`](evidence/E10_setting_errors.csv), [`evidence/E2_A3.csv`](evidence/E2_A3.csv) | source group `retrained setting` |
| Decision thresholds, Section 4.3.2 | [`evidence/E10_thresholds.csv`](evidence/E10_thresholds.csv) | |
| Question readout, Section 4.3.3 | [`evidence/E3_question.csv`](evidence/E3_question.csv), [`evidence/B4_counts.csv`](evidence/B4_counts.csv) | |
| Tables 19 and 20 (field updates, world designs) | [`evidence/E2_A3.csv`](evidence/E2_A3.csv) | models `kernel_*`, `r1_cosine_tail` and `world_*`, intervention `full` |
| Table 22 (NT3 edge weights) | [`evidence/NT3_geometry.csv`](evidence/NT3_geometry.csv) | band `all`, seed `pooled` |
| Table 23 | `registered_study/results/T11_curvature_and_spectrum_observers.csv` | cohorts `hop_4` and `hop_32` |
| Table 24 (forward time) | [`evidence/E7_forward_only.csv`](evidence/E7_forward_only.csv) | device A100; `no_transport` is ERGT, `transport` the neighbour variant |
| L4 timings, Section 4.5 | [`evidence/E7_scaling.csv`](evidence/E7_scaling.csv) | |
| Table 25 (settings) | `run.json` in each run folder, `natural_text_nt3/config/TUNING_NT3.json` | |

## How to use the package

| If you want to | Do this | Needs |
| --- | --- | --- |
| look up a number of the manuscript | open the file named in the table above | nothing to install |
| check that the tables follow from the stored results | run the `--check` commands below | Python, a few minutes |
| see a trained model decide again | `python verify.py rerun --model ergt --seed 21101 --split dev_short --limit 16` | Python and PyTorch, CPU |
| follow one decision from facts to answer | read `evidence/E1_example.md`, then run `python -m revision.common.decision_path rows --seed 21101 --split dev_short --limit 16 --out verify_out/decision_path` | Python and PyTorch, CPU |
| evaluate every A3 checkpoint again | `notebooks/ERGT_quick_verify.ipynb` | GPU |
| train the models from scratch | `notebooks/ERGT_full_reproduction.ipynb`, or the commands printed by `python verify.py commands` | GPU |
| check the registered study | `python check_checkpoints.py curves` inside `registered_study/` | Python and PyTorch, CPU |

Run all commands from this folder unless a row says otherwise. New evaluations go to `verify_out/`.
Keep `--check` in the table commands: they then compare with the stored tables and write nothing.

## Checkpoints and full outputs

**All checkpoints are available:** [download ERGT-reviewer-Final.zip](https://github.com/jalaljafari2009/ERGT-R1/releases/download/v1.0/ERGT-reviewer-Final.zip)
(759 MB, [release v1.0](https://github.com/jalaljafari2009/ERGT-R1/releases/tag/v1.0)).

The archive holds the final checkpoints of all three studies (registered long-horizon study, A3 and
controlled-English kinship) and the row-level outputs (`rows.csv`, `rows.jsonl`, `*losses.jsonl`,
`anchors.csv`), together with everything in this repository, in the same folder layout. Extract it and
run any command of this guide inside the extracted `ERGT-reviewer/` folder. The files are provided as a
release because of their size; this repository holds the code, the data, the summary
records (`metrics.json`, `run.json`) and the derived tables.

| Check | Where to run it |
| --- | --- |
| `python verify.py tables --check`, `coverage`, `commands` | this repository or the full archive |
| `python evidence/controls_supplement.py --check` | this repository or the full archive |
| `python -m revision.common.kernels`, `python -m revision.common.fresh_splits verify` | this repository or the full archive |
| `python -m revision.common.decision_path summary` | this repository or the full archive |
| `python check_study1.py` in `revision/results/study1_training_records/` | this repository or the full archive |
| training from scratch (`python verify.py commands` prints every command) | this repository or the full archive |
| `evidence/rebuild_tables.py`, `trace_diagnostics.py`, `decision_path_summary.py` with `--check` | full archive (reads the row-level outputs) |
| `python -m ergt_text.evaluate summary` in `natural_text_nt3/` | full archive (reads the row-level outputs) |
| `python verify.py rerun`, `rerun-all`, `python -m revision.common.decision_path rows` | full archive (loads the checkpoints) |
| `python check_checkpoints.py` in `registered_study/` | full archive (loads the checkpoints) |

## Model names

| Name in the manuscript | Folder | Transport of information over the graph |
| --- | --- | --- |
| **ERGT** | `revision/results/p2_kernel_swap/kernel_identity` | each position receives its own projected value in the field update |
| **ERGT + neighbour transport** | `revision/results/p1_action_recipe/r1_cosine_tail` | also aggregates projected values over admissible links, with weights `softmax(-action / temperature)` determined by traversal costs |

In both models, the whole geometric chain is computed: tokens → ψ → pair observables →
eight connection laws and the Φ gate → edge weights with memory → sparsity → length
−log w → cone and action. The two models differ only in the transport statement
(`revision/common/kernels.py`; `ergt_runtime/ergt_reviewer/physics_core.py`, the
`transport` step of `forward`). Neither model has query–key–value attention: no value is
weighted by a query–key score. Both models still compute pairwise observables, and the
question readout uses learned role averages; these are listed in `00_READ_FIRST.md`.

## Quick check (CPU, a few minutes)

```bash
pip install -r requirements.txt
python verify.py tables --check                                    # RESULTS_TABLES.md equals the stored outputs
python evidence/rebuild_tables.py --check                          # evidence tables equal the stored records
python evidence/trace_diagnostics.py --check
python evidence/decision_path_summary.py --check
python evidence/controls_supplement.py --check
python verify.py coverage                                          # every model and the splits it was evaluated on
python verify.py rerun --model ergt --seed 21101 --split dev_short --limit 16
python verify.py rerun --model graph --seed 21101 --split dev_short --limit 16  # also mamba_s1, mamba_s3_a, mamba_s3_b, setting:<name>
python -m revision.common.kernels                                  # kernel variants equal the base model where they should
python -m revision.common.decision_path summary                    # decision path tables from the stored rows
python -m revision.common.decision_path rows --seed 21101 --split dev_short --limit 16 --out verify_out/decision_path
```

`verify.py tables` pools every stored `metrics.json` over the four seeds and writes
`RESULTS_TABLES.md`: accuracy, lowest seed, abstentions, wrong answers, accuracy at
hops 4, 8, 16 and 32, and false accepts on unsupported rows, for every model, split
and intervention, the training fit of the selected baselines, and the cost series.
With `--check` it writes nothing and fails if a record is missing or a table differs.

`verify.py rerun` loads a checkpoint, evaluates it again and compares every
decision, row by row, with the stored rows. Without `--limit` the new and the stored
evaluation must contain the same set of unique row IDs. `--limit N` (dev_short only)
evaluates N rows at an even stride over the split and checks exactly that subset. A
split without a stored evaluation is reported as not applicable. Each run writes to
a new directory `verify_out/rerun/<model>/seed_<s>/<split>_<limit>_<time>/`;
`rerun-all` reports how many checks were planned, passed, failed, missing or not
applicable.

## Full check (GPU)

Open `notebooks/ERGT_quick_verify.ipynb` in Colab with a GPU. It evaluates every
final A3 checkpoint of ERGT, ERGT + neighbour transport and the four baselines on
`test_id` again and compares all decisions with the stored rows. Any other split can
be chosen (`dev_short`, `dev_long`, `test_id`, `test_ood`, `test_id_fresh`,
`test_ood_fresh`).

`notebooks/ERGT_full_reproduction.ipynb` trains the models from scratch with the
same commands (`python verify.py commands` prints them, from each `run.json`),
evaluates them, and rebuilds the tables. One ERGT training run takes about 1.5 hours
on a T4 GPU.

## The A3 benchmark

| Split | Hops | Rows per seed | Use |
| --- | --- | ---: | --- |
| `train` | 2, 4, 6, 8 | | training |
| `dev_short` | 4, 8 | 192 | model selection |
| `dev_long` | 16, 32 | 384 | development, long chains |
| `test_id` | 4, 8, 16, 32 | 768 | test |
| `test_ood` | 4, 8, 16, 32 | 768 | test, DAG structures not seen in training |
| `test_id_fresh`, `test_ood_fresh` | 4, 8, 16, 32 | 768 | two further test panels, same generator, new seeds |

Files: `review_controls/a3_seeds/seed_<s>/` (SHA-256 of every file in
`review_controls/MASTER_HASH.txt` and the manifests) and `revision/data/a3_fresh/`.
`python -m revision.common.fresh_splits verify` regenerates the fresh panels from
their seeds and compares them with the files.

Four seeds: 21101, 22307, 23509, 24733. Each seed has its own data, tokenizer and
model.

## Models and outputs

Every run directory `revision/results/<group>/<model>/seed_<s>/` holds
`checkpoint.pt`, `run.json` (settings, environment, checkpoint SHA-256),
`losses.jsonl` and `eval/<split>/<intervention>/{rows.csv, metrics.json}` (ERGT
family) or `eval/<split>/{rows.jsonl, metrics.json}` (baselines).

| Group | Models |
| --- | --- |
| `p2_kernel_swap` | `kernel_identity` (ERGT); controls with learned QK transport (`kernel_qk`) and fixed random transport (`kernel_random`) |
| `p1_action_recipe` | `r1_cosine_tail` (ERGT + neighbour transport) |
| `p5_supplementary` | graded neighbour transport, alpha = 0.25 and 0.5 (`kernel_mix25`, `kernel_mix50`); graph interventions on both ERGT models (`graph_interventions/`); compute time (`timing/`) |
| `p6_world_design` | world designs: one combined world, two combined worlds, one learned world, a distance-only control; compute time |
| `p3_baselines/final` | ALiBi Transformer and LRU, trained on the answer only (S1) or on the answer and the reading targets (S3) |
| `p3d_baseline_capacity/extended`, `train_fit` | the S3 baselines trained for 57,600 updates (8× the selected ALiBi budget of 7,200; 32× the selected LRU budget of 1,800; four seeds; train, dev_short, dev_long), and the fit of every baseline on its own training split |
| `comparators` | a Mamba-style selective state-space model (S1; S3 with setting t1, the Arm A selection, and t6, the Arm B selection) and, separately, a Bellman-Ford message-passing network given the parsed facts of each row (a reference with privileged input and its own decision rule); eight settings each (`tuning/`, `SELECTION.json`), four seeds, every split; see its `README.md` |
| `ergt_settings` | ERGT retrained with one setting changed (new models, development splits only): top-k 8 or 32; gain of the symbol-code term in the initial field set to 0 (exact symbol matching kept); answer labels only; multiscale links and their floor removed (closure iterations kept); edge memory or event back-reaction removed; τ 0.36 and 1.44 for ERGT + neighbour transport |
| `decision_thresholds` | the four ERGT models deciding again with eight changed decision thresholds, no retraining (dev_short, dev_long) |
| `scaling` | forward time and peak memory at batch 1 for nominal lengths 128 to 8,192 (actual 123 to 8,187 tokens; ERGT runs at 2,040 and is out of memory at 4,092 and 8,187 on the L4), and untrained ERGT widths 48 to 1,536 at 249 tokens (NVIDIA L4 and CPU); no accuracy is measured. The A100 timing in `p5_supplementary/timing/` is a separate device and is reported separately |
| `hard_question_pooling` | ERGT models with the soft question-role averages replaced by a hard choice at evaluation |
| `probe_neutralization` | ERGT models with the five bilinear endpoint probes set to zero at evaluation (dev_short); `python -m revision.common.probe_neutralization --out verify_out/probe_neutralization` reruns it |
| `decision_path` | ERGT: the decision replayed by a separately written solver from the printed facts, fact edits in the raw text, the action lattice, and the world reachability gate (dev_short and 32-hop dev_long); see its `README.md` |
| `study1_paired_statistics` | the paired statistics behind the 32-hop comparison of the registered study (Section 4.2 and Table 10 of the manuscript); the unit is the counterfactual pair (see its `README.md`) |
| `study1_training_records` | the training records of the registered study: training points of the four Transformer and four ERGT runs, resource table T12, configuration, code excerpts and `check_study1.py` (see its `README.md`) |

Baselines are read out in two ways: **Arm A**, the model's own answer, and **Arm B**,
the model's predicted reading targets passed to the same path-consistent solver ERGT
uses.

Decision rules of the ERGT family: `single_path` (path-consistent; used for every
reported A3 and NT3 number) and `original` (the rule of the original study, whose
numbers are reported with it). Both are stored for every A3 row, so the two rules can
be compared on the same rows (`evidence/E1_decoders.csv`). An abstention on a
supported row is an error; it is always reported separately from wrong answers.

Decision path: `python -m revision.common.decision_path` replays every decision of
ERGT from the list of facts it printed, with a separately written solver, and
changes single facts of the raw text to check that the answer follows them
(`revision/results/decision_path/README.md`).

Mechanism tables: `python -m revision.common.p5_mechanism` and
`python -m revision.common.p6_mechanism` classify every failed answer by which part
of the read was wrong (question boundary, event edge, source/candidate role, or
none of them).

## Natural-text study (`natural_text_nt3/`)

Kinship stories in the language of CLUTRR, 2 to 12 relations, with labels checked
against the text. Training stories have 2 to 4 relations.

| Path | Content |
| --- | --- |
| `ergt_text/` | data, story generator, models, training, evaluation |
| `data/nt3/` | corrected training and validation files, sentence-template pools, names |
| `data/nt3/panels/` | the evaluation panels `dev_t1`, `dev_t4`, `t1`–`t5` |
| `data/word_vectors/` | GloVe 6B 100d, the 50 000 most frequent words |
| `config/TUNING_NT3.json` | the chosen setting of every model |
| `results/final/<model>/seed_<s>/` | checkpoint, `run.json`, evaluations |
| `results/SUMMARY.md`, `results/VERDICTS_NT3.json` | result tables |

Models: `ergt_identity` (ERGT), `ergt` (ERGT + neighbour transport),
`ergt_identity_noedge` (ERGT whose pair reader does not see the edge weights),
`arm_b` (Transformer reader + the same solver), `arm_a_s1` and `arm_a_s3`
(Transformer end to end).

```bash
cd natural_text_nt3
python -m ergt_text.runtime                                    # kernel check
python -m ergt_text.evaluate summary                           # tables from the stored evaluations
python -m ergt_text.evaluate panels --out-root ../verify_out/nt3   # evaluate every checkpoint again (GPU)
python -m ergt_text.evaluate summary --results-root ../verify_out/nt3
python -m ergt_text.generator gate                             # panel generation check
```

The panels are generated from fixed seeds (`ergt_text/generator.py`); a panel file
that is removed is generated again, identically. Training from scratch:
`python -m ergt_text.run_all` (24 runs; section 4 of `notebooks/ERGT_full_reproduction.ipynb`).

## Requirements

Python 3.11 or later and PyTorch 2.4 or later; nothing else. The reported runs used
PyTorch 2.14 on NVIDIA T4, A100 and L4 GPUs (Colab; each `run.json` names the device). Evaluation runs on CPU; training needs a GPU
for practical run times.
