# ERGT · Evidence guide

> **Checkpoints and row-level outputs:** [download ERGT-reviewer-Final.zip](https://github.com/jalaljafari2009/ERGT-R1/releases/download/v1.0/ERGT-reviewer-Final.zip) (759 MB, [release v1.0](https://github.com/jalaljafari2009/ERGT-R1/releases/tag/v1.0)). Paths below that end in `checkpoint.pt`, `*.pt`, `rows.csv`, `rows.jsonl` or `*losses.jsonl` refer to that archive.

The [README](README.md) describes the package and lists the file behind each table and figure of the
manuscript. This guide starts from a question. Each row below names the table that answers it, the
result directory it is computed from, the population it counts (seeds, split, rows) and a command that
rebuilds or checks it. Paths are relative to the extracted `ERGT-reviewer/` folder. The tables in
`evidence/` are derived from the stored records; no table requires a GPU, and none runs a model.
[`evidence/A3_additional_controls.md`](evidence/A3_additional_controls.md) collects the additional A3
controls in one place, with numerators, denominators and sources; it is built from the evidence tables
by `evidence/controls_supplement.py`.

## Questions

| Question | Table | Result directory | Population | Check |
| --- | --- | --- | --- | --- |
| What was the unit of the original 32-hop statistics? | [T13](revision/results/study1_paired_statistics/T13_paired_statistics.csv), [paired rows](revision/results/study1_paired_statistics/paired_hop32.csv) | `revision/results/study1_paired_statistics/` | original study, four data seeds; 112 counterfactual pairs (224 examples) at 32 hops | row `hop_32`, `optimization_seed = aggregate`: 104 of 112 pairs correct only for ERGT, 0 only for the Transformer |
| Which training depths did the runs of the original study reach, and which field update did they use? | [training points](revision/results/study1_training_records/training_points.csv), [T12](revision/results/study1_training_records/T12_resource_disclosure.csv) | `revision/results/study1_training_records/` | original study, four seeds per model; 60 recorded Transformer training points | `python check_study1.py` inside that directory |
| Which models and records stand behind the original study? | [horizon](registered_study/results/T04_horizon_matrix.csv), [convergence](registered_study/results/T03_independent_convergence.csv), [rejection](registered_study/results/T06_unsupported_rejection.csv), [interventions](registered_study/results/T07_registered_mechanism_matrix.csv) | `registered_study/` | original study, four seed pairs, ERGT with neighbour transport and direct Transformer | `python check_checkpoints.py curves` inside that directory |
| Can a decision combine incompatible paths? | [E1](evidence/E1_decoders.csv), [worked example](evidence/E1_example.md) | `revision/results/p2_kernel_swap/kernel_identity/` and the other A3 run directories | every stored A3 row, both decision rules, on reference and on predicted events | example: B's cheapest path costs 38 but violates both thresholds; the valid path costs are 42 (A) and 44 (B) |
| Do the bilinear field probes, the projections or the soft question average decide anything? | [B4 counts](evidence/B4_counts.csv), [B4 reports](revision/results/probe_neutralization/), [E3](evidence/E3_question.csv) | `revision/results/probe_neutralization/`, `revision/results/hard_question_pooling/` | B4: eight frozen checkpoints × 192 `dev_short` rows. E3: same frozen weights, `dev_short` and `dev_long` | `python evidence/trace_diagnostics.py --check`; `python evidence/rebuild_tables.py --check` |
| Which parts of the graph does the A3 decision use? | [A3 error sources](evidence/A3_error_sources.csv), [E2](evidence/E2_A3.csv) (`graph interventions`), [E9](evidence/E9_decision_path.md), [E10 setting errors](evidence/E10_setting_errors.csv) | `revision/results/p5_supplementary/graph_interventions/`, `revision/results/decision_path/`, `revision/results/ergt_settings/retrain_no_closure/` | frozen interventions: four seeds, `dev_short`, `dev_long`. Gate rescue: 32-hop `dev_long`, 768 inputs. Retraining without the multiscale links: new models, four seeds, `dev_short`, `dev_long` | `python evidence/decision_path_summary.py --check` |
| What transfers to controlled English, and which reader uses the edge weights? | [E5](evidence/E5_NT3.csv), [NT3 geometry](evidence/NT3_geometry.csv) | `natural_text_nt3/results/final/` | T1, four seeds per model; long stories (5–10 and 12 relations): 6,240 = 4 × 1,560; all lengths: 9,120 = 4 × 2,280 | select `seed = pooled` and the band; `graph_correct` is exact graph recovery, `correct` is answer accuracy |
| Do a selective state-space model and longer training change the baseline result? | [E4](evidence/E4_baselines.csv), [selection](evidence/E4_selection.md), [tuning](evidence/E4_comparator_tuning.csv) | `revision/results/comparators/`, `revision/results/p3d_baseline_capacity/extended/` | Mamba-style S1 and both S3 configurations (t1: Arm A selection, t6: Arm B selection), four seeds, six splits. Extended S3 baselines: four seeds, train, `dev_short`, `dev_long` | `python verify.py tables --check` |
| How does a learned reasoner on the correct graph compare, overall and at 32 hops? | [E4 graph reference](evidence/E4_graph_reference.csv) | `revision/results/comparators/graph_t6/` | four seeds, six splits; 32-hop subset: 512 supported rows per split | `test_id`: 1,819/2,048 overall, 411/512 at 32 hops (ERGT: 2,045/2,048 and 510/512 in [E2](evidence/E2_A3.csv)) |
| Are the results artefacts of settings or decision thresholds? | [E10 setting errors](evidence/E10_setting_errors.csv), [E2](evidence/E2_A3.csv) (`retrained setting`), [E10 thresholds](evidence/E10_thresholds.csv) | `revision/results/ergt_settings/`, `revision/results/decision_thresholds/` | settings: new models, four seeds, `dev_short` and `dev_long` only. Thresholds: frozen ERGT, four seeds, 768 `dev_short` and 1,536 `dev_long` rows, both decision rules | every row is compared with the same row under the default threshold |
| What does a forward pass cost? | [E7 forward](evidence/E7_forward_only.csv), [E7 scaling](evidence/E7_scaling.csv) | `revision/results/p5_supplementary/timing/`, `revision/results/p6_world_design/`, `revision/results/scaling/` | per device; actual token counts; peak memory on GPU | A100, T4, L4 and CPU are separate series and are never pooled |
| Can ERGT learn from the answer alone, and what do its abstentions mean? | [E10 training probes](evidence/E10_training_probes.csv), [E2](evidence/E2_A3.csv) (`answer_only`), [E6](evidence/E6_rejection.csv) | `revision/results/ergt_settings/answer_only/`, `natural_text_nt3/results/final/` | four seeds; `dev_short` 512 and `dev_long` 1,024 supported rows; NT3 T4 and `dev_t4` for rejection | answer-only: 0/512 and 0/1,024, all abstentions, no false accepts |
| Did the baselines fit, and how were they selected? | `RESULTS_TABLES.md` (training fit), [E4](evidence/E4_baselines.csv), [selection](evidence/E4_selection.md), [learning curves](evidence/E4_learning_curves.svg) ([data](evidence/E4_learning_curves.csv), [coverage](evidence/E4_learning_curve_coverage.csv)) | `revision/results/p3_baselines/` (`SELECTION.json`), `revision/results/p3d_baseline_capacity/train_fit/`, `revision/results/comparators/SELECTION.json` | selection: seed 21101, 192 `dev_short` rows, eight settings per family; final: four seeds | training fit, `dev_short` and test are reported separately |
| Which run produced which checkpoint, on which device? | [E8](evidence/E8_provenance.md), [checkpoints](evidence/E8_checkpoints.csv), [inventory](evidence/E8_inventory.csv) | every `run.json` | 116 A3 and 24 NT3 checkpoints | `sha256sum -c SHA256SUMS` |

## Read the variants consistently

| Name in the manuscript | A3 run directory under `revision/results` | `verify.py` key | NT3 model key |
| --- | --- | --- | --- |
| ERGT | `p2_kernel_swap/kernel_identity` | `ergt` | `ergt_identity` |
| ERGT + neighbour transport | `p1_action_recipe/r1_cosine_tail` | `ergt_nt` | `ergt` |
| ERGT without edge features in the reader | not used | — | `ergt_identity_noedge` |

The run directories above are unambiguous; the internal variant string `ergt` in the A3 training code
selects the neighbour version.

**Transport.** Both models compute the same geometric chain: tokens → ψ → pair observables → eight
connection laws and the Φ gate → edge weights with memory → sparsity → length −log w → cone and action.
In ERGT, each position receives its own projected value in the field update. The optional neighbour
variant also aggregates projected values over admissible links, with weights determined by traversal
costs, `softmax(−action / temperature)`. In neither model is a value weighted by a query–key score.
Both models still compute pairwise observables (among them a normalised bilinear similarity, which is
measured and never used to mix values), and the question readout forms learned averages over the token
positions of each question role ([E3](evidence/E3_question.csv) replaces them with a hard choice). The A3
intervention `no_transport` sets event transmission to one; it is distinct from the field update above.

## Units

- **A3.** Each seed has its own data, tokenizer and model; the seeds are 21101, 22307, 23509 and 24733.
  Per seed: `dev_short` 128 supported + 64 unsupported rows (4 and 8 hops); `dev_long` 256 + 128 (16 and
  32 hops); each test panel 512 + 256 (4, 8, 16 and 32 hops). ID is the two-corridor family; OOD adds
  branches that form directed acyclic graphs. The fresh panels reuse these generators with new draws.
  The hop label is the corridor length; a bypass may change the actual path length.
- **Use of the splits.** `dev_short` is used for tuning and selection, `dev_long` for monitoring only.
  The retrained settings and the threshold changes were evaluated on the development splits only.
- **Percentages.** In E2–E4 the pooled percentage is correct supported answers divided by supported
  rows. An abstention on a supported row is an error and is reported separately from wrong answers.
  False accepts on unsupported rows have their own denominator. Only E3 and the selection tables add
  correct rejections (`correct_all`). A split without 32-hop rows has `h32_n = 0`. The seed SD is the
  sample SD of seed-level rates in percentage points; a blank SD means one run.
- **Decision rules.** The original study used the original decision rule, and its numbers are
  reported with it. A3 and NT3 numbers use the single-path rule. Both rules are stored for every A3 row,
  so they can be compared on the same rows ([E1](evidence/E1_decoders.csv)).
- **The A3 support cue.** In A3 the token `action_11` separates supported from unsupported rows. The cue
  cannot identify the correct candidate on a supported row. Rejection of unsupported A3 rows is
  therefore weak evidence of general failure detection. Stronger evidence is the edit experiment of
  [E9](evidence/E9_decision_path.md), where the answer follows a changed fact, and the NT3 panel T4
  ([E6](evidence/E6_rejection.csv)), where a link is removed from a story.
- **NT3** adapts the CLUTRR kinship setting. Training includes pair labels; names are marked; person and
  gender information is available; type composition is derived from training proofs. T1 uses generated
  stories with held-out phrasing, T2 familiar phrasing, T3 adds distractors, T4 removes a link and T5
  shuffles sentences. Each panel is shared across model seeds. The NT3 decision uses typed derivation
  length; A3 tracks action and resources.
- **Frozen interventions and retraining.** A frozen intervention changes one component of a trained
  model at evaluation (`p5_supplementary/graph_interventions/`, `decision_path/`, `decision_thresholds/`,
  `probe_neutralization/`, `hard_question_pooling/`). A retrained setting is a new model trained with the
  component changed (`ergt_settings/`). `retrain_no_closure` removes the multiscale links and their weight
  floor in every forward pass and keeps the closure iterations. `gamma0` sets the gain of the
  symbol-code term in the initial field to zero and keeps exact symbol matching between positions.

## Cross-checks

These totals can be recomputed from the stored records; the commands below compare them with the
distributed tables.

| Quantity | Value | Where |
| --- | --- | --- |
| Extended S3 baselines, 57,600 updates (8× the selected ALiBi budget of 7,200; 32× the selected LRU budget of 1,800), correct supported answers over four seeds, train / `dev_short` / `dev_long` | ALiBi Arm A 626/1,024, 257/512, 504/1,024; Arm B 899/1,024, 37/512, 119/1,024. LRU Arm A 1,014/1,024, 260/512, 499/1,024; Arm B 1,023/1,024, 30/512, 165/1,024 | [E4](evidence/E4_baselines.csv) |
| Answer-only ERGT | `dev_short` 0/512, `dev_long` 0/1,024; every supported row an abstention, no false accept; teacher weight 0 at every logged step; final training probes: answer accuracy 0 and abstention rate 1 on supported probe rows | [E2](evidence/E2_A3.csv), [E10 probes](evidence/E10_training_probes.csv) |
| ERGT retrained without the multiscale links, `dev_long` | 32 hops: 138/512 (29, 4, 3 and 102 of 128). Each of the 491 supported failures at 16 and 32 hops has at least one reference event rejected by the reachability gate; in 445 of them the source, both candidates, the question boundary and every scored event edge were read correctly | [E10 setting errors](evidence/E10_setting_errors.csv) |
| Decision thresholds | 8 changed thresholds × 2 decision rules: 0 decisions changed in 768 `dev_short` rows and 0 in 1,536 `dev_long` rows; the default setting reproduces every stored decision | [E10 thresholds](evidence/E10_thresholds.csv) |

## Reconstructing counts

With Python 3.11 or later, run in the extracted `ERGT-reviewer/` directory. The three evidence programs
use only the standard library. Without `--check` they write to `verify_out/evidence/`; with `--check`
they write nothing and compare the rebuilt tables with the distributed ones.

```sh
python evidence/rebuild_tables.py --check        # E1–E8, E10 and the learning curves
python evidence/trace_diagnostics.py --check     # A3_error_sources, NT3_geometry, B4_counts
python evidence/decision_path_summary.py --check # the four E9 tables
python evidence/controls_supplement.py --check   # A3_additional_controls.md from the evidence tables
python verify.py tables --check                  # RESULTS_TABLES.md
python verify.py coverage                        # models and the splits with stored evaluations
```

`rebuild_tables.py` reads every stored `metrics.json`, `rows` file, loss log, probe history, timing
record and run record. It fails if a declared evaluation is missing. The comparator tuning runs enter
only `E4_comparator_tuning.csv`. The legacy training-fit folder of the extended baselines is checked to
be identical to the copy in the run directory and counted once. `trace_diagnostics.py` checks that the
T1 stories match across runs and that the graph-recovery flag agrees with the three edge-error counts.
T13 is the original statistical summary and is supplied as recorded.

Learning curves use the stored step logs (60 consecutive blocks per trace, grey per seed, blue mean).
The ALiBi S1 log of seed 22307 is absent, so that panel shows three of four seeds; its final evaluation
is present. The coverage file lists every trace.

The [README](README.md) describes re-evaluating checkpoints (`verify.py rerun`) and training from
scratch. Use a fresh working copy for those procedures.

## Reading the historical reports

1. In E3 the hard-choice comparison is counted a single time for each model, split and seed. "Rows changed" in older
   summaries can reflect either decision rule or an edge diagnostic; it is not a count of answer flips.
   Hard selection takes the highest role probability among valid tokens, at evaluation only.
2. In E4 the selected A3 recipes are `alibi_S1_t1`, `alibi_S3_t5`, `lru_S1_t1` and `lru_S3_t2`. Other
   training-fit entries are diagnostics. The suffix `x8` of the extended folders is an identifier.
3. For NT3 T4 and `dev_t4`, use E6 and the raw status column. The historical generic field
   `wrong = n − correct − abstain` subtracts correct abstentions twice on unanswerable rows; E6 uses
   false accepts = n − correct abstentions. For direct answer heads, confidence thresholds are
   calibrated on `dev_t1` and `dev_t4`; the calibrated results are in the T4 section of
   `natural_text_nt3/results/SUMMARY.md`.
4. Run records take precedence over generic hardware descriptions. Use `E8_checkpoints.csv` for the
   device, parameter count and update budget. All original evaluation rows are retained, including
   adverse results. The labels "eligible" and "complete" in run records do not certify a common
   convergence threshold.
5. The neighbour randomisation count uses the paired `graph_interventions` files (360 correct);
   a separate evaluation in the original run folder reports 355. Each has its own source path and they
   are never pooled.
6. E9 uses the four ERGT readers on `dev_short` and the 32-hop subset of `dev_long` (1,536 inputs); the
   mesh intervention repeats the same 768 32-hop inputs (2,304 evaluations). The threshold check of E10
   is a different population (`dev_short` and all of `dev_long`) with the same total of 2,304 rows.
