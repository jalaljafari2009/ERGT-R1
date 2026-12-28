# ERGT | Registered four-run study

> **Checkpoints and row-level outputs:** [download ERGT-reviewer-Final.zip](https://github.com/jalaljafari2009/ERGT-R1/releases/download/v1.0/ERGT-reviewer-Final.zip) (759 MB, [release v1.0](https://github.com/jalaljafari2009/ERGT-R1/releases/tag/v1.0)). Paths below that end in `checkpoint.pt`, `*.pt`, `rows.csv`, `rows.jsonl` or `*losses.jsonl` refer to that archive.

These records document the field update and the training depths behind the original comparison in Figure 5 and Table 10.. The later A3 and NT3 experiments have separate records elsewhere in this package.

## Check the runs

Run the following command from inside this folder using Python 3.11 or later.

    python check_study1.py

The check uses the standard library, reads the archived files and makes no changes. It compares all 60 Transformer records with the log excerpts, matches seed pairs and reconciles the final update counts with T12. The field update and split definitions can be inspected in the numbered source excerpts.

| Optimization seed | Data seed | Transformer records in warm-up | Last Transformer update | ERGT freeze update |
|---:|---:|---:|---:|---:|
| 17117 | 21101 | 15/15 | 1,400 | 700 |
| 18313 | 22307 | 15/15 | 1,400 | 700 |
| 19501 | 23509 | 15/15 | 1,400 | 1,000 |
| 20707 | 24733 | 15/15 | 1,400 | 1,000 |

The final checkpoints of these runs, their code and the other result tables are in registered_study/ at the top level of this package.

## What training did the models receive?

- The development manifest v8_1_selected_baseline_manifest.json defines a 1,400-update Transformer warm-up followed by stages up to two, four and eight hops. Its development scores refer to recipe selection.
- In excerpts/training_v9_excerpt.txt, lines 1987–1990 select only one-hop examples for warm-up. Every Transformer entry in training_points.csv records this stage and a stability streak of 0/2. The run logs are in excerpts/colab_log_transformer_lines.txt. T12_resource_disclosure.csv records 1,400 completed updates per run. No run entered the subsequent stages.
- The ERGT training pool included 28 supported pair groups at each depth from one to eight hops. See training_hop_pair_counts in ergt_training_configuration.json. T12 records the optimizer update selected for freezing. The two further checks increase steps_completed without changing the weights.
- Ordinary tuning and validation use id_hops = 1 for both models. See excerpts/suite_v9_excerpt.txt, lines 942–946. ERGT also has a separate readiness set at two to eight hops. Table 8 reports scores on the designated evaluation sets. The periodic id_accuracy values in training_points.csv are training diagnostics. This check verifies training exposure and checkpoint counters. It does not recompute the validation scores or test predictions.

## Which update produced the registered result?

In excerpts/physics_core_excerpt.txt, lines 582–586 normalize negative action scores over the token itself and its admissible neighbours. Lines 593–604 multiply these weights by projected values and average over active worlds. This is the neighbour-transport branch in Eqs. (11)–(12). The special intervention at lines 588–592 also disables program-admissible links. It differs from the local update used in the later A3 and NT3 comparisons.

The registered 32-hop result of 214/224 belongs to the neighbour variant with the original decision rule. The systems reached different training depths. The paired analysis is in revision/results/study1_paired_statistics/T13_paired_statistics.csv. The fresh A3 results for local ERGT appear separately in Table 13 of the manuscript.
