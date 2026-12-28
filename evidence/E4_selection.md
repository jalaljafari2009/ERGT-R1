# A3 baseline selection

> **Checkpoints and row-level outputs:** [download ERGT-reviewer-Final.zip](https://github.com/jalaljafari2009/ERGT-R1/releases/download/v1.0/ERGT-reviewer-Final.zip) (759 MB, [release v1.0](https://github.com/jalaljafari2009/ERGT-R1/releases/tag/v1.0)). Paths below that end in `checkpoint.pt`, `*.pt`, `rows.csv`, `rows.jsonl` or `*losses.jsonl` refer to that archive.

The two model families were tuned on the same 192 short development rows (seed 21101). Each run contributes 128 supported rows and 64 unsupported rows. The [selection record](../revision/results/p3_baselines/SELECTION.json) contains the eight settings and both readouts for each family.

## Ranking rule

Rank each family and readout separately by the total number of correct decisions. This total counts correct answers on supported rows and correct abstentions on unsupported rows. Break ties by the number of correct supported answers, then by the earlier trial.

**Arm A, direct answer.** All eight trials in each family gave 64 correct answers and 64 correct abstentions, for 128/192 overall. The last tie-break selected t1 for both families.

**Arm B, shared solver.** Each group of three columns gives correct supported answers, correct abstentions and their sum. Bold totals indicate the selected trial. The counts below follow exactly from the recorded rates and the two denominators.

| Trial | Learning rate | Width | Layers | Updates | ALiBi /128 | /64 | /192 | LRU /128 | /64 | /192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| t1 | 0.0003 | 64 | 2 | 1,800 | 21 | 48 | 69 | 5 | 56 | 61 |
| t2 | 0.001 | 64 | 2 | 1,800 | 13 | 58 | 71 | 15 | 54 | **69** |
| t3 | 0.0003 | 96 | 3 | 1,800 | 10 | 57 | 67 | 14 | 47 | 61 |
| t4 | 0.001 | 96 | 3 | 1,800 | 4 | 58 | 62 | 10 | 50 | 60 |
| t5 | 0.0003 | 64 | 2 | 7,200 | 14 | 59 | **73** | 10 | 46 | 56 |
| t6 | 0.001 | 64 | 2 | 7,200 | 8 | 57 | 65 | 11 | 51 | 62 |
| t7 | 0.0003 | 96 | 3 | 7,200 | 9 | 54 | 63 | 9 | 53 | 62 |
| t8 | 0.001 | 96 | 4 | 7,200 | 12 | 55 | 67 | 8 | 57 | 65 |

ALiBi t5 had seven fewer correct supported answers than t1 and eleven more correct abstentions. Its overall total was therefore 73/192 versus 69/192. The LRU selected t2 with 69/192. Arm B supported accuracy ranged from 4/128 to 21/128 across the 16 family–trial combinations.

## Final runs

The selected direct-answer settings are used for S1. The selected shared-solver settings are used for S3, which also has a direct readout. The S3 Arm A entries are that additional readout of the S3 checkpoints. The final comparisons use four seeds, including the tuning seed. Accuracy is reported on supported test rows, with false accepts reported separately in [E4](E4_baselines.csv). The long development split is reserved for monitoring.

The two extended S3 recipes (`alibi_S3_t5x8`, `lru_S3_t2x8`) keep the selected settings and train for 57,600 updates: 8 times the selected ALiBi budget of 7,200 and 32 times the selected LRU budget of 1,800. They have four seeds and are evaluated on train, `dev_short` and `dev_long` only. The fit of every selected recipe on its own training split is in [E4](E4_baselines.csv) under `training fit` and in `RESULTS_TABLES.md`.

## Further comparators: Mamba-style model and graph network

The same eight settings, ranking rule and tuning rows were used ([selection record](../revision/results/comparators/SELECTION.json); every trial in [E4_comparator_tuning.csv](E4_comparator_tuning.csv), whose 16 tuning checkpoints are not distributed). The two families are tuned separately.

**Mamba-style model, Arm A.** All eight trials gave 64 correct answers and 64 correct abstentions (128/192); the earlier-trial rule selected t1 (`mamba_S3_t1`).

**Mamba-style model, Arm B, and the graph network.** Correct supported answers (/128), correct abstentions (/64) and their sum (/192); bold totals are selected.

| Trial | Mamba B /128 | /64 | /192 | Graph /128 | /64 | /192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| t1 | 21 | 44 | 65 | 50 | 54 | 104 |
| t2 | 11 | 61 | 72 | 117 | 64 | 181 |
| t3 | 13 | 49 | 62 | 107 | 64 | 171 |
| t4 | 12 | 55 | 67 | 64 | 64 | 128 |
| t5 | 13 | 55 | 68 | 117 | 64 | 181 |
| t6 | 17 | 59 | **76** | 118 | 64 | **182** |
| t7 | 7 | 60 | 67 | 118 | 64 | 182 |
| t8 | 10 | 60 | 70 | 64 | 64 | 128 |

The graph network's t6 and t7 tie on both criteria; the earlier trial, t6, was selected. The S3 configuration selected for Arm A (`mamba_S3_t1`) and the one selected for Arm B (`mamba_S3_t6`) are both distributed with both readouts; tables mark the selected readout of each. The graph network reads the parsed facts of each row rather than the text and uses its own decision rule. It is reported as a reference with privileged input ([E4_graph_reference.csv](E4_graph_reference.csv)), not pooled with the sequence baselines.
