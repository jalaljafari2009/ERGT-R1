# Paired statistics of the registered study (32-hop comparison)

These are the statistics tables behind Section 4.2 and Table 10 of the manuscript
(ERGT against the direct Transformer, four seeds, hops 4 to 32).

`T13_paired_statistics.csv` has one row per (hop cohort, data seed) and one
aggregate row per cohort. `paired_hop32.csv` is the aggregate hop-32 row.

| Column | Meaning |
| --- | --- |
| `statistical_unit_is_counterfactual_pair` | 1 in every row: the test and the interval are computed on counterfactual pairs |
| `paired_counterfactual_clusters` | 28 pairs per seed, 112 in the aggregate |
| `paired_examples` | 56 examples per seed, 224 in the aggregate |
| `mcnemar_native_only_correct`, `mcnemar_transformer_only_correct` | discordant **pair** counts (aggregate hop 32: 104 and 0) |
| `mcnemar_exact_pvalue` | two-sided exact test on those counts (aggregate hop 32: 9.86e-32) |
| `bootstrap_ci_low`, `bootstrap_ci_high` | hierarchical bootstrap over data seeds, pairs kept intact (aggregate hop 32: [0.375, 0.500]) |

Consistency with the reported accuracies: 0.955357 and 0.500000 over 224 examples
give 214 and 112 correct examples, whose discordant counts must differ by 102; the
per-seed pair exactness 0.964, 1.000, 1.000 and 0.750 over 28 pairs gives
27 + 28 + 28 + 21 = 104 fully correct ERGT pairs. The counts 104 and 0 are pair
counts, and 2 x (1/2)^104 = 9.86e-32. The submitted text called them examples; the
revised text reports both levels.
