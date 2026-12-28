# A3 · additional controls

[Evidence index](../00_READ_FIRST.md)

Each count is correct supported answers over supported rows. Abstentions and wrong answers on
supported rows are given separately; false accepts are counted over the unsupported rows. Per-seed
cells are in seed order 21101, 22307, 23509, 24733. Every number is read from the tables named in
each section, which list the source file of every seed; `python evidence/rebuild_tables.py --check`
rebuilds them from the stored records. Development (`dev_short`, `dev_long`), test (`test_id`,
`test_ood`) and fresh test panels (`test_id_fresh`, `test_ood_fresh`) are kept apart, and settings
evaluated only on development splits have no test rows.

## 1. Mamba-style selective state-space model

Sources: [E4_baselines.csv](E4_baselines.csv), [E4_baselines_by_seed.csv](E4_baselines_by_seed.csv);
runs in `revision/results/comparators/mamba_*`; selection in [E4_selection.md](E4_selection.md).
S1 is trained on the answer only. S3 is trained on the answer and the reading targets; setting t1 is
the Arm A selection and t6 the Arm B selection. The readout not selected for a configuration is
listed for completeness and marked as such.

| Model | Read-out | Split | 21101 | 22307 | 23509 | 24733 | Pooled | Abstain | Wrong | False accepts | 32 hops |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1, t1 | Arm A (selected) | dev_short | 64/128 | 64/128 | 64/128 | 64/128 | 256/512 | 0 | 256 | 0/256 | — |
| S1, t1 | Arm A (selected) | dev_long | 128/256 | 128/256 | 128/256 | 128/256 | 512/1,024 | 0 | 512 | 0/512 | 256/512 |
| S1, t1 | Arm A (selected) | test_id | 256/512 | 256/512 | 256/512 | 256/512 | 1,024/2,048 | 0 | 1,024 | 0/1,024 | 256/512 |
| S1, t1 | Arm A (selected) | test_ood | 256/512 | 256/512 | 256/512 | 256/512 | 1,024/2,048 | 0 | 1,024 | 94/1,024 | 256/512 |
| S1, t1 | Arm A (selected) | test_id_fresh | 256/512 | 256/512 | 256/512 | 256/512 | 1,024/2,048 | 0 | 1,024 | 0/1,024 | 256/512 |
| S1, t1 | Arm A (selected) | test_ood_fresh | 256/512 | 256/512 | 256/512 | 256/512 | 1,024/2,048 | 0 | 1,024 | 89/1,024 | 256/512 |
| S3, t1 | Arm A (selected) | dev_short | 64/128 | 64/128 | 64/128 | 64/128 | 256/512 | 0 | 256 | 0/256 | — |
| S3, t1 | Arm A (selected) | dev_long | 128/256 | 128/256 | 128/256 | 128/256 | 512/1,024 | 0 | 512 | 0/512 | 256/512 |
| S3, t1 | Arm A (selected) | test_id | 256/512 | 257/512 | 257/512 | 256/512 | 1,026/2,048 | 0 | 1,022 | 0/1,024 | 256/512 |
| S3, t1 | Arm A (selected) | test_ood | 256/512 | 256/512 | 256/512 | 256/512 | 1,024/2,048 | 0 | 1,024 | 0/1,024 | 256/512 |
| S3, t1 | Arm A (selected) | test_id_fresh | 256/512 | 255/512 | 255/512 | 256/512 | 1,022/2,048 | 0 | 1,026 | 0/1,024 | 256/512 |
| S3, t1 | Arm A (selected) | test_ood_fresh | 256/512 | 255/512 | 256/512 | 256/512 | 1,023/2,048 | 0 | 1,025 | 0/1,024 | 256/512 |
| S3, t6 | Arm B (selected) | dev_short | 17/128 | 2/128 | 8/128 | 13/128 | 40/512 | 431 | 41 | 30/256 | — |
| S3, t6 | Arm B (selected) | dev_long | 42/256 | 32/256 | 42/256 | 53/256 | 169/1,024 | 683 | 172 | 130/512 | 103/512 |
| S3, t6 | Arm B (selected) | test_id | 64/512 | 66/512 | 57/512 | 60/512 | 247/2,048 | 1,559 | 242 | 137/1,024 | 91/512 |
| S3, t6 | Arm B (selected) | test_ood | 58/512 | 72/512 | 70/512 | 79/512 | 279/2,048 | 1,486 | 283 | 236/1,024 | 94/512 |
| S3, t6 | Arm B (selected) | test_id_fresh | 53/512 | 55/512 | 61/512 | 84/512 | 253/2,048 | 1,546 | 249 | 171/1,024 | 109/512 |
| S3, t6 | Arm B (selected) | test_ood_fresh | 57/512 | 77/512 | 63/512 | 82/512 | 279/2,048 | 1,488 | 281 | 219/1,024 | 104/512 |
| S3, t1 | Arm B (not selected) | dev_short | 21/128 | 23/128 | 22/128 | 11/128 | 77/512 | 357 | 78 | 55/256 | — |
| S3, t1 | Arm B (not selected) | dev_long | 35/256 | 38/256 | 45/256 | 15/256 | 133/1,024 | 753 | 138 | 87/512 | 55/512 |
| S3, t1 | Arm B (not selected) | test_id | 58/512 | 84/512 | 89/512 | 39/512 | 270/2,048 | 1,504 | 274 | 231/1,024 | 56/512 |
| S3, t1 | Arm B (not selected) | test_ood | 82/512 | 90/512 | 91/512 | 36/512 | 299/2,048 | 1,450 | 299 | 208/1,024 | 54/512 |
| S3, t1 | Arm B (not selected) | test_id_fresh | 80/512 | 82/512 | 81/512 | 29/512 | 272/2,048 | 1,505 | 271 | 201/1,024 | 71/512 |
| S3, t1 | Arm B (not selected) | test_ood_fresh | 72/512 | 80/512 | 97/512 | 34/512 | 283/2,048 | 1,471 | 294 | 222/1,024 | 67/512 |
| S3, t6 | Arm A (not selected) | dev_short | 64/128 | 64/128 | 65/128 | 64/128 | 257/512 | 0 | 255 | 0/256 | — |
| S3, t6 | Arm A (not selected) | dev_long | 128/256 | 128/256 | 128/256 | 128/256 | 512/1,024 | 0 | 512 | 0/512 | 256/512 |
| S3, t6 | Arm A (not selected) | test_id | 256/512 | 255/512 | 256/512 | 256/512 | 1,023/2,048 | 0 | 1,025 | 0/1,024 | 256/512 |
| S3, t6 | Arm A (not selected) | test_ood | 256/512 | 256/512 | 258/512 | 256/512 | 1,026/2,048 | 0 | 1,022 | 0/1,024 | 256/512 |
| S3, t6 | Arm A (not selected) | test_id_fresh | 256/512 | 256/512 | 256/512 | 256/512 | 1,024/2,048 | 0 | 1,024 | 0/1,024 | 256/512 |
| S3, t6 | Arm A (not selected) | test_ood_fresh | 256/512 | 256/512 | 256/512 | 256/512 | 1,024/2,048 | 0 | 1,024 | 0/1,024 | 256/512 |

## 2. Graph network on the parsed facts (reference with privileged input)

Sources: [E4_graph_reference.csv](E4_graph_reference.csv), [E4_graph_reference_by_seed.csv](E4_graph_reference_by_seed.csv);
runs in `revision/results/comparators/graph_t6/`. The network receives the facts of each row parsed
from the text and decides with its own rule (A, B or abstain); it does not read the text.

| Model | Read-out | Split | 21101 | 22307 | 23509 | 24733 | Pooled | Abstain | Wrong | False accepts | 32 hops |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Graph network, t6 | own rule | dev_short | 118/128 | 124/128 | 119/128 | 122/128 | 483/512 | 0 | 29 | 0/256 | — |
| Graph network, t6 | own rule | dev_long | 228/256 | 221/256 | 169/256 | 218/256 | 836/1,024 | 5 | 183 | 0/512 | 386/512 |
| Graph network, t6 | own rule | test_id | 475/512 | 463/512 | 415/512 | 466/512 | 1,819/2,048 | 12 | 217 | 0/1,024 | 411/512 |
| Graph network, t6 | own rule | test_ood | 416/512 | 342/512 | 374/512 | 332/512 | 1,464/2,048 | 68 | 516 | 0/1,024 | 380/512 |
| Graph network, t6 | own rule | test_id_fresh | 477/512 | 460/512 | 437/512 | 460/512 | 1,834/2,048 | 6 | 208 | 0/1,024 | 411/512 |
| Graph network, t6 | own rule | test_ood_fresh | 414/512 | 358/512 | 374/512 | 347/512 | 1,493/2,048 | 52 | 503 | 0/1,024 | 386/512 |

## 3. S3 baselines trained for 57,600 updates

Sources: [E4_baselines.csv](E4_baselines.csv), [E4_baselines_by_seed.csv](E4_baselines_by_seed.csv);
runs in `revision/results/p3d_baseline_capacity/extended/`. 57,600 updates are 8 times the selected
ALiBi budget of 7,200 and 32 times the selected LRU budget of 1,800; settings otherwise as selected.
`train` rows measure the fit on each seed's own training split (training fit, not evaluation).

| Model | Read-out | Split | 21101 | 22307 | 23509 | 24733 | Pooled | Abstain | Wrong | False accepts | 32 hops |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ALiBi S3, t5, 57,600 updates | Arm A | dev_short | 62/128 | 67/128 | 64/128 | 64/128 | 257/512 | 0 | 255 | 1/256 | — |
| ALiBi S3, t5, 57,600 updates | Arm A | dev_long | 128/256 | 120/256 | 128/256 | 128/256 | 504/1,024 | 0 | 520 | 0/512 | 252/512 |
| ALiBi S3, t5, 57,600 updates | Arm A | train | 128/256 | 242/256 | 128/256 | 128/256 | 626/1,024 | 0 | 398 | 0/512 | — |
| ALiBi S3, t5, 57,600 updates | Arm B | dev_short | 11/128 | 6/128 | 10/128 | 10/128 | 37/512 | 437 | 38 | 27/256 | — |
| ALiBi S3, t5, 57,600 updates | Arm B | dev_long | 26/256 | 32/256 | 31/256 | 30/256 | 119/1,024 | 787 | 118 | 71/512 | 64/512 |
| ALiBi S3, t5, 57,600 updates | Arm B | train | 224/256 | 227/256 | 222/256 | 226/256 | 899/1,024 | 51 | 74 | 22/512 | — |
| LRU S3, t2, 57,600 updates | Arm A | dev_short | 64/128 | 65/128 | 67/128 | 64/128 | 260/512 | 0 | 252 | 0/256 | — |
| LRU S3, t2, 57,600 updates | Arm A | dev_long | 127/256 | 124/256 | 124/256 | 124/256 | 499/1,024 | 0 | 525 | 0/512 | 256/512 |
| LRU S3, t2, 57,600 updates | Arm A | train | 254/256 | 253/256 | 254/256 | 253/256 | 1,014/1,024 | 0 | 10 | 0/512 | — |
| LRU S3, t2, 57,600 updates | Arm B | dev_short | 10/128 | 8/128 | 4/128 | 8/128 | 30/512 | 450 | 32 | 38/256 | — |
| LRU S3, t2, 57,600 updates | Arm B | dev_long | 35/256 | 47/256 | 44/256 | 39/256 | 165/1,024 | 695 | 164 | 132/512 | 109/512 |
| LRU S3, t2, 57,600 updates | Arm B | train | 256/256 | 256/256 | 256/256 | 255/256 | 1,023/1,024 | 1 | 0 | 0/512 | — |

## 4. ERGT retrained with one setting changed (development splits only)

Sources: [E2_A3.csv](E2_A3.csv), [E2_A3_by_seed.csv](E2_A3_by_seed.csv) (`retrained setting`);
runs in `revision/results/ergt_settings/`. Each setting is a new model trained with the named change
in every forward pass, evaluated on `dev_short` (tuning split) and `dev_long` (monitoring split). The
reference rows are the reported models on the same splits. Single-path rule.

| Setting | Split | 21101 | 22307 | 23509 | 24733 | Pooled | Abstain | Wrong | False accepts | 32 hops |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ERGT as reported (reference) | dev_short | 128/128 | 128/128 | 128/128 | 128/128 | 512/512 | 0 | 0 | 1/256 | — |
| ERGT as reported (reference) | dev_long | 253/256 | 256/256 | 256/256 | 256/256 | 1,021/1,024 | 0 | 3 | 4/512 | 509/512 |
| top-k 8 (reported 16) | dev_short | 128/128 | 128/128 | 128/128 | 128/128 | 512/512 | 0 | 0 | 0/256 | — |
| top-k 8 (reported 16) | dev_long | 256/256 | 256/256 | 256/256 | 240/256 | 1,008/1,024 | 7 | 9 | 13/512 | 512/512 |
| top-k 32 | dev_short | 128/128 | 128/128 | 128/128 | 128/128 | 512/512 | 0 | 0 | 0/256 | — |
| top-k 32 | dev_long | 256/256 | 256/256 | 256/256 | 256/256 | 1,024/1,024 | 0 | 0 | 2/512 | 512/512 |
| symbol-code gain 0 in the initial field | dev_short | 128/128 | 128/128 | 128/128 | 128/128 | 512/512 | 0 | 0 | 0/256 | — |
| symbol-code gain 0 in the initial field | dev_long | 255/256 | 255/256 | 254/256 | 256/256 | 1,020/1,024 | 1 | 3 | 5/512 | 508/512 |
| answer labels only | dev_short | 0/128 | 0/128 | 0/128 | 0/128 | 0/512 | 512 | 0 | 0/256 | — |
| answer labels only | dev_long | 0/256 | 0/256 | 0/256 | 0/256 | 0/1,024 | 1,024 | 0 | 0/512 | 0/512 |
| multiscale links and floor removed | dev_short | 128/128 | 126/128 | 128/128 | 128/128 | 510/512 | 1 | 1 | 2/256 | — |
| multiscale links and floor removed | dev_long | 157/256 | 60/256 | 90/256 | 226/256 | 533/1,024 | 418 | 73 | 29/512 | 138/512 |
| edge memory removed | dev_short | 128/128 | 128/128 | 128/128 | 128/128 | 512/512 | 0 | 0 | 0/256 | — |
| edge memory removed | dev_long | 246/256 | 256/256 | 256/256 | 256/256 | 1,014/1,024 | 8 | 2 | 6/512 | 512/512 |
| event back-reaction removed | dev_short | 128/128 | 128/128 | 128/128 | 128/128 | 512/512 | 0 | 0 | 0/256 | — |
| event back-reaction removed | dev_long | 241/256 | 256/256 | 256/256 | 256/256 | 1,009/1,024 | 10 | 5 | 6/512 | 497/512 |
| ERGT + neighbour transport as reported (reference) | dev_short | 128/128 | 128/128 | 128/128 | 128/128 | 512/512 | 0 | 0 | 2/256 | — |
| ERGT + neighbour transport as reported (reference) | dev_long | 252/256 | 240/256 | 256/256 | 216/256 | 964/1,024 | 44 | 16 | 27/512 | 460/512 |
| ERGT + neighbour transport, τ 0.36 (reported 0.72) | dev_short | 128/128 | 127/128 | 128/128 | 128/128 | 511/512 | 1 | 0 | 2/256 | — |
| ERGT + neighbour transport, τ 0.36 (reported 0.72) | dev_long | 242/256 | 239/256 | 256/256 | 194/256 | 931/1,024 | 79 | 14 | 18/512 | 434/512 |
| ERGT + neighbour transport, τ 1.44 | dev_short | 122/128 | 128/128 | 128/128 | 123/128 | 501/512 | 5 | 6 | 1/256 | — |
| ERGT + neighbour transport, τ 1.44 | dev_long | 139/256 | 234/256 | 254/256 | 174/256 | 801/1,024 | 181 | 42 | 23/512 | 379/512 |

**Where the failures come from.** Source: [E10_setting_errors.csv](E10_setting_errors.csv), from
the row files of each run. Supported failures (abstentions and wrong answers) by hop, pooled over
seeds: how many have at least one reference event rejected by the reachability gate, how many misread
the question boundary, and how many read the source, both candidates, the boundary and every scored
event edge correctly. Only settings and splits with failures are listed.

| Setting | Split | Hops | Failures | Abstain | Wrong | Reference event rejected | Boundary misread | Read correctly |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| topk8 | dev_long | 16 | 16 | 7 | 9 | 0 | 16 | 0 |
| gamma0 | dev_long | 32 | 4 | 1 | 3 | 0 | 4 | 0 |
| answer_only | dev_short | 4 | 256 | 256 | 0 | 0 | 172 | 0 |
| answer_only | dev_short | 8 | 256 | 256 | 0 | 0 | 180 | 0 |
| answer_only | dev_long | 16 | 512 | 512 | 0 | 0 | 332 | 0 |
| answer_only | dev_long | 32 | 512 | 512 | 0 | 0 | 368 | 0 |
| retrain_no_closure | dev_short | 8 | 2 | 1 | 1 | 2 | 0 | 2 |
| retrain_no_closure | dev_long | 16 | 117 | 78 | 39 | 117 | 0 | 117 |
| retrain_no_closure | dev_long | 32 | 374 | 340 | 34 | 374 | 0 | 328 |
| retrain_no_memory | dev_long | 16 | 10 | 8 | 2 | 0 | 10 | 0 |
| retrain_no_backreaction | dev_long | 32 | 15 | 10 | 5 | 0 | 15 | 0 |
| nt_tau036 | dev_short | 8 | 1 | 1 | 0 | 0 | 1 | 0 |
| nt_tau036 | dev_long | 16 | 15 | 9 | 6 | 0 | 15 | 0 |
| nt_tau036 | dev_long | 32 | 78 | 70 | 8 | 0 | 78 | 0 |
| nt_tau144 | dev_short | 4 | 4 | 2 | 2 | 0 | 4 | 0 |
| nt_tau144 | dev_short | 8 | 7 | 3 | 4 | 0 | 7 | 0 |
| nt_tau144 | dev_long | 16 | 90 | 70 | 20 | 0 | 90 | 0 |
| nt_tau144 | dev_long | 32 | 133 | 111 | 22 | 0 | 133 | 0 |

## 5. Answer-only training: probes at the last logged step

Source: [E10_training_probes.csv](E10_training_probes.csv), from each run's `probe_history.csv`. The
teacher weight of the answer-only runs is 0 at every logged update (read from `losses.jsonl`). Probe
cohorts have 64 rows each; `supported_bypass_0/1` are supported, `unsupported_mixed` is unsupported.

| Model | Seed | Step | Cohort | Event recall | Boundary accuracy | Answer accuracy | Abstention rate |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| answer_only | 21101 | 1800 | supported_bypass_0 | 0.256 | 0.328 | 0.000 | 1.000 |
| answer_only | 21101 | 1800 | supported_bypass_1 | 0.217 | 0.422 | 0.000 | 1.000 |
| answer_only | 21101 | 1800 | unsupported_mixed | 0.254 | 0.312 | 1.000 | 1.000 |
| answer_only | 22307 | 1800 | supported_bypass_0 | 0.000 | 0.281 | 0.000 | 1.000 |
| answer_only | 22307 | 1800 | supported_bypass_1 | 0.000 | 0.234 | 0.000 | 1.000 |
| answer_only | 22307 | 1800 | unsupported_mixed | 0.000 | 0.211 | 1.000 | 1.000 |
| answer_only | 23509 | 1800 | supported_bypass_0 | 0.000 | 0.375 | 0.000 | 1.000 |
| answer_only | 23509 | 1800 | supported_bypass_1 | 0.000 | 0.328 | 0.000 | 1.000 |
| answer_only | 23509 | 1800 | unsupported_mixed | 0.000 | 0.344 | 1.000 | 1.000 |
| answer_only | 24733 | 1800 | supported_bypass_0 | 0.000 | 0.297 | 0.000 | 1.000 |
| answer_only | 24733 | 1800 | supported_bypass_1 | 0.000 | 0.219 | 0.000 | 1.000 |
| answer_only | 24733 | 1800 | unsupported_mixed | 0.000 | 0.250 | 1.000 | 1.000 |
| ERGT (reference) | 21101 | 1800 | supported_bypass_0 | 1.000 | 1.000 | 1.000 | 0.000 |
| ERGT (reference) | 21101 | 1800 | supported_bypass_1 | 1.000 | 1.000 | 0.484 | 0.000 |
| ERGT (reference) | 21101 | 1800 | unsupported_mixed | 1.000 | 1.000 | 1.000 | 1.000 |
| ERGT (reference) | 22307 | 1800 | supported_bypass_0 | 1.000 | 1.000 | 1.000 | 0.000 |
| ERGT (reference) | 22307 | 1800 | supported_bypass_1 | 1.000 | 1.000 | 0.453 | 0.000 |
| ERGT (reference) | 22307 | 1800 | unsupported_mixed | 1.000 | 1.000 | 1.000 | 1.000 |
| ERGT (reference) | 23509 | 1800 | supported_bypass_0 | 1.000 | 1.000 | 1.000 | 0.000 |
| ERGT (reference) | 23509 | 1800 | supported_bypass_1 | 1.000 | 1.000 | 0.438 | 0.000 |
| ERGT (reference) | 23509 | 1800 | unsupported_mixed | 1.000 | 1.000 | 1.000 | 1.000 |
| ERGT (reference) | 24733 | 1800 | supported_bypass_0 | 1.000 | 1.000 | 1.000 | 0.000 |
| ERGT (reference) | 24733 | 1800 | supported_bypass_1 | 1.000 | 1.000 | 0.469 | 0.000 |
| ERGT (reference) | 24733 | 1800 | unsupported_mixed | 1.000 | 1.000 | 1.000 | 1.000 |

## 6. Decision thresholds changed at evaluation (frozen ERGT)

Source: [E10_thresholds.csv](E10_thresholds.csv), from `revision/results/decision_thresholds/seed_*/<split>/rows.jsonl`.
The four trained ERGT models decide every `dev_short` row (768) and every `dev_long` row (1,536) again,
one threshold changed at a time, under both decision rules. Each row is compared with the same row under
the default threshold of the same rule. The default setting (`task`) reproduces the stored evaluation in
every row. No model is retrained.

| Setting | Rule | Split | Rows | Correct supported | Abstain | Wrong | False accepts | Changed vs default | Into or out of abstention |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| task | single_path | dev_short | 768 | 512/512 | 0 | 0 | 1/256 | 0 | 0 |
| margin005 | single_path | dev_short | 768 | 512/512 | 0 | 0 | 1/256 | 0 | 0 |
| margin010 | single_path | dev_short | 768 | 512/512 | 0 | 0 | 1/256 | 0 | 0 |
| margin030 | single_path | dev_short | 768 | 512/512 | 0 | 0 | 1/256 | 0 | 0 |
| margin050 | single_path | dev_short | 768 | 512/512 | 0 | 0 | 1/256 | 0 | 0 |
| payload030 | single_path | dev_short | 768 | 512/512 | 0 | 0 | 1/256 | 0 | 0 |
| payload070 | single_path | dev_short | 768 | 512/512 | 0 | 0 | 1/256 | 0 | 0 |
| deficit050 | single_path | dev_short | 768 | 512/512 | 0 | 0 | 1/256 | 0 | 0 |
| deficit150 | single_path | dev_short | 768 | 512/512 | 0 | 0 | 1/256 | 0 | 0 |
| task | original | dev_short | 768 | 384/512 | 0 | 128 | 1/256 | 0 | 0 |
| margin005 | original | dev_short | 768 | 384/512 | 0 | 128 | 1/256 | 0 | 0 |
| margin010 | original | dev_short | 768 | 384/512 | 0 | 128 | 1/256 | 0 | 0 |
| margin030 | original | dev_short | 768 | 384/512 | 0 | 128 | 1/256 | 0 | 0 |
| margin050 | original | dev_short | 768 | 384/512 | 0 | 128 | 1/256 | 0 | 0 |
| payload030 | original | dev_short | 768 | 384/512 | 0 | 128 | 1/256 | 0 | 0 |
| payload070 | original | dev_short | 768 | 384/512 | 0 | 128 | 1/256 | 0 | 0 |
| deficit050 | original | dev_short | 768 | 384/512 | 0 | 128 | 1/256 | 0 | 0 |
| deficit150 | original | dev_short | 768 | 384/512 | 0 | 128 | 1/256 | 0 | 0 |
| task | single_path | dev_long | 1,536 | 1,021/1,024 | 0 | 3 | 4/512 | 0 | 0 |
| margin005 | single_path | dev_long | 1,536 | 1,021/1,024 | 0 | 3 | 4/512 | 0 | 0 |
| margin010 | single_path | dev_long | 1,536 | 1,021/1,024 | 0 | 3 | 4/512 | 0 | 0 |
| margin030 | single_path | dev_long | 1,536 | 1,021/1,024 | 0 | 3 | 4/512 | 0 | 0 |
| margin050 | single_path | dev_long | 1,536 | 1,021/1,024 | 0 | 3 | 4/512 | 0 | 0 |
| payload030 | single_path | dev_long | 1,536 | 1,021/1,024 | 0 | 3 | 4/512 | 0 | 0 |
| payload070 | single_path | dev_long | 1,536 | 1,021/1,024 | 0 | 3 | 4/512 | 0 | 0 |
| deficit050 | single_path | dev_long | 1,536 | 1,021/1,024 | 0 | 3 | 4/512 | 0 | 0 |
| deficit150 | single_path | dev_long | 1,536 | 1,021/1,024 | 0 | 3 | 4/512 | 0 | 0 |
| task | original | dev_long | 1,536 | 768/1,024 | 0 | 256 | 4/512 | 0 | 0 |
| margin005 | original | dev_long | 1,536 | 768/1,024 | 0 | 256 | 4/512 | 0 | 0 |
| margin010 | original | dev_long | 1,536 | 768/1,024 | 0 | 256 | 4/512 | 0 | 0 |
| margin030 | original | dev_long | 1,536 | 768/1,024 | 0 | 256 | 4/512 | 0 | 0 |
| margin050 | original | dev_long | 1,536 | 768/1,024 | 0 | 256 | 4/512 | 0 | 0 |
| payload030 | original | dev_long | 1,536 | 768/1,024 | 0 | 256 | 4/512 | 0 | 0 |
| payload070 | original | dev_long | 1,536 | 768/1,024 | 0 | 256 | 4/512 | 0 | 0 |
| deficit050 | original | dev_long | 1,536 | 768/1,024 | 0 | 256 | 4/512 | 0 | 0 |
| deficit150 | original | dev_long | 1,536 | 768/1,024 | 0 | 256 | 4/512 | 0 | 0 |

The original rule's lower supported counts (384/512 and 768/1,024) also occur when it is given the
reference events ([E1](E1_decoders.csv)): they are a property of that rule on these rows and do not
change with any threshold.
