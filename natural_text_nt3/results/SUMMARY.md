# NT3: ERGT on natural-language kinship stories: results (generated file)

Generated 2026-12-19T11:52:33Z by `python -m ergt_text.evaluate summary`. Cells: accuracy pooled over seeds (lowest seed). Abstentions and wrong answers are counted separately. Training stories have 2 to 4 edges.

## Panels as generated

| Panel | stories | by length | SHA-256 |
| --- | ---: | --- | --- |
| t1 | 2280 | {2: 240, 3: 240, 4: 240, 5: 240, 6: 240, 7: 240, 8: 240, 9: 240, 10: 240, 12: 120} | `9f09d0dae5e53719` |
| t2 | 950 | {2: 100, 3: 100, 4: 100, 5: 100, 6: 100, 7: 100, 8: 100, 9: 100, 10: 100, 12: 50} | `ba6ad0ec8bd4242a` |
| t3 | 600 | {4: 200, 8: 200, 10: 200} | `b508ee37fa416249` |
| t4 | 600 | {4: 200, 8: 200, 10: 200} | `7f508386573a2b38` |
| t5 | 600 | {4: 200, 8: 200, 10: 200} | `911ca6381ad23496` |

## Verdicts

```
{
 "ergt_identity": {
  "H1_long_horizon_vs_best_end_to_end": "supported",
  "H2_reader_vs_arm_b": "better",
  "H3_abstention_vs_arm_b": "better",
  "H3_abstention_vs_best_end_to_end": "better",
  "H4_distractors_vs_arm_b": "equal"
 },
 "ergt": {
  "H1_long_horizon_vs_best_end_to_end": "supported",
  "H2_reader_vs_arm_b": "better",
  "H3_abstention_vs_arm_b": "better",
  "H3_abstention_vs_best_end_to_end": "better",
  "H4_distractors_vs_arm_b": "equal"
 },
 "H5_edge_weights_in_the_reader": {
  "verdict": "useful",
  "difference": 0.11586538461538465,
  "per_seed": [
   0.14230769230769225,
   0.08461538461538465,
   0.0608974358974359,
   0.17564102564102568
  ]
 }
}
```

## T1: new stories, unseen phrasing (primary)

| Model | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 | k=9 | k=10 | k=12 | k=5..12 | abstain | wrong | answered: precision | coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| ERGT | 0.959 (0.942) | 0.956 (0.938) | 0.948 (0.933) | 0.941 (0.912) | 0.931 (0.896) | 0.895 (0.846) | 0.906 (0.854) | 0.881 (0.796) | 0.875 (0.821) | 0.883 (0.833) | 0.903 (0.853) | 489 | 115 | 0.980 | 0.922 |
| ERGT + neighbour transport | 0.978 (0.971) | 0.980 (0.971) | 0.983 (0.975) | 0.965 (0.946) | 0.965 (0.954) | 0.958 (0.942) | 0.954 (0.933) | 0.940 (0.917) | 0.928 (0.883) | 0.917 (0.850) | 0.949 (0.931) | 266 | 53 | 0.991 | 0.957 |
| ERGT, reader without edge weights (T8) | 0.957 (0.946) | 0.921 (0.904) | 0.903 (0.879) | 0.847 (0.812) | 0.823 (0.771) | 0.815 (0.750) | 0.783 (0.725) | 0.748 (0.650) | 0.731 (0.621) | 0.742 (0.700) | 0.787 (0.720) | 913 | 414 | 0.922 | 0.854 |
| Transformer reader + same solver | 0.955 (0.950) | 0.915 (0.875) | 0.879 (0.817) | 0.852 (0.775) | 0.820 (0.721) | 0.786 (0.613) | 0.783 (0.650) | 0.757 (0.613) | 0.722 (0.542) | 0.615 (0.408) | 0.774 (0.633) | 1101 | 312 | 0.939 | 0.824 |
| Transformer end to end, answer only | 0.511 (0.483) | 0.466 (0.417) | 0.346 (0.321) | 0.333 (0.308) | 0.230 (0.217) | 0.223 (0.188) | 0.158 (0.150) | 0.119 (0.104) | 0.115 (0.100) | 0.125 (0.092) | 0.191 (0.182) | 0 | 5049 | 0.191 | 1.000 |
| Transformer end to end, answer + reading targets | 0.530 (0.521) | 0.431 (0.417) | 0.368 (0.333) | 0.317 (0.279) | 0.207 (0.163) | 0.183 (0.158) | 0.153 (0.142) | 0.151 (0.146) | 0.119 (0.108) | 0.165 (0.142) | 0.187 (0.175) | 0 | 5076 | 0.187 | 1.000 |

## T2: new stories, phrasing seen in training

| Model | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 | k=9 | k=10 | k=12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ERGT | 0.995 (0.990) | 0.980 (0.970) | 0.988 (0.970) | 0.978 (0.960) | 0.948 (0.930) | 0.965 (0.950) | 0.968 (0.960) | 0.960 (0.950) | 0.958 (0.940) | 0.915 (0.900) |
| ERGT + neighbour transport | 0.995 (0.990) | 0.995 (0.990) | 0.993 (0.980) | 0.990 (0.980) | 0.965 (0.950) | 0.988 (0.970) | 0.975 (0.960) | 0.980 (0.970) | 0.953 (0.920) | 0.935 (0.840) |
| ERGT, reader without edge weights (T8) | 0.980 (0.950) | 0.958 (0.930) | 0.930 (0.880) | 0.925 (0.840) | 0.890 (0.840) | 0.897 (0.780) | 0.875 (0.810) | 0.870 (0.750) | 0.823 (0.720) | 0.765 (0.680) |
| Transformer reader + same solver | 0.975 (0.960) | 0.927 (0.900) | 0.940 (0.900) | 0.897 (0.840) | 0.840 (0.690) | 0.887 (0.820) | 0.853 (0.720) | 0.823 (0.650) | 0.812 (0.680) | 0.640 (0.540) |
| Transformer end to end, answer only | 0.515 (0.490) | 0.393 (0.360) | 0.365 (0.310) | 0.333 (0.310) | 0.273 (0.250) | 0.212 (0.180) | 0.152 (0.130) | 0.115 (0.100) | 0.188 (0.170) | 0.060 (0.040) |
| Transformer end to end, answer + reading targets | 0.532 (0.510) | 0.390 (0.360) | 0.335 (0.300) | 0.287 (0.280) | 0.260 (0.230) | 0.228 (0.200) | 0.147 (0.120) | 0.140 (0.110) | 0.212 (0.200) | 0.070 (0.040) |

## T3: distractor sentences

| Model | k=4 | k=8 | k=10 |
| --- | --- | --- | --- |
| ERGT | 0.932 (0.920) | 0.873 (0.825) | 0.840 (0.770) |
| ERGT + neighbour transport | 0.971 (0.960) | 0.919 (0.895) | 0.871 (0.780) |
| ERGT, reader without edge weights (T8) | 0.840 (0.775) | 0.750 (0.715) | 0.635 (0.605) |
| Transformer reader + same solver | 0.855 (0.830) | 0.736 (0.625) | 0.606 (0.485) |
| Transformer end to end, answer only | 0.161 (0.140) | 0.158 (0.115) | 0.144 (0.120) |
| Transformer end to end, answer + reading targets | 0.172 (0.155) | 0.139 (0.120) | 0.161 (0.135) |

## T5: sentences in random order

| Model | k=4 | k=8 | k=10 |
| --- | --- | --- | --- |
| ERGT | 0.930 (0.920) | 0.864 (0.820) | 0.851 (0.780) |
| ERGT + neighbour transport | 0.946 (0.940) | 0.939 (0.920) | 0.929 (0.885) |
| ERGT, reader without edge weights (T8) | 0.844 (0.785) | 0.756 (0.665) | 0.690 (0.660) |
| Transformer reader + same solver | 0.856 (0.795) | 0.746 (0.615) | 0.670 (0.450) |
| Transformer end to end, answer only | 0.344 (0.325) | 0.158 (0.145) | 0.171 (0.150) |
| Transformer end to end, answer + reading targets | 0.344 (0.305) | 0.144 (0.115) | 0.179 (0.125) |

## T4: correct behaviour on t1 (k = 4, 8, 10) + t4 (one link removed; right output = abstain)

End-to-end models abstain below a confidence threshold chosen on dev_t1 + dev_t4 (free).

| Model | correct behaviour | abstained on t4 | answered: precision | coverage |
| --- | --- | ---: | ---: | ---: |
| ERGT | 0.945 (0.921) | 0.988 | 0.969 | 0.512 |
| ERGT + neighbour transport | 0.973 (0.961) | 0.993 | 0.986 | 0.529 |
| ERGT, reader without edge weights (T8) | 0.874 (0.830) | 0.956 | 0.884 | 0.497 |
| Transformer reader + same solver | 0.874 (0.811) | 0.969 | 0.913 | 0.475 |
| Transformer end to end, answer only | 0.357 (0.266) | 0.683 | 0.159 | 0.292 |
| Transformer end to end, answer + reading targets | 0.341 (0.242) | 0.636 | 0.155 | 0.334 |

## T7: edge reading (pooled over seeds)

| Model | panel | precision | recall | F1 | spurious edges per story |
| --- | --- | ---: | ---: | ---: | ---: |
| ERGT | validation | 0.979 | 0.985 | 0.982 | 0.10 |
| ERGT + neighbour transport | validation | 0.984 | 0.987 | 0.986 | 0.07 |
| ERGT, reader without edge weights (T8) | validation | 0.954 | 0.980 | 0.967 | 0.23 |
| Transformer reader + same solver | validation | 0.954 | 0.977 | 0.965 | 0.21 |
| Transformer end to end, answer + reading targets | validation | 0.954 | 0.979 | 0.966 | 0.25 |
| ERGT | t1 | 0.988 | 0.987 | 0.987 | 0.11 |
| ERGT + neighbour transport | t1 | 0.994 | 0.993 | 0.993 | 0.04 |
| ERGT, reader without edge weights (T8) | t1 | 0.965 | 0.977 | 0.971 | 0.32 |
| Transformer reader + same solver | t1 | 0.963 | 0.974 | 0.968 | 0.30 |
| Transformer end to end, answer + reading targets | t1 | 0.980 | 0.992 | 0.986 | 0.22 |
| ERGT | t2 | 0.990 | 0.996 | 0.993 | 0.11 |
| ERGT + neighbour transport | t2 | 0.996 | 0.998 | 0.997 | 0.04 |
| ERGT, reader without edge weights (T8) | t2 | 0.967 | 0.989 | 0.978 | 0.36 |
| Transformer reader + same solver | t2 | 0.961 | 0.983 | 0.972 | 0.33 |
| Transformer end to end, answer + reading targets | t2 | 0.977 | 0.994 | 0.986 | 0.25 |
| ERGT | t3 | 0.966 | 0.988 | 0.977 | 0.71 |
| ERGT + neighbour transport | t3 | 0.986 | 0.991 | 0.988 | 0.26 |
| ERGT, reader without edge weights (T8) | t3 | 0.888 | 0.975 | 0.930 | 2.51 |
| Transformer reader + same solver | t3 | 0.875 | 0.967 | 0.919 | 2.63 |
| Transformer end to end, answer + reading targets | t3 | 0.919 | 0.989 | 0.952 | 1.86 |

## Interventions (descriptive; a drop of 0.05 or more = the step is used)

| Model | split | intervention | with | full |
| --- | --- | --- | --- | --- |
| ERGT | validation | random_geometry | 0.163 (0.115) | 0.952 (0.946) |
| ERGT | validation | shuffled_geometry | 0.349 (0.237) | 0.952 (0.946) |
| ERGT | validation | no_phi | 0.677 (0.586) | 0.952 (0.946) |
| ERGT | validation | no_memory_geometry | 0.951 (0.945) | 0.952 (0.946) |
| ERGT | validation | no_transport | 0.952 (0.946) | 0.952 (0.946) |
| ERGT | validation | drop_world_0 | 0.795 (0.662) | 0.952 (0.946) |
| ERGT | validation | drop_world_1 | 0.952 (0.946) | 0.952 (0.946) |
| ERGT | validation | drop_world_2 | 0.951 (0.945) | 0.952 (0.946) |
| ERGT | validation | drop_world_3 | 0.952 (0.946) | 0.952 (0.946) |
| ERGT | validation | drop_world_4 | 0.794 (0.763) | 0.952 (0.946) |
| ERGT | validation | drop_world_5 | 0.952 (0.947) | 0.952 (0.946) |
| ERGT | validation | drop_world_6 | 0.952 (0.946) | 0.952 (0.946) |
| ERGT | validation | drop_world_7 | 0.952 (0.946) | 0.952 (0.946) |
| ERGT | t1 | random_geometry | 0.087 (0.067) | 0.919 (0.881) |
| ERGT | t1 | shuffled_geometry | 0.182 (0.125) | 0.919 (0.881) |
| ERGT | t1 | no_phi | 0.683 (0.570) | 0.919 (0.881) |
| ERGT | t1 | no_memory_geometry | 0.920 (0.888) | 0.919 (0.881) |
| ERGT | t1 | no_transport | 0.919 (0.881) | 0.919 (0.881) |
| ERGT + neighbour transport | validation | random_geometry | 0.204 (0.180) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | shuffled_geometry | 0.556 (0.492) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | no_phi | 0.804 (0.699) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | no_memory_geometry | 0.954 (0.941) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | no_transport | 0.414 (0.204) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | drop_world_0 | 0.881 (0.799) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | drop_world_1 | 0.958 (0.954) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | drop_world_2 | 0.963 (0.960) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | drop_world_3 | 0.961 (0.960) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | drop_world_4 | 0.840 (0.771) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | drop_world_5 | 0.962 (0.960) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | drop_world_6 | 0.962 (0.960) | 0.963 (0.963) |
| ERGT + neighbour transport | validation | drop_world_7 | 0.962 (0.960) | 0.963 (0.963) |
| ERGT + neighbour transport | t1 | random_geometry | 0.118 (0.091) | 0.959 (0.945) |
| ERGT + neighbour transport | t1 | shuffled_geometry | 0.350 (0.296) | 0.959 (0.945) |
| ERGT + neighbour transport | t1 | no_phi | 0.829 (0.680) | 0.959 (0.945) |
| ERGT + neighbour transport | t1 | no_memory_geometry | 0.951 (0.928) | 0.959 (0.945) |
| ERGT + neighbour transport | t1 | no_transport | 0.253 (0.064) | 0.959 (0.945) |
| ERGT, reader without edge weights (T8) | validation | random_geometry | 0.903 (0.878) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | shuffled_geometry | 0.903 (0.878) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | no_phi | 0.903 (0.878) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | no_memory_geometry | 0.903 (0.878) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | no_transport | 0.903 (0.878) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | drop_world_0 | 0.903 (0.878) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | drop_world_1 | 0.903 (0.879) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | drop_world_2 | 0.903 (0.878) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | drop_world_3 | 0.903 (0.878) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | drop_world_4 | 0.903 (0.878) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | drop_world_5 | 0.903 (0.878) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | drop_world_6 | 0.903 (0.879) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | validation | drop_world_7 | 0.903 (0.878) | 0.903 (0.878) |
| ERGT, reader without edge weights (T8) | t1 | random_geometry | 0.831 (0.780) | 0.831 (0.780) |
| ERGT, reader without edge weights (T8) | t1 | shuffled_geometry | 0.831 (0.780) | 0.831 (0.780) |
| ERGT, reader without edge weights (T8) | t1 | no_phi | 0.831 (0.780) | 0.831 (0.780) |
| ERGT, reader without edge weights (T8) | t1 | no_memory_geometry | 0.831 (0.780) | 0.831 (0.780) |
| ERGT, reader without edge weights (T8) | t1 | no_transport | 0.831 (0.780) | 0.831 (0.780) |

## Validation (corrected labels, templates seen in training)

| Model | accuracy |
| --- | --- |
| ERGT | 0.952 (0.946) |
| ERGT + neighbour transport | 0.963 (0.963) |
| ERGT, reader without edge weights (T8) | 0.903 (0.878) |
| Transformer reader + same solver | 0.903 (0.886) |
| Transformer end to end, answer only | 0.707 (0.693) |
| Transformer end to end, answer + reading targets | 0.722 (0.709) |