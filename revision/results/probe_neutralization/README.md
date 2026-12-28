# The five bilinear probes set to zero (dev_short)

> **Checkpoints and row-level outputs:** [download ERGT-reviewer-Final.zip](https://github.com/jalaljafari2009/ERGT-R1/releases/download/v1.0/ERGT-reviewer-Final.zip) (759 MB, [release v1.0](https://github.com/jalaljafari2009/ERGT-R1/releases/tag/v1.0)). Paths below that end in `checkpoint.pt`, `*.pt`, `rows.csv`, `rows.jsonl` or `*losses.jsonl` refer to that archive.

ERGT's field inducer has five linear layers that form bilinear scores between token
states: `source_stencil_probe`, `target_stencil_probe`, `endpoint_signature`,
`anchor_signature` and `question_anchor_probe`. They have the form of a pointer
score, but they choose a token and mix no value, and they reach the decision only
as a bounded residual behind the exact symbol-matching gate.

Each file sets all five layers to zero in one trained checkpoint and re-evaluates
the dev_short split (192 rows per seed), comparing row by row the decision under
both rules, the endpoint errors, and the arg-max of every logit output.

| Configuration | Seed | Rows with any difference | Correct, full -> zeroed |
| --- | ---: | ---: | --- |
| ERGT | 21101 | 0/192 | 191 -> 191 |
| ERGT | 22307 | 0/192 | 192 -> 192 |
| ERGT | 23509 | 0/192 | 192 -> 192 |
| ERGT | 24733 | 0/192 | 192 -> 192 |
| ERGT + neighbour transport | 21101 | 0/192 | 192 -> 192 |
| ERGT + neighbour transport | 22307 | 0/192 | 192 -> 192 |
| ERGT + neighbour transport | 23509 | 0/192 | 190 -> 190 |
| ERGT + neighbour transport | 24733 | 0/192 | 192 -> 192 |

Files: `ergt_seed_<s>.json` (ERGT) and `ergt_neighbour_transport_seed_<s>.json`.
Fields: `neutralized_layers`, `compared_fields`, `rows_with_any_difference`,
`differing_example_ids`, `single_path_correct_full`,
`single_path_correct_neutralized`, `logit_outputs_with_changed_argmax`.

`logit_outputs_with_changed_argmax` lists raw logit tensors whose arg-max moved.
`question_anchor_logits` is the raw output of a zeroed probe itself, so it changes
by definition; the gated outputs the solver reads do not change any decision.

To reproduce (no training; checkpoints are not modified):

    python -m revision.common.probe_neutralization --out verify_out/probe_neutralization
