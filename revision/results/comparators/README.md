# Further comparators: Mamba and a message-passing network on the true graph

> **Checkpoints and row-level outputs:** [download ERGT-reviewer-Final.zip](https://github.com/jalaljafari2009/ERGT-R1/releases/download/v1.0/ERGT-reviewer-Final.zip) (759 MB, [release v1.0](https://github.com/jalaljafari2009/ERGT-R1/releases/tag/v1.0)). Paths below that end in `checkpoint.pt`, `*.pt`, `rows.csv`, `rows.jsonl` or `*losses.jsonl` refer to that archive.

| Folder | Model | Read-out |
| --- | --- | --- |
| `mamba_S1_t1/seed_<s>` | Mamba-style, answer only | Arm A (own answer) |
| `mamba_S3_t1/seed_<s>` | Mamba-style, answer + reading targets; setting t1, the Arm A (direct answer) selection | Arm A (selected) and Arm B (stored, not selected) |
| `mamba_S3_t6/seed_<s>` | Mamba-style, answer + reading targets; setting t6, the Arm B (read-out to the solver) selection | Arm B (selected) and Arm A (stored, not selected) |
| `graph_t6/seed_<s>` | Bellman-Ford message-passing network given the parsed facts of each row (reference with privileged input) | its own decision rule |

Both S3 configurations are distributed with both read-outs. Tables report each read-out next to its
selection status; the comparison of a read-out uses the configuration selected for it.

**Mamba** (`revision/common/r2_models.py`, `MambaSequenceBaseline`): bidirectional selective state-space
blocks (input-dependent step size, B and C; state 16; depth-wise convolution of width 4; expansion 2), in
plain PyTorch. Tokenizer, embeddings, nine-token layout encoding, pooling, answer head and reading heads are
those of the ALiBi and LRU baselines (`review_controls/a3_sequence_baselines.py`); only the block differs.
Arm B passes the predicted reading targets to the same path-consistent solver ERGT uses.

**Graph network** (`GraphBellmanFord`): it does not read the text. The stated facts of each row are parsed
from the raw text by the generator-side parser and given as a graph. The source node is initialised with a
learned query vector that is re-injected after every iteration; messages rotate the sender state by a
learned per-relation phase and add an encoding of the action, transmission, deficit and terminal factor of
the edge; sum and max aggregation; one shared layer applied for 40 iterations. The answer head reads both
candidates and returns A, B or abstain. It is an upper reference for a learned reasoner on the correct
graph, not a competitor on reading.

**Settings.** Eight settings each (`tuning/`, seed 21101, learning rate, width, depth and steps as in
`SELECTION.json`), chosen on `dev_short` by accuracy over all 4- and 8-hop rows (supported correct plus
unsupported declined), then trained on four seeds. The 16 tuning runs keep their metrics; their
checkpoints are not distributed (`evidence/E4_comparator_tuning.csv`). Every final model is evaluated on `dev_short`, `dev_long`,
`test_id`, `test_ood`, `test_id_fresh` and `test_ood_fresh`: `eval/<split>/{rows.jsonl, metrics.json}`.

```bash
python verify.py tables                                                   # pooled tables in RESULTS_TABLES.md
python verify.py rerun --model mamba_s3_b --seed 21101 --split dev_short --limit 16   # 16 rows at an even stride
python verify.py rerun --model graph --seed 21101 --split test_id
```
