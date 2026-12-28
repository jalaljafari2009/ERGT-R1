# E8 · Run records and file identifiers

> **Checkpoints and row-level outputs:** [download ERGT-reviewer-Final.zip](https://github.com/jalaljafari2009/ERGT-R1/releases/download/v1.0/ERGT-reviewer-Final.zip) (759 MB, [release v1.0](https://github.com/jalaljafari2009/ERGT-R1/releases/tag/v1.0)). Paths below that end in `checkpoint.pt`, `*.pt`, `rows.csv`, `rows.jsonl` or `*losses.jsonl` refer to that archive.

[Evidence index](../00_READ_FIRST.md)

| File | Contents |
| --- | --- |
| [E8_checkpoints.csv](E8_checkpoints.csv) | One row per distributed checkpoint: 116 A3 and 24 NT3. Use the seed and model path to find the training device, parameter count, update budget and source run record. The column `checkpoint_matches_record` compares the SHA-256 of the checkpoint with the hash written in its run record. |
| [E8_inventory.csv](E8_inventory.csv) | One row per run record, including the 16 comparator tuning runs, whose checkpoints are not distributed. For every distributed model it lists the splits declared for that model and the splits that have stored evaluations; a declared split without an evaluation is an error of `rebuild_tables.py`. |
| [E8_versions.csv](E8_versions.csv) | For the shared ERGT runtime modules, the SHA-256 recorded in the NT3 run records next to the SHA-256 of the copy distributed here. `byte_match` states only whether the two files are identical in bytes. It covers these three modules and no other file. The NT3 checkpoints can be evaluated again with the distributed code (README, natural-text section), which compares every decision with the stored one. |
| [SHA256SUMS](../SHA256SUMS) | SHA-256 of every distributed file except itself; paths start at the extracted project root (`sha256sum -c SHA256SUMS`). |

The GloVe word vectors (`natural_text_nt3/data/word_vectors/`) are an input file, not a trained model; they are listed in `SHA256SUMS` and not in `E8_checkpoints.csv`.

Coverage of the stored evaluations (four seeds each):

| Models | Splits with stored evaluations |
| --- | --- |
| ERGT, ERGT + neighbour transport, ALiBi and LRU (S1, S3), Mamba-style (S1, both S3), graph network | `dev_short`, `dev_long`, `test_id`, `test_ood`, `test_id_fresh`, `test_ood_fresh` |
| learned QK transport, random transport, graded transport (alpha 0.25, 0.5) | `dev_short`, `dev_long`, `test_id`, `test_ood` |
| world designs | `dev_short`, `dev_long`, `test_id_fresh`, `test_ood_fresh` |
| extended S3 baselines (57,600 updates) | `train`, `dev_short`, `dev_long` |
| ERGT retrained with one setting changed | `dev_short`, `dev_long` |

`python verify.py coverage` prints the same map from the files.

The count tables use the predictions saved at evaluation time. To reconstruct them, follow the [guide](../00_READ_FIRST.md#reconstructing-counts). The [README](../README.md) explains how to evaluate a checkpoint with the distributed code.
