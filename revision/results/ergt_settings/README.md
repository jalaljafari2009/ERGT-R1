# ERGT retrained with one setting changed

> **Checkpoints and row-level outputs:** [download ERGT-reviewer-Final.zip](https://github.com/jalaljafari2009/ERGT-R1/releases/download/v1.0/ERGT-reviewer-Final.zip) (759 MB, [release v1.0](https://github.com/jalaljafari2009/ERGT-R1/releases/tag/v1.0)). Paths below that end in `checkpoint.pt`, `*.pt`, `rows.csv`, `rows.jsonl` or `*losses.jsonl` refer to that archive.

Each folder holds four seeds (`seed_<s>/`: checkpoint, `run.json` with the change in `r2_change`, losses,
training probes, and `eval/<split>/full/{rows.csv, metrics.json}` on `dev_short` and `dev_long`). The
training recipe is that of the reported models; only the named setting differs
(`revision/common/r2_jobs.py`, `SENSITIVITY`). Each setting is a new trained model, evaluated on the
development splits only. These runs differ from the frozen interventions of
`p5_supplementary/` and `decision_path/`, which change a component of the trained ERGT at evaluation.

| Folder | Change | Model |
| --- | --- | --- |
| `topk8`, `topk32` | edges kept per node after sparsification: 8 or 32 (reported: 16) | ERGT |
| `gamma0` | gain of the symbol-code term in the initial field fixed at 0 (reported: learned, 0.75 to 1.25); exact symbol matching between positions is kept | ERGT |
| `answer_only` | teacher weight 0 from the first update and no label floors: the loss is the answer loss through the soft-minimum solver plus the label-free geometric regulariser | ERGT |
| `retrain_no_closure` | dyadic multiscale links and their weight floor removed in every forward pass, in training and evaluation; the closure iterations are kept | ERGT |
| `retrain_no_memory` | edge memory removed in every forward pass | ERGT |
| `retrain_no_backreaction` | event back-reaction removed in every forward pass | ERGT |
| `nt_tau036`, `nt_tau144` | transport temperature 0.36 or 1.44 (reported: 0.72) | ERGT + neighbour transport |

The temperature has no role in ERGT, which moves no information over the graph.

```bash
python verify.py tables
python verify.py rerun --model setting:retrain_no_closure --seed 21101 --split dev_short --limit 16   # even stride
python verify.py commands          # training command of every run, including these
```
