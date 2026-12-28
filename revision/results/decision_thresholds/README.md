# Decision thresholds changed at evaluation

The four trained ERGT models (`p2_kernel_swap/kernel_identity`) decide `dev_short` and `dev_long` again
with one decision threshold changed at a time; nothing is retrained and the labels are those of the task.
One forward pass per row; the decision is then taken with each setting (`revision/common/r2_jobs.py`,
`THRESHOLDS`, command `thresholds`).

| Setting | Change (reported value) |
| --- | --- |
| `task` | none: repeats the reported decision as a check |
| `margin005`, `margin010`, `margin030`, `margin050` | action margin 0.05, 0.10, 0.30, 0.50 (0.20) |
| `payload030`, `payload070` | terminal mass floor 0.30, 0.70 (0.50) |
| `deficit050`, `deficit150` | boundary deficit ceiling 0.50, 1.50 (1.00) |

Files: `seed_<s>/<split>/rows.jsonl` (the decision of every setting and rule for each row) and
`metrics.json`.

```bash
python -m revision.common.r2_jobs thresholds --run-dir revision/results/p2_kernel_swap/kernel_identity/seed_21101 \
    --split dev_short --out verify_out/thresholds/seed_21101 --limit 16
```
