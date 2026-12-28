# Cost against input length and model width

`scaling_cuda.json` (NVIDIA L4) and `scaling_cpu.json` (two CPU threads). Nothing is trained and no
accuracy is measured: these are forward-pass costs only. The A100 timing at 760 tokens in
`p5_supplementary/` is a separate measurement on another device and is not merged with these.

- Length series: one forward pass at batch 1 for nominal lengths 128 to 8,192 (CPU: up to 1,024),
  median of repeated passes and peak memory, or "out of memory". Whole facts are concatenated, so the
  actual token counts are 123, 249, 510, 1,023, 2,040, 4,092 and 8,187 (field `tokens`). On the L4,
  ERGT runs at 2,040 tokens and is out of memory at 4,092 and 8,187. ERGT and ERGT + neighbour transport use their
  trained weights (seed 21101); the ALiBi Transformer, LRU and Mamba use width 64 and two layers (time
  does not depend on the weights). Inputs are raw development tokens concatenated to the target length.
  For ERGT the time of the field substrate is also measured separately.
- Width series: ERGT with hidden width 48 to 1,536 at nominal length 256 (249 actual tokens):
  parameters, time and peak memory, all with untrained weights.
- `growth_exponent`: log2 of the time ratio between successive lengths (2 = quadratic).

The final discrete search on the decoded event graph is not included.

```bash
python -m revision.common.r2_scaling --device cpu --lengths 128 256 --widths 48 96 --out verify_out/scaling
```
