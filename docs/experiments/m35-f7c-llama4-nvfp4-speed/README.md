<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F7c: Llama 4 Scout NVFP4 on the shared W4A4 paths (2026-11-16)

[prereg.json](prereg.json) and its four amendments govern these runs.
All runs were on spark-b with spark-native builds. Arms were alternated and the page cache dropped
before every server start.

## Quality (Scout, by truth)

| Phase | native mean \|dNLL\| | vLLM (b512 / b1024 / b2048) | native closer to truth |
| --- | --- | --- | --- |
| short | 0.179 | 0.302 / 0.287 / 0.287 | yes |
| depth | 0.202 | 0.282 / 0.281 / 0.283 | yes |

The full records are [quality-short-nvfp4.json](quality-short-nvfp4.json) and
[quality-depth-nvfp4.json](quality-depth-nvfp4.json). The truth is F7b's float32 forward over the
dequantized weights. Native was dumped with chunk 512, the dense W4A4 GEMM and the grouped W4A4 MoE.

The final tree computes the same arithmetic. The weights' scales are byte-identical; only their
storage moved from import-time atoms to the per-call move. The GEMM's per-row arithmetic does not
depend on the row count.

## Row bands (part level)

[row-bands.json](row-bands.json) holds the data: `llmp_decode_templates --case nvfp4_dense` on the
final tree, rows 1 to 2,048, Scout's and Llama 3.3 70B's 8 linear shapes. The GEMM's time includes
its per-call scale move.

- **GEMM (`kNvfp4GemmMinRows` = 5).** From 5 rows the W4A4 GEMM is at least 1.05x the faster W4A16
  kernel on every shape, with disjoint ranges: 1.07x to 1.74x at 5 rows and 1.45x or more from
  7 rows. At 4 rows it loses on N 1024 (0.84x).
- **Cost of the scale move.** It costs the GEMM 4-26% at 6 to 64 rows, -4 to +12% at 512 and
  0-15% at 2,048, against atoms stored at import.
  - An earlier one-word-a-thread scatter cost 19-48%, and row 5 failed with it.
- **Vector to tiles (`Nvfp4VectorRows`, unchanged).** Tiles win from 6 rows at N >= 5120
  (1.13-1.49x) and from 15-16 at N 1024. The band stays at 7 (N >= 5120) and 15.
- **Fused GLU against two tiles.** From 8 rows at N >= 5120 the two tiles win 1.55x to 4.25x, so
  the GLU's band (the same `Nvfp4VectorRows`) gives way correctly. At N 1024 the GLU wins through
  12 rows; the tiles' arm favours them by leaving out the GLU's element-wise kernel. No band
  changes.

## Llama 3.3 70B Instruct NVFP4 (8K prefill and decode, tok/s)

Arms:

- **a:** main's refbuild `ade94ac5` on main's own import.
- **b:** this tree on its import, with every linear declared.
- **c:** this tree's runtime on main's import (the bisect).

Order: b, c, a, a, c, b. Each cell lists 3 repeats.

| Arm | 8K prefill | 8K decode |
| --- | --- | --- |
| b1 | 707-715 | 5.045-5.087 |
| c1 | 159-162 | 5.127-5.176 |
| a1 | 160-161 | 5.160-5.172 |
| a2 | 161-162 | 5.119-5.143 |
| c2 | 161 | 5.147-5.153 |
| b2 | 672-673 | 5.150-5.167 |

**Prefill:** 4.2-4.5x main (pass, >= 1.05x).

**Decode:** c sits inside a's range, so the runtime's decode is at parity. b2 is inside a's range,
but b1 is 0.6-1.4% below it. That fails amendment 4(b)'s bound, so the cell goes to the
orchestrator.

Decode at one row runs the same kernels and plan in b and c:

- The weights are split in both arms.
- The declared policy only adds the GEMM from 5 rows.

b1 ran right after the 10-minute part-level sweep. The earlier round with split storage measured b
at 5.040-5.124 against a's 5.058-5.148.

## Llama 4 Scout 17B-16E Instruct NVFP4 against vLLM (tok/s)

| Cell | native (final tree) | vLLM | D-085 | F7b native |
| --- | --- | --- | --- | --- |
| 8K prefill | 1722-1742 | 2960-3035 (F7b) | fail (-42%) | 502 |
| 8K decode | 18.13-18.34 | 18.49-18.81 (F7b) | pass | 13.59 |
| C1 | 18.58 | 17.71-18.34 (same day) | pass | 13.9 |
| C2 | 26.86 | 30.10-30.17 | fail (-11%) | 19.7 |
| C4 | 31.34 | 46.27-46.39 | fail (-32%) | 24.7 |

**Scout stays not served.** Every cell is above F7b's floor.

**Defect found by these runs.** After amendment 2, Scout's experts were not declared:

- The ModelOpt reader renames a stacked table `<m>.<p>` to `<m>.<p>.weight`, so
  `DeclaredFp4Weights` missed it.
- Scout ran the W4A16 grouped decode instead (8K prefill 620, C1 13.7).
- Fixed and tested at the reader level. The runtime's plan now names `llmp.moe.experts.cutlass`.
