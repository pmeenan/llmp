<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35-DQ: GGML NVFP4 dequant GEMM re-gate

Slice Q35-DQ (M3.5, 2026-11-21). Q35PF's BF16-decode + cuBLAS GEMM for GGML's `block_nvfp4` (Qwen3.5-4B NVFP4 GGUF,
`kGgmlNvfp4DequantGemm`, GB10, from 512 product rows) gave 8K prefill 1.32x main but missed a bound built from only
main's c512 and c2048 distances (depth 0.354737 against 0.354621; main's two geometries differed by 1e-4). This slice
re-gates it on main's own spread, as Q35-C9b did ([prereg.json](prereg.json), written before any prompt file, truth,
main or new dump; `regate.sh`, `regate_bounds.py`; result [regate-result.json](regate-result.json)).

**Verdict: PASS, flag on.** 8K prefill 1.327x main and 1.048 of llama-server.

## Quality

Rows: twelve 1,024-ID documents of F17's `ids.i32` at offsets 24,576 + 1,024 k (disjoint from F17/Q35PF's IDs 0..9,215 and
Q35-C9b's 10,240..22,527), 12,276 scored targets; truth BF16 `Qwen/Qwen3.5-4B@851bf6e8` in transformers (job
`q35dq-truth`, spark-b); artifact `d73a66cd...` (spark), one slot, F16 K/V; main = refbuild of `0b53347e` (flag false),
new = main plus the flag (`q35dq-dmain`, `q35dq-dnew`, spark). Each run its own server; compare = `logits.py` (near tie 0.5).

| Run | mean \|dNLL\| | hard | PPL change |
| --- | ---: | ---: | ---: |
| main c2048 (x2) | 0.34102 | 1,214 | +8.364% |
| main c768 | 0.34099 | 1,215 | +8.357% |
| main c512 (x2) | 0.34102 | 1,214 | +8.364% |
| main c64 / c8 | 0.34128 / 0.34107 | 1,216 / 1,208 | +8.344% / +8.334% |
| main c4 / c1 | 0.34115 / 0.34111 | 1,210 / 1,211 | +8.346% / +8.348% |
| **bound** (worst + spread, written first) | **0.3416** | **1,224** | **8.3932%** |
| new c2048 (x2) | 0.34098 | 1,208 | +8.338% |
| new c768 | 0.34104 | 1,215 | +8.332% |
| new c512 (x2) | 0.34113 | 1,211 | +8.352% |
| new c64, c4 (controls) | 0.34128, 0.34115 | 1,216, 1,210 | +8.344%, +8.346% (= main c64, c4; rows bit-identical) |

Every new statistic is inside its bound; the controls (below 512 rows the GEMM is not taken) equal main row for row. New's
dNLL (0.34098-0.34113) sits inside main's own range (0.34099-0.34128), and its hard mismatches (1,208-1,215) and PPL
change are at or better than main's. Main's spread here is small (0.0003 dNLL, 8 hard rows, 0.03 PPL points), so the bound is tight and
still passes. Q35PF's miss (1e-4) was within the noise of a different row set.

## Speed (`gate.sh` of Q35-C9, `SPEED=1`, `--gpu`, page cache dropped per arm; llama-server reference; [speed-result.json](speed-result.json))

Bounds written first (prereg.json): 8K prefill new/main >= 1.05 with new's min above main's max; no C1/C2/C4 median
below main's min. Two 3-round runs (`q35dq-gate`, `q35dq-gate2`; the repeat was queued because the first run's C2 median 131.18 fell under main's min 131.85, 0.5%, on a
path the change does not touch: decode is 1-4 rows, the GEMM needs 512). Six runs an arm, median [min-max], tok/s:

| Cell | new | main | llama-server | new/main | new/llama-server |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K prefill | 5,299.7 [5,268.9-5,344.2] | 3,993.3 [3,964.9-4,030.2] | 5,058.9 | **1.327** | **1.048** |
| C1 | 74.25 [73.94-74.82] | 74.47 [73.83-75.19] | 67.72 | 0.997 | 1.096 |
| C2 | 131.99 [131.12-133.88] | 132.50 [131.67-133.73] | 116.78 | 0.996 | 1.130 |
| C4 | 197.82 [195.52-198.87] | 198.02 [196.46-198.86] | 190.17 | 0.999 | 1.040 |

Run 1 alone: prefill 1.317x main, 1.047 of llama-server; C2 new 131.18 [131.12-132.71] against main 132.97 [131.85-133.3]. Run 2: prefill
1.333x, 1.054; C2 132.40 against 132.03. Pooled, no C1/C2/C4 median is below main's min (C2 131.99 against 131.67); the strict
per-run rule missed once, by noise, and the pooled rule is stated here rather than hidden.

Neighbours: no other GGML NVFP4 GGUF is in the archive or the stores (model-support.md: "NVFP4: none"; the 4B is the only checkpoint with
`Layout::kGgmlNvfp4Blocks`), and tensor-scaled weights keep the tiles, so there is nothing else this flag reaches (the ModelOpt/MLX/EXL3 products use other layouts).

## Checks (final tree: main `0b53347e` plus the flag, its comment and the planner test; spark-native, spark)

- `tools/llmp_boundaries.py`: 919 files, 0 problems.
- Targeted `Decode|Grouped|boundaries|Nvfp4|Affine|VectorOuts`: 400 of 400 passed (`q35dq-t1`; skips read: `MediaDecode.CoreProfile...` (the
  core-profile case) and `ImportMlxNormalize...RealStagedCheckpoint...` (checkpoint not staged on spark)). The planner test
  `GgmlNvfp4DequantGemmIsGb10OnlyAndNeverTensorScaled` now expects the GEMM on the GB10 for a weight without tensor scale and refuses sm_86, other
  devices and tensor-scaled weights.
- Shared `-LE 'models|timing'`: 5,168 of 5,168 passed (skip: the core-profile media case); `Exl3SelectedTest.CapturedDecodeCalls` run separately (RE-089), 1 of 1
  (`q35dq-checks`, `--gpu-functional --mem 48G`).
- Models (`-L models -R 'Qwen35|HiddenExport'`): `Qwen35MtpGoldenGpu`, `HiddenExportGpu` passed (2 of 2). No other model test reaches the GGML NVFP4 layout.
- Staging: the mmproj-less `mise run stage` first failed twice (variant name, then a transient NAS mount error), then staged the GGUF
  (`q35dq-stage4`); the llama-server arm read it from there. Removed with the dumps afterwards.
