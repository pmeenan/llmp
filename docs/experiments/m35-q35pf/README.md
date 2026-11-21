<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35PF: qwen35 8K prefill on the GGUF NVFP4 and MLX MoE keys

Slice Q35PF (M3.5, 2026-11-21), plan item Q35's 8K prefill gap: Qwen3.5-4B NVFP4 GGUF
(`q35-4b-nvfp4`, 0.79 of llama-server in Q35-C9) and Qwen3.6-35B-A3B MLX 4-bit
(`q36-35b-mlx`, 0.36 of TensorFold). Bounds and rules: [prereg.json](prereg.json), written
before any gate or quality run; it predates restricting both changes to the GB10 (recorded
here, no bound changed). **Status: grouped pipe landed (35B 8K prefill 1.336x main); GGML NVFP4
dequant GEMM gated off here (1.321x on the 4B, failed its quality bound by a hair) and switched on by the
[Q35-DQ re-gate](../m35-q35dq/README.md).**

## Census (rule 13: what each engine runs at 8K)

`census.sh` (each engine under the host's nsys, 3 sequential 8K prefills, last one or two
counted; spark, main `a402bbb2`, job `q35pf-census1`). Busy ms per 8K prefill:

| Key | Op | native (main) | reference |
| --- | --- | ---: | ---: |
| 35B | routed experts gate/up | 1,288 (`TileKernel<AffineSplit, 64, grouped>`, separate gate and up) | 235 (TF `prefill_kernel`, fused gate+up SwiGLU, BF16 input) |
| 35B | routed experts down | 489 (same) | 144 |
| 35B | dense affine (dequant + cuBLAS + input converts) | ~440 | 254 (TF `qmm_prefill`) |
| 35B | GDN chunk | 136 | 158 (`chain` + `gdn_pre`) |
| 35B | MoE combine | 114 | 60 |
| 35B | whole prefill | 2,946 | 1,049 |
| 4B | dense products | 1,587 (`TileKernel<Nvfp4GgmlBlocks, 64>`, BF16 MMA) | 645 (`mul_mat_q<NVFP4>` W4A4 + `quantize_mmq_nvfp4`) |
| 4B | GDN | 110 | 406 |
| 4B | whole prefill | 2,005 | 1,507 |

llama-server runs FP4 activations (W4A4, upstream's Blackwell default); native keeps BF16
activations (D-130's quality rule), so the 4B lever is the BF16 products' speed, not W4A4.
The grouped tiles also serialize a hot expert's pairs in one block (production routing ran
the gate/up tile 8.25 ms a call against 5.67 ms with uniform routing in the bench).

## Changes

1. `GroupedPipeKernel<D>` (`templates.cuh`): the grouped tiles at 64-row tiles, bit for bit
   `TileKernel<D, 64, true, true>` (unit test `GroupedProductsOfEveryDecoder` compares both
   forms bitwise for every MMA decoder), 128 outputs a block, ldmatrix fragments, register
   prefetch into two shared-memory stages, packed stores, an expert's tiles spread over grid z
   (`GroupedPipeSplit`). Taken by default only for `AffineSplit` on the GB10 (screened).
   Act-order experts (gathered, then run as AffineSplit) keep the tiles: not screened (second
   review).
2. `kDequantGemm` for GGML's block_nvfp4 (GB10, no tensor scale): the weight decoded to BF16 a
   slice at a time, then cuBLAS (F11-2a's affine path; `DequantRowsKernel<T, D>`). Changes the
   products' summation order: quality gate in prereg.json. **Gated off** after that gate
   (`kGgmlNvfp4DequantGemm` in implementations.cc; declaration, kernel, bench and tests kept;
   the planner's accepts refuse it on every device and for any tensor-scaled weight).

## Operator screen (spark-b, `llmp_decode_templates`, median us, round 1 before packed stores and grid z)

`--case grouped_prefill`, uniform routing, tiles / pipe: K2048 N512 (8 of 256) 1.14x at 64
tokens to 1.49x at 4,096; K512 N2048 1.14-1.60x; K2048 N1536 (8 of 128) 1.18-1.76x; K768
N2048 1.14-1.75x; outputs bit-identical in every cell. A dense pipe form measured 0.62-1.24x
on GGML NVFP4 and was dropped for the dequant GEMM (F11-2a measured cuBLAS 2.2-3.4x the tiles
at 4,096 rows on affine).

Round 2 (spark-b, job `q35pf-screen2`, final kernels, 64 reps x 7 batches, median us): the pipe
beats the tiles in every cell, uniform and skewed routing alike, outputs bit-identical: K2048 N512
1.11-1.31x (uniform) / 1.10-1.45x (skewed), K512 N2048 1.08-1.26x / 1.08-1.29x, K2048 N1536
1.14-1.38x / 1.12-1.42x, K768 N2048 1.10-1.32x / 1.10-1.33x (64 to 4,096 tokens, every cell
disjoint; the round-1 tiles were slower than round 2's on the same host, so round 2 is the
measurement). `PipeTaken`
was not narrowed. `--case nvfp4_ggml_prefill` (Qwen3.5-4B's K/N): the dequant GEMM loses at 256
rows (0.63-0.82x except N1024) and wins from 512, its threshold: 1.037-1.13x at 512, 1.06-1.70x
at 1,024-4,096, every cell disjoint.

## Speed gate (prereg "speed"; `gate.sh`, 3 rounds, median [min-max])

Same-day, main refbuild `a402bbb2` (main `d6f5b889` changes no runtime code). 35B on spark
(`q35pf-gate35`), 4B on spark-b (`q35pf-gate4b2`; TensorFold's image is on spark only, so the
keys split by host and each comparison stays on one).

| Key | Cell | new | main | new/main | reference | new/ref (main/ref) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| q36-35b-mlx | 8K prefill tok/s | 3,645 [3,642-3,648] | 2,727 [2,716-2,737] | **1.336** | 7,600 (TensorFold) | 0.48 (0.36) |
| q36-35b-mlx | C1 tok/s | 61.87 [61.46-62.63] | 61.62 [61.58-62.13] | 1.004 | 80.75 | 0.77 |
| q36-35b-mlx | C2 | 92.56 [91.12-92.92] | 91.92 [91.82-92.51] | 1.007 | 85.85 | 1.08 |
| q36-35b-mlx | C4 | 131.45 [131.43-131.51] | 131.10 [131.00-131.13] | 1.003 | 183.23 | 0.72 |
| q35-4b-nvfp4 | 8K prefill | 5,329 [5,318-5,348] | 4,034 [4,015-4,048] | 1.321 | 5,085 (llama-server) | 1.048 (0.79) |
| q35-4b-nvfp4 | C1 | 74.12 [73.47-74.23] | 74.13 [73.76-74.34] | 1.000 | 67.15 | 1.10 |
| q35-4b-nvfp4 | C2 | 131.42 [131.22-131.57] | 131.37 [131.22-131.94] | 1.000 | 117.50 | 1.12 |
| q35-4b-nvfp4 | C4 | 199.24 [198.56-199.42] | 198.34 [197.67-198.54] | 1.005 | 187.27 | 1.06 |

Both changed cells pass (>= 1.05, new's min above main's max); no C1/C2/C4 median below main's min.
Neighbours (`others.sh`, 8K prefill, 3 runs an arm): Qwen3.8-27B MLX 4-bit (`7a8d3e67`, spark)
new 1,020.7 [1,019.5-1,027.0] against main 1,017.9 [1,013.8-1,027.2] (1.003); Ornith 1.5
NVFP4 (`e50b5176`, spark-b) 7,016 [7,010-7,036] against 7,024 [7,012-7,035] (0.999): neither
below main's min. The 4B row measured the dequant GEMM, now gated off: the 4B ships at main's
speed (only its expert-free dense products changed).

## Quality (prereg "quality")

- **q36-35b-mlx: passes.** F17 depth and short dumps of new equal main's row for row (9,215 and
  1,023 rows, 0 differing, max |diff| 0; job `q35pf-qual35b`, spark).
- **q35-4b-nvfp4: fails** (job `q35pf-qual4b3`, spark-b), against the BF16 truth, logits.py
  compare (near tie 0.5):

| Phase | Arm | mean abs dNLL | hard mismatches | PPL delta % |
| --- | --- | ---: | ---: | ---: |
| depth | main c512 | 0.354520 | 963 | 8.4723 |
| depth | main c2048 | 0.354621 | 962 | 8.4879 |
| depth | **new c512** | 0.354737 | 970 | 8.4891 |
| short | main c512 | 0.300168 | 92 | 7.1623 |
| short | main c2048 | 0.300168 | 92 | 7.1623 |
| short | **new c512** | 0.300074 | 91 | 7.1814 |

  The bound is the larger of main's two geometries on each metric: depth fails all three (by
  1.2e-4 dNLL, 7 hard, 0.001 points of PPL), short fails PPL (by 0.019 points; dNLL and hard
  pass). For scale, llama-server's own distance (F17, same truth): depth 0.4397 / 1,333 / 15.04%,
  short 0.3624 / 115 / 11.38%. So the new products are far closer to the truth than the
  reference, but main's own geometry spread is narrow (its c512 and c2048 differ by 1e-4 on
  depth and not at all on short), so it is not a usable bound. As preregistered, the dequant GEMM
  is gated off, not re-judged after the result.

## Checks (final tree: main `d6f5b889` plus this slice, dequant GEMM gated off)

- Targeted: `decode_selected_products_test` (26, incl. the new planner gate test) and
  `decode_gpu_test` grouped/dequant cases on the workstation (sm_86) and spark-b (GB10).
- Shared `-LE 'models|timing'`: spark 5,155 of 5,155 passed (`q35pf-fset`; skip:
  `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, the core-profile case); spark-b 5,134
  passed before the job's timeout (it counted the build wait); the 25 left (ImageFusionGpu,
  ImageOpsGpu, smoke.doctor.gpu) passed in a rerun (`q35pf-bfset2`).
  An earlier spark run lost 82 GPU cases to `cudaMalloc` out of memory beside other hosts' jobs.
- Models (Qwen35, Qwen38; models-split partition): spark 14 of 14 (`q35pf-fmodels`, exclusive);
  spark-b 11 of 11 plus tokenizer 1 of 1, with 3 importer cases skipped for checkpoints not staged
  there (Qwen3.8 Flash Next NVFP4 and MLX, read with `-V`; the importer does not touch the decode
  module). Ornith has no models test of its own beyond those.
- `tools/llmp_boundaries.py`: clean, with the pipe's two shared-memory stage sizes in
  `FILE_CONSTANTS`.

## Open

- **GGML NVFP4 dequant GEMM re-gate (done by [Q35-DQ](../m35-q35dq/README.md): passed, on)** (1.32x 8K prefill on Qwen3.5-4B NVFP4, 1.048 of
  llama-server): needs a quality bound from main's measured spread over more geometries (chunks
  64-4,096 or a second seed of rows), preregistered before the run; then flip
  `kGgmlNvfp4DequantGemm`. Off the GB10 it stays off until screened there.
- Beyond this slice, against TensorFold (35B still 0.48 at 8K): a fused grouped gate+up with the
  SwiGLU in the epilogue (planner fusion for the decode module), BF16 input prepared once per
  shared input (the dense path converts it per product: ~180 ms of 2.9 s), BF16 expert outputs
  into the combine (changes bits). On the 4B, llama-server's W4A4 (FP4 activations) is a
  quality trade (a per-alias mode, D-108), not the default.
- The act-order (AffinePermuted) grouped experts on the pipe: screen before taking it there.
