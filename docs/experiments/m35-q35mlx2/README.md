<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35-MLX-PF2: Qwen3.6-35B-A3B MLX 8K prefill optimization

Slice Q35-MLX-PF2 (M3.5, 2026-11-21), following [Q35FUSE](../m35-q35fuse/README.md) (Qwen3.6-35B-A3B
MLX 4-bit `q36-35b-mlx` at 3,901 tok/s, 0.513 of TensorFold). **Status: 8K prefill 5,108 tok/s
(1.331x main, 0.683 of TensorFold, disjoint across 3 rounds), Qwen3.8-27B MLX 8K prefill 1.029x main
(disjoint), C1/C2/C4 unchanged, F17 depth and short dumps bit-identical to main (0 differing rows).**

## Changes

Both optimizations are generic to the affine/dequant decode components (D-107) and 100% bit-preserving:

1. **`AffineGroupedPipeKernel<kGlu>` (`src/kernels/decode/decode_affine.cu`, `src/kernels/decode/products.cc`):**
   - Replaces `GroupedPipeKernel<AffineSplit, kGlu>` for 4-bit bias-mode BF16-activation affine
     experts (`bits == 4`, `!zero_point`, `!f16_activations`, `group == 32` or multiple of 64,
     `K % 64 == 0`) at 64-row tiles (`LaunchAffineGrouped` gated on `sm_121` via `PipeTaken`,
     `LaunchAffineGroupedGlu` on `sm_80+`).
   - `64 x 128 x 64` tiles (`BM=64, BN=128, BK=64`, 256 threads, `kWarpsM=1, kWarpsN=8`):
     - Stages raw 4-bit codes via `cp.async.cg.shared.global` (16 bytes/thread = 32 bytes/row, full
       DRAM sector) into double-buffered 48-byte-strided shared memory (zero bank conflicts, 16-byte
       aligned), completely overlapped with the 32 `mma.sync.m16n8k16` instructions per `BK=64` step.
     - Issues F32 input `float4` loads and scale/bias loads before the MMA loop (eliminating the
       synchronous decode stall in `GroupedPipeKernel` where `D::Load` consumed loads before MMA) and
       converts/commits them to the next stage after MMA.
     - Decodes 4-bit codes directly from shared memory into `mma.sync` `B` operand registers (no
       decoded BF16 `bs` shared-memory buffer, no `ldmatrix` for B, and with `kWarpsM=1` zero
       duplicate weight decode across warps; `scale`/`bias` loaded once per group of 64 or 32).
     - Launches grid as `dim3(Blocks(N), GroupedPipeSplit(pairs, experts), experts)` (`e = blockIdx.z`,
       `m_tile = blockIdx.y`, `n_block = blockIdx.x`) so all M-tiles and N-blocks of one expert
       execute back-to-back while its weights stay hot in L2 (instead of streaming all 256 experts'
       weights from DRAM once per M-tile).
     - Epilogue hoists `pair_out` lookups per row and `RowScale`, and writes 8-byte aligned `float2`
       pairs where aligned.
   - Arithmetic is bit-for-bit identical to `TileKernel<AffineSplit, 64, true, true>` and
     `GroupedPipeKernel<AffineSplit, kGlu>`: same `FromFloat<__nv_bfloat16>` roundings, same
     `fmaf(s, q, b)` decode, same ascending-`k` `m16n8k16` MMAs, same `RowScale` and
     `GgmlFastSwiGlu` epilogue.

2. **Shared BF16 input conversion for `kDequantGemm` + vectorized `ConvertInputKernel`:**
   - `ConvertInputKernel<T>` (`src/kernels/decode/decode_affine.cu`) vectorizes contiguous aligned
     non-permuted inputs (`float4` load -> `uint2` store).
   - `Template::kDequantGemm` (`implementations.cc`, `products.h`, `products.cc`, `selected_products.cc`)
     declares `ProductArithmetic::kBf16F32` for non-permuted BF16-activation weights (`AffineSplit`,
     `Nvfp4GgmlBlocks`) and accepts contiguous BF16 inputs directly (`Product::x_bf16`), skipping
     `ConvertInputKernel` and its input scratch.
   - `Bf16InputsMatch` (`src/planner/fusions.cc`) shares one `llmp.bf16` conversion across sibling
     quantized products reading the same F32 input (`products.size() >= 2`; lone quantized products
     keep their transient-scratch conversion, and dense BF16 weights keep existing behavior).

## Operator screen (`spark`, `llmp_decode_templates`, 16 reps x 3 batches, median us)

All cells verified `relative_rms: 0` (bit-identical to `TileKernel` / `GroupedPipeKernel`).

| Case | Shape (affine4 g64) | Rows | Incumbent (us) | New (us) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `grouped_glu` (fused) | K2048 N512, 8 of 256 | 256 | 2,099.66 | 1,147.71 | **1.83x** |
| `grouped_glu` (fused) | K2048 N512, 8 of 256, skewed | 256 | 2,002.97 | 1,148.11 | **1.74x** |
| `grouped_glu` (fused) | K2048 N768, 8 of 128 | 256 | 1,611.09 | 870.60 | **1.85x** |
| `grouped_glu` (fused) | K4096 N1536, 8 of 128 | 256 | 6,804.73 | 4,368.76 | **1.56x** |
| `grouped_glu` (fused) | K2048 N512, 8 of 256 | 4,096 | ~7,928 (2 pipes pre-swap) | 3,389.19 | **2.34x vs 2 pipes** |
| `grouped_glu` (fused) | K2048 N512, 8 of 256, skewed | 4,096 | ~7,198 (2 pipes pre-swap) | 3,383.82 | **2.13x vs 2 pipes** |
| `grouped_prefill` (pipe vs tiles) | K2048 N512, 8 of 256 | 4,096 | 5,838.79 (tiles) | 2,310.36 | **2.53x vs tiles** |
| `grouped_prefill` (pipe vs tiles) | K512 N2048, 8 of 256 | 4,096 | 5,672.55 (tiles) | 2,756.84 | **2.06x vs tiles** |
| `grouped_prefill` (pipe vs tiles) | K2048 N1536, 8 of 128 | 4,096 | 14,962.02 (tiles) | 4,931.08 | **3.03x vs tiles** |
| `grouped_prefill` (pipe vs tiles) | K768 N2048, 8 of 128 | 4,096 | 7,725.65 (tiles) | 3,026.68 | **2.55x vs tiles** |

(Jobs on `spark`: `q35mlx-base-bench`, `q35mlx-bench1`, `q35mlx-bench2`.)

## Speed gate (`spark`, `q35mlx-gate`, `--gpu`, 3 rounds, refbuild `af40717b3a60`)

Folded into one exclusive `--gpu` job: 3 rounds of `docs/experiments/m35-q35c9/gate.sh q36-35b-mlx`
(`SPEED=1`, alternating new / main / TensorFold) followed by 3 rounds of
`docs/experiments/m35-q35pf/others.sh` on `qwen38-27b-mlx` (`7a8d3e67`). Median [min-max]:

| Key | Cell | new | main (`af40717b`) | new/main | TensorFold | new/ref (main/ref) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `q36-35b-mlx` | 8K prefill tok/s | 5,108.15 [5,098.24–5,163.27] | 3,837.89 [3,806.39–3,854.20] | **1.331** | 7,481.11 [7,475.84–7,514.47] | **0.683** (0.513) |
| `q36-35b-mlx` | C1 tok/s | 82.26 [80.97–83.12] | 82.73 [81.67–83.80] | 0.994 | 80.56 [78.05–81.23] | 1.021 (1.027) |
| `q36-35b-mlx` | C2 tok/s | 110.04 [109.09–111.08] | 111.00 [109.80–111.81] | 0.991 | 85.72 [84.34–86.67] | 1.284 (1.295) |
| `q36-35b-mlx` | C4 tok/s | 149.63 [148.73–150.87] | 150.03 [149.27–150.55] | 0.997 | 181.08 [181.06–183.47] | 0.826 (0.829) |
| `qwen38-27b-mlx` | 8K prefill tok/s | 1,058.52 [1,047.81–1,067.43] | 1,028.79 [1,027.03–1,029.59] | **1.029** | — | — |

8K prefill on `q36-35b-mlx` passes with +33.1% and disjoint ranges; `qwen38-27b-mlx` gains +2.9%
with disjoint ranges from shared BF16 input conversion; C1/C2/C4 decode stay at main's speed.

## Quality (`spark`, `q35mlx-qual`, `--gpu-functional --mem 60G`)

F17 dumps of new vs main (`af40717b3a60`) on `q36-35b-mlx` (`docs/experiments/m35-q35pf/qual.sh`):
- `short`: 1,023 rows, **0 differing**, `max_abs = 0.0`.
- `depth`: 9,215 rows, **0 differing**, `max_abs = 0.0`.

## Checks

- `decode_gpu_test --gtest_filter="*Grouped*:*Dequant*:*Affine*"` on `spark` (`q35mlx-ut2`, `--gpu-functional --mem 8G`): 14/14 passed (including bitwise `GroupedProductsOfEveryDecoder`).
- `decode_selected_products_test` (27/27, including new `AffineDequantGemmSharesBf16InputAcrossSiblingProducts`), `decode_selected_grouped_test`, and `planner_test --gtest_filter="*Bf16*:*Grouped*"` on `spark` (`q35mlx-build4`, `q35mlx-ut8`, `--shared`): all passed.
- `python3 tools/llmp_boundaries.py`: 923 files, 0 problems (`4608` and `6144` stage sizes registered for `src/kernels/decode/decode_affine.cu`).

## Open

Remaining gap to TensorFold (5,108 vs 7,481 tok/s, ~1,603 ms vs ~1,095 ms wall per 8K prefill):
- **BF16 input into `AffineGroupedPipeKernel` (`cp.async` A directly)** and **BF16 GLU output into the down product** (bit-identical since both grouped products already round their inputs to BF16; cuts A global traffic in half and removes all F32->BF16 conversions inside `AffineGroupedPipeKernel`).
- **BF16 expert outputs into MoE combine** (changes bits, requires a pre-registered quality gate; halves the ~537 MB/layer F32 down-projection writes and ~118 ms combine reads).
- **Screening `AffineGroupedPipeKernel` / `kGroupedGlu` on other formats** (NVFP4, act-order affine).
