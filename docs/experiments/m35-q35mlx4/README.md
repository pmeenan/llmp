<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35-MLX-PF4: Shared dense affine prefill MMA kernel & fused Add/RMSNorm/BF16 + SigmoidMul

Slice Q35-MLX-PF4 (M3.5, 2026-11-22), building on [Q35-MLX-PF3](../m35-q35mlx3/README.md)
(`cd82102d`, `q36-35b-mlx` 8K prefill 5,676 tok/s, 0.744 of TensorFold). **Status: `q36-35b-mlx` 8K
prefill 6,202.28 tok/s (1.080x main `cd82102d`, 0.838 of TensorFold, disjoint across 3 rounds),
C1/C2/C4 all slightly faster (1.005–1.009x main), `qwen38-27b-mlx` 8K prefill 1,089.58 tok/s
(1.011x main), F17 `short` and `depth` dumps pass against BF16 truth and TensorFold reference.**

## Changes

All changes are generic to the shared affine decode kernels and GGML lowering layer (D-107):

1. **Fused 4-bit bias-mode BF16 affine dense prefill MMA kernel (`AffineDensePipeKernel`):**
   - `AffineDensePipeKernel<kBf16In, kBf16Scale, kBf16Out>` (`src/kernels/decode/decode_affine.cu`,
     `launch.h`, `products.h`, `products.cc`, `implementations.cc`, `selected_products.cc`):
     - `128 x 128 x 64` tiles (`BM=128, BN=128, BK=64`, 256 threads, `kWarpsM=2, kWarpsN=4`,
       `64 x 32` per warp), 44 KiB static shared memory (`SHARED: 46080` -> 2 blocks/SM on `sm_121`,
       `STACK: 0`, `LOCAL: 0`), XOR-swizzled `A` stage (0 bank conflicts for `cp.async.cg` and
       `ldmatrix.x4`), double-buffered `af[2][4]` `ldmatrix` prefetching, `cp.async.cg` raw 4-bit
       code staging, and L2 `kGroupM = 8` CTA swizzle.
     - Direct-to-MMA `AffineDecodePairBf16` (`SHL + LOP3 + HSUB2 + HFMA2` with BF16 magic
       `0x43004300` = `128.0f`, bit-identical to `bf16(fmaf(s, q, b))` for BF16 scales/biases;
       F32 `fmaf` fallback for F16/F32 scales).
     - Dispatched from `RunDequantGemm` on `sm_121` for 4-bit bias-mode BF16 affine weights up to
       the measured crossover (`K * N <= 2^26` at `rows >= 2048`, and all shapes at `rows < 2048`;
       above 64M weights at `rows >= 2048` such as 27B MLP `K5120 N17408`, `DequantRows + cuBLAS`
       remains faster).
     - Eliminates `DequantRowsKernel` and `ConvertInputKernel` on every eligible dense affine
       projection.
   - `AffineGroupedPipeKernel` (`src/kernels/decode/decode_affine.cu`) upgraded with the same
     `AffineDecodePairBf16` (`HFMA2`) decode and `af[2][4]` `ldmatrix` double-buffering
     (bit-identical).

2. **Fused `Add + RmsNormMul + Bf16`, `RmsNormMul + Bf16`, `SigmoidMul`, and vectorized `Bf16`
   in GGML lowering (bit-identical):**
   - `AddRmsNormMulBf16VecKernel<kWriteMul, kThreads>` and
     `RmsNormMulBf16VecKernel<kWriteMul, kThreads>` (`src/kernels/ggml/llmp_fused.cu`,
     `llmp_ops.h`, `validate_ext.cc`, `recipe_entries.inc`, `lower.cc`):
     - Lowering pairs consecutive `ggml.add` + `ggml.rms_norm_mul.fused` + `llmp.bf16` (and
       standalone `ggml.rms_norm_mul.fused` + `llmp.bf16`) in the same lane/region into one
       single-pass `float4` launch preserving GGML's exact `RmsNormOrder`.
     - When the intermediate F32 `mul` tensor has `llmp.bf16` as its sole reader (`.elide`
       variants), skips writing the dead F32 norm output to DRAM.
   - `SigmoidMulVec4Kernel` (`llmp.sigmoid_mul`): pairs consecutive `ggml.unary(sigmoid)` +
     `ggml.mul` (when `sigmoid` has `mul` as its sole reader) into one vectorized `float4` launch.
   - `Bf16KernelVec4`: vectorizes standalone `llmp.bf16` (`float4 -> uint2`).

## Operator screen (`spark`, `llmp_decode_templates --case affine`, `q35mlx4-screen1` / `q35mlx4-screen2`)

All `AffineDensePipeKernel` cells verified `relative_rms: 0` (bit-identical to `TileKernel`).

| Shape (affine4 g64 MLX) | Rows | `DequantGemm` (cuBLAS) us | `AffineDensePipe.bf16` us | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `q_proj K8192 N8192` | 512 | 1,858.73 | **1,204.21** | **1.54x** |
| `v_proj K8192 N1024` | 512 | 297.54 | **220.77** | **1.35x** |
| `q_proj K8192 N8192` | 4,096 | 8,034.34 | **8,019.60** | **1.002x** |
| `v_proj K8192 N1024` | 4,096 | 1,702.72 | **1,107.73** | **1.54x** |
| `q36_qkv K2048 N8192` | 4,096 | 2,294.51 | **2,184.76** (v1) / **1,976** (v3) | **1.16x** |
| `q36_out K4096 N2048` | 4,096 | 1,312.39 | **1,182.22** (v1) | **1.11x** |
| `q27_mlp K5120 N17408` | 4,096 | **10,741.93** | 12,527.22 (v1) | 0.86x (kept on cuBLAS via `K*N > 2^26`) |

## Nsys 8K prefill census (`spark`, `q36-35b-mlx`, per 8K prefill = segment 2 / 2)

| Op | `cd82102d` (`q35mlx3-census3`) | PF4 (`q35mlx4-gate`) | Delta |
| --- | ---: | ---: | ---: |
| Add + RmsNorm + Bf16 | 151.1 ms (`k_bin_bcast<add>` + `rms_norm_f32` + `Bf16Kernel`) | **73.7 ms** (`AddRmsNormMulBf16VecKernel`) | **-77.4 ms** |
| Dense affine GEMMs + DequantRows + ConvertInput | 417.8 ms | **381.2 ms** (`AffineDensePipeKernel` only) | **-36.6 ms** |
| Routed MoE (`AffineGroupedPipeKernel` gate+up + down) | 444.3 ms | **429.7 ms** (`HFMA2` + `af[2][4]`) | **-14.6 ms** |
| Gated attention `sigmoid` + `mul` | 28.1 ms | **16.0 ms** (`SigmoidMulVec4Kernel`) | **-12.1 ms** |
| Whole 8K prefill wall (segment 2 / 2) | 1,481.3 ms | **1,329.6 ms** | **-151.7 ms** |
| Kernel launches (segment 2) | 9,429 | **7,191** | **-2,238** |

## Speed gate (`spark`, `--gpu`, 3 rounds, refbuild `01871d1662288521` = `cd82102d`)

Jobs: `q35mlx4-gate` (`q36-35b-mlx`, `SPEED=1`) and `q35mlx4-gate27b` (`qwen38-27b-mlx`,
`7a8d3e672130a1ed`). Median [min–max]:

| Key | Cell | new | main (`cd82102d`) | new/main | TensorFold | new/ref (main/ref) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `q36-35b-mlx` | 8K prefill tok/s | **6,202.28** [6,193.52–6,229.49] | 5,745.18 [5,720.78–5,748.87] | **1.080** | 7,401.56 [7,378.89–7,460.96] | **0.838** (0.776) |
| `q36-35b-mlx` | C1 tok/s | **84.14** [83.75–84.93] | 83.36 [83.18–83.38] | **1.009** | 80.79 [78.85–81.76] | **1.041** (1.032) |
| `q36-35b-mlx` | C2 tok/s | **111.82** [111.19–111.91] | 111.27 [111.17–111.85] | **1.005** | 87.01 [85.96–87.23] | **1.285** (1.279) |
| `q36-35b-mlx` | C4 tok/s | **152.79** [152.59–153.12] | 152.08 [152.05–152.20] | **1.005** | 184.54 [184.20–186.47] | **0.828** (0.824) |
| `qwen38-27b-mlx` | 8K prefill tok/s | **1,089.58** [1038.20–1091.44] | 1,078.02 [1074.06–1081.89] | **1.011** | — | — |

8K prefill on `q36-35b-mlx` gains +8.0% with completely disjoint ranges (cumulative gain over
pre-PF2: 3,838 -> 6,202 tok/s, **1.616x**; 0.513 -> **0.838** of TensorFold); C1/C2/C4 decode and
`qwen38-27b-mlx` 8K prefill all improve slightly with zero regressions.

## Quality (`spark`, `q35mlx4-qual1`, `--gpu-functional --mem 60G`)

F17 chunk-512 dumps on `q36-35b-mlx` (`docs/experiments/m35-q35pf/qual.sh`):

Against BF16 truth (`truth-Qwen3.6-35B-A3B-{short,depth}.jsonl`, `near_tie = 0.5`):

| Phase | Arm | mean abs dNLL | hard mismatches | PPL delta % |
| --- | --- | ---: | ---: | ---: |
| `depth` (9,215 rows) | `main` (`cd82102d`) | 0.345167 | 1,217 | +5.286% |
| `depth` (9,215 rows) | **`new`** | **0.344602** (-0.0006) | **1,212** (-5) | **+5.390%** (+0.104 pp) |
| `depth` (9,215 rows) | TensorFold | 0.345741 | 1,190 | +5.366% |
| `short` (1,023 rows) | `main` (`cd82102d`) | 0.317562 | 93 | +2.749% |
| `short` (1,023 rows) | **`new`** | **0.311700** (-0.0059) | **91** (-2) | **+2.899%** (+0.150 pp) |
| `short` (1,023 rows) | TensorFold | 0.316935 | 90 | +3.369% |

Against TensorFold (`reference-q36-35b-mlx-{short,depth}.jsonl`):
- `depth`: `new` is closer to TensorFold than `main` on all three metrics (`0.0729` vs `0.0748` dNLL,
  `21` vs `23` hard mismatches, `+0.023%` vs `-0.075%` PPL delta).
- `short`: `0.0735` vs `0.0704` dNLL, `4` vs `5` hard mismatches, `-0.455%` vs `-0.600%` PPL delta.

## Checks

- `decode_gpu_test --gtest_filter="*Grouped*:*Dequant*:*Affine*"` on `spark` (`q35mlx4-gate`): 15/15 passed, including new `AffineDensePipeMatchesTileAndSupportsBf16InOut` (bit-identical to `TileKernel` for F32/BF16 inputs and exact BF16 output rounding across group 32 & 64 with unaligned tails).
- `decode_selected_products_test`, `decode_selected_grouped_test`, and `planner_test --gtest_filter="*Bf16*:*Grouped*:*MoeCombine*"` on `spark` (`q35mlx4-ut2`, `--shared`): all passed.
- `python3 tools/llmp_boundaries.py`: 924 files, 0 problems (`0x43004300` registered for `src/kernels/decode/decode_affine.cu`).
- `python3 tools/llmp_headers.py`: passed.
- SDK `clang-format --dry-run --Werror` on all modified C++/CUDA files: passed.

## Remaining gap to TensorFold (`~1,330 ms` vs `~1,107 ms` wall per 8K prefill)

To cross `>= 0.909x` TensorFold (~1,218 ms wall, ~6,725 tok/s, ~110 ms remaining):
- **BF16 output on GDN `in_proj_qkv` and `in_proj_z`** (`AffineDensePipeKernel<1, 1, 1>` via
  `bf16_rows` + D-126 `NumericalSite`/`ComponentNumericalEvidence`): halves 134 MB + 67 MB F32
  writes per layer (~25–30 ms).
- **Fused BF16 output from `SigmoidMulVec4Kernel` and `GdnNormGate` directly into `o_proj` /
  `out_proj`** (`AffineDensePipeKernel<true, true>` instead of `<false, true>`): eliminates F32
  input reads on 40 layers (~35–45 ms).
- **Fused `shared_gate + shared_up + SwiGLU`** (combining the two `N=512` projections + `unary_gated_op_kernel<op_silu>`, ~10–15 ms) and **remaining ~50 ms MoE gap** (`430 ms` vs `379 ms` TensorFold).
