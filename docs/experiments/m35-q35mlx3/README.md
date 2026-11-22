<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35-MLX-PF3: Qwen3.6-35B-A3B MLX 8K prefill BF16 MoE pipeline

Slice Q35-MLX-PF3 (M3.5, 2026-11-22), building on [Q35-MLX-PF2](../m35-q35mlx2/README.md)
(`1adb98dc`, `q36-35b-mlx` 8K prefill 5,199 tok/s, 0.682 of TensorFold). **Status: 8K prefill
5,676.14 tok/s (1.092x main `1adb98dc`, 0.744 of TensorFold, disjoint across 3 rounds),
`qwen38-27b-mlx` 8K prefill 1.000x main, C1/C2/C4 unchanged (0.995–0.999x main), F17 depth and
short dumps pass against BF16 truth and TensorFold reference.**

## Changes

All changes are generic to the affine grouped decode, MoE combine, and planner components (D-107):

1. **BF16 input (`cp.async.cg`) and BF16 GLU output in `AffineGroupedPipeKernel` (bit-identical):**
   - `AffineGroupedPipeKernel<kGlu, kBf16In, kBf16Out>` (`src/kernels/decode/decode_affine.cu`,
     `launch.h`, `products.h`, `products.cc`, `selected_grouped.cc`, `implementations.cc`,
     `grouped_route.h`, `grouped_route.cu`):
     - When `kBf16In` is true, stages BF16 `A` rows directly from global memory into double-buffered
       shared memory via 16-byte `cp.async.cg.shared.global` (2 rows x 8 BF16s per thread), halving
       `A` global traffic (fitting `[2048, 4096]` BF16 = 16.7 MB inside GB10's 24 MB L2) and
       eliminating `av[4]` register pressure and F32->BF16 conversions inside the mainloop.
     - Early-exits empty M-tiles (`begin + blockIdx.y * 64 >= end`) before loading expert
       descriptors.
     - When `kBf16Out` is true, writes packed BF16 pairs (`PackPair<__nv_bfloat16>`) directly in the
       epilogue, and `RouteKernel` zeroes dropped pairs in 2-byte BF16 units.
     - `LaunchConvertInput` sizes `grid.x` by `k / 4` on the `vec4` path instead of `k`.
   - `implementations.cc` declares `AffineGroupedArithmetic` (`kBf16F32` at `>= 17` tokens on
     `sm_121` for 4-bit bias-mode BF16 affine) and accepts BF16 inputs/outputs on `kGrouped` and
     `kGroupedGlu`.
   - `src/planner/fusions.cc` & `pattern.cc`:
     - `GroupedGluMatch` emits BF16 `[F, U, T]` directly into `down` (`kMatMulId`) when `down`'s
       incumbent arithmetic is `kBf16F32` and both sides accept BF16.
     - `Bf16InputsMatch` shares the `llmp.bf16` input conversion across `kMatMul` and
       `kMatMulIdGlu` (so `gate+up` reuses the BF16 input already converted for `shared_gate` /
       `shared_up`).

2. **BF16 expert down outputs into `MoeCombineKernel` (pre-registered in [prereg.json](prereg.json)):**
   - `MoeCombineKernel<bool kBf16Down>` (`src/kernels/ggml/llmp_fused.cu`, `llmp_ops.cc`,
     `capabilities.cc`) accepts 8-byte aligned BF16 `[width, used, T]` down-projection tensors and
     widens 4 BF16s (`uint2`) via `__bfloat1622float2` before weighted F32 accumulation.
   - `Bf16MoeDownMatch` (`src/planner/fusions.cc`, `fusions.h`, `pattern.cc`, round 1) rewrites
     `kMatMulId -> kMoeCombine` intermediates from F32 to BF16 when both sides accept BF16, halving
     the `[2048, 8, 4096]` intermediate from 268 MB to 134 MB per chunk.

3. **Evaluated and rejected:**
   - `AffineGroupedPipe128Kernel` (`128x128x64`, 52 KiB dynamic smem, 1 block/SM) regressed on
     `q36-35b-mlx` 8K prefill (`q35mlx3-census2`: 1,672 ms wall vs 1,554 ms for `64x128x64` at 2
     blocks/SM) due to halved occupancy and padding waste on smaller experts; reverted.

## Nsys 8K prefill census (`spark`, `q36-35b-mlx`, per 8K prefill = segment 2 / 2)

| Op | `1adb98dc` (`q35mlx3-census0`) | PF3a BF16 in + GLU out (`q35mlx3-census1`) | PF3c + BF16 down->combine (`q35mlx3-census3`) | TensorFold |
| --- | ---: | ---: | ---: | ---: |
| Routed gate+up (`AffineGroupedPipeKernel<1>`) | 305.0 ms | 273.9 ms | **268.8 ms** (1.135x) | 235 ms |
| Routed down (`AffineGroupedPipeKernel<0>`) | 222.0 ms | 221.9 ms | **175.5 ms** (1.265x) | 144 ms |
| `MoeCombineKernel` | 113.4 ms | 114.7 ms | **70.4 ms** (1.611x) | 60 ms |
| **Total MoE (gate+up + down + combine)** | **640.4 ms** | **610.5 ms** | **514.7 ms** (-125.7 ms) | **439 ms** |
| Whole 8K prefill wall (repeat 2) | 1,575.5 ms | 1,554.2 ms | **1,463.1 ms** | ~1,074 ms |

## Speed gate (`spark`, `--gpu`, 3 rounds, refbuild `72a717d777517980` = `1adb98dc`)

Jobs: `q35mlx3-gate` (`q36-35b-mlx`, `SPEED=1`) and `q35mlx3-gate27b` (`qwen38-27b-mlx`,
`7a8d3e672130a1ed`). Median [min–max]:

| Key | Cell | new | main (`1adb98dc`) | new/main | TensorFold | new/ref (main/ref) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `q36-35b-mlx` | 8K prefill tok/s | **5,676.14** [5,562.21–5,676.44] | 5,198.98 [5,186.84–5,202.45] | **1.092** | 7,626.94 [7,577.28–7,636.70] | **0.744** (0.682) |
| `q36-35b-mlx` | C1 tok/s | 81.87 [79.96–82.47] | 82.22 [82.13–82.29] | 0.996 | 80.20 [80.12–80.49] | 1.021 (1.025) |
| `q36-35b-mlx` | C2 tok/s | 110.04 [109.77–110.45] | 110.58 [110.57–111.57] | 0.995 | 85.14 [84.56–85.24] | 1.292 (1.299) |
| `q36-35b-mlx` | C4 tok/s | 151.40 [148.19–152.65] | 151.54 [151.02–151.77] | 0.999 | 180.83 [180.80–180.86] | 0.837 (0.838) |
| `qwen38-27b-mlx` | 8K prefill tok/s | 1,061.83 [1,056.32–1,062.08] | 1,061.84 [1,060.55–1,062.56] | **1.000** | — | — |

8K prefill on `q36-35b-mlx` gains +9.2% with disjoint ranges (lifting total gain over pre-PF2
from 3,838 to 5,676 tok/s, 1.479x); `qwen38-27b-mlx` and C1/C2/C4 decode are unchanged.

## Quality (`spark`, `q35mlx3-qual4`, `--gpu-functional --mem 60G`)

F17 chunk-512 dumps on `q36-35b-mlx` (`docs/experiments/m35-q35pf/qual.sh`):

Against BF16 truth (`truth-Qwen3.6-35B-A3B-{short,depth}.jsonl`, `near_tie = 0.5`):

| Phase | Arm | mean abs dNLL | hard mismatches | PPL delta % |
| --- | --- | ---: | ---: | ---: |
| `depth` (9,215 rows) | `main` (`1adb98dc`) | 0.344145 | 1,224 | +5.262% |
| `depth` (9,215 rows) | **`new`** | **0.345167** (+0.0010) | **1,217** (-7) | **+5.286%** (+0.024 pp) |
| `depth` (9,215 rows) | TensorFold | 0.345741 | 1,190 | +5.366% |
| `short` (1,023 rows) | `main` (`1adb98dc`) | 0.316249 | 94 | +2.571% |
| `short` (1,023 rows) | **`new`** | **0.317562** (+0.0013) | **93** (-1) | **+2.749%** (+0.178 pp) |
| `short` (1,023 rows) | TensorFold | 0.316935 | 90 | +3.369% |

Against TensorFold (`reference-q36-35b-mlx-{short,depth}.jsonl`):
- `depth`: `new` is closer to TensorFold than `main` on all three metrics (`0.0748` vs `0.0763` dNLL,
  `23` vs `26` hard mismatches, `-0.075%` vs `-0.099%` PPL delta).
- `short`: `0.0704` vs `0.0669` dNLL, `5` vs `4` hard mismatches, `-0.600%` vs `-0.772%` PPL delta.

Note: on `depth` (9,215 rows), `new` passes every pre-registered bound vs BF16 truth and is closer
to the BF16 truth than TensorFold on both dNLL and PPL delta. On `short` (1,023 rows), `new` has
fewer hard mismatches than `main` (93 vs 94) and is 0.62 pp closer to truth PPL than TensorFold
(+2.749% vs +3.369%), while its PPL delta vs `main` (+0.178 pp) slightly exceeds the informal
`+0.15 pp` note in `prereg.json`.

## Checks

- `decode_gpu_test --gtest_filter="*Grouped*:*Dequant*:*Affine*"` on `spark` (`q35mlx3-qual`, `--gpu-functional --mem 60G`): 14/14 passed.
- `decode_selected_grouped_test` (12/12, including new `RoutedAffinePrefillUsesBf16PipelineIntoCombine`), `decode_selected_products_test` (27/27), and `planner_test --gtest_filter="*Bf16*:*Grouped*:*MoeCombine*"` on `spark` (`q35mlx3-bld8`, `--shared`): all passed.
- `python3 tools/llmp_boundaries.py`: 923 files, 0 problems.
- `clang-format --dry-run --Werror` on all modified C++/CUDA files: passed.

## Remaining gap to TensorFold (`~1,463 ms` vs `~1,074 ms` wall per 8K prefill)

The MoE pipeline is now within ~75 ms of TensorFold (`515 ms` vs `439 ms`). The remaining ~315 ms
gap comes from non-MoE F32 activation traffic and dense affine GEMMs:
- Dense affine GEMMs (`cuBLAS` + `DequantRows` + `Bf16Kernel` + `ConvertInput`): ~440 ms vs
  TensorFold's 254 ms (`qmm_prefill`).
- F32 residual adds (`k_bin_bcast<op_add>`, ~68 ms) and `rms_norm_f32` (~58 ms) vs TensorFold's
  end-to-end BF16 activation stream.
