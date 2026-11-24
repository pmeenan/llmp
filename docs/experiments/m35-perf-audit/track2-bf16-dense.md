<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2 (BF16 Dense): Shared Prefill & Batched Decode Optimization Report (D-142, 2026-11-23)

This report records the shared-kernel and planner optimizations, targeted kernel/operator microbenchmarks, `nsys` breakdowns, and folded interleaved ABBA (`n=3` paired blocks: `native a1 -> vllm b1 -> vllm b2 -> native a2 -> native a3 -> vllm b3`) qualification checks under [D-142](../../decisions.md) against `vLLM v0.33.0` (`llmp-vllm-reference:20261103`) on `spark` / `spark-b` (NVIDIA GB10, `sm_121`, 48 SMs).

## 1. Shared Code Changes (D-107, Zero Model-Specific Code, Exact BF16/F32 Arithmetic)

1. **`src/kernels/ggml/mul_mat_cublas.cu` (`BuildHeuristic` / `TryLaunchHeuristicLtGemm`):**
   - Expanded cuBLASLt heuristic query from 8 to 16 candidates.
   - Outside CUDA graph capture (`cudaStreamCaptureStatusNone`), benchmarks returned **Blackwell TMA (`algo_id == 67`)** candidates once per unique `(m, n, k, d_type, max_ws)` shape (1 warmup + 1 timed pass via `cudaEventRecord`) and caches the fastest valid algorithm in `LtCachedPin`.
   - Restricting autotuning to `algo_id == 67` avoids selecting Ampere `cutlass_80` (`Kernel2`) fallbacks that look fast on warm L2 during tuning but run slower on cold weights.
2. **`src/kernels/ggml/mmvq_rows.cu`, `src/kernels/ggml/capabilities.cc`, `src/kernels/ggml/validate.{h,cc}`, `src/kernels/ggml/lower.cc`, `src/kernels/ggml/recipe_entries.inc`, `src/kernels/ggml/plan_step.h`, `src/kernels/ggml/ops_ext.h` (`llmp.mul_mat.bf16_vec` + `llmp.mul_mat.mmvf_rows`):**
   - Added `llmp.mul_mat.bf16_vec` (`Bf16Vec128OneRowKernel` / `Bf16Vec128TwoRowKernel`, 256 threads/block, 128-bit `uint4` BF16 weight loads + `float4` F32 activation loads, 64-bit `int64_t` offsets, exact F32 accumulation) for non-`row_invariant` GB10 (`sm_121`) 2–4 row decode (`K >= 256`, `K % 8 == 0`, 16-byte aligned weights and input). Uses 2 rows/block when `N % 2 == 0 && K > 4096 && N <= 16384` to halve activation L2 traffic on moderate-`N`/wide-`K` shapes and 1 row/block otherwise, and handles `> 2 GiB` matrices such as large vocabulary LM heads without `INT32_MAX` byte truncation.
   - Expanded `AcceptsBf16VectorProduct` (`llmp.mul_mat.mmvf_rows`) on GB10 from `rows == 2` to `2..4` as the fallback when `llmp.mul_mat.bf16_vec` alignment/multiplicity does not apply, keeping `MulMatVecFRows` calling upstream `ggml_cuda_mul_mat_vec_f` so D-092 `SpecRowsTest` bit-identity with `MulMatVecF` is preserved.
3. **`llmp.norm_add_norm_f32` (already landed on `main` in `61e2716d`):**
   - `main` (`61e2716d`) already carries the generalized 5/6-node `llmp.norm_add_norm_f32` fusion (covering both standard post-norm-add + pre-norm F32 decode and optional `layer_scalar` mul with exact in-place alias support); that `main` implementation is kept directly on merge.
4. **`src/kernels/ggml/{llmp_ops.h,validate_ext.cc,llmp_fused.cu,recipe_entries.inc,lower.cc}` (`llmp.rms_norm_mul_rope_scale`):**
   - Fused `ggml.rms_norm_mul_rope.fused` + trailing `ggml.scale` (bias 0, non-extended NEOX/normal RoPE, `ne[0] <= 512`, `ne[0] % 4 == 0`, 16-byte aligned) into a 128-thread `GemmaNormRopeScaleKernel`, eliminating the separate `scale_f32` pass (`37.6 ms` at 4K prefill, `7.8 ms` at 1K prefill, `0.17 ms/step` at decode) and halving wasted threads for `head_dim=128`.

## 2. Targeted Kernel & Operator Microbenchmarks (`spark-b`, GB10)

### A. Baseline `nsys` Breakdown on `gemma-3-27b-it-bf16` (`track2-bf16-nsys1`)

| Phase / Workload | Dominant Kernels (Baseline) |
| --- | --- |
| 1K prefill (`1048` rows) | `nvjet` BF16 GEMMs; `NormAddNormBf16VecKernel` `40.2 ms`; `GeGluToBf16Vec8Kernel` `35.8 ms`; `rms_norm_mul_rope_f32` `18.1 ms`; `scale_f32` `7.8 ms` |
| 4K prefill (`4096` rows) | `nvjet` BF16 GEMMs `~2237 ms`; `NormAddNormBf16VecKernel` `169.1 ms`; `GeGluToBf16Vec8Kernel` `146.3 ms`; `Forward` (FA2) `90.4 ms`; `rms_norm_mul_rope_f32` `76.2 ms`; `scale_f32` `37.6 ms`; `GroupedStores` `30.3 ms`; `ConcatRowsVec4Kernel` `23.3 ms` |
| C2 pure decode | `237.61 ms/step` (`mul_mat_vec_f` `222.64 ms/step`, LM head `mul_mat_f` `11.94 ms/step`, non-GEMM `4.94 ms/step`) |
| C4 pure decode | `242.87 ms/step` (`mul_mat_f` `237.08 ms/step` = `97.7%`, non-GEMM `5.56 ms/step`) |

### B. cuBLASLt Heuristic Sweep (`algo_id == 67`, 32 MiB workspace, `track2-bf16-micro2`) vs vLLM PyTorch GEMMs (`track2-bf16-vllm-micro0`)

| Shape | M | Output | Default `algo_id=67` | Best `algo_id=67` | Speedup | vLLM PyTorch (`v0.33.0`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `g3_GateUp` (`K=5376, N=21504`) | 1024 | BF16 | `2864.5 us` | **`2216.3 us`** | **`1.292×`** | `2897.7 us` (half of `5795.3`) |
| `g3_Down` (`K=21504, N=5376`) | 1024 | F32 | `2742.6 us` | **`2565.4 us`** | **`1.069×`** | `2684.3 us` |
| `g2_GateUp` (`K=4608, N=36864`) | 1024 | BF16 | `4073.1 us` | **`3238.8 us`** | **`1.258×`** | — |
| `g3_GateUp` (`K=5376, N=21504`) | 4096 | BF16 | `9505.2 us` | **`8851.4 us`** | **`1.074×`** | `9830.6 us` (half of `19661.2`) |
| `g2_GateUp` (`K=4608, N=36864`) | 4096 | BF16 | `13556.1 us` | **`12542.7 us`** | **`1.081×`** | — |

### C. BF16 Vector Product (`M=4`, Cold DRAM Pool, `track2-bf16-gemv-micro`)

| Shape (`K × N`) | `mmvf_ref` (`256`, 32b loads) | `Bf16Vec128OneRow` (`256`, 128b) | `Bf16Vec128TwoRow` (`256`, 128b) | Selected (`llmp.mul_mat.bf16_vec`) | vLLM PyTorch (`M=4`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `g3_QKV` (`5376 × 8192`) | `393.4 us` | `397.0 us` | **`385.6 us`** | **`385.6 us`** (`TwoRow`) | `396.9 us` |
| `g3_O` (`4096 × 5376`) | `189.7 us` | **`188.7 us`** | `195.3 us` | **`188.7 us`** (`OneRow`) | `195.8 us` |
| `g3_GateUp` (`5376 × 43008`) | `2003.0 us` | **`1952.8 us`** | `1977.5 us` | **`1952.8 us`** (`OneRow`) | `2000.1 us` |
| `g3_Down` (`21504 × 5376`) | `1024.7 us` | `1029.1 us` | **`1001.6 us`** | **`1001.6 us`** (`TwoRow`) | `1016.2 us` |
| **Per-layer sum (62 layers)** | `3610.8 us` (`223.87 ms`) | `3567.6 us` (`221.19 ms`) | `3560.0 us` (`220.72 ms`) | **`3528.7 us` (`218.78 ms`)** | `3609.0 us` (`223.76 ms`) |
| `g3_Head` (`5376 × 256000`) | `11751.4 us` | **`11562.8 us`** | `11613.8 us` | **`11562.8 us`** (`OneRow`, vs `~12160 us` `mul_mat_f`) | — |

## 3. End-to-End Folded Interleaved ABBA Verification (`tools/parity_gate.py`, `spark`, `--gpu`)

Ran 3 paired interleaved blocks (`native a1 -> vllm b1 -> vllm b2 -> native a2 -> native a3 -> vllm b3`, job `track2-bf16-abba-g3-v4`, `--timeout 4800`, `--keep-cache` with explicit `posix_fadvise(DONTNEED)` before every arm) on `gemma-3-27b-it-bf16` (artifact `208ef050…`, checkpoint `google/gemma-3-27b-it@005ad340`) against `vLLM v0.33.0` (`--dtype bfloat16 --kv-cache-dtype bfloat16 --gpu-memory-utilization 0.65 --max-model-len 16384 --max-num-seqs 4 --no-enable-prefix-caching --generation-config vllm --limit-mm-per-prompt '{"image":0,"video":0}'`). 8K metrics use the warm median of repeats 1–2 (`--repeats 3 --warmup`); 1K C1/C2/C4 use `--repeats 2`.

### `gemma-3-27b-it-bf16` (`208ef050…`, `track2-bf16-abba-g3-v4`, `n=3`)

| Cell | Phase | Native (`a1 / a2 / a3`) | vLLM (`b1 / b2 / b3`) | Ratio (geomean) | 95% CI | Spread | `greedy_ok` (native / vLLM) | D-142 Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| `8K_prefill` (tok/s) | prefill | `1437.84 / 1441.05 / 1455.63` | `1443.39 / 1461.09 / 1447.64` | `0.9960×` | `[0.9723, 1.0201]` | `0.0192` | — | `unresolved` |
| `8K_decode` (tok/s) | decode | `4.141 / 4.178 / 4.176` | `4.039 / 4.027 / 4.031` | **`1.0329×`** | `[1.0164, 1.0497]` | `0.0123` | — | **`faster`** |
| `1K_C1_prefill` (tok/s) | prefill | `1356.14 / 1358.80 / 1355.14` | `1343.19 / 1338.80 / 1331.64` | **`1.0141×`** | `[1.0040, 1.0242]` | `0.0080` | — | **`faster`** |
| `1K_C1_decode` (tok/s) | decode | `4.225 / 4.227 / 4.227` | `4.083 / 4.076 / 4.077` | **`1.0362×`** | `[1.0334, 1.0390]` | `0.0020` | `true,true,true` / `true,true,true` | **`faster`** |
| `1K_C1_wall` (s) | wall | `30.813 / 30.800 / 30.803` | `31.869 / 31.919 / 31.923` | **`1.0357×`** | `[1.0327, 1.0386]` | `0.0021` | — | **`faster`** |
| `1K_C2_decode` (tok/s) | decode | `8.301 / 8.275 / 8.307` | `8.152 / 8.118 / 8.137` | **`1.0195×`** | `[1.0163, 1.0228]` | `0.0026` | `true,true,true` / `true,true,true` | **`faster`** |
| `1K_C2_wall` (s) | wall | `32.313 / 32.398 / 32.321` | `32.539 / 32.656 / 32.602` | **`1.0079×`** | `[1.0058, 1.0100]` | `0.0017` | — | **`faster`** |
| `1K_C4_decode` (tok/s) | decode | `15.740 / 15.644 / 15.628` | `15.909 / 15.779 / 15.674` | `0.9926×` | `[0.9828, 1.0025]` | `0.0077` | `true,true,true` / `true,true,true` | `unresolved` |
| `1K_C4_wall` (s) | wall | `35.181 / 35.365 / 35.367` | `34.714 / 34.932 / 35.183` | `0.9897×` | `[0.9789, 1.0007]` | `0.0080` | — | `unresolved` |

- **Progress vs baseline scorecard (`gemma-3-27b-it-bf16`):**
  - `1K_C1_prefill`: `0.883× -> 1.0141×` (**`faster`**, `+14.8%` relative gain).
  - `8K_prefill`: `0.917× -> 0.9960×` (`+8.6%` relative gain; 95% CI `[0.9723, 1.0201]`, `unresolved`, zero `slower` cells).
  - `1K_C2_decode`: `0.983× -> 1.0195×` (**`faster`**); `1K_C2_wall`: **`1.0079×`** (**`faster`**).
  - `1K_C4_decode`: `0.973× -> 0.9926×` (`+2.0%` relative gain; 95% CI `[0.9828, 1.0025]`, `unresolved`, zero `slower` cells).
  - `8K_decode` (`1.0329×`), `1K_C1_decode` (`1.0362×`), and `1K_C1_wall` (`1.0357×`) are all **`faster`**.
  - `greedy_ok: true` in every native and vLLM cell across all 3 blocks.
- **Remaining gap for follow-up (`< 0.8%` on `8K_prefill` and `1K_C4_decode`, plus `gemma-2-27b-it-bf16` ABBA):**
  - `8K_prefill` (`0.9960×`): remaining non-GEMM prefill overhead is `NormAddNormBf16VecKernel` (`169 ms` / 4K) + `GeGluToBf16Vec8Kernel` (`146 ms` / 4K) + `ConcatRowsVec4Kernel` (`23 ms` / 4K); fusing or widening vectorization there is worth `~1.5–2%` on 8K prefill.
  - `1K_C4_decode` (`0.9926×`, `~1.9 ms/step`): remaining non-GEMM overhead includes `owner_mask_range` (`0.88 ms/step`, 62 launches/step for 2 distinct sliding/full masks) and separate `gate`/`up` launches at decode.
  - `gemma-2-27b-it-bf16` (`06a4ca76…`) shares the exact same BF16 cuBLASLt autotuner (`+8.1%` at 4K, `+25.8%` at 1K on `g2_GateUp` in `track2-bf16-micro2`), `llmp.mul_mat.bf16_vec`, `llmp.norm_add_norm_f32`, and `llmp.rms_norm_mul_rope_scale` paths; a dedicated 3-block ABBA on `spark` remains to be run.

## 4. Verification & Checks

- **Cross build (`cross` preset on workstation under `hostlock shared`):** `llmp-runtime`, `planner_test`, `ggml_ext_ops_test`, `spec_rows_test` (`883/883` targets) **PASSED**.
- **Targeted unit & GPU tests on `spark` (`track2-bf16-planner`, `track2-bf16-gputests`):**
  - `planner_test --gtest_filter="*Bf16*:*Glu*:*EveryRegistered*"`: **21/21 PASSED**.
  - `ggml_ext_ops_test --gtest_filter="*Bf16*:*MulMatVec*:*NormAdd*:*NormRope*"`: **PASSED**.
  - `spec_rows_test`: **11/11 PASSED** (including `TheFloatVectorKernelsColumnsAreItsOneColumnLaunches`).
- **Static checks (workstation):** `git diff --check`, `python3 tools/llmp_boundaries.py` (948 files, 0 problems), `python3 tools/llmp_headers.py`, and SDK `clang-format-diff` all **PASSED**.
