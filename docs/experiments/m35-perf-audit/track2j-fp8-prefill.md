<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2J: FP8 8K Prefill Optimization (`bf16_glu_inputs`, `gdn_chunk_bf16_out_fp8`, 1-pass `RmsNormQuantize`)

Date: 2026-11-27  
Base commit (`main`): `41b385d3` (prebuilt baseline `/tmp/llmp-main/66e951a0/llmp-runtime`)  
Host: `spark` (`spark-c4e2`, NVIDIA DGX Spark, GB10 `sm_121a`, Ubuntu 24.04.5, NVIDIA 580.178.04, kernel 7.0.0-1025-nvidia)  
Artifact: `qwen3.8-27b-fp8` (`d79f7cffd301f8e54cdfa44f16bc9e1a03abd84e47abe5899c75bde4da96c744`, `28.77 GiB`)

## 1. Root Cause (`nsys` 8K Prefill Kernel Census)

Profiling `qwen3.8-27b-fp8` 8K prefill (`prefill_chunk = 4096`, job `t2j-fp8pf-prof3`) against `main` (`66e951a0`) showed three shared-path DRAM-bandwidth bottlenecks across the two 4,096-row chunks (~3,695 ms GPU busy):

1. **F32 `gate`/`up` MLP intermediates into `fp8::GluQuantizeKernel`** (`1,176.4 ms` `gate`+`up` FP8 GEMM + `352.8 ms` `GluQuantizeKernel` = `1,529.2 ms`, 41.4% of prefill): `Q27-NV4-BF16` implemented BF16 `gate`/`up` outputs and `GluQuantizeBf16` for NVFP4, and added `WideBf16`/`NarrowBf16` to `fp8_gemm.cu` for GDN `qkv`/`z`, but left FP8 MLP `gate`/`up` writing F32 (`570 MB/layer`) into F32 `fp8::GluQuantizeKernel`.
2. **F32 `GdnChunkedKernel` epilogue into `fp8::QuantizeKernel`** (`190.3 ms` `GdnChunkedKernel<8,2,2,false>` + `53.8 ms` `QuantizeKernel` = `244.1 ms`): `gdn_chunk_bf16_out` only matched BF16-rounding `MatMul`s, leaving FP8 GDN `out_proj` (`MatMul` / `fused.mul_mat_add`) reading F32 (`100 MB/call`).
3. **Two-pass input reads in `fp8::RmsNormQuantizeKernel`** (`131.0 ms` across `<0>` and `<2>`): `RowScale` read `x` from DRAM (`84 MB/call`) to compute `sum(x^2)`, then the quantization loop re-read `x` from DRAM a second time despite identical `float4` thread mapping for all `k <= 16384`.

## 2. Changes (Shared Path, D-107, D-126)

1. **BF16 FP8 `gate`/`up` & `fp8::GluQuantizeBf16`** (D-126 `NumericalChange::kBf16ProductInputAndResult` on `ffn.glu` `gate`/`up` `kFp8Scaled` weights, `sm_121`):
   - Added `fp8::GluQuantizeBf16` (`GluQuantizeBf16Kernel<F>`) in `src/kernels/decode/fp8_glu.cu` and `fp8_gemm.h`.
   - Extended `RunFp8Gemm` (`src/kernels/decode/products.cc`), `AcceptsDeclaredGemm` / `Template::kFp8GluGemm` (`src/kernels/decode/implementations.cc`), `ShapeSingle` (`src/kernels/decode/selected_products.cc`), `Bf16GluInputsMatch` (`src/planner/pattern.cc`), and `ffn.glu` (`src/components/ffn.cc`) to accept BF16 `gate`/`up` from `kPreparedFp8Product` / `kMatMul`.
2. **BF16 GDN chunk output into `fp8::QuantizeBf16`** (D-126 `NumericalChange::kBf16ProductInputAndResult` on `attention.gdn` `output_gate=silu` `output` `kFp8Scaled` weights, `sm_121`):
   - Added `fp8::QuantizeBf16` (`QuantizeBf16Kernel`) in `src/kernels/decode/fp8_gemm.cu` and `fp8_gemm.h`.
   - Extended `RunFp8Gemm`, `AcceptsFp8Plain`, `Template::kFp8Gemm`/`kFp8GemmAdd`, and `ShapeSingle` for plain BF16 inputs.
   - Added round-3 pattern `gdn_chunk_bf16_out_fp8` (`src/planner/fusions.cc`, `src/planner/pattern.cc`) rewriting gated `kGdnChunk` feeding an FP8 `MatMul` or `fused.mul_mat_add` to BF16 output (`GdnChunkedKernel<8,2,2,true>`), and added `kMatMulAdd` numerical product-site resolution in `src/planner/pattern.cc` and `src/planner/select.cc`.
3. **Single-pass register caching in `fp8::RmsNormQuantizeKernel`** (bit-identical, `src/kernels/decode/fp8_glu.cu`):
   - Cached `float4 cached[4]` during `RowScale` for vectorized orders (`k <= 16384`), eliminating the second DRAM read of `x`.

## 3. Measured Results (`spark`, `--gpu-functional`, `qwen3.8-27b-fp8`)

### Exact 8,192-token Prefill (`t2j-fp8pf-exact7`, 3 warm repeats, 0 cached)

| Arm | Median (tok/s) | Repeats (tok/s) | Wall (s) | Speedup |
| --- | ---: | --- | ---: | ---: |
| `main` (`66e951a0`) | 2,149.95 | [2,149.95, 2,156.87, 2,144.25] | 3.8103 | 1.0000× |
| Track 2J (`new`) | **2,315.19** | [2,320.14, 2,315.19, 2,297.59] | **3.5384** | **1.0769× (+7.69%, disjoint)** |

Kernel-level breakdown (`t2j-fp8pf-profnew` vs `t2j-fp8pf-prof3`, two 4,096-row chunks):
- `gate`+`up` FP8 GEMM: `4.668 ms` → `4.278 ms` avg (`-98.3 ms` over 252 calls)
- `fp8::GluQuantize` (`kSwiGlu`): `2.800 ms` → `1.456 ms` avg (`-169.3 ms`, `1.92×`, `246.4 GB/s`)
- GDN `out_proj` `fp8::Quantize`: `0.561 ms` → `0.313 ms` avg (`-23.8 ms`, `1.79×`, `243.8 GB/s`)
- `RmsNormQuantizeKernel` register caching: `-23 ms` (`2,300.21` → `2,315.19 tok/s`)
- Activation workspace: `1.02 GiB` → `0.92 GiB` (`-100 MiB`)

### Quality Verification (`t2j-fp8pf-exact7`, `m3-reference-corpus.txt`, 4,775 targets)

| Metric | `main` (`66e951a0`) | Track 2J (`new`) | Delta / Verdict |
| --- | ---: | ---: | --- |
| Perplexity (4,775 targets) | 8.090244 | 8.092516 | **+0.0281%** (`<= 2.0%`) |
| Mean `|dNLL|` | — | 0.054094 | **PASS** (`<= 0.200`) |
| Hard (`>= 0.5`) | — | 9 / 4,775 (0.19%) | **PASS** |
| Top-1 agreement | — | 4,683 / 4,775 (98.07%) | **PASS** |
| 32-token greedy decode (`t2j-fp8pf-ab5`) | exact | exact | **PASS** |

## 4. Verification

- `planner_test`: 179/179 PASSED (`spark`, `t2j-fp8pf-exact6`)
- `fp8_glu_gpu_test`: 7/7 PASSED, including `Bf16QuantizeAndGluQuantizeMatchF32OfBf16Values` bit-exact (`spark`, `t2j-fp8pf-exact6`)
- `fp8_shared_gpu_test`: PASSED (`spark`, `t2j-fp8pf-exact6`)
- `decode_selected_products_test`: 28/28 PASSED (`spark`, `t2j-fp8pf-exact6`)
- `component_admission_test --gtest_filter=*Numerical*`: 10/10 PASSED (`spark`, `t2j-fp8pf-exact7`)
- `python3 tools/llmp_boundaries.py`: 0 problems
