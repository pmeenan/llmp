<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Shared 8K Prefill Optimization & Small/Medium GGUF/FP16 D-142 Qualification

Date: 2026-11-25  
Branch: `t3/optimize-shared-8k-prefill` (base `8649f4c8`)  
Hosts: `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`, 48 SMs), workstation (`cross` build + `qemu-aarch64` unit tests)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`, `-np 1` Phase 1 `speed`, `-np 4` Phase 2 `batch`)

## 1. Root-Cause Diagnosis (`nsys`, `track2-sprefill-prof3` on `spark-b`)

Baseline D-142 8K prefill gaps on small/medium GGUF & FP16 models that already beat `llama.cpp v1.0.0` on decode:
- `llama-3.2-1b-instruct-q4_k_m`: `prefill_8k` `19,880.63` vs `19,939.62 tok/s` (`0.9975×` `[0.9697, 1.0262]`, `unresolved`, `track1-small-gguf-sweep.md`).
- `qwen2.5-0.5b-instruct-fp16`: `prefill_7936` `0.7336×` `[0.7176, 0.7500]` (`slower`).
- `qwen3.5-4b-nvfp4-gguf`: `prefill_8k` `5,884.05` vs `7,186.09 tok/s` (`0.8188×`, `slower`, `track1-batch7-rerun.md`).

An `nsys` 8K prefill breakdown (`track2-sprefill-prof3`, `--gpu-functional` on `spark-b`) pinpointed four shared-path bottlenecks (all D-107 generic, zero per-model branches):

1. **Missing D=64 GQA ratios `2..7` in `Fa2BandMinRows` (`src/kernels/ggml/fa2_prefill.cu`):**
   - `Fa2BandMinRows` only listed `{64, 1, ...}`, `{64, 8, ...}`, and `{64, 16, ...}`, leaving `qwen2.5-0.5b-instruct-fp16` (`D=64, GQA=7`) and `llama-3.2-1b-instruct-q4_k_m` (`D=64, GQA=4`) on GGML's slower `flash_attn_ext_f16`:
     - `qwen2.5-0.5b-instruct-fp16`: `flash_attn_ext_f16<64, 64, 64, 1>` + `flash_attn_mask_to_KV_max` consumed **35.6%** of GPU time (`636.7 ms` / 2 runs at `chunk=4096`).
     - `llama-3.2-1b-instruct-q4_k_m`: `flash_attn_ext_f16<64, 64, 16, 4>` + `flash_attn_mask_to_KV_max` consumed **19.0%** of GPU time (`333.5 ms` / 2 runs at `chunk=4096`).
2. **Ampere `cutlass_80` fallback in `LaunchGemm` (`src/kernels/decode/dequant_gemm.cc`):**
   - `LaunchGemm` called plain `cublasGemmEx(..., CUBLAS_GEMM_DEFAULT)`, which on GB10 (`sm_121`) selected Ampere `cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_tn_align8` for **52.6% of total GPU time** (`3,062.5 ms` / 2 runs) on `qwen3.5-4b-nvfp4-gguf` (`chunk=4096`) instead of Blackwell TMA `nvjet_sm121_tss_mma` (`algo_id == 67`).
3. **`Bf16InputsMatch` restricted lone-product producer fusion to `Encoding::kAffine` (`src/planner/fusions.cc`):**
   - `Bf16InputsMatch` already verified `IncumbentArithmetic == kBf16F32` and `HasCandidate(..., {w, bf16}, ...)`, but gated lone-product producer fusion (`glu_bf16_out` / `SigmoidMulBf16` / `GdnNormGate`) on `encoding == Encoding::kAffine`, blocking `Encoding::kNvfp4` and causing **250** `ConvertInputKernel<__nv_bfloat16>` launches (**6.1%** / `355.2 ms`) and F32 `GluF32Vec4Kernel` (**8.9%** / `516.6 ms`) on `qwen3.5-4b-nvfp4-gguf`.
4. **Missing `BF16` output support for `kDequantGemm` on `kNvfp4GgmlBlocks` (`src/kernels/decode/{implementations.cc,products.cc,selected_products.cc}`, `src/planner/pattern.cc`):**
   - `LaunchGemm` already supported `CUDA_R_16BF` output and `src/runtime/numerical_evidence.cc` already carries D-126 `kGluBf16Scope` evidence for `kNvfp4` on `sm_121`, but `kNvfp4GgmlBlocks` refused `BF16` output, forcing `gate`/`up` to write F32 (`302 MiB/layer`) into `SwiGluToBf16F32Vec4Kernel` (`209.5 ms`) instead of `BF16` into `SwiGluToBf16Vec8Kernel` (`125.0 ms`, `-40.3%`, plus faster `nvjet_sm121_tst_mma` BF16-out GEMMs).

## 2. Shared Code Changes (D-107, Zero Model-Specific Logic)

1. **`src/kernels/ggml/fa2_prefill.cu`:** Added `{64, 2..7, 128, 0}` to `Fa2BandMinRows` on GB10 (`cc == 121`).
2. **`src/kernels/decode/dequant_gemm.cc` & `tools/llmp_boundaries.py`:** Added GB10 (`cc == 121`) cuBLASLt Blackwell TMA (`algo_id == 67`) heuristic autotuning (`TryLaunchHeuristicLtGemm`, `max_ws = 0`, cached per `(device, lt_h, m, n, k, ldd, ab_type, d_type)` outside CUDA graph capture, fallback to `cublasGemmEx`) with exact `CUBLAS_COMPUTE_32F` accumulation.
3. **`src/planner/fusions.cc`:** Generalized `Bf16InputsMatch` lone-product producer fusion from `Encoding::kAffine` to any quantized encoding whose `Op::kMatMul` already passed `IncumbentArithmetic == kBf16F32` and BF16-input candidate checks.
4. **`src/kernels/decode/{implementations.cc,products.cc,selected_products.cc}` & `src/planner/pattern.cc`:** Enabled `BF16` output for `kDequantGemm` on `kNvfp4GgmlBlocks` (`sm_121`, `!f16_activations`) and included `Encoding::kNvfp4` in `Bf16DenseGluMatch` (governed by existing D-126 `kGluBf16Scope` evidence in `numerical_evidence.cc`).
5. **Regression tests:** Added D64 GQA-4/GQA-7 cases to `GgmlExtOpsTest.Fa2PrefillMatchesTheReference` (`tests/unit/ggml_ext_ops_test.cc`), `BF16` output capability checks to `DecodeSelectedProducts.GgmlNvfp4DequantGemmIsGb10OnlyAndNeverTensorScaled` (`tests/unit/decode_selected_products_test.cc`), and `DecodeGpuTest.DequantGemmGgmlNvfp4SupportsBf16OutputAndHeuristicLt` (`tests/unit/decode_gpu_test.cc`).

## 3. D-142 Interleaved ABBA Results (`spark-b`, `--gpu` exclusive)

Runner: `tools/fast_abba.py --mode dual --split-phases auto --blocks 5 --repeats 1 --gen 128 --gen-long 256 --slots 4` with exact GGUF token IDs (`llama-tokenize --ids --no-bos --no-parse-special --no-escape` on `m3-reference-corpus.txt`, 16,384 IDs per model). Page cache dropped before each exclusive job by `spark-job --gpu`. `greedy_ok = true` and `cache_n_violations = 0` on all 3 models.

### Summary Verdict

| Model | `spark-job` ID (Host, Ticket) | Blocks | `greedy_ok` | `cache_n_violations` | Prefill Ratio (Before → After) | Required Cells `faster` / `slower` / `unresolved` | D-142 Verdict | `approvals.cc` |
| --- | --- | :---: | :---: | :---: | --- | :---: | --- | --- |
| `llama-3.2-1b-instruct-q4_k_m` | `track2-sprefill-abba1` (`spark-b`, `4430`) | `5/5` | **`true`** | `0` | `0.9975×` → **`1.0609×`** (`faster`) | **`5 / 0 / 0`** | **`QUALIFIED`** | `kUnresolved` → **`kQualified`** |
| `qwen2.5-0.5b-instruct-fp16` | `track2-sprefill-q25-b5` (`spark-b`, `4434`) | `5/5` | **`true`** | `0` | `0.7336×` → **`1.0441×`** (`faster`) | **`4 / 0 / 1`** (`c4_decode` `1.1382×` CI spans 1.0) | `NOT_QUALIFIED` | `kSlower` → **`kUnresolved`** |
| `qwen3.5-4b-nvfp4-gguf` | `track2-sprefill-abba1` (`spark-b`, `4430`) | `5/5` | **`true`** | `0` | `0.8188×` → **`0.9712×`** (`+22.1%`) | `3 / 2 / 0` (`prefill_8k` `0.9712×`, `decode_8k` `0.9946×`) | `NOT_QUALIFIED` | `kSlower` |

---

### 3.1 `llama-3.2-1b-instruct-q4_k_m` — **`QUALIFIED`** (`track2-sprefill-abba1`, `5/5` blocks)

- **Artifact:** `5f39b0ad2b9bc76c5bb3dd63a80e67a485f7a4b16540f34dc82ce4af212611d2`
- **Log:** `/home/pmeenan/.local/share/llmp/jobs/track2-sprefill-abba1/log`

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 21267.68 ± 86.95 | 20055.36 ± 631.30 | **1.0609×** | [1.0288, 1.0941] | 0.0646 | `faster` |
| `decode_8k` | decode | 428.17 ± 16.17 | 174.82 ± 6.30 | **2.4492×** | [2.3573, 2.5448] | 0.1618 | `faster` |
| `c1_decode` | decode | 400.87 ± 4.16 | 187.45 ± 12.64 | **2.1428×** | [1.9603, 2.3424] | 0.3519 | `faster` |
| `c2_decode` | decode | 506.54 ± 27.41 | 335.88 ± 21.12 | **1.5087×** | [1.3402, 1.6984] | 0.3085 | `faster` |
| `c4_decode` | decode | 599.50 ± 33.05 | 529.87 ± 28.49 | **1.1312×** | [1.0020, 1.2770] | 0.2732 | `faster` |
| `c1_wall_tok_s` | wall | 349.10 ± 3.01 | 175.86 ± 11.02 | **1.9885×** | [1.8346, 2.1554] | 0.3010 | `faster` |
| `c2_wall_tok_s` | wall | 428.00 ± 19.74 | 300.88 ± 16.89 | **1.4231×** | [1.2830, 1.5785] | 0.2510 | `faster` |
| `c4_wall_tok_s` | wall | 493.03 ± 22.17 | 448.26 ± 20.52 | **1.0999×** | [0.9945, 1.2163] | 0.2222 | `unresolved` |

---

### 3.2 `qwen2.5-0.5b-instruct-fp16` — **`NOT_QUALIFIED` (`kUnresolved`, 0 `slower`)** (`track2-sprefill-q25-b5`, `5/5` blocks)

- **Artifact:** `2a061cb5a6460ddf6f65fc36fd2c6abae026944cb84d14de652773dfbb4077ff`
- **Log:** `/home/pmeenan/.local/share/llmp/jobs/track2-sprefill-q25-b5/log` (prior folded run `track2-sprefill-abba1` confirmed Phase 1 `prefill_7936` `1.0430×` `[1.0284, 1.0577]` and `decode_7936` `2.7341×`, early-stopping Phase 2 on Block 1 `c4_decode` variance; `track2-sprefill-q25-b5` ran all 5 blocks with `--fail-fast 0`).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_7936` | prefill | 29974.60 ± 293.55 | 28723.50 ± 959.44 | **1.0441×** | [1.0201, 1.0686] | 0.0485 | `faster` |
| `decode_7936` | decode | 508.24 ± 38.12 | 182.94 ± 8.89 | **2.7749×** | [2.6281, 2.9299] | 0.2784 | `faster` |
| `c1_decode` | decode | 338.84 ± 3.99 | 176.26 ± 8.09 | **1.9241×** | [1.8303, 2.0227] | 0.1876 | `faster` |
| `c2_decode` | decode | 430.08 ± 25.86 | 286.37 ± 9.32 | **1.4999×** | [1.3554, 1.6598] | 0.3041 | `faster` |
| `c4_decode` | decode | 532.30 ± 61.17 | 464.84 ± 10.74 | **1.1382×** | [0.9890, 1.3099] | 0.3187 | `unresolved` |
| `c1_wall_tok_s` | wall | 313.17 ± 3.36 | 169.15 ± 7.33 | **1.8529×** | [1.7679, 1.9421] | 0.1721 | `faster` |
| `c2_wall_tok_s` | wall | 389.59 ± 21.54 | 268.35 ± 8.04 | **1.4502×** | [1.3200, 1.5934] | 0.2730 | `faster` |
| `c4_wall_tok_s` | wall | 471.86 ± 48.61 | 418.21 ± 8.95 | **1.1229×** | [0.9905, 1.2730] | 0.2826 | `unresolved` |

---

### 3.3 `qwen3.5-4b-nvfp4-gguf` — **`NOT_QUALIFIED` (`kSlower`, `+22.1%` prefill gain)** (`track2-sprefill-abba1`, `5/5` blocks)

- **Artifact:** `d73a66cd906c35d80bbb634ffa8a29b4e0b7f9e7c8f7ef8a2b42ece63162a519`
- **Log:** `/home/pmeenan/.local/share/llmp/jobs/track2-sprefill-abba1/log`
- **Note:** Under D-130, `llmp` preserves W4A16 BF16 activations (higher quality than `llama.cpp` on every F17/Q35-DQ metric) while `llama.cpp v1.0.0` defaults to lossy W4A4 (`GGML_PREC_Q4`). Remaining prefill gap is `-2.9%` (`~33 ms`); `ConvertInputKernel` after `GdnChunkedKernel` (`21.7 ms`) and `gdn.product_bf16_intermediates` for `kNvfp4` remain clean follow-ups.

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 7187.24 ± 14.10 | 7400.96 ± 101.80 | **0.9712×** | [0.9645, 0.9780] | 0.0150 | `slower` |
| `decode_8k` | decode | 68.58 ± 0.36 | 68.95 ± 0.67 | **0.9946×** | [0.9898, 0.9995] | 0.0100 | `slower` |
| `c1_decode` | decode | 73.12 ± 0.17 | 69.79 ± 1.20 | **1.0478×** | [1.0310, 1.0649] | 0.0346 | `faster` |
| `c2_decode` | decode | 132.25 ± 3.46 | 125.46 ± 2.38 | **1.0540×** | [1.0261, 1.0826] | 0.0600 | `faster` |
| `c4_decode` | decode | 220.94 ± 1.54 | 198.25 ± 2.26 | **1.1145×** | [1.1030, 1.1261] | 0.0227 | `faster` |
| `c1_wall_tok_s` | wall | 66.80 ± 0.12 | 64.18 ± 1.04 | **1.0410×** | [1.0247, 1.0575] | 0.0321 | `faster` |
| `c2_wall_tok_s` | wall | 112.77 ± 0.68 | 108.46 ± 1.92 | **1.0398×** | [1.0283, 1.0514] | 0.0240 | `faster` |
| `c4_wall_tok_s` | wall | 173.08 ± 1.07 | 158.28 ± 1.54 | **1.0935×** | [1.0820, 1.1052] | 0.0220 | `faster` |

## 4. Verification & Checks

- **Cross build (`cross`, workstation under `hostlock shared`):** `llmp-runtime`, `planner_test`, `decode_selected_products_test`, `decode_gpu_test`, `ggml_ext_ops_test`, `approvals_test` **PASSED**.
- **Unit tests (`qemu-aarch64`, workstation):** `planner_test --gtest_filter='*Bf16*:*Glu*:*EveryRegistered*'` (**24/24 PASSED**), `decode_selected_products_test --gtest_filter='DecodeSelectedProducts.*'` (**25/25 PASSED**), `approvals_test` (**PASSED**).
- **GPU tests (`spark-b`, `track2-sprefill-gputests`, `--gpu-functional --mem 12G`):** `decode_gpu_test --gtest_filter="*DequantGemm*"` (**2/2 PASSED**), `ggml_ext_ops_test --gtest_filter="*Fa2*"` (**6/6 PASSED**, 31/31 `Fa2PrefillMatchesTheReference` cases including D64 GQA-4 & GQA-7 with NMSE `~7.8e-8 <= 5e-4`).
- **Static checks (workstation):** `python3 tools/llmp_boundaries.py` (967 files, 0 problems), `python3 tools/llmp_headers.py` (pass), `git diff --check` (clean), `clang-format`.
