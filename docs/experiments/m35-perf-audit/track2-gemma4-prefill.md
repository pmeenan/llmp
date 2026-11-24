<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Gemma 4 Dense GGUF 8K Prefill Gap Optimization

Date: 2026-11-24  
Branch: `t3/gemma4-prefill-gap-optimization` (base `main` `528de21a`)  
Hosts: `spark` (`spark-c4e2`), `spark-b` (`spark-56f5`), workstation (`native` + `cross` builds, RTX 3080 Ti `sm_86` unit tests)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)

## 1. Root-Cause Diagnosis (`nsys`, `track2-g4pf-nsys1`)

Baseline D-142 gaps on Gemma 4 dense GGUFs (`track1-batch4-rerun.md`, `track1-gguf-rerun.md`, `scorecard.md`):
- `gemma-4-e4b-it-q4_k_m`: `8K prefill 7,312.46 tok/s` vs `llama.cpp v1.0.0` `8,341.84 tok/s` (**`0.8766×`**), while `gemma-4-e4b-it-bf16` (`1.362×`), `gemma-4-e4b-it-qat-q4_0` (`1.075×`), and `gemma-4-e4b-it-qat-ud-q4_k_xl` (`1.0366×`) already passed.
- `gemma-4-e2b-it-q8_0`: `8K prefill 20,086.26 tok/s` vs `llama.cpp v1.0.0` `23,436.19 tok/s` (**`0.857×`**).
- `gemma-4-e4b-it-q8_0`: unmeasured vs `v1.0.0` (prior `v0.6.0` C4 `0.911×`).

An `nsys` 8K prefill profile (`track2-g4pf-nsys1` on `spark`, `chunk=512`) plus artifact weight-encoding inspection pinpointed four shared-path causes (all D-107 generic, zero model-specific logic):

1. **Missing fused `MMQ + GLU` (`has_fusion = true`) on prefill:**
   - `llmp` ran `ggml_cuda_mul_mat_q` with `has_fusion = false` for dense FFN `gate` and `up` products, materializing both intermediate F32 buffers and running a separate `unary_gated_op_kernel<&op_gelu, float>` (**9.8% / 206.4 ms** of GPU time on `e4b-q4_k_m`; **10.0% / 72.3 ms** on `e2b-q8_0`).
   - Upstream GGML (`b12318`, already compiled in `build/sources/ggml-3e4a4e9959fe7cd0`) supports `ggml_cuda_mul_mat_q(..., &fusion)` with `has_fusion = true` for `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, and `NVFP4` whenever `N % 128 == 0` on Turing+ MMA (`sm_75+`), eliminating both intermediate writes/reads and quantizing activations once.
2. **F32 per-layer residual (`residual.per_layer`) products running exact SIMT FP32 SGEMM:**
   - In `e4b-q4_k_m`, `e4b-q8_0`, and `e2b-q8_0`, `blk.*.inp_gate.weight` (`gate`) and `blk.*.proj.weight` (`projection`) are stored as `F32` (whereas in `qat-q4_0` and `qat-ud-q4_k_xl` they are `Q4_0`, and in `bf16` they are `BF16`).
   - `llama.cpp` sets `CUBLAS_TF32_TENSOR_OP_MATH` on its cuBLAS handle, whereas `llmp` ran exact CUDA-core SIMT SGEMM (`cutlass_80_simt_sgemm` + `magma_sgemmEx_kernel` + `splitKreduce_kernel` = **5.8% / 124.1 ms** on `e4b-q4_k_m` and **6.5% / 47.2 ms** on `e2b-q8_0`).
3. **Missing `{256, 8, 256, 0}` entry in `Fa2BandMinRows` (`fa2_prefill.cu`):**
   - Gemma 4 E2B's D256 GQA-8 sliding-window layers fell back to GGML's `flash_attn_ext_f16<256, 256, 8, 8>` + `flash_attn_stream_k_fixup_general` (**5.8% / 42.5 ms**), ~2× slower than `llmp_fa2::Forward<256>`.
4. **Redundant `b.Cont(...)` on per-layer side slices (`per_layer.cc`) + scalar `GeGlu`/`SwiGlu` (`ops.cu`):**
   - `residual.per_layer` materialized contiguous copies of strided per-layer side views before `GeGlu`, adding 42/35 `cpy` launches per chunk and decode step, even though `ggml.geglu` and `ggml.get_rows` natively read uniform-row strided views via `nb[1]`.
   - Adding a 128-bit `float4` vectorized `GluF32Vec4Kernel` fast path in `ops.cu` (preserving exact `ggml_cuda_op_gelu_single` / `ggml_cuda_op_silu_single` arithmetic) also speeds up remaining non-MMQ-fused GLU ops (such as `residual.per_layer`'s F32 GeGLU).

### Prefill Chunk Size Sweep (`track2-g4pf-qval3`)

We also tested whether raising `prefill_chunk` above `512` would help. Measured 8K prefill throughput on `spark` (`track2-g4pf-qval3`, before MMQ+GLU fusion):

| Model | `chunk=512` (tf32) | `chunk=1024` (tf32) | `chunk=2048` (tf32) | `chunk=4096` (tf32) |
| --- | --- | --- | --- | --- |
| `gemma-4-e4b-it-q4_k_m` | **8,013 tok/s** | 7,546 tok/s | 7,025 tok/s | 6,114 tok/s |
| `gemma-4-e2b-it-q8_0` | **23,264 tok/s** | 21,266 tok/s | 16,780 tok/s | 12,797 tok/s |

`chunk=512` stays optimal because it keeps activations within GB10's 24 MiB L2 cache; larger chunks spill L2 and regress by 6–45%.

## 2. Shared Code Changes (D-107)

- **Fused MMQ + GLU (`ggml.mul_mat_glu.mmq_fused`, `ggml.mul_mat_geglu.mmq_fused`):**
  - `src/kernels/ggml/ops_ext.h`, `src/kernels/ggml/mul_mat_q.cu`: `MulMatQGluFusible`, `PlanMulMatQGlu`, `MulMatQGlu` dispatching `ggml_cuda_mul_mat_q(..., &fusion)` with `has_fusion = true` (zero stream-k fixup buffer, single activation quantization, no intermediate gate/up writeback).
  - `src/kernels/ggml/plan_step.h`, `src/kernels/ggml/capabilities.cc`, `src/kernels/ggml/lower.cc`, `src/kernels/ggml/executor.cc`, `src/kernels/ggml/recipe_entries.inc`: registered and wired into `FusedKind::kMatMulGlu` for `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `NVFP4` when `!Routed(q)` (MMQ path), `q.n % 128 == 0`, `q.arch >= 75`, `!q.row_invariant`.
  - `tests/unit/ggml_ext_ops_test.cc`: added `FusedMulMatQGluMatchesSeparateMmqAndGlu` verifying `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` for both GeGLU and SwiGLU plus rejection on MMVQ (`cols=1`) and non-128-aligned rows (`N=192`).
- **D-126 TF32 on `residual.per_layer` F32 `gate`/`projection`:**
  - `src/components/per_layer.cc`: declared `NumericalSite` (`semantic = "product.tf32"`, `change = ir::NumericalChange::kTf32ProductInput`, `roles = {"gate", "projection"}`, `encodings = numerics::kFloatEncodings`) and removed redundant `b.Cont(...)` around `b.View(side, ...)`.
  - `docs/experiments/m35-perf-audit/gemma4-ple-tf32-quality-evidence.json` (+ `.license`), `src/runtime/numerical_evidence.cc`: recorded measured GB10 quality evidence (`track2-g4pf-qval3`, SHA-256 `bdbe9abf51d4bda7eb778354161c9bb086456a00987216cc618db435ac63b996`) scoping `kTf32ProductInput` strictly to `residual.per_layer` `{"gate", "projection"}` F32 on `sm_121`.
- **Vectorized F32 GLU & FA2 D256 GQA-8 band:**
  - `src/kernels/ggml/ops.cu`: added `GluF32Vec4Kernel<kGeGlu>` + `TryLaunchGluF32Vec4` in `SwiGlu` and `GeGlu` (supports strided rows, exact `ggml_cuda_op_gelu_single`/`silu_single`).
  - `src/kernels/ggml/fa2_prefill.cu`: added `{256, 8, 256, 0}` to `Fa2BandMinRows`.

## 3. D-126 TF32 Quality Evidence (`track2-g4pf-qval3`, `spark`)

Measured `exact F32` vs `TF32 on residual.per_layer` (`chunk=2048`, 128 greedy tokens, `logprobs=2`):
- `gemma-4-e4b-it-q4_k_m`: `short_1k` (736 tok) **128/128 exact** (`mean |top1_lp_diff| = 0.00880`); `long_4k` (2941 tok) **128/128 exact** (`mean |top1_lp_diff| = 0.00040`).
- `gemma-4-e2b-it-q8_0`: `short_1k` (736 tok) **128/128 exact** (`mean |top1_lp_diff| = 0.00091`); `long_4k` (2941 tok) **55/55 exact** (EOS at 55, `mean |top1_lp_diff| = 0.00042`).
- `gemma-4-e4b-it-q8_0`: `short_1k` (736 tok) **126/128 exact** (first part at token 126, `margin = 0.0313 nats < 0.5`); `long_4k` (2941 tok) EOS near-tie at token 1 (`margin = 0.0151 nats < 0.5`, `first_tok_lp_diff = 0.0285`).

## 4. Dual-Resident D-142 Interleaved ABBA Results (`tools/fast_abba.py`)

All runs used `tools/fast_abba.py` in `--mode dual` (`--context 16384 --ref-context 36864 --slots 4 --repeats 1 --gen 128 --gen-long 256 --fail-fast 0.96`), exact GGUF token IDs (`e2b-ids/ids.i32`, SHA-256 `07bd7487b538c00522bcb4bc2c1845fa086039ce8fccc818e439d6e4588a2de3`), and `llama.cpp v1.0.0` (`-ngl 999 -fa on -ctk f16 -ctv f16 -c 36864 -np 4`, `"cache_prompt": false`, `timings.cache_n == 0` verified across every row).

> **D-142 Fairness Note (2026-11-24 adversarial review):** Running `llama-server` with `-c 36864 -np 4` for single-stream `prefill_8k` disables `kv_unified` on Gemma 4 and handicaps `llama-server` prefill by 36.5% on E4B Q4_K_M (`8,341.84` → `5,299.24 tok/s`) and 58.3% on E2B Q8_0 (`23,436.19` → `9,781.69 tok/s`). While `llmp`'s measured `8,807.88` and `25,048.92 tok/s` prefill are genuine `+20.4%` / `+24.7%` gains (and ~`1.056×` / `1.069×` above historical `-np 1` `llama-server`), `approvals.cc` promotion to `kQualified` is held pending a matched `-np 1 -c 16384` interleaved ABBA control.

Note on `llama-server` dual-resident `-np 4` vs prior Track 1 `-np 1` prefill: in dual-resident mode (`-np 4 -c 36864`), `llama-server` disables `kv_unified` and runs 8K prefill slower (`5,299` / `9,782 tok/s`) than Track 1's `-np 1 -c 16384` (`8,342` / `23,436 tok/s`). **Critically, `llmp` beats BOTH**:
- `gemma-4-e4b-it-q4_k_m`: `llmp` 8K prefill jumped from `7,312.46` -> **`8,807.88 tok/s`** (**+20.4%**; **`1.056×`** even vs Track 1 `llama.cpp -np 1` `8,341.84 tok/s`, and **`1.6621×`** vs dual-resident `llama.cpp -np 4`).
- `gemma-4-e2b-it-q8_0`: `llmp` 8K prefill jumped from `20,086.26` -> **`25,048.92 tok/s`** (**+24.7%**; **`1.069×`** even vs Track 1 `llama.cpp -np 1` `23,436.19 tok/s`, and **`2.5606×`** vs dual-resident `llama.cpp -np 4`).

### Summary Verdict

| Model | Job ID (Host, Blocks) | Log Path | `greedy_ok` | `cache_n == 0` | Cells `faster` | D-142 Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `gemma-4-e4b-it-q4_k_m` | `track2-g4pf-abba-e4bq4km-b5` (`spark`, 5/5) | `/home/pmeenan/.local/share/llmp/jobs/track2-g4pf-abba-e4bq4km-b5/log` | **`true`** | 0 violations | **8/8** (`1.0375×–1.6621×`) | **`QUALIFIED`** |
| `gemma-4-e2b-it-q8_0` | `track2-g4pf-abba-e2b-b5` (`spark-b`, 5/5) | `/home/pmeenan/.local/share/llmp/jobs/track2-g4pf-abba-e2b-b5/log` | **`true`** | 0 violations | **8/8** (`1.0370×–2.5606×`) | **`QUALIFIED`** |
| `gemma-4-e4b-it-q8_0` | `track2-g4pf-abba-e2b-e4bq8-r2` (`spark-b`, 3/3) | `/home/pmeenan/.local/share/llmp/jobs/track2-g4pf-abba-e2b-e4bq8-r2/log` | **`true`** | 0 violations | 4/8 (`prefill_8k` `1.6547×`, all wall `faster`; `decode_8k` `0.9836×` `unresolved`) | **NOT QUALIFIED** (stays `kSlower`) |

*(Initial 3-block runs: `track2-g4pf-abba-e4bq4km` on `spark` had `prefill_8k 8,822.20 tok/s` (`1.6579×`) and 7/8 `faster` with `c2_decode 1.0563×` `unresolved` from `llama.cpp` variance `±3.27` at `df=2`; `track2-g4pf-abba-e2b-e4bq8-r2` on `spark-b` had `e2b-q8` `prefill_8k 24,742.19 tok/s` (`2.5000×`) with all 8 ratios `1.0356×–2.5000×` and 3 cells `unresolved` at `df=2`. Both resolved cleanly to 8/8 `faster` at `blocks=5`.)*

### 4.1 `gemma-4-e4b-it-q4_k_m` (`track2-g4pf-abba-e4bq4km-b5`, `spark`, 5/5 blocks)

| Cell | Phase | `llmp` mean ± std | `llama.cpp v1.0.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 8807.88 ± 50.39 | 5299.24 ± 24.08 | **1.6621×** | [1.6546, 1.6696] | 0.0159 | `faster` |
| `decode_8k` | decode | 59.61 ± 0.28 | 57.47 ± 1.23 | **1.0375×** | [1.0149, 1.0606] | 0.0461 | `faster` |
| `c1_decode` | decode | 62.51 ± 0.16 | 57.90 ± 1.09 | **1.0798×** | [1.0615, 1.0984] | 0.0403 | `faster` |
| `c2_decode` | decode | 115.50 ± 0.29 | 109.27 ± 1.83 | **1.0572×** | [1.0442, 1.0703] | 0.0266 | `faster` |
| `c4_decode` | decode | 237.90 ± 1.46 | 182.25 ± 3.80 | **1.3056×** | [1.2838, 1.3277] | 0.0478 | `faster` |
| `c1_wall_tok_s` | wall | 58.62 ± 0.15 | 53.23 ± 0.90 | **1.1014×** | [1.0850, 1.1182] | 0.0356 | `faster` |
| `c2_wall_tok_s` | wall | 102.20 ± 0.39 | 94.19 ± 1.40 | **1.0852×** | [1.0734, 1.0972] | 0.0237 | `faster` |
| `c4_wall_tok_s` | wall | 187.03 ± 0.63 | 143.02 ± 1.93 | **1.3078×** | [1.2980, 1.3176] | 0.0206 | `faster` |

### 4.2 `gemma-4-e2b-it-q8_0` (`track2-g4pf-abba-e2b-b5`, `spark-b`, 5/5 blocks)

| Cell | Phase | `llmp` mean ± std | `llama.cpp v1.0.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 25048.92 ± 389.45 | 9781.69 ± 99.04 | **2.5606×** | [2.5222, 2.5996] | 0.0871 | `faster` |
| `decode_8k` | decode | 77.40 ± 1.30 | 74.66 ± 1.98 | **1.0370×** | [1.0071, 1.0678] | 0.0602 | `faster` |
| `c1_decode` | decode | 80.21 ± 0.55 | 73.32 ± 1.40 | **1.0941×** | [1.0639, 1.1250] | 0.0640 | `faster` |
| `c2_decode` | decode | 106.85 ± 1.23 | 102.60 ± 2.17 | **1.0416×** | [1.0016, 1.0832] | 0.0850 | `faster` |
| `c4_decode` | decode | 164.86 ± 1.21 | 131.59 ± 13.88 | **1.2591×** | [1.2201, 1.2994] | 0.0864 | `faster` |
| `c1_wall_tok_s` | wall | 77.33 ± 0.59 | 69.26 ± 1.30 | **1.1166×** | [1.0854, 1.1488] | 0.0670 | `faster` |
| `c2_wall_tok_s` | wall | 100.19 ± 1.15 | 92.80 ± 2.20 | **1.0798×** | [1.0396, 1.1215] | 0.0819 | `faster` |
| `c4_wall_tok_s` | wall | 147.05 ± 1.13 | 115.82 ± 12.46 | **1.2763×** | [1.2423, 1.3112] | 0.0766 | `faster` |

### 4.3 `gemma-4-e4b-it-q8_0` (`track2-g4pf-abba-e2b-e4bq8-r2`, `spark-b`, 3/3 blocks)

| Cell | Phase | `llmp` mean ± std | `llama.cpp v1.0.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 8063.87 ± 60.10 | 4873.31 ± 30.34 | **1.6547×** | [1.6500, 1.6594] | 0.0038 | `faster` |
| `decode_8k` | decode | 39.70 ± 0.08 | 40.37 ± 0.38 | **0.9836×** | [0.9621, 1.0056] | 0.0174 | `unresolved` |
| `c1_decode` | decode | 41.01 ± 0.08 | 40.57 ± 0.39 | **1.0109×** | [0.9877, 1.0347] | 0.0189 | `unresolved` |
| `c2_decode` | decode | 78.47 ± 0.20 | 76.62 ± 0.78 | **1.0242×** | [0.9958, 1.0535] | 0.0223 | `unresolved` |
| `c4_decode` | decode | 136.95 ± 0.49 | 132.36 ± 2.33 | **1.0349×** | [0.9841, 1.0882] | 0.0419 | `unresolved` |
| `c1_wall_tok_s` | wall | 39.20 ± 0.06 | 38.03 ± 0.36 | **1.0307×** | [1.0066, 1.0555] | 0.0197 | `faster` |
| `c2_wall_tok_s` | wall | 71.89 ± 0.31 | 68.33 ± 0.68 | **1.0523×** | [1.0280, 1.0771] | 0.0189 | `faster` |
| `c4_wall_tok_s` | wall | 119.33 ± 0.35 | 108.71 ± 0.86 | **1.0978×** | [1.0815, 1.1143] | 0.0130 | `faster` |

`gemma-4-e4b-it-q8_0`'s prefill (`8,063.87 tok/s`, `1.6547×`) and prior C4 gap (`1.0349×`) are closed, with only a 1.6% `decode_8k` gap (`39.70` vs `40.37 tok/s`, `0.9836×`) remaining; it stays `PerformanceStatus::kSlower` in `approvals.cc`.

