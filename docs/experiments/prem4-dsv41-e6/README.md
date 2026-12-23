<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 Stream E6 — DeepSeek-V4.1-Flash-1214 GB10 Import, Smoke, Roofline & Qualification

Live single-Spark NVIDIA GB10 end-to-end import, verification, generation smoke, roofline optimization, and D-151/D-142 status for **DeepSeek-V4.1-Flash-1214**:
- `TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw@8ad7784ba0d7b93e30e97a33f67be12369b1e308`
- `TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.00bpw@0332ca7c144c754d2553e2c1862f8c24b8eef57a`
- `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark@79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0`

All live runtime runs on `spark` use universal `spark-native` builds with `kUncountedMargin = 6.0 GiB` (`6442450944` bytes) intact and zero `arch == 121` or SKU checks in production code. Operator screens run on `spark-b` (`e6b-mul1-rate-screen`, `e6b-mul1-guard-screen`) used narrow `-DLLMP_CUDA_ARCHITECTURES=121` iteration builds.

## 1. Imports & `llmp verify` (Shared External Engram Tables)

All three checkpoints import with shard-less external Engram tables (`external_tables=2`, paired FP8/E8M0 shards `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`, `202.758 GB` total in `shared-tables/`):

| Checkpoint | Job (host, elapsed) | Artifact ID | On-disk (excl. `190G` shared Engram) | `llmp verify --allow-hardlinks --external-table-root` |
| --- | --- | --- | ---: | --- |
| `TFQ-Micro-1.15bpw` (`8ad7784b`) | `e6-import-tfq115-v5` (`spark`, `36m56s`) | `500eddf4...f874067` | `83G` | `e6-verify-tfq115`: `ok ... shards=21 chunks=52262 metadata=6 bytes=291847977878 external_tables=2 unverified=0` |
| `TFQ-Micro-1.00bpw` (`0332ca7c`) | `e6-import-tfq100` (`spark`, `34m29s`) | `500eddf4...f874067` | `74G` | `e6-smoke-tfq100`: `ok ... shards=19 chunks=47883 metadata=6 bytes=281673501590 external_tables=2 unverified=0` |
| `Mia One-DGX-Spark` (`79cfc0c7`) | `e6b-import-mia` (`spark-b`, `46m12s`) | `e8c85a71...b0bf7e8c` | `105G` | `e6-mia-nsys`: `ok ... shards=27 chunks=63771 metadata=6 bytes=315624090573 external_tables=2 unverified=0` |

> [!NOTE]
> **Artifact ID collision finding (FIXED in review pass):** During the initial imports above, `.tffp6` and `.tfq6` were missing from `IsWeightSourceName` (`src/artifact/identity.cc`) and `src/import/archive_input.cc`, so all 40 `moe_L*.tffp6` shards were omitted from the identity digest and `TFQ-Micro-1.15bpw` / `1.00bpw` collided on `500eddf4efc315d9d58bb4765c889c9536fb4f404136f73e6f4616720f874067` (importing `1.00bpw` replaced `1.15bpw` in `spark:~/llmp-e6-store`). Both files now include `".tffp6"` and `".tfq6"` (covered by `ArtifactFilesTest.Tfq6WeightExtensionsParticipateInStableId`); re-import is required on `spark` to publish distinct IDs for `1.15bpw` and `1.00bpw` without `--variant`.
>
> **Engram symlink restriction:** `llmp-runtime` refuses symlinked external table candidates (`external table candidate must not be a symlink`), so `spark` holds real local NVMe files in `~/llmp-e6-store/shared-tables/` (hardlinked from `~/.local/share/llmp/models/deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaa`).

## 2. Live Single-Spark GB10 Fit & Generation Smoke (`kUncountedMargin = 6.0 GiB`)

| Checkpoint | Job (`prefill_chunk`) | Extents (bytes read) | Resident / Fixed / Workspace | KV Room | Peak / MaxRSS | Cold Load (page-in rate) | 41-tok / 64–128 gen | 1131-tok / 128 gen |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `TFQ-Micro-1.15bpw` | `e6-smoke-tfq115-v10` (`1024`) | `42,353` (`88.75 GB`) | `84.27` / `8.62` / `1.34+0.21 GiB` | `22.31 GiB` | `93.8 GiB` / — | `7.570 s` (`14.05 GB/s`) | `43.6 tok/s` prefill, `17.44 tok/s` decode (64g) | — |
| `TFQ-Micro-1.15bpw` | `e6-prof-fp8b32g` (`1024`) | `42,353` (`88.75 GB`) | `84.27` / `8.62` / `1.34+0.21 GiB` | `22.27–22.46 GiB` | `93.8 GiB` / — | `6.821 s` (`14.17 GB/s`, base) | `73.9 tok/s` prefill, **`17.75 tok/s`** decode (128g) | `318.3 tok/s` prefill, **`17.13 tok/s`** decode |
| `TFQ-Micro-1.15bpw` | `e6-prof-fp8b32g` (`2048`) | `42,353` (`88.75 GB`) | `85.69` / `10.80` / `2.55+0.43 GiB` | `19.93 GiB` | `96.0 GiB` / — | `6.796 s` (`13.88 GB/s`) | `66.2 tok/s` prefill (32t), `17.18 tok/s` decode (16g) | — |
| `TFQ-Micro-1.00bpw` | `e6-smoke-tfq100` (`1024`) | `37,518` (`78.57 GB`) | `74.83` / `8.61` / `1.34+0.21 GiB` | `31.54–31.75 GiB` | `84.0 GiB` / `6.72 GiB` | `6.432–6.470 s` (`13.16–13.17 GB/s`) | `75.4 tok/s` prefill, **`17.76 tok/s`** decode (64g) | `327.7 tok/s` prefill, **`17.27 tok/s`** decode |
| `Mia One-DGX-Spark` | `e6-smoke-mia3` (`1024`) | `53,082` (`111.18 GB`) | `105.40` / `7.44` / `1.34+0.39 GiB` | `0.86–0.93 GiB` | `116.1–116.2 GiB` / `7.16 GiB` | `11.408–11.616 s` (`13.31–13.35 GB/s`) | `51.6 tok/s` prefill, **`22.04 tok/s`** decode (64g, `history_rows=15`, `acc=0.000`) | **`410.4 tok/s`** prefill, **`19.84 tok/s`** decode (`acc=0.818`) |

Note: `Mia`'s `22.04 tok/s` (`41-tok / 64g`) and `19.84 tok/s` (`1131-tok / 128g`) ran with default speculative history drafting (`history_rows=15` derived), not `--plain` (`acc=0.000` on the short sky-blue prompt, `acc=0.818` on the repeated-sentence prompt).

All three runs reported `guard_passed=true`, `0` skipped prewarmed graphs (`TFQ-Micro`: 2 plans / 1 graph; `Mia`: 10 plans / 5 graphs in `3.03–3.24 s`), `0` host reclaim / compaction / swap stalls across graph capture, and coherent reasoning on both the sky-blue prompt (Rayleigh scattering) and the 1131-token repeated-sentence prompt (repetition counting).

> [!NOTE]
> **Mia tight-memory note under `nsys`:** With `prefill_chunk=1024`, Mia's single-Spark KV room is `0.86–0.93 GiB` without a profiler. Adding `nsys` overhead squeezed KV room to `0.26–0.33 GiB` (`e6-mia-nsys`, `e6-mia-nsys2`), causing `the plan report inventory could not be funded`. Profiling with `prefill_chunk=512` (`e6-mia-nsys3`) restored `1.20 GiB` KV room and succeeded (`rc 0`, `21.14 tok/s` decode, peak `115.5 GiB`).

## 3. Bugs Fixed During Live Full-Model Bring-Up

1. **Strided routing `ids`/`weights` in TFQ6 MoE** (`e6-smoke-tfq115-v8`): `ids` is a view over the 384-expert router buffer (`nb=[4, 1536, 1572864]`). Added `DenseRowPitched4B` + `LaunchTfq6PackRouting` in `src/kernels/decode/tfq6_moe.{h,cu}` and `src/kernels/decode/selected_tfq6.cc`, with regression coverage in `tests/unit/tfq6_gpu_test.cc`.
2. **Strided `ggml.repeat` in PLE** (`e6-smoke-tfq115-v9`): `step 65 (ggml.repeat)` rejected non-contiguous `value` (`nb=[4,20480,102400,4198400]`). Fixed with `b.Cont(value)` in `src/components/ple.cc:841`.
3. **`SideRows` missing `side.ngram` guard** (`e6-smoke-mia`): `src/engine/component_source.cc:649` read `found->params.Flag("dead_cuts_media")` on Mia's row-paged `embedding.token`, aborting at `src/components/params.cc:151`. Guarded with `found->def->kind == "side.ngram" &&`.
4. **Mixed-K2 EXL3 prefill MoE with `kMxfp8F32` seal** (`e6-smoke-mia`, `e6-smoke-mia2`): `src/planner/fusions.cc:5758` seals `kMxfp8F32` before per-expert `slice_k2` metadata is visible (`src/execution/` and `src/planner/` do not expose `slice_k2`). Fixed `src/kernels/exl3/selected_source.cc:4252` to compute `effective_fp8_prefill = fp8_prefill && !call->mixed_coop` (falling back to higher-precision F16 prompt kernel and skipping the unused heavy tier).

## 4. Roofline Analysis & Operator A/B

### Active Bytes per Decode Token (from artifact `index.json` + `nsys`)

| Model | Dense Active | LM Head (bytes / avg ms / eff. GB/s) | Routed MoE `6/384` (bytes / avg ms / eff. GB/s) | Total Active | Plain Decode (`ms/tok`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TFQ-Micro-1.15bpw` | `6.863 GB` `fp8_scaled` + `0.197 GB` `bf16` + `0.160 GB` `f32` | `1.324 GB` `bf16` / `5.65 ms` / **`234.3 GB/s`** | `1.232 GB` `tfq6` / `11.32 ms` / **`108.8 GB/s`** | `9.78 GB` | `17.75 tok/s` (`56.3 ms`) |
| `TFQ-Micro-1.00bpw` | `6.863 GB` `fp8_scaled` + `0.197 GB` `bf16` + `0.160 GB` `f32` | `1.324 GB` `bf16` / — | `1.073 GB` `tfq6` / — | `9.62 GB` | `17.76 tok/s` (`56.3 ms`) |
| `Mia One-DGX-Spark` | `4.301 GB` `exl3` (`K=5`) + `0.160 GB` `bf16` + `0.160 GB` `f32` | `0.496 GB` `exl3` (`K=6`) / `2.15 ms` / **`231.0 GB/s`** | `1.599 GB` `exl3_mul1` / `13.96 ms` / **`114.5 GB/s`** | `6.72 GB` | `22.04 tok/s` (`45.4 ms`) |

Mia's `exl3_trellis` `K=6` LM head (`2.15 ms/tok`) is **2.6× faster** than TFQ-Micro's `bf16` LM head (`5.65 ms/tok`), explaining Mia's higher plain decode throughput (`22.04` vs `17.75 tok/s`) despite a larger resident footprint (`105.4` vs `84.3 GiB`).

### `Fp8ScaledSplit` `block32` + `M=1` 4-Deep Pipelining (**REVERTED in review pass**)

Tested in `src/kernels/decode/decoders.cuh` and `src/kernels/decode/templates.cuh` on `TFQ-Micro-1.15bpw` (`spark`, `nsys` 32 tok = 1 prefill + 31 decode). Note: `e6-prof-tfq115` exited `rc 141` due to `nsys stats | head` SIGPIPE under `set -euo pipefail` after recording complete timing and kernel stats.

| Metric | Baseline (`e6-prof-tfq115`, `rc 141` SIGPIPE) | Candidate (`e6-prof-fp8b32g`) | Delta |
| --- | ---: | ---: | ---: |
| 41-tok / 128-gen decode | `17.57 tok/s` (prefill `72.8 tok/s`) | `17.75 tok/s` (prefill `73.9 tok/s`) | `+1.0%` |
| 1131-tok / 128-gen decode | `17.03 tok/s` (prefill `317.1 tok/s`) | `17.13 tok/s` (prefill `318.3 tok/s`) | `+0.6%` |
| `VectorKernel<Fp8ScaledSplit>` (15,190 calls) | `660.24 ms` | `641.23 ms` | `-19.01 ms` (`-2.9%`) |
| `VectorKernel<Fp8ScaledSplit>` (1,240 calls) | `225.92 ms` | `217.76 ms` | `-8.16 ms` (`-3.6%`) |
| `VectorGluKernel<Fp8ScaledSplit>` (1,240 calls) | `137.36 ms` | `135.56 ms` | `-1.80 ms` (`-1.3%`) |
| Total `Fp8ScaledSplit` decode | `1,023.53 ms` | `994.55 ms` | `-28.98 ms` (`-0.93 ms/tok`, `213.8 GB/s`) |

**Cleanly reverted** in the review pass: the single-run `+0.6–1.0%` delta did not complete an `n>=3` interleaved ABBA gate or a `decode_gpu_test` `32×32` `K>=2048` numeric test. Re-evaluate as a standalone M4 kernel PR.

### `TFQ6` `pw[8]` Preload (**REVERTED**)

`e6-prof-tfq6mlp` regressed `Tfq6MoeGateUpKernel<true>` from `177.5 µs` (`220.15 ms`) to `205.5 µs` (`254.83 ms`) and `Tfq6MoeDownSlotsKernel<true>` from `105.5 µs` (`130.84 ms`) to `113.0 µs` (`140.07 ms`) due to register spilling under `__launch_bounds__(256, 4)`; decode dropped `17.75 → 17.22 tok/s` (41-tok) and `17.13 → 16.65 tok/s` (1131-tok). Cleanly reverted (`tfq6_gpu_test` `6/6` post-revert).

### `Mia One-DGX-Spark` Top GPU Kernels (`e6-mia-nsys3`, `prefill_chunk=512`, 32 tok)

| Kernel | Time (%) | Total (ms) | Calls | Avg (µs) |
| --- | ---: | ---: | ---: | ---: |
| `exl3_gemv_128_pdl_kernel<5,2,true,0>` | `36.8%` | `650.35` | `16,980` | `38.3` |
| `exl3_moe_coop_a_mixed_cb2_kernel<8>` | `13.4%` | `236.98` | `1,240` | `191.1` |
| `exl3_moe_coop_b_mixed_cb2_kernel<8>` | `11.1%` | `195.92` | `1,240` | `158.0` |
| `PromptGuMixedCb2Kernel` | `5.7%` | `100.29` | `40` | `2,507.2` |
| `exl3_gemv_128_pdl_kernel<6,2,false,0>` (LM head) | `3.8%` | `66.55` | `31` | `2,146.8` |
| `flash_attn_ext_f16<512,512,1,8>` | `3.1%` | `54.19` | `1,200` | `45.2` |
| `exl3_gemm_kernel_2cta<5,mul1>` | `2.9%` | `50.82` | `609` | `83.5` |
| `PromptDownMixedCb2Kernel` | `2.7%` | `47.89` | `40` | `1,197.2` |
| `GenericHcPostNormF16Kernel<1024>` | `2.1%` | `37.29` | `2,464` | `15.1` |
| `SmallMF32GemmKernel` | `2.0%` | `36.12` | `110` | `328.4` |
| `L2PrefetchKernel` | `1.1%` | `20.13` | `1,240` | `16.2` |

Zero unexpected GGML fallbacks on `Mia One-DGX-Spark`.

### `K=1` `mul1` Wide-GEMV Operator A/B (`e6-k1-gemv-ab`, `spark`)

| Shape | `M` | Best `gemv` (µs) | Dispatched `gemm3` (µs) | Best `gemm4` (µs) | Winner vs dispatched `gemm3` |
| --- | ---: | ---: | ---: | ---: | --- |
| `mul1:1:2304:5120:f32` | `1 / 2 / 4 / 8` | `20.67 / 20.74 / 20.77 / 21.29` | `20.49 / 20.50 / 20.52 / 21.48` | — | `gemm3` (`M=1..4`), `gemv` (`M=8`) |
| `mul1:1:5120:2304:f32` | `1 / 2 / 4 / 8` | `28.71 / 28.75 / 28.71 / 28.70` | `20.54 / 20.51 / 21.17 / 22.54` | — | `gemm3` (all `M`) |
| `mul1:1:5120:5120:f32` | `1 / 2 / 4 / 8` | `35.26 / 35.31 / 35.32 / 35.36` | `36.65 / 36.67 / 36.88 / 36.90` | `34.85 / 34.90 / 38.49 / 38.97` | **`gemv`** (all `M`, vs `gemm3`) |

`DeviceGemvPlan` (`src/kernels/exl3/packed_tuning.cc`) drops mid-sized non-`5120×5120` shapes (`2304×5120`, `5120×2304`, `4096×4096`) to `gemm3` and excludes square `5120×5120` (`std::min(k, n) < 5120`) so `5120×5120` keeps wide GEMV where GEMV beats dispatched `gemm3` (`35.26` vs `36.65 µs` at 1bpw; `39.54` vs `40.43 µs` at 1.5bpw in the matched screen).

## 5. Independent-Reference Quality (D-151) & D-142 Qualification Status (D-128)

**No `PerformanceStatus::kQualified` entry was added to `src/runtime/approvals.cc`.** Per D-128, exact reasons:

| Model | Independent Reference Status | D-142 ABBA Status |
| --- | --- | --- |
| `TFQ-Micro-1.15bpw` / `1.00bpw` | **`llmp-tensorfold-reference:20261207` (`1.4.0`) refuses `deepseek_v41`:** `no registered Zig family serves model_type deepseek_v41; the 0.6 line may: tensorfold@0.6` (`tfq6` is not in the supported format list `MLX, NVFP4, FP8, EXL3, EXLR8, GGML (ModelOpt), BF16, tfq3, tfq5`). | Blocked on compatible `deepseek_v41` / `tfq6` reference image. |
| `Mia One-DGX-Spark` (`79cfc0c7`) | **`llmp-tensorfold-reference:20261207` (`1.4.0`)** refuses `deepseek_v41` (same message). **`llmp-exl3-reference:20261207`** fast/fused path crashes on heterogeneous mixed-K2 experts (`exllamav3/modules/multilinear.py:26`: `assert all(l.inner.K == self.K for l in linears)`). **`e6b-exl3-mia-d151d`** (`spark-b`, `no_reconstruct=True` per-expert fallback, `rc 0`, `1037.46 s` load over NAS) generated coherent output matching `llmp-runtime`'s semantics (`sky_chat`: `'We need answer two clear sentences explaining sky blue. Need concise. Need mention Rayleigh scattering sunlight, blue wavelengths scattered more by atmospheric particles, human eye? Two sentences'`, `prefill=1.01 tok/s`, `decode=0.82 tok/s`; `sky_raw`: `' Include Rayleigh scattering and wavelength.\n...'`, `0.64 / 0.77 tok/s`). Note: `e6b-exl3-mia-d151d` rendered `52` prompt tokens (splitting literal `bos_token` text `[30, 28217, ...]` + `Reasoning Effort: 75`) vs `llmp-runtime`'s `41` tokens, so exact token-for-token / KL D-151 parity remains open pending a matched-token-ID run. | Blocked on reference engine supporting mixed-K2 EXL3 MoE (Mia's README reports `34.0 / 49.0 / 56.7 / 59.8 agg tok/s` with DSpark MTP 3 + INT8 and `2,145 / 2,052 / 1,932 / 1,750 tok/s` prefill at `8K–256K`). |

## 6. Verification & Test Counts

- Static checks: `clang-format-21 --dry-run --Werror` clean on touched C++/CUDA files; `python3 tools/llmp_boundaries.py`: `1235 files, 0 problem(s)`; `python3 tools/llmp_headers.py`: exit `0`; zero `arch == 121` or SKU checks in production code.
- Executed unit/GPU tests:
  - `external_engram_test`: **10/10** (`spark`)
  - `exl3_mixed_mul1_gpu_test`: **5/5** (`spark`)
  - `tfq6_gpu_test`: **6/6** (`spark` & `spark-b`)
  - `dsv41_components_test`: **13/13** (`spark` & `spark-b`)
  - `decode_selected_products_test --gtest_filter="*Regroup*:*Fp8*:*FP8*"`: **9/9** (`spark-b`; `*Fp8*:*FP8*` **5/5** on `spark`)
  - `jinja_test`: **34/34** (`spark` & `spark-b`)
  - `ir_test --gtest_filter="*RowAddressable*:*InverseRope*"`: **3/3** (`spark` & `spark-b`)
  - `engram_token_map_test`: **6/6**
  - `tfq6_format_test`: **5/5**
  - `exl3_mixed_mul1_test`: **5/5**
  - `exl3_validate_test`: **30/30**
  - `exl3_selected_test --gtest_filter="*HalfBitMul1*:*Gemv*:*Mixed*"`: **7/7**
