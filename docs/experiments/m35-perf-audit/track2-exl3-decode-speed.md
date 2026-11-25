<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Shared EXL3 Decode Optimization (`gemma-4-31b-it-exl3-*`)

**Date:** 2026-11-25
**Host:** `spark` (NVIDIA DGX Spark GB10, `sm_121`, Ubuntu 24.04.5, NVIDIA 580.178.04)
**Reference comparator:** ExLlamaV3 `v1.6.6` (`llmp-exl3-reference:20261103`)
**Baseline:** `main` (`24cc4c27`)
**Scope:** Strictly shared EXL3 kernel & tuning path (D-107, zero per-model branches): `third_party/patches/exllamav3/0014-llmp-decode-l2-stream-and-barrier.patch`, `src/kernels/exl3/packed_tuning.{h,cc}`, `src/kernels/exl3/selected_source.cc`, `src/kernels/ggml/llmp_fused.cu`, `benchmarks/exl3_decode_screen.cc`, `tests/unit/exl3_validate_test.cc`.

---

## 1. Baseline Profiling Breakdown (`main` `24cc4c27`, `gemma-4-31b-it-exl3-3.00bpw` C4)

A `--cuda-graph-trace=node` `nsys` capture on `spark` (`exl3-nsys-graph`) and targeted `llmp_exl3_decode_screen` microbenchmarks (`exl3-base-screen`, `exl3-opt1-screen`) accounted for 100% of the `76.83 ms/step` C4 decode time (`52.06 tok/s` vs ExLlamaV3 `52.91 tok/s`, a `1.23 ms/step` gap):

| Component | Calls/step | Time/step | Notes |
| --- | ---: | ---: | --- |
| `gate_proj` + `up_proj` (`exl3_gemm_kernel`, shape 4, f16) | 120 | `24.4 ms` | `208 / 198 us` (`208–218 GB/s`) |
| `down_proj` + `o_proj` (`exl3_gemm_kernel`, shape 3, f32) | 120 | `18.3 ms` | `207 / 81 / 160 us` (`203–210 GB/s`) |
| Local SWA attention (`flash_attn_owner_group_splitk_f16`) | 50 | `15.1 ms` | `302 us` (`222–233 GB/s`) |
| Local QKV (`exl3_mgemm_kernel`, `12x1x4`) | 50 | `7.8 ms` | `155 us` (`212 GB/s`) |
| `lm_head` (`exl3_gemm_kernel`, 6 bpw, `5376 -> 262144`) | 1 | `4.67 ms` | Ran `shape 3` (`16x32x256`) instead of `shape 4` (`16x16x512`) |
| Global QK (`exl3_mgemm_kernel`, `5x1x9`) | 10 | `1.9 ms` | `190 us` |
| Global D=512 attention (`flash_attn_owner_f16`) | 10 | `1.8 ms` | `180 us` |
| `NormAddNormF32VecKernel` | 120 | `0.9 ms` | `~7.5 us` |
| Q/K/V norms + RoPE + `GroupedStores` + reduce + `GeGluToF16` + `F32ToF16` + `PrepareSiblingTables` + `Argmax` + gaps | — | `~2.0 ms` | — |

### Root Causes Found

1. **Streaming weight `B` loads polluted L2 during 16-row decode (`exl3_gemm_inner.cuh`):** Every `exl3_gemm_kernel` and `exl3_mgemm_kernel` loaded single-use quantized weight tiles via `cp.async.cg.shared.global` with default L2 residency, thrashing the 24 MiB GB10 L2 cache and evicting hot activations (`A`, `C`, residual) and KV cache (whereas `exl3_gemv_kernel.cuh` already streamed `B` with `ld.global.cs`).
2. **Dead cooperative barriers on every decode projection (`exl3_gemm_kernel.cuh`):**
   - `exl3_gemm_kernel` executed `if (size_m_ > 0 || svh) EXL3_GRID_SYNC();` after the loop, firing **241 dead `grid.sync()` barriers per decode step** even though the post-loop `svh` Hadamard block is commented out (handled inside `exl3_gemm_kernel_inner` via `shmem_out_had == true`).
   - `exl3_mgemm_kernel` executed `group_barrier` / `EXL3_GRID_SYNC()` inside the loop even when `had_src_list != nullptr`, firing **60 redundant barriers per decode step** after the sliced input Hadamard had already synchronized the entire grid.
3. **Suboptimal tile/kernel selection on GB10 (`src/kernels/exl3/packed_tuning.cc`):**
   - `wider_on_tie` (`shape 4 = 16x16x512` over `shape 3 = 16x32x256`) excluded half-integer rates (`2.5`/`3.5` bpw) and 6-bpw wide vocab heads (`n >= 65536`), leaving `2.50bpw` `gate+up` (`1.06×` slower on `shape 3`) and 6-bpw `lm_head` (`1.02×` slower on `shape 3`) on `shape 3`.
   - For `2/4 bpw` decode projections where `n % 512 != 0` (so `shape 4` cannot run, e.g., `down_proj` `21504 -> 5376` and `o_proj` `8192/16384 -> 5376`), single-wave wide GEMV (`config 1`, 64 cols/block, 84 blocks on 96 co-resident slots, zero split-K locks) outperformed `shape 3` GEMM by `1.015–1.039×` on GB10.
   - *(Negative result, reverted):* Splitting uneven 2-sibling Global Q+K (`16384 + 2048`) out of `exl3_mgemm_kernel` into two `exl3_gemm_kernel` launches regressed `q30`/`m30` by `~0.5%` in `exl3-opt1-screen` and was reverted.

---

## 2. Shared Implementation Changes

1. **Patch `0014-llmp-decode-l2-stream-and-barrier.patch` (`third_party/patches/exllamav3/`, `third_party/sources.lock.json`, `docs/upstream/exllamav3.md`):**
   - Adds `cp_async_policy(smem_ptr, glob_ptr, policy)` in `ptx.cuh` using `cp.async.cg.shared.global.L2::cache_hint`.
   - Hoists `createpolicy.fractional.L2::evict_first.b64` once before the main loop of `exl3_gemm_kernel_inner` when `TILEBLOCKS_M == 1` (16-row decode tiles) and uses `cp_async_policy` for single-use quantized weight `B` loads.
   - Removes the dead trailing `EXL3_GRID_SYNC()` in `exl3_gemm_kernel` (`if (size_m_ > 0)`) and guards `group_barrier` / `EXL3_GRID_SYNC()` in `exl3_mgemm_kernel` with `if (!had_src_list)`.
2. **GB10 decode tile & GEMV policy (`src/kernels/exl3/packed_tuning.{h,cc}`, `src/kernels/exl3/selected_source.cc`):**
   - Extends `sm_121` `wider_on_tie` to half-integer rates (`bits >= 2 && bits <= 4`, including `.5`) and 6-bpw wide vocab heads (`!half_bit && bits == 6 && n >= 65536`).
   - Adds `DeviceGemvPlan(...)` admitting single-wave wide GEMV (`config 1`) on `sm_121` for `2/4 bpw` (`!half_bit`, `k >= 8192`, `n % 512 != 0`, `groups in [wide/2, wide]`), wired into generic `AcceptsGemvAtDeviceOccupancy`, `Lower`, and `Bind` (leaving frozen caches on `UpstreamGemvPlan`).
3. **Minor non-aliasing annotation (`src/kernels/ggml/llmp_fused.cu`):**
   - Adds `__restrict__` to strictly non-aliasing pointers (`w1`, `sc_ptr`, `w2`, `f16_dst`) in `NormAddNormF32VecKernel` (preserving in-place aliasing safety on `x1`, `res`, `out1_dst`, `out2_dst`).

---

## 3. Targeted Kernel Microbenchmark Screen (`spark`, `--gpu`, `llmp_exl3_decode_screen`)

Measured over 256 MiB rotating weights (`SCREEN_CHECK_ONLY=1 SCREEN_BATCHES=10`, 40 launches/batch, jobs `exl3-base-screen`, `exl3-opt1-screen`, `exl3-opt2-screen4`):

| Case (`codebook:bits:k:n:out`) | Rows | Baseline (`24cc4c27`) | Opt1 (tuning only) | Opt2 (tuning + patch `0014`) | Speedup vs Baseline |
| --- | --- | ---: | ---: | ---: | ---: |
| `mul1:6:5376:262144:f32` (`lm_head`) | 1 / 2 / 4 | `4639 / 4638 / 4671 us` (`s3`) | `4560 / 4561 / 4583 us` (`s4`) | **`4466.3 / 4485.3 / 4510.8 us`** (`s4`) | **`1.039× / 1.034× / 1.036×`** |
| `mul1:2.5:5376:21504:f16` (`gate/up`) | 1 / 2 / 4 | `174.3 / 174.3 / 175.1 us` (`s3`) | `164.2 / 165.4 / 165.8 us` (`s4`) | **`163.8 / 163.8 / 164.6 us`** (`s4`) | **`1.064× / 1.064× / 1.063×`** |
| `mul1:3:5376:21504:f16` (`gate/up`) | 1 / 2 / 4 | — (`s4` `208 us` in `nsys`) | — | **`193.5 / 194.4 / 195.3 us`** (`s4`) | — |
| `mul1:3:21504:5376:f32` (`down`) | 1 / 2 / 4 | — (`s3` `207 us` in `nsys`) | — | **`198.3 / 196.8 / 198.1 us`** (`s3`) | — |
| `mul1:4:21504:5376:f32` (`down`) | 1 / 2 / 4 | `251.9–256.6 us` (`s3`) | `247.1 us` (`gemv1`) | **`246.2–252.9 us`** (`gemv1`, min `244.7 us`) | **`1.015–1.039×`** |
| `mul1:2:21504:5376:f32` (`down`) | 1 / 2 / 4 | `150.4–151.0 us` (`s3`) | `147.0–148.3 us` (`gemv1`) | **`147.0–155.4 us`** (`gemv1`, min `146.0 us`) | **`1.018–1.024×`** |

---

## 4. End-to-End Screening Before/After (`spark`, `--gpu`, 1K C1/C2/C4, `exl3-base-e2e5` vs `exl3-opt2-screen4`)

| Rate | Cell | Baseline (`24cc4c27`) | Opt2 (`exl3-opt2-screen4`) | Gain | Greedy |
| --- | --- | ---: | ---: | ---: | --- |
| `3.00bpw` (`mul1`) | 1K C1 / C2 / C4 | `15.70 / 29.34 / 52.06 tok/s` | **`16.03 / 29.76 / 53.06 tok/s`** | **`+2.1% / +1.4% / +1.9%`** | `true` |
| `2.50bpw` (`mul1`) | 1K C1 / C2 / C4 | `17.43 / 32.74 / 56.79 tok/s` | **`17.74 / 33.06 / 57.73 tok/s`** | **`+1.8% / +1.0% / +1.7%`** | `true` |
| `3.00bpw-mcg` (`mcg`) | 1K C1 / C2 / C4 | `15.64 / 29.30 / 51.90 tok/s` | **`15.89 / 29.67 / 52.77 tok/s`** | **`+1.6% / +1.3% / +1.7%`** | `true` |
| `4.00bpw` (`mul1`) | 1K C1 / C2 / C4 | `12.92 / 24.36 / 44.00 tok/s` | **`13.09 / 24.66 / 44.67 tok/s`** | **`+1.3% / +1.2% / +1.5%`** | `true` |
| `2.00bpw` (`mul1`) | 1K C1 / C2 / C4 | — | **`20.43 / 37.49 / 64.62 tok/s`** | — | `true` |

---

## 5. Full D-142 Interleaved ABBA Qualification (`spark`, `--gpu`, `exl3-opt2-abba3`)

Measured in a single folded `--gpu` job on `spark` (`exl3-opt2-abba3`, `n=3` interleaved ABBA blocks per rate: `A0->B0`, `B1->A1`, `A2->B2`, `greedy_ok=true` verified on every block, evaluated by `tools/parity_gate.py` against ExLlamaV3 `v1.6.6` `llmp-exl3-reference:20261103`).

### 5.1 `gemma-4-31b-it-exl3-2.50bpw` — **`QUALIFIED`** (`9/9 faster`, `0 slower`, `greedy_ok=true`)

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | Status |
| --- | --- | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `950.78 [947.88..953.72]` | `336.77 [336.36..353.79]` | **`2.7784×`** `[2.5848, 2.9864]` | `faster` |
| `8k_c1_decode` (tok/s) | decode | `16.58 [16.55..16.66]` | `15.31 [15.31..15.37]` | **`1.0826×`** `[1.0707, 1.0946]` | `faster` |
| `8k_c1_wall` (s) | wall | `16.27 [16.26..16.28]` | `32.62 [31.42..32.65]` | **`1.9808×`** `[1.8739, 2.0938]` | `faster` |
| `1k_c1_decode` (tok/s) | decode | `17.91 [17.86..17.98]` | `15.96 [15.95..16.01]` | **`1.1214×`** `[1.1076, 1.1354]` | `faster` |
| `1k_c1_wall` (s) | wall | `8.55 [8.55..8.57]` | `10.07 [10.02..10.09]` | **`1.1753×`** `[1.1660, 1.1847]` | `faster` |
| `1k_c2_decode` (tok/s) | decode | `32.67 [32.64..32.72]` | `29.19 [29.13..29.27]` | **`1.1192×`** `[1.1102, 1.1282]` | `faster` |
| `1k_c2_wall` (s) | wall | `10.21 [10.20..10.21]` | `12.17 [12.16..12.20]` | **`1.1929×`** `[1.1868, 1.1990]` | `faster` |
| `1k_c4_decode` (tok/s) | decode | `56.99 [56.79..57.03]` | `55.18 [55.18..55.23]` | **`1.0315×`** `[1.0243, 1.0388]` | `faster` |
| `1k_c4_wall` (s) | wall | `13.22 [13.19..13.24]` | `16.11 [16.09..16.12]` | **`1.2186×`** `[1.2144, 1.2228]` | `faster` |

### 5.2 `gemma-4-31b-it-exl3-3.00bpw` — `NOT_QUALIFIED` (`8/9 faster`, `0 slower`, `1k_c4_decode` `unresolved`, `greedy_ok=true`)

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | Status |
| --- | --- | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `950.52 [947.23..952.45]` | `339.16 [338.60..345.55]` | **`2.7854×`** `[2.7103, 2.8626]` | `faster` |
| `8k_c1_decode` (tok/s) | decode | `15.03 [15.02..15.06]` | `12.91 [12.91..12.93]` | **`1.1642×`** `[1.1616, 1.1667]` | `faster` |
| `8k_c1_wall` (s) | wall | `17.07 [17.05..17.08]` | `33.99 [33.54..34.02]` | **`1.9832×`** `[1.9431, 2.0242]` | `faster` |
| `1k_c1_decode` (tok/s) | decode | `16.21 [16.19..16.28]` | `13.39 [13.37..13.41]` | **`1.2117×`** `[1.2031, 1.2205]` | `faster` |
| `1k_c1_wall` (s) | wall | `9.31 [9.29..9.31]` | `11.61 [11.57..11.62]` | **`1.2468×`** `[1.2387, 1.2550]` | `faster` |
| `1k_c2_decode` (tok/s) | decode | `29.65 [29.59..29.65]` | `25.87 [25.84..25.90]` | **`1.1455×`** `[1.1434, 1.1475]` | `faster` |
| `1k_c2_wall` (s) | wall | `11.01 [11.01..11.02]` | `13.33 [13.30..13.33]` | **`1.2097×`** `[1.2061, 1.2132]` | `faster` |
| `1k_c4_decode` (tok/s) | decode | `52.40 [52.34..52.48]` | `52.49 [51.66..52.57]` | `1.0031×` `[0.9793, 1.0276]` | `unresolved` |
| `1k_c4_wall` (s) | wall | `14.00 [13.98..14.00]` | `16.61 [16.58..16.74]` | **`1.1893×`** `[1.1721, 1.2068]` | `faster` |

### 5.3 `gemma-4-31b-it-exl3-4.00bpw` — `NOT_QUALIFIED` (`7/9 faster`, `0 slower`, `8k_c1_decode` & `1k_c4_decode` `unresolved`, `greedy_ok=true`)

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | Status |
| --- | --- | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `938.34 [926.94..950.89]` | `368.07 [345.53..376.75]` | **`2.5844×`** `[2.2861, 2.9215]` | `faster` |
| `8k_c1_decode` (tok/s) | decode | `12.39 [12.21..12.43]` | `12.30 [12.29..12.32]` | `1.0032×` `[0.9774, 1.0297]` | `unresolved` |
| `8k_c1_wall` (s) | wall | `18.95 [18.86..19.24]` | `32.58 [32.05..34.04]` | **`1.7291×`** `[1.5750, 1.8982]` | `faster` |
| `1k_c1_decode` (tok/s) | decode | `13.14 [13.12..13.15]` | `12.70 [12.70..12.72]` | **`1.0339×`** `[1.0315, 1.0363]` | `faster` |
| `1k_c1_wall` (s) | wall | `11.14 [11.14..11.16]` | `12.09 [12.09..12.13]` | **`1.0860×`** `[1.0797, 1.0922]` | `faster` |
| `1k_c2_decode` (tok/s) | decode | `24.58 [24.56..24.58]` | `23.82 [23.80..23.83]` | **`1.0317×`** `[1.0291, 1.0342]` | `faster` |
| `1k_c2_wall` (s) | wall | `12.78 [12.78..12.79]` | `14.22 [14.21..14.23]` | **`1.1124×`** `[1.1092, 1.1155]` | `faster` |
| `1k_c4_decode` (tok/s) | decode | `44.33 [44.22..44.34]` | `43.69 [43.33..44.22]` | `1.0127×` `[0.9898, 1.0360]` | `unresolved` |
| `1k_c4_wall` (s) | wall | `15.78 [15.75..15.80]` | `18.68 [18.56..18.77]` | **`1.1834×`** `[1.1649, 1.2022]` | `faster` |

### 5.4 `gemma-4-31b-it-exl3-2.00bpw` — `NOT_QUALIFIED` (`8/9 faster`, `8k_c1_decode` `0.9839×` `slower`, `greedy_ok=true`)

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | Status |
| --- | --- | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `949.86 [949.55..956.93]` | `343.97 [339.42..344.70]` | **`2.7784×`** `[2.6918, 2.8677]` | `faster` |
| `8k_c1_decode` (tok/s) | decode | `18.73 [18.73..18.82]` | `19.05 [19.04..19.11]` | `0.9839×` `[0.9732, 0.9948]` | `slower` |
| `8k_c1_wall` (s) | wall | `15.41 [15.31..15.41]` | `30.48 [30.41..30.81]` | **`1.9882×`** `[1.9366, 2.0411]` | `faster` |
| `1k_c1_decode` (tok/s) | decode | `20.63 [20.60..20.70]` | `19.99 [19.98..20.00]` | **`1.0327×`** `[1.0272, 1.0381]` | `faster` |
| `1k_c1_wall` (s) | wall | `7.61 [7.60..7.63]` | `8.48 [8.45..8.49]` | **`1.1134×`** `[1.1110, 1.1158]` | `faster` |
| `1k_c2_decode` (tok/s) | decode | `36.94 [36.84..36.94]` | `34.36 [34.26..34.45]` | **`1.0743×`** `[1.0632, 1.0855]` | `faster` |
| `1k_c2_wall` (s) | wall | `9.30 [9.30..9.32]` | `10.84 [10.84..10.86]` | **`1.1654×`** `[1.1610, 1.1698]` | `faster` |
| `1k_c4_decode` (tok/s) | decode | `63.69 [63.64..63.79]` | `58.59 [58.53..58.70]` | **`1.0871×`** `[1.0809, 1.0933]` | `faster` |
| `1k_c4_wall` (s) | wall | `12.28 [12.25..12.30]` | `15.53 [15.53..15.55]` | **`1.2657×`** `[1.2592, 1.2721]` | `faster` |

### 5.5 `gemma-4-31b-it-exl3-3.00bpw-mcg` (`m30`, Block 0 before 5400s timeout)

Block 0 completed cleanly (`greedy_ok=true`): `8k_c1_prefill` `943.53 vs 343.38 tok/s` (`2.748×`), `8k_c1_decode` `14.98 vs 15.19 tok/s` (`0.986×`), `1k_c1_decode` `16.22 vs 15.81 tok/s` (`1.026×`), `1k_c2_decode` `29.53 vs 29.52 tok/s` (`1.000×`), `1k_c4_decode` `52.06 vs 52.90 tok/s` (`0.984×`), all wall cells `1.09–1.88×` faster. Remains `kSlower` in `src/runtime/approvals.cc`.

### 5.6 `src/runtime/approvals.cc` Status Updates

- `gemma-4-31b-it-exl3-2.50bpw`: `kUnresolved` → **`kQualified`**
- `gemma-4-31b-it-exl3-3.00bpw`: `kSlower` → **`kUnresolved`** (0 slower cells; `1k_c4_decode` `1.0031× [0.9793, 1.0276]`)
- `gemma-4-31b-it-exl3-4.00bpw`: `kSlower` → **`kUnresolved`** (0 slower cells; `8k_c1_decode` `1.0032×`, `1k_c4_decode` `1.0127×`)
- `gemma-4-31b-it-exl3-2.00bpw`: stays `kSlower` (`8k_c1_decode` `0.9839×`)
- `gemma-4-31b-it-exl3-3.00bpw-mcg`: stays `kSlower` (block 0 `8k_c1_decode` `0.986×`, `1k_c4_decode` `0.984×`)

---

## 6. Verification

- `exl3_validate_test` (`spark`, `exl3-opt2-screen4`, plus `cpu` build): **26/26 PASSED**
- `exl3_selected_test` (`spark`, `exl3-opt2-screen4`): **21/21 PASSED**
- `planner_test` (`spark`, plus `cpu` build): **174/174 PASSED**
- `approvals_test` (`spark`): **7/7 PASSED**
- C4 cross-slot contamination (`spark`, `exl3-opt2-contam`, `--gpu-functional --mem 24G`, `gemma-4-31b-it-exl3-3.00bpw`, 4 slots, context 8192): **PASS** (`4/4` arrival-order identical, `same_prompt_identical: true`, `0.0` `mean_abs_nll_diff` and `0.0` `max_abs_nll_diff` across all 4 prompts)
- `python3 tools/prepare-sources --check`: valid (23 components, 2 optional modules)
- `python3 tools/llmp_boundaries.py`: 0 problems (967 files)
- `python3 tools/llmp_headers.py`: clean
- SDK `clang-format --dry-run --Werror`: clean
