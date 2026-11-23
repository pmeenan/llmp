<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Shared GGUF Batched MoE & Quantized Decode Optimization vs `llama.cpp v1.0.0`

Date: 2026-11-23  
Host: `spark-b` (NVIDIA GB10, `spark-56f5`, `--gpu` exclusive folded jobs, `--owner track2-gguf`)  
Comparator: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `version: 1.0.0-dev (build 12359, commit b1b770d90)`), `-ngl 999 -fa on -ctk f16 -ctv f16`  
Candidate: cross-built `llmp-runtime` from worktree `t3/gguf-batched-moe-decode-parity` (based on `main` `56ae4c45`), `kv_cache_encoding = "f16"`, model default `prefill_chunk`

## Shared Code Changes

All fixes land in shared kernel/dispatch code (no per-model branches):

1. **`src/kernels/ggml/vecq.cu`**
   - Added `DotMulti` weight-load and scale-decode hoisting for `GGML_TYPE_Q4_K`, `GGML_TYPE_Q5_K`, and `GGML_TYPE_Q6_K` (same per-token `vec_dot_*_q8_1_impl_*` arithmetic as upstream `vecdotq.cuh`; zero numerical change).
   - Updated `kSchedules` for `SchedForm::kRouted`:
     - Multi-token routed products (`tokens >= 2`) for `MXFP4`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0` now select `P=4` warp-rows (`variant 8` = `warp r2 w4 p4` when `nrows % 2 == 0`, else `variant 9` = `warp r1 w4 p4`) instead of `P=1`, amortizing expert weight reads across up to 4 tokens routed to the same expert.
     - Single-token routed `MXFP4` now selects `variant 4` (`warp r2 w4 p1`) instead of `variant 2` (`block r2 w4 p1`), removing shared-memory reduction and two `__syncthreads()` barriers per tile.
   - Guarded `DefaultVariant` so biased `VecQ` calls (`w_bias != nullptr || g_bias != nullptr`) only select `P == 1` schedules (matching `LaunchVecQ`'s `kBias=true` instantiations).
   - Extended `RunVecQ`'s `VecQOneToken` (`owner_row_invariant`) branch to also promote unbiased routed `MXFP4`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0` (`tokens >= 2`) via `FourTokenSibling(variant)`, preserving bit-identical per-token row invariance across C2/C4/C8 multi-owner decode waves.
2. **`src/kernels/decode/i16_products.cu`**
   - Updated `kSchedules[2][2][3]` (`K <= 4096, outputs > 4096, rows == 4`, e.g. dense Q8_0 `3072x9216` / `3072x16384` at C4) from `kP2O1` (two passes re-reading weights) to `kP4O1` (single pass, bit-identical `mismatches=0`).
3. **`tools/llmp_boundaries.py`**
   - Registered GGML Q4_K/Q5_K scale bitmasks (`0x3F3F`, `0x0F0F`, `0xC0C0`) in `FILE_CONSTANTS["src/kernels/ggml/vecq.cu"]`.
4. **`benchmarks/vecq_upstream.h`, `benchmarks/vecq_upstream.cu`, `benchmarks/vecq_bench.cc`**
   - Added `--moe 1` targeted microbenchmark mode comparing `llmp.vecq` against upstream GGML `mul_mat_vec_q_moe` (fused/unfused) and `MMQ` (`Q8_1`) on exact MoE decode shapes (`gpt-oss-120b`, `llama-4-scout`, `muse-30b`, `glm-4.7-flash`) at `T = 1, 2, 4, 8, 12`.

---

## Targeted GB10 Kernel Microbenchmarks

Jobs on `spark-b` (`--gpu` exclusive, `--launches 64`):
- Baseline (pre-fix): `track2-gguf-micro2` (`rc 0`)
- After (post-fix): `track2-gguf-micro3` (`rc 0`)

### Routed MoE (`overlap=0.25`, `us` per launch — lower is faster)

| Shape / Quant | `T` | `llmp.vecq` before | `llmp.vecq` after | Before→After | GGML `mmvq_fused` / `mmq_q8` | `llmp` vs GGML |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-oss-120b` gate+up `MXFP4` (`2880x2880, E=128, U=4`) | 1 | 111.7 | **102.9** | **1.086×** | 175.8 (`mmvq_fused`) | **1.71×** |
| | 2 | 262.0 | **254.6** | **1.029×** | 305.5 (`mmvq_fused`) | **1.20×** |
| | 4 | 515.5 | **506.0** | **1.019×** | 568.8 (`mmvq_fused`) | **1.12×** |
| | 8 | 968.3 | **912.4** | **1.061×** | 1038.3 (`mmvq_fused`) | **1.14×** |
| | 12 | — | **1345.4** | — | 1587.1 (`mmq_q8`) | **1.18×** |
| `gpt-oss-120b` down `MXFP4` (`2880x2880, E=128, U=4`) | 4 | 263.6 | **254.3** | **1.037×** | 273.9 (`mmvq_fused`) | **1.08×** |
| | 8 | 491.2 | **473.9** | **1.037×** | 524.6 (`mmvq_fused`) | **1.11×** |
| | 12 | — | **696.4** | — | 816.3 (`mmq_q8`) | **1.17×** |
| `llama4-scout` gate+up `Q4_K` (`5120x8192, E=16, U=1`) | 4 | 687.2 | **640.4** | **1.073×** | 782.1 (`mmvq_fused`) | **1.22×** |
| | 8 | 1257.6 | **1201.4** | **1.047×** | 1391.5 (`mmvq_fused`) | **1.16×** |
| | 12 | — | **1556.3** | — | 1858.9 (`mmq_q8`) | **1.19×** |
| `glm47` gate+up `Q8_0` (`2048x1536, E=64, U=4`) | 4 | — | **354.7** | — | 401.9 (`mmvq_fused`) | **1.13×** |
| | 8 | — | **633.7** | — | 778.4 (`mmvq_fused`) | **1.23×** |
| | 12 | — | **863.2** | — | 1036.1 (`mmq_q8`) | **1.20×** |

### Dense `Q8_0` (`i16_dot`, `mismatches=0` on all shapes, `us` per launch)

| Shape (`K x N`, C4) | `i16_dot` before (`kP2O1`) | `i16_dot` after (`kP4O1`) | Before→After | GGML `upstream_mmvq` | `i16_dot` vs GGML |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3072x9216` C4 | 139.18 | **129.88** | **1.072×** | 134.21 | **1.033×** |
| `3072x16384` C4 | 239.09 | **231.18** | **1.034×** | 238.80 | **1.033×** |
| `8192x3072` C4 | 120.69 | **119.49** | 1.010× | 124.62 | **1.043×** |

---

## End-to-End Folded Interleaved ABBA Parity Gates (`tools/parity_gate.py`, D-142)

- **Job:** `track2-gguf-abba3` (`rc 0`, `--gpu` exclusive on `spark-b`, `--blocks 3 --repeats 1`, 12 arms per model = 6 `llmp` + 6 `llama.cpp v1.0.0` arms interleaved in 3 ABBA blocks; page caches dropped before every `speed` and `batch` arm; fresh `data_dir` per native arm; `cache_prompt: false`).
  *(An initial `n=2` blocks run `track2-gguf-abba` (`rc 0`) showed the same gains—`1.045×–1.483×` on Scout and `1.022×–1.955×` on `gpt-oss-120b`, `greedy_ok=True`—but `df=1` Student-t CIs were too wide to resolve C1/C2/C4.)*

### Summary Verdict (`track2-gguf-abba3`, `n=3` blocks)

| Model | `greedy_ok` | Cells `faster` | Other Cells | D-142 Verdict |
| --- | --- | --- | --- | --- |
| `llama-4-scout-17b-16e-instruct-ud-q4_k_xl` | `true` | **8/8** (`1.047×–1.473×`) | 0 | **QUALIFIED** |
| `gpt-oss-120b-mxfp4` | `true` | **6/8** (`1.065×–1.927×`) | `decode_8k` `1.016×` [0.990, 1.042] (`unresolved`), `c1_decode` `1.017×` [0.983, 1.052] (`unresolved`) | `NOT_QUALIFIED` (unresolved near 1.02× due to `llama.cpp` variance) |

### 1. `llama-4-scout-17b-16e-instruct-ud-q4_k_xl` — **QUALIFIED (8/8 `faster`)**

- **Artifact:** `9f2cbb6187d90c51e8ccedf5e37791b54dfd5dc89178d8b536802240968edf8e`
- **GGUF:** `unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f/UD-Q4_K_XL/Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL-00001-of-00002.gguf`
- **`greedy_ok`:** `true` (all 6/6 native arms)

| Cell | `llmp` mean ± std [min–max] (`n=6`) | `llama.cpp v1.0.0` mean ± std [min–max] (`n=6`) | Ratio (`llmp/ref`) [95% CI] (`N=3`) | D-142 Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` (tok/s) | 1262.33 ± 3.16 [1256.39–1265.46] | 856.78 ± 1.33 [854.44–858.17] | **1.4733×** [1.4685, 1.4782] | `faster` |
| `decode_8k` (tok/s) | 20.38 ± 0.07 [20.33–20.52] | 17.62 ± 0.09 [17.54–17.77] | **1.1568×** [1.1377, 1.1763] | `faster` |
| `c1_decode` (tok/s) | 20.75 ± 0.08 [20.66–20.86] | 19.82 ± 0.20 [19.57–20.03] | **1.0467×** [1.0288, 1.0649] | `faster` |
| `c2_decode` (tok/s) | 31.63 ± 0.04 [31.58–31.68] | 28.78 ± 0.27 [28.37–29.13] | **1.0990×** [1.0801, 1.1182] | `faster` |
| `c4_decode` (tok/s) | 45.70 ± 0.05 [45.62–45.75] | 41.15 ± 0.90 [40.17–42.05] | **1.1109×** [1.1027, 1.1191] | `faster` |
| `c1_wall_tok_s` (tok/s) | 17.85 ± 0.03 [17.81–17.89] | 16.83 ± 0.14 [16.63–16.99] | **1.0604×** [1.0477, 1.0733] | `faster` |
| `c2_wall_tok_s` (tok/s) | 25.41 ± 0.03 [25.36–25.44] | 23.02 ± 0.13 [22.84–23.21] | **1.1034×** [1.0876, 1.1195] | `faster` |
| `c4_wall_tok_s` (tok/s) | 33.62 ± 0.06 [33.53–33.69] | 30.32 ± 0.53 [29.77–30.86] | **1.1088×** [1.1045, 1.1131] | `faster` |

### 2. `gpt-oss-120b-mxfp4` — **6/8 `faster`, 0 `slower`, `greedy_ok=True`**

- **Artifact:** `86c33c0c49bdae66c9f9cfc1f689b03619176b6bf72858cc85c280597f6574dd`
- **GGUF:** `ggml-org/gpt-oss-120b-GGUF@238abdd2/gpt-oss-120b-MXFP4.gguf`
- **`greedy_ok`:** `true` (all 6/6 native arms)
- Note: C2/C4 decode moved from `0.955×` (prior scorecard) to **`1.069×` / `1.068×` (`faster`)**, and all three wall cells are `faster` (`1.065×–1.121×`). Both `decode_8k` (`1.0156×`) and `c1_decode` (`1.0170×`) have means `> 1.015×` with tight `llmp` std (`0.05` and `0.32` tok/s), but `llama.cpp`'s larger arm-to-arm jitter (`0.75` and `0.68` tok/s) leaves their 95% CIs straddling `1.000×` (`unresolved` without a predeclared equivalence bound).

| Cell | `llmp` mean ± std [min–max] (`n=6`) | `llama.cpp v1.0.0` mean ± std [min–max] (`n=6`) | Ratio (`llmp/ref`) [95% CI] (`N=3`) | D-142 Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` (tok/s) | 2809.30 ± 5.94 [2797.98–2813.62] | 1457.66 ± 3.31 [1453.82–1462.79] | **1.9273×** [1.9214, 1.9331] | `faster` |
| `decode_8k` (tok/s) | 52.20 ± 0.05 [52.16–52.29] | 51.41 ± 0.75 [50.64–52.72] | **1.0156×** [0.9898, 1.0420] | `unresolved` |
| `c1_decode` (tok/s) | 55.37 ± 0.32 [55.11–56.00] | 54.45 ± 0.68 [53.77–55.56] | **1.0170×** [0.9834, 1.0517] | `unresolved` |
| `c2_decode` (tok/s) | 72.53 ± 0.24 [72.21–72.79] | 67.85 ± 1.35 [65.56–69.28] | **1.0692×** [1.0240, 1.1164] | `faster` |
| `c4_decode` (tok/s) | 88.85 ± 0.35 [88.37–89.24] | 83.21 ± 0.97 [82.36–84.77] | **1.0679×** [1.0492, 1.0869] | `faster` |
| `c1_wall_tok_s` (tok/s) | 43.53 ± 0.24 [43.28–43.97] | 40.90 ± 0.40 [40.48–41.52] | **1.0645×** [1.0372, 1.0925] | `faster` |
| `c2_wall_tok_s` (tok/s) | 53.81 ± 0.17 [53.52–54.01] | 48.50 ± 0.59 [47.51–49.15] | **1.1097×** [1.0713, 1.1493] | `faster` |
| `c4_wall_tok_s` (tok/s) | 62.38 ± 0.25 [62.03–62.71] | 55.63 ± 0.30 [55.13–55.93] | **1.1213×** [1.1167, 1.1259] | `faster` |

Wall times (`wall_s`): C1 `2.94s` vs `3.13s`, C2 `4.76s` vs `5.28s`, C4 `8.21s` vs `9.20s`.

---

## Verification

- **GPU unit tests (`spark-b`, `track2-gguf-unit2`):**
  - `dsv4_fast_test --gtest_filter="*FusedMmvqAndVecQMoe*"`: PASS.
  - `ggml_ext_ops_test`: 123/124 PASS (including all VecQ / MMVQ / MoE / quantized product tests; the sole failure is unrelated pre-existing `GgmlExtOpsTest.SharedBlockMasksMatchF16AndF32AndRefreshCapturedSegments` in `RunCausalMask`).
- **Static checks (workstation):**
  - `git diff --check`: PASS.
  - `python3 tools/llmp_boundaries.py`: PASS (`0 problem(s)`).
  - `python3 tools/llmp_headers.py`: PASS.
