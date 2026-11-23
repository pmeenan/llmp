<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2 — EXL3 Decode Performance Investigation and Fixes

**Date:** 2026-11-23
**Host:** `spark-b` (NVIDIA DGX Spark GB10, `sm_121`, Ubuntu 24.04.5, NVIDIA 580.178.04)
**Reference comparator:** ExLlamaV3 `v1.6.6` (`llmp-exl3-reference:20261103@31246ea7c9a8`)
**Scope:** Shared EXL3 kernel tuning (`src/kernels/exl3/`), shared GGML/CUDA operator and attention kernels (`src/kernels/ggml/`), shared planner rewrites (`src/planner/`), and D-126 numerical qualification (`src/ir/numerics.{h,cc}`, `src/components/ffn.cc`, `src/runtime/numerical_evidence.cc`).

---

## 1. Per-Kernel Census (Baseline)

Profiled C4 decode (`1024` prompt, `128` gen) with `nsys` on `llmp-runtime` vs `exl3_ops.py --profile` on ExLlamaV3 `v1.6.6` (`track2-exl3-census5`):

1. **Dense EXL3 (`gemma-4-31b-it-exl3-4.00bpw`, 4.00 bpw):**
   - Native busy `93.788 ms/step` (`94.671 ms` wall) vs ExLlamaV3 `91.104 ms/step` (`2.68 ms/step` gap).
   - **Finding 1 (4 bpw wide-tile selection):** All 400 4-bpw linear products ran on `shape 3` (`16x32x256`, `c_fp32=true`) totaling `73.791 ms`, whereas ExLlamaV3 ran `shape 4` (`16x16x512`, `c_fp32=false` F16 output) + F16 `act_mul_kernel_h` totaling `72.769 ms` (`1.02 ms/step` product gap).
   - **Finding 2 (F32 GLU + conversion overhead):** Dense EXL3 MLPs emitted F32 gate/up -> F32 GLU -> `Convert(F32->F16)` -> down, paying both `c_fp32=true` epilogue cost on gate/up and an extra F32->F16 conversion kernel per layer.
2. **MoE EXL3 (`mimo-v2.6-flash-rl-exl3`, hybrid SWA + global, `DKQ=192, DV=128`):**
   - Native busy `75.682 ms/step` (`76.839 ms` wall): `exl3_moe_coop` `51.242 ms`, **unbatched `flash_attn_ext_f16<192, 128>` (`192` launches = 48 layers × 4 requests) + `fixup` (`192`) + `GroupedStores` (`192`) = `7.85 ms`**, `exl3_gemv_kernel<4, fp32=1, cfg=1>` (`48` launches of `4096x12288` Q proj @ `120.8 us` = `5.799 ms`).
   - **Finding 3 (Wide 4 bpw GEMV):** `DeviceDeclinesGemv` kept `exl3_gemv_kernel` (`config == 1`) active at `bits == 4, k == 4096, n == 12288`, which measured slower than `shape 4` (`16x16x512`).
   - **Finding 4 (Hybrid `owner_attention` + asymmetric `DKQ=192, DV=128`):**
     - `OwnerPlan` in `src/planner/pattern.cc` required all layers to share one global `ir::AttnParams`, rejecting `owner_attention` on hybrid SWA+global models whose layers differ in `window` or `sinks`.
     - `fattn_owner_common` only supported square `DKQ == DV`, excluding `DKQ=192, DV=128` (`Group=8, 16`) from batched multi-owner decode attention.

---

## 2. Targeted Kernel Microbenchmark Screen (GB10 `sm_121`)

Executed `llmp_exl3_decode_screen` (`track2-exl3-mimo-scr`, `track2-exl3-scr2`, 15 batches × 40 launches over 256 MiB rotating weights on `spark-b`, `--gpu`):

| Case (`codebook:bits:k:n:out`) | Rows | Baseline (`s3` or `gemv1`) | Candidate (`s4`, `16x16x512`) | Speedup |
| --- | --- | ---: | ---: | ---: |
| `mul1:4:5376:21504:f32` | 1 / 2 / 4 | `252.39 / 257.36 / 264.31 us` (`s3`) | `243.66 / 252.77 / 258.29 us` | `1.036× / 1.018× / 1.023×` |
| `mul1:4:5376:21504:f16` (vs `s3:f32`) | 1 / 2 / 4 | `252.39 / 257.36 / 264.31 us` (`s3:f32`) | `246.19 / 244.05 / 246.19 us` (`s4:f16`) | `1.025× / 1.055× / 1.074×` |
| `mul1:4:5120:17408:f32` | 1 / 2 / 4 | `200.00 / 205.14 / 205.93 us` (`s3`) | `192.98 / 194.21 / 195.13 us` | `1.036× / 1.056× / 1.055×` |
| `mul1:4:4096:12288:f32` | 1 / 2 / 4 | `113.77 / 113.85 / 113.54 us` (`gemv1`) | `111.31 / 112.11 / 112.67 us` | `1.022× / 1.016× / 1.008×` (`1.026–1.030×` vs `s3`) |
| `mcg:4:5376:21504:f32` | 2 / 4 / 12 / 16 / 32 / 64 | `s3` | `s4` | `1.021× / 1.058× / 1.021× / 1.017× / 1.039× / 1.004×` |

---

## 3. Shared Implementation Changes

1. **4 bpw wide-tile & wide-GEMV policy (`src/kernels/exl3/packed_tuning.cc`):**
   - Extended `sm_121` `wider_on_tie` from `bits == 2 || bits == 3` to `bits >= 2 && bits <= 4` (`!half_bit`, `n >= 12,288` / 24 column tiles -> `shape 4 = 16x16x512`).
   - Updated `DeviceDeclinesGemv` on `sm_121` to decline wide GEMV (`config == 1`) at `bits == 4 && k >= 4096 && n >= 12288`, dispatching `shape 4` instead.
2. **Shared F16 GLU + D-126 decode EXL3 trellis MLP fusion (`src/kernels/ggml/`, `src/planner/pattern.cc`, `src/ir/numerics.{h,cc}`, `src/components/ffn.cc`, `src/runtime/numerical_evidence.cc`):**
   - Added vectorized `uint4` 8-element, pair-aligned, and unaligned-scalar fallback F16-output GLU ops (`llmp.swiglu_f16`, `llmp.geglu_f16`) supporting F16 or F32 gate/up inputs across `plan_step.h`, `llmp_ops.{h,cc}`, `ops_ext.{h,cu}`, `capabilities.cc`, `recipe_entries.inc`, and `lower.cc`.
   - Added bit-identical planner rewrite `glu_f16_out` (fuses split F32 SwiGLU/GeGLU-tanh + `Convert(F32->F16)` into F16-output GLU).
   - Added D-126-gated planner rewrite `f16_trellis_glu` (`NumericalChange::kF16ProductResult`, `m.numerical_sites = {gate_id, up_id}`, qualified on `sm_121` `NVIDIA GB10`, 48 SMs, `ffn.glu` `gate`/`up`, `Encoding::kExl3Trellis`, `rows_per_owner = 16, owners = 4`), rewriting decode (`rows <= 16`) EXL3-trellis gate/up MatMuls feeding F16-output GLU to emit F16 directly.
3. **Batched multi-owner FlashAttention for asymmetric `DKQ=192, DV=128` + hybrid SWA/global layers (`src/kernels/ggml/fattn_owner_common.{h,cu}`, `src/planner/pattern.cc`):**
   - Templated `Resources` / `Queue` in `fattn_owner_common` on `<DKQ, DV, ...>` (with `llmp_fattn_thin_f32(DKQ)` matching `fattn_mma_q16.cuh`) and added `DKQ=192, DV=128` instantiations for `Group=8` (`OwnerCommonGroupedDecode`) and `Group=16` (`OwnerCommonGrouped16Decode`), including `OwnerCommonScaledPays`.
   - Moved `ir::AttnParams attn` from global `OwnerPlan` into per-layer `OwnerPlan::Layer` so `owner_attention` activates on hybrid SWA+global models whose layers differ in `window`/`sinks`.

---

## 4. D-126 Quality Gate for `f16_trellis_glu` (`spark-b`, `--gpu-functional --mem 64G`)

Job: `track2-exl3-qgate5` (plan check verified `f16_trellis_glu` active via `--debug-plans`: `mul_mat f16 -> glu f16` in `track2-exl3-qgate2`).
Model: `gemma-4-31b-it-exl3-4.00bpw` (`1ec9e596c117d62129a7cf6189221adfa19d3a868d57845d0f8a4f8a84dd244b`, `turboderp/gemma-4-31b-it-exl3@13e18523c7f3114b020544e4e5639e56c71d0c3a`).
Protocol: 5 turn-wrapped corpus documents (5,115 text targets via `docs/experiments/m35-g4-31/turn_prompts.py` + `turn_rows.py`, `prompts_sha256: f7807b23aef2b1f5950c303bce00af8cd794a596c3a3016c64a226e2383eba61`), `chunk = 8` so `rows <= 16` and `f16_trellis_glu` executes on every token, compared against ExLlamaV3 `v1.6.6` (`chunk = 8`) under `docs/experiments/m35-g4-31/bounds-q40-truthspread-turn-text.json` (`bounds_sha256: 241b4d5a30302b5c3a62d8e48d8e9715a9a00cece01e90587393552d3cfe45df`).

| Check | Measured (`llmp-runtime`, `f16_trellis_glu` active) | Bound | Verdict |
| --- | ---: | ---: | --- |
| Targets | `5,115` | `5,115` | **PASS** |
| Hard mismatches (`near_tie = 0.5`) | **`0`** (`10` near-tie, `99.804%` top-1 agreement) | `<= 61` | **PASS** |
| Mean `\|dNLL\|` | **`0.00547`** (max `0.09828`) | `<= 0.205` | **PASS** |
| `\|PPL delta\|` | **`+0.0327%`** (`65.556` vs `65.535`) | `<= 0.6505%` | **PASS** |
| Top-k overlap (`k = 20`) | `0.99656` | — | — |

---

## 5. End-to-End Interleaved ABBA Verification (`spark-b`, `--gpu`)

Both representative models were measured with interleaved `A1 -> B1 -> B2 -> A2` runs (cold page cache before native legs, fresh cache / disjoint prompt offsets for ExLlamaV3 legs, `repeats=2` per leg -> 4 samples per arm for 8K and ExLlamaV3 1K, 2 repeat-medians per arm for native 1K; values reported as `median [min..max]`).

> **D-142 Qualification Status:** Under D-142 (`>= 1.000×` per phase with wall as cross-check and no cross-phase offsetting), **neither model is yet D-142 qualified**:
> - `gemma-4-31b-it-exl3-4.00bpw` beats ExLlamaV3 `v1.6.6` on every prefill and decode-window cell (`>= 1.002×`), but is **not yet D-142 qualified** because of the `1K C2` wall cross-check miss (`0.953×`) and because the ABBA legs were split across two jobs (`track2-exl3-abba-g431` + `track2-exl3-abba-g431-2`).
> - `mimo-v2.6-flash-rl-exl3` improved 1K C4 decode by `+7.6%` (`53.26 -> 57.29 tok/s`) and beats ExLlamaV3 on every whole-run wall cell (`1.014×–1.174×`), but is **not yet D-142 qualified** because decode-window throughput remains `0.958×–0.976×` (`~1.1–1.5 ms/step` residual; `exl3_moe_coop` is already ExLlamaV3's upstream fused decode MoE kernel and accounts for 68% of step time) and the ABBA legs were split across two jobs (`track2-exl3-abba-mimo` + `track2-exl3-abba-mimo-2`).

### 5.1 Dense EXL3: `gemma-4-31b-it-exl3-4.00bpw` (`track2-exl3-abba-g431` + `track2-exl3-abba-g431-2`)

| Cell | Metric | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (Native / Ref) | Greedy |
| --- | --- | ---: | ---: | ---: | --- |
| 8K C1 | Prefill (tok/s) | `938.96 [936.61..948.20]` | `442.32 [370.75..513.44]` | **2.123×** | — |
| 8K C1 | Decode (tok/s) | `12.35 [12.30..12.37]` | `12.33 [12.32..12.34]` | **1.002×** | — |
| 8K C1 | Wall (s, lower is faster) | `13.822 [13.763..13.844]` | `24.094 [21.070..27.203]` | **1.743×** | — |
| 1K C1 | Decode (tok/s) | `12.82 [12.80..12.84]` | `12.73 [12.72..12.75]` | **1.007×** | `true` |
| 1K C1 | Wall (s) | `12.622 [12.611..12.633]` | `12.699 [11.794..13.607]` | **1.006×** | `true` |
| 1K C2 | Decode (tok/s) | `23.95 [23.92..23.98]` | `23.86 [23.82..23.91]` | **1.004×** | `true` |
| 1K C2 | Wall (s) | `14.559 [14.552..14.565]` | `13.871 [13.285..14.294]` | `0.953×` | `true` |
| 1K C4 | Decode (tok/s) | `43.16 [43.07..43.24]` | `43.07 [41.96..44.28]` | **1.002×** | `true` |
| 1K C4 | Wall (s) | `17.755 [17.734..17.776]` | `18.577 [18.417..18.708]` | **1.046×** | `true` |

### 5.2 MoE EXL3: `mimo-v2.6-flash-rl-exl3` (`track2-exl3-abba-mimo` A1/B1 + `track2-exl3-abba-mimo-2` B2/A2)

| Cell | Metric | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (Native / Ref) | Greedy |
| --- | --- | ---: | ---: | ---: | --- |
| 8K C1 | Prefill (tok/s) | `1045.71 [1042.83..1049.08]` | `890.69 [882.71..901.06]` | **1.174×** | — |
| 8K C1 | Decode (tok/s) | `28.91 [28.75..29.09]` | `30.04 [30.01..30.14]` | `0.962×` | — |
| 8K C1 | Wall (s, lower is faster) | `10.010 [9.999..10.028]` | `11.296 [11.189..11.371]` | **1.128×** | — |
| 1K C1 | Decode (tok/s) | `29.98 [29.98..29.98]` | `30.92 [30.29..30.97]` | `0.969×` | `true` |
| 1K C1 | Wall (s) | `5.579 [5.575..5.583]` | `5.792 [5.757..5.874]` | **1.038×** | `true` |
| 1K C2 | Decode (tok/s) | `40.78 [40.73..40.83]` | `42.59 [42.19..42.84]` | `0.958×` | `true` |
| 1K C2 | Wall (s) | `8.858 [8.858..8.859]` | `8.982 [8.234..9.568]` | **1.014×** | `true` |
| 1K C4 | Decode (tok/s) | `57.29 [57.18..57.40]` | `58.72 [58.19..59.27]` | `0.976×` | `true` |
| 1K C4 | Wall (s) | `14.128 [14.101..14.154]` | `14.499 [13.500..15.615]` | **1.026×** | `true` |

---

## 6. Verification

- **Unit & GPU tests (`spark-b`, `track2-exl3-verify8`):**
  - `exl3_validate_test`: PASSED
  - `exl3_selected_test`: PASSED
  - `planner_test`: 169/169 PASSED (including `GluF16OutAndF16TrellisGluFuseDecodeTrellisMlp` with D-126 refusal/grant controls and `OwnerAttentionHybridSwaAndGlobalLayersIsolatePerLayerParams`)
  - `ggml_ext_ops_test --gtest_filter="*SwiGluF16*:*GeGluBf16*:*OwnerCommonAsymmetricHead192*:*OwnerCommonShape*"`: PASSED (covering Vec8, pair, odd-tail, and unaligned 2B/4B scalar fallback paths for `llmp.swiglu_f16`/`llmp.geglu_f16`, plus `DKQ=192, DV=128` `Group=8` NMSE `2.65e-08` and `Group=16` NMSE `2.57e-08`)
- **D-126 Q-gate (`spark-b`, `track2-exl3-qgate5`):** PASSED (`5,115` targets, `0` hard mismatches, `mean |dNLL| = 0.00547`, `PPL delta = +0.0327%`).
- **Static checks (workstation):**
  - `git diff --check`: clean
  - `python3 tools/llmp_boundaries.py`: 0 problems
  - `python3 tools/llmp_headers.py`: clean
  - SDK `clang-format` on modified hunks: clean
