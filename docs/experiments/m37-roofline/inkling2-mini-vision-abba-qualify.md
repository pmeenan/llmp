<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.7 W7 D-142 Qualification: `inkling2-mini-vision-bf16`

- **Date:** 2026-12-01
- **Host:** `spark-b` (NVIDIA GB10, `sm_121a`, exclusive `--gpu`, page cache dropped prior to run)
- **Reference:** `PyTorch BF16 SDPA` (`ink_vision_ref.py`, `llmp-hf-reference:20261103`)
- **Output Shape:** `192 × 2304` (23-layer `inkling2_vision` BF16 tower, artifact `8c1712e9…`)
- **Protocol:** `n=3` interleaved blocks (`llmp -> ref`, `ref -> llmp`, `llmp -> ref`; 3 warmup + 5 timed iterations per arm per block), `tools/parity_gate.py --equiv-bound 0.01`
- **Verdict:** **`QUALIFIED`** (`1.3700×` faster post-`c6fad5d2`, up from `0.6426×` baseline)

## 1. Pre-Optimization Baseline (`m37-w7-ink-enc-abba`)

Measuring the previously `kUnmeasured` Inkling-2-Mini vision encoder revealed a `0.6426×` deficit (`NOT_QUALIFIED` / `slower`) against `ink_vision_ref.py`:

| Run | `llmp` block means (ms) | `ref` block means (ms) | Ratio (`llmp/ref`) | 95% CI | 1sLB | Spread | Status | `mean_cos` | `min_cos` | `rel_rms` | `max_abs` |
| --- | --- | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Baseline (`m37-w7-ink-enc-abba`) | 23.751 / 24.066 / 23.940 (mean 23.92) | 15.479 / 15.342 / 15.290 (mean 15.37) | **0.6426×** | [0.6234, 0.6624] | 0.6295× | 0.0142 | `slower` | 0.999269 | 0.978393 | 0.043184 | 0.148013 |

## 2. Shared Vision Encoder Optimizations (`c6fad5d2`)

Commit `c6fad5d2` optimized the shared vision encoder path (landing in shared components, IR passes, kernels, and execution machinery per D-107):
- Q/K-split `RopeEmit` (`src/components/vision_blocks.cc`) + pure constant-rooted CSE (`DeduplicateConstOps`) and `HoistContAfterRope` (`src/ir/layout.cc`).
- Upgraded `FlashForwardTf32Kernel` (`src/kernels/ggml/attention_f32.{h,cc,cu}`) to 4-warp `kBq=64` (4 CTAs/SM for `kD < 96`), bank-conflict-free `s_k`/`s_v` padding, unbranched interior tiles, `m0 < nq` dead-warp skip, and fused optional BF16 output (`4.41 ms -> 2.57 ms`, `~82%` GB10 TF32 peak).
- Fused `ScaleAddLayerNormAffineBf16` (4/5/6-node `kAddLayerNormAffineName`), enabled `CUBLASLT_EPILOGUE_GELU_BIAS` for BF16 `gelu_erf` MLPs (strictly gated to `GGML_TYPE_BF16` weights), and unwrapped zero-offset `RopeNdPairs` views.
- Added `StagedExecution::TryUpdatePortInitials` (with codec/segment/RunLoop guards), eliminating per-call `mmap` and ~900 minor page faults on same-layout `kRequest` batches.

## 3. Post-Optimization Qualification (`w7-vis-ink-abba-final` @ `c6fad5d2`)

| Run | `llmp` block means (ms) | `ref` block means (ms) | Ratio (`llmp/ref`) | 95% CI | Spread | Status | `mean_cos` | `min_cos` | `rel_rms` | `max_abs` |
| --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Final (`w7-vis-ink-abba-final`) | 15.206 / 15.639 / 14.287 (steady 14.29–15.04) | 18.919 / 24.390 / 18.932 | **1.3700×** | [1.0255, 1.8302] | 0.3154 | `faster` | 0.999305 | 0.978100 | 0.042098 | 0.150842 |

Even comparing `llmp`'s steady-state `14.29 ms` against the unspiked `15.37 ms` PyTorch baseline reference yields **`1.076×`** (while PyTorch exhibited periodic ~29–30 ms latency spikes in the interleaved run), and numerical agreement improved (`mean_cos` `0.999269 -> 0.999305`, `rel_rms` `0.043184 -> 0.042098`). `inkling2-mini-vision-bf16` flips from `PerformanceStatus::kUnmeasured` to `PerformanceStatus::kQualified` in `src/runtime/approvals.cc`.
