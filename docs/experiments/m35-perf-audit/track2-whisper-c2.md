<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2 (`whisper-large-v3-turbo`): C2 Batching & Shared Encoder/Decoder Qualification Report (2026-11-24)

This report records the shared-component and shared-kernel optimizations (D-107, zero model-specific hacks) and the folded interleaved ABBA qualification gate under [D-142](../../decisions.md) on `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`, 48 SMs, Ubuntu 24.04.5, NVIDIA 580.178.04) for **`whisper-large-v3-turbo`** (`795c93a1…`, `WhisperForConditionalGeneration`) vs HF `transformers 5.22.1` F16 (`llmp-hf-reference:20261103@sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b`).

## 1. Shared Code Changes (D-107)

1. **Multi-owner batched spatial compilation (`images = N`)** (`src/components/spatial.cc`, `audio_blocks.cc`, `codec_blocks.cc`, `vision_blocks.cc`, `spatial_blocks.cc`, `src/ir/layout.cc`):
   - Batches identical multi-owner multi-pixel stages along axis 3 (`images = N`), halving encoder GEMM count and weight traffic at C2 while restoring per-owner segments on materialized outputs via `SinkLayouts`.
   - Keeps single-row multi-owner ops (`projection.spatial`, `norm.layer`, `activation.elementwise`, `residual.spatial`) joined via `joined_values`.
   - Zero-copy `nq == 1` in `CrossAttentionEmit` and `t_new == 1` in `KvUpdateEmit` (eliminates 80 `Cont` launches per C2 decode step).
2. **Batched FA2 prefill (`ne[3] = images > 1`) & unmasked partial last-K-tile support** (`src/kernels/ggml/fa2_prefill_kernels.cu`, `fa2_prefill.cu`, `validate_ext.cc`, `capabilities.cc`):
   - Extends `llmp_fa2` to native multi-image batching and unmasked arbitrary `kv_cells` (`p.cells % 128 != 0`).
3. **Split-K vectorized F16-KV D=64 decode attention (`llmp.flash_attn.f16kv_d64`) + D-126 grant** (`src/kernels/ggml/attention_f32.{h,cc,cu}`, `capabilities.cc`, `executor.cc`, `lower.cc`, `recipe_entries.inc`, `src/runtime/numerical_evidence.cc`):
   - 4-way split-K 128-bit vectorized F16-KV attention with `group_mask = 0xffU << (tid & 24)` and `exp2f`.
   - D-126 `kF16AttentionOperands` evidence grant on `attention.cross` (`kSpeech`, `head_dim = 64`), hoisting `Convert(k/v, F16)` into the invariant prologue.
4. **Fused shared-input QKV / MLP / O-proj cuBLASLt & Residual+LayerNormAffine→F16 pipelines** (`src/kernels/ggml/llmp_fused.cu`, `mul_mat_cublas.cu`, `mul_mat_cublas_internal.h`, `mmvq_rows.cu`, `ops.cu`, `llmp_ops.h`, `validate_ext.cc`, `recipe_entries.inc`, `lower.cc`, `src/planner/pattern.cc`):
   - `llmp.qkv_cublas_f16`: converts shared input once (or fuses preceding `Add+LayerNormAffine -> F16` directly into scratch) and writes F16 `K`/`V` directly via `TryHeuristicF16GemmOutF16` (`CUDA_R_16F` bias epilogue).
   - `llmp.mlp_gelu_f16`: optionally fuses preceding `Add+LayerNormAffine -> F16` directly into scratch, eliminating intermediate F32 write + `F32ToF16` read/write across 32 encoder layers.
   - `llmp.mul_mat_cublas_bias`: optionally fuses preceding 4D dim0-contiguous `Cont(Permute)` directly into F16 scratch via `Copy4dDim0ToF16GridKernel` (eliminating `O_proj` F32 permute copy + `F32ToF16`).
   - `llmp.mul_mat_f16_vec_bias`: 128-bit vectorized F16 GEMV + fused 1D bias for `N in 1..8`.
   - Blackwell TMA cuBLASLt warmup + autotune (falling back to benchmarking all valid heuristics when no TMA candidate exists, e.g. `GELU_BIAS`).
   - Large F16/BF16 dense `Conv1d` (`groups == 1, ocg >= 512, field >= 256`) routed to `im2col + cuBLASLt` Tensor Cores.
   - Multi-image `CancelQkvConcat` / `CancelTranspose` + strided FA2 `Q` and flat contiguous F16 `K`/`V` in `F16AttentionOperandsRewrite`.
5. **In-place persistent loop ports & parallel batch log-mel** (`src/engine/staged_execution.cc`, `src/runtime/engine_speech.cc`):
   - `StagedExecution::RunLoop` keeps in-place persistent KV ports resident across warm loop steps with `warm = true` prologue skip and single exit writeback.
   - Parallel `LogMelFeatures` across batch windows and short-circuit greedy argmax.

## 2. End-to-End Interleaved ABBA Verification (`track2-whisper-c2-abba20`, `tools/parity_gate.py`)

Folded exclusive `--gpu` job **`track2-whisper-c2-abba20`** (ticket `4277`, `rc 0`, page cache dropped, `spark-b`, 2026-11-24; log: `/home/pmeenan/.local/share/llmp/jobs/track2-whisper-c2-abba20/log`) ran 3 paired blocks (`A1 -> B1 -> B2 -> A2 -> A3 -> B3`):

- **Arm A (`WH_REF`)**: `hf_whisper_ref.py --warmup --c2` (`transformers 5.22.1` F16)
- **Arm B (`WH_LLMP`)**: `whisper_gpu_test --gtest_filter=WhisperGpuTest.TranscribesRealSpeechAndBatches`

Ratio convention (`tools/parity_gate.py`, `metric=latency`): `ref / llmp`, so `> 1.000×` means `llmpalooza` is faster. Every single clip and C2 batch across all 3 blocks produced character-for-character identical transcripts to HF `transformers` (**`0.0000` WER** vs HF reference).

| Cell | Phase | Native wall (b1 / b2 / b3) | Ref wall (a1 / a2 / a3) | Ratio (geomean) | 95% CI | Spread | D-142 Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `lights.wav` | `c1_wall` | `0.0850 / 0.0850 / 0.0860 s` | `0.1130 / 0.1030 / 0.1058 s` | **`1.2561×`** | `[1.1102, 1.4212]` | `0.1176` | **`faster`** |
| `library.wav` | `c1_wall` | `0.1220 / 0.1220 / 0.1240 s` | `0.1575 / 0.1607 / 0.1575 s` | **`1.2926×`** | `[1.2354, 1.3525]` | `0.0471` | **`faster`** |
| `library.48k.wav` | `c1_wall` | `0.1830 / 0.1830 / 0.1840 s` | `0.4517 / 0.3545 / 0.3519 s` | **`2.0912×`** | `[1.4632, 2.9886]` | `0.5558` | **`faster`** |
| `forecast.wav` | `c1_wall` | `0.1570 / 0.1540 / 0.1580 s` | `0.2114 / 0.2123 / 0.2107 s` | **`1.3527×`** | `[1.2965, 1.4114]` | `0.0450` | **`faster`** |
| `garden.wav` | `c1_wall` | `0.2650 / 0.2660 / 0.2690 s` | `0.3774 / 0.3784 / 0.3790 s` | **`1.4185×`** | `[1.3979, 1.4395]` | `0.0152` | **`faster`** |
| `garden+forecast.wav` | `c1_wall` | `0.4250 / 0.4250 / 0.4440 s` | `0.6006 / 0.5979 / 0.5946 s` | **`1.3860×`** | `[1.2870, 1.4926]` | `0.0740` | **`faster`** |
| `c2_lights+library` | `c2_wall` | `0.1940 / 0.1940 / 0.1980 s` | `0.2031 / 0.2013 / 0.2021 s` | **`1.0350×`** | `[1.0025, 1.0686]` | `0.0262` | **`faster`** |

- **`tools/parity_gate.py` verdict:** **`QUALIFIED`** (`EXIT: 0`, `7/7` cells `faster`, 95% two-sided CI lower bound `> 1.000×` on every cell, `0.0000` WER vs HF).
- **Progression vs. baseline (`track2-speech-abba1`, `2ba1d7d6`):** `c2_lights+library` improved from `0.7673×` (`0.265/0.259/0.268 s`) to **`1.0350×`** (`0.194/0.194/0.198 s`, **+34.9% speedup**); C1 improved from `1.0214–1.7758×` to **`1.2561–2.0912×`**.
- Updated `whisper-large-v3-turbo` in `src/runtime/approvals.cc` to `PerformanceStatus::kQualified` and recorded the D-126 `kF16AttentionOperands` `attention.cross` evidence digest in `src/runtime/numerical_evidence.cc`.

## 3. Verification & Static Checks

- **Unit tests (`spark-b`, `cross` binaries, `--shared`)**: `whisper_test`, `planner_test` (`171/171`), `approvals_test` (`7/7`), and `component_admission_test` all passed.
- **Static checks (workstation)**: `git diff --check`, `python3 tools/llmp_boundaries.py` (`967 files, 0 problem(s)`), `python3 tools/llmp_headers.py`, and SDK `clang-format` on all touched hunks clean.
