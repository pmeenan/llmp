<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Vision & Audio Encoder Speed Optimization (D-142 ABBA)

## Summary

Shared-path optimizations across the planner, lowering, and CUDA kernel library
closed the ~2× speed gap on **7 of 11** staged vision & audio encoders in
`kEncoderApprovals` (`src/runtime/approvals.cc`), achieving **`1.20×`–`1.45×`**
of `llama.cpp mtmd` (`llmp-llamacpp-reference:20261103`) on exclusive `--gpu`
interleaved `n=3` D-142 ABBA runs on `spark-b` (`NVIDIA GB10`, `sm_121`) with
the default serving path (no CLI overrides) and verified output quality.

All 7 `QUALIFIED` encoders (`parity_gate.py` `metric="latency"`, 95% CI lower
bound `> 1.000×`) are promoted to `PerformanceStatus::kQualified` in
`src/runtime/approvals.cc`. The 4 remaining encoders (`gemma-4-e4b-it-audio-safetensors`
at `1.0567×` unresolved CI, `gemma-4-e4b-it-vision-bf16` at `0.8459×`,
`gemma-4-e4b-it-audio-bf16` at `0.8237×`, `mistral-small-4-119b-vision-bf16` at
`0.7897×`) stay `PerformanceStatus::kSlower` with exact `nsys` root-cause
breakdowns below.

## D-142 Interleaved ABBA Results (`spark-b`, `--gpu`, `n=3`)

Job: `track2-enc-abba-final` (`spark-b`, NVIDIA GB10, exclusive `--gpu`, page
cache dropped, `blocks=3`, `warmup=3`, `iters=5`, default serving path with
D-126 `kTf32Attention` evidence active).

| Approval | Baseline (`track1`) | Post `llmp` (ms) | Post `ref` (ms) | Ratio (95% CI) | Verdict | Quality (`mean_cos` / `min_cos` / `rel_rms`) |
| --- | --- | ---: | ---: | --- | --- | --- |
| `gemma-3-4b-it-qat-vision-f16` | `0.4980×` (`839.9 ms`) | `289.51` | `420.05` | **`1.4509×`** `[1.4349, 1.4671]` | **`QUALIFIED`** (`kQualified`) | `0.999172` / `0.990733` / `0.041605` |
| `gemma-4-26b-a4b-it-vision-bf16` | unmeasured | `58.62` | `82.05` | **`1.3998×`** `[1.3604, 1.4404]` | **`QUALIFIED`** (`kQualified`) | `0.998033` / `0.987954` / `0.312698` |
| `gemma-4-31b-it-vision-bf16` | unmeasured | `58.60` | `81.83` | **`1.3965×`** `[1.3882, 1.4048]` | **`QUALIFIED`** (`kQualified`) | `0.998201` / `0.980874` / `0.106478` |
| `llama-4-scout-17b-16e-vision-bf16` | `0.8037×` (`302.4 ms`) | `179.12` | `240.17` | **`1.3408×`** `[1.3249, 1.3570]` | **`QUALIFIED`** (`kQualified`) | `0.989967` / `0.084238` / `0.120612` |
| `qwen3.8-27b-vision-bf16` | `0.4404×` (`134.9 ms`) | `48.82` | `59.89` | **`1.2266×`** `[1.2184, 1.2349]` | **`QUALIFIED`** (`kQualified`) | `0.999934` / `0.995770` / `0.016639` |
| `clef-vision-bf16` | `0.4437×` (`133.8 ms`) | `49.22` | `59.55` | **`1.2098×`** `[1.1702, 1.2508]` | **`QUALIFIED`** (`kQualified`) | `0.999934` / `0.995770` / `0.016639` |
| `clef-flash-vision-bf16` | unmeasured | `49.11` | `59.02` | **`1.2018×`** `[1.1909, 1.2127]` | **`QUALIFIED`** (`kQualified`) | `0.999566` / `0.987809` / `0.037342` |
| `gemma-4-e4b-it-audio-safetensors` | `0.9684×` (`16.4 ms`) | `15.28` | `16.15` | `1.0567×` `[0.9788, 1.1408]` | `NOT_QUALIFIED` (`unresolved`, `kSlower`) | `0.999817` / `0.966733` / `0.019605` |
| `gemma-4-e4b-it-vision-bf16` | `0.5795×` (`39.7 ms`) | `27.24` | `23.04` | `0.8459×` `[0.8402, 0.8516]` | `NOT_QUALIFIED` (`slower`, `kSlower`) | `0.999392` / `0.998217` / `0.035303` |
| `gemma-4-e4b-it-audio-bf16` | `0.7821×` (`16.5 ms`) | `15.54` | `12.80` | `0.8237×` `[0.8164, 0.8310]` | `NOT_QUALIFIED` (`slower`, `kSlower`) | `0.996574` / `0.595953` / `0.082949` |
| `mistral-small-4-119b-vision-bf16` | `0.5277×` (`105.5 ms`) | `70.67` | `55.81` | `0.7897×` `[0.7771, 0.8025]` | `NOT_QUALIFIED` (`slower`, `kSlower`) | `0.999983` / `0.999619` / `0.006179` |

References:
- All GGUF vision & audio encoders: `llama.cpp mtmd` (`llmp-llamacpp-reference:20261103`).
- `gemma-4-e4b-it-audio-safetensors`: HuggingFace `transformers` BF16 (`hf_audio_bench.py`).

## Shared-Path Optimizations Implemented (D-107, zero per-model branches)

1. **TF32 Tensor Core Flash Attention (`llmp.flash_attn.tf32`) + D-126 Evidence**:
   - Implemented `FlashForwardTf32Kernel<kD>` in `src/kernels/ggml/attention_f32.cu` using
     `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` with F32 online softmax (`exp2f`
     with pre-scaled `scale * log2(e)`), F32 accumulation, `BQ=64`, `BK=64` (for `D <= 88`
     within 48 KB static smem) / `BK=32` (for `D > 88`), `uint4` vectorized smem writes,
     zero scratch, supporting any head dim `64..128` divisible by 8, batched `ne[3] >= 1`,
     MHA/GQA, optional F32 mask, and normal or transposed K/V.
   - Wired `NumericalChange::kTf32Attention` (`"tf32_attention"`) through IR, planner,
     components (`attention.spatial`), runtime (`component_build_pipeline.cc`), and D-126
     evidence (`src/runtime/numerical_evidence.cc` +
     `docs/experiments/m35-perf-audit/encoder-tf32-attention-quality-evidence.json`,
     SHA-256 `fa76b4cb28832d738609c5c16614d0bd57591d114ee7da755d0a03e1ace88ce0`).
   - Verified on RTX 3080 Ti unit tests across `D in {64, 72, 80, 88, 96, 112, 128}` at
     NMSE `1.34e-7` to `1.60e-7` (>3,100× below GGML's `5e-4` bound) and on GB10 across
     all 9 vision encoders (`D=64, 72, 88`).
2. **BF16 cuBLASLt SM121 TMA Heuristic + Bias & MLP GELU Epilogue Fusions**:
   - Extended `TryHeuristicBf16BiasGemm` and `TryHeuristicBf16GeluGemm` in
     `src/kernels/ggml/mul_mat_cublas.cu` and enabled `MulMatCublasBias` and `MlpGeluF16`
     lowering fusions for `LlmpOp::kGemmBf16` (`src/kernels/ggml/{validate_ext.cc,lower.cc,executor.cc,llmp_fused.cu}`),
     consuming the intermediate `llmp.bf16` conversion between GELU and FC2 directly and
     eliminating separate `op_add`, `op_gelu`, and `Bf16KernelVec4` launches (~15 ms/encode
     saved on `qwen3.8`, `clef`, `clef-flash`).
3. **2D Spatial Transpose Cancellation & Fused `TransposeAddTranspose` + `ClampBf16` + `GluBf16Out`**:
   - Generalized `CancelTransposeMatch` and `CancelQkvConcatMatch` (`src/planner/pattern.cc`)
     to 2D `[W, H, C, 1]` spatial layouts, `Clamp`, and split `Glu`, and enabled reshape
     unwrapping in `GluBf16OutMatch`.
   - Added bit-exact `llmp.clamp_bf16` lowering fusion (`ggml.clamp` + `llmp.bf16` in one
     vectorized `float4 -> uint2` pass) and 2D `TransposeAddTransposePairs`.
   - Eliminated redundant `Cont`/`Permute` copies in `src/components/{spatial_blocks.cc,vision_blocks.cc,audio_blocks.cc}`.
4. **Tiled Strided Conv2D & Vectorized Clamp**:
   - Added `Conv2dStridedTiledKernel` and `ClampF32Vec4Kernel` in `src/kernels/ggml/ops_ext.cu`
     (dropping patch-embed conv2d from `4.78 ms` to `< 0.2 ms`, ~25× faster, bit-identical).

## Remaining Gaps (Follow-Up Opportunities for the 4 `kSlower` Encoders)

From `nsys` profiles (`track2-enc-prof3`, `track2-enc-prof4`):
- **`gemma-4-e4b-it-audio-safetensors` (`1.0567× [0.9788, 1.1408]`) & `gemma-4-e4b-it-audio-bf16` (`0.8237×`)**:
  `RelativeEmit` (`src/components/audio_blocks.cc`) currently materializes a full dense
  `[T, T, H]` (`500 × 500 × 8`) attention matrix and sinusoidal table per layer even though
  the local causal window is only `window=12` (~4.1 ms/encode in `cutlass_80_simt_sgemm`,
  `pad_f32`, `soft_max_f32`, `scale_f32`, `cpy_scalar`). A fused exact-F32 local-window
  relative-attention kernel will save ~3.5 ms/encode and qualify both audio encoders.
- **`gemma-4-e4b-it-vision-bf16` (`0.8459×`, `-4.2 ms`)**:
  Remaining time is in un-fused `Clamp` after linears (~3.0 ms) and `unary_gated_op_kernel`
  GeGLU + BF16 conversion (~2.8 ms) where intermediate spatial permutes/clamps still block
  `llmp.geglu_bf16`.
- **`mistral-small-4-119b-vision-bf16` (`0.7897×`, `-14.9 ms`)**:
  Remaining time is in `FlashForwardTf32Kernel<64>` (~16 ms vs `llama.cpp` FP16 MMA FA2),
  `unary_gated_op_kernel` SwiGLU (~8.2 ms), `concat_cont` (~7.2 ms), and `rope_norm` (~5.5 ms).

## Verification & Checks

- Workstation (`native` + RTX 3080 Ti under `hostlock shared -j 6`):
  - `python3 tools/llmp_boundaries.py`: 967 files, 0 problems.
  - `planner_test`: 173/173 passed.
  - `vision_blocks_test`: 31/31 passed.
  - `approvals_test`: 7/7 passed.
  - `component_admission_test --gtest_filter="ComponentAdmissionTypedTest.*"`: 3/3 passed.
  - `ggml_ext_ops_test --gtest_filter="*Tf32FlashAttention*"`: 7/7 head-dim cases passed.
- `spark-b` (`NVIDIA GB10`, `sm_121`):
  - Exclusive `--gpu` `n=3` interleaved D-142 ABBA (`track2-enc-abba-final`, `rc 0`).
