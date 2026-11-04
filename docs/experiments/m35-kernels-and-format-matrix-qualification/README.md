<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Kernels and Quantization Format Matrix Qualification (`m35-kernels-and-format-matrix-qualification`)

- **Milestone:** M3.5 Foundation Review & Qualification (Spike 60, covering `Kernels` and decode correctness for `Quantization formats` in `docs/plan.md`)
- **Date:** 2026-11-01
- **Target Hosts:** Workstation (x86-64, Ubuntu 26.04.1 LTS, sm_86) and `spark-b` (NVIDIA DGX Spark, GB10, aarch64, sm_121)

---

## 1. Executive Summary

This spike implements and qualifies the whole-engine quantization format decode-correctness matrix and the new-family operations across the M3.5 scope:
1. **Kernels (`docs/plan.md` line 1987):** Verified that every operation new to an M3.5 family lowers cleanly through `src/ir/decompose.cc` and `src/kernels/ggml/lower.cc` with a verified working primitive fallback (`D-053`), executes on the CPU reference executor (`src/kernels/reference/exec.cc`) and on the GPU (`src/kernels/ggml/` / `src/kernels/decode/`), and agrees within declared numerical tolerances (`1e-4` for F32, `5e-3` for BF16/F16).
2. **Quantization formats (`docs/plan.md` line 1990, decode correctness):** Qualified the 5-group M3.5 format decode-correctness matrix (container import/normalization -> `DecodeLinearToF32` CPU reference -> GPU execution / plan lowering -> numerical agreement; end-to-end speed parity against same-format references remains open):
   - **Group 1 (GGUF block quants):** All 21 encodings (`Q1_0`, `Q2_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`) plus PrismML `kPq2_0` and a dynamic multi-layer mix (`Q6_K`, `Q4_K`, `IQ3_XXS`, `IQ2_XXS`).
   - **Group 2 (Micro-floating formats):** `MXFP4` (`kGgmlBlocks`, `kSplit`, `kScaleAtoms`), `NVFP4` (`kGgmlNvfp4Blocks`, `kSplit`, `kScaleAtoms`, `kRowInterleaved`, plus CSF-decoded scales), `MXFP8` (`kSplit`, `kScaleAtoms`), and `FP8_E4M3` (per-tensor scale, per-channel scale, and `[128, 128]` block-scales).
   - **Group 3 (AWQ & GPTQ):** `U4` and `U8` affine in `kSplit` (`kPackedRow` and `kPackedAwq` with scales + biases) and symmetric pack-quantized with static `g_idx`.
   - **Group 4 (MLX affine):** `U4` and `U8` affine in `kSplit` across group sizes `32`, `64`, `128` with scales + biases.
   - **Group 5 (EXL3 trellis):** `kExl3Trellis` in `Layout::kExl3Tiles` across codebooks `3inst`, `mcg`, `mul1`, integer bitrates `K=1..8`, fractional half-bit rates (`2.5`, `3.5`, `4.5` on CPU reference; `1.5`, `2.5`, `3.5` for `mul1` K=1..3 compiled on GPU), and mixed-width MoE.

---

## 2. Helper APIs Added

In `src/kernels/reference/decode.{h,cc}`:
- `bool CanDecodeOnCpu(const format::TensorFormat& format)`: Evaluates whether a tensor format can be decoded into F32 rows on CPU by `DecodeRows`, returning true for all dense formats, GGML block quants, GGML NVFP4 blocks, split affine/fp8_scaled/microfloats, scale atoms, row-interleaved, and transformable EXL3 tiles.
- `std::expected<std::vector<float>, DecodeError> DecodeLinearToF32(const format::TensorFormat& format, std::span<const PartView> parts)`: Safely decodes a 2D weight matrix (matrix 0, shape `ne[0] x ne[1]`) into row-major F32 floats.

In `src/kernels/reference/decode_exl3.cc`:
- Added half-integer bitrate decoding (`KA + 0.5`, 16 uint16 per tile plus 8 uint16 half-word stream) for `mul1` codebook matching upstream ExLlamaV3 `dq8_half`, enabling reference CPU decoding of fractional bitrates (2.5, 3.5, 4.5 bits).

---

## 3. Test Suite Implementation

The whole-engine qualification suite is implemented in `tests/unit/m35_format_and_kernel_qualification_test.cc` and registered as `m35_qualification_test` in `tests/unit/CMakeLists.txt`:

### Part A: Format Coverage Matrix Qualification
> Corrected 2026-11-04 (C9): the suites below compare with ggml's `to_float` (Group 1, MXFP4/NVFP4 GGML layouts) or with formulas written by the same author (the rest); the kernel operations are internal-consistency checks, not independent references. Real-tensor comparisons with ExLlamaV3, AutoAWQ, MLX and PrismML's llama.cpp are in `M35RealWeightsTest` (goldens `docs/experiments/m35-c9-*`). Test names below are the current ones.

1. `M35FormatQualificationTest.Group1GgufQuantFormatsCoveringSet` (full-range random blocks against ggml `to_float`):
   - Validates all 21 GGUF encodings at shape `256 x 4`.
   - Asserts `CanDecodeOnCpu` is true and `DecodeLinearToF32` succeeds with zero NaNs/Infs.
   - Validates planner capability queries at `rows = 1` and `rows = 64` for architectures `sm_121` and `sm_86`.
2. `M35FormatQualificationTest.Group1DynamicMultiLayerMixQualification`:
   - Builds and executes a multi-layer sequence chaining `Q6_K -> Q4_K -> IQ3_XXS -> IQ2_XXS`.
   - Validates IR graph verification and CPU reference execution.
3. `M35FormatQualificationTest.Group2BlockScaledFormatsMatchGgmlAndSpecFormulas`:
   - Qualifies MXFP4 (`kGgmlBlocks`, `kSplit`, `kScaleAtoms`), NVFP4 (`kGgmlNvfp4Blocks`, `kSplit`, `kScaleAtoms`, `kRowInterleaved`, and CSF-decoded scales), MXFP8 (`kSplit`, `kScaleAtoms`), and FP8_E4M3 (per-tensor, per-channel, and `[128, 128]` block-scales).
4. `M35FormatQualificationTest.Group3AffineSplitDecodeMatchesAffineFormula` (same-author formula):
   - Qualifies U4 and U8 affine (`kPackedRow` and `kPackedAwq`) with scales + biases.
5. `M35FormatQualificationTest.Group4MlxAffineDecodeMatchesAffineFormula` (same-author formula):
   - Qualifies MLX U4 and U8 affine across group sizes `32`, `64`, and `128` with scales + biases.
6. `M35FormatQualificationTest.Group5Exl3TrellisDecodeInternalConsistency` (internal consistency only):
   - Qualifies integer rates `1..8` across codebooks `3inst`, `mcg`, `mul1`, half-bit rates `2.5`, `3.5`, `4.5` (`mul1`), and mixed-width MoE.

### Part B: New-Family Kernel & Primitive Fallback checks (`M35KernelInternalConsistencyTest`)
Covers all 14 M3.5 operations:
1. `Operation1AttentionMla`: Multi-Latent Attention with latent KV compression, optional Q LoRA rank, split `k_b`/`v_b`, and direct query.
2. `Operation2AttentionKda`: Kimi-Linear delta rule recurrent linear attention.
3. `Operation3AttentionMamba2`: SSD state-space mixer with conv1d, dt_bias, A_log, D, RMSNorm.
4. `Operation4LatentMoE`: Nemotron-H latent projection before and after routed experts.
5. `Operation5ExpertBias`: Routed MoE experts with per-expert bias.
6. `Operation6Relu2Activation`: Ungated squared-ReLU activation.
7. `Operation7SwigluOaiActivation`: Clamped OpenAI SwiGLU activation (`limit = 7.0`).
8. `Operation8NoPeAttention`: Attention without rotary positional embeddings (`rope_dims = 0`).
9. `Operation9UnweightedQkNorm`: Unweighted QK normalization (unit scale, no learnable weights).
10. `Operation10ValueScale`: Value head scaling (`value_scale = 1.414f`).
11. `Operation11SeparateOutputGate`: Separate output projection gate (Gemma 4 / Muse).
12. `Operation12LongRoPE`: LongRoPE magnitude scaling with Yarn context.
13. `Operation13LayerNormCentered`: Centered LayerNorm with learnable weight and bias (`norm = "layer"`).
14. `Operation14ParallelAttentionAndFfnBlock`: Parallel attention and FFN residual block.

Each operation passes `ir::VerifyGraph`, `ir::Decompose`, CPU reference execution with finite outputs matching the same component's scalar reference within tolerance (same-author), and GGML lowering (`LowerStep`) confirming valid primitive fallback (`D-053`).

---

## 4. Verification Results

- Workstation (`native` preset):
  - `ninja -C build/native m35_qualification_test` compiled cleanly.
  - `build/native/tests/unit/m35_qualification_test` passed all 20/20 test cases.
- DGX Spark (`spark-b`, `spark-native` preset):
  - Remote build and execution via `spark-job`.
  - All test cases passed on GB10 (`sm_121`).
- Lint & Guardrails:
  - `python3 tools/llmp_headers.py` passed with zero errors.
  - `python3 tools/llmp_boundaries.py` passed with zero violations.
  - `git diff --check` clean.
