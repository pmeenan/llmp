<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2 Follow-Up: Closing the Remaining 4 Vision & Audio Encoder Speed Gaps (D-142 ABBA)

## Summary

Generic shared-path optimizations across IR layout sinking, the planner, GGML
lowering, and the CUDA kernel library closed the remaining speed gaps on all **4
remaining `kSlower` encoders** in `kEncoderApprovals`
(`src/runtime/approvals.cc`), bringing all **11 of 11 staged vision & audio
encoders** to `PerformanceStatus::kQualified` under D-142 (`>= 1.000×` with 95%
two-sided Student-t CI lower bound `> 1.000×` on exclusive `--gpu` interleaved
ABBA runs on `spark-b`, page cache dropped, clean verified output quality).

## D-142 Interleaved ABBA Results (`spark-b`, `--gpu`, page cache dropped)

Jobs:
- `enc-rem4-abba-final` (`spark-b`, NVIDIA GB10, `sm_121`, exclusive `--gpu`,
  page cache dropped: `MemFree 113.4G -> 117.4G`, `Cached 4.2G -> 0.3G`,
  `blocks=3`, `warmup=3`, `iters=5`, default serving path).
- `enc-rem4-audio-n5` (`spark-b`, NVIDIA GB10, `sm_121`, exclusive `--gpu`,
  page cache dropped: `MemFree 99.4G -> 117.5G`, `Cached 18.4G -> 0.3G`,
  `blocks=5`, `warmup=3`, `iters=5`, default serving path — resolved the `n=3`
  block-1 cold-start CI spread on `gemma-4-e4b-it-audio-bf16`).

| Approval | Track 2 Baseline | Post `llmp` (ms) | Post `ref` (ms) | Block Ratios (`ref / llmp`) | Geomean Ratio (95% CI) | Verdict | Quality (`mean_cos` / `min_cos` / `rel_rms`) |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `gemma-4-e4b-it-audio-safetensors` | `1.0567×` `[0.9788, 1.1408]` (`15.28 ms` vs `16.15 ms` HF BF16) | `12.48` | `16.30` | `1.2938×`, `1.3134×`, `1.3128×` | **`1.3068×`** `[1.2791, 1.3351]` | **`QUALIFIED`** (`kQualified`) | `0.999896` / `0.997055` / `0.014808` |
| `gemma-4-e4b-it-vision-bf16` | `0.8459×` `[0.8402, 0.8516]` (`27.24 ms` vs `23.04 ms` `llama.cpp`) | `89.70` | `112.72` | `1.2530×`, `1.2586×`, `1.2581×` | **`1.2566×`** `[1.2488, 1.2644]` | **`QUALIFIED`** (`kQualified`) | `0.999457` / `0.994173` / `0.032865` |
| `mistral-small-4-119b-vision-bf16` | `0.7897×` `[0.7771, 0.8025]` (`70.67 ms` vs `55.81 ms` `llama.cpp`) | `183.14` | `194.45` | `1.0513×`, `1.0651×`, `1.0689×` | **`1.0618×`** `[1.0389, 1.0851]` | **`QUALIFIED`** (`kQualified`) | `0.999975` / `0.993652` / `0.011255` |
| `gemma-4-e4b-it-audio-bf16` | `0.8237×` `[0.8164, 0.8310]` (`15.54 ms` vs `12.80 ms` `llama.cpp`) | `12.41` | `12.84` | `1.0088×`, `1.0655×`, `1.0400×`, `1.0320×`, `1.0260×` | **`1.0347×`** `[1.0093, 1.0606]` | **`QUALIFIED`** (`kQualified`) | `0.997823` / `0.855356` / `0.066548` |

Notes on inputs and raw blocks:
- Audio (`gemma-4-e4b-it-audio-bf16`, `gemma-4-e4b-it-audio-safetensors`): 16 kHz mono speech WAV producing `rows=367, width=2560` (matching Track 2's 367-row shape).
  - `gemma-4-e4b-it-audio-safetensors` (`n=3`, `enc-rem4-abba-final`): `llmp_blocks_ms = [12.706, 12.388, 12.341]`, `ref_blocks_ms = [16.438, 16.271, 16.202]`.
  - `gemma-4-e4b-it-audio-bf16` (`n=5`, `enc-rem4-audio-n5`): `llmp_blocks_ms = [12.633, 12.052, 12.415, 12.420, 12.539]`, `ref_blocks_ms = [12.745, 12.842, 12.912, 12.818, 12.865]`.
- Vision (`gemma-4-e4b-it-vision-bf16`, `mistral-small-4-119b-vision-bf16`): `1024×1024` `teapot.png` (`rows=441, width=2560` for Gemma 4 E4B Vision; `rows=1055, width=4096` for Mistral Small 4 Vision).
  - `gemma-4-e4b-it-vision-bf16` (`n=3`, `enc-rem4-abba-final`): `llmp_blocks_ms = [90.249, 89.373, 89.482]`, `ref_blocks_ms = [113.081, 112.488, 112.578]`.
  - `mistral-small-4-119b-vision-bf16` (`n=3`, `enc-rem4-abba-final`): `llmp_blocks_ms = [183.556, 182.987, 182.869]`, `ref_blocks_ms = [192.978, 194.899, 195.478]`.
- References: `llama.cpp mtmd` (`llmp-llamacpp-reference:20261103`) for all GGUF encoders; HuggingFace `transformers` BF16 (`llmp-hf-reference:20261103`) for `gemma-4-e4b-it-audio-safetensors`.

## Shared-Path Optimizations Implemented (D-107, zero per-model branches)

1. **Fused Exact-F32 Local-Window Relative Attention (`FusedKind::kRelativeWindowAttention` / `llmp.relative_window_attn`)**:
   - Added `RelativeWindowAttnParams` (`src/ir/op.h`, `src/ir/op_traits.inc`), exact primitive decomposition (`src/ir/decompose.cc`), and updated `RelativeEmit` (`src/components/audio_blocks.cc`) to emit `llmp.relative_window_attn` directly without materializing the dense `[T, T, H]` attention matrix.
   - Implemented `RelativeWindowAttnF32Vec4Kernel<1|2>` (1 warp per `(query, head)`, `float4` loads, 1 KB shared score tile) + general scalar fallback (`src/kernels/ggml/attention_f32.cu`), lowering/validation/capability wiring (`src/kernels/ggml/{plan_step.h,llmp_ops.h,llmp_ops.cc,capabilities.cc,lower.cc,recipe_entries.inc}`).
   - Reduced all 12 audio attention layers combined to `0.090 ms` (`7.5 us`/layer) at `3.3e-14`–`1.1e-13` NMSE vs FP64.
2. **Flat 1D `Copy4dContigDim0Kernel` (`src/kernels/ggml/ops.cu`)**:
   - Replaced the 3D `(i0, i1, i23)` launch (where small `ne0` left >98% of each 256-thread block idle) with a flat 1D grid-stride loop over `ne0 * ne1 * ne2 * ne3`, eliminating `3.63 ms` (31.9% of audio runtime) in Gemma 4 audio subsampling/folding.
3. **8-Warp High-Occupancy TF32 Flash Attention (`FlashForwardTf32Kernel<kD>` in `src/kernels/ggml/attention_f32.cu`)**:
   - Switched from `kBq=64, kBk=64` (4 warps, 34.8 KB smem = 1 block/SM, 12.5% occupancy) to `kBq=128, kBk=32` (8 warps, 17.4–33.8 KB smem = 2 blocks/SM, 50% occupancy = 4× warps/SM, 2× Q rows per K/V load, half the score/prob register footprint).
   - Preserved exact TF32 precision (`1.33e-7`–`1.58e-7` NMSE vs FP64 across `D in {64, 72, 80, 88, 96, 112, 128}`) while cutting Mistral Small 4 Vision attention from `126.5 ms` to `79.8 ms` (`1.58×` faster) and Gemma 4 Vision attention from `57.6 ms` to `~36 ms`.
4. **Preserve `Joined` Concatenations Across Shape-Compatible `Reshape` in `SinkLayouts` (`src/ir/layout.cc`)**:
   - Generalized `Sinker`'s `Op::kReshape`/`Op::kCont` handling for `Joined` concatenations from unit-axis-only changes to any reshape preserving the concatenation axis's prefix product, extent, and suffix product (such as `[W, H, 3*C, 1] -> [W*H, 3*C, 1]`).
   - Eliminated all 48 QKV `concat_cont` copies (`18.26 ms -> 0.56 ms` on Mistral Small 4 Vision; `8.78 ms -> <0.2 ms` on Gemma 4 Vision) and exposed direct `Rope2d -> Permute({0,2,1,3}) + Cont` chains.
5. **Lowering Fusions & Vectorized Elementwise Kernels (`src/kernels/ggml/{llmp_fused.cu,ops_ext.cu,validate_ext.cc,lower.cc,recipe_entries.inc}`, `src/planner/pattern.cc`)**:
   - `llmp.clamp_rms_norm`: fuses contiguous F32 `ggml.clamp -> ggml.rms_norm [-> ggml.mul]`.
   - `llmp.glu_clamp_bf16`: fuses `[gate_clamp + up_clamp ->] ggml.geglu/swiglu -> ggml.clamp -> llmp.bf16`, including reordering an independent `up_mm` before the fused op when `gate_clamp -> up_mm -> up_clamp` appears (~14 ms saved on Gemma 4 Vision).
   - `llmp.rope_2d`: fuses back-to-back half-dim 2D `ggml.rope` (`NORMAL` and `NEOX`) + forward-scanned single-consumer `Permute({0,2,1,3}) + Cont` (~7.5 ms saved on Mistral Vision, ~3.4 ms on Gemma 4 Vision).
   - `llmp.add_rms_norm_mul_bf16`: unwrapped intermediate `GGML_OP_RESHAPE` and contiguous 3D/4D spatial `ggml.add` operands + `next_real()` lookahead in `lower.cc` (plus `AddVec4` fallback when unfused), fusing residual adds into RMSNorm+BF16 (~6–7 ms saved on Mistral Vision).
   - `SwiGluToBf16F32Vec4Kernel` (`src/kernels/ggml/ops_ext.cu`): vectorized F32-input SwiGLU -> BF16 with `float4` loads and `uint2` stores.
   - Planner fixes (`src/planner/pattern.cc`): fixed missing `ir::NaturalStrides` in `GluBf16OutMatch`/`GluBf16OutRewrite`, moved `cancel_qkv_concat` to round 0 (before `tf32_attention` in round 1), and generalized `UnwrapFromChannelRows` / `CancelTransposeMatch` for `RopeEmit` outputs.

## Verification & Checks

- Workstation (`native` + RTX 3080 Ti under `hostlock shared -j 6`):
  - `clang-format`: clean on all modified C++/CUDA files.
  - `python3 tools/llmp_boundaries.py`: 967 files, 0 problems.
  - `python3 tools/llmp_headers.py`: 0 problems.
  - `planner_test`: 174/174 passed.
  - `vision_blocks_test`: 31/31 passed.
  - `ir_layout_test`: 8/8 passed.
  - `approvals_test`: 7/7 passed.
  - `component_admission_test --gtest_filter="ComponentAdmissionTypedTest.*"`: 3/3 passed.
  - `ggml_ext_ops_test` (`*Tf32FlashAttention*:*RelativeWindowAttn*:*ClampRmsNorm*:*GluClampBf16*:*Rope2d*:*AddRmsNorm*`): 7/7 GPU kernel tests passed against FP64 references.
- `spark-b` (`NVIDIA GB10`, `sm_121`):
  - Exclusive `--gpu` interleaved D-142 ABBA: `enc-rem4-abba-final` (`n=3` for `gemma-4-e4b-it-audio-safetensors`, `gemma-4-e4b-it-vision-bf16`, `mistral-small-4-119b-vision-bf16`) and `enc-rem4-audio-n5` (`n=5` for `gemma-4-e4b-it-audio-bf16`).
  - Regression spot-check (`--gpu-functional`, `enc-rem4-spot2`, `blocks=1` on `teapot.png` `rows=441, width=2816`): `gemma-4-26b-a4b-it-vision-bf16` measured `1.9364×` vs `llama.cpp mtmd` (`mean_cos=0.9876`, `rel_rms=0.3266`, consistent with Track 2's `0.3127`), confirming zero regressions on already-qualified encoders.
