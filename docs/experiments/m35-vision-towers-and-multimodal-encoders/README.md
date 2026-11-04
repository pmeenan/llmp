<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Vision Towers and Multimodal Encoders Report

> **Status (slice 0h, 2026-11-03):** Slice 0g deleted `vision_encoder` (the Gemma 4 vision-layer graph, patch/merge/M-RoPE helpers) and `tests/unit/vision_encoder_test.cc`; their expected values had no generator. No vision or audio encoder component exists and chat `image_url`/`input_audio`/`video_url` parts refuse with `400`. What stands is the archived-checkpoint inspection described here, as history (`C8`).

- **Verified Multimodal Families:**
  - Qwen3-VL / Clef / Clef-Flash (`qwen3_5_vision`)
  - Qwen3-Omni / Clef-Omni (`qwen3_omni_moe_vision_encoder` with DeepStack tap layers `[8, 16, 24]`)
  - Gemma 4 Vision (`gemma4_vision` on `embeddinggemma-2`, `gemma-4-12B`, etc.)
  - Gemma 3 SigLIP (`siglip_vision_model` on `gemma-3-27b-it`)
  - Llama 4 Scout (`llama4_vision_model` with `pixel_shuffle_ratio = 0.5`)
  - Pixtral (`pixtral` on `Mistral-Small-4-119B`, `Mistral-Medium-3.5-128B`)
  - GLM Vision / Glm4v (`glm5_next_vision` on `GLM-5.3-Flash`)
  - DeepSeek V4 / V4.1 Vision (`deepseek_v41_vision` with `downsample_ratio = 3` and N-layout token ordering)

## 1. Overview & Architecture

Multimodal vision backbones in M3.5 bridge raw visual media (images, video clips) into token embeddings for autoregressive decoders and typed schema heads:
1. **Configuration Normalization (`ParseVisionEncoderConfig`):** Unifies diverse container schemas across HuggingFace (`vision_config`, `thinker_config.vision_config`, `siglip_vision_model`, `llama4_vision_model`) and GGUF into `VisionEncoderConfig`.
2. **Grid Geometry & Patch Tokens (`ComputeVisionPatchGrid`, `ComputeVideoTimestampedGrid`):**
   - Calculates patch dimensions $pw \times ph$ aligned to family-specific merge constraints (e.g. $2\times 2$ spatial merge in Qwen3-VL/GLM).
   - Computes temporal grouping across video frames and samples 2 fps frame timestamps.
3. **Patch Extraction & Spatial Merge (`ExtractImagePatches2x2`, `SpatialMerge2x2`):**
   - Planar CHW patch extraction into contiguous spatial vectors.
   - $2\times 2$ spatial merge: concatenates $[(r_0, c_0), (r_0, c_1), (r_1, c_0), (r_1, c_1)]$ into $4\times \text{hidden\_size}$ tokens.
4. **Position Embeddings & Layout Ordering:**
   - **Interleaved 3D M-RoPE (`BuildInterleavedMRoPE3D`, `BuildQwenMRopePositions`):** encodes $(t, h, w)$ tracks across rotary dimension sections (e.g. `[24, 20, 20]`).
   - **Gemma 4 Bidirectional Span Mask (`BuildGemmaBidirectionalSpanMask`):** permits full bidirectional attention within image token spans while maintaining causal attention for text.
   - **DeepSeek N-Layout Permutation (`PackDeepSeekNLayoutRowPairs`):** row-pair zig-zag ordering for CSA compression, verified as an exact bijection.
5. **Checkpoint Inspection (`InspectVisionCheckpoint`):** Identifies vision configs and tensor prefixes across `.safetensors` and `.gguf` archives.

## 2. Multimodal Family Matrix

| Family | Model Type | Depth | Hidden Size | Heads | Patch Size | Spatial Merge / Downsample | Key Specifics |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `kQwen3Vl` | `qwen3_5_vision` | 27 | 1152 | 16 | 16 | $2\times 2$ spatial merge | Interleaved M-RoPE `[24, 20, 20]`, DeepStack taps |
| `kGemma4Vision` | `gemma4_vision` | 16 / 27 | 768 / 1152 | 12 / 16 | 16 | Pooling kernel 3 | 280 soft output tokens, bidirectional span mask |
| `kSigLip` | `siglip_vision_model` | 27 | 1152 | 16 | 14 | $1\times 1$ | 896px fixed canvas, SigLIP vision tower |
| `kLlama4Vision` | `llama4_vision_model` | 34 | 1408 | 16 | 14 | Pixel shuffle 0.5 | 336px tile grid, 4096-d output projection |
| `kPixtral` | `pixtral` | 24 / 48 | 1024 / 1664 | 16 | 14 | $1\times 1$ | 1540px variable aspect ratio, 2D RoPE |
| `kGlm4vVision` | `glm5_next_vision` | 24 | 1024 | 16 | 14 | $2\times 2$ spatial merge | SwiGLU limit 10.0, temporal patch size 2 |
| `kDeepSeekOcr2` | `deepseek_v41_vision` | 32 | 1024 | 16 | 14 | Downsample ratio 3 | N-layout row-pair ordering, max tokens 1024 |

## 3. Verification

- `tests/unit/vision_encoder_test.cc`:
  - `ParseVisionEncoderConfigRecognizesAllMultimodalFamilies`: verified config parsing across all 8 family configurations.
  - `ComputeVisionPatchGridCalculatesExactGrids`: verified patch counts, spatial alignment, Gemma 4 token caps, and DeepSeek downsampling.
  - `ComputeVideoTimestampedGridCalculatesVideoTokensAndTimestamps`: verified video token counts and 2 fps timestamp intervals.
  - `ExtractImagePatches2x2ExtractsAccuratePatches`: verified pixel extraction from planar CHW images.
  - `SpatialMerge2x2Concatenates4TokensAccurately`: verified exact 4-way concatenation order.
  - `BuildInterleavedMRoPE3DAndPositionsProduceExactTracks`: verified interleaved 3D M-RoPE sections and 3-track $(t, h, w)$ tables.
  - `BuildGemmaBidirectionalSpanMaskCreatesSpanBidirectionalMask`: verified bidirectional intra-image span attention with causal boundaries.
  - `PackDeepSeekNLayoutRowPairsProducesBijectivePermutation`: verified bijective N-layout row-pair ordering on even and odd heights.
  - `InspectVisionCheckpointRecognizesRealArchivedCheckpoints`: verified real multimodal checkpoints on `/mnt/llm` (`clef-flash`, `clef-omni`, `embeddinggemma-2`, `Llama-4-Scout`) and negative verification on pure-text checkpoints.
- Static and boundary audits:
  - `python3 tools/llmp_headers.py`: PASSED (0 problems)
  - `python3 tools/llmp_boundaries.py`: PASSED (781 files, 0 problems)
  - `git diff --check`: PASSED (clean)
