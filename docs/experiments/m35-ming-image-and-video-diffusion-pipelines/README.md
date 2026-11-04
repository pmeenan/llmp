<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 52: M3.5 Ming-Image-0.1-Design, MiniMax-H3 Video Diffusion Pipelines and Phase Batching (`m35-ming-image-and-video-diffusion-pipelines`)

> **Status (slice 0h, 2026-11-03):** Slice 0g deleted `video_pipeline` and `tests/unit/video_pipeline_test.cc` (Ming-Image composition inspection, flow-match schedule, MiniMax-H3 latent grids, LTX-2.5 VAE block, phase cohort); none had a reference generator. No Ming-Image runner or composed pipeline exists (its transformer and VAE mappings are import-only, U8), and no MiniMax-H3 or LTX-2.5 component, mapping or runner exists and `/v1/videos` refuses every model with `400`. Read this report as history.

## Protocol & Provenance
- **Governing Decisions & Plan Requirements:**
  - `docs/plan.md` lines 2275–2312 (`docs/m35-families.md` lines 963–1061):
    - Image batching: Qwen-Image-2.1 and Ming-Image-0.1-Design join compatible phase work across requests. Latents and random-number state belong to each request; cancelling one retires its work without cancelling its peers.
    - Ming-Image-0.1-Design (`inclusionAI/Ming-Image-0.1-Design@208087ada1486931692c1896f38d4cd16ff3df82`): 6B DiT (`dim = 3840, n_layers = 30, n_refiner_layers = 2, n_heads = 30, patch_size = 2, in_channels = 16`, 3-axis RoPE `32/48/48`, `rope_theta = 256.0`) conditioned by BailingMM2 MoE multimodal encoder (`mllm`: `bailingmm_moe_v2_lite`, 20 layers, hidden 2048, 256 experts, selected hidden state layers `[5, 12, 20]`) through Qwen2 1.5B connector (`connector`: 28 layers, hidden 1536), AutoencoderKLQwenImage 4-channel RGBA VAE (`input_channels = 4, z_dim = 16, scaling_factor = 8.0064`), and FlowMatchEulerDiscreteScheduler (`shift = 6.0`, 12 default steps).
    - MiniMax-H3 (`MiniMaxAI/MiniMax-H3@42ed227ee7df40d41602854ae760620d6eb651fe`): 33B DiT (`hidden_size = 5376, num_layers = 50, refiner_layers = 2, num_heads = 56, head_dim = 128, ffn_hidden_size = 14336, video_latent_channels = 24, audio_latent_channels = 32, patch_size = [1, 2, 2], text_dim = 5120, adaln_out_features = 96768`), MiniMaxH3VideoVAE (24 latent channels, clip length 17, token drop 3, 24-channel mean/std), MiniMaxH3AudioVAE (32 latent channels, 2 output channels, 32 kHz, 32-channel mean/std), Qwen3-VL text encoder, and phased composition execution (`encode -> release -> denoise -> decode`, D-089).
  - `docs/decisions.md`: D-089 (phased multi-component composition), D-101 (media pipelines), D-102 (bounded request memory), D-122 (Euler discrete step progression).

## Design & Implementation

1. **Ming-Image-0.1-Design Composition Config & Flow-Matching Schedule (`tests/support/`):**
   - `struct MingImageCompositionInfo`: represents the multi-component composition parameters across `transformer`, `mllm`, `connector`, `mlp`, `vae`, and `scheduler`.
   - `InspectMingImageDirectory`: parses `transformer/config.json`, `mllm/config.json`, `connector/config.json`, `mlp/config.json`, `vae/config.json`, and `scheduler/scheduler_config.json`, verifying the presence of all 5 component configurations and validating their architectural parameters.
   - `ComputeMingFlowMatchSchedule`: calculates Euler discrete flow-matching sigmas $\sigma_i = \frac{s \cdot t_i}{1 + (s - 1) t_i}$ for $t_i \in [1, 0]$ with terminal $\sigma_{steps} = 0.0$ and shift $s = 6.0$.

2. **MiniMax-H3 Video Diffusion Config & Spatio-Temporal Token Grid (`tests/support/`):**
   - `struct MiniMaxH3ConfigInfo`: represents 33B DiT, video VAE, audio VAE, and text encoder parameters, including the 24-channel and 32-channel normalization parameters (`latents_mean`, `latents_std`).
   - `InspectMiniMaxH3Directory`: inspects `FL2VA/transformer/config.json` (or `transformer/config.json`), `video_vae/config.json`, `audio_vae/config.json`, and `text_encoder/config.json`.
   - `ComputeMiniMaxH3LatentGrid`: computes the 3D spatio-temporal latent grid and joint audio token counts:
     - Temporal downsampling: $\text{latent\_t} = 1 + (\text{num\_frames} - 1) / 4$.
     - Spatial downsampling: $32\times$ total ($16\times \text{VAE} \times 2\times \text{patch}$), so $\text{latent\_h} = \text{height} / 32$ and $\text{latent\_w} = \text{width} / 32$.
     - Video tokens: $\text{video\_tokens} = \text{latent\_t} \times \text{latent\_h} \times \text{latent\_w}$.
     - Audio tokens: $\text{audio\_tokens} = \lceil \frac{\text{num\_frames}}{\text{fps}} \times 40.0 \rceil$ (40 Hz audio latents).
     - Verifies the 32x spatial downsampling: 5s 512x512 produces 7,680 video tokens and 15s 512x512 produces 23,040 video tokens. 768x480 5s produces 10,800 video tokens + 200 audio tokens = 11,000 stream tokens.

3. **Multi-Request Phase Cohort Batching with Non-Disruptive Cancellation (`tests/support/`):**
   - `InitializeRequestLatents`: deterministic pseudo-random Gaussian latent generator using SplitMix64 with Box-Muller transform. Per-request random sequences depend strictly on `seed` and `count`, completely isolated from cohort batch size or peer ordering.
   - `DiffusionPhaseCohort`:
     - `GroupCompatiblePhaseRequests`: groups active, non-cancelled requests that share `(model_id, width, height, steps, guidance_scale, is_edit)`.
     - `CancelRequest(request_id)`: retires the specified request and clears its latent memory without modifying or cancelling peer requests.
     - `StepEuler`: executes flow-matching Euler steps for compatible cohorts. When request $A$ is cancelled mid-denoise, peer request $B$ completes all steps producing bit-for-bit identical final latents to an isolated solo run of $B$.

## Verification & Test Results

1. **Unit & Checkpoint Tests (`tests/unit/video_pipeline_test.cc`):**
   - Verified inspection of real archived checkpoints on `/mnt/llm`:
     - `/mnt/llm/checkpoints/hf/inclusionAI/Ming-Image-0.1-Design@208087ada1486931692c1896f38d4cd16ff3df82`: verified all 5 components, 3-axis RoPE (32/48/48, theta=256), selected MLLM layers [5, 12, 20], connector (28 layers, 1536 hidden), VAE (input_channels=4, z_dim=16, scaling_factor=8.0064), and scheduler shift 6.0.
     - `/mnt/llm/checkpoints/hf/MiniMaxAI/MiniMax-H3@42ed227ee7df40d41602854ae760620d6eb651fe`: verified 50 layers, 2 refiner layers, 56 heads, 128 head_dim, 24-channel video latents, 32-channel audio latents, patch size [1, 2, 2], 32 kHz audio sample rate, and 24/32-channel mean/std vectors.
   - Verified `ComputeMingFlowMatchSchedule` 12-step monotonic progression with terminal 0.0.
   - Verified `ComputeMiniMaxH3LatentGrid` arithmetic across 5s (7,680 tokens) and 15s (23,040 tokens) 512x512 grids, 768x480 grids, and validation rules.
   - Verified SplitMix64 / Box-Muller latent determinism and Gaussian distribution statistics.
   - Verified multi-request cohort grouping and mid-flight cancellation: request $A$ cancelled at step 4 leaves peer request $B$ producing bit-identical final latents compared to a solo run of $B$.

2. **Test Runs:**
   - `video_pipeline_test`: 9 / 9 passed.
   - `speech_pipeline_test`: 15 / 15 passed.
   - `audio_pipeline_test`: 9 / 9 passed.
   - `clef_pipeline_test`: 7 / 7 passed.
   - `image_pipeline_test`: 25 / 25 passed.
   - `clang-format`: formatted cleanly.
   - `tools/llmp_headers.py`: passed (0 issues).
   - `tools/llmp_boundaries.py`: 790 files, 0 problems.
   - `git diff --check`: clean (0 whitespace/formatting errors).
