// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Host-side math helpers for MiniMax-H3 text/image-to-video (M3.5 slice P8).
// Reproduces diffusers 0.42.1's MiniMaxH3Scheduler, 3-axis MM-RoPE tables for
// both MiniMaxH3Transformer3DModel and AutoencoderKLMiniMaxH3 ViT3D decoder,
// video patchify/unpatchify, spatial tiling & temporal chunking with linear
// overlap blending, and ImageNet RGB postprocessing.

#ifndef LLMP_MODEL_MINIMAX_H3_H_
#define LLMP_MODEL_MINIMAX_H3_H_

#include <cstdint>
#include <span>
#include <vector>

namespace llmp::model {

struct MiniMaxH3Schedule {
  std::vector<float> sigmas;     // length N+1, ending at 0.0
  std::vector<float> timesteps;  // length N, t = 1 - sigmas[:-1]
};

struct MiniMaxH3TilePlan {
  std::vector<std::uint32_t> starts;
  std::vector<std::uint32_t> lengths;
  std::vector<std::uint32_t> overlaps;
};

// Snaps `num_frames` up to the next `clip_length * n + tokens_chunk_size`
// (default 17 * n + 5).
std::uint32_t MiniMaxH3AlignNumFrames(std::uint32_t num_frames, std::uint32_t clip_length = 17,
                                      std::uint32_t tokens_chunk_size = 5);

// Number of video latent frames (`5 * n + 2`) for an aligned frame count.
std::uint32_t MiniMaxH3VideoLatentFrames(std::uint32_t aligned_num_frames,
                                         std::uint32_t clip_length = 17,
                                         std::uint32_t tokens_chunk_size = 5);

// Number of audio latents per channel covering `num_frames` at `fps` (40 Hz).
std::uint32_t MiniMaxH3AudioLatentFrames(std::uint32_t num_frames, std::uint32_t fps = 24,
                                         std::uint32_t latents_per_second = 40);

// Rectified-flow exponential-shift schedule (`linspace(1, 0, steps)` -> shift
// -> unique_consecutive).
MiniMaxH3Schedule BuildMiniMaxH3Schedule(std::uint32_t num_inference_steps, float shift);

// One MiniMax-H3 Euler step (`x0 = x_t + (1 - t) * v`, `x_next = r * x_t + (1 - r) * x0`).
void MiniMaxH3EulerStep(std::span<float> sample, std::span<const float> velocity, float timestep,
                        float sigma, float sigma_next);

// Rectified-flow forward noising (`x_t = t * clean + (1 - t) * noise`), matching
// diffusers 0.42.1 MiniMaxH3Scheduler.scale_noise for FL2VA keyframe conditioning.
std::vector<float> MiniMaxH3ScaleNoise(std::span<const float> clean, std::span<const float> noise,
                                       float timestep);

enum class MiniMaxH3KeyframeAnchor : std::uint8_t {
  kFirst,
  kLast,
};

// Sinusoidal timestep embedding (`flip_sin_to_cos=true`, `downscale_freq_shift=0`)
// in channel-planar layout [1, N_t, freq_dim, 1].
std::vector<float> MiniMaxH3TimestepSinusoid(std::span<const float> timesteps,
                                             std::uint32_t freq_dim = 256);

// 3-axis MM-RoPE cos/sin table for MiniMaxH3Transformer3DModel in channel-planar
// layout [1, seq_len, 2 * rotary_dim, 1] (first rotary_dim = cos, second = sin),
// where seq_len = num_text + num_audio_rows + num_cond_rows + num_video_rows
// in our stored-spec order `[text | audio | cond_keyframes | target_video]`.
std::vector<float> MiniMaxH3DitRopeCosSin(
    std::uint32_t num_text, std::uint32_t num_latent_frames, std::uint32_t latent_h,
    std::uint32_t latent_w, std::uint32_t num_audio_latents, std::uint32_t audio_channels = 2,
    std::uint32_t patch_h = 2, std::uint32_t patch_w = 2, std::uint32_t rope_freq_dim = 16,
    float rope_theta = 10000.0f, std::span<const MiniMaxH3KeyframeAnchor> keyframe_anchors = {});

// 3-axis RoPE cos/sin table for AutoencoderKLMiniMaxH3 ViT3D decoder in
// channel-planar layout [1, T*H*W + num_suffix, 2 * rotary_dim, 1].
std::vector<float> MiniMaxH3VaeRopeCosSin(std::uint32_t num_frames, std::uint32_t height,
                                          std::uint32_t width, std::uint32_t num_suffix = 5,
                                          std::uint32_t rotary_dim = 48, float rope_theta = 100.0f);

// Packs [C, T, H, W] video latents into channel-planar [1, N_video, C*p_h*p_w, 1].
std::vector<float> MiniMaxH3PatchifyVideoLatents(std::span<const float> latents_cthw,
                                                 std::uint32_t channels, std::uint32_t num_frames,
                                                 std::uint32_t height, std::uint32_t width,
                                                 std::uint32_t patch_h = 2,
                                                 std::uint32_t patch_w = 2);

// Unpacks channel-planar [1, N_video, C*p_h*p_w, 1] back to [C, T, H, W].
std::vector<float> MiniMaxH3UnpatchifyVideoLatents(std::span<const float> rows_planar,
                                                   std::uint32_t channels, std::uint32_t num_frames,
                                                   std::uint32_t height, std::uint32_t width,
                                                   std::uint32_t patch_h = 2,
                                                   std::uint32_t patch_w = 2);

// Unpacks ViT3D decoder output [1, N_patches + suffix, 3 * pt * ps * ps, 1]
// (channel-planar) into [3, T * pt, H * ps, W * ps] float32.
std::vector<float> MiniMaxH3UnpackVaeClip(std::span<const float> proj_out_planar,
                                          std::uint32_t total_rows, std::uint32_t latent_t,
                                          std::uint32_t latent_h, std::uint32_t latent_w,
                                          std::uint32_t out_channels = 3, std::uint32_t patch_t = 4,
                                          std::uint32_t patch_s = 16);

// Tile layout matching AutoencoderKLMiniMaxH3._split_tiles.
MiniMaxH3TilePlan MiniMaxH3SplitTiles(std::uint32_t length, std::uint32_t tile_size = 256,
                                      std::uint32_t min_overlap = 64,
                                      std::uint32_t spatial_ratio = 16);

// Linearly blends two [C, T, H, W] tensors along spatial H (dim=2), W (dim=3),
// or temporal T (dim=1), matching AutoencoderKLMiniMaxH3._blend.
std::vector<float> MiniMaxH3BlendCTHW(std::span<const float> a, std::uint32_t c, std::uint32_t ta,
                                      std::uint32_t ha, std::uint32_t wa, std::span<const float> b,
                                      std::uint32_t tb, std::uint32_t hb, std::uint32_t wb,
                                      std::uint32_t blend_extent, int dim);

// Converts ImageNet-normalized [3, T, H, W] float32 video to packed RGB24
// [T, H, W, 3] uint8 (`clamp(x * imagenet_std + imagenet_mean, 0, 1) * 255`).
std::vector<std::uint8_t> MiniMaxH3PostprocessRgb24(std::span<const float> video_cthw,
                                                    std::uint32_t num_frames, std::uint32_t height,
                                                    std::uint32_t width);

// Converts packed RGB24 [H, W, 3] uint8 to ImageNet-normalized [3, H, W] F32
// (`(x / 255.0 - imagenet_mean) / imagenet_std`), matching diffusers
// encode_vae_condition's input convention for AutoencoderKLMiniMaxH3.encode.
std::vector<float> MiniMaxH3PreprocessRgb24(std::span<const std::uint8_t> rgb24,
                                            std::uint32_t height, std::uint32_t width);

// Samples (or takes mode when `noise` is empty) from DiagonalGaussian moments
// [2 * z_dim, H_lat, W_lat] F32, optionally rounds to FP16 matching diffusers
// encode_vae_condition, and normalizes `(z - latents_mean) / latents_std` into
// [z_dim, H_lat, W_lat] F32.
std::vector<float> MiniMaxH3SamplePosterior(std::span<const float> moments_chw, std::uint32_t z_dim,
                                            std::uint32_t height, std::uint32_t width,
                                            std::span<const float> latents_mean,
                                            std::span<const float> latents_std,
                                            std::span<const float> noise = {},
                                            bool round_fp16 = true);

}  // namespace llmp::model

#endif  // LLMP_MODEL_MINIMAX_H3_H_
