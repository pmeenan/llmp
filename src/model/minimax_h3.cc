// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/minimax_h3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <vector>

namespace llmp::model {
namespace {

constexpr double kRopeFrameRescale = 5.0 / 3.0;
constexpr std::array<int, 5> kRopeFramesPerLatent{1, 4, 4, 4, 4};
constexpr double kRopeSpatialScale = 32.0;
constexpr std::array<float, 3> kImagenetMean{0.485f, 0.456f, 0.406f};
constexpr std::array<float, 3> kImagenetStd{0.229f, 0.224f, 0.225f};

std::vector<double> SpatialPositionGrid(std::uint32_t dim, std::uint32_t patch, double sqrt_area) {
  const double ratio = static_cast<double>(dim) / sqrt_area;
  const double left = (1.0 - ratio) / 2.0;
  const std::uint32_t count = dim / patch;
  std::vector<double> grid(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    grid[i] =
        (left + (static_cast<double>(i) * ratio / static_cast<double>(count))) * kRopeSpatialScale;
  }
  return grid;
}

std::vector<double> TemporalPositionGrid(std::uint32_t num_latent_frames, double origin) {
  std::vector<double> grid(num_latent_frames, origin);
  double acc = 0.0;
  for (std::uint32_t i = 1; i < num_latent_frames; ++i) {
    const double span = kRopeFrameRescale * kRopeFramesPerLatent[(i - 1) % 5];
    acc += span;
    grid[i] = origin + acc;
  }
  return grid;
}

}  // namespace

std::uint32_t MiniMaxH3AlignNumFrames(std::uint32_t num_frames, std::uint32_t clip_length,
                                      std::uint32_t tokens_chunk_size) {
  if (num_frames == 0) num_frames = 1;
  while (num_frames % clip_length != tokens_chunk_size) {
    ++num_frames;
  }
  return num_frames;
}

std::uint32_t MiniMaxH3VideoLatentFrames(std::uint32_t aligned_num_frames,
                                         std::uint32_t clip_length,
                                         std::uint32_t tokens_chunk_size) {
  return (((aligned_num_frames - tokens_chunk_size) / clip_length) * tokens_chunk_size) + 2;
}

std::uint32_t MiniMaxH3AudioLatentFrames(std::uint32_t num_frames, std::uint32_t fps,
                                         std::uint32_t latents_per_second) {
  return static_cast<std::uint32_t>(
      std::llround(static_cast<double>(num_frames) / static_cast<double>(fps) *
                   static_cast<double>(latents_per_second)));
}

MiniMaxH3Schedule BuildMiniMaxH3Schedule(std::uint32_t num_inference_steps, float shift) {
  MiniMaxH3Schedule out;
  if (num_inference_steps < 2) return out;
  std::vector<float> sigmas;
  sigmas.reserve(num_inference_steps);
  for (std::uint32_t i = 0; i < num_inference_steps; ++i) {
    const float base = 1.0f - (static_cast<float>(i) / static_cast<float>(num_inference_steps - 1));
    const float shifted = (shift * base) / (1.0f + ((shift - 1.0f) * base));
    if (sigmas.empty() || sigmas.back() != shifted) {
      sigmas.push_back(shifted);
    }
  }
  out.sigmas = std::move(sigmas);
  out.timesteps.reserve(!out.sigmas.empty() ? out.sigmas.size() - 1 : 0);
  for (std::size_t i = 0; i + 1 < out.sigmas.size(); ++i) {
    out.timesteps.push_back(1.0f - out.sigmas[i]);
  }
  return out;
}

void MiniMaxH3EulerStep(std::span<float> sample, std::span<const float> velocity, float timestep,
                        float sigma, float sigma_next) {
  const float sigma_from_t = 1.0f - timestep;
  const float ratio = sigma_next / sigma;
  const float one_minus_ratio = 1.0f - ratio;
  for (std::size_t i = 0; i < sample.size(); ++i) {
    const float denoised = sample[i] + (sigma_from_t * velocity[i]);
    sample[i] = (ratio * sample[i]) + (one_minus_ratio * denoised);
  }
}

std::vector<float> MiniMaxH3ScaleNoise(std::span<const float> clean, std::span<const float> noise,
                                       float timestep) {
  const std::size_t n = std::min(clean.size(), noise.size());
  const float one_minus_t = 1.0f - timestep;
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = (timestep * clean[i]) + (one_minus_t * noise[i]);
  }
  return out;
}

std::vector<float> MiniMaxH3TimestepSinusoid(std::span<const float> timesteps,
                                             std::uint32_t freq_dim) {
  const std::size_t n_t = timesteps.size();
  const std::uint32_t half = freq_dim / 2;
  std::vector<float> out(n_t * freq_dim, 0.0f);
  const double log_max = std::log(10000.0);
  for (std::uint32_t k = 0; k < half; ++k) {
    const auto freq =
        static_cast<float>(std::exp(-log_max * static_cast<double>(k) / static_cast<double>(half)));
    for (std::size_t i = 0; i < n_t; ++i) {
      const float arg = timesteps[i] * freq;
      // flip_sin_to_cos = true: cos in [0..half), sin in [half..freq_dim)
      out[i + (n_t * k)] = std::cos(arg);
      out[i + (n_t * (half + k))] = std::sin(arg);
    }
  }
  return out;
}

std::vector<float> MiniMaxH3DitRopeCosSin(
    std::uint32_t num_text, std::uint32_t num_latent_frames, std::uint32_t latent_h,
    std::uint32_t latent_w, std::uint32_t num_audio_latents, std::uint32_t audio_channels,
    std::uint32_t patch_h, std::uint32_t patch_w, std::uint32_t rope_freq_dim, float rope_theta,
    std::span<const MiniMaxH3KeyframeAnchor> keyframe_anchors) {
  const std::uint32_t grid_h = latent_h / patch_h;
  const std::uint32_t grid_w = latent_w / patch_w;
  const std::uint32_t rows_per_frame = grid_h * grid_w;
  const std::uint32_t num_audio_rows = num_audio_latents * audio_channels;
  const auto num_cond_rows = static_cast<std::uint32_t>(keyframe_anchors.size()) * rows_per_frame;
  const std::uint32_t num_video_rows = num_latent_frames * rows_per_frame;
  const std::uint32_t seq_len = num_text + num_audio_rows + num_cond_rows + num_video_rows;

  // Build float64 (t, h, w) position_ids in stored-spec order:
  // [text | audio | cond_keyframes | target_video].
  std::vector<std::array<double, 3>> pos(seq_len, {0.0, 0.0, 0.0});
  for (std::uint32_t i = 0; i < num_text; ++i) {
    pos[i][0] = static_cast<double>(i);
  }
  const double sqrt_area = std::sqrt(static_cast<double>(latent_h) * static_cast<double>(latent_w));
  const auto h_grid = SpatialPositionGrid(latent_h, patch_h, sqrt_area);
  const auto w_grid = SpatialPositionGrid(latent_w, patch_w, sqrt_area);

  const std::uint32_t audio_start = num_text;
  const std::uint32_t cond_start = audio_start + num_audio_rows;
  const std::uint32_t video_start = cond_start + num_cond_rows;
  for (std::uint32_t ch = 0; ch < audio_channels; ++ch) {
    const double w_val = ch == 0 ? w_grid.front() : w_grid.back();
    for (std::uint32_t a = 0; a < num_audio_latents; ++a) {
      const std::uint32_t r = audio_start + (ch * num_audio_latents) + a;
      pos[r][0] = static_cast<double>(num_text) + static_cast<double>(a);
      pos[r][1] = 0.0;
      pos[r][2] = w_val;
    }
  }
  double last_anchor_time = static_cast<double>(num_text);
  if (!keyframe_anchors.empty()) {
    double spans_sum = 0.0;
    for (std::uint32_t f = 0; f < num_latent_frames; ++f) {
      spans_sum += kRopeFrameRescale * static_cast<double>(kRopeFramesPerLatent[f % 5]);
    }
    last_anchor_time = static_cast<double>(num_text) + spans_sum - kRopeFrameRescale;
  }
  for (std::size_t idx = 0; idx < keyframe_anchors.size(); ++idx) {
    const double anchor_time = keyframe_anchors[idx] == MiniMaxH3KeyframeAnchor::kFirst
                                   ? static_cast<double>(num_text)
                                   : last_anchor_time;
    const std::uint32_t base = cond_start + (static_cast<std::uint32_t>(idx) * rows_per_frame);
    for (std::uint32_t y = 0; y < grid_h; ++y) {
      for (std::uint32_t x = 0; x < grid_w; ++x) {
        const std::uint32_t r = base + (y * grid_w) + x;
        pos[r][0] = anchor_time;
        pos[r][1] = h_grid[y];
        pos[r][2] = w_grid[x];
      }
    }
  }
  const auto t_grid = TemporalPositionGrid(num_latent_frames, static_cast<double>(num_text));
  for (std::uint32_t f = 0; f < num_latent_frames; ++f) {
    for (std::uint32_t y = 0; y < grid_h; ++y) {
      for (std::uint32_t x = 0; x < grid_w; ++x) {
        const std::uint32_t r = video_start + (f * rows_per_frame) + (y * grid_w) + x;
        pos[r][0] = t_grid[f];
        pos[r][1] = h_grid[y];
        pos[r][2] = w_grid[x];
      }
    }
  }

  // Compute inv_freq in float32, matching MiniMaxH3RotaryPosEmbed
  std::vector<float> inv_freq(rope_freq_dim);
  for (std::uint32_t k = 0; k < rope_freq_dim; ++k) {
    const float exp_arg = static_cast<float>(2 * k) / static_cast<float>(2 * rope_freq_dim);
    inv_freq[k] = 1.0f / std::pow(rope_theta, exp_arg);
  }

  // rotary_dim = 2 * 3 * rope_freq_dim (= 96); table has 2 * rotary_dim channels (= 192)
  // Channel-planar [1, seq_len, 2 * rotary_dim, 1]: index = row + seq_len * ch
  const std::uint32_t half = 3 * rope_freq_dim;
  const std::uint32_t rotary_dim = 2 * half;
  std::vector<float> table(static_cast<std::size_t>(seq_len) * 2 * rotary_dim, 0.0f);
  for (std::uint32_t r = 0; r < seq_len; ++r) {
    for (std::uint32_t axis = 0; axis < 3; ++axis) {
      const auto p = static_cast<float>(pos[r][axis]);
      for (std::uint32_t k = 0; k < rope_freq_dim; ++k) {
        const float angle = p * inv_freq[k];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const std::uint32_t d0 = (axis * rope_freq_dim) + k;
        const std::uint32_t d1 = half + d0;
        table[r + (static_cast<std::size_t>(seq_len) * d0)] = c;
        table[r + (static_cast<std::size_t>(seq_len) * d1)] = c;
        table[r + (static_cast<std::size_t>(seq_len) * (rotary_dim + d0))] = s;
        table[r + (static_cast<std::size_t>(seq_len) * (rotary_dim + d1))] = s;
      }
    }
  }
  return table;
}

std::vector<float> MiniMaxH3VaeRopeCosSin(std::uint32_t num_frames, std::uint32_t height,
                                          std::uint32_t width, std::uint32_t num_suffix,
                                          std::uint32_t rotary_dim, float rope_theta) {
  const std::uint32_t num_patches = num_frames * height * width;
  const std::uint32_t seq_len = num_patches + num_suffix;
  const std::uint32_t half = rotary_dim / 2;
  const std::uint32_t per_axis = half / 3;

  // inv_freq = 1 / theta ** arange(0, 1, 6 / rotary_dim)
  std::vector<float> inv_freq(per_axis);
  const float step = 6.0f / static_cast<float>(rotary_dim);
  for (std::uint32_t k = 0; k < per_axis; ++k) {
    inv_freq[k] = 1.0f / std::pow(rope_theta, static_cast<float>(k) * step);
  }

  std::vector<float> table(static_cast<std::size_t>(seq_len) * 2 * rotary_dim, 0.0f);
  const auto two_pi = static_cast<float>(2.0 * std::numbers::pi);

  const auto write_row = [&](std::uint32_t r, float pt, float ph, float pw) {
    const std::array<float, 3> coords{pt, ph, pw};
    for (std::uint32_t axis = 0; axis < 3; ++axis) {
      for (std::uint32_t k = 0; k < per_axis; ++k) {
        const float angle = two_pi * coords[axis] * inv_freq[k];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const std::uint32_t d0 = (axis * per_axis) + k;
        const std::uint32_t d1 = half + d0;
        table[r + (static_cast<std::size_t>(seq_len) * d0)] = c;
        table[r + (static_cast<std::size_t>(seq_len) * d1)] = c;
        table[r + (static_cast<std::size_t>(seq_len) * (rotary_dim + d0))] = s;
        table[r + (static_cast<std::size_t>(seq_len) * (rotary_dim + d1))] = s;
      }
    }
  };

  std::uint32_t row = 0;
  for (std::uint32_t t = 0; t < num_frames; ++t) {
    const float pt =
        (2.0f * (static_cast<float>(t) + 0.5f) / static_cast<float>(num_frames)) - 1.0f;
    for (std::uint32_t y = 0; y < height; ++y) {
      const float ph = (2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(height)) - 1.0f;
      for (std::uint32_t x = 0; x < width; ++x) {
        const float pw = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(width)) - 1.0f;
        write_row(row++, pt, ph, pw);
      }
    }
  }
  for (std::uint32_t s = 0; s < num_suffix; ++s) {
    write_row(row++, 0.0f, 0.0f, 0.0f);
  }
  return table;
}

std::vector<float> MiniMaxH3PatchifyVideoLatents(std::span<const float> latents_cthw,
                                                 std::uint32_t channels, std::uint32_t num_frames,
                                                 std::uint32_t height, std::uint32_t width,
                                                 std::uint32_t patch_h, std::uint32_t patch_w) {
  const std::uint32_t gh = height / patch_h;
  const std::uint32_t gw = width / patch_w;
  const std::uint32_t num_rows = num_frames * gh * gw;
  const std::uint32_t patch_dim = channels * patch_h * patch_w;
  std::vector<float> out(static_cast<std::size_t>(num_rows) * patch_dim, 0.0f);
  for (std::uint32_t t = 0; t < num_frames; ++t) {
    for (std::uint32_t gy = 0; gy < gh; ++gy) {
      for (std::uint32_t gx = 0; gx < gw; ++gx) {
        const std::uint32_t row = (t * gh * gw) + (gy * gw) + gx;
        for (std::uint32_t c = 0; c < channels; ++c) {
          for (std::uint32_t py = 0; py < patch_h; ++py) {
            for (std::uint32_t px = 0; px < patch_w; ++px) {
              const std::uint32_t ch_out = (c * patch_h * patch_w) + (py * patch_w) + px;
              const std::size_t src_idx =
                  ((((((static_cast<std::size_t>(c) * num_frames) + t) * height) +
                     ((gy * patch_h) + py)) *
                    width) +
                   ((gx * patch_w) + px));
              out[row + (static_cast<std::size_t>(num_rows) * ch_out)] = latents_cthw[src_idx];
            }
          }
        }
      }
    }
  }
  return out;
}

std::vector<float> MiniMaxH3UnpatchifyVideoLatents(std::span<const float> rows_planar,
                                                   std::uint32_t channels, std::uint32_t num_frames,
                                                   std::uint32_t height, std::uint32_t width,
                                                   std::uint32_t patch_h, std::uint32_t patch_w) {
  const std::uint32_t gh = height / patch_h;
  const std::uint32_t gw = width / patch_w;
  const std::uint32_t num_rows = num_frames * gh * gw;
  std::vector<float> out(static_cast<std::size_t>(channels) * num_frames * height * width, 0.0f);
  for (std::uint32_t t = 0; t < num_frames; ++t) {
    for (std::uint32_t gy = 0; gy < gh; ++gy) {
      for (std::uint32_t gx = 0; gx < gw; ++gx) {
        const std::uint32_t row = (t * gh * gw) + (gy * gw) + gx;
        for (std::uint32_t c = 0; c < channels; ++c) {
          for (std::uint32_t py = 0; py < patch_h; ++py) {
            for (std::uint32_t px = 0; px < patch_w; ++px) {
              const std::uint32_t ch_in = (c * patch_h * patch_w) + (py * patch_w) + px;
              const std::size_t dst_idx =
                  ((((((static_cast<std::size_t>(c) * num_frames) + t) * height) +
                     ((gy * patch_h) + py)) *
                    width) +
                   ((gx * patch_w) + px));
              out[dst_idx] = rows_planar[row + (static_cast<std::size_t>(num_rows) * ch_in)];
            }
          }
        }
      }
    }
  }
  return out;
}

std::vector<float> MiniMaxH3UnpackVaeClip(std::span<const float> proj_out_planar,
                                          std::uint32_t total_rows, std::uint32_t latent_t,
                                          std::uint32_t latent_h, std::uint32_t latent_w,
                                          std::uint32_t out_channels, std::uint32_t patch_t,
                                          std::uint32_t patch_s) {
  const std::uint32_t out_t = latent_t * patch_t;
  const std::uint32_t out_h = latent_h * patch_s;
  const std::uint32_t out_w = latent_w * patch_s;
  std::vector<float> out(static_cast<std::size_t>(out_channels) * out_t * out_h * out_w, 0.0f);
  for (std::uint32_t lt = 0; lt < latent_t; ++lt) {
    for (std::uint32_t lh = 0; lh < latent_h; ++lh) {
      for (std::uint32_t lw = 0; lw < latent_w; ++lw) {
        const std::uint32_t row = (lt * latent_h * latent_w) + (lh * latent_w) + lw;
        for (std::uint32_t c = 0; c < out_channels; ++c) {
          for (std::uint32_t pt = 0; pt < patch_t; ++pt) {
            for (std::uint32_t py = 0; py < patch_s; ++py) {
              for (std::uint32_t px = 0; px < patch_s; ++px) {
                const std::uint32_t ch = (((((c * patch_t) + pt) * patch_s) + py) * patch_s) + px;
                const std::size_t dst =
                    ((((((static_cast<std::size_t>(c) * out_t) + ((lt * patch_t) + pt)) * out_h) +
                       ((lh * patch_s) + py)) *
                      out_w) +
                     ((lw * patch_s) + px));
                out[dst] = proj_out_planar[row + (static_cast<std::size_t>(total_rows) * ch)];
              }
            }
          }
        }
      }
    }
  }
  return out;
}

MiniMaxH3TilePlan MiniMaxH3SplitTiles(std::uint32_t length, std::uint32_t tile_size,
                                      std::uint32_t min_overlap, std::uint32_t spatial_ratio) {
  MiniMaxH3TilePlan plan;
  if (tile_size == 0 || tile_size >= length || tile_size <= min_overlap) {
    plan.starts = {0};
    plan.lengths = {length};
    return plan;
  }
  std::uint32_t num_tiles = (length + tile_size - 1) / tile_size;
  while ((static_cast<std::int64_t>(tile_size) * num_tiles) -
             (static_cast<std::int64_t>(min_overlap) * (num_tiles - 1)) -
             static_cast<std::int64_t>(length) <
         0) {
    ++num_tiles;
  }
  plan.overlaps.assign(num_tiles - 1, min_overlap);
  const std::uint32_t remaining =
      (tile_size * num_tiles) - (min_overlap * (num_tiles - 1)) - length;
  for (std::uint32_t i = 0; i < remaining / spatial_ratio; ++i) {
    plan.overlaps[i % (num_tiles - 1)] += spatial_ratio;
  }
  plan.starts.push_back(0);
  for (std::uint32_t i = 0; i + 1 < num_tiles; ++i) {
    plan.starts.push_back(plan.starts.back() + tile_size - plan.overlaps[i]);
  }
  plan.lengths.assign(num_tiles, tile_size);
  return plan;
}

std::vector<float> MiniMaxH3BlendCTHW(std::span<const float> a, std::uint32_t c, std::uint32_t ta,
                                      std::uint32_t ha, std::uint32_t wa, std::span<const float> b,
                                      std::uint32_t tb, std::uint32_t hb, std::uint32_t wb,
                                      std::uint32_t blend_extent, int dim) {
  // Returns b with its leading `blend_extent` along `dim` linearly blended with
  // a's trailing `blend_extent` (exact match to AutoencoderKLMiniMaxH3._blend).
  std::vector<float> out(b.begin(), b.end());
  if (dim < 1 || dim > 3) return out;
  const std::size_t need_a = static_cast<std::size_t>(c) * ta * ha * wa;
  const std::size_t need_b = static_cast<std::size_t>(c) * tb * hb * wb;
  if (a.size() < need_a || b.size() < need_b) return out;
  const auto pick_dim = [dim](std::uint32_t t, std::uint32_t h, std::uint32_t w) {
    if (dim == 1) return t;
    return dim == 2 ? h : w;
  };
  const std::uint32_t dim_a = pick_dim(ta, ha, wa);
  const std::uint32_t dim_b = pick_dim(tb, hb, wb);
  const std::uint32_t ext = std::min({dim_a, dim_b, blend_extent});
  if (ext == 0) return out;
  for (std::uint32_t ci = 0; ci < c; ++ci) {
    for (std::uint32_t ti = 0; ti < (dim == 1 ? ext : tb); ++ti) {
      for (std::uint32_t hi = 0; hi < (dim == 2 ? ext : hb); ++hi) {
        for (std::uint32_t wi = 0; wi < (dim == 3 ? ext : wb); ++wi) {
          const std::uint32_t pos = pick_dim(ti, hi, wi);
          const float wb_val = static_cast<float>(pos) / static_cast<float>(ext);
          const float wa_val = 1.0f - wb_val;
          const std::uint32_t ta_i = dim == 1 ? (ta - ext + pos) : ti;
          const std::uint32_t ha_i = dim == 2 ? (ha - ext + pos) : hi;
          const std::uint32_t wa_i = dim == 3 ? (wa - ext + pos) : wi;
          const std::size_t idx_a =
              ((((((static_cast<std::size_t>(ci) * ta) + ta_i) * ha) + ha_i) * wa) + wa_i);
          const std::size_t idx_b =
              ((((((static_cast<std::size_t>(ci) * tb) + ti) * hb) + hi) * wb) + wi);
          out[idx_b] = (a[idx_a] * wa_val) + (b[idx_b] * wb_val);
        }
      }
    }
  }
  return out;
}

std::vector<std::uint8_t> MiniMaxH3PostprocessRgb24(std::span<const float> video_cthw,
                                                    std::uint32_t num_frames, std::uint32_t height,
                                                    std::uint32_t width) {
  const std::size_t plane = static_cast<std::size_t>(num_frames) * height * width;
  std::vector<std::uint8_t> rgb(plane * 3, 0);
  for (std::uint32_t t = 0; t < num_frames; ++t) {
    for (std::uint32_t y = 0; y < height; ++y) {
      for (std::uint32_t x = 0; x < width; ++x) {
        const std::size_t pix = (((static_cast<std::size_t>(t) * height) + y) * width) + x;
        for (std::uint32_t ch = 0; ch < 3; ++ch) {
          const float v = (video_cthw[(ch * plane) + pix] * kImagenetStd[ch]) + kImagenetMean[ch];
          const float clamped = std::clamp(v, 0.0f, 1.0f);
          rgb[(pix * 3) + ch] = static_cast<std::uint8_t>(std::lround(clamped * 255.0f));
        }
      }
    }
  }
  return rgb;
}

std::vector<float> MiniMaxH3PreprocessRgb24(std::span<const std::uint8_t> rgb24,
                                            std::uint32_t height, std::uint32_t width) {
  const std::size_t plane = static_cast<std::size_t>(height) * width;
  std::vector<float> chw(plane * 3, 0.0f);
  if (rgb24.size() < plane * 3) return chw;
  for (std::size_t pix = 0; pix < plane; ++pix) {
    for (std::uint32_t ch = 0; ch < 3; ++ch) {
      const float v = static_cast<float>(rgb24[(pix * 3) + ch]) / 255.0f;
      chw[(ch * plane) + pix] = (v - kImagenetMean[ch]) / kImagenetStd[ch];
    }
  }
  return chw;
}

std::vector<float> MiniMaxH3SamplePosterior(std::span<const float> moments_chw, std::uint32_t z_dim,
                                            std::uint32_t height, std::uint32_t width,
                                            std::span<const float> latents_mean,
                                            std::span<const float> latents_std,
                                            std::span<const float> noise, bool round_fp16) {
  const std::size_t plane = static_cast<std::size_t>(height) * width;
  const std::size_t out_count = static_cast<std::size_t>(z_dim) * plane;
  std::vector<float> out(out_count, 0.0f);
  if (moments_chw.size() < out_count * 2) return out;
  const bool sample = noise.size() == out_count;
  for (std::uint32_t c = 0; c < z_dim; ++c) {
    const float l_mean = c < latents_mean.size() ? latents_mean[c] : 0.0f;
    const float l_std = c < latents_std.size() ? latents_std[c] : 1.0f;
    for (std::size_t pix = 0; pix < plane; ++pix) {
      const std::size_t idx = (static_cast<std::size_t>(c) * plane) + pix;
      const float mean = moments_chw[idx];
      float z = mean;
      if (sample) {
        const float logvar = std::clamp(moments_chw[out_count + idx], -30.0f, 20.0f);
        const float stdv = std::exp(0.5f * logvar);
        z = mean + (stdv * noise[idx]);
      }
      if (round_fp16) {
        z = static_cast<float>(static_cast<_Float16>(z));
      }
      out[idx] = (z - l_mean) / l_std;
    }
  }
  return out;
}

}  // namespace llmp::model
