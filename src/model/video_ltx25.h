// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Host-side mathematical helpers for LTX-2.5 video generation (D-107, D-128):
// distilled 8-step sigma schedule, PixArt-Alpha sinusoidal timestep embedding,
// 1D connector & 3D spatiotemporal split-half RoPE tables, and WHCN-to-RGB8
// frame postprocessing.

#ifndef LLMP_MODEL_VIDEO_LTX25_H_
#define LLMP_MODEL_VIDEO_LTX25_H_

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace llmp::model {

inline constexpr std::array<float, 8> kLtx25DistilledSigmas{1.0f,   0.99375f,  0.9875f, 0.98125f,
                                                            0.975f, 0.909375f, 0.725f,  0.421875f};

// PixArt-Alpha sinusoidal timestep embedding (flip_sin_to_cos=true,
// downscale_freq_shift=0, max_period=10000). Returns [dim] F32.
std::vector<float> Ltx25TimestepSinusoid(std::uint32_t dim, float timestep);

// 1D split-half RoPE table for Gemma 4 text encoder (full or proportional).
// Output layout: WHCN [1, seq_len, heads * head_dim, 1] F32 where each head's
// head_dim channels hold [cos_0..cos_{r-1}, sin_0..sin_{r-1}] (r = head_dim/2).
std::vector<float> Ltx25Gemma4RopeTable(std::uint32_t seq_len, std::uint32_t heads,
                                        std::uint32_t head_dim, double theta,
                                        double partial_rotary_factor = 1.0);

// 1D split-half RoPE table for LTX2ConnectorTransformer1d.
// Output layout: WHCN [1, seq_len, heads * head_dim, 1] F32 where each head's
// head_dim channels hold [cos_0..cos_{r-1}, sin_0..sin_{r-1}] (r = head_dim/2).
std::vector<float> Ltx25ConnectorSplitRope(std::uint32_t seq_len, std::uint32_t heads = 32,
                                           std::uint32_t head_dim = 128,
                                           std::uint32_t base_seq_len = 4096,
                                           double theta = 10000.0);

// 3D spatiotemporal split-half RoPE table for LTX2VideoTransformer3DModel.
// Output layout: WHCN [1, lat_t * lat_h * lat_w, heads * head_dim, 1] F32.
std::vector<float> Ltx25VideoSplitRope(std::uint32_t lat_t, std::uint32_t lat_h,
                                       std::uint32_t lat_w, float fps = 24.0f,
                                       std::uint32_t heads = 32, std::uint32_t head_dim = 128,
                                       double theta = 10000.0);

// Converts decoded video tensor in WHCN [width, height, 3, num_frames] F32
// (range [-1, 1]) to packed RGB8 [num_frames, height, width, 3].
std::vector<std::uint8_t> Ltx25WhcnToRgb8(std::span<const float> whcn, std::uint32_t width,
                                          std::uint32_t height, std::uint32_t num_frames);

}  // namespace llmp::model

#endif  // LLMP_MODEL_VIDEO_LTX25_H_
