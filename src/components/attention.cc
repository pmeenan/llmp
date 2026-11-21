// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// attention.dense, version 1: dense grouped-query attention over each
// request's own cache, with its norms. Pre- or sandwich-normed (Gemma's
// post-attention norm before the residual add); Q, K and V products; an
// optional per-head RMS norm of Q and K (Gemma 3, Gemma 4); NEOX or normal
// pair rotation at the instance's base and frequency scale, optionally
// divided by per-pair frequency factors (`rope_freqs`: Gemma 4's
// proportional rotation of its global layers, a table the layers share);
// queries scaled by `scale` after the rotation (no node when it is 1:
// Gemma 4's) and attention run at scale 1 (as today's builders scale
// them); an optional logit softcap; a global layer's cache holds a cell per
// position, a sliding layer's (window > 0) a ring. Gemma 4's global layers
// tie V to K (`kv_tie`: V is K's product, before K's norm and rotation; the
// layer has no V weight) and normalize V by an unweighted RMS norm
// (`v_norm`, every Gemma 4 layer). K and V are F16 state; attention
// accumulates in F32 or wider.
//
// attention.borrowed, version 1: the same attention for queries only, over
// another stage's K and V (a drafter reading its target's cache: Gemma 4's
// assistant). Its state contract names the target's tensors ("k" and "v"
// of target layer `target_layer`, borrowed_from_target): it owns no bytes,
// stores nothing, and reads the cells the target's committed positions
// hold (a frozen read: the step's own rows are never stored, so its masks
// see only the positions before its rows).
//
// A dense layer with `kv_layer` (KV-shared: Gemma 4 E2B's and E4B's later
// layers, llama.cpp's gemma4 graph past n_layer_kv_from_start) has queries
// only, like a borrowed one, over the K and V of an earlier layer of its own
// stage (state contract shared_in_stage): no K or V weights, no stores, and
// a read that is not frozen, since that layer stored the step's rows first.
//
// The fragment emits what the Gemma 2, Gemma 3 and Gemma 4 graph builders
// (retired with their runners) recorded, in their order (GraphOrder over
// their outputs): the input norm; Q's product, reshape,
// norm, rotation and scale; V's product (K's when tied), reshape and norm;
// K's product, reshape, norm and rotation; then per segment the K store
// (the rows reshape first), the V store, and attention over views of the
// segment's caches; then the segments' outputs joined, the output
// product, the post norm and the residual add.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "base/check.h"
#include "components/attention_core.h"
#include "components/component.h"
#include "components/defs.h"
#include "components/dynamic_conv.h"
#include "components/rotation_reference.h"
#include "components/spatial_stream.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"

namespace llmp::components::defs {
namespace {

using format::Encoding;

constexpr std::array<std::string_view, 3> kPlacements{"sandwich", "pre", "bare"};
constexpr std::array<std::string_view, 3> kRotations{"neox", "normal", "none"};

constexpr ParamSpec Flag(std::string_view name) {
  return {.name = name,
          .type = ParamType::kBool,
          .required = false,
          .least = 0,
          .most = 1,
          .fallback = 0.0};
}

constexpr ParamSpec OptionalInt(std::string_view name, double most) {
  return {.name = name,
          .type = ParamType::kInt,
          .required = false,
          .least = 0.0,
          .most = most,
          .fallback = 0.0};
}

// The parameters both kinds take, in order; the dense kind adds its V's
// form, the borrowed one the target layer it reads.
constexpr std::size_t kCommon = 46;
constexpr std::array<ParamSpec, kCommon> kCommonParams{
    kNormZeroCentered,
    kNormKind,
    ParamSpec{.name = "placement", .type = ParamType::kName, .choices = kPlacements},
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "kv_heads", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "key_dim", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "value_dim", .type = ParamType::kInt, .least = 1, .most = 1024},
    // Queries' scale, applied after the rotation.
    ParamSpec{.name = "scale", .type = ParamType::kReal, .least = 1e-30, .most = 1e6},
    // A logit softcap: cap · tanh(score / cap); 0: none.
    ParamSpec{.name = "softcap",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 0.0},
    // The positions a query sees, its own included; 0: all (a global layer).
    ParamSpec{.name = "window", .type = ParamType::kInt, .least = 0, .most = 1 << 30},
    ParamSpec{.name = "rotation", .type = ParamType::kName, .choices = kRotations},
    ParamSpec{.name = "rope_dims", .type = ParamType::kInt, .least = 0, .most = 1024},
    ParamSpec{.name = "rope_partial_factor",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1.0},
    ParamSpec{.name = "rope_offset",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1024,
              .fallback = 0},
    ParamSpec{.name = "rope_base", .type = ParamType::kReal, .least = 1e-30, .most = 1e12},
    // The frequency scale (1 / a linear scaling's factor).
    ParamSpec{.name = "rope_scale", .type = ParamType::kReal, .least = 1e-30, .most = 1e6},
    Flag("yarn"),
    ParamSpec{.name = "rope_factor",
              .type = ParamType::kReal,
              .required = false,
              .least = 1.0,
              .most = 1e6,
              .fallback = 1.0},
    ParamSpec{.name = "yarn_context",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 30,
              .fallback = 0},
    ParamSpec{.name = "beta_fast",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 32.0},
    ParamSpec{.name = "beta_slow",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 1.0},
    // YaRN's correction range rounded outward to whole pairs, as
    // ggml_rope_yarn_corr_dims does (HF's rope_scaling.truncate, true by
    // default); false keeps it as computed (gpt-oss's truncate: false).
    ParamSpec{.name = "yarn_truncate",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 1.0},
    Flag("llama3_rope"),
    ParamSpec{.name = "low_freq_factor",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0001,
              .most = 1000.0,
              .fallback = 1.0},
    ParamSpec{.name = "high_freq_factor",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0001,
              .most = 1000.0,
              .fallback = 4.0},
    Flag("qk_norm"),
    // Per-pair frequency factors divide the angles (role rope_freqs).
    Flag("rope_freqs"),
    // Biases after Q/K/V products, before their head reshapes and rotation.
    Flag("qkv_bias"),
    // Apply scale to the scores rather than Q (different F32 rounding).
    Flag("scale_scores"),
    // Materialize scores and probabilities instead of a fused attention op.
    Flag("explicit_scores"),
    // Per-query-head attention sinks in the softmax denominator (role sinks).
    Flag("sinks"),
    // Interleaved per-head output gate in the Q projection, applied via sigmoid.
    Flag("output_gate"),
    Flag("parallel"),
    Flag("longrope"),
    ParamSpec{.name = "attn_factor",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 0.0},
    Flag("qkv_fused"),
    Flag("qk_norm_unweighted"),
    ParamSpec{.name = "value_scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1e6,
              .fallback = 1.0},
    Flag("output_bias"),
    Flag("separate_output_gate"),
    Flag("chunked_attention"),
    Flag("attn_temp_tuning"),
    ParamSpec{.name = "attn_temp_floor_scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e9,
              .fallback = 0.0},
    ParamSpec{.name = "attn_temp_scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 0.0},
    // The sandwich's post-norm epsilon when it differs from `eps` (Muse
    // Glimmer's 1e-8); 0: `eps`.
    ParamSpec{.name = "post_eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 0.0},
};

template <std::size_t N>
constexpr std::array<ParamSpec, kCommon + N> WithCommon(const std::array<ParamSpec, N>& more) {
  std::array<ParamSpec, kCommon + N> out{};
  for (std::size_t i = 0; i < kCommon; ++i) out.at(i) = kCommonParams.at(i);
  for (std::size_t i = 0; i < N; ++i) out.at(kCommon + i) = more.at(i);
  return out;
}

constexpr std::array<std::string_view, 3> kKvEncodings{"f16", "q8_0", "q4_0"};
// A block drafter's cache (DFlash2's): its target's steps write its K and V
// from its injection (embedding.inject), a ring of `cells` cells by
// position, and its own steps' rows see every row of their block. The
// first choice, its own cache, is the default.
constexpr std::array<std::string_view, 2> kDenseCaches{"own", "injected"};
constexpr auto kParams = WithCommon(std::array{
    ParamSpec{.name = "kv_encoding",
              .type = ParamType::kName,
              .required = false,
              .choices = kKvEncodings},
    // V is K's product (no V weight), before K's norm and rotation.
    Flag("kv_tie"),
    // V projection is padded per KV head to key_dim and sliced to value_dim.
    Flag("padded_v"),
    // V normalized by an unweighted RMS norm of each head.
    Flag("v_norm"),
    // Stateless self-attention over the step's own K and V rows under an explicit mask.
    Flag("stateless"),
    OptionalInt("rope_axis0", 512),
    OptionalInt("rope_axis1", 512),
    OptionalInt("rope_axis2", 512),
    // The interleaved multi-section rotation's sections (GGML's IMROPE,
    // M-RoPE: Qwen3-VL's and the Qwen3.5 family's text), in rotated pairs:
    // temporal, height, width and a fourth; absent, a one-section rotation.
    ParamSpec{.name = "rope_sections",
              .type = ParamType::kInts,
              .required = false,
              .least = 0,
              .most = 512},
    ParamSpec{.name = "target_layer",
              .type = ParamType::kInt,
              .required = false,
              .least = -1,
              .most = 4095,
              .fallback = -1},
    Flag("hidden_norm"),
    ParamSpec{
        .name = "cache", .type = ParamType::kName, .required = false, .choices = kDenseCaches},
    OptionalInt("cells", 1 << 24),
    // conv.dynamic around the attention (components/dynamic_conv.h): its
    // taps (0: none) and channels a group.
    OptionalInt("conv_taps", 16),
    OptionalInt("conv_group", 65536),
    // KV-shared: the earlier layer of this stage whose K and V it reads
    // (-1: its own).
    ParamSpec{.name = "kv_layer",
              .type = ParamType::kInt,
              .required = false,
              .least = -1,
              .most = 4095,
              .fallback = -1},
});

constexpr auto kBorrowedParams = WithCommon(std::array{
    ParamSpec{.name = "kv_encoding",
              .type = ParamType::kName,
              .required = false,
              .choices = kKvEncodings},
    // The target layer whose K and V it reads.
    ParamSpec{.name = "target_layer", .type = ParamType::kInt, .least = 0, .most = 4095},
});

enum : std::uint16_t {
  kNorm,
  kQ,
  kK,
  kV,
  kOutput,
  kPostNorm,
  kQNorm,
  kKNorm,
  kRopeFreqs,
  kQBias,
  kKBias,
  kVBias,
  kSinks,
  kRopeFreqsShort,
  kRopeFreqsLong,
  kQkv,
  kOutputBias,
  kGate,
  kHiddenNorm,
  kConvBase,
  kConvProj,
};
constexpr std::array kRoles{
    WeightRole{.name = "norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "q"},
    WeightRole{.name = "k"},
    WeightRole{.name = "v"},
    WeightRole{.name = "output"},
    WeightRole{.name = "post_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "q_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "k_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "rope_freqs", .encodings = kF32Only, .small_parameter = true},
    WeightRole{.name = "q_bias", .encodings = kBiasEncodings, .small_parameter = true},
    WeightRole{.name = "k_bias", .encodings = kBiasEncodings, .small_parameter = true},
    WeightRole{.name = "v_bias", .encodings = kBiasEncodings, .small_parameter = true},
    WeightRole{.name = "sinks", .encodings = kF32Only, .small_parameter = true},
    WeightRole{.name = "rope_freqs_short", .encodings = kF32Only, .small_parameter = true},
    WeightRole{.name = "rope_freqs_long", .encodings = kF32Only, .small_parameter = true},
    WeightRole{.name = "qkv"},
    WeightRole{.name = "output_bias", .encodings = kBiasEncodings, .small_parameter = true},
    WeightRole{.name = "gate"},
    WeightRole{.name = "hidden_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "conv_base", .encodings = kF32Only, .small_parameter = true},
    WeightRole{.name = "conv_proj"},
};

// The largest power of two, 64 to 512, dividing `dim` (0 if none):
// llama.cpp's n_rot_k for a quantized cache's keys.
constexpr std::uint32_t RotationBlock(std::uint64_t dim) {
  std::uint32_t n = 0;
  for (std::uint32_t c = 64; c <= 512; c *= 2)
    if (dim % c == 0) n = c;
  return n;
}

struct Dims {
  Encoding kv_encoding;
  std::uint64_t width, heads, kv_heads, kd, vd, rope_dims, rope_offset;
  std::uint32_t window, rotated_dims;
  bool sandwich, bare, qk_norm, qk_norm_unweighted, neox, freqs, kv_tie, v_norm, borrowed,
      stateless, shared;
  bool qkv_bias, scale_scores, explicit_scores, sinks, output_gate, yarn_enabled, llama3_rope;
  bool parallel, longrope, qkv_fused, layer_norm, output_bias, separate_output_gate, padded_v;
  bool chunked_attention, attn_temp_tuning, hidden_norm, injected;
  // A block-quantized cache of 16 levels (Q4_0) stores Hadamard-rotated keys
  // and values (attention_core.h EmitHadamardRows): rot_k values of each
  // head at a time (the largest power of two dividing key_dim, 64 to 512;
  // the queries rotate alike), rot_v (64) of each value head (the output
  // rotates back). Q8_0's 255 levels track F16 unrotated (KVQ4's gates).
  bool kv_rotate;
  std::uint32_t rot_k, rot_v;
  std::uint64_t cells;
  DynamicConv conv;
  std::array<std::uint64_t, 3> rope_axes{};
  std::array<std::uint32_t, 4> rope_sections{};  // all 0: one section
  std::uint32_t target_layer;
  std::uint32_t kv_layer;
  float eps, post_eps, scale, softcap, base, freq_scale, low_freq_factor, high_freq_factor,
      attn_factor, value_scale, attn_temp_floor_scale, attn_temp_scale;
  YarnParams yarn;
};
// Whether its rotation is multi-section (rope_sections given).
bool MultiSection(const Dims& d) {
  return std::ranges::any_of(d.rope_sections, [](std::uint32_t s) { return s != 0; });
}
Dims DimsOf(const Instance& in) {
  const Params& p = in.params;
  const bool borrowed = in.def->kind == "attention.borrowed" ||
                        (p.Given("target_layer") && p.Int("target_layer") >= 0);
  const auto rope_dims = static_cast<std::uint64_t>(p.Int("rope_dims"));
  const auto a0 = borrowed ? 0ULL : static_cast<std::uint64_t>(p.Int("rope_axis0"));
  const auto a1 = borrowed ? 0ULL : static_cast<std::uint64_t>(p.Int("rope_axis1"));
  const auto a2 = borrowed ? 0ULL : static_cast<std::uint64_t>(p.Int("rope_axis2"));
  const std::array<std::uint64_t, 3> rope_axes = (a0 == 0 && a1 == 0 && a2 == 0)
                                                     ? std::array<std::uint64_t, 3>{rope_dims, 0, 0}
                                                     : std::array<std::uint64_t, 3>{a0, a1, a2};
  const bool llama3_rope = p.Flag("llama3_rope");
  const bool yarn_enabled = !llama3_rope && (p.Flag("yarn") || p.Real("rope_factor") > 1.0);
  const float yarn_factor = p.Given("rope_factor")
                                ? F32(p.Real("rope_factor"))
                                : ((p.Flag("yarn") || llama3_rope) && p.Real("rope_scale") < 1.0
                                       ? F32(1.0 / p.Real("rope_scale"))
                                       : F32(p.Real("rope_factor")));
  const std::uint32_t yarn_ctx = p.Given("yarn_context")
                                     ? static_cast<std::uint32_t>(p.Int("yarn_context"))
                                     : in.stage.context;
  const auto enc_name = p.Name("kv_encoding");
  const Encoding kv_enc = enc_name == "q8_0"   ? Encoding::kQ8_0
                          : enc_name == "q4_0" ? Encoding::kQ4_0
                                               : Encoding::kF16;
  const bool parallel = !borrowed && p.Flag("parallel");
  const bool longrope = !borrowed && p.Flag("longrope");
  const bool qkv_fused = !borrowed && p.Flag("qkv_fused");
  const bool layer_norm = p.Name("norm") == "layer";
  const bool shared = !borrowed && in.def->kind == "attention.dense" && p.Given("kv_layer") &&
                      p.Int("kv_layer") >= 0;
  std::array<std::uint32_t, 4> rope_sections{};
  if (!borrowed && in.def->kind == "attention.dense") {
    const auto s = p.Ints("rope_sections");
    for (std::size_t i = 0; i < s.size() && i < rope_sections.size(); ++i)
      rope_sections.at(i) = static_cast<std::uint32_t>(s[i]);
  }
  return {.kv_encoding = kv_enc,
          .width = in.stage.width,
          .heads = static_cast<std::uint64_t>(p.Int("heads")),
          .kv_heads = static_cast<std::uint64_t>(p.Int("kv_heads")),
          .kd = static_cast<std::uint64_t>(p.Int("key_dim")),
          .vd = static_cast<std::uint64_t>(p.Int("value_dim")),
          .rope_dims = rope_dims,
          .rope_offset = static_cast<std::uint64_t>(p.Int("rope_offset")),
          .window = static_cast<std::uint32_t>(p.Int("window")),
          .rotated_dims = p.Real("rope_partial_factor") == 1.0
                              ? UINT32_MAX
                              : static_cast<std::uint32_t>(
                                    2.0 * std::floor(p.Real("rope_partial_factor") *
                                                     static_cast<double>(rope_dims) / 2.0)),
          .sandwich = p.Name("placement") == "sandwich",
          .bare = p.Name("placement") == "bare",
          .qk_norm = p.Flag("qk_norm"),
          .qk_norm_unweighted = p.Flag("qk_norm_unweighted"),
          .neox = p.Name("rotation") == "neox",
          .freqs = p.Flag("rope_freqs"),
          .kv_tie = !borrowed && !shared && p.Flag("kv_tie"),
          .v_norm = !borrowed && !shared && p.Flag("v_norm"),
          .borrowed = borrowed,
          .stateless = !borrowed && p.Flag("stateless"),
          .shared = shared,
          .qkv_bias = p.Flag("qkv_bias"),
          .scale_scores = p.Flag("scale_scores"),
          .explicit_scores = p.Flag("explicit_scores"),
          .sinks = p.Flag("sinks"),
          .output_gate = p.Flag("output_gate"),
          .yarn_enabled = yarn_enabled,
          .llama3_rope = llama3_rope,
          .parallel = parallel,
          .longrope = longrope,
          .qkv_fused = qkv_fused,
          .layer_norm = layer_norm,
          .output_bias = p.Flag("output_bias"),
          .separate_output_gate = !borrowed && p.Flag("separate_output_gate"),
          .padded_v = !borrowed && p.Flag("padded_v"),
          .chunked_attention = p.Flag("chunked_attention"),
          .attn_temp_tuning = p.Flag("attn_temp_tuning"),
          .hidden_norm = !borrowed && p.Flag("hidden_norm"),
          .injected = !borrowed && p.Name("cache") == "injected",
          .kv_rotate = kv_enc == Encoding::kQ4_0,
          .rot_k = RotationBlock(static_cast<std::uint64_t>(p.Int("key_dim"))),
          .rot_v = 64,
          .cells = borrowed ? 0 : static_cast<std::uint64_t>(p.Int("cells")),
          .conv = borrowed ? DynamicConv{.width = in.stage.width} : DynamicConvOf(in),
          .rope_axes = rope_axes,
          .rope_sections = rope_sections,
          .target_layer = borrowed ? static_cast<std::uint32_t>(p.Int("target_layer")) : 0U,
          .kv_layer = shared ? static_cast<std::uint32_t>(p.Int("kv_layer")) : 0U,
          .eps = F32(p.Real("eps")),
          .post_eps = F32(p.Real("post_eps") > 0.0 ? p.Real("post_eps") : p.Real("eps")),
          .scale = F32(p.Real("scale")),
          .softcap = F32(p.Real("softcap")),
          .base = F32(p.Real("rope_base")),
          .freq_scale = F32(p.Real("rope_scale")),
          .low_freq_factor = F32(p.Real("low_freq_factor")),
          .high_freq_factor = F32(p.Real("high_freq_factor")),
          .attn_factor = F32(p.Real("attn_factor")),
          .value_scale = p.Given("value_scale") ? F32(p.Real("value_scale")) : 1.0F,
          .attn_temp_floor_scale = F32(p.Real("attn_temp_floor_scale")),
          .attn_temp_scale = F32(p.Real("attn_temp_scale")),
          .yarn = {.factor = (yarn_enabled || llama3_rope) ? yarn_factor : 1.0F,
                   .context = yarn_ctx,
                   .beta_fast = F32(p.Real("beta_fast")),
                   .beta_slow = F32(p.Real("beta_slow")),
                   .inverse_attn_scale = false,
                   .unrounded = yarn_enabled && !p.Flag("yarn_truncate")}};
}

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  if (NormOffsetContradictsFold(in))
    return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
  const Dims d = DimsOf(in);
  if (in.params.Flag("parallel") && (d.borrowed || d.bare || d.sandwich || d.stateless)) {
    return std::unexpected("parallel attention requires owned pre placement");
  }
  if (in.def->kind == "attention.dense" && d.borrowed &&
      (in.params.Flag("stateless") || in.params.Flag("kv_tie") || in.params.Flag("v_norm") ||
       in.params.Flag("padded_v") || in.params.Int("rope_axis0") != 0 ||
       in.params.Int("rope_axis1") != 0 || in.params.Int("rope_axis2") != 0)) {
    return std::unexpected("borrowed attention does not admit dense-only state or rope options");
  }
  if (d.bare && !d.stateless) return std::unexpected("bare placement requires stateless attention");
  if (d.shared &&
      (in.params.Flag("stateless") || d.qkv_fused || d.qkv_bias || d.padded_v || d.injected ||
       d.conv.enabled() || d.hidden_norm || d.parallel || d.kv_layer >= in.layer)) {
    return std::unexpected(
        "a KV-shared layer reads an earlier layer's own cache with separate Q products only");
  }
  if ((d.rope_axes[0] % 2) != 0 || (d.rope_axes[1] % 2) != 0 || (d.rope_axes[2] % 2) != 0 ||
      d.rope_axes[0] + d.rope_axes[1] + d.rope_axes[2] != d.rope_dims) {
    return std::unexpected("rope_axes must be even and sum to rope_dims");
  }
  if ((d.rope_axes[1] != 0 || d.rope_axes[2] != 0) && (!d.stateless || d.freqs)) {
    return std::unexpected("multi-axis rope requires stateless attention without rope_freqs");
  }
  if (MultiSection(d)) {
    std::uint64_t pairs = 0;
    for (const auto s : d.rope_sections) pairs += s;
    if (in.params.Ints("rope_sections").size() < 3 || in.params.Ints("rope_sections").size() > 4 ||
        2 * pairs != d.rope_dims || !d.neox || d.stateless || d.freqs || d.longrope ||
        d.yarn_enabled || d.llama3_rope || d.rope_offset != 0 || d.rotated_dims != UINT32_MAX ||
        d.injected || d.rope_axes[1] != 0 || d.rope_axes[2] != 0)
      return std::unexpected(
          "rope_sections (three or four, their pairs rope_dims) need a plain NEOX rotation of a "
          "cached attention");
  }
  const bool quantized_kv = d.kv_encoding != Encoding::kF16;
  if (d.stateless && quantized_kv) {
    return std::unexpected("stateless attention does not use quantized KV state");
  }
  if (d.kv_encoding == Encoding::kQ8_0 &&
      (d.kd != d.vd || (d.kd != 64 && d.kd != 128 && d.kd != 256 && d.kd != 512) ||
       d.explicit_scores || (d.kd != 128 && d.kd != 256 && d.softcap != 0.0F)))
    return std::unexpected(
        "quantized KV requires owned D64/D128/D256/D512 attention, equal K/V, "
        "no explicit scores and softcap only at D128/D256");
  // GGML's vector kernel compiles Q4_0 K/V at D64, D128 and D256 only
  // (fattn-vec-instance-q4_0-q4_0.cu; kv_quant.h).
  if (d.kv_encoding == Encoding::kQ4_0 &&
      (d.kd != d.vd || (d.kd != 64 && d.kd != 128 && d.kd != 256) || d.explicit_scores ||
       (d.kd == 64 && d.softcap != 0.0F)))
    return std::unexpected(
        "Q4_0 KV requires owned D64/D128/D256 attention, equal K/V, no explicit scores and "
        "softcap only at D128/D256");
  // The kernel's D256 instance exists, but only D64 and D128 are gated: KVQ4-2's
  // quality gates (docs/experiments/m35-kvq4) passed the D64 (sinks,
  // sliding window) and D128 paths; D256 (softcap) has no gate yet and
  // refuses honestly rather than serving an unmeasured quality.
  if (d.kv_encoding == Encoding::kQ4_0 && d.kd == 256)
    return std::unexpected(
        "kv_cache_encoding \"q4_0\" at head size 256 is not gated yet (KVQ4-2 gated head sizes "
        "64 and 128, docs/experiments/m35-kvq4; RE-075): use \"q8_0\" or \"f16\"");
  if (d.kv_rotate && (d.rot_k == 0 || d.vd % d.rot_v != 0))
    return std::unexpected("Q4_0 KV rotates heads of a power-of-two multiple of 64 values");
  if (d.heads % d.kv_heads != 0) return std::unexpected("heads are not a multiple of kv_heads");
  if (d.rope_dims % 2 != 0 || d.rope_offset + d.rope_dims > d.kd) {
    return std::unexpected("rope_dims is odd or past key_dim");
  }
  if (d.rope_dims == 0 && (d.yarn_enabled || d.llama3_rope || d.freqs || d.longrope)) {
    return std::unexpected("NoPE (rope_dims == 0) cannot be combined with RoPE scaling");
  }
  if (d.rotated_dims != UINT32_MAX &&
      (d.yarn_enabled || d.llama3_rope || d.rope_axes[1] != 0 || d.rope_axes[2] != 0)) {
    return std::unexpected("proportional RoPE requires one-dimensional unscaled frequency pairs");
  }
  if (d.llama3_rope && in.params.Flag("yarn")) {
    return std::unexpected("Llama 3 RoPE and YaRN cannot both be enabled");
  }
  // llama.cpp's converters store Llama 3 scaling as precomputed per-pair
  // factors (rope_freqs); applying both would scale the frequencies twice.
  if (d.llama3_rope && d.freqs) {
    return std::unexpected("Llama 3 RoPE scaling and rope_freqs factors cannot both be applied");
  }
  if (d.llama3_rope && (d.rope_axes[1] != 0 || d.rope_axes[2] != 0 || !(d.yarn.factor > 1.0F) ||
                        d.yarn.context == 0 || !(d.low_freq_factor > 0.0F) ||
                        !(d.high_freq_factor >= d.low_freq_factor))) {
    return std::unexpected(
        "Llama 3 RoPE requires 1D rotation, rope_factor > 1, a positive original context, and "
        "0 < low_freq_factor <= high_freq_factor");
  }
  if (d.yarn_enabled && (!(d.yarn.factor > 1.0F) || d.yarn.context == 0)) {
    return std::unexpected("YaRN requires rope_factor > 1 and a positive original context");
  }
  // An unrounded range (yarn_truncate false) is YaRN's alone; true is the
  // rounded default every rotation has.
  if (!in.params.Flag("yarn_truncate") && (!d.yarn_enabled || d.longrope)) {
    return std::unexpected("an unrounded YaRN correction range (yarn_truncate false) needs YaRN");
  }
  if (d.yarn.unrounded && (d.rope_axes[1] != 0 || d.rope_axes[2] != 0)) {
    return std::unexpected("an unrounded YaRN correction range requires one-dimensional RoPE");
  }
  if (d.longrope) {
    if (d.rope_dims == 0) return std::unexpected("LongRoPE requires positive rope_dims");
    if (d.yarn.context == 0) return std::unexpected("LongRoPE requires positive yarn_context");
    if (in.params.Flag("yarn") || d.llama3_rope || d.freqs) {
      return std::unexpected("LongRoPE cannot be combined with YaRN, Llama 3 RoPE or rope_freqs");
    }
  }
  if (d.qkv_fused && (d.borrowed || d.kv_tie || d.qkv_bias)) {
    return std::unexpected("qkv_fused requires owned separate QKV without bias");
  }
  if (d.kv_tie && d.kd != d.vd) return std::unexpected("V tied to K of another width");
  if (d.padded_v && (d.vd >= d.kd || d.qkv_fused || d.kv_tie || d.borrowed)) {
    return std::unexpected("padded_v requires owned separate V with value_dim < key_dim");
  }
  if (d.qkv_bias && (d.borrowed || d.kv_tie)) {
    return std::unexpected("Q/K/V biases require separate owned Q/K/V products");
  }
  if (d.explicit_scores && d.softcap != 0.0F) {
    return std::unexpected("explicit scores with a softcap are not implemented");
  }
  if (d.qk_norm && d.qk_norm_unweighted) {
    return std::unexpected("qk_norm and qk_norm_unweighted cannot both be set");
  }
  if (d.borrowed && d.value_scale != 1.0F) {
    return std::unexpected("borrowed attention does not admit value_scale");
  }
  if (d.output_gate && d.separate_output_gate) {
    return std::unexpected("output_gate and separate_output_gate cannot both be set");
  }
  if (d.hidden_norm &&
      (d.borrowed || d.bare || d.stateless || d.qkv_fused || d.separate_output_gate)) {
    return std::unexpected("hidden_norm requires owned separate Q/K/V dense attention");
  }
  if (auto conv = CheckDynamicConv(d.conv); !conv) return std::unexpected(conv.error());
  if (!d.borrowed && ((d.cells != 0) != d.injected)) {
    return std::unexpected("an injected cache and its cells come together");
  }
  if (d.injected &&
      (d.window == 0 || d.cells <= d.window || d.stateless || d.qkv_fused || d.kv_tie ||
       d.padded_v || d.v_norm || d.hidden_norm || d.parallel || d.longrope || d.sinks ||
       d.chunked_attention || d.attn_temp_tuning || d.qkv_bias || d.output_gate ||
       d.separate_output_gate || d.kv_encoding != Encoding::kF16)) {
    return std::unexpected(
        "an injected cache is a windowed F16 ring of more cells than its window, of plain "
        "separate Q/K/V attention");
  }
  if (d.conv.enabled() &&
      (d.borrowed || d.stateless || d.parallel || d.hidden_norm || d.bare || d.qkv_fused)) {
    return std::unexpected("a dynamic convolution wraps owned pre- or sandwich-normed attention");
  }
  const std::uint64_t qkv_in = d.hidden_norm ? (2 * d.width) : d.width;
  const std::uint64_t q_stride = d.output_gate ? (d.kd + d.vd) : d.kd;
  const std::uint64_t v_proj_dim = d.padded_v ? d.kd : d.vd;
  std::vector<RoleShape> out;
  if (d.conv.enabled()) {
    out.push_back(Role(kConvBase, {d.width, d.conv.taps, 2}));
    out.push_back(Role(kConvProj, {d.width, d.conv.coefficients()}));
  }
  if (!d.bare) out.push_back(Role(kNorm, {d.width}));
  if (d.hidden_norm) out.push_back(Role(kHiddenNorm, {d.width}));
  if (d.separate_output_gate) out.push_back(Role(kGate, {d.width, d.heads * d.vd}));
  if (d.qkv_fused) {
    out.push_back(
        Role(kQkv, {d.width, d.heads * q_stride + d.kv_heads * d.kd + d.kv_heads * d.vd}));
  } else {
    out.push_back(Role(kQ, {qkv_in, d.heads * q_stride}));
  }
  out.push_back(Role(kOutput, {d.heads * d.vd, d.width}));
  if (!d.borrowed && !d.shared && !d.qkv_fused) {
    out.push_back(Role(kK, {qkv_in, d.kv_heads * d.kd}));
    if (!d.kv_tie) out.push_back(Role(kV, {qkv_in, d.kv_heads * v_proj_dim}));
  }
  if (d.sandwich) out.push_back(Role(kPostNorm, {d.width}));
  if (d.qk_norm) {
    out.push_back(Role(kQNorm, {d.kd}));
    if (!d.borrowed && !d.shared) out.push_back(Role(kKNorm, {d.kd}));
  }
  if (d.freqs) out.push_back(Role(kRopeFreqs, {d.rope_dims / 2}));
  if (d.longrope) {
    out.push_back(Role(kRopeFreqsShort, {d.rope_dims / 2}));
    out.push_back(Role(kRopeFreqsLong, {d.rope_dims / 2}));
  }
  if (d.qkv_bias) {
    out.push_back(Role(kQBias, {d.heads * q_stride}));
    out.push_back(Role(kKBias, {d.kv_heads * d.kd}));
    out.push_back(Role(kVBias, {d.kv_heads * v_proj_dim}));
  }
  if (d.sinks) out.push_back(Role(kSinks, {d.heads}));
  if (d.output_bias) out.push_back(Role(kOutputBias, {d.width}));
  return out;
}

model::StateTensorContract Kv(std::string name, std::uint64_t width, std::uint32_t window,
                              Encoding encoding, bool chunked = false) {
  const bool ring = window != 0;
  // The format layer's cell size (model::CellBytes): a lossy encoding's
  // whole blocks once an alias opts in (D-108); F16's elements today.
  const auto cell = model::CellBytes(encoding, width);
  base::Check(cell.has_value(), "validated dense attention cell geometry");
  return {.name = std::move(name),
          .kind = ring ? model::StateKind::kRing : model::StateKind::kKv,
          .encoding = encoding,
          .cell_bytes = *cell,
          .cells = ring ? model::CellRule::kRing : model::CellRule::kPerPosition,
          .window = window,
          // Chunked attention (a chunk's positions see only their chunk's):
          // a ring of two chunks, read a chunk at a time (ChunkReadOf).
          .chunked = ring && chunked,
          // RingW: Emit and Reference attend a chunk past the ring's slack
          // in sub-segments (model::RingSubRows).
          .sub_segments = ring && !chunked,
          // A verify's rejected rows are never read: past the kept prefix
          // (a cell a position), or in a ring, which holds a verify's rows
          // beside its window (RingW: a verify of more rows than the ring's
          // sub-segment is refused when the model is built), so a later
          // query's mask puts a rejected row's cell (and the older position
          // it overwrote) outside its window.
          .rollback = model::Rollback::kTruncate};
}

model::StateContract State(const Instance& in) {
  const Dims d = DimsOf(in);
  if (d.stateless) return {};
  if (d.injected) {
    // Its target's steps write every cell its injection keeps (the verify
    // saves them); its own steps write their block's rows, which a later
    // injection of those positions overwrites.
    model::StateContract c;
    for (const auto& [name, width] :
         {std::pair{"k", d.kv_heads * d.kd}, std::pair{"v", d.kv_heads * d.vd}}) {
      const auto cell = model::CellBytes(d.kv_encoding, width);
      base::Check(cell.has_value(), "validated dense attention cell geometry");
      c.tensors.push_back({.name = name,
                           .kind = model::StateKind::kDrafterRing,
                           .encoding = d.kv_encoding,
                           .cell_bytes = *cell,
                           .cells = model::CellRule::kPositionRing,
                           .fixed_cells = static_cast<std::uint32_t>(d.cells),
                           .ring_reads_whole = true,
                           .rollback = model::Rollback::kSnapshot,
                           .target_writes = true});
    }
    return c;
  }
  model::StateContract c{
      .tensors = {Kv("k", d.kv_heads * d.kd, d.window, d.kv_encoding, d.chunked_attention),
                  Kv("v", d.kv_heads * d.vd, d.window, d.kv_encoding, d.chunked_attention)}};
  if (d.borrowed) {
    // The target's tensors of these names in its layer: read, never written.
    for (auto& t : c.tensors) {
      t.borrowed_from_target = true;
      t.target_layer = d.target_layer;
    }
  }
  if (d.shared) {
    // The earlier layer's tensors of these names: read after its stores.
    for (auto& t : c.tensors) {
      t.shared_in_stage = true;
      t.shared_layer = d.kv_layer;
    }
  }
  return c;
}

std::vector<MaskUse> Masks(const Instance& in) {
  const Dims d = DimsOf(in);
  if (d.stateless) return {};
  return {{.tensor = 0, .window = d.window, .ahead = d.injected, .chunked = d.chunked_attention}};
}

// By heads: Q, K and V by their output rows (whole heads, a query head's
// group with its KV head), the K and V caches by their cells' heads, the
// output product by its input columns; its partial sums reduce before the
// post norm. A tied layer has no V weight (its V is K's split).
constexpr std::array kHeadRoles{
    RoleSplit{.role = kQ, .dim = 1},
    RoleSplit{.role = kK, .dim = 1},
    RoleSplit{.role = kV, .dim = 1},
    RoleSplit{.role = kOutput, .dim = 0},
    RoleSplit{.role = kQBias, .dim = 0},
    RoleSplit{.role = kKBias, .dim = 0},
    RoleSplit{.role = kVBias, .dim = 0},
    RoleSplit{.role = kSinks, .dim = 0},
    RoleSplit{.role = kGate, .dim = 1},
    RoleSplit{.role = kNorm, .dim = 0xFF},
    RoleSplit{.role = kPostNorm, .dim = 0xFF},
    RoleSplit{.role = kQNorm, .dim = 0xFF},
    RoleSplit{.role = kKNorm, .dim = 0xFF},
    RoleSplit{.role = kRopeFreqs, .dim = 0xFF},
    RoleSplit{.role = kRopeFreqsShort, .dim = 0xFF},
    RoleSplit{.role = kRopeFreqsLong, .dim = 0xFF},
    RoleSplit{.role = kHiddenNorm, .dim = 0xFF},
};
constexpr std::array kHeadState{StateSplit{.tensor = 0, .dim = 0},
                                StateSplit{.tensor = 1, .dim = 0}};
std::uint32_t KvHeadUnits(const Instance& in) {
  return static_cast<std::uint32_t>(in.params.Int("kv_heads"));
}
std::uint64_t StreamBytes(const SplitStep& s) { return s.instance->stage.width * s.rows * 4; }
constexpr std::array kSplits{SplitOption{.kind = SplitKind::kHeads,
                                         .collective = ir::Op::kAllReduce,
                                         // Whole KV heads per device.
                                         .units = KvHeadUnits,
                                         .bytes_per_step = StreamBytes,
                                         .weights = kHeadRoles,
                                         .state = kHeadState}};

ir::RopeParams Rotation(const Instance& in, const Dims& d) {
  if (d.longrope) {
    float attn_factor = d.attn_factor;
    if (attn_factor <= 0.0F) {
      if (d.yarn.factor > 1.0F && d.yarn.context > 0) {
        attn_factor = std::sqrt(1.0F + std::log(d.yarn.factor) /
                                           std::log(static_cast<float>(d.yarn.context)));
      } else {
        attn_factor = 1.0F;
      }
    }
    return {.mode = d.neox ? ir::RopeMode::kNeox : ir::RopeMode::kNormal,
            .dims = static_cast<std::uint32_t>(d.rope_dims),
            .offset = static_cast<std::uint32_t>(d.rope_offset),
            .original_context = d.yarn.context,
            .base = d.base,
            .scale = 1.0F,
            .ext_factor = 0.0F,
            .attn_factor = attn_factor};
  }
  if (d.llama3_rope) {
    return {.mode = d.neox ? ir::RopeMode::kNeox : ir::RopeMode::kNormal,
            .llama3 = true,
            .dims = static_cast<std::uint32_t>(d.rope_dims),
            .offset = static_cast<std::uint32_t>(d.rope_offset),
            .original_context = d.yarn.context,
            .base = d.base,
            .scale = 1.0F / d.yarn.factor,
            .ext_factor = 0.0F,
            .attn_factor = 1.0F,
            .beta_fast = d.high_freq_factor,
            .beta_slow = d.low_freq_factor};
  }
  auto rotation = MakeRopeParams(
      d.neox ? ir::RopeMode::kNeox : ir::RopeMode::kNormal, static_cast<std::uint32_t>(d.rope_dims),
      static_cast<std::uint32_t>(d.rope_offset), in.stage.context, d.base, d.freq_scale, d.yarn);
  rotation.rotated_dims = d.rotated_dims;
  return rotation;
}

// The cell rule of a state tensor of this instance.
CellKey CellsOf(const Fragment& f, std::size_t tensor) {
  const Dims d = DimsOf(f.instance);
  if (d.stateless) return {};
  if (d.injected) {
    return {.capacity = f.b.tensor(f.State(0, tensor)).ne(1),
            .ring = true,
            .recent = true,
            .whole = true};
  }
  // As KeyOf keys the contract's (State): a chunked ring names its chunk.
  return {.capacity = f.b.tensor(f.State(0, tensor)).ne(1),
          .ring = d.window != 0,
          .frozen = d.borrowed,
          .chunk = d.window != 0 && d.chunked_attention ? d.window : 0U,
          .sub_segments = d.window != 0 && !d.chunked_attention && !d.borrowed && !d.shared};
}

std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  ir::Builder& b = f.b;
  const Dims d = DimsOf(f.instance);
  F32Parameters<kRoles.size()> parameters(f);
  const auto w = [&](std::uint16_t role) {
    return role == kNorm || role == kPostNorm || role == kQNorm || role == kKNorm ||
                   role == kHiddenNorm
               ? parameters.Norm(role)
               : f.Weight(role);
  };
  const std::uint64_t rows = f.step.rows();
  const ir::TensorId x = f.stream;
  // A query-only or stateless fragment emits nothing for a state-only step.
  if ((d.borrowed || d.stateless || d.shared) && !f.stream_needed) return FragmentOut{.stream = x};
  if (d.stateless &&
      (f.Side("mask").valid() || f.Side("positions").valid() || d.bare || d.rope_axes[1] != 0 ||
       d.rope_axes[2] != 0 || f.instance.stage.context == 0)) {
    const ir::TensorId mask = f.Side("mask");
    const std::uint8_t axes = (d.rope_axes[1] != 0 || d.rope_axes[2] != 0) ? 3U : 1U;
    const ir::TensorId pos_src =
        f.Side("positions").valid() ? f.Side("positions") : f.step.Positions(axes);
    // A spatial stream of several images (an image batch, slice IMGB): its
    // rows image after image, each image's queries attending its own keys
    // under its own mask plane (F32 [joint, joint, 1, images]); positions
    // and every product span all the rows.
    const std::uint64_t images =
        f.spatial_layout ? std::max<std::uint64_t>(f.spatial_images, 1) : 1;
    const std::uint64_t joint = rows / images;
    if (rows % images != 0 || !mask.valid() || !pos_src.valid() ||
        b.tensor(mask).format.encoding != Encoding::kF32 || b.tensor(mask).ne(0) != joint ||
        b.tensor(mask).ne(1) != joint || b.tensor(mask).ne(2) != 1 ||
        b.tensor(mask).ne(3) != images || b.tensor(pos_src).format.encoding != Encoding::kI32 ||
        b.tensor(pos_src).ne(0) * b.tensor(pos_src).ne(1) != axes * rows) {
      return std::unexpected("stateless attention requires positions and a square F32 mask");
    }
    ir::TensorId normalized = x;
    if (!d.bare) {
      const ir::TensorId nw = w(kNorm);
      normalized = b.Mul(b.RmsNorm(x, d.eps), nw);
    }
    const auto projection = [&](std::uint16_t role, std::uint16_t bias) {
      ir::TensorId product = b.MatMul(w(role), normalized);
      if (d.qkv_bias) product = b.Add(product, w(bias));
      return product;
    };
    const ir::TensorId q_product = projection(kQ, kQBias);
    const ir::TensorId k_product = projection(kK, kKBias);
    const ir::TensorId v_product = d.kv_tie ? k_product : projection(kV, kVBias);
    const ir::TensorId freqs = d.freqs ? w(kRopeFreqs) : ir::TensorId{};
    const auto rotate = [&](ir::TensorId product, std::uint64_t head_count,
                            std::uint16_t norm_role) {
      ir::TensorId t = b.Reshape(product, Shape({d.kd, head_count, rows}));
      if (d.qk_norm || d.qk_norm_unweighted) {
        const ir::TensorId qw = d.qk_norm ? w(norm_role) : ir::TensorId{};
        t = qw.valid() ? b.Mul(b.RmsNorm(t, d.eps), qw) : b.RmsNorm(t, d.eps);
      }
      std::uint32_t offset = 0;
      for (std::size_t axis = 0; axis < d.rope_axes.size(); ++axis) {
        const auto dims = static_cast<std::uint32_t>(d.rope_axes[axis]);
        if (dims == 0) continue;
        const ir::TensorId pos = b.Cont(
            b.View(pos_src, Shape({rows}), {4, rows * 4, rows * 4, rows * 4}, axis * rows * 4));
        ir::RopeParams rp = Rotation(f.instance, d);
        rp.dims = dims;
        rp.offset = offset;
        t = b.Rope(t, pos, freqs, rp);
        offset += dims;
      }
      return t;
    };
    const ir::TensorId q_in =
        d.output_gate ? EmitInterleavedHeadSlice(b, q_product, d.kd, d.kd + d.vd, d.heads, rows, 0)
                      : q_product;
    ir::TensorId q = rotate(q_in, d.heads, kQNorm);
    if (!d.scale_scores && d.scale != 1.0F) q = b.Scale(q, d.scale);
    ir::TensorId v = d.padded_v
                         ? EmitInterleavedHeadSlice(b, v_product, d.vd, d.kd, d.kv_heads, rows, 0)
                         : b.Reshape(v_product, Shape({d.vd, d.kv_heads, rows}));
    if (d.value_scale != 1.0F) v = b.Scale(v, d.value_scale);
    if (d.v_norm) v = b.RmsNorm(v, d.eps);
    ir::TensorId k = rotate(k_product, d.kv_heads, kKNorm);
    // [dim, heads, rows] to the attention's [dim, rows, heads, images].
    const auto per_image = [&](ir::TensorId t, std::uint64_t dim, std::uint64_t heads) {
      if (images == 1) return b.Permute(t, {0, 2, 1, 3});
      return b.Permute(b.Reshape(t, Shape({dim, heads, joint, images})), {0, 2, 1, 3});
    };
    const ir::TensorId queries = b.Cont(per_image(q, d.kd, d.heads));
    const ir::TensorId keys = b.Cont(per_image(k, d.kd, d.kv_heads));
    const ir::TensorId values = per_image(v, d.vd, d.kv_heads);
    const float scale = d.scale_scores ? d.scale : 1.0F;
    const ir::TensorId sinks = d.sinks ? w(kSinks) : ir::TensorId{};
    const ir::TensorId attention =
        b.Attention(queries, keys, values, mask, sinks, {.scale = scale, .softcap = d.softcap});
    ir::TensorId att_rows = b.Reshape(attention, Shape({d.vd * d.heads, rows}));
    if (d.output_gate)
      att_rows = EmitSigmoidOutputGate(b, att_rows, q_product, d.kd, d.vd, d.heads, rows);
    if (d.separate_output_gate) {
      const ir::TensorId gate = b.MatMul(w(kGate), normalized);
      att_rows = b.Mul(att_rows, b.Unary(gate, ir::UnaryFn::kSigmoid));
    }
    ir::TensorId projected = b.MatMul(w(kOutput), att_rows);
    if (d.output_bias) projected = b.Add(projected, w(kOutputBias));
    if (d.bare) return FragmentOut{.stream = projected};
    if (!d.sandwich) return FragmentOut{.stream = b.Add(projected, x)};
    const ir::TensorId pw = w(kPostNorm);
    const ir::TensorId normed = b.Mul(b.RmsNorm(projected, d.post_eps), pw);
    return FragmentOut{.stream = b.Add(normed, x)};
  }
  // hidden_norm concatenates the normed token embedding with the normed
  // hidden state (EAGLE-3's first layer): without a token embedding wired to
  // the layer's residual, the stream would stand in for it, which is a
  // different computation.
  if (d.hidden_norm && !f.residual.valid()) {
    return std::unexpected(
        "attention.dense hidden_norm needs the token embedding as the layer's residual "
        "(embedding.eagle3 with its table), none is wired");
  }
  const ir::TensorId norm_src = d.hidden_norm ? f.residual : x;
  const ir::TensorId norm_in =
      d.layer_norm ? b.LayerNorm(norm_src, d.eps) : b.RmsNorm(norm_src, d.eps);
  ir::TensorId normalized = b.Mul(norm_in, NormScale(b, w(kNorm)));
  // conv.dynamic's coefficients from the normed input, and its side 0 of it
  // (what Q, K and V read).
  ir::TensorId conv_coefficients{};
  if (d.conv.enabled()) {
    conv_coefficients = EmitDynamicConvCoefficients(b, w(kConvProj), normalized);
    normalized = EmitDynamicConvSide(b, f.step.segments(), d.conv, normalized, conv_coefficients,
                                     w(kConvBase), 0);
  }
  if (d.hidden_norm) {
    const ir::TensorId hid_in = d.layer_norm ? b.LayerNorm(x, d.eps) : b.RmsNorm(x, d.eps);
    const ir::TensorId normed_hid = b.Mul(hid_in, NormScale(b, w(kHiddenNorm)));
    normalized = b.Concat(normalized, normed_hid, 0);
  }
  const auto projection = [&](std::uint16_t role, std::uint16_t bias) {
    ir::TensorId product = b.MatMul(w(role), normalized);
    if (d.qkv_bias) product = b.Add(product, w(bias));
    return product;
  };
  ir::RopeParams rope = Rotation(f.instance, d);
  ir::TensorId positions{};
  if (MultiSection(d)) {
    // A multi-section rotation (M-RoPE) reads the step's four-section
    // rotary positions (SegmentWork::rotary). A step holding media rows
    // (an injected segment) rotates by GGML's interleaved multi-section
    // rule; any other step's rows are text, every section one position, so
    // its NEOX rotation at the first section is the same rotation.
    const ir::TensorId sectioned = f.step.Positions(4);
    if (std::ranges::any_of(f.step.segments(), [](const SegmentRows& s) { return s.embeds; })) {
      rope.mode = ir::RopeMode::kInterleavedMulti;
      rope.sections = d.rope_sections;
      positions = sectioned;
    } else {
      positions = b.View(sectioned, Shape({rows}), {4, 4 * rows, 4 * rows, 4 * rows}, 0);
    }
  } else {
    positions = f.step.Positions();
  }
  // LongRoPE's table follows the sequence's context, as llama.cpp (n_ctx_seq above the original
  // context) and vLLM (max_model_len) choose it, never the rows of one step: the cache holds
  // already rotated keys, so a table that changed mid-sequence would leave the earlier keys on
  // the other table. A stateful instance uses its KV cells' capacity (the slot's context); a
  // stateless one, which keeps no keys, the segment's own length.
  const std::uint64_t longrope_cells = d.longrope && !d.stateless ? CellsOf(f, 0).capacity : 0;
  const auto seg_uses_long = [&](const SegmentRows& seg) {
    return d.stateless ? std::uint64_t{seg.past} + seg.rows > d.yarn.context
                       : longrope_cells > d.yarn.context;
  };
  bool longrope_uniform = true;
  bool longrope_first = d.stateless ? rows > d.yarn.context : longrope_cells > d.yarn.context;
  if (d.longrope && !f.step.segments().empty()) {
    longrope_first = seg_uses_long(f.step.segments().front());
    for (std::size_t s = 1; s < f.step.segments().size(); ++s) {
      if (seg_uses_long(f.step.segments()[s]) != longrope_first) {
        longrope_uniform = false;
        break;
      }
    }
  }
  ir::TensorId freqs{};
  if (d.longrope && longrope_uniform) {
    freqs = w(longrope_first ? kRopeFreqsLong : kRopeFreqsShort);
  } else if (d.freqs) {
    freqs = w(kRopeFreqs);
  }
  const auto emit_norm_rope = [&](ir::TensorId t, std::uint64_t head_count,
                                  ir::TensorId norm_weight) {
    if (!d.longrope || longrope_uniform || f.step.segments().empty() || rope.dims == 0) {
      return EmitHeadNormRope(b, t, d.eps, norm_weight, positions, freqs, rope,
                              d.qk_norm || d.qk_norm_unweighted, d.layer_norm);
    }
    if (d.qk_norm || d.qk_norm_unweighted) {
      t = EmitHeadNorm(b, t, d.eps, norm_weight, d.layer_norm);
    }
    const auto td = Desc(b, t);
    ir::TensorId acc{};
    std::size_t s = 0;
    while (s < f.step.segments().size()) {
      const bool use_long = seg_uses_long(f.step.segments()[s]);
      const std::uint64_t run_first_row = f.step.segments()[s].first_row;
      std::uint64_t run_rows = f.step.segments()[s].rows;
      ++s;
      while (s < f.step.segments().size() && seg_uses_long(f.step.segments()[s]) == use_long) {
        run_rows += f.step.segments()[s].rows;
        ++s;
      }
      if (run_rows == 0) continue;
      const format::Shape run_shape = Shape({d.kd, head_count, run_rows});
      const ir::TensorId piece_t =
          b.Cont(b.View(t, run_shape, ViewStrides(td.nb[0], td.nb[1], td.nb[2], run_shape),
                        run_first_row * td.nb[2]));
      const ir::TensorId piece_pos =
          b.Cont(b.View(positions, Shape({run_rows}), {4, run_rows * 4, run_rows * 4, run_rows * 4},
                        run_first_row * 4));
      const ir::TensorId piece_freqs = w(use_long ? kRopeFreqsLong : kRopeFreqsShort);
      const ir::TensorId rotated = b.Rope(piece_t, piece_pos, piece_freqs, rope);
      acc = acc.valid() ? b.Concat(acc, rotated, 2) : rotated;
    }
    return acc.valid() ? acc : t;
  };
  const std::uint64_t q_stride = d.output_gate ? (d.kd + d.vd) : d.kd;
  ir::TensorId q_full{};
  ir::TensorId q{};
  ir::TensorId k_product{};
  ir::TensorId v_product{};
  if (d.qkv_fused) {
    const ir::TensorId qkv = b.MatMul(w(kQkv), normalized);
    const ir::TensorDesc qkvd = Desc(b, qkv);
    const format::Shape shape_q = Shape({d.heads * q_stride, rows});
    const format::Shape shape_k = Shape({d.kv_heads * d.kd, rows});
    const format::Shape shape_v = Shape({d.kv_heads * d.vd, rows});
    q_full = b.Cont(b.View(qkv, shape_q, ViewStrides(4, qkvd.nb[1], 0, shape_q), 0));
    k_product = b.Cont(
        b.View(qkv, shape_k, ViewStrides(4, qkvd.nb[1], 0, shape_k), d.heads * q_stride * 4));
    v_product = b.Cont(b.View(qkv, shape_v, ViewStrides(4, qkvd.nb[1], 0, shape_v),
                              (d.heads * q_stride + d.kv_heads * d.kd) * 4));
  }
  if (f.stream_needed) {
    if (!d.qkv_fused) q_full = projection(kQ, kQBias);
    q = d.output_gate ? EmitInterleavedHeadSlice(b, q_full, d.kd, d.kd + d.vd, d.heads, rows, 0)
                      : b.Reshape(q_full, Shape({d.kd, d.heads, rows}));
    q = emit_norm_rope(q, d.heads, d.qk_norm ? w(kQNorm) : ir::TensorId{});
    if (!d.scale_scores && d.scale != 1.0F) q = b.Scale(q, d.scale);
    if (d.attn_temp_tuning && d.rope_dims == 0 && d.attn_temp_floor_scale > 0.0F &&
        d.attn_temp_scale > 0.0F && rows > 0) {
      std::vector<float> row_scales(rows, 1.0F);
      for (const SegmentRows& seg : f.step.segments()) {
        for (std::uint32_t i = 0; i < seg.rows; ++i) {
          const double pos = static_cast<double>(std::uint64_t{seg.past} + i);
          const double bucket =
              std::floor((pos + 1.0) / static_cast<double>(d.attn_temp_floor_scale));
          row_scales[seg.first_row + i] = static_cast<float>(
              std::log(bucket + 1.0) * static_cast<double>(d.attn_temp_scale) + 1.0);
        }
      }
      const bool uniform =
          std::ranges::all_of(row_scales, [&](float s) { return s == row_scales[0]; });
      if (uniform) {
        if (row_scales[0] != 1.0F) q = b.Scale(q, row_scales[0]);
      } else {
        const auto qd = Desc(b, q);
        ir::TensorId acc{};
        std::uint64_t run_start = 0;
        while (run_start < rows) {
          std::uint64_t run_end = run_start + 1;
          while (run_end < rows && row_scales[run_end] == row_scales[run_start]) ++run_end;
          const std::uint64_t run_len = run_end - run_start;
          const format::Shape run_shape = Shape({d.kd, d.heads, run_len});
          ir::TensorId piece =
              b.View(q, run_shape, ViewStrides(qd.nb[0], qd.nb[1], qd.nb[2], run_shape),
                     run_start * qd.nb[2]);
          if (row_scales[run_start] != 1.0F) piece = b.Scale(piece, row_scales[run_start]);
          acc = acc.valid() ? b.Concat(acc, piece, 2) : piece;
          run_start = run_end;
        }
        q = acc;
      }
    }
  }
  // A rotated cache (Dims::kv_rotate): the queries, keys and values rotate
  // after their norms, RoPE and scales, the output rotates back below.
  if (d.kv_rotate && f.stream_needed) q = EmitHadamardRows(b, f.step, q, d.rot_k);
  ir::TensorId k{};
  ir::TensorId v{};
  if (!d.borrowed && !d.shared) {
    if (!d.qkv_fused) {
      v_product = projection(d.kv_tie ? kK : kV, kVBias);
      k_product = d.kv_tie ? v_product : projection(kK, kKBias);
    }
    v = d.padded_v ? EmitInterleavedHeadSlice(b, v_product, d.vd, d.kd, d.kv_heads, rows, 0)
                   : b.Reshape(v_product, Shape({d.vd, d.kv_heads, rows}));
    if (d.value_scale != 1.0F) v = b.Scale(v, d.value_scale);
    if (d.v_norm) v = EmitHeadNorm(b, v, d.eps, {}, d.layer_norm);
    if (d.kv_rotate) v = EmitHadamardRows(b, f.step, v, d.rot_v);
    k = b.Reshape(k_product, Shape({d.kd, d.kv_heads, rows}));
    k = emit_norm_rope(k, d.kv_heads, d.qk_norm ? w(kKNorm) : ir::TensorId{});
    if (d.kv_rotate) k = EmitHadamardRows(b, f.step, k, d.rot_k);
  }

  const std::uint64_t k_width = d.kd * d.kv_heads;
  const std::uint64_t v_width = d.vd * d.kv_heads;
  ir::TensorId k_rows{};
  ir::TensorId v_rows{};
  const CellKey cells = CellsOf(f, 0);
  const ir::TensorId sinks = d.sinks && f.stream_needed ? w(kSinks) : ir::TensorId{};
  std::vector<ir::TensorId> outputs;
  for (std::size_t s = 0; s < f.step.segments().size(); ++s) {
    const SegmentRows& seg = f.step.segments()[s];
    const auto slice = [&](ir::TensorId t, std::uint64_t width) {
      const auto nb = b.tensor(t).nb;
      const format::Shape shape = Shape({width, seg.rows});
      return b.View(t, shape, ViewStrides(nb[0], nb[1], 0, shape),
                    std::uint64_t{seg.first_row} * nb[1]);
    };
    // RingW: a window ring of its window and a bounded slack holds a
    // sub-segment's rows beside each row's window (model::RingSubRows); a
    // longer segment stores, then attends, one sub-segment at a time.
    const std::uint32_t sub =
        cells.ring && cells.chunk == 0 && !d.borrowed && !d.shared && !d.injected && !d.stateless
            ? model::RingSubRows(cells.capacity, d.window)
            : 0U;
    // A bidirectional span (an injected image's rows) stays in one
    // sub-segment: the ring's slack holds the widest (model::RingSlackRows'
    // span_rows) and a prompt chunk starts at a span that would cross a
    // sub-segment's end (Llm::PromptSession::PlanRows); its mask refuses a
    // span that crosses one (engine/step_inputs.cc).
    // A ring whose read cannot wrap (its segment's read cells, which hold
    // its positions through the segment's end, within its capacity: early
    // in a prompt, or a ring capped by its context) attends the whole
    // segment as one part, its mask a sub-segment mask of all its rows
    // (the device producer where the backend has one: a ring that has not
    // wrapped holds each cell's own position).
    if (sub != 0 && seg.rows > sub) {
      const std::uint32_t step = seg.read_cells > cells.capacity ? sub : seg.rows;
      if (!k_rows.valid()) k_rows = b.Reshape(k, Shape({k_width, rows}));
      if (!v_rows.valid()) v_rows = b.Reshape(v, Shape({v_width, rows}));
      const float sub_scale = d.scale_scores ? d.scale : 1.0F;
      const ir::AttnParams sub_params{.scale = sub_scale,
                                      .softcap = d.softcap,
                                      .sinks = d.sinks,
                                      .accumulate = ir::Accumulate::kF32};
      const std::uint64_t read = f.step.ReadCells(s, cells);
      for (std::uint32_t a = 0; a < seg.rows; a += step) {
        const std::uint32_t r = std::min(step, seg.rows - a);
        const auto part = [&](ir::TensorId t, std::uint64_t width) {
          const auto nb = b.tensor(t).nb;
          const format::Shape shape = Shape({width, r});
          return b.View(t, shape, ViewStrides(nb[0], nb[1], 0, shape),
                        (std::uint64_t{seg.first_row} + a) * nb[1]);
        };
        const ir::TensorId store = f.step.SubStoreCells(s, cells, a, r);
        EmitKvCacheStore(b, f.State(s, 0), part(k_rows, k_width), store, d.kv_encoding);
        EmitKvCacheStore(b, f.State(s, 1), part(v_rows, v_width), store, d.kv_encoding);
        if (!f.stream_needed) continue;
        auto mask = f.step.SubMask(s, cells, d.window, a, r);
        if (!mask) return std::unexpected(mask.error());
        b.SetOwner(static_cast<std::uint8_t>(s));
        const ir::TensorId keys = EmitKvCacheView(b, f.State(s, 0), d.kd, d.kv_heads, read, false);
        const ir::TensorId values =
            EmitKvCacheView(b, f.State(s, 1), d.vd, d.kv_heads, read, false);
        SegmentRows part_rows = seg;
        part_rows.first_row = seg.first_row + a;
        part_rows.rows = r;
        part_rows.past = seg.past + a;
        part_rows.outputs = 0;
        outputs.push_back(EmitSegmentAttention(
            b, EmitSegmentQueries(b, q, d.kd, d.heads, part_rows), keys, values, *mask, sinks,
            sub_params, d.vd, d.heads, r, d.explicit_scores));
        b.SetJoined();
      }
      continue;
    }
    if (!d.borrowed && !d.stateless && !d.shared) {
      const ir::TensorId store = f.step.StoreCells(s, cells);
      if (!k_rows.valid()) k_rows = b.Reshape(k, Shape({k_width, rows}));
      EmitKvCacheStore(b, f.State(s, 0), slice(k_rows, k_width), store, d.kv_encoding);
      if (!v_rows.valid()) v_rows = b.Reshape(v, Shape({v_width, rows}));
      EmitKvCacheStore(b, f.State(s, 1), slice(v_rows, v_width), store, d.kv_encoding);
    }
    if (!f.stream_needed) continue;
    const float scale = d.scale_scores ? d.scale : 1.0F;
    const ir::AttnParams attn_params{
        .scale = scale, .softcap = d.softcap, .sinks = d.sinks, .accumulate = ir::Accumulate::kF32};
    if (d.stateless) {
      const ir::TensorId seg_pos = f.step.SegmentPositions(s);
      b.SetOwner(static_cast<std::uint8_t>(s));
      const ir::TensorId queries = EmitSegmentQueries(b, q, d.kd, d.heads, seg);
      const ir::TensorId keys = EmitSegmentQueries(b, k, d.kd, d.kv_heads, seg);
      const ir::TensorId values = EmitSegmentQueries(b, v, d.vd, d.kv_heads, seg);
      const ir::TensorId mask =
          b.MaskBuild(seg_pos, seg_pos, seg.rows,
                      {.kind = d.window != 0 ? ir::MaskKind::kWindow : ir::MaskKind::kCausal,
                       .exact_rows = true,
                       .chunked = d.chunked_attention,
                       .window = d.window},
                      Encoding::kF16);
      outputs.push_back(EmitSegmentAttention(b, queries, keys, values, mask, sinks, attn_params,
                                             d.vd, d.heads, seg.rows, d.explicit_scores));
      b.SetJoined();
      continue;
    }
    const std::uint64_t read = f.step.ReadCells(s, cells);
    if (d.injected && std::uint64_t{seg.rows} + d.window > cells.capacity) {
      return std::unexpected(std::format("{} rows and a window of {} in a ring of {} cells",
                                         seg.rows, d.window, cells.capacity));
    }
    auto mask = f.step.Mask(s, cells, d.window, d.injected, false, d.chunked_attention);
    if (!mask) return std::unexpected(mask.error());
    b.SetOwner(static_cast<std::uint8_t>(s));
    // A chunked ring's segment reads its own chunk's cells (ReadFirst).
    const std::uint64_t first = f.step.ReadFirst(s, cells);
    const bool row_by_row = f.step.row_invariant() && seg.rows > 1 && !d.explicit_scores;
    // Q4_0 K/V: several query rows read them decoded to F16 (the F16
    // tensor-core and owner kernels, as llama.cpp's own selector does past
    // two rows); one row (decode, or a row-invariant verify's rows) reads
    // the blocks directly with the vector kernel (KVQ4, debugging round 2).
    const bool decode_f16 = d.kv_encoding == Encoding::kQ4_0 && seg.rows > 1 && !row_by_row;
    const ir::TensorId keys =
        EmitKvCacheView(b, f.State(s, 0), d.kd, d.kv_heads, read, false, first, decode_f16);
    const ir::TensorId values =
        EmitKvCacheView(b, f.State(s, 1), d.vd, d.kv_heads, read, false, first, decode_f16);
    if (row_by_row) {
      // D-092's exact verify: the attention kernel's column tiles and KV
      // split follow the query rows, so each row attends alone, as its
      // one-row decode step does: its query row and mask row over the same
      // cells (the runner keeps a row-invariant verify within one read
      // class, ModelRunner::Validate).
      const ir::TensorDesc md = Desc(b, *mask);
      for (std::uint32_t r = 0; r < seg.rows; ++r) {
        SegmentRows one = seg;
        one.first_row = seg.first_row + r;
        one.rows = 1;
        one.past = seg.past + r;
        one.outputs = 1;
        const format::Shape row_shape = Shape({md.ne(0), 1});
        const ir::TensorId row_mask =
            b.View(*mask, row_shape, ViewStrides(md.nb[0], md.nb[1], 0, row_shape),
                   std::uint64_t{r} * md.nb[1]);
        outputs.push_back(EmitSegmentAttention(b, EmitSegmentQueries(b, q, d.kd, d.heads, one),
                                               keys, values, row_mask, sinks, attn_params, d.vd,
                                               d.heads, 1, false));
      }
      b.SetJoined();
      continue;
    }
    const ir::TensorId queries = EmitSegmentQueries(b, q, d.kd, d.heads, seg);
    outputs.push_back(EmitSegmentAttention(b, queries, keys, values, *mask, sinks, attn_params,
                                           d.vd, d.heads, seg.rows, d.explicit_scores));
    b.SetJoined();
  }
  if (!f.stream_needed) return FragmentOut{.stream = x};
  ir::TensorId joined = JoinSegmentOutputs(b, outputs);
  if (d.kv_rotate) joined = EmitHadamardRows(b, f.step, joined, d.rot_v);
  if (d.output_gate) joined = EmitSigmoidOutputGate(b, joined, q_full, d.kd, d.vd, d.heads, rows);
  if (d.separate_output_gate) {
    const ir::TensorId gate = b.MatMul(w(kGate), normalized);
    joined = b.Mul(joined, b.Unary(gate, ir::UnaryFn::kSigmoid));
  }
  ir::TensorId projected = b.MatMul(w(kOutput), joined);
  if (d.output_bias) projected = b.Add(projected, w(kOutputBias));
  // conv.dynamic's side 1 of the attention's output.
  if (d.conv.enabled()) {
    projected = EmitDynamicConvSide(b, f.step.segments(), d.conv, projected, conv_coefficients,
                                    w(kConvBase), 1);
  }
  // Narrowed (the head's rows only follow): the projection's and the
  // residual's output rows, gathered after the product (the builders'
  // narrow_final: the last layer's FFN and the head at the outputs' width).
  const auto narrowed = [&](ir::TensorId t) {
    return f.narrow ? b.GetRows(t, f.step.OutputRows()) : t;
  };
  projected = narrowed(projected);
  if (d.parallel) {
    return FragmentOut{.stream = b.Add(projected, narrowed(x)),
                       .carry = f.carry_needed ? narrowed(normalized) : ir::TensorId{}};
  }
  if (!d.sandwich) return FragmentOut{.stream = b.Add(projected, narrowed(x))};
  const ir::TensorId post_norm =
      d.layer_norm ? b.LayerNorm(projected, d.post_eps) : b.RmsNorm(projected, d.post_eps);
  const ir::TensorId normed = b.Mul(post_norm, w(kPostNorm));
  return FragmentOut{.stream = b.Add(normed, narrowed(x))};
}

// An injected cache's injection (a block drafter's, DFlash2's: llama.cpp's
// dflash.cpp KV cache injection, vLLM's precompute_and_store_context_kv):
// K and V of the injection's rows (its embedding's input, the segments'
// last kept rows joined), K normed per head and rotated at the rows'
// positions, stored at their ring cells.
std::expected<FragmentOut, std::string> Inject(Fragment& f) {
  ir::Builder& b = f.b;
  const Dims d = DimsOf(f.instance);
  if (!d.injected) return std::unexpected("an injection into no injected cache");
  F32Parameters<kRoles.size()> parameters(f);
  const auto segments = f.step.segments();
  const ir::TensorId input = f.stream;
  const std::uint64_t injected = Desc(b, input).ne(1);
  const CellKey ring = CellsOf(f, 0);
  ir::TensorId positions = f.step.Positions();
  std::uint64_t total = 0;
  std::vector<std::uint64_t> kept(segments.size());
  for (std::size_t s = 0; s < segments.size(); ++s) {
    kept[s] = std::min<std::uint64_t>(segments[s].rows, ring.capacity);
    total += kept[s];
  }
  if (total != injected) return std::unexpected("an injected input of other rows than its ring's");
  if (total != f.step.rows()) {
    ir::TensorId joined{};
    for (std::size_t s = 0; s < segments.size(); ++s) {
      const SegmentRows& seg = segments[s];
      const ir::TensorId one =
          b.View(f.step.Positions(), Shape({kept[s]}), {4, 4 * kept[s], 4 * kept[s], 4 * kept[s]},
                 4 * (std::uint64_t{seg.first_row} + seg.rows - kept[s]));
      joined = joined.valid() ? b.Concat(joined, one, 0) : one;
    }
    positions = joined;
  }
  const ir::RopeParams rope = Rotation(f.instance, d);
  ir::TensorId k = b.Reshape(b.MatMul(f.Weight(kK), input), Shape({d.kd, d.kv_heads, injected}));
  k = EmitHeadNormRope(b, k, d.eps, d.qk_norm ? parameters.Norm(kKNorm) : ir::TensorId{}, positions,
                       {}, rope, d.qk_norm || d.qk_norm_unweighted, d.layer_norm);
  ir::TensorId v = b.MatMul(f.Weight(kV), input);
  if (d.value_scale != 1.0F) v = b.Scale(v, d.value_scale);
  if (d.kv_rotate) {
    k = EmitHadamardRows(b, f.step, k, d.rot_k);
    v = EmitHadamardRows(b, f.step, v, d.rot_v);
  }
  const ir::TensorId k_rows = b.Reshape(k, Shape({d.kd * d.kv_heads, injected}));
  std::uint64_t first = 0;
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b.SetOwner(static_cast<std::uint8_t>(s));
    const ir::TensorId cells = f.step.HostInput({.def = &CompressorKeptCellsInput()}, s, ring);
    for (const auto& [state, values, width] :
         {std::tuple{0U, k_rows, d.kd * d.kv_heads}, std::tuple{1U, v, d.vd * d.kv_heads}}) {
      const auto nb = b.tensor(values).nb;
      const format::Shape shape = Shape({width, kept[s]});
      EmitKvCacheStore(b, f.State(s, state),
                       b.View(values, shape, ViewStrides(nb[0], nb[1], 0, shape), first * nb[1]),
                       cells, d.kv_encoding);
    }
    b.SetJoined();
    first += kept[s];
  }
  return FragmentOut{.stream = input};
}

// ------------------------------------------------------------- reference

std::expected<void, std::string> Reference(RefIO& io) {
  const Instance& in = *io.instance;
  const Dims d = DimsOf(in);
  if (!d.stateless && d.kv_encoding != Encoding::kF16 && io.store_row == nullptr)
    return std::unexpected("quantized reference state requires the block row codec");
  const std::uint64_t width = d.width;
  const std::uint64_t rows = io.rows();
  const std::uint64_t axes = (d.rope_axes[1] != 0 || d.rope_axes[2] != 0) ? 3U : 1U;
  const bool explicit_stateless =
      d.stateless && (!io.carry.empty() || !io.side.empty() || !io.side_ids.empty() || d.bare ||
                      d.rope_axes[1] != 0 || d.rope_axes[2] != 0 || in.stage.context == 0);
  if (explicit_stateless) {
    if (rows == 0 || io.stream.size() != width * rows || io.carry.size() != rows * rows ||
        (io.side.size() != axes * rows && io.side_ids.size() != axes * rows)) {
      return std::unexpected(
          "stateless attention reference: stream, positions or mask of another shape");
    }
    if (!io.side.empty() && !std::ranges::all_of(io.side, [](double v) {
          return std::isfinite(v) && v == std::trunc(v) && v >= INT32_MIN && v <= INT32_MAX;
        })) {
      return std::unexpected("stateless attention reference: positions are not exact int32 values");
    }
  } else if (io.stream.size() != width * rows || io.state.size() != io.segments.size() ||
             io.state_cells.size() != (d.stateless ? 0U : 2U)) {
    return std::unexpected("attention reference: stream or state of another shape");
  }
  std::array<std::vector<float>, kRoles.size()> adjusted;
  if (in.params.Flag("norm_zero_centered")) {
    for (const auto role : {kNorm, kPostNorm, kQNorm, kKNorm, kHiddenNorm}) {
      if (d.bare && role == kNorm) continue;
      if (role < io.weights.size() && !io.weights.at(role).empty()) {
        adjusted[role] = io.weights.at(role);
        for (float& value : adjusted[role]) value += 1.0F;
      }
    }
  }
  const auto weight = [&](std::uint16_t role) -> std::span<const float> {
    if (role >= io.weights.size() || io.weights.at(role).empty()) return {};
    return adjusted[role].empty() ? io.weights.at(role) : adjusted[role];
  };
  std::span<const float> freqs{};
  if (d.longrope) {
    std::uint64_t max_seq_len = rows;
    for (const RefSegment& seg : io.segments) {
      max_seq_len = std::max<std::uint64_t>(max_seq_len, std::uint64_t{seg.past} + seg.rows);
    }
    if (!d.stateless) max_seq_len = io.state_cells[0];  // the context, as the emitted step
    const std::uint16_t freq_role = max_seq_len > d.yarn.context ? kRopeFreqsLong : kRopeFreqsShort;
    freqs = weight(freq_role);
  } else if (d.freqs) {
    freqs = weight(kRopeFreqs);
  }
  const std::span<const float> sinks = d.sinks ? weight(kSinks) : std::span<const float>{};
  std::vector<double> normalized;
  if (d.hidden_norm) {
    if (io.residual.empty() || io.residual.size() != width * rows) {
      return std::unexpected(
          "attention.dense hidden_norm reference: the token embedding residual is not wired");
    }
    std::vector<double> norm_tok = io.residual;
    (d.layer_norm ? LayerRows : RmsRows)(norm_tok, width, d.eps, weight(kNorm));
    std::vector<double> norm_hid = io.stream;
    (d.layer_norm ? LayerRows : RmsRows)(norm_hid, width, d.eps, weight(kHiddenNorm));
    normalized.resize(rows * 2 * width);
    for (std::uint64_t r = 0; r < rows; ++r) {
      std::copy_n(norm_tok.data() + (r * width), width, normalized.data() + (r * 2 * width));
      std::copy_n(norm_hid.data() + (r * width), width,
                  normalized.data() + (r * 2 * width) + width);
    }
  } else {
    normalized = io.stream;
    if (!d.bare) (d.layer_norm ? LayerRows : RmsRows)(normalized, width, d.eps, weight(kNorm));
  }
  std::vector<double> conv_coefficients;
  if (d.conv.enabled()) {
    conv_coefficients = DynamicConvCoefficients(d.conv, weight(kConvProj), normalized);
    normalized =
        DynamicConvSide(d.conv, io.segments, normalized, conv_coefficients, weight(kConvBase), 0);
  }
  const std::uint64_t qkv_in = d.hidden_norm ? (2 * width) : width;
  const std::uint64_t q_stride = d.output_gate ? (d.kd + d.vd) : d.kd;
  const std::uint64_t q_cols = d.heads * q_stride;
  const std::uint64_t k_cols = d.kv_heads * d.kd;
  const std::uint64_t v_cols = d.kv_heads * d.vd;
  std::vector<double> qg;
  std::vector<double> k;
  std::vector<double> v;
  if (d.qkv_fused) {
    const std::vector<double> qkv =
        Product(weight(kQkv), width, q_cols + k_cols + v_cols, normalized);
    qg.resize(rows * q_cols);
    k.resize(rows * k_cols);
    v.resize(rows * v_cols);
    for (std::uint64_t r = 0; r < rows; ++r) {
      const auto row_src =
          std::span(qkv).subspan(r * (q_cols + k_cols + v_cols), q_cols + k_cols + v_cols);
      std::copy_n(row_src.data(), q_cols, qg.data() + (r * q_cols));
      std::copy_n(row_src.data() + q_cols, k_cols, k.data() + (r * k_cols));
      std::copy_n(row_src.data() + q_cols + k_cols, v_cols, v.data() + (r * v_cols));
    }
  } else {
    qg = Product(weight(kQ), qkv_in, q_cols, normalized);
    if (!d.borrowed && !d.shared) {
      k = Product(weight(kK), qkv_in, k_cols, normalized);
      const std::uint64_t v_proj_cols = d.padded_v ? k_cols : v_cols;
      v = d.kv_tie ? k : Product(weight(kV), qkv_in, v_proj_cols, normalized);
    }
  }
  const auto bias = [&](std::vector<double>& values, std::uint16_t role) {
    const auto bs = d.qkv_bias ? weight(role) : std::span<const float>{};
    if (bs.empty()) return;
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] += bs[i % bs.size()];
    }
  };
  if (!d.qkv_fused) bias(qg, kQBias);
  std::vector<double> q;
  if (d.output_gate) {
    q.resize(rows * d.heads * d.kd);
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t h = 0; h < d.heads; ++h) {
        for (std::uint64_t i = 0; i < d.kd; ++i) {
          q[(((r * d.heads) + h) * d.kd) + i] = qg[(r * d.heads * q_stride) + (h * q_stride) + i];
        }
      }
    }
  } else {
    q = qg;
  }
  if (!d.borrowed && !d.shared) {
    if (!d.qkv_fused) {
      bias(k, kKBias);
      bias(v, kVBias);
    }
    if (d.padded_v) {
      std::vector<double> sliced(rows * v_cols);
      for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t h = 0; h < d.kv_heads; ++h) {
          for (std::uint64_t i = 0; i < d.vd; ++i) {
            sliced[(((r * d.kv_heads) + h) * d.vd) + i] =
                v[(r * d.kv_heads * d.kd) + (h * d.kd) + i];
          }
        }
      }
      v = std::move(sliced);
    }
    if (d.value_scale != 1.0F) {
      for (double& val : v) val *= static_cast<double>(d.value_scale);
    }
    if (d.v_norm) (d.layer_norm ? LayerRows : RmsRows)(v, d.vd, d.eps, {});
  }
  if (d.qk_norm || d.qk_norm_unweighted) {
    const auto qw = d.qk_norm ? weight(kQNorm) : std::span<const float>{};
    const auto kw = d.qk_norm ? weight(kKNorm) : std::span<const float>{};
    (d.layer_norm ? LayerRows : RmsRows)(q, d.kd, d.eps, qw);
    if (!d.borrowed && !d.shared) (d.layer_norm ? LayerRows : RmsRows)(k, d.kd, d.eps, kw);
  }
  const ir::RopeParams rope = Rotation(in, d);
  std::vector<double> attended(rows * d.heads * d.vd, 0.0);
  if (explicit_stateless) {
    const std::uint64_t group = d.heads / d.kv_heads;
    const auto pos_at = [&](std::uint64_t index) -> std::int64_t {
      return !io.side.empty() ? static_cast<std::int64_t>(io.side[index]) : io.side_ids[index];
    };
    const auto rotate_stateless = [&](std::vector<double>& values, std::uint64_t head_count) {
      if (d.rope_dims == 0) return;
      for (std::uint64_t r = 0; r < rows; ++r) {
        std::uint64_t offset = 0;
        for (std::size_t axis = 0; axis < d.rope_axes.size(); ++axis) {
          const std::uint64_t axis_dims = d.rope_axes[axis];
          if (axis_dims == 0) continue;
          const std::int64_t pos = pos_at(r + rows * axis);
          ir::RopeParams rp = rope;
          rp.dims = static_cast<std::uint32_t>(axis_dims);
          rp.offset = static_cast<std::uint32_t>(offset);
          const auto axis_freqs =
              freqs.empty() ? std::span<const float>{} : freqs.subspan(offset / 2, axis_dims / 2);
          RotateHeads(std::span(values).subspan(r * head_count * d.kd, head_count * d.kd),
                      head_count, d.kd, rp, pos, axis_freqs);
          offset += axis_dims;
        }
      }
    };
    rotate_stateless(q, d.heads);
    rotate_stateless(k, d.kv_heads);
    if (!d.scale_scores && d.scale != 1.0F) {
      for (double& val : q) val *= static_cast<double>(d.scale);
    }
    const double score_mult = d.scale_scores ? static_cast<double>(d.scale) : 1.0;
    std::vector<double> score(rows);
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t h = 0; h < d.heads; ++h) {
        const std::uint64_t kh = h / group;
        const double* qh = &q[(r * d.heads + h) * d.kd];
        const double sink_logit = (d.sinks && !sinks.empty())
                                      ? static_cast<double>(sinks[h])
                                      : -std::numeric_limits<double>::infinity();
        double top = sink_logit;
        for (std::uint64_t c = 0; c < rows; ++c) {
          const double mask = io.carry[(r * rows) + c];
          if (std::isinf(mask) && mask < 0.0) {
            score[c] = -std::numeric_limits<double>::infinity();
            continue;
          }
          double dot = 0.0;
          for (std::uint64_t j = 0; j < d.kd; ++j) {
            dot += qh[j] * score_mult * k[(c * d.kv_heads + kh) * d.kd + j];
          }
          if (d.softcap > 0.0F) dot = d.softcap * std::tanh(dot / d.softcap);
          dot += mask;
          score[c] = dot;
          top = std::max(top, dot);
        }
        double sum = (d.sinks && !sinks.empty()) ? std::exp(sink_logit - top) : 0.0;
        for (double& sc : score) {
          sc = std::isinf(sc) ? 0.0 : std::exp(sc - top);
          sum += sc;
        }
        double* out = &attended[(r * d.heads + h) * d.vd];
        if (sum == 0.0) continue;
        for (std::uint64_t c = 0; c < rows; ++c) {
          if (score[c] == 0.0) continue;
          const double pc = score[c] / sum;
          for (std::uint64_t j = 0; j < d.vd; ++j) {
            out[j] += pc * v[(c * d.kv_heads + kh) * d.vd + j];
          }
        }
      }
    }
    if (d.output_gate) ApplySigmoidOutputGateRef(attended, qg, rows, d.heads, d.kd, d.vd);
    if (d.separate_output_gate) {
      const std::vector<double> gate = Product(weight(kGate), width, d.heads * d.vd, normalized);
      for (std::size_t i = 0; i < attended.size(); ++i) {
        attended[i] *= 1.0 / (1.0 + std::exp(-gate[i]));
      }
    }
    std::vector<double> projected = Product(weight(kOutput), d.heads * d.vd, width, attended);
    if (d.output_bias) {
      const auto ob = weight(kOutputBias);
      for (std::size_t i = 0; i < projected.size(); ++i) {
        projected[i] += ob[i % width];
      }
    }
    if (d.bare) {
      io.stream = std::move(projected);
      return {};
    }
    if (d.parallel) {
      io.carry = normalized;
    }
    if (d.sandwich)
      (d.layer_norm ? LayerRows : RmsRows)(projected, width, d.post_eps, weight(kPostNorm));
    for (std::size_t i = 0; i < projected.size(); ++i) io.stream[i] += projected[i];
    return {};
  }
  const auto apply_temp_tuning_row = [&](std::uint64_t r, std::int64_t pos) {
    if (!d.attn_temp_tuning || d.rope_dims != 0 || !(d.attn_temp_floor_scale > 0.0F) ||
        !(d.attn_temp_scale > 0.0F)) {
      return;
    }
    const double bucket =
        std::floor((static_cast<double>(pos) + 1.0) / static_cast<double>(d.attn_temp_floor_scale));
    const double temp_scale = static_cast<double>(
        static_cast<float>(std::log(bucket + 1.0) * static_cast<double>(d.attn_temp_scale) + 1.0));
    auto row_q = std::span(q).subspan(r * d.heads * d.kd, d.heads * d.kd);
    for (double& val : row_q) val *= temp_scale;
  };
  std::uint64_t first = 0;
  for (std::size_t s = 0; s < io.segments.size(); ++s) {
    const RefSegment& seg = io.segments[s];
    std::span<const float> seg_freqs = freqs;
    if (d.longrope) {
      const bool use_long = d.stateless ? std::uint64_t{seg.past} + seg.rows > d.yarn.context
                                        : io.state_cells[0] > d.yarn.context;
      seg_freqs = weight(use_long ? kRopeFreqsLong : kRopeFreqsShort);
    }
    if (d.stateless) {
      for (std::uint64_t i = 0; i < seg.rows; ++i) {
        const std::uint64_t r = first + i;
        const auto pos = static_cast<std::int64_t>(seg.past + i);
        if (d.rope_dims > 0) {
          RotateHeads(std::span(q).subspan(r * d.heads * d.kd, d.heads * d.kd), d.heads, d.kd, rope,
                      pos, seg_freqs);
          RotateHeads(std::span(k).subspan(r * d.kv_heads * d.kd, d.kv_heads * d.kd), d.kv_heads,
                      d.kd, rope, pos, seg_freqs);
        }
        apply_temp_tuning_row(r, pos);
      }
      const auto seg_k = std::span<const double>(k).subspan(first * d.kv_heads * d.kd,
                                                            seg.rows * d.kv_heads * d.kd);
      const auto seg_v = std::span<const double>(v).subspan(first * d.kv_heads * d.vd,
                                                            seg.rows * d.kv_heads * d.vd);
      std::vector<std::uint8_t> visible(seg.rows);
      for (std::uint64_t i = 0; i < seg.rows; ++i) {
        const std::uint64_t r = first + i;
        const auto p_pos = static_cast<std::uint64_t>(seg.past + i);
        for (std::uint64_t c = 0; c < seg.rows; ++c) {
          const auto c_pos = static_cast<std::uint64_t>(seg.past + c);
          const bool in_win =
              d.window == 0 ||
              (d.chunked_attention ? (p_pos / d.window) == (c_pos / d.window) : (i - c) < d.window);
          visible[c] = c <= i && in_win ? 1U : 0U;
        }
        AttendCacheRow(std::span(q).subspan(r * d.heads * d.kd, d.heads * d.kd), seg_k, seg_v,
                       seg.rows, visible, d.heads, d.kv_heads, d.kd, d.vd,
                       !d.scale_scores ? static_cast<double>(d.scale) : 1.0,
                       d.scale_scores ? static_cast<double>(d.scale) : 1.0,
                       static_cast<double>(d.softcap), sinks,
                       std::span(attended).subspan(r * d.heads * d.vd, d.heads * d.vd));
      }
      first += seg.rows;
      continue;
    }
    auto& kc = io.state[s].at(0);
    auto& vc = io.state[s].at(1);
    const std::uint64_t capacity = io.state_cells[0];
    const bool ring = d.window != 0;
    if (d.injected && seg.rows + std::uint64_t{d.window} > capacity) {
      return std::unexpected("attention reference: an injected ring too small for its block");
    }
    // RingW: a plain window ring stores, then attends, a sub-segment at a
    // time once a segment's rows pass its slack and its read wraps
    // (model::RingSubRows), as Emit does.
    const std::uint32_t ring_sub =
        ring && !d.chunked_attention && !d.borrowed && !d.shared && !d.injected
            ? model::RingSubRows(capacity, d.window)
            : 0U;
    const std::uint64_t part_rows =
        ring_sub != 0 && seg.rows > ring_sub && seg.read_cells > capacity ? std::uint64_t{ring_sub}
                                                                          : std::uint64_t{seg.rows};
    for (std::uint64_t part = 0; part < seg.rows; part += part_rows) {
      const std::uint64_t part_end = std::min<std::uint64_t>(seg.rows, part + part_rows);
      // The positions the cells hold through: the step's rows stored, or
      // (borrowed) the positions before them.
      const std::uint64_t end = std::uint64_t{seg.past} + (d.borrowed ? 0 : part_end);
      // The model sees every position of a row's window; a ring that would
      // overwrite one before the row attends cannot hold the step.
      if (!d.borrowed && ring && end > capacity &&
          (part_end - part) + std::uint64_t{d.window} > capacity + 1) {
        return std::unexpected("attention reference: a ring too small for the rows and window");
      }
      // Rotate, then store every row before any row attends (the step's
      // stores precede its attention).
      for (std::uint64_t i = part; i < part_end; ++i) {
        const std::uint64_t r = first + i;
        const auto pos = static_cast<std::int64_t>(seg.past + i);
        if (d.rope_dims > 0) {
          RotateHeads(std::span(q).subspan(r * d.heads * d.kd, d.heads * d.kd), d.heads, d.kd, rope,
                      pos, seg_freqs);
        }
        apply_temp_tuning_row(r, pos);
        if (d.kv_rotate) {
          HadamardRowsRef(std::span(q).subspan(r * d.heads * d.kd, d.heads * d.kd), d.rot_k);
        }
        if (d.borrowed || d.shared) continue;
        if (d.rope_dims > 0) {
          RotateHeads(std::span(k).subspan(r * d.kv_heads * d.kd, d.kv_heads * d.kd), d.kv_heads,
                      d.kd, rope, pos, seg_freqs);
        }
        if (d.kv_rotate) {
          HadamardRowsRef(std::span(k).subspan(r * d.kv_heads * d.kd, d.kv_heads * d.kd), d.rot_k);
          HadamardRowsRef(std::span(v).subspan(r * d.kv_heads * d.vd, d.kv_heads * d.vd), d.rot_v);
        }
        const std::uint64_t cell = ring ? (seg.past + i) % capacity : seg.past + i;
        if (cell >= capacity) return std::unexpected("attention reference: a row past the cache");
        if (auto stored =
                StoreKvCacheRow(kc, cell, k, r, d.kv_heads, d.kd, d.kv_encoding, io.store_row);
            !stored) {
          return stored;
        }
        if (auto stored =
                StoreKvCacheRow(vc, cell, v, r, d.kv_heads, d.vd, d.kv_encoding, io.store_row);
            !stored) {
          return stored;
        }
      }
      // An injected cache is read whole (StepContext::ReadCells).
      const std::uint64_t read =
          d.injected ? capacity : std::min<std::uint64_t>(capacity, seg.read_cells);
      std::vector<std::uint8_t> visible(read);
      for (std::uint64_t i = part; i < part_end; ++i) {
        const std::uint64_t r = first + i;
        const auto p = static_cast<std::int64_t>(seg.past + i);
        for (std::uint64_t c = 0; c < read; ++c) {
          std::int64_t held = -1;
          if (c < end) {
            held = ring ? static_cast<std::int64_t>(c + (((end - 1 - c) / capacity) * capacity))
                        : static_cast<std::int64_t>(c);
          }
          const bool in_win =
              d.window == 0 ||
              (d.chunked_attention
                   ? (held >= 0 && (static_cast<std::uint64_t>(p) / d.window) ==
                                       (static_cast<std::uint64_t>(held) / d.window))
                   : (p - held < d.window));
          // An injected cache's rows see every later row of their block too,
          // and nothing past it: held < end (past + rows), by construction of
          // these arithmetic held positions (c < end above); the device mask
          // bounds it explicitly (engine/step_inputs.cc).
          visible[c] =
              held >= 0 &&
                      (held <= p ? in_win : d.injected && held < static_cast<std::int64_t>(end))
                  ? 1U
                  : 0U;
        }
        AttendCacheRow(
            std::span(q).subspan(r * d.heads * d.kd, d.heads * d.kd), kc, vc, read, visible,
            d.heads, d.kv_heads, d.kd, d.vd, !d.scale_scores ? static_cast<double>(d.scale) : 1.0,
            d.scale_scores ? static_cast<double>(d.scale) : 1.0, static_cast<double>(d.softcap),
            sinks, std::span(attended).subspan(r * d.heads * d.vd, d.heads * d.vd));
        if (d.kv_rotate) {
          HadamardRowsRef(std::span(attended).subspan(r * d.heads * d.vd, d.heads * d.vd), d.rot_v);
        }
      }
    }
    first += seg.rows;
  }
  if (d.output_gate) ApplySigmoidOutputGateRef(attended, qg, rows, d.heads, d.kd, d.vd);
  if (d.separate_output_gate) {
    const std::vector<double> gate = Product(weight(kGate), width, d.heads * d.vd, normalized);
    for (std::size_t i = 0; i < attended.size(); ++i) {
      attended[i] *= 1.0 / (1.0 + std::exp(-gate[i]));
    }
  }
  std::vector<double> projected = Product(weight(kOutput), d.heads * d.vd, width, attended);
  if (d.output_bias) {
    const auto ob = weight(kOutputBias);
    for (std::size_t i = 0; i < projected.size(); ++i) {
      projected[i] += ob[i % width];
    }
  }
  if (d.conv.enabled()) {
    projected =
        DynamicConvSide(d.conv, io.segments, projected, conv_coefficients, weight(kConvBase), 1);
  }
  if (d.parallel) {
    io.carry = normalized;
  }
  if (d.sandwich)
    (d.layer_norm ? LayerRows : RmsRows)(projected, width, d.post_eps, weight(kPostNorm));
  for (std::size_t i = 0; i < projected.size(); ++i) io.stream[i] += projected[i];
  return {};
}

std::expected<SpatialShape, std::string> DenseSpatialShape(const Instance& instance,
                                                           SpatialShape shape,
                                                           std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  const auto axes =
      (instance.params.Int("rope_axis1") != 0 || instance.params.Int("rope_axis2") != 0) ? 3U : 1U;
  // Several images (an image batch): each image's rows attend among
  // themselves; positions are every image's rows', image after image.
  std::uint64_t position_rows = 0;
  if (!instance.params.Flag("stateless") || !instance.def->shapes(instance) || shape.width != 1 ||
      shape.images == 0 || shape.channels != instance.stage.width || !auxiliary ||
      __builtin_mul_overflow(shape.height, shape.images, &position_rows) ||
      *auxiliary != SpatialShape{position_rows, axes, 1, 1} ||
      !SpatialElements({shape.height, shape.height,
                        static_cast<std::uint64_t>(instance.params.Int("heads")), shape.images}))
    return std::unexpected("spatial attention input or position geometry differs");
  return shape;
}

std::uint64_t DenseSpatialTemporaries(const Instance& instance, SpatialShape shape) {
  return shape.height * shape.height * static_cast<std::uint64_t>(instance.params.Int("heads")) *
             shape.images +
         6ULL * *SpatialElements(shape);
}
SpatialShape DenseSpatialCarry(SpatialShape shape) {
  return {shape.height, shape.height, 1, shape.images};
}
bool DenseSpatialStateless(const spec::ComponentRef& ref) {
  return std::ranges::any_of(ref.params, [](const spec::Param& p) {
    return p.name == "stateless" && std::holds_alternative<bool>(p.value) &&
           std::get<bool>(p.value);
  });
}
// Several images attend image by image: each image's positions (its rows
// of every axis) and its mask plane.
std::expected<void, std::string> DenseSpatialReference(SpatialRefIO& io) {
  const auto images = io.shape.images;
  if (images <= 1) return RunSpatialStreamReference<>(io);
  const auto joint = io.shape.height;
  if (!io.auxiliary_shape || io.auxiliary_shape->height == 0 ||
      io.auxiliary.size() != joint * images * io.auxiliary_shape->height)
    return std::unexpected("stateless attention reference: positions of another shape");
  // Positions [images · joint, axes] as planes [joint, axes, 1, images].
  const auto axes = io.auxiliary_shape->height;
  std::vector<double> planar(io.auxiliary.size());
  for (std::uint64_t n = 0; n < images; ++n)
    for (std::uint64_t a = 0; a < axes; ++a)
      for (std::uint64_t r = 0; r < joint; ++r)
        planar[r + joint * (a + axes * n)] = io.auxiliary[n * joint + r + joint * images * a];
  SpatialRefIO planes{.instance = io.instance,
                      .shape = io.shape,
                      .input = io.input,
                      .kernel = io.kernel,
                      .bias = io.bias,
                      .auxiliary = planar,
                      .auxiliary_shape = SpatialShape{joint, axes, 1, images},
                      .carry = io.carry,
                      .carry_shape = io.carry_shape,
                      .weights = io.weights};
  auto ran =
      RunPerImageReference(planes, [](SpatialRefIO& one) -> std::expected<void, std::string> {
        return RunSpatialStreamReference<>(one);
      });
  if (!ran) return ran;
  io.output = std::move(planes.output);
  return {};
}
const SpatialOps kAttentionDenseSpatial{
    .infer_shape = DenseSpatialShape,
    .emit = EmitSpatialStream<SpatialStreamLayout::kChannelRows>,
    .reference = DenseSpatialReference,
    .max_nodes = 64,
    .temporary_values = DenseSpatialTemporaries,
    .auxiliary_encoding = format::Encoding::kI32,
    .needs_carry = true,
    .carry_shape = DenseSpatialCarry,
    .stateless_ref = DenseSpatialStateless};

// A chunked ring's read of a segment (StepContext::ReadCells, ChunkReadOf):
// 1 where it reads its cells whole (rows crossing into the next chunk),
// else its chunk's parity and aligned cells, so steps whose chunk reads
// differ never share a plan; the next past where that changes.
model::ShapeParameterFact ChunkReadParameter(std::uint32_t rows, std::uint32_t past,
                                             std::uint32_t window, std::uint32_t align) {
  const std::uint64_t w = window;
  if (rows == 0 || rows > w || align == 0) return {.value = 1};
  const std::uint64_t chunk = past / w;
  const std::uint64_t start = chunk * w;
  const std::uint64_t end = std::uint64_t{past} + rows;
  // Crossing until the rows start in the next chunk.
  if (end > start + w) return {.value = 1, .next = start + w};
  // Chunk 0 reads the step's read cells, as any ring does.
  if (chunk == 0) return {.value = 0, .next = w - rows + 1};
  const std::uint64_t aligned = (end - start + align - 1) / align * align;
  return {.value = (aligned << 2U) | ((chunk % 2) << 1U),
          .next = std::min(start + aligned - rows + 1, start + w - rows + 1)};
}

// ShapeParameters' geometry (ComponentDef::shape_geometry): word 0 its flags
// (chunked reads, longrope, temperature buckets), 1 the chunk window, 2 the
// longrope switch context, 3 the temperature floor scale's F32 bits.
constexpr std::uint64_t kShapeChunked = 1, kShapeLongrope = 2, kShapeTemperature = 4;

ShapeGeometry ShapeGeometryOf(const Instance& instance) {
  const Dims d = DimsOf(instance);
  ShapeGeometry g{};
  if (d.chunked_attention && d.window != 0 && !d.stateless && !d.injected && !d.borrowed)
    g[0] |= kShapeChunked;
  if (d.longrope && d.stateless) g[0] |= kShapeLongrope;  // a stateful table follows the context
  if (d.attn_temp_tuning && d.rope_dims == 0 && d.attn_temp_floor_scale > 0.0F &&
      d.attn_temp_scale > 0.0F)
    g[0] |= kShapeTemperature;
  g[1] = d.window;
  g[2] = d.yarn.context;
  g[3] = std::bit_cast<std::uint32_t>(d.attn_temp_floor_scale);
  return g;
}

void ShapeParameters(const ShapeGeometry& g, std::uint32_t rows, std::uint32_t past,
                     std::uint32_t read_align, model::ShapeParameterSink& out) {
  if ((g[0] & kShapeChunked) != 0)
    out.push_back(ChunkReadParameter(rows, past, static_cast<std::uint32_t>(g[1]), read_align));
  if ((g[0] & kShapeLongrope) != 0) {
    const std::uint64_t context = g[2];
    const bool use_long = (std::uint64_t{past} + rows > context);
    std::optional<std::uint64_t> next;
    if (!use_long) {
      if (rows == 0) {
        next = context + 1ULL;
      } else if (context >= std::uint64_t{rows} - 1) {
        next = context - rows + 1ULL;
      }
    }
    out.push_back(model::ShapeParameterFact{.value = use_long ? 1ULL : 0ULL, .next = next});
  }
  if ((g[0] & kShapeTemperature) != 0) {
    if (rows == 0) {
      out.push_back(model::ShapeParameterFact{.value = 0});
    } else {
      const double s = static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(g[3])));
      const auto bucket_at = [&](std::uint64_t p) -> std::uint64_t {
        return static_cast<std::uint64_t>(
            std::max(0.0, std::floor((static_cast<double>(p) + 1.0) / s)));
      };
      const std::uint64_t b_first = bucket_at(past);
      const std::uint64_t b_last = bucket_at(std::uint64_t{past} + rows - 1);
      if (b_first == b_last) {
        std::optional<std::uint64_t> next;
        const double raw_p = std::ceil(static_cast<double>(b_first + 1) * s) - 1.0;
        if (raw_p < static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
          std::uint64_t p_change = std::max<std::uint64_t>(
              std::uint64_t{past} + rows, static_cast<std::uint64_t>(std::max(0.0, raw_p)));
          while (p_change > std::uint64_t{past} + rows && bucket_at(p_change - 1) > b_first) {
            --p_change;
          }
          while (bucket_at(p_change) <= b_first) {
            ++p_change;
          }
          next = p_change - (rows - 1);
        }
        out.push_back(model::ShapeParameterFact{.value = b_first << 1U, .next = next});
      } else {
        out.push_back(model::ShapeParameterFact{.value = (std::uint64_t{past} << 1U) | 1ULL,
                                                .next = std::uint64_t{past} + 1ULL});
      }
    }
  }
}

}  // namespace

const ComponentDef& AttentionDense() {
  static constexpr std::array kNumericalProductRoles{std::string_view{"q"}, std::string_view{"k"},
                                                     std::string_view{"v"}, std::string_view{"qkv"},
                                                     std::string_view{"output"}};
  static constexpr std::array kStatelessNumerical{
      NumericalCondition{.parameter = "stateless", .flag = true}};
  static constexpr std::array<std::string_view, 4> kI16ProductRoles{"q", "k", "v", "output"};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.block32_q8",
                    .change = ir::NumericalChange::kQ8VectorReduction,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kBlockWeightEncodings},
      NumericalSite{.semantic = "product.mxfp8_input",
                    .change = ir::NumericalChange::kMxfp8ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kPreparedWeightEncodings},
      NumericalSite{.semantic = "product.bf16_input_and_result",
                    .change = ir::NumericalChange::kBf16ProductInputAndResult,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kFloatEncodings,
                    .when = kStatelessNumerical},
      NumericalSite{.semantic = "attention.stateless_bf16_intermediates",
                    .change = ir::NumericalChange::kBf16AttentionIntermediates,
                    .anchors = numerics::kAttentionAnchors,
                    .encodings = numerics::kFloatEncodings,
                    .when = kStatelessNumerical},
      NumericalSite{.semantic = "product.block32_i16",
                    .change = ir::NumericalChange::kBlock32I16ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kI16ProductRoles,
                    .encodings = numerics::kI16WeightEncodings},
  };
  static const ComponentDef def{
      .kind = "attention.dense",
      .version = 1,
      .narrows = true,
      .params = kParams,
      .roles = kRoles,
      .numerical = kNumericalSites,
      .shapes = Shapes,
      .state = State,
      .max_state_tensors = 2,

      .batching = nullptr,
      .splits = kSplits,

      .masks = Masks,
      .spatial = &kAttentionDenseSpatial,
      .emit = Emit,
      .reference = Reference,
      .inject = Inject,
      .shape_parameters = ShapeParameters,
      .shape_geometry = ShapeGeometryOf,
      .shape_parameter_intervals = true,
  };
  return def;
}

const ComponentDef& AttentionBorrowed() {
  static constexpr std::array kNumericalProductRoles{std::string_view{"q"}, std::string_view{"k"},
                                                     std::string_view{"v"},
                                                     std::string_view{"output"}};
  static constexpr std::array<std::string_view, 4> kI16ProductRoles{"q", "k", "v", "output"};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.block32_q8",
                    .change = ir::NumericalChange::kQ8VectorReduction,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kBlockWeightEncodings},
      NumericalSite{.semantic = "product.mxfp8_input",
                    .change = ir::NumericalChange::kMxfp8ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kPreparedWeightEncodings},
      NumericalSite{.semantic = "product.block32_i16",
                    .change = ir::NumericalChange::kBlock32I16ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kI16ProductRoles,
                    .encodings = numerics::kI16WeightEncodings},
  };
  static const ComponentDef def{
      .kind = "attention.borrowed",
      .version = 1,
      .narrows = true,
      .params = kBorrowedParams,
      .roles = kRoles,
      .numerical = kNumericalSites,
      .shapes = Shapes,
      .state = State,
      .max_state_tensors = 2,

      .batching = nullptr,
      .splits = kSplits,

      .masks = Masks,
      .emit = Emit,
      .reference = Reference,
      .shape_parameters = ShapeParameters,
      .shape_geometry = ShapeGeometryOf,
      .shape_parameter_intervals = true,
  };
  return def;
}

}  // namespace llmp::components::defs
