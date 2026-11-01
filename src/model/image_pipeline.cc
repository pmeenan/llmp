// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/image_pipeline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/artifact.h"

namespace llmp::model {
namespace {

std::unexpected<std::string> Refused(std::string why) { return std::unexpected(std::move(why)); }

std::vector<std::uint64_t> Shape(std::initializer_list<std::uint64_t> dims) { return dims; }

// A pattern with its "{layer}" (once, if any) replaced by `index`.
std::string Named(std::string_view pattern, std::uint32_t index) {
  constexpr std::string_view kField = "{layer}";
  const auto at = pattern.find(kField);
  if (at == std::string_view::npos) return std::string(pattern);
  return std::string(pattern.substr(0, at)) + std::to_string(index) +
         std::string(pattern.substr(at + kField.size()));
}
std::string Joined(std::string_view prefix, std::string_view suffix) {
  return std::string(prefix) + std::string(suffix);
}

std::uint32_t Crc32(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b = {}) {
  static const auto table = [] {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();
  std::uint32_t crc = 0xFFFFFFFFU;
  for (std::uint8_t byte : a) {
    crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8);
  }
  for (std::uint8_t byte : b) {
    crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8);
  }
  return ~crc;
}

void WriteUint32Be(std::vector<std::uint8_t>& buf, std::uint32_t val) {
  buf.push_back(static_cast<std::uint8_t>((val >> 24) & 0xFF));
  buf.push_back(static_cast<std::uint8_t>((val >> 16) & 0xFF));
  buf.push_back(static_cast<std::uint8_t>((val >> 8) & 0xFF));
  buf.push_back(static_cast<std::uint8_t>(val & 0xFF));
}

void WriteChunk(std::vector<std::uint8_t>& out, std::string_view type,
                std::span<const std::uint8_t> data) {
  WriteUint32Be(out, static_cast<std::uint32_t>(data.size()));
  const auto type_span = std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(type.data()), type.size());
  out.insert(out.end(), type_span.begin(), type_span.end());
  out.insert(out.end(), data.begin(), data.end());
  const std::uint32_t crc = Crc32(type_span, data);
  WriteUint32Be(out, crc);
}

void UpdateAdler32(std::uint32_t& s1, std::uint32_t& s2, std::span<const std::uint8_t> data) {
  std::size_t i = 0;
  while (i < data.size()) {
    const std::size_t batch = std::min<std::size_t>(data.size() - i, 5552);
    for (std::size_t end = i + batch; i < end; ++i) {
      s1 += data[i];
      s2 += s1;
    }
    s1 %= 65521;
    s2 %= 65521;
  }
}

// The decoder's tensors and steps, built together.
class VaeBuilder {
 public:
  VaeBuilder(const ImageVaeProfile& p, const ImageVaeNames& n) : p_(p), n_(n) {}

  std::int32_t Tensor(std::string name, std::vector<std::uint64_t> shape) {
    tensors_.push_back({.name = std::move(name), .dtype = "F32", .shape = std::move(shape)});
    return static_cast<std::int32_t>(tensors_.size() - 1);
  }
  void Step(VaeStep step) { steps_.push_back(step); }

  void Conv(std::string_view prefix, std::uint8_t in, std::uint8_t out, std::uint32_t cin,
            std::uint32_t cout, std::uint32_t kernel, std::uint32_t h, std::uint32_t w) {
    const std::int32_t weight =
        Tensor(Joined(prefix, n_.weight), Shape({cout, cin, kernel, kernel}));
    const std::int32_t bias = Tensor(Joined(prefix, n_.bias), Shape({cout}));
    Step({.kind = kernel == 3 ? VaeStep::Kind::kConv3x3 : VaeStep::Kind::kConv1x1,
          .in = in,
          .out = out,
          .in_channels = cin,
          .out_channels = cout,
          .height = h,
          .width = w,
          .weight = weight,
          .bias = bias});
  }

  void NormSilu(std::string_view gamma, std::uint8_t in, std::uint8_t out, std::uint32_t c,
                std::uint32_t h, std::uint32_t w) {
    const std::int32_t g = Tensor(std::string(gamma), Shape({c, 1, 1, 1}));
    Step({.kind = VaeStep::Kind::kNormSilu,
          .in = in,
          .out = out,
          .in_channels = c,
          .out_channels = c,
          .height = h,
          .width = w,
          .weight = g});
  }

  // QwenImage21ResidualBlock on x, in place.
  void Residual(std::string_view prefix, std::uint32_t cin, std::uint32_t cout, std::uint32_t h,
                std::uint32_t w) {
    std::uint8_t shortcut = kVaeX;
    if (cin != cout) {
      Conv(Joined(prefix, n_.shortcut), kVaeX, kVaeS, cin, cout, 1, h, w);
      shortcut = kVaeS;
    }
    NormSilu(Joined(prefix, n_.norm1), kVaeX, kVaeH, cin, h, w);
    Conv(Joined(prefix, n_.conv1), kVaeH, kVaeT, cin, cout, 3, h, w);
    NormSilu(Joined(prefix, n_.norm2), kVaeT, kVaeH, cout, h, w);
    // NOLINTNEXTLINE(readability-suspicious-call-argument): buffers, then channels
    Conv(Joined(prefix, n_.conv2), kVaeH, kVaeT, cout, cout, 3, h, w);
    Step({.kind = VaeStep::Kind::kAdd,
          .in = kVaeT,
          .out = kVaeX,
          .aux = shortcut,
          .in_channels = cout,
          .out_channels = cout,
          .height = h,
          .width = w});
  }

  // QwenImage21AttentionBlock on x, in place.
  void Attention(std::string_view prefix, std::uint32_t c, std::uint32_t h, std::uint32_t w) {
    const std::int32_t g = Tensor(Joined(prefix, n_.attention_norm), Shape({c, 1, 1}));
    Step({.kind = VaeStep::Kind::kNorm,
          .in = kVaeX,
          .out = kVaeH,
          .in_channels = c,
          .out_channels = c,
          .height = h,
          .width = w,
          .weight = g});
    Conv(Joined(prefix, n_.attention_qkv), kVaeH, kVaeQ, c, 3 * c, 1, h, w);
    Step({.kind = VaeStep::Kind::kAttention,
          .in = kVaeQ,
          .out = kVaeH,
          .in_channels = c,
          .out_channels = c,
          .height = h,
          .width = w});
    Conv(Joined(prefix, n_.attention_proj), kVaeH, kVaeT, c, c, 1, h, w);
    Step({.kind = VaeStep::Kind::kAdd,
          .in = kVaeT,
          .out = kVaeX,
          .aux = kVaeX,
          .in_channels = c,
          .out_channels = c,
          .height = h,
          .width = w});
  }

  void Build(std::uint32_t height, std::uint32_t width) {
    const std::uint32_t z = p_.z_dim;
    Conv(n_.post_quant_conv, kVaeX, kVaeH, z, z, 1, height, width);
    // dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
    std::vector<std::uint32_t> dims = {p_.base * p_.dim_mult.back()};
    for (unsigned int it : std::views::reverse(p_.dim_mult)) {
      dims.push_back(p_.base * it);
    }
    std::uint32_t h = height;
    std::uint32_t w = width;
    Conv(n_.conv_in, kVaeH, kVaeX, z, dims[0], 3, h, w);
    Residual(Named(n_.mid_resnet, 0), dims[0], dims[0], h, w);
    Attention(n_.mid_attention, dims[0], h, w);
    Residual(Named(n_.mid_resnet, 1), dims[0], dims[0], h, w);
    for (std::uint32_t i = 0; i + 1 < dims.size(); ++i) {
      const std::uint32_t cin = dims[i];
      const std::uint32_t cout = dims[i + 1];
      const bool up = i != p_.dim_mult.size() - 1;
      const std::string prefix = Named(n_.up_block, i);
      if (up) {
        Step({.kind = VaeStep::Kind::kCopy,
              .in = kVaeX,
              .out = kVaeB,
              .in_channels = cin,
              .out_channels = cin,
              .height = h,
              .width = w});
      }
      std::uint32_t c = cin;
      for (std::uint32_t r = 0; r < p_.res_blocks + 1; ++r) {
        Residual(Joined(prefix, Named(n_.up_resnet, r)), c, cout, h, w);
        c = cout;
      }
      if (up) {
        // upsample2d or upsample3d: on the first chunk both are a nearest
        // 2x upsample and a 3x3 convolution (the temporal one is skipped).
        Step({.kind = VaeStep::Kind::kUpsample,
              .in = kVaeX,
              .out = kVaeH,
              .in_channels = cout,
              .out_channels = cout,
              .height = h,
              .width = w});
        // NOLINTNEXTLINE(readability-suspicious-call-argument): buffers, then channels
        Conv(Joined(prefix, n_.upsampler), kVaeH, kVaeX, cout, cout, 3, h * 2, w * 2);
        Step({.kind = VaeStep::Kind::kAddDupUp,
              .in = kVaeX,
              .out = kVaeX,
              .aux = kVaeB,
              .in_channels = cin,
              .out_channels = cout,
              .height = h,
              .width = w,
              .factor_t = p_.temporal_upsample[i] ? 2U : 1U});
        h *= 2;
        w *= 2;
      }
    }
    NormSilu(n_.norm_out, kVaeX, kVaeH, dims.back(), h, w);
    Conv(n_.conv_out, kVaeH, kVaeX, dims.back(), p_.out_channels, 3, h, w);
  }

  std::vector<ImageTensor> tensors_;
  std::vector<VaeStep> steps_;

 private:
  const ImageVaeProfile& p_;
  const ImageVaeNames& n_;
};

float Round32(double v) { return static_cast<float>(v); }

}  // namespace

std::vector<ImageTensor> TextEncoderTensors(const ImageTextProfile& p,
                                            const ImageTextNames& names) {
  std::vector<ImageTensor> out;
  const std::uint64_t w = p.width;
  const std::uint64_t q = std::uint64_t{p.heads} * p.head_dim;
  const std::uint64_t kv = std::uint64_t{p.kv_heads} * p.head_dim;
  out.push_back({std::string(names.embedding), "BF16", Shape({p.vocab, w})});
  // In TextTensor order.
  const std::array<std::vector<std::uint64_t>, 11> shapes{
      Shape({w}),        Shape({q, w}),       Shape({kv, w}),      Shape({kv, w}),
      Shape({w, q}),     Shape({p.head_dim}), Shape({p.head_dim}), Shape({w}),
      Shape({p.ffn, w}), Shape({p.ffn, w}),   Shape({w, p.ffn})};
  for (std::uint32_t l = 0; l < p.layers; ++l)
    for (std::size_t t = 0; t < shapes.size(); ++t)
      out.push_back({Named(names.layer[t], l), "BF16", shapes[t]});
  return out;
}

std::vector<ImageTensor> DenoiserTensors(const ImageDenoiserProfile& p,
                                         const ImageDenoiserNames& names) {
  const std::uint64_t w = p.width;
  // In DenoiserGlobal order.
  const std::array<std::vector<std::uint64_t>, 9> globals{Shape({w, p.in_channels}),
                                                          Shape({4 * w, w}),
                                                          Shape({w, p.timestep_dim}),
                                                          Shape({w, w}),
                                                          Shape({p.context}),
                                                          Shape({w, p.context}),
                                                          Shape({w, w}),
                                                          Shape({w, w}),
                                                          Shape({p.out_channels, w})};
  // In BlockTensor order.
  const std::array<std::vector<std::uint64_t>, 9> block{
      Shape({w, w}),     Shape({w, w}),       Shape({w, w}),
      Shape({w, w}),     Shape({p.head_dim}), Shape({p.head_dim}),
      Shape({p.mlp, w}), Shape({p.mlp, w}),   Shape({w, p.mlp})};
  std::vector<ImageTensor> out;
  for (std::size_t t = 0; t < globals.size(); ++t)
    out.push_back({std::string(names.globals[t]), "BF16", globals[t]});
  for (std::uint32_t b = 0; b < p.blocks; ++b)
    for (std::size_t t = 0; t < block.size(); ++t)
      out.push_back({Named(names.block[t], b), "BF16", block[t]});
  return out;
}

std::vector<ImageTensor> VaeDecoderTensors(const ImageVaeProfile& p, const ImageVaeNames& names) {
  VaeBuilder b(p, names);
  b.Build(1, 1);
  return std::move(b.tensors_);
}

std::vector<VaeStep> VaeDecoderPlan(const ImageVaeProfile& p, std::uint32_t height,
                                    std::uint32_t width) {
  // The steps name tensors by index; their names are not needed.
  const ImageVaeNames names{};
  VaeBuilder b(p, names);
  b.Build(height, width);
  return std::move(b.steps_);
}

std::expected<std::vector<std::uint32_t>, std::string> BindImageComponent(
    std::span<const ImageTensor> tensors, std::string_view want, std::string_view architecture,
    std::span<const ImageResource> resources) {
  if (architecture != want) {
    return Refused(std::format("the artifact's architecture is {}, not {}", architecture, want));
  }
  std::vector<std::uint32_t> out;
  out.reserve(tensors.size());
  for (const ImageTensor& t : tensors) {
    std::optional<std::uint32_t> found;
    for (std::uint32_t r = 0; r < resources.size() && !found; ++r) {
      if (std::ranges::find(resources[r].roles, t.name) != resources[r].roles.end()) {
        found = r;
      }
    }
    if (!found) {
      return Refused(std::format("{}: no resource of that role", t.name));
    }
    const ImageResource& r = resources[*found];
    const bool actual_supported =
        r.actual_format && r.part == t.part && r.part == format::PartRole::kData &&
        (r.actual_format->layout == format::Layout::kDense ||
         r.actual_format->layout == format::Layout::kGgmlBlocks) &&
        r.actual_format->stacked == 1 && format::Validate(*r.actual_format).has_value();
    if (r.actual_format) {
      if (!actual_supported) {
        return Refused(std::format("{}: source format or shape is not admitted", t.name));
      }
      std::vector<std::uint64_t> shape;
      shape.reserve(r.actual_format->shape.rank);
      for (std::size_t d = 0; d < r.actual_format->shape.rank; ++d)
        shape.push_back(r.actual_format->shape.ne[r.actual_format->shape.rank - 1 - d]);
      if (shape != t.shape) {
        return Refused(std::format("{}: source format or shape is not admitted", t.name));
      }
    } else if (r.family != "plain" || r.dtype != t.dtype || r.shape != t.shape ||
               r.part != t.part) {
      return Refused(
          std::format("{}: not a plain {} tensor of the profile's shape", t.name, t.dtype));
    }
    out.push_back(*found);
  }
  return out;
}

std::expected<std::vector<std::uint32_t>, std::string> BindImageComponent(
    std::span<const ImageTensor> tensors, std::string_view want,
    const artifact::Artifact& artifact) {
  if (artifact.format_version() != 1) {
    return Refused(std::format(
        "an image component reads version 1 prepared artifacts; artifact {} is format version {} "
        "(D-118: re-import its source pipeline with `llmp import`)",
        artifact.id(), artifact.format_version()));
  }
  if (!artifact.expert_arrays().empty() || !artifact.folds().empty() ||
      !artifact.relayouts().empty()) {
    return Refused("an image component cannot have expert arrays, folds, or relayouts");
  }
  std::vector<ImageResource> resources;
  resources.reserve(artifact.resources().size());
  for (const artifact::Resource& r : artifact.resources()) {
    const bool is_plain = r.format && r.part == format::PartRole::kData &&
                          r.format->layout == format::Layout::kDense &&
                          r.format->params == format::EncodingParams{} && r.format->stacked == 1;
    std::string_view dtype;
    if (r.format) {
      if (r.format->encoding == format::Encoding::kBF16) {
        dtype = "BF16";
      } else if (r.format->encoding == format::Encoding::kF16) {
        dtype = "F16";
      } else if (r.format->encoding == format::Encoding::kF32) {
        dtype = "F32";
      }
    }
    std::vector<std::uint64_t> shape;
    if (r.format && r.format->shape.rank > 0 && r.format->shape.rank <= r.format->shape.ne.size() &&
        format::Validate(*r.format)) {
      shape.reserve(r.format->shape.rank);
      for (std::size_t d = 0; d < r.format->shape.rank; ++d) {
        shape.push_back(r.format->shape.ne[r.format->shape.rank - 1 - d]);
      }
    }
    resources.push_back({.roles = r.roles,
                         .family = is_plain ? "plain" : "other",
                         .dtype = dtype,
                         .shape = std::move(shape),
                         .actual_format = r.format,
                         .part = r.part});
  }
  return BindImageComponent(tensors, want, artifact.model().architecture, resources);
}

// ---------------------------------------------------------------- host arithmetic

std::uint16_t ToBf16(float value) {
  auto u = std::bit_cast<std::uint32_t>(value);
  if ((u & 0x7fffffffU) > 0x7f800000U) {
    return static_cast<std::uint16_t>((u >> 16U) | 0x40U);
  }
  u += 0x7fffU + ((u >> 16U) & 1U);
  return static_cast<std::uint16_t>(u >> 16U);
}

float FromBf16(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

std::expected<ImageSchedule, std::string> ImageSchedulerSigmas(const ImageSchedulerProfile& p,
                                                               std::uint32_t steps,
                                                               std::uint32_t image_tokens) {
  if (!steps || !image_tokens || !std::isfinite(p.base_shift) || !std::isfinite(p.max_shift) ||
      p.max_image_seq_len <= p.base_image_seq_len || !std::isfinite(p.shift_terminal) ||
      p.shift_terminal <= 0 || p.shift_terminal >= 1 || !p.train_timesteps ||
      std::uint64_t{steps} + 1 > std::vector<float>().max_size())
    return Refused("scheduler geometry or source parameters are not representable");
  ImageSchedule s;
  // calculate_shift, in Python floats.
  const double m = (p.max_shift - p.base_shift) /
                   (static_cast<double>(p.max_image_seq_len) - p.base_image_seq_len);
  const double b = p.base_shift - (m * p.base_image_seq_len);
  s.mu = (image_tokens * m) + b;
  const float e = Round32(std::exp(s.mu));
  if (!std::isfinite(e) || e <= 0)
    return Refused("scheduler source time shift is not finite at this geometry");
  // A single Euler step uses the source start sigma and terminal zero. The
  // multi-step terminal stretch below has zero denominator for one sample;
  // it does not define a different one-step starting noise level.
  if (steps == 1) {
    s.sigmas = {1.F, 0.F};
    s.timesteps = {static_cast<float>(p.train_timesteps)};
    return s;
  }
  // np.linspace(1.0, 1 / steps, steps) in F64, then .astype(float32).
  const double start = 1.0;
  const double stop = 1.0 / steps;
  const double step = (stop - start) / (steps - 1);
  std::vector<float> t(steps);
  for (std::uint32_t i = 0; i < steps; ++i) {
    t[i] = Round32(i + 1 == steps ? stop : (i * step) + start);
  }
  // _time_shift_exponential with NumPy's weak Python scalars: every
  // operation in F32, exp(mu) rounded to F32 first.
  for (float& v : t) {
    const float inv = 1.0f / v;
    const float x = inv - 1.0f;
    v = e / (e + x);  // (1 / t - 1) ** 1.0 is x
  }
  // stretch_shift_to_terminal, in F32.
  const float scale = (1.0f - t.back()) / Round32(1.0 - p.shift_terminal);
  if (!std::isfinite(scale) || scale <= 0)
    return Refused("scheduler source terminal stretch is not finite");
  for (float& v : t) {
    v = 1.0f - ((1.0f - v) / scale);
  }
  s.sigmas = t;
  s.sigmas.push_back(0.0f);
  s.timesteps.resize(steps);
  for (std::uint32_t i = 0; i < steps; ++i) {
    s.timesteps[i] = t[i] * static_cast<float>(p.train_timesteps);
  }
  return s;
}

std::vector<std::uint16_t> ImageTimestepSinusoid(const ImageDenoiserProfile& p, float t) {
  // t.to(bf16), then / the divisor in BF16, then the [t, 0] rows.
  const float scaled = FromBf16(ToBf16(FromBf16(ToBf16(t)) / p.timestep_divisor));
  const std::uint32_t half = p.timestep_dim / 2;
  std::vector<std::uint16_t> out(2 * std::size_t{p.timestep_dim});
  const auto log_period = static_cast<float>(-std::log(p.timestep_period));
  for (std::uint32_t row = 0; row < 2; ++row) {
    const float ts = p.timestep_scale * (row == 0 ? scaled : 0.0f);
    for (std::uint32_t i = 0; i < half; ++i) {
      const float freq = Round32(std::exp(
          static_cast<double>((log_period * static_cast<float>(i)) / static_cast<float>(half))));
      const float arg = ts * freq;
      out[(row * p.timestep_dim) + i] = ToBf16(Round32(std::cos(static_cast<double>(arg))));
      out[(row * p.timestep_dim) + half + i] = ToBf16(Round32(std::sin(static_cast<double>(arg))));
    }
  }
  return out;
}

RotaryTables ImageTextRotary(const ImageTextProfile& p, std::uint32_t rows) {
  const std::uint32_t half = p.head_dim / 2;
  std::vector<float> inv(half);
  for (std::uint32_t i = 0; i < half; ++i) {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(p.head_dim);
    inv[i] =
        1.0f / Round32(std::pow(static_cast<double>(p.rope_theta), static_cast<double>(exponent)));
  }
  RotaryTables t;
  t.cos.resize(std::size_t{rows} * p.head_dim);
  t.sin.resize(std::size_t{rows} * p.head_dim);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t i = 0; i < half; ++i) {
      const float f = static_cast<float>(r) * inv[i];
      const std::uint16_t c = ToBf16(Round32(std::cos(static_cast<double>(f))));
      const std::uint16_t s = ToBf16(Round32(std::sin(static_cast<double>(f))));
      t.cos[(std::size_t{r} * p.head_dim) + i] = c;
      t.cos[(std::size_t{r} * p.head_dim) + half + i] = c;
      t.sin[(std::size_t{r} * p.head_dim) + i] = s;
      t.sin[(std::size_t{r} * p.head_dim) + half + i] = s;
    }
  }
  return t;
}

std::array<std::int32_t, 3> ImageDenoiserPosition(std::uint32_t text_rows, std::uint32_t height,
                                                  std::uint32_t width, std::uint32_t row) {
  if (row < text_rows) {
    const auto position = static_cast<std::int32_t>(row);
    return {position, position, position};
  }
  const auto image = row - text_rows;
  return {static_cast<std::int32_t>(text_rows),
          static_cast<std::int32_t>(image / width) - static_cast<std::int32_t>(height - height / 2),
          static_cast<std::int32_t>(image % width) - static_cast<std::int32_t>(width - width / 2)};
}

std::vector<float> ImageDenoiserRotaryRect(const ImageDenoiserProfile& p, std::uint32_t text_rows,
                                           std::uint32_t height, std::uint32_t width) {
  // rope_params per axis: 1 / theta ** (arange(0, dim, 2) / dim), F32.
  std::array<std::vector<float>, 3> inv;
  for (std::size_t a = 0; a < 3; ++a) {
    const std::uint32_t dim = p.rope_axes[a];
    for (std::uint32_t i = 0; i < dim; i += 2) {
      const float exponent = static_cast<float>(i) / static_cast<float>(dim);
      inv[a].push_back(1.0f / Round32(std::pow(static_cast<double>(p.rope_theta),
                                               static_cast<double>(exponent))));
    }
  }
  const std::uint32_t pairs = p.head_dim / 2;
  const std::size_t rows = text_rows + (std::size_t{height} * width);
  std::vector<float> out(rows * pairs * 2);
  const auto put = [&](std::size_t row, std::array<std::int64_t, 3> pos) {
    std::size_t k = 0;
    for (std::size_t a = 0; a < 3; ++a) {
      for (const float f : inv[a]) {
        const float angle = static_cast<float>(pos[a]) * f;
        out[((row * pairs) + k) * 2] = Round32(std::cos(static_cast<double>(angle)));
        out[(((row * pairs) + k) * 2) + 1] = Round32(std::sin(static_cast<double>(angle)));
        ++k;
      }
    }
  };
  for (std::uint32_t j = 0; j < text_rows; ++j) {
    put(j, {j, j, j});
  }
  // The image block: frame frozen at the text's end, a grid centred on 0.
  const auto loy = -static_cast<std::int64_t>(height - (height / 2));
  const auto lox = -static_cast<std::int64_t>(width - (width / 2));
  for (std::uint32_t y = 0; y < height; ++y) {
    for (std::uint32_t x = 0; x < width; ++x) {
      put(text_rows + (std::size_t{y} * width) + x,
          {static_cast<std::int64_t>(text_rows), loy + static_cast<std::int64_t>(y),
           lox + static_cast<std::int64_t>(x)});
    }
  }
  return out;
}

std::vector<float> ImageDenoiserRotary(const ImageDenoiserProfile& p, std::uint32_t text_rows,
                                       std::uint32_t grid) {
  return ImageDenoiserRotaryRect(p, text_rows, grid, grid);
}

std::vector<std::uint8_t> ImagePixels(std::span<const std::uint16_t> decoded,
                                      std::uint32_t channels, std::uint32_t height,
                                      std::uint32_t width) {
  const std::size_t pixels = std::size_t{height} * width;
  std::vector<std::uint8_t> out(pixels * channels);
  for (std::uint32_t c = 0; c < channels; ++c) {
    for (std::size_t i = 0; i < pixels; ++i) {
      float v = FromBf16(decoded[(c * pixels) + i]);
      v = std::clamp(v, -1.0f, 1.0f);                           // the decoder's clamp
      v = FromBf16(ToBf16(FromBf16(ToBf16(v * 0.5f)) + 0.5f));  // x * 0.5 + 0.5 in BF16
      v = std::clamp(v, 0.0f, 1.0f);
      const float scaled = v * 255.0f;
      out[(i * channels) + c] = static_cast<std::uint8_t>(std::nearbyint(scaled));
    }
  }
  return out;
}

std::expected<AdjustedImageSize, std::string> AdjustImageSize(std::uint32_t requested_width,
                                                              std::uint32_t requested_height,
                                                              const ImageSizeLimits& limits) {
  if (limits.granule == 0) {
    return Refused("image size granule must be positive");
  }
  std::uint32_t req_w = requested_width;
  std::uint32_t req_h = requested_height;
  if (req_w == 0 && req_h == 0) {
    req_w = limits.default_width;
    req_h = limits.default_height;
  }
  if (req_w == 0 || req_h == 0) {
    return Refused("image dimensions must be positive");
  }

  double s = 1.0;
  const double dw = static_cast<double>(req_w);
  const double dh = static_cast<double>(req_h);
  const double max_dim = std::max(dw, dh);
  const double total_pixels = dw * dh;

  if (limits.max_side > 0 && max_dim > limits.max_side) {
    s = std::min(s, static_cast<double>(limits.max_side) / max_dim);
  }
  if (limits.max_pixels > 0 && total_pixels > limits.max_pixels) {
    s = std::min(s, std::sqrt(static_cast<double>(limits.max_pixels) / total_pixels));
  }

  double w_scaled = dw;
  double h_scaled = dh;
  if (s < 1.0) {
    w_scaled = std::floor(dw * s);
    h_scaled = std::floor(dh * s);
  }

  const auto w_prime = static_cast<std::uint32_t>(w_scaled);
  const auto h_prime = static_cast<std::uint32_t>(h_scaled);

  const std::uint32_t w_adjusted =
      std::max(limits.granule, (w_prime / limits.granule) * limits.granule);
  const std::uint32_t h_adjusted =
      std::max(limits.granule, (h_prime / limits.granule) * limits.granule);

  AdjustedImageSize result;
  result.requested_width = req_w;
  result.requested_height = req_h;
  result.width = w_adjusted;
  result.height = h_adjusted;
  result.adjusted = (w_adjusted != req_w || h_adjusted != req_h);
  if (result.adjusted) {
    result.log_message = std::format("Image size adjusted from {}x{} to {}x{}", req_w, req_h,
                                     w_adjusted, h_adjusted);
  }
  return result;
}

std::expected<AdjustedImageSize, std::string> ParseAndAdjustImageSize(
    std::string_view size_str, const ImageSizeLimits& limits) {
  if (size_str.empty()) {
    return AdjustImageSize(0, 0, limits);
  }
  const auto x_pos = size_str.find_first_of("xX");
  if (x_pos == std::string_view::npos) {
    return Refused(std::format("malformed image size '{}': missing 'x' separator", size_str));
  }
  if (size_str.find_first_of("xX", x_pos + 1) != std::string_view::npos) {
    return Refused(std::format("malformed image size '{}': multiple 'x' separators", size_str));
  }
  const auto w_str = size_str.substr(0, x_pos);
  const auto h_str = size_str.substr(x_pos + 1);
  if (w_str.empty() || h_str.empty()) {
    return Refused(std::format("malformed image size '{}': empty dimension", size_str));
  }
  for (char c : w_str) {
    if (c < '0' || c > '9') {
      return Refused(
          std::format("malformed image size '{}': non-digit character in width", size_str));
    }
  }
  for (char c : h_str) {
    if (c < '0' || c > '9') {
      return Refused(
          std::format("malformed image size '{}': non-digit character in height", size_str));
    }
  }
  std::uint32_t w = 0;
  std::uint32_t h = 0;
  auto [p1, ec1] = std::from_chars(w_str.data(), w_str.data() + w_str.size(), w);
  if (ec1 != std::errc{} || p1 != w_str.data() + w_str.size()) {
    return Refused(std::format("malformed image size '{}': invalid or overflowed width", size_str));
  }
  auto [p2, ec2] = std::from_chars(h_str.data(), h_str.data() + h_str.size(), h);
  if (ec2 != std::errc{} || p2 != h_str.data() + h_str.size()) {
    return Refused(
        std::format("malformed image size '{}': invalid or overflowed height", size_str));
  }
  if (w == 0 || h == 0) {
    return Refused(std::format("image dimensions must be positive: '{}'", size_str));
  }
  return AdjustImageSize(w, h, limits);
}

std::expected<std::vector<std::uint8_t>, std::string> EncodePng(
    std::span<const std::uint8_t> pixels, std::uint32_t channels, std::uint32_t height,
    std::uint32_t width) {
  if (channels != 3 && channels != 4) {
    return Refused(
        std::format("EncodePng: channels must be 3 (RGB) or 4 (RGBA), got {}", channels));
  }
  if (height == 0 || width == 0) {
    return Refused("EncodePng: dimensions must be positive");
  }
  const std::uint64_t expected_pixels = std::uint64_t{height} * width;
  const std::uint64_t expected_bytes = expected_pixels * channels;
  if (pixels.size() != expected_bytes) {
    return Refused(
        std::format("EncodePng: pixel buffer size {} does not match dimensions {}x{} and channels "
                    "{} (expected {})",
                    pixels.size(), width, height, channels, expected_bytes));
  }

  // PNG signature
  std::vector<std::uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};

  // IHDR chunk
  std::vector<std::uint8_t> ihdr;
  ihdr.reserve(13);
  WriteUint32Be(ihdr, width);
  WriteUint32Be(ihdr, height);
  ihdr.push_back(8);                      // bit depth: 8
  ihdr.push_back(channels == 3 ? 2 : 6);  // color type: 2 (RGB) or 6 (RGBA)
  ihdr.push_back(0);                      // compression: 0 (deflate)
  ihdr.push_back(0);                      // filter: 0 (standard)
  ihdr.push_back(0);                      // interlace: 0 (none)
  WriteChunk(out, "IHDR", ihdr);

  // Uncompressed filtered scanlines (filter byte 0 per scanline)
  const std::size_t row_bytes = std::size_t{width} * channels;
  std::vector<std::uint8_t> raw;
  raw.reserve(std::size_t{height} * (1 + row_bytes));
  for (std::uint32_t y = 0; y < height; ++y) {
    raw.push_back(0);  // filter type 0: None
    const auto row = pixels.subspan(y * row_bytes, row_bytes);
    raw.insert(raw.end(), row.begin(), row.end());
  }

  // Adler-32 of raw stream
  std::uint32_t s1 = 1;
  std::uint32_t s2 = 0;
  UpdateAdler32(s1, s2, raw);
  const std::uint32_t adler = (s2 << 16) | s1;

  // IDAT chunk with zlib stream (RFC 1950 + RFC 1951 stored blocks)
  std::vector<std::uint8_t> idat;
  idat.push_back(0x78);  // CMF: deflate, 32K window
  idat.push_back(0x01);  // FLG: check bits (0x7801 % 31 == 0)

  constexpr std::size_t kMaxBlock = 65535;
  std::size_t offset = 0;
  do {
    const std::size_t block_len = std::min(raw.size() - offset, kMaxBlock);
    const bool is_final = (offset + block_len == raw.size());
    idat.push_back(is_final ? 0x01 : 0x00);
    const auto len = static_cast<std::uint16_t>(block_len);
    const auto nlen = static_cast<std::uint16_t>(~len);
    idat.push_back(static_cast<std::uint8_t>(len & 0xFF));
    idat.push_back(static_cast<std::uint8_t>((len >> 8) & 0xFF));
    idat.push_back(static_cast<std::uint8_t>(nlen & 0xFF));
    idat.push_back(static_cast<std::uint8_t>((nlen >> 8) & 0xFF));
    if (block_len > 0) {
      const auto block_span = std::span(raw).subspan(offset, block_len);
      idat.insert(idat.end(), block_span.begin(), block_span.end());
    }
    offset += block_len;
  } while (offset < raw.size());

  WriteUint32Be(idat, adler);
  WriteChunk(out, "IDAT", idat);

  // IEND chunk
  WriteChunk(out, "IEND", {});

  return out;
}

std::expected<ImageHeaderInfo, std::string> InspectImageHeader(std::span<const std::uint8_t> bytes,
                                                               std::uint64_t max_bytes,
                                                               std::uint64_t max_pixels) {
  if (max_bytes > 0 && bytes.size() > max_bytes) {
    return Refused(
        std::format("image size {} bytes exceeds max_bytes bound {}", bytes.size(), max_bytes));
  }
  if (bytes.size() < 12) {
    return Refused("image data too short for header inspection");
  }

  std::string_view format;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t channels = 0;

  // 1. PNG
  static constexpr std::array<std::uint8_t, 8> kPngSig = {0x89, 0x50, 0x4E, 0x47,
                                                          0x0D, 0x0A, 0x1A, 0x0A};
  if (bytes.size() >= 8 && std::equal(kPngSig.begin(), kPngSig.end(), bytes.begin())) {
    format = "png";
    if (bytes.size() < 29) {
      return Refused("truncated PNG image: missing or incomplete IHDR chunk");
    }
    // Check first chunk is IHDR with standard 13-byte payload
    const std::uint32_t ihdr_len = (static_cast<std::uint32_t>(bytes[8]) << 24) |
                                   (static_cast<std::uint32_t>(bytes[9]) << 16) |
                                   (static_cast<std::uint32_t>(bytes[10]) << 8) | bytes[11];
    if (ihdr_len != 13 || bytes[12] != 'I' || bytes[13] != 'H' || bytes[14] != 'D' ||
        bytes[15] != 'R') {
      return Refused("invalid PNG: first chunk is not a 13-byte IHDR");
    }
    width = (static_cast<std::uint32_t>(bytes[16]) << 24) |
            (static_cast<std::uint32_t>(bytes[17]) << 16) |
            (static_cast<std::uint32_t>(bytes[18]) << 8) | bytes[19];
    height = (static_cast<std::uint32_t>(bytes[20]) << 24) |
             (static_cast<std::uint32_t>(bytes[21]) << 16) |
             (static_cast<std::uint32_t>(bytes[22]) << 8) | bytes[23];
    const std::uint8_t color_type = bytes[25];
    switch (color_type) {
      case 0:
        channels = 1;
        break;  // Grayscale
      case 2:
        channels = 3;
        break;  // RGB
      case 3:
        channels = 3;
        break;  // Palette / Indexed
      case 4:
        channels = 2;
        break;  // Grayscale + Alpha
      case 6:
        channels = 4;
        break;  // RGBA
      default:
        return Refused(std::format("unsupported PNG color type {}", color_type));
    }
  } else if (bytes[0] == 0xFF && bytes[1] == 0xD8) {
    // 2. JPEG
    format = "jpeg";
    std::size_t offset = 2;
    bool found_sof = false;
    while (offset < bytes.size()) {
      if (bytes[offset] != 0xFF) {
        return Refused(std::format("malformed JPEG: expected 0xFF marker at offset {}", offset));
      }
      while (offset < bytes.size() && bytes[offset] == 0xFF) {
        ++offset;
      }
      if (offset >= bytes.size()) {
        return Refused("truncated JPEG: marker prefix without marker code");
      }
      const std::uint8_t marker = bytes[offset++];
      if (marker == 0xD8) continue;                                        // SOI
      if (marker == 0xD9) break;                                           // EOI
      if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;  // Standalone markers
      if (offset + 2 > bytes.size()) {
        return Refused("truncated JPEG: missing segment length");
      }
      const std::uint32_t seg_len =
          (static_cast<std::uint32_t>(bytes[offset]) << 8) | bytes[offset + 1];
      if (seg_len < 2) {
        return Refused("invalid JPEG: segment length less than 2");
      }
      if (offset + seg_len > bytes.size()) {
        return Refused("truncated JPEG: segment exceeds available data");
      }
      const bool is_sof = (marker >= 0xC0 && marker <= 0xC3) ||
                          (marker >= 0xC5 && marker <= 0xC7) ||
                          (marker >= 0xC9 && marker <= 0xCB) || (marker >= 0xCD && marker <= 0xCF);
      if (is_sof) {
        if (seg_len < 8) {
          return Refused("invalid JPEG SOF segment length");
        }
        height = (static_cast<std::uint32_t>(bytes[offset + 3]) << 8) | bytes[offset + 4];
        width = (static_cast<std::uint32_t>(bytes[offset + 5]) << 8) | bytes[offset + 6];
        channels = bytes[offset + 7];
        found_sof = true;
        break;
      }
      if (marker == 0xDA) {  // Start of scan
        break;
      }
      offset += seg_len;
    }
    if (!found_sof) {
      return Refused("JPEG image missing SOF marker before scan/EOI");
    }
  } else if (bytes.size() >= 12 && bytes[0] == 'R' && bytes[1] == 'I' && bytes[2] == 'F' &&
             bytes[3] == 'F' && bytes[8] == 'W' && bytes[9] == 'E' && bytes[10] == 'B' &&
             bytes[11] == 'P') {
    // 3. WebP
    format = "webp";
    std::size_t offset = 12;
    bool found_image_chunk = false;
    while (offset + 8 <= bytes.size()) {
      const std::string_view fourcc(reinterpret_cast<const char*>(&bytes[offset]), 4);
      const std::uint32_t chunk_len = static_cast<std::uint32_t>(bytes[offset + 4]) |
                                      (static_cast<std::uint32_t>(bytes[offset + 5]) << 8) |
                                      (static_cast<std::uint32_t>(bytes[offset + 6]) << 16) |
                                      (static_cast<std::uint32_t>(bytes[offset + 7]) << 24);
      const std::size_t payload = offset + 8;
      if (std::size_t{chunk_len} > bytes.size() - payload) {
        return Refused("truncated WebP chunk data");
      }
      if (fourcc == "VP8X") {
        if (chunk_len < 10) return Refused("truncated WebP VP8X chunk");
        const std::uint8_t flags = bytes[payload];
        width = 1 + (static_cast<std::uint32_t>(bytes[payload + 4]) |
                     (static_cast<std::uint32_t>(bytes[payload + 5]) << 8) |
                     (static_cast<std::uint32_t>(bytes[payload + 6]) << 16));
        height = 1 + (static_cast<std::uint32_t>(bytes[payload + 7]) |
                      (static_cast<std::uint32_t>(bytes[payload + 8]) << 8) |
                      (static_cast<std::uint32_t>(bytes[payload + 9]) << 16));
        channels = (flags & 0x10) ? 4 : 3;
        found_image_chunk = true;
        break;
      }
      if (fourcc == "VP8 ") {
        if (chunk_len < 10) return Refused("truncated WebP VP8 chunk");
        // Start code: 0x9D 0x01 0x2A
        if (bytes[payload + 3] != 0x9D || bytes[payload + 4] != 0x01 ||
            bytes[payload + 5] != 0x2A) {
          return Refused("invalid WebP VP8 start code");
        }
        width = (static_cast<std::uint32_t>(bytes[payload + 6]) |
                 (static_cast<std::uint32_t>(bytes[payload + 7]) << 8)) &
                0x3FFF;
        height = (static_cast<std::uint32_t>(bytes[payload + 8]) |
                  (static_cast<std::uint32_t>(bytes[payload + 9]) << 8)) &
                 0x3FFF;
        channels = 3;
        found_image_chunk = true;
        break;
      }
      if (fourcc == "VP8L") {
        if (chunk_len < 5) return Refused("truncated WebP VP8L chunk");
        if (bytes[payload] != 0x2F) return Refused("invalid WebP VP8L signature");
        const std::uint32_t val = static_cast<std::uint32_t>(bytes[payload + 1]) |
                                  (static_cast<std::uint32_t>(bytes[payload + 2]) << 8) |
                                  (static_cast<std::uint32_t>(bytes[payload + 3]) << 16) |
                                  (static_cast<std::uint32_t>(bytes[payload + 4]) << 24);
        width = (val & 0x3FFF) + 1;
        height = ((val >> 14) & 0x3FFF) + 1;
        channels = ((val >> 28) & 1) ? 4 : 3;
        found_image_chunk = true;
        break;
      }
      const std::size_t padded = std::size_t{chunk_len} + (std::size_t{chunk_len} & 1U);
      if (padded > bytes.size() - payload) break;
      offset = payload + padded;
    }
    if (!found_image_chunk) {
      return Refused("WebP missing valid VP8/VP8L/VP8X chunk");
    }
  } else {
    return Refused("unrecognized image format");
  }

  if (width == 0 || height == 0) {
    return Refused(std::format("{} image has zero dimensions: {}x{}", format, width, height));
  }

  const ImageHeaderInfo info{
      .format = format, .width = width, .height = height, .channels = channels};
  if (max_pixels > 0 && info.pixels() > max_pixels) {
    return Refused(std::format("image dimensions {}x{} ({} pixels) exceed max_pixels bound {}",
                               info.width, info.height, info.pixels(), max_pixels));
  }
  return info;
}

}  // namespace llmp::model
