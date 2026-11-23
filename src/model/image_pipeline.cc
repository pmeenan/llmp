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
#include "base/media.h"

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
  const std::uint32_t active_layers = p.ActiveLayers();
  for (std::uint32_t l = 0; l < active_layers; ++l)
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
  out.reserve(globals.size());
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

std::vector<ImageTensor> VaeEncoderTensors(const ImageVaeEncoderProfile& p) {
  std::vector<ImageTensor> out;
  const auto add_conv = [&](const std::string& prefix, std::uint32_t oc, std::uint32_t ic,
                            std::uint32_t k) {
    out.push_back({prefix + ".weight", "F32", {oc, ic, k, k}});
    out.push_back({prefix + ".bias", "F32", {oc}});
  };
  const auto add_norm4 = [&](const std::string& name, std::uint32_t c) {
    out.push_back({name, "F32", {c, 1, 1, 1}});
  };
  const auto add_resnet = [&](const std::string& prefix, std::uint32_t ic, std::uint32_t oc) {
    add_norm4(prefix + ".norm1.gamma", ic);
    add_conv(prefix + ".conv1", oc, ic, 3);
    add_norm4(prefix + ".norm2.gamma", oc);
    add_conv(prefix + ".conv2", oc, oc, 3);
    if (ic != oc) add_conv(prefix + ".conv_shortcut", oc, ic, 1);
  };
  std::vector<std::uint32_t> dims;
  dims.push_back(p.base);
  for (std::uint32_t m : p.dim_mult) dims.push_back(p.base * m);
  add_conv("encoder.conv_in", dims[0], p.in_channels, 3);
  for (std::size_t i = 0; i < p.dim_mult.size(); ++i) {
    std::uint32_t ic = dims[i];
    const std::uint32_t oc = dims[i + 1];
    for (std::uint32_t r = 0; r < p.res_blocks; ++r) {
      add_resnet(std::format("encoder.down_blocks.{}.resnets.{}", i, r), ic, oc);
      ic = oc;
    }
    if (i + 1 < p.dim_mult.size()) {
      add_conv(std::format("encoder.down_blocks.{}.downsampler.resample.1", i), oc, oc, 3);
    }
  }
  const std::uint32_t mid_c = dims.back();
  add_resnet("encoder.mid_block.resnets.0", mid_c, mid_c);
  out.push_back({"encoder.mid_block.attentions.0.norm.gamma", "F32", {mid_c, 1, 1}});
  add_conv("encoder.mid_block.attentions.0.to_qkv", mid_c * 3, mid_c, 1);
  add_conv("encoder.mid_block.attentions.0.proj", mid_c, mid_c, 1);
  add_resnet("encoder.mid_block.resnets.1", mid_c, mid_c);
  add_norm4("encoder.norm_out.gamma", mid_c);
  add_conv("encoder.conv_out", p.z_dim * 2, mid_c, 3);
  add_conv("quant_conv", p.z_dim * 2, p.z_dim * 2, 1);
  return out;
}

std::vector<ImageTensor> VisionTowerTensors(const ImageVisionTowerProfile& p) {
  std::vector<ImageTensor> out;
  const std::uint64_t merged_w = std::uint64_t{p.width} * p.spatial_merge * p.spatial_merge;
  // 5D [out, in, temporal, k, k] folded into 4D [out * in, temporal, k, k] by safetensors reader.
  out.push_back({"model.visual.patch_embed.proj.weight",
                 "BF16",
                 {std::uint64_t{p.width} * p.in_channels, p.temporal_patch, p.patch_size,
                  p.patch_size}});
  out.push_back({"model.visual.patch_embed.proj.bias", "BF16", {p.width}});
  out.push_back({"model.visual.pos_embed.weight", "BF16", {p.positions, p.width}});
  for (std::uint32_t b = 0; b < p.depth; ++b) {
    const auto pfx = std::format("model.visual.blocks.{}", b);
    out.push_back({pfx + ".norm1.weight", "BF16", {p.width}});
    out.push_back({pfx + ".norm1.bias", "BF16", {p.width}});
    out.push_back({pfx + ".attn.qkv.weight", "BF16", {std::uint64_t{p.width} * 3, p.width}});
    out.push_back({pfx + ".attn.qkv.bias", "BF16", {std::uint64_t{p.width} * 3}});
    out.push_back({pfx + ".attn.proj.weight", "BF16", {p.width, p.width}});
    out.push_back({pfx + ".attn.proj.bias", "BF16", {p.width}});
    out.push_back({pfx + ".norm2.weight", "BF16", {p.width}});
    out.push_back({pfx + ".norm2.bias", "BF16", {p.width}});
    out.push_back({pfx + ".mlp.linear_fc1.weight", "BF16", {p.ffn, p.width}});
    out.push_back({pfx + ".mlp.linear_fc1.bias", "BF16", {p.ffn}});
    out.push_back({pfx + ".mlp.linear_fc2.weight", "BF16", {p.width, p.ffn}});
    out.push_back({pfx + ".mlp.linear_fc2.bias", "BF16", {p.width}});
  }
  for (std::size_t ds = 0; ds < p.deepstack_layers.size(); ++ds) {
    const auto pfx = std::format("model.visual.deepstack_merger_list.{}", ds);
    out.push_back({pfx + ".norm.weight", "BF16", {merged_w}});
    out.push_back({pfx + ".norm.bias", "BF16", {merged_w}});
    out.push_back({pfx + ".linear_fc1.weight", "BF16", {merged_w, merged_w}});
    out.push_back({pfx + ".linear_fc1.bias", "BF16", {merged_w}});
    out.push_back({pfx + ".linear_fc2.weight", "BF16", {p.out_width, merged_w}});
    out.push_back({pfx + ".linear_fc2.bias", "BF16", {p.out_width}});
  }
  out.push_back({"model.visual.merger.norm.weight", "BF16", {p.width}});
  out.push_back({"model.visual.merger.norm.bias", "BF16", {p.width}});
  out.push_back({"model.visual.merger.linear_fc1.weight", "BF16", {merged_w, merged_w}});
  out.push_back({"model.visual.merger.linear_fc1.bias", "BF16", {merged_w}});
  out.push_back({"model.visual.merger.linear_fc2.weight", "BF16", {p.out_width, merged_w}});
  out.push_back({"model.visual.merger.linear_fc2.bias", "BF16", {p.out_width}});
  return out;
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
        r.actual_format->stacked >= 1 && format::Validate(*r.actual_format).has_value();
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
  if (!artifact.folds().empty() || !artifact.relayouts().empty()) {
    return Refused("an image component cannot have folds or relayouts");
  }
  std::vector<ImageResource> resources;
  resources.reserve(artifact.resources().size() + artifact.expert_arrays().size());
  for (const artifact::Resource& r : artifact.resources()) {
    const bool is_plain = r.format && r.part == format::PartRole::kData &&
                          r.format->layout == format::Layout::kDense &&
                          r.format->params == format::EncodingParams{} && r.format->stacked >= 1;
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
    // The format is checked in this condition; the checker loses it across the call.
    // NOLINTBEGIN(bugprone-unchecked-optional-access)
    if (r.format && r.format->shape.rank > 0 && r.format->shape.rank <= r.format->shape.ne.size() &&
        format::Validate(*r.format)) {
      shape.reserve(r.format->shape.rank);
      for (std::size_t d = 0; d < r.format->shape.rank; ++d) {
        shape.push_back(r.format->shape.ne[r.format->shape.rank - 1 - d]);
      }
      // NOLINTEND(bugprone-unchecked-optional-access)
    }
    resources.push_back({.roles = r.roles,
                         .family = is_plain ? "plain" : "other",
                         .dtype = dtype,
                         .shape = std::move(shape),
                         .actual_format = r.format,
                         .part = r.part});
  }
  for (const artifact::ExpertArray& a : artifact.expert_arrays()) {
    std::optional<format::TensorFormat> full;
    std::string_view dtype;
    std::vector<std::uint64_t> shape;
    if (a.format && a.format->shape.rank > 0 && a.format->shape.rank <= 2 && a.count > 0) {
      full = *a.format;
      full->shape.rank = 3;
      full->shape.ne[2] = a.count;
      if (format::Validate(*full)) {
        if (full->encoding == format::Encoding::kBF16) {
          dtype = "BF16";
        } else if (full->encoding == format::Encoding::kF16) {
          dtype = "F16";
        } else if (full->encoding == format::Encoding::kF32) {
          dtype = "F32";
        }
        shape.reserve(3);
        for (std::size_t d = 0; d < 3; ++d) shape.push_back(full->shape.ne[2 - d]);
      } else {
        full.reset();
      }
    }
    const bool is_plain = full && a.part == format::PartRole::kData &&
                          full->layout == format::Layout::kDense &&
                          full->params == format::EncodingParams{} && full->stacked >= 1;
    resources.push_back({.roles = {a.name},
                         .family = is_plain ? "plain" : "other",
                         .dtype = dtype,
                         .shape = std::move(shape),
                         .actual_format = full,
                         .part = a.part});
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
      (!p.empirical_mu && p.max_image_seq_len <= p.base_image_seq_len) ||
      !std::isfinite(p.shift_terminal) || p.shift_terminal < 0 || p.shift_terminal >= 1 ||
      !p.train_timesteps || std::uint64_t{steps} + 1 > std::vector<float>().max_size())
    return Refused("scheduler geometry or source parameters are not representable");
  ImageSchedule s;
  if (p.empirical_mu) {
    // diffusers.pipelines.flux2.pipeline_flux2.compute_empirical_mu
    constexpr double kA1 = 8.73809524e-05;
    constexpr double kB1 = 1.89833333;
    constexpr double kA2 = 0.00016927;
    constexpr double kB2 = 0.45666666;
    const double seq = static_cast<double>(image_tokens);
    if (image_tokens > 4300) {
      s.mu = (kA2 * seq) + kB2;
    } else {
      const double m_200 = (kA2 * seq) + kB2;
      const double m_10 = (kA1 * seq) + kB1;
      const double a = (m_200 - m_10) / 190.0;
      const double b = m_200 - (200.0 * a);
      s.mu = (a * static_cast<double>(steps)) + b;
    }
  } else {
    // calculate_shift, in Python floats.
    const double m = (p.max_shift - p.base_shift) /
                     (static_cast<double>(p.max_image_seq_len) - p.base_image_seq_len);
    const double b = p.base_shift - (m * p.base_image_seq_len);
    s.mu = (image_tokens * m) + b;
  }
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
  // stretch_shift_to_terminal, in F32, when shift_terminal > 0.
  if (p.shift_terminal > 0.0) {
    const float scale = (1.0f - t.back()) / Round32(1.0 - p.shift_terminal);
    if (!std::isfinite(scale) || scale <= 0)
      return Refused("scheduler source terminal stretch is not finite");
    for (float& v : t) {
      v = 1.0f - ((1.0f - v) / scale);
    }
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

std::expected<ImageSchedule, std::string> MingSchedulerSigmas(const ImageSchedulerProfile& p,
                                                              std::uint32_t steps,
                                                              std::uint32_t image_tokens) {
  if (!steps || !image_tokens || !std::isfinite(p.base_shift) || p.base_shift <= 0.0 ||
      !p.train_timesteps || std::uint64_t{steps} + 1 > std::vector<float>().max_size())
    return Refused("Ming scheduler geometry or parameters are not representable");
  ImageSchedule s;
  // FlowMatchEulerDiscreteScheduler with use_dynamic_shifting=False and static
  // shift (e.g. shift = 6.0 from scheduler/scheduler_config.json):
  //   t = np.linspace(1.0, 0.0, steps)
  //   sigmas = shift * t / (1 + (shift - 1) * t)
  //   timesteps = sigmas * num_train_timesteps
  //   sigmas = concat(sigmas, [0.0])
  const double shift = p.base_shift;
  s.mu = shift;
  if (steps == 1) {
    s.sigmas = {1.0f, 0.0f};
    s.timesteps = {static_cast<float>(p.train_timesteps)};
    return s;
  }
  s.sigmas.resize(static_cast<std::size_t>(steps) + 1);
  s.timesteps.resize(steps);
  for (std::uint32_t i = 0; i < steps; ++i) {
    const double lin =
        i + 1 == steps ? 0.0 : (1.0 - (static_cast<double>(i) / static_cast<double>(steps - 1)));
    const double shifted = (shift * lin) / (1.0 + ((shift - 1.0) * lin));
    s.sigmas[i] = static_cast<float>(shifted);
    s.timesteps[i] = static_cast<float>(shifted * p.train_timesteps);
  }
  s.sigmas[steps] = 0.0f;
  return s;
}

std::vector<float> MingTimestepSinusoid(const ImageDenoiserProfile& p, float sigma) {
  const std::uint32_t dim = p.timestep_dim;
  const std::uint32_t half = dim / 2;
  const float t = (1.0f - sigma) * p.timestep_scale;
  std::vector<float> out(dim, 0.0f);
  const double log_period = std::log(p.timestep_period);
  for (std::uint32_t i = 0; i < half; ++i) {
    const float freq = static_cast<float>(std::exp(-log_period * static_cast<double>(i) / half));
    const float arg = t * freq;
    out[i] = FromBf16(ToBf16(std::cos(arg)));
    out[half + i] = FromBf16(ToBf16(std::sin(arg)));
  }
  return out;
}

std::vector<std::array<std::int32_t, 4>> MingMllmPositions(std::uint32_t text_rows,
                                                           std::uint32_t query_tokens) {
  // BailingMM2 get_t_scale_rope_index (scale_factor = 2.0, grid = (1, 1, query_tokens)):
  //   0..text_rows (inclusive, including image_start_token): t = h = w = idx
  //   text_rows + 1 + k (k = 0..query_tokens-1):
  //     t = text_rows + 1, h = text_rows + 1, w = (text_rows + 1) + k - (query_tokens / 2 - 1)
  //   text_rows + 1 + query_tokens (image_end_token): t = h = w = text_rows + 2
  const std::uint32_t total = text_rows + query_tokens + 2;
  std::vector<std::array<std::int32_t, 4>> pos(total);
  for (std::uint32_t i = 0; i <= text_rows; ++i) {
    const auto v = static_cast<std::int32_t>(i);
    pos[i] = {v, v, v, 0};
  }
  const auto st = static_cast<std::int32_t>(text_rows + 1);
  const auto center = static_cast<std::int32_t>((query_tokens / 2) - 1);
  for (std::uint32_t k = 0; k < query_tokens; ++k) {
    pos[text_rows + 1 + k] = {st, st, st + static_cast<std::int32_t>(k) - center, 0};
  }
  const auto end_v = static_cast<std::int32_t>(text_rows + 2);
  pos[text_rows + 1 + query_tokens] = {end_v, end_v, end_v, 0};
  return pos;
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
  return {
      static_cast<std::int32_t>(text_rows),
      static_cast<std::int32_t>(image / width) - static_cast<std::int32_t>(height - (height / 2)),
      static_cast<std::int32_t>(image % width) - static_cast<std::int32_t>(width - (width / 2))};
}

std::array<std::int32_t, 4> ImageDenoiserPosition4D(std::uint32_t text_rows, std::uint32_t /*h*/,
                                                    std::uint32_t width, std::uint32_t row) {
  if (row < text_rows) {
    return {0, 0, 0, static_cast<std::int32_t>(row)};
  }
  const auto image = row - text_rows;
  return {0, static_cast<std::int32_t>(image / width), static_cast<std::int32_t>(image % width), 0};
}

std::pair<std::uint32_t, std::uint32_t> CalculateQwenImageDimensions(std::uint64_t target_area,
                                                                     std::uint32_t src_width,
                                                                     std::uint32_t src_height) {
  if (src_width == 0 || src_height == 0 || target_area == 0) return {32U, 32U};
  const double ratio = static_cast<double>(src_width) / static_cast<double>(src_height);
  const double raw_w = std::sqrt(static_cast<double>(target_area) * ratio);
  const double raw_h = raw_w / ratio;
  const auto round32 = [](double v) -> std::uint32_t {
    const auto rounded = static_cast<std::int64_t>(std::nearbyint(v / 32.0)) * 32;
    return static_cast<std::uint32_t>(std::max<std::int64_t>(32, rounded));
  };
  return {round32(raw_w), round32(raw_h)};
}

std::vector<std::array<std::int32_t, 3>> ImageDenoiserEditPositions(
    std::uint32_t text_rows, std::span<const ConditionImageLayout> conds,
    std::uint32_t target_height, std::uint32_t target_width) {
  std::vector<std::array<std::int32_t, 3>> out;
  std::uint32_t cursor = 0;
  std::int32_t position = 0;
  const auto emit_text = [&](std::uint32_t count) {
    for (std::uint32_t i = 0; i < count; ++i) {
      out.push_back({position, position, position});
      ++position;
    }
  };
  const auto emit_image = [&](std::uint32_t h, std::uint32_t w) {
    const auto h0 = -static_cast<std::int32_t>(h - (h / 2));
    const auto w0 = -static_cast<std::int32_t>(w - (w / 2));
    for (std::uint32_t r = 0; r < h; ++r) {
      for (std::uint32_t c = 0; c < w; ++c) {
        out.push_back({position, h0 + static_cast<std::int32_t>(r),
                       w0 + static_cast<std::int32_t>(c)});
      }
    }
    position += static_cast<std::int32_t>(std::max(h, w));
  };
  for (const auto& cond : conds) {
    if (cond.text_slot_start > cursor) {
      emit_text(cond.text_slot_start - cursor);
    }
    emit_image(cond.latent_height, cond.latent_width);
    cursor = cond.text_slot_start + cond.merged_tokens;
  }
  if (text_rows > cursor) {
    emit_text(text_rows - cursor);
  }
  emit_image(target_height, target_width);
  return out;
}

std::vector<float> ImageDenoiserEditMask(std::uint32_t text_rows,
                                         std::span<const ConditionImageLayout> conds,
                                         std::uint32_t target_height, std::uint32_t target_width) {
  std::vector<std::int32_t> image_ids;
  std::uint32_t cursor = 0;
  std::int32_t next_block = 0;
  for (const auto& cond : conds) {
    if (cond.text_slot_start > cursor) {
      image_ids.insert(image_ids.end(), cond.text_slot_start - cursor, -1);
    }
    image_ids.insert(image_ids.end(), std::size_t{cond.latent_height} * cond.latent_width,
                     next_block++);
    cursor = cond.text_slot_start + cond.merged_tokens;
  }
  if (text_rows > cursor) {
    image_ids.insert(image_ids.end(), text_rows - cursor, -1);
  }
  image_ids.insert(image_ids.end(), std::size_t{target_height} * target_width, next_block);
  const std::size_t joint = image_ids.size();
  std::vector<float> mask(joint * joint, 0.0f);
  for (std::size_t q = 0; q < joint; ++q) {
    for (std::size_t k = q + 1; k < joint; ++k) {
      const bool same_block = image_ids[q] >= 0 && image_ids[q] == image_ids[k];
      if (!same_block) {
        mask[(q * joint) + k] = -INFINITY;
      }
    }
  }
  return mask;
}

std::vector<std::array<std::int32_t, 4>> ImageTextEditMRoPEPositions(
    std::uint32_t prompt_rows, std::span<const ConditionImageLayout> pre_drop_conds) {
  std::vector<std::array<std::int32_t, 4>> out;
  out.reserve(prompt_rows);
  std::uint32_t cursor = 0;
  std::int32_t position = 0;
  const auto emit_text = [&](std::uint32_t count) {
    for (std::uint32_t i = 0; i < count; ++i) {
      out.push_back({position, position, position, 0});
      ++position;
    }
  };
  for (const auto& cond : pre_drop_conds) {
    if (cond.text_slot_start > cursor) {
      emit_text(cond.text_slot_start - cursor);
    }
    const std::uint32_t mh = cond.latent_height / 2;
    const std::uint32_t mw = cond.latent_width / 2;
    for (std::uint32_t r = 0; r < mh; ++r) {
      for (std::uint32_t c = 0; c < mw; ++c) {
        out.push_back({position, position + static_cast<std::int32_t>(r),
                       position + static_cast<std::int32_t>(c), 0});
      }
    }
    position += static_cast<std::int32_t>(std::max<std::uint32_t>({1U, mh, mw}));
    cursor = cond.text_slot_start + cond.merged_tokens;
  }
  if (prompt_rows > cursor) {
    emit_text(prompt_rows - cursor);
  }
  return out;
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
  std::size_t img_rows = 0;
  std::size_t rows = 0;
  std::size_t total_floats = 0;
  if (__builtin_mul_overflow(std::size_t{height}, std::size_t{width}, &img_rows) ||
      __builtin_add_overflow(std::size_t{text_rows}, img_rows, &rows) ||
      __builtin_mul_overflow(rows, std::size_t{pairs}, &total_floats) ||
      __builtin_mul_overflow(total_floats, std::size_t{2}, &total_floats)) {
    return {};
  }
  std::vector<float> out(total_floats);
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
  std::size_t pixels = 0;
  std::size_t total_bytes = 0;
  if (__builtin_mul_overflow(std::size_t{height}, std::size_t{width}, &pixels) ||
      __builtin_mul_overflow(pixels, std::size_t{channels}, &total_bytes) ||
      decoded.size() < total_bytes) {
    return {};
  }
  std::vector<std::uint8_t> out(total_bytes);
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
  std::uint64_t req_pixels = 0;
  if (__builtin_mul_overflow(std::uint64_t{req_w}, std::uint64_t{req_h}, &req_pixels)) {
    return Refused("image dimensions overflow pixel count");
  }

  double s = 1.0;
  const auto dw = static_cast<double>(req_w);
  const auto dh = static_cast<double>(req_h);
  const double max_dim = std::max(dw, dh);
  const auto total_pixels = static_cast<double>(req_pixels);

  if (limits.max_side > 0 && max_dim > limits.max_side) {
    s = std::min(s, static_cast<double>(limits.max_side) / max_dim);
  }
  if (limits.max_pixels > 0 && req_pixels > limits.max_pixels) {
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

  std::uint32_t w_adjusted = std::max(limits.granule, (w_prime / limits.granule) * limits.granule);
  std::uint32_t h_adjusted = std::max(limits.granule, (h_prime / limits.granule) * limits.granule);
  if (limits.max_side > 0 && (w_adjusted > limits.max_side || h_adjusted > limits.max_side)) {
    return Refused("image size granule exceeds max_side");
  }
  std::uint64_t adj_pixels = 0;
  if (__builtin_mul_overflow(std::uint64_t{w_adjusted}, std::uint64_t{h_adjusted}, &adj_pixels) ||
      (limits.max_pixels > 0 && adj_pixels > limits.max_pixels)) {
    if (limits.max_pixels > 0 && w_adjusted > limits.granule &&
        std::uint64_t{w_adjusted - limits.granule} * h_adjusted <= limits.max_pixels) {
      w_adjusted -= limits.granule;
    } else if (limits.max_pixels > 0 && h_adjusted > limits.granule &&
               std::uint64_t{w_adjusted} * (h_adjusted - limits.granule) <= limits.max_pixels) {
      h_adjusted -= limits.granule;
    } else {
      return Refused("adjusted image dimensions exceed max_pixels");
    }
  }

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
  return base::EncodePng(pixels, channels, height, width);
}

std::expected<ImageHeaderInfo, std::string> InspectImageHeader(std::span<const std::uint8_t> bytes,
                                                               std::uint64_t max_bytes,
                                                               std::uint64_t max_pixels) {
  auto res = base::InspectImageHeader(bytes, max_bytes, max_pixels);
  if (!res.has_value()) {
    return Refused(std::move(res.error()));
  }
  return ImageHeaderInfo{
      .format = res->format,
      .width = res->width,
      .height = res->height,
      .channels = res->channels,
  };
}

}  // namespace llmp::model
