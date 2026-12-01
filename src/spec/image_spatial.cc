// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/image_spatial.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>

namespace llmp::spec {
namespace {
// The text encoder's tensors by structural role, in its list's order
// (model/image_pipeline.h TextEncoderTensors): the names are its mapping's,
// never matched here.
constexpr std::size_t kTextTensors = static_cast<std::size_t>(model::TextTensor::kCount);
const model::ImageTensor& TextOf(std::span<const model::ImageTensor> tensors, std::uint32_t layer,
                                 model::TextTensor role) {
  return tensors[static_cast<std::size_t>(model::TextGlobal::kCount) +
                 (std::size_t{layer} * kTextTensors) + static_cast<std::size_t>(role)];
}
const model::ImageTensor& TextGlobalOf(std::span<const model::ImageTensor> tensors,
                                       model::TextGlobal role) {
  return tensors[static_cast<std::size_t>(role)];
}
std::expected<std::uint64_t, std::string> TextBound(const model::ImageTextProfile& p,
                                                    std::uint64_t tensors) {
  const auto active = p.ActiveLayers();
  const auto extra = (p.hidden_layers.size() > 1 ? p.hidden_layers.size() - 1 : 0) +
                     (p.hidden_layer_interleave && p.hidden_layers.size() > 1 ? 1 : 0);
  const auto components = (std::uint64_t{active} * 2) + 2 + extra;
  if (!active || active > p.layers || components > kMaxComponents || tensors > 4096 ||
      (std::uint64_t{active} * kTextTensors) + 1 > tensors)
    return std::unexpected("text mapping exceeds component/source representation");
  return (4096 * components) + (1024 * tensors) + 65536;
}
}  // namespace

std::expected<std::uint64_t, std::string> ImageTextSpecBound(const model::ImageTextProfile& p) {
  return TextBound(p, (std::uint64_t{p.ActiveLayers()} * kTextTensors) +
                          static_cast<std::size_t>(model::TextGlobal::kCount));
}
std::expected<std::uint64_t, std::string> ImageTextSpecBound(
    const model::ImageTextProfile& p, std::span<const model::ImageTensor> tensors) {
  auto bound = TextBound(p, tensors.size());
  if (!bound) return std::unexpected(bound.error());
  for (const auto& tensor : tensors)
    if (tensor.name.empty() || tensor.name.size() > 256 || tensor.shape.empty() ||
        tensor.shape.size() > 4)
      return std::unexpected("text mapping source descriptor is unbounded");
  return bound;
}
std::expected<SpatialComposition, std::string> ImageTextSpec(
    const model::ImageTextProfile& p, std::uint32_t rows, std::uint32_t drop,
    std::span<const model::ImageTensor> tensors) {
  auto bound = ImageTextSpecBound(p, tensors);
  if (!bound) return std::unexpected(bound.error());
  const auto active = p.ActiveLayers();
  if (!rows || drop >= rows || !p.width || p.width > 65536 || !p.heads || !p.kv_heads ||
      p.heads % p.kv_heads || !p.head_dim || p.head_dim > 512 || p.head_dim % 2 ||
      std::uint64_t{p.heads} * p.head_dim > 65536 || !p.ffn || p.ffn > 65536 || !p.vocab ||
      !std::isfinite(p.rms_eps) || p.rms_eps <= 0 || p.rms_eps > 1 ||
      !std::isfinite(p.rope_theta) || p.rope_theta < 1 || p.rope_theta > 1e10)
    return std::unexpected("text source profile or prompt geometry differs");
  // Every required source is validated before any generated component
  // copies: the list's roles in order, their encodings and shapes.
  const auto required = model::TextEncoderTensors(p, {});
  if (required.size() != (std::uint64_t{active} * kTextTensors) + 1 ||
      tensors.size() != required.size())
    return std::unexpected("text source role inventory differs");
  for (std::size_t i = 0; i < required.size(); ++i)
    if (tensors[i].dtype != "BF16" || tensors[i].shape != required[i].shape)
      return std::unexpected("text source role encoding or geometry differs");
  Stage stage{.name = "text", .role = StageRole::kTextEncoder, .artifact = 0};
  stage.stream.width = p.width;
  stage.layers.emplace_back();
  SpatialComposition out{.spec = {.pipeline = PipelineKind::kImage, .stages = {std::move(stage)}},
                         .links = {},
                         .exports = {}};
  auto& components = out.spec.stages[0].layers[0].components;
  bool component_overflow = false;
  const auto add = [&](ComponentRef component, GraphLink link) -> std::uint16_t {
    if (components.size() >= kMaxComponents) {
      component_overflow = true;
      return 0;
    }
    components.push_back(std::move(component));
    out.links.push_back(link);
    return static_cast<std::uint16_t>(components.size());
  };
  auto current =
      add({.kind = "embedding.token",
           .version = 1,
           .weights = {{.role = "table",
                        .tensor = TextGlobalOf(tensors, model::TextGlobal::kEmbedding).name}}},
          {0, {}});
  std::vector<std::uint16_t> taps;
  taps.reserve(p.hidden_layers.size());
  for (std::uint32_t layer = 0; layer < active; ++layer) {
    using enum model::TextTensor;
    const auto name = [&](model::TextTensor role) { return TextOf(tensors, layer, role).name; };
    current = add({.kind = "attention.dense",
                   .version = 1,
                   .params = {{"eps", double{p.rms_eps}},
                              {"heads", std::int64_t{p.heads}},
                              {"key_dim", std::int64_t{p.head_dim}},
                              {"kv_heads", std::int64_t{p.kv_heads}},
                              {"placement", std::string("pre")},
                              {"qk_norm", true},
                              {"rope_base", double{p.rope_theta}},
                              {"rope_dims", std::int64_t{p.head_dim}},
                              {"rope_scale", 1.0},
                              {"rotation", std::string("neox")},
                              {"scale", 1.0 / std::sqrt(static_cast<double>(p.head_dim))},
                              {"scale_scores", true},
                              {"stateless", true},
                              {"value_dim", std::int64_t{p.head_dim}},
                              {"window", std::int64_t{0}}},
                   .weights = {{.role = "k", .tensor = name(kK)},
                               {.role = "k_norm", .tensor = name(kKNorm)},
                               {.role = "norm", .tensor = name(kInputNorm)},
                               {.role = "output", .tensor = name(kO)},
                               {.role = "q", .tensor = name(kQ)},
                               {.role = "q_norm", .tensor = name(kQNorm)},
                               {.role = "v", .tensor = name(kV)}}},
                  {.input = current, .auxiliary_port = 0, .carry_port = 1});
    current = add({.kind = "ffn.glu",
                   .version = 1,
                   .params = {{"activation", std::string("silu")},
                              {"eps", double{p.rms_eps}},
                              {"hidden", std::int64_t{p.ffn}},
                              {"placement", std::string("pre")}},
                   .weights = {{.role = "down", .tensor = name(kDown)},
                               {.role = "gate", .tensor = name(kGate)},
                               {.role = "norm", .tensor = name(kPostNorm)},
                               {.role = "up", .tensor = name(kUp)}}},
                  {current, {}});
    if (std::ranges::contains(p.hidden_layers, layer + 1)) taps.push_back(current);
  }
  if (!taps.empty()) {
    if (taps.size() != p.hidden_layers.size())
      return std::unexpected("text hidden_layers taps did not match active layers");
    current = taps[0];
    for (std::size_t t = 1; t < taps.size(); ++t) {
      current = add({.kind = "concat.spatial", .version = 1, .params = {{"axis", std::int64_t{2}}}},
                    {.input = current, .auxiliary = taps[t]});
    }
    if (p.hidden_layer_interleave && taps.size() > 1) {
      current = add({.kind = "reshape.spatial",
                     .version = 1,
                     .params = {{"interleave_groups", static_cast<std::int64_t>(taps.size())}}},
                    {.input = current});
    }
  }
  if (drop > 0 || p.hidden_layers.empty()) {
    current = add({.kind = "slice.spatial",
                   .version = 1,
                   .params = {{"start", std::int64_t{drop}},
                              {"rows", std::int64_t{rows - drop}},
                              {"input_rows", std::int64_t{rows}}}},
                  {current, {}});
  }
  if (component_overflow) return std::unexpected("text spec exceeds maximum component count");
  out.exports = {current};
  out.spec.stages[0].links = out.links;
  out.spec.stages[0].exports = out.exports;
  Canonicalize(out.spec);
  if (auto checked = Validate(out.spec); !checked) return std::unexpected(checked.error());
  return out;
}

std::expected<SpatialComposition, std::string> ImageVaeEncoderSpec(
    const model::ImageVaeEncoderProfile& p, std::uint32_t latent_height,
    std::uint32_t latent_width) {
  if (!p.in_channels || !p.base || !p.z_dim || p.dim_mult.empty() || !latent_height ||
      !latent_width)
    return std::unexpected("VAE encoder profile or latent dimensions are invalid");
  const std::uint64_t latent_rows = std::uint64_t{latent_height} * latent_width;
  if (latent_rows > INT32_MAX) return std::unexpected("VAE encoder latent rows overflow");

  Stage stage{.name = "vae_encoder", .role = StageRole::kVae, .artifact = 0};
  stage.stream.width = p.z_dim;
  stage.layers.emplace_back();
  SpatialComposition out{.spec = {.pipeline = PipelineKind::kImage, .stages = {std::move(stage)}},
                         .links = {},
                         .exports = {}};
  auto& components = out.spec.stages[0].layers[0].components;
  bool component_overflow = false;
  const auto add = [&](ComponentRef component, GraphLink link) -> std::uint16_t {
    if (components.size() >= kMaxComponents) {
      component_overflow = true;
      return 0;
    }
    components.push_back(std::move(component));
    out.links.push_back(link);
    return static_cast<std::uint16_t>(components.size());
  };
  const auto add_norm = [&](std::uint16_t in, std::uint32_t c, std::string name, bool silu,
                            std::int64_t rank = 4, std::int64_t axis = 3) {
    return add({.kind = "norm.channel",
                .version = 1,
                .params = {{"channels", std::int64_t{c}},
                           {"weight_rank", rank},
                           {"weight_axis", axis},
                           {"silu", silu}},
                .weights = {{.role = "weight", .tensor = std::move(name)}}},
               {.input = in});
  };
  const auto add_conv = [&](std::uint16_t in, std::uint32_t ic, std::uint32_t oc, std::int64_t k,
                            std::int64_t pad, const std::string& pfx, std::int64_t stride = 1,
                            std::int64_t pad_right = 0, std::int64_t pad_bottom = 0) {
    std::vector<Param> params{{"in_channels", std::int64_t{ic}},
                              {"out_channels", std::int64_t{oc}},
                              {"kernel", k},
                              {"padding", pad}};
    if (stride != 1) params.push_back({"stride", stride});
    if (pad_right != 0) params.push_back({"pad_right", pad_right});
    if (pad_bottom != 0) params.push_back({"pad_bottom", pad_bottom});
    return add({.kind = "conv.spatial",
                .version = 1,
                .params = std::move(params),
                .weights = {{.role = "kernel", .tensor = pfx + ".weight"},
                            {.role = "bias", .tensor = pfx + ".bias"}}},
               {.input = in});
  };
  const auto add_resnet = [&](std::uint16_t in, std::uint32_t ic, std::uint32_t oc,
                              const std::string& pfx) {
    auto h = add_norm(in, ic, pfx + ".norm1.gamma", true);
    h = add_conv(h, ic, oc, 3, 1, pfx + ".conv1");
    h = add_norm(h, oc, pfx + ".norm2.gamma", true);
    h = add_conv(h, oc, oc, 3, 1, pfx + ".conv2");
    std::uint16_t skip = in;
    if (ic != oc) skip = add_conv(in, ic, oc, 1, 0, pfx + ".conv_shortcut");
    return add({.kind = "residual.spatial", .version = 1}, {.input = h, .auxiliary = skip});
  };

  std::vector<std::uint32_t> dims;
  dims.reserve(p.dim_mult.size() + 1);
  dims.push_back(p.base);
  for (std::uint32_t m : p.dim_mult) {
    std::uint32_t dim = 0;
    if (m == 0 || __builtin_mul_overflow(p.base, m, &dim))
      return std::unexpected("VAE encoder channel width overflows");
    dims.push_back(dim);
  }
  std::uint32_t mid_qkv = 0;
  std::uint32_t two_z = 0;
  if (__builtin_mul_overflow(dims.back(), std::uint32_t{3}, &mid_qkv) ||
      __builtin_mul_overflow(p.z_dim, std::uint32_t{2}, &two_z))
    return std::unexpected("VAE encoder channel width overflows");

  std::uint16_t cur = add_conv(0, p.in_channels, dims[0], 3, 1, "encoder.conv_in");
  for (std::size_t i = 0; i < p.dim_mult.size(); ++i) {
    const std::uint16_t block_in = cur;
    std::uint32_t ic = dims[i];
    const std::uint32_t oc = dims[i + 1];
    for (std::uint32_t r = 0; r < p.res_blocks; ++r) {
      cur = add_resnet(cur, ic, oc, std::format("encoder.down_blocks.{}.resnets.{}", i, r));
      ic = oc;
    }
    const bool down = (i + 1 < p.dim_mult.size());
    if (down) {
      cur = add_conv(cur, oc, oc, 3, 0,
                     std::format("encoder.down_blocks.{}.downsampler.resample.1", i), 2, 1, 1);
    }
    const std::int64_t fs = down ? 2 : 1;
    const std::int64_t ft =
        (down && i < p.temporal_downsample.size() && p.temporal_downsample[i]) ? 2 : 1;
    cur = add({.kind = "residual.downsample",
               .version = 1,
               .params = {{"factor_s", fs}, {"factor_t", ft}}},
              {.input = cur, .auxiliary = block_in});
  }
  const std::uint32_t mid_c = dims.back();
  cur = add_resnet(cur, mid_c, mid_c, "encoder.mid_block.resnets.0");
  {
    const std::uint16_t attn_in = cur;
    auto h = add_norm(attn_in, mid_c, "encoder.mid_block.attentions.0.norm.gamma", false, 3, 2);
    h = add_conv(h, mid_c, mid_qkv, 1, 0, "encoder.mid_block.attentions.0.to_qkv");
    h = add({.kind = "attention.spatial", .version = 1}, {.input = h});
    h = add_conv(h, mid_c, mid_c, 1, 0, "encoder.mid_block.attentions.0.proj");
    cur = add({.kind = "residual.spatial", .version = 1}, {.input = h, .auxiliary = attn_in});
  }
  cur = add_resnet(cur, mid_c, mid_c, "encoder.mid_block.resnets.1");
  cur = add_norm(cur, mid_c, "encoder.norm_out.gamma", true);
  cur = add_conv(cur, mid_c, two_z, 3, 1, "encoder.conv_out");
  cur = add_conv(cur, two_z, two_z, 1, 0, "quant_conv");
  // mode(): take the first z_dim channels of [mean, logvar].
  cur = add({.kind = "slice.spatial",
             .version = 1,
             .params = {{"start", std::int64_t{0}},
                        {"rows", std::int64_t{p.z_dim}},
                        {"input_rows", std::int64_t{two_z}},
                        {"axis", std::int64_t{2}}}},
            {.input = cur});
  // Normalize (z - latents_mean) / latents_std via host port 0 ([1/std, -mean/std]).
  cur = add({.kind = "affine.channel", .version = 1}, {.input = cur, .auxiliary_port = 0});
  // Pack latents spatially: [latent_w, latent_h, z_dim, 1] -> [1, latent_h * latent_w, z_dim, 1].
  cur = add(
      {.kind = "reshape.spatial",
       .version = 1,
       .params = {{"width", std::int64_t{1}}, {"height", static_cast<std::int64_t>(latent_rows)}}},
      {.input = cur});

  if (component_overflow)
    return std::unexpected("VAE encoder spec exceeds maximum component count");
  out.exports = {cur};
  out.spec.stages[0].links = out.links;
  out.spec.stages[0].exports = out.exports;
  Canonicalize(out.spec);
  if (auto checked = Validate(out.spec); !checked) return std::unexpected(checked.error());
  return out;
}

std::expected<SpatialComposition, std::string> ImageVisionTowerSpec(
    const model::ImageVisionTowerProfile& p, std::uint32_t grid_height, std::uint32_t grid_width) {
  if (!p.depth || !p.width || !p.heads || !p.ffn || !p.patch_size || !p.spatial_merge ||
      !p.positions || !p.out_width || !grid_height || !grid_width ||
      grid_height % p.spatial_merge != 0 || grid_width % p.spatial_merge != 0)
    return std::unexpected("vision tower profile or grid dimensions are invalid");
  const auto side =
      static_cast<std::uint32_t>(std::lround(std::sqrt(static_cast<double>(p.positions))));
  if (std::uint64_t{side} * side != p.positions)
    return std::unexpected("vision tower position count must be a square");
  const std::uint64_t merged_tokens =
      std::uint64_t{grid_height / p.spatial_merge} * (grid_width / p.spatial_merge);
  std::uint64_t merge_sq = 0;
  std::uint64_t merged_width = 0;
  if (__builtin_mul_overflow(std::uint64_t{p.spatial_merge}, std::uint64_t{p.spatial_merge},
                             &merge_sq) ||
      __builtin_mul_overflow(std::uint64_t{p.width}, merge_sq, &merged_width))
    return std::unexpected("vision tower merged width overflows");

  Stage stage{.name = "vision", .role = StageRole::kEncoder, .artifact = 0};
  stage.stream.width = p.width;
  stage.layers.emplace_back();
  SpatialComposition out{.spec = {.pipeline = PipelineKind::kImage, .stages = {std::move(stage)}},
                         .links = {},
                         .exports = {}};
  auto& components = out.spec.stages[0].layers[0].components;
  bool component_overflow = false;
  const auto add = [&](ComponentRef component, GraphLink link) -> std::uint16_t {
    if (components.size() >= kMaxComponents) {
      component_overflow = true;
      return 0;
    }
    components.push_back(std::move(component));
    out.links.push_back(link);
    return static_cast<std::uint16_t>(components.size());
  };
  const auto add_ln = [&](std::uint16_t in, std::uint64_t w, const std::string& pfx) {
    return add(
        {.kind = "norm.layer",
         .version = 1,
         .params = {{"width", static_cast<std::int64_t>(w)}, {"eps", 1e-6}, {"planes", true}},
         .weights = {{.role = "weight", .tensor = pfx + ".weight"},
                     {.role = "bias", .tensor = pfx + ".bias"}}},
        {.input = in});
  };
  const auto add_proj = [&](std::uint16_t in, std::uint64_t ic, std::uint64_t oc,
                            const std::string& pfx, bool gelu = false) {
    std::vector<Param> params{{"in_channels", static_cast<std::int64_t>(ic)},
                              {"out_channels", static_cast<std::int64_t>(oc)},
                              {"bias", true}};
    if (gelu) params.push_back({"gelu", true});
    return add({.kind = "projection.spatial",
                .version = 1,
                .params = std::move(params),
                .weights = {{.role = "weight", .tensor = pfx + ".weight"},
                            {.role = "bias", .tensor = pfx + ".bias"}}},
               {.input = in});
  };

  std::uint16_t cur =
      add({.kind = "conv.spatial",
           .version = 1,
           .params = {{"in_channels", std::int64_t{p.in_channels}},
                      {"out_channels", std::int64_t{p.width}},
                      {"kernel", std::int64_t{p.patch_size}},
                      {"stride", std::int64_t{p.patch_size}},
                      {"padding", std::int64_t{0}},
                      {"temporal_kernel", std::int64_t{p.temporal_patch}},
                      {"temporal_sum", true}},
           .weights = {{.role = "kernel", .tensor = "model.visual.patch_embed.proj.weight"},
                       {.role = "bias", .tensor = "model.visual.patch_embed.proj.bias"}}},
          {.input = 0});
  cur = add({.kind = "embedding.position",
             .version = 1,
             .params = {{"channels", std::int64_t{p.width}},
                        {"positions", std::int64_t{p.positions}},
                        {"side", std::int64_t{side}}},
             .weights = {{.role = "table", .tensor = "model.visual.pos_embed.weight"}}},
            {.input = cur});

  std::vector<std::uint16_t> deepstack_exports;
  deepstack_exports.reserve(p.deepstack_layers.size());
  for (std::uint32_t b = 0; b < p.depth; ++b) {
    const auto pfx = std::format("model.visual.blocks.{}", b);
    auto h = add_ln(cur, p.width, pfx + ".norm1");
    h = add_proj(h, p.width, std::uint64_t{p.width} * 3, pfx + ".attn.qkv");
    h = add({.kind = "rope.spatial",
             .version = 1,
             .params = {{"heads", std::int64_t{p.heads}},
                        {"base", 10000.0},
                        {"layout", std::string("vision")},
                        {"qkv", true}}},
            {.input = h});
    h = add(
        {.kind = "attention.spatial", .version = 1, .params = {{"heads", std::int64_t{p.heads}}}},
        {.input = h});
    h = add_proj(h, p.width, p.width, pfx + ".attn.proj");
    cur = add({.kind = "residual.spatial", .version = 1}, {.input = h, .auxiliary = cur});
    h = add_ln(cur, p.width, pfx + ".norm2");
    h = add_proj(h, p.width, p.ffn, pfx + ".mlp.linear_fc1", true);
    h = add_proj(h, p.ffn, p.width, pfx + ".mlp.linear_fc2");
    cur = add({.kind = "residual.spatial", .version = 1}, {.input = h, .auxiliary = cur});

    const auto ds_it = std::ranges::find(p.deepstack_layers, b);
    if (ds_it != p.deepstack_layers.end()) {
      const auto ds_idx = static_cast<std::size_t>(ds_it - p.deepstack_layers.begin());
      const auto ds_pfx = std::format("model.visual.deepstack_merger_list.{}", ds_idx);
      // use_postshuffle_norm = True: merge 2x2 first, then LayerNorm(merged_width).
      auto ds = add({.kind = "merge.spatial",
                     .version = 1,
                     .params = {{"kernel", std::int64_t{p.spatial_merge}}}},
                    {.input = cur});
      ds = add_ln(ds, merged_width, ds_pfx + ".norm");
      ds = add_proj(ds, merged_width, merged_width, ds_pfx + ".linear_fc1");
      ds = add({.kind = "activation.elementwise",
                .version = 1,
                .params = {{"activation", std::string("gelu_erf")}}},
               {.input = ds});
      ds = add_proj(ds, merged_width, p.out_width, ds_pfx + ".linear_fc2");
      ds = add({.kind = "reshape.spatial",
                .version = 1,
                .params = {{"width", std::int64_t{1}},
                           {"height", static_cast<std::int64_t>(merged_tokens)}}},
               {.input = ds});
      deepstack_exports.push_back(ds);
    }
  }
  // Final merger (use_postshuffle_norm = False: LayerNorm(width) before 2x2 merge).
  auto final_h = add_ln(cur, p.width, "model.visual.merger.norm");
  final_h = add({.kind = "merge.spatial",
                 .version = 1,
                 .params = {{"kernel", std::int64_t{p.spatial_merge}}}},
                {.input = final_h});
  final_h = add_proj(final_h, merged_width, merged_width, "model.visual.merger.linear_fc1");
  final_h = add({.kind = "activation.elementwise",
                 .version = 1,
                 .params = {{"activation", std::string("gelu_erf")}}},
                {.input = final_h});
  final_h = add_proj(final_h, merged_width, p.out_width, "model.visual.merger.linear_fc2");
  final_h = add({.kind = "reshape.spatial",
                 .version = 1,
                 .params = {{"width", std::int64_t{1}},
                            {"height", static_cast<std::int64_t>(merged_tokens)}}},
                {.input = final_h});

  if (component_overflow)
    return std::unexpected("vision tower spec exceeds maximum component count");
  out.exports.push_back(final_h);
  for (const auto ds : deepstack_exports) out.exports.push_back(ds);
  out.spec.stages[0].links = out.links;
  out.spec.stages[0].exports = out.exports;
  Canonicalize(out.spec);
  if (auto checked = Validate(out.spec); !checked) return std::unexpected(checked.error());
  return out;
}

std::expected<SpatialComposition, std::string> ImageTextEditSpec(
    const model::ImageTextProfile& p, std::uint32_t rows, std::uint32_t drop,
    std::span<const model::ImageTensor> tensors,
    std::span<const model::ConditionImageLayout> pre_drop_conds) {
  if (pre_drop_conds.empty()) return ImageTextSpec(p, rows, drop, tensors);
  auto bound = ImageTextSpecBound(p, tensors);
  if (!bound) return std::unexpected(bound.error());
  const auto active = p.ActiveLayers();
  if (!rows || drop >= rows || !p.width || p.width > 65536 || !p.heads || !p.kv_heads ||
      p.heads % p.kv_heads || p.head_dim != 128 || std::uint64_t{p.heads} * p.head_dim > 65536 ||
      !p.ffn || p.ffn > 65536 || !p.vocab || !std::isfinite(p.rms_eps) || p.rms_eps <= 0 ||
      p.rms_eps > 1 || !std::isfinite(p.rope_theta) || p.rope_theta < 1 || p.rope_theta > 1e10)
    return std::unexpected("text edit source profile or prompt geometry differs");
  const auto required = model::TextEncoderTensors(p, {});
  if (required.size() != (std::uint64_t{active} * kTextTensors) + 1 ||
      tensors.size() < required.size())
    return std::unexpected("text edit source role inventory differs");
  for (std::size_t i = 0; i < required.size(); ++i)
    if (tensors[i].dtype != "BF16" || tensors[i].shape != required[i].shape)
      return std::unexpected("text edit source role encoding or geometry differs");
  if (pre_drop_conds.size() > (std::numeric_limits<std::uint16_t>::max() - 2) / 4)
    return std::unexpected("text edit condition image count exceeds auxiliary port range");
  std::uint64_t prev_end = 0;
  for (const auto& c : pre_drop_conds) {
    const std::uint64_t end = std::uint64_t{c.text_slot_start} + c.merged_tokens;
    if (c.merged_tokens == 0 || c.text_slot_start < prev_end || end > rows)
      return std::unexpected("text edit condition image span lies outside prompt rows");
    prev_end = end;
  }

  Stage stage{.name = "text_edit", .role = StageRole::kTextEncoder, .artifact = 0};
  stage.stream.width = p.width;
  stage.layers.emplace_back();
  SpatialComposition out{.spec = {.pipeline = PipelineKind::kImage, .stages = {std::move(stage)}},
                         .links = {},
                         .exports = {}};
  auto& components = out.spec.stages[0].layers[0].components;
  bool component_overflow = false;
  const auto add = [&](ComponentRef component, GraphLink link) -> std::uint16_t {
    if (components.size() >= kMaxComponents) {
      component_overflow = true;
      return 0;
    }
    components.push_back(std::move(component));
    out.links.push_back(link);
    return static_cast<std::uint16_t>(components.size());
  };
  const auto slice_rows = [&](std::uint16_t src, std::uint32_t start, std::uint32_t count) {
    return add({.kind = "slice.spatial",
                .version = 1,
                .params = {{"start", std::int64_t{start}},
                           {"rows", std::int64_t{count}},
                           {"input_rows", std::int64_t{rows}}}},
               {.input = src});
  };
  const auto concat_rows = [&](std::uint16_t a, std::uint16_t b) {
    return add({.kind = "concat.spatial", .version = 1, .params = {{"axis", std::int64_t{1}}}},
               {.input = a, .auxiliary = b});
  };
  const auto concat_port = [&](std::uint16_t a, std::uint16_t port) {
    return add({.kind = "concat.spatial", .version = 1, .params = {{"axis", std::int64_t{1}}}},
               {.input = a, .auxiliary_port = port});
  };

  auto current =
      add({.kind = "embedding.token",
           .version = 1,
           .weights = {{.role = "table",
                        .tensor = TextGlobalOf(tensors, model::TextGlobal::kEmbedding).name}}},
          {.input = 0});

  // Splice vision embeddings (aux ports 2 + 4*k) into each <|image_pad|> span.
  {
    const std::uint16_t base = current;
    std::optional<std::uint16_t> built;
    std::uint32_t cursor = 0;
    for (std::size_t k = 0; k < pre_drop_conds.size(); ++k) {
      const auto& c = pre_drop_conds[k];
      if (c.text_slot_start > cursor) {
        auto seg = slice_rows(base, cursor, c.text_slot_start - cursor);
        built = built ? concat_rows(*built, seg) : seg;
      }
      const auto vis_port = static_cast<std::uint16_t>(2 + (4 * k));
      if (built) {
        built = concat_port(*built, vis_port);
      } else {
        auto seg = add({.kind = "slice.spatial",
                        .version = 1,
                        .params = {{"start", std::int64_t{0}},
                                   {"rows", std::int64_t{c.merged_tokens}},
                                   {"input_rows", std::int64_t{c.merged_tokens}}}},
                       {.input_port = vis_port});
        built = seg;
      }
      cursor = c.text_slot_start + c.merged_tokens;
    }
    if (rows > cursor) {
      auto seg = slice_rows(base, cursor, rows - cursor);
      built = built ? concat_rows(*built, seg) : seg;
    }
    current = *built;
  }

  std::vector<std::uint16_t> taps;
  taps.reserve(p.hidden_layers.size());
  for (std::uint32_t layer = 0; layer < active; ++layer) {
    using enum model::TextTensor;
    const auto name = [&](model::TextTensor role) { return TextOf(tensors, layer, role).name; };
    current = add({.kind = "attention.dense",
                   .version = 1,
                   .params = {{"eps", double{p.rms_eps}},
                              {"heads", std::int64_t{p.heads}},
                              {"key_dim", std::int64_t{p.head_dim}},
                              {"kv_heads", std::int64_t{p.kv_heads}},
                              {"placement", std::string("pre")},
                              {"qk_norm", true},
                              {"rope_base", double{p.rope_theta}},
                              {"rope_dims", std::int64_t{p.head_dim}},
                              {"rope_scale", 1.0},
                              {"rope_sections", std::vector<std::int64_t>{24, 20, 20, 0}},
                              {"rotation", std::string("neox")},
                              {"scale", 1.0 / std::sqrt(static_cast<double>(p.head_dim))},
                              {"scale_scores", true},
                              {"stateless", true},
                              {"value_dim", std::int64_t{p.head_dim}},
                              {"window", std::int64_t{0}}},
                   .weights = {{.role = "k", .tensor = name(kK)},
                               {.role = "k_norm", .tensor = name(kKNorm)},
                               {.role = "norm", .tensor = name(kInputNorm)},
                               {.role = "output", .tensor = name(kO)},
                               {.role = "q", .tensor = name(kQ)},
                               {.role = "q_norm", .tensor = name(kQNorm)},
                               {.role = "v", .tensor = name(kV)}}},
                  {.input = current, .auxiliary_port = 0, .carry_port = 1});
    current = add({.kind = "ffn.glu",
                   .version = 1,
                   .params = {{"activation", std::string("silu")},
                              {"eps", double{p.rms_eps}},
                              {"hidden", std::int64_t{p.ffn}},
                              {"placement", std::string("pre")}},
                   .weights = {{.role = "down", .tensor = name(kDown)},
                               {.role = "gate", .tensor = name(kGate)},
                               {.role = "norm", .tensor = name(kPostNorm)},
                               {.role = "up", .tensor = name(kUp)}}},
                  {.input = current});
    // Qwen3-VL DeepStack: add deepstack_embeds[layer] at <|image_pad|> spans for layers 0..2.
    if (layer < 3) {
      const std::uint16_t base = current;
      std::optional<std::uint16_t> built;
      std::uint32_t cursor = 0;
      for (std::size_t k = 0; k < pre_drop_conds.size(); ++k) {
        const auto& c = pre_drop_conds[k];
        if (c.text_slot_start > cursor) {
          auto seg = slice_rows(base, cursor, c.text_slot_start - cursor);
          built = built ? concat_rows(*built, seg) : seg;
        }
        auto img_slice = slice_rows(base, c.text_slot_start, c.merged_tokens);
        const auto ds_port = static_cast<std::uint16_t>(2 + (4 * k) + 1 + layer);
        auto injected = add({.kind = "residual.spatial", .version = 1},
                            {.input = img_slice, .auxiliary_port = ds_port});
        built = built ? concat_rows(*built, injected) : injected;
        cursor = c.text_slot_start + c.merged_tokens;
      }
      if (rows > cursor) {
        auto seg = slice_rows(base, cursor, rows - cursor);
        built = built ? concat_rows(*built, seg) : seg;
      }
      current = *built;
    }
    if (std::ranges::contains(p.hidden_layers, layer + 1)) taps.push_back(current);
  }
  if (!taps.empty()) {
    if (taps.size() != p.hidden_layers.size())
      return std::unexpected("text edit hidden_layers taps did not match active layers");
    current = taps[0];
    for (std::size_t t = 1; t < taps.size(); ++t) {
      current = add({.kind = "concat.spatial", .version = 1, .params = {{"axis", std::int64_t{2}}}},
                    {.input = current, .auxiliary = taps[t]});
    }
    if (p.hidden_layer_interleave && taps.size() > 1) {
      current = add({.kind = "reshape.spatial",
                     .version = 1,
                     .params = {{"interleave_groups", static_cast<std::int64_t>(taps.size())}}},
                    {.input = current});
    }
  }
  if (drop > 0 || p.hidden_layers.empty()) {
    current = add({.kind = "slice.spatial",
                   .version = 1,
                   .params = {{"start", std::int64_t{drop}},
                              {"rows", std::int64_t{rows - drop}},
                              {"input_rows", std::int64_t{rows}}}},
                  {.input = current});
  }
  if (component_overflow) return std::unexpected("text edit spec exceeds maximum component count");
  out.exports = {current};
  out.spec.stages[0].links = out.links;
  out.spec.stages[0].exports = out.exports;
  Canonicalize(out.spec);
  if (auto checked = Validate(out.spec); !checked) return std::unexpected(checked.error());
  return out;
}

std::expected<SpatialComposition, std::string> ImageDenoiserEditSpec(
    const model::ImageDenoiserProfile& p, const model::ImageDenoiserNames& names,
    std::uint32_t text_rows, std::span<const model::ConditionImageLayout> post_drop_conds,
    std::uint32_t target_rows) {
  if (!p.blocks || !p.heads || !p.head_dim || !p.width || !p.mlp || !p.in_channels ||
      !p.out_channels || !p.context || !p.timestep_dim || !text_rows || !target_rows)
    return std::unexpected("denoiser edit profile or geometry is invalid");
  if (post_drop_conds.size() > std::numeric_limits<std::uint16_t>::max() - 5)
    return std::unexpected("denoiser edit condition image count exceeds auxiliary port range");
  std::uint64_t cursor = 0;
  std::uint64_t prefix_rows = 0;
  for (const auto& c : post_drop_conds) {
    const std::uint64_t end = std::uint64_t{c.text_slot_start} + c.merged_tokens;
    if (c.merged_tokens == 0 || c.text_slot_start < cursor || end > text_rows)
      return std::unexpected("denoiser edit condition image span lies outside text rows");
    const std::uint64_t cond_latents = std::uint64_t{c.latent_height} * c.latent_width;
    if (__builtin_add_overflow(prefix_rows, c.text_slot_start - cursor, &prefix_rows) ||
        __builtin_add_overflow(prefix_rows, cond_latents, &prefix_rows))
      return std::unexpected("denoiser edit prefix rows overflow");
    cursor = end;
  }
  std::uint64_t joint_rows = 0;
  if (__builtin_add_overflow(prefix_rows, text_rows - cursor, &prefix_rows) ||
      __builtin_add_overflow(prefix_rows, target_rows, &joint_rows) || joint_rows > INT32_MAX)
    return std::unexpected("denoiser edit joint rows overflow");

  const auto named = [](std::string_view pattern, std::uint32_t layer) {
    std::string out(pattern);
    if (const auto pos = out.find("{layer}"); pos != std::string::npos) {
      out.replace(pos, 7, std::to_string(layer));
    }
    return out;
  };
  const auto global_name = [&](model::DenoiserGlobal g) {
    return std::string(names.globals[static_cast<std::size_t>(g)]);
  };
  const auto block_name = [&](model::BlockTensor t, std::uint32_t layer) {
    return named(names.block[static_cast<std::size_t>(t)], layer);
  };

  Stage stage{.name = "flow_edit", .role = StageRole::kDenoiser, .artifact = 0};
  stage.stream.width = p.width;
  stage.layers.emplace_back();
  SpatialComposition out{.spec = {.pipeline = PipelineKind::kImage, .stages = {std::move(stage)}},
                         .links = {},
                         .exports = {}};
  auto& components = out.spec.stages[0].layers[0].components;
  bool component_overflow = false;
  const auto add = [&](ComponentRef component, GraphLink link) -> std::uint16_t {
    if (components.size() >= kMaxComponents) {
      component_overflow = true;
      return 0;
    }
    components.push_back(std::move(component));
    out.links.push_back(link);
    return static_cast<std::uint16_t>(components.size());
  };

  // Timestep embedding & shared modulation (aux port 1 = timestep sinusoid).
  const auto t0 =
      add({.kind = "projection.spatial",
           .version = 1,
           .params = {{"in_channels", std::int64_t{p.timestep_dim}},
                      {"out_channels", std::int64_t{p.width}},
                      {"silu", true}},
           .weights = {{.role = "weight", .tensor = global_name(model::DenoiserGlobal::kTime1)}}},
          {.input_port = 1});
  const auto t1 =
      add({.kind = "projection.spatial",
           .version = 1,
           .params = {{"in_channels", std::int64_t{p.width}},
                      {"out_channels", std::int64_t{p.width}},
                      {"silu", true}},
           .weights = {{.role = "weight", .tensor = global_name(model::DenoiserGlobal::kTime2)}}},
          {.input = t0});
  const auto t2 = add(
      {.kind = "projection.spatial",
       .version = 1,
       .params = {{"in_channels", std::int64_t{p.width}},
                  {"out_channels", static_cast<std::int64_t>(std::uint64_t{p.width} * 4)},
                  {"silu", false}},
       .weights = {{.role = "weight", .tensor = global_name(model::DenoiserGlobal::kModulation)}}},
      {.input = t1});
  const auto t3 =
      add({.kind = "projection.spatial",
           .version = 1,
           .params = {{"in_channels", std::int64_t{p.width}},
                      {"out_channels", std::int64_t{p.width}},
                      {"silu", false}},
           .weights = {{.role = "weight", .tensor = global_name(model::DenoiserGlobal::kNormOut)}}},
          {.input = t1});

  // Text projection on primary input (0).
  const auto txt_norm =
      add({.kind = "norm.rms",
           .version = 1,
           .params = {{"channels", std::int64_t{p.context}},
                      {"eps", double{p.eps}},
                      {"norm_zero_centered", true}},
           .weights = {{.role = "weight", .tensor = global_name(model::DenoiserGlobal::kTxtNorm)}}},
          {.input = 0});
  const auto txt_in =
      add({.kind = "projection.spatial",
           .version = 1,
           .params = {{"in_channels", std::int64_t{p.context}},
                      {"out_channels", std::int64_t{p.width}},
                      {"gelu", true}},
           .weights = {{.role = "weight", .tensor = global_name(model::DenoiserGlobal::kTxtIn)}}},
          {.input = txt_norm});
  const auto txt_out =
      add({.kind = "projection.spatial",
           .version = 1,
           .params = {{"in_channels", std::int64_t{p.width}},
                      {"out_channels", std::int64_t{p.width}},
                      {"gelu", false}},
           .weights = {{.role = "weight", .tensor = global_name(model::DenoiserGlobal::kTxtOut)}}},
          {.input = txt_in});

  // Target latent (aux port 0) and condition latents (aux ports 5 + k) projected by img_in.
  const auto target_latent = add({.kind = "slice.spatial",
                                  .version = 1,
                                  .params = {{"start", std::int64_t{0}},
                                             {"rows", std::int64_t{target_rows}},
                                             {"input_rows", std::int64_t{target_rows}}}},
                                 {.input_port = 0});
  const auto target_img_in =
      add({.kind = "projection.spatial",
           .version = 1,
           .params = {{"in_channels", std::int64_t{p.in_channels}},
                      {"out_channels", std::int64_t{p.width}},
                      {"gelu", false}},
           .weights = {{.role = "weight", .tensor = global_name(model::DenoiserGlobal::kImgIn)}}},
          {.input = target_latent});

  // Interleave non-image-pad text slices with img_in(cond_latents[k]), then append target_img_in.
  std::optional<std::uint16_t> joint;
  const auto append = [&](std::uint16_t seg) {
    if (!joint) {
      joint = seg;
    } else {
      joint = add({.kind = "concat.spatial", .version = 1, .params = {{"axis", std::int64_t{1}}}},
                  {.input = *joint, .auxiliary = seg});
    }
  };
  std::uint32_t splice_cursor = 0;
  for (std::size_t k = 0; k < post_drop_conds.size(); ++k) {
    const auto& c = post_drop_conds[k];
    if (c.text_slot_start > splice_cursor) {
      append(add({.kind = "slice.spatial",
                  .version = 1,
                  .params = {{"start", std::int64_t{splice_cursor}},
                             {"rows", std::int64_t{c.text_slot_start - splice_cursor}},
                             {"input_rows", std::int64_t{text_rows}}}},
                 {.input = txt_out}));
    }
    const auto cond_port = static_cast<std::uint16_t>(5 + k);
    const auto cond_proj =
        add({.kind = "projection.spatial",
             .version = 1,
             .params = {{"in_channels", std::int64_t{p.in_channels}},
                        {"out_channels", std::int64_t{p.width}},
                        {"gelu", false}},
             .weights = {{.role = "weight", .tensor = global_name(model::DenoiserGlobal::kImgIn)}}},
            {.input_port = cond_port});
    append(cond_proj);
    splice_cursor = c.text_slot_start + c.merged_tokens;
  }
  if (text_rows > splice_cursor) {
    append(add({.kind = "slice.spatial",
                .version = 1,
                .params = {{"start", std::int64_t{splice_cursor}},
                           {"rows", std::int64_t{text_rows - splice_cursor}},
                           {"input_rows", std::int64_t{text_rows}}}},
               {.input = txt_out}));
  }
  append(target_img_in);
  const std::uint16_t joint_id = joint.value_or(target_img_in);

  // Per-quarter conditioning: prefix_rows modulated at t = 0, target_rows at t.
  std::array<std::uint16_t, 4> cond{};
  for (std::uint32_t q = 0; q < 4; ++q) {
    cond[q] = add({.kind = "condition.rows",
                   .version = 1,
                   .params = {{"quarter", std::int64_t{q}},
                              {"prefix_rows", static_cast<std::int64_t>(prefix_rows)}}},
                  {.input = joint_id, .auxiliary = t2});
  }

  std::uint16_t stream = joint_id;
  for (std::uint32_t b = 0; b < p.blocks; ++b) {
    using enum model::BlockTensor;
    const auto a0 = add({.kind = "norm.adaptive",
                         .version = 1,
                         .params = {{"side", std::string("scale")}, {"eps", double{p.eps}}}},
                        {.input = stream, .auxiliary = cond[0]});
    const auto attn = add({.kind = "attention.dense",
                           .version = 1,
                           .params = {{"eps", double{p.eps}},
                                      {"heads", std::int64_t{p.heads}},
                                      {"key_dim", std::int64_t{p.head_dim}},
                                      {"kv_heads", std::int64_t{p.heads}},
                                      {"placement", std::string("bare")},
                                      {"qk_norm", true},
                                      {"rope_axis0", std::int64_t{p.rope_axes[0]}},
                                      {"rope_axis1", std::int64_t{p.rope_axes[1]}},
                                      {"rope_axis2", std::int64_t{p.rope_axes[2]}},
                                      {"rope_base", double{p.rope_theta}},
                                      {"rope_dims", std::int64_t{p.head_dim}},
                                      {"rope_scale", 1.0},
                                      {"rotation", std::string("normal")},
                                      {"scale", 1.0 / std::sqrt(static_cast<double>(p.head_dim))},
                                      {"scale_scores", true},
                                      {"stateless", true},
                                      {"value_dim", std::int64_t{p.head_dim}},
                                      {"window", std::int64_t{0}}},
                           .weights = {{.role = "k", .tensor = block_name(kK, b)},
                                       {.role = "k_norm", .tensor = block_name(kKNorm, b)},
                                       {.role = "output", .tensor = block_name(kOut, b)},
                                       {.role = "q", .tensor = block_name(kQ, b)},
                                       {.role = "q_norm", .tensor = block_name(kQNorm, b)},
                                       {.role = "v", .tensor = block_name(kV, b)}}},
                          {.input = a0, .auxiliary_port = 2, .carry_port = 3});
    const auto r0 =
        add({.kind = "residual.gated", .version = 1, .params = {{"side", std::string("gate")}}},
            {.input = attn, .auxiliary = cond[1], .carry = stream});
    const auto a1 = add({.kind = "norm.adaptive",
                         .version = 1,
                         .params = {{"side", std::string("scale")}, {"eps", double{p.eps}}}},
                        {.input = r0, .auxiliary = cond[2]});
    const auto mlp = add({.kind = "ffn.glu",
                          .version = 1,
                          .params = {{"activation", std::string("silu")},
                                     {"eps", double{p.eps}},
                                     {"hidden", std::int64_t{p.mlp}},
                                     {"placement", std::string("bare")}},
                          .weights = {{.role = "down", .tensor = block_name(kMlpOut, b)},
                                      {.role = "gate", .tensor = block_name(kGate, b)},
                                      {.role = "up", .tensor = block_name(kProj, b)}}},
                         {.input = a1});
    stream =
        add({.kind = "residual.gated", .version = 1, .params = {{"side", std::string("gate")}}},
            {.input = mlp, .auxiliary = cond[3], .carry = r0});
  }

  const auto img_out = add({.kind = "slice.spatial",
                            .version = 1,
                            .params = {{"start", static_cast<std::int64_t>(prefix_rows)},
                                       {"rows", std::int64_t{target_rows}},
                                       {"input_rows", static_cast<std::int64_t>(joint_rows)}}},
                           {.input = stream});
  const auto scale = add({.kind = "condition.rows",
                          .version = 1,
                          .params = {{"quarter", std::int64_t{0}},
                                     {"quarters", std::int64_t{1}},
                                     {"prefix_rows", std::int64_t{0}}}},
                         {.input = img_out, .auxiliary = t3});
  const auto norm_out = add({.kind = "norm.adaptive",
                             .version = 1,
                             .params = {{"side", std::string("scale")}, {"eps", double{p.eps}}}},
                            {.input = img_out, .auxiliary = scale});
  const auto noise =
      add({.kind = "projection.spatial",
           .version = 1,
           .params = {{"in_channels", std::int64_t{p.width}},
                      {"out_channels", std::int64_t{p.out_channels}},
                      {"gelu", false}},
           .weights = {{.role = "weight", .tensor = global_name(model::DenoiserGlobal::kProjOut)}}},
          {.input = norm_out});
  const auto euler = add({.kind = "residual.scaled", .version = 1},
                         {.input = noise, .auxiliary_port = 4, .carry = target_latent});

  if (component_overflow)
    return std::unexpected("denoiser edit spec exceeds maximum component count");
  out.exports = {noise, euler};
  out.spec.stages[0].links = out.links;
  out.spec.stages[0].exports = out.exports;
  Canonicalize(out.spec);
  if (auto checked = Validate(out.spec); !checked) return std::unexpected(checked.error());
  return out;
}

}  // namespace llmp::spec
