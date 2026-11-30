// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "components/defs.h"
#include "components/spatial.h"
#include "components/spatial_stream.h"

namespace llmp::components::defs {
namespace {
std::optional<std::uint64_t> Count(SpatialShape s) { return SpatialElements(s); }
std::expected<std::vector<RoleShape>, std::string> NoRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("spatial blocks require a layer");
  return std::vector<RoleShape>{};
}
std::expected<FragmentOut, std::string> AddTokenEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  const auto other = f.carry.valid() ? f.carry : f.Side("residual");
  if (!f.stream.valid() || !other.valid() ||
      f.b.tensor(f.stream).format != f.b.tensor(other).format ||
      f.b.tensor(f.stream).segment != f.b.tensor(other).segment)
    return std::unexpected("spatial residual requires equal owner-local operand geometry");
  return FragmentOut{.stream = f.b.Add(f.stream, other)};
}
std::expected<void, std::string> AddTokenReference(RefIO& io) {
  const auto& other = !io.carry.empty() ? io.carry : io.side;
  if (io.stream.empty() || other.size() != io.stream.size() || !io.weights.empty())
    return std::unexpected("spatial residual reference sizes differ");
  for (std::size_t i = 0; i < io.stream.size(); ++i) io.stream[i] += other[i];
  return {};
}
constexpr std::array kDupParams{
    ParamSpec{.name = "factor_t", .type = ParamType::kInt, .least = 1, .most = 2}};
std::expected<SpatialShape, std::string> DupShape(const Instance& in, SpatialShape x,
                                                  std::optional<SpatialShape> auxiliary) {
  if (!Count(x) || !auxiliary || !Count(*auxiliary) || x.images != 1 || auxiliary->images != 1 ||
      x.width != 2 * auxiliary->width || x.height != 2 * auxiliary->height ||
      (x.channels * 4 * static_cast<std::uint64_t>(in.params.Int("factor_t"))) %
          auxiliary->channels)
    return std::unexpected("duplicate-up residual requires complete last-frame source geometry");
  return x;
}
std::expected<SpatialValue, std::string> DupEmit(SpatialFragment& f) {
  auto shape =
      DupShape(f.instance, f.shape, f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!shape || !f.auxiliary || !f.weights.empty())
    return std::unexpected("duplicate-up residual operands differ");
  const std::array inputs{f.input, f.auxiliary->tensor};
  const ir::DupUpParams params{.factor_t =
                                   static_cast<std::uint32_t>(f.instance.params.Int("factor_t"))};
  return SpatialValue{f.builder.Fused(ir::FusedKind::kDupUpAdd, inputs, params).ids[0], *shape};
}
std::expected<void, std::string> DupReference(SpatialRefIO& io) {
  auto shape = DupShape(io.instance, io.shape, io.auxiliary_shape);
  const auto shape_elems = shape ? Count(*shape) : std::nullopt;
  const auto aux_elems = io.auxiliary_shape ? Count(*io.auxiliary_shape) : std::nullopt;
  if (!shape || !shape_elems || !aux_elems || io.input.size() != *shape_elems ||
      io.auxiliary.size() != *aux_elems || !io.kernel.empty() || !io.bias.empty())
    return std::unexpected("duplicate-up residual reference sizes differ");
  const auto sc = *io.auxiliary_shape;
  const auto ft = static_cast<std::uint64_t>(io.instance.params.Int("factor_t"));
  const auto repeats = shape->channels * ft * 4 / sc.channels;
  std::vector<double> out(io.input.size());
  for (std::uint64_t c = 0; c < shape->channels; ++c)
    for (std::uint64_t y = 0; y < shape->height; ++y)
      for (std::uint64_t x = 0; x < shape->width; ++x) {
        const auto index = x + (shape->width * (y + (shape->height * c)));
        const auto source_channel =
            ((((((c * ft) + ft - 1) * 2) + (y % 2)) * 2) + (x % 2)) / repeats;
        out[index] = io.input[index] +
                     io.auxiliary[(x / 2) + (sc.width * ((y / 2) + (sc.height * source_channel)))];
      }
  io.output = std::move(out);
  return {};
}
// `blocks` > 0 (slice P6a-2e): the rows are independent sequences of
// `blocks` steps each, stored block-major (row f + F j sequence f's step
// j of F · blocks), each attending only within itself, its mask (when
// given) one sequence's [blocks, blocks] (mask.causal's `blocks`): the
// scores are [blocks, blocks] a sequence, never [F · blocks]^2. It runs as
// plain F32 products and a softmax (no Attention op: the F16-operand site
// applies to the unblocked form only).
constexpr std::array<std::string_view, 2> kRopeModeChoices{"normal", "imrope"};
constexpr std::array kAttentionParams{ParamSpec{.name = "blocks",
                                                .type = ParamType::kInt,
                                                .required = false,
                                                .least = 0,
                                                .most = 1 << 16,
                                                .fallback = 0},
                                      ParamSpec{.name = "heads",
                                                .type = ParamType::kInt,
                                                .required = false,
                                                .least = 1,
                                                .most = 65536,
                                                .fallback = 1},
                                      ParamSpec{.name = "kv_heads",
                                                .type = ParamType::kInt,
                                                .required = false,
                                                .least = 0,
                                                .most = 65536,
                                                .fallback = 0},
                                      // The scores' scale; 0: 1 / sqrt(head width).
                                      // A ViT with per-head q and k norms scales
                                      // by 1 (Gemma 4's: llama.cpp gemma4v's
                                      // kq_scale, HF's scaling).
                                      ParamSpec{.name = "scale",
                                                .type = ParamType::kReal,
                                                .required = false,
                                                .least = 0.0,
                                                .most = 1.0e6,
                                                .fallback = 0.0},
                                      // Optional multi-axis normal RoPE on Q and K (positions on
                                      // I32 carry [pixels, axes, 1, 1], axes = count of non-zero
                                      // rope_axis* up to 4).
                                      ParamSpec{.name = "rope_axis0",
                                                .type = ParamType::kInt,
                                                .required = false,
                                                .least = 0,
                                                .most = 512,
                                                .fallback = 0},
                                      ParamSpec{.name = "rope_axis1",
                                                .type = ParamType::kInt,
                                                .required = false,
                                                .least = 0,
                                                .most = 512,
                                                .fallback = 0},
                                      ParamSpec{.name = "rope_axis2",
                                                .type = ParamType::kInt,
                                                .required = false,
                                                .least = 0,
                                                .most = 512,
                                                .fallback = 0},
                                      ParamSpec{.name = "rope_axis3",
                                                .type = ParamType::kInt,
                                                .required = false,
                                                .least = 0,
                                                .most = 512,
                                                .fallback = 0},
                                      ParamSpec{.name = "rope_base",
                                                .type = ParamType::kReal,
                                                .required = false,
                                                .least = 0.0,
                                                .most = 1.0e12,
                                                .fallback = 0.0},
                                      ParamSpec{.name = "rope_mode",
                                                .type = ParamType::kName,
                                                .required = false,
                                                .choices = kRopeModeChoices}};
// The scores' scale of a head `dim` values wide.
float AttentionScale(const Instance& in, std::uint64_t dim) {
  const double scale = in.params.Real("scale");
  return scale != 0.0 ? static_cast<float>(scale)
                      : static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)));
}
std::uint64_t KvHeads(const Instance& in) {
  const auto kv = in.params.Int("kv_heads");
  return static_cast<std::uint64_t>(kv == 0 ? in.params.Int("heads") : kv);
}
std::array<std::uint64_t, 4> AttentionRopeAxes(const Instance& in) {
  return {static_cast<std::uint64_t>(in.params.Int("rope_axis0")),
          static_cast<std::uint64_t>(in.params.Int("rope_axis1")),
          static_cast<std::uint64_t>(in.params.Int("rope_axis2")),
          static_cast<std::uint64_t>(in.params.Int("rope_axis3"))};
}
std::uint32_t AttentionRopeAxisCount(const std::array<std::uint64_t, 4>& axes) {
  std::uint32_t count = 0;
  for (std::uint32_t i = 0; i < 4; ++i)
    if (axes[i] != 0) count = i + 1;
  return count;
}
std::expected<SpatialShape, std::string> AttentionThree(const Instance& in, SpatialShape x,
                                                        std::optional<SpatialShape> auxiliary,
                                                        std::optional<SpatialShape> carry) {
  const auto pixels = x.width * x.height;
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  const auto kv = KvHeads(in);
  const auto total_heads = heads + (2 * kv);
  const auto blocks = static_cast<std::uint64_t>(in.params.Int("blocks"));
  const auto keys = blocks == 0 ? pixels : blocks;
  const auto rope_axes = AttentionRopeAxes(in);
  const auto rope_count = AttentionRopeAxisCount(rope_axes);
  const bool has_rope = rope_count > 0 || in.params.Real("rope_base") > 0.0;
  if (!Count(x) || x.images == 0 || (blocks != 0 && x.images != 1) || heads % kv ||
      x.channels % total_heads ||
      (blocks != 0 && (pixels % blocks != 0 || (x.width != 1 && x.height != 1))) ||
      !SpatialElements({keys, pixels, heads, x.images}) ||
      (auxiliary && (*auxiliary != SpatialShape{keys, keys, 1, 1} &&
                     *auxiliary != SpatialShape{keys, keys, 1, x.images})))
    return std::unexpected("spatial attention QKV, heads, blocks or mask geometry differs");
  const auto dim = x.channels / total_heads;
  const auto rope_mode = in.params.Name("rope_mode");
  if (rope_mode != "normal" && rope_mode != "imrope")
    return std::unexpected("spatial attention rope_mode must be normal or imrope");
  if (has_rope) {
    if (blocks != 0 || rope_count == 0 || in.params.Real("rope_base") <= 0.0)
      return std::unexpected("spatial attention RoPE requires blocks == 0, axes, and rope_base");
    std::uint64_t sum = 0;
    if (rope_mode == "imrope") {
      for (const auto a : rope_axes) sum += a;
      if (sum != dim / 2 || (dim % 2) != 0)
        return std::unexpected("spatial attention imrope sections must sum to head_dim / 2");
      if (!carry || *carry != SpatialShape{pixels * x.images, 4, 1, 1})
        return std::unexpected(
            "spatial attention imrope requires I32 carry [pixels * images, 4, 1, 1]");
    } else {
      for (const auto a : rope_axes) {
        if ((a % 2) != 0) return std::unexpected("spatial attention rope_axes must be even");
        sum += a;
      }
      if (sum > dim) return std::unexpected("spatial attention rope_axes sum exceeds head_dim");
      if (!carry || *carry != SpatialShape{pixels * x.images, rope_count, 1, 1})
        return std::unexpected(
            "spatial attention RoPE requires I32 carry [pixels * images, axes, 1, 1]");
    }
  } else if (carry) {
    return std::unexpected("spatial attention carry requires RoPE parameters");
  }
  x.channels = dim * heads;
  return x;
}
std::expected<SpatialShape, std::string> AttentionShape(const Instance& in, SpatialShape x,
                                                        std::optional<SpatialShape> auxiliary) {
  return AttentionThree(in, x, auxiliary, std::nullopt);
}
std::expected<SpatialValue, std::string> AttentionEmit(SpatialFragment& f) {
  auto shape = AttentionThree(f.instance, f.shape,
                              f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt,
                              f.carry ? std::optional(f.carry->shape) : std::nullopt);
  if (!shape || !f.weights.empty()) return std::unexpected("spatial attention operands differ");
  const auto pixels = shape->width * shape->height;
  const auto channels = shape->channels;
  const auto heads = static_cast<std::uint64_t>(f.instance.params.Int("heads"));
  const auto dim = channels / heads;
  const auto kv = KvHeads(f.instance);
  const auto kv_channels = kv * dim;
  const auto total_c = channels + (2 * kv_channels);
  const auto images = shape->images;
  if (const auto steps = static_cast<std::uint64_t>(f.instance.params.Int("blocks")); steps != 0) {
    const auto packed_input =
        ir::IsContiguous(f.builder.tensor(f.input)) ? f.input : f.builder.Cont(f.input);
    const auto src = f.builder.Reshape(packed_input, ir::ShapeOf({pixels, total_c, images}));
    // F sequences of `steps` rows, row f + F j: each operand viewed
    // [F, steps, dim, heads] and permuted to [dim, steps, heads, F] (its
    // sequences the batch axis), scores [steps, steps, heads, F] through
    // the mask, broadcast over heads and sequences.
    auto& b = f.builder;
    const auto frames = pixels / steps;
    const std::array<std::uint64_t, 4> nb{4, frames * 4, pixels * 4, pixels * dim * 4};
    const auto view = [&](std::uint64_t count, std::uint64_t offset) {
      return b.View(src, ir::ShapeOf({frames, steps, dim, count}), nb, offset);
    };
    const auto q = b.Cont(b.Permute(view(heads, 0), {3, 1, 0, 2}));
    const auto k = b.Cont(b.Permute(view(kv, pixels * channels * 4), {3, 1, 0, 2}));
    const auto v = b.Cont(b.Permute(view(kv, pixels * (channels + kv_channels) * 4), {3, 0, 1, 2}));
    const auto scores = b.MatMul(k, q);  // [keys, queries, heads, F]
    const auto probabilities = b.SoftMax(scores, f.auxiliary ? f.auxiliary->tensor : ir::TensorId{},
                                         {}, {.scale = AttentionScale(f.instance, dim)});
    const auto attended = b.MatMul(v, probabilities);  // [dim, queries, heads, F]
    // Back to [F, steps, dim, heads]: row f + F j, channel h · dim + d.
    return SpatialValue{b.Cont(b.Permute(attended, {2, 1, 3, 0}),
                               ir::ShapeOf({shape->width, shape->height, channels, 1})),
                        *shape};
  }
  // Generic zero-copy channel-slice peeler: when `f.input` is a contiguous
  // [W, H, C, 1] built by Op::kConcat along channel dim 2, descend directly
  // into the matching branch so dead QKV concats are eliminated by the planner.
  auto peel_channel = [&](ir::TensorId t, std::uint64_t ch_start,
                          std::uint64_t ch_len) -> std::pair<ir::TensorId, std::uint64_t> {
    if (images != 1) return {t, ch_start};
    for (int depth = 0; depth < 8; ++depth) {
      const auto td = f.builder.tensor(t);
      if (!ir::IsContiguous(td) || td.ne(3) != 1 || td.ne(0) * td.ne(1) != pixels) break;
      const auto prod = f.builder.producer_node(t);
      if (!prod || prod->key != ir::Primitive(ir::Op::kConcat) || prod->nsrc != 2) break;
      if (prod->Params<ir::ConcatParams>().dim != 2) break;
      const auto a = prod->src[0];
      const auto b_id = prod->src[1];
      const auto ad = f.builder.tensor(a);
      const auto bd = f.builder.tensor(b_id);
      if (!ir::IsContiguous(ad) || !ir::IsContiguous(bd) || ad.ne(3) != 1 || bd.ne(3) != 1 ||
          ad.ne(0) * ad.ne(1) != pixels || bd.ne(0) * bd.ne(1) != pixels)
        break;
      const auto a_ch = ad.ne(2);
      if (ch_start + ch_len <= a_ch) {
        t = a;
      } else if (ch_start >= a_ch && ch_start + ch_len <= a_ch + bd.ne(2)) {
        t = b_id;
        ch_start -= a_ch;
      } else {
        break;
      }
    }
    return {t, ch_start};
  };
  auto slice_view = [&](std::uint64_t ch_start, std::uint64_t ch_len, const format::Shape& plane) {
    const auto [base_t, base_ch] = peel_channel(f.input, ch_start, ch_len);
    const auto packed =
        ir::IsContiguous(f.builder.tensor(base_t)) ? base_t : f.builder.Cont(base_t);
    const auto base_c = f.builder.tensor(packed).ne(2);
    const auto reshaped = f.builder.Reshape(packed, ir::ShapeOf({pixels, base_c, images}));
    const std::array<std::uint64_t, 4> st{4, pixels * 4, pixels * dim * 4, pixels * base_c * 4};
    return f.builder.View(reshaped, plane, st, pixels * base_ch * 4);
  };
  const auto q_plane = ir::ShapeOf({pixels, dim, heads, images});
  const auto kv_plane = ir::ShapeOf({pixels, dim, kv, images});
  const auto v = f.builder.Transpose(slice_view(channels + kv_channels, kv_channels, kv_plane));
  const auto rope_axes = AttentionRopeAxes(f.instance);
  const auto rope_count = AttentionRopeAxisCount(rope_axes);
  ir::TensorId q{};
  ir::TensorId k{};
  if (rope_count > 0 && f.carry) {
    auto& b = f.builder;
    const auto pos_all = b.Cont(f.carry->tensor);
    const auto base = static_cast<float>(f.instance.params.Real("rope_base"));
    const auto total_tokens = pixels * images;
    // kRope expects [D, H, T, 1] with pos [T]; permute directly from
    // [pixels, dim, heads, images] -> [dim, heads, pixels, images] in one copy.
    auto qr = b.Cont(b.Permute(slice_view(0, channels, q_plane), {2, 0, 1, 3}));
    auto kr = b.Cont(b.Permute(slice_view(channels, kv_channels, kv_plane), {2, 0, 1, 3}));
    if (images > 1) {
      qr = b.Reshape(qr, ir::ShapeOf({dim, heads, total_tokens, 1}));
      kr = b.Reshape(kr, ir::ShapeOf({dim, kv, total_tokens, 1}));
    }
    if (f.instance.params.Name("rope_mode") == "imrope") {
      const auto pos_flat = b.Reshape(pos_all, ir::ShapeOf({4 * total_tokens}));
      const ir::RopeParams rp{.mode = ir::RopeMode::kInterleavedMulti,
                              .dims = static_cast<std::uint32_t>(dim),
                              .offset = 0,
                              .base = base,
                              .scale = 1.0F,
                              .sections = {static_cast<std::uint32_t>(rope_axes[0]),
                                           static_cast<std::uint32_t>(rope_axes[1]),
                                           static_cast<std::uint32_t>(rope_axes[2]),
                                           static_cast<std::uint32_t>(rope_axes[3])}};
      qr = b.Rope(qr, pos_flat, {}, rp);
      kr = b.Rope(kr, pos_flat, {}, rp);
    } else {
      std::array<ir::TensorId, 4> pos_views{};
      std::array<std::uint32_t, 4> axis_dims{};
      std::array<std::uint32_t, 4> axis_offsets{};
      std::uint32_t n_axes = 0;
      std::uint32_t offset = 0;
      for (std::uint32_t a = 0; a < rope_count; ++a) {
        const auto adims = static_cast<std::uint32_t>(rope_axes[a]);
        if (adims == 0) continue;
        // pos_all is contiguous [total_tokens, rope_count, 1, 1], so each row view is contiguous.
        pos_views[n_axes] = b.View(pos_all, ir::ShapeOf({total_tokens}),
                                   {4, total_tokens * 4, total_tokens * 4, total_tokens * 4},
                                   static_cast<std::uint64_t>(a) * total_tokens * 4);
        axis_dims[n_axes] = adims;
        axis_offsets[n_axes] = offset;
        ++n_axes;
        offset += adims;
      }
      // Apply all axes to Q back-to-back, then all axes to K back-to-back, so lowering fuses
      // each multi-axis RoPE chain (+ Permute/Cont) into one kernel launch.
      for (std::uint32_t j = 0; j < n_axes; ++j) {
        const ir::RopeParams rp{.mode = ir::RopeMode::kNormal,
                                .dims = axis_dims[j],
                                .offset = axis_offsets[j],
                                .base = base,
                                .scale = 1.0F};
        qr = b.Rope(qr, pos_views[j], {}, rp);
      }
      if (images > 1) {
        qr = b.Reshape(qr, ir::ShapeOf({dim, heads, pixels, images}));
      }
      q = b.Cont(b.Permute(qr, {0, 2, 1, 3}));
      for (std::uint32_t j = 0; j < n_axes; ++j) {
        const ir::RopeParams rp{.mode = ir::RopeMode::kNormal,
                                .dims = axis_dims[j],
                                .offset = axis_offsets[j],
                                .base = base,
                                .scale = 1.0F};
        kr = b.Rope(kr, pos_views[j], {}, rp);
      }
      if (images > 1) {
        kr = b.Reshape(kr, ir::ShapeOf({dim, kv, pixels, images}));
      }
      k = b.Cont(b.Permute(kr, {0, 2, 1, 3}));
    }
    if (f.instance.params.Name("rope_mode") == "imrope") {
      if (images > 1) {
        qr = b.Reshape(qr, ir::ShapeOf({dim, heads, pixels, images}));
        kr = b.Reshape(kr, ir::ShapeOf({dim, kv, pixels, images}));
      }
      q = b.Cont(b.Permute(qr, {0, 2, 1, 3}));
      k = b.Cont(b.Permute(kr, {0, 2, 1, 3}));
    }
  } else {
    q = f.builder.Cont(f.builder.Transpose(slice_view(0, channels, q_plane)));
    k = f.builder.Cont(f.builder.Transpose(slice_view(channels, kv_channels, kv_plane)));
  }
  const ir::AttnParams params{.scale = AttentionScale(f.instance, dim)};
  // Keep original F32 inputs and masks in the shared math contract. A selected
  // implementation owns any transient operand conversion; absent one, the
  // primitive decomposition retains the ordinary products and softmax.
  // When images > 1 with MHA and a broadcast (or absent) mask, fold images into
  // the head axis [dim, pixels, heads * images, 1] only when FA2 prefill won't
  // handle ne[3] = images natively (FA2 natively supports ne[3] > 1 via grid.z
  // for dim in {64, 96, 128, 256} and pixels >= 128 without a partial masked tail).
  const bool fa2_native_batch = pixels >= 128 &&
                                (dim == 64 || dim == 96 || dim == 128 || dim == 256) &&
                                (!f.auxiliary || (pixels % 128) == 0);
  if (images > 1 && heads == kv && !fa2_native_batch &&
      (!f.auxiliary || f.auxiliary->shape.images == 1)) {
    const auto q_flat = f.builder.Reshape(q, ir::ShapeOf({dim, pixels, heads * images, 1}));
    const auto k_flat = f.builder.Reshape(k, ir::ShapeOf({dim, pixels, kv * images, 1}));
    const auto v_flat =
        f.builder.Reshape(f.builder.Cont(v), ir::ShapeOf({dim, pixels, kv * images, 1}));
    const auto result = f.builder.Attention(
        q_flat, k_flat, v_flat, f.auxiliary ? f.auxiliary->tensor : ir::TensorId{}, {}, params);
    const auto channels_rows = f.builder.Cont(f.builder.Permute(
        f.builder.Reshape(result, ir::ShapeOf({channels, images, pixels, 1})), {0, 2, 1, 3}));
    return SpatialValue{
        f.builder.Cont(f.builder.Transpose(f.builder.Reshape(
                           channels_rows, ir::ShapeOf({channels, pixels, images}))),
                       ir::ShapeOf({shape->width, shape->height, channels, images})),
        *shape};
  }
  const auto result =
      f.builder.Attention(q, k, v, f.auxiliary ? f.auxiliary->tensor : ir::TensorId{}, {}, params);
  const auto channels_rows = f.builder.Reshape(result, ir::ShapeOf({channels, pixels, images}));
  return SpatialValue{f.builder.Cont(f.builder.Transpose(channels_rows),
                                     ir::ShapeOf({shape->width, shape->height, channels, images})),
                      *shape};
}
std::expected<void, std::string> AttentionReference(SpatialRefIO& io) {
  auto shape = AttentionThree(io.instance, io.shape, io.auxiliary_shape, io.carry_shape);
  const auto in_elems = Count(io.shape);
  const auto aux_elems =
      io.auxiliary_shape ? Count(*io.auxiliary_shape) : std::optional<std::uint64_t>{0};
  const auto carry_elems =
      io.carry_shape ? Count(*io.carry_shape) : std::optional<std::uint64_t>{0};
  if (!shape || !in_elems || !aux_elems || !carry_elems || io.input.size() != *in_elems ||
      io.auxiliary.size() != *aux_elems || io.carry.size() != *carry_elems || !io.kernel.empty() ||
      !io.bias.empty())
    return std::unexpected("spatial attention reference sizes differ");
  const auto pixels = shape->width * shape->height;
  const auto channels = shape->channels;
  const auto heads = static_cast<std::uint64_t>(io.instance.params.Int("heads"));
  const auto dim = channels / heads;
  const auto kv = KvHeads(io.instance);
  const auto kv_channels = kv * dim;
  const auto total_c = channels + (2 * kv_channels);
  const auto images = shape->images;
  const double scale = AttentionScale(io.instance, dim);
  const auto rope_axes = AttentionRopeAxes(io.instance);
  const auto rope_count = AttentionRopeAxisCount(rope_axes);
  const auto base = static_cast<float>(io.instance.params.Real("rope_base"));
  // Optionally rotate Q and K in a working copy of input.
  std::vector<double> rotated;
  std::span<const double> in = io.input;
  if (rope_count > 0 && !io.carry.empty()) {
    rotated.assign(io.input.begin(), io.input.end());
    const auto total_tokens = pixels * images;
    const bool imrope = io.instance.params.Name("rope_mode") == "imrope";
    const auto apply_rope = [&](std::uint64_t img, std::uint64_t ch_offset, std::uint64_t h_count) {
      const auto img_base = img * pixels * total_c;
      if (imrope) {
        const auto pairs = dim / 2;
        const auto sect_dims = rope_axes[0] + rope_axes[1] + rope_axes[2] + rope_axes[3];
        const float step = std::pow(base, -2.0F / static_cast<float>(dim));
        for (std::uint64_t t = 0; t < pixels; ++t) {
          for (std::uint64_t h = 0; h < h_count; ++h) {
            float freq = 1.0F;
            for (std::uint64_t pr = 0; pr < pairs; ++pr, freq *= step) {
              const auto sector = pr % sect_dims;
              std::uint64_t section = 3;
              if (sector % 3 == 1 && sector < 3ULL * rope_axes[1])
                section = 1;
              else if (sector % 3 == 2 && sector < 3ULL * rope_axes[2])
                section = 2;
              else if (sector % 3 == 0 && sector < 3ULL * rope_axes[0])
                section = 0;
              const auto p =
                  static_cast<float>(static_cast<std::int64_t>(io.carry[static_cast<std::size_t>(
                      (section * total_tokens) + (img * pixels) + t)]));
              const float theta = p * freq;
              const double c = std::cos(static_cast<double>(theta));
              const double s = std::sin(static_cast<double>(theta));
              const auto i0 = img_base + t + (pixels * (ch_offset + (h * dim) + pr));
              const auto i1 = img_base + t + (pixels * (ch_offset + (h * dim) + pr + pairs));
              const double x0 = rotated[static_cast<std::size_t>(i0)];
              const double x1 = rotated[static_cast<std::size_t>(i1)];
              rotated[static_cast<std::size_t>(i0)] = (x0 * c) - (x1 * s);
              rotated[static_cast<std::size_t>(i1)] = (x0 * s) + (x1 * c);
            }
          }
        }
        return;
      }
      std::uint64_t dim_off = 0;
      for (std::uint32_t a = 0; a < rope_count; ++a) {
        const auto adims = rope_axes[a];
        if (adims == 0) continue;
        const float step = std::pow(base, -2.0F / static_cast<float>(adims));
        const auto pairs = adims / 2;
        for (std::uint64_t t = 0; t < pixels; ++t) {
          const auto p =
              static_cast<float>(static_cast<std::int64_t>(io.carry[static_cast<std::size_t>(
                  (static_cast<std::uint64_t>(a) * total_tokens) + (img * pixels) + t)]));
          for (std::uint64_t h = 0; h < h_count; ++h) {
            float freq = 1.0F;
            for (std::uint64_t i = 0; i < pairs; ++i, freq *= step) {
              const float theta = p * freq;
              const double c = std::cos(static_cast<double>(theta));
              const double s = std::sin(static_cast<double>(theta));
              const auto i0 = img_base + t + (pixels * (ch_offset + (h * dim) + dim_off + (2 * i)));
              const auto i1 = i0 + pixels;
              const double x0 = rotated[static_cast<std::size_t>(i0)];
              const double x1 = rotated[static_cast<std::size_t>(i1)];
              rotated[static_cast<std::size_t>(i0)] = (x0 * c) - (x1 * s);
              rotated[static_cast<std::size_t>(i1)] = (x0 * s) + (x1 * c);
            }
          }
        }
        dim_off += adims;
      }
    };
    for (std::uint64_t img = 0; img < images; ++img) {
      apply_rope(img, 0, heads);
      apply_rope(img, channels, kv);
    }
    in = rotated;
  }
  // With `blocks`, a query sees only its own sequence's keys (key % F ==
  // query % F), its mask entry [key step, query step].
  const auto steps = static_cast<std::uint64_t>(io.instance.params.Int("blocks"));
  const auto frames = steps == 0 ? 1 : pixels / steps;
  constexpr double kUnseen = -std::numeric_limits<double>::infinity();
  std::vector<double> out(static_cast<std::size_t>(pixels * channels * images));
  std::vector<double> row(static_cast<std::size_t>(pixels));
  const bool per_img_mask =
      io.auxiliary_shape && io.auxiliary_shape->images == images && images > 1;
  for (std::uint64_t img = 0; img < images; ++img) {
    const auto in_base = img * pixels * total_c;
    const auto out_base = img * pixels * channels;
    const auto mask_base = per_img_mask ? img * pixels * pixels : 0ULL;
    for (std::uint64_t head = 0; head < heads; ++head)
      for (std::uint64_t query = 0; query < pixels; ++query) {
        for (std::uint64_t key = 0; key < pixels; ++key) {
          double dot = 0;
          for (std::uint64_t channel = 0; channel < dim; ++channel)
            dot +=
                in[in_base + query + (pixels * ((head * dim) + channel))] *
                in[in_base + key + (pixels * (channels + ((head / (heads / kv)) * dim) + channel))];
          const auto mask_at = steps == 0 ? (mask_base + key + (pixels * query))
                                          : ((key / frames) + (steps * (query / frames)));
          row[key] = steps != 0 && key % frames != query % frames
                         ? kUnseen
                         : (dot * scale) + (io.auxiliary.empty() ? 0 : io.auxiliary[mask_at]);
        }
        const double max = *std::ranges::max_element(row);
        if (!std::isfinite(max))
          return std::unexpected("attention reference has no finite visible key");
        double sum = 0;
        for (auto& value : row) {
          value = std::exp(value - max);
          sum += value;
        }
        for (std::uint64_t channel = 0; channel < dim; ++channel) {
          double value = 0;
          for (std::uint64_t key = 0; key < pixels; ++key)
            value +=
                (row[key] / sum) *
                in[in_base + key +
                   (pixels * (channels + kv_channels + ((head / (heads / kv)) * dim) + channel))];
          out[out_base + query + (pixels * ((head * dim) + channel))] = value;
        }
      }
  }
  io.output = std::move(out);
  return {};
}
constexpr ParamSpec ClampBound(std::string_view name) {
  return {.name = name,
          .type = ParamType::kReal,
          .required = false,
          .least = -static_cast<double>(std::numeric_limits<float>::max()),
          .most = static_cast<double>(std::numeric_limits<float>::max()),
          .fallback = 0.0};
}
// A pointwise source-typed projection; channels contract, WHN are rows.
constexpr std::array kProjectionParams{
    ParamSpec{.name = "in_channels", .type = ParamType::kInt, .least = 1, .most = 262144},
    ParamSpec{.name = "out_channels", .type = ParamType::kInt, .least = 1, .most = 262144},
    ParamSpec{.name = "bias",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
    ParamSpec{.name = "silu",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
    ParamSpec{.name = "gelu",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
    // The weight is stored [out_channels, in_channels] (out innermost: a
    // GGUF mmproj's mm.input_projection), read through its transpose.
    ParamSpec{.name = "transposed",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
    // A clipped linear (HF Gemma4ClippableLinear, llama.cpp gemma4a's
    // build_mm): the input clamped to [input_min, input_max] before the
    // product and the output to [output_min, output_max] after its bias,
    // before any activation; an absent bound is no bound (slice P4: a GGUF
    // mmproj's per-linear scalars, read at import).
    ClampBound("input_min"),
    ClampBound("input_max"),
    ClampBound("output_min"),
    ClampBound("output_max"),
    // A 3-D stacked weight [in_c, out_c, slices] (or [out_c, in_c, slices] when
    // transposed): when slices > 0, selects 2-D slice `slice` before projection.
    ParamSpec{.name = "slices",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1024,
              .fallback = 0},
    ParamSpec{.name = "slice",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1023,
              .fallback = 0},
};
// [min, max] of a clamp whose absent bounds are the F32 range's.
std::pair<float, float> ClampOf(const Instance& in, std::string_view lo, std::string_view hi) {
  constexpr float kMost = std::numeric_limits<float>::max();
  return {in.params.Given(lo) ? static_cast<float>(in.params.Real(lo)) : -kMost,
          in.params.Given(hi) ? static_cast<float>(in.params.Real(hi)) : kMost};
}
bool Clamps(const Instance& in, std::string_view lo, std::string_view hi) {
  return in.params.Given(lo) || in.params.Given(hi);
}
// MatMul's execution registry owns the format/backend capability boundary.
// Empty encodings here means this linear role accepts any valid shared format;
// spatial convolution roles retain their narrower source-encoding list.
constexpr std::array kProjectionRoles{WeightRole{.name = "weight"},
                                      WeightRole{.name = "bias", .encodings = kNormEncodings}};
bool ProjectionHasBias(const Instance& in) {
  const bool bound = in.ref && std::ranges::any_of(in.ref->weights, [](const auto& binding) {
                       return binding.role == "bias";
                     });
  return in.params.Flag("bias") && bound;
}
std::expected<std::vector<RoleShape>, std::string> ProjectionRoles(const Instance& in) {
  const bool bias_bound = in.ref && std::ranges::any_of(in.ref->weights, [](const auto& binding) {
                            return binding.role == "bias";
                          });
  if (in.site != Site::kLayer || (in.params.Flag("silu") && in.params.Flag("gelu")) ||
      in.params.Flag("bias") != bias_bound)
    return std::unexpected("spatial projection requires a layer and at most one activation");
  const auto in_c = static_cast<std::uint64_t>(in.params.Int("in_channels"));
  const auto out_c = static_cast<std::uint64_t>(in.params.Int("out_channels"));
  const auto slices = static_cast<std::uint64_t>(in.params.Int("slices"));
  const auto slice_idx = static_cast<std::uint64_t>(in.params.Int("slice"));
  if ((slices == 0 && slice_idx > 0) || (slices > 0 && slice_idx >= slices))
    return std::unexpected("spatial projection slice index exceeds slices");
  std::vector<RoleShape> roles;
  if (slices > 0) {
    roles.push_back(in.params.Flag("transposed") ? Role(0, {out_c, in_c, slices})
                                                 : Role(0, {in_c, out_c, slices}));
  } else {
    roles.push_back(in.params.Flag("transposed") ? Role(0, {out_c, in_c}) : Role(0, {in_c, out_c}));
  }
  if (ProjectionHasBias(in))
    roles.push_back(Role(1, {static_cast<std::uint64_t>(in.params.Int("out_channels"))}));
  return roles;
}
std::expected<FragmentOut, std::string> ProjectionTokenEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  const auto in_channels = static_cast<std::uint64_t>(f.instance.params.Int("in_channels"));
  if (!f.stream.valid() || (f.instance.params.Flag("silu") && f.instance.params.Flag("gelu")) ||
      f.b.tensor(f.stream).ne(0) != in_channels)
    return std::unexpected("spatial projection input channels or activation flags differ");
  auto weight = f.Weight(0);
  if (const auto slices = static_cast<std::uint64_t>(f.instance.params.Int("slices")); slices > 0) {
    const auto encoding = f.b.tensor(weight).format.encoding;
    if (encoding != format::Encoding::kF32 && encoding != format::Encoding::kF16 &&
        encoding != format::Encoding::kBF16)
      return std::unexpected("a sliced projection's weight is not element-wise");
    const std::uint64_t eb = encoding == format::Encoding::kF32 ? 4ULL : 2ULL;
    const std::uint64_t ne0 = f.b.tensor(weight).ne(0);
    const std::uint64_t ne1 = f.b.tensor(weight).ne(1);
    const auto slice_idx = static_cast<std::uint64_t>(f.instance.params.Int("slice"));
    const std::uint64_t plane_bytes = ne0 * ne1 * eb;
    weight = f.b.View(weight, ir::ShapeOf({ne0, ne1}), {eb, ne0 * eb, plane_bytes, plane_bytes},
                      slice_idx * plane_bytes);
  }
  if (f.instance.params.Flag("transposed")) {
    // An element-wise encoding only (a block-quantized weight cannot be
    // transposed across its blocks). The read is a copy of the weight each
    // invocation (Gemma 3's 2560 x 1152 F16 projection: 5.9 MB an image);
    // an import-time relayout is the owed alternative.
    const auto encoding = f.b.tensor(weight).format.encoding;
    if (encoding != format::Encoding::kF32 && encoding != format::Encoding::kF16 &&
        encoding != format::Encoding::kBF16)
      return std::unexpected("a transposed projection's weight is not element-wise");
    if (encoding == format::Encoding::kBF16) weight = f.b.Convert(weight, format::Encoding::kF32);
    weight = f.b.Cont(f.b.Transpose(weight));
  }
  auto input = f.stream;
  if (Clamps(f.instance, "input_min", "input_max")) {
    const auto [lo, hi] = ClampOf(f.instance, "input_min", "input_max");
    if (!(lo <= hi)) return std::unexpected("a clipped projection's input bounds are reversed");
    input = f.b.Clamp(input, lo, hi);
  }
  // Prepare bias before MatMul so FloatMulMatAddMatch (`ggml.mul_mat_add.mmvf_fused`)
  // sees Add(MatMul, bias) with no intervening Convert node.
  ir::TensorId bias{};
  if (ProjectionHasBias(f.instance)) {
    bias = f.Weight(1);
    if (f.b.tensor(bias).format.encoding != format::Encoding::kF32)
      bias = f.b.Convert(bias, format::Encoding::kF32);
  }
  auto output = f.b.MatMul(weight, input);
  if (bias.valid()) output = f.b.Add(output, bias);
  if (Clamps(f.instance, "output_min", "output_max")) {
    const auto [lo, hi] = ClampOf(f.instance, "output_min", "output_max");
    if (!(lo <= hi)) return std::unexpected("a clipped projection's output bounds are reversed");
    output = f.b.Clamp(output, lo, hi);
  }
  if (f.instance.params.Flag("silu")) output = f.b.Unary(output, ir::UnaryFn::kSilu);
  if (f.instance.params.Flag("gelu")) output = f.b.Unary(output, ir::UnaryFn::kGeluTanh);
  return FragmentOut{.stream = output};
}
std::expected<void, std::string> ProjectionTokenReference(RefIO& io) {
  const auto& in = *io.instance;
  const auto in_c = static_cast<std::uint64_t>(in.params.Int("in_channels"));
  const auto out_c = static_cast<std::uint64_t>(in.params.Int("out_channels"));
  const auto slices = static_cast<std::uint64_t>(in.params.Int("slices"));
  const auto slice_idx = static_cast<std::uint64_t>(in.params.Int("slice"));
  const std::uint64_t expected_w = slices > 0 ? in_c * out_c * slices : in_c * out_c;
  if ((in.params.Flag("silu") && in.params.Flag("gelu")) || io.rows() == 0 ||
      io.stream.size() != in_c * io.rows() || io.weights.empty() || io.weights.size() > 2 ||
      (slices == 0 && slice_idx > 0) || (slices > 0 && slice_idx >= slices) ||
      io.weights[0].size() != expected_w)
    return std::unexpected("spatial projection reference source extents differ");
  const std::uint64_t w_base = slices > 0 ? slice_idx * in_c * out_c : 0;
  if (ProjectionHasBias(in) && (io.weights.size() != 2 || io.weights[1].size() != out_c))
    return std::unexpected("spatial projection reference bias extent differs");
  if (!ProjectionHasBias(in) && io.weights.size() > 1 && !io.weights[1].empty())
    return std::unexpected("spatial projection reference has an unbound bias value");
  std::vector<double> output(static_cast<std::size_t>(out_c * io.rows()));
  const auto [in_lo, in_hi] = ClampOf(in, "input_min", "input_max");
  const auto [out_lo, out_hi] = ClampOf(in, "output_min", "output_max");
  for (std::uint64_t r = 0; r < io.rows(); ++r)
    for (std::uint64_t c = 0; c < out_c; ++c) {
      double value = 0;
      for (std::uint64_t k = 0; k < in_c; ++k)
        value += std::clamp<double>(io.stream[(r * in_c) + k], in_lo, in_hi) *
                 io.weights[0][w_base +
                               (in.params.Flag("transposed") ? c + (out_c * k) : k + (in_c * c))];
      if (ProjectionHasBias(in)) value += io.weights[1][c];
      value = std::clamp<double>(value, out_lo, out_hi);
      if (in.params.Flag("silu")) value /= 1 + std::exp(-value);
      if (in.params.Flag("gelu"))
        value *= 0.5 *
                 (1 + std::tanh(0.7978845608028654 * (value + (0.044715 * value * value * value))));
      output[(r * out_c) + c] = value;
    }
  io.stream = std::move(output);
  return {};
}
const SpatialOps kDup{DupShape, DupEmit, DupReference, 24};

// Exact dual of residual.upsample (QwenImage21AvgDown3D at T=1 + residual add):
// averages 2x2 spatial tiles (when factor_s == 2) and, when factor_t == 2
// (T=1 padded with one leading zero frame), interleaves zeros on even output
// channels and the spatial average on odd output channels, then adds `input`.
constexpr std::array kDownParams{ParamSpec{.name = "factor_s",
                                           .type = ParamType::kInt,
                                           .required = false,
                                           .least = 1,
                                           .most = 2,
                                           .fallback = 2},
                                 ParamSpec{.name = "factor_t",
                                           .type = ParamType::kInt,
                                           .required = false,
                                           .least = 1,
                                           .most = 2,
                                           .fallback = 1}};
std::expected<SpatialShape, std::string> DownShape(const Instance& in, SpatialShape x,
                                                   std::optional<SpatialShape> auxiliary) {
  const auto fs = static_cast<std::uint64_t>(in.params.Int("factor_s"));
  const auto ft = static_cast<std::uint64_t>(in.params.Int("factor_t"));
  if (!Count(x) || !auxiliary || !Count(*auxiliary) || x.images != 1 || auxiliary->images != 1 ||
      auxiliary->width != x.width * fs || auxiliary->height != x.height * fs ||
      (auxiliary->channels * ft * fs * fs) % x.channels != 0)
    return std::unexpected("average-down residual requires matching downsampled geometry");
  const bool supported = (fs == 1 && ft == 1 && x.channels == auxiliary->channels) ||
                         (fs == 2 && ft == 1 && x.channels == auxiliary->channels) ||
                         (fs == 2 && ft == 2 && x.channels == 2 * auxiliary->channels);
  if (!supported)
    return std::unexpected("average-down residual supports (1,1,1x), (2,1,1x), or (2,2,2x)");
  return x;
}
std::expected<SpatialValue, std::string> DownEmit(SpatialFragment& f) {
  auto shape = DownShape(f.instance, f.shape,
                         f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!shape || !f.auxiliary || !f.weights.empty())
    return std::unexpected("average-down residual operands differ");
  auto& b = f.builder;
  const auto fs = static_cast<std::uint64_t>(f.instance.params.Int("factor_s"));
  const auto ft = static_cast<std::uint64_t>(f.instance.params.Int("factor_t"));
  const auto sc = f.auxiliary->shape;
  if (fs == 1 && ft == 1) {
    return SpatialValue{b.Add(f.input, f.auxiliary->tensor), *shape};
  }
  const auto aux = b.Cont(f.auxiliary->tensor);
  const auto w = sc.width;
  const auto h = sc.height;
  const auto c = sc.channels;
  const auto ow = shape->width;
  const auto oh = shape->height;
  ir::TensorId across{};
  for (std::uint64_t dx = 0; dx < 2; ++dx) {
    const auto v = b.View(aux, ir::ShapeOf({1, ow, h, c}), {4, 8, w * 4, w * h * 4}, dx * 4);
    const auto col = b.Reshape(b.Cont(v), ir::ShapeOf({ow, h, c, 1}));
    across = dx == 0 ? col : b.Add(across, col);
  }
  ir::TensorId down{};
  for (std::uint64_t dy = 0; dy < 2; ++dy) {
    const auto v =
        b.View(across, ir::ShapeOf({ow, 1, oh, c}), {4, ow * 4, ow * 8, ow * h * 4}, dy * ow * 4);
    const auto row = b.Reshape(b.Cont(v), ir::ShapeOf({ow, oh, c, 1}));
    down = dy == 0 ? row : b.Add(down, row);
  }
  ir::TensorId shortcut = b.Scale(down, 0.25F);
  if (ft == 2) {
    const auto pixels = ow * oh;
    const auto zeros = b.Scale(shortcut, 0.0F);
    const auto pair = b.Concat(b.Reshape(zeros, ir::ShapeOf({pixels, 1, c, 1})),
                               b.Reshape(shortcut, ir::ShapeOf({pixels, 1, c, 1})), 1);
    shortcut = b.Reshape(pair, ir::ShapeOf({ow, oh, shape->channels, 1}));
  }
  return SpatialValue{b.Add(f.input, shortcut), *shape};
}
std::expected<void, std::string> DownReference(SpatialRefIO& io) {
  auto shape = DownShape(io.instance, io.shape, io.auxiliary_shape);
  const auto shape_elems = shape ? Count(*shape) : std::nullopt;
  const auto aux_elems = io.auxiliary_shape ? Count(*io.auxiliary_shape) : std::nullopt;
  if (!shape || !shape_elems || !aux_elems || io.input.size() != *shape_elems ||
      io.auxiliary.size() != *aux_elems || !io.kernel.empty() || !io.bias.empty())
    return std::unexpected("average-down residual reference sizes differ");
  const auto sc = *io.auxiliary_shape;
  const auto fs = static_cast<std::uint64_t>(io.instance.params.Int("factor_s"));
  const auto ft = static_cast<std::uint64_t>(io.instance.params.Int("factor_t"));
  std::vector<double> out(io.input.size());
  for (std::uint64_t c = 0; c < shape->channels; ++c)
    for (std::uint64_t y = 0; y < shape->height; ++y)
      for (std::uint64_t x = 0; x < shape->width; ++x) {
        const auto index = x + (shape->width * (y + (shape->height * c)));
        double s = 0.0;
        if (fs == 1 && ft == 1) {
          s = io.auxiliary[index];
        } else if (ft == 2 && (c % 2) == 0) {
          s = 0.0;
        } else {
          const auto src_c = ft == 2 ? (c / 2) : c;
          for (std::uint64_t dy = 0; dy < fs; ++dy)
            for (std::uint64_t dx = 0; dx < fs; ++dx)
              s += io.auxiliary[((x * fs) + dx) +
                                (sc.width * (((y * fs) + dy) + (sc.height * src_c)))];
          s /= static_cast<double>(fs * fs);
        }
        out[index] = io.input[index] + s;
      }
  io.output = std::move(out);
  return {};
}
const SpatialOps kDown{DownShape, DownEmit, DownReference, 28};
std::uint64_t AttentionTemporaries(const Instance& in, SpatialShape shape) {
  // The scores: [keys, pixels] a head, keys a sequence's (`blocks`) or all.
  const auto pixels = shape.width * shape.height;
  const auto blocks = static_cast<std::uint64_t>(in.params.Int("blocks"));
  const auto keys = blocks == 0 ? pixels : blocks;
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  const auto images = std::max<std::uint64_t>(shape.images, 1U);
  if (keys != 0 && pixels > std::numeric_limits<std::uint64_t>::max() / keys / heads / images)
    return std::numeric_limits<std::uint64_t>::max();
  return keys * pixels * heads * images;
}
std::uint16_t AttentionMaxNodesRef(const spec::ComponentRef& ref) {
  for (const std::string_view key : {"rope_axis0", "rope_axis1", "rope_axis2", "rope_axis3"}) {
    if (const spec::Param* p = ref.Find(key); p != nullptr) {
      if (const auto* v = std::get_if<std::int64_t>(&p->value); v != nullptr && *v > 0) return 56;
    }
  }
  return 24;
}
std::uint16_t AttentionMaxNodesInstance(const Instance& in) {
  return AttentionRopeAxisCount(AttentionRopeAxes(in)) > 0 ? 56 : 24;
}
const SpatialOps kAttention{
    .infer_shape = AttentionShape,
    .emit = AttentionEmit,
    .reference = AttentionReference,
    .max_nodes = 24,
    .temporary_values = AttentionTemporaries,
    .optional_carry = true,
    .infer_three = AttentionThree,
    .carry_encoding = format::Encoding::kI32,
    .max_nodes_ref = AttentionMaxNodesRef,
    .max_nodes_instance = AttentionMaxNodesInstance,
};

// ------------------------------------------------------------ attention.cross

constexpr std::array kCrossAttentionParams{
    ParamSpec{.name = "heads",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 65536,
              .fallback = 1},
    ParamSpec{.name = "kv_heads",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    ParamSpec{.name = "scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0e6,
              .fallback = 0.0},
    ParamSpec{.name = "kv_head_major",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
    ParamSpec{.name = "layers",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 1024,
              .fallback = 1},
    ParamSpec{.name = "layer",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1023,
              .fallback = 0},
};
std::expected<SpatialShape, std::string> CrossAttentionThree(const Instance& in, SpatialShape q,
                                                             std::optional<SpatialShape> kv_opt,
                                                             std::optional<SpatialShape> mask_opt) {
  if (!Count(q) || !kv_opt || !Count(*kv_opt) || q.images != 1 || kv_opt->images != 1)
    return std::unexpected("cross attention requires Q and KV spatial operands");
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  const auto kv = KvHeads(in);
  const auto layers = static_cast<std::uint64_t>(in.params.Int("layers"));
  const auto layer = static_cast<std::uint64_t>(in.params.Int("layer"));
  if (heads % kv != 0 || q.channels % heads != 0 || layer >= layers)
    return std::unexpected("cross attention channels or layer index are invalid");
  const auto dim = q.channels / heads;
  const bool head_major = in.params.Flag("kv_head_major");
  std::uint64_t nk = 0;
  if (head_major) {
    if (kv_opt->width != dim || kv_opt->channels != 2 * kv || kv_opt->height == 0 ||
        kv_opt->height % layers != 0)
      return std::unexpected("head-major cross attention KV shape must be [dim, layers*nk, 2*kv]");
    nk = kv_opt->height / layers;
  } else {
    if (kv_opt->channels != layers * 2 * kv * dim)
      return std::unexpected(
          "cross attention KV channels must be layers * 2 * kv_heads * head_dim");
    nk = kv_opt->width * kv_opt->height;
  }
  const auto nq = q.width * q.height;
  if (mask_opt && (mask_opt->width != nk || mask_opt->height != nq || mask_opt->channels != 1 ||
                   mask_opt->images != 1))
    return std::unexpected("cross attention mask shape must be [nk, nq, 1, 1]");
  if (!SpatialElements({nk, nq, heads, 1}))
    return std::unexpected("cross attention score matrix exceeds spatial bounds");
  return q;
}
std::expected<SpatialShape, std::string> CrossAttentionShape(const Instance& in, SpatialShape q,
                                                             std::optional<SpatialShape> kv_opt) {
  return CrossAttentionThree(in, q, kv_opt, std::nullopt);
}
std::expected<SpatialValue, std::string> CrossAttentionEmit(SpatialFragment& f) {
  auto shape = CrossAttentionThree(f.instance, f.shape,
                                   f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt,
                                   f.carry ? std::optional(f.carry->shape) : std::nullopt);
  if (!shape || !f.weights.empty() || !f.auxiliary)
    return std::unexpected("cross attention operands differ");
  auto& b = f.builder;
  const auto nq = shape->width * shape->height;
  const auto channels = shape->channels;
  const auto heads = static_cast<std::uint64_t>(f.instance.params.Int("heads"));
  const auto dim = channels / heads;
  const auto kv = KvHeads(f.instance);
  const auto kv_channels = kv * dim;

  ir::TensorId q{};
  if (nq == 1 && (channels % 4) == 0 && ir::IsContiguous(b.tensor(f.input))) {
    q = b.Reshape(f.input, ir::ShapeOf({dim, 1, heads}));
  } else {
    const auto q_src = b.Reshape(b.Cont(f.input), ir::ShapeOf({nq, channels}));
    const std::array<std::uint64_t, 4> q_strides{4, nq * 4, nq * dim * 4, nq * channels * 4};
    q = b.Cont(b.Transpose(b.View(q_src, ir::ShapeOf({nq, dim, heads}), q_strides, 0)));
  }

  ir::TensorId k{};
  ir::TensorId v{};
  const auto layers = static_cast<std::uint64_t>(f.instance.params.Int("layers"));
  const auto layer = static_cast<std::uint64_t>(f.instance.params.Int("layer"));
  if (f.instance.params.Flag("kv_head_major")) {
    const auto total_nk = f.auxiliary->shape.height;
    const auto nk = total_nk / layers;
    const auto kv_src = ir::IsContiguous(b.tensor(f.auxiliary->tensor))
                            ? f.auxiliary->tensor
                            : b.Cont(f.auxiliary->tensor);
    const std::array<std::uint64_t, 4> kv_strides{4, dim * 4, dim * total_nk * 4,
                                                  dim * total_nk * 2 * kv * 4};
    const auto kv_plane = ir::ShapeOf({dim, nk, kv});
    k = b.View(kv_src, kv_plane, kv_strides, layer * nk * dim * 4);
    v = b.View(kv_src, kv_plane, kv_strides, ((kv * layers) + layer) * nk * dim * 4);
  } else {
    const auto nk = f.auxiliary->shape.width * f.auxiliary->shape.height;
    const auto kv_cont = ir::IsContiguous(b.tensor(f.auxiliary->tensor))
                             ? f.auxiliary->tensor
                             : b.Cont(f.auxiliary->tensor);
    const auto kv_src = b.Reshape(kv_cont, ir::ShapeOf({nk, layers * 2 * kv_channels}));
    const std::array<std::uint64_t, 4> kv_strides{4, nk * 4, nk * dim * 4,
                                                  nk * layers * 2 * kv_channels * 4};
    const auto kv_plane = ir::ShapeOf({nk, dim, kv});
    const std::uint64_t layer_off = layer * nk * 2 * kv_channels * 4;
    k = b.Transpose(b.View(kv_src, kv_plane, kv_strides, layer_off));
    v = b.Transpose(b.View(kv_src, kv_plane, kv_strides, layer_off + (nk * kv_channels * 4)));
  }

  const ir::TensorId mask = f.carry ? f.carry->tensor : ir::TensorId{};
  const ir::AttnParams params{.scale = AttentionScale(f.instance, dim)};
  const auto result = b.Attention(q, k, v, mask, {}, params);
  if (nq == 1) {
    return SpatialValue{b.Reshape(result, ir::ShapeOf({shape->width, shape->height, channels, 1})),
                        *shape};
  }
  const auto channels_rows = b.Reshape(result, ir::ShapeOf({channels, nq}));
  return SpatialValue{
      b.Cont(b.Transpose(channels_rows), ir::ShapeOf({shape->width, shape->height, channels, 1})),
      *shape};
}
std::expected<void, std::string> CrossAttentionReference(SpatialRefIO& io) {
  auto shape = CrossAttentionThree(io.instance, io.shape, io.auxiliary_shape, io.carry_shape);
  const auto in_elems = Count(io.shape);
  const auto aux_elems = io.auxiliary_shape ? Count(*io.auxiliary_shape) : std::nullopt;
  const auto carry_elems =
      io.carry_shape ? Count(*io.carry_shape) : std::optional<std::uint64_t>{0};
  if (!shape || !in_elems || !aux_elems || !carry_elems || io.input.size() != *in_elems ||
      io.auxiliary.size() != *aux_elems || io.carry.size() != *carry_elems || !io.kernel.empty() ||
      !io.bias.empty())
    return std::unexpected("cross attention reference operands differ");
  const auto nq = shape->width * shape->height;
  const auto channels = shape->channels;
  const auto heads = static_cast<std::uint64_t>(io.instance.params.Int("heads"));
  const auto dim = channels / heads;
  const auto kv = KvHeads(io.instance);
  const auto kv_channels = kv * dim;
  const bool head_major = io.instance.params.Flag("kv_head_major");
  const auto layers = static_cast<std::uint64_t>(io.instance.params.Int("layers"));
  const auto layer = static_cast<std::uint64_t>(io.instance.params.Int("layer"));
  const auto total_nk = head_major ? io.auxiliary_shape->height
                                   : (io.auxiliary_shape->width * io.auxiliary_shape->height);
  const auto nk = head_major ? (total_nk / layers) : total_nk;
  const double scale = AttentionScale(io.instance, dim);
  const auto kv_at = [&](bool is_v, std::uint64_t kv_head, std::uint64_t ki,
                         std::uint64_t d) -> double {
    if (head_major) {
      const std::uint64_t c = (is_v ? kv : 0) + kv_head;
      const std::uint64_t row = (layer * nk) + ki;
      return io.auxiliary[d + (dim * (row + (total_nk * c)))];
    }
    return io.auxiliary[ki + (nk * ((layer * 2 * kv_channels) + (is_v ? kv_channels : 0) +
                                    (kv_head * dim) + d))];
  };
  std::vector<double> out(static_cast<std::size_t>(nq * channels));
  std::vector<double> row(static_cast<std::size_t>(nk));
  for (std::uint64_t head = 0; head < heads; ++head) {
    const std::uint64_t kv_head = head / (heads / kv);
    for (std::uint64_t qi = 0; qi < nq; ++qi) {
      for (std::uint64_t ki = 0; ki < nk; ++ki) {
        double dot = 0.0;
        for (std::uint64_t d = 0; d < dim; ++d)
          dot += io.input[qi + (nq * ((head * dim) + d))] * kv_at(false, kv_head, ki, d);
        row[ki] = (dot * scale) + (io.carry.empty() ? 0.0 : io.carry[ki + (nk * qi)]);
      }
      const double max_v = *std::ranges::max_element(row);
      double sum = 0.0;
      for (auto& val : row) {
        val = std::exp(val - max_v);
        sum += val;
      }
      for (std::uint64_t d = 0; d < dim; ++d) {
        double acc = 0.0;
        for (std::uint64_t ki = 0; ki < nk; ++ki)
          acc += (row[ki] / sum) * kv_at(true, kv_head, ki, d);
        out[qi + (nq * ((head * dim) + d))] = acc;
      }
    }
  }
  io.output = std::move(out);
  return {};
}
std::uint64_t CrossAttentionTemporaries(const Instance& in, SpatialShape q,
                                        std::optional<SpatialShape> kv_opt) {
  if (!kv_opt) return 0;
  const auto nq = q.width * q.height;
  const auto layers = static_cast<std::uint64_t>(in.params.Int("layers"));
  const auto head_major_nk = layers != 0 ? kv_opt->height / layers : 0;
  const auto nk =
      in.params.Flag("kv_head_major") ? head_major_nk : (kv_opt->width * kv_opt->height);
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  if (nk != 0 && nq > std::numeric_limits<std::uint64_t>::max() / nk / heads)
    return std::numeric_limits<std::uint64_t>::max();
  return nk * nq * heads;
}
const SpatialOps kCrossAttention{
    .infer_shape = CrossAttentionShape,
    .emit = CrossAttentionEmit,
    .reference = CrossAttentionReference,
    .max_nodes = 28,
    .temporary_values_aux = CrossAttentionTemporaries,
    .optional_carry = true,
    .infer_three = CrossAttentionThree,
    .carry_encoding = format::Encoding::kF32,
};

// ------------------------------------------------------------ cache.kv_update

constexpr std::array kKvUpdateParams{
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "layers",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 1024,
              .fallback = 1},
    ParamSpec{.name = "layer",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1023,
              .fallback = 0},
};
std::expected<SpatialShape, std::string> KvUpdateThree(const Instance& in, SpatialShape cache,
                                                       std::optional<SpatialShape> new_kv_opt,
                                                       std::optional<SpatialShape> pos_opt) {
  if (!Count(cache) || !new_kv_opt || !Count(*new_kv_opt) || !pos_opt || !Count(*pos_opt))
    return std::unexpected("cache.kv_update requires cache, new_kv, and pos operands");
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  const auto layers = static_cast<std::uint64_t>(in.params.Int("layers"));
  const auto layer = static_cast<std::uint64_t>(in.params.Int("layer"));
  if (layer >= layers || cache.images != 1 || cache.channels != 2 * heads || cache.height == 0 ||
      cache.height % layers != 0 || cache.width == 0)
    return std::unexpected("cache.kv_update cache shape must be [dim, layers*max_pos, 2*heads, 1]");
  const auto dim = cache.width;
  const auto t_new = new_kv_opt->width * new_kv_opt->height;
  if (new_kv_opt->images != 1 || new_kv_opt->channels != 2 * heads * dim || t_new == 0)
    return std::unexpected("cache.kv_update new_kv shape must be [T_new, 1, 2*heads*dim, 1]");
  if (pos_opt->width != t_new || pos_opt->height != layers || pos_opt->channels != 1 ||
      pos_opt->images != 1)
    return std::unexpected("cache.kv_update pos shape must be [T_new, layers, 1, 1]");
  return cache;
}
std::expected<SpatialShape, std::string> KvUpdateShape(const Instance& /*in*/,
                                                       SpatialShape /*shape*/,
                                                       std::optional<SpatialShape> /*aux*/) {
  return std::unexpected("cache.kv_update requires pos carry operand");
}
std::expected<SpatialValue, std::string> KvUpdateEmit(SpatialFragment& f) {
  auto shape = KvUpdateThree(f.instance, f.shape,
                             f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt,
                             f.carry ? std::optional(f.carry->shape) : std::nullopt);
  if (!shape || !f.weights.empty() || !f.auxiliary || !f.carry)
    return std::unexpected("cache.kv_update operands differ");
  auto& b = f.builder;
  const auto heads = static_cast<std::uint64_t>(f.instance.params.Int("heads"));
  const auto layer = static_cast<std::uint64_t>(f.instance.params.Int("layer"));
  const auto dim = shape->width;
  const auto t_new = f.auxiliary->shape.width * f.auxiliary->shape.height;

  ir::TensorId kv_t{};
  if (t_new == 1 && ir::IsContiguous(b.tensor(f.auxiliary->tensor))) {
    kv_t = b.Reshape(f.auxiliary->tensor, ir::ShapeOf({dim, 1, 2 * heads}));
  } else {
    const auto kv_2d =
        b.Reshape(b.Cont(f.auxiliary->tensor), ir::ShapeOf({t_new, 2 * heads * dim}));
    const std::array<std::uint64_t, 4> kv_strides{4, t_new * 4, t_new * dim * 4,
                                                  t_new * 2 * heads * dim * 4};
    const auto kv_3d = b.View(kv_2d, ir::ShapeOf({t_new, dim, 2 * heads}), kv_strides, 0);
    kv_t = b.Cont(b.Transpose(kv_3d));  // [dim, t_new, 2 * heads, 1]
  }

  const auto pos_cont =
      ir::IsContiguous(b.tensor(f.carry->tensor)) ? f.carry->tensor : b.Cont(f.carry->tensor);
  const auto idx = b.View(pos_cont, ir::ShapeOf({t_new}), {4, t_new * 4, t_new * 4, t_new * 4},
                          layer * t_new * 4);
  const auto updated = b.CacheStore(f.input, kv_t, idx);
  return SpatialValue{updated, *shape};
}
std::expected<void, std::string> KvUpdateReference(SpatialRefIO& io) {
  auto shape = KvUpdateThree(io.instance, io.shape, io.auxiliary_shape, io.carry_shape);
  if (!shape || !io.auxiliary_shape || !io.weights.empty() || !io.kernel.empty() ||
      !io.bias.empty())
    return std::unexpected("cache.kv_update reference operands differ");
  const auto heads = static_cast<std::uint64_t>(io.instance.params.Int("heads"));
  const auto layer = static_cast<std::uint64_t>(io.instance.params.Int("layer"));
  const auto dim = shape->width;
  const auto total_pos = shape->height;
  const auto t_new = io.auxiliary_shape->width * io.auxiliary_shape->height;
  io.output.assign(io.input.begin(), io.input.end());
  for (std::uint64_t t = 0; t < t_new; ++t) {
    const auto row = static_cast<std::int64_t>(io.carry[(layer * t_new) + t]);
    if (row < 0 || std::cmp_greater_equal(row, total_pos))
      return std::unexpected("cache.kv_update row index out of bounds");
    const auto dst_row = static_cast<std::uint64_t>(row);
    for (std::uint64_t c = 0; c < 2 * heads; ++c) {
      for (std::uint64_t d = 0; d < dim; ++d) {
        const double val = io.auxiliary[t + (t_new * ((c * dim) + d))];
        io.output[d + (dim * (dst_row + (total_pos * c)))] = val;
      }
    }
  }
  return {};
}
const SpatialOps kKvUpdate{
    .infer_shape = KvUpdateShape,
    .emit = KvUpdateEmit,
    .reference = KvUpdateReference,
    .max_nodes = 12,
    .needs_carry = true,
    .infer_three = KvUpdateThree,
    .carry_encoding = format::Encoding::kI32,
};
std::expected<SpatialShape, std::string> ProjectionSpatialShape(
    const Instance& instance, SpatialShape shape, std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  if (auxiliary || (instance.params.Flag("silu") && instance.params.Flag("gelu")) ||
      std::cmp_not_equal(shape.channels, instance.params.Int("in_channels")))
    return std::unexpected("spatial projection input channels or auxiliary differ");
  shape.channels = static_cast<std::uint64_t>(instance.params.Int("out_channels"));
  if (!SpatialElements(shape))
    return std::unexpected("spatial projection output exceeds value bound");
  return shape;
}

std::expected<SpatialShape, std::string> ResidualSpatialShape(
    const Instance& /*in*/, SpatialShape shape, std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  if (!auxiliary || *auxiliary != shape)
    return std::unexpected("spatial binary operands must have equal geometry");
  return shape;
}

const SpatialOps kProjectionSpatial{.infer_shape = ProjectionSpatialShape,
                                    .emit = EmitSpatialStream<SpatialStreamLayout::kChannelRows>,
                                    .reference = RunSpatialStreamReference<>,
                                    .max_nodes = 17};
const SpatialOps kResidualSpatial{.infer_shape = ResidualSpatialShape,
                                  .emit = EmitSpatialStream<>,
                                  .reference = RunSpatialStreamReference<false>,
                                  .max_nodes = 1};

// --------------------------------------------------------- rope.split_table
// Split-half rotary positional embedding from a precomputed (cos, sin) table.
// Input x: [W, H, heads * head_dim, N]; auxiliary cos_sin: [W, H, heads * head_dim, N]
// where each head's head_dim channels hold [cos_0..cos_{r-1}, sin_0..sin_{r-1}] (r = head_dim/2).
constexpr std::array kRopeSplitTableParams{
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 65536},
};
std::expected<SpatialShape, std::string> RopeSplitTableShape(
    const Instance& in, SpatialShape shape, std::optional<SpatialShape> auxiliary) {
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  if (!Count(shape) || !auxiliary || *auxiliary != shape || shape.channels % (heads * 2) != 0)
    return std::unexpected("rope.split_table requires matching x and cos_sin with even head_dim");
  return shape;
}
std::expected<SpatialValue, std::string> RopeSplitTableEmit(SpatialFragment& f) {
  auto shape = RopeSplitTableShape(f.instance, f.shape,
                                   f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!shape || !f.auxiliary || !f.weights.empty())
    return std::unexpected("rope.split_table operands differ");
  auto& b = f.builder;
  const auto pixels = shape->width * shape->height;
  const auto heads = static_cast<std::uint64_t>(f.instance.params.Int("heads"));
  const auto r = shape->channels / (heads * 2);
  const auto hn = heads * shape->images;
  const ir::TensorId xr = b.Reshape(b.Cont(f.input), ir::ShapeOf({pixels, r, 2, hn}));
  const ir::TensorId cs = b.Reshape(b.Cont(f.auxiliary->tensor), ir::ShapeOf({pixels, r, 2, hn}));
  const std::uint64_t half_bytes = pixels * r * 4;
  const std::array<std::uint64_t, 4> st{4, pixels * 4, half_bytes, 2 * half_bytes};
  const auto half_shape = ir::ShapeOf({pixels, r, 1, hn});
  const ir::TensorId x0 = b.Cont(b.View(xr, half_shape, st, 0));
  const ir::TensorId x1 = b.Cont(b.View(xr, half_shape, st, half_bytes));
  const ir::TensorId cos_t = b.Cont(b.View(cs, half_shape, st, 0));
  const ir::TensorId sin_t = b.Cont(b.View(cs, half_shape, st, half_bytes));
  const ir::TensorId y0 = b.Sub(b.Mul(x0, cos_t), b.Mul(x1, sin_t));
  const ir::TensorId y1 = b.Add(b.Mul(x1, cos_t), b.Mul(x0, sin_t));
  const ir::TensorId y =
      b.Reshape(b.Concat(y0, y1, 2),
                ir::ShapeOf({shape->width, shape->height, shape->channels, shape->images}));
  return SpatialValue{y, *shape};
}
std::expected<void, std::string> RopeSplitTableReference(SpatialRefIO& io) {
  auto shape = RopeSplitTableShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = shape ? Count(*shape) : std::nullopt;
  if (!shape || !elems || io.input.size() != *elems || io.auxiliary.size() != *elems)
    return std::unexpected("rope.split_table reference sizes differ");
  const auto pixels = shape->width * shape->height;
  const auto heads = static_cast<std::uint64_t>(io.instance.params.Int("heads"));
  const auto d = shape->channels / heads;
  const auto r = d / 2;
  io.output.assign(io.input.size(), 0.0);
  for (std::uint64_t n = 0; n < shape->images; ++n)
    for (std::uint64_t h = 0; h < heads; ++h)
      for (std::uint64_t i = 0; i < r; ++i)
        for (std::uint64_t p = 0; p < pixels; ++p) {
          const auto c0 = (h * d) + i;
          const auto c1 = c0 + r;
          const auto i0 = p + (pixels * (c0 + (shape->channels * n)));
          const auto i1 = p + (pixels * (c1 + (shape->channels * n)));
          const double x0 = io.input[i0];
          const double x1 = io.input[i1];
          const double c = io.auxiliary[i0];
          const double s = io.auxiliary[i1];
          io.output[i0] = (x0 * c) - (x1 * s);
          io.output[i1] = (x1 * c) + (x0 * s);
        }
  return {};
}
const SpatialOps kRopeSplitTable{.infer_shape = RopeSplitTableShape,
                                 .emit = RopeSplitTableEmit,
                                 .reference = RopeSplitTableReference,
                                 .max_nodes = 22};

// --------------------------------------------------------------- gate.heads
// Per-head gated attention output scaling: y = x * (scale * sigmoid(logits)).
// Input x: [W, H, heads * head_dim, N]; auxiliary logits: [W, H, heads, N].
constexpr std::array kGateHeadsParams{
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 100.0,
              .fallback = 2.0},
};
std::expected<SpatialShape, std::string> GateHeadsShape(const Instance& in, SpatialShape shape,
                                                        std::optional<SpatialShape> auxiliary) {
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  if (!Count(shape) || !auxiliary || !Count(*auxiliary) || shape.channels % heads != 0 ||
      auxiliary->width != shape.width || auxiliary->height != shape.height ||
      auxiliary->channels != heads || auxiliary->images != shape.images)
    return std::unexpected("gate.heads requires [W, H, heads*D, N] and [W, H, heads, N] logits");
  return shape;
}
std::expected<SpatialValue, std::string> GateHeadsEmit(SpatialFragment& f) {
  auto shape = GateHeadsShape(f.instance, f.shape,
                              f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!shape || !f.auxiliary || !f.weights.empty())
    return std::unexpected("gate.heads operands differ");
  auto& b = f.builder;
  const auto pixels = shape->width * shape->height;
  const auto heads = static_cast<std::uint64_t>(f.instance.params.Int("heads"));
  const auto d = shape->channels / heads;
  const auto scale = F32(f.instance.params.Real("scale"));
  ir::TensorId g = b.Unary(b.Cont(f.auxiliary->tensor), ir::UnaryFn::kSigmoid);
  if (scale != 1.0f) g = b.Scale(g, scale);
  g = b.Reshape(g, ir::ShapeOf({pixels, 1, heads, shape->images}));
  const ir::TensorId xr =
      b.Reshape(b.Cont(f.input), ir::ShapeOf({pixels, d, heads, shape->images}));
  const ir::TensorId y = b.Reshape(
      b.Mul(xr, g), ir::ShapeOf({shape->width, shape->height, shape->channels, shape->images}));
  return SpatialValue{y, *shape};
}
std::expected<void, std::string> GateHeadsReference(SpatialRefIO& io) {
  auto shape = GateHeadsShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = shape ? Count(*shape) : std::nullopt;
  const auto aux_elems = io.auxiliary_shape ? Count(*io.auxiliary_shape) : std::nullopt;
  if (!shape || !elems || !aux_elems || io.input.size() != *elems ||
      io.auxiliary.size() != *aux_elems)
    return std::unexpected("gate.heads reference sizes differ");
  const auto pixels = shape->width * shape->height;
  const auto heads = static_cast<std::uint64_t>(io.instance.params.Int("heads"));
  const auto d = shape->channels / heads;
  const double scale = F32(io.instance.params.Real("scale"));
  io.output.assign(io.input.size(), 0.0);
  for (std::uint64_t n = 0; n < shape->images; ++n)
    for (std::uint64_t h = 0; h < heads; ++h)
      for (std::uint64_t p = 0; p < pixels; ++p) {
        const double logit = io.auxiliary[p + (pixels * (h + (heads * n)))];
        const double gate = scale / (1.0 + std::exp(-logit));
        for (std::uint64_t i = 0; i < d; ++i) {
          const auto idx = p + (pixels * (((h * d) + i) + (shape->channels * n)));
          io.output[idx] = io.input[idx] * gate;
        }
      }
  return {};
}
const SpatialOps kGateHeads{.infer_shape = GateHeadsShape,
                            .emit = GateHeadsEmit,
                            .reference = GateHeadsReference,
                            .max_nodes = 8};

}  // namespace

const ComponentDef& ProjectionSpatial() {
  static constexpr std::array kNumericalProjectionRoles{std::string_view{"weight"}};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.bf16_input_and_result",
                    .change = ir::NumericalChange::kBf16ProductInputAndResult,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProjectionRoles,
                    .encodings = kSpatialEncodings},
      NumericalSite{.semantic = "product.tf32",
                    .change = ir::NumericalChange::kTf32ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProjectionRoles,
                    .encodings = numerics::kFloatEncodings},
  };
  static const ComponentDef def{.kind = "projection.spatial",
                                .row_local = true,
                                .params = kProjectionParams,
                                .roles = kProjectionRoles,
                                .numerical = kNumericalSites,
                                .shapes = ProjectionRoles,
                                .spatial = &kProjectionSpatial,
                                .emit = ProjectionTokenEmit,
                                .reference = ProjectionTokenReference};
  return def;
}
const ComponentDef& ResidualSpatial() {
  static const ComponentDef def{.kind = "residual.spatial",
                                .row_local = true,
                                .shapes = NoRoles,
                                .spatial = &kResidualSpatial,
                                .emit = AddTokenEmit,
                                .reference = AddTokenReference};
  return def;
}
const ComponentDef& ResidualDownsample() {
  static const ComponentDef def{
      .kind = "residual.downsample", .params = kDownParams, .shapes = NoRoles, .spatial = &kDown};
  return def;
}
const ComponentDef& ResidualUpsample() {
  static const ComponentDef def{
      .kind = "residual.upsample", .params = kDupParams, .shapes = NoRoles, .spatial = &kDup};
  return def;
}
const ComponentDef& AttentionSpatial() {
  // VEncFA: the bidirectional F32 attention may read K and V rounded to F16
  // (a flash kernel's operands); activation-only, joined with evidence.
  static constexpr std::array kF32Activations{format::Encoding::kF32};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "attention.f16_operands",
                    .change = ir::NumericalChange::kF16AttentionOperands,
                    .anchors = numerics::kAttentionAnchors,
                    .encodings = kF32Activations},
      NumericalSite{.semantic = "attention.f16_intermediates",
                    .change = ir::NumericalChange::kF16AttentionIntermediates,
                    .anchors = numerics::kAttentionAnchors,
                    .encodings = kF32Activations},
      NumericalSite{.semantic = "attention.tf32",
                    .change = ir::NumericalChange::kTf32Attention,
                    .anchors = numerics::kAttentionAnchors,
                    .encodings = kF32Activations},
  };
  static const ComponentDef def{.kind = "attention.spatial",
                                .params = kAttentionParams,
                                .numerical = kNumericalSites,
                                .shapes = NoRoles,
                                .spatial = &kAttention};
  return def;
}
const ComponentDef& AttentionCross() {
  static constexpr std::array kF32Activations{format::Encoding::kF32};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "attention.f16_operands",
                    .change = ir::NumericalChange::kF16AttentionOperands,
                    .anchors = numerics::kAttentionAnchors,
                    .encodings = kF32Activations},
  };
  static const ComponentDef def{.kind = "attention.cross",
                                .params = kCrossAttentionParams,
                                .numerical = kNumericalSites,
                                .shapes = NoRoles,
                                .spatial = &kCrossAttention};
  return def;
}
const ComponentDef& RopeSplitTable() {
  static const ComponentDef def{.kind = "rope.split_table",
                                .params = kRopeSplitTableParams,
                                .shapes = NoRoles,
                                .spatial = &kRopeSplitTable};
  return def;
}
const ComponentDef& GateHeads() {
  static const ComponentDef def{
      .kind = "gate.heads", .params = kGateHeadsParams, .shapes = NoRoles, .spatial = &kGateHeads};
  return def;
}
const ComponentDef& CacheKvUpdate() {
  static const ComponentDef def{.kind = "cache.kv_update",
                                .params = kKvUpdateParams,
                                .shapes = NoRoles,
                                .spatial = &kKvUpdate};
  return def;
}
}  // namespace llmp::components::defs
