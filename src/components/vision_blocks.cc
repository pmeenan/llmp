// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The vision towers' own blocks (slice P3a; docs/engine-components.md,
// "Vision encoders"): what an encoder stage needs besides the shared
// projections, norms, attention, residuals and convolutions.
//
// - image.input: the encoder's input contract and its first work. Its
//   input is the host's fitted image as F32 planes of byte / 255
//   (chat/image_preprocess.h), presented as rows [1, width * height, 3] (a
//   request's typed input); it reshapes them to [width, height, 3] and
//   normalizes each channel,
//   (x - mean) / std, in F32 on the device (the reference's arithmetic,
//   correctly rounded either side). Its parameters also carry the host's
//   resize (filter, pad, pad color) and the text that wraps an image's
//   rows in a prompt (media_begin, media_end), which the serving adapter
//   reads from the stored spec (runtime/engine_vision.h).
// - embedding.position: a learned table added to the rows (a ViT's
//   absolute position embedding), F32 [channels, positions], one row a
//   position in raster order; the rows must be the table's positions.
// - pool.average: a k x k average pool over a spatial value (Gemma 3's
//   projector reduces 64 x 64 patches to 16 x 16). Not the decision head's
//   pool.matrix (decision_head.cc), which weights token rows by a request's
//   host matrix: a fixed window over planes would need a [hw, hw/k^2]
//   matrix staged per image (4 MB for Gemma 3) and a layout round trip,
//   so the two stay distinct (slice P3a's S6 review). The LayerNorm is the
//   shared norm.layer (planes).
//
// Slice P3a-3 (Gemma 4's gemma4v towers) adds:
//
// - image.input's dynamic geometry (`align` > 0): the image keeps its own
//   fitted size (each side a multiple of `align`, at most `max_pixels`), the
//   input then its planes [width, height, 3] (the owner's shape), and
//   `width` x `height` only the first geometry's.
// - embedding.position's two axes (`axes` 2): a table F32 [channels,
//   positions, 2], one row a column's (x) in the first plane and a row's (y)
//   in the second, the patch at (x, y) adding both (llama.cpp gemma4v's
//   pos_x / pos_y lookups, HF Gemma4VisionPatchEmbedder).
// - rope.spatial: a ViT's axial 2-D rotation, each head's first half NEOX by
//   its patch's x, its second half by its y (llama.cpp gemma4v's add_pos,
//   HF Gemma4VisionRotaryEmbedding with apply_multidimensional_rope), the
//   positions the value's own grid (built in the graph).
// - glu.spatial: a gated activation of two values, act(gate) · up (a gated
//   MLP's GLU between its shared projections).
// - standardize.channel: (x - shift) · scale per channel, both learned
//   (HF Gemma4VisionModel's std_bias / std_scale).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "components/defs.h"
#include "components/rotation_reference.h"
#include "components/spatial.h"
#include "components/spatial_stream.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

std::expected<std::vector<RoleShape>, std::string> NoRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("vision blocks require a layer");
  return std::vector<RoleShape>{};
}

// ---------------------------------------------------------------- image.input

constexpr std::array<std::string_view, 4> kFilters{"bilinear", "bicubic", "lanczos", "area"};
constexpr std::array<std::string_view, 4> kPads{"none", "ceil", "nearest", "bottom_right"};
constexpr std::array<std::string_view, 3> kSpanLayers{"all", "windowed", "none"};
constexpr std::array<std::string_view, 3> kVideoText{"mmss", "seconds", "seconds_after"};
constexpr ParamSpec Real(std::string_view name) {
  return {.name = name, .type = ParamType::kReal, .least = -1.0e6, .most = 1.0e6};
}
constexpr ParamSpec Byte(std::string_view name) {
  return {.name = name,
          .type = ParamType::kInt,
          .required = false,
          .least = 0,
          .most = 255,
          .fallback = 0};
}
constexpr std::array kInputParams{
    ParamSpec{.name = "width", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "height", .type = ParamType::kInt, .least = 1, .most = 65536},
    Real("mean_r"),
    Real("mean_g"),
    Real("mean_b"),
    Real("std_r"),
    Real("std_g"),
    Real("std_b"),
    ParamSpec{.name = "filter", .type = ParamType::kName, .choices = kFilters},
    ParamSpec{.name = "pad", .type = ParamType::kName, .choices = kPads},
    Byte("pad_r"),
    Byte("pad_g"),
    Byte("pad_b"),
    // The text a prompt places before and after an image's rows (the
    // reference processor's; each one of the language model's control
    // tokens), as UTF-8 bytes: data for serving's chat rendering, no
    // device work.
    ParamSpec{.name = "media_begin",
              .type = ParamType::kInts,
              .required = false,
              .least = 1,
              .most = 255},
    ParamSpec{
        .name = "media_end", .type = ParamType::kInts, .required = false, .least = 1, .most = 255},
    // Optional control token inserted between consecutive rows of a 2-D
    // merged image grid (e.g. Pixtral's `[IMG_BREAK]`, token 12), and the
    // optional placeholder token repeated for each patch embedding when
    // `media_begin` is absent (e.g. Pixtral's `[IMG]`, token 10).
    ParamSpec{.name = "media_break",
              .type = ParamType::kInts,
              .required = false,
              .least = 1,
              .most = 255},
    ParamSpec{.name = "media_placeholder",
              .type = ParamType::kInts,
              .required = false,
              .least = 1,
              .most = 255},
    // When true, composite PNG alpha over white (255, 255, 255) instead of
    // dropping alpha (mistral-common's `image.py` for Pixtral).
    ParamSpec{.name = "white_alpha_bg",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // A dynamic geometry (0: the fixed width x height): each side of the
    // fitted image a multiple of `align` (a patch times the pool), its
    // pixels within [min_pixels, max_pixels] (llama.cpp mtmd's
    // calc_size_preserved_ratio bounds; 0: unbounded). The host's fit,
    // which the serving adapter reads from the stored spec.
    ParamSpec{.name = "align",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    ParamSpec{.name = "min_pixels",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1LL << 32,
              .fallback = 0},
    ParamSpec{.name = "max_pixels",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1LL << 32,
              .fallback = 0},
    ParamSpec{.name = "row_end_merge",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 4,
              .fallback = 0},
    ParamSpec{.name = "max_side",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    // Which of the language model's attention layers see an image's rows
    // bidirectionally (the reference's rule for this projector, data for
    // serving): "all" (absent; Gemma 3: llama.cpp's
    // LLAMA_NON_CAUSAL_TYPE_ALL) or "windowed", the sliding-window layers
    // only, the full layers causal (Gemma 4 26B-A4B and 31B: llama.cpp's
    // LLAMA_NON_CAUSAL_TYPE_SWA_ONLY, HF's use_bidirectional_attention
    // "vision"), or "none": the rows causal as text (Gemma 4 E2B and E4B,
    // mtmd_decode_use_non_causal).
    ParamSpec{
        .name = "span_layers", .type = ParamType::kName, .required = false, .choices = kSpanLayers},
    // Video (slice P5; data for serving, no device work): a video's frames
    // as images of this input, sampled as the reference video processor
    // does. `video_frames` uniform frames (transformers' default sampler:
    // index i * total / n; 0, absent: the encoder takes no video), each
    // fitted to at most `video_cells` cells (align x align pixels a cell)
    // by the processor's aspect-preserving floor, and `video_text` the text
    // around each frame's rows ("mmss": "MM:SS " before each, frames joined
    // by a space; Gemma 4's processor).
    ParamSpec{.name = "video_frames",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 16,
              .fallback = 0},
    ParamSpec{.name = "video_begin",
              .type = ParamType::kInts,
              .required = false,
              .least = 1,
              .most = 255},
    ParamSpec{
        .name = "video_end", .type = ParamType::kInts, .required = false, .least = 1, .most = 255},
    ParamSpec{.name = "block_separator",
              .type = ParamType::kInts,
              .required = false,
              .least = 1,
              .most = 255},
    ParamSpec{.name = "video_cells",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 20,
              .fallback = 0},
    ParamSpec{
        .name = "video_text", .type = ParamType::kName, .required = false, .choices = kVideoText},
    ParamSpec{.name = "video_fps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1000.0,
              .fallback = 0.0},
    ParamSpec{.name = "video_min_frames",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 16,
              .fallback = 0},
    ParamSpec{.name = "video_temporal_patch",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 16,
              .fallback = 1},
    ParamSpec{.name = "video_compression_ratio",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 16,
              .fallback = 1},
    ParamSpec{.name = "video_min_pixels",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1LL << 32,
              .fallback = 0},
    ParamSpec{.name = "video_max_pixels",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1LL << 32,
              .fallback = 0},
    // Multi-tile slicing (llava_uhd: Llama 4 Scout's 336x336 tiles, max 3
    // per side plus overview; 0: no tiling). Data for host preprocessing, no
    // device work.
    ParamSpec{.name = "max_tiles_per_side",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 16,
              .fallback = 0},
    // Mid-layer DeepStack residual injection target decoder layer indices
    // (e.g. [0, 1, 2] for Qwen3-Omni / Qwen3-VL): when non-empty, the
    // encoder outputs (1 + deepstack_layers.size()) * width channels
    // (main embeddings followed by each DeepStack slice in order). Data
    // for serving, no device work.
    ParamSpec{.name = "deepstack_layers",
              .type = ParamType::kInts,
              .required = false,
              .least = 0,
              .most = 1024},
    // When true (DeepSeek-V4.1's BF16 ViT + 3x3 aligner), the encoder pages
    // weights on demand for Encode() and releases resident backing afterward.
    ParamSpec{.name = "on_demand_encoder",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
};
constexpr std::array<std::string_view, 3> kMean{"mean_r", "mean_g", "mean_b"};
constexpr std::array<std::string_view, 3> kStd{"std_r", "std_g", "std_b"};

// The input is the image's pixels as rows, F32 [1, width * height, 3]
// (the same bytes as its planes [width, height, 3]: a request's typed
// input is rows); the output is its planes.
std::expected<SpatialShape, std::string> InputShape(const Instance& in, SpatialShape shape,
                                                    std::optional<SpatialShape> auxiliary) {
  auto w = static_cast<std::uint64_t>(in.params.Int("width"));
  auto h = static_cast<std::uint64_t>(in.params.Int("height"));
  if (const auto align = static_cast<std::uint64_t>(in.params.Int("align")); align != 0) {
    // A dynamic geometry: the owner's planes [w, h, 3, images] (1 for an
    // image, or 2 for a temporal pair of video frames), each side whole
    // multiples of the alignment, within the pixel bound.
    const auto most = static_cast<std::uint64_t>(in.params.Int("max_pixels"));
    const auto merge = static_cast<std::uint64_t>(in.params.Int("row_end_merge"));
    if (merge && align % merge != 0)
      return std::unexpected("merge does not divide image alignment");
    const auto patch = merge ? align / merge : align;
    if (auxiliary || !SpatialElements(shape) || shape.channels != 3 ||
        (shape.images != 1 && shape.images != 2) || shape.width == 0 || shape.height == 0 ||
        shape.width % patch != 0 || shape.height % patch != 0 ||
        (most != 0 && shape.width * shape.height > most))
      return std::unexpected(
          "a dynamic image input is one or two RGB images' planes, F32 [width, height, 3, images], "
          "each side a multiple of its alignment, within its pixel bound");
    w = shape.width;
    h = shape.height;
  } else if (auxiliary || !SpatialElements(shape) || shape != SpatialShape{1, w * h, 3, 1}) {
    return std::unexpected("an image input is one RGB image's pixels, F32 [1, width * height, 3]");
  }
  for (const auto name : kStd) {
    const double s = in.params.Real(name);
    if (!std::isfinite(s) || s == 0.0) return std::unexpected("an image input's std is zero");
  }
  return SpatialShape{w, h, 3, shape.images};
}
std::expected<SpatialValue, std::string> InputEmit(SpatialFragment& f) {
  auto shape = InputShape(f.instance, f.shape, std::nullopt);
  if (!shape || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("an image input's operands differ");
  // Per channel: a view of its plane across images, (x - mean) / std, joined again.
  const std::uint64_t plane = shape->width * shape->height;
  const std::uint64_t images = shape->images;
  const auto planes = f.builder.Reshape(f.builder.Cont(f.input),
                                        ir::ShapeOf({shape->width, shape->height, 3, images}));
  const std::array<std::uint64_t, 4> strides{4, shape->width * 4, plane * 4, plane * 12};
  ir::TensorId out{};
  for (std::uint64_t c = 0; c < 3; ++c) {
    const auto channel = f.builder.Cont(f.builder.View(
        planes, ir::ShapeOf({shape->width, shape->height, 1, images}), strides, c * plane * 4));
    const auto one = ir::ShapeOf({1, 1, 1, 1});
    const auto mean = f.builder.Fill(one, static_cast<float>(f.instance.params.Real(kMean[c])));
    const auto sd = f.builder.Fill(one, static_cast<float>(f.instance.params.Real(kStd[c])));
    const auto normalized = f.builder.Div(f.builder.Sub(channel, mean), sd);
    out = c == 0 ? normalized : f.builder.Concat(out, normalized, 2);
  }
  return SpatialValue{out, *shape};
}
std::expected<void, std::string> InputReference(SpatialRefIO& io) {
  auto shape = InputShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = SpatialElements(io.shape);
  if (!shape || !elems || io.input.size() != *elems || !io.kernel.empty() || !io.bias.empty() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("an image input reference's operands differ");
  const std::uint64_t plane = shape->width * shape->height;
  io.output.resize(io.input.size());
  for (std::size_t i = 0; i < io.input.size(); ++i) {
    const std::size_t c = (i / plane) % 3;
    // F32, as the reference processor and the device compute it.
    const auto x = static_cast<float>(io.input[i]);
    const auto m = static_cast<float>(io.instance.params.Real(kMean[c]));
    const auto s = static_cast<float>(io.instance.params.Real(kStd[c]));
    io.output[i] = (x - m) / s;
  }
  return {};
}
const SpatialOps kInput{InputShape, InputEmit, InputReference, 24};

// --------------------------------------------------------- embedding.position

constexpr std::array<std::string_view, 2> kPositionCorners{"aligned", "half_pixel"};
constexpr std::array<std::string_view, 2> kPositionPadding{"clamp", "zeros"};
constexpr std::array kPositionParams{
    ParamSpec{.name = "channels", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "positions", .type = ParamType::kInt, .least = 1, .most = 1U << 24U},
    // 2: a table a plane an axis (x, then y), [channels, positions, 2];
    // the value's patch at (x, y) adds row x of the first and row y of the
    // second. Planes only.
    ParamSpec{.name = "axes",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 2,
              .fallback = 1},
    // A square table of side x side positions (row y · side + x), resized
    // to the value's planes bilinearly with aligned corners (Qwen-VL's
    // fast_pos_embed_interpolate, llama.cpp's resize_position_embeddings
    // with GGML_SCALE_FLAG_ALIGN_CORNERS), then added. 0: none. Planes only.
    ParamSpec{.name = "side",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 4096,
              .fallback = 0},
    // With side: the resize's sampling grid. aligned (the default): the
    // corners' centres meet, s = o (side - 1) / (n - 1); half-pixel
    // (PyTorch's align_corners=False, GGML's bilinear without
    // ALIGN_CORNERS): s = (o + 1/2) side / n - 1/2, clamped to the table
    // unless padding="zeros".
    ParamSpec{.name = "corners",
              .type = ParamType::kName,
              .required = false,
              .choices = kPositionCorners},
    // With side: border handling for out-of-range coordinates. clamp (default)
    // clamps s to [0, side - 1]; zeros leaves s unclamped so out-of-range
    // neighbors contribute weight 0 (PyTorch grid_sample padding_mode="zeros").
    ParamSpec{.name = "padding",
              .type = ParamType::kName,
              .required = false,
              .choices = kPositionPadding},
    // With side: RADIO's Cropped Position Embedding (CPE) — bilinearly resize
    // the square side x side table to max(w, h) x max(w, h) and crop [:w, :h].
    ParamSpec{.name = "crop_square", .type = ParamType::kBool, .required = false, .fallback = 0},
    // With side: swap (height, width) when computing the resampled table grid
    // (Muse Glimmer 1.5's trainer quirk: meshgrid(pos_h, pos_w, indexing="xy"),
    // matched by transformers, vLLM, and SGLang).
    ParamSpec{.name = "swap_hw", .type = ParamType::kBool, .required = false, .fallback = 0},
    // Allow inputs shorter than `positions` (1-axis decoder tables: slice the
    // first width * height * images rows of the table).
    ParamSpec{.name = "slice", .type = ParamType::kBool, .required = false, .fallback = 0},
    // Absolute positions may start after the padding row.
    ParamSpec{.name = "offset",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1U << 24U,
              .fallback = 0},
    // Broadcast row 0 of `table` to every position (BERT/ALBERT token_type_embeddings
    // when token_type_ids is all zeros).
    ParamSpec{.name = "constant_first", .type = ParamType::kBool, .required = false, .fallback = 0},
};
constexpr std::array kPositionRoles{
    WeightRole{.name = "table",
               .encodings = kNormEncodings,
               .import_transform = {.squeeze_rank = 3, .squeeze_axes = 0b100}}};

bool TwoAxes(const Instance& in) { return in.params.Int("axes") == 2; }
bool SliceTable(const Instance& in) { return in.params.Flag("slice"); }
bool ConstantFirst(const Instance& in) { return in.params.Flag("constant_first"); }
std::uint64_t Side(const Instance& in) { return static_cast<std::uint64_t>(in.params.Int("side")); }
bool HalfPixel(const Instance& in) { return in.params.Name("corners") == "half_pixel"; }
bool ZeroPad(const Instance& in) { return in.params.Name("padding") == "zeros"; }
bool CropSquare(const Instance& in) { return in.params.Flag("crop_square"); }
bool SwapHw(const Instance& in) { return in.params.Flag("swap_hw"); }
// Output o's source position in a table of `side` resized to n.
struct Sampling {
  double ratio = 0, bias = 0;
  bool clamp = false;
};
Sampling SamplingOf(std::uint64_t side, std::uint64_t n, bool half) {
  if (half)
    return {.ratio = static_cast<double>(side) / static_cast<double>(n),
            .bias = (0.5 * static_cast<double>(side) / static_cast<double>(n)) - 0.5,
            .clamp = true};
  return {.ratio = n > 1 ? static_cast<double>(side - 1) / static_cast<double>(n - 1) : 0.0};
}
ir::TensorId IotaF32(ir::Builder& b, std::uint64_t n);
// Bilinear weights, F32 [side, n_out]: output o in [0, n_out) samples a grid
// of size `n_grid` (n_grid == n_out for direct resize; max(w, h) for CPE
// crop_square) from a table of size `side`.
ir::TensorId CornerWeights(ir::Builder& b, ir::TensorId iota, std::uint64_t side,
                           std::uint64_t n_out, std::uint64_t n_grid, bool half, bool zero_pad) {
  const auto sampling = SamplingOf(side, n_grid, half);
  const auto first = [&](std::uint64_t m) {
    return b.Cont(b.View(iota, ir::ShapeOf({m}), {4, m * 4, m * 4, m * 4}, 0));
  };
  const auto index =
      b.Repeat(b.Reshape(first(side), ir::ShapeOf({side, 1})), ir::ShapeOf({side, n_out}));
  auto at =
      b.Scale(first(n_out), static_cast<float>(sampling.ratio), static_cast<float>(sampling.bias));
  if (sampling.clamp && !zero_pad) at = b.Clamp(at, 0.0F, static_cast<float>(side - 1));
  const auto source = b.Repeat(b.Reshape(at, ir::ShapeOf({1, n_out})), ir::ShapeOf({side, n_out}));
  const auto distance = b.Unary(b.Sub(source, index), ir::UnaryFn::kAbs);
  return b.Unary(b.Scale(distance, -1.0F, 1.0F), ir::UnaryFn::kRelu);
}
double CornerWeight(std::uint64_t i, std::uint64_t o, std::uint64_t side, std::uint64_t n,
                    bool half, bool zero_pad) {
  const auto sampling = SamplingOf(side, n, half);
  double at = (static_cast<double>(o) * sampling.ratio) + sampling.bias;
  if (sampling.clamp && !zero_pad) at = std::clamp(at, 0.0, static_cast<double>(side - 1));
  return std::max(0.0, 1.0 - std::abs(at - static_cast<double>(i)));
}

std::expected<std::vector<RoleShape>, std::string> PositionRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("a position table requires a layer");
  const auto c = static_cast<std::uint64_t>(in.params.Int("channels"));
  const auto n = static_cast<std::uint64_t>(in.params.Int("positions"));
  if (TwoAxes(in)) return std::vector<RoleShape>{Role(0, {c, n, 2})};
  return std::vector<RoleShape>{Role(0, {c, n})};
}
std::expected<FragmentOut, std::string> PositionEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  if (TwoAxes(f.instance) || Side(f.instance) != 0 || HalfPixel(f.instance) ||
      ZeroPad(f.instance) || CropSquare(f.instance) || SwapHw(f.instance))
    return std::unexpected("a two-axis or resized position table needs its value's planes");
  const auto& x = f.b.tensor(f.stream);
  if (!f.stream.valid() ||
      x.ne(0) != static_cast<std::uint64_t>(f.instance.params.Int("channels")) ||
      x.ne(1) != static_cast<std::uint64_t>(f.instance.params.Int("positions")) || x.ne(2) != 1 ||
      x.ne(3) != 1)
    return std::unexpected("a position table's rows are not the stream's");
  return FragmentOut{.stream = f.b.Add(f.stream, NormScale(f.b, f.Weight(0)))};
}
std::expected<void, std::string> PositionReference(RefIO& io) {
  if (TwoAxes(*io.instance) || Side(*io.instance) != 0 || HalfPixel(*io.instance) ||
      ZeroPad(*io.instance) || CropSquare(*io.instance) || SwapHw(*io.instance))
    return std::unexpected(
        "a two-axis or resized position table's reference needs its value's planes");
  const auto c = static_cast<std::uint64_t>(io.instance->params.Int("channels"));
  const auto n = static_cast<std::uint64_t>(io.instance->params.Int("positions"));
  if (io.rows() != n || io.stream.size() != c * n || io.weights.size() != 1 ||
      io.weights[0].size() != c * n)
    return std::unexpected("a position table reference's extents differ");
  for (std::size_t i = 0; i < io.stream.size(); ++i) io.stream[i] += io.weights[0][i];
  return {};
}
std::expected<SpatialShape, std::string> PositionShape(const Instance& in, SpatialShape shape,
                                                       std::optional<SpatialShape> auxiliary) {
  const auto positions = static_cast<std::uint64_t>(in.params.Int("positions"));
  const auto offset = static_cast<std::uint64_t>(in.params.Int("offset"));
  if (offset && (!SliceTable(in) || ConstantFirst(in) || TwoAxes(in) || Side(in) || auxiliary ||
                 offset >= positions))
    return std::unexpected("position offset requires a sliced one-axis table");
  if ((HalfPixel(in) || ZeroPad(in) || CropSquare(in) || SwapHw(in)) && Side(in) == 0)
    return std::unexpected(
        "a position table's corners, padding, crop_square, or swap_hw apply to a resized (side) "
        "table only");
  if (const auto side = Side(in); side != 0) {
    if (TwoAxes(in) || auxiliary || !SpatialElements(shape) || shape.images != 1 ||
        side * side != positions || std::cmp_not_equal(shape.channels, in.params.Int("channels")) ||
        shape.width > 65536 || shape.height > 65536)
      return std::unexpected("a resized position table's geometry does not hold the value's");
    return shape;
  }
  if (TwoAxes(in)) {
    if (auxiliary || !SpatialElements(shape) || shape.images != 1 ||
        std::cmp_not_equal(shape.channels, in.params.Int("channels")) || shape.width > positions ||
        shape.height > positions)
      return std::unexpected("a two-axis position table's geometry does not hold the value's");
    return shape;
  }
  const auto pixels = shape.width * shape.height * shape.images;
  if (auxiliary) {
    if (ConstantFirst(in) || !SpatialElements(shape) || !SpatialElements(*auxiliary) ||
        std::cmp_not_equal(shape.channels, in.params.Int("channels")) ||
        auxiliary->width != pixels || auxiliary->channels != 1 || auxiliary->images != 1 ||
        auxiliary->height == 0 || pixels == 0 || pixels > positions)
      return std::unexpected("an indexed position table's geometry is not the value's");
    return shape;
  }
  bool length_ok = (shape.width * shape.height == positions);
  if (ConstantFirst(in)) {
    length_ok = pixels > 0 && positions >= 1;
  } else if (SliceTable(in)) {
    length_ok = pixels > 0 && pixels <= positions - offset;
  }
  if (!SpatialElements(shape) || std::cmp_not_equal(shape.channels, in.params.Int("channels")) ||
      !length_ok)
    return std::unexpected("a position table's geometry is not the value's");
  return shape;
}
// Two axes: the value's planes [w, h, c] plus the x table's first w rows
// as [w, 1, c] and the y table's first h rows as [1, h, c] (each
// broadcast: the patch at (x, y) adds x's then y's, llama.cpp's order).
// A square table resized (side): its [c, x, y] contracted over x by the
// columns' weights, then over y by the rows', as two products, the result
// [c, w, h] laid out as planes and added.
std::expected<SpatialValue, std::string> ResizedPositionEmit(SpatialFragment& f) {
  auto shape = PositionShape(f.instance, f.shape, std::nullopt);
  if (!shape || f.weights.size() != 1 || f.auxiliary || f.carry)
    return std::unexpected("a resized position table's operands differ");
  auto& b = f.builder;
  const std::uint64_t w = shape->width;
  const std::uint64_t h = shape->height;
  const std::uint64_t c = shape->channels;
  const std::uint64_t side = Side(f.instance);
  const std::uint64_t eff_w = SwapHw(f.instance) ? h : w;
  const std::uint64_t eff_h = SwapHw(f.instance) ? w : h;
  const std::uint64_t grid_w = CropSquare(f.instance) ? std::max(eff_w, eff_h) : eff_w;
  const std::uint64_t grid_h = CropSquare(f.instance) ? std::max(eff_w, eff_h) : eff_h;
  const auto iota = IotaF32(b, std::max({side, w, h}));
  const auto table = b.Reshape(NormScale(b, f.weights[0]), ir::ShapeOf({c, side, side}));
  // [x, c, y] · columns' [x, eff_w] -> [c y, eff_w], as [y, c, eff_w].
  const auto by_x =
      b.Reshape(b.Cont(b.Permute(table, {1, 0, 2, 3})), ir::ShapeOf({side, c * side}));
  const auto across = b.MatMul(by_x, CornerWeights(b, iota, side, eff_w, grid_w,
                                                   HalfPixel(f.instance), ZeroPad(f.instance)));
  const auto by_y =
      b.Reshape(b.Cont(b.Permute(b.Reshape(across, ir::ShapeOf({c, side, eff_w})), {1, 0, 2, 3})),
                ir::ShapeOf({side, c * eff_w}));
  const auto resized = b.MatMul(by_y, CornerWeights(b, iota, side, eff_h, grid_h,
                                                    HalfPixel(f.instance), ZeroPad(f.instance)));
  // [c, eff_w, eff_h] -> planes [eff_w, eff_h, c], reshaped to [w, h, c, 1] in flat patch order.
  const auto planes =
      b.Cont(b.Permute(b.Reshape(resized, ir::ShapeOf({c, eff_w, eff_h})), {2, 0, 1, 3}));
  return SpatialValue{b.Add(b.Cont(f.input), b.Reshape(planes, ir::ShapeOf({w, h, c, 1}))), *shape};
}
std::expected<SpatialValue, std::string> PositionSpatialEmit(SpatialFragment& f) {
  if (Side(f.instance) != 0) return ResizedPositionEmit(f);
  if (f.auxiliary) {
    auto shape = PositionShape(f.instance, f.shape, f.auxiliary->shape);
    if (!shape || f.weights.size() != 1 || f.carry)
      return std::unexpected("an indexed position table's operands differ");
    auto& b = f.builder;
    const std::uint64_t hw = shape->width * shape->height;
    const std::uint64_t pixels = hw * shape->images;
    const std::uint64_t c = shape->channels;
    const auto table = NormScale(b, f.weights[0]);
    const auto aux = b.Cont(f.auxiliary->tensor);
    const auto ids = f.auxiliary->shape.height == 1
                         ? b.Reshape(aux, ir::ShapeOf({pixels}))
                         : b.Cont(b.View(aux, ir::ShapeOf({pixels}),
                                         {4, pixels * 4, pixels * 4, pixels * 4}, 0));
    const auto rows = b.GetRows(table, ids);  // [c, w*h*images]
    const auto perm =
        b.Cont(b.Permute(b.Reshape(rows, ir::ShapeOf({c, hw, shape->images})), {1, 0, 2, 3}));
    const auto planes =
        b.Reshape(perm, ir::ShapeOf({shape->width, shape->height, c, shape->images}));
    return SpatialValue{b.Add(b.Cont(f.input), planes), *shape};
  }
  if (!TwoAxes(f.instance) && ConstantFirst(f.instance)) {
    auto shape = PositionShape(f.instance, f.shape, std::nullopt);
    if (!shape || f.weights.size() != 1 || f.auxiliary || f.carry)
      return std::unexpected("a constant-first position table's operands differ");
    auto& b = f.builder;
    const std::uint64_t c = shape->channels;
    const auto table = f.weights[0];
    const auto& fmt = b.tensor(table).format;
    const std::uint64_t e = format::Info(fmt.encoding).element_bits / 8;
    if (fmt.layout != format::Layout::kDense || format::Info(fmt.encoding).quantized || e == 0)
      return std::unexpected("a constant-first position table is not dense");
    const auto view = b.View(table, ir::ShapeOf({c, 1}), {e, c * e, c * e, c * e}, 0);
    const auto row0 = NormScale(b, b.Cont(view));
    const auto planes = b.Reshape(row0, ir::ShapeOf({1, 1, c, 1}));
    return SpatialValue{b.Add(b.Cont(f.input), planes), *shape};
  }
  if (!TwoAxes(f.instance) && !SliceTable(f.instance)) {
    if (f.shape.images == 1) return EmitSpatialStream<SpatialStreamLayout::kChannelRows>(f);
    auto shape = PositionShape(f.instance, f.shape, std::nullopt);
    if (!shape || f.weights.size() != 1 || f.auxiliary || f.carry)
      return std::unexpected("a position table's operands differ");
    auto& b = f.builder;
    const auto table = NormScale(b, f.weights[0]);
    const auto planes = b.Reshape(b.Cont(b.Transpose(table)),
                                  ir::ShapeOf({shape->width, shape->height, shape->channels, 1}));
    return SpatialValue{b.Add(b.Cont(f.input), planes), *shape};
  }
  if (!TwoAxes(f.instance) && SliceTable(f.instance)) {
    auto shape = PositionShape(f.instance, f.shape, std::nullopt);
    if (!shape || f.weights.size() != 1 || f.auxiliary || f.carry)
      return std::unexpected("a sliced position table's operands differ");
    auto& b = f.builder;
    const std::uint64_t hw = shape->width * shape->height;
    const std::uint64_t c = shape->channels;
    const std::uint64_t n = shape->images;
    const auto table = f.weights[0];
    const auto& fmt = b.tensor(table).format;
    const std::uint64_t e = format::Info(fmt.encoding).element_bits / 8;
    if (fmt.layout != format::Layout::kDense || format::Info(fmt.encoding).quantized || e == 0)
      return std::unexpected("a sliced position table is not dense");
    const auto view = b.View(table, ir::ShapeOf({c, hw, n}), {e, c * e, c * hw * e, c * hw * n * e},
                             static_cast<std::uint64_t>(f.instance.params.Int("offset")) * c * e);
    const auto sliced = NormScale(b, b.Cont(b.Permute(view, {1, 0, 2, 3})));  // [w*h, c, images]
    const auto planes = b.Reshape(sliced, ir::ShapeOf({shape->width, shape->height, c, n}));
    return SpatialValue{b.Add(b.Cont(f.input), planes), *shape};
  }
  auto shape = PositionShape(f.instance, f.shape, std::nullopt);
  if (!shape || f.weights.size() != 1 || f.auxiliary || f.carry)
    return std::unexpected("a two-axis position table's operands differ");
  auto& b = f.builder;
  const std::uint64_t w = shape->width;
  const std::uint64_t h = shape->height;
  const std::uint64_t c = shape->channels;
  const auto positions = static_cast<std::uint64_t>(f.instance.params.Int("positions"));
  const auto table = f.weights[0];
  const auto& format = b.tensor(table).format;
  const std::uint64_t e = format::Info(format.encoding).element_bits / 8;
  if (format.layout != format::Layout::kDense || format::Info(format.encoding).quantized || e == 0)
    return std::unexpected("a two-axis position table is not dense");
  const auto axis = [&](std::uint64_t rows, std::uint64_t plane) {
    const auto view = b.View(table, ir::ShapeOf({c, rows}), {e, c * e, c * rows * e, c * rows * e},
                             plane * positions * c * e);
    return NormScale(b, b.Cont(b.Transpose(view)));  // [rows, c]
  };
  const auto x = b.Reshape(axis(w, 0), ir::ShapeOf({w, 1, c, 1}));
  const auto y = b.Reshape(axis(h, 1), ir::ShapeOf({1, h, c, 1}));
  return SpatialValue{b.Add(b.Add(b.Cont(f.input), x), y), *shape};
}
std::expected<void, std::string> PositionSpatialReference(SpatialRefIO& io) {
  const auto table_of = [&] {
    if (!io.kernel.empty()) return io.kernel;
    if (io.weights.size() == 1) return io.weights[0];
    return std::span<const float>{};
  };
  if (const auto side = Side(io.instance); side != 0) {
    auto shape = PositionShape(io.instance, io.shape, io.auxiliary_shape);
    const auto table = table_of();
    const auto elems = SpatialElements(io.shape);
    if (!shape || !elems || io.input.size() != *elems || !io.carry.empty() || !io.auxiliary.empty())
      return std::unexpected("a resized position table reference's operands differ");
    const std::uint64_t w = shape->width;
    const std::uint64_t h = shape->height;
    const std::uint64_t c = shape->channels;
    if (table.size() != c * side * side)
      return std::unexpected("a resized position table reference's table differs");
    const std::uint64_t eff_w = SwapHw(io.instance) ? h : w;
    const std::uint64_t eff_h = SwapHw(io.instance) ? w : h;
    const std::uint64_t grid_w = CropSquare(io.instance) ? std::max(eff_w, eff_h) : eff_w;
    const std::uint64_t grid_h = CropSquare(io.instance) ? std::max(eff_w, eff_h) : eff_h;
    io.output.resize(io.input.size());
    for (std::uint64_t ch = 0; ch < c; ++ch)
      for (std::uint64_t y = 0; y < eff_h; ++y)
        for (std::uint64_t x = 0; x < eff_w; ++x) {
          double sum = 0;
          for (std::uint64_t j = 0; j < side; ++j) {
            const double wy =
                CornerWeight(j, y, side, grid_h, HalfPixel(io.instance), ZeroPad(io.instance));
            if (wy == 0) continue;
            for (std::uint64_t i = 0; i < side; ++i) {
              const double wx =
                  CornerWeight(i, x, side, grid_w, HalfPixel(io.instance), ZeroPad(io.instance));
              if (wx != 0) sum += wx * wy * table[ch + (c * (i + (side * j)))];
            }
          }
          const auto at = x + (eff_w * (y + (eff_h * ch)));
          io.output[at] = io.input[at] + sum;
        }
    return {};
  }
  if (io.auxiliary_shape) {
    auto shape = PositionShape(io.instance, io.shape, io.auxiliary_shape);
    const auto table = table_of();
    const auto elems = SpatialElements(io.shape);
    const auto aux_elems = SpatialElements(*io.auxiliary_shape);
    if (!shape || !elems || !aux_elems || io.input.size() != *elems ||
        io.auxiliary.size() != *aux_elems || !io.carry.empty())
      return std::unexpected("an indexed position table reference's operands differ");
    const std::uint64_t hw = shape->width * shape->height;
    const std::uint64_t c = shape->channels;
    const std::uint64_t n = shape->images;
    const auto positions = static_cast<std::uint64_t>(io.instance.params.Int("positions"));
    if (table.size() != c * positions)
      return std::unexpected("an indexed position table reference's table differs");
    io.output.resize(io.input.size());
    for (std::uint64_t img = 0; img < n; ++img) {
      for (std::uint64_t p_in = 0; p_in < hw; ++p_in) {
        const std::uint64_t p = p_in + (hw * img);
        const auto idx = static_cast<std::int64_t>(io.auxiliary[p]);
        if (idx < 0 || std::cmp_greater_equal(idx, positions))
          return std::unexpected("indexed position out of bounds");
        for (std::uint64_t ch = 0; ch < c; ++ch) {
          const std::uint64_t at = p_in + (hw * (ch + (c * img)));
          io.output[at] = io.input[at] + table[ch + (c * static_cast<std::uint64_t>(idx))];
        }
      }
    }
    return {};
  }
  if (!TwoAxes(io.instance) && ConstantFirst(io.instance)) {
    auto shape = PositionShape(io.instance, io.shape, io.auxiliary_shape);
    const auto table = table_of();
    const auto elems = SpatialElements(io.shape);
    if (!shape || !elems || io.input.size() != *elems || !io.carry.empty() || !io.auxiliary.empty())
      return std::unexpected("a constant-first position table reference's operands differ");
    const std::uint64_t hw = shape->width * shape->height;
    const std::uint64_t c = shape->channels;
    const std::uint64_t n = shape->images;
    const auto positions = static_cast<std::uint64_t>(io.instance.params.Int("positions"));
    if (table.size() != c * positions)
      return std::unexpected("a constant-first position table reference's table differs");
    io.output.resize(io.input.size());
    for (std::uint64_t img = 0; img < n; ++img)
      for (std::uint64_t ch = 0; ch < c; ++ch)
        for (std::uint64_t p_in = 0; p_in < hw; ++p_in) {
          const std::uint64_t at = p_in + (hw * (ch + (c * img)));
          io.output[at] = io.input[at] + table[ch];
        }
    return {};
  }
  if (!TwoAxes(io.instance) && !SliceTable(io.instance)) {
    if (io.shape.images > 1) return RunPerImageReference(io, PositionSpatialReference);
    return RunSpatialStreamReference<>(io);
  }
  if (!TwoAxes(io.instance) && SliceTable(io.instance)) {
    auto shape = PositionShape(io.instance, io.shape, io.auxiliary_shape);
    const auto table = table_of();
    const auto elems = SpatialElements(io.shape);
    if (!shape || !elems || io.input.size() != *elems || !io.carry.empty() || !io.auxiliary.empty())
      return std::unexpected("a sliced position table reference's operands differ");
    const std::uint64_t hw = shape->width * shape->height;
    const std::uint64_t c = shape->channels;
    const std::uint64_t n = shape->images;
    const auto positions = static_cast<std::uint64_t>(io.instance.params.Int("positions"));
    if (table.size() != c * positions)
      return std::unexpected("a sliced position table reference's table differs");
    io.output.resize(io.input.size());
    for (std::uint64_t img = 0; img < n; ++img)
      for (std::uint64_t ch = 0; ch < c; ++ch)
        for (std::uint64_t p_in = 0; p_in < hw; ++p_in) {
          const std::uint64_t p =
              p_in + (hw * img) + static_cast<std::uint64_t>(io.instance.params.Int("offset"));
          const std::uint64_t at = p_in + (hw * (ch + (c * img)));
          io.output[at] = io.input[at] + table[ch + (c * p)];
        }
    return {};
  }
  auto shape = PositionShape(io.instance, io.shape, io.auxiliary_shape);
  const auto table = table_of();
  const auto elems = SpatialElements(io.shape);
  if (!shape || !elems || io.input.size() != *elems || !io.carry.empty() || !io.auxiliary.empty())
    return std::unexpected("a two-axis position table reference's operands differ");
  const std::uint64_t w = shape->width;
  const std::uint64_t h = shape->height;
  const std::uint64_t c = shape->channels;
  const auto positions = static_cast<std::uint64_t>(io.instance.params.Int("positions"));
  if (table.size() != c * positions * 2)
    return std::unexpected("a two-axis position table reference's table differs");
  io.output.resize(io.input.size());
  for (std::uint64_t ch = 0; ch < c; ++ch)
    for (std::uint64_t y = 0; y < h; ++y)
      for (std::uint64_t x = 0; x < w; ++x) {
        const auto at = x + (w * (y + (h * ch)));
        io.output[at] = io.input[at] + table[ch + (c * x)] + table[ch + (c * (y + positions))];
      }
  return {};
}
// Two axes: each axis's view, transpose, cont, convert and reshape (10),
// the input's cont and two adds: 13.
// Resized: the iota (1 + 2 · 16 at most, sides to 65536), each axis's
// weights (13, and a clamp for half-pixel), the table's scale (2 at most) and reshape, the columns'
// permute, cont and reshape (3), two products, the rows' reshape, permute,
// cont and reshape (4), the planes' reshape, permute and cont (3), the
// input's cont, the reshape and the add: 77 (79 half-pixel).
const SpatialOps kPosition{.infer_shape = PositionShape,
                           .emit = PositionSpatialEmit,
                           .reference = PositionSpatialReference,
                           .max_nodes = 80,
                           .auxiliary_encoding = format::Encoding::kI32};

// --------------------------------------------------------------- pool.average

constexpr std::array kPoolParams{
    ParamSpec{.name = "kernel", .type = ParamType::kInt, .least = 2, .most = 8}};

std::expected<SpatialShape, std::string> PoolShape(const Instance& in, SpatialShape shape,
                                                   std::optional<SpatialShape> auxiliary) {
  const auto k = static_cast<std::uint64_t>(in.params.Int("kernel"));
  if (auxiliary || !SpatialElements(shape) || shape.images != 1 || shape.width % k != 0 ||
      shape.height % k != 0)
    return std::unexpected("an average pool's kernel does not tile its value");
  shape.width /= k;
  shape.height /= k;
  return shape;
}
std::expected<SpatialValue, std::string> PoolEmit(SpatialFragment& f) {
  auto out = PoolShape(f.instance, f.shape, std::nullopt);
  if (!out || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("an average pool's operands differ");
  auto& b = f.builder;
  const auto k = static_cast<std::uint64_t>(f.instance.params.Int("kernel"));
  const std::uint64_t w = f.shape.width;
  const std::uint64_t h = f.shape.height;
  const std::uint64_t c = f.shape.channels;
  // The k strided views along x summed, then along y, then the average
  // (elementwise adds over views: no reduction op in a stateless graph).
  // Each view keeps a unit step in its first dimension: one column of k
  // (dx) over [k, w / k, h, c], then one row of k (dy) over [w / k, k,
  // h / k, c].
  const auto x = b.Cont(f.input);
  const std::uint64_t wk = w / k;
  const std::uint64_t hk = h / k;
  ir::TensorId across{};
  for (std::uint64_t dx = 0; dx < k; ++dx) {
    const auto v = b.View(x, ir::ShapeOf({1, wk, h, c}), {4, k * 4, w * 4, w * h * 4}, dx * 4);
    const auto column = b.Reshape(b.Cont(v), ir::ShapeOf({wk, h, c, 1}));
    across = dx == 0 ? column : b.Add(across, column);
  }
  ir::TensorId down{};
  for (std::uint64_t dy = 0; dy < k; ++dy) {
    const auto v = b.View(across, ir::ShapeOf({wk, 1, hk, c}), {4, wk * 4, wk * k * 4, wk * h * 4},
                          dy * wk * 4);
    const auto row = b.Reshape(b.Cont(v), ir::ShapeOf({wk, hk, c, 1}));
    down = dy == 0 ? row : b.Add(down, row);
  }
  return SpatialValue{b.Scale(down, 1.0F / static_cast<float>(k * k)), *out};
}
std::expected<void, std::string> PoolReference(SpatialRefIO& io) {
  auto out = PoolShape(io.instance, io.shape, io.auxiliary_shape);
  const auto in_elems = SpatialElements(io.shape);
  const auto out_elems = out ? SpatialElements(*out) : std::nullopt;
  if (!out || !in_elems || !out_elems || io.input.size() != *in_elems || !io.kernel.empty() ||
      !io.bias.empty() || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("an average pool reference's operands differ");
  const auto k = static_cast<std::uint64_t>(io.instance.params.Int("kernel"));
  const std::uint64_t w = io.shape.width;
  const std::uint64_t h = io.shape.height;
  io.output.assign(static_cast<std::size_t>(*out_elems), 0.0);
  for (std::uint64_t ch = 0; ch < io.shape.channels; ++ch)
    for (std::uint64_t y = 0; y < out->height; ++y)
      for (std::uint64_t x = 0; x < out->width; ++x) {
        double sum = 0;
        for (std::uint64_t dy = 0; dy < k; ++dy)
          for (std::uint64_t dx = 0; dx < k; ++dx)
            sum += io.input[((x * k) + dx) + (w * (((y * k) + dy) + (h * ch)))];
        io.output[x + (out->width * (y + (out->height * ch)))] = sum / static_cast<double>(k * k);
      }
  return {};
}
// A copy, 2k views, copies and reshapes, 2(k - 1) adds and the scale:
// 1 + 3k + (k - 1) + 3k + (k - 1) + 1 nodes: 64 at k = 8.
const SpatialOps kPool{PoolShape, PoolEmit, PoolReference, 64};

// --------------------------------------------------------------- merge.spatial

// Each k x k block of the value's patches as one patch of k k times the
// channels, the block's patches' channels in raster order (row by row, x
// fastest): Qwen-VL's spatial merge (its tokens grouped by block, then
// viewed as k k times the width: llama.cpp qwen3vl.cpp's reshape of the
// block-ordered rows, HF's Qwen3VLVisionPatchMerger).
// `order`: a merged row's channels by the block's patches in row order,
// (dy k + dx) c + ch (mtmd's qwen3vl, the default), column order,
// (dx k + dy) c + ch, unfold order (ch k + dy) k + dx (PyTorch F.unfold /
// ggml_im2col, Pixtral's patch merger), or row_transposed (row order with
// the output spatial grid transposed (x, y) -> (y, x), Llama 4's pixel
// shuffle).
constexpr std::array<std::string_view, 4> kMergeOrders{"row", "column", "unfold", "row_transposed"};
constexpr std::array kMergeParams{
    ParamSpec{.name = "kernel", .type = ParamType::kInt, .least = 2, .most = 4},
    ParamSpec{
        .name = "order", .type = ParamType::kName, .required = false, .choices = kMergeOrders}};
bool ColumnOrder(const Instance& in) { return in.params.Name("order") == "column"; }
bool UnfoldOrder(const Instance& in) { return in.params.Name("order") == "unfold"; }
bool RowTransposedOrder(const Instance& in) { return in.params.Name("order") == "row_transposed"; }

std::expected<SpatialShape, std::string> MergeShape(const Instance& in, SpatialShape shape,
                                                    std::optional<SpatialShape> auxiliary) {
  const auto k = static_cast<std::uint64_t>(in.params.Int("kernel"));
  if (auxiliary || !SpatialElements(shape) || shape.images != 1 ||
      (!UnfoldOrder(in) && (shape.width % k != 0 || shape.height % k != 0)) ||
      shape.channels > (std::uint64_t{1} << 20U))
    return std::unexpected("a spatial merge's kernel does not tile its value");
  const std::uint64_t wk = (shape.width + k - 1) / k;
  const std::uint64_t hk = (shape.height + k - 1) / k;
  shape.width = RowTransposedOrder(in) ? hk : wk;
  shape.height = RowTransposedOrder(in) ? wk : hk;
  shape.channels *= k * k;
  return shape;
}
std::expected<SpatialValue, std::string> MergeEmit(SpatialFragment& f) {
  auto out = MergeShape(f.instance, f.shape, std::nullopt);
  if (!out || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("a spatial merge's operands differ");
  auto& b = f.builder;
  const auto k = static_cast<std::uint64_t>(f.instance.params.Int("kernel"));
  if (UnfoldOrder(f.instance)) {
    const std::uint64_t wk = out->width;
    const std::uint64_t hk = out->height;
    const std::uint64_t w = wk * k;
    const std::uint64_t h = hk * k;
    const std::uint64_t c = f.shape.channels;
    auto x = b.Cont(f.input);
    if (w != f.shape.width || h != f.shape.height) {
      ir::PadParams pad{};
      pad.hi = {static_cast<std::uint32_t>(w - f.shape.width),
                static_cast<std::uint32_t>(h - f.shape.height), 0, 0};
      x = b.Pad(x, pad);
    }
    ir::TensorId merged{};
    for (std::uint64_t dy = 0; dy < k; ++dy) {
      const auto rows = b.Cont(
          b.View(x, ir::ShapeOf({w, hk, c}), {4, w * k * 4, w * h * 4, w * h * c * 4}, dy * w * 4));
      // [k(dx), wk, hk, c] -> [wk, hk, k(dx), c], concatenated along dim 2
      // over dy gives [wk, hk, k*k, c] where channel = (ch*k + dy)*k + dx.
      const auto split = b.Permute(b.Reshape(rows, ir::ShapeOf({k, wk, hk, c})), {2, 0, 1, 3});
      const auto part = b.Cont(split);
      merged = dy == 0 ? part : b.Concat(merged, part, 2);
    }
    return SpatialValue{b.Reshape(merged, ir::ShapeOf({out->width, out->height, c * k * k, 1})),
                        *out};
  }
  const bool column = ColumnOrder(f.instance);
  // Column order: the row-order merge of the transposed planes, transposed
  // back (the block's column then indexes the outer patch).
  const std::uint64_t w = column ? f.shape.height : f.shape.width;
  const std::uint64_t h = column ? f.shape.width : f.shape.height;
  const std::uint64_t c = f.shape.channels;
  const std::uint64_t wk = w / k;
  const std::uint64_t hk = h / k;
  const auto x = column ? b.Cont(b.Permute(f.input, {1, 0, 2, 3})) : b.Cont(f.input);
  ir::TensorId merged{};
  for (std::uint64_t dy = 0; dy < k; ++dy) {
    // The blocks' row dy: every k-th row from it, [w, h / k, c]; its
    // columns split as [k, w / k] and the block's column dx moved past the
    // channels, so channel dx c + ch (a view steps by whole units, so the
    // columns are not strided).
    const auto rows = b.Cont(
        b.View(x, ir::ShapeOf({w, hk, c}), {4, w * k * 4, w * h * 4, w * h * c * 4}, dy * w * 4));
    const auto split = b.Permute(b.Reshape(rows, ir::ShapeOf({k, wk, hk, c})), {3, 0, 1, 2});
    const auto part = b.Reshape(b.Cont(split), ir::ShapeOf({wk, hk, c * k}));
    merged = dy == 0 ? part : b.Concat(merged, part, 2);
  }
  if (column || RowTransposedOrder(f.instance)) merged = b.Cont(b.Permute(merged, {1, 0, 2, 3}));
  return SpatialValue{b.Reshape(merged, ir::ShapeOf({out->width, out->height, c * k * k, 1})),
                      *out};
}
std::expected<void, std::string> MergeReference(SpatialRefIO& io) {
  auto out = MergeShape(io.instance, io.shape, io.auxiliary_shape);
  const auto in_elems = SpatialElements(io.shape);
  const auto out_elems = out ? SpatialElements(*out) : std::nullopt;
  if (!out || !in_elems || !out_elems || io.input.size() != *in_elems || !io.kernel.empty() ||
      !io.bias.empty() || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("a spatial merge reference's operands differ");
  const auto k = static_cast<std::uint64_t>(io.instance.params.Int("kernel"));
  const std::uint64_t w = io.shape.width;
  const std::uint64_t h = io.shape.height;
  const std::uint64_t c = io.shape.channels;
  const bool unfold = UnfoldOrder(io.instance);
  const bool column = ColumnOrder(io.instance);
  const bool row_transposed = RowTransposedOrder(io.instance);
  const std::uint64_t wk = (w + k - 1) / k;
  const std::uint64_t hk = (h + k - 1) / k;
  io.output.assign(static_cast<std::size_t>(*out_elems), 0.0);
  for (std::uint64_t y = 0; y < hk; ++y)
    for (std::uint64_t x = 0; x < wk; ++x)
      for (std::uint64_t dy = 0; dy < k; ++dy)
        for (std::uint64_t dx = 0; dx < k; ++dx)
          for (std::uint64_t ch = 0; ch < c; ++ch) {
            if ((x * k) + dx >= w || (y * k) + dy >= h) continue;
            const std::uint64_t channel =
                unfold ? (ch * k * k) + (dy * k) + dx
                       : (((column ? (dx * k) + dy : (dy * k) + dx) * c) + ch);
            const std::uint64_t ox = row_transposed ? y : x;
            const std::uint64_t oy = row_transposed ? x : y;
            io.output[ox + (out->width * (oy + (out->height * channel)))] =
                io.input[((x * k) + dx) + (w * (((y * k) + dy) + (h * ch)))];
          }
  return {};
}
// Its input's cont (and permute), each row's view, cont, reshape, permute,
// cont, reshape and concat (7 a row, k <= 4), the column order's permute and
// cont, and the reshape: 33.
const SpatialOps kMerge{MergeShape, MergeEmit, MergeReference, 33};

// --------------------------------------------------------------- rope.spatial

// `layout`: halves (Gemma 4's: each head's first half NEOX by its patch's
// column, its second by its row) or vision (Qwen-VL's, GGML's VISION
// rotation: pairs (i, i + d / 2), the first d / 4 by the patch's row, the
// next d / 4 by its column, each section's frequencies from its own
// start), or sequence (slice P6a-1: a sequence [T, 1, C]'s heads rotated
// whole, NEOX pairs (i, i + d / 2), by the frame's index: HF's rotate_half
// RoPE over positions 0, 1, ...), or axes_normal / axes_normal_yx (normal
// adjacent pairs (2i, 2i + 1), llama.cpp clip_graph::build_rope_2d: first
// half by column/row, second half by row/column; with interleave_freq, the
// second half uses odd frequencies via scale = base^(-2/d), as Pixtral does;
// with cls_grid > 0, 1-indexed grid positions for patches and 0 for the
// trailing CLS token, as Llama 4 does). `qkv`: the value is a fused Q, K, V
// projection's channels (each heads x d), of which Q's and K's rotate and
// V's pass.
constexpr std::array<std::string_view, 6> kRopeLayouts{
    "halves", "vision", "sequence", "axes_normal", "axes_normal_yx", "axes_neox"};
constexpr std::array kRopeParams{
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "base", .type = ParamType::kReal, .least = 1.0e-3, .most = 1.0e9},
    ParamSpec{
        .name = "layout", .type = ParamType::kName, .required = false, .choices = kRopeLayouts},
    ParamSpec{.name = "qkv", .type = ParamType::kBool, .required = false, .fallback = 0},
    // The sequence layout over `blocks` blocks of F rows (mask.causal's
    // blocks: row f + F j of [1, F · blocks, C] or [F · blocks, 1, C] the
    // j-th step of sequence f): each row rotated by its step j.
    ParamSpec{.name = "blocks",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    // Frequency scale (1.0 / factor for linear or Llama-3 RoPE scaling).
    ParamSpec{.name = "scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 1.0e-6,
              .most = 1.0e6,
              .fallback = 1.0},
    ParamSpec{.name = "llama3", .type = ParamType::kBool, .required = false, .fallback = 0},
    ParamSpec{.name = "original_context",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 24,
              .fallback = 0},
    ParamSpec{.name = "low_freq_factor",
              .type = ParamType::kReal,
              .required = false,
              .least = 1.0e-6,
              .most = 1.0e6,
              .fallback = 1.0},
    ParamSpec{.name = "high_freq_factor",
              .type = ParamType::kReal,
              .required = false,
              .least = 1.0e-6,
              .most = 1.0e6,
              .fallback = 4.0},
    // axes_normal / axes_normal_yx: second half uses odd frequencies
    // (freq_scale = base^(-2/d), llama.cpp build_rope_2d interleave_freq=true).
    ParamSpec{
        .name = "interleave_freq", .type = ParamType::kBool, .required = false, .fallback = 0},
    // axes_normal / axes_normal_yx: square grid side g with a trailing CLS
    // token (n = g*g + 1); patches use 1-based (x+1, y+1) and CLS uses (0, 0).
    ParamSpec{.name = "cls_grid",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 4096,
              .fallback = 0},
    // axes_normal / axes_normal_yx: `prefix_tokens` leading non-patch tokens
    // at (0, 0) followed by a dynamic rectangular patch grid whose (w, h) is
    // taken from the `auxiliary` shape-template operand (1-based (x+1, y+1)).
    ParamSpec{.name = "prefix_tokens",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1024,
              .fallback = 0},
    // axes_normal / axes_normal_yx: emit 1-based (x+1, y+1) coordinates even
    // when prefix_tokens == 0 and cls_grid == 0 (e.g. Muse Glimmer 1.5 ViT-G/14).
    ParamSpec{.name = "one_indexed", .type = ParamType::kBool, .required = false, .fallback = 0},
};
bool VisionLayout(const Instance& in) { return in.params.Name("layout") == "vision"; }
bool SequenceLayout(const Instance& in) { return in.params.Name("layout") == "sequence"; }
bool AxesNormalLayout(const Instance& in) {
  const auto l = in.params.Name("layout");
  return l == "axes_normal" || l == "axes_normal_yx";
}
bool AxesNeoxLayout(const Instance& in) { return in.params.Name("layout") == "axes_neox"; }
bool AxesNormalYx(const Instance& in) { return in.params.Name("layout") == "axes_normal_yx"; }
// The rotated heads' channels (Q's, or Q's and K's of a fused product).
std::uint64_t RotatedChannels(const Instance& in, std::uint64_t channels) {
  return in.params.Flag("qkv") ? channels / 3 * 2 : channels;
}

std::expected<SpatialShape, std::string> RopeShape(const Instance& in, SpatialShape shape,
                                                   std::optional<SpatialShape> auxiliary) {
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  const std::uint64_t parts = in.params.Flag("qkv") ? 3 : 1;
  const auto cls_grid = static_cast<std::uint64_t>(in.params.Int("cls_grid"));
  const auto prefix_tokens = static_cast<std::uint64_t>(in.params.Int("prefix_tokens"));
  const bool axes_normal = AxesNormalLayout(in);
  const bool axes_neox = AxesNeoxLayout(in);
  const bool aux_ok =
      prefix_tokens == 0
          ? !auxiliary.has_value()
          : (axes_normal && cls_grid == 0 && auxiliary.has_value() && SpatialElements(*auxiliary) &&
             auxiliary->images == 1 && auxiliary->width <= 65536 && auxiliary->height <= 65536 &&
             (shape.width == 1 || shape.height == 1) &&
             shape.width * shape.height == prefix_tokens + (auxiliary->width * auxiliary->height));
  // Each head's halves rotate in pairs: a head of a multiple of 4.
  if (!aux_ok || !SpatialElements(shape) || shape.images != 1 ||
      shape.channels % (heads * parts) != 0 || (shape.channels / heads / parts) % 4 != 0 ||
      shape.width > 65536 || shape.height > 65536 ||
      shape.width * shape.height > std::uint64_t{INT32_MAX} ||
      (in.params.Flag("interleave_freq") && !axes_normal) ||
      (in.params.Flag("one_indexed") && !axes_normal && !axes_neox) ||
      (cls_grid != 0 && (!axes_normal || (shape.width != 1 && shape.height != 1) ||
                         shape.width * shape.height != (cls_grid * cls_grid) + 1)) ||
      (SequenceLayout(in) && in.params.Int("blocks") == 0 && shape.height != 1) ||
      (in.params.Int("blocks") != 0 &&
       (!SequenceLayout(in) || (shape.width != 1 && shape.height != 1) ||
        shape.width * shape.height % static_cast<std::uint64_t>(in.params.Int("blocks")) != 0)) ||
      (!SequenceLayout(in) && in.params.Real("scale") != 1.0) ||
      (in.params.Flag("llama3") &&
       (!SequenceLayout(in) || in.params.Int("original_context") <= 0 ||
        in.params.Real("low_freq_factor") <= 0.0 ||
        in.params.Real("high_freq_factor") < in.params.Real("low_freq_factor"))))
    return std::unexpected("an axial rotation's heads or grid do not fit its value");
  return shape;
}

// 0, 1, ..., n - 1 in F32 (exact below 2^24): doubled by concatenating
// itself shifted, then the first n (no iota in a stateless graph).
ir::TensorId IotaF32(ir::Builder& b, std::uint64_t n) {
  auto t = b.Fill(ir::ShapeOf({1}), 0.0F);
  std::uint64_t length = 1;
  while (length < n) {
    t = b.Concat(t, b.Scale(t, 1.0F, static_cast<float>(length)), 0);
    length *= 2;
  }
  return t;
}
// The grid's positions along one axis, F32 [w · h] in raster order (x
// fastest): `x` the column's, else the row's.
ir::TensorId GridPositionsF32(ir::Builder& b, ir::TensorId iota, std::uint64_t w, std::uint64_t h,
                              bool x) {
  const std::uint64_t n = x ? w : h;
  const auto first = b.Cont(b.View(iota, ir::ShapeOf({n}), {4, n * 4, n * 4, n * 4}, 0));
  const auto line = b.Reshape(first, x ? ir::ShapeOf({w, 1}) : ir::ShapeOf({1, h}));
  const auto grid = b.Repeat(line, ir::ShapeOf({w, h}));
  return b.Reshape(grid, ir::ShapeOf({w * h}));
}
// The grid's positions along one axis, I32 [w · h] in raster order (x
// fastest): `x` the column's, else the row's.
ir::TensorId GridPositions(ir::Builder& b, ir::TensorId iota, std::uint64_t w, std::uint64_t h,
                           bool x) {
  return b.Convert(GridPositionsF32(b, iota, w, h, x), format::Encoding::kI32);
}

// The value's planes [w, h, heads · d] as [d, heads, w · h] (kRope's
// layout), each head's first d / 2 rotated by its patch's first axis and
// its last d / 2 by its second, then its planes again.
std::expected<SpatialValue, std::string> RopeEmit(SpatialFragment& f) {
  auto shape = RopeShape(f.instance, f.shape,
                         f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!shape || !f.weights.empty() || f.carry)
    return std::unexpected("an axial rotation's operands differ");
  auto& b = f.builder;
  const std::uint64_t w = shape->width;
  const std::uint64_t h = shape->height;
  const std::uint64_t n = w * h;
  const auto heads = static_cast<std::uint64_t>(f.instance.params.Int("heads"));
  const std::uint64_t rotated = RotatedChannels(f.instance, shape->channels);
  const std::uint64_t d = rotated / heads / (f.instance.params.Flag("qkv") ? 2 : 1);
  const std::uint64_t all_heads = rotated / d;
  const auto cls_grid = static_cast<std::uint64_t>(f.instance.params.Int("cls_grid"));
  const auto prefix_tokens = static_cast<std::uint64_t>(f.instance.params.Int("prefix_tokens"));
  std::uint64_t iota_len = std::max(w, h);
  if (prefix_tokens != 0) {
    if (!f.auxiliary) {
      return std::unexpected("an axial rotation's operands differ");
    }
    iota_len = std::max(f.auxiliary->shape.width, f.auxiliary->shape.height);
  } else if (cls_grid != 0) {
    iota_len = cls_grid;
  }
  const auto iota = IotaF32(b, iota_len);
  const bool seq_layout = SequenceLayout(f.instance);
  ir::TensorId px{};
  ir::TensorId py{};
  if (seq_layout) {
    if (f.instance.params.Int("blocks") == 0) px = GridPositions(b, iota, w, h, true);
  } else if (prefix_tokens != 0) {
    if (!f.auxiliary) {
      return std::unexpected("an axial rotation's operands differ");
    }
    const std::uint64_t gw = f.auxiliary->shape.width;
    const std::uint64_t gh = f.auxiliary->shape.height;
    const auto zeros = b.Fill(ir::ShapeOf({prefix_tokens}), 0.0F);
    const auto px_f =
        b.Concat(zeros, b.Scale(GridPositionsF32(b, iota, gw, gh, true), 1.0F, 1.0F), 0);
    const auto py_f =
        b.Concat(zeros, b.Scale(GridPositionsF32(b, iota, gw, gh, false), 1.0F, 1.0F), 0);
    px = b.Convert(px_f, format::Encoding::kI32);
    py = b.Convert(py_f, format::Encoding::kI32);
  } else if (cls_grid != 0) {
    const auto zero = b.Fill(ir::ShapeOf({1}), 0.0F);
    const auto px_f =
        b.Concat(b.Scale(GridPositionsF32(b, iota, cls_grid, cls_grid, true), 1.0F, 1.0F), zero, 0);
    const auto py_f = b.Concat(
        b.Scale(GridPositionsF32(b, iota, cls_grid, cls_grid, false), 1.0F, 1.0F), zero, 0);
    px = b.Convert(px_f, format::Encoding::kI32);
    py = b.Convert(py_f, format::Encoding::kI32);
  } else {
    if (f.instance.params.Flag("one_indexed")) {
      px = b.Convert(b.Scale(GridPositionsF32(b, iota, w, h, true), 1.0F, 1.0F),
                     format::Encoding::kI32);
      py = b.Convert(b.Scale(GridPositionsF32(b, iota, w, h, false), 1.0F, 1.0F),
                     format::Encoding::kI32);
    } else {
      px = GridPositions(b, iota, w, h, true);
      py = GridPositions(b, iota, w, h, false);
    }
  }
  const auto input = ir::IsContiguous(b.tensor(f.input)) ? f.input : b.Cont(f.input);
  const auto base = static_cast<float>(f.instance.params.Real("base"));
  const bool qkv = f.instance.params.Flag("qkv");
  ir::TensorId seq_steps{};
  ir::TensorId vis_positions{};
  if (SequenceLayout(f.instance)) {
    const auto blocks = static_cast<std::uint64_t>(f.instance.params.Int("blocks"));
    seq_steps = blocks == 0 ? px : GridPositions(b, iota, n / blocks, blocks, false);
  } else if (VisionLayout(f.instance)) {
    // GGML's VISION over d / 2 pairs: positions (row, column, row, column).
    vis_positions = b.Concat(b.Concat(py, px, 0), b.Concat(py, px, 0), 0);
  } else if (AxesNeoxLayout(f.instance)) {
    // Width-first rotate-half 2D axial RoPE (Muse Glimmer 1.5): GGML's VISION
    // pairs (i, i + d/2), rotating [0..d/4) & [d/2..3d/4) by px and
    // [d/4..d/2) & [3d/4..d) by py — one fused kernel matching
    // recomposition_frequencies(cat([freq_w, freq_h])).
    vis_positions = b.Concat(b.Concat(px, py, 0), b.Concat(px, py, 0), 0);
  }
  const auto apply_rope = [&](std::uint64_t ch_offset, std::uint64_t slice_heads) -> ir::TensorId {
    const std::uint64_t slice_ch = slice_heads * d;
    // The rotated channels' planes [n, slice_ch] as [d, slice_heads, n] in one copy.
    const auto head_view = b.View(input, ir::ShapeOf({n, d, slice_heads}),
                                  {4, n * 4, n * d * 4, n * slice_ch * 4}, n * ch_offset * 4);
    auto x = b.Cont(b.Permute(head_view, {2, 0, 1, 3}));
    if (SequenceLayout(f.instance)) {
      x = b.Rope(x, seq_steps, {},
                 {.mode = ir::RopeMode::kNeox,
                  .llama3 = f.instance.params.Flag("llama3"),
                  .dims = static_cast<std::uint32_t>(d),
                  .offset = 0,
                  .original_context =
                      static_cast<std::uint32_t>(f.instance.params.Int("original_context")),
                  .base = base,
                  .scale = static_cast<float>(f.instance.params.Real("scale")),
                  .beta_fast = static_cast<float>(f.instance.params.Real("high_freq_factor")),
                  .beta_slow = static_cast<float>(f.instance.params.Real("low_freq_factor"))});
    } else if (VisionLayout(f.instance)) {
      const auto quarter = static_cast<std::uint32_t>(d / 4);
      x = b.Rope(x, vis_positions, {},
                 {.mode = ir::RopeMode::kVision,
                  .dims = static_cast<std::uint32_t>(d / 2),
                  .base = base,
                  .sections = {quarter, quarter, quarter, quarter}});
    } else if (AxesNormalLayout(f.instance)) {
      const auto half = static_cast<std::uint32_t>(d / 2);
      const auto pos_a = AxesNormalYx(f.instance) ? py : px;
      const auto pos_b = AxesNormalYx(f.instance) ? px : py;
      const float scale_b = f.instance.params.Flag("interleave_freq")
                                ? std::pow(base, -2.0F / static_cast<float>(d))
                                : 1.0F;
      x = b.Rope(
          x, pos_a, {},
          {.mode = ir::RopeMode::kNormal, .dims = half, .offset = 0, .base = base, .scale = 1.0F});
      x = b.Rope(x, pos_b, {},
                 {.mode = ir::RopeMode::kNormal,
                  .dims = half,
                  .offset = half,
                  .base = base,
                  .scale = scale_b});
    } else if (AxesNeoxLayout(f.instance)) {
      const auto quarter = static_cast<std::uint32_t>(d / 4);
      x = b.Rope(x, vis_positions, {},
                 {.mode = ir::RopeMode::kVision,
                  .dims = static_cast<std::uint32_t>(d / 2),
                  .base = base,
                  .sections = {quarter, quarter, quarter, quarter}});
    } else {
      const auto half = static_cast<std::uint32_t>(d / 2);
      x = b.Rope(x, px, {}, {.mode = ir::RopeMode::kNeox, .dims = half, .offset = 0, .base = base});
      x = b.Rope(x, py, {},
                 {.mode = ir::RopeMode::kNeox, .dims = half, .offset = half, .base = base});
    }
    return b.Reshape(b.Cont(b.Permute(x, {1, 2, 0, 3})), ir::ShapeOf({n, slice_ch}));
  };
  // When qkv=true, rotate Q and K as separate slices so SinkLayouts can resolve
  // each slice directly against separate Q/K/V projections (cancelling QKV
  // concats) and lower each half's RopeNd with fused output permute.
  ir::TensorId planes = qkv ? b.Concat(apply_rope(0, heads), apply_rope(heads * d, heads), 1)
                            : apply_rope(0, all_heads);
  if (rotated != shape->channels) {
    // V's channels pass, after Q's and K's.
    const std::uint64_t rest = shape->channels - rotated;
    const auto v = b.Cont(b.View(input, ir::ShapeOf({n, rest}),
                                 {4, n * 4, n * rest * 4, n * rest * 4}, n * rotated * 4));
    planes = b.Concat(planes, v, 1);
  }
  return SpatialValue{b.Reshape(planes, ir::ShapeOf({w, h, shape->channels, 1})), *shape};
}
// GGML's angle (op.h kRope: each step rounded to F32), the rotation in
// double.
std::expected<void, std::string> RopeReference(SpatialRefIO& io) {
  auto shape = RopeShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = SpatialElements(io.shape);
  const auto aux_elems =
      io.auxiliary_shape ? SpatialElements(*io.auxiliary_shape) : std::optional<std::uint64_t>{0};
  if (!shape || !elems || !aux_elems || io.input.size() != *elems || !io.kernel.empty() ||
      !io.bias.empty() || io.auxiliary.size() != *aux_elems || !io.carry.empty())
    return std::unexpected("an axial rotation reference's operands differ");
  const std::uint64_t w = shape->width;
  const std::uint64_t n = w * shape->height;
  const auto rotated = RotatedChannels(io.instance, shape->channels);
  const auto heads = static_cast<std::uint64_t>(io.instance.params.Int("heads")) *
                     (io.instance.params.Flag("qkv") ? 2 : 1);
  const std::uint64_t d = rotated / heads;
  const std::uint64_t dims = d / 2;
  const std::uint64_t pairs = dims / 2;
  const auto base = static_cast<float>(io.instance.params.Real("base"));
  io.output.assign(io.input.begin(), io.input.end());
  if (SequenceLayout(io.instance)) {
    // Pairs (i, i + d / 2) of the whole head at the frame's index.
    const auto blocks = static_cast<std::uint64_t>(io.instance.params.Int("blocks"));
    const ir::RopeParams rp{
        .mode = ir::RopeMode::kNeox,
        .llama3 = io.instance.params.Flag("llama3"),
        .dims = static_cast<std::uint32_t>(d),
        .offset = 0,
        .original_context = static_cast<std::uint32_t>(io.instance.params.Int("original_context")),
        .base = base,
        .scale = static_cast<float>(io.instance.params.Real("scale")),
        .beta_fast = static_cast<float>(io.instance.params.Real("high_freq_factor")),
        .beta_slow = static_cast<float>(io.instance.params.Real("low_freq_factor"))};
    std::vector<double> row(static_cast<std::size_t>(heads * d));
    for (std::uint64_t t = 0; t < n; ++t) {
      for (std::uint64_t h = 0; h < heads; ++h)
        for (std::uint64_t c = 0; c < d; ++c) row[(h * d) + c] = io.input[t + (n * ((h * d) + c))];
      const auto pos = static_cast<std::int64_t>(blocks == 0 ? t : t / (n / blocks));
      RotateHeads(row, heads, d, rp, pos);
      for (std::uint64_t h = 0; h < heads; ++h)
        for (std::uint64_t c = 0; c < d; ++c) io.output[t + (n * ((h * d) + c))] = row[(h * d) + c];
    }
    return {};
  }
  if (VisionLayout(io.instance)) {
    // Pairs (i, i + d / 2): the first d / 4 at the patch's row, the next
    // at its column, each section's angle from step^0 (GGML's VISION).
    const float step = std::pow(base, -2.0F / static_cast<float>(dims));
    for (std::uint64_t t = 0; t < n; ++t)
      for (std::uint64_t head = 0; head < heads; ++head)
        for (std::uint64_t axis = 0; axis < 2; ++axis) {
          auto theta = static_cast<float>(axis == 0 ? t / w : t % w);
          for (std::uint64_t i = 0; i < pairs; ++i, theta *= step) {
            const double c = std::cos(static_cast<double>(theta));
            const double s = std::sin(static_cast<double>(theta));
            const auto a = t + (n * ((head * d) + (axis * pairs) + i));
            const auto bb = t + (n * ((head * d) + (axis * pairs) + i + dims));
            const double x0 = io.input[a];
            const double x1 = io.input[bb];
            io.output[a] = (x0 * c) - (x1 * s);
            io.output[bb] = (x0 * s) + (x1 * c);
          }
        }
    return {};
  }
  if (AxesNormalLayout(io.instance)) {
    const float step = std::pow(base, -2.0F / static_cast<float>(dims));
    const float scale_b = io.instance.params.Flag("interleave_freq")
                              ? std::pow(base, -2.0F / static_cast<float>(d))
                              : 1.0F;
    const bool yx = AxesNormalYx(io.instance);
    const auto cls_grid = static_cast<std::uint64_t>(io.instance.params.Int("cls_grid"));
    const auto prefix_tokens = static_cast<std::uint64_t>(io.instance.params.Int("prefix_tokens"));
    for (std::uint64_t t = 0; t < n; ++t) {
      float px_t = 0.0F;
      float py_t = 0.0F;
      if (prefix_tokens != 0) {
        if (t >= prefix_tokens) {
          if (!io.auxiliary_shape) {
            return std::unexpected("an axial rotation's operands differ");
          }
          const std::uint64_t idx = t - prefix_tokens;
          const std::uint64_t gw = io.auxiliary_shape->width;
          px_t = static_cast<float>((idx % gw) + 1);
          const std::uint64_t py_u = (idx / gw) + 1;
          py_t = static_cast<float>(py_u);
        }
      } else if (cls_grid != 0) {
        if (t < cls_grid * cls_grid) {
          px_t = static_cast<float>((t % cls_grid) + 1);
          const std::uint64_t py_u = (t / cls_grid) + 1;
          py_t = static_cast<float>(py_u);
        }
      } else {
        const std::uint64_t bias = io.instance.params.Flag("one_indexed") ? 1ULL : 0ULL;
        px_t = static_cast<float>((t % w) + bias);
        const std::uint64_t py_u = (t / w) + bias;
        py_t = static_cast<float>(py_u);
      }
      for (std::uint64_t head = 0; head < heads; ++head)
        for (std::uint64_t axis = 0; axis < 2; ++axis) {
          const float first = yx ? py_t : px_t;
          const float second = yx ? px_t : py_t;
          const float p = (axis == 0) ? first : second;
          const float sc = (axis == 0) ? 1.0F : scale_b;
          float freq = 1.0F;
          for (std::uint64_t i = 0; i < pairs; ++i, freq *= step) {
            const float theta = (p * freq) * sc;
            const double c = std::cos(static_cast<double>(theta));
            const double s = std::sin(static_cast<double>(theta));
            const auto a = t + (n * ((head * d) + (axis * dims) + (2 * i)));
            const auto bb = t + (n * ((head * d) + (axis * dims) + (2 * i) + 1));
            const double x0 = io.input[a];
            const double x1 = io.input[bb];
            io.output[a] = (x0 * c) - (x1 * s);
            io.output[bb] = (x0 * s) + (x1 * c);
          }
        }
    }
    return {};
  }
  if (AxesNeoxLayout(io.instance)) {
    const float step = std::pow(base, -2.0F / static_cast<float>(dims));
    const std::uint64_t bias = io.instance.params.Flag("one_indexed") ? 1ULL : 0ULL;
    for (std::uint64_t t = 0; t < n; ++t) {
      const auto px_t = static_cast<float>((t % w) + bias);
      const std::uint64_t py_u = (t / w) + bias;
      const auto py_t = static_cast<float>(py_u);
      for (std::uint64_t head = 0; head < heads; ++head)
        for (std::uint64_t axis = 0; axis < 2; ++axis) {
          const float p = (axis == 0) ? px_t : py_t;
          float freq = 1.0F;
          for (std::uint64_t i = 0; i < pairs; ++i, freq *= step) {
            const float theta = p * freq;
            const double c = std::cos(static_cast<double>(theta));
            const double s = std::sin(static_cast<double>(theta));
            const auto a = t + (n * ((head * d) + (axis * pairs) + i));
            const auto bb = t + (n * ((head * d) + (axis * pairs) + i + dims));
            const double x0 = io.input[a];
            const double x1 = io.input[bb];
            io.output[a] = (x0 * c) - (x1 * s);
            io.output[bb] = (x0 * s) + (x1 * c);
          }
        }
    }
    return {};
  }
  const float step = std::pow(base, -2.0F / static_cast<float>(dims));
  for (std::uint64_t t = 0; t < n; ++t)
    for (std::uint64_t head = 0; head < heads; ++head)
      for (std::uint64_t axis = 0; axis < 2; ++axis) {
        const auto p = static_cast<float>(axis == 0 ? t % w : t / w);
        // GGML's rope multiplies theta by the step pair after pair in F32.
        float theta = p;
        for (std::uint64_t i = 0; i < pairs; ++i, theta *= step) {
          const double c = std::cos(static_cast<double>(theta));
          const double s = std::sin(static_cast<double>(theta));
          const auto a = t + (n * ((head * d) + (axis * dims) + i));
          const auto bb = t + (n * ((head * d) + (axis * dims) + i + pairs));
          const double x0 = io.input[a];
          const double x1 = io.input[bb];
          io.output[a] = (x0 * c) - (x1 * s);
          io.output[bb] = (x0 * s) + (x1 * c);
        }
      }
  return {};
}
std::uint16_t RopeMaxNodesRef(const spec::ComponentRef& ref) {
  std::uint16_t extra = 0;
  if (const spec::Param* p = ref.Find("qkv"); p != nullptr) {
    if (const auto* b = std::get_if<bool>(&p->value); b != nullptr && *b) extra = 12;
  }
  if (const spec::Param* p = ref.Find("layout"); p != nullptr) {
    if (const auto* s = std::get_if<std::string>(&p->value); s != nullptr && *s == "sequence")
      return static_cast<std::uint16_t>(52 + extra);
  }
  for (const std::string_view key : {"cls_grid", "prefix_tokens"}) {
    if (const spec::Param* p = ref.Find(key); p != nullptr) {
      if (const auto* v = std::get_if<std::int64_t>(&p->value); v != nullptr && *v > 0)
        return static_cast<std::uint16_t>(80 + extra);
    }
  }
  return static_cast<std::uint16_t>(64 + extra);
}
std::uint16_t RopeMaxNodesInstance(const Instance& in) {
  const std::uint16_t extra = in.params.Flag("qkv") ? 12 : 0;
  if (SequenceLayout(in)) return static_cast<std::uint16_t>(52 + extra);
  if (in.params.Int("cls_grid") > 0 || in.params.Int("prefix_tokens") > 0)
    return static_cast<std::uint16_t>(80 + extra);
  return static_cast<std::uint16_t>(64 + extra);
}
// Cont, view, cont, reshape, permute, cont, two rotations (or three
// concats and one rotation), permute, cont, reshape, and V's view, cont
// and concat (16); the iota (1 + 2 · 16 at most) and each axis's view,
// cont, reshape, repeat, reshape, optional scale/fill/concat and convert:
// 52 for 1D sequence layout, 64 for standard 2D, 80 with cls_grid/prefix_tokens.
const SpatialOps kRope{.infer_shape = RopeShape,
                       .emit = RopeEmit,
                       .reference = RopeReference,
                       .max_nodes = 64,
                       .max_nodes_ref = RopeMaxNodesRef,
                       .max_nodes_instance = RopeMaxNodesInstance};

// ---------------------------------------------------------------- glu.spatial

// gelu_quick: x · sigmoid(1.702 x) (GGML's GELU_QUICK, ggml_geglu_quick's
// gate; HF's quick_gelu), composed of the primitives.
constexpr std::array<std::string_view, 4> kGluActivations{"gelu_tanh", "gelu_erf", "silu",
                                                          "gelu_quick"};
constexpr float kGeluQuickCoefficient = 1.702F;
bool GeluQuick(const Instance& in) { return in.params.Name("activation") == "gelu_quick"; }
constexpr std::array kGluParams{
    ParamSpec{.name = "limit",
              .type = ParamType::kReal,
              .required = false,
              .least = 0,
              .most = 1e6,
              .fallback = 0},
    ParamSpec{.name = "activation", .type = ParamType::kName, .choices = kGluActivations}};

std::expected<SpatialShape, std::string> GluShape(const Instance& /*in*/, SpatialShape shape,
                                                  std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape) || !auxiliary || *auxiliary != shape)
    return std::unexpected("a gated activation's gate and up values differ");
  return shape;
}
ir::GluKind GluKindOf(const Instance& in) {
  const auto a = in.params.Name("activation");
  if (a == "gelu_tanh") return ir::GluKind::kGeGluTanh;
  if (a == "gelu_erf") return ir::GluKind::kGeGluErf;
  if (in.params.Real("limit") > 0) return ir::GluKind::kSwiGluClamp;
  return ir::GluKind::kSwiGlu;
}
std::expected<SpatialValue, std::string> GluEmit(SpatialFragment& f) {
  auto shape =
      GluShape(f.instance, f.shape, f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!shape || !f.auxiliary || !f.weights.empty() || f.carry)
    return std::unexpected("a gated activation's operands differ");
  auto& b = f.builder;
  const auto gate = b.Cont(f.input);
  const auto up = b.Cont(f.auxiliary->tensor);
  if (GeluQuick(f.instance)) {
    const auto sigmoid = b.Unary(b.Scale(gate, kGeluQuickCoefficient), ir::UnaryFn::kSigmoid);
    return SpatialValue{b.Mul(b.Mul(gate, sigmoid), up), *shape};
  }
  return SpatialValue{b.Glu(gate, up,
                            {.kind = GluKindOf(f.instance),
                             .limit = static_cast<float>(f.instance.params.Real("limit"))}),
                      *shape};
}
std::expected<void, std::string> GluReference(SpatialRefIO& io) {
  auto shape = GluShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = SpatialElements(io.shape);
  if (!shape || !elems || io.input.size() != *elems || io.auxiliary.size() != io.input.size() ||
      !io.kernel.empty() || !io.bias.empty() || !io.carry.empty())
    return std::unexpected("a gated activation reference's operands differ");
  const auto kind = GluKindOf(io.instance);
  io.output.resize(io.input.size());
  for (std::size_t i = 0; i < io.input.size(); ++i) {
    const double limit = io.instance.params.Real("limit");
    const bool clamp = kind == ir::GluKind::kSwiGluClamp;
    const double g = clamp ? std::min<double>(io.input[i], limit) : io.input[i];
    double a = 0;
    if (GeluQuick(io.instance))
      a = g / (1 + std::exp(-double{kGeluQuickCoefficient} * g));
    else if (kind == ir::GluKind::kGeGluTanh)
      a = 0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + (0.044715 * g * g * g))));
    else if (kind == ir::GluKind::kGeGluErf)
      a = 0.5 * g * (1 + std::erf(g / std::numbers::sqrt2));
    else
      a = g / (1 + std::exp(-g));
    io.output[i] =
        a * (clamp ? std::clamp<double>(io.auxiliary[i], -limit, limit) : io.auxiliary[i]);
  }
  return {};
}
const SpatialOps kGlu{GluShape, GluEmit, GluReference, 6};

// -------------------------------------------------------- standardize.channel

constexpr std::array kStandardizeParams{
    ParamSpec{.name = "channels", .type = ParamType::kInt, .least = 1, .most = 65536}};
constexpr std::array kStandardizeRoles{WeightRole{.name = "shift", .encodings = kNormEncodings},
                                       WeightRole{.name = "scale", .encodings = kNormEncodings}};

std::expected<std::vector<RoleShape>, std::string> StandardizeRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("a standardization requires a layer");
  const auto c = static_cast<std::uint64_t>(in.params.Int("channels"));
  return std::vector<RoleShape>{Role(0, {c}), Role(1, {c})};
}
std::expected<SpatialShape, std::string> StandardizeShape(const Instance& in, SpatialShape shape,
                                                          std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(shape) ||
      std::cmp_not_equal(shape.channels, in.params.Int("channels")))
    return std::unexpected("a standardization's channels are not the value's");
  return shape;
}
std::expected<SpatialValue, std::string> StandardizeEmit(SpatialFragment& f) {
  auto shape = StandardizeShape(f.instance, f.shape, std::nullopt);
  if (!shape || f.weights.size() != 2 || f.auxiliary || f.carry)
    return std::unexpected("a standardization's operands differ");
  auto& b = f.builder;
  const auto per_channel = ir::ShapeOf({1, 1, shape->channels, 1});
  const auto shift = b.Reshape(NormScale(b, f.weights[0]), per_channel);
  const auto scale = b.Reshape(NormScale(b, f.weights[1]), per_channel);
  return SpatialValue{b.Mul(b.Sub(b.Cont(f.input), shift), scale), *shape};
}
std::expected<void, std::string> StandardizeReference(SpatialRefIO& io) {
  auto shape = StandardizeShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = SpatialElements(io.shape);
  if (!shape || !elems || io.input.size() != *elems || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("a standardization reference's operands differ");
  // The weights by role (shift, scale): bound ones (io.weights, by their
  // bindings), or the two roles in role order as kernel and bias.
  std::vector<std::vector<float>> w;
  if (!io.weights.empty()) {
    auto bound = PrepareSpatialReference(io);
    if (!bound) return std::unexpected(bound.error());
    w = std::move(bound->weights);
  } else {
    w = {{io.kernel.begin(), io.kernel.end()}, {io.bias.begin(), io.bias.end()}};
  }
  if (w.size() != 2 || w[0].size() != shape->channels || w[1].size() != shape->channels)
    return std::unexpected("a standardization reference's weights differ");
  const std::uint64_t plane = shape->width * shape->height;
  io.output.resize(io.input.size());
  for (std::size_t i = 0; i < io.input.size(); ++i) {
    const auto c = (i / plane) % shape->channels;
    io.output[i] = (io.input[i] - w[0][c]) * w[1][c];
  }
  return {};
}
// Cont, two (convert, reshape), sub, mul.
const SpatialOps kStandardize{StandardizeShape, StandardizeEmit, StandardizeReference, 7};

// -------------------------------------------------------------- token.spatial

// Insert learned token(s) into a spatial value [w, h, c, 1]:
// - "append": appends `count` tokens after all w * h patches, outputting
//   [1, w * h + count, c, 1] (Llama 4's trailing CLS token).
// - "prepend": prepends `count` tokens before all w * h patches, outputting
//   [1, count + w * h, c, 1] (RADIO's CLS + register prefix tokens).
// - "row_break": appends 1 token after each row 0 .. h - 2 of the grid,
//   outputting [1, w * h + h - 1, c, 1] (Pixtral's [IMG_BREAK] separator).
// - "row_end": like row_break, including the last row.
constexpr std::array<std::string_view, 5> kTokenModes{"append", "prepend", "prepend_batch",
                                                      "row_break", "row_end"};
bool RowToken(const Instance& in) {
  const auto mode = in.params.Name("mode");
  return mode == "row_break" || mode == "row_end";
}
constexpr std::array kTokenParams{
    ParamSpec{.name = "channels", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "mode", .type = ParamType::kName, .choices = kTokenModes},
    ParamSpec{.name = "count",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 1024,
              .fallback = 1},
    // When true, binds an additional `position` weight of the same shape as
    // `token` and adds them (`class_embedding + cls_position_embedding`).
    ParamSpec{.name = "with_position", .type = ParamType::kBool, .required = false, .fallback = 0}};
constexpr std::array kTokenRoles{
    WeightRole{.name = "token",
               .encodings = kNormEncodings,
               .import_transform = {.squeeze_rank = 3, .squeeze_axes = 0b100}},
    WeightRole{.name = "position", .encodings = kNormEncodings}};

std::expected<std::vector<RoleShape>, std::string> TokenRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("a spatial token requires a layer");
  const auto c = static_cast<std::uint64_t>(in.params.Int("channels"));
  const auto count = static_cast<std::uint64_t>(in.params.Int("count"));
  // Learned probes stored with a leading singleton batch dimension.
  if (in.params.Name("mode") == "prepend_batch") {
    if (in.params.Flag("with_position"))
      return std::unexpected("batched probes do not bind a position");
    return std::vector<RoleShape>{Role(0, {c, count})};
  }
  if (RowToken(in) && count != 1) return std::unexpected("a row token requires count == 1");
  if (in.params.Flag("with_position")) {
    if (count > 1) return std::vector<RoleShape>{Role(0, {c, count}), Role(1, {c, count})};
    return std::vector<RoleShape>{Role(0, {c}), Role(1, {c})};
  }
  if (count > 1) return std::vector<RoleShape>{Role(0, {c, count})};
  return std::vector<RoleShape>{Role(0, {c})};
}
std::expected<SpatialShape, std::string> TokenShape(const Instance& in, SpatialShape shape,
                                                    std::optional<SpatialShape> auxiliary) {
  const auto count = static_cast<std::uint64_t>(in.params.Int("count"));
  if (auxiliary || !SpatialElements(shape) || shape.images != 1 ||
      std::cmp_not_equal(shape.channels, in.params.Int("channels")) || (RowToken(in) && count != 1))
    return std::unexpected("a spatial token's geometry differs");
  const std::uint64_t n = shape.width * shape.height;
  const std::uint64_t out_rows =
      RowToken(in) ? n + shape.height - (in.params.Name("mode") == "row_break" ? 1U : 0U)
                   : n + count;
  SpatialShape out{1, out_rows, shape.channels, 1};
  if (!SpatialElements(out)) return std::unexpected("a spatial token's output overflows");
  return out;
}
std::expected<SpatialValue, std::string> TokenEmit(SpatialFragment& f) {
  auto out = TokenShape(f.instance, f.shape, std::nullopt);
  const bool with_pos = f.instance.params.Flag("with_position");
  const bool has_pos = f.weights.size() >= 2 && f.weights[1].valid();
  if (!out || f.weights.empty() || !f.weights[0].valid() || f.weights.size() > 2 ||
      with_pos != has_pos || f.auxiliary || f.carry)
    return std::unexpected("a spatial token's operands differ");
  auto& b = f.builder;
  const std::uint64_t w = f.shape.width;
  const std::uint64_t h = f.shape.height;
  const std::uint64_t c = f.shape.channels;
  const auto count = static_cast<std::uint64_t>(f.instance.params.Int("count"));
  const auto mode = f.instance.params.Name("mode");
  auto tok = NormScale(b, f.weights[0]);  // F32 [c] or [c, count]
  if (with_pos) tok = b.Add(tok, NormScale(b, f.weights[1]));
  if (RowToken(f.instance)) {
    const auto tok_rep =
        b.Repeat(b.Reshape(tok, ir::ShapeOf({1, 1, c, 1})), ir::ShapeOf({1, h, c, 1}));
    const auto cat = b.Concat(b.Cont(f.input), tok_rep, 0);  // [w + 1, h, c, 1]
    if (mode == "row_end")
      return SpatialValue{b.Reshape(cat, ir::ShapeOf({1, out->height, c, 1})), *out};
    const std::uint64_t full = (w + 1) * h;
    const auto flat = b.Reshape(cat, ir::ShapeOf({full, c}));
    const auto sliced = b.Cont(
        b.View(flat, ir::ShapeOf({out->height, c}), {4, full * 4, full * c * 4, full * c * 4}, 0));
    return SpatialValue{b.Reshape(sliced, ir::ShapeOf({1, out->height, c, 1})), *out};
  }
  // append / prepend: [w * h, c] concat [count, c] along dim 0 -> [w * h + count, c].
  const auto flat = b.Reshape(b.Cont(f.input), ir::ShapeOf({w * h, c}));
  const auto tok_rows = count > 1 ? b.Cont(b.Transpose(tok)) : b.Reshape(tok, ir::ShapeOf({1, c}));
  const auto cat = (mode == "prepend" || mode == "prepend_batch") ? b.Concat(tok_rows, flat, 0)
                                                                  : b.Concat(flat, tok_rows, 0);
  return SpatialValue{b.Reshape(cat, ir::ShapeOf({1, out->height, c, 1})), *out};
}
std::expected<void, std::string> TokenReference(SpatialRefIO& io) {
  auto out = TokenShape(io.instance, io.shape, io.auxiliary_shape);
  const auto in_elems = SpatialElements(io.shape);
  const auto out_elems = out ? SpatialElements(*out) : std::nullopt;
  if (!out || !in_elems || !out_elems || io.input.size() != *in_elems || !io.auxiliary.empty() ||
      !io.carry.empty())
    return std::unexpected("a spatial token reference's operands differ");
  const auto count = static_cast<std::uint64_t>(io.instance.params.Int("count"));
  const auto mode = io.instance.params.Name("mode");
  const bool with_pos = io.instance.params.Flag("with_position");
  std::vector<float> combined;
  std::span<const float> tok;
  if (with_pos) {
    std::vector<std::vector<float>> w;
    if (!io.weights.empty()) {
      auto bound = PrepareSpatialReference(io);
      if (!bound) return std::unexpected(bound.error());
      w = std::move(bound->weights);
    } else {
      w = {{io.kernel.begin(), io.kernel.end()}, {io.bias.begin(), io.bias.end()}};
    }
    if (w.size() != 2 || w[0].size() != io.shape.channels * count || w[1].size() != w[0].size())
      return std::unexpected("a spatial token reference's weights differ");
    combined.resize(w[0].size());
    for (std::size_t i = 0; i < combined.size(); ++i) combined[i] = w[0][i] + w[1][i];
    tok = combined;
  } else {
    const std::span<const float> fallback =
        io.weights.size() == 1 ? io.weights[0] : std::span<const float>{};
    tok = !io.kernel.empty() ? io.kernel : fallback;
    if (tok.size() != io.shape.channels * count)
      return std::unexpected("a spatial token reference's weight differs");
  }
  const std::uint64_t w = io.shape.width;
  const std::uint64_t h = io.shape.height;
  const std::uint64_t c = io.shape.channels;
  const std::uint64_t out_rows = out->height;
  io.output.assign(static_cast<std::size_t>(*out_elems), 0.0);
  if (RowToken(io.instance)) {
    for (std::uint64_t ch = 0; ch < c; ++ch) {
      std::uint64_t dst = 0;
      for (std::uint64_t y = 0; y < h; ++y) {
        for (std::uint64_t x = 0; x < w; ++x)
          io.output[dst++ + (out_rows * ch)] = io.input[x + (w * (y + (h * ch)))];
        if (mode == "row_end" || y + 1 < h) io.output[dst++ + (out_rows * ch)] = tok[ch];
      }
    }
    return {};
  }
  const std::uint64_t n = w * h;
  if (mode == "prepend" || mode == "prepend_batch") {
    for (std::uint64_t ch = 0; ch < c; ++ch) {
      for (std::uint64_t k = 0; k < count; ++k) io.output[k + (out_rows * ch)] = tok[ch + (c * k)];
      for (std::uint64_t i = 0; i < n; ++i)
        io.output[(count + i) + (out_rows * ch)] = io.input[i + (n * ch)];
    }
    return {};
  }
  for (std::uint64_t ch = 0; ch < c; ++ch) {
    for (std::uint64_t i = 0; i < n; ++i) io.output[i + (out_rows * ch)] = io.input[i + (n * ch)];
    for (std::uint64_t k = 0; k < count; ++k)
      io.output[(n + k) + (out_rows * ch)] = tok[ch + (c * k)];
  }
  return {};
}
// Convert, optional position convert+add, reshape, repeat, cont, concat, reshape, view, cont,
// reshape: 12 (14 with_position).
const SpatialOps kToken{TokenShape, TokenEmit, TokenReference, 15};

// ------------------------------------------------------------- window.spatial
// Non-overlapping 2-D windowed bidirectional self-attention over fused QKV
// planes [W, H, 3 * C, 1] -> [W, H, C, 1]. Partitions into up to 4 exact
// boundary quadrants (interior full windows, right edge, bottom edge, corner)
// so zero padding FLOPs and zero attention masks are allocated at any
// resolution (e.g. 128x128 = 16 windows of 32x32 in a single batched FA2 call).
constexpr std::array kWindowParams{
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "window", .type = ParamType::kInt, .least = 1, .most = 4096},
    ParamSpec{.name = "scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0e6,
              .fallback = 0.0},
};
double WindowScale(const Instance& in, std::uint64_t dim) {
  const double s = in.params.Real("scale");
  return s > 0.0 ? s : (1.0 / std::sqrt(static_cast<double>(dim)));
}
std::expected<SpatialShape, std::string> WindowShape(const Instance& in, SpatialShape shape,
                                                     std::optional<SpatialShape> auxiliary) {
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  const auto win = static_cast<std::uint64_t>(in.params.Int("window"));
  if (auxiliary || !SpatialElements(shape) || shape.images != 1 || win == 0 || shape.width == 0 ||
      shape.height == 0 || shape.channels == 0 || shape.channels % (3 * heads) != 0)
    return std::unexpected("window.spatial expects [W, H, 3 * heads * D, 1] without auxiliary");
  shape.channels /= 3;
  return shape;
}
std::expected<SpatialValue, std::string> WindowEmit(SpatialFragment& f) {
  auto out = WindowShape(f.instance, f.shape,
                         f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || f.carry)
    return std::unexpected("window.spatial operands differ");
  auto& b = f.builder;
  const std::uint64_t w = f.shape.width;
  const std::uint64_t h = f.shape.height;
  const std::uint64_t ch = out->channels;
  const auto heads = static_cast<std::uint64_t>(f.instance.params.Int("heads"));
  const std::uint64_t dim = ch / heads;
  const auto win = static_cast<std::uint64_t>(f.instance.params.Int("window"));
  const std::uint64_t nw_full = w / win;
  const std::uint64_t nh_full = h / win;
  const std::uint64_t rem_w = w % win;
  const std::uint64_t rem_h = h % win;
  const ir::TensorId input = ir::IsContiguous(b.tensor(f.input)) ? f.input : b.Cont(f.input);
  const ir::AttnParams attn_params{.scale = static_cast<float>(WindowScale(f.instance, dim))};

  const auto run_quadrant = [&](std::uint64_t x0, std::uint64_t y0, std::uint64_t tw,
                                std::uint64_t th, std::uint64_t nx,
                                std::uint64_t ny) -> ir::TensorId {
    const std::uint64_t qw = nx * tw;
    const std::uint64_t qh = ny * th;
    const std::uint64_t area = tw * th;
    const std::uint64_t nwin = nx * ny;
    auto extract_part = [&](std::uint64_t part) -> ir::TensorId {
      const std::uint64_t off = (x0 + (y0 * w) + (part * ch * w * h)) * 4ULL;
      const auto view =
          b.View(input, ir::ShapeOf({qw, qh, ch}), {4, w * 4, w * h * 4, w * h * ch * 4}, off);
      const auto flat = b.Cont(view);
      if (nx == 1 && ny == 1) return b.Reshape(flat, ir::ShapeOf({area, ch, 1, 1}));
      if (ny == 1) {
        const auto p1 = b.Cont(b.Permute(b.Reshape(flat, ir::ShapeOf({tw, nx, th, ch})),
                                         {0, 3, 1, 2}));  // [tw, th, ch, nx]
        return b.Reshape(p1, ir::ShapeOf({area, ch, nx, 1}));
      }
      if (nx == 1) {
        const auto p2 = b.Cont(b.Permute(b.Reshape(flat, ir::ShapeOf({tw, th, ny, ch})),
                                         {0, 1, 3, 2}));  // [tw, th, ch, ny]
        return b.Reshape(p2, ir::ShapeOf({area, ch, ny, 1}));
      }
      const auto p1 = b.Cont(b.Permute(b.Reshape(flat, ir::ShapeOf({tw, nx, qh, ch})),
                                       {0, 3, 1, 2}));  // [tw, qh, ch, nx]
      const auto p2 = b.Cont(b.Permute(b.Reshape(p1, ir::ShapeOf({tw, th, ny, ch * nx})),
                                       {0, 1, 3, 2}));  // [tw, th, ch * nx, ny]
      return b.Reshape(p2, ir::ShapeOf({area, ch, nwin, 1}));
    };
    auto to_attn = [&](ir::TensorId t) -> ir::TensorId {
      // [area, ch, nwin, 1] -> [dim, area, heads, nwin]
      const auto r = b.Reshape(t, ir::ShapeOf({area, dim, heads, nwin}));
      return b.Cont(b.Permute(r, {1, 0, 2, 3}));
    };
    const ir::TensorId q = to_attn(extract_part(0));
    const ir::TensorId k = to_attn(extract_part(1));
    const ir::TensorId v = to_attn(extract_part(2));
    const ir::TensorId att = b.Attention(q, k, v, {}, {}, attn_params);  // [dim, heads, area, nwin]
    const ir::TensorId rows = b.Reshape(att, ir::ShapeOf({ch, area, nwin, 1}));
    const ir::TensorId area_first = b.Cont(b.Permute(rows, {1, 0, 2, 3}));  // [area, ch, nwin, 1]
    if (nx == 1 && ny == 1) return b.Reshape(area_first, ir::ShapeOf({tw, th, ch, 1}));
    if (ny == 1) {
      const auto u2 = b.Cont(b.Permute(b.Reshape(area_first, ir::ShapeOf({tw, th, ch, nx})),
                                       {0, 2, 3, 1}));  // [tw, nx, th, ch]
      return b.Reshape(u2, ir::ShapeOf({qw, th, ch, 1}));
    }
    if (nx == 1) {
      const auto u1 = b.Cont(b.Permute(b.Reshape(area_first, ir::ShapeOf({tw, th, ch, ny})),
                                       {0, 1, 3, 2}));  // [tw, th, ny, ch]
      return b.Reshape(u1, ir::ShapeOf({tw, qh, ch, 1}));
    }
    const auto u1 = b.Cont(b.Permute(b.Reshape(area_first, ir::ShapeOf({tw, th, ch * nx, ny})),
                                     {0, 1, 3, 2}));  // [tw, th, ny, ch * nx]
    const auto u2 = b.Cont(
        b.Permute(b.Reshape(u1, ir::ShapeOf({tw, qh, ch, nx})), {0, 2, 3, 1}));  // [tw, nx, qh, ch]
    return b.Reshape(u2, ir::ShapeOf({qw, qh, ch, 1}));
  };

  ir::TensorId top{};
  if (nh_full > 0) {
    if (nw_full > 0) top = run_quadrant(0, 0, win, win, nw_full, nh_full);
    if (rem_w > 0) {
      const auto right = run_quadrant(nw_full * win, 0, rem_w, win, 1, nh_full);
      top = nw_full > 0 ? b.Concat(top, right, 0) : right;
    }
  }
  ir::TensorId bot{};
  if (rem_h > 0) {
    if (nw_full > 0) bot = run_quadrant(0, nh_full * win, win, rem_h, nw_full, 1);
    if (rem_w > 0) {
      const auto corner = run_quadrant(nw_full * win, nh_full * win, rem_w, rem_h, 1, 1);
      bot = nw_full > 0 ? b.Concat(bot, corner, 0) : corner;
    }
  }
  ir::TensorId result = nh_full > 0 ? top : bot;
  if (nh_full > 0 && rem_h > 0) result = b.Concat(top, bot, 1);
  return SpatialValue{result, *out};
}
std::expected<void, std::string> WindowReference(SpatialRefIO& io) {
  auto out = WindowShape(io.instance, io.shape, io.auxiliary_shape);
  const auto in_elems = SpatialElements(io.shape);
  const auto out_elems = out ? SpatialElements(*out) : std::nullopt;
  if (!out || !in_elems || !out_elems || io.input.size() != *in_elems || !io.kernel.empty() ||
      !io.bias.empty() || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("window.spatial reference operands differ");
  const std::uint64_t w = io.shape.width;
  const std::uint64_t h = io.shape.height;
  const std::uint64_t ch = out->channels;
  const auto heads = static_cast<std::uint64_t>(io.instance.params.Int("heads"));
  const std::uint64_t dim = ch / heads;
  const auto win = static_cast<std::uint64_t>(io.instance.params.Int("window"));
  const double scale = WindowScale(io.instance, dim);
  const std::uint64_t nw = (w + win - 1) / win;
  const std::uint64_t nh = (h + win - 1) / win;
  io.output.assign(static_cast<std::size_t>(*out_elems), 0.0);
  std::vector<double> scores;
  for (std::uint64_t wy = 0; wy < nh; ++wy) {
    const std::uint64_t y0 = wy * win;
    const std::uint64_t th = std::min(win, h - y0);
    for (std::uint64_t wx = 0; wx < nw; ++wx) {
      const std::uint64_t x0 = wx * win;
      const std::uint64_t tw = std::min(win, w - x0);
      const std::uint64_t area = tw * th;
      scores.resize(static_cast<std::size_t>(area));
      for (std::uint64_t head = 0; head < heads; ++head) {
        const std::uint64_t hd = head * dim;
        for (std::uint64_t qi = 0; qi < area; ++qi) {
          const std::uint64_t qx = x0 + (qi % tw);
          const std::uint64_t qy = y0 + (qi / tw);
          for (std::uint64_t ki = 0; ki < area; ++ki) {
            const std::uint64_t kx = x0 + (ki % tw);
            const std::uint64_t ky = y0 + (ki / tw);
            double dot = 0.0;
            for (std::uint64_t d = 0; d < dim; ++d) {
              const double qv = io.input[qx + (w * (qy + (h * (hd + d))))];
              const double kv = io.input[kx + (w * (ky + (h * (ch + hd + d))))];
              dot += qv * kv;
            }
            scores[ki] = dot * scale;
          }
          const double mx = *std::ranges::max_element(scores);
          double sum = 0.0;
          for (double& s : scores) {
            s = std::exp(s - mx);
            sum += s;
          }
          for (std::uint64_t d = 0; d < dim; ++d) {
            double acc = 0.0;
            for (std::uint64_t ki = 0; ki < area; ++ki) {
              const std::uint64_t kx = x0 + (ki % tw);
              const std::uint64_t ky = y0 + (ki / tw);
              acc += (scores[ki] / sum) * io.input[kx + (w * (ky + (h * ((2 * ch) + hd + d))))];
            }
            io.output[qx + (w * (qy + (h * (hd + d))))] = acc;
          }
        }
      }
    }
  }
  return {};
}
// Worst case (4 quadrants): each <= 35 nodes, plus concats and input Cont.
const SpatialOps kWindow{WindowShape, WindowEmit, WindowReference, 160};

}  // namespace

const ComponentDef& TokenSpatial() {
  static const ComponentDef def{.kind = "token.spatial",
                                .params = kTokenParams,
                                .roles = kTokenRoles,
                                .shapes = TokenRoles,
                                .spatial = &kToken};
  return def;
}

const ComponentDef& RopeSpatial() {
  static const ComponentDef def{
      .kind = "rope.spatial", .params = kRopeParams, .shapes = NoRoles, .spatial = &kRope};
  return def;
}
const ComponentDef& GluSpatial() {
  static const ComponentDef def{
      .kind = "glu.spatial", .params = kGluParams, .shapes = NoRoles, .spatial = &kGlu};
  return def;
}
const ComponentDef& StandardizeChannel() {
  static const ComponentDef def{.kind = "standardize.channel",
                                .params = kStandardizeParams,
                                .roles = kStandardizeRoles,
                                .shapes = StandardizeRoles,
                                .spatial = &kStandardize};
  return def;
}

const ComponentDef& ImageInput() {
  static const ComponentDef def{
      .kind = "image.input", .params = kInputParams, .shapes = NoRoles, .spatial = &kInput};
  return def;
}
const ComponentDef& EmbeddingPosition() {
  static const ComponentDef def{.kind = "embedding.position",
                                .params = kPositionParams,
                                .roles = kPositionRoles,
                                .shapes = PositionRoles,
                                .spatial = &kPosition,
                                .emit = PositionEmit,
                                .reference = PositionReference};
  return def;
}
const ComponentDef& MergeSpatial() {
  static const ComponentDef def{
      .kind = "merge.spatial", .params = kMergeParams, .shapes = NoRoles, .spatial = &kMerge};
  return def;
}
const ComponentDef& PoolAverage() {
  static const ComponentDef def{
      .kind = "pool.average", .params = kPoolParams, .shapes = NoRoles, .spatial = &kPool};
  return def;
}
const ComponentDef& WindowSpatial() {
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
  static const ComponentDef def{.kind = "window.spatial",
                                .params = kWindowParams,
                                .numerical = kNumericalSites,
                                .shapes = NoRoles,
                                .spatial = &kWindow};
  return def;
}

}  // namespace llmp::components::defs
