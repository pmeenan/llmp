// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "components/spatial.h"

#include <algorithm>
#include <array>
#include <format>
#include <limits>
#include <utility>

#include "components/defs.h"
#include "components/spatial_stream.h"
#include "ir/layout.h"

namespace llmp::components {
std::optional<std::uint64_t> SpatialElements(SpatialShape shape) {
  std::uint64_t count = 1;
  // The scalar reference uses doubles and pointer differences; this also
  // bounds every dense F32 activation and all signed backend dimensions.
  constexpr auto limit =
      static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double);
  for (const auto dimension : {shape.width, shape.height, shape.channels, shape.images})
    if (dimension == 0 || __builtin_mul_overflow(count, dimension, &count) || count > limit)
      return {};
  return count;
}
namespace {

constexpr std::size_t kComponents = spec::kMaxComponents, kOwners = kMaxSpatialOwners,
                      kTensors = 4096;
constexpr std::size_t kParameterChars = 64;
// An integer list's most entries: text a model states as UTF-8 bytes (its
// wrap tokens, audio.input's transcription instruction, slice P4b), charged
// at this bound below.
constexpr std::size_t kParameterInts = 1024;
static_assert(kComponents <= std::numeric_limits<std::uint16_t>::max());

std::expected<std::uint64_t, std::string> Values(SpatialShape s) {
  const auto count = SpatialElements(s);
  if (!count) return std::unexpected("spatial dimensions exceed representable storage");
  return *count;
}
format::TensorFormat Format(SpatialShape s, format::Encoding encoding = format::Encoding::kF32) {
  return {.encoding = encoding,
          .layout = format::Layout::kDense,
          .shape = ir::ShapeOf({s.width, s.height, s.channels, s.images})};
}
std::uint64_t Index(SpatialShape s, std::uint64_t x, std::uint64_t y, std::uint64_t c,
                    std::uint64_t n) {
  return x + (s.width * (y + (s.height * (c + (s.channels * n)))));
}

// A 2-D convolution, or (temporal_kernel above 0) the first frame of a
// causal 3-D one: its source kernel is [out, in, temporal_kernel, k, k], held
// as [k, k, temporal_kernel, in*out], and an empty history leaves only its
// last temporal tap, read as a strided view without copying or widening any
// source bytes.
constexpr std::array kConvParams{
    ParamSpec{.name = "in_channels", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "out_channels", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "kernel", .type = ParamType::kInt, .least = 1, .most = 32},
    ParamSpec{.name = "stride",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 32,
              .fallback = 1},
    ParamSpec{.name = "padding",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 16,
              .fallback = 0},
    // Asymmetric right/bottom zero padding applied before symmetric padding
    // (QwenImage21Resample downsample2d/3d: ZeroPad2d((0, 1, 0, 1))).
    ParamSpec{.name = "pad_right",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 16,
              .fallback = 0},
    ParamSpec{.name = "pad_bottom",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 16,
              .fallback = 0},
    ParamSpec{.name = "temporal_kernel",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 16,
              .fallback = 0},
    // Sum all temporal taps of a 5-D kernel instead of viewing only the last
    // tap (HF Qwen3-VL safetensors patch_embed.proj: temporal_patch_size = 2
    // over a duplicated single image frame).
    ParamSpec{.name = "temporal_pair", .type = ParamType::kBool, .required = false, .fallback = 0},
    ParamSpec{.name = "temporal_sum", .type = ParamType::kBool, .required = false, .fallback = 0},
    // Multi-frame 3D spatial-temporal convolution over the images axis (T frames)
    // with replicate temporal padding (symmetric by default, causal when
    // temporal_causal is true).
    ParamSpec{.name = "temporal_conv", .type = ParamType::kBool, .required = false, .fallback = 0},
    ParamSpec{
        .name = "temporal_causal", .type = ParamType::kBool, .required = false, .fallback = 0},
    // Qwen-VL's temporal-patch-2 patch embedding (Conv3d split by llama.cpp's
    // converter into `kernel` and `kernel2`): for 1 image (duplicated frame),
    // one convolution by kernel + kernel2 in F32; for 2 distinct video frames
    // [W, H, ci, 2], concatenated along channels and convolved with
    // Concat(kernel, kernel2, axis=2) into [out_w, out_h, co, 1] (slice P5c).
    ParamSpec{.name = "paired", .type = ParamType::kBool, .required = false, .fallback = 0},
    // A patch embedding (optionally biased) whose source weight is stored flat
    // as 2-D [k * k * in_channels, out_channels] (Llama 4's
    // Llama4UnfoldConvolution, RADIO, Inkling2, DeepSeek-V4.1 ViT) rather than
    // 4-D [k, k, in_channels, out_channels].
    ParamSpec{.name = "flat_kernel", .type = ParamType::kBool, .required = false, .fallback = 0},
    // With flat_kernel: the flattened patch dimension is channel-last HWC
    // ([k, k, in_channels], channel fastest: Inkling2) instead of CHW.
    ParamSpec{.name = "channel_last", .type = ParamType::kBool, .required = false, .fallback = 0},
    // Spatial reflect padding (`F.pad(..., mode="reflect")`, MiniMax-H3 VAE
    // encoder CausalConv3d / Downsample3d) applied to `padding`, `pad_right`
    // and `pad_bottom` instead of zero padding.
    ParamSpec{.name = "reflect", .type = ParamType::kBool, .required = false, .fallback = 0},
};
// kConv's node budget: a biased convolution is one node; a bias-free
// patch embedding 8 (or 9 with channel_last) a channel and 4 (ConvEmit).
// Every spatial builder's arena is capped by Graph::kMaxNodes whatever a
// definition declares. Flat temporal-sum / bias-free paired 2-frame patch
// embeddings expand up to 72 nodes via ConvMaxNodesRef.
constexpr std::uint16_t kConvMaxNodes = 40;
constexpr std::uint16_t kConvFlatTemporalMaxNodes = 72;
bool IsTemporalFlat(const Instance& in) {
  return in.params.Flag("flat_kernel") && in.params.Int("temporal_kernel") == 2 &&
         in.params.Flag("temporal_sum");
}
std::uint16_t ConvMaxNodesRef(const spec::ComponentRef& ref) {
  const auto flag = [&](std::string_view key, bool fallback) {
    if (const auto* p = ref.Find(key); p != nullptr) {
      if (const auto* b = std::get_if<bool>(&p->value); b != nullptr) return *b;
    }
    return fallback;
  };
  const auto integer = [&](std::string_view key) -> std::int64_t {
    if (const auto* p = ref.Find(key); p != nullptr) {
      if (const auto* v = std::get_if<std::int64_t>(&p->value); v != nullptr) return *v;
    }
    return 0;
  };
  if (flag("flat_kernel", false) && integer("temporal_kernel") == 2 && flag("temporal_sum", false))
    return kConvFlatTemporalMaxNodes;
  const bool has_bias =
      ref.weights.empty() ||
      std::ranges::any_of(ref.weights, [](const auto& binding) { return binding.role == "bias"; });
  if (!has_bias && flag("paired", false)) return kConvFlatTemporalMaxNodes;
  return kConvMaxNodes;
}
constexpr std::array kConvRoles{
    WeightRole{.name = "kernel", .encodings = defs::kSpatialEncodings},
    WeightRole{.name = "bias", .encodings = defs::kSpatialEncodings},
    WeightRole{.name = "kernel2", .encodings = defs::kSpatialEncodings}};
constexpr std::array kUpParams{
    ParamSpec{.name = "factor", .type = ParamType::kInt, .least = 2, .most = 2}};

// Whether the instance binds a bias (a stored instance binding weights
// without one is a convolution without a bias; one built without a
// reference, or with one binding no weights yet, keeps both roles, as every
// convolution did before).
bool ConvHasBias(const Instance& in) {
  return !in.ref || in.ref->weights.empty() ||
         std::ranges::any_of(in.ref->weights,
                             [](const auto& binding) { return binding.role == "bias"; });
}
std::uint16_t ConvMaxNodesInstance(const Instance& in) {
  if (IsTemporalFlat(in) || (!ConvHasBias(in) && in.params.Flag("paired")))
    return kConvFlatTemporalMaxNodes;
  return kConvMaxNodes;
}
std::expected<std::vector<RoleShape>, std::string> ConvRoles(const Instance& in) {
  const auto k = static_cast<std::uint64_t>(in.params.Int("kernel"));
  if (in.site != Site::kLayer || k < 1 || k > 32)
    return std::unexpected("spatial convolution requires a layer and a kernel in [1, 32]");
  const auto ci = static_cast<std::uint64_t>(in.params.Int("in_channels"));
  const auto co = static_cast<std::uint64_t>(in.params.Int("out_channels"));
  const auto taps = static_cast<std::uint64_t>(in.params.Int("temporal_kernel"));
  if (!Values({k, k, ci, co}) || (taps != 0 && !Values({k, k, taps, ci * co})))
    return std::unexpected("spatial convolution kernel exceeds its value bound");
  // The bias is the checkpoint's when it has one (a ViT patch embedding
  // without one, Gemma 4's, binds only the kernel).
  const bool bias = ConvHasBias(in);
  if (in.params.Flag("temporal_pair") &&
      (taps != 2 || !in.params.Flag("temporal_sum") || in.params.Flag("flat_kernel") ||
       in.params.Flag("channel_last")))
    return std::unexpected("a temporal pair needs two channel-first kernel taps");
  if (in.params.Flag("channel_last") && !in.params.Flag("flat_kernel") &&
      !(taps != 0 && in.params.Flag("temporal_sum")))
    return std::unexpected("channel_last spatial convolution requires flat_kernel or temporal_sum");
  if (in.params.Flag("flat_kernel")) {
    const bool temporal_flat = taps == 2 && in.params.Flag("temporal_sum");
    const std::uint64_t per_channel = in.params.Flag("channel_last") ? 9 : 8;
    const std::uint64_t bias_nodes = bias ? 3 : 0;
    const std::uint64_t budget =
        temporal_flat ? (2 * ((ci * per_channel) + 4) + 8) : ((ci * per_channel) + 4 + bias_nodes);
    if ((bias && temporal_flat) || (taps != 0 && !temporal_flat) || in.params.Flag("paired") ||
        in.params.Flag("reflect") || in.params.Int("stride") != in.params.Int("kernel") ||
        in.params.Int("padding") != 0 || in.params.Int("pad_right") != 0 ||
        in.params.Int("pad_bottom") != 0 || budget > ConvMaxNodesInstance(in))
      return std::unexpected("a flat-kernel convolution must be a non-overlapping patch embedding");
    if (bias) return std::vector{defs::Role(0, {k * k * ci, co}), defs::Role(1, {co})};
    return std::vector{defs::Role(0, {k * k * ci * (temporal_flat ? 2 : 1), co})};
  }
  if (taps != 0) {
    // For a still image, first sum the channel-first temporal taps, then
    // apply the ordinary bias-free patch product. Budget both operations.
    if (!bias && (!in.params.Flag("temporal_sum") || in.params.Flag("channel_last") ||
                  in.params.Flag("temporal_pair") || in.params.Flag("reflect") ||
                  in.params.Int("stride") != in.params.Int("kernel") ||
                  in.params.Int("padding") != 0 || in.params.Int("pad_right") != 0 ||
                  in.params.Int("pad_bottom") != 0 || (3 * taps) + (8 * ci) + 6 > kConvMaxNodes))
      return std::unexpected(
          "a bias-free temporal convolution requires non-overlapping summed patches");
    if (in.params.Flag("paired"))
      return std::unexpected("a temporal convolution has no second kernel");
    if (in.params.Flag("temporal_conv")) {
      if (in.params.Flag("reflect"))
        return std::unexpected("reflect padding is unsupported with temporal_conv");
      if (in.params.Flag("temporal_sum"))
        return std::unexpected("temporal_conv and temporal_sum are mutually exclusive");
      if (!in.params.Flag("temporal_causal") && (taps % 2) == 0)
        return std::unexpected("symmetric temporal_conv requires an odd temporal_kernel");
      if (taps > 5) return std::unexpected("temporal_conv exceeds spatial node budget");
    }
    const std::uint64_t per_tap = in.params.Flag("channel_last") ? 4 : 3;
    if (in.params.Flag("temporal_sum") && (per_tap * taps) + 2 > kConvMaxNodes)
      return std::unexpected("temporal_sum convolution exceeds spatial node budget");
    if (in.params.Flag("channel_last")) {
      if (!Values({ci, k, k, taps * co}))
        return std::unexpected("spatial convolution kernel exceeds its value bound");
      return std::vector{defs::Role(0, {ci, k, k, taps * co}), defs::Role(1, {co})};
    }
    if (!bias) return std::vector{defs::Role(0, {k, k, taps, ci * co})};
    return std::vector{defs::Role(0, {k, k, taps, ci * co}), defs::Role(1, {co})};
  }
  if (in.params.Flag("temporal_conv") || in.params.Flag("temporal_causal"))
    return std::unexpected("temporal_conv requires temporal_kernel > 0");
  if (in.params.Flag("paired")) {
    if (!bias) {
      if (in.params.Int("stride") != in.params.Int("kernel") || in.params.Int("padding") != 0 ||
          in.params.Int("pad_right") != 0 || in.params.Int("pad_bottom") != 0 ||
          in.params.Flag("reflect") || (2 * ((ci * 8) + 4) + 4) > ConvMaxNodesInstance(in))
        return std::unexpected(
            "a bias-free paired convolution must be a patch embedding within node budget");
      return std::vector{defs::Role(0, {k, k, ci, co}), defs::Role(2, {k, k, ci, co})};
    }
    return std::vector{defs::Role(0, {k, k, ci, co}), defs::Role(1, {co}),
                       defs::Role(2, {k, k, ci, co})};
  }
  if (!bias) {
    if (in.params.Int("pad_right") != 0 || in.params.Int("pad_bottom") != 0 ||
        in.params.Flag("reflect"))
      return std::unexpected(
          "asymmetric or reflect padding on spatial convolution requires a bias");
    // Without a bias: a patch embedding (ConvEmit), its kernel strided and
    // unpadded, one product a channel within kConv's node budget (8 nodes a
    // channel and 4: three channels, RGB); or any other geometry as one
    // product a kernel row (9 nodes a row and 5: Gemma 4's audio
    // subsampling, 3x3 at stride 2 padded 1, slice P4). Its kernel's F32
    // encoding is checked at emission (a role's encodings are its
    // definition's).
    const bool patches = in.params.Int("stride") == in.params.Int("kernel") &&
                         in.params.Int("padding") == 0 && (ci * 8) + 4 <= kConvMaxNodes;
    if (!patches && (k * 9) + 5 > kConvMaxNodes)
      return std::unexpected(std::format(
          "a convolution without a bias has a kernel of at most {} rows", (kConvMaxNodes - 5) / 9));
    return std::vector{defs::Role(0, {k, k, ci, co})};
  }
  return std::vector{defs::Role(0, {k, k, ci, co}), defs::Role(1, {co})};
}
std::expected<std::vector<RoleShape>, std::string> UpRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("spatial upsampling requires a layer");
  return std::vector<RoleShape>{};
}
std::expected<SpatialShape, std::string> ConvShape(const Instance& in, SpatialShape s,
                                                   std::optional<SpatialShape> auxiliary = {}) {
  if (auxiliary) return std::unexpected("spatial convolution has no auxiliary input");
  if (!Values(s) || std::cmp_not_equal(s.channels, in.params.Int("in_channels")))
    return std::unexpected("spatial convolution input channels or dimensions differ");
  const auto k = static_cast<std::uint64_t>(in.params.Int("kernel"));
  const auto pad = static_cast<std::uint64_t>(in.params.Int("padding"));
  const auto pad_right = static_cast<std::uint64_t>(in.params.Int("pad_right"));
  const auto pad_bottom = static_cast<std::uint64_t>(in.params.Int("pad_bottom"));
  const auto stride = static_cast<std::uint64_t>(in.params.Int("stride"));
  if (stride == 0) return std::unexpected("spatial convolution stride must be positive");
  std::uint64_t w = 0;
  std::uint64_t h = 0;
  if (__builtin_add_overflow(s.width, (2 * pad) + pad_right, &w) ||
      __builtin_add_overflow(s.height, (2 * pad) + pad_bottom, &h) || w < k || h < k)
    return std::unexpected("spatial convolution padding or kernel is invalid");
  if (in.params.Flag("reflect")) {
    const std::uint64_t hi_w = pad + pad_right;
    const std::uint64_t hi_h = pad + pad_bottom;
    if ((pad > 0 && pad >= s.width) || (hi_w > 0 && hi_w >= s.width) ||
        (pad > 0 && pad >= s.height) || (hi_h > 0 && hi_h >= s.height))
      return std::unexpected("spatial convolution reflect padding must be shorter than input");
  }
  const bool paired = in.params.Flag("paired");
  const bool temporal_flat = IsTemporalFlat(in) || in.params.Flag("temporal_pair");
  if ((paired || temporal_flat) && s.images != 1 && s.images != 2)
    return std::unexpected("paired or flat-temporal spatial convolution takes 1 or 2 images");
  if (!ConvHasBias(in) && !temporal_flat && in.params.Int("temporal_kernel") != 0 &&
      (s.images != 1 || s.width % k != 0 || s.height % k != 0))
    return std::unexpected("summed bias-free patches must tile one image");
  const bool must_divide =
      in.params.Flag("flat_kernel") ||
      (!ConvHasBias(in) && stride == k && pad == 0 && (k * 9) + 5 > kConvMaxNodes);
  if (must_divide && (s.width % k != 0 || s.height % k != 0))
    return std::unexpected(
        "bias-free patch spatial convolution requires input dimensions divisible by kernel");
  const std::uint64_t out_w = ((w - k) / stride) + 1;
  const std::uint64_t out_h = ((h - k) / stride) + 1;
  SpatialShape out{out_w, out_h, static_cast<std::uint64_t>(in.params.Int("out_channels")),
                   (paired || temporal_flat) ? 1 : s.images};
  if (!Values(out)) return std::unexpected("spatial convolution output exceeds its value bound");
  return out;
}
std::expected<SpatialShape, std::string> UpShape(const Instance& in, SpatialShape s,
                                                 std::optional<SpatialShape> auxiliary = {}) {
  if (auxiliary) return std::unexpected("spatial upsampling has no auxiliary input");
  if (!Values(s)) return std::unexpected("spatial upsampling input exceeds its value bound");
  const auto f = static_cast<std::uint64_t>(in.params.Int("factor"));
  if (__builtin_mul_overflow(s.width, f, &s.width) ||
      __builtin_mul_overflow(s.height, f, &s.height) || !Values(s))
    return std::unexpected("spatial upsampling output exceeds its value bound");
  return s;
}
std::expected<SpatialValue, std::string> ConvEmit(SpatialFragment& f) {
  auto out = ConvShape(f.instance, f.shape);
  // Its bound roles: the kernel, and the bias when the instance binds one.
  // (The compiler hands a role it does not bind as an absent tensor.)
  const bool paired = f.instance.params.Flag("paired");
  const bool bias = f.weights.size() >= 2 && f.weights[1].valid();
  const bool second = f.weights.size() == 3 && f.weights[2].valid();
  const auto taps = static_cast<std::uint64_t>(f.instance.params.Int("temporal_kernel"));
  const bool temporal_flat =
      f.instance.params.Flag("flat_kernel") && taps == 2 && f.instance.params.Flag("temporal_sum");
  if (!out || f.weights.empty() || !f.weights[0].valid() || f.weights.size() > 3 ||
      (!bias && !f.instance.params.Flag("temporal_sum") && taps != 0) || paired != second)
    return std::unexpected("spatial convolution needs its validated roles");
  // A 1x1 kernel too: its implementations (llmp.image.conv1x1) read the
  // pixel-contiguous layout directly.
  const ir::Conv2dParams params{
      .stride = static_cast<std::uint32_t>(f.instance.params.Int("stride")),
      .padding = static_cast<std::uint32_t>(f.instance.params.Int("padding")),
      .dilation = 1};
  ir::TensorId kernel = f.weights[0];
  ir::TensorId input = f.input;
  // Paired temporal patch convolution (Qwen-VL / Muse 1.5 Conv3d temporal_patch=2):
  // - With bias & 1 image: one convolution by kernel + kernel2 in F32.
  // - With bias & 2 images: WHCN [W, H, ci, 2] concatenated with [k, k, 2*ci, co].
  // - Without bias: handled in the flat-patch path below (single or 2-frame pair).
  if (paired && bias) {
    const auto f32 = [&](ir::TensorId w) {
      return f.builder.tensor(w).format.encoding == format::Encoding::kF32
                 ? f.builder.Cont(w)
                 : f.builder.Convert(w, format::Encoding::kF32);
    };
    if (f.shape.images == 2) {
      kernel = f.builder.Concat(f32(f.weights[0]), f32(f.weights[2]), 2);
      input =
          f.builder.Reshape(f.builder.Cont(f.input),
                            ir::ShapeOf({f.shape.width, f.shape.height, 2 * f.shape.channels, 1}));
    } else {
      kernel = f.builder.Add(f32(f.weights[0]), f32(f.weights[2]));
    }
  }
  if (taps != 0 && !temporal_flat) {
    // The source is physically [K, K, T, In*Out]. With temporal_sum, sum all T
    // temporal slices in F32 (e.g., Qwen3-VL 3D patch_embed over a duplicated
    // frame); otherwise view only its last temporal plane (causal 3D frame 0).
    const auto encoding = f.builder.tensor(f.weights[0]).format.encoding;
    const bool allow_f16 = f.instance.params.Flag("temporal_sum");
    if (encoding != format::Encoding::kF32 && encoding != format::Encoding::kBF16 &&
        !(allow_f16 && encoding == format::Encoding::kF16))
      return std::unexpected("a temporal convolution kernel's encoding differs");
    const std::uint64_t elem = encoding == format::Encoding::kF32 ? 4 : 2;
    const auto k = static_cast<std::uint64_t>(f.instance.params.Int("kernel"));
    const auto ci = static_cast<std::uint64_t>(f.instance.params.Int("in_channels"));
    const auto co = static_cast<std::uint64_t>(f.instance.params.Int("out_channels"));
    std::uint64_t plane = 0;
    std::uint64_t frame = 0;
    std::uint64_t kernel_stride = 0;
    if (__builtin_mul_overflow(k, k, &plane) || __builtin_mul_overflow(plane, taps, &frame) ||
        __builtin_mul_overflow(frame, elem, &frame) ||
        __builtin_mul_overflow(frame, ci, &kernel_stride))
      return std::unexpected("a temporal convolution kernel's view strides overflow");
    const std::array<std::uint64_t, format::kMaxDims> strides{elem, k * elem, frame, kernel_stride};
    if (f.instance.params.Flag("temporal_conv")) {
      auto& b = f.builder;
      const auto frames = f.shape.images;
      const auto pad_right = static_cast<std::uint32_t>(f.instance.params.Int("pad_right"));
      const auto pad_bottom = static_cast<std::uint32_t>(f.instance.params.Int("pad_bottom"));
      ir::TensorId base_in = b.Cont(input);
      if (pad_right != 0 || pad_bottom != 0) {
        ir::PadParams p{};
        p.hi = {pad_right, pad_bottom, 0, 0};
        base_in = b.Cont(b.Pad(base_in, p));
      }
      const auto in_w = f.shape.width + pad_right;
      const auto in_h = f.shape.height + pad_bottom;
      const std::uint64_t frame_bytes = in_w * in_h * ci * 4;
      const std::array<std::uint64_t, format::kMaxDims> in_strides{4, in_w * 4, in_w * in_h * 4,
                                                                   frame_bytes};
      const std::int64_t left_pad = f.instance.params.Flag("temporal_causal")
                                        ? static_cast<std::int64_t>(taps - 1)
                                        : static_cast<std::int64_t>((taps - 1) / 2);
      const ir::TensorId zero_bias = taps > 1 ? b.Fill(ir::ShapeOf({co}), 0.0f) : ir::TensorId{};
      ir::TensorId acc{};
      for (std::uint64_t dt = 0; dt < taps; ++dt) {
        std::uint64_t offset = 0;
        if (__builtin_mul_overflow(plane, dt, &offset) ||
            __builtin_mul_overflow(offset, elem, &offset))
          return std::unexpected("a temporal convolution kernel's view offset overflows");
        const ir::TensorId k_dt =
            b.View(f.weights[0], ir::ShapeOf({k, k, ci, co}), strides, offset);
        const std::int64_t delta = static_cast<std::int64_t>(dt) - left_pad;
        ir::TensorId x_dt = base_in;
        if (frames > 1 && delta != 0) {
          if (delta < 0) {
            const auto p = std::min<std::uint64_t>(frames, static_cast<std::uint64_t>(-delta));
            const ir::TensorId first =
                b.View(base_in, ir::ShapeOf({in_w, in_h, ci, 1}), in_strides, 0);
            ir::TensorId left = first;
            for (std::uint64_t i = 1; i < p; ++i) left = b.Concat(left, first, 3);
            if (p < frames) {
              const ir::TensorId rest =
                  b.View(base_in, ir::ShapeOf({in_w, in_h, ci, frames - p}), in_strides, 0);
              x_dt = b.Concat(left, rest, 3);
            } else {
              x_dt = left;
            }
          } else {
            const auto p = std::min<std::uint64_t>(frames, static_cast<std::uint64_t>(delta));
            const ir::TensorId last = b.View(base_in, ir::ShapeOf({in_w, in_h, ci, 1}), in_strides,
                                             (frames - 1) * frame_bytes);
            ir::TensorId right = last;
            for (std::uint64_t i = 1; i < p; ++i) right = b.Concat(right, last, 3);
            if (p < frames) {
              const ir::TensorId head = b.View(base_in, ir::ShapeOf({in_w, in_h, ci, frames - p}),
                                               in_strides, p * frame_bytes);
              x_dt = b.Concat(head, right, 3);
            } else {
              x_dt = right;
            }
          }
          x_dt = b.Cont(x_dt);
        }
        const ir::TensorId y_dt = b.Conv2d(k_dt, x_dt, dt == 0 ? f.weights[1] : zero_bias, params);
        acc = dt == 0 ? y_dt : b.Add(acc, y_dt);
      }
      return SpatialValue{acc, *out};
    }
    if (f.instance.params.Flag("temporal_sum")) {
      const bool pair = f.instance.params.Flag("temporal_pair") && f.shape.images == 2;
      if (pair)
        input = f.builder.Reshape(f.builder.Cont(input),
                                  ir::ShapeOf({f.shape.width, f.shape.height, 2 * ci, 1}));
      const bool ch_last = f.instance.params.Flag("channel_last");
      const std::uint64_t per_tap = ch_last ? 4 : 3;
      if ((per_tap * taps) + 2 > kConvMaxNodes)
        return std::unexpected("temporal_sum convolution exceeds spatial node budget");
      const ir::TensorId wf32 = encoding == format::Encoding::kF32
                                    ? f.weights[0]
                                    : f.builder.Convert(f.weights[0], format::Encoding::kF32);
      const std::uint64_t f32_elem = 4;
      ir::TensorId acc{};
      if (ch_last) {
        // MLX 5D layout [Out, T, K, K, In] -> GGML [In, K, K, T * Out].
        std::uint64_t tap_bytes = 0;
        std::uint64_t out_stride = 0;
        if (__builtin_mul_overflow(plane, ci, &tap_bytes) ||
            __builtin_mul_overflow(tap_bytes, f32_elem, &tap_bytes) ||
            __builtin_mul_overflow(tap_bytes, taps, &out_stride))
          return std::unexpected("a temporal convolution kernel's view strides overflow");
        const std::array<std::uint64_t, format::kMaxDims> cl_strides{f32_elem, ci * f32_elem,
                                                                     k * ci * f32_elem, out_stride};
        for (std::uint64_t t = 0; t < taps; ++t) {
          std::uint64_t offset = 0;
          if (__builtin_mul_overflow(tap_bytes, t, &offset))
            return std::unexpected("a temporal convolution kernel's view offset overflows");
          const ir::TensorId viewed =
              f.builder.View(wf32, ir::ShapeOf({ci, k, k, co}), cl_strides, offset);
          const ir::TensorId slice = f.builder.Cont(f.builder.Permute(viewed, {2, 0, 1, 3}));
          acc = t == 0 ? slice : f.builder.Add(acc, slice);
        }
      } else {
        std::uint64_t f32_frame = 0;
        std::uint64_t f32_kernel_stride = 0;
        if (__builtin_mul_overflow(plane, taps, &f32_frame) ||
            __builtin_mul_overflow(f32_frame, f32_elem, &f32_frame) ||
            __builtin_mul_overflow(f32_frame, ci, &f32_kernel_stride))
          return std::unexpected("a temporal convolution kernel's view strides overflow");
        const std::array<std::uint64_t, format::kMaxDims> f32_strides{f32_elem, k * f32_elem,
                                                                      f32_frame, f32_kernel_stride};
        for (std::uint64_t t = 0; t < taps; ++t) {
          std::uint64_t offset = 0;
          if (__builtin_mul_overflow(plane, t, &offset) ||
              __builtin_mul_overflow(offset, f32_elem, &offset))
            return std::unexpected("a temporal convolution kernel's view offset overflows");
          ir::TensorId slice = f.builder.Cont(
              f.builder.View(wf32, ir::ShapeOf({k, k, ci, co}), f32_strides, offset));
          acc =
              t == 0 ? slice : (pair ? f.builder.Concat(acc, slice, 2) : f.builder.Add(acc, slice));
        }
      }
      kernel = acc;
    } else {
      std::uint64_t offset = 0;
      if (__builtin_mul_overflow(plane, taps - 1, &offset) ||
          __builtin_mul_overflow(offset, elem, &offset))
        return std::unexpected("a temporal convolution kernel's view strides overflow");
      kernel = f.builder.View(f.weights[0], ir::ShapeOf({k, k, ci, co}), strides, offset);
    }
  }
  ir::TensorId conv_input = input;
  const auto pad_right = static_cast<std::uint32_t>(f.instance.params.Int("pad_right"));
  const auto pad_bottom = static_cast<std::uint32_t>(f.instance.params.Int("pad_bottom"));
  const bool reflect = f.instance.params.Flag("reflect");
  if (!bias && (pad_right != 0 || pad_bottom != 0 || reflect))
    return std::unexpected("asymmetric or reflect padding on spatial convolution requires a bias");
  ir::Conv2dParams conv_params = params;
  if (reflect && (params.padding != 0 || pad_right != 0 || pad_bottom != 0)) {
    ir::PadParams p{};
    p.mode = ir::PadMode::kReflect;
    p.lo = {params.padding, params.padding, 0, 0};
    p.hi = {params.padding + pad_right, params.padding + pad_bottom, 0, 0};
    conv_input = f.builder.Cont(f.builder.Pad(conv_input, p));
    conv_params.padding = 0;
  } else if (pad_right != 0 || pad_bottom != 0) {
    ir::PadParams p{};
    p.hi = {pad_right, pad_bottom, 0, 0};
    conv_input = f.builder.Pad(conv_input, p);
  }
  if (bias && !f.instance.params.Flag("flat_kernel")) {
    if (f.builder.tensor(kernel).format.encoding == format::Encoding::kF16)
      kernel = f.builder.Convert(kernel, format::Encoding::kF32);
    ir::TensorId conv_bias = f.weights[1];
    if (f.builder.tensor(conv_bias).format.encoding == format::Encoding::kF16)
      conv_bias = f.builder.Convert(conv_bias, format::Encoding::kF32);
    return SpatialValue{f.builder.Conv2d(kernel, conv_input, conv_bias, conv_params), *out};
  }
  // Without a bias: a patch embedding (stride the kernel, no padding; a
  // ViT's, Gemma 4's), as the product it is (GGML's conv_2d is im2col and
  // a product too): each input channel's k x k patches gathered as rows
  // [k k, patches] and multiplied by that channel's kernel rows [k k, out],
  // the channels' products summed. Another geometry without a bias is
  // refused (no implementation takes a convolution without its bias).
  auto& b = f.builder;
  const auto k = static_cast<std::uint64_t>(f.instance.params.Int("kernel"));
  const auto ci = static_cast<std::uint64_t>(f.instance.params.Int("in_channels"));
  const auto co = static_cast<std::uint64_t>(f.instance.params.Int("out_channels"));
  // A BF16 kernel (Gemma 4's safetensors audio subsampling convolutions,
  // the mmproj's F32 widened exactly) is read as F32: the products below
  // view it so (a few KiB; the convert is exact). Paired convolutions convert
  // both kernels themselves below.
  if (!paired && b.tensor(kernel).format.encoding == format::Encoding::kBF16)
    kernel = b.Convert(kernel, format::Encoding::kF32);
  const bool channel_last = f.instance.params.Flag("channel_last");
  const bool pair_frames = (paired || temporal_flat) && f.shape.images == 2;
  if ((f.shape.images != 1 && !pair_frames) ||
      (!paired && b.tensor(kernel).format.encoding != format::Encoding::kF32))
    return std::unexpected("a convolution without a bias is one image's, of an F32 kernel");
  const std::uint64_t per_channel = channel_last ? 9 : 8;
  const std::uint64_t bias_nodes = bias ? 3 : 0;
  const std::uint64_t patch_budget =
      (pair_frames ? 2 : 1) * ((ci * per_channel) + 4) + (temporal_flat ? 6 : 0) + bias_nodes;
  if (params.stride != k || params.padding != 0 ||
      patch_budget > ConvMaxNodesInstance(f.instance) || f.shape.width % k != 0 ||
      f.shape.height % k != 0) {
    if (channel_last || f.instance.params.Flag("flat_kernel") || paired ||
        (k * 9) + 5 > kConvMaxNodes)
      return std::unexpected(
          "bias-free spatial convolution exceeds row-im2col kernel budget or requires divisible "
          "patch geometry");
    // im2col a kernel row: the padded input's taps of row ky for every
    // output position, [kx, ci, px, py] (a strided view: kx and the output
    // column step by 1 and the stride, the output row by stride rows), times
    // that row's kernel [kx, ci, co], the rows' products summed.
    const std::uint64_t pad = params.padding;
    const std::uint64_t stride = params.stride;
    const std::uint64_t wp = f.shape.width + (2 * pad);
    const std::uint64_t hp = f.shape.height + (2 * pad);
    const std::uint64_t pw = out->width;
    const std::uint64_t ph = out->height;
    auto x = b.Cont(f.input);
    if (pad != 0) {
      ir::PadParams p{};
      p.lo = {static_cast<std::uint32_t>(pad), static_cast<std::uint32_t>(pad), 0, 0};
      p.hi = p.lo;
      x = b.Pad(x, p);
    }
    ir::TensorId sum{};
    for (std::uint64_t ky = 0; ky < k; ++ky) {
      const auto row_taps = b.View(x, ir::ShapeOf({k, pw, ph, ci}),
                                   {4, stride * 4, wp * stride * 4, wp * hp * 4}, ky * wp * 4);
      const auto rows_in =
          b.Reshape(b.Cont(b.Permute(row_taps, {0, 2, 3, 1})), ir::ShapeOf({k * ci, pw * ph}));
      const auto rows_w =
          b.Reshape(b.Cont(b.View(kernel, ir::ShapeOf({k, ci, co}),
                                  {4, k * k * 4, k * k * ci * 4, k * k * ci * co * 4}, ky * k * 4)),
                    ir::ShapeOf({k * ci, co}));
      const auto product = b.MatMul(rows_w, rows_in);  // [out, positions]
      sum = ky == 0 ? product : b.Add(sum, product);
    }
    return SpatialValue{b.Reshape(b.Cont(b.Transpose(sum)), ir::ShapeOf({pw, ph, co, 1})), *out};
  }
  const std::uint64_t pw = f.shape.width / k;
  const std::uint64_t ph = f.shape.height / k;
  const std::uint64_t plane = f.shape.width * f.shape.height;
  const auto x = b.Cont(f.input);
  auto emit_flat_patch = [&](ir::TensorId frame_x, ir::TensorId frame_k) -> ir::TensorId {
    ir::TensorId sum{};
    for (std::uint64_t c = 0; c < ci; ++c) {
      // Channel c's plane [W, H] as [kx, px, ky, py], then [kx, ky, px, py].
      const auto channel =
          b.View(frame_x, ir::ShapeOf({k, pw, k, ph}),
                 {4, k * 4, f.shape.width * 4, f.shape.width * k * 4}, c * plane * 4);
      const auto patches =
          b.Reshape(b.Cont(b.Permute(channel, {0, 2, 1, 3})), ir::ShapeOf({k * k, pw * ph}));
      // The kernel's rows of channel c: [k k, out]. CHW has [kx, ky] contiguous
      // at offset c * k * k; HWC (channel_last) steps by ci elements per tap.
      const auto rows =
          channel_last
              ? b.Reshape(b.Cont(b.View(frame_k, ir::ShapeOf({1, k * k, co}),
                                        {4, ci * 4, k * k * ci * 4, k * k * ci * co * 4}, c * 4)),
                          ir::ShapeOf({k * k, co}))
              : b.Cont(b.View(frame_k, ir::ShapeOf({k * k, co}),
                              {4, k * k * ci * 4, k * k * ci * co * 4, k * k * ci * co * 4},
                              c * k * k * 4));
      const auto product = b.MatMul(rows, patches);  // [out, patches]
      sum = c == 0 ? product : b.Add(sum, product);
    }
    return sum;
  };
  ir::TensorId sum{};
  if (temporal_flat) {
    // [k*k*ci*2, co] laid out as [T=2, C=ci, H=k, W=k] per output channel.
    const std::uint64_t half = k * k * ci;
    const auto k0 = b.Cont(b.View(kernel, ir::ShapeOf({half, co}),
                                  {4, 2 * half * 4, 2 * half * co * 4, 2 * half * co * 4}, 0));
    const auto k1 =
        b.Cont(b.View(kernel, ir::ShapeOf({half, co}),
                      {4, 2 * half * 4, 2 * half * co * 4, 2 * half * co * 4}, half * 4));
    if (pair_frames) {
      const auto f0 = b.View(x, ir::ShapeOf({f.shape.width, f.shape.height, ci, 1}),
                             {4, f.shape.width * 4, plane * 4, plane * ci * 4}, 0);
      const auto f1 = b.View(x, ir::ShapeOf({f.shape.width, f.shape.height, ci, 1}),
                             {4, f.shape.width * 4, plane * 4, plane * ci * 4}, plane * ci * 4);
      sum = b.Add(emit_flat_patch(f0, k0), emit_flat_patch(f1, k1));
    } else {
      sum = emit_flat_patch(x, b.Add(k0, k1));
    }
  } else if (paired) {
    const auto f32 = [&](ir::TensorId w) {
      return b.tensor(w).format.encoding == format::Encoding::kF32
                 ? b.Cont(w)
                 : b.Convert(w, format::Encoding::kF32);
    };
    const auto k0 = f32(f.weights[0]);
    const auto k1 = f32(f.weights[2]);
    if (pair_frames) {
      const auto f0 = b.View(x, ir::ShapeOf({f.shape.width, f.shape.height, ci, 1}),
                             {4, f.shape.width * 4, plane * 4, plane * ci * 4}, 0);
      const auto f1 = b.View(x, ir::ShapeOf({f.shape.width, f.shape.height, ci, 1}),
                             {4, f.shape.width * 4, plane * 4, plane * ci * 4}, plane * ci * 4);
      sum = b.Add(emit_flat_patch(f0, k0), emit_flat_patch(f1, k1));
    } else {
      sum = emit_flat_patch(x, b.Add(k0, k1));
    }
  } else {
    sum = emit_flat_patch(x, kernel);
  }
  // [out, patches] to the value's planes [pw, ph, out], plus optional bias.
  ir::TensorId result = b.Reshape(b.Cont(b.Transpose(sum)), ir::ShapeOf({pw, ph, co, 1}));
  if (bias) {
    ir::TensorId conv_bias = f.weights[1];
    if (b.tensor(conv_bias).format.encoding == format::Encoding::kF16 ||
        b.tensor(conv_bias).format.encoding == format::Encoding::kBF16)
      conv_bias = b.Convert(conv_bias, format::Encoding::kF32);
    result = b.Add(result, b.Reshape(conv_bias, ir::ShapeOf({1, 1, co, 1})));
  }
  return SpatialValue{result, *out};
}
std::expected<SpatialValue, std::string> UpEmit(SpatialFragment& f) {
  auto out = UpShape(f.instance, f.shape);
  if (!out || !f.weights.empty()) return std::unexpected("spatial upsampling shape or roles");
  return SpatialValue{
      f.builder.Upsample(f.input, static_cast<std::uint32_t>(f.instance.params.Int("factor"))),
      *out};
}
std::expected<void, std::string> ConvReference(SpatialRefIO& io) {
  // Weights bound by role (a stored instance's), else the kernel and bias.
  std::vector<float> bound_kernel;
  std::vector<float> bound_kernel2;
  std::vector<float> bound_bias;
  const bool temporal_flat = IsTemporalFlat(io.instance);
  const bool temporal_flat_pair = temporal_flat && io.shape.images == 2;
  const bool paired_pair = io.instance.params.Flag("paired") && io.shape.images == 2;
  if (io.kernel.empty() && !io.weights.empty()) {
    auto bound = PrepareSpatialReference(io);
    if (!bound) return std::unexpected(bound.error());
    if (bound->weights.empty())
      return std::unexpected("spatial convolution reference has no kernel");
    bound_kernel = std::move(bound->weights[0]);
    if (bound->weights.size() > 1) bound_bias = std::move(bound->weights[1]);
    // A paired convolution's second kernel: summed into the first for a single
    // image (duplicated frame), or kept separate for a 2-frame temporal pair.
    if (io.instance.params.Flag("paired")) {
      if (bound->weights.size() != 3 || bound->weights[2].size() != bound_kernel.size())
        return std::unexpected("a paired convolution reference needs its second kernel");
      if (paired_pair) {
        bound_kernel2 = std::move(bound->weights[2]);
      } else {
        for (std::size_t i = 0; i < bound_kernel.size(); ++i)
          bound_kernel[i] += bound->weights[2][i];
      }
    }
    io.kernel = bound_kernel;
    io.bias = bound_bias;
  } else if (io.instance.params.Flag("paired")) {
    // The kernel and bias alone hold no second kernel: never compute a
    // paired convolution without it.
    return std::unexpected("a paired convolution reference takes its weights by role");
  }
  auto out = ConvShape(io.instance, io.shape);
  const auto count = Values(io.shape);
  const auto k = static_cast<std::uint64_t>(io.instance.params.Int("kernel"));
  const auto co = static_cast<std::uint64_t>(io.instance.params.Int("out_channels"));
  // A temporal kernel's first frame reads its last tap (source order
  // [Out, In, T, K, K]).
  const auto taps = std::max<std::uint64_t>(
      1, static_cast<std::uint64_t>(io.instance.params.Int("temporal_kernel")));
  if (!out || !count || io.input.size() != *count ||
      io.kernel.size() != k * k * taps * io.shape.channels * co ||
      io.bias.size() != (ConvHasBias(io.instance) ? co : 0))
    return std::unexpected("spatial convolution reference input/weight sizes differ");
  std::vector<double> result(static_cast<std::size_t>(*Values(*out)));
  const auto pad = io.instance.params.Int("padding");
  const auto stride = static_cast<std::uint64_t>(io.instance.params.Int("stride"));
  const bool temporal_sum = io.instance.params.Flag("temporal_sum");
  const bool temporal_conv = io.instance.params.Flag("temporal_conv");
  const bool temporal_causal = io.instance.params.Flag("temporal_causal");
  const bool channel_last = io.instance.params.Flag("channel_last");
  const bool reflect = io.instance.params.Flag("reflect");
  const auto reflect_idx = [](std::int64_t j, std::uint64_t n) -> std::int64_t {
    const auto lim = static_cast<std::int64_t>(n);
    if (j < 0) return -j;
    if (j >= lim) return (2 * (lim - 1)) - j;
    return j;
  };
  const std::int64_t left_pad = temporal_causal ? static_cast<std::int64_t>(taps - 1)
                                                : static_cast<std::int64_t>((taps - 1) / 2);
  // Independent scalar cross-correlation in WHCN order; no forced legacy casts.
  for (std::uint64_t n = 0; n < out->images; ++n)
    for (std::uint64_t c = 0; c < co; ++c)
      for (std::uint64_t y = 0; y < out->height; ++y)
        for (std::uint64_t x = 0; x < out->width; ++x) {
          double value = io.bias.empty() ? 0.0 : io.bias[c];
          for (std::uint64_t ci = 0; ci < io.shape.channels; ++ci)
            for (std::uint64_t ky = 0; ky < k; ++ky)
              for (std::uint64_t kx = 0; kx < k; ++kx) {
                std::int64_t ix = static_cast<std::int64_t>((x * stride) + kx) - pad;
                std::int64_t iy = static_cast<std::int64_t>((y * stride) + ky) - pad;
                if (reflect) {
                  ix = reflect_idx(ix, io.shape.width);
                  iy = reflect_idx(iy, io.shape.height);
                } else if (ix < 0 || iy < 0 || std::cmp_greater_equal(ix, io.shape.width) ||
                           std::cmp_greater_equal(iy, io.shape.height)) {
                  continue;
                }
                if (temporal_conv) {
                  for (std::uint64_t t = 0; t < taps; ++t) {
                    const std::int64_t raw_n =
                        static_cast<std::int64_t>(n) + static_cast<std::int64_t>(t) - left_pad;
                    const auto src_n = static_cast<std::uint64_t>(std::clamp<std::int64_t>(
                        raw_n, 0, static_cast<std::int64_t>(io.shape.images) - 1));
                    const auto weight =
                        kx + (k * (ky + (k * (t + (taps * (ci + (io.shape.channels * c)))))));
                    value += io.input[Index(io.shape, static_cast<std::uint64_t>(ix),
                                            static_cast<std::uint64_t>(iy), ci, src_n)] *
                             io.kernel[weight];
                  }
                  continue;
                }
                double w_val = 0.0;
                if (temporal_flat) {
                  // [co, T=2, C=ci, H=k, W=k] (matches verified HF patch_embedding.weight).
                  const std::uint64_t half = k * k * io.shape.channels;
                  const std::uint64_t off = kx + (k * (ky + (k * ci)));
                  const double wt0 = io.kernel[(c * 2 * half) + off];
                  const double wt1 = io.kernel[(c * 2 * half) + half + off];
                  value += io.input[Index(io.shape, static_cast<std::uint64_t>(ix),
                                          static_cast<std::uint64_t>(iy), ci, n)] *
                           wt0;
                  value += io.input[Index(io.shape, static_cast<std::uint64_t>(ix),
                                          static_cast<std::uint64_t>(iy), ci,
                                          temporal_flat_pair ? 1 : n)] *
                           wt1;
                  continue;
                }
                if (io.instance.params.Flag("temporal_pair") && io.shape.images == 2) {
                  for (std::uint64_t t = 0; t < 2; ++t) {
                    const auto weight = kx + k * (ky + k * (t + 2 * (ci + io.shape.channels * c)));
                    value += io.input[Index(io.shape, static_cast<std::uint64_t>(ix),
                                            static_cast<std::uint64_t>(iy), ci, t)] *
                             io.kernel[weight];
                  }
                  continue;
                }
                if (temporal_sum) {
                  for (std::uint64_t t = 0; t < taps; ++t) {
                    const auto weight =
                        channel_last
                            ? ci + (io.shape.channels * (kx + (k * (ky + (k * (t + (taps * c)))))))
                            : kx + (k * (ky + (k * (t + (taps * (ci + (io.shape.channels * c)))))));
                    w_val += io.kernel[weight];
                  }
                } else if (channel_last) {
                  const auto weight = ci + (io.shape.channels * (kx + (k * (ky + (k * c)))));
                  w_val = io.kernel[weight];
                } else {
                  const auto weight =
                      kx +
                      (k * (ky + (k * ((taps - 1) + (taps * (ci + (io.shape.channels * c)))))));
                  w_val = io.kernel[weight];
                }
                value += io.input[Index(io.shape, static_cast<std::uint64_t>(ix),
                                        static_cast<std::uint64_t>(iy), ci, n)] *
                         w_val;
                if (paired_pair) {
                  const auto weight = kx + (k * (ky + (k * (ci + (io.shape.channels * c)))));
                  value += io.input[Index(io.shape, static_cast<std::uint64_t>(ix),
                                          static_cast<std::uint64_t>(iy), ci, 1)] *
                           bound_kernel2[weight];
                }
              }
          result[Index(*out, x, y, c, n)] = value;
        }
  io.output = std::move(result);
  return {};
}
std::expected<void, std::string> UpReference(SpatialRefIO& io) {
  auto out = UpShape(io.instance, io.shape);
  auto count = Values(io.shape);
  if (!out || !count || io.input.size() != *count || !io.kernel.empty() || !io.bias.empty())
    return std::unexpected("spatial upsampling reference input sizes differ");
  std::vector<double> result(static_cast<std::size_t>(*Values(*out)));
  const auto factor = static_cast<std::uint64_t>(io.instance.params.Int("factor"));
  for (std::uint64_t n = 0; n < out->images; ++n)
    for (std::uint64_t c = 0; c < out->channels; ++c)
      for (std::uint64_t y = 0; y < out->height; ++y)
        for (std::uint64_t x = 0; x < out->width; ++x)
          result[Index(*out, x, y, c, n)] = io.input[Index(io.shape, x / factor, y / factor, c, n)];
  io.output = std::move(result);
  return {};
}
// A patch embedding without a bias: the input's cont, each channel's view,
// permute, cont, reshape, kernel view, cont, product and add (8 a channel:
// RGB's 24), the transpose, cont and reshape.
const SpatialOps kConv{.infer_shape = ConvShape,
                       .emit = ConvEmit,
                       .reference = ConvReference,
                       .max_nodes = kConvMaxNodes,
                       .max_nodes_ref = ConvMaxNodesRef,
                       .max_nodes_instance = ConvMaxNodesInstance};
const SpatialOps kUp{UpShape, UpEmit, UpReference};

bool StatelessRef(const ComponentDef& def, const spec::ComponentRef& ref) {
  return def.state == nullptr ||
         (def.spatial && def.spatial->stateless_ref && def.spatial->stateless_ref(ref));
}
format::Encoding InputSpatialEncoding(const ComponentDef& def) {
  return def.spatial->input_encoding;
}
format::Encoding AuxiliarySpatialEncoding(const ComponentDef& def) {
  return def.spatial->auxiliary_encoding;
}
bool NeedsSpatialCarry(const ComponentDef& def) { return def.spatial->needs_carry; }
}  // namespace

SpatialShape CarrySpatialShape(const ComponentDef& def, SpatialShape source_shape) {
  return def.spatial->carry_shape ? def.spatial->carry_shape(source_shape) : source_shape;
}
namespace {
ir::TensorId ChannelRows(ir::Builder& b, ir::TensorId x, SpatialShape shape) {
  if (shape.width == 1 && shape.height == 1 && shape.images == 1) {
    const auto& td = b.tensor(x);
    return b.Reshape(ir::IsContiguous(td) ? x : b.Cont(x), ir::ShapeOf({shape.channels, 1}));
  }
  return b.Reshape(b.Cont(b.Permute(x, {1, 2, 0, 3})),
                   ir::ShapeOf({shape.channels, shape.width * shape.height * shape.images}));
}
ir::TensorId FromChannelRows(ir::Builder& b, ir::TensorId x, SpatialShape shape) {
  if (shape.width == 1 && shape.height == 1 && shape.images == 1) {
    const auto& td = b.tensor(x);
    return b.Reshape(ir::IsContiguous(td) && td.segment != ir::kJoinedSegment ? x : b.Cont(x),
                     ir::ShapeOf({1, 1, shape.channels, 1}));
  }
  return b.Cont(b.Permute(
      b.Reshape(x, ir::ShapeOf({shape.channels, shape.width, shape.height, shape.images})),
      {2, 0, 1, 3}));
}
}  // namespace

std::vector<double> ToChannelRows(std::span<const double> whcn, SpatialShape s) {
  std::vector<double> out(whcn.size());
  const auto pixels = s.width * s.height;
  for (std::uint64_t n = 0; n < s.images; ++n)
    for (std::uint64_t p = 0; p < pixels; ++p)
      for (std::uint64_t c = 0; c < s.channels; ++c)
        out[c + (s.channels * (p + (pixels * n)))] = whcn[p + (pixels * (c + (s.channels * n)))];
  return out;
}
std::vector<double> FromChannelRows(std::span<const double> rows, SpatialShape s) {
  std::vector<double> out(rows.size());
  const auto pixels = s.width * s.height;
  for (std::uint64_t n = 0; n < s.images; ++n)
    for (std::uint64_t p = 0; p < pixels; ++p)
      for (std::uint64_t c = 0; c < s.channels; ++c)
        out[p + (pixels * (c + (s.channels * n)))] = rows[c + (s.channels * (p + (pixels * n)))];
  return out;
}

std::expected<SpatialValue, std::string> EmitSpatialStream(SpatialFragment& f,
                                                           SpatialStreamLayout input_layout,
                                                           SpatialStreamLayout output_layout,
                                                           bool auxiliary_channel_rows) {
  const auto three = f.instance.def->spatial->infer_three;
  auto out =
      three != nullptr
          ? three(f.instance, f.shape,
                  f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt,
                  f.carry ? std::optional(f.carry->shape) : std::nullopt)
          : InferSpatialShape(f.instance, f.shape,
                              f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  const bool carry_ok = f.carry.has_value() ? (NeedsSpatialCarry(*f.instance.def) ||
                                               f.instance.def->spatial->optional_carry)
                                            : !NeedsSpatialCarry(*f.instance.def);
  if (!out || f.weights.size() != f.instance.def->roles.size() || !carry_ok ||
      (three == nullptr && f.carry &&
       f.carry->shape != CarrySpatialShape(*f.instance.def, f.shape)))
    return std::unexpected("spatial fragment operands do not match component contract");
  const auto rows = static_cast<std::uint32_t>(f.shape.width * f.shape.height * f.shape.images);
  StepContext ctx(f.builder, {SegmentRows{.rows = rows, .outputs = rows}}, false);
  ir::TensorId stream = f.input;
  if (input_layout == SpatialStreamLayout::kChannelRows) {
    stream = ChannelRows(f.builder, f.input, f.shape);
  } else if (input_layout == SpatialStreamLayout::kChannelFirst) {
    stream = f.builder.Cont(f.builder.Permute(f.input, {1, 2, 0, 3}));
  }
  ir::TensorId side{};
  if (f.auxiliary) {
    side = auxiliary_channel_rows ? ChannelRows(f.builder, f.auxiliary->tensor, f.auxiliary->shape)
                                  : f.auxiliary->tensor;
  }
  const ir::TensorId mask_carry = f.carry ? f.carry->tensor : ir::TensorId{};
  ir::TensorId carry;
  if (f.carry) {
    carry = f.carry->tensor;
  } else if (f.auxiliary) {
    carry = f.auxiliary->tensor;
  }
  Fragment frag{.b = f.builder,
                .instance = f.instance,
                .step = ctx,
                .stream = stream,
                .weight = [&](std::uint16_t role) { return f.weights[role]; },
                .spatial_layout = true,
                .spatial_images = f.shape.images,
                .carry = carry,
                .side = [side, mask_carry](
                            std::string_view name) { return name == "mask" ? mask_carry : side; }};
  auto emitted = f.instance.def->emit(frag);
  if (!emitted) return std::unexpected(emitted.error());
  if (output_layout == SpatialStreamLayout::kChannelRows) {
    return SpatialValue{FromChannelRows(f.builder, emitted->stream, *out), *out};
  }
  if (output_layout == SpatialStreamLayout::kChannelFirst) {
    return SpatialValue{f.builder.Cont(f.builder.Permute(emitted->stream, {2, 0, 1, 3})), *out};
  }
  return SpatialValue{emitted->stream, *out};
}

namespace {

// Count and bound borrowed metadata before any copy, validation allocation or
// visitor. State is refused through definition-owned preflight and instance contracts.
std::expected<std::uint64_t, std::string> MetadataBound(
    const spec::ModelSpec& spec, std::span<const std::span<const BoundTensor>> tensors,
    std::span<const SpatialOwner> owners, const SpatialBuildOptions& options) {
  if (spec.pipeline != spec::PipelineKind::kImage || spec.stages.size() != 1 ||
      tensors.size() > 16 || owners.empty() || owners.size() > kOwners)
    return std::unexpected("spatial compilation needs one image stage and 1..16 owners");
  if (options.token_rows)
    for (const auto& owner : owners)
      if (owner.shape.width != 1 || owner.shape.images != 1 ||
          options.input_encoding != format::Encoding::kF32)
        return std::unexpected("token rows enter as F32 [channels, rows] of one image");
  const auto& stage = spec.stages.front();
  if (!stage.scalar_bindings.empty())
    return std::unexpected("spatial compilation requires resolved stage scalar bindings");
  if (stage.name.size() > 256 || stage.layers.empty() || stage.layers.size() > kComponents ||
      stage.embedding || !stage.side.empty() || stage.stream.mixing || stage.stream.streams != 1 ||
      stage.heads.output || stage.heads.final_norm || !stage.heads.mtp.empty() ||
      stage.heads.softcap || !stage.reads.empty() || !stage.taps.empty() || stage.context != 0)
    return std::unexpected("spatial compilation requires a bounded stateless component graph");
  std::size_t components = 0;
  std::size_t source_count = 0;
  std::size_t primitive_count = 0;
  std::uint64_t parameter_bytes = 0;
  for (const auto& layer : stage.layers) {
    if (layer.components.empty() || layer.components.size() > kComponents - components)
      return std::unexpected("spatial component count is outside its bound");
    components += layer.components.size();
    for (const auto& ref : layer.components) {
      if (ref.kind.size() > 64 || ref.params.size() > spec::kMaxParams || ref.weights.size() > 64)
        return std::unexpected("spatial component metadata exceeds its bound");
      const auto* def = Find(ref.kind, ref.version);
      const auto max_nodes = [&]() -> std::uint16_t {
        if (def == nullptr) return 0U;
        const auto base = MaxSpatialNodes(*def);
        if (base == 0U) return 0U;
        return def->spatial->max_nodes_ref ? def->spatial->max_nodes_ref(ref) : base;
      }();
      // (160: 2D 4-quadrant window attention partition/unpartition, the most.)
      if (def == nullptr || !StatelessRef(*def, ref) || def->roles.size() > 64 || max_nodes == 0 ||
          max_nodes > 160)
        return std::unexpected("a component has no bounded stateless spatial fragment");
      primitive_count += max_nodes;
      // Params owns every schema entry, including defaults, plus the names
      // explicitly given. The main instance set coexists with validation or
      // the weight visitor's set. For each set, three slots per entry cover
      // old and grown vector storage during reallocation; charging their
      // string payloads too covers the temporary typed/default value.
      for (const auto& param : def->params) {
        std::uint64_t name_bytes = 0;
        std::uint64_t names = 0;
        std::uint64_t value_bytes = kParameterChars + 1;
        if (__builtin_add_overflow(std::uint64_t{param.name.size()}, std::uint64_t{1},
                                   &name_bytes) ||
            __builtin_mul_overflow(name_bytes, std::uint64_t{2}, &names))
          return std::unexpected("spatial parameter metadata overflows");
        // A list of integers (image.input's wrap text, its UTF-8 bytes):
        // at most kParameterInts of them.
        if (param.type == ParamType::kInts)
          value_bytes = std::max(value_bytes, (kParameterInts * sizeof(std::int64_t)) + 1);
        if (param.type == ParamType::kName && !param.choices.empty()) {
          std::uint64_t fallback_bytes = 0;
          if (__builtin_add_overflow(std::uint64_t{param.choices.front().size()}, std::uint64_t{1},
                                     &fallback_bytes))
            return std::unexpected("spatial parameter metadata overflows");
          value_bytes = std::max(value_bytes, fallback_bytes);
        }
        std::uint64_t entry = sizeof(spec::Param) + sizeof(std::string);
        if (__builtin_add_overflow(entry, names, &entry) ||
            __builtin_add_overflow(entry, value_bytes, &entry) ||
            __builtin_mul_overflow(entry, std::uint64_t{6}, &entry) ||
            __builtin_add_overflow(parameter_bytes, entry, &parameter_bytes))
          return std::unexpected("spatial parameter metadata overflows");
      }
      for (const auto& param : ref.params)
        if (param.name.size() > kParameterChars ||
            (!std::holds_alternative<std::int64_t>(param.value) &&
             !std::holds_alternative<double>(param.value) &&
             !std::holds_alternative<bool>(param.value) &&
             (!std::holds_alternative<std::string>(param.value) ||
              std::get<std::string>(param.value).size() > kParameterChars) &&
             (!std::holds_alternative<std::vector<std::int64_t>>(param.value) ||
              std::get<std::vector<std::int64_t>>(param.value).size() > kParameterInts)))
          return std::unexpected(
              "spatial parameters are bounded scalar numbers, flags, names or integer lists");
      for (const auto& weight : ref.weights)
        if (weight.role.size() > 64 || weight.tensor.size() > 256 ||
            (!weight.stage.empty() &&
             std::ranges::find(options.borrowed, std::string_view(weight.stage),
                               &SpatialBuildOptions::Borrowed::stage) == options.borrowed.end()))
          return std::unexpected("spatial weight binding exceeds the single-stage domain");
    }
  }
  if (!options.links.empty() && options.links.size() != components)
    return std::unexpected("spatial links must cover every component");
  for (std::size_t i = 0; i < options.links.size(); ++i)
    if (options.links[i].input > i ||
        (options.links[i].auxiliary && *options.links[i].auxiliary > i) ||
        (options.links[i].carry && *options.links[i].carry > i) ||
        (options.links[i].input_port && options.links[i].input != 0) ||
        (options.links[i].auxiliary_port && options.links[i].auxiliary) ||
        (options.links[i].carry_port && options.links[i].carry))
      return std::unexpected("spatial links must reference an earlier owner-local value");
  if (options.exports.size() > components)
    return std::unexpected("spatial exports exceed produced values");
  for (std::size_t i = 0; i < options.exports.size(); ++i) {
    if (options.exports[i] == 0 || options.exports[i] > components)
      return std::unexpected("spatial export must name a produced value");
    for (std::size_t j = 0; j < i; ++j)
      if (options.exports[i] == options.exports[j])
        return std::unexpected("spatial exports must be distinct");
  }
  for (const auto table : tensors) {
    if (table.size() > kTensors - source_count)
      return std::unexpected("spatial bound tensor inventory is too large");
    source_count += table.size();
    for (const auto& tensor : table)
      if (tensor.name.size() > 256)
        return std::unexpected("spatial bound tensor name is too large");
  }
  for (std::size_t i = 0; i < owners.size(); ++i) {
    if (!Values(owners[i].shape) ||
        (options.input_encoding != format::Encoding::kF32 &&
         options.input_encoding != format::Encoding::kI32) ||
        owners[i].owner >= ir::kJoinedSegment || (i && owners[i - 1].owner >= owners[i].owner))
      return std::unexpected("spatial owner order or initial dimensions differ");
  }
  if (options.inputs.size() > kTensors)
    return std::unexpected("spatial additional root inventory exceeds its bound");
  for (std::size_t i = 0; i < options.inputs.size(); ++i) {
    const auto& port = options.inputs[i];
    if (!Values(port.shape) ||
        (port.encoding != format::Encoding::kF32 && port.encoding != format::Encoding::kI32) ||
        std::ranges::find(owners, port.owner, &SpatialOwner::owner) == owners.end() ||
        (i && options.inputs[i - 1].owner > port.owner) ||
        port.slot !=
            (i && options.inputs[i - 1].owner == port.owner ? options.inputs[i - 1].slot + 1U : 0U))
      return std::unexpected("spatial additional input owner, slot, encoding or shape differs");
  }
  for (const auto& owner : owners) {
    const auto count = std::ranges::count(options.inputs, owner.owner, &SpatialInput::owner);
    for (const auto& link : options.links)
      if ((link.input_port && std::cmp_greater_equal(*link.input_port, count)) ||
          (link.auxiliary_port && std::cmp_greater_equal(*link.auxiliary_port, count)) ||
          (link.carry_port && std::cmp_greater_equal(*link.carry_port, count)))
        return std::unexpected("spatial edge references an absent owner-local input port");
  }
  // Bounded roles/component, one input/owner and the declared primitive limit/component/owner.
  // 4KiB per node/tensor covers graph+clone+rewrite/placement metadata, and
  // 4KiB per source/component covers bounded names and visitor copies;
  // normalized parameter ownership is charged from the schema separately.
  static_assert(sizeof(ir::Node) <= 256 && sizeof(ir::TensorDesc) <= 256);
  const auto nodes =
      (owners.size() * (primitive_count + 1)) + options.inputs.size() + (2 * components);
  // Explicit outputs add owned port/shape lists and graph output retention.
  // Layout sinking's copies are charged apart, on the nodes the built graph
  // has (BuildSpatialStep, kSinkNodeBytes).
  std::uint64_t metadata =
      4096ULL * ((2 * nodes) + source_count + (4 * components) + 16 +
                 (owners.size() * options.exports.size()) + (2 * options.inputs.size()));
  if (__builtin_add_overflow(metadata, parameter_bytes, &metadata))
    return std::unexpected("spatial compiler metadata overflows");
  return metadata;
}
// Layout sinking makes the graph again (ir::SinkLayouts, its candidate
// rebuilds beside the original): at most a node's own copy, a view, a
// permute and a Cont at each of its places, 4 KiB each as MetadataBound's
// nodes. Charged on the nodes the built graph has, once it is finished and
// before any copy, not on the bound's per-component ceilings, which
// overstate them about twice (Qwen3-TTS: the code predictor stage 12,940
// built of 28,475 bounded, a 300-frame codec owner 2,145 of 4,381; at the
// bound's count that owner asked 115 MB, F34).
constexpr std::uint64_t kSinkNodeBytes = 4 * 4096ULL;

struct PaymentOwner {
  SpatialPayment calls;
  std::uint64_t bytes = 0;
  PaymentOwner(SpatialPayment value, std::uint64_t paid) : calls(std::move(value)), bytes(paid) {}
  PaymentOwner(const PaymentOwner&) = delete;
  PaymentOwner& operator=(const PaymentOwner&) = delete;
  PaymentOwner(PaymentOwner&&) = delete;
  PaymentOwner& operator=(PaymentOwner&&) = delete;
  ~PaymentOwner() { calls.release(bytes); }
  bool Add(std::uint64_t n) {
    if (n > UINT64_MAX - bytes || !calls.charge(n)) return false;
    bytes += n;
    return true;
  }
  // Gives back `n` of the payment (at most what it holds).
  void Return(std::uint64_t n) {
    n = std::min(n, bytes);
    if (n == 0) return;
    calls.release(n);
    bytes -= n;
  }
};
// What a built graph keeps of its compiler payment (MetadataBound, held only
// while it compiles: the instance sets, validation and visitor copies and the
// builder's vectors die with BuildSpatialStep): its nodes and tensors at their
// sizes with a producer and a name slot each, its names, its binding, port and
// parameter lists and each weight's parts with bounded names (4 KiB, as the
// bound's sources), doubled for vector capacity. A 15-step unrolled stage
// (the Qwen3-TTS code predictor's, P6a-2h) kept its 264 MB compile bound for
// its life, about 25 times this.
std::uint64_t RetainedBytes(const ir::Graph& graph, std::span<const StepWeight> weights,
                            std::size_t ports, std::size_t parameters) {
  std::uint64_t names = 0;
  for (std::uint32_t t = 0; t < graph.tensor_count(); ++t)
    names += graph.name(ir::TensorId{t}).size() + 1;
  std::uint64_t parts = 0;
  for (const auto& weight : weights) parts += weight.parts.size();
  const std::uint64_t bytes =
      (graph.nodes().size() * sizeof(ir::Node)) +
      (graph.tensor_count() * (sizeof(ir::TensorDesc) + sizeof(ir::NodeId) + sizeof(std::string))) +
      names +
      ((graph.inputs().size() + graph.outputs().size() + graph.keep().size()) *
       sizeof(ir::TensorId)) +
      (weights.size() * sizeof(StepWeight)) +
      (parts * (sizeof(std::pair<std::string, format::PartRole>) + 4096)) +
      (ports * sizeof(SpatialOwner)) + (parameters * sizeof(std::uint64_t));
  return (2 * bytes) + 4096;
}
struct RoleUse {
  std::uint32_t component = 0;
  std::uint16_t role = 0;
  ir::WeightRef ref;
  format::TensorFormat format;
  std::vector<std::pair<std::string, format::PartRole>> parts;
  ir::TensorId tensor;
};

}  // namespace

namespace defs {
const ComponentDef& Conv2d() {
  static const ComponentDef def{.kind = "conv.spatial",
                                .params = kConvParams,
                                .roles = kConvRoles,
                                .shapes = ConvRoles,
                                .spatial = &kConv};
  return def;
}
const ComponentDef& UpsampleNearest() {
  static const ComponentDef def{
      .kind = "upsample.nearest", .params = kUpParams, .shapes = UpRoles, .spatial = &kUp};
  return def;
}
}  // namespace defs

std::uint16_t MaxSpatialNodes(const ComponentDef& def) {
  return def.spatial && def.spatial->infer_shape && def.spatial->emit && def.spatial->reference
             ? def.spatial->max_nodes
             : 0;
}

std::expected<SpatialShape, std::string> InferSpatialShape(const Instance& instance,
                                                           SpatialShape shape,
                                                           std::optional<SpatialShape> auxiliary) {
  if (!instance.def || MaxSpatialNodes(*instance.def) == 0)
    return std::unexpected("component has no spatial shape rule");
  return instance.def->spatial->infer(instance, shape, auxiliary);
}

std::expected<SpatialOperand, std::string> InferSpatialOutput(
    const Instance& instance, SpatialOperand input, std::optional<SpatialOperand> auxiliary,
    std::optional<SpatialOperand> carry) {
  if (!instance.def || MaxSpatialNodes(*instance.def) == 0)
    return std::unexpected("component has no spatial shape rule");
  if (!Values(input.shape) || input.encoding != InputSpatialEncoding(*instance.def))
    return std::unexpected("spatial input shape or encoding differs from component contract");
  if (auxiliary &&
      (!Values(auxiliary->shape) || auxiliary->encoding != AuxiliarySpatialEncoding(*instance.def)))
    return std::unexpected("spatial auxiliary shape or encoding differs from component contract");
  const auto three = instance.def->spatial->infer_three;
  const bool carry_ok = carry.has_value() ? (NeedsSpatialCarry(*instance.def) ||
                                             instance.def->spatial->optional_carry)
                                          : !NeedsSpatialCarry(*instance.def);
  if (!carry_ok ||
      (carry &&
       (!Values(carry->shape) || carry->encoding != instance.def->spatial->carry_encoding ||
        (three == nullptr && carry->shape != CarrySpatialShape(*instance.def, input.shape)))))
    return std::unexpected("spatial carry shape or encoding differs from component contract");
  auto output =
      three != nullptr
          ? three(instance, input.shape, auxiliary ? std::optional(auxiliary->shape) : std::nullopt,
                  carry ? std::optional(carry->shape) : std::nullopt)
          : InferSpatialShape(instance, input.shape,
                              auxiliary ? std::optional(auxiliary->shape) : std::nullopt);
  if (!output) return std::unexpected(output.error());
  if (!Values(*output)) return std::unexpected("spatial output exceeds representable storage");
  return SpatialOperand{.shape = *output, .encoding = format::Encoding::kF32};
}

std::expected<SpatialValue, std::string> EmitSpatialFragment(SpatialFragment& fragment) {
  if (!fragment.instance.def || MaxSpatialNodes(*fragment.instance.def) == 0)
    return std::unexpected("component has no spatial fragment");
  return fragment.instance.def->spatial->emit(fragment);
}

std::expected<void, std::string> RunSpatialReference(SpatialRefIO& io) {
  if (!io.instance.def || MaxSpatialNodes(*io.instance.def) == 0)
    return std::unexpected("component has no spatial reference");
  return io.instance.def->spatial->reference(io);
}

std::expected<SpatialShape, std::string> ValidateSpatialReference(SpatialRefIO& io) {
  const auto three = io.instance.def->spatial->infer_three;
  auto out = three != nullptr ? three(io.instance, io.shape, io.auxiliary_shape, io.carry_shape)
                              : InferSpatialShape(io.instance, io.shape, io.auxiliary_shape);
  const bool carry_ok = io.carry_shape.has_value() ? (NeedsSpatialCarry(*io.instance.def) ||
                                                      io.instance.def->spatial->optional_carry)
                                                   : !NeedsSpatialCarry(*io.instance.def);
  if (!out || io.input.size() != *Values(io.shape) || !io.bias.empty() ||
      (!io.weights.empty() && !io.kernel.empty()) ||
      io.auxiliary.size() != (io.auxiliary_shape ? *Values(*io.auxiliary_shape) : 0U) ||
      !carry_ok ||
      (io.carry_shape &&
       ((three == nullptr && *io.carry_shape != CarrySpatialShape(*io.instance.def, io.shape)) ||
        io.carry.size() != *Values(*io.carry_shape))) ||
      (!io.carry_shape && !io.carry.empty()))
    return std::unexpected("spatial reference extents differ");
  return out;
}

std::expected<RefIO, std::string> PrepareSpatialReference(SpatialRefIO& io) {
  auto validated = ValidateSpatialReference(io);
  if (!validated) return std::unexpected(validated.error());
  RefIO ref{.instance = &io.instance};
  const auto rows = io.shape.width * io.shape.height * io.shape.images;
  ref.segments = {{.rows = static_cast<std::uint32_t>(rows)}};
  if (!io.weights.empty()) {
    if (io.instance.ref != nullptr) {
      if (io.weights.size() != io.instance.ref->weights.size())
        return std::unexpected("spatial reference weight roles differ");
      ref.weights.resize(io.instance.def->roles.size());
      for (std::size_t i = 0; i < io.weights.size(); ++i) {
        const auto& role_name = io.instance.ref->weights[i].role;
        const auto it = std::ranges::find(io.instance.def->roles, role_name, &WeightRole::name);
        if (it == io.instance.def->roles.end())
          return std::unexpected("spatial reference weight role is unknown");
        const auto idx = static_cast<std::size_t>(it - io.instance.def->roles.begin());
        ref.weights[idx].assign(io.weights[i].begin(), io.weights[i].end());
      }
    } else {
      if (io.weights.size() != io.instance.def->roles.size())
        return std::unexpected("spatial reference weight roles differ");
      ref.weights.reserve(io.weights.size());
      for (const auto w : io.weights) ref.weights.emplace_back(w.begin(), w.end());
    }
  } else if (!io.instance.def->roles.empty()) {
    ref.weights = {{io.kernel.begin(), io.kernel.end()}};
  }
  return ref;
}

std::expected<void, std::string> RunSpatialStreamReference(SpatialRefIO& io, bool channel_rows,
                                                           bool auxiliary_channel_rows) {
  auto prepared = PrepareSpatialReference(io);
  if (!prepared) return std::unexpected(prepared.error());
  auto& ref = *prepared;
  const auto out = InferSpatialShape(io.instance, io.shape, io.auxiliary_shape);
  ref.stream = channel_rows ? ToChannelRows(io.input, io.shape)
                            : std::vector<double>(io.input.begin(), io.input.end());
  ref.carry.assign(io.carry.begin(), io.carry.end());
  if (io.auxiliary_shape)
    ref.side = auxiliary_channel_rows
                   ? ToChannelRows(io.auxiliary, *io.auxiliary_shape)
                   : std::vector<double>(io.auxiliary.begin(), io.auxiliary.end());
  if (auto result = io.instance.def->reference(ref); !result) return result;
  io.output = channel_rows ? FromChannelRows(ref.stream, *out) : std::move(ref.stream);
  return {};
}

std::expected<void, std::string> RunPerImageReference(
    SpatialRefIO& io, const std::function<std::expected<void, std::string>(SpatialRefIO&)>& run) {
  const auto images = io.shape.images;
  if (images <= 1) return run(io);
  SpatialShape one = io.shape;
  one.images = 1;
  const auto elements = SpatialElements(one);
  if (!elements || io.input.size() != *elements * images)
    return std::unexpected("per-image reference input extent");
  const auto plane =
      [&](std::span<const double> values, std::optional<SpatialShape> shape, std::uint64_t n,
          std::optional<SpatialShape>& own) -> std::expected<std::span<const double>, std::string> {
    own = shape;
    if (!shape || shape->images != images) return values;
    own->images = 1;
    const auto size = SpatialElements(*own);
    if (!size || values.size() != *size * images)
      return std::unexpected("per-image reference operand extent");
    return values.subspan(static_cast<std::size_t>(n * *size), static_cast<std::size_t>(*size));
  };
  std::vector<double> out;
  for (std::uint64_t n = 0; n < images; ++n) {
    std::optional<SpatialShape> aux_shape;
    std::optional<SpatialShape> carry_shape;
    auto aux = plane(io.auxiliary, io.auxiliary_shape, n, aux_shape);
    auto carry = plane(io.carry, io.carry_shape, n, carry_shape);
    if (!aux || !carry) return std::unexpected(!aux ? aux.error() : carry.error());
    SpatialRefIO sub{
        .instance = io.instance,
        .shape = one,
        .input = io.input.subspan(static_cast<std::size_t>(n * *elements),
                                  static_cast<std::size_t>(*elements)),
        .kernel = io.kernel,
        .bias = io.bias,
        .auxiliary = *aux,
        .auxiliary_shape = aux_shape,
        .carry = *carry,
        .carry_shape = carry_shape,
        .weights = io.weights,
    };
    if (auto ran = run(sub); !ran) return ran;
    out.insert(out.end(), sub.output.begin(), sub.output.end());
  }
  io.output = std::move(out);
  return {};
}

std::expected<BorrowedView, std::string> WithBorrowed(
    const spec::ModelSpec& spec, std::span<const BoundTensor> own,
    std::span<const SpatialBuildOptions::Borrowed> borrowed) {
  if (spec.stages.size() != 1) return std::unexpected("a borrowed view takes one stage");
  for (const auto& tensor : own)
    if (!tensor.name.empty() && tensor.name.front() == kBorrowedMark)
      return std::unexpected("a spatial stage's tensor carries the borrowed mark");
  BorrowedView out{.spec = spec, .tensors = {own.begin(), own.end()}};
  for (auto& layer : out.spec.stages.front().layers)
    for (auto& component : layer.components) {
      const auto* def = Find(component.kind, component.version);
      for (auto& weight : component.weights) {
        if (weight.stage.empty()) continue;
        const auto role = def != nullptr ? RoleIndex(*def, weight.role) : std::nullopt;
        if (!role || !def->roles[*role].borrowable)
          return std::unexpected(
              std::format("{} role {} binds {} of stage {}: only a row-read table may be borrowed",
                          component.kind, weight.role, weight.tensor, weight.stage));
        const auto from = std::ranges::find(borrowed, std::string_view(weight.stage),
                                            &SpatialBuildOptions::Borrowed::stage);
        if (from == borrowed.end())
          return std::unexpected(std::format("{} binds {} of stage {}, which lends no tensors",
                                             component.kind, weight.tensor, weight.stage));
        const auto source = std::ranges::find_if(from->tensors, [&](const BoundTensor& t) {
          return t.name == weight.tensor && t.part == weight.part && t.experts == weight.experts;
        });
        if (source == from->tensors.end())
          return std::unexpected(
              std::format("stage {} has no tensor {} to lend", weight.stage, weight.tensor));
        std::string marked = std::string(1, kBorrowedMark) + weight.stage + "/" + weight.tensor;
        if (std::ranges::none_of(out.tensors, [&](const BoundTensor& t) {
              return t.name == marked && t.part == weight.part;
            })) {
          auto copy = *source;
          copy.name = marked;
          out.tensors.push_back(std::move(copy));
        }
        weight.tensor = std::move(marked);
        weight.stage.clear();
        out.any = true;
      }
    }
  spec::Canonicalize(out.spec);
  return out;
}

format::Encoding SpatialStageInputEncoding(const spec::ModelSpec& spec) {
  if (spec.stages.empty()) return format::Encoding::kF32;
  const auto& stage = spec.stages.front();
  auto instances = InstancesOf(spec, 0);
  if (!instances) return format::Encoding::kF32;
  std::size_t j = 0;
  for (const auto& layer : instances->layers)
    for (const auto& instance : layer) {
      SpatialLink link{static_cast<std::uint16_t>(j), {}};
      if (!stage.links.empty()) {
        link = j < stage.links.size() ? stage.links[j] : SpatialLink{};
      }
      ++j;
      if (instance.def == nullptr || instance.def->spatial == nullptr) continue;
      if (!link.input_port && link.input == 0) return InputSpatialEncoding(*instance.def);
      if (!link.auxiliary_port && link.auxiliary && *link.auxiliary == 0)
        return AuxiliarySpatialEncoding(*instance.def);
    }
  return format::Encoding::kF32;
}

std::optional<SpatialCodesInput> SpatialStageCodesInput(const spec::ModelSpec& spec) {
  if (spec.stages.empty()) return std::nullopt;
  const auto& stage = spec.stages.front();
  auto instances = InstancesOf(spec, 0);
  if (!instances) return std::nullopt;
  std::optional<SpatialCodesInput> out;
  std::size_t j = 0;
  for (const auto& layer : instances->layers)
    for (const auto& instance : layer) {
      SpatialLink link{static_cast<std::uint16_t>(j), {}};
      if (!stage.links.empty()) {
        link = j < stage.links.size() ? stage.links[j] : SpatialLink{};
      }
      ++j;
      // Planar embedding IDs are one codebook, one ID per sequence row.
      if (instance.def && instance.def->kind == "lookup.rows" && instance.params.Flag("planes") &&
          !link.input_port && link.input == 0) {
        const auto entries = static_cast<std::uint64_t>(instance.params.Int("rows"));
        if (out && out->codebooks != 1) return SpatialCodesInput{1, 0, {0}};
        const auto bound = out ? std::min(entries, out->entries) : entries;
        out = SpatialCodesInput{1, bound, {bound}};
        continue;
      }
      if (instance.def == nullptr || instance.def->kind != "lookup.codebook" || link.input_port ||
          link.input != 0)
        continue;
      const auto codebooks = static_cast<std::uint64_t>(instance.params.Int("codebooks"));
      const auto entries = static_cast<std::uint64_t>(instance.params.Int("entries"));
      // Lookups that disagree on the codebooks (or an index past them)
      // give a stage no graph accepts (lookup.codebook's shape refuses it):
      // every code is refused then, never passed unchecked.
      const auto index = static_cast<std::uint64_t>(instance.params.Int("index"));
      if ((out && out->codebooks != codebooks) || index >= codebooks)
        return SpatialCodesInput{codebooks, 0, std::vector<std::uint64_t>(codebooks, 0)};
      if (!out) out = SpatialCodesInput{codebooks, entries, std::vector<std::uint64_t>(codebooks)};
      out->entries = std::min(out->entries, entries);
      auto& bound = out->index_entries[index];
      bound = bound == 0 ? entries : std::min(bound, entries);
    }
  return out;
}

std::optional<SpatialCodesInput> SpatialStagePortCodes(const spec::ModelSpec& spec,
                                                       std::uint16_t port) {
  if (spec.stages.empty() || spec.stages.front().links.empty()) return std::nullopt;
  const auto& stage = spec.stages.front();
  auto instances = InstancesOf(spec, 0);
  if (!instances) return std::nullopt;
  std::optional<SpatialCodesInput> out;
  std::size_t j = 0;
  for (const auto& layer : instances->layers)
    for (const auto& instance : layer) {
      const auto link = j < stage.links.size() ? stage.links[j] : SpatialLink{};
      ++j;
      if (instance.def == nullptr || instance.def->kind != "lookup.codebook" ||
          link.input_port != port)
        continue;
      const auto codebooks = static_cast<std::uint64_t>(instance.params.Int("codebooks"));
      const auto entries = static_cast<std::uint64_t>(instance.params.Int("entries"));
      // Lookups that disagree on the codebooks (or an index past them)
      // give a stage no graph accepts (lookup.codebook's shape refuses it):
      // every code is refused then, never passed unchecked.
      const auto index = static_cast<std::uint64_t>(instance.params.Int("index"));
      if ((out && out->codebooks != codebooks) || index >= codebooks)
        return SpatialCodesInput{codebooks, 0, std::vector<std::uint64_t>(codebooks, 0)};
      if (!out) out = SpatialCodesInput{codebooks, entries, std::vector<std::uint64_t>(codebooks)};
      out->entries = std::min(out->entries, entries);
      auto& bound = out->index_entries[index];
      bound = bound == 0 ? entries : std::min(bound, entries);
    }
  return out;
}

std::optional<std::uint64_t> SpatialStageSampleBlocks(const spec::ModelSpec& spec,
                                                      std::uint16_t port) {
  if (spec.stages.empty() || spec.stages.front().links.empty()) return std::nullopt;
  const auto& stage = spec.stages.front();
  auto instances = InstancesOf(spec, 0);
  if (!instances) return std::nullopt;
  std::optional<std::uint64_t> out;
  std::size_t j = 0;
  for (const auto& layer : instances->layers)
    for (const auto& instance : layer) {
      const auto link = j < stage.links.size() ? stage.links[j] : SpatialLink{};
      ++j;
      if (instance.def == nullptr || instance.def->kind != "sample.rows" ||
          link.auxiliary_port != port)
        continue;
      const auto blocks = static_cast<std::uint64_t>(instance.params.Int("blocks"));
      // Samples that disagree on the port's blocks give a stage no graph
      // accepts (sample.rows' shape refuses one of them).
      if (out && *out != blocks) return std::uint64_t{0};
      out = blocks;
    }
  return out;
}

std::expected<SpatialShape, std::string> InferSpatialStage(const spec::ModelSpec& spec,
                                                           SpatialShape input,
                                                           format::Encoding input_encoding) {
  if (spec.stages.empty()) return std::unexpected("a spatial stage's inference needs a stage");
  const auto& stage = spec.stages.front();
  if (!stage.exports.empty())
    return std::unexpected("a spatial stage's inference reads its last value only");
  auto instances = InstancesOf(spec, 0);
  if (!instances) return std::unexpected(instances.error());
  std::vector<const Instance*> chain;
  for (const auto& layer : instances->layers)
    for (const auto& instance : layer) chain.push_back(&instance);
  if (!stage.links.empty() && stage.links.size() != chain.size())
    return std::unexpected("a spatial stage's links are not one a component");
  std::vector<SpatialShape> inferred{input};
  for (std::size_t j = 0; j < chain.size(); ++j) {
    const auto link =
        stage.links.empty() ? SpatialLink{static_cast<std::uint16_t>(j), {}} : stage.links[j];
    if (link.input_port || link.auxiliary_port || link.carry_port)
      return std::unexpected("a spatial stage's inference reads no host port");
    if (link.input >= inferred.size() || (link.auxiliary && *link.auxiliary >= inferred.size()) ||
        (link.carry && *link.carry >= inferred.size()))
      return std::unexpected("a spatial stage's link reads a later value");
    const auto encoding_of = [&](std::uint16_t value) {
      return value == 0 ? input_encoding : format::Encoding::kF32;
    };
    const auto operand = [&](std::optional<std::uint16_t> value) -> std::optional<SpatialOperand> {
      if (!value) return std::nullopt;
      return SpatialOperand{.shape = inferred[*value], .encoding = encoding_of(*value)};
    };
    auto typed = InferSpatialOutput(
        *chain[j], {.shape = inferred[link.input], .encoding = encoding_of(link.input)},
        operand(link.auxiliary), operand(link.carry));
    if (!typed) return std::unexpected(typed.error());
    inferred.push_back(typed->shape);
  }
  return inferred.back();
}

std::expected<SpatialGraph, std::string> BuildSpatialStep(
    const spec::ModelSpec& spec, std::span<const std::span<const BoundTensor>> tensors,
    std::span<const SpatialOwner> owners, SpatialPayment payment, SpatialBuildOptions options) {
  if (!spec.stages.empty()) {
    if (options.links.empty()) options.links = spec.stages.front().links;
    if (options.exports.empty()) options.exports = spec.stages.front().exports;
  }
  auto metadata = MetadataBound(spec, tensors, owners, options);
  if (!metadata) return std::unexpected(metadata.error());
  if (!payment.charge || !payment.release || !payment.charge(*metadata))
    return std::unexpected("spatial compiler metadata was not funded");
  auto hold = std::make_shared<PaymentOwner>(std::move(payment), *metadata);
  // A borrowed binding (another stage's read-only tensor, options.borrowed)
  // is checked against that stage's tensor as an own one would be
  // (WithBorrowed); the weight visit below turns its marked name back into
  // the holder's stage index and tensor name.
  BorrowedView local;
  std::uint64_t borrowed_bytes = 0;  // the borrowed view's payment (it dies with this call)
  std::vector<std::span<const BoundTensor>> local_tables(tensors.begin(), tensors.end());
  const spec::ModelSpec* used_spec = &spec;
  std::span<const std::span<const BoundTensor>> used_tensors = tensors;
  if (!options.borrowed.empty() && !spec.stages.empty()) {
    const auto own = spec.stages.front().artifact;
    if (own >= tensors.size()) return std::unexpected("spatial stage has no bound tensors");
    auto view = WithBorrowed(spec, tensors[own], options.borrowed);
    if (!view) return std::unexpected(view.error());
    local = std::move(*view);
    borrowed_bytes = 4096 * (local.tensors.size() - tensors[own].size());
    if (!hold->Add(borrowed_bytes)) return std::unexpected("spatial borrowed table was not funded");
    local_tables[own] = local.tensors;
    used_spec = &local.spec;
    used_tensors = local_tables;
  }
  // The holder's stage index and tensor name of a marked part name.
  const auto unmark = [&](std::string& name) -> std::optional<std::uint16_t> {
    if (name.empty() || name.front() != kBorrowedMark) return std::nullopt;
    const auto slash = name.find('/');
    if (slash == std::string::npos) return std::nullopt;
    const auto stage = std::string_view(name).substr(1, slash - 1);
    const auto from =
        std::ranges::find(options.borrowed, stage, &SpatialBuildOptions::Borrowed::stage);
    if (from == options.borrowed.end()) return std::nullopt;
    const auto index = from->index;
    name.erase(0, slash + 1);
    return index;
  };
  auto instances = InstancesOf(*used_spec, 0);
  if (!instances) return std::unexpected(instances.error());
  std::vector<const Instance*> chain;
  for (const auto& layer : instances->layers)
    for (const auto& instance : layer) {
      if (MaxSpatialNodes(*instance.def) == 0 ||
          (instance.def->state && !instance.def->state(instance).tensors.empty()))
        return std::unexpected("a component has no stateless spatial fragment");
      chain.push_back(&instance);
    }
  // Whole-graph inference before builder creation; every edge is owner-local.
  std::uint64_t values = 0;
  std::vector<SpatialOwner> ends;
  for (const auto& owner : owners) {
    auto shape = owner.shape;
    if (__builtin_add_overflow(values, *Values(shape), &values))
      return std::unexpected("spatial reference inventory overflows");
    std::vector<SpatialShape> inferred{shape};
    std::vector<const SpatialInput*> ports;
    for (const auto& port : options.inputs)
      if (port.owner == owner.owner) {
        ports.push_back(&port);
        if (__builtin_add_overflow(values, *Values(port.shape), &values))
          return std::unexpected("spatial reference input inventory overflows");
      }
    for (std::size_t j = 0; j < chain.size(); ++j) {
      const auto link =
          options.links.empty() ? SpatialLink{static_cast<std::uint16_t>(j), {}} : options.links[j];
      const auto* instance = chain[j];
      const auto& def = *instance->def;
      const auto source_shape =
          link.input_port ? ports[*link.input_port]->shape : inferred[link.input];
      format::Encoding source_encoding = format::Encoding::kF32;
      if (link.input_port) {
        source_encoding = ports[*link.input_port]->encoding;
      } else if (link.input == 0) {
        source_encoding = options.input_encoding;
      }
      std::optional<SpatialShape> auxiliary;
      if (link.auxiliary_port) {
        auxiliary = ports[*link.auxiliary_port]->shape;
      } else if (link.auxiliary) {
        auxiliary = inferred[*link.auxiliary];
      }
      format::Encoding auxiliary_encoding = format::Encoding::kF32;
      if (link.auxiliary_port) {
        auxiliary_encoding = ports[*link.auxiliary_port]->encoding;
      } else if (link.auxiliary && *link.auxiliary == 0) {
        auxiliary_encoding = options.input_encoding;
      }
      std::optional<SpatialShape> carry;
      if (link.carry_port) {
        carry = ports[*link.carry_port]->shape;
      } else if (link.carry) {
        carry = inferred[*link.carry];
      }
      format::Encoding carry_encoding = format::Encoding::kF32;
      if (link.carry_port) {
        carry_encoding = ports[*link.carry_port]->encoding;
      } else if (link.carry && *link.carry == 0) {
        carry_encoding = options.input_encoding;
      }
      auto typed = InferSpatialOutput(
          *instance, {.shape = source_shape, .encoding = source_encoding},
          auxiliary
              ? std::optional(SpatialOperand{.shape = *auxiliary, .encoding = auxiliary_encoding})
              : std::nullopt,
          carry ? std::optional(SpatialOperand{.shape = *carry, .encoding = carry_encoding})
                : std::nullopt);
      if (!typed) return std::unexpected(typed.error());
      shape = typed->shape;
      inferred.push_back(shape);
      if (__builtin_add_overflow(values, *Values(shape), &values))
        return std::unexpected("spatial reference inventory overflows");
      std::uint64_t temp = 0ULL;
      if (def.spatial->temporary_values_aux) {
        temp = def.spatial->temporary_values_aux(*instance, source_shape, auxiliary);
      } else if (def.spatial->temporary_values) {
        temp = def.spatial->temporary_values(*instance, source_shape);
      }
      if (__builtin_add_overflow(values, temp, &values))
        return std::unexpected("spatial reference temporary inventory overflows");
    }
    if (options.exports.empty())
      ends.push_back({owner.owner, shape});
    else
      for (const auto value : options.exports) ends.push_back({owner.owner, inferred[value]});
  }
  std::vector<RoleUse> roles;
  auto visited = VisitWeightBindings(
      *used_spec, used_tensors,
      [&](const WeightBindingView& role) -> std::expected<void, std::string> {
        const auto parts = format::PartsOf(role.format);
        bool parts_match = parts && parts->size() == role.parts.size();
        for (std::size_t pi = 0; parts_match && pi < parts->size(); ++pi)
          if ((*parts)[pi].role != role.parts[pi].second) parts_match = false;
        if (role.use_stage != 0 || role.rows_per_token || role.head_rows || !parts_match)
          return std::unexpected("spatial roles need complete encoded source parts");
        std::uint64_t count = 1;
        for (auto n : role.format.shape.ne)
          if (__builtin_mul_overflow(count, n, &count))
            return std::unexpected("spatial source weight value count overflows");
        // Resident source descriptors do not allocate decoded payloads. Keep the
        // activation cap separate; reference copies require checked payment below.
        if (__builtin_add_overflow(values, count, &values))
          return std::unexpected("spatial source/reference inventory overflows");
        auto ref = role.ref;
        ref.stage = options.stage;
        std::vector<std::pair<std::string, format::PartRole>> bound(role.parts.begin(),
                                                                    role.parts.end());
        // A borrowed role's leaf is the holding stage's tensor (its stage
        // index; the reading component's role identity within it).
        if (const auto holder = unmark(bound[0].first)) ref.stage = *holder;
        roles.push_back(
            {role.use_component, role.use_role, ref, role.format, std::move(bound), {}});
        return {};
      });
  if (!visited) return std::unexpected(visited.error());
  // Bound encoded roots, complete reference copies and decoded double work
  // across primitive execution and the independent chain oracle (not GPU VMM).
  std::uint64_t reference_bytes = 0;
  if (options.reference_buffers &&
      (__builtin_mul_overflow(values, std::uint64_t{64}, &reference_bytes) ||
       !hold->Add(reference_bytes)))
    return std::unexpected("spatial graph/reference buffers were not funded");
  std::size_t primitive_count = 0;
  for (const auto* instance : chain) {
    const auto* sp = instance->def->spatial;
    primitive_count += (sp && sp->max_nodes_instance) ? sp->max_nodes_instance(*instance)
                                                      : MaxSpatialNodes(*instance->def);
  }
  // Token rows add their transpose and reshape an owner.
  const auto max_nodes = (owners.size() * (primitive_count + (options.token_rows ? 4 : 1))) +
                         options.inputs.size() + roles.size();
  ir::Builder builder(max_nodes);
  std::vector<StepWeight> weights;
  std::vector<std::uint64_t> parameters{0x5350415449414cULL, 2, owners.size(), chain.size()};
  for (std::size_t j = 0; j < chain.size(); ++j) {
    const auto link =
        options.links.empty() ? SpatialLink{static_cast<std::uint16_t>(j), {}} : options.links[j];
    parameters.push_back(link.input);
    parameters.push_back(link.auxiliary ? *link.auxiliary + 1U : 0U);
  }
  if (!options.exports.empty()) {
    parameters[1] = 3;
    parameters.push_back(options.exports.size());
    for (const auto value : options.exports) parameters.push_back(value);
  }
  const bool extended =
      !options.inputs.empty() || std::ranges::any_of(options.links, [](const auto& link) {
        return link.carry.has_value() || link.carry_port.has_value();
      });
  if (extended) {
    parameters[1] = 4;
    parameters.push_back(options.inputs.size());
    for (const auto& port : options.inputs) {
      parameters.push_back(port.owner);
      parameters.push_back(port.slot);
      parameters.push_back(static_cast<std::uint64_t>(port.encoding));
      for (auto n : {port.shape.width, port.shape.height, port.shape.channels, port.shape.images})
        parameters.push_back(n);
    }
    for (const auto& link : options.links) {
      parameters.push_back(link.input_port ? *link.input_port + 1U : 0U);
      parameters.push_back(link.auxiliary_port ? *link.auxiliary_port + 1U : 0U);
      std::uint64_t carry_param = 0;
      if (link.carry_port) {
        carry_param = (static_cast<std::uint64_t>(*link.carry_port) + 1U) << 32U;
      } else if (link.carry) {
        carry_param = *link.carry + 1U;
      }
      parameters.push_back(carry_param);
    }
  }
  std::vector<SpatialOwner> input_ports;
  for (auto& role : roles) {
    const auto prior =
        std::ranges::find_if(weights, [&](const auto& w) { return w.ref == role.ref; });
    if (prior != weights.end()) {
      if (builder.tensor(prior->tensor).format != role.format || prior->parts != role.parts)
        return std::unexpected("spatial canonical weight identity has conflicting source parts");
      role.tensor = prior->tensor;
    } else {
      role.tensor = builder.Weight(role.format, role.ref);
      weights.push_back({role.tensor, role.ref, role.parts});
    }
  }
  const bool join_single_row_owners =
      owners.size() > 1 && std::ranges::all_of(owners, [](const SpatialOwner& o) {
        return o.shape.width == 1 && o.shape.height == 1 && o.shape.images == 1;
      });
  // For multi-owner multi-pixel stages with identical owner shapes and no
  // per-owner host ports, test whether every component supports batching along
  // the `images` axis (images = owners.size()). When valid, concatenating owners
  // along axis 3 runs the entire stage once — sharing weight reads across all
  // owners and preserving contiguous post-plan fusions (layer_norm_affine,
  // bias_gelu_mul_mat_bias, transpose_add_transpose, flash_attn_ext).
  bool batch_identical_owners =
      owners.size() > 1 && !join_single_row_owners && !options.token_rows &&
      options.inputs.empty() && owners[0].shape.images == 1 &&
      (options.input_encoding == format::Encoding::kF32 ||
       options.input_encoding == format::Encoding::kF16 ||
       options.input_encoding == format::Encoding::kBF16 ||
       options.input_encoding == format::Encoding::kI32) &&
      std::ranges::all_of(owners,
                          [&](const SpatialOwner& o) { return o.shape == owners[0].shape; });
  if (batch_identical_owners) {
    SpatialShape batched = owners[0].shape;
    batched.images = owners.size();
    std::vector<SpatialShape> batched_inferred{batched};
    batched_inferred.reserve(chain.size() + 1);
    for (std::size_t j = 0; j < chain.size(); ++j) {
      const auto link =
          options.links.empty() ? SpatialLink{static_cast<std::uint16_t>(j), {}} : options.links[j];
      if (link.input_port || link.auxiliary_port || link.carry_port) {
        batch_identical_owners = false;
        break;
      }
      const auto enc_of = [&](std::uint16_t v) {
        return v == 0 ? options.input_encoding : format::Encoding::kF32;
      };
      auto typed = InferSpatialOutput(
          *chain[j], {.shape = batched_inferred[link.input], .encoding = enc_of(link.input)},
          link.auxiliary ? std::optional(SpatialOperand{.shape = batched_inferred[*link.auxiliary],
                                                        .encoding = enc_of(*link.auxiliary)})
                         : std::nullopt,
          link.carry ? std::optional(SpatialOperand{.shape = batched_inferred[*link.carry],
                                                    .encoding = enc_of(*link.carry)})
                     : std::nullopt);
      if (!typed) {
        batch_identical_owners = false;
        break;
      }
      batched_inferred.push_back(typed->shape);
    }
    if (batch_identical_owners) {
      const auto check_end = [&](const SpatialShape& s, const SpatialShape& want) {
        return s.width == want.width && s.height == want.height && s.channels == want.channels &&
               s.images == owners.size() && want.images == 1;
      };
      if (options.exports.empty()) {
        batch_identical_owners = check_end(batched_inferred.back(), ends[0].shape);
      } else {
        for (std::size_t e = 0; batch_identical_owners && e < options.exports.size(); ++e) {
          batch_identical_owners = check_end(batched_inferred[options.exports[e]], ends[e].shape);
        }
      }
    }
  }
  if (batch_identical_owners) {
    const std::size_t n_owners = owners.size();
    std::vector<ir::TensorId> owner_inputs;
    owner_inputs.reserve(n_owners);
    for (std::size_t i = 0; i < n_owners; ++i) {
      const auto& owner = owners[i];
      builder.SetOwner(owner.owner);
      owner_inputs.push_back(builder.Input(Format(owner.shape, options.input_encoding)));
      input_ports.push_back(owner);
    }
    builder.SetJoined();
    ir::TensorId batched_in = owner_inputs[0];
    for (std::size_t i = 1; i < n_owners; ++i)
      batched_in = builder.Concat(batched_in, owner_inputs[i], 3);
    SpatialShape batched_shape = owners[0].shape;
    batched_shape.images = n_owners;
    std::vector<SpatialValue> produced{{batched_in, batched_shape}};
    produced.reserve(chain.size() + 1);
    for (std::size_t j = 0; j < chain.size(); ++j) {
      const auto* instance = chain[j];
      const auto link =
          options.links.empty() ? SpatialLink{static_cast<std::uint16_t>(j), {}} : options.links[j];
      builder.SetComponent(instance->index);
      std::array<ir::TensorId, 64> selected{};
      for (const auto& role : roles)
        if (role.component == instance->index) selected.at(role.role) = role.tensor;
      const auto& source = produced[link.input];
      const std::optional<SpatialValue> aux_val =
          link.auxiliary ? std::optional(produced[*link.auxiliary]) : std::nullopt;
      const std::optional<SpatialValue> carry_val =
          link.carry ? std::optional(produced[*link.carry]) : std::nullopt;
      SpatialFragment fragment{builder,
                               *instance,
                               source.tensor,
                               source.shape,
                               std::span(selected).first(instance->def->roles.size()),
                               aux_val,
                               carry_val};
      auto emitted = EmitSpatialFragment(fragment);
      if (!emitted) return std::unexpected(emitted.error());
      produced.push_back(*emitted);
    }
    const auto slice_owner = [&](const SpatialValue& val, std::size_t i) -> ir::TensorId {
      const ir::TensorId cont =
          ir::IsContiguous(builder.tensor(val.tensor)) ? val.tensor : builder.Cont(val.tensor);
      const std::uint64_t elem =
          format::Info(builder.tensor(cont).format.encoding).element_bits / 8;
      const std::uint64_t w = val.shape.width;
      const std::uint64_t h = val.shape.height;
      const std::uint64_t c = val.shape.channels;
      const std::uint64_t img_bytes = w * h * c * elem;
      const std::array<std::uint64_t, 4> strides{elem, w * elem, w * h * elem, img_bytes};
      return builder.Cont(builder.View(cont, ir::ShapeOf({w, h, c, 1}), strides, i * img_bytes));
    };
    for (std::size_t i = 0; i < n_owners; ++i) {
      const auto& owner = owners[i];
      builder.SetOwner(owner.owner);
      if (options.exports.empty()) {
        builder.Output(slice_owner(produced.back(), i));
        parameters.push_back(owner.owner);
        for (auto s : {owner.shape, ends[i].shape})
          for (auto n : {s.width, s.height, s.channels, s.images}) parameters.push_back(n);
      } else {
        parameters.push_back(owner.owner);
        for (auto n :
             {owner.shape.width, owner.shape.height, owner.shape.channels, owner.shape.images})
          parameters.push_back(n);
        for (const auto value : options.exports) {
          const auto& exported = produced[value];
          builder.Output(slice_owner(exported, i));
          for (auto n : {exported.shape.width, exported.shape.height, exported.shape.channels,
                         std::uint64_t{1}})
            parameters.push_back(n);
        }
      }
    }
  } else if (!join_single_row_owners) {
    for (std::size_t i = 0; i < owners.size(); ++i) {
      const auto& owner = owners[i];
      builder.SetOwner(owner.owner);
      auto shape = owner.shape;
      ir::TensorId input;
      if (options.token_rows) {
        // F32 [channels, rows] (a row's channels contiguous) to the channel
        // layout WHCN {1, rows, channels, 1} (a channel's rows contiguous).
        const auto rows = builder.Input(Format({shape.channels, shape.height, 1, 1}));
        input = builder.Reshape(builder.Cont(builder.Permute(rows, {1, 0, 2, 3})),
                                ir::ShapeOf({1, shape.height, shape.channels, 1}));
      } else {
        input = builder.Input(Format(shape, options.input_encoding));
      }
      std::vector<SpatialValue> produced{{input, shape}};
      std::vector<SpatialValue> ports;
      input_ports.push_back(owner);
      for (const auto& port : options.inputs)
        if (port.owner == owner.owner) {
          ports.push_back({builder.Input(Format(port.shape, port.encoding)), port.shape});
          input_ports.push_back({owner.owner, port.shape});
        }
      for (std::size_t j = 0; j < chain.size(); ++j) {
        const auto* instance = chain[j];
        const auto link = options.links.empty() ? SpatialLink{static_cast<std::uint16_t>(j), {}}
                                                : options.links[j];
        builder.SetComponent(instance->index);
        std::array<ir::TensorId, 64> selected{};
        for (const auto& role : roles)
          if (role.component == instance->index) selected.at(role.role) = role.tensor;
        const auto& source = link.input_port ? ports[*link.input_port] : produced[link.input];
        std::optional<SpatialValue> aux_val;
        if (link.auxiliary_port) {
          aux_val = ports[*link.auxiliary_port];
        } else if (link.auxiliary) {
          aux_val = produced[*link.auxiliary];
        }
        std::optional<SpatialValue> carry_val;
        if (link.carry_port) {
          carry_val = ports[*link.carry_port];
        } else if (link.carry) {
          carry_val = produced[*link.carry];
        }
        SpatialFragment fragment{builder,
                                 *instance,
                                 source.tensor,
                                 source.shape,
                                 std::span(selected).first(instance->def->roles.size()),
                                 aux_val,
                                 carry_val};
        auto emitted = EmitSpatialFragment(fragment);
        if (!emitted) return std::unexpected(emitted.error());
        input = emitted->tensor;
        shape = emitted->shape;
        produced.push_back(*emitted);
      }
      if (options.exports.empty()) {
        builder.Output(input);
        parameters.push_back(owner.owner);
        for (auto s : {owner.shape, ends[i].shape})
          for (auto n : {s.width, s.height, s.channels, s.images}) parameters.push_back(n);
      } else {
        parameters.push_back(owner.owner);
        for (auto n :
             {owner.shape.width, owner.shape.height, owner.shape.channels, owner.shape.images})
          parameters.push_back(n);
        for (const auto value : options.exports) {
          const auto& exported = produced[value];
          builder.Output(exported.tensor);
          for (auto n : {exported.shape.width, exported.shape.height, exported.shape.channels,
                         exported.shape.images})
            parameters.push_back(n);
        }
      }
    }
  } else {
    // Multi-owner single-row spatial batch: emit inputs in owner order, then step
    // component by component so identical-shape single-row `projection.spatial`,
    // `norm.layer` (planes), `activation.elementwise`, and `residual.spatial` stay
    // joined as `[C, n_owners]` across owners — reading weights once and avoiding
    // per-op Concat/View/Cont round-trips between consecutive joined ops.
    const std::size_t n_owners = owners.size();
    std::vector<std::vector<SpatialValue>> all_produced(n_owners);
    std::vector<std::vector<SpatialValue>> all_ports(n_owners);
    std::vector<std::optional<ir::TensorId>> joined_values(chain.size() + 1);
    for (std::size_t i = 0; i < n_owners; ++i) {
      const auto& owner = owners[i];
      builder.SetOwner(owner.owner);
      auto shape = owner.shape;
      ir::TensorId input;
      if (options.token_rows) {
        const auto rows = builder.Input(Format({shape.channels, shape.height, 1, 1}));
        input = builder.Reshape(builder.Cont(builder.Permute(rows, {1, 0, 2, 3})),
                                ir::ShapeOf({1, shape.height, shape.channels, 1}));
      } else {
        input = builder.Input(Format(shape, options.input_encoding));
      }
      all_produced[i].push_back({input, shape});
      input_ports.push_back(owner);
      for (const auto& port : options.inputs)
        if (port.owner == owner.owner) {
          all_ports[i].push_back({builder.Input(Format(port.shape, port.encoding)), port.shape});
          input_ports.push_back({owner.owner, port.shape});
        }
    }
    const auto uniform_single_row = [&](std::optional<std::uint16_t> port, std::uint16_t val_idx,
                                        SpatialShape& out_shape) -> bool {
      const auto& s0 = port ? all_ports[0][*port] : all_produced[0][val_idx];
      if (s0.shape.images != 1 || s0.shape.width != 1 || s0.shape.height != 1 ||
          builder.tensor(s0.tensor).format.encoding != format::Encoding::kF32)
        return false;
      for (std::size_t i = 1; i < n_owners; ++i) {
        const auto& si = port ? all_ports[i][*port] : all_produced[i][val_idx];
        if (si.shape != s0.shape ||
            builder.tensor(si.tensor).format.encoding != format::Encoding::kF32)
          return false;
      }
      out_shape = s0.shape;
      return true;
    };
    const auto get_joined = [&](std::optional<std::uint16_t> port, std::uint16_t val_idx,
                                SpatialShape common_shape) -> ir::TensorId {
      if (!port && joined_values[val_idx].has_value()) return *joined_values[val_idx];
      std::vector<ir::TensorId> rows_per_owner;
      rows_per_owner.reserve(n_owners);
      for (std::size_t i = 0; i < n_owners; ++i) {
        builder.SetOwner(owners[i].owner);
        const auto& src = port ? all_ports[i][*port] : all_produced[i][val_idx];
        rows_per_owner.push_back(ChannelRows(builder, src.tensor, common_shape));
      }
      builder.SetJoined();
      ir::TensorId joined = rows_per_owner[0];
      for (std::size_t i = 1; i < n_owners; ++i)
        joined = builder.Concat(joined, rows_per_owner[i], 1);
      if (!port) joined_values[val_idx] = joined;
      return joined;
    };
    const auto publish_joined = [&](std::size_t out_idx, ir::TensorId y_2d,
                                    SpatialShape out_shape) {
      builder.SetJoined();
      const ir::TensorId y_cont =
          ir::IsContiguous(builder.tensor(y_2d)) ? y_2d : builder.Cont(y_2d);
      joined_values[out_idx] = y_cont;
      const std::uint64_t out_c = out_shape.channels;
      const std::uint64_t slice_bytes = out_c * sizeof(float);
      const std::array<std::uint64_t, 4> slice_strides{sizeof(float), slice_bytes, slice_bytes,
                                                       slice_bytes};
      const auto slice_shape = ir::ShapeOf({out_c, 1});
      for (std::size_t i = 0; i < n_owners; ++i) {
        builder.SetOwner(owners[i].owner);
        const auto yi = builder.View(y_cont, slice_shape, slice_strides, i * slice_bytes);
        all_produced[i].push_back({FromChannelRows(builder, yi, out_shape), out_shape});
      }
    };
    for (std::size_t j = 0; j < chain.size(); ++j) {
      const auto* instance = chain[j];
      const auto link =
          options.links.empty() ? SpatialLink{static_cast<std::uint16_t>(j), {}} : options.links[j];
      builder.SetComponent(instance->index);
      std::array<ir::TensorId, 64> selected{};
      for (const auto& role : roles)
        if (role.component == instance->index) selected.at(role.role) = role.tensor;

      SpatialShape common_shape{};
      if (instance->def->kind == "projection.spatial" && instance->def->emit != nullptr &&
          !link.auxiliary && !link.auxiliary_port && !link.carry && !link.carry_port &&
          uniform_single_row(link.input_port, link.input, common_shape)) {
        auto out_shape = InferSpatialShape(*instance, common_shape, std::nullopt);
        if (!out_shape) return std::unexpected(out_shape.error());
        const auto joined = get_joined(link.input_port, link.input, common_shape);
        builder.SetJoined();
        const auto total_rows = static_cast<std::uint32_t>(n_owners);
        StepContext ctx(builder, {SegmentRows{.rows = total_rows, .outputs = total_rows}}, false);
        const auto weight_span = std::span(selected).first(instance->def->roles.size());
        Fragment frag{.b = builder,
                      .instance = *instance,
                      .step = ctx,
                      .stream = joined,
                      .weight = [&](std::uint16_t role) { return weight_span[role]; },
                      .spatial_layout = true,
                      .spatial_images = 1,
                      .carry = {},
                      .side = [](std::string_view) { return ir::TensorId{}; }};
        auto emitted = instance->def->emit(frag);
        if (!emitted) return std::unexpected(emitted.error());
        publish_joined(j + 1, emitted->stream, *out_shape);
        continue;
      }
      if (instance->def->kind == "norm.layer" && instance->params.Flag("planes") &&
          !instance->params.Flag("from_channels") && !link.auxiliary && !link.auxiliary_port &&
          !link.carry && !link.carry_port && selected[1].valid() &&
          uniform_single_row(link.input_port, link.input, common_shape)) {
        const auto joined = get_joined(link.input_port, link.input, common_shape);
        builder.SetJoined();
        const auto as_f32 = [&](ir::TensorId t) {
          return builder.tensor(t).format.encoding == format::Encoding::kF32
                     ? t
                     : builder.Convert(t, format::Encoding::kF32);
        };
        const ir::TensorId w_f32 = as_f32(selected[1]);
        const ir::TensorId b_f32 = selected[0].valid() ? as_f32(selected[0]) : ir::TensorId{};
        auto y = builder.LayerNorm(joined, static_cast<float>(instance->params.Real("eps")));
        y = builder.Mul(y, w_f32);
        if (b_f32.valid()) y = builder.Add(y, b_f32);
        publish_joined(j + 1, y, common_shape);
        continue;
      }
      if (instance->def->kind == "activation.elementwise" && !link.auxiliary &&
          !link.auxiliary_port && !link.carry && !link.carry_port &&
          uniform_single_row(link.input_port, link.input, common_shape)) {
        const auto joined = get_joined(link.input_port, link.input, common_shape);
        builder.SetJoined();
        const SpatialShape joined_shape{common_shape.channels, n_owners, 1, 1};
        SpatialFragment frag{builder, *instance,    joined,      joined_shape,
                             {},      std::nullopt, std::nullopt};
        auto emitted = EmitSpatialFragment(frag);
        if (!emitted) return std::unexpected(emitted.error());
        publish_joined(j + 1, emitted->tensor, common_shape);
        continue;
      }
      if (instance->def->kind == "residual.spatial" && !link.carry && !link.carry_port &&
          (link.auxiliary || link.auxiliary_port) &&
          uniform_single_row(link.input_port, link.input, common_shape)) {
        SpatialShape aux_shape{};
        if (uniform_single_row(link.auxiliary_port, link.auxiliary.value_or(0), aux_shape) &&
            aux_shape == common_shape) {
          const auto lhs = get_joined(link.input_port, link.input, common_shape);
          const auto rhs =
              get_joined(link.auxiliary_port, link.auxiliary.value_or(0), common_shape);
          builder.SetJoined();
          publish_joined(j + 1, builder.Add(lhs, rhs), common_shape);
          continue;
        }
      }

      for (std::size_t i = 0; i < n_owners; ++i) {
        builder.SetOwner(owners[i].owner);
        const auto& source =
            link.input_port ? all_ports[i][*link.input_port] : all_produced[i][link.input];
        std::optional<SpatialValue> aux_val;
        if (link.auxiliary_port) {
          aux_val = all_ports[i][*link.auxiliary_port];
        } else if (link.auxiliary) {
          aux_val = all_produced[i][*link.auxiliary];
        }
        std::optional<SpatialValue> carry_val;
        if (link.carry_port) {
          carry_val = all_ports[i][*link.carry_port];
        } else if (link.carry) {
          carry_val = all_produced[i][*link.carry];
        }
        SpatialFragment fragment{builder,
                                 *instance,
                                 source.tensor,
                                 source.shape,
                                 std::span(selected).first(instance->def->roles.size()),
                                 aux_val,
                                 carry_val};
        auto emitted = EmitSpatialFragment(fragment);
        if (!emitted) return std::unexpected(emitted.error());
        all_produced[i].push_back(*emitted);
      }
    }
    for (std::size_t i = 0; i < n_owners; ++i) {
      const auto& owner = owners[i];
      builder.SetOwner(owner.owner);
      if (options.exports.empty()) {
        builder.Output(all_produced[i].back().tensor);
        parameters.push_back(owner.owner);
        for (auto s : {owner.shape, ends[i].shape})
          for (auto n : {s.width, s.height, s.channels, s.images}) parameters.push_back(n);
      } else {
        parameters.push_back(owner.owner);
        for (auto n :
             {owner.shape.width, owner.shape.height, owner.shape.channels, owner.shape.images})
          parameters.push_back(n);
        for (const auto value : options.exports) {
          const auto& exported = all_produced[i][value];
          builder.Output(exported.tensor);
          for (auto n : {exported.shape.width, exported.shape.height, exported.shape.channels,
                         exported.shape.images})
            parameters.push_back(n);
        }
      }
    }
  }
  if (options.token_rows) parameters.push_back(0x544f4b454e524f57ULL);  // "TOKENROW"
  auto graph = std::move(builder).Finish();
  if (!graph) return std::unexpected(graph.error().detail);
  std::uint64_t sink_bytes = 0;
  if (options.sink_layouts) {
    if (__builtin_mul_overflow(std::uint64_t{graph->nodes().size()}, kSinkNodeBytes, &sink_bytes) ||
        !hold->Add(sink_bytes))
      return std::unexpected("spatial layout sinking metadata was not funded");
    auto sunk = ir::SinkLayouts(*graph);
    if (!sunk) return std::unexpected("layout sinking: " + sunk.error().detail);
    for (auto& weight : weights) {
      weight.tensor = sunk->tensors.at(weight.tensor.v);
      if (!weight.tensor.valid()) return std::unexpected("layout sinking lost a weight");
    }
    *graph = std::move(sunk->graph);
  }
  // The compiler's transient metadata (and the borrowed view) is done: the
  // graph pays for what it keeps. The locals still alive here die before the
  // caller's next charge (a single charging driver).
  const auto paid = *metadata + sink_bytes;
  const auto retained = std::min(
      paid, RetainedBytes(*graph, weights, input_ports.size() + ends.size(), parameters.size()));
  hold->Return(paid - retained + borrowed_bytes);
  return SpatialGraph(std::move(hold), std::move(*graph), std::move(weights),
                      std::move(input_ports), std::move(ends), std::move(parameters), paid,
                      retained, reference_bytes);
}

}  // namespace llmp::components
