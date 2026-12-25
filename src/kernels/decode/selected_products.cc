// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/decode/selected_products.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "base/sha256.h"
#include "kernels/decode/decode_fitq.h"
#include "kernels/decode/fp8_gemm.h"
#include "kernels/decode/i16_products.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/nvfp4_w4a8.h"
#include "kernels/decode/product_rows.h"
#include "kernels/decode/products.h"
#include "kernels/decode/selected_weight.h"
#include "providers/device_runtime.h"

namespace llmp::kernels::decode {
namespace {
using Failure = kernels::KernelFailure;
using Role = format::PartRole;

std::unexpected<Failure> Reject(std::string message) {
  return std::unexpected(Failure{.detail = std::move(message)});
}

using detail::BindWeightParts;
using detail::WeightGeometry;
std::expected<void, Failure> CheckWeight(const SelectedOperand& w, WeightGeometry& out) {
  auto geometry = detail::WeightOf(w);
  if (!geometry) return std::unexpected(geometry.error());
  out = *geometry;
  return {};
}

struct ActivationGeometry {
  TensorRef x;
  TensorRef y;
  StorageType x_type = StorageType::kF32;
  StorageType y_type = StorageType::kF32;
  std::uint64_t k = 0, outputs = 0, rows = 0, batches2 = 1, batches3 = 1;
  std::array<std::int64_t, 4> x_ne{}, y_ne{};
  std::array<std::uint64_t, 4> x_nb{}, y_nb{};
  std::uint64_t x_bytes = 0, y_bytes = 0;
};
// An extra activation operand (XM4: a GLU's up, a residual) as lowering saw it.
struct ExtraActivation {
  TensorRef ref;
  StorageType type = StorageType::kF32;
  std::array<std::int64_t, 4> ne{};
  std::array<std::uint64_t, 4> nb{};
  std::uint64_t bytes = 0;
};
struct SingleGeometry : ActivationGeometry {
  WeightGeometry weight;
  Template tmpl = Template::kVector;
  TensorRef prepared;
  std::array<std::int64_t, 4> p_ne{};
  std::array<std::uint64_t, 4> p_nb{};
  std::uint64_t p_bytes = 0;
  // kFp8GluGemm's up (the input is glu(x, up)) and the fused residual.
  ExtraActivation up{};
  ExtraActivation c{};
  ir::GluParams glu{};
  std::uint32_t x_head_dim = 0;
  std::uint64_t x_head_stride = 0;
  bool bf16_input_truncation = false;
  bool allow_fp8_inputs = false;
  bool require_fp8_inputs = false;
};
bool Fp8Template(Template t) {
  return t == Template::kFp8Gemm || t == Template::kFp8GluGemm || t == Template::kFp8GemmAdd ||
         t == Template::kPreparedFp8Gemm;
}
// NV4P: the declared-W4A4 NVFP4 GEMM's templates, the same geometry.
bool Fp4Template(Template t) {
  return t == Template::kFp4Gemm || t == Template::kFp4GluGemm || t == Template::kFp4GemmAdd ||
         t == Template::kFp4GemmRelu2 || t == Template::kPreparedFp4Gemm;
}
// Either declared-activation GEMM (FP8P/XM4/XM1's block FP8, NV4P's NVFP4).
bool GemmTemplate(Template t) { return Fp8Template(t) || Fp4Template(t); }
bool PreparedGemm(Template t) {
  return t == Template::kPreparedFp8Gemm || t == Template::kPreparedFp4Gemm;
}
bool PreparedFlatRows(Template t) { return PreparedGemm(t) || t == Template::kPreparedQ8Product; }
// A prepared flat-rows product's payload bytes.
std::uint64_t PreparedBytes(Template t, std::uint64_t k, std::uint64_t rows) {
  if (t == Template::kPreparedQ8Product) return ir::Q8PreparedBytes(k, rows);
  return t == Template::kPreparedFp4Gemm ? ir::Fp4PreparedBytes(k, rows)
                                         : ir::Fp8PreparedBytes(k, rows);
}
struct GluGeometry : ActivationGeometry {
  Template tmpl = Template::kVectorGlu;
  WeightGeometry gate;
  WeightGeometry up;
  ir::GluParams glu{};
  TensorRef prepared;
  std::array<std::int64_t, 4> p_ne{};
  std::array<std::uint64_t, 4> p_nb{};
  std::uint64_t p_bytes = 0;
  bool bf16_input_truncation = false;
  bool allow_fp8_inputs = false;
  bool require_fp8_inputs = false;
};
struct MultiGeometry : ActivationGeometry {
  Template tmpl = Template::kVectorMulti;
  std::uint32_t num_projs = 0;
  std::array<WeightGeometry, kMaxMultiVectorProjs> weights;
  std::array<std::uint64_t, kMaxMultiVectorProjs> proj_outputs{};
  std::array<ExtraActivation, kMaxMultiVectorProjs - 1> extra_y{};
  bool bf16_input_truncation = false;
};
bool InputRows(const ir::TensorDesc& desc) {
  return ProductRowsExtent(desc.shape().ne, desc.nb).has_value();
}
bool Matches(const ir::TensorDesc& desc, const TensorFacts& facts) {
  return SameLiveGeometry(desc.shape().ne, desc.nb, facts.ne, facts.nb);
}
void Remember(ActivationGeometry& g, const TensorFacts& x, const TensorFacts& y) {
  g.x_type = x.type;
  g.y_type = y.type;
  g.x_ne = x.ne;
  g.y_ne = y.ne;
  g.x_nb = x.nb;
  g.y_nb = y.nb;
  if (x.type == StorageType::kBF16) {
    g.x_bytes = sizeof(std::uint16_t);
    for (const auto n : x.ne)
      if (n <= 0 || __builtin_mul_overflow(g.x_bytes, static_cast<std::uint64_t>(n), &g.x_bytes)) {
        g.x_bytes = UINT64_MAX;
        break;
      }
  } else {
    std::array<std::uint64_t, 4> ne{};
    for (std::size_t d = 0; d < 4; ++d) ne[d] = static_cast<std::uint64_t>(x.ne[d]);
    g.x_bytes = ProductRowsExtent(ne, x.nb).value_or(UINT64_MAX);
  }
  g.y_bytes = y.type == StorageType::kBF16 ? sizeof(std::uint16_t) : sizeof(float);
  for (const auto n : y.ne)
    if (n <= 0 || __builtin_mul_overflow(g.y_bytes, static_cast<std::uint64_t>(n), &g.y_bytes)) {
      g.y_bytes = UINT64_MAX;
      break;
    }
}
// The activations' addresses (x, y), when their descriptors are current and
// still those lowering saw; nothing otherwise.
std::optional<std::array<void*, 2>> CurrentActivations(const ActivationGeometry& g) {
  if (!g.x || !g.y) return std::nullopt;
  const auto x = g.x.facts();
  const auto y = g.y.facts();
  if (!x.current || !y.current || !x.extent || !y.extent || x.type != g.x_type ||
      y.type != g.y_type || x.ne != g.x_ne || y.ne != g.y_ne || x.nb != g.x_nb || y.nb != g.y_nb ||
      *x.extent < g.x_bytes || x.bytes < g.x_bytes || *y.extent < g.y_bytes ||
      y.bytes < g.y_bytes || AddressOf(x) % 16 != 0 || AddressOf(y) % 4 != 0)
    return std::nullopt;
  return std::array{x.data, y.data};
}
// Every operand bound, current, of a representable range, and none
// overlapping another but itself.
std::expected<void, Failure> Disjoint(std::span<const TensorRef> all) {
  for (std::size_t i = 0; i < all.size(); ++i) {
    const auto t = all[i].facts();
    if (!t.current || AddressOf(t) == 0)
      return Reject("selected product requires current physical bindings");
    if (t.bytes > UINT64_MAX - AddressOf(t))
      return Reject("selected product address range overflows");
    for (std::size_t j = 0; j < i; ++j) {
      // Reusing a weight for both GLU operands is legal; an output alias
      // remains illegal even when it reuses the exact same descriptor.
      if (all[i] == all[j] && i + 1 != all.size()) continue;
      const auto other = all[j].facts();
      // So is one stored range read exactly by two input operands (a gate
      // and up bound to one shared input order, docs/artifact-format.md
      // "Shared input orders"): inputs are only read. The output (last)
      // never shares, and a partial overlap stays illegal.
      if (i + 1 != all.size() && AddressOf(t) == AddressOf(other) && t.bytes == other.bytes)
        continue;
      if (AddressOf(t) < AddressOf(other) + other.bytes &&
          AddressOf(other) < AddressOf(t) + t.bytes)
        return Reject("selected product operand ranges overlap");
    }
  }
  return {};
}

using ProductGeometry = std::variant<SingleGeometry, GluGeometry, MultiGeometry>;

std::expected<SingleGeometry, Failure> ShapeSingle(Template tmpl, const ir::Node& node,
                                                   std::span<const SelectedOperand> inputs,
                                                   std::span<const SelectedOperand> outputs) {
  const bool prepared = tmpl == Template::kPreparedI16Product;
  // XM1 / NV4P / Q1_0 Q8: (w, x, prepare_*_rows(x)).
  const bool fp8_rows = PreparedFlatRows(tmpl);
  const bool glu = tmpl == Template::kFp8GluGemm || tmpl == Template::kFp4GluGemm;
  const bool add = tmpl == Template::kFp8GemmAdd || tmpl == Template::kFp4GemmAdd ||
                   tmpl == Template::kVectorAdd;
  const bool relu2 = tmpl == Template::kVectorRelu2 || tmpl == Template::kFp4GemmRelu2;
  const bool hc_mix = tmpl == Template::kDequantGemmHcMix;
  if (glu || add) {
    // XM4: (w, gate, up[, b]) and (w, x, b).
    if (node.key !=
            (glu ? ir::Fused(ir::FusedKind::kGluMatMul) : ir::Fused(ir::FusedKind::kMatMulAdd)) ||
        node.nsrc != inputs.size() || node.nout != 1 || outputs.size() != 1 ||
        (glu ? (inputs.size() != 3 && inputs.size() != 4) : inputs.size() != 3))
      return Reject("selected FP8 GEMM requires its fused GLU or residual product");
  } else if (hc_mix) {
    if (node.key != ir::Fused(ir::FusedKind::kMatMulHcFold) || node.nsrc != 3 || node.nout != 1 ||
        inputs.size() != 3 || outputs.size() != 1)
      return Reject("selected hc_mix requires its three-input fused node");
  } else if (relu2) {
    if (node.key != ir::Fused(ir::FusedKind::kMatMulRelu2) || node.nsrc != 2 || node.nout != 1 ||
        inputs.size() != 2 || outputs.size() != 1)
      return Reject("selected vector relu2 requires its two-input fused node");
  } else if (fp8_rows) {
    const auto want_kind =
        tmpl == Template::kPreparedQ8Product
            ? ir::FusedKind::kPreparedQ8Product
            : (tmpl == Template::kPreparedFp4Gemm ? ir::FusedKind::kPreparedFp4Product
                                                  : ir::FusedKind::kPreparedFp8Product);
    if (node.key != ir::Fused(want_kind) || node.nsrc != 3 || node.nout != 1 ||
        inputs.size() != 3 || outputs.size() != 1)
      return Reject("selected prepared product requires its three-input fused node");
  } else if (node.key != (prepared ? ir::Fused(ir::FusedKind::kPreparedI16Product)
                                   : ir::Primitive(ir::Op::kMatMul)) ||
             node.nsrc != (prepared ? 3 : 2) || node.nout != 1 ||
             inputs.size() != (prepared ? 3U : 2U) || outputs.size() != 1) {
    return Reject("selected product requires one two-input MatMul");
  }
  const auto& w = inputs[0];
  const auto& x = inputs[1];
  const auto& y = outputs[0];

  SingleGeometry g;
  g.tmpl = tmpl;
  auto w_ok = CheckWeight(w, g.weight);
  if (!w_ok) return std::unexpected(w_ok.error());

  g.k = g.weight.format.shape.ne[0];
  if (hc_mix) {
    if (g.weight.format.shape.ne[1] == 0 || (g.weight.format.shape.ne[1] % 128U) != 0)
      return Reject("selected hc_mix weight outputs must be a positive multiple of 128");
    g.outputs = g.weight.format.shape.ne[1] / 4U;
  } else {
    g.outputs = g.weight.format.shape.ne[1];
  }

  const bool affine_bf16_vec =
      tmpl == Template::kVector && DecoderOf(g.weight.format) == DecoderId::kAffineSplit &&
      !g.weight.format.params.f16_activations && !g.weight.format.params.zero_point &&
      g.weight.format.params.bits == 4 &&
      g.weight.format.params.scale == format::AffineScale::kBF16 &&
      (g.weight.format.params.group == 32 || g.weight.format.params.group == 64) && (g.k % 64) == 0;
  const bool bf16_x =
      ((tmpl == Template::kDequantGemm && !g.weight.format.params.f16_activations) || hc_mix ||
       affine_bf16_vec || tmpl == Template::kFp4GluGemm || tmpl == Template::kFp8GluGemm ||
       tmpl == Template::kFp8Gemm || tmpl == Template::kFp8GemmAdd) &&
      x.desc.format.encoding == format::Encoding::kBF16;
  const bool strided_head_x =
      tmpl == Template::kFp8GluGemm && x.desc.format.encoding == format::Encoding::kF32 &&
      x.desc.format.layout == format::Layout::kDense && x.parts.empty() && x.desc.ne(0) != g.k &&
      x.desc.ne(0) > 0 && x.desc.ne(0) % fp8::kGroup == 0 && x.desc.ne(0) * x.desc.ne(1) == g.k &&
      x.desc.ne(3) == 1 && x.desc.nb[0] == sizeof(float) &&
      x.desc.nb[1] >= x.desc.ne(0) * sizeof(float) && x.desc.nb[1] % 16 == 0 &&
      x.desc.nb[2] % 16 == 0 && (x.desc.ne(2) <= 1 || x.desc.nb[2] >= x.desc.ne(1) * x.desc.nb[1]);
  if (bf16_x) {
    if (x.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(x.desc) ||
        !x.parts.empty() || x.desc.ne(0) != g.k ||
        ((tmpl == Template::kFp4GluGemm || tmpl == Template::kFp8GluGemm ||
          tmpl == Template::kFp8Gemm || tmpl == Template::kFp8GemmAdd) &&
         g.k % 8 != 0))
      return Reject("selected product BF16 input x must be contiguous BF16 matching K");
  } else if (strided_head_x) {
    g.x_head_dim = static_cast<std::uint32_t>(x.desc.ne(0));
    g.x_head_stride = x.desc.nb[1] / sizeof(float);
  } else if (x.desc.format.encoding != format::Encoding::kF32 ||
             x.desc.format.layout != format::Layout::kDense || !InputRows(x.desc) ||
             !x.parts.empty() || x.desc.ne(0) != g.k) {
    return Reject("selected product input x must be contiguous F32 matching K");
  }

  const std::uint64_t total_x_elems = ir::Elements(x.desc.shape());
  if (total_x_elems % g.k != 0)
    return Reject("selected product input x elements must be multiple of K");
  g.rows = strided_head_x ? x.desc.ne(2) : x.desc.ne(1);
  g.batches2 = strided_head_x ? 1U : x.desc.ne(2);
  g.batches3 = strided_head_x ? 1U : x.desc.ne(3);

  if (tmpl == Template::kVector || tmpl == Template::kVectorAdd || tmpl == Template::kVectorRelu2 ||
      tmpl == Template::kVectorQ8 || tmpl == Template::kPreparedQ8Product ||
      tmpl == Template::kVectorI16 || tmpl == Template::kPreparedI16Product) {
    const bool is_fitq_vec =
        tmpl == Template::kVector && DecoderOf(g.weight.format) == DecoderId::kFitqTiles;
    const std::uint64_t max_rows = is_fitq_vec ? kMaxFitqRows : kMaxVectorRows;
    if (g.rows < 1 || g.rows > max_rows) {
      return Reject(is_fitq_vec ? "FITQ vector product rows out of range"
                                : "vector product requires 1 to 16 rows");
    }
  } else {
    if (g.rows < 1 || g.rows > kMaxMatrixRows) return Reject("matrix product rows out of range");
  }

  const bool bf16_y_cutlass = (tmpl == Template::kFp4Gemm || tmpl == Template::kPreparedFp4Gemm ||
                               tmpl == Template::kFp4GemmAdd || tmpl == Template::kFp4GemmRelu2 ||
                               tmpl == Template::kFp4GluGemm || tmpl == Template::kFp8Gemm ||
                               tmpl == Template::kPreparedFp8Gemm) &&
                              y.desc.format.encoding == format::Encoding::kBF16;
  const bool bf16_y_dequant = (tmpl == Template::kDequantGemm || hc_mix) &&
                              y.desc.format.encoding == format::Encoding::kBF16 &&
                              !g.weight.format.params.f16_activations &&
                              (((DecoderOf(g.weight.format) == DecoderId::kAffineSplit ||
                                 DecoderOf(g.weight.format) == DecoderId::kAffinePermuted) &&
                                !g.weight.format.params.tensor_scale) ||
                               DecoderOf(g.weight.format) == DecoderId::kNvfp4GgmlBlocks ||
                               ((DecoderOf(g.weight.format) == DecoderId::kNvfp4Split ||
                                 DecoderOf(g.weight.format) == DecoderId::kNvfp4Atoms) &&
                                (g.k % 64) == 0));
  const bool bf16_y_vector = affine_bf16_vec && bf16_x &&
                             y.desc.format.encoding == format::Encoding::kBF16 && g.rows >= 1 &&
                             g.rows <= 4;
  if (affine_bf16_vec && bf16_x && (g.rows < 1 || g.rows > 4)) {
    return Reject("affine BF16 vector product requires 1 to 4 rows");
  }
  const bool bf16_y = bf16_y_cutlass || bf16_y_dequant || bf16_y_vector;
  if ((!bf16_y && y.desc.format.encoding != format::Encoding::kF32) ||
      (bf16_y_cutlass && g.outputs % 8 != 0) || y.desc.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(y.desc) || !y.parts.empty() ||
      y.desc.shape().ne != ir::ShapeOf({g.outputs, g.rows, g.batches2, g.batches3}).ne ||
      ir::Elements(y.desc.shape()) != g.outputs * (total_x_elems / g.k))
    return Reject("selected product output y must be contiguous matching N, rows and encoding");

  const auto arithmetic = glu || add || hc_mix ? ir::ProductArithmetic::kImplementation
                                               : node.Params<ir::ProductParams>().arithmetic;
  if (tmpl == Template::kVectorI16 || prepared) {
    const auto params = node.Params<ir::ProductParams>();
    if (arithmetic != ir::ProductArithmetic::kBlock32I16F32 ||
        params.accumulate != ir::Accumulate::kDefault || params.hint != ir::ProductHint::kNone ||
        DecoderOf(g.weight.format) != DecoderId::kQ8_0Blocks || g.k == 0 || g.k % 32 ||
        g.k >= (1ULL << 30) || g.outputs >= (1ULL << 31) || g.batches2 != 1 || g.batches3 != 1 ||
        g.weight.format.shape.ne[2] != 1 || g.weight.format.shape.ne[3] != 1)
      return Reject("I16 product requires its explicit arithmetic and ordinary 2D Q8 geometry");
  } else if (tmpl == Template::kDequantGemm && !g.weight.format.params.f16_activations) {
    if (arithmetic != ir::ProductArithmetic::kImplementation &&
        arithmetic != ir::ProductArithmetic::kBf16F32)
      return Reject("dequant GEMM supports only implementation or BF16-F32 arithmetic");
  } else if (tmpl == Template::kVector && DecoderOf(g.weight.format) == DecoderId::kAffineSplit &&
             !g.weight.format.params.f16_activations && !g.weight.format.params.zero_point &&
             g.weight.format.params.bits == 4 && arithmetic == ir::ProductArithmetic::kBf16F32) {
    g.bf16_input_truncation = true;
  } else if (arithmetic != ir::ProductArithmetic::kImplementation) {
    return Reject("ordinary decode product does not implement explicit I16 arithmetic");
  }

  g.x = x.tensor;
  g.y = y.tensor;
  if (!g.x || !g.y) return Reject("selected product activation physical geometry differs");
  const auto xf = g.x.facts();
  const auto yf = g.y.facts();
  const StorageType want_x_type = bf16_x ? StorageType::kBF16 : StorageType::kF32;
  const StorageType want_y_type = bf16_y ? StorageType::kBF16 : StorageType::kF32;
  if (xf.type != want_x_type || (bf16_x && !xf.contiguous) || yf.type != want_y_type ||
      !yf.contiguous || !std::cmp_equal(xf.elements, total_x_elems) ||
      !std::cmp_equal(yf.elements, g.outputs * (total_x_elems / g.k)))
    return Reject("selected product activation physical geometry differs");

  Remember(g, xf, yf);
  if (strided_head_x) {
    g.x_bytes = ((g.rows - 1) * x.desc.nb[2]) + ((x.desc.ne(1) - 1) * x.desc.nb[1]) +
                (x.desc.ne(0) * sizeof(float));
  }
  if (!Matches(x.desc, xf) || !Matches(y.desc, yf))
    return Reject("selected product activation dimensions or strides differ");
  if (g.batches2 % g.weight.format.shape.ne[2] || g.batches3 % g.weight.format.shape.ne[3])
    return Reject("selected product weight batches do not broadcast to input");
  if (glu || add) {
    if (g.batches2 != 1 || g.batches3 != 1)
      return Reject("selected FP8 GEMM fusions take one batch of rows");
    // An F32 (or BF16 for FP4 GLU) operand of `like`'s shape.
    const auto extra = [&](const SelectedOperand& o, const ir::TensorDesc& like, bool allow_bf16,
                           bool require_float4_stride,
                           ExtraActivation& out) -> std::expected<void, Failure> {
      const bool is_bf16 = allow_bf16 && o.desc.format.encoding == format::Encoding::kBF16;
      const bool ok_layout =
          (is_bf16 || !require_float4_stride) ? ir::IsContiguous(o.desc) : InputRows(o.desc);
      if ((!is_bf16 && o.desc.format.encoding != format::Encoding::kF32) ||
          o.desc.format.layout != format::Layout::kDense || !o.parts.empty() || !o.tensor ||
          o.desc.shape().ne != like.shape().ne || !ok_layout)
        return Reject("selected GEMM operand must match its partner's shape and encoding");
      out.ref = o.tensor;
      out.type = is_bf16 ? StorageType::kBF16 : StorageType::kF32;
      const auto f = out.ref.facts();
      if (f.type != out.type || !Matches(o.desc, f))
        return Reject("selected GEMM operand physical geometry differs");
      out.ne = f.ne;
      out.nb = f.nb;
      if (is_bf16) {
        out.bytes = ir::Elements(o.desc.shape()) * sizeof(std::uint16_t);
      } else if (!require_float4_stride) {
        out.bytes = ir::Elements(o.desc.shape()) * sizeof(float);
      } else {
        std::array<std::uint64_t, 4> ne{};
        for (std::size_t d = 0; d < 4; ++d) ne[d] = static_cast<std::uint64_t>(f.ne[d]);
        out.bytes = ProductRowsExtent(ne, f.nb).value_or(UINT64_MAX);
      }
      return {};
    };
    if (glu) {
      g.glu = node.Params<ir::GluParams>();
      const bool softcap_ok = g.glu.kind == ir::GluKind::kSwiGluSoftcap &&
                              std::isfinite(g.glu.limit) && g.glu.limit > 0.0f &&
                              std::isfinite(g.glu.up_limit) && g.glu.up_limit > 0.0f;
      const bool kind_ok =
          static_cast<std::uint8_t>(g.glu.kind) <=
              static_cast<std::uint8_t>(ir::GluKind::kSwiGluOai) ||
          softcap_ok || (tmpl == Template::kFp8GluGemm && g.glu.kind == ir::GluKind::kSigmoidMul);
      if (g.glu.swapped || !kind_ok)
        return Reject("selected FP8 GLU GEMM requires a GLU of two sources");
      ir::TensorDesc up_like = x.desc;
      if (strided_head_x) {
        up_like.format.shape = ir::ShapeOf({g.k, g.rows});
        up_like.nb = ir::NaturalStrides(up_like.format);
      }
      if (auto ok = extra(inputs[2], up_like, bf16_x, true, g.up); !ok)
        return std::unexpected(ok.error());
      if ((g.up.type == StorageType::kBF16) != bf16_x)
        return Reject("selected FP4 GLU GEMM gate and up encodings must match");
    }
    if (add || inputs.size() == 4) {
      const bool allow_bf16_c = tmpl == Template::kFp4GemmAdd || tmpl == Template::kFp4GluGemm;
      if (auto ok = extra(inputs.back(), y.desc, allow_bf16_c, GemmTemplate(tmpl), g.c); !ok)
        return std::unexpected(ok.error());
      if (g.c.type == StorageType::kBF16) {
        if (g.outputs % 8 != 0 || g.c.nb[0] != sizeof(std::uint16_t) ||
            (GemmTemplate(tmpl) && g.c.nb[1] % 16 != 0))
          return Reject("selected product BF16 residual rows must be packed BF16 multiples of 8");
      } else {
        if (bf16_y) return Reject("selected product BF16 output does not accept an F32 residual");
        if (g.c.nb[0] != sizeof(float) || (GemmTemplate(tmpl) && g.c.nb[1] % 16 != 0))
          return Reject("selected product residual rows must be packed F32");
      }
    }
  }
  if (hc_mix) {
    const auto fp = node.Params<ir::HcFoldParams>();
    if (fp.streams != 4 || fp.prepared || fp.rounded != bf16_y || !bf16_x || g.batches2 != 1 ||
        g.batches3 != 1 || g.rows < 128)
      return Reject(
          "selected hc_mix requires 4 streams, BF16 inputs, rows >= 128 and matching out");
    const auto& xn = inputs[2];
    if (xn.desc.format.encoding != format::Encoding::kBF16 ||
        xn.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(xn.desc) ||
        !xn.parts.empty() || !xn.tensor ||
        xn.desc.shape().ne != ir::ShapeOf({g.outputs * 4U, g.rows}).ne)
      return Reject("selected hc_mix xn must be contiguous BF16 [4 * width, rows]");
    g.c.ref = xn.tensor;
    g.c.type = StorageType::kBF16;
    const auto xnf = g.c.ref.facts();
    if (xnf.type != StorageType::kBF16 || !xnf.contiguous || !Matches(xn.desc, xnf))
      return Reject("selected hc_mix xn physical geometry differs");
    g.c.ne = xnf.ne;
    g.c.nb = xnf.nb;
    g.c.bytes = ir::Elements(xn.desc.shape()) * sizeof(std::uint16_t);
  }
  if (fp8_rows) {
    const auto& payload = inputs[2];
    g.p_bytes = PreparedBytes(tmpl, g.k, g.rows);
    if (g.batches2 != 1 || g.batches3 != 1 || g.p_bytes == 0 ||
        payload.desc.format.encoding != format::Encoding::kU8 ||
        payload.desc.format.layout != format::Layout::kDense ||
        payload.desc.shape().ne != ir::ShapeOf({g.p_bytes}).ne || !ir::IsContiguous(payload.desc) ||
        !payload.parts.empty() || !payload.tensor)
      return Reject("prepared FP8 rows require one batch and their exact dense byte schema");
    g.prepared = payload.tensor;
    const auto pf = g.prepared.facts();
    if (pf.type != StorageType::kI8 || !pf.contiguous || !Matches(payload.desc, pf))
      return Reject("prepared FP8 rows' physical payload differs");
    g.p_ne = pf.ne;
    g.p_nb = pf.nb;
  }
  if (prepared) {
    const auto& payload = inputs[2];
    g.p_bytes = (g.k / 32) * g.rows * sizeof(i16::I16Block);
    if (payload.desc.format.encoding != format::Encoding::kU8 ||
        payload.desc.format.layout != format::Layout::kDense ||
        payload.desc.shape().ne != ir::ShapeOf({(g.k / 32) * sizeof(i16::I16Block), g.rows}).ne ||
        !ir::IsContiguous(payload.desc) || !payload.parts.empty() || !payload.tensor)
      return Reject("prepared I16 payload requires its exact dense byte schema");
    g.prepared = payload.tensor;
    const auto pf = g.prepared.facts();
    if (pf.type != StorageType::kI8 || !pf.contiguous || !Matches(payload.desc, pf))
      return Reject("prepared I16 physical payload differs");
    g.p_ne = pf.ne;
    g.p_nb = pf.nb;
  }
  return g;
}

std::expected<GluGeometry, Failure> ShapeGlu(Template tmpl, const ir::Node& node,
                                             std::span<const SelectedOperand> inputs,
                                             std::span<const SelectedOperand> outputs) {
  const bool prepared_i16 = tmpl == Template::kPreparedI16ProductGlu;
  if (prepared_i16) {
    if (node.key != ir::Fused(ir::FusedKind::kPreparedI16ProductGlu) || node.nsrc != 4 ||
        node.nout != 1 || inputs.size() != 4 || outputs.size() != 1)
      return Reject("selected prepared_i16_product_glu requires four inputs and one output");
  } else if (node.key != ir::Fused(ir::FusedKind::kMatMulGlu) || node.nsrc != 3 || node.nout != 1 ||
             inputs.size() != 3 || outputs.size() != 1) {
    return Reject("selected vector_glu requires one three-input MatMulGlu");
  }

  auto glu = node.Params<ir::GluParams>();
  const auto& gate_in = glu.swapped ? inputs[1] : inputs[0];
  const auto& up_in = glu.swapped ? inputs[0] : inputs[1];
  glu.swapped = false;

  const auto& x = inputs[2];
  const auto& y = outputs[0];

  GluGeometry g;
  g.tmpl = tmpl;
  g.glu = glu;

  auto gate_ok = CheckWeight(gate_in, g.gate);
  if (!gate_ok) return std::unexpected(gate_ok.error());
  auto up_ok = CheckWeight(up_in, g.up);
  if (!up_ok) return std::unexpected(up_ok.error());

  if (g.gate.format.shape.ne[0] != g.up.format.shape.ne[0] ||
      g.gate.format.shape.ne != g.up.format.shape.ne)
    return Reject("selected vector_glu gate and up weight shapes must match");

  g.k = g.gate.format.shape.ne[0];
  g.outputs = g.gate.format.shape.ne[1];

  if (g.glu.arithmetic == ir::ProductArithmetic::kBf16F32) {
    const auto gd = DecoderOf(g.gate.format);
    const auto ud = DecoderOf(g.up.format);
    const bool affine_bf16 = gd == DecoderId::kAffineSplit && ud == DecoderId::kAffineSplit &&
                             !g.gate.format.params.f16_activations &&
                             !g.up.format.params.f16_activations &&
                             !g.gate.format.params.zero_point && !g.up.format.params.zero_point &&
                             g.gate.format.params.bits == 4 && g.up.format.params.bits == 4;
    const bool nvfp4_dense_glu = tmpl == Template::kDequantGemmGlu && gd == ud &&
                                 (gd == DecoderId::kNvfp4Split || gd == DecoderId::kNvfp4Atoms) &&
                                 !g.gate.format.params.f16_activations &&
                                 !g.up.format.params.f16_activations;
    const bool fp8_dense_glu =
        tmpl == Template::kDequantGemmGlu && gd == ud && gd == DecoderId::kFp8ScaledSplit &&
        !g.gate.format.params.f16_activations && !g.up.format.params.f16_activations;
    if ((tmpl != Template::kVectorGlu && tmpl != Template::kDequantGemmGlu) ||
        (!affine_bf16 && !nvfp4_dense_glu && !fp8_dense_glu))
      return Reject(
          "vector_glu BF16-F32 arithmetic requires 4-bit bias-mode BF16 affine, NVFP4, or FP8 "
          "dense GLU");
    g.bf16_input_truncation = affine_bf16;
  } else if (prepared_i16) {
    if (g.glu.arithmetic != ir::ProductArithmetic::kBlock32I16F32)
      return Reject("prepared_i16_product_glu requires block32_i16_f32 arithmetic");
  } else if (g.glu.arithmetic != ir::ProductArithmetic::kImplementation) {
    return Reject("selected vector_glu does not implement requested product arithmetic");
  }

  const bool dense_glu = tmpl == Template::kDequantGemmGlu;
  const bool bf16_x = dense_glu && x.desc.format.encoding == format::Encoding::kBF16;
  const bool bf16_y = dense_glu && y.desc.format.encoding == format::Encoding::kBF16;
  if ((!bf16_x && x.desc.format.encoding != format::Encoding::kF32) ||
      x.desc.format.layout != format::Layout::kDense ||
      (bf16_x ? !ir::IsContiguous(x.desc) : !InputRows(x.desc)) || !x.parts.empty() ||
      x.desc.ne(0) != g.k)
    return Reject("selected vector_glu input x must be contiguous matching K and encoding");

  const std::uint64_t total_x_elems = ir::Elements(x.desc.shape());
  if (total_x_elems % g.k != 0)
    return Reject("selected vector_glu input x elements must be multiple of K");
  g.rows = x.desc.ne(1);
  g.batches2 = x.desc.ne(2);
  g.batches3 = x.desc.ne(3);

  const std::uint64_t max_rows = dense_glu ? kMaxMatrixRows : kMaxVectorRows;
  if (g.rows < 1 || g.rows > max_rows) return Reject("selected vector_glu rows out of range");

  if ((!bf16_y && y.desc.format.encoding != format::Encoding::kF32) ||
      y.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(y.desc) ||
      !y.parts.empty() ||
      y.desc.shape().ne != ir::ShapeOf({g.outputs, g.rows, g.batches2, g.batches3}).ne ||
      ir::Elements(y.desc.shape()) != g.outputs * (total_x_elems / g.k))
    return Reject("selected vector_glu output y must be contiguous matching N, rows and encoding");

  g.x = x.tensor;
  g.y = y.tensor;
  if (!g.x || !g.y) return Reject("selected vector_glu activation physical geometry differs");
  const auto xf = g.x.facts();
  const auto yf = g.y.facts();
  const StorageType want_x_type = bf16_x ? StorageType::kBF16 : StorageType::kF32;
  const StorageType want_y_type = bf16_y ? StorageType::kBF16 : StorageType::kF32;
  if (xf.type != want_x_type || (bf16_x && !xf.contiguous) || yf.type != want_y_type ||
      !yf.contiguous || !std::cmp_equal(xf.elements, total_x_elems) ||
      !std::cmp_equal(yf.elements, g.outputs * (total_x_elems / g.k)))
    return Reject("selected vector_glu activation physical geometry differs");

  Remember(g, xf, yf);
  if (!Matches(x.desc, xf) || !Matches(y.desc, yf))
    return Reject("selected GLU activation dimensions or strides differ");
  if (x.desc.ne(2) % g.gate.format.shape.ne[2] || x.desc.ne(3) % g.gate.format.shape.ne[3])
    return Reject("selected GLU weight batches do not broadcast to input");
  if (prepared_i16) {
    if (g.batches2 != 1 || g.batches3 != 1 || g.k == 0 || g.k % 32 != 0)
      return Reject("prepared_i16_product_glu requires 2D block-32 activation");
    const auto& p_in = inputs[3];
    g.prepared = p_in.tensor;
    g.p_bytes = (g.k / 32) * ir::kI16PreparedBlockBytes * g.rows;
    if (!g.prepared) return Reject("prepared_i16_product_glu payload is absent");
    const auto pf = g.prepared.facts();
    if (p_in.desc.format.encoding != format::Encoding::kU8 ||
        p_in.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(p_in.desc) ||
        p_in.desc.shape().ne != ir::ShapeOf({(g.k / 32) * ir::kI16PreparedBlockBytes, g.rows}).ne ||
        pf.type != StorageType::kI8 || !pf.contiguous || !Matches(p_in.desc, pf) ||
        pf.bytes < g.p_bytes)
      return Reject("prepared_i16_product_glu payload physical geometry differs");
    g.p_ne = pf.ne;
    g.p_nb = pf.nb;
  }
  return g;
}

std::expected<MultiGeometry, Failure> ShapeMulti(const ir::Node& node,
                                                 std::span<const SelectedOperand> inputs,
                                                 std::span<const SelectedOperand> outputs) {
  if (node.key != ir::Fused(ir::FusedKind::kPreparedProducts) || inputs.size() < 3 ||
      inputs.size() > kMaxMultiVectorProjs + 1 || outputs.size() + 1 != inputs.size())
    return Reject("selected vector_multi requires 2-4 weights plus shared input x");
  const auto num_projs = static_cast<std::uint32_t>(outputs.size());
  const auto& x = inputs[num_projs];
  MultiGeometry g;
  g.num_projs = num_projs;
  ir::ProductParams product_params{};
  if (node.params.size() >= sizeof(ir::ProductParams)) {
    product_params = node.Params<ir::ProductParams>();
    if (product_params.hint != ir::ProductHint::kNone)
      return Reject("selected vector_multi requires ProductHint::kNone");
    if (product_params.arithmetic == ir::ProductArithmetic::kBf16F32) {
      g.bf16_input_truncation = true;
    } else if (product_params.arithmetic != ir::ProductArithmetic::kImplementation) {
      return Reject("selected vector_multi unsupported product arithmetic");
    }
  }
  for (std::uint32_t i = 0; i < num_projs; ++i) {
    if (auto ok = CheckWeight(inputs[i], g.weights[i]); !ok) return std::unexpected(ok.error());
    const auto dec = DecoderOf(g.weights[i].format);
    if (dec != DecoderId::kAffineSplit && dec != DecoderId::kAffinePermuted)
      return Reject("selected vector_multi requires split or permuted_split affine weights");
    if (i > 0 && dec != DecoderOf(g.weights[0].format))
      return Reject("selected vector_multi weights must share affine layout");
    const auto& wp = g.weights[i].format.params;
    const bool ok_group =
        wp.group == 32 || wp.group == 64 || (wp.group >= 128 && (wp.group % 128) == 0);
    if (wp.bits != 4 || !ok_group)
      return Reject(
          "selected vector_multi requires 4-bit affine weights with group 32, 64 or >= 128");
    if ((wp.group == 32 || wp.group == 64) &&
        (!g.bf16_input_truncation || wp.f16_activations || wp.zero_point))
      return Reject("selected vector_multi group=32/64 requires BF16 bias-mode kBf16F32");
    if (g.weights[i].format.shape.ne[2] != 1 || g.weights[i].format.shape.ne[3] != 1)
      return Reject("selected vector_multi requires 2D weights");
    g.proj_outputs[i] = g.weights[i].format.shape.ne[1];
    if (i == 0) {
      g.k = g.weights[0].format.shape.ne[0];
      if (g.k == 0 || (g.k % 512U) != 0U || (g.k % wp.group) != 0U)
        return Reject("selected vector_multi requires K divisible by 512 and group");
      if (g.bf16_input_truncation && (wp.f16_activations || wp.zero_point || wp.fractional_offset))
        return Reject("selected vector_multi kBf16F32 requires BF16 bias-mode affine weights");
    } else {
      const auto& w0p = g.weights[0].format.params;
      if (g.weights[i].format.shape.ne[0] != g.k)
        return Reject("selected vector_multi weights must share K");
      if (wp.group != w0p.group || wp.zero_point != w0p.zero_point ||
          wp.fractional_offset != w0p.fractional_offset || wp.i8_inputs != w0p.i8_inputs ||
          wp.f16_activations != w0p.f16_activations || wp.scale != w0p.scale)
        return Reject("selected vector_multi weights must share affine parameters");
    }
  }
  g.outputs = g.proj_outputs[0];
  if (x.desc.format.encoding != format::Encoding::kF32 ||
      x.desc.format.layout != format::Layout::kDense || !InputRows(x.desc) || !x.parts.empty() ||
      x.desc.ne(0) != g.k || x.desc.ne(2) != 1 || x.desc.ne(3) != 1)
    return Reject("selected vector_multi input x must be 2D F32 matching K");
  g.rows = x.desc.ne(1);
  const std::uint64_t max_multi_rows =
      g.weights[0].format.params.fractional_offset ? kMaxVectorRows : 4U;
  if (g.rows < 1 || g.rows > max_multi_rows)
    return Reject("selected vector_multi rows out of range");
  g.x = x.tensor;
  g.y = outputs[0].tensor;
  if (!g.x || !g.y) return Reject("selected vector_multi activation physical geometry differs");
  const auto xf = g.x.facts();
  const auto y0f = g.y.facts();
  if (xf.type != StorageType::kF32 || y0f.type != StorageType::kF32 || !y0f.contiguous ||
      !Matches(x.desc, xf) || !Matches(outputs[0].desc, y0f) ||
      outputs[0].desc.shape().ne != ir::ShapeOf({g.proj_outputs[0], g.rows, 1, 1}).ne)
    return Reject("selected vector_multi activation geometry mismatch");
  Remember(g, xf, y0f);
  for (std::uint32_t i = 1; i < num_projs; ++i) {
    const auto& yo = outputs[i];
    if (yo.desc.format.encoding != format::Encoding::kF32 ||
        yo.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(yo.desc) ||
        !yo.parts.empty() || !yo.tensor ||
        yo.desc.shape().ne != ir::ShapeOf({g.proj_outputs[i], g.rows, 1, 1}).ne)
      return Reject("selected vector_multi output y geometry mismatch");
    const auto yf = yo.tensor.facts();
    if (yf.type != StorageType::kF32 || !yf.contiguous || !Matches(yo.desc, yf))
      return Reject("selected vector_multi output y physical geometry mismatch");
    auto& e = g.extra_y[i - 1];
    e.ref = yo.tensor;
    e.type = StorageType::kF32;
    e.ne = yf.ne;
    e.nb = yf.nb;
    e.bytes = g.proj_outputs[i] * g.rows * sizeof(float);
  }
  return g;
}

std::uint64_t MatrixAt(const WeightGeometry& w, std::uint64_t b2, std::uint64_t b3,
                       std::uint64_t x2, std::uint64_t x3) {
  const auto w2 = w.format.shape.ne[2];
  const auto w3 = w.format.shape.ne[3];
  return (b2 / (x2 / w2)) + ((b3 / (x3 / w3)) * w2);
}

std::expected<void, Failure> CurrentPrepared(const SingleGeometry& g) {
  if (g.tmpl != Template::kPreparedI16Product && !PreparedFlatRows(g.tmpl)) return {};
  if (!g.prepared) return Reject("prepared payload is absent");
  const auto p = g.prepared.facts();
  const std::uint64_t align = PreparedFlatRows(g.tmpl) ? 16 : alignof(i16::I16Block);
  if (!p.current || !p.extent || p.type != StorageType::kI8 || !p.contiguous || p.ne != g.p_ne ||
      p.nb != g.p_nb || p.bytes < g.p_bytes || *p.extent < g.p_bytes || AddressOf(p) == 0 ||
      AddressOf(p) % align)
    return Reject("prepared payload binding changed");
  std::array<TensorRef, format::PartList::kMax + 3> all{};
  std::size_t count = 0;
  for (std::size_t i = 0; i < g.weight.count; ++i) all[count++] = g.weight.parts[i];
  all[count++] = g.x;
  all[count++] = g.prepared;
  all[count++] = g.y;
  return Disjoint(std::span(all).first(count));
}

// XM4's extra operands' addresses (null where absent), when their
// descriptors are current and still those lowering saw.
std::optional<std::array<const void*, 2>> CurrentExtras(const SingleGeometry& g) {
  std::array<const void*, 2> out{};
  const std::array<const ExtraActivation*, 2> extras{&g.up, &g.c};
  for (std::size_t i = 0; i < 2; ++i) {
    const ExtraActivation& e = *extras[i];
    if (!e.ref) continue;
    const auto f = e.ref.facts();
    if (!f.current || !f.extent || f.type != e.type || f.ne != e.ne || f.nb != e.nb ||
        f.bytes < e.bytes || *f.extent < e.bytes ||
        AddressOf(f) % (GemmTemplate(g.tmpl) ? 16 : 4) != 0)
      return std::nullopt;
    out[i] = f.data;
  }
  return out;
}

class Runtime final : public SelectedLaunch {
 public:
  Runtime(const SelectedSource* owner, providers::NativeStream stream, void* blas)
      : SelectedLaunch(owner, stream), blas(blas) {}
  bool faulted() const override { return failed; }
  bool capturable() const override { return true; }
  std::atomic<bool> failed{false};
  void* blas;  // the step program's cuBLAS handle on the stream, or null
};

bool StreamBound(const ProductGeometry& geometry) {
  if (const auto* g = std::get_if<SingleGeometry>(&geometry)) {
    return g->tmpl == Template::kDequantGemm;
  }
  return false;
}

class BoundCall final : public BoundSelectedCall {
 public:
  BoundCall(Runtime& runtime, ProductGeometry geometry, SelectedWorkspace workspace,
            VectorPath vector_path, std::optional<W4A8Input> w4a8)
      : runtime_(runtime),
        geometry_(geometry),
        workspace_(workspace),
        vector_path_(vector_path),
        w4a8_(w4a8) {}

  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    const bool valid_stream = StreamBound(geometry_) ? stream.handle == runtime_.stream().handle
                                                     : runtime_.OwnsStream(stream);
    if (runtime_.failed || !valid_stream)
      return Reject("selected product cannot run on a failed or foreign stream");

    const auto activations =
        std::visit([](const auto& g) { return CurrentActivations(g); }, geometry_);
    if (!activations) return Reject("selected product activation geometry changed");
    void* const x_data = (*activations)[0];
    void* const y_data = (*activations)[1];
    if (std::holds_alternative<SingleGeometry>(geometry_)) {
      const auto& g = std::get<SingleGeometry>(geometry_);
      if (auto valid = CurrentPrepared(g); !valid) return valid;
      const auto extras = CurrentExtras(g);
      if (!extras) return Reject("selected FP8 GEMM operand geometry changed");
      const auto parts = BindWeightParts(g.weight);
      if (!parts) return std::unexpected(parts.error());
      for (std::uint64_t b3 = 0; b3 < g.batches3; ++b3) {
        for (std::uint64_t b2 = 0; b2 < g.batches2; ++b2) {
          const auto offset = ((b3 * g.batches2) + b2) * g.rows;
          const auto range = g.weight.Range(MatrixAt(g.weight, b2, b3, g.batches2, g.batches3));
          const bool bf16_x = g.x_type == StorageType::kBF16;
          const bool bf16_y = g.y_type == StorageType::kBF16;
          const std::byte* x_ptr =
              static_cast<const std::byte*>(x_data) + (b2 * g.x_nb[2]) + (b3 * g.x_nb[3]);
          std::uint64_t x_stride = g.k;
          if (!bf16_x && g.rows != 1) {
            x_stride = (g.x_head_stride != 0 ? g.x_nb[2] : g.x_nb[1]) / sizeof(float);
          }
          Product p{
              .weight = {g.weight.stored_format, std::span(*parts).first(g.weight.count),
                         range.matrix},
              .first = range.first,
              .outputs = g.tmpl == Template::kDequantGemmHcMix ? g.outputs : range.rows,
              .x = bf16_x ? nullptr : reinterpret_cast<const float*>(x_ptr),
              .rows = g.rows,
              .x_stride = x_stride,
              .y = bf16_y ? nullptr : static_cast<float*>(y_data) + (offset * g.outputs),
              .y_stride = g.outputs,
          };
          p.x_head_dim = g.x_head_dim;
          p.x_head_stride = g.x_head_stride;
          if (bf16_x) p.x_bf16 = x_ptr;
          if (bf16_y) p.y_bf16 = static_cast<std::byte*>(y_data) + (offset * g.outputs * 2);
          // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
          // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
          p.scratch = reinterpret_cast<void*>(workspace_.base);  // act-order gathers (D-133)
          p.scratch_bytes = workspace_.bytes;
          p.vector_path = vector_path_;
          p.bf16_input_truncation = g.bf16_input_truncation;
          p.relu2 = g.tmpl == Template::kVectorRelu2 || g.tmpl == Template::kFp4GemmRelu2;
          p.allow_fp8_inputs = g.allow_fp8_inputs;
          p.require_fp8_inputs = g.require_fp8_inputs;
          // XM4's one batch (ShapeSingle): the GLU's up and the residual.
          if (g.up.ref && g.up.type == StorageType::kBF16) {
            p.up_bf16 = (*extras)[0];
            p.up_stride = g.k;
          } else {
            p.up = static_cast<const float*>((*extras)[0]);
            std::uint64_t up_stride = 0;
            if (g.up.ref) up_stride = g.rows == 1 ? g.k : g.up.nb[1] / sizeof(float);
            p.up_stride = up_stride;
          }
          p.glu = g.glu;
          if (g.tmpl == Template::kDequantGemmHcMix) {
            p.hc_normed = (*extras)[1];
          } else if (g.c.ref && g.c.type == StorageType::kBF16) {
            p.c_bf16 = (*extras)[1];
            p.c_stride = g.c.nb[1] / sizeof(std::uint16_t);
          } else {
            p.c = static_cast<const float*>((*extras)[1]);
            p.c_stride = g.c.ref ? g.c.nb[1] / sizeof(float) : 0;
          }
          if (g.tmpl == Template::kPreparedFp8Gemm) {  // XM1: one batch (ShapeSingle)
            const auto* payload = static_cast<const std::byte*>(g.prepared.facts().data);
            p.prepared_codes = payload;
            p.prepared_scales =
                reinterpret_cast<const float*>(payload + ir::Fp8PreparedScalesOffset(g.k, g.rows));
          } else if (g.tmpl == Template::kPreparedFp4Gemm) {  // NV4P: codes, atoms, row scales
            const auto* payload = static_cast<const std::byte*>(g.prepared.facts().data);
            p.prepared_codes = payload;
            p.prepared_scales =
                reinterpret_cast<const float*>(payload + ir::Fp4PreparedScalesOffset(g.k, g.rows));
          }
          Status status;
          if (DecoderOf(g.weight.format) == DecoderId::kFitqTiles) {
            const auto& f = g.weight.stored_format;
            const auto& fp = f.params;
            const auto extents = format::PartsOf(f);
            if (!extents) return Reject("FITQ linear format parts invalid");
            const std::uint64_t matrices = format::Matrices(f);
            const void* codes = nullptr;
            const void* s_row = nullptr;
            const void* in_signs = nullptr;
            const void* out_signs = nullptr;
            for (const auto& ext : extents->parts()) {
              const auto it = std::ranges::find(std::span(*parts).first(g.weight.count), ext.role,
                                                &DevicePart::role);
              if (it == std::span(*parts).first(g.weight.count).end())
                return Reject("FITQ linear weight part missing");
              const std::uint64_t share = ext.bytes / matrices;
              const auto* ptr =
                  static_cast<const std::uint8_t*>(it->address) + (range.matrix * share);
              if (ext.role == Role::kCodes)
                codes = ptr;
              else if (ext.role == Role::kBlockScales)
                s_row = ptr;
              else if (ext.role == Role::kInputSigns)
                in_signs = ptr;
              else if (ext.role == Role::kOutputSigns)
                out_signs = ptr;
            }
            const float unit = fp.fitq_code == format::FitqCode::kPlain8
                                   ? 1.0F
                                   : std::bit_cast<float>(fp.unit_bits);
            const FitqLinearOperands fop{
                .code = fp.fitq_code,
                .scale_dtype = fp.fitq_scale,
                .input_major = fp.fitq_input_major,
                .a16_only = fp.fitq_a16_only,
                .a8_block_size = fp.fitq_a8_block_size,
                .rot_in = fp.rot_in,
                .rot_out = fp.rot_out,
                .unit = unit,
                .n = g.outputs,
                .k = g.k,
                .streams = codes,
                .s_row = s_row,
                .in_signs = in_signs,
                .out_signs = out_signs,
            };
            const std::uint32_t dev_features = execution::FeaturesForArch(AffineDeviceArch());
            // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
            status = RunFitqLinear(fop, p.x, p.rows, p.x_stride, p.y, p.y_stride,
                                   reinterpret_cast<void*>(workspace_.base), workspace_.bytes,
                                   dev_features, stream.handle,
                                   /*force_gemv=*/g.tmpl == Template::kVector);
          } else if (g.tmpl == Template::kVectorI16) {
            // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
            status = i16::Run(p, reinterpret_cast<void*>(workspace_.base), workspace_.bytes,
                              stream.handle);
          } else if (g.tmpl == Template::kPreparedI16Product) {
            status = i16::RunPrepared(p, g.prepared.facts().data, g.p_bytes, stream.handle);
          } else if ((g.tmpl == Template::kVector || g.tmpl == Template::kVectorAdd ||
                      g.tmpl == Template::kVectorRelu2) &&
                     w4a8_) {
            status = RunNvfp4W4A8(p, *w4a8_, stream.handle);
          } else if (g.tmpl == Template::kVector || g.tmpl == Template::kVectorAdd ||
                     g.tmpl == Template::kVectorRelu2) {
            status = RunVector(p, stream.handle);
          } else if (g.tmpl == Template::kVectorQ8) {
            status = RunVectorQ8(p, stream.handle);
          } else if (g.tmpl == Template::kPreparedQ8Product) {
            status = RunPreparedVectorQ8(p, g.prepared.facts().data, g.p_bytes, stream.handle);
          } else if (g.tmpl == Template::kMatrix) {
            status = RunMatrix(p, MatrixPath::kMma, stream.handle);
          } else if (g.tmpl == Template::kMatrixFma) {
            status = RunMatrix(p, MatrixPath::kFma, stream.handle);
          } else if (g.tmpl == Template::kDequantGemm) {
            status = RunDequantGemm(p, runtime_.blas, stream.handle);
          } else if (g.tmpl == Template::kDequantGemmHcMix) {
            status = RunDequantGemmHcMix(p, stream.handle);
          } else if (Fp8Template(g.tmpl)) {
            status = RunFp8Gemm(p, stream.handle);
          } else if (Fp4Template(g.tmpl)) {
            status = RunFp4Gemm(p, stream.handle);
          }
          if (!status) {
            runtime_.failed = true;
            return std::unexpected(
                Failure{.error = KernelError::kUnknown, .detail = status.error()});
          }
        }
      }
    } else if (std::holds_alternative<MultiGeometry>(geometry_)) {
      const auto& g = std::get<MultiGeometry>(geometry_);
      std::array<std::array<DevicePart, format::PartList::kMax>, kMaxMultiVectorProjs> all_parts{};
      MultiProduct p;
      p.num_projs = g.num_projs;
      p.x = static_cast<const float*>(x_data);
      p.rows = g.rows;
      p.x_stride = g.rows == 1 ? g.k : g.x_nb[1] / sizeof(float);
      // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
      p.scratch = reinterpret_cast<void*>(workspace_.base);
      p.scratch_bytes = workspace_.bytes;
      p.bf16_input_truncation = g.bf16_input_truncation;
      for (std::uint32_t i = 0; i < g.num_projs; ++i) {
        const auto parts = BindWeightParts(g.weights[i]);
        if (!parts) return std::unexpected(parts.error());
        all_parts[i] = *parts;
        const auto range = g.weights[i].Range(0);
        p.weights[i] = {g.weights[i].stored_format,
                        std::span(all_parts[i]).first(g.weights[i].count), range.matrix};
        p.first[i] = range.first;
        p.outputs[i] = range.rows;
        p.y_stride[i] = g.proj_outputs[i];
        if (i == 0) {
          p.y[0] = static_cast<float*>(y_data);
        } else {
          const auto& e = g.extra_y[i - 1];
          const auto f = e.ref.facts();
          if (!f.current || !f.extent || f.type != e.type || f.ne != e.ne || f.nb != e.nb ||
              f.bytes < e.bytes || *f.extent < e.bytes || AddressOf(f) % 4 != 0)
            return Reject("selected vector_multi output geometry changed");
          p.y[i] = static_cast<float*>(f.data);
        }
      }
      if (auto status = RunVectorMulti(p, stream.handle); !status) {
        runtime_.failed = true;
        return std::unexpected(Failure{.error = KernelError::kUnknown, .detail = status.error()});
      }
    } else {
      const auto& g = std::get<GluGeometry>(geometry_);
      const auto gate_parts = BindWeightParts(g.gate);
      if (!gate_parts) return std::unexpected(gate_parts.error());
      const auto up_parts = BindWeightParts(g.up);
      if (!up_parts) return std::unexpected(up_parts.error());
      for (std::uint64_t b3 = 0; b3 < g.batches3; ++b3) {
        for (std::uint64_t b2 = 0; b2 < g.batches2; ++b2) {
          const auto offset = ((b3 * g.batches2) + b2) * g.rows;
          const auto gate_range = g.gate.Range(MatrixAt(g.gate, b2, b3, g.batches2, g.batches3));
          const auto up_range = g.up.Range(MatrixAt(g.up, b2, b3, g.batches2, g.batches3));
          const bool bf16_x = g.x_type == StorageType::kBF16;
          const bool bf16_y = g.y_type == StorageType::kBF16;
          const std::byte* x_ptr =
              static_cast<const std::byte*>(x_data) + (b2 * g.x_nb[2]) + (b3 * g.x_nb[3]);
          GluProduct p{
              .gate = {g.gate.stored_format, std::span(*gate_parts).first(g.gate.count),
                       gate_range.matrix},
              .gate_first = gate_range.first,
              .up = {g.up.stored_format, std::span(*up_parts).first(g.up.count), up_range.matrix},
              .up_first = up_range.first,
              .outputs = g.outputs,
              .glu = g.glu,
              .x = bf16_x ? nullptr : reinterpret_cast<const float*>(x_ptr),
              .x_bf16 = bf16_x ? static_cast<const void*>(x_ptr) : nullptr,
              .rows = g.rows,
              .x_stride = g.rows == 1 ? g.k : g.x_nb[1] / (bf16_x ? 2U : sizeof(float)),
              .y = bf16_y ? nullptr : static_cast<float*>(y_data) + (offset * g.outputs),
              .y_bf16 = bf16_y ? static_cast<void*>(static_cast<std::byte*>(y_data) +
                                                    (offset * g.outputs * 2U))
                               : nullptr,
              .y_stride = g.outputs,
              // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
              .scratch = reinterpret_cast<void*>(workspace_.base),
              .scratch_bytes = workspace_.bytes,
              .vector_path = vector_path_,
              .bf16_input_truncation = g.bf16_input_truncation,
              .allow_fp8_inputs = g.allow_fp8_inputs,
              .require_fp8_inputs = g.require_fp8_inputs,
          };
          Status status;
          if (g.tmpl == Template::kPreparedI16ProductGlu) {
            if (!g.prepared) return Reject("prepared_i16_product_glu payload is absent");
            const auto pf = g.prepared.facts();
            if (!pf.current || !pf.extent || pf.type != StorageType::kI8 || !pf.contiguous ||
                pf.ne != g.p_ne || pf.nb != g.p_nb || pf.bytes < g.p_bytes ||
                *pf.extent < g.p_bytes || AddressOf(pf) == 0 ||
                AddressOf(pf) % alignof(i16::I16Block) != 0)
              return Reject("prepared_i16_product_glu payload binding changed");
            status = i16::RunPreparedGlu(p, pf.data, g.p_bytes, stream.handle);
          } else if (w4a8_) {
            status = RunNvfp4W4A8Glu(p, *w4a8_, p.scratch, p.scratch_bytes, stream.handle);
          } else if (g.tmpl == Template::kDequantGemmGlu) {
            status = RunDequantGemmGlu(p, stream.handle);
          } else if (g.tmpl == Template::kVectorGluQ8) {
            status = RunVectorGluQ8(p, stream.handle);
          } else {
            status = RunVectorGlu(p, stream.handle);
          }
          if (!status) {
            runtime_.failed = true;
            return std::unexpected(
                Failure{.error = KernelError::kUnknown, .detail = status.error()});
          }
        }
      }
    }
    return {};
  }

  std::size_t PrefetchSpans(std::int64_t max_batch_rows, std::uint64_t max_weight_bytes,
                            std::span<SelectedPrefetchSpan> out) const override {
    if (out.empty() || max_batch_rows <= 0 || max_weight_bytes == 0) {
      return 0;
    }
    constexpr std::uint64_t kMaxTotalWeightBytes = 64ULL << 20;
    std::uint64_t rows = 0;
    std::uint64_t batches2 = 0;
    std::uint64_t batches3 = 0;
    std::array<const WeightGeometry*, kMaxMultiVectorProjs> ws{};
    std::size_t w_count = 0;
    if (const auto* sg = std::get_if<SingleGeometry>(&geometry_)) {
      rows = sg->rows;
      batches2 = sg->batches2;
      batches3 = sg->batches3;
      ws[0] = &sg->weight;
      w_count = 1;
    } else if (const auto* mg = std::get_if<MultiGeometry>(&geometry_)) {
      rows = mg->rows;
      batches2 = mg->batches2;
      batches3 = mg->batches3;
      w_count = std::min<std::size_t>(mg->num_projs, kMaxMultiVectorProjs);
      for (std::size_t i = 0; i < w_count; ++i) {
        ws[i] = &mg->weights[i];
      }
    } else {
      const auto& gg = std::get<GluGeometry>(geometry_);
      rows = gg.rows;
      batches2 = gg.batches2;
      batches3 = gg.batches3;
      ws[0] = &gg.gate;
      ws[1] = &gg.up;
      w_count = 2;
    }
    if (rows < 1 || std::cmp_greater(rows, max_batch_rows) || batches2 != 1 || batches3 != 1 ||
        w_count == 0) {
      return 0;
    }

    const auto is_prefetch_role = [](Role role) {
      return role == Role::kCodes || role == Role::kBlockScales || role == Role::kBiases ||
             role == Role::kZeros || role == Role::kData;
    };

    std::uint64_t total_weight_bytes = 0;
    for (std::size_t w_idx = 0; w_idx < w_count; ++w_idx) {
      const WeightGeometry& w = *ws[w_idx];
      for (std::size_t p_idx = 0; p_idx < w.count; ++p_idx) {
        if (!is_prefetch_role(w.roles[p_idx])) continue;
        if (!w.parts[p_idx]) return 0;
        const auto facts = w.parts[p_idx].facts();
        if (!facts.current || !facts.extent || facts.data == nullptr || facts.bytes == 0 ||
            !facts.contiguous || *facts.extent < facts.bytes) {
          return 0;
        }
        if (facts.bytes > kMaxTotalWeightBytes - total_weight_bytes) {
          return 0;
        }
        total_weight_bytes += facts.bytes;
      }
    }
    if (total_weight_bytes == 0 || total_weight_bytes > kMaxTotalWeightBytes) {
      return 0;
    }

    std::uint64_t remaining = max_weight_bytes;
    std::size_t emitted = 0;
    for (std::size_t w_idx = 0; w_idx < w_count && emitted < out.size() && remaining > 0; ++w_idx) {
      const WeightGeometry& w = *ws[w_idx];
      for (std::size_t p_idx = 0; p_idx < w.count && emitted < out.size() && remaining > 0;
           ++p_idx) {
        if (!is_prefetch_role(w.roles[p_idx])) continue;
        const auto facts = w.parts[p_idx].facts();
        const std::uint64_t take = std::min<std::uint64_t>(facts.bytes, remaining);
        out[emitted++] = SelectedPrefetchSpan{
            .data = facts.data,
            .bytes = static_cast<std::size_t>(take),
        };
        remaining -= take;
      }
    }
    return emitted;
  }

 private:
  Runtime& runtime_;
  ProductGeometry geometry_;
  const SelectedWorkspace workspace_;
  const VectorPath vector_path_;
  const std::optional<W4A8Input> w4a8_;  // the NVFP4 integer forms (XM8c)
};

class Call final : public SelectedCall {
 public:
  Call(const SelectedSource* owner, ProductGeometry geometry, base::Sha256Digest identity,
       std::optional<W4A8Input> w4a8 = std::nullopt)
      : SelectedCall(owner), geometry_(geometry), identity_(identity), w4a8_(w4a8) {}
  bool lane_safe() const override { return !StreamBound(geometry_); }
  std::uint64_t scratch_bytes() const override {
    // The NVFP4 integer forms (XM8c): the quantized input, its block scales
    // and row factors, reused by every batch in turn on the call's stream.
    if (w4a8_)
      return std::visit([](const auto& g) { return Nvfp4W4A8Scratch(g.k, g.rows); }, geometry_);
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_);
        g && DecoderOf(g->weight.format) == DecoderId::kFitqTiles) {
      const auto& fp = g->weight.stored_format.params;
      const bool a16_only = fp.fitq_a16_only || fp.rot_in <= 1U;
      return FitqLinearScratchBytes(g->rows, g->k, fp.fitq_a8_block_size, a16_only, g->outputs);
    }
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_);
        g && g->tmpl == Template::kVectorQ8)
      return VectorQ8Scratch(g->k, g->rows);
    if (const auto* g = std::get_if<GluGeometry>(&geometry_);
        g && g->tmpl == Template::kDequantGemmGlu) {
      const auto gd = DecoderOf(g->gate.format);
      if (gd == DecoderId::kFp8ScaledSplit) {
        if (g->require_fp8_inputs) {
          const std::uint64_t q_bytes = (((g->rows * g->k) + 255U) / 256U) * 256U;
          const std::uint64_t sc_bytes = g->rows * (g->k >> 7U) * sizeof(float);
          return q_bytes + sc_bytes;
        }
        if (g->x_type == StorageType::kBF16) return 0U;
        return (((g->rows * g->k * 2U) + 255U) / 256U) * 256U;
      }
      if (gd == DecoderId::kAffineSplit && g->gate.format.params.fractional_offset &&
          g->gate.format.params.i8_inputs && g->gate.format.params.bits == 4 &&
          g->gate.format.params.group == 256 &&
          g->gate.format.params.scale == format::AffineScale::kF16 && g->k >= 256U &&
          (g->k % 256U) == 0U && g->x_type == StorageType::kF32 && g->y_type == StorageType::kF32 &&
          AffineDeviceHas(execution::kBf16Mma | execution::kInt8Mma | execution::kDp4a)) {
        return FracQ4W4A8ScratchBytes(g->k, g->rows);
      }
      if (g->x_type == StorageType::kBF16) return 0U;
      const std::uint64_t f16_bytes = (((g->rows * g->k * 2U) + 255U) / 256U) * 256U;
      if (gd == DecoderId::kAffinePermuted) {
        return 2U * f16_bytes;
      }
      return f16_bytes;
    }
    if (const auto* g = std::get_if<GluGeometry>(&geometry_);
        g && g->tmpl == Template::kVectorGluQ8)
      return VectorQ8Scratch(g->k, g->rows);
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_);
        g && g->tmpl == Template::kVectorI16)
      return (g->k / 32) * g->rows * sizeof(i16::I16Block);
    // The prefill GEMM (F11-2a): the rounded (or permuted) input and one decoded slice.
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_);
        g && g->tmpl == Template::kDequantGemm) {
      const auto wd = DecoderOf(g->weight.format);
      if (wd == DecoderId::kFp8ScaledSplit) {
        if (g->require_fp8_inputs) {
          const std::uint64_t q_bytes = (((g->rows * g->k) + 255U) / 256U) * 256U;
          const std::uint64_t sc_bytes = g->rows * (g->k >> 7U) * sizeof(float);
          return q_bytes + sc_bytes;
        }
        if (g->x_type == StorageType::kBF16) return 0U;
        return (((g->rows * g->k * 2U) + 255U) / 256U) * 256U;
      }
      if ((wd == DecoderId::kNvfp4Split || wd == DecoderId::kNvfp4Atoms) &&
          !g->weight.format.params.f16_activations && (g->k % 64U) == 0U && g->rows >= 32U) {
        const std::uint32_t dev_features = execution::FeaturesForArch(AffineDeviceArch());
        if ((dev_features & execution::kBf16Mma) != 0U &&
            (dev_features & execution::kHwFp4) == 0U) {
          if (g->x_type == StorageType::kBF16) return 0U;
          return (((g->rows * g->k * 2U) + 255U) / 256U) * 256U;
        }
      }
      if (wd == DecoderId::kAffineSplit && g->weight.format.params.fractional_offset &&
          g->weight.format.params.i8_inputs && g->weight.format.params.bits == 4 &&
          g->weight.format.params.group == 256 &&
          g->weight.format.params.scale == format::AffineScale::kF16 && g->k >= 256U &&
          (g->k % 256U) == 0U && g->x_type == StorageType::kF32 && g->y_type == StorageType::kF32 &&
          AffineDeviceHas(execution::kBf16Mma | execution::kInt8Mma | execution::kDp4a)) {
        return FracQ4W4A8ScratchBytes(g->k, g->rows);
      }
      return DequantGemmScratch(g->k, g->outputs, g->rows, g->x_type == StorageType::kBF16,
                                wd == DecoderId::kAffinePermuted);
    }
    // The block-FP8 prefill GEMM (FP8P): the quantized input, its scales and
    // CUTLASS's workspace.
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_); g && Fp8Template(g->tmpl))
      return Fp8GemmScratch(g->k, g->outputs, g->rows, static_cast<bool>(g->c.ref),
                            g->tmpl == Template::kPreparedFp8Gemm,
                            Fp8TensorScaled(g->weight.stored_format),
                            g->y_type == StorageType::kBF16);
    // NV4P's NVFP4 GEMM: the quantized rows and their alphas (prepared rows:
    // the alphas), then CUTLASS's workspace.
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_); g && Fp4Template(g->tmpl))
      return Fp4GemmScratch(g->k, g->outputs, g->rows, static_cast<bool>(g->c.ref),
                            g->tmpl == Template::kPreparedFp4Gemm, g->y_type == StorageType::kBF16,
                            g->c.ref && g->c.type == StorageType::kBF16,
                            g->tmpl == Template::kFp4GemmRelu2);
    // Affine decode products: an act-order weight's input gathered by the
    // order (D-133), then the tensor-core form's prepared input (F11-2d),
    // reused by every batch in turn on the call's stream.
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_);
        g && (g->tmpl == Template::kVector || g->tmpl == Template::kVectorAdd))
      return AffineVectorScratch(g->weight.format, g->k, g->rows, false);
    if (const auto* g = std::get_if<GluGeometry>(&geometry_); g && g->tmpl == Template::kVectorGlu)
      return AffineVectorScratch(g->gate.format, g->k, g->rows, true);
    if (const auto* g = std::get_if<MultiGeometry>(&geometry_))
      return AffineMultiVectorScratch(g->weights[0].format, g->k, g->rows, g->num_projs);
    if (frac_q4_matrix_w4a8()) {
      const auto& g = std::get<SingleGeometry>(geometry_);
      return FracQ4W4A8ScratchBytes(g.k, g.rows);
    }
    // Act-order weights' other templates (D-133): the gathered input.
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_);
        g && DecoderOf(g->weight.format) == DecoderId::kAffinePermuted)
      return PermutedProductScratch(g->k, g->rows);
    if (const auto* g = std::get_if<GluGeometry>(&geometry_);
        g && DecoderOf(g->gate.format) == DecoderId::kAffinePermuted)
      return PermutedGluScratch(g->k, g->rows);
    return 0;
  }
  bool frac_q4_matrix_w4a8() const {
    const auto* g = std::get_if<SingleGeometry>(&geometry_);
    if (!g || g->tmpl != Template::kMatrix || g->k < 256U || (g->k % 256U) != 0U ||
        g->x_type != StorageType::kF32 || g->y_type != StorageType::kF32) {
      return false;
    }
    const auto& f = g->weight.format;
    return f.encoding == format::Encoding::kAffine && f.layout == format::Layout::kSplit &&
           f.params.bits == 4 && f.params.group == 256 &&
           f.params.scale == format::AffineScale::kF16 && !f.params.zero_point &&
           !f.params.f16_activations && !f.params.tensor_scale && f.params.fractional_offset &&
           f.params.i8_inputs && FracQ4W4A8ScratchBytes(g->k, g->rows) != 0U;
  }
  // An affine weight's vector, vector_add, or vector_glu product (AffineVectorScratch).
  bool affine_vector() const {
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_))
      return (g->tmpl == Template::kVector || g->tmpl == Template::kVectorAdd) &&
             AffineVectorScratch(g->weight.format, g->k, g->rows, false) != 0;
    if (const auto* g = std::get_if<MultiGeometry>(&geometry_))
      return AffineMultiVectorScratch(g->weights[0].format, g->k, g->rows, g->num_projs) != 0;
    const auto& g = std::get<GluGeometry>(geometry_);
    return g.tmpl == Template::kVectorGlu &&
           AffineVectorScratch(g.gate.format, g.k, g.rows, true) != 0;
  }
  bool permuted() const {
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_))
      return DecoderOf(g->weight.format) == DecoderId::kAffinePermuted;
    if (const auto* g = std::get_if<MultiGeometry>(&geometry_))
      return DecoderOf(g->weights[0].format) == DecoderId::kAffinePermuted;
    const auto& g = std::get<GluGeometry>(geometry_);
    return DecoderOf(g.gate.format) == DecoderId::kAffinePermuted;
  }
  std::uint64_t host_bytes() const override { return sizeof(Call) + sizeof(BoundCall) + 128; }
  std::uint64_t launches() const override {
    // The input's quantization and the product.
    if (w4a8_)
      return 2 * std::visit([](const auto& g) { return g.batches2 * g.batches3; }, geometry_);
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_);
        g && DecoderOf(g->weight.format) == DecoderId::kFitqTiles) {
      const auto& fp = g->weight.stored_format.params;
      const bool a8 = !fp.fitq_a16_only && fp.rot_in > 1U;
      const bool separate_quant = a8 && fp.fitq_a8_block_size == 0U &&
                                  !(fp.rot_in >= 128U && fp.rot_in <= 4096U && fp.rot_in == g->k);
      // Plain8 without output rotation streams whole rows. With rotation,
      // count the vector-aligned case (alignment is known only at bind).
      const bool split =
          a8 && g->rows == 1 &&
          (fp.fitq_code != format::FitqCode::kPlain8 ||
           (fp.rot_out > 1U && g->k % 16U == 0U && fp.fitq_a8_block_size % 16U == 0U)) &&
          FitqGemvSplitKFactor(g->outputs, g->k, fp.fitq_a8_block_size,
                               fp.rot_out == 64U ? 64U : 128U) > 1U;
      return (2U + separate_quant + split) * g->batches2 * g->batches3;
    }
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_);
        g && g->tmpl == Template::kVectorQ8)
      return 2 * g->batches2 * g->batches3;
    if (const auto* g = std::get_if<GluGeometry>(&geometry_);
        g && g->tmpl == Template::kDequantGemmGlu) {
      const auto gd = DecoderOf(g->gate.format);
      if (gd == DecoderId::kAffinePermuted) {
        return 3U * g->batches2 * g->batches3;
      }
      return (g->x_type == StorageType::kBF16 ? 1U : 2U) * g->batches2 * g->batches3;
    }
    if (const auto* g = std::get_if<GluGeometry>(&geometry_);
        g && g->tmpl == Template::kVectorGluQ8)
      return 2 * g->batches2 * g->batches3;
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_);
        g && g->tmpl == Template::kVectorI16)
      return 2;
    if (const auto* g = std::get_if<MultiGeometry>(&geometry_))
      return DecoderOf(g->weights[0].format) == DecoderId::kAffinePermuted ? 3U * g->num_projs : 2U;
    // The input's conversion or permutation (skipped for non-permuted BF16 input), then a decode
    // and a GEMM per slice.
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_);
        g && g->tmpl == Template::kDequantGemm) {
      const std::uint64_t slice = std::max<std::uint64_t>(DequantGemmSlice(g->k, g->outputs), 1);
      const bool skip_input = g->x_type == StorageType::kBF16 &&
                              DecoderOf(g->weight.format) != DecoderId::kAffinePermuted;
      const std::uint64_t conv = skip_input ? 0U : 1U;
      return (conv + (2 * ((g->outputs + slice - 1) / slice))) * g->batches2 * g->batches3;
    }
    // The input's quantization and the GEMM (prepared rows: the GEMM).
    // (NV4P's prepared rows: the alphas, then the GEMM.)
    // A per-tensor FP8 weight adds the call's scale-grid fill (FillScaleGrid).
    if (const auto* g = std::get_if<SingleGeometry>(&geometry_); g && GemmTemplate(g->tmpl))
      return ((g->tmpl == Template::kPreparedFp8Gemm ? 1 : 2) +
              (Fp8Template(g->tmpl) && Fp8TensorScaled(g->weight.stored_format) ? 1 : 0)) *
             g->batches2 * g->batches3;
    if (frac_q4_matrix_w4a8()) {
      const auto& g = std::get<SingleGeometry>(geometry_);
      return (1U + std::max<std::uint64_t>(1U, (g.rows + 15U) / 16U)) * g.batches2 * g.batches3;
    }
    // An act-order product gathers first (a GLU's gate and up each, or
    // once for a shared order: the most); an affine decode product may
    // prepare its input first (F11-2d).
    std::uint64_t gather_launches = 1;
    if (permuted()) {
      gather_launches = std::holds_alternative<GluGeometry>(geometry_) ? 3 : 2;
    }
    const std::uint64_t each = gather_launches + (affine_vector() ? 1 : 0);
    return each * std::visit([](const auto& g) { return g.batches2 * g.batches3; }, geometry_);
  }
  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& implementation, SelectedLaunch& launch,
      SelectedWorkspace workspace) const override {
    if (launch.owner() != owner() || execution::IdentityOf(implementation) != identity_)
      return Reject("selected product source or implementation identity changed");
    const auto bound = decode::Bind(implementation);
    if (!bound) return Reject("selected product declaration has no decoder");

    if (!std::visit([](const auto& g) { return CurrentActivations(g).has_value(); }, geometry_))
      return Reject("selected product activation geometry changed");
    if (std::holds_alternative<SingleGeometry>(geometry_)) {
      const auto& g = std::get<SingleGeometry>(geometry_);
      if (bound->tmpl != g.tmpl || DecoderOf(g.weight.format) != bound->gate)
        return Reject("selected product implementation template mismatch");
      if (auto valid = CurrentPrepared(g); !valid) return std::unexpected(valid.error());
      auto parts = BindWeightParts(g.weight);
      if (!parts) return std::unexpected(parts.error());
      std::array<TensorRef, format::PartList::kMax + 5> all{};
      std::size_t all_count = 0;
      for (std::size_t i = 0; i < g.weight.count; ++i) all[all_count++] = g.weight.parts[i];
      all[all_count++] = g.x;
      if (g.prepared) all[all_count++] = g.prepared;
      if (g.up.ref) all[all_count++] = g.up.ref;
      if (g.c.ref) all[all_count++] = g.c.ref;
      all[all_count++] = g.y;
      if (!CurrentExtras(g)) return Reject("selected FP8 GEMM operand geometry changed");
      if (auto disjoint = Disjoint(std::span(all).first(all_count)); !disjoint)
        return std::unexpected(disjoint.error());
      if (AddressOf(g.x.facts()) % 16 != 0 || AddressOf(g.y.facts()) % 4 != 0)
        return Reject("selected product input or output is misaligned");
      // Prepared FP8 rows may leave no workspace (CUTLASS's alone) to need.
      const bool fitq_tiles = DecoderOf(g.weight.format) == DecoderId::kFitqTiles;
      if (fitq_tiles || g.tmpl == Template::kVectorI16 || g.tmpl == Template::kVectorQ8 ||
          (g.tmpl == Template::kDequantGemm && scratch_bytes() != 0) ||
          (GemmTemplate(g.tmpl) && (g.tmpl != Template::kPreparedFp8Gemm || scratch_bytes())) ||
          permuted() || affine_vector() || frac_q4_matrix_w4a8() || w4a8_) {
        const auto bytes = scratch_bytes();
        const auto workspace_kind = [&]() {
          if (fitq_tiles) return "FITQ linear workspace";
          if (w4a8_) return "NVFP4 integer product workspace";
          if (g.tmpl == Template::kVectorQ8) return "Q8 vector product workspace";
          if (g.tmpl == Template::kDequantGemm) return "affine prefill GEMM workspace";
          if (GemmTemplate(g.tmpl)) return "FP8/FP4 prefill GEMM workspace";
          if (permuted()) return "act-order product workspace";
          if (affine_vector() || frac_q4_matrix_w4a8()) return "affine decode product workspace";
          return "I16 product workspace";
        };
        if (workspace.base == 0 ||
            workspace.base % (w4a8_ ? 256U : std::max<std::uint64_t>(alignof(i16::I16Block), 16)) ||
            workspace.bytes < bytes || bytes > UINT64_MAX - workspace.base) {
          return Reject(
              std::format("{} is absent, misaligned, short or overflows", workspace_kind()));
        }
        for (const auto tensor : std::span(all).first(all_count)) {
          const auto f = tensor.facts();
          if (workspace.base < AddressOf(f) + f.bytes && AddressOf(f) < workspace.base + bytes)
            return Reject(std::format("{} overlaps operands", workspace_kind()));
        }
      }
      if (GemmTemplate(g.tmpl)) {
        bool fits = AddressOf(g.y.facts()) % 16 == 0 && g.outputs % 4 == 0;
        for (std::uint64_t m = 0; fits && m < format::Matrices(g.weight.format); ++m) {
          const auto range = g.weight.Range(m);
          fits = Fp8Template(g.tmpl) ? Fp8GemmFits(g.weight.stored_format, range.first, range.rows)
                                     : Fp4GemmFits(g.weight.stored_format, range.first, range.rows);
        }
        if (!fits)
          return Reject("FP8 prefill GEMM output misaligned or weight geometry unsupported");
      }
      if (w4a8_ && !Nvfp4W4A8Fits(g.weight.stored_format, 0, g.outputs))
        return Reject("NVFP4 integer product weight geometry unsupported");
      if (g.tmpl == Template::kDequantGemm && static_cast<Runtime&>(launch).blas == nullptr)
        return Reject("the affine prefill GEMM needs the step program's cuBLAS handle");
    } else if (std::holds_alternative<MultiGeometry>(geometry_)) {
      const auto& g = std::get<MultiGeometry>(geometry_);
      if (bound->tmpl != Template::kVectorMulti || DecoderOf(g.weights[0].format) != bound->gate)
        return Reject("selected vector_multi implementation template mismatch");
      std::array<TensorRef,
                 (kMaxMultiVectorProjs * format::PartList::kMax) + 1 + kMaxMultiVectorProjs>
          all{};
      std::size_t in_count = 0;
      for (std::uint32_t i = 0; i < g.num_projs; ++i) {
        auto parts = BindWeightParts(g.weights[i]);
        if (!parts) return std::unexpected(parts.error());
        for (std::size_t j = 0; j < g.weights[i].count; ++j)
          all[in_count++] = g.weights[i].parts[j];
      }
      all[in_count++] = g.x;
      if (AddressOf(g.x.facts()) % 16 != 0 || AddressOf(g.y.facts()) % 4 != 0)
        return Reject("selected vector_multi input or output is misaligned");
      std::array<TensorRef, kMaxMultiVectorProjs> ys{};
      ys[0] = g.y;
      for (std::uint32_t i = 1; i < g.num_projs; ++i) {
        ys[i] = g.extra_y[i - 1].ref;
        if (AddressOf(ys[i].facts()) % 4 != 0)
          return Reject("selected vector_multi output is misaligned");
      }
      for (std::uint32_t i = 0; i < g.num_projs; ++i) {
        all[in_count] = ys[i];
        if (auto disjoint = Disjoint(std::span(all).first(in_count + 1)); !disjoint)
          return std::unexpected(disjoint.error());
      }
      for (std::uint32_t i = 0; i < g.num_projs; ++i) {
        const auto fi = ys[i].facts();
        for (std::uint32_t j = 0; j < i; ++j) {
          const auto fj = ys[j].facts();
          if (AddressOf(fi) < AddressOf(fj) + fj.bytes && AddressOf(fj) < AddressOf(fi) + fi.bytes)
            return Reject("selected vector_multi outputs overlap");
        }
      }
      const auto bytes = scratch_bytes();
      if (workspace.base == 0 || workspace.base % 16U != 0 || workspace.bytes < bytes ||
          bytes > UINT64_MAX - workspace.base)
        return Reject("affine vector_multi workspace is absent, misaligned, short or overflows");
      for (std::size_t i = 0; i < in_count; ++i) {
        const auto f = all[i].facts();
        if (workspace.base < AddressOf(f) + f.bytes && AddressOf(f) < workspace.base + bytes)
          return Reject("affine vector_multi workspace overlaps inputs");
      }
      for (std::uint32_t i = 0; i < g.num_projs; ++i) {
        const auto f = ys[i].facts();
        if (workspace.base < AddressOf(f) + f.bytes && AddressOf(f) < workspace.base + bytes)
          return Reject("affine vector_multi workspace overlaps outputs");
      }
    } else {
      const auto& g = std::get<GluGeometry>(geometry_);
      if (bound->tmpl != g.tmpl || DecoderOf(g.gate.format) != bound->gate ||
          DecoderOf(g.up.format) != bound->up)
        return Reject("selected vector_glu implementation template mismatch");
      auto gate_parts = BindWeightParts(g.gate);
      if (!gate_parts) return std::unexpected(gate_parts.error());
      auto up_parts = BindWeightParts(g.up);
      if (!up_parts) return std::unexpected(up_parts.error());
      std::array<TensorRef, 10> all{};
      std::size_t all_count = 0;
      for (std::size_t i = 0; i < g.gate.count; ++i) all[all_count++] = g.gate.parts[i];
      for (std::size_t i = 0; i < g.up.count; ++i) all[all_count++] = g.up.parts[i];
      all[all_count++] = g.x;
      all[all_count++] = g.y;
      if (auto disjoint = Disjoint(std::span(all).first(all_count)); !disjoint)
        return std::unexpected(disjoint.error());
      if (AddressOf(g.x.facts()) % 16 != 0 || AddressOf(g.y.facts()) % 4 != 0)
        return Reject("selected product input or output is misaligned");
      if (w4a8_ && (!Nvfp4W4A8Fits(g.gate.stored_format, 0, g.outputs) ||
                    !Nvfp4W4A8Fits(g.up.stored_format, 0, g.outputs) ||
                    g.gate.stored_format.layout != g.up.stored_format.layout))
        return Reject("NVFP4 integer GLU weight geometry unsupported");
      if (g.tmpl == Template::kVectorGluQ8 ||
          (g.tmpl == Template::kDequantGemmGlu && scratch_bytes() != 0) || permuted() ||
          affine_vector() || w4a8_) {
        const auto bytes = scratch_bytes();
        const auto glu_workspace_kind = [&]() {
          if (w4a8_) return "NVFP4 integer GLU workspace";
          if (g.tmpl == Template::kVectorGluQ8) return "Q8 vector GLU workspace";
          if (g.tmpl == Template::kDequantGemmGlu) return "affine prefill GLU workspace";
          return "affine GLU workspace";
        };
        if (workspace.base == 0 || workspace.base % (w4a8_ ? 256U : 16U) ||
            workspace.bytes < bytes || bytes > UINT64_MAX - workspace.base)
          return Reject(
              std::format("{} is absent, misaligned, short or overflows", glu_workspace_kind()));
        for (const auto tensor : std::span(all).first(all_count)) {
          const auto f = tensor.facts();
          if (workspace.base < AddressOf(f) + f.bytes && AddressOf(f) < workspace.base + bytes)
            return Reject(std::format("{} overlaps operands", glu_workspace_kind()));
        }
      }
    }
    // The `.rows` declarations choose the affine tensor-core form by rows.
    return std::make_unique<BoundCall>(static_cast<Runtime&>(launch), geometry_, workspace,
                                       bound->by_rows ? VectorPath::kAutoRows : VectorPath::kAuto,
                                       w4a8_);
  }

 private:
  ProductGeometry geometry_;
  base::Sha256Digest identity_;
  std::optional<W4A8Input> w4a8_;
};

class Source final : public SelectedSource {
 public:
  explicit Source(std::vector<execution::Implementation> implementations)
      : implementations_(std::move(implementations)) {
    base::Sha256 hash;
    hash.Update("llmp-native-split-products-v1");
    hash.Update(
        "checked-weights;all-decoders;batched-broadcast;vector-vector_glu-matrix-matrix_fma;sealed-"
        "i16-workspace72-align8-two-launches");
    for (const auto& impl : implementations_) {
      const auto implementation = execution::IdentityOf(impl);
      hash.Update(std::as_bytes(std::span(implementation)));
    }
    identity_ = hash.Finish();
  }
  std::vector<execution::Implementation> Implementations() const override {
    return implementations_;
  }
  std::vector<execution::TunedShape> Tuning(std::uint32_t /*device*/) const override { return {}; }
  bool Owns(std::string_view name) const override {
    return std::ranges::any_of(implementations_,
                               [&](const auto& impl) { return impl.name == name; });
  }
  bool LaneSafe(std::string_view name) const override {
    const auto at = std::ranges::find(implementations_, name, &execution::Implementation::name);
    if (at == implementations_.end()) return false;
    const auto bound = decode::Bind(*at);
    if (!bound) return false;
    return bound->tmpl != Template::kDequantGemm;
  }
  std::uint64_t persistent_bytes() const override { return 0; }
  std::optional<base::Sha256Digest> ExecutionIdentity() const override { return identity_; }
  std::expected<std::unique_ptr<SelectedCall>, Failure> Lower(
      const execution::Implementation& implementation, const ir::Node& node,
      std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs) const override {
    const auto at =
        std::ranges::find(implementations_, implementation.name, &execution::Implementation::name);
    if (at == implementations_.end() ||
        execution::IdentityOf(implementation) != execution::IdentityOf(*at))
      return Reject("foreign product declaration");

    const auto bound = decode::Bind(implementation);
    if (!bound) return Reject("product declaration has no decoder");
    if (bound->tmpl == Template::kPreparedI16Product || bound->tmpl == Template::kVector ||
        bound->tmpl == Template::kVectorAdd || bound->tmpl == Template::kVectorRelu2 ||
        bound->tmpl == Template::kVectorQ8 || bound->tmpl == Template::kPreparedQ8Product ||
        bound->tmpl == Template::kVectorI16 || PreparedGemm(bound->tmpl)) {
      auto geom = ShapeSingle(bound->tmpl, node, inputs, outputs);
      if (!geom) return std::unexpected(geom.error());
      if (DecoderOf(geom->weight.format) != bound->gate)
        return Reject("product decoder and format differ");
      return std::make_unique<Call>(this, *geom, execution::IdentityOf(implementation),
                                    bound->w4a8);
    }
    if (bound->tmpl == Template::kMatrix) {
      auto geom = ShapeSingle(Template::kMatrix, node, inputs, outputs);
      if (!geom) return std::unexpected(geom.error());
      if (DecoderOf(geom->weight.format) != bound->gate)
        return Reject("product decoder and format differ");
      return std::make_unique<Call>(this, *geom, execution::IdentityOf(implementation));
    }
    if (bound->tmpl == Template::kDequantGemm || bound->tmpl == Template::kDequantGemmHcMix ||
        GemmTemplate(bound->tmpl)) {
      auto geom = ShapeSingle(bound->tmpl, node, inputs, outputs);
      if (!geom) return std::unexpected(geom.error());
      if (DecoderOf(geom->weight.format) != bound->gate)
        return Reject("product decoder and format differ");
      if (bound->tmpl == Template::kDequantGemm && geom->weight.format.params.tensor_scale &&
          bound->gate != DecoderId::kNvfp4Split && bound->gate != DecoderId::kNvfp4Atoms)
        return Reject("dequant gemm: the GEMM applies no tensor scale");
      if (bound->fp8_w8a8 && ((geom->k & 127U) != 0U || !geom->weight.format.params.fp8_inputs))
        return Reject("dequant gemm w8a8: requires K % 128 == 0 and fp8_inputs");
      geom->allow_fp8_inputs = bound->fp8_w8a8;
      geom->require_fp8_inputs = bound->fp8_w8a8;
      return std::make_unique<Call>(this, *geom, execution::IdentityOf(implementation));
    }
    if (bound->tmpl == Template::kMatrixFma) {
      auto geom = ShapeSingle(Template::kMatrixFma, node, inputs, outputs);
      if (!geom) return std::unexpected(geom.error());
      if (DecoderOf(geom->weight.format) != bound->gate)
        return Reject("product decoder and format differ");
      return std::make_unique<Call>(this, *geom, execution::IdentityOf(implementation));
    }
    if (bound->tmpl == Template::kVectorMulti) {
      auto geom = ShapeMulti(node, inputs, outputs);
      if (!geom) return std::unexpected(geom.error());
      if (DecoderOf(geom->weights[0].format) != bound->gate)
        return Reject("vector_multi decoder and format differ");
      return std::make_unique<Call>(this, *geom, execution::IdentityOf(implementation));
    }
    if (bound->tmpl == Template::kVectorGlu || bound->tmpl == Template::kVectorGluQ8 ||
        bound->tmpl == Template::kDequantGemmGlu ||
        bound->tmpl == Template::kPreparedI16ProductGlu) {
      auto geom = ShapeGlu(bound->tmpl, node, inputs, outputs);
      if (!geom) return std::unexpected(geom.error());
      if (DecoderOf(geom->gate.format) != bound->gate || DecoderOf(geom->up.format) != bound->up)
        return Reject("GLU decoder pair and physical operand formats differ");
      if (bound->fp8_w8a8 && ((geom->k & 127U) != 0U || !geom->gate.format.params.fp8_inputs ||
                              !geom->up.format.params.fp8_inputs))
        return Reject("dequant gemm glu w8a8: requires K % 128 == 0 and fp8_inputs");
      geom->allow_fp8_inputs = bound->fp8_w8a8;
      geom->require_fp8_inputs = bound->fp8_w8a8;
      return std::make_unique<Call>(this, *geom, execution::IdentityOf(implementation),
                                    bound->w4a8);
    }
    return Reject("unsupported product implementation name");
  }
  std::expected<std::unique_ptr<SelectedLaunch>, Failure> Launch(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      SelectedWorkspace persistent) const override {
    return LaunchWithBlas(device, execution, stream, persistent, nullptr);
  }
  std::expected<std::unique_ptr<SelectedLaunch>, Failure> LaunchWithBlas(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      SelectedWorkspace persistent, void* blas) const override {
    const auto facts = providers::QueryDeviceFacts(device);
    if (!facts || !CompiledFor(facts->architecture / 10) || persistent.bytes != 0)
      return Reject("selected products device or persistent workspace differs");
    const auto native = execution.Submission(stream);
    if (!native) return Reject(native.error().detail);
    return std::make_unique<Runtime>(this, *native, blas);
  }

 private:
  std::vector<execution::Implementation> implementations_;
  base::Sha256Digest identity_{};
};

}  // namespace

std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string> ProductsSelectedSource(
    std::optional<format::Encoding> encoding) {
  auto implementations = decode::Implementations();
  std::vector<execution::Implementation> matched;
  for (const auto& impl : implementations) {
    const auto bound = decode::Bind(impl);
    if (bound &&
        (bound->tmpl == Template::kPreparedI16Product ||
         bound->tmpl == Template::kPreparedI16ProductGlu || bound->tmpl == Template::kVector ||
         bound->tmpl == Template::kVectorAdd || bound->tmpl == Template::kVectorRelu2 ||
         bound->tmpl == Template::kVectorQ8 || bound->tmpl == Template::kPreparedQ8Product ||
         bound->tmpl == Template::kVectorI16 || bound->tmpl == Template::kVectorGlu ||
         bound->tmpl == Template::kVectorGluQ8 || bound->tmpl == Template::kVectorMulti ||
         bound->tmpl == Template::kMatrix || bound->tmpl == Template::kMatrixFma ||
         bound->tmpl == Template::kDequantGemm || bound->tmpl == Template::kDequantGemmGlu ||
         bound->tmpl == Template::kDequantGemmHcMix || GemmTemplate(bound->tmpl)) &&
        (!encoding || DecoderEncoding(bound->gate) == *encoding)) {
      matched.push_back(impl);
    }
  }
  if (matched.empty())
    return std::unexpected("native split affine products implementations missing");
  return std::make_shared<Source>(std::move(matched));
}

}  // namespace llmp::kernels::decode
