// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/decode/implementations.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/grouped_worklist.h"
#include "kernels/common/nvfp4_gemm_band.h"
#include "kernels/decode/fp4_gemm.h"
#include "kernels/decode/fp8_gemm.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/operand.h"
#include "kernels/decode/product_rows.h"
#include "kernels/decode/products.h"
#include "kernels/decode/sm86_kernels.h"

// The build's part of each identity, from CMakeLists.txt.
#if !defined(LLMP_DECODE_GGML_TREE) || !defined(LLMP_DECODE_SDK) ||             \
    !defined(LLMP_DECODE_TARGET) || !defined(LLMP_DECODE_CUDA_ARCHITECTURES) || \
    !defined(LLMP_DECODE_BUILD_TYPE) || !defined(LLMP_DECODE_SANITIZE)
#error "implementations.cc needs the SDK, target, architectures and build type"
#endif

namespace llmp::kernels::decode {
namespace {

using execution::Capability;
using execution::Implementation;
using execution::OperandRule;

using format::Encoding;
using format::Layout;

#ifdef NDEBUG
constexpr std::string_view kAsserts = "NDEBUG";
#else
constexpr std::string_view kAsserts = "asserts";
#endif
#ifdef _GLIBCXX_ASSERTIONS
constexpr std::string_view kLibraryAsserts = "libstdc++ assertions";
#else
constexpr std::string_view kLibraryAsserts = "no libstdc++ assertions";
#endif

constexpr std::size_t kDecoderCount = static_cast<std::size_t>(DecoderId::kCount);

// Each decoder's encoding and layout, for the operand rules' spans.
constexpr std::array<Encoding, kDecoderCount> kEncodings = {
    Encoding::kBF16,   Encoding::kF16,         Encoding::kQ8_0,        Encoding::kNvfp4,
    Encoding::kNvfp4,  Encoding::kNvfp4,       Encoding::kNvfp4,       Encoding::kMxfp8,
    Encoding::kMxfp8,  Encoding::kMxfp4,       Encoding::kMxfp4,       Encoding::kAffine,
    Encoding::kQ1_0,   Encoding::kIQ1_M,       Encoding::kFp8Scaled,   Encoding::kTQ1_0,
    Encoding::kTQ2_0,  Encoding::kQ8_1,        Encoding::kQ8_K,        Encoding::kPq2_0,
    Encoding::kAffine, Encoding::kExl3Trellis, Encoding::kFitqTrellis, Encoding::kFitqTrellis};
constexpr std::array<Layout, kDecoderCount> kLayouts = {
    Layout::kDense,         Layout::kDense,          Layout::kGgmlBlocks,      Layout::kSplit,
    Layout::kScaleAtoms,    Layout::kRowInterleaved, Layout::kGgmlNvfp4Blocks, Layout::kSplit,
    Layout::kScaleAtoms,    Layout::kSplit,          Layout::kScaleAtoms,      Layout::kSplit,
    Layout::kGgmlBlocks,    Layout::kGgmlBlocks,     Layout::kSplit,           Layout::kGgmlBlocks,
    Layout::kGgmlBlocks,    Layout::kGgmlBlocks,     Layout::kGgmlBlocks,      Layout::kGgmlBlocks,
    Layout::kPermutedSplit, Layout::kSplit,          Layout::kFitqTiles,       Layout::kSplit};
constexpr std::array<Encoding, 1> kF32 = {Encoding::kF32};
constexpr std::array<Encoding, 2> kF32OrBf16 = {Encoding::kF32, Encoding::kBF16};
constexpr std::array<Encoding, 1> kU8 = {Encoding::kU8};
constexpr std::array<Encoding, 1> kI32 = {Encoding::kI32};
constexpr std::array<Layout, 1> kDense = {Layout::kDense};

// The GLUs over two decoders that decode_mixed.cu instantiates.
constexpr std::array<std::array<DecoderId, 2>, 7> kMixedGlu = {{
    {DecoderId::kMxfp8Split, DecoderId::kBf16Dense},
    {DecoderId::kMxfp8Atoms, DecoderId::kBf16Dense},
    {DecoderId::kNvfp4Split, DecoderId::kQ8_0Blocks},
    {DecoderId::kNvfp4Split, DecoderId::kBf16Dense},
    {DecoderId::kMxfp4Split, DecoderId::kBf16Dense},
    {DecoderId::kMxfp4Split, DecoderId::kQ8_0Blocks},
    {DecoderId::kAffineSplit, DecoderId::kBf16Dense},
}};

constexpr std::array<std::string_view, static_cast<std::size_t>(Template::kCount)> kTemplateNames =
    {"vector",
     "vector_glu",
     "matrix",
     "matrix_fma",
     "grouped",
     "rows",
     "vector_i16",
     "prepare_i16",
     "prepared_i16_product",
     "prepared_i16_product_glu",
     "dequant_gemm",
     "dequant_gemm_glu",
     "dequant_gemm_hc_mix",
     "fp8_gemm",
     "fp8_glu_gemm",
     "fp8_gemm_add",
     "prepare_fp8_rows",
     "prepared_fp8_gemm",
     "rms_norm_prepare_fp8",
     "fp4_gemm",
     "fp4_glu_gemm",
     "fp4_gemm_add",
     "fp4_gemm_relu2",
     "prepare_fp4_rows",
     "prepared_fp4_gemm",
     "rms_norm_prepare_fp4",
     "grouped_glu",
     "grouped_combine",
     "vector_q8",
     "vector_glu_q8",
     "prepare_q8_rows",
     "prepared_q8_product",
     "vector_multi",
     "vector_add",
     "vector_relu2"};

bool Dense(DecoderId id) { return id == DecoderId::kBf16Dense || id == DecoderId::kF16Dense; }

OperandRule WeightRule(std::uint8_t operand, DecoderId id) {
  const auto i = static_cast<std::size_t>(id);
  return {.operand = operand,
          .encodings = std::span(kEncodings).subspan(i, 1),
          .layouts = std::span(kLayouts).subspan(i, 1)};
}

OperandRule DenseRule(std::uint8_t operand, std::span<const Encoding> encodings) {
  return {.operand = operand, .encodings = encodings, .layouts = kDense};
}

const execution::OperandFormat* Operand(const execution::CapabilityQuery& q, std::uint8_t index) {
  const auto at = std::ranges::find(q.operands, index, &execution::OperandFormat::operand);
  return at == q.operands.end() ? nullptr : &*at;
}
// Preference only: ordinary capability checks still decide admission.
// Keep F32 vector activations for 1..4 rows of Q8_0 products on INT8-MMA GPUs
// with >= 16 MiB L2 (past 4 rows, tensor-core ggml.mul_mat.mmq is 2.98x faster
// than 4-row-tiled VectorKernel<Q8_0Blocks>; Phase::kScore 5..8-row likelihood
// scoring uses explicitly sealed kBlock32I16F32 via AcceptsI16). On small-L2
// GPUs (< 16 MiB), streaming 2..4 uncompressed F32 activation rows thrashes L2,
// so hand non-row-invariant rows >= 2 off to quantized-Q8_1 INT8 __dp4a
// (VecQ/VecQGlu). Row-invariant plans (D-092 exact verify) keep it through 16
// rows.
std::uint16_t Q8VectorPriority(const execution::CapabilityQuery& q) {
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  constexpr std::uint64_t kSmallL2ThresholdBytes = 16ULL << 20;
  const bool small_l2 = q.l2_cache_bytes > 0U && q.l2_cache_bytes < kSmallL2ThresholdBytes;
  const bool row_ok = q.row_invariant || (small_l2 ? q.rows <= 1 : q.rows <= 4);
  return (q.features & execution::kInt8Mma) != 0U && row_ok && w && x && w->ne[2] == 1 &&
                 w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1
             ? 16
             : 3;
}

bool Packed(const execution::OperandFormat& o, std::uint64_t element) {
  if (!o.memory || o.ne[0] == 0) return true;
  std::uint64_t stride = element;
  for (std::size_t d = 0; d < 4; ++d) {
    if (o.memory->nb[d] != stride || __builtin_mul_overflow(stride, o.ne[d], &stride)) return false;
  }
  return true;
}
bool WeightReadable(const execution::OperandFormat& o) {
  if (!o.memory || !o.ne[0]) return true;
  format::TensorFormat f{.encoding = o.encoding,
                         .params = o.params,
                         .layout = o.layout,
                         .stacked = o.stacked,
                         .shape = {.ne = o.ne, .rank = 4}};
  // Multipart aliases have no physical part-view map in the shared lowering.
  // Native one-part contiguous aliases retain their supported offset semantics.
  if (ir::UnitBytes(f) == 0) {
    if (!o.memory->is_view) return o.memory->view_offset == 0;
    if (o.memory->view_offset != 0 || o.binding.source != execution::OperandSource::kWholeWeight ||
        o.binding.stored.expert_array || o.binding.stored.rank == 0 || o.binding.stored.rank > 2 ||
        o.binding.stored.stacked == 0)
      return false;
    std::uint64_t rows = o.ne[1];
    if (__builtin_mul_overflow(rows, o.ne[2], &rows) ||
        __builtin_mul_overflow(rows, o.ne[3], &rows))
      return false;
    format::TensorFormat stored = f;
    stored.stacked = o.binding.stored.stacked;
    stored.shape = ir::ShapeOf({o.ne[0], rows});
    return ir::RowAddressable(stored) || ir::Fp8BlockRegroupable(stored, f.shape);
  }
  return o.memory->nb == ir::NaturalStrides(f);
}
bool ProductRows(const execution::OperandFormat& o) {
  if (!o.memory || !o.ne[0]) return true;
  return ProductRowsExtent(o.ne, o.memory->nb).has_value();
}
bool AffineBitsSupported(std::uint8_t bits) {
  return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8;
}
bool Accepts(const execution::CapabilityQuery& q, bool allow_bf16_out = false) {
  if (!CompiledFor(q.arch) || q.k >= (1ULL << 30) || q.n >= (1ULL << 31)) return false;
  return std::ranges::all_of(q.operands, [&](const auto& o) {
    if (o.operand < (q.op == ir::Fused(ir::FusedKind::kMatMulGlu) ? 2 : 1) &&
        q.op != ir::Primitive(ir::Op::kMatMulId) &&
        q.op != ir::Fused(ir::FusedKind::kMatMulIdGlu) &&
        q.op != ir::Fused(ir::FusedKind::kMatMulIdCombine) && !WeightReadable(o))
      return false;
    const bool int8_sym_row_group =
        q.op == ir::Primitive(ir::Op::kGetRows) && o.params.bits == 8 && o.params.zero_point &&
        o.params.symmetric && o.params.group >= 16 && o.params.group <= 65535 &&
        (o.params.group % 16 == 0) && (q.k == 0 || q.k % o.params.group == 0);
    if (o.encoding == Encoding::kAffine && o.params.bits != 0 &&
        (!AffineBitsSupported(o.params.bits) ||
         (!int8_sym_row_group && o.params.group != 32 && o.params.group != 64 &&
          o.params.group != 128 && o.params.group != 256) ||
         (o.params.scale != format::AffineScale::kBF16 &&
          o.params.scale != format::AffineScale::kF16 &&
          o.params.scale != format::AffineScale::kF32) ||
         (q.k != 0 && q.k % o.params.group != 0)))
      return false;
    if (o.encoding == Encoding::kFp8Scaled &&
        (o.params.tensor_scale || (o.params.block_rows == 0) != (o.params.block_cols == 0)))
      return false;
    if (o.operand >= execution::kOutputOperand) {
      const bool ok_f32 =
          o.encoding == Encoding::kF32 && o.layout == Layout::kDense && Packed(o, 4);
      const bool ok_bf16_grouped = (q.op == ir::Fused(ir::FusedKind::kMatMulIdGlu) ||
                                    q.op == ir::Primitive(ir::Op::kMatMulId)) &&
                                   o.encoding == Encoding::kBF16 && o.layout == Layout::kDense &&
                                   Packed(o, 2);
      const bool ok_bf16_out = allow_bf16_out && o.encoding == Encoding::kBF16 &&
                               o.layout == Layout::kDense && Packed(o, 2);
      if (!ok_f32 && !ok_bf16_grouped && !ok_bf16_out) return false;
    }
    return true;
  });
}
bool AcceptsProductImpl(const execution::CapabilityQuery& q, bool allow_bf16_out);
bool AcceptsProduct(const execution::CapabilityQuery& q);
bool AffineGroupedPipeFeatures(const execution::OperandFormat& w, std::uint32_t features);
bool AffineDensePipeFeatures(const execution::OperandFormat& w, std::uint32_t features);
// kDequantGemm: the GEMM's output is the plain sum, so only split NVFP4
// (NB-Bolt-74B-SPEED, which folds per-row tensor_scale during BF16 dequant)
// permits tensor-scaled weights; GGML NVFP4 and other decoders keep the tiles.
// GGML NVFP4's form was measured on the GB10 only (Q35PF): elsewhere the tiles.
// Q35PF's pre-registered quality gate on Qwen3.5-4B NVFP4 first gated it off (a hair
// over main's c512/c2048 distances); the Q35-DQ re-gate (docs/experiments/m35-q35dq)
// bounds it by main's own spread over nine runs on fresh rows (kGgmlNvfp4DequantGemm).
constexpr bool kGgmlNvfp4DequantGemm = true;
bool FracQ4W4A8PipeFeatures(const execution::OperandFormat& w, std::uint32_t features);
ir::ProductArithmetic DequantGemmArithmetic(const execution::CapabilityQuery& q) {
  const auto* w = Operand(q, 0);
  if (!w || w->params.f16_activations || w->encoding == Encoding::kFp8Scaled ||
      FracQ4W4A8PipeFeatures(*w, q.features))
    return ir::ProductArithmetic::kImplementation;
  return ir::ProductArithmetic::kBf16F32;
}
bool Fp8Sm86DequantPipeFits(const execution::OperandFormat& w) {
  if (w.encoding != Encoding::kFp8Scaled || w.layout != Layout::kSplit || w.params.tensor_scale)
    return false;
  if (w.ne[0] == 0) return true;
  if ((w.ne[0] % 64U) != 0U || w.stacked == 0U || (w.ne[1] % w.stacked) != 0U) return false;
  const std::uint64_t per_proj = w.ne[1] / w.stacked;
  const bool per_tensor = (per_proj == w.params.block_rows && w.params.block_cols >= w.ne[0]);
  const bool block128 =
      (!per_tensor && w.params.block_rows == 128U && w.params.block_cols == 128U &&
       (per_proj & 127U) == 0U && (w.ne[0] & 127U) == 0U);
  return per_tensor || block128;
}
bool Fp8W8A8KOk(const execution::OperandFormat& w, std::uint64_t k) {
  if (k == 0U) return true;
  const bool per_tensor = w.stacked != 0U && (w.ne[1] % w.stacked) == 0U &&
                          (w.ne[1] / w.stacked) == w.params.block_rows &&
                          w.params.block_cols >= w.ne[0];
  return (k & (per_tensor ? 63U : 127U)) == 0U;
}
bool Fp8NativeGemmTakes(const execution::CapabilityQuery& q) {
  constexpr std::uint32_t kTmaFp8 = execution::kHwFp8 | execution::kTma;
  return CompiledForBlockScaledMma(q.arch) && (q.features & kTmaFp8) == kTmaFp8 &&
         q.rows >= kFp8GemmMinRows;
}
bool Fp8DeclaredGemmTakes(const execution::CapabilityQuery& q, const execution::OperandFormat& w) {
  if (!fp8::Available() || !Fp8NativeGemmTakes(q) || w.encoding != Encoding::kFp8Scaled ||
      w.layout != Layout::kSplit || !w.params.fp8_inputs) {
    return false;
  }
  if (!q.policy.options || !std::ranges::contains(*q.policy.options, execution::kDeclaredFp8Inputs))
    return false;
  if (w.ne[0] == 0U) return true;
  format::TensorFormat f{.encoding = w.encoding, .params = w.params, .layout = w.layout};
  f.shape = ir::ShapeOf({w.ne[0], w.ne[1]});
  f.stacked = w.stacked;
  return Fp8GemmFits(f, 0U, w.ne[1]);
}
bool AcceptsDequantGemmImpl(const execution::CapabilityQuery& q, std::uint64_t non_pipe_min_rows) {
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* y = Operand(q, execution::kOutputOperand);
  const bool bf16_y = y != nullptr && y->encoding == Encoding::kBF16;
  const bool has_bf16_mma = (q.features & execution::kBf16Mma) != 0U;
  const bool has_f16_mma = (q.features & execution::kF16Mma) != 0U;
  if (!has_bf16_mma && !has_f16_mma) return false;
  if (w != nullptr) {
    if (w->encoding == Encoding::kFp8Scaled) {
      if (!has_bf16_mma || !Fp8Sm86DequantPipeFits(*w)) {
        return false;
      }
    }
    const bool nvfp4_split_or_atoms =
        w->encoding == Encoding::kNvfp4 &&
        (w->layout == Layout::kSplit || w->layout == Layout::kScaleAtoms);
    if (w->params.tensor_scale && !nvfp4_split_or_atoms) return false;
    if (w->layout == Layout::kGgmlNvfp4Blocks && (!kGgmlNvfp4DequantGemm || !has_bf16_mma))
      return false;
    if (nvfp4_split_or_atoms && (w->params.f16_activations || Nvfp4DeclaredGemmTakes(q, *w)))
      return false;
  }
  const bool nvfp4_bf16_pipe =
      w != nullptr && CompiledFor(q.arch, execution::kBf16Mma) && has_bf16_mma &&
      (q.features & execution::kHwFp4) == 0U && w->encoding == Encoding::kNvfp4 &&
      (w->layout == Layout::kSplit || w->layout == Layout::kScaleAtoms) &&
      !w->params.f16_activations && (w->ne[0] == 0 || (w->ne[0] % 64) == 0);
  const bool frac_q4_w4a8_pipe =
      w != nullptr &&
      CompiledFor(q.arch, execution::kBf16Mma | execution::kInt8Mma | execution::kDp4a) &&
      FracQ4W4A8PipeFeatures(*w, q.features);
  const bool frac_q4_bf16_pipe = w != nullptr && w->params.fractional_offset &&
                                 !w->params.i8_inputs && AffineDensePipeFeatures(*w, q.features);
  constexpr std::uint64_t kNvfp4Bf16PipeMinRows = 32;
  constexpr std::uint64_t kFracQ4PipeMinRows = kMaxVectorRows + 1U;
  const std::uint64_t min_rows = (frac_q4_w4a8_pipe || frac_q4_bf16_pipe) ? kFracQ4PipeMinRows
                                 : nvfp4_bf16_pipe                        ? kNvfp4Bf16PipeMinRows
                                                                          : non_pipe_min_rows;
  const bool bf16_y_ok =
      w != nullptr && ((w->encoding == Encoding::kAffine &&
                        (w->layout == Layout::kSplit || w->layout == Layout::kPermutedSplit) &&
                        !w->params.f16_activations && !w->params.i8_inputs &&
                        !w->params.tensor_scale && has_bf16_mma) ||
                       (w->layout == Layout::kGgmlNvfp4Blocks && kGgmlNvfp4DequantGemm &&
                        has_bf16_mma && !w->params.f16_activations) ||
                       (has_bf16_mma && w->encoding == Encoding::kNvfp4 &&
                        (w->layout == Layout::kSplit || w->layout == Layout::kScaleAtoms) &&
                        !w->params.f16_activations && q.rows >= min_rows &&
                        (w->ne[0] == 0 || (w->ne[0] % 64) == 0)));
  if (bf16_y && !bf16_y_ok) return false;
  const bool bf16_io = (x != nullptr && x->encoding == Encoding::kBF16) || bf16_y;
  if (frac_q4_w4a8_pipe && bf16_io) return false;
  if (!bf16_io && q.rows < min_rows) return false;
  if (bf16_io && !bf16_y && q.rows <= kMaxVectorRows) return false;
  if (bf16_io) {
    if (!Accepts(q, /*allow_bf16_out=*/bf16_y)) return false;
    if (!w || w->params.f16_activations) return false;
    if (!x || x->ne[0] == 0 || w->ne[0] == 0) return true;
    const bool bf16_x = x->encoding == Encoding::kBF16;
    if (bf16_x ? !Packed(*x, 2) : !ProductRows(*x)) return false;
    if (x->ne[0] != w->ne[0] || x->ne[2] % w->ne[2] || x->ne[3] % w->ne[3]) return false;
    if (y && y->ne[0] && (y->ne != std::array{w->ne[1], x->ne[1], x->ne[2], x->ne[3]}))
      return false;
    if (q.params.size() >= sizeof(ir::ProductParams)) {
      ir::ProductParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      if (p.hint != ir::ProductHint::kNone) return false;
      if (p.arithmetic != ir::ProductArithmetic::kImplementation &&
          p.arithmetic != ir::ProductArithmetic::kBf16F32)
        return false;
    }
    return true;
  }
  return AcceptsProduct(q);
}
bool AcceptsDequantGemm(const execution::CapabilityQuery& q) {
  return AcceptsDequantGemmImpl(q, kDequantGemmMinRows);
}
bool AcceptsDequantGemmFp8W8A8(const execution::CapabilityQuery& q) {
  if (!CompiledFor(q.arch, execution::kHwFp8)) return false;
  if (q.rows < kFp8W8A8MinRows) return false;
  if ((fp8::Available() && Fp8NativeGemmTakes(q)) || !AcceptsDequantGemmImpl(q, kFp8W8A8MinRows))
    return false;
  if (!q.policy.options || !std::ranges::contains(*q.policy.options, execution::kDeclaredFp8Inputs))
    return false;
  if (q.k != 0U && (q.k & 127U) != 0U) return false;
  const auto* w = Operand(q, 0);
  return w != nullptr && w->params.fp8_inputs && (w->ne[0] == 0U || (w->ne[0] & 127U) == 0U);
}
bool AcceptsDequantGemmGluImpl(const execution::CapabilityQuery& q, std::uint64_t fp8_min_rows) {
  if (q.op != ir::Fused(ir::FusedKind::kMatMulGlu)) return false;
  const auto* gate = Operand(q, 0);
  const auto* up = Operand(q, 1);
  const auto* x = Operand(q, 2);
  const auto* y = Operand(q, execution::kOutputOperand);
  if (!gate || !up) return false;
  const auto f16_zp_pipe = [&](const execution::OperandFormat& w) {
    return (q.features & execution::kF16Mma) != 0U && w.encoding == Encoding::kAffine &&
           (w.layout == Layout::kSplit || w.layout == Layout::kPermutedSplit) &&
           w.params.bits == 4 && w.params.f16_activations && w.params.zero_point &&
           w.params.scale == format::AffineScale::kF16 && w.params.group >= 64 &&
           (w.params.group % 64) == 0 && (w.params.group & (w.params.group - 1)) == 0 &&
           (w.ne[0] == 0 || (w.ne[0] % 64) == 0);
  };
  const auto nvfp4_pipe = [&](const execution::OperandFormat& w) {
    return CompiledFor(q.arch, execution::kBf16Mma) && (q.features & execution::kHwFp4) == 0U &&
           (q.features & execution::kBf16Mma) != 0U && w.encoding == Encoding::kNvfp4 &&
           (w.layout == Layout::kSplit || w.layout == Layout::kScaleAtoms) &&
           !w.params.f16_activations && (w.ne[0] == 0 || (w.ne[0] % 64) == 0);
  };
  const std::uint64_t bf16_pipe_min_rows =
      (gate->params.fractional_offset && !gate->params.i8_inputs && up->params.fractional_offset &&
       !up->params.i8_inputs)
          ? (kMaxVectorRows + 1U)
          : fp8_min_rows;
  const bool is_bf16_pipe = q.rows >= bf16_pipe_min_rows &&
                            AffineDensePipeFeatures(*gate, q.features) &&
                            AffineDensePipeFeatures(*up, q.features);
  const bool is_f16_zp_pipe = q.rows >= fp8_min_rows && gate->layout == up->layout &&
                              f16_zp_pipe(*gate) && f16_zp_pipe(*up);
  const bool is_frac_q4_w4a8_pipe =
      q.rows > kMaxVectorRows &&
      CompiledFor(q.arch, execution::kBf16Mma | execution::kInt8Mma | execution::kDp4a) &&
      gate->layout == up->layout && FracQ4W4A8PipeFeatures(*gate, q.features) &&
      FracQ4W4A8PipeFeatures(*up, q.features);
  const bool is_nvfp4_pipe =
      q.rows >= 32 && gate->layout == up->layout && nvfp4_pipe(*gate) && nvfp4_pipe(*up);
  const bool is_fp8_sm86_pipe =
      (q.features & execution::kBf16Mma) != 0U && !Fp8NativeGemmTakes(q) &&
      q.rows >= fp8_min_rows && Fp8Sm86DequantPipeFits(*gate) && Fp8Sm86DequantPipeFits(*up) &&
      gate->params.block_rows == up->params.block_rows &&
      gate->params.block_cols == up->params.block_cols && gate->stacked == up->stacked;
  if (!is_bf16_pipe && !is_f16_zp_pipe && !is_frac_q4_w4a8_pipe && !is_fp8_sm86_pipe &&
      !is_nvfp4_pipe)
    return false;
  if (!is_nvfp4_pipe && (gate->params.tensor_scale || up->params.tensor_scale)) return false;
  if (!is_nvfp4_pipe &&
      (gate->params.group != up->params.group || gate->params.scale != up->params.scale))
    return false;
  const bool bf16_y = y != nullptr && y->encoding == Encoding::kBF16;
  if ((is_f16_zp_pipe || is_frac_q4_w4a8_pipe) &&
      (bf16_y || (x != nullptr && x->encoding == Encoding::kBF16)))
    return false;
  if (is_fp8_sm86_pipe && bf16_y) return false;
  if (!Accepts(q, /*allow_bf16_out=*/bf16_y)) return false;
  if (q.params.size() >= sizeof(ir::GluParams)) {
    ir::GluParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    const bool extra_glu =
        (is_nvfp4_pipe &&
         (p.kind == ir::GluKind::kGeGluErf || p.kind == ir::GluKind::kGeGluTanh)) ||
        (is_frac_q4_w4a8_pipe &&
         (p.kind == ir::GluKind::kGeGluErf || p.kind == ir::GluKind::kGeGluTanh ||
          (p.kind == ir::GluKind::kSwiGluClamp && std::isfinite(p.limit) && p.limit > 0.0F)));
    if (p.swapped || (p.kind != ir::GluKind::kSwiGlu && !extra_glu)) return false;
    if (p.arithmetic != ir::ProductArithmetic::kImplementation &&
        !(p.arithmetic == ir::ProductArithmetic::kBf16F32 &&
          (is_bf16_pipe || is_nvfp4_pipe || is_fp8_sm86_pipe)))
      return false;
  }
  if (!x || x->ne[0] == 0 || gate->ne[0] == 0) return true;
  if (up->ne != gate->ne) return false;
  const bool bf16_x = x->encoding == Encoding::kBF16;
  if (bf16_x ? !Packed(*x, 2) : !ProductRows(*x)) return false;
  if (x->ne[0] != gate->ne[0] || x->ne[2] % gate->ne[2] || x->ne[3] % gate->ne[3]) return false;
  if (y && y->ne[0] && (y->ne != std::array{gate->ne[1], x->ne[1], x->ne[2], x->ne[3]}))
    return false;
  return true;
}
bool AcceptsDequantGemmGlu(const execution::CapabilityQuery& q) {
  return AcceptsDequantGemmGluImpl(q, kDequantGemmMinRows);
}
bool AcceptsDequantGemmGluFp8W8A8(const execution::CapabilityQuery& q) {
  if (!CompiledFor(q.arch, execution::kHwFp8)) return false;
  if (q.rows < kFp8W8A8MinRows) return false;
  if (!AcceptsDequantGemmGluImpl(q, kFp8W8A8MinRows)) return false;
  if (!q.policy.options || !std::ranges::contains(*q.policy.options, execution::kDeclaredFp8Inputs))
    return false;
  if (q.k != 0U && (q.k & 127U) != 0U) return false;
  const auto* gate = Operand(q, 0);
  const auto* up = Operand(q, 1);
  return gate != nullptr && up != nullptr && gate->params.fp8_inputs && up->params.fp8_inputs &&
         (gate->ne[0] == 0U || (gate->ne[0] & 127U) == 0U) &&
         (up->ne[0] == 0U || (up->ne[0] & 127U) == 0U);
}
bool AcceptsDequantGemmHcMix(const execution::CapabilityQuery& q) {
  if (q.op != ir::Fused(ir::FusedKind::kMatMulHcFold) || (q.features & execution::kBf16Mma) == 0U ||
      q.rows < 128) {
    return false;
  }
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* xn = Operand(q, 2);
  const auto* y = Operand(q, execution::kOutputOperand);
  if (!w || w->encoding != Encoding::kAffine || w->layout != Layout::kSplit ||
      w->params.bits != 4 || w->params.f16_activations || w->params.zero_point ||
      w->params.scale != format::AffineScale::kBF16 || w->params.tensor_scale ||
      !(w->params.group == 32 || (w->params.group >= 64 && (w->params.group % 64) == 0)) ||
      (w->ne[0] != 0 && (w->ne[0] % 64) != 0) || (w->ne[1] != 0 && (w->ne[1] % 128) != 0)) {
    return false;
  }
  if (q.params.size() < sizeof(ir::HcFoldParams)) return false;
  ir::HcFoldParams p{};
  std::memcpy(&p, q.params.data(), sizeof(p));
  if (p.streams != 4 || p.prepared) return false;
  if (!x || x->ne[0] == 0 || w->ne[0] == 0) return true;
  if (x->encoding != Encoding::kBF16 || x->layout != Layout::kDense || !Packed(*x, 2) ||
      x->ne[0] != w->ne[0] || x->ne[2] != 1 || x->ne[3] != 1) {
    return false;
  }
  if (!xn || xn->ne[0] == 0) return false;
  if (xn->encoding != Encoding::kBF16 || xn->layout != Layout::kDense || !Packed(*xn, 2) ||
      xn->ne[0] != w->ne[1] || xn->ne[1] != x->ne[1] || xn->ne[2] != 1 || xn->ne[3] != 1) {
    return false;
  }
  if (y && y->ne[0] != 0) {
    const Encoding want_enc = p.rounded ? Encoding::kBF16 : Encoding::kF32;
    if (y->encoding != want_enc || y->layout != Layout::kDense || !Packed(*y, p.rounded ? 2 : 4) ||
        y->ne != std::array{w->ne[1] / 4, x->ne[1], std::uint64_t{1}, std::uint64_t{1}}) {
      return false;
    }
  }
  return true;
}
bool AcceptsProductImpl(const execution::CapabilityQuery& q, bool allow_bf16_out) {
  if (!Accepts(q, allow_bf16_out)) return false;
  const bool glu = q.op == ir::Fused(ir::FusedKind::kMatMulGlu);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, glu ? 2 : 1);
  const auto* y = Operand(q, execution::kOutputOperand);
  if (!allow_bf16_out && y != nullptr && y->encoding == Encoding::kBF16) return false;
  if (allow_bf16_out && y != nullptr && y->encoding == Encoding::kBF16 && y->ne[0] != 0 &&
      y->ne[0] % 8 != 0)
    return false;
  if (!w || !x || x->ne[0] == 0 || w->ne[0] == 0) return true;  // shape-only query
  if (!ProductRows(*x) || x->ne[0] != w->ne[0] || x->ne[2] % w->ne[2] || x->ne[3] % w->ne[3])
    return false;
  if (w->encoding == Encoding::kFitqTrellis && w->layout == Layout::kFitqTiles &&
      w->params.fitq_code != format::FitqCode::kPlain8 && (w->ne[0] % 16) != 0)
    return false;
  if (y && y->ne[0] && (y->ne != std::array{w->ne[1], x->ne[1], x->ne[2], x->ne[3]})) return false;
  const auto affine_bf16_vector = [](const execution::OperandFormat& o) {
    return o.encoding == Encoding::kAffine && o.layout == Layout::kSplit &&
           !o.params.f16_activations && !o.params.zero_point && o.params.bits == 4;
  };
  if (glu) {
    const auto* up = Operand(q, 1);
    if (!up || up->ne != w->ne) return false;
    if (q.params.size() >= sizeof(ir::GluParams)) {
      ir::GluParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      if (static_cast<std::uint8_t>(p.kind) > static_cast<std::uint8_t>(ir::GluKind::kSwiGluClamp))
        return false;
      if (p.arithmetic != ir::ProductArithmetic::kImplementation &&
          !(p.arithmetic == ir::ProductArithmetic::kBf16F32 && !q.row_invariant &&
            q.rows <= kMaxVectorRows && affine_bf16_vector(*w) && affine_bf16_vector(*up)))
        return false;
    }
  } else if (q.params.size() >= sizeof(ir::ProductParams)) {
    ir::ProductParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    if (p.hint != ir::ProductHint::kNone) return false;
    if (p.arithmetic != ir::ProductArithmetic::kImplementation &&
        (p.arithmetic != ir::ProductArithmetic::kBf16F32 || q.row_invariant ||
         q.rows > kMaxVectorRows || !affine_bf16_vector(*w)))
      return false;
  }
  return true;
}
bool AcceptsProduct(const execution::CapabilityQuery& q) { return AcceptsProductImpl(q, false); }
// The block-FP8 prefill GEMM (FP8P): a weight whose checkpoint declares FP8
// activations, in 128 x 128 blocks of whole-block projections, and a packed
// output (products.h Fp8GemmFits; the query covers the whole weight).
// The declared-activation GEMMs' plain products (w, x): block-FP8 W8A8
// (FP8P) and NVFP4 W4A4 (NV4P).
bool AcceptsFp8Plain(const execution::CapabilityQuery& q);
bool AcceptsFp4Plain(const execution::CapabilityQuery& q);
// A declared-activation GEMM, plain or in XM4's fused forms (the GLU into
// its input quantization, the residual into its epilogue), by its plain
// product's acceptance.
template <bool (*Plain)(const execution::CapabilityQuery&)>
bool AcceptsDeclaredGemm(const execution::CapabilityQuery& q) {
  if (q.op == ir::Fused(ir::FusedKind::kGluMatMul) ||
      q.op == ir::Fused(ir::FusedKind::kMatMulAdd)) {
    // XM4's fused forms: the product's own checks over (w, input), then the
    // GLU's up (the gate's shape) and the residual (the output's), F32,
    // dense and packed.
    const bool glu = q.op == ir::Fused(ir::FusedKind::kGluMatMul);
    auto product = q;
    product.op = ir::Primitive(ir::Op::kMatMul);
    std::array<execution::OperandFormat, ir::kMaxSources + ir::kMaxOutputs> operands{};
    std::size_t count = 0;
    const execution::OperandFormat* up = nullptr;
    const execution::OperandFormat* residual = nullptr;
    for (const auto& o : q.operands) {
      if (glu && o.operand == 2) {
        up = &o;
        continue;
      }
      if (o.operand == (glu ? 3 : 2)) {
        residual = &o;
        continue;
      }
      if (count == operands.size()) return false;
      operands[count++] = o;
    }
    product.operands = std::span(operands).first(count);
    if (glu) {
      if (q.params.size() < sizeof(ir::GluParams)) return false;
      ir::GluParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      const bool softcap_ok = p.kind == ir::GluKind::kSwiGluSoftcap && std::isfinite(p.limit) &&
                              p.limit > 0.0f && std::isfinite(p.up_limit) && p.up_limit > 0.0f;
      const bool kind_ok =
          static_cast<std::uint8_t>(p.kind) <= static_cast<std::uint8_t>(ir::GluKind::kSwiGluOai) ||
          softcap_ok || (Plain == &AcceptsFp8Plain && p.kind == ir::GluKind::kSigmoidMul);
      if (p.swapped || !kind_ok) return false;
      product.params = {};
    }
    // A GLU product with no residual is the GLU form's; the add form needs one.
    if (!glu && residual == nullptr) return false;
    const auto* gate = Operand(q, 1);
    const auto* y = Operand(q, execution::kOutputOperand);
    const bool bf16_y = y != nullptr && y->encoding == Encoding::kBF16;
    const bool bf16_residual =
        Plain == &AcceptsFp4Plain && residual != nullptr && residual->encoding == Encoding::kBF16;
    if (bf16_y && !(Plain == &AcceptsFp4Plain && (residual == nullptr || bf16_residual)))
      return false;
    const auto dense_f32 = [](const execution::OperandFormat& o) {
      return o.encoding == Encoding::kF32 && o.layout == Layout::kDense && Packed(o, 4);
    };
    const auto dense_bf16 = [](const execution::OperandFormat& o) {
      return o.encoding == Encoding::kBF16 && o.layout == Layout::kDense && Packed(o, 2) &&
             (o.ne[0] == 0 || o.ne[0] % 8 == 0);
    };
    if (glu) {
      const bool bf16_glu = (Plain == &AcceptsFp4Plain || Plain == &AcceptsFp8Plain) &&
                            gate != nullptr && gate->encoding == Encoding::kBF16;
      const bool strided_head_gate =
          Plain == &AcceptsFp8Plain && gate != nullptr && up != nullptr && dense_f32(*up) &&
          gate->encoding == Encoding::kF32 && gate->layout == Layout::kDense && gate->ne[0] != 0 &&
          gate->ne[0] != up->ne[0] && gate->ne[0] % fp8::kGroup == 0 && gate->ne[3] == 1 &&
          up->ne[2] == 1 && up->ne[3] == 1 && gate->ne[0] * gate->ne[1] == up->ne[0] &&
          gate->ne[2] == up->ne[1] && gate->memory && gate->memory->nb[0] == 4 &&
          gate->memory->nb[1] >= gate->ne[0] * 4 && gate->memory->nb[1] % 16 == 0 &&
          gate->memory->nb[2] % 16 == 0 &&
          (gate->ne[2] <= 1 || gate->memory->nb[2] >= gate->ne[1] * gate->memory->nb[1]);
      if (bf16_glu) {
        if (!dense_bf16(*gate) || up == nullptr || !dense_bf16(*up) ||
            (gate->ne[0] && up->ne != gate->ne))
          return false;
        // Rewrite product's gate operand to F32 for Plain() shape checks.
        for (std::size_t i = 0; i < count; ++i) {
          if (operands[i].operand == 1) {
            operands[i].encoding = Encoding::kF32;
            if (auto& mem = operands[i].memory) {
              mem->nb[0] = 4;
              mem->nb[1] = mem->nb[1] * 2;
              mem->nb[2] = mem->nb[2] * 2;
              mem->nb[3] = mem->nb[3] * 2;
            }
          }
        }
      } else if (strided_head_gate) {
        // Rewrite product's gate operand to match `up` (2D contiguous F32) for Plain() checks.
        for (std::size_t i = 0; i < count; ++i) {
          if (operands[i].operand == 1) {
            operands[i] = *up;
            operands[i].operand = 1;
          }
        }
      } else if (up == nullptr || !dense_f32(*up) || (gate && gate->ne[0] && up->ne != gate->ne)) {
        return false;
      }
    }
    if (residual && (!(bf16_residual ? dense_bf16(*residual) : dense_f32(*residual)) ||
                     (y && y->ne[0] && residual->ne != y->ne)))
      return false;
    return Plain(product);
  }
  return Plain(q);
}
bool AcceptsFp8Gemm(const execution::CapabilityQuery& q) {
  return AcceptsDeclaredGemm<&AcceptsFp8Plain>(q);
}
// NV4P: the forms that quantize their own input (fp4_gemm, fp4_gemm_add) give
// way to llmp.nvfp4.gemm.cutlass, the same GEMM over the same bits, at a long
// input row from kFp4LongKRows rows, where their input quantization measured
// slower than that GEMM's (docs/experiments/m35-nv4p: plain 0.91-0.97x at K
// 17,408 and 28,672 from 256 to 8,192 rows). Since the quantization reads
// each value once (fp4_quant.cu QuantizeRowsOnePass, slice nv4bias) the plain
// form runs 1.08x to 1.22x that GEMM from 512 rows on both measured long-K
// shapes (ranges disjoint) and still loses at 256 on K 17,408 (0.989x), so
// it gives way only from kFp4LongKRows to kFp4LongKUntil
// (docs/experiments/m35-nv4bias), and from kFp4LongKRows past
// fp4::kOnePassMaxK (the two-pass quantization NV4P measured). The residual
// form keeps the whole rule (unmeasured at long K without a GLU); the GLU
// form (AcceptsFp4GluGemm) is measured faster at every row from
// kFp4GluMinRows over the one-pass quantization's K (fp4::kOnePassMinK to
// kOnePassMaxK) and is not declared at any other K; the prepared form
// (one quantization for sibling products) is not limited. By the input's
// length and rows only.
constexpr std::uint64_t kFp4LongK = 16384;
constexpr std::uint64_t kFp4LongKRows = 256;
constexpr std::uint64_t kFp4LongKUntil = 512;
std::uint64_t Fp4QueryK(const execution::CapabilityQuery& q) {
  const auto* w = Operand(q, 0);
  return w != nullptr && w->ne[0] != 0 ? w->ne[0] : q.k;
}
bool AcceptsFp4Gemm(const execution::CapabilityQuery& q) {
  if (!AcceptsDeclaredGemm<&AcceptsFp4Plain>(q)) return false;
  // Past fp4::kOnePassMaxK the quantization is the two-pass kernel the
  // NV4P screen measured slower from kFp4LongKRows: the whole rule there.
  const std::uint64_t k = Fp4QueryK(q);
  return k < kFp4LongK || q.rows < kFp4LongKRows ||
         (q.rows >= kFp4LongKUntil && k <= fp4::kOnePassMaxK);
}
bool AcceptsFp4GemmAdd(const execution::CapabilityQuery& q) {
  if (!AcceptsDeclaredGemm<&AcceptsFp4Plain>(q)) return false;
  const auto* residual = Operand(q, 2);
  const bool bf16_c = residual != nullptr && residual->encoding == Encoding::kBF16;
  if (!bf16_c && q.rows > 64 && q.rows < 512) return false;
  const std::uint64_t k = Fp4QueryK(q);
  return k < kFp4LongK || q.rows < kFp4LongKRows ||
         (q.rows >= kFp4LongKUntil && k <= fp4::kOnePassMaxK);
}
bool AcceptsFp4GemmRelu2(const execution::CapabilityQuery& q) {
  if (q.op != ir::Fused(ir::FusedKind::kMatMulRelu2)) return false;
  auto prod = q;
  prod.op = ir::Primitive(ir::Op::kMatMul);
  return AcceptsFp4Gemm(prod);
}
bool AcceptsFp4GluGemm(const execution::CapabilityQuery& q) {
  // Unlocked across the full one-pass GLU quantization range (kGluOnePassMinK
  // to kOnePassMaxK, e.g. K = 14,336 on Nemotron-3.5-Decision-8B-NVFP4).
  const std::uint64_t k = Fp4QueryK(q);
  return AcceptsDeclaredGemm<&AcceptsFp4Plain>(q) && k >= fp4::kGluOnePassMinK &&
         k <= fp4::kOnePassMaxK;
}
bool AcceptsFp8Plain(const execution::CapabilityQuery& q) {
  if (!CompiledForBlockScaledMma(q.arch)) return false;
  const auto* x = Operand(q, 1);
  const bool bf16_x = x != nullptr && x->encoding == Encoding::kBF16;
  if (bf16_x) {
    if (x->layout != Layout::kDense || !Packed(*x, 2) || (x->ne[0] != 0 && x->ne[0] % 8 != 0))
      return false;
    auto product = q;
    std::array<execution::OperandFormat, ir::kMaxSources + ir::kMaxOutputs> operands{};
    if (q.operands.size() > operands.size()) return false;
    for (std::size_t i = 0; i < q.operands.size(); ++i) {
      operands[i] = q.operands[i];
      if (operands[i].operand == 1) {
        operands[i].encoding = Encoding::kF32;
        if (auto& mem = operands[i].memory) {
          mem->nb[0] = 4;
          mem->nb[1] = mem->nb[1] * 2;
          mem->nb[2] = mem->nb[2] * 2;
          mem->nb[3] = mem->nb[3] * 2;
        }
      }
    }
    product.operands = std::span(operands).first(q.operands.size());
    if (!AcceptsProductImpl(product, /*allow_bf16_out=*/true)) return false;
  } else if (!AcceptsProductImpl(q, /*allow_bf16_out=*/true)) {
    return false;
  }
  // Only where the stage's policy names the checkpoint's declared W8A8
  // (ProductPolicy::declared_fp8_inputs: off for an alias at "bf16").
  if (!q.policy.options || !std::ranges::contains(*q.policy.options, execution::kDeclaredFp8Inputs))
    return false;
  const auto* w = Operand(q, 0);
  if (w == nullptr || w->ne[0] == 0) return true;  // shape-only query
  format::TensorFormat f{.encoding = w->encoding, .params = w->params, .layout = w->layout};
  f.shape = ir::ShapeOf({w->ne[0], w->ne[1]});
  f.stacked = w->stacked;
  return Fp8GemmFits(f, 0, w->ne[1]);
}
// NV4P: a checkpoint-declared W4A4 NVFP4 weight in scale atoms with its
// tensor scale (products.h Fp4GemmFits; the query covers the whole weight),
// where the stage's policy names declared FP4 inputs (ProductPolicy::
// declared_fp4_inputs) and from the rows of the measured band
// llmp.nvfp4.gemm.cutlass ran from (nvfp4_gemm_band.h Nvfp4GemmMinRows): the
// same arithmetic, so the same band.
bool AcceptsFp4Plain(const execution::CapabilityQuery& q) {
  if (!CompiledForBlockScaledMma(q.arch)) return false;
  if (!AcceptsProductImpl(q, /*allow_bf16_out=*/true)) return false;
  if (!q.policy.options || !std::ranges::contains(*q.policy.options, execution::kDeclaredFp4Inputs))
    return false;
  if (q.params.size() >= sizeof(ir::ProductParams)) {
    ir::ProductParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    if (p.hint != ir::ProductHint::kNone || p.accumulate != ir::Accumulate::kDefault ||
        p.arithmetic != ir::ProductArithmetic::kImplementation)
      return false;
  }
  const auto* w = Operand(q, 0);
  if (w == nullptr || w->ne[0] == 0) return true;  // shape-only query
  if (w->stacked == 0 || q.rows < Nvfp4GemmMinRows(w->ne[1] / w->stacked, w->layout, w->ne[0]) ||
      q.rows > kMaxMatrixRows)
    return false;
  if (w->memory && (w->memory->is_view || w->memory->view_offset != 0)) return false;
  const auto* x = Operand(q, 1);
  if (x != nullptr && x->ne[0] != 0 && (x->ne[2] != 1 || x->ne[3] != 1)) return false;
  format::TensorFormat f{.encoding = w->encoding, .params = w->params, .layout = w->layout};
  f.shape = ir::ShapeOf({w->ne[0], w->ne[1]});
  f.stacked = w->stacked;
  // A stacked weight's products are its projections' (each its own tensor
  // scale; the binding checks the slice): the first stands for them.
  return w->ne[2] <= 1 && w->ne[3] <= 1 && w->stacked != 0 &&
         Fp4GemmFits(f, 0, w->ne[1] / w->stacked);
}
// XM1: a declared-activation GEMM's input quantization alone (x F32 rows of
// one batch, the payload Bytes(K, rows) U8 dense), where the policy names
// the declared inputs, as the GEMM: block-FP8 (kFp8Gemm, ir::
// Fp8PreparedBytes) and NVFP4 (NV4P, kFp4Gemm, ir::Fp4PreparedBytes).
template <std::uint64_t (*Bytes)(std::uint64_t, std::uint64_t), const std::string_view* Option>
bool AcceptsPrepareRows(const execution::CapabilityQuery& q) {
  if (!CompiledFor(q.arch) || Bytes(q.k, q.rows) == 0) return false;
  if constexpr (Option != nullptr) {
    if (!CompiledForBlockScaledMma(q.arch) || !q.policy.options ||
        !std::ranges::contains(*q.policy.options, *Option))
      return false;
  }
  const auto* x = Operand(q, 0);
  const auto* y = Operand(q, execution::kOutputOperand);
  if (x == nullptr || x->ne[0] == 0) return true;  // shape-only query
  return x->ne == std::array{q.k, q.rows, std::uint64_t{1}, std::uint64_t{1}} &&
         x->encoding == Encoding::kF32 && x->layout == Layout::kDense && ProductRows(*x) &&
         (y == nullptr || y->ne[0] == 0 ||
          (y->encoding == Encoding::kU8 && y->layout == Layout::kDense && Packed(*y, 1) &&
           y->ne == std::array{Bytes(q.k, q.rows), std::uint64_t{1}, std::uint64_t{1},
                               std::uint64_t{1}}));
}
// XM1: the GEMM's own checks over (w, x), then the payload of x's rows.
template <bool (*Plain)(const execution::CapabilityQuery&),
          std::uint64_t (*Bytes)(std::uint64_t, std::uint64_t)>
bool AcceptsPreparedRows(const execution::CapabilityQuery& q) {
  auto product = q;
  product.op = ir::Primitive(ir::Op::kMatMul);
  std::array<execution::OperandFormat, ir::kMaxSources + ir::kMaxOutputs> operands{};
  std::size_t count = 0;
  const execution::OperandFormat* payload = nullptr;
  for (const auto& o : q.operands) {
    if (o.operand == 2) {
      payload = &o;
      continue;
    }
    if (count == operands.size()) return false;
    operands[count++] = o;
  }
  product.operands = std::span(operands).first(count);
  if (!Plain(product)) return false;
  const auto* x = Operand(q, 1);
  if (x && x->ne[0] != 0 && (x->ne[2] != 1 || x->ne[3] != 1)) return false;
  return payload == nullptr || payload->ne[0] == 0 ||
         (payload->encoding == Encoding::kU8 && payload->layout == Layout::kDense &&
          Packed(*payload, 1) &&
          payload->ne ==
              std::array{Bytes(q.k, q.rows), std::uint64_t{1}, std::uint64_t{1}, std::uint64_t{1}});
}
constexpr std::uint64_t Fp8Payload(std::uint64_t k, std::uint64_t rows) {
  return ir::Fp8PreparedBytes(k, rows);
}
constexpr std::uint64_t Fp4Payload(std::uint64_t k, std::uint64_t rows) {
  return ir::Fp4PreparedBytes(k, rows);
}
bool AcceptsPrepareFp8Rows(const execution::CapabilityQuery& q) {
  return AcceptsPrepareRows<&Fp8Payload, &execution::kDeclaredFp8Inputs>(q);
}
template <std::uint64_t (*Bytes)(std::uint64_t, std::uint64_t), const std::string_view* Option,
          std::uint64_t kMaxK = 0>
bool AcceptsRmsNormPrepare(const execution::CapabilityQuery& q) {
  if (!CompiledFor(q.arch) || !CompiledForBlockScaledMma(q.arch) || Bytes(q.k, q.rows) == 0 ||
      (kMaxK != 0 && q.k > kMaxK) || !q.policy.options ||
      !std::ranges::contains(*q.policy.options, *Option))
    return false;
  bool norm_bf16 = false;
  if (!q.params.empty()) {
    if (q.params.size() < sizeof(ir::NormPrepareParams)) return false;
    ir::NormPrepareParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    if (!(p.eps > 0.0F) || !std::isfinite(p.eps)) return false;
    norm_bf16 = p.norm_bf16;
  }
  const auto* x = Operand(q, 0);
  const auto* w = Operand(q, 1);
  const auto* y = Operand(q, execution::kOutputOperand);
  const auto* n = Operand(q, execution::kOutputOperand + 1);
  if (x == nullptr || x->ne[0] == 0) return true;  // shape-only query
  if (x->ne != std::array{q.k, q.rows, std::uint64_t{1}, std::uint64_t{1}} ||
      x->encoding != Encoding::kF32 || x->layout != Layout::kDense || !ProductRows(*x))
    return false;
  if (w != nullptr && w->ne[0] != 0 &&
      (w->encoding != Encoding::kF32 || w->layout != Layout::kDense || !Packed(*w, 4) ||
       w->ne != std::array{q.k, std::uint64_t{1}, std::uint64_t{1}, std::uint64_t{1}}))
    return false;
  if (y != nullptr && y->ne[0] != 0 &&
      (y->encoding != Encoding::kU8 || y->layout != Layout::kDense || !Packed(*y, 1) ||
       y->ne !=
           std::array{Bytes(q.k, q.rows), std::uint64_t{1}, std::uint64_t{1}, std::uint64_t{1}}))
    return false;
  if (n != nullptr && n->ne[0] != 0) {
    const Encoding want_enc = norm_bf16 ? Encoding::kBF16 : Encoding::kF32;
    const std::uint64_t want_elem = norm_bf16 ? 2 : 4;
    if (n->encoding != want_enc || n->layout != Layout::kDense || !Packed(*n, want_elem) ||
        n->ne != x->ne)
      return false;
  }
  return true;
}
bool AcceptsRmsNormPrepareFp8(const execution::CapabilityQuery& q) {
  const auto* w0 = Operand(q, 2);
  const auto* w1 = Operand(q, 3);
  if (w0 != nullptr || w1 != nullptr) {
    if (w0 == nullptr || w1 == nullptr || q.arch < 80 || q.rows < 64) return false;
    if (q.params.size() >= sizeof(ir::NormPrepareParams)) {
      ir::NormPrepareParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      if (p.emit_norm || p.norm_bf16) return false;
    }
    const auto* y0 = Operand(q, execution::kOutputOperand + 1);
    const auto* y1 = Operand(q, execution::kOutputOperand + 2);
    const auto ok_w = [&](const execution::OperandFormat& w) {
      return w.encoding == Encoding::kBF16 && w.layout == Layout::kDense && Packed(w, 2) &&
             w.ne[0] == q.k && w.ne[1] > 0 && w.ne[1] % 8 == 0 && w.ne[2] == 1 && w.ne[3] == 1;
    };
    const auto ok_y = [&](const execution::OperandFormat* y, std::uint64_t n) {
      return y == nullptr || y->ne[0] == 0 ||
             (y->encoding == Encoding::kF32 && y->layout == Layout::kDense && Packed(*y, 4) &&
              y->ne == std::array{n, q.rows, std::uint64_t{1}, std::uint64_t{1}});
    };
    if (!ok_w(*w0) || !ok_w(*w1) || w0->ne[1] + w1->ne[1] > 128 || !ok_y(y0, w0->ne[1]) ||
        !ok_y(y1, w1->ne[1]))
      return false;
    // Validate base (x, norm_w, payload) by stripping extra operands.
    auto base_q = q;
    std::array<execution::OperandFormat, 4> base_ops{};
    std::size_t cnt = 0;
    for (const auto& o : q.operands) {
      if (o.operand == 0 || o.operand == 1 || o.operand == execution::kOutputOperand) {
        if (cnt < base_ops.size()) base_ops[cnt++] = o;
      }
    }
    base_q.operands = std::span(base_ops).first(cnt);
    return AcceptsRmsNormPrepare<&Fp8Payload, &execution::kDeclaredFp8Inputs>(base_q);
  }
  return AcceptsRmsNormPrepare<&Fp8Payload, &execution::kDeclaredFp8Inputs>(q);
}
bool AcceptsRmsNormPrepareFp4(const execution::CapabilityQuery& q) {
  return AcceptsRmsNormPrepare<&Fp4Payload, &execution::kDeclaredFp4Inputs, fp4::kRmsNormMaxK>(q);
}
bool AcceptsPreparedFp8(const execution::CapabilityQuery& q) {
  return AcceptsPreparedRows<&AcceptsFp8Plain, &Fp8Payload>(q);
}
// NV4P: the NVFP4 forms' prepare; its rows from the GEMM's narrowest band
// (a product of the input checks its own).
bool AcceptsPrepareFp4Rows(const execution::CapabilityQuery& q) {
  return AcceptsPrepareRows<&Fp4Payload, &execution::kDeclaredFp4Inputs>(q);
}
bool AcceptsPreparedFp4(const execution::CapabilityQuery& q) {
  return AcceptsPreparedRows<&AcceptsFp4Plain, &Fp4Payload>(q);
}
bool AcceptsVector(const execution::CapabilityQuery& q) {
  const bool glu = q.op == ir::Fused(ir::FusedKind::kMatMulGlu);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, glu ? 2 : 1);
  const auto* y = Operand(q, execution::kOutputOperand);
  const bool bf16_x = x != nullptr && x->encoding == Encoding::kBF16;
  const bool bf16_y = y != nullptr && y->encoding == Encoding::kBF16;
  if (bf16_x || bf16_y) {
    if (!bf16_x || q.op != ir::Primitive(ir::Op::kMatMul) || !w || w->params.fractional_offset ||
        !AffineDensePipeFeatures(*w, q.features) ||
        (w->params.group != 32 && w->params.group != 64) ||
        w->params.scale != format::AffineScale::kBF16 || q.rows < 1 || q.rows > 4 ||
        (q.policy.vector_rows != 0 && q.rows > q.policy.vector_rows)) {
      return false;
    }
    if (!Accepts(q, /*allow_bf16_out=*/bf16_y)) return false;
    if (!x || x->ne[0] == 0 || w->ne[0] == 0) return true;
    if (bf16_x ? !Packed(*x, 2) : !ProductRows(*x)) return false;
    if (x->ne[0] != w->ne[0] || x->ne[2] % w->ne[2] || x->ne[3] % w->ne[3]) return false;
    if (y && y->ne[0] && (y->ne != std::array{w->ne[1], x->ne[1], x->ne[2], x->ne[3]}))
      return false;
    if (q.params.size() >= sizeof(ir::ProductParams)) {
      ir::ProductParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      if (p.hint != ir::ProductHint::kNone) return false;
      if (p.arithmetic != ir::ProductArithmetic::kImplementation &&
          p.arithmetic != ir::ProductArithmetic::kBf16F32)
        return false;
    }
    return true;
  }
  const bool fitq_tiles =
      w != nullptr && w->encoding == Encoding::kFitqTrellis && w->layout == Layout::kFitqTiles;
  if (!AcceptsProduct(q)) return false;
  if (fitq_tiles) {
    // FITQ vector (GEMV) covers rows <= kMaxVectorRows unconditionally (closing
    // the 9..16 gap when policy.vector_rows < 16) and extends to kMaxMatrixRows
    // when row_invariant is required because matrix.fitq.tiles is not row-invariant.
    if (!q.row_invariant && q.rows > kMaxVectorRows) return false;
  } else if (q.policy.vector_rows != 0 && q.rows > q.policy.vector_rows) {
    return false;
  }
  // An NVFP4 weight's vector kernels give way to the tiles past the
  // device's measured rows (launch.h Nvfp4VectorRows) wherever the plan
  // need not be row-invariant; a D-092 verify plan keeps them to 16 rows.
  // A checkpoint-declared W4A4 weight's vector kernels (product and GLU)
  // give way to llmp.nvfp4.gemm.cutlass from its measured rows
  // (kernels/common/nvfp4_gemm_band.h) wherever the plan need not be
  // row-invariant: the GEMM is not, so a D-092 verify keeps the vector
  // kernels (each row the one-row step's arithmetic).
  if (!q.row_invariant && w != nullptr && Nvfp4DeclaredGemmTakes(q, *w)) return false;
  if (!q.row_invariant && w != nullptr && Fp8DeclaredGemmTakes(q, *w)) return false;
  if (!q.row_invariant && w != nullptr && w->encoding == Encoding::kFp8Scaled && q.rows > 4) {
    return false;
  }
  if (!q.row_invariant && w != nullptr && w->encoding == Encoding::kQ8_0 && q.rows > 4) {
    return false;
  }
  return q.row_invariant || w == nullptr || w->encoding != Encoding::kNvfp4 ||
         q.rows <= Nvfp4VectorRows(q.features, w->ne[1]);
}
bool AcceptsVectorQ8(const execution::CapabilityQuery& q) {
  if (!AcceptsVector(q)) return false;
  const bool glu = q.op == ir::Fused(ir::FusedKind::kMatMulGlu);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, glu ? 2 : 1);
  if (!w || !x || w->ne[0] == 0 || x->ne[0] == 0) return true;
  return w->ne[2] == 1 && w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1;
}
constexpr std::uint64_t Q8Payload(std::uint64_t k, std::uint64_t rows) {
  return ir::Q8PreparedBytes(k, rows);
}
template <ir::Q8PrepareLayout kLayout>
bool AcceptsPrepareQ8Rows(const execution::CapabilityQuery& q) {
  if (!AcceptsPrepareRows<&Q8Payload, nullptr>(q) || q.params.size() < sizeof(ir::Q8PrepareParams))
    return false;
  ir::Q8PrepareParams p{};
  std::memcpy(&p, q.params.data(), sizeof(p));
  return p.layout == kLayout;
}
bool AcceptsPreparedQ8(const execution::CapabilityQuery& q) {
  return AcceptsPreparedRows<&AcceptsVectorQ8, &Q8Payload>(q);
}
// The NVFP4 integer products (nvfp4_w4a8.h, XM8c; Bound::w4a8) where their
// input encoding is allowed and measured faster (llmp_decode_templates --case
// nvfp4_w4a8 on the GB10, 8 cold weight copies, Llama 3.3 70B's, Llama 4
// Scout's and Qwen3.8 27B's linears and GLUs; docs/experiments/m35-xm8c):
// - int8 (the alias's lossy opt-in, option kNvfp4Int8Inputs): over split
//   weights from 3 rows to the vector band (Nvfp4VectorRows), where every
//   measured shape ran 1.22x to 3.5x the F32 vector kernel (at 2 rows some
//   lost); in a D-092 verify plan at every row, both layouts (the rows the
//   one-row step shares; judged end to end with the mode on). Outside verify
//   plans the atoms (declared W4A4) keep the F32 vector kernel to 3 rows (at
//   1 to 3 rows no output class won on every shape) and the declared GEMM
//   past them.
// - FP4 (the declared W4A4 quantization, option kDeclaredFp4Inputs and the
//   weight's fp4_inputs): in a verify plan only, and only on the stage
//   policy's declared_fp4_decode (off by default: at 1 and 2 rows it ran
//   0.66x to 0.98x the F32 kernel; its verify-plan cell is measured end to
//   end before it may default on). Outside verify plans no class won at 1 to
//   3 rows.
template <W4A8Input Input>
bool AcceptsW4A8(const execution::CapabilityQuery& q) {
  if (!AcceptsProduct(q) || q.rows == 0 || q.rows > kMaxVectorRows ||
      (q.policy.vector_rows != 0 && q.rows > q.policy.vector_rows) || !q.policy.options)
    return false;
  const auto* w = Operand(q, 0);
  if (w != nullptr && w->ne[0] != 0) {
    if (w->encoding != Encoding::kNvfp4 || w->ne[0] % 64 != 0 || w->stacked != 1 || w->ne[2] > 1 ||
        w->ne[3] > 1 || (w->layout == Layout::kScaleAtoms && w->ne[1] % 128 != 0))
      return false;
    if (Input == W4A8Input::kFp4 && !w->params.fp4_inputs) return false;
  }
  if (q.op == ir::Fused(ir::FusedKind::kMatMulGlu)) {
    ir::GluParams p{};
    if (q.params.size() >= sizeof(p)) std::memcpy(&p, q.params.data(), sizeof(p));
    if (p.swapped ||
        static_cast<std::uint8_t>(p.kind) > static_cast<std::uint8_t>(ir::GluKind::kSwiGluClamp))
      return false;
  }
  const auto& options = *q.policy.options;
  if constexpr (Input == W4A8Input::kInt8) {
    if (!std::ranges::contains(options, execution::kNvfp4Int8Inputs)) return false;
    if (q.row_invariant) return true;
    if (w == nullptr || w->ne[0] == 0) return true;  // shape-only query
    // The declared GEMM keeps its band (int8 against it is unmeasured).
    return w->layout == Layout::kSplit && q.rows >= 3 &&
           q.rows <= Nvfp4VectorRows(q.features, w->ne[1]) && !Nvfp4DeclaredGemmTakes(q, *w);
  } else {
    if (!std::ranges::contains(options, execution::kDeclaredFp4Inputs)) return false;
    if (q.row_invariant && std::ranges::contains(options, execution::kDeclaredFp4Decode)) {
      return true;
    }
    return !q.row_invariant && q.arch >= 120 && q.op != ir::Fused(ir::FusedKind::kMatMulGlu) &&
           q.rows <= 4 && w != nullptr && w->ne[0] != 0 && w->layout == Layout::kScaleAtoms &&
           w->ne[0] > kNvfp4AtomsVectorMaxK && w->ne[1] >= kNvfp4GemmWideOutputs;
  }
}

template <bool (*Base)(const execution::CapabilityQuery&)>
bool AcceptsVectorAdd(const execution::CapabilityQuery& q) {
  if (q.op != ir::Fused(ir::FusedKind::kMatMulAdd) || q.rows == 0 || q.rows > kMaxVectorRows) {
    return false;
  }
  auto product = q;
  product.op = ir::Primitive(ir::Op::kMatMul);
  std::array<execution::OperandFormat, ir::kMaxSources + ir::kMaxOutputs> operands{};
  std::size_t count = 0;
  const execution::OperandFormat* residual = nullptr;
  for (const auto& o : q.operands) {
    if (o.operand == 2) {
      residual = &o;
      continue;
    }
    if (count == operands.size()) return false;
    operands[count++] = o;
  }
  if (residual == nullptr) return false;
  if (residual->encoding != Encoding::kF32 || residual->layout != Layout::kDense ||
      !Packed(*residual, 4))
    return false;
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  if (x != nullptr && x->ne[0] != 0 && (x->ne[2] != 1 || x->ne[3] != 1)) return false;
  if (w != nullptr && w->ne[0] != 0 && x != nullptr && x->ne[0] != 0 && residual->ne[0] != 0 &&
      residual->ne != std::array{w->ne[1], x->ne[1], std::uint64_t{1}, std::uint64_t{1}}) {
    return false;
  }
  product.operands = std::span(operands).first(count);
  return Base(product);
}
template <bool (*Base)(const execution::CapabilityQuery&)>
bool AcceptsVectorRelu2(const execution::CapabilityQuery& q) {
  if (q.op != ir::Fused(ir::FusedKind::kMatMulRelu2) || q.rows == 0 || q.rows > kMaxVectorRows) {
    return false;
  }
  const auto* x = Operand(q, 1);
  if (x != nullptr && x->ne[0] != 0 && (x->ne[2] != 1 || x->ne[3] != 1)) return false;
  auto product = q;
  product.op = ir::Primitive(ir::Op::kMatMul);
  return Base(product);
}
// For kAffineSplit kVectorAdd: 4-bit bias-mode BF16 affine weights use
// Round 1's bf16_vector_product (kBf16F32 -> 1-part BF16 MMA) at rows = 2..16;
// because kMatMulAdd carries no ProductParams (param_bytes == 0), stealing
// rows > 1 in Round 0 would regress C2..C16 to 2-part F16. Keep rows = 1
// (direct-register F32 AffineBf16OffsetM1Kernel) for 4-bit bias-mode BF16 and
// allow the full 1..kMaxVectorRows band for all other affine split weights
// (zero-point GPTQ/AWQ/F16, F16-activation, etc.).
bool AcceptsAffineVectorAdd(const execution::CapabilityQuery& q) {
  const auto* w = Operand(q, 0);
  if (q.rows > 1 && w != nullptr && w->ne[0] != 0 && w->encoding == Encoding::kAffine &&
      w->layout == Layout::kSplit && !w->params.f16_activations && !w->params.zero_point &&
      !w->params.fractional_offset && w->params.bits == 4) {
    return false;
  }
  return AcceptsVectorAdd<&AcceptsVector>(q);
}
// Only an explicitly sealed ordinary product can select this approximate recipe.
// In particular, default and shape-only queries must never acquire it.
bool AcceptsI16(const execution::CapabilityQuery& q) {
  if (q.op != ir::Primitive(ir::Op::kMatMul) || q.params.size() < sizeof(ir::ProductParams) ||
      q.k == 0 || q.k % 32 || q.rows == 0 || q.rows > 16)
    return false;
  ir::ProductParams p{};
  std::memcpy(&p, q.params.data(), sizeof(p));
  if (p.arithmetic != ir::ProductArithmetic::kBlock32I16F32 ||
      p.accumulate != ir::Accumulate::kDefault || p.hint != ir::ProductHint::kNone)
    return false;
  p.arithmetic = ir::ProductArithmetic::kImplementation;
  auto base = q;
  base.params = std::as_bytes(std::span(&p, 1));
  // Explicitly sealed kBlock32I16F32 (gated to 1..4 rows in decode/verify,
  // 1..8 rows in Phase::kScore, 1..16 rows in row-invariant plans by
  // I16ProductMatch/SharedI16Match) bypasses AcceptsVector's Q8_0 4-row cap.
  if (!AcceptsProduct(base) || (q.policy.vector_rows != 0 && q.rows > q.policy.vector_rows))
    return false;
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* y = Operand(q, execution::kOutputOperand);
  return w && x && y && w->memory && x->memory && y->memory && w->ne[0] && w->ne[1] &&
         w->ne[2] == 1 && w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 && y->ne[2] == 1 &&
         y->ne[3] == 1 && q.k == w->ne[0] && q.n == w->ne[1] && q.rows == x->ne[1] &&
         !w->params.tensor_scale;
}
ir::ProductArithmetic I16Arithmetic(const execution::CapabilityQuery& /*q*/) {
  return ir::ProductArithmetic::kBlock32I16F32;
}
ir::ProductArithmetic AffineVectorArithmetic(const execution::CapabilityQuery& q) {
  if (q.row_invariant || q.rows > kMaxVectorRows) return ir::ProductArithmetic::kImplementation;
  if (q.op == ir::Fused(ir::FusedKind::kMatMulGlu)) {
    if (q.params.size() >= sizeof(ir::GluParams)) {
      ir::GluParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      if (p.arithmetic == ir::ProductArithmetic::kBf16F32) return ir::ProductArithmetic::kBf16F32;
    }
  } else if (q.params.size() >= sizeof(ir::ProductParams)) {
    ir::ProductParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    if (p.arithmetic == ir::ProductArithmetic::kBf16F32) return ir::ProductArithmetic::kBf16F32;
  }
  return ir::ProductArithmetic::kImplementation;
}

bool AcceptsPrepareI16(const execution::CapabilityQuery& q) {
  if (!CompiledFor(q.arch) || q.k == 0 || q.k >= (1ULL << 30) || q.k % 32 || q.rows == 0 ||
      q.rows > 16 || (q.policy.vector_rows != 0 && q.rows > q.policy.vector_rows))
    return false;
  const auto* x = Operand(q, 0);
  const auto* y = Operand(q, execution::kOutputOperand);
  return x && y && x->memory && y->memory &&
         x->ne == std::array{q.k, q.rows, std::uint64_t{1}, std::uint64_t{1}} &&
         x->encoding == Encoding::kF32 && x->layout == Layout::kDense && ProductRows(*x) &&
         y->encoding == Encoding::kU8 && y->layout == Layout::kDense && Packed(*y, 1) &&
         y->ne == std::array{(q.k / 32) * ir::kI16PreparedBlockBytes, q.rows, std::uint64_t{1},
                             std::uint64_t{1}};
}
bool AcceptsPreparedI16(const execution::CapabilityQuery& q) {
  auto ordinary = q;
  ordinary.op = ir::Primitive(ir::Op::kMatMul);
  if (!AcceptsI16(ordinary)) return false;
  const auto* p = Operand(q, 2);
  return p && p->memory && p->encoding == Encoding::kU8 && p->layout == Layout::kDense &&
         Packed(*p, 1) &&
         p->ne == std::array{(q.k / 32) * ir::kI16PreparedBlockBytes, q.rows, std::uint64_t{1},
                             std::uint64_t{1}};
}
bool AcceptsPreparedI16Glu(const execution::CapabilityQuery& q) {
  if (!CompiledFor(q.arch) || q.k == 0 || q.k >= (1ULL << 30) || q.k % 32 || q.n == 0 ||
      q.n >= (1ULL << 31) || q.rows == 0 || q.rows > 16 ||
      (q.policy.vector_rows != 0 && q.rows > q.policy.vector_rows))
    return false;
  if (q.params.size() < sizeof(ir::GluParams)) return false;
  ir::GluParams glu{};
  std::memcpy(&glu, q.params.data(), sizeof(glu));
  const bool kind_ok =
      glu.kind == ir::GluKind::kSwiGlu || glu.kind == ir::GluKind::kGeGluErf ||
      glu.kind == ir::GluKind::kGeGluTanh ||
      (glu.kind == ir::GluKind::kSwiGluClamp && std::isfinite(glu.limit) && glu.limit > 0.0F) ||
      (glu.kind == ir::GluKind::kSwiGluSoftcap && std::isfinite(glu.limit) && glu.limit > 0.0F &&
       std::isfinite(glu.up_limit) && glu.up_limit > 0.0F);
  if (glu.swapped || !kind_ok || glu.arithmetic != ir::ProductArithmetic::kBlock32I16F32)
    return false;
  const auto* g = Operand(q, 0);
  const auto* u = Operand(q, 1);
  const auto* x = Operand(q, 2);
  const auto* p = Operand(q, 3);
  const auto* y = Operand(q, execution::kOutputOperand);
  if (!g || !u || !x || !p || !y || !g->memory || !u->memory || !x->memory || !p->memory ||
      !y->memory)
    return false;
  if (g->encoding != Encoding::kQ8_0 || u->encoding != Encoding::kQ8_0 ||
      !format::IsSinglePartBlockOrDense(g->layout) ||
      !format::IsSinglePartBlockOrDense(u->layout) || g->params.tensor_scale ||
      u->params.tensor_scale || g->ne != u->ne || g->ne[0] != q.k || g->ne[1] != q.n ||
      g->ne[2] != 1 || g->ne[3] != 1)
    return false;
  if (x->encoding != Encoding::kF32 || x->layout != Layout::kDense || !ProductRows(*x) ||
      x->ne != std::array{q.k, q.rows, std::uint64_t{1}, std::uint64_t{1}})
    return false;
  if (y->encoding != Encoding::kF32 || y->layout != Layout::kDense || !Packed(*y, sizeof(float)) ||
      y->ne != std::array{q.n, q.rows, std::uint64_t{1}, std::uint64_t{1}})
    return false;
  return p->encoding == Encoding::kU8 && p->layout == Layout::kDense && Packed(*p, 1) &&
         p->ne == std::array{(q.k / 32) * ir::kI16PreparedBlockBytes, q.rows, std::uint64_t{1},
                             std::uint64_t{1}};
}

bool AcceptsVectorMulti(const execution::CapabilityQuery& q) {
  if (!CompiledFor(q.arch) || q.arch < 80 || q.row_invariant || q.rows == 0 ||
      q.rows > kMaxVectorRows || (q.policy.vector_rows != 0 && q.rows > q.policy.vector_rows) ||
      q.k == 0 || q.k >= (1ULL << 30) || (q.k % 512U) != 0U)
    return false;
  // Operands: w0..w_{m-1}, x, then outputs y0..y_{m-1} (operand >= kOutputOperand).
  std::uint8_t num_projs = 0;
  std::uint8_t num_inputs = 0;
  for (const auto& o : q.operands) {
    if (o.operand >= execution::kOutputOperand) continue;
    ++num_inputs;
    if (o.encoding == Encoding::kAffine) ++num_projs;
  }
  if (num_projs < 2 || num_projs > kMaxMultiProjs || num_inputs != num_projs + 1) return false;
  const auto* x = Operand(q, num_projs);
  const auto* w0 = Operand(q, 0);
  if (!w0 || !x || !w0->memory || !x->memory) return false;
  const std::uint64_t max_multi_rows = w0->params.fractional_offset ? kMaxVectorRows : 4U;
  if (q.rows > max_multi_rows) return false;
  if (x->encoding != Encoding::kF32 || x->layout != Layout::kDense || !ProductRows(*x) ||
      x->ne[0] != q.k || x->ne[1] != q.rows || x->ne[2] != 1 || x->ne[3] != 1)
    return false;
  const auto ok_group = [](std::uint32_t g) {
    return g == 32U || g == 64U || (g >= 128U && (g % 128U) == 0U);
  };
  const bool ok_scale = w0->params.scale == format::AffineScale::kBF16 ||
                        w0->params.scale == format::AffineScale::kF16 ||
                        w0->params.scale == format::AffineScale::kF32;
  if (w0->encoding != Encoding::kAffine ||
      (w0->layout != Layout::kSplit && w0->layout != Layout::kPermutedSplit) ||
      w0->params.bits != 4 || !ok_group(w0->params.group) || !ok_scale ||
      (q.k % w0->params.group) != 0U || !WeightReadable(*w0) || w0->ne[0] != q.k ||
      w0->ne[1] == 0 || w0->ne[1] >= (1ULL << 31) || w0->ne[2] != 1 || w0->ne[3] != 1)
    return false;
  if (w0->params.fractional_offset) {
    if (w0->params.i8_inputs) {
      if (w0->layout != Layout::kSplit || w0->params.group != 256U ||
          w0->params.scale != format::AffineScale::kF16 || w0->params.zero_point ||
          w0->params.f16_activations || w0->params.tensor_scale ||
          (q.features & execution::kDp4a) == 0U)
        return false;
    } else if ((q.features & execution::kF16Mma) == 0U) {
      return false;
    }
  }
  ir::ProductArithmetic arith = ir::ProductArithmetic::kImplementation;
  if (q.params.size() >= sizeof(ir::ProductParams)) {
    ir::ProductParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    if (p.hint != ir::ProductHint::kNone) return false;
    arith = p.arithmetic;
    if (p.arithmetic == ir::ProductArithmetic::kBf16F32) {
      if (w0->params.f16_activations || w0->params.zero_point || w0->params.fractional_offset)
        return false;
    } else if (p.arithmetic != ir::ProductArithmetic::kImplementation) {
      return false;
    }
  }
  if ((w0->params.group == 32U || w0->params.group == 64U) &&
      (arith != ir::ProductArithmetic::kBf16F32 || w0->params.f16_activations ||
       w0->params.zero_point || w0->params.fractional_offset))
    return false;
  for (std::uint8_t i = 1; i < num_projs; ++i) {
    const auto* wi = Operand(q, i);
    if (!wi || !wi->memory || wi->encoding != Encoding::kAffine || wi->layout != w0->layout ||
        wi->params.bits != 4 || wi->params.fractional_offset != w0->params.fractional_offset ||
        wi->params.i8_inputs != w0->params.i8_inputs || wi->params.group != w0->params.group ||
        wi->params.zero_point != w0->params.zero_point ||
        wi->params.f16_activations != w0->params.f16_activations ||
        wi->params.scale != w0->params.scale || !WeightReadable(*wi) || wi->ne[0] != q.k ||
        wi->ne[1] == 0 || wi->ne[1] >= (1ULL << 31) || wi->ne[2] != 1 || wi->ne[3] != 1)
      return false;
  }
  for (std::uint8_t i = 0; i < num_projs; ++i) {
    const auto* yi = Operand(q, static_cast<std::uint8_t>(execution::kOutputOperand + i));
    const auto* wi = Operand(q, i);
    if (yi != nullptr &&
        (yi->encoding != Encoding::kF32 || yi->layout != Layout::kDense || !Packed(*yi, 4) ||
         (yi->ne[0] != 0 &&
          yi->ne != std::array{wi->ne[1], q.rows, std::uint64_t{1}, std::uint64_t{1}})))
      return false;
  }
  return true;
}

bool AcceptsRows(const execution::CapabilityQuery& q) {
  if (!Accepts(q)) return false;
  const auto* w = Operand(q, 0);
  const auto* ids = Operand(q, 1);
  const auto* out = Operand(q, execution::kOutputOperand);
  if (!w || !ids || w->ne[0] == 0 || ids->ne[0] == 0) return true;
  return w->ne[0] < (1ULL << 30) && w->ne[1] < (1ULL << 31) && ids->ne[0] < (1ULL << 31) &&
         Packed(*ids, 4) && w->ne[2] == ids->ne[1] && w->ne[3] == ids->ne[2] && ids->ne[3] == 1 &&
         (!out || out->ne[0] == 0 ||
          out->ne == std::array{w->ne[0], ids->ne[0], ids->ne[1], ids->ne[2]});
}
bool FracQ4W4A8PipeFeatures(const execution::OperandFormat& w, std::uint32_t features) {
  constexpr std::uint32_t kNeeds = execution::kBf16Mma | execution::kInt8Mma | execution::kDp4a;
  return (features & kNeeds) == kNeeds && w.encoding == Encoding::kAffine &&
         w.layout == Layout::kSplit && w.params.bits == 4 && w.params.group == 256 &&
         w.params.scale == format::AffineScale::kF16 && !w.params.zero_point &&
         !w.params.f16_activations && w.params.fractional_offset && w.params.i8_inputs &&
         !w.params.tensor_scale && (w.ne[0] == 0 || (w.ne[0] % 256) == 0);
}
bool AffineGroupedPipeFeatures(const execution::OperandFormat& w, std::uint32_t features) {
  return (features & execution::kBf16Mma) != 0U && w.encoding == Encoding::kAffine &&
         w.layout == Layout::kSplit && !w.params.f16_activations && !w.params.zero_point &&
         !w.params.fractional_offset && !w.params.signed_codes &&
         (w.params.bits == 4 || w.params.bits == 5 || w.params.bits == 6 || w.params.bits == 8) &&
         (w.params.group == 32 || (w.params.group >= 64 && (w.params.group % 64) == 0)) &&
         (w.ne[0] == 0 || (w.ne[0] % 64) == 0);
}
bool AffineDensePipeFeatures(const execution::OperandFormat& w, std::uint32_t features) {
  return (features & execution::kBf16Mma) != 0U && w.encoding == Encoding::kAffine &&
         w.layout == Layout::kSplit && w.params.bits == 4 && !w.params.f16_activations &&
         !w.params.zero_point && !w.params.i8_inputs && !w.params.signed_codes &&
         (w.params.group == 32 || (w.params.group >= 64 && (w.params.group % 64) == 0)) &&
         (w.ne[0] == 0 || (w.ne[0] % 64) == 0);
}
bool Nvfp4GroupedPipeFeatures(const execution::OperandFormat& w, std::uint32_t features) {
  return (features & execution::kBf16Mma) != 0U && w.encoding == Encoding::kNvfp4 &&
         (w.layout == Layout::kSplit || w.layout == Layout::kScaleAtoms) &&
         (w.ne[0] == 0 || (w.ne[0] % 64) == 0);
}
bool Bf16GroupedPipeFeatures(const execution::OperandFormat& w, std::uint32_t features) {
  return (features & execution::kBf16Mma) != 0U && w.encoding == Encoding::kBF16 &&
         w.layout == Layout::kDense && (w.ne[0] == 0 || (w.ne[0] >= 32 && (w.ne[0] % 32) == 0));
}
ir::ProductArithmetic AffineGroupedArithmetic(const execution::CapabilityQuery& q) {
  const auto* w = Operand(q, 0);
  const auto* ids = Operand(
      q, q.op == ir::Fused(ir::FusedKind::kMatMulIdGlu) ? std::uint8_t{3} : std::uint8_t{2});
  if (!w ||
      (!AffineGroupedPipeFeatures(*w, q.features) && !Nvfp4GroupedPipeFeatures(*w, q.features) &&
       !Bf16GroupedPipeFeatures(*w, q.features))) {
    return ir::ProductArithmetic::kImplementation;
  }
  const std::uint64_t tokens = (ids && ids->ne[1] != 0) ? ids->ne[1] : q.rows;
  if (tokens < kGroupedGluMinRows) return ir::ProductArithmetic::kImplementation;
  return ir::ProductArithmetic::kBf16F32;
}
bool AcceptsGroupedImpl(const execution::CapabilityQuery& q, bool allow_fp8_bf16_out) {
  if (!Accepts(q)) return false;
  if (q.params.size() >= sizeof(ir::ProductParams)) {
    ir::ProductParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    if (p.arithmetic == ir::ProductArithmetic::kMxfp8F32) return false;
  }
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* ids = Operand(q, 2);
  const auto* out = Operand(q, execution::kOutputOperand);
  if (!w || !x || !ids) return true;
  const bool bf16_x = x->encoding == Encoding::kBF16;
  const bool bf16_out = out && out->encoding == Encoding::kBF16;
  const bool fp8_bf16_out =
      allow_fp8_bf16_out && !bf16_x && bf16_out && (q.features & execution::kHwFp8) != 0U &&
      Fp8MmaImageSupported() && q.policy.options &&
      std::ranges::contains(*q.policy.options, execution::kDeclaredFp8Inputs) &&
      w->params.fp8_inputs && Fp8Sm86DequantPipeFits(*w) && Fp8W8A8KOk(*w, w->ne[0]);
  if ((bf16_x || bf16_out) && !AffineGroupedPipeFeatures(*w, q.features) &&
      !Nvfp4GroupedPipeFeatures(*w, q.features) && !Bf16GroupedPipeFeatures(*w, q.features) &&
      !fp8_bf16_out) {
    return false;
  }
  if (!w->ne[0] || !x->ne[0] || !ids->ne[0]) return true;
  if (w->memory && w->memory->is_view) return false;
  if ((bf16_x || bf16_out) && ids->ne[1] < kGroupedGluMinRows) return false;
  if (w->ne[2] > 4096 || w->ne[3] != 1 || x->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
      x->ne[0] != w->ne[0] || x->ne[2] != ids->ne[1] || ids->ne[0] % x->ne[1] ||
      !Packed(*x, bf16_x ? 2 : 4))
    return false;
  if (!GroupedRouteBound({w->ne[2], ids->ne[0], ids->ne[1], x->ne[1]})) return false;
  if (ids->memory && (ids->memory->nb[0] != 4 || ids->memory->nb[1] % 4 ||
                      ids->memory->nb[1] / 4 < ids->ne[0] || ids->memory->nb[1] / 4 > INT32_MAX))
    return false;
  return !out || out->ne[0] == 0 ||
         out->ne == std::array{w->ne[1], ids->ne[0], ids->ne[1], std::uint64_t{1}};
}
bool AcceptsGrouped(const execution::CapabilityQuery& q) { return AcceptsGroupedImpl(q, false); }
// Screen the weight layout and activation capabilities here. The caller
// also checks the GLU kind and grouped row crossover.
bool GroupedGluScreened(const execution::OperandFormat& w, std::uint32_t features) {
  if (w.encoding == Encoding::kFitqTrellis && w.layout == Layout::kFitqTiles) return true;
  if ((features & execution::kBf16Mma) == 0U || w.params.f16_activations) return false;
  if (w.encoding == DecoderEncoding(DecoderId::kAffineSplit) &&
      w.layout == DecoderLayout(DecoderId::kAffineSplit))
    return true;
  if (w.encoding == Encoding::kMxfp8 &&
      (w.layout == Layout::kSplit || w.layout == Layout::kScaleAtoms))
    return true;
  if (w.encoding == Encoding::kFp8Scaled && w.layout == Layout::kSplit) return true;
  if (w.encoding == Encoding::kBF16 && w.layout == Layout::kDense) return true;
  return w.encoding == Encoding::kNvfp4 &&
         (w.layout == Layout::kSplit || w.layout == Layout::kScaleAtoms);
}
// fused.mul_mat_id_glu (gate [W, F, E], up [W, F, E], x [W, T], ids [U, T])
// -> [F, U, T] (Q35FUSE): one format for both weights, an unswapped GLU
// (affine SwiGLU, MXFP8 SwiGLU/SwiGluSoftcap, FITQ SwiGLU/GeGLU/Clamp/Softcap,
// NVFP4 SwiGLU/Clamp/Softcap, or NVFP4/BF16 ungated Relu2), the grouped product's geometry, and
// only where screened (GroupedGluScreened).
bool AcceptsGroupedGluImpl(const execution::CapabilityQuery& q, bool fp8_w8a8) {
  if (!Accepts(q)) return false;
  const auto* second_scale = Operand(q, 5);
  const auto* up_scale = Operand(q, 4);
  ir::MoeExpertsParams p{};
  if (q.params.size() < sizeof(p)) return false;
  std::memcpy(&p, q.params.data(), sizeof(p));
  if (p.glu.swapped || p.scale_input) return false;
  const auto* gate = Operand(q, 0);
  const auto* up = Operand(q, 1);
  const auto* x = Operand(q, 2);
  const auto* ids = Operand(q, 3);
  const auto* out = Operand(q, execution::kOutputOperand);
  if (!gate || !up || !x || !ids) return false;
  if (!fp8_w8a8 && !GroupedGluScreened(*gate, q.features)) return false;
  if (fp8_w8a8 && (gate->encoding != Encoding::kFp8Scaled || gate->layout != Layout::kSplit ||
                   gate->params.f16_activations || (q.features & execution::kHwFp8) == 0U))
    return false;
  const bool is_nvfp4 = gate->encoding == Encoding::kNvfp4;
  if (p.expert_scales != (second_scale != nullptr) || (second_scale && !up_scale)) return false;
  if ((p.stacked_gate_up || p.expert_scales) &&
      (!is_nvfp4 ||
       (p.glu.kind != ir::GluKind::kSwiGlu && p.glu.kind != ir::GluKind::kSwiGluClamp)))
    return false;
  const bool is_mxfp8 = gate->encoding == Encoding::kMxfp8;
  const bool is_fp8 = gate->encoding == Encoding::kFp8Scaled;
  const bool is_bf16 = gate->encoding == Encoding::kBF16;
  const bool is_fitq = gate->encoding == Encoding::kFitqTrellis;
  const bool glu_ok = [&] {
    if (is_fitq) {
      return p.glu.kind == ir::GluKind::kSwiGlu || p.glu.kind == ir::GluKind::kGeGluErf ||
             p.glu.kind == ir::GluKind::kGeGluTanh ||
             (p.glu.kind == ir::GluKind::kSwiGluClamp && std::isfinite(p.glu.limit) &&
              p.glu.limit > 0.0F) ||
             (p.glu.kind == ir::GluKind::kSwiGluSoftcap && std::isfinite(p.glu.limit) &&
              p.glu.limit > 0.0F && std::isfinite(p.glu.up_limit) && p.glu.up_limit > 0.0F);
    }
    if (is_nvfp4 && p.glu.kind != ir::GluKind::kRelu2) {
      if (up_scale && !p.expert_scales) return false;
      if (p.glu.kind == ir::GluKind::kSwiGlu) return true;
      return std::isfinite(p.glu.limit) && p.glu.limit > 0.0F &&
             (p.glu.kind == ir::GluKind::kSwiGluClamp ||
              (p.glu.kind == ir::GluKind::kSwiGluSoftcap && std::isfinite(p.glu.up_limit) &&
               p.glu.up_limit > 0.0F));
    }
    if (is_nvfp4 || is_bf16) return p.glu.kind == ir::GluKind::kRelu2;
    if (is_fp8) {
      if (p.glu.kind == ir::GluKind::kRelu2) {
        const std::uint64_t tok = ids->ne[1] != 0 ? ids->ne[1] : q.rows;
        if (tok >= kGroupedGluMinRows) {
          return fp8_w8a8 && (q.features & execution::kHwFp8) != 0U && Fp8MmaImageSupported() &&
                 q.policy.options &&
                 std::ranges::contains(*q.policy.options, execution::kDeclaredFp8Inputs) &&
                 gate->params.fp8_inputs && up->params.fp8_inputs &&
                 Fp8Sm86DequantPipeFits(*gate) && Fp8W8A8KOk(*gate, gate->ne[0]);
        }
        return true;
      }
      if (gate->params.tensor_scale) return false;
      if (p.glu.kind == ir::GluKind::kSwiGlu) return true;
      return p.glu.kind == ir::GluKind::kSwiGluSoftcap && std::isfinite(p.glu.limit) &&
             p.glu.limit > 0.0f && std::isfinite(p.glu.up_limit) && p.glu.up_limit > 0.0f;
    }
    if (is_mxfp8) {
      if (p.glu.kind == ir::GluKind::kSwiGlu) return true;
      return p.glu.kind == ir::GluKind::kSwiGluSoftcap && std::isfinite(p.glu.limit) &&
             p.glu.limit > 0.0f && std::isfinite(p.glu.up_limit) && p.glu.up_limit > 0.0f;
    }
    return p.glu.kind == ir::GluKind::kSwiGlu;
  }();
  if (!glu_ok) return false;
  for (const auto* scale : {up_scale, second_scale}) {
    if (!scale) continue;
    if (!is_nvfp4 || scale->encoding != Encoding::kF32 || scale->layout != Layout::kDense ||
        !Packed(*scale, 4))
      return false;
  }
  const bool bf16_x = x->encoding == Encoding::kBF16;
  const bool bf16_out = out && out->encoding == Encoding::kBF16;
  if (is_fitq && (bf16_x || bf16_out)) return false;
  if (is_nvfp4 && !Nvfp4GroupedPipeFeatures(*gate, q.features)) return false;
  if (is_bf16 && !Bf16GroupedPipeFeatures(*gate, q.features)) return false;
  const bool fp8_relu2_bf16_out =
      fp8_w8a8 && is_fp8 && p.glu.kind == ir::GluKind::kRelu2 && !bf16_x && bf16_out &&
      (q.features & execution::kHwFp8) != 0U && Fp8MmaImageSupported() && q.policy.options &&
      std::ranges::contains(*q.policy.options, execution::kDeclaredFp8Inputs) &&
      gate->params.fp8_inputs && Fp8Sm86DequantPipeFits(*gate) && Fp8W8A8KOk(*gate, gate->ne[0]);
  if (!is_nvfp4 && !is_bf16 && !is_fitq && (bf16_x || bf16_out) &&
      !AffineGroupedPipeFeatures(*gate, q.features) && !fp8_relu2_bf16_out)
    return false;
  if (!gate->ne[0] || !x->ne[0] || !ids->ne[0]) return true;
  if ((gate->memory && gate->memory->is_view) || (up->memory && up->memory->is_view)) return false;
  if (is_fitq) {
    if (up->encoding != gate->encoding || up->layout != gate->layout || up->ne != gate->ne ||
        up->params.rot_in != gate->params.rot_in || up->params.rot_out != gate->params.rot_out ||
        up->params.fitq_a8_block_size != gate->params.fitq_a8_block_size || p.hidden != gate->ne[1])
      return false;
    if ((gate->ne[0] % 16) != 0 || (gate->ne[1] % 16) != 0) return false;
  } else {
    if (up->encoding != gate->encoding || up->layout != gate->layout ||
        up->params != gate->params || up->ne != gate->ne ||
        gate->ne[1] != (p.stacked_gate_up ? 2ULL : 1ULL) * p.hidden)
      return false;
  }
  for (const auto* scale : {up_scale, second_scale}) {
    if (!scale || !scale->ne[0]) continue;
    const bool shape_e = scale->ne[0] == gate->ne[2] && scale->ne[1] == 1;
    const bool shape_1e = scale->ne[0] == 1 && scale->ne[1] == gate->ne[2];
    if ((!shape_e && !shape_1e) || scale->ne[2] != 1 || scale->ne[3] != 1) return false;
  }
  if ((is_nvfp4 || is_bf16) && ids->ne[1] < kGroupedGluMinRows) return false;
  if (!is_nvfp4 && !is_bf16 && !is_fitq && (bf16_x || bf16_out) && ids->ne[1] < kGroupedGluMinRows)
    return false;
  const DecoderId gate_decoder =
      is_fitq ? DecoderId::kFitqTiles
              : (is_fp8 ? DecoderId::kFp8ScaledSplit
                        : (is_mxfp8 ? (gate->layout == Layout::kScaleAtoms ? DecoderId::kMxfp8Atoms
                                                                           : DecoderId::kMxfp8Split)
                                    : (is_bf16 ? DecoderId::kBf16Dense : DecoderId::kAffineSplit)));
  if (!is_nvfp4 && !is_bf16 && !is_fitq && ids->ne[1] < kGroupedGluMinRows &&
      GroupedVectorRows(gate_decoder, static_cast<std::uint32_t>(gate->ne[0])) == 0)
    return false;
  if (gate->ne[2] > 4096 || gate->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || ids->ne[2] != 1 ||
      ids->ne[3] != 1 || x->ne[0] != gate->ne[0] || x->ne[1] != ids->ne[1] ||
      !Packed(*x, bf16_x ? 2 : 4))
    return false;
  if (!GroupedRouteBound({gate->ne[2], ids->ne[0], ids->ne[1], 1})) return false;
  if (ids->memory && (ids->memory->nb[0] != 4 || ids->memory->nb[1] % 4 ||
                      ids->memory->nb[1] / 4 < ids->ne[0] || ids->memory->nb[1] / 4 > INT32_MAX))
    return false;
  return !out || out->ne[0] == 0 ||
         out->ne == std::array{std::uint64_t{p.hidden}, ids->ne[0], ids->ne[1], std::uint64_t{1}};
}
bool AcceptsGroupedGlu(const execution::CapabilityQuery& q) {
  return AcceptsGroupedGluImpl(q, false);
}
bool AcceptsGroupedFp8W8A8(const execution::CapabilityQuery& q) {
  if ((q.features & execution::kHwFp8) == 0U || !Fp8MmaImageSupported()) return false;
  if (!q.policy.options || !std::ranges::contains(*q.policy.options, execution::kDeclaredFp8Inputs))
    return false;
  if (!AcceptsGroupedImpl(q, true)) return false;
  const auto* w = Operand(q, 0);
  const auto* ids = Operand(q, 2);
  if (!w || !ids || !w->params.fp8_inputs || !Fp8Sm86DequantPipeFits(*w)) return false;
  if (!Fp8W8A8KOk(*w, w->ne[0])) return false;
  if (ids->ne[1] != 0 && ids->ne[1] < kGroupedGluMinRows) return false;
  return true;
}
bool AcceptsGroupedGluFp8W8A8(const execution::CapabilityQuery& q) {
  if ((q.features & execution::kHwFp8) == 0U || !Fp8MmaImageSupported()) return false;
  if (!q.policy.options || !std::ranges::contains(*q.policy.options, execution::kDeclaredFp8Inputs))
    return false;
  if (!AcceptsGroupedGluImpl(q, true)) return false;
  const auto* gate = Operand(q, 0);
  const auto* up = Operand(q, 1);
  const auto* ids = Operand(q, 3);
  if (!gate || !up || !ids || !gate->params.fp8_inputs || !up->params.fp8_inputs ||
      !Fp8Sm86DequantPipeFits(*gate))
    return false;
  if (!Fp8W8A8KOk(*gate, gate->ne[0])) return false;
  if (ids->ne[1] != 0 && ids->ne[1] < kGroupedGluMinRows) return false;
  return true;
}
// fused.mul_mat_id_combine (w [F, W, E], x [F, lanes, T], ids [U, T],
// weights [U, T], shared? [W, T], shared_gate? [1, T]) -> [W, T] F32 (M3.7 W16B):
// 4-bit bias-mode affine split weights at prefill rows (>= kGroupedGluMinRows).
bool AcceptsGroupedCombine(const execution::CapabilityQuery& q) {
  if (!Accepts(q)) return false;
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* ids = Operand(q, 2);
  const auto* weights = Operand(q, 3);
  const auto* shared = Operand(q, 4);
  const auto* shared_gate = Operand(q, 5);
  const auto* out = Operand(q, execution::kOutputOperand);
  if (!w || !x || !ids || !weights) return false;
  if (!AffineGroupedPipeFeatures(*w, q.features)) return false;
  const bool bf16_x = x->encoding == Encoding::kBF16;
  if (!bf16_x && x->encoding != Encoding::kF32) return false;
  if (weights->encoding != Encoding::kF32 || weights->layout != Layout::kDense ||
      !Packed(*weights, 4))
    return false;
  if (shared_gate != nullptr && shared == nullptr) return false;
  if (shared != nullptr && (shared->encoding != Encoding::kF32 ||
                            shared->layout != Layout::kDense || !Packed(*shared, 4)))
    return false;
  if (shared_gate != nullptr && (shared_gate->encoding != Encoding::kF32 ||
                                 shared_gate->layout != Layout::kDense || !Packed(*shared_gate, 4)))
    return false;
  if (!w->ne[0] || !x->ne[0] || !ids->ne[0]) return true;
  if (w->memory && w->memory->is_view) return false;
  if (ids->ne[1] < kGroupedGluMinRows) return false;
  // Cross-CTA floating-point atomic scatter-add across U > 1 experts is
  // non-deterministic in CTA completion order; in deep sparse MoE + GDN models
  // (e.g. E=512, U=10, 48 layers), even 1-ULP FP32 order differences flip
  // discrete top-k router decisions across 1024*48 routings and cascade into
  // ~0.5-0.9 logit drift on solo C=1. Keep U > 1 on deterministic Bf16MoeDown +
  // MoeCombineKernel; allow fused scatter-add only when U == 1 (no atomic race).
  if (ids->ne[0] != 1) return false;
  if (w->ne[2] > 4096 || w->ne[3] != 1 || x->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
      x->ne[0] != w->ne[0] || x->ne[2] != ids->ne[1] || (x->ne[1] != 1 && x->ne[1] != ids->ne[0]) ||
      !Packed(*x, bf16_x ? 2 : 4))
    return false;
  if (!GroupedRouteBound({w->ne[2], ids->ne[0], ids->ne[1], x->ne[1]})) return false;
  if (ids->memory && (ids->memory->nb[0] != 4 || ids->memory->nb[1] % 4 ||
                      ids->memory->nb[1] / 4 < ids->ne[0] || ids->memory->nb[1] / 4 > INT32_MAX))
    return false;
  if (weights->ne[0] != ids->ne[0] || weights->ne[1] != ids->ne[1] || weights->ne[2] != 1 ||
      weights->ne[3] != 1)
    return false;
  if (shared != nullptr && (shared->ne[0] != w->ne[1] || shared->ne[1] != ids->ne[1] ||
                            shared->ne[2] != 1 || shared->ne[3] != 1))
    return false;
  if (shared_gate != nullptr && (shared_gate->ne[0] != 1 || shared_gate->ne[1] != ids->ne[1] ||
                                 shared_gate->ne[2] != 1 || shared_gate->ne[3] != 1))
    return false;
  return !out || out->ne[0] == 0 ||
         (out->encoding == Encoding::kF32 &&
          out->ne == std::array{w->ne[1], ids->ne[1], std::uint64_t{1}, std::uint64_t{1}});
}
bool AcceptsGroupedCombineFp8W8A8(const execution::CapabilityQuery& q) {
  if ((q.features & execution::kHwFp8) == 0U || !Fp8MmaImageSupported()) return false;
  if (!q.policy.options || !std::ranges::contains(*q.policy.options, execution::kDeclaredFp8Inputs))
    return false;
  if (!Accepts(q)) return false;
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* ids = Operand(q, 2);
  const auto* weights = Operand(q, 3);
  const auto* shared = Operand(q, 4);
  const auto* shared_gate = Operand(q, 5);
  const auto* out = Operand(q, execution::kOutputOperand);
  if (!w || !x || !ids || !weights) return false;
  if (!w->params.fp8_inputs || !Fp8Sm86DequantPipeFits(*w) || !Fp8W8A8KOk(*w, w->ne[0]))
    return false;
  if (x->encoding != Encoding::kF32) return false;
  if (weights->encoding != Encoding::kF32 || weights->layout != Layout::kDense ||
      !Packed(*weights, 4))
    return false;
  if (shared_gate != nullptr && shared == nullptr) return false;
  if (shared != nullptr && (shared->encoding != Encoding::kF32 ||
                            shared->layout != Layout::kDense || !Packed(*shared, 4)))
    return false;
  if (shared_gate != nullptr && (shared_gate->encoding != Encoding::kF32 ||
                                 shared_gate->layout != Layout::kDense || !Packed(*shared_gate, 4)))
    return false;
  if (!w->ne[0] || !x->ne[0] || !ids->ne[0]) return true;
  if (w->memory && w->memory->is_view) return false;
  if (ids->ne[1] < kGroupedGluMinRows) return false;
  // Deterministic fused scatter-add only when U == 1 (no cross-CTA atomic race).
  if (ids->ne[0] != 1) return false;
  if (w->ne[2] > 4096 || w->ne[3] != 1 || x->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
      x->ne[0] != w->ne[0] || x->ne[2] != ids->ne[1] || (x->ne[1] != 1 && x->ne[1] != ids->ne[0]) ||
      !Packed(*x, 4))
    return false;
  if (!GroupedRouteBound({w->ne[2], ids->ne[0], ids->ne[1], x->ne[1]})) return false;
  if (ids->memory && (ids->memory->nb[0] != 4 || ids->memory->nb[1] % 4 ||
                      ids->memory->nb[1] / 4 < ids->ne[0] || ids->memory->nb[1] / 4 > INT32_MAX))
    return false;
  if (weights->ne[0] != ids->ne[0] || weights->ne[1] != ids->ne[1] || weights->ne[2] != 1 ||
      weights->ne[3] != 1)
    return false;
  if (shared != nullptr && (shared->ne[0] != w->ne[1] || shared->ne[1] != ids->ne[1] ||
                            shared->ne[2] != 1 || shared->ne[3] != 1))
    return false;
  if (shared_gate != nullptr && (shared_gate->ne[0] != 1 || shared_gate->ne[1] != ids->ne[1] ||
                                 shared_gate->ne[2] != 1 || shared_gate->ne[3] != 1))
    return false;
  return !out || out->ne[0] == 0 ||
         (out->encoding == Encoding::kF32 &&
          out->ne == std::array{w->ne[1], ids->ne[1], std::uint64_t{1}, std::uint64_t{1}});
}
template <DecoderId Gate, DecoderId Up>
bool AcceptsMixed(const execution::CapabilityQuery& q) {
  if (!AcceptsVector(q)) return false;
  ir::GluParams p{};
  if (q.params.size() >= sizeof(p)) std::memcpy(&p, q.params.data(), sizeof(p));
  const auto* gate = Operand(q, p.swapped ? 1 : 0);
  const auto* up = Operand(q, p.swapped ? 0 : 1);
  return gate && up && gate->encoding == DecoderEncoding(Gate) &&
         gate->layout == DecoderLayout(Gate) && up->encoding == DecoderEncoding(Up) &&
         up->layout == DecoderLayout(Up);
}

std::string TemplateText(Template t, std::string_view mma) {
  switch (t) {
    case Template::kVector:
      return "VectorKernel<D, cols 1|2|4|8|16>: a warp per output row, 8 warps a block; each lane "
             "decodes 16-value segments at a 32-segment stride into registers (for K >= 8192 and "
             "up to four rows, four ahead of their sums) and sums each input row with fmaf in k "
             "order, then a warp sum, times the tensor scale";
    case Template::kPrepareI16:
      return "I16 Prepare kernel only: explicit paid U8 activation [72*(K/32), rows], "
             "align8; block {float d,uint32 padding0,int32 hi[8],lo[8]}, negative d raw-F32 "
             "fallback; no arithmetic authority";
    case Template::kPreparedI16Product:
      return "I16 Dot<1>, MultiDot<rows a pass 1|2|4|8|16, outputs a block 1|2|4> or, for K "
             "<= 1024, PackedDot<rows a pass 1|2|4> only (scheduled by rows, K and outputs; every "
             "schedule Dot<1>'s sums bit for bit); immutable explicit block72 payload plus live "
             "raw-X fallback dependency; same dual-DP4A/fixed four-warp F32 reduction as "
             "vector_i16, zero private workspace";
    case Template::kPreparedI16ProductGlu:
      return "I16 MultiDotGlu<rows a pass 1|2|4|8|16, outputs a block 1|2>: fused gate+up+GLU "
             "over shared prepared I16 block72 payload plus live raw-X fallback; exact MultiDot "
             "reduction order for gate and up followed by ir::GluKind's GLU in F32";
    case Template::kVectorI16:
      return "Prepare/ Dot<1>, MultiDot<rows a pass, outputs a block> or PackedDot<rows a pass>: "
             "block32 FP32 maxabs/32512 scale; signed16 activation codes split into signed int8 "
             "high/low planes; nonfinite/out-of-range blocks use original F32; Q8 weights decoded "
             "on chip, dual DP4A with fixed four-warp shared/warp reduction and F32 "
             "accumulation; MultiDot reuses activation loads across outputs and passes over rows, "
             "PackedDot packs short rows' outputs into one block, neither changing arithmetic; "
             "72 bytes/block/row caller-owned workspace aligned 8, two PDL launches: "
             "llmp::kernels::decode::i16::(anonymous namespace)::Prepare and "
             "Dot<1>/MultiDot<P, Outs>/PackedDot<P>";
    case Template::kVectorGlu:
      return "VectorGluKernel<gate, up, cols 1|2|4|8|16>: VectorKernel's sums of the gate's and "
             "the up's rows, each times its tensor scale, then ir::GluKind's GLU in F32";
    case Template::kVectorQ8:
      return "QuantizeQ8_1Kernel + VectorQ8Kernel<cols 1|2|4|8|16>: block-32 INT8 activation "
             "quantization into caller-owned scratch with multi-output dp4a over Q1_0 / PQ2_0 "
             "weights, scaled and summed in F32, row-invariant";
    case Template::kVectorGluQ8:
      return "QuantizeQ8_1Kernel + VectorGluQ8Kernel<cols 1|2|4|8|16>: fused gate+up "
             "VectorQ8Kernel sharing one quantized INT8 activation scratch buffer, then "
             "ir::GluKind's GLU in F32, row-invariant";
    case Template::kPrepareQ8Rows:
      return "QuantizeQ8_1Kernel<kQ1BitTransposed> alone (Q1_0 bit-transposed / PQ2_0 stride-4 "
             "block-32 INT8 input quantization) into U8 payload [Q8PreparedBytes(K, rows)], shared "
             "by sibling prepared_q8_product nodes";
    case Template::kPreparedQ8Product:
      return "Q1_0 / PQ2_0 VectorQ8Kernel over prepare_q8_rows(x) payload (bit-identical "
             "to vector_q8, zero private scratch)";
    case Template::kVectorMulti:
      return "AffinePrepareKernel + AffinePersistentMultiKernel: 2-3 sibling 4-bit affine "
             "projections sharing one prepared input and one persistent stream-K grid (2 CTAs/SM)";
    case Template::kVectorAdd:
      return "VectorKernel / VectorOutsKernel / StagedAtomsKernel with register + c residual "
             "epilogue (fused.mul_mat_add: zero extra SMEM, exact F32 add)";
    case Template::kVectorRelu2:
      return "VectorKernel / VectorOutsKernel / StagedAtomsKernel with register max(out, 0)^2 "
             "epilogue (fused.mul_mat_relu2: zero extra SMEM, bit-exact with Relu2Kernel)";
    case Template::kMatrix:
      return std::format(
          "TileKernel<D, 16|64 rows, mma>: 64 outputs by 16 or 64 rows a block of 128 threads, "
          "k 32 a step; inputs rounded to {0} and the weight tile decoded to {0} in shared memory "
          "(rows padded by 8), mma.sync m16n8k16 {0} with F32 accumulators, times the tensor "
          "scale",
          mma);
    case Template::kMatrixFma:
      return "TileKernel<D, 16|64 rows, fma>: the matrix tiles in F32 shared memory (rows padded "
             "by 1), fmaf in k order, times the tensor scale";
    case Template::kGrouped:
      return std::format(
          "TileKernel<D, 16|64 rows, grouped>: the matrix tiles ({}) over each "
          "expert's pairs of a worklist sorted by expert, a block per 64 outputs and expert, rows "
          "gathered from the input and scattered to the output, each expert's operand from a "
          "device array",
          mma == "f32" ? "F32 fmaf in k order" : std::format("{} mma.sync", mma));
    case Template::kGroupedGlu:
      return std::format(
          "GroupedPipeKernel<D, glu>: the grouped pipe ({} mma.sync, 64-row tiles, ldmatrix, two "
          "shared-memory stages, an expert's tiles over grid z) over a gate and an up weight, 64 "
          "outputs of each a block interleaved by warp column, each sum the grouped product's "
          "bit for bit, then GGML's CUDA SwiGLU under -use_fast_math of the pair (inline PTX) "
          "into the output; the resident worklist compacts both weights' experts slot for slot",
          mma);
    case Template::kGroupedCombine:
      return std::format(
          "AffineGroupedPipeKernel<combine>: AffineMoeCombineInitKernel (optional shared * "
          "sigmoid(shared_gate), or zero-init) into [W, T] F32, then grouped pipe ({} mma.sync, "
          "64/128-row tiles) with half-tile F32 SMEM staging and coalesced red.add.f32 "
          "scatter-add directly into [W, T] F32",
          mma);
    case Template::kRows:
      return "RowsKernel<D>: a block of 128 threads per id, segments decoded to F32 times the "
             "tensor scale; an id outside the matrix writes zeros and sets the flag";
    case Template::kDequantGemm:
      return std::format(
          "ConvertInputKernel (the input rounded to {0}, gathered by the input order for "
          "act-order weights) into the call's scratch, then per slice of at most {1} MiB of "
          "{0} weight rows DequantRowsKernel (the decoder's F32 values rounded once) and one "
          "cublasGemmEx (CUBLAS_COMPUTE_32F, F32 output, the step program's cuBLAS handle, "
          "default math) into the output",
          mma, kDequantSliceBytes >> 20U);
    case Template::kDequantGemmGlu:
      return "AffineDensePipeKernel<kGlu=true>: 256x128x64 fused gate+up+SwiGLU dense MMA pipe "
             "(BF16 or F32 input and output, F32 accumulation, GgmlFastSwiGlu epilogue)";
    case Template::kDequantGemmHcMix:
      return "AffineDensePipeHcMixKernel: 128x128x64 (2 CTAs/SM) fused 4-bit MLX BF16 hc_up + "
             "4-stream HcMixBf16 epilogue (zero gate DRAM traffic, bit-identical to unfused)";
    case Template::kFp8Gemm:
      return "QuantizeKernel (the input per row and 128-value group to E4M3 with an F32 scale "
             "max(max |x|, 1e-10) / 448, satfinite round to nearest) into the call's scratch, "
             "then CUTLASS 4.8.1's SM120 blockwise-scaled FP8 GEMM (scales 1 x 128 x 128 applied "
             "per K block in F32, tile 128 x 128 x 128 cooperative above 256 rows, 64 x 128 x 128 "
             "ping-pong otherwise, CTA swizzle 8 when the weight exceeds the L2, F32 output)";
    case Template::kFp8GluGemm:
      return "GluQuantizeKernel (fused.glu_mul_mat: each value of the input GGML's CUDA GLU "
             "formula of gate and up, -use_fast_math as GGML's unary.cu, never stored, then "
             "QuantizeKernel's E4M3 codes and scales) into the call's scratch, then fp8_gemm's "
             "CUTLASS GEMM; with a residual (w, gate, up, b), the fp8_gemm_add epilogue";
    case Template::kFp8GemmAdd:
      return "QuantizeKernel into the call's scratch, then fp8_gemm's CUTLASS GEMM whose "
             "epilogue adds the residual (fused.mul_mat_add: LinearCombination alpha = beta = "
             "1, F32 C, one rounding as the product then the add)";
    case Template::kPrepareFp8Rows:
      return "QuantizeKernel alone (fp8_gemm's input quantization: per row and 128-value group to "
             "E4M3 with an F32 scale max(max |x|, 1e-10) / 448, satfinite round to nearest) into "
             "the U8 payload [codes rows x K, then from the next 256 bytes scales K / 128 x "
             "rows], shared by every prepared_fp8_gemm of the input";
    case Template::kPreparedFp8Gemm:
      return "fp8_gemm's CUTLASS GEMM over the payload of prepare_fp8_rows (the same codes and "
             "scales fp8_gemm quantizes into its scratch, so the same sums bit for bit); raw x a "
             "read dependency only; scratch CUTLASS's workspace";
    case Template::kRmsNormPrepareFp8:
      return "RmsNormQuantizeKernel (GGML rms_norm_f32 reduction order and weight multiply fused "
             "with QuantizeKernel into the U8 prepared payload and optional F32 normed rows, "
             "bit-identical to rms_norm_mul + prepare_fp8_rows)";
    case Template::kFp4Gemm:
      return "QuantizeRowsKernel (the input per row to NVFP4: row scale max |x| / (6 x 448), each "
             "16 values' E4M3 scale searched as GGML's quantize_mmq_nvfp4, -use_fast_math as "
             "llmp.nvfp4.gemm.cutlass's) into the call's scratch, then CUTLASS 4.8.1's SM120 "
             "block-scaled NVFP4 GEMM (tile 128 x 128 x 256 ping-pong, tiles swizzled 8 along N "
             "from 1,024 rows, F32 PerRowLinCombPerRowBiasEltAct epilogue: the row scale times "
             "the tensor scale), llmp.nvfp4.gemm.cutlass's arithmetic bit for bit";
    case Template::kFp4GluGemm:
      return "QuantizeRowsKernel over GGML's CUDA GLU formula of gate and up (fused.glu_mul_mat, "
             "each value computed twice, never stored) into the call's scratch, then fp4_gemm's "
             "CUTLASS GEMM; with a residual (w, gate, up, b), the fp4_gemm_add epilogue";
    case Template::kFp4GemmAdd:
      return "QuantizeRowsKernel into the call's scratch, then fp4_gemm's CUTLASS GEMM whose "
             "epilogue adds the residual (fused.mul_mat_add: beta 1, F32 C, one rounding as the "
             "product then the add)";
    case Template::kFp4GemmRelu2:
      return "QuantizeRowsKernel into the call's scratch, then fp4_gemm's CUTLASS GEMM whose "
             "epilogue applies max(d, 0)^2 (fused.mul_mat_relu2)";
    case Template::kPrepareFp4Rows:
      return "QuantizeRowsKernel alone (fp4_gemm's input quantization) into the U8 payload "
             "[codes rows x K / 2, scale atoms of the rows padded to 128, each padded row's F32 "
             "scale, each from a 256-byte boundary], shared by every prepared_fp4_gemm of the "
             "input";
    case Template::kPreparedFp4Gemm:
      return "AlphaKernel (each row's scale times the weight's tensor scale, fp4_gemm's alpha) "
             "into the call's scratch, then fp4_gemm's CUTLASS GEMM over the payload of "
             "prepare_fp4_rows (the same codes and scales, so the same sums bit for bit); raw x "
             "a read dependency only";
    case Template::kRmsNormPrepareFp4:
      return "RmsNormQuantizeFp4Kernel (GGML rms_norm_f32 reduction order and weight multiply "
             "fused with NVFP4 QuantizeBlock into the U8 prepared payload and optional normed "
             "rows, bit-identical to rms_norm_mul + prepare_fp4_rows)";
    case Template::kCount:
      break;
  }
  return "";
}

// One declaration, with its operand rules in storage that outlives the
// registry (Table() below never reallocates).
struct Declared {
  Bound bound;
  std::string name;
  std::string splits;  // the implementation a split form divides (Capability::splits)
  std::string variant;
  std::array<OperandRule, 4> rules{};
  std::size_t rule_count = 0;
};

Declared Declare(const Bound& b) {
  Declared d;
  d.bound = b;
  d.name = ImplementationName(b);
  if (b.tmpl == Template::kPrepareFp8Rows || b.tmpl == Template::kPreparedFp8Gemm ||
      b.tmpl == Template::kRmsNormPrepareFp8 || b.tmpl == Template::kPrepareFp4Rows ||
      b.tmpl == Template::kPreparedFp4Gemm || b.tmpl == Template::kRmsNormPrepareFp4 ||
      b.tmpl == Template::kPrepareQ8Rows || b.tmpl == Template::kPreparedQ8Product) {
    Bound whole = b;
    whole.tmpl =
        (b.tmpl == Template::kPrepareQ8Rows || b.tmpl == Template::kPreparedQ8Product)
            ? Template::kVectorQ8
            : (b.tmpl == Template::kPrepareFp8Rows || b.tmpl == Template::kPreparedFp8Gemm ||
                       b.tmpl == Template::kRmsNormPrepareFp8
                   ? Template::kFp8Gemm
                   : Template::kFp4Gemm);
    d.splits = ImplementationName(whole);
  }
  const std::uint32_t k_multiple = std::max(DecoderKMultiple(b.gate), DecoderKMultiple(b.up));
  // Affine tiles and GEMMs take F16 for a format with f16_activations (F11-2a).
  const std::string mma = DecoderEncoding(b.gate) == Encoding::kAffine
                              ? std::string("bf16 (f16 for f16_activations)")
                              : std::string(DecoderMmaElement(b.gate));
  d.variant = std::format("{}; decoder {}", TemplateText(b.tmpl, mma), DecoderName(b.gate));
  if (b.tmpl == Template::kVectorGlu) {
    d.variant += std::format(" (gate), {} (up)", DecoderName(b.up));
  }
  d.variant += std::format(
      "; segments of {} values, K a multiple of {}; accepts the build's SASS architectures, K "
      "below 2^30, N below 2^31",
      kSegment, k_multiple);
  if (b.gate == DecoderId::kAffinePermuted && b.tmpl != Template::kRows) {
    d.variant +=
        "; act-order (D-133): the input gathered by each weight's input order into the call's "
        "scratch (an entry past K reads 0), then affine.split's kernel over the same bytes";
  }
  if (b.by_rows) {
    d.variant +=
        b.tmpl == Template::kGrouped
            ? std::format(
                  "; at most {} tokens on sm_121 in launch.h GroupedVectorRows (AffineSplit at K "
                  "2048; Mxfp8Split and Mxfp8Atoms at any K), a warp an output row over each "
                  "expert's pairs with F32 inputs (GroupedVectorKernel), else the tiles, so not "
                  "row-invariant",
                  GroupedVectorRows(b.gate, 2048))
            : std::string(
                  "; the tensor-core form by the device's measured table at this row "
                  "count (affine_tiles.h), so not row-invariant");
  }
  if (b.w4a8) {
    d.variant += *b.w4a8 == W4A8Input::kInt8
                     ? "; nvfp4_w4a8.cu: each 16-value input block rounded to int8 under an F32 "
                       "scale max |x| / 127 into the call's scratch (lossy, "
                       "nvfp4_int8_activations), then dp4a over the weight's E2M1 "
                       "codes as int8 2 x value, block terms scaled and summed in F32, "
                       "row-invariant"
                     : "; nvfp4_w4a8.cu: the input quantized as llmp.nvfp4.gemm.cutlass's "
                       "QuantizeDenseRows (the checkpoint's declared W4A4) into the call's "
                       "scratch, codes as int8 2 x value, then dp4a over the weight's E2M1 "
                       "codes, block terms exact in F32 and summed in F32, row-invariant";
  }
  if (b.fp8_w8a8) {
    d.variant += "; declared W8A8 FP8 MMA (kDeclaredFp8Inputs)";
  }
  if (b.tmpl == Template::kVector && b.gate == DecoderId::kQ8_0Blocks) {
    d.variant +=
        "; priority 16 for sm_121 true 2D weight/input, otherwise 3; F32 activation "
        "accuracy preference, subject to ordinary capability checks";
  }
  switch (b.tmpl) {
    case Template::kVector:
      d.rules = {
          WeightRule(0, b.gate),
          DenseRule(1, b.gate == DecoderId::kAffineSplit ? std::span<const Encoding>(kF32OrBf16)
                                                         : std::span<const Encoding>(kF32)),
          {}};
      d.rule_count = 2;
      break;
    case Template::kVectorQ8:
    case Template::kVectorI16:
    case Template::kMatrix:
    case Template::kMatrixFma:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32), {}};
      d.rule_count = 2;
      break;
    case Template::kDequantGemm:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32OrBf16), {}};
      d.rule_count = 2;
      break;
    case Template::kDequantGemmGlu:
      d.rules = {WeightRule(0, b.gate), WeightRule(1, b.up), DenseRule(2, kF32OrBf16)};
      d.rule_count = 3;
      break;
    case Template::kDequantGemmHcMix:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32OrBf16), DenseRule(2, kF32OrBf16)};
      d.rule_count = 3;
      break;
    case Template::kFp8Gemm:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32OrBf16), {}};
      d.rule_count = 2;
      break;
    case Template::kFp4Gemm:
    case Template::kFp4GemmRelu2:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32), {}};
      d.rule_count = 2;
      break;
    case Template::kFp8GemmAdd:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32OrBf16), DenseRule(2, kF32)};
      d.rule_count = 3;
      break;
    case Template::kFp4GemmAdd:
      // (w, x, b): AcceptsFp4GemmAdd checks the rest (F32 or BF16 residual).
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32), DenseRule(2, kF32OrBf16)};
      d.rule_count = 3;
      break;
    case Template::kVectorAdd:
      // (w, x, b): AcceptsVectorAdd checks the rest.
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32), DenseRule(2, kF32)};
      d.rule_count = 3;
      break;
    case Template::kVectorRelu2:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32), {}};
      d.rule_count = 2;
      break;
    case Template::kFp8GluGemm:
    case Template::kFp4GluGemm:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32OrBf16), DenseRule(2, kF32OrBf16)};
      d.rule_count = 3;
      break;
    case Template::kPrepareFp8Rows:
    case Template::kPrepareFp4Rows:
    case Template::kPrepareQ8Rows:
      d.rules = {DenseRule(0, kF32), {}, {}};
      d.rule_count = 1;
      break;
    case Template::kRmsNormPrepareFp8:
    case Template::kRmsNormPrepareFp4:
      d.rules = {DenseRule(0, kF32), DenseRule(1, kF32), {}};
      d.rule_count = 2;
      break;
    case Template::kPreparedFp8Gemm:
    case Template::kPreparedFp4Gemm:
    case Template::kPreparedQ8Product:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32), DenseRule(2, kU8)};
      d.rule_count = 3;
      break;
    case Template::kPrepareI16:
      d.rules = {DenseRule(0, kF32), {}, {}};
      d.rule_count = 1;
      break;
    case Template::kPreparedI16Product:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32), DenseRule(2, kU8)};
      d.rule_count = 3;
      break;
    case Template::kPreparedI16ProductGlu:
      d.rules = {WeightRule(0, b.gate), WeightRule(1, b.up), DenseRule(2, kF32), DenseRule(3, kU8)};
      d.rule_count = 4;
      break;
    case Template::kVectorGlu:
    case Template::kVectorGluQ8:
      d.rules = {WeightRule(0, b.gate), WeightRule(1, b.up), DenseRule(2, kF32)};
      d.rule_count = 3;
      if (b.gate != b.up) {
        d.rules[0] = {.operand = 0};
        d.rules[1] = {.operand = 1};
      }
      break;
    case Template::kVectorMulti:
      d.rules = {WeightRule(0, b.gate), WeightRule(1, b.gate), {}};
      d.rule_count = 2;
      break;
    case Template::kGrouped:
      d.rules = {WeightRule(0, b.gate),
                 DenseRule(1, (b.gate == DecoderId::kAffineSplit ||
                               b.gate == DecoderId::kNvfp4Split || b.gate == DecoderId::kNvfp4Atoms)
                                  ? std::span<const Encoding>(kF32OrBf16)
                                  : std::span<const Encoding>(kF32)),
                 DenseRule(2, kI32)};
      d.rule_count = 3;
      break;
    case Template::kRows:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kI32), {}};
      d.rule_count = 2;
      break;
    case Template::kGroupedGlu:
      d.rules = {WeightRule(0, b.gate), WeightRule(1, b.gate),
                 DenseRule(2, (b.gate == DecoderId::kAffineSplit ||
                               b.gate == DecoderId::kNvfp4Split || b.gate == DecoderId::kNvfp4Atoms)
                                  ? std::span<const Encoding>(kF32OrBf16)
                                  : std::span<const Encoding>(kF32)),
                 DenseRule(3, kI32)};
      d.rule_count = 4;
      break;
    case Template::kGroupedCombine:
      d.rules = {WeightRule(0, b.gate), DenseRule(1, kF32OrBf16), DenseRule(2, kI32),
                 DenseRule(3, kF32)};
      d.rule_count = 4;
      break;
    case Template::kCount:
      break;
  }
  return d;
}

const std::vector<Declared>& Table() {
  static const std::vector<Declared> table = [] {
    std::vector<Declared> t;
    for (std::size_t i = 0; i < kDecoderCount; ++i) {
      const auto id = static_cast<DecoderId>(i);
      for (std::size_t j = 0; j < static_cast<std::size_t>(Template::kCount); ++j) {
        if (id == DecoderId::kExl3Ring && static_cast<Template>(j) != Template::kRows) continue;
        if (id == DecoderId::kFitqRows && static_cast<Template>(j) != Template::kRows) continue;
        if (id == DecoderId::kFitqTiles) {
          const auto tmpl = static_cast<Template>(j);
          if (tmpl != Template::kVector && tmpl != Template::kMatrix &&
              tmpl != Template::kGrouped && tmpl != Template::kGroupedGlu) {
            continue;
          }
          t.push_back(Declare({.tmpl = tmpl, .gate = id, .up = id}));
          continue;
        }
        if (static_cast<Template>(j) == Template::kMatrix && !DecoderHasMma(id)) continue;
        // Q35PF: GGML's block_nvfp4 too; F9b-SPEED: Q1_0 and PQ2_0 (BF16);
        // NB-Bolt-74B-SPEED: split NVFP4 (W4A16_NVFP4, BF16 with tensor scale);
        // other decoders keep their own prefill products until screened.
        if (static_cast<Template>(j) == Template::kDequantGemm && id != DecoderId::kAffineSplit &&
            id != DecoderId::kAffinePermuted && id != DecoderId::kNvfp4GgmlBlocks &&
            id != DecoderId::kNvfp4Split && id != DecoderId::kNvfp4Atoms &&
            id != DecoderId::kQ1_0Blocks && id != DecoderId::kPq2_0Blocks &&
            id != DecoderId::kFp8ScaledSplit)
          continue;
        if (static_cast<Template>(j) == Template::kDequantGemmGlu &&
            id != DecoderId::kAffineSplit && id != DecoderId::kAffinePermuted &&
            id != DecoderId::kFp8ScaledSplit && id != DecoderId::kNvfp4Split &&
            id != DecoderId::kNvfp4Atoms)
          continue;
        if (static_cast<Template>(j) == Template::kDequantGemmHcMix &&
            id != DecoderId::kAffineSplit)
          continue;
        if ((static_cast<Template>(j) == Template::kFp8Gemm ||
             static_cast<Template>(j) == Template::kFp8GluGemm ||
             static_cast<Template>(j) == Template::kFp8GemmAdd ||
             static_cast<Template>(j) == Template::kPrepareFp8Rows ||
             static_cast<Template>(j) == Template::kPreparedFp8Gemm ||
             static_cast<Template>(j) == Template::kRmsNormPrepareFp8) &&
            (id != DecoderId::kFp8ScaledSplit || !fp8::Available()))
          continue;
        // Q35FUSE: the fused grouped GLU, declared for the screened decoder
        // only (AcceptsGroupedGlu: GroupedGluScreened); RunGroupedGlu takes
        // any MMA decoder but act-order for a screen to declare it.
        if (static_cast<Template>(j) == Template::kGroupedGlu && id != DecoderId::kAffineSplit &&
            id != DecoderId::kMxfp8Split && id != DecoderId::kMxfp8Atoms &&
            id != DecoderId::kNvfp4Split && id != DecoderId::kNvfp4Atoms &&
            id != DecoderId::kFp8ScaledSplit && id != DecoderId::kBf16Dense)
          continue;
        if (static_cast<Template>(j) == Template::kGroupedCombine &&
            id != DecoderId::kAffineSplit && id != DecoderId::kFp8ScaledSplit)
          continue;
        if ((static_cast<Template>(j) == Template::kFp4Gemm ||
             static_cast<Template>(j) == Template::kFp4GluGemm ||
             static_cast<Template>(j) == Template::kFp4GemmAdd ||
             static_cast<Template>(j) == Template::kFp4GemmRelu2 ||
             static_cast<Template>(j) == Template::kPrepareFp4Rows ||
             static_cast<Template>(j) == Template::kPreparedFp4Gemm ||
             static_cast<Template>(j) == Template::kRmsNormPrepareFp4) &&
            (id != DecoderId::kNvfp4Atoms || !fp4::Available()))
          continue;
        if ((static_cast<Template>(j) == Template::kVectorI16 ||
             static_cast<Template>(j) == Template::kPrepareI16 ||
             static_cast<Template>(j) == Template::kPreparedI16Product ||
             static_cast<Template>(j) == Template::kPreparedI16ProductGlu) &&
            id != DecoderId::kQ8_0Blocks)
          continue;
        if ((static_cast<Template>(j) == Template::kVectorQ8 ||
             static_cast<Template>(j) == Template::kVectorGluQ8) &&
            id != DecoderId::kQ1_0Blocks && id != DecoderId::kPq2_0Blocks)
          continue;
        if ((static_cast<Template>(j) == Template::kPrepareQ8Rows ||
             static_cast<Template>(j) == Template::kPreparedQ8Product) &&
            id != DecoderId::kQ1_0Blocks && id != DecoderId::kPq2_0Blocks)
          continue;
        if (static_cast<Template>(j) == Template::kVectorAdd) {
          if (id == DecoderId::kAffineSplit || id == DecoderId::kAffinePermuted) {
            t.push_back(
                Declare({.tmpl = Template::kVectorAdd, .gate = id, .up = id, .by_rows = true}));
            continue;
          }
          if (id != DecoderId::kFp8ScaledSplit && id != DecoderId::kMxfp8Split &&
              id != DecoderId::kMxfp8Atoms && id != DecoderId::kNvfp4Split &&
              id != DecoderId::kNvfp4Atoms)
            continue;
        }
        if (static_cast<Template>(j) == Template::kVectorRelu2) {
          if (id != DecoderId::kFp8ScaledSplit && id != DecoderId::kMxfp8Split &&
              id != DecoderId::kMxfp8Atoms && id != DecoderId::kNvfp4Split &&
              id != DecoderId::kNvfp4Atoms)
            continue;
        }
        if (static_cast<Template>(j) == Template::kVectorMulti) {
          if (id == DecoderId::kAffineSplit || id == DecoderId::kAffinePermuted) {
            t.push_back(
                Declare({.tmpl = Template::kVectorMulti, .gate = id, .up = id, .by_rows = true}));
          }
          continue;
        }
        if (id == DecoderId::kFp8ScaledSplit &&
            static_cast<Template>(j) == Template::kGroupedCombine) {
          t.push_back(
              Declare({.tmpl = Template::kGroupedCombine, .gate = id, .up = id, .fp8_w8a8 = true}));
          continue;
        }
        t.push_back(Declare({.tmpl = static_cast<Template>(j), .gate = id, .up = id}));
        if (id == DecoderId::kFp8ScaledSplit &&
            (static_cast<Template>(j) == Template::kDequantGemm ||
             static_cast<Template>(j) == Template::kDequantGemmGlu ||
             static_cast<Template>(j) == Template::kGrouped ||
             static_cast<Template>(j) == Template::kGroupedGlu)) {
          t.push_back(
              Declare({.tmpl = static_cast<Template>(j), .gate = id, .up = id, .fp8_w8a8 = true}));
        }
        // An affine vector's tensor-core form by rows (DevThresh), pre-Blackwell
        // small-M NVFP4 MMA by rows, and a grouped product's vector form at few
        // tokens (Q35-C9).
        if ((DecoderEncoding(id) == Encoding::kAffine &&
             (static_cast<Template>(j) == Template::kVector ||
              static_cast<Template>(j) == Template::kVectorGlu)) ||
            ((id == DecoderId::kNvfp4Split || id == DecoderId::kNvfp4Atoms) &&
             (static_cast<Template>(j) == Template::kVector ||
              static_cast<Template>(j) == Template::kVectorGlu ||
              static_cast<Template>(j) == Template::kVectorAdd ||
              static_cast<Template>(j) == Template::kVectorRelu2)) ||
            ((static_cast<Template>(j) == Template::kGrouped ||
              static_cast<Template>(j) == Template::kGroupedGlu) &&
             GroupedVectorRows(id, 2048) != 0))
          t.push_back(
              Declare({.tmpl = static_cast<Template>(j), .gate = id, .up = id, .by_rows = true}));
      }
    }
    for (const auto& [gate, up] : kMixedGlu) {
      t.push_back(Declare({.tmpl = Template::kVectorGlu, .gate = gate, .up = up}));
    }
    // The NVFP4 integer forms (XM8c, AcceptsW4A8).
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms})
      for (const Template tmpl :
           {Template::kVector, Template::kVectorAdd, Template::kVectorRelu2, Template::kVectorGlu})
        for (const W4A8Input input : {W4A8Input::kInt8, W4A8Input::kFp4})
          t.push_back(Declare({.tmpl = tmpl, .gate = id, .up = id, .w4a8 = input}));
    return t;
  }();
  return table;
}

Implementation Declaration(const Declared& d) {
  Capability c;
  c.operands = std::span(d.rules).first(d.rule_count);
  c.rung = Dense(d.bound.gate) && Dense(d.bound.up) ? execution::Rung::kNative
                                                    : execution::Rung::kOnChipDecode;
  c.expansion = execution::Expansion::kNone;
  c.row_invariant = true;
  c.capturable = true;
  c.shape.k_multiple = std::max(DecoderKMultiple(d.bound.gate), DecoderKMultiple(d.bound.up));
  c.accepts = &AcceptsProduct;
  llmp::ir::OpKey operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul);
  switch (d.bound.tmpl) {
    case Template::kVector:
      c.op = ir::Primitive(ir::Op::kMatMul);
      c.shape.max_rows = kMaxVectorRows;
      c.accepts = &AcceptsVector;
      c.priority = 3;
      if (d.bound.gate == DecoderId::kFitqTiles) {
        c.device.needs = execution::kDp4a;
        c.shape.n_multiple = 16;
        c.shape.max_rows = kMaxFitqRows;
      }
      if (d.bound.gate == DecoderId::kQ8_0Blocks) c.priority_for = &Q8VectorPriority;
      if (d.bound.gate == DecoderId::kAffineSplit && d.bound.by_rows)
        c.product_arithmetic = &AffineVectorArithmetic;
      break;
    case Template::kVectorQ8:
      c.op = ir::Primitive(ir::Op::kMatMul);
      c.shape.max_rows = kMaxVectorRows;
      c.accepts = &AcceptsVectorQ8;
      if (d.bound.gate == DecoderId::kQ1_0Blocks || d.bound.gate == DecoderId::kPq2_0Blocks)
        c.row_invariant = false;
      c.priority = 4;
      break;
    case Template::kPrepareQ8Rows:
      c.op = operation = ir::Fused(ir::FusedKind::kPrepareQ8Rows);
      c.splits = d.splits;
      c.shape.max_rows = kMaxVectorRows;
      c.shape.k_multiple = ir::kQ8PreparedGroup;
      c.accepts = d.bound.gate == DecoderId::kPq2_0Blocks
                      ? &AcceptsPrepareQ8Rows<ir::Q8PrepareLayout::kPq2Stride4>
                      : &AcceptsPrepareQ8Rows<ir::Q8PrepareLayout::kQ1BitTransposed>;
      c.priority = 4;
      break;
    case Template::kPreparedQ8Product:
      c.op = operation = ir::Fused(ir::FusedKind::kPreparedQ8Product);
      c.splits = d.splits;
      c.shape.max_rows = kMaxVectorRows;
      c.accepts = &AcceptsPreparedQ8;
      if (d.bound.gate == DecoderId::kQ1_0Blocks || d.bound.gate == DecoderId::kPq2_0Blocks)
        c.row_invariant = false;
      c.priority = 4;
      break;
    case Template::kVectorMulti:
      c.op = operation = ir::Fused(ir::FusedKind::kPreparedProducts);
      c.row_invariant = false;
      c.shape.max_rows = kMaxVectorRows;
      c.shape.k_multiple = 512;
      c.accepts = &AcceptsVectorMulti;
      c.priority = 4;
      break;
    case Template::kVectorAdd:
      c.op = operation = ir::Fused(ir::FusedKind::kMatMulAdd);
      c.shape.max_rows = kMaxVectorRows;
      c.accepts =
          (d.bound.gate == DecoderId::kAffineSplit || d.bound.gate == DecoderId::kAffinePermuted)
              ? &AcceptsAffineVectorAdd
              : &AcceptsVectorAdd<&AcceptsVector>;
      c.priority = 3;
      break;
    case Template::kVectorRelu2:
      c.op = operation = ir::Fused(ir::FusedKind::kMatMulRelu2);
      c.shape.max_rows = kMaxVectorRows;
      c.accepts = &AcceptsVectorRelu2<&AcceptsVector>;
      c.priority = 3;
      break;
    case Template::kVectorI16:
      c.op = ir::Primitive(ir::Op::kMatMul);
      c.shape.max_rows = kMaxVectorRows;
      c.shape.k_multiple = 32;
      c.accepts = &AcceptsI16;
      c.product_arithmetic = &I16Arithmetic;
      // The explicit arithmetic seal and numerical proof are mandatory;
      // allow_lossy is neither necessary nor sufficient authority.
      c.lossy = false;
      break;
    case Template::kPrepareI16:
      c.op = operation = ir::Fused(ir::FusedKind::kPrepareI16);
      c.shape.max_rows = kMaxVectorRows;
      c.shape.k_multiple = 32;
      c.accepts = &AcceptsPrepareI16;
      break;
    case Template::kPreparedI16Product:
      c.op = operation = ir::Fused(ir::FusedKind::kPreparedI16Product);
      c.shape.max_rows = kMaxVectorRows;
      c.shape.k_multiple = 32;
      c.accepts = &AcceptsPreparedI16;
      c.product_arithmetic = &I16Arithmetic;
      break;
    case Template::kPreparedI16ProductGlu:
      c.op = operation = ir::Fused(ir::FusedKind::kPreparedI16ProductGlu);
      c.shape.max_rows = kMaxVectorRows;
      c.shape.k_multiple = 32;
      c.accepts = &AcceptsPreparedI16Glu;
      c.product_arithmetic = &I16Arithmetic;
      break;
    case Template::kMatrix:
      c.op = ir::Primitive(ir::Op::kMatMul);
      c.shape.max_rows = kMaxMatrixRows;
      if (d.bound.gate == DecoderId::kFitqTiles) {
        c.shape.min_rows = kMaxVectorRows + 1U;
        c.shape.max_rows = kMaxFitqRows;
        c.shape.n_multiple = 16;
        c.row_invariant = false;
        c.device.needs = execution::kInt8Mma | execution::kBf16Mma;
      } else {
        c.device.needs = execution::kBf16Mma;
      }
      c.priority = 2;
      break;
    case Template::kMatrixFma:
      c.op = ir::Primitive(ir::Op::kMatMul);
      c.shape.max_rows = kMaxMatrixRows;
      c.priority = 1;
      break;
    case Template::kDequantGemm:
      // Above kDequantGemmMinRows (measured, F11-2a) it beats the tiles for F32
      // inputs; BF16 inputs/outputs (e.g., HcPrepMatch corridors past vector
      // rows) are admitted down to kMaxVectorRows + 1 / 1 by AcceptsDequantGemm.
      // cuBLAS's algorithm may depend on the row count, so it is not
      // row-invariant (verify plans keep the tiles).
      c.op = ir::Primitive(ir::Op::kMatMul);
      c.shape.min_rows = 1;
      c.shape.max_rows = kMaxMatrixRows;
      c.accepts = &AcceptsDequantGemm;
      c.product_arithmetic = &DequantGemmArithmetic;
      c.expansion = execution::Expansion::kTransientWorkspace;
      c.expands = +[](const execution::CapabilityQuery& q) {
        const auto* w = Operand(q, 0);
        return !(w != nullptr && FracQ4W4A8PipeFeatures(*w, q.features));
      };
      c.row_invariant = false;
      c.priority = 4;
      break;
    case Template::kDequantGemmGlu:
      c.op = ir::Fused(ir::FusedKind::kMatMulGlu);
      c.fusion_needs_measurement = false;
      c.shape.min_rows =
          d.bound.gate == DecoderId::kAffineSplit ? (kMaxVectorRows + 1U) : kDequantGemmMinRows;
      c.shape.max_rows = kMaxMatrixRows;
      c.accepts = &AcceptsDequantGemmGlu;
      c.product_arithmetic = &DequantGemmArithmetic;
      c.expansion = execution::Expansion::kTransientWorkspace;
      c.expands = +[](const execution::CapabilityQuery& q) {
        const auto* w = Operand(q, 0);
        return !(w != nullptr && FracQ4W4A8PipeFeatures(*w, q.features));
      };
      c.row_invariant = false;
      c.priority = 5;
      if (d.bound.gate == DecoderId::kNvfp4Split || d.bound.gate == DecoderId::kNvfp4Atoms) {
        c.shape.min_rows = 32;
        c.device.needs |= execution::kBf16Mma;
        c.device.forbids |= execution::kHwFp4;
      }
      operation = llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu);
      break;
    case Template::kDequantGemmHcMix:
      c.op = operation = ir::Fused(ir::FusedKind::kMatMulHcFold);
      c.fusion_needs_measurement = false;
      c.shape.min_rows = 128;
      c.shape.max_rows = kMaxMatrixRows;
      c.shape.k_multiple = 64;
      c.shape.n_multiple = 128;
      c.accepts = &AcceptsDequantGemmHcMix;
      c.device.needs = execution::kBf16Mma;
      c.row_invariant = false;
      c.priority = 5;
      break;
    case Template::kFp8Gemm:
      // A checkpoint-declared W8A8 weight's own arithmetic (its input
      // quantized per row and 128-value group), not a lossy mode; from
      // kFp8GemmMinRows (measured, FP8P) it beats the tiles. CUTLASS's tile
      // depends on the row count, so it is not row-invariant (verify plans
      // keep the tiles). sm_121a's FP8 MMA only.
      c.op = ir::Primitive(ir::Op::kMatMul);
      c.accepts = &AcceptsFp8Gemm;
      c.shape.min_rows = kFp8GemmMinRows;
      c.shape.max_rows = kMaxMatrixRows;
      c.shape.k_multiple = fp8::kGroup;
      c.shape.n_multiple = 16;
      c.device.needs = execution::kHwFp8 | execution::kTma;
      c.expansion = execution::Expansion::kTransientWorkspace;
      c.expands = +[](const execution::CapabilityQuery& q) { return q.rows > kMaxVectorRows; };
      c.row_invariant = false;
      c.priority = 5;
      break;
    case Template::kFp8GluGemm:
    case Template::kFp8GemmAdd:
      // XM4: kFp8Gemm's GEMM with the GLU before it folded into its input
      // quantization, or the residual add after it into its epilogue: the
      // same values as the separate GLU, quantization and add (bit-equal,
      // decode_gpu_test), so the same capability as kFp8Gemm from
      // kFp8FusedMinRows (measured, products.h): the fusion wins from there.
      c.op = operation = d.bound.tmpl == Template::kFp8GluGemm
                             ? ir::Fused(ir::FusedKind::kGluMatMul)
                             : ir::Fused(ir::FusedKind::kMatMulAdd);
      c.accepts = &AcceptsFp8Gemm;
      c.shape.min_rows = d.bound.tmpl == Template::kFp8GemmAdd ? kFp8AddMinRows : kFp8FusedMinRows;
      c.shape.max_rows = kMaxMatrixRows;
      c.shape.k_multiple = fp8::kGroup;
      c.shape.n_multiple = 16;
      c.device.needs = execution::kHwFp8 | execution::kTma;
      c.expansion = execution::Expansion::kTransientWorkspace;
      c.expands = +[](const execution::CapabilityQuery& q) { return q.rows > kMaxVectorRows; };
      c.row_invariant = false;
      c.priority = 5;
      break;
    case Template::kPrepareFp8Rows:
    case Template::kPreparedFp8Gemm:
    case Template::kRmsNormPrepareFp8:
      // XM1: kFp8Gemm split at its quantization, so that the products of one
      // input share one (the same kernels on the same values: the same
      // sums bit for bit, fp8_glu_gpu_test); the same capability as
      // kFp8Gemm, which the shared quantization only takes work from.
      if (d.bound.tmpl == Template::kPrepareFp8Rows) {
        c.op = operation = ir::Fused(ir::FusedKind::kPrepareFp8Rows);
        c.accepts = &AcceptsPrepareFp8Rows;
      } else if (d.bound.tmpl == Template::kRmsNormPrepareFp8) {
        c.op = operation = ir::Fused(ir::FusedKind::kRmsNormPrepareFp8);
        c.accepts = &AcceptsRmsNormPrepareFp8;
      } else {
        c.op = operation = ir::Fused(ir::FusedKind::kPreparedFp8Product);
        c.accepts = &AcceptsPreparedFp8;
        c.shape.n_multiple = 16;
        c.expansion = execution::Expansion::kTransientWorkspace;
        c.expands = +[](const execution::CapabilityQuery& q) { return q.rows > kMaxVectorRows; };
      }
      c.splits = d.splits;
      c.shape.min_rows = kFp8GemmMinRows;
      c.shape.max_rows = kMaxMatrixRows;
      c.shape.k_multiple = fp8::kGroup;
      c.device.needs = execution::kHwFp8 | execution::kTma;
      c.row_invariant = false;
      c.priority = 5;
      break;
    case Template::kFp4Gemm:
    case Template::kFp4GluGemm:
    case Template::kFp4GemmAdd:
    case Template::kFp4GemmRelu2:
    case Template::kPrepareFp4Rows:
    case Template::kPreparedFp4Gemm:
    case Template::kRmsNormPrepareFp4:
      // NV4P: a checkpoint-declared W4A4 weight's own arithmetic, the
      // arithmetic of llmp.nvfp4.gemm.cutlass (which it outranks), from that
      // GEMM's measured band (AcceptsFp4Plain); the residual form, bit-equal to
      // the separate GEMM and add, from kFp4AddMinRows (measured, products.h,
      // docs/experiments/m35-nv4p operator screen); the GLU form (with or
      // without the residual) from kFp4GluMinRows (nv4bias); prepare and prepared split the plain
      // form at its quantization, so that the products of one input share one. CUTLASS's tile does
      // not depend on the rows, but its swizzle does from 1,024 rows: not row-invariant (verify
      // plans keep the vector kernels). sm_121a's FP4 MMA only.
      switch (d.bound.tmpl) {
        case Template::kFp4Gemm:
          c.op = ir::Primitive(ir::Op::kMatMul);
          c.accepts = &AcceptsFp4Gemm;
          break;
        case Template::kFp4GluGemm:
          c.op = operation = ir::Fused(ir::FusedKind::kGluMatMul);
          c.accepts = &AcceptsFp4GluGemm;
          c.shape.min_rows = kFp4GluMinRows;
          break;
        case Template::kFp4GemmAdd:
          c.op = operation = ir::Fused(ir::FusedKind::kMatMulAdd);
          c.accepts = &AcceptsFp4GemmAdd;
          c.shape.min_rows = kFp4AddMinRows;
          break;
        case Template::kFp4GemmRelu2:
          c.op = operation = ir::Fused(ir::FusedKind::kMatMulRelu2);
          c.accepts = &AcceptsFp4GemmRelu2;
          break;
        case Template::kPrepareFp4Rows:
          c.op = operation = ir::Fused(ir::FusedKind::kPrepareFp4Rows);
          c.accepts = &AcceptsPrepareFp4Rows;
          c.splits = d.splits;
          break;
        case Template::kRmsNormPrepareFp4:
          c.op = operation = ir::Fused(ir::FusedKind::kRmsNormPrepareFp4);
          c.accepts = &AcceptsRmsNormPrepareFp4;
          c.splits = d.splits;
          break;
        default:
          c.op = operation = ir::Fused(ir::FusedKind::kPreparedFp4Product);
          c.accepts = &AcceptsPreparedFp4;
          c.splits = d.splits;
          break;
      }
      c.shape.max_rows = kMaxMatrixRows;
      c.shape.k_multiple = fp4::kKMultiple;
      if (d.bound.tmpl != Template::kPrepareFp4Rows &&
          d.bound.tmpl != Template::kRmsNormPrepareFp4) {
        c.shape.n_multiple = 4;
      }
      c.device.needs = execution::kHwFp4 | execution::kBlockScaledMma | execution::kTma;
      // The native rung of the GEMM it outranks (the weight's own FP4 codes
      // on FP4 tensor cores, nothing decoded), one priority above it (the
      // ggml family's 4 plus its native-product 8: capabilities.cc), so it
      // takes the declared weights in atoms that both accept.
      c.rung = execution::Rung::kNative;
      c.row_invariant = false;
      c.priority = 13;
      break;
    case Template::kVectorGlu:
      c.op = ir::Fused(ir::FusedKind::kMatMulGlu);
      c.fusion_needs_measurement = DecoderEncoding(d.bound.gate) != Encoding::kAffine &&
                                   DecoderEncoding(d.bound.gate) != Encoding::kFp8Scaled &&
                                   DecoderEncoding(d.bound.gate) != Encoding::kNvfp4;
      c.shape.max_rows = kMaxVectorRows;
      c.accepts = &AcceptsVector;
      if (d.bound.gate == DecoderId::kAffineSplit && d.bound.up == DecoderId::kAffineSplit &&
          d.bound.by_rows)
        c.product_arithmetic = &AffineVectorArithmetic;
      operation = llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu);
      break;
    case Template::kVectorGluQ8:
      c.op = ir::Fused(ir::FusedKind::kMatMulGlu);
      c.fusion_needs_measurement = false;
      c.shape.max_rows = kMaxVectorRows;
      c.accepts = &AcceptsVectorQ8;
      if (d.bound.gate == DecoderId::kQ1_0Blocks || d.bound.gate == DecoderId::kPq2_0Blocks)
        c.row_invariant = false;
      c.priority = 4;
      operation = llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu);
      break;
    case Template::kGrouped:
      c.op = ir::Primitive(ir::Op::kMatMulId);
      c.accepts = &AcceptsGrouped;
      if (d.bound.gate == DecoderId::kFitqTiles) {
        c.shape.k_multiple = 16;
        c.shape.n_multiple = 16;
        c.device.needs = execution::kDp4a;
      }
      if (d.bound.gate == DecoderId::kAffineSplit || d.bound.gate == DecoderId::kNvfp4Split ||
          d.bound.gate == DecoderId::kNvfp4Atoms || d.bound.gate == DecoderId::kBf16Dense) {
        c.product_arithmetic = &AffineGroupedArithmetic;
      }
      // LaunchFp8ScaledGrouped routes <= 16 rows to the F32-activation vector
      // kernel and > 16 rows to BF16 MMA; keep D-092 row-invariant plans off it.
      if (d.bound.gate == DecoderId::kFp8ScaledSplit) {
        c.row_invariant = false;
      }
      if (DecoderHasMma(d.bound.gate)) {
        c.device.needs = execution::kBf16Mma;
      }
      operation = llmp::ir::Primitive(llmp::ir::Op::kMatMulId);
      break;
    case Template::kGroupedGlu:
      c.op = ir::Fused(ir::FusedKind::kMatMulIdGlu);
      c.accepts = &AcceptsGroupedGlu;
      if (d.bound.gate == DecoderId::kFitqTiles) {
        c.shape.min_rows = 1;
        c.shape.k_multiple = 16;
        c.shape.n_multiple = 16;
        c.device.needs = execution::kDp4a;
      } else if (d.bound.by_rows) {
        c.shape.min_rows = 1;
        c.shape.max_rows = GroupedVectorRows(d.bound.gate, 2048);
        c.device.needs = execution::kBf16Mma;
      } else {
        if (d.bound.gate == DecoderId::kAffineSplit || d.bound.gate == DecoderId::kNvfp4Split ||
            d.bound.gate == DecoderId::kNvfp4Atoms || d.bound.gate == DecoderId::kBf16Dense)
          c.product_arithmetic = &AffineGroupedArithmetic;
        c.shape.min_rows = kGroupedGluMinRows;
        c.device.needs = execution::kBf16Mma;
      }
      operation = llmp::ir::Fused(llmp::ir::FusedKind::kMatMulIdGlu);
      break;
    case Template::kGroupedCombine:
      c.op = ir::Fused(ir::FusedKind::kMatMulIdCombine);
      c.accepts = &AcceptsGroupedCombine;
      if (d.bound.gate == DecoderId::kAffineSplit) {
        c.product_arithmetic = &AffineGroupedArithmetic;
      }
      c.shape.min_rows = kGroupedGluMinRows;
      c.device.needs = execution::kBf16Mma;
      operation = llmp::ir::Fused(llmp::ir::FusedKind::kMatMulIdCombine);
      break;
    case Template::kRows:
      c.op = ir::Primitive(ir::Op::kGetRows);
      c.accepts = &AcceptsRows;
      operation = llmp::ir::Primitive(llmp::ir::Op::kGetRows);
      break;
    case Template::kCount:
      break;
  }
  // Ahead of the F32 vector forms wherever AcceptsW4A8 takes the rows.
  if (d.bound.w4a8) {
    if (d.bound.tmpl == Template::kVectorAdd) {
      c.accepts = *d.bound.w4a8 == W4A8Input::kInt8
                      ? &AcceptsVectorAdd<&AcceptsW4A8<W4A8Input::kInt8>>
                      : &AcceptsVectorAdd<&AcceptsW4A8<W4A8Input::kFp4>>;
    } else if (d.bound.tmpl == Template::kVectorRelu2) {
      c.accepts = *d.bound.w4a8 == W4A8Input::kInt8
                      ? &AcceptsVectorRelu2<&AcceptsW4A8<W4A8Input::kInt8>>
                      : &AcceptsVectorRelu2<&AcceptsW4A8<W4A8Input::kFp4>>;
    } else {
      c.accepts = *d.bound.w4a8 == W4A8Input::kInt8 ? &AcceptsW4A8<W4A8Input::kInt8>
                                                    : &AcceptsW4A8<W4A8Input::kFp4>;
    }
    c.priority = static_cast<std::uint16_t>(c.priority + 8U);
  }
  if (d.bound.fp8_w8a8) {
    c.device.needs |= execution::kHwFp8;
    if (d.bound.tmpl == Template::kGrouped || d.bound.tmpl == Template::kGroupedGlu ||
        d.bound.tmpl == Template::kGroupedCombine) {
      c.shape.k_multiple = 64;
      c.shape.min_rows = kGroupedGluMinRows;
      c.accepts = d.bound.tmpl == Template::kGrouped
                      ? &AcceptsGroupedFp8W8A8
                      : (d.bound.tmpl == Template::kGroupedGlu ? &AcceptsGroupedGluFp8W8A8
                                                               : &AcceptsGroupedCombineFp8W8A8);
      c.row_invariant = false;
      c.priority = static_cast<std::uint16_t>(c.priority + 2U);
    } else {
      c.shape.k_multiple = 128;
      c.shape.min_rows = kFp8W8A8MinRows;
      c.accepts = d.bound.tmpl == Template::kDequantGemm ? &AcceptsDequantGemmFp8W8A8
                                                         : &AcceptsDequantGemmGluFp8W8A8;
      c.priority = static_cast<std::uint16_t>(c.priority + 1U);
    }
  }
  // Ahead of the row-blind declaration wherever a plan need not be
  // row-invariant.
  if (d.bound.by_rows) {
    c.row_invariant = false;
    c.priority = static_cast<std::uint16_t>(c.priority + 1U);
    if ((d.bound.gate == DecoderId::kNvfp4Split || d.bound.gate == DecoderId::kNvfp4Atoms) &&
        (d.bound.tmpl == Template::kVector || d.bound.tmpl == Template::kVectorGlu ||
         d.bound.tmpl == Template::kVectorAdd || d.bound.tmpl == Template::kVectorRelu2)) {
      c.device.needs |= execution::kF16Mma;
      c.device.forbids |= execution::kHwFp4;
      c.shape.min_rows = 2;
    }
  }
  if (d.bound.gate != d.bound.up) {
    if (d.bound.gate == DecoderId::kMxfp8Split && d.bound.up == DecoderId::kBf16Dense) {
      c.accepts = &AcceptsMixed<DecoderId::kMxfp8Split, DecoderId::kBf16Dense>;
    } else if (d.bound.gate == DecoderId::kMxfp8Atoms && d.bound.up == DecoderId::kBf16Dense) {
      c.accepts = &AcceptsMixed<DecoderId::kMxfp8Atoms, DecoderId::kBf16Dense>;
    } else if (d.bound.gate == DecoderId::kNvfp4Split && d.bound.up == DecoderId::kQ8_0Blocks) {
      c.accepts = &AcceptsMixed<DecoderId::kNvfp4Split, DecoderId::kQ8_0Blocks>;
    } else if (d.bound.gate == DecoderId::kNvfp4Split && d.bound.up == DecoderId::kBf16Dense) {
      c.accepts = &AcceptsMixed<DecoderId::kNvfp4Split, DecoderId::kBf16Dense>;
    } else if (d.bound.gate == DecoderId::kMxfp4Split && d.bound.up == DecoderId::kBf16Dense) {
      c.accepts = &AcceptsMixed<DecoderId::kMxfp4Split, DecoderId::kBf16Dense>;
    } else if (d.bound.gate == DecoderId::kMxfp4Split && d.bound.up == DecoderId::kQ8_0Blocks) {
      c.accepts = &AcceptsMixed<DecoderId::kMxfp4Split, DecoderId::kQ8_0Blocks>;
    } else if (d.bound.gate == DecoderId::kAffineSplit && d.bound.up == DecoderId::kBf16Dense) {
      c.accepts = &AcceptsMixed<DecoderId::kAffineSplit, DecoderId::kBf16Dense>;
    }
  }
  const std::string build = std::format(
      "sdk {}; target {}; cuda architectures {}; build type {} ({}, {}); sanitize {}; module "
      "sources {}; GGML table source tree {}",
      LLMP_DECODE_SDK, LLMP_DECODE_TARGET, LLMP_DECODE_CUDA_ARCHITECTURES, LLMP_DECODE_BUILD_TYPE,
      kAsserts, kLibraryAsserts, LLMP_DECODE_SANITIZE, ModuleSourcesDigest(),
      LLMP_DECODE_GGML_TREE);
  return Implementation{.name = d.name,
                        .operation = operation,
                        .source = "llmp",
                        .revision = std::string(ModuleSourcesDigest()),
                        .build = build,
                        .variant = d.variant,
                        .capability = c};
}

// The build's architectures: "80-real,86-real,...,121a-real,90-virtual".
struct Arch {
  std::uint32_t arch = 0;
  bool specific = false;    // sm_XYa: X.Y only
  bool is_virtual = false;  // compute_XY PTX: any arch >= X.Y via JIT
};

std::vector<Arch> CompiledArchitectures() {
  std::vector<Arch> out;
  const std::string_view list = LLMP_DECODE_CUDA_ARCHITECTURES;
  std::size_t at = 0;
  while (at < list.size()) {
    const std::size_t comma = std::min(list.find(',', at), list.size());
    const std::string_view entry = list.substr(at, comma - at);
    Arch a;
    const auto [end, error] = std::from_chars(entry.data(), entry.data() + entry.size(), a.arch);
    if (error == std::errc{} && a.arch != 0) {
      a.specific = end != entry.data() + entry.size() && *end == 'a';
      a.is_virtual = entry.ends_with("-virtual");
      out.push_back(a);
    }
    at = comma + 1;
  }
  return out;
}

}  // namespace

std::string_view TemplateName(Template t) {
  const auto i = static_cast<std::size_t>(t);
  return i < kTemplateNames.size() ? kTemplateNames.at(i) : std::string_view("unknown");
}

std::string ImplementationName(const Bound& b) {
  std::string name = std::format("llmp.decode.{}.{}", TemplateName(b.tmpl), DecoderName(b.gate));
  if (b.up != b.gate) {
    name += std::format(".{}", DecoderName(b.up));
  }
  if (b.by_rows) name += ".rows";
  if (b.w4a8) name += *b.w4a8 == W4A8Input::kInt8 ? ".w4a8" : ".w4a4";
  if (b.fp8_w8a8) name += ".w8a8";
  return name;
}

std::vector<Implementation> Implementations() {
  std::vector<Implementation> declared;
  declared.reserve(Table().size());
  for (const Declared& d : Table()) {
    declared.push_back(Declaration(d));
  }
  return declared;
}

std::expected<Bound, std::string> Bind(const Implementation& implementation) {
  for (const Declared& d : Table()) {
    if (d.name != implementation.name) {
      continue;
    }
    if (execution::IdentityOf(Declaration(d)) != execution::IdentityOf(implementation)) {
      return std::unexpected(std::format("{} is not this build's {}", implementation.name, d.name));
    }
    return d.bound;
  }
  return std::unexpected(
      std::format("the decode module has no implementation {}", implementation.name));
}

bool CompiledFor(std::uint32_t arch, std::uint32_t required_image_features) {
  static const std::vector<Arch> compiled = CompiledArchitectures();
  return std::ranges::any_of(compiled, [&](const Arch& a) {
    if (required_image_features != 0U &&
        (execution::FeaturesForArch(a.arch) & required_image_features) != required_image_features) {
      return false;
    }
    if (a.is_virtual) return !a.specific && arch >= a.arch;
    return a.specific ? arch == a.arch : (arch / 10 == a.arch / 10 && arch >= a.arch);
  });
}

bool CompiledForBlockScaledMma(std::uint32_t arch) {
  return llmp::kernels::CompiledForBlockScaledMma(arch);
}

}  // namespace llmp::kernels::decode
