// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/decode/products.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/op.h"
#include "kernels/decode/decode_fp8_moe.h"
#include "kernels/decode/fp4_gemm.h"
#include "kernels/decode/fp8_gemm.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/operand.h"
#include "kernels/decode/sm86_kernels.h"

namespace llmp::kernels::decode {
namespace {

using format::Encoding;
using format::Layout;
using format::PartRole;

struct DecoderRow {
  DecoderId id;
  Encoding encoding;
  Layout layout;
  std::string_view name;
  std::uint32_t k_multiple;
  std::string_view mma;
  std::uint32_t align;  // of the data or codes part's address and rows
};

constexpr std::array<DecoderRow, static_cast<std::size_t>(DecoderId::kCount)> kDecoders = {{
    {DecoderId::kBf16Dense, Encoding::kBF16, Layout::kDense, "bf16.dense", kSegment, "bf16", 16},
    {DecoderId::kF16Dense, Encoding::kF16, Layout::kDense, "f16.dense", kSegment, "f16", 16},
    {DecoderId::kQ8_0Blocks, Encoding::kQ8_0, Layout::kGgmlBlocks, "q8_0.ggml_blocks", kQ8_0Block,
     "f16", 2},
    {DecoderId::kNvfp4Split, Encoding::kNvfp4, Layout::kSplit, "nvfp4.split", kNvfp4Block, "bf16",
     8},
    {DecoderId::kNvfp4Atoms, Encoding::kNvfp4, Layout::kScaleAtoms, "nvfp4.scale_atoms",
     kNvfp4Block* kAtomBlocks, "bf16", 8},
    {DecoderId::kNvfp4Interleaved, Encoding::kNvfp4, Layout::kRowInterleaved,
     "nvfp4.row_interleaved", kNvfp4Block, "bf16", 1},
    {DecoderId::kNvfp4GgmlBlocks, Encoding::kNvfp4, Layout::kGgmlNvfp4Blocks,
     "nvfp4.ggml_nvfp4_blocks", kGgmlNvfp4Block, "bf16", 4},
    {DecoderId::kMxfp8Split, Encoding::kMxfp8, Layout::kSplit, "mxfp8.split", kMxfp8Block, "bf16",
     16},
    {DecoderId::kMxfp8Atoms, Encoding::kMxfp8, Layout::kScaleAtoms, "mxfp8.scale_atoms",
     kMxfp8Block* kAtomBlocks, "bf16", 16},
    {DecoderId::kMxfp4Split, Encoding::kMxfp4, Layout::kSplit, "mxfp4.split", 32, "bf16", 8},
    {DecoderId::kMxfp4Atoms, Encoding::kMxfp4, Layout::kScaleAtoms, "mxfp4.scale_atoms", 128,
     "bf16", 8},
    {DecoderId::kAffineSplit, Encoding::kAffine, Layout::kSplit, "affine.split", kSegment, "bf16",
     8},
    {DecoderId::kQ1_0Blocks, Encoding::kQ1_0, Layout::kGgmlBlocks, "q1_0.ggml_blocks", kQ1_0Block,
     "f16", 2},
    {DecoderId::kIq1MBlocks, Encoding::kIQ1_M, Layout::kGgmlBlocks, "iq1_m.ggml_blocks", kIq1MBlock,
     "f32", 2},
    {DecoderId::kFp8ScaledSplit, Encoding::kFp8Scaled, Layout::kSplit, "fp8_scaled.split", kSegment,
     "bf16", 16},
    {DecoderId::kTq1_0Blocks, Encoding::kTQ1_0, Layout::kGgmlBlocks, "tq1_0.ggml_blocks",
     kTq1_0Block, "f16", 2},
    {DecoderId::kTq2_0Blocks, Encoding::kTQ2_0, Layout::kGgmlBlocks, "tq2_0.ggml_blocks",
     kTq2_0Block, "f16", 2},
    {DecoderId::kQ8_1Blocks, Encoding::kQ8_1, Layout::kGgmlBlocks, "q8_1.ggml_blocks", kQ8_1Block,
     "f16", 4},
    {DecoderId::kQ8_KBlocks, Encoding::kQ8_K, Layout::kGgmlBlocks, "q8_k.ggml_blocks", kQ8_KBlock,
     "f32", 4},
    {DecoderId::kPq2_0Blocks, Encoding::kPq2_0, Layout::kGgmlBlocks, "pq2_0.ggml_blocks",
     kPq2_0Block, "f16", 2},
    {DecoderId::kAffinePermuted, Encoding::kAffine, Layout::kPermutedSplit, "affine.permuted_split",
     kSegment, "bf16", 8},
    {DecoderId::kExl3Ring, Encoding::kExl3Trellis, Layout::kSplit, "exl3.ring", 16, "f32", 2},
    {DecoderId::kFitqTiles, Encoding::kFitqTrellis, Layout::kFitqTiles, "fitq.tiles", 4, "f32", 4},
    {DecoderId::kFitqRows, Encoding::kFitqTrellis, Layout::kSplit, "fitq.rows", 32, "f32", 4},
}};

constexpr bool InIdOrder() {
  for (std::size_t i = 0; i < kDecoders.size(); ++i) {
    if (static_cast<std::size_t>(kDecoders[i].id) != i) {
      return false;
    }
  }
  return true;
}
static_assert(InIdOrder(), "the decoder table lists every decoder in DecoderId order");

const DecoderRow& Row(DecoderId id) { return kDecoders.at(static_cast<std::size_t>(id)); }

// What the kernels index in 32 bits (K and N below these, as the
// registry declarations accept), and CUDA's grid y.
constexpr std::uint64_t kMaxK = std::uint64_t{1} << 30U;
constexpr std::uint64_t kMaxRows = std::uint64_t{1} << 31U;
constexpr std::uint64_t kMaxGridY = 65535;

std::unexpected<std::string> Refused(std::string message) {
  return std::unexpected(std::move(message));
}

bool Aligned(const void* p, std::uint64_t alignment) {
  return reinterpret_cast<std::uintptr_t>(p) % alignment == 0;
}

const DecoderKernels* KernelsFor(DecoderId id) {
  for (const DecoderKernels* k :
       {DenseKernels(id), Iq1Kernels(id), Q8_0Kernels(id), Nvfp4Kernels(id), Mxfp8Kernels(id),
        AffineKernels(id), Exl3RingKernels(id)}) {
    if (k != nullptr) {
      return k;
    }
  }
  return nullptr;
}

Launcher LauncherFor(DecoderId id, Template t) {
  const DecoderKernels* k = KernelsFor(id);
  return k != nullptr ? k->by_template[static_cast<std::size_t>(t)] : nullptr;
}

// The input and output rows' checks shared by every product.
Status CheckRows(const float* x, std::uint64_t rows, std::uint64_t x_stride, std::uint64_t k,
                 const float* y, std::uint64_t y_stride, std::uint64_t outputs) {
  if (x == nullptr || y == nullptr) {
    return Refused("a product needs its input and output");
  }
  if (!Aligned(x, 16) || x_stride % 4 != 0) {
    return Refused("the input must be 16-byte aligned with a row stride of whole float4s");
  }
  if (rows > 1 && (x_stride < k || y_stride < outputs)) {
    return Refused("row strides shorter than a row");
  }
  return {};
}

}  // namespace

std::optional<DecoderId> DecoderOf(const format::TensorFormat& format) {
  if (format.encoding == Encoding::kFp8Scaled) {
    if (format.params.tensor_scale || format.params.block_rows == 0 ||
        format.params.block_cols == 0) {
      return std::nullopt;
    }
    if (format.layout == Layout::kSplit) return DecoderId::kFp8ScaledSplit;
    return std::nullopt;
  }
  for (const DecoderRow& row : kDecoders) {
    if (row.encoding == format.encoding && row.layout == format.layout) {
      return row.id;
    }
  }
  return std::nullopt;
}

std::string_view DecoderName(DecoderId id) { return Row(id).name; }
format::Encoding DecoderEncoding(DecoderId id) { return Row(id).encoding; }
format::Layout DecoderLayout(DecoderId id) { return Row(id).layout; }
std::uint32_t DecoderKMultiple(DecoderId id) { return Row(id).k_multiple; }
std::string_view DecoderMmaElement(DecoderId id) { return Row(id).mma; }
bool DecoderHasMma(DecoderId id) { return Row(id).mma != "f32"; }

std::expected<Operand, std::string> OperandOf(const Weight& weight) {
  const format::TensorFormat& f = weight.format;
  const auto id = DecoderOf(f);
  if (!id) {
    return Refused(std::format("no decoder for {}.{}", format::Info(f.encoding).name,
                               format::Info(f.layout).name));
  }
  const DecoderRow& d = Row(*id);
  const auto extents = format::PartsOf(f);
  if (!extents) {
    return Refused(std::format("{}: {}", d.name, format::FormatErrorName(extents.error())));
  }
  const std::uint64_t k = f.shape.ne[0];
  const std::uint64_t n = f.shape.ne[1];
  if (k % d.k_multiple != 0 || k >= kMaxK || n >= kMaxRows) {
    return Refused(std::format("{}: K {} must be a multiple of {} below 2^30, N {} below 2^31",
                               d.name, k, d.k_multiple, n));
  }
  const std::uint64_t matrices = format::Matrices(f);
  if (weight.matrix >= matrices) {
    return Refused(std::format("{}: matrix {} of {}", d.name, weight.matrix, matrices));
  }
  if (weight.parts.size() != extents->size()) {
    return Refused(std::format("{}: {} parts given for a format of {}", d.name, weight.parts.size(),
                               extents->size()));
  }
  if (f.encoding == Encoding::kAffine) {
    const std::uint8_t bits = f.params.bits;
    if (bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8) {
      return Refused(std::format("{}: affine decoder supports 2, 3, 4, 5, 6, or 8 bits, got {}",
                                 d.name, f.params.bits));
    }
    const bool int8_sym_row_group =
        f.params.bits == 8 && f.params.zero_point && f.params.symmetric && f.params.group >= 16 &&
        f.params.group <= 65535 && (f.params.group % 16 == 0) && (k % f.params.group == 0);
    if (!int8_sym_row_group && f.params.group != 32 && f.params.group != 64 &&
        f.params.group != 128 && f.params.group != 256) {
      return Refused(std::format("{}: affine decoder supports group 32, 64, 128, or 256, got {}",
                                 d.name, f.params.group));
    }
    if (f.params.scale != format::AffineScale::kBF16 &&
        f.params.scale != format::AffineScale::kF16 &&
        f.params.scale != format::AffineScale::kF32) {
      return Refused(std::format("{}: affine decoder supports BF16, F16, or F32 scales", d.name));
    }
  }
  Operand op;
  op.k = static_cast<std::uint32_t>(k);
  op.rows = static_cast<std::uint32_t>(n);
  op.rows_per_scale = static_cast<std::uint32_t>(n / f.stacked);
  for (const format::PartExtent& extent : extents->parts()) {
    const DevicePart* part = nullptr;
    for (const DevicePart& p : weight.parts) {
      if (p.role == extent.role) {
        if (part != nullptr) {
          return Refused(
              std::format("{}: part {} given twice", d.name, format::PartRoleName(extent.role)));
        }
        part = &p;
      }
    }
    if (part == nullptr || part->address == nullptr || part->bytes < extent.bytes) {
      return Refused(std::format("{}: part {} missing or shorter than its {} bytes", d.name,
                                 format::PartRoleName(extent.role), extent.bytes));
    }
    const std::uint64_t share = extent.bytes / matrices;
    const auto* base = static_cast<const std::uint8_t*>(part->address) + (weight.matrix * share);
    switch (extent.role) {
      case PartRole::kData:
      case PartRole::kCodes:
        op.data = base;
        op.row_bytes = share / n;
        break;
      case PartRole::kBlockScales:
        op.scales = base;
        break;
      case PartRole::kInputSigns:
        if (f.encoding != Encoding::kFitqTrellis) op.scales = base;
        break;
      case PartRole::kOutputSigns:
        if (f.encoding != Encoding::kFitqTrellis) op.biases = base;
        break;
      case PartRole::kTensorScale:
        op.tensor_scale = reinterpret_cast<const float*>(base);
        break;
      case PartRole::kBiases:
      case PartRole::kZeros:
        op.biases = base;
        break;
      case PartRole::kInputOrder:  // K U32 a matrix (kPermutedSplit)
        op.input_order = reinterpret_cast<const std::uint32_t*>(base);
        break;
      default:
        return Refused(
            std::format("{}: unexpected part {}", d.name, format::PartRoleName(extent.role)));
    }
  }
  if (f.encoding == Encoding::kAffine) {
    op.group = static_cast<std::uint16_t>(f.params.group);
    op.bits = f.params.bits;
    op.scale_type = static_cast<std::uint8_t>(f.params.scale);
    if (f.params.zero_point) {
      op.scale_type |= kAffineZeroPoint;
    }
    if (f.params.f16_activations) {
      op.scale_type |= kAffineF16Tiles;
    }
    if (f.params.fractional_offset) {
      op.scale_type |= kAffineFractionalOffset;
    }
    if (f.params.i8_inputs) {
      op.scale_type |= kAffineI8Inputs;
    }
    if (f.params.signed_codes) {
      op.scale_type |= kAffineSignedCodes;
    }
    const std::uint64_t groups = k / f.params.group;
    const std::uint64_t scale_elem_bytes = f.params.scale == format::AffineScale::kF32 ? 4 : 2;
    op.scale_row_bytes = static_cast<std::uint32_t>(groups * scale_elem_bytes);
  }
  if (f.encoding == Encoding::kFp8Scaled) {
    op.rows_per_scale = static_cast<std::uint32_t>(n / f.stacked);
    op.scale_row_bytes = f.params.block_rows;
    op.pad = f.params.block_cols;
  }
  if (f.encoding == Encoding::kExl3Trellis && f.layout == Layout::kSplit) {
    op.group = static_cast<std::uint16_t>(f.params.group);
    op.bits = f.params.k_bits;
    op.scale_type = f.params.ring_signs ? 1U : 0U;
  }
  if (f.encoding == Encoding::kFitqTrellis) {
    const std::uint64_t code_align =
        (f.layout == Layout::kFitqTiles && f.params.fitq_code == format::FitqCode::kPlain8) ? 1 : 4;
    const std::uint64_t scale_align = f.params.fitq_scale == format::AffineScale::kF32 ? 4 : 2;
    for (const DevicePart& p : weight.parts) {
      std::uint64_t req = 1;
      if (p.role == PartRole::kCodes)
        req = code_align;
      else if (p.role == PartRole::kBlockScales)
        req = scale_align;
      else if (p.role == PartRole::kInputSigns || p.role == PartRole::kOutputSigns)
        req = 4;
      if (!Aligned(p.address, req)) {
        return Refused(
            std::format("{}: FITQ part {} misaligned", d.name, format::PartRoleName(p.role)));
      }
    }
    return op;
  }
  // The decoder's loads: 16 bytes for 8-bit affine codes, 8 bytes for 4-bit
  // affine codes, 2 bytes for other affine bit widths (2*bits bytes per
  // 16-value segment), and the table's alignment for other decoders; scales
  // (and an affine bias of the scale's type) at their element's size, F32
  // scales 4 bytes; zero points are bytes.
  const bool affine = f.encoding == Encoding::kAffine;
  const std::uint64_t code_align =
      !affine ? d.align : (f.params.bits == 8 ? 16 : (f.params.bits == 4 ? d.align : 2));
  std::uint64_t scale_align = 1;
  if (f.encoding == Encoding::kFp8Scaled) {
    scale_align = alignof(float);
  } else if (f.encoding == Encoding::kExl3Trellis && f.layout == Layout::kSplit) {
    scale_align = 2;
  } else if (affine && f.params.scale == format::AffineScale::kF32) {
    scale_align = 4;
  } else if (affine) {
    scale_align = 2;
  } else if (f.layout == Layout::kScaleAtoms) {
    scale_align = 16;
  }
  const std::uint64_t bias_align = affine && f.params.zero_point ? 1 : scale_align;
  if (!Aligned(op.data, code_align) || op.row_bytes % code_align != 0 ||
      (op.scales != nullptr && !Aligned(op.scales, scale_align)) ||
      (op.biases != nullptr && !Aligned(op.biases, bias_align)) ||
      (op.tensor_scale != nullptr && !Aligned(op.tensor_scale, 4)) ||
      (f.layout == Layout::kPermutedSplit &&
       (op.input_order == nullptr || !Aligned(op.input_order, 16)))) {
    return Refused(
        std::format("{}: codes must be {}-byte aligned, scales {}, biases {} (tensor scales 4, "
                    "input orders 16)",
                    d.name, code_align, scale_align, bias_align));
  }
  return op;
}

namespace {

// An act-order (kPermutedSplit) product's input (D-133): x gathered by the
// weight's input order into the caller's scratch, which the product then
// reads with AffineSplit (the same stored bytes). Refused, with nothing
// queued, without enough 16-byte-aligned scratch apart from x and y.
bool Apart(const void* a, std::uint64_t a_bytes, const void* b, std::uint64_t b_bytes) {
  const auto x = reinterpret_cast<std::uintptr_t>(a);
  const auto y = reinterpret_cast<std::uintptr_t>(b);
  constexpr auto kMaxPtr = std::numeric_limits<std::uintptr_t>::max();
  if (a_bytes > kMaxPtr - x || b_bytes > kMaxPtr - y) return false;
  return x + a_bytes <= y || y + b_bytes <= x;
}
// The bytes a strided operand of `rows` rows of `width` elements spans
// (exact when rows == 1 even if stride == 0).
constexpr std::uint64_t RowSpanBytes(std::uint64_t rows, std::uint64_t stride, std::uint64_t width,
                                     std::uint64_t elem_bytes) {
  return rows == 0 ? 0 : (((rows - 1) * stride) + width) * elem_bytes;
}
std::expected<void, std::string> CheckScratch(const void* scratch, std::uint64_t have,
                                              std::uint64_t need, const void* x,
                                              std::uint64_t x_bytes, const void* y,
                                              std::uint64_t y_bytes) {
  if (scratch == nullptr || have < need || !Aligned(scratch, 16) ||
      !Apart(scratch, need, x, x_bytes) || !Apart(scratch, need, y, y_bytes))
    return Refused(
        std::format("permuted product: {} bytes of 16-byte-aligned scratch apart from "
                    "its input and output needed, {} given",
                    need, have));
  return {};
}
Status GatherInput(const Operand& op, const float* x, std::uint64_t rows, std::uint64_t x_stride,
                   float* out, Stream stream) {
  return LaunchGatherColumns({.order = op.input_order,
                              .k = op.k,
                              .x = x,
                              .rows = static_cast<std::uint32_t>(rows),
                              .x_stride = x_stride,
                              .out = out},
                             stream);
}

// The affine tensor-core form's prepared input (F11-2d) in the caller's
// scratch after `at` bytes (an act-order product's gathered input), when
// the scratch holds it apart from x, y (and optional residual c); null
// otherwise (each block then prepares the input itself, to the same values).
void* PreparedInput(const void* scratch, std::uint64_t have, std::uint64_t at, std::uint64_t k,
                    std::uint64_t rows, std::uint64_t inputs, const float* x, std::uint64_t x_bytes,
                    const float* y, std::uint64_t y_bytes, std::uint64_t* bytes_out,
                    const float* c = nullptr, std::uint64_t c_bytes = 0) {
  *bytes_out = 0;
  const std::uint64_t need = AffinePreparedBytes(k, rows, inputs);
  if (scratch == nullptr || need == 0 || at > have || have - at < need) return nullptr;
  const std::uint64_t want = std::min(have - at, std::max(need, AffineStreamKBytes(rows)));
  auto* base = static_cast<std::byte*>(const_cast<void*>(scratch)) + at;
  const auto fits = [&](std::uint64_t bytes) {
    return Aligned(base, 16) && Apart(base, bytes, x, x_bytes) && Apart(base, bytes, y, y_bytes) &&
           (c == nullptr || Apart(base, bytes, c, c_bytes));
  };
  if (!fits(want)) {
    if (want == need || !fits(need)) return nullptr;
    *bytes_out = need;
    return base;
  }
  *bytes_out = want;
  return base;
}
constexpr std::uint64_t Align256(std::uint64_t bytes) { return (bytes + 255U) / 256U * 256U; }

}  // namespace

std::uint64_t AffineVectorScratch(const format::TensorFormat& format, std::uint64_t k,
                                  std::uint64_t rows, bool glu) {
  const auto id = DecoderOf(format);
  if (!id || (*id != DecoderId::kAffineSplit && *id != DecoderId::kAffinePermuted)) return 0;
  const bool permuted = *id == DecoderId::kAffinePermuted;
  const std::uint64_t gather =
      !permuted ? 0 : Align256(glu ? PermutedGluScratch(k, rows) : PermutedProductScratch(k, rows));
  const std::uint64_t prepared = AffinePreparedBytes(k, rows, permuted && glu ? 2 : 1);
  if (prepared == 0) return gather;
  return gather + std::max(prepared, AffineStreamKBytes(rows));
}

std::uint64_t AffineMultiVectorScratch(const format::TensorFormat& format, std::uint64_t k,
                                       std::uint64_t rows, std::uint32_t num_projs) {
  const auto id = DecoderOf(format);
  if (!id || (*id != DecoderId::kAffineSplit && *id != DecoderId::kAffinePermuted)) return 0;
  const bool permuted = *id == DecoderId::kAffinePermuted;
  const std::uint64_t gather = !permuted ? 0 : Align256(PermutedProductScratch(k, rows));
  const std::uint64_t inputs =
      permuted ? std::clamp<std::uint32_t>(num_projs, 1U, kMaxMultiVectorProjs) : 1U;
  const std::uint64_t prepared = AffinePreparedBytes(k, rows, inputs);
  if (prepared == 0) return gather;
  return gather + std::max(prepared, AffineStreamKBytes(rows));
}

std::uint64_t PermutedProductScratch(std::uint64_t k, std::uint64_t rows) {
  return rows * k * sizeof(float);
}
std::uint64_t PermutedGluScratch(std::uint64_t k, std::uint64_t rows) {
  return 2 * PermutedProductScratch(k, rows);
}
std::uint64_t PermutedGroupedScratch(std::uint64_t k, std::uint64_t pairs) {
  return (pairs * k * sizeof(float)) + (((pairs * sizeof(std::int32_t)) + 15) / 16 * 16);
}

Status RunVector(const Product& p, Stream stream) {
  const auto op = OperandOf(p.weight);
  if (!op) {
    return std::unexpected(op.error());
  }
  if (p.rows == 0 || p.rows > kMaxVectorRows || p.outputs == 0 || p.first > op->rows ||
      p.outputs > op->rows - p.first) {
    return Refused(std::format("vector: rows {} (1 to 16), outputs [{}, {}) of {}", p.rows, p.first,
                               p.first + p.outputs, op->rows));
  }
  if (p.vector_mtile != 0 && p.vector_mtile != 16 && p.vector_mtile != 32) {
    return Refused(std::format("vector: vector_mtile {} (0, 16 or 32)", p.vector_mtile));
  }
  const bool bf16_in = p.x_bf16 != nullptr;
  const bool bf16_out = p.y_bf16 != nullptr;
  if (bf16_in || bf16_out) {
    const auto decoded = DecoderOf(p.weight.format);
    if (!decoded || *decoded != DecoderId::kAffineSplit || p.rows > 4 || p.c != nullptr ||
        (op->scale_type & kAffineFractionalOffset) != 0U || !AffineDensePipeFits(*op) ||
        (op->scale_type & kAffineScaleElement) != 2U || (op->group != 32U && op->group != 64U) ||
        !Aligned(op->data, 16) || (op->row_bytes % 16U) != 0U) {
      return Refused("vector: BF16 I/O requires 4-bit bias-mode BF16 affine (g=32/64, rows 1..4)");
    }
    if (!bf16_in || !Aligned(p.x_bf16, 16) || p.x_stride < op->k || (p.x_stride % 8U) != 0U) {
      return Refused("vector: BF16 input is null, misaligned or strided");
    }
    if (bf16_out) {
      if (!Aligned(p.y_bf16, 2) || (p.rows > 1 && p.y_stride < p.outputs)) {
        return Refused("vector: BF16 output is misaligned or short");
      }
    } else if (p.y == nullptr || !Aligned(p.y, 4) || (p.rows > 1 && p.y_stride < p.outputs)) {
      return Refused("vector: F32 output is null, misaligned or short");
    }
    Args a;
    a.w = *op;
    a.first = static_cast<std::uint32_t>(p.first);
    a.outputs = static_cast<std::uint32_t>(p.outputs);
    a.rows = static_cast<std::uint32_t>(p.rows);
    a.x = nullptr;
    a.x_bf16 = p.x_bf16;
    a.x_stride = p.x_stride;
    a.y = bf16_out ? nullptr : p.y;
    a.y_bf16 = bf16_out ? p.y_bf16 : nullptr;
    a.y_stride = p.y_stride;
    return LauncherFor(DecoderId::kAffineSplit, Template::kVector)(a, stream);
  }
  if (auto ok = CheckRows(p.x, p.rows, p.x_stride, op->k, p.y, p.y_stride, p.outputs); !ok) {
    return ok;
  }
  const auto decoded = DecoderOf(p.weight.format);
  if (!decoded) return Refused("vector: unsupported decoder");
  DecoderId id = *decoded;
  const bool permuted = id == DecoderId::kAffinePermuted;
  if (permuted) id = DecoderId::kAffineSplit;
  if (p.c != nullptr) {
    const bool supports_c = id == DecoderId::kFp8ScaledSplit || id == DecoderId::kMxfp8Split ||
                            id == DecoderId::kMxfp8Atoms || id == DecoderId::kNvfp4Split ||
                            id == DecoderId::kNvfp4Atoms || id == DecoderId::kAffineSplit;
    if (!supports_c) {
      return Refused("vector: residual epilogue unsupported for this decoder");
    }
    if (p.rows > 1 && p.c_stride < p.outputs) {
      return Refused("vector: residual row stride shorter than outputs");
    }
  }
  const std::uint64_t x_bytes = RowSpanBytes(p.rows, p.x_stride, op->k, 4);
  const std::uint64_t y_bytes = RowSpanBytes(p.rows, p.y_stride, p.outputs, 4);
  const std::uint64_t c_bytes =
      p.c != nullptr ? RowSpanBytes(p.rows, p.c_stride, p.outputs, 4) : 0U;
  if (permuted) {
    const std::uint64_t perm_need = PermutedProductScratch(op->k, p.rows);
    if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, perm_need, p.x, x_bytes, p.y, y_bytes);
        !ok)
      return ok;
    if (p.c != nullptr && !Apart(p.scratch, perm_need, p.c, c_bytes)) {
      return Refused("vector: permuted scratch overlaps residual");
    }
  }
  Args a;
  if (id == DecoderId::kAffineSplit) {
    a.prepared = PreparedInput(
        p.scratch, p.scratch_bytes, permuted ? Align256(PermutedProductScratch(op->k, p.rows)) : 0,
        op->k, p.rows, 1, p.x, x_bytes, p.y, y_bytes, &a.prepared_bytes, p.c, c_bytes);
    if (a.prepared == nullptr && !permuted && FracQ4G256W4A8Fits(*op)) {
      const std::uint64_t w4a8_need = FracQ4W4A8ScratchBytes(op->k, p.rows);
      if (p.scratch != nullptr && p.scratch_bytes >= w4a8_need && Aligned(p.scratch, 16) &&
          Apart(p.scratch, w4a8_need, p.x, x_bytes) && Apart(p.scratch, w4a8_need, p.y, y_bytes) &&
          (p.c == nullptr || Apart(p.scratch, w4a8_need, p.c, c_bytes))) {
        a.prepared = p.scratch;
        a.prepared_bytes = p.scratch_bytes;
      }
    }
    if (permuted) {
      a.order = op->input_order;
      a.gather_scratch = static_cast<float*>(p.scratch);
    }
  }
  a.w = *op;
  a.first = static_cast<std::uint32_t>(p.first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.x = p.x;
  a.x_stride = p.x_stride;
  a.y = p.y;
  a.y_stride = p.y_stride;
  a.c = p.c;
  a.c_stride = p.c_stride;
  a.relu2 = p.relu2;
  a.vector_path = p.vector_path;
  a.vector_split = p.vector_split;
  a.vector_cluster = p.vector_cluster;
  a.vector_input = p.vector_input;
  a.vector_mtile = p.vector_mtile;
  a.bf16_input_truncation = p.bf16_input_truncation;
  const Launcher launch = LauncherFor(id, Template::kVector);
  if (launch == nullptr) {
    return Refused(
        std::format("vector: decoder {} does not support vector products", DecoderName(id)));
  }
  return launch(a, stream);
}

Status RunVectorMulti(const MultiProduct& p, Stream stream) {
  if (p.num_projs < 2U || p.num_projs > kMaxMultiVectorProjs) {
    return Refused("vector_multi: requires 2 to 4 projections");
  }
  if (p.rows == 0 || p.rows > kMaxVectorRows) {
    return Refused(std::format("vector_multi: rows {} (1 to 16)", p.rows));
  }
  MultiArgs a;
  a.num_projs = p.num_projs;
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.x = p.x;
  a.x_stride = p.x_stride;
  a.bf16_input_truncation = p.bf16_input_truncation;
  std::uint64_t k = 0;
  DecoderId first_id = DecoderId::kAffineSplit;
  for (std::uint32_t i = 0U; i < p.num_projs; ++i) {
    const auto op = OperandOf(p.weights[i]);
    if (!op) return std::unexpected(op.error());
    const auto dec = DecoderOf(p.weights[i].format);
    if (!dec || (*dec != DecoderId::kAffineSplit && *dec != DecoderId::kAffinePermuted)) {
      return Refused("vector_multi: requires split or permuted_split affine weights");
    }
    if (i == 0U) {
      first_id = *dec;
      k = op->k;
    } else {
      if (*dec != first_id) {
        return Refused("vector_multi: all projections must share affine layout");
      }
      if (op->k != k) {
        return Refused("vector_multi: all projections must share K");
      }
    }
    if (p.outputs[i] == 0 || p.first[i] > op->rows || p.outputs[i] > op->rows - p.first[i]) {
      return Refused("vector_multi: output range out of bounds");
    }
    if (auto ok = CheckRows(p.x, p.rows, p.x_stride, k, p.y[i], p.y_stride[i], p.outputs[i]); !ok) {
      return ok;
    }
    a.w[i] = *op;
    a.first[i] = static_cast<std::uint32_t>(p.first[i]);
    a.outputs[i] = static_cast<std::uint32_t>(p.outputs[i]);
    a.y[i] = p.y[i];
    a.y_stride[i] = p.y_stride[i];
  }
  const bool permuted = first_id == DecoderId::kAffinePermuted;
  std::uint64_t prep_off = 0;
  std::uint32_t num_orders = 1U;
  const std::uint64_t x_bytes = RowSpanBytes(p.rows, p.x_stride, k, 4);
  if (permuted) {
    const std::uint64_t gather_need = PermutedProductScratch(k, p.rows);
    for (std::uint32_t i = 0U; i < p.num_projs; ++i) {
      if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, gather_need, p.x, x_bytes, p.y[i],
                                 RowSpanBytes(p.rows, p.y_stride[i], p.outputs[i], 4));
          !ok)
        return ok;
    }
    a.permuted = true;
    a.gather_scratch = static_cast<float*>(p.scratch);
    prep_off = Align256(gather_need);
    const std::uint32_t* uniq[kMaxMultiVectorProjs] = {};
    num_orders = 0U;
    for (std::uint32_t i = 0U; i < p.num_projs; ++i) {
      std::uint32_t found = num_orders;
      for (std::uint32_t u = 0U; u < num_orders; ++u) {
        if (uniq[u] == a.w[i].input_order) {
          found = u;
          break;
        }
      }
      if (found == num_orders) uniq[num_orders++] = a.w[i].input_order;
      a.order_idx[i] = found;
    }
    a.num_orders = num_orders;
  }
  const std::uint64_t need_all = AffinePreparedBytes(k, p.rows, num_orders);
  const std::uint64_t need_one = AffinePreparedBytes(k, p.rows, 1U);
  const std::uint64_t avail = p.scratch_bytes >= prep_off ? p.scratch_bytes - prep_off : 0U;
  const std::uint64_t need = avail >= need_all ? need_all : need_one;
  if (p.scratch != nullptr && avail >= need && Aligned(p.scratch, 16)) {
    auto* prep_base = static_cast<std::byte*>(p.scratch) + prep_off;
    bool apart = Apart(prep_base, need, p.x, x_bytes);
    for (std::uint32_t i = 0U; apart && i < p.num_projs; ++i) {
      apart = Apart(prep_base, need, p.y[i], RowSpanBytes(p.rows, p.y_stride[i], p.outputs[i], 4));
    }
    if (apart) {
      a.prepared = prep_base;
      a.prepared_bytes = need;
    }
  }
  if (a.prepared == nullptr && !permuted && FracQ4G256W4A8Fits(a.w[0])) {
    const std::uint64_t w4a8_need = FracQ4W4A8ScratchBytes(k, p.rows);
    if (p.scratch != nullptr && p.scratch_bytes >= w4a8_need && Aligned(p.scratch, 16)) {
      bool apart = Apart(p.scratch, w4a8_need, p.x, x_bytes);
      for (std::uint32_t i = 0U; apart && i < p.num_projs; ++i) {
        apart = Apart(p.scratch, w4a8_need, p.y[i],
                      RowSpanBytes(p.rows, p.y_stride[i], p.outputs[i], 4));
      }
      if (apart) {
        a.prepared = p.scratch;
        a.prepared_bytes = p.scratch_bytes;
      }
    }
  }
  return LaunchAffineVectorMulti(a, stream);
}

std::uint64_t VectorQ8Scratch(std::uint64_t k, std::uint64_t rows) {
  if (k == 0 || (k % 32U) != 0U || rows == 0) return 0;
  const std::uint64_t qs = ((rows * k) + 255U) / 256U * 256U;
  const std::uint64_t d8 = ((rows * (k / 32U) * 4U) + 255U) / 256U * 256U;
  return qs + d8 + d8;
}

Status RunVectorQ8(const Product& p, Stream stream) {
  const auto op = OperandOf(p.weight);
  if (!op) return std::unexpected(op.error());
  const auto decoded = DecoderOf(p.weight.format);
  if (!decoded) return Refused("vector_q8: unsupported decoder");
  const DecoderId id = *decoded;
  if (id != DecoderId::kQ1_0Blocks && id != DecoderId::kPq2_0Blocks)
    return Refused("vector_q8: Q1_0 or PQ2_0 weights only");
  if (p.rows == 0 || p.rows > kMaxVectorRows || p.outputs == 0 || p.first > op->rows ||
      p.outputs > op->rows - p.first) {
    return Refused(std::format("vector_q8: rows {} (1 to 16), outputs [{}, {}) of {}", p.rows,
                               p.first, p.first + p.outputs, op->rows));
  }
  if (auto ok = CheckRows(p.x, p.rows, p.x_stride, op->k, p.y, p.y_stride, p.outputs); !ok) {
    return ok;
  }
  const std::uint64_t need = VectorQ8Scratch(op->k, p.rows);
  if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, need, p.x,
                             RowSpanBytes(p.rows, p.x_stride, op->k, 4), p.y,
                             RowSpanBytes(p.rows, p.y_stride, p.outputs, 4));
      !ok) {
    return ok;
  }
  Args a;
  a.w = *op;
  a.first = static_cast<std::uint32_t>(p.first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.x = p.x;
  a.x_stride = p.x_stride;
  a.y = p.y;
  a.y_stride = p.y_stride;
  a.prepared = p.scratch;
  a.prepared_bytes = p.scratch_bytes;
  return LauncherFor(id, Template::kVectorQ8)(a, stream);
}

Status RunQ8Prepare(const float* x, std::uint64_t rows, std::uint64_t x_stride, std::uint64_t k,
                    void* out, std::uint64_t out_bytes, ir::Q8PrepareLayout layout, Stream stream) {
  const std::uint64_t need = VectorQ8Scratch(k, rows);
  if (x == nullptr || out == nullptr || need == 0 || rows > kMaxVectorRows || k >= kMaxK ||
      !Aligned(x, 16) || x_stride % 4 != 0 || (rows > 1 && x_stride < k) || !Aligned(out, 16) ||
      out_bytes < need || !Apart(out, need, x, RowSpanBytes(rows, x_stride, k, 4))) {
    return Refused("q8 prepare: invalid input or output buffer");
  }
  if (layout == ir::Q8PrepareLayout::kQ1BitTransposed) {
    return LaunchQ1_0QuantizeQ8(x, static_cast<std::uint32_t>(rows), x_stride,
                                static_cast<std::uint32_t>(k), out, stream);
  }
  if (layout == ir::Q8PrepareLayout::kPq2Stride4) {
    return LaunchPq2_0QuantizeQ8(x, static_cast<std::uint32_t>(rows), x_stride,
                                 static_cast<std::uint32_t>(k), out, stream);
  }
  return Refused("q8 prepare: unknown Q8 layout");
}

Status RunPreparedVectorQ8(const Product& p, const void* prepared, std::uint64_t prepared_bytes,
                           Stream stream) {
  const auto op = OperandOf(p.weight);
  if (!op) return std::unexpected(op.error());
  const auto decoded = DecoderOf(p.weight.format);
  if (!decoded || (*decoded != DecoderId::kQ1_0Blocks && *decoded != DecoderId::kPq2_0Blocks))
    return Refused("prepared_q8: Q1_0 or PQ2_0 weights only");
  if (p.rows == 0 || p.rows > kMaxVectorRows || p.outputs == 0 || p.first > op->rows ||
      p.outputs > op->rows - p.first) {
    return Refused(std::format("prepared_q8: rows {} (1 to 16), outputs [{}, {}) of {}", p.rows,
                               p.first, p.first + p.outputs, op->rows));
  }
  if (auto ok = CheckRows(p.x, p.rows, p.x_stride, op->k, p.y, p.y_stride, p.outputs); !ok) {
    return ok;
  }
  const std::uint64_t need = VectorQ8Scratch(op->k, p.rows);
  if (auto ok = CheckScratch(prepared, prepared_bytes, need, p.x,
                             RowSpanBytes(p.rows, p.x_stride, op->k, 4), p.y,
                             RowSpanBytes(p.rows, p.y_stride, p.outputs, 4));
      !ok) {
    return ok;
  }
  Args a;
  a.w = *op;
  a.first = static_cast<std::uint32_t>(p.first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.x = p.x;
  a.x_stride = p.x_stride;
  a.y = p.y;
  a.y_stride = p.y_stride;
  a.prepared = const_cast<void*>(prepared);
  a.prepared_bytes = prepared_bytes;
  return LauncherFor(*decoded, Template::kPreparedQ8Product)(a, stream);
}

Status RunVectorGluQ8(const GluProduct& p, Stream stream) {
  const auto gate = OperandOf(p.gate);
  if (!gate) return std::unexpected("gate: " + gate.error());
  const auto up = OperandOf(p.up);
  if (!up) return std::unexpected("up: " + up.error());
  if (gate->k != up->k) {
    return Refused(std::format("vector_glu_q8: gate's K {} and up's {} differ", gate->k, up->k));
  }
  const auto gd = DecoderOf(p.gate.format);
  const auto ud = DecoderOf(p.up.format);
  if (!gd || !ud) return Refused("vector_glu_q8: unsupported decoder");
  const DecoderId g = *gd;
  const DecoderId u = *ud;
  if (g != u || (g != DecoderId::kQ1_0Blocks && g != DecoderId::kPq2_0Blocks)) {
    return Refused("vector_glu_q8: matching Q1_0 or PQ2_0 weights only");
  }
  if (p.rows == 0 || p.rows > kMaxVectorRows || p.outputs == 0 || p.gate_first > gate->rows ||
      p.outputs > gate->rows - p.gate_first || p.up_first > up->rows ||
      p.outputs > up->rows - p.up_first) {
    return Refused(
        std::format("vector_glu_q8: rows {} (1 to 16), outputs {} from gate row {} of {} "
                    "and up row {} of {}",
                    p.rows, p.outputs, p.gate_first, gate->rows, p.up_first, up->rows));
  }
  if (static_cast<std::uint8_t>(p.glu.kind) >
      static_cast<std::uint8_t>(ir::GluKind::kSwiGluClamp)) {
    return Refused("vector_glu_q8: unknown GLU");
  }
  if (p.glu.swapped) {
    return Refused("vector_glu_q8: a swapped GLU is the caller's");
  }
  if (auto ok = CheckRows(p.x, p.rows, p.x_stride, gate->k, p.y, p.y_stride, p.outputs); !ok) {
    return ok;
  }
  const std::uint64_t need = VectorQ8Scratch(gate->k, p.rows);
  if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, need, p.x,
                             RowSpanBytes(p.rows, p.x_stride, gate->k, 4), p.y,
                             RowSpanBytes(p.rows, p.y_stride, p.outputs, 4));
      !ok) {
    return ok;
  }
  Args a;
  a.w = *gate;
  a.w2 = *up;
  a.first = static_cast<std::uint32_t>(p.gate_first);
  a.first2 = static_cast<std::uint32_t>(p.up_first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.x = p.x;
  a.x2 = p.x;
  a.x_stride = p.x_stride;
  a.y = p.y;
  a.y_stride = p.y_stride;
  a.glu = static_cast<std::uint8_t>(p.glu.kind);
  a.limit = p.glu.limit;
  a.prepared = p.scratch;
  a.prepared_bytes = p.scratch_bytes;
  return LauncherFor(g, Template::kVectorGluQ8)(a, stream);
}

Status RunMatrix(const Product& p, MatrixPath path, Stream stream) {
  const auto op = OperandOf(p.weight);
  if (!op) {
    return std::unexpected(op.error());
  }
  const std::uint64_t tile = p.rows <= 16 ? 16 : 64;
  if (p.rows == 0 || p.rows > kMaxMatrixRows || p.outputs == 0 || p.first > op->rows ||
      p.outputs > op->rows - p.first) {
    return Refused(std::format("matrix: rows {} (1 to {}), outputs [{}, {}) of {}", p.rows,
                               kMaxMatrixRows, p.first, p.first + p.outputs, op->rows));
  }
  if (auto ok = CheckRows(p.x, p.rows, p.x_stride, op->k, p.y, p.y_stride, p.outputs); !ok) {
    return ok;
  }
  const auto decoded = DecoderOf(p.weight.format);
  if (!decoded) return Refused("vector: unsupported decoder");
  DecoderId id = *decoded;
  const float* x = p.x;
  std::uint64_t x_stride = p.x_stride;
  const Template t = path == MatrixPath::kMma ? Template::kMatrix : Template::kMatrixFma;
  const bool permuted = id == DecoderId::kAffinePermuted;
  if (permuted) id = DecoderId::kAffineSplit;
  const auto launch = LauncherFor(id, t);
  if (launch == nullptr) return Refused("matrix: decoder does not support this arithmetic");
  if (permuted) {
    if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, PermutedProductScratch(op->k, p.rows),
                               p.x, RowSpanBytes(p.rows, p.x_stride, op->k, 4), p.y,
                               RowSpanBytes(p.rows, p.y_stride, p.outputs, 4));
        !ok)
      return ok;
    auto* g = static_cast<float*>(p.scratch);
    if (auto ok = GatherInput(*op, p.x, p.rows, p.x_stride, g, stream); !ok) return ok;
    x = g;
    x_stride = op->k;
  }
  Args a;
  a.w = *op;
  a.first = static_cast<std::uint32_t>(p.first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.x = x;
  a.x_stride = x_stride;
  a.y = p.y;
  a.y_stride = p.y_stride;
  a.tile_rows = static_cast<std::uint32_t>(tile);
  if (!permuted && path == MatrixPath::kMma && FracQ4G256W4A8Fits(*op)) {
    const std::uint64_t w4a8_need = FracQ4W4A8ScratchBytes(op->k, p.rows);
    const std::uint64_t x_bytes = RowSpanBytes(p.rows, p.x_stride, op->k, 4U);
    const std::uint64_t y_bytes = RowSpanBytes(p.rows, p.y_stride, p.outputs, 4U);
    if (p.scratch != nullptr && p.scratch_bytes >= w4a8_need && Aligned(p.scratch, 16) &&
        Apart(p.scratch, w4a8_need, p.x, x_bytes) && Apart(p.scratch, w4a8_need, p.y, y_bytes)) {
      a.prepared = p.scratch;
      a.prepared_bytes = p.scratch_bytes;
    }
  }
  return launch(a, stream);
}

std::uint64_t DequantGemmSlice(std::uint64_t k, std::uint64_t outputs) {
  if (k == 0 || outputs == 0) return 0;
  const std::uint64_t fit = std::max<std::uint64_t>(kDequantSliceBytes / (k * 2) / 64 * 64, 64);
  if (outputs <= fit) return outputs;
  const std::uint64_t slices = (outputs + fit - 1) / fit;
  const std::uint64_t per_slice = (outputs + slices - 1) / slices;
  const std::uint64_t balanced = ((per_slice + 127) / 128) * 128;
  return std::min(fit, balanced);
}
std::uint64_t DequantGemmScratch(std::uint64_t k, std::uint64_t outputs, std::uint64_t rows,
                                 bool bf16_input, bool permuted) {
  const std::uint64_t input = (bf16_input && !permuted) ? 0U : (((rows * k * 2) + 255) / 256 * 256);
  const std::uint64_t tail = std::max<std::uint64_t>(DequantGemmSlice(k, outputs) * k * 2,
                                                     rows * (k >> 6U) * sizeof(float));
  return input + tail;
}

Status RunDequantGemm(const Product& p, void* blas, Stream stream) {
  const auto op = OperandOf(p.weight);
  if (!op) return std::unexpected(op.error());
  const auto decoded = DecoderOf(p.weight.format);
  if (!decoded) return Refused("vector_q8: unsupported decoder");
  const DecoderId id = *decoded;
  if (id != DecoderId::kAffineSplit && id != DecoderId::kAffinePermuted &&
      id != DecoderId::kNvfp4GgmlBlocks && id != DecoderId::kNvfp4Split &&
      id != DecoderId::kNvfp4Atoms && id != DecoderId::kQ1_0Blocks &&
      id != DecoderId::kPq2_0Blocks && id != DecoderId::kFp8ScaledSplit)
    return Refused("dequant gemm: affine, NVFP4, Q1_0, PQ2_0 or pre-Ada FP8 weights only");
  // Non-NVFP4 dequant paths do not apply a per-row tensor scale.
  if (op->tensor_scale != nullptr && id != DecoderId::kNvfp4Split && id != DecoderId::kNvfp4Atoms)
    return Refused("dequant gemm: a tensor-scaled weight");
  if (p.rows == 0 || p.rows > kMaxMatrixRows || p.outputs == 0 || p.first > op->rows ||
      p.outputs > op->rows - p.first)
    return Refused(std::format("dequant gemm: rows {} (1 to {}), outputs [{}, {}) of {}", p.rows,
                               kMaxMatrixRows, p.first, p.first + p.outputs, op->rows));
  const bool f16 = p.weight.format.params.f16_activations;
  if (f16 && (id == DecoderId::kNvfp4GgmlBlocks || id == DecoderId::kNvfp4Split ||
              id == DecoderId::kNvfp4Atoms || id == DecoderId::kQ1_0Blocks ||
              id == DecoderId::kPq2_0Blocks))
    return Refused("dequant gemm: NVFP4, Q1_0 and PQ2_0 decode to BF16 only");
  const bool bf16_input = p.x_bf16 != nullptr;
  const bool bf16_output = p.y_bf16 != nullptr;
  if (bf16_input && f16) return Refused("dequant gemm: BF16 input requires BF16 activations");
  // Measured on GB10 (t2v_bench_aarch64): DequantKernel + cublasGemmEx beats
  // Nvfp4DensePipeKernel by 1.12-1.22x at M=4096 (15.96 vs 17.93 ms on
  // 4096x6144x24576; 20.81 vs 24.02 ms on 4096x8192x24576), so keep dense
  // weight-only NVFP4 on Dequant+cuBLAS (with direct BF16 output) while routed
  // MoE keeps the 2.11-2.25x faster BM=128 Nvfp4GroupedPipeKernel.
  const bool nvfp4_pipe_ok = false;
  const bool bf16_out_ok =
      !f16 && (id == DecoderId::kAffineSplit || id == DecoderId::kAffinePermuted ||
               id == DecoderId::kNvfp4GgmlBlocks ||
               ((id == DecoderId::kNvfp4Split || id == DecoderId::kNvfp4Atoms) &&
                // The BF16 output is cuBLAS's BF16 tensor-core GEMM's.
                Nvfp4DensePipeFits(*op) && AffineDeviceHas(execution::kBf16Mma)));
  if (bf16_output && !bf16_out_ok)
    return Refused("dequant gemm: BF16 output requires BF16 affine or NVFP4");
  if (bf16_input) {
    if (!Aligned(p.x_bf16, 16) || p.x_stride != op->k)
      return Refused("dequant gemm: BF16 input is null, misaligned or strided");
  } else {
    if (p.x == nullptr || !Aligned(p.x, 16) || p.x_stride % 4 != 0 ||
        (p.rows > 1 && p.x_stride < op->k))
      return Refused("dequant gemm: F32 input is null, misaligned or short");
  }
  if (bf16_output) {
    if (!Aligned(p.y_bf16, 4) || p.y_stride < p.outputs)
      return Refused("dequant gemm: BF16 output is misaligned or short");
  } else if (p.y == nullptr || !Aligned(p.y, 4) || (p.rows > 1 && p.y_stride < p.outputs)) {
    return Refused("dequant gemm: F32 output is null, misaligned or short");
  }
  if (id == DecoderId::kFp8ScaledSplit) {
    const std::uint32_t features = execution::FeaturesForArch(AffineDeviceArch());
    if (bf16_output || (features & execution::kBf16Mma) == 0U) {
      return Refused("dequant gemm: FP8 scaled requires F32 output on kBf16Mma");
    }
    if (p.require_fp8_inputs) {
      if (!p.allow_fp8_inputs || (features & execution::kHwFp8) == 0U ||
          !p.weight.format.params.fp8_inputs) {
        return Refused("dequant gemm: FP8 W8A8 requires kHwFp8 and fp8_inputs");
      }
    }
    const std::uint64_t w8a8_need =
        ((((p.rows * static_cast<std::uint64_t>(op->k)) + 255U) / 256U) * 256U) +
        (p.rows * static_cast<std::uint64_t>(op->k >> 7U) * sizeof(float));
    const std::uint64_t bf16_need =
        ((((p.rows * static_cast<std::uint64_t>(op->k) * 2U) + 255U) / 256U) * 256U);
    const std::uint64_t fp8_need = p.require_fp8_inputs ? w8a8_need : (bf16_input ? 0U : bf16_need);
    const void* const x_ptr = bf16_input ? p.x_bf16 : static_cast<const void*>(p.x);
    const std::uint64_t x_bytes = RowSpanBytes(p.rows, p.x_stride, op->k, bf16_input ? 2U : 4U);
    const std::uint64_t y_bytes = RowSpanBytes(p.rows, p.y_stride, p.outputs, 4U);
    if (fp8_need != 0U) {
      if (auto ok =
              CheckScratch(p.scratch, p.scratch_bytes, fp8_need, x_ptr, x_bytes, p.y, y_bytes);
          !ok) {
        return ok;
      }
    }
    Args a;
    a.w = *op;
    a.first = static_cast<std::uint32_t>(p.first);
    a.outputs = static_cast<std::uint32_t>(p.outputs);
    a.rows = static_cast<std::uint32_t>(p.rows);
    a.x = bf16_input ? nullptr : p.x;
    a.x_bf16 = bf16_input ? p.x_bf16 : nullptr;
    a.x_stride = p.x_stride;
    a.y = p.y;
    a.y_stride = p.y_stride;
    a.prepared = p.scratch;
    a.prepared_bytes = p.scratch_bytes;
    if (p.require_fp8_inputs) {
      if (auto r = TryLaunchFp8MmaDequantGemm(a, stream)) return *r;
      return Refused("dequant gemm: FP8 W8A8 MMA unsupported for this shape or image");
    }
    if (p.allow_fp8_inputs && (features & execution::kHwFp8) != 0U &&
        p.weight.format.params.fp8_inputs &&
        (!bf16_input ||
         CheckScratch(p.scratch, p.scratch_bytes, w8a8_need, x_ptr, x_bytes, p.y, y_bytes))) {
      if (auto r = TryLaunchFp8MmaDequantGemm(a, stream)) return *r;
    }
    if (auto r = TryLaunchFp8Sm86DequantGemm(a, stream)) return *r;
    return Refused("dequant gemm: FP8 BF16 DensePipe unsupported for this shape");
  }
  // Exact kBf16F32 NVFP4 dense prefill MMA pipe for kBf16Mma && !kHwFp4 GPUs:
  // eliminates transient BF16 weight DRAM traffic from Dequant + cuBLAS with
  // zero activation quantization.
  {
    const std::uint32_t dev_features = execution::FeaturesForArch(AffineDeviceArch());
    if ((id == DecoderId::kNvfp4Split || id == DecoderId::kNvfp4Atoms) && !f16 &&
        (dev_features & execution::kBf16Mma) != 0U && (dev_features & execution::kHwFp4) == 0U &&
        p.rows >= 32U && (op->k % 64U) == 0U) {
      const void* pipe_x_bf16 = bf16_input ? p.x_bf16 : nullptr;
      std::uint64_t pipe_x_stride = p.x_stride;
      if (!bf16_input) {
        const std::uint64_t x_bf16_bytes = p.rows * static_cast<std::uint64_t>(op->k) * 2U;
        const std::uint64_t y_bytes =
            RowSpanBytes(p.rows, p.y_stride, p.outputs, bf16_output ? 2U : 4U);
        const void* y_span = bf16_output ? p.y_bf16 : static_cast<const void*>(p.y);
        if (p.scratch != nullptr && p.scratch_bytes >= x_bf16_bytes && Aligned(p.scratch, 16) &&
            Apart(p.scratch, x_bf16_bytes, p.x, RowSpanBytes(p.rows, p.x_stride, op->k, 4U)) &&
            Apart(p.scratch, x_bf16_bytes, y_span, y_bytes)) {
          if (auto ok = LaunchConvertInput({.x = p.x,
                                            .rows = static_cast<std::uint32_t>(p.rows),
                                            .x_stride = p.x_stride,
                                            .k = op->k,
                                            .order = nullptr,
                                            .out = p.scratch,
                                            .f16 = false},
                                           stream);
              !ok) {
            return ok;
          }
          pipe_x_bf16 = p.scratch;
          pipe_x_stride = op->k;
        }
      }
      Args a;
      a.w = *op;
      a.first = static_cast<std::uint32_t>(p.first);
      a.outputs = static_cast<std::uint32_t>(p.outputs);
      a.rows = static_cast<std::uint32_t>(p.rows);
      a.x = pipe_x_bf16 != nullptr ? nullptr : p.x;
      a.x_bf16 = pipe_x_bf16;
      a.x_stride = pipe_x_stride;
      a.y = bf16_output ? nullptr : p.y;
      a.y_bf16 = bf16_output ? p.y_bf16 : nullptr;
      a.y_stride = p.y_stride;
      if (auto r = TryLaunchNvfp4Bf16Pipe(a, id == DecoderId::kNvfp4Atoms, stream)) return *r;
    }
  }
  // Fused W4A16 weight-only NVFP4 dense prefill MMA pipe (128x128x64, 2x4 warps,
  // 3-stage cp.async SMEM pipeline): eliminates transient BF16 weight DRAM traffic
  // from DequantKernel + cublasGemmEx while matching DequantNvfp4PackedKernel's
  // BF16 weight operands bit-for-bit.
  if (nvfp4_pipe_ok) {
    const void* pipe_x_bf16 = bf16_input ? p.x_bf16 : nullptr;
    std::uint64_t pipe_x_stride = p.x_stride;
    if (!bf16_input && p.rows >= 512U && p.outputs >= 512U) {
      const std::uint64_t x_bf16_bytes = p.rows * static_cast<std::uint64_t>(op->k) * 2U;
      const std::uint64_t y_bytes =
          RowSpanBytes(p.rows, p.y_stride, p.outputs, bf16_output ? 2U : 4U);
      const void* y_span = bf16_output ? p.y_bf16 : static_cast<const void*>(p.y);
      if (p.scratch != nullptr && p.scratch_bytes >= x_bf16_bytes && Aligned(p.scratch, 16) &&
          Apart(p.scratch, x_bf16_bytes, p.x, RowSpanBytes(p.rows, p.x_stride, op->k, 4U)) &&
          Apart(p.scratch, x_bf16_bytes, y_span, y_bytes)) {
        if (auto ok = LaunchConvertInput({.x = p.x,
                                          .rows = static_cast<std::uint32_t>(p.rows),
                                          .x_stride = p.x_stride,
                                          .k = op->k,
                                          .order = nullptr,
                                          .out = p.scratch,
                                          .f16 = false},
                                         stream);
            !ok) {
          return ok;
        }
        pipe_x_bf16 = p.scratch;
        pipe_x_stride = op->k;
      }
    }
    Args a;
    a.w = *op;
    a.first = static_cast<std::uint32_t>(p.first);
    a.outputs = static_cast<std::uint32_t>(p.outputs);
    a.rows = static_cast<std::uint32_t>(p.rows);
    a.x = pipe_x_bf16 != nullptr ? nullptr : p.x;
    a.x_bf16 = pipe_x_bf16;
    a.x_stride = pipe_x_stride;
    a.y = bf16_output ? nullptr : p.y;
    a.y_bf16 = bf16_output ? p.y_bf16 : nullptr;
    a.y_stride = p.y_stride;
    a.tile_form = (id == DecoderId::kNvfp4Atoms) ? 1U : 0U;
    return LaunchNvfp4DensePipe(a, stream);
  }
  // F12-MLX-SPEED / W10E: AffineDensePipeKernel (128x128x64 2-CTA/SM and
  // 256x128x64 for large M) runs for 4-bit BF16 affine dense prefill shapes on
  // sm_121 — both bias-mode (MLX) and zero-point (W4A16/GPTQ, including
  // act-order kAffinePermuted after permuting x into scratch). When the caller
  // passes F32 input and scratch, convert (and permute if act-order) x once to
  // BF16 so every CTA streams BF16 via cp.async.cg instead of re-reading F32.
  if (id == DecoderId::kAffineSplit && !f16 && !bf16_input && !bf16_output &&
      FracQ4G256W4A8Fits(*op) &&
      AffineDeviceHas(execution::kBf16Mma | execution::kInt8Mma | execution::kDp4a)) {
    const std::uint64_t w4a8_need = FracQ4W4A8ScratchBytes(op->k, p.rows);
    const std::uint64_t x_bytes = RowSpanBytes(p.rows, p.x_stride, op->k, 4U);
    const std::uint64_t y_bytes = RowSpanBytes(p.rows, p.y_stride, p.outputs, 4U);
    if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, w4a8_need, p.x, x_bytes, p.y, y_bytes);
        !ok) {
      return ok;
    }
    Args a;
    a.w = *op;
    a.first = static_cast<std::uint32_t>(p.first);
    a.outputs = static_cast<std::uint32_t>(p.outputs);
    a.rows = static_cast<std::uint32_t>(p.rows);
    a.x = p.x;
    a.x_stride = p.x_stride;
    a.y = p.y;
    a.y_stride = p.y_stride;
    a.prepared = p.scratch;
    a.prepared_bytes = p.scratch_bytes;
    return LaunchFracQ4G256W4A8(a, stream);
  }
  const bool affine_dense_bf16 =
      (id == DecoderId::kAffineSplit || id == DecoderId::kAffinePermuted) && !f16 &&
      op->bits == 4U && (op->scale_type & kAffineF16Tiles) == 0U &&
      (op->scale_type & kAffineI8Inputs) == 0U &&
      ((op->scale_type & kAffineZeroPoint) == 0U || p.rows >= 64U) &&
      (op->group == 32U || (op->group >= 64U && (op->group % 64U) == 0U)) && (op->k % 64U) == 0U &&
      // Every shape on the measured integrated profile; elsewhere BF16
      // mma.sync with cp.async (kBf16Mma), once the tiles fill the SMs.
      (AffineDeviceIntegratedProfile() || (AffineDeviceHas(execution::kBf16Mma) && p.rows >= 128U &&
                                           ((p.rows + 127U) / 128U) * ((p.outputs + 127U) / 128U) >=
                                               static_cast<std::uint64_t>(AffineDeviceSms())));
  if (affine_dense_bf16) {
    const bool is_permuted = (id == DecoderId::kAffinePermuted);
    const void* pipe_x_bf16 = (!is_permuted && bf16_input) ? p.x_bf16 : nullptr;
    std::uint64_t pipe_x_stride = p.x_stride;
    const std::uint64_t x_bf16_bytes = p.rows * static_cast<std::uint64_t>(op->k) * 2U;
    const std::uint64_t y_bytes =
        RowSpanBytes(p.rows, p.y_stride, p.outputs, bf16_output ? 2U : 4U);
    const void* y_span = bf16_output ? p.y_bf16 : static_cast<const void*>(p.y);
    const void* x_span_check = bf16_input ? p.x_bf16 : static_cast<const void*>(p.x);
    const std::uint64_t x_span_check_bytes =
        bf16_input ? x_bf16_bytes : RowSpanBytes(p.rows, p.x_stride, op->k, 4U);
    const bool scratch_ok = p.scratch != nullptr && p.scratch_bytes >= x_bf16_bytes &&
                            Aligned(p.scratch, 16) &&
                            Apart(p.scratch, x_bf16_bytes, x_span_check, x_span_check_bytes) &&
                            Apart(p.scratch, x_bf16_bytes, y_span, y_bytes);
    bool pipe_ready = !is_permuted;
    if (is_permuted) {
      if (scratch_ok) {
        if (bf16_input) {
          if (auto ok = LaunchPermuteBf16Input({.x = p.x_bf16,
                                                .rows = static_cast<std::uint32_t>(p.rows),
                                                .k = op->k,
                                                .order = op->input_order,
                                                .out = p.scratch},
                                               stream);
              !ok) {
            return ok;
          }
        } else {
          if (auto ok = LaunchConvertInput({.x = p.x,
                                            .rows = static_cast<std::uint32_t>(p.rows),
                                            .x_stride = p.x_stride,
                                            .k = op->k,
                                            .order = op->input_order,
                                            .out = p.scratch,
                                            .f16 = false},
                                           stream);
              !ok) {
            return ok;
          }
        }
        pipe_x_bf16 = p.scratch;
        pipe_x_stride = op->k;
        pipe_ready = true;
      }
    } else if (!bf16_input &&
               ((p.rows >= 512U && p.outputs >= 512U) ||
                (bf16_output && (op->scale_type & kAffineZeroPoint) != 0U)) &&
               scratch_ok) {
      if (auto ok = LaunchConvertInput({.x = p.x,
                                        .rows = static_cast<std::uint32_t>(p.rows),
                                        .x_stride = p.x_stride,
                                        .k = op->k,
                                        .order = nullptr,
                                        .out = p.scratch,
                                        .f16 = false},
                                       stream);
          !ok) {
        return ok;
      }
      pipe_x_bf16 = p.scratch;
      pipe_x_stride = op->k;
    } else if (!bf16_input && bf16_output && (op->scale_type & kAffineZeroPoint) != 0U) {
      pipe_ready = false;
    }
    if (pipe_ready) {
      Args a;
      a.w = *op;
      a.first = static_cast<std::uint32_t>(p.first);
      a.outputs = static_cast<std::uint32_t>(p.outputs);
      a.rows = static_cast<std::uint32_t>(p.rows);
      a.x = pipe_x_bf16 != nullptr ? nullptr : p.x;
      a.x_bf16 = pipe_x_bf16;
      a.x_stride = pipe_x_stride;
      a.y = bf16_output ? nullptr : p.y;
      a.y_bf16 = bf16_output ? p.y_bf16 : nullptr;
      a.y_stride = p.y_stride;
      return LaunchAffineDensePipe(a, stream);
    }
  }
  // Fused 4-bit zero-point F16 affine dense prefill MMA kernel (AWQ/GPTQ) for
  // medium-M prefill (64..1024 rows) on sm_121: avoids writing/reading 4x
  // dequantized F16 weights through DRAM when memory-bandwidth bound.
  if (id == DecoderId::kAffineSplit && f16 && !bf16_input && !bf16_output &&
      AffineDensePipeF16ZpFits(*op) &&
      // As above, for the F16 mma.sync kernel (kF16Mma).
      (AffineDeviceIntegratedProfile() || (AffineDeviceHas(execution::kF16Mma) && p.rows >= 128U &&
                                           ((p.rows + 127U) / 128U) * ((p.outputs + 127U) / 128U) >=
                                               static_cast<std::uint64_t>(AffineDeviceSms()))) &&
      p.rows >= 64U && p.rows <= 1024U) {
    const std::uint64_t x_f16_bytes = p.rows * static_cast<std::uint64_t>(op->k) * 2U;
    if (p.scratch != nullptr && p.scratch_bytes >= x_f16_bytes && Aligned(p.scratch, 16) &&
        Apart(p.scratch, x_f16_bytes, p.x, RowSpanBytes(p.rows, p.x_stride, op->k, 4U)) &&
        Apart(p.scratch, x_f16_bytes, p.y, RowSpanBytes(p.rows, p.y_stride, p.outputs, 4U))) {
      if (auto ok = LaunchConvertInput({.x = p.x,
                                        .rows = static_cast<std::uint32_t>(p.rows),
                                        .x_stride = p.x_stride,
                                        .k = op->k,
                                        .order = nullptr,
                                        .out = p.scratch,
                                        .f16 = true},
                                       stream);
          !ok) {
        return ok;
      }
      Args a;
      a.w = *op;
      a.first = static_cast<std::uint32_t>(p.first);
      a.outputs = static_cast<std::uint32_t>(p.outputs);
      a.rows = static_cast<std::uint32_t>(p.rows);
      a.x_bf16 = p.scratch;
      a.x_stride = op->k;
      a.y = p.y;
      a.y_stride = p.y_stride;
      return LaunchAffineDensePipeF16Zp(a, stream);
    }
  }
  const bool permuted = id == DecoderId::kAffinePermuted;
  const bool skip_input_scratch = bf16_input && !permuted;
  const std::uint64_t need = DequantGemmScratch(op->k, p.outputs, p.rows, bf16_input, permuted);
  const void* x_span = bf16_input ? p.x_bf16 : static_cast<const void*>(p.x);
  const std::uint64_t x_span_bytes =
      bf16_input ? (p.rows * op->k * 2U) : RowSpanBytes(p.rows, p.x_stride, op->k, 4U);
  const void* y_span = bf16_output ? p.y_bf16 : static_cast<const void*>(p.y);
  const std::uint64_t y_span_bytes =
      RowSpanBytes(p.rows, p.y_stride, p.outputs, bf16_output ? 2U : 4U);
  if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, need, x_span, x_span_bytes, y_span,
                             y_span_bytes);
      !ok)
    return ok;
  auto* base = static_cast<std::byte*>(p.scratch);
  const void* x = skip_input_scratch ? p.x_bf16 : static_cast<const void*>(base);
  void* w = skip_input_scratch
                ? static_cast<void*>(base)
                : static_cast<void*>(base + ((((p.rows * op->k * 2) + 255) / 256) * 256));
  const std::uint64_t slice = DequantGemmSlice(op->k, p.outputs);
  // Every slice's GEMM checks as the first's (the last is narrower).
  if (auto ok = CheckGemm({.blas = blas,
                           .f16 = f16,
                           .n = static_cast<std::uint32_t>(slice),
                           .m = static_cast<std::uint32_t>(p.rows),
                           .k = op->k,
                           .w = w,
                           .x = x,
                           .y = bf16_output ? nullptr : p.y,
                           .y_bf16 = bf16_output ? p.y_bf16 : nullptr,
                           .ldy = p.y_stride},
                          stream);
      !ok)
    return ok;
  if (id == DecoderId::kQ1_0Blocks && !f16 && p.rows >= 512U && (op->k % 128U) == 0U &&
      // Iq1DensePipe: mma.sync.m16n8k16.f32.bf16 with cp.async.
      AffineDeviceHas(execution::kBf16Mma)) {
    const void* pipe_x_bf16 = bf16_input ? p.x_bf16 : nullptr;
    std::uint64_t pipe_x_stride = p.x_stride;
    if (!bf16_input && p.outputs >= 512U) {
      if (auto ok = LaunchConvertInput({.x = p.x,
                                        .rows = static_cast<std::uint32_t>(p.rows),
                                        .x_stride = p.x_stride,
                                        .k = op->k,
                                        .order = nullptr,
                                        .out = base,
                                        .f16 = false},
                                       stream);
          !ok) {
        return ok;
      }
      pipe_x_bf16 = base;
      pipe_x_stride = op->k;
    }
    Args a;
    a.w = *op;
    a.first = static_cast<std::uint32_t>(p.first);
    a.outputs = static_cast<std::uint32_t>(p.outputs);
    a.rows = static_cast<std::uint32_t>(p.rows);
    a.x = pipe_x_bf16 != nullptr ? nullptr : p.x;
    a.x_bf16 = pipe_x_bf16;
    a.x_stride = pipe_x_stride;
    a.y = p.y;
    a.y_stride = p.y_stride;
    return LaunchIq1DensePipe(a, stream);
  }
  if (bf16_input) {
    if (permuted) {
      if (auto ok = LaunchPermuteBf16Input({.x = p.x_bf16,
                                            .rows = static_cast<std::uint32_t>(p.rows),
                                            .k = op->k,
                                            .order = op->input_order,
                                            .out = base},
                                           stream);
          !ok)
        return ok;
    }
  } else {
    if (auto ok = LaunchConvertInput({.x = p.x,
                                      .rows = static_cast<std::uint32_t>(p.rows),
                                      .x_stride = p.x_stride,
                                      .k = op->k,
                                      .order = permuted ? op->input_order : nullptr,
                                      .out = base,
                                      .f16 = f16},
                                     stream);
        !ok)
      return ok;
  }
  const DecoderId dequant_id = (id == DecoderId::kNvfp4GgmlBlocks || id == DecoderId::kNvfp4Split ||
                                id == DecoderId::kNvfp4Atoms || id == DecoderId::kQ1_0Blocks ||
                                id == DecoderId::kPq2_0Blocks)
                                   ? id
                                   : DecoderId::kAffineSplit;
  for (std::uint64_t j = 0; j < p.outputs; j += slice) {
    const std::uint64_t n = std::min(slice, p.outputs - j);
    if (auto ok = LaunchDequantRows({.decoder = dequant_id,
                                     .w = *op,
                                     .first = static_cast<std::uint32_t>(p.first + j),
                                     .rows = static_cast<std::uint32_t>(n),
                                     .out = w,
                                     .f16 = f16},
                                    stream);
        !ok)
      return ok;
    if (auto ok = LaunchGemm(
            {.blas = blas,
             .f16 = f16,
             .n = static_cast<std::uint32_t>(n),
             .m = static_cast<std::uint32_t>(p.rows),
             .k = op->k,
             .w = w,
             .x = x,
             .y = bf16_output ? nullptr : (p.y + j),
             .y_bf16 = bf16_output ? static_cast<void*>(static_cast<std::uint16_t*>(p.y_bf16) + j)
                                   : nullptr,
             .ldy = p.y_stride},
            stream);
        !ok)
      return ok;
  }
  return {};
}

Status RunDequantGemmGlu(const GluProduct& p, Stream stream) {
  if (p.glu.swapped) return Refused("dequant gemm glu: unswapped GLU only");
  const auto gop = OperandOf(p.gate);
  if (!gop) return std::unexpected(gop.error());
  const auto uop = OperandOf(p.up);
  if (!uop) return std::unexpected(uop.error());
  const auto gd = DecoderOf(p.gate.format);
  const auto ud = DecoderOf(p.up.format);
  if (!gd || !ud || *gd != *ud ||
      (*gd != DecoderId::kAffineSplit && *gd != DecoderId::kAffinePermuted &&
       *gd != DecoderId::kFp8ScaledSplit && *gd != DecoderId::kNvfp4Split &&
       *gd != DecoderId::kNvfp4Atoms))
    return Refused("dequant gemm glu: split/permuted affine, NVFP4, or FP8 weights only");
  if (*gd == DecoderId::kNvfp4Split || *gd == DecoderId::kNvfp4Atoms) {
    if (p.glu.kind != ir::GluKind::kSwiGlu && p.glu.kind != ir::GluKind::kGeGluErf &&
        p.glu.kind != ir::GluKind::kGeGluTanh)
      return Refused("dequant gemm glu: NVFP4 supports unswapped SwiGLU and GeGLU");
    if (gop->k != uop->k || (gop->k % 64U) != 0U)
      return Refused("dequant gemm glu: NVFP4 gate and up K must match and be a multiple of 64");
    if (p.rows == 0 || p.rows > kMaxMatrixRows || p.outputs == 0 || p.gate_first > gop->rows ||
        p.outputs > gop->rows - p.gate_first || p.up_first > uop->rows ||
        p.outputs > uop->rows - p.up_first)
      return Refused("dequant gemm glu: rows or outputs out of range");
    const std::uint32_t features = execution::FeaturesForArch(AffineDeviceArch());
    if ((features & execution::kBf16Mma) == 0U || (features & execution::kHwFp4) != 0U)
      return Refused("dequant gemm glu: NVFP4 BF16 pipe requires kBf16Mma without kHwFp4");
    if (p.gate.format.params.f16_activations || p.up.format.params.f16_activations)
      return Refused("dequant gemm glu: NVFP4 requires BF16 activations");
    const bool bf16_in = p.x_bf16 != nullptr;
    const bool bf16_out = p.y_bf16 != nullptr;
    if (bf16_in) {
      if (!Aligned(p.x_bf16, 16) || p.x_stride < gop->k || (p.x_stride % 8U) != 0U)
        return Refused("dequant gemm glu: invalid or misaligned BF16 input");
    } else {
      if (p.x == nullptr || !Aligned(p.x, 16) || p.x_stride < gop->k || (p.x_stride % 4U) != 0U)
        return Refused("dequant gemm glu: invalid or misaligned F32 input");
    }
    if (bf16_out) {
      if (!Aligned(p.y_bf16, 2) || p.y_stride < p.outputs)
        return Refused("dequant gemm glu: invalid or misaligned BF16 output");
    } else {
      if (p.y == nullptr || !Aligned(p.y, 4) || p.y_stride < p.outputs)
        return Refused("dequant gemm glu: invalid or misaligned F32 output");
    }
    const void* pipe_x_bf16 = p.x_bf16;
    std::uint64_t pipe_x_stride = p.x_stride;
    if (!bf16_in) {
      const std::uint64_t need = p.rows * static_cast<std::uint64_t>(gop->k) * 2U;
      const std::uint64_t x_bytes = RowSpanBytes(p.rows, p.x_stride, gop->k, 4U);
      const std::uint64_t y_bytes = RowSpanBytes(p.rows, p.y_stride, p.outputs, bf16_out ? 2U : 4U);
      const void* y_span = bf16_out ? p.y_bf16 : static_cast<const void*>(p.y);
      if (p.scratch != nullptr && p.scratch_bytes >= need && Aligned(p.scratch, 16) &&
          Apart(p.scratch, need, p.x, x_bytes) && Apart(p.scratch, need, y_span, y_bytes)) {
        if (auto ok = LaunchConvertInput({.x = p.x,
                                          .rows = static_cast<std::uint32_t>(p.rows),
                                          .x_stride = p.x_stride,
                                          .k = gop->k,
                                          .order = nullptr,
                                          .out = p.scratch,
                                          .f16 = false},
                                         stream);
            !ok)
          return ok;
        pipe_x_bf16 = p.scratch;
        pipe_x_stride = gop->k;
      }
    }
    Args a;
    a.w = *gop;
    a.w2 = *uop;
    a.first = static_cast<std::uint32_t>(p.gate_first);
    a.first2 = static_cast<std::uint32_t>(p.up_first);
    a.outputs = static_cast<std::uint32_t>(p.outputs);
    a.rows = static_cast<std::uint32_t>(p.rows);
    a.x = pipe_x_bf16 != nullptr ? nullptr : p.x;
    a.x_bf16 = pipe_x_bf16;
    a.x_stride = pipe_x_stride;
    a.y = bf16_out ? nullptr : p.y;
    a.y_bf16 = p.y_bf16;
    a.y_stride = p.y_stride;
    a.glu = static_cast<std::uint8_t>(p.glu.kind);
    a.limit = p.glu.limit;
    if (auto r = TryLaunchNvfp4Bf16PipeGlu(a, *gd == DecoderId::kNvfp4Atoms, stream)) return *r;
    return Refused(
        "dequant gemm glu: NVFP4 BF16 DensePipe GLU unsupported for this shape or image");
  }
  if (*gd == DecoderId::kAffineSplit && FracQ4G256W4A8Fits(*gop) && FracQ4G256W4A8Fits(*uop)) {
    const bool kind_ok = p.glu.kind == ir::GluKind::kSwiGlu ||
                         p.glu.kind == ir::GluKind::kGeGluErf ||
                         p.glu.kind == ir::GluKind::kGeGluTanh ||
                         (p.glu.kind == ir::GluKind::kSwiGluClamp && std::isfinite(p.glu.limit) &&
                          p.glu.limit > 0.0f);
    if (!kind_ok) return Refused("dequant gemm glu: unsupported GLU kind for fractional_q4 W4A8");
    if (gop->k != uop->k) return Refused("dequant gemm glu: gate and up K must match");
    if (p.rows == 0 || p.rows > kMaxMatrixRows || p.outputs == 0 || p.gate_first > gop->rows ||
        p.outputs > gop->rows - p.gate_first || p.up_first > uop->rows ||
        p.outputs > uop->rows - p.up_first)
      return Refused("dequant gemm glu: rows or outputs out of range");
    if (!AffineDeviceHas(execution::kBf16Mma | execution::kInt8Mma | execution::kDp4a))
      return Refused("dequant gemm glu: fractional_q4 W4A8 requires kBf16Mma, kInt8Mma and kDp4a");
    if (p.x_bf16 != nullptr || p.y_bf16 != nullptr || p.gate.format.params.f16_activations ||
        p.up.format.params.f16_activations)
      return Refused("dequant gemm glu: fractional_q4 W4A8 requires F32 input and output");
    if (auto ok = CheckRows(p.x, p.rows, p.x_stride, gop->k, p.y, p.y_stride, p.outputs); !ok)
      return ok;
    const std::uint64_t w4a8_need = FracQ4W4A8ScratchBytes(gop->k, p.rows);
    const std::uint64_t x_bytes = RowSpanBytes(p.rows, p.x_stride, gop->k, 4U);
    const std::uint64_t y_bytes = RowSpanBytes(p.rows, p.y_stride, p.outputs, 4U);
    if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, w4a8_need, p.x, x_bytes, p.y, y_bytes);
        !ok)
      return ok;
    Args a;
    a.w = *gop;
    a.w2 = *uop;
    a.first = static_cast<std::uint32_t>(p.gate_first);
    a.first2 = static_cast<std::uint32_t>(p.up_first);
    a.outputs = static_cast<std::uint32_t>(p.outputs);
    a.rows = static_cast<std::uint32_t>(p.rows);
    a.x = p.x;
    a.x_stride = p.x_stride;
    a.y = p.y;
    a.y_stride = p.y_stride;
    a.glu = static_cast<std::uint8_t>(p.glu.kind);
    a.limit = p.glu.limit;
    a.up_limit = p.glu.up_limit;
    a.prepared = p.scratch;
    a.prepared_bytes = p.scratch_bytes;
    return LaunchFracQ4G256W4A8Glu(a, stream);
  }
  if (p.glu.kind != ir::GluKind::kSwiGlu) return Refused("dequant gemm glu: unswapped SwiGLU only");
  if (*gd == DecoderId::kFp8ScaledSplit) {
    if (gop->tensor_scale != nullptr || uop->tensor_scale != nullptr)
      return Refused("dequant gemm glu: tensor-scaled weights unsupported");
    if (gop->k != uop->k) return Refused("dequant gemm glu: gate and up K must match");
    if (p.rows == 0 || p.rows > kMaxMatrixRows || p.outputs == 0 || p.gate_first > gop->rows ||
        p.outputs > gop->rows - p.gate_first || p.up_first > uop->rows ||
        p.outputs > uop->rows - p.up_first)
      return Refused("dequant gemm glu: rows or outputs out of range");
    const std::uint32_t features = execution::FeaturesForArch(AffineDeviceArch());
    const bool bf16_in = p.x_bf16 != nullptr;
    if (p.y_bf16 != nullptr || (features & execution::kBf16Mma) == 0U)
      return Refused("dequant gemm glu: FP8 scaled requires F32 output on kBf16Mma");
    if (p.require_fp8_inputs) {
      if (!p.allow_fp8_inputs || (features & execution::kHwFp8) == 0U ||
          !p.gate.format.params.fp8_inputs || !p.up.format.params.fp8_inputs) {
        return Refused("dequant gemm glu: FP8 W8A8 requires kHwFp8 and fp8_inputs");
      }
    }
    if (bf16_in) {
      if (!Aligned(p.x_bf16, 16) || p.x_stride < gop->k || (p.x_stride % 8U) != 0U)
        return Refused("dequant gemm glu: invalid or misaligned BF16 input");
    } else {
      if (p.x == nullptr || !Aligned(p.x, 16) || p.x_stride < gop->k || (p.x_stride % 4U) != 0U)
        return Refused("dequant gemm glu: invalid or misaligned F32 input");
    }
    if (p.y == nullptr || !Aligned(p.y, 4) || p.y_stride < p.outputs)
      return Refused("dequant gemm glu: invalid or misaligned F32 output");
    const std::uint64_t w8a8_need =
        ((((p.rows * static_cast<std::uint64_t>(gop->k)) + 255U) / 256U) * 256U) +
        (p.rows * static_cast<std::uint64_t>(gop->k >> 7U) * sizeof(float));
    const std::uint64_t bf16_need =
        ((((p.rows * static_cast<std::uint64_t>(gop->k) * 2U) + 255U) / 256U) * 256U);
    const std::uint64_t need = p.require_fp8_inputs ? w8a8_need : (bf16_in ? 0U : bf16_need);
    const void* const x_ptr = bf16_in ? p.x_bf16 : static_cast<const void*>(p.x);
    const std::uint64_t x_bytes = RowSpanBytes(p.rows, p.x_stride, gop->k, bf16_in ? 2U : 4U);
    const std::uint64_t y_bytes = RowSpanBytes(p.rows, p.y_stride, p.outputs, 4U);
    if (need != 0U) {
      if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, need, x_ptr, x_bytes, p.y, y_bytes);
          !ok)
        return ok;
    }
    Args a;
    a.w = *gop;
    a.w2 = *uop;
    a.first = static_cast<std::uint32_t>(p.gate_first);
    a.first2 = static_cast<std::uint32_t>(p.up_first);
    a.outputs = static_cast<std::uint32_t>(p.outputs);
    a.rows = static_cast<std::uint32_t>(p.rows);
    a.x = bf16_in ? nullptr : p.x;
    a.x_bf16 = bf16_in ? p.x_bf16 : nullptr;
    a.x_stride = p.x_stride;
    a.y = p.y;
    a.y_stride = p.y_stride;
    a.glu = static_cast<std::uint8_t>(p.glu.kind);
    a.limit = p.glu.limit;
    a.prepared = p.scratch;
    a.prepared_bytes = p.scratch_bytes;
    if (p.require_fp8_inputs) {
      if (auto r = TryLaunchFp8MmaDequantGemmGlu(a, stream)) return *r;
      return Refused("dequant gemm glu: FP8 W8A8 MMA GLU unsupported for this shape or image");
    }
    if (p.allow_fp8_inputs && (features & execution::kHwFp8) != 0U &&
        p.gate.format.params.fp8_inputs && p.up.format.params.fp8_inputs &&
        (!bf16_in ||
         CheckScratch(p.scratch, p.scratch_bytes, w8a8_need, x_ptr, x_bytes, p.y, y_bytes))) {
      if (auto r = TryLaunchFp8MmaDequantGemmGlu(a, stream)) return *r;
    }
    if (auto r = TryLaunchFp8Sm86DequantGemmGlu(a, stream)) return *r;
    return Refused("dequant gemm glu: FP8 BF16 DensePipe GLU unsupported for this shape");
  }
  if (gop->tensor_scale != nullptr || uop->tensor_scale != nullptr)
    return Refused("dequant gemm glu: tensor-scaled weights unsupported");
  if (gop->k != uop->k || gop->group != uop->group ||
      (gop->scale_type & kAffineScaleElement) != (uop->scale_type & kAffineScaleElement))
    return Refused("dequant gemm glu: gate and up formats must match");
  if (p.rows == 0 || p.rows > kMaxMatrixRows || p.outputs == 0 || p.gate_first > gop->rows ||
      p.outputs > gop->rows - p.gate_first || p.up_first > uop->rows ||
      p.outputs > uop->rows - p.up_first)
    return Refused("dequant gemm glu: rows or outputs out of range");
  const bool permuted = (*gd == DecoderId::kAffinePermuted);
  const std::uint32_t affine_features = execution::FeaturesForArch(AffineDeviceArch());
  const bool f16_zp = p.gate.format.params.f16_activations && p.up.format.params.f16_activations &&
                      AffineDensePipeF16ZpFits(*gop) && AffineDensePipeF16ZpFits(*uop) &&
                      (affine_features & execution::kF16Mma) != 0U;
  const bool bf16_bias = !permuted && !p.gate.format.params.f16_activations &&
                         !p.up.format.params.f16_activations && AffineDensePipeFits(*gop) &&
                         AffineDensePipeFits(*uop) && (affine_features & execution::kBf16Mma) != 0U;
  if (!f16_zp && !bf16_bias)
    return Refused(
        "dequant gemm glu: requires 4-bit bias-mode BF16 or zero-point F16 affine on MMA GPU");
  const bool bf16_in = p.x_bf16 != nullptr;
  const bool bf16_out = p.y_bf16 != nullptr;
  if (f16_zp && (bf16_in || bf16_out))
    return Refused("dequant gemm glu: zero-point F16 affine requires F32 input and output");
  if (bf16_in) {
    if (!Aligned(p.x_bf16, 16) || p.x_stride < gop->k || (p.x_stride % 8U) != 0U)
      return Refused("dequant gemm glu: invalid or misaligned BF16 input");
  } else {
    if (p.x == nullptr || !Aligned(p.x, 16) || p.x_stride < gop->k || (p.x_stride % 4U) != 0U)
      return Refused("dequant gemm glu: invalid or misaligned F32 input");
  }
  if (bf16_out) {
    if (!Aligned(p.y_bf16, 2) || p.y_stride < p.outputs)
      return Refused("dequant gemm glu: invalid or misaligned BF16 output");
  } else {
    if (p.y == nullptr || !Aligned(p.y, 4) || p.y_stride < p.outputs)
      return Refused("dequant gemm glu: invalid or misaligned F32 output");
  }
  const void* pipe_x_bf16 = p.x_bf16;
  const void* pipe_x2_f16 = nullptr;
  std::uint64_t pipe_x_stride = p.x_stride;
  if (!bf16_in) {
    const bool distinct_order = permuted && gop->input_order != uop->input_order;
    const std::uint64_t one_bytes =
        (((p.rows * static_cast<std::uint64_t>(gop->k) * 2U) + 255U) / 256U) * 256U;
    const std::uint64_t need = distinct_order ? (2U * one_bytes) : (p.rows * gop->k * 2U);
    const std::uint64_t x_bytes = RowSpanBytes(p.rows, p.x_stride, gop->k, 4U);
    const std::uint64_t y_bytes = RowSpanBytes(p.rows, p.y_stride, p.outputs, bf16_out ? 2U : 4U);
    const void* y_span = bf16_out ? p.y_bf16 : static_cast<const void*>(p.y);
    if (p.scratch != nullptr && p.scratch_bytes >= need && Aligned(p.scratch, 16) &&
        Apart(p.scratch, need, p.x, x_bytes) && Apart(p.scratch, need, y_span, y_bytes)) {
      if (auto ok = LaunchConvertInput({.x = p.x,
                                        .rows = static_cast<std::uint32_t>(p.rows),
                                        .x_stride = p.x_stride,
                                        .k = gop->k,
                                        .order = permuted ? gop->input_order : nullptr,
                                        .out = p.scratch,
                                        .f16 = f16_zp},
                                       stream);
          !ok)
        return ok;
      if (distinct_order) {
        void* const second = static_cast<std::byte*>(p.scratch) + one_bytes;
        if (auto ok = LaunchConvertInput({.x = p.x,
                                          .rows = static_cast<std::uint32_t>(p.rows),
                                          .x_stride = p.x_stride,
                                          .k = gop->k,
                                          .order = uop->input_order,
                                          .out = second,
                                          .f16 = f16_zp},
                                         stream);
            !ok)
          return ok;
        pipe_x2_f16 = second;
      }
      pipe_x_bf16 = p.scratch;
      pipe_x_stride = gop->k;
    } else if (f16_zp) {
      return Refused("dequant gemm glu: zero-point F16 affine requires scratch for F16 input");
    }
  }
  Args a;
  a.w = *gop;
  a.w2 = *uop;
  a.first = static_cast<std::uint32_t>(p.gate_first);
  a.first2 = static_cast<std::uint32_t>(p.up_first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.x = pipe_x_bf16 != nullptr ? nullptr : p.x;
  a.x2 = static_cast<const float*>(pipe_x2_f16);
  a.x_bf16 = pipe_x_bf16;
  a.x_stride = pipe_x_stride;
  a.y = bf16_out ? nullptr : p.y;
  a.y_bf16 = p.y_bf16;
  a.y_stride = p.y_stride;
  a.glu = static_cast<std::uint8_t>(p.glu.kind);
  return f16_zp ? LaunchAffineDensePipeF16ZpGlu(a, stream) : LaunchAffineDensePipeGlu(a, stream);
}

Status RunDequantGemmHcMix(const Product& p, Stream stream) {
  const auto op = OperandOf(p.weight);
  if (!op) return std::unexpected(op.error());
  const auto id = DecoderOf(p.weight.format);
  if (!id || *id != DecoderId::kAffineSplit)
    return Refused("dequant gemm hc_mix: split affine weight only");
  if (op->tensor_scale != nullptr)
    return Refused("dequant gemm hc_mix: tensor-scaled weight unsupported");
  if (p.weight.format.params.f16_activations || !AffineDensePipeFits(*op) ||
      // The BF16 affine pipe's epilogue: BF16 mma.sync with cp.async.
      (op->scale_type & kAffineScaleElement) != 2U || !AffineDeviceHas(execution::kBf16Mma))
    return Refused("dequant gemm hc_mix: requires 4-bit bias-mode BF16-scale affine and BF16 MMA");
  if (p.rows == 0 || p.rows > kMaxMatrixRows || p.outputs == 0 || (p.outputs % 32U) != 0U ||
      p.first > op->rows || p.outputs > (op->rows - p.first) / 4U)
    return Refused("dequant gemm hc_mix: rows or width out of range");
  if (p.x_bf16 == nullptr || !Aligned(p.x_bf16, 16) || p.x_stride < op->k ||
      (p.x_stride % 8U) != 0U)
    return Refused("dequant gemm hc_mix: invalid or misaligned BF16 input");
  if (p.hc_normed == nullptr || !Aligned(p.hc_normed, 4))
    return Refused("dequant gemm hc_mix: invalid or misaligned BF16 hc_normed input");
  const bool bf16_out = p.y_bf16 != nullptr;
  if (bf16_out) {
    if (!Aligned(p.y_bf16, 4) || p.y_stride < p.outputs || (p.y_stride % 2U) != 0U)
      return Refused("dequant gemm hc_mix: invalid or misaligned BF16 output");
  } else {
    if (p.y == nullptr || !Aligned(p.y, 8) || p.y_stride < p.outputs || (p.y_stride % 2U) != 0U)
      return Refused("dequant gemm hc_mix: invalid or misaligned F32 output");
  }
  const std::uint64_t x_bytes = RowSpanBytes(p.rows, p.x_stride, op->k, 2U);
  const std::uint64_t xn_bytes = p.rows * p.outputs * 4U * 2U;
  const std::uint64_t y_bytes = RowSpanBytes(p.rows, p.y_stride, p.outputs, bf16_out ? 2U : 4U);
  const void* const y_span = bf16_out ? p.y_bf16 : static_cast<const void*>(p.y);
  if (!Apart(y_span, y_bytes, p.x_bf16, x_bytes) || !Apart(y_span, y_bytes, p.hc_normed, xn_bytes))
    return Refused("dequant gemm hc_mix: output overlaps input");
  Args a;
  a.w = *op;
  a.first = static_cast<std::uint32_t>(p.first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.x_bf16 = p.x_bf16;
  a.x_stride = p.x_stride;
  a.hc_normed = p.hc_normed;
  a.y = bf16_out ? nullptr : p.y;
  a.y_bf16 = p.y_bf16;
  a.y_stride = p.y_stride;
  return LaunchAffineDensePipeHcMix(a, stream);
}

namespace {
constexpr std::uint64_t Round256(std::uint64_t b) { return (b + 255) / 256 * 256; }
}  // namespace

bool Fp8TensorScaled(const format::TensorFormat& f) {
  return f.encoding == Encoding::kFp8Scaled && f.stacked != 0 && f.shape.ne[1] % f.stacked == 0 &&
         f.params.block_cols == f.shape.ne[0] && f.params.block_rows == f.shape.ne[1] / f.stacked &&
         (f.params.block_rows != fp8::kGroup || f.params.block_cols != fp8::kGroup);
}

bool Fp8GemmFits(const format::TensorFormat& f, std::uint64_t first, std::uint64_t outputs) {
  constexpr std::uint64_t kBlock = fp8::kGroup;
  // 128 x 128 blocks, or (NV4P) one block a projection, which the GEMM
  // reads as such a grid of its scale (Fp8TensorScaled).
  const bool tensor_scaled = Fp8TensorScaled(f);
  if (!fp8::Available() || f.encoding != Encoding::kFp8Scaled || f.layout != Layout::kSplit ||
      !f.params.fp8_inputs || f.params.tensor_scale ||
      ((f.params.block_rows != kBlock || f.params.block_cols != kBlock) && !tensor_scaled) ||
      f.stacked == 0 || outputs == 0)
    return false;
  const std::uint64_t k = f.shape.ne[0];
  const std::uint64_t n = f.shape.ne[1];
  // An unstacked per-tensor-scaled weight shares one scale across all rows,
  // so CUTLASS's ScaleGranularityN = 16 path computes all output channels
  // uniformly in W8A8 FP8 for any 16-multiple output width.
  const std::uint64_t n_align = (tensor_scaled && f.stacked == 1) ? 16U : kBlock;
  if (k == 0 || k % kBlock != 0 || n % f.stacked != 0 || outputs < n_align ||
      outputs % n_align != 0 || first > n || outputs > n - first ||
      k > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
      outputs > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
    return false;
  // Each stacked projection whole block rows, so that row r's scales are
  // grid row r / scale_gran_n throughout; the slice from an aligned row.
  return (n / f.stacked) % n_align == 0 && first % n_align == 0;
}

std::uint64_t Fp8GemmScratch(std::uint64_t k, std::uint64_t outputs, std::uint64_t rows,
                             bool residual, bool prepared, bool tensor_scaled, bool bf16_out) {
  if (k == 0 || outputs == 0 || rows == 0 ||
      rows > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
      outputs > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
    return 0;
  const std::uint64_t scale_gran_n = outputs % fp8::kGroup == 0 ? fp8::kGroup : 16U;
  if (outputs % scale_gran_n != 0) return 0;
  // Sized for either tile, so that a forced tile (Product::gemm_tile) fits.
  const auto workspace_of = [&](int tile) {
    return fp8::Workspace(static_cast<int>(rows), static_cast<int>(outputs), static_cast<int>(k),
                          residual, tile, bf16_out);
  };
  const std::uint64_t workspace = Round256(std::max(workspace_of(64), workspace_of(128)));
  // A tensor-scaled weight's scale grid (FillScaleGrid) after the rest.
  const std::uint64_t grid_rows = outputs / scale_gran_n;
  const std::uint64_t grid = tensor_scaled ? Round256(grid_rows * (k / fp8::kGroup) * 4) : 0;
  if (prepared) return workspace + grid;
  return Round256(rows * k) + Round256((k / fp8::kGroup) * rows * 4) + workspace + grid;
}

static_assert(fp8::kGroup == ir::kFp8PreparedGroup);

Status RunFp8Prepare(const float* x, std::uint64_t rows, std::uint64_t x_stride, std::uint64_t k,
                     void* payload, std::uint64_t payload_bytes, Stream stream) {
  const std::uint64_t need = ir::Fp8PreparedBytes(k, rows);
  if (!fp8::Available() || need == 0 || rows > kMaxMatrixRows)
    return Refused(std::format(
        "fp8 prepare: needs sm_121a, K a multiple of 128 below 2^30 and 1 to {} rows (K {}, "
        "rows {})",
        kMaxMatrixRows, k, rows));
  if (x == nullptr || payload == nullptr || payload_bytes < need ||
      reinterpret_cast<std::uintptr_t>(payload) % 16 != 0 || (rows > 1 && x_stride < k) ||
      reinterpret_cast<std::uintptr_t>(x) % 16 != 0 || x_stride % 4 != 0)
    return Refused(std::format(
        "fp8 prepare: x 16-byte aligned rows of whole float4s, a payload of {} bytes 16-byte "
        "aligned",
        need));
  if (!Apart(x, (((rows - 1) * x_stride) + k) * 4, payload, need))
    return Refused("fp8 prepare: the payload overlaps x");
  auto* base = static_cast<std::byte*>(payload);
  if (const int e = fp8::Quantize(x, static_cast<std::uint32_t>(rows), x_stride,
                                  static_cast<std::uint32_t>(k), base,
                                  reinterpret_cast<float*>(base + Round256(rows * k)), stream);
      e != 0)
    return std::unexpected(std::format("fp8 prepare: CUDA error {}", e));
  return {};
}

Status RunRmsNormFp8Prepare(const float* x, std::uint64_t rows, std::uint64_t x_stride,
                            const float* weight, float eps, std::uint64_t k, void* payload,
                            std::uint64_t payload_bytes, void* normed, bool norm_bf16,
                            Stream stream) {
  const std::uint64_t need = ir::Fp8PreparedBytes(k, rows);
  if (!fp8::Available() || need == 0 || rows > kMaxMatrixRows || !(eps > 0.0F) ||
      !std::isfinite(eps))
    return Refused(std::format(
        "rms_norm fp8 prepare: needs sm_121a, positive finite eps, K a multiple of 128 below 2^30 "
        "and 1 to {} rows (K {}, rows {})",
        kMaxMatrixRows, k, rows));
  if (x == nullptr || weight == nullptr || payload == nullptr || payload_bytes < need ||
      reinterpret_cast<std::uintptr_t>(payload) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(weight) % 16 != 0 || (rows > 1 && x_stride < k) ||
      reinterpret_cast<std::uintptr_t>(x) % 16 != 0 || x_stride % 4 != 0 ||
      (normed != nullptr && reinterpret_cast<std::uintptr_t>(normed) % 16 != 0))
    return Refused(std::format(
        "rms_norm fp8 prepare: 16-byte aligned x (float4 stride), weight, payload ({} bytes) and "
        "optional normed output",
        need));
  const std::uint64_t x_bytes = (((rows - 1) * x_stride) + k) * 4;
  const std::uint64_t w_bytes = k * 4;
  if (!Apart(x, x_bytes, payload, need) || !Apart(weight, w_bytes, payload, need))
    return Refused("rms_norm fp8 prepare: the payload overlaps x or weight");
  if (normed != nullptr) {
    const std::uint64_t n_bytes = rows * k * (norm_bf16 ? 2 : 4);
    if (!Apart(x, x_bytes, normed, n_bytes) || !Apart(weight, w_bytes, normed, n_bytes) ||
        !Apart(payload, need, normed, n_bytes))
      return Refused("rms_norm fp8 prepare: normed output overlaps x, weight or payload");
  }
  auto* base = static_cast<std::byte*>(payload);
  if (const int e = fp8::RmsNormQuantize(
          x, x_stride, weight, eps, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(k),
          base, reinterpret_cast<float*>(base + Round256(rows * k)), normed, norm_bf16, stream);
      e != 0)
    return std::unexpected(std::format("rms_norm fp8 prepare: CUDA error {}", e));
  return {};
}

Status RunRmsNormFp8PrepareBf16Projs(const float* x, std::uint64_t rows, std::uint64_t x_stride,
                                     const float* weight, float eps, std::uint64_t k, void* payload,
                                     std::uint64_t payload_bytes, const void* w0, std::uint64_t n0,
                                     const void* w1, std::uint64_t n1, float* y0, float* y1,
                                     Stream stream) {
  if (!fp8::Available()) return Refused("rms_norm fp8 prepare bf16 projs: needs sm_121a");
  if (rows == 0 || rows > kMaxMatrixRows || k == 0 || k % fp8::kGroup != 0 ||
      k > std::numeric_limits<std::uint32_t>::max() || !std::isfinite(eps) || eps < 0.0F)
    return Refused("rms_norm fp8 prepare bf16 projs: invalid shape or eps");
  if (n0 == 0 || n1 == 0 || n0 % 8 != 0 || n1 % 8 != 0 || n0 + n1 > 128)
    return Refused("rms_norm fp8 prepare bf16 projs: invalid projection widths");
  const std::uint64_t need = ir::Fp8PreparedBytes(k, rows);
  if (need == 0 || x == nullptr || weight == nullptr || payload == nullptr || w0 == nullptr ||
      w1 == nullptr || y0 == nullptr || y1 == nullptr || payload_bytes < need ||
      (rows > 1 && x_stride < k) || reinterpret_cast<std::uintptr_t>(x) % 16 != 0 ||
      x_stride % 4 != 0 || reinterpret_cast<std::uintptr_t>(weight) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(payload) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(w0) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(w1) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(y0) % 4 != 0 ||
      reinterpret_cast<std::uintptr_t>(y1) % 4 != 0)
    return Refused("rms_norm fp8 prepare bf16 projs: operands must be aligned with valid extents");
  const std::uint64_t x_bytes = (((rows - 1) * x_stride) + k) * 4;
  const std::uint64_t w_bytes = k * 4;
  const std::uint64_t w0_bytes = k * n0 * 2;
  const std::uint64_t w1_bytes = k * n1 * 2;
  const std::uint64_t y0_bytes = rows * n0 * 4;
  const std::uint64_t y1_bytes = rows * n1 * 4;
  if (!Apart(x, x_bytes, payload, need) || !Apart(weight, w_bytes, payload, need) ||
      !Apart(w0, w0_bytes, payload, need) || !Apart(w1, w1_bytes, payload, need) ||
      !Apart(y0, y0_bytes, payload, need) || !Apart(y1, y1_bytes, payload, need) ||
      !Apart(y0, y0_bytes, y1, y1_bytes) || !Apart(x, x_bytes, y0, y0_bytes) ||
      !Apart(x, x_bytes, y1, y1_bytes) || !Apart(weight, w_bytes, y0, y0_bytes) ||
      !Apart(weight, w_bytes, y1, y1_bytes) || !Apart(w0, w0_bytes, y0, y0_bytes) ||
      !Apart(w0, w0_bytes, y1, y1_bytes) || !Apart(w1, w1_bytes, y0, y0_bytes) ||
      !Apart(w1, w1_bytes, y1, y1_bytes))
    return Refused("rms_norm fp8 prepare bf16 projs: outputs overlap inputs or each other");
  auto* base = static_cast<std::byte*>(payload);
  if (const int e = fp8::RmsNormQuantizeBf16Projs(
          x, x_stride, weight, eps, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(k),
          base, reinterpret_cast<float*>(base + Round256(rows * k)), w0,
          static_cast<std::uint32_t>(n0), w1, static_cast<std::uint32_t>(n1), y0, y1, stream);
      e != 0)
    return std::unexpected(std::format("rms_norm fp8 prepare bf16 projs: CUDA error {}", e));
  return {};
}

namespace {
static_assert(
    static_cast<int>(fp8::GluForm::kSwiGlu) == static_cast<int>(ir::GluKind::kSwiGlu) &&
    static_cast<int>(fp8::GluForm::kGeGluErf) == static_cast<int>(ir::GluKind::kGeGluErf) &&
    static_cast<int>(fp8::GluForm::kGeGluTanh) == static_cast<int>(ir::GluKind::kGeGluTanh) &&
    static_cast<int>(fp8::GluForm::kSwiGluClamp) == static_cast<int>(ir::GluKind::kSwiGluClamp) &&
    static_cast<int>(fp8::GluForm::kSwiGluOai) == static_cast<int>(ir::GluKind::kSwiGluOai) &&
    static_cast<int>(fp8::GluForm::kSwiGluSoftcap) ==
        static_cast<int>(ir::GluKind::kSwiGluSoftcap) &&
    static_cast<int>(fp8::GluForm::kSigmoidMul) == static_cast<int>(ir::GluKind::kSigmoidMul));
}  // namespace

Status RunFp8Gemm(const Product& p, Stream stream) {
  const auto op = OperandOf(p.weight);
  if (!op) return std::unexpected(op.error());
  const auto& f = p.weight.format;
  if (!Fp8GemmFits(f, p.first, p.outputs))
    return Refused(std::format(
        "fp8 gemm: needs a declared-W8A8 fp8_scaled weight of 128 x 128 blocks (or unstacked "
        "per-tensor-scaled with 16-multiple outputs) on sm_121a (outputs [{}, {}) of {})",
        p.first, p.first + p.outputs, op->rows));
  if (p.rows == 0 || p.rows > kMaxMatrixRows)
    return Refused(std::format("fp8 gemm: rows {} (1 to {})", p.rows, kMaxMatrixRows));
  const bool bf16_out = p.y_bf16 != nullptr;
  const bool bf16_x = p.x_bf16 != nullptr || p.up_bf16 != nullptr;
  const bool bf16_glu = p.up_bf16 != nullptr;
  void* const y_ptr = bf16_out ? p.y_bf16 : static_cast<void*>(p.y);
  const std::uint64_t y_elem = bf16_out ? 2U : 4U;
  if (bf16_out && (p.y != nullptr || p.c != nullptr || p.outputs % 8 != 0 || p.y_stride % 8 != 0))
    return Refused(
        "fp8 gemm: BF16 output requires y == null, no residual, and outputs/stride multiples of 8");
  if (bf16_x && (p.x_bf16 == nullptr || p.x != nullptr || p.up != nullptr ||
                 p.prepared_codes != nullptr || p.prepared_scales != nullptr))
    return Refused("fp8 gemm: BF16 input requires x_bf16 without F32 or prepared inputs");
  const void* const x_ptr = bf16_x ? p.x_bf16 : static_cast<const void*>(p.x);
  const std::uint64_t x_elem = bf16_x ? 2U : 4U;
  if (x_ptr == nullptr || y_ptr == nullptr ||
      (p.rows > 1 && (p.x_stride < op->k || p.y_stride < p.outputs)) ||
      reinterpret_cast<std::uintptr_t>(x_ptr) % 16 != 0 || p.x_stride % (16 / x_elem) != 0 ||
      reinterpret_cast<std::uintptr_t>(y_ptr) % 16 != 0 || p.y_stride % (16 / y_elem) != 0)
    return Refused("fp8 gemm: inputs and outputs must be 16-byte aligned with valid row strides");
  // The bytes a strided operand of `rows` rows of `width` elements spans.
  const auto span = [&](std::uint64_t stride, std::uint64_t width, std::uint64_t elem = 4) {
    return (((p.rows - 1) * stride) + width) * elem;
  };
  const bool strided_head_x = p.x_head_stride != 0;
  if (strided_head_x) {
    if (bf16_x || p.up == nullptr || p.prepared_codes != nullptr || p.x_head_dim == 0 ||
        p.x_head_dim % fp8::kGroup != 0 || op->k % p.x_head_dim != 0 ||
        p.x_head_stride < p.x_head_dim || p.x_head_stride % 4U != 0)
      return Refused("fp8 gemm: invalid strided-head GLU gate geometry");
  }
  const std::uint64_t x_row_span =
      strided_head_x ? (((op->k / p.x_head_dim) - 1) * p.x_head_stride + p.x_head_dim) : op->k;
  const std::uint64_t x_bytes = span(p.x_stride, x_row_span, x_elem);
  const std::uint64_t y_bytes = span(p.y_stride, p.outputs, y_elem);
  if (!Apart(x_ptr, x_bytes, y_ptr, y_bytes))
    return Refused("fp8 gemm: the input overlaps the output");
  const void* const up_ptr = bf16_glu ? p.up_bf16 : static_cast<const void*>(p.up);
  if (up_ptr != nullptr) {
    if (!bf16_glu && !bf16_out) {
      if (auto ok = CheckRows(p.up, p.rows, p.up_stride, op->k, p.y, p.y_stride, p.outputs); !ok)
        return ok;
    } else if ((p.up_stride < op->k && p.rows > 1) ||
               reinterpret_cast<std::uintptr_t>(up_ptr) % 16 != 0 ||
               p.up_stride % (16 / x_elem) != 0) {
      return Refused("fp8 gemm: up must be 16-byte aligned with valid row stride");
    }
    const bool softcap_ok = p.glu.kind == ir::GluKind::kSwiGluSoftcap &&
                            std::isfinite(p.glu.limit) && p.glu.limit > 0.0f &&
                            std::isfinite(p.glu.up_limit) && p.glu.up_limit > 0.0f;
    const bool glu_kind_ok = static_cast<std::uint8_t>(p.glu.kind) <=
                                 static_cast<std::uint8_t>(ir::GluKind::kSwiGluOai) ||
                             softcap_ok || p.glu.kind == ir::GluKind::kSigmoidMul;
    if (p.glu.swapped || !glu_kind_ok)
      return Refused("fp8 gemm: the GLU of two sources, of a known kind");
    if (!Apart(up_ptr, span(p.up_stride, op->k, x_elem), y_ptr, y_bytes))
      return Refused("fp8 gemm: the GLU's up overlaps the output");
  }
  if (p.c != nullptr) {
    if (reinterpret_cast<std::uintptr_t>(p.c) % 16 != 0 || p.c_stride % 4 != 0 ||
        (p.rows > 1 && p.c_stride < p.outputs))
      return Refused(
          "fp8 gemm: the residual must be 16-byte aligned with rows of whole float4s, a row "
          "apart");
    if (!Apart(p.c, span(p.c_stride, p.outputs), y_ptr, y_bytes))
      return Refused("fp8 gemm: the residual overlaps the output");
  }
  const bool residual = p.c != nullptr;
  // XM1: prepared rows (RunFp8Prepare's payload) replace the quantization.
  const bool prepared = p.prepared_codes != nullptr || p.prepared_scales != nullptr;
  if (prepared && (p.prepared_codes == nullptr || p.prepared_scales == nullptr || p.up != nullptr ||
                   reinterpret_cast<std::uintptr_t>(p.prepared_codes) % 16 != 0 ||
                   reinterpret_cast<const std::byte*>(p.prepared_scales) !=
                       static_cast<const std::byte*>(p.prepared_codes) + Round256(p.rows * op->k)))
    return Refused(
        "fp8 gemm: prepared rows are one 16-byte aligned payload of codes then scales, with no "
        "GLU");
  const bool tensor_scaled = Fp8TensorScaled(f);
  const std::uint64_t need =
      Fp8GemmScratch(op->k, p.outputs, p.rows, residual, prepared, tensor_scaled, bf16_out);
  // Prepared rows may leave no workspace to need (and none given).
  if (need != 0 || !prepared) {
    if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, need, x_ptr, x_bytes, y_ptr, y_bytes);
        !ok)
      return ok;
  }
  if (up_ptr != nullptr && !Apart(p.scratch, need, up_ptr, span(p.up_stride, op->k, x_elem)))
    return Refused("fp8 gemm: the scratch overlaps the GLU's up");
  if (residual && !Apart(p.scratch, need, p.c, span(p.c_stride, p.outputs)))
    return Refused("fp8 gemm: the scratch overlaps the residual");
  // Projections of whole block rows (Fp8GemmFits): the grid's rows are the
  // matrix's scale_gran_n-row blocks in order, across stacked projections too.
  const std::uint64_t scale_gran_n = p.outputs % fp8::kGroup == 0 ? fp8::kGroup : 16U;
  const std::uint64_t grid_cols = op->k / fp8::kGroup;
  const std::uint64_t grid_row = p.first / scale_gran_n;
  auto* base = static_cast<std::byte*>(p.scratch);
  void* codes = base;
  auto* scales = reinterpret_cast<float*>(base + Round256(p.rows * op->k));
  void* workspace =
      prepared ? base : base + Round256(p.rows * op->k) + Round256(grid_cols * p.rows * 4);
  if (prepared) {
    const std::uint64_t payload = ir::Fp8PreparedBytes(op->k, p.rows);
    if (!Apart(p.prepared_codes, payload, y_ptr, y_bytes) ||
        (residual && !Apart(p.prepared_codes, payload, p.c, span(p.c_stride, p.outputs))) ||
        (need != 0 && !Apart(p.prepared_codes, payload, p.scratch, need)))
      return Refused("fp8 gemm: the prepared rows overlap the output, residual or scratch");
    codes = const_cast<void*>(p.prepared_codes);
    scales = const_cast<float*>(p.prepared_scales);
  }
  // A tensor-scaled weight's grid, filled per call at the scratch's end.
  const std::uint64_t grid_rows = p.outputs / scale_gran_n;
  float* grid = tensor_scaled
                    ? reinterpret_cast<float*>(base + need - Round256(grid_rows * grid_cols * 4))
                    : nullptr;
  const fp8::Gemm gemm{
      .m = static_cast<int>(p.rows),
      .n = static_cast<int>(p.outputs),
      .k = static_cast<int>(op->k),
      .a = codes,
      .a_scales = scales,
      .b = op->data + (p.first * op->k),
      .b_scales = tensor_scaled
                      ? grid
                      : reinterpret_cast<const float*>(op->scales) + (grid_row * grid_cols),
      .d = y_ptr,
      .ldd = static_cast<std::int64_t>(p.y_stride),
      .workspace = fp8::Workspace(static_cast<int>(p.rows), static_cast<int>(p.outputs),
                                  static_cast<int>(op->k), residual, static_cast<int>(p.gemm_tile),
                                  bf16_out) != 0
                       ? workspace
                       : nullptr,
      .c = p.c,
      .ldc = static_cast<std::int64_t>(p.c_stride),
      .tile_m = static_cast<int>(p.gemm_tile),
      .swizzle = static_cast<int>(p.gemm_swizzle),
      .bf16_out = bf16_out};
  int quantized = 0;
  if (!prepared) {
    const float glu_second =
        p.glu.kind == ir::GluKind::kSwiGluSoftcap ? p.glu.up_limit : ir::kSwiGluOaiAlpha;
    if (bf16_glu) {
      quantized = fp8::GluQuantizeBf16(static_cast<fp8::GluForm>(p.glu.kind), p.glu.limit,
                                       glu_second, p.x_bf16, p.x_stride, p.up_bf16, p.up_stride,
                                       static_cast<std::uint32_t>(p.rows),
                                       static_cast<std::uint32_t>(op->k), codes, scales, stream);
    } else if (bf16_x) {
      quantized = fp8::QuantizeBf16(p.x_bf16, static_cast<std::uint32_t>(p.rows), p.x_stride, op->k,
                                    codes, scales, stream);
    } else if (p.up != nullptr) {
      quantized = fp8::GluQuantize(
          static_cast<fp8::GluForm>(p.glu.kind), p.glu.limit, glu_second, p.x, p.x_stride, p.up,
          p.up_stride, static_cast<std::uint32_t>(p.rows), static_cast<std::uint32_t>(op->k), codes,
          scales, stream, p.x_head_dim, p.x_head_stride);
    } else {
      quantized = fp8::Quantize(p.x, static_cast<std::uint32_t>(p.rows), p.x_stride, op->k, codes,
                                scales, stream);
    }
  }
  if (const int e = quantized; e != 0)
    return std::unexpected(std::format("fp8 gemm: input quantization: CUDA error {}", e));
  if (tensor_scaled) {
    if (const int e = fp8::FillScaleGrid(
            reinterpret_cast<const float*>(op->scales), f.params.block_rows, p.first,
            static_cast<std::uint32_t>(grid_rows), static_cast<std::uint32_t>(grid_cols), grid,
            stream, static_cast<std::uint32_t>(scale_gran_n));
        e != 0)
      return std::unexpected(std::format("fp8 gemm: scale grid: CUDA error {}", e));
  }
  if (const int e = fp8::Run(gemm, stream); e != 0)
    return std::unexpected(
        std::format("fp8 gemm: CUTLASS {} ({})", e > 0 ? "refused" : "failed", e));
  return {};
}

bool Fp4GemmFits(const format::TensorFormat& f, std::uint64_t first, std::uint64_t outputs) {
  if (!fp4::Available() || f.encoding != Encoding::kNvfp4 || f.layout != Layout::kScaleAtoms ||
      !f.params.fp4_inputs || !f.params.tensor_scale || f.stacked == 0 || outputs == 0 ||
      f.shape.ne[2] > 1 || f.shape.ne[3] > 1)
    return false;
  const std::uint64_t k = f.shape.ne[0];
  const std::uint64_t n = f.shape.ne[1];
  if (k == 0 || k % fp4::kKMultiple != 0 || k > (std::uint64_t{1} << 20) || n % f.stacked != 0 ||
      outputs % 4 != 0 || first > n || outputs > n - first ||
      outputs > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
      fp4::PaddedRows(n) / fp4::kAtomRows > 65535U)
    return false;
  // The slice from a whole atom row (its scales then start a 128-row atom
  // group), within one stacked projection (one tensor scale).
  const std::uint64_t per = n / f.stacked;
  return first % fp4::kAtomRows == 0 && first / per == (first + outputs - 1) / per;
}

std::uint64_t Fp4GemmScratch(std::uint64_t k, std::uint64_t outputs, std::uint64_t rows,
                             bool residual, bool prepared, bool bf16_out, bool bf16_c, bool relu2) {
  if (k == 0 || rows == 0 || rows > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
    return 0;
  const std::uint64_t workspace =
      fp4::Workspace(static_cast<int>(rows), static_cast<int>(outputs), static_cast<int>(k),
                     residual, bf16_out, bf16_c, relu2);
  if (prepared) return Round256(fp4::PaddedRows(rows) * 4) + workspace;
  return fp4::RowsLayout{.k = k, .rows = rows}.bytes() + workspace;
}

static_assert(fp4::kKMultiple == ir::kFp4PreparedKMultiple);

Status RunFp4Prepare(const float* x, std::uint64_t rows, std::uint64_t x_stride, std::uint64_t k,
                     void* payload, std::uint64_t payload_bytes, Stream stream) {
  const std::uint64_t need = ir::Fp4PreparedBytes(k, rows);
  if (!fp4::Available() || need == 0 || rows > kMaxMatrixRows)
    return Refused(std::format(
        "fp4 prepare: needs sm_121a, K a multiple of 64 to 2^20 and 1 to {} rows (K {}, rows {})",
        kMaxMatrixRows, k, rows));
  const fp4::RowsLayout q{.k = k, .rows = rows};
  static_assert(sizeof(float) == 4);
  if (q.bytes() != need || q.scales() != ir::Fp4PreparedScalesOffset(k, rows) ||
      q.row_scales() != ir::Fp4PreparedRowScalesOffset(k, rows))
    return Refused("fp4 prepare: the payload schema differs from the rows' layout");
  if (x == nullptr || payload == nullptr || payload_bytes < need ||
      reinterpret_cast<std::uintptr_t>(payload) % 16 != 0 || (rows > 1 && x_stride < k) ||
      reinterpret_cast<std::uintptr_t>(x) % 16 != 0 || x_stride % 4 != 0)
    return Refused(std::format(
        "fp4 prepare: x 16-byte aligned rows of whole float4s, a payload of {} bytes 16-byte "
        "aligned",
        need));
  if (!Apart(x, (((rows - 1) * x_stride) + k) * 4, payload, need))
    return Refused("fp4 prepare: the payload overlaps x");
  auto* base = static_cast<std::byte*>(payload);
  if (const int e =
          fp4::Quantize(x, static_cast<std::uint32_t>(rows), x_stride,
                        static_cast<std::uint32_t>(k), nullptr, base + fp4::RowsLayout::codes(),
                        base + q.scales(), reinterpret_cast<float*>(base + q.row_scales()), stream);
      e != 0)
    return std::unexpected(std::format("fp4 prepare: CUDA error {}", e));
  return {};
}

Status RunRmsNormFp4Prepare(const float* x, std::uint64_t rows, std::uint64_t x_stride,
                            const float* weight, float eps, std::uint64_t k, void* payload,
                            std::uint64_t payload_bytes, void* normed, bool norm_bf16,
                            Stream stream) {
  const std::uint64_t need = ir::Fp4PreparedBytes(k, rows);
  if (!fp4::Available() || need == 0 || k > fp4::kRmsNormMaxK || rows > kMaxMatrixRows ||
      !(eps > 0.0F) || !std::isfinite(eps))
    return Refused(std::format(
        "rms_norm fp4 prepare: needs sm_121a, positive finite eps, K a multiple of 64 to {} "
        "and 1 to {} rows (K {}, rows {})",
        fp4::kRmsNormMaxK, kMaxMatrixRows, k, rows));
  const fp4::RowsLayout q{.k = k, .rows = rows};
  if (q.bytes() != need || q.scales() != ir::Fp4PreparedScalesOffset(k, rows) ||
      q.row_scales() != ir::Fp4PreparedRowScalesOffset(k, rows))
    return Refused("rms_norm fp4 prepare: the payload schema differs from the rows' layout");
  if (x == nullptr || weight == nullptr || payload == nullptr || payload_bytes < need ||
      reinterpret_cast<std::uintptr_t>(payload) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(weight) % 16 != 0 || (rows > 1 && x_stride < k) ||
      reinterpret_cast<std::uintptr_t>(x) % 16 != 0 || x_stride % 4 != 0 ||
      (normed != nullptr && reinterpret_cast<std::uintptr_t>(normed) % 16 != 0))
    return Refused(std::format(
        "rms_norm fp4 prepare: 16-byte aligned x (float4 stride), weight, payload ({} bytes) and "
        "optional normed output",
        need));
  const std::uint64_t x_bytes = (((rows - 1) * x_stride) + k) * 4;
  const std::uint64_t w_bytes = k * 4;
  if (!Apart(x, x_bytes, payload, need) || !Apart(weight, w_bytes, payload, need))
    return Refused("rms_norm fp4 prepare: the payload overlaps x or weight");
  if (normed != nullptr) {
    const std::uint64_t n_bytes = rows * k * (norm_bf16 ? 2 : 4);
    if (!Apart(x, x_bytes, normed, n_bytes) || !Apart(weight, w_bytes, normed, n_bytes) ||
        !Apart(payload, need, normed, n_bytes))
      return Refused("rms_norm fp4 prepare: normed output overlaps x, weight or payload");
  }
  auto* base = static_cast<std::byte*>(payload);
  if (const int e = fp4::RmsNormQuantize(
          x, x_stride, weight, eps, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(k),
          base + fp4::RowsLayout::codes(), base + q.scales(),
          reinterpret_cast<float*>(base + q.row_scales()), normed, norm_bf16, stream);
      e != 0)
    return std::unexpected(std::format("rms_norm fp4 prepare: CUDA error {}", e));
  return {};
}

Status RunFp4Gemm(const Product& p, Stream stream) {
  const auto op = OperandOf(p.weight);
  if (!op) return std::unexpected(op.error());
  const auto& f = p.weight.format;
  if (!Fp4GemmFits(f, p.first, p.outputs) || op->tensor_scale == nullptr || op->rows_per_scale == 0)
    return Refused(std::format(
        "fp4 gemm: needs a declared-W4A4 NVFP4 weight in scale atoms with its tensor scale on "
        "sm_121a, K a multiple of 64, outputs a multiple of 4 from a 128-row atom within one "
        "projection (outputs [{}, {}) of {})",
        p.first, p.first + p.outputs, op->rows));
  if (p.rows == 0 || p.rows > kMaxMatrixRows)
    return Refused(std::format("fp4 gemm: rows {} (1 to {})", p.rows, kMaxMatrixRows));
  const bool bf16_out = p.y_bf16 != nullptr;
  const bool bf16_glu = p.x_bf16 != nullptr || p.up_bf16 != nullptr;
  const bool bf16_c = p.c_bf16 != nullptr;
  if (bf16_c && p.c != nullptr)
    return Refused("fp4 gemm: cannot specify both F32 and BF16 residuals");
  const void* const c_ptr = bf16_c ? p.c_bf16 : static_cast<const void*>(p.c);
  const std::uint64_t c_elem = bf16_c ? 2U : 4U;
  void* const y_ptr = bf16_out ? p.y_bf16 : static_cast<void*>(p.y);
  const std::uint64_t y_elem = bf16_out ? 2U : 4U;
  if (bf16_out && (p.y != nullptr || (c_ptr != nullptr && !bf16_c) || p.outputs % 8 != 0 ||
                   p.y_stride % 8 != 0))
    return Refused(
        "fp4 gemm: BF16 output requires y == null, no F32 residual, and outputs/stride multiples "
        "of 8");
  if (bf16_glu && (p.x_bf16 == nullptr || p.up_bf16 == nullptr || p.x != nullptr ||
                   p.up != nullptr || p.prepared_codes != nullptr || p.prepared_scales != nullptr))
    return Refused("fp4 gemm: BF16 GLU requires both x_bf16 and up_bf16 without F32/prepared");
  const void* const x_ptr = bf16_glu ? p.x_bf16 : static_cast<const void*>(p.x);
  const std::uint64_t x_elem = bf16_glu ? 2U : 4U;
  if (x_ptr == nullptr || y_ptr == nullptr ||
      (p.rows > 1 && (p.x_stride < op->k || p.y_stride < p.outputs)) ||
      reinterpret_cast<std::uintptr_t>(x_ptr) % 16 != 0 || p.x_stride % (16 / x_elem) != 0 ||
      reinterpret_cast<std::uintptr_t>(y_ptr) % 16 != 0 || p.y_stride % (16 / y_elem) != 0)
    return Refused("fp4 gemm: inputs and outputs must be 16-byte aligned with valid row strides");
  const auto span = [&](std::uint64_t stride, std::uint64_t width, std::uint64_t elem = 4) {
    return (((p.rows - 1) * stride) + width) * elem;
  };
  const std::uint64_t x_bytes = span(p.x_stride, op->k, x_elem);
  const std::uint64_t y_bytes = span(p.y_stride, p.outputs, y_elem);
  if (!Apart(x_ptr, x_bytes, y_ptr, y_bytes))
    return Refused("fp4 gemm: the input overlaps the output");
  const void* const up_ptr = bf16_glu ? p.up_bf16 : static_cast<const void*>(p.up);
  if (up_ptr != nullptr) {
    if ((p.rows > 1 && p.up_stride < op->k) || reinterpret_cast<std::uintptr_t>(up_ptr) % 16 != 0 ||
        p.up_stride % (16 / x_elem) != 0)
      return Refused("fp4 gemm: the GLU's up must be 16-byte aligned with valid row stride");
    const bool softcap_ok = p.glu.kind == ir::GluKind::kSwiGluSoftcap &&
                            std::isfinite(p.glu.limit) && p.glu.limit > 0.0f &&
                            std::isfinite(p.glu.up_limit) && p.glu.up_limit > 0.0f;
    if (p.glu.swapped || (static_cast<std::uint8_t>(p.glu.kind) >
                              static_cast<std::uint8_t>(ir::GluKind::kSwiGluOai) &&
                          !softcap_ok))
      return Refused("fp4 gemm: the GLU of two sources, of a known kind");
    if (!Apart(up_ptr, span(p.up_stride, op->k, x_elem), y_ptr, y_bytes))
      return Refused("fp4 gemm: the GLU's up overlaps the output");
  }
  if (c_ptr != nullptr) {
    if (reinterpret_cast<std::uintptr_t>(c_ptr) % 16 != 0 || p.c_stride % (16 / c_elem) != 0 ||
        (bf16_c && p.outputs % 8 != 0) || (p.rows > 1 && p.c_stride < p.outputs))
      return Refused(
          "fp4 gemm: the residual must be 16-byte aligned with valid row stride, a row apart");
    if (!Apart(c_ptr, span(p.c_stride, p.outputs, c_elem), y_ptr, y_bytes))
      return Refused("fp4 gemm: the residual overlaps the output");
  }
  const bool residual = c_ptr != nullptr;
  const bool prepared = p.prepared_codes != nullptr || p.prepared_scales != nullptr;
  const fp4::RowsLayout q{.k = op->k, .rows = p.rows};
  const auto* payload = static_cast<const std::byte*>(p.prepared_codes);
  if (prepared && (p.prepared_codes == nullptr || up_ptr != nullptr ||
                   reinterpret_cast<std::uintptr_t>(p.prepared_codes) % 16 != 0 ||
                   (p.prepared_scales != nullptr &&
                    reinterpret_cast<const std::byte*>(p.prepared_scales) != payload + q.scales())))
    return Refused(
        "fp4 gemm: prepared rows are one 16-byte aligned payload of codes, atoms and row scales, "
        "with no GLU");
  const std::uint64_t need =
      Fp4GemmScratch(op->k, p.outputs, p.rows, residual, prepared, bf16_out, bf16_c, p.relu2);
  if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, need, x_ptr, x_bytes, y_ptr, y_bytes); !ok)
    return ok;
  if (up_ptr != nullptr && !Apart(p.scratch, need, up_ptr, span(p.up_stride, op->k, x_elem)))
    return Refused("fp4 gemm: the scratch overlaps the GLU's up");
  if (residual && !Apart(p.scratch, need, c_ptr, span(p.c_stride, p.outputs, c_elem)))
    return Refused("fp4 gemm: the scratch overlaps the residual");
  if (prepared) {
    const std::uint64_t bytes = ir::Fp4PreparedBytes(op->k, p.rows);
    if (bytes != q.bytes() || !Apart(payload, bytes, y_ptr, y_bytes) ||
        (residual && !Apart(payload, bytes, c_ptr, span(p.c_stride, p.outputs, c_elem))) ||
        !Apart(payload, bytes, p.scratch, need))
      return Refused("fp4 gemm: the prepared rows overlap the output, residual or scratch");
  }
  const float* tensor_scale = op->tensor_scale + (p.first / op->rows_per_scale);
  auto* base = static_cast<std::byte*>(p.scratch);
  const std::byte* rows = prepared ? payload : base;
  auto* alpha = reinterpret_cast<float*>(prepared ? base : base + q.row_scales());
  void* workspace = prepared ? base + Round256(fp4::PaddedRows(p.rows) * 4) : base + q.bytes();
  const fp4::Gemm gemm{
      .m = static_cast<int>(p.rows),
      .n = static_cast<int>(p.outputs),
      .k = static_cast<int>(op->k),
      .a = rows + fp4::RowsLayout::codes(),
      .a_scales = rows + q.scales(),
      .b = op->data + (p.first * (op->k / 2)),
      .b_scales = op->scales + (p.first * (op->k / fp4::kBlock)),
      .alpha = alpha,
      .d = y_ptr,
      .ldd = static_cast<std::int64_t>(p.y_stride),
      .workspace = fp4::Workspace(static_cast<int>(p.rows), static_cast<int>(p.outputs),
                                  static_cast<int>(op->k), residual, bf16_out, bf16_c, p.relu2) != 0
                       ? workspace
                       : nullptr,
      .c = c_ptr,
      .ldc = static_cast<std::int64_t>(p.c_stride),
      .bf16_out = bf16_out,
      .bf16_c = bf16_c,
      .relu2 = p.relu2};
  const auto rows32 = static_cast<std::uint32_t>(p.rows);
  const auto k32 = static_cast<std::uint32_t>(op->k);
  int e = 0;
  const float glu_second =
      p.glu.kind == ir::GluKind::kSwiGluSoftcap ? p.glu.up_limit : ir::kSwiGluOaiAlpha;
  if (prepared) {
    e = fp4::Alpha(reinterpret_cast<const float*>(payload + q.row_scales()), tensor_scale,
                   static_cast<std::uint32_t>(fp4::PaddedRows(p.rows)), alpha, stream);
  } else if (bf16_glu) {
    e = fp4::GluQuantizeBf16(static_cast<fp8::GluForm>(p.glu.kind), p.glu.limit, glu_second,
                             p.x_bf16, p.x_stride, p.up_bf16, p.up_stride, rows32, k32,
                             tensor_scale, base + fp4::RowsLayout::codes(), base + q.scales(),
                             alpha, stream);
  } else if (p.up != nullptr) {
    e = fp4::GluQuantize(static_cast<fp8::GluForm>(p.glu.kind), p.glu.limit, glu_second, p.x,
                         p.x_stride, p.up, p.up_stride, rows32, k32, tensor_scale,
                         base + fp4::RowsLayout::codes(), base + q.scales(), alpha, stream);
  } else {
    e = fp4::Quantize(p.x, rows32, p.x_stride, k32, tensor_scale, base + fp4::RowsLayout::codes(),
                      base + q.scales(), alpha, stream);
  }
  if (e != 0) return std::unexpected(std::format("fp4 gemm: input quantization: CUDA error {}", e));
  if (const int r = fp4::Run(gemm, stream); r != 0)
    return std::unexpected(
        std::format("fp4 gemm: CUTLASS {} ({})", r > 0 ? "refused" : "failed", r));
  return {};
}

Status RunVectorGlu(const GluProduct& p, Stream stream) {
  const auto gate = OperandOf(p.gate);
  if (!gate) {
    return std::unexpected("gate: " + gate.error());
  }
  const auto up = OperandOf(p.up);
  if (!up) {
    return std::unexpected("up: " + up.error());
  }
  if (gate->k != up->k) {
    return Refused(std::format("vector_glu: gate's K {} and up's {} differ", gate->k, up->k));
  }
  if (p.rows == 0 || p.rows > kMaxVectorRows || p.outputs == 0 || p.gate_first > gate->rows ||
      p.outputs > gate->rows - p.gate_first || p.up_first > up->rows ||
      p.outputs > up->rows - p.up_first) {
    return Refused(
        std::format("vector_glu: rows {} (1 to 16), outputs {} from gate row {} of {} "
                    "and up row {} of {}",
                    p.rows, p.outputs, p.gate_first, gate->rows, p.up_first, up->rows));
  }
  if (static_cast<std::uint8_t>(p.glu.kind) >
      static_cast<std::uint8_t>(ir::GluKind::kSwiGluClamp)) {
    return Refused("vector_glu: unknown GLU");
  }
  if (p.glu.swapped) {
    return Refused("vector_glu: a swapped GLU is the caller's (it names the gate and the up)");
  }
  if (auto ok = CheckRows(p.x, p.rows, p.x_stride, gate->k, p.y, p.y_stride, p.outputs); !ok) {
    return ok;
  }
  const auto gd = DecoderOf(p.gate.format);
  const auto ud = DecoderOf(p.up.format);
  if (!gd || !ud) return Refused("vector_glu: unsupported decoder");
  DecoderId g = *gd;
  DecoderId u = *ud;
  // Act-order weights read their own gathered input (each its own order):
  // the gate's in the scratch's first half, the up's in its second. A gate
  // and up bound to one stored input order (the importer stored identical
  // orders once, docs/artifact-format.md "Shared input orders") read one
  // gathered input: the same address holds the same order, so the up's
  // gather would repeat the gate's, and the GLU reads x once (prepares one
  // input) as for an unpermuted pair.
  const bool gate_permuted = g == DecoderId::kAffinePermuted;
  const bool up_permuted = u == DecoderId::kAffinePermuted;
  if (gate_permuted) g = DecoderId::kAffineSplit;
  if (up_permuted) u = DecoderId::kAffineSplit;
  const Launcher launch = g == u ? LauncherFor(g, Template::kVectorGlu) : MixedGluLauncher(g, u);
  if (launch == nullptr) {
    return Refused(std::format("vector_glu: no instantiation for gate {} with up {}",
                               DecoderName(g), DecoderName(u)));
  }
  const std::uint64_t x_bytes = RowSpanBytes(p.rows, p.x_stride, gate->k, 4);
  const std::uint64_t y_bytes = RowSpanBytes(p.rows, p.y_stride, p.outputs, 4);
  const std::uint32_t* order = nullptr;
  const std::uint32_t* order2 = nullptr;
  if (gate_permuted || up_permuted) {
    if (!(gate_permuted && up_permuted))
      return Refused("vector_glu: an act-order weight pairs with another act-order weight");
    if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, PermutedGluScratch(gate->k, p.rows), p.x,
                               x_bytes, p.y, y_bytes);
        !ok)
      return ok;
    order = gate->input_order;
    if (up->input_order != gate->input_order) order2 = up->input_order;
  }
  Args a;
  if (g == DecoderId::kAffineSplit && u == DecoderId::kAffineSplit) {
    const std::uint64_t inputs = order2 != nullptr ? 2 : 1;
    a.prepared =
        PreparedInput(p.scratch, p.scratch_bytes,
                      gate_permuted ? Align256(PermutedGluScratch(gate->k, p.rows)) : 0, gate->k,
                      p.rows, inputs, p.x, x_bytes, p.y, y_bytes, &a.prepared_bytes);
    if (a.prepared == nullptr && !gate_permuted && FracQ4G256W4A8Fits(*gate) &&
        FracQ4G256W4A8Fits(*up)) {
      const std::uint64_t w4a8_need = FracQ4W4A8ScratchBytes(gate->k, p.rows);
      if (p.scratch != nullptr && p.scratch_bytes >= w4a8_need && Aligned(p.scratch, 16) &&
          Apart(p.scratch, w4a8_need, p.x, x_bytes) && Apart(p.scratch, w4a8_need, p.y, y_bytes)) {
        a.prepared = p.scratch;
        a.prepared_bytes = p.scratch_bytes;
      }
    }
    if (gate_permuted) {
      a.order = order;
      a.order2 = order2;
      a.gather_scratch = static_cast<float*>(p.scratch);
    }
  }
  a.w = *gate;
  a.w2 = *up;
  a.first = static_cast<std::uint32_t>(p.gate_first);
  a.first2 = static_cast<std::uint32_t>(p.up_first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.x = p.x;
  a.x2 = nullptr;
  a.x_stride = p.x_stride;
  a.y = p.y;
  a.y_stride = p.y_stride;
  a.glu = static_cast<std::uint8_t>(p.glu.kind);
  a.limit = p.glu.limit;
  a.vector_path = p.vector_path;
  a.vector_split = p.vector_split;
  a.vector_cluster = p.vector_cluster;
  a.vector_input = p.vector_input;
  a.bf16_input_truncation = p.bf16_input_truncation;
  if (g == u) {
    if (g == DecoderId::kNvfp4Split || g == DecoderId::kNvfp4Atoms) {
      if (auto r = TryLaunchNvfp4Sm86VectorGlu(a, g == DecoderId::kNvfp4Atoms, stream)) return *r;
    } else if (g == DecoderId::kFp8ScaledSplit) {
      if (auto r = TryLaunchFp8Sm86VectorGlu(a, stream)) return *r;
    }
  }
  return launch(a, stream);
}

Status RunGrouped(const GroupedProduct& p, Stream stream) {
  const auto id = DecoderOf(p.format);
  if (!id) {
    return Refused(std::format("grouped: no decoder for {}.{}",
                               format::Info(p.format.encoding).name,
                               format::Info(p.format.layout).name));
  }
  if (auto valid = format::Validate(p.format); !valid) {
    return Refused(std::format("grouped: {}", format::FormatErrorName(valid.error())));
  }
  const std::uint64_t k = p.format.shape.ne[0];
  const std::uint64_t n = p.format.shape.ne[1];
  if (k % Row(*id).k_multiple != 0 || k >= kMaxK || n >= kMaxRows) {
    return Refused(
        std::format("grouped: K {} must be a multiple of {} below 2^30", k, Row(*id).k_multiple));
  }
  if (p.experts == nullptr || !Aligned(p.experts, alignof(Operand)) || p.offsets == nullptr ||
      p.pair_rows == nullptr || p.experts_count == 0 || p.experts_count > kMaxGridY ||
      p.outputs == 0 || p.first > n || p.outputs > n - p.first || p.pairs > kMaxRows ||
      p.x_rows > kMaxRows || p.y_rows > kMaxRows ||
      ((p.tile_descs != nullptr) != (p.tile_count != nullptr)) ||
      (p.tile_descs != nullptr &&
       (p.tile_m == 0 || !Aligned(p.tile_descs, alignof(GroupedTileDesc)) ||
        !Aligned(p.tile_count, alignof(std::uint32_t))))) {
    return Refused(std::format("grouped: {} experts (1 to 65535), outputs [{}, {}) of {}, {} pairs",
                               p.experts_count, p.first, p.first + p.outputs, n, p.pairs));
  }
  const bool bf16_in = p.x_bf16 != nullptr;
  const bool bf16_out = p.y_bf16 != nullptr;
  if (bf16_in || bf16_out) {
    const bool nvfp4_bf16 = *id == DecoderId::kNvfp4Split || *id == DecoderId::kNvfp4Atoms;
    const bool fp8_bf16_out =
        *id == DecoderId::kFp8ScaledSplit && p.fp8_w8a8 && !bf16_in && bf16_out;
    if (*id != DecoderId::kAffineSplit && *id != DecoderId::kBf16Dense && !nvfp4_bf16 &&
        !fp8_bf16_out)
      return Refused(
          "grouped: BF16 input/output requires affine.split, bf16, nvfp4, or fp8 w8a8 output");
    if (bf16_in) {
      if (p.x != nullptr || !Aligned(p.x_bf16, 16) || p.x_stride % 8 != 0 || p.x_stride < k)
        return Refused("grouped: BF16 input must be 16-byte aligned with x_stride % 8 == 0");
    } else if (p.x == nullptr || !Aligned(p.x, 16) || p.x_stride % 4 != 0 || p.x_stride < k) {
      return Refused("grouped: F32 input must be 16-byte aligned with x_stride % 4 == 0");
    }
    if (bf16_out) {
      if (p.y != nullptr || !Aligned(p.y_bf16, 4) || p.y_stride < p.outputs)
        return Refused("grouped: BF16 output must be 4-byte aligned with y_stride >= outputs");
    } else if (p.y == nullptr || p.y_stride < p.outputs) {
      return Refused("grouped: F32 output is null or short");
    }
  } else if (auto ok = CheckRows(p.x, 2, p.x_stride, k, p.y, p.y_stride, p.outputs); !ok) {
    return ok;
  }
  if (p.fp8_sorted_in) {
    const std::uint64_t need_sorted = Fp8SortedPayloadBytes(p.pairs, k);
    if (*id != DecoderId::kFp8ScaledSplit || !p.fp8_w8a8 || bf16_in || p.x == nullptr ||
        !Aligned(p.x, 16) || (k & 127U) != 0U || p.x_stride != k || p.x_rows < p.pairs ||
        need_sorted == 0U || (p.x_rows * k * sizeof(float)) < need_sorted)
      return Refused("grouped: fp8_sorted_in requires packed Fp8ScaledSplit W8A8 sorted payload");
  }
  Args a;
  a.w.k = static_cast<std::uint32_t>(k);  // each expert's operand must match
  a.w.rows = static_cast<std::uint32_t>(n);
  if (p.format.encoding == Encoding::kAffine) {
    a.w.group = static_cast<std::uint16_t>(p.format.params.group);
    a.w.bits = p.format.params.bits;
    a.w.scale_type = static_cast<std::uint8_t>(p.format.params.scale);
    if (p.format.params.zero_point) a.w.scale_type |= kAffineZeroPoint;
    if (p.format.params.f16_activations) {
      a.w.scale_type |= kAffineF16Tiles;  // the launcher's tile element; each expert's own
    }
    if (p.format.params.fractional_offset) a.w.scale_type |= kAffineFractionalOffset;
    if (p.format.params.i8_inputs) a.w.scale_type |= kAffineI8Inputs;
    if (p.format.params.signed_codes) a.w.scale_type |= kAffineSignedCodes;
  }
  if (p.format.encoding == Encoding::kFp8Scaled) {
    a.w.scale_row_bytes = p.format.params.block_rows;
    a.w.pad = p.format.params.block_cols;
    a.w.rows_per_scale =
        static_cast<std::uint32_t>(p.format.stacked > 0 ? (n / p.format.stacked) : n);
  }
  a.experts = p.experts;
  a.first = static_cast<std::uint32_t>(p.first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.x = p.x;
  a.x_bf16 = p.x_bf16;
  a.x_stride = p.x_stride;
  a.y = p.y;
  a.y_bf16 = p.y_bf16;
  a.y_stride = p.y_stride;
  a.offsets = p.offsets;
  a.pair_rows = p.pair_rows;
  a.pair_out = p.pair_out;
  a.tile_descs = p.tile_descs;
  a.tile_count = p.tile_count;
  a.tile_m = p.tile_m;
  a.experts_count = static_cast<std::uint32_t>(p.experts_count);
  a.pairs = static_cast<std::uint32_t>(p.pairs);
  a.x_rows = static_cast<std::uint32_t>(p.x_rows);
  a.y_rows = static_cast<std::uint32_t>(p.y_rows);
  a.tile_rows = p.rows_hint > 16 ? 64 : 16;
  // The launcher takes the vector form at a hint its decoder's screen chose.
  const std::uint64_t vec_max =
      std::max<std::uint64_t>(4U, GroupedVectorRows(*id, static_cast<std::uint32_t>(k)));
  a.rows = (p.by_rows || p.force_vector) && p.rows_hint <= vec_max
               ? static_cast<std::uint32_t>(p.rows_hint)
               : 0U;
  a.grouped_vector = p.force_vector;
  a.fp8_w8a8 = p.fp8_w8a8;
  a.fp8_sorted_in = p.fp8_sorted_in;
  a.tile_form = p.tile_form;
  if (*id == DecoderId::kFp8ScaledSplit && p.fp8_w8a8 && !p.fp8_sorted_in &&
      !p.format.params.tensor_scale && a.tile_rows == 64 && a.rows == 0) {
    const std::uint64_t need = Fp8GroupedW8A8ScratchBytes(p.x_rows, k);
    const void* y_span = bf16_out ? p.y_bf16 : static_cast<const void*>(p.y);
    const std::uint64_t y_span_bytes =
        RowSpanBytes(p.y_rows, p.y_stride, p.outputs, bf16_out ? 2U : 4U);
    if (need != 0 && p.scratch != nullptr && p.scratch_bytes >= need && Aligned(p.scratch, 16) &&
        Apart(p.scratch, need, p.x, RowSpanBytes(p.x_rows, p.x_stride, k, 4U)) &&
        Apart(p.scratch, need, y_span, y_span_bytes) &&
        Apart(p.scratch, need, p.experts, p.experts_count * sizeof(Operand)) &&
        Apart(p.scratch, need, p.offsets, (p.experts_count + 1) * sizeof(std::int32_t)) &&
        Apart(p.scratch, need, p.pair_rows, p.pairs * sizeof(std::int32_t)) &&
        (p.pair_out == nullptr ||
         Apart(p.scratch, need, p.pair_out, p.pairs * sizeof(std::int32_t))) &&
        (p.tile_descs == nullptr ||
         (Apart(p.scratch, need, p.tile_descs,
                MaxGroupedTiles(p.pairs, p.experts_count, p.tile_m) * sizeof(GroupedTileDesc)) &&
          Apart(p.scratch, need, p.tile_count, sizeof(std::uint32_t))))) {
      a.prepared = p.scratch;
      a.prepared_bytes = p.scratch_bytes;
    }
  }
  DecoderId use = *id;
  // The pipe's screen (launch.h PipeTaken) covered AffineSplit's own experts:
  // act-order experts, gathered then run as AffineSplit below, keep the tiles.
  if (use == DecoderId::kAffinePermuted && a.tile_form == 0) a.tile_form = 1;
  if (use == DecoderId::kAffinePermuted) {
    // Each routed pair's input row gathered by its expert's order, then the
    // split product over those rows (pair p reads gathered row p).
    const std::uint64_t rows_bytes = p.pairs * k * sizeof(float);
    const std::uint64_t need = PermutedGroupedScratch(k, p.pairs);
    if (auto ok = CheckScratch(p.scratch, p.scratch_bytes, need, p.x,
                               RowSpanBytes(p.x_rows, p.x_stride, k, 4), p.y,
                               RowSpanBytes(p.y_rows, p.y_stride, p.outputs, 4));
        !ok)
      return ok;
    // Nor over the worklist and the expert table the gather and product read.
    if (!Apart(p.scratch, need, p.experts, p.experts_count * sizeof(Operand)) ||
        !Apart(p.scratch, need, p.offsets, (p.experts_count + 1) * sizeof(std::int32_t)) ||
        !Apart(p.scratch, need, p.pair_rows, p.pairs * sizeof(std::int32_t)) ||
        (p.pair_out != nullptr &&
         !Apart(p.scratch, need, p.pair_out, p.pairs * sizeof(std::int32_t))))
      return Refused("permuted grouped product: scratch overlaps its experts or worklist");
    auto* rows = static_cast<float*>(p.scratch);
    auto* ids = reinterpret_cast<std::int32_t*>(static_cast<std::byte*>(p.scratch) + rows_bytes);
    if (auto ok = LaunchGatherPairs({.experts = p.experts,
                                     .experts_count = static_cast<std::uint32_t>(p.experts_count),
                                     .offsets = p.offsets,
                                     .pair_rows = p.pair_rows,
                                     .pairs = static_cast<std::uint32_t>(p.pairs),
                                     .x_rows = static_cast<std::uint32_t>(p.x_rows),
                                     .k = static_cast<std::uint32_t>(k),
                                     .x = p.x,
                                     .x_stride = p.x_stride,
                                     .out = rows,
                                     .out_rows = ids},
                                    stream);
        !ok)
      return ok;
    a.x = rows;
    a.x_stride = k;
    a.pair_rows = ids;
    a.tile_descs = nullptr;
    a.tile_count = nullptr;
    a.tile_m = 0;
    a.x_rows = static_cast<std::uint32_t>(p.pairs);
    use = DecoderId::kAffineSplit;
  }
  if (*id == DecoderId::kAffineSplit && !bf16_in && a.tile_rows == 64 && a.rows == 0 &&
      PipeTaken(a.tile_form, true, AffineDeviceIntegratedProfile()) && AffineGroupedPipeFits(a.w) &&
      p.x_rows > 0 && p.x != nullptr && Aligned(p.x, 16) && (p.x_stride % 4U) == 0U &&
      p.x_stride >= k) {
    const std::uint64_t x_bf16_bytes = p.x_rows * k * 2U;
    const void* y_span = bf16_out ? p.y_bf16 : static_cast<const void*>(p.y);
    const std::uint64_t y_span_bytes =
        RowSpanBytes(p.y_rows, p.y_stride, p.outputs, bf16_out ? 2U : 4U);
    if (p.scratch != nullptr && p.scratch_bytes >= x_bf16_bytes && Aligned(p.scratch, 16) &&
        Apart(p.scratch, x_bf16_bytes, p.x, RowSpanBytes(p.x_rows, p.x_stride, k, 4U)) &&
        Apart(p.scratch, x_bf16_bytes, y_span, y_span_bytes) &&
        Apart(p.scratch, x_bf16_bytes, p.experts, p.experts_count * sizeof(Operand)) &&
        Apart(p.scratch, x_bf16_bytes, p.offsets, (p.experts_count + 1) * sizeof(std::int32_t)) &&
        Apart(p.scratch, x_bf16_bytes, p.pair_rows, p.pairs * sizeof(std::int32_t)) &&
        (p.pair_out == nullptr ||
         Apart(p.scratch, x_bf16_bytes, p.pair_out, p.pairs * sizeof(std::int32_t))) &&
        (p.tile_descs == nullptr ||
         (Apart(p.scratch, x_bf16_bytes, p.tile_descs,
                MaxGroupedTiles(p.pairs, p.experts_count, p.tile_m) * sizeof(GroupedTileDesc)) &&
          Apart(p.scratch, x_bf16_bytes, p.tile_count, sizeof(std::uint32_t))))) {
      if (auto ok = LaunchConvertInput({.x = p.x,
                                        .rows = static_cast<std::uint32_t>(p.x_rows),
                                        .x_stride = p.x_stride,
                                        .k = static_cast<std::uint32_t>(k),
                                        .order = nullptr,
                                        .out = p.scratch,
                                        .f16 = false},
                                       stream);
          !ok) {
        return ok;
      }
      a.x = nullptr;
      a.x_bf16 = p.scratch;
      a.x_stride = k;
    }
  }
  const Launcher launch = LauncherFor(use, Template::kGrouped);
  if (launch == nullptr) {
    return Refused(
        std::format("grouped: decoder {} does not support grouped products", DecoderName(use)));
  }
  return launch(a, stream);
}

Status RunGroupedGlu(const GroupedProduct& p, Stream stream) {
  const auto id = DecoderOf(p.format);
  const auto up = DecoderOf(p.up_format);
  if (!id || !up || *id != *up || !DecoderHasMma(*id) || *id == DecoderId::kAffinePermuted)
    return Refused("grouped glu: gate and up of one MMA decoder (not act-order)");
  if (auto valid = format::Validate(p.format); !valid)
    return Refused(std::format("grouped glu: {}", format::FormatErrorName(valid.error())));
  if (auto valid = format::Validate(p.up_format); !valid)
    return Refused(std::format("grouped glu: {}", format::FormatErrorName(valid.error())));
  if (!(p.format == p.up_format)) return Refused("grouped glu: the gate and up formats differ");
  static_assert(static_cast<std::uint8_t>(ir::GluKind::kRelu2) == 7U,
                "decode_nvfp4.cu LaunchNvfp4GroupedGlu checks a.glu == 7U for kRelu2");
  static_assert(static_cast<std::uint8_t>(ir::GluKind::kSwiGluSoftcap) == 5U,
                "templates.cuh Glu checks kind == 5 for kSwiGluSoftcap");
  const bool nvfp4_relu2 = (*id == DecoderId::kNvfp4Split || *id == DecoderId::kNvfp4Atoms) &&
                           p.glu == static_cast<std::uint8_t>(ir::GluKind::kRelu2);
  const bool bf16_relu2 =
      *id == DecoderId::kBf16Dense && p.glu == static_cast<std::uint8_t>(ir::GluKind::kRelu2);
  const bool fp8_relu2 =
      *id == DecoderId::kFp8ScaledSplit && p.glu == static_cast<std::uint8_t>(ir::GluKind::kRelu2);
  const bool ungated_relu2 = nvfp4_relu2 || bf16_relu2 || fp8_relu2;
  const bool glu_ok = [&] {
    if (ungated_relu2) return true;
    switch (static_cast<ir::GluKind>(p.glu)) {
      case ir::GluKind::kSwiGlu:
      case ir::GluKind::kGeGluErf:
      case ir::GluKind::kGeGluTanh:
        return true;
      case ir::GluKind::kSwiGluClamp:
        return std::isfinite(p.limit) && p.limit > 0.0f;
      case ir::GluKind::kSwiGluSoftcap:
        return std::isfinite(p.limit) && p.limit > 0.0f && std::isfinite(p.up_limit) &&
               p.up_limit > 0.0f;
      default:
        return false;
    }
  }();
  const std::uint64_t k = p.format.shape.ne[0];
  const std::uint64_t vec_max =
      std::max<std::uint64_t>(4U, GroupedVectorRows(*id, static_cast<std::uint32_t>(k)));
  const bool vector_rows =
      (p.by_rows || p.force_vector) && p.rows_hint >= 1 && p.rows_hint <= vec_max;
  const bool scaled_glu = p.gate_scale || (p.up_scale && !nvfp4_relu2);
  if (scaled_glu || p.stacked_gate_up) {
    if ((*id != DecoderId::kNvfp4Split && *id != DecoderId::kNvfp4Atoms) || vector_rows || k % 64 ||
        (!p.x_bf16 && (!Aligned(p.x, 16) || p.x_stride % 4)) ||
        (p.glu != static_cast<std::uint8_t>(ir::GluKind::kSwiGlu) &&
         p.glu != static_cast<std::uint8_t>(ir::GluKind::kSwiGluClamp)) ||
        (scaled_glu && (!p.gate_scale || !p.up_scale || !Aligned(p.gate_scale, alignof(float)))) ||
        (p.stacked_gate_up &&
         (p.first || p.outputs != p.format.shape.ne[1] / 2 || p.format.shape.ne[1] % 2)))
      return Refused("grouped glu: invalid NVFP4 stacked or scaled pipe");
  }
  if (!glu_ok || ((nvfp4_relu2 || bf16_relu2) && p.rows_hint < kGroupedGluMinRows) ||
      (!nvfp4_relu2 && !bf16_relu2 && !vector_rows && p.rows_hint < kGroupedGluMinRows) ||
      p.up_experts == nullptr || !Aligned(p.up_experts, alignof(Operand)) ||
      (p.up_scale != nullptr && !Aligned(p.up_scale, alignof(float))))
    return Refused(
        std::format("grouped glu: supported GLU (or NVFP4 Relu2) from {} rows (or 1-8 vector rows) "
                    "with an up table",
                    kGroupedGluMinRows));
  const std::uint64_t n = p.format.shape.ne[1];
  if (k % Row(*id).k_multiple != 0 || k >= kMaxK || n >= kMaxRows)
    return Refused(std::format("grouped glu: K {} must be a multiple of {} below 2^30", k,
                               Row(*id).k_multiple));
  if (p.experts == nullptr || !Aligned(p.experts, alignof(Operand)) || p.offsets == nullptr ||
      p.pair_rows == nullptr || p.experts_count == 0 || p.experts_count > kMaxGridY ||
      p.outputs == 0 || p.first > n || p.outputs > n - p.first || p.pairs > kMaxRows ||
      p.x_rows > kMaxRows || p.y_rows > kMaxRows ||
      ((p.tile_descs != nullptr) != (p.tile_count != nullptr)) ||
      (p.tile_descs != nullptr &&
       (p.tile_m == 0 || !Aligned(p.tile_descs, alignof(GroupedTileDesc)) ||
        !Aligned(p.tile_count, alignof(std::uint32_t)))))
    return Refused(
        std::format("grouped glu: {} experts (1 to 65535), outputs [{}, {}) of {}, "
                    "{} pairs",
                    p.experts_count, p.first, p.first + p.outputs, n, p.pairs));
  const bool bf16_in = p.x_bf16 != nullptr;
  const bool bf16_out = p.y_bf16 != nullptr;
  if (bf16_in || bf16_out) {
    const bool nvfp4_pipe = (*id == DecoderId::kNvfp4Split || *id == DecoderId::kNvfp4Atoms) &&
                            !vector_rows && k % 64 == 0;
    if (*id != DecoderId::kAffineSplit && !nvfp4_pipe && !bf16_relu2 && !(fp8_relu2 && !bf16_in))
      return Refused(
          "grouped glu: BF16 input/output requires affine.split, NVFP4 pipe or supported relu2");
    if (bf16_in) {
      if (p.x != nullptr || !Aligned(p.x_bf16, 16) || p.x_stride % 8 != 0 || p.x_stride < k)
        return Refused("grouped glu: BF16 input must be 16-byte aligned with x_stride % 8 == 0");
    } else if (p.x == nullptr || !Aligned(p.x, 16) || p.x_stride % 4 != 0 || p.x_stride < k) {
      return Refused("grouped glu: F32 input must be 16-byte aligned with x_stride % 4 == 0");
    }
    if (bf16_out) {
      if (p.y != nullptr || !Aligned(p.y_bf16, 4) || p.y_stride < p.outputs)
        return Refused("grouped glu: BF16 output must be 4-byte aligned with y_stride >= outputs");
    } else if (p.y == nullptr || p.y_stride < p.outputs) {
      return Refused("grouped glu: F32 output is null or short");
    }
  } else if (auto ok = CheckRows(p.x, 2, p.x_stride, k, p.y, p.y_stride, p.outputs); !ok) {
    return ok;
  }
  if (p.fp8_sorted_out) {
    const std::uint64_t need_sorted = Fp8SortedPayloadBytes(p.pairs, p.outputs);
    if (*id != DecoderId::kFp8ScaledSplit || !p.fp8_w8a8 || bf16_out || p.y == nullptr ||
        !Aligned(p.y, 16) || (p.outputs & 127U) != 0U || p.y_stride != p.outputs ||
        p.y_rows < p.pairs || need_sorted == 0U ||
        (p.y_rows * p.outputs * sizeof(float)) < need_sorted)
      return Refused("grouped glu: fp8_sorted_out requires packed Fp8ScaledSplit W8A8 output");
  }
  Args a;
  a.w.k = a.w2.k = static_cast<std::uint32_t>(k);
  a.w.rows = a.w2.rows = static_cast<std::uint32_t>(n);
  if (p.format.encoding == Encoding::kAffine) {
    a.w.group = a.w2.group = static_cast<std::uint16_t>(p.format.params.group);
    a.w.bits = a.w2.bits = p.format.params.bits;
    a.w.scale_type = a.w2.scale_type = static_cast<std::uint8_t>(p.format.params.scale);
    if (p.format.params.zero_point) {
      a.w.scale_type |= kAffineZeroPoint;
      a.w2.scale_type |= kAffineZeroPoint;
    }
    if (p.format.params.f16_activations) {
      a.w.scale_type |= kAffineF16Tiles;  // the launcher's tile element, as RunGrouped's
      a.w2.scale_type |= kAffineF16Tiles;
    }
    if (p.format.params.fractional_offset) {
      a.w.scale_type |= kAffineFractionalOffset;
      a.w2.scale_type |= kAffineFractionalOffset;
    }
    if (p.format.params.i8_inputs) {
      a.w.scale_type |= kAffineI8Inputs;
      a.w2.scale_type |= kAffineI8Inputs;
    }
    if (p.format.params.signed_codes) {
      a.w.scale_type |= kAffineSignedCodes;
      a.w2.scale_type |= kAffineSignedCodes;
    }
  }
  if (p.format.encoding == Encoding::kFp8Scaled) {
    a.w.scale_row_bytes = p.format.params.block_rows;
    a.w.pad = p.format.params.block_cols;
    a.w.rows_per_scale =
        static_cast<std::uint32_t>(p.format.stacked > 0 ? (n / p.format.stacked) : n);
    a.w2.scale_row_bytes = p.up_format.params.block_rows;
    a.w2.pad = p.up_format.params.block_cols;
    a.w2.rows_per_scale =
        static_cast<std::uint32_t>(p.up_format.stacked > 0 ? (n / p.up_format.stacked) : n);
  }
  a.experts = p.experts;
  a.experts2 = p.up_experts;
  a.first = a.first2 = static_cast<std::uint32_t>(p.first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.x = p.x;
  a.x_bf16 = p.x_bf16;
  a.x_stride = p.x_stride;
  a.y = p.y;
  a.y_bf16 = p.y_bf16;
  a.y_stride = p.y_stride;
  a.offsets = p.offsets;
  a.pair_rows = p.pair_rows;
  a.pair_out = p.pair_out;
  a.tile_descs = p.tile_descs;
  a.tile_count = p.tile_count;
  a.tile_m = p.tile_m;
  a.experts_count = static_cast<std::uint32_t>(p.experts_count);
  a.pairs = static_cast<std::uint32_t>(p.pairs);
  a.x_rows = static_cast<std::uint32_t>(p.x_rows);
  a.y_rows = static_cast<std::uint32_t>(p.y_rows);
  a.tile_rows = vector_rows ? 16 : 64;
  a.rows = vector_rows ? static_cast<std::uint32_t>(p.rows_hint) : 0U;
  a.grouped_vector = p.force_vector;
  a.fp8_w8a8 = p.fp8_w8a8;
  a.fp8_sorted_out = p.fp8_sorted_out;
  a.glu = p.glu;
  a.limit = p.limit;
  a.up_limit = p.up_limit;
  a.up_scale = p.up_scale;
  a.gate_scale = p.gate_scale;
  if (p.stacked_gate_up) a.first2 = a.outputs;
  if (*id == DecoderId::kFp8ScaledSplit && p.fp8_w8a8 &&
      (fp8_relu2 || (!p.format.params.tensor_scale && !p.up_format.params.tensor_scale)) &&
      a.tile_rows == 64 && a.rows == 0) {
    const std::uint64_t need = Fp8GroupedW8A8ScratchBytes(p.x_rows, k);
    const void* y_span = bf16_out ? p.y_bf16 : static_cast<const void*>(p.y);
    const std::uint64_t y_span_bytes =
        RowSpanBytes(p.y_rows, p.y_stride, p.outputs, bf16_out ? 2U : 4U);
    if (need != 0 && p.scratch != nullptr && p.scratch_bytes >= need && Aligned(p.scratch, 16) &&
        Apart(p.scratch, need, p.x, RowSpanBytes(p.x_rows, p.x_stride, k, 4U)) &&
        Apart(p.scratch, need, y_span, y_span_bytes) &&
        Apart(p.scratch, need, p.experts, p.experts_count * sizeof(Operand)) &&
        Apart(p.scratch, need, p.up_experts, p.experts_count * sizeof(Operand)) &&
        Apart(p.scratch, need, p.offsets, (p.experts_count + 1) * sizeof(std::int32_t)) &&
        Apart(p.scratch, need, p.pair_rows, p.pairs * sizeof(std::int32_t)) &&
        (p.pair_out == nullptr ||
         Apart(p.scratch, need, p.pair_out, p.pairs * sizeof(std::int32_t))) &&
        (p.tile_descs == nullptr ||
         (Apart(p.scratch, need, p.tile_descs,
                MaxGroupedTiles(p.pairs, p.experts_count, p.tile_m) * sizeof(GroupedTileDesc)) &&
          Apart(p.scratch, need, p.tile_count, sizeof(std::uint32_t))))) {
      a.prepared = p.scratch;
      a.prepared_bytes = p.scratch_bytes;
    }
  }
  if (*id == DecoderId::kAffineSplit && !bf16_in && a.tile_rows == 64 && a.rows == 0 &&
      a.glu == 0 && AffineGroupedPipeFits(a.w) && AffineGroupedPipeFits(a.w2) &&
      a.w2.bits == a.w.bits && p.x_rows > 0 && p.x != nullptr && Aligned(p.x, 16) &&
      (p.x_stride % 4U) == 0U && p.x_stride >= k) {
    const std::uint64_t x_bf16_bytes = p.x_rows * k * 2U;
    const void* y_span = bf16_out ? p.y_bf16 : static_cast<const void*>(p.y);
    const std::uint64_t y_span_bytes =
        RowSpanBytes(p.y_rows, p.y_stride, p.outputs, bf16_out ? 2U : 4U);
    if (p.scratch != nullptr && p.scratch_bytes >= x_bf16_bytes && Aligned(p.scratch, 16) &&
        Apart(p.scratch, x_bf16_bytes, p.x, RowSpanBytes(p.x_rows, p.x_stride, k, 4U)) &&
        Apart(p.scratch, x_bf16_bytes, y_span, y_span_bytes) &&
        Apart(p.scratch, x_bf16_bytes, p.experts, p.experts_count * sizeof(Operand)) &&
        Apart(p.scratch, x_bf16_bytes, p.up_experts, p.experts_count * sizeof(Operand)) &&
        Apart(p.scratch, x_bf16_bytes, p.offsets, (p.experts_count + 1) * sizeof(std::int32_t)) &&
        Apart(p.scratch, x_bf16_bytes, p.pair_rows, p.pairs * sizeof(std::int32_t)) &&
        (p.pair_out == nullptr ||
         Apart(p.scratch, x_bf16_bytes, p.pair_out, p.pairs * sizeof(std::int32_t))) &&
        (p.tile_descs == nullptr ||
         (Apart(p.scratch, x_bf16_bytes, p.tile_descs,
                MaxGroupedTiles(p.pairs, p.experts_count, p.tile_m) * sizeof(GroupedTileDesc)) &&
          Apart(p.scratch, x_bf16_bytes, p.tile_count, sizeof(std::uint32_t))))) {
      if (auto ok = LaunchConvertInput({.x = p.x,
                                        .rows = static_cast<std::uint32_t>(p.x_rows),
                                        .x_stride = p.x_stride,
                                        .k = static_cast<std::uint32_t>(k),
                                        .order = nullptr,
                                        .out = p.scratch,
                                        .f16 = false},
                                       stream);
          !ok) {
        return ok;
      }
      a.x = nullptr;
      a.x_bf16 = p.scratch;
      a.x_stride = k;
    }
  }
  const auto launch = LauncherFor(*id, Template::kGroupedGlu);
  if (launch == nullptr) return Refused("grouped glu: the decoder has no GLU pipe");
  return launch(a, stream);
}

Status RunGroupedCombine(const GroupedProduct& p, Stream stream) {
  const auto id = DecoderOf(p.format);
  const bool is_affine = id && *id == DecoderId::kAffineSplit;
  const bool is_fp8 = id && *id == DecoderId::kFp8ScaledSplit && p.fp8_w8a8;
  if (!is_affine && !is_fp8)
    return Refused("grouped combine: requires affine.split or fp8_scaled.split w8a8 weights");
  if (auto valid = format::Validate(p.format); !valid)
    return Refused(std::format("grouped combine: {}", format::FormatErrorName(valid.error())));
  const std::uint64_t k = p.format.shape.ne[0];
  const std::uint64_t n = p.format.shape.ne[1];
  if (k % Row(*id).k_multiple != 0 || k >= kMaxK || n >= kMaxRows)
    return Refused(std::format("grouped combine: K {} must be a multiple of {} below 2^30", k,
                               Row(*id).k_multiple));
  if (p.rows_hint < kGroupedGluMinRows || p.experts == nullptr ||
      !Aligned(p.experts, alignof(Operand)) || p.offsets == nullptr || p.pair_rows == nullptr ||
      p.experts_count == 0 || p.experts_count > kMaxGridY || p.outputs == 0 || p.first > n ||
      p.outputs > n - p.first || p.pairs > kMaxRows || p.x_rows > kMaxRows || p.y_rows == 0 ||
      p.y_rows > kMaxRows || p.combine_used == 0 || p.combine_used > kMaxRows ||
      p.pairs != p.y_rows * p.combine_used || p.combine_weights == nullptr ||
      !Aligned(p.combine_weights, alignof(float)) ||
      (p.combine_shared_gate != nullptr && p.combine_shared == nullptr) ||
      (p.combine_shared != nullptr && !Aligned(p.combine_shared, alignof(float))) ||
      (p.combine_shared_gate != nullptr && !Aligned(p.combine_shared_gate, alignof(float))) ||
      ((p.tile_descs != nullptr) != (p.tile_count != nullptr)) ||
      (p.tile_descs != nullptr &&
       (p.tile_m == 0 || !Aligned(p.tile_descs, alignof(GroupedTileDesc)) ||
        !Aligned(p.tile_count, alignof(std::uint32_t)))))
    return Refused("grouped combine: invalid geometry, route buffers or combine inputs");
  const bool bf16_in = p.x_bf16 != nullptr;
  if (bf16_in) {
    if (!is_affine || p.x != nullptr || !Aligned(p.x_bf16, 16) || p.x_stride % 8 != 0 ||
        p.x_stride < k)
      return Refused("grouped combine: BF16 input must be 16-byte aligned with x_stride % 8 == 0");
  } else if (p.x == nullptr || !Aligned(p.x, 16) || p.x_stride % 4 != 0 || p.x_stride < k) {
    return Refused("grouped combine: F32 input must be 16-byte aligned with x_stride % 4 == 0");
  }
  if (p.fp8_sorted_in) {
    const std::uint64_t need_sorted = Fp8SortedPayloadBytes(p.pairs, k);
    if (!is_fp8 || bf16_in || p.x == nullptr || !Aligned(p.x, 16) || (k & 127U) != 0U ||
        p.x_stride != k || p.x_rows < p.pairs || need_sorted == 0U ||
        (p.x_rows * k * sizeof(float)) < need_sorted)
      return Refused(
          "grouped combine: fp8_sorted_in requires packed Fp8ScaledSplit W8A8 sorted payload");
  }
  if (p.y == nullptr || p.y_bf16 != nullptr || !Aligned(p.y, alignof(float)) ||
      p.y_stride != p.outputs)
    return Refused("grouped combine: F32 output must be packed and 4-byte aligned");
  Args a;
  a.w.k = static_cast<std::uint32_t>(k);
  a.w.rows = static_cast<std::uint32_t>(n);
  if (is_affine) {
    a.w.group = static_cast<std::uint16_t>(p.format.params.group);
    a.w.bits = p.format.params.bits;
    a.w.scale_type = static_cast<std::uint8_t>(p.format.params.scale);
    if (p.format.params.zero_point) a.w.scale_type |= kAffineZeroPoint;
    if (p.format.params.f16_activations) a.w.scale_type |= kAffineF16Tiles;
    if (p.format.params.fractional_offset) a.w.scale_type |= kAffineFractionalOffset;
    if (p.format.params.i8_inputs) a.w.scale_type |= kAffineI8Inputs;
    if (p.format.params.signed_codes) a.w.scale_type |= kAffineSignedCodes;
  } else {
    a.w.scale_row_bytes = p.format.params.block_rows;
    a.w.pad = p.format.params.block_cols;
    a.w.rows_per_scale =
        static_cast<std::uint32_t>(p.format.stacked > 0 ? (n / p.format.stacked) : n);
  }
  a.experts = p.experts;
  a.first = static_cast<std::uint32_t>(p.first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.x = p.x;
  a.x_bf16 = p.x_bf16;
  a.x_stride = p.x_stride;
  a.y = p.y;
  a.y_stride = p.y_stride;
  a.offsets = p.offsets;
  a.pair_rows = p.pair_rows;
  a.pair_out = p.pair_out;
  a.tile_descs = p.tile_descs;
  a.tile_count = p.tile_count;
  a.tile_m = p.tile_m;
  a.experts_count = static_cast<std::uint32_t>(p.experts_count);
  a.pairs = static_cast<std::uint32_t>(p.pairs);
  a.x_rows = static_cast<std::uint32_t>(p.x_rows);
  a.y_rows = static_cast<std::uint32_t>(p.y_rows);
  a.tile_rows = 64;
  a.rows = 0;
  a.fp8_w8a8 = p.fp8_w8a8;
  a.fp8_sorted_in = p.fp8_sorted_in;
  a.combine_weights = p.combine_weights;
  a.combine_shared = p.combine_shared;
  a.combine_shared_gate = p.combine_shared_gate;
  a.combine_used = static_cast<std::uint32_t>(p.combine_used);
  if (is_fp8 && !p.fp8_sorted_in && !p.format.params.tensor_scale) {
    const std::uint64_t need = Fp8GroupedW8A8ScratchBytes(p.x_rows, k);
    const std::uint64_t y_span_bytes = RowSpanBytes(p.y_rows, p.y_stride, p.outputs, 4U);
    if (need != 0 && p.scratch != nullptr && p.scratch_bytes >= need && Aligned(p.scratch, 16) &&
        Apart(p.scratch, need, p.x, RowSpanBytes(p.x_rows, p.x_stride, k, 4U)) &&
        Apart(p.scratch, need, p.y, y_span_bytes) &&
        Apart(p.scratch, need, p.experts, p.experts_count * sizeof(Operand)) &&
        Apart(p.scratch, need, p.offsets, (p.experts_count + 1) * sizeof(std::int32_t)) &&
        Apart(p.scratch, need, p.pair_rows, p.pairs * sizeof(std::int32_t)) &&
        (p.pair_out == nullptr ||
         Apart(p.scratch, need, p.pair_out, p.pairs * sizeof(std::int32_t))) &&
        Apart(p.scratch, need, p.combine_weights, p.pairs * sizeof(float)) &&
        (p.combine_shared == nullptr || Apart(p.scratch, need, p.combine_shared, y_span_bytes)) &&
        (p.combine_shared_gate == nullptr ||
         Apart(p.scratch, need, p.combine_shared_gate, p.y_rows * sizeof(float))) &&
        (p.tile_descs == nullptr ||
         (Apart(p.scratch, need, p.tile_descs,
                MaxGroupedTiles(p.pairs, p.experts_count, p.tile_m) * sizeof(GroupedTileDesc)) &&
          Apart(p.scratch, need, p.tile_count, sizeof(std::uint32_t))))) {
      a.prepared = p.scratch;
      a.prepared_bytes = p.scratch_bytes;
    }
  }
  if (is_affine && !bf16_in && AffineGroupedPipeFits(a.w) && p.x_rows > 0 && p.x != nullptr &&
      Aligned(p.x, 16) && (p.x_stride % 4U) == 0U && p.x_stride >= k) {
    const std::uint64_t x_bf16_bytes = p.x_rows * k * 2U;
    const std::uint64_t y_span_bytes = RowSpanBytes(p.y_rows, p.y_stride, p.outputs, 4U);
    if (p.scratch != nullptr && p.scratch_bytes >= x_bf16_bytes && Aligned(p.scratch, 16) &&
        Apart(p.scratch, x_bf16_bytes, p.x, RowSpanBytes(p.x_rows, p.x_stride, k, 4U)) &&
        Apart(p.scratch, x_bf16_bytes, p.y, y_span_bytes) &&
        Apart(p.scratch, x_bf16_bytes, p.experts, p.experts_count * sizeof(Operand)) &&
        Apart(p.scratch, x_bf16_bytes, p.offsets, (p.experts_count + 1) * sizeof(std::int32_t)) &&
        Apart(p.scratch, x_bf16_bytes, p.pair_rows, p.pairs * sizeof(std::int32_t)) &&
        (p.pair_out == nullptr ||
         Apart(p.scratch, x_bf16_bytes, p.pair_out, p.pairs * sizeof(std::int32_t))) &&
        Apart(p.scratch, x_bf16_bytes, p.combine_weights, p.pairs * sizeof(float)) &&
        (p.combine_shared == nullptr ||
         Apart(p.scratch, x_bf16_bytes, p.combine_shared, y_span_bytes)) &&
        (p.combine_shared_gate == nullptr ||
         Apart(p.scratch, x_bf16_bytes, p.combine_shared_gate, p.y_rows * sizeof(float))) &&
        (p.tile_descs == nullptr ||
         (Apart(p.scratch, x_bf16_bytes, p.tile_descs,
                MaxGroupedTiles(p.pairs, p.experts_count, p.tile_m) * sizeof(GroupedTileDesc)) &&
          Apart(p.scratch, x_bf16_bytes, p.tile_count, sizeof(std::uint32_t))))) {
      if (auto ok = LaunchConvertInput({.x = p.x,
                                        .rows = static_cast<std::uint32_t>(p.x_rows),
                                        .x_stride = p.x_stride,
                                        .k = static_cast<std::uint32_t>(k),
                                        .order = nullptr,
                                        .out = p.scratch,
                                        .f16 = false},
                                       stream);
          !ok) {
        return ok;
      }
      a.x = nullptr;
      a.x_bf16 = p.scratch;
      a.x_stride = k;
    }
  }
  const auto launch = LauncherFor(*id, Template::kGroupedCombine);
  if (launch == nullptr) return Refused("grouped combine: the decoder has no combine pipe");
  return launch(a, stream);
}

Status RunRows(const RowsGather& g, Stream stream) {
  const auto op = OperandOf(g.weight);
  if (!op) {
    return std::unexpected(op.error());
  }
  if (g.ids == nullptr || g.out == nullptr || g.count == 0 || g.count >= kMaxRows ||
      (g.count > 1 && g.out_stride < op->k)) {
    return Refused(std::format("rows: {} ids into rows of {} at a stride of {}", g.count, op->k,
                               g.out_stride));
  }
  Args a;
  a.w = *op;
  a.ids = g.ids;
  a.rows = static_cast<std::uint32_t>(g.count);
  a.y = g.out;
  a.y_stride = g.out_stride;
  a.bad = g.bad;
  const auto decoded = DecoderOf(g.weight.format);
  if (!decoded) return Refused("rows: unsupported decoder");
  const Launcher launch = LauncherFor(*decoded, Template::kRows);
  if (launch == nullptr) {
    return Refused(
        std::format("rows: decoder {} does not support row gather", DecoderName(*decoded)));
  }
  return launch(a, stream);
}

}  // namespace llmp::kernels::decode
