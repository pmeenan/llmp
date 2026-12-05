// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/format_coverage.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/check.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/op.h"

namespace llmp::execution {
namespace {

using format::Encoding;
using format::Layout;
using format::TensorFormat;

std::string_view RungName(Rung rung) {
  switch (rung) {
    case Rung::kNative:
      return "Native";
    case Rung::kOnChipDecode:
      return "OnChipDecode";
    case Rung::kBf16Decode:
      return "Bf16Decode";
    case Rung::kPrimitive:
      return "Primitive";
  }
  return "Unknown";
}

void QueryWeightRow(const Registry& registry, std::uint32_t arch, std::uint32_t features,
                    const TensorFormat& fmt, FormatCoverageRow& row) {
  row.role = CoverageRole::kWeight;
  row.format = fmt;

  const auto query_for_rows = [&](std::uint64_t rows) -> std::pair<std::string, Rung> {
    CapabilityQuery q;
    q.op = ir::Primitive(ir::Op::kMatMul);
    q.rows = rows;
    q.k = 256;
    q.n = 256;
    q.arch = arch;
    q.features = features;
    q.row_invariant = false;
    q.capturable = false;

    const auto input_enc =
        (fmt.encoding == *format::EncodingByName("exl3_trellis")) ? Encoding::kF16 : Encoding::kF32;
    const std::array operands = {
        OperandFormat{.operand = 0,
                      .stacked = fmt.stacked,
                      .encoding = fmt.encoding,
                      .layout = fmt.layout,
                      .params = fmt.params,
                      .ne = {256, 256, 1, 1}},
        OperandFormat{
            .operand = 1, .encoding = input_enc, .layout = Layout::kDense, .ne = {256, rows, 1, 1}},
        OperandFormat{.operand = kOutputOperand,
                      .encoding = Encoding::kF32,
                      .layout = Layout::kDense,
                      .ne = {256, rows, 1, 1}},
    };
    q.operands = operands;

    const auto best = BestCandidate(registry, q);
    if (!best) return {"", Rung::kNative};
    const auto& impl = registry.at(*best);
    return {impl.name, impl.capability ? impl.capability->rung : Rung::kNative};
  };

  const auto [d_impl, d_rung] = query_for_rows(1);
  row.decode_impl = d_impl;
  row.decode_rung = d_rung;

  const auto [p_impl, p_rung] = query_for_rows(64);
  row.prefill_impl = p_impl;
  row.prefill_rung = p_rung;
}

void QueryStateRow(const Registry& registry, std::uint32_t arch, std::uint32_t features,
                   const TensorFormat& fmt, FormatCoverageRow& row) {
  row.role = CoverageRole::kState;
  row.format = fmt;

  {
    const ir::AttnParams attn_params{.scale = 1.0f, .accumulate = ir::Accumulate::kF32};
    const auto params_bytes = std::as_bytes(std::span(&attn_params, 1));

    CapabilityQuery q;
    q.op = ir::Primitive(ir::Op::kAttention);
    q.rows = 1;
    q.k = 128;
    q.n = 128;
    q.arch = arch;
    q.features = features;
    q.row_invariant = false;
    q.capturable = false;
    q.params = params_bytes;

    std::vector<TunedShape> tuned;
    for (std::size_t i : registry.Capable(ir::Primitive(ir::Op::kAttention))) {
      tuned.push_back({.implementation = registry.at(i).name,
                       .rows = 1,
                       .k = 128,
                       .n = 128,
                       .output_encoding = Encoding::kF32,
                       .all_rows = true});
    }
    q.tuned = tuned;

    const Encoding mask_enc = (fmt.encoding == Encoding::kF32) ? Encoding::kF32 : Encoding::kF16;

    const OperandMemory q_mem{.nb = {4, 512, 512, 512}, .root_alignment = 16};
    const auto& enc_info = format::Info(fmt.encoding);
    const std::uint64_t block_elems = enc_info.block_elements > 0 ? enc_info.block_elements : 1;
    const std::uint64_t kv_elem_bytes = format::BlockBytes(fmt.encoding).value_or(4);
    const std::uint64_t kv_stride1 = (128 / block_elems) * kv_elem_bytes;
    const OperandMemory kv_mem{
        .nb = {kv_elem_bytes, kv_stride1, kv_stride1 * 256, kv_stride1 * 256},
        .root_alignment = 16};
    const OperandMemory mask_mem{.nb = {2, 512, 512, 512}, .root_alignment = 16};
    const OperandMemory out_mem{.nb = {4, 512, 512, 512}, .root_alignment = 16};

    const std::array operands = {
        OperandFormat{.operand = 0,
                      .encoding = Encoding::kF32,
                      .layout = Layout::kDense,
                      .ne = {128, 1, 1, 1},
                      .memory = q_mem},
        OperandFormat{.operand = 1,
                      .encoding = fmt.encoding,
                      .layout = fmt.layout,
                      .params = fmt.params,
                      .ne = {128, 256, 1, 1},
                      .memory = kv_mem},
        OperandFormat{.operand = 2,
                      .encoding = fmt.encoding,
                      .layout = fmt.layout,
                      .params = fmt.params,
                      .ne = {128, 256, 1, 1},
                      .memory = kv_mem},
        OperandFormat{.operand = 3,
                      .encoding = mask_enc,
                      .layout = Layout::kDense,
                      .ne = {256, 1, 1, 1},
                      .memory = mask_mem},
        OperandFormat{.operand = kOutputOperand,
                      .encoding = Encoding::kF32,
                      .layout = Layout::kDense,
                      .ne = {128, 1, 1, 1},
                      .memory = out_mem},
    };
    q.operands = operands;

    const auto best = BestCandidate(registry, q);
    if (best) {
      const auto& impl = registry.at(*best);
      row.decode_impl = impl.name;
      row.decode_rung = impl.capability ? impl.capability->rung : Rung::kNative;
    } else {
      row.decode_impl = "";
      row.decode_rung = Rung::kNative;
    }
  }

  // Prefill: Op::kCacheStore (k = 1024, rows = 64)
  {
    CapabilityQuery q;
    q.op = ir::Primitive(ir::Op::kCacheStore);
    q.rows = 64;
    q.k = 1024;
    q.n = 0;
    q.arch = arch;
    q.features = features;
    q.row_invariant = true;
    q.capturable = false;

    const std::array operands = {
        OperandFormat{.operand = 0,
                      .encoding = fmt.encoding,
                      .layout = fmt.layout,
                      .params = fmt.params,
                      .ne = {1024, 64, 1, 1}},
        OperandFormat{.operand = 1,
                      .encoding = Encoding::kF32,
                      .layout = Layout::kDense,
                      .ne = {1024, 64, 1, 1}},
        OperandFormat{.operand = 2,
                      .encoding = Encoding::kI32,
                      .layout = Layout::kDense,
                      .ne = {64, 1, 1, 1}},
    };
    q.operands = operands;

    const auto best = BestCandidate(registry, q);
    if (best) {
      const auto& impl = registry.at(*best);
      row.prefill_impl = impl.name;
      row.prefill_rung = impl.capability ? impl.capability->rung : Rung::kNative;
    } else {
      row.prefill_impl = "";
      row.prefill_rung = Rung::kNative;
    }
  }
}

}  // namespace

std::vector<FormatCoverageRow> FormatCoverage(const Registry& registry, std::uint32_t arch,
                                              std::uint32_t features) {
  if (features == 0U && arch != 0U) features = FeaturesForArch(arch);
  const auto shape2d_opt = format::ShapeOf(std::array<std::uint64_t, 2>{256, 256});
  const auto block_layout_opt = format::LayoutByName("ggml_blocks");
  const auto nvfp4_block_layout_opt = format::LayoutByName("ggml_nvfp4_blocks");
  const auto trellis_enc_opt = format::EncodingByName("exl3_trellis");
  const auto trellis_layout_opt = format::LayoutByName("exl3_tiles");
  if (!shape2d_opt || !block_layout_opt || !nvfp4_block_layout_opt || !trellis_enc_opt ||
      !trellis_layout_opt) {
    return {};
  }
  const auto shape2d = *shape2d_opt;
  const auto block_layout = *block_layout_opt;
  const auto nvfp4_block_layout = *nvfp4_block_layout_opt;
  const auto trellis_enc = *trellis_enc_opt;
  const auto trellis_layout = *trellis_layout_opt;

  std::vector<FormatCoverageRow> rows;
  rows.reserve(89);

  // 1. 3 dense floats (F32, F16, BF16 in Layout::kDense)
  for (const auto enc : {Encoding::kF32, Encoding::kF16, Encoding::kBF16}) {
    FormatCoverageRow row;
    TensorFormat fmt{.encoding = enc, .layout = Layout::kDense, .shape = shape2d};
    QueryWeightRow(registry, arch, features, fmt, row);
    rows.push_back(std::move(row));
  }

  // 2. 26 GGML block weight encodings in Layout::kGgmlBlocks
  for (std::uint32_t i = 0; i <= static_cast<std::uint32_t>(Encoding::kFp8Scaled); ++i) {
    const auto enc = static_cast<Encoding>(i);
    const auto& info = format::Info(enc);
    if (format::BlockStructOf(enc).has_value() && info.quantized && enc != Encoding::kNvfp4) {
      FormatCoverageRow row;
      TensorFormat fmt{.encoding = enc, .layout = block_layout, .shape = shape2d};
      QueryWeightRow(registry, arch, features, fmt, row);
      rows.push_back(std::move(row));
    }
  }

  // 3. 4 NVFP4 layouts (kSplit, kScaleAtoms, kRowInterleaved, nvfp4_block_layout)
  for (const auto lay :
       {Layout::kSplit, Layout::kScaleAtoms, Layout::kRowInterleaved, nvfp4_block_layout}) {
    FormatCoverageRow row;
    TensorFormat fmt{.encoding = Encoding::kNvfp4, .layout = lay, .shape = shape2d};
    QueryWeightRow(registry, arch, features, fmt, row);
    rows.push_back(std::move(row));
  }

  // 4. 2 MXFP8 layouts (kSplit, kScaleAtoms)
  for (const auto lay : {Layout::kSplit, Layout::kScaleAtoms}) {
    FormatCoverageRow row;
    TensorFormat fmt{.encoding = Encoding::kMxfp8, .layout = lay, .shape = shape2d};
    QueryWeightRow(registry, arch, features, fmt, row);
    rows.push_back(std::move(row));
  }

  // 5. 2 MXFP4 layouts (kSplit, kScaleAtoms)
  for (const auto lay : {Layout::kSplit, Layout::kScaleAtoms}) {
    FormatCoverageRow row;
    TensorFormat fmt{.encoding = Encoding::kMxfp4, .layout = lay, .shape = shape2d};
    QueryWeightRow(registry, arch, features, fmt, row);
    rows.push_back(std::move(row));
  }

  // 6. 1 FP8 scaled layout (kSplit, 128x128 block)
  {
    FormatCoverageRow row;
    TensorFormat fmt{.encoding = Encoding::kFp8Scaled,
                     .params = {.block_rows = 128, .block_cols = 128},
                     .layout = Layout::kSplit,
                     .shape = shape2d};
    QueryWeightRow(registry, arch, features, fmt, row);
    rows.push_back(std::move(row));
  }

  // 7. 36 Affine split variations
  for (const auto bits : {std::uint8_t{4}, std::uint8_t{8}}) {
    for (const std::uint32_t grp : {32U, 64U, 128U}) {
      for (const auto scale :
           {format::AffineScale::kBF16, format::AffineScale::kF16, format::AffineScale::kF32}) {
        for (const bool zp : {false, true}) {
          FormatCoverageRow row;
          TensorFormat fmt{.encoding = Encoding::kAffine,
                           .params = {.bits = bits, .group = grp, .scale = scale, .zero_point = zp},
                           .layout = Layout::kSplit,
                           .shape = shape2d};
          QueryWeightRow(registry, arch, features, fmt, row);
          rows.push_back(std::move(row));
        }
      }
    }
  }

  // 7b. Act-order affine (kPermutedSplit, D-133): GPTQ's 4-bit, group 128, F16 scales, zero points
  {
    FormatCoverageRow row;
    TensorFormat fmt{
        .encoding = Encoding::kAffine,
        .params = {.bits = 4, .group = 128, .scale = format::AffineScale::kF16, .zero_point = true},
        .layout = Layout::kPermutedSplit,
        .shape = shape2d};
    QueryWeightRow(registry, arch, features, fmt, row);
    rows.push_back(std::move(row));
  }

  // 8. 24 EXL3 trellis variations
  for (const auto cb :
       {format::Codebook::k3Inst, format::Codebook::kMcg, format::Codebook::kMul1}) {
    for (std::uint8_t bits = 1; bits <= 8; ++bits) {
      FormatCoverageRow row;
      TensorFormat fmt{.encoding = trellis_enc,
                       .params = {.k_bits = bits, .codebook = cb},
                       .layout = trellis_layout,
                       .shape = shape2d};
      QueryWeightRow(registry, arch, features, fmt, row);
      rows.push_back(std::move(row));
    }
  }

  // 9. 6 KV state encodings
  const auto state_shape_opt = format::ShapeOf(std::array<std::uint64_t, 2>{128, 128});
  if (!state_shape_opt) return rows;
  const auto state_shape = *state_shape_opt;
  const std::array state_formats = {
      TensorFormat{.encoding = Encoding::kF32, .layout = Layout::kDense, .shape = state_shape},
      TensorFormat{.encoding = Encoding::kF16, .layout = Layout::kDense, .shape = state_shape},
      TensorFormat{.encoding = Encoding::kBF16, .layout = Layout::kDense, .shape = state_shape},
      TensorFormat{.encoding = Encoding::kQ8_0, .layout = block_layout, .shape = state_shape},
      TensorFormat{.encoding = Encoding::kQ4_0, .layout = block_layout, .shape = state_shape},
      TensorFormat{.encoding = Encoding::kMxfp8, .layout = Layout::kSplit, .shape = state_shape},
  };
  for (const auto& fmt : state_formats) {
    FormatCoverageRow row;
    QueryStateRow(registry, arch, features, fmt, row);
    rows.push_back(std::move(row));
  }

  return rows;
}

std::string FormatCoverageText(const Registry& registry, std::uint32_t arch,
                               std::uint32_t features) {
  const auto rows = FormatCoverage(registry, arch, features);
  std::ostringstream oss;
  oss << "# Format Coverage Matrix\n\n";
  oss << "| Role | Format | Layout | Notes | Decode (rows=1) | Prefill (rows=64) |\n";
  oss << "| --- | --- | --- | --- | --- | --- |\n";
  for (const auto& r : rows) {
    const std::string role_str = (r.role == CoverageRole::kWeight) ? "weight" : "state";
    std::string enc_upper = std::string(format::Info(r.format.encoding).name);
    for (char& c : enc_upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));

    const std::string lay_str = std::string(format::Info(r.format.layout).name);
    std::string details = "-";
    const auto trellis_enc = format::EncodingByName("exl3_trellis");
    if (r.format.encoding == Encoding::kAffine) {
      details =
          std::format("bits={} grp={} scale={} zp={}", r.format.params.bits, r.format.params.group,
                      static_cast<int>(r.format.params.scale), r.format.params.zero_point);
    } else if (trellis_enc && r.format.encoding == *trellis_enc) {
      details = std::format("bits={}{} cb={}", r.format.params.k_bits,
                            r.format.params.half_bit ? ".5" : "",
                            static_cast<int>(r.format.params.codebook));
    } else if (r.format.encoding == Encoding::kFp8Scaled) {
      details = std::format("{}x{}", r.format.params.block_rows, r.format.params.block_cols);
    }
    const std::string d_col = r.decode_impl.empty()
                                  ? "(none)"
                                  : std::format("{} ({})", r.decode_impl, RungName(r.decode_rung));
    const std::string p_col =
        r.prefill_impl.empty() ? "(none)"
                               : std::format("{} ({})", r.prefill_impl, RungName(r.prefill_rung));

    oss << std::format("| {} | {} | {} | {} | {} | {} |\n", role_str, enc_upper, lay_str, details,
                       d_col, p_col);
  }
  return oss.str();
}

}  // namespace llmp::execution
