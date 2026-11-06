// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// conv.dynamic: DFlash2's two-sided dynamic grouped convolution over a draft
// block's rows (vLLM's qwen3_dflash2.py DFlashGroupedConv, llama.cpp's
// dflash.cpp build_dflash2_conv), shared by every component that wraps a
// sublayer in it (attention.dense's and ffn.glu's `conv_taps` option).
//
// The sublayer's normed input x gives the coefficients: d = proj · x, F32
// [2 · taps · groups, rows] (side-major, then tap, then group; groups = width
// / group, a group of `group` consecutive channels). Side s of a value v at a
// row r of its segment, at block position j (its row within the segment):
//
//   side_s(v)[r, c] = Σ_{t < taps, t <= j} (base[s][t][c] + d[r][s][t][c / group]) · v[r - t, c]
//
// side 0 is the sublayer's input (x itself), side 1 its output (after its
// output product, before the residual add); `base` is F32 [width, taps, 2]
// (ne order: channel, tap, side). Each segment is one block (a block
// drafter's anchor and mask rows), so a tap never reads the row before a
// segment's first.

#ifndef LLMP_COMPONENTS_DYNAMIC_CONV_H_
#define LLMP_COMPONENTS_DYNAMIC_CONV_H_

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "components/component.h"
#include "components/step.h"
#include "ir/builder.h"

namespace llmp::components::defs {

struct DynamicConv {
  std::uint64_t width = 0;
  std::uint32_t taps = 0;   // 0: none
  std::uint32_t group = 0;  // channels a group
  [[nodiscard]] bool enabled() const { return taps != 0; }
  [[nodiscard]] std::uint64_t groups() const { return group == 0 ? 0 : width / group; }
  [[nodiscard]] std::uint64_t coefficients() const { return 2ULL * taps * groups(); }
};

// The instance's convolution (`conv_taps`, `conv_group`), and why it is not
// a valid one (a group that does not divide the width).
DynamicConv DynamicConvOf(const Instance& in);
std::expected<void, std::string> CheckDynamicConv(const DynamicConv& conv);

// d = proj · x (proj F32 or encoded [width, coefficients]).
ir::TensorId EmitDynamicConvCoefficients(ir::Builder& b, ir::TensorId proj, ir::TensorId x);
// side_s(v) of a step's rows, F32 [width, rows].
ir::TensorId EmitDynamicConvSide(ir::Builder& b, std::span<const SegmentRows> segments,
                                 const DynamicConv& conv, ir::TensorId v, ir::TensorId d,
                                 ir::TensorId base, std::uint32_t side);

// The scalar reference: d and side_s over `segments` (each value row-major
// [rows][width]; proj and base as decoded, ne order).
std::vector<double> DynamicConvCoefficients(const DynamicConv& conv, std::span<const float> proj,
                                            std::span<const double> x);
std::vector<double> DynamicConvSide(const DynamicConv& conv, std::span<const RefSegment> segments,
                                    std::span<const double> v, std::span<const double> d,
                                    std::span<const float> base, std::uint32_t side);

}  // namespace llmp::components::defs

#endif  // LLMP_COMPONENTS_DYNAMIC_CONV_H_
