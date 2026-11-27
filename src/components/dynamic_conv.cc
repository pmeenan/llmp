// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "components/dynamic_conv.h"

#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <string>
#include <vector>

#include "components/defs.h"
#include "ir/op.h"

namespace llmp::components::defs {

DynamicConv DynamicConvOf(const Instance& in) {
  return {.width = in.stage.width,
          .taps = static_cast<std::uint32_t>(in.params.Int("conv_taps")),
          .group = static_cast<std::uint32_t>(in.params.Int("conv_group"))};
}

std::expected<void, std::string> CheckDynamicConv(const DynamicConv& conv) {
  if (!conv.enabled()) {
    if (conv.group != 0) return std::unexpected("a convolution group without its taps");
    return {};
  }
  if (conv.group == 0 || conv.width % conv.group != 0)
    return std::unexpected(std::format(
        "a convolution group of {} that does not divide the width {}", conv.group, conv.width));
  return {};
}

ir::TensorId EmitDynamicConvCoefficients(ir::Builder& b, ir::TensorId proj, ir::TensorId x) {
  return b.MatMul(proj, x);
}

namespace {

// v's rows shifted down by `tap` within each segment: a segment's row j
// holds its row j - tap, zeros for j < tap.
ir::TensorId Shifted(ir::Builder& b, std::span<const SegmentRows> segments, ir::TensorId v,
                     std::uint32_t tap) {
  const ir::TensorDesc vd = Desc(b, v);
  const std::uint64_t width = vd.ne(0);
  ir::TensorId joined{};
  for (const SegmentRows& seg : segments) {
    ir::TensorId one{};
    if (seg.rows <= tap) {
      one = b.Fill(Shape({width, seg.rows}), 0.0F);
    } else {
      const format::Shape kept = Shape({width, seg.rows - tap});
      one = b.Cont(b.View(v, kept, ViewStrides(vd.nb[0], vd.nb[1], 0, kept),
                          std::uint64_t{seg.first_row} * vd.nb[1]));
      ir::PadParams pad{};
      pad.lo[1] = tap;
      one = b.Pad(one, pad);
    }
    joined = joined.valid() ? b.Concat(joined, one, 1) : one;
  }
  return joined;
}

}  // namespace

ir::TensorId EmitDynamicConvSide(ir::Builder& b, std::span<const SegmentRows> segments,
                                 const DynamicConv& conv, ir::TensorId v, ir::TensorId d,
                                 ir::TensorId base, std::uint32_t side) {
  const std::uint64_t width = conv.width;
  const std::uint64_t groups = conv.groups();
  const ir::TensorDesc dd = Desc(b, d);
  const std::uint64_t rows = dd.ne(1);
  if (!segments.empty() && segments[0].rows > 0 && conv.taps > 0 && conv.group > 0 &&
      segments.size() * segments[0].rows == rows) {
    bool uniform = true;
    for (std::size_t s = 0; s < segments.size(); ++s) {
      if (segments[s].rows != segments[0].rows || segments[s].first_row != s * segments[0].rows) {
        uniform = false;
        break;
      }
    }
    if (uniform) {
      return b
          .Fused(ir::FusedKind::kDynamicConv, std::array{v, d, base},
                 ir::DynamicConvParams{.side = side,
                                       .taps = conv.taps,
                                       .group = conv.group,
                                       .seg_rows = segments[0].rows})
          .ids[0];
    }
  }
  ir::TensorId out{};
  for (std::uint32_t t = 0; t < conv.taps; ++t) {
    const std::uint64_t at = (std::uint64_t{side} * conv.taps) + t;
    // This side's and tap's coefficients, each group's repeated over its
    // channels, plus the base kernel's.
    const format::Shape coef_shape = Shape({groups, rows});
    ir::TensorId coef = b.Cont(
        b.View(d, coef_shape, ViewStrides(dd.nb[0], dd.nb[1], 0, coef_shape), at * groups * 4));
    coef = b.Repeat(b.Reshape(coef, Shape({1, groups, rows})), Shape({conv.group, groups, rows}));
    coef = b.Reshape(coef, Shape({width, rows}));
    const ir::TensorDesc bd = Desc(b, base);
    const format::Shape row = Shape({width});
    const ir::TensorId kernel =
        b.View(base, row, ViewStrides(bd.nb[0], width * 4, 0, row), at * width * 4);
    const ir::TensorId values = t == 0 ? v : Shifted(b, segments, v, t);
    const ir::TensorId term = b.Mul(b.Add(coef, kernel), values);
    out = out.valid() ? b.Add(out, term) : term;
  }
  return out;
}

std::vector<double> DynamicConvCoefficients(const DynamicConv& conv, std::span<const float> proj,
                                            std::span<const double> x) {
  return Product(proj, conv.width, conv.coefficients(), x);
}

std::vector<double> DynamicConvSide(const DynamicConv& conv, std::span<const RefSegment> segments,
                                    std::span<const double> v, std::span<const double> d,
                                    std::span<const float> base, std::uint32_t side) {
  const std::uint64_t width = conv.width;
  const std::uint64_t coefs = conv.coefficients();
  std::vector<double> out(v.size(), 0.0);
  std::uint64_t first = 0;
  for (const RefSegment& seg : segments) {
    for (std::uint64_t j = 0; j < seg.rows; ++j) {
      const std::uint64_t r = first + j;
      for (std::uint32_t t = 0; t < conv.taps && t <= j; ++t) {
        const std::uint64_t at = (std::uint64_t{side} * conv.taps) + t;
        for (std::uint64_t c = 0; c < width; ++c) {
          const double k = static_cast<double>(base[(at * width) + c]) +
                           d[(r * coefs) + (at * conv.groups()) + (c / conv.group)];
          out[(r * width) + c] += k * v[((r - t) * width) + c];
        }
      }
    }
    first += seg.rows;
  }
  return out;
}

}  // namespace llmp::components::defs
