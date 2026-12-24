// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/exl3/validate.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "execution/registry.h"

namespace llmp::kernels::exl3 {
namespace {

std::unexpected<KernelFailure> Rejected(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

// A device range [base, base + bytes).
struct Range {
  std::string_view name;
  std::uint64_t base = 0;
  std::uint64_t bytes = 0;
};

bool Overlap(const Range& a, const Range& b) {
  return a.bytes > 0 && b.bytes > 0 && a.base < b.base + b.bytes && b.base < a.base + a.bytes;
}

// The range is non-null, aligned and does not wrap. Sizes come from bounded
// dimensions, so the sum cannot overflow below 2^64 unless the base is
// near its top.
std::expected<void, KernelFailure> CheckRange(const Range& range, std::uint64_t alignment) {
  if (range.base == 0) {
    return Rejected(std::format("{} is null", range.name));
  }
  if (range.base % alignment != 0) {
    return Rejected(
        std::format("{} at {:#x} is not {}-byte aligned", range.name, range.base, alignment));
  }
  if (range.base + range.bytes < range.base) {
    return Rejected(std::format("{} wraps the address space", range.name));
  }
  return {};
}

// `written` overlaps none of `others`.
std::expected<void, KernelFailure> Disjoint(const Range& written,
                                            std::initializer_list<Range> others) {
  for (const Range& other : others) {
    if (Overlap(written, other)) {
      return Rejected(std::format("{} overlaps {}", written.name, other.name));
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckRows(int m) {
  if (m < 1 || m > kMaxRows) {
    return Rejected(std::format("{} rows; a launch takes 1 to {}", m, kMaxRows));
  }
  return {};
}

// m × width stays within int for the kernels' index arithmetic, for
// `matrices` matrices side by side.
std::expected<void, KernelFailure> CheckExtent(int m, int width, int matrices) {
  const std::uint64_t elements = static_cast<std::uint64_t>(m) * static_cast<std::uint64_t>(width) *
                                 static_cast<std::uint64_t>(matrices);
  if (elements > INT32_MAX) {
    return Rejected(std::format("{} rows of {} columns overflow the kernels' indices", m, width));
  }
  return {};
}

std::uint64_t Half(std::uint64_t count) { return count * 2; }

// One part of `count` experts: each expert's `bytes` at `pitch` apart,
// `span` from the first expert's start to the last one's end.
struct StridedRange {
  Range span;
  std::uint64_t bytes = 0;
  std::uint64_t pitch = 0;
};

// Whether some expert's range of `a` overlaps some expert's range of `b`.
// Disjoint spans never overlap (separate arrays). Spans that overlap at one
// pitch P no smaller than either range repeat every P, so they are disjoint
// exactly when, within one period, b starts at least a's bytes after a and
// ends by a's next start (an expert slab's interleaved parts). Otherwise the
// spans decide (conservatively).
bool StridedOverlap(const StridedRange& a, const StridedRange& b, int count) {
  if (count <= 1 || a.pitch != b.pitch || a.pitch == 0 || a.bytes > a.pitch || b.bytes > b.pitch) {
    return Overlap(count <= 1 ? Range{a.span.name, a.span.base, a.bytes} : a.span,
                   count <= 1 ? Range{b.span.name, b.span.base, b.bytes} : b.span);
  }
  if (a.bytes == 0 || b.bytes == 0 || !Overlap(a.span, b.span)) return false;
  const std::uint64_t p = a.pitch;
  const std::uint64_t d = b.span.base >= a.span.base ? (b.span.base - a.span.base) % p
                                                     : (p - ((a.span.base - b.span.base) % p)) % p;
  return a.bytes > d || d + b.bytes > p;
}

Range TrellisRange(const Weights& w) { return {"the trellis", w.trellis, TrellisBytes(w)}; }
Range SuhRange(const Weights& w) { return {"suh", w.suh, Half(static_cast<std::uint64_t>(w.k))}; }
Range SvhRange(const Weights& w) { return {"svh", w.svh, Half(static_cast<std::uint64_t>(w.n))}; }

// The checks every packed launch of one linear shares.
std::expected<void, KernelFailure> CheckLinear(const LinearOperands& o, std::uint64_t locks) {
  if (auto weights = CheckWeights(o.weights); !weights) {
    return weights;
  }
  if (auto rows = CheckRows(o.m); !rows) {
    return rows;
  }
  if (auto extent = CheckExtent(o.m, o.weights.k, 1); !extent) {
    return extent;
  }
  if (auto extent = CheckExtent(o.m, o.weights.n, 1); !extent) {
    return extent;
  }
  const auto m = static_cast<std::uint64_t>(o.m);
  const Range x{"x", o.x,
                m * static_cast<std::uint64_t>(o.weights.k) *
                    (o.x_is_f32 ? std::uint64_t{4} : std::uint64_t{2})};
  const Range a_had{"a_had", o.a_had, ScratchBytes(o)};
  const Range y{"y", o.y,
                m * static_cast<std::uint64_t>(o.weights.n) *
                    static_cast<std::uint64_t>(OutputBytes(o.output))};
  const Range lock_area{"the lock area", locks, kLockBytes};
  // x is read as 8-byte (F16) or 16-byte (F32) vectors, a_had as 16-byte ones
  // (cp.async), and y is written, then transformed in place, in 8-byte (F16)
  // or 16-byte (F32) vectors.
  for (const auto& [range, alignment] :
       {std::pair{x, o.x_is_f32 ? std::uint64_t{16} : std::uint64_t{8}},
        std::pair{a_had, std::uint64_t{16}},
        std::pair{y, o.output == Output::kF32 ? std::uint64_t{16} : std::uint64_t{8}},
        std::pair{lock_area, std::uint64_t{16}}}) {
    if (auto checked = CheckRange(range, alignment); !checked) {
      return checked;
    }
  }
  if (auto disjoint = Disjoint(a_had, {x, y, TrellisRange(o.weights), SuhRange(o.weights),
                                       SvhRange(o.weights), lock_area});
      !disjoint) {
    return disjoint;
  }
  return Disjoint(
      y, {x, TrellisRange(o.weights), SuhRange(o.weights), SvhRange(o.weights), lock_area});
}

std::expected<void, KernelFailure> CheckCoresident(int blocks, int coresident) {
  if (blocks < 1) {
    return Rejected(std::format("a grid of {} blocks", blocks));
  }
  if (blocks > coresident) {
    return Rejected(std::format(
        "a grid of {} blocks, of which only {} fit on the device at once: a cooperative kernel's "
        "grid must be co-resident (launch_contract.h)",
        blocks, coresident));
  }
  return {};
}

std::expected<void, KernelFailure> CheckShape(int shape, const Weights& w) {
  if (shape < 1 || shape > kShapes) {
    return Rejected(std::format("tile shape {} (1 to {})", shape, kShapes));
  }
  const auto index = static_cast<std::size_t>(shape);
  if (w.k % kTileK.at(index) != 0 || w.n % kTileN.at(index) != 0) {
    return Rejected(std::format("tile shape {} does not divide {} × {}", shape, w.k, w.n));
  }
  return {};
}

// Split-K slices of one matrix under the shape: upstream never launches more
// blocks than slices (exl3_kernel_map.cu, "Avoid empty blocks").
int Slices(int shape, const Weights& w) {
  const auto index = static_cast<std::size_t>(shape);
  return (w.k / kTileK.at(index)) * (w.n / kTileN.at(index));
}

// The kernels bound each block's slices as int (tiles_k * tiles_n *
// (blockIdx.x + 1) / gridDim.x, exl3_gemm_inner.cuh), so the product of the
// slices and the grid must fit it.
std::expected<void, KernelFailure> CheckSliceBounds(int slices, int blocks) {
  if (static_cast<std::uint64_t>(slices) * static_cast<std::uint64_t>(blocks) > INT32_MAX) {
    return Rejected(
        std::format("{} slices over {} blocks overflow the kernel's slice bounds", slices, blocks));
  }
  return {};
}

}  // namespace

bool RateCompiled(format::Codebook codebook, int bits, bool half_bit) {
  if (bits < 1 || bits > 8 || (half_bit && bits > 7)) {
    return false;
  }
  return std::ranges::contains(kCompiledVariants, Variant{bits, codebook, half_bit});
}
bool GemvRateCompiled(format::Codebook codebook, int bits, bool half_bit) {
  if (bits < 1 || bits > 8 || (half_bit && bits > 7)) {
    return false;
  }
  return std::ranges::contains(kGemvVariants, Variant{bits, codebook, half_bit});
}
int UpstreamCodebook(format::Codebook codebook) {
  switch (codebook) {
    case format::Codebook::k3Inst:
      return 0;
    case format::Codebook::kMcg:
      return 1;
    case format::Codebook::kMul1:
      return 2;
    case format::Codebook::kNone:
      return -1;
  }
  return -1;
}

int OutputBytes(Output output) { return output == Output::kF32 ? 4 : 2; }

std::uint64_t TrellisBytes(const Weights& w) {
  if (w.k < 0 || w.n < 0 || w.bits < 0 || (w.half_bit && (w.bits < 1 || w.bits > 7))) {
    return 0;
  }
  return static_cast<std::uint64_t>(w.k / 16) * static_cast<std::uint64_t>(w.n / 16) *
         ((32ULL * static_cast<std::uint64_t>(w.bits)) + (w.half_bit ? 16ULL : 0ULL));
}

std::expected<void, KernelFailure> CheckWeights(const Weights& w) {
  if (w.half_bit && (w.bits < 1 || w.bits > 7)) {
    return Rejected(std::format("half-bit EXL3 requires K = 1..7 (got {})", w.bits));
  }
  if (!RateCompiled(w.codebook, w.bits, w.half_bit)) {
    return Rejected(std::format("codebook {} K = {}{}: no compiled EXL3 kernel",
                                UpstreamCodebook(w.codebook), w.bits, w.half_bit ? ".5" : ""));
  }
  for (const auto& [name, value] : {std::pair{"k", w.k}, std::pair{"n", w.n}}) {
    if (value < kHadamardBlock || value > kMaxDimension || value % kHadamardBlock != 0) {
      return Rejected(std::format("{} = {}: a multiple of {} from {} to {}", name, value,
                                  kHadamardBlock, kHadamardBlock, kMaxDimension));
    }
  }
  if (TrellisBytes(w) / 2 > INT32_MAX) {
    return Rejected("the trellis has more elements than the kernels index");
  }
  for (const auto& [range, alignment] :
       {std::pair{TrellisRange(w), std::uint64_t{16}}, std::pair{SuhRange(w), std::uint64_t{8}},
        std::pair{SvhRange(w), std::uint64_t{16}}}) {
    if (auto checked = CheckRange(range, alignment); !checked) {
      return checked;
    }
  }
  return {};
}

int GemvThreads(int config) { return config == 0 ? 512 : 256; }
int GemvColumns(int config) { return config == 0 ? 32 : 64; }

std::uint64_t ScratchBytes(const LinearOperands& o) {
  return Half(static_cast<std::uint64_t>(o.m < 0 ? 0 : o.m) *
              static_cast<std::uint64_t>(o.weights.k < 0 ? 0 : o.weights.k));
}

std::expected<void, KernelFailure> CheckGemm(const LinearOperands& o, const GemmPlan& plan,
                                             int coresident, std::uint64_t locks) {
  if (auto linear = CheckLinear(o, locks); !linear) {
    return linear;
  }
  if (auto shape = CheckShape(plan.shape, o.weights); !shape) {
    return shape;
  }
  if (plan.blocks > Slices(plan.shape, o.weights)) {
    return Rejected(
        std::format("{} blocks for {} split-K slices", plan.blocks, Slices(plan.shape, o.weights)));
  }
  if (auto bounds = CheckSliceBounds(Slices(plan.shape, o.weights), plan.blocks); !bounds) {
    return bounds;
  }
  return CheckCoresident(plan.blocks, coresident);
}

std::expected<void, KernelFailure> CheckGemv(const LinearOperands& o, const GemvPlan& plan,
                                             int coresident, std::uint64_t locks) {
  if (o.x_is_f32) {
    return Rejected("EXL3 cooperative GEMV requires F16 input");
  }
  if (auto linear = CheckLinear(o, locks); !linear) {
    return linear;
  }
  if (!GemvRateCompiled(o.weights.codebook, o.weights.bits, o.weights.half_bit)) {
    return Rejected(std::format("no GEMV for codebook {} K = {}{}",
                                UpstreamCodebook(o.weights.codebook), o.weights.bits,
                                o.weights.half_bit ? ".5" : ""));
  }
  if (o.m > kGemvMaxRows) {
    return Rejected(std::format("{} rows; the GEMV takes at most {}", o.m, kGemvMaxRows));
  }
  if (plan.config != 0 && plan.config != 1) {
    return Rejected(std::format("GEMV configuration {} (0 or 1)", plan.config));
  }
  // Upstream's grid is at most one block per column group
  // (exl3_gemv_try_launch): more would leave blocks without work.
  const int groups = o.weights.n / GemvColumns(plan.config);
  if (plan.blocks > groups) {
    return Rejected(std::format("{} blocks for {} column groups", plan.blocks, groups));
  }
  return CheckCoresident(plan.blocks, coresident);
}

std::uint64_t ScratchBytes(const MultiLinearOperands& o) {
  return 2 * Half(static_cast<std::uint64_t>(o.m < 0 ? 0 : o.m) *
                  static_cast<std::uint64_t>(o.first.k < 0 ? 0 : o.first.k));
}

std::array<std::uint64_t, 6> MultiGemmTables(const Weights& first, const Weights& second) {
  return {first.trellis, second.trellis, first.suh, second.suh, first.svh, second.svh};
}

std::expected<void, KernelFailure> CheckMultiGemm(const MultiLinearOperands& o,
                                                  const MultiGemmPlan& plan, int coresident,
                                                  std::uint64_t locks) {
  for (const Weights* w : {&o.first, &o.second}) {
    if (auto weights = CheckWeights(*w); !weights) {
      return weights;
    }
  }
  if (o.written != MultiGemmTables(o.first, o.second)) {
    return Rejected(
        "the tables were written for other tensors than the operands' weights: rebuild them "
        "after a move (BP-P5)");
  }
  if (o.first.k != o.second.k || o.first.n != o.second.n || o.first.bits != o.second.bits ||
      o.first.codebook != o.second.codebook || o.first.half_bit != o.second.half_bit) {
    return Rejected("the two linears of a multi-GEMM share k, n and K");
  }
  if (auto rows = CheckRows(o.m); !rows) {
    return rows;
  }
  if (auto extent = CheckExtent(o.m, o.first.k, 2); !extent) {
    return extent;
  }
  if (auto extent = CheckExtent(o.m, o.first.n, 2); !extent) {
    return extent;
  }
  const auto m = static_cast<std::uint64_t>(o.m);
  const Range x{"x", o.x, Half(m * static_cast<std::uint64_t>(o.first.k))};
  const Range a_had{"a_had", o.a_had, ScratchBytes(o)};
  const Range y{"y", o.y,
                2 * m * static_cast<std::uint64_t>(o.first.n) *
                    static_cast<std::uint64_t>(OutputBytes(o.output))};
  const Range lock_area{"the lock area", locks, kLockBytes};
  const std::array<Range, 3> tables{{{"the trellis table", o.trellis_table, 16},
                                     {"the suh table", o.suh_table, 16},
                                     {"the svh table", o.svh_table, 16}}};
  for (const auto& [range, alignment] :
       {std::pair{x, std::uint64_t{8}}, std::pair{a_had, std::uint64_t{16}},
        std::pair{y, o.output == Output::kF32 ? std::uint64_t{16} : std::uint64_t{8}},
        std::pair{lock_area, std::uint64_t{16}}, std::pair{tables[0], std::uint64_t{8}},
        std::pair{tables[1], std::uint64_t{8}}, std::pair{tables[2], std::uint64_t{8}}}) {
    if (auto checked = CheckRange(range, alignment); !checked) {
      return checked;
    }
  }
  for (const Weights* w : {&o.first, &o.second}) {
    for (const Range& written : {a_had, y}) {
      if (auto disjoint = Disjoint(written, {TrellisRange(*w), SuhRange(*w), SvhRange(*w)});
          !disjoint) {
        return disjoint;
      }
    }
  }
  if (auto disjoint = Disjoint(a_had, {x, y, lock_area, tables[0], tables[1], tables[2]});
      !disjoint) {
    return disjoint;
  }
  if (auto disjoint = Disjoint(y, {x, lock_area, tables[0], tables[1], tables[2]}); !disjoint) {
    return disjoint;
  }
  // The tables are uploaded before the launch (MultiGemmTables), so each
  // is written: apart from one another, the input, the lock area and both
  // weights.
  for (std::size_t i = 0; i < tables.size(); ++i) {
    if (auto disjoint = Disjoint(tables[i], {x, lock_area}); !disjoint) {
      return disjoint;
    }
    for (std::size_t j = i + 1; j < tables.size(); ++j) {
      if (auto disjoint = Disjoint(tables[i], {tables[j]}); !disjoint) {
        return disjoint;
      }
    }
    for (const Weights* w : {&o.first, &o.second}) {
      if (auto disjoint = Disjoint(tables[i], {TrellisRange(*w), SuhRange(*w), SvhRange(*w)});
          !disjoint) {
        return disjoint;
      }
    }
  }
  if (auto shape = CheckShape(plan.shape, o.first); !shape) {
    return shape;
  }
  if (plan.concurrency < 1 || plan.concurrency > 2) {
    return Rejected(std::format("concurrency {}: one or two matrices at a time", plan.concurrency));
  }
  if (plan.blocks > Slices(plan.shape, o.first)) {
    return Rejected(
        std::format("{} blocks for {} split-K slices", plan.blocks, Slices(plan.shape, o.first)));
  }
  if (plan.blocks < 1) {
    return Rejected(std::format("a grid of {} blocks", plan.blocks));
  }
  if (auto bounds = CheckSliceBounds(Slices(plan.shape, o.first), plan.blocks); !bounds) {
    return bounds;
  }
  return CheckCoresident(plan.blocks * plan.concurrency, coresident);
}

std::uint64_t ScratchBytes(const SiblingLinearOperands& o) {
  return Half(static_cast<std::uint64_t>(o.count) * static_cast<std::uint64_t>(o.m) *
              static_cast<std::uint64_t>(o.weights[0].k));
}

std::expected<void, KernelFailure> CheckSiblingGemm(const SiblingLinearOperands& o,
                                                    const SiblingPlan& plan, int coresident,
                                                    std::uint64_t locks) {
  if (o.count < 2 || o.count > kMaxSiblings) {
    return Rejected(std::format("sibling EXL3 GEMM takes 2 or 3 weights, not {}", o.count));
  }
  if (o.m < 1 || o.m > 32) {
    return Rejected(std::format("sibling EXL3 GEMM takes 1 to 32 rows, not {}", o.m));
  }
  if (o.output != Output::kF16 && o.output != Output::kF32) {
    return Rejected("output type is not F16 or F32");
  }
  if (plan.shape < 1 || plan.shape > kShapes ||
      kTileM.at(static_cast<std::size_t>(plan.shape)) != 16) {
    return Rejected(
        std::format("sibling EXL3 GEMM requires a 16-row tile shape, not {}", plan.shape));
  }
  if (plan.blocks < 1 || plan.slices < 2 || plan.slices > kMaxSiblingSlices) {
    return Rejected(std::format("sibling EXL3 GEMM invalid grid ({} blocks x {} slices)",
                                plan.blocks, plan.slices));
  }
  const Weights& w0 = o.weights[0];
  int total_slices = 0;
  int max_slice_n = 0;
  const int tile_k = kTileK.at(static_cast<std::size_t>(plan.shape));
  const int tile_n = kTileN.at(static_cast<std::size_t>(plan.shape));
  for (int i = 0; i < o.count; ++i) {
    const Weights& w = o.weights[static_cast<std::size_t>(i)];
    if (auto checked = CheckWeights(w); !checked) return checked;
    if (w.k != w0.k || w.bits != w0.bits || w.codebook != w0.codebook ||
        w.half_bit != w0.half_bit) {
      return Rejected("sibling EXL3 weights must share k, codebook and rate");
    }
    if (w.k % tile_k != 0 || w.n % tile_n != 0) {
      return Rejected("sibling EXL3 weight dimensions are not divisible by the tile shape");
    }
    const int sn = plan.slice_n[static_cast<std::size_t>(i)];
    const int sc = plan.slice_count[static_cast<std::size_t>(i)];
    if (sc < 1 || sn < kHadamardBlock || sn % kHadamardBlock != 0 || sn % tile_n != 0 ||
        static_cast<std::int64_t>(sn) * sc != w.n) {
      return Rejected("sibling EXL3 column slice layout does not cover weight width");
    }
    const int k_n_slices = (w.k / tile_k) * (sn / tile_n);
    if (plan.blocks > k_n_slices) {
      return Rejected(std::format("{} blocks exceed {} split-K slices on sibling {}", plan.blocks,
                                  k_n_slices, i));
    }
    if (auto bounds = CheckSliceBounds(k_n_slices, plan.blocks); !bounds) return bounds;
    total_slices += sc;
    max_slice_n = std::max(max_slice_n, sn);
  }
  if (total_slices != plan.slices || max_slice_n != plan.max_slice_n) {
    return Rejected("sibling EXL3 plan slice count or max_slice_n is inconsistent");
  }
  if (static_cast<std::uint64_t>(plan.slices) * static_cast<std::uint64_t>(max_slice_n / 128) >
      1024ULL * 1024ULL) {
    return Rejected("sibling EXL3 lock footprint exceeds MAX_TILES_C");
  }
  if (auto extent = CheckExtent(o.m, w0.k, o.count); !extent) return extent;
  const auto m = static_cast<std::uint64_t>(o.m);
  const Range x{"x", o.x, Half(m * static_cast<std::uint64_t>(w0.k))};
  const Range a_had{"a_had", o.a_had, ScratchBytes(o)};
  const Range tables{"tables", o.tables, kSiblingTablesBytes};
  const Range lock_area{"the lock area", locks, kLockBytes};
  for (const auto& [range, alignment] :
       {std::pair{x, std::uint64_t{8}}, std::pair{a_had, std::uint64_t{16}},
        std::pair{tables, std::uint64_t{16}}, std::pair{lock_area, std::uint64_t{16}}}) {
    if (auto checked = CheckRange(range, alignment); !checked) return checked;
  }
  std::array<Range, kMaxSiblings> ys{};
  const std::uint64_t y_align = o.output == Output::kF32 ? 16ULL : 8ULL;
  for (int i = 0; i < o.count; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    if (auto extent = CheckExtent(o.m, o.weights[idx].n, 1); !extent) return extent;
    ys[idx] = Range{"y", o.y[idx],
                    m * static_cast<std::uint64_t>(o.weights[idx].n) *
                        static_cast<std::uint64_t>(OutputBytes(o.output))};
    if (auto checked = CheckRange(ys[idx], y_align); !checked) return checked;
    if (auto disjoint = Disjoint(ys[idx], {x, a_had, tables, lock_area}); !disjoint)
      return disjoint;
    for (int j = 0; j < i; ++j) {
      if (auto disjoint = Disjoint(ys[idx], {ys[static_cast<std::size_t>(j)]}); !disjoint) {
        return disjoint;
      }
    }
  }
  if (auto disjoint = Disjoint(a_had, {x, tables, lock_area}); !disjoint) return disjoint;
  if (auto disjoint = Disjoint(tables, {x, lock_area}); !disjoint) return disjoint;
  for (int i = 0; i < o.count; ++i) {
    const Weights& w = o.weights[static_cast<std::size_t>(i)];
    if (auto disjoint = Disjoint(a_had, {TrellisRange(w), SuhRange(w), SvhRange(w)}); !disjoint) {
      return disjoint;
    }
    if (auto disjoint = Disjoint(tables, {TrellisRange(w), SuhRange(w), SvhRange(w)}); !disjoint) {
      return disjoint;
    }
    for (int j = 0; j < o.count; ++j) {
      if (auto disjoint = Disjoint(ys[static_cast<std::size_t>(j)],
                                   {TrellisRange(w), SuhRange(w), SvhRange(w)});
          !disjoint) {
        return disjoint;
      }
    }
  }
  return CheckCoresident(plan.blocks * plan.slices, coresident);
}

std::expected<void, KernelFailure> CheckRoutedGemm(const RoutedLinearOperands& o,
                                                   const MultiGemmPlan& plan, int coresident,
                                                   std::uint64_t locks) {
  if (auto weights = CheckWeights(o.weights); !weights) {
    return weights;
  }
  if (o.experts < 1 || o.experts > kMaxRoutedExperts) {
    return Rejected(
        std::format("{} experts; a routed launch takes 1 to {}", o.experts, kMaxRoutedExperts));
  }
  if (o.used < 1 || o.tokens < 1 ||
      static_cast<std::uint64_t>(o.used) * static_cast<std::uint64_t>(o.tokens) >
          static_cast<std::uint64_t>(kMaxRoutedPairs)) {
    return Rejected(
        std::format("{} × {} routed pairs; at most {}", o.used, o.tokens, kMaxRoutedPairs));
  }
  if (o.x_lanes != 1 && o.x_lanes != o.used) {
    return Rejected(std::format("x_lanes {} must be 1 or used ({})", o.x_lanes, o.used));
  }
  const auto pairs = static_cast<std::uint64_t>(o.used) * static_cast<std::uint64_t>(o.tokens);
  if (auto extent = CheckExtent(1, o.weights.k, static_cast<int>(pairs)); !extent) {
    return extent;
  }
  if (auto extent = CheckExtent(1, o.weights.n, static_cast<int>(pairs)); !extent) {
    return extent;
  }
  const std::uint64_t t_bytes = TrellisBytes(o.weights);
  const std::uint64_t suh_bytes = Half(static_cast<std::uint64_t>(o.weights.k));
  const std::uint64_t svh_bytes = Half(static_cast<std::uint64_t>(o.weights.n));
  if (o.experts > 1) {
    if (o.trellis_pitch < t_bytes || o.trellis_pitch % 16 != 0) {
      return Rejected("routed trellis pitch is smaller than one trellis or not 16-byte aligned");
    }
    if (o.suh_pitch < suh_bytes || o.suh_pitch % 8 != 0) {
      return Rejected("routed suh pitch is smaller than one vector or not 8-byte aligned");
    }
    if (o.svh_pitch < svh_bytes || o.svh_pitch % 8 != 0) {
      return Rejected("routed svh pitch is smaller than one vector or not 8-byte aligned");
    }
  }
  std::uint64_t t_span = 0;
  std::uint64_t suh_span = 0;
  std::uint64_t svh_span = 0;
  const auto extra = static_cast<std::uint64_t>(o.experts - 1);
  if (__builtin_mul_overflow(extra, o.trellis_pitch, &t_span) ||
      __builtin_add_overflow(t_span, t_bytes, &t_span) ||
      __builtin_mul_overflow(extra, o.suh_pitch, &suh_span) ||
      __builtin_add_overflow(suh_span, suh_bytes, &suh_span) ||
      __builtin_mul_overflow(extra, o.svh_pitch, &svh_span) ||
      __builtin_add_overflow(svh_span, svh_bytes, &svh_span)) {
    return Rejected("routed expert weight span overflows");
  }
  const Range trellis_all{"the trellis", o.weights.trellis, t_span};
  const Range suh_all{"suh", o.weights.suh, suh_span};
  const Range svh_all{"svh", o.weights.svh, svh_span};
  if (auto checked = CheckRange(trellis_all, 16); !checked) return checked;
  if (auto checked = CheckRange(suh_all, 8); !checked) return checked;
  if (auto checked = CheckRange(svh_all, 8); !checked) return checked;
  // Each expert's trellis, suh and svh are disjoint. Parts of one pitch
  // (an expert slab's interleaved parts) are compared within one pitch,
  // where their per-expert ranges sit at fixed offsets; others by span.
  const StridedRange trellis_each{trellis_all, t_bytes, o.trellis_pitch};
  const StridedRange suh_each{suh_all, suh_bytes, o.suh_pitch};
  const StridedRange svh_each{svh_all, svh_bytes, o.svh_pitch};
  for (const auto& [a, b] : {std::pair{trellis_each, suh_each}, std::pair{trellis_each, svh_each},
                             std::pair{suh_each, svh_each}}) {
    if (StridedOverlap(a, b, o.experts)) {
      return Rejected(std::format("{} overlaps {}", a.span.name, b.span.name));
    }
  }

  const std::uint64_t ids_row_bytes = static_cast<std::uint64_t>(o.used) * sizeof(std::int32_t);
  if (o.tokens > 1 && (o.ids_stride < ids_row_bytes || o.ids_stride % sizeof(std::int32_t) != 0 ||
                       o.ids_stride / sizeof(std::int32_t) > INT32_MAX)) {
    return Rejected("routed ids_stride is invalid");
  }
  std::uint64_t ids_bytes = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(o.tokens - 1), o.ids_stride, &ids_bytes) ||
      __builtin_add_overflow(ids_bytes, ids_row_bytes, &ids_bytes)) {
    return Rejected("routed ids byte span overflows");
  }
  const Range ids_range{"ids", o.ids, ids_bytes};
  if (auto checked = CheckRange(ids_range, 4); !checked) return checked;

  const std::uint64_t x_rows =
      static_cast<std::uint64_t>(o.x_lanes) * static_cast<std::uint64_t>(o.tokens);
  const std::uint64_t x_elem = o.x_is_f32 ? 4ULL : 2ULL;
  const Range x_range{"x", o.x, x_rows * static_cast<std::uint64_t>(o.weights.k) * x_elem};
  if (auto checked = CheckRange(x_range, o.x_is_f32 ? 4 : 8); !checked) return checked;

  const bool needs_x_prep = o.x_is_f32 || (o.tokens > 1 && o.x_lanes == 1);
  if (!needs_x_prep && o.x_prepared != 0) {
    return Rejected("unexpected x_prepared when x is directly consumable");
  }
  const Range x_prep{"x_prepared", o.x_prepared,
                     needs_x_prep ? Half(pairs * static_cast<std::uint64_t>(o.weights.k)) : 0};
  if (needs_x_prep) {
    if (auto checked = CheckRange(x_prep, 16); !checked) return checked;
  }

  const Range a_had{"a_had", o.a_had, Half(pairs * static_cast<std::uint64_t>(o.weights.k))};
  const Range y{"y", o.y,
                pairs * static_cast<std::uint64_t>(o.weights.n) *
                    static_cast<std::uint64_t>(OutputBytes(o.output))};
  const Range lock_area{"the lock area", locks, kLockBytes};
  const std::uint64_t table_bytes = pairs * sizeof(std::uint64_t);
  const std::array<Range, 3> tables{{{"the trellis table", o.trellis_table, table_bytes},
                                     {"the suh table", o.suh_table, table_bytes},
                                     {"the svh table", o.svh_table, table_bytes}}};
  for (const auto& [range, alignment] :
       {std::pair{a_had, std::uint64_t{16}},
        std::pair{y, o.output == Output::kF32 ? std::uint64_t{16} : std::uint64_t{8}},
        std::pair{lock_area, std::uint64_t{16}}, std::pair{tables[0], std::uint64_t{8}},
        std::pair{tables[1], std::uint64_t{8}}, std::pair{tables[2], std::uint64_t{8}}}) {
    if (auto checked = CheckRange(range, alignment); !checked) return checked;
  }
  for (const Range& written : {x_prep, a_had, y, tables[0], tables[1], tables[2]}) {
    if (written.bytes == 0) continue;
    if (auto disjoint =
            Disjoint(written, {x_range, ids_range, trellis_all, suh_all, svh_all, lock_area});
        !disjoint) {
      return disjoint;
    }
  }
  if (auto disjoint = Disjoint(a_had, {x_prep, y, tables[0], tables[1], tables[2]}); !disjoint) {
    return disjoint;
  }
  if (auto disjoint = Disjoint(y, {x_prep, tables[0], tables[1], tables[2]}); !disjoint) {
    return disjoint;
  }
  if (needs_x_prep) {
    if (auto disjoint = Disjoint(x_prep, {tables[0], tables[1], tables[2]}); !disjoint) {
      return disjoint;
    }
  }
  for (std::size_t i = 0; i < tables.size(); ++i) {
    for (std::size_t j = i + 1; j < tables.size(); ++j) {
      if (auto disjoint = Disjoint(tables[i], {tables[j]}); !disjoint) return disjoint;
    }
  }
  if (auto shape = CheckShape(plan.shape, o.weights); !shape) {
    return shape;
  }
  if (plan.concurrency < 1 || std::cmp_greater(plan.concurrency, pairs)) {
    return Rejected(std::format("concurrency {} for {} routed pairs", plan.concurrency, pairs));
  }
  if (plan.blocks > Slices(plan.shape, o.weights)) {
    return Rejected(
        std::format("{} blocks for {} split-K slices", plan.blocks, Slices(plan.shape, o.weights)));
  }
  if (plan.blocks < 1) {
    return Rejected(std::format("a grid of {} blocks", plan.blocks));
  }
  if (auto bounds = CheckSliceBounds(Slices(plan.shape, o.weights), plan.blocks); !bounds) {
    return bounds;
  }
  return CheckCoresident(plan.blocks * plan.concurrency, coresident);
}

std::expected<void, KernelFailure> CheckReconstruct(const ReconstructOperands& o) {
  if (auto weights = CheckWeights(o.weights); !weights) {
    return weights;
  }
  if (o.columns < kHadamardBlock || o.columns % kHadamardBlock != 0 || o.column < 0 ||
      o.column % kHadamardBlock != 0 || o.column > o.weights.n - o.columns) {
    return Rejected(std::format("columns [{}, {}) of {}: 128-column blocks inside the matrix",
                                o.column, static_cast<std::int64_t>(o.column) + o.columns,
                                o.weights.n));
  }
  const Range w{
      "w", o.w,
      Half(static_cast<std::uint64_t>(o.weights.k) * static_cast<std::uint64_t>(o.columns))};
  // Both reconstruct_kernel and reconstruct_had_kernel (sm_80+) load/store
  // 16-byte vectors (uint4) and the reconstruction GEMM reads w with 16-byte
  // alignment (exl3-recon-pin.json), so both need 16.
  if (auto checked = CheckRange(w, 16); !checked) {
    return checked;
  }
  return Disjoint(w, {TrellisRange(o.weights), SuhRange(o.weights), SvhRange(o.weights)});
}

std::expected<void, KernelFailure> CheckHadamard(const HadamardOperands& o) {
  if (auto rows = CheckRows(o.rows); !rows) {
    return rows;
  }
  if (o.columns < kHadamardBlock || o.columns > kMaxDimension || o.columns % kHadamardBlock != 0) {
    return Rejected(std::format("{} columns: a multiple of {}", o.columns, kHadamardBlock));
  }
  if (o.input_scale && o.type != Output::kF16) {
    return Rejected("the input transform is compiled for F16 only");
  }
  if (auto extent = CheckExtent(o.rows, o.columns, 1); !extent) {
    return extent;
  }
  const std::uint64_t bytes = static_cast<std::uint64_t>(o.rows) *
                              static_cast<std::uint64_t>(o.columns) *
                              static_cast<std::uint64_t>(OutputBytes(o.type));
  const std::uint64_t vector = o.type == Output::kF32 ? 16 : 8;
  const Range x{"x", o.x, bytes};
  const Range y{"y", o.y, bytes};
  const Range scale{"the scale", o.scale, Half(static_cast<std::uint64_t>(o.columns))};
  for (const auto& [range, alignment] :
       {std::pair{x, vector}, std::pair{y, vector}, std::pair{scale, std::uint64_t{8}}}) {
    if (auto checked = CheckRange(range, alignment); !checked) {
      return checked;
    }
  }
  if (o.x != o.y) {
    if (auto disjoint = Disjoint(y, {x}); !disjoint) {
      return disjoint;
    }
  }
  return Disjoint(y, {scale});
}

std::expected<void, KernelFailure> CheckBias(const BiasOperands& o) {
  if (auto rows = CheckRows(o.rows); !rows) {
    return rows;
  }
  if (o.columns < 1 || o.columns > kMaxDimension) {
    return Rejected(std::format("{} columns", o.columns));
  }
  if (auto extent = CheckExtent(o.rows, o.columns, 1); !extent) {
    return extent;
  }
  const std::uint64_t bytes =
      Half(static_cast<std::uint64_t>(o.rows) * static_cast<std::uint64_t>(o.columns));
  const Range x{"x", o.x, bytes};
  const Range y{"y", o.y, bytes};
  const Range bias{"the bias", o.bias, Half(static_cast<std::uint64_t>(o.columns))};
  for (const Range& range : {x, y, bias}) {
    if (auto checked = CheckRange(range, 2); !checked) {
      return checked;
    }
  }
  if (o.x != o.y) {
    if (auto disjoint = Disjoint(y, {x}); !disjoint) {
      return disjoint;
    }
  }
  return Disjoint(y, {bias});
}

std::expected<void, KernelFailure> CheckReconGemm(const ReconGemmOperands& o) {
  if (auto rows = CheckRows(o.m); !rows) {
    return rows;
  }
  for (const auto& [name, value] : {std::pair{"k", o.k}, std::pair{"n", o.n}}) {
    if (value < 1 || value > kMaxDimension) {
      return Rejected(std::format("{} = {}", name, value));
    }
  }
  if (o.ldc < o.n || o.ldc > kMaxDimension) {
    return Rejected(std::format("an output row stride of {} for {} columns", o.ldc, o.n));
  }
  if (auto extent = CheckExtent(o.m, o.ldc, 1); !extent) {
    return extent;
  }
  if (o.batch < 1 || o.batch > kMaxRoutedExperts || (o.batch > 1 && o.ldc != o.n))
    return Rejected("invalid reconstruction batch or non-packed output");
  const auto batch = static_cast<std::uint64_t>(o.batch);
  const auto m = static_cast<std::uint64_t>(o.m) * batch;
  const Range w{"w", o.w,
                Half(batch * static_cast<std::uint64_t>(o.k) * static_cast<std::uint64_t>(o.n))};
  const Range x{"x", o.x, Half(m * static_cast<std::uint64_t>(o.k))};
  const Range y{"y", o.y,
                (((m - 1) * static_cast<std::uint64_t>(o.ldc)) + static_cast<std::uint64_t>(o.n)) *
                    static_cast<std::uint64_t>(OutputBytes(o.output))};
  // The pinned algorithms were chosen for 16-byte aligned operands
  // (exl3-recon-pin.json), which holds for every row only if the leading
  // dimensions keep it (cublasLtMatmulAlgoCheck sees no addresses).
  const std::uint64_t row_bytes =
      static_cast<std::uint64_t>(o.ldc) * static_cast<std::uint64_t>(OutputBytes(o.output));
  if (o.k % 8 != 0 || o.n % 8 != 0 || row_bytes % 16 != 0) {
    return Rejected(
        std::format("k = {}, n = {} and a row stride of {} keep no 16-byte rows", o.k, o.n, o.ldc));
  }
  for (const Range& range : {w, x, y}) {
    if (auto checked = CheckRange(range, 16); !checked) {
      return checked;
    }
  }
  if ((o.workspace == 0) != (o.workspace_bytes == 0)) {
    return Rejected("a cuBLASLt workspace needs both its address and its size");
  }
  if (o.workspace_bytes != 0) {
    const Range workspace{"workspace", o.workspace, o.workspace_bytes};
    if (auto checked = CheckRange(workspace, 256); !checked) {
      return checked;
    }
    if (auto disjoint = Disjoint(workspace, {w, x, y}); !disjoint) {
      return disjoint;
    }
  }
  return Disjoint(y, {w, x});
}

LinearPath UpstreamPath(int rows) {
  if (rows >= 1024) {
    return LinearPath::kReconstructFused;
  }
  return rows > 144 ? LinearPath::kReconstruct : LinearPath::kPacked;
}

// The measured devices (DevThresh, docs/experiments/m35-devthresh/README.md):
// the crossover moves with the weight's size, by class of k x n values, the
// same on both. The fused reconstruction beat the unfused one wherever
// either beat the packed GEMM, except on the GB10 at the smallest class from
// 64 to 128 rows (unfused 20 us, fused 26 at 896 x 896 in all 4 passes; 144
// rows bimodal, 145 to 191 untimed, fused faster from 192), its one unfused
// range; sm_86 has none among the measured sizes. At 896 x 896 values (Qwen2.5 0.5B's) the fused
// path ran at least 1.66 times the packed GEMM's speed from 64 rows, the smallest timed; to 4,864 x
// 896 (896 x 4,864 and 4,864 x 896) from 192 (0.95 at 144 on the GB10, 0.88 on the 3080 Ti); above
// (2,048 x 6,144 to 4,096 x 14,336) from 768 (0.94 to 1.03 at 512). Sizes outside the measured span
// (below 896 x 896 values, such as Qwen2.5 0.5B's 896 x 128 k/v projections, and above 4,096 x
// 14,336) and other devices keep upstream's (main's) choice.
namespace {
constexpr std::uint64_t kSmallestMeasured = std::uint64_t{896} * 896;
constexpr std::uint64_t kMiddleMeasured = std::uint64_t{4864} * 896;
constexpr std::uint64_t kLargestMeasured = std::uint64_t{4096} * 14336;
bool HasF16MmaDevice(std::uint32_t arch) {
  return (execution::FeaturesForArch(arch) & execution::kF16Mma) != 0U;
}
// Every crossover a device declares, one per size class (upstream's last).
std::array<ReconstructCrossover, 4> DeviceCrossovers(std::uint32_t arch) {
  return {DeviceCrossover(arch, kSmallestMeasured, 1), DeviceCrossover(arch, kMiddleMeasured, 1),
          DeviceCrossover(arch, kLargestMeasured, 1), ReconstructCrossover{}};
}
}  // namespace

ReconstructCrossover DeviceCrossover(std::uint32_t arch, std::uint64_t k, std::uint64_t n) {
  if (!HasF16MmaDevice(arch)) return {};
  const std::uint64_t values = k * n;
  if (values < kSmallestMeasured || values > kLargestMeasured) return {};
  // Each class ends at its largest measured size, so an unmeasured size
  // within the span takes the next larger measured one's crossover.
  int rows = 768;
  if (values <= kSmallestMeasured) {
    rows = 64;
  } else if (values <= kMiddleMeasured) {
    rows = 192;
  }
  // Blackwell-class (kHwFp4) unfused range: the smallest class to 128 rows.
  if ((execution::FeaturesForArch(arch) & execution::kHwFp4) != 0U && rows == 64) {
    return {.reconstruct = 64, .fused = 129};
  }
  return {.reconstruct = rows, .fused = rows};
}

ReconstructCrossover DeviceCrossoverLeast(std::uint32_t arch) {
  ReconstructCrossover least{.reconstruct = kMaxRows + 1, .fused = kMaxRows + 1};
  for (const auto& at : DeviceCrossovers(arch)) {
    least.reconstruct = std::min(least.reconstruct, at.reconstruct);
    least.fused = std::min(least.fused, at.fused);
  }
  return least;
}

int DeviceCrossoverMost(std::uint32_t arch) {
  int most = 0;
  for (const auto& at : DeviceCrossovers(arch)) most = std::max(most, at.reconstruct);
  return most;
}

int DeviceUnfusedEnd(std::uint32_t arch) {
  int end = 0;
  for (const auto& at : DeviceCrossovers(arch))
    if (at.reconstruct < at.fused) end = std::max(end, at.fused);
  return end;
}

LinearPath DevicePath(std::uint32_t arch, int rows, std::uint64_t k, std::uint64_t n) {
  const ReconstructCrossover at = DeviceCrossover(arch, k, n);
  if (rows >= at.fused) return LinearPath::kReconstructFused;
  return rows >= at.reconstruct ? LinearPath::kReconstruct : LinearPath::kPacked;
}

std::vector<int> ReconstructSlices(int n) {
  std::vector<int> slices;
  for (int start = 0; start < n; start += kReconstructSliceColumns) {
    slices.push_back(std::min(kReconstructSliceColumns, n - start));
  }
  return slices;
}

std::uint64_t ReconstructScratchBytes(const Weights& weights) {
  if (weights.k < 0 || weights.n < 0) {
    return 0;
  }
  return Half(static_cast<std::uint64_t>(weights.k) *
              static_cast<std::uint64_t>(std::min(weights.n, kReconstructSliceColumns)));
}

std::expected<void, KernelFailure> CheckReconstructedScratch(const ReconstructedOperands& o,
                                                             bool fused) {
  if (o.m < 0 || o.weights.k < 0 || o.weights.n < 0) {
    return Rejected("negative dimensions");
  }
  const auto m = static_cast<std::uint64_t>(o.m);
  const Range x{"x", o.x, Half(m * static_cast<std::uint64_t>(o.weights.k))};
  const Range xh{"xh", fused ? 0 : o.xh,
                 fused ? 0 : Half(m * static_cast<std::uint64_t>(o.weights.k))};
  const Range w{"w", o.w, ReconstructScratchBytes(o.weights)};
  const Range y{"y", o.y,
                m * static_cast<std::uint64_t>(o.weights.n) *
                    static_cast<std::uint64_t>(OutputBytes(o.output))};
  if (auto disjoint = Disjoint(w, {x, xh, y}); !disjoint) {
    return disjoint;
  }
  if (auto disjoint = Disjoint(xh, {x, y}); !disjoint) {
    return disjoint;
  }
  const Range workspace{"workspace", o.workspace, o.workspace == 0 ? 0 : kReconWorkspaceBytes};
  if (auto disjoint = Disjoint(workspace, {x, xh, w, y}); !disjoint) {
    return disjoint;
  }
  // Nothing the path writes may hold a tensor it reads later: the weights
  // (read by every slice), and the bias (read last).
  const Range bias{"the bias", o.bias,
                   o.bias == 0 ? 0 : Half(static_cast<std::uint64_t>(o.weights.n))};
  for (const Range& written : {xh, w, y, workspace}) {
    if (auto disjoint = Disjoint(
            written, {TrellisRange(o.weights), SuhRange(o.weights), SvhRange(o.weights), bias});
        !disjoint) {
      return disjoint;
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckBiasApart(const LinearOperands& o, std::uint64_t bias,
                                                  std::uint64_t locks) {
  const Range range{"the bias", bias,
                    Half(static_cast<std::uint64_t>(o.weights.n < 0 ? 0 : o.weights.n))};
  return Disjoint(range,
                  {{"a_had", o.a_had, ScratchBytes(o)}, {"the lock area", locks, kLockBytes}});
}

namespace {
// The fused MoEs' weights and routing (MoeCoopOperands, MoeFusedOperands):
// their parts, inputs and output ranges, for the callers' scratch checks.
struct MoeRanges {
  std::array<StridedRange, 9> parts{};
  Range x, ids, weights, scale, g_bias, u_bias, d_bias, y;
};
template <class O>
std::expected<MoeRanges, KernelFailure> CheckMoeInputs(const O& o) {
  MoeRanges r;
  auto& parts = r.parts;
  if (o.act != 0 && o.act != 1 && o.act != 3 && o.act != 6)
    return Rejected("the fused MoE has SiLU, tanh GELU, swiglu_oai and swiglu_clamp only");
  const bool needs_limit = o.act == 3 || o.act == 6;
  if (!std::isfinite(o.act_limit) || (needs_limit && o.act_limit <= 0.0F) ||
      (!needs_limit && o.act_limit != 0.0F))
    return Rejected("the fused MoE activation limit is invalid");
  // Upstream's launch refusals (exl3_moe_coop_launch): whole 128-wide blocks.
  if (o.width < 128 || o.width % 128 != 0 || o.hidden < 128 || o.hidden % 128 != 0)
    return Rejected(std::format("a {} x {} expert MLP: the fused MoE takes multiples of 128",
                                o.width, o.hidden));
  const int lw = o.logical_width > 0 ? o.logical_width : o.width;
  const int lf = o.logical_hidden > 0 ? o.logical_hidden : o.hidden;
  if (lw < 1 || lw > o.width || lf < 1 || lf > o.hidden)
    return Rejected(
        std::format("logical {} x {} exceeds padded {} x {}", lw, lf, o.width, o.hidden));
  // gate and up [W, F], down [F, W], each per expert: trellis, suh, svh.
  static constexpr std::array<std::array<std::string_view, 3>, 3> kPartNames{{
      {"the gate trellis", "the gate suh", "the gate svh"},
      {"the up trellis", "the up suh", "the up svh"},
      {"the down trellis", "the down suh", "the down svh"},
  }};
  const auto extra = static_cast<std::uint64_t>(o.experts - 1);
  for (std::size_t j = 0; j < 3; ++j) {
    const bool down = j == 2;
    const Weights w{.trellis = o.trellis[j],
                    .suh = o.suh[j],
                    .svh = o.svh[j],
                    .k = down ? o.hidden : o.width,
                    .n = down ? o.width : o.hidden,
                    .bits = down ? o.bits_d : o.bits_gu,
                    .codebook = o.codebook,
                    .half_bit = down ? o.half_d : o.half_gu};
    if (auto checked = CheckWeights(w); !checked) return std::unexpected(checked.error());
    const std::array<std::uint64_t, 3> bytes{TrellisBytes(w), Half(static_cast<std::uint64_t>(w.k)),
                                             Half(static_cast<std::uint64_t>(w.n))};
    const std::array<std::uint64_t, 3> bases{o.trellis[j], o.suh[j], o.svh[j]};
    const std::array<std::uint64_t, 3> pitches{o.trellis_pitch[j], o.suh_pitch[j], o.svh_pitch[j]};
    const std::array<std::uint64_t, 3> alignment{16, 8, 8};
    for (std::size_t p = 0; p < 3; ++p) {
      if (o.experts > 1 && (pitches[p] < bytes[p] || pitches[p] % alignment[p] != 0))
        return Rejected(std::format("{}'s expert pitch {} is short or misaligned", kPartNames[j][p],
                                    pitches[p]));
      std::uint64_t span = 0;
      if (__builtin_mul_overflow(extra, pitches[p], &span) ||
          __builtin_add_overflow(span, bytes[p], &span))
        return Rejected(std::format("{}'s expert span overflows", kPartNames[j][p]));
      const Range all{kPartNames[j][p], bases[p], span};
      if (auto checked = CheckRange(all, alignment[p]); !checked)
        return std::unexpected(checked.error());
      parts[(3 * j) + p] = {all, bytes[p], o.experts > 1 ? pitches[p] : bytes[p]};
    }
  }
  for (std::size_t a = 0; a < parts.size(); ++a)
    for (std::size_t b = a + 1; b < parts.size(); ++b)
      if (StridedOverlap(parts[a], parts[b], o.experts))
        return Rejected(std::format("{} overlaps {}", parts[a].span.name, parts[b].span.name));

  const std::uint64_t ids_row = static_cast<std::uint64_t>(o.used) * 4U;
  if (o.tokens > 1 && (o.ids_stride < ids_row || o.ids_stride % 4 != 0 ||
                       o.weights_stride < ids_row || o.weights_stride % 4 != 0))
    return Rejected("a fused MoE routing operand has an invalid row pitch");
  std::uint64_t ids_bytes = 0;
  std::uint64_t weights_bytes = 0;
  const auto rows_before = static_cast<std::uint64_t>(o.tokens - 1);
  if (__builtin_mul_overflow(rows_before, o.tokens > 1 ? o.ids_stride : 0U, &ids_bytes) ||
      __builtin_add_overflow(ids_bytes, ids_row, &ids_bytes) ||
      __builtin_mul_overflow(rows_before, o.tokens > 1 ? o.weights_stride : 0U, &weights_bytes) ||
      __builtin_add_overflow(weights_bytes, ids_row, &weights_bytes))
    return Rejected("a fused MoE routing operand's span overflows");
  const auto w = static_cast<std::uint64_t>(lw);
  const auto f = static_cast<std::uint64_t>(lf);
  const auto t = static_cast<std::uint64_t>(o.tokens);
  const auto e = static_cast<std::uint64_t>(o.experts);
  const std::uint64_t b_elem = o.bias_f32 ? 4U : 2U;
  const Range x{"x", o.x, w * t * (o.x_is_f32 ? 4U : 2U)};
  const Range ids{"ids", o.ids, ids_bytes};
  const Range weights{"the routing weights", o.weights, weights_bytes};
  const Range scale{"the expert scale", o.scale, o.scale != 0 ? e * 4U : 0U};
  const Range g_bias{"the gate bias", o.g_bias, o.g_bias != 0 ? f * e * b_elem : 0U};
  const Range u_bias{"the up bias", o.u_bias, o.u_bias != 0 ? f * e * b_elem : 0U};
  const Range d_bias{"the down bias", o.d_bias, o.d_bias != 0 ? w * e * b_elem : 0U};
  const Range y{"y", o.y, w * t * 4U};
  for (const auto& [range, alignment] :
       {std::pair{x, 16U}, std::pair{ids, 4U}, std::pair{weights, 4U}, std::pair{y, 16U}})
    if (auto checked = CheckRange(range, alignment); !checked)
      return std::unexpected(checked.error());
  if (o.scale != 0)
    if (auto checked = CheckRange(scale, 4); !checked) return std::unexpected(checked.error());
  for (const auto& b : {g_bias, u_bias, d_bias})
    if (b.bytes != 0)
      if (auto checked = CheckRange(b, b_elem); !checked) return std::unexpected(checked.error());
  r.x = x;
  r.ids = ids;
  r.weights = weights;
  r.scale = scale;
  r.g_bias = g_bias;
  r.u_bias = u_bias;
  r.d_bias = d_bias;
  r.y = y;
  return r;
}
}  // namespace

std::expected<void, KernelFailure> CheckMoeCoop(const MoeCoopOperands& o) {
  if (o.experts < 1 || o.experts > kMaxRoutedExperts) {
    return Rejected(
        std::format("{} experts; the fused MoE takes 1 to {}", o.experts, kMaxRoutedExperts));
  }
  if (o.used < 1 || o.tokens < 1 || o.tokens > kMoeCoopMaxTokens ||
      o.slots_max < o.used * o.tokens || o.slots_max > kMoeCoopMaxSlots) {
    return Rejected(
        std::format("{} x {} slots in {}: the fused MoE takes 1 to {} tokens and at "
                    "most {} slots",
                    o.used, o.tokens, o.slots_max, kMoeCoopMaxTokens, kMoeCoopMaxSlots));
  }
  auto inputs = CheckMoeInputs(o);
  if (!inputs) return std::unexpected(inputs.error());
  const auto& [parts, x, ids, weights, scale, g_bias, u_bias, d_bias, y] = *inputs;
  const auto w = static_cast<std::uint64_t>(o.width);
  const auto f = static_cast<std::uint64_t>(o.hidden);
  const auto lw = static_cast<std::uint64_t>(o.logical_width > 0 ? o.logical_width : o.width);
  if (lw % 4U != 0U)
    return Rejected(
        std::format("logical width {}: the decode fused MoE requires a multiple of 4", lw));
  const auto t = static_cast<std::uint64_t>(o.tokens);
  const auto e = static_cast<std::uint64_t>(o.experts);
  const auto slots = static_cast<std::uint64_t>(o.used) * t;
  const auto rows = static_cast<std::uint64_t>(o.slots_max);
  const std::uint64_t table_count = (o.g_bias != 0 || o.u_bias != 0 || o.d_bias != 0) ? 12U : 9U;
  if (o.ctr_bytes == 0 || o.ctr_bytes % 4 != 0)
    return Rejected("the fused MoE's counters have no bytes");
  const std::array<Range, 11> scratch{{
      {"the pointer tables", o.tables, table_count * e * 8U},
      {"the compact ids", o.sel, slots * 4U},
      {"the compact weights", o.rw, slots * 4U},
      {"the F16 input", o.x_half, o.x_is_f32 ? lw * t * 2U : 0U},
      {"had_g", o.had_g, rows * w * 2U},
      {"had_u", o.had_u, rows * w * 2U},
      {"gu_g", o.gu_g, rows * f * 4U},
      {"gu_u", o.gu_u, rows * f * 4U},
      {"act_out", o.act_out, rows * f * 2U},
      {"d_out", o.d_out, rows * w * 4U},
      {"the counters", o.ctr, o.ctr_bytes},
  }};
  for (const auto& piece : scratch) {
    if (piece.bytes == 0) continue;
    if (auto checked = CheckRange(piece, 16); !checked)
      return Rejected(std::format("fused MoE scratch: {}", checked.error().detail));
  }
  if (o.x_is_f32 && o.x_half == 0) return Rejected("the fused MoE's F32 input has no F16 scratch");
  // Everything the call writes (y and its scratch) overlaps nothing else
  // it reads or writes.
  std::vector<Range> written(scratch.begin(), scratch.end());
  written.push_back(y);
  for (std::size_t a = 0; a < written.size(); ++a) {
    for (std::size_t b = a + 1; b < written.size(); ++b)
      if (Overlap(written[a], written[b]))
        return Rejected(std::format("{} overlaps {}", written[a].name, written[b].name));
    if (auto apart = Disjoint(written[a], {x, ids, weights, scale, g_bias, u_bias, d_bias}); !apart)
      return apart;
    for (const auto& part : parts)
      if (Overlap(written[a], part.span))
        return Rejected(std::format("{} overlaps {}", written[a].name, part.span.name));
  }
  return {};
}

std::expected<void, KernelFailure> CheckMoeFused(const MoeFusedOperands& o, std::uint64_t locks,
                                                 int scratch_tokens) {
  if (o.experts < 1 || o.experts > kMaxRoutedExperts) {
    return Rejected(
        std::format("{} experts; the fused MoE takes 1 to {}", o.experts, kMaxRoutedExperts));
  }
  if (o.used < 1 || o.used > 32 || o.tokens < 1 ||
      static_cast<std::int64_t>(o.used) * o.tokens > kMoeFusedMaxAssignments)
    return Rejected(
        std::format("{} x {} assignments: the fused prefill MoE takes 1 to 32 a token "
                    "and at most {}",
                    o.used, o.tokens, kMoeFusedMaxAssignments));
  if (o.groups < 1 || o.rows_max < 64 || o.rows_max % 64 != 0)
    return Rejected(
        std::format("{} groups of {} rows: the fused prefill MoE needs at least one "
                    "group of a multiple of 64 rows",
                    o.groups, o.rows_max));
  if (o.heavy_rows < 0)
    return Rejected(std::format("heavy-expert bound {}: 0 (none) or a row count", o.heavy_rows));
  auto inputs = CheckMoeInputs(o);
  if (!inputs) return std::unexpected(inputs.error());
  const auto& [parts, x, ids, weights, scale, g_bias, u_bias, d_bias, y] = *inputs;
  const auto w = static_cast<std::uint64_t>(o.width);
  const auto f = static_cast<std::uint64_t>(o.hidden);
  const auto lw = static_cast<std::uint64_t>(o.logical_width > 0 ? o.logical_width : o.width);
  const bool need_x_half = o.x_is_f32 || lw < w;
  const auto t = static_cast<std::uint64_t>(
      scratch_tokens > 0 && scratch_tokens < o.tokens ? scratch_tokens : o.tokens);
  const auto e = static_cast<std::uint64_t>(o.experts);
  const auto a = static_cast<std::uint64_t>(o.used) * t;
  const auto temp = static_cast<std::uint64_t>(o.groups) * static_cast<std::uint64_t>(o.rows_max);
  const bool has_any_prompt = o.prompt_xgu != 0 || o.prompt_xd != 0 || o.prompt_items != 0 ||
                              o.prompt_waves != 0 || o.prompt_counts != 0 || o.prompt_item_cap != 0;
  const bool has_all_prompt = o.prompt_xgu != 0 && o.prompt_xd != 0 && o.prompt_items != 0 &&
                              o.prompt_waves != 0 && o.prompt_counts != 0 && o.prompt_item_cap > 0;
  if (has_any_prompt && !has_all_prompt)
    return Rejected("the fused MoE's single-wave prompt scratch is partial");
  const bool prompt_capable =
      has_all_prompt && o.experts <= kPromptMaxExperts &&
      (o.codebook == format::Codebook::kMcg || o.codebook == format::Codebook::kMul1);
  if (o.fp8_prefill && !prompt_capable)
    return Rejected(
        "FP8 prefill MoE requires prompt scratch and a supported codebook/expert count");
  const bool has_any_temp = o.state_g != 0 || o.state_u != 0 || o.interm_g != 0 || o.interm_u != 0;
  const bool need_temp = !prompt_capable || has_any_temp;
  const bool need_slots = !prompt_capable || o.heavy_rows > 0 || o.slots != 0;
  // exl3_moe_kernel indexes the F16 input (token * W) and the temp buffers
  // (group * rows_max * max(W, F)) in int.
  if (w * t > static_cast<std::uint64_t>(INT32_MAX) ||
      (need_temp && temp * std::max(w, f) > static_cast<std::uint64_t>(INT32_MAX)))
    return Rejected("the fused prefill MoE's int indexing would overflow at these sizes");
  const auto item_cap = static_cast<std::uint64_t>(o.prompt_item_cap);
  const auto xgu_bytes =
      MoeFusedPromptXguBytes(static_cast<int>(t), o.used, o.width, o.fp8_prefill);
  const auto xd_bytes = MoeFusedPromptXdBytes(static_cast<int>(t), o.used, o.hidden, o.fp8_prefill);
  const auto min_items = (a + (63U * std::min(a, e))) / 64U;
  if (has_all_prompt && item_cap < min_items)
    return Rejected(
        std::format("fused MoE prompt_item_cap {} is below minimum {}", item_cap, min_items));
  const std::array<Range, 18> scratch{{
      {"the pointer tables", o.tables, 9U * e * 8U},
      {"the expert counts", o.count, (e + 1U) * 8U},
      {"the expert slots", o.slot_base, e * 8U},
      {"the sorted tokens", o.token_sorted, a * 8U},
      {"the sorted weights", o.weight_sorted, a * 2U},
      {"the assignment slots", o.slot_of, a * 4U},
      {"the expert order", o.order, o.order != 0 ? e * 4U : 0U},
      {"the F16 input", o.x_half, need_x_half ? w * t * 2U : 0U},
      {"state_g", o.state_g, need_temp ? temp * w * 2U : 0U},
      {"state_u", o.state_u, need_temp ? temp * w * 2U : 0U},
      {"interm_g", o.interm_g, need_temp ? temp * f * 2U : 0U},
      {"interm_u", o.interm_u, need_temp ? temp * f * 2U : 0U},
      {"the slots", o.slots, need_slots ? a * w * 2U : 0U},
      {"prompt_xgu", o.prompt_xgu, has_all_prompt ? xgu_bytes : 0U},
      {"prompt_xd", o.prompt_xd, has_all_prompt ? xd_bytes : 0U},
      {"prompt_items", o.prompt_items, has_all_prompt ? item_cap * 16U : 0U},
      {"prompt_waves", o.prompt_waves, has_all_prompt ? 256U : 0U},
      {"prompt_counts", o.prompt_counts, has_all_prompt ? 256U : 0U},
  }};
  for (const auto& piece : scratch) {
    if (piece.bytes == 0) continue;
    if (auto checked = CheckRange(piece, 16); !checked)
      return Rejected(std::format("fused MoE scratch: {}", checked.error().detail));
  }
  if (need_x_half && o.x_half == 0)
    return Rejected("the fused MoE's F32/padded input has no F16 scratch");
  const Range lock_area{"the lock area", locks, kLockBytes};
  if (auto checked = CheckRange(lock_area, 16); !checked) return checked;
  std::vector<Range> written(scratch.begin(), scratch.end());
  written.push_back(y);
  written.push_back(lock_area);
  for (std::size_t i = 0; i < written.size(); ++i) {
    for (std::size_t j = i + 1; j < written.size(); ++j)
      if (Overlap(written[i], written[j]))
        return Rejected(std::format("{} overlaps {}", written[i].name, written[j].name));
    if (auto apart = Disjoint(written[i], {x, ids, weights, scale, g_bias, u_bias, d_bias}); !apart)
      return apart;
    for (const auto& part : parts)
      if (Overlap(written[i], part.span))
        return Rejected(std::format("{} overlaps {}", written[i].name, part.span.name));
  }
  return {};
}

bool IsValidMul1K2(int k2) {
  switch (k2) {
    case 2:
    case 3:
    case 4:
    case 5:
    case 6:
    case 7:
    case 8:
    case 10:
    case 12:
    case 14:
    case 16:
      return true;
    default:
      return false;
  }
}

std::expected<void, KernelFailure> CheckMixedMul1Rates(std::span<const std::uint8_t> g,
                                                       std::span<const std::uint8_t> u,
                                                       std::span<const std::uint8_t> d,
                                                       bool require_gu_equal) {
  if (g.empty() || g.size() != u.size() || g.size() != d.size())
    return Rejected("mixed EXL3 mul1: invalid or mismatched expert K2 span sizes");
  for (std::size_t e = 0; e < g.size(); ++e) {
    if (!IsValidMul1K2(g[e]) || !IsValidMul1K2(u[e]) || !IsValidMul1K2(d[e]))
      return Rejected(std::format("mixed EXL3 mul1: unsupported K2 ({}, {}, {}) at expert {}", g[e],
                                  u[e], d[e], e));
    if (require_gu_equal && g[e] != u[e])
      return Rejected(std::format(
          "mixed EXL3 PromptMoE: unequal gate/up K2 ({} != {}) at expert {}", g[e], u[e], e));
  }
  return {};
}

std::expected<void, KernelFailure> CheckMoeCoopMixed(const MoeCoopMixedOperands& o) {
  if (o.experts < 1 || o.experts > kMaxRoutedExperts || o.tokens < 1 ||
      o.tokens > kMoeCoopMaxTokens || o.used < 1 || o.used > 32)
    return Rejected("mixed EXL3 MoeCoop: invalid expert/token/used count");
  if (o.width < kHadamardBlock || o.hidden < kHadamardBlock || o.width > kMaxDimension ||
      o.hidden > kMaxDimension || o.width % kHadamardBlock != 0 || o.hidden % kHadamardBlock != 0)
    return Rejected("mixed EXL3 MoeCoop: width and hidden must be multiples of 128");
  const int lw = o.logical_width > 0 ? o.logical_width : o.width;
  const int lf = o.logical_hidden > 0 ? o.logical_hidden : o.hidden;
  if (lw < 1 || lw > o.width || lw % 4 != 0 || lf < 1 || lf > o.hidden)
    return Rejected("mixed EXL3 MoeCoop: invalid logical dimensions");
  if (o.act != 0 && o.act != 1 && o.act != 3 && o.act != 6)
    return Rejected("mixed EXL3 MoeCoop: unsupported activation");
  const std::uint64_t slots =
      static_cast<std::uint64_t>(o.tokens) * static_cast<std::uint64_t>(o.used);
  if (o.slots_max < static_cast<int>(slots) || o.slots_max > kMoeCoopMaxSlots)
    return Rejected("mixed EXL3 MoeCoop: invalid slots_max");
  for (int j = 0; j < 3; ++j) {
    if (o.trellis_ptrs[j] == 0 || o.suh_ptrs[j] == 0 || o.svh_ptrs[j] == 0 || o.expert_k2[j] == 0)
      return Rejected("mixed EXL3 MoeCoop: missing per-expert pointer table or K2 array");
    if (o.trellis_ptrs[j] % 8 != 0 || o.suh_ptrs[j] % 8 != 0 || o.svh_ptrs[j] % 8 != 0)
      return Rejected("mixed EXL3 MoeCoop: pointer table alignment");
  }
  if (o.expert_k2_host[0].size() != static_cast<std::size_t>(o.experts) ||
      o.expert_k2_host[1].size() != static_cast<std::size_t>(o.experts) ||
      o.expert_k2_host[2].size() != static_cast<std::size_t>(o.experts))
    return Rejected("mixed EXL3 MoeCoop: host K2 spans required and must match experts");
  if (auto ok = CheckMixedMul1Rates(o.expert_k2_host[0], o.expert_k2_host[1], o.expert_k2_host[2],
                                    /*require_gu_equal=*/false);
      !ok)
    return ok;
  for (std::size_t j = 0; j < 3; ++j) {
    const int hint = j == 2 ? o.max_k2_d : o.max_k2_gu;
    if (hint != 0 &&
        std::ranges::any_of(o.expert_k2_host[j], [hint](int rate) { return rate > hint; }))
      return Rejected("mixed EXL3 MoeCoop: underestimated expert K2 maximum");
  }
  const std::uint64_t w = static_cast<std::uint64_t>(o.width);
  const std::uint64_t f = static_cast<std::uint64_t>(o.hidden);
  const std::uint64_t s = static_cast<std::uint64_t>(o.slots_max);
  const std::uint64_t t = static_cast<std::uint64_t>(o.tokens);
  const std::uint64_t e = static_cast<std::uint64_t>(o.experts);
  const std::uint64_t min_ctr_bytes =
      ((s * (f / 128U)) + (t * (w / 128U)) + 2U + (s + 1U) + s) * 4U;
  if (o.ctr_bytes < min_ctr_bytes)
    return Rejected(std::format("mixed EXL3 MoeCoop: counter scratch {} < {} bytes", o.ctr_bytes,
                                min_ctr_bytes));
  const Range x{"x", o.x, t * static_cast<std::uint64_t>(lw) * (o.x_is_f32 ? 4U : 2U)};
  const Range ids{"ids", o.ids, slots * 4U};
  const Range weights{"weights", o.weights, slots * 4U};
  const Range y{"y", o.y, t * static_cast<std::uint64_t>(lw) * 4U};
  const std::array<Range, 7> scratch{{
      {"had_g", o.had_g, s * w * 2U},
      {"had_u", o.had_u, s * w * 2U},
      {"gu_g", o.gu_g, s * f * 4U},
      {"gu_u", o.gu_u, s * f * 4U},
      {"act_out", o.act_out, s * f * 2U},
      {"d_out", o.d_out, s * w * 4U},
      {"ctr", o.ctr, o.ctr_bytes},
  }};
  const std::array<Range, 12> meta{{
      {"trellis_g", o.trellis_ptrs[0], e * 8U},
      {"trellis_u", o.trellis_ptrs[1], e * 8U},
      {"trellis_d", o.trellis_ptrs[2], e * 8U},
      {"suh_g", o.suh_ptrs[0], e * 8U},
      {"suh_u", o.suh_ptrs[1], e * 8U},
      {"suh_d", o.suh_ptrs[2], e * 8U},
      {"svh_g", o.svh_ptrs[0], e * 8U},
      {"svh_u", o.svh_ptrs[1], e * 8U},
      {"svh_d", o.svh_ptrs[2], e * 8U},
      {"k2_g", o.expert_k2[0], e},
      {"k2_u", o.expert_k2[1], e},
      {"k2_d", o.expert_k2[2], e},
  }};
  for (const Range& r : {x, y}) {
    if (auto ok = CheckRange(r, 16); !ok) return ok;
  }
  for (const Range& r : {ids, weights}) {
    if (auto ok = CheckRange(r, 4); !ok) return ok;
  }
  for (const Range& r : scratch) {
    if (auto ok = CheckRange(r, 16); !ok) return ok;
  }
  for (std::size_t i = 0; i < 9; ++i) {
    if (auto ok = CheckRange(meta[i], 8); !ok) return ok;
  }
  for (std::size_t i = 9; i < 12; ++i) {
    if (auto ok = CheckRange(meta[i], 1); !ok) return ok;
  }
  std::vector<Range> written(scratch.begin(), scratch.end());
  written.push_back(y);
  for (std::size_t i = 0; i < written.size(); ++i) {
    for (std::size_t j = i + 1; j < written.size(); ++j)
      if (Overlap(written[i], written[j]))
        return Rejected(
            std::format("mixed EXL3 MoeCoop: {} overlaps {}", written[i].name, written[j].name));
    if (auto ok = Disjoint(written[i], {x, ids, weights}); !ok) return ok;
    for (const Range& m : meta)
      if (Overlap(written[i], m))
        return Rejected(std::format("mixed EXL3 MoeCoop: {} overlaps {}", written[i].name, m.name));
  }
  return {};
}

std::expected<void, KernelFailure> CheckMoeFusedMixed(const MoeFusedMixedOperands& o) {
  if (o.experts < 1 || o.experts > kPromptMaxExperts || o.tokens < 1 || o.used < 1)
    return Rejected("mixed EXL3 PromptMoE: invalid expert/token/used count");
  if (o.width < kHadamardBlock || o.hidden < kHadamardBlock || o.width > kMaxDimension ||
      o.hidden > kMaxDimension || o.width % kHadamardBlock != 0 || o.hidden % kHadamardBlock != 0)
    return Rejected("mixed EXL3 PromptMoE: width and hidden must be multiples of 128");
  const int lw = o.logical_width > 0 ? o.logical_width : o.width;
  const int lf = o.logical_hidden > 0 ? o.logical_hidden : o.hidden;
  if (lw < 1 || lw > o.width || lf < 1 || lf > o.hidden)
    return Rejected("mixed EXL3 PromptMoE: invalid logical dimensions");
  if (o.act != 0 && o.act != 1 && o.act != 3 && o.act != 6)
    return Rejected("mixed EXL3 PromptMoE: unsupported activation");
  const std::uint64_t a = static_cast<std::uint64_t>(o.tokens) * static_cast<std::uint64_t>(o.used);
  const std::uint64_t e = static_cast<std::uint64_t>(o.experts);
  if (a > static_cast<std::uint64_t>(kMoeFusedMaxAssignments))
    return Rejected("mixed EXL3 PromptMoE: assignment count exceeds limit");
  const int min_items = static_cast<int>((a + (63U * std::min(a, e))) / 64U);
  if (o.prompt_item_cap < min_items || o.prompt_item_cap > 65535)
    return Rejected(std::format("mixed EXL3 PromptMoE: prompt_item_cap {} outside [{}, 65535]",
                                o.prompt_item_cap, min_items));
  for (int j = 0; j < 3; ++j) {
    if (o.expert_k2[j] == 0) return Rejected("mixed EXL3 PromptMoE: missing expert_k2 array");
  }
  if (o.expert_k2_host[0].size() != static_cast<std::size_t>(o.experts) ||
      o.expert_k2_host[1].size() != static_cast<std::size_t>(o.experts) ||
      o.expert_k2_host[2].size() != static_cast<std::size_t>(o.experts))
    return Rejected("mixed EXL3 PromptMoE: host K2 spans required and must match experts");
  if (auto ok = CheckMixedMul1Rates(o.expert_k2_host[0], o.expert_k2_host[1], o.expert_k2_host[2],
                                    /*require_gu_equal=*/true);
      !ok)
    return ok;
  const std::uint64_t t = static_cast<std::uint64_t>(o.tokens);
  const Range x{"x", o.x, t * static_cast<std::uint64_t>(o.width) * 2U};
  const Range y{"y", o.y, t * static_cast<std::uint64_t>(lw) * 4U};
  const Range count{"count", o.count, (e + 1U) * 8U};
  const Range slot_base{"slot_base", o.slot_base, e * 8U};
  const Range token_sorted{"token_sorted", o.token_sorted, a * 8U};
  const Range weight_sorted{"weight_sorted", o.weight_sorted, a * 2U};
  const Range tables{"tables", o.tables, 9U * e * 8U};
  const Range order{"order", o.order, o.order != 0 ? e * 4U : 0U};
  const std::array<Range, 3> k2_ranges{{
      {"k2_g", o.expert_k2[0], e},
      {"k2_u", o.expert_k2[1], e},
      {"k2_d", o.expert_k2[2], e},
  }};
  const std::array<Range, 5> scratch{{
      {"prompt_xgu", o.prompt_xgu, MoeFusedPromptXguBytes(o.tokens, o.used, o.width)},
      {"prompt_xd", o.prompt_xd, MoeFusedPromptXdBytes(o.tokens, o.used, o.hidden)},
      {"prompt_items", o.prompt_items, static_cast<std::uint64_t>(o.prompt_item_cap) * 16U},
      {"prompt_waves", o.prompt_waves, 256U},
      {"prompt_counts", o.prompt_counts, 256U},
  }};
  for (const Range& r : {x, y, tables}) {
    if (auto ok = CheckRange(r, 16); !ok) return ok;
  }
  for (const Range& r : {count, slot_base, token_sorted}) {
    if (auto ok = CheckRange(r, 8); !ok) return ok;
  }
  if (auto ok = CheckRange(weight_sorted, 2); !ok) return ok;
  if (o.order != 0) {
    if (auto ok = CheckRange(order, 4); !ok) return ok;
  }
  for (const Range& r : k2_ranges) {
    if (auto ok = CheckRange(r, 1); !ok) return ok;
  }
  for (const Range& r : scratch) {
    if (auto ok = CheckRange(r, 16); !ok) return ok;
  }
  std::vector<Range> written(scratch.begin(), scratch.end());
  written.push_back(y);
  for (std::size_t i = 0; i < written.size(); ++i) {
    for (std::size_t j = i + 1; j < written.size(); ++j)
      if (Overlap(written[i], written[j]))
        return Rejected(
            std::format("mixed EXL3 PromptMoE: {} overlaps {}", written[i].name, written[j].name));
    if (auto ok = Disjoint(written[i], {x, count, slot_base, token_sorted, weight_sorted, tables});
        !ok)
      return ok;
    if (o.order != 0 && Overlap(written[i], order))
      return Rejected(std::format("mixed EXL3 PromptMoE: {} overlaps order", written[i].name));
    for (const Range& k2 : k2_ranges)
      if (Overlap(written[i], k2))
        return Rejected(
            std::format("mixed EXL3 PromptMoE: {} overlaps {}", written[i].name, k2.name));
  }
  return {};
}

}  // namespace llmp::kernels::exl3
