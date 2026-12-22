// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/state_contract.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/sha256.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"

namespace llmp::model {
namespace {

using Item = StateLayoutDerived::Item;

std::unexpected<std::string> Refused(std::string what) { return std::unexpected(std::move(what)); }

std::optional<std::uint64_t> Mul(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  if (__builtin_mul_overflow(a, b, &out)) return std::nullopt;
  return out;
}
std::optional<std::uint64_t> Add(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  if (__builtin_add_overflow(a, b, &out)) return std::nullopt;
  return out;
}
// `x` rounded up to a multiple of `to` (to > 0); none on overflow.
std::optional<std::uint64_t> Pad(std::uint64_t x, std::uint64_t to) {
  const auto up = Add(x, to - 1);
  if (!up) return std::nullopt;
  return *up / to * to;
}
std::uint64_t CeilDiv(std::uint64_t x, std::uint64_t by) {
  return (x / by) + (x % by != 0 ? 1U : 0U);
}

// A tensor's cells at this context and chunk bound.
// `reread`: a ring a later layer of its stage shares (shared_in_stage),
// which reads it after its owner stores the whole chunk, so it holds a
// chunk's rows beside its window.
std::optional<std::uint64_t> CellsOf(const StateTensorContract& t, std::uint32_t context,
                                     std::uint32_t max_rows, std::uint32_t span_rows,
                                     bool reread = false) {
  switch (t.cells) {
    case CellRule::kPerPosition: {
      const auto padded = Pad(context, t.cell_pad);
      if (!padded || t.read_block == 0) return padded;
      const auto blocks = Pad(context, t.read_block);
      if (!blocks) return std::nullopt;
      return *blocks <= *padded ? padded : Pad(*blocks, t.cell_pad);
    }
    case CellRule::kRing:
      // A chunked ring holds two chunks (ChunkReadOf), and always a chunk's
      // rows beside its window. A plain one holds its window and a bounded
      // slack (RingW): a chunk past it attends in sub-segments
      // (RingSubRows), so decode reads stay window-sized whatever the chunk.
      if (t.chunked) {
        return Pad(std::min<std::uint64_t>(
                       context, std::max<std::uint64_t>(2 * std::uint64_t{t.window},
                                                        std::uint64_t{t.window} + max_rows)),
                   t.cell_pad);
      }
      return Pad(std::min<std::uint64_t>(
                     context, std::uint64_t{t.window} + (reread || !t.sub_segments
                                                             ? max_rows
                                                             : RingSlackRows(max_rows, span_rows))),
                 t.cell_pad);
    case CellRule::kPerBlock:
      if (t.basis == BlockBasis::kPositions) {
        return Pad(std::max<std::uint64_t>(1, CeilDiv(context, t.block_ratio)), t.cell_pad);
      } else {
        const auto read = Pad(context, t.cell_pad);
        if (!read) return std::nullopt;
        const auto blocks = Pad(context, t.block_ratio);
        if (!blocks) return std::nullopt;
        const auto span = *blocks <= *read ? read : Pad(*blocks, t.cell_pad);
        if (!span) return std::nullopt;
        return CeilDiv(*span, t.block_ratio);
      }
    case CellRule::kFixed:
      return t.fixed_cells;
    case CellRule::kPerRow:
      return std::uint64_t{max_rows} + t.row_carry;
    case CellRule::kPositionRing:
      return t.fixed_cells;
  }
  return std::nullopt;
}

std::optional<std::string> Invalid(const StateTensorContract& t) {
  if (t.cell_bytes == 0 || t.cell_pad == 0) return "a state tensor has no cell bytes or padding";
  // A numeric tensor's encoding is a state encoding (format::StateEncodings).
  if (!format::IsStateEncoding(t.encoding)) {
    return std::format("a state tensor's encoding ({}) is not a state encoding",
                       static_cast<std::uint16_t>(t.encoding));
  }
  if (t.mla_fp8_split && t.encoding != format::Encoding::kF8E4M3) {
    return "only an F8E4M3 state tensor uses split-precision MLA layout";
  }
  if (t.replayable && t.cells != CellRule::kPerPosition && t.cells != CellRule::kPerBlock) {
    return "replayable private state needs position or block cells";
  }
  // A dense encoding's cell holds whole elements; a block encoding's row
  // rule is the format layer's (format/tensor_format.h).
  const format::EncodingInfo& info = format::Info(t.encoding);
  if (info.block_elements == 1 && info.element_bits % 8 == 0 && info.element_bits != 0 &&
      t.cell_bytes % (info.element_bits / 8) != 0) {
    return "a state tensor's cell holds a partial element";
  }
  // A block encoding stored as GGML's blocks (every block state encoding):
  // a cell is whole blocks, so every range of cells starts at a block.
  const auto block_bytes = format::BlockBytes(t.encoding);
  if (info.block_elements > 1 && info.parts.empty() && block_bytes &&
      t.cell_bytes % *block_bytes != 0) {
    return "a state tensor's cell holds a partial block";
  }
  if (t.ring_reads_whole && t.cells != CellRule::kRing && t.cells != CellRule::kPositionRing) {
    return "only a ring reads whole";
  }
  if (t.dummy_last && t.cells != CellRule::kPerBlock) return "only a block tensor has a dummy row";
  if (t.partial_blocks && t.cells != CellRule::kPerBlock) {
    return "only a block tensor writes partial blocks";
  }
  if (t.window != 0 && t.cells != CellRule::kRing) {
    return "only a ring declares a window";
  }
  if (t.block_ratio != 0 && t.cells != CellRule::kPerBlock) {
    return "only a block tensor declares a block ratio";
  }
  if (t.read_block != 0 && t.cells != CellRule::kPerPosition) {
    return "only a per-position tensor declares a read block";
  }
  if (t.fixed_cells != 0 && t.cells != CellRule::kFixed && t.cells != CellRule::kPositionRing) {
    return "only fixed state or a position ring declares fixed cells";
  }
  if (t.chunked && t.cells != CellRule::kRing) return "only a ring is chunked";
  if (t.sub_segments && (t.cells != CellRule::kRing || t.chunked))
    return "only a plain window ring attends in sub-segments";
  if (t.row_carry != 0 && t.cells != CellRule::kPerRow) {
    return "only per-row state declares a row carry";
  }
  switch (t.cells) {
    case CellRule::kRing:
      if (t.window == 0) return "a ring has no window";
      return std::nullopt;
    case CellRule::kPositionRing:
      if (t.fixed_cells == 0) return "a position ring has no cells";
      return std::nullopt;
    case CellRule::kPerBlock:
      if (t.block_ratio == 0) return "a block tensor has no ratio";
      return std::nullopt;
    case CellRule::kFixed:
      if (t.fixed_cells == 0) return "fixed state has no cells";
      return std::nullopt;
    case CellRule::kPerPosition:
    case CellRule::kPerRow:
      return std::nullopt;
  }
  return "an unknown cell rule";
}

bool Valid(const StateLayoutDerived& layout) {
  return layout.context != 0 && layout.max_rows != 0 && layout.max_rows <= layout.context &&
         std::has_single_bit(layout.tensor_align) && layout.tensor_align >= 256 &&
         (layout.extent == 0 || (std::has_single_bit(layout.extent) && layout.extent >= 256));
}

bool AlignValid(std::uint32_t align) { return align != 0 && align % 256 == 0; }

// Cells a state of `positions` reads of one tensor (dummy row aside).
std::uint64_t UsedCells(const StateLayoutDerived& layout, const Item& item, std::uint32_t positions,
                        std::uint32_t align) {
  const StateTensorContract& t = item.contract;
  // Read alignment cannot overflow 64 bits from 32-bit operands.
  const std::uint64_t aligned = CeilDiv(positions, align) * align;
  switch (t.cells) {
    case CellRule::kPerPosition: {
      const std::uint64_t need =
          t.read_block != 0 ? CeilDiv(aligned, t.read_block) * t.read_block : aligned;
      return std::min(item.cells, need);
    }
    case CellRule::kRing:
      return t.ring_reads_whole ? item.cells : std::min(item.cells, aligned);
    case CellRule::kPerBlock:
      if (t.basis == BlockBasis::kPositions) {
        const std::uint64_t pad =
            std::max<std::uint64_t>(t.cell_pad, CeilDiv(align, t.block_ratio));
        const std::uint64_t blocks = std::max<std::uint64_t>(1, CeilDiv(positions, t.block_ratio));
        return std::min(item.cells, CeilDiv(blocks, pad) * pad);
      } else {
        const std::uint64_t base = CeilDiv(layout.context, t.cell_pad) * t.cell_pad;
        const std::uint64_t need = CeilDiv(layout.context, t.block_ratio) * t.block_ratio;
        const std::uint64_t padded = need <= base ? base : CeilDiv(need, t.cell_pad) * t.cell_pad;
        return std::min(item.cells, CeilDiv(std::min(padded, aligned), t.block_ratio));
      }
    case CellRule::kFixed:
    case CellRule::kPerRow:
    case CellRule::kPositionRing:
      return item.cells;
  }
  return item.cells;
}

StateRange Cells(const Item& item, std::uint64_t first, std::uint64_t count) {
  return {.offset = item.offset + (first * item.contract.cell_bytes),
          .bytes = count * item.contract.cell_bytes};
}
StateRange Whole(const Item& item) { return {.offset = item.offset, .bytes = item.bytes}; }
StateRange Dummy(const Item& item) { return Cells(item, item.cells - 1, 1); }

std::optional<std::string> ChunkInvalid(const StateLayoutDerived& layout, std::uint32_t past,
                                        std::uint32_t rows) {
  if (!Valid(layout) || rows == 0 || rows > layout.max_rows || past > layout.context ||
      rows > layout.context - past) {
    return "a state write is out of bounds";
  }
  return std::nullopt;
}

}  // namespace

std::uint32_t RingSlackRows(std::uint32_t max_rows, std::uint32_t span_rows) {
  return std::min(max_rows, std::max(kRingSlackRows, span_rows));
}

std::vector<std::uint32_t> SubSegmentRows(const StateLayoutDerived& layout) {
  std::vector<std::uint32_t> out;
  for (const auto& item : layout.items) {
    const auto& t = item.contract;
    // A ring of the whole context never wraps, so it never splits.
    if (t.cells != CellRule::kRing || t.chunked || !t.sub_segments || item.cells >= layout.context)
      continue;
    if (const auto sub = RingSubRows(item.cells, t.window); sub != 0) out.push_back(sub);
  }
  std::ranges::sort(out);
  out.erase(std::ranges::unique(out).begin(), out.end());
  return out;
}

std::uint32_t RingSubRows(std::uint64_t capacity, std::uint32_t window) {
  if (window == 0 || capacity <= window) return 0;
  return static_cast<std::uint32_t>(
      std::min<std::uint64_t>(capacity - window, std::numeric_limits<std::uint32_t>::max()));
}

std::string_view KindName(StateKind kind) {
  switch (kind) {
    case StateKind::kKv:
      return "kv";
    case StateKind::kRing:
      return "ring";
    case StateKind::kCompressed:
      return "compressed";
    case StateKind::kIndex:
      return "index";
    case StateKind::kBlockKeys:
      return "block_keys";
    case StateKind::kRecurrent:
      return "recurrent";
    case StateKind::kConvolution:
      return "convolution";
    case StateKind::kCompressor:
      return "compressor";
    case StateKind::kDrafterRing:
      return "drafter_ring";
    case StateKind::kPrefixCache:
      return "prefix_cache";
    case StateKind::kFeatures:
      return "features";
  }
  return "unknown";
}

std::expected<std::uint64_t, std::string> CellBytes(Encoding encoding, std::uint64_t values) {
  if (!format::IsStateEncoding(encoding)) {
    return Refused(std::format("{} is not a state encoding", format::Info(encoding).name));
  }
  const auto shape = format::ShapeOf(std::span(&values, 1));
  if (values == 0 || !shape) {
    return Refused("a cell holds no values");
  }
  const format::TensorFormat cell{
      .encoding = encoding,
      .layout = encoding == Encoding::kNvfp4
                    ? format::Layout::kGgmlNvfp4Blocks
                    : (format::Info(encoding).quantized ? format::Layout::kGgmlBlocks
                                                        : format::Layout::kDense),
      .shape = *shape};
  const auto bytes = format::RowBytes(cell, format::PartRole::kData);
  if (!bytes) {
    return Refused(std::format("{} values of {}: {}", values, format::Info(encoding).name,
                               format::FormatErrorName(bytes.error())));
  }
  return *bytes;
}

bool GrowsWithPositions(const StateTensorContract& t) {
  switch (t.cells) {
    case CellRule::kPerPosition:
    case CellRule::kPerBlock:
      return true;
    case CellRule::kRing:
      return !t.ring_reads_whole;
    case CellRule::kFixed:
    case CellRule::kPerRow:
    case CellRule::kPositionRing:
      return false;
  }
  return false;
}

namespace {

// Layout's and ExtentLayout's placement: every tensor at `tensor_align`
// (extent 0), or by ExtentLayout's per-tensor rule.
std::expected<StateLayoutDerived, std::string> Place(
    std::span<const std::pair<std::uint32_t, StateContract>> per_layer, std::uint32_t context,
    std::uint32_t max_rows, std::uint64_t tensor_align, std::uint64_t extent,
    std::uint32_t span_rows) {
  StateLayoutDerived s;
  s.context = context;
  s.max_rows = max_rows;
  s.span_rows = span_rows;
  s.tensor_align = tensor_align;
  s.extent = extent;
  if (!Valid(s)) {
    return Refused(
        std::format("no state layout for {} positions in chunks of {}, aligned to {} (extent {})",
                    context, max_rows, tensor_align, extent));
  }
  std::uint64_t end = 0;  // the last item's end (the rule's cursor)
  for (const auto& [layer, contract] : per_layer) {
    for (std::uint32_t i = 0; i < contract.tensors.size(); ++i) {
      const StateTensorContract& t = contract.tensors[i];
      if (auto bad = Invalid(t)) {
        return Refused(std::format("layer {} state {}: {}", layer, t.name, *bad));
      }
      if (t.bank_with_previous && (i == 0 || s.items.empty() || s.items.back().layer != layer ||
                                   s.items.back().tensor != i - 1)) {
        return Refused(std::format("layer {} state {} continues no tensor before it in its layer",
                                   layer, t.name));
      }
      if (t.borrowed_from_target && t.shared_in_stage) {
        return Refused(std::format("layer {} state {} is both borrowed and shared", layer, t.name));
      }
      if (t.borrowed_from_target) {
        s.borrowed.push_back({.layer = layer, .tensor = i, .contract = t});
        continue;
      }
      if (t.shared_in_stage) {
        // The owner: an earlier layer's owned tensor of this name and
        // geometry (placed already: layers are in order).
        // Every field but the two that make it a reader: a later contract
        // field cannot slip past the match.
        StateTensorContract as_owner = t;
        as_owner.shared_in_stage = false;
        as_owner.shared_layer = 0;
        const auto owner = std::ranges::find_if(s.items, [&](const Item& item) {
          StateTensorContract want = as_owner;
          want.bank_with_previous = item.contract.bank_with_previous;
          return item.layer == t.shared_layer && item.contract == want;
        });
        if (t.shared_layer >= layer || owner == s.items.end() || t.target_writes ||
            t.bank_with_previous) {
          return Refused(std::format(
              "layer {} state {} shares no earlier layer's tensor of its geometry (layer {})",
              layer, t.name, t.shared_layer));
        }
        s.shared.push_back({.layer = layer,
                            .tensor = i,
                            .contract = t,
                            .item = static_cast<std::size_t>(owner - s.items.begin())});
        continue;
      }
      const bool reread = std::ranges::any_of(per_layer, [&](const auto& other) {
        return other.first > layer && std::ranges::any_of(other.second.tensors, [&](const auto& o) {
                 return o.shared_in_stage && o.shared_layer == layer && o.name == t.name;
               });
      });
      const auto cells = CellsOf(t, context, max_rows, span_rows, reread);
      const auto bytes = cells ? Mul(*cells, t.cell_bytes) : std::nullopt;
      if (!bytes || *cells == 0) {
        return Refused(std::format("layer {} state {} has no cells or overflows", layer, t.name));
      }
      // Uniform: after the previous tensor's padded end, a bank's
      // continuation too (the reference layout pads every tensor alike;
      // Layout's doc). The rule: a bank's continuation exactly at its
      // predecessor's end (refused unless that is 256-byte aligned: no
      // gap), a growing tensor of an extent or more on an extent boundary,
      // any other packed at 256 bytes.
      if (extent != 0 && t.bank_with_previous && end % 256 != 0) {
        return Refused(std::format("layer {} state {} cannot start at its bank's unaligned end",
                                   layer, t.name));
      }
      // NOLINTBEGIN(readability-avoid-nested-conditional-operator): flat selection chain
      const auto offset = extent == 0                                 ? std::optional(s.bytes)
                          : t.bank_with_previous                      ? std::optional(end)
                          : *bytes >= extent && GrowsWithPositions(t) ? Pad(end, extent)
                                                                      : Pad(end, 256);
      // NOLINTEND(readability-avoid-nested-conditional-operator)
      const auto item_end = offset ? Add(*offset, *bytes) : std::nullopt;
      const auto next = item_end ? Pad(*item_end, tensor_align) : std::nullopt;
      if (!next) {
        return Refused(std::format("layer {} state {} overflows", layer, t.name));
      }
      s.items.push_back({.layer = layer,
                         .tensor = i,
                         .contract = t,
                         .cells = *cells,
                         .offset = *offset,
                         .bytes = *bytes});
      end = *item_end;
      s.bytes = *next;
    }
  }
  return s;
}

}  // namespace

std::expected<StateLayoutDerived, std::string> Layout(
    std::span<const std::pair<std::uint32_t, StateContract>> per_layer, std::uint32_t context,
    std::uint32_t max_rows, std::uint64_t tensor_align, std::uint32_t span_rows) {
  return Place(per_layer, context, max_rows, tensor_align, 0, span_rows);
}

std::expected<StateLayoutDerived, std::string> ExtentLayout(
    std::span<const std::pair<std::uint32_t, StateContract>> per_layer, std::uint32_t context,
    std::uint32_t max_rows, std::uint64_t extent, std::uint32_t span_rows) {
  if (extent < 256 || !std::has_single_bit(extent)) {
    return Refused(std::format("no state layout over extents of {} bytes", extent));
  }
  return Place(per_layer, context, max_rows, 256, extent, span_rows);
}

std::optional<StateBankSpan> ContiguousStateSpan(const StateLayoutDerived& layout,
                                                 std::span<const StateSlice> slices) {
  if (!Valid(layout) || slices.empty()) return std::nullopt;
  StateBankSpan bank;
  std::uint64_t end = 0;
  for (std::size_t i = 0; i < slices.size(); ++i) {
    const auto& slice = slices[i];
    if (slice.cells == 0 || slice.layer != slices.front().layer) return std::nullopt;
    for (std::size_t j = 0; j < i; ++j) {
      if (slices[j].tensor == slice.tensor) return std::nullopt;
    }
    if (std::ranges::any_of(layout.borrowed, [&](const auto& other) {
          return other.layer == slice.layer && other.tensor == slice.tensor;
        }))
      return std::nullopt;
    const Item* item = nullptr;
    for (const auto& candidate : layout.items) {
      if (candidate.layer != slice.layer || candidate.tensor != slice.tensor) continue;
      if (item != nullptr) return std::nullopt;
      item = &candidate;
    }
    if (item == nullptr || item->contract.borrowed_from_target || Invalid(item->contract) ||
        slice.first > item->cells || slice.cells > item->cells - slice.first) {
      return std::nullopt;
    }
    const auto size = Mul(item->cells, item->contract.cell_bytes);
    const auto item_end = Add(item->offset, item->bytes);
    if (!size || *size != item->bytes || !item_end || *item_end > layout.bytes) return std::nullopt;
    // A short slice must not conceal overlapping owned allocations. Distinct
    // StateRefs are independent mutation roots only when their full items are.
    for (const auto& other : layout.items) {
      const auto other_end = Add(other.offset, other.bytes);
      if (!other_end || *other_end > layout.bytes) return std::nullopt;
      if (&other != item && other.offset < *item_end && item->offset < *other_end)
        return std::nullopt;
    }
    const auto delta = Mul(slice.first, item->contract.cell_bytes);
    const auto bytes = Mul(slice.cells, item->contract.cell_bytes);
    const auto start = delta ? Add(item->offset, *delta) : std::nullopt;
    const auto next = start && bytes ? Add(*start, *bytes) : std::nullopt;
    if (!next || *next > *item_end) return std::nullopt;
    if (i == 0) {
      bank.range.offset = *start;
      bank.encoding = item->contract.encoding;
      bank.cell_bytes = item->contract.cell_bytes;
    } else if (*start != end || item->contract.encoding != bank.encoding ||
               item->contract.cell_bytes != bank.cell_bytes) {
      return std::nullopt;
    }
    end = *next;
  }
  bank.range.bytes = end - bank.range.offset;
  return bank;
}

const StateLayoutDerived::Item* BorrowedItem(const StateLayoutDerived& target,
                                             const StateLayoutDerived::Borrowed& borrowed) {
  for (const Item& item : target.items) {
    if (item.layer == borrowed.contract.target_layer &&
        item.contract.name == borrowed.contract.name &&
        item.contract.cell_bytes == borrowed.contract.cell_bytes &&
        item.contract.encoding == borrowed.contract.encoding &&
        item.contract.kind == borrowed.contract.kind) {
      return &item;
    }
  }
  return nullptr;
}

std::optional<ChunkRead> ChunkReadOf(std::uint64_t past, std::uint64_t rows, std::uint32_t window,
                                     std::uint64_t capacity, std::uint32_t align) {
  if (window == 0 || align == 0 || rows == 0 || capacity > 2 * std::uint64_t{window} ||
      past > std::numeric_limits<std::uint64_t>::max() - rows)
    return std::nullopt;
  const std::uint64_t chunk = past / window;
  if (chunk == 0 || (past + rows - 1) / window != chunk) return std::nullopt;
  const std::uint64_t first = (chunk % 2) * std::uint64_t{window};
  // Below two chunks of cells no position has wrapped (the ring is the
  // context), so chunk 1 is the cells from `window` too.
  if (first >= capacity) return std::nullopt;
  const std::uint64_t live = past + rows - (chunk * window);
  const std::uint64_t aligned = CeilDiv(live, align) * align;
  return ChunkRead{.first = first, .count = std::min(aligned, capacity - first)};
}

std::uint64_t ChunkReadClass(const StateLayoutDerived& layout, std::uint64_t past,
                             std::uint64_t rows, std::uint32_t align) {
  std::uint64_t value = 0;
  for (const Item& item : layout.items) {
    if (!item.contract.chunked) continue;
    const auto read = ChunkReadOf(past, rows, item.contract.window, item.cells, align);
    // Every read distinct: a whole read, or its first cell and count.
    const std::uint64_t code = read ? ((read->first << 32U) ^ (read->count << 1U)) : 1;
    value = (value * 0x100000001b3ULL) ^ code;
  }
  return value;
}

bool ReadsFrozen(const StateLayoutDerived& layout) {
  return !layout.borrowed.empty() && std::ranges::all_of(layout.items, [](const Item& item) {
    return item.contract.target_writes;
  });
}

std::optional<std::uint64_t> ReadCellsBound(const StateLayoutDerived& layout) {
  if (layout.items.empty() && layout.borrowed.empty()) return std::nullopt;
  const auto reads_whole = [](const StateTensorContract& c) {
    return (c.kind == StateKind::kKv && !c.ring_reads_whole) || c.cells == CellRule::kPerPosition ||
           (c.cells == CellRule::kRing && !c.ring_reads_whole) ||
           (c.cells == CellRule::kPerBlock && c.basis == BlockBasis::kReadCells);
  };
  // A ring that "reads whole" still reads min(its cells, the read cells)
  // (a step's window read, mqa.cc), so it bounds the key at its layout's
  // cells; a borrowed one has none here, and keys the read cells whole.
  std::uint64_t bound = 0;
  const auto add = [&](const StateTensorContract& c, std::optional<std::uint64_t> cells) {
    if (reads_whole(c)) return false;
    if (c.cells == CellRule::kPositionRing) bound = std::max<std::uint64_t>(bound, c.fixed_cells);
    if (c.cells == CellRule::kRing) {
      if (!cells) return false;
      bound = std::max(bound, *cells);
    }
    return true;
  };
  for (const Item& item : layout.items)
    if (!add(item.contract, item.cells)) return std::nullopt;
  for (const auto& item : layout.borrowed)
    if (!add(item.contract, std::nullopt)) return std::nullopt;
  return bound;
}

const StateLayoutDerived::Item* FeatureTap(const StateLayoutDerived& layout) {
  const Item* found = nullptr;
  for (const Item& item : layout.items) {
    if (item.contract.kind != StateKind::kFeatures || !item.contract.target_writes ||
        (item.contract.cells != CellRule::kPositionRing &&
         item.contract.cells != CellRule::kPerRow)) {
      continue;
    }
    if (found != nullptr) return nullptr;
    found = &item;
  }
  return found;
}

namespace {
template <class Emit>
std::expected<void, std::string> EmitUsedRanges(const StateLayoutDerived& layout,
                                                std::uint32_t positions, std::uint32_t read_align,
                                                Emit emit) {
  if (!Valid(layout) || !AlignValid(read_align) || positions > layout.context)
    return Refused("used state is outside its layout");
  for (const Item& item : layout.items) {
    const std::uint64_t used = UsedCells(layout, item, positions, read_align);
    if (used != 0 && !emit(Cells(item, 0, used)))
      return Refused("used state exceeds its counted range storage");
    if (item.contract.dummy_last && used < item.cells && !emit(Dummy(item)))
      return Refused("used state exceeds its counted dummy storage");
  }
  return {};
}
}  // namespace
std::expected<std::vector<StateRange>, std::string> UsedThrough(const StateLayoutDerived& layout,
                                                                std::uint32_t positions,
                                                                std::uint32_t read_align) {
  if (!Valid(layout) || !AlignValid(read_align) || positions > layout.context)
    return Refused("used state is outside its layout");
  std::vector<StateRange> out;
  out.reserve(layout.items.size());
  auto result = EmitUsedRanges(layout, positions, read_align, [&](StateRange range) {
    out.push_back(range);
    return true;
  });
  if (!result) return Refused(result.error());
  return out;
}
std::expected<std::size_t, std::string> UsedRangeCount(const StateLayoutDerived& layout,
                                                       std::uint32_t positions,
                                                       std::uint32_t read_align) {
  std::size_t count = 0;
  auto result = EmitUsedRanges(layout, positions, read_align, [&](StateRange) {
    if (count == SIZE_MAX) return false;
    ++count;
    return true;
  });
  if (!result) return Refused(result.error());
  return count;
}
std::expected<void, std::string> UsedThroughInto(const StateLayoutDerived& layout,
                                                 std::uint32_t positions, std::uint32_t read_align,
                                                 std::span<StateRange> into) {
  std::size_t count = 0;
  auto result = EmitUsedRanges(layout, positions, read_align, [&](StateRange range) {
    if (count == into.size()) return false;
    into[count++] = range;
    return true;
  });
  if (!result) return result;
  if (count != into.size()) return Refused("used state range count/fill differs");
  return {};
}

std::expected<std::vector<StateRange>, std::string> ChunkWrites(const StateLayoutDerived& layout,
                                                                std::uint32_t past,
                                                                std::uint32_t rows) {
  if (auto bad = ChunkInvalid(layout, past, rows)) return Refused(*bad);
  std::vector<StateRange> out;
  for (const Item& item : layout.items) {
    const StateTensorContract& t = item.contract;
    switch (t.cells) {
      case CellRule::kPerPosition:
      case CellRule::kRing: {
        const std::uint64_t first = t.cells == CellRule::kRing ? past % item.cells : past;
        const std::uint64_t count = std::min<std::uint64_t>(rows, item.cells - first);
        out.push_back(Cells(item, first, count));
        if (count < rows) out.push_back(Cells(item, 0, rows - count));
        break;
      }
      case CellRule::kPerBlock: {
        const std::uint64_t first = past / t.block_ratio;
        const std::uint64_t last = std::min<std::uint64_t>(
            (std::uint64_t{past} + rows - 1) / t.block_ratio, item.cells - 1);
        if (first <= last) out.push_back(Cells(item, first, last - first + 1));
        if (t.dummy_last) out.push_back(Dummy(item));
        break;
      }
      case CellRule::kPositionRing: {
        if (rows >= item.cells) {
          out.push_back(Whole(item));
          break;
        }
        const std::uint64_t first = past % item.cells;
        const std::uint64_t count = std::min<std::uint64_t>(rows, item.cells - first);
        out.push_back(Cells(item, first, count));
        if (count < rows) out.push_back(Cells(item, 0, rows - count));
        break;
      }
      case CellRule::kFixed:
      case CellRule::kPerRow:
        out.push_back(Whole(item));
        break;
    }
  }
  return out;
}

namespace {

// Whether a verify in `scope` saves `item`'s writes; refused when it may
// not run at all.
std::expected<bool, std::string> Saves(const Item& item, VerifyScope scope) {
  const StateTensorContract& t = item.contract;
  if (scope.drafter && !t.target_writes) return false;  // the target's step never writes it
  switch (t.rollback) {
    case Rollback::kTruncate:
      // Only cells past the kept prefix may keep what the verify wrote:
      // never state it rewrites whole, nor a block the kept rows end in.
      if (t.cells == CellRule::kFixed) {
        return Refused(std::format("a verify rewrites layer {} state {} whole: it cannot truncate",
                                   item.layer, t.name));
      }
      if (t.partial_blocks) {
        return Refused(
            std::format("a verify writes layer {} state {}'s block "
                        "before it completes: it cannot truncate",
                        item.layer, t.name));
      }
      return false;  // never read past the kept prefix
    case Rollback::kCommit:
      if (!scope.commits) {
        return Refused(std::format("layer {} state {} needs a commit to keep a verify's rows",
                                   item.layer, t.name));
      }
      return false;  // not written by a verify
    case Rollback::kNone:
      return Refused(std::format("a verify writes layer {} state {}, which cannot roll back",
                                 item.layer, t.name));
    case Rollback::kSnapshot:
      // The snapshot's range copies move 16-byte multiples (a block
      // encoding's 34-byte cells cannot be saved cell by cell).
      if (t.cell_bytes % 16 != 0) {
        return Refused(std::format("layer {} state {}'s {}-byte cells are not saved by a verify",
                                   item.layer, t.name, t.cell_bytes));
      }
      if (t.cells == CellRule::kFixed && !scope.commits) {
        return Refused(
            std::format("a verify rewrites layer {} state {} whole, "
                        "and no commit rebuilds its kept rows",
                        item.layer, t.name));
      }
      // A partly written block restored holds none of the kept rows' part
      // either: the block they end in is the commit's to rebuild.
      if (t.partial_blocks && !scope.commits) {
        return Refused(
            std::format("a verify writes layer {} state {}'s blocks "
                        "before they complete, and no commit "
                        "rebuilds the kept rows' part",
                        item.layer, t.name));
      }
      return true;
  }
  return Refused("an unknown rollback");
}

// The rows a verify writes into a ring before it writes one cell twice
// (none for a tensor that is not a ring).
std::optional<std::uint64_t> RingRows(const Item& item) {
  const CellRule rule = item.contract.cells;
  if (rule != CellRule::kRing && rule != CellRule::kPositionRing) return std::nullopt;
  return item.cells;
}

}  // namespace

std::expected<StateWrites, std::string> WritesFor(const StateLayoutDerived& layout,
                                                  std::uint32_t past, std::uint32_t rows,
                                                  VerifyScope scope) {
  if (auto bad = ChunkInvalid(layout, past, rows)) return Refused(*bad);
  StateWrites out;
  out.rows.resize(rows);
  for (const Item& item : layout.items) {
    const auto saves = Saves(item, scope);
    if (!saves) return std::unexpected(saves.error());
    if (!*saves) continue;
    const StateTensorContract& t = item.contract;
    if (const auto ring = RingRows(item); ring && rows > *ring) {
      return Refused(std::format("a verify of {} rows writes layer {} state {}'s {} cells twice",
                                 rows, item.layer, t.name, *ring));
    }
    std::uint64_t completed = 0;
    for (std::uint32_t i = 0; i < rows; ++i) {
      const std::uint64_t position = std::uint64_t{past} + i;
      switch (t.cells) {
        case CellRule::kPerPosition:
          out.rows[i].push_back(Cells(item, position, 1));
          break;
        case CellRule::kRing:
        case CellRule::kPositionRing:
          out.rows[i].push_back(Cells(item, position % item.cells, 1));
          break;
        case CellRule::kPerRow:
          out.rows[i].push_back(Cells(item, std::uint64_t{t.row_carry} + i, 1));
          break;
        case CellRule::kPerBlock: {
          const std::uint64_t block = position / t.block_ratio;
          const bool completes = (position + 1) % t.block_ratio == 0;
          completed += completes ? 1 : 0;
          // The row completing a block writes it; with partial blocks, the
          // chunk's last row in each block too (its key is wrong once that
          // row is rejected).
          const bool writes =
              completes ||
              (t.partial_blocks && (i + 1 == rows || (position + 1) / t.block_ratio != block));
          if (writes && block < item.cells) out.rows[i].push_back(Cells(item, block, 1));
          break;
        }
        case CellRule::kFixed:
          break;
      }
    }
    if (t.cells == CellRule::kFixed) out.scratch.push_back(Whole(item));
    // Chunk feature taps reserve leading cells for the previous chunk's
    // tail. The runner carries those before the next target step, so a
    // discarded verify must restore them beside its component writes.
    if (t.cells == CellRule::kPerRow && t.target_writes && t.kind == StateKind::kFeatures &&
        t.row_carry != 0) {
      out.rows[0].push_back(Cells(item, 0, t.row_carry));
    }
    // The dummy row: written by a chunk that completes fewer blocks than
    // ceil(rows / ratio), each missing block a dummy into its last row.
    if (t.dummy_last && completed < CeilDiv(rows, t.block_ratio)) {
      out.scratch.push_back(Dummy(item));
    }
  }
  return out;
}

std::expected<SaveBound, std::string> VerifySaveBound(const StateLayoutDerived& layout,
                                                      std::uint32_t rows, VerifyScope scope) {
  // Its refusals are WritesFor's (bounds, rollbacks, rings).
  if (auto any = WritesFor(layout, 0, rows, scope); !any) return std::unexpected(any.error());
  SaveBound out;
  bool overflow = false;
  const auto add = [&](std::uint64_t ranges, std::uint64_t bytes) {
    // Each range's bytes rounded to 256, every sum and product checked.
    const auto rounded = Add(bytes, 255);
    const auto total = rounded ? Mul(ranges, *rounded / 256 * 256) : std::nullopt;
    const auto sum = total ? Add(out.bytes, *total) : std::nullopt;
    const std::uint64_t count = std::uint64_t{out.ranges} + ranges;
    if (!sum || ranges > std::numeric_limits<std::uint32_t>::max() ||
        count > std::numeric_limits<std::uint32_t>::max()) {
      overflow = true;
      return;
    }
    out.ranges = static_cast<std::uint32_t>(count);
    out.bytes = *sum;
  };
  for (const Item& item : layout.items) {
    const auto saves = Saves(item, scope);
    if (!saves || !*saves) continue;
    const StateTensorContract& t = item.contract;
    switch (t.cells) {
      case CellRule::kPerPosition:
      case CellRule::kRing:
      case CellRule::kPositionRing:
      case CellRule::kPerRow:
        add(rows, t.cell_bytes);
        if (t.cells == CellRule::kPerRow && t.target_writes && t.kind == StateKind::kFeatures &&
            t.row_carry != 0) {
          const auto tail = Mul(t.row_carry, t.cell_bytes);
          if (!tail) {
            overflow = true;
          } else {
            add(1, *tail);
          }
        }
        break;
      case CellRule::kPerBlock:
        // At most ceil(rows / ratio) blocks complete within `rows`
        // positions, and with partial blocks the last one besides; then
        // the dummy row.
        add(std::min<std::uint64_t>(item.cells,
                                    CeilDiv(rows, t.block_ratio) + (t.partial_blocks ? 1 : 0)),
            t.cell_bytes);
        if (t.dummy_last) add(1, t.cell_bytes);
        break;
      case CellRule::kFixed:
        add(1, item.bytes);
        break;
    }
  }
  if (overflow) return Refused("the verify's save bound overflows");
  return out;
}

std::uint32_t VerifyRowsBound(std::span<const StateLayoutDerived> stages) {
  std::uint64_t bound = std::numeric_limits<std::uint32_t>::max();
  for (std::size_t stage = 0; stage < stages.size(); ++stage) {
    const StateLayoutDerived& layout = stages[stage];
    bound = std::min<std::uint64_t>(bound, layout.max_rows);
    if (const auto subs = SubSegmentRows(layout); !subs.empty()) {
      bound = std::min<std::uint64_t>(bound, subs.front());
    }
    if (stage >= 1) {
      if (const Item* tap = FeatureTap(layout); tap != nullptr) {
        bound = std::min(bound, tap->cells);
      }
    }
    const VerifyScope scope{.commits = true, .drafter = stage >= 1};
    for (const Item& item : layout.items) {
      const auto ring = RingRows(item);
      if (!ring) continue;
      const auto saves = Saves(item, scope);
      if (saves && *saves) bound = std::min(bound, *ring);
    }
  }
  return static_cast<std::uint32_t>(bound);
}

std::expected<std::vector<StateRange>, std::string> CheckpointWrites(
    const StateLayoutDerived& layout, std::uint32_t positions) {
  if (!Valid(layout) || positions > layout.context) {
    return Refused("checkpoint writes are outside their layout");
  }
  std::vector<StateRange> out;
  for (const Item& item : layout.items) {
    const StateTensorContract& t = item.contract;
    std::uint64_t first = 0;
    if (t.cells == CellRule::kPerPosition) {
      first = positions;
    } else if (t.cells == CellRule::kPerBlock) {
      // A partly filled block is mutable; every chunk writes the dummy row.
      first = positions / t.block_ratio;
      if (t.dummy_last) out.push_back(Dummy(item));
    }
    first = std::min(first, item.cells);
    if (first < item.cells) out.push_back(Cells(item, first, item.cells - first));
  }
  return out;
}

namespace {

// Byte sets as ascending, merged, non-empty ranges.
std::vector<StateRange> Normalized(std::vector<StateRange> ranges) {
  std::erase_if(ranges, [](const StateRange& r) { return r.bytes == 0; });
  std::ranges::sort(ranges, {}, &StateRange::offset);
  std::vector<StateRange> out;
  for (const StateRange& r : ranges) {
    if (!out.empty() && r.offset <= out.back().offset + out.back().bytes) {
      out.back().bytes =
          std::max(out.back().offset + out.back().bytes, r.offset + r.bytes) - out.back().offset;
    } else {
      out.push_back(r);
    }
  }
  return out;
}

// a ∩ b (keep) or a − b (!keep) of two normalized sets.
std::vector<StateRange> Clip(std::span<const StateRange> a, std::span<const StateRange> b,
                             bool keep) {
  std::vector<StateRange> out;
  std::size_t j = 0;
  for (const StateRange& r : a) {
    std::uint64_t at = r.offset;
    const std::uint64_t end = r.offset + r.bytes;
    while (j < b.size() && b[j].offset + b[j].bytes <= at) ++j;
    for (std::size_t k = j; k < b.size() && b[k].offset < end && at < end; ++k) {
      const std::uint64_t from = std::max(at, b[k].offset);
      const std::uint64_t to = std::min(end, b[k].offset + b[k].bytes);
      if (keep) {
        out.push_back({.offset = from, .bytes = to - from});
      } else if (from > at) {
        out.push_back({.offset = at, .bytes = from - at});
      }
      at = to;
    }
    if (!keep && at < end) out.push_back({.offset = at, .bytes = end - at});
  }
  return out;
}

// The extents `list` names as bytes, the region's last one cut at its end.
std::vector<StateRange> ExtentBytes(const StateLayoutDerived& layout,
                                    std::span<const std::uint64_t> list) {
  std::vector<StateRange> out;
  for (const std::uint64_t e : list) {
    const std::uint64_t at = e * layout.extent;
    out.push_back({.offset = at, .bytes = std::min(layout.extent, layout.bytes - at)});
  }
  return Normalized(std::move(out));
}

std::uint64_t ExtentCount(const StateLayoutDerived& layout) {
  return CeilDiv(layout.bytes, layout.extent);
}

std::optional<std::string> SharingInvalid(const StateLayoutDerived& layout,
                                          std::uint32_t positions) {
  if (!Valid(layout) || layout.extent == 0 || positions > layout.context) {
    return "state sharing needs an extent layout and positions within its context";
  }
  return std::nullopt;
}

// Committed cells at `positions` (below it; whole blocks below it, the
// dummy row aside), and the cells holding no position below it.
struct Cut {
  std::vector<StateRange> committed;
  std::vector<StateRange> unwritten;
};
Cut CutAt(const StateLayoutDerived& layout, std::uint32_t positions) {
  Cut cut;
  for (const Item& item : layout.items) {
    const StateTensorContract& t = item.contract;
    std::uint64_t done = 0;
    std::uint64_t empty = 0;
    std::uint64_t cells = item.cells;
    if (t.cells == CellRule::kPerPosition) {
      done = std::min<std::uint64_t>(positions, cells);
      empty = done;
    } else if (t.cells == CellRule::kPerBlock) {
      cells -= t.dummy_last ? 1 : 0;
      done = std::min<std::uint64_t>(positions / t.block_ratio, cells);
      empty = std::min<std::uint64_t>(CeilDiv(positions, t.block_ratio), cells);
    } else {
      continue;
    }
    cut.committed.push_back(Cells(item, 0, done));
    cut.unwritten.push_back(Cells(item, empty, cells - empty));
  }
  cut.committed = Normalized(std::move(cut.committed));
  cut.unwritten = Normalized(std::move(cut.unwritten));
  return cut;
}

// Marks each extent a range touches.
void MarkExtents(const StateLayoutDerived& layout, std::span<const StateRange> ranges,
                 std::vector<bool>& marks) {
  for (const StateRange& r : ranges) {
    for (std::uint64_t e = r.offset / layout.extent; e <= (r.offset + r.bytes - 1) / layout.extent;
         ++e) {
      marks[e] = true;
    }
  }
}

}  // namespace

std::expected<std::vector<std::uint64_t>, std::string> ShareableExtents(
    const StateLayoutDerived& layout, std::uint32_t positions) {
  if (auto bad = SharingInvalid(layout, positions)) return Refused(*bad);
  auto writes = CheckpointWrites(layout, positions);
  if (!writes) return std::unexpected(writes.error());
  const Cut cut = CutAt(layout, positions);
  // Every other byte a tensor owns, every byte a later position writes,
  // and a replayable tensor whole (it may rewrite completed cells).
  std::vector<StateRange> owned;
  std::vector<StateRange> replayed;
  owned.reserve(layout.items.size());
  for (const Item& item : layout.items) {
    owned.push_back(Whole(item));
    if (item.contract.replayable) replayed.push_back(Whole(item));
  }
  std::vector<StateRange> blocked = Clip(Normalized(std::move(owned)), cut.committed, false);
  blocked.insert(blocked.end(), writes->begin(), writes->end());
  blocked.insert(blocked.end(), replayed.begin(), replayed.end());
  blocked = Normalized(std::move(blocked));
  std::vector<bool> holds(ExtentCount(layout));
  std::vector<bool> mixed(holds.size());
  MarkExtents(layout, cut.committed, holds);
  MarkExtents(layout, blocked, mixed);
  std::vector<std::uint64_t> out;
  for (std::uint64_t e = 0; e < holds.size(); ++e) {
    if (holds[e] && !mixed[e]) out.push_back(e);
  }
  return out;
}

std::expected<std::vector<StateRange>, std::string> ForkCopies(
    const StateLayoutDerived& layout, std::uint32_t positions,
    std::span<const std::uint64_t> footprint, std::span<const std::uint64_t> shared) {
  if (auto bad = SharingInvalid(layout, positions)) return Refused(*bad);
  const std::uint64_t count = ExtentCount(layout);
  const auto ordered = [count](std::span<const std::uint64_t> list) {
    return std::ranges::adjacent_find(list, std::greater_equal{}) == list.end() &&
           (list.empty() || list.back() < count);
  };
  if (!ordered(footprint) || !ordered(shared)) {
    return Refused("fork extents are not an ascending list within the region");
  }
  auto shareable = ShareableExtents(layout, positions);
  if (!shareable) return std::unexpected(shareable.error());
  if (!std::ranges::includes(footprint, shared) || !std::ranges::includes(*shareable, shared)) {
    return Refused("a fork shares an extent outside its footprint or not shareable");
  }
  auto used = UsedThrough(layout, positions);
  if (!used) return std::unexpected(used.error());
  const std::vector<StateRange> backed = ExtentBytes(layout, footprint);
  if (!Clip(Normalized(std::move(*used)), backed, false).empty()) {
    return Refused("a fork's footprint does not back its used state");
  }
  auto writes = CheckpointWrites(layout, positions);
  if (!writes) return std::unexpected(writes.error());
  Cut cut = CutAt(layout, positions);
  std::vector<StateRange> wanted = std::move(cut.committed);
  wanted.insert(wanted.end(), writes->begin(), writes->end());
  wanted = Clip(Normalized(std::move(wanted)), cut.unwritten, false);
  const std::vector<StateRange> mapped = ExtentBytes(layout, shared);
  return Clip(Clip(wanted, backed, true), mapped, false);
}

std::expected<CheckpointStateByteComparison, std::string> MeasureMutableVsWholePageStateBytes(
    const StateLayoutDerived& layout, std::uint32_t positions, std::uint64_t page_extent,
    std::uint64_t file_alignment) {
  if (page_extent == 0 || file_alignment == 0) {
    return Refused("invalid checkpoint extent or file alignment");
  }
  auto used_ranges = UsedThrough(layout, positions);
  if (!used_ranges) {
    return std::unexpected(used_ranges.error());
  }
  auto writes = CheckpointWrites(layout, positions);
  if (!writes) {
    return std::unexpected(writes.error());
  }
  std::vector<std::size_t> extent_indices;
  for (const auto& r : *used_ranges) {
    if (r.bytes == 0) continue;
    const auto first = static_cast<std::size_t>(r.offset / page_extent);
    const auto last = static_cast<std::size_t>((r.offset + r.bytes - 1) / page_extent);
    for (std::size_t ext = first; ext <= last; ++ext) {
      extent_indices.push_back(ext);
    }
  }
  std::ranges::sort(extent_indices);
  extent_indices.erase(std::ranges::unique(extent_indices).begin(), extent_indices.end());

  const auto round_up = [file_alignment](std::uint64_t b) {
    return (b + file_alignment - 1) / file_alignment * file_alignment;
  };

  CheckpointStateByteComparison comp;
  for (std::size_t ext : extent_indices) {
    const std::uint64_t page_offset = static_cast<std::uint64_t>(ext) * page_extent;
    const std::uint64_t page_bytes = std::min(page_extent, layout.bytes - page_offset);
    std::vector<StateRange> intersected;
    for (const auto& w : *writes) {
      if (w.bytes != 0 && w.offset < page_offset + page_bytes && page_offset < w.offset + w.bytes) {
        const std::uint64_t start = std::max(page_offset, w.offset);
        const std::uint64_t end = std::min(page_offset + page_bytes, w.offset + w.bytes);
        intersected.push_back(StateRange{.offset = start, .bytes = end - start});
      }
    }
    if (intersected.empty()) {
      continue;
    }
    ++comp.whole_page_count;
    comp.whole_page_logical_bytes += page_bytes;
    comp.whole_page_file_bytes += round_up(page_bytes);

    std::ranges::sort(intersected,
                      [](const StateRange& a, const StateRange& b) { return a.offset < b.offset; });
    std::vector<StateRange> merged;
    for (const auto& r : intersected) {
      if (merged.empty()) {
        merged.push_back(r);
      } else {
        StateRange& prev = merged.back();
        if (r.offset <= prev.offset + prev.bytes) {
          prev.bytes = std::max(prev.offset + prev.bytes, r.offset + r.bytes) - prev.offset;
        } else {
          merged.push_back(r);
        }
      }
    }
    comp.mutable_range_count += merged.size();
    for (const auto& m : merged) {
      comp.mutable_logical_bytes += m.bytes;
      comp.mutable_file_bytes += round_up(m.bytes);
    }
  }
  return comp;
}

std::vector<StateRepresentation> Representations(const StateLayoutDerived& layout,
                                                 std::string_view prefix, bool verify) {
  struct Group {
    StateKind kind;
    std::uint64_t bytes = 0;
    bool truncates = true;
  };
  std::vector<Group> groups;
  for (std::size_t i = 0; i < layout.items.size(); ++i) {
    const Item& item = layout.items[i];
    // The bytes it occupies: up to the next tensor, or the region's end.
    const std::uint64_t end =
        i + 1 < layout.items.size() ? layout.items[i + 1].offset : layout.bytes;
    auto at = std::ranges::find(groups, item.contract.kind, &Group::kind);
    if (at == groups.end()) {
      groups.push_back({.kind = item.contract.kind});
      at = groups.end() - 1;
    }
    at->bytes += end - item.offset;
    const Rollback r = item.contract.rollback;
    at->truncates =
        at->truncates && (r == Rollback::kTruncate ||
                          ((r == Rollback::kSnapshot || r == Rollback::kCommit) && verify));
  }
  std::vector<StateRepresentation> out;
  out.reserve(groups.size());
  for (const Group& g : groups) {
    out.push_back({.name = std::format("{}.{}", prefix, KindName(g.kind)),
                   .block_positions = 0,
                   .block_bytes = base::Bytes(g.bytes),
                   .capabilities = g.truncates
                                       ? (StateCapability::kAppend | StateCapability::kTruncate)
                                       : static_cast<std::uint8_t>(StateCapability::kAppend),
                   .max_snapshots = 0,
                   .snapshot_bytes = base::Bytes(0)});
  }
  return out;
}

std::string KeptLayoutId(const base::Sha256Digest& spec,
                         std::span<const StateLayoutDerived> stages) {
  base::Sha256 hash;
  hash.Update(std::format("llmp-state-v2\nspec {}\nstages {}\n", base::ToHex(spec), stages.size()));
  for (const StateLayoutDerived& s : stages) {
    hash.Update(std::format("stage {} {} {} {} {} {}\n", s.context, s.max_rows, s.tensor_align,
                            s.bytes, s.items.size(), s.borrowed.size()));
    // ExtentLayout's rule (a uniform layout's ID is unchanged).
    if (s.extent != 0) hash.Update(std::format("extent {}\n", s.extent));
    for (const Item& item : s.items) {
      const StateTensorContract& t = item.contract;
      // The name length-prefixed: no separator in it can collide.
      hash.Update(std::format(
          "item {} {} {}:{} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}\n", item.layer,
          item.tensor, t.name.size(), t.name, KindName(t.kind), format::Info(t.encoding).name,
          t.cell_bytes, static_cast<unsigned>(t.cells), t.window, t.block_ratio, t.fixed_cells,
          t.row_carry, t.cell_pad, t.ring_reads_whole ? 1 : 0, static_cast<unsigned>(t.basis),
          t.dummy_last ? 1 : 0, t.partial_blocks ? 1 : 0, static_cast<unsigned>(t.rollback),
          t.target_writes ? 1 : 0, item.cells, item.offset, item.bytes,
          t.borrowed_from_target ? 1 : 0));
      if (t.replayable) hash.Update("replayable\n");
      if (t.chunked) hash.Update("chunked\n");
      if (t.mla_fp8_split) hash.Update("mla_fp8_split\n");
      if (t.read_block != 0) hash.Update(std::format("read_block {}\n", t.read_block));
    }
    for (const auto& b : s.borrowed) {
      hash.Update(std::format("borrowed {} {} {}:{} {} {}\n", b.layer, b.tensor,
                              b.contract.name.size(), b.contract.name, b.contract.target_layer,
                              b.contract.cell_bytes));
    }
    // A layer reading another's tensor (a layout with none hashes as before).
    for (const auto& sh : s.shared) {
      hash.Update(std::format("shared {} {} {}:{} {} {}\n", sh.layer, sh.tensor,
                              sh.contract.name.size(), sh.contract.name, sh.contract.shared_layer,
                              sh.item));
    }
  }
  return "llmp-state-v2:" + base::ToHex(hash.Finish());
}

}  // namespace llmp::model
