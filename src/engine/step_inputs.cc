// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/step_inputs.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <vector>

#include "components/step.h"
#include "engine/support.h"
#include "ir/graph.h"

namespace llmp::engine::step_inputs {
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
using support::Error;

// The I32 values of one segment's rows (or every segment's, joined) for a
// tokens or positions input, written into `out` and the rest zeroed.
std::expected<void, std::string> WriteRows(std::span<std::byte> out,
                                           std::span<const std::int32_t> values) {
  const std::uint64_t bytes = values.size_bytes();
  if (bytes > out.size()) return Error("an input's rows exceed its slot");
  if (bytes != 0) std::memcpy(out.data(), values.data(), bytes);
  std::fill(out.begin() + static_cast<std::ptrdiff_t>(bytes), out.end(), std::byte{0});
  return {};
}

// The values of an input the step's shape decides (step_program.h
// kOutputRows, kStoreCells, kMask/kMaskF32), by components/step.h InputValues' rules.
std::expected<void, std::string> WriteEmbeds(std::span<const InjectedRows> injected,
                                             std::uint32_t rows, std::span<std::byte> out) {
  if (rows == 0 || out.size() % (std::size_t{rows} * sizeof(float)) != 0)
    return Error("injected rows' slot does not hold its segment's rows");
  const std::size_t row_bytes = out.size() / rows;
  if (!SortedSpans(injected, rows)) return Error("injected rows are not sorted spans of the rows");
  std::ranges::fill(out, std::byte{0});
  for (const InjectedRows& r : injected) {
    // A device range's rows are copied on the device (ModelRunner::
    // EmitFeatureCopies) after this staging lands.
    if (r.device != 0) {
      if (!r.values.empty()) return Error("injected rows from both host and device memory");
      if (r.device_bytes != std::uint64_t{r.rows} * row_bytes)
        return Error("injected rows' device range does not hold their rows");
      continue;
    }
    if (r.values.size_bytes() != std::size_t{r.rows} * row_bytes)
      return Error(std::format("{} injected rows of {} bytes each hold {} bytes", r.rows, row_bytes,
                               r.values.size_bytes()));
    std::memcpy(out.data() + (std::size_t{r.first} * row_bytes), r.values.data(),
                r.values.size_bytes());
  }
  return {};
}

std::expected<void, std::string> WriteEmbedRows(
    const pl::StepShape& shape, std::span<const std::span<const InjectedRows>> injected,
    std::span<std::byte> out) {
  if (injected.size() != shape.segments.size()) return Error("injected rows of other segments");
  const std::uint32_t total = shape.rows();
  if (out.size() != std::size_t{total} * sizeof(std::int32_t))
    return Error("the injected rows' map does not hold the step's rows");
  std::uint32_t row = 0;
  std::uint32_t values = total;
  for (std::size_t s = 0; s < shape.segments.size(); ++s) {
    const pl::Segment& seg = shape.segments[s];
    if (!seg.embeds && !injected[s].empty()) return Error("injected rows of a plain segment");
    if (!SortedSpans(injected[s], seg.rows))
      return Error("injected rows are not sorted spans of the rows");
    for (std::uint32_t r = 0; r < seg.rows; ++r) {
      auto at = static_cast<std::int32_t>(row + r);
      for (const InjectedRows& span : injected[s]) {
        if (r >= span.first && r < span.first + span.rows)
          at = static_cast<std::int32_t>(values + r);
      }
      std::memcpy(out.data() + (std::size_t{row + r} * sizeof(at)), &at, sizeof(at));
    }
    row += seg.rows;
    if (seg.embeds) values += seg.rows;
  }
  return {};
}

std::expected<void, std::string> WriteSpanEnds(const pl::Segment& segment,
                                               std::span<const RowSpan> spans,
                                               std::span<std::byte> out) {
  if (out.size() != std::size_t{segment.rows} * sizeof(std::int32_t))
    return Error("a segment's span ends do not hold its rows");
  if (!SortedSpans(spans, segment.rows)) return Error("spans are not sorted spans of the rows");
  for (std::uint32_t r = 0; r < segment.rows; ++r) {
    std::uint32_t last = r;
    for (const RowSpan& s : spans)
      if (r >= s.first && r < s.first + s.rows) last = s.first + s.rows - 1;
    const auto end = static_cast<std::int32_t>(segment.past + last);
    std::memcpy(out.data() + (std::size_t{r} * sizeof(end)), &end, sizeof(end));
  }
  return {};
}

std::expected<void, std::string> WriteLayerEmbeds(
    const pl::StepShape& shape, std::span<const std::span<const InjectedRows>> injected,
    std::uint32_t layer_index, std::span<std::byte> out) {
  if (injected.size() != shape.segments.size())
    return Error("layer injected rows of other segments");
  const std::uint32_t total = shape.rows();
  if (total == 0 || out.empty() || out.size() % (std::size_t{total} * sizeof(float)) != 0)
    return Error("layer injected rows' slot does not hold the step's rows");
  if (layer_index >= kMaxLayerInject) return Error("layer injected index exceeds kMaxLayerInject");
  const std::size_t row_bytes = out.size() / total;
  std::ranges::fill(out, std::byte{0});
  std::uint32_t base = 0;
  for (std::size_t s = 0; s < shape.segments.size(); ++s) {
    const pl::Segment& seg = shape.segments[s];
    if (!seg.embeds && !injected[s].empty()) return Error("layer injected rows of a plain segment");
    if (!SortedSpans(injected[s], seg.rows))
      return Error("layer injected rows are not sorted spans of the rows");
    for (const InjectedRows& r : injected[s]) {
      if (layer_index >= r.layer_count || r.layer_values[layer_index].empty()) continue;
      if (r.layer_values[layer_index].size_bytes() != std::size_t{r.rows} * row_bytes)
        return Error(std::format("{} layer-{} injected rows of {} bytes each hold {} bytes", r.rows,
                                 layer_index, row_bytes, r.layer_values[layer_index].size_bytes()));
      std::memcpy(out.data() + (std::size_t{base + r.first} * row_bytes),
                  r.layer_values[layer_index].data(), r.layer_values[layer_index].size_bytes());
    }
    base += seg.rows;
  }
  return {};
}

std::expected<void, std::string> WritePositions(
    const kn::InputSlot& in, const pl::StepShape& shape,
    std::span<const std::span<const RotaryGrid>> rotary, std::span<std::byte> out,
    std::span<const std::span<const std::uint32_t>> packed_lengths,
    std::span<const std::span<const std::int32_t>> explicit_positions) {
  const bool joined = in.segment == ir::kJoinedSegment;
  if (!joined && in.segment >= shape.segments.size()) return Error("an input names no segment");
  if (rotary.size() != shape.segments.size()) return Error("rotary maps of other segments");
  if (!packed_lengths.empty() && packed_lengths.size() != shape.segments.size())
    return Error("packed lengths of other segments");
  if (!explicit_positions.empty() && explicit_positions.size() != shape.segments.size())
    return Error("explicit positions of other segments");
  llmp::components::InputValueSink values(out, sizeof(std::int32_t), true);
  for (std::uint32_t sec = 0; sec < std::max<std::uint32_t>(in.sections, 1); ++sec) {
    for (std::size_t i = 0; i < shape.segments.size(); ++i) {
      if (!joined && i != in.segment) continue;
      const pl::Segment& s = shape.segments[i];
      if (!explicit_positions.empty() && !explicit_positions[i].empty()) {
        if (explicit_positions[i].size() != s.rows)
          return Error("explicit positions length does not match segment rows");
        for (const std::int32_t p : explicit_positions[i]) {
          if (p < 0) return Error("explicit position is negative");
          values.push_back(p);
        }
        continue;
      }
      if (s.packed) {
        if (packed_lengths.empty() || packed_lengths[i].empty())
          return Error("a packed segment requires sub-sequence lengths");
        std::uint64_t total = 0;
        for (const std::uint32_t len : packed_lengths[i]) {
          if (len == 0) return Error("a packed sub-sequence has zero length");
          if (len > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))
            return Error("a packed sub-sequence length exceeds 32-bit positions");
          total += len;
          if (total > s.rows) return Error("packed sub-sequence lengths exceed segment rows");
        }
        if (total != s.rows) return Error("packed sub-sequence lengths do not match segment rows");
        for (const std::uint32_t len : packed_lengths[i]) {
          for (std::uint32_t r = 0; r < len; ++r) values.push_back(static_cast<std::int32_t>(r));
        }
        continue;
      }
      const auto map = in.sections > 1 ? rotary[i] : std::span<const RotaryGrid>{};
      if (!ValidRotary(map)) return Error("a segment's rotary map is not sorted grids");
      RotaryPositions(map, s.past, s.rows, sec, [&](std::int32_t v) { values.push_back(v); });
    }
  }
  return values.Finish();
}

std::expected<void, std::string> WriteBlockPositions(
    const kn::InputSlot& in, const pl::StepShape& shape,
    std::span<const std::span<const RotaryGrid>> rotary, std::span<std::byte> out) {
  if (in.segment == ir::kJoinedSegment || in.segment >= shape.segments.size()) {
    return Error("a block positions input names no segment");
  }
  if (rotary.size() != shape.segments.size()) return Error("rotary maps of other segments");
  if (in.cells.block == 0) return Error("block positions of a tensor of no blocks");
  const auto map = in.sections > 1 ? rotary[in.segment] : std::span<const RotaryGrid>{};
  if (!ValidRotary(map)) return Error("a segment's rotary map is not sorted grids");
  const std::uint64_t first_block =
      in.step_window ? std::uint64_t{shape.segments[in.segment].past} / in.cells.block : 0;
  llmp::components::InputValueSink values(out, sizeof(std::int32_t), true);
  for (std::uint32_t sec = 0; sec < std::max<std::uint32_t>(in.sections, 1); ++sec) {
    RotaryBlockPositions(
        map, in.read, in.cells.block, sec, [&](std::int32_t v) { values.push_back(v); },
        first_block);
  }
  return values.Finish();
}

std::expected<void, std::string> WriteSequenceBounds(
    const pl::StepShape& shape, std::span<const std::span<const std::uint32_t>> packed_lengths,
    std::span<std::byte> out) {
  if (!packed_lengths.empty() && packed_lengths.size() != shape.segments.size())
    return Error("packed lengths of other segments");
  llmp::components::InputValueSink values(out, sizeof(std::int32_t), true);
  std::uint64_t offset = 0;
  constexpr auto kMaxBound = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  for (std::size_t i = 0; i < shape.segments.size(); ++i) {
    const pl::Segment& s = shape.segments[i];
    if (s.rows > kMaxBound - offset) return Error("sequence bounds exceed 32-bit row range");
    if (s.packed) {
      if (packed_lengths.empty() || packed_lengths[i].empty())
        return Error("a packed segment requires sub-sequence lengths");
      std::uint64_t total = 0;
      for (const std::uint32_t len : packed_lengths[i]) {
        if (len == 0) return Error("a packed sub-sequence has zero length");
        total += len;
        if (total > s.rows) return Error("packed sub-sequence lengths exceed segment rows");
      }
      if (total != s.rows) return Error("packed sub-sequence lengths do not match segment rows");
      for (const std::uint32_t len : packed_lengths[i]) {
        const auto start = static_cast<std::int32_t>(offset);
        const auto end = static_cast<std::int32_t>(offset + len);
        for (std::uint32_t r = 0; r < len; ++r) {
          values.push_back(start);
          values.push_back(end);
        }
        offset += len;
      }
    } else {
      const auto start = static_cast<std::int32_t>(offset);
      const auto end = static_cast<std::int32_t>(offset + s.rows);
      for (std::uint32_t r = 0; r < s.rows; ++r) {
        values.push_back(start);
        values.push_back(end);
      }
      offset += s.rows;
    }
  }
  return values.Finish();
}

std::expected<void, std::string> WriteOutputRows(
    const pl::StepShape& shape,
    std::span<const std::span<const std::int32_t>> explicit_output_rows, std::span<std::byte> out) {
  if (explicit_output_rows.size() != shape.segments.size())
    return Error("explicit output rows of other segments");
  llmp::components::InputValueSink values(out, sizeof(std::int32_t), true);
  std::int64_t first = 0;
  for (std::size_t i = 0; i < shape.segments.size(); ++i) {
    const pl::Segment& s = shape.segments[i];
    if (!explicit_output_rows[i].empty()) {
      if (explicit_output_rows[i].size() != s.outputs)
        return Error("explicit output rows length does not match segment outputs");
      for (const std::int32_t r : explicit_output_rows[i]) {
        if (r < 0 || static_cast<std::uint32_t>(r) >= s.rows)
          return Error("explicit output row out of segment bounds");
        values.push_back(first + r);
      }
    } else {
      for (std::uint32_t r = s.rows - s.outputs; r < s.rows; ++r) values.push_back(first + r);
    }
    first += s.rows;
  }
  return values.Finish();
}

std::expected<void, std::string> WriteDecisionTags(std::span<const std::int32_t> tags,
                                                   std::uint64_t expected_pairs,
                                                   std::span<std::byte> out) {
  const std::uint64_t needed = expected_pairs * 2ULL;
  if (out.size() < needed * sizeof(std::int32_t))
    return Error("decision tags slot is smaller than expected pairs");
  if (tags.size() != needed)
    return Error("decision tags length does not match expected [2, count] pairs");
  if (needed != 0) std::memcpy(out.data(), tags.data(), needed * sizeof(std::int32_t));
  // Pad any trailing bytes with -1 (owner_id = -1 -> always hidden).
  if (out.size() > needed * sizeof(std::int32_t)) {
    std::fill(out.begin() + static_cast<std::ptrdiff_t>(needed * sizeof(std::int32_t)), out.end(),
              std::byte{0xFF});
  }
  return {};
}

std::expected<void, std::string> WriteLabelIds(std::span<const std::int32_t> ids,
                                               std::uint64_t expected_count,
                                               std::span<std::byte> out) {
  if (out.size() < expected_count * sizeof(std::int32_t))
    return Error("label ids slot is smaller than expected count");
  if (ids.size() != expected_count)
    return Error("label ids length does not match segment label_count");
  if (expected_count != 0)
    std::memcpy(out.data(), ids.data(), expected_count * sizeof(std::int32_t));
  if (out.size() > expected_count * sizeof(std::int32_t)) {
    std::fill(out.begin() + static_cast<std::ptrdiff_t>(expected_count * sizeof(std::int32_t)),
              out.end(), std::byte{0});
  }
  return {};
}

std::expected<void, std::string> WriteComputed(const kn::InputSlot& in, const pl::StepShape& shape,
                                               std::span<std::byte> out,
                                               std::span<const RowSpan> spans) {
  namespace co = llmp::components;
  const co::CellKey cells{.capacity = in.cells.capacity,
                          .ring = in.cells.ring,
                          .frozen = in.cells.frozen,
                          .fixed = in.cells.fixed,
                          .block = in.cells.block,
                          .per_row = in.cells.per_row,
                          .first_row = in.cells.first_row,
                          .positions = in.cells.positions,
                          .recent = in.cells.recent,
                          .chunk = in.cells.chunk};
  co::StepInput input{.segment = in.segment,
                      .cells = cells,
                      .read = in.read,
                      .first = in.first,
                      .ratio = in.ratio,
                      .overlap = in.overlap,
                      .ring = in.ring,
                      .visible_capacity = in.visible_capacity,
                      .sub_first = in.sub_first,
                      .sub_rows = in.sub_rows};
  std::size_t width = sizeof(std::int32_t);
  switch (in.kind) {
    case kn::InputKind::kHadamard:
      return co::WriteHadamard(in.read, out);
    case kn::InputKind::kHadamardSigns:
      return co::WriteHadamardSigns(in.read, in.sign_bits, out);
    case kn::InputKind::kVisibleCells:
      input.kind = co::InputKind::kVisibleCells;
      break;
    case kn::InputKind::kCellPositions:
      input.kind = co::InputKind::kCellPositions;
      break;
    case kn::InputKind::kHostComputed:
      if (in.host == nullptr) return Error("a host-computed input lacks its definition");
      input.kind = co::InputKind::kHostComputed;
      input.host = {.def = in.host, .ratio = in.ratio, .overlap = in.overlap};
      if (in.host->encoding == format::Encoding::kI64) width = sizeof(std::int64_t);
      break;
    case kn::InputKind::kOutputRows:
      input.kind = co::InputKind::kOutputRows;
      break;
    case kn::InputKind::kBlockPositions:
      if (in.step_window) {
        if (in.segment == ir::kJoinedSegment || in.segment >= shape.segments.size()) {
          return Error("a block positions input names no segment");
        }
        if (in.cells.block == 0) return Error("block positions of a tensor of no blocks");
        const std::uint64_t first_block =
            std::uint64_t{shape.segments[in.segment].past} / in.cells.block;
        co::InputValueSink values(out, sizeof(std::int32_t), true);
        for (std::uint32_t sec = 0; sec < std::max<std::uint32_t>(in.sections, 1); ++sec) {
          RotaryBlockPositions(
              {}, in.read, in.cells.block, sec, [&](std::int32_t v) { values.push_back(v); },
              first_block);
        }
        return values.Finish();
      }
      input.kind = co::InputKind::kBlockPositions;
      input.sections = static_cast<std::uint8_t>(in.sections);
      break;
    case kn::InputKind::kStoreCells:
      if (in.outputs != 0 &&
          (in.segment >= shape.segments.size() || in.outputs != shape.segments[in.segment].outputs))
        return Error("a tap's cells name no segment's outputs");
      input.kind = in.outputs != 0 ? co::InputKind::kOutputCells : co::InputKind::kStoreCells;
      width = sizeof(std::int64_t);
      break;
    case kn::InputKind::kMask:
    case kn::InputKind::kMaskF32: {
      const std::uint64_t element_bytes = in.kind == kn::InputKind::kMaskF32 ? 4 : 2;
      if (in.segment >= shape.segments.size()) return Error("a mask names no segment");
      // A sub-segment's mask: its rows, from its first (RingW).
      auto sub = co::SubSegment(shape.segments[in.segment], in.sub_first, in.sub_rows);
      if (!sub) return Error(sub.error());
      const pl::Segment& segment = *sub;
      // A sub-segment's spans: its segment's within its rows, from its first
      // (each whole: the ring's slack holds the widest, and a prompt chunk
      // starts at one that would cross a sub-segment's end).
      std::vector<RowSpan> sub_spans;
      if (in.sub_rows != 0 && !spans.empty()) {
        const std::uint64_t lo = in.sub_first;
        const std::uint64_t hi = lo + in.sub_rows;
        for (const RowSpan& s : spans) {
          const std::uint64_t end = std::uint64_t{s.first} + s.rows;
          if (end <= lo || s.first >= hi) continue;
          if (s.first < lo || end > hi)
            return Error(std::format(
                "a bidirectional span of rows {} to {} crosses a window ring's sub-segment of "
                "rows {} to {}",
                s.first, end - 1, lo, hi - 1));
          sub_spans.push_back({.first = static_cast<std::uint32_t>(s.first - lo), .rows = s.rows});
        }
        spans = sub_spans;
      }
      std::uint64_t output_cells = 0;
      std::uint64_t bytes = 0;
      if (in.mask_rows < segment.rows ||
          __builtin_mul_overflow(in.read, std::uint64_t{in.mask_rows}, &output_cells) ||
          __builtin_mul_overflow(output_cells, element_bytes, &bytes) || bytes != out.size())
        return Error("a mask's slot does not hold its cells and rows");
      constexpr std::uint16_t hidden_half = 0xFC00;
      constexpr float hidden_float = -std::numeric_limits<float>::infinity();
      if ((reinterpret_cast<std::uintptr_t>(out.data()) % element_bytes) == 0) {
        if (element_bytes == sizeof(float)) {
          std::fill_n(reinterpret_cast<float*>(out.data()), out.size() / sizeof(float),
                      hidden_float);
        } else {
          std::fill_n(reinterpret_cast<std::uint16_t*>(out.data()),
                      out.size() / sizeof(std::uint16_t), hidden_half);
        }
      } else {
        for (std::size_t i = 0; i < out.size(); i += element_bytes) {
          if (element_bytes == sizeof(float))
            std::memcpy(out.data() + i, &hidden_float, sizeof(hidden_float));
          else
            std::memcpy(out.data() + i, &hidden_half, sizeof(hidden_half));
        }
      }
      if (in.bidirectional) {
        const std::uint64_t cols = std::min<std::uint64_t>(in.read, segment.rows);
        const std::uint32_t zero = 0;
        for (std::uint32_t row = 0; row < segment.rows; ++row) {
          for (std::uint64_t cell = 0; cell < cols; ++cell) {
            const bool seen = in.window == 0 || std::abs(static_cast<std::int64_t>(row) -
                                                         static_cast<std::int64_t>(cell)) <
                                                    static_cast<std::int64_t>(in.window);
            if (seen) {
              std::memcpy(out.data() + (((std::uint64_t{row} * in.read) + cell) * element_bytes),
                          &zero, element_bytes);
            }
          }
        }
        return {};
      }
      if (!in.spans && !spans.empty()) return Error("spans for a mask without them");
      if (!SortedSpans(spans, segment.rows)) return Error("spans are not sorted spans of the rows");
      // Single-row decode fast path: linear or ring KV cache with no spans,
      // blocks, chunked windows or look-ahead reduces to 1 or 2 contiguous
      // zero-filled cell intervals, avoiding `in.read` per-cell callbacks.
      if (segment.rows == 1 && spans.empty() && !in.ahead && !in.chunked && in.cells.block == 0 &&
          in.first == 0 && !in.cells.frozen && in.cells.capacity != 0 &&
          (!in.cells.ring || in.read <= in.cells.capacity)) {
        const auto zero_span = [&](std::uint64_t lo, std::uint64_t hi_excl) {
          if (lo < hi_excl) {
            std::memset(out.data() + (lo * element_bytes), 0,
                        static_cast<std::size_t>((hi_excl - lo) * element_bytes));
          }
        };
        const std::uint64_t end = std::uint64_t{segment.past} + 1;
        const std::uint64_t cap = in.cells.capacity;
        const std::uint64_t hi_excl = std::min<std::uint64_t>(end, in.read);
        if (!in.cells.ring || end <= cap) {
          const std::uint64_t lo =
              (in.window == 0 || segment.past < in.window) ? 0 : (segment.past - in.window + 1);
          zero_span(lo, hi_excl);
        } else if (in.window == 0 || in.window >= cap) {
          zero_span(0, hi_excl);
        } else {
          const std::uint64_t end_cell = segment.past % cap;
          const std::uint64_t start_cell = (segment.past - in.window + 1) % cap;
          if (start_cell <= end_cell) {
            zero_span(start_cell, std::min<std::uint64_t>(end_cell + 1, in.read));
          } else {
            zero_span(0, std::min<std::uint64_t>(end_cell + 1, in.read));
            zero_span(start_cell, in.read);
          }
        }
        return {};
      }
      // Each row's last seen row (its span's last, or its own): a table
      // only for a mask with spans, so other masks stage as before.
      std::vector<std::uint32_t> last;
      if (!spans.empty()) {
        last.resize(segment.rows);
        for (std::uint32_t r = 0; r < segment.rows; ++r) {
          last[r] = r;
          for (const RowSpan& s : spans)
            if (r >= s.first && r < s.first + s.rows) last[r] = s.first + s.rows - 1;
        }
      }
      struct Mask {
        const kn::InputSlot& slot;
        const pl::Segment& segment;
        std::span<std::byte> into;
        std::size_t element_bytes;
        std::span<const std::uint32_t> last;
      } mask{in, segment, out, static_cast<std::size_t>(element_bytes), last};
      co::InputValueSink sink(&mask, [](void* context, std::size_t cell, std::int64_t position) {
        auto& m = *static_cast<Mask*>(context);
        if (cell >= m.slot.read) return false;
        for (std::uint32_t row = 0; row < m.segment.rows; ++row) {
          const auto at = std::int64_t{m.segment.past} + row;
          const bool in_win =
              m.slot.window == 0 ||
              (m.slot.chunked ? (static_cast<std::uint64_t>(at) / m.slot.window) ==
                                    (static_cast<std::uint64_t>(position) / m.slot.window)
                              : (at - position < std::int64_t{m.slot.window}));
          const auto end = std::int64_t{m.segment.past} + (m.last.empty() ? row : m.last[row]);
          // An `ahead` mask (a block drafter's block) sees the later rows of
          // its own step and nothing past them: a held position at or after
          // the segment's end (none today: held positions are arithmetic,
          // at most past + rows - 1) would be a stale cell, never a row.
          const auto block_end = std::int64_t{m.segment.past} + m.segment.rows;
          const bool seen =
              position >= 0 && (m.slot.ahead ? position < block_end : position <= end) && in_win;
          if (seen) {
            const std::uint32_t value = 0;
            std::memcpy(
                m.into.data() + (((std::uint64_t{row} * m.slot.read) + cell) * m.element_bytes),
                &value, m.element_bytes);
          }
        }
        return true;
      });
      input.kind = co::InputKind::kCellPositions;
      if (auto emitted = co::EmitInputValues(input, shape, {}, sink); !emitted) return emitted;
      if (sink.size() != in.read) return Error("a mask has a different cell inventory");
      return {};
    }
    default:
      return Error("not a computed input");
  }
  co::InputValueSink sink(out, width,
                          width == sizeof(std::int32_t) || in.kind == kn::InputKind::kStoreCells);
  return co::EmitInputValues(input, shape, {}, sink);
}

}  // namespace llmp::engine::step_inputs
