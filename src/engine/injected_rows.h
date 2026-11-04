// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Injected rows (slice I3; docs/engine.md, "Injected rows"): rows of a
// prompt that take a caller's values (an encoder's output rows: an image's,
// an audio window's) in place of their token embeddings, and spans of rows
// that see one another bidirectionally (an image's rows). The step's shape
// says that a segment has them (planner::Segment::embeds, ::spans); which
// rows, and their values, are the segment's work (SegmentWork), staged with
// its other inputs, so one program serves every placement.
//
// Part of the engine core.

#ifndef LLMP_ENGINE_INJECTED_ROWS_H_
#define LLMP_ENGINE_INJECTED_ROWS_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace llmp::engine {

// Rows [first, first + rows) of a prompt or a segment.
struct RowSpan {
  std::uint32_t first = 0, rows = 0;
};

// Rows [first, first + rows) whose embedding rows are `values`: F32
// [width, rows] (row-major by row, `width` the embedding's), host memory
// the caller keeps, unchanged, for the synchronous step or prompt (a
// prepared batch step is keyed on its place, not its bytes); or, with `device`
// (values empty), the same rows in a consumer's device range from that
// address (an encoder stage's output port: its `owner`'s reserved live
// state, runtime or communication memory, `device_bytes` long from
// `device`), copied on the device into the step's input inside its job.
// Taken as they are (no token scale: llama.cpp's and transformers' raw
// multimodal embeddings).
struct InjectedRows {
  std::uint32_t first = 0, rows = 0;
  std::span<const float> values{};
  std::uint64_t device = 0, device_bytes = 0;
  int owner = 0;
};

// Whether spans are sorted, disjoint and nonempty within `rows` rows.
template <typename Span>
bool SortedSpans(std::span<const Span> spans, std::uint64_t rows) {
  std::uint64_t end = 0;
  for (const Span& s : spans) {
    if (s.rows == 0 || s.first < end || std::uint64_t{s.first} + s.rows > rows) return false;
    end = std::uint64_t{s.first} + s.rows;
  }
  return true;
}

// The part of `spans` within rows [at, at + rows), in rows from `at`,
// appended to `into` (a container of Span) with each part's offset into
// its span (`offset`: values rows to skip, for InjectedRows).
template <typename Span, typename Into, typename Part>
void SpansWithin(std::span<const Span> spans, std::uint32_t at, std::uint32_t rows, Into& into,
                 Part part) {
  const std::uint64_t end = std::uint64_t{at} + rows;
  for (const Span& s : spans) {
    const std::uint64_t first = std::max<std::uint64_t>(s.first, at);
    const std::uint64_t last = std::min<std::uint64_t>(std::uint64_t{s.first} + s.rows, end);
    if (first >= last) continue;
    into.push_back(part(s, static_cast<std::uint32_t>(first - at),
                        static_cast<std::uint32_t>(last - first),
                        static_cast<std::uint32_t>(first - s.first)));
  }
}

// Rows [offset, offset + rows) of `s`, placed at `first`: that part of its
// values, or of its device range (SpansWithin's part).
inline InjectedRows InjectedRowsPart(const InjectedRows& s, std::uint32_t first, std::uint32_t rows,
                                     std::uint32_t offset) {
  if (s.device != 0) {
    const std::uint64_t row = s.device_bytes / s.rows;
    return {.first = first,
            .rows = rows,
            .values = {},
            .device = s.device + (std::uint64_t{offset} * row),
            .device_bytes = std::uint64_t{rows} * row,
            .owner = s.owner};
  }
  const std::size_t width = s.values.size() / s.rows;
  return {.first = first,
          .rows = rows,
          .values = s.values.subspan(std::size_t{offset} * width, std::size_t{rows} * width)};
}

// Multi-section rotary positions (M-RoPE: Qwen2-VL's and Qwen3-VL's, GGML's
// four-section layout; SegmentWork::rope_positions): an image's merged grid
// of t x h x w rows, raster order (t, then h, then w), starting at rotary
// position `start`, written section-major into `out` (four sections of
// `rows` each, from row `at`): temporal start + t, height start + h, width
// start + w, the fourth 0. Returns the next text row's rotary position:
// start + max(h, w), transformers' get_rope_index's image rule (5.22,
// get_vision_position_ids with no temporal merge). A text row's sections
// all hold its position (TextPositions). A grid of t != 1 (a video's) is
// refused (nullopt).
struct Grid {
  std::uint32_t t = 1, h = 0, w = 0;
  std::uint64_t rows() const { return std::uint64_t{t} * h * w; }
};
inline std::optional<std::uint32_t> GridPositions(std::uint32_t start, Grid grid, std::uint32_t at,
                                                  std::uint32_t rows, std::span<std::int32_t> out) {
  // An image's grid only: a video's temporal axis (its scale, and the next
  // position past max(t, h, w)) is not this rule's; refused.
  if (grid.t != 1) return std::nullopt;
  std::uint32_t r = at;
  for (std::uint32_t h = 0; h < grid.h; ++h) {
    for (std::uint32_t w = 0; w < grid.w; ++w, ++r) {
      out[r] = static_cast<std::int32_t>(start);
      out[rows + r] = static_cast<std::int32_t>(start + h);
      out[(2 * std::size_t{rows}) + r] = static_cast<std::int32_t>(start + w);
      out[(3 * std::size_t{rows}) + r] = 0;
    }
  }
  return start + std::max(grid.h, grid.w);
}
// `count` text rows from row `at` at rotary positions start, start + 1, ...
// in every section (the fourth 0); returns the next one's.
inline std::uint32_t TextPositions(std::uint32_t start, std::uint32_t at, std::uint32_t count,
                                   std::uint32_t rows, std::span<std::int32_t> out) {
  for (std::uint32_t i = 0; i < count; ++i) {
    for (std::size_t s = 0; s < 3; ++s)
      out[(s * rows) + at + i] = static_cast<std::int32_t>(start + i);
    out[(3 * std::size_t{rows}) + at + i] = 0;
  }
  return start + count;
}

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_INJECTED_ROWS_H_
