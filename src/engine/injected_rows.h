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
#include <array>
#include <cstddef>
#include <cstdint>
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
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// callers using designated initializers.
// Maximum per-layer additive residual slices (DeepStack) carried per span.
inline constexpr std::size_t kMaxLayerInject = 8;

struct InjectedRows {
  std::uint32_t first = 0, rows = 0;
  std::span<const float> values{};
  std::uint64_t device = 0, device_bytes = 0;
  int owner = 0;
  // Optional per-layer additive residuals (DeepStack): slice k holds F32
  // [width, rows] (row-major by row), added to the stream after the k-th
  // configured injection layer (stage.inject_layers[k]).
  std::array<std::span<const float>, kMaxLayerInject> layer_values{};
  std::uint8_t layer_count = 0;
};
// NOLINTEND(readability-redundant-member-init)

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
  const std::uint8_t count = std::min<std::uint8_t>(s.layer_count, kMaxLayerInject);
  InjectedRows part{
      .first = first,
      .rows = rows,
      .values = s.values.subspan(std::size_t{offset} * width, std::size_t{rows} * width),
      .layer_count = count};
  for (std::uint8_t k = 0; k < count; ++k) {
    if (!s.layer_values[k].empty()) {
      part.layer_values[k] =
          s.layer_values[k].subspan(std::size_t{offset} * width, std::size_t{rows} * width);
    }
  }
  return part;
}

// Multi-section rotary positions (M-RoPE: Qwen2-VL's, Qwen3-VL's and the
// Qwen3.5 family's, GGML's four-section layout; SegmentWork::rotary). A
// slot's rotary map is its media spans' grids, sorted and disjoint, over its
// cells: `RotaryGrid{first, h, w}` says cells [first, first + h * w) hold an
// image's merged grid of h x w rows in raster order (w fastest). Every other
// cell is a text row. transformers' get_rope_index (5.22, an image's
// get_vision_position_ids with no temporal merge) and llama.cpp mtmd
// (an image chunk's n_pos is max(h, w)) place them so:
//   - a text row at its cell plus the shift of the grids before it, the
//     same position in every section;
//   - a grid's row (y, x) at its start s (the position its first row would
//     have had as text) in section 0 (temporal), s + y (height), s + x
//     (width) and 0 (the fourth, unused by these models);
//   - each grid shifts the rows after it by max(t, h, w) - t * h * w: the next
//     text row sits at s + max(t, h, w).
// For 3D video grids (t > 1), row r decomposes as (ti, y, x) with
// ti = r / (h * w), y = (r % (h * w)) / w, x = r % w (section 0: s + ti).
// Qwen3-VL / Qwen3.5 timestamp-separated video spans use t = 1 per span.
struct RotaryGrid {
  std::uint32_t first = 0, t = 1, h = 0, w = 0;
  std::uint64_t rows() const { return std::uint64_t{t} * h * w; }
};

// Whether `map` is sorted and disjoint, every grid nonempty and within
// 32-bit cells.
inline bool ValidRotary(std::span<const RotaryGrid> map) {
  std::uint64_t end = 0;
  for (const RotaryGrid& g : map) {
    std::uint64_t hw = 0;
    std::uint64_t total = 0;
    if (g.t == 0 || g.h == 0 || g.w == 0 || g.first < end ||
        __builtin_mul_overflow(std::uint64_t{g.h}, std::uint64_t{g.w}, &hw) ||
        __builtin_mul_overflow(std::uint64_t{g.t}, hw, &total) ||
        total > UINT32_MAX - g.first)
      return false;
    end = std::uint64_t{g.first} + total;
  }
  return true;
}

// Cells [past, past + rows)'s rotary positions in `section` (0 to 3) under
// a valid `map`, each passed to `out` in order. Without a map every section
// is the cell itself (a text-only slot).
template <typename Out>
void RotaryPositions(std::span<const RotaryGrid> map, std::uint32_t past, std::uint32_t rows,
                     std::uint32_t section, Out&& out) {
  std::int64_t shift = 0;
  std::size_t at = 0;
  for (std::uint64_t c = past; c < std::uint64_t{past} + rows; ++c) {
    while (at < map.size() && c >= map[at].first + map[at].rows()) {
      shift += static_cast<std::int64_t>(std::max({map[at].t, map[at].h, map[at].w})) -
               static_cast<std::int64_t>(map[at].rows());
      ++at;
    }
    if (at < map.size() && c >= map[at].first) {
      const RotaryGrid& g = map[at];
      const std::int64_t start = std::int64_t{g.first} + shift;
      const std::uint64_t r = c - g.first;
      const std::uint64_t hw = std::uint64_t{g.h} * g.w;
      const std::uint64_t ti = r / hw;
      const std::uint64_t rem = r % hw;
      const std::int64_t value = [&]() -> std::int64_t {
        if (section == 0) return start + static_cast<std::int64_t>(ti);
        if (section == 1) return start + static_cast<std::int64_t>(rem / g.w);
        if (section == 2) return start + static_cast<std::int64_t>(rem % g.w);
        return 0;
      }();
      out(static_cast<std::int32_t>(value));
    } else {
      out(static_cast<std::int32_t>(static_cast<std::int64_t>(c) + shift));
    }
  }
}

// Block starts {(first_block + i) * ratio : 0 <= i < blocks}'s rotary
// positions in `section` (0 to 3) under a valid `map`, each passed to `out`
// in order. Without a map every section is the block's first cell itself.
template <typename Out>
void RotaryBlockPositions(std::span<const RotaryGrid> map, std::uint64_t blocks,
                          std::uint32_t ratio, std::uint32_t section, Out&& out,
                          std::uint64_t first_block = 0) {
  std::int64_t shift = 0;
  std::size_t at = 0;
  for (std::uint64_t i = 0; i < blocks; ++i) {
    const std::uint64_t c = (first_block + i) * ratio;
    while (at < map.size() && c >= map[at].first + map[at].rows()) {
      shift += static_cast<std::int64_t>(std::max({map[at].t, map[at].h, map[at].w})) -
               static_cast<std::int64_t>(map[at].rows());
      ++at;
    }
    if (at < map.size() && c >= map[at].first) {
      const RotaryGrid& g = map[at];
      const std::int64_t start = std::int64_t{g.first} + shift;
      const std::uint64_t r = c - g.first;
      const std::uint64_t hw = std::uint64_t{g.h} * g.w;
      const std::uint64_t ti = r / hw;
      const std::uint64_t rem = r % hw;
      const std::int64_t value = [&]() -> std::int64_t {
        if (section == 0) return start + static_cast<std::int64_t>(ti);
        if (section == 1) return start + static_cast<std::int64_t>(rem / g.w);
        if (section == 2) return start + static_cast<std::int64_t>(rem % g.w);
        return 0;
      }();
      out(static_cast<std::int32_t>(value));
    } else {
      out(static_cast<std::int32_t>(static_cast<std::int64_t>(c) + shift));
    }
  }
}

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_INJECTED_ROWS_H_
