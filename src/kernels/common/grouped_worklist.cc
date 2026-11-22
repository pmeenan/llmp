// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/common/grouped_worklist.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <utility>

namespace llmp::kernels {
namespace {
struct Range {
  std::uintptr_t begin = 0;
  std::uintptr_t end = 0;
};
template <class T>
std::expected<Range, GroupedRouteError> RangeOf(std::span<T> span) {
  const auto begin = reinterpret_cast<std::uintptr_t>(span.data());
  if (begin == 0 || begin % alignof(T) != 0 ||
      span.size_bytes() > std::numeric_limits<std::uintptr_t>::max() - begin)
    return std::unexpected(GroupedRouteError::kExtent);
  return Range{begin, begin + span.size_bytes()};
}
bool Overlap(Range a, Range b) { return a.begin < b.end && b.begin < a.end; }
}  // namespace

std::expected<GroupedRouteSize, GroupedRouteError> GroupedRouteBound(GroupedRouteShape s) {
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  if (s.experts == 0 || s.experts > 4096 || s.used == 0 || s.used > 64 || s.used > s.experts ||
      s.tokens == 0 || (s.input_lanes != 1 && s.input_lanes != s.used) ||
      s.tokens > (max / 4) / s.used)
    return std::unexpected(GroupedRouteError::kShape);
  const auto pairs = s.used * s.tokens;
  // Same representable route domain as MoeRoute, before any storage creation.
  const auto route_ints =
      (2 * (s.experts + 1)) + (3 * pairs) + (((s.tokens + 63) / 64) * s.experts);
  if (route_ints > max) return std::unexpected(GroupedRouteError::kShape);
  return GroupedRouteSize{
      .pairs = pairs,
      .inputs = base::Bytes((s.experts + 1 + (4 * pairs)) * sizeof(std::int32_t)),
      .outputs = base::Bytes((s.experts + 1 + (2 * pairs)) * sizeof(std::int32_t)),
      .scratch = base::Bytes(pairs)};
}

std::expected<void, GroupedRouteError> ValidateGroupedRouteInto(GroupedRouteShape shape,
                                                                CompletedGroupedRoute route,
                                                                GroupedWorklistStorage into) {
  const auto size = GroupedRouteBound(shape);
  if (!size) return std::unexpected(size.error());
  const auto p = size->pairs;
  if (route.ids.size() != p || route.position.size() != p || route.token.size() != p ||
      route.expert.size() != p || route.offsets.size() != shape.experts + 1 ||
      into.offsets.size() != shape.experts + 1 || into.rows.size() != p ||
      into.original_slots.size() != p || into.seen.size() != p)
    return std::unexpected(GroupedRouteError::kExtent);
  const std::array inputs{RangeOf(route.ids), RangeOf(route.offsets), RangeOf(route.position),
                          RangeOf(route.token), RangeOf(route.expert)};
  const std::array outputs{RangeOf(into.offsets), RangeOf(into.rows), RangeOf(into.original_slots),
                           RangeOf(into.seen)};
  for (const auto& range : inputs)
    if (!range) return std::unexpected(range.error());
  for (std::size_t i = 0; i != outputs.size(); ++i) {
    if (!outputs[i]) return std::unexpected(outputs[i].error());
    for (const auto& input : inputs)
      if (Overlap(*outputs[i], *input)) return std::unexpected(GroupedRouteError::kAlias);
    for (std::size_t j = 0; j != i; ++j)
      if (Overlap(*outputs[i], *outputs[j])) return std::unexpected(GroupedRouteError::kAlias);
  }
  if (route.offsets.front() != 0 || std::cmp_not_equal(route.offsets.back(), p))
    return std::unexpected(GroupedRouteError::kRoute);
  for (std::size_t e = 0; e != shape.experts; ++e)
    if (route.offsets[e] < 0 || route.offsets[e] > route.offsets[e + 1])
      return std::unexpected(GroupedRouteError::kRoute);
  std::ranges::fill(into.seen, 0);
  for (std::size_t slot = 0; slot != p; ++slot) {
    const auto id = route.ids[slot];
    const auto pos = route.position[slot];
    if (id < 0 || std::cmp_greater_equal(id, shape.experts) || pos < 0 ||
        std::cmp_greater_equal(pos, p))
      return std::unexpected(GroupedRouteError::kRoute);
    const auto e = static_cast<std::size_t>(id);
    const auto row = static_cast<std::size_t>(pos);
    if (into.seen[row] != 0 || pos < route.offsets[e] || pos >= route.offsets[e + 1] ||
        std::cmp_not_equal(route.token[row], slot / shape.used) || route.expert[row] != id)
      return std::unexpected(GroupedRouteError::kRoute);
    into.seen[row] = 1;
  }
  std::ranges::copy(route.offsets, into.offsets.begin());
  for (std::size_t slot = 0; slot != p; ++slot) {
    const auto row = static_cast<std::size_t>(route.position[slot]);
    into.rows[row] = static_cast<std::int32_t>(shape.input_lanes == 1 ? slot / shape.used : slot);
    into.original_slots[row] = static_cast<std::int32_t>(slot);
  }
  return {};
}
}  // namespace llmp::kernels
