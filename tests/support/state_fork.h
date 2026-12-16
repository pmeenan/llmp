// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Properties of extent sharing (model::ShareableExtents, model::ForkCopies;
// D-146) on any state layout, checked against byte-set arithmetic of its
// own (per-extent byte counts and two-pointer overlaps), never against the
// derivation's: the shared extents are exactly those holding committed
// cells and no other owned, later-written or replayable byte; a fork's
// shared extents, copies and the cells holding no position below the cut
// (zero in fresh extents) partition the initialized bytes the tensors
// own; copies cover every committed byte not shared and stay inside the
// footprint; no shared extent is written by the next chunk. For
// state_contract_test and components_test (real components' contracts).

#ifndef LLMP_TESTS_SUPPORT_STATE_FORK_H_
#define LLMP_TESTS_SUPPORT_STATE_FORK_H_

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "model/state.h"
#include "model/state_contract.h"

namespace llmp::test_support {

// Ascending, merged, non-empty.
inline std::vector<model::StateRange> MergedRanges(std::vector<model::StateRange> v) {
  std::erase_if(v, [](const model::StateRange& r) { return r.bytes == 0; });
  std::ranges::sort(v, {}, &model::StateRange::offset);
  std::vector<model::StateRange> out;
  for (const auto& r : v) {
    if (!out.empty() && r.offset <= out.back().offset + out.back().bytes) {
      out.back().bytes = std::max(out.back().bytes, r.offset + r.bytes - out.back().offset);
    } else {
      out.push_back(r);
    }
  }
  return out;
}

inline std::uint64_t TotalBytes(const std::vector<model::StateRange>& v) {
  std::uint64_t n = 0;
  for (const auto& r : v) n += r.bytes;
  return n;
}

// Bytes in both of two merged sets.
inline std::uint64_t OverlapBytes(const std::vector<model::StateRange>& a,
                                  const std::vector<model::StateRange>& b) {
  std::uint64_t n = 0;
  std::size_t i = 0;
  std::size_t j = 0;
  while (i < a.size() && j < b.size()) {
    const std::uint64_t lo = std::max(a[i].offset, b[j].offset);
    const std::uint64_t hi = std::min(a[i].offset + a[i].bytes, b[j].offset + b[j].bytes);
    if (lo < hi) n += hi - lo;
    if (a[i].offset + a[i].bytes < b[j].offset + b[j].bytes) {
      ++i;
    } else {
      ++j;
    }
  }
  return n;
}

// Each extent's bytes of a merged set.
inline std::vector<std::uint64_t> BytesPerExtent(const std::vector<model::StateRange>& v,
                                                 std::uint64_t extent, std::uint64_t count) {
  std::vector<std::uint64_t> out(count);
  for (const auto& r : v) {
    for (std::uint64_t at = r.offset; at < r.offset + r.bytes;) {
      const std::uint64_t e = at / extent;
      const std::uint64_t to = std::min(r.offset + r.bytes, (e + 1) * extent);
      out.at(e) += to - at;
      at = to;
    }
  }
  return out;
}

inline std::vector<model::StateRange> ExtentRanges(const model::StateLayoutDerived& layout,
                                                   const std::vector<std::uint64_t>& extents) {
  std::vector<model::StateRange> out;
  for (const std::uint64_t e : extents) {
    out.push_back({.offset = e * layout.extent,
                   .bytes = std::min(layout.extent, layout.bytes - (e * layout.extent))});
  }
  return MergedRanges(out);
}

// The extents UsedThrough(positions) touches: a source's initialized state.
inline std::vector<std::uint64_t> UsedExtents(const model::StateLayoutDerived& layout,
                                              std::uint32_t positions) {
  std::vector<std::uint64_t> out;
  const auto used = model::UsedThrough(layout, positions);
  EXPECT_TRUE(used.has_value());
  if (!used) return out;
  for (const auto& r : *used) {
    if (r.bytes == 0) continue;
    for (std::uint64_t e = r.offset / layout.extent; e <= (r.offset + r.bytes - 1) / layout.extent;
         ++e)
      out.push_back(e);
  }
  std::ranges::sort(out);
  out.erase(std::ranges::unique(out).begin(), out.end());
  return out;
}

// Checks every property at `positions`; returns the shareable extents.
inline std::vector<std::uint64_t> ExpectForkPartition(const model::StateLayoutDerived& layout,
                                                      std::uint32_t positions,
                                                      const std::string& what) {
  SCOPED_TRACE(what + " at " + std::to_string(positions));
  const auto shareable = model::ShareableExtents(layout, positions);
  EXPECT_TRUE(shareable.has_value()) << shareable.error();
  if (!shareable) return {};
  const std::uint64_t count = (layout.bytes + layout.extent - 1) / layout.extent;
  // Committed cells (the definition), every owned byte, later writes.
  std::vector<model::StateRange> committed;
  std::vector<model::StateRange> unwritten;
  std::vector<model::StateRange> owned;
  std::vector<model::StateRange> replayed;  // may rewrite completed cells
  for (const auto& item : layout.items) {
    const auto& t = item.contract;
    owned.push_back({.offset = item.offset, .bytes = item.bytes});
    if (t.replayable) replayed.push_back({.offset = item.offset, .bytes = item.bytes});
    std::uint64_t done = 0;
    std::uint64_t empty = 0;
    std::uint64_t cells = item.cells;
    if (t.cells == model::CellRule::kPerPosition) {
      done = std::min<std::uint64_t>(positions, cells);
      empty = done;
    } else if (t.cells == model::CellRule::kPerBlock) {
      if (t.dummy_last) --cells;
      done = std::min<std::uint64_t>(positions / t.block_ratio, cells);
      empty = std::min<std::uint64_t>(
          (std::uint64_t{positions} + t.block_ratio - 1) / t.block_ratio, cells);
    } else {
      continue;
    }
    committed.push_back({.offset = item.offset, .bytes = done * t.cell_bytes});
    unwritten.push_back(
        {.offset = item.offset + (empty * t.cell_bytes), .bytes = (cells - empty) * t.cell_bytes});
  }
  committed = MergedRanges(committed);
  unwritten = MergedRanges(unwritten);
  owned = MergedRanges(owned);
  replayed = MergedRanges(replayed);
  const auto writes_or = model::CheckpointWrites(layout, positions);
  EXPECT_TRUE(writes_or.has_value());
  if (!writes_or) return {};
  const auto writes = MergedRanges(*writes_or);
  // Exactly the extents holding committed cells and no other owned,
  // later-written or replayable byte.
  const auto owned_e = BytesPerExtent(owned, layout.extent, count);
  const auto committed_e = BytesPerExtent(committed, layout.extent, count);
  const auto writes_e = BytesPerExtent(writes, layout.extent, count);
  const auto replayed_e = BytesPerExtent(replayed, layout.extent, count);
  std::vector<std::uint64_t> want;
  for (std::uint64_t e = 0; e < count; ++e) {
    if (committed_e[e] != 0 && owned_e[e] == committed_e[e] && writes_e[e] == 0 &&
        replayed_e[e] == 0) {
      want.push_back(e);
    }
  }
  EXPECT_EQ(*shareable, want);
  const auto shared = ExtentRanges(layout, *shareable);
  // The next chunk writes none of them (copy on write is only a guard).
  if (positions < layout.context) {
    const auto chunk = model::ChunkWrites(
        layout, positions, std::min<std::uint32_t>(layout.max_rows, layout.context - positions));
    EXPECT_TRUE(chunk.has_value());
    if (chunk) EXPECT_EQ(OverlapBytes(MergedRanges(*chunk), shared), 0U);
  }
  // A fork from the initialized footprint.
  const auto footprint = UsedExtents(layout, positions);
  const auto backed = ExtentRanges(layout, footprint);
  EXPECT_EQ(OverlapBytes(shared, backed), TotalBytes(shared)) << "shared extents are initialized";
  const auto fork = model::ForkCopies(layout, positions, footprint, *shareable);
  EXPECT_TRUE(fork.has_value()) << fork.error();
  if (!fork) return *shareable;
  const auto& copy = *fork;
  // Ascending, disjoint, non-empty ranges (not merely mergeable).
  for (std::size_t i = 0; i < copy.size(); ++i) {
    EXPECT_NE(copy[i].bytes, 0U) << "copy " << i;
    if (i != 0) {
      EXPECT_LT(copy[i - 1].offset + copy[i - 1].bytes, copy[i].offset)
          << "copies are ascending and merged at " << i;
    }
  }
  // The cells holding no position below the cut, in initialized backing:
  // the fresh private extents' zeros, which nothing copies.
  const auto zero = [&] {
    std::vector<model::StateRange> out;
    for (const auto& r : unwritten) {
      for (const auto& b : backed) {
        const std::uint64_t lo = std::max(r.offset, b.offset);
        const std::uint64_t hi = std::min(r.offset + r.bytes, b.offset + b.bytes);
        if (lo < hi) out.push_back({.offset = lo, .bytes = hi - lo});
      }
    }
    return MergedRanges(out);
  }();
  // Inside owned, initialized backing; disjoint from the zeroed cells and
  // the shared extents; with them, every owned initialized byte, once.
  EXPECT_EQ(OverlapBytes(copy, owned), TotalBytes(copy));
  EXPECT_EQ(OverlapBytes(copy, backed), TotalBytes(copy));
  EXPECT_EQ(OverlapBytes(copy, zero), 0U);
  EXPECT_EQ(OverlapBytes(copy, shared), 0U);
  EXPECT_EQ(OverlapBytes(zero, shared), 0U);
  EXPECT_EQ(TotalBytes(copy) + TotalBytes(zero) + OverlapBytes(shared, owned),
            OverlapBytes(owned, backed));
  // Every committed byte is shared or copied.
  const auto committed_backed = OverlapBytes(committed, backed);
  EXPECT_EQ(committed_backed, TotalBytes(committed)) << "the footprint backs every committed cell";
  EXPECT_EQ(OverlapBytes(committed, copy) + OverlapBytes(committed, shared), committed_backed);
  // Without aliasing (no shared extents), every initialized owned byte not
  // zeroed is copied.
  const auto all = model::ForkCopies(layout, positions, footprint, {});
  EXPECT_TRUE(all.has_value());
  if (all) {
    EXPECT_EQ(OverlapBytes(*all, zero), 0U);
    EXPECT_EQ(TotalBytes(*all) + TotalBytes(zero), OverlapBytes(owned, backed));
  }
  return *shareable;
}

// ExpectForkPartition at each of `positions` (ascending), and monotone:
// an extent shareable at n stays so at every later n.
inline void ExpectForkPartitions(const model::StateLayoutDerived& layout,
                                 std::vector<std::uint32_t> positions, const std::string& what) {
  std::ranges::sort(positions);
  std::vector<std::uint64_t> before;
  for (const std::uint32_t n : positions) {
    if (n > layout.context) continue;
    const auto now = ExpectForkPartition(layout, n, what);
    EXPECT_TRUE(std::ranges::includes(now, before)) << what << " at " << n;
    before = now;
  }
}

}  // namespace llmp::test_support

#endif  // LLMP_TESTS_SUPPORT_STATE_FORK_H_
