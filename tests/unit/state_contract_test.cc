// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// State contracts (model/state_contract.h): contracts equivalent to each
// current family's state reproduce its layout and ranges byte for byte,
// against the M3 runners' layouts in closed form (their runners and
// per-family layouts are retired; the contracts are the one source now):
// Gemma2's and Gemma3's used state and chunk writes; Qwen3.8's used state
// and checkpoint writes; DeepSeek V4's in both window modes; a verify's
// saves by row, byte for byte what Qwen3.8's, DeepSeek V4's and DSpark's
// verifies saved; the D-068 representations; the kept layout's identity;
// and the refusals. The families' facts are tests/support/families/'s.

#include "model/state_contract.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "families/dsv4.h"
#include "families/gemma.h"
#include "families/qwen.h"
#include "model/state.h"
#include "state_fork.h"

namespace {

namespace md = llmp::model;
namespace fam = llmp::test_support::families;
using md::CellRule;
using md::Encoding;
using md::Rollback;
using md::StateContract;
using md::StateKind;
using md::StateRange;
using md::StateTensorContract;
using Layers = std::vector<std::pair<std::uint32_t, StateContract>>;
constexpr std::uint64_t kExtent = 2ULL << 20U;

void ExpectSame(const std::vector<StateRange>& got, const std::vector<StateRange>& want,
                const std::string& what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (std::size_t i = 0; i < got.size(); ++i) {
    EXPECT_EQ(got[i].offset, want[i].offset) << what << " range " << i;
    EXPECT_EQ(got[i].bytes, want[i].bytes) << what << " range " << i;
  }
}

// The same bytes, in any order (a verify's saves: the order only places
// them in the snapshot).
void ExpectSameSet(std::vector<StateRange> got, std::vector<StateRange> want,
                   const std::string& what) {
  const auto order = [](const StateRange& a, const StateRange& b) {
    return a.offset != b.offset ? a.offset < b.offset : a.bytes < b.bytes;
  };
  std::ranges::sort(got, order);
  std::ranges::sort(want, order);
  ExpectSame(got, want, what);
}

// ------------------------------------------------------------------ Gemma

StateTensorContract GemmaKv(std::string name, std::uint32_t width, bool local,
                            std::uint32_t window) {
  return {.name = std::move(name),
          .kind = local ? StateKind::kRing : StateKind::kKv,
          .encoding = Encoding::kF16,
          .cell_bytes = std::uint64_t{width} * 2,
          .cells = local ? CellRule::kRing : CellRule::kPerPosition,
          .window = local ? window : 0,
          .sub_segments = local,
          .rollback = local ? Rollback::kNone : Rollback::kTruncate};
}

template <typename Profile>
Layers GemmaContracts(const Profile& p) {
  Layers layers;
  for (std::uint32_t il = 0; il < p.layers; ++il) {
    const bool local = p.local(il);
    layers.push_back({il,
                      {.tensors = {GemmaKv("k", p.key_dim * p.kv_heads, local, p.window),
                                   GemmaKv("v", p.value_dim * p.kv_heads, local, p.window)}}});
  }
  return layers;
}

// Gemma's state in closed form, as the M3 layouts were (retired with their
// runners; the contracts above are its one source now): a K and a V tensor
// per layer, global ones a cell a position, local ones a ring of
// pad(min(context, window + min(rows, kRingSlackRows)), 256) cells (RingW),
// each tensor on an extent.
struct GemmaTensorRef {
  std::uint32_t layer = 0;
  bool local = false;
  std::uint32_t width = 0, cells = 0;  // F16 [width, cells]
  std::uint64_t offset = 0, bytes = 0;
};
struct GemmaLayoutRef {
  std::vector<GemmaTensorRef> tensors;
  std::uint64_t bytes = 0;
};
std::uint64_t PadTo(std::uint64_t value, std::uint64_t align) {
  return (value + align - 1) / align * align;
}

template <typename Profile>
GemmaLayoutRef GemmaRef(const Profile& p, std::uint32_t context, std::uint32_t rows) {
  GemmaLayoutRef out;
  const auto global_cells = static_cast<std::uint32_t>(PadTo(context, 256));
  const auto local_cells = static_cast<std::uint32_t>(
      PadTo(std::min<std::uint64_t>(context,
                                    p.window + std::min<std::uint64_t>(rows, md::kRingSlackRows)),
            256));
  for (std::uint32_t il = 0; il < p.layers; ++il) {
    for (const bool value : {false, true}) {
      const auto width = (value ? p.value_dim : p.key_dim) * p.kv_heads;
      const auto cells = p.local(il) ? local_cells : global_cells;
      const auto bytes = std::uint64_t{width} * cells * 2;
      out.tensors.push_back({.layer = il,
                             .local = p.local(il),
                             .width = width,
                             .cells = cells,
                             .offset = out.bytes,
                             .bytes = bytes});
      out.bytes += PadTo(bytes, kExtent);
    }
  }
  return out;
}

// What `positions` positions read: each tensor's cells, up to the next
// multiple of `align`, capped at the tensor's own.
std::vector<StateRange> GemmaUsedRef(const GemmaLayoutRef& layout, std::uint32_t positions,
                                     std::uint32_t align) {
  std::vector<StateRange> out;
  if (positions == 0) return out;
  for (const auto& t : layout.tensors) {
    const auto cells = std::min<std::uint64_t>(t.cells, PadTo(positions, align));
    out.push_back({.offset = t.offset, .bytes = cells * t.width * 2});
  }
  return out;
}

// The cells a chunk of `rows` rows after `past` positions writes: a
// global tensor's next cells, a ring's from `past` mod its cells, split at
// the wrap.
std::vector<StateRange> GemmaWritesRef(const GemmaLayoutRef& layout, std::uint32_t past,
                                       std::uint32_t rows) {
  std::vector<StateRange> out;
  for (const auto& t : layout.tensors) {
    const std::uint64_t first = t.local ? past % t.cells : past;
    const std::uint64_t count = std::min<std::uint64_t>(rows, t.cells - first);
    const std::uint64_t row_bytes = std::uint64_t{t.width} * 2;
    out.push_back({.offset = t.offset + first * row_bytes, .bytes = count * row_bytes});
    if (count < rows) out.push_back({.offset = t.offset, .bytes = (rows - count) * row_bytes});
  }
  return out;
}

void ExpectGemmaLayout(const md::StateLayoutDerived& got, const GemmaLayoutRef& want) {
  ASSERT_EQ(got.items.size(), want.tensors.size());
  for (std::size_t i = 0; i < got.items.size(); ++i) {
    EXPECT_EQ(got.items[i].layer, want.tensors[i].layer);
    EXPECT_EQ(got.items[i].offset, want.tensors[i].offset);
    EXPECT_EQ(got.items[i].bytes, want.tensors[i].bytes);
    EXPECT_EQ(got.items[i].cells, want.tensors[i].cells);
  }
  EXPECT_EQ(got.bytes, want.bytes);
}

TEST(StateContractTest, Gemma2ContractsDeriveItsLayoutUsedStateAndChunkWrites) {
  const auto& p = fam::Gemma2_2B();
  for (const auto& [context, rows] : {std::pair{4096U, 128U}, {8192U, 512U}, {8192U, 4096U}}) {
    const auto want = GemmaRef(p, context, rows);
    const Layers contracts = GemmaContracts(p);
    auto got = md::Layout(contracts, context, rows, kExtent);
    ASSERT_TRUE(got.has_value()) << got.error();
    ExpectGemmaLayout(*got, want);
    for (const std::uint32_t align : {256U, 512U, 2048U}) {
      for (const std::uint32_t positions : {0U, 1U, 255U, 256U, 257U, p.window - 1, p.window,
                                            p.window + rows, context - 1, context}) {
        if (positions > context) continue;
        auto used = md::UsedThrough(*got, positions, align);
        ASSERT_TRUE(used.has_value());
        ExpectSame(*used, GemmaUsedRef(want, positions, align),
                   std::format("Gemma2 {} positions align {}", positions, align));
      }
    }
    for (const auto& [past, n] : {std::pair{0U, 1U},
                                  {0U, rows},
                                  {p.window, rows},
                                  {got->items[0].cells - 3, 7U},
                                  {context - rows, rows},
                                  {got->items[0].cells * 2 - 1, 2U}}) {
      if (past > context || n > rows || n > context - past) continue;
      auto writes = md::ChunkWrites(*got, past, n);
      ASSERT_TRUE(writes.has_value());
      ExpectSame(*writes, GemmaWritesRef(want, past, n),
                 std::format("Gemma2 writes {}+{}", past, n));
    }
  }
}

// ExtentLayout's fixture: small fixed state packed at 0, a large
// per-position cache on the next extent, small tensors packed after it, a
// raw window ring and its compressed bank continuing it (crossing extents
// unaligned), and fixed state of an extent or more packed after the bank.
struct ExtentFixtureTensors {
  StateTensorContract small, large, raw, compressed, whole;
};
ExtentFixtureTensors ExtentFixture() {
  ExtentFixtureTensors f;
  f.small = {.name = "conv",
             .kind = StateKind::kConvolution,
             .cell_bytes = 4096,
             .cells = CellRule::kFixed,
             .fixed_cells = 3};
  f.large = {.name = "kv", .kind = StateKind::kKv, .cell_bytes = 1024};
  f.raw = {.name = "kv",
           .kind = StateKind::kRing,
           .cell_bytes = 1024,
           .cells = CellRule::kRing,
           .window = 128,
           .ring_reads_whole = true};
  f.compressed = {.name = "compressed",
                  .kind = StateKind::kCompressed,
                  .cell_bytes = 1024,
                  .cells = CellRule::kPerBlock,
                  .block_ratio = 4,
                  .bank_with_previous = true};
  // Used whole from the first position: packed whatever its size.
  f.whole = {.name = "recurrent",
             .kind = StateKind::kRecurrent,
             .cell_bytes = 3 << 20,
             .cells = CellRule::kFixed,
             .fixed_cells = 1};
  return f;
}
Layers ExtentFixtureLayers() {
  const auto [small, large, raw, compressed, whole] = ExtentFixture();
  return {{0, StateContract{.tensors = {small, large}}},
          {1, StateContract{.tensors = {small, small}}},
          {2, StateContract{.tensors = {raw, compressed}}},
          {3, StateContract{.tensors = {whole}}}};
}

// ExtentLayout's per-tensor rule: Gemma's tensors (each an extent or more)
// on their own extents as M3 laid them out; small tensors packed at 256
// bytes, sharing extents; a bank's continuation right after its
// predecessor whatever its size; a continuation with nothing before it in
// its layer refused.
TEST(StateContractTest, ExtentLayoutPlacesLargeTensorsOnExtentsAndPacksTheRest) {
  const auto& p = fam::Gemma2_2B();
  const Layers gemma = GemmaContracts(p);
  for (const auto& [context, rows] : {std::pair{4096U, 128U}, {8192U, 512U}}) {
    auto rule = md::ExtentLayout(gemma, context, rows, kExtent);
    auto spread = md::Layout(gemma, context, rows, kExtent);
    ASSERT_TRUE(rule.has_value() && spread.has_value());
    EXPECT_EQ(rule->extent, kExtent);
    ASSERT_EQ(rule->items.size(), spread->items.size());
    for (std::size_t i = 0; i < rule->items.size(); ++i)
      EXPECT_EQ(rule->items[i].offset, spread->items[i].offset) << i;
    EXPECT_NE(md::KeptLayoutId({}, std::array{*rule}), md::KeptLayoutId({}, std::array{*spread}));
  }
  const auto [small, large, raw, compressed, whole] = ExtentFixture();
  const Layers layers = ExtentFixtureLayers();
  auto rule = md::ExtentLayout(layers, 65536, 128, kExtent);
  ASSERT_TRUE(rule.has_value()) << rule.error();
  ASSERT_EQ(rule->items.size(), 7U);
  EXPECT_EQ(rule->items[6].offset, rule->items[5].offset + rule->items[5].bytes);
  const auto& it = rule->items;
  EXPECT_EQ(it[0].offset, 0U);                     // 12 KiB, packed
  EXPECT_EQ(it[1].offset, kExtent);                // 64 MiB, on the next extent
  EXPECT_EQ(it[2].offset, kExtent + it[1].bytes);  // packed after it
  EXPECT_EQ(it[3].offset, it[2].offset + it[2].bytes);
  EXPECT_EQ(it[4].offset, it[3].offset + it[3].bytes);  // 256 KiB raw window, packed
  EXPECT_GE(it[5].bytes, kExtent);
  EXPECT_EQ(it[5].offset, it[4].offset + it[4].bytes);  // the bank, contiguous
  EXPECT_TRUE(
      md::ContiguousStateSpan(
          *rule, std::array{md::StateSlice{.layer = 2, .tensor = 0, .first = 0, .cells = 256},
                            md::StateSlice{.layer = 2, .tensor = 1, .first = 0, .cells = 1}})
          .has_value());
  // Small tensors only: the same offsets and bytes as Layout's packed
  // layout, but another identity (a kept record names its rule).
  const Layers packed_only = {{0, StateContract{.tensors = {small, small}}},
                              {1, StateContract{.tensors = {raw, small}}}};
  auto small_rule = md::ExtentLayout(packed_only, 4096, 128, kExtent);
  auto small_packed = md::Layout(packed_only, 4096, 128, 256);
  ASSERT_TRUE(small_rule.has_value() && small_packed.has_value());
  ASSERT_EQ(small_rule->items.size(), small_packed->items.size());
  for (std::size_t i = 0; i < small_rule->items.size(); ++i)
    EXPECT_EQ(small_rule->items[i].offset, small_packed->items[i].offset) << i;
  EXPECT_EQ(small_rule->bytes, small_packed->bytes);
  EXPECT_NE(md::KeptLayoutId({}, std::array{*small_rule}),
            md::KeptLayoutId({}, std::array{*small_packed}));
  // A continuation starts exactly at its predecessor's end: one that would
  // need a gap (an end off 256 bytes) is refused, never padded apart.
  StateTensorContract odd = raw;
  odd.cell_bytes = 384;
  StateTensorContract odd_bank = compressed;
  odd_bank.cell_bytes = 384;
  const Layers whole_end = {{0, StateContract{.tensors = {odd, odd_bank}}}};
  EXPECT_EQ(md::ExtentLayout(whole_end, 4096, 128, kExtent).value().items[1].offset % 256, 0U)
      << "256 cells of 384 bytes end on 256";
  StateTensorContract three = odd;
  three.window = 0;
  three.fixed_cells = 1;
  three.cells = CellRule::kFixed;
  three.ring_reads_whole = false;
  const Layers gap = {{0, StateContract{.tensors = {three, odd_bank}}}};
  EXPECT_FALSE(md::ExtentLayout(gap, 4096, 128, kExtent).has_value());
  EXPECT_TRUE(md::Layout(gap, 4096, 128).has_value());
  // Uniform layouts are unchanged by the flag; a continuation needs a predecessor.
  EXPECT_TRUE(md::Layout(layers, 65536, 128).has_value());
  const Layers orphan = {{0, StateContract{.tensors = {compressed}}}};
  EXPECT_FALSE(md::ExtentLayout(orphan, 65536, 128, kExtent).has_value());
  EXPECT_FALSE(md::ExtentLayout(layers, 65536, 128, 3 * 256).has_value());
}

// Extent sharing (D-146) on ExtentLayout's fixture, byte for byte: the
// per-position cache's extents (2,048 positions each, extents 1-32) share
// once wholly committed; the extent its small tensors, raw ring and the
// bank's first 1,768 blocks share (33) never does; the bank's own extents
// (34-40, 2,048 blocks each from block 1,768) share once their blocks
// complete; its last (41), with the fixed state after it, never does. A
// fork copies the rest it has initialized, a partial block included, and
// leaves the cells past the cut zeroed.
TEST(StateContractTest, ForksShareWholeCommittedExtentsAndCopyTheRestOfTheBankFixture) {
  constexpr std::uint64_t K = 1024;
  constexpr std::uint64_t M = K * K;
  const auto layout = md::ExtentLayout(ExtentFixtureLayers(), 65536, 128, kExtent);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  ASSERT_EQ(layout->items.size(), 7U);
  ASSERT_EQ(layout->items[5].offset, (66 * M) + (280 * K));  // the bank
  ASSERT_EQ(layout->bytes, (85 * M) + (280 * K));            // 43 extents
  using Extents = std::vector<std::uint64_t>;
  for (std::uint32_t n = 0; n <= 65536; n += 61) {
    for (const std::uint32_t at : {n, std::min(n + 3, 65536U)}) {
      Extents want;
      for (std::uint64_t k = 0; k < 32 && (k + 1) * 2048 <= at; ++k) want.push_back(1 + k);
      for (std::uint64_t j = 0; j < 7 && at / 4 >= 3816 + (2048 * j); ++j) want.push_back(34 + j);
      auto got = md::ShareableExtents(*layout, at);
      ASSERT_TRUE(got.has_value()) << got.error();
      ASSERT_EQ(*got, want) << at;
    }
  }
  EXPECT_EQ(md::ShareableExtents(*layout, 15263).value(), Extents({1, 2, 3, 4, 5, 6, 7}));
  EXPECT_EQ(md::ShareableExtents(*layout, 15264).value(), Extents({1, 2, 3, 4, 5, 6, 7, 34}));
  const auto r = [](std::uint64_t offset, std::uint64_t end) {
    return StateRange{.offset = offset, .bytes = end - offset};
  };
  // 2,053 positions: K's first extent shared, its cells 2,048-2,052 copied
  // (the rest of its second extent left to the fresh extent's zeros); the
  // packed tensors, the ring and the bank's 514 blocks (the last partial)
  // copied as one range, the bank's later blocks not copied, the fixed
  // state copied.
  const Extents footprint{0, 1, 2, 33, 41, 42};
  const auto fork = md::ForkCopies(*layout, 2053, footprint, Extents{1});
  ASSERT_TRUE(fork.has_value()) << fork.error();
  ExpectSame(*fork,
             {r(0, 12 * K), r(4 * M, (4 * M) + (5 * K)), r(66 * M, (66 * M) + (794 * K)),
              r((82 * M) + (280 * K), (85 * M) + (280 * K))},
             "copy at 2053");
  // Without aliasing, the shared extent's cells are copied too.
  const auto all = md::ForkCopies(*layout, 2053, footprint, {});
  ASSERT_TRUE(all.has_value());
  ExpectSame(*all,
             {r(0, 12 * K), r(2 * M, (4 * M) + (5 * K)), r(66 * M, (66 * M) + (794 * K)),
              r((82 * M) + (280 * K), (85 * M) + (280 * K))},
             "copy at 2053, nothing shared");
  // The whole context: every extent but the mixed ones shared.
  Extents every(43);
  for (std::uint64_t e = 0; e < every.size(); ++e) every[e] = e;
  const auto shared = md::ShareableExtents(*layout, 65536);
  ASSERT_TRUE(shared.has_value());
  const auto full = md::ForkCopies(*layout, 65536, every, *shared);
  ASSERT_TRUE(full.has_value()) << full.error();
  ExpectSame(*full, {r(0, 12 * K), r(66 * M, 68 * M), r(82 * M, (85 * M) + (280 * K))},
             "copy at 65536");
  // No positions: only the state used whole from the first.
  const auto none = md::ForkCopies(*layout, 0, Extents{0, 33, 41, 42}, {});
  ASSERT_TRUE(none.has_value()) << none.error();
  ExpectSame(*none,
             {r(0, 12 * K), r(66 * M, (66 * M) + (280 * K)),
              r((82 * M) + (280 * K), (85 * M) + (280 * K))},
             "copy at 0");
  llmp::test_support::ExpectForkPartitions(
      *layout, {0, 1, 2047, 2048, 2053, 15263, 15264, 40000, 65535, 65536}, "bank fixture");
  // Refused: a uniform layout, positions past the context, unordered or
  // out-of-region extents, a mixed or uncommitted extent shared, a shared
  // extent outside the footprint, a footprint missing used state.
  const auto uniform = md::Layout(ExtentFixtureLayers(), 65536, 128);
  ASSERT_TRUE(uniform.has_value());
  EXPECT_FALSE(md::ShareableExtents(*uniform, 2053).has_value());
  EXPECT_FALSE(md::ForkCopies(*uniform, 2053, footprint, {}).has_value());
  EXPECT_FALSE(md::ShareableExtents(*layout, 65537).has_value());
  EXPECT_FALSE(md::ForkCopies(*layout, 2053, Extents{0, 2, 1, 33, 41, 42}, {}).has_value());
  EXPECT_FALSE(md::ForkCopies(*layout, 2053, Extents{0, 1, 1, 2, 33, 41, 42}, {}).has_value());
  EXPECT_FALSE(md::ForkCopies(*layout, 2053, Extents{0, 1, 2, 33, 41, 42, 43}, {}).has_value());
  EXPECT_FALSE(md::ForkCopies(*layout, 2053, footprint, Extents{33}).has_value());
  EXPECT_FALSE(md::ForkCopies(*layout, 2053, footprint, Extents{2}).has_value());
  ASSERT_EQ(md::ShareableExtents(*layout, 4097).value(), Extents({1, 2}));
  EXPECT_FALSE(md::ForkCopies(*layout, 4097, footprint, Extents{1, 2}).has_value())
      << "4,097 positions read extent 3";
  EXPECT_FALSE(
      md::ForkCopies(*layout, 4097, Extents{0, 1, 3, 33, 41, 42}, Extents{1, 2}).has_value());
  EXPECT_FALSE(md::ForkCopies(*layout, 2053, Extents{0, 1, 33, 41, 42}, Extents{1}).has_value());
}

// A replayable tensor (StateTensorContract::replayable) declares that it may
// recompute an already completed interval, so its committed cells are not
// immutable: its extents never share, and a fork copies them.
TEST(StateContractTest, ReplayableStateNeverShares) {
  StateTensorContract replayed{.name = "k", .kind = StateKind::kKv, .cell_bytes = 1024};
  replayed.replayable = true;
  const StateTensorContract plain{.name = "k", .kind = StateKind::kKv, .cell_bytes = 1024};
  const Layers layers{{0, StateContract{.tensors = {replayed}}},
                      {1, StateContract{.tensors = {plain}}}};
  const auto layout = md::ExtentLayout(layers, 8192, 128, kExtent);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  ASSERT_EQ(layout->items[1].offset, 4 * kExtent);
  using Extents = std::vector<std::uint64_t>;
  const auto shared = md::ShareableExtents(*layout, 8192);
  ASSERT_TRUE(shared.has_value()) << shared.error();
  EXPECT_EQ(*shared, Extents({4, 5, 6, 7}));
  const auto fork = md::ForkCopies(*layout, 8192, Extents{0, 1, 2, 3, 4, 5, 6, 7}, *shared);
  ASSERT_TRUE(fork.has_value()) << fork.error();
  ExpectSame(*fork, {StateRange{.offset = 0, .bytes = 4 * kExtent}}, "replayed copied");
  llmp::test_support::ExpectForkPartitions(*layout, {0, 2048, 4096, 8191, 8192}, "replayable");
}

TEST(StateContractTest, Gemma3ContractsDeriveItsLayoutAndUsedState) {
  const auto& p = fam::Gemma3_4BQat();
  for (const auto& [context, rows] : {std::pair{8448U, 128U}, {4096U, 512U}}) {
    const auto want = GemmaRef(p, context, rows);
    const Layers contracts = GemmaContracts(p);
    auto got = md::Layout(contracts, context, rows, kExtent);
    ASSERT_TRUE(got.has_value()) << got.error();
    ExpectGemmaLayout(*got, want);
    for (const std::uint32_t align : {256U, 2048U}) {
      for (const std::uint32_t positions :
           {0U, 1U, 256U, 1025U, p.window, p.window + rows + 1, context}) {
        if (positions > context) continue;
        auto used = md::UsedThrough(*got, positions, align);
        ASSERT_TRUE(used.has_value());
        ExpectSame(*used, GemmaUsedRef(want, positions, align),
                   std::format("Gemma3 {} positions align {}", positions, align));
      }
    }
  }
}

// ---------------------------------------------------------------- Qwen3.8

Layers QwenContracts(const fam::Qwen38Profile& p) {
  Layers layers;
  const auto fixed = [](std::string name, StateKind kind, std::uint64_t bytes) {
    return StateTensorContract{.name = std::move(name),
                               .kind = kind,
                               .encoding = Encoding::kF32,
                               .cell_bytes = bytes,
                               .cells = CellRule::kFixed,
                               .fixed_cells = 1,
                               .rollback = Rollback::kCommit};
  };
  for (std::uint32_t il = 0; il < p.layers; ++il) {
    StateContract c;
    if (p.linear(il)) {
      c.tensors.push_back(fixed("conv", StateKind::kConvolution,
                                std::uint64_t{p.conv - 1} * p.conv_channels() * 4));
      c.tensors.push_back(
          fixed("recurrent", StateKind::kRecurrent,
                std::uint64_t{p.lin_head_dim} * p.lin_head_dim * p.lin_v_heads * 4));
      if (il == p.ple_layer) {
        c.tensors.push_back(fixed("ple_conv", StateKind::kConvolution,
                                  std::uint64_t{p.ple_history()} * p.hc_width() * 4));
      }
    } else {
      // A verify saves each row's K, V and indexer cells and the block keys
      // it completes (Qwen38VerifySaves); its commit rebuilds the linear
      // layers' state, which a verify only reads.
      const std::uint64_t kv = std::uint64_t{p.head_dim} * p.kv_heads * 2;
      c.tensors.push_back(
          {.name = "k", .kind = StateKind::kKv, .cell_bytes = kv, .rollback = Rollback::kSnapshot});
      c.tensors.push_back(
          {.name = "v", .kind = StateKind::kKv, .cell_bytes = kv, .rollback = Rollback::kSnapshot});
      c.tensors.push_back({.name = "indexer_k",
                           .kind = StateKind::kIndex,
                           .encoding = Encoding::kF32,
                           .cell_bytes = std::uint64_t{p.indexer_head_dim} * 4,
                           .rollback = Rollback::kSnapshot});
      c.tensors.push_back({.name = "indexer_blocks",
                           .kind = StateKind::kBlockKeys,
                           .encoding = Encoding::kBF16,
                           .cell_bytes = std::uint64_t{p.indexer_head_dim} * 2,
                           .cells = CellRule::kPerBlock,
                           .block_ratio = p.indexer_ratio,
                           .basis = md::BlockBasis::kReadCells,
                           .rollback = Rollback::kSnapshot});
    }
    layers.push_back({il, std::move(c)});
  }
  return layers;
}

// The MTP drafter's stage: its own caches (rewritten by its catch-up, so
// truncated) and the streams the target's chunks export into it.
Layers QwenMtpContracts(const fam::Qwen38Profile& p) {
  const std::uint64_t kv = std::uint64_t{p.head_dim} * p.kv_heads * 2;
  return {{0,
           {.tensors = {{.name = "k", .kind = StateKind::kKv, .cell_bytes = kv},
                        {.name = "v", .kind = StateKind::kKv, .cell_bytes = kv},
                        {.name = "indexer_k",
                         .kind = StateKind::kIndex,
                         .encoding = Encoding::kF32,
                         .cell_bytes = std::uint64_t{p.indexer_head_dim} * 4},
                        {.name = "indexer_blocks",
                         .kind = StateKind::kBlockKeys,
                         .encoding = Encoding::kBF16,
                         .cell_bytes = std::uint64_t{p.indexer_head_dim} * 2,
                         .cells = CellRule::kPerBlock,
                         .block_ratio = p.indexer_ratio,
                         .basis = md::BlockBasis::kReadCells},
                        {.name = "streams",
                         .kind = StateKind::kFeatures,
                         .encoding = Encoding::kF32,
                         .cell_bytes = std::uint64_t{p.hc_width()} * 4,
                         .cells = CellRule::kPerRow,
                         .row_carry = 1,
                         .rollback = Rollback::kSnapshot,
                         .target_writes = true}}}}};
}

struct QwenTensorRef {
  std::uint32_t layer = 0;
  bool f16 = false;
  std::uint64_t ne0 = 0, ne1 = 0;
  std::uint64_t offset = 0, bytes = 0;
};

struct QwenLayoutRef {
  std::vector<QwenTensorRef> tensors;
  std::uint64_t bytes = 0;
  std::uint32_t cells = 0;
};

QwenLayoutRef QwenRef(const fam::Qwen38Profile& p, std::uint32_t context, std::uint32_t /*rows*/) {
  QwenLayoutRef s;
  s.cells = static_cast<std::uint32_t>(PadTo(context, 256));
  const auto add = [&](std::uint32_t layer, bool f16, std::uint64_t ne0, std::uint64_t ne1) {
    const std::uint64_t bytes = ne0 * ne1 * (f16 ? 2 : 4);
    s.tensors.push_back(
        {.layer = layer, .f16 = f16, .ne0 = ne0, .ne1 = ne1, .offset = s.bytes, .bytes = bytes});
    s.bytes = PadTo(s.bytes + bytes, 256);
  };
  for (std::uint32_t il = 0; il < p.layers; ++il) {
    if (p.linear(il)) {
      add(il, false, std::uint64_t{p.conv - 1} * p.conv_channels(), 1);
      add(il, false, std::uint64_t{p.lin_head_dim} * p.lin_head_dim * p.lin_v_heads, 1);
      if (il == p.ple_layer) {
        add(il, false, std::uint64_t{p.ple_history()} * p.hc_width(), 1);
      }
    } else {
      add(il, true, std::uint64_t{p.head_dim} * p.kv_heads, s.cells);
      add(il, true, std::uint64_t{p.head_dim} * p.kv_heads, s.cells);
      add(il, false, p.indexer_head_dim, s.cells);
      add(il, true, p.indexer_head_dim,
          (std::uint64_t{s.cells} + p.indexer_ratio - 1) / p.indexer_ratio);
    }
  }
  return s;
}

std::vector<StateRange> QwenUsedRef(const fam::Qwen38Profile& p, const QwenLayoutRef& layout,
                                    std::uint32_t positions, std::uint32_t read_align) {
  const std::uint64_t read = std::min<std::uint64_t>(layout.cells, PadTo(positions, read_align));
  std::vector<StateRange> ranges;
  for (const auto& t : layout.tensors) {
    std::uint64_t rows = t.ne1;
    if (t.ne1 == layout.cells) {
      rows = std::min(t.ne1, read);
    } else if (t.ne1 == (std::uint64_t{layout.cells} + p.indexer_ratio - 1) / p.indexer_ratio) {
      rows = std::min(t.ne1, (read + p.indexer_ratio - 1) / p.indexer_ratio);
    }
    if (rows != 0) {
      ranges.push_back({.offset = t.offset, .bytes = t.ne0 * rows * (t.f16 ? 2 : 4)});
    }
  }
  return ranges;
}

std::vector<StateRange> QwenCheckpointRef(const fam::Qwen38Profile& p, const QwenLayoutRef& layout,
                                          std::uint32_t positions) {
  std::vector<StateRange> writes;
  for (const auto& t : layout.tensors) {
    std::uint64_t first = 0;
    if (t.ne1 == layout.cells) {
      first = positions;
    } else if (t.ne1 == (std::uint64_t{layout.cells} + p.indexer_ratio - 1) / p.indexer_ratio) {
      first = positions / p.indexer_ratio;
    }
    first = std::min(first, t.ne1);
    const std::uint64_t row = t.ne0 * (t.f16 ? 2 : 4);
    if (first < t.ne1) {
      writes.push_back({.offset = t.offset + (first * row), .bytes = (t.ne1 - first) * row});
    }
  }
  return writes;
}

struct QwenMtpRef {
  std::uint32_t cells = 0;
  std::uint32_t hidden_rows = 0;
  std::uint64_t k = 0;
  std::uint64_t v = 0;
  std::uint64_t indexer = 0;
  std::uint64_t blocks = 0;
  std::uint64_t hidden = 0;
  std::uint64_t bytes = 0;
};

QwenMtpRef QwenMtp(const fam::Qwen38Profile& p, std::uint32_t context, std::uint32_t max_rows) {
  QwenMtpRef s;
  s.cells = static_cast<std::uint32_t>(PadTo(context, 256));
  s.hidden_rows = max_rows + 1;
  const std::uint64_t kv = std::uint64_t{p.head_dim} * p.kv_heads * s.cells * 2;
  s.k = 0;
  s.v = PadTo(kv, 256);
  s.indexer = s.v + PadTo(kv, 256);
  s.blocks = s.indexer + PadTo(std::uint64_t{p.indexer_head_dim} * s.cells * 4, 256);
  s.hidden =
      s.blocks + PadTo(std::uint64_t{p.indexer_head_dim} *
                           ((std::uint64_t{s.cells} + p.indexer_ratio - 1) / p.indexer_ratio) * 2,
                       256);
  s.bytes = s.hidden + PadTo(std::uint64_t{p.hc_width()} * s.hidden_rows * 4, 256);
  return s;
}

TEST(StateContractTest, Qwen38ContractsReproduceItsLayoutUsedStateAndCheckpointWrites) {
  const auto& p = fam::Qwen38Flash();
  for (const auto& [context, rows] : {std::pair{8192U, 512U}, {262144U, 2048U}, {4000U, 300U}}) {
    const auto want = QwenRef(p, context, rows);
    const Layers contracts = QwenContracts(p);
    auto got = md::Layout(contracts, context, rows);
    ASSERT_TRUE(got.has_value()) << got.error();
    ASSERT_EQ(got->items.size(), want.tensors.size());
    for (std::size_t i = 0; i < got->items.size(); ++i) {
      EXPECT_EQ(got->items[i].offset, want.tensors[i].offset) << i;
      EXPECT_EQ(got->items[i].bytes, want.tensors[i].bytes) << i;
      EXPECT_EQ(got->items[i].cells, want.tensors[i].ne1) << i;
    }
    EXPECT_EQ(got->bytes, want.bytes);
    for (const std::uint32_t align : {256U, 2048U}) {
      for (const std::uint32_t positions :
           {0U, 1U, 63U, 64U, 65U, 256U, 2049U, context - 1, context}) {
        auto used = md::UsedThrough(*got, positions, align);
        auto old = QwenUsedRef(p, want, positions, align);
        ASSERT_TRUE(used.has_value());
        ExpectSame(*used, old, std::format("Qwen3.8 {} positions align {}", positions, align));
      }
    }
    for (const std::uint32_t positions : {0U, 1U, 64U, 100U, context}) {
      auto writes = md::CheckpointWrites(*got, positions);
      auto old = QwenCheckpointRef(p, want, positions);
      ASSERT_TRUE(writes.has_value());
      ExpectSame(*writes, old, std::format("Qwen3.8 checkpoint at {}", positions));
    }
  }
}

// The MTP drafter's own region: a stage of its own.
TEST(StateContractTest, Qwen38MtpContractReproducesItsDrafterRegion) {
  const auto& p = fam::Qwen38Flash();
  const auto want = QwenMtp(p, 8192, 512);
  const std::uint64_t kv = std::uint64_t{p.head_dim} * p.kv_heads * 2;
  const Layers mtp = QwenMtpContracts(p);
  auto got = md::Layout(mtp, 8192, 512);
  ASSERT_TRUE(got.has_value()) << got.error();
  ASSERT_EQ(got->items.size(), 5U);
  EXPECT_EQ(got->items[0].offset, want.k);
  EXPECT_EQ(got->items[1].offset, want.v);
  EXPECT_EQ(got->items[2].offset, want.indexer);
  EXPECT_EQ(got->items[3].offset, want.blocks);
  EXPECT_EQ(got->items[4].offset, want.hidden);
  EXPECT_EQ(got->items[4].cells, want.hidden_rows);
  EXPECT_EQ(got->bytes, want.bytes);
  // The drafter ranges for its caches.
  for (const std::uint32_t positions : {1U, 300U, 8192U}) {
    for (const std::uint32_t align : {256U, 2048U}) {
      auto used = md::UsedThrough(*got, positions, align);
      ASSERT_TRUE(used.has_value());
      const std::uint64_t cells =
          std::min<std::uint64_t>(want.cells, (positions + align - 1) / align * align);
      const std::uint64_t blocks = (cells + p.indexer_ratio - 1) / p.indexer_ratio;
      EXPECT_EQ((*used)[0].bytes, cells * kv);
      EXPECT_EQ((*used)[1].bytes, cells * kv);
      EXPECT_EQ((*used)[2].bytes, cells * p.indexer_head_dim * 4);
      EXPECT_EQ((*used)[3].bytes, blocks * p.indexer_head_dim * 2);
      // The streams whole: the runner names their padded bytes, the same
      // 2 MiB extents.
      EXPECT_EQ((*used)[4].offset, want.hidden);
      EXPECT_EQ(((*used)[4].offset + (*used)[4].bytes + kExtent - 1) / kExtent,
                (want.bytes + kExtent - 1) / kExtent);
    }
  }
}

// --------------------------------------------------------------- DeepSeek

Layers Dsv4Contracts(const fam::Dsv4Profile& p, fam::Dsv4Window window) {
  Layers layers;
  const auto compressed = [](std::string name, StateKind kind, std::uint64_t cell,
                             std::uint32_t ratio) {
    return StateTensorContract{.name = std::move(name),
                               .kind = kind,
                               .cell_bytes = cell,
                               .cells = CellRule::kPerBlock,
                               .block_ratio = ratio,
                               .basis = md::BlockBasis::kPositions,
                               .dummy_last = true,
                               .rollback = Rollback::kSnapshot};
  };
  // Each compressor's ring of its recent positions' projections: position
  // p in row p mod rows, saved by the verify row that persists it.
  const auto ring = [](std::string name, std::uint64_t cell, std::uint32_t rows) {
    return StateTensorContract{.name = std::move(name),
                               .kind = StateKind::kCompressor,
                               .encoding = Encoding::kF32,
                               .cell_bytes = cell,
                               .cells = CellRule::kPositionRing,
                               .fixed_cells = rows,
                               .rollback = Rollback::kSnapshot};
  };
  for (std::uint32_t il = 0; il < p.layers; ++il) {
    StateContract c;
    const std::uint64_t raw = std::uint64_t{p.head_dim} * 2;
    if (window == fam::Dsv4Window::kFull) {
      c.tensors.push_back({.name = "raw",
                           .kind = StateKind::kKv,
                           .cell_bytes = raw,
                           .rollback = Rollback::kSnapshot});
    } else {
      c.tensors.push_back({.name = "raw",
                           .kind = StateKind::kRing,
                           .cell_bytes = raw,
                           .cells = CellRule::kRing,
                           .window = p.window,
                           .ring_reads_whole = true,
                           .rollback = Rollback::kSnapshot});
    }
    const std::uint64_t hd2 = 2ULL * p.head_dim * 4;
    const std::uint64_t ihd2 = 2ULL * p.indexer_head_dim * 4;
    if (p.compress_ratios[il] == fam::kDsv4CsaRatio) {
      constexpr std::uint32_t kCsaBase = 2U * fam::kDsv4CsaRatio;
      constexpr std::uint32_t kCsaRing =
          ((std::max<std::uint32_t>(kCsaBase, 32U) + kCsaBase - 1U) / kCsaBase) * kCsaBase;
      c.tensors.push_back(compressed("csa", StateKind::kCompressed, std::uint64_t{p.head_dim} * 2,
                                     fam::kDsv4CsaRatio));
      c.tensors.push_back(ring("csa_kv", hd2, kCsaRing));
      c.tensors.push_back(ring("csa_score", hd2, kCsaRing));
      c.tensors.push_back(compressed("lid", StateKind::kIndex,
                                     std::uint64_t{p.indexer_head_dim} * 2, fam::kDsv4CsaRatio));
      c.tensors.push_back(ring("lid_kv", ihd2, kCsaRing));
      c.tensors.push_back(ring("lid_score", ihd2, kCsaRing));
    } else if (p.compress_ratios[il] == fam::kDsv4HcaRatio) {
      constexpr std::uint32_t kHcaRing =
          ((std::max<std::uint32_t>(fam::kDsv4HcaRatio, 32U) + fam::kDsv4HcaRatio - 1U) /
           fam::kDsv4HcaRatio) *
          fam::kDsv4HcaRatio;
      c.tensors.push_back(compressed("hca", StateKind::kCompressed, std::uint64_t{p.head_dim} * 2,
                                     fam::kDsv4HcaRatio));
      c.tensors.push_back(ring("hca_kv", std::uint64_t{p.head_dim} * 4, kHcaRing));
      c.tensors.push_back(ring("hca_score", std::uint64_t{p.head_dim} * 4, kHcaRing));
    }
    layers.push_back({il, std::move(c)});
  }
  return layers;
}

// DeepSeek V4's ranges in closed form, as the retired runner's were over
// its layout (fam::Dsv4State). What `positions` positions read: a full
// window's cells up to the next 256, a ring whole; each compressed cache's
// visible rows up to the next 256 (at least 256) and its last (dummy) row;
// the compressor rings whole.
std::vector<StateRange> Dsv4UsedRef(const fam::Dsv4StateLayout& state, std::uint32_t positions) {
  using K = fam::Dsv4StateTensor::Kind;
  std::vector<StateRange> ranges;
  for (const auto& t : state.tensors) {
    std::uint64_t rows = t.ne1;
    bool compressed = false;
    if (t.kind == K::kRawK && state.window == fam::Dsv4Window::kFull) {
      rows = std::min(t.ne1, PadTo(positions, 256));
    } else if (t.kind == K::kCsaK || t.kind == K::kLidK || t.kind == K::kHcaK) {
      const std::uint64_t ratio = t.kind == K::kHcaK ? fam::kDsv4HcaRatio : fam::kDsv4CsaRatio;
      const std::uint64_t visible = (std::uint64_t{positions} + ratio - 1) / ratio;
      rows = std::min(t.ne1, std::max<std::uint64_t>(256, PadTo(visible, 256)));
      compressed = true;
    }
    if (rows != 0) ranges.push_back({.offset = t.offset, .bytes = rows * t.row_bytes()});
    if (compressed && rows < t.ne1) {
      ranges.push_back(
          {.offset = t.offset + ((t.ne1 - 1) * t.row_bytes()), .bytes = t.row_bytes()});
    }
  }
  return ranges;
}

// What later positions may overwrite: a full window's cells from
// `positions`, a ring whole; each compressed cache's rows from the block
// `positions` is in, and its dummy row (every chunk writes it); the
// compressor rings whole.
std::vector<StateRange> Dsv4CheckpointRef(const fam::Dsv4StateLayout& state,
                                          std::uint32_t positions) {
  using K = fam::Dsv4StateTensor::Kind;
  std::vector<StateRange> writes;
  for (const auto& t : state.tensors) {
    std::uint64_t first = 0;
    if (t.kind == K::kRawK && state.window == fam::Dsv4Window::kFull) {
      first = positions;
    } else if (t.kind == K::kCsaK || t.kind == K::kLidK || t.kind == K::kHcaK) {
      const std::uint64_t ratio = t.kind == K::kHcaK ? fam::kDsv4HcaRatio : fam::kDsv4CsaRatio;
      first = positions / ratio;
      writes.push_back(
          {.offset = t.offset + ((t.ne1 - 1) * t.row_bytes()), .bytes = t.row_bytes()});
    }
    first = std::min(first, t.ne1);
    if (first < t.ne1) {
      writes.push_back(
          {.offset = t.offset + (first * t.row_bytes()), .bytes = (t.ne1 - first) * t.row_bytes()});
    }
  }
  return writes;
}

// Every byte a chunk of `rows` rows after `past` positions writes, by the
// row that writes it: its position's window cell in every layer, each
// compressor ring row it is the chunk's last position of (both the
// projections' and the scores'), and each compressed row of the block its
// position completes; and as scratch, whatever is accepted, each
// compressor's dummy block (a CSA compressor pads the chunk to a block per
// ratio rows, an HCA one to one block), written to its cache's last row.
struct Dsv4WritesRef {
  std::vector<std::vector<StateRange>> rows;
  std::vector<StateRange> scratch;
};
Dsv4WritesRef Dsv4ChunkWritesRef(const fam::Dsv4Profile& p, const fam::Dsv4StateLayout& state,
                                 std::uint32_t past, std::uint32_t rows) {
  using K = fam::Dsv4StateTensor::Kind;
  Dsv4WritesRef out;
  out.rows.resize(rows);
  const auto at = [](const fam::Dsv4StateTensor& t, std::uint64_t row) {
    return StateRange{.offset = t.offset + (row * t.row_bytes()), .bytes = t.row_bytes()};
  };
  const auto compressor = [&](std::uint32_t il, std::uint32_t ratio, std::uint32_t ring, K kv_kind,
                              K score_kind, K cache_kind) {
    const auto* kv = state.Find(il, kv_kind);
    const auto* score = state.Find(il, score_kind);
    const auto* cache = state.Find(il, cache_kind);
    ASSERT_TRUE(kv != nullptr && score != nullptr && cache != nullptr);
    std::map<std::uint64_t, std::uint32_t> kept;  // ring row -> its last chunk row
    std::uint32_t blocks = 0;
    for (std::uint32_t i = 0; i < rows; ++i) {
      const std::uint64_t pos = std::uint64_t{past} + i;
      kept[pos % ring] = i;
      if ((pos + 1) % ratio == 0) {
        out.rows[i].push_back(at(*cache, pos / ratio));
        ++blocks;
      }
    }
    for (const auto& [row, i] : kept) {
      out.rows[i].push_back(at(*kv, row));
      out.rows[i].push_back(at(*score, row));
    }
    const std::uint32_t padded = ratio == fam::kDsv4CsaRatio ? (rows + ratio - 1) / ratio : 1;
    if (blocks < padded) out.scratch.push_back(at(*cache, cache->ne1 - 1));
  };
  for (std::uint32_t il = 0; il < p.layers; ++il) {
    const auto* raw = state.Find(il, K::kRawK);
    if (raw == nullptr) {
      ADD_FAILURE() << "no window cache in layer " << il;
      return out;
    }
    for (std::uint32_t i = 0; i < rows; ++i) {
      out.rows[i].push_back(at(*raw, (std::uint64_t{past} + i) % state.raw_cells));
    }
    const std::uint32_t ratio = p.compress_ratios[il];
    if (ratio == fam::kDsv4CsaRatio) {
      compressor(il, ratio, state.csa_state_rows, K::kCsaStateKv, K::kCsaStateScore, K::kCsaK);
      compressor(il, ratio, state.csa_state_rows, K::kLidStateKv, K::kLidStateScore, K::kLidK);
    } else if (ratio == fam::kDsv4HcaRatio) {
      compressor(il, ratio, state.hca_state_rows, K::kHcaStateKv, K::kHcaStateScore, K::kHcaK);
    }
  }
  return out;
}

// The DSpark ring cells a target chunk's injection writes, by chunk row:
// its last min(rows, ring) rows' positions' cells, in every block's ring.
std::vector<std::vector<StateRange>> DsparkWritesRef(const fam::DsparkProfile& d,
                                                     const fam::DsparkStateLayout& state,
                                                     std::uint32_t past, std::uint32_t rows) {
  std::vector<std::vector<StateRange>> out(rows);
  const std::uint64_t cell = std::uint64_t{d.blocks.head_dim} * 2;
  for (std::uint32_t i = rows - std::min(rows, state.ring); i < rows; ++i) {
    const std::uint64_t at = (std::uint64_t{past} + i) % state.ring;
    for (const std::uint64_t offset : state.offsets) {
      out[i].push_back({.offset = offset + (at * cell), .bytes = cell});
    }
  }
  return out;
}

TEST(StateContractTest, DeepSeekContractsReproduceBothWindowsUsedStateAndCheckpointWrites) {
  const auto& p = fam::Dsv4Flash();
  for (const auto window : {fam::Dsv4Window::kFull, fam::Dsv4Window::kRing}) {
    for (const auto& [context, rows] : {std::pair{4096U, 512U}, {65536U, 2048U}, {1000U, 128U}}) {
      auto want = fam::Dsv4State(p, context, rows, window);
      ASSERT_TRUE(want.has_value()) << want.error();
      const Layers contracts = Dsv4Contracts(p, window);
      auto got = md::Layout(contracts, context, rows);
      ASSERT_TRUE(got.has_value()) << got.error();
      ASSERT_EQ(got->items.size(), want->tensors.size());
      for (std::size_t i = 0; i < got->items.size(); ++i) {
        EXPECT_EQ(got->items[i].offset, want->tensors[i].offset) << i;
        EXPECT_EQ(got->items[i].bytes, want->tensors[i].bytes) << i;
      }
      EXPECT_EQ(got->bytes, want->bytes);
      for (const std::uint32_t positions :
           {0U, 1U, 3U, 4U, 5U, 127U, 128U, 129U, 255U, 256U, 257U, 1023U, context - 1, context}) {
        if (positions > context) continue;
        auto used = md::UsedThrough(*got, positions);
        ASSERT_TRUE(used.has_value());
        ExpectSame(*used, Dsv4UsedRef(*want, positions),
                   std::format("DeepSeek used at {}", positions));
        auto writes = md::CheckpointWrites(*got, positions);
        ASSERT_TRUE(writes.has_value());
        ExpectSame(*writes, Dsv4CheckpointRef(*want, positions),
                   std::format("DeepSeek checkpoint at {}", positions));
      }
    }
  }
}

// DeepSeek V4's compressed contract under extent sharing (D-146, R3e3): at
// the serving shape the models test forks at (32,768 cells, 4,096-row
// chunks, 20,005 positions), extents are shared, and every byte a shared
// extent holds is a completed block of a compressed cache (CSA, the
// indexer's keys, HCA) or, in the full window, a committed raw cell: never
// the raw ring, a compressor ring, the block under construction or the
// dummy row.
TEST(StateContractTest, DeepSeekSharesOnlyCompletedCompressedBlocks) {
  const auto& p = fam::Dsv4Flash();
  for (const auto window : {fam::Dsv4Window::kRing, fam::Dsv4Window::kFull}) {
    const auto layout = md::ExtentLayout(Dsv4Contracts(p, window), 32768, 4096, kExtent);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    for (const std::uint32_t n : {20005U, 20004U, 32768U, 15871U}) {
      const auto shared = md::ShareableExtents(*layout, n);
      ASSERT_TRUE(shared.has_value()) << shared.error();
      if (n == 20005) EXPECT_FALSE(shared->empty()) << "nothing shared at " << n;
      for (const std::uint64_t e : *shared) {
        const std::uint64_t begin = e * kExtent;
        const std::uint64_t end = begin + kExtent;
        for (const auto& item : layout->items) {
          if (item.offset + item.bytes <= begin || item.offset >= end) continue;
          const auto& c = item.contract;
          std::uint64_t done = 0;  // cells wholly written by `n` positions
          if (c.cells == CellRule::kPerBlock) {
            // The dummy row is the cache's last cell, among the done ones
            // only at the full context, where no step writes it again.
            done = n / c.block_ratio;
          } else if (c.kind == StateKind::kKv) {
            done = n;
          }
          // The part of the item the extent holds lies in its done cells.
          EXPECT_LE(std::min(end, item.offset + item.bytes), item.offset + (done * c.cell_bytes))
              << c.name << " of layer " << item.layer << " at " << n << ": extent " << e;
        }
      }
    }
  }
}

TEST(StateContractTest, AdjacentBanksAreDerivedFromActualOffsetsWithoutChangingLayouts) {
  const auto& profile = fam::Dsv4Flash();
  const auto contracts = Dsv4Contracts(profile, fam::Dsv4Window::kRing);
  const auto layer = static_cast<std::uint32_t>(std::ranges::find(profile.compress_ratios, 4U) -
                                                profile.compress_ratios.begin());
  ASSERT_LT(layer, profile.layers);
  for (const auto alignment : std::array<std::uint64_t, 2>{256, kExtent}) {
    auto layout = md::Layout(contracts, 65536, 512, alignment);
    ASSERT_TRUE(layout);
    const auto raw = std::ranges::find_if(
        layout->items, [&](const auto& item) { return item.layer == layer && item.tensor == 0; });
    ASSERT_NE(raw, layout->items.end());
    const std::array slices{md::StateSlice{.layer = layer, .tensor = 0, .cells = raw->cells},
                            md::StateSlice{.layer = layer, .tensor = 1, .cells = 256}};
    const auto before = md::KeptLayoutId({}, std::span(&*layout, 1));
    const auto bank = md::ContiguousStateSpan(*layout, slices);
    EXPECT_EQ(md::KeptLayoutId({}, std::span(&*layout, 1)), before);
    if (alignment == kExtent) {
      EXPECT_FALSE(bank);  // raw's 768KiB is followed by an alignment gap
      continue;
    }
    ASSERT_TRUE(bank);
    EXPECT_EQ(bank->range.offset, raw->offset);
    EXPECT_EQ(bank->range.bytes, (raw->cells + 256) * raw->contract.cell_bytes);
    EXPECT_EQ(bank->encoding, Encoding::kF16);
    auto used = md::UsedThrough(*layout, 512, 2048);
    ASSERT_TRUE(used);
    // The span's raw and compressed portions must both be paid for by
    // the existing closure. Do not infer backing from adjacency alone.
    std::uint64_t covered = bank->range.offset;
    for (const auto& range : *used) {
      if (range.offset <= covered && covered < range.offset + range.bytes)
        covered = range.offset + range.bytes;
      if (covered >= bank->range.offset + bank->range.bytes) break;
    }
    EXPECT_GE(covered, bank->range.offset + bank->range.bytes);
  }
}

TEST(StateContractTest, BankFactsRejectGapsForeignOrRepeatedItemsAndMalformedRanges) {
  const Layers contracts{
      {3, {.tensors = {{.name = "a", .cell_bytes = 1024}, {.name = "b", .cell_bytes = 1024}}}}};
  auto layout = md::Layout(contracts, 512, 128);
  ASSERT_TRUE(layout);
  const std::array slices{md::StateSlice{.layer = 3, .tensor = 0, .cells = 512},
                          md::StateSlice{.layer = 3, .tensor = 1, .cells = 256}};
  ASSERT_TRUE(md::ContiguousStateSpan(*layout, slices));
  const auto refuse_slices = [&](const auto& change) {
    auto bad = slices;
    change(bad);
    EXPECT_FALSE(md::ContiguousStateSpan(*layout, bad));
  };
  refuse_slices([](auto& s) { std::swap(s[0], s[1]); });
  refuse_slices([](auto& s) { --s[0].cells; });
  refuse_slices([](auto& s) { ++s[1].first; });
  refuse_slices([](auto& s) { s[1].layer = 4; });
  refuse_slices([](auto& s) { s[1].tensor = 0; });
  refuse_slices([](auto& s) { s[1].tensor = 9; });
  refuse_slices([](auto& s) { s[1].cells = 513; });
  refuse_slices([](auto& s) { s[1].first = std::numeric_limits<std::uint64_t>::max(); });
  refuse_slices([](auto& s) { s[0].cells = 0; });
  const auto refuse_layout = [&](const auto& change) {
    auto bad = *layout;
    change(bad);
    EXPECT_FALSE(md::ContiguousStateSpan(bad, slices));
  };
  refuse_layout([](auto& s) { ++s.items[1].offset; });
  refuse_layout([](auto& s) { --s.items[1].offset; });
  refuse_layout([](auto& s) { s.items[1].contract.encoding = Encoding::kF32; });
  refuse_layout([](auto& s) { s.items[1].contract.borrowed_from_target = true; });
  refuse_layout([](auto& s) { s.items.push_back(s.items[1]); });
  refuse_layout([](auto& s) { --s.items[1].bytes; });
  refuse_layout([](auto& s) { s.items[1].offset = std::numeric_limits<std::uint64_t>::max(); });
  refuse_layout([](auto& s) { s.bytes = 1; });
  refuse_layout([](auto& s) {
    auto other = s.items[0];
    other.tensor = 2;
    s.items.push_back(other);
  });
  refuse_layout([](auto& s) {
    s.borrowed.push_back({.layer = 3, .tensor = 0, .contract = s.items[0].contract});
  });
  // Slice adjacency cannot hide overlapping full allocations: these slices
  // meet at 256KiB, but A's unseen tail aliases B's first half.
  auto overlap = *layout;
  overlap.items[1].offset = 256 * 1024;
  auto short_first = slices;
  short_first[0].cells = 256;
  EXPECT_FALSE(md::ContiguousStateSpan(overlap, short_first));
  EXPECT_FALSE(md::ContiguousStateSpan(*layout, {}));
}

// ------------------------------------------------------------ the general

md::StateLayoutDerived Mixed() {
  const Layers layers = {
      {0,
       {.tensors = {{.name = "k", .kind = StateKind::kKv, .cell_bytes = 512},
                    {.name = "ring",
                     .kind = StateKind::kRing,
                     .cell_bytes = 256,
                     .cells = CellRule::kRing,
                     .window = 64,
                     .cell_pad = 1,
                     .rollback = Rollback::kSnapshot},
                    {.name = "blocks",
                     .kind = StateKind::kCompressed,
                     .cell_bytes = 256,
                     .cells = CellRule::kPerBlock,
                     .block_ratio = 4,
                     .cell_pad = 1,
                     .dummy_last = true,
                     .partial_blocks = true,
                     .rollback = Rollback::kSnapshot},
                    {.name = "recurrent",
                     .kind = StateKind::kRecurrent,
                     .encoding = Encoding::kF32,
                     .cell_bytes = 1024,
                     .cells = CellRule::kFixed,
                     .fixed_cells = 1,
                     .rollback = Rollback::kSnapshot},
                    {.name = "target_k", .cell_bytes = 512, .borrowed_from_target = true}}}}};
  return md::Layout(layers, 1024, 16).value();
}

TEST(StateContractTest, AVerifySavesEachRowsCellsAndBlocksAndRestoresScratchWhatever) {
  const auto layout = Mixed();
  ASSERT_EQ(layout.items.size(), 4U);  // the borrowed tensor has no bytes here
  ASSERT_EQ(layout.borrowed.size(), 1U);
  const auto& ring = layout.items[1];
  const auto& blocks = layout.items[2];
  // The recurrent state is rewritten whole: only a commit rebuilds its kept
  // rows, so a verify without one is refused.
  EXPECT_FALSE(md::WritesFor(layout, 78, 4).has_value());
  // Rows 78..81: the ring (80 cells) wraps after row 79; block 19 completes
  // at row 1 (position 79), and block 20 is partly written by row 3
  // (partial blocks: the chunk's last row in it).
  auto writes = md::WritesFor(layout, 78, 4, {.commits = true, .drafter = false});
  ASSERT_TRUE(writes.has_value()) << writes.error();
  ASSERT_EQ(writes->rows.size(), 4U);
  ASSERT_EQ(ring.cells, 80U);
  // The per-position cache truncates: no saves of its own.
  EXPECT_EQ(writes->rows[0].size(), 1U);
  EXPECT_EQ(writes->rows[0][0].offset, ring.offset + (78 * 256));
  EXPECT_EQ(writes->rows[2][0].offset, ring.offset);  // position 80, cell 0
  ASSERT_EQ(writes->rows[1].size(), 2U);
  EXPECT_EQ(writes->rows[1][1].offset, blocks.offset + (19 * 256));
  ASSERT_EQ(writes->rows[3].size(), 2U);
  EXPECT_EQ(writes->rows[3][1].offset, blocks.offset + (20 * 256));
  // The chunk completes its one block: no dummy row. The recurrent state is
  // restored whatever is kept, for the commit to rebuild.
  ASSERT_EQ(writes->scratch.size(), 1U);
  EXPECT_EQ(writes->scratch[0].offset, layout.items[3].offset);
  EXPECT_EQ(writes->scratch[0].bytes, 1024U);
  // Two rows completing no block write the dummy row.
  auto short_chunk = md::WritesFor(layout, 80, 2, {.commits = true, .drafter = false});
  ASSERT_TRUE(short_chunk.has_value());
  ASSERT_EQ(short_chunk->scratch.size(), 2U);
  EXPECT_EQ(short_chunk->scratch[0].offset, blocks.offset + ((blocks.cells - 1) * 256));
  EXPECT_EQ(short_chunk->scratch[1].offset, layout.items[3].offset);
  EXPECT_EQ(short_chunk->rows[1].back().offset, blocks.offset + (20 * 256));
  // Every saved byte is a chunk write.
  for (const auto& [past, rows] : {std::pair{78U, 4U}, {80U, 2U}}) {
    auto saved = md::WritesFor(layout, past, rows, {.commits = true, .drafter = false});
    auto chunk = md::ChunkWrites(layout, past, rows);
    ASSERT_TRUE(saved.has_value() && chunk.has_value());
    const auto inside = [&](const StateRange& r) {
      return std::ranges::any_of(*chunk, [&](const StateRange& w) {
        return r.offset >= w.offset && r.offset + r.bytes <= w.offset + w.bytes;
      });
    };
    for (const auto& row : saved->rows) {
      for (const auto& r : row) EXPECT_TRUE(inside(r)) << r.offset;
    }
    for (const auto& r : saved->scratch) EXPECT_TRUE(inside(r)) << r.offset;
  }
  // The bound holds every verify's saves, wherever it starts.
  for (const std::uint32_t rows : {1U, 3U, 4U, 9U, 16U}) {
    auto bound = md::VerifySaveBound(layout, rows, {.commits = true, .drafter = false});
    ASSERT_TRUE(bound.has_value()) << bound.error();
    for (std::uint32_t past = 0; past + rows <= 200; ++past) {
      auto saved = md::WritesFor(layout, past, rows, {.commits = true, .drafter = false});
      ASSERT_TRUE(saved.has_value());
      std::uint64_t ranges = saved->scratch.size(), bytes = 0;
      for (const auto& r : saved->scratch) bytes += (r.bytes + 255) / 256 * 256;
      for (const auto& row : saved->rows) {
        ranges += row.size();
        for (const auto& r : row) bytes += (r.bytes + 255) / 256 * 256;
      }
      EXPECT_LE(ranges, bound->ranges) << past << "+" << rows;
      EXPECT_LE(bytes, bound->bytes) << past << "+" << rows;
    }
  }
  // A state that cannot roll back refuses a verify.
  const Layers ring_only = {{0,
                             {.tensors = {{.name = "ring",
                                           .kind = StateKind::kRing,
                                           .cell_bytes = 256,
                                           .cells = CellRule::kRing,
                                           .window = 64,
                                           .rollback = Rollback::kNone}}}}};
  auto refusing = md::Layout(ring_only, 1024, 16);
  ASSERT_TRUE(refusing.has_value());
  EXPECT_FALSE(md::WritesFor(*refusing, 0, 1).has_value());
  EXPECT_FALSE(md::VerifySaveBound(*refusing, 1).has_value());
  const md::VerifyScope commits{.commits = true, .drafter = false};
  // Nor fixed state or partial blocks that truncate: a verify writes them
  // for the kept rows too (fixed state whole; with blocks 4 positions wide,
  // rows 78..81 update block 19 for kept position 78 as for rejected 79),
  // commit or not, the target's own or a tap it writes. Snapshot partial
  // blocks, restored, hold none of the kept rows' part: a commit rebuilds
  // it, as it does fixed state.
  for (const bool partial : {false, true}) {
    for (const Rollback rollback : {Rollback::kTruncate, Rollback::kSnapshot}) {
      md::StateTensorContract t{.name = "s",
                                .kind = partial ? StateKind::kBlockKeys : StateKind::kRecurrent,
                                .cell_bytes = 256,
                                .cells = partial ? CellRule::kPerBlock : CellRule::kFixed,
                                .block_ratio = partial ? 4U : 0U,
                                .fixed_cells = partial ? 0U : 1U,
                                .partial_blocks = partial,
                                .rollback = rollback};
      const Layers own = {{0, {.tensors = {t}}}};
      t.target_writes = true;
      const Layers tap = {{0, {.tensors = {t}}}};
      for (const auto& [layers, scope] :
           {std::pair{own, md::VerifyScope{}}, std::pair{tap, md::VerifyScope{.drafter = true}}}) {
        auto one = md::Layout(layers, 1024, 16);
        ASSERT_TRUE(one.has_value()) << one.error();
        const auto what =
            std::format("partial {} rollback {}", partial, static_cast<int>(rollback));
        EXPECT_FALSE(md::WritesFor(*one, 78, 4, scope).has_value()) << what;
        EXPECT_FALSE(md::VerifySaveBound(*one, 4, scope).has_value()) << what;
        md::VerifyScope with = scope;
        with.commits = true;
        EXPECT_EQ(md::WritesFor(*one, 78, 4, with).has_value(), rollback == Rollback::kSnapshot)
            << what;
      }
    }
  }
  EXPECT_FALSE(md::WritesFor(layout, 1020, 5, commits).has_value());  // past the context
  EXPECT_FALSE(md::WritesFor(layout, 0, 17, commits).has_value());    // past the chunk bound
}

TEST(StateContractTest, VerifyScopesCommitsPositionRingsAndTheTargetsWritesIntoADrafter) {
  const Layers layers = {{0,
                          {.tensors = {{.name = "kv", .kind = StateKind::kKv, .cell_bytes = 256},
                                       {.name = "recurrent",
                                        .kind = StateKind::kRecurrent,
                                        .encoding = Encoding::kF32,
                                        .cell_bytes = 1024,
                                        .cells = CellRule::kFixed,
                                        .fixed_cells = 1,
                                        .rollback = Rollback::kCommit},
                                       {.name = "compressor",
                                        .kind = StateKind::kCompressor,
                                        .encoding = Encoding::kF32,
                                        .cell_bytes = 512,
                                        .cells = CellRule::kPositionRing,
                                        .fixed_cells = 8,
                                        .rollback = Rollback::kSnapshot},
                                       {.name = "tap",
                                        .kind = StateKind::kFeatures,
                                        .cell_bytes = 256,
                                        .cells = CellRule::kPerRow,
                                        .row_carry = 1,
                                        .rollback = Rollback::kSnapshot,
                                        .target_writes = true}}}}};
  auto layout = md::Layout(layers, 4096, 16);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  const auto& ring = layout->items[2];
  const auto& tap = layout->items[3];
  EXPECT_EQ(ring.cells, 8U);  // whatever the context
  EXPECT_EQ(tap.cells, 17U);
  // A position ring is read and checkpointed whole; a chunk writes its
  // rows' cells, wrapped.
  auto used = md::UsedThrough(*layout, 3);
  ASSERT_TRUE(used.has_value());
  EXPECT_EQ((*used)[2].offset, ring.offset);
  EXPECT_EQ((*used)[2].bytes, ring.bytes);
  auto chunk = md::ChunkWrites(*layout, 6, 4);
  ASSERT_TRUE(chunk.has_value());
  EXPECT_EQ((*chunk)[2].offset, ring.offset + (6 * 512));
  EXPECT_EQ((*chunk)[2].bytes, 2U * 512);
  EXPECT_EQ((*chunk)[3].offset, ring.offset);
  EXPECT_EQ((*chunk)[3].bytes, 2U * 512);
  // kCommit state: refused without a commit, never saved with one.
  EXPECT_FALSE(md::WritesFor(*layout, 6, 4).has_value());
  auto writes = md::WritesFor(*layout, 6, 4, {.commits = true, .drafter = false});
  ASSERT_TRUE(writes.has_value()) << writes.error();
  EXPECT_TRUE(writes->scratch.empty());
  // Row i: its ring row (positions 6..9 in rows 6, 7, 0, 1) and its tap
  // row (1 + i); the per-position cache truncates.
  for (std::uint32_t i = 0; i < 4; ++i) {
    ASSERT_EQ(writes->rows[i].size(), i == 0 ? 3U : 2U) << i;
    EXPECT_EQ(writes->rows[i][0].offset, ring.offset + (((6 + i) % 8) * 512)) << i;
    EXPECT_EQ(writes->rows[i][1].offset, tap.offset + ((1 + i) * 256)) << i;
  }
  // The ring cannot take a verify writing a cell twice.
  EXPECT_FALSE(md::WritesFor(*layout, 0, 9, {.commits = true, .drafter = false}).has_value());
  // Nor a snapshot save cells the range copies cannot move (Q8_0's 34
  // bytes); truncated, they need no save.
  Layers q8 = {{0,
                {.tensors = {{.name = "kv",
                              .kind = StateKind::kKv,
                              .encoding = Encoding::kQ8_0,
                              .cell_bytes = 34,
                              .rollback = Rollback::kSnapshot}}}}};
  auto blocks = md::Layout(q8, 4096, 16);
  ASSERT_TRUE(blocks.has_value()) << blocks.error();
  EXPECT_FALSE(md::WritesFor(*blocks, 0, 2).has_value());
  q8[0].second.tensors[0].rollback = Rollback::kTruncate;
  blocks = md::Layout(q8, 4096, 16);
  ASSERT_TRUE(blocks.has_value());
  EXPECT_TRUE(md::WritesFor(*blocks, 0, 2).has_value());
  // Over a drafter's stage, the target's verify saves only what it writes
  // there (the tap): not the drafter's own state, whatever its rollback.
  auto drafter = md::WritesFor(*layout, 6, 4, {.commits = false, .drafter = true});
  ASSERT_TRUE(drafter.has_value()) << drafter.error();
  for (std::uint32_t i = 0; i < 4; ++i) {
    ASSERT_EQ(drafter->rows[i].size(), i == 0 ? 2U : 1U);
    EXPECT_EQ(drafter->rows[i][0].offset, tap.offset + ((1 + i) * 256));
  }
  // A borrowed tensor names its target's tensor of that name and layer.
  const Layers assistant = {
      {0, {.tensors = {{.name = "own", .kind = StateKind::kKv, .cell_bytes = 256}}}},
      {1,
       {.tensors = {{.name = "kv",
                     .kind = StateKind::kKv,
                     .cell_bytes = 256,
                     .borrowed_from_target = true,
                     .target_layer = 0}}}}};
  auto view = md::Layout(assistant, 4096, 16);
  ASSERT_TRUE(view.has_value()) << view.error();
  ASSERT_EQ(view->borrowed.size(), 1U);
  EXPECT_EQ(md::BorrowedItem(*layout, view->borrowed[0]), &layout->items[0]);
  auto elsewhere = view->borrowed[0];
  elsewhere.contract.target_layer = 3;
  EXPECT_EQ(md::BorrowedItem(*layout, elsewhere), nullptr);
}

// The widest verify a derived default may build (component_build's
// history_rows clamp): a ring a verify saves bounds it at its cells, as
// WritesFor refuses one row wider (what an explicit override still meets);
// a ring it never saves does not.
TEST(StateContractTest, VerifyRowsBoundIsTheWidestVerifyTheStagesSaves) {
  const auto ring = [](std::uint32_t cells, Rollback rollback, bool target_writes = false) {
    return StateTensorContract{
        .name = "ring",
        .kind = target_writes ? StateKind::kFeatures : StateKind::kCompressor,
        .encoding = Encoding::kF32,
        .cell_bytes = 512,
        .cells = CellRule::kPositionRing,
        .fixed_cells = cells,
        .rollback = rollback,
        .target_writes = target_writes};
  };
  const StateTensorContract kv{.name = "kv", .kind = StateKind::kKv, .cell_bytes = 256};
  const auto stage = [&](std::vector<StateTensorContract> tensors) {
    tensors.insert(tensors.begin(), kv);
    return md::Layout(Layers{{0, {.tensors = std::move(tensors)}}}, 4096, 16).value();
  };
  // No ring: the chunk bound.
  EXPECT_EQ(md::VerifyRowsBound(std::array{stage({})}), 16U);
  EXPECT_EQ(md::VerifyRowsBound(std::span<const md::StateLayoutDerived>{}),
            std::numeric_limits<std::uint32_t>::max());
  // A saved 8-cell ring (DeepSeek V4's compressor state) bounds it at 8:
  // WritesFor admits 8 rows from any past and refuses 9.
  const auto saved = stage({ring(8, Rollback::kSnapshot)});
  EXPECT_EQ(md::VerifyRowsBound(std::array{saved}), 8U);
  for (const std::uint32_t past : {0U, 5U, 100U}) {
    EXPECT_TRUE(md::WritesFor(saved, past, 8).has_value()) << past;
    EXPECT_FALSE(md::WritesFor(saved, past, 9).has_value()) << past;
  }
  EXPECT_FALSE(md::VerifySaveBound(saved, 9).has_value());
  // Rings a verify never saves bound nothing: one that truncates (rejected
  // rows' cells never read), one a commit rebuilds, and in a drafter stage
  // one the target's step never writes.
  EXPECT_EQ(md::VerifyRowsBound(std::array{stage({ring(4, Rollback::kTruncate)})}), 16U);
  EXPECT_EQ(md::VerifyRowsBound(std::array{stage({ring(4, Rollback::kCommit)})}), 16U);
  EXPECT_EQ(md::VerifyRowsBound(std::array{stage({}), saved}), 16U);
  // The target's writes into a drafter's saved ring bound it.
  EXPECT_EQ(md::VerifyRowsBound(std::array{stage({}), stage({ring(8, Rollback::kSnapshot, true)})}),
            8U);
  // The real contracts: DeepSeek V4's compressor rings (rounded to >= 32
  // cells) bound its verify; Qwen3.8 and its MTP drafter save no ring, so only
  // the chunk bound does.
  const auto dsv4 =
      md::Layout(Dsv4Contracts(fam::Dsv4Flash(), fam::Dsv4Window::kRing), 4096, 512).value();
  EXPECT_EQ(md::VerifyRowsBound(std::array{dsv4}), 32U);
  EXPECT_FALSE(md::WritesFor(dsv4, 0, 33U).has_value());
  const auto& qwen = fam::Qwen38Flash();
  const std::array qwen_stages{md::Layout(QwenContracts(qwen), 8192, 512).value(),
                               md::Layout(QwenMtpContracts(qwen), 8192, 512).value()};
  EXPECT_EQ(md::VerifyRowsBound(qwen_stages), 512U);
}

// DeepSeek V4's verify (the retired runner's snapshot plan, in closed form):
// each row's window cell, the compressor ring rows it persists and the
// compressed rows it completes, and the dummy rows as scratch, in both
// window modes.
TEST(StateContractTest, DeepSeekVerifySavesAreItsContractsWritesByteForByte) {
  const auto& p = fam::Dsv4Flash();
  for (const auto window : {fam::Dsv4Window::kFull, fam::Dsv4Window::kRing}) {
    for (const auto& [context, max_rows] : {std::pair{4096U, 512U}, {65536U, 2048U}}) {
      auto state = fam::Dsv4State(p, context, max_rows, window);
      ASSERT_TRUE(state.has_value()) << state.error();
      auto layout = md::Layout(Dsv4Contracts(p, window), context, max_rows);
      ASSERT_TRUE(layout.has_value()) << layout.error();
      for (const std::uint32_t past : {0U, 1U, 2U, 3U, 4U, 5U, 7U, 8U, 126U, 127U, 128U, 129U, 250U,
                                       255U, 256U, 1020U, context - 8}) {
        for (std::uint32_t rows = 1; rows <= 8; ++rows) {
          const Dsv4WritesRef want = Dsv4ChunkWritesRef(p, *state, past, rows);
          auto got = md::WritesFor(*layout, past, rows);
          ASSERT_TRUE(got.has_value()) << got.error();
          const auto what = std::format("DeepSeek verify {}+{}", past, rows);
          ASSERT_EQ(want.rows.size(), rows);
          for (std::uint32_t i = 0; i < rows; ++i) {
            ExpectSameSet(got->rows[i], want.rows[i], std::format("{} row {}", what, i));
          }
          ExpectSameSet(got->scratch, want.scratch, what + " scratch");
        }
      }
    }
  }
}

// DSpark's ring, the drafter's stage, which the target's verify writes by
// its injection (DsparkWritesRef).
TEST(StateContractTest, DsparkVerifySavesAreItsContractsWritesByteForByte) {
  const auto& dp = fam::DsparkDeepSeekV4Flash();
  auto state = fam::DsparkState(dp, 16);
  ASSERT_TRUE(state.has_value()) << state.error();
  Layers layers;
  for (std::uint32_t il = 0; il < dp.blocks.layers; ++il) {
    layers.push_back({il,
                      {.tensors = {{.name = "ring",
                                    .kind = StateKind::kDrafterRing,
                                    .cell_bytes = std::uint64_t{dp.blocks.head_dim} * 2,
                                    .cells = CellRule::kPositionRing,
                                    .fixed_cells = dp.ring,
                                    .rollback = Rollback::kSnapshot,
                                    .target_writes = true}}}});
  }
  auto layout = md::Layout(layers, 65536, 16);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  ASSERT_EQ(layout->items.size(), state->offsets.size());
  for (std::size_t i = 0; i < layout->items.size(); ++i) {
    EXPECT_EQ(layout->items[i].offset, state->offsets[i]) << i;
  }
  EXPECT_EQ(layout->bytes, state->bytes);
  for (const std::uint32_t past : {0U, 1U, 250U, 254U, 255U, 256U, 1000U, 65520U}) {
    for (std::uint32_t rows = 1; rows <= 16; ++rows) {
      const auto want = DsparkWritesRef(dp, *state, past, rows);
      auto got = md::WritesFor(*layout, past, rows, {.commits = false, .drafter = true});
      ASSERT_TRUE(got.has_value()) << got.error();
      EXPECT_TRUE(got->scratch.empty());
      ASSERT_EQ(want.size(), rows);
      for (std::uint32_t i = 0; i < rows; ++i) {
        ExpectSameSet(got->rows[i], want[i],
                      std::format("DSpark verify {}+{} row {}", past, rows, i));
      }
    }
  }
}

// Extent sharing over every family's contracts as serving lays them out
// (ExtentLayout): Gemma 2 and 3 (GQA caches beside window rings), Qwen3.8
// (GDN's fixed state, QSA's per-position and partial block keys) and its
// MTP drafter, DeepSeek V4 in both window modes (compressed banks after
// their rings, dummy rows, compressor rings), DSpark's drafter ring, and
// a Q8_0 cache (cells of 1,088 bytes straddling extents): every
// test_support::ExpectForkPartition property at cuts around extents,
// blocks and the context's end.
TEST(StateContractTest, ForksPartitionEveryFamilysStateExactly) {
  const auto cuts = [](std::uint32_t context) {
    std::vector<std::uint32_t> out{0,    1,    127,  128,  129,  255,  256,  1000, 1927, 1928,
                                   2047, 2048, 2049, 4095, 4096, 4099, 8191, 8192, 8195};
    for (const std::uint32_t n : {context / 2, (context / 2) + 1, context - 1, context}) {
      out.push_back(n);
    }
    return out;
  };
  const auto check = [&](const Layers& layers, std::uint32_t context, std::uint32_t rows,
                         const std::string& what) {
    auto layout = md::ExtentLayout(layers, context, rows, kExtent);
    ASSERT_TRUE(layout.has_value()) << what << ": " << layout.error();
    llmp::test_support::ExpectForkPartitions(*layout, cuts(context), what);
  };
  check(GemmaContracts(fam::Gemma2_2B()), 8192, 128, "gemma2");
  check(GemmaContracts(fam::Gemma3_4BQat()), 8448, 512, "gemma3");
  check(QwenContracts(fam::Qwen38Flash()), 33792, 4096, "qwen38");
  check(QwenMtpContracts(fam::Qwen38Flash()), 8192, 512, "qwen38-mtp");
  for (const auto window : {fam::Dsv4Window::kFull, fam::Dsv4Window::kRing}) {
    for (const auto& [context, rows] : {std::pair{65536U, 2048U}, {4096U, 512U}}) {
      check(Dsv4Contracts(fam::Dsv4Flash(), window), context, rows,
            std::format("deepseek {} {}", window == fam::Dsv4Window::kFull ? "full" : "ring",
                        context));
    }
  }
  const auto& dp = fam::DsparkDeepSeekV4Flash();
  Layers dspark;
  for (std::uint32_t il = 0; il < dp.blocks.layers; ++il) {
    dspark.push_back({il,
                      {.tensors = {{.name = "ring",
                                    .kind = StateKind::kDrafterRing,
                                    .cell_bytes = std::uint64_t{dp.blocks.head_dim} * 2,
                                    .cells = CellRule::kPositionRing,
                                    .fixed_cells = dp.ring,
                                    .rollback = Rollback::kSnapshot,
                                    .target_writes = true}}}});
  }
  check(dspark, 65536, 16, "dspark");
  const auto q8 = md::CellBytes(Encoding::kQ8_0, 4 * 256);
  ASSERT_TRUE(q8.has_value());
  ASSERT_EQ(*q8, 1088U);
  Layers quantized;
  for (std::uint32_t il = 0; il < 4; ++il) {
    StateTensorContract k{
        .name = "k", .kind = StateKind::kKv, .encoding = Encoding::kQ8_0, .cell_bytes = *q8};
    StateTensorContract v = k;
    v.name = "v";
    quantized.push_back({il, {.tensors = {k, v}}});
  }
  check(quantized, 32768, 512, "q8_0");
}

// How a stage's plans depend on the read cells: whole where a tensor reads
// through them, else only up to the largest ring (an injected drafter ring
// or a whole-reading window reads min(its cells, the read cells)).
TEST(StateContractTest, ReadCellsBoundFollowsWhatReadsThem) {
  const auto layout = [](std::vector<StateTensorContract> tensors) {
    Layers layers{{0, {.tensors = std::move(tensors)}}};
    auto made = md::Layout(layers, 65536, 16);
    EXPECT_TRUE(made.has_value()) << made.error();
    return *made;
  };
  const auto ring = [](std::string name, std::uint32_t cells) {
    return StateTensorContract{.name = std::move(name),
                               .kind = StateKind::kDrafterRing,
                               .cell_bytes = 256,
                               .cells = CellRule::kPositionRing,
                               .fixed_cells = cells,
                               .rollback = Rollback::kSnapshot};
  };
  const StateTensorContract whole{.name = "window",
                                  .kind = StateKind::kRing,
                                  .cell_bytes = 256,
                                  .cells = CellRule::kRing,
                                  .window = 128,
                                  .ring_reads_whole = true,
                                  .rollback = Rollback::kSnapshot};
  EXPECT_EQ(md::ReadCellsBound(layout({ring("injected", 384)})), 384U);
  // The whole-reading ring's layout cells: pad(128 + 16 rows) = 256.
  EXPECT_EQ(md::ReadCellsBound(layout({whole, ring("a", 8), ring("b", 128)})), 256U);
  EXPECT_EQ(md::ReadCellsBound(layout({whole, ring("c", 384)})), 384U);
  EXPECT_EQ(md::ReadCellsBound(layout({whole})), 256U);
  EXPECT_EQ(md::ReadCellsBound(layout({ring("d", 8)})), 8U);
  EXPECT_EQ(md::ReadCellsBound(layout({whole, GemmaKv("k", 256, false, 0)})), std::nullopt);
  EXPECT_EQ(md::ReadCellsBound(layout({ring("a", 8), GemmaKv("k", 256, true, 512)})), std::nullopt);
  EXPECT_EQ(md::ReadCellsBound(md::StateLayoutDerived{}), std::nullopt);
}

TEST(StateContractTest, RepresentationsGroupKindsAndTruncateOnlyWhatCanRollBack) {
  const auto layout = Mixed();
  const auto plain = md::Representations(layout, "mixed", false);
  ASSERT_EQ(plain.size(), 4U);
  EXPECT_EQ(plain[0].name, "mixed.kv");
  EXPECT_EQ(plain[3].name, "mixed.recurrent");
  std::uint64_t total = 0;
  for (const auto& r : plain) {
    EXPECT_TRUE(md::IsValid(r)) << r.name;
    total += r.block_bytes.value();
  }
  EXPECT_EQ(total, layout.bytes);
  EXPECT_TRUE(plain[0].CanTruncate());   // a cell per position
  EXPECT_FALSE(plain[1].CanTruncate());  // a snapshot needs a verify's
  const auto speculative = md::Representations(layout, "mixed", true);
  for (const auto& r : speculative) EXPECT_TRUE(r.CanTruncate()) << r.name;
}

TEST(StateContractTest, KeptLayoutIdsAreNewAndChangeWithTheSpecAndAnyByteMeaning) {
  const auto layout = Mixed();
  llmp::base::Sha256Digest spec{};
  spec[0] = 1;
  const std::vector<md::StateLayoutDerived> one = {layout};
  const auto id = md::KeptLayoutId(spec, one);
  EXPECT_TRUE(id.starts_with("llmp-state-v2:")) << id;
  EXPECT_EQ(id.size(), std::string("llmp-state-v2:").size() + 64);
  EXPECT_EQ(md::KeptLayoutId(spec, one), id);
  std::set<std::string> ids = {id};
  auto other_spec = spec;
  other_spec[31] = 7;
  ids.insert(md::KeptLayoutId(other_spec, one));
  auto encoding = layout;
  encoding.items[0].contract.encoding = Encoding::kBF16;
  ids.insert(md::KeptLayoutId(spec, std::vector{encoding}));
  auto context = md::Layout(std::vector<std::pair<std::uint32_t, StateContract>>{}, 2048, 16);
  ASSERT_TRUE(context.has_value());
  ids.insert(md::KeptLayoutId(spec, std::vector{*context}));
  ids.insert(md::KeptLayoutId(spec, std::vector{layout, layout}));  // a drafter stage
  EXPECT_EQ(ids.size(), 5U);
  // Never one of the runners' own IDs.
  EXPECT_FALSE(id.starts_with("gemma"));
  EXPECT_FALSE(id.starts_with("qwen38-state/1"));
  EXPECT_FALSE(id.starts_with("deepseek4-state/1"));
}

// A block-encoded KV cache (Q8_0, Q4_0): its cell is a row of whole GGML
// blocks, and every range the lifecycle derives starts at a block.
TEST(StateContractTest, BlockEncodedCellsAreWholeBlocksAndRangesStartAtBlocks) {
  // Four heads of 256 (Gemma's local layers), one head of 64 (Qwen2's).
  EXPECT_EQ(md::CellBytes(Encoding::kQ8_0, 4 * 256).value_or(0), 1024U / 32 * 34);
  EXPECT_EQ(md::CellBytes(Encoding::kQ4_0, 4 * 256).value_or(0), 1024U / 32 * 18);
  EXPECT_EQ(md::CellBytes(Encoding::kQ8_0, 64).value_or(0), 68U);
  EXPECT_EQ(md::CellBytes(Encoding::kQ4_0, 64).value_or(0), 36U);
  EXPECT_EQ(md::CellBytes(Encoding::kQ5_1, 64).value_or(0), 48U);
  EXPECT_EQ(md::CellBytes(Encoding::kF16, 4 * 256).value_or(0), 2048U);
  EXPECT_EQ(md::CellBytes(Encoding::kBF16, 4 * 256).value_or(0), 2048U);
  EXPECT_EQ(md::CellBytes(Encoding::kF32, 4 * 256).value_or(0), 4096U);
  EXPECT_FALSE(md::CellBytes(Encoding::kQ8_0, 48).has_value());  // not whole blocks
  EXPECT_FALSE(md::CellBytes(Encoding::kQ8_0, 0).has_value());
  EXPECT_FALSE(md::CellBytes(Encoding::kQ4_K, 256).has_value());  // not a state encoding
  EXPECT_EQ(md::CellBytes(Encoding::kNvfp4, 256).value_or(0), 256U / 16 * 9);

  for (const Encoding encoding : {Encoding::kQ8_0, Encoding::kQ4_0}) {
    const std::uint64_t block = encoding == Encoding::kQ8_0 ? 34 : 18;
    const std::uint64_t cell = md::CellBytes(encoding, 4 * 256).value();
    const auto kv = [&](std::string name, bool local) {
      return StateTensorContract{.name = std::move(name),
                                 .kind = local ? StateKind::kRing : StateKind::kKv,
                                 .encoding = encoding,
                                 .cell_bytes = cell,
                                 .cells = local ? CellRule::kRing : CellRule::kPerPosition,
                                 .window = local ? 1024U : 0U,
                                 .rollback = local ? Rollback::kNone : Rollback::kTruncate};
    };
    const Layers layers = {{0, {.tensors = {kv("k", false), kv("v", false)}}},
                           {1, {.tensors = {kv("k", true), kv("v", true)}}}};
    const auto layout = md::Layout(layers, 4096, 512);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    for (const auto& item : layout->items) {
      EXPECT_EQ(item.bytes, item.cells * cell) << item.contract.name;
      EXPECT_EQ(item.cells, item.contract.cells == CellRule::kRing ? 1536U : 4096U);
    }
    const auto starts_at_a_block = [&](const std::vector<StateRange>& ranges,
                                       const std::string& what) {
      for (const StateRange& r : ranges) {
        const auto item = std::ranges::find_if(layout->items, [&](const auto& i) {
          return r.offset >= i.offset && r.offset < i.offset + i.bytes;
        });
        ASSERT_NE(item, layout->items.end()) << what;
        EXPECT_EQ((r.offset - item->offset) % block, 0U) << what;
        EXPECT_EQ(r.bytes % block, 0U) << what;
      }
    };
    for (const std::uint32_t positions : {1U, 255U, 256U, 1000U, 4096U}) {
      const auto used = md::UsedThrough(*layout, positions);
      ASSERT_TRUE(used.has_value());
      starts_at_a_block(*used, std::format("used through {}", positions));
      if (positions < 4096) {
        const auto writes = md::ChunkWrites(*layout, positions, 3);
        ASSERT_TRUE(writes.has_value());
        starts_at_a_block(*writes, std::format("chunk at {}", positions));
        const auto checkpoint = md::CheckpointWrites(*layout, positions);
        ASSERT_TRUE(checkpoint.has_value());
        starts_at_a_block(*checkpoint, std::format("checkpoint at {}", positions));
      }
    }
    // Used through 1,000 positions: 1,024 cells (read alignment 256) of
    // the global layer's K.
    const auto used = md::UsedThrough(*layout, 1000).value();
    EXPECT_EQ(used.front().offset, layout->items.front().offset);
    EXPECT_EQ(used.front().bytes, 1024 * cell);

    // A cell of partial blocks is refused.
    Layers partial = layers;
    partial[0].second.tensors[0].cell_bytes = cell - 1;
    EXPECT_FALSE(md::Layout(partial, 4096, 512).has_value());
    partial[0].second.tensors[0].cell_bytes = cell + (block / 2);
    EXPECT_FALSE(md::Layout(partial, 4096, 512).has_value());
  }
}

// A numeric state tensor's encoding is a state encoding.
TEST(StateContractTest, LayoutsRefuseANonStateEncoding) {
  const Layers ints = {
      {0, {.tensors = {{.name = "k", .encoding = Encoding::kI32, .cell_bytes = 512}}}}};
  EXPECT_FALSE(md::Layout(ints, 16, 16).has_value());
  Layers unknown = ints;
  unknown[0].second.tensors[0].encoding = static_cast<Encoding>(0xFFFF);
  EXPECT_FALSE(md::Layout(unknown, 16, 16).has_value());
  const Layers floats = {
      {0, {.tensors = {{.name = "k", .encoding = Encoding::kF32, .cell_bytes = 512}}}}};
  EXPECT_TRUE(md::Layout(floats, 16, 16).has_value());
}

TEST(StateContractTest, LayoutsRefuseInconsistentBoundsAndEmptyTensors) {
  const Layers kv = {{0, {.tensors = {{.name = "k", .cell_bytes = 512}}}}};
  EXPECT_FALSE(md::Layout(kv, 0, 1).has_value());
  EXPECT_FALSE(md::Layout(kv, 16, 0).has_value());
  EXPECT_FALSE(md::Layout(kv, 16, 17).has_value());
  EXPECT_FALSE(md::Layout(kv, 16, 16, 100).has_value());  // not a power of two
  EXPECT_FALSE(md::Layout(kv, 16, 16, 128).has_value());  // under 256 bytes
  EXPECT_TRUE(md::Layout(kv, 16, 16).has_value());
  const Layers no_bytes = {{0, {.tensors = {{.name = "k", .cell_bytes = 0}}}}};
  EXPECT_FALSE(md::Layout(no_bytes, 16, 16).has_value());
  const Layers no_window = {
      {0, {.tensors = {{.name = "r", .cell_bytes = 2, .cells = CellRule::kRing}}}}};
  EXPECT_FALSE(md::Layout(no_window, 16, 16).has_value());
  const Layers no_ratio = {
      {0, {.tensors = {{.name = "b", .cell_bytes = 2, .cells = CellRule::kPerBlock}}}}};
  EXPECT_FALSE(md::Layout(no_ratio, 16, 16).has_value());
  // Mismatched geometry fields for each cell rule are refused.
  const Layers kv_with_window = {
      {0,
       {.tensors = {
            {.name = "k", .cell_bytes = 2, .cells = CellRule::kPerPosition, .window = 8}}}}};
  EXPECT_FALSE(md::Layout(kv_with_window, 16, 16).has_value());
  const Layers ring_with_fixed = {{0,
                                   {.tensors = {{.name = "r",
                                                 .cell_bytes = 2,
                                                 .cells = CellRule::kRing,
                                                 .window = 8,
                                                 .fixed_cells = 1}}}}};
  EXPECT_FALSE(md::Layout(ring_with_fixed, 16, 16).has_value());
  const Layers fixed_with_window = {{0,
                                     {.tensors = {{.name = "f",
                                                   .cell_bytes = 2,
                                                   .cells = CellRule::kFixed,
                                                   .window = 1,
                                                   .fixed_cells = 1}}}}};
  EXPECT_FALSE(md::Layout(fixed_with_window, 16, 16).has_value());
  const Layers block_with_carry = {{0,
                                    {.tensors = {{.name = "b",
                                                  .cell_bytes = 2,
                                                  .cells = CellRule::kPerBlock,
                                                  .block_ratio = 4,
                                                  .row_carry = 1}}}}};
  EXPECT_FALSE(md::Layout(block_with_carry, 16, 16).has_value());
  const Layers row_with_ratio = {{0,
                                  {.tensors = {{.name = "w",
                                                .cell_bytes = 2,
                                                .cells = CellRule::kPerRow,
                                                .block_ratio = 4,
                                                .row_carry = 1}}}}};
  EXPECT_FALSE(md::Layout(row_with_ratio, 16, 16).has_value());
  const Layers whole_kv = {
      {0, {.tensors = {{.name = "k", .cell_bytes = 2, .ring_reads_whole = true}}}}};
  EXPECT_FALSE(md::Layout(whole_kv, 16, 16).has_value());
  const Layers partial = {
      {0, {.tensors = {{.name = "k", .encoding = Encoding::kF32, .cell_bytes = 6}}}}};
  EXPECT_FALSE(md::Layout(partial, 16, 16).has_value());
  const Layers huge = {{0, {.tensors = {{.name = "k", .cell_bytes = UINT64_MAX / 4 * 2}}}}};
  EXPECT_FALSE(md::Layout(huge, 4096, 16).has_value());
  auto layout = md::Layout(kv, 16, 16);
  EXPECT_FALSE(md::UsedThrough(*layout, 17).has_value());
  EXPECT_FALSE(md::UsedThrough(*layout, 1, 100).has_value());
  EXPECT_FALSE(md::CheckpointWrites(*layout, 17).has_value());
  EXPECT_FALSE(md::ChunkWrites(*layout, 16, 1).has_value());
}

TEST(StateContractTest, MeasureMutableVsWholePageCheckpointBytesOnQwen38AndDeepSeek) {
  // 1. Qwen3.8 Flash (8192 context, 512 max_rows)
  const auto& qwen_p = fam::Qwen38Flash();
  const auto qwen_contracts = QwenContracts(qwen_p);
  auto qwen_layout = md::Layout(qwen_contracts, 8192, 512);
  ASSERT_TRUE(qwen_layout.has_value());

  for (const std::uint32_t pos : {64U, 256U, 1024U, 4096U}) {
    auto comp = md::MeasureMutableVsWholePageStateBytes(*qwen_layout, pos, kExtent, 4096);
    ASSERT_TRUE(comp.has_value()) << comp.error();
    EXPECT_GT(comp->whole_page_logical_bytes, 0U);
    EXPECT_LT(comp->mutable_logical_bytes, comp->whole_page_logical_bytes);
    EXPECT_LE(comp->mutable_file_bytes, comp->whole_page_file_bytes);
  }

  // 2. DeepSeek V4 Flash (kFull and kRing windows, 65536 context, 2048 max_rows)
  const auto& dsv4_p = fam::Dsv4Flash();
  for (const auto window : {fam::Dsv4Window::kFull, fam::Dsv4Window::kRing}) {
    const auto dsv4_contracts = Dsv4Contracts(dsv4_p, window);
    auto dsv4_layout = md::Layout(dsv4_contracts, 65536, 2048);
    ASSERT_TRUE(dsv4_layout.has_value());

    for (const std::uint32_t pos : {64U, 256U, 1024U, 4096U}) {
      auto comp = md::MeasureMutableVsWholePageStateBytes(*dsv4_layout, pos, kExtent, 4096);
      ASSERT_TRUE(comp.has_value()) << comp.error();
      EXPECT_GT(comp->whole_page_logical_bytes, 0U);
      EXPECT_LT(comp->mutable_logical_bytes, comp->whole_page_logical_bytes);
      EXPECT_LE(comp->mutable_file_bytes, comp->whole_page_file_bytes);
    }
  }
}

// RingW: a plain window ring holds its window and min(chunk rows,
// kRingSlackRows) beside it, whatever the chunk; one a later layer shares
// (read after its owner stores the whole chunk) keeps the chunk's rows; a
// chunked ring keeps two chunks.
TEST(StateContractTest, WindowRingsAreSizedByTheirWindowAndABoundedSlack) {
  const auto ring = [](std::uint32_t window, bool chunked = false) {
    return md::StateTensorContract{.name = "k",
                                   .kind = StateKind::kRing,
                                   .cell_bytes = 1024,
                                   .cells = md::CellRule::kRing,
                                   .window = window,
                                   .chunked = chunked,
                                   .sub_segments = !chunked};
  };
  auto reader = ring(1024);
  reader.shared_in_stage = true;
  reader.shared_layer = 1;
  const Layers layers = {{0, {.tensors = {ring(1024)}}},
                         {1, {.tensors = {ring(1024)}}},
                         {2, {.tensors = {reader}}},
                         {3, {.tensors = {ring(128)}}},
                         {4, {.tensors = {ring(8192, true)}}}};
  for (const std::uint32_t rows : {128U, 1024U, 4096U}) {
    SCOPED_TRACE(rows);
    const auto layout = md::Layout(layers, 32768, rows);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    ASSERT_EQ(layout->items.size(), 4U);
    const std::uint64_t slack = std::min(rows, md::kRingSlackRows);
    const auto pad = [](std::uint64_t x) { return (x + 255) / 256 * 256; };
    EXPECT_EQ(layout->items[0].cells, pad(1024 + slack));
    EXPECT_EQ(layout->items[1].cells, pad(1024 + rows));  // shared by layer 2
    EXPECT_EQ(layout->items[2].cells, pad(128 + slack));
    EXPECT_EQ(layout->items[3].cells, pad(std::max<std::uint64_t>(2 * 8192, 8192 + rows)));
    EXPECT_EQ(md::RingSubRows(layout->items[0].cells, 1024), layout->items[0].cells - 1024);
  }
  // A ring capped by its context holds every position.
  const auto small = md::Layout(Layers{{0, {.tensors = {ring(1024)}}}}, 1024, 1024);
  ASSERT_TRUE(small.has_value()) << small.error();
  EXPECT_EQ(small->items[0].cells, 1024U);
  // The widest bidirectional span a chunk carries (a vision LLM's media
  // rows: Gemma 4's 1,120) raises the slack, so a span always fits one
  // sub-segment; never past the chunk's rows.
  for (const std::uint32_t span : {280U, 560U, 1120U}) {
    for (const std::uint32_t rows : {1120U, 4096U}) {
      SCOPED_TRACE(std::format("span {} rows {}", span, rows));
      const auto spans = md::Layout(layers, 32768, rows, 256, span);
      ASSERT_TRUE(spans.has_value()) << spans.error();
      EXPECT_EQ(spans->span_rows, span);
      const std::uint64_t slack = md::RingSlackRows(rows, span);
      EXPECT_EQ(slack, std::min(rows, std::max(span, md::kRingSlackRows)));
      EXPECT_EQ(spans->items[0].cells, (1024 + slack + 255) / 256 * 256);
      EXPECT_GE(md::RingSubRows(spans->items[0].cells, 1024), span);
      const auto subs = md::SubSegmentRows(*spans);
      ASSERT_FALSE(subs.empty());
      EXPECT_GE(subs.front(), span);
    }
  }
  // A ring capped by its context never wraps (its reads never pass the
  // context): no sub-segments, whatever its span or chunk.
  const auto capped = md::Layout(Layers{{0, {.tensors = {ring(1024)}}}}, 2048, 2048, 256, 1120);
  ASSERT_TRUE(capped.has_value()) << capped.error();
  EXPECT_EQ(capped->items[0].cells, 2048U);
  EXPECT_TRUE(md::SubSegmentRows(*capped).empty());
}

// KV-shared layers (Gemma 4 E2B/E4B): a later layer's tensors name an
// earlier layer's of the same name and geometry; they hold no bytes, the
// layout keeps them beside the owner's item, and a layout with them has
// another ID.
TEST(StateContractTest, SharedTensorsNameAnEarlierOwnerAndHoldNoBytes) {
  const auto kv = [](std::string name, std::uint32_t window) {
    return md::StateTensorContract{
        .name = std::move(name),
        .kind = window ? StateKind::kRing : StateKind::kKv,
        .cell_bytes = 1024,
        .cells = window ? md::CellRule::kRing : md::CellRule::kPerPosition,
        .window = window};
  };
  const auto shared = [&](std::string name, std::uint32_t window, std::uint32_t from) {
    auto t = kv(std::move(name), window);
    t.shared_in_stage = true;
    t.shared_layer = from;
    return t;
  };
  const Layers owners = {{0, {.tensors = {kv("k", 512), kv("v", 512)}}},
                         {1, {.tensors = {kv("k", 0), kv("v", 0)}}}};
  Layers layers = owners;
  layers.push_back({2, {.tensors = {shared("k", 512, 0), shared("v", 512, 0)}}});
  layers.push_back({3, {.tensors = {shared("k", 0, 1), shared("v", 0, 1)}}});
  const auto alone = md::Layout(owners, 4096, 64);
  const auto layout = md::Layout(layers, 4096, 64);
  ASSERT_TRUE(alone.has_value()) << alone.error();
  ASSERT_TRUE(layout.has_value()) << layout.error();
  EXPECT_EQ(layout->items.size(), 4U);
  EXPECT_EQ(layout->bytes, alone->bytes);  // no bytes of their own
  ASSERT_EQ(layout->shared.size(), 4U);
  for (const auto& sh : layout->shared) {
    const auto& owner = layout->items.at(sh.item);
    EXPECT_EQ(owner.layer, sh.contract.shared_layer);
    EXPECT_EQ(owner.contract.name, sh.contract.name);
    EXPECT_EQ(owner.layer, sh.layer == 2 ? 0U : 1U);
  }
  // Used ranges and chunk writes are the owners' alone.
  const auto used = md::UsedThrough(*layout, 1000);
  const auto used_alone = md::UsedThrough(*alone, 1000);
  ASSERT_TRUE(used.has_value() && used_alone.has_value());
  EXPECT_EQ(used->size(), used_alone->size());
  // Another ID than the same owners' without readers.
  llmp::base::Sha256Digest spec{};
  EXPECT_NE(md::KeptLayoutId(spec, std::vector{*layout}),
            md::KeptLayoutId(spec, std::vector{*alone}));
  // No bank spans a shared tensor.
  const std::array slice{md::StateSlice{.layer = 2, .tensor = 0, .first = 0, .cells = 1}};
  EXPECT_FALSE(md::ContiguousStateSpan(*layout, slice).has_value());
  // Refused: an owner after the reader, itself, of another geometry or name,
  // a reader that is also borrowed.
  const auto refused = [&](md::StateTensorContract t) {
    Layers bad = owners;
    bad.push_back({2, {.tensors = {std::move(t)}}});
    return !md::Layout(bad, 4096, 64).has_value();
  };
  EXPECT_TRUE(refused(shared("k", 512, 2)));
  EXPECT_TRUE(refused(shared("k", 512, 5)));
  EXPECT_TRUE(refused(shared("k", 0, 0)));    // layer 0's k is a ring
  EXPECT_TRUE(refused(shared("q", 512, 0)));  // layer 0 has no q
  auto wide = shared("k", 512, 0);
  wide.cell_bytes = 2048;
  EXPECT_TRUE(refused(wide));
  auto both = shared("k", 512, 0);
  both.borrowed_from_target = true;
  EXPECT_TRUE(refused(both));
  EXPECT_FALSE(refused(shared("k", 512, 0)));
}

// A chunked ring (Llama 4's chunked layers) holds two chunks, so each
// chunk's cells are contiguous from (chunk mod 2) * window, and a segment
// within one chunk past the first reads only that chunk's positions through
// its end, at the read alignment; chunk 0, rows crossing into the next
// chunk, a ring of more than two chunks and a stage of no chunked ring read
// the step's read cells.
TEST(StateContractTest, AChunkedRingHoldsTwoChunksAndReadsOnlyItsSegmentsChunk) {
  StateTensorContract k{.name = "k",
                        .kind = StateKind::kRing,
                        .cell_bytes = 2048,
                        .cells = CellRule::kRing,
                        .window = 8192,
                        .chunked = true};
  StateTensorContract plain = k;
  plain.chunked = false;
  const auto cells = [](const StateTensorContract& t, std::uint32_t context, std::uint32_t rows) {
    const Layers layers = {{0, StateContract{.tensors = {t}}}};
    auto layout = md::Layout(layers, context, rows);
    EXPECT_TRUE(layout.has_value()) << layout.error();
    return layout ? layout->items.at(0).cells : 0;
  };
  EXPECT_EQ(cells(k, 131072, 512), 16384U);
  EXPECT_EQ(cells(plain, 131072, 512), 8704U);
  EXPECT_EQ(cells(k, 12000, 512), 12032U);     // the context, padded: never wraps
  EXPECT_EQ(cells(k, 131072, 10000), 18432U);  // a chunk's rows beside its window
  StateTensorContract per_position{.name = "k", .cell_bytes = 2048, .chunked = true};
  EXPECT_FALSE(md::Layout(Layers{{0, StateContract{.tensors = {per_position}}}}, 4096, 512));

  using Read = md::ChunkRead;
  EXPECT_FALSE(md::ChunkReadOf(8191, 1, 8192, 16384, 256));  // chunk 0: the step's read cells
  EXPECT_EQ(md::ChunkReadOf(8192, 1, 8192, 16384, 256), (Read{.first = 8192, .count = 256}));
  EXPECT_EQ(md::ChunkReadOf(8192 + 255, 1, 8192, 16384, 256), (Read{.first = 8192, .count = 256}));
  EXPECT_EQ(md::ChunkReadOf(8192 + 256, 1, 8192, 16384, 256), (Read{.first = 8192, .count = 512}));
  // Wrapped: chunk 2 in cells 0.., chunk 3 in cells 8192..
  EXPECT_EQ(md::ChunkReadOf(16384 + 300, 4, 8192, 16384, 256), (Read{.first = 0, .count = 512}));
  EXPECT_EQ(md::ChunkReadOf((3 * 8192) + 8000, 192, 8192, 16384, 1024),
            (Read{.first = 8192, .count = 8192}));
  // Below two chunks of context, chunk 1 follows chunk 0, capped at the cells.
  EXPECT_EQ(md::ChunkReadOf(9000, 1, 8192, 12032, 256), (Read{.first = 8192, .count = 1024}));
  EXPECT_EQ(md::ChunkReadOf(11990, 10, 8192, 12032, 4096), (Read{.first = 8192, .count = 3840}));
  EXPECT_FALSE(md::ChunkReadOf(16000, 512, 8192, 16384, 256));  // crosses into chunk 2
  EXPECT_FALSE(md::ChunkReadOf(8192, 1, 8192, 18432, 256));     // more than two chunks
  EXPECT_FALSE(md::ChunkReadOf(0, 0, 8192, 16384, 256));        // no rows
  EXPECT_FALSE(md::ChunkReadOf(100, 1, 0, 16384, 256));         // no window

  // One class per chunk read: a verify of rows that stay in theirs keeps it.
  StateTensorContract v = k;
  v.name = "v";
  const Layers layers = {{0, StateContract{.tensors = {k, v}}},
                         {1, StateContract{.tensors = {plain}}}};
  auto layout = md::Layout(layers, 131072, 512);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  EXPECT_EQ(md::ChunkReadClass(*layout, 8192, 1, 256), md::ChunkReadClass(*layout, 8192, 200, 256));
  EXPECT_NE(md::ChunkReadClass(*layout, 8192, 1, 256), md::ChunkReadClass(*layout, 8192, 300, 256));
  EXPECT_NE(md::ChunkReadClass(*layout, 16382, 1, 256), md::ChunkReadClass(*layout, 16382, 4, 256));
  EXPECT_NE(md::ChunkReadClass(*layout, 8192, 1, 256), md::ChunkReadClass(*layout, 0, 1, 256));
  auto none = md::Layout(Layers{{0, StateContract{.tensors = {plain}}}}, 131072, 512);
  ASSERT_TRUE(none.has_value());
  EXPECT_EQ(md::ChunkReadClass(*none, 8192, 300, 256), 0U);
}

// A catch-up drafter's stage (MTP; docs/state-block-sharing.md "Drafters",
// D-146): its catch-up rewrites its rows from its cursor, which can lag the
// target's n, so the stage is published and forked at min(n, cursor).
// Nothing shareable there is written by the catch-up from the cursor to n
// (nor by any later chunk), while sharing at the target's n would alias
// extents the catch-up still rewrites.
TEST(StateContractTest, ACatchUpDraftersStageIsSharedAtItsCursorNotTheTargets) {
  const auto& p = fam::Qwen38Flash();
  constexpr std::uint32_t kContext = 65536;
  constexpr std::uint32_t kRows = 512;
  const auto layout = md::ExtentLayout(QwenMtpContracts(p), kContext, kRows, kExtent);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  const std::uint64_t kv = std::uint64_t{p.head_dim} * p.kv_heads * 2;
  const auto per_extent = static_cast<std::uint32_t>(kExtent / kv);  // K's positions an extent
  ASSERT_GT(per_extent, 0U);
  const auto intersects = [](std::uint64_t extent, const std::vector<StateRange>& ranges) {
    return std::ranges::any_of(ranges, [&](const StateRange& r) {
      return r.bytes != 0 && r.offset < (extent + 1) * kExtent &&
             extent * kExtent < r.offset + r.bytes;
    });
  };
  bool lag_matters = false;
  for (const std::uint32_t n : {per_extent * 3, (per_extent * 7) + 129, kContext - 1}) {
    for (const std::uint32_t lag : {0U, 1U, per_extent, (per_extent * 2) + 5}) {
      const std::uint32_t cursor = n - lag;
      // What the catch-up writes, chunk by chunk, from its cursor to n.
      std::vector<StateRange> catch_up;
      for (std::uint32_t past = cursor; past < n; past += kRows) {
        auto writes = md::ChunkWrites(*layout, past, std::min(kRows, n - past));
        ASSERT_TRUE(writes.has_value()) << writes.error();
        catch_up.insert(catch_up.end(), writes->begin(), writes->end());
      }
      auto later = md::ChunkWrites(*layout, n, 1);  // the next step after it
      ASSERT_TRUE(later.has_value()) << later.error();
      catch_up.insert(catch_up.end(), later->begin(), later->end());
      const auto at_cursor = md::ShareableExtents(*layout, std::min(n, cursor));
      ASSERT_TRUE(at_cursor.has_value()) << at_cursor.error();
      for (const std::uint64_t extent : *at_cursor) {
        EXPECT_FALSE(intersects(extent, catch_up)) << n << " " << lag << " " << extent;
      }
      const auto at_n = md::ShareableExtents(*layout, n);
      ASSERT_TRUE(at_n.has_value()) << at_n.error();
      lag_matters = lag_matters || std::ranges::any_of(*at_n, [&](std::uint64_t extent) {
                      return intersects(extent, catch_up);
                    });
    }
  }
  EXPECT_TRUE(lag_matters);  // the target's n would share what the catch-up rewrites
}

}  // namespace
