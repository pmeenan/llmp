// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Slice I3's injected rows (engine/injected_rows.h; planner::Segment::embeds,
// ::spans): the step's inputs and masks (components/step.h kEmbeds,
// kEmbedRows, kSpanEnds; ir/op.h kMaskBuild's q_end) on the Gemma 3 spec, the
// host staging of their values (engine/step_inputs.h), the host span mask
// against the reference executor and llama.cpp's rule, and multi-section
// rotary positions (M-RoPE) and rotations against transformers (golden
// docs/experiments/m35-i3-mrope/golden, tools/reference/mrope_golden.py).

#include "engine/injected_rows.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "components/step.h"
#include "engine/step_inputs.h"
#include "families/gemma.h"
#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/step_program.h"
#include "kernels/reference/exec.h"
#include "planner/step_shape.h"
#include "spec/mapping.h"
#include "spec/mappings/gemma3.h"
#include "spec/spec.h"
#include "spec_fixtures.h"
#include "state_layouts.h"
#include "support/golden.h"

namespace {

namespace co = llmp::components;
namespace en = llmp::engine;
namespace ir = llmp::ir;
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
namespace ref = llmp::kernels::reference;
namespace fam = llmp::test_support::families;
namespace gd = llmp::test_support::golden;
using llmp::format::Encoding;

std::vector<std::int32_t> Ints(std::span<const std::byte> bytes) {
  std::vector<std::int32_t> out(bytes.size() / 4);
  std::memcpy(out.data(), bytes.data(), out.size() * 4);
  return out;
}

std::size_t Count(const ir::Graph& g, ir::Op op, std::size_t sources = 0) {
  return static_cast<std::size_t>(std::ranges::count_if(g.nodes(), [&](const ir::Node& n) {
    return n.key == ir::Primitive(op) && (sources == 0 || n.nsrc == sources);
  }));
}
std::size_t Inputs(const co::StepGraph& step, co::InputKind kind) {
  return static_cast<std::size_t>(std::ranges::count(step.inputs, kind, &co::StepInput::kind));
}

// ------------------------------------------------------------ the step graph

TEST(InjectedRowsTest, BuildStepTakesInjectedRowsAndSpansOnlyWhereTheShapeSaysSo) {
  auto values = fam::Gemma3Values(fam::Gemma3_4BQat());
  ASSERT_TRUE(values.has_value());
  const auto source = llmp::test_support::Gemma3Source();
  auto spec = llmp::spec::Synthesize(llmp::spec::mappings::Gemma3Mapping(), source, *values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  const auto layout = llmp::test_support::StageLayoutUniform(*spec, 0, 4096, 512, 2ULL << 20U);
  ASSERT_TRUE(layout.has_value());
  const co::Bindings bindings{.tensors = source.tensors, .state = &*layout};
  // Two owners in a prompt wave: an image prompt's chunk (injected rows,
  // bidirectional spans) and a token prompt's.
  pl::StepShape shape{
      .segments = {{.slot = 0,
                    .rows = 300,
                    .past = 0,
                    .read_cells = 512,
                    .outputs = 1,
                    .embeds = true,
                    .spans = true},
                   {.slot = 1, .rows = 300, .past = 0, .read_cells = 512, .outputs = 1}}};
  auto step = co::BuildStep(*spec, 0, shape, bindings);
  ASSERT_TRUE(step.has_value()) << step.error();
  EXPECT_EQ(Inputs(*step, co::InputKind::kEmbeds), 1U);
  EXPECT_EQ(Inputs(*step, co::InputKind::kEmbedRows), 1U);
  EXPECT_EQ(Inputs(*step, co::InputKind::kSpanEnds), 1U);
  // Gemma 3's causal and window masks: the image owner's see its span
  // ends (q_end), the token owner's do not.
  EXPECT_EQ(Count(step->graph, ir::Op::kMaskBuild, 3), 2U);
  EXPECT_EQ(Count(step->graph, ir::Op::kMaskBuild, 2), 2U);
  // The same shape without them: the ordinary step, unchanged.
  shape.segments[0].embeds = shape.segments[0].spans = false;
  auto plain = co::BuildStep(*spec, 0, shape, bindings);
  ASSERT_TRUE(plain.has_value()) << plain.error();
  EXPECT_EQ(Inputs(*plain, co::InputKind::kEmbeds) + Inputs(*plain, co::InputKind::kEmbedRows) +
                Inputs(*plain, co::InputKind::kSpanEnds),
            0U);
  EXPECT_EQ(Count(plain->graph, ir::Op::kMaskBuild, 3), 0U);
  EXPECT_EQ(Count(plain->graph, ir::Op::kGetRows) + 1, Count(step->graph, ir::Op::kGetRows));
  // Injected rows enter a target's prompt rows only.
  pl::StepShape decode{
      .phase = pl::Phase::kDecode,
      .segments = {
          {.slot = 0, .rows = 1, .past = 7, .read_cells = 256, .outputs = 1, .embeds = true}}};
  auto refused = co::BuildStep(*spec, 0, decode, bindings);
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(refused.error().find("prompt rows only"), std::string::npos) << refused.error();
}

// Spans only over masks whose host staging honours them: exact-rows masks
// (a kernel that builds its own causal rows) and chunked windows refuse.
TEST(InjectedRowsTest, SpansRefuseExactAndChunkedMasks) {
  for (const bool exact : {false, true}) {
    for (const bool chunked : {false, true}) {
      ir::Builder b;
      co::StepContext ctx(b, {{.slot = 0, .rows = 8, .past = 3, .read_cells = 256, .spans = true}},
                          false);
      const std::vector<co::StepContext::MaskKey> masks{
          {.cells = {.capacity = 256}, .window = 4, .exact = exact, .chunked = chunked}};
      const auto declared = ctx.DeclareMasks(masks);
      EXPECT_EQ(declared.has_value(), !exact && !chunked) << exact << " " << chunked;
      if (!declared) EXPECT_NE(declared.error().find("bidirectional spans"), std::string::npos);
    }
  }
}

// ------------------------------------------------------------ the staging

TEST(InjectedRowsTest, StagingWritesTheValuesTheMapAndTheSpanEnds) {
  // Two injected spans of width-2 rows in a 6-row segment; other rows 0.
  const std::vector<float> a{1, 2, 3, 4}, b{5, 6};
  const std::vector<en::InjectedRows> injected{{.first = 1, .rows = 2, .values = a},
                                               {.first = 5, .rows = 1, .values = b}};
  std::vector<std::byte> out(6 * 2 * 4);
  ASSERT_TRUE(en::step_inputs::WriteEmbeds(injected, 6, out));
  std::vector<float> got(12);
  std::memcpy(got.data(), out.data(), out.size());
  EXPECT_EQ(got, (std::vector<float>{0, 0, 1, 2, 3, 4, 0, 0, 0, 0, 5, 6}));
  // Wrong widths and unsorted spans are refused.
  const std::vector<en::InjectedRows> wide{{.first = 0, .rows = 1, .values = a}};
  EXPECT_FALSE(en::step_inputs::WriteEmbeds(wide, 6, out));
  const std::vector<en::InjectedRows> unsorted{injected[1], injected[0]};
  EXPECT_FALSE(en::step_inputs::WriteEmbeds(unsorted, 6, out));

  // The map over three owners (embeds, plain, embeds): a token row its own
  // row, an injected row rows + its values' row (each embeds owner's values
  // after the embedding's rows, in segment order).
  const pl::StepShape shape{.segments = {{.slot = 0, .rows = 4, .embeds = true},
                                         {.slot = 1, .rows = 3},
                                         {.slot = 2, .rows = 2, .embeds = true}}};
  const std::vector<en::InjectedRows> first{{.first = 1, .rows = 2, .values = a}};
  const std::vector<en::InjectedRows> third{{.first = 0, .rows = 1, .values = b}};
  const std::vector<std::span<const en::InjectedRows>> by_segment{first, {}, third};
  std::vector<std::byte> map(9 * 4);
  ASSERT_TRUE(en::step_inputs::WriteEmbedRows(shape, by_segment, map));
  EXPECT_EQ(Ints(map), (std::vector<std::int32_t>{0, 10, 11, 3, 4, 5, 6, 13, 8}));
  // Injected rows of a segment the shape says has none: refused.
  const std::vector<std::span<const en::InjectedRows>> misplaced{first, third, {}};
  EXPECT_FALSE(en::step_inputs::WriteEmbedRows(shape, misplaced, map));

  // Span ends: a row in a span sees through its span's last row.
  const pl::Segment seg{.rows = 6, .past = 10};
  const std::vector<en::RowSpan> spans{{.first = 1, .rows = 3}};
  std::vector<std::byte> ends(6 * 4);
  ASSERT_TRUE(en::step_inputs::WriteSpanEnds(seg, spans, ends));
  EXPECT_EQ(Ints(ends), (std::vector<std::int32_t>{10, 13, 13, 13, 14, 15}));
}

// llama.cpp's rule for a non-causal image ubatch under a sliding window
// (llama-kv-cache.cpp set_input_kq_mask, LLAMA_NON_CAUSAL_TYPE_ALL): a row
// at p sees a cell holding c >= 0 when c is no later than its span's last
// position (its own outside a span) and p - c < window.
bool Seen(std::int64_t p, std::int64_t end, std::int64_t c, std::uint32_t window) {
  return c >= 0 && c <= end && (window == 0 || p - c < window);
}

TEST(InjectedRowsTest, TheHostSpanMaskIsTheReferenceExecutorsAndLlamaCppsRule) {
  const std::uint32_t past = 3, rows = 8, cells = 16;
  const std::vector<en::RowSpan> spans{{.first = 2, .rows = 4}};
  for (const std::uint32_t window : {0U, 4U}) {
    SCOPED_TRACE(window);
    const pl::StepShape shape{.segments = {{.slot = 0,
                                            .rows = rows,
                                            .past = past,
                                            .read_cells = cells,
                                            .outputs = 0,
                                            .spans = true}}};
    const kn::InputSlot slot{.segment = 0,
                             .kind = kn::InputKind::kMaskF32,
                             .cells = {.capacity = cells},
                             .read = cells,
                             .window = window,
                             .mask_rows = rows,
                             .spans = true};
    std::vector<std::byte> host(std::size_t{cells} * rows * 4);
    ASSERT_TRUE(en::step_inputs::WriteComputed(slot, shape, host, spans));
    std::vector<float> host_mask(std::size_t{cells} * rows);
    std::memcpy(host_mask.data(), host.data(), host.size());
    // The IR's kMaskBuild with q_end, on the reference executor.
    ir::Builder b;
    const auto q = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({rows})), "q");
    const auto c = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({cells})), "c");
    const auto e = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({rows})), "e");
    const ir::MaskParams params{.kind = window == 0 ? ir::MaskKind::kCausal : ir::MaskKind::kWindow,
                                .window = window};
    const auto mask = b.MaskBuild(q, c, e, rows, params, Encoding::kF32);
    b.Output(mask);
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g) << g.error().detail;
    auto exec = ref::Executor::Create(*g);
    ASSERT_TRUE(exec) << exec.error().detail;
    std::vector<std::int64_t> qv, cv, ev;
    for (std::uint32_t r = 0; r < rows; ++r) {
      qv.push_back(past + r);
      std::uint32_t last = r;
      for (const auto& s : spans)
        if (r >= s.first && r < s.first + s.rows) last = s.first + s.rows - 1;
      ev.push_back(past + last);
    }
    for (std::uint32_t i = 0; i < cells; ++i) cv.push_back(i < past + rows ? i : -1);
    ASSERT_TRUE(exec->BindInts(q, qv));
    ASSERT_TRUE(exec->BindInts(c, cv));
    ASSERT_TRUE(exec->BindInts(e, ev));
    ASSERT_TRUE(exec->Run());
    auto ir_mask = exec->Values(mask);
    ASSERT_TRUE(ir_mask);
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t i = 0; i < cells; ++i) {
        const bool seen = Seen(qv[r], ev[r], cv[i], window);
        const std::size_t at = (std::size_t{r} * cells) + i;
        EXPECT_EQ(host_mask[at] == 0.0F, seen) << "host row " << r << " cell " << i;
        EXPECT_EQ((*ir_mask)[at] == 0.0F, seen) << "IR row " << r << " cell " << i;
        if (!seen) EXPECT_TRUE(std::isinf(host_mask[at]) && host_mask[at] < 0);
      }
    }
  }
  // A mask slot without spans refuses them.
  const pl::StepShape shape{
      .segments = {{.slot = 0, .rows = rows, .past = past, .read_cells = cells}}};
  const kn::InputSlot plain{.segment = 0,
                            .kind = kn::InputKind::kMaskF32,
                            .cells = {.capacity = cells},
                            .read = cells,
                            .mask_rows = rows};
  std::vector<std::byte> host(std::size_t{cells} * rows * 4);
  EXPECT_FALSE(en::step_inputs::WriteComputed(plain, shape, host, spans));
}

// RingW: a sub-segment's host mask (a window ring's chunk attended in
// sub-segments) takes its segment's spans within its rows, shifted to them:
// its rows are the whole segment's mask's same rows; a span crossing the
// sub-segment's rows is refused.
TEST(InjectedRowsTest, ASubSegmentsSpanMaskIsItsSegmentsRows) {
  const std::uint32_t past = 3, rows = 8, cells = 16, window = 4;
  const std::vector<en::RowSpan> spans{{.first = 2, .rows = 3}, {.first = 6, .rows = 2}};
  const pl::StepShape shape{.segments = {{.slot = 0,
                                          .rows = rows,
                                          .past = past,
                                          .read_cells = cells,
                                          .outputs = 0,
                                          .spans = true}}};
  const kn::InputSlot whole{.segment = 0,
                            .kind = kn::InputKind::kMaskF32,
                            .cells = {.capacity = cells},
                            .read = cells,
                            .window = window,
                            .mask_rows = rows,
                            .spans = true};
  std::vector<float> all(std::size_t{cells} * rows);
  ASSERT_TRUE(
      en::step_inputs::WriteComputed(whole, shape, std::as_writable_bytes(std::span(all)), spans));
  for (const auto& [first, sub_rows] : std::array{std::pair{2U, 4U}, std::pair{6U, 2U}}) {
    SCOPED_TRACE(first);
    kn::InputSlot slot = whole;
    slot.sub_first = first;
    slot.sub_rows = sub_rows;
    slot.mask_rows = sub_rows;
    std::vector<float> sub(std::size_t{cells} * sub_rows);
    ASSERT_TRUE(
        en::step_inputs::WriteComputed(slot, shape, std::as_writable_bytes(std::span(sub)), spans));
    for (std::uint32_t r = 0; r < sub_rows; ++r)
      for (std::uint32_t i = 0; i < cells; ++i)
        EXPECT_EQ(sub[(std::size_t{r} * cells) + i], all[(std::size_t{first + r} * cells) + i])
            << "row " << first + r << " cell " << i;
  }
  // Rows 0 to 3 would split the span of rows 2 to 4.
  kn::InputSlot crossing = whole;
  crossing.sub_first = 0;
  crossing.sub_rows = 4;
  crossing.mask_rows = 4;
  std::vector<float> sub(std::size_t{cells} * 4);
  const auto refused = en::step_inputs::WriteComputed(
      crossing, shape, std::as_writable_bytes(std::span(sub)), spans);
  ASSERT_FALSE(refused);
  EXPECT_NE(refused.error().find("crosses"), std::string::npos) << refused.error();
}

// ------------------------------------------------------------ M-RoPE

TEST(InjectedRowsTest, MultiSectionPositionsAndRotationsMatchTransformers) {
  auto loaded = gd::LoadJson("m35-i3-mrope", "mrope_golden.json");
  ASSERT_TRUE(loaded) << loaded.error();
  const auto cases = loaded->root().find("cases");
  ASSERT_TRUE(cases.has_value());
  const auto ints = [](llmp::base::json::Value v) {
    std::vector<std::int64_t> out;
    for (std::size_t i = 0; i < v.size(); ++i) out.push_back(*v.at(i).int64());
    return out;
  };
  // The positions: transformers' Qwen2-VL get_rope_index over text, the
  // image's merged grid, then text.
  const auto pos = cases->at(0);
  ASSERT_EQ(pos.find("name")->string(), "qwen2_vl_positions");
  const auto ids = ints(*pos.find("ids"));
  const auto first = static_cast<std::uint32_t>(*pos.find("image_first")->int64());
  const auto image_rows = static_cast<std::uint32_t>(*pos.find("image_rows")->int64());
  const auto grid = ints(*pos.find("grid"));
  const auto merge = static_cast<std::uint32_t>(*pos.find("merge")->int64());
  const auto rows = static_cast<std::uint32_t>(ids.size());
  ASSERT_EQ(grid[0], 1);
  const en::RotaryGrid g{.first = first,
                         .h = static_cast<std::uint32_t>(grid[1]) / merge,
                         .w = static_cast<std::uint32_t>(grid[2]) / merge};
  ASSERT_EQ(g.rows(), image_rows);
  const std::array map{g};
  ASSERT_TRUE(en::ValidRotary(map));
  // Every section of the whole prompt, then of each cell alone (a decode
  // step's: the shift of the grids before it), from the same map.
  std::vector<std::int32_t> mine(4 * std::size_t{rows});
  std::vector<std::int32_t> alone(4 * std::size_t{rows});
  for (std::uint32_t s = 0; s < 4; ++s) {
    std::size_t i = 0;
    en::RotaryPositions(map, 0, rows, s, [&](std::int32_t v) { mine[(s * rows) + i++] = v; });
    for (std::uint32_t r = 0; r < rows; ++r)
      en::RotaryPositions(map, r, 1, s, [&](std::int32_t v) { alone[(s * rows) + r] = v; });
  }
  EXPECT_EQ(alone, mine);
  // Every section against transformers' get_rope_index, value for value.
  const auto want = pos.find("positions");
  ASSERT_TRUE(want.has_value());
  for (std::size_t s = 0; s < 3; ++s) {
    const auto section = ints(want->at(s));
    ASSERT_EQ(section.size(), rows);
    for (std::uint32_t r = 0; r < rows; ++r)
      EXPECT_EQ(mine[(s * rows) + r], section[r]) << "section " << s << " row " << r;
  }
  // The next text row's position (the cell after the prompt): its delta.
  std::int64_t next = 0;
  en::RotaryPositions(map, rows, 1, 0, [&](std::int32_t v) { next = v; });
  EXPECT_EQ(next - rows, *pos.find("delta")->int64());
  // A grid's fourth section is 0; a text row's every section its position.
  for (std::uint32_t r = 0; r < rows; ++r) {
    const bool image = r >= first && r < first + image_rows;
    EXPECT_EQ(mine[(3 * std::size_t{rows}) + r], image ? 0 : mine[r]) << "row " << r;
  }
  // Grids out of order, overlapping or empty are not a map.
  EXPECT_FALSE(en::ValidRotary(std::array{g, g}));
  EXPECT_FALSE(en::ValidRotary(std::array{en::RotaryGrid{.first = 3, .h = 0, .w = 2}}));
  EXPECT_FALSE(en::ValidRotary(std::array{en::RotaryGrid{.first = 0, .t = 0, .h = 2, .w = 2}}));
  EXPECT_TRUE(en::ValidRotary(std::array{en::RotaryGrid{.first = 0, .h = 1, .w = 2},
                                         en::RotaryGrid{.first = 2, .h = 2, .w = 1}}));
  // 3D temporal-spatial grid (t = 2, h = 2, w = 3 -> 12 rows, shift = max(2,2,3) - 12 = -9).
  {
    const std::array map3d{en::RotaryGrid{.first = 2, .t = 2, .h = 2, .w = 3}};
    ASSERT_TRUE(en::ValidRotary(map3d));
    std::vector<std::int32_t> s0, s1, s2;
    en::RotaryPositions(map3d, 0, 16, 0, [&](std::int32_t v) { s0.push_back(v); });
    en::RotaryPositions(map3d, 0, 16, 1, [&](std::int32_t v) { s1.push_back(v); });
    en::RotaryPositions(map3d, 0, 16, 2, [&](std::int32_t v) { s2.push_back(v); });
    // Before grid: text positions 0, 1.
    EXPECT_EQ(s0[0], 0);
    EXPECT_EQ(s0[1], 1);
    // Frame 0 (rows 2..7): t = 2, y in {2,3}, x in {2,3,4}.
    EXPECT_EQ(s0[2], 2);
    EXPECT_EQ(s1[2], 2);
    EXPECT_EQ(s2[2], 2);
    EXPECT_EQ(s0[7], 2);
    EXPECT_EQ(s1[7], 3);
    EXPECT_EQ(s2[7], 4);
    // Frame 1 (rows 8..13): t = 3, y in {2,3}, x in {2,3,4}.
    EXPECT_EQ(s0[8], 3);
    EXPECT_EQ(s1[8], 2);
    EXPECT_EQ(s2[8], 2);
    EXPECT_EQ(s0[13], 3);
    EXPECT_EQ(s1[13], 3);
    EXPECT_EQ(s2[13], 4);
    // After grid (row 14): text position = 2 + max(2, 2, 3) = 5.
    EXPECT_EQ(s0[14], 5);
    EXPECT_EQ(s1[14], 5);
    EXPECT_EQ(s2[14], 5);
    EXPECT_EQ(s0[15], 6);
  }

  // The step's positions input, written from the map: a decode step after
  // the image (one row at the prompt's end) takes the shifted position, a
  // one-section input the cells whatever the map, and a joined step each
  // segment's own map.
  {
    const kn::InputSlot four{
        .segment = ir::kJoinedSegment, .kind = kn::InputKind::kPositions, .sections = 4};
    const kn::InputSlot one{.segment = ir::kJoinedSegment, .kind = kn::InputKind::kPositions};
    const pl::StepShape prompt{.segments = {{.slot = 0, .rows = rows, .past = 0}}};
    const std::array<std::span<const en::RotaryGrid>, 1> maps{std::span(map)};
    std::vector<std::int32_t> staged(4 * std::size_t{rows});
    ASSERT_TRUE(en::step_inputs::WritePositions(four, prompt, maps,
                                                std::as_writable_bytes(std::span(staged))));
    EXPECT_EQ(staged, mine);
    std::vector<std::int32_t> cells(rows);
    ASSERT_TRUE(en::step_inputs::WritePositions(one, prompt, maps,
                                                std::as_writable_bytes(std::span(cells))));
    for (std::uint32_t r = 0; r < rows; ++r) EXPECT_EQ(cells[r], static_cast<std::int32_t>(r));
    // Joined: the media prompt's next row beside a text-only slot's.
    const pl::StepShape joined{
        .segments = {{.slot = 0, .rows = 1, .past = rows}, {.slot = 1, .rows = 2, .past = 7}}};
    const std::array<std::span<const en::RotaryGrid>, 2> both{std::span(map), {}};
    std::vector<std::int32_t> step(4 * 3);
    ASSERT_TRUE(en::step_inputs::WritePositions(four, joined, both,
                                                std::as_writable_bytes(std::span(step))));
    for (std::size_t s = 0; s < 4; ++s) {
      EXPECT_EQ(step[(s * 3) + 0], next) << "section " << s;
      EXPECT_EQ(step[(s * 3) + 1], 7) << "section " << s;
      EXPECT_EQ(step[(s * 3) + 2], 8) << "section " << s;
    }
    // A map that is not sorted grids is refused.
    const std::array bad{g, g};
    const std::array<std::span<const en::RotaryGrid>, 1> bad_maps{std::span(bad)};
    EXPECT_FALSE(en::step_inputs::WritePositions(four, prompt, bad_maps,
                                                 std::as_writable_bytes(std::span(staged))));
  }

  // QSA block positions (kBlockPositions): each block b at logical cell
  // b * ratio gets the actual per-axis M-RoPE rotary coordinates of cell
  // b * ratio. For a 16x16 image occupying 256 cache rows, following text
  // advances rotary position by 16 (not 256).
  {
    constexpr std::uint32_t ratio = 32;
    constexpr std::uint64_t blocks = 12;
    const kn::InputSlot bp_slot{.segment = 0,
                                .kind = kn::InputKind::kBlockPositions,
                                .cells = {.capacity = blocks, .block = ratio},
                                .read = blocks,
                                .sections = 4};
    const pl::StepShape shape{.segments = {{.slot = 0, .rows = 32, .past = 256}}};
    const std::array<en::RotaryGrid, 1> img16{{{.first = 0, .t = 1, .h = 16, .w = 16}}};
    const std::array<std::span<const en::RotaryGrid>, 1> maps{std::span(img16)};
    std::vector<std::int32_t> staged(4 * blocks, -1);
    ASSERT_TRUE(en::step_inputs::WriteBlockPositions(bp_slot, shape, maps,
                                                     std::as_writable_bytes(std::span(staged))));
    for (std::uint64_t b = 0; b < 8; ++b) {
      // Cell b * 32 inside 16x16 grid: t=0, h=2*b, w=0, sec3=0.
      EXPECT_EQ(staged[(0 * blocks) + b], 0) << "b=" << b;
      EXPECT_EQ(staged[(1 * blocks) + b], static_cast<std::int32_t>(2 * b)) << "b=" << b;
      EXPECT_EQ(staged[(2 * blocks) + b], 0) << "b=" << b;
      EXPECT_EQ(staged[(3 * blocks) + b], 0) << "b=" << b;
    }
    for (std::uint64_t b = 8; b < blocks; ++b) {
      // Cell b * 32 is text after the 16x16 image: shift = 16 - 256 = -240.
      const auto expected = static_cast<std::int32_t>((b * ratio) - 240);
      for (std::size_t sec = 0; sec < 4; ++sec) {
        EXPECT_EQ(staged[(sec * blocks) + b], expected) << "sec=" << sec << " b=" << b;
      }
    }
    // Offset image (first=10, 16x16): block 0 is text (0), block 1 (cell 32 ->
    // grid row 22 = y=1, x=6) is (10, 11, 16, 0), block 9 (cell 288) is text 48.
    const std::array<en::RotaryGrid, 1> img_off{{{.first = 10, .t = 1, .h = 16, .w = 16}}};
    const std::array<std::span<const en::RotaryGrid>, 1> maps_off{std::span(img_off)};
    ASSERT_TRUE(en::step_inputs::WriteBlockPositions(bp_slot, shape, maps_off,
                                                     std::as_writable_bytes(std::span(staged))));
    for (std::size_t sec = 0; sec < 4; ++sec) EXPECT_EQ(staged[(sec * blocks) + 0], 0);
    EXPECT_EQ(staged[(0 * blocks) + 1], 10);
    EXPECT_EQ(staged[(1 * blocks) + 1], 11);
    EXPECT_EQ(staged[(2 * blocks) + 1], 16);
    EXPECT_EQ(staged[(3 * blocks) + 1], 0);
    for (std::size_t sec = 0; sec < 4; ++sec) EXPECT_EQ(staged[(sec * blocks) + 9], 48);
    // Text-only (empty rotary map): b * ratio in every section.
    const std::array<std::span<const en::RotaryGrid>, 1> empty_maps{{}};
    ASSERT_TRUE(en::step_inputs::WriteBlockPositions(bp_slot, shape, empty_maps,
                                                     std::as_writable_bytes(std::span(staged))));
    for (std::size_t sec = 0; sec < 4; ++sec) {
      for (std::uint64_t b = 0; b < blocks; ++b) {
        EXPECT_EQ(staged[(sec * blocks) + b], static_cast<std::int32_t>(b * ratio));
      }
    }

    // Step-windowed kBlockPositions (fused QSA pool): stages ONLY the O(chunk)
    // block window [past / ratio, past / ratio + read) — 16 bytes on decode at
    // 256K context instead of O(context).
    {
      const kn::InputSlot win_slot{.segment = 0,
                                   .kind = kn::InputKind::kBlockPositions,
                                   .cells = {.capacity = blocks, .block = ratio},
                                   .read = 2,
                                   .sections = 4,
                                   .step_window = true};
      // past = 256, ratio = 32 -> first_block = 8; blocks 8 and 9 are text
      // after the 16x16 image (positions 16 and 48 in all 4 sections).
      std::vector<std::int32_t> win(4 * 2, -1);
      ASSERT_TRUE(en::step_inputs::WriteBlockPositions(win_slot, shape, maps,
                                                       std::as_writable_bytes(std::span(win))));
      for (std::size_t sec = 0; sec < 4; ++sec) {
        EXPECT_EQ(win[(sec * 2) + 0], 16) << "sec=" << sec;
        EXPECT_EQ(win[(sec * 2) + 1], 48) << "sec=" << sec;
      }
      // Inside the offset 16x16 image (first=10): past = 32 -> first_block = 1
      // (cell 32 -> grid row 22 -> (10, 11, 16, 0)), block 2 (cell 64 -> row 54
      // = y=3, x=6 -> (10, 13, 16, 0)).
      const pl::StepShape img_shape{.segments = {{.slot = 0, .rows = 64, .past = 32}}};
      ASSERT_TRUE(en::step_inputs::WriteBlockPositions(win_slot, img_shape, maps_off,
                                                       std::as_writable_bytes(std::span(win))));
      EXPECT_EQ(win[(0 * 2) + 0], 10);
      EXPECT_EQ(win[(1 * 2) + 0], 11);
      EXPECT_EQ(win[(2 * 2) + 0], 16);
      EXPECT_EQ(win[(3 * 2) + 0], 0);
      EXPECT_EQ(win[(0 * 2) + 1], 10);
      EXPECT_EQ(win[(1 * 2) + 1], 13);
      EXPECT_EQ(win[(2 * 2) + 1], 16);
      EXPECT_EQ(win[(3 * 2) + 1], 0);

      // 256K-context decode (past = 200000, rows = 1, ratio = 4): 1 block = 16 bytes,
      // matching both WriteBlockPositions and WriteComputed (pipelined decode).
      const kn::InputSlot decode_256k{.segment = 0,
                                      .kind = kn::InputKind::kBlockPositions,
                                      .cells = {.capacity = 65536, .block = 4},
                                      .read = 1,
                                      .sections = 4,
                                      .step_window = true};
      const pl::StepShape shape_256k{.segments = {{.slot = 0, .rows = 1, .past = 200000}}};
      std::array<std::int32_t, 4> staged_bp{};
      std::array<std::int32_t, 4> computed_bp{};
      ASSERT_TRUE(en::step_inputs::WriteBlockPositions(
          decode_256k, shape_256k, empty_maps, std::as_writable_bytes(std::span(staged_bp))));
      ASSERT_TRUE(en::step_inputs::WriteComputed(decode_256k, shape_256k,
                                                 std::as_writable_bytes(std::span(computed_bp))));
      for (std::size_t sec = 0; sec < 4; ++sec) {
        EXPECT_EQ(staged_bp[sec], 200000);
        EXPECT_EQ(computed_bp[sec], 200000);
      }
    }
  }

  // The rotations at those positions: kMulti (Qwen2-VL) and
  // kInterleavedMulti (Qwen3-VL's text) on the reference executor.
  for (std::size_t k = 1; k < cases->size(); ++k) {
    const auto c = cases->at(k);
    SCOPED_TRACE(std::string(c.find("name")->string()));
    const auto d = static_cast<std::uint64_t>(*c.find("head_dim")->int64());
    const auto heads = static_cast<std::uint64_t>(*c.find("heads")->int64());
    const auto t = static_cast<std::uint64_t>(*c.find("rows")->int64());
    const auto sections = ints(*c.find("sections"));
    const auto seed = static_cast<std::uint64_t>(*c.find("seed")->int64());
    const auto y = c.find("y");
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({d, heads, t})), "x");
    const auto p = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({4 * t})), "p");
    ir::RopeParams rp{.mode = c.find("mode")->string() == "multi" ? ir::RopeMode::kMulti
                                                                  : ir::RopeMode::kInterleavedMulti,
                      .dims = static_cast<std::uint32_t>(d),
                      .base = static_cast<float>(*c.find("theta")->float64())};
    for (std::size_t s = 0; s < 3; ++s) rp.sections[s] = static_cast<std::uint32_t>(sections[s]);
    const auto out = b.Rope(x, p, {}, rp);
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    auto exec = ref::Executor::Create(*graph);
    ASSERT_TRUE(exec) << exec.error().detail;
    // media_ops_golden.py's hashed inputs, cast to float32.
    std::vector<float> xv(d * heads * t);
    for (std::size_t i = 0; i < xv.size(); ++i) {
      const std::uint64_t h = (i * 2654435761ULL + seed) & 0xFFFFFFFFULL;
      const auto centred = static_cast<std::int64_t>(h >> 8U) - (1LL << 23U);
      xv[i] = static_cast<float>(std::ldexp(static_cast<double>(centred), -23));
    }
    std::vector<std::int64_t> pv(4 * t, 0);
    for (std::size_t s = 0; s < 3; ++s)
      for (std::uint64_t r = 0; r < t; ++r) pv[(s * t) + r] = mine[(s * rows) + r];
    ASSERT_EQ(t, rows);
    ASSERT_TRUE(exec->BindValues(x, xv));
    ASSERT_TRUE(exec->BindInts(p, pv));
    ASSERT_TRUE(exec->Run());
    auto got = exec->Values(out);
    ASSERT_TRUE(got);
    ASSERT_EQ(got->size(), y->size());
    // Transformers forms its angles in float32 (positions to 25 here):
    // the rotations agree to float32 rounding.
    double worst = 0;
    for (std::size_t i = 0; i < got->size(); ++i) {
      ASSERT_TRUE(std::isfinite((*got)[i]) && std::isfinite(*y->at(i).float64()))
          << "non-finite at i=" << i;
      worst = std::max(worst, std::abs(double{(*got)[i]} - *y->at(i).float64()));
    }
    EXPECT_LE(worst, 1e-5);
    std::printf("%s: worst |reference executor - transformers| %.3g\n",
                std::string(c.find("name")->string()).c_str(), worst);
  }
}

TEST(InjectedRowsTest, MidLayerDeepStackInjectionBuildsInputsStagesAndSplitsAcrossChunks) {
  auto values = fam::Gemma3Values(fam::Gemma3_4BQat());
  ASSERT_TRUE(values.has_value());
  const auto source = llmp::test_support::Gemma3Source();
  auto spec = llmp::spec::Synthesize(llmp::spec::mappings::Gemma3Mapping(), source, *values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  spec->stages[0].inject_layers = {0, 1, 2};
  ASSERT_TRUE(llmp::spec::Validate(*spec));
  const auto layout = llmp::test_support::StageLayoutUniform(*spec, 0, 4096, 512, 2ULL << 20U);
  ASSERT_TRUE(layout.has_value());
  const co::Bindings bindings{.tensors = source.tensors, .state = &*layout};

  pl::StepShape shape{
      .segments = {
          {.slot = 0, .rows = 8, .past = 0, .read_cells = 512, .outputs = 1, .embeds = true},
          {.slot = 1, .rows = 4, .past = 0, .read_cells = 512, .outputs = 1}}};
  auto step = co::BuildStep(*spec, 0, shape, bindings);
  ASSERT_TRUE(step.has_value()) << step.error();
  EXPECT_EQ(Inputs(*step, co::InputKind::kLayerEmbeds), 3U);
  std::vector<std::uint16_t> comps;
  for (const auto& in : step->inputs) {
    if (in.kind == co::InputKind::kLayerEmbeds) {
      EXPECT_EQ(in.segment, ir::kJoinedSegment);
      comps.push_back(in.component);
    }
  }
  EXPECT_EQ(comps, (std::vector<std::uint16_t>{0, 1, 2}));

  // Without embeds: zero kLayerEmbeds inputs.
  shape.segments[0].embeds = false;
  auto plain = co::BuildStep(*spec, 0, shape, bindings);
  ASSERT_TRUE(plain.has_value()) << plain.error();
  EXPECT_EQ(Inputs(*plain, co::InputKind::kLayerEmbeds), 0U);
  EXPECT_EQ(Count(plain->graph, ir::Op::kAdd) + 3U, Count(step->graph, ir::Op::kAdd));

  // Staging and chunk splitting with SpansWithin + InjectedRowsPart.
  shape.segments[0].embeds = true;
  constexpr std::size_t kWidth = 4;
  std::vector<float> main_v(3 * kWidth, 1.0F);
  std::vector<float> ds0(3 * kWidth), ds1(3 * kWidth), ds2(3 * kWidth);
  for (std::size_t i = 0; i < 3 * kWidth; ++i) {
    ds0[i] = 10.0F + static_cast<float>(i);
    ds1[i] = 20.0F + static_cast<float>(i);
    ds2[i] = 30.0F + static_cast<float>(i);
  }
  en::InjectedRows span{.first = 2, .rows = 3, .values = main_v, .layer_count = 3};
  span.layer_values[0] = ds0;
  span.layer_values[1] = ds1;
  span.layer_values[2] = ds2;

  // Split across chunk [3, 8) -> rows [3, 5) of segment (offset 1, rows 2).
  std::vector<en::InjectedRows> chunk_spans;
  en::SpansWithin(std::span<const en::InjectedRows>(&span, 1), 3, 5, chunk_spans,
                  &en::InjectedRowsPart);
  ASSERT_EQ(chunk_spans.size(), 1U);
  EXPECT_EQ(chunk_spans[0].first, 0U);
  EXPECT_EQ(chunk_spans[0].rows, 2U);
  EXPECT_EQ(chunk_spans[0].layer_count, 3U);
  EXPECT_EQ(chunk_spans[0].layer_values[0].front(), ds0[kWidth]);
  EXPECT_EQ(chunk_spans[0].layer_values[2].back(), ds2.back());

  // WriteLayerEmbeds into joined [kWidth, 12] (seg0: 8 rows, seg1: 4 rows).
  const std::array<std::span<const en::InjectedRows>, 2> per_seg{
      std::span<const en::InjectedRows>(&span, 1), {}};
  std::vector<float> staged(12 * kWidth, -1.0F);
  ASSERT_TRUE(en::step_inputs::WriteLayerEmbeds(shape, per_seg, 1,
                                                std::as_writable_bytes(std::span(staged))));
  for (std::size_t r = 0; r < 12; ++r) {
    for (std::size_t c = 0; c < kWidth; ++c) {
      const float expected = (r >= 2 && r < 5) ? ds1[((r - 2) * kWidth) + c] : 0.0F;
      EXPECT_EQ(staged[(r * kWidth) + c], expected) << "row " << r << " col " << c;
    }
  }
}

}  // namespace
