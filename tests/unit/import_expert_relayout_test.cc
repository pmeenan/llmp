// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The importer's routed-expert relayout (import/expert_relayout.h): which
// tables it takes, the assemblies it makes, and that the published bytes
// decode (kernels/reference) to exactly the split source's values.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <map>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/expert_relayout.h"
#include "import/indexed_parts.h"
#include "import/readers/safetensors.h"
#include "import_fixtures.h"
#include "kernels/reference/decode.h"
#include "spec/mapping.h"
#include "spec/spec.h"

namespace llmp::import {
namespace {

using format::Encoding;
using format::Layout;
using format::PartRole;
using format::TensorFormat;

constexpr std::uint32_t kExperts = 3;

TensorFormat Split(std::uint64_t k, std::uint64_t n, std::uint64_t experts = 0) {
  TensorFormat f{.encoding = Encoding::kNvfp4,
                 .layout = Layout::kSplit,
                 .shape = {.ne = {k, n, 1, 1}, .rank = 2}};
  f.params.tensor_scale = true;
  if (experts != 0) {
    f.shape.ne[2] = experts;
    f.shape.rank = 3;
  }
  return f;
}

TEST(ImportExpertRelayoutTest, RelaysOutOnlyLosslessBlockScaledTables) {
  EXPECT_TRUE(RelaysOut(Split(2560, 640, 512)));
  EXPECT_TRUE(RelaysOut(Split(640, 2560, 512)));
  EXPECT_FALSE(RelaysOut(Split(2560, 640)));       // not a table of experts
  EXPECT_FALSE(RelaysOut(Split(2560, 600, 512)));  // rows not whole atoms: would grow
  EXPECT_FALSE(RelaysOut(Split(2576, 640, 512)));  // 161 scales a row: not whole atoms
  // Any whole number of atom columns: NVFP4 at hidden 5120, 7168 and 8192
  // (320, 448 and 512 scales a row; the writer sizes the route's bands).
  EXPECT_TRUE(RelaysOut(Split(5120, 640, 16)));
  EXPECT_TRUE(RelaysOut(Split(7168, 640, 16)));
  EXPECT_TRUE(RelaysOut(Split(8192, 640, 512)));
  auto mx = Split(2560, 640, 512);
  mx.encoding = Encoding::kMxfp8;
  mx.params.tensor_scale = false;
  EXPECT_TRUE(RelaysOut(mx));
  auto mx4 = Split(2560, 640, 512);
  mx4.encoding = Encoding::kMxfp4;
  mx4.params.tensor_scale = false;
  EXPECT_TRUE(RelaysOut(mx4));
  auto atoms = Split(2560, 640, 512);
  atoms.layout = Layout::kScaleAtoms;
  EXPECT_FALSE(RelaysOut(atoms));
}

// A synthetic checkpoint of three experts' gate, up and down matrices,
// their bytes in one file.
struct Source {
  Checkpoint checkpoint{};
  std::vector<std::byte> file{};
  std::map<std::string, std::uint32_t> index{};
  void Add(const std::string& name, const TensorFormat& f, PartRole role, std::uint32_t seed) {
    const auto parts = format::PartsOf(f);
    const auto bytes = parts->Find(role)->bytes;
    const std::uint64_t at = file.size();
    for (std::uint64_t i = 0; i < bytes; ++i) {
      auto v = static_cast<std::uint8_t>((i * 37 + seed * 101 + 11) % 251);
      // Finite positive E4M3 block scales; F32 tensor scales of 0.5.
      if (role == PartRole::kBlockScales) v = static_cast<std::uint8_t>(0x28 + (v % 0x30));
      if (role == PartRole::kTensorScale) v = std::array<std::uint8_t, 4>{0, 0, 0, 0x3F}[i];
      file.push_back(static_cast<std::byte>(v));
    }
    index[name] = static_cast<std::uint32_t>(checkpoint.tensors.size());
    checkpoint.tensors.push_back({.name = name,
                                  .format = f,
                                  .part = role,
                                  .experts = false,
                                  .extent = {.file = 0, .offset = at, .bytes = bytes}});
  }
};

// Runs every member's route into its output part.
std::map<std::pair<std::uint32_t, PartRole>, std::vector<std::byte>> Publish(
    const IndexedPartPlan& plan, std::span<const std::byte> file) {
  std::map<std::pair<std::uint32_t, PartRole>, std::vector<std::byte>> out;
  for (std::uint32_t o = 0; o < plan.outputs().size(); ++o)
    for (const auto& part : plan.outputs()[o].parts.parts())
      out[{o, part.role}].resize(static_cast<std::size_t>(part.bytes));
  // As the writer sizes it: the widest route's own need (the writer keeps at
  // least 64 KiB for folds; none here).
  std::vector<std::byte> workspace(static_cast<std::size_t>(plan.route_workspace_bytes()));
  for (const auto& member : plan.members()) {
    auto run = member.route.Start(workspace);
    EXPECT_TRUE(run);
    if (!run) continue;
    auto& target = out[{member.output, member.part}];
    const PartSink sink = [&](std::uint64_t at,
                              std::span<const std::byte> bytes) -> std::expected<void, Error> {
      std::memcpy(target.data() + member.destination + at, bytes.data(), bytes.size());
      return {};
    };
    const auto source = file.subspan(static_cast<std::size_t>(member.extent.offset),
                                     static_cast<std::size_t>(member.extent.bytes));
    // Odd fragments, as a stream delivers them.
    for (std::size_t at = 0; at < source.size();) {
      const auto count = std::min<std::size_t>(997, source.size() - at);
      EXPECT_TRUE(run->Consume(at, source.subspan(at, count), sink));
      at += count;
    }
    EXPECT_TRUE(run->Finish());
  }
  return out;
}

std::vector<float> Decode(const TensorFormat& f,
                          std::span<const kernels::reference::PartView> parts) {
  std::vector<float> out(f.shape.ne[0] * f.shape.ne[1]);
  const auto ok = kernels::reference::DecodeRows(f, parts, 0, 0, f.shape.ne[1], out);
  EXPECT_TRUE(ok) << (ok ? "" : kernels::reference::DecodeErrorName(ok.error()));
  return out;
}

// MXFP8, and a declared W4A4 NVFP4 matrix (F7f: its tensor scale copied).
TEST(ImportExpertRelayoutTest, DenseBlockScaledAtomsPreserveValuesAndHeadPermutations) {
  for (int combo = 0; combo < 6; ++combo) {
    const int permutation = combo % 3;
    const bool nvfp4 = combo >= 3;
    // HeadPermutationPlan makes no plan for an NVFP4 matrix (its split
    // source's own), so there is no permuted NVFP4 matrix to relay out.
    if (nvfp4 && permutation != 0) continue;
    SCOPED_TRACE(combo);
    TensorFormat f{.encoding = nvfp4 ? Encoding::kNvfp4 : Encoding::kMxfp8,
                   .layout = Layout::kSplit,
                   .shape = {.ne = {384, 256, 1, 1}, .rank = 2}};
    f.params.tensor_scale = nvfp4;
    f.params.fp4_inputs = nvfp4;
    std::vector<PartRole> roles{PartRole::kCodes, PartRole::kBlockScales};
    if (nvfp4) roles.push_back(PartRole::kTensorScale);
    Source source;
    TensorAssembly matrix{.name = "matrix", .format = f};
    for (const auto role : roles) {
      const auto index = static_cast<std::uint32_t>(source.checkpoint.tensors.size());
      source.Add(std::to_string(index), f, role, 3);
      matrix.parts.push_back({.part = role, .sources = {index}});
    }
    source.checkpoint.container = "safetensors";
    source.checkpoint.files.push_back({.name = "weights", .bytes = source.file.size()});
    if (permutation) {
      auto plan =
          HeadPermutationPlan::Make(f, permutation == 1 ? HeadAxis::kRows : HeadAxis::kColumns, 2,
                                    4, permutation == 1 ? 32 : 96, permutation == 1 ? 64 : 0);
      ASSERT_TRUE(plan);
      matrix.permutation = *plan;
    }
    const auto original = matrix;
    ASSERT_EQ(RelayoutBlockScaledMatrix(matrix, {}), true);
    EXPECT_EQ(matrix.format.layout, Layout::kScaleAtoms);
    EXPECT_EQ(matrix.relayout_from, Layout::kSplit);
    std::vector<TensorAssembly> outputs{matrix};
    std::vector<SourceDisposition> dispositions(source.checkpoint.tensors.size());
    auto cost = IndexedPartPlan::Bound(source.checkpoint, outputs);
    ASSERT_TRUE(cost);
    auto plan = IndexedPartPlan::Make(Checkpoint(source.checkpoint), outputs, dispositions, *cost);
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().reason);
    const auto published = Publish(*plan, source.file);
    std::vector<TensorAssembly> controls{original};
    auto control_cost = IndexedPartPlan::Bound(source.checkpoint, controls);
    ASSERT_TRUE(control_cost);
    auto control =
        IndexedPartPlan::Make(Checkpoint(source.checkpoint), controls, dispositions, *control_cost);
    ASSERT_TRUE(control);
    const auto split = Publish(*control, source.file);
    std::vector<kernels::reference::PartView> atoms_view(roles.size()), split_view(roles.size());
    std::size_t i = 0;
    for (const auto role : roles) {
      atoms_view[i] = {role, published.at({0, role})};
      split_view[i] = {role, split.at({0, role})};
      EXPECT_EQ(published.at({0, role}).size(), split.at({0, role}).size());
      ++i;
    }
    const auto actual = Decode(matrix.format, atoms_view);
    const auto expected = Decode(f, split_view);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)), 0);
    EXPECT_EQ(published.at({0, PartRole::kCodes}), split.at({0, PartRole::kCodes}));
    if (nvfp4)
      EXPECT_EQ(published.at({0, PartRole::kTensorScale}), split.at({0, PartRole::kTensorScale}));
    // Index trust boundary: refuse truncated scales and a transformed
    // source whose advertised format no longer matches its authenticated part.
    auto bad = source.checkpoint;
    --bad.tensors[1].extent.bytes;
    EXPECT_FALSE(IndexedPartPlan::Make(std::move(bad), outputs, dispositions, *cost));
    outputs[0].format.shape.ne[1] = 128;
    EXPECT_FALSE(
        IndexedPartPlan::Make(Checkpoint(source.checkpoint), outputs, dispositions, *cost));
  }
}

// Only a declared W4A4 NVFP4 matrix moves to atoms: an undeclared one
// (W4A16, the decode family's split scales) stays split.
TEST(ImportExpertRelayoutTest, UndeclaredNvfp4MatrixStaysSplit) {
  TensorFormat f{.encoding = Encoding::kNvfp4,
                 .layout = Layout::kSplit,
                 .shape = {.ne = {384, 256, 1, 1}, .rank = 2}};
  f.params.tensor_scale = true;
  TensorAssembly matrix{.name = "matrix",
                        .format = f,
                        .parts = {{.part = PartRole::kCodes, .sources = {0}},
                                  {.part = PartRole::kBlockScales, .sources = {1}},
                                  {.part = PartRole::kTensorScale, .sources = {2}}}};
  EXPECT_EQ(RelayoutBlockScaledMatrix(matrix, {}), false);
  EXPECT_EQ(matrix.format.layout, Layout::kSplit);
  matrix.format.params.fp4_inputs = true;
  EXPECT_EQ(RelayoutBlockScaledMatrix(matrix, {}), true);
  EXPECT_EQ(matrix.format.layout, Layout::kScaleAtoms);
}

// A declared NVFP4 matrix stays split unless its rows are whole atoms (N a
// multiple of 128) and its K whole atom columns (a multiple of 64 = 4 blocks
// of 16); the one such matrix no head permutation ever reaches (F7f).
TEST(ImportExpertRelayoutTest, DeclaredNvfp4MatrixWithPartialAtomsStaysSplit) {
  const auto declared = [](std::uint64_t k, std::uint64_t n) {
    TensorFormat f{.encoding = Encoding::kNvfp4,
                   .layout = Layout::kSplit,
                   .shape = {.ne = {k, n, 1, 1}, .rank = 2}};
    f.params.tensor_scale = true;
    f.params.fp4_inputs = true;
    return TensorAssembly{.name = "matrix",
                          .format = f,
                          .parts = {{.part = PartRole::kCodes, .sources = {0}},
                                    {.part = PartRole::kBlockScales, .sources = {1}},
                                    {.part = PartRole::kTensorScale, .sources = {2}}}};
  };
  // K 352: 22 blocks of 16, not whole atom columns; N 160: not a 64-row half-atom.
  for (const auto [k, n] :
       {std::pair{352ULL, 256ULL}, std::pair{384ULL, 160ULL}, std::pair{352ULL, 192ULL}}) {
    SCOPED_TRACE(std::format("K {} N {}", k, n));
    auto matrix = declared(k, n);
    EXPECT_EQ(RelayoutBlockScaledMatrix(matrix, {}), false);
    EXPECT_EQ(matrix.format.layout, Layout::kSplit);
    EXPECT_FALSE(matrix.relayout_from);
  }
  // N 192 (64-row half-atom multiple) with whole K atom columns pads to 256-row atoms.
  auto half_atom = declared(384, 192);
  EXPECT_EQ(RelayoutBlockScaledMatrix(half_atom, {}), true);
  EXPECT_EQ(half_atom.format.layout, Layout::kScaleAtoms);
  EXPECT_EQ(half_atom.relayout_from, Layout::kSplit);
  auto whole = declared(384, 256);
  EXPECT_EQ(RelayoutBlockScaledMatrix(whole, {}), true);
  EXPECT_EQ(whole.format.layout, Layout::kScaleAtoms);
  // The head permutation plan refuses an NVFP4 matrix (its split source's own
  // layout is what a permuted read decodes), so no permuted NVFP4 matrix
  // reaches the relayout: the composition the MXFP8 case above exercises is
  // never asked of NVFP4 atoms.
  const auto nvfp4 = declared(384, 256);
  for (const HeadAxis axis : {HeadAxis::kRows, HeadAxis::kColumns}) {
    EXPECT_FALSE(HeadPermutationPlan::Make(nvfp4.format, axis, 2, 4,
                                           axis == HeadAxis::kRows ? 32 : 96,
                                           axis == HeadAxis::kRows ? 64 : 0)
                     .has_value());
  }
}

TEST(ImportExpertRelayoutTest, DenseMxfp8RelayoutKeepsPartialAtomsSplit) {
  for (const auto shape : {std::array<std::uint64_t, 2>{384, 48}, {352, 256}, {384, 255}}) {
    TensorAssembly matrix{.name = "matrix",
                          .format = {.encoding = Encoding::kMxfp8,
                                     .layout = Layout::kSplit,
                                     .shape = {.ne = {shape[0], shape[1], 1, 1}, .rank = 2}},
                          .parts = {{.part = PartRole::kCodes, .sources = {0}},
                                    {.part = PartRole::kBlockScales, .sources = {1}}}};
    EXPECT_EQ(RelayoutBlockScaledMatrix(matrix, {}), false);
    EXPECT_EQ(matrix.format.layout, Layout::kSplit);
    EXPECT_FALSE(matrix.relayout_from);
  }
}

TEST(ImportExpertRelayoutTest, CopiedMxfp8LookupAndTiedTablesKeepRowAddressableScales) {
  const std::array slots{spec::SlotRule{.slot = "embed", .kind = "embedding.token"}};
  const std::array rules{
      spec::TensorRule{.pattern = "lookup", .slot = "embed", .role = "table", .fallback = "tied"}};
  const spec::Mapping mapping{.architecture = "fixture", .slots = slots, .tensors = rules};
  for (const std::string name : {"lookup", "tied", "linear"}) {
    TensorAssembly matrix{.name = name,
                          .format = {.encoding = Encoding::kMxfp8,
                                     .layout = Layout::kSplit,
                                     .shape = {.ne = {384, 256, 1, 1}, .rank = 2}},
                          .parts = {{.part = PartRole::kCodes, .sources = {0}},
                                    {.part = PartRole::kBlockScales, .sources = {1}}}};
    const bool linear = name == "linear";
    EXPECT_EQ(RelayoutBlockScaledMatrix(matrix, mapping), linear);
    EXPECT_EQ(matrix.format.layout, linear ? Layout::kScaleAtoms : Layout::kSplit);
    EXPECT_EQ(matrix.relayout_from.has_value(), linear);
    EXPECT_EQ(format::RowBytes(matrix.format, PartRole::kBlockScales).has_value(), !linear);
  }
}

// Gate and up [K hidden, N 128], down [K 128, N 128]: whole atoms. Hidden
// 5120 and 7168 (Llama 4 Scout's and the DeepSeek V3 class's) have 320 and
// 448 scales a row, wider than a 64 KiB workspace's two bands.
class RelaidTables : public ::testing::TestWithParam<std::uint64_t> {};
INSTANTIATE_TEST_SUITE_P(Hidden, RelaidTables, ::testing::Values(64U, 5120U, 7168U));

TEST_P(RelaidTables, DecodeToTheSplitSourcesValues) {
  const std::uint64_t hidden = GetParam();
  const std::array<std::pair<std::string, TensorFormat>, 3> projections{
      {{"gate", Split(hidden, 128)}, {"up", Split(hidden, 128)}, {"down", Split(128, 128)}}};
  Source s;
  for (std::uint32_t e = 0; e < kExperts; ++e)
    for (std::size_t p = 0; p < projections.size(); ++p)
      for (const auto role : {PartRole::kCodes, PartRole::kBlockScales, PartRole::kTensorScale})
        s.Add(std::format("{}.{}.{}", projections[p].first, e, static_cast<int>(role)),
              projections[p].second, role, static_cast<std::uint32_t>((e * 3) + p));
  s.checkpoint.container = "safetensors";
  s.checkpoint.files.push_back({.name = "model.safetensors", .bytes = s.file.size()});

  std::vector<TensorAssembly> outputs;
  std::vector<ExpertTable> tables;
  for (std::size_t p = 0; p < projections.size(); ++p) {
    const auto& [name, f] = projections[p];
    TensorAssembly a{.name = "blk.0.ffn_" + name + "_exps.weight",
                     .format = Split(f.shape.ne[0], f.shape.ne[1], kExperts)};
    for (const auto role : {PartRole::kCodes, PartRole::kBlockScales, PartRole::kTensorScale}) {
      PartAssembly part{.part = role, .kind = PartAssemblyKind::kMatrices, .sources = {}};
      for (std::uint32_t e = 0; e < kExperts; ++e)
        part.sources.push_back(
            s.index.at(std::format("{}.{}.{}", name, e, static_cast<int>(role))));
      a.parts.push_back(std::move(part));
    }
    tables.push_back({.output = static_cast<std::uint32_t>(p),
                      .projection = p == 0   ? ExpertProjection::kGate
                                    : p == 1 ? ExpertProjection::kUp
                                             : ExpertProjection::kDown,
                      .moe = 0,
                      .name = a.name,
                      .stacked = p == 0 ? "blk.0.ffn_gate_up_exps.weight" : "",
                      .scales = a.name + "_scale_2"});
    outputs.push_back(std::move(a));
  }
  auto summary = RelayoutExpertTables(outputs, tables);
  ASSERT_TRUE(summary);
  EXPECT_EQ(summary->tables, 2U);
  EXPECT_EQ(summary->stacked, 1U);
  EXPECT_EQ(summary->scale_vectors, 3U);
  ASSERT_EQ(outputs.size(), 5U);
  EXPECT_EQ(outputs[0].name, "blk.0.ffn_gate_up_exps.weight");
  EXPECT_EQ(outputs[0].format.layout, Layout::kScaleAtoms);
  EXPECT_EQ(outputs[0].format.stacked, 2U);
  EXPECT_EQ(outputs[0].format.shape.ne[1], 256U);
  EXPECT_EQ(outputs[0].format.shape.ne[0], hidden);
  EXPECT_FALSE(outputs[0].format.params.tensor_scale);
  EXPECT_EQ(outputs[1].name, "blk.0.ffn_down_exps.weight");
  EXPECT_EQ(outputs[2].name, "blk.0.ffn_gate_exps.weight_scale_2");
  EXPECT_EQ(outputs[2].format.encoding, Encoding::kF32);
  EXPECT_EQ(outputs[2].format.shape.ne[0], kExperts);

  // The relaid form is no larger than the source.
  std::uint64_t before = 0, after = 0;
  for (const auto& t : s.checkpoint.tensors) before += t.extent.bytes;
  std::vector<SourceDisposition> dispositions(s.checkpoint.tensors.size());
  auto cost = IndexedPartPlan::Bound(s.checkpoint, outputs);
  ASSERT_TRUE(cost);
  auto plan = IndexedPartPlan::Make(std::move(s.checkpoint), outputs, dispositions, *cost);
  ASSERT_TRUE(plan) << plan.error().reason;
  for (const auto& out : plan->outputs())
    for (const auto& part : out.parts.parts()) after += part.bytes;
  EXPECT_EQ(after, before);
  EXPECT_EQ(plan->outputs()[0].relayout_from, Layout::kSplit);
  EXPECT_EQ(plan->outputs()[1].relayout_from, Layout::kSplit);
  EXPECT_FALSE(plan->outputs()[2].relayout_from);
  EXPECT_EQ(plan->route_workspace_bytes(),
            2 * format::kScaleAtomRows * std::max<std::uint64_t>(hidden, 128) / 16);

  const auto published = Publish(*plan, s.file);
  const auto& src = plan->source();
  const auto bytes_of = [&](const std::string& name) {
    const auto& t = src.tensors[s.index.at(name)];
    return std::span<const std::byte>(s.file).subspan(static_cast<std::size_t>(t.extent.offset),
                                                      static_cast<std::size_t>(t.extent.bytes));
  };
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    SCOPED_TRACE(e);
    for (std::uint32_t o = 0; o < 2; ++o) {
      // The relaid table's expert e, one slice of each part.
      auto slice = plan->outputs()[o].format;
      slice.shape.ne[2] = 1;
      slice.shape.rank = 2;
      const auto slice_parts = format::PartsOf(slice);
      ASSERT_TRUE(slice_parts);
      const auto codes_bytes = slice_parts->Find(PartRole::kCodes)->bytes;
      const auto scale_bytes = slice_parts->Find(PartRole::kBlockScales)->bytes;
      const std::array<kernels::reference::PartView, 2> relaid{
          {{PartRole::kCodes, std::span(published.at({o, PartRole::kCodes}))
                                  .subspan(static_cast<std::size_t>(e * codes_bytes),
                                           static_cast<std::size_t>(codes_bytes))},
           {PartRole::kBlockScales, std::span(published.at({o, PartRole::kBlockScales}))
                                        .subspan(static_cast<std::size_t>(e * scale_bytes),
                                                 static_cast<std::size_t>(scale_bytes))}}};
      const auto now = Decode(slice, relaid);
      // The split sources' values (without their tensor scales, which the
      // vectors carry), gate's rows then up's.
      std::vector<float> was;
      for (const std::string& name :
           o == 0 ? std::vector<std::string>{"gate", "up"} : std::vector<std::string>{"down"}) {
        auto f = projections[name == "gate" ? 0 : name == "up" ? 1 : 2].second;
        f.params.tensor_scale = false;
        const std::array<kernels::reference::PartView, 2> split{
            {{PartRole::kCodes,
              bytes_of(std::format("{}.{}.{}", name, e, static_cast<int>(PartRole::kCodes)))},
             {PartRole::kBlockScales,
              bytes_of(
                  std::format("{}.{}.{}", name, e, static_cast<int>(PartRole::kBlockScales)))}}};
        const auto values = Decode(f, split);
        was.insert(was.end(), values.begin(), values.end());
      }
      ASSERT_EQ(now.size(), was.size());
      EXPECT_EQ(std::memcmp(now.data(), was.data(), now.size() * sizeof(float)), 0);
    }
    // Each projection's tensor scale, gathered in expert order.
    for (std::uint32_t v = 0; v < 3; ++v) {
      const auto& vector = published.at({2 + v, PartRole::kData});
      const std::string name = std::array{"gate", "up", "down"}[v];
      const auto scale =
          bytes_of(std::format("{}.{}.{}", name, e, static_cast<int>(PartRole::kTensorScale)));
      EXPECT_EQ(std::memcmp(vector.data() + (4 * e), scale.data(), 4), 0);
    }
  }
}

// Half-atom gate and up (e.g. N=192 each -> 2*192=384 = 3 whole 128-row scale
// atoms, as Gemma-4-26B-A4B's 704 -> 1408) pair and relay out into stacked
// scale_atoms whose decoded values match the split sources bit-for-bit; an
// unpaired half-atom table stays split.
TEST(ImportExpertRelayoutTest, StackedHalfAtomGateUpDecodesToSplitSources) {
  constexpr std::uint64_t kHidden = 256, kHalf = 192;
  const std::array<std::pair<std::string, TensorFormat>, 3> projections{
      {{"gate", Split(kHidden, kHalf)},
       {"up", Split(kHidden, kHalf)},
       {"down", Split(kHalf, kHidden)}}};
  Source s;
  for (std::uint32_t e = 0; e < kExperts; ++e)
    for (std::size_t p = 0; p < projections.size(); ++p)
      for (const auto role : {PartRole::kCodes, PartRole::kBlockScales, PartRole::kTensorScale})
        s.Add(std::format("{}.{}.{}", projections[p].first, e, static_cast<int>(role)),
              projections[p].second, role, static_cast<std::uint32_t>((e * 3) + p + 17));
  s.checkpoint.container = "safetensors";
  s.checkpoint.files.push_back({.name = "model.safetensors", .bytes = s.file.size()});

  std::vector<TensorAssembly> outputs;
  std::vector<ExpertTable> tables;
  for (std::size_t p = 0; p < projections.size(); ++p) {
    const auto& [name, f] = projections[p];
    TensorAssembly a{.name = "blk.0.ffn_" + name + "_exps.weight",
                     .format = Split(f.shape.ne[0], f.shape.ne[1], kExperts)};
    for (const auto role : {PartRole::kCodes, PartRole::kBlockScales, PartRole::kTensorScale}) {
      PartAssembly part{.part = role, .kind = PartAssemblyKind::kMatrices, .sources = {}};
      for (std::uint32_t e = 0; e < kExperts; ++e)
        part.sources.push_back(
            s.index.at(std::format("{}.{}.{}", name, e, static_cast<int>(role))));
      a.parts.push_back(std::move(part));
    }
    tables.push_back({.output = static_cast<std::uint32_t>(p),
                      .projection = p == 0   ? ExpertProjection::kGate
                                    : p == 1 ? ExpertProjection::kUp
                                             : ExpertProjection::kDown,
                      .moe = 0,
                      .name = a.name,
                      .stacked = p == 0 ? "blk.0.ffn_gate_up_exps.weight" : "",
                      .scales = a.name + "_scale_2"});
    outputs.push_back(std::move(a));
  }
  auto summary = RelayoutExpertTables(outputs, tables);
  ASSERT_TRUE(summary) << summary.error().reason;
  EXPECT_EQ(summary->tables, 2U);
  EXPECT_EQ(summary->stacked, 1U);
  EXPECT_EQ(summary->scale_vectors, 3U);
  ASSERT_EQ(outputs.size(), 5U);
  EXPECT_EQ(outputs[0].name, "blk.0.ffn_gate_up_exps.weight");
  EXPECT_EQ(outputs[0].format.layout, Layout::kScaleAtoms);
  EXPECT_EQ(outputs[0].format.stacked, 2U);
  EXPECT_EQ(outputs[0].format.shape.ne[1], 2 * kHalf);

  std::vector<SourceDisposition> dispositions(s.checkpoint.tensors.size());
  auto cost = IndexedPartPlan::Bound(s.checkpoint, outputs);
  ASSERT_TRUE(cost);
  auto plan = IndexedPartPlan::Make(std::move(s.checkpoint), outputs, dispositions, *cost);
  ASSERT_TRUE(plan) << plan.error().reason;
  const auto published = Publish(*plan, s.file);
  const auto& src = plan->source();
  const auto bytes_of = [&](const std::string& name) {
    const auto& t = src.tensors[s.index.at(name)];
    return std::span<const std::byte>(s.file).subspan(static_cast<std::size_t>(t.extent.offset),
                                                      static_cast<std::size_t>(t.extent.bytes));
  };
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    auto slice = plan->outputs()[0].format;
    slice.shape.ne[2] = 1;
    slice.shape.rank = 2;
    const auto slice_parts = format::PartsOf(slice);
    ASSERT_TRUE(slice_parts);
    const auto codes_bytes = slice_parts->Find(PartRole::kCodes)->bytes;
    const auto scale_bytes = slice_parts->Find(PartRole::kBlockScales)->bytes;
    const std::array<kernels::reference::PartView, 2> relaid{
        {{PartRole::kCodes, std::span(published.at({0, PartRole::kCodes}))
                                .subspan(static_cast<std::size_t>(e * codes_bytes),
                                         static_cast<std::size_t>(codes_bytes))},
         {PartRole::kBlockScales, std::span(published.at({0, PartRole::kBlockScales}))
                                      .subspan(static_cast<std::size_t>(e * scale_bytes),
                                               static_cast<std::size_t>(scale_bytes))}}};
    const auto now = Decode(slice, relaid);
    std::vector<float> was;
    for (const std::string& name : std::array<std::string, 2>{"gate", "up"}) {
      auto f = projections[name == "gate" ? 0 : 1].second;
      f.params.tensor_scale = false;
      const std::array<kernels::reference::PartView, 2> split{
          {{PartRole::kCodes,
            bytes_of(std::format("{}.{}.{}", name, e, static_cast<int>(PartRole::kCodes)))},
           {PartRole::kBlockScales,
            bytes_of(std::format("{}.{}.{}", name, e, static_cast<int>(PartRole::kBlockScales)))}}};
      const auto values = Decode(f, split);
      was.insert(was.end(), values.begin(), values.end());
    }
    ASSERT_EQ(now.size(), was.size());
    EXPECT_EQ(std::memcmp(now.data(), was.data(), now.size() * sizeof(float)), 0);
  }
}

// A row table gathered from split row blocks, row-interleaved: each row's
// codes then its scales, decoding to the blocks' values in order.
TEST(ImportExpertRelayoutTest, NonAtomExpertRowsKeepPackedBytesAndSeparateTheirScalars) {
  Source source;
  // 672 % 64 == 32 (not a 64-row half-atom multiple), so stays packed kSplit.
  TensorAssembly output{.name = "blk.0.ffn_down_exps.weight", .format = Split(64, 672, kExperts)};
  for (const auto role : {PartRole::kCodes, PartRole::kBlockScales, PartRole::kTensorScale}) {
    PartAssembly part{.part = role, .kind = PartAssemblyKind::kMatrices};
    for (std::uint32_t expert = 0; expert < kExperts; ++expert) {
      const auto name = std::format("{}.{}", expert, static_cast<int>(role));
      source.Add(name, Split(64, 672), role, expert);
      part.sources.push_back(source.index.at(name));
    }
    output.parts.push_back(std::move(part));
  }
  source.checkpoint.files.push_back({.name = "model.safetensors", .bytes = source.file.size()});
  std::vector<TensorAssembly> outputs{output};
  const ExpertTable table{.output = 0,
                          .projection = ExpertProjection::kDown,
                          .name = output.name,
                          .scales = "projection_scales"};
  auto changed = RelayoutExpertTables(outputs, std::span(&table, 1));
  ASSERT_TRUE(changed);
  EXPECT_EQ(changed->tables, 0U);
  EXPECT_EQ(changed->scale_vectors, 1U);
  auto cost = IndexedPartPlan::Bound(source.checkpoint, outputs);
  ASSERT_TRUE(cost);
  const std::vector<SourceDisposition> dispositions(source.checkpoint.tensors.size());
  auto plan = IndexedPartPlan::Make(std::move(source.checkpoint), outputs, dispositions, *cost);
  ASSERT_TRUE(plan) << plan.error().ToString();
  const auto published = Publish(*plan, source.file);
  for (const auto role : {PartRole::kCodes, PartRole::kBlockScales, PartRole::kTensorScale}) {
    std::vector<std::byte> expected;
    for (const auto& member : plan->source().tensors) {
      if (member.part != role) continue;
      const auto bytes = std::span(source.file).subspan(member.extent.offset, member.extent.bytes);
      expected.insert(expected.end(), bytes.begin(), bytes.end());
    }
    EXPECT_EQ(published.at({role == PartRole::kTensorScale ? 1U : 0U,
                            role == PartRole::kTensorScale ? PartRole::kData : role}),
              expected);
  }
}

TEST(ImportExpertRelayoutTest, RowTablesInterleaveToTheSplitBlocksValues) {
  constexpr std::uint64_t kK = 64;
  const std::array<std::uint64_t, 2> blocks{5, 3};
  Source s;
  for (std::size_t b = 0; b < blocks.size(); ++b)
    for (const auto role : {PartRole::kCodes, PartRole::kBlockScales})
      s.Add(std::format("rows.{}.{}", b, static_cast<int>(role)), Split(kK, blocks[b]), role,
            static_cast<std::uint32_t>(b + 7));
  s.Add("scale", Split(kK, blocks[0]), PartRole::kTensorScale, 0);
  s.checkpoint.container = "safetensors";
  s.checkpoint.files.push_back({.name = "model.safetensors", .bytes = s.file.size()});
  TensorAssembly table{.name = "table.weight", .format = Split(kK, 8)};
  for (const auto role : {PartRole::kCodes, PartRole::kBlockScales}) {
    PartAssembly part{.part = role, .kind = PartAssemblyKind::kRows, .sources = {}};
    for (std::size_t b = 0; b < blocks.size(); ++b)
      part.sources.push_back(s.index.at(std::format("rows.{}.{}", b, static_cast<int>(role))));
    table.parts.push_back(std::move(part));
  }
  table.parts.push_back({.part = PartRole::kTensorScale,
                         .kind = PartAssemblyKind::kSharedTensorScale,
                         .sources = {s.index.at("scale")}});
  auto relaid = RelayoutRowTable(table);
  ASSERT_TRUE(relaid && *relaid);
  EXPECT_EQ(table.format.layout, Layout::kRowInterleaved);
  EXPECT_EQ(table.relayout_from, Layout::kSplit);
  ASSERT_EQ(table.parts.size(), 2U);
  EXPECT_EQ(table.parts[0].kind, PartAssemblyKind::kInterleavedRows);
  // Not a split row table: unchanged.
  auto again = table;
  EXPECT_FALSE(*RelayoutRowTable(again));
  std::vector<TensorAssembly> outputs{table};
  std::vector<SourceDisposition> dispositions(s.checkpoint.tensors.size());
  auto cost = IndexedPartPlan::Bound(s.checkpoint, outputs);
  ASSERT_TRUE(cost);
  auto plan = IndexedPartPlan::Make(std::move(s.checkpoint), outputs, dispositions, *cost);
  ASSERT_TRUE(plan) << plan.error().reason;
  const auto published = Publish(*plan, s.file);
  const std::array<kernels::reference::PartView, 2> interleaved{
      {{PartRole::kData, published.at({0, PartRole::kData})},
       {PartRole::kTensorScale, published.at({0, PartRole::kTensorScale})}}};
  const auto now = Decode(table.format, interleaved);
  std::vector<float> was;
  const auto& src = plan->source();
  const auto bytes_of = [&](const std::string& name) {
    const auto& t = src.tensors[s.index.at(name)];
    return std::span<const std::byte>(s.file).subspan(static_cast<std::size_t>(t.extent.offset),
                                                      static_cast<std::size_t>(t.extent.bytes));
  };
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    const std::array<kernels::reference::PartView, 3> split{
        {{PartRole::kCodes,
          bytes_of(std::format("rows.{}.{}", b, static_cast<int>(PartRole::kCodes)))},
         {PartRole::kBlockScales,
          bytes_of(std::format("rows.{}.{}", b, static_cast<int>(PartRole::kBlockScales)))},
         {PartRole::kTensorScale, bytes_of("scale")}}};
    const auto values = Decode(Split(kK, blocks[b]), split);
    was.insert(was.end(), values.begin(), values.end());
  }
  ASSERT_EQ(now.size(), was.size());
  EXPECT_EQ(std::memcmp(now.data(), was.data(), now.size() * sizeof(float)), 0);
}

// Canonical expert-table names by role; anything else, a malformed layer
// index among them, names none.
// Only an encoding a device kernel reads row-interleaved (NVFP4) is relaid
// out; an MXFP8 or MXFP4 row table keeps its split blocks, which its row
// lookups read.
TEST(ImportExpertRelayoutTest, RowTablesRelayOutOnlyWhatAKernelReadsInterleaved) {
  for (const auto encoding : {Encoding::kNvfp4, Encoding::kMxfp8, Encoding::kMxfp4}) {
    SCOPED_TRACE(static_cast<int>(encoding));
    TensorFormat f{
        .encoding = encoding, .layout = Layout::kSplit, .shape = {.ne = {64, 8, 1, 1}, .rank = 2}};
    TensorAssembly table{.name = "table.weight", .format = f};
    for (const auto role : {PartRole::kCodes, PartRole::kBlockScales})
      table.parts.push_back({.part = role, .kind = PartAssemblyKind::kRows, .sources = {0}});
    const auto before = table.format;
    auto relaid = RelayoutRowTable(table);
    ASSERT_TRUE(relaid);
    EXPECT_EQ(*relaid, encoding == Encoding::kNvfp4);
    if (encoding != Encoding::kNvfp4) {
      EXPECT_EQ(table.format, before);
      EXPECT_FALSE(table.relayout_from);
      EXPECT_EQ(table.parts.size(), 2U);
    }
  }
}

// A selected mapping naming one MoE's expert tables a layer by the roles the
// catalog declares expert projections for (components::ImportTransform).
constexpr std::array kMoeSlots{spec::SlotRule{.slot = "moe", .kind = "ffn.moe"},
                               spec::SlotRule{.slot = "ffn", .kind = "ffn.glu"}};
constexpr std::array kMoeTensors{
    spec::TensorRule{.pattern = "blk.{layer}.ffn_gate_exps.weight",
                     .slot = "moe",
                     .role = "gate_experts",
                     .part = PartRole::kCodes,
                     .experts = true},
    spec::TensorRule{.pattern = "blk.{layer}.ffn_up_exps.weight",
                     .slot = "moe",
                     .role = "up_experts",
                     .part = PartRole::kCodes,
                     .experts = true},
    spec::TensorRule{.pattern = "blk.{layer}.ffn_down_exps.weight",
                     .slot = "moe",
                     .role = "down_experts",
                     .part = PartRole::kCodes,
                     .experts = true},
    spec::TensorRule{.pattern = "blk.{layer}.ffn_gate_up_exps.weight",
                     .slot = "moe",
                     .role = "gate_up_experts",
                     .part = PartRole::kCodes,
                     .experts = true},
    spec::TensorRule{.pattern = "custom.gate.weight",
                     .slot = "moe",
                     .role = "gate_experts",
                     .part = PartRole::kCodes,
                     .experts = true},
    // A dense FFN's gate is not an expert table, whatever its name.
    spec::TensorRule{.pattern = "blk.{layer}.ffn_gate_dense_exps.weight",
                     .slot = "ffn",
                     .role = "gate",
                     .part = PartRole::kCodes},
};
constexpr spec::Mapping kMoe{.architecture = "fixture", .slots = kMoeSlots, .tensors = kMoeTensors};
constexpr spec::Mapping kNone{.architecture = "fixture"};

TEST(ImportExpertRelayoutTest, NamesExpertTablesByCatalogRoleOfTheSelectedMapping) {
  const auto gate = ExpertTableOf(TensorAssembly{.name = "blk.12.ffn_gate_exps.weight"}, 3, kMoe);
  ASSERT_TRUE(gate && *gate);
  EXPECT_EQ((*gate)->output, 3U);
  EXPECT_EQ((*gate)->moe, 12U);
  EXPECT_EQ((*gate)->projection, ExpertProjection::kGate);
  EXPECT_EQ((*gate)->name, "blk.12.ffn_gate_exps.weight");
  EXPECT_EQ((*gate)->stacked, "blk.12.ffn_gate_up_exps.weight");
  EXPECT_EQ((*gate)->scales, "blk.12.ffn_gate_exps.weight_scale_2");
  const auto down = ExpertTableOf(TensorAssembly{.name = "blk.0.ffn_down_exps.weight"}, 0, kMoe);
  ASSERT_TRUE(down && *down);
  EXPECT_EQ((*down)->projection, ExpertProjection::kDown);
  EXPECT_TRUE((*down)->stacked.empty());
  const auto up = ExpertTableOf(TensorAssembly{.name = "blk.0.ffn_up_exps.weight"}, 0, kMoe);
  ASSERT_TRUE(up && *up);
  EXPECT_EQ((*up)->projection, ExpertProjection::kUp);
  // A table stored stacked at its source (ModelOpt's gate_up_proj) is one
  // table of its own projection, not a gate awaiting an up.
  const auto gate_up =
      ExpertTableOf(TensorAssembly{.name = "blk.1.ffn_gate_up_exps.weight"}, 0, kMoe);
  ASSERT_TRUE(gate_up && *gate_up);
  EXPECT_EQ((*gate_up)->projection, ExpertProjection::kGateUp);
  EXPECT_TRUE((*gate_up)->stacked.empty());
  for (const std::string_view bad :
       {"blk..ffn_gate_exps.weight", "blk.01.ffn_gate_exps.weight", "blk.x.ffn_gate_exps.weight",
        "blk.-1.ffn_gate_exps.weight", "blk.65536.ffn_gate_exps.weight",
        "blk.123456.ffn_gate_exps.weight", "blk.1ffn_gate_exps.weight", "blk_exps.weight",
        "blk.1.ffn_gate_exps.weight_scale", "blk.1.ffn_gate_shexp.weight",
        "blk.1.2.ffn_gate_exps.weight", "token_embd.weight", "blk.1.ffn_gate_dense_exps.weight"}) {
    const auto res = ExpertTableOf(TensorAssembly{.name = std::string(bad)}, 0, kMoe);
    ASSERT_TRUE(res);
    EXPECT_FALSE(*res) << bad;
  }
  // Only the selected mapping classifies: a name other registered mappings
  // (Qwen3.8's, DeepSeek's) give an expert table is not one here.
  const auto foreign =
      ExpertTableOf(TensorAssembly{.name = "blk.0.ffn_gate_exps.weight"}, 0, kNone);
  ASSERT_TRUE(foreign);
  EXPECT_FALSE(*foreign);
}

// A gate without its MoE's up is relaid out alone, under its own name; a
// table missing a part is refused, not dereferenced.
TEST(ImportExpertRelayoutTest, LoneGatesKeepTheirNameAndPartlessTablesAreRefused) {
  std::vector<TensorAssembly> outputs(1);
  outputs[0] = {.name = "blk.0.ffn_gate_exps.weight", .format = Split(64, 128, 2)};
  for (const auto role : {PartRole::kCodes, PartRole::kBlockScales, PartRole::kTensorScale})
    outputs[0].parts.push_back(
        {.part = role, .kind = PartAssemblyKind::kMatrices, .sources = {0, 1}});
  const auto gate = ExpertTableOf(outputs[0], 0, kMoe);
  ASSERT_TRUE(gate && *gate);
  auto lone = outputs;
  auto relaid = RelayoutExpertTables(lone, std::span(&**gate, 1));
  ASSERT_TRUE(relaid);
  EXPECT_EQ(relaid->stacked, 0U);
  ASSERT_EQ(lone.size(), 2U);
  EXPECT_EQ(lone[0].name, "blk.0.ffn_gate_exps.weight");
  EXPECT_EQ(lone[0].format.stacked, 1U);
  EXPECT_EQ(lone[1].name, "blk.0.ffn_gate_exps.weight_scale_2");
  auto partless = outputs;
  partless[0].parts.erase(partless[0].parts.begin() + 1);  // its block scales
  EXPECT_FALSE(RelayoutExpertTables(partless, std::span(&**gate, 1)));
}

TEST(ImportExpertRelayoutTest, KeepsTablesItCannotRelayLosslesslyAndRefusesBadLists) {
  std::vector<TensorAssembly> outputs(1);
  outputs[0] = {.name = "blk.0.ffn_down_exps.weight", .format = Split(64, 100, 2)};
  for (const auto role : {PartRole::kCodes, PartRole::kBlockScales, PartRole::kTensorScale})
    outputs[0].parts.push_back(
        {.part = role, .kind = PartAssemblyKind::kMatrices, .sources = {0, 1}});
  const std::array<ExpertTable, 1> down{{{.output = 0,
                                          .projection = ExpertProjection::kDown,
                                          .name = "blk.0.ffn_down_exps.weight",
                                          .scales = "s"}}};
  auto kept = RelayoutExpertTables(outputs, down);
  ASSERT_TRUE(kept);
  EXPECT_EQ(kept->tables, 0U);
  ASSERT_EQ(outputs.size(), 2U);
  EXPECT_EQ(kept->scale_vectors, 1U);
  EXPECT_EQ(outputs[0].format.layout, Layout::kSplit);
  EXPECT_FALSE(outputs[0].format.params.tensor_scale);
  EXPECT_TRUE(outputs[0].separate_tensor_scale);
  EXPECT_EQ(outputs[0].parts.size(), 2U);
  EXPECT_EQ(outputs[1].name, "s");
  EXPECT_EQ(outputs[1].parts.front().sources, (std::vector<std::uint32_t>{0, 1}));
  // A table that does not relay out need not be gathered expert by expert:
  // an MLX drafter's pre-stacked affine experts are one source per part.
  std::vector<TensorAssembly> stacked(1);
  stacked[0] = {.name = "blk.0.ffn_down_exps.weight", .format = Split(64, 100, 2)};
  stacked[0].format.encoding = Encoding::kAffine;
  for (const auto role : {PartRole::kCodes, PartRole::kBlockScales})
    stacked[0].parts.push_back({.part = role, .kind = PartAssemblyKind::kCopy, .sources = {0}});
  const auto before = stacked[0].name;
  auto whole = RelayoutExpertTables(stacked, down);
  ASSERT_TRUE(whole) << whole.error().reason;
  EXPECT_EQ(whole->tables, 0U);
  ASSERT_EQ(stacked.size(), 1U);
  EXPECT_EQ(stacked[0].name, before);
  EXPECT_EQ(stacked[0].parts.size(), 2U);
  const std::array<ExpertTable, 2> twice{down[0], down[0]};
  EXPECT_FALSE(RelayoutExpertTables(outputs, twice));
  const std::array<ExpertTable, 1> outside{
      {{.output = static_cast<std::uint32_t>(outputs.size()), .name = "x"}}};
  EXPECT_FALSE(RelayoutExpertTables(outputs, outside));
}

// The selected mapping's tables relay out; a gate and up stack only within
// one MoE (one layer's), and a mapping that names no expert tables leaves
// the outputs as they are.
TEST(ImportExpertRelayoutTest, RelayoutExpertTablesByTheSelectedMapping) {
  const auto table = [](std::string name) {
    TensorAssembly a{.name = std::move(name), .format = Split(64, 128, 2)};
    for (const auto role : {PartRole::kCodes, PartRole::kBlockScales, PartRole::kTensorScale})
      a.parts.push_back({.part = role, .kind = PartAssemblyKind::kMatrices, .sources = {0, 1}});
    return a;
  };
  std::vector<TensorAssembly> outputs{table("blk.0.ffn_gate_exps.weight")};
  auto relaid = RelayoutExpertTables(outputs, kMoe);
  ASSERT_TRUE(relaid);
  EXPECT_EQ(relaid->tables, 1U);
  EXPECT_EQ(outputs[0].format.layout, Layout::kScaleAtoms);
  std::vector<TensorAssembly> unnamed{table("blk.0.ffn_gate_exps.weight")};
  auto kept = RelayoutExpertTables(unnamed, kNone);
  ASSERT_TRUE(kept);
  EXPECT_EQ(kept->tables, 0U);
  EXPECT_EQ(unnamed[0].format.layout, Layout::kSplit);
  std::vector<TensorAssembly> custom{table("custom.gate.weight")};
  auto named = RelayoutExpertTables(custom, kMoe);
  ASSERT_TRUE(named);
  EXPECT_EQ(named->tables, 1U);
  EXPECT_EQ(custom[0].format.layout, Layout::kScaleAtoms);
  // A gate and an up of two layers: two MoEs, nothing stacked.
  std::vector<TensorAssembly> apart{table("blk.0.ffn_gate_exps.weight"),
                                    table("blk.1.ffn_up_exps.weight")};
  auto separate = RelayoutExpertTables(apart, kMoe);
  ASSERT_TRUE(separate);
  EXPECT_EQ(separate->tables, 2U);
  EXPECT_EQ(separate->stacked, 0U);
  std::vector<TensorAssembly> together{table("blk.3.ffn_gate_exps.weight"),
                                       table("blk.3.ffn_up_exps.weight")};
  auto stacked = RelayoutExpertTables(together, kMoe);
  ASSERT_TRUE(stacked);
  EXPECT_EQ(stacked->stacked, 1U);
  EXPECT_EQ(together[0].name, "blk.3.ffn_gate_up_exps.weight");
}

TEST(ImportExpertRelayoutTest, RejectsMissingOrMismatchedTensorScaleSources) {
  const std::array<ExpertTable, 1> down{{{.output = 0,
                                          .projection = ExpertProjection::kDown,
                                          .name = "blk.0.ffn_down_exps.weight",
                                          .scales = "s"}}};
  std::vector<TensorAssembly> missing_scale(1);
  missing_scale[0] = {.name = "blk.0.ffn_down_exps.weight", .format = Split(64, 128, 2)};
  for (const auto role : {PartRole::kCodes, PartRole::kBlockScales})
    missing_scale[0].parts.push_back(
        {.part = role, .kind = PartAssemblyKind::kMatrices, .sources = {0, 1}});
  EXPECT_FALSE(RelayoutExpertTables(missing_scale, down));

  std::vector<TensorAssembly> wrong_count(1);
  wrong_count[0] = {.name = "blk.0.ffn_down_exps.weight", .format = Split(64, 128, 2)};
  for (const auto role : {PartRole::kCodes, PartRole::kBlockScales})
    wrong_count[0].parts.push_back(
        {.part = role, .kind = PartAssemblyKind::kMatrices, .sources = {0, 1}});
  wrong_count[0].parts.push_back(
      {.part = PartRole::kTensorScale, .kind = PartAssemblyKind::kMatrices, .sources = {0}});
  EXPECT_FALSE(RelayoutExpertTables(wrong_count, down));
}

TEST(ImportExpertRelayoutTest, PrestackedCopyExpertTablesRelayOutToScaleAtoms) {
  for (const auto encoding : {Encoding::kNvfp4, Encoding::kMxfp8}) {
    const TensorFormat f{.encoding = encoding,
                         .layout = Layout::kSplit,
                         .shape = {.ne = {128, 128, 2, 1}, .rank = 3}};
    Source source;
    source.Add("codes", f, PartRole::kCodes, 1);
    source.Add("scales", f, PartRole::kBlockScales, 2);
    source.checkpoint.container = "safetensors";
    source.checkpoint.files.push_back({.name = "model.safetensors", .bytes = source.file.size()});

    const TensorAssembly original{
        .name = "blk.0.ffn_down_exps.weight",
        .format = f,
        .parts = {
            {.part = PartRole::kCodes, .kind = PartAssemblyKind::kCopy, .sources = {0}},
            {.part = PartRole::kBlockScales, .kind = PartAssemblyKind::kCopy, .sources = {1}}}};
    std::vector<TensorAssembly> outputs{original};
    auto summary = RelayoutExpertTables(outputs, kMoe);
    ASSERT_TRUE(summary) << summary.error().reason;
    EXPECT_EQ(summary->tables, 1U);
    EXPECT_EQ(summary->stacked, 0U);
    ASSERT_EQ(outputs.size(), 1U);
    EXPECT_EQ(outputs[0].format.layout, Layout::kScaleAtoms);
    EXPECT_EQ(outputs[0].relayout_from, Layout::kSplit);

    std::vector<SourceDisposition> dispositions(source.checkpoint.tensors.size());
    auto cost = IndexedPartPlan::Bound(source.checkpoint, outputs);
    ASSERT_TRUE(cost);
    auto plan = IndexedPartPlan::Make(Checkpoint(source.checkpoint), outputs, dispositions, *cost);
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().reason);
    const auto published = Publish(*plan, source.file);

    std::vector<TensorAssembly> controls{original};
    auto control_cost = IndexedPartPlan::Bound(source.checkpoint, controls);
    ASSERT_TRUE(control_cost);
    auto control =
        IndexedPartPlan::Make(Checkpoint(source.checkpoint), controls, dispositions, *control_cost);
    ASSERT_TRUE(control);
    const auto split = Publish(*control, source.file);

    std::array<kernels::reference::PartView, 2> atoms_view{}, split_view{};
    std::size_t idx = 0;
    for (const auto role : {PartRole::kCodes, PartRole::kBlockScales}) {
      atoms_view[idx] = {role, published.at({0, role})};
      split_view[idx] = {role, split.at({0, role})};
      ++idx;
    }
    const auto actual = Decode(outputs[0].format, atoms_view);
    const auto expected = Decode(f, split_view);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)), 0);
  }
}

// ModelOpt's stacked input-major NVFP4 experts (Llama 4): the fused gate_up
// [E, K / 2, 2F] and down [E, F / 2, K] codes, their [E, blocks, N] scales
// and one scalar tensor scale each, read as output-major gate_up (each
// expert's gate rows, then its up rows, the source's columns in order) and
// down tables, relaid into scale atoms (gate_up stacked, as a gate and its
// up are) with their scalar broadcast per expert, decode
// (kernels/reference) to the values an explicit transposition of the source
// gives, bit for bit.
class StackedNvfp4Experts : public fixtures::ScratchTest {};

TEST_F(StackedNvfp4Experts, ReadAsRowMajorTablesDecodeToTheTransposedSourceValues) {
  constexpr std::uint64_t kE = 2, kK = 256,
                          kF = 256;  // experts, hidden, expert width (two atom bands)
  using fixtures::E;
  const std::string m = "language_model.model.layers.0.feed_forward.experts";
  std::vector<fixtures::Entry> entries{
      E(m + ".gate_up_proj", "U8", {kE, kK / 2, 2 * kF}),
      E(m + ".gate_up_proj_input_scale", "F32", {}),
      E(m + ".gate_up_proj_weight_scale", "F8_E4M3", {kE, kK / 16, 2 * kF}),
      E(m + ".gate_up_proj_weight_scale_2", "F32", {}),
      E(m + ".down_proj", "U8", {kE, kF / 2, kK}),
      E(m + ".down_proj_weight_scale", "F8_E4M3", {kE, kF / 16, kK}),
      E(m + ".down_proj_weight_scale_2", "F32", {}),
  };
  auto file = fixtures::Shard(entries);
  std::uint64_t total = 0;
  for (const auto& e : entries) total += e.bytes;
  const std::uint64_t data = file.size() - total;
  // Source arrays by entry; finite positive E4M3 scales, tensor scales of 0.5.
  std::map<std::string, std::uint64_t> at;
  std::uint64_t cursor = data;
  for (const auto& e : entries) {
    at[e.name] = cursor;
    for (std::uint64_t i = 0; i < e.bytes; ++i) {
      auto v = static_cast<std::uint8_t>((i * 131 + cursor * 7 + 5) % 251);
      if (e.dtype == "F8_E4M3") v = static_cast<std::uint8_t>(0x28 + (v % 0x30));
      if (e.name.ends_with("weight_scale_2")) v = std::array<std::uint8_t, 4>{0, 0, 0, 0x3F}[i];
      file[cursor + i] = static_cast<std::byte>(v);
    }
    cursor += e.bytes;
  }
  Write(
      dir_ / "config.json",
      R"({"model_type":"test","quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","group_size":16}})");
  Write(dir_ / "model.safetensors", file);
  auto cp = ReadSafetensors(dir_);
  ASSERT_TRUE(cp) << cp.error().ToString();

  const auto find = [&](const std::string& name) -> std::uint32_t {
    const auto found = std::ranges::find(cp->tensors, name, &Tensor::name);
    EXPECT_NE(found, cp->tensors.end()) << name;
    return static_cast<std::uint32_t>(found - cp->tensors.begin());
  };
  const std::array<std::string, 2> tables{"gate_up_proj", "down_proj"};
  std::vector<TensorAssembly> outputs;
  std::vector<ExpertTable> listed;
  for (std::uint32_t t = 0; t < 2; ++t) {
    const std::string base = m + "." + tables[t];
    const Tensor& codes = cp->tensors[find(base + ".weight")];
    ASSERT_TRUE(codes.affine_pack);
    EXPECT_EQ(codes.affine_pack->kind, AffinePackKind::kTransposePlanes);
    EXPECT_EQ(codes.affine_pack->col_begin, 0U);
    EXPECT_EQ(codes.affine_pack->cols_taken, t == 0 ? 2 * kF : kK);
    EXPECT_EQ(codes.format.shape.ne[0], t == 0 ? kK : kF);
    EXPECT_EQ(codes.format.shape.ne[1], t == 0 ? 2 * kF : kK);
    EXPECT_EQ(codes.format.shape.ne[2], kE);
    EXPECT_EQ(codes.format.stacked, 1);
    EXPECT_TRUE(codes.format.params.tensor_scale);
    TensorAssembly a{.name = "blk.0." + tables[t], .format = codes.format};
    a.parts = {{.part = PartRole::kCodes,
                .kind = PartAssemblyKind::kCopy,
                .sources = {find(base + ".weight")}},
               {.part = PartRole::kBlockScales,
                .kind = PartAssemblyKind::kCopy,
                .sources = {find(base + ".weight_scale")}},
               {.part = PartRole::kTensorScale,
                .kind = PartAssemblyKind::kCopy,
                .sources = {find(base + ".weight_scale_2")}}};
    listed.push_back({.output = t,
                      .projection = t == 0 ? ExpertProjection::kGateUp : ExpertProjection::kDown,
                      .moe = 0,
                      .name = a.name,
                      .scales = a.name + "_scale_2"});
    outputs.push_back(std::move(a));
  }
  // The reader's stacked table (renamed `<m>.gate_up_proj.weight`) is
  // declared W4A4 by its source's `gate_up_proj_input_scale` (F7c: the
  // rename once lost Llama 4's declaration); down has none.
  const auto declared = DeclaredFp4Weights(*cp);
  EXPECT_TRUE(DeclaresFp4Inputs(outputs[0], *cp, declared));
  EXPECT_FALSE(DeclaresFp4Inputs(outputs[1], *cp, declared));
  auto summary = RelayoutExpertTables(outputs, listed);
  ASSERT_TRUE(summary) << summary.error().reason;
  EXPECT_EQ(summary->tables, 2U);
  EXPECT_EQ(summary->stacked, 1U);
  EXPECT_EQ(summary->scale_vectors, 2U);
  ASSERT_EQ(outputs.size(), 4U);
  for (std::uint32_t t = 0; t < 2; ++t) {
    EXPECT_EQ(outputs[t].format.layout, Layout::kScaleAtoms);
    EXPECT_EQ(outputs[t].format.stacked, t == 0 ? 2 : 1);
    EXPECT_FALSE(outputs[t].format.params.tensor_scale);
  }
  EXPECT_EQ(outputs[2].format.shape.ne[0], kE);

  std::vector<SourceDisposition> dispositions(cp->tensors.size());
  for (std::size_t i = 0; i < dispositions.size(); ++i)  // ModelOpt's activation scale
    if (cp->tensors[i].name.ends_with("input_scale"))
      dispositions[i] = {SourceDispositionKind::kAuxiliary, 1};
  for (const auto& t : cp->tensors) EXPECT_EQ(SourcePartBytes(t), t.extent.bytes) << t.name;
  auto cost = IndexedPartPlan::Bound(*cp, outputs);
  ASSERT_TRUE(cost);
  auto plan = IndexedPartPlan::Make(Checkpoint(*cp), outputs, dispositions, *cost);
  ASSERT_TRUE(plan) << plan.error().reason;
  EXPECT_EQ(plan->route_workspace_bytes(), 0U);  // the cursors hold their own plane
  const auto published = Publish(*plan, file);

  const auto source = [&](const std::string& name) {
    return std::span<const std::byte>(file).subspan(at.at(name));
  };
  for (std::uint32_t t = 0; t < 2; ++t) {
    SCOPED_TRACE(tables[t]);
    const bool fused = t == 0;
    const std::string base = m + "." + tables[t];
    const std::uint64_t n_in = fused ? 2 * kF : kK;  // a plane's input columns
    const std::uint64_t rows = n_in;                 // the table's rows
    const std::uint64_t k = fused ? kK : kF;         // its inputs
    const std::uint64_t col0 = 0;
    const auto codes_in = source(base), scales_in = source(base + "_weight_scale");
    auto split = Split(k, rows);
    split.params.tensor_scale = false;
    for (std::uint32_t e = 0; e < kE; ++e) {
      // The explicit transposition: row n's byte j is the source's [e][j][col0 + n].
      std::vector<std::byte> codes(rows * k / 2), scales(rows * k / 16);
      for (std::uint64_t n = 0; n < rows; ++n) {
        for (std::uint64_t j = 0; j < k / 2; ++j)
          codes[n * (k / 2) + j] = codes_in[(e * (k / 2) + j) * n_in + col0 + n];
        for (std::uint64_t b = 0; b < k / 16; ++b)
          scales[n * (k / 16) + b] = scales_in[(e * (k / 16) + b) * n_in + col0 + n];
      }
      const std::array<kernels::reference::PartView, 2> expected_parts{
          {{PartRole::kCodes, codes}, {PartRole::kBlockScales, scales}}};
      auto slice = plan->outputs()[t].format;
      slice.shape.ne[2] = 1;
      slice.shape.rank = 2;
      const auto slice_parts = format::PartsOf(slice);
      ASSERT_TRUE(slice_parts);
      const auto codes_bytes = slice_parts->Find(PartRole::kCodes)->bytes;
      const auto scale_bytes = slice_parts->Find(PartRole::kBlockScales)->bytes;
      const std::array<kernels::reference::PartView, 2> relaid{
          {{PartRole::kCodes, std::span(published.at({t, PartRole::kCodes}))
                                  .subspan(static_cast<std::size_t>(e * codes_bytes),
                                           static_cast<std::size_t>(codes_bytes))},
           {PartRole::kBlockScales, std::span(published.at({t, PartRole::kBlockScales}))
                                        .subspan(static_cast<std::size_t>(e * scale_bytes),
                                                 static_cast<std::size_t>(scale_bytes))}}};
      const auto now = Decode(slice, relaid);
      const auto was = Decode(split, expected_parts);
      ASSERT_EQ(now.size(), was.size());
      EXPECT_EQ(std::memcmp(now.data(), was.data(), now.size() * sizeof(float)), 0);
    }
    // The one scalar, once per expert.
    const auto& vector = published.at({2 + t, PartRole::kData});
    ASSERT_EQ(vector.size(), 4 * kE);
    const auto scalar = source(base + "_weight_scale_2");
    for (std::uint32_t e = 0; e < kE; ++e)
      EXPECT_EQ(std::memcmp(vector.data() + (4 * e), scalar.data(), 4), 0);
  }
}

}  // namespace
// A checkpoint's declared W4A4 is per linear: a ModelOpt `<name>.weight`
// with `<name>.input_scale` beside it; another quantization, or a linear
// without one (W4A16_NVFP4), declares nothing, and a matrix of several
// sources declares only when every one does.
TEST(ImportExpertRelayoutTest, DeclaredFp4WeightsArePerLinearInputScales) {
  Checkpoint c;
  c.quantization = "modelopt MIXED_PRECISION";
  for (const char* name :
       {"a.weight", "a.weight_scale", "a.input_scale", "b.weight", "b.weight_scale", "c.weight",
        "c.input_scale", "e.gate_up_proj", "e.gate_up_proj_input_scale", "e.down_proj",
        "e.gate_up_proj.weight", "e.down_proj.weight"})
    c.tensors.push_back({.name = name});
  // A stacked expert projection declares by `<m>.<p>_input_scale`
  // (Llama 4's), both as the source names it and as the ModelOpt reader
  // renames its codes (`<m>.<p>.weight`: F7c's Scout import lost its
  // experts' declaration to that rename); `e.down_proj` has none, so a
  // mixed checkpoint's W4A16 experts stay undeclared beside W4A4 linears.
  const auto declared = DeclaredFp4Weights(c);
  EXPECT_EQ(declared, (std::set<std::string, std::less<>>{"a.weight", "c.weight", "e.gate_up_proj",
                                                          "e.gate_up_proj.weight"}));
  const auto matrix = [](std::vector<std::uint32_t> codes) {
    return TensorAssembly{.name = "m",
                          .parts = {{.part = PartRole::kCodes, .sources = std::move(codes)},
                                    {.part = PartRole::kBlockScales, .sources = {1}}}};
  };
  EXPECT_TRUE(DeclaresFp4Inputs(matrix({0}), c, declared));
  EXPECT_FALSE(DeclaresFp4Inputs(matrix({3}), c, declared));
  EXPECT_TRUE(DeclaresFp4Inputs(matrix({0, 5}), c, declared));
  EXPECT_FALSE(DeclaresFp4Inputs(matrix({0, 3}), c, declared));
  EXPECT_FALSE(DeclaresFp4Inputs(matrix({}), c, declared));
  EXPECT_FALSE(DeclaresFp4Inputs(matrix({99}), c, declared));
  EXPECT_TRUE(DeclaresFp4Inputs(matrix({7}), c, declared));
  EXPECT_FALSE(DeclaresFp4Inputs(matrix({9}), c, declared));
  EXPECT_TRUE(DeclaresFp4Inputs(matrix({10}), c, declared));
  EXPECT_FALSE(DeclaresFp4Inputs(matrix({11}), c, declared));
  c.quantization = "modelopt NVFP4";
  EXPECT_EQ(DeclaredFp4Weights(c), declared);
  c.quantization = "compressed-tensors nvfp4-pack-quantized";
  EXPECT_EQ(DeclaredFp4Weights(c), declared);
  c.quantization = "compressed-tensors mixed-precision";
  EXPECT_EQ(DeclaredFp4Weights(c), declared);
  Checkpoint ct;
  ct.quantization = "compressed-tensors nvfp4-pack-quantized";
  for (const char* name :
       {"a.weight", "a.weight_scale", "a.input_global_scale", "b.weight", "b.weight_scale"})
    ct.tensors.push_back({.name = name});
  EXPECT_EQ(DeclaredFp4Weights(ct), (std::set<std::string, std::less<>>{"a.weight"}));
  c.quantization = "modelopt W4A16_NVFP4";
  EXPECT_TRUE(DeclaredFp4Weights(c).empty());
  c.quantization = "compressed-tensors w4a16-pack-quantized";
  EXPECT_TRUE(DeclaredFp4Weights(c).empty());
}

TEST(ImportExpertRelayoutTest, Mxfp8PreStackedGateUpRelaysOutToScaleAtoms) {
  format::TensorFormat f{};
  f.encoding = Encoding::kMxfp8;
  f.layout = Layout::kSplit;
  f.shape = {.ne = {2304, 2304, 8, 1}, .rank = 3};
  f.stacked = 1;
  TensorAssembly w13{.name = "layers.20.mlp.experts.w13.weight", .format = f};
  w13.parts = {{.part = PartRole::kCodes, .kind = PartAssemblyKind::kCopy, .sources = {0}},
               {.part = PartRole::kBlockScales, .kind = PartAssemblyKind::kCopy, .sources = {1}}};
  format::TensorFormat f_down = f;
  f_down.shape = {.ne = {1152, 2304, 8, 1}, .rank = 3};
  TensorAssembly w2{.name = "layers.20.mlp.experts.w2.weight", .format = f_down};
  w2.parts = {{.part = PartRole::kCodes, .kind = PartAssemblyKind::kCopy, .sources = {2}},
              {.part = PartRole::kBlockScales, .kind = PartAssemblyKind::kCopy, .sources = {3}}};
  std::vector<TensorAssembly> outputs{std::move(w13), std::move(w2)};
  const std::array<ExpertTable, 2> listed{{
      {.output = 0,
       .projection = ExpertProjection::kGateUp,
       .moe = 20,
       .name = "layers.20.mlp.experts.w13.weight",
       .scales = "layers.20.mlp.experts.w13.weight_scale_2"},
      {.output = 1,
       .projection = ExpertProjection::kDown,
       .moe = 20,
       .name = "layers.20.mlp.experts.w2.weight",
       .scales = "layers.20.mlp.experts.w2.weight_scale_2"},
  }};
  auto summary = RelayoutExpertTables(outputs, listed);
  ASSERT_TRUE(summary) << summary.error().reason;
  EXPECT_EQ(summary->tables, 2U);
  EXPECT_EQ(summary->stacked, 1U);
  EXPECT_EQ(summary->scale_vectors, 0U);
  ASSERT_EQ(outputs.size(), 2U);
  EXPECT_EQ(outputs[0].format.layout, Layout::kScaleAtoms);
  EXPECT_EQ(outputs[0].format.stacked, 2U);
  EXPECT_EQ(outputs[1].format.layout, Layout::kScaleAtoms);
  EXPECT_EQ(outputs[1].format.stacked, 1U);
}

}  // namespace llmp::import
