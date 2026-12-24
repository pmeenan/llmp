// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <utility>
#include <variant>

#include "artifact/external_table.h"
#include "artifact/identity.h"
#include "artifact/verify.h"
#include "artifact_writer.h"
#include "base/check.h"
#include "base/json.h"
#include "base/sha256.h"
#include "cli/cli.h"
#include "components/step.h"
#include "dsv4_gguf_normalization_fixture.h"
#include "engine/band_page.h"
#include "engine/paged_node.h"
#include "engine/paged_weights.h"
#include "expected_error.h"
#include "format/tensor_format.h"
#include "image_family.h"
#include "image_recipes.h"
#include "import/archive_input.h"
#include "import/image_pipeline.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/readers/gguf.h"
#include "import/readers/safetensors.h"
#include "import/reseal.h"
#include "import/sampling_defaults.h"
#include "import/source_mapping.h"
#include "import/stream.h"
#include "import/writer.h"
#include "import_fixtures.h"
#include "part_publication_fixture.h"
#include "planner/cell_placement.h"
#include "planner/partition.h"
#include "qwen2_exl3_normalization_fixture.h"
#include "qwen2_gguf_normalization_fixture.h"
#include "qwen38_gguf_normalization_fixture.h"
#include "runtime/cell_activation.h"
#include "runtime/component_admission.h"
#include "runtime/model_settings.h"
#include "spec/stage_recipe.h"
#include "spec/stored.h"

namespace llmp::import {
namespace {
using format::Encoding;
constexpr NormalizationLimits kFunded{std::uint64_t{2} << 30U, std::uint64_t{1} << 45U};
void Ordered(Checkpoint& s) { std::ranges::sort(s.metadata, {}, &MetaEntry::key); }
void Value(Checkpoint& s, std::string key, MetaValue value) {
  const auto old = std::ranges::find(s.metadata, key, &MetaEntry::key);
  if (old == s.metadata.end())
    s.metadata.push_back({std::move(key), std::move(value)});
  else
    old->value = std::move(value);
  Ordered(s);
}
void AddTensor(Checkpoint& s, std::string name, std::initializer_list<std::uint64_t> ne,
               Encoding encoding = Encoding::kF32) {
  const auto shape = format::ShapeOf(std::span(ne.begin(), ne.size()));
  base::Check(shape.has_value(), "test shape");
  const auto& info = format::Info(encoding);
  format::TensorFormat f{
      .encoding = encoding,
      .layout = info.quantized ? format::Layout::kGgmlBlocks : format::Layout::kDense,
      .shape = *shape};
  const auto parts = format::PartsOf(f);
  base::Check(parts.has_value(), "test format");
  const auto offset = (s.files[0].bytes + 31) / 32 * 32;
  s.tensors.push_back({.name = std::move(name),
                       .format = f,
                       .extent = {.offset = offset, .bytes = (*parts)[0].bytes},
                       .dtype = info.name,
                       .dims = std::vector<std::uint64_t>(ne)});
  s.files[0].bytes = offset + (*parts)[0].bytes;
}
Checkpoint Tiny(bool gemma3 = false, bool untied = false) {
  const std::string arch = gemma3 ? "gemma3" : "gemma2";
  Checkpoint s{
      .container = "gguf", .architecture = arch, .files = {{.name = "memory", .bytes = 0}}};
  Value(s, "general.architecture", arch);
  for (const auto& [key, value] :
       std::array<std::pair<std::string_view, std::int64_t>, 10>{{{"block_count", 2},
                                                                  {"context_length", 128},
                                                                  {"embedding_length", 8},
                                                                  {"feed_forward_length", 16},
                                                                  {"attention.head_count", 2},
                                                                  {"attention.head_count_kv", 1},
                                                                  {"attention.key_length", 4},
                                                                  {"attention.value_length", 4},
                                                                  {"attention.sliding_window", 64},
                                                                  {"rope.dimension_count", 4}}})
    Value(s, arch + "." + std::string(key), value);
  Value(s, arch + ".attention.layer_norm_rms_epsilon", 1e-6);
  if (!gemma3) {
    Value(s, arch + ".attn_logit_softcapping", 50.0);
    Value(s, arch + ".final_logit_softcapping", 30.0);
  }
  AddTensor(s, "token_embd.weight", {8, 10});
  AddTensor(s, "output_norm.weight", {8});
  if (untied) AddTensor(s, "output.weight", {8, 10});
  for (int layer = 0; layer < 2; ++layer) {
    const auto name = [&](std::string_view key) {
      return std::format("blk.{}.{}.weight", layer, key);
    };
    for (const auto key : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
      AddTensor(s, name(key), {8});
    AddTensor(s, name("attn_q"), {8, 8});
    AddTensor(s, name("attn_k"), {8, 4});
    AddTensor(s, name("attn_v"), {8, 4});
    AddTensor(s, name("attn_output"), {8, 8});
    AddTensor(s, name("ffn_gate"), {8, 16});
    AddTensor(s, name("ffn_up"), {8, 16});
    AddTensor(s, name("ffn_down"), {16, 8});
    if (gemma3) {
      AddTensor(s, name("attn_q_norm"), {4});
      AddTensor(s, name("attn_k_norm"), {4});
    }
  }
  return s;
}

Checkpoint TinyGemma4(bool moe) {
  Checkpoint s{
      .container = "gguf", .architecture = "gemma4", .files = {{.name = "memory", .bytes = 0}}};
  Value(s, "general.architecture", std::string("gemma4"));
  for (const auto& [key, value] :
       std::array<std::pair<std::string_view, std::int64_t>, 13>{{{"block_count", 6},
                                                                  {"context_length", 128},
                                                                  {"embedding_length", 8},
                                                                  {"feed_forward_length", 16},
                                                                  {"attention.head_count", 2},
                                                                  {"attention.head_count_kv", 1},
                                                                  {"attention.key_length", 4},
                                                                  {"attention.value_length", 4},
                                                                  {"attention.key_length_swa", 4},
                                                                  {"attention.value_length_swa", 4},
                                                                  {"attention.sliding_window", 64},
                                                                  {"rope.dimension_count", 4},
                                                                  {"rope.dimension_count_swa", 4}}})
    Value(s, "gemma4." + std::string(key), value);
  Value(s, "gemma4.attention.layer_norm_rms_epsilon", 1e-6);
  Value(s, "gemma4.rope.freq_base", 1000000.0);
  Value(s, "gemma4.rope.freq_base_swa", 10000.0);
  Value(s, "gemma4.attention.sliding_window_pattern", std::vector<std::int64_t>{1, 1, 1, 1, 1, 0});
  Value(s, "gemma4.attention.head_count_kv", std::vector<std::int64_t>(6, 1));
  if (moe) {
    Value(s, "gemma4.expert_count", std::int64_t{4});
    Value(s, "gemma4.expert_used_count", std::int64_t{2});
    Value(s, "gemma4.expert_feed_forward_length", std::int64_t{8});
  }
  AddTensor(s, "token_embd.weight", {8, 10});
  AddTensor(s, "output_norm.weight", {8});
  AddTensor(s, "rope_freqs.weight", {2});
  for (int layer = 0; layer < 6; ++layer) {
    const auto name = [&](std::string_view key) { return std::format("blk.{}.{}", layer, key); };
    for (const auto key : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight",
                           "post_ffw_norm.weight"})
      AddTensor(s, name(key), {8});
    for (const auto key : {"attn_q_norm.weight", "attn_k_norm.weight"})
      AddTensor(s, name(key), {4});
    AddTensor(s, name("attn_q.weight"), {8, 8});
    AddTensor(s, name("attn_k.weight"), {8, 4});
    if (layer != 5) AddTensor(s, name("attn_v.weight"), {8, 4});
    AddTensor(s, name("attn_output.weight"), {8, 8});
    AddTensor(s, name("ffn_gate.weight"), {8, 16});
    AddTensor(s, name("ffn_up.weight"), {8, 16});
    AddTensor(s, name("ffn_down.weight"), {16, 8});
    AddTensor(s, name("layer_output_scale.weight"), {1});
    if (moe) {
      for (const auto key : {"post_ffw_norm_1.weight", "pre_ffw_norm_2.weight",
                             "post_ffw_norm_2.weight", "ffn_gate_inp.scale"})
        AddTensor(s, name(key), {8});
      AddTensor(s, name("ffn_gate_inp.weight"), {8, 4});
      AddTensor(s, name("ffn_gate_up_exps.weight"), {8, 16, 4});
      s.tensors.back().experts = true;
      AddTensor(s, name("ffn_down_exps.weight"), {8, 8, 4});
      s.tensors.back().experts = true;
      AddTensor(s, name("ffn_down_exps.scale"), {4});
    }
  }
  return s;
}

// A real, bounded GGUF serialization for the copy-byte test, not a model
// payload. Selected lists use GGUF integer arrays; every tensor is F32.
std::vector<std::byte> Gguf(const Checkpoint& s) {
  std::vector<std::byte> file;
  const auto add = [&](std::uint64_t n, std::size_t bytes) { fixtures::Append(file, n, bytes); };
  const auto string = [&](std::string_view text) {
    add(text.size(), 8);
    fixtures::AppendText(file, text);
  };
  add(0x46554747, 4);
  add(3, 4);
  add(s.tensors.size(), 8);
  add(s.metadata.size(), 8);
  for (const auto& e : s.metadata) {
    string(e.key);
    if (const auto* integer = std::get_if<std::int64_t>(&e.value)) {
      add(11, 4);
      add(std::bit_cast<std::uint64_t>(*integer), 8);
    } else if (const auto* real = std::get_if<double>(&e.value)) {
      add(12, 4);
      add(std::bit_cast<std::uint64_t>(*real), 8);
    } else if (const auto* list = std::get_if<std::vector<std::int64_t>>(&e.value)) {
      add(9, 4);
      add(11, 4);
      add(list->size(), 8);
      for (const auto item : *list) add(std::bit_cast<std::uint64_t>(item), 8);
    } else {
      add(8, 4);
      string(std::get<std::string>(e.value));
    }
  }
  for (const auto& t : s.tensors) {
    string(t.name);
    add(t.dims.size(), 4);
    for (auto d : t.dims) add(d, 8);
    add(format::Info(t.format.encoding).ggml->type, 4);
    add(t.extent.offset, 8);
  }
  file.resize((file.size() + 31) / 32 * 32);
  const auto begin = file.size();
  base::Check(s.files[0].bytes < (64U << 20U), "test payload ceiling");
  file.resize(begin + static_cast<std::size_t>(s.files[0].bytes));
  for (std::size_t i = begin; i < file.size(); ++i) file[i] = static_cast<std::byte>(i % 251);
  return file;
}

// Nothing published in `store`: the import took its lock before planning,
// so the store may hold its staging directory with the lock alone.
bool NothingPublished(const std::filesystem::path& store) {
  std::error_code error;
  if (!std::filesystem::exists(store, error)) return true;
  for (const auto& entry : std::filesystem::directory_iterator(store, error))
    if (entry.path().filename() != ".staging") return false;
  for (const auto& entry : std::filesystem::directory_iterator(store / ".staging", error))
    if (entry.path().filename() != "native-import.lock") return false;
  return !error;
}

class ImportWriterTest : public fixtures::ScratchTest {
 protected:
  std::expected<NormalizedPlan, Error> Plan(bool moe = false) {
    Write(dir_ / "source/model.gguf", Gguf(moe ? TinyGemma4(true) : Tiny()));
    auto input = ReadGguf(dir_ / "source/model.gguf");
    if (!input) return std::unexpected(input.error());
    return Normalize(std::move(*input), kFunded);
  }
  WriteOptions Options(std::string_view store = "store") {
    return {.store = dir_ / store, .build = "test", .metadata_bytes = std::uint64_t{1} << 30U};
  }
  // Normalizes `input` within its own bound into `plan`; its placement,
  // funded with 2 GiB of metadata, is `want` (but for the metadata bytes),
  // and one byte less refuses both the inspection and the write, before
  // the store `name` exists.
  template <typename Input>
  void ExpectPlacementFundedBeforeEffects(Input input,
                                          const publication_detail::PlacementSummary& want,
                                          std::string_view name,
                                          std::optional<NormalizedPlan>& plan) {
    auto cost = NormalizationBound(input);
    ASSERT_TRUE(cost) << test_support::Failed(cost, &Error::ToString).value_or("");
    auto normalized = Normalize(std::move(input), {cost->metadata_bytes, cost->work_units});
    ASSERT_TRUE(normalized) << test_support::Failed(normalized, &Error::ToString).value_or("");
    plan.emplace(std::move(*normalized));
    const auto layout = publication_detail::InspectPlacement(*plan, std::uint64_t{2} << 30U);
    ASSERT_TRUE(layout) << test_support::Failed(layout, &Error::ToString).value_or("");
    EXPECT_EQ(layout->copies, want.copies);
    EXPECT_EQ(layout->destinations, want.destinations);
    EXPECT_EQ(layout->tables, want.tables);
    EXPECT_EQ(layout->row_tables, want.row_tables);
    EXPECT_EQ(layout->globals, want.globals);
    EXPECT_EQ(layout->layers, want.layers);
    EXPECT_EQ(layout->heads, want.heads);
    EXPECT_EQ(layout->expert_groups, want.expert_groups);
    EXPECT_FALSE(publication_detail::InspectPlacement(*plan, layout->metadata_bytes - 1));
    const auto destination = dir_ / name;
    EXPECT_FALSE(WriteArtifact(
        *plan,
        {.store = destination, .build = "test", .metadata_bytes = layout->metadata_bytes - 1}));
    EXPECT_FALSE(std::filesystem::exists(destination));
  }
};
TEST_F(ImportWriterTest, MoEWithUnequalExternalEngramHeads) {
  auto base = Plan(true);
  ASSERT_TRUE(base);
  Checkpoint checkpoint{
      .container = "safetensors",
      .architecture = "gemma4",
      .files = {
          {.name = "model.safetensors"},
          {.name = "table.safetensors", .path = dir_ / "table.safetensors", .external = true}}};
  ComponentPlan plan{
      .checkpoint = checkpoint, .canonical = base->canonical(), .spec = base->spec()};
  auto& stage = plan.spec.stages.front();
  using V = std::vector<std::int64_t>;
  stage.side.push_back(
      {.name = "hash",
       .source = {.kind = "side.ngram",
                  .params = {{"eos", std::int64_t{0}},
                             {"heads_per_ngram", std::int64_t{2}},
                             {"multipliers", V{1, 3}},
                             {"ngram", std::int64_t{2}},
                             {"offsets", V{0, 3}},
                             {"row", std::int64_t{32}},
                             {"vocab", V{3, 5}}},
                  .weights = {{"table", "table.weight", format::PartRole::kCodes},
                              {"table", "table.scale", format::PartRole::kBlockScales}}},
       .layers = {0}});
  stage.layers[0].components.push_back(
      {.kind = "residual.engram",
       .params = {{"eps", 1e-6}, {"input", std::string("hash")}, {"input_width", std::int64_t{64}}},
       .weights = {{"k_weight", "hash.k"}, {"q_weight", "hash.q"}, {"wkv", "hash.wkv"}}});
  auto& tensors = plan.canonical.tensors;
  for (auto name : {"hash.k", "hash.q"})
    tensors.push_back({.name = name, .format = {.shape = {.ne = {8, 1, 1, 1}, .rank = 2}}});
  tensors.push_back({.name = "hash.wkv", .format = {.shape = {.ne = {64, 16, 1, 1}, .rank = 2}}});
  format::TensorFormat table{.encoding = Encoding::kMxfp8,
                             .layout = format::Layout::kSplit,
                             .shape = {.ne = {32, 8, 1, 1}, .rank = 2}};
  tensors.push_back({"table.weight", table, format::PartRole::kCodes});
  tensors.push_back({"table.scale", table, format::PartRole::kBlockScales});
  auto valid = components::ValidateSpec(plan.spec, tensors, components::ValidationPurpose::kImport);
  ASSERT_TRUE(valid) << valid.error();
  for (auto& t : tensors) {
    bool ext = t.name.starts_with("table.");
    auto& file = checkpoint.files[ext ? 1 : 0];
    auto size = format::PartsOf(t.format)->Find(t.part)->bytes;
    Extent extent{ext ? 1U : 0U, file.bytes, size};
    file.bytes += size;
    file.embedded_bytes.resize(file.bytes, std::byte{1});
    plan.routes.push_back({static_cast<std::uint32_t>(checkpoint.tensors.size()), extent});
    checkpoint.tensors.push_back(
        {.name = t.name,
         .format = t.format,
         .part = t.part,
         .experts = t.experts,
         .extent = extent,
         .dtype = t.part == format::PartRole::kCodes ? "F8_E4M3" : "F8_E8M0",
         .dims = {8, size / 8},
         .external_row_table = ext});
  }
  for (auto& file : checkpoint.files) {
    file.parsed = {.bytes = file.bytes,
                   .sha256 = base::Sha256().Update(file.embedded_bytes).Finish()};
    file.expected_sha256 = file.parsed.sha256;
    if (file.external) {
      Write(file.path, file.embedded_bytes);
      file.embedded_bytes.clear();
    }
  }
  planner::Topology topology{.devices = {{0, UINT64_MAX}, {1, UINT64_MAX}},
                             .links = {{0, 1, 25e9, 2e-6}}};
  auto options = Options();
  {
    auto whole = WriteArtifact(plan, options);
    ASSERT_TRUE(whole) << whole.error().ToString();
    auto opened = artifact::Artifact::Open(whole->path);
    ASSERT_TRUE(opened) << opened.error().ToString();
    ASSERT_EQ(opened->external_tables().size(), 1U);
    const auto& ref = opened->external_tables().front();
    ASSERT_EQ(ref.segments.size(), 2U);
    EXPECT_EQ(ref.file_sha256, checkpoint.files[1].parsed.sha256);
    EXPECT_EQ(ref.segments[1].first_row, 3U);
    EXPECT_EQ(ref.segments[1].offsets, (std::vector<std::uint64_t>{0, 5}));
    EXPECT_EQ(ref.rows, 8U);
    auto model = planner::CellModelOf(*opened, plan.spec, 0, tensors);
    ASSERT_TRUE(model);
    auto tp = planner::ResolvePlacement(*model, topology, {.mode = "tp2"}, opened->index_digest());
    ASSERT_TRUE(tp) << tp.error();
    for (unsigned rank = 0; rank < 2; ++rank) {
      auto view = planner::ActivateCells(whole->path, *opened, *model, *tp, rank);
      ASSERT_TRUE(view) << view.error();
      const auto& local = view->external_tables().front();
      ASSERT_EQ(local.segments.size(), 1U);
      const auto& segment = ref.segments[rank];
      EXPECT_EQ(local.segments.front(), segment);
      EXPECT_EQ(local.rows, segment.valid_rows);
      EXPECT_EQ(local.row_data_offset,
                ref.row_data_offset + segment.first_row * ref.data_row_bytes);
      EXPECT_EQ(local.scale_offset, ref.scale_offset + segment.first_row * ref.scale_row_bytes);
    }
  }
  options.topology = &topology;
  std::vector<WriteResult> results;
  options.results = &results;
  // Both rank tables have been published by the first grant request.
  const auto tables = options.store / artifact::kSharedTablesDir;
  bool requested = false;
  options.publish_grant = [&](auto, auto) -> std::expected<void, Error> {
    requested = true;
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(tables),
                            std::filesystem::directory_iterator{}),
              2);
    return std::unexpected(Error{.rule = Rule::kIo, .reason = "deny publication"});
  };
  EXPECT_FALSE(WriteArtifact(plan, options));
  ASSERT_TRUE(requested);
  EXPECT_TRUE(std::filesystem::is_empty(tables));
  // When rank zero publishes first, its table survives both the failure
  // on rank one and another failed attempt that reuses rank zero.
  options.publish_grant = [&](auto, auto) -> std::expected<void, Error> {
    if (results.empty()) return {};
    return std::unexpected(Error{.rule = Rule::kIo, .reason = "deny rank one"});
  };
  for (int attempt = 0; attempt < 2; ++attempt) {
    EXPECT_FALSE(WriteArtifact(plan, options));
    ASSERT_EQ(results.size(), 1U);
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(tables),
                            std::filesystem::directory_iterator{}),
              1);
    std::vector roots{options.store};
    EXPECT_TRUE(
        artifact::VerifyArtifactDeep(results.front().path, {.external_table_roots = roots}));
    results.clear();
  }
  options.publish_grant = {};
  auto result = WriteArtifact(plan, options);
  ASSERT_TRUE(result) << result.error().ToString();
  ASSERT_EQ(results.size(), 2U);
  for (std::size_t rank = 0; rank < 2; ++rank) {
    auto opened = artifact::Artifact::Open(results[rank].path);
    ASSERT_TRUE(opened) << opened.error().ToString();
    ASSERT_EQ(opened->external_tables().size(), 1U);
    auto& ref = opened->external_tables().front();
    ASSERT_EQ(ref.segments.size(), 1U);
    EXPECT_EQ(ref.segments.front().sha256, ref.file_sha256);
    EXPECT_EQ(ref.segments.front().head_count, 1U);
    EXPECT_EQ(ref.segments.front().first_head, rank);
    EXPECT_EQ(ref.segments.front().first_row, rank * 3);
    EXPECT_EQ(ref.rows, 5U);
    EXPECT_EQ(ref.segments.front().valid_rows, rank ? 5U : 3U);
    EXPECT_EQ(ref.segments.front().offsets, (std::vector<std::uint64_t>{0, rank ? 5U : 3U}));
    std::vector roots{options.store};
    auto verified =
        artifact::VerifyArtifactDeep(results[rank].path, {.external_table_roots = roots});
    ASSERT_TRUE(verified) << verified.error().ToString();
  }
}
TEST(BandPageTest, UnalignedFullPageFitsBoundedLandingSlots) {
  constexpr auto page = artifact::kChunkBytes;
  const artifact::BandRun run{256, 0, page, page, 0, page};
  engine::BandPage band;
  band.Append(std::span(&run, 1), 0, 0);
  ASSERT_EQ(band.reads.size(), 2U);
  std::uint64_t copied = 0;
  for (const auto& read : band.reads) {
    EXPECT_LE(read.read.length, page);
    EXPECT_EQ(read.pieces[0].destination, copied);
    EXPECT_EQ(read.read.offset + read.pieces[0].slot_offset, 256 + copied);
    copied += read.pieces[0].length.value();
  }
  EXPECT_EQ(copied, page);
}
TEST_F(ImportWriterTest, WholeCellsPreserveCanonicalProjectionFormats) {
  auto plan = Plan(true);
  ASSERT_TRUE(plan);
  auto result = WriteArtifact(*plan, Options());
  ASSERT_TRUE(result) << result.error().ToString();
  auto whole = artifact::Artifact::Open(result->path);
  ASSERT_TRUE(whole);
  auto source = spec::SourceOf(*whole);
  ASSERT_TRUE(source);
  // Gate and up share an encoded matrix. The TP cut has two logical
  // projections, but opening the whole artifact must undo that cut.
  const auto& canonical = plan->canonical().tensors;
  for (const auto& tensor : source->tensors) {
    auto it = std::ranges::find(canonical, tensor.name, &spec::SourceTensor::name);
    ASSERT_NE(it, canonical.end());
    EXPECT_EQ(tensor.format, it->format) << tensor.name;
  }
}

TEST_F(ImportWriterTest, MixedReadersActivateBothWeightBands) {
  auto plan = Plan(true);
  ASSERT_TRUE(plan);
  auto whole = WriteArtifact(*plan, Options());
  ASSERT_TRUE(whole);
  auto original = artifact::Artifact::Open(whole->path);
  ASSERT_TRUE(original);
  auto model = planner::ModelOf(plan->spec(), 0, plan->canonical().tensors);
  ASSERT_TRUE(model);
  planner::Topology topology{.devices = {{0, UINT64_MAX}, {1, UINT64_MAX}},
                             .links = {{0, 1, 25e9, 2e-6}}};
  auto tp = planner::ResolvePlacement(*model, topology, {.mode = "tp2"}, original->index_digest());
  ASSERT_TRUE(tp);
  auto cuts = planner::LocalSlices(*model, *tp, 0);
  ASSERT_TRUE(cuts);
  // Tie a second layer's dense projection to its split counterpart.
  const auto& first = model->instances.layers.front();
  const auto split = std::ranges::find_if(first, [&](const auto& in) {
    return std::ranges::any_of(in.ref->weights, [&](const auto& w) {
      auto id = original->FindResource(w.tensor);
      if (!id || !cuts->contains(w.tensor)) return false;
      auto group = original->resources()[*id].group;
      return original->cells()[original->groups()[group].shard].band.has_value();
    });
  });
  ASSERT_NE(split, first.end());
  const auto index = static_cast<std::size_t>(split - first.begin());
  auto& reader = model->instances.layers.at(1).at(index);
  ASSERT_EQ(reader.def, split->def);
  reader.ref = split->ref;
  auto& placement = tp->per_layer.at(1).at(index);
  ASSERT_EQ(placement.component, reader.index);
  placement.option = planner::kWhole;
  placement.split = components::SplitKind::kNone;
  for (unsigned rank = 0; rank < 2; ++rank) {
    auto view = planner::ActivateCells(whole->path, *original, *model, *tp, rank);
    ASSERT_TRUE(view) << view.error();
    unsigned checked = 0;
    for (const auto& w : split->ref->weights) {
      auto full = original->FindResource(w.tensor);
      if (!full || !cuts->contains(w.tensor)) continue;
      auto id = view->FindResource(w.tensor);
      ASSERT_TRUE(id);
      const auto& loaded = view->resources()[*id];
      EXPECT_FALSE(loaded.slice);
      EXPECT_EQ(loaded.bytes, original->resources()[*full].bytes);
      ++checked;
    }
    EXPECT_GT(checked, 0U);
  }
}

TEST_F(ImportWriterTest, CellsPruneAndDirectPublicationAgree) {
  auto plan = Plan(true);
  ASSERT_TRUE(plan);
  auto whole = WriteArtifact(*plan, Options("flex"));
  ASSERT_TRUE(whole) << whole.error().ToString();
  auto original = artifact::Artifact::Open(whole->path);
  ASSERT_TRUE(original);
  ASSERT_FALSE(original->cells().empty());
  ASSERT_TRUE(
      std::ranges::any_of(original->cells(), [](const auto& cell) { return cell.band == 1; }));
  planner::Topology topology{.devices = {{0, UINT64_MAX}, {1, UINT64_MAX}},
                             .links = {{1, 0, 25e9, 2e-6}}};
  auto options = Options("direct");
  options.topology = &topology;
  options.placement = "ep2";
  options.rank = 1;
  auto direct = WriteArtifact(*plan, options);
  ASSERT_TRUE(direct) << direct.error().ToString();
  options.store = dir_ / "offline";
  auto offline = PruneArtifact(whole->path, options);
  ASSERT_TRUE(offline) << offline.error().ToString();
  EXPECT_EQ(offline->content, direct->content);
  auto pruned = artifact::Artifact::Open(offline->path);
  ASSERT_TRUE(pruned) << pruned.error().ToString();
  EXPECT_EQ(original->index_digest(), pruned->index_digest());
  ASSERT_TRUE(pruned->RequireCells(pruned->coverage()));
  auto missing = pruned->RequireCells(original->coverage());
  ASSERT_FALSE(missing);
  auto absent = pruned->coverage().find('0');
  EXPECT_TRUE(missing.error().contains(pruned->cells()[absent].Name()));
  EXPECT_TRUE(missing.error().contains(pruned->shards()[absent].path));
  for (std::size_t i = 0; i < pruned->cells().size(); ++i) {
    const auto& path = pruned->shards()[i].path;
    EXPECT_EQ(std::filesystem::exists(offline->path / path), pruned->Covered(i));
    EXPECT_EQ(std::filesystem::exists(direct->path / path), pruned->Covered(i));
  }
  auto model = planner::ModelOf(plan->spec(), 0, plan->canonical().tensors);
  ASSERT_TRUE(model);
  auto assignment =
      planner::ResolvePlacement(*model, topology, {.mode = "ep2"}, original->index_digest());
  ASSERT_TRUE(assignment);
  auto local = planner::ActivateCells(offline->path, *pruned, *model, *assignment, 1);
  ASSERT_TRUE(local) << local.error();
  auto wrong = planner::ActivateCells(offline->path, *pruned, *model, *assignment, 0);
  ASSERT_FALSE(wrong);
  EXPECT_TRUE(wrong.error().contains("missing cell"));
  auto tp = planner::ResolvePlacement(*model, topology, {.mode = "tp2"}, original->index_digest());
  ASSERT_TRUE(tp);
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    auto view = planner::ActivateCells(whole->path, *original, *model, *tp, rank);
    ASSERT_TRUE(view) << view.error();
    auto global = spec::BindingSourceOf(*view);
    ASSERT_TRUE(global) << global.error();
    for (const auto& tensor : global->tensors) {
      const auto& canonical = plan->canonical().tensors;
      auto it = std::ranges::find(canonical, tensor.name, &spec::SourceTensor::name);
      ASSERT_NE(it, canonical.end());
      EXPECT_EQ(tensor.format, it->format) << tensor.name;
    }
    for (const auto& cell : view->cells())
      if (cell.band) EXPECT_EQ(view->Selected(cell.shards.front()), *cell.band == rank);
  }
  auto reversed = *assignment;
  std::ranges::reverse(reversed.stages.front());
  for (auto& layer : reversed.per_layer)
    for (auto& component : layer) std::ranges::reverse(component.devices);
  for (unsigned rank = 0; rank < 2; ++rank) {
    auto ep = planner::ActivateCells(whole->path, *original, *model, reversed, rank);
    ASSERT_TRUE(ep) << ep.error();
    for (const auto& a : ep->expert_arrays()) EXPECT_EQ(a.first_expert, rank * a.count);
  }
  auto replicated = *tp;
  for (auto& layer : replicated.per_layer)
    for (auto& component : layer) {
      component.option = planner::kWhole;
      component.split = components::SplitKind::kNone;
    }
  auto full = planner::ActivateCells(whole->path, *original, *model, replicated, 1);
  ASSERT_TRUE(full) << full.error();
  for (const auto& cell : full->cells())
    if (cell.expert_half) EXPECT_TRUE(full->Selected(cell.shards.front()));
  for (const std::string mode : {"tp2", "pp2", "hybrid"}) {
    SCOPED_TRACE(mode);
    auto resolved =
        planner::ResolvePlacement(*model, topology, {.mode = mode}, original->index_digest());
    ASSERT_TRUE(resolved) << resolved.error();
    options.placement = mode;
    options.store = dir_ / mode;
    options.rank.reset();
    std::vector<WriteResult> results;
    options.results = &results;
    auto subset = WriteArtifact(*plan, options);
    ASSERT_TRUE(subset) << subset.error().ToString();
    ASSERT_EQ(results.size(), 2U);
    std::vector<artifact::ArtifactPartition> activated;
    for (std::uint32_t rank = 0; rank < 2; ++rank) {
      auto installed = artifact::Artifact::Open(results[rank].path);
      ASSERT_TRUE(installed) << installed.error().ToString();
      EXPECT_EQ(installed->index_digest(), original->index_digest());
      auto view = planner::ActivateCells(results[rank].path, *installed, *model, *resolved, rank);
      ASSERT_TRUE(view) << view.error();
      ASSERT_TRUE(view->partition());
      activated.push_back(*view->partition());
      for (const auto& a : view->expert_arrays()) {
        if (!view->Selected(view->groups()[a.first_group].shard)) continue;
        if (mode == "tp2") {
          ASSERT_TRUE(a.slice);
          EXPECT_EQ(a.slice->band, rank);
          EXPECT_TRUE(view->BandRuns(a.first_group).empty());
        } else if (mode == "pp2") {
          EXPECT_FALSE(a.slice);
          EXPECT_FALSE(view->BandRuns(a.first_group).empty());
        }
      }
    }
    EXPECT_TRUE(artifact::CheckPairAgreement(activated[0], activated[1]));
    auto changed = original->index_digest();
    changed[0] ^= 1;
    auto mismatch = planner::ResolvePlacement(*model, topology, {.mode = mode}, changed);
    ASSERT_TRUE(mismatch);
    activated[1].assignment_sha256 = base::ToHex(*mismatch->placement_sha256);
    EXPECT_FALSE(artifact::CheckPairAgreement(activated[0], activated[1]));
  }
  auto verified = artifact::VerifyArtifactDeep(offline->path);
  ASSERT_TRUE(verified) << verified.error().ToString();
}
TEST_F(ImportWriterTest, RankArtifactsAreIndependentlyVerifiable) {
  auto plan = Plan(true);
  ASSERT_TRUE(plan);
  auto whole = WriteArtifact(*plan, Options("base"));
  ASSERT_TRUE(whole) << whole.error().ToString();
  auto source = (dir_ / "source/model.gguf").string(), store = (dir_ / "store").string();
  std::array<std::string_view, 8> args{"import", source, "--store", store,
                                       "--tp",   "2",    "--rank",  "all"};
  ASSERT_EQ(cli::Run(args, stdout, stderr), cli::kExitOk);
  std::vector<artifact::ArtifactPartition> parts;
  std::set<std::string> ids, contents;
  std::size_t slices = 0;
  for (auto& entry : std::filesystem::directory_iterator(store)) {
    if (entry.path().filename() == ".staging") continue;
    auto opened = artifact::Artifact::Open(entry.path());
    ASSERT_TRUE(opened) << opened.error().ToString();
    ASSERT_TRUE(opened->partition());
    parts.push_back(*opened->partition());
    EXPECT_EQ(opened->base_model_id(), whole->id);
    ids.insert(opened->id());
    contents.insert(entry.path().filename().string());
    for (auto& array : opened->expert_arrays())
      if (array.slice) ++slices;
    auto verified = artifact::VerifyArtifactDeep(entry.path());
    ASSERT_TRUE(verified) << verified.error().ToString();
  }
  ASSERT_EQ(parts.size(), 2U);
  EXPECT_EQ(ids.size(), 2U);
  EXPECT_EQ(contents.size(), 2U);
  EXPECT_GT(slices, 0U);
  EXPECT_TRUE(artifact::CheckPairAgreement(parts[0], parts[1]));
  EXPECT_FALSE(artifact::CheckPairAgreement(parts[0], parts[0]));
  auto other = parts[1];
  other.assignment_sha256 = std::string(64, 'a');
  EXPECT_FALSE(artifact::CheckPairAgreement(parts[0], other));
  other = parts[1];
  other.base_model_id = std::string(64, 'a');
  EXPECT_FALSE(artifact::CheckPairAgreement(parts[0], other));
  auto single = (dir_ / "single").string();
  args[3] = single;
  args[7] = "1";
  ASSERT_EQ(cli::Run(args, stdout, stderr), cli::kExitOk);
  std::size_t found = 0;
  for (auto& entry : std::filesystem::directory_iterator(single)) {
    if (entry.path().filename() == ".staging") continue;
    ASSERT_TRUE(contents.contains(entry.path().filename().string()));
    ASSERT_TRUE(artifact::VerifyArtifactDeep(entry.path()));
    ++found;
  }
  EXPECT_EQ(found, 1U);
  auto path = (dir_ / "topology.json").string();
  Write(
      path,
      R"({"devices":[{"id":0,"memory":1000000000},{"id":1,"memory":1000000000}],"links":[{"a":0,"b":1,"bytes_per_s":25000000000,"latency_ns":2000}]})");
  args[4] = "--topology";
  args[5] = path;
  ASSERT_EQ(cli::Run(args, stdout, stderr), cli::kExitOk);
  args[7] = "2";
  EXPECT_EQ(cli::Run(args, stdout, stderr), cli::kExitUsage);
  std::array<std::string_view, 2> verify{"verify", single};
  EXPECT_EQ(cli::Run(verify, stdout, stderr), cli::kExitOk);
}
// compressed-tensors' weight_shape companions are semantic sources: checked
// against the weight the reader assembled and published with their receipt
// (F11: the archived RedHatAI Llama 3.3 W4A16 failed publication coverage).
TEST_F(ImportWriterTest, CompressedTensorsWeightShapeIsCheckedAndPublished) {
  using fixtures::E;
  using fixtures::Entry;
  const std::string config = R"({"model_type":"llama","architectures":["LlamaForCausalLM"],
    "hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,
    "num_key_value_heads":1,"head_dim":16,"max_position_embeddings":128,"rms_norm_eps":0.000001,
    "rope_theta":10000,"hidden_act":"silu","vocab_size":10,"tie_word_embeddings":false,
    "quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized",
      "config_groups":{"group_0":{"weights":{"num_bits":4,"group_size":32,"strategy":"group",
        "symmetric":true}}}}})";
  const std::vector<Entry> entries{
      E("model.embed_tokens.weight", "F16", {10, 32}),
      E("model.norm.weight", "F16", {32}),
      E("lm_head.weight", "F16", {10, 32}),
      E("model.layers.0.input_layernorm.weight", "F16", {32}),
      E("model.layers.0.post_attention_layernorm.weight", "F16", {32}),
      E("model.layers.0.self_attn.q_proj.weight_packed", "I32", {32, 4}),
      E("model.layers.0.self_attn.q_proj.weight_scale", "F16", {32, 1}),
      E("model.layers.0.self_attn.q_proj.weight_shape", "I64", {2}),
      E("model.layers.0.self_attn.k_proj.weight", "F16", {16, 32}),
      E("model.layers.0.self_attn.v_proj.weight", "F16", {16, 32}),
      E("model.layers.0.self_attn.o_proj.weight", "F16", {32, 32}),
      E("model.layers.0.mlp.gate_proj.weight", "F16", {64, 32}),
      E("model.layers.0.mlp.up_proj.weight", "F16", {64, 32}),
      E("model.layers.0.mlp.down_proj.weight", "F16", {32, 64}),
  };
  std::uint64_t data = 0, at = 0;
  for (const Entry& e : entries) {
    if (e.name.ends_with(".weight_shape")) at = data;
    data += e.bytes;
  }
  for (const std::int64_t k : {32, 31}) {
    std::vector<std::byte> shard = fixtures::Shard(entries);
    const std::size_t shape = shard.size() - data + at;
    for (std::size_t i = 0; i < 2; ++i) {
      const auto le = fixtures::Le(static_cast<std::uint64_t>(i == 0 ? 32 : k), 8);
      std::ranges::copy(le, shard.begin() + static_cast<std::ptrdiff_t>(shape + (i * 8)));
    }
    const auto source = dir_ / std::format("ct-{}", k);
    Write(source / "config.json", config);
    Write(source / "model.safetensors", shard);
    auto checkpoint = ReadSafetensors(source);
    ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
    auto plan = Normalize(std::move(*checkpoint), kFunded);
    if (k != 32) {
      ASSERT_FALSE(plan);
      EXPECT_EQ(plan.error().reason, "weight_shape disagrees with its quantized weight");
      continue;
    }
    ASSERT_TRUE(plan) << plan.error().ToString();
    const auto written = WriteArtifact(*plan, Options("ct-store"));
    ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
  }
}
// Shared input orders (docs/artifact-format.md): act-order weights of one
// layer whose g_idx give equal orders store the order once, the second
// weight's input order a tied alias of the first's resource, so both bind
// one extent; different orders stay two resources. Detected from the
// orders themselves (separate g_idx tensors), never names or architecture.
TEST_F(ImportWriterTest, ActOrderWeightsWithEqualOrdersShareOneInputOrder) {
  using fixtures::E;
  using fixtures::Entry;
  const std::string config = R"({"model_type":"llama","architectures":["LlamaForCausalLM"],
    "hidden_size":64,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":4,
    "num_key_value_heads":1,"head_dim":16,"max_position_embeddings":128,"rms_norm_eps":0.000001,
    "rope_theta":10000,"hidden_act":"silu","vocab_size":10,"tie_word_embeddings":false,
    "quantization_config":{"quant_method":"gptq","bits":4,"group_size":32,"desc_act":true}})";
  // K 64 (two groups of 32), N 32: gate and up act-order, everything else F16.
  const std::vector<Entry> entries{
      E("model.embed_tokens.weight", "F16", {10, 64}),
      E("model.norm.weight", "F16", {64}),
      E("lm_head.weight", "F16", {10, 64}),
      E("model.layers.0.input_layernorm.weight", "F16", {64}),
      E("model.layers.0.post_attention_layernorm.weight", "F16", {64}),
      E("model.layers.0.self_attn.q_proj.weight", "F16", {64, 64}),
      E("model.layers.0.self_attn.k_proj.weight", "F16", {16, 64}),
      E("model.layers.0.self_attn.v_proj.weight", "F16", {16, 64}),
      E("model.layers.0.self_attn.o_proj.weight", "F16", {64, 64}),
      E("model.layers.0.mlp.gate_proj.qweight", "I32", {8, 32}),
      E("model.layers.0.mlp.gate_proj.scales", "F16", {2, 32}),
      E("model.layers.0.mlp.gate_proj.qzeros", "I32", {2, 4}),
      E("model.layers.0.mlp.gate_proj.g_idx", "I32", {64}),
      E("model.layers.0.mlp.up_proj.qweight", "I32", {8, 32}),
      E("model.layers.0.mlp.up_proj.scales", "F16", {2, 32}),
      E("model.layers.0.mlp.up_proj.qzeros", "I32", {2, 4}),
      E("model.layers.0.mlp.up_proj.g_idx", "I32", {64}),
      E("model.layers.0.mlp.down_proj.weight", "F16", {64, 32}),
  };
  std::uint64_t data = 0;
  std::map<std::string, std::uint64_t> at;
  for (const Entry& e : entries) {
    at[e.name] = data;
    data += e.bytes;
  }
  // g_idx[k] = k % 2 (the gate's; the up's too, or its complement).
  const auto order = [](bool flip) {
    std::vector<std::int32_t> g(64);
    for (std::size_t k = 0; k < g.size(); ++k) g[k] = static_cast<std::int32_t>((k + flip) % 2);
    return g;
  };
  for (const bool equal : {true, false}) {
    std::vector<std::byte> shard = fixtures::Shard(entries);
    const std::size_t base = shard.size() - data;
    for (const auto& [name, flip] : {std::pair{"model.layers.0.mlp.gate_proj.g_idx", false},
                                     std::pair{"model.layers.0.mlp.up_proj.g_idx", !equal}}) {
      const auto g = order(flip);
      std::memcpy(shard.data() + base + at[name], g.data(), g.size() * sizeof(std::int32_t));
    }
    const auto source = dir_ / std::format("gptq-{}", equal);
    Write(source / "config.json", config);
    Write(source / "model.safetensors", shard);
    auto checkpoint = ReadSafetensors(source);
    ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
    auto plan = Normalize(std::move(*checkpoint), kFunded);
    ASSERT_TRUE(plan) << plan.error().ToString();
    const auto written = WriteArtifact(*plan, Options(std::format("gptq-store-{}", equal)));
    ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
    const auto opened = artifact::Artifact::Open(written->path);
    ASSERT_TRUE(opened) << opened.error().ToString();
    std::vector<const artifact::Resource*> orders;
    for (const auto& r : opened->resources())
      if (r.part == format::PartRole::kInputOrder) orders.push_back(&r);
    const std::string gate = "blk.0.ffn_gate.weight_input_order";
    const std::string up = "blk.0.ffn_up.weight_input_order";
    const auto gate_at = opened->FindResource(gate);
    const auto up_at = opened->FindResource(up);
    ASSERT_TRUE(gate_at && up_at);
    if (equal) {
      ASSERT_EQ(orders.size(), 1U);
      EXPECT_EQ(*gate_at, *up_at);
      EXPECT_EQ(orders[0]->name, gate);
      EXPECT_EQ(orders[0]->roles, (std::vector<std::string>{gate, up}));
      // The record's digest is the shared bytes': the order, little-endian U32.
      std::vector<std::byte> bytes;
      for (std::uint32_t i = 0; i < 64; ++i) {
        const std::uint32_t v = i < 32 ? 2 * i : (2 * (i - 32)) + 1;  // K stably by group
        for (std::uint32_t b = 0; b < 4; ++b) bytes.push_back(static_cast<std::byte>(v >> (8 * b)));
      }
      std::ifstream in(written->path / "manifest.json");
      const std::string manifest{std::istreambuf_iterator<char>(in), {}};
      EXPECT_NE(manifest.find(std::format(
                    R"({{"kind":"dedupe-identical","resource":"{}","role":"{}","sha256":"{}"}})",
                    gate, up, base::ToHex(base::Sha256().Update(bytes).Finish()))),
                std::string::npos)
          << manifest;
    } else {
      ASSERT_EQ(orders.size(), 2U);
      EXPECT_NE(*gate_at, *up_at);
      for (const auto* r : orders) EXPECT_EQ(r->roles.size(), 1U);
    }
    // The stored spec binds both weights' parts through the artifact's roles.
    const auto stored = spec::StoredSpec(*opened);
    ASSERT_TRUE(stored) << test_support::Failed(stored).value_or("");
    EXPECT_EQ(*stored, plan->spec());
    const auto artifact_source = spec::SourceOf(*opened);
    ASSERT_TRUE(artifact_source) << test_support::Failed(artifact_source).value_or("");
    EXPECT_TRUE(components::ValidateSpec(*stored, artifact_source->tensors));
    if (!equal) continue;
    // The alias's own route re-reads its g_idx: an up order that changed
    // after planning (equal then) fails the write, never stores the gate's.
    auto again = ReadSafetensors(source);
    ASSERT_TRUE(again) << again.error().ToString();
    auto replanned = Normalize(std::move(*again), kFunded);
    ASSERT_TRUE(replanned) << replanned.error().ToString();
    const auto flipped = order(true);
    std::memcpy(shard.data() + base + at["model.layers.0.mlp.up_proj.g_idx"], flipped.data(),
                flipped.size() * sizeof(std::int32_t));
    Write(source / "model.safetensors", shard);
    const auto changed = WriteArtifact(*replanned, Options("gptq-store-changed"));
    ASSERT_FALSE(changed);
    EXPECT_NE(changed.error().reason.find("g_idx changed"), std::string::npos)
        << changed.error().ToString();
  }
}
TEST_F(ImportWriterTest, BuildProvenanceDoesNotChangeIdentityOrWeakenReceipts) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto opts = Options();
  opts.build = "unknown";
  auto first = WriteArtifact(*plan, opts);
  ASSERT_TRUE(first) << test_support::Failed(first, &Error::ToString).value_or("");
  const auto manifest = dir_ / "store" / first->id / "manifest.json";
  opts.build = "40bf23e3.dirty";
  auto again = WriteArtifact(*plan, opts);
  ASSERT_TRUE(again) << test_support::Failed(again, &Error::ToString).value_or("");
  EXPECT_EQ(again->id, first->id);
  EXPECT_TRUE(again->reused);
  auto opened = artifact::Artifact::Open(again->path);
  ASSERT_TRUE(opened);
  EXPECT_EQ(opened->converter().build, "unknown");
  opts.store = dir_ / "other";
  auto other = WriteArtifact(*plan, opts);
  ASSERT_TRUE(other);
  EXPECT_EQ(other->id, first->id);
  opened = artifact::Artifact::Open(other->path);
  ASSERT_TRUE(opened);
  EXPECT_EQ(opened->converter().build, opts.build);
  std::vector<std::optional<base::Sha256Digest>> wrong(plan->source().files.size(),
                                                       base::Sha256Digest{});
  opts.expected = wrong;
  EXPECT_FALSE(WriteArtifact(*plan, opts));
}

TEST_F(ImportWriterTest, ImportPreservesF16NormsAndDefersExecutionSupportToPlanning) {
  auto checkpoint = Tiny();
  auto& norm = checkpoint.tensors[1];
  ASSERT_EQ(norm.name, "output_norm.weight");
  norm.format.encoding = Encoding::kF16;
  norm.extent.bytes = format::PartsOf(norm.format)->Find(norm.part)->bytes;
  Write(dir_ / "source/fp16.gguf", Gguf(checkpoint));
  auto source = ReadGguf(dir_ / "source/fp16.gguf");
  ASSERT_TRUE(source);
  auto plan = Normalize(std::move(*source), kFunded);
  ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
  EXPECT_TRUE(components::ValidateSpec(plan->spec(), plan->canonical().tensors,
                                       components::ValidationPurpose::kImport));
  EXPECT_TRUE(components::ValidateSpec(plan->spec(), plan->canonical().tensors));
  auto published = WriteArtifact(*plan, Options());
  ASSERT_TRUE(published) << test_support::Failed(published, &Error::ToString).value_or("");
  auto opened = artifact::Artifact::Open(published->path);
  ASSERT_TRUE(opened);
  auto stored = spec::SourceOf(*opened);
  ASSERT_TRUE(stored);
  const auto tensor =
      std::ranges::find(stored->tensors, "output_norm.weight", &spec::SourceTensor::name);
  ASSERT_NE(tensor, stored->tensors.end());
  EXPECT_EQ(tensor->format.encoding, Encoding::kF16);
  auto admitted = runtime::ReadComponentAdmission(*opened);
  ASSERT_TRUE(admitted) << test_support::Failed(admitted).value_or("");
}

TEST_F(ImportWriterTest, HfSamplingDefaultsRoundTripFromAuthenticatedGenerationConfig) {
  for (const bool sample : {false, true}) {
    const auto source = dir_ / (sample ? "sample-source" : "greedy-source");
    auto config = fixtures::TinyQwen2HfConfig();
    config.pop_back();
    config += R"(,"temperature":0.4,"top_p":0.8,"top_k":12})";
    Write(source / "config.json", config);
    Write(source / "model.safetensors", fixtures::Shard(fixtures::TinyQwen2HfEntries()));
    const std::string generation =
        std::string(R"({"do_sample":)") + (sample ? "true" : "false") +
        R"(,"temperature":1.25,"top_p":0.92,"top_k":2147483647,"min_p":0.07})";
    Write(source / "generation_config.json", generation);
    auto input = ReadCheckpoint(source);
    ASSERT_TRUE(input) << test_support::Failed(input, &Error::ToString).value_or("");
    EXPECT_FALSE(ReadSamplingDefaults(*input, {}));
    auto bound = NormalizationBound(*input);
    ASSERT_TRUE(bound);
    auto plan = Normalize(std::move(*input), {bound->metadata_bytes, bound->work_units});
    ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
    const auto& defaults = plan->spec().stages.front().sampling;
    EXPECT_EQ(defaults.temperature, sample ? 1.25 : 0.0);
    EXPECT_EQ(defaults.top_p, 0.92);
    EXPECT_EQ(defaults.top_k, 2147483647);
    EXPECT_EQ(defaults.min_p, 0.07);
    auto published = WriteArtifact(*plan, Options(sample ? "sample-store" : "greedy-store"));
    ASSERT_TRUE(published) << test_support::Failed(published, &Error::ToString).value_or("");
    const auto opened = artifact::Artifact::Open(published->path);
    ASSERT_TRUE(opened);
    const auto stored = spec::StoredSpec(*opened);
    ASSERT_TRUE(stored);
    EXPECT_EQ(stored->stages.front().sampling, defaults);
    const auto facts = runtime::ArtifactFactsOf(*opened, nullptr);
    ASSERT_TRUE(facts) << test_support::Failed(facts).value_or("");
    EXPECT_EQ(facts->temperature, defaults.temperature);
    EXPECT_EQ(facts->top_p, defaults.top_p);
    EXPECT_EQ(facts->top_k, defaults.top_k);
    EXPECT_EQ(facts->min_p, defaults.min_p);
  }
}

TEST_F(ImportWriterTest, HfFp8BlockWeightsPublishWithStoredFormatAndSpec) {
  const auto source = dir_ / "fp8-source";
  auto entries = fixtures::TinyQwen2HfEntries();
  for (auto& entry : entries) {
    if (entry.name == "unused.empty") continue;
    if (entry.name == "model.layers.0.self_attn.q_proj.weight") {
      entry = fixtures::E(entry.name, "F8_E4M3", {64, 64});
    } else {
      for (auto& dim : entry.shape) {
        if (dim == 10) continue;
        if (dim == 4) dim = 32;
        if (dim == 8) dim = 64;
        if (dim == 16) dim = 128;
      }
      entry.bytes = fixtures::DtypeBytes(entry.dtype);
      for (const auto dim : entry.shape) entry.bytes *= dim;
    }
  }
  entries.push_back(
      fixtures::E("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", {22, 22}));
  auto config = fixtures::TinyQwen2HfConfig();
  for (const auto& [from, to] : std::array<std::pair<std::string_view, std::string_view>, 3>{
           {{"\"hidden_size\":8", "\"hidden_size\":64"},
            {"\"intermediate_size\":16", "\"intermediate_size\":128"},
            {"\"head_dim\":4", "\"head_dim\":32"}}}) {
    const auto at = config.find(from);
    ASSERT_NE(at, std::string::npos);
    config.replace(at, from.size(), to);
  }
  const auto end = config.rfind('}');
  ASSERT_NE(end, std::string::npos);
  config.insert(end, R"(,"quantization_config":{"quant_method":"fp8","weight_block_size":[3,3]})");
  Write(source / "config.json", config);
  const auto shard = fixtures::Shard(entries);
  Write(source / "model.safetensors", shard);
  auto input = ReadCheckpoint(source);
  ASSERT_TRUE(input) << test_support::Failed(input, &Error::ToString).value_or("");
  auto bound = NormalizationBound(*input);
  ASSERT_TRUE(bound);
  auto plan = Normalize(std::move(*input), {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
  EXPECT_NE(std::ranges::find(plan->source().tensors, "model.layers.0.self_attn.q_proj.weight",
                              &Tensor::name),
            plan->source().tensors.end());
  EXPECT_NE(std::ranges::find(plan->source().tensors,
                              "model.layers.0.self_attn.q_proj.weight_scale_inv", &Tensor::name),
            plan->source().tensors.end());
  auto written = WriteArtifact(*plan, Options("fp8-store"));
  ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
  const auto opened = artifact::Artifact::Open(written->path);
  ASSERT_TRUE(opened);
  const auto stored = spec::StoredSpec(*opened);
  ASSERT_TRUE(stored) << test_support::Failed(stored).value_or("");
  EXPECT_EQ(*stored, plan->spec());
  const auto artifact_source = spec::SourceOf(*opened);
  ASSERT_TRUE(artifact_source) << test_support::Failed(artifact_source).value_or("");
  const auto weight =
      std::ranges::find(artifact_source->tensors, "blk.0.attn_q.weight", &spec::SourceTensor::name);
  const auto scales = std::ranges::find(artifact_source->tensors, "blk.0.attn_q.weight_scale_inv",
                                        &spec::SourceTensor::name);
  ASSERT_NE(weight, artifact_source->tensors.end());
  ASSERT_NE(scales, artifact_source->tensors.end());
  EXPECT_EQ(weight->format.encoding, Encoding::kFp8Scaled);
  EXPECT_EQ(weight->format.params.block_rows, 3U);
  EXPECT_EQ(weight->format.params.block_cols, 3U);
  EXPECT_EQ(scales->format, weight->format);
  EXPECT_EQ(scales->part, format::PartRole::kBlockScales);
  EXPECT_TRUE(components::ValidateSpec(*stored, artifact_source->tensors));
}

// A mapping rule's declared source relayout (spec::SourceRelayout) through
// the whole import: the safetensors o_proj [8, 8] F16 is published as its
// exact F32 widening transposed (rows in order, or reversed), its format the
// role's {8, 8} F32; the two layouts publish different content. A relayout
// on a rule it cannot describe is refused, never copied as stored.
TEST_F(ImportWriterTest, ADeclaredSourceRelayoutPublishesTheTransposedF32Table) {
  const std::string o_proj = "model.layers.0.self_attn.o_proj.weight";
  const auto entries = fixtures::TinyQwen2HfEntries();
  auto shard = fixtures::Shard(entries);
  std::uint64_t header = 0;
  for (unsigned b = 0; b < 8; ++b) header |= std::to_integer<std::uint64_t>(shard[b]) << (8 * b);
  std::uint64_t at = 8 + header;
  std::vector<std::uint16_t> stored(64);
  for (const auto& e : entries) {
    if (e.name == o_proj)
      for (std::size_t i = 0; i < stored.size(); ++i) {
        // Finite F16s of both signs, every one distinct.
        stored[i] = static_cast<std::uint16_t>((0x3000U + (i * 37U % 0x0C00U)) | ((i & 1U) << 15U));
        shard[at + (2 * i)] = static_cast<std::byte>(stored[i] & 0xFFU);
        shard[at + (2 * i) + 1] = static_cast<std::byte>(stored[i] >> 8U);
      }
    at += e.bytes;
  }
  const auto source = dir_ / "relayout-source";
  Write(source / "config.json", fixtures::TinyQwen2HfConfig());
  Write(source / "model.safetensors", shard);
  const auto plan_with = [&](auto edit) -> std::expected<NormalizedPlan, Error> {
    auto input = ReadCheckpoint(source);
    if (!input) return std::unexpected(input.error());
    const auto* mapping = FindImportMapping(input->container, input->architecture);
    EXPECT_NE(mapping, nullptr);
    if (mapping == nullptr) return std::unexpected(Error{});
    auto resolved = spec::ResolveSourceMapping(*mapping, input->architecture, input->container);
    EXPECT_TRUE(resolved);
    if (!resolved) return std::unexpected(Error{});
    std::vector<spec::TensorRule> rules(resolved->mapping.tensors.begin(),
                                        resolved->mapping.tensors.end());
    for (auto& rule : rules) edit(rule);
    spec::Mapping table = resolved->mapping;
    table.tensors = rules;
    auto bound = normalization_detail::Bound(*input, table);
    if (!bound) return std::unexpected(bound.error());
    return normalization_detail::Build(std::move(*input), table,
                                       {bound->metadata_bytes, bound->work_units});
  };
  std::set<std::string> contents;
  for (const auto mode :
       {spec::SourceRelayout::kTranspose, spec::SourceRelayout::kTransposeReversed}) {
    const bool reversed = mode == spec::SourceRelayout::kTransposeReversed;
    auto plan = plan_with([&](spec::TensorRule& rule) {
      if (rule.slot == "attention" && rule.role == "output") rule.relayout = mode;
    });
    ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
    const auto out = std::ranges::find(plan->canonical().tensors, "blk.0.attn_output.weight",
                                       &spec::SourceTensor::name);
    ASSERT_NE(out, plan->canonical().tensors.end());
    EXPECT_EQ(out->format.encoding, Encoding::kF32);
    EXPECT_EQ(out->format.shape.rank, 2U);
    const auto member = std::ranges::find_if(plan->parts().members(), [&](const auto& m) {
      return plan->parts().outputs()[m.output].name == "blk.0.attn_output.weight";
    });
    ASSERT_NE(member, plan->parts().members().end());
    EXPECT_EQ(member->route.transpose(),
              (DenseTranspose{.rows = 8, .cols = 8, .reversed = reversed}));
    auto written = WriteArtifact(*plan, Options(reversed ? "reversed-store" : "transpose-store"));
    ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
    contents.insert(written->content);
    const auto opened = artifact::Artifact::Open(written->path);
    ASSERT_TRUE(opened);
    const auto inventory = spec::SourceOf(*opened);
    ASSERT_TRUE(inventory);
    const auto published = std::ranges::find(inventory->tensors, "blk.0.attn_output.weight",
                                             &spec::SourceTensor::name);
    ASSERT_NE(published, inventory->tensors.end());
    EXPECT_EQ(published->format, out->format);
    std::string bytes;
    {
      auto resource = opened->FindResource("blk.0.attn_output.weight");
      ASSERT_TRUE(resource);
      const auto& group = opened->groups()[opened->resources()[*resource].group];
      std::ifstream in(written->path / opened->shards()[group.shard].path, std::ios::binary);
      bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    // out[c * 8 + r] = source (r, c), or (7 - r, c), each widened exactly.
    std::string want;
    for (std::size_t c = 0; c < 8; ++c)
      for (std::size_t r = 0; r < 8; ++r) {
        const auto bits = std::bit_cast<std::uint32_t>(
            static_cast<float>(F16Double(stored[((reversed ? 7 - r : r) * 8) + c])));
        want.append(reinterpret_cast<const char*>(&bits), sizeof(bits));
      }
    EXPECT_NE(bytes.find(want), std::string::npos) << (reversed ? "reversed" : "in order");
  }
  EXPECT_EQ(contents.size(), 2U);
  // k_proj [4, 8] transposed is not its role's [8, 4]: the spec refuses it.
  const auto k = plan_with([](spec::TensorRule& rule) {
    if (rule.slot == "attention" && rule.role == "k")
      rule.relayout = spec::SourceRelayout::kTranspose;
  });
  ASSERT_FALSE(k);
  EXPECT_EQ(k.error().reason, "normalized tensors do not satisfy their components");
  // A relayout on a vector (rank 1) is not a table's.
  const auto bias = plan_with([](spec::TensorRule& rule) {
    if (rule.slot == "attention" && rule.role == "q_bias")
      rule.relayout = spec::SourceRelayout::kTranspose;
  });
  ASSERT_FALSE(bias);
  EXPECT_EQ(bias.error().reason,
            "a source relayout of a tensor that is not one small dense rank-2 table");
  // Nor on an expert rule: the mapping itself is refused
  // (spec::ValidateMapping), before any tensor is assembled.
  const auto experts = plan_with([](spec::TensorRule& rule) {
    if (rule.slot == "attention" && rule.role == "output") {
      rule.relayout = spec::SourceRelayout::kTranspose;
      rule.experts = true;
    }
  });
  ASSERT_FALSE(experts);
  EXPECT_EQ(experts.error().reason, "invalid or unsupported source normalization table");
}

TEST_F(ImportWriterTest, NestedSamplingDefaultsFillUnsetOuterValuesBeforeGenerationOverrides) {
  for (const auto [sample, override] :
       {std::pair{true, false}, std::pair{false, false}, std::pair{false, true}}) {
    const auto source = dir_ / std::format("source-{}-{}", sample, override);
    auto config = fixtures::TinyQwen2HfConfig();
    config.pop_back();
    config +=
        std::string(
            R"(,"temperature":1.2,"text_config":{"temperature":0.5,"top_p":0.81,"top_k":13,"min_p":0.12,"do_sample":)") +
        (sample ? "true}}" : "false}}");
    Write(source / "config.json", config);
    Write(source / "model.safetensors", fixtures::Shard(fixtures::TinyQwen2HfEntries()));
    if (override)
      Write(source / "generation_config.json",
            R"({"temperature":0.9,"top_p":0.72,"do_sample":true})");
    auto input = ReadCheckpoint(source);
    ASSERT_TRUE(input) << test_support::Failed(input, &Error::ToString).value_or("");
    const auto cost = SamplingDefaultsBound(*input);
    ASSERT_TRUE(cost);
    const auto defaults = ReadSamplingDefaults(*input, *cost, "text_config.");
    ASSERT_TRUE(defaults) << test_support::Failed(defaults, &Error::ToString).value_or("");
    EXPECT_EQ(defaults->temperature, override ? 0.9 : sample ? 1.2 : 0.0);
    EXPECT_EQ(defaults->top_p, override ? 0.72 : 0.81);
    EXPECT_EQ(defaults->top_k, 13);
    EXPECT_EQ(defaults->min_p, 0.12);
  }
}

TEST_F(ImportWriterTest, GgufSamplingDefaultsRoundTripWithoutKeptMetadataReparsing) {
  auto checkpoint = Tiny();
  Value(checkpoint, "general.sampling.temp", 0.75);
  Value(checkpoint, "general.sampling.top_p", 0.875);
  Value(checkpoint, "general.sampling.top_k", std::int64_t{32});
  Value(checkpoint, "general.sampling.min_p", 0.125);
  Write(dir_ / "source/sampling.gguf", Gguf(checkpoint));
  auto source = ReadGguf(dir_ / "source/sampling.gguf");
  ASSERT_TRUE(source);
  auto bound = NormalizationBound(*source);
  ASSERT_TRUE(bound);
  auto plan = Normalize(std::move(*source), {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
  const spec::SamplingDefaults expected{
      .temperature = 0.75, .top_p = 0.875, .top_k = 32, .min_p = 0.125};
  EXPECT_EQ(plan->spec().stages.front().sampling, expected);
  auto published = WriteArtifact(*plan, Options());
  ASSERT_TRUE(published) << test_support::Failed(published, &Error::ToString).value_or("");
  const auto opened = artifact::Artifact::Open(published->path);
  ASSERT_TRUE(opened);
  const auto stored = spec::StoredSpec(*opened);
  ASSERT_TRUE(stored);
  EXPECT_EQ(stored->stages.front().sampling, expected);
}

TEST_F(ImportWriterTest, SamplingDefaultsRefuseChangedRetainedDocumentBeforeInterpretation) {
  const auto source = dir_ / "source";
  Write(source / "config.json", fixtures::TinyQwen2HfConfig());
  Write(source / "model.safetensors", fixtures::Shard(fixtures::TinyQwen2HfEntries()));
  Write(source / "generation_config.json", R"({"temperature":0.5})");
  auto input = ReadCheckpoint(source);
  ASSERT_TRUE(input);
  const auto cost = SamplingDefaultsBound(*input);
  ASSERT_TRUE(cost);
  Write(source / "generation_config.json", R"({"temperature":1.5})");
  const auto changed = ReadSamplingDefaults(*input, *cost);
  ASSERT_FALSE(changed);
  EXPECT_EQ(changed.error().rule, Rule::kIo);
  EXPECT_FALSE(std::filesystem::exists(dir_ / "store"));
}

TEST_F(ImportWriterTest, ModelCardSamplingDefaultsParseYamlBulletsTablesAndInline) {
  // 1. YAML frontmatter
  {
    constexpr std::string_view yaml = R"(---
temperature: 0.75
top_p: 0.85
top_k: 40
min_p: 0.05
do_sample: true
---
# Model Details
)";
    const auto card = ParseModelCardSamplingDefaults(yaml);
    EXPECT_EQ(card.temperature, 0.75);
    EXPECT_EQ(card.top_p, 0.85);
    EXPECT_EQ(card.top_k, 40);
    EXPECT_EQ(card.min_p, 0.05);
    EXPECT_EQ(card.do_sample, true);
  }

  // 2. Markdown bullet items with mixed formatting and parenthetical aliases
  {
    constexpr std::string_view bullets = R"(
# Generation Parameters
- **Temperature**: 0.7
* `top_p`: 0.95
- **Top-K** (`top_k`): 20
- min_p: 0.1
* do_sample: false
)";
    const auto card = ParseModelCardSamplingDefaults(bullets);
    EXPECT_EQ(card.temperature, 0.7);
    EXPECT_EQ(card.top_p, 0.95);
    EXPECT_EQ(card.top_k, 20);
    EXPECT_EQ(card.min_p, 0.1);
    EXPECT_EQ(card.do_sample, false);
  }

  // 3. Markdown table rows
  {
    constexpr std::string_view table = R"(
| Parameter | Default |
| :--- | :--- |
| temperature | 0.6 |
| **Top-P** | `0.9` |
| `top_k` | 50 |
| `min_p` | 0.02 |
| do_sample | true |
)";
    const auto card = ParseModelCardSamplingDefaults(table);
    EXPECT_EQ(card.temperature, 0.6);
    EXPECT_EQ(card.top_p, 0.9);
    EXPECT_EQ(card.top_k, 50);
    EXPECT_EQ(card.min_p, 0.02);
    EXPECT_EQ(card.do_sample, true);
  }

  // 4. Inline comma-separated assignments
  {
    constexpr std::string_view inline_kwargs =
        "model.generate(input_ids, temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, "
        "do_sample=True)";
    const auto card = ParseModelCardSamplingDefaults(inline_kwargs);
    EXPECT_EQ(card.temperature, 0.7);
    EXPECT_EQ(card.top_p, 0.8);
    EXPECT_EQ(card.top_k, 20);
    EXPECT_EQ(card.min_p, 0.0);
    EXPECT_EQ(card.do_sample, true);
  }

  // 5. Out-of-range values ignored
  {
    constexpr std::string_view out_of_range = R"(
temperature: 5.0
top_p: 0.0
top_k: 0.5
min_p: 1.5
do_sample: invalid
)";
    const auto card = ParseModelCardSamplingDefaults(out_of_range);
    EXPECT_FALSE(card.temperature.has_value());
    EXPECT_FALSE(card.top_p.has_value());
    EXPECT_FALSE(card.top_k.has_value());
    EXPECT_FALSE(card.min_p.has_value());
    EXPECT_FALSE(card.do_sample.has_value());
    EXPECT_TRUE(card.empty());
  }
}

TEST_F(ImportWriterTest, ModelCardSamplingDefaultsFallbackRoundTripsWhenGenerationConfigAbsent) {
  const auto source = dir_ / "model-card-source";
  auto config = fixtures::TinyQwen2HfConfig();
  constexpr std::string_view target = "\"generation_config\":{\"top_k\":20},";
  const auto at = config.find(target);
  if (at != std::string::npos) config.erase(at, target.size());
  Write(source / "config.json", config);
  Write(source / "model.safetensors", fixtures::Shard(fixtures::TinyQwen2HfEntries()));
  constexpr std::string_view readme = R"(---
language: en
tags:
- text-generation
---
# Tiny Model
## Sampling Settings
- **Temperature**: 0.65
- **Top-P**: 0.88
- **Top-K**: 35
- min_p: 0.04
- do_sample: true
)";
  Write(source / "README.md", readme);

  auto input = ReadCheckpoint(source);
  ASSERT_TRUE(input) << test_support::Failed(input, &Error::ToString).value_or("");
  const auto readme_file = std::ranges::find(input->files, "README.md", &SourceFile::name);
  ASSERT_NE(readme_file, input->files.end());

  auto bound = NormalizationBound(*input);
  ASSERT_TRUE(bound);
  auto plan = Normalize(std::move(*input), {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");

  const auto& defaults = plan->spec().stages.front().sampling;
  EXPECT_EQ(defaults.temperature, 0.65);
  EXPECT_EQ(defaults.top_p, 0.88);
  EXPECT_EQ(defaults.top_k, 35);
  EXPECT_EQ(defaults.min_p, 0.04);

  auto published = WriteArtifact(*plan, Options("model-card-store"));
  ASSERT_TRUE(published) << test_support::Failed(published, &Error::ToString).value_or("");
  const auto opened = artifact::Artifact::Open(published->path);
  ASSERT_TRUE(opened);
  const auto stored = spec::StoredSpec(*opened);
  ASSERT_TRUE(stored);
  EXPECT_EQ(stored->stages.front().sampling, defaults);

  const auto meta_readme = published->path / "meta/README.md";
  EXPECT_TRUE(std::filesystem::exists(meta_readme));
  const auto artifact_source =
      std::ranges::find(opened->sources(), "README.md", &artifact::Source::name);
  ASSERT_NE(artifact_source, opened->sources().end());
}

TEST_F(ImportWriterTest, StructuredGenerationConfigAndConfigJsonOverrideModelCard) {
  // Case A: generation_config.json present -> README.md not retained, defaults from
  // generation_config
  {
    const auto source = dir_ / "override-gen-config";
    Write(source / "config.json", fixtures::TinyQwen2HfConfig());
    Write(source / "model.safetensors", fixtures::Shard(fixtures::TinyQwen2HfEntries()));
    Write(source / "generation_config.json",
          R"({"temperature":0.3,"top_p":0.7,"top_k":10,"do_sample":true})");
    Write(source / "README.md", "- Temperature: 0.9\n- Top-P: 0.99\n- Top-K: 100\n- min_p: 0.05\n");

    auto input = ReadCheckpoint(source);
    ASSERT_TRUE(input) << test_support::Failed(input, &Error::ToString).value_or("");
    EXPECT_EQ(std::ranges::find(input->files, "README.md", &SourceFile::name), input->files.end());

    auto bound = NormalizationBound(*input);
    ASSERT_TRUE(bound);
    auto plan = Normalize(std::move(*input), {bound->metadata_bytes, bound->work_units});
    ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
    const auto& defaults = plan->spec().stages.front().sampling;
    EXPECT_EQ(defaults.temperature, 0.3);
    EXPECT_EQ(defaults.top_p, 0.7);
    EXPECT_EQ(defaults.top_k, 10);
    EXPECT_FALSE(defaults.min_p.has_value());
  }

  // Case B: config.json has sampling key -> README.md not retained
  {
    const auto source = dir_ / "override-config-json";
    auto config = fixtures::TinyQwen2HfConfig();
    config.pop_back();
    config += R"(,"temperature":0.4,"top_p":0.75})";
    Write(source / "config.json", config);
    Write(source / "model.safetensors", fixtures::Shard(fixtures::TinyQwen2HfEntries()));
    Write(source / "README.md", "- Temperature: 0.9\n- Top-P: 0.99\n- Top-K: 100\n- min_p: 0.05\n");

    auto input = ReadCheckpoint(source);
    ASSERT_TRUE(input) << test_support::Failed(input, &Error::ToString).value_or("");
    EXPECT_EQ(std::ranges::find(input->files, "README.md", &SourceFile::name), input->files.end());

    auto bound = NormalizationBound(*input);
    ASSERT_TRUE(bound);
    auto plan = Normalize(std::move(*input), {bound->metadata_bytes, bound->work_units});
    ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
    const auto& defaults = plan->spec().stages.front().sampling;
    EXPECT_EQ(defaults.temperature, 0.4);
    EXPECT_EQ(defaults.top_p, 0.75);
    EXPECT_FALSE(defaults.top_k.has_value());
    EXPECT_FALSE(defaults.min_p.has_value());
  }
}

TEST_F(ImportWriterTest, ModelCardSamplingDefaultsRefuseChangedRetainedDocument) {
  const auto source = dir_ / "toctou-readme-source";
  auto config = fixtures::TinyQwen2HfConfig();
  constexpr std::string_view target = "\"generation_config\":{\"top_k\":20},";
  const auto at = config.find(target);
  if (at != std::string::npos) config.erase(at, target.size());
  Write(source / "config.json", config);
  Write(source / "model.safetensors", fixtures::Shard(fixtures::TinyQwen2HfEntries()));
  Write(source / "README.md", "- Temperature: 0.7\n- Top-P: 0.9\n");

  auto input = ReadCheckpoint(source);
  ASSERT_TRUE(input) << test_support::Failed(input, &Error::ToString).value_or("");
  const auto cost = SamplingDefaultsBound(*input);
  ASSERT_TRUE(cost);

  Write(source / "README.md", "- Temperature: 0.2\n- Top-P: 0.5\n");
  const auto changed = ReadSamplingDefaults(*input, *cost);
  ASSERT_FALSE(changed);
  EXPECT_EQ(changed.error().rule, Rule::kIo);
}

TEST_F(ImportWriterTest, HfPublicationKeepsTokenizerDocumentsAndUsesTheirChatTemplate) {
  const auto source = dir_ / "source";
  Write(source / "config.json", fixtures::TinyQwen2HfConfig());
  Write(source / "model.safetensors", fixtures::Shard(fixtures::TinyQwen2HfEntries()));
  constexpr std::string_view regex =
      R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
  std::string quoted;
  base::json::AppendQuoted(regex, quoted);
  const std::string tokenizer =
      R"({"added_tokens":[],"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":0},"merges":[]},"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","behavior":"Isolated","pattern":{"Regex":)" +
      quoted + R"(}},{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]}})";
  Write(source / "tokenizer.json", tokenizer);
  Write(source / "tokenizer_config.json",
        R"({"chat_template":[{"name":"default","template":"config template"}]})");
  Write(source / "special_tokens_map.json", "{}");
  Write(source / "generation_config.json", R"({"eos_token_id":2})");
  Write(source / "tokenizer.model", "preserved model bytes");
  Write(source / "chat_template.json", R"({"chat_template":"JSON template"})");
  Write(source / "chat_template.jinja", "Jinja template");
  // Processor and media configurations travel by role too (self-contained
  // artifacts, owner 2026-11-16), whatever the model.
  Write(source / "added_tokens.json", R"({"<extra>":1})");
  Write(source / "preprocessor_config.json", R"({"patch_size":16})");
  Write(source / "processor_config.json", R"({"processor_class":"P"})");
  Write(source / "image_processor_config.json", R"({"size":{"height":224,"width":224}})");
  Write(source / "video_preprocessor_config.json", R"({"fps":2})");
  Write(source / "feature_extractor_config.json", R"({"sampling_rate":16000})");
  for (const auto expected : {"Jinja template", "JSON template", "config template"}) {
    auto checkpoint = ReadSafetensors(source);
    ASSERT_TRUE(checkpoint) << test_support::Failed(checkpoint, &Error::ToString).value_or("");
    auto plan = Normalize(std::move(*checkpoint), kFunded);
    ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
    auto written = WriteArtifact(*plan, Options());
    ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
    auto artifact = artifact::Artifact::Open(written->path);
    ASSERT_TRUE(artifact);
    EXPECT_EQ(artifact->ReadMetadata("tokenizer.json"), tokenizer);
    EXPECT_EQ(artifact->ReadMetadata("tokenizer.model"), "preserved model bytes");
    EXPECT_EQ(artifact->ReadMetadata("generation_config.json"), R"({"eos_token_id":2})");
    EXPECT_EQ(artifact->ReadMetadata("added_tokens.json"), R"({"<extra>":1})");
    EXPECT_EQ(artifact->ReadMetadata("preprocessor_config.json"), R"({"patch_size":16})");
    EXPECT_EQ(artifact->ReadMetadata("processor_config.json"), R"({"processor_class":"P"})");
    EXPECT_EQ(artifact->ReadMetadata("image_processor_config.json"),
              R"({"size":{"height":224,"width":224}})");
    EXPECT_EQ(artifact->ReadMetadata("video_preprocessor_config.json"), R"({"fps":2})");
    EXPECT_EQ(artifact->ReadMetadata("feature_extractor_config.json"),
              R"({"sampling_rate":16000})");
    auto assets = runtime::ReadChatAssets(*artifact, {});
    ASSERT_TRUE(assets) << test_support::Failed(assets).value_or("");
    EXPECT_EQ(assets->from, "tokenizer.json");
    ASSERT_TRUE(assets->chat_template);
    EXPECT_EQ(*assets->chat_template, expected);
    std::filesystem::remove(source / (std::string(expected) == "Jinja template"
                                          ? "chat_template.jinja"
                                          : "chat_template.json"));
  }
  std::filesystem::remove(source / "tokenizer.json");
  auto checkpoint = ReadSafetensors(source);
  ASSERT_TRUE(checkpoint);
  auto plan = Normalize(std::move(*checkpoint), kFunded);
  ASSERT_TRUE(plan);
  auto written = WriteArtifact(*plan, Options());
  ASSERT_TRUE(written);
  auto artifact = artifact::Artifact::Open(written->path);
  ASSERT_TRUE(artifact);
  auto assets = runtime::ReadChatAssets(*artifact, {});
  ASSERT_FALSE(assets);
  EXPECT_NE(assets.error().find("tokenizer.model:"), std::string::npos);
}

TEST_F(ImportWriterTest, ReaderAcceptsLegacyNamedBuildManifestIdentity) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto opts = Options();
  opts.build = "40bf23e3.dirty";
  auto published = WriteArtifact(*plan, opts);
  ASSERT_TRUE(published);
  auto opened = artifact::Artifact::Open(published->path);
  ASSERT_TRUE(opened) << test_support::Failed(opened, &artifact::Error::ToString).value_or("");
  EXPECT_EQ(opened->converter().build, opts.build);
  std::ifstream in(published->path / "manifest.json", std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), {});
  const auto raw = base::ToHex(base::Sha256().Update(text).Finish());
  ASSERT_NE(raw, published->id);
  const auto legacy = opts.store / raw;
  std::filesystem::rename(published->path, legacy);
  EXPECT_FALSE(artifact::Artifact::Open(legacy));
}

TEST_F(ImportWriterTest, ConvertedNormReceiptsPreserveSourceBytesAndStoredSpec) {
  auto plan = Plan();
  ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
  ASSERT_EQ(plan->applied_folds().size(), 1U);
  EXPECT_EQ(plan->applied_folds()[0].fold, "norm.plus_one");
  auto published = WriteArtifact(*plan, Options());
  ASSERT_TRUE(published) << test_support::Failed(published, &Error::ToString).value_or("");
  auto artifact = artifact::Artifact::Open(published->path);
  ASSERT_TRUE(artifact) << test_support::Failed(artifact, &artifact::Error::ToString).value_or("");
  EXPECT_TRUE(artifact->folds().empty());
  ASSERT_EQ(artifact->source_folds().size(), 1U);
  EXPECT_EQ(artifact->source_folds()[0].name, "norm.plus_one");
  EXPECT_EQ(
      artifact->source_folds()[0].tensors,
      (std::vector<std::string>{
          "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight", "blk.0.post_attention_norm.weight",
          "blk.0.post_ffw_norm.weight", "blk.1.attn_norm.weight", "blk.1.ffn_norm.weight",
          "blk.1.post_attention_norm.weight", "blk.1.post_ffw_norm.weight", "output_norm.weight"}));
  const auto stored = spec::StoredSpec(*artifact);
  ASSERT_TRUE(stored);
  EXPECT_EQ(*stored, plan->spec());
  const auto source = spec::SourceOf(*artifact);
  ASSERT_TRUE(source);
  EXPECT_TRUE(source->folds.empty());
  EXPECT_TRUE(components::ValidateFoldReceipts(*stored, 0, *source));
  EXPECT_TRUE(runtime::ReadComponentAdmission(*artifact));
  ASSERT_EQ(artifact->sources().size(), plan->source().files.size());
  EXPECT_EQ(artifact->sources()[0].name, plan->source().files[0].name);
  EXPECT_EQ(artifact->sources()[0].bytes.value(), plan->source().files[0].bytes);
}

// Replay the exact aligned reads and rectangular copies against the
// independent source bytes, including the final partial page.
void ReadPlaced(const artifact::Artifact& artifact, const std::filesystem::path& path,
                const artifact::Placement& place, std::span<std::byte> result) {
  const auto& group = artifact.groups()[place.group];
  auto runs = artifact.BandRuns(place.group);
  if (runs.empty()) {
    const auto& shard = artifact.shards()[group.shard];
    auto file = OpenCheckpointFile(path / shard.path, 0);
    ASSERT_TRUE(file);
    ASSERT_TRUE(ReadExactly(file->fd.get(),
                            shard.data_offset.value() + group.offset.value() + place.offset.value(),
                            result, 0));
    return;
  }
  std::vector<std::byte> whole(group.stored.value());
  for (std::uint64_t offset = 0; offset < whole.size(); offset += artifact::kChunkBytes) {
    engine::BandPage page;
    page.Append(runs, 0, offset);
    for (std::size_t i = 0; i < page.reads.size(); ++i) {
      auto file = OpenCheckpointFile(path / artifact.shards()[page.shards[i]].path, 0);
      ASSERT_TRUE(file);
      const auto& read = page.reads[i];
      std::vector<std::byte> data(read.read.length);
      ASSERT_TRUE(ReadExactly(file->fd.get(), read.read.offset, data, 0));
      for (std::size_t j = 0; j < read.piece_count; ++j) {
        const auto& piece = read.pieces.at(j);
        if (piece.zero) {
          std::memset(whole.data() + piece.destination, 0, piece.length.value());
          continue;
        }
        const auto width = piece.width ? piece.width : piece.length.value();
        for (std::uint64_t row = 0; row < (piece.height ? piece.height : 1); ++row) {
          const auto to = piece.destination + row * piece.dst_pitch;
          const auto from = piece.slot_offset + row * piece.src_pitch;
          ASSERT_LE(from + width, data.size());
          ASSERT_LE(to + width, whole.size());
          std::memcpy(whole.data() + to, data.data() + from, width);
        }
      }
    }
  }
  ASSERT_LE(place.offset.value() + result.size(), whole.size());
  std::memcpy(result.data(), whole.data() + place.offset.value(), result.size());
}
TEST_F(ImportWriterTest, GroupedProjectionFromColumnAndGroupBands) {
  auto base = Plan(true);
  ASSERT_TRUE(base);
  Checkpoint checkpoint{.container = "safetensors",
                        .architecture = "gemma4",
                        .files = {{.name = "model.safetensors"}}};
  ComponentPlan plan{
      .checkpoint = checkpoint, .canonical = base->canonical(), .spec = base->spec()};
  auto& mqa = plan.spec.stages.front().layers.front().components.emplace_back();
  mqa.kind = "attention.mqa";
  mqa.params = {{"cache", std::string("full")},
                {"eps", 1e-6},
                {"head_dim", std::int64_t{32}},
                {"heads", std::int64_t{8}},
                {"o_groups", std::int64_t{8}},
                {"o_rank", std::int64_t{16}},
                {"placement", std::string("pre")},
                {"q_rank", std::int64_t{32}},
                {"rope_base", 10000.0},
                {"rope_dims", std::int64_t{8}},
                {"window", std::int64_t{6}}};
  auto& tensors = plan.canonical.tensors;
  const auto add = [&](std::string role, std::initializer_list<std::uint64_t> dims) {
    auto name = "mqa." + role;
    mqa.weights.push_back({role, name});
    tensors.push_back(
        {.name = name,
         .format = {.encoding = Encoding::kF32, .shape = *format::ShapeOf(std::span(dims))}});
  };
  add("kv", {8, 32});
  add("kv_norm", {32});
  add("norm", {8});
  add("out_a", {32, 16, 8});
  add("out_b", {128, 8});
  add("q_a", {8, 32});
  add("q_b", {32, 256});
  add("q_norm", {32});
  add("sinks", {8});
  auto valid = components::ValidateSpec(plan.spec, tensors, components::ValidationPurpose::kImport);
  ASSERT_TRUE(valid) << valid.error();
  std::vector<float> expected(32 * 16 * 8);
  for (std::size_t i = 0; i < expected.size(); ++i) expected[i] = static_cast<float>(i);
  auto& file = checkpoint.files.front();
  for (const auto& t : tensors) {
    auto size = format::PartsOf(t.format)->Find(t.part)->bytes;
    Extent extent{0, file.bytes, size};
    file.bytes += size;
    file.embedded_bytes.resize(file.bytes);
    if (t.name == "mqa.out_a")
      std::memcpy(file.embedded_bytes.data() + extent.offset, expected.data(), size);
    plan.routes.push_back({static_cast<std::uint32_t>(checkpoint.tensors.size()), extent});
    checkpoint.tensors.push_back({.name = t.name,
                                  .format = t.format,
                                  .part = t.part,
                                  .experts = t.experts,
                                  .extent = extent,
                                  .dtype = "F32",
                                  .dims = {size / 4}});
  }
  file.parsed = {.bytes = file.bytes,
                 .sha256 = base::Sha256().Update(file.embedded_bytes).Finish()};
  file.expected_sha256 = file.parsed.sha256;
  planner::Topology topology{.devices = {{0, UINT64_MAX}, {1, UINT64_MAX}},
                             .links = {{0, 1, 25e9, 2e-6}}};
  const std::array pins{planner::PlacementPin{"attention.mqa", 0, 1, 0}};
  for (bool legacy : {true, false}) {
    SCOPED_TRACE(legacy);
    auto result = legacy ? publication_detail::WriteCells(plan, Options("legacy"), pins)
                         : WriteArtifact(plan, Options());
    ASSERT_TRUE(result) << result.error().ToString();
    auto whole = artifact::Artifact::Open(result->path);
    ASSERT_TRUE(whole) << whole.error().ToString();
    auto idx = whole->FindResource("mqa.out_a");
    ASSERT_TRUE(idx);
    ASSERT_EQ(whole->resources()[*idx].band_dim, legacy ? 1 : 2);
    auto model = planner::CellModelOf(*whole, plan.spec, 0, tensors);
    ASSERT_TRUE(model) << model.error();
    auto tp = planner::ResolvePlacement(*model, topology, {.mode = "tp2"}, whole->index_digest());
    ASSERT_TRUE(tp) << tp.error();
    for (unsigned rank = 0; rank < 2; ++rank) {
      auto view = planner::ActivateCells(result->path, *whole, *model, *tp, rank);
      ASSERT_TRUE(view) << view.error();
      const auto& resource = view->resources()[*idx];
      ASSERT_TRUE(resource.slice);
      ASSERT_EQ(resource.slice->dim, 2);
      EXPECT_EQ(resource.slice->band, rank);
      EXPECT_EQ(resource.format->shape.ne[2], 4U);
      auto place = view->ResourcePlacement(*idx);
      ASSERT_TRUE(place);
      std::vector<float> got(expected.size() / 2);
      ASSERT_EQ(place->bytes.value(), got.size() * sizeof(float));
      ASSERT_NO_FATAL_FAILURE(
          ReadPlaced(*view, result->path, *place, std::as_writable_bytes(std::span(got))));
      for (std::size_t i = 0; i < got.size(); ++i)
        ASSERT_EQ(got[i], expected[rank * got.size() + i]) << i;
    }
  }
}

TEST_F(ImportWriterTest, PairedTargetAndDrafterUseIndependentCellViews) {
  auto target = Plan(true);
  ASSERT_TRUE(target);
  auto published = WriteArtifact(*target, Options("target"));
  ASSERT_TRUE(published);
  auto draft = Plan();
  ASSERT_TRUE(draft);
  auto auxiliary = WriteArtifact(*draft, Options("draft"));
  ASSERT_TRUE(auxiliary);
  auto a = artifact::Artifact::Open(published->path);
  auto b = artifact::Artifact::Open(auxiliary->path);
  ASSERT_TRUE(a && b);
  auto first = std::make_shared<const artifact::Artifact>(std::move(*a));
  auto second = std::make_shared<const artifact::Artifact>(std::move(*b));
  auto composed = target->spec();
  auto& stage = composed.stages.emplace_back(draft->spec().stages.front());
  stage.name = "draft";
  stage.role = spec::StageRole::kDrafter;
  stage.artifact = 1;
  for (unsigned rank = 0; rank < 2; ++rank) {
    runtime::CellStage main{first, published->path, &target->spec(), &target->canonical()};
    runtime::CellStage extra{second, auxiliary->path, &composed, &draft->canonical()};
    auto ok = runtime::ActivateStages(main, extra, "tp2", true, rank);
    ASSERT_TRUE(ok) << ok.error();
    ASSERT_TRUE(main.view->partition());
    EXPECT_EQ(main.view->partition()->rank, rank);
    EXPECT_EQ(extra.view, second);
    EXPECT_FALSE(first->partition());
    EXPECT_FALSE(second->partition());
    runtime::CellStage fresh{first, published->path, &target->spec(), &target->canonical()};
    EXPECT_FALSE(runtime::ActivateStages(fresh, main, "tp2", true, 1 - rank));
  }
}
TEST_F(ImportWriterTest, TailOnlyQ4PageReservesAndZeroesRecycledBacking) {
  auto tiny = Tiny();
  Value(tiny, "gemma2.embedding_length", std::int64_t{32});
  tiny.files.front().bytes = 0;
  for (auto& t : tiny.tensors) {
    if (t.name == "token_embd.weight") {
      t.dims = {32, 233016};
      t.format.encoding = Encoding::kQ4_0;
      t.format.layout = format::Layout::kGgmlBlocks;
    } else if (t.name.ends_with("attn_output.weight") || t.name.ends_with("ffn_down.weight")) {
      t.dims[1] = 32;
    } else
      t.dims[0] = 32;
    t.format.shape = *format::ShapeOf(t.dims);
    t.extent.offset = (tiny.files.front().bytes + 31) / 32 * 32;
    t.extent.bytes = (*format::PartsOf(t.format))[0].bytes;
    tiny.files.front().bytes = t.extent.offset + t.extent.bytes;
  }
  Write(dir_ / "source/model.gguf", Gguf(tiny));
  auto input = ReadGguf(dir_ / "source/model.gguf");
  ASSERT_TRUE(input) << input.error().ToString();
  auto plan = Normalize(std::move(*input), kFunded);
  ASSERT_TRUE(plan) << plan.error().ToString();
  auto result = WriteArtifact(*plan, Options());
  ASSERT_TRUE(result) << result.error().ToString();
  auto whole = artifact::Artifact::Open(result->path);
  ASSERT_TRUE(whole);
  artifact::ArtifactPartition part;
  part.base_model_id = whole->id();
  part.rank = 1;
  part.world_size = 2;
  engine::PagedWeights weights;
  auto opened = weights.Open(
      result->path, {.expected_id = whole->id(),
                     .selected = std::string(whole->coverage()),
                     .activation = part,
                     .local_slices = {{"token_embd.weight", {.dim = 1, .band = 1, .bands = 2}}}});
  ASSERT_TRUE(opened) << opened.error();
  const auto& a = weights.artifact();
  auto idx = a.FindResource("token_embd.weight");
  ASSERT_TRUE(idx);
  const auto& r = a.resources()[*idx];
  constexpr auto page = artifact::kChunkBytes;
  ASSERT_LT(r.bytes.value(), page);
  ASSERT_GT(r.readable.value(), page);
  engine::PagedNode node({.slots = 2, .slot_bytes = page});
  ASSERT_TRUE(node.Open());
  std::vector<engine::GroupPlace> places(a.groups().size(), engine::GroupPlace::kNone);
  places[r.group] = engine::GroupPlace::kDevice;
  auto reserved = weights.Reserve(node, places, {});
  ASSERT_TRUE(reserved) << reserved.error();
  std::vector<std::byte> backing(2 * page, std::byte{0xa5});
  for (auto offset : {std::uint64_t{0}, page}) {
    engine::BandPage band;
    band.Append(a.BandRuns(r.group), 0, offset);
    scheduler::PageSource source{};
    std::uint32_t shard = 0;
    std::vector<std::uint32_t> extra;
    ASSERT_TRUE(band.Seal(source, shard, extra));
    EXPECT_EQ(source.zero, offset == page);
    if (source.zero) std::memset(backing.data() + source.destination, 0, source.read.length);
    for (const auto& read : band.reads)
      for (std::size_t j = 0; j < read.piece_count; ++j) {
        const auto& piece = read.pieces[j];
        if (piece.zero) std::memset(backing.data() + piece.destination, 0, piece.length.value());
      }
  }
  EXPECT_TRUE(std::ranges::all_of(
      std::span(backing).subspan(r.bytes.value(), r.readable.value() - r.bytes.value()),
      [](auto b) { return b == std::byte{}; }));
  EXPECT_TRUE(weights.Release(node.memory()));
  EXPECT_TRUE(node.TearDown({}));
}
TEST_F(ImportWriterTest, UntiedHeadRankOneLogits) {
  auto tiny = Tiny(false, true);
  auto bytes = Gguf(tiny);
  auto offset =
      bytes.size() - tiny.files[0].bytes + std::ranges::find_if(tiny.tensors, [](const auto& t) {
                                             return t.name == "output.weight";
                                           })->extent.offset;
  for (unsigned i = 0; i < 80; ++i) {
    float value = static_cast<float>(i);
    std::memcpy(bytes.data() + offset + 4 * i, &value, 4);
  }
  Write(dir_ / "source/model.gguf", bytes);
  auto input = ReadGguf(dir_ / "source/model.gguf");
  ASSERT_TRUE(input);
  auto plan = Normalize(std::move(*input), kFunded);
  ASSERT_TRUE(plan);
  auto result = WriteArtifact(*plan, Options());
  ASSERT_TRUE(result) << result.error().ToString();
  auto whole = artifact::Artifact::Open(result->path);
  ASSERT_TRUE(whole);
  auto model = planner::ModelOf(plan->spec(), 0, plan->canonical().tensors);
  ASSERT_TRUE(model);
  planner::Topology topology{.devices = {{0, UINT64_MAX}, {1, UINT64_MAX}},
                             .links = {{1, 0, 25e9, 2e-6}},
                             .prefer_columns = true};
  auto tp = planner::ResolvePlacement(*model, topology, {.mode = "tp2"}, whole->index_digest());
  ASSERT_TRUE(tp) << tp.error();
  auto view = planner::ActivateCells(result->path, *whole, *model, *tp, 1);
  ASSERT_TRUE(view) << view.error();
  auto index = view->FindResource("output.weight");
  ASSERT_TRUE(index);
  ASSERT_TRUE(view->resources()[*index].slice);
  ASSERT_EQ(view->resources()[*index].slice->dim, 1U);
  std::array<float, 80> global{};
  std::array<float, 40> local{};
  ReadPlaced(*whole, result->path, *whole->ResourcePlacement(*index),
             std::as_writable_bytes(std::span(global)));
  ReadPlaced(*view, result->path, *view->ResourcePlacement(*index),
             std::as_writable_bytes(std::span(local)));
  auto logit = [](auto& weights, unsigned row) {
    float sum = 0;
    for (unsigned i = 0; i < 8; ++i) sum += weights[row * 8 + i] * static_cast<float>(i + 1);
    return sum;
  };
  for (unsigned i = 0; i < 5; ++i) EXPECT_EQ(logit(local, i), logit(global, i + 5));
}
TEST_F(ImportWriterTest, DeterministicPublicationAndEveryPayloadByte) {
  for (const bool moe : {false, true}) {
    auto plan = Plan(moe);
    ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
    auto first = WriteArtifact(*plan, Options(moe ? "moe" : "dense"));
    ASSERT_TRUE(first) << test_support::Failed(first, &Error::ToString).value_or("");
    auto again = WriteArtifact(*plan, Options(moe ? "moe" : "dense"));
    ASSERT_TRUE(again) << test_support::Failed(again, &Error::ToString).value_or("");
    EXPECT_TRUE(again->reused);
    EXPECT_EQ(first->id, again->id);
    auto separate = WriteArtifact(*plan, Options(moe ? "moe-other" : "dense-other"));
    ASSERT_TRUE(separate);
    EXPECT_EQ(first->id, separate->id);
    auto artifact = artifact::Artifact::Open(first->path);
    ASSERT_TRUE(artifact);
    auto stored = spec::StoredSpec(*artifact);
    ASSERT_TRUE(stored);
    EXPECT_EQ(*stored, plan->spec());
    EXPECT_TRUE(artifact->folds().empty());
    std::uint64_t verified = 0;
    const auto compare = [&](std::string_view name, std::uint64_t source_delta,
                             const artifact::Placement& place) {
      const auto& tensors = plan->canonical().tensors;
      const auto tensor = std::ranges::find(tensors, name, &spec::SourceTensor::name);
      ASSERT_NE(tensor, tensors.end());
      const auto i = static_cast<std::size_t>(tensor - tensors.begin());
      std::vector<std::byte> expected(static_cast<std::size_t>(place.bytes.value()));
      ASSERT_TRUE(plan->source().Read(plan->routes()[i].extent, source_delta, expected));
      std::vector<std::byte> actual(expected.size());
      ASSERT_NO_FATAL_FAILURE(ReadPlaced(*artifact, first->path, place, actual));
      EXPECT_EQ(expected, actual);
      verified += actual.size();
    };
    for (std::size_t i = 0; i < artifact->resources().size(); ++i) {
      auto place = artifact->ResourcePlacement(static_cast<std::uint32_t>(i));
      ASSERT_TRUE(place);
      compare(artifact->resources()[i].name, 0, *place);
    }
    for (std::size_t i = 0; i < artifact->expert_arrays().size(); ++i) {
      const auto& a = artifact->expert_arrays()[i];
      for (std::uint32_t e = 0; e < a.count; ++e) {
        auto place = artifact->SlicePlacement(static_cast<std::uint32_t>(i), e);
        ASSERT_TRUE(place);
        compare(a.name, e * a.slice_bytes.value(), *place);
      }
    }
    EXPECT_EQ(verified, plan->cost().payload_bytes);
  }
}
TEST_F(ImportWriterTest, ChangedParsedHeaderAndWrongArchiveHashNeverPublish) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  const auto& file = plan->source().files.front();
  auto bytes = Gguf(Tiny());
  bytes[32] ^= std::byte{1};
  Write(file.path, bytes);  // same inode and length; receipt must detect it
  auto bad = WriteArtifact(*plan, Options());
  EXPECT_FALSE(bad);
  EXPECT_FALSE(std::filesystem::exists(Options().store / "manifest.json"));
  for (const auto& entry : std::filesystem::directory_iterator(Options().store))
    EXPECT_EQ(entry.path().filename(), ".staging");
  plan = Plan();
  ASSERT_TRUE(plan);
  std::array<std::optional<base::Sha256Digest>, 1> hashes = {base::Sha256Digest{}};
  auto options = Options();
  options.expected = hashes;
  EXPECT_FALSE(WriteArtifact(*plan, options));
  for (const auto& entry : std::filesystem::directory_iterator(options.store))
    EXPECT_EQ(entry.path().filename(), ".staging");
}
TEST_F(ImportWriterTest, DamagedExistingArtifactReplacedAndUnfundedPlanHasNoSideEffects) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto options = Options();
  options.metadata_bytes = 0;
  EXPECT_FALSE(WriteArtifact(*plan, options));
  EXPECT_FALSE(std::filesystem::exists(options.store));
  auto result = WriteArtifact(*plan, Options());
  ASSERT_TRUE(result);
  Write(result->path / "data/00000.safetensors", "damaged");
  // D-138: the damaged artifact of this identity is replaced.
  auto again = WriteArtifact(*plan, Options());
  ASSERT_TRUE(again);
  EXPECT_TRUE(again->replaced);
  EXPECT_TRUE(artifact::Artifact::Open(
      again->path, {.expected_id = result->id, .expected_content = result->content}));
}
TEST_F(ImportWriterTest, MissingReceiptAndChangedFileIdentityAreRefused) {
  Write(dir_ / "source/model.gguf", Gguf(Tiny()));
  auto input = ReadGguf(dir_ / "source/model.gguf");
  ASSERT_TRUE(input);
  input->files.front().parsed = {};
  auto plan = Normalize(std::move(*input), kFunded);
  ASSERT_TRUE(plan);
  EXPECT_FALSE(WriteArtifact(*plan, Options()));
  plan = Plan();
  ASSERT_TRUE(plan);
  std::filesystem::rename(dir_ / "source/model.gguf", dir_ / "source/old.gguf");
  Write(dir_ / "source/model.gguf", Gguf(Tiny()));
  EXPECT_FALSE(WriteArtifact(*plan, Options()));
}
TEST_F(ImportWriterTest, StreamIsBoundedAndDetectsConcurrentMutationAndSinkFailure) {
  std::string payload((3U << 20U) + 17, 'a');
  Write(dir_ / "payload", payload);
  auto opened = OpenCheckpointFile(dir_ / "payload", 0);
  ASSERT_TRUE(opened);
  SourceFile source{
      .name = "payload",
      .path = opened->path,
      .bytes = opened->bytes,
      .device = opened->device,
      .inode = opened->inode,
      .parsed = {7, base::Sha256().Update(std::string_view(payload).substr(0, 7)).Finish()}};
  std::uint64_t copied = 0;
  auto digest = StreamSource(source, 0, [&](auto at, auto bytes) -> std::expected<void, Error> {
    EXPECT_EQ(at, copied);
    EXPECT_LE(bytes.size(), 1U << 20U);
    copied += bytes.size();
    return {};
  });
  ASSERT_TRUE(digest);
  EXPECT_EQ(copied, payload.size());
  EXPECT_EQ(*digest, base::Sha256().Update(payload).Finish());
  EXPECT_FALSE(StreamSource(source, 0, [](auto, auto) -> std::expected<void, Error> {
    return std::unexpected(Error{.rule = Rule::kIo, .reason = "test sink failure"});
  }));
  EXPECT_FALSE(StreamSource(source, 0, [&](auto at, auto) -> std::expected<void, Error> {
    if (at == 0) {
      std::ofstream changed(source.path, std::ios::binary | std::ios::app);
      changed << 'b';
    }
    return {};
  }));
}

std::string ArchiveManifestFiles(
    const std::vector<std::pair<std::string, std::vector<std::byte>>>& files,
    std::string_view absent = {}) {
  std::string entries, members;
  for (const auto& [name, payload] : files) {
    if (!entries.empty()) {
      entries += ',';
      members += ',';
    }
    entries += std::format(
        R"({{"path":"{}","size":{},"git_oid":null,"lfs":true,"sha256":"{}","present":{}}})", name,
        payload.size(), base::ToHex(base::Sha256().Update(payload).Finish()), name != absent);
    members += '"' + name + '"';
  }
  return std::format(
      R"({{"format":"llmp-archive-checkpoint","format_version":1,"origin":"hf","repo":"owner/model","commit":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","hub":{{}},"files":[{}],"variants":[{{"id":"model","files":[{}]}}]}})",
      entries, members);
}
std::string ArchiveManifest(std::span<const std::byte> payload) {
  return ArchiveManifestFiles({{"model.gguf", {payload.begin(), payload.end()}}});
}
TEST_F(ImportWriterTest, ArchivedCliPublishesVerifiedArtifactAndIndependentEvent) {
  const auto root = dir_ / "archive";
  const auto revision = root / "hf/owner/model@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const auto bytes = Gguf(Tiny());
  Write(root / "llmp-archive-root.json", R"({"format":"llmp-archive-root","format_version":1})");
  Write(revision / "model.gguf", bytes);
  Write(revision / "llmp-archive.json", ArchiveManifest(bytes));
  // An independently active checkpoint writer does not serialize import events.
  Write(root / ".llmp-writer/owner.json", "active-checkpoint-writer");
  const std::string requested = revision.string(), store = (dir_ / "store").string();
  const std::array<std::string_view, 4> args{"import", requested, "--store", store};
  std::FILE* output = std::tmpfile();
  std::FILE* error = std::tmpfile();
  ASSERT_NE(output, nullptr);
  ASSERT_NE(error, nullptr);
  EXPECT_EQ(cli::Run(args, output, error), cli::kExitOk);
  std::fclose(output);
  std::fclose(error);
  std::size_t count = 0;
  for (const auto& item : std::filesystem::directory_iterator(root / "catalog/events")) {
    ASSERT_EQ(item.path().extension(), ".json");
    auto file = OpenCheckpointFile(item.path(), 0);
    ASSERT_TRUE(file);
    auto text = ReadDocument(*file, 65536, 0);
    ASSERT_TRUE(text);
    const auto json = base::json::Parse(*text);
    ASSERT_TRUE(json);
    EXPECT_EQ(json->root().find("kind")->string(), "import");
    EXPECT_EQ(json->root().find("body")->find("variant")->string(), "model");
    ++count;
  }
  EXPECT_EQ(count, 1U);
}
TEST_F(ImportWriterTest, StagedCopiesVerifyButDoNotCreateAnArchiveCatalog) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  const auto bytes = Gguf(Tiny());
  Write(dir_ / "source/llmp-archive.json", ArchiveManifest(bytes));
  auto archive = FindArchiveInput(dir_ / "source/model.gguf");
  ASSERT_TRUE(archive && *archive);
  EXPECT_TRUE((**archive).root.empty());
  auto identities = ArchiveIdentities(**archive, plan->source());
  ASSERT_TRUE(identities);
  auto options = Options();
  options.expected = *identities;
  auto written = WriteArtifact(*plan, options);
  ASSERT_TRUE(written);
  auto artifact = artifact::Artifact::Open(written->path);
  ASSERT_TRUE(artifact);
  EXPECT_TRUE(RecordArchiveImport(**archive, plan->source(), *artifact));
  EXPECT_FALSE(std::filesystem::exists(dir_ / "source/catalog"));
}
TEST_F(ImportWriterTest, ArchiveVariantSubsetsAndMixedContainersNeverPublishOrRecord) {
  const auto root = dir_ / "archive";
  const auto revision = root / "hf/owner/model@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const auto bytes = Gguf(Tiny());
  Write(root / "llmp-archive-root.json", R"({"format":"llmp-archive-root","format_version":1})");
  Write(revision / "model.gguf", bytes);
  for (const std::string other : {"other.gguf", "other.safetensors"}) {
    for (const bool present : {false, true}) {
      if (present) Write(revision / other, bytes);
      Write(revision / "llmp-archive.json",
            ArchiveManifestFiles({{"model.gguf", bytes}, {other, bytes}}, present ? "" : other));
      // Both explicit-file and directory selection must reject the subset.
      for (const auto& selected : {revision, revision / "model.gguf"}) {
        const std::string requested = selected.string(), store = (dir_ / "store").string();
        const std::array<std::string_view, 4> args{"import", requested, "--store", store};
        std::FILE* output = std::tmpfile();
        std::FILE* error = std::tmpfile();
        ASSERT_NE(output, nullptr);
        ASSERT_NE(error, nullptr);
        EXPECT_EQ(cli::Run(args, output, error), cli::kExitFailure) << other << present;
        std::fclose(output);
        std::fclose(error);
        EXPECT_FALSE(std::filesystem::exists(dir_ / "store"));
        EXPECT_FALSE(std::filesystem::exists(root / "catalog"));
      }
    }
  }
}
TEST_F(ImportWriterTest, CompleteArchivedSplitPublishesToNewStoreHierarchy) {
  auto first = Tiny(), second = Tiny();
  const auto total = static_cast<std::int64_t>(first.tensors.size());
  first.tensors.erase(first.tensors.begin() + total / 2, first.tensors.end());
  second.tensors.erase(second.tensors.begin(), second.tensors.begin() + total / 2);
  for (auto* part : {&first, &second}) {
    Value(*part, "split.count", std::int64_t{2});
    Value(*part, "split.no", std::int64_t{part == &first ? 0 : 1});
    Value(*part, "split.tensors.count", total);
  }
  const auto root = dir_ / "archive";
  const auto revision = root / "hf/owner/model@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const std::vector<std::pair<std::string, std::vector<std::byte>>> files{
      {"model-00001-of-00002.gguf", Gguf(first)}, {"model-00002-of-00002.gguf", Gguf(second)}};
  Write(root / "llmp-archive-root.json", R"({"format":"llmp-archive-root","format_version":1})");
  for (const auto& [name, bytes] : files) Write(revision / name, bytes);
  Write(revision / "llmp-archive.json", ArchiveManifestFiles(files));
  const std::string requested = revision.string(), store = (dir_ / "new/deep/store").string();
  const std::array<std::string_view, 4> args{"import", requested, "--store", store};
  std::FILE* output = std::tmpfile();
  std::FILE* error = std::tmpfile();
  ASSERT_NE(output, nullptr);
  ASSERT_NE(error, nullptr);
  ASSERT_EQ(cli::Run(args, output, error), cli::kExitOk);
  std::fclose(output);
  std::fclose(error);
  std::size_t artifacts = 0;
  for (const auto& item : std::filesystem::directory_iterator(store)) {
    if (item.path().filename() == ".staging") continue;
    auto artifact = artifact::Artifact::Open(item.path());
    ASSERT_TRUE(artifact);
    EXPECT_EQ(artifact->sources().size(), 2U);
    ++artifacts;
  }
  EXPECT_EQ(artifacts, 1U);
  EXPECT_FALSE(std::filesystem::is_empty(root / "catalog/events"));
}
// A revision's top-level weights beside another variant in a subdirectory
// (gpt-oss's safetensors beside `original/`): the revision selects the
// top-level variant, the subdirectory its own, and an archive with two
// variants only beneath the selected directory stays ambiguous.
TEST_F(ImportWriterTest, ArchivedDirectorySelectsTheVariantDirectlyInIt) {
  const auto root = dir_ / "archive";
  const auto revision = root / "hf/owner/model@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const auto bytes = Gguf(Tiny());
  const std::vector<std::pair<std::string, std::vector<std::byte>>> files{
      {"model.gguf", bytes}, {"sub/model.gguf", bytes}, {"sub/other.gguf", bytes}};
  Write(root / "llmp-archive-root.json", R"({"format":"llmp-archive-root","format_version":1})");
  for (const auto& [name, payload] : files) Write(revision / name, payload);
  std::string manifest = ArchiveManifestFiles(files);
  const std::string one_variant = R"("variants":[{"id":"model","files":["model.gguf",)"
                                  R"("sub/model.gguf","sub/other.gguf"]}])";
  const auto at = manifest.find(one_variant);
  ASSERT_NE(at, std::string::npos);
  manifest.replace(at, one_variant.size(),
                   R"("variants":[{"id":"top","files":["model.gguf"]},)"
                   R"({"id":"sub","files":["sub/model.gguf"]},)"
                   R"({"id":"other","files":["sub/other.gguf"]}])");
  Write(revision / "llmp-archive.json", manifest);
  auto archive = FindArchiveInput(revision);
  ASSERT_TRUE(archive);
  ASSERT_TRUE(*archive);
  auto top = SelectArchiveSource(**archive, revision);
  ASSERT_TRUE(top) << top.error().reason;
  EXPECT_EQ(*top, (*archive)->revision / "model.gguf");
  EXPECT_FALSE(SelectArchiveSource(**archive, (*archive)->revision / "sub"));
}
TEST_F(ImportWriterTest, DirectoryCreationRefusesMissingArchiveParentsAndBlockingFiles) {
  EXPECT_FALSE(CreateImportDirectory(dir_ / "missing/catalog", false));
  EXPECT_FALSE(std::filesystem::exists(dir_ / "missing"));
  Write(dir_ / "blocking", "regular file");
  EXPECT_FALSE(CreateImportDirectory(dir_ / "blocking/store", true));
  auto plan = Plan();
  ASSERT_TRUE(plan);
  EXPECT_FALSE(WriteArtifact(*plan, Options("blocking/store")));
  EXPECT_TRUE(CreateImportDirectory(dir_ / "nested/child", true));
  EXPECT_TRUE(CreateImportDirectory(dir_ / "nested/child", true));
  EXPECT_TRUE(std::filesystem::is_directory(dir_ / "nested/child"));
}
TEST_F(ImportWriterTest, ArchiveManifestRefusalsDoNotFallBackToUnverifiedImport) {
  const auto bytes = Gguf(Tiny());
  Write(dir_ / "source/model.gguf", bytes);
  const std::string valid = ArchiveManifest(bytes);
  for (const auto& [old_text, new_text] : std::vector<std::pair<std::string, std::string>>{
           {"\"format_version\":1", "\"format_version\":2"},
           {"\"path\":\"model.gguf\"", "\"path\":\"../model.gguf\""},
           {"\"size\":" + std::to_string(bytes.size()), "\"size\":true"},
           {"\"present\":true", "\"present\":1"},
           {"\"files\":[\"model.gguf\"]", "\"files\":[\"missing.gguf\"]"}}) {
    auto text = valid;
    auto at = text.find(old_text);
    ASSERT_NE(at, std::string::npos);
    text.replace(at, old_text.size(), new_text);
    Write(dir_ / "source/llmp-archive.json", text);
    EXPECT_FALSE(FindArchiveInput(dir_ / "source/model.gguf"));
  }
  Write(dir_ / "source/llmp-archive.json", valid);
  auto archive = FindArchiveInput(dir_ / "source/model.gguf");
  ASSERT_TRUE(archive && *archive);
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto& entry = (**archive).files.at("model.gguf");
  entry.present = false;
  EXPECT_FALSE(ArchiveIdentities(**archive, plan->source()));
  entry.present = true;
  ++entry.bytes;
  EXPECT_FALSE(ArchiveIdentities(**archive, plan->source()));
}
// A safetensors variant's weights are the shards its index names: the
// directory's other .safetensors files (ModelOpt's amax calibration files)
// are never read and never required; an index's shard left unread is.
TEST_F(ImportWriterTest, IndexedSafetensorsVariantsIgnoreUnindexedSidecars) {
  const auto revision = dir_ / "staged";
  const std::string index =
      R"({"metadata":{},"weight_map":{"a":"model-00001-of-00002.safetensors",)"
      R"("b":"model-00002-of-00002.safetensors"}})";
  std::vector<std::pair<std::string, std::vector<std::byte>>> files;
  for (const std::string name :
       {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
        "model.safetensors.index.json", "amax.safetensors", "config.json"}) {
    std::vector<std::byte> bytes(16 + name.size(), std::byte{7});
    if (name.ends_with(".index.json"))
      bytes =
          std::vector<std::byte>(reinterpret_cast<const std::byte*>(index.data()),
                                 reinterpret_cast<const std::byte*>(index.data()) + index.size());
    Write(revision / name, bytes);
    files.emplace_back(name, bytes);
  }
  std::ranges::sort(files);  // the manifest lists paths sorted
  Write(revision / "llmp-archive.json", ArchiveManifestFiles(files));
  auto archive = FindArchiveInput(revision);
  ASSERT_TRUE(archive && *archive);
  const auto source_file = [&](const std::string& name) {
    const auto bytes = std::filesystem::file_size(revision / name);
    return SourceFile{.name = name, .path = revision / name, .bytes = bytes, .parsed = {bytes, {}}};
  };
  Checkpoint read{.container = "safetensors"};
  for (const std::string name :
       {"config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
        "model.safetensors.index.json"})
    read.files.push_back(source_file(name));
  EXPECT_TRUE(ArchiveIdentities(**archive, read));
  // Without its index, the sidecar is a weight member the import lacks.
  Checkpoint unindexed = read;
  unindexed.files.pop_back();
  EXPECT_FALSE(ArchiveIdentities(**archive, unindexed));
  // A shard the index names, unread, is still a subset.
  Checkpoint subset = read;
  subset.files.erase(subset.files.begin() + 2);
  EXPECT_FALSE(ArchiveIdentities(**archive, subset));
}
// Indexed safetensors variants admit validated EXL3 unindexed sidecars
// (ngram_embedding.safetensors and mtp*.safetensors) when listed in the
// archive variant and read by ReadCheckpoint, while still rejecting unknown
// unindexed safetensors or missing indexed shards.
TEST_F(ImportWriterTest, IndexedSafetensorsVariantsAdmitValidatedExl3Sidecars) {
  const auto revision = dir_ / "staged-exl3";
  const std::string index =
      R"({"metadata":{},"weight_map":{"a":"model-00001-of-00002.safetensors",)"
      R"("b":"model-00002-of-00002.safetensors"}})";
  std::vector<std::pair<std::string, std::vector<std::byte>>> files;
  for (const std::string name :
       {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
        "model.safetensors.index.json", "ngram_embedding.safetensors", "mtp_fp8.safetensors",
        "amax.safetensors", "config.json"}) {
    std::vector<std::byte> bytes(16 + name.size(), std::byte{9});
    if (name.ends_with(".index.json"))
      bytes =
          std::vector<std::byte>(reinterpret_cast<const std::byte*>(index.data()),
                                 reinterpret_cast<const std::byte*>(index.data()) + index.size());
    Write(revision / name, bytes);
    files.emplace_back(name, bytes);
  }
  std::ranges::sort(files);
  Write(revision / "llmp-archive.json", ArchiveManifestFiles(files));
  auto archive = FindArchiveInput(revision);
  ASSERT_TRUE(archive && *archive);
  const auto source_file = [&](const std::string& name) {
    const auto bytes = std::filesystem::file_size(revision / name);
    return SourceFile{.name = name, .path = revision / name, .bytes = bytes, .parsed = {bytes, {}}};
  };
  Checkpoint base{.container = "safetensors"};
  for (const std::string name :
       {"config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
        "model.safetensors.index.json"})
    base.files.push_back(source_file(name));
  // Indexed shards + ngram_embedding.safetensors sidecar.
  Checkpoint with_ngram = base;
  with_ngram.files.push_back(source_file("ngram_embedding.safetensors"));
  EXPECT_TRUE(ArchiveIdentities(**archive, with_ngram));
  // Indexed shards + ngram_embedding.safetensors + mtp*.safetensors sidecars.
  Checkpoint with_both = with_ngram;
  with_both.files.push_back(source_file("mtp_fp8.safetensors"));
  EXPECT_TRUE(ArchiveIdentities(**archive, with_both));
  // Missing an indexed shard is still rejected even when sidecars are present.
  Checkpoint missing_shard = with_both;
  missing_shard.files.erase(missing_shard.files.begin() + 2);
  EXPECT_FALSE(ArchiveIdentities(**archive, missing_shard));
  // An unrecognized unindexed safetensors file is still rejected.
  Checkpoint bogus = base;
  bogus.files.push_back(source_file("amax.safetensors"));
  EXPECT_FALSE(ArchiveIdentities(**archive, bogus));
}
// A component's import event: every source the checkpoint holds as the
// archive has it, and the only other the caller's named input (its list).
TEST_F(ImportWriterTest, ComponentEventsAdmitOnlyTheCallersNamedSource) {
  const auto root = dir_ / "archive";
  const auto revision = root / "hf/owner/model@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  Write(root / "llmp-archive-root.json", R"({"format":"llmp-archive-root","format_version":1})");
  std::vector<std::pair<std::string, std::vector<std::byte>>> files;
  for (const std::string name : {"config.json", "model.safetensors"}) {
    std::vector<std::byte> bytes(8 + name.size(), std::byte{3});
    Write(revision / name, bytes);
    files.emplace_back(name, bytes);
  }
  Write(revision / "llmp-archive.json", ArchiveManifestFiles(files));
  auto archive = FindArchiveInput(revision);
  ASSERT_TRUE(archive && *archive);
  ASSERT_FALSE((**archive).root.empty());
  Checkpoint source{.container = "safetensors"};
  test::V1Plan plan;
  plan.container = "safetensors";
  plan.sources.clear();
  for (const auto& [name, bytes] : files) {
    source.files.push_back({.name = name,
                            .path = revision / name,
                            .bytes = bytes.size(),
                            .parsed = {bytes.size(), {}}});
    plan.sources.emplace_back(
        name, std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
  }
  plan.sources.emplace_back("ids.txt", "1\n2\n");
  plan.groups = {
      test::V1Group{.kind = artifact::GroupKind::kTable,
                    .resources = {{.name = "token_embd.weight",
                                   .format = {.encoding = format::Encoding::kBF16,
                                              .layout = format::Layout::kDense,
                                              .shape = {.ne = {64, 64, 1, 1}, .rank = 2}}}}}};
  auto published = artifact::Artifact::Open(test::Publish(dir_ / "artifact", test::Render(plan)));
  ASSERT_TRUE(published) << published.error().ToString();
  EXPECT_FALSE(RecordArchiveComponentImport(**archive, source, *published));
  EXPECT_FALSE(RecordArchiveComponentImport(**archive, source, *published, "other.txt"));
  EXPECT_TRUE(RecordArchiveComponentImport(**archive, source, *published, "ids.txt"));
}
TEST_F(ImportWriterTest, ArchivedLinksOutAndUnmanifestedRevisionsRefuse) {
  const auto root = dir_ / "archive";
  Write(root / "llmp-archive-root.json", R"({"format":"llmp-archive-root","format_version":1})");
  const auto bytes = Gguf(Tiny());
  Write(root / "hf/owner/model/model.gguf", bytes);
  EXPECT_FALSE(FindArchiveInput(root / "hf/owner/model/model.gguf"));
  Write(dir_ / "outside/model.gguf", bytes);
  const auto revision = dir_ / "stage";
  Write(revision / "llmp-archive.json", ArchiveManifest(bytes));
  std::filesystem::create_symlink(dir_ / "outside/model.gguf", revision / "model.gguf");
  auto archive = FindArchiveInput(revision / "model.gguf");
  ASSERT_TRUE(archive && *archive);
  auto input = ReadGguf(revision / "model.gguf");
  ASSERT_TRUE(input);
  EXPECT_FALSE(ArchiveIdentities(**archive, *input));
}
TEST_F(ImportWriterTest, CliRequiresExplicitStoreAndValidFunding) {
  std::FILE* output = std::tmpfile();
  std::FILE* error = std::tmpfile();
  ASSERT_NE(output, nullptr);
  ASSERT_NE(error, nullptr);
  const std::array<std::string_view, 2> missing{"import", "model.gguf"};
  EXPECT_EQ(cli::Run(missing, output, error), cli::kExitUsage);
  const std::array<std::string_view, 6> invalid{"import", "model.gguf",     "--store",
                                                "store",  "--metadata-mib", "0"};
  EXPECT_EQ(cli::Run(invalid, output, error), cli::kExitUsage);
  std::fclose(output);
  std::fclose(error);
}
TEST_F(ImportWriterTest, CliTakesTheMtpComponentAndItsDraftHeadOnlyTogether) {
  std::FILE* output = std::tmpfile();
  std::FILE* error = std::tmpfile();
  ASSERT_NE(output, nullptr);
  ASSERT_NE(error, nullptr);
  const std::array<std::string_view, 6> head_alone{"import", "model.gguf",   "--store",
                                                   "store",  "--draft-head", "ids.txt"};
  EXPECT_EQ(cli::Run(head_alone, output, error), cli::kExitUsage);
  const std::array<std::string_view, 6> other{"import", "model.gguf",  "--store",
                                              "store",  "--component", "nosuchstage"};
  EXPECT_EQ(cli::Run(other, output, error), cli::kExitUsage);
  const std::array<std::string_view, 8> twice{"import",      "model.gguf", "--store",     "store",
                                              "--component", "mtp",        "--component", "mtp"};
  EXPECT_EQ(cli::Run(twice, output, error), cli::kExitUsage);
  // Another checkpoint's drafter: refused, nothing published.
  Write(dir_ / "source/model.gguf", Gguf(Tiny()));
  const std::string requested = (dir_ / "source/model.gguf").string();
  const std::string store = (dir_ / "never-created").string();
  const std::array<std::string_view, 6> gguf{"import", requested,     "--store",
                                             store,    "--component", "mtp"};
  EXPECT_EQ(cli::Run(gguf, output, error), cli::kExitFailure);
  EXPECT_EQ(std::ftell(output), 0);
  EXPECT_TRUE(NothingPublished(dir_ / "never-created"));
  std::fclose(output);
  std::fclose(error);
}
TEST_F(ImportWriterTest, CliRefusesIncompleteModelOptWithoutPublishingOrFallingBack) {
  Write(dir_ / "source/model.safetensors", fixtures::Shard({fixtures::E("weight", "F32", {4, 4})}));
  Write(
      dir_ / "source/config.json",
      R"({"model_type":"qwen3_8_flash_next","quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{}}})");
  auto input = ReadCheckpoint(dir_ / "source");
  ASSERT_TRUE(input) << test_support::Failed(input, &Error::ToString).value_or("");
  EXPECT_EQ(input->container, "safetensors");
  EXPECT_EQ(input->architecture, "qwen3_8_flash_next");
  EXPECT_EQ(input->quantization, "modelopt MIXED_PRECISION");
  const std::string store = (dir_ / "never-created").string();
  for (const auto& path : {dir_ / "source", dir_ / "source/model.safetensors"}) {
    const std::string requested = path.string();
    const std::array<std::string_view, 6> args{"import", requested,        "--store",
                                               store,    "--metadata-mib", "512"};
    std::FILE* output = std::tmpfile();
    std::FILE* error = std::tmpfile();
    ASSERT_NE(output, nullptr);
    ASSERT_NE(error, nullptr);
    EXPECT_EQ(cli::Run(args, output, error), cli::kExitFailure);
    EXPECT_EQ(std::ftell(output), 0);
    std::rewind(error);
    std::array<char, 1024> text{};
    const auto count = std::fread(text.data(), 1, text.size(), error);
    EXPECT_GT(count, 0U);
    EXPECT_NE(std::string_view(text.data(), count).find("llmp import:"), std::string_view::npos);
    std::fclose(output);
    std::fclose(error);
    EXPECT_TRUE(NothingPublished(store));
  }
}

// The CLI takes the store's lock before it plans: while another import
// holds it, an import fails at once, naming the lock, and publishes nothing.
TEST_F(ImportWriterTest, CliFailsAtOnceWhileAnotherImportHoldsTheStore) {
  Write(dir_ / "source/model.gguf", Gguf(Tiny()));
  const std::string requested = (dir_ / "source/model.gguf").string();
  const std::string store = (dir_ / "store").string();
  auto held = StoreLock::Acquire(dir_ / "store");
  ASSERT_TRUE(held);
  const std::array<std::string_view, 4> args{"import", requested, "--store", store};
  std::FILE* output = std::tmpfile();
  std::FILE* error = std::tmpfile();
  ASSERT_NE(output, nullptr);
  ASSERT_NE(error, nullptr);
  EXPECT_EQ(cli::Run(args, output, error), cli::kExitFailure);
  EXPECT_EQ(std::ftell(output), 0);
  std::rewind(error);
  std::array<char, 1024> text{};
  const auto count = std::fread(text.data(), 1, text.size(), error);
  EXPECT_NE(std::string_view(text.data(), count).find("another import owns this store"),
            std::string_view::npos);
  EXPECT_TRUE(NothingPublished(dir_ / "store"));
  held = std::unexpected(Error{});  // released
  std::rewind(output);
  EXPECT_EQ(cli::Run(args, output, error), cli::kExitOk);
  EXPECT_GT(std::ftell(output), 0);
  std::fclose(output);
  std::fclose(error);
}

TEST_F(ImportWriterTest, SafetensorsAndConfigReceiptsDescribeExactlyParsedBytes) {
  const auto shard = fixtures::Shard({fixtures::E("weight", "F32", {4, 4})});
  const std::string config = R"({"model_type":"test"})";
  Write(dir_ / "source/model.safetensors", shard);
  Write(dir_ / "source/config.json", config);
  auto checkpoint = ReadSafetensors(dir_ / "source");
  ASSERT_TRUE(checkpoint) << test_support::Failed(checkpoint, &Error::ToString).value_or("");
  for (const auto& file : checkpoint->files) {
    EXPECT_GT(file.parsed.bytes, 0U);
    EXPECT_TRUE(StreamSource(file, 0, [](auto, auto) -> std::expected<void, Error> { return {}; }));
    if (file.name == "config.json") {
      EXPECT_EQ(file.parsed.bytes, config.size());
      EXPECT_EQ(file.parsed.sha256, base::Sha256().Update(config).Finish());
    } else {
      EXPECT_LT(file.parsed.bytes, file.bytes);
      EXPECT_EQ(file.parsed.sha256,
                base::Sha256().Update(std::span(shard).first(file.parsed.bytes)).Finish());
    }
  }
}

// The source adapter remains closed to full pinned ModelOpt geometry. These
// private tiny products exercise only the shared publisher and component spec.
struct PartCase {
  NormalizedPlan plan;
  std::map<std::string, std::vector<std::byte>> expected;
};
class ImportPartWriterTest : public ImportWriterTest {
 protected:
  // `poison`: an undefined block scale (format::ScaleCode) written into
  // one scale byte of every source part of that encoding.
  std::expected<PartCase, Error> Parts(
      std::optional<std::pair<Encoding, std::uint8_t>> poison = std::nullopt,
      std::optional<Encoding> expert = {}) {
    const std::int64_t width = expert ? 256 : 32;
    auto tiny = TinyGemma4(true);
    auto old_tensors = std::move(tiny.tensors);
    tiny.tensors.clear();
    tiny.files[0].bytes = 0;
    for (const auto key : {"embedding_length", "expert_feed_forward_length"})
      Value(tiny, "gemma4." + std::string(key), width);
    Value(tiny, "gemma4.feed_forward_length", width * 2);
    for (const auto key :
         {"attention.key_length", "attention.value_length", "attention.key_length_swa",
          "attention.value_length_swa", "rope.dimension_count", "rope.dimension_count_swa"})
      Value(tiny, "gemma4." + std::string(key), width / 2);
    for (const auto& old : old_tensors) {
      auto dims = old.dims;
      for (std::size_t d = 0; d < dims.size(); ++d) {
        const bool expert_count = (old.experts && d == 2) ||
                                  (old.name.ends_with("ffn_gate_inp.weight") && d == 1) ||
                                  old.name.ends_with("ffn_down_exps.scale");
        if (expert_count) continue;
        if (dims[d] == 8)
          dims[d] = static_cast<std::uint64_t>(width);
        else if (dims[d] == 16)
          dims[d] = static_cast<std::uint64_t>(width * 2);
        else if (dims[d] == 4)
          dims[d] = static_cast<std::uint64_t>(width / 2);
        else if (old.name == "rope_freqs.weight")
          dims[d] = static_cast<std::uint64_t>(width / 4);
      }
      auto format = old.format;
      format.shape = *format::ShapeOf(dims);
      const auto bytes = (*format::PartsOf(format))[0].bytes;
      const auto at = (tiny.files[0].bytes + 31) / 32 * 32;
      tiny.tensors.push_back({.name = old.name,
                              .format = format,
                              .experts = old.experts,
                              .extent = {.offset = at, .bytes = bytes},
                              .dtype = "F32",
                              .dims = dims});
      tiny.files[0].bytes = at + bytes;
    }
    Write(dir_ / "template/model.gguf", Gguf(tiny));
    auto parsed = ReadGguf(dir_ / "template/model.gguf");
    if (!parsed) return std::unexpected(parsed.error());
    auto normalized = Normalize(std::move(*parsed), kFunded);
    if (!normalized) return std::unexpected(normalized.error());
    spec::Source canonical = normalized->canonical();
    canonical.tensors.clear();
    auto spec = normalized->spec();
    Checkpoint source{
        .container = "safetensors", .architecture = "gemma4", .files = {{.name = "weights.bin"}}};
    std::vector<std::byte> bytes((1U << 20U) - 3, std::byte{0});
    const std::string prefix = "part-v1\n";
    std::copy(std::as_bytes(std::span(prefix)).begin(), std::as_bytes(std::span(prefix)).end(),
              bytes.begin());
    std::vector<TensorAssembly> outputs;
    std::vector<SourceDisposition> dispositions;
    std::vector<NormalizedPartBinding> bindings;
    std::vector<PlannedPartFold> folds{{"gdn.value_heads_tiled", {}}};
    std::map<std::string, std::vector<std::byte>> expected;
    std::map<std::string, std::vector<std::pair<std::string, format::PartRole>>> names;
    unsigned seed = 1;
    const auto input = [&](const std::string& name, const format::TensorFormat& format,
                           format::PartRole part, SourceDisposition disposition) {
      const auto extent = format::PartsOf(format)->Find(part)->bytes;
      const auto index = static_cast<std::uint32_t>(source.tensors.size());
      source.tensors.push_back({.name = name,
                                .format = format,
                                .part = part,
                                .extent = {.offset = bytes.size(), .bytes = extent}});
      dispositions.push_back(disposition);
      std::vector<std::byte> payload(static_cast<std::size_t>(extent));
      for (std::size_t i = 0; i < payload.size(); ++i)
        payload[i] = static_cast<std::byte>((seed * 13 + i * 29) % 251);
      ++seed;
      // Block scales hold finite scales, as a checkpoint's (format::ScaleCode).
      const auto scales = format::ScaleBytesOf(format, part);
      if (scales.code != format::ScaleCode::kNone) {
        for (std::byte& b : payload)
          b = static_cast<std::byte>(std::to_integer<unsigned>(b) %
                                     (scales.code == format::ScaleCode::kUe4m3 ? 0x7FU : 0xFFU));
        if (poison && poison->first == format.encoding && payload.size() > 3)
          payload[3] = std::byte{poison->second};
      }
      bytes.insert(bytes.end(), payload.begin(), payload.end());
      bytes.insert(bytes.end(), 7, std::byte{0xB5});
      return std::pair(index, std::move(payload));
    };
    // Put the permuted BF16 weight first physically so the 1 MiB source stream
    // splits it after exactly 3 bytes, independently of numeric output order.
    auto logical = normalized->canonical().tensors;
    // A genuine GDN fragment governs the permutation receipt. The surrounding
    // Gemma-style expert fixture still exercises stacking/gather/scatter paths.
    if (!expert) {
      spec::ComponentRef gdn{.kind = "attention.gdn",
                             .version = 1,
                             .params = {{"a_log", true},
                                        {"conv", std::int64_t{2}},
                                        {"eps", 1e-6},
                                        {"head_dim", std::int64_t{8}},
                                        {"k_heads", std::int64_t{2}},
                                        {"v_heads", std::int64_t{4}}}};
      const auto add_gdn = [&](std::string role, std::initializer_list<std::uint64_t> shape) {
        const auto name = "gdn." + role;
        logical.push_back(
            {.name = name,
             .format = {.encoding = Encoding::kF32,
                        .shape = *format::ShapeOf(std::span(shape.begin(), shape.size()))}});
        gdn.weights.push_back({.role = std::move(role), .tensor = name});
      };
      add_gdn("qkv", {32, 64});
      add_gdn("gate", {32, 32});
      add_gdn("alpha", {32, 4});
      add_gdn("beta", {32, 4});
      add_gdn("a", {4});
      add_gdn("dt_bias", {4});
      add_gdn("conv", {2, 64});
      add_gdn("norm", {8});
      add_gdn("output", {32, 32});
      spec.stages[0].layers[0].components.push_back(std::move(gdn));
      const auto query = std::ranges::find(logical, "gdn.gate", &spec::SourceTensor::name);
      if (query == logical.end()) return std::unexpected(Error{.reason = "missing fixture query"});
      std::rotate(logical.begin(), query, query + 1);
    } else
      folds.clear();
    for (const auto& old : logical) {
      auto format = old.format;
      const bool permute = old.name.starts_with("gdn.") && old.name != "gdn.norm";
      const bool columns =
          old.name == "gdn.a" || old.name == "gdn.dt_bias" || old.name == "gdn.output";
      const bool scalar = old.name == "gdn.a" || old.name == "gdn.dt_bias" ||
                          old.name == "gdn.alpha" || old.name == "gdn.beta";
      const bool qk_prefix = old.name == "gdn.qkv" || old.name == "gdn.conv";
      const bool quant_experts = old.name == "blk.0.ffn_gate_up_exps.weight";
      const bool quant_dense = old.name == "blk.0.ffn_gate.weight";
      const bool quant_mx = old.name == "blk.0.ffn_up.weight" || old.name == "gdn.qkv";
      if (old.name == "gdn.gate") format.encoding = Encoding::kBF16;
      if (quant_experts || quant_dense) {
        format.encoding = Encoding::kNvfp4;
        format.layout = format::Layout::kSplit;
        format.params = {.tensor_scale = quant_dense || expert.has_value()};
        if (quant_experts && expert) format.stacked = 2;
        if (quant_experts && expert == Encoding::kFitqTrellis) {
          format.encoding = *expert;
          format.layout = format::Layout::kFitqTiles;
          format.params = {.fitq_code = format::FitqCode::kFq4p5,
                           .fitq_scale = format::AffineScale::kF32,
                           .rot_in = 128,
                           .rot_out = 128,
                           .unit_bits = 0x3DFCE181U,
                           .fitq_input_major = true};
        }
        if (quant_experts && expert == Encoding::kExl3Trellis) {
          format.encoding = *expert;
          format.layout = format::Layout::kExl3Tiles;
          format.params = {.k_bits = 4, .codebook = format::Codebook::k3Inst};
        }
      }
      if (quant_mx) {
        format.encoding = Encoding::kMxfp8;
        format.layout = format::Layout::kSplit;
        format.params = {};
      }
      TensorAssembly assembly{.name = old.name, .format = format};
      if (permute) {
        auto permutation =
            HeadPermutationPlan::Make(format, columns ? HeadAxis::kColumns : HeadAxis::kRows, 2, 4,
                                      scalar ? 1 : 8, qk_prefix ? 32 : 0);
        if (!permutation) return std::unexpected(permutation.error());
        assembly.permutation = *permutation;
        folds[0].outputs.push_back(static_cast<std::uint32_t>(outputs.size()));
      }
      const auto format_parts = format::PartsOf(format);
      if (!format_parts) return std::unexpected(Error{.reason = "fixture part geometry"});
      for (const auto& part : format_parts->parts()) {
        const auto name = (quant_experts || quant_dense || quant_mx)
                              ? old.name + "." + std::string(format::PartRoleName(part.role))
                              : old.name;
        bindings.push_back({static_cast<std::uint32_t>(outputs.size()), part.role});
        canonical.tensors.push_back(
            {.name = name, .format = format, .part = part.role, .experts = old.experts});
        names[old.name].push_back({name, part.role});
        PartAssembly member{.part = part.role,
                            .kind = quant_dense && part.role == format::PartRole::kTensorScale
                                        ? PartAssemblyKind::kSharedTensorScale
                                        : PartAssemblyKind::kCopy};
        auto& wanted = expected[name];
        if (quant_experts && !expert) {
          member.kind = PartAssemblyKind::kMatrices;
          auto slice = format;
          slice.shape.rank = 2;
          slice.shape.ne[2] = 1;
          std::array<std::vector<std::byte>, 4> payloads;
          member.sources.resize(4);
          // Physical source order is the reverse of the declared numeric gather.
          for (std::uint32_t e = 4; e > 0; --e) {
            auto [index, payload] =
                input(name + ".expert" + std::to_string(e - 1), slice, part.role, {});
            member.sources[e - 1] = index;
            payloads[e - 1] = std::move(payload);
          }
          for (const auto& payload : payloads)
            wanted.insert(wanted.end(), payload.begin(), payload.end());
        } else if (quant_dense && part.role != format::PartRole::kTensorScale) {
          // The one shared tensor scale belongs to a two-shard row gather;
          // whole single-source copies use kCopy for every part.
          member.kind = PartAssemblyKind::kRows;
          auto slice = format;
          slice.shape.ne[1] /= 2;
          std::array<std::vector<std::byte>, 2> payloads;
          member.sources.resize(2);
          for (std::uint32_t shard = 2; shard > 0; --shard) {
            auto [index, payload] =
                input(name + ".row" + std::to_string(shard - 1), slice, part.role, {});
            member.sources[shard - 1] = index;
            payloads[shard - 1] = std::move(payload);
          }
          for (const auto& payload : payloads)
            wanted.insert(wanted.end(), payload.begin(), payload.end());
        } else {
          auto [index, payload] = input(name, format, part.role, {});
          member.sources.push_back(index);
          wanted = std::move(payload);
          if (permute) {
            const auto original = wanted;
            // Independent oracle: groups [0,1] [2,3] become [0,2,1,3].
            // Preserve Q/K prefix rows; column permutations repeat per row.
            const auto rows = columns ? (format.shape.rank == 1 ? 1U : format.shape.ne[1]) : 1U;
            const auto row_bytes = wanted.size() / rows;
            const auto prefix_bytes = qk_prefix ? wanted.size() / 2 : 0;
            const auto head_bytes = (row_bytes - prefix_bytes) / 4;
            for (std::size_t row = 0; row < rows; ++row)
              for (std::size_t destination = 0; destination < 4; ++destination) {
                constexpr std::array<std::size_t, 4> order{0, 2, 1, 3};
                const auto begin = row * row_bytes + prefix_bytes;
                std::copy_n(
                    original.begin() +
                        static_cast<std::ptrdiff_t>(begin + order[destination] * head_bytes),
                    head_bytes,
                    wanted.begin() + static_cast<std::ptrdiff_t>(begin + destination * head_bytes));
              }
          }
        }
        assembly.parts.push_back(std::move(member));
      }
      outputs.push_back(std::move(assembly));
    }
    const auto rebind = [&](spec::ComponentRef& component) {
      std::vector<spec::WeightBinding> weights;
      for (const auto& binding : component.weights)
        for (const auto& [name, part] : names.at(binding.tensor)) {
          auto changed = binding;
          changed.tensor = name;
          changed.part = part;
          weights.push_back(std::move(changed));
        }
      component.weights = std::move(weights);
    };
    for (auto& stage : spec.stages) {
      if (!expert) stage.folds.push_back("gdn.value_heads_tiled");
      if (stage.embedding) rebind(*stage.embedding);
      if (stage.stream.mixing) rebind(*stage.stream.mixing);
      for (auto& side : stage.side) rebind(side.source);
      for (auto& layer : stage.layers)
        for (auto& component : layer.components) rebind(component);
      if (stage.heads.final_norm) rebind(*stage.heads.final_norm);
      if (stage.heads.output) rebind(*stage.heads.output);
      for (auto& component : stage.heads.mtp) rebind(component);
    }
    spec::Canonicalize(spec);
    std::array<SemanticReceipt, 3> semantic{};
    for (std::size_t i = 0; i < semantic.size(); ++i) {
      const auto elements = i == 2 ? 66U : 2U;
      const std::array<std::uint64_t, 1> ne{elements};
      const format::TensorFormat format{.encoding = Encoding::kF32, .shape = *format::ShapeOf(ne)};
      auto [index, payload] =
          input("semantic." + std::to_string(i), format, format::PartRole::kData,
                {.kind = SourceDispositionKind::kSemantic, .rule = 1});
      semantic[i] = {index, source.tensors[index].extent, base::Sha256().Update(payload).Finish()};
    }
    Write(dir_ / "parts/weights.bin", bytes);
    auto opened = OpenCheckpointFile(dir_ / "parts/weights.bin", 0);
    if (!opened) return std::unexpected(opened.error());
    source.files[0] = {.name = "weights.bin",
                       .path = opened->path,
                       .bytes = opened->bytes,
                       .device = opened->device,
                       .inode = opened->inode,
                       .parsed = {prefix.size(), base::Sha256().Update(prefix).Finish()}};
    auto cost = IndexedPartPlan::Bound(source, outputs);
    if (!cost) return std::unexpected(cost.error());
    auto parts = IndexedPartPlan::Make(std::move(source), outputs, dispositions, *cost);
    if (!parts) return std::unexpected(parts.error());
    return PartCase{test_support::PartPublicationFixture::Make(
                        std::move(*parts), std::move(canonical), std::move(spec),
                        std::move(bindings), semantic, std::move(folds)),
                    std::move(expected)};
  }
};

TEST_F(ImportPartWriterTest, ExpertBandsReplicateSmallPartsAndPruneHalf) {
  for (auto encoding : {Encoding::kNvfp4, Encoding::kExl3Trellis, Encoding::kFitqTrellis}) {
    SCOPED_TRACE(static_cast<int>(encoding));
    auto fixture = Parts({}, encoding);
    ASSERT_TRUE(fixture) << fixture.error().ToString();
    auto result = WriteArtifact(fixture->plan, Options());
    ASSERT_TRUE(result) << result.error().ToString();
    auto opened = artifact::Artifact::Open(result->path);
    ASSERT_TRUE(opened) << opened.error().ToString();
    bool replicated = false;
    for (std::uint32_t i = 0; i < opened->expert_arrays().size(); ++i) {
      const auto& a = opened->expert_arrays()[i];
      if (a.format->encoding != encoding) continue;
      replicated |=
          a.part == format::PartRole::kTensorScale || a.part == format::PartRole::kInputSigns;
      for (unsigned e = 0; e < a.count; ++e) {
        auto place = opened->SlicePlacement(i, e);
        ASSERT_TRUE(place);
        ASSERT_FALSE(opened->BandRuns(place->group).empty()) << a.name;
        std::vector<std::byte> actual(a.slice_bytes.value());
        ReadPlaced(*opened, result->path, *place, actual);
        EXPECT_TRUE(std::ranges::equal(
            actual,
            std::span(fixture->expected.at(a.name)).subspan(e * actual.size(), actual.size())));
      }
    }
    EXPECT_TRUE(replicated);
    planner::Topology topology{.devices = {{0, UINT64_MAX}, {1, UINT64_MAX}},
                               .links = {{1, 0, 25e9, 2e-6}}};
    auto options = Options("pruned");
    options.topology = &topology;
    options.rank = 1;
    options.placement = "tp2";
    auto subset = PruneArtifact(result->path, options);
    ASSERT_TRUE(subset) << subset.error().ToString();
    auto local = artifact::Artifact::Open(subset->path);
    ASSERT_TRUE(local);
    std::uint64_t all = 0, kept = 0;
    for (std::size_t i = 0; i < local->cells().size(); ++i) {
      const auto& cell = local->cells()[i];
      if (!cell.expert_half || cell.layer != 0) continue;
      auto bytes = local->shards()[i].data_bytes.value();
      all += bytes;
      if (local->Covered(i)) kept += bytes;
    }
    EXPECT_GT(all, 0U);
    EXPECT_EQ(kept * 2, all);
  }
}
TEST_F(ImportPartWriterTest, PermutationMultipartAndWholeExpertScatterAreExact) {
  auto fixture = Parts();
  ASSERT_TRUE(fixture) << test_support::Failed(fixture, &Error::ToString).value_or("");
  auto result = WriteArtifact(fixture->plan, Options());
  ASSERT_TRUE(result) << test_support::Failed(result, &Error::ToString).value_or("");
  auto opened = artifact::Artifact::Open(result->path);
  ASSERT_TRUE(opened);
  auto stored = spec::StoredSpec(*opened);
  ASSERT_TRUE(stored);
  EXPECT_EQ(*stored, fixture->plan.spec());
  ASSERT_EQ(opened->folds().size(), 1U);
  EXPECT_EQ(opened->folds()[0].name, "gdn.value_heads_tiled");
  EXPECT_EQ(opened->folds()[0].tensors,
            (std::vector<std::string>{"gdn.a", "gdn.alpha", "gdn.beta", "gdn.conv", "gdn.dt_bias",
                                      "gdn.gate", "gdn.output", "gdn.qkv.block_scales",
                                      "gdn.qkv.codes"}));
  std::size_t total = 0;
  const auto compare = [&](std::string_view name, std::uint64_t offset,
                           const artifact::Placement& place) {
    std::vector<std::byte> actual(static_cast<std::size_t>(place.bytes.value()));
    ASSERT_NO_FATAL_FAILURE(ReadPlaced(*opened, result->path, place, actual));
    const auto& expected = fixture->expected.at(std::string(name));
    ASSERT_LE(offset + actual.size(), expected.size());
    EXPECT_TRUE(std::ranges::equal(
        actual, std::span(expected).subspan(static_cast<std::size_t>(offset), actual.size())))
        << name;
    total += actual.size();
  };
  for (std::size_t i = 0; i < opened->resources().size(); ++i) {
    auto placement = opened->ResourcePlacement(static_cast<std::uint32_t>(i));
    ASSERT_TRUE(placement);
    compare(opened->resources()[i].name, 0, *placement);
  }
  for (std::size_t i = 0; i < opened->expert_arrays().size(); ++i)
    for (std::uint32_t expert = 0; expert < opened->expert_arrays()[i].count; ++expert) {
      auto placement = opened->SlicePlacement(static_cast<std::uint32_t>(i), expert);
      ASSERT_TRUE(placement);
      compare(opened->expert_arrays()[i].name,
              expert * opened->expert_arrays()[i].slice_bytes.value(), *placement);
    }
  std::size_t expected_bytes = 0;
  for (const auto& [name, payload] : fixture->expected) expected_bytes += payload.size();
  EXPECT_EQ(total, expected_bytes);
  auto again = WriteArtifact(fixture->plan, Options());
  ASSERT_TRUE(again);
  EXPECT_TRUE(again->reused);
  EXPECT_EQ(again->id, result->id);
}
TEST_F(ImportPartWriterTest, SemanticMutationAndUnfundedOrMalformedOwnersCannotPublish) {
  for (const int mutation : {0, 1, 2, 3, 4, 5, 6}) {
    SCOPED_TRACE(mutation);
    auto fixture = Parts();
    ASSERT_TRUE(fixture) << test_support::Failed(fixture, &Error::ToString).value_or("");
    auto options = Options("bad" + std::to_string(mutation));
    if (mutation == 0) options.metadata_bytes = 0;
    if (mutation == 1) test_support::PartPublicationFixture::WrongBinding(fixture->plan);
    if (mutation == 2) test_support::PartPublicationFixture::MissingSemantic(fixture->plan);
    if (mutation == 3) test_support::PartPublicationFixture::WrongSpec(fixture->plan);
    if (mutation == 5) test_support::PartPublicationFixture::WrongFoldStage(fixture->plan);
    if (mutation == 6) test_support::PartPublicationFixture::DuplicateFoldOutput(fixture->plan);
    if (mutation == 4) {
      const auto& source = fixture->plan.parts().source();
      const auto& receipt = fixture->plan.semantic()[0];
      std::fstream file(source.files[receipt.extent.file].path,
                        std::ios::in | std::ios::out | std::ios::binary);
      ASSERT_TRUE(file);
      file.seekg(static_cast<std::streamoff>(receipt.extent.offset));
      const auto original = file.get();
      ASSERT_NE(original, std::char_traits<char>::eof());
      file.seekp(static_cast<std::streamoff>(receipt.extent.offset));
      file.put(static_cast<char>(original ^ 1));
      file.close();
    }
    const auto result = WriteArtifact(fixture->plan, options);
    EXPECT_FALSE(result);
    if (mutation != 4) EXPECT_FALSE(std::filesystem::exists(options.store));
    if (std::filesystem::exists(options.store))
      for (const auto& entry : std::filesystem::directory_iterator(options.store))
        EXPECT_EQ(entry.path().filename(), ".staging");
  }
}
// A block scale that readers decode apart (NVFP4's UE4M3 past 0x7E, an
// E8M0 0xFF: format::ScaleCode) is refused as it streams; nothing publishes.
TEST_F(ImportPartWriterTest, UndefinedBlockScalesCannotPublish) {
  for (const auto& [encoding, byte] :
       std::vector<std::pair<Encoding, std::uint8_t>>{{Encoding::kNvfp4, 0x7F},
                                                      {Encoding::kNvfp4, 0x80},
                                                      {Encoding::kNvfp4, 0xFF},
                                                      {Encoding::kMxfp8, 0xFF}}) {
    SCOPED_TRACE(std::format("{} {:#04x}", format::Info(encoding).name, byte));
    auto fixture = Parts(std::pair(encoding, byte));
    ASSERT_TRUE(fixture) << test_support::Failed(fixture, &Error::ToString).value_or("");
    auto options = Options(std::format("scale{}{}", static_cast<int>(encoding), byte));
    const auto result = WriteArtifact(fixture->plan, options);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().rule, Rule::kQuantization) << result.error().ToString();
    EXPECT_EQ(result.error().kind, ItemKind::kByte);
    if (std::filesystem::exists(options.store))
      for (const auto& entry : std::filesystem::directory_iterator(options.store))
        EXPECT_EQ(entry.path().filename(), ".staging");
  }
  // The finite extremes publish.
  for (const auto& [encoding, byte] : std::vector<std::pair<Encoding, std::uint8_t>>{
           {Encoding::kNvfp4, 0x7E}, {Encoding::kMxfp8, 0xFE}, {Encoding::kNvfp4, 0x00}}) {
    SCOPED_TRACE(std::format("{} {:#04x}", format::Info(encoding).name, byte));
    auto fixture = Parts(std::pair(encoding, byte));
    ASSERT_TRUE(fixture);
    const auto result = WriteArtifact(
        fixture->plan, Options(std::format("fine{}{}", static_cast<int>(encoding), byte)));
    EXPECT_TRUE(result) << test_support::Failed(result, &Error::ToString).value_or("");
  }
}
TEST_F(ImportWriterTest, QwenSideTablePlacementAndCompleteExpertCoverageAreFundedBeforeEffects) {
  std::optional<NormalizedPlan> plan;
  ExpectPlacementFundedBeforeEffects(test_support::Qwen38GgufCheckpoint(),
                                     {.copies = 1224U,
                                      .destinations = 1224U + 48U * 3U * 511U,
                                      // resident embedding and independently paged side table
                                      .tables = 2U,
                                      .globals = 0U,  // residual.hc mixing has no weights
                                      .layers = 48U,
                                      .heads = 1U,
                                      .expert_groups = 48U * 512U,
                                      // embedding plus side.ngram, unchanged encoding
                                      .row_tables = 2U},
                                     "qwen-unfunded", plan);
  ASSERT_TRUE(plan);
  // With placement funded the synthetic source still cannot publish: it has
  // no parsed file receipt. The writer refuses before creating a destination.
  const auto destination = dir_ / "qwen-unfunded";
  const auto layout = publication_detail::InspectPlacement(*plan, std::uint64_t{2} << 30U);
  ASSERT_TRUE(layout);
  const auto written = WriteArtifact(
      *plan, {.store = destination, .build = "test", .metadata_bytes = layout->metadata_bytes});
  ASSERT_FALSE(written);
  EXPECT_EQ(written.error().reason, "a parsed source lacks a valid identity receipt");
  EXPECT_FALSE(std::filesystem::exists(destination));
}

TEST_F(ImportWriterTest, Dsv4HashTablesHaveExclusiveGroupsAndCompleteExpertSlices) {
  std::optional<NormalizedPlan> plan;
  ExpectPlacementFundedBeforeEffects(test_support::Dsv4GgufCheckpoint(),
                                     {.copies = 1328U,
                                      .destinations = 1328U + 43U * 3U * 255U,
                                      .tables = 4U,
                                      .globals = 0U,
                                      .layers = 43U,
                                      .heads = 1U,
                                      .expert_groups = 43U * 256U,
                                      .row_tables = 4U},
                                     "dsv4-unfunded", plan);
}

TEST_F(ImportWriterTest, PlacementAcceptsTheReaderShardCountBeyond256Files) {
  auto input = Tiny();
  for (std::size_t i = 0; i < 300; ++i) {
    SourceFile file{.name = std::format("shard-{}.gguf", i),
                    .path = std::format("/tmp/llmp-import-shard-{}.gguf", i),
                    .bytes = i == 0 ? input.files[0].bytes : 0,
                    .inode = i + 1};
    if (i == 0)
      input.files[0] = std::move(file);
    else
      input.files.push_back(std::move(file));
  }
  Value(input, "split.no", std::int64_t{0});
  Value(input, "split.count", std::int64_t{300});
  auto plan = Normalize(input, kFunded);
  ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
  auto placement = publication_detail::InspectPlacement(*plan, std::uint64_t{1} << 30U);
  ASSERT_TRUE(placement) << test_support::Failed(placement, &Error::ToString).value_or("");
  EXPECT_EQ(plan->source().files.size(), 300U);
  input.files.resize(kMaxSourceFiles + 1);
  EXPECT_FALSE(NormalizationBound(input));
}

TEST_F(ImportWriterTest, Qwen2PlacementAndCompleteLayerCoverageAreFundedBeforeEffects) {
  std::optional<NormalizedPlan> plan;
  ExpectPlacementFundedBeforeEffects(test_support::Qwen2GgufCheckpoint(),
                                     {.copies = 291U,
                                      .destinations = 291U,
                                      .tables = 1U,
                                      .globals = 0U,
                                      .layers = 24U,
                                      .heads = 1U,
                                      .expert_groups = 0U,
                                      .row_tables = 1U},
                                     "qwen2-unfunded", plan);
}

TEST_F(ImportWriterTest, Qwen2Exl3PlacementAndMultipartCopyCoverageAreFundedBeforeEffects) {
  for (const bool rate_4_5 : {false, true}) {
    SCOPED_TRACE(rate_4_5 ? "4.5 bpw" : "4.0 bpw");
    std::optional<NormalizedPlan> plan;
    ExpectPlacementFundedBeforeEffects(test_support::Qwen2Exl3Checkpoint(rate_4_5),
                                       {.copies = 798U,
                                        .destinations = 798U,
                                        .tables = 1U,
                                        .globals = 0U,
                                        .layers = 24U,
                                        .heads = 1U,
                                        .expert_groups = 0U,
                                        .row_tables = 1U},
                                       rate_4_5 ? "qwen2-exl3-45" : "qwen2-exl3-40", plan);
  }
}

TEST_F(ImportWriterTest, CompositionPublicationAndReuse) {
  auto plan = Plan();
  ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
  auto written = WriteArtifact(*plan, Options());
  ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
  const std::string art_id = written->id;

  const std::string meta_bytes = R"({"beta_start": 0.00085, "beta_end": 0.012})";
  Write(dir_ / "source/scheduler_config.json", meta_bytes);
  auto meta_file = OpenCheckpointFile(dir_ / "source/scheduler_config.json", 0);
  ASSERT_TRUE(meta_file);

  CompositionWriteOptions opts{
      .store = dir_ / "store",
      .build = "test",
      .architecture = "QwenImage21Pipeline",
      .components =
          {
              {.role = "text_encoder",
               .artifact = art_id,
               .architecture = "Qwen2_5_VLForConditionalGeneration"},
              {.role = "transformer",
               .artifact = art_id,
               .architecture = "QwenImageTransformer2DModel"},
          },
      .files =
          {
              {.name = "scheduler/scheduler_config.json",
               .path = dir_ / "source/scheduler_config.json",
               .bytes = static_cast<std::uint64_t>(meta_bytes.size()),
               .device = meta_file->device,
               .inode = meta_file->inode},
          },
  };

  auto comp = WriteComposition(opts);
  ASSERT_TRUE(comp) << test_support::Failed(comp, &Error::ToString).value_or("");
  EXPECT_FALSE(comp->reused);
  EXPECT_FALSE(comp->id.empty());

  auto opened = artifact::OpenComposition(comp->path, comp->id);
  ASSERT_TRUE(opened) << opened.error().ToString();
  EXPECT_EQ(opened->architecture(), "QwenImage21Pipeline");
  EXPECT_EQ(opened->components().size(), 2U);
  EXPECT_EQ(opened->components()[0].role, "text_encoder");
  EXPECT_EQ(opened->components()[1].role, "transformer");
  auto meta = opened->Metadata("scheduler/scheduler_config.json");
  ASSERT_TRUE(meta.has_value());
  EXPECT_EQ(*meta, meta_bytes);

  // A composition keeps the spec it is given as its spec.json (D-113): the
  // image family's, whose stages count its three components; refused
  // where a stage names a component it does not have.
  {
    const auto& family = test_support::QwenImage().spec;
    auto two = opts;
    two.store = dir_ / "spec-store";
    two.spec = family;
    EXPECT_FALSE(WriteComposition(two));
    auto three = two;
    three.components.push_back(
        {.role = "vae", .artifact = art_id, .architecture = "AutoencoderKLQwenImage21"});
    auto kept = WriteComposition(three);
    ASSERT_TRUE(kept) << test_support::Failed(kept, &Error::ToString).value_or("");
    EXPECT_NE(kept->id, comp->id);
    auto reopened = artifact::OpenComposition(kept->path, kept->id);
    ASSERT_TRUE(reopened) << reopened.error().ToString();
    ASSERT_TRUE(reopened->spec_json().has_value());
    EXPECT_EQ(*reopened->spec_json(), spec::ToJson(family));
  }

  // Re-publishing detects reuse
  auto again = WriteComposition(opts);
  ASSERT_TRUE(again) << test_support::Failed(again, &Error::ToString).value_or("");
  EXPECT_TRUE(again->reused);
  EXPECT_EQ(again->id, comp->id);

  // Refusal: unsorted components
  auto unsorted_opts = opts;
  std::swap(unsorted_opts.components[0], unsorted_opts.components[1]);
  EXPECT_FALSE(WriteComposition(unsorted_opts));

  // Refusal: expected archive identity mismatch
  auto bad_expected_opts = opts;
  const std::array<std::optional<base::Sha256Digest>, 1> bad_digest{base::Sha256Digest{}};
  bad_expected_opts.expected = bad_digest;
  EXPECT_FALSE(WriteComposition(bad_expected_opts));
}

TEST_F(ImportWriterTest, CompositionKeepsScopedDuplicatesAndAuthenticatesFileIdentity) {
  std::vector<SourceFile> files;
  for (const auto role : {"tokenizer", "tokenizer_2"}) {
    const auto path = dir_ / "source" / role / "tokenizer.json";
    Write(path, std::string(role));
    auto opened = OpenCheckpointFile(path, files.size());
    ASSERT_TRUE(opened);
    files.push_back({.name = std::string(role) + "/tokenizer.json",
                     .path = opened->path,
                     .bytes = opened->bytes,
                     .device = opened->device,
                     .inode = opened->inode,
                     .parsed = {opened->bytes, base::Sha256().Update(role).Finish()}});
  }
  CompositionWriteOptions options{.store = dir_ / "store",
                                  .build = "test",
                                  .architecture = "Pipeline",
                                  .components = {{.role = "text_encoder",
                                                  .artifact = std::string(64, 'a'),
                                                  .architecture = "Text"}},
                                  .files = files};
  auto written = WriteComposition(options);
  ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
  auto opened = artifact::OpenComposition(written->path);
  ASSERT_TRUE(opened) << test_support::Failed(opened, &artifact::Error::ToString).value_or("");
  EXPECT_EQ(opened->format_version(), 2U);
  EXPECT_EQ(opened->Metadata("tokenizer/tokenizer.json"), "tokenizer");
  EXPECT_EQ(opened->Metadata("tokenizer_2/tokenizer.json"), "tokenizer_2");
  options.build = "another-commit";
  auto reused = WriteComposition(options);
  ASSERT_TRUE(reused);
  EXPECT_EQ(reused->id, written->id);
  EXPECT_TRUE(reused->reused);
  auto unsafe = files;
  unsafe[0].name = "../tokenizer.json";
  EXPECT_FALSE(ValidateCompositionFiles(unsafe));
  unsafe = files;
  unsafe[0].name = "tokenizer/nested/tokenizer.json";
  EXPECT_FALSE(ValidateCompositionFiles(unsafe));
  unsafe = files;
  unsafe.push_back(unsafe.front());
  EXPECT_FALSE(ValidateCompositionFiles(unsafe));
  // A parsed file can also change in place without changing its inode or size.
  Write(files[0].path, "different");
  auto changed = WriteComposition(options);
  ASSERT_FALSE(changed);
  EXPECT_EQ(changed.error().reason, "parsed source bytes changed before streaming");
  Write(files[0].path, "tokenizer");
  // Replacement of identical length is a different file, even before hashing.
  const auto replacement = dir_ / "replacement";
  Write(replacement, "different");
  std::filesystem::rename(replacement, files[0].path);
  EXPECT_FALSE(WriteComposition(options));
}

TEST_F(ImportWriterTest, PlainUtf8SourceNamesAreJsonQuotedAndUnsafeNamesFailAtRead) {
  Write(dir_ / "source/model \"café\".gguf", Gguf(Tiny()));
  auto input = ReadGguf(dir_ / "source/model \"café\".gguf");
  ASSERT_TRUE(input);
  auto plan = Normalize(std::move(*input), kFunded);
  ASSERT_TRUE(plan);
  auto written = WriteArtifact(*plan, Options());
  ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
  auto opened = artifact::Artifact::Open(written->path);
  ASSERT_TRUE(opened) << test_support::Failed(opened, &artifact::Error::ToString).value_or("");
  EXPECT_EQ(opened->sources()[0].name, "model \"café\".gguf");
  Write(dir_ / "source/bad\nname.gguf", Gguf(Tiny()));
  EXPECT_FALSE(ReadGguf(dir_ / "source/bad\nname.gguf"));
}

TEST_F(ImportWriterTest, ImageComponentMetadataPreservesF16AndBf16VaeWeights) {
  const auto& family = test_support::QwenImage();
  const auto tensors = model::VaeDecoderTensors(family.profile.vae, family.mapping->names.vae);
  auto built = test_support::QwenImageVaeGraph(family.profile, 64, 64);
  ASSERT_TRUE(built) << test_support::Failed(built).value_or("");
  for (const auto encoding : {Encoding::kF16, Encoding::kBF16}) {
    Checkpoint component{
        .role = "vae", .container = "safetensors", .architecture = "AutoencoderKLQwenImage21"};
    component.files.push_back({.name = "vae.safetensors", .path = "/tmp/vae.safetensors"});
    for (const auto& tensor : tensors) {
      format::Shape shape;
      shape.rank = static_cast<std::uint8_t>(tensor.shape.size());
      for (std::size_t d = 0; d < tensor.shape.size(); ++d)
        shape.ne[d] = tensor.shape[tensor.shape.size() - d - 1];
      const auto format = ir::Dense(encoding, shape);
      const auto bytes = format::PartsOf(format)->Find(format::PartRole::kData)->bytes;
      component.tensors.push_back({.name = tensor.name,
                                   .format = format,
                                   .extent = {.offset = component.files[0].bytes, .bytes = bytes},
                                   .dtype = encoding == Encoding::kF16 ? "F16" : "BF16",
                                   .dims = tensor.shape});
      component.files[0].bytes += bytes;
    }
    auto planned = image_pipeline_detail::PlanComponent(component, tensors, {}, built->spec, {});
    ASSERT_TRUE(planned) << test_support::Failed(planned, &Error::ToString).value_or("");
    EXPECT_EQ(planned->canonical.tensors.size(), tensors.size());
    for (const auto& tensor : planned->canonical.tensors)
      EXPECT_EQ(tensor.format.encoding, encoding);
    EXPECT_EQ(planned->spec, built->spec);
  }
}

TEST_F(ImportWriterTest, ImageComponentPreservesGgmlQ4KFormatAndLogicalShape) {
  const std::array<std::uint64_t, 2> dimensions{256, 256};
  const auto shape = *format::ShapeOf(dimensions);
  const format::TensorFormat encoded{
      .encoding = Encoding::kQ4_K, .layout = format::Layout::kGgmlBlocks, .shape = shape};
  const auto part = format::PartsOf(encoded)->Find(format::PartRole::kData);
  ASSERT_TRUE(part);
  Checkpoint component{
      .role = "transformer", .container = "gguf", .architecture = "QwenImage21Transformer2DModel"};
  component.files.push_back({.name = "model.gguf", .path = "/tmp/model.gguf"});
  component.tensors.push_back({.name = "projection.weight",
                               .format = encoded,
                               .extent = {.bytes = part->bytes},
                               .dtype = "q4_k",
                               .dims = {256, 256}});
  component.files[0].bytes = part->bytes;
  spec::Stage stage{.name = "denoiser", .role = spec::StageRole::kDenoiser};
  stage.stream.width = 256;
  spec::ComponentRef projection{.kind = "projection.spatial",
                                .params = {{"in_channels", std::int64_t{256}},
                                           {"out_channels", std::int64_t{256}},
                                           {"gelu", false}},
                                .weights = {{.role = "weight", .tensor = "projection.weight"}}};
  spec::Layer layer;
  layer.components.push_back(std::move(projection));
  stage.layers.push_back(std::move(layer));
  spec::ModelSpec component_spec{.pipeline = spec::PipelineKind::kImage,
                                 .stages = {std::move(stage)}};
  spec::Canonicalize(component_spec);
  const std::array expected{
      model::ImageTensor{.name = "projection.weight", .dtype = {}, .shape = {256, 256}}};

  auto planned = image_pipeline_detail::PlanComponent(component, expected, {}, component_spec, {});
  ASSERT_TRUE(planned) << test_support::Failed(planned, &Error::ToString).value_or("");
  ASSERT_EQ(planned->canonical.tensors.size(), 1U);
  EXPECT_EQ(planned->canonical.tensors[0].format, encoded);
}

TEST_F(ImportWriterTest, ImageComponentWidensAnF32OnlyParameterExactlyAndLeavesOthersAlone) {
  // One norm.rms weight (every role of it reads F32 only: f32_read) and
  // one projection kernel (BF16 stays): RE-088's image component widening.
  constexpr std::array<std::uint16_t, 4> scale{0x3f80, 0xbf00, 0x0000, 0x7f7f};  // 1, -.5, 0, max
  std::array<std::byte, 8 + 32> payload{};
  for (std::size_t i = 0; i < scale.size(); ++i) {
    payload[2 * i] = static_cast<std::byte>(scale[i] & 0xffU);
    payload[(2 * i) + 1] = static_cast<std::byte>(scale[i] >> 8U);
  }
  for (std::size_t i = 8; i < payload.size(); ++i) payload[i] = static_cast<std::byte>(i);
  const auto source_path = dir_ / "widen/source.safetensors";
  Write(source_path, payload);
  struct stat status{};
  ASSERT_EQ(::stat(source_path.c_str(), &status), 0);
  const auto vector_shape = *format::ShapeOf(std::array<std::uint64_t, 1>{4});
  const auto matrix_shape = *format::ShapeOf(std::array<std::uint64_t, 2>{4, 4});
  const auto vector_format = ir::Dense(Encoding::kBF16, vector_shape);
  const auto matrix_format = ir::Dense(Encoding::kBF16, matrix_shape);
  Checkpoint component{.role = "transformer",
                       .container = "safetensors",
                       .architecture = "QwenImage21Transformer2DModel"};
  component.files.push_back(
      {.name = "model.safetensors",
       .path = source_path,
       .bytes = payload.size(),
       .device = static_cast<std::uint64_t>(status.st_dev),
       .inode = static_cast<std::uint64_t>(status.st_ino),
       .parsed = {.bytes = payload.size(), .sha256 = base::Sha256().Update(payload).Finish()}});
  component.tensors.push_back({.name = "scale.weight",
                               .format = vector_format,
                               .extent = {.file = 0, .offset = 0, .bytes = 8},
                               .dtype = "BF16",
                               .dims = {4}});
  component.tensors.push_back({.name = "projection.weight",
                               .format = matrix_format,
                               .extent = {.file = 0, .offset = 8, .bytes = 32},
                               .dtype = "BF16",
                               .dims = {4, 4}});
  spec::Stage stage{.name = "denoiser", .role = spec::StageRole::kDenoiser};
  stage.stream.width = 4;
  spec::Layer layer;
  layer.components.push_back({.kind = "norm.rms",
                              .params = {{"eps", 1e-6}, {"scaled", true}},
                              .weights = {{.role = "weight", .tensor = "scale.weight"}}});
  layer.components.push_back({.kind = "projection.spatial",
                              .params = {{"in_channels", std::int64_t{4}},
                                         {"out_channels", std::int64_t{4}},
                                         {"gelu", false}},
                              .weights = {{.role = "weight", .tensor = "projection.weight"}}});
  stage.layers.push_back(std::move(layer));
  spec::ModelSpec component_spec{.pipeline = spec::PipelineKind::kImage,
                                 .stages = {std::move(stage)}};
  spec::Canonicalize(component_spec);
  const std::array expected{
      model::ImageTensor{.name = "scale.weight", .dtype = {}, .shape = {4}},
      model::ImageTensor{.name = "projection.weight", .dtype = {}, .shape = {4, 4}}};
  auto planned = image_pipeline_detail::PlanComponent(component, expected, {}, component_spec, {});
  ASSERT_TRUE(planned) << test_support::Failed(planned, &Error::ToString).value_or("");
  ASSERT_EQ(planned->canonical.tensors.size(), 2U);
  EXPECT_EQ(planned->canonical.tensors[0].format.encoding, Encoding::kF32);
  EXPECT_EQ(planned->canonical.tensors[1].format.encoding, Encoding::kBF16);
  ASSERT_TRUE(planned->routes[0].fold);
  EXPECT_FALSE(planned->routes[1].fold);
  EXPECT_EQ(planned->payload_bytes, payload.size());
  auto written = WriteArtifact(*planned, Options("widen-store"));
  ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
  auto opened = artifact::Artifact::Open(written->path, {.expected_id = written->id});
  ASSERT_TRUE(opened) << test_support::Failed(opened, &artifact::Error::ToString).value_or("");
  std::string bytes;
  {
    std::ifstream in(written->path / "data/00000.safetensors", std::ios::binary);
    bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  // Each BF16 is its F32 high half, exactly: the F32 vector is somewhere in
  // the shard, beside the untouched kernel bytes.
  std::string widened;
  for (const auto bits : scale) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16U;
    widened.append(reinterpret_cast<const char*>(&word), sizeof(word));
  }
  EXPECT_NE(bytes.find(widened), std::string::npos);
  EXPECT_NE(bytes.find(std::string(reinterpret_cast<const char*>(payload.data()) + 8, 32)),
            std::string::npos);
  // The layout is a stored fact, reuse and re-import see the F32 format.
  auto inventory = spec::SourceOf(*opened);
  ASSERT_TRUE(inventory);
  for (const auto& tensor : inventory->tensors)
    EXPECT_EQ(tensor.format.encoding,
              tensor.name == "scale.weight" ? Encoding::kF32 : Encoding::kBF16);
}

TEST_F(ImportWriterTest, ImageComponentRefusesTensorsItsMappingNeitherReadsNorLeavesOut) {
  const auto& family = test_support::QwenImage();
  const auto tensors = model::VaeDecoderTensors(family.profile.vae, family.mapping->names.vae);
  auto built = test_support::QwenImageVaeGraph(family.profile, 64, 64);
  ASSERT_TRUE(built) << test_support::Failed(built).value_or("");
  Checkpoint component{
      .role = "vae", .container = "safetensors", .architecture = "AutoencoderKLQwenImage21"};
  component.files.push_back({.name = "vae.safetensors", .path = "/tmp/vae.safetensors"});
  const auto add = [&](std::string name, const std::vector<std::uint64_t>& dims) {
    format::Shape shape;
    shape.rank = static_cast<std::uint8_t>(dims.size());
    for (std::size_t d = 0; d < dims.size(); ++d) shape.ne[d] = dims[dims.size() - d - 1];
    const auto format = ir::Dense(Encoding::kBF16, shape);
    const auto bytes = format::PartsOf(format)->Find(format::PartRole::kData)->bytes;
    component.tensors.push_back({.name = std::move(name),
                                 .format = format,
                                 .extent = {.offset = component.files[0].bytes, .bytes = bytes},
                                 .dtype = "BF16",
                                 .dims = dims});
    component.files[0].bytes += bytes;
  };
  for (const auto& tensor : tensors) add(tensor.name, tensor.shape);
  const auto rule = std::ranges::find(family.mapping->components, std::string_view("vae"),
                                      &spec::ImageComponentRule::role);
  ASSERT_NE(rule, family.mapping->components.end());
  const auto parts = spec::ImportOf(*rule);
  const auto plan = [&] {
    return image_pipeline_detail::PlanComponent(component, tensors, parts.ignored_tensors,
                                                built->spec, {}, parts.ignored_tensor_prefixes);
  };
  ASSERT_TRUE(plan());
  // What the mapping leaves out by name: the encoder, its quant_conv, the up
  // blocks' temporal convolutions (any block, by its index).
  for (const auto* name : {"encoder.conv_in.weight", "quant_conv.bias",
                           "decoder.up_blocks.2.upsampler.time_conv.weight"})
    add(name, {4});
  auto planned = plan();
  ASSERT_TRUE(planned) << test_support::Failed(planned, &Error::ToString).value_or("");
  EXPECT_EQ(planned->canonical.tensors.size(), tensors.size());
  // A variant's extra norm or bias, or a near miss of an ignored name, is
  // refused rather than dropped.
  const auto base = component;
  for (const auto* name :
       {"decoder.norm_out.bias", "decoder.up_blocks.x.upsampler.time_conv.weight",
        "decoder.up_blocks.02.upsampler.time_conv.weight", "quant_conv", "encoderx.weight"}) {
    component = base;
    add(name, {4});
    EXPECT_EQ(test_support::Failed(plan(), &Error::rule), Rule::kContainer) << name;
  }
  // Both import routes' one matcher: whole names (a "{layer}" a layer
  // number), and explicit prefixes; a pattern ending in '.' is a name, not a
  // prefix.
  const std::array<std::string_view, 1> layered{"a.{layer}.b"};
  const std::array<std::string_view, 1> dotted{"a.{layer}."};
  const std::array<std::string_view, 1> prefix{"a."};
  EXPECT_TRUE(IgnoredTensor(layered, {}, "a.17.b"));
  EXPECT_FALSE(IgnoredTensor(layered, {}, "a..b"));
  EXPECT_FALSE(IgnoredTensor(layered, {}, "a.17.bc"));
  EXPECT_FALSE(IgnoredTensor(dotted, {}, "a.3.c.d"));
  EXPECT_TRUE(IgnoredTensor({}, prefix, "a.3.c.d"));
  EXPECT_FALSE(IgnoredTensor({}, prefix, "ab.c"));
}

TEST_F(ImportWriterTest, StandaloneSpatialRecipePublishesOrderedRoutesAndExplicitOmission) {
  constexpr spec::RecipeValue two{.kind = spec::RecipeValueKind::kLiteral,
                                  .literal = std::int64_t{2}};
  constexpr spec::RecipeSpatialShape shape{
      .width = two,
      .height = two,
      .channels = two,
      .images = {.kind = spec::RecipeValueKind::kLiteral, .literal = std::int64_t{1}}};
  static constexpr std::array params{spec::RecipeParam{.name = "in_channels", .value = two},
                                     spec::RecipeParam{.name = "out_channels", .value = two}};
  static constexpr std::array first_weights{
      spec::RecipeWeight{.role = "weight", .tensor = "z.weight"}};
  static constexpr std::array second_weights{
      spec::RecipeWeight{.role = "weight", .tensor = "a.weight"}};
  static constexpr spec::RecipeNode first{.name = "first",
                                          .component_kind = "projection.spatial",
                                          .params = params,
                                          .weights = first_weights,
                                          .input = {.kind = spec::RecipeRefKind::kStageInput}};
  static constexpr spec::RecipeNode second{
      .name = "second",
      .component_kind = "projection.spatial",
      .params = params,
      .weights = second_weights,
      .input = {.kind = spec::RecipeRefKind::kNamedValue, .name = "first"}};
  static constexpr std::array steps{
      spec::RecipeStep{.kind = spec::RecipeStep::Kind::kNode, .node = &first},
      spec::RecipeStep{.kind = spec::RecipeStep::Kind::kNode, .node = &second}};
  static constexpr std::array expected{shape};
  static constexpr spec::StageRecipe recipe{.name = "transformer",
                                            .role = spec::StageRole::kDenoiser,
                                            .stream_width = two,
                                            .primary_input = {.shape = shape},
                                            .steps = steps,
                                            .expected_outputs = expected};
  static constexpr std::array containers{std::string_view("safetensors")};
  static constexpr std::array ignored_prefixes{std::string_view("unused.")};
  static constexpr std::array source_architectures{std::string_view("tiny_spatial_alias")};
  static constexpr spec::Mapping mapping{.architecture = "tiny_spatial",
                                         .source_architectures = source_architectures,
                                         .pipeline = spec::PipelineKind::kImage,
                                         .role = spec::StageRole::kDenoiser,
                                         .stage = "transformer",
                                         .stage_recipe = &recipe,
                                         .containers = containers,
                                         .ignored_tensor_prefixes = ignored_prefixes};

  const auto source_path = dir_ / "spatial/source.safetensors";
  std::array<std::byte, 36> payload{};
  for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<std::byte>(i + 1);
  Write(source_path, payload);
  const auto source_digest = base::Sha256().Update(payload).Finish();
  struct stat status{};
  ASSERT_EQ(::stat(source_path.c_str(), &status), 0);
  constexpr std::array<std::uint64_t, 2> matrix_dims{2, 2};
  constexpr std::array<std::uint64_t, 1> ignored_dims{1};
  const auto matrix_shape = format::ShapeOf(matrix_dims);
  const auto ignored_shape = format::ShapeOf(ignored_dims);
  ASSERT_TRUE(matrix_shape);
  ASSERT_TRUE(ignored_shape);
  const format::TensorFormat matrix_format{
      .encoding = Encoding::kF32, .layout = format::Layout::kDense, .shape = *matrix_shape};
  const format::TensorFormat ignored_format{
      .encoding = Encoding::kF32, .layout = format::Layout::kDense, .shape = *ignored_shape};
  Checkpoint source{.container = "safetensors",
                    .architecture = "tiny_spatial_alias",
                    .files = {{.name = "source.safetensors",
                               .path = source_path,
                               .bytes = payload.size(),
                               .device = static_cast<std::uint64_t>(status.st_dev),
                               .inode = static_cast<std::uint64_t>(status.st_ino),
                               .parsed = {.bytes = payload.size(), .sha256 = source_digest}}},
                    .tensors = {{.name = "z.weight",
                                 .format = matrix_format,
                                 .extent = {.file = 0, .offset = 16, .bytes = 16},
                                 .dtype = "F32",
                                 .dims = {2, 2}},
                                {.name = "a.weight",
                                 .format = matrix_format,
                                 .extent = {.file = 0, .offset = 0, .bytes = 16},
                                 .dtype = "F32",
                                 .dims = {2, 2}},
                                {.name = "unused.encoder.extra",
                                 .format = ignored_format,
                                 .extent = {.file = 0, .offset = 32, .bytes = 4},
                                 .dtype = "F32",
                                 .dims = {1}}}};
  auto cost = normalization_detail::Bound(source, mapping, {.component = "transformer"});
  ASSERT_TRUE(cost) << test_support::Failed(cost, &Error::ToString).value_or("");
  const auto rejects_bad_omitted_extent = [&](auto mutate) {
    Checkpoint invalid = source;
    mutate(invalid);
    EXPECT_FALSE(normalization_detail::Build(std::move(invalid), mapping,
                                             {cost->metadata_bytes, cost->work_units}, nullptr,
                                             {.component = "transformer"}));
  };
  rejects_bad_omitted_extent([](Checkpoint& bad) { bad.tensors[2].extent.file = 1; });
  rejects_bad_omitted_extent([](Checkpoint& bad) { bad.tensors[2].extent.offset = 33; });
  rejects_bad_omitted_extent(
      [](Checkpoint& bad) { bad.tensors[2].extent.offset = UINT64_MAX - 1; });
  auto plan = normalization_detail::Build(std::move(source), mapping,
                                          {cost->metadata_bytes, cost->work_units}, nullptr,
                                          {.component = "transformer"});
  ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
  EXPECT_EQ(plan->source().architecture, "tiny_spatial_alias");
  EXPECT_EQ(plan->canonical().architecture, "tiny_spatial");
  ASSERT_EQ(plan->source_order().size(), 2U);
  EXPECT_EQ(plan->routes()[plan->source_order()[0]].extent.offset, 0U);
  EXPECT_EQ(plan->routes()[plan->source_order()[1]].extent.offset, 16U);
  EXPECT_EQ(plan->cost().payload_bytes, 32U);
  ASSERT_EQ(plan->groups().size(), 2U);

  auto options = Options("spatial-store");
  auto written = WriteArtifact(*plan, options);
  ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
  auto opened = artifact::Artifact::Open(written->path, {.expected_id = written->id});
  ASSERT_TRUE(opened) << test_support::Failed(opened, &artifact::Error::ToString).value_or("");
  auto stored = spec::StoredSpec(*opened);
  ASSERT_TRUE(stored);
  EXPECT_EQ(stored->stages[0].layers[0].components.size(), 2U);
  auto inventory = spec::SourceOf(*opened);
  ASSERT_TRUE(inventory);
  EXPECT_EQ(inventory->tensors.size(), 2U);
}

TEST_F(ImportWriterTest, ImagePipelineValidationAndBound) {
  Checkpoint invalid_container{.container = "gguf", .architecture = "QwenImage21Pipeline"};
  EXPECT_FALSE(ImagePipelineBound(invalid_container));
  EXPECT_FALSE(PlanImagePipeline(invalid_container));

  Checkpoint invalid_arch{.container = "diffusers", .architecture = "FluxPipeline"};
  EXPECT_FALSE(ImagePipelineBound(invalid_arch));
  EXPECT_FALSE(PlanImagePipeline(invalid_arch));

  Checkpoint missing_comp{.container = "diffusers", .architecture = "QwenImage21Pipeline"};
  missing_comp.components.push_back({.role = "text_encoder"});
  EXPECT_FALSE(PlanImagePipeline(missing_comp));

  // Bound calculation sums tensor bytes and skips ignored_tensors
  Checkpoint pipeline{.container = "diffusers", .architecture = "QwenImage21Pipeline"};
  Checkpoint comp{.role = "text_encoder"};
  comp.tensors.push_back({.name = "t1", .extent = {.bytes = 100}});
  comp.tensors.push_back({.name = "t2", .extent = {.bytes = 200}});
  pipeline.components.push_back(comp);
  Checkpoint vae_comp{.role = "vae"};
  vae_comp.tensors.push_back({.name = "decoder.conv_in.weight", .extent = {.bytes = 50}});
  vae_comp.tensors.push_back({.name = "encoder.conv_in.weight", .extent = {.bytes = 400}});
  pipeline.components.push_back(vae_comp);
  auto bound = ImagePipelineBound(pipeline);
  ASSERT_TRUE(bound);
  EXPECT_EQ(bound->payload_bytes, 350U);
  EXPECT_GE(bound->work_units, 4U);
  EXPECT_GT(bound->metadata_bytes, 65536U + 4U * 2048U);
  auto ignored_growth = pipeline;
  ignored_growth.components[1].tensors.back().name.append(4096, 'x');
  const auto larger = ImagePipelineBound(ignored_growth);
  ASSERT_TRUE(larger);
  EXPECT_GE(larger->metadata_bytes, bound->metadata_bytes + 4096U);
  EXPECT_FALSE(ImagePipelineBound(
      pipeline, {.metadata_bytes = bound->metadata_bytes - 1, .work_units = bound->work_units}));
  EXPECT_FALSE(ImagePipelineBound(
      pipeline, {.metadata_bytes = bound->metadata_bytes, .work_units = bound->work_units - 1}));
}

TEST_F(ImportWriterTest, DiffusersArchiveEventRecorded) {
  const auto root = dir_ / "archive";
  const auto revision = root / "hf/owner/model@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const auto bytes = Gguf(Tiny());
  Write(root / "llmp-archive-root.json", R"({"format":"llmp-archive-root","format_version":1})");
  const std::string model_index_json = R"({"_class_name":"QwenImage21Pipeline"})";
  Write(revision / "model_index.json", model_index_json);
  Write(revision / "text_encoder/model.safetensors", bytes);

  const std::string text_safetensors = "text_encoder/model.safetensors";
  const std::vector<std::pair<std::string, std::vector<std::byte>>> archive_files = {
      {"model_index.json",
       {reinterpret_cast<const std::byte*>(model_index_json.data()),
        reinterpret_cast<const std::byte*>(model_index_json.data()) + model_index_json.size()}},
      {text_safetensors, {bytes.begin(), bytes.end()}},
  };
  Write(revision / "llmp-archive.json", ArchiveManifestFiles(archive_files));

  Checkpoint source{.container = "diffusers", .architecture = "QwenImage21Pipeline"};
  source.files.push_back({.name = "model_index.json",
                          .path = revision / "model_index.json",
                          .bytes = model_index_json.size()});
  Checkpoint comp{.role = "text_encoder"};
  comp.files.push_back(
      {.name = text_safetensors, .path = revision / text_safetensors, .bytes = bytes.size()});
  source.components.push_back(comp);

  auto archive = FindArchiveInput(revision / "model_index.json");
  ASSERT_TRUE(archive && *archive);
  auto identities = ArchiveIdentities(**archive, source);
  ASSERT_TRUE(identities) << test_support::Failed(identities, &Error::ToString).value_or("");
  EXPECT_EQ(identities->size(), 1U);

  auto source_opened = OpenCheckpointFile(source.files[0].path, 0);
  ASSERT_TRUE(source_opened);
  source.files[0].device = source_opened->device;
  source.files[0].inode = source_opened->inode;
  CompositionWriteOptions opts{
      .store = dir_ / "store",
      .build = "test",
      .architecture = "QwenImage21Pipeline",
      .components =
          {
              {.role = "text_encoder", .artifact = std::string(64, 'a'), .architecture = "Arch"},
          },
      .files = source.files,
  };
  auto comp_result = WriteComposition(opts);
  ASSERT_TRUE(comp_result) << test_support::Failed(comp_result, &Error::ToString).value_or("");
  auto opened = artifact::OpenComposition(comp_result->path);
  ASSERT_TRUE(opened);

  EXPECT_TRUE(RecordArchiveImport(**archive, source, *opened));

  std::size_t count = 0;
  for (const auto& item : std::filesystem::directory_iterator(root / "catalog/events")) {
    ASSERT_EQ(item.path().extension(), ".json");
    auto file = OpenCheckpointFile(item.path(), 0);
    ASSERT_TRUE(file);
    auto text = ReadDocument(*file, 65536, 0);
    ASSERT_TRUE(text);
    const auto json = base::json::Parse(*text);
    ASSERT_TRUE(json);
    EXPECT_EQ(json->root().find("kind")->string(), "import");
    EXPECT_EQ(json->root().find("body")->find("artifact")->find("format")->string(),
              "llmp-composition");
    EXPECT_EQ(json->root().find("body")->find("variant")->string(), "model");
    ++count;
  }
  EXPECT_EQ(count, 1U);
}

// A drafter's publication with a gathered head and a
// token map generated from its whole authenticated list file: the private
// tiny product exercises only the shared publisher.
class ImportDrafterWriterTest : public ImportWriterTest {
 protected:
  static constexpr std::string_view kOptions = R"({"draft_head":"ids.txt"})";
  std::vector<std::byte> weights_;
  std::expected<NormalizedPlan, Error> Drafter(std::string architecture = "qwen4exp-mtp",
                                               std::string container = "safetensors",
                                               bool executable = false) {
    weights_.resize(256);
    for (std::size_t i = 0; i < weights_.size(); ++i)
      weights_[i] = static_cast<std::byte>((i * 37 + 11) & 0xFF);
    Write(dir_ / "drafter/weights.bin", weights_);
    Write(dir_ / "drafter/ids.txt", "1\n2\n5\n");
    Checkpoint source{.container = container, .architecture = architecture};
    for (const auto name : {"weights.bin", "ids.txt"}) {
      auto opened = OpenCheckpointFile(dir_ / "drafter" / name, 0);
      if (!opened) return std::unexpected(opened.error());
      const bool list = std::string_view(name) == "ids.txt";
      const auto parsed = list ? opened->bytes : 16;
      source.files.push_back(
          {.name = name,
           .path = opened->path,
           .bytes = opened->bytes,
           .device = opened->device,
           .inode = opened->inode,
           .parsed = {parsed,
                      list ? base::Sha256().Update("1\n2\n5\n").Finish()
                           : base::Sha256().Update(std::span(weights_).first(16)).Finish()}});
    }
    if (executable) {
      const auto config = std::format(R"({{"model_type":"{}"}})", architecture);
      Write(dir_ / "drafter/config.json", config);
      auto opened = OpenCheckpointFile(dir_ / "drafter/config.json", 2);
      if (!opened) return std::unexpected(opened.error());
      source.files.push_back({.name = "config.json",
                              .path = opened->path,
                              .bytes = opened->bytes,
                              .device = opened->device,
                              .inode = opened->inode,
                              .parsed = {opened->bytes, base::Sha256().Update(config).Finish()}});
    }
    const auto bf16 = [](std::uint64_t rows) {
      return format::TensorFormat{.encoding = Encoding::kBF16,
                                  .shape = {.ne = {4, rows, 1, 1}, .rank = 2}};
    };
    const auto local_format = executable
                                  ? format::TensorFormat{.encoding = Encoding::kBF16,
                                                         .shape = {.ne = {4, 1, 1, 1}, .rank = 1}}
                                  : bf16(4);
    const auto local_bytes = executable ? 8U : 32U;
    // A 10-row table of 4 BF16 values a row at 0, local matrix/norm at 128.
    source.tensors.push_back(
        {.name = "fc.weight",
         .format = local_format,
         .extent = {.file = 0, .offset = 128, .bytes = local_bytes},
         .dtype = "BF16",
         .dims = executable ? std::vector<std::uint64_t>{4} : std::vector<std::uint64_t>{4, 4}});
    source.tensors.push_back({.name = "table.rows.1",
                              .format = bf16(2),
                              .extent = {.file = 0, .offset = 8, .bytes = 16},
                              .dtype = "BF16",
                              .dims = {2, 4}});
    source.tensors.push_back({.name = "table.rows.5",
                              .format = bf16(1),
                              .extent = {.file = 0, .offset = 40, .bytes = 8},
                              .dtype = "BF16",
                              .dims = {1, 4}});
    std::vector<TensorAssembly> outputs;
    outputs.push_back({.name = "fc.weight",
                       .format = local_format,
                       .parts = {{.part = format::PartRole::kData, .sources = {0}}}});
    outputs.push_back({.name = "draft_output.weight",
                       .format = bf16(3),
                       .parts = {{.part = format::PartRole::kData,
                                  .kind = PartAssemblyKind::kRows,
                                  .sources = {1, 2}}}});
    const format::TensorFormat projection_format{.encoding = Encoding::kBF16,
                                                 .shape = {.ne = {8, 4, 1, 1}, .rank = 2}};
    if (executable) {
      source.tensors.push_back({.name = "projection.weight",
                                .format = projection_format,
                                .extent = {.file = 0, .offset = 160, .bytes = 64},
                                .dtype = "BF16",
                                .dims = {4, 8}});
      outputs.push_back({.name = "projection.weight",
                         .format = projection_format,
                         .parts = {{.part = format::PartRole::kData, .sources = {3}}}});
    }
    std::vector<SourceDisposition> dispositions(source.tensors.size());
    auto cost = IndexedPartPlan::Bound(source, outputs);
    if (!cost) return std::unexpected(cost.error());
    auto parts = IndexedPartPlan::Make(std::move(source), outputs, dispositions, *cost);
    if (!parts) return std::unexpected(parts.error());
    spec::Source canonical{.architecture = "qwen4exp-mtp", .container = container};
    canonical.tensors = {
        {.name = "fc.weight", .format = local_format},
        {.name = "draft_output.weight", .format = bf16(3)},
        {.name = "draft_output.ids",
         .format = {.encoding = Encoding::kI32, .shape = {.ne = {1, 3, 1, 1}, .rank = 2}}}};
    spec::ModelSpec model;
    model.stages.resize(2);
    model.stages[0].name = "target";
    model.stages[0].stream.width = 4;
    model.stages[0].layers.resize(1);
    model.stages[0].layers[0].components.push_back(
        {.kind = "x.y", .weights = {{.role = "w", .tensor = "target.norm"}}});
    model.stages[0].taps = {{.name = "features", .layer = 0}};
    model.stages[1] = {.name = "mtp",
                       .role = spec::StageRole::kDrafter,
                       .artifact = 1,
                       .drafting = spec::MtpDraft{}};
    model.stages[1].stream.width = 4;
    model.stages[1].reads = {{.stage = "target", .kind = spec::ReadKind::kTap, .name = "features"}};
    model.stages[1].layers.resize(1);
    model.stages[1].layers[0].components.push_back(
        {.kind = "x.y", .weights = {{.role = "w", .tensor = "fc.weight"}}});
    model.stages[1].heads.output =
        spec::ComponentRef{.kind = "head.linear",
                           .weights = {{.role = "ids", .tensor = "draft_output.ids"},
                                       {.role = "weight", .tensor = "draft_output.weight"}}};
    spec::Canonicalize(model);
    if (executable) {
      canonical.tensors.insert(canonical.tensors.end() - 1,
                               {.name = "projection.weight", .format = projection_format});
      model.stages[0].embedding = spec::ComponentRef{
          .kind = "embedding.token", .weights = {{.role = "table", .tensor = "token_embd.weight"}}};
      model.stages[0].heads.output = spec::ComponentRef{
          .kind = "head.linear", .weights = {{.role = "weight", .tensor = "token_embd.weight"}}};
      model.stages[0].layers = {
          {{spec::ComponentRef{.kind = "norm.rms",
                               .params = {{"eps", 0.00001}},
                               .weights = {{.role = "weight", .tensor = "target.norm"}}}}}};
      model.stages[0].taps = {{.name = "features", .layer = 0}};
      model.stages[1].drafting = spec::MtpDraft{};
      model.stages[1].embedding = spec::ComponentRef{
          .kind = "embedding.projected",
          .params = {{"scale", 1.0},
                     {"feature", std::int64_t{4}},
                     {"tap", std::string("features")}},
          .weights = {{.role = "table", .tensor = "token_embd.weight", .stage = "target"},
                      {.role = "projection", .tensor = "projection.weight"}}};
      model.stages[1].reads = {
          {.stage = "target", .kind = spec::ReadKind::kTap, .name = "features"}};
      for (auto& stage : model.stages) {
        stage.stream.width = 4;
        stage.context = 128;
      }
      model.stages[1].layers[0].components[0] = {
          .kind = "norm.rms",
          .params = {{"eps", 0.00001}},
          .weights = {{.role = "weight", .tensor = "fc.weight"}}};
      model.stages[1].heads.output->params = {{"selected", true}, {"rows", std::int64_t{3}}};
      spec::Canonicalize(model);
    }
    std::vector<GeneratedPart> generated{{.tensor = executable ? 3U : 2U, .file = 1, .bytes = {}}};
    for (const int id : {1, 2, 5})
      for (int b = 0; b < 4; ++b)
        generated[0].bytes.push_back(static_cast<std::byte>(b == 0 ? id : 0));
    std::vector<NormalizedPartBinding> bindings{{0, format::PartRole::kData},
                                                {1, format::PartRole::kData}};
    if (executable) bindings.push_back({2, format::PartRole::kData});
    return test_support::PartPublicationFixture::MakeDrafter(
        std::move(*parts), std::move(canonical), std::move(model), std::move(bindings),
        std::move(generated), std::string(kOptions));
  }
  std::vector<std::byte> Read(const artifact::Artifact& a, const std::filesystem::path& root,
                              std::string_view name) {
    const auto resource = a.FindResource(name);
    EXPECT_TRUE(resource) << name;
    if (!resource) return {};
    auto place = a.ResourcePlacement(*resource);
    EXPECT_TRUE(place);
    if (!place) return {};
    const auto& group = a.groups()[place->group];
    const auto& shard = a.shards()[group.shard];
    auto file = OpenCheckpointFile(root / shard.path, 0);
    EXPECT_TRUE(file);
    std::vector<std::byte> out(static_cast<std::size_t>(place->bytes.value()));
    EXPECT_TRUE(ReadExactly(
        file->fd.get(), shard.data_offset.value() + group.offset.value() + place->offset.value(),
        out, 0));
    return out;
  }
};

TEST_F(ImportDrafterWriterTest, PairedDrafterBorrowsTargetEmbeddingAndHead) {
  Write(dir_ / "source/model.gguf", Gguf(Tiny(false, true)));
  auto input = ReadGguf(dir_ / "source/model.gguf");
  ASSERT_TRUE(input);
  auto target = Normalize(std::move(*input), kFunded);
  ASSERT_TRUE(target);
  auto published = WriteArtifact(*target, Options("target"));
  ASSERT_TRUE(published);
  auto draft = Drafter("qwen4exp-mtp", "safetensors", true);
  ASSERT_TRUE(draft);
  auto options = Options("draft");
  options.options = std::string(kOptions);
  auto auxiliary = WriteArtifact(*draft, options);
  ASSERT_TRUE(auxiliary) << auxiliary.error().ToString();
  auto a = artifact::Artifact::Open(published->path);
  auto b = artifact::Artifact::Open(auxiliary->path);
  ASSERT_TRUE(a && b);
  auto first = std::make_shared<const artifact::Artifact>(std::move(*a));
  auto second = std::make_shared<const artifact::Artifact>(std::move(*b));
  auto composed = target->spec();
  ASSERT_FALSE(first->cells().empty());
  ASSERT_FALSE(second->cells().empty());
  ASSERT_FALSE(second->FindResource("token_embd.weight"));
  ASSERT_FALSE(second->FindResource("output.weight"));
  auto& stage = composed.stages.emplace_back(draft->spec().stages.at(1));
  stage.embedding = composed.stages.front().embedding;
  stage.heads.output = composed.stages.front().heads.output;
  stage.embedding->weights.at(0).stage = composed.stages.front().name;
  stage.heads.output->weights.at(0).stage = composed.stages.front().name;
  for (unsigned rank = 0; rank < 2; ++rank) {
    runtime::CellStage main{first, published->path, &composed, &target->canonical()};
    runtime::CellStage extra{second, auxiliary->path, &composed, &draft->canonical()};
    auto ok = runtime::ActivateStages(main, extra, "tp2", true, rank);
    ASSERT_TRUE(ok) << ok.error();
    ASSERT_TRUE(main.view->partition());
    EXPECT_EQ(main.view->partition()->rank, rank);
    EXPECT_EQ(extra.view, second);
    EXPECT_FALSE(extra.view->partition());
    EXPECT_FALSE(first->partition());
  }
}
TEST_F(ImportDrafterWriterTest, GathersRowsAndWritesItsAuthenticatedTokenMap) {
  auto plan = Drafter();
  ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
  auto options = Options();
  options.options = std::string(kOptions);
  auto result = WriteArtifact(*plan, options);
  ASSERT_TRUE(result) << test_support::Failed(result, &Error::ToString).value_or("");
  auto opened = artifact::Artifact::Open(result->path);
  ASSERT_TRUE(opened);
  EXPECT_TRUE(opened->spec_json().has_value());
  EXPECT_EQ(opened->model().architecture, "qwen4exp-mtp");
  EXPECT_EQ(opened->converter().options_sha256, base::Sha256().Update(kOptions).Finish());
  const auto list = std::ranges::find(opened->sources(), "ids.txt", &artifact::Source::name);
  ASSERT_NE(list, opened->sources().end());
  EXPECT_EQ(list->sha256, base::Sha256().Update("1\n2\n5\n").Finish());
  const auto ids = Read(*opened, result->path, "draft_output.ids");
  EXPECT_EQ(ids, plan->generated()[0].bytes);
  std::vector<std::byte> rows;
  for (const std::ptrdiff_t row : {std::ptrdiff_t{1}, std::ptrdiff_t{2}, std::ptrdiff_t{5}})
    rows.insert(rows.end(), weights_.begin() + row * 8, weights_.begin() + row * 8 + 8);
  EXPECT_EQ(Read(*opened, result->path, "draft_output.weight"), rows);
  EXPECT_TRUE(std::ranges::equal(Read(*opened, result->path, "fc.weight"),
                                 std::span(weights_).subspan(128, 32)));
  auto source = spec::SourceOf(*opened);
  ASSERT_TRUE(source);
  EXPECT_EQ(source->tensors.size(), 3U);
  // Without the plan's options the identity would differ: refused.
  EXPECT_FALSE(WriteArtifact(*plan, Options("no-options")));
  EXPECT_FALSE(std::filesystem::exists(dir_ / "no-options" / result->id));
}

TEST_F(ImportDrafterWriterTest, NativeComponentsPublishTheirCanonicalRoleAndKeepSourceIdentity) {
  for (const std::string container : {"safetensors", "mlx"}) {
    const std::string source_architecture =
        container == "safetensors" ? "qwen3_8_flash_next" : "qwen4_exp";
    SCOPED_TRACE(container);
    auto plan = Drafter(source_architecture, container, true);
    ASSERT_TRUE(plan) << plan.error().ToString();
    EXPECT_EQ(plan->source().architecture, source_architecture);
    auto options = Options(container);
    options.options = std::string(kOptions);
    // Publication and reuse both perform the writer's deep payload validation.
    auto result = WriteArtifact(*plan, options);
    ASSERT_TRUE(result) << result.error().ToString();
    auto reused = WriteArtifact(*plan, options);
    ASSERT_TRUE(reused) << reused.error().ToString();
    EXPECT_TRUE(reused->reused);
    auto opened = artifact::Artifact::Open(result->path, {.expected_id = result->id});
    ASSERT_TRUE(opened) << opened.error().ToString();
    EXPECT_EQ(opened->model().architecture, "qwen4exp-mtp");
    EXPECT_EQ(opened->model().container, container);
    const auto config = std::format(R"({{"model_type":"{}"}})", source_architecture);
    EXPECT_EQ(opened->ReadMetadata("config.json"), config);
    const auto receipt =
        std::ranges::find(opened->sources(), "config.json", &artifact::Source::name);
    ASSERT_NE(receipt, opened->sources().end());
    EXPECT_EQ(receipt->sha256, base::Sha256().Update(config).Finish());
    const auto stored = spec::StoredSpec(*opened);
    ASSERT_TRUE(stored) << stored.error();
    EXPECT_EQ(*stored, plan->spec());
    const auto admitted = runtime::ReadComponentDrafterAdmission(*opened);
    ASSERT_TRUE(admitted) << admitted.error();

    spec::ModelSpec target_spec;
    target_spec.stages.push_back(plan->spec().stages.front());
    spec::Canonicalize(target_spec);
    for (const std::string& architecture :
         {std::string("qwen4exp"), source_architecture, std::string("deepseek4"),
          std::string("unregistered-target")}) {
      test::V1Plan target_plan;
      target_plan.architecture = architecture;
      target_plan.container = architecture == "deepseek4" ? "gguf" : container;
      target_plan.spec = spec::ToJson(target_spec);
      target_plan.groups = {test::V1Group{
          .kind = artifact::GroupKind::kTable,
          .resources = {
              {.name = "token_embd.weight",
               .format = {.encoding = Encoding::kBF16, .shape = {.ne = {4, 10, 1, 1}, .rank = 2}}},
              {.name = "target.norm",
               .format = {.encoding = Encoding::kBF16,
                          .shape = {.ne = {4, 1, 1, 1}, .rank = 1}}}}}};
      auto target_artifact = artifact::Artifact::Open(
          test::Publish(dir_ / (container + architecture), test::Render(target_plan)));
      ASSERT_TRUE(target_artifact) << target_artifact.error().ToString();
      const auto facts = runtime::ArtifactFactsOf(*target_artifact, &*opened);
      ASSERT_TRUE(facts) << facts.error();
      EXPECT_TRUE(facts->composed_spec) << facts->composed_spec_error;
      EXPECT_TRUE(facts->composed_spec_error.empty());

      // A compatible graph is admitted regardless of the provenance name;
      // a real feature-width mismatch still prevents composition.
      auto wider = target_spec;
      wider.stages[0].stream.width = 5;
      spec::Canonicalize(wider);
      target_plan.spec = spec::ToJson(wider);
      for (auto& resource : target_plan.groups[0].resources) resource.format.shape.ne[0] = 5;
      auto incompatible = artifact::Artifact::Open(
          test::Publish(dir_ / (container + architecture + "-wide"), test::Render(target_plan)));
      ASSERT_TRUE(incompatible) << incompatible.error().ToString();
      const auto refused = runtime::ArtifactFactsOf(*incompatible, &*opened);
      ASSERT_TRUE(refused) << refused.error();
      EXPECT_FALSE(refused->composed_spec);
      EXPECT_FALSE(refused->composed_spec_error.empty());
    }
  }
}

TEST_F(ImportDrafterWriterTest, AChangedListOrMisfitTokenMapCannotPublish) {
  {
    auto plan = Drafter();
    ASSERT_TRUE(plan);
    // Same size, other IDs: the list no longer matches its parsed receipt.
    std::fstream file(dir_ / "drafter/ids.txt", std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(file);
    file.seekp(0);
    file.write("3", 1);
    file.close();
    auto options = Options("changed");
    options.options = std::string(kOptions);
    EXPECT_FALSE(WriteArtifact(*plan, options));
    auto store = std::filesystem::directory_iterator(dir_ / "changed");
    EXPECT_TRUE(std::ranges::none_of(
        store, [](const auto& entry) { return entry.path().filename().string().size() == 64; }));
  }
  {
    auto plan = Drafter();
    ASSERT_TRUE(plan);
    test_support::PartPublicationFixture::ResizeGenerated(*plan, 8);
    auto options = Options("misfit");
    options.options = std::string(kOptions);
    EXPECT_FALSE(WriteArtifact(*plan, options));
    EXPECT_FALSE(std::filesystem::exists(dir_ / "misfit"));
  }
}

void ExpectMode(const std::filesystem::path& path, unsigned mode) {
  std::error_code error;
  const auto status = std::filesystem::status(path, error);
  ASSERT_FALSE(error) << path << ": " << error.message();
  EXPECT_EQ(static_cast<unsigned>(status.permissions() & std::filesystem::perms::mask), mode)
      << path;
}
void ExpectPrivateTree(const std::filesystem::path& path) {
  ExpectMode(path, 0700);
  for (const auto& entry : std::filesystem::recursive_directory_iterator(path))
    ExpectMode(entry.path(), entry.is_directory() ? 0700 : 0600);
}
std::map<std::filesystem::path, unsigned> MakeExistingTreePublic(
    const std::filesystem::path& path) {
  std::map<std::filesystem::path, unsigned> modes{{path, 0755}};
  for (const auto& entry : std::filesystem::recursive_directory_iterator(path))
    modes.emplace(entry.path(), entry.is_directory() ? 0755 : 0644);
  for (const auto& [name, mode] : modes) EXPECT_EQ(::chmod(name.c_str(), mode), 0);
  return modes;
}

TEST_F(ImportWriterTest, PublicationIsPrivateAndPreservesExistingModes) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  std::string identity;
  // Both extremes: never expose files under a permissive umask, and restore
  // owner access only on our newly created paths under a restrictive one.
  for (const mode_t mask : {mode_t{0000}, mode_t{0777}}) {
    const auto options =
        Options(mask == 0 ? "permissive/nested/store" : "restrictive/nested/store");
    const auto previous = ::umask(mask);
    auto written = WriteArtifact(*plan, options);
    (void)::umask(previous);
    ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
    EXPECT_FALSE(written->reused);
    if (identity.empty()) identity = written->id;
    EXPECT_EQ(written->id, identity);
    ExpectPrivateTree(options.store.parent_path().parent_path());
    auto opened = artifact::Artifact::Open(written->path, {.expected_id = identity});
    ASSERT_TRUE(opened);
    auto stored = spec::StoredSpec(*opened);
    ASSERT_TRUE(stored);
    EXPECT_EQ(*stored, plan->spec());
  }
  ExpectMode(dir_, 0750);
  ExpectMode(dir_ / "source/model.gguf", 0644);

  const auto options = Options("permissive/nested/store");
  const auto modes = MakeExistingTreePublic(options.store);
  const auto previous = ::umask(0000);
  auto reused = WriteArtifact(*plan, options);  // reuses the existing artifact of its ID
  (void)::umask(previous);
  ASSERT_TRUE(reused);
  EXPECT_TRUE(reused->reused);
  EXPECT_EQ(reused->id, identity);
  for (const auto& [path, mode] : modes) ExpectMode(path, mode);

  const auto staging = options.store / ".staging";
  const auto orphan = staging / "job-orphan123";
  ASSERT_TRUE(std::filesystem::create_directory(orphan));
  auto other_plan = Plan(true);
  ASSERT_TRUE(other_plan);
  auto other = WriteArtifact(*other_plan, options);
  ASSERT_TRUE(other);
  EXPECT_FALSE(std::filesystem::exists(orphan));
  ExpectPrivateTree(other->path);
  for (const auto& [path, mode] : modes) ExpectMode(path, mode);

  auto invalid = options;
  const std::array<std::optional<base::Sha256Digest>, 1> wrong{base::Sha256Digest{}};
  invalid.expected = wrong;
  EXPECT_FALSE(WriteArtifact(*other_plan, invalid));
  for (const auto& entry : std::filesystem::directory_iterator(staging))
    EXPECT_EQ(entry.path().filename(), "native-import.lock");
}

TEST_F(ImportWriterTest, CompositionIsPrivateAndPreservesExistingModes) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto component = WriteArtifact(*plan, Options("components"));
  ASSERT_TRUE(component);
  const auto metadata = dir_ / "source/config.json";
  Write(metadata, "{\"fixture\":true}");
  auto source = OpenCheckpointFile(metadata, 0);
  ASSERT_TRUE(source);
  CompositionWriteOptions options{
      .store = {},
      .build = "test",
      .architecture = "fixture",
      .components = {{.role = "target", .artifact = component->id, .architecture = "Gemma2"}},
      .files = {{.name = "tokenizer/config.json",
                 .path = metadata,
                 .bytes = source->bytes,
                 .device = source->device,
                 .inode = source->inode}},
      .spec = plan->spec()};
  std::string identity;
  for (const mode_t mask : {mode_t{0000}, mode_t{0777}}) {
    options.store = dir_ / (mask == 0 ? "permissive/nested/store" : "restrictive/nested/store");
    const auto previous = ::umask(mask);
    auto written = WriteComposition(options);
    (void)::umask(previous);
    ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
    EXPECT_FALSE(written->reused);
    if (identity.empty()) identity = written->id;
    EXPECT_EQ(written->id, identity);
    ExpectPrivateTree(options.store.parent_path().parent_path());
    auto opened = artifact::OpenComposition(written->path, identity);
    ASSERT_TRUE(opened);
    EXPECT_EQ(opened->Metadata("tokenizer/config.json"), "{\"fixture\":true}");
    ASSERT_TRUE(opened->spec_json());
    EXPECT_EQ(*opened->spec_json(), spec::ToJson(plan->spec()));
  }
  ExpectMode(dir_, 0750);
  ExpectMode(metadata, 0644);
  options.store = dir_ / "permissive/nested/store";
  const auto modes = MakeExistingTreePublic(options.store);
  const auto previous = ::umask(0000);
  auto reused = WriteComposition(options);
  (void)::umask(previous);
  ASSERT_TRUE(reused);
  EXPECT_TRUE(reused->reused);
  EXPECT_EQ(reused->id, identity);
  for (const auto& [path, mode] : modes) ExpectMode(path, mode);

  const std::array<std::optional<base::Sha256Digest>, 1> wrong{base::Sha256Digest{}};
  options.expected = wrong;
  EXPECT_FALSE(WriteComposition(options));
  for (const auto& entry : std::filesystem::directory_iterator(options.store / ".staging"))
    EXPECT_EQ(entry.path().filename(), "native-import.lock");
}

// The store lock an import takes before it plans (StoreLock): while it is
// held, another import into the store fails at once; the holder's
// publications run under it; it is its own store's alone.
TEST_F(ImportWriterTest, HeldStoreLockRefusesASecondImportAndServesItsHoldersPublications) {
  auto lock = StoreLock::Acquire(dir_ / "store");
  ASSERT_TRUE(lock) << test_support::Failed(lock, &Error::ToString).value_or("");
  EXPECT_TRUE(std::filesystem::exists(dir_ / "store/.staging/native-import.lock"));
  EXPECT_FALSE(StoreLock::Acquire(dir_ / "store"));
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto unlocked = WriteArtifact(*plan, Options());
  ASSERT_FALSE(unlocked);
  EXPECT_EQ(unlocked.error().reason, "another import owns this store or its lock cannot be opened");
  auto options = Options();
  options.lock = &*lock;
  auto written = WriteArtifact(*plan, options);
  ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
  EXPECT_FALSE(written->reused);
  auto again = WriteArtifact(*plan, options);
  ASSERT_TRUE(again);
  EXPECT_TRUE(again->reused);
  auto other = Options("other");
  other.lock = &*lock;
  EXPECT_FALSE(WriteArtifact(*plan, other));
  EXPECT_FALSE(std::filesystem::exists(dir_ / "other"));
  CompositionWriteOptions composition{
      .store = dir_ / "store",
      .lock = &*lock,
      .build = "test",
      .architecture = "fixture",
      .components = {{.role = "target", .artifact = written->id, .architecture = "Gemma2"}}};
  EXPECT_TRUE(WriteComposition(composition));
  composition.lock = nullptr;
  EXPECT_FALSE(WriteComposition(composition));
}

// An existing artifact of the identity an import computes is reused without
// re-reading its payload: the identity hashes a manifest that lists exactly
// the file and chunk digests the import computed from the bytes it wrote.
// Structural opening still refuses a changed size (above); payload damage
// at the same size is install-time deep verification's (D-054).
// The one post-write pass (shards hashed in parallel, chunk digests as the
// bytes pass) publishes exactly the digests of the bytes on disk: every
// listed file's and every group's chunks', recomputed here independently.
TEST_F(ImportWriterTest, PublishedFileAndChunkDigestsAreThoseOfTheWrittenBytes) {
  for (const bool moe : {false, true}) {
    SCOPED_TRACE(moe ? "moe" : "dense");
    auto plan = Plan(moe);
    ASSERT_TRUE(plan);
    auto written = WriteArtifact(*plan, Options(moe ? "moe" : "dense"));
    ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
    auto opened =
        artifact::Artifact::Open(written->path, {.expected_id = written->id, .physical = true});
    ASSERT_TRUE(opened);
    const auto read = [](const std::filesystem::path& path) {
      std::ifstream file(path, std::ios::binary);
      return std::vector<char>(std::istreambuf_iterator<char>(file), {});
    };
    for (const auto& listed : opened->files()) {
      const auto bytes = read(written->path / listed.path);
      EXPECT_EQ(bytes.size(), listed.bytes.value()) << listed.path;
      EXPECT_EQ(base::Sha256().Update(std::as_bytes(std::span(bytes))).Finish(), listed.sha256)
          << listed.path;
    }
    std::size_t chunks = 0;
    for (std::size_t gi = 0; gi < opened->groups().size(); ++gi) {
      const auto& g = opened->groups()[gi];
      const auto shard = read(written->path / opened->shards()[g.shard].path);
      for (std::uint32_t k = 0; k < g.chunks; ++k, ++chunks) {
        auto range = artifact::ChunkRangeOf(opened->layout(), {static_cast<std::uint32_t>(gi), k});
        ASSERT_TRUE(range);
        ASSERT_LE(range->file_offset.value() + range->length.value(), shard.size());
        const auto piece = std::as_bytes(std::span(shard))
                               .subspan(static_cast<std::size_t>(range->file_offset.value()),
                                        static_cast<std::size_t>(range->length.value()));
        EXPECT_EQ(base::Sha256().Update(piece).Finish(), opened->chunk_sha256()[g.first_chunk + k])
            << gi << ":" << k;
      }
    }
    EXPECT_EQ(chunks, opened->chunk_sha256().size());
    EXPECT_GT(opened->groups().size(), 1U);
  }
}

TEST_F(ImportWriterTest, ExistingArtifactOfItsIdentityIsReusedWithoutReReadingItsPayload) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto first = WriteArtifact(*plan, Options());
  ASSERT_TRUE(first) << test_support::Failed(first, &Error::ToString).value_or("");
  const auto shard = first->path / "data/00000.safetensors";
  std::fstream file(shard, std::ios::in | std::ios::out | std::ios::binary);
  ASSERT_TRUE(file);
  file.seekg(-1, std::ios::end);
  char last = 0;
  file.get(last);
  file.seekp(-1, std::ios::end);
  file.put(static_cast<char>(last ^ 1));
  file.close();
  auto again = WriteArtifact(*plan, Options());
  ASSERT_TRUE(again) << test_support::Failed(again, &Error::ToString).value_or("");
  EXPECT_TRUE(again->reused);
  EXPECT_EQ(again->id, first->id);
}

TEST_F(ImportWriterTest, CreateImportDirectoryHandlesTrailingSlashesOnExistingDirectories) {
  const auto existing = dir_ / "existing-public";
  ASSERT_TRUE(std::filesystem::create_directory(existing));
  ASSERT_EQ(::chmod(existing.c_str(), 0755), 0);
  EXPECT_TRUE(CreateImportDirectory(existing, 0700));
  EXPECT_TRUE(CreateImportDirectory(existing.string() + "/", 0700));
  EXPECT_TRUE(CreateImportDirectory(existing.string() + "///", 0700));
  ExpectMode(existing, 0755);

  const auto created = dir_ / "created-with-slash";
  EXPECT_TRUE(CreateImportDirectory(created.string() + "/", 0700));
  ExpectMode(created, 0700);
}

// M6 F78: when persisting publication directory ancestry fails, the error
// carries the failing syscall, path and errno text.
TEST_F(ImportWriterTest, CreateImportDirectoryReportsSyscallPathAndErrnoOnSyncFailure) {
  if (::geteuid() == 0) GTEST_SKIP() << "root bypasses directory read permission";
  const auto parent = dir_ / "write-only-parent";
  ASSERT_TRUE(std::filesystem::create_directory(parent));
  ASSERT_EQ(::chmod(parent.c_str(), 0300), 0);
  struct RestoreMode {
    std::filesystem::path path;
    ~RestoreMode() { (void)::chmod(path.c_str(), 0700); }
  } restore{parent};

  auto created = CreateImportDirectory(parent / "child", false);
  ASSERT_FALSE(created);
  EXPECT_EQ(created.error().rule, Rule::kIo);
  const std::string text = created.error().ToString();
  EXPECT_NE(text.find("cannot persist publication directory ancestry"), std::string::npos) << text;
  EXPECT_NE(text.find("open " + parent.string() + ": errno "), std::string::npos) << text;
}

// StableID (D-138): the ID names the model/quant identity, the content
// digest the bytes. Earlier imports of an identity are made from the real
// manifest by editing members the identity leaves out.
std::string ReadText(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}
void ReplaceOnce(std::string& text, std::string_view from, std::string_view to) {
  const auto at = text.find(from);
  ASSERT_NE(at, std::string::npos) << from;
  text.replace(at, from.size(), to);
}
std::optional<std::string> IdOf(const std::string& manifest) {
  auto parsed = artifact::json::Parse(manifest, true);
  if (!parsed) return std::nullopt;
  return artifact::StableId(parsed->root());
}
std::string ContentOf(const std::string& manifest) {
  auto parsed = artifact::json::Parse(manifest, true);
  return parsed ? artifact::ContentDigestHex(parsed->root()) : std::string();
}
class StableIdTest : public ImportWriterTest {
 protected:
  // Rewrites `id`'s manifest by `edit` and records its content digest, as
  // an import by another importer of the same identity would have left it.
  void Rewrite(const WriteResult& written, const std::function<void(std::string&)>& edit) {
    auto text = ReadText(written.path / "manifest.json");
    edit(text);
    Write(written.path / "manifest.json", text);
    Write(written.path / std::string(artifact::kContentRecord),
          artifact::ContentRecord(ContentOf(text)));
  }
  // `llmp import` of the tiny model, its output and error text.
  int Cli(std::vector<std::string_view> extra, std::string& out, std::string& err) {
    Write(dir_ / "source/model.gguf", Gguf(Tiny()));
    const std::string source = (dir_ / "source/model.gguf").string();
    const std::string store = (dir_ / "store").string();
    std::vector<std::string_view> args{"import", source, "--store", store};
    args.insert(args.end(), extra.begin(), extra.end());
    std::FILE* output = std::tmpfile();
    std::FILE* error = std::tmpfile();
    const int code = cli::Run(args, output, error);
    const auto read = [](std::FILE* f) {
      std::rewind(f);
      std::string text;
      std::array<char, 4096> chunk{};
      for (std::size_t n = 0; (n = std::fread(chunk.data(), 1, chunk.size(), f)) > 0;)
        text.append(chunk.data(), n);
      std::fclose(f);
      return text;
    };
    out = read(output);
    err = read(error);
    return code;
  }
  std::vector<std::string> Staged(std::string_view prefix) const {
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(dir_ / "store" / ".staging"))
      if (entry.path().filename().string().starts_with(prefix))
        names.push_back(entry.path().filename().string());
    return names;
  }
};
TEST_F(StableIdTest, IdentityIgnoresImporterProvenanceRelayoutsAndKeptMetadata) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto written = WriteArtifact(*plan, Options());
  ASSERT_TRUE(written) << test_support::Failed(written, &Error::ToString).value_or("");
  const auto manifest = ReadText(written->path / "manifest.json");
  ASSERT_EQ(IdOf(manifest), written->id);
  EXPECT_EQ(ContentOf(manifest), written->content);
  EXPECT_EQ(ReadText(written->path / "content.sha256"), written->content + "\n");
  // Not identity: importer version and build, mapping version, produced
  // file digests, transformations, kept (non-weight) source files.
  const std::vector<std::function<void(std::string&)>> same{
      [](std::string& m) { ReplaceOnce(m, R"("version":"1")", R"("version":"7")"); },
      [](std::string& m) { ReplaceOnce(m, R"("build":"test")", R"("build":"abc.dirty")"); },
      [](std::string& m) {
        ReplaceOnce(m, R"("transformations":[)",
                    R"("transformations":[{"from":"q8_0","kind":"relayout","tensors":["x"]},)");
      },
      [](std::string& m) {
        ReplaceOnce(m, R"("source":[)",
                    std::string(R"("source":[{"bytes":3,"name":"a_tokenizer.json","sha256":")") +
                        std::string(64, '0') + R"("},)");
      },
      [](std::string& m) {
        const auto at = m.find(R"("files":[)");
        const auto sha = m.find(R"("sha256":")", at) + 10;
        m.replace(sha, 64, std::string(64, 'e'));
      },
  };
  for (std::size_t i = 0; i < same.size(); ++i) {
    auto edited = manifest;
    same[i](edited);
    EXPECT_EQ(IdOf(edited), written->id) << i;
    // The build is provenance, outside the content digest too (D-120).
    if (i == 1)
      EXPECT_EQ(ContentOf(edited), written->content);
    else
      EXPECT_NE(ContentOf(edited), written->content) << i;
  }
  // Identity: weight file contents (another quant or revision), import
  // options (a drafter's head, a component), a variant tag, the model.
  const std::vector<std::function<void(std::string&)>> other{
      [](std::string& m) {
        const auto at = m.find(R"("name":"model.gguf")");
        const auto sha = m.find(R"("sha256":")", at) + 10;
        m.replace(sha, 64, std::string(64, 'f'));
      },
      [](std::string& m) {
        const auto at = m.find(R"("options_sha256":")") + 18;
        m[at] = m[at] == '0' ? '1' : '0';
      },
      [](std::string& m) {
        ReplaceOnce(m, R"("options_sha256":)", R"("variant":"ab","options_sha256":)");
      },
      [](std::string& m) { ReplaceOnce(m, R"("expert_count":0)", R"("expert_count":2)"); },
  };
  std::set<std::string> ids{written->id};
  for (std::size_t i = 0; i < other.size(); ++i) {
    auto edited = manifest;
    other[i](edited);
    const auto id = IdOf(edited);
    ASSERT_TRUE(id) << i;
    EXPECT_TRUE(ids.insert(*id).second) << i;
  }
}
TEST_F(StableIdTest, ContentRecordIsVerifiedOnOpen) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto written = WriteArtifact(*plan, Options());
  ASSERT_TRUE(written);
  ASSERT_TRUE(artifact::Artifact::Open(
      written->path, {.expected_id = std::nullopt, .expected_content = written->content}));
  EXPECT_FALSE(artifact::Artifact::Open(
      written->path, {.expected_id = std::nullopt, .expected_content = std::string(64, '0')}));
  const auto record = written->path / "content.sha256";
  // A manifest edited in place, outside the identity: the record disagrees.
  auto text = ReadText(written->path / "manifest.json");
  const auto original = text;
  ReplaceOnce(text, R"("version":"1")", R"("version":"7")");
  Write(written->path / "manifest.json", text);
  auto opened = artifact::Artifact::Open(written->path);
  ASSERT_FALSE(opened);
  EXPECT_EQ(opened.error().rule, artifact::Rule::kIdentity);
  Write(written->path / "manifest.json", original);
  ASSERT_TRUE(artifact::Artifact::Open(written->path));
  for (const std::string_view bad : {std::string_view(), std::string_view("x\n")}) {
    Write(record, bad);
    EXPECT_FALSE(artifact::Artifact::Open(written->path));
  }
  std::filesystem::remove(record);
  EXPECT_FALSE(artifact::Artifact::Open(written->path));
}
TEST_F(StableIdTest, ReimportOfTheSameIdentityReplacesTheEarlierContentInPlace) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto first = WriteArtifact(*plan, Options());
  ASSERT_TRUE(first);
  EXPECT_FALSE(first->reused || first->replaced);
  // Same content again: verified, nothing written.
  auto again = WriteArtifact(*plan, Options());
  ASSERT_TRUE(again);
  EXPECT_TRUE(again->reused);
  EXPECT_FALSE(again->replaced);
  // An earlier importer's content of this identity.
  Rewrite(*first, [](std::string& m) { ReplaceOnce(m, R"("version":"1")", R"("version":"0")"); });
  auto earlier = artifact::Artifact::Open(first->path);
  ASSERT_TRUE(earlier) << test_support::Failed(earlier, &artifact::Error::ToString).value_or("");
  EXPECT_EQ(earlier->id(), first->id);
  ASSERT_NE(earlier->content_digest(), first->content);
  ASSERT_FALSE(earlier->shards().empty());
  // A running runtime holds the earlier artifact open (its root descriptor)
  // and reopens shards beneath it after the replacement.
  plan = Plan();
  ASSERT_TRUE(plan);
  auto replaced = WriteArtifact(*plan, Options());
  ASSERT_TRUE(replaced) << test_support::Failed(replaced, &Error::ToString).value_or("");
  EXPECT_EQ(replaced->id, first->id);
  EXPECT_TRUE(replaced->replaced);
  EXPECT_FALSE(replaced->reused);
  EXPECT_TRUE(replaced->previous_in_use);
  auto now = artifact::Artifact::Open(first->path);
  ASSERT_TRUE(now);
  EXPECT_EQ(now->content_digest(), first->content);
  EXPECT_TRUE(earlier->OpenShardForDirectRead(0))
      << "the replaced artifact a process holds stays readable";
  EXPECT_EQ(Staged("replaced-").size(), 1U);
  // Released, the next import's sweep removes it.
  earlier = std::unexpected(artifact::Error{});
  ASSERT_TRUE(StoreLock::Acquire(dir_ / "store"));
  EXPECT_TRUE(Staged("replaced-").empty());
}
TEST_F(StableIdTest, ADamagedArtifactOfTheIdentityIsReplacedAndNothingHeldStays) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto first = WriteArtifact(*plan, Options());
  ASSERT_TRUE(first);
  std::filesystem::remove(first->path / "index.json");
  ASSERT_FALSE(artifact::Artifact::Open(first->path));
  plan = Plan();
  ASSERT_TRUE(plan);
  auto repaired = WriteArtifact(*plan, Options());
  ASSERT_TRUE(repaired) << test_support::Failed(repaired, &Error::ToString).value_or("");
  EXPECT_TRUE(repaired->replaced);
  EXPECT_FALSE(repaired->previous_in_use);
  EXPECT_TRUE(artifact::Artifact::Open(
      first->path, {.expected_id = std::nullopt, .expected_content = first->content}));
  EXPECT_TRUE(Staged("replaced-").empty());
  EXPECT_TRUE(Staged("job-").empty());
}
TEST_F(StableIdTest, AVariantTagCoexistsWithTheUntaggedImport) {
  std::string out, err;
  ASSERT_EQ(Cli({}, out, err), cli::kExitOk) << err;
  ASSERT_TRUE(out.starts_with("published "));
  const auto plain = out.substr(10, 64);
  ASSERT_EQ(Cli({"--variant", "relayout-b"}, out, err), cli::kExitOk) << err;
  ASSERT_TRUE(out.starts_with("published ")) << out << err;
  const auto tagged = out.substr(10, 64);
  EXPECT_NE(plain, tagged);
  auto a = artifact::Artifact::Open(dir_ / "store" / plain);
  auto b = artifact::Artifact::Open(dir_ / "store" / tagged);
  ASSERT_TRUE(a && b);
  EXPECT_EQ(a->converter().variant, "");
  EXPECT_EQ(b->converter().variant, "relayout-b");
  // The same command again verifies; an invalid tag is a usage error.
  ASSERT_EQ(Cli({"--variant", "relayout-b"}, out, err), cli::kExitOk) << err;
  EXPECT_EQ(out, "verified " + tagged + "\n");
  EXPECT_EQ(Cli({"--variant", "../x"}, out, err), cli::kExitUsage);
  // Replacing reports on standard error, the ID unchanged on standard output.
  auto text = ReadText(dir_ / "store" / plain / "manifest.json");
  ReplaceOnce(text, R"("version":"1")", R"("version":"0")");
  Write(dir_ / "store" / plain / "manifest.json", text);
  Write(dir_ / "store" / plain / "content.sha256", artifact::ContentRecord(ContentOf(text)));
  ASSERT_EQ(Cli({}, out, err), cli::kExitOk) << err;
  EXPECT_EQ(out, "published " + plain + "\n");
  EXPECT_NE(err.find("replaced the earlier import of " + plain), std::string::npos) << err;
}

// --- llmp store reseal (StableID-2, D-138)

std::string ReadAll(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}
// Turns a published directory into its pre-D-138 form: the manifest edited
// by `edit` (canonical bytes kept), no content.sha256, named by the
// manifest's content digest. Returns the new name.
std::string MakeLegacy(const std::filesystem::path& dir,
                       const std::function<std::string(std::string)>& edit = {}) {
  auto text = ReadAll(dir / "manifest.json");
  if (edit) text = edit(text);
  std::filesystem::remove(dir / "manifest.json");
  std::filesystem::remove(dir / "content.sha256");
  std::ofstream(dir / "manifest.json", std::ios::binary) << text;
  auto doc = artifact::json::Parse(text, true);
  base::Check(doc && doc->canonical(), "reseal fixture");
  const auto name = artifact::ContentDigestHex(doc->root());
  std::filesystem::rename(dir, dir.parent_path() / name);
  return name;
}
std::string StripMapping(std::string text) {
  return std::regex_replace(
      text, std::regex(R"(,"mapping_architecture":"[^"]*","mapping_version":[0-9]+)"), "");
}
std::string Replace(std::string text, std::string_view from, std::string_view to) {
  const auto at = text.find(from);
  base::Check(at != std::string::npos, "reseal fixture");
  return text.replace(at, from.size(), to);
}
void Backdate(const std::filesystem::path& dir, std::int64_t seconds) {
  const timespec times[2] = {{.tv_sec = seconds, .tv_nsec = 0}, {.tv_sec = seconds, .tv_nsec = 0}};
  base::Check(::utimensat(AT_FDCWD, (dir / "manifest.json").c_str(), times, 0) == 0,
              "reseal fixture");
}
bool NoResealJobs(const std::filesystem::path& store) {
  std::error_code error;
  for (std::filesystem::directory_iterator it(store / ".staging", error), end; !error && it != end;
       it.increment(error))
    if (it->path().filename().string().starts_with("job-")) return false;
  return true;
}

TEST_F(ImportWriterTest, ResealGivesALegacyArtifactTheIdAFreshImportGives) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto fresh = WriteArtifact(*plan, Options("fresh"));
  ASSERT_TRUE(fresh) << test_support::Failed(fresh, &Error::ToString).value_or("");
  auto published = WriteArtifact(*plan, Options("legacy"));
  ASSERT_TRUE(published);
  const auto store = dir_ / "legacy";
  // Before 2026-10-22 the importer recorded no mapping (Tiny is gemma2, a
  // dialect mapping): reseal derives it.
  const auto old = MakeLegacy(published->path, StripMapping);
  ASSERT_NE(old, fresh->id);
  EXPECT_FALSE(artifact::Artifact::Open(store / old));
  ASSERT_TRUE(artifact::Artifact::OpenLegacy(store / old));
  const auto data_before = ReadAll(store / old / "manifest.json");

  auto dry = Reseal({.store = store, .dry_run = true});
  ASSERT_TRUE(dry) << test_support::Failed(dry, &Error::ToString).value_or("");
  EXPECT_EQ(dry->artifacts.at(old), fresh->id);
  EXPECT_EQ(dry->resealed, 1U);
  EXPECT_EQ(ReadAll(store / old / "manifest.json"), data_before);
  EXPECT_FALSE(std::filesystem::exists(store / fresh->id));

  auto report = Reseal({.store = store});
  ASSERT_TRUE(report) << test_support::Failed(report, &Error::ToString).value_or("");
  EXPECT_EQ(report->artifacts.at(old), fresh->id);
  EXPECT_EQ(report->derived, std::vector<std::string>{old});
  EXPECT_TRUE(report->needs_reimport.empty());
  EXPECT_FALSE(std::filesystem::exists(store / old));
  auto opened = artifact::Artifact::Open(store / fresh->id);
  ASSERT_TRUE(opened) << test_support::Failed(opened, &artifact::Error::ToString).value_or("");
  auto reference = artifact::Artifact::Open(fresh->path);
  ASSERT_TRUE(reference);
  EXPECT_EQ(opened->converter().mapping_architecture, reference->converter().mapping_architecture);
  EXPECT_EQ(opened->converter().mapping_version, reference->converter().mapping_version);
  EXPECT_EQ(opened->content_digest(), reference->content_digest());
  EXPECT_TRUE(NoResealJobs(store));
  // A second run finds nothing to do.
  auto again = Reseal({.store = store});
  ASSERT_TRUE(again);
  EXPECT_EQ(again->stable, 1U);
  EXPECT_EQ(again->resealed, 0U);
  EXPECT_TRUE(again->artifacts.empty());
}

TEST_F(ImportWriterTest, ResealRefusesWhatItCannotProveAndLeavesItUntouched) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  const auto store = dir_ / "store";
  // A drafter's draft head: its options digest predates draft_head_sha256.
  auto a = WriteArtifact(*plan, Options());
  ASSERT_TRUE(a);
  const auto with_options = MakeLegacy(a->path, [](std::string text) {
    return Replace(
        StripMapping(text),
        R"("options_sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")",
        R"("options_sha256":"0000000000000000000000000000000000000000000000000000000000000001")");
  });
  // An architecture no registered mapping produces.
  auto b = WriteArtifact(*plan, Options("other"));
  ASSERT_TRUE(b);
  const auto unknown = MakeLegacy(b->path, [](std::string text) {
    return Replace(StripMapping(text), R"("architecture":"gemma2")", R"("architecture":"nosuch")");
  });
  std::filesystem::rename(dir_ / "other" / unknown, store / unknown);
  // A directory named by neither digest.
  const std::string stray(64, 'a');
  std::filesystem::create_directories(store / stray);
  std::map<std::string, std::string> before;
  for (const auto& name : {with_options, unknown})
    before[name] = ReadAll(store / name / "manifest.json");
  auto report = Reseal({.store = store});
  ASSERT_TRUE(report) << test_support::Failed(report, &Error::ToString).value_or("");
  EXPECT_TRUE(report->artifacts.empty());
  EXPECT_EQ(report->resealed, 0U);
  std::set<std::string> refused;
  for (const auto& r : report->needs_reimport) refused.insert(r.id);
  EXPECT_EQ(refused, (std::set<std::string>{with_options, unknown, stray}));
  for (const auto& [name, text] : before) {
    EXPECT_EQ(ReadAll(store / name / "manifest.json"), text);
    EXPECT_FALSE(std::filesystem::exists(store / name / "content.sha256"));
  }
  EXPECT_TRUE(NoResealJobs(store));
}

TEST_F(ImportWriterTest, ResealDropsDuplicatesAndKeepsTheNewestContent) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  const auto store = dir_ / "store";
  auto fresh = WriteArtifact(*plan, Options("fresh"));
  ASSERT_TRUE(fresh);
  // Three pre-D-138 imports of one identity: with the mapping, without it
  // (the same content once derived), and an older importer's (other content).
  const auto make = [&](std::string_view where,
                        const std::function<std::string(std::string)>& edit) {
    auto written = WriteArtifact(*plan, Options(where));
    base::Check(written.has_value(), "reseal fixture");
    const auto name = MakeLegacy(written->path, edit);
    if (dir_ / where != store) std::filesystem::rename(dir_ / where / name, store / name);
    return name;
  };
  const auto with_mapping = make("store", {});
  const auto without = make("b", StripMapping);
  const auto older = make("c", [](std::string text) {
    return Replace(text, R"("name":"llmp-import","options_sha256")",
                   R"("name":"llmp-import-0","options_sha256")");
  });
  Backdate(store / with_mapping, 1'000'000'000);
  Backdate(store / without, 1'000'000'000);
  Backdate(store / older, 1'100'000'000);  // the newest: it wins
  auto report = Reseal({.store = store});
  ASSERT_TRUE(report) << test_support::Failed(report, &Error::ToString).value_or("");
  for (const auto& name : {with_mapping, without, older}) {
    EXPECT_EQ(report->artifacts.at(name), fresh->id);
    EXPECT_FALSE(std::filesystem::exists(store / name));
  }
  EXPECT_EQ(report->resealed, 1U);
  ASSERT_EQ(report->dropped.size(), 2U);
  auto opened = artifact::Artifact::Open(store / fresh->id);
  ASSERT_TRUE(opened);
  EXPECT_EQ(opened->converter().name, "llmp-import-0");
  // A pre-D-138 duplicate of a stable directory's content is dropped and
  // the stable directory kept.
  auto stable = WriteArtifact(*plan, Options("stable"));
  ASSERT_TRUE(stable);
  const auto dup = make("d", {});
  std::filesystem::rename(store / dup, dir_ / "stable" / dup);
  auto second = Reseal({.store = dir_ / "stable"});
  ASSERT_TRUE(second) << test_support::Failed(second, &Error::ToString).value_or("");
  EXPECT_EQ(second->resealed, 0U);
  EXPECT_EQ(second->artifacts.at(dup), stable->id);
  ASSERT_EQ(second->dropped.size(), 1U);
  EXPECT_EQ(second->dropped[0].reason, "duplicate");
  EXPECT_FALSE(std::filesystem::exists(dir_ / "stable" / dup));
  EXPECT_TRUE(artifact::Artifact::Open(stable->path));
}

TEST_F(ImportWriterTest, ResealRewritesCompositionsAndIsSafeToRerunAfterAnInterruption) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  const auto store = dir_ / "store";
  auto written = WriteArtifact(*plan, Options());
  ASSERT_TRUE(written);
  auto comp = WriteComposition(
      {.store = store,
       .build = "test",
       .architecture = "gemma2_pair",
       .components = {{.role = "backbone", .artifact = written->id, .architecture = "gemma2"}}});
  ASSERT_TRUE(comp) << test_support::Failed(comp, &Error::ToString).value_or("");
  const auto old = MakeLegacy(written->path, StripMapping);
  const auto old_comp =
      MakeLegacy(comp->path, [&](std::string text) { return Replace(text, written->id, old); });
  // Keep a copy (hard links) of both pre-D-138 directories to replay crashes.
  const auto backup = dir_ / "backup";
  std::filesystem::create_directories(backup);
  for (const auto& name : {old, old_comp})
    std::filesystem::copy(store / name, backup / name,
                          std::filesystem::copy_options::recursive |
                              std::filesystem::copy_options::create_hard_links);
  const auto restore = [&](const std::string& name) {
    std::filesystem::copy(backup / name, store / name,
                          std::filesystem::copy_options::recursive |
                              std::filesystem::copy_options::create_hard_links);
  };
  auto first = Reseal({.store = store});
  ASSERT_TRUE(first) << test_support::Failed(first, &Error::ToString).value_or("");
  EXPECT_EQ(first->artifacts.at(old), written->id);
  EXPECT_EQ(first->artifacts.at(old_comp), comp->id);
  ASSERT_TRUE(artifact::OpenComposition(store / comp->id));
  ASSERT_TRUE(artifact::Artifact::Open(store / written->id));
  EXPECT_FALSE(std::filesystem::exists(store / old_comp));

  // Interrupted after the component artifact published, before the composition
  // published (the actual publication order): the component is already valid at
  // its stable ID, no dangling composition exists, and the rerun with the saved
  // map's known pairs finishes publishing the composition.
  std::filesystem::remove_all(store / comp->id);
  restore(old_comp);
  auto after_component = Reseal({.store = store, .known = first->artifacts});
  ASSERT_TRUE(after_component)
      << test_support::Failed(after_component, &Error::ToString).value_or("");
  EXPECT_EQ(after_component->artifacts.at(old), written->id);
  EXPECT_EQ(after_component->artifacts.at(old_comp), comp->id);
  EXPECT_EQ(after_component->resealed, 1U);
  EXPECT_TRUE(artifact::Artifact::Open(store / written->id));
  EXPECT_TRUE(artifact::OpenComposition(store / comp->id));
  EXPECT_TRUE(NoResealJobs(store));

  // Interrupted after the composition published, before the artifact's
  // rename (with a staged copy left behind): the rerun finishes it.
  std::filesystem::remove_all(store / written->id);
  restore(old);
  std::filesystem::create_directories(store / ".staging" / ("job-reseal-" + old) / "data");
  auto rerun = Reseal({.store = store, .known = first->artifacts});
  ASSERT_TRUE(rerun) << test_support::Failed(rerun, &Error::ToString).value_or("");
  EXPECT_EQ(rerun->artifacts.at(old), written->id);
  EXPECT_EQ(rerun->resealed, 1U);
  EXPECT_TRUE(artifact::Artifact::Open(store / written->id));
  EXPECT_TRUE(artifact::OpenComposition(store / comp->id));
  EXPECT_TRUE(NoResealJobs(store));

  // Interrupted after the publications, before the old directories went:
  // the rerun drops them as duplicates.
  restore(old);
  restore(old_comp);
  auto last = Reseal({.store = store});
  ASSERT_TRUE(last) << test_support::Failed(last, &Error::ToString).value_or("");
  EXPECT_EQ(last->resealed, 0U);
  EXPECT_EQ(last->dropped.size(), 2U);
  EXPECT_FALSE(std::filesystem::exists(store / old));
  EXPECT_FALSE(std::filesystem::exists(store / old_comp));
  EXPECT_TRUE(artifact::Artifact::Open(store / written->id));
  EXPECT_TRUE(artifact::OpenComposition(store / comp->id));

  // A composition whose component is neither resealable nor stable stays.
  restore(old_comp);
  std::filesystem::rename(store / written->id, dir_ / "aside");
  auto orphan = Reseal({.store = store});
  ASSERT_TRUE(orphan);
  ASSERT_EQ(orphan->needs_reimport.size(), 1U);
  EXPECT_EQ(orphan->needs_reimport[0].id, old_comp);
  EXPECT_TRUE(std::filesystem::exists(store / old_comp / "manifest.json"));
}

TEST_F(ImportWriterTest, ResealKeepsARefusedCompositionsComponentsAndNeverReplacesUnreadableIds) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  const auto store = dir_ / "store";
  auto written = WriteArtifact(*plan, Options());
  ASSERT_TRUE(written);
  auto other = WriteArtifact(*plan, Options("other"));
  ASSERT_TRUE(other);
  const auto good = MakeLegacy(written->path, StripMapping);
  // A second component reseal cannot prove (a draft head's options).
  const auto bad = MakeLegacy(other->path, [](std::string text) {
    return Replace(
        text,
        R"("options_sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")",
        R"("options_sha256":"0000000000000000000000000000000000000000000000000000000000000001")");
  });
  std::filesystem::rename(dir_ / "other" / bad, store / bad);
  auto comp =
      WriteComposition({.store = store,
                        .build = "test",
                        .architecture = "gemma2_pair",
                        .components = {{.role = "a", .artifact = good, .architecture = "gemma2"},
                                       {.role = "b", .artifact = bad, .architecture = "gemma2"}}});
  ASSERT_TRUE(comp) << test_support::Failed(comp, &Error::ToString).value_or("");
  const auto legacy_comp = MakeLegacy(comp->path);
  auto report = Reseal({.store = store});
  ASSERT_TRUE(report) << test_support::Failed(report, &Error::ToString).value_or("");
  std::set<std::string> refused;
  for (const auto& r : report->needs_reimport) refused.insert(r.id);
  EXPECT_EQ(refused, (std::set<std::string>{good, bad, legacy_comp}));
  EXPECT_TRUE(report->artifacts.empty());
  for (const auto& name : {good, bad, legacy_comp})
    EXPECT_TRUE(std::filesystem::exists(store / name / "manifest.json")) << name;
  EXPECT_FALSE(std::filesystem::exists(store / written->id));
  EXPECT_TRUE(artifact::OpenLegacyComposition(store / legacy_comp));

  // An existing directory of the stable ID that does not open is never
  // replaced: the pre-D-138 one waits beside it.
  std::filesystem::remove_all(store / legacy_comp);
  std::filesystem::create_directories(store / written->id);
  auto blocked = Reseal({.store = store});
  ASSERT_TRUE(blocked);
  EXPECT_TRUE(blocked->artifacts.empty());
  EXPECT_TRUE(std::filesystem::exists(store / good / "manifest.json"));
  EXPECT_TRUE(std::filesystem::is_empty(store / written->id));
}

TEST_F(ImportWriterTest, ResealCliWritesTheMap) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto written = WriteArtifact(*plan, Options());
  ASSERT_TRUE(written);
  const auto old = MakeLegacy(written->path, StripMapping);
  const auto map = dir_ / "map.json";
  const std::string store = (dir_ / "store").string();
  const std::string map_arg = map.string();
  const std::array<std::string_view, 6> args{"store", "reseal", "--store", store, "--map", map_arg};
  std::FILE* out = std::tmpfile();
  std::FILE* err = std::tmpfile();
  EXPECT_EQ(cli::Run(args, out, err), cli::kExitOk);
  std::fclose(out);
  std::fclose(err);
  const auto text = ReadAll(map);
  auto doc = artifact::json::Parse(text, true);
  ASSERT_TRUE(doc);
  EXPECT_TRUE(doc->canonical()) << text;
  const auto artifacts = doc->root().find("artifacts");
  ASSERT_TRUE(artifacts);
  ASSERT_TRUE(artifacts->find(old));
  EXPECT_EQ(artifacts->find(old)->string(), written->id);
  ASSERT_TRUE(doc->root().find("complete"));
  EXPECT_EQ(doc->root().find("complete")->kind(), artifact::json::Kind::kTrue);
}

TEST_F(ImportWriterTest, ResealCliRejectsDryRunMapInRealRun) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  auto written = WriteArtifact(*plan, Options());
  ASSERT_TRUE(written);
  const auto old = MakeLegacy(written->path, StripMapping);
  const auto map = dir_ / "dry_map.json";
  const std::string store = (dir_ / "store").string();
  const std::string map_arg = map.string();
  {
    const std::array<std::string_view, 7> dry_args{"store", "reseal", "--store",  store,
                                                   "--map", map_arg,  "--dry-run"};
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    EXPECT_EQ(cli::Run(dry_args, out, err), cli::kExitOk);
    std::fclose(out);
    std::fclose(err);
  }
  {
    const std::array<std::string_view, 6> real_args{"store", "reseal", "--store",
                                                    store,   "--map",  map_arg};
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    EXPECT_EQ(cli::Run(real_args, out, err), cli::kExitFailure);
    std::fclose(out);
    std::fclose(err);
  }
  // Store was not modified because the dry-run map was rejected before resealing.
  EXPECT_TRUE(std::filesystem::exists(dir_ / "store" / old / "manifest.json"));
  EXPECT_FALSE(std::filesystem::exists(dir_ / "store" / written->id));
}

TEST_F(ImportWriterTest, ResealKeepsDisplacedArtifactOpenUntilReleased) {
  auto plan = Plan();
  ASSERT_TRUE(plan);
  const auto store = dir_ / "store";
  // Existing stable directory at the stable ID, older than the incoming legacy
  // directory that will replace it.
  auto stable = WriteArtifact(*plan, Options());
  ASSERT_TRUE(stable);
  Backdate(stable->path, 1'000'000'000);
  auto earlier = artifact::Artifact::Open(stable->path);
  ASSERT_TRUE(earlier) << test_support::Failed(earlier, &artifact::Error::ToString).value_or("");
  ASSERT_FALSE(earlier->shards().empty());

  // Newer pre-D-138 directory of the same stable ID with distinct content.
  auto newer_written = WriteArtifact(*plan, Options("other"));
  ASSERT_TRUE(newer_written);
  const auto legacy = MakeLegacy(newer_written->path, [](std::string text) {
    return Replace(text, R"("name":"llmp-import","options_sha256")",
                   R"("name":"llmp-import-0","options_sha256")");
  });
  std::filesystem::rename(dir_ / "other" / legacy, store / legacy);
  Backdate(store / legacy, 1'100'000'000);

  auto report = Reseal({.store = store});
  ASSERT_TRUE(report) << test_support::Failed(report, &Error::ToString).value_or("");
  EXPECT_EQ(report->resealed, 1U);
  EXPECT_FALSE(std::filesystem::exists(store / legacy));

  // The newly published directory at the stable ID has the resealed content.
  auto current = artifact::Artifact::Open(store / stable->id);
  ASSERT_TRUE(current);
  EXPECT_EQ(current->converter().name, "llmp-import-0");

  // The already-open displaced artifact keeps opening its weight shards while
  // held open, and stays retired in `.staging/replaced-*`.
  EXPECT_TRUE(earlier->OpenShardForDirectRead(0))
      << "reseal must not delete a displaced artifact while a process holds it";
  std::size_t retired_count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(store / ".staging")) {
    if (entry.path().filename().string().starts_with("replaced-")) ++retired_count;
  }
  EXPECT_GE(retired_count, 1U);

  // Once released, the next StoreLock sweep reclaims the retired directory.
  earlier = std::unexpected(artifact::Error{});
  ASSERT_TRUE(StoreLock::Acquire(store));
  retired_count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(store / ".staging")) {
    if (entry.path().filename().string().starts_with("replaced-")) ++retired_count;
  }
  EXPECT_EQ(retired_count, 0U);
}

TEST_F(ImportWriterTest, ArchivedInklingDsparkSidecarImportsThroughCli) {
  // Build a tiny Inkling 2 target + mtp.safetensors sidecar inside an archive
  // whose variant includes both the target shard and mtp.safetensors.
  const auto root = dir_ / "archive";
  const auto revision = root / "hf/owner/inkling@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const auto store = dir_ / "store";

  constexpr std::string_view kConfig = R"({
    "dtype": "bfloat16",
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
    "eos_token_id": 2,
    "text_config": {
      "model_type": "inkling2_loop_text", "model_max_length": 64, "torch_dtype": "bfloat16",
      "hidden_size": 16, "num_hidden_layers": 24, "vocab_size": 32,
      "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8, "d_rel": 4,
      "rel_extent": 16, "q_bias": false, "o_bias": false, "log_scaling_n_floor": 16,
      "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-06, "use_value_norm_no_gamma": true,
      "qk_l2_clip_threshold": 22.6, "rel_l2_clip_threshold": 8.0,
      "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
      "sconv_kernel_size": 4, "unpadded_vocab_size": 32, "final_logit_softcapping": 30.0,
      "swa_head_dim": 8, "swa_num_attention_heads": 2, "swa_num_key_value_heads": 2,
      "sliding_window_size": 16, "n_layers_per_attn_res_block": 6,
      "attn_res_normalize_values": true, "n_routed_experts": 2, "num_experts_per_tok": 1,
      "n_shared_experts": 0, "intermediate_size": 16, "mlp_gate_softcap": 4.0,
      "mlp_up_softcap": 25.0, "route_scale": 8.0, "use_gate_bias": true,
      "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 4,
                      "is_varloop": false}
    },
    "mtp_config": {
      "hidden_size": 16, "num_hidden_layers": 3, "num_attention_heads": 2,
      "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 16,
      "max_position_embeddings": 64, "torch_dtype": "bfloat16", "q_bias": false,
      "o_bias": false, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0,
      "local_layer_ids": [0, 2], "sliding_window_size": 16, "block_size": 4,
      "markov_rank": 8, "markov_head_type": "rnn_hidden", "target_layer_ids": [5, 23, 41, 48]
    }
  })";

  std::vector<fixtures::Entry> target_entries;
  const auto add_t = [&](std::string name, std::string dtype, std::vector<std::uint64_t> shape) {
    target_entries.push_back(
        fixtures::E("model.llm." + std::move(name), std::move(dtype), std::move(shape)));
  };
  for (int i = 0; i < 23; ++i)
    add_t(std::format("attn_res.attn_queries.{}", i), "F32",
          i % 6 == 4 ? std::vector<std::uint64_t>{3, 16} : std::vector<std::uint64_t>{16});
  for (int i = 0; i < 24; ++i) add_t(std::format("attn_res.mlp_queries.{}", i), "F32", {16});
  add_t("attn_res.output_query", "F32", {16});
  add_t("middle_cycle_cross_pass_queries", "F32", {24, 16});
  add_t("middle_cycle_cross_pass_kv_queries", "F32", {24, 16});
  add_t("embed.weight", "BF16", {32, 16});
  add_t("embed_norm.weight", "BF16", {16});
  add_t("norm.weight", "BF16", {16});
  add_t("unembed.weight", "BF16", {32, 16});
  for (int l = 0; l < 24; ++l) {
    const auto at = [&](std::string_view rest, std::string dtype,
                        std::vector<std::uint64_t> shape) {
      add_t(std::format("layers.{}.{}", l, rest), std::move(dtype), std::move(shape));
    };
    at("attn.attn_sink_proj.weight", "BF16", {2, 16});
    at("attn.gate_attn.weight", "BF16", {16, 16});
    at("attn.q_l2_clip.scale", "BF16", {2, 8});
    at("attn.rel_l2_clip.scale", "BF16", {2, 4});
    at("attn.rel_logits_proj.proj", "BF16", {4, 16});
    at("attn.wk_dv.weight", "BF16", {16, 16});
    at("attn.wo_ud.weight", "BF16", {16, 16});
    at("attn.wq_du.weight", "BF16", {16, 16});
    at("attn.wr_du.weight", "BF16", {8, 16});
    at("attn.wv_dv.weight", "BF16", {16, 16});
    at("attn_sconv.weight", "BF16", {16, 1, 4});
    at("mlp_sconv.weight", "BF16", {16, 1, 4});
    at("mlp_norm.weight", "BF16", {16});
    at("mlp.gate.bias", "F32", {2});
    at("mlp.gate.weight", "BF16", {2, 16});
    if (l % 6 == 5) {
      for (const char* kv : {"k", "v"}) {
        at(std::format("attn.{}_sconv.static_w", kv), "BF16", {4, 16});
        at(std::format("attn.{}_sconv.weight_proj", kv), "BF16", {8, 16});
      }
      for (const char* n : {"q", "k", "v"})
        at(std::format("{}_input_norm.weight", n), "BF16", {16});
    } else {
      at("attn.k_sconv.weight", "BF16", {16, 1, 4});
      at("attn.v_sconv.weight", "BF16", {16, 1, 4});
      at("attn_norm.weight", "BF16", {16});
    }
    at("mlp.experts.w13.weight", "BF16", {2, 32, 16});
    at("mlp.experts.w2.weight", "BF16", {2, 16, 16});
    if (l >= 6 && l < 18) {
      for (const char* c : {"attn", "k", "v", "mlp"}) {
        at(std::format("controllers.{}.down_weight", c), "BF16", {4, 32});
        at(std::format("controllers.{}.forget_weight", c), "BF16", {16, 4});
        at(std::format("controllers.{}.gain_weight", c), "BF16", {16, 4});
      }
    }
  }
  const auto model_bytes = fixtures::Shard(target_entries);

  std::vector<fixtures::Entry> mtp_entries;
  const auto add_m = [&](std::string name, std::vector<std::uint64_t> shape) {
    mtp_entries.push_back(fixtures::E(std::move(name), "BF16", std::move(shape)));
  };
  add_m("fuse_weight", {4, 4});
  add_m("mask_embed", {16});
  add_m("norm.weight", {16});
  for (int l = 0; l < 3; ++l) {
    const auto at = [&](std::string_view rest, std::vector<std::uint64_t> shape) {
      add_m(std::format("layers.{}.{}", l, rest), std::move(shape));
    };
    at("dflare_norm.weight", {16});
    at("input_layernorm.weight", {16});
    at("post_attention_layernorm.weight", {16});
    at("self_attn.q_proj.weight", {16, 16});
    at("self_attn.k_proj.weight", {16, 16});
    at("self_attn.v_proj.weight", {16, 16});
    at("self_attn.o_proj.weight", {16, 16});
    at("self_attn.q_norm.weight", {8});
    at("self_attn.k_norm.weight", {8});
    at("self_attn.k_proj_ctx.weight", {16, 16});
    at("self_attn.v_proj_ctx.weight", {16, 16});
    at("self_attn.k_norm_ctx.weight", {8});
    at("mlp.gate_proj.weight", {16, 16});
    at("mlp.up_proj.weight", {16, 16});
    at("mlp.down_proj.weight", {16, 16});
  }
  add_m("markov_head.dflare_norm.weight", {16});
  add_m("markov_head.markov_w1.weight", {32, 8});
  add_m("markov_head.rnn_proj.weight", {24, 32});
  add_m("markov_head.rnn_proj.bias", {24});
  add_m("markov_head.hidden_out.weight", {16, 8});
  add_m("markov_head.hidden_out.bias", {16});
  const auto mtp_bytes = fixtures::Shard(mtp_entries);

  const std::vector<std::byte> cfg_bytes(
      reinterpret_cast<const std::byte*>(kConfig.data()),
      reinterpret_cast<const std::byte*>(kConfig.data()) + kConfig.size());
  Write(root / "llmp-archive-root.json", R"({"format":"llmp-archive-root","format_version":1})");
  Write(revision / "config.json", cfg_bytes);
  Write(revision / "model.safetensors", model_bytes);
  Write(revision / "mtp.safetensors", mtp_bytes);
  Write(
      revision / "llmp-archive.json",
      std::format(
          R"({{"format":"llmp-archive-checkpoint","format_version":1,"origin":"hf","repo":"owner/inkling","commit":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","hub":{{}},"files":[{{"path":"config.json","size":{},"git_oid":null,"lfs":false,"sha256":"{}","present":true}},{{"path":"model.safetensors","size":{},"git_oid":null,"lfs":true,"sha256":"{}","present":true}},{{"path":"mtp.safetensors","size":{},"git_oid":null,"lfs":true,"sha256":"{}","present":true}}],"variants":[{{"id":"bf16","files":["model.safetensors","mtp.safetensors"]}}]}})",
          cfg_bytes.size(), base::ToHex(base::Sha256().Update(cfg_bytes).Finish()),
          model_bytes.size(), base::ToHex(base::Sha256().Update(model_bytes).Finish()),
          mtp_bytes.size(), base::ToHex(base::Sha256().Update(mtp_bytes).Finish())));

  // First import the target artifact using a plain (non-archive) copy so we
  // have a valid --target ID in --store.
  const auto plain_target = dir_ / "plain_target";
  Write(plain_target / "config.json", cfg_bytes);
  Write(plain_target / "model.safetensors", model_bytes);
  const std::string store_s = store.string();
  std::string target_id;
  {
    const std::string src_s = plain_target.string();
    const std::array<std::string_view, 4> args{"import", src_s, "--store", store_s};
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    ASSERT_NE(out, nullptr);
    ASSERT_NE(err, nullptr);
    const int rc = cli::Run(args, out, err);
    std::rewind(out);
    std::rewind(err);
    std::string out_text, err_text;
    for (int ch = std::fgetc(out); ch != EOF; ch = std::fgetc(out))
      out_text.push_back(static_cast<char>(ch));
    for (int ch = std::fgetc(err); ch != EOF; ch = std::fgetc(err))
      err_text.push_back(static_cast<char>(ch));
    std::fclose(out);
    std::fclose(err);
    ASSERT_EQ(rc, cli::kExitOk) << err_text;
    const auto sp = out_text.rfind(' ');
    ASSERT_NE(sp, std::string::npos) << out_text;
    target_id = out_text.substr(sp + 1, 64);
  }

  // Now import the archived Inkling DSpark sidecar through the normal CLI.
  {
    const std::string rev_s = revision.string();
    const std::array<std::string_view, 8> args{"import",      rev_s,    "--store",  store_s,
                                               "--component", "dspark", "--target", target_id};
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    ASSERT_NE(out, nullptr);
    ASSERT_NE(err, nullptr);
    const int rc = cli::Run(args, out, err);
    std::rewind(err);
    std::string err_text;
    for (int ch = std::fgetc(err); ch != EOF; ch = std::fgetc(err))
      err_text.push_back(static_cast<char>(ch));
    std::fclose(out);
    std::fclose(err);
    ASSERT_EQ(rc, cli::kExitOk) << err_text;
  }

  // Verify the archive catalog recorded the sidecar import event.
  std::size_t events = 0;
  for (const auto& item : std::filesystem::directory_iterator(root / "catalog/events")) {
    ASSERT_EQ(item.path().extension(), ".json");
    ++events;
  }
  EXPECT_EQ(events, 1U);
}

TEST_F(ImportWriterTest, ArchivedWhisperCompositionRecordsCatalogEvent) {
  const auto root = dir_ / "archive";
  const auto revision = root / "hf/owner/whisper@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const auto store = dir_ / "store";

  constexpr int kMel = 4;
  constexpr int kD = 8;
  constexpr int kFfn = 16;
  constexpr int kVocab = 16;
  constexpr int kMaxSrc = 4;
  constexpr int kMaxTgt = 20;
  const std::string cfg = std::format(
      R"({{"model_type":"whisper","architectures":["WhisperForConditionalGeneration"],"activation_function":"gelu","scale_embedding":false,"d_model":{},"encoder_layers":1,"decoder_layers":1,"encoder_attention_heads":2,"decoder_attention_heads":2,"encoder_ffn_dim":{},"decoder_ffn_dim":{},"num_mel_bins":{},"max_source_positions":{},"max_target_positions":{},"vocab_size":{},"is_encoder_decoder":true}})",
      kD, kFfn, kFfn, kMel, kMaxSrc, kMaxTgt, kVocab);

  std::vector<fixtures::Entry> entries;
  const auto add = [&](std::string name, std::vector<std::uint64_t> shape) {
    entries.push_back(fixtures::E(std::move(name), "F32", std::move(shape)));
  };
  add("model.encoder.conv1.weight", {kD, kMel, 3});
  add("model.encoder.conv1.bias", {kD});
  add("model.encoder.conv2.weight", {kD, kD, 3});
  add("model.encoder.conv2.bias", {kD});
  add("model.encoder.embed_positions.weight", {kMaxSrc, kD});
  add("model.encoder.layers.0.self_attn_layer_norm.weight", {kD});
  add("model.encoder.layers.0.self_attn_layer_norm.bias", {kD});
  add("model.encoder.layers.0.self_attn.q_proj.weight", {kD, kD});
  add("model.encoder.layers.0.self_attn.q_proj.bias", {kD});
  add("model.encoder.layers.0.self_attn.k_proj.weight", {kD, kD});
  add("model.encoder.layers.0.self_attn.v_proj.weight", {kD, kD});
  add("model.encoder.layers.0.self_attn.v_proj.bias", {kD});
  add("model.encoder.layers.0.self_attn.out_proj.weight", {kD, kD});
  add("model.encoder.layers.0.self_attn.out_proj.bias", {kD});
  add("model.encoder.layers.0.final_layer_norm.weight", {kD});
  add("model.encoder.layers.0.final_layer_norm.bias", {kD});
  add("model.encoder.layers.0.fc1.weight", {kFfn, kD});
  add("model.encoder.layers.0.fc1.bias", {kFfn});
  add("model.encoder.layers.0.fc2.weight", {kD, kFfn});
  add("model.encoder.layers.0.fc2.bias", {kD});
  add("model.encoder.layer_norm.weight", {kD});
  add("model.encoder.layer_norm.bias", {kD});
  add("model.decoder.embed_tokens.weight", {kVocab, kD});
  add("model.decoder.embed_positions.weight", {kMaxTgt, kD});
  add("model.decoder.layers.0.self_attn_layer_norm.weight", {kD});
  add("model.decoder.layers.0.self_attn_layer_norm.bias", {kD});
  add("model.decoder.layers.0.self_attn.q_proj.weight", {kD, kD});
  add("model.decoder.layers.0.self_attn.q_proj.bias", {kD});
  add("model.decoder.layers.0.self_attn.k_proj.weight", {kD, kD});
  add("model.decoder.layers.0.self_attn.v_proj.weight", {kD, kD});
  add("model.decoder.layers.0.self_attn.v_proj.bias", {kD});
  add("model.decoder.layers.0.self_attn.out_proj.weight", {kD, kD});
  add("model.decoder.layers.0.self_attn.out_proj.bias", {kD});
  add("model.decoder.layers.0.encoder_attn_layer_norm.weight", {kD});
  add("model.decoder.layers.0.encoder_attn_layer_norm.bias", {kD});
  add("model.decoder.layers.0.encoder_attn.q_proj.weight", {kD, kD});
  add("model.decoder.layers.0.encoder_attn.q_proj.bias", {kD});
  add("model.decoder.layers.0.encoder_attn.k_proj.weight", {kD, kD});
  add("model.decoder.layers.0.encoder_attn.v_proj.weight", {kD, kD});
  add("model.decoder.layers.0.encoder_attn.v_proj.bias", {kD});
  add("model.decoder.layers.0.encoder_attn.out_proj.weight", {kD, kD});
  add("model.decoder.layers.0.encoder_attn.out_proj.bias", {kD});
  add("model.decoder.layers.0.final_layer_norm.weight", {kD});
  add("model.decoder.layers.0.final_layer_norm.bias", {kD});
  add("model.decoder.layers.0.fc1.weight", {kFfn, kD});
  add("model.decoder.layers.0.fc1.bias", {kFfn});
  add("model.decoder.layers.0.fc2.weight", {kD, kFfn});
  add("model.decoder.layers.0.fc2.bias", {kD});
  add("model.decoder.layer_norm.weight", {kD});
  add("model.decoder.layer_norm.bias", {kD});

  const auto shard_bytes = fixtures::Shard(entries);
  const std::vector<std::byte> cfg_bytes(
      reinterpret_cast<const std::byte*>(cfg.data()),
      reinterpret_cast<const std::byte*>(cfg.data()) + cfg.size());
  Write(root / "llmp-archive-root.json", R"({"format":"llmp-archive-root","format_version":1})");
  Write(revision / "config.json", cfg_bytes);
  Write(revision / "model.safetensors", shard_bytes);
  Write(
      revision / "llmp-archive.json",
      std::format(
          R"({{"format":"llmp-archive-checkpoint","format_version":1,"origin":"hf","repo":"owner/whisper","commit":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","hub":{{}},"files":[{{"path":"config.json","size":{},"git_oid":null,"lfs":false,"sha256":"{}","present":true}},{{"path":"model.safetensors","size":{},"git_oid":null,"lfs":true,"sha256":"{}","present":true}}],"variants":[{{"id":"f32","files":["model.safetensors"]}}]}})",
          cfg_bytes.size(), base::ToHex(base::Sha256().Update(cfg_bytes).Finish()),
          shard_bytes.size(), base::ToHex(base::Sha256().Update(shard_bytes).Finish())));

  const std::string rev_s = revision.string();
  const std::string store_s = store.string();
  const std::array<std::string_view, 4> args{"import", rev_s, "--store", store_s};
  std::FILE* out = std::tmpfile();
  std::FILE* err = std::tmpfile();
  ASSERT_NE(out, nullptr);
  ASSERT_NE(err, nullptr);
  const int rc = cli::Run(args, out, err);
  std::rewind(out);
  std::rewind(err);
  std::string out_text, err_text;
  for (int ch = std::fgetc(out); ch != EOF; ch = std::fgetc(out))
    out_text.push_back(static_cast<char>(ch));
  for (int ch = std::fgetc(err); ch != EOF; ch = std::fgetc(err))
    err_text.push_back(static_cast<char>(ch));
  std::fclose(out);
  std::fclose(err);
  ASSERT_EQ(rc, cli::kExitOk) << err_text;

  // The last published ID printed is the final composition; verify that the
  // archive catalog contains a `llmp-composition` event for it.
  bool saw_composition_event = false;
  for (const auto& item : std::filesystem::directory_iterator(root / "catalog/events")) {
    ASSERT_EQ(item.path().extension(), ".json");
    auto file = OpenCheckpointFile(item.path(), 0);
    ASSERT_TRUE(file);
    auto text = ReadDocument(*file, 65536, 0);
    ASSERT_TRUE(text);
    const auto json = base::json::Parse(*text);
    ASSERT_TRUE(json);
    const auto body = json->root().find("body");
    ASSERT_TRUE(body);
    const auto art = body->find("artifact");
    ASSERT_TRUE(art);
    if (art->find("format")->string() == "llmp-composition") {
      saw_composition_event = true;
      EXPECT_EQ(body->find("variant")->string(), "f32");
    }
  }
  EXPECT_TRUE(saw_composition_event) << "composition import omitted from archive catalog";
}

TEST_F(ImportWriterTest, ArchivedKokoroCompositionVerifiesConfigDigestAndRecordsCatalogEvent) {
  // Collect every tensor name and expected shape across Kokoro's four stage
  // recipes directly from the component definitions, then pack them into a
  // synthetic PyTorch zip sharing one zero-filled HalfStorage.
  std::map<std::string, std::vector<std::uint64_t>> tensor_shapes;
  for (const std::string_view comp : {"predictor", "acoustic", "source", "generator"}) {
    const auto* mapping = FindImportMapping("pytorch_zip", "kokoro", comp);
    ASSERT_NE(mapping, nullptr) << comp;
    ASSERT_NE(mapping->stage_recipe, nullptr) << comp;
    for (const auto& step : mapping->stage_recipe->steps) {
      ASSERT_EQ(step.kind, spec::RecipeStep::Kind::kNode);
      const auto* node = step.node;
      ASSERT_NE(node, nullptr);
      const auto* def = components::Find(node->component_kind, node->version);
      ASSERT_NE(def, nullptr) << node->component_kind;
      spec::ComponentRef ref{.kind = std::string(node->component_kind), .version = node->version};
      for (const auto& p : node->params) {
        if (p.value.kind == spec::ExprKind::kText)
          ref.params.push_back({.name = std::string(p.name), .value = std::string(p.value.name)});
        else
          ref.params.push_back({.name = std::string(p.name), .value = p.value.literal});
      }
      for (const auto& w : node->weights)
        ref.weights.push_back({.role = std::string(w.role), .tensor = std::string(w.tensor)});
      auto params = components::Params::Of(def->params, ref);
      ASSERT_TRUE(params.has_value()) << node->component_kind << ": " << params.error();
      components::Instance inst{.def = def,
                                .ref = &ref,
                                .params = *params,
                                .stage = {},
                                .site = components::Site::kLayer};
      ASSERT_NE(def->shapes, nullptr) << node->component_kind;
      auto shapes = def->shapes(inst);
      ASSERT_TRUE(shapes.has_value()) << node->component_kind << ": " << shapes.error();
      for (const auto& w : node->weights) {
        const auto found = std::ranges::find_if(*shapes, [&](const components::RoleShape& rs) {
          return rs.role < def->roles.size() && def->roles[rs.role].name == w.role;
        });
        ASSERT_NE(found, shapes->end()) << node->component_kind << "." << w.role;
        // Convert innermost-first RoleShape to outermost-first PyTorch dims.
        std::vector<std::uint64_t> dims;
        for (std::uint32_t d = found->rank; d-- > 0;) dims.push_back(found->ne[d]);
        tensor_shapes.try_emplace(std::string(w.tensor), std::move(dims));
      }
    }
  }
  ASSERT_FALSE(tensor_shapes.empty());

  std::uint64_t total_elems = 0;
  std::vector<std::uint64_t> offsets;
  offsets.reserve(tensor_shapes.size());
  for (const auto& [name, dims] : tensor_shapes) {
    (void)name;
    offsets.push_back(total_elems);
    std::uint64_t n = 1;
    for (const auto d : dims) n *= d;
    total_elems += n;
  }

  // Build data.pkl referencing one HalfStorage ("0") with non-overlapping offsets.
  std::vector<std::byte> pkl;
  fixtures::AppendText(pkl, "\x80\x02}(");
  bool memoized_storage = false;
  std::size_t tensor_idx = 0;
  for (const auto& [name, dims] : tensor_shapes) {
    const std::uint64_t storage_offset = offsets[tensor_idx++];
    fixtures::AppendText(pkl, "X");
    fixtures::Append(pkl, name.size(), 4);
    fixtures::AppendText(pkl, name);
    fixtures::AppendText(pkl, "ctorch._utils\n_rebuild_tensor_v2\n(");
    if (!memoized_storage) {
      fixtures::AppendText(pkl, "(X");
      fixtures::Append(pkl, 7, 4);
      fixtures::AppendText(pkl, "storage");
      fixtures::AppendText(pkl, "ctorch\nHalfStorage\n");
      fixtures::AppendText(pkl, "X");
      fixtures::Append(pkl, 1, 4);
      fixtures::AppendText(pkl, "0");
      fixtures::AppendText(pkl, "X");
      fixtures::Append(pkl, 3, 4);
      fixtures::AppendText(pkl, "cpu");
      fixtures::AppendText(pkl, "J");
      fixtures::Append(pkl, total_elems, 4);
      fixtures::AppendText(pkl, "tQq");
      fixtures::Append(pkl, 0, 1);
      memoized_storage = true;
    } else {
      fixtures::AppendText(pkl, "h");
      fixtures::Append(pkl, 0, 1);
    }
    fixtures::AppendText(pkl, "J");
    fixtures::Append(pkl, storage_offset, 4);
    fixtures::AppendText(pkl, "(");
    for (const auto d : dims) {
      fixtures::AppendText(pkl, "J");
      fixtures::Append(pkl, d, 4);
    }
    fixtures::AppendText(pkl, "t(");
    std::vector<std::uint64_t> strides(dims.size());
    std::uint64_t stride = 1;
    for (std::size_t d = dims.size(); d-- > 0;) {
      strides[d] = stride;
      stride *= dims[d];
    }
    for (const auto st : strides) {
      fixtures::AppendText(pkl, "J");
      fixtures::Append(pkl, st, 4);
    }
    fixtures::AppendText(pkl,
                         "t\x89"
                         "ccollections\nOrderedDict\n)RtR");
  }
  fixtures::AppendText(pkl, "u.");

  auto make_zip = [](const std::vector<std::pair<std::string, std::vector<std::byte>>>& files) {
    std::vector<std::byte> out;
    std::vector<std::uint32_t> offsets;
    for (const auto& [name, data] : files) {
      offsets.push_back(static_cast<std::uint32_t>(out.size()));
      fixtures::Append(out, 0x04034b50, 4);
      fixtures::Append(out, 20, 2);
      fixtures::Append(out, 0, 2);
      fixtures::Append(out, 0, 2);
      fixtures::Append(out, 0, 4);
      fixtures::Append(out, 0, 4);
      fixtures::Append(out, data.size(), 4);
      fixtures::Append(out, data.size(), 4);
      fixtures::Append(out, name.size(), 2);
      fixtures::Append(out, 0, 2);
      fixtures::AppendText(out, name);
      out.insert(out.end(), data.begin(), data.end());
    }
    const auto cd_offset = static_cast<std::uint32_t>(out.size());
    for (std::size_t i = 0; i < files.size(); ++i) {
      const auto& [name, data] = files[i];
      fixtures::Append(out, 0x02014b50, 4);
      fixtures::Append(out, 20, 2);
      fixtures::Append(out, 20, 2);
      fixtures::Append(out, 0, 2);
      fixtures::Append(out, 0, 2);
      fixtures::Append(out, 0, 4);
      fixtures::Append(out, 0, 4);
      fixtures::Append(out, data.size(), 4);
      fixtures::Append(out, data.size(), 4);
      fixtures::Append(out, name.size(), 2);
      fixtures::Append(out, 0, 2);
      fixtures::Append(out, 0, 2);
      fixtures::Append(out, 0, 2);
      fixtures::Append(out, 0, 2);
      fixtures::Append(out, 0, 4);
      fixtures::Append(out, offsets[i], 4);
      fixtures::AppendText(out, name);
    }
    const auto cd_size = static_cast<std::uint32_t>(out.size()) - cd_offset;
    fixtures::Append(out, 0x06054b50, 4);
    fixtures::Append(out, 0, 2);
    fixtures::Append(out, 0, 2);
    fixtures::Append(out, files.size(), 2);
    fixtures::Append(out, files.size(), 2);
    fixtures::Append(out, cd_size, 4);
    fixtures::Append(out, cd_offset, 4);
    fixtures::Append(out, 0, 2);
    return out;
  };

  std::vector<std::byte> storage_bytes(total_elems * 2, std::byte{0});
  const auto pth_bytes = make_zip({
      {"archive/data.pkl", pkl},
      {"archive/data/0", storage_bytes},
  });

  const std::string good_cfg =
      R"({"istftnet":{"gen_istft_hop_size":5},"plbert":{"hidden_size":768}})";
  const std::string bad_cfg =
      R"({"istftnet":{"gen_istft_hop_size":6},"plbert":{"hidden_size":768}})";
  ASSERT_EQ(good_cfg.size(), bad_cfg.size());

  const auto root = dir_ / "archive";
  const auto revision = root / "hf/owner/kokoro@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const auto store = dir_ / "store";
  Write(root / "llmp-archive-root.json", R"({"format":"llmp-archive-root","format_version":1})");
  Write(revision / "kokoro-v1_0.pth", pth_bytes);
  Write(
      revision / "llmp-archive.json",
      std::format(
          R"({{"format":"llmp-archive-checkpoint","format_version":1,"origin":"hf","repo":"owner/kokoro","commit":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","hub":{{}},"files":[{{"path":"config.json","size":{},"git_oid":null,"lfs":false,"sha256":"{}","present":true}},{{"path":"kokoro-v1_0.pth","size":{},"git_oid":null,"lfs":true,"sha256":"{}","present":true}}],"variants":[]}})",
          good_cfg.size(), base::ToHex(base::Sha256().Update(good_cfg).Finish()), pth_bytes.size(),
          base::ToHex(base::Sha256().Update(pth_bytes).Finish())));

  // 1. Same-size corrupted config.json must be rejected by archive SHA-256 check.
  Write(revision / "config.json", bad_cfg);
  {
    const std::string rev_s = revision.string(), store_s = store.string();
    const std::array<std::string_view, 4> args{"import", rev_s, "--store", store_s};
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    ASSERT_NE(out, nullptr);
    ASSERT_NE(err, nullptr);
    EXPECT_EQ(cli::Run(args, out, err), cli::kExitFailure);
    std::fclose(out);
    std::fclose(err);
  }

  // 2. Valid config.json succeeds and records a `llmp-composition` catalog event.
  Write(revision / "config.json", good_cfg);
  {
    const std::string rev_s = revision.string(), store_s = store.string();
    const std::array<std::string_view, 4> args{"import", rev_s, "--store", store_s};
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    ASSERT_NE(out, nullptr);
    ASSERT_NE(err, nullptr);
    const int rc = cli::Run(args, out, err);
    std::rewind(err);
    std::string err_text;
    for (int ch = std::fgetc(err); ch != EOF; ch = std::fgetc(err))
      err_text.push_back(static_cast<char>(ch));
    std::fclose(out);
    std::fclose(err);
    ASSERT_EQ(rc, cli::kExitOk) << err_text;
  }

  bool saw_composition_event = false;
  for (const auto& item : std::filesystem::directory_iterator(root / "catalog/events")) {
    ASSERT_EQ(item.path().extension(), ".json");
    auto file = OpenCheckpointFile(item.path(), 0);
    ASSERT_TRUE(file);
    auto text = ReadDocument(*file, 65536, 0);
    ASSERT_TRUE(text);
    const auto json = base::json::Parse(*text);
    ASSERT_TRUE(json);
    const auto body = json->root().find("body");
    ASSERT_TRUE(body);
    const auto art = body->find("artifact");
    ASSERT_TRUE(art);
    if (art->find("format")->string() == "llmp-composition") {
      saw_composition_event = true;
      EXPECT_EQ(body->find("variant")->string(), "kokoro-v1_0.pth");
    }
  }
  EXPECT_TRUE(saw_composition_event) << "kokoro composition omitted from archive catalog";
}

TEST_F(ImportWriterTest, GgufFileArchiveVariantSelectsAndIdentifies) {
  const auto root = dir_ / "archive_gguf_file";
  const auto revision =
      root / "hf/unsloth/Inkling-2-Mini-GGUF@8078d149286eec7193795413b9e0643da6d11fa1";
  const auto bytes = Gguf(Tiny());
  Write(root / "llmp-archive-root.json", R"({"format":"llmp-archive-root","format_version":1})");
  const std::string rel = "Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file";
  Write(revision / rel, bytes);
  const std::string digest = base::ToHex(base::Sha256().Update(bytes).Finish());
  const std::string manifest = std::format(
      R"({{"format":"llmp-archive-checkpoint","format_version":1,"origin":"hf",)"
      R"("repo":"unsloth/Inkling-2-Mini-GGUF",)"
      R"("commit":"8078d149286eec7193795413b9e0643da6d11fa1","hub":{{}},)"
      R"("files":[{{"path":"{}","size":{},"git_oid":null,"lfs":true,"sha256":"{}","present":true}}],)"
      R"("variants":[{{"id":"Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL","role":"weights","present":true,)"
      R"("files":["{}"]}}]}})",
      rel, bytes.size(), digest, rel);
  Write(revision / "llmp-archive.json", manifest);

  auto archive = FindArchiveInput(revision / "Mainline_Support");
  ASSERT_TRUE(archive && *archive)
      << test_support::Failed(archive, &Error::ToString).value_or("missing archive");
  auto selected = SelectArchiveSource(**archive, revision / "Mainline_Support");
  ASSERT_TRUE(selected) << test_support::Failed(selected, &Error::ToString).value_or("");
  EXPECT_EQ(*selected, revision / rel);

  Checkpoint source{.container = "gguf", .architecture = "lfm2moe"};
  source.files.push_back({.name = "Inkling-2-Mini-UD-Q8_K_XL.gguf_file",
                          .path = revision / rel,
                          .bytes = bytes.size()});
  auto identities = ArchiveIdentities(**archive, source);
  ASSERT_TRUE(identities) << test_support::Failed(identities, &Error::ToString).value_or("");
  ASSERT_EQ(identities->size(), 1U);
  ASSERT_TRUE((*identities)[0].has_value());
  EXPECT_EQ(base::ToHex(*(*identities)[0]), digest);
}

}  // namespace
}  // namespace llmp::import
