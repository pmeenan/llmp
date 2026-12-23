// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// One owned target/MTP composition, two owners with different pending spans:
// the published v1 ModelOpt target (eee2c08a) and its MTP drafter (bb49b7da)
// from the v1 store (failing without them). This is same-implementation
// state/capture evidence, not a quality comparison.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "base/sha256.h"
#include "compiler_inventory.h"
#include "corpus_score.h"
#include "engine/decoding.h"
#include "engine/model_runner.h"
#include "engine/paged_weights.h"
#include "engine/prompt_wave.h"
#include "expected_error.h"
#include "kernels/ggml/plan_step.h"
#include "planner/plan.h"
#include "platform/host_probe.h"
#include "runtime/component_build.h"
#include "runtime/memory_guard.h"
#include "runtime/model_settings.h"
#include "v1_frozen.h"

namespace {
namespace en = llmp::engine;
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
namespace rt = llmp::runtime;
namespace ts = llmp::test_support;
namespace fs = std::filesystem;
using llmp::test_support::Failed;
constexpr std::uint64_t kMiB = 1ULL << 20, kGiB = 1ULL << 30;
constexpr std::uint64_t kDomain = 104 * kGiB;
constexpr std::uint32_t kVocabulary = 248320, kDraftLimit = 32768;
// Factory: at most fourteen classes for each of lone/joined owners, including
// both full-row and device-token prompt outputs and the device sampler's
// decode (T6a-2) and verify (SampSpec). Actual
// script: two lone prompts + two companion tails + three joined shapes and a
// headless drain of the longer pending span (BP-22).
// Commit: three possible accepted widths for each of two real slots.
// Plus the MTP catch-up prebuild (ComponentSetupShapes, b8898c61a): a lone
// owner's draft of each accepted-row count 1..3 and the 3 x 3 joined pairs
// (r0, r1), some of which coincide with the classes above.
constexpr std::size_t kVerifyRows = 3;
constexpr std::size_t kFactoryClasses =
    2 * (2 + 2 + 4 + 4 + 2) + kVerifyRows + kVerifyRows * kVerifyRows;
constexpr std::size_t kClasses = kFactoryClasses + 2 * 2 + 6 + 2 * 3;
constexpr std::uint64_t kProgram = 64 * kMiB;
constexpr std::uint64_t kNodes = llmp::ir::Graph::kMaxNodes;
constexpr std::uint64_t kTensors = llmp::ir::Graph::kMaxTensors;
// A verify can save four GDN intermediates and one PLE carry per
// layer/owner. Actual source has fewer; account for all 48 layers.
constexpr std::uint64_t kSaves = 5 * 48 * 2;
constexpr std::uint64_t kDescriptors = kTensors + 16 + (8 + 23) * kNodes + 4 * kSaves;
constexpr std::uint64_t kCompiler =
    llmp::test_support::compiler_inventory::GraphBytes(kNodes, kTensors) +
    4096 * (kNodes + kTensors) +
    llmp::test_support::compiler_inventory::NativeBytes(kDescriptors, kTensors) + 64 * kMiB;
constexpr std::uint64_t kRetained = (kClasses + 1) * (kProgram + 4096 * en::kGraphNodeHostBytes);
constexpr std::uint64_t kMetadata = 2 * kGiB, kObservations = 256 * kMiB;
// Actual proof descriptor storage is already counted by GraphBytes; retain
// every reviewed category and round only the resulting paid total to extents.
constexpr std::uint64_t kHostRequired = kCompiler + kRetained + kMetadata + kObservations;
constexpr std::uint64_t kHost = ((kHostRequired + 2 * kMiB - 1) / (2 * kMiB)) * (2 * kMiB);
static_assert(kCompiler + kRetained + kMetadata + kObservations <= kHost);
static_assert(kNodes == 65536 && kTensors == 131072);
static_assert(sizeof(llmp::ir::Node) <= 208 && sizeof(llmp::ir::TensorDesc) == 176);
static_assert(sizeof(pl::Selected) <= 128);
static_assert(sizeof(llmp::kernels::ggml::PlanStep) <= 64);
static_assert(sizeof(std::string) <= 32 && sizeof(en::SlotLifecycle::Range) <= 24);
constexpr std::string_view kTarget =
    "3d39c0923f2418aaefd4aa2cebe7dbe09bfac67ea7a238d5ea44103012dabc58";
constexpr std::string_view kDrafter =
    "bc667e074fd32293f691d4aa81285171f9d07916be236394c3fd8ec2174ec5b4";

std::string Env(const char* name) {
  const auto* value = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
  return value ? value : "";
}
llmp::base::Sha256Digest Hash(std::span<const std::byte> bytes) {
  return llmp::base::Sha256{}.Update(bytes).Finish();
}
// Fixed stack read before JSON/source/graph construction; source spellings
// cannot exceed the reviewed compiler's owned-string bound. Without a digest
// `size` is an upper bound: manifest.json records the importer's build and
// output, which a re-import changes under the same artifact ID.
en::Status Metadata(const fs::path& file, std::uint64_t size,
                    std::optional<std::string_view> digest, bool spellings) {
  std::error_code ec;
  const std::uint64_t actual = fs::file_size(file, ec);
  if (ec || (digest ? actual != size : actual > size))
    return std::unexpected("metadata extent changed");
  std::FILE* in = std::fopen(file.c_str(), "rb");
  if (!in) return std::unexpected("metadata open failed");
  std::array<std::byte, 65536> buffer{};
  llmp::base::Sha256 hash;
  bool quoted = false, valid = true;
  std::size_t length = 0;
  std::uint64_t total = 0;
  while (const auto got = std::fread(buffer.data(), 1, buffer.size(), in)) {
    if (digest) hash.Update(std::span(buffer).first(got));
    total += got;
    if (spellings)
      for (const auto byte : std::span(buffer).first(got)) {
        const char c = static_cast<char>(byte);
        if (c == '\\') valid = false;
        if (c == '"') {
          quoted = !quoted;
          length = 0;
        } else if (quoted && ++length > 192)
          valid = false;
      }
  }
  const bool failed = std::ferror(in) != 0;
  const auto closed = std::fclose(in);
  if (failed || closed || total != actual || !valid || (spellings && quoted) ||
      (digest && llmp::base::ToHex(hash.Finish()) != *digest))
    return std::unexpected("metadata hash or source-name bound changed");
  return {};
}
struct Record {
  pl::StepShape shape;
  ts::CorpusPlanRecord selected;
  bool measured = false;
  std::uint64_t pool_bytes = 0;
  std::vector<std::uint64_t> parameters;
  bool parameterized = false;
};
struct Saved {
  std::uint32_t positions = 0;
  std::vector<en::SlotLifecycle::Range> pages, footprint;
  void* data = nullptr;
  std::uint64_t bytes = 0;
  std::vector<std::int32_t> history;
};
struct Lifetime {
  en::PagedNode node{{.slot_bytes = en::kSlabSlotBytes}};
  std::array<Record, kClasses> records{};
  std::size_t count = 0;
  std::shared_ptr<void> keep;
  std::unique_ptr<en::ModelRunner> runner;
  en::StepSource* source = nullptr;
  std::vector<en::PagedModel*> entered;
  std::optional<en::WaveComposer> composer;
  std::optional<en::DecodingOrchestrator> decoder;
  en::DecodingMode mode;
  std::array<std::vector<std::int32_t>, 2> history;
  std::array<Saved, 2> saved;
  std::array<llmp::base::Sha256Digest, 2> final_state{};
  std::array<llmp::base::Sha256Digest, 3 * 2 * 3> reference{};
  std::array<std::uint32_t, 2> draft_pass{};
  std::unique_ptr<float[]> floats;
  std::vector<llmp::catalog::ExtentId> state_extents;
  void* readback = nullptr;
  std::uint64_t state_capacity = 0, finite_rows = 0, exact_rows = 0, changed_rows = 0;
  std::uint32_t unit = 0, pass = 0, completed_units = 0, draft_width = 0;
  std::uint32_t restored_owners = 0, spilled_owners = 0;
  std::array<std::uint64_t, 2> catch_up_runs{};
  std::uint64_t changed_graph_replays = 0;
  bool warmup = true, retirement_attempted = false, retired = false;
  fs::path scratch;
  bool Retire() {
    if (retirement_attempted) return retired;
    // PagedNode records teardown entry before fencing. A failed first fence
    // must never be retried through its already-torn-down success path.
    retirement_attempted = true;
    auto result = node.TearDown(entered);
    if (!result) {
      ADD_FAILURE() << "retaining complete unknown MTP owner: " << result.error();
      return false;
    }
    retired = true;
    return true;
  }
};
struct RetainUnknown {
  void operator()(Lifetime* p) const {
    if (p->Retire()) delete p;
  }
};
using Owner = std::unique_ptr<Lifetime, RetainUnknown>;

class RecordedSource final : public en::StepSource {
 public:
  RecordedSource(std::unique_ptr<en::StepSource> source, Lifetime& life)
      : inner_(std::move(source)), life_(life) {}
  pl::PlanKey KeyBase() const override { return inner_->KeyBase(); }
  en::Status PrepareExecution() override { return inner_->PrepareExecution(); }
  en::Status CheckExecutionUse(en::NumericalUse use) const override {
    return inner_->CheckExecutionUse(use);
  }
  en::Status CheckExecutionShape(const pl::StepShape& s) const override {
    return inner_->CheckExecutionShape(s);
  }
  auto ExecutionIdentity() const
      -> std::expected<std::optional<llmp::base::Sha256Digest>, std::string> override {
    return inner_->ExecutionIdentity();
  }
  void EmitShapeParameters(const pl::StepShape& s,
                           llmp::model::ShapeParameterSink& sink) const override {
    inner_->EmitShapeParameters(s, sink);
  }
  std::expected<en::SpecializationChange, en::SpecializationError> NextSpecializationChange(
      const en::SpecializationRequest& request) const override {
    return inner_->NextSpecializationChange(request);
  }

  bool UsesSideRows(std::uint16_t stage) const override { return inner_->UsesSideRows(stage); }
  en::Status SideRows(std::uint16_t stage, std::uint16_t component, std::span<const std::int32_t> h,
                      std::uint32_t p, std::span<std::int32_t> out) const override {
    return inner_->SideRows(stage, component, h, p, out);
  }
  auto CommitBuffers(std::uint16_t stage, std::uint32_t rows) const
      -> std::expected<std::vector<en::CommitBuffer>, std::string> override {
    return inner_->CommitBuffers(stage, rows);
  }
  auto Build(const pl::StepShape& shape, const kn::Addresses& a)
      -> std::expected<std::unique_ptr<kn::StepProgram>, std::string> override {
    auto records = std::span(life_.records).first(life_.count);
    auto it = std::ranges::find(records, shape, &Record::shape);
    if (it == records.end())
      return std::unexpected(std::format("unpaid MTP shape stage{} phase{} rows{} owners{}",
                                         shape.stage, static_cast<unsigned>(shape.phase),
                                         shape.rows(), shape.segments.size()));
    auto params = inner_->ShapeParameters(shape);
    if (params.size() > 64 || (it->parameterized && params != it->parameters))
      return std::unexpected("MTP shape parameters changed within a paid class");
    if (!it->parameterized) {
      it->parameters = std::move(params);
      it->parameterized = true;
    }
    if (!a.measuring() && !it->measured)
      return std::unexpected("MTP shape was not measured before bound construction");
    auto p = inner_->Build(shape, a);
    if (!p) return std::unexpected(p.error());
    if ((*p)->host_bytes() > kProgram || (*p)->launches() > 4096)
      return std::unexpected("MTP program exceeds retained payment");
    if (a.measuring()) {
      it->measured = true;
      it->pool_bytes = (*p)->pool_bytes();
      return std::move(*p);
    }
    if ((*p)->pool_bytes() != it->pool_bytes)
      return std::unexpected("measured and bound MTP pool requirements differ");
    return std::make_unique<ts::CorpusProgram>(std::move(*p), it->selected);
  }

 private:
  std::unique_ptr<en::StepSource> inner_;
  Lifetime& life_;
};

pl::StepShape Shape(std::uint16_t stage, pl::Phase phase,
                    std::initializer_list<std::pair<std::uint8_t, std::uint32_t>> owners,
                    std::uint32_t outputs, std::uint32_t cells = 256) {
  pl::StepShape out{.stage = stage, .phase = phase, .segments = {}, .read_align = 256};
  for (const auto [slot, rows] : owners)
    out.segments.push_back({.slot = slot,
                            .rows = rows,
                            .past = 0,
                            .read_cells = cells,
                            .outputs = outputs,
                            .group = 0,
                            .want_head = outputs != 0});
  return out;
}
en::Status Add(Lifetime& life, const pl::StepShape& shape) {
  if (std::ranges::find(std::span(life.records).first(life.count), shape, &Record::shape) !=
      std::span(life.records).first(life.count).end())
    return {};
  if (life.count == life.records.size())
    return std::unexpected("paid MTP class inventory exceeded");
  auto& r = life.records[life.count++];
  r.shape = shape;
  r.selected.rows = shape.rows();
  return {};
}
en::Status SetUp(Lifetime& life) {
  auto& node = life.node;
  if (ggml_tensor_overhead() > 512)
    return std::unexpected("compiler source/ABI construction bound changed");
  node.SetHostFloor(0);
  if (auto x = node.Open(); !x) return x;
  const auto occupied = node.catalog().OccupancyOf(node.domain()).Total().value();
  if (occupied > kDomain - kHost) return std::unexpected("host prepayment exceeds domain");
  auto paid = node.catalog().AddExtent({.domain = node.domain(),
                                        .memory_class = llmp::catalog::MemoryClass::kRuntime,
                                        .recovery = llmp::catalog::Recovery::kPinned,
                                        .size = llmp::base::Bytes(kHost),
                                        .content = {}},
                                       true);
  if (!paid) return std::unexpected("host construction prepayment refused");
  life.floats = std::make_unique<float[]>(kVocabulary);
  const auto store = fs::path(ts::V1Store());
  for (const auto& [id, index_bytes, index_hash, spec_bytes, spec_hash] : std::array{
           std::tuple{
               kTarget, 8243777ULL,
               std::string_view{"aa7f6edbbc45ffc1d1090e47b9415bc83b8fd698d7c0dfb768a5f0963264f96d"},
               176905ULL,
               std::string_view{
                   "a0616ef9ffcc02c44ada33a76ce4b3c682870ef851b7c249d058f515e5f32aeb"}},
           std::tuple{
               kDrafter, 159859ULL,
               std::string_view{"c20f71e3c79ad0505f24a5f822a8a644d53a3cdfc4e962e4e34533a508cee316"},
               181430ULL,
               std::string_view{
                   "5ad45128ab6cbbdda3bca64fd1a5dba3fc59522c310fb412b865998d2977191c"}}}) {
    if (auto x = Metadata(store / id / "index.json", index_bytes, index_hash, true); !x) return x;
    if (auto x = Metadata(store / id / "spec.json", spec_bytes, spec_hash, true); !x) return x;
    // About 3.7x the largest measured manifest (69,223 bytes), far below
    // artifact::kMaxManifestBytes.
    if (auto x = Metadata(store / id / "manifest.json", 256 * 1024, std::nullopt, true); !x)
      return x;
    if (auto x =
            Metadata(store / id / "meta/config.json", 109897,
                     "2d655dfa625c3c018f9685031367bc83f8532d3faf3333d7c838b2bdc13b8a7e", false);
        !x)
      return x;
  }
  std::vector<en::NumericalStage> stages;
  for (std::uint16_t stage = 0; stage < 2; ++stage) {
    en::NumericalStage s{.stage = stage,
                         .name = stage ? "mtp" : "target",
                         .uses = {en::NumericalUse::kPrompt, en::NumericalUse::kDecode,
                                  en::NumericalUse::kSpeculative},
                         .phases = {}};
    const auto add = [&](pl::Phase p, std::uint32_t rows) {
      s.phases.push_back(
          {.phase = p, .max_owners = 2, .max_owner_rows = rows, .max_total_rows = 2ULL * rows});
    };
    if (stage)
      add(pl::Phase::kDraft, 16);
    else {
      add(pl::Phase::kPrefill, 16);
      add(pl::Phase::kDecode, 1);
      add(pl::Phase::kVerify, 3);
      add(pl::Phase::kCommit, 3);
    }
    stages.push_back(std::move(s));
  }
  auto domain = en::NumericalDomain::Create(std::move(stages));
  if (!domain) return std::unexpected(domain.error());
  llmp::config::ModelEntry entry;
  entry.name = "joined-mtp";
  entry.artifact = kTarget;
  entry.drafter = kDrafter;
  entry.overrides["max_slots"] = std::int64_t{2};
  entry.overrides["context"] = std::int64_t{512};
  entry.overrides["prefill_chunk"] = std::int64_t{16};
  entry.overrides["wave_read_align"] = std::int64_t{256};
  entry.overrides["draft_rows"] = std::int64_t{2};
  entry.overrides["draft_vocab"] = std::int64_t{kDraftLimit};
  // The paid domain above verifies the drafter's 1 + draft_rows rows. Beside
  // a drafter, history drafts default on (hybrid, fc7906866) and would add
  // 1 + history_rows-row verify setup shapes this fixture does not drive.
  entry.overrides["history_rows"] = std::int64_t{0};
  auto facts = rt::ReadArtifactFacts(entry, store);
  if (!facts) return std::unexpected(facts.error());
  if (facts->drafter_selected_rows != 47172 || facts->composed_draft_vocab != kDraftLimit)
    return std::unexpected("fixture no longer tests narrowing the actual selected head");
  auto resolved = rt::ResolveSettings(entry, *facts, nullptr, false);
  if (!resolved) return std::unexpected(resolved.error());
  const auto& settings = *resolved;
  if (settings.draft_vocab.value != kDraftLimit || !settings.bound_spec)
    return std::unexpected("settings did not retain the narrowed composed identity");
  rt::ComponentBuildOptions options{
      .target_policy = {},
      .prefill_lookahead = false,
      .prepare_state = false,
      .state_only_prefill = false,
      .execution_domain = std::make_shared<const en::NumericalDomain>(std::move(*domain))};
  // Weight placement (row-table paging) fits the paid domain the inventory
  // below is checked against, not the host's free memory (RE-114).
  options.residency_cap = kDomain;
  options.validate_program = [&life](const kn::LowerInput& in,
                                     const kn::StepProgram& program) -> en::Status {
    if (!in.token) return std::unexpected("token source metadata is required");
    const auto& shape = in.token->shape;
    if (shape.stage > 1 || shape.segments.size() > 2 || in.token->context != 512 ||
        in.token->step.saves.size() > kSaves)
      return std::unexpected("actual lowered source escapes paid owner/stage domain");
    if (shape.phase == pl::Phase::kCommit) return {};
    std::array<bool, 2> seen{};
    for (const auto& output : program.outputs()) {
      if (output.features()) continue;
      if (output.segment >= shape.segments.size() || seen[output.segment])
        return std::unexpected("duplicate or foreign head owner");
      const auto& own = shape.segments[output.segment];
      if (own.greedy) continue;  // factory separately measures ordinary device-token variants
      if (!own.want_head || !in.token->step.logits.valid() ||
          output.tensor != in.token->step.logits)
        return std::unexpected("full head is not the source's actual logits");
      const auto width = shape.stage ? life.draft_width : kVocabulary;
      const auto& tensor = in.token->step.graph.tensor(in.token->step.logits);
      if (tensor.format.encoding != llmp::format::Encoding::kF32 || tensor.shape().ne[0] != width ||
          output.bytes != std::uint64_t{width} * own.outputs * sizeof(float))
        return std::unexpected("actual full-head geometry differs");
      seen[output.segment] = true;
    }
    for (std::size_t i = 0; i < shape.segments.size(); ++i)
      if (shape.segments[i].want_head && !shape.segments[i].greedy && !seen[i])
        return std::unexpected("actual owner head was omitted");
    return {};
  };
  auto build = rt::ComponentLlmBuild(node, store, entry, 0, std::move(options));
  auto parts = build(settings);
  if (!parts) return std::unexpected(parts.error());
  if (parts->config.slots.spec != *settings.bound_spec)
    return std::unexpected("actual factory spec differs from the resolved override identity");
  if (parts->logit_width != kVocabulary || parts->config.slots.stages.size() != 2 ||
      parts->config.setup_shapes.size() > kFactoryClasses || parts->caps.max_segments < 2 ||
      parts->mode.drafters.size() != 1) {
    std::string shapes;
    for (const auto& s : parts->config.setup_shapes) {
      shapes += std::format(" {}/{}:", s.stage, static_cast<int>(s.phase));
      for (const auto& g : s.segments)
        shapes += std::format("{}x{}o{},", g.slot, g.rows, g.outputs);
    }
    return std::unexpected(std::format(
        "factory left the paid target/MTP domain ({} setup shapes, at most {}; stage/phase: "
        "slot x rows o outputs:{})",
        parts->config.setup_shapes.size(), kFactoryClasses, shapes));
  }
  const auto& ids = parts->mode.drafters[0].head_ids;
  auto width = en::DrafterHeadRows(parts->mode.drafters[0], kVocabulary);
  if (!width || *width != kDraftLimit || !ids || ids->size() != *width)
    return std::unexpected("factory omitted the actual selected-head vocabulary");
  // In range and strictly ascending.
  for (std::size_t i = 0; i < ids->size(); ++i)
    if ((*ids)[i] < 0 || std::cmp_greater_equal((*ids)[i], kVocabulary) ||
        (i != 0 && (*ids)[i - 1] >= (*ids)[i]))
      return std::unexpected("draft vocabulary IDs must be in range and strictly ascending");
  life.draft_width = *width;  // Set before any runner setup/lowering.
  // Consume the factory's already-read immutable table, not another source
  // read or a prefix assumption. The source itself still owns device mapping.
  testing::Test::RecordProperty("draft_head_rows", std::to_string(*width));
  testing::Test::RecordProperty("draft_head_id_rows", std::to_string(ids->size()));
  testing::Test::RecordProperty("draft_head_ids_sha256",
                                llmp::base::ToHex(Hash(std::as_bytes(std::span(*ids)))));
  parts->mode.drafters[0].device_tokens = false;
  // The fixture's closed shape script verifies every drafted row; a verify
  // width chosen from measured step costs (VerifyWidthSelector, 14075e61b)
  // would plan plain decodes and narrower verifies it does not pay (RE-114).
  parts->mode.drafters[0].adaptive_verify = false;
  life.keep = parts->keep;
  parts->config.slots.spill_directory = life.scratch / "spill";
  for (const auto& s : parts->config.setup_shapes)
    if (auto x = Add(life, s); !x) return x;
  const auto actual = std::array{Shape(0, pl::Phase::kPrefill, {{0, 6}}, 0),
                                 Shape(0, pl::Phase::kPrefill, {{1, 4}}, 0),
                                 Shape(0, pl::Phase::kPrefill, {{0, 1}}, 1),
                                 Shape(0, pl::Phase::kPrefill, {{1, 1}}, 1),
                                 Shape(1, pl::Phase::kDraft, {{0, 6}}, 0),
                                 Shape(1, pl::Phase::kDraft, {{1, 4}}, 0),
                                 Shape(1, pl::Phase::kDraft, {{0, 1}, {1, 1}}, 1),
                                 Shape(1, pl::Phase::kDraft, {{1, 2}}, 0),
                                 Shape(1, pl::Phase::kDraft, {{0, 2}, {1, 2}}, 1),
                                 Shape(0, pl::Phase::kVerify, {{0, 3}, {1, 3}}, 3)};
  auto composition = en::WaveComposer::Make(
      parts->caps, std::vector<en::StageReads>{{.context = 512, .read_align = 256},
                                               {.context = 512, .read_align = 256}});
  if (!composition) return std::unexpected(composition.error());
  for (const auto& s : actual) {
    std::vector<en::PendingWork> pending;
    for (const auto& segment : s.segments)
      pending.push_back({.slot = segment.slot,
                         .stage = s.stage,
                         .phase = s.phase,
                         .past = segment.past,
                         .rows = segment.rows,
                         .outputs = segment.outputs,
                         .want_head = segment.want_head});
    auto composed = composition->Compose(pending);
    if (!composed.refused.empty() || composed.steps.size() != 1 ||
        composed.steps.front().shape.segments.size() != s.segments.size())
      return std::unexpected("actual batching cannot compose the closed fixture shape");
    if (auto x = Add(life, composed.steps.front().shape); !x) return x;
  }
  for (std::uint8_t slot = 0; slot < 2; ++slot)
    for (std::uint32_t rows = 1; rows <= 3; ++rows)
      if (auto x = Add(life, Shape(0, pl::Phase::kCommit, {{slot, rows}}, 0, 512)); !x) return x;
  parts->config.setup_shapes.clear();
  for (const auto& r : std::span(life.records).first(life.count))
    if (r.shape.phase != pl::Phase::kCommit) parts->config.setup_shapes.push_back(r.shape);
  // Setup measures slot-zero commits itself. Measure the same real slot-one
  // binding classes too, without changing actual setup/workspace accounting.
  for (const auto& r : std::span(life.records).first(life.count))
    if (r.shape.phase == pl::Phase::kCommit && r.shape.segments[0].slot == 1)
      parts->config.setup_shapes.push_back(r.shape);
  auto source = std::make_unique<RecordedSource>(std::move(parts->source), life);
  life.source = source.get();
  auto runner = en::ModelRunner::Create(node, std::move(parts->config), std::move(source), 0, 0);
  if (!runner) return std::unexpected(runner.error());
  life.runner = std::move(*runner);
  life.entered.push_back(life.runner.get());
  if (auto x = life.runner->Setup(); !x) return x;
  if (!std::ranges::all_of(std::span(life.records).first(life.count),
                           [](const auto& r) { return r.measured; }))
    return std::unexpected("an actual class was not measured");
  const auto before = node.catalog().OccupancyOf(node.domain()).Total().value();
  const auto a = life.runner->activations_needed(),
             pool = std::max<std::uint64_t>(en::kPagedExtent, life.runner->pool_needed());
  if (before > kDomain || a > kDomain - before || pool > kDomain - before - a ||
      2 * en::kPagedExtent > kDomain - before - a - pool)
    return std::unexpected("workspace exceeds paid domain");
  // Catalog reservations already name the complete target+MTP places and
  // every state region, but no model payload has been read. Conservatively
  // require that whole inventory, real measured workspace and all three
  // state-copy buffers fit together before registration/first request.
  for (std::size_t stage = 0; stage < 2; ++stage) {
    // A region packs its tensors at 256 bytes; its copy buffer takes whole
    // extents (a region's size need not be one).
    const auto region = life.runner->slots().layout(stage).bytes;
    const auto bytes = (region + en::kPagedExtent - 1) / en::kPagedExtent * en::kPagedExtent;
    if (!region || bytes > 512 * kMiB)
      return std::unexpected("state copy capacity exceeds the admitted physical domain");
    life.state_capacity += bytes;
  }
  std::uint64_t whole = 0;
  for (const auto& [id, extent] : node.catalog().ExtentsOf(node.domain())) {
    (void)id;
    if (extent.descriptor.size.value() > kDomain - whole)
      return std::unexpected("complete catalog inventory exceeds domain before weights");
    whole += extent.descriptor.size.value();
  }
  for (const auto bytes :
       std::array<std::uint64_t, 4>{a, pool, 3 * life.state_capacity, 2 * en::kPagedExtent}) {
    if (bytes > kDomain - whole)
      return std::unexpected(
          "whole weight/state/workspace/copy inventory does not fit before weights");
    whole += bytes;
  }
  testing::Test::RecordProperty("complete_admitted_physical_bytes", std::to_string(whole));
  if (auto x = node.MapWorkspace(a, pool); !x) return x;
  if (auto x = node.Start(llmp::base::Bytes(kDomain)); !x) return x;
  if (auto x = life.runner->Register(); !x) return x;
  if (auto x = life.runner->Bind(); !x) return x;
  node.Run();
  if (auto x = life.runner->slots().SelectSlots(std::array{0U, 1U}); !x) return x;
  auto composer = en::WaveComposer::For(parts->caps, life.runner->slots());
  if (!composer) return std::unexpected(composer.error());
  life.composer.emplace(std::move(*composer));
  auto identity = life.source->ExecutionIdentity();
  if (!identity || !*identity) return std::unexpected("missing real backend execution identity");
  testing::Test::RecordProperty("execution_identity", llmp::base::ToHex(**identity));
  testing::Test::RecordProperty("measured_classes", std::to_string(life.count));
  // Policy below consumes only completed copies and owns no backend authority.
  // Decoder consumes this factory's exact mode.
  life.decoder.reset();
  life.mode = std::move(parts->mode);
  return {};
}

std::expected<std::int32_t, std::string> Head(Lifetime& life, std::span<const std::byte> bytes,
                                              std::uint32_t width, std::uint32_t rows) {
  if (!rows || !width || width > kVocabulary ||
      bytes.size() < std::uint64_t{width} * rows * sizeof(float))
    return std::unexpected("completed head coverage is incomplete");
  std::int32_t best = 0;
  for (std::uint32_t row = 0; row < rows; ++row) {
    std::memcpy(life.floats.get(), bytes.data() + std::uint64_t{row} * width * sizeof(float),
                width * sizeof(float));
    auto values = std::span(life.floats.get(), width);
    if (!std::ranges::all_of(values, [](float x) { return std::isfinite(x); }))
      return std::unexpected("nonfinite complete head");
    best = static_cast<std::int32_t>(std::ranges::max_element(values) - values.begin());
    ++life.finite_rows;
  }
  return best;
}
en::Status Witness(Lifetime& life, std::uint32_t slot, std::uint32_t part,
                   std::span<const std::byte> head, std::uint32_t rows) {
  if (life.warmup) return {};
  if (life.unit >= 3 || slot >= 2 || part >= 3)
    return std::unexpected("head witness coordinate overflow");
  const auto index = life.unit * 6 + slot * 3 + part;
  auto digest = Hash(head);
  if (life.pass == 0)
    life.reference[index] = digest;
  else if (life.pass < 3) {
    if (digest != life.reference[index])
      return std::unexpected("same-selected restored head differs");
    life.exact_rows += rows;
  } else if (digest != life.reference[index])
    life.changed_rows += rows;
  return {};
}
en::Status Decoder(Lifetime& life) {
  en::DecodingPolicy policy;
  policy.propose =
      [&](std::uint32_t slot, std::size_t drafter, std::span<const std::byte> bytes,
          std::uint32_t want,
          std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    if (slot >= 2 || drafter != 0 || want != 1 || life.draft_pass[slot] >= 2)
      return std::unexpected("drafter contribution coordinate differs");
    auto token = Head(life, bytes, life.draft_width, 1);
    if (!token) return std::unexpected(token.error());
    auto checked = Witness(life, slot, life.draft_pass[slot]++,
                           bytes.first(life.draft_width * sizeof(float)), 1);
    if (!checked) return std::unexpected(checked.error());
    auto mapped = en::DrafterHeadToken(life.mode.drafters[drafter],
                                       static_cast<std::uint32_t>(*token), kVocabulary);
    if (!mapped) return std::unexpected(mapped.error());
    return std::vector<std::int32_t>{*mapped};
  };
  policy.judge = [&](std::uint32_t slot, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte> bytes) -> std::expected<en::Verdict, std::string> {
    if (slot >= 2 || verified.size() != 3 || life.draft_pass[slot] != 2 ||
        bytes.size() != 3ULL * kVocabulary * sizeof(float))
      return std::unexpected("verify omits a selected draft contribution or full head");
    auto last = Head(life, bytes, kVocabulary, 3);
    if (!last) return std::unexpected(last.error());
    if (auto x = Witness(life, slot, 2, bytes, 3); !x) return std::unexpected(x.error());
    const std::uint32_t keep = slot == 0 ? 1 : 3;
    std::vector<std::int32_t> tokens(verified.begin() + 1, verified.begin() + keep);
    std::memcpy(life.floats.get(),
                bytes.data() + std::uint64_t{keep - 1} * kVocabulary * sizeof(float),
                kVocabulary * sizeof(float));
    const auto values = std::span(life.floats.get(), kVocabulary);
    tokens.push_back(static_cast<std::int32_t>(std::ranges::max_element(values) - values.begin()));
    return en::Verdict{.keep = keep, .tokens = std::move(tokens)};
  };
  auto decoder =
      en::DecodingOrchestrator::Make(*life.runner, *life.composer, life.mode, std::move(policy));
  if (!decoder) return std::unexpected(decoder.error());
  life.decoder.emplace(std::move(*decoder));
  return {};
}
en::Status PromptPrefix(Lifetime& life) {
  auto& slots = life.runner->slots();
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    const std::uint32_t rows = slot == 0 ? 6 : 4;
    for (std::uint32_t i = 0; i < rows; ++i)
      life.history[slot].push_back(static_cast<std::int32_t>(17 + slot * 100 + i));
    en::PendingWork pending{
        .slot = slot, .phase = pl::Phase::kPrefill, .rows = rows, .outputs = 0, .want_head = false};
    en::SegmentWork work{.tokens = life.history[slot]};
    const std::array<std::span<const std::int32_t>, 1> history{life.history[slot]};
    auto report = en::RunPromptWave(*life.runner, *life.composer, std::span(&pending, 1),
                                    std::span(&work, 1), history);
    if (report.outcomes.size() != 1) return std::unexpected("prompt prefix result count differs");
    if (report.outcomes[0].refusal) return std::unexpected(report.outcomes[0].refusal->what);
    if (slots.positions(slot) != rows) return std::unexpected("prompt prefix frontier differs");
    en::PendingWork companion{.slot = slot,
                              .stage = 1,
                              .phase = pl::Phase::kDraft,
                              .past = 0,
                              .rows = rows,
                              .outputs = 0,
                              .want_head = false};
    en::SegmentWork companion_work{.tokens = life.history[slot],
                                   .feature = {.kind = en::FeatureFrom::Kind::kTap, .position = 0},
                                   .history = life.history[slot]};
    auto c_report = en::RunWave(*life.runner, *life.composer, std::span(&companion, 1),
                                std::span(&companion_work, 1), /*advance=*/false);
    if (c_report.outcomes.size() != 1) return std::unexpected("companion result count differs");
    if (c_report.outcomes[0].refusal) return std::unexpected(c_report.outcomes[0].refusal->what);
  }
  return {};
}
en::Status PromptTail(Lifetime& life, bool count_head, bool spill) {
  auto& slots = life.runner->slots();
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    const std::uint32_t past = slot == 0 ? 6 : 4;
    life.history[slot].push_back(static_cast<std::int32_t>(17 + slot * 100 + past));
    en::PendingWork pending{
        .slot = slot, .phase = pl::Phase::kPrefill, .past = past, .rows = 1, .outputs = 1};
    en::SegmentWork work{.tokens = std::span(life.history[slot]).last(1)};
    const std::array<std::span<const std::int32_t>, 1> history{life.history[slot]};
    auto report = en::RunPromptWave(*life.runner, *life.composer, std::span(&pending, 1),
                                    std::span(&work, 1), history);
    if (report.outcomes.size() != 1) return std::unexpected("prompt result count differs");
    if (report.outcomes[0].refusal) return std::unexpected(report.outcomes[0].refusal->what);
    const auto saved_finite = life.finite_rows;
    auto token = Head(life, report.outcomes[0].outputs, kVocabulary, 1);
    if (!count_head) life.finite_rows = saved_finite;
    if (!token) return std::unexpected(token.error());
    life.history[slot].push_back(*token);
    if (slots.positions(slot) != past + 1) return std::unexpected("prompt frontier differs");
    life.decoder->Reset(slot);
    if (spill) {
      if (auto x = slots.Spill(slot); !x) return x;
      if (!slots.spilled(slot)) return std::unexpected("state did not spill");
      if (auto x = slots.Restore(slot); !x) return x;
      ++life.spilled_owners;
    }
  }
  return {};
}
en::Status Unit(Lifetime& life) {
  auto& slots = life.runner->slots();
  std::array<en::DecodeWork, 2> work{};
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    if (life.history[slot].size() != slots.positions(slot) + 1)
      return std::unexpected("history/frontier mismatch");
    work[slot] = {.slot = slot, .history = life.history[slot]};
  }
  life.draft_pass = {};
  const auto report = life.decoder->Step(work);
  if (!report.speculated || report.outcomes.size() != 2)
    return std::unexpected("joined unit did not speculate");
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    const auto& out = report.outcomes[slot];
    for (const auto& draft : out.drafts)
      if (draft.refusal) return std::unexpected(draft.refusal->what);
    if (out.refusal) return std::unexpected(out.refusal->what);
    if (out.drafts.size() != 1 || out.drafts[0].proposed != 2 || out.drafts[0].steps != 2 ||
        out.kept != (slot == 0 ? 1U : 3U) || out.tokens.size() != out.kept ||
        life.draft_pass[slot] != 2)
      return std::unexpected("joined unit omitted a full selected proposal/verdict");
    life.history[slot].insert(life.history[slot].end(), out.tokens.begin(), out.tokens.end());
    if (auto x = slots.Settle(slot); !x) return x;
  }
  ++life.completed_units;
  return {};
}
std::vector<en::SlotLifecycle::Range> Footprint(en::SlotLifecycle& slots, std::uint32_t slot) {
  std::vector<en::SlotLifecycle::Range> out;
  for (std::size_t stage = 0; stage < slots.stages(); ++stage)
    for (auto r : slots.live(slot, stage).used_ranges()) {
      r.region = stage;
      out.push_back(r);
    }
  return out;
}
en::Status Save(Lifetime& life) {
  auto& slots = life.runner->slots();
  if (!life.state_capacity || life.state_capacity > 1024 * kMiB)
    return std::unexpected("missing pre-admitted state buffer capacity");
  auto admitted = life.node.Call(
      [&]() -> en::Status {
        const auto used = life.node.catalog().OccupancyOf(life.node.domain()).Total().value();
        if (used > kDomain || life.state_capacity > (kDomain - used) / 3)
          return std::unexpected("three state buffers exceed paid domain");
        return {};
      },
      "joined MTP state copy payment");
  if (!admitted) return admitted;
  for (auto& saved : life.saved) {
    auto p = life.node.Pinned(life.state_capacity, 0, life.state_extents);
    if (!p) return std::unexpected(p.error());
    saved.data = *p;
  }
  auto p = life.node.Pinned(life.state_capacity, 0, life.state_extents);
  if (!p) return std::unexpected(p.error());
  life.readback = *p;
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    auto& saved = life.saved[slot];
    saved.positions = slots.positions(slot);
    saved.history = life.history[slot];
    saved.footprint = Footprint(slots, slot);
    auto ranges = slots.CheckpointRanges(slot, saved.positions);
    if (!ranges) return std::unexpected(ranges.error());
    saved.pages = std::move(*ranges);
    if (saved.pages.size() > 1024 || saved.footprint.size() > 1024)
      return std::unexpected("state range inventory exceeded");
    for (const auto& r : saved.pages) {
      if (r.region >= 2 || r.bytes > life.state_capacity - saved.bytes)
        return std::unexpected("checkpoint exceeds paid copy");
      saved.bytes += r.bytes;
    }
    if (auto x = slots.CopyState(slot, saved.data, saved.pages, true); !x) return x;
  }
  return {};
}
en::Status Restore(Lifetime& life) {
  auto& slots = life.runner->slots();
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    const auto& saved = life.saved[slot];
    if (auto x =
            slots.PrepareRestore(slot, saved.positions, saved.footprint, slots.kept_layout_id());
        !x)
      return x;
    if (auto x = slots.CopyState(slot, saved.data, saved.pages, false); !x) return x;
    if (auto x = slots.CompleteRestore(slot, saved.positions); !x) return x;
    life.decoder->Reset(slot);
    life.history[slot] = saved.history;
    if (slots.positions(slot) != saved.positions)
      return std::unexpected("restored positions differ");
    auto footprint = Footprint(slots, slot);
    if (footprint.size() != saved.footprint.size())
      return std::unexpected("restored used footprint differs");
    for (std::size_t i = 0; i < footprint.size(); ++i) {
      const auto a = footprint[i], b = saved.footprint[i];
      if (a.region != b.region || a.offset != b.offset || a.bytes != b.bytes)
        return std::unexpected("restored used ranges differ");
    }
    if (auto x = slots.CopyState(slot, life.readback, saved.pages, true); !x) return x;
    if (std::memcmp(saved.data, life.readback, saved.bytes))
      return std::unexpected("restored initialized bytes differ");
    if (!life.warmup) ++life.restored_owners;
  }
  return {};
}
// BP-22 drains the excess two rows of owner 1 without a head, then
// advances both owners together. Both captures must survive changed anchors.
std::array<Record*, 2> CatchUp(Lifetime& life) {
  std::array<Record*, 2> result{};
  for (auto& record : std::span(life.records).first(life.count)) {
    const auto& s = record.shape;
    if (s.stage != 1 || s.phase != pl::Phase::kDraft) continue;
    const auto& owners = s.segments;
    if (owners.size() == 1 && owners[0].slot == 1 && owners[0].rows == 2 && !owners[0].want_head)
      result[0] = &record;
    if (owners.size() == 2 && owners[0].slot == 0 && owners[1].slot == 1 &&
        std::ranges::all_of(owners, [](const auto& o) {
          return o.rows == 2 && o.outputs == 1 && o.want_head && !o.greedy && !o.sampled;
        }))
      result[1] = &record;
  }
  return result;
}
en::Status FinalState(Lifetime& life) {
  auto& slots = life.runner->slots();
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    if (slots.positions(slot) !=
        life.saved[slot].positions + 1U + (life.pass == 3 ? 6U : 3U) * (slot == 0 ? 1U : 3U))
      return std::unexpected("final owner frontier differs");
    auto ranges = Footprint(slots, slot);
    if (ranges.size() > 1024) return std::unexpected("final range inventory exceeded");
    std::uint64_t bytes = 0;
    for (const auto& r : ranges) {
      if (r.bytes > life.state_capacity - bytes)
        return std::unexpected("final copy exceeds paid extent");
      bytes += r.bytes;
    }
    if (auto x = slots.CopyState(slot, life.readback, ranges, true); !x) return x;
    auto digest =
        Hash({static_cast<const std::byte*>(life.readback), static_cast<std::size_t>(bytes)});
    if (life.pass == 0)
      life.final_state[slot] = digest;
    else if (life.pass < 3 && life.final_state[slot] != digest)
      return std::unexpected("same-selected final initialized state differs");
  }
  return {};
}
TEST(Qwen38JoinedMtpGpu, OwnedUnequalPendingRestoresAndChangedInputCapture) {
  if (ts::V1IdNamed("qwen38-modelopt") != kTarget ||
      ts::V1IdNamed("qwen38-modelopt-mtp") != kDrafter)
    GTEST_FAIL() << "no Qwen3.8 ModelOpt v1 target and MTP drafter in " << ts::V1Store();
  LLMP_SKIP_UNLESS_PUBLISHED(kTarget, kDrafter);
  const auto available = llmp::platform::AvailableMemoryBytes();
  ASSERT_TRUE(available);
  ASSERT_GE(*available, kDomain + rt::kUncountedMargin);
  // Its spill directory: LLMP_JOINED_MTP_SCRATCH names one to make, or it
  // makes its own under the test scratch (CTest's), removed when it ends
  // (after the owner below retires).
  struct Made {
    fs::path root;
    ~Made() {
      std::error_code ignored;
      if (!root.empty()) fs::remove_all(root, ignored);
    }
  } made;
  Owner life(new Lifetime);
  life->scratch = Env("LLMP_JOINED_MTP_SCRATCH");
  if (life->scratch.empty()) {
    const auto base = Env("LLMP_TEST_SCRATCH");
    const fs::path root = base.empty() ? fs::path(testing::TempDir()) : fs::path(base);
    std::error_code made_ec;
    fs::create_directories(root, made_ec);
    std::string name = (root / "joined-mtp-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr) << name;
    made.root = name;
    life->scratch = made.root / "run";
  }
  std::error_code ec;
  ASSERT_TRUE(fs::create_directory(life->scratch, ec));
  ASSERT_FALSE(ec);
  auto setup = ::SetUp(*life);
  ASSERT_TRUE(setup) << Failed(setup).value_or("");
  auto decoder = Decoder(*life);
  ASSERT_TRUE(decoder) << Failed(decoder).value_or("");
  auto result = life->node.WithRequest(
      0, life->runner->slots().execution(), "owned joined MTP trajectory", [&]() -> en::Status {
        if (auto x = PromptPrefix(*life); !x) return x;
        if (auto x = Save(*life); !x) return x;
        if (auto x = PromptTail(*life, true, false); !x) return x;
        if (auto x = Unit(*life); !x) return x;
        if (auto x = Restore(*life); !x) return x;
        if (auto x = PromptTail(*life, false, false); !x) return x;
        life->warmup = false;
        for (life->pass = 0; life->pass < 4; ++life->pass) {
          if (life->pass == 1 || life->pass == 2) {
            if (auto x = Restore(*life); !x) return x;
            if (auto x = PromptTail(*life, false, life->pass == 2); !x) return x;
          }
          // Continue from the completed replay without invalidating its plans.
          // Changed anchors must reuse both catch-up captures.
          if (life->pass == 3) {
            const auto programs = CatchUp(*life);
            for (std::size_t i = 0; i < programs.size(); ++i) {
              if (!programs[i] || !programs[i]->selected.runs)
                return std::unexpected("catch-up program was not run");
              life->catch_up_runs[i] = programs[i]->selected.runs;
            }
            life->changed_graph_replays = life->runner->graph_stats().replayed;
            for (auto& history : life->history)
              history.back() = (history.back() + 1) % static_cast<std::int32_t>(kVocabulary);
          }
          for (life->unit = 0; life->unit < 3; ++life->unit)
            if (auto x = Unit(*life); !x) return x;
          if (auto x = FinalState(*life); !x) return x;
        }
        return {};
      });
  ASSERT_TRUE(result) << Failed(result).value_or("");
  EXPECT_EQ(life->completed_units, 13U);
  EXPECT_EQ(life->exact_rows, 60U);
  EXPECT_EQ(life->finite_rows, 132U);
  EXPECT_EQ(life->restored_owners, 4U);
  EXPECT_EQ(life->spilled_owners, 2U);
  EXPECT_GT(life->changed_rows, 0U);
  EXPECT_EQ(life->runner->coverage().violations, 0U);
  EXPECT_GT(life->runner->graph_stats().captured, 0U);
  EXPECT_GT(life->runner->graph_stats().replayed, 0U);
  const auto programs = CatchUp(*life);
  for (std::size_t i = 0; i < programs.size(); ++i) {
    ASSERT_NE(programs[i], nullptr);
    EXPECT_GT(programs[i]->selected.runs, 0U);
    EXPECT_EQ(programs[i]->selected.runs, life->catch_up_runs[i])
        << "changed-anchor catch-up must replay both retained captures";
    EXPECT_FALSE(programs[i]->selected.implementations.empty());
  }
  EXPECT_GT(life->runner->graph_stats().replayed, life->changed_graph_replays);
  std::string plans;
  bool checked_serial_peak = false, checked_state_only = false;
  for (const auto& r : std::span(life->records).first(life->count)) {
    if (r.measured && r.shape.stage == 1 && r.shape.phase == pl::Phase::kDraft &&
        r.shape.segments.size() == 2 && r.shape.segments[0].rows == 16 &&
        r.shape.segments[1].rows == 16) {
      if (std::ranges::all_of(r.shape.segments, [](const auto& owner) {
            return owner.outputs == 1 && owner.want_head;
          })) {
        // The headed contract runs two attention calls reusing one serial
        // workspace. Four hypothetical lane copies previously inflated it
        // from 6.1MiB to 24.5MiB.
        EXPECT_GT(r.pool_bytes, 0U);
        EXPECT_LE(r.pool_bytes, 8 * kMiB);
        checked_serial_peak = true;
      } else if (std::ranges::all_of(r.shape.segments, [](const auto& owner) {
                   return owner.outputs == 0 && !owner.want_head;
                 })) {
        // Its separate state-only companion stops after cache projection
        // and stores; no attention or final head needs workspace.
        EXPECT_EQ(r.pool_bytes, 0U);
        checked_state_only = true;
      }
    }
    if (r.shape.segments.size() != 2 || r.selected.implementations.empty()) continue;
    const auto header = std::format(
        "stage={} phase={} rows={}/{} identity={} count={}\n", r.shape.stage,
        static_cast<unsigned>(r.shape.phase), r.shape.segments[0].rows, r.shape.segments[1].rows,
        llmp::base::ToHex(r.selected.identity), r.selected.implementations.size());
    if (header.size() > 2 * kMiB - plans.size()) FAIL() << "program report exceeds paid bound";
    plans += header;
    for (const auto& name : r.selected.implementations) {
      if (name.size() + 1 > 2 * kMiB - plans.size()) FAIL() << "program report exceeds paid bound";
      plans += name;
      plans += '\n';
    }
  }
  testing::Test::RecordProperty("actual_joined_programs", plans);
  testing::Test::RecordProperty("units", 13);
  testing::Test::RecordProperty("reference_head_rows", 30);
  testing::Test::RecordProperty("restored_head_rows", std::to_string(life->exact_rows));
  testing::Test::RecordProperty("changed_head_rows", std::to_string(life->changed_rows));
  testing::Test::RecordProperty("finite_head_rows", std::to_string(life->finite_rows));
  testing::Test::RecordProperty("restored_owners", std::to_string(life->restored_owners));
  testing::Test::RecordProperty("spilled_owners", std::to_string(life->spilled_owners));
  testing::Test::RecordProperty("host_payment_bytes", std::to_string(kHost));
  testing::Test::RecordProperty("compiler_construction_bytes", std::to_string(kCompiler));
  testing::Test::RecordProperty("state_copy_capacity", std::to_string(life->state_capacity));
  testing::Test::RecordProperty("drain_bound_identity",
                                llmp::base::ToHex(programs[0]->selected.identity));
  testing::Test::RecordProperty("unequal_bound_identity",
                                llmp::base::ToHex(programs[1]->selected.identity));
  testing::Test::RecordProperty("captured", std::to_string(life->runner->graph_stats().captured));
  testing::Test::RecordProperty("replayed", std::to_string(life->runner->graph_stats().replayed));
  EXPECT_TRUE(life->Retire());
  EXPECT_TRUE(checked_serial_peak);
  EXPECT_TRUE(checked_state_only);
}
}  // namespace
