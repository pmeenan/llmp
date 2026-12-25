// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Decoding modes (engine/decoding.h) on the fake device backend, over the
// fake step source (tests/support/fake_step_source.h) with a target and
// three drafter stages: an autoregressive drafter with its own cache and a
// feature tap the target writes (MTP-like), a block drafter whose ring the
// target's injection writes (DSpark-like) and an assistant that reads the
// target's cache borrowed (Gemma4-like). Two drafters as a cascade and as
// alternatives; a verify's rows accepted all, some or none, rolled back by
// truncation or by a snapshot and the model's commit; a verify refused in
// a wave, a failed one undone whole, a discarded one; one slot's drafter
// refused while its peers draft; the adaptive depth changing between
// units; the stages' admission rules and per-stage reads; verify waves at
// their owners' lone reads; the single-pass modes; and the prefill's
// outcomes keeping their place in a joined step. Then the challenges: a
// target that saves nothing, a build binding state its stage may not
// write, a cascade's second drafter refused after its first ran, an
// alternative left behind past its chunk, adaptive depth at the runner's
// verify rows, failed drafts and commits, owed work and a borrow across a
// recovery, a slot spilled between its drafts and its verify, and a failed
// verify of a target whose drafter's tap truncates (undone by nothing).

#include "engine/decoding.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "engine/paged_node.h"
#include "engine/prefill.h"
#include "engine/prompt_wave.h"
#include "engine/step_transaction.h"
#include "engine/wave_composer.h"
#include "expected_error.h"
#include "fake_step_source.h"
#include "ir/graph.h"
#include "kernels/common/recording_launch.h"
#include "model/batching.h"
#include "model/state_contract.h"
#include "planner/step_shape.h"
#include "providers/fake/fake_device_execution.h"
#include "providers/fake/fake_device_runtime.h"
#include "scheduler/scheduler.h"

namespace {

namespace en = llmp::engine;
namespace ir = llmp::ir;
namespace kn = llmp::kernels;
namespace md = llmp::model;
namespace pl = llmp::planner;
namespace ts = llmp::test_support;
using llmp::base::Bytes;
using C = md::StateTensorContract;
using Layers = std::vector<std::pair<std::uint32_t, md::StateContract>>;
constexpr std::uint64_t kExtent = en::kPagedExtent;
constexpr std::uint32_t kContext = 1024;
constexpr std::uint32_t kSlots = 3;
constexpr std::uint32_t kMaxSlots = 4;
constexpr std::uint32_t kChunk = 64;
constexpr std::uint32_t kVerifyRows = 8;
constexpr std::int32_t kFill = -7;
constexpr std::uint32_t kAll = std::numeric_limits<std::uint32_t>::max();

TEST(DrafterHeadTest, SourceRowsUseImmutableSelectedVocabulary) {
  for (unsigned protocol = 0; protocol != 3; ++protocol) {
    en::DrafterSpec drafter;
    drafter.anchored = protocol == 0;
    drafter.shape =
        protocol == 1 ? en::DrafterSpec::Shape::kBlock : en::DrafterSpec::Shape::kAutoregressive;
    drafter.head_ids = std::make_shared<const std::vector<std::int32_t>>(
        std::initializer_list<std::int32_t>{913, 7, 602});
    drafter.head_rows = 3;
    auto retained = drafter;
    drafter.head_ids.reset();
    const auto first = en::DrafterHeadToken(retained, 0, 1000);
    const auto last = en::DrafterHeadToken(retained, 2, 1000);
    ASSERT_TRUE(first);
    ASSERT_TRUE(last);
    EXPECT_EQ(*first, 913);
    EXPECT_EQ(*last, 602);
    EXPECT_FALSE(en::DrafterHeadToken(retained, 3, 1000));
    EXPECT_FALSE(en::DrafterHeadToken(retained, 0, 600));
  }
}

TEST(DrafterHeadTest, OrdinaryHeadRetainsIdentityAndBounds) {
  en::DrafterSpec drafter;
  const auto ordinary = en::DrafterHeadToken(drafter, 17, 32);
  ASSERT_TRUE(ordinary);
  EXPECT_EQ(*ordinary, 17);
  EXPECT_FALSE(en::DrafterHeadToken(drafter, 32, 32));
  EXPECT_FALSE(en::DrafterHeadToken(drafter, 0, 0));
  drafter.head_ids = std::make_shared<const std::vector<std::int32_t>>();
  EXPECT_EQ(en::DrafterHeadToken(drafter, 17, 32).value_or(-1), 17);
  drafter.head_rows = 8;
  EXPECT_EQ(en::DrafterHeadRows(drafter, 32).value_or(0), 8U);
  EXPECT_EQ(en::DrafterHeadToken(drafter, 7, 32).value_or(-1), 7);
  EXPECT_FALSE(en::DrafterHeadToken(drafter, 8, 32));
  drafter.head_rows = 33;
  EXPECT_FALSE(en::DrafterHeadRows(drafter, 32));
}

TEST(DrafterHeadTest, RefusesInvalidMappedTokenAndDomain) {
  en::DrafterSpec drafter;
  drafter.head_ids = std::make_shared<const std::vector<std::int32_t>>(
      std::initializer_list<std::int32_t>{-1, 32, 7});
  drafter.head_rows = 2;
  EXPECT_FALSE(en::DrafterHeadRows(drafter, 32));
  drafter.head_rows = 3;
  EXPECT_FALSE(en::DrafterHeadToken(drafter, 0, 32));
  EXPECT_FALSE(en::DrafterHeadToken(drafter, 1, 32));
  EXPECT_FALSE(en::DrafterHeadToken(drafter, 2, 2));
  EXPECT_FALSE(en::DrafterHeadToken(drafter, 0, UINT32_MAX));
}

// The stages.
constexpr std::uint16_t kMtp = 1, kBlock = 2, kAssistant = 3;

// What the fake drafters and the judge agree is the token at position q.
std::int32_t Truth(std::int64_t q) { return static_cast<std::int32_t>(500 + q); }

std::vector<ts::FakeRow> Rows(std::span<const std::byte> bytes) {
  std::vector<ts::FakeRow> rows(bytes.size() / sizeof(ts::FakeRow));
  if (!rows.empty()) std::memcpy(rows.data(), bytes.data(), rows.size() * sizeof(ts::FakeRow));
  return rows;
}

std::uint64_t Hash(std::span<const std::int32_t> tokens) {
  std::uint64_t h = 0;
  for (const std::int32_t t : tokens) h = ts::FakeHash(h, t);
  return h;
}

// The target: a cache (rolled back as the fixture says) and a fixed state
// rewritten by every row (snapshot, rebuilt by the commit). The MTP-like
// drafter: its own cache (truncated: its catch-up rewrites it) and a tap
// of the target's features (a position ring the target writes), read at
// 512. The DSpark-like drafter: a ring both it and the target's injection
// write. The assistant: a small ring of its own and a view of the
// target's cache.
std::vector<en::StageState> StageStates(md::Rollback kv, bool fixed,
                                        md::Rollback tap = md::Rollback::kSnapshot,
                                        md::Rollback state = md::Rollback::kSnapshot) {
  Layers target = {
      {0,
       {.tensors = {C{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 256, .rollback = kv},
                    C{.name = "state",
                      .kind = md::StateKind::kRecurrent,
                      .encoding = md::Encoding::kF32,
                      .cell_bytes = 256,
                      .cells = md::CellRule::kFixed,
                      .fixed_cells = 1,
                      .rollback = state}}}}};
  if (!fixed) target[0].second.tensors.pop_back();
  const Layers mtp = {{0,
                       {.tensors = {C{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 256},
                                    C{.name = "streams",
                                      .kind = md::StateKind::kFeatures,
                                      .encoding = md::Encoding::kF32,
                                      .cell_bytes = 256,
                                      .cells = md::CellRule::kPositionRing,
                                      .fixed_cells = 64,
                                      .rollback = tap,
                                      .target_writes = true}}}}};
  const Layers block = {{0,
                         {.tensors = {C{.name = "ring",
                                        .kind = md::StateKind::kDrafterRing,
                                        .cell_bytes = 256,
                                        .cells = md::CellRule::kPositionRing,
                                        .fixed_cells = 256,
                                        .rollback = md::Rollback::kSnapshot,
                                        .target_writes = true}}}}};
  const Layers assistant = {{0,
                             {.tensors = {C{.name = "feature",
                                            .kind = md::StateKind::kFeatures,
                                            .cell_bytes = 256,
                                            .cells = md::CellRule::kPositionRing,
                                            .fixed_cells = 16},
                                          C{.name = "kv",
                                            .kind = md::StateKind::kKv,
                                            .cell_bytes = 256,
                                            .borrowed_from_target = true,
                                            .target_layer = 0},
                                          C{.name = "rows",
                                            .kind = md::StateKind::kFeatures,
                                            .cell_bytes = 256,
                                            .cells = md::CellRule::kPerRow,
                                            .row_carry = 1}}}}};
  return {
      {.name = "target", .layout = md::Layout(target, kContext, kChunk).value(), .read_align = 0},
      {.name = "mtp", .layout = md::Layout(mtp, kContext, kChunk).value(), .read_align = 512},
      {.name = "block", .layout = md::Layout(block, kContext, kChunk).value(), .read_align = 0},
      {.name = "assistant",
       .layout = md::Layout(assistant, kContext, kChunk).value(),
       .read_align = 0}};
}

pl::StepShape Shape(std::uint16_t stage, pl::Phase phase, std::vector<pl::Segment> segments,
                    std::uint32_t align = 256, bool row_invariant = false) {
  return {.stage = stage,
          .phase = phase,
          .segments = std::move(segments),
          .row_invariant = row_invariant,
          .read_align = align};
}

pl::Segment Seg(std::uint8_t slot, std::uint32_t past, std::uint32_t rows, std::uint32_t align) {
  return {.slot = slot,
          .rows = rows,
          .past = past,
          .read_cells = static_cast<std::uint32_t>(std::min<std::uint64_t>(
              (std::uint64_t{past} + rows + align - 1) / align * align, kContext)),
          .outputs = rows,
          .group = 0,
          .want_head = true,
          .greedy = false};
}

md::Batching Caps(std::uint32_t slots = kSlots) {
  md::Batching caps;
  caps.max_segments = slots;
  return caps;
}

en::DrafterSpec Mtp(std::uint32_t depth) {
  return {.stage = kMtp,
          .shape = en::DrafterSpec::Shape::kAutoregressive,
          .max_depth = depth,
          .catch_up = true};
}
en::DrafterSpec Block(std::uint32_t depth) {
  return {
      .stage = kBlock, .shape = en::DrafterSpec::Shape::kBlock, .max_depth = depth, .fill = kFill};
}

class DecodingFixture : public ::testing::Test {
 protected:
  explicit DecodingFixture(bool direct = true)
      : node_(en::NodeSettings{.compute_streams = 1,
                               .slots = 2,
                               .copy_lane = true,
                               .slot_bytes = kExtent,
                               .direct_steps = direct}) {}
  virtual std::uint32_t Slots() const { return kSlots; }

  en::PagedNode node_;
  std::unique_ptr<en::ModelRunner> runner_;
  ts::FakeStepSource* source_ = nullptr;
  std::uint64_t fixed_ = 0;
  std::optional<en::WaveComposer> composer_;

  // The fake judge's and drafters' record.
  std::array<std::uint32_t, kMaxSlots> accept_{kAll, kAll, kAll, kAll};  // drafts a verify may keep
  bool refuse_judge_ = false;
  std::array<std::vector<std::int32_t>, kMaxSlots> verified_{};
  std::array<std::vector<ts::FakeRow>, kMaxSlots> verify_rows_{};
  std::map<std::pair<std::uint32_t, std::size_t>, std::vector<ts::FakeRow>> draft_rows_;
  std::function<void(std::uint32_t slot, std::size_t drafter)> in_propose_;
  std::uint64_t commits_ = 0;
  bool fail_commit_ = false;  // the commit refuses (nothing queued)
  // Each slot's tokens through its anchor.
  std::array<std::vector<std::int32_t>, kMaxSlots> history_{};

  virtual md::Rollback KvRollback() const = 0;
  // The target's fixed state (a snapshot its commit rebuilds); without it
  // the target has no commit.
  virtual bool TargetFixed() const { return true; }
  // The MTP's tap's rollback.
  virtual md::Rollback TapRollback() const { return md::Rollback::kSnapshot; }
  // The target's fixed state's.
  virtual md::Rollback FixedRollback() const { return md::Rollback::kSnapshot; }
  // The runner's Setup refuses these stages (setup_refusal_ says why).
  virtual bool RefusesSetup() const { return false; }
  virtual std::uint32_t MaxVerifyRows() const { return kVerifyRows; }
  virtual bool TargetUsesSideRows() const { return false; }
  std::string setup_refusal_;

  void SetUp() override {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
    ASSERT_NE(scratch, nullptr);
    std::filesystem::create_directories(scratch);
    ASSERT_TRUE(node_.Open());
    fixed_ = node_.catalog().OccupancyOf(node_.domain()).Total().value();
    const auto stages = StageStates(KvRollback(), TargetFixed(), TapRollback(), FixedRollback());
    ts::FakeSourceOptions o;
    for (const auto& s : stages) o.layouts.push_back(s.layout);
    if (TargetUsesSideRows()) {
      o.side_rows = [](std::uint16_t, std::uint16_t, std::span<const std::int32_t>, std::uint32_t,
                       std::span<std::int32_t> out) -> en::Status {
        std::ranges::fill(out, 0);
        return {};
      };
    }
    auto source = std::make_unique<ts::FakeStepSource>(std::move(o));
    source_ = source.get();
    const std::uint32_t slots = Slots();
    en::RunnerConfig config;
    config.slots = {.model = "Fake",
                    .slots = slots,
                    .stages = stages,
                    .spec = {},
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = scratch,
                    .invalidate = {},
                    .drop_plans = {}};
    const auto wide = [slots](std::uint16_t stage, pl::Phase phase, std::uint32_t rows,
                              std::uint32_t align) {
      std::vector<pl::Segment> segments;
      for (std::uint8_t s = 0; s < slots; ++s)
        segments.push_back(Seg(s, kContext - rows, rows, align));
      return Shape(stage, phase, std::move(segments), align);
    };
    const std::uint32_t max_verify_rows = MaxVerifyRows();
    config.setup_shapes = {wide(0, pl::Phase::kPrefill, kChunk, 256),
                           wide(0, pl::Phase::kVerify, max_verify_rows, 256),
                           wide(kMtp, pl::Phase::kDraft, kChunk, 512),
                           wide(kBlock, pl::Phase::kDraft, kVerifyRows, 256)};
    config.launch = [](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return std::make_unique<kn::RecordingLaunch>();
    };
    config.max_verify_rows = max_verify_rows;
    // The target's commit: the fixed state, restored to its state before
    // the verify, folded over the kept rows' tokens.
    config.commit = [this](std::uint32_t slot, std::size_t stage) -> en::LiveState::Commit {
      if (stage != 0 || !TargetFixed()) return {};
      return [this, slot](llmp::providers::NativeStream stream,
                          std::uint32_t keep) -> en::LiveState::Queued {
        if (fail_commit_) {
          return std::unexpected(
              en::LiveState::QueueFailure{.unknown = false, .detail = "the commit refuses"});
        }
        const auto& layout = runner_->slots().layout(0);
        const std::uint64_t at = runner_->slots().live(slot, 0).base(0) + layout.items[1].offset;
        const auto rows =
            static_cast<std::ptrdiff_t>(std::min<std::size_t>(keep, verified_[slot].size()));
        std::vector<std::int32_t> kept(verified_[slot].begin(), verified_[slot].begin() + rows);
        ++commits_;
        auto launched = llmp::providers::fake::FakeDeviceExecution::Launch(stream, [at, kept] {
          std::uint64_t hash = 0;
          std::memcpy(&hash, reinterpret_cast<const void*>(at), sizeof(hash));  // NOLINT
          for (const std::int32_t t : kept) hash = ts::FakeHash(hash, t);
          std::memcpy(reinterpret_cast<void*>(at), &hash, sizeof(hash));  // NOLINT
        });
        if (!launched) {
          return std::unexpected(
              en::LiveState::QueueFailure{.unknown = false, .detail = "the fake refused"});
        }
        return {};
      };
    };
    auto runner = en::ModelRunner::Create(node_, std::move(config), std::move(source), 0, 0);
    ASSERT_TRUE(runner.has_value()) << runner.error();
    runner_ = std::move(*runner);
    auto set = runner_->Setup();
    if (RefusesSetup()) {
      ASSERT_FALSE(set);
      setup_refusal_ = llmp::test_support::Failed(set).value_or("");
      EXPECT_TRUE(runner_->Release());
      runner_.reset();
      return;
    }
    ASSERT_TRUE(set) << llmp::test_support::Failed(set).value_or("");
    ASSERT_TRUE(node_.MapWorkspace(runner_->activations_needed(),
                                   std::max(runner_->pool_needed(), kExtent)));
    auto started = node_.Start(Bytes(fixed_ + (64 * kExtent)));
    ASSERT_TRUE(started) << llmp::test_support::Failed(started).value_or("");
    auto registered = runner_->Register();
    ASSERT_TRUE(registered) << llmp::test_support::Failed(registered).value_or("");
    node_.Run();
    auto bound = runner_->Bind();
    ASSERT_TRUE(bound) << llmp::test_support::Failed(bound).value_or("");
    std::vector<std::uint32_t> selected_slots;
    for (std::uint32_t s = 0; s < slots; ++s) selected_slots.push_back(s);
    auto selected = runner_->slots().SelectSlots(selected_slots);
    ASSERT_TRUE(selected) << llmp::test_support::Failed(selected).value_or("");
    ASSERT_TRUE(node_.BeginRequest(0, runner_->slots().execution(), "test request"));
    auto composer = en::WaveComposer::For(Caps(slots), runner_->slots());
    ASSERT_TRUE(composer.has_value()) << composer.error();
    composer_.emplace(std::move(*composer));
  }
  void TearDown() override {
    if (runner_ == nullptr) {
      // A refused Setup leaves an opened node that never started.
      auto closed = node_.TearDown({});
      EXPECT_TRUE(closed) << llmp::test_support::Failed(closed).value_or("");
      return;
    }
    if (node_.InRequest(0)) EXPECT_TRUE(node_.EndRequest(0));
    std::array<en::PagedModel*, 1> models = {runner_.get()};
    auto closed = node_.TearDown(models);
    EXPECT_TRUE(closed) << llmp::test_support::Failed(closed).value_or("");
  }

  en::SlotLifecycle& slots() { return runner_->slots(); }

  en::DecodingPolicy Policy() {
    en::DecodingPolicy p;
    p.propose =
        [this](std::uint32_t slot, std::size_t drafter, std::span<const std::byte> out,
               std::uint32_t want,
               std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
      if (in_propose_) in_propose_(slot, drafter);
      const auto rows = Rows(out);
      auto& kept = draft_rows_[{slot, drafter}];
      kept.insert(kept.end(), rows.begin(), rows.end());
      std::vector<std::int32_t> proposed;
      for (const auto& row : rows) proposed.push_back(Truth(row.position + 1));
      if (proposed.size() > want) proposed.resize(want);
      return proposed;
    };
    p.judge = [this](std::uint32_t slot, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte> out) -> std::expected<en::Verdict, std::string> {
      if (refuse_judge_) return std::unexpected(std::string("the judge refuses"));
      const auto rows = Rows(out);
      if (rows.size() != verified.size()) return std::unexpected(std::string("rows differ"));
      verified_[slot].assign(verified.begin(), verified.end());
      verify_rows_[slot] = rows;
      // Every draft that agrees with the truth, up to what the test allows.
      const std::int64_t at = rows.front().position;
      std::uint32_t accepted = 0;
      while (accepted + 1 < verified.size() && accepted < accept_[slot] &&
             verified[accepted + 1] == Truth(at + accepted + 1)) {
        ++accepted;
      }
      en::Verdict v{.keep = accepted + 1, .tokens = {}};
      v.tokens.assign(verified.begin() + 1, verified.begin() + 1 + accepted);
      v.tokens.push_back(Truth(at + accepted + 1));
      return v;
    };
    return p;
  }

  en::DecodingOrchestrator Make(en::DecodingMode mode, en::DecodingPolicy policy = {}) {
    if (!policy.propose) policy = Policy();
    auto made =
        en::DecodingOrchestrator::Make(*runner_, *composer_, std::move(mode), std::move(policy));
    EXPECT_TRUE(made.has_value()) << made.error();
    return std::move(*made);
  }

  // Each slot's prompt (`lengths[slot]` tokens of the truth) prefilled,
  // its anchor the next token.
  void Prefill(std::span<const std::uint32_t> lengths, en::DecodingOrchestrator* o = nullptr) {
    en::PrefillOrchestrator prefill(*runner_, *composer_,
                                    {.chunk_rows = kChunk,
                                     .lookahead = 0,
                                     .capture_ahead = false,
                                     .prepare_ahead = false,
                                     .state_only = true});
    std::vector<en::PromptWork> prompts;
    for (std::uint32_t slot = 0; slot < lengths.size(); ++slot) {
      history_[slot].clear();
      for (std::uint32_t q = 0; q < lengths[slot]; ++q) history_[slot].push_back(Truth(q));
      prompts.push_back({.slot = slot,
                         .stage = 0,
                         .tokens = history_[slot],
                         .past = 0,
                         .want_head = true,
                         .all_outputs = false,
                         .boundary = 0});
    }
    const en::PrefillReport report = prefill.Step(prompts);
    ASSERT_FALSE(report.refusal);
    for (std::uint32_t slot = 0; slot < lengths.size(); ++slot) {
      ASSERT_FALSE(report.outcomes()[slot].refusal.has_value())
          << report.outcomes()[slot].refusal->what;
      ASSERT_TRUE(report.outcomes()[slot].last);
      history_[slot].push_back(Truth(lengths[slot]));
      if (o != nullptr) o->Reset(slot);
    }
  }

  // One unit for these slots; each slot's history follows what it kept.
  en::DecodeReport Unit(en::DecodingOrchestrator& o, std::vector<std::uint32_t> on,
                        std::uint32_t left = kAll) {
    std::vector<en::DecodeWork> work;
    for (const std::uint32_t slot : on) {
      work.push_back({.slot = slot, .history = history_[slot], .left = left});
    }
    en::DecodeReport report = o.Step(work);
    for (std::size_t i = 0; i < on.size(); ++i) {
      const auto& out = report.outcomes[i];
      if (out.refusal || out.kept == 0) continue;
      auto& h = history_[on[i]];
      h.insert(h.end(), out.tokens.begin(), out.tokens.end());
    }
    return report;
  }

  // A stage's tensor's cells [first, first + n), read back (after what the
  // slot owes has run).
  std::vector<ts::FakeCell> Read(std::uint32_t slot, std::size_t stage, std::size_t item,
                                 std::uint64_t first, std::uint64_t n) {
    EXPECT_TRUE(slots().Settle(slot));
    const auto& it = slots().layout(stage).items.at(item);
    const std::uint64_t cell = it.contract.cell_bytes;
    const std::vector<en::LiveState::Range> ranges = {
        {.region = stage, .offset = it.offset + (first * cell), .bytes = n * cell}};
    std::vector<llmp::catalog::ExtentId> staging;
    auto host = node_.Pinned(((n * cell) + kExtent - 1) / kExtent * kExtent, 0, staging);
    EXPECT_TRUE(host.has_value());
    if (!host) return {};
    auto copied = slots().CopyState(slot, *host, ranges, true);
    EXPECT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
    std::vector<ts::FakeCell> cells(n);
    for (std::uint64_t i = 0; i < n; ++i) {
      std::memcpy(&cells[i], static_cast<const std::byte*>(*host) + (i * cell),
                  sizeof(ts::FakeCell));
    }
    (void)node_.FreePinned(*host);
    return cells;
  }
  bool Holds(const ts::FakeCell& cell, std::uint32_t slot, std::int64_t position,
             std::int32_t token) {
    return cell.magic == ts::kFakeMagic && cell.slot == static_cast<std::int32_t>(slot) &&
           cell.position == position && cell.token == token;
  }
  std::uint64_t Built(pl::Phase phase, std::uint16_t stage, std::size_t from) const {
    std::uint64_t n = 0;
    for (std::size_t i = from; i < source_->built().size(); ++i) {
      const auto& b = source_->built()[i];
      n += !b.measuring && b.shape.phase == phase && b.shape.stage == stage ? 1 : 0;
    }
    return n;
  }
};

class DecodingTest : public DecodingFixture {
 protected:
  using DecodingFixture::DecodingFixture;
  md::Rollback KvRollback() const override { return md::Rollback::kSnapshot; }
};
class TruncatingTest : public DecodingFixture {
 protected:
  md::Rollback KvRollback() const override { return md::Rollback::kTruncate; }
};
// A target whose every tensor truncates: it saves nothing and commits
// nothing (Gemma's caches).
class TruncatingOnlyTest : public DecodingFixture {
 protected:
  md::Rollback KvRollback() const override { return md::Rollback::kTruncate; }
  bool TargetFixed() const override { return false; }
};

// Besides, the MTP's tap truncates: the target writes that stage and saves
// nothing in it.
class TruncatingTapTest : public TruncatingOnlyTest {
 protected:
  md::Rollback TapRollback() const override { return md::Rollback::kTruncate; }
};

en::DecodingMode Cascade() {
  return {.kind = en::DecodingMode::Kind::kSpeculative,
          .drafters = {Mtp(2), Block(2)},
          .combine = en::DecodingMode::Drafters::kCascade,
          .row_invariant = false};
}

// --------------------------------------------------------------- the cascade

TEST_F(DecodingTest, ACascadeOfTwoDraftersExtendsOneProposalForOneVerify) {
  auto o = Make(Cascade());
  EXPECT_EQ(o.mode().verify_rows(), 5U);
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  const std::size_t from = source_->built().size();
  const auto report = Unit(o, {0, 1, 2});
  // Two MTP passes and a DSpark block, joined across the slots, then one
  // joined verify. The passes are one shape: one plan.
  EXPECT_EQ(report.steps, 4U);
  EXPECT_EQ(Built(pl::Phase::kDraft, kMtp, from), 1U);
  EXPECT_EQ(Built(pl::Phase::kDraft, kBlock, from), 1U);
  EXPECT_EQ(Built(pl::Phase::kVerify, 0, from), 1U);
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    const auto& out = report.outcomes[slot];
    ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
    const std::uint32_t v = prompts[slot];
    ASSERT_EQ(out.drafts.size(), 2U);
    EXPECT_EQ(out.drafts[0].drafter, 0U);
    EXPECT_EQ(out.drafts[0].proposed, 2U);
    EXPECT_EQ(out.drafts[0].steps, 2U);
    EXPECT_EQ(out.drafts[1].drafter, 1U);
    EXPECT_EQ(out.drafts[1].proposed, 2U);
    EXPECT_EQ(out.drafts[1].steps, 1U);
    // The block extends the MTP's proposals: from the last one known.
    EXPECT_EQ(out.proposed,
              (std::vector<std::int32_t>{Truth(v + 1), Truth(v + 2), Truth(v + 3), Truth(v + 4)}));
    EXPECT_EQ(out.kept, 5U);
    EXPECT_EQ(slots().positions(slot), v + 5);
    EXPECT_FALSE(slots().verify_pending(slot));
    // The block's rows: its anchor, then the fill.
    const auto& block = draft_rows_[{slot, 1}];
    ASSERT_EQ(block.size(), 2U);
    EXPECT_EQ(block[0].position, static_cast<std::int32_t>(v + 2));
    EXPECT_EQ(block[0].token, Truth(v + 2));
    EXPECT_EQ(block[1].token, kFill);
    // The MTP's first pass at the anchor read the target's tap of the
    // position before (written by the prefill); its next, at a proposal,
    // none (the target has not run it).
    const auto& mtp = draft_rows_[{slot, 0}];
    ASSERT_EQ(mtp.size(), 2U);
    EXPECT_EQ(mtp[0].position, static_cast<std::int32_t>(v));
    EXPECT_EQ(mtp[0].tap, Truth(v - 1));
    EXPECT_EQ(mtp[1].tap, -1);
    // The verify's first row continues the committed hash.
    EXPECT_EQ(verify_rows_[slot].front().hash,
              Hash(std::span(history_[slot]).first(std::size_t{v} + 1)));
    // The MTP's catch-up starts at the verify's first row next time.
    EXPECT_EQ(o.cursor(slot, 0), v);
  }
  // The next unit: the MTP catches up the five kept rows and the anchor in
  // its first pass, reading the taps the verify left.
  draft_rows_.clear();
  const auto next = Unit(o, {0, 1, 2});
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    ASSERT_FALSE(next.outcomes[slot].refusal.has_value()) << next.outcomes[slot].refusal->what;
    const std::uint32_t v = prompts[slot] + 5;
    const auto& mtp = draft_rows_[{slot, 0}];
    ASSERT_EQ(mtp.size(), 2U);
    EXPECT_EQ(mtp[0].position, static_cast<std::int32_t>(v));
    EXPECT_EQ(mtp[0].tap, Truth(v - 1));
    EXPECT_EQ(next.outcomes[slot].kept, 5U);
    // The commit rebuilt the fixed state for the kept rows.
    EXPECT_EQ(verify_rows_[slot].front().hash,
              Hash(std::span(history_[slot]).first(std::size_t{v} + 1)));
  }
  bool drained_4 = false;
  bool pass0_2 = false;
  for (const auto& b : source_->built()) {
    if (b.shape.phase == pl::Phase::kDraft && b.shape.stage == kMtp) {
      const auto& seg = b.shape.segments.front();
      if (!seg.want_head && seg.rows == 4U) drained_4 = true;
      if (seg.want_head && seg.rows == 2U) pass0_2 = true;
    }
  }
  EXPECT_TRUE(drained_4);
  EXPECT_TRUE(pass0_2);
  EXPECT_EQ(commits_, 3U);  // each slot's first Accept, run by the next unit's first job
}

// The wave's admission (DecodingPolicy::admit) sees every unit's proposals
// after the drafters ran and before the one verify, and may only lower
// them: each verify checks its anchor and the admitted prefix, commits what
// its judge keeps of it, and its rows are that many.
TEST_F(DecodingTest, TheWaveAdmissionVerifiesAPrefixOfEachUnitsProposals) {
  auto policy = Policy();
  std::vector<std::uint32_t> seen_slots, seen_keep;
  policy.admit = [&](std::span<const std::uint32_t> slots, std::span<std::uint32_t> keep,
                     std::uint32_t, std::size_t) {
    seen_slots.assign(slots.begin(), slots.end());
    seen_keep.assign(keep.begin(), keep.end());
    const std::array<std::uint32_t, 3> admitted = {1, 9, 0};  // 9: more than proposed
    for (std::size_t i = 0; i < keep.size(); ++i)
      keep[i] = std::min(keep[i], admitted.at(slots[i]));
  };
  auto o = Make(Cascade(), std::move(policy));
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  const auto report = Unit(o, {0, 1, 2});
  EXPECT_EQ(seen_slots, (std::vector<std::uint32_t>{0, 1, 2}));
  EXPECT_EQ(seen_keep, (std::vector<std::uint32_t>{4, 4, 4}));
  const std::array<std::uint32_t, 3> verified = {1, 4, 0};
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    const auto& out = report.outcomes[slot];
    ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
    const std::uint32_t v = prompts[slot];
    // The drafters still proposed their whole depth; the verify checked the
    // admitted prefix and every row of it agreed with the truth.
    EXPECT_EQ(out.drafts[0].proposed + out.drafts[1].proposed, 4U);
    ASSERT_EQ(out.proposed.size(), verified[slot]);
    for (std::uint32_t i = 0; i < verified[slot]; ++i) EXPECT_EQ(out.proposed[i], Truth(v + 1 + i));
    EXPECT_EQ(verify_rows_[slot].size(), verified[slot] + 1);
    EXPECT_EQ(out.kept, verified[slot] + 1);
    EXPECT_EQ(slots().positions(slot), v + verified[slot] + 1);
  }
  // The next unit continues from what each committed.
  const auto next = Unit(o, {0, 1, 2});
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    ASSERT_FALSE(next.outcomes[slot].refusal.has_value()) << next.outcomes[slot].refusal->what;
    EXPECT_EQ(slots().positions(slot), prompts[slot] + 2 * (verified[slot] + 1));
  }
}

// Draft and verify are two plans, so two graphs (S1b-3): a confidence
// budget that verifies a different prefix of each unit's block (here, a new
// row composition every unit) plans new verifies, never a new draft. The
// block drafter's step is keyed by its whole block (draft_before_limit,
// DSpark's), whatever the wave's admission keeps.
TEST_F(DecodingTest, AnAdmissionThatCutsTheVerifyNeverReplansTheDraft) {
  std::vector<std::array<std::uint32_t, 3>> admitted = {{3, 1, 0}, {2, 3, 1}, {0, 2, 3}};
  std::size_t unit = 0;
  auto policy = Policy();
  policy.admit = [&](std::span<const std::uint32_t> slots, std::span<std::uint32_t> keep,
                     std::uint32_t, std::size_t) {
    for (std::size_t i = 0; i < keep.size(); ++i)
      keep[i] = std::min(keep[i], admitted.at(unit).at(slots[i]));
  };
  en::DrafterSpec block = Block(3);
  block.draft_before_limit = true;
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false},
                std::move(policy));
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  std::size_t from = source_->built().size();
  for (unit = 0; unit < admitted.size(); ++unit) {
    const auto report = Unit(o, {0, 1, 2});
    for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
      const auto& out = report.outcomes[slot];
      ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
      ASSERT_EQ(out.drafts.size(), 1U);
      EXPECT_EQ(out.drafts[0].proposed, 3U);  // the whole block, whatever is verified
      EXPECT_EQ(out.proposed.size(), admitted[unit][slot]);
      EXPECT_EQ(verify_rows_[slot].size(), admitted[unit][slot] + 1);
    }
    // The draft's plan was built by the first unit only (with any prompt
    // catch-up); every unit's new composition plans its verify.
    if (unit == 0) {
      EXPECT_GE(Built(pl::Phase::kDraft, kBlock, from), 1U);
    } else {
      EXPECT_EQ(Built(pl::Phase::kDraft, kBlock, from), 0U) << "unit " << unit;
    }
    EXPECT_GE(Built(pl::Phase::kVerify, 0, from), 1U) << "unit " << unit;
    from = source_->built().size();
  }
}

TEST_F(DecodingTest, AUnitTheWaveFormMakesPlainDecodesARowEachAndFeedsTheTaps) {
  auto policy = Policy();
  policy.speculate = [](std::uint32_t width) { return width < kSlots; };
  auto o = Make(Cascade(), std::move(policy));
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  const auto plain = Unit(o, {0, 1, 2});
  EXPECT_FALSE(plain.speculated);
  EXPECT_EQ(plain.steps, 1U);
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    const auto& out = plain.outcomes[slot];
    ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
    EXPECT_EQ(out.kept, 1U);
    EXPECT_TRUE(out.drafts.empty());
    EXPECT_EQ(slots().positions(slot), prompts[slot] + 1);
    history_[slot].push_back(Truth(prompts[slot] + 1));  // the sampler's choice
  }
  // Narrower, it speculates: the MTP catches up the decoded row, whose tap
  // the plain step wrote.
  const auto spec = Unit(o, {0, 1});
  EXPECT_TRUE(spec.speculated);
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(spec.outcomes[slot].refusal.has_value()) << spec.outcomes[slot].refusal->what;
    const auto& mtp = draft_rows_[{slot, 0}];
    ASSERT_FALSE(mtp.empty());
    EXPECT_EQ(mtp.front().position, static_cast<std::int32_t>(prompts[slot] + 1));
    EXPECT_EQ(mtp.front().tap, Truth(prompts[slot]));
    EXPECT_EQ(spec.outcomes[slot].kept, 5U);
  }
}

// ------------------------------------------------------------ alternatives

TEST_F(DecodingTest, AlternativesTakeOneDrafterAUnitByTheAliasPolicyOrWhatEachEarns) {
  auto policy = Policy();
  policy.choose = [](std::uint32_t slot) -> std::optional<std::size_t> {
    return slot == 2 ? std::optional<std::size_t>(1) : std::nullopt;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {Mtp(2), Block(3)},
                 .combine = en::DecodingMode::Drafters::kAlternatives,
                 .row_invariant = false},
                std::move(policy));
  EXPECT_EQ(o.mode().verify_rows(), 4U);
  const std::array<std::uint32_t, 3> prompts = {30, 31, 32};
  Prefill(prompts, &o);
  std::vector<std::size_t> chosen;
  for (int unit = 0; unit < 10; ++unit) {
    const auto report = Unit(o, {0, 1, 2});
    for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
      const auto& out = report.outcomes[slot];
      ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
      ASSERT_EQ(out.drafts.size(), 1U);
      if (slot == 2) EXPECT_EQ(out.drafts[0].drafter, 1U);  // the alias policy's
      if (slot == 0) chosen.push_back(out.drafts[0].drafter);
      EXPECT_EQ(out.kept, out.drafts[0].drafter == 0 ? 3U : 4U);
    }
  }
  // Each explored for four units, then the one committing more a unit.
  EXPECT_EQ(chosen, (std::vector<std::size_t>{0, 0, 0, 0, 1, 1, 1, 1, 1, 1}));
  EXPECT_DOUBLE_EQ(o.choice(0).kept(0), 3.0);
  EXPECT_DOUBLE_EQ(o.choice(0).kept(1), 4.0);
  EXPECT_EQ(o.choice(2).seen(0), 0U);
  // The MTP's catch-up waits where its last unit left it.
  EXPECT_EQ(o.cursor(0, 0), prompts[0] + (3 * 3));
}

// ------------------------------------------------- accept, and roll back

TEST_F(DecodingTest, AcceptAllSomeOrNoneRestoresTheRejectedRowsAndCommitsTheKept) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 3> prompts = {40, 40, 40};
  Prefill(prompts, &o);
  accept_ = {4, 1, 0};
  const auto report = Unit(o, {0, 1, 2});
  const std::uint32_t v = 40;
  const std::array<std::uint32_t, 3> kept = {5, 2, 1};
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    const auto& out = report.outcomes[slot];
    ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
    EXPECT_EQ(out.kept, kept[slot]);
    EXPECT_EQ(slots().positions(slot), v + kept[slot]);
    EXPECT_TRUE(slots().owed(slot));
    // Saved: each row's cache cell (a snapshot), the fixed state, and each
    // row's tap in both drafters' stages.
    EXPECT_EQ(slots().live(slot, 0).saved().size(), 6U);
    EXPECT_EQ(slots().live(slot, kMtp).saved().size(), 5U);
    EXPECT_EQ(slots().live(slot, kBlock).saved().size(), 5U);
    EXPECT_TRUE(slots().live(slot, kAssistant).saved().empty());
    // Settled, the target's cache holds the kept rows and, past them, what
    // it held before the verify (nothing); each drafter's tap the same (the
    // block's ring: its own block's rows at positions v + 2 and v + 3).
    const auto cache = Read(slot, 0, 0, v, 5);
    const auto taps = Read(slot, kMtp, 1, v, 5);
    const auto ring = Read(slot, kBlock, 0, v, 5);
    EXPECT_FALSE(slots().owed(slot));
    for (std::uint32_t r = 0; r < 5; ++r) {
      const auto what = std::format("slot {} row {}", slot, r);
      if (r < kept[slot]) {
        const std::int32_t token = verified_[slot][r];
        EXPECT_TRUE(Holds(cache[r], slot, v + r, token)) << what;
        EXPECT_TRUE(Holds(taps[r], slot, v + r, token)) << what;
        EXPECT_TRUE(Holds(ring[r], slot, v + r, token)) << what;
        continue;
      }
      EXPECT_EQ(cache[r].magic, 0) << what;
      EXPECT_EQ(taps[r].magic, 0) << what;
      if (r == 2 || r == 3) {
        EXPECT_TRUE(Holds(ring[r], slot, v + r, r == 2 ? Truth(v + 2) : kFill)) << what;
      } else {
        EXPECT_EQ(ring[r].magic, 0) << what;
      }
    }
  }
  // The commit made the fixed state the kept rows': the next verify's rows
  // continue it.
  accept_ = {kAll, kAll, kAll};
  const auto next = Unit(o, {0, 1, 2});
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    ASSERT_FALSE(next.outcomes[slot].refusal.has_value());
    const std::uint32_t at = v + kept[slot];
    EXPECT_EQ(verify_rows_[slot].front().position, static_cast<std::int32_t>(at));
    EXPECT_EQ(verify_rows_[slot].front().hash,
              Hash(std::span(history_[slot]).first(std::size_t{at} + 1)));
  }
  EXPECT_EQ(commits_, 3U);
}

TEST_F(TruncatingTest, ATruncatedCacheSavesNothingAndKeepsItsRejectedRowsUnread) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 1> prompts = {40};
  Prefill(prompts, &o);
  accept_[0] = 1;
  const auto report = Unit(o, {0});
  ASSERT_FALSE(report.outcomes[0].refusal.has_value());
  EXPECT_EQ(report.outcomes[0].kept, 2U);
  // Only the fixed state saved: the cache truncates.
  EXPECT_EQ(slots().live(0, 0).saved().size(), 1U);
  const auto cache = Read(0, 0, 0, 40, 5);
  for (std::uint32_t r = 0; r < 5; ++r) {
    // The rejected rows' cells stay as the verify wrote them, past the
    // positions, never read.
    EXPECT_TRUE(Holds(cache[r], 0, 40 + r, verified_[0][r])) << r;
  }
  EXPECT_EQ(slots().positions(0), 42U);
  // Overwritten by the next unit's rows, and the hash continues.
  const auto next = Unit(o, {0});
  ASSERT_FALSE(next.outcomes[0].refusal.has_value());
  EXPECT_EQ(verify_rows_[0].front().hash, Hash(std::span(history_[0]).first(43)));
  const auto after = Read(0, 0, 0, 42, 5);
  for (std::uint32_t r = 0; r < 5; ++r) EXPECT_TRUE(Holds(after[r], 0, 42 + r, verified_[0][r]));
}

TEST_F(DecodingTest, ADiscardedVerifyIsUndoneWholeAndAcceptChecksItsRows) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 2> prompts = {40, 40};
  Prefill(prompts, &o);
  // No verify: nothing to accept or discard.
  EXPECT_FALSE(slots().Accept(0, 1));
  EXPECT_FALSE(slots().DiscardVerify(0));
  refuse_judge_ = true;
  const auto report = Unit(o, {0, 1});
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    const auto& out = report.outcomes[slot];
    ASSERT_TRUE(out.refusal.has_value());
    EXPECT_TRUE(out.discarded);
    EXPECT_EQ(out.kept, 0U);
    EXPECT_EQ(slots().positions(slot), 40U);
    EXPECT_FALSE(slots().verify_pending(slot));
    EXPECT_FALSE(slots().owed(slot));  // run at once
    EXPECT_TRUE(slots().usable(slot));
    for (const auto& cell : Read(slot, 0, 0, 40, 5)) EXPECT_EQ(cell.magic, 0);
    for (const auto& cell : Read(slot, kMtp, 1, 40, 5)) EXPECT_EQ(cell.magic, 0);
  }
  // The same unit again, judged: the state was as before it.
  refuse_judge_ = false;
  const auto again = Unit(o, {0, 1});
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(again.outcomes[slot].refusal.has_value());
    EXPECT_EQ(again.outcomes[slot].kept, 5U);
    EXPECT_EQ(verify_rows_[slot].front().hash, Hash(std::span(history_[slot]).first(41)));
  }
  // A verify of three rows run directly: an Accept of none or of more rows
  // than it ran is refused with nothing changed; of two, taken.
  EXPECT_TRUE(slots().Settle(0));
  const std::uint32_t at = slots().positions(0);
  const std::vector<std::int32_t> rows = {history_[0].back(), Truth(at + 1), Truth(at + 2)};
  const std::array<en::SegmentWork, 1> work = {en::SegmentWork{.tokens = rows, .bytes = {}}};
  auto verified = runner_->RunStep({.shape = Shape(0, pl::Phase::kVerify, {Seg(0, at, 3, 256)}),
                                    .work = work,
                                    .step_bytes = {},
                                    .advance = false,
                                    .ahead = {}});
  ASSERT_TRUE(verified.has_value()) << verified.error().what;
  EXPECT_EQ(slots().verify_rows(0), 3U);
  EXPECT_FALSE(slots().Accept(0, 0));
  EXPECT_FALSE(slots().Accept(0, 4));
  EXPECT_EQ(slots().verify_rows(0), 3U);
  EXPECT_EQ(slots().positions(0), at);
  verified_[0] = rows;
  ASSERT_TRUE(slots().Accept(0, 2));
  EXPECT_EQ(slots().positions(0), at + 2);
  EXPECT_FALSE(slots().verify_pending(0));
  EXPECT_TRUE(slots().owed(0));
  EXPECT_TRUE(slots().Settle(0));
  EXPECT_FALSE(slots().owed(0));
  EXPECT_GE(commits_, 1U);
}

// ------------------------------------------------------------- isolation

TEST_F(DecodingTest, AVerifyRefusedMidWaveLeavesItsPeersVerified) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  source_->options().refuse_build = [](const pl::StepShape& shape) {
    return shape.phase == pl::Phase::kVerify &&
           std::ranges::any_of(shape.segments, [](const pl::Segment& s) { return s.slot == 1; });
  };
  const auto report = Unit(o, {0, 1, 2});
  ASSERT_TRUE(report.outcomes[1].refusal.has_value());
  EXPECT_TRUE(report.outcomes[1].refusal->clean);
  EXPECT_EQ(slots().positions(1), 41U);
  EXPECT_FALSE(slots().verify_pending(1));
  EXPECT_TRUE(slots().usable(1));
  EXPECT_EQ(o.cursor(1, 0), 41U);
  for (const std::uint32_t slot : {0U, 2U}) {
    ASSERT_FALSE(report.outcomes[slot].refusal.has_value()) << report.outcomes[slot].refusal->what;
    EXPECT_EQ(report.outcomes[slot].kept, 5U);
  }
  source_->options().refuse_build = {};
  const auto next = Unit(o, {0, 1, 2});
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    ASSERT_FALSE(next.outcomes[slot].refusal.has_value()) << next.outcomes[slot].refusal->what;
    EXPECT_EQ(next.outcomes[slot].kept, 5U);
  }
  EXPECT_EQ(slots().positions(1), 46U);
}

TEST_F(DecodingTest, ARejectedVerifyPublishesItsRetiredPrefixWithoutItsOwnNumericEffects) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  ASSERT_FALSE(Unit(o, {0, 1, 2}).outcomes[0].refusal.has_value());
  // Each slot owes its Accept's restore and commit; a verify of the anchor
  // alone (one token left: no drafts) queues them, then its run is refused.
  source_->options().fail_run = kn::StepError::kRejected;
  source_->options().fail_phase = pl::Phase::kVerify;
  runner_->DropPlans();  // Failure injection must reach Run, not replay a prior recording.
  const auto executed = source_->executed();
  const auto commits = commits_;
  const auto failed = Unit(o, {0, 1, 2}, 1);
  EXPECT_EQ(source_->executed(), executed);  // No rejected verify executed.
  EXPECT_EQ(commits_ - commits, kSlots);     // Every prior Accept actually retired.
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    const auto& out = failed.outcomes[slot];
    ASSERT_TRUE(out.refusal.has_value());
    EXPECT_TRUE(out.refusal->clean);  // Complete prior work published; this verify wrote nothing.
    EXPECT_NE(out.refusal->what.find("the fake refuses to run"), std::string::npos);
    EXPECT_TRUE(out.drafts.empty());
    EXPECT_EQ(slots().positions(slot), prompts[slot] + 5);
    EXPECT_FALSE(slots().verify_pending(slot));
    // The rejected verify's snapshots now owe an undo, distinct from the
    // prior Accept's commits whose execution was counted above.
    EXPECT_TRUE(slots().owed(slot));
    EXPECT_TRUE(slots().usable(slot));  // The saves undo whole; no rejected numeric writes.
  }
  source_->options().fail_run.reset();
  source_->options().fail_phase.reset();
  const auto next = Unit(o, {0, 1, 2});
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    ASSERT_FALSE(next.outcomes[slot].refusal.has_value()) << next.outcomes[slot].refusal->what;
    const std::uint32_t at = prompts[slot] + 5;
    EXPECT_EQ(verify_rows_[slot].front().hash,
              Hash(std::span(history_[slot]).first(std::size_t{at} + 1)));
  }
}

TEST_F(DecodingTest, ADrafterRefusedForOneSlotLeavesItsUnitAndItsPeers) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  source_->options().refuse_build = [](const pl::StepShape& shape) {
    return shape.phase == pl::Phase::kDraft && shape.stage == kMtp &&
           std::ranges::any_of(shape.segments, [](const pl::Segment& s) { return s.slot == 1; });
  };
  const auto report = Unit(o, {0, 1, 2});
  const auto& lone = report.outcomes[1];
  ASSERT_FALSE(lone.refusal.has_value()) << lone.refusal->what;
  ASSERT_EQ(lone.drafts.size(), 2U);
  EXPECT_TRUE(lone.drafts[0].refusal.has_value());
  EXPECT_EQ(lone.drafts[0].proposed, 0U);
  // The block drafts from its anchor instead.
  EXPECT_EQ(lone.drafts[1].proposed, 2U);
  EXPECT_EQ(lone.proposed, (std::vector<std::int32_t>{Truth(42), Truth(43)}));
  EXPECT_EQ(lone.kept, 3U);
  for (const std::uint32_t slot : {0U, 2U}) {
    ASSERT_FALSE(report.outcomes[slot].refusal.has_value());
    EXPECT_FALSE(report.outcomes[slot].drafts[0].refusal.has_value());
    EXPECT_EQ(report.outcomes[slot].kept, 5U);
  }
}

// --------------------------------------------------------- adaptive depth

TEST_F(DecodingTest, DraftScheduleChangesBetweenUnitsFromCompleteStepsOnly) {
  en::DrafterSpec mtp = Mtp(3);
  mtp.adaptive = true;
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false});
  const std::array<std::uint32_t, 1> prompts = {40};
  Prefill(prompts, &o);
  std::vector<std::uint32_t> depths;
  // A unit cut by the reply's end teaches nothing.
  auto cut = Unit(o, {0}, 2);
  ASSERT_FALSE(cut.outcomes[0].refusal.has_value());
  depths.push_back(cut.outcomes[0].drafts.at(0).depth);
  for (int unit = 0; unit < 6; ++unit) {
    const auto report = Unit(o, {0});
    ASSERT_FALSE(report.outcomes[0].refusal.has_value()) << report.outcomes[0].refusal->what;
    depths.push_back(report.outcomes[0].drafts.at(0).depth);
  }
  // Four complete units at the deepest first (the cut one teaches nothing),
  // then the schedule's choice; every complete unit teaches its profile.
  EXPECT_EQ(std::vector<std::uint32_t>(depths.begin(), depths.begin() + 5),
            (std::vector<std::uint32_t>{1, 3, 3, 3, 3}));
  const auto& schedule = o.depth(0, 0);
  EXPECT_EQ(schedule.Save()[4], llmp::execution::DraftSchedule::kExplore);
  EXPECT_EQ(schedule.profile().Steps(llmp::execution::ProposalSource::kLearnedDrafter), 6U);
}

// --------------------------------------------------------- borrowed state

TEST_F(DecodingTest, AnchoredDepthUsesActualVerifyBoundsRatherThanTheMeasuredDefault) {
  en::DecodingMode mode{
      .kind = en::DecodingMode::Kind::kSpeculative,
      .drafters = {{.stage = kAssistant, .max_depth = 4, .borrows_target = true, .anchored = true}},
      .row_invariant = false};
  auto o = Make(mode);
  const std::array<std::uint32_t, 1> prompts{40};
  Prefill(prompts, &o);
  const auto report = Unit(o, {0});
  ASSERT_EQ(report.outcomes.size(), 1U);
  ASSERT_FALSE(report.outcomes[0].refusal);
  ASSERT_EQ(report.outcomes[0].drafts.size(), 1U);
  EXPECT_EQ(report.outcomes[0].drafts[0].depth, 4U);
  mode.drafters[0].max_depth = 17;
  const auto bounded = en::DecodingOrchestrator::Make(*runner_, *composer_, mode, Policy());
  ASSERT_FALSE(bounded);
  EXPECT_NE(bounded.error().find("runner's 8"), std::string::npos);
  mode.drafters[0].max_depth = slots().layout(kAssistant).max_rows;
  const auto refused = en::DecodingOrchestrator::Make(*runner_, *composer_, mode, Policy());
  EXPECT_FALSE(refused);
}

TEST_F(DecodingTest, AnOrdinaryReaderRequiresItsExactAcceptedPrefixPermit) {
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {{.stage = kAssistant, .max_depth = 2, .borrows_target = true}},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false});
  const std::array<std::uint32_t, 2> prompts{40, 41};
  Prefill(prompts, &o);
  auto first = Unit(o, {0, 1});
  for (const auto& out : first.outcomes) ASSERT_FALSE(out.refusal);
  ASSERT_TRUE(slots().owed(0));
  const auto past = slots().positions(0);
  auto borrowed = slots().BorrowAfterOwed(0, kAssistant, past, 1);
  ASSERT_TRUE(borrowed) << ts::Failed(borrowed).value_or("");
  ASSERT_TRUE(borrowed->permit());
  const auto permit = *borrowed->permit();
  EXPECT_TRUE(slots().borrowed(0));
  EXPECT_FALSE(slots().borrowed(0, 0));
  EXPECT_TRUE(slots().CheckBorrowPermit(permit, 0, kAssistant, past, 1));
  EXPECT_FALSE(slots().CheckBorrowPermit(permit, 1, kAssistant, past, 1));
  EXPECT_FALSE(slots().CheckBorrowPermit(permit, 0, kAssistant, past + 1, 1));
  EXPECT_FALSE(slots().SetPositions(0, past + 1));
  EXPECT_FALSE(slots().ReserveStateThrough(0, past + 1));
  const std::array token{Truth(past)};
  const std::array work{en::SegmentWork{.tokens = token}};
  const pl::StepShape shape{
      .stage = kAssistant,
      .phase = pl::Phase::kDraft,
      .segments = {{.slot = 0, .rows = 1, .past = past, .read_cells = past + 1, .outputs = 1}},
      .read_align = 256};
  const auto executed = source_->executed();
  auto refused = runner_->RunStep({.shape = shape, .work = work, .advance = false, .ahead = {}});
  ASSERT_FALSE(refused);
  EXPECT_TRUE(refused.error().clean);
  EXPECT_NE(refused.error().what.find("ordered borrow"), std::string::npos);
  EXPECT_EQ(source_->executed(), executed);
  borrowed->Return();
  EXPECT_FALSE(slots().borrowed(0));
  auto fresh = slots().BorrowAfterOwed(0, kAssistant, past, 1);
  ASSERT_TRUE(fresh);
  EXPECT_FALSE(slots().CheckBorrowPermit(permit, 0, kAssistant, past, 1));
  fresh->Return();
}

TEST_F(DecodingTest, UnknownOrdinaryReaderRetainsItsOrderedGuardUntilRecovery) {
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {{.stage = kAssistant, .max_depth = 2, .borrows_target = true}},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false});
  const std::array<std::uint32_t, 1> prompts{40};
  Prefill(prompts, &o);
  ASSERT_FALSE(Unit(o, {0}).outcomes[0].refusal);
  ASSERT_TRUE(slots().owed(0));
  source_->options().fail_phase = pl::Phase::kDraft;
  source_->options().fail_run = kn::StepError::kUnknown;
  runner_->DropPlans();  // A replay does not call the host Run failure hook.
  const auto queued = source_->queued();
  const auto failed = Unit(o, {0});
  EXPECT_GT(source_->queued(), queued);  // The injected reader really submitted work.
  ASSERT_TRUE(failed.outcomes[0].refusal);
  ASSERT_FALSE(failed.outcomes[0].drafts.empty());
  ASSERT_TRUE(failed.outcomes[0].drafts[0].refusal);
  EXPECT_NE(failed.outcomes[0].drafts[0].refusal->what.find("the fake faulted"), std::string::npos);
  EXPECT_FALSE(failed.outcomes[0].refusal->clean);
  EXPECT_FALSE(slots().usable(0));
  EXPECT_TRUE(slots().borrowed(0));
  EXPECT_FALSE(slots().ReserveStateThrough(0, slots().positions(0) + 1));
  EXPECT_FALSE(slots().Spill(0));
}

TEST_F(DecodingTest, AnAssistantDraftsFromTheTargetsStateBorrowedFrozen) {
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {{.stage = kAssistant,
                               .shape = en::DrafterSpec::Shape::kAutoregressive,
                               .max_depth = 2,
                               .borrows_target = true}},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false});
  const std::array<std::uint32_t, 2> prompts = {40, 41};
  Prefill(prompts, &o);
  std::uint32_t checked = 0;
  in_propose_ = [&](std::uint32_t slot, std::size_t /*drafter*/) {
    // Frozen: the target's state cannot grow, the assistant's may.
    EXPECT_TRUE(slots().borrowed(slot, 0));
    EXPECT_FALSE(slots().borrowed(slot, kAssistant));
    EXPECT_FALSE(slots().ReserveStateThrough(slot, slots().positions(slot) + 1));
    EXPECT_TRUE(slots().ReserveStateThrough(slot, slots().positions(slot) + 1, 0, kAssistant));
    ++checked;
  };
  for (int unit = 0; unit < 2; ++unit) {
    draft_rows_.clear();
    const std::array<std::uint32_t, 2> at = {slots().positions(0), slots().positions(1)};
    if (unit != 0) {
      EXPECT_TRUE(slots().owed(0));
      EXPECT_TRUE(slots().owed(1));
    }
    (void)node_.TakeTimes(0);
    const auto report = Unit(o, {0, 1});
    EXPECT_EQ(node_.TakeTimes(0).steps, report.steps);  // Both prefixes fold into useful work.
    for (std::uint32_t slot = 0; slot < 2; ++slot) {
      ASSERT_FALSE(report.outcomes[slot].refusal.has_value())
          << report.outcomes[slot].refusal->what;
      EXPECT_EQ(report.outcomes[slot].kept, 3U);
      EXPECT_FALSE(slots().borrowed(slot));
      // Its first pass read every committed cell of the target's cache.
      const auto& rows = draft_rows_[{slot, 0}];
      ASSERT_FALSE(rows.empty());
      EXPECT_EQ(rows.front().borrowed, static_cast<std::int32_t>(at[slot]));
    }
  }
  EXPECT_EQ(checked, 8U);
  std::size_t alignment_checks = 0;
  for (const auto& built : source_->built()) {
    if (built.shape.stage != kAssistant) continue;
    EXPECT_TRUE(built.bound_alignments_hold);
    EXPECT_TRUE(built.invalid_alignment_refs_unknown);
    ASSERT_FALSE(built.borrowed_alignments.empty());
    const auto& borrowed = slots().layout(kAssistant).borrowed;
    ASSERT_EQ(built.borrowed_alignments.size(), built.shape.segments.size() * borrowed.size());
    std::size_t at = 0;
    for (const auto& owner : built.shape.segments) {
      (void)owner;
      for (const auto& ref : borrowed) {
        const auto* actual = md::BorrowedItem(slots().layout(0), ref);
        ASSERT_NE(actual, nullptr);
        EXPECT_EQ(built.borrowed_alignments[at++],
                  std::gcd(built.activation_alignment, actual->offset));
        ++alignment_checks;
      }
    }
  }
  EXPECT_GT(alignment_checks, 0U);
  // Its step without the borrow is refused.
  const std::vector<std::int32_t> token = {1};
  const std::array<en::SegmentWork, 1> work = {en::SegmentWork{.tokens = token, .bytes = {}}};
  auto refused = runner_->RunStep(
      {.shape = Shape(kAssistant, pl::Phase::kDraft, {Seg(0, slots().positions(0), 1, 256)}),
       .work = work,
       .step_bytes = {},
       .advance = false,
       .ahead = {}});
  ASSERT_FALSE(refused.has_value());
  EXPECT_TRUE(refused.error().clean);
  EXPECT_EQ(refused.error().slot, 0U);
}

// ------------------------------------------------- the stages' rules

TEST_F(DecodingTest, StepsKeepTheirStagesRulesAndRowInvariantVerifiesReadAlone) {
  const std::array<std::uint32_t, 3> prompts = {40, 40, 40};
  Prefill(prompts);
  const auto run = [&](const pl::StepShape& shape, bool advance) {
    std::vector<std::vector<std::int32_t>> tokens;
    std::vector<en::SegmentWork> work;
    tokens.reserve(shape.segments.size());
    for (const auto& s : shape.segments) tokens.emplace_back(s.rows, 9);
    for (const auto& t : tokens) work.push_back({.tokens = t, .bytes = {}});
    return runner_->RunStep(
        {.shape = shape, .work = work, .step_bytes = {}, .advance = advance, .ahead = {}});
  };
  // A verify never advances and starts at the committed positions.
  EXPECT_FALSE(run(Shape(0, pl::Phase::kVerify, {Seg(0, 40, 2, 256)}), true).has_value());
  auto wrong = run(Shape(0, pl::Phase::kVerify, {Seg(0, 39, 2, 256)}), false);
  ASSERT_FALSE(wrong.has_value());
  EXPECT_EQ(wrong.error().slot, 0U);
  EXPECT_FALSE(run(Shape(0, pl::Phase::kVerify, {Seg(0, 40, kVerifyRows + 1, 256)}), false));
  // A drafter never commits, and drafts within its chunk bound.
  EXPECT_FALSE(run(Shape(kMtp, pl::Phase::kDraft, {Seg(0, 40, 1, 512)}), true).has_value());
  auto far = run(Shape(kMtp, pl::Phase::kDraft, {Seg(0, 40 + kChunk, 1, 512)}), false);
  ASSERT_FALSE(far.has_value());
  EXPECT_EQ(far.error().slot, 0U);
  // Behind the committed positions (a catch-up), at its stage's 512.
  auto caught = run(Shape(kMtp, pl::Phase::kDraft, {Seg(0, 30, 11, 512)}), false);
  ASSERT_TRUE(caught.has_value()) << caught.error().what;
  EXPECT_EQ(slots().positions(0), 40U);
  EXPECT_EQ(slots().read_align(kMtp), 512U);
  EXPECT_EQ(slots().read_align(0), 256U);

  // The composer: a stage's own alignment alone, the joined one together,
  // and a row-invariant verify at each owner's lone reads, never its
  // peers'.
  md::Batching caps = Caps();
  caps.joined_read_align = 2048;
  caps.common_read = true;
  auto composer = en::WaveComposer::For(caps, slots());
  ASSERT_TRUE(composer.has_value());
  EXPECT_EQ(composer->LoneRead(kMtp, 30, 11), 512U);
  const auto draft = composer->Compose(std::vector<en::PendingWork>{
      {.slot = 0, .stage = kMtp, .phase = pl::Phase::kDraft, .past = 30, .rows = 11}});
  ASSERT_EQ(draft.steps.size(), 1U);
  EXPECT_EQ(draft.steps[0].shape.read_align, 512U);
  std::vector<en::PendingWork> verify;
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    verify.push_back({.slot = slot,
                      .stage = 0,
                      .phase = pl::Phase::kVerify,
                      .past = slot == 2 ? 300U : 40U,
                      .rows = 3,
                      .outputs = 3,
                      .row_invariant = true});
  }
  const auto exact = composer->Compose(verify);
  ASSERT_EQ(exact.steps.size(), 1U);
  EXPECT_EQ(exact.steps[0].shape.read_align, 256U);
  EXPECT_EQ(exact.steps[0].shape.segments[0].read_cells, 256U);
  EXPECT_EQ(exact.steps[0].shape.segments[2].read_cells, 512U);
  for (auto& v : verify) v.row_invariant = false;
  const auto batched = composer->Compose(verify);
  EXPECT_EQ(batched.steps[0].shape.read_align, 2048U);
  EXPECT_EQ(batched.steps[0].shape.segments[0].read_cells, kContext);  // 2,048, at most the context
  // The runner refuses a row-invariant step whose reads follow its peers.
  auto joined = run(
      Shape(0, pl::Phase::kVerify, {Seg(0, 40, 2, 2048), Seg(1, 40, 2, 2048)}, 2048, true), false);
  ASSERT_FALSE(joined.has_value());
  EXPECT_TRUE(joined.error().clean);
  EXPECT_FALSE(slots().verify_pending(0));
  // A composer whose stage reads otherwise than the state's runs nothing.
  auto other = en::WaveComposer::Make(
      Caps(), std::vector<en::StageReads>{
                  {kContext, 256}, {kContext, 256}, {kContext, 256}, {kContext, 256}});
  ASSERT_TRUE(other.has_value());
  const std::vector<std::int32_t> one = {9};
  const std::array<en::SegmentWork, 1> work = {en::SegmentWork{.tokens = one, .bytes = {}}};
  const auto refused = en::RunWave(
      *runner_, *other,
      std::vector<en::PendingWork>{{.slot = 0, .stage = 0, .past = 40, .rows = 1}}, work);
  EXPECT_TRUE(refused.outcomes[0].refusal.has_value());
  EXPECT_FALSE(en::DecodingOrchestrator::Make(*runner_, *other, Cascade(), Policy()).has_value());
}

// ----------------------------------------------------- the other modes

TEST_F(DecodingTest, SinglePassModesAndRefusedModes) {
  using K = en::DecodingMode::Kind;
  const auto refused = [&](en::DecodingMode mode) {
    return !en::DecodingOrchestrator::Make(*runner_, *composer_, std::move(mode), Policy())
                .has_value();
  };
  EXPECT_TRUE(refused(en::DecodingMode{.kind = K::kBlockDiffusion}));  // declared, not built
  EXPECT_TRUE(refused(en::DecodingMode{.kind = K::kPlain, .drafters = {Mtp(1)}}));
  EXPECT_TRUE(refused(en::DecodingMode{.kind = K::kSpeculative}));
  EXPECT_TRUE(refused(en::DecodingMode{.kind = K::kSpeculative, .drafters = {{.stage = 0}}}));
  EXPECT_TRUE(refused(en::DecodingMode{.kind = K::kSpeculative, .drafters = {Mtp(1), Mtp(1)}}));
  EXPECT_TRUE(refused(
      en::DecodingMode{.kind = K::kSpeculative, .drafters = {Mtp(4), Block(4)}}));  // 9 rows
  // The assistant reads the target's state: only borrowing it.
  EXPECT_TRUE(
      refused(en::DecodingMode{.kind = K::kSpeculative, .drafters = {{.stage = kAssistant}}}));
  EXPECT_FALSE(en::DecodingOrchestrator::Make(*runner_, *composer_, Cascade(), {}).has_value());

  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts);
  auto plain = Make({.kind = K::kPlain});
  std::vector<en::DecodeWork> work;
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    work.push_back({.slot = slot, .history = history_[slot], .greedy = true});
  }
  const auto decoded = plain.Step(work);
  EXPECT_EQ(decoded.steps, 1U);
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    const auto& out = decoded.outcomes[slot];
    ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
    EXPECT_EQ(out.kept, 1U);
    EXPECT_EQ(slots().positions(slot), prompts[slot] + 1);
    // The device's choice: the segment's own output (the lowering's form).
    ASSERT_EQ(out.outputs.size(), sizeof(std::int32_t));
    std::int32_t chosen = 0;
    std::memcpy(&chosen, out.outputs.data(), sizeof(chosen));
    EXPECT_EQ(chosen, Truth(prompts[slot]) + 1000);
  }
  // Scored: every given token's row, from the positions.
  auto scored = Make({.kind = K::kScored});
  const std::vector<std::int32_t> score = {1, 2, 3, 4, 5};
  const std::array<en::DecodeWork, 1> one = {en::DecodeWork{.slot = 0, .score = score}};
  const auto rows = scored.Step(one);
  ASSERT_FALSE(rows.outcomes[0].refusal.has_value());
  EXPECT_EQ(rows.outcomes[0].kept, 5U);
  EXPECT_EQ(Rows(rows.outcomes[0].outputs).size(), 5U);
  EXPECT_EQ(slots().positions(0), prompts[0] + 6);
  // Work that does not continue its slot's positions is refused alone.
  auto sampled = Make({.kind = K::kSampled});
  const std::array<en::DecodeWork, 2> mixed = {
      en::DecodeWork{.slot = 1, .history = std::span(history_[1]).first(5)},
      en::DecodeWork{.slot = 2, .history = history_[2]}};
  history_[2].push_back(0);  // its anchor: the sampler's choice
  const auto sampled_out = sampled.Step(
      std::array<en::DecodeWork, 2>{mixed[0], en::DecodeWork{.slot = 2, .history = history_[2]}});
  EXPECT_TRUE(sampled_out.outcomes[0].refusal.has_value());
  ASSERT_FALSE(sampled_out.outcomes[1].refusal.has_value());
  EXPECT_EQ(slots().positions(2), prompts[2] + 2);
}

TEST_F(DecodingTest, PrefillOutcomesKeepTheirPlaceInAJoinedStep) {
  md::Batching caps = Caps();
  caps.join_prefill = true;
  auto composer = en::WaveComposer::For(caps, slots());
  ASSERT_TRUE(composer.has_value());
  en::PrefillOrchestrator prefill(*runner_, *composer,
                                  {.chunk_rows = kChunk,
                                   .lookahead = 0,
                                   .capture_ahead = false,
                                   .prepare_ahead = false,
                                   .state_only = true});
  std::array<std::vector<std::int32_t>, kSlots> tokens;
  std::vector<en::PromptWork> prompts;
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    for (std::uint32_t q = 0; q < 20 + slot; ++q) tokens[slot].push_back(Truth(q));
    prompts.push_back({.slot = slot, .stage = 0, .tokens = tokens[slot], .all_outputs = slot == 1});
  }
  const auto report = prefill.Step(prompts);
  EXPECT_EQ(report.steps, 1U);
  std::uint32_t rows = 0, outputs = 0;
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    const auto& out = report.outcomes()[slot];
    ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
    EXPECT_EQ(out.segment, slot);
    EXPECT_EQ(out.first_row, rows);
    EXPECT_EQ(out.first_output, outputs);
    rows += 20 + slot;
    outputs += slot == 1 ? 21 : 1;
  }
}

// -------------------------------------------------------------- challenges

TEST_F(TruncatingOnlyTest, ATargetSavingNothingAwaitsItsAcceptAndUndoesAFailedVerify) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 2> prompts = {40, 41};
  Prefill(prompts, &o);
  accept_ = {kAll, 1, kAll};
  const auto report = Unit(o, {0, 1});
  const std::array<std::uint32_t, 2> kept = {5, 2};
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    const auto& out = report.outcomes[slot];
    ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
    EXPECT_EQ(out.kept, kept[slot]);
    EXPECT_EQ(slots().positions(slot), prompts[slot] + kept[slot]);
    EXPECT_TRUE(slots().live(slot, 0).saved().empty());  // every tensor truncates
  }
  // A verify failing after its job queued work: undone whole (the target
  // by nothing, the drafters' taps by their saves), every slot usable.
  accept_ = {kAll, kAll, kAll};
  source_->options().fail_run = kn::StepError::kRejected;
  source_->options().fail_phase = pl::Phase::kVerify;
  const auto failed = Unit(o, {0, 1});
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_TRUE(failed.outcomes[slot].refusal.has_value());
    EXPECT_EQ(slots().positions(slot), prompts[slot] + kept[slot]);
    EXPECT_FALSE(slots().verify_pending(slot));
    EXPECT_TRUE(slots().usable(slot));
  }
  source_->options().fail_run.reset();
  source_->options().fail_phase.reset();
  const auto next = Unit(o, {0, 1});
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(next.outcomes[slot].refusal.has_value()) << next.outcomes[slot].refusal->what;
    EXPECT_EQ(next.outcomes[slot].kept, 5U);
    EXPECT_EQ(slots().positions(slot), prompts[slot] + kept[slot] + 5);
  }
}

TEST_F(DecodingTest, ABuildBindsOnlyTheStateItsStageMayWrite) {
  const std::array<std::uint32_t, 1> prompts = {40};
  Prefill(prompts);
  std::optional<ir::StateRef> stray;
  source_->options().extra_state = [&](const pl::StepShape&) {
    return stray ? std::vector<ir::StateRef>{*stray} : std::vector<ir::StateRef>{};
  };
  const std::vector<std::int32_t> token = {9};
  const std::array<en::SegmentWork, 1> work = {en::SegmentWork{.tokens = token, .bytes = {}}};
  const auto run = [&](std::uint16_t stage, ir::StateRef ref) {
    stray = ref;
    const std::uint32_t align = slots().read_align(stage);
    const std::uint32_t past = slots().positions(0);
    return runner_->RunStep(
        {.shape = Shape(stage, stage == 0 ? pl::Phase::kDecode : pl::Phase::kDraft,
                        {Seg(0, past, 1, align)}, align),
         .work = work,
         .step_bytes = {},
         .advance = stage == 0,
         .ahead = {}});
  };
  const auto refused = [&](std::uint16_t stage, ir::StateRef ref) {
    auto ran = run(stage, ref);
    ASSERT_FALSE(ran.has_value()) << stage << " binds " << ref.stage << "/" << ref.tensor;
    EXPECT_TRUE(ran.error().clean);
    EXPECT_EQ(slots().positions(0), 40U);
    EXPECT_TRUE(slots().usable(0));
  };
  // The target: never a drafter's own state, nor its view of the target's.
  refused(0, {.stage = kMtp, .tensor = 0, .layer = 0, .segment = 0});
  refused(0, {.stage = kAssistant, .tensor = 0, .layer = 0, .segment = 0});
  refused(0, {.stage = kAssistant, .tensor = 1, .layer = 0, .segment = 0});
  // A drafter: never the target's state, nor another drafter's.
  refused(kMtp, {.stage = 0, .tensor = 0, .layer = 0, .segment = 0});
  refused(kMtp, {.stage = kBlock, .tensor = 0, .layer = 0, .segment = 0});
  // The drafters' taps the target writes; a drafter's own stage.
  auto tap = run(0, {.stage = kMtp, .tensor = 1, .layer = 0, .segment = 0});
  ASSERT_TRUE(tap.has_value()) << tap.error().what;
  auto own = run(kMtp, {.stage = kMtp, .tensor = 1, .layer = 0, .segment = 0});
  ASSERT_TRUE(own.has_value()) << own.error().what;
}

TEST_F(DecodingTest, ACascadesSecondDrafterRefusedAfterItsFirstRanVerifiesWhatItHas) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  source_->options().refuse_build = [](const pl::StepShape& shape) {
    return shape.stage == kBlock &&
           std::ranges::any_of(shape.segments, [](const pl::Segment& s) { return s.slot == 1; });
  };
  const auto report = Unit(o, {0, 1, 2});
  const auto& lone = report.outcomes[1];
  ASSERT_FALSE(lone.refusal.has_value()) << lone.refusal->what;
  ASSERT_EQ(lone.drafts.size(), 2U);
  EXPECT_FALSE(lone.drafts[0].refusal.has_value());
  EXPECT_TRUE(lone.drafts[1].refusal.has_value());
  EXPECT_EQ(lone.proposed, (std::vector<std::int32_t>{Truth(42), Truth(43)}));
  EXPECT_EQ(lone.kept, 3U);
  EXPECT_EQ(o.cursor(1, 0), 41U);
  for (const std::uint32_t slot : {0U, 2U}) {
    ASSERT_FALSE(report.outcomes[slot].refusal.has_value());
    EXPECT_EQ(report.outcomes[slot].kept, 5U);
  }
  // The block's ring holds what its peers' blocks wrote and nothing of slot
  // 1's; the next unit drafts from the kept rows.
  source_->options().refuse_build = {};
  draft_rows_.clear();
  const auto next = Unit(o, {0, 1, 2});
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    ASSERT_FALSE(next.outcomes[slot].refusal.has_value()) << next.outcomes[slot].refusal->what;
    EXPECT_EQ(next.outcomes[slot].kept, 5U);
    EXPECT_EQ(verify_rows_[slot].front().hash,
              Hash(std::span(history_[slot]).first(std::size_t{slots().positions(slot)} - 4)));
  }
  const auto& mtp = draft_rows_[{1, 0}];
  ASSERT_FALSE(mtp.empty());
  EXPECT_EQ(mtp.front().position, 44);
  EXPECT_EQ(mtp.front().tap, Truth(43));
}

TEST_F(DecodingTest, AnAlternativeLeftBehindPastItsChunkCatchesUpItsLastChunk) {
  std::size_t pick = 1;
  auto policy = Policy();
  policy.choose = [&](std::uint32_t) -> std::optional<std::size_t> { return pick; };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {Mtp(2), Block(3)},
                 .combine = en::DecodingMode::Drafters::kAlternatives,
                 .row_invariant = false},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts = {30};
  Prefill(prompts, &o);
  // The block for 20 units: 80 positions, past the MTP's chunk of 64.
  for (int unit = 0; unit < 20; ++unit) {
    const auto report = Unit(o, {0});
    ASSERT_FALSE(report.outcomes[0].refusal.has_value()) << report.outcomes[0].refusal->what;
    ASSERT_EQ(report.outcomes[0].kept, 4U);
  }
  ASSERT_EQ(slots().positions(0), 110U);
  EXPECT_EQ(o.cursor(0, 0), 30U);
  // Then the MTP: it catches up its last chunk's rows and drafts.
  pick = 0;
  draft_rows_.clear();
  const std::size_t from = source_->built().size();
  const auto report = Unit(o, {0});
  const auto& out = report.outcomes[0];
  ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
  ASSERT_EQ(out.drafts.size(), 1U);
  EXPECT_FALSE(out.drafts[0].refusal.has_value()) << out.drafts[0].refusal->what;
  EXPECT_EQ(out.drafts[0].proposed, 2U);
  EXPECT_EQ(out.kept, 3U);
  EXPECT_EQ(o.cursor(0, 0), 110U);
  const auto& mtp = draft_rows_[{0, 0}];
  ASSERT_FALSE(mtp.empty());
  EXPECT_EQ(mtp.front().position, 110);
  EXPECT_EQ(mtp.front().tap, Truth(109));
  // Backlog of kChunk (64) rows drains in canonical power-of-two headless
  // chunks {32, 16, 8, 4}, leaving pass 0 at 4 rows and pass 1 at 1 row.
  std::vector<std::uint32_t> passes;
  for (std::size_t i = from; i < source_->built().size(); ++i) {
    const auto& b = source_->built()[i];
    if (!b.measuring && b.shape.phase == pl::Phase::kDraft && b.shape.stage == kMtp) {
      passes.push_back(b.shape.segments.front().rows);
    }
  }
  EXPECT_EQ(passes, (std::vector<std::uint32_t>{32, 16, 8, 4, 4, 1}));
}

// F15a: the prompt's rows of a catch-up drafter's own cache are written as
// the prompt commits (its attention reads the prompt as the target saw it),
// not left stale while its first pass starts at the committed positions.
TEST_F(DecodingTest, APromptCatchUpWritesTheDraftersPromptRowsBeforeItsFirstPass) {
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {Mtp(2)},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false});
  const std::array<std::uint32_t, 2> prompts = {30, 40};
  Prefill(prompts);
  // Slot 1 as a reset leaves it: its state claimed through its positions.
  o.Reset(1);
  const std::size_t from = source_->built().size();
  const std::array<en::PromptCatchUp, 1> work = {
      {{.slot = 0, .first = 0, .history = history_[0], .restart = true}}};
  EXPECT_EQ(o.CatchUpPrompt(work), 1U);
  EXPECT_EQ(o.cursor(0, 0), 30U);
  EXPECT_EQ(o.cursor(1, 0), 40U);
  // One headless pass of the prompt's rows.
  std::vector<std::uint32_t> passes;
  for (std::size_t i = from; i < source_->built().size(); ++i) {
    const auto& b = source_->built()[i];
    if (!b.measuring && b.shape.phase == pl::Phase::kDraft && b.shape.stage == kMtp) {
      passes.push_back(b.shape.segments.front().rows);
      EXPECT_FALSE(b.shape.segments.front().want_head);
    }
  }
  EXPECT_EQ(passes, (std::vector<std::uint32_t>{30}));
  const auto caught = Read(0, kMtp, 0, 0, 30);
  for (std::uint32_t q = 0; q < 30; ++q)
    EXPECT_TRUE(Holds(caught[q], 0, q, Truth(q))) << "row " << q;
  // The reset slot's prompt rows were never written: what the drafter's
  // attention read before this fix.
  for (const auto& cell : Read(1, kMtp, 0, 0, 40)) EXPECT_EQ(cell.magic, 0);
  // Each first pass then starts at the committed positions: one row.
  const auto report = Unit(o, {0});
  ASSERT_FALSE(report.outcomes[0].refusal.has_value()) << report.outcomes[0].refusal->what;
  EXPECT_EQ(report.outcomes[0].kept, 3U);
  const auto& mtp = draft_rows_[{0, 0}];
  ASSERT_FALSE(mtp.empty());
  EXPECT_EQ(mtp.front().position, 30);
  // A chunk that continues a prompt catches up from where the last stopped
  // (the verify's anchor here), never before it.
  history_[0].resize(slots().positions(0));
  const std::uint32_t cursor = o.cursor(0, 0);
  EXPECT_EQ(cursor, 30U);
  const std::array<en::PromptCatchUp, 1> next = {
      {{.slot = 0, .first = slots().positions(0), .history = history_[0], .restart = false}}};
  EXPECT_EQ(o.CatchUpPrompt(next), 1U);
  EXPECT_EQ(o.cursor(0, 0), slots().positions(0));
  const auto rewritten = Read(0, kMtp, 0, cursor, slots().positions(0) - cursor);
  for (std::uint32_t r = 0; r < rewritten.size(); ++r)
    EXPECT_TRUE(Holds(rewritten[r], 0, cursor + r, history_[0][cursor + r])) << "row " << r;
}

// F15a: the prefill lookahead predicts the catch-up drafter's rows of this
// chunk and of the next (all but each chunk's first) and builds them beside
// the target's chunk, instead of planning them on use between chunks.
TEST_F(DecodingTest, PrefillPredictsTheDraftersCatchUpOfThisChunkAndTheNext) {
  en::PrefillOrchestrator prefill(*runner_, *composer_, {.chunk_rows = kChunk, .lookahead = 1});
  const std::array<en::PrefillUnit, 1> units{{{.current = {.slot = 0,
                                                           .stage = 0,
                                                           .phase = pl::Phase::kPrefill,
                                                           .past = 0,
                                                           .rows = 40,
                                                           .outputs = 0,
                                                           .want_head = false},
                                               .work = {},
                                               .next = {.rows = 30}}}};
  const en::PrefillContinuation continuation{.catch_up_stage = kMtp};
  auto ahead = prefill.Predict(units, {}, continuation, std::array<std::size_t, 1>{0});
  ASSERT_TRUE(ahead) << llmp::test_support::Failed(ahead).value_or("");
  std::vector<std::pair<std::uint32_t, std::uint32_t>> drafted;
  std::size_t last = 0;
  for (std::size_t i = 0; i < ahead->shapes().size(); ++i) {
    const auto& shape = *ahead->shapes()[i];
    if (shape.stage != kMtp) continue;
    EXPECT_EQ(shape.phase, pl::Phase::kDraft);
    ASSERT_EQ(shape.segments.size(), 1U);
    EXPECT_FALSE(shape.segments[0].want_head);
    drafted.emplace_back(shape.segments[0].past, shape.segments[0].rows);
    last = i + 1;
  }
  EXPECT_EQ(drafted, (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{1, 39}, {41, 29}}));
  // Built beside the chunk even past the lookahead's one future.
  EXPECT_GE(ahead->build, last);
  // Without a catch-up drafter, nothing of its stage is predicted.
  auto plain = prefill.Predict(units, {}, {}, std::array<std::size_t, 1>{0});
  ASSERT_TRUE(plain);
  for (const auto& shape : plain->shapes()) EXPECT_EQ(shape->stage, 0U);
}

TEST_F(DecodingTest, ASegmentWiderThanItsStagesPerRowStateIsRefused) {
  const std::array<std::uint32_t, 1> prompts = {kChunk};
  Prefill(prompts);
  auto borrow = slots().Borrow(0, 0);
  ASSERT_TRUE(borrow.has_value()) << borrow.error();
  const auto run = [&](std::uint32_t rows) {
    const std::vector<std::int32_t> tokens(rows, 9);
    const std::array<en::SegmentWork, 1> work = {en::SegmentWork{.tokens = tokens, .bytes = {}}};
    return runner_->RunStep({.shape = Shape(kAssistant, pl::Phase::kDraft, {Seg(0, 20, rows, 256)}),
                             .work = work,
                             .step_bytes = {},
                             .advance = false,
                             .ahead = {}});
  };
  // The assistant's per-row cells hold one chunk of 64 rows.
  auto wide = run(kChunk + 1);
  ASSERT_FALSE(wide.has_value());
  EXPECT_TRUE(wide.error().clean);
  auto fits = run(kChunk);
  ASSERT_TRUE(fits.has_value()) << fits.error().what;
}

TEST_F(DecodingTest, AnAdaptiveDrafterAtTheRunnersVerifyRows) {
  en::DrafterSpec mtp = Mtp(kVerifyRows - 1);
  mtp.adaptive = true;
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false});
  EXPECT_EQ(o.mode().verify_rows(), kVerifyRows);
  const std::array<std::uint32_t, 1> prompts = {40};
  Prefill(prompts, &o);
  std::uint32_t at = 40;
  for (int unit = 0; unit < 6; ++unit) {
    const auto report = Unit(o, {0});
    const auto& out = report.outcomes[0];
    ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
    ASSERT_EQ(out.drafts.size(), 1U);
    EXPECT_LE(out.drafts[0].depth, kVerifyRows - 1);
    EXPECT_LE(verified_[0].size(), kVerifyRows);
    EXPECT_EQ(out.kept, out.drafts[0].depth + 1);
    at += out.kept;
    EXPECT_EQ(slots().positions(0), at);
    EXPECT_EQ(verify_rows_[0].front().hash, Hash(std::span(history_[0]).first(at - out.kept + 1)));
  }
}

TEST_F(DecodingTest, AFailedDraftQuarantinesItsOwnStageNeverTheTargets) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  ASSERT_FALSE(Unit(o, {0, 1, 2}).outcomes[0].refusal.has_value());
  source_->options().fail_run = kn::StepError::kUnknown;
  source_->options().fail_phase = pl::Phase::kDraft;
  runner_->DropPlans();  // Reach Run and its post-submission failure hook.
  const auto executed = source_->executed();
  const auto commits = commits_;
  const auto failed = Unit(o, {0});
  EXPECT_GT(source_->executed(), executed);  // Actual draft writes, not only input staging.
  EXPECT_EQ(commits_ - commits, 1U);         // Prior target commitment positively retired.
  ASSERT_TRUE(failed.outcomes[0].refusal.has_value());
  ASSERT_FALSE(failed.outcomes[0].drafts.empty());
  EXPECT_TRUE(failed.outcomes[0].drafts[0].refusal.has_value());
  EXPECT_NE(failed.outcomes[0].drafts[0].refusal->what.find("the fake faulted"), std::string::npos);
  EXPECT_EQ(slots().positions(0), 45U);
  EXPECT_FALSE(slots().verify_pending(0));
  // The draft's job ran what the Accept owed whole, then its run failed
  // after queueing: only the MTP's stage may hold its writes.
  EXPECT_FALSE(slots().owed(0));
  EXPECT_FALSE(slots().live(0, 0).quarantined());
  EXPECT_TRUE(slots().live(0, kMtp).quarantined());
  EXPECT_FALSE(slots().live(0, kBlock).quarantined());
  EXPECT_FALSE(slots().live(0, kAssistant).quarantined());
  EXPECT_FALSE(slots().usable(0));
  EXPECT_TRUE(slots().usable(1));
  source_->options().fail_run.reset();
  source_->options().fail_phase.reset();
  // A recovery discards that slot alone; its peers continue.
  ASSERT_TRUE(node_.EndRequest(0));
  auto recovered = slots().RecoverInPlace({});
  ASSERT_TRUE(recovered.has_value()) << recovered.error();
  EXPECT_EQ(*recovered, 0b001U);
  ASSERT_TRUE(slots().SelectSlots(std::vector<std::uint32_t>{0, 1, 2}));
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  const std::array<std::uint32_t, 1> again = {40};
  Prefill(again, &o);
  const auto next = Unit(o, {0, 1, 2});
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    ASSERT_FALSE(next.outcomes[slot].refusal.has_value()) << next.outcomes[slot].refusal->what;
    EXPECT_EQ(next.outcomes[slot].kept, 5U);
    const std::uint32_t before = slots().positions(slot) - 5;
    EXPECT_EQ(verify_rows_[slot].front().hash,
              Hash(std::span(history_[slot]).first(std::size_t{before} + 1)));
  }
}

TEST_F(DecodingTest, UnknownInputTransportNeverClaimsTheProgramsNarrowWriteScope) {
  auto decoder = Make(Cascade());
  const std::array<std::uint32_t, 3> prompts{40, 41, 42};
  Prefill(prompts, &decoder);
  ASSERT_FALSE(Unit(decoder, {0, 1, 2}).outcomes[0].refusal);
  runner_->DropPlans();
  bool armed = false;
  source_->options().on_build = [&](const pl::StepShape& shape, bool measuring) {
    if (!measuring && !armed && shape.phase == pl::Phase::kDraft) {
      armed = true;
      llmp::providers::fake::FailNextCopy(llmp::providers::CopyKind::kHostToDevice,
                                          shape.rows() * sizeof(std::int32_t), true);
    }
  };
  const auto executed = source_->executed();
  const auto failed = Unit(decoder, {0});
  llmp::providers::fake::ClearCopyFailure();
  source_->options().on_build = {};
  ASSERT_TRUE(armed);
  ASSERT_TRUE(failed.outcomes[0].refusal);
  ASSERT_FALSE(failed.outcomes[0].drafts.empty());
  ASSERT_TRUE(failed.outcomes[0].drafts[0].refusal);
  EXPECT_NE(failed.outcomes[0].drafts[0].refusal->what.find("an input copy"), std::string::npos);
  EXPECT_FALSE(failed.outcomes[0].refusal->clean);
  EXPECT_EQ(source_->executed(), executed);  // The transport failed before program Run.
  EXPECT_FALSE(slots().faulted());           // A retired transport error is local to this owner.
  for (std::size_t stage = 0; stage < slots().stages(); ++stage)
    EXPECT_TRUE(slots().live(0, stage).quarantined());
  EXPECT_TRUE(slots().usable(1));
  EXPECT_TRUE(slots().usable(2));
}

// The provider deliberately withholds retirement. Keep the complete node,
// source and runner alive until the subprocess exits; a failed teardown or
// a test destructor would not grant permission to release their allocations.
class UnprovenDraftProbe final : public DecodingTest {
 public:
  explicit UnprovenDraftProbe(bool direct) : DecodingTest(direct) {}
  void TestBody() override {}
  void Exercise() {
    SetUp();
    if (HasFatalFailure()) return;
    auto decoder = Make(Cascade());
    const std::array<std::uint32_t, 3> prompts{40, 41, 42};
    Prefill(prompts, &decoder);
    if (HasFatalFailure()) return;
    ASSERT_FALSE(Unit(decoder, {0, 1, 2}).outcomes[0].refusal);
    runner_->DropPlans();
    source_->options().fail_run = kn::StepError::kUnknown;
    source_->options().fail_phase = pl::Phase::kDraft;
    bool armed = false;
    auto& execution = static_cast<llmp::providers::fake::FakeDeviceExecution&>(node_.execution());
    source_->options().on_build = [&](const pl::StepShape& shape, bool measuring) {
      if (!measuring && !armed && shape.phase == pl::Phase::kDraft) {
        armed = true;
        execution.FailNextQuery(llmp::providers::ProviderError::kUnknown);
      }
    };
    const auto queued = source_->queued();
    const auto executed = source_->executed();
    const auto failed = Unit(decoder, {0});
    std::fprintf(stderr,
                 "lost-fence probe: direct=%d armed=%d queued=%llu->%llu executed=%llu->%llu\n",
                 node_.direct() ? 1 : 0, armed ? 1 : 0, static_cast<unsigned long long>(queued),
                 static_cast<unsigned long long>(source_->queued()),
                 static_cast<unsigned long long>(executed),
                 static_cast<unsigned long long>(source_->executed()));
    if (failed.outcomes[0].refusal)
      std::fprintf(stderr, "lost-fence outcome: %s\n", failed.outcomes[0].refusal->what.c_str());
    ASSERT_TRUE(armed);
    EXPECT_GT(source_->queued(), queued);  // Own draft was submitted before the lost fence.
    ASSERT_TRUE(failed.outcomes[0].refusal);
    ASSERT_FALSE(failed.outcomes[0].drafts.empty());
    ASSERT_TRUE(failed.outcomes[0].drafts[0].refusal);
    EXPECT_NE(failed.outcomes[0].drafts[0].refusal->what.find("the fake faulted"),
              std::string::npos);
    EXPECT_FALSE(failed.outcomes[0].refusal->clean);
    for (std::size_t stage = 0; stage < slots().stages(); ++stage)
      EXPECT_TRUE(slots().live(0, stage).quarantined());
    if (node_.direct()) {
      // DirectStep owns its fence outside the scheduler: the complete held
      // request and retained runner transaction protect every active peer.
      EXPECT_FALSE(node_.scheduler().fault());
      EXPECT_FALSE(slots().faulted());
      EXPECT_TRUE(node_.InRequest(0));
      EXPECT_TRUE(slots().usable(1));
      EXPECT_TRUE(slots().usable(2));
    } else {
      EXPECT_EQ(node_.scheduler().fault(), llmp::scheduler::Fault::kUnproven);
      EXPECT_TRUE(slots().faulted());
      for (std::uint32_t slot = 1; slot < kSlots; ++slot)
        for (std::size_t stage = 0; stage < slots().stages(); ++stage)
          EXPECT_TRUE(slots().live(slot, stage).quarantined());
    }
    const auto before_peer = source_->queued();
    const auto peer_past = slots().positions(1);
    const std::array token{Truth(peer_past)};
    const std::array work{en::SegmentWork{.tokens = token, .history = history_[1]}};
    const auto peer =
        runner_->RunStep({.shape = Shape(0, pl::Phase::kDecode, {Seg(1, peer_past, 1, 256)}),
                          .work = work,
                          .ahead = {}});
    ASSERT_FALSE(peer);
    EXPECT_FALSE(peer.error().clean);
    EXPECT_NE(peer.error().what.find("unproven effects"), std::string::npos);
    EXPECT_EQ(source_->queued(), before_peer);
    const auto held = runner_->plans().size();
    ASSERT_GT(held, 0U);
    runner_->DropPlans();
    EXPECT_EQ(runner_->plans().size(), held);  // Unproven transaction still protects its plans.
    if (!node_.direct()) return;               // the scheduler faulted: nothing less than a restart
    // D-102's rung 2: a later fence of the stream, seen complete, proves the
    // lost step's end. Acknowledged, the runner drops its plans and steps
    // again; the recovery discards the slot the failed work touched.
    source_->options().fail_run.reset();
    source_->options().fail_phase.reset();
    source_->options().on_build = {};
    auto fenced = node_.RecoverAfterFence(*runner_);
    ASSERT_TRUE(fenced) << fenced.error();
    EXPECT_FALSE(node_.InRequest(0));
    EXPECT_EQ(runner_->plans().size(), 0U);
    auto recovered = slots().RecoverInPlace({});
    ASSERT_TRUE(recovered.has_value()) << recovered.error();
    EXPECT_EQ(*recovered & 1U, 1U);
    ASSERT_TRUE(slots().SelectSlots(std::vector<std::uint32_t>{0, 1, 2}));
    ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
    const std::array<std::uint32_t, 1> again{40};
    Prefill(again, &decoder);
    if (HasFatalFailure()) return;
    const auto next = Unit(decoder, {0, 1, 2});
    for (std::uint32_t slot = 0; slot < kSlots; ++slot)
      ASSERT_FALSE(next.outcomes[slot].refusal.has_value()) << next.outcomes[slot].refusal->what;
  }
};

void CheckUnprovenDraft(bool direct) {
  EXPECT_EXIT(
      {
        auto* retained = new UnprovenDraftProbe(direct);
        retained->Exercise();
        const auto* result = ::testing::UnitTest::GetInstance()->current_test_info()->result();
        for (int i = 0; i < result->total_part_count(); ++i) {
          const auto& part = result->GetTestPartResult(i);
          if (part.failed())
            std::fprintf(stderr, "%s:%d: %s\n", part.file_name() ? part.file_name() : "child",
                         part.line_number(), part.message());
        }
        std::fflush(stderr);
        std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(DecodingUnprovenDeathTest, DirectOwnProgramUnknownRetainsEveryAffectedStageAndCompleteOwner) {
  CheckUnprovenDraft(true);
}

TEST(DecodingUnprovenDeathTest,
     ScheduledOwnProgramUnknownRetainsEveryAffectedStageAndCompleteOwner) {
  CheckUnprovenDraft(false);
}

TEST_F(DecodingTest, ARefusedCommitAfterItsRestoreFailsItsSlotAlone) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  ASSERT_FALSE(Unit(o, {0}).outcomes[0].refusal.has_value());
  ASSERT_TRUE(slots().owed(0));
  // The next unit's first job queues the restore, then the commit refuses:
  // the state is neither the verify's nor the kept rows'.
  fail_commit_ = true;
  const auto failed = Unit(o, {0});
  fail_commit_ = false;
  ASSERT_TRUE(failed.outcomes[0].refusal.has_value());
  EXPECT_EQ(slots().positions(0), 45U);
  EXPECT_FALSE(slots().usable(0));
  EXPECT_TRUE(slots().live(0, 0).quarantined());
  EXPECT_FALSE(slots().faulted());
  EXPECT_TRUE(slots().usable(1));
  EXPECT_TRUE(slots().usable(2));
  ASSERT_TRUE(node_.EndRequest(0));
  auto recovered = slots().RecoverInPlace({});
  ASSERT_TRUE(recovered.has_value()) << recovered.error();
  EXPECT_EQ(*recovered, 0b001U);
  ASSERT_TRUE(slots().SelectSlots(std::vector<std::uint32_t>{0, 1, 2}));
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  EXPECT_EQ(slots().positions(1), 41U);
  const auto next = Unit(o, {1, 2});
  for (std::uint32_t i = 0; i < 2; ++i) {
    ASSERT_FALSE(next.outcomes[i].refusal.has_value()) << next.outcomes[i].refusal->what;
    EXPECT_EQ(next.outcomes[i].kept, 5U);
  }
}

TEST_F(DecodingTest, OwedWorkAndAStaleBorrowOutliveARecoveryThatSparesTheirSlots) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  accept_[0] = 1;
  ASSERT_FALSE(Unit(o, {0}).outcomes[0].refusal.has_value());
  ASSERT_TRUE(slots().owed(0));
  auto stale = slots().Borrow(1, 0);
  ASSERT_TRUE(stale.has_value()) << stale.error();
  // A recovery that touched neither slot: slot 0 still owes its restore
  // and commit; slot 1's borrow is gone, and its stale return inert.
  ASSERT_TRUE(node_.EndRequest(0));
  auto recovered = slots().RecoverInPlace({});
  ASSERT_TRUE(recovered.has_value()) << recovered.error();
  EXPECT_EQ(*recovered, 0U);
  EXPECT_TRUE(slots().owed(0));
  EXPECT_FALSE(slots().borrowed(1));
  ASSERT_TRUE(slots().SelectSlots(std::vector<std::uint32_t>{0, 1, 2}));
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  auto fresh = slots().Borrow(1, 0);
  ASSERT_TRUE(fresh.has_value()) << fresh.error();
  stale->Return();
  EXPECT_TRUE(slots().borrowed(1, 0));
  fresh->Return();
  EXPECT_FALSE(slots().borrowed(1));
  // The owed work runs first in the next unit's job: the kept rows' state.
  accept_[0] = kAll;
  const auto next = Unit(o, {0, 1});
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(next.outcomes[slot].refusal.has_value()) << next.outcomes[slot].refusal->what;
  }
  EXPECT_EQ(verify_rows_[0].front().position, 42);
  EXPECT_EQ(verify_rows_[0].front().hash, Hash(std::span(history_[0]).first(43)));
  const auto cache = Read(0, 0, 0, 40, 2);
  EXPECT_TRUE(Holds(cache[0], 0, 40, Truth(40)));
  EXPECT_TRUE(Holds(cache[1], 0, 41, Truth(41)));
}

TEST_F(DecodingTest, ASlotSpilledBetweenItsDraftsAndItsVerifyIsRefusedAloneAndResumes) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);
  ASSERT_FALSE(Unit(o, {0, 1, 2}).outcomes[1].refusal.has_value());
  bool spilled = false;
  in_propose_ = [&](std::uint32_t slot, std::size_t drafter) {
    if (slot != 1 || drafter != 1 || spilled) return;
    spilled = true;
    auto spill = slots().Spill(1);
    EXPECT_TRUE(spill) << llmp::test_support::Failed(spill).value_or("");
  };
  const auto report = Unit(o, {0, 1, 2});
  in_propose_ = {};
  ASSERT_TRUE(spilled);
  ASSERT_TRUE(report.outcomes[1].refusal.has_value());
  EXPECT_TRUE(report.outcomes[1].refusal->clean);
  EXPECT_EQ(slots().positions(1), 46U);
  EXPECT_FALSE(slots().verify_pending(1));
  for (const std::uint32_t slot : {0U, 2U}) {
    ASSERT_FALSE(report.outcomes[slot].refusal.has_value());
    EXPECT_EQ(report.outcomes[slot].kept, 5U);
  }
  auto restored = slots().Restore(1);
  ASSERT_TRUE(restored) << llmp::test_support::Failed(restored).value_or("");
  const auto next = Unit(o, {0, 1, 2});
  for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
    ASSERT_FALSE(next.outcomes[slot].refusal.has_value()) << next.outcomes[slot].refusal->what;
    EXPECT_EQ(next.outcomes[slot].kept, 5U);
    const std::uint32_t before = slots().positions(slot) - 5;
    EXPECT_EQ(verify_rows_[slot].front().hash,
              Hash(std::span(history_[slot]).first(std::size_t{before} + 1)));
  }
}

TEST_F(TruncatingTapTest, AFailedVerifyUndoesAStageItWritesAndSavesNothingInByNothing) {
  auto o = Make(Cascade());
  const std::array<std::uint32_t, 2> prompts = {40, 41};
  Prefill(prompts, &o);
  accept_ = {kAll, 1, kAll};
  const auto report = Unit(o, {0, 1});
  const std::array<std::uint32_t, 2> kept = {5, 2};
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(report.outcomes[slot].refusal.has_value()) << report.outcomes[slot].refusal->what;
    EXPECT_EQ(report.outcomes[slot].kept, kept[slot]);
    EXPECT_TRUE(slots().live(slot, 0).saved().empty());
    EXPECT_TRUE(slots().live(slot, kMtp).saved().empty());  // its tap truncates
  }
  // A verify failing after its job queued work writes the MTP's tap past
  // the kept prefix, which is never read: undone whole by nothing, as the
  // target's truncating cache is, never quarantined.
  accept_ = {kAll, kAll, kAll};
  source_->options().fail_run = kn::StepError::kRejected;
  source_->options().fail_phase = pl::Phase::kVerify;
  const auto failed = Unit(o, {0, 1});
  source_->options().fail_run.reset();
  source_->options().fail_phase.reset();
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_TRUE(failed.outcomes[slot].refusal.has_value());
    EXPECT_EQ(slots().positions(slot), prompts[slot] + kept[slot]);
    EXPECT_FALSE(slots().verify_pending(slot));
    EXPECT_FALSE(slots().live(slot, kMtp).quarantined());
    EXPECT_TRUE(slots().usable(slot));
  }
  const auto next = Unit(o, {0, 1});
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(next.outcomes[slot].refusal.has_value()) << next.outcomes[slot].refusal->what;
    EXPECT_EQ(next.outcomes[slot].kept, 5U);
    EXPECT_EQ(slots().positions(slot), prompts[slot] + kept[slot] + 5);
  }
}

// A fixed state that truncates: a verify rewrites it whole, so a partly
// accepted one would leave the rejected rows' state (before the refusal,
// the next verify's first row read the hash of every verified row).
class TruncatedFixedTest : public DecodingFixture {
 protected:
  md::Rollback KvRollback() const override { return md::Rollback::kSnapshot; }
  md::Rollback FixedRollback() const override { return md::Rollback::kTruncate; }
  bool RefusesSetup() const override { return true; }
};

TEST_F(TruncatedFixedTest, AVerifyOfStateItRewritesWholeCannotTruncateIt) {
  EXPECT_NE(setup_refusal_.find("cannot truncate"), std::string::npos) << setup_refusal_;
}

TEST_F(DecodingTest, CompletePassScheduleTruncatesOnlyTheVerifyAndDoesNotTeachTail) {
  auto spec = Mtp(3);
  spec.draft_before_limit = true;
  spec.adaptive = true;
  auto policy = Policy();
  std::uint32_t chosen = 3;
  std::vector<std::tuple<std::uint32_t, std::uint32_t, bool>> observations;
  policy.depth = [&](std::uint32_t, std::size_t) { return chosen; };
  policy.observe = [&](std::uint32_t, std::size_t, std::uint32_t depth, std::uint32_t kept,
                       bool complete) { observations.emplace_back(depth, kept, complete); };
  auto decoding =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}}, std::move(policy));
  const std::array<std::uint32_t, 1> prompt{40};
  Prefill(prompt, &decoding);
  const auto tail = Unit(decoding, {0}, 2);
  ASSERT_FALSE(tail.outcomes[0].refusal);
  ASSERT_EQ(tail.outcomes[0].drafts.size(), 1U);
  EXPECT_EQ(tail.outcomes[0].drafts[0].steps, 3U);
  EXPECT_EQ(tail.outcomes[0].drafts[0].proposed, 3U);
  EXPECT_EQ(tail.outcomes[0].proposed.size(), 3U);
  EXPECT_EQ(verified_[0].size(), 2U);
  ASSERT_EQ(observations.size(), 1U);
  EXPECT_EQ(observations[0], (std::tuple{3U, 2U, false}));
  chosen = 2;
  const auto whole = Unit(decoding, {0});
  ASSERT_FALSE(whole.outcomes[0].refusal);
  EXPECT_EQ(whole.outcomes[0].drafts[0].steps, 2U);
  EXPECT_EQ(verified_[0].size(), 3U);
  EXPECT_EQ(observations.back(), (std::tuple{2U, 3U, true}));
}

// Near the context's end a complete pass schedule shrinks to the rows left
// (E8), rather than refusing the unit, and teaches nothing.
TEST_F(DecodingTest, CompletePassScheduleShrinksAtTheContextTail) {
  auto spec = Mtp(3);
  spec.draft_before_limit = true;
  auto policy = Policy();
  std::uint32_t observations = 0;
  bool taught = false;
  policy.observe = [&](std::uint32_t, std::size_t, std::uint32_t, std::uint32_t, bool complete) {
    ++observations;
    taught = taught || complete;
  };
  auto decoding =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}}, std::move(policy));
  en::PrefillOrchestrator prefill(*runner_, *composer_,
                                  {.chunk_rows = kChunk,
                                   .lookahead = 0,
                                   .capture_ahead = false,
                                   .prepare_ahead = false,
                                   .state_only = true});
  for (std::uint32_t q = 0; q < kContext - 2; ++q) history_[0].push_back(Truth(q));
  for (std::uint32_t past = 0; past < kContext - 2;) {
    const en::PromptWork prompt{.slot = 0,
                                .stage = 0,
                                .tokens = std::span(history_[0]).subspan(past),
                                .past = past,
                                .want_head = true,
                                .all_outputs = false,
                                .boundary = 0,
                                .history = history_[0]};
    const auto report = prefill.Step(std::span(&prompt, 1));
    ASSERT_EQ(report.outcomes().size(), 1U);
    ASSERT_FALSE(report.outcomes()[0].refusal) << report.outcomes()[0].refusal->what;
    ASSERT_EQ(report.outcomes()[0].rows, std::min(kChunk, kContext - 2 - past));
    past += report.outcomes()[0].rows;
    ASSERT_EQ(report.outcomes()[0].last, past == kContext - 2);
    ASSERT_EQ(runner_->slots().positions(0), past);
  }
  history_[0].push_back(Truth(kContext - 2));
  decoding.Reset(0);
  const auto tail = Unit(decoding, {0}, 8);
  ASSERT_FALSE(tail.outcomes[0].refusal) << tail.outcomes[0].refusal->what;
  ASSERT_EQ(tail.outcomes[0].drafts.size(), 1U);
  EXPECT_EQ(tail.outcomes[0].drafts[0].depth, 2U);  // the two rows left, not 3
  EXPECT_EQ(tail.outcomes[0].drafts[0].steps, 2U);
  EXPECT_EQ(tail.outcomes[0].drafts[0].proposed, 2U);
  EXPECT_EQ(verified_[0].size(), 2U);  // the anchor and the one draft that fits
  EXPECT_EQ(runner_->slots().positions(0), kContext);
  EXPECT_EQ(observations, 1U);
  EXPECT_FALSE(taught);
}

// A full-block verify holds every proposal of its block even past what the
// reply may still emit; its judge sees only the rows within `left` (E7).
TEST_F(DecodingTest, AFullBlockVerifyJudgesOnlyTheRowsTheReplyMayEmit) {
  auto spec = Block(3);
  spec.draft_before_limit = true;
  auto decoding =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}}, Policy());
  const std::array<std::uint32_t, 1> prompt{40};
  Prefill(prompt, &decoding);
  const auto tail = Unit(decoding, {0}, 2);
  ASSERT_FALSE(tail.outcomes[0].refusal) << tail.outcomes[0].refusal->what;
  EXPECT_EQ(tail.outcomes[0].proposed.size(), 3U);  // the whole block verified
  EXPECT_EQ(verified_[0].size(), 2U);               // only `left` rows judged
  EXPECT_LE(tail.outcomes[0].kept, 2U);
  EXPECT_LE(tail.outcomes[0].tokens.size(), 2U);
}

TEST_F(DecodingTest, AdaptiveSharedWaveCapsThreeOrMoreLiveSlotsToShorterDepth) {
  auto spec = Mtp(3);
  spec.draft_before_limit = true;
  spec.adaptive = true;
  auto decoding =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}}, Policy());
  const std::array<std::uint32_t, 3> prompts{40, 41, 42};
  Prefill(prompts, &decoding);

  const auto c1 = Unit(decoding, {0});
  ASSERT_FALSE(c1.outcomes[0].refusal);
  ASSERT_EQ(c1.outcomes[0].drafts.size(), 1U);
  EXPECT_EQ(c1.outcomes[0].drafts[0].depth, 3U);

  const auto c2 = Unit(decoding, {0, 1});
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(c2.outcomes[slot].refusal);
    ASSERT_EQ(c2.outcomes[slot].drafts.size(), 1U);
    EXPECT_EQ(c2.outcomes[slot].drafts[0].depth, 3U);
  }

  const auto c3 = Unit(decoding, {0, 1, 2});
  for (std::uint32_t slot = 0; slot < 3; ++slot) {
    ASSERT_FALSE(c3.outcomes[slot].refusal);
    ASSERT_EQ(c3.outcomes[slot].drafts.size(), 1U);
    EXPECT_EQ(c3.outcomes[slot].drafts[0].depth, 2U);
    EXPECT_EQ(c3.outcomes[slot].drafts[0].steps, 2U);
    EXPECT_EQ(verified_[slot].size(), 3U);
  }
}

TEST_F(DecodingTest, CompletePassScheduleRefusesMultiDrafterDeclaration) {
  auto spec = Mtp(3);
  spec.draft_before_limit = true;
  const auto made = en::DecodingOrchestrator::Make(
      *runner_, *composer_,
      {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec, Block(1)}}, Policy());
  EXPECT_FALSE(made);
}

TEST_F(DecodingTest, SharedWaveDepthCapsMultiSlotWavesAndLeavesLoneWavesAdaptive) {
  auto invalid_depth = Mtp(2);
  invalid_depth.shared_wave_depth = 3;
  EXPECT_FALSE(en::DecodingOrchestrator::Make(
      *runner_, *composer_,
      {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {invalid_depth}}, Policy()));
  auto invalid_block = Block(3);
  invalid_block.shared_wave_depth = 2;
  EXPECT_FALSE(en::DecodingOrchestrator::Make(
      *runner_, *composer_,
      {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {invalid_block}}, Policy()));

  auto spec = Mtp(3);
  spec.shared_wave_depth = 2;
  spec.draft_before_limit = true;
  spec.adaptive = true;
  auto policy = Policy();
  std::vector<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, bool>> observations;
  policy.observe = [&](std::uint32_t slot, std::size_t, std::uint32_t depth, std::uint32_t kept,
                       bool complete) { observations.emplace_back(slot, depth, kept, complete); };
  auto decoding =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}}, std::move(policy));
  const std::array<std::uint32_t, 2> prompts{40, 41};
  Prefill(prompts, &decoding);

  const auto lone = Unit(decoding, {0});
  ASSERT_FALSE(lone.outcomes[0].refusal);
  ASSERT_EQ(lone.outcomes[0].drafts.size(), 1U);
  EXPECT_EQ(lone.outcomes[0].drafts[0].depth, 3U);
  EXPECT_EQ(lone.outcomes[0].drafts[0].steps, 3U);
  EXPECT_EQ(lone.outcomes[0].drafts[0].proposed, 3U);
  EXPECT_EQ(verified_[0].size(), 4U);
  ASSERT_EQ(observations.size(), 1U);
  EXPECT_EQ(observations[0], (std::tuple{0U, 3U, 4U, true}));

  observations.clear();
  const auto shared = Unit(decoding, {0, 1});
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(shared.outcomes[slot].refusal);
    ASSERT_EQ(shared.outcomes[slot].drafts.size(), 1U);
    EXPECT_EQ(shared.outcomes[slot].drafts[0].depth, 2U);
    EXPECT_EQ(shared.outcomes[slot].drafts[0].steps, 2U);
    EXPECT_EQ(shared.outcomes[slot].drafts[0].proposed, 2U);
    EXPECT_EQ(verified_[slot].size(), 3U);
  }
  ASSERT_EQ(observations.size(), 2U);
  EXPECT_EQ(observations[0], (std::tuple{0U, 2U, 3U, true}));
  EXPECT_EQ(observations[1], (std::tuple{1U, 2U, 3U, true}));

  observations.clear();
  const auto shared_tail = Unit(decoding, {0, 1}, 2);
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(shared_tail.outcomes[slot].refusal);
    ASSERT_EQ(shared_tail.outcomes[slot].drafts.size(), 1U);
    EXPECT_EQ(shared_tail.outcomes[slot].drafts[0].depth, 2U);
    EXPECT_EQ(shared_tail.outcomes[slot].drafts[0].steps, 2U);
    EXPECT_EQ(shared_tail.outcomes[slot].drafts[0].proposed, 2U);
    EXPECT_EQ(verified_[slot].size(), 2U);
  }
  ASSERT_EQ(observations.size(), 2U);
  EXPECT_EQ(observations[0], (std::tuple{0U, 2U, 2U, false}));
  EXPECT_EQ(observations[1], (std::tuple{1U, 2U, 2U, false}));
}

class FourSlotDecodingTest : public DecodingTest {
 protected:
  std::uint32_t Slots() const override { return 4; }
};

TEST_F(FourSlotDecodingTest, DraftWaveMaxChunksDraftsWhileVerifyJoins) {
  auto spec = Mtp(2);
  spec.draft_wave_max = 2;
  spec.catch_up = true;
  auto decoding = Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}});
  const std::array<std::uint32_t, 4> prompts{40, 41, 42, 43};
  Prefill(prompts, &decoding);

  // Unit 1: First speculative unit across all 4 slots.
  // 4 active slots > draft_wave_max (2), so drafts partition into two width-2 joined sub-waves.
  // Target verify runs with all 4 slots joined into 1 step (4 segments).
  // 2 width-2 pass 0 drafts + 2 width-2 pass 1 drafts + 1 joined verify = 5 steps total.
  const std::size_t from_first = source_->built().size();
  const auto unit1 = Unit(decoding, {0, 1, 2, 3});
  EXPECT_EQ(unit1.steps, 5U);
  for (std::uint32_t slot = 0; slot < 4; ++slot) {
    ASSERT_FALSE(unit1.outcomes[slot].refusal);
    EXPECT_EQ(unit1.outcomes[slot].kept, 3U);
    EXPECT_EQ(unit1.outcomes[slot].drafts.size(), 1U);
    EXPECT_EQ(unit1.outcomes[slot].drafts[0].steps, 2U);
  }

  std::uint32_t first_draft_steps = 0;
  std::uint32_t first_verify_steps = 0;
  for (std::size_t i = from_first; i < source_->built().size(); ++i) {
    const auto& b = source_->built()[i];
    if (b.measuring) continue;
    if (b.shape.phase == pl::Phase::kDraft && b.shape.stage == kMtp) {
      EXPECT_EQ(b.shape.segments.size(), 2U);
      ++first_draft_steps;
    } else if (b.shape.phase == pl::Phase::kVerify && b.shape.stage == 0) {
      EXPECT_EQ(b.shape.segments.size(), 4U);
      ++first_verify_steps;
    }
  }
  EXPECT_GT(first_draft_steps, 0U);
  EXPECT_GT(first_verify_steps, 0U);

  // Unit 2: The next speculative unit across all 4 slots.
  // The first pass of MTP is a catch-up step that catches up the kept tokens from unit 1
  // (rows = 4) and proposes the first draft token.
  // Because 4 active slots > draft_wave_max (2), catch-up draft steps also partition into
  // width-2 joined sub-waves.
  // 2 width-2 pass 0 catch-up drafts + 2 width-2 pass 1 drafts + 1 joined verify = 5 steps total.
  const std::size_t from_second = source_->built().size();
  const auto unit2 = Unit(decoding, {0, 1, 2, 3});
  EXPECT_EQ(unit2.steps, 5U);
  for (std::uint32_t slot = 0; slot < 4; ++slot) {
    ASSERT_FALSE(unit2.outcomes[slot].refusal);
    EXPECT_EQ(unit2.outcomes[slot].kept, 3U);
    EXPECT_EQ(unit2.outcomes[slot].drafts.size(), 1U);
    EXPECT_EQ(unit2.outcomes[slot].drafts[0].steps, 2U);
  }

  std::uint32_t second_catchup_steps = 0;
  for (std::size_t i = from_second; i < source_->built().size(); ++i) {
    const auto& b = source_->built()[i];
    if (b.measuring) continue;
    if (b.shape.phase == pl::Phase::kDraft && b.shape.stage == kMtp) {
      EXPECT_EQ(b.shape.segments.size(), 2U);
      EXPECT_EQ(b.shape.segments.front().rows, 4U);
      EXPECT_EQ(b.shape.segments.back().rows, 4U);
      ++second_catchup_steps;
    }
  }
  EXPECT_GT(second_catchup_steps, 0U);
}

TEST_F(FourSlotDecodingTest, DraftWaveMaxOneExecutesAloneDraftsWhileVerifyJoins) {
  auto spec = Mtp(2);
  spec.draft_wave_max = 1;
  spec.catch_up = true;
  auto decoding = Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}});
  const std::array<std::uint32_t, 4> prompts{40, 41, 42, 43};
  Prefill(prompts, &decoding);

  const std::size_t from_first = source_->built().size();
  const auto unit1 = Unit(decoding, {0, 1, 2, 3});
  // 4 solo pass 0 drafts + 4 solo pass 1 drafts + 1 joined verify = 9 steps total.
  EXPECT_EQ(unit1.steps, 9U);
  for (std::size_t i = from_first; i < source_->built().size(); ++i) {
    const auto& b = source_->built()[i];
    if (b.measuring) continue;
    if (b.shape.phase == pl::Phase::kDraft && b.shape.stage == kMtp) {
      EXPECT_EQ(b.shape.segments.size(), 1U);
    } else if (b.shape.phase == pl::Phase::kVerify && b.shape.stage == 0) {
      EXPECT_EQ(b.shape.segments.size(), 4U);
    }
  }
}

TEST_F(DecodingTest, DuplicateSlotsRefusedInSingleCertainAndMixedWaves) {
  auto plain = Make({.kind = en::DecodingMode::Kind::kPlain});
  const std::array<std::uint32_t, 2> prompts{10, 12};
  Prefill(prompts, &plain);

  // 1. Plain Single wave with duplicate slot 0: first unit executes, duplicate is refused.
  {
    const std::array<en::DecodeWork, 2> dup_single{
        en::DecodeWork{.slot = 0, .history = history_[0], .left = kAll},
        en::DecodeWork{.slot = 0, .history = history_[0], .left = kAll}};
    const auto report = plain.Step(dup_single);
    EXPECT_EQ(report.steps, 1U);
    ASSERT_EQ(report.outcomes.size(), 2U);
    EXPECT_FALSE(report.outcomes[0].refusal);
    EXPECT_EQ(report.outcomes[0].kept, 1U);
    ASSERT_TRUE(report.outcomes[1].refusal);
    EXPECT_NE(report.outcomes[1].refusal->what.find("no unit of its own"), std::string::npos);
    EXPECT_EQ(slots().positions(0), 11U);
    history_[0].push_back(Truth(11));
  }
  // 2. Certain wave with duplicate slot 0: first unit executes, duplicate is refused.
  {
    const std::array<std::int32_t, 1> certain_toks{Truth(12)};
    const std::array<en::DecodeWork, 2> dup_certain{
        en::DecodeWork{.slot = 0, .history = history_[0], .left = kAll, .certain = certain_toks},
        en::DecodeWork{.slot = 0, .history = history_[0], .left = kAll, .certain = certain_toks}};
    const auto report = plain.Step(dup_certain);
    EXPECT_EQ(report.steps, 1U);
    ASSERT_EQ(report.outcomes.size(), 2U);
    EXPECT_FALSE(report.outcomes[0].refusal);
    EXPECT_EQ(report.outcomes[0].kept, 2U);
    ASSERT_TRUE(report.outcomes[1].refusal);
    EXPECT_NE(report.outcomes[1].refusal->what.find("no unit of its own"), std::string::npos);
    EXPECT_EQ(slots().positions(0), 13U);
    history_[0].push_back(Truth(12));
    history_[0].push_back(Truth(13));
  }
  // 3. Mixed Certain + Single wave with duplicate slot 0 across sub-waves.
  {
    const std::array<std::int32_t, 1> certain_toks{Truth(14)};
    const std::array<en::DecodeWork, 2> dup_mixed{
        en::DecodeWork{.slot = 0, .history = history_[0], .left = kAll, .certain = certain_toks},
        en::DecodeWork{.slot = 0, .history = history_[0], .left = kAll}};
    const auto report = plain.Step(dup_mixed);
    EXPECT_EQ(report.steps, 1U);
    ASSERT_EQ(report.outcomes.size(), 2U);
    EXPECT_FALSE(report.outcomes[0].refusal);
    EXPECT_EQ(report.outcomes[0].kept, 2U);
    ASSERT_TRUE(report.outcomes[1].refusal);
    EXPECT_NE(report.outcomes[1].refusal->what.find("no unit of its own"), std::string::npos);
    EXPECT_EQ(slots().positions(0), 15U);
    history_[0].push_back(Truth(14));
    history_[0].push_back(Truth(15));
  }
  // Slot 0 state remains consistent and usable.
  const auto ok = Unit(plain, {0});
  EXPECT_EQ(ok.steps, 1U);
  EXPECT_FALSE(ok.outcomes[0].refusal);
  EXPECT_EQ(slots().positions(0), 16U);
}

TEST_F(DecodingTest, MixedWaveVerifyRunnerJudgesAndAdvancesAcrossPrefillAndVerify) {
  md::Batching caps = Caps();
  caps.join_prefill = true;
  caps.mixed_causal = true;
  auto composer = en::WaveComposer::For(caps, slots());
  ASSERT_TRUE(composer.has_value());
  auto o = en::DecodingOrchestrator::Make(*runner_, *composer, Cascade(), Policy());
  ASSERT_TRUE(o.has_value());

  const std::array<std::uint32_t, 2> prompts{40, 20};
  Prefill(prompts, &*o);

  const std::vector<en::DecodeWork> work{{.slot = 0, .history = history_[0], .left = kAll}};

  bool runner_invoked = false;
  auto verify_runner = [&](std::span<const en::PendingWork> verify_pending,
                           std::span<const en::SegmentWork> verify_segments,
                           const en::WaveReadback& verify_readback) -> en::WaveReport {
    runner_invoked = true;
    EXPECT_EQ(verify_pending.size(), 1U);
    EXPECT_EQ(verify_pending[0].slot, 0U);
    EXPECT_EQ(verify_pending[0].phase, pl::Phase::kVerify);

    std::vector<en::PendingWork> combined_pending;
    std::vector<en::SegmentWork> combined_segments;
    std::vector<std::span<const std::int32_t>> combined_histories;

    const std::vector<std::int32_t> slot1_tokens{Truth(20), Truth(21), Truth(22)};
    history_[1].insert(history_[1].end(), slot1_tokens.begin(), slot1_tokens.end());
    combined_pending.push_back({
        .slot = 1,
        .stage = 0,
        .phase = pl::Phase::kPrefill,
        .past = 20,
        .rows = 3,
        .outputs = 1,
        .want_head = true,
    });
    combined_segments.push_back({
        .tokens = slot1_tokens,
        .history = history_[1],
    });
    combined_histories.push_back(history_[1]);

    combined_pending.push_back(verify_pending[0]);
    combined_segments.push_back(verify_segments[0]);
    combined_histories.push_back(verify_segments[0].history);

    en::WaveReadback combined_readback;
    if (verify_readback.want && verify_readback.take) {
      combined_readback.want =
          [verify_readback](std::size_t j, std::span<const std::int32_t> tokens,
                            std::span<const std::byte> outputs) -> std::optional<std::uint32_t> {
        if (j == 1) return verify_readback.want(0, tokens, outputs);
        return std::nullopt;
      };
      combined_readback.take = [verify_readback](
                                   std::size_t j, std::uint32_t row,
                                   std::expected<std::span<const std::byte>, std::string> logits) {
        if (j == 1) verify_readback.take(0, row, std::move(logits));
      };
    }

    auto wave = en::RunPromptWave(*runner_, *composer, combined_pending, combined_segments,
                                  combined_histories, {}, combined_readback);
    EXPECT_EQ(wave.steps, 1U);
    EXPECT_EQ(wave.outcomes.size(), 2U);
    EXPECT_FALSE(wave.outcomes[0].refusal)
        << (wave.outcomes[0].refusal ? wave.outcomes[0].refusal->what : "");
    EXPECT_FALSE(wave.outcomes[1].refusal)
        << (wave.outcomes[1].refusal ? wave.outcomes[1].refusal->what : "");

    EXPECT_EQ(slots().positions(1), 23U);
    EXPECT_EQ(slots().positions(0), 40U);

    en::WaveReport verify_report;
    verify_report.steps = wave.steps;
    verify_report.recomposed = wave.recomposed;
    verify_report.outcomes.push_back(wave.outcomes[1]);
    return verify_report;
  };

  const auto report = o->Step(work, verify_runner);
  EXPECT_TRUE(runner_invoked);
  EXPECT_EQ(report.steps, 4U);
  ASSERT_EQ(report.outcomes.size(), 1U);
  EXPECT_FALSE(report.outcomes[0].refusal)
      << (report.outcomes[0].refusal ? report.outcomes[0].refusal->what : "");
  EXPECT_GT(report.outcomes[0].kept, 1U);

  EXPECT_EQ(slots().positions(0), 40U + report.outcomes[0].kept);
  EXPECT_EQ(slots().positions(1), 23U);
}

TEST_F(FourSlotDecodingTest, ExactVerifyBatchesConcurrentOwnersAndRespects32RowCap) {
  auto decoding = Make(
      {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {Mtp(3)}, .row_invariant = true});
  const std::array<std::uint32_t, 4> prompts{40, 41, 42, 43};
  Prefill(prompts, &decoding);

  const std::size_t from = source_->built().size();
  const auto unit = Unit(decoding, {0, 1, 2, 3});
  // 3 joined draft passes + 1 joined row-invariant verify step = 4 steps total.
  EXPECT_EQ(unit.steps, 4U);
  for (std::uint32_t slot = 0; slot < 4; ++slot) {
    ASSERT_FALSE(unit.outcomes[slot].refusal) << unit.outcomes[slot].refusal->what;
    EXPECT_EQ(unit.outcomes[slot].kept, 4U);
  }
  std::uint32_t verify_steps = 0;
  for (std::size_t i = from; i < source_->built().size(); ++i) {
    const auto& b = source_->built()[i];
    if (b.measuring) continue;
    if (b.shape.phase == pl::Phase::kVerify && b.shape.stage == 0) {
      ++verify_steps;
      EXPECT_TRUE(b.shape.row_invariant);
      EXPECT_EQ(b.shape.read_align, 256U);
      ASSERT_EQ(b.shape.segments.size(), 4U);
      EXPECT_EQ(b.shape.rows(), 16U);
      EXPECT_EQ(b.shape.segments[0].read_cells, 256U);
      EXPECT_EQ(b.shape.segments[2].read_cells, 256U);
    }
  }
  EXPECT_EQ(verify_steps, 1U);

  // Multi-owner 1-row exact verify (left == 1) still marks row_invariant = true
  // so peers batch safely under D-092 instead of joining as non-row-invariant.
  const std::size_t from_one = source_->built().size();
  const auto one_left = Unit(decoding, {0, 1, 2, 3}, /*left=*/1);
  EXPECT_EQ(one_left.steps, 1U);
  for (std::uint32_t slot = 0; slot < 4; ++slot) {
    ASSERT_FALSE(one_left.outcomes[slot].refusal) << one_left.outcomes[slot].refusal->what;
    EXPECT_EQ(one_left.outcomes[slot].kept, 1U);
  }
  std::uint32_t one_row_verify_steps = 0;
  for (std::size_t i = from_one; i < source_->built().size(); ++i) {
    const auto& b = source_->built()[i];
    if (b.measuring) continue;
    if (b.shape.phase == pl::Phase::kVerify && b.shape.stage == 0) {
      ++one_row_verify_steps;
      EXPECT_TRUE(b.shape.row_invariant);
      EXPECT_EQ(b.shape.segments.size(), 4U);
      EXPECT_EQ(b.shape.rows(), 4U);
    }
  }
  EXPECT_EQ(one_row_verify_steps, 1U);

  // WaveComposer naturally splits row-invariant waves that exceed 32 total rows.
  md::Batching wide_caps = Caps();
  wide_caps.max_segments = 8;
  wide_caps.max_step_rows = 4096;
  auto wide_composer = en::WaveComposer::Make(wide_caps, kContext, 256);
  ASSERT_TRUE(wide_composer.has_value());
  std::vector<en::PendingWork> forty_rows;
  for (std::uint32_t slot = 0; slot < 5; ++slot) {
    forty_rows.push_back({.slot = slot,
                          .stage = 0,
                          .phase = pl::Phase::kVerify,
                          .past = 40,
                          .rows = 8,
                          .outputs = 8,
                          .row_invariant = true});
  }
  const auto split = wide_composer->Compose(forty_rows);
  ASSERT_EQ(split.steps.size(), 2U);
  EXPECT_EQ(split.steps[0].shape.segments.size(), 4U);
  EXPECT_EQ(split.steps[0].shape.rows(), 32U);
  EXPECT_EQ(split.steps[1].shape.segments.size(), 1U);
  EXPECT_EQ(split.steps[1].shape.rows(), 8U);
}

namespace {

struct ProposalMetaRecord {
  std::int32_t token = 0;
  std::uint64_t position = 0;
  bool operator==(const ProposalMetaRecord&) const = default;
};

struct ChainedHarness {
  en::PagedNode node;
  std::unique_ptr<en::ModelRunner> runner;
  ts::FakeStepSource* source = nullptr;
  std::optional<en::WaveComposer> composer;
  std::array<std::vector<std::int32_t>, kMaxSlots> history{};
  std::array<std::vector<ProposalMetaRecord>, kMaxSlots> proposal_meta{};
  std::array<std::uint32_t, kMaxSlots> accept{kAll, kAll, kAll, kAll};
  std::uint32_t vocab = 2048;

  explicit ChainedHarness()
      : node(en::NodeSettings{.compute_streams = 1,
                              .slots = 2,
                              .copy_lane = true,
                              .slot_bytes = kExtent,
                              .direct_steps = true}) {}

  ~ChainedHarness() {
    if (runner != nullptr) {
      if (node.InRequest(0)) EXPECT_TRUE(node.EndRequest(0));
      std::array<en::PagedModel*, 1> models = {runner.get()};
      EXPECT_TRUE(node.TearDown(models));
    }
  }

  void Init(std::uint32_t num_slots, bool joined_inputs, std::uint64_t extra_budget_extents = 64,
            std::uint32_t verify_rows = kVerifyRows) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
    ASSERT_NE(scratch, nullptr);
    std::filesystem::create_directories(scratch);
    ASSERT_TRUE(node.Open());
    const std::uint64_t fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    const auto stages = StageStates(md::Rollback::kTruncate, /*fixed=*/false);
    ts::FakeSourceOptions o;
    for (const auto& s : stages) o.layouts.push_back(s.layout);
    o.logits = vocab;
    o.features = true;
    o.joined_inputs = joined_inputs;
    auto src = std::make_unique<ts::FakeStepSource>(std::move(o));
    source = src.get();

    en::RunnerConfig config;
    config.slots = {.model = "FakeChained",
                    .slots = num_slots,
                    .stages = stages,
                    .spec = {},
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = scratch,
                    .invalidate = {},
                    .drop_plans = {}};
    const auto wide = [num_slots](std::uint16_t stage, pl::Phase phase, std::uint32_t rows,
                                  std::uint32_t align, bool greedy) {
      std::vector<pl::Segment> segments;
      for (std::uint8_t s = 0; s < num_slots; ++s) {
        auto seg = Seg(s, kContext - rows, rows, align);
        seg.greedy = greedy;
        seg.outputs = greedy && phase == pl::Phase::kDraft ? 1U : rows;
        segments.push_back(seg);
      }
      return Shape(stage, phase, std::move(segments), align);
    };
    config.setup_shapes = {wide(0, pl::Phase::kPrefill, kChunk, 256, false),
                           wide(0, pl::Phase::kVerify, verify_rows, 256, true),
                           wide(kMtp, pl::Phase::kDraft, kChunk, 512, true),
                           wide(kAssistant, pl::Phase::kDraft, kChunk, 256, true)};
    config.launch = [](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return std::make_unique<kn::RecordingLaunch>();
    };
    config.max_verify_rows = verify_rows;

    auto created = en::ModelRunner::Create(node, std::move(config), std::move(src), 0, 0);
    ASSERT_TRUE(created.has_value()) << created.error();
    runner = std::move(*created);
    ASSERT_TRUE(runner->Setup());
    ASSERT_TRUE(
        node.MapWorkspace(runner->activations_needed(), std::max(runner->pool_needed(), kExtent)));
    ASSERT_TRUE(node.Start(Bytes(fixed + (extra_budget_extents * kExtent))));
    ASSERT_TRUE(runner->Register());
    node.Run();
    ASSERT_TRUE(runner->Bind());
    std::vector<std::uint32_t> selected;
    for (std::uint32_t s = 0; s < num_slots; ++s) selected.push_back(s);
    ASSERT_TRUE(runner->slots().SelectSlots(selected));
    ASSERT_TRUE(node.BeginRequest(0, runner->slots().execution(), "chained test"));
    auto comp = en::WaveComposer::For(Caps(num_slots), runner->slots());
    ASSERT_TRUE(comp.has_value()) << comp.error();
    composer.emplace(std::move(*comp));
  }

  en::DecodingPolicy Policy(bool confidence_early_stop = false) {
    en::DecodingPolicy p;
    p.confidence_early_stop = confidence_early_stop;
    p.propose =
        [this](std::uint32_t slot, std::size_t, std::span<const std::byte> out, std::uint32_t want,
               std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
      if (want == 0 || out.size() < std::size_t{want} * sizeof(std::int32_t)) {
        return std::unexpected("short device tokens");
      }
      std::vector<std::int32_t> tokens(want);
      std::memcpy(tokens.data(), out.data(), tokens.size() * sizeof(std::int32_t));
      const std::uint64_t base_pos = std::uint64_t{runner->slots().positions(slot)} + 1;
      auto& meta = proposal_meta[slot];
      for (const std::int32_t tok : tokens) {
        meta.push_back({.token = tok, .position = base_pos + meta.size()});
      }
      return tokens;
    };
    p.judge = [this](std::uint32_t slot, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte> out) -> std::expected<en::Verdict, std::string> {
      const std::size_t rows = verified.size();
      std::vector<std::int32_t> target_tokens(rows);
      if (out.size() == rows * sizeof(std::int32_t)) {
        std::memcpy(target_tokens.data(), out.data(), rows * sizeof(std::int32_t));
      } else {
        // Sampled verify returns SampleRecord words (first word is token).
        const std::size_t stride = out.size() / rows;
        for (std::size_t r = 0; r < rows; ++r) {
          std::memcpy(&target_tokens[r], out.data() + (r * stride), sizeof(std::int32_t));
        }
      }
      const std::uint32_t cap = std::min<std::uint32_t>(
          accept[slot], static_cast<std::uint32_t>(rows > 0 ? rows - 1 : 0));
      std::uint32_t keep = 1;
      for (std::uint32_t r = 0; r < cap; ++r) {
        ++keep;
      }
      en::Verdict v;
      v.keep = keep;
      v.tokens.assign(target_tokens.begin(), target_tokens.begin() + keep);
      return v;
    };
    return p;
  }

  void Prefill(std::span<const std::uint32_t> lengths, en::DecodingOrchestrator& dec,
               bool catch_up = true) {
    for (std::uint32_t s = 0; s < lengths.size(); ++s) {
      history[s].clear();
      for (std::uint32_t q = 0; q <= lengths[s]; ++q) {
        history[s].push_back(static_cast<std::int32_t>((q * 13 + s * 7 + 5) % (vocab - 1)));
      }
      std::vector<en::PendingWork> pending{{.slot = s,
                                            .stage = 0,
                                            .phase = pl::Phase::kPrefill,
                                            .past = 0,
                                            .rows = lengths[s],
                                            .outputs = 1,
                                            .want_head = true,
                                            .greedy = true}};
      std::vector<en::SegmentWork> segs{
          {.tokens = std::span(history[s]).first(lengths[s]), .history = history[s]}};
      auto wave = en::RunWave(*runner, *composer, pending, segs, /*advance=*/true);
      ASSERT_FALSE(wave.outcomes[0].refusal) << wave.outcomes[0].refusal->what;
      const en::PromptCatchUp cu{.slot = s, .first = 0, .history = history[s], .restart = true};
      if (catch_up) {
        ASSERT_TRUE(dec.CatchUpPrompt(std::span(&cu, 1)));
      } else {
        EXPECT_EQ(dec.CatchUpPrompt(std::span(&cu, 1)), 0U);
      }
    }
  }

  en::DecodeReport StepSlots(en::DecodingOrchestrator& dec,
                             std::initializer_list<std::uint32_t> slot_ids, bool greedy = true,
                             std::span<const std::int32_t> sample = {}) {
    std::vector<en::DecodeWork> work;
    for (const std::uint32_t s : slot_ids) {
      proposal_meta[s].clear();
      work.push_back(
          {.slot = s, .history = history[s], .left = kAll, .greedy = greedy, .sample = sample});
    }
    auto rep = dec.Step(work);
    for (std::size_t i = 0; i < work.size(); ++i) {
      if (!rep.outcomes[i].refusal) {
        const auto s = work[i].slot;
        history[s].insert(history[s].end(), rep.outcomes[i].tokens.begin(),
                          rep.outcomes[i].tokens.end());
      }
    }
    return rep;
  }
};

}  // namespace

TEST(ChainedGreedyDraftTest, BitIdenticalWithUnchainedAcrossC1C2C4AndRollback) {
  for (const bool joined_inputs : {true, false}) {
    for (const std::uint32_t width : {1U, 2U, 4U}) {
      ChainedHarness chained;
      ChainedHarness unchained;
      chained.Init(width, joined_inputs);
      unchained.Init(width, joined_inputs);

      en::DrafterSpec spec = Mtp(3);
      spec.features = true;
      spec.device_tokens = true;

      en::DrafterSpec unchained_spec = spec;
      unchained_spec.features_dynamic = true;

      auto dec_c = en::DecodingOrchestrator::Make(
          *chained.runner, *chained.composer,
          {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}}, chained.Policy());
      auto dec_u = en::DecodingOrchestrator::Make(
          *unchained.runner, *unchained.composer,
          {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {unchained_spec}},
          unchained.Policy());
      ASSERT_TRUE(dec_c.has_value()) << dec_c.error();
      ASSERT_TRUE(dec_u.has_value()) << dec_u.error();

      std::vector<std::uint32_t> prompt_lens;
      for (std::uint32_t s = 0; s < width; ++s) prompt_lens.push_back(20 + (s * 5));
      chained.Prefill(prompt_lens, *dec_c);
      unchained.Prefill(prompt_lens, *dec_u);

      // Run 4 units covering: (0) full accept (cold), (1) partial accept (capture),
      // (2) full rejection / rollback (replay), (3) full accept after catch-up (replay).
      const std::array<std::array<std::uint32_t, 4>, 4> accept_schedule{{
          {3, 3, 3, 3},
          {1, 2, 0, 3},
          {0, 0, 0, 0},
          {3, 1, 2, 0},
      }};
      for (std::size_t round = 0; round < accept_schedule.size(); ++round) {
        for (std::uint32_t s = 0; s < width; ++s) {
          chained.accept[s] = accept_schedule[round][s];
          unchained.accept[s] = accept_schedule[round][s];
        }
        (void)chained.node.TakeTimes(0);
        (void)unchained.node.TakeTimes(0);

        std::vector<en::DecodeWork> work_c, work_u;
        for (std::uint32_t s = 0; s < width; ++s) {
          chained.proposal_meta[s].clear();
          unchained.proposal_meta[s].clear();
          work_c.push_back(
              {.slot = s, .history = chained.history[s], .left = kAll, .greedy = true});
          work_u.push_back(
              {.slot = s, .history = unchained.history[s], .left = kAll, .greedy = true});
        }
        const auto rep_c = dec_c->Step(work_c);
        const auto rep_u = dec_u->Step(work_u);

        const std::uint64_t jobs_c_delta = chained.node.TakeTimes(0).steps;
        const std::uint64_t jobs_u_delta = unchained.node.TakeTimes(0).steps;
        // Chained draft: 1 job for all 3 draft passes + 1 verify job = 2 device jobs
        // (+ 1 headless 4-row drain job when the prior round accepted all 4 rows,
        // leaving backlog == 5 > 4, plus one headless excess drain per distinct
        // backlog above min_b when width >= 2 and backlogs are heterogeneous).
        // Unchained draft: 3 separate draft jobs + 1 verify job = 4 device jobs (+ drain).
        bool prev_kept_all = false;
        std::uint64_t expected_excess = 0U;
        if (round > 0) {
          std::uint32_t min_b = UINT32_MAX;
          std::array<std::uint32_t, 4> backlogs{};
          for (std::uint32_t s = 0; s < width; ++s) {
            prev_kept_all = prev_kept_all || accept_schedule[round - 1][s] >= 3U;
            const std::uint32_t kept = 1U + accept_schedule[round - 1][s];
            // A prior kept == 4 (backlog 5 > 4) drains 4 rows first, leaving backlog 1.
            backlogs[s] = kept > 4U ? kept - 4U : kept;
            min_b = std::min(min_b, backlogs[s]);
          }
          if (width >= 2U) {
            std::vector<std::uint32_t> excesses;
            for (std::uint32_t s = 0; s < width; ++s) {
              if (backlogs[s] > min_b) excesses.push_back(backlogs[s] - min_b);
            }
            std::ranges::sort(excesses);
            excesses.erase(std::unique(excesses.begin(), excesses.end()), excesses.end());
            expected_excess = excesses.size();
          }
        }
        const std::uint64_t expected_drain = (prev_kept_all ? 1U : 0U) + expected_excess;
        EXPECT_EQ(jobs_c_delta, 2U + expected_drain) << "width=" << width << " round=" << round;
        EXPECT_EQ(jobs_u_delta, 4U + expected_drain) << "width=" << width << " round=" << round;
        EXPECT_EQ(rep_c.steps, rep_u.steps);
        EXPECT_EQ(chained.runner->chained_drafts(), round + 1);
        EXPECT_EQ(unchained.runner->chained_drafts(), 0U);

        for (std::uint32_t s = 0; s < width; ++s) {
          ASSERT_FALSE(rep_c.outcomes[s].refusal) << rep_c.outcomes[s].refusal->what;
          ASSERT_FALSE(rep_u.outcomes[s].refusal) << rep_u.outcomes[s].refusal->what;
          EXPECT_EQ(rep_c.outcomes[s].proposed, rep_u.outcomes[s].proposed)
              << "width=" << width << " round=" << round << " slot=" << s;
          EXPECT_EQ(rep_c.outcomes[s].tokens, rep_u.outcomes[s].tokens)
              << "width=" << width << " round=" << round << " slot=" << s;
          EXPECT_EQ(rep_c.outcomes[s].kept, rep_u.outcomes[s].kept)
              << "width=" << width << " round=" << round << " slot=" << s;
          EXPECT_EQ(chained.runner->slots().positions(s), unchained.runner->slots().positions(s))
              << "width=" << width << " round=" << round << " slot=" << s;
          EXPECT_EQ(chained.proposal_meta[s], unchained.proposal_meta[s])
              << "width=" << width << " round=" << round << " slot=" << s;
          ASSERT_EQ(rep_c.outcomes[s].drafts.size(), 1U);
          ASSERT_EQ(rep_u.outcomes[s].drafts.size(), 1U);
          EXPECT_EQ(rep_c.outcomes[s].drafts[0].steps, rep_u.outcomes[s].drafts[0].steps);
          EXPECT_EQ(rep_c.outcomes[s].drafts[0].proposed, rep_u.outcomes[s].drafts[0].proposed);
          chained.history[s].insert(chained.history[s].end(), rep_c.outcomes[s].tokens.begin(),
                                    rep_c.outcomes[s].tokens.end());
          unchained.history[s].insert(unchained.history[s].end(), rep_u.outcomes[s].tokens.begin(),
                                      rep_u.outcomes[s].tokens.end());
        }
      }
      // Steady-state rounds must have captured and replayed body-only draft graphs (D-090).
      EXPECT_GT(chained.runner->graph_stats().replayed, 0U);
    }
  }
}

TEST(ChainedGreedyDraftTest, DecouplesHeterogeneousC4CatchUpIntoUniformPass0Shapes) {
  ChainedHarness h;
  ChainedHarness ref;
  h.Init(4U, /*joined_inputs=*/true);
  ref.Init(4U, /*joined_inputs=*/true);

  en::DrafterSpec spec = Mtp(3);
  spec.features = true;
  spec.device_tokens = true;
  en::DrafterSpec ref_spec = spec;
  ref_spec.features_dynamic = true;

  auto dec = en::DecodingOrchestrator::Make(
      *h.runner, *h.composer, {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}},
      h.Policy());
  auto dec_ref = en::DecodingOrchestrator::Make(
      *ref.runner, *ref.composer,
      {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {ref_spec}}, ref.Policy());
  ASSERT_TRUE(dec.has_value()) << dec.error();
  ASSERT_TRUE(dec_ref.has_value()) << dec_ref.error();

  const std::array<std::uint32_t, 4> lens{20U, 24U, 28U, 32U};
  h.Prefill(lens, *dec);
  ref.Prefill(lens, *dec_ref);

  const auto check_uniform_draft_builds = [&]() {
    for (const auto& b : h.source->built()) {
      if (b.shape.stage != kMtp || b.shape.phase != pl::Phase::kDraft) continue;
      ASSERT_FALSE(b.shape.segments.empty());
      const std::uint32_t r0 = b.shape.segments.front().rows;
      for (const auto& seg : b.shape.segments) {
        EXPECT_EQ(seg.rows, r0) << "non-uniform kDraft shape emitted with want_head="
                                << seg.want_head;
      }
    }
  };

  struct Round {
    std::array<std::uint32_t, 4> accept;
    std::uint64_t expected_drain;
  };
  // Round 0 sees uniform backlog 1 (after Prefill catch_up=true) -> 0 drain.
  //   accept={0,0,0,0} -> kept={1,1,1,1} -> next backlog={2,2,2,2}.
  // Round 1 sees uniform backlog 2 -> 0 drain.
  //   accept={2,2,2,2} -> kept={3,3,3,3} -> next backlog={4,4,4,4}.
  // Round 2 sees uniform backlog 4 -> 0 drain.
  //   accept={2,2,0,0} -> kept={3,3,1,1} -> next backlog={4,4,2,2}.
  // Round 3 sees heterogeneous backlog {4,4,2,2} -> 1 batched drain (w=2, r=2),
  //   uniform pass 0=[2,2,2,2]. accept={0,3,1,2} -> kept={1,4,2,3} -> next backlog={2,5,3,4}.
  // Round 4 sees heterogeneous backlog {2,5,3,4} -> >4 loop drains slot 1 by 4
  //   (leaving {2,1,3,4}), then 3 excess drains (r=3, r=2, r=1) -> 4 drains total,
  //   uniform pass 0=[1,1,1,1].
  const std::array<Round, 5> rounds{{
      {.accept = {0, 0, 0, 0}, .expected_drain = 0U},
      {.accept = {2, 2, 2, 2}, .expected_drain = 0U},
      {.accept = {2, 2, 0, 0}, .expected_drain = 0U},
      {.accept = {0, 3, 1, 2}, .expected_drain = 1U},
      {.accept = {0, 0, 0, 0}, .expected_drain = 4U},
  }};
  for (std::size_t round = 0; round < rounds.size(); ++round) {
    for (std::uint32_t s = 0; s < 4U; ++s) {
      h.accept[s] = rounds[round].accept[s];
      ref.accept[s] = rounds[round].accept[s];
    }
    (void)h.node.TakeTimes(0);
    const auto rep = h.StepSlots(*dec, {0, 1, 2, 3}, /*greedy=*/true);
    const auto rep_ref = ref.StepSlots(*dec_ref, {0, 1, 2, 3}, /*greedy=*/true);
    const std::uint64_t jobs = h.node.TakeTimes(0).steps;
    EXPECT_EQ(jobs, 2U + rounds[round].expected_drain) << "round=" << round;
    EXPECT_EQ(h.runner->chained_drafts(), round + 1U);
    for (std::uint32_t s = 0; s < 4U; ++s) {
      ASSERT_FALSE(rep.outcomes[s].refusal) << rep.outcomes[s].refusal->what;
      ASSERT_FALSE(rep_ref.outcomes[s].refusal) << rep_ref.outcomes[s].refusal->what;
      EXPECT_EQ(rep.outcomes[s].proposed, rep_ref.outcomes[s].proposed)
          << "round=" << round << " slot=" << s;
      EXPECT_EQ(rep.outcomes[s].tokens, rep_ref.outcomes[s].tokens)
          << "round=" << round << " slot=" << s;
      EXPECT_EQ(rep.outcomes[s].kept, rep_ref.outcomes[s].kept)
          << "round=" << round << " slot=" << s;
      EXPECT_EQ(h.runner->slots().positions(s), ref.runner->slots().positions(s))
          << "round=" << round << " slot=" << s;
      EXPECT_EQ(h.proposal_meta[s], ref.proposal_meta[s]) << "round=" << round << " slot=" << s;
    }
    check_uniform_draft_builds();
  }
}

TEST(ChainedGreedyDraftTest, DraftWaveMaxChunksJoinedChainedSubWaves) {
  for (const std::uint32_t width : {4U, 3U}) {
    ChainedHarness chunked;
    ChainedHarness solo;
    chunked.Init(width, /*joined_inputs=*/true);
    solo.Init(width, /*joined_inputs=*/true);

    en::DrafterSpec chunked_spec = Mtp(3);
    chunked_spec.features = true;
    chunked_spec.device_tokens = true;
    chunked_spec.draft_wave_max = 2;

    en::DrafterSpec solo_spec = chunked_spec;
    solo_spec.draft_wave_max = 1;

    auto dec_chunked = en::DecodingOrchestrator::Make(
        *chunked.runner, *chunked.composer,
        {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {chunked_spec}},
        chunked.Policy());
    auto dec_solo = en::DecodingOrchestrator::Make(
        *solo.runner, *solo.composer,
        {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {solo_spec}}, solo.Policy());
    ASSERT_TRUE(dec_chunked.has_value()) << dec_chunked.error();
    ASSERT_TRUE(dec_solo.has_value()) << dec_solo.error();

    std::vector<std::uint32_t> prompt_lens;
    for (std::uint32_t s = 0; s < width; ++s) prompt_lens.push_back(20 + (s * 5));
    chunked.Prefill(prompt_lens, *dec_chunked);
    solo.Prefill(prompt_lens, *dec_solo);

    const std::array<std::array<std::uint32_t, 4>, 4> accept_schedule{{
        {3, 3, 3, 3},
        {1, 2, 0, 3},
        {0, 0, 0, 0},
        {3, 1, 2, 0},
    }};
    const std::size_t from_built = chunked.source->built().size();
    for (std::size_t round = 0; round < accept_schedule.size(); ++round) {
      for (std::uint32_t s = 0; s < width; ++s) {
        chunked.accept[s] = accept_schedule[round][s];
        solo.accept[s] = accept_schedule[round][s];
      }
      (void)chunked.node.TakeTimes(0);
      (void)solo.node.TakeTimes(0);

      std::vector<en::DecodeWork> work_chunked, work_solo;
      for (std::uint32_t s = 0; s < width; ++s) {
        chunked.proposal_meta[s].clear();
        solo.proposal_meta[s].clear();
        work_chunked.push_back(
            {.slot = s, .history = chunked.history[s], .left = kAll, .greedy = true});
        work_solo.push_back({.slot = s, .history = solo.history[s], .left = kAll, .greedy = true});
      }
      const auto rep_chunked = dec_chunked->Step(work_chunked);
      const auto rep_solo = dec_solo->Step(work_solo);

      // Both width=4 ([0,1]+[2,3]) and width=3 ([0,1]+[2]) execute 2 chained draft sub-waves
      // + 1 joined verify = 3 device jobs per wave (+ 2 headless 4-row drain sub-waves when
      // backlog == 5 > 4, plus excess headless drains for heterogeneous backlogs).
      // Solo (draft_wave_max=1) skips excess drains and executes `width` chained 1-owner drafts
      // + 1 joined verify (+ `width` headless drain sub-waves when backlog > 4).
      std::uint64_t drain_slots = 0U;
      std::uint64_t chunked_excess = 0U;
      if (round > 0) {
        std::uint32_t min_b = UINT32_MAX;
        std::array<std::uint32_t, 4> backlogs{};
        for (std::uint32_t s = 0; s < width; ++s) {
          if (accept_schedule[round - 1][s] >= 3U) ++drain_slots;
          const std::uint32_t kept = 1U + accept_schedule[round - 1][s];
          backlogs[s] = kept > 4U ? kept - 4U : kept;
          min_b = std::min(min_b, backlogs[s]);
        }
        std::vector<std::uint32_t> excesses;
        for (std::uint32_t s = 0; s < width; ++s) {
          if (backlogs[s] > min_b) excesses.push_back(backlogs[s] - min_b);
        }
        std::ranges::sort(excesses);
        excesses.erase(std::unique(excesses.begin(), excesses.end()), excesses.end());
        for (const std::uint32_t ex : excesses) {
          std::uint64_t cnt = 0U;
          for (std::uint32_t s = 0; s < width; ++s) {
            if (backlogs[s] - min_b == ex) ++cnt;
          }
          chunked_excess += (cnt + 1U) / 2U;
        }
      }
      const std::uint64_t chunked_drain = ((drain_slots + 1U) / 2U) + chunked_excess;
      const std::uint64_t solo_drain = drain_slots;
      EXPECT_EQ(chunked.node.TakeTimes(0).steps, 3U + chunked_drain)
          << "width=" << width << " round=" << round;
      EXPECT_EQ(solo.node.TakeTimes(0).steps, width + 1U + solo_drain)
          << "width=" << width << " round=" << round;
      EXPECT_EQ(chunked.runner->chained_drafts(), (round + 1) * 2U);
      EXPECT_EQ(solo.runner->chained_drafts(), (round + 1) * std::uint64_t{width});

      for (std::uint32_t s = 0; s < width; ++s) {
        ASSERT_FALSE(rep_chunked.outcomes[s].refusal) << rep_chunked.outcomes[s].refusal->what;
        ASSERT_FALSE(rep_solo.outcomes[s].refusal) << rep_solo.outcomes[s].refusal->what;
        EXPECT_EQ(rep_chunked.outcomes[s].proposed, rep_solo.outcomes[s].proposed)
            << "width=" << width << " round=" << round << " slot=" << s;
        EXPECT_EQ(rep_chunked.outcomes[s].tokens, rep_solo.outcomes[s].tokens)
            << "width=" << width << " round=" << round << " slot=" << s;
        EXPECT_EQ(rep_chunked.outcomes[s].kept, rep_solo.outcomes[s].kept)
            << "width=" << width << " round=" << round << " slot=" << s;
        EXPECT_EQ(chunked.runner->slots().positions(s), solo.runner->slots().positions(s))
            << "width=" << width << " round=" << round << " slot=" << s;
        EXPECT_EQ(chunked.proposal_meta[s], solo.proposal_meta[s])
            << "width=" << width << " round=" << round << " slot=" << s;
        chunked.history[s].insert(chunked.history[s].end(), rep_chunked.outcomes[s].tokens.begin(),
                                  rep_chunked.outcomes[s].tokens.end());
        solo.history[s].insert(solo.history[s].end(), rep_solo.outcomes[s].tokens.begin(),
                               rep_solo.outcomes[s].tokens.end());
      }
    }

    // Verify every built draft plan in chunked mode had width <= 2, with width=2 present
    // (and width=1 present only for width=3).
    std::uint32_t draft_w1 = 0;
    std::uint32_t draft_w2 = 0;
    std::uint32_t verify_full = 0;
    for (std::size_t i = from_built; i < chunked.source->built().size(); ++i) {
      const auto& b = chunked.source->built()[i];
      if (b.measuring) continue;
      if (b.shape.phase == pl::Phase::kDraft && b.shape.stage == kMtp) {
        EXPECT_LE(b.shape.segments.size(), 2U);
        if (std::ranges::any_of(b.shape.segments,
                                [](const pl::Segment& s) { return s.want_head; })) {
          if (b.shape.segments.size() == 1U) ++draft_w1;
          if (b.shape.segments.size() == 2U) ++draft_w2;
        }
      } else if (b.shape.phase == pl::Phase::kVerify && b.shape.stage == 0) {
        EXPECT_EQ(b.shape.segments.size(), width);
        ++verify_full;
      }
    }
    EXPECT_GT(draft_w2, 0U) << "width=" << width;
    if (width == 4U) {
      EXPECT_EQ(draft_w1, 0U);
    } else {
      EXPECT_GT(draft_w1, 0U);
    }
    EXPECT_GT(verify_full, 0U);
  }
}

// The draft head rows' readback belongs to its runner (M6 P4c): another
// model's speculative wave, run on the same thread from a step hook inside
// this runner's wave, enables and ends its own readback without ending or
// clobbering this one's.
TEST(ChainedGreedyDraftTest, DraftLogitsReadbackIsEachRunnersOwn) {
  ChainedHarness first;
  first.Init(1, /*joined_inputs=*/true);
  ChainedHarness second;
  second.Init(1, /*joined_inputs=*/true);
  en::SetDraftLogitsReadback(first.runner.get(), true);
  en::SetDraftLogitsReadback(second.runner.get(), true);
  EXPECT_TRUE(en::DraftLogitsReadbackEnabled(*first.runner));
  EXPECT_TRUE(en::DraftLogitsReadbackEnabled(*second.runner));
  en::SetDraftLogitsReadback(second.runner.get(), false);
  EXPECT_TRUE(en::DraftLogitsReadbackEnabled(*first.runner));
  EXPECT_FALSE(en::DraftLogitsReadbackEnabled(*second.runner));
  std::vector<float> rows;
  EXPECT_FALSE(en::TakeDraftLogitsReadback(*second.runner, 0, rows));
  en::SetDraftLogitsReadback(first.runner.get(), false);
  EXPECT_FALSE(en::DraftLogitsReadbackEnabled(*first.runner));
}

TEST(ChainedGreedyDraftTest, FallbackGuardsCleanlyUseUnchainedLoop) {
  // 1. Sampled work (!sample.empty() or !greedy) and DraftLogitsReadbackEnabled.
  {
    ChainedHarness h;
    h.Init(1, /*joined_inputs=*/true);
    en::DrafterSpec spec = Mtp(3);
    spec.features = true;
    spec.device_tokens = true;
    auto dec = en::DecodingOrchestrator::Make(
        *h.runner, *h.composer, {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}},
        h.Policy());
    ASSERT_TRUE(dec.has_value());
    const std::array<std::uint32_t, 1> lens{20};
    h.Prefill(lens, *dec);

    // Non-greedy work falls back cleanly.
    const auto r1 = h.StepSlots(*dec, {0}, /*greedy=*/false);
    ASSERT_FALSE(r1.outcomes[0].refusal) << r1.outcomes[0].refusal->what;
    EXPECT_EQ(h.runner->chained_drafts(), 0U);
    EXPECT_EQ(r1.outcomes[0].proposed.size(), 3U);

    // Sampled work (!sample.empty()) falls back cleanly.
    const auto sample_row = llmp::execution::PackSampleRow(
        {.temperature = 0.8F}, llmp::execution::SamplingKey{.seed = 42, .position = 1});
    const auto r2 = h.StepSlots(*dec, {0}, /*greedy=*/true, sample_row);
    ASSERT_FALSE(r2.outcomes[0].refusal) << r2.outcomes[0].refusal->what;
    EXPECT_EQ(h.runner->chained_drafts(), 0U);
    EXPECT_EQ(r2.outcomes[0].proposed.size(), 3U);

    // DraftLogitsReadbackEnabled falls back cleanly.
    en::SetDraftLogitsReadback(h.runner.get(), true);
    const auto r3 = h.StepSlots(*dec, {0}, /*greedy=*/true);
    en::SetDraftLogitsReadback(h.runner.get(), false);
    ASSERT_FALSE(r3.outcomes[0].refusal) << r3.outcomes[0].refusal->what;
    EXPECT_EQ(h.runner->chained_drafts(), 0U);
    EXPECT_EQ(r3.outcomes[0].proposed.size(), 3U);
  }

  // 2. confidence_early_stop falls back cleanly.
  {
    ChainedHarness h;
    h.Init(1, /*joined_inputs=*/true);
    en::DrafterSpec spec = Mtp(3);
    spec.features = true;
    spec.device_tokens = true;
    auto dec = en::DecodingOrchestrator::Make(
        *h.runner, *h.composer, {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}},
        h.Policy(/*confidence_early_stop=*/true));
    ASSERT_TRUE(dec.has_value());
    const std::array<std::uint32_t, 1> lens{20};
    h.Prefill(lens, *dec);
    const auto r = h.StepSlots(*dec, {0}, /*greedy=*/true);
    ASSERT_FALSE(r.outcomes[0].refusal) << r.outcomes[0].refusal->what;
    EXPECT_EQ(h.runner->chained_drafts(), 0U);
    EXPECT_EQ(r.outcomes[0].proposed.size(), 3U);
  }

  // 3. features_dynamic falls back cleanly.
  {
    ChainedHarness h;
    h.Init(1, /*joined_inputs=*/true);
    en::DrafterSpec spec = Mtp(3);
    spec.features = true;
    spec.features_dynamic = true;
    spec.device_tokens = true;
    auto dec = en::DecodingOrchestrator::Make(
        *h.runner, *h.composer, {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}},
        h.Policy());
    ASSERT_TRUE(dec.has_value());
    const std::array<std::uint32_t, 1> lens{20};
    h.Prefill(lens, *dec);
    const auto r = h.StepSlots(*dec, {0}, /*greedy=*/true);
    ASSERT_FALSE(r.outcomes[0].refusal) << r.outcomes[0].refusal->what;
    EXPECT_EQ(h.runner->chained_drafts(), 0U);
    EXPECT_EQ(r.outcomes[0].proposed.size(), 3U);
  }

  // 4. VMM budget limit active mid-draft triggers clean fallback without faulting.
  {
    // Configure an MTP KV tensor whose cell_bytes = 4096 so 512 cells = 2 MiB (1 extent).
    // At position 511, pass 0 (pos 511) fits in extent 0, while pass 1 (pos 512) crosses
    // into extent 1 (read_cells = 1024). With budget capped so no new extent can be
    // allocated, RunChainedDraft's up-front VMM pre-reservation declines cleanly and
    // falls back to the unchained loop, which drafts pass 0 (1 token) and cleanly refuses pass 1.
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
    ASSERT_NE(scratch, nullptr);
    std::filesystem::create_directories(scratch);
    en::PagedNode node(en::NodeSettings{
        .compute_streams = 1, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
    ASSERT_TRUE(node.Open());
    const std::uint64_t fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    const Layers target = {
        {0, {.tensors = {C{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 256}}}}};
    const Layers mtp = {
        {0,
         {.tensors = {C{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 4096},
                      C{.name = "streams",
                        .kind = md::StateKind::kFeatures,
                        .encoding = md::Encoding::kF32,
                        .cell_bytes = 256,
                        .cells = md::CellRule::kPositionRing,
                        .fixed_cells = 64,
                        .rollback = md::Rollback::kSnapshot,
                        .target_writes = true}}}}};
    std::vector<en::StageState> stages = {
        {.name = "target", .layout = md::Layout(target, kContext, kChunk).value(), .read_align = 0},
        {.name = "mtp", .layout = md::Layout(mtp, kContext, kChunk).value(), .read_align = 512}};
    ts::FakeSourceOptions o;
    for (const auto& s : stages) o.layouts.push_back(s.layout);
    o.logits = 2048;
    o.features = true;
    o.joined_inputs = true;
    auto src = std::make_unique<ts::FakeStepSource>(std::move(o));

    en::RunnerConfig config;
    config.slots = {.model = "TightVmm",
                    .slots = 1,
                    .stages = stages,
                    .spec = {},
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = scratch,
                    .invalidate = {},
                    .drop_plans = {}};
    auto seg0 = Seg(0, kContext - kChunk, kChunk, 256);
    auto segv = Seg(0, kContext - kVerifyRows, kVerifyRows, 256);
    segv.greedy = true;
    auto segd = Seg(0, kContext - kChunk, kChunk, 512);
    segd.greedy = true;
    segd.outputs = 1;
    config.setup_shapes = {Shape(0, pl::Phase::kPrefill, {seg0}, 256),
                           Shape(0, pl::Phase::kVerify, {segv}, 256),
                           Shape(1, pl::Phase::kDraft, {segd}, 512)};
    config.launch = [](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return std::make_unique<kn::RecordingLaunch>();
    };
    config.max_verify_rows = kVerifyRows;
    auto created = en::ModelRunner::Create(node, std::move(config), std::move(src), 0, 0);
    ASSERT_TRUE(created.has_value()) << created.error();
    auto runner = std::move(*created);
    ASSERT_TRUE(runner->Setup());
    ASSERT_TRUE(
        node.MapWorkspace(runner->activations_needed(), std::max(runner->pool_needed(), kExtent)));
    // Tight budget: enough for target KV (1 extent) + MTP KV extent 0 (1 extent) +
    // MTP tap (1 extent), NOT enough for a 2nd MTP KV extent when pass 1 crosses pos 512.
    const std::uint64_t used_before_start =
        node.catalog().OccupancyOf(node.domain()).Total().value();
    const std::uint64_t budget = std::max(fixed, used_before_start) + (3 * kExtent);
    ASSERT_TRUE(node.Start(Bytes(budget)));
    ASSERT_TRUE(runner->Register());
    node.Run();
    ASSERT_TRUE(runner->Bind());
    const std::array<std::uint32_t, 1> only_slot{0};
    ASSERT_TRUE(runner->slots().SelectSlots(only_slot));
    ASSERT_TRUE(node.BeginRequest(0, runner->slots().execution(), "tight vmm"));
    auto comp = en::WaveComposer::For(Caps(1), runner->slots());
    ASSERT_TRUE(comp.has_value());

    en::DrafterSpec spec = Mtp(3);
    spec.stage = 1;
    spec.features = true;
    spec.device_tokens = true;
    en::DecodingPolicy pol;
    pol.propose =
        [](std::uint32_t, std::size_t, std::span<const std::byte> out, std::uint32_t want,
           std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
      std::vector<std::int32_t> toks(want);
      std::memcpy(toks.data(), out.data(), want * sizeof(std::int32_t));
      return toks;
    };
    pol.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t>,
                   std::span<const std::byte> out) -> std::expected<en::Verdict, std::string> {
      std::int32_t tok = 0;
      std::memcpy(&tok, out.data(), sizeof(tok));
      return en::Verdict{.keep = 1, .tokens = {tok}};
    };
    auto dec = en::DecodingOrchestrator::Make(
        *runner, *comp, {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}}, pol);
    ASSERT_TRUE(dec.has_value());

    // Prefill 511 positions in chunks of kChunk (64) so target KV + MTP KV extent 0 are backed.
    std::vector<std::int32_t> hist(512, 7);
    for (std::uint32_t pos = 0; pos < 511;) {
      const std::uint32_t rows = std::min<std::uint32_t>(kChunk, 511 - pos);
      std::vector<en::PendingWork> p{{.slot = 0,
                                      .stage = 0,
                                      .phase = pl::Phase::kPrefill,
                                      .past = pos,
                                      .rows = rows,
                                      .outputs = 1,
                                      .want_head = true,
                                      .greedy = true}};
      std::vector<en::SegmentWork> segs{{.tokens = std::span(hist).subspan(pos, rows)}};
      auto w = en::RunWave(*runner, *comp, p, segs, /*advance=*/true);
      ASSERT_FALSE(w.outcomes[0].refusal) << w.outcomes[0].refusal->what;
      const en::PromptCatchUp cu{.slot = 0,
                                 .first = pos,
                                 .history = std::span(hist).first(pos + rows + 1),
                                 .restart = pos == 0};
      ASSERT_TRUE(dec->CatchUpPrompt(std::span(&cu, 1)));
      pos += rows;
    }
    // Now at position 511: pass 0 (pos 511) fits in read_cells=512 (1 extent),
    // pass 1 (pos 512) needs read_cells=1024 (2nd extent) which exceeds tight VMM budget.
    // Exhaust any remaining free extents by growing target KV? Check if budget already refuses
    // pass 1.
    const std::vector<en::DecodeWork> work{
        {.slot = 0, .history = hist, .left = kAll, .greedy = true}};
    const auto rep = dec->Step(work);
    EXPECT_FALSE(runner->slots().faulted());
    ASSERT_EQ(rep.outcomes.size(), 1U);
    // VMM budget refuses mid-draft (pass 1 needs 2nd MTP KV extent): chained draft
    // pre-reservation declines cleanly (chained_drafts == 0), falling back to the
    // unchained loop which drafts pass 0 (1 token) and cleanly refuses pass 1.
    ASSERT_EQ(rep.outcomes[0].drafts.size(), 1U);
    EXPECT_TRUE(rep.outcomes[0].drafts[0].refusal.has_value());
    EXPECT_EQ(runner->chained_drafts(), 0U);
    EXPECT_EQ(rep.outcomes[0].drafts[0].proposed, 1U);
    if (node.InRequest(0)) EXPECT_TRUE(node.EndRequest(0));
    std::array<en::PagedModel*, 1> models = {runner.get()};
    EXPECT_TRUE(node.TearDown(models));
  }
}

TEST(ChainedGreedyDraftTest, AnchoredBorrowingDrafterChainsAtC1AndC2IncludingAfterOwed) {
  for (const std::uint32_t num_slots : {1U, 2U}) {
    SCOPED_TRACE(std::format("num_slots={}", num_slots));
    ChainedHarness chained;
    ChainedHarness unchained;
    chained.Init(num_slots, /*joined_inputs=*/true);
    unchained.Init(num_slots, /*joined_inputs=*/true);
    // Partial acceptance forces deferred target rollback (slots.owed == true) on step 2.
    for (std::uint32_t s = 0; s < num_slots; ++s) {
      chained.accept[s] = 1;
      unchained.accept[s] = 1;
    }
    en::DrafterSpec spec{
        .stage = kAssistant,
        .max_depth = 3,
        .borrows_target = true,
        .anchored = true,
        .features = false,
        .device_tokens = true,
    };
    auto dec_chained = en::DecodingOrchestrator::Make(
        *chained.runner, *chained.composer,
        {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}}, chained.Policy());
    auto dec_unchained = en::DecodingOrchestrator::Make(
        *unchained.runner, *unchained.composer,
        {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}},
        unchained.Policy(/*confidence_early_stop=*/true));
    ASSERT_TRUE(dec_chained.has_value()) << dec_chained.error();
    ASSERT_TRUE(dec_unchained.has_value()) << dec_unchained.error();

    std::vector<std::uint32_t> lens;
    for (std::uint32_t s = 0; s < num_slots; ++s) {
      lens.push_back(20U + (s * 7U));
    }
    const auto slot_ids = num_slots == 1U ? std::initializer_list<std::uint32_t>{0}
                                          : std::initializer_list<std::uint32_t>{0, 1};
    chained.Prefill(lens, *dec_chained, /*catch_up=*/false);
    unchained.Prefill(lens, *dec_unchained, /*catch_up=*/false);

    // Step 1: slots.owed == false (direct Borrow).
    const auto r1_c = chained.StepSlots(*dec_chained, slot_ids, /*greedy=*/true);
    const auto r1_u = unchained.StepSlots(*dec_unchained, slot_ids, /*greedy=*/true);
    EXPECT_EQ(chained.runner->chained_drafts(), 1U);
    EXPECT_EQ(unchained.runner->chained_drafts(), 0U);
    for (std::uint32_t s = 0; s < num_slots; ++s) {
      ASSERT_FALSE(r1_c.outcomes[s].refusal) << r1_c.outcomes[s].refusal->what;
      ASSERT_FALSE(r1_u.outcomes[s].refusal) << r1_u.outcomes[s].refusal->what;
      EXPECT_EQ(r1_c.outcomes[s].proposed, r1_u.outcomes[s].proposed);
      EXPECT_EQ(r1_c.outcomes[s].proposed.size(), 3U);
      EXPECT_EQ(r1_c.outcomes[s].tokens, r1_u.outcomes[s].tokens);
      EXPECT_TRUE(chained.runner->slots().owed(s));
    }

    // Step 2: slots.owed == true (BorrowAfterOwed permit path).
    const auto r2_c = chained.StepSlots(*dec_chained, slot_ids, /*greedy=*/true);
    const auto r2_u = unchained.StepSlots(*dec_unchained, slot_ids, /*greedy=*/true);
    EXPECT_EQ(chained.runner->chained_drafts(), 2U);
    EXPECT_EQ(unchained.runner->chained_drafts(), 0U);
    for (std::uint32_t s = 0; s < num_slots; ++s) {
      ASSERT_FALSE(r2_c.outcomes[s].refusal) << r2_c.outcomes[s].refusal->what;
      ASSERT_FALSE(r2_u.outcomes[s].refusal) << r2_u.outcomes[s].refusal->what;
      EXPECT_EQ(r2_c.outcomes[s].proposed, r2_u.outcomes[s].proposed);
      EXPECT_EQ(r2_c.outcomes[s].proposed.size(), 3U);
      EXPECT_EQ(r2_c.outcomes[s].tokens, r2_u.outcomes[s].tokens);
    }
  }
}

TEST(ChainedGreedyDraftTest, AnchoredBorrowingDrafterChainsMixedOwedAndNonOwedC2) {
  ChainedHarness chained;
  ChainedHarness unchained;
  chained.Init(2U, /*joined_inputs=*/true);
  unchained.Init(2U, /*joined_inputs=*/true);
  // Slot 0 partially accepts (leaving slots.owed(0) == true after step 1);
  // Slot 1 fully accepts all 3 drafts (leaving slots.owed(1) == false after step 1).
  chained.accept[0] = 1;
  unchained.accept[0] = 1;
  chained.accept[1] = 3;
  unchained.accept[1] = 3;

  en::DrafterSpec spec{
      .stage = kAssistant,
      .max_depth = 3,
      .borrows_target = true,
      .anchored = true,
      .features = false,
      .device_tokens = true,
  };
  auto dec_chained = en::DecodingOrchestrator::Make(
      *chained.runner, *chained.composer,
      {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}}, chained.Policy());
  auto dec_unchained = en::DecodingOrchestrator::Make(
      *unchained.runner, *unchained.composer,
      {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}},
      unchained.Policy(/*confidence_early_stop=*/true));
  ASSERT_TRUE(dec_chained.has_value()) << dec_chained.error();
  ASSERT_TRUE(dec_unchained.has_value()) << dec_unchained.error();

  const std::array<std::uint32_t, 2> lens{20U, 27U};
  chained.Prefill(lens, *dec_chained, /*catch_up=*/false);
  unchained.Prefill(lens, *dec_unchained, /*catch_up=*/false);

  const auto r1_c = chained.StepSlots(*dec_chained, {0, 1}, /*greedy=*/true);
  const auto r1_u = unchained.StepSlots(*dec_unchained, {0, 1}, /*greedy=*/true);
  EXPECT_EQ(chained.runner->chained_drafts(), 1U);
  EXPECT_EQ(unchained.runner->chained_drafts(), 0U);
  for (std::uint32_t s = 0; s < 2U; ++s) {
    ASSERT_FALSE(r1_c.outcomes[s].refusal) << r1_c.outcomes[s].refusal->what;
    ASSERT_FALSE(r1_u.outcomes[s].refusal) << r1_u.outcomes[s].refusal->what;
    EXPECT_EQ(r1_c.outcomes[s].proposed, r1_u.outcomes[s].proposed);
    EXPECT_EQ(r1_c.outcomes[s].tokens, r1_u.outcomes[s].tokens);
  }
  ASSERT_TRUE(chained.runner->slots().owed(0));
  ASSERT_FALSE(chained.runner->slots().owed(1));

  // Step 2: mixed owed (slot 0 -> BorrowAfterOwed) and non-owed (slot 1 -> Borrow).
  const auto r2_c = chained.StepSlots(*dec_chained, {0, 1}, /*greedy=*/true);
  const auto r2_u = unchained.StepSlots(*dec_unchained, {0, 1}, /*greedy=*/true);
  EXPECT_EQ(chained.runner->chained_drafts(), 2U);
  EXPECT_EQ(unchained.runner->chained_drafts(), 0U);
  for (std::uint32_t s = 0; s < 2U; ++s) {
    ASSERT_FALSE(r2_c.outcomes[s].refusal) << r2_c.outcomes[s].refusal->what;
    ASSERT_FALSE(r2_u.outcomes[s].refusal) << r2_u.outcomes[s].refusal->what;
    EXPECT_EQ(r2_c.outcomes[s].proposed, r2_u.outcomes[s].proposed);
    EXPECT_EQ(r2_c.outcomes[s].proposed.size(), 3U);
    EXPECT_EQ(r2_c.outcomes[s].tokens, r2_u.outcomes[s].tokens);
  }
}

// --------------------------------------------------- adaptive EMA & batched C×K

TEST(AdaptiveDraftControllerTest, RampsUpBeyondK5OnHighAcceptance) {
  en::AdaptiveDraftController ctrl({.max_depth = 10, .min_depth = 0, .initial_depth = 3});
  EXPECT_EQ(ctrl.Choose(), 3U);
  std::vector<std::uint32_t> seen;
  for (int step = 0; step < 8; ++step) {
    const std::uint32_t gamma = ctrl.Choose();
    seen.push_back(gamma);
    ctrl.Observe(gamma, gamma, /*complete=*/true);
  }
  EXPECT_EQ(seen.front(), 3U);
  EXPECT_GT(seen.back(), 5U);
  EXPECT_EQ(ctrl.Choose(), 10U);
  EXPECT_GT(ctrl.acceptance_ema(), 0.99);
}

TEST(AdaptiveDraftControllerTest, RampsDownToZeroOnLowAcceptanceAndProbesToRecover) {
  en::AdaptiveDraftController ctrl(
      {.max_depth = 8, .min_depth = 0, .initial_depth = 3, .probe_interval = 4, .probe_depth = 2});
  for (int step = 0; step < 4; ++step) {
    const std::uint32_t gamma = ctrl.Choose();
    if (gamma > 0) ctrl.Observe(gamma, 0, /*complete=*/true);
  }
  EXPECT_EQ(ctrl.current_depth(), 0U);
  EXPECT_EQ(ctrl.Choose(), 0U);

  for (std::uint32_t p = 0; p < 4; ++p) {
    EXPECT_EQ(ctrl.Choose(), 0U);
    EXPECT_FALSE(ctrl.probing());
    ctrl.TickPaused();
  }
  EXPECT_TRUE(ctrl.probing());
  EXPECT_EQ(ctrl.Choose(), 2U);

  ctrl.Observe(2, 0, /*complete=*/true);
  EXPECT_EQ(ctrl.current_depth(), 0U);
  EXPECT_EQ(ctrl.Choose(), 0U);

  for (std::uint32_t p = 0; p < 4; ++p) ctrl.TickPaused();
  EXPECT_EQ(ctrl.Choose(), 2U);
  ctrl.Observe(2, 2, /*complete=*/true);
  EXPECT_EQ(ctrl.current_depth(), 2U);
  for (int step = 0; step < 6; ++step) {
    const std::uint32_t gamma = ctrl.Choose();
    ctrl.Observe(gamma, gamma, /*complete=*/true);
  }
  EXPECT_GT(ctrl.Choose(), 5U);
}

TEST(AdaptiveDraftControllerTest, IgnoresIncompleteUnitsAndHoldsSteadyOnMidAcceptance) {
  en::AdaptiveDraftController ctrl(
      {.max_depth = 8, .min_depth = 0, .initial_depth = 4, .overshoot_interval = 24});
  ctrl.Observe(4, 0, /*complete=*/false);
  EXPECT_EQ(ctrl.samples(), 0U);
  EXPECT_EQ(ctrl.Choose(), 4U);

  for (int step = 0; step < 10; ++step) {
    const std::uint32_t gamma = ctrl.Choose();
    ctrl.Observe(gamma, gamma / 2, /*complete=*/true);
  }
  EXPECT_EQ(ctrl.Choose(), 4U);
  EXPECT_NEAR(ctrl.acceptance_ema(), 0.5, 0.05);
}

TEST(AdaptiveDraftControllerTest, OvershootProbingPromotesMidDepthAndFoldsPrior) {
  en::AdaptiveDraftController ctrl(
      {.max_depth = 8, .min_depth = 0, .initial_depth = 3, .overshoot_interval = 4});
  // Hold at mid acceptance (50%) for overshoot_interval steps -> triggers gamma + 1 probe.
  for (std::uint32_t step = 0; step < 4; ++step) {
    EXPECT_EQ(ctrl.Choose(), 3U);
    EXPECT_FALSE(ctrl.probing());
    ctrl.Observe(3, 2, /*complete=*/true);  // 66.7%: between shrink (0.35) and grow (0.70)
  }
  EXPECT_TRUE(ctrl.probing());
  EXPECT_EQ(ctrl.Choose(), 4U);

  // Failed overshoot probe keeps depth at 3 without crashing EMA.
  ctrl.Observe(4, 1, /*complete=*/true);
  EXPECT_EQ(ctrl.current_depth(), 3U);
  EXPECT_FALSE(ctrl.probing());

  // Next overshoot probe succeeds (all 4 accepted) -> promotes to 4 and ramps past K=5!
  for (std::uint32_t step = 0; step < 4; ++step) ctrl.Observe(3, 2, /*complete=*/true);
  EXPECT_TRUE(ctrl.probing());
  EXPECT_EQ(ctrl.Choose(), 4U);
  ctrl.Observe(4, 4, /*complete=*/true);
  EXPECT_EQ(ctrl.current_depth(), 4U);
  for (int step = 0; step < 6; ++step) {
    const std::uint32_t g = ctrl.Choose();
    ctrl.Observe(g, g, /*complete=*/true);
  }
  EXPECT_EQ(ctrl.current_depth(), 8U);

  // Fold into a prior and seed a fresh controller warm at depth 8.
  en::AdaptiveDraftPrior prior{};
  EXPECT_TRUE(ctrl.FoldIntoPrior(prior));
  EXPECT_EQ(prior.initial_depth, 8U);
  EXPECT_GT(prior.acceptance_ema, 0.85);
  EXPECT_GT(prior.samples, 0U);

  en::AdaptiveDraftController warm({.max_depth = 8, .min_depth = 0, .initial_depth = 3});
  warm.SeedFromPrior(prior);
  EXPECT_EQ(warm.Choose(), 8U);
  EXPECT_GT(warm.acceptance_ema(), 0.85);
}

TEST(ChainedGreedyDraftTest, AdaptiveEmaRampsBeyondK5AndPausesOnMismatch) {
  ChainedHarness h;
  h.Init(1U, /*joined_inputs=*/true, /*extra_budget_extents=*/64, /*verify_rows=*/9U);
  h.accept[0] = 8U;

  en::DrafterSpec spec{
      .stage = kMtp,
      .max_depth = 8,
      .catch_up = true,
      .features = true,
      .adaptive_ema = true,
      .device_tokens = true,
  };
  auto dec = en::DecodingOrchestrator::Make(
      *h.runner, *h.composer, {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}},
      h.Policy());
  ASSERT_TRUE(dec.has_value()) << dec.error();

  const std::array<std::uint32_t, 1> lens{20U};
  h.Prefill(lens, *dec, /*catch_up=*/true);

  std::uint32_t max_proposed = 0;
  for (int step = 0; step < 6; ++step) {
    const auto rep = h.StepSlots(*dec, {0}, /*greedy=*/true);
    ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
    max_proposed =
        std::max(max_proposed, static_cast<std::uint32_t>(rep.outcomes[0].proposed.size()));
  }
  EXPECT_EQ(max_proposed, 8U);
  EXPECT_EQ(dec->ema_draft(0, 0).Choose(), 8U);

  h.accept[0] = 0U;
  for (int step = 0; step < 20; ++step) {
    const auto rep = h.StepSlots(*dec, {0}, /*greedy=*/true);
    ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
    if (dec->ema_draft(0, 0).current_depth() == 0U) break;
  }
  EXPECT_EQ(dec->ema_draft(0, 0).current_depth(), 0U);
  const auto paused = h.StepSlots(*dec, {0}, /*greedy=*/true);
  ASSERT_FALSE(paused.outcomes[0].refusal) << paused.outcomes[0].refusal->what;
  EXPECT_TRUE(paused.outcomes[0].drafts.empty());
  EXPECT_TRUE(paused.outcomes[0].proposed.empty());
  EXPECT_EQ(paused.outcomes[0].kept, 1U);
}

TEST(ChainedGreedyDraftTest, PredictionRealignsAfterInsertion) {
  const std::array prediction{10, 11, 12, 13, 14, 15};
  const std::array history{42, 10, 99, 11, 12, 13};
  const auto result = en::PredictedContinuation(prediction, 1, history, {}, 2, 1024, {}, 3);
  EXPECT_EQ(result.match_len, 3U);
  EXPECT_EQ(result.tokens, (std::vector<std::int32_t>{14, 15}));
  EXPECT_TRUE(en::PredictedContinuation(prediction, 1, history, {}, 2, 1024, {}, 4).tokens.empty());
}

TEST(ChainedGreedyDraftTest, PredictedContinuationRejectsWrongTokenAndKeepsTargetCorrection) {
  ChainedHarness h;
  h.Init(1U, true, 64, 9U);
  en::DecodingPolicy policy;
  policy.history_propose = [&](std::uint32_t, std::span<const std::int32_t> history,
                               std::uint32_t want) {
    const std::array<std::int32_t, 5> prediction{h.history[0].back(), 101, 102, 999, 104};
    return en::PredictedContinuation(prediction, 16, history, {}, want, 1024, {}, 1).tokens;
  };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    en::Verdict verdict;
    verdict.keep = 1;
    verdict.tokens.push_back(101);
    for (std::size_t i = 1; i < verified.size() && verified[i] == verdict.tokens.back(); ++i) {
      ++verdict.keep;
      verdict.tokens.push_back(101 + static_cast<std::int32_t>(i));
    }
    return verdict;
  };
  auto dec = en::DecodingOrchestrator::Make(
      *h.runner, *h.composer, {.kind = en::DecodingMode::Kind::kSpeculative, .history_depth = 4},
      std::move(policy));
  ASSERT_TRUE(dec) << dec.error();
  h.Prefill(std::array<std::uint32_t, 1>{16}, *dec, false);
  const en::DecodeWork work{.slot = 0, .history = h.history[0], .left = 100, .greedy = true};
  const auto report = dec->Step(std::span(&work, 1));
  const auto& out = report.outcomes[0];
  ASSERT_FALSE(out.refusal) << out.refusal->what;
  EXPECT_EQ(out.proposed, (std::vector<std::int32_t>{101, 102, 999}));
  EXPECT_EQ(out.tokens, (std::vector<std::int32_t>{101, 102, 103}));
  EXPECT_EQ(out.kept, 3U);
}

TEST(ChainedGreedyDraftTest, AdaptiveHistoryRowsLosslessAndGatesOnAcceptance) {
  ChainedHarness hist_h;
  ChainedHarness plain_h;
  hist_h.Init(1U, /*joined_inputs=*/true, /*extra_budget_extents=*/64, /*verify_rows=*/9U);
  plain_h.Init(1U, /*joined_inputs=*/true, /*extra_budget_extents=*/64, /*verify_rows=*/9U);

  const auto target_tok = [](std::uint32_t pos) -> std::int32_t {
    return 100 + static_cast<std::int32_t>(pos % 32);
  };

  bool match_target = true;
  std::uint32_t propose_calls = 0;
  std::uint32_t max_want = 0;
  en::DecodingPolicy hist_policy;
  hist_policy.history_propose = [&](std::uint32_t, std::span<const std::int32_t> history,
                                    std::uint32_t want) -> std::vector<std::int32_t> {
    ++propose_calls;
    max_want = std::max(max_want, want);
    std::vector<std::int32_t> out;
    out.reserve(want);
    const auto base = static_cast<std::uint32_t>(history.size());
    for (std::uint32_t i = 0; i < want; ++i) {
      out.push_back(match_target ? target_tok(base + i) : 999);
    }
    return out;
  };
  hist_policy.judge = [&](std::uint32_t slot, std::uint32_t, std::span<const std::int32_t> verified,
                          std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    const std::uint32_t base = hist_h.runner->slots().positions(slot) + 1;
    en::Verdict v;
    v.keep = 1;
    v.tokens.push_back(target_tok(base));
    for (std::size_t r = 1; r < verified.size(); ++r) {
      if (verified[r] != v.tokens.back()) break;
      ++v.keep;
      v.tokens.push_back(target_tok(base + static_cast<std::uint32_t>(r)));
    }
    return v;
  };

  auto dec_hist = en::DecodingOrchestrator::Make(
      *hist_h.runner, *hist_h.composer,
      {.kind = en::DecodingMode::Kind::kSpeculative, .history_depth = 8, .adaptive_history = true},
      std::move(hist_policy));
  ASSERT_TRUE(dec_hist.has_value()) << dec_hist.error();

  auto dec_plain = en::DecodingOrchestrator::Make(*plain_h.runner, *plain_h.composer,
                                                  {.kind = en::DecodingMode::Kind::kPlain}, {});
  ASSERT_TRUE(dec_plain.has_value()) << dec_plain.error();

  const std::array<std::uint32_t, 1> lens{16U};
  hist_h.Prefill(lens, *dec_hist, /*catch_up=*/false);
  plain_h.Prefill(lens, *dec_plain, /*catch_up=*/false);

  std::vector<std::int32_t> hist_tokens;
  for (int step = 0; step < 5; ++step) {
    const en::DecodeWork w{.slot = 0, .history = hist_h.history[0], .left = 100, .greedy = true};
    const auto rep = dec_hist->Step(std::span(&w, 1));
    ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
    for (const std::int32_t t : rep.outcomes[0].tokens) {
      hist_h.history[0].push_back(t);
      hist_tokens.push_back(t);
    }
  }
  EXPECT_EQ(max_want, 8U);
  EXPECT_EQ(dec_hist->HistoryDraftDepth(0), 8U);

  std::vector<std::int32_t> expected_tokens;
  for (std::size_t i = 0; i < hist_tokens.size(); ++i) {
    expected_tokens.push_back(target_tok(16U + 1U + static_cast<std::uint32_t>(i)));
  }
  EXPECT_EQ(hist_tokens, expected_tokens);

  match_target = false;
  for (int step = 0; step < 20; ++step) {
    const en::DecodeWork w{.slot = 0, .history = hist_h.history[0], .left = 100, .greedy = true};
    const auto rep = dec_hist->Step(std::span(&w, 1));
    ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
    for (const std::int32_t t : rep.outcomes[0].tokens) hist_h.history[0].push_back(t);
    if (dec_hist->HistoryDraftDepth(0) == 3U) break;
  }
  // Drafterless history floors at min_depth = 3 (never 0), since no-match
  // steps already run 1-row kDecode with negligible cost.
  EXPECT_EQ(dec_hist->HistoryDraftDepth(0), 3U);
  const en::DecodeWork w{.slot = 0, .history = hist_h.history[0], .left = 100, .greedy = true};
  const auto floored_rep = dec_hist->Step(std::span(&w, 1));
  ASSERT_FALSE(floored_rep.outcomes[0].refusal) << floored_rep.outcomes[0].refusal->what;
  EXPECT_GE(propose_calls, 1U);
  EXPECT_LE(floored_rep.outcomes[0].proposed.size(), 3U);
  EXPECT_EQ(floored_rep.outcomes[0].kept, 1U);
}

TEST(ChainedGreedyDraftTest, BatchedC4PolicyDepthHarmonizesAndChainsDrafts) {
  ChainedHarness h;
  h.Init(4U, /*joined_inputs=*/true);
  for (std::uint32_t s = 0; s < 4U; ++s) h.accept[s] = 3U;

  en::DrafterSpec spec{
      .stage = kMtp,
      .max_depth = 4,
      .catch_up = true,
      .features = true,
      .adaptive = true,
      .device_tokens = true,
  };
  auto policy = h.Policy();
  const std::array<std::uint32_t, 4> per_slot_depths{4U, 3U, 2U, 4U};
  policy.depth = [&](std::uint32_t slot, std::size_t) { return per_slot_depths.at(slot); };

  auto dec = en::DecodingOrchestrator::Make(
      *h.runner, *h.composer, {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}},
      std::move(policy));
  ASSERT_TRUE(dec.has_value()) << dec.error();

  const std::array<std::uint32_t, 4> lens{20U, 24U, 28U, 32U};
  h.Prefill(lens, *dec, /*catch_up=*/true);

  const auto rep = h.StepSlots(*dec, {0, 1, 2, 3}, /*greedy=*/true);
  EXPECT_EQ(h.runner->chained_drafts(), 1U);
  for (std::uint32_t s = 0; s < 4U; ++s) {
    ASSERT_FALSE(rep.outcomes[s].refusal) << rep.outcomes[s].refusal->what;
    EXPECT_EQ(rep.outcomes[s].proposed.size(), 3U);
    EXPECT_EQ(rep.outcomes[s].kept, 4U);
  }
}

class DecodingTest4 : public DecodingFixture {
 protected:
  std::uint32_t Slots() const override { return 4U; }
  md::Rollback KvRollback() const override { return md::Rollback::kTruncate; }
};

TEST_F(DecodingTest, AdaptiveVerifyWidthBlockDrafterDraftsFullBlockAndTrimsVerify) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;
  auto policy = Policy();
  policy.propose =
      [this](std::uint32_t slot, std::size_t drafter, std::span<const std::byte> out,
             std::uint32_t want,
             std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const auto rows = Rows(out);
    auto& kept = draft_rows_[{slot, drafter}];
    kept.insert(kept.end(), rows.begin(), rows.end());
    std::vector<std::int32_t> proposed;
    proposed.reserve(rows.size());
    for (const auto& row : rows) proposed.push_back(Truth(row.position));
    if (proposed.size() > want) proposed.resize(want);
    return proposed;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false},
                std::move(policy));
  const std::array<std::uint32_t, 3> prompts = {40, 41, 42};
  Prefill(prompts, &o);

  // High-acceptance C=1 code: stays at full verify width w=7 (8 target rows)
  // while drafting full B=8 block rows.
  accept_[0] = 7U;
  for (int step = 0; step < 8; ++step) {
    const auto rep = Unit(o, {0});
    const auto& out = rep.outcomes[0];
    ASSERT_FALSE(out.refusal) << out.refusal->what;
    ASSERT_EQ(out.drafts.size(), 1U);
    EXPECT_EQ(out.drafts[0].depth, 7U);
    EXPECT_EQ(out.drafts[0].proposed, 7U);
    EXPECT_EQ(out.proposed.size(), 7U);
    EXPECT_EQ(verify_rows_[0].size(), 8U);
    EXPECT_EQ(out.kept, 8U);
    EXPECT_TRUE(out.full);
  }

  // Low-acceptance C=1 prose on slot 1 (only 1 draft accepted): cold-start
  // guard holds w=7 for the first 4 steps, then shrinks both Draft rows
  // (1 + w) and Verify width so Draft never computes unused rows.
  accept_[1] = 1U;
  std::uint32_t shrunk_width = 7U;
  for (int step = 0; step < 12; ++step) {
    const auto rep = Unit(o, {1});
    const auto& out = rep.outcomes[0];
    ASSERT_FALSE(out.refusal) << out.refusal->what;
    ASSERT_EQ(out.drafts.size(), 1U);
    EXPECT_EQ(out.drafts[0].depth, out.proposed.size());
    EXPECT_EQ(out.drafts[0].proposed, out.proposed.size());
    EXPECT_EQ(verify_rows_[1].size(), out.proposed.size() + 1U);
    if (step < static_cast<int>(llmp::execution::VerifyWidthSelector::kColdStartSteps)) {
      EXPECT_EQ(out.proposed.size(), 7U) << "cold start step " << step;
    } else {
      shrunk_width = std::min(shrunk_width, static_cast<std::uint32_t>(out.proposed.size()));
    }
  }
  EXPECT_LT(shrunk_width, 7U);
  EXPECT_GE(shrunk_width, 1U);
}

TEST_F(DecodingTest4, AdaptiveVerifyWidthC4HarmonizesToCompactWidth) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;
  auto policy = Policy();
  policy.propose =
      [this](std::uint32_t slot, std::size_t drafter, std::span<const std::byte> out,
             std::uint32_t want,
             std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const auto rows = Rows(out);
    auto& kept = draft_rows_[{slot, drafter}];
    kept.insert(kept.end(), rows.begin(), rows.end());
    std::vector<std::int32_t> proposed;
    proposed.reserve(rows.size());
    for (const auto& row : rows) proposed.push_back(Truth(row.position));
    if (proposed.size() > want) proposed.resize(want);
    return proposed;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts = {40, 41, 42, 43};
  Prefill(prompts, &o);

  // Moderate acceptance on C=4 for a parallel block drafter: once plain_ms
  // is calibrated, all 4 slots harmonize draft & verify width <= kBlockCompactWaveCap (7),
  // drafting `expected_w` tokens (`1 + expected_w` block rows) without extra rows.
  o.ObserveVerifyCost(4U, 43U, 0U, 20.0);
  accept_ = {2U, 1U, 2U, 1U};
  for (int step = 0; step < 6; ++step) {
    const auto rep = Unit(o, {0, 1, 2, 3});
    const std::size_t expected_w = rep.outcomes[0].proposed.size();
    EXPECT_LE(expected_w, llmp::execution::VerifyWidthSelector::kBlockCompactWaveCap);
    EXPECT_GE(expected_w, 1U);
    for (std::uint32_t slot = 0; slot < 4U; ++slot) {
      const auto& out = rep.outcomes[slot];
      ASSERT_FALSE(out.refusal) << out.refusal->what;
      ASSERT_EQ(out.drafts.size(), 1U);
      EXPECT_EQ(out.drafts[0].depth, expected_w);
      EXPECT_EQ(out.drafts[0].proposed, expected_w);
      EXPECT_EQ(out.proposed.size(), expected_w) << "slot " << slot;
      EXPECT_EQ(verify_rows_[slot].size(), expected_w + 1U) << "slot " << slot;
    }
  }
}

TEST_F(DecodingTest4, AdaptiveVerifyWidthC4ParallelBlockAlignsWidth7AndTrimsWhenVerifyCostly) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;
  auto policy = Policy();
  policy.propose =
      [this](std::uint32_t slot, std::size_t drafter, std::span<const std::byte> out,
             std::uint32_t want,
             std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const auto rows = Rows(out);
    auto& kept = draft_rows_[{slot, drafter}];
    kept.insert(kept.end(), rows.begin(), rows.end());
    std::vector<std::int32_t> proposed;
    proposed.reserve(rows.size());
    for (const auto& row : rows) proposed.push_back(Truth(row.position));
    if (proposed.size() > want) proposed.resize(want);
    return proposed;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts = {40, 41, 42, 43};
  Prefill(prompts, &o);

  // Flat verify cost slope at C=4: w=7 verifies all 8 drafted rows per slot
  // (32 verify rows across C=4) without being clamped down to w=3 (4 rows).
  o.ObserveVerifyCost(4U, 43U, 0U, 20.0);
  o.ObserveVerifyCost(4U, 43U, 1U, 21.0);
  o.ObserveVerifyCost(4U, 43U, 3U, 22.0);
  o.ObserveVerifyCost(4U, 43U, 7U, 24.0);
  accept_ = {6U, 6U, 6U, 6U};
  for (int step = 0; step < 6; ++step) {
    const auto rep = Unit(o, {0, 1, 2, 3});
    for (std::uint32_t slot = 0; slot < 4U; ++slot) {
      const auto& out = rep.outcomes[slot];
      if (out.refusal) FAIL() << out.refusal->what;
      EXPECT_EQ(out.proposed.size(), 7U);
      EXPECT_EQ(verify_rows_[slot].size(), 8U);
      EXPECT_TRUE(out.full);
    }
  }

  // Once steep verify cost at w=7 is observed, VerifyWidthSelector trims C=4
  // verify width below 7 while all 4 slots still harmonize to one width.
  o.ObserveVerifyCost(4U, 43U, 7U, 120.0);
  accept_ = {1U, 1U, 1U, 1U};
  bool saw_trimmed = false;
  for (int step = 0; step < 8; ++step) {
    const auto rep = Unit(o, {0, 1, 2, 3});
    const std::size_t expected_w = rep.outcomes[0].proposed.size();
    for (std::uint32_t slot = 0; slot < 4U; ++slot) {
      const auto& out = rep.outcomes[slot];
      if (out.refusal) FAIL() << out.refusal->what;
      EXPECT_EQ(out.proposed.size(), expected_w);
    }
    if (expected_w < 7U) saw_trimmed = true;
  }
  EXPECT_TRUE(saw_trimmed);
}

TEST_F(DecodingTest, AdaptiveVerifyWidthZeroAndTrimmedComplete) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.adaptive_verify = true;
  block.draft_before_limit = true;
  bool observed_trimmed_complete = false;
  auto policy = Policy();
  policy.propose =
      [this](std::uint32_t slot, std::size_t drafter, std::span<const std::byte> outputs,
             std::uint32_t want,
             std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const auto rows = Rows(outputs);
    auto& kept = draft_rows_[{slot, drafter}];
    kept.insert(kept.end(), rows.begin(), rows.end());
    std::vector<std::int32_t> proposed;
    proposed.reserve(rows.size());
    for (const auto& row : rows) proposed.push_back(Truth(row.position));
    if (proposed.size() > want) proposed.resize(want);
    return proposed;
  };
  policy.observe = [&](std::uint32_t, std::size_t, std::uint32_t depth, std::uint32_t,
                       bool complete) {
    if (depth == 7U && complete) observed_trimmed_complete = true;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts = {32};
  Prefill(prompts, &o);

  // Zero acceptance: once past cold-start, selector drops to w=0 (anchor-only
  // verify, 1 row). Verify Accept/positions stay in sync and trimmed steps do
  // not mark policy.observe complete=true.
  accept_ = {0U};
  bool saw_zero_width = false;
  for (int step = 0; step < 30; ++step) {
    const std::uint32_t pos_before = runner_->slots().positions(0);
    const auto rep = Unit(o, {0});
    const auto& out = rep.outcomes[0];
    ASSERT_FALSE(out.refusal) << out.refusal->what;
    EXPECT_EQ(out.kept, 1U);
    EXPECT_EQ(runner_->slots().positions(0), pos_before + 1U);
    if (out.proposed.empty()) {
      saw_zero_width = true;
      EXPECT_TRUE(out.drafts.empty());
      EXPECT_FALSE(out.full);
      EXPECT_EQ(verify_rows_[0].size(), 1U);
    }
    if (out.proposed.size() < 7U) {
      // Trimmed steps must not report complete=true to policy.observe.
      EXPECT_FALSE(observed_trimmed_complete);
    } else {
      observed_trimmed_complete = false;
    }
  }
  EXPECT_TRUE(saw_zero_width);
}

TEST_F(DecodingTest, WidthZeroPlainDecodePassesPreStepPositionAndMarksAnchorCommittedOnRefusal) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.adaptive_verify = true;
  block.draft_before_limit = true;
  std::uint32_t expected_pre_pos = 0;
  std::uint32_t observed_judge_pos = std::numeric_limits<std::uint32_t>::max();
  std::uint32_t observed_slot_pos_in_judge = std::numeric_limits<std::uint32_t>::max();
  bool refuse_next_judge = false;
  auto base_policy = Policy();
  auto base_judge = std::move(base_policy.judge);
  base_policy.propose =
      [this](std::uint32_t slot, std::size_t drafter, std::span<const std::byte> outputs,
             std::uint32_t want,
             std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const auto rows = Rows(outputs);
    auto& kept = draft_rows_[{slot, drafter}];
    kept.insert(kept.end(), rows.begin(), rows.end());
    std::vector<std::int32_t> proposed;
    proposed.reserve(rows.size());
    for (const auto& row : rows) proposed.push_back(Truth(row.position));
    if (proposed.size() > want) proposed.resize(want);
    return proposed;
  };
  base_policy.judge =
      [&](std::uint32_t slot, std::uint32_t position, std::span<const std::int32_t> verified,
          std::span<const std::byte> outputs) -> std::expected<en::Verdict, std::string> {
    observed_judge_pos = position;
    observed_slot_pos_in_judge = runner_->slots().positions(slot);
    if (refuse_next_judge) {
      return std::unexpected(std::string("injected judge refusal"));
    }
    return base_judge(slot, position, verified, outputs);
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false},
                std::move(base_policy));
  const std::array<std::uint32_t, 1> prompts = {32};
  Prefill(prompts, &o);

  accept_ = {0U};
  bool saw_zero_width = false;
  for (int step = 0; step < 30; ++step) {
    expected_pre_pos = runner_->slots().positions(0);
    const auto rep = Unit(o, {0});
    const auto& out = rep.outcomes[0];
    ASSERT_FALSE(out.refusal) << out.refusal->what;
    // Judge must always receive the pre-step position, even when plain_decode_wave
    // already advanced runner_->slots().positions(0) to expected_pre_pos + 1.
    EXPECT_EQ(observed_judge_pos, expected_pre_pos);
    if (out.proposed.empty()) {
      saw_zero_width = true;
      EXPECT_EQ(observed_slot_pos_in_judge, expected_pre_pos + 1U);
      break;
    }
  }
  ASSERT_TRUE(saw_zero_width);

  // Now refuse inside judge on a width-0 plain_decode_wave step:
  // the anchor was already advanced in-place, so discarded must be false and
  // anchor_committed must be true so callers account for the consumed anchor.
  refuse_next_judge = true;
  expected_pre_pos = runner_->slots().positions(0);
  const auto refused_rep = Unit(o, {0});
  const auto& refused_out = refused_rep.outcomes[0];
  ASSERT_TRUE(refused_out.refusal.has_value());
  EXPECT_EQ(observed_judge_pos, expected_pre_pos);
  EXPECT_FALSE(refused_out.discarded);
  EXPECT_TRUE(refused_out.anchor_committed);
  EXPECT_EQ(runner_->slots().positions(0), expected_pre_pos + 1U);
}

TEST_F(DecodingTest4, AdaptiveVerifyWidthC4SkipsDrafterWhenPlainBeatsDraftAndRecovers) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;
  auto policy = Policy();
  policy.propose =
      [this](std::uint32_t slot, std::size_t drafter, std::span<const std::byte> out,
             std::uint32_t want,
             std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const auto rows = Rows(out);
    auto& kept = draft_rows_[{slot, drafter}];
    kept.insert(kept.end(), rows.begin(), rows.end());
    std::vector<std::int32_t> proposed;
    proposed.reserve(rows.size());
    for (const auto& row : rows) proposed.push_back(Truth(row.position));
    if (proposed.size() > want) proposed.resize(want);
    return proposed;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts = {40, 41, 42, 43};
  Prefill(prompts, &o);

  // Calibrate C=4 timings where plain decode (30 ms) beats draft+verify (48/54/60 ms)
  // under low acceptance.
  o.ObserveVerifyCost(4U, 43U, 0U, 30.0);
  o.ObserveVerifyCost(4U, 43U, 1U, 48.0);
  o.ObserveVerifyCost(4U, 43U, 2U, 54.0);
  o.ObserveVerifyCost(4U, 43U, 3U, 60.0);

  // Low acceptance phase: drafter must be skipped completely (out.drafts empty,
  // 1-row plain target verify) once the profile reflects low acceptance.
  accept_ = {0U, 0U, 0U, 0U};
  int skipped_steps = 0;
  for (int step = 0; step < 20; ++step) {
    const auto rep = Unit(o, {0, 1, 2, 3});
    bool all_skipped = true;
    for (std::uint32_t slot = 0; slot < 4U; ++slot) {
      const auto& out = rep.outcomes[slot];
      ASSERT_FALSE(out.refusal) << out.refusal->what;
      EXPECT_EQ(out.kept, 1U);
      if (out.proposed.empty()) {
        EXPECT_TRUE(out.drafts.empty()) << "step " << step << " slot " << slot;
        EXPECT_FALSE(out.full) << "step " << step << " slot " << slot;
        EXPECT_EQ(verify_rows_[slot].size(), 1U);
      } else {
        all_skipped = false;
      }
    }
    if (all_skipped) ++skipped_steps;
  }
  EXPECT_GE(skipped_steps, 15);

  // Regime shift to high-acceptance code: periodic probe re-enables drafting.
  accept_ = {7U, 7U, 7U, 7U};
  bool reenabled_drafting = false;
  for (int step = 0; step < 120; ++step) {
    const auto rep = Unit(o, {0, 1, 2, 3});
    for (std::uint32_t slot = 0; slot < 4U; ++slot) {
      ASSERT_FALSE(rep.outcomes[slot].refusal) << rep.outcomes[slot].refusal->what;
    }
    if (!rep.outcomes[0].drafts.empty() && rep.outcomes[0].proposed.size() >= 2U &&
        rep.outcomes[0].kept >= 3U) {
      reenabled_drafting = true;
      break;
    }
  }
  EXPECT_TRUE(reenabled_drafting);
}

// ------------------------------------------------ hybrid drafter + history

TEST_F(DecodingTest, HybridModeValidationAndVerifyRowsMaxNotSum) {
  using K = en::DecodingMode::Kind;
  // verify_rows() uses max(drafter_rows, history_depth) + 1, never sum.
  const en::DecodingMode mtp_hybrid{
      .kind = K::kSpeculative, .drafters = {Mtp(3)}, .history_depth = 7};
  EXPECT_EQ(mtp_hybrid.verify_rows(), 8U);

  const en::DrafterSpec assistant{
      .stage = kAssistant, .max_depth = 3, .borrows_target = true, .anchored = true};
  const en::DecodingMode assistant_hybrid{
      .kind = K::kSpeculative, .drafters = {assistant}, .history_depth = 5};
  EXPECT_EQ(assistant_hybrid.verify_rows(), 6U);

  const en::DecodingMode block_hybrid{
      .kind = K::kSpeculative, .drafters = {Block(7)}, .history_depth = 7};
  EXPECT_EQ(block_hybrid.verify_rows(), 8U);

  const en::DecodingMode cascade_hybrid{.kind = K::kSpeculative,
                                        .drafters = {Mtp(3), Block(4)},
                                        .combine = en::DecodingMode::Drafters::kCascade,
                                        .history_depth = 5};
  EXPECT_EQ(cascade_hybrid.verify_rows(), 8U);

  // Missing history_propose is refused when history_depth > 0.
  EXPECT_FALSE(
      en::DecodingOrchestrator::Make(*runner_, *composer_, mtp_hybrid, Policy()).has_value());

  // With history_propose, all three drafter families validate cleanly (fit within max_verify=8).
  for (const en::DecodingMode& mode : {mtp_hybrid, assistant_hybrid, block_hybrid}) {
    auto policy = Policy();
    policy.history_propose = [](std::uint32_t, std::span<const std::int32_t>,
                                std::uint32_t) -> std::vector<std::int32_t> { return {}; };
    auto made = en::DecodingOrchestrator::Make(*runner_, *composer_, mode, std::move(policy));
    ASSERT_TRUE(made.has_value()) << made.error();
  }
}

TEST_F(DecodingTest, HybridIsolatedEmaAccountingBetweenDrafterAndHistory) {
  en::DrafterSpec mtp = Mtp(3);
  mtp.adaptive_ema = true;
  mtp.adaptive = false;

  std::uint32_t history_len = 0;
  auto policy = Policy();
  policy.history_propose = [&](std::uint32_t, std::span<const std::int32_t> history,
                               std::uint32_t want) -> std::vector<std::int32_t> {
    const std::uint32_t n = std::min(history_len, want);
    std::vector<std::int32_t> out;
    out.reserve(n);
    const auto base = static_cast<std::uint32_t>(history.size());
    for (std::uint32_t i = 0; i < n; ++i) out.push_back(Truth(base + i));
    return out;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 7,
                 .adaptive_history = true,
                 .history_preempt_min = 4},
                std::move(policy));
  const std::array<std::uint32_t, 3> prompts{40, 40, 40};
  Prefill(prompts, &o);

  const double initial_hist_ema = o.ema_history(0).acceptance_ema();
  const std::uint64_t initial_hist_steps = o.ema_history(0).samples();

  // Phase 1: Drafter-handled steps (history returns 0 tokens) must NOT perturb ema_history_.
  history_len = 0;
  accept_[0] = 3U;
  for (int step = 0; step < 5; ++step) {
    const auto rep = Unit(o, {0});
    ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
    EXPECT_FALSE(rep.outcomes[0].history_proposed);
    EXPECT_FALSE(rep.outcomes[0].drafts.empty());
  }
  EXPECT_EQ(o.ema_history(0).samples(), initial_hist_steps);
  EXPECT_DOUBLE_EQ(o.ema_history(0).acceptance_ema(), initial_hist_ema);
  EXPECT_GT(o.ema_draft(0, 0).samples(), 0U);

  const double draft_ema_before = o.ema_draft(0, 0).acceptance_ema();
  const std::uint64_t draft_steps_before = o.ema_draft(0, 0).samples();

  // Phase 2: History-preempted steps (history returns canonical 7 tokens >= min 4) must NOT perturb
  // ema_draft_.
  history_len = 7;
  accept_[0] = 7U;
  for (int step = 0; step < 4; ++step) {
    const auto rep = Unit(o, {0});
    ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
    EXPECT_TRUE(rep.outcomes[0].history_proposed);
    EXPECT_TRUE(rep.outcomes[0].drafts.empty());
  }
  EXPECT_EQ(o.ema_draft(0, 0).samples(), draft_steps_before);
  EXPECT_DOUBLE_EQ(o.ema_draft(0, 0).acceptance_ema(), draft_ema_before);
  EXPECT_EQ(o.ema_history(0).samples(), initial_hist_steps + 4U);
}

TEST_F(DecodingTest, HybridFallbackOnEmaDrafterCollapse) {
  en::DrafterSpec mtp = Mtp(3);
  mtp.adaptive_ema = true;
  mtp.adaptive = false;

  std::uint32_t history_len = 0;
  auto policy = Policy();
  policy.history_propose = [&](std::uint32_t, std::span<const std::int32_t> history,
                               std::uint32_t want) -> std::vector<std::int32_t> {
    const std::uint32_t n = std::min(history_len, want);
    std::vector<std::int32_t> out;
    out.reserve(n);
    const auto base = static_cast<std::uint32_t>(history.size());
    for (std::uint32_t i = 0; i < n; ++i) out.push_back(Truth(base + i));
    return out;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 7,
                 .adaptive_history = true,
                 .history_preempt_min = 6},
                std::move(policy));
  const std::array<std::uint32_t, 3> prompts{40, 40, 40};
  Prefill(prompts, &o);

  // Collapse ema_draft_ to 0 with zero drafter acceptance and no history match.
  history_len = 0;
  accept_[0] = 0U;
  for (int step = 0; step < 25; ++step) {
    const auto rep = Unit(o, {0});
    ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
    if (o.ema_draft(0, 0).Choose() == 0U) break;
  }
  ASSERT_EQ(o.ema_draft(0, 0).Choose(), 0U);

  // Now supply a short canonical 3-token history match (< preempt_min=6): fallback must use it!
  history_len = 3;
  accept_[0] = 3U;
  const auto fallback = Unit(o, {0});
  ASSERT_FALSE(fallback.outcomes[0].refusal) << fallback.outcomes[0].refusal->what;
  EXPECT_TRUE(fallback.outcomes[0].history_proposed);
  EXPECT_TRUE(fallback.outcomes[0].drafts.empty());
  EXPECT_EQ(fallback.outcomes[0].proposed.size(), 3U);
  EXPECT_EQ(fallback.outcomes[0].kept, 4U);
}

TEST_F(DecodingTest, HybridFallbackOnVerifyWidthDropDoesNotPolluteLearnedProfile) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;

  std::uint32_t history_len = 0;
  auto policy = Policy();
  policy.history_propose = [&](std::uint32_t, std::span<const std::int32_t> history,
                               std::uint32_t want) -> std::vector<std::int32_t> {
    const std::uint32_t n = std::min(history_len, want);
    std::vector<std::int32_t> out;
    out.reserve(n);
    const auto base = static_cast<std::uint32_t>(history.size());
    for (std::uint32_t i = 0; i < n; ++i) out.push_back(Truth(base + i));
    return out;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .history_depth = 7,
                 .adaptive_history = true,
                 .history_preempt_min = 7},
                std::move(policy));
  const std::array<std::uint32_t, 3> prompts{40, 40, 40};
  Prefill(prompts, &o);

  // Calibrate costs where plain (w=0) beats draft+verify under zero acceptance.
  o.ObserveVerifyCost(1U, 40U, 0U, 10.0);
  o.ObserveVerifyCost(1U, 40U, 1U, 20.0);
  o.ObserveVerifyCost(1U, 40U, 2U, 24.0);
  o.ObserveVerifyCost(1U, 40U, 3U, 28.0);

  history_len = 0;
  accept_[0] = 0U;
  bool dropped = false;
  for (int step = 0; step < 30; ++step) {
    const auto rep = Unit(o, {0});
    ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
    if (rep.outcomes[0].drafts.empty()) {
      dropped = true;
      break;
    }
  }
  ASSERT_TRUE(dropped);

  const std::uint64_t learned_steps_before =
      o.depth(0, 0).profile().Steps(llmp::execution::ProposalSource::kLearnedDrafter);
  history_len = 3;
  accept_[0] = 3U;
  const auto fb = Unit(o, {0});
  ASSERT_FALSE(fb.outcomes[0].refusal) << fb.outcomes[0].refusal->what;
  EXPECT_TRUE(fb.outcomes[0].history_proposed);
  EXPECT_TRUE(fb.outcomes[0].drafts.empty());
  EXPECT_EQ(fb.outcomes[0].proposed.size(), 3U);
  EXPECT_EQ(fb.outcomes[0].kept, 4U);
  EXPECT_EQ(o.depth(0, 0).profile().Steps(llmp::execution::ProposalSource::kLearnedDrafter),
            learned_steps_before);
}

TEST_F(DecodingTest4, HybridWavePreemptionC1AndC4RequiresAllLiveSlots) {
  en::DrafterSpec mtp = Mtp(3);
  std::array<std::uint32_t, 4> hist_len{0, 0, 0, 0};
  auto policy = Policy();
  policy.history_propose = [&](std::uint32_t slot, std::span<const std::int32_t> history,
                               std::uint32_t want) -> std::vector<std::int32_t> {
    const std::uint32_t n = std::min(hist_len.at(slot), want);
    std::vector<std::int32_t> out;
    out.reserve(n);
    const auto base = static_cast<std::uint32_t>(history.size());
    for (std::uint32_t i = 0; i < n; ++i) out.push_back(Truth(base + i));
    return out;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 7,
                 .adaptive_history = false,
                 .history_preempt_min = 4},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts{40, 41, 42, 43};
  Prefill(prompts, &o);
  accept_ = {7U, 7U, 7U, 7U};

  // C1: match of 3 (< 4) runs drafter; canonical match of 7 (>= 4) preempts drafter.
  hist_len[0] = 3;
  const auto c1_draft = Unit(o, {0});
  ASSERT_FALSE(c1_draft.outcomes[0].refusal);
  EXPECT_FALSE(c1_draft.outcomes[0].history_proposed);
  EXPECT_FALSE(c1_draft.outcomes[0].drafts.empty());

  hist_len[0] = 7;
  const auto c1_preempt = Unit(o, {0});
  ASSERT_FALSE(c1_preempt.outcomes[0].refusal);
  EXPECT_TRUE(c1_preempt.outcomes[0].history_proposed);
  EXPECT_TRUE(c1_preempt.outcomes[0].drafts.empty());
  EXPECT_EQ(c1_preempt.outcomes[0].proposed.size(), 7U);
  EXPECT_EQ(c1_preempt.outcomes[0].kept, 8U);

  // C4: 3 slots have >= 4, 1 slot has 2 -> wave must NOT preempt (runs drafter for all 4).
  hist_len = {7, 7, 7, 2};
  const auto c4_mixed = Unit(o, {0, 1, 2, 3});
  for (std::uint32_t s = 0; s < 4; ++s) {
    ASSERT_FALSE(c4_mixed.outcomes[s].refusal);
    EXPECT_FALSE(c4_mixed.outcomes[s].history_proposed) << "slot " << s;
    EXPECT_FALSE(c4_mixed.outcomes[s].drafts.empty()) << "slot " << s;
  }

  // C4: all 4 slots have canonical 7 (>= 4) -> wave preempts drafter for all 4 slots!
  hist_len = {7, 7, 7, 7};
  const auto c4_preempt = Unit(o, {0, 1, 2, 3});
  for (std::uint32_t s = 0; s < 4; ++s) {
    ASSERT_FALSE(c4_preempt.outcomes[s].refusal);
    EXPECT_TRUE(c4_preempt.outcomes[s].history_proposed) << "slot " << s;
    EXPECT_TRUE(c4_preempt.outcomes[s].drafts.empty()) << "slot " << s;
    EXPECT_EQ(c4_preempt.outcomes[s].proposed.size(), 7U) << "slot " << s;
    EXPECT_EQ(c4_preempt.outcomes[s].kept, 8U) << "slot " << s;
  }
}

TEST_F(DecodingTest, HybridStatefulMtpCatchUpAfterHistorySkip) {
  en::DrafterSpec mtp = Mtp(3);
  std::uint32_t hist_len = 0;
  auto policy = Policy();
  policy.history_propose = [&](std::uint32_t, std::span<const std::int32_t> history,
                               std::uint32_t want) -> std::vector<std::int32_t> {
    const std::uint32_t n = std::min(hist_len, want);
    std::vector<std::int32_t> out;
    out.reserve(n);
    const auto base = static_cast<std::uint32_t>(history.size());
    for (std::uint32_t i = 0; i < n; ++i) out.push_back(Truth(base + i));
    return out;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 7,
                 .adaptive_history = false,
                 .history_preempt_min = 4},
                std::move(policy));
  const std::array<std::uint32_t, 3> prompts{40, 40, 40};
  Prefill(prompts, &o);
  accept_[0] = 7U;

  // Step 1: Drafter runs at pos 40, commits 4 tokens -> pos 44, cursor 40.
  hist_len = 0;
  const auto s1 = Unit(o, {0});
  ASSERT_FALSE(s1.outcomes[0].refusal);
  EXPECT_EQ(slots().positions(0), 44U);
  EXPECT_EQ(o.cursor(0, 0), 40U);

  // Step 2: History preempts for 3 consecutive steps (each commits 8 tokens -> +24 tokens,
  // exceeding tap window / chunk bound). cursor must stay at 40 throughout!
  hist_len = 7;
  for (int k = 0; k < 3; ++k) {
    const auto h = Unit(o, {0});
    ASSERT_FALSE(h.outcomes[0].refusal) << h.outcomes[0].refusal->what;
    EXPECT_TRUE(h.outcomes[0].history_proposed);
    EXPECT_TRUE(h.outcomes[0].drafts.empty());
    EXPECT_EQ(o.cursor(0, 0), 40U);
  }
  const std::uint32_t pos_after_history = slots().positions(0);
  EXPECT_EQ(pos_after_history, 44U + 24U);

  // Step 3: Back to MTP drafter. Must catch up cleanly in pass 0 (clamped to tap/chunk)
  // without refusal, and advance cursor to pos_after_history.
  hist_len = 0;
  const auto s3 = Unit(o, {0});
  ASSERT_FALSE(s3.outcomes[0].refusal) << s3.outcomes[0].refusal->what;
  EXPECT_FALSE(s3.outcomes[0].history_proposed);
  ASSERT_EQ(s3.outcomes[0].drafts.size(), 1U);
  EXPECT_FALSE(s3.outcomes[0].drafts[0].refusal.has_value());
  EXPECT_EQ(s3.outcomes[0].kept, 4U);
  EXPECT_EQ(o.cursor(0, 0), pos_after_history);
}

TEST_F(DecodingTest, HybridNonCatchUpDraftersZeroOverheadAfterHistorySkip) {
  // Anchored/borrows_target (Assistant) on slot 0 and kBlock (Block) on slot 1.
  const en::DrafterSpec assistant{
      .stage = kAssistant, .max_depth = 3, .borrows_target = true, .anchored = true};
  const std::array<std::uint32_t, 3> prompts{40, 40, 40};
  Prefill(prompts, nullptr);
  accept_ = {7U, 7U, 7U};

  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    const en::DrafterSpec spec = (slot == 0) ? assistant : Block(4);
    std::uint32_t hist_len = 7;
    auto policy = Policy();
    policy.history_propose = [&](std::uint32_t, std::span<const std::int32_t> history,
                                 std::uint32_t want) -> std::vector<std::int32_t> {
      const std::uint32_t n = std::min(hist_len, want);
      std::vector<std::int32_t> out;
      out.reserve(n);
      const auto base = static_cast<std::uint32_t>(history.size());
      for (std::uint32_t i = 0; i < n; ++i) out.push_back(Truth(base + i));
      return out;
    };
    auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                   .drafters = {spec},
                   .history_depth = 7,
                   .adaptive_history = false,
                   .history_preempt_min = 4},
                  std::move(policy));
    const auto h = Unit(o, {slot});
    ASSERT_FALSE(h.outcomes[0].refusal) << h.outcomes[0].refusal->what;
    EXPECT_TRUE(h.outcomes[0].history_proposed);
    EXPECT_TRUE(h.outcomes[0].drafts.empty());

    hist_len = 0;
    const auto d = Unit(o, {slot});
    ASSERT_FALSE(d.outcomes[0].refusal) << d.outcomes[0].refusal->what;
    EXPECT_FALSE(d.outcomes[0].history_proposed);
    ASSERT_EQ(d.outcomes[0].drafts.size(), 1U);
    EXPECT_FALSE(d.outcomes[0].drafts[0].refusal.has_value());
    EXPECT_EQ(d.outcomes[0].drafts[0].steps,
              spec.shape == en::DrafterSpec::Shape::kBlock ? 1U : spec.max_depth);
  }
}

TEST_F(DecodingTest4, HybridGreedyD092ParityC4) {
  const auto target_tok = [](std::uint32_t slot, std::uint32_t pos) -> std::int32_t {
    return 1000 + static_cast<std::int32_t>(slot * 100U) +
           static_cast<std::int32_t>((pos * 17U + 3U) % 53U);
  };
  en::DrafterSpec mtp = Mtp(3);
  mtp.adaptive_ema = true;
  mtp.adaptive = false;

  int step_idx = 0;
  auto policy = Policy();
  policy.propose =
      [&](std::uint32_t slot, std::size_t, std::span<const std::byte>, std::uint32_t want,
          std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const std::uint32_t base = slots().positions(slot) + 1;
    std::vector<std::int32_t> out;
    for (std::uint32_t i = 0; i < want; ++i) {
      out.push_back((step_idx % 3 == 0) ? target_tok(slot, base + i) : 9999);
    }
    return out;
  };
  policy.history_propose = [&](std::uint32_t slot, std::span<const std::int32_t> history,
                               std::uint32_t want) -> std::vector<std::int32_t> {
    if (step_idx % 2 != 0) return {};
    const std::uint32_t n = std::min<std::uint32_t>(5U, want);
    const auto base = static_cast<std::uint32_t>(history.size());
    std::vector<std::int32_t> out;
    out.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
      out.push_back((i < 3U) ? target_tok(slot, base + i) : 8888);
    }
    return out;
  };
  policy.judge = [&](std::uint32_t slot, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    const std::uint32_t base = slots().positions(slot) + 1;
    en::Verdict v;
    v.keep = 1;
    v.tokens.push_back(target_tok(slot, base));
    for (std::size_t r = 1; r < verified.size(); ++r) {
      if (verified[r] != v.tokens.back()) break;
      ++v.keep;
      v.tokens.push_back(target_tok(slot, base + static_cast<std::uint32_t>(r)));
    }
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .row_invariant = true,
                 .history_depth = 7,
                 .adaptive_history = true,
                 .history_preempt_min = 4},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts{40, 41, 42, 43};
  Prefill(prompts, &o);

  std::array<std::vector<std::int32_t>, 4> emitted;
  bool saw_preempt = false;
  bool saw_drafter = false;
  for (step_idx = 0; step_idx < 12; ++step_idx) {
    std::vector<en::DecodeWork> work;
    for (std::uint32_t s = 0; s < 4; ++s) {
      work.push_back({.slot = s, .history = history_[s], .left = 200, .greedy = true});
    }
    const auto rep = o.Step(work);
    for (std::uint32_t s = 0; s < 4; ++s) {
      const auto& out = rep.outcomes[s];
      ASSERT_FALSE(out.refusal) << out.refusal->what;
      if (out.history_proposed) saw_preempt = true;
      if (!out.drafts.empty()) saw_drafter = true;
      for (const std::int32_t tok : out.tokens) {
        history_[s].push_back(tok);
        emitted[s].push_back(tok);
      }
    }
  }
  EXPECT_TRUE(saw_preempt);
  EXPECT_TRUE(saw_drafter);
  for (std::uint32_t s = 0; s < 4; ++s) {
    ASSERT_GE(emitted[s].size(), 12U);
    for (std::size_t k = 0; k < emitted[s].size(); ++k) {
      EXPECT_EQ(emitted[s][k], target_tok(s, prompts[s] + 1U + static_cast<std::uint32_t>(k)))
          << "slot=" << s << " k=" << k;
    }
  }
}

TEST_F(DecodingTest4, HybridStochasticRejectionSamplingParityC4) {
  const auto target_tok = [](std::uint32_t slot, std::uint32_t pos) -> std::int32_t {
    return 2000 + static_cast<std::int32_t>(slot * 100U) +
           static_cast<std::int32_t>((pos * 29U + 7U) % 59U);
  };
  en::DrafterSpec mtp = Mtp(3);
  mtp.adaptive_ema = true;
  mtp.adaptive = false;

  int step_idx = 0;
  auto policy = Policy();
  policy.propose =
      [&](std::uint32_t slot, std::size_t, std::span<const std::byte>, std::uint32_t want,
          std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const std::uint32_t base = slots().positions(slot) + 1;
    std::vector<std::int32_t> out;
    for (std::uint32_t i = 0; i < want; ++i) {
      out.push_back((step_idx % 3 == 0) ? target_tok(slot, base + i) : 9999);
    }
    return out;
  };
  policy.history_propose = [&](std::uint32_t slot, std::span<const std::int32_t> history,
                               std::uint32_t want) -> std::vector<std::int32_t> {
    if (step_idx % 2 != 0) return {};
    const std::uint32_t n = std::min<std::uint32_t>(5U, want);
    const auto base = static_cast<std::uint32_t>(history.size());
    std::vector<std::int32_t> out;
    out.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
      out.push_back((i < 3U) ? target_tok(slot, base + i) : 8888);
    }
    return out;
  };
  policy.judge = [&](std::uint32_t slot, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    const std::uint32_t base = slots().positions(slot) + 1;
    en::Verdict v;
    v.keep = 1;
    v.tokens.push_back(target_tok(slot, base));
    for (std::size_t r = 1; r < verified.size(); ++r) {
      if (verified[r] != v.tokens.back()) break;
      ++v.keep;
      v.tokens.push_back(target_tok(slot, base + static_cast<std::uint32_t>(r)));
    }
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .row_invariant = false,
                 .history_depth = 7,
                 .adaptive_history = true,
                 .history_preempt_min = 4},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts{40, 41, 42, 43};
  Prefill(prompts, &o);

  std::array<std::vector<std::int32_t>, 4> emitted;
  bool saw_preempt = false;
  bool saw_drafter = false;
  for (step_idx = 0; step_idx < 12; ++step_idx) {
    std::vector<en::DecodeWork> work;
    for (std::uint32_t s = 0; s < 4; ++s) {
      work.push_back({.slot = s, .history = history_[s], .left = 200, .greedy = false});
    }
    const auto rep = o.Step(work);
    for (std::uint32_t s = 0; s < 4; ++s) {
      const auto& out = rep.outcomes[s];
      ASSERT_FALSE(out.refusal) << out.refusal->what;
      if (out.history_proposed) saw_preempt = true;
      if (!out.drafts.empty()) saw_drafter = true;
      for (const std::int32_t tok : out.tokens) {
        history_[s].push_back(tok);
        emitted[s].push_back(tok);
      }
    }
  }
  EXPECT_TRUE(saw_preempt);
  EXPECT_TRUE(saw_drafter);
  for (std::uint32_t s = 0; s < 4; ++s) {
    ASSERT_GE(emitted[s].size(), 12U);
    for (std::size_t k = 0; k < emitted[s].size(); ++k) {
      EXPECT_EQ(emitted[s][k], target_tok(s, prompts[s] + 1U + static_cast<std::uint32_t>(k)))
          << "slot=" << s << " k=" << k;
    }
  }
}

TEST_F(DecodingTest, HybridColdStartWideDrafterPreemptsImmediately) {
  // With a 5-row drafter and history_depth=7, default effective_preempt_min is 6.
  // Cold-start ema_history_ must start >= 6 so preemption fires immediately on step 1
  // (never deadlocked at drafterless initial_depth=4).
  auto mtp = Mtp(5);
  mtp.adaptive = false;
  mtp.adaptive_ema = false;

  en::DecodingPolicy policy = Policy();
  policy.history_propose = [](std::uint32_t, std::span<const std::int32_t>,
                              std::uint32_t want) -> std::vector<std::int32_t> {
    return std::vector<std::int32_t>(want, 77);
  };
  policy.judge = [&](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    en::Verdict v;
    v.keep = static_cast<std::uint32_t>(verified.size());
    for (std::size_t r = 1; r < verified.size(); ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(12);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 7,
                 .adaptive_history = true,
                 .history_preempt_min = 0},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);
  const std::array<en::DecodeWork, 1> work{
      en::DecodeWork{.slot = 0, .history = history_[0], .left = 200, .greedy = true}};
  const auto r0 = o.Step(work);
  ASSERT_FALSE(r0.outcomes[0].refusal) << r0.outcomes[0].refusal->what;
  EXPECT_TRUE(r0.outcomes[0].history_proposed);
  EXPECT_TRUE(r0.outcomes[0].drafts.empty());
  EXPECT_EQ(r0.outcomes[0].proposed.size(), 7U);
}

TEST_F(DecodingTest, HybridHistoryPauseTicksAndRecoversWhileDrafterRuns) {
  // After a bad history streak pauses ema_history_ (gamma=0) while the drafter
  // stays active, TickPaused must still advance during drafter steps and wake up at
  // probe_depth >= effective_preempt_min so preemption can fire again.
  auto mtp = Mtp(3);
  mtp.adaptive = false;
  mtp.adaptive_ema = false;

  bool accept_history = false;
  en::DecodingPolicy policy = Policy();
  policy.history_propose = [](std::uint32_t, std::span<const std::int32_t>,
                              std::uint32_t want) -> std::vector<std::int32_t> {
    return std::vector<std::int32_t>(want, 77);
  };
  policy.judge = [&](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    const bool is_hist = verified.size() > 1 && verified[1] == 77;
    if (is_hist && !accept_history) {
      return en::Verdict{.keep = 1U, .tokens = {11}};
    }
    en::Verdict v;
    v.keep = static_cast<std::uint32_t>(verified.size());
    for (std::size_t r = 1; r < verified.size(); ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(12);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 7,
                 .adaptive_history = true,
                 .history_preempt_min = 0},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);
  const auto step_one = [&]() {
    const std::array<en::DecodeWork, 1> work{
        en::DecodeWork{.slot = 0, .history = history_[0], .left = 200, .greedy = true}};
    return o.Step(work);
  };

  for (int i = 0; i < 6 && o.HistoryDraftDepth(0) != 0U; ++i) {
    const auto r = step_one();
    ASSERT_FALSE(r.outcomes[0].refusal) << r.outcomes[0].refusal->what;
    for (const auto tok : r.outcomes[0].tokens) history_[0].push_back(tok);
  }
  ASSERT_EQ(o.HistoryDraftDepth(0), 0U);

  accept_history = true;
  bool saw_drafter_while_paused = false;
  bool recovered_preempt = false;
  for (int i = 0; i < 24; ++i) {
    const auto r = step_one();
    ASSERT_FALSE(r.outcomes[0].refusal) << r.outcomes[0].refusal->what;
    for (const auto tok : r.outcomes[0].tokens) history_[0].push_back(tok);
    if (!r.outcomes[0].drafts.empty()) saw_drafter_while_paused = true;
    if (r.outcomes[0].history_proposed) {
      EXPECT_GE(r.outcomes[0].proposed.size(), 4U);
      recovered_preempt = true;
      break;
    }
  }
  EXPECT_TRUE(saw_drafter_while_paused);
  EXPECT_TRUE(recovered_preempt);
}

TEST_F(DecodingTest, HybridSuffixChainingExtendsDrafterWithHistory) {
  auto mtp = Mtp(3);
  mtp.adaptive_ema = true;
  mtp.adaptive = false;

  std::size_t verified_rows_seen = 0;
  std::vector<std::int32_t> chained_drafted_seen;
  auto policy = Policy();
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    std::vector<std::int32_t> out;
    for (std::uint32_t i = 0; i < want; ++i) out.push_back(100 + static_cast<std::int32_t>(i));
    return out;
  };
  policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (drafted.empty()) return {};  // no preemption at anchor
    chained_drafted_seen.assign(drafted.begin(), drafted.end());
    const std::size_t n = std::min<std::size_t>(4U, want);
    std::vector<std::int32_t> bonus;
    for (std::size_t i = 0; i < n; ++i) bonus.push_back(200 + static_cast<std::int32_t>(i));
    return {.tokens = std::move(bonus),
            .match_len = 12U,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  policy.judge = [&](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    verified_rows_seen = verified.size();
    en::Verdict v;
    v.keep = static_cast<std::uint32_t>(verified.size());
    for (std::size_t r = 1; r < verified.size(); ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(300);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 7,
                 .adaptive_history = true},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  const std::array<en::DecodeWork, 1> work{
      en::DecodeWork{.slot = 0, .history = history_[0], .left = 200, .greedy = true}};
  const auto rep = o.Step(work);
  ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
  EXPECT_FALSE(rep.outcomes[0].history_proposed);
  EXPECT_EQ(chained_drafted_seen.size(), 3U);
  EXPECT_EQ(verified_rows_seen, 8U);  // 1 anchor + 3 drafted + 4 chained
  EXPECT_EQ(rep.outcomes[0].proposed.size(), 7U);
  EXPECT_EQ(rep.outcomes[0].history_chained, 4U);
  EXPECT_EQ(rep.outcomes[0].kept, 8U);
  EXPECT_EQ(rep.outcomes[0].tokens.size(), 8U);
}

TEST_F(DecodingTest, HybridSuffixChainingIsolatedAccountingOnEarlyReject) {
  auto mtp = Mtp(3);
  mtp.adaptive_ema = true;
  mtp.adaptive = false;

  std::uint32_t accept_count = 1U;  // step 1: reject inside drafter's K=3 (1/3 accepted)
  auto policy = Policy();
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    return std::vector<std::int32_t>(want, 41);
  };
  policy.history_propose_match = [](std::uint32_t, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    if (drafted.empty()) return {};
    const std::size_t n = std::min<std::size_t>(5U, want);
    return {.tokens = std::vector<std::int32_t>(n, 82),
            .match_len = 12U,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  policy.judge = [&](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    const std::uint32_t acc =
        std::min<std::uint32_t>(accept_count, static_cast<std::uint32_t>(verified.size() - 1));
    en::Verdict v;
    v.keep = 1U + acc;
    for (std::uint32_t r = 0; r < acc; ++r) v.tokens.push_back(verified[1 + r]);
    v.tokens.push_back(99);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 7,
                 .adaptive_history = true},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  const auto step_one = [&]() {
    const std::array<en::DecodeWork, 1> work{
        en::DecodeWork{.slot = 0, .history = history_[0], .left = 200, .greedy = true}};
    auto rep = o.Step(work);
    EXPECT_FALSE(rep.outcomes[0].refusal);
    for (const std::int32_t tok : rep.outcomes[0].tokens) history_[0].push_back(tok);
    return rep;
  };

  // Step 1: accept 1 of 3 drafted tokens -> verifier never reached chained tail.
  const auto r1 = step_one();
  EXPECT_EQ(r1.outcomes[0].history_chained, 4U);
  EXPECT_EQ(o.ema_draft(0, 0).samples(), 1U);
  EXPECT_NEAR(o.ema_draft(0, 0).acceptance_ema(), 1.0 / 3.0, 1e-6);
  EXPECT_EQ(o.ema_history(0).samples(), 0U);  // NOT penalized!

  // Step 2: after step 1's 1/3 acceptance, ema_draft_ shrinks depth to 2.
  // Accept all 2 drafted + 2 of 5 chained tokens (snapped total 7) -> isolated accounting.
  accept_count = 4U;
  const auto r2 = step_one();
  EXPECT_EQ(r2.outcomes[0].drafts[0].proposed, 2U);
  EXPECT_EQ(r2.outcomes[0].history_chained, 5U);
  EXPECT_EQ(o.ema_draft(0, 0).samples(), 2U);
  EXPECT_GT(o.ema_draft(0, 0).acceptance_ema(), 1.0 / 3.0);
  EXPECT_EQ(o.ema_history(0).samples(), 1U);
  EXPECT_NEAR(o.ema_history(0).acceptance_ema(), 2.0 / 5.0, 1e-6);
}

TEST_F(DecodingTest, HybridSuffixChainingRespectsMatchLenGate) {
  auto mtp = Mtp(3);
  mtp.adaptive_ema = false;
  mtp.adaptive = false;

  std::size_t returned_match_len =
      11U;  // below high-acceptance / uncalibrated min_chain_match_len = 12
  auto policy = Policy();
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    return std::vector<std::int32_t>(want, 12);
  };
  policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (drafted.empty()) return {};
    return {.tokens = std::vector<std::int32_t>(std::min<std::size_t>(4U, want), 77),
            .match_len = returned_match_len,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 7,
                 .adaptive_history = false},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  const auto r_short = Unit(o, {0});
  ASSERT_FALSE(r_short.outcomes[0].refusal) << r_short.outcomes[0].refusal->what;
  EXPECT_EQ(r_short.outcomes[0].proposed.size(), 3U);
  EXPECT_EQ(r_short.outcomes[0].history_chained, 0U);

  returned_match_len = 12U;
  const auto r_long = Unit(o, {0});
  ASSERT_FALSE(r_long.outcomes[0].refusal) << r_long.outcomes[0].refusal->what;
  EXPECT_EQ(r_long.outcomes[0].proposed.size(), 7U);
  EXPECT_EQ(r_long.outcomes[0].history_chained, 4U);
}

TEST_F(DecodingTest, HybridPreemptionMatchLenAndCrossThreshold) {
  auto mtp = Mtp(3);
  mtp.adaptive_ema = false;
  mtp.adaptive = false;

  std::size_t match_len = 5U;
  auto source = llmp::execution::ProposalSource::kHistoryCopy;
  auto policy = Policy();
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    return std::vector<std::int32_t>(want, 15);
  };
  policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    return {.tokens = std::vector<std::int32_t>(std::min<std::size_t>(7U, want), 66),
            .match_len = match_len,
            .source = source};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 7,
                 .adaptive_history = false,
                 .history_preempt_min = 4},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  // Uncalibrated / high-acceptance drafter requires match_len >= 12 for both
  // own and cross history preemption.
  match_len = 11U;
  source = llmp::execution::ProposalSource::kHistoryCopy;
  const auto r_own5 = Unit(o, {0});
  ASSERT_FALSE(r_own5.outcomes[0].refusal);
  EXPECT_FALSE(r_own5.outcomes[0].history_proposed);

  match_len = 12U;
  const auto r_own6 = Unit(o, {0});
  ASSERT_FALSE(r_own6.outcomes[0].refusal);
  EXPECT_TRUE(r_own6.outcomes[0].history_proposed);
  EXPECT_TRUE(r_own6.outcomes[0].drafts.empty());

  match_len = 11U;
  source = llmp::execution::ProposalSource::kCrossHistory;
  const auto r_cross7 = Unit(o, {0});
  ASSERT_FALSE(r_cross7.outcomes[0].refusal);
  EXPECT_FALSE(r_cross7.outcomes[0].history_proposed);

  match_len = 12U;
  const auto r_cross8 = Unit(o, {0});
  ASSERT_FALSE(r_cross8.outcomes[0].refusal);
  EXPECT_TRUE(r_cross8.outcomes[0].history_proposed);
  EXPECT_TRUE(r_cross8.outcomes[0].drafts.empty());
}

TEST_F(DecodingTest, HybridSuffixChainingStochasticAndGreedyParity) {
  const auto target_tok = [](std::uint32_t pos) -> std::int32_t {
    return 500 + static_cast<std::int32_t>((pos * 13U + 5U) % 41U);
  };
  for (const bool greedy : {true, false}) {
    auto mtp = Mtp(3);
    mtp.adaptive_ema = true;
    mtp.adaptive = false;

    std::uint32_t last_draft_base = 0;
    std::uint32_t draft_pass_offset = 0;
    auto policy = Policy();
    policy.propose =
        [&](std::uint32_t slot, std::size_t, std::span<const std::byte>, std::uint32_t want,
            std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
      const std::uint32_t base = slots().positions(slot) + 1;
      if (base != last_draft_base) {
        last_draft_base = base;
        draft_pass_offset = 0;
      }
      std::vector<std::int32_t> out;
      for (std::uint32_t i = 0; i < want; ++i) {
        out.push_back(target_tok(base + draft_pass_offset++));
      }
      return out;
    };
    policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t> history,
                                       std::span<const std::int32_t> drafted, std::size_t want,
                                       std::size_t, std::size_t) -> en::HistoryProposal {
      if (drafted.empty()) return {};
      const auto base = static_cast<std::uint32_t>(history.size() + drafted.size());
      const std::size_t n = std::min<std::size_t>(4U, want);
      std::vector<std::int32_t> bonus;
      for (std::size_t i = 0; i < n; ++i) {
        bonus.push_back(i < 2U ? target_tok(base + static_cast<std::uint32_t>(i)) : 9999);
      }
      return {.tokens = std::move(bonus),
              .match_len = 12U,
              .source = llmp::execution::ProposalSource::kHistoryCopy};
    };
    policy.judge = [&](std::uint32_t slot, std::uint32_t, std::span<const std::int32_t> verified,
                       std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
      const std::uint32_t base = slots().positions(slot) + 1;
      en::Verdict v;
      v.keep = 1;
      v.tokens.push_back(target_tok(base));
      for (std::size_t r = 1; r < verified.size(); ++r) {
        if (verified[r] != v.tokens.back()) break;
        ++v.keep;
        v.tokens.push_back(target_tok(base + static_cast<std::uint32_t>(r)));
      }
      return v;
    };

    auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                   .drafters = {mtp},
                   .row_invariant = greedy,
                   .history_depth = 7,
                   .adaptive_history = true},
                  std::move(policy));
    const std::array<std::uint32_t, 1> prompts{24};
    Prefill(prompts, &o);

    std::vector<std::int32_t> emitted;
    bool saw_chained = false;
    for (int step = 0; step < 6; ++step) {
      const std::array<en::DecodeWork, 1> work{
          en::DecodeWork{.slot = 0, .history = history_[0], .left = 200, .greedy = greedy}};
      const auto rep = o.Step(work);
      ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
      if (rep.outcomes[0].history_chained > 0) saw_chained = true;
      for (const std::int32_t tok : rep.outcomes[0].tokens) {
        history_[0].push_back(tok);
        emitted.push_back(tok);
      }
    }
    EXPECT_TRUE(saw_chained);
    ASSERT_GE(emitted.size(), 18U);
    for (std::size_t k = 0; k < emitted.size(); ++k) {
      EXPECT_EQ(emitted[k], target_tok(prompts[0] + 1U + static_cast<std::uint32_t>(k)))
          << "greedy=" << greedy << " k=" << k;
    }
    ASSERT_TRUE(slots().Clear(0));
  }
}

class DenseVerifyDecodingTest : public DecodingTest {
 protected:
  std::uint32_t MaxVerifyRows() const override { return 16; }
};

TEST_F(DenseVerifyDecodingTest, DenseHistoryDepth15RampsUpSmoothlyOnHighAcceptance) {
  // Drafterless model with H = 15 (verify_rows = 16): cold start begins at
  // depth 7 and fast-ramps 7 -> 11 -> 15 in 2 steps on 100%-keep streaks.
  en::DecodingPolicy policy = Policy();
  policy.history_propose = [](std::uint32_t, std::span<const std::int32_t>,
                              std::uint32_t want) -> std::vector<std::int32_t> {
    std::vector<std::int32_t> out;
    out.reserve(want);
    for (std::uint32_t i = 0; i < want; ++i) out.push_back(50 + static_cast<std::int32_t>(i));
    return out;
  };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    en::Verdict v;
    v.keep = static_cast<std::uint32_t>(verified.size());
    for (std::size_t r = 1; r < verified.size(); ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(99);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {},
                 .history_depth = 15,
                 .adaptive_history = true},
                std::move(policy));
  EXPECT_EQ(o.mode().verify_rows(), 16U);
  EXPECT_EQ(o.HistoryDraftDepth(0), 7U);

  const std::array<std::uint32_t, 1> prompts{16};
  Prefill(prompts, &o);

  const auto run_one = [&]() {
    const std::array<en::DecodeWork, 1> work{
        en::DecodeWork{.slot = 0, .history = history_[0], .left = 400, .greedy = true}};
    const auto rep = o.Step(work);
    EXPECT_FALSE(rep.outcomes[0].refusal);
    EXPECT_TRUE(rep.outcomes[0].history_proposed);
    for (const std::int32_t tok : rep.outcomes[0].tokens) history_[0].push_back(tok);
    return rep.outcomes[0].proposed.size();
  };
  EXPECT_EQ(run_one(), 7U);
  EXPECT_EQ(o.HistoryDraftDepth(0), 15U);
  EXPECT_EQ(run_one(), 15U);
}

TEST_F(DenseVerifyDecodingTest, ColdStartBlockDrafterPreemptsAtAvail4AndGeometricPriorBootstraps) {
  auto block = Block(7);
  block.anchor_row = true;
  block.point_mass = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;

  std::size_t avail = 3U;
  std::size_t match_len = 8U;
  auto policy = Policy();
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    return std::vector<std::int32_t>(want, 15);
  };
  policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    return {.tokens = std::vector<std::int32_t>(std::min(avail, want), 77),
            .match_len = match_len,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .history_depth = 15,
                 .adaptive_history = true,
                 .history_preempt_min = 0},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  // Cold-start kBlock (drafter_max_rows = 7): EffectiveHistoryPreemptMin == 7.
  // avail = 6 does NOT preempt; avail = 7 DOES preempt immediately!
  avail = 6U;
  const auto r6 = Unit(o, {0});
  ASSERT_FALSE(r6.outcomes[0].refusal);
  EXPECT_FALSE(r6.outcomes[0].history_proposed);
  EXPECT_FALSE(r6.outcomes[0].drafts.empty());

  avail = 7U;
  const auto r7 = Unit(o, {0});
  ASSERT_FALSE(r7.outcomes[0].refusal);
  EXPECT_TRUE(r7.outcomes[0].history_proposed);
  EXPECT_TRUE(r7.outcomes[0].drafts.empty());
  EXPECT_EQ(r7.outcomes[0].proposed.size(), 7U);

  // Train drafter profile with high acceptance so VerifyWidthSelector's best_w == 7 (> 3),
  // then calibrate VerifyWidthSelector using ObserveVerifyOnlyCost (no w == 0 needed!).
  llmp::execution::AcceptanceProfile strong_drafter;
  for (int i = 0; i < 10; ++i) {
    strong_drafter.Observe(llmp::execution::ProposalSource::kLearnedDrafter, 7U, 7U);
  }
  o.ObserveVerifyCost(1U, 32U, 1U, 22.0);
  o.ObserveVerifyCost(1U, 32U, 3U, 24.0);
  o.ObserveVerifyCost(1U, 32U, 7U, 28.0);      // c0 = 21.0, c1 = 1.0
  o.ObserveVerifyOnlyCost(1U, 32U, 7U, 12.0);  // plain_ms = 5.0
  ASSERT_TRUE(o.verify_width().CostModel(1U, 0U).calibrated);
  ASSERT_TRUE(o.verify_width().CostModel(1U, 0U).plain_calibrated);
  ASSERT_EQ(o.depth(0, 0).profile().Steps(llmp::execution::ProposalSource::kHistoryCopy), 0U);

  // When best_w == 0 (untrained drafter worse than plain_ms = 10), avail = 5
  // snaps to 3 (>= 3) and preempts via the geometric prior!
  avail = 5U;
  match_len = 12U;
  const auto r_low_best = Unit(o, {0});
  ASSERT_FALSE(r_low_best.outcomes[0].refusal);
  EXPECT_TRUE(r_low_best.outcomes[0].history_proposed);
  EXPECT_EQ(r_low_best.outcomes[0].proposed.size(), 3U);

  // With strong drafter acceptance (best_w == 7 > 3), avail = 7 preempts via
  // geometric prior when verify_only_ms (17) beats drafter_ms (28).
  avail = 7U;
  match_len = 12U;
  const auto r_geo = Unit(o, {0});
  ASSERT_FALSE(r_geo.outcomes[0].refusal);
  EXPECT_TRUE(r_geo.outcomes[0].history_proposed);
  EXPECT_TRUE(r_geo.outcomes[0].drafts.empty());
  EXPECT_EQ(r_geo.outcomes[0].proposed.size(), 7U);
}

TEST_F(DenseVerifyDecodingTest, PrefixRollbackTailSpliceRecoversWideBlockDrafter) {
  auto block = Block(7);
  block.anchor_row = true;
  block.point_mass = true;
  block.draft_before_limit = true;

  std::size_t trimmed_to = 0U;
  auto policy = Policy();
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    std::vector<std::int32_t> out;
    out.reserve(want);
    for (std::uint32_t i = 0; i < want; ++i) {
      out.push_back(i < 3U ? (100 + static_cast<std::int32_t>(i)) : 999);
    }
    return out;
  };
  policy.history_propose_match = [](std::uint32_t, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    // No anchor-only match and full 7-token noisy tail fails to match;
    // prefix K_pre = 3 matches with match_len = 12 and supplies 12 tokens.
    if (drafted.size() == 3U) {
      return {.tokens = std::vector<std::int32_t>(std::min<std::size_t>(12U, want), 200),
              .match_len = 12U,
              .source = llmp::execution::ProposalSource::kHistoryCopy};
    }
    return {};
  };
  policy.trim_drafts = [&](std::uint32_t, std::size_t keep) { trimmed_to = keep; };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    en::Verdict v;
    v.keep = static_cast<std::uint32_t>(verified.size());
    for (std::size_t r = 1; r < verified.size(); ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(250);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .history_depth = 15,
                 .adaptive_history = false},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  const std::array<en::DecodeWork, 1> work{
      en::DecodeWork{.slot = 0, .history = history_[0], .left = 200, .greedy = true}};
  const auto rep = o.Step(work);
  ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
  EXPECT_FALSE(rep.outcomes[0].history_proposed);
  EXPECT_EQ(trimmed_to, 3U);
  EXPECT_EQ(rep.outcomes[0].proposed.size(), 15U);
  EXPECT_EQ(rep.outcomes[0].history_chained, 12U);
  EXPECT_EQ(rep.outcomes[0].proposed[0], 100);
  EXPECT_EQ(rep.outcomes[0].proposed[2], 102);
  EXPECT_EQ(rep.outcomes[0].proposed[3], 200);
  EXPECT_EQ(rep.outcomes[0].kept, 16U);
}

TEST_F(DenseVerifyDecodingTest, PrefixRollbackTailSpliceSkippedForHostSampledWave) {
  auto block = Block(7);
  block.anchor_row = true;
  block.point_mass = true;
  block.draft_before_limit = true;

  std::size_t trimmed_to = 0U;
  bool rollback_probed = false;
  auto policy = Policy();
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    std::vector<std::int32_t> out;
    out.reserve(want);
    for (std::uint32_t i = 0; i < want; ++i) {
      out.push_back(i < 3U ? (100 + static_cast<std::int32_t>(i)) : 999);
    }
    return out;
  };
  policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (drafted.size() == 3U) {
      rollback_probed = true;
      return {.tokens = std::vector<std::int32_t>(std::min<std::size_t>(12U, want), 200),
              .match_len = 8U,
              .source = llmp::execution::ProposalSource::kHistoryCopy};
    }
    return {};
  };
  policy.trim_drafts = [&](std::uint32_t, std::size_t keep) { trimmed_to = keep; };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    en::Verdict v;
    v.keep = static_cast<std::uint32_t>(verified.size());
    for (std::size_t r = 1; r < verified.size(); ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(250);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .history_depth = 15,
                 .adaptive_history = false},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  // Host-sampled wave (!greedy && sample.empty()) must never condition tail
  // replacement on whether the drafted tail matched history.
  const std::array<en::DecodeWork, 1> work{
      en::DecodeWork{.slot = 0, .history = history_[0], .left = 200, .greedy = false}};
  const auto rep = o.Step(work);
  ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
  EXPECT_FALSE(rollback_probed);
  EXPECT_EQ(trimmed_to, 0U);
  EXPECT_EQ(rep.outcomes[0].proposed.size(), 7U);
  EXPECT_EQ(rep.outcomes[0].history_chained, 0U);
  EXPECT_EQ(rep.outcomes[0].proposed[3], 999);
}

TEST_F(DenseVerifyDecodingTest, MoeStepUpGateClampsMediumMatchesAndAllowsHighConfidence) {
  std::size_t avail = 9U;
  std::size_t match_len = 12U;
  auto source = llmp::execution::ProposalSource::kHistoryCopy;

  auto policy = Policy();
  policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    return {.tokens = std::vector<std::int32_t>(std::min(avail, want), 77),
            .match_len = match_len,
            .source = source};
  };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    en::Verdict v;
    v.keep = static_cast<std::uint32_t>(verified.size());
    for (std::size_t r = 1; r < verified.size(); ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(88);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {},
                 .history_depth = 15,
                 .adaptive_history = false,
                 .is_moe = true},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{16};
  Prefill(prompts, &o);

  // avail = 9 (< 10) is clamped to 7 on MoE so we don't jump into M = 16 for 8-9 drafts.
  avail = 9U;
  match_len = 12U;
  const auto r9 = Unit(o, {0});
  ASSERT_FALSE(r9.outcomes[0].refusal);
  EXPECT_EQ(r9.outcomes[0].proposed.size(), 7U);

  // avail = 12, match_len = 10 with greedy=true passes MoE step-up gate and
  // keeps all 12 proposals (padded to 16-row canonical verify graph).
  avail = 12U;
  match_len = 10U;
  const std::array<en::DecodeWork, 1> greedy_work{
      en::DecodeWork{.slot = 0, .history = history_[0], .left = 200, .greedy = true}};
  const auto r12 = o.Step(greedy_work);
  ASSERT_FALSE(r12.outcomes[0].refusal);
  EXPECT_EQ(r12.outcomes[0].proposed.size(), 12U);
  for (const std::int32_t tok : r12.outcomes[0].tokens) history_[0].push_back(tok);

  // kCrossHistory with match_len = 9 (< 10) is clamped to 7.
  avail = 12U;
  match_len = 9U;
  source = llmp::execution::ProposalSource::kCrossHistory;
  const auto r_cross9 = Unit(o, {0});
  ASSERT_FALSE(r_cross9.outcomes[0].refusal);
  EXPECT_EQ(r_cross9.outcomes[0].proposed.size(), 7U);
}

TEST_F(DenseVerifyDecodingTest, PartialHistoryPricesResidualDraftAndJointVerify) {
  auto block = Block(3);
  block.adaptive_verify = true;
  block.adaptive_verify_allow_plain = false;
  auto policy = Policy();
  policy.history_propose_match = [](std::uint32_t slot, std::span<const std::int32_t> history,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    if (slot != 1U || !drafted.empty()) return {};
    en::HistoryProposal hit{.match_len = 16U};
    for (std::size_t i = 0; i < want; ++i)
      hit.tokens.push_back(history.back() + static_cast<std::int32_t>(i + 1U));
    return hit;
  };
  auto o =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {block}, .history_depth = 7},
           std::move(policy));
  const std::array<std::uint32_t, 2> prompts{32, 32};
  Prefill(prompts, &o);
  accept_ = {7U, 7U};
  for (const auto c : {1U, 2U}) {
    o.ObserveVerifyCost(c, 32U, 0U, 10.0);
    for (auto b : {1U, 2U, 3U}) o.ObserveVerifyCost(c, 32U, b, (c == 1U ? 100.0 : 14.0) + b);
  }
  o.ObserveVerifyOnlyCost(2U, 32U, 7U, 14.0);
  // Slot 0 misses first. A costly solo drafter makes the split lose.
  const auto expensive = Unit(o, {0, 1});
  for (const auto& out : expensive.outcomes) {
    ASSERT_FALSE(out.refusal);
    EXPECT_FALSE(out.history_proposed);
    EXPECT_FALSE(out.drafts.empty());
  }
  for (int i = 0; i < 40; ++i)
    for (auto b : {1U, 2U, 3U}) o.ObserveVerifyCost(1U, 32U, b, 11.0 + b);
  const auto cheap = Unit(o, {0, 1});
  ASSERT_FALSE(cheap.outcomes[0].refusal);
  ASSERT_FALSE(cheap.outcomes[1].refusal);
  EXPECT_FALSE(cheap.outcomes[0].history_proposed);
  EXPECT_FALSE(cheap.outcomes[0].drafts.empty());
  EXPECT_TRUE(cheap.outcomes[1].history_proposed);
  EXPECT_TRUE(cheap.outcomes[1].drafts.empty());
  EXPECT_EQ(cheap.outcomes[1].proposed.size(), 7U);
  for (const auto& h : history_)
    for (std::size_t i = 0; i < h.size(); ++i) EXPECT_EQ(h[i], Truth(static_cast<std::int64_t>(i)));
}

TEST_F(DenseVerifyDecodingTest, AutoregressiveSplitChargesResidualDepth) {
  auto mtp = Mtp(3);
  mtp.adaptive_verify = true;
  mtp.adaptive_verify_allow_plain = false;
  auto policy = Policy();
  policy.history_propose_match = [](std::uint32_t slot, std::span<const std::int32_t> history,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    if (slot != 1U || !drafted.empty()) return {};
    en::HistoryProposal hit{.match_len = 16U};
    for (std::size_t i = 0; i < want; ++i)
      hit.tokens.push_back(history.back() + static_cast<std::int32_t>(i + 1U));
    return hit;
  };
  auto o =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {mtp}, .history_depth = 7},
           std::move(policy));
  Prefill(std::array<std::uint32_t, 2>{32, 32}, &o);
  accept_ = {7U, 7U};
  for (auto c : {1U, 2U}) {
    o.ObserveVerifyCost(c, 32U, 0U, 10.0);
    for (auto b : {1U, 2U, 3U}) o.ObserveVerifyCost(c, 32U, b, 10.0 + b * (c == 1U ? 20.0 : 3.0));
  }
  o.ObserveVerifyOnlyCost(1U, 32U, 3U, 11.0);
  o.ObserveVerifyOnlyCost(2U, 32U, 7U, 12.0);
  // Both intercepts equal plain. Only the slope exposes the expensive solo draft.
  for (bool cheap : {false, true}) {
    if (cheap)
      for (int n = 0; n < 60; ++n)
        for (auto b : {1U, 2U, 3U}) o.ObserveVerifyCost(1U, 32U, b, 10.0 + b);
    const auto rep = Unit(o, {0, 1});
    for (const auto& out : rep.outcomes) ASSERT_FALSE(out.refusal);
    EXPECT_FALSE(rep.outcomes[0].drafts.empty());
    EXPECT_EQ(rep.outcomes[1].history_proposed, cheap);
    EXPECT_EQ(rep.outcomes[1].drafts.empty(), cheap);
  }
}

TEST_F(DenseVerifyDecodingTest, TrimmedNeuralPrefixChainsOnlyWithinVerifyBudget) {
  auto mtp = Mtp(7);
  mtp.adaptive_verify = true;
  mtp.adaptive_verify_allow_plain = false;
  llmp::execution::AcceptanceProfile prof;
  for (int i = 0; i < 40; ++i)
    prof.Observe(llmp::execution::ProposalSource::kLearnedDrafter, 7U, 3U);
  auto policy = Policy();
  policy.profile = [&](std::uint32_t, std::size_t) { return &prof; };
  std::uint32_t neural_kept = 0;
  policy.observe = [&](std::uint32_t, std::size_t, std::uint32_t, std::uint32_t kept, bool) {
    neural_kept = kept;
  };
  policy.history_propose_match = [](std::uint32_t, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    if (drafted.empty()) return {};
    EXPECT_EQ(drafted.size(), 3U);
    EXPECT_EQ(want, 4U);
    en::HistoryProposal hit{.match_len = 16U};
    for (int i = 1; i <= 12; ++i) hit.tokens.push_back(drafted.back() + i);
    return hit;
  };
  auto o =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {mtp}, .history_depth = 7},
           std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);
  accept_ = {7U};
  o.ObserveVerifyCost(1U, 32U, 0U, 10.0);
  for (auto b : {1U, 2U, 3U, 7U}) o.ObserveVerifyCost(1U, 32U, b, 12.0 + b);
  o.ObserveVerifyOnlyCost(1U, 32U, 3U, 12.0);
  o.ObserveVerifyOnlyCost(1U, 32U, 7U, 14.0);
  const auto rep = Unit(o, {0});
  const auto& out = rep.outcomes[0];
  ASSERT_FALSE(out.refusal);
  EXPECT_EQ(out.history_chained, 4U);
  EXPECT_EQ(out.verified_rows, 8U);
  EXPECT_EQ(neural_kept, 4U);
  ASSERT_EQ(out.tokens.size(), 8U);
  for (int i = 0; i < 8; ++i) EXPECT_EQ(out.tokens[static_cast<std::size_t>(i)], Truth(33 + i));
}

TEST_F(DenseVerifyDecodingTest, UncalibratedC2KeepsBothDrafters) {
  auto mtp = Mtp(3);
  mtp.adaptive = false;
  mtp.adaptive_ema = false;

  std::array<std::size_t, 2> judged_row_counts{0U, 0U};
  std::array<std::uint32_t, 2> verify_wave_rows{0U, 0U};
  auto policy = Policy();
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    return std::vector<std::int32_t>(want, 33);
  };
  policy.history_propose_match = [](std::uint32_t slot, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    if (slot == 0U) {
      return {.tokens = std::vector<std::int32_t>(std::min<std::size_t>(7U, want), 77),
              .match_len = 12U,
              .source = llmp::execution::ProposalSource::kHistoryCopy};
    }
    return {};
  };
  policy.judge = [&](std::uint32_t slot, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    judged_row_counts[slot] = verified.size();
    return en::Verdict{.keep = 1U, .tokens = {11}};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 15,
                 .adaptive_history = false},
                std::move(policy));
  const std::array<std::uint32_t, 2> prompts{32, 32};
  Prefill(prompts, &o);

  const std::array<en::DecodeWork, 2> work{
      en::DecodeWork{.slot = 0, .history = history_[0], .left = 200, .greedy = true},
      en::DecodeWork{.slot = 1, .history = history_[1], .left = 200, .greedy = true}};
  const auto rep = o.Step(
      work, [&](std::span<const en::PendingWork> pending, std::span<const en::SegmentWork> segments,
                const en::WaveReadback& readback) {
        for (const auto& p : pending) verify_wave_rows[p.slot] = p.rows;
        return en::RunWave(*runner_, *composer_, pending, segments, /*advance=*/false, {}, {}, {},
                           readback);
      });
  ASSERT_FALSE(rep.outcomes[0].refusal) << rep.outcomes[0].refusal->what;
  ASSERT_FALSE(rep.outcomes[1].refusal) << rep.outcomes[1].refusal->what;

  // Without residual cost data slot 0 stays on the drafter in
  // lockstep with slot 1 instead of shattering kDraft into a w = 1 wave.
  EXPECT_FALSE(rep.outcomes[0].history_proposed);
  EXPECT_FALSE(rep.outcomes[0].drafts.empty());
  EXPECT_EQ(rep.outcomes[0].proposed.size(), 3U);

  EXPECT_FALSE(rep.outcomes[1].history_proposed);
  EXPECT_FALSE(rep.outcomes[1].drafts.empty());
  EXPECT_EQ(rep.outcomes[1].proposed.size(), 3U);

  EXPECT_EQ(verify_wave_rows[0], 4U);
  EXPECT_EQ(verify_wave_rows[1], 4U);
  EXPECT_EQ(judged_row_counts[0], 4U);
  EXPECT_EQ(judged_row_counts[1], 4U);
}

TEST_F(DenseVerifyDecodingTest, CanonicalHistorySnappingAndGreedyPad16) {
  std::size_t avail = 0U;
  std::uint32_t verify_wave_rows = 0U;
  std::size_t judged_rows_seen = 0U;
  auto policy = Policy();
  policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    return {.tokens = std::vector<std::int32_t>(std::min(avail, want), 77),
            .match_len = 12U,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  policy.judge = [&](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    judged_rows_seen = verified.size();
    return en::Verdict{.keep = 1U, .tokens = {11}};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {},
                 .history_depth = 15,
                 .adaptive_history = false},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{16};
  Prefill(prompts, &o);

  const auto run_case = [&](std::size_t given_avail, std::uint32_t left, bool greedy) {
    avail = given_avail;
    verify_wave_rows = 0U;
    judged_rows_seen = 0U;
    const std::array<en::DecodeWork, 1> work{
        en::DecodeWork{.slot = 0, .history = history_[0], .left = left, .greedy = greedy}};
    const auto rep = o.Step(
        work, [&](std::span<const en::PendingWork> pending,
                  std::span<const en::SegmentWork> segments, const en::WaveReadback& readback) {
          verify_wave_rows = pending[0].rows;
          return en::RunWave(*runner_, *composer_, pending, segments, /*advance=*/false, {}, {}, {},
                             readback);
        });
    EXPECT_FALSE(rep.outcomes[0].refusal);
    for (const std::int32_t tok : rep.outcomes[0].tokens) history_[0].push_back(tok);
    return rep.outcomes[0].proposed.size();
  };

  // Canonical down-snapping: 2 -> 1 (2 rows), 5 -> 3 (4 rows), 9 -> 7 (8 rows).
  EXPECT_EQ(run_case(2U, 200U, true), 1U);
  EXPECT_EQ(verify_wave_rows, 2U);
  EXPECT_EQ(judged_rows_seen, 2U);

  EXPECT_EQ(run_case(5U, 200U, true), 3U);
  EXPECT_EQ(verify_wave_rows, 4U);
  EXPECT_EQ(judged_rows_seen, 4U);

  EXPECT_EQ(run_case(9U, 200U, true), 7U);
  EXPECT_EQ(verify_wave_rows, 8U);
  EXPECT_EQ(judged_rows_seen, 8U);

  // Reply-end boundary: left = 11 caps avail to 10, cannot pad to 16 (left < 16),
  // so it down-snaps to 7 drafts (8 rows, zero un-prewarmed 11-row verify!).
  EXPECT_EQ(run_case(15U, 11U, true), 7U);
  EXPECT_EQ(verify_wave_rows, 8U);
  EXPECT_EQ(judged_rows_seen, 8U);

  // C = 1 greedy 10..14 -> pad verify_wave_rows to 16, keep proposed unpadded,
  // and slice judge_limit back to 1 + proposed.size()!
  EXPECT_EQ(run_case(12U, 200U, true), 12U);
  EXPECT_EQ(verify_wave_rows, 16U);
  EXPECT_EQ(judged_rows_seen, 13U);

  // Non-greedy 12 cannot pad to 16 -> down-snaps to 7 drafts (8 rows).
  EXPECT_EQ(run_case(12U, 200U, false), 7U);
  EXPECT_EQ(verify_wave_rows, 8U);
  EXPECT_EQ(judged_rows_seen, 8U);
}

TEST_F(DenseVerifyDecodingTest, CostCalibratedPreemptionHysteresisAndSuffixBonusFloor) {
  auto block = Block(7);
  block.anchor_row = true;
  block.point_mass = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;

  std::size_t avail = 7U;
  std::size_t chain_tokens = 1U;
  std::size_t chain_match = 10U;
  llmp::execution::AcceptanceProfile prof;
  // Train drafter acceptance so best_w == 7 (full 7/7 acceptance).
  for (int i = 0; i < 10; ++i) {
    prof.Observe(llmp::execution::ProposalSource::kLearnedDrafter, 7U, 7U);
    prof.Observe(llmp::execution::ProposalSource::kHistoryCopy, 7U, 7U);
  }

  auto policy = Policy();
  policy.profile = [&](std::uint32_t, std::size_t) { return &prof; };
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    return std::vector<std::int32_t>(want, 15);
  };
  policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (drafted.empty()) {
      return {.tokens = std::vector<std::int32_t>(std::min(avail, want), 77),
              .match_len = 12U,
              .source = llmp::execution::ProposalSource::kHistoryCopy};
    }
    return {.tokens = std::vector<std::int32_t>(std::min(chain_tokens, want), 88),
            .match_len = chain_match,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .history_depth = 15,
                 .adaptive_history = false,
                 .history_preempt_min = 0},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  // Calibrate costs so verify_only_ms (20.2 + 1*7 = 27.2) is only ~2.9% faster
  // than drafter_ms (21.0 + 1*7 = 28.0) at equal expected tokens:
  // within the 5% hysteresis margin -> must NOT preempt!
  o.ObserveVerifyCost(1U, 32U, 1U, 22.0);
  o.ObserveVerifyCost(1U, 32U, 3U, 24.0);
  o.ObserveVerifyCost(1U, 32U, 7U, 28.0);      // c0 = 21.0, c1 = 1.0
  o.ObserveVerifyOnlyCost(1U, 32U, 7U, 27.2);  // plain_ms = 20.2 (~2.9% faster)
  ASSERT_TRUE(o.verify_width().CostModel(1U, 0U).calibrated);
  ASSERT_TRUE(o.verify_width().CostModel(1U, 0U).plain_calibrated);

  // With best_w == 7 (> 3), avail = 5 (< 7) must NOT preempt kBlock even when
  // verify_only_ms is much faster!
  avail = 5U;
  chain_tokens = 0U;
  const auto r_floor = Unit(o, {0});
  ASSERT_FALSE(r_floor.outcomes[0].refusal);
  EXPECT_FALSE(r_floor.outcomes[0].history_proposed);
  EXPECT_FALSE(r_floor.outcomes[0].drafts.empty());

  avail = 7U;
  chain_tokens = 1U;  // B = 1 < 2 -> suffix chaining must NOT widen!
  const auto r_hyst = Unit(o, {0});
  ASSERT_FALSE(r_hyst.outcomes[0].refusal);
  EXPECT_FALSE(r_hyst.outcomes[0].history_proposed);
  EXPECT_FALSE(r_hyst.outcomes[0].drafts.empty());
  EXPECT_EQ(r_hyst.outcomes[0].history_chained, 0U);

  // Prefix-Rollback requires K_pre + B >= 15 (never trades 7-token DFlash2 for 8).
  chain_tokens = 6U;  // K_pre(3) + 6 = 9 < 15 -> must NOT roll back!
  const auto r_no_rb = Unit(o, {0});
  ASSERT_FALSE(r_no_rb.outcomes[0].refusal);
  EXPECT_EQ(r_no_rb.outcomes[0].proposed.size(), 7U);
  EXPECT_EQ(r_no_rb.outcomes[0].history_chained, 0U);
}

TEST_F(DenseVerifyDecodingTest, BlockDrafterPreemptRequiresMatchLen8AndStep1ProfileTransition) {
  auto block = Block(7);
  block.anchor_row = true;
  block.point_mass = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;

  std::size_t match_len = 7U;
  std::size_t seen_preempt_min_own = 0U;
  std::size_t seen_preempt_min_cross = 0U;
  std::size_t seen_chain_min_own = 0U;
  std::size_t seen_rollback_min_own = 0U;
  std::uint32_t judge_keep_tokens = 1U;  // 0 accepted drafts (only anchor kept)

  llmp::execution::AcceptanceProfile prof;
  for (int i = 0; i < 10; ++i) {
    prof.Observe(llmp::execution::ProposalSource::kLearnedDrafter, 7U, 7U);
  }

  auto policy = Policy();
  policy.profile = [&](std::uint32_t, std::size_t) { return &prof; };
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    return std::vector<std::int32_t>(want, 15);
  };
  policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t min_match_own,
                                     std::size_t min_match_cross) -> en::HistoryProposal {
    if (drafted.empty()) {
      seen_preempt_min_own = min_match_own;
      seen_preempt_min_cross = min_match_cross;
      return {.tokens = std::vector<std::int32_t>(std::min<std::size_t>(7U, want), 77),
              .match_len = match_len,
              .source = llmp::execution::ProposalSource::kHistoryCopy};
    }
    if (drafted.size() == 7U) {
      seen_chain_min_own = min_match_own;
    } else if (drafted.size() == 3U) {
      seen_rollback_min_own = min_match_own;
    }
    return {};
  };
  policy.judge = [&](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    const std::uint32_t keep =
        std::min<std::uint32_t>(judge_keep_tokens, static_cast<std::uint32_t>(verified.size()));
    en::Verdict v;
    v.keep = keep;
    for (std::uint32_t r = 1; r < keep; ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(99);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .history_depth = 15,
                 .adaptive_history = true,
                 .history_preempt_min = 0},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  o.ObserveVerifyCost(1U, 32U, 1U, 22.0);
  o.ObserveVerifyCost(1U, 32U, 3U, 24.0);
  o.ObserveVerifyCost(1U, 32U, 7U, 28.0);      // c0 = 21.0, c1 = 1.0
  o.ObserveVerifyOnlyCost(1U, 32U, 7U, 12.0);  // plain_ms = 5.0

  // Uncalibrated / high-acceptance kBlock requires match_len >= 12 (11 is rejected).
  // Use greedy=true so the greedy-only prefix-rollback probe is also exercised.
  match_len = 11U;
  const std::array<en::DecodeWork, 1> greedy_r7{
      en::DecodeWork{.slot = 0, .history = history_[0], .left = kAll, .greedy = true}};
  const auto r7 = o.Step(greedy_r7);
  ASSERT_FALSE(r7.outcomes[0].refusal);
  for (const std::int32_t tok : r7.outcomes[0].tokens) history_[0].push_back(tok);
  EXPECT_FALSE(r7.outcomes[0].history_proposed);
  EXPECT_EQ(seen_preempt_min_own, 12U);
  EXPECT_EQ(seen_preempt_min_cross, 12U);
  EXPECT_EQ(seen_chain_min_own, 12U);
  EXPECT_EQ(seen_rollback_min_own, 12U);

  // match_len == 12 preempts on Step 1 (Steps == 0 uses geometric prior).
  match_len = 12U;
  const auto r8_step1 = Unit(o, {0});
  ASSERT_FALSE(r8_step1.outcomes[0].refusal);
  EXPECT_TRUE(r8_step1.outcomes[0].history_proposed);

  // Smooth prior-to-empirical blend in expected_history_tokens() adapts over
  // subsequent 0-keep steps (avoiding a 1-step 0.50-prior cliff) and stops
  // preempting once empirical acceptance is established as low.
  bool stopped_preempting = false;
  for (int step = 0; step < 4; ++step) {
    const auto next_step = Unit(o, {0});
    ASSERT_FALSE(next_step.outcomes[0].refusal);
    if (!next_step.outcomes[0].history_proposed) {
      EXPECT_FALSE(next_step.outcomes[0].drafts.empty());
      stopped_preempting = true;
      break;
    }
  }
  EXPECT_TRUE(stopped_preempting);
}

TEST(AdaptiveDraftControllerTest, SnappedDepthDoesNotDeadlockAtIntermediateDepth) {
  en::AdaptiveDraftController ctrl({.max_depth = 15, .min_depth = 0, .initial_depth = 7});
  // 7/7 full accept jumps directly 7 -> 15 (skipping intermediate 11).
  ctrl.Observe(7U, 7U, /*complete=*/true);
  EXPECT_EQ(ctrl.current_depth(), 15U);

  // Even if seeded at an intermediate depth (11), observing a canonical-snapped
  // 7/7 full accept still advances to 15 without deadlocking!
  ctrl.SeedFromPrior({.acceptance_ema = 0.85, .initial_depth = 11U, .samples = 4U});
  EXPECT_EQ(ctrl.current_depth(), 11U);
  ctrl.Observe(7U, 7U, /*complete=*/true);
  EXPECT_EQ(ctrl.current_depth(), 15U);
}

TEST_F(DenseVerifyDecodingTest, VerifyBucketCostsSelfCapsOnSteepFp8Cliff) {
  auto policy = Policy();
  policy.history_propose_match = [](std::uint32_t, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    return {.tokens = std::vector<std::int32_t>(want, 77),
            .match_len = 16U,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    en::Verdict v;
    v.keep = static_cast<std::uint32_t>(verified.size());
    for (std::size_t r = 1; r < verified.size(); ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(88);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {},
                 .history_depth = 15,
                 .adaptive_history = false},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  // Calibrate plain (w=1) and w=4 first, leaving w=8 unobserved: 1-step
  // exploration should probe w=8 (7 drafts) once because optimistic rate beats w=4.
  o.ObserveVerifyOnlyCost(1U, 32U, 0U, 100.0);
  o.ObserveVerifyOnlyCost(1U, 32U, 3U, 126.0);
  const auto r_probe = Unit(o, {0});
  ASSERT_FALSE(r_probe.outcomes[0].refusal);
  EXPECT_EQ(r_probe.outcomes[0].proposed.size(), 7U);

  // Now feed the real steep FP8-like cliff: w=4: 126ms, w=8: 252ms, w=16: 483ms.
  // VerifyBucketCosts must immediately lock to w=4 (3 drafts) even though 15 are available!
  o.ObserveVerifyOnlyCost(1U, 32U, 7U, 252.0);
  o.ObserveVerifyOnlyCost(1U, 32U, 15U, 483.0);
  for (int step = 0; step < 3; ++step) {
    const auto r = Unit(o, {0});
    ASSERT_FALSE(r.outcomes[0].refusal);
    EXPECT_EQ(r.outcomes[0].proposed.size(), 3U) << step;
    EXPECT_EQ(r.outcomes[0].verified_rows, 4U) << step;
  }
}

// M6 F50: one slow first 8-row sample (a cold replay or a neighbour's work)
// must not lock a fully accepting history stream at 4 rows for the rest of a
// service. The unsettled bucket is probed again, weighed by what its
// neighbours predict, and wins once its steady cost is measured.
TEST_F(DenseVerifyDecodingTest, VerifyBucketCostsReprobeSlowFirstSample) {
  auto policy = Policy();
  policy.history_propose_match = [](std::uint32_t, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    return {.tokens = std::vector<std::int32_t>(want, 77),
            .match_len = 16U,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    en::Verdict v;
    v.keep = static_cast<std::uint32_t>(verified.size());
    for (std::size_t r = 1; r < verified.size(); ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(88);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {},
                 .history_depth = 15,
                 .adaptive_history = false},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  for (int i = 0; i < 2; ++i) {
    o.ObserveVerifyOnlyCost(1U, 32U, 0U, 26.0);
    o.ObserveVerifyOnlyCost(1U, 32U, 3U, 37.0);
  }
  o.ObserveVerifyOnlyCost(1U, 32U, 7U, 110.0);  // cold first 8-row wave
  const auto probe = Unit(o, {0});
  ASSERT_FALSE(probe.outcomes[0].refusal);
  EXPECT_EQ(probe.outcomes[0].proposed.size(), 7U);

  o.ObserveVerifyOnlyCost(1U, 32U, 7U, 54.0);  // its steady cost
  for (int step = 0; step < 3; ++step) {
    const auto r = Unit(o, {0});
    ASSERT_FALSE(r.outcomes[0].refusal);
    EXPECT_EQ(r.outcomes[0].proposed.size(), 7U) << step;
  }
}

class DenseVerifyDecodingTest4 : public DecodingTest4 {
 protected:
  std::uint32_t MaxVerifyRows() const override { return 16; }
};

TEST_F(DenseVerifyDecodingTest4, SuffixChainPricesPaddingOfThreeProsePeers) {
  auto mtp = Mtp(3);
  mtp.adaptive_verify = true;
  mtp.adaptive_verify_allow_plain = false;
  llmp::execution::AcceptanceProfile prof;
  for (int n = 0; n < 40; ++n)
    prof.Observe(llmp::execution::ProposalSource::kLearnedDrafter, 3U, 3U);
  auto policy = Policy();
  policy.profile = [&](std::uint32_t, std::size_t) { return &prof; };
  policy.history_propose_match = [](std::uint32_t slot, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    if (slot || drafted.empty()) return {};
    en::HistoryProposal hit{.match_len = 16U};
    for (std::size_t i = 0; i < want; ++i)
      hit.tokens.push_back(drafted.back() + static_cast<std::int32_t>(i + 1U));
    return hit;
  };
  auto o =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {mtp}, .history_depth = 7},
           std::move(policy));
  Prefill(std::array<std::uint32_t, 4>{32, 32, 32, 32}, &o);
  accept_ = {7, 7, 7, 7};
  for (auto b : {0U, 1U, 2U, 3U}) o.ObserveVerifyCost(4U, 32U, b, 10.0 + b);
  o.ObserveVerifyOnlyCost(4U, 32U, 3U, 12.0);
  // A 33% cost increase pays for one owner's tail in isolation, but not at C4.
  for (bool cheap : {false, true}) {
    for (int n = 0; n < 40; ++n) o.ObserveVerifyOnlyCost(4U, 32U, 7U, cheap ? 12.0 : 16.0);
    const auto rep = Unit(o, {0, 1, 2, 3});
    for (const auto& out : rep.outcomes) ASSERT_FALSE(out.refusal);
    EXPECT_EQ(rep.outcomes[0].history_chained, cheap ? 4U : 0U);
    for (auto i : {1U, 2U, 3U}) EXPECT_EQ(rep.outcomes[i].history_chained, 0U);
  }
}

TEST_F(DenseVerifyDecodingTest4, FillVerifyC4PadsToWaveFillWidthNotMaxVerifyRows) {
  std::array<std::uint32_t, 4> verify_wave_rows{0U, 0U, 0U, 0U};
  auto policy = Policy();
  policy.history_propose_match = [](std::uint32_t slot, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    // Slot 0 proposes 3 drafts (4 rows), slot 1 proposes 1 draft (2 rows),
    // slots 2 & 3 propose 0 drafts (1 row). max_live_rows == 4 -> wave_fill_width == 4!
    const std::size_t n = slot == 0U ? 3U : (slot == 1U ? 1U : 0U);
    return {.tokens = std::vector<std::int32_t>(std::min(n, want), 77),
            .match_len = n > 0U ? 12U : 0U,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t>,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    return en::Verdict{.keep = 1U, .tokens = {11}};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {},
                 .history_depth = 15,
                 .adaptive_history = false},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts{32, 32, 32, 32};
  Prefill(prompts, &o);

  std::array<en::DecodeWork, 4> work;
  for (std::uint32_t s = 0; s < 4U; ++s) {
    work[s] = en::DecodeWork{
        .slot = s, .history = history_[s], .left = 200, .greedy = true, .fill_verify = true};
  }
  const auto rep = o.Step(
      work, [&](std::span<const en::PendingWork> pending, std::span<const en::SegmentWork> segments,
                const en::WaveReadback& readback) {
        for (const auto& p : pending) verify_wave_rows[p.slot] = p.rows;
        return en::RunWave(*runner_, *composer_, pending, segments, /*advance=*/false, {}, {}, {},
                           readback);
      });
  for (std::uint32_t s = 0; s < 4U; ++s) {
    ASSERT_FALSE(rep.outcomes[s].refusal) << rep.outcomes[s].refusal->what;
    EXPECT_EQ(verify_wave_rows[s], 4U) << "slot " << s;
    EXPECT_EQ(rep.outcomes[s].verified_rows, 4U) << "slot " << s;
  }
}

TEST_F(DenseVerifyDecodingTest4, VerifyBucketCostsRespectsComponentSetupMultiSlotCeiling) {
  auto policy = Policy();
  policy.history_propose_match = [](std::uint32_t, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    return {.tokens = std::vector<std::int32_t>(want, 77),
            .match_len = 16U,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    en::Verdict v;
    v.keep = static_cast<std::uint32_t>(verified.size());
    for (std::size_t r = 1; r < verified.size(); ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(88);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {},
                 .history_depth = 15,
                 .adaptive_history = false},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts{32, 32, 32, 32};
  Prefill(prompts, &o);

  // Feed a completely flat cost curve where 16 rows would beat 4/8 rows if uncapped.
  for (std::uint32_t w : {2U, 4U}) {
    for (std::uint32_t d : {0U, 1U, 3U, 7U, 15U}) {
      o.ObserveVerifyOnlyCost(w, 32U, d, 10.0);
    }
  }
  // At C=2, ComponentSetupShapes caps verify rows to 8 (7 drafts).
  const auto r2 = Unit(o, {0, 1});
  for (std::size_t i = 0; i < 2U; ++i) {
    ASSERT_FALSE(r2.outcomes[i].refusal) << r2.outcomes[i].refusal->what;
    EXPECT_EQ(r2.outcomes[i].proposed.size(), 7U) << "C=2 slot " << i;
    EXPECT_EQ(r2.outcomes[i].verified_rows, 8U) << "C=2 slot " << i;
  }
  // At C=4, ComponentSetupShapes caps verify rows to 4 (3 drafts).
  const auto r4 = Unit(o, {0, 1, 2, 3});
  for (std::size_t i = 0; i < 4U; ++i) {
    ASSERT_FALSE(r4.outcomes[i].refusal) << r4.outcomes[i].refusal->what;
    EXPECT_EQ(r4.outcomes[i].proposed.size(), 3U) << "C=4 slot " << i;
    EXPECT_EQ(r4.outcomes[i].verified_rows, 4U) << "C=4 slot " << i;
  }
}

TEST_F(DenseVerifyDecodingTest4, DrafterlessC4SkipsB1AndUnifiesVerifyReadCells) {
  // 1) At C=4, drafterless multi-slot requires max_avail >= 3 (drops n=1 to
  // 1-row verify) and pads n=3 to the canonical uniform bucket rows=4 (b=3).
  std::size_t slot0_drafts = 1U;
  std::array<std::uint32_t, 4> verify_wave_rows{0U, 0U, 0U, 0U};
  auto policy = Policy();
  policy.history_propose_match = [&](std::uint32_t slot, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    const std::size_t n = slot == 0U ? slot0_drafts : 0U;
    return {.tokens = std::vector<std::int32_t>(std::min(n, want), 77),
            .match_len = n > 0U ? 12U : 0U,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t>,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    return en::Verdict{.keep = 1U, .tokens = {11}};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {},
                 .history_depth = 15,
                 .adaptive_history = false},
                std::move(policy));
  for (std::uint32_t d : {0U, 1U, 3U}) o.ObserveVerifyOnlyCost(4U, 32U, d, 10.0);
  const std::array<std::uint32_t, 4> prompts{32, 32, 32, 32};
  Prefill(prompts, &o);

  std::array<en::DecodeWork, 4> work;
  for (std::uint32_t s = 0; s < 4U; ++s) {
    work[s] = en::DecodeWork{
        .slot = s, .history = history_[s], .left = 200, .greedy = true, .fill_verify = true};
  }
  const auto rep_short = o.Step(
      work, [&](std::span<const en::PendingWork> pending, std::span<const en::SegmentWork> segments,
                const en::WaveReadback& readback) {
        for (const auto& p : pending) verify_wave_rows[p.slot] = p.rows;
        return en::RunWave(*runner_, *composer_, pending, segments, /*advance=*/false, {}, {}, {},
                           readback);
      });
  for (std::uint32_t s = 0; s < 4U; ++s) {
    ASSERT_FALSE(rep_short.outcomes[s].refusal) << rep_short.outcomes[s].refusal->what;
    EXPECT_EQ(verify_wave_rows[s], 1U) << "slot " << s;
    for (const std::int32_t tok : rep_short.outcomes[s].tokens) history_[s].push_back(tok);
    work[s].history = history_[s];
  }
  slot0_drafts = 3U;
  const auto rep = o.Step(
      work, [&](std::span<const en::PendingWork> pending, std::span<const en::SegmentWork> segments,
                const en::WaveReadback& readback) {
        for (const auto& p : pending) verify_wave_rows[p.slot] = p.rows;
        return en::RunWave(*runner_, *composer_, pending, segments, /*advance=*/false, {}, {}, {},
                           readback);
      });
  for (std::uint32_t s = 0; s < 4U; ++s) {
    ASSERT_FALSE(rep.outcomes[s].refusal) << rep.outcomes[s].refusal->what;
    EXPECT_EQ(verify_wave_rows[s], 4U) << "slot " << s;
  }

  // 2) Multi-slot Phase::kVerify unifies read_cells to the wave maximum even
  // when Batching::common_read is false (except when row_invariant is true).
  llmp::model::Batching caps;
  caps.max_segments = 4;
  caps.common_read = false;
  auto comp = en::WaveComposer::Make(caps, {{.context = 4096, .read_align = 256}});
  ASSERT_TRUE(comp.has_value()) << comp.error();
  const std::array<en::PendingWork, 4> pending_verify{
      en::PendingWork{.slot = 0,
                      .stage = 0,
                      .phase = llmp::planner::Phase::kVerify,
                      .past = 32,
                      .rows = 4,
                      .outputs = 4,
                      .want_head = true},
      en::PendingWork{.slot = 1,
                      .stage = 0,
                      .phase = llmp::planner::Phase::kVerify,
                      .past = 300,
                      .rows = 4,
                      .outputs = 4,
                      .want_head = true},
      en::PendingWork{.slot = 2,
                      .stage = 0,
                      .phase = llmp::planner::Phase::kVerify,
                      .past = 700,
                      .rows = 4,
                      .outputs = 4,
                      .want_head = true},
      en::PendingWork{.slot = 3,
                      .stage = 0,
                      .phase = llmp::planner::Phase::kVerify,
                      .past = 1100,
                      .rows = 4,
                      .outputs = 4,
                      .want_head = true},
  };
  const auto composed = comp->Compose(pending_verify);
  ASSERT_EQ(composed.steps.size(), 1U);
  const auto& verify_shape = composed.steps[0].shape;
  ASSERT_EQ(verify_shape.segments.size(), 4U);
  const std::uint32_t widest = verify_shape.segments[3].read_cells;
  EXPECT_EQ(widest, 1280U);
  for (std::size_t i = 0; i < 4U; ++i) {
    EXPECT_EQ(verify_shape.segments[i].read_cells, widest) << "slot " << i;
  }
  auto pending_inv = pending_verify;
  for (auto& p : pending_inv) p.row_invariant = true;
  const auto composed_inv = comp->Compose(pending_inv);
  ASSERT_EQ(composed_inv.steps.size(), 1U);
  const auto& invariant_shape = composed_inv.steps[0].shape;
  EXPECT_EQ(invariant_shape.segments[0].read_cells, 256U);
  EXPECT_EQ(invariant_shape.segments[3].read_cells, 1280U);
}

TEST_F(DenseVerifyDecodingTest4, DenseAnchorExcludesClippedPeer) {
  auto block = Block(15);
  block.anchor_row = true;
  block.adaptive_verify = true;
  auto policy = Policy();
  policy.depth = [](std::uint32_t slot, std::size_t) { return slot == 0 ? 15U : 3U; };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .half_precision_target = true},
                std::move(policy));
  const std::array<std::uint32_t, 2> prompts{40, 41};
  Prefill(prompts, &o);
  accept_ = {0U, 0U};
  const auto rep = Unit(o, {0, 1});
  ASSERT_EQ(rep.outcomes.size(), 2U);
  for (const auto& out : rep.outcomes) ASSERT_FALSE(out.refusal) << out.refusal->what;
  EXPECT_EQ(rep.outcomes[0].proposed.size(), 15U);
  EXPECT_TRUE(rep.outcomes[1].proposed.empty());
  EXPECT_TRUE((draft_rows_[{1, 0}].empty()));
}

TEST_F(DenseVerifyDecodingTest4, DenseAnchorBlockStartsAtFullWidthAcrossFourSlots) {
  auto block = Block(15);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .half_precision_target = true},
                Policy());
  const std::array<std::uint32_t, 4> prompts{40, 41, 42, 43};
  Prefill(prompts, &o);
  accept_ = {0U, 0U, 0U, 0U};
  const auto rep = Unit(o, {0, 1, 2, 3});
  ASSERT_EQ(rep.outcomes.size(), 4U);
  for (const auto& out : rep.outcomes) {
    ASSERT_FALSE(out.refusal) << out.refusal->what;
    EXPECT_EQ(out.proposed.size(), 15U);
  }
}

TEST_F(DenseVerifyDecodingTest4, BlockDrafterAdaptiveVerifyAllowsDepth15AndRejects17) {
  auto make_mode = [](std::uint32_t depth) {
    return en::DecodingMode{
        .kind = en::DecodingMode::Kind::kSpeculative,
        .drafters = {en::DrafterSpec{.stage = 1,
                                     .shape = en::DrafterSpec::Shape::kBlock,
                                     .max_depth = depth,
                                     .adaptive_verify = true}},
    };
  };
  auto ok = en::DecodingOrchestrator::Make(*runner_, *composer_, make_mode(15U), Policy());
  EXPECT_TRUE(ok.has_value()) << ok.error();
  auto bad = en::DecodingOrchestrator::Make(*runner_, *composer_, make_mode(17U), Policy());
  EXPECT_FALSE(bad.has_value());
}

TEST_F(DenseVerifyDecodingTest4, DrafterlessC4MoECalibratesPlainBaselineAndDropsWeakMatches) {
  // Reproduce C=4 drafterless MoE over-speculation: 4-row verify costs 2.5x
  // plain (25 ms vs 10 ms) while weak history matches keep ~1.45 tokens.
  // Without probing b=0, VerifyBucketCosts extrapolates plain downward by the
  // dense 1.3x prior (19.23 ms) and stays stuck on 4-row verify forever.
  std::size_t current_match_len = 4U;
  std::uint32_t step_idx = 0U;
  auto policy = Policy();
  policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    return {.tokens = std::vector<std::int32_t>(std::min<std::size_t>(3U, want), 77),
            .match_len = current_match_len,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  policy.judge = [&](std::uint32_t slot, std::uint32_t, std::span<const std::int32_t> tokens,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    if (tokens.size() <= 1U) {
      return en::Verdict{.keep = 1U, .tokens = {11}};
    }
    if (current_match_len >= 12U) {
      return en::Verdict{.keep = static_cast<std::uint32_t>(tokens.size()),
                         .tokens = std::vector<std::int32_t>(tokens.size(), 77)};
    }
    // Weak match: average ~1.5 kept tokens across 4 slots (< 2.5x MoE verify cost).
    const std::uint32_t keep = ((slot + step_idx) % 2U == 0U) ? 2U : 1U;
    return en::Verdict{.keep = keep, .tokens = std::vector<std::int32_t>(keep, 11)};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {},
                 .history_depth = 15,
                 .adaptive_history = true,
                 .is_moe = true},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts{32, 32, 32, 32};
  Prefill(prompts, &o);

  auto run_wave = [&]() {
    std::array<en::DecodeWork, 4> work;
    for (std::uint32_t s = 0; s < 4U; ++s) {
      work[s] = en::DecodeWork{
          .slot = s, .history = history_[s], .left = 200, .greedy = true, .fill_verify = true};
    }
    const auto rep = o.Step(work);
    std::uint32_t max_past = 0U;
    std::uint32_t verified_rows = rep.outcomes[0].verified_rows;
    for (std::uint32_t s = 0; s < 4U; ++s) {
      EXPECT_FALSE(rep.outcomes[s].refusal) << rep.outcomes[s].refusal->what;
      for (const std::int32_t tok : rep.outcomes[s].tokens) history_[s].push_back(tok);
      max_past = std::max(max_past, static_cast<std::uint32_t>(history_[s].size()));
    }
    // Simulate MoE C=4 timing: plain (1 row) = 10 ms, 4-row verify = 25 ms (2.5x).
    const double step_ms = verified_rows == 1U ? 10.0 : 25.0;
    o.ObserveVerifyOnlyCost(4U, max_past, verified_rows - 1U, step_ms);
    ++step_idx;
    return rep;
  };

  // Step 1 (cold): runs 4-row verify and observes b=3 (25 ms), leaving b=0 unobserved.
  const auto r1 = run_wave();
  EXPECT_EQ(r1.outcomes[0].verified_rows, 4U);
  EXPECT_EQ(r1.outcomes[0].proposed.size(), 3U);
  EXPECT_FALSE(o.verify_buckets().IsObserved(4U, 0U, 0U));
  EXPECT_TRUE(o.verify_buckets().IsObserved(4U, 0U, 2U));

  // Step 2: b=3 is observed while b=0 is unobserved -> probes b=0 (plain, 10 ms).
  const auto r2 = run_wave();
  for (std::uint32_t s = 0; s < 4U; ++s) {
    EXPECT_EQ(r2.outcomes[s].verified_rows, 1U) << "slot " << s;
    EXPECT_TRUE(r2.outcomes[s].proposed.empty()) << "slot " << s;
  }
  EXPECT_TRUE(o.verify_buckets().IsObserved(4U, 0U, 0U));

  // Step 3: b=3 has one sample (the cold step 1), so it is confirmed once
  // before it counts as settled (a slow first sample must not price a bucket
  // out, M6 F50).
  EXPECT_FALSE(o.verify_buckets().IsSettled(4U, 0U, 2U));
  const auto r3 = run_wave();
  EXPECT_EQ(r3.outcomes[0].verified_rows, 4U);
  EXPECT_TRUE(o.verify_buckets().IsSettled(4U, 0U, 2U));

  // Steps 4..9: both b=0 (10 ms) and b=3 (25 ms) are calibrated -> weak matches
  // stay on plain (1 row) instead of paying 2.5x MoE verify cost for ~1.45 kept.
  for (int iter = 0; iter < 6; ++iter) {
    const auto r = run_wave();
    for (std::uint32_t s = 0; s < 4U; ++s) {
      EXPECT_EQ(r.outcomes[s].verified_rows, 1U) << "iter " << iter << " slot " << s;
      EXPECT_TRUE(r.outcomes[s].proposed.empty()) << "iter " << iter << " slot " << s;
    }
  }

  // Strong code/edit match (match_len = 16 -> expected_kept > 2.55) automatically
  // re-enables 4-row verify to capture the speedup.
  current_match_len = 16U;
  const auto r_strong = run_wave();
  for (std::uint32_t s = 0; s < 4U; ++s) {
    EXPECT_EQ(r_strong.outcomes[s].verified_rows, 4U) << "strong slot " << s;
    EXPECT_EQ(r_strong.outcomes[s].proposed.size(), 3U) << "strong slot " << s;
  }
}

TEST_F(DenseVerifyDecodingTest4, HistoryPrefersPlainRoutesWeakMoEC4WavesToPlainDecode) {
  std::size_t current_match_len = 4U;
  std::uint32_t proposers = 2U;
  auto policy = Policy();
  policy.history_propose_match = [&](std::uint32_t slot, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty() || slot >= proposers) return {};
    return {.tokens = std::vector<std::int32_t>(std::min<std::size_t>(3U, want), 77),
            .match_len = current_match_len,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  policy.judge = [&](std::uint32_t, std::uint32_t, std::span<const std::int32_t> tokens,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    return en::Verdict{.keep = 1U, .tokens = {static_cast<std::int32_t>(tokens.empty() ? 11 : 12)}};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {},
                 .history_depth = 15,
                 .adaptive_history = true,
                 .is_moe = true},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts{32, 32, 32, 32};
  Prefill(prompts, &o);

  std::array<en::DecodeWork, 4> work;
  for (std::uint32_t s = 0; s < 4U; ++s) {
    work[s] = en::DecodeWork{
        .slot = s, .history = history_[s], .left = 200, .greedy = true, .fill_verify = true};
  }

  // Before bucket[0] is observed, HistoryPrefersPlain is false so baseline calibration runs.
  EXPECT_FALSE(o.HistoryPrefersPlain(work));
  // A cold verify with one long match leaves three owners on anchors.
  o.ObserveVerifyOnlyCost(4U, 32U, 0U, 10.0);
  current_match_len = 16U;
  proposers = 1U;
  EXPECT_TRUE(o.HistoryPrefersPlain(work));
  // Three strong matches must get a probe even if the fourth owner
  // never proposes. A capture without a timing restarts the delay.
  proposers = 3U;
  for (unsigned i = 1; i < 15U; ++i) EXPECT_TRUE(o.HistoryPrefersPlain(work));
  EXPECT_FALSE(o.HistoryPrefersPlain(work));
  EXPECT_TRUE(o.HistoryPrefersPlain(work));
  proposers = 4U;
  EXPECT_FALSE(o.HistoryPrefersPlain(work));
  proposers = 2U;
  current_match_len = 4U;
  o.ObserveVerifyOnlyCost(4U, 32U, 3U, 25.0);
  o.ObserveVerifyOnlyCost(4U, 32U, 3U, 25.0);

  // Once bucket[0] is observed from RunPlain (10 ms vs 25 ms for 4-row MoE verify,
  // settled), weak ragged matches (only 2 of 4 slots proposing) prefer plain decode.
  o.ObserveVerifyOnlyCost(4U, 32U, 0U, 10.0);
  EXPECT_TRUE(o.HistoryPrefersPlain(work));

  // Once the bucket is measured, even two strong matches can beat plain and
  // HistoryPrefersPlain returns false so 4-row verify runs.
  current_match_len = 16U;
  o.ObserveVerifyOnlyCost(4U, 32U, 3U, 12.0);
  o.ObserveVerifyOnlyCost(4U, 32U, 3U, 12.0);
  o.ObserveVerifyOnlyCost(4U, 32U, 3U, 12.0);
  o.ObserveVerifyOnlyCost(4U, 32U, 3U, 12.0);
  EXPECT_FALSE(o.HistoryPrefersPlain(work));
}

TEST_F(DecodingTest, HybridSuffixChainingRespectsLowSurvivalAndPicksArgmaxBucket) {
  auto mtp = Mtp(3);
  mtp.adaptive = false;
  mtp.adaptive_ema = false;
  mtp.adaptive_verify = true;

  llmp::execution::AcceptanceProfile prof;
  // Even a one-token admitted prefix must fall below the 0.40 survival gate.
  for (int i = 0; i < 16; ++i) {
    prof.Observe(llmp::execution::ProposalSource::kLearnedDrafter, 3U, (i % 4 == 0) ? 1U : 0U);
  }

  std::size_t returned_match_len = 12U;
  auto policy = Policy();
  policy.profile = [&](std::uint32_t, std::size_t) -> const llmp::execution::AcceptanceProfile* {
    return &prof;
  };
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    return std::vector<std::int32_t>(want, 17);
  };
  policy.history_propose_match = [&](std::uint32_t, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (drafted.empty()) return {};
    return {.tokens = std::vector<std::int32_t>(std::min<std::size_t>(12U, want), 77),
            .match_len = returned_match_len,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {mtp},
                 .history_depth = 7,
                 .adaptive_history = true},
                std::move(policy));
  const std::array<std::uint32_t, 1> prompts{32};
  Prefill(prompts, &o);

  // With low neural survival, suffix chaining must
  // NOT inflate verify_rows from 4 -> 8.
  const auto r_low = Unit(o, {0});
  ASSERT_FALSE(r_low.outcomes[0].refusal) << r_low.outcomes[0].refusal->what;
  EXPECT_EQ(r_low.outcomes[0].history_chained, 0U);
  EXPECT_LE(r_low.outcomes[0].verified_rows, 4U);

  // With high neural survival and a strong match, suffix chaining respects the
  // calibrated verify cost: skips when 8-row verify is too expensive, and
  // chains to 8 rows when 8-row verify beats the unchained token rate.
  prof = llmp::execution::AcceptanceProfile{};
  for (int i = 0; i < 40; ++i) {
    prof.Observe(llmp::execution::ProposalSource::kLearnedDrafter, 3U, 3U);
  }
  o.ObserveVerifyCost(1U, 32U, 0U, 10.0);
  o.ObserveVerifyCost(1U, 32U, 1U, 12.0);
  o.ObserveVerifyCost(1U, 32U, 2U, 14.0);
  o.ObserveVerifyCost(1U, 32U, 3U, 16.0);
  o.ObserveVerifyOnlyCost(1U, 32U, 3U, 12.0);
  o.ObserveVerifyOnlyCost(1U, 32U, 7U, 15.0);

  const auto r_high = Unit(o, {0});
  ASSERT_FALSE(r_high.outcomes[0].refusal) << r_high.outcomes[0].refusal->what;
  EXPECT_EQ(r_high.outcomes[0].history_chained, 4U);
  EXPECT_EQ(r_high.outcomes[0].verified_rows, 8U);
}

class TargetHistoryDecodingTest : public DenseVerifyDecodingTest {
 protected:
  bool TargetUsesSideRows() const override { return true; }
};

TEST_F(TargetHistoryDecodingTest, CanonicalPaddingKeepsHistoryInSyncAndClampsJudgeLimit) {
  ASSERT_TRUE(runner_->ReadsHistory(0));
  auto policy = Policy();
  // Slot 0 proposes 3 history drafts (4 rows); slot 1 proposes 0 drafts (1 row).
  // With fill_verify=true and target_history=true, wave_fill_width=4 pads slot 1
  // from 1 -> 4 rows, keeps slot 1's history synchronized with the padded rows,
  // and clamps slot 1's judge_limit back to 1.
  policy.history_propose_match = [](std::uint32_t slot, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty() || slot != 0U) return {};
    const std::size_t n = std::min<std::size_t>(want, 3U);
    return {.tokens = std::vector<std::int32_t>(n, 77),
            .match_len = 16U,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  std::array<std::size_t, 2> judged_rows_seen{0U, 0U};
  policy.judge = [&](std::uint32_t slot, std::uint32_t, std::span<const std::int32_t> verified,
                     std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    judged_rows_seen[slot] = verified.size();
    en::Verdict v;
    v.keep = static_cast<std::uint32_t>(verified.size());
    for (std::size_t r = 1; r < verified.size(); ++r) v.tokens.push_back(verified[r]);
    v.tokens.push_back(88);
    return v;
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {},
                 .row_invariant = false,
                 .history_depth = 15,
                 .adaptive_history = false},
                std::move(policy));
  const std::array<std::uint32_t, 2> prompts{32, 32};
  Prefill(prompts, &o);

  const std::size_t base_history_len_1 = history_[1].size();
  std::uint32_t slot1_pending_rows = 0U;
  std::size_t slot1_segment_history_len = 0U;
  std::vector<std::int32_t> slot1_verify_tokens;
  std::vector<std::int32_t> slot1_history_tail;
  const en::DecodingOrchestrator::VerifyWaveRunner verify_spy =
      [&](std::span<const en::PendingWork> pending, std::span<const en::SegmentWork> segments,
          const en::WaveReadback& readback) -> en::WaveReport {
    EXPECT_EQ(pending.size(), 2U);
    EXPECT_EQ(segments.size(), 2U);
    for (std::size_t j = 0; j < pending.size(); ++j) {
      if (pending[j].slot != 1U) continue;
      slot1_pending_rows = pending[j].rows;
      slot1_segment_history_len = segments[j].history.size();
      slot1_verify_tokens.assign(segments[j].tokens.begin(), segments[j].tokens.end());
      if (segments[j].history.size() >= base_history_len_1) {
        slot1_history_tail.assign(
            segments[j].history.begin() + static_cast<std::ptrdiff_t>(base_history_len_1),
            segments[j].history.end());
      }
    }
    return en::RunWave(*runner_, *composer_, pending, segments, /*advance=*/false, {}, {}, {},
                       readback);
  };

  const std::array<en::DecodeWork, 2> work{
      en::DecodeWork{
          .slot = 0, .history = history_[0], .left = kAll, .greedy = true, .fill_verify = true},
      en::DecodeWork{
          .slot = 1, .history = history_[1], .left = kAll, .greedy = true, .fill_verify = true}};
  const en::DecodeReport report = o.Step(work, verify_spy);
  ASSERT_FALSE(report.outcomes[0].refusal) << report.outcomes[0].refusal->what;
  ASSERT_FALSE(report.outcomes[1].refusal) << report.outcomes[1].refusal->what;
  // Slot 1 had 0 drafts (1 row) -> padded to wave_fill_width == 4 rows.
  EXPECT_EQ(slot1_pending_rows, 4U);
  EXPECT_EQ(report.outcomes[1].verified_rows, 4U);
  EXPECT_EQ(report.outcomes[1].proposed.size(), 0U);
  // u.history must stay synchronized with padded rows (base_history_len_1 + 3).
  EXPECT_EQ(slot1_segment_history_len, base_history_len_1 + 3U);
  ASSERT_EQ(slot1_verify_tokens.size(), 4U);
  EXPECT_EQ(slot1_history_tail,
            std::vector<std::int32_t>(slot1_verify_tokens.begin() + 1, slot1_verify_tokens.end()));
  // judge_limit must still clamp slot 1 back to 1 + proposed.size() == 1 (not 4).
  EXPECT_EQ(judged_rows_seen[0], 4U);
  EXPECT_EQ(judged_rows_seen[1], 1U);
  EXPECT_EQ(report.outcomes[1].kept, 1U);
}

TEST_F(DecodingTest, Stage1CatchUpDrainsLargeBacklogInCanonicalPowerOfTwoHeadlessChunks) {
  auto mtp = Mtp(2);
  mtp.adaptive = false;
  mtp.adaptive_ema = false;
  mtp.adaptive_verify = false;

  auto policy = Policy();
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    return std::vector<std::int32_t>(want, 17);
  };

  auto o =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {mtp}}, std::move(policy));
  const std::array<std::uint32_t, 2> prompts{32, 32};
  Prefill(prompts, &o);

  // Advance slot 0 by 15 plain tokens (backlog = 16 -> headless 8, headless 4, pass0 4)
  // and slot 1 by 6 plain tokens (backlog = 7 -> headless 4, pass0 3) without catching up MTP.
  auto plain = Make({.kind = en::DecodingMode::Kind::kPlain});
  for (int step = 0; step < 15; ++step) {
    const auto r = Unit(plain, {0});
    ASSERT_FALSE(r.outcomes[0].refusal) << r.outcomes[0].refusal->what;
    history_[0].push_back(Truth(slots().positions(0)));
  }
  for (int step = 0; step < 6; ++step) {
    const auto r = Unit(plain, {1});
    ASSERT_FALSE(r.outcomes[0].refusal) << r.outcomes[0].refusal->what;
    history_[1].push_back(Truth(slots().positions(1)));
  }
  ASSERT_EQ(o.cursor(0, 0), 32U);
  ASSERT_EQ(o.cursor(1, 0), 32U);
  ASSERT_EQ(slots().positions(0), 47U);
  ASSERT_EQ(slots().positions(1), 38U);

  const std::size_t built_before = source_->built().size();
  const auto report = Unit(o, {0, 1});
  ASSERT_FALSE(report.outcomes[0].refusal) << report.outcomes[0].refusal->what;
  ASSERT_FALSE(report.outcomes[1].refusal) << report.outcomes[1].refusal->what;

  std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> headless_waves;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> headed_pass0_rows;
  for (std::size_t i = built_before; i < source_->built().size(); ++i) {
    const pl::StepShape& shape = source_->built()[i].shape;
    if (shape.stage != kMtp || shape.phase != pl::Phase::kDraft) continue;
    const bool any_head =
        std::ranges::any_of(shape.segments, [](const pl::Segment& seg) { return seg.want_head; });
    if (!any_head) {
      std::vector<std::pair<std::uint32_t, std::uint32_t>> wave;
      for (const pl::Segment& seg : shape.segments) {
        EXPECT_EQ(seg.outputs, 0U);
        EXPECT_FALSE(seg.want_head);
        EXPECT_TRUE(seg.rows == 1U || seg.rows == 2U || seg.rows == 3U || seg.rows == 4U ||
                    seg.rows == 8U || seg.rows == 16U || seg.rows == 32U || seg.rows == 64U)
            << "unexpected headless drain rows=" << seg.rows;
        wave.emplace_back(seg.slot, seg.rows);
      }
      headless_waves.push_back(std::move(wave));
    } else if (headed_pass0_rows.empty()) {
      for (const pl::Segment& seg : shape.segments) {
        EXPECT_LE(seg.rows, 4U);
        headed_pass0_rows.emplace_back(seg.slot, seg.rows);
      }
    }
  }
  // Wave 1: slot 0 drains 8 rows (backlog 16 -> 8).
  // Wave 2: slot 0 (backlog 8 -> 4) and slot 1 (backlog 7 -> 3) coalesce at 4 rows.
  // Wave 3: slot 0 drains its excess 1 row (4 -> 3) so pass 0 enters uniform at [3, 3].
  ASSERT_EQ(headless_waves.size(), 3U);
  EXPECT_EQ(headless_waves[0], (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0U, 8U}}));
  EXPECT_EQ(headless_waves[1],
            (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0U, 4U}, {1U, 4U}}));
  EXPECT_EQ(headless_waves[2], (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0U, 1U}}));
  // Pass 0 enters with uniform rows: both slot 0 and slot 1 have 3 rows.
  EXPECT_EQ(headed_pass0_rows,
            (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0U, 3U}, {1U, 3U}}));
  EXPECT_EQ(o.cursor(0, 0), 47U);
  EXPECT_EQ(o.cursor(1, 0), 38U);
}

TEST_F(DecodingTest4, VerifyWidthPrefersPlainRoutesC4PlainProbeAndFallbackWithoutHistoryHijack) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;

  std::uint32_t history_len = 0;
  auto policy = Policy();
  policy.propose =
      [this](std::uint32_t slot, std::size_t drafter, std::span<const std::byte> out,
             std::uint32_t want,
             std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const auto rows = Rows(out);
    auto& kept = draft_rows_[{slot, drafter}];
    kept.insert(kept.end(), rows.begin(), rows.end());
    std::vector<std::int32_t> proposed;
    proposed.reserve(rows.size());
    for (const auto& row : rows) proposed.push_back(Truth(row.position));
    if (proposed.size() > want) proposed.resize(want);
    return proposed;
  };
  policy.history_propose = [&](std::uint32_t, std::span<const std::int32_t> history,
                               std::uint32_t want) -> std::vector<std::int32_t> {
    const std::uint32_t n = std::min(history_len, want);
    std::vector<std::int32_t> out;
    out.reserve(n);
    const auto base = static_cast<std::uint32_t>(history.size());
    for (std::uint32_t i = 0; i < n; ++i) out.push_back(Truth(base + i));
    return out;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .history_depth = 7,
                 .adaptive_history = true,
                 .history_preempt_min = 7},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts{40, 40, 40, 40};
  Prefill(prompts, &o);

  const auto make_work = [&]() {
    std::array<en::DecodeWork, 4> work{};
    for (std::uint32_t s = 0; s < 4U; ++s) {
      work[s] = en::DecodeWork{.slot = s, .history = history_[s], .left = 200, .greedy = true};
    }
    return work;
  };

  // Multi-slot C=4 calibrates plain_ms FIRST (before speculative cold start),
  // so VerifyWidthPrefersPlain returns true immediately on an uncalibrated cell.
  for (std::uint32_t s = 0; s < 4U; ++s) accept_[s] = 1U;
  EXPECT_TRUE(o.VerifyWidthPrefersPlain(make_work()));

  // Even with a 3-token history match available, Speculate must NOT let hybrid
  // history fallback hijack a VerifyWidthSelector w == 0 wave.
  history_len = 3;
  const auto no_hijack = Unit(o, {0, 1, 2, 3});
  for (std::uint32_t s = 0; s < 4U; ++s) {
    ASSERT_FALSE(no_hijack.outcomes[s].refusal) << no_hijack.outcomes[s].refusal->what;
    EXPECT_FALSE(no_hijack.outcomes[s].history_proposed);
    EXPECT_TRUE(no_hijack.outcomes[s].drafts.empty());
    EXPECT_TRUE(no_hijack.outcomes[s].proposed.empty());
    EXPECT_EQ(no_hijack.outcomes[s].kept, 1U);
  }

  // Simulate RunPlain (Phase::kDecode) recording fast plain_ms (10 ms vs 30 ms
  // draft+verify), run 2 cold-start steps to observe low acceptance (~1.5 tok),
  // and verify VerifyWidthPrefersPlain stays false after 1 step and becomes true after 2 steps.
  history_len = 0;
  o.ObserveVerifyCost(4U, 40U, 0U, 10.0);
  o.ObserveVerifyCost(4U, 40U, 3U, 30.0);
  auto work = make_work();
  o.ObserveVerifyPlainStep(work);
  EXPECT_FALSE(o.VerifyWidthPrefersPlain(make_work()));
  const auto cold0 = Unit(o, {0, 1, 2, 3});
  for (std::uint32_t s = 0; s < 4U; ++s) {
    if (const auto& r = cold0.outcomes[s].refusal; r.has_value()) FAIL() << r->what;
  }
  EXPECT_FALSE(o.VerifyWidthPrefersPlain(make_work()));
  const auto cold1 = Unit(o, {0, 1, 2, 3});
  for (std::uint32_t s = 0; s < 4U; ++s) {
    if (const auto& r = cold1.outcomes[s].refusal; r.has_value()) FAIL() << r->what;
  }
  work = make_work();
  EXPECT_TRUE(o.VerifyWidthPrefersPlain(work));
}

TEST_F(DecodingTest4, ObserveVerifyPlainStepRecordsPlainMsIntoVerifyWidthSelector) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;

  auto policy = Policy();
  policy.propose =
      [this](std::uint32_t slot, std::size_t drafter, std::span<const std::byte> out,
             std::uint32_t want,
             std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const auto rows = Rows(out);
    auto& kept = draft_rows_[{slot, drafter}];
    kept.insert(kept.end(), rows.begin(), rows.end());
    std::vector<std::int32_t> proposed;
    proposed.reserve(rows.size());
    for (const auto& row : rows) proposed.push_back(Truth(row.position));
    if (proposed.size() > want) proposed.resize(want);
    return proposed;
  };
  auto o =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {block}}, std::move(policy));
  const std::array<std::uint32_t, 4> prompts{40, 40, 40, 40};
  Prefill(prompts, &o);

  const auto make_work = [&]() {
    std::array<en::DecodeWork, 4> work{};
    for (std::uint32_t s = 0; s < 4U; ++s) {
      work[s] = en::DecodeWork{.slot = s, .history = history_[s], .left = 200, .greedy = true};
    }
    return work;
  };

  for (std::uint32_t s = 0; s < 4U; ++s) accept_[s] = 1U;
  ASSERT_FALSE(o.verify_width().CostModel(4U, 0U).plain_calibrated);
  auto work = make_work();
  EXPECT_TRUE(o.VerifyWidthPrefersPlain(work));

  // Passing steady plain_ms directly into ObserveVerifyPlainStep calibrates
  // timings[0] (plain_calibrated == true) without a separate ObserveVerifyCost call.
  o.ObserveVerifyPlainStep(work, /*plain_ms=*/39.0);
  const auto lc = o.verify_width().CostModel(4U, 0U);
  EXPECT_TRUE(lc.plain_calibrated);
  EXPECT_NEAR(lc.plain_ms, 39.0, 1e-6);

  // After 2 cold-start steps observe losing acceptance vs 108 ms draft+verify,
  // VerifyWidthPrefersPlain returns true via early plain exit.
  o.ObserveVerifyCost(4U, 40U, 3U, 108.0);
  for (int c = 0; c < 2; ++c) {
    const auto cold = Unit(o, {0, 1, 2, 3});
    for (std::uint32_t s = 0; s < 4U; ++s) {
      if (const auto& r = cold.outcomes[s].refusal; r.has_value()) FAIL() << r->what;
    }
    EXPECT_EQ(o.VerifyWidthPrefersPlain(make_work()), c == 1);
  }
  work = make_work();
  EXPECT_TRUE(o.VerifyWidthPrefersPlain(work));
}

TEST_F(DecodingTest4, ForcedSpeculativeNeverExecutesPlainStep) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;
  block.adaptive_verify_allow_plain = false;

  auto policy = Policy();
  policy.propose =
      [this](std::uint32_t slot, std::size_t drafter, std::span<const std::byte> out,
             std::uint32_t want,
             std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const auto rows = Rows(out);
    auto& kept = draft_rows_[{slot, drafter}];
    kept.insert(kept.end(), rows.begin(), rows.end());
    std::vector<std::int32_t> proposed;
    proposed.reserve(rows.size());
    for (const auto& row : rows) proposed.push_back(Truth(row.position));
    if (proposed.size() > want) proposed.resize(want);
    return proposed;
  };
  auto o =
      Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {block}}, std::move(policy));
  const std::array<std::uint32_t, 4> prompts{40, 40, 40, 40};
  Prefill(prompts, &o);

  // Inject zero acceptance and costs overwhelmingly favoring plain decode
  // (5 ms plain vs 120 ms draft+verify).
  for (std::uint32_t s = 0; s < 4U; ++s) accept_[s] = 0U;
  o.ObserveVerifyCost(4U, 40U, 0U, 5.0);
  o.ObserveVerifyCost(4U, 40U, 1U, 100.0);
  o.ObserveVerifyCost(4U, 40U, 3U, 120.0);

  const std::size_t built_before = source_->built().size();
  for (int step = 0; step < 8; ++step) {
    std::array<en::DecodeWork, 4> work{};
    for (std::uint32_t s = 0; s < 4U; ++s) {
      work[s] = en::DecodeWork{.slot = s, .history = history_[s], .left = 200, .greedy = true};
    }
    EXPECT_FALSE(o.VerifyWidthPrefersPlain(work)) << "step=" << step;
    const auto rep = Unit(o, {0, 1, 2, 3});
    for (std::uint32_t s = 0; s < 4U; ++s) {
      if (const auto& r = rep.outcomes[s].refusal; r.has_value()) FAIL() << r->what;
      EXPECT_FALSE(rep.outcomes[s].proposed.empty()) << "step=" << step << " slot=" << s;
      EXPECT_GE(rep.outcomes[s].verified_rows, 2U) << "step=" << step << " slot=" << s;
    }
  }
  for (std::size_t i = built_before; i < source_->built().size(); ++i) {
    if (source_->built()[i].measuring) continue;
    EXPECT_NE(source_->built()[i].shape.phase, pl::Phase::kDecode)
        << "forced speculative must never build/execute a plain Phase::kDecode step";
  }
}

TEST(JoinedDepthTest, ColdEnvelopeAllowsCalibrationAndLiftsForMeasuredWidths) {
  using Selector = llmp::execution::VerifyWidthSelector;
  for (std::uint32_t owners = 3; owners <= 8; ++owners) {
    Selector selector(7);
    EXPECT_EQ(selector.JoinedDepth(7, owners, 0), 16U / owners - 1U);
    for (std::uint64_t i = 0; i < Selector::kColdStartSteps; ++i)
      selector.ObserveCost(owners, 0, 1, 1.1);
    EXPECT_FALSE(selector.CostModel(owners, 0).calibrated);
    EXPECT_EQ(selector.JoinedDepth(7, owners, 0), 7U);
    selector.ObserveCost(owners, 0, 2, 1.2);
    selector.ObserveCost(owners, 0, 3, 1.3);
    EXPECT_TRUE(selector.CostModel(owners, 0).calibrated);
    EXPECT_EQ(selector.JoinedDepth(7, owners, 0), 7U);
  }
  EXPECT_EQ(Selector(7).JoinedDepth(7, 9, 0), 0U);
  Selector measured(7);
  for (std::uint32_t w = 1; w <= 3; ++w) measured.ObserveCost(4, 0, w, 1.0 + 0.1 * w);
  ASSERT_TRUE(measured.CostModel(4, 0).calibrated);
  EXPECT_EQ(measured.JoinedDepth(7, 4, 0), 7U);
}

TEST_F(DecodingTest4, FixedJoinedBlockKeepsConfiguredDepth) {
  auto block = Block(7);
  block.draft_before_limit = true;
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {block}}, Policy());
  const std::array<std::uint32_t, 4> prompts = {40, 41, 42, 43};
  Prefill(prompts, &o);
  const auto report = Unit(o, {0, 1, 2, 3});
  for (const auto& out : report.outcomes) {
    ASSERT_FALSE(out.refusal.has_value()) << out.refusal->what;
    EXPECT_EQ(out.proposed.size(), 7U);
    EXPECT_EQ(out.verified_rows, 8U);
  }
}

TEST_F(DecodingTest4, MoeBlockDrafterDraftsTrimmedRowsAndColdCapsByBatch) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;

  std::map<std::uint32_t, std::size_t> draft_row_counts;
  auto policy = Policy();
  policy.propose =
      [this, &draft_row_counts](
          std::uint32_t slot, std::size_t drafter, std::span<const std::byte> out,
          std::uint32_t want,
          std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const auto rows = Rows(out);
    draft_row_counts[slot] = rows.size();
    auto& kept = draft_rows_[{slot, drafter}];
    kept.insert(kept.end(), rows.begin(), rows.end());
    std::vector<std::int32_t> proposed;
    proposed.reserve(rows.size());
    for (const auto& row : rows) proposed.push_back(Truth(row.position));
    if (proposed.size() > want) proposed.resize(want);
    return proposed;
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false,
                 .is_moe = true},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts = {40, 41, 42, 43};
  Prefill(prompts, &o);

  // Calibrate plain baselines; for max_depth=7 (verify_rows=8) + is_moe=true,
  // C=1 short cold-starts at w=4 (5 draft/verify rows without confidence
  // budgeting) while C=4 cold-starts at w=3 (4 rows/slot = 16 verify rows).
  o.ObserveVerifyCost(1U, 43U, 0U, 46.0);
  o.ObserveVerifyCost(4U, 43U, 0U, 69.0);
  accept_ = {4U, 1U, 1U, 1U};
  const auto c1_step = Unit(o, {0});
  if (const auto& r = c1_step.outcomes[0].refusal; r.has_value()) FAIL() << r->what;
  EXPECT_EQ(c1_step.outcomes[0].proposed.size(), 4U);
  EXPECT_EQ(verify_rows_[0].size(), 5U);
  EXPECT_EQ(draft_row_counts[0], 4U);

  accept_ = {7U, 7U, 7U, 7U};
  const std::size_t built_before = source_->built().size();
  const auto c4_step = Unit(o, {0, 1, 2, 3});
  for (std::uint32_t slot = 0; slot < 4U; ++slot) {
    if (const auto& r = c4_step.outcomes[slot].refusal; r.has_value()) FAIL() << r->what;
    EXPECT_EQ(c4_step.outcomes[slot].proposed.size(), 3U);
    EXPECT_EQ(verify_rows_[slot].size(), 4U);
    EXPECT_EQ(draft_row_counts[slot], 3U);
  }
  bool saw_c4_draft = false;
  for (std::size_t i = built_before; i < source_->built().size(); ++i) {
    const auto& b = source_->built()[i];
    if (b.measuring || b.shape.phase != pl::Phase::kDraft) continue;
    saw_c4_draft = true;
    ASSERT_EQ(b.shape.segments.size(), 4U);
    for (const auto& seg : b.shape.segments) {
      EXPECT_EQ(seg.rows, 4U);
      EXPECT_EQ(seg.outputs, 3U);
    }
  }
  EXPECT_TRUE(saw_c4_draft);
}

TEST_F(DecodingTest4, MoeBlockConfidenceCalibratesFromLiveVerifyWidths) {
  auto block = Block(7);
  block.adaptive_verify = true;
  block.adaptive_verify_allow_plain = false;
  auto policy = Policy();
  en::DecodingOrchestrator* engine = nullptr;
  bool admitted = false;
  policy.admit = [&](std::span<const std::uint32_t>, std::span<std::uint32_t> keep,
                     std::uint32_t width, std::size_t band) {
    const std::array<float, 3> low{0.99F, 0.01F, 0.01F};
    std::vector<std::span<const float>> confs;
    for (auto k : keep) {
      ASSERT_LE(k, low.size());
      confs.push_back(std::span<const float>(low).first(k));
    }
    const auto budgets = engine->verify_width().AdmitMoeConfidence(confs, width, band, 0.0F);
    if (budgets.empty()) return;
    admitted = true;
    std::ranges::copy(budgets, keep.begin());
  };
  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {block}, .is_moe = true},
                std::move(policy));
  engine = &o;
  Prefill(std::array<std::uint32_t, 4>{32, 32, 32, 32}, &o);
  accept_ = {7, 7, 7, 7};
  for (auto c : {2U, 3U, 4U}) {
    SCOPED_TRACE(c);
    std::vector<std::uint32_t> slots{0, 1, 2, 3};
    slots.resize(c);
    admitted = false;
    ASSERT_FALSE(o.verify_width().CostModel(c, 0U).calibrated);
    for (int step = 0; step < 10 && !admitted; ++step) {
      const auto report = Unit(o, slots);
      std::uint32_t rows = 0;
      for (const auto& out : report.outcomes) {
        ASSERT_FALSE(out.refusal) << out.refusal->what;
        rows = std::max(rows, static_cast<std::uint32_t>(out.verified_rows));
        if (admitted) EXPECT_EQ(out.proposed.size(), 1U);
      }
      ASSERT_GT(rows, 1U);
      // Mirror serving feedback with deterministic fake-device latency for
      // only the shapes actually verified by Step.
      o.ObserveVerifyCost(c, 32U, rows - 1U, 10.0 + rows);
    }
    EXPECT_TRUE(o.verify_width().CostModel(c, 0U).calibrated);
    EXPECT_TRUE(admitted);
  }
}

TEST_F(DecodingTest4, MoeBlockDrafterConfidenceBudgetsCapAndTrimAcrossC1C2C4) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;

  std::vector<float> next_confs;
  std::uint64_t budget_trimmed = 0;
  std::size_t last_draft_rows = 0;
  en::DecodingOrchestrator* orch_ptr = nullptr;

  auto policy = Policy();
  policy.propose =
      [this, &last_draft_rows](
          std::uint32_t slot, std::size_t drafter, std::span<const std::byte> out,
          std::uint32_t want,
          std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    const auto rows = Rows(out);
    last_draft_rows = rows.size();
    auto& kept = draft_rows_[{slot, drafter}];
    kept.insert(kept.end(), rows.begin(), rows.end());
    std::vector<std::int32_t> proposed;
    proposed.reserve(rows.size());
    for (const auto& row : rows) proposed.push_back(Truth(row.position));
    if (proposed.size() > want) proposed.resize(want);
    return proposed;
  };
  policy.admit = [&next_confs, &budget_trimmed, &orch_ptr](
                     std::span<const std::uint32_t>, std::span<std::uint32_t> keep,
                     std::uint32_t wave_width, std::size_t band) {
    ASSERT_NE(orch_ptr, nullptr);
    const std::size_t width = keep.size();
    std::vector<std::span<const float>> confs(width);
    for (std::size_t i = 0; i < width; ++i) {
      ASSERT_GE(next_confs.size(), keep[i]);
      confs[i] = std::span<const float>(next_confs).first(keep[i]);
    }
    const auto admitted =
        orch_ptr->verify_width().AdmitMoeConfidence(confs, wave_width, band, 0.0f);
    ASSERT_EQ(admitted.size(), width);
    for (std::size_t i = 0; i < width; ++i) {
      const std::uint32_t before = keep[i];
      keep[i] = std::min(keep[i], admitted[i]);
      budget_trimmed += before - keep[i];
    }
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false,
                 .is_moe = true},
                std::move(policy));
  orch_ptr = &o;
  const std::array<std::uint32_t, 4> prompts = {40, 41, 42, 43};
  Prefill(prompts, &o);

  // Seed MoE C1/C2/C4 verify costs so low-confidence tails trim while
  // high-confidence tails use the wave's MoeBlockCap (C1: b<=5, C2: b<=3, C4: b<=3).
  o.ObserveVerifyCost(1U, 43U, 0U, 46.0);
  o.ObserveVerifyCost(1U, 43U, 1U, 50.0);
  o.ObserveVerifyCost(1U, 43U, 2U, 56.0);
  o.ObserveVerifyCost(1U, 43U, 3U, 64.0);
  o.ObserveVerifyCost(1U, 43U, 4U, 74.0);
  o.ObserveVerifyCost(1U, 43U, 5U, 82.0);
  o.ObserveVerifyCost(2U, 43U, 0U, 52.0);
  o.ObserveVerifyCost(2U, 43U, 1U, 60.0);
  o.ObserveVerifyCost(2U, 43U, 2U, 70.0);
  o.ObserveVerifyCost(2U, 43U, 3U, 82.0);
  o.ObserveVerifyCost(2U, 43U, 4U, 94.0);
  o.ObserveVerifyCost(2U, 43U, 5U, 106.0);
  o.ObserveVerifyCost(4U, 43U, 0U, 69.0);
  o.ObserveVerifyCost(4U, 43U, 1U, 82.0);
  o.ObserveVerifyCost(4U, 43U, 2U, 96.0);
  o.ObserveVerifyCost(4U, 43U, 3U, 110.0);

  // C1 Round 1 (cold-start): kDraft is capped to MoeColdStartCap(1, 0) = 4,
  // and ChooseSnappedWaveConfidenceBudgets trims verify down on low-confidence tail.
  next_confs = {0.95F, 0.90F, 0.05F, 0.05F, 0.05F, 0.05F, 0.05F};
  accept_ = {7U, 7U, 7U, 7U};
  const auto low_step = Unit(o, {0});
  ASSERT_FALSE(low_step.outcomes[0].refusal.has_value()) << low_step.outcomes[0].refusal->what;
  EXPECT_EQ(last_draft_rows, 4U);
  EXPECT_LE(low_step.outcomes[0].proposed.size(), 2U);
  EXPECT_FALSE(low_step.outcomes[0].full);
  EXPECT_GT(budget_trimmed, 0U);

  // C1 Round 2..4 (remaining cold-start steps): capped to MoeColdStartCap = 4.
  const std::uint64_t trimmed_before_high = budget_trimmed;
  next_confs = {0.99F, 0.99F, 0.99F, 0.99F, 0.99F, 0.99F, 0.99F};
  for (int i = 0; i < 3; ++i) {
    const auto cold_step = Unit(o, {0});
    ASSERT_FALSE(cold_step.outcomes[0].refusal.has_value()) << cold_step.outcomes[0].refusal->what;
    EXPECT_EQ(last_draft_rows, 4U);
    EXPECT_EQ(cold_step.outcomes[0].proposed.size(), 4U);
    EXPECT_EQ(verify_rows_[0].size(), 5U);
  }
  // C1 Round 5..6 (post-cold-start): expands to MoeBlockCap(1, 0) = 5 (6 verify
  // rows) with zero trim and reports out.full = true.
  for (int i = 0; i < 2; ++i) {
    const auto high_step = Unit(o, {0});
    ASSERT_FALSE(high_step.outcomes[0].refusal.has_value()) << high_step.outcomes[0].refusal->what;
    EXPECT_EQ(last_draft_rows, 5U);
    EXPECT_EQ(high_step.outcomes[0].proposed.size(), 5U);
    EXPECT_EQ(verify_rows_[0].size(), 6U);
    EXPECT_TRUE(high_step.outcomes[0].full);
  }
  EXPECT_EQ(budget_trimmed, trimmed_before_high);

  // C2: cold-start drafts & verifies MoeColdStartCap(2, 0) = 3 (4 rows/slot);
  // low-confidence trims down via live_moe_budget.
  const auto c2_high = Unit(o, {0, 1});
  for (const std::uint32_t slot : {0U, 1U}) {
    ASSERT_FALSE(c2_high.outcomes[slot].refusal.has_value())
        << c2_high.outcomes[slot].refusal->what;
    EXPECT_EQ(c2_high.outcomes[slot].proposed.size(), 3U);
    EXPECT_EQ(verify_rows_[slot].size(), 4U);
  }
  EXPECT_EQ(last_draft_rows, 3U);

  const std::uint64_t trimmed_before_c2_low = budget_trimmed;
  next_confs = {0.95F, 0.05F, 0.05F, 0.05F, 0.05F, 0.05F, 0.05F};
  const auto c2_low = Unit(o, {0, 1});
  for (const std::uint32_t slot : {0U, 1U}) {
    ASSERT_FALSE(c2_low.outcomes[slot].refusal.has_value()) << c2_low.outcomes[slot].refusal->what;
    EXPECT_LE(c2_low.outcomes[slot].proposed.size(), 1U);
  }
  EXPECT_GT(budget_trimmed, trimmed_before_c2_low);

  // C4: high-confidence drafts & verifies b=3 (4 rows/slot) and reports out.full = true;
  // low-confidence trims down via live_moe_budget.
  next_confs = {0.99F, 0.99F, 0.99F, 0.99F, 0.99F, 0.99F, 0.99F};
  const auto c4_high = Unit(o, {0, 1, 2, 3});
  for (std::uint32_t slot = 0; slot < 4U; ++slot) {
    ASSERT_FALSE(c4_high.outcomes[slot].refusal.has_value())
        << c4_high.outcomes[slot].refusal->what;
    EXPECT_EQ(c4_high.outcomes[slot].proposed.size(), 3U);
    EXPECT_EQ(verify_rows_[slot].size(), 4U);
    EXPECT_TRUE(c4_high.outcomes[slot].full);
  }
  EXPECT_EQ(last_draft_rows, 3U);

  const std::uint64_t trimmed_before_c4_low = budget_trimmed;
  next_confs = {0.95F, 0.05F, 0.05F, 0.05F, 0.05F, 0.05F, 0.05F};
  const auto c4_low = Unit(o, {0, 1, 2, 3});
  for (std::uint32_t slot = 0; slot < 4U; ++slot) {
    ASSERT_FALSE(c4_low.outcomes[slot].refusal.has_value()) << c4_low.outcomes[slot].refusal->what;
    EXPECT_LE(c4_low.outcomes[slot].proposed.size(), 1U);
  }
  EXPECT_GT(budget_trimmed, trimmed_before_c4_low);
}

TEST_F(DenseVerifyDecodingTest4, MoeBlockDrafterClampsHybridHistoryPreemptionToMoeBlockCap) {
  en::DrafterSpec block = Block(7);
  block.anchor_row = true;
  block.draft_before_limit = true;
  block.adaptive_verify = true;

  auto policy = Policy();
  policy.history_propose_match = [](std::uint32_t, std::span<const std::int32_t>,
                                    std::span<const std::int32_t>, std::size_t max_tokens,
                                    std::size_t, std::size_t) -> en::HistoryProposal {
    return {.tokens = std::vector<std::int32_t>(max_tokens, 77),
            .match_len = 16U,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block},
                 .combine = en::DecodingMode::Drafters::kCascade,
                 .row_invariant = false,
                 .history_depth = 15U,
                 .adaptive_history = false,
                 .is_moe = true},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts = {40, 41, 42, 43};
  Prefill(prompts, &o);

  o.ObserveVerifyCost(1U, 43U, 0U, 46.0);
  o.ObserveVerifyCost(4U, 43U, 0U, 69.0);
  accept_ = {16U, 16U, 16U, 16U};

  // On C1, MoE block drafter keeps full 16-row hybrid_history prompt-copy
  // preemption (15 proposals + 1 anchor). On C >= 2, it clamps hybrid_history
  // preemption to MoeBlockCap (<= 3 on C4) so multi-slot waves stay bounded.
  const auto c1_step = Unit(o, {0});
  ASSERT_FALSE(c1_step.outcomes[0].refusal.has_value()) << c1_step.outcomes[0].refusal->what;
  EXPECT_EQ(c1_step.outcomes[0].proposed.size(), 15U);
  EXPECT_EQ(verify_rows_[0].size(), 16U);

  const auto c4_step = Unit(o, {0, 1, 2, 3});
  for (std::uint32_t slot = 0; slot < 4U; ++slot) {
    ASSERT_FALSE(c4_step.outcomes[slot].refusal.has_value())
        << c4_step.outcomes[slot].refusal->what;
    EXPECT_LE(c4_step.outcomes[slot].proposed.size(), 3U);
    EXPECT_LE(verify_rows_[slot].size(), 4U);
  }
}

TEST_F(DenseVerifyDecodingTest, UncalibratedBlockDrafterHarmonizesWavePreemptionAtC2) {
  en::DrafterSpec block_spec;
  block_spec.stage = 1;
  block_spec.shape = en::DrafterSpec::Shape::kBlock;
  block_spec.max_depth = 3;
  block_spec.adaptive = false;
  block_spec.adaptive_ema = false;
  block_spec.adaptive_verify = false;
  block_spec.catch_up = false;
  block_spec.anchor_row = true;

  bool slot1_matches = false;
  std::array<std::uint32_t, 2> verify_wave_rows{0U, 0U};
  auto policy = Policy();
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    return std::vector<std::int32_t>(want, 33);
  };
  policy.history_propose_match = [&](std::uint32_t slot, std::span<const std::int32_t>,
                                     std::span<const std::int32_t> drafted, std::size_t want,
                                     std::size_t, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty()) return {};
    if (slot == 0U) {
      return {.tokens = std::vector<std::int32_t>(std::min<std::size_t>(7U, want), 77),
              .match_len = 12U,
              .source = llmp::execution::ProposalSource::kHistoryCopy};
    }
    if (slot1_matches) {
      return {.tokens = std::vector<std::int32_t>(std::min<std::size_t>(3U, want), 88),
              .match_len = 12U,
              .source = llmp::execution::ProposalSource::kHistoryCopy};
    }
    return {};
  };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t>,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    return en::Verdict{.keep = 1U, .tokens = {11}};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block_spec},
                 .history_depth = 15,
                 .adaptive_history = false},
                std::move(policy));
  const std::array<std::uint32_t, 2> prompts{32, 32};
  Prefill(prompts, &o);

  const auto run_step = [&]() {
    verify_wave_rows = {0U, 0U};
    const std::array<en::DecodeWork, 2> step_work{
        en::DecodeWork{.slot = 0, .history = history_[0], .left = 200, .greedy = true},
        en::DecodeWork{.slot = 1, .history = history_[1], .left = 200, .greedy = true}};
    return o.Step(step_work,
                  [&](std::span<const en::PendingWork> pending,
                      std::span<const en::SegmentWork> segments, const en::WaveReadback& readback) {
                    for (const auto& p : pending) verify_wave_rows[p.slot] = p.rows;
                    return en::RunWave(*runner_, *composer_, pending, segments, /*advance=*/false,
                                       {}, {}, {}, readback);
                  });
  };

  // Case 1: Only slot 0 matches history -> without costs, keep
  // both block drafters in one wave.
  slot1_matches = false;
  const auto rep1 = run_step();
  ASSERT_FALSE(rep1.outcomes[0].refusal) << rep1.outcomes[0].refusal->what;
  ASSERT_FALSE(rep1.outcomes[1].refusal) << rep1.outcomes[1].refusal->what;
  EXPECT_FALSE(rep1.outcomes[0].history_proposed);
  EXPECT_FALSE(rep1.outcomes[1].history_proposed);
  EXPECT_EQ(rep1.outcomes[0].proposed.size(), 3U);
  EXPECT_EQ(rep1.outcomes[1].proposed.size(), 3U);
  EXPECT_EQ(verify_wave_rows[0], 4U);
  EXPECT_EQ(verify_wave_rows[1], 4U);
  for (std::size_t s = 0; s < 2U; ++s) {
    history_[s].insert(history_[s].end(), rep1.outcomes[s].tokens.begin(),
                       rep1.outcomes[s].tokens.end());
  }

  // Case 2: Both slots match history with different lengths (7 vs 3) ->
  // wave-level preemption fires and harmonizes take to the uniform minimum (3).
  slot1_matches = true;
  const auto rep2 = run_step();
  ASSERT_FALSE(rep2.outcomes[0].refusal) << rep2.outcomes[0].refusal->what;
  ASSERT_FALSE(rep2.outcomes[1].refusal) << rep2.outcomes[1].refusal->what;
  EXPECT_TRUE(rep2.outcomes[0].history_proposed);
  EXPECT_TRUE(rep2.outcomes[1].history_proposed);
  EXPECT_EQ(rep2.outcomes[0].proposed.size(), 3U);
  EXPECT_EQ(rep2.outcomes[1].proposed.size(), 3U);
  EXPECT_EQ(verify_wave_rows[0], 4U);
  EXPECT_EQ(verify_wave_rows[1], 4U);
}

TEST_F(DenseVerifyDecodingTest4, MoeCompactBlockPreemptsAtC2AndC4WithoutDeadlock) {
  en::DrafterSpec block_spec{};
  block_spec.stage = 1;
  block_spec.max_depth = 7;
  block_spec.shape = en::DrafterSpec::Shape::kBlock;
  block_spec.adaptive = false;
  block_spec.adaptive_verify = true;
  block_spec.adaptive_verify_allow_plain = false;
  block_spec.catch_up = false;
  block_spec.anchor_row = true;

  std::array<std::uint32_t, 4> verify_wave_rows{};
  auto policy = Policy();
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte>, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    return std::vector<std::int32_t>(want, 7);
  };
  policy.history_propose_match = [](std::uint32_t, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t want,
                                    std::size_t min_own, std::size_t) -> en::HistoryProposal {
    if (!drafted.empty() || min_own > 8U) return {};
    return {.tokens = std::vector<std::int32_t>(want, 9),
            .match_len = 8U,
            .source = llmp::execution::ProposalSource::kHistoryCopy};
  };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t>,
                    std::span<const std::byte>) -> std::expected<en::Verdict, std::string> {
    return en::Verdict{.keep = 1U, .tokens = {11}};
  };

  auto o = Make({.kind = en::DecodingMode::Kind::kSpeculative,
                 .drafters = {block_spec},
                 .row_invariant = true,
                 .history_depth = 15,
                 .adaptive_history = false,
                 .is_moe = true},
                std::move(policy));
  const std::array<std::uint32_t, 4> prompts{32, 32, 32, 32};
  Prefill(prompts, &o);

  // Seed C=4 cost model so VerifyWidthSelector prefers preemption when history
  // matches with match_len == 8 and width == MoeBlockCap(4, 0) == 3.
  o.ObserveVerifyCost(4U, 32U, 0U, 10.0);
  o.ObserveVerifyCost(4U, 32U, 1U, 16.0);
  o.ObserveVerifyCost(4U, 32U, 2U, 20.0);
  o.ObserveVerifyOnlyCost(4U, 32U, 2U, 11.0);

  const std::array<en::DecodeWork, 4> c4_work{
      en::DecodeWork{.slot = 0, .history = history_[0], .left = 200, .greedy = true},
      en::DecodeWork{.slot = 1, .history = history_[1], .left = 200, .greedy = true},
      en::DecodeWork{.slot = 2, .history = history_[2], .left = 200, .greedy = true},
      en::DecodeWork{.slot = 3, .history = history_[3], .left = 200, .greedy = true}};
  const auto rep_c4 = o.Step(
      c4_work, [&](std::span<const en::PendingWork> pending,
                   std::span<const en::SegmentWork> segments, const en::WaveReadback& readback) {
        for (const auto& p : pending) verify_wave_rows[p.slot] = p.rows;
        return en::RunWave(*runner_, *composer_, pending, segments, /*advance=*/false, {}, {}, {},
                           readback);
      });
  const std::uint32_t expected_c4_cap =
      std::min<std::uint32_t>(3U, llmp::execution::VerifyWidthSelector::MoeBlockCap(4U, 0U));
  for (std::size_t s = 0; s < 4U; ++s) {
    ASSERT_FALSE(rep_c4.outcomes[s].refusal) << rep_c4.outcomes[s].refusal->what;
    EXPECT_TRUE(rep_c4.outcomes[s].history_proposed);
    EXPECT_EQ(rep_c4.outcomes[s].proposed.size(), expected_c4_cap);
    EXPECT_EQ(verify_wave_rows[s], 1U + expected_c4_cap);
  }
}

// BP-20: device-native chained sampled drafting & parallel speculative
// rejection verification on fake stream (zero logit readback, P==Q 100%
// acceptance, mixed greedy+sampled wave, hybrid MTP + history suffix).
TEST(ChainedGreedyDraftTest, ChainedSampledDraftAndGpuVerify) {
  constexpr std::uint32_t kNumSlots = 2;
  constexpr std::uint32_t kDraftDepth = 3;
  constexpr std::uint32_t kLocalVerifyRows = kDraftDepth + 2;  // room for hybrid suffix
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");      // NOLINT(concurrency-mt-unsafe)
  ASSERT_NE(scratch, nullptr);
  std::filesystem::create_directories(scratch);

  en::PagedNode node(en::NodeSettings{.compute_streams = 1,
                                      .slots = 2,
                                      .copy_lane = true,
                                      .slot_bytes = kExtent,
                                      .direct_steps = true});
  ASSERT_TRUE(node.Open());
  const std::uint64_t fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  const auto stages = StageStates(md::Rollback::kTruncate, /*fixed=*/false);
  ts::FakeSourceOptions o;
  for (const auto& s : stages) o.layouts.push_back(s.layout);
  constexpr std::uint32_t kVocab = 16;
  o.logits = kVocab;
  o.features = true;
  o.joined_inputs = true;
  o.retained = true;
  // Make P == Q with a smooth distribution over [0, 8) for P==Q 100% acceptance.
  o.transform_logits = [](pl::Phase, std::int32_t, std::int32_t, std::span<float> row) {
    for (std::size_t i = 0; i < row.size(); ++i) {
      row[i] = i < 8 ? (2.0F - 0.15F * static_cast<float>(i)) : -10.0F;
    }
  };
  o.sample = [](pl::Phase, std::int32_t, std::int32_t, std::span<const std::int32_t> row,
                std::int32_t chosen) {
    const auto params =
        llmp::execution::SamplingParams{.temperature = std::bit_cast<float>(row[0]),
                                        .top_k = std::bit_cast<std::uint32_t>(row[1]),
                                        .top_p = std::bit_cast<float>(row[2]),
                                        .min_p = std::bit_cast<float>(row[3])};
    const llmp::execution::SamplingKey key{
        .seed = std::uint64_t{std::bit_cast<std::uint32_t>(row[4])} |
                (std::uint64_t{std::bit_cast<std::uint32_t>(row[5])} << 32U),
        .stream = std::uint64_t{std::bit_cast<std::uint32_t>(row[6])} |
                  (std::uint64_t{std::bit_cast<std::uint32_t>(row[7])} << 32U),
        .position = std::uint64_t{std::bit_cast<std::uint32_t>(row[8])} |
                    (std::uint64_t{std::bit_cast<std::uint32_t>(row[9])} << 32U)};
    if (params.temperature == 0.0F) {
      return llmp::execution::SampleRecord{.token = chosen};
    }
    std::vector<float> logits(kVocab, -10.0F);
    for (std::size_t i = 0; i < 8; ++i) logits[i] = 2.0F - 0.15F * static_cast<float>(i);
    std::vector<llmp::execution::SamplingCandidate> scratch;
    return llmp::execution::SampleRow(logits, params, key, scratch, -1,
                                      std::bit_cast<std::uint32_t>(row[11]));
  };
  auto src = std::make_unique<ts::FakeStepSource>(std::move(o));

  en::RunnerConfig config;
  config.slots = {.model = "FakeChainedSampled",
                  .slots = kNumSlots,
                  .stages = stages,
                  .spec = {},
                  .read_align = 256,
                  .spill_place = {},
                  .spill_directory = scratch,
                  .invalidate = {},
                  .drop_plans = {}};
  const auto wide = [&](std::uint16_t stage, pl::Phase phase, std::uint32_t rows,
                        std::uint32_t align, bool greedy, bool sampled = false) {
    std::vector<pl::Segment> segments;
    for (std::uint8_t s = 0; s < kNumSlots; ++s) {
      auto seg = Seg(s, kContext - rows, rows, align);
      seg.greedy = greedy;
      seg.sampled = sampled;
      seg.outputs = greedy && phase == pl::Phase::kDraft ? 1U : rows;
      segments.push_back(seg);
    }
    return Shape(stage, phase, std::move(segments), align);
  };
  config.setup_shapes = {wide(0, pl::Phase::kPrefill, kChunk, 256, false),
                         wide(0, pl::Phase::kVerify, kLocalVerifyRows, 256, true),
                         wide(kMtp, pl::Phase::kDraft, kChunk, 512, true),
                         wide(kMtp, pl::Phase::kDraft, kChunk, 512, true, true),
                         wide(kAssistant, pl::Phase::kDraft, kChunk, 256, true),
                         wide(kAssistant, pl::Phase::kDraft, kChunk, 256, true, true)};
  config.launch = [](llmp::providers::AddressRange)
      -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
    return std::make_unique<kn::RecordingLaunch>();
  };
  config.max_verify_rows = kLocalVerifyRows;
  config.max_sampled_draft_rows = kDraftDepth;
  config.draft_logit_width = kVocab;

  auto created = en::ModelRunner::Create(node, std::move(config), std::move(src), 0, 0);
  ASSERT_TRUE(created.has_value()) << created.error();
  auto runner = std::move(*created);
  ASSERT_TRUE(runner->Setup());
  ASSERT_TRUE(
      node.MapWorkspace(runner->activations_needed(), std::max(runner->pool_needed(), kExtent)));
  ASSERT_TRUE(node.Start(Bytes(fixed + (64 * kExtent))));
  ASSERT_TRUE(runner->Register());
  node.Run();
  ASSERT_TRUE(runner->Bind());
  const std::array<std::uint32_t, 2> sel_slots{0, 1};
  ASSERT_TRUE(runner->slots().SelectSlots(sel_slots));
  ASSERT_TRUE(node.BeginRequest(0, runner->slots().execution(), "chained sampled test"));
  auto composer = en::WaveComposer::For(Caps(kNumSlots), runner->slots());
  ASSERT_TRUE(composer.has_value()) << composer.error();

  en::DrafterSpec spec = Mtp(kDraftDepth);
  spec.features = true;
  spec.device_tokens = true;
  spec.device_sampling = true;

  en::DecodingPolicy policy;
  policy.propose =
      [](std::uint32_t, std::size_t, std::span<const std::byte> out, std::uint32_t want,
         std::span<const float>) -> std::expected<std::vector<std::int32_t>, std::string> {
    std::vector<std::int32_t> tokens(want);
    std::memcpy(tokens.data(), out.data(), tokens.size() * sizeof(std::int32_t));
    return tokens;
  };
  policy.judge = [](std::uint32_t, std::uint32_t, std::span<const std::int32_t> verified,
                    std::span<const std::byte> out) -> std::expected<en::Verdict, std::string> {
    const std::size_t rows = verified.size();
    std::vector<std::int32_t> target_tokens(rows, 0);
    if (out.size() == rows * sizeof(std::int32_t)) {
      std::memcpy(target_tokens.data(), out.data(), out.size());
    } else {
      constexpr std::size_t kRecBytes = llmp::execution::kSampleRecordWords * sizeof(std::int32_t);
      if (out.size() != rows * kRecBytes) {
        return std::unexpected("unexpected verify output bytes");
      }
      for (std::size_t r = 0; r < rows; ++r) {
        std::memcpy(&target_tokens[r], out.data() + (r * kRecBytes), sizeof(std::int32_t));
      }
    }
    en::Verdict v;
    for (std::size_t m = 0;; ++m) {
      if (m + 1 >= rows || target_tokens[m] != verified[m + 1]) {
        v.keep = static_cast<std::uint32_t>(m + 1);
        v.tokens.assign(verified.begin() + 1,
                        verified.begin() + 1 + static_cast<std::ptrdiff_t>(m));
        v.tokens.push_back(target_tokens[m]);
        return v;
      }
    }
  };

  bool trim = false;
  policy.admit = [&](std::span<const std::uint32_t>, std::span<std::uint32_t> keep, std::uint32_t,
                     std::size_t) {
    if (trim) keep[0] = 1U;
  };
  policy.history_propose_match = [](std::uint32_t, std::span<const std::int32_t>,
                                    std::span<const std::int32_t> drafted, std::size_t, std::size_t,
                                    std::size_t) -> en::HistoryProposal {
    if (drafted.size() != 1U) return {};
    return {.tokens = {14, 15}, .match_len = 16U};
  };

  auto dec = en::DecodingOrchestrator::Make(
      *runner, *composer,
      {.kind = en::DecodingMode::Kind::kSpeculative, .drafters = {spec}, .history_depth = 3U},
      std::move(policy));
  ASSERT_TRUE(dec.has_value()) << dec.error();

  std::vector<std::vector<std::int32_t>> histories(kNumSlots);
  for (std::uint32_t s = 0; s < kNumSlots; ++s) {
    histories[s].assign(20, static_cast<std::int32_t>(s + 1));
    std::vector<en::SegmentWork> seg_w{{.tokens = std::span(histories[s]).first(19)}};
    std::vector<en::PendingWork> p_w{
        {.slot = s, .stage = 0, .phase = pl::Phase::kPrefill, .past = 0, .rows = 19, .outputs = 1}};
    auto pre = en::RunWave(*runner, *composer, p_w, seg_w, /*advance=*/true);
    ASSERT_FALSE(pre.outcomes[0].refusal) << pre.outcomes[0].refusal->what;
    const en::PromptCatchUp cu{.slot = s, .first = 0, .history = histories[s], .restart = true};
    ASSERT_TRUE(dec->CatchUpPrompt(std::span(&cu, 1)));
  }

  // 1. C1 sampled MTP3 with P == Q => 100% acceptance, 2 device jobs, 0 logit readback.
  const auto srow = llmp::execution::PackSampleRow(
      {.temperature = 0.7F, .top_p = 0.95F},
      llmp::execution::SamplingKey{.seed = 1234, .stream = 0, .position = 0});
  (void)node.TakeTimes(0);
  const std::array<en::DecodeWork, 1> c1_work{en::DecodeWork{.slot = 0,
                                                             .history = histories[0],
                                                             .left = 64,
                                                             .greedy = true,
                                                             .sample = srow,
                                                             .sample_drafts = true}};
  const auto c1_rep = dec->Step(c1_work);
  ASSERT_FALSE(c1_rep.outcomes[0].refusal) << c1_rep.outcomes[0].refusal->what;
  EXPECT_FALSE(en::DraftLogitsReadbackEnabled(*runner));
  EXPECT_EQ(runner->chained_drafts(), 1U);
  EXPECT_EQ(c1_rep.outcomes[0].proposed.size(), kDraftDepth);
  EXPECT_EQ(c1_rep.outcomes[0].kept, kDraftDepth + 1U)
      << "P == Q sampled MTP must accept all 3 drafts + bonus";
  EXPECT_EQ(node.TakeTimes(0).steps, 2U);  // 1 chained draft job + 1 greedy kVerify job
  histories[0].insert(histories[0].end(), c1_rep.outcomes[0].tokens.begin(),
                      c1_rep.outcomes[0].tokens.end());

  // 2. Mixed C2 wave (slot 0 sampled + slot 1 greedy) runs in 1 chained draft + 1 verify job.
  (void)node.TakeTimes(0);
  const std::array<en::DecodeWork, 2> c2_work{
      en::DecodeWork{.slot = 0,
                     .history = histories[0],
                     .left = 64,
                     .greedy = true,
                     .sample = srow,
                     .sample_drafts = true},
      en::DecodeWork{.slot = 1, .history = histories[1], .left = 64, .greedy = true}};
  const auto c2_rep = dec->Step(c2_work);
  ASSERT_FALSE(c2_rep.outcomes[0].refusal) << c2_rep.outcomes[0].refusal->what;
  ASSERT_FALSE(c2_rep.outcomes[1].refusal) << c2_rep.outcomes[1].refusal->what;
  EXPECT_EQ(runner->chained_drafts(), 2U);
  EXPECT_EQ(c2_rep.outcomes[0].kept, kDraftDepth + 1U);
  EXPECT_EQ(c2_rep.outcomes[1].proposed.size(), kDraftDepth);
  EXPECT_EQ(node.TakeTimes(0).steps,
            3U);  // 1 drain (slot 0 kept all 4) + 1 chained draft + 1 verify

  // After admission only the first row has Q logits. The history suffix
  // must use point masses and retain the target's original position keys.
  trim = true;
  histories[0].insert(histories[0].end(), c2_rep.outcomes[0].tokens.begin(),
                      c2_rep.outcomes[0].tokens.end());
  auto next = c1_work;
  next[0].history = histories[0];
  const auto mixed = dec->Step(
      next, [&](std::span<const en::PendingWork> pending, std::span<const en::SegmentWork> segments,
                const en::WaveReadback& readback) {
        EXPECT_TRUE(segments[0].sampled_verify);
        EXPECT_EQ(segments[0].sampled_verify_neural_rows, 1U);
        for (std::size_t i = 0; i < segments[0].tokens.size(); ++i) {
          auto expected = llmp::execution::PackSampleRow(
              {.temperature = 0.7F, .top_p = 0.95F},
              {.seed = 1234, .stream = 0, .position = histories[0].size() + i});
          EXPECT_TRUE(std::ranges::equal(
              segments[0].sample.subspan(i * expected.size(), expected.size()), expected));
        }
        return en::RunWave(*runner, *composer, pending, segments, false, {}, {}, {}, readback);
      });
  ASSERT_FALSE(mixed.outcomes[0].refusal) << mixed.outcomes[0].refusal->what;
  EXPECT_EQ(mixed.outcomes[0].history_chained, 2U);
  EXPECT_EQ(mixed.outcomes[0].kept, 2U);
  EXPECT_LT(mixed.outcomes[0].tokens.back(), 8);

  EXPECT_TRUE(node.EndRequest(0));
  std::array<en::PagedModel*, 1> models = {runner.get()};
  EXPECT_TRUE(node.TearDown(models));
}

}  // namespace
