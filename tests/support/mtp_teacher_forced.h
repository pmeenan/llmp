// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Teacher-forced full-vocabulary scores of an MTP drafter composed with its
// target, on serving's component build (runtime/component_build.h), for the
// D-gate's draft-logit check (benchmarks/mtp_teacher_forced.cc,
// docs/experiments/m35-qwen38-27b-mtp) and its regression test against the
// committed llama.cpp golden. One owner; the IDs in CHUNK-row target
// prefill chunks (no head: the target's final norm writes the drafter's
// feature tap of every row), each followed by the drafter's step over the
// same positions, every row an output, as the engine's catch-up reads them
// (engine/decoding.cc): row q holds token ids[q] at position q and the
// target's feature of q - 1; its first row is position 1 (the catch-up's: a
// prompt's position 0 has no feature). The drafter's logits of row q score
// ids[q + 1]: one Row a position p = q + 1 >= 2, a float64 log-softmax over
// the whole vocabulary. Header-only: test and benchmark support, never a
// production target's (CUDA builds; links llmp_runtime_serving).

#ifndef LLMP_TESTS_SUPPORT_MTP_TEACHER_FORCED_H_
#define LLMP_TESTS_SUPPORT_MTP_TEACHER_FORCED_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "config/node_config.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "engine/support.h"
#include "runtime/component_build.h"
#include "runtime/model_settings.h"

namespace llmp::test_support::mtp {

struct Row {
  std::size_t position = 0;  // the scored ID's position (>= 2)
  std::int32_t target = 0;
  double target_logprob = 0;
  std::vector<std::pair<std::int32_t, double>> top;  // the top K, most likely first
};

struct Options {
  std::filesystem::path store;  // holds both artifacts
  std::string target, drafter;  // their IDs
  std::string architecture = "qwen35", container = "gguf";
  std::uint32_t chunk = 128;
  std::uint32_t context = 10240;
  int top_k = 20;
  std::filesystem::path scratch;  // the runner's spill directory
};

namespace detail {
inline constexpr std::uint64_t kHost = 256ULL << 20U;
inline constexpr std::uint32_t kAlign = 256;

inline std::uint32_t ReadOf(std::uint32_t end, std::uint32_t context) {
  return std::min(context, (end + kAlign - 1) / kAlign * kAlign);
}

inline planner::StepShape Shape(std::uint16_t stage, planner::Phase phase, std::uint32_t past,
                                std::uint32_t rows, std::uint32_t outputs, std::uint32_t context) {
  return {.stage = stage,
          .phase = phase,
          .segments = {{.slot = 0,
                        .rows = rows,
                        .past = past,
                        .read_cells = ReadOf(past + rows, context),
                        .outputs = outputs,
                        .group = 0,
                        .want_head = outputs != 0,
                        .greedy = false}},
          .row_invariant = false,
          .read_align = kAlign};
}

inline Row Scores(std::span<const float> logits, std::size_t position, std::int32_t target,
                  int top_k, std::vector<double>& row, std::vector<int>& order) {
  const int n = static_cast<int>(logits.size());
  double top = -INFINITY;
  for (int v = 0; v < n; ++v) {
    row[static_cast<std::size_t>(v)] = logits[static_cast<std::size_t>(v)];
    top = std::max(top, row[static_cast<std::size_t>(v)]);
  }
  double total = 0.0;
  for (int v = 0; v < n; ++v) total += std::exp(row[static_cast<std::size_t>(v)] - top);
  const double shift = top + std::log(total);
  const int k = std::min(top_k, n);
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
    return row[static_cast<std::size_t>(a)] > row[static_cast<std::size_t>(b)] ||
           (row[static_cast<std::size_t>(a)] == row[static_cast<std::size_t>(b)] && a < b);
  });
  Row out{.position = position,
          .target = target,
          .target_logprob = row[static_cast<std::size_t>(target)] - shift,
          .top = {}};
  for (int t = 0; t < k; ++t) {
    const auto id = order[static_cast<std::size_t>(t)];
    out.top.emplace_back(id, row[static_cast<std::size_t>(id)] - shift);
  }
  return out;
}

inline engine::Status Score(engine::ModelRunner& runner, std::span<const std::int32_t> ids,
                            const Options& o, std::uint32_t vocab, std::vector<Row>& out) {
  namespace en = engine;
  namespace pl = planner;
  if (auto r = runner.slots().Clear(0); !r) return r;
  std::vector<double> row(vocab);
  std::vector<int> order(vocab);
  const auto n = static_cast<std::uint32_t>(ids.size());
  if (!runner.slots().layout(1).borrowed.empty()) {
    // A borrowed-state drafter (e.g., gemma4-assistant) attends over the
    // target's committed KV at `past == committed`, so step the target one
    // position at a time and score each draft row q against ids[q + 1].
    if (auto r = runner.slots().ReserveStateThrough(0, n, kAlign); !r) return r;
    const std::array<en::SegmentWork, 1> first_tok = {en::SegmentWork{.tokens = ids.subspan(0, 1)}};
    auto init = runner.RunStep({.shape = Shape(0, pl::Phase::kPrefill, 0, 1, 0, o.context),
                                .work = first_tok,
                                .step_bytes = {},
                                .advance = true,
                                .ahead = {}});
    if (!init) return en::support::Error(init.error().what);
    for (std::uint32_t q = 1; q + 1 < n; ++q) {
      {
        auto b = runner.slots().Borrow(0, 0);
        if (!b) return en::support::Error(b.error());
        const std::array<en::SegmentWork, 1> draft = {
            en::SegmentWork{.tokens = ids.subspan(q, 1),
                            .feature = {.kind = en::FeatureFrom::Kind::kTap, .position = q - 1}}};
        auto drew = runner.RunStep({.shape = Shape(1, pl::Phase::kDraft, q, 1, 1, o.context),
                                    .work = draft,
                                    .step_bytes = {},
                                    .advance = false,
                                    .ahead = {}});
        if (!drew) return en::support::Error(drew.error().what);
        if (drew->outputs.size() != 1)
          return en::support::Error("a drafter step without its one owner's outputs");
        const std::span<const std::byte> bytes = drew->outputs.front();
        if (bytes.size() < std::size_t{vocab} * sizeof(float))
          return en::support::Error("a drafter step's logits are not every row's");
        const std::span<const float> logits{reinterpret_cast<const float*>(bytes.data()), vocab};
        if (!std::ranges::all_of(logits, [](float v) { return std::isfinite(v); }))
          return en::support::Error("a drafter row's logits are not finite");
        out.push_back(Scores(logits, q + 1, ids[q + 1], o.top_k, row, order));
      }
      const std::array<en::SegmentWork, 1> step_tok = {
          en::SegmentWork{.tokens = ids.subspan(q, 1)}};
      auto ran = runner.RunStep({.shape = Shape(0, pl::Phase::kDecode, q, 1, 0, o.context),
                                 .work = step_tok,
                                 .step_bytes = {},
                                 .advance = true,
                                 .ahead = {}});
      if (!ran) return en::support::Error(ran.error().what);
    }
    return {};
  }
  for (std::uint32_t start = 0; start < n; start += o.chunk) {
    const std::uint32_t rows = std::min(o.chunk, n - start);
    if (auto r = runner.slots().ReserveStateThrough(0, start + rows, kAlign); !r) return r;
    const std::array<en::SegmentWork, 1> target = {
        en::SegmentWork{.tokens = ids.subspan(start, rows)}};
    auto ran = runner.RunStep({.shape = Shape(0, pl::Phase::kPrefill, start, rows, 0, o.context),
                               .work = target,
                               .step_bytes = {},
                               .advance = true,
                               .ahead = {}});
    if (!ran) return en::support::Error(ran.error().what);
    // The drafter's rows: positions first..start + rows - 1, features from
    // first - 1 (the target's tap: this chunk's rows and the one before).
    const std::uint32_t first = std::max<std::uint32_t>(start, 1);
    const std::uint32_t drafted = start + rows - first;
    if (drafted == 0) continue;
    if (auto r = runner.slots().ReserveStateThrough(0, start + rows, kAlign, 1); !r) return r;
    const std::array<en::SegmentWork, 1> draft = {
        en::SegmentWork{.tokens = ids.subspan(first, drafted),
                        .feature = {.kind = en::FeatureFrom::Kind::kTap, .position = first - 1}}};
    auto drew =
        runner.RunStep({.shape = Shape(1, pl::Phase::kDraft, first, drafted, drafted, o.context),
                        .work = draft,
                        .step_bytes = {},
                        .advance = false,
                        .ahead = {}});
    if (!drew) return en::support::Error(drew.error().what);
    if (drew->outputs.size() != 1)
      return en::support::Error("a drafter step without its one owner's outputs");
    const std::span<const std::byte> bytes = drew->outputs.front();
    if (bytes.size() < std::size_t{drafted} * vocab * sizeof(float))
      return en::support::Error("a drafter step's logits are not every row's");
    for (std::uint32_t r = 0; r < drafted; ++r) {
      const std::size_t p = first + r + 1;  // the position this row scores
      if (p >= n) break;
      const std::span<const float> logits{
          reinterpret_cast<const float*>(bytes.data()) + (std::size_t{r} * vocab), vocab};
      if (!std::ranges::all_of(logits, [](float v) { return std::isfinite(v); }))
        return en::support::Error("a drafter row's logits are not finite");
      out.push_back(Scores(logits, p, ids[p], o.top_k, row, order));
    }
  }
  return {};
}
}  // namespace detail

// The drafter's scores of ids[2..]: one Row a position, in order.
inline std::expected<std::vector<Row>, std::string> TeacherForced(
    const Options& o, std::span<const std::int32_t> ids) {
  namespace en = engine;
  namespace pl = planner;
  namespace rt = runtime;
  using detail::kHost;
  if (o.chunk < 2 || o.top_k < 1 || o.context < ids.size() || ids.size() < 3)
    return std::unexpected("chunk, top K, context or IDs out of range");
  config::ModelEntry entry;
  entry.name = "mtp-teacher-forced";
  entry.artifact = o.target;
  entry.drafter = o.drafter;
  rt::ModelSettings settings;
  settings.name = entry.name;
  settings.architecture = o.architecture;
  settings.container = o.container;
  settings.context.value = o.context;
  settings.prefill_chunk.value = o.chunk;
  settings.max_slots.value = 1;
  settings.speculation.value = true;
  settings.draft_rows.value = 3;
  settings.wave_read_align.value = detail::kAlign;

  en::PagedNode node{{.slot_bytes = en::kSlabSlotBytes}};
  std::shared_ptr<void> keep;
  std::unique_ptr<en::ModelRunner> runner;
  std::vector<en::PagedModel*> entered;
  std::vector<Row> rows;
  const auto execute = [&]() -> en::Status {
    if (auto r = node.Open(); !r) return r;
    const rt::LlmBuild build = rt::ComponentLlmBuild(node, o.store, entry, 0, {});
    auto parts = build(settings);
    if (!parts) return en::support::Error(parts.error());
    keep = std::move(parts->keep);
    const std::uint32_t vocab = parts->logit_width;
    if (vocab == 0) return en::support::Error("the build names no head width");
    parts->config.slots.spill_directory = o.scratch;
    // The runner sizes its host staging by its setup shapes: these steps'
    // widest (a chunk's target prefill and the drafter's every-row head),
    // at the document's last chunk.
    const auto n = static_cast<std::uint32_t>(ids.size());
    const std::uint32_t last = n > o.chunk ? n - o.chunk : 1;
    parts->config.setup_shapes.push_back(
        detail::Shape(0, pl::Phase::kPrefill, last, std::min(o.chunk, n), 0, o.context));
    parts->config.setup_shapes.push_back(detail::Shape(
        1, pl::Phase::kDraft, last, std::min(o.chunk, n - 1), std::min(o.chunk, n - 1), o.context));
    auto created =
        en::ModelRunner::Create(node, std::move(parts->config), std::move(parts->source), 0, 0);
    if (!created) return en::support::Error(created.error());
    runner = std::move(*created);
    entered.push_back(runner.get());
    if (auto r = runner->Setup(); !r) return r;
    if (auto r =
            node.MapWorkspace(runner->activations_needed(),
                              std::max<std::uint64_t>(runner->pool_needed(), en::kPagedExtent));
        !r)
      return r;
    const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    node.SetHostFloor(runner->host_input_bytes() + runner->plan_floor_bytes() + kHost);
    if (auto r = node.Start(base::Bytes(fixed + (runner->weights().size() * en::kPagedExtent) +
                                        (2 * node.StateCapacity()) + kHost));
        !r)
      return r;
    if (auto r = runner->Register(); !r) return r;
    node.Run();
    if (auto r = runner->Bind(); !r) return r;
    if (!node.ChargeHost(kHost, false))
      return en::support::Error("caller publication funding refused");
    struct Grant {
      en::PagedNode& node;
      ~Grant() { node.UnchargeHost(kHost); }
    } grant{node};
    if (auto r = runner->slots().SelectSlots(std::array<std::uint32_t, 1>{0}); !r) return r;
    return node.WithRequest(0, runner->slots().execution(), "MTP teacher-forced scores",
                            [&] { return detail::Score(*runner, ids, o, vocab, rows); });
  };
  const auto done = execute();
  const auto retired = node.TearDown(entered);
  if (!retired) {
    std::ignore = runner.release();  // its memory may still be in use
    return std::unexpected(retired.error());
  }
  runner.reset();
  if (!done) return std::unexpected(done.error());
  return rows;
}

}  // namespace llmp::test_support::mtp

#endif  // LLMP_TESTS_SUPPORT_MTP_TEACHER_FORCED_H_
