// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Teacher-forced draft scores and selector walks of a DFlash2 drafter
// composed with its target, on serving's component build
// (runtime/component_build.h), for the D-gate's draft-logit check
// (benchmarks/dflash_teacher_forced.cc, docs/experiments/m35-qwen38-27b-dflash2)
// and its regression test against the committed llama.cpp golden. One
// owner, driven as tools/reference/dflash_logits.cc drives llama.cpp: the
// target prefills the IDs before the first anchor in CHUNK-row chunks, then
// for each anchor position p in [first, last] the drafter runs one block
// (its anchor ids[p], then mask tokens, at positions p .. p + block - 1)
// over the injected features of positions 0 .. p - 1 alone, twice: once for
// its mask rows' logits (row i scores ids[p + i]: one Row, a float64
// log-softmax over the whole vocabulary, depth i) and once greedy for its
// selector's walk (Walk: the walk's token a mask row); then the target runs
// position p (one row), whose injection writes p's cells over the block's.
// Header-only: test and benchmark support, never a production target's
// (CUDA builds; links llmp_runtime_serving).

#ifndef LLMP_TESTS_SUPPORT_DFLASH_TEACHER_FORCED_H_
#define LLMP_TESTS_SUPPORT_DFLASH_TEACHER_FORCED_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "config/node_config.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "engine/support.h"
#include "runtime/component_build.h"
#include "runtime/model_settings.h"

namespace llmp::test_support::dflash {

struct Row {
  std::uint32_t depth = 0;   // the block row (1 .. block - 1)
  std::size_t position = 0;  // the scored ID's position: the anchor's plus depth
  std::int32_t target = 0;
  double target_logprob = 0;
  std::vector<std::pair<std::int32_t, double>> top;  // the top K, most likely first
};

struct Walk {
  std::size_t anchor = 0;
  std::vector<std::int32_t> tokens;  // the walk's token of each mask row
};

struct Result {
  std::vector<Row> rows;
  std::vector<Walk> walks;
};

struct Options {
  std::filesystem::path store;  // holds both artifacts
  std::string target, drafter;  // their IDs
  std::string architecture = "qwen35", container = "gguf";
  std::uint32_t chunk = 512;      // the target's prefill chunk before the first anchor
  std::uint32_t context = 10240;  // the slot's context
  std::uint32_t block = 8;        // rows a block: the anchor and block - 1 mask rows
  std::int32_t mask = 0;          // the mask token
  std::size_t first = 1, last = 0;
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
                                std::uint32_t rows, std::uint32_t outputs, std::uint32_t context,
                                bool greedy) {
  return {.stage = stage,
          .phase = phase,
          .segments = {{.slot = 0,
                        .rows = rows,
                        .past = past,
                        .read_cells = ReadOf(past + rows, context),
                        .outputs = outputs,
                        .group = 0,
                        .want_head = outputs != 0,
                        .greedy = greedy}},
          .row_invariant = false,
          .read_align = kAlign};
}

inline Row Scores(std::span<const float> logits, std::uint32_t depth, std::size_t position,
                  std::int32_t target, int top_k, std::vector<double>& row,
                  std::vector<int>& order) {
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
  Row out{.depth = depth,
          .position = position,
          .target = target,
          .target_logprob = row[static_cast<std::size_t>(target)] - shift,
          .top = {}};
  for (int t = 0; t < k; ++t) {
    const auto id = order[static_cast<std::size_t>(t)];
    out.top.emplace_back(id, row[static_cast<std::size_t>(id)] - shift);
  }
  return out;
}

// The target's rows [start, end), one step.
inline engine::Status Target(engine::ModelRunner& runner, std::span<const std::int32_t> ids,
                             std::uint32_t start, std::uint32_t end, const Options& o) {
  namespace en = engine;
  namespace pl = planner;
  if (auto r = runner.slots().ReserveStateThrough(0, end, kAlign); !r) return r;
  const std::array<en::SegmentWork, 1> work = {
      en::SegmentWork{.tokens = ids.subspan(start, end - start)}};
  auto ran = runner.RunStep(
      {.shape = Shape(0, pl::Phase::kPrefill, start, end - start, 0, o.context, false),
       .work = work,
       .step_bytes = {},
       .advance = true,
       .ahead = {}});
  if (!ran) return en::support::Error(ran.error().what);
  return {};
}

// The drafter's block at anchor p: its outputs' bytes.
inline std::expected<std::vector<std::byte>, std::string> Block(engine::ModelRunner& runner,
                                                                std::span<const std::int32_t> block,
                                                                std::uint32_t p, const Options& o,
                                                                bool greedy) {
  namespace en = engine;
  namespace pl = planner;
  const auto rows = static_cast<std::uint32_t>(block.size());
  if (auto r = runner.slots().ReserveStateThrough(0, p + rows, kAlign, 1); !r)
    return std::unexpected(r.error());
  const std::array<en::SegmentWork, 1> work = {en::SegmentWork{.tokens = block}};
  auto drew =
      runner.RunStep({.shape = Shape(1, pl::Phase::kDraft, p, rows, rows - 1, o.context, greedy),
                      .work = work,
                      .step_bytes = {},
                      .advance = false,
                      .ahead = {}});
  if (!drew) return std::unexpected(drew.error().what);
  if (drew->outputs.size() != 1)
    return std::unexpected("a drafter step without its owner's outputs");
  const std::span<const std::byte> bytes = drew->outputs.front();
  return std::vector<std::byte>(bytes.begin(), bytes.end());
}

inline engine::Status Score(engine::ModelRunner& runner, std::span<const std::int32_t> ids,
                            const Options& o, std::uint32_t vocab, Result& out) {
  namespace en = engine;
  if (auto r = runner.slots().Clear(0); !r) return r;
  std::vector<double> row(vocab);
  std::vector<int> order(vocab);
  const auto n = static_cast<std::uint32_t>(ids.size());
  const auto first = static_cast<std::uint32_t>(o.first);
  // The prefix before the first anchor, in chunks.
  for (std::uint32_t start = 0; start < first; start += o.chunk) {
    if (auto r = Target(runner, ids, start, std::min(first, start + o.chunk), o); !r) return r;
  }
  std::vector<std::int32_t> block(o.block, o.mask);
  for (std::uint32_t p = first; p <= o.last; ++p) {
    block.front() = ids[p];
    auto raw = Block(runner, block, p, o, false);
    if (!raw) return en::support::Error(raw.error());
    const std::size_t mask_rows = o.block - 1;
    if (raw->size() < mask_rows * vocab * sizeof(float))
      return en::support::Error("a drafter block's logits are not every mask row's");
    for (std::uint32_t i = 1; i < o.block; ++i) {
      const std::size_t pos = std::size_t{p} + i;
      if (pos >= n) break;
      std::vector<float> logits(vocab);
      std::memcpy(logits.data(), raw->data() + (std::size_t{i - 1} * vocab * sizeof(float)),
                  std::size_t{vocab} * sizeof(float));
      if (!std::ranges::all_of(logits, [](float v) { return std::isfinite(v); }))
        return en::support::Error("a drafter row's logits are not finite");
      out.rows.push_back(Scores(logits, i, pos, ids[pos], o.top_k, row, order));
    }
    auto walked = Block(runner, block, p, o, true);
    if (!walked) return en::support::Error(walked.error());
    if (walked->size() < mask_rows * sizeof(std::int32_t))
      return en::support::Error("a drafter block's walk is not every mask row's");
    Walk w{.anchor = p, .tokens = std::vector<std::int32_t>(mask_rows)};
    std::memcpy(w.tokens.data(), walked->data(), mask_rows * sizeof(std::int32_t));
    out.walks.push_back(std::move(w));
    // The target's row p: its injection writes p's cells.
    if (p + 1 < n)
      if (auto r = Target(runner, ids, p, p + 1, o); !r) return r;
  }
  return {};
}
}  // namespace detail

// The drafter's scores and walks of anchors [first, last].
inline std::expected<Result, std::string> TeacherForced(const Options& o,
                                                        std::span<const std::int32_t> ids) {
  namespace en = engine;
  namespace pl = planner;
  namespace rt = runtime;
  using detail::kHost;
  if (o.chunk < 1 || o.top_k < 1 || o.block < 2 || o.first < 1 || o.last < o.first ||
      o.last + 1 >= ids.size() || o.context < ids.size() + o.block || ids.size() < 3)
    return std::unexpected("chunk, top K, block, anchors, context or IDs out of range");
  config::ModelEntry entry;
  entry.name = "dflash-teacher-forced";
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
  settings.draft_rows.value = o.block - 1;
  settings.wave_read_align.value = detail::kAlign;

  en::PagedNode node{{.slot_bytes = en::kSlabSlotBytes}};
  std::shared_ptr<void> keep;
  std::unique_ptr<en::ModelRunner> runner;
  std::vector<en::PagedModel*> entered;
  Result result;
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
    // widest, at the IDs' end.
    const auto n = static_cast<std::uint32_t>(ids.size());
    const std::uint32_t chunk = std::min<std::uint32_t>(o.chunk, n);
    const std::uint32_t at = n - o.block;
    // The widest prefill chunk ends by the first anchor, inside the IDs (a
    // chunk wider than the block would otherwise reach past the context).
    parts->config.setup_shapes.push_back(
        detail::Shape(0, pl::Phase::kPrefill, n - chunk, chunk, 0, o.context, false));
    parts->config.setup_shapes.push_back(
        detail::Shape(0, pl::Phase::kPrefill, at, 1, 0, o.context, false));
    for (const bool greedy : {false, true})
      parts->config.setup_shapes.push_back(
          detail::Shape(1, pl::Phase::kDraft, at, o.block, o.block - 1, o.context, greedy));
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
    return node.WithRequest(0, runner->slots().execution(), "DFlash2 teacher-forced scores",
                            [&] { return detail::Score(*runner, ids, o, vocab, result); });
  };
  const auto done = execute();
  const auto retired = node.TearDown(entered);
  if (!retired) {
    std::ignore = runner.release();  // its memory may still be in use
    return std::unexpected(retired.error());
  }
  runner.reset();
  if (!done) return std::unexpected(done.error());
  return result;
}

}  // namespace llmp::test_support::dflash

#endif  // LLMP_TESTS_SUPPORT_DFLASH_TEACHER_FORCED_H_
