// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Qwen3.8-27B DFlash2 drafter's draft logits and selector walks against
// llama.cpp's own (docs/experiments/m35-qwen38-27b-dflash2): the committed
// golden (tools/reference/qwen38_dflash2_golden.py: the pinned
// llmp-llamacpp-reference image's `draft-dflash` contexts, teacher-forced
// over anchors 1..64 of F1's first 72 IDs) against the published pair
// (v1-ids.json `qwen38-27b-q4_k_m` and `qwen38-27b-dflash2-q4_0`) run
// teacher-forced on the device (tests/support/dflash_teacher_forced.h),
// inside the bounds the experiment's golden/bounds.json wrote from the
// reference's own variance before either ran. A drafter whose convolution
// reads another side or tap, whose block attention is causal, or whose
// selector reads another predecessor, is nats or tokens away from it.
// Labels gpu and models (the archive and the published store).

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "base/json.h"
#include "dflash_teacher_forced.h"
#include "support/golden.h"
#include "v1_frozen.h"

namespace {

namespace golden = llmp::test_support::golden;
namespace dflash = llmp::test_support::dflash;
constexpr std::string_view kExperiment = "m35-qwen38-27b-dflash2";

struct Bounds {
  std::uint64_t rows = 0, anchors = 0;
  double near_tie = 0, mean = 0;
  std::int64_t hard = 0, partings = 0;
};

Bounds LoadBounds() {
  const auto path = golden::DefaultPaths().experiments / kExperiment / "golden" / "bounds.json";
  std::ifstream in(path, std::ios::binary);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  auto doc = llmp::base::json::Parse(text);
  EXPECT_TRUE(doc.has_value()) << path;
  Bounds b;
  if (!doc) return b;
  const auto root = doc->root();
  b.rows = static_cast<std::uint64_t>(root.find("rows").value().int64().value());
  b.anchors = static_cast<std::uint64_t>(root.find("anchors").value().int64().value());
  b.near_tie = root.find("near_tie").value().float64().value();
  b.mean = root.find("max_mean_abs_nll_diff").value().float64().value();
  b.hard = root.find("max_hard_mismatches").value().int64().value();
  b.partings = root.find("max_hard_partings").value().int64().value();
  return b;
}

// A row's log-probability of `token`, if it is among its top K.
std::optional<double> LogprobOf(const std::vector<std::pair<std::int32_t, double>>& top,
                                std::int32_t token) {
  for (const auto& [id, lp] : top)
    if (id == token) return lp;
  return std::nullopt;
}

struct RefWalkRow {
  std::int32_t token = 0;
  std::map<std::int32_t, double> scores;  // the realized scores by candidate
};

TEST(Qwen38Dflash2GoldenGpu, DraftLogitsAndWalksMatchLlamaCppsWithinItsOwnVariance) {
  const Bounds bounds = LoadBounds();
  ASSERT_GT(bounds.rows, 0U);
  auto gold = golden::LoadJson(kExperiment, "dflash2_logits.json");
  ASSERT_TRUE(gold.has_value()) << gold.error();
  const auto root = gold->root();
  std::vector<std::int32_t> ids;
  const auto id_array = root.find("ids").value();
  for (std::size_t i = 0; i < id_array.size(); ++i)
    ids.push_back(static_cast<std::int32_t>(id_array.at(i).int64().value()));
  const auto first = static_cast<std::size_t>(root.find("first").value().int64().value());
  const auto last = static_cast<std::size_t>(root.find("last").value().int64().value());
  const auto block = static_cast<std::uint32_t>(root.find("block").value().int64().value());
  const auto mask = static_cast<std::int32_t>(root.find("mask").value().int64().value());
  ASSERT_EQ(last - first + 1, bounds.anchors);
  // The reference's rows by (depth, position), and its walks by anchor.
  std::map<std::pair<std::uint32_t, std::size_t>, dflash::Row> want;
  const auto rows = root.find("rows").value();
  ASSERT_EQ(rows.size(), bounds.rows);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto r = rows.at(i);
    dflash::Row row{
        .depth = static_cast<std::uint32_t>(r.find("depth").value().int64().value()),
        .position = static_cast<std::size_t>(r.find("position").value().int64().value()),
        .target = static_cast<std::int32_t>(r.find("target").value().int64().value()),
        .target_logprob = r.find("target_logprob").value().float64().value(),
        .top = {}};
    const auto top = r.find("top").value();
    for (std::size_t k = 0; k < top.size(); ++k)
      row.top.emplace_back(static_cast<std::int32_t>(top.at(k).at(0).int64().value()),
                           top.at(k).at(1).float64().value());
    ASSERT_EQ(row.target, ids.at(row.position));
    want.emplace(std::pair{row.depth, row.position}, std::move(row));
  }
  std::map<std::size_t, std::vector<RefWalkRow>> walks;
  const auto walk_array = root.find("walks").value();
  ASSERT_EQ(walk_array.size(), bounds.anchors);
  for (std::size_t i = 0; i < walk_array.size(); ++i) {
    const auto w = walk_array.at(i);
    auto& out = walks[static_cast<std::size_t>(w.find("anchor").value().int64().value())];
    const auto walk_rows = w.find("rows").value();
    for (std::size_t j = 0; j < walk_rows.size(); ++j) {
      const auto r = walk_rows.at(j);
      RefWalkRow row{.token = static_cast<std::int32_t>(r.find("token").value().int64().value()),
                     .scores = {}};
      const auto candidates = r.find("candidates").value();
      const auto scores = r.find("scores").value();
      for (std::size_t c = 0; c < candidates.size(); ++c)
        row.scores.emplace(static_cast<std::int32_t>(candidates.at(c).int64().value()),
                           scores.at(c).float64().value());
      out.push_back(std::move(row));
    }
  }

  const auto target = llmp::test_support::V1IdNamed("qwen38-27b-q4_k_m");
  const auto drafter = llmp::test_support::V1IdNamed("qwen38-27b-dflash2-q4_0");
  ASSERT_TRUE(target && drafter) << "no published Qwen3.8-27B DFlash2 pair in v1-ids.json";
  LLMP_SKIP_UNLESS_PUBLISHED(*target, *drafter);
  // NOLINTNEXTLINE(concurrency-mt-unsafe): the test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  const std::filesystem::path dir =
      std::filesystem::path(scratch != nullptr ? scratch : testing::TempDir()) / "qwen38-dflash2";
  std::filesystem::create_directories(dir);
  auto got = dflash::TeacherForced({.store = llmp::test_support::V1Store(),
                                    .target = *target,
                                    .drafter = *drafter,
                                    .chunk = 512,
                                    .context = 4096,
                                    .block = block,
                                    .mask = mask,
                                    .first = first,
                                    .last = last,
                                    .top_k = 10,
                                    .scratch = dir},
                                   ids);
  ASSERT_TRUE(got.has_value()) << got.error();
  ASSERT_EQ(got->rows.size(), want.size());
  double diffs = 0;
  std::int64_t hard = 0, near = 0;
  for (const dflash::Row& row : got->rows) {
    SCOPED_TRACE(std::format("depth {} position {}", row.depth, row.position));
    const auto it = want.find({row.depth, row.position});
    ASSERT_NE(it, want.end());
    const dflash::Row& ref = it->second;
    ASSERT_EQ(row.target, ref.target);
    ASSERT_TRUE(std::isfinite(row.target_logprob));
    diffs += std::fabs(row.target_logprob - ref.target_logprob);
    const std::int32_t mine = row.top.front().first, theirs = ref.top.front().first;
    if (mine == theirs) continue;
    // logits.py compare's two-way near tie.
    const auto ref_lp = LogprobOf(ref.top, mine);
    const auto my_lp = LogprobOf(row.top, theirs);
    const bool tie = ref_lp && my_lp && ref.top.front().second - *ref_lp <= bounds.near_tie &&
                     row.top.front().second - *my_lp <= bounds.near_tie;
    (tie ? near : hard) += 1;
  }
  // The walks: each anchor's first parting, a near tie when the reference's
  // realized score of its own token less its score of ours is within the
  // near tie (dflash.py walk's rule).
  ASSERT_EQ(got->walks.size(), walks.size());
  std::int64_t equal = 0, walk_near = 0, walk_hard = 0;
  for (const dflash::Walk& w : got->walks) {
    const auto it = walks.find(w.anchor);
    ASSERT_NE(it, walks.end());
    ASSERT_EQ(w.tokens.size(), it->second.size());
    bool parted = false;
    for (std::size_t d = 0; d < w.tokens.size() && !parted; ++d) {
      const RefWalkRow& ref = it->second[d];
      if (w.tokens[d] == ref.token) continue;
      parted = true;
      const auto mine = ref.scores.find(w.tokens[d]);
      const bool tie =
          mine != ref.scores.end() && ref.scores.at(ref.token) - mine->second <= bounds.near_tie;
      (tie ? walk_near : walk_hard) += 1;
    }
    if (!parted) ++equal;
  }
  const double mean = diffs / static_cast<double>(got->rows.size());
  RecordProperty("mean_abs_nll_diff", std::to_string(mean));
  RecordProperty("hard_mismatches", std::to_string(hard));
  RecordProperty("walk_hard_partings", std::to_string(walk_hard));
  std::printf(
      "draft logits against llama.cpp: mean |dNLL| %.5f (bound %.5f), hard %lld (bound %lld), "
      "near ties %lld; walks: %lld equal, %lld near-tie partings, %lld hard (bound %lld)\n",
      mean, bounds.mean, static_cast<long long>(hard), static_cast<long long>(bounds.hard),
      static_cast<long long>(near), static_cast<long long>(equal),
      static_cast<long long>(walk_near), static_cast<long long>(walk_hard),
      static_cast<long long>(bounds.partings));
  EXPECT_LE(mean, bounds.mean);
  EXPECT_LE(hard, bounds.hard);
  EXPECT_LE(walk_hard, bounds.partings);
}

}  // namespace
