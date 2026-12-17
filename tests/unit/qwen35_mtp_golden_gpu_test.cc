// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Qwen3.8-27B MTP drafter's draft logits against llama.cpp's own
// (docs/experiments/m35-qwen38-27b-mtp): the committed golden
// (tools/reference/qwen35_mtp_golden.py: the pinned llmp-llamacpp-reference
// image's `draft-mtp` contexts, teacher-forced over 128 of F1's IDs)
// against the published pair (v1-ids.json `qwen38-27b-q4_k_m` and
// `qwen38-27b-mtp-q4_0`) run teacher-forced on the device
// (tests/support/mtp_teacher_forced.h), inside the bounds the experiment's
// golden/bounds.json wrote from the reference's own variance before either
// ran. A drafter whose input is joined in the other order ([hnorm(h);
// enorm(e)]), or reads another feature, is nats away from it. Labels gpu and
// models (the archive and the published store).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "base/json.h"
#include "mtp_teacher_forced.h"
#include "support/golden.h"
#include "v1_frozen.h"

namespace {

namespace golden = llmp::test_support::golden;
namespace mtp = llmp::test_support::mtp;
constexpr std::string_view kExperiment = "m35-qwen38-27b-mtp";

struct Bounds {
  std::uint64_t positions = 0;
  double near_tie = 0, mean = 0;
  std::int64_t hard = 0;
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
  b.positions = static_cast<std::uint64_t>(root.find("positions").value().int64().value());
  b.near_tie = root.find("near_tie").value().float64().value();
  b.mean = root.find("max_mean_abs_nll_diff").value().float64().value();
  b.hard = root.find("max_hard_mismatches").value().int64().value();
  return b;
}

// A row's log-probability of `token`, if it is among its top K.
std::optional<double> LogprobOf(const std::vector<std::pair<std::int32_t, double>>& top,
                                std::int32_t token) {
  for (const auto& [id, lp] : top)
    if (id == token) return lp;
  return std::nullopt;
}

TEST(Qwen35MtpGoldenGpu, DraftLogitsMatchLlamaCppsWithinItsOwnVariance) {
  const Bounds bounds = LoadBounds();
  ASSERT_GT(bounds.positions, 0U);
  auto gold = golden::LoadJson(kExperiment, "mtp_logits.json");
  ASSERT_TRUE(gold.has_value()) << gold.error();
  const auto root = gold->root();
  std::vector<std::int32_t> ids;
  const auto id_array = root.find("ids").value();
  for (std::size_t i = 0; i < id_array.size(); ++i)
    ids.push_back(static_cast<std::int32_t>(id_array.at(i).int64().value()));
  // The reference's rows by position.
  std::map<std::size_t, mtp::Row> want;
  const auto rows = root.find("rows").value();
  ASSERT_EQ(rows.size(), bounds.positions);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto r = rows.at(i);
    mtp::Row row{.position = static_cast<std::size_t>(r.find("position").value().int64().value()),
                 .target = static_cast<std::int32_t>(r.find("target").value().int64().value()),
                 .target_logprob = r.find("target_logprob").value().float64().value(),
                 .top = {}};
    const auto top = r.find("top").value();
    for (std::size_t k = 0; k < top.size(); ++k)
      row.top.emplace_back(static_cast<std::int32_t>(top.at(k).at(0).int64().value()),
                           top.at(k).at(1).float64().value());
    ASSERT_EQ(row.target, ids.at(row.position));
    want.emplace(row.position, std::move(row));
  }

  const auto target = llmp::test_support::V1IdNamed("qwen38-27b-q4_k_m");
  const auto drafter = llmp::test_support::V1IdNamed("qwen38-27b-mtp-q4_0");
  ASSERT_TRUE(target && drafter) << "no published Qwen3.8-27B pair in v1-ids.json";
  LLMP_SKIP_UNLESS_PUBLISHED(*target, *drafter);
  // NOLINTNEXTLINE(concurrency-mt-unsafe): the test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  const std::filesystem::path dir =
      std::filesystem::path(scratch != nullptr ? scratch : testing::TempDir()) / "qwen35-mtp";
  std::filesystem::create_directories(dir);
  auto got = mtp::TeacherForced({.store = llmp::test_support::V1Store(),
                                 .target = *target,
                                 .drafter = *drafter,
                                 .chunk = 128,
                                 .context = 4096,
                                 .top_k = 20,
                                 .scratch = dir},
                                ids);
  ASSERT_TRUE(got.has_value()) << got.error();
  ASSERT_EQ(got->size(), want.size());
  double diffs = 0;
  std::int64_t hard = 0, near = 0;
  for (const mtp::Row& row : *got) {
    SCOPED_TRACE(row.position);
    const auto it = want.find(row.position);
    ASSERT_NE(it, want.end());
    const mtp::Row& ref = it->second;
    ASSERT_EQ(row.target, ref.target);
    ASSERT_TRUE(std::isfinite(row.target_logprob));
    diffs += std::fabs(row.target_logprob - ref.target_logprob);
    const std::int32_t mine = row.top.front().first, theirs = ref.top.front().first;
    if (mine == theirs) continue;
    // logits.py compare's two-way near tie: each side ranks the other's
    // argmax within the near tie of its own top 1.
    const auto ref_lp = LogprobOf(ref.top, mine);
    const auto my_lp = LogprobOf(row.top, theirs);
    const bool tie = ref_lp && my_lp && ref.top.front().second - *ref_lp <= bounds.near_tie &&
                     row.top.front().second - *my_lp <= bounds.near_tie;
    (tie ? near : hard) += 1;
  }
  const double mean = diffs / static_cast<double>(got->size());
  RecordProperty("mean_abs_nll_diff", std::to_string(mean));
  RecordProperty("near_ties", std::to_string(near));
  RecordProperty("hard_mismatches", std::to_string(hard));
  std::printf(
      "draft logits against llama.cpp: mean |dNLL| %.5f (bound %.5f), hard %lld (bound %lld), near "
      "ties %lld\n",
      mean, bounds.mean, static_cast<long long>(hard), static_cast<long long>(bounds.hard),
      static_cast<long long>(near));
  EXPECT_LE(mean, bounds.mean);
  EXPECT_LE(hard, bounds.hard);
}

}  // namespace
