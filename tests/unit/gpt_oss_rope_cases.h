// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// gpt-oss's YaRN rotation against Hugging Face transformers' own
// frequencies (tools/reference/gpt_oss_yarn_golden.py on the archived
// openai/gpt-oss-120b config.json; docs/experiments/m35-gpt-oss-120b/
// golden/): the golden's two cases, as configured (truncate: false, the
// unrounded correction range) and with truncate forced true (rounded as
// ggml_rope_yarn_corr_dims rounds it), and the one rotation both the
// reference executor's test and the GPU test build from them.

#ifndef LLMP_TESTS_UNIT_GPT_OSS_ROPE_CASES_H_
#define LLMP_TESTS_UNIT_GPT_OSS_ROPE_CASES_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "ir/op.h"
#include "support/golden.h"

namespace llmp::test_gpt_oss {

struct YarnCase {
  std::string label;
  bool truncate = true;
  std::vector<double> inv_freq;  // one a rotary pair
  double attention_factor = 1.0;
};

struct YarnGolden {
  std::uint32_t head_dim = 0;
  float base = 0.0F;
  float factor = 0.0F;
  std::uint32_t original_context = 0;
  float beta_fast = 0.0F;
  float beta_slow = 0.0F;
  std::vector<YarnCase> cases;
};

inline std::expected<YarnGolden, std::string> LoadYarnGolden() {
  auto g = test_support::golden::LoadJson("m35-gpt-oss-120b", "gpt_oss_yarn_golden.json");
  if (!g) return std::unexpected(g.error());
  const base::json::Value root = g->root();
  const auto member = [](base::json::Value v, std::string_view name) {
    return v.find(name).value_or(v);
  };
  const auto config = root.find("config");
  const auto cases = root.find("cases");
  if (!config || !cases || !cases->is_array()) return std::unexpected("golden shape");
  const auto real = [&](std::string_view name) {
    return member(*config, name).float64().value_or(0.0);
  };
  YarnGolden out{
      .head_dim = static_cast<std::uint32_t>(member(*config, "head_dim").int64().value_or(0)),
      .base = static_cast<float>(real("rope_theta")),
      .factor = static_cast<float>(real("factor")),
      .original_context = static_cast<std::uint32_t>(
          member(*config, "original_max_position_embeddings").int64().value_or(0)),
      .beta_fast = static_cast<float>(real("beta_fast")),
      .beta_slow = static_cast<float>(real("beta_slow")),
      .cases = {},
  };
  for (std::size_t i = 0; i < cases->size(); ++i) {
    const base::json::Value c = cases->at(i);
    const auto label = c.find("label");
    const auto truncate = c.find("truncate");
    const auto factor = c.find("attention_factor");
    const auto freq = c.find("inv_freq");
    if (!label || !truncate || !truncate->is_bool() || !factor || !freq || !freq->is_array()) {
      return std::unexpected("golden case shape");
    }
    YarnCase yc{.label = std::string(label->string()),
                .truncate = truncate->boolean(),
                .inv_freq = {},
                .attention_factor = factor->float64().value_or(0.0)};
    for (std::size_t j = 0; j < freq->size(); ++j) {
      yc.inv_freq.push_back(freq->at(j).float64().value_or(0.0));
    }
    if (yc.inv_freq.size() * 2 != out.head_dim) return std::unexpected("inv_freq size");
    out.cases.push_back(std::move(yc));
  }
  if (out.cases.size() != 2 || out.cases[0].truncate || !out.cases[1].truncate) {
    return std::unexpected("expected the as-configured (truncate false) and truncate-true cases");
  }
  return out;
}

// The mapping's rotation (attention_core.cc MakeRopeParams): NEOX over the
// whole head, YaRN at 1 / factor, the correction range rounded or not.
inline ir::RopeParams Rotation(const YarnGolden& g, bool unrounded) {
  return {.mode = ir::RopeMode::kNeox,
          .yarn_unrounded = unrounded,
          .dims = g.head_dim,
          .original_context = g.original_context,
          .base = g.base,
          .scale = 1.0F / g.factor,
          .ext_factor = 1.0F,
          .attn_factor = 1.0F,
          .beta_fast = g.beta_fast,
          .beta_slow = g.beta_slow};
}

inline constexpr std::array<std::int32_t, 6> kPositions = {0, 1, 7, 100, 1000, 4095};

// The input: each token one head whose first half is ones (every pair
// rotates (1, 0)), so the output holds cos and sin of each pair's angle
// times the magnitude.
inline std::vector<float> UnitHeads(std::uint32_t head_dim) {
  std::vector<float> x;
  for (std::size_t t = 0; t < kPositions.size(); ++t) {
    for (std::uint32_t i = 0; i < head_dim; ++i) x.push_back(i < head_dim / 2 ? 1.0F : 0.0F);
  }
  return x;
}

// HF's rotation of those heads: cos(p · inv_freq) and sin(p · inv_freq)
// times attention_factor (modeling_gpt_oss's rotary embedding).
inline std::vector<double> Expected(const YarnGolden& g, const YarnCase& c) {
  std::vector<double> want;
  const std::uint32_t half = g.head_dim / 2;
  for (const std::int32_t p : kPositions) {
    std::vector<double> row(g.head_dim);
    for (std::uint32_t i = 0; i < half; ++i) {
      const double theta = static_cast<double>(
          static_cast<float>(static_cast<float>(p) * static_cast<float>(c.inv_freq[i])));
      row[i] = std::cos(theta) * c.attention_factor;
      row[i + half] = std::sin(theta) * c.attention_factor;
    }
    want.insert(want.end(), row.begin(), row.end());
  }
  return want;
}

// Written before the first run (F4, 2026-11-04): every value within 2e-3
// of HF's. The angles reach 4,095 radians, where F32 forms them to about
// 2.4e-4 (each engine its own way), and GGML's launcher builds with fast
// math; the rounded and unrounded ranges differ by far more (a pair's
// frequency by up to 76%; the test checks that gap is above 0.1 too).
inline constexpr double kBound = 2e-3;

inline double WorstGap(const std::vector<float>& got, const std::vector<double>& want) {
  if (got.size() != want.size()) return INFINITY;
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double gap = std::fabs(static_cast<double>(got[i]) - want[i]);
    worst = std::isnan(gap) ? INFINITY : std::max(worst, gap);
  }
  return worst;
}

}  // namespace llmp::test_gpt_oss

#endif  // LLMP_TESTS_UNIT_GPT_OSS_ROPE_CASES_H_
