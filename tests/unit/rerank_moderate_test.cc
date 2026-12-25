// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/rerank_moderate.h"

#include <gtest/gtest.h>

#include <limits>

namespace llmp::runtime::classification {
TEST(Classification, BinaryLogits) {
  EXPECT_EQ(Relevance(2, 2, false), 0.5F);
  EXPECT_EQ(Relevance(1000, -1000, false), 1.F);
  EXPECT_EQ(Relevance(-1000, 1000, false), 0.F);
  EXPECT_EQ(Relevance(-3, 2, true), -5.F);
  EXPECT_FALSE(Relevance(std::numeric_limits<float>::infinity(), 0, false));
}
TEST(Classification, GuardLabels) {
  auto v = Verdict("Safety: Unsafe\nCategories: Violent, Suicide & Self-Harm");
  if (!v) FAIL() << "missing verdict";
  EXPECT_TRUE(v->flagged);
  EXPECT_TRUE(v->categories.at("violence").flagged);
  EXPECT_EQ(v->categories.at("self-harm").score, 1);
  EXPECT_EQ(v->categories.at("hate").score, 0);
  EXPECT_EQ(v->categories.size(), 13U);
  auto pii = Verdict("Safety: Unsafe\nCategories: PII");
  if (!pii) FAIL() << "missing verdict";
  EXPECT_TRUE(pii->flagged);
  auto ambiguous = Verdict("Safety: Controversial\nCategories: Non-violent Illegal Acts");
  if (!ambiguous) FAIL() << "missing verdict";
  EXPECT_FALSE(ambiguous->flagged);
  EXPECT_TRUE(ambiguous->categories.at("illicit").flagged);
  EXPECT_FALSE(Verdict("Safety: Safe\nCategories: Violent"));
  EXPECT_FALSE(Verdict("Safety: Unsafe\nCategories: None"));
  EXPECT_FALSE(Verdict("Safety: Safe"));
  EXPECT_FALSE(Verdict("Safety: Safe\nCategories: Unknown"));
  EXPECT_FALSE(Verdict("Safety: Unsafe\nCategories: Violent,"));
}
}  // namespace llmp::runtime::classification
