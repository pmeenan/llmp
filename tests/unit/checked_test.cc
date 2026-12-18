// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Checked() (tests/support/checked.h, RE-130): the value of a result that must
// succeed, and, on an error, a message with the error's detail before the abort.

#include "checked.h"

#include <gtest/gtest.h>

#include <expected>
#include <memory>
#include <string>
#include <utility>

namespace {

using llmp::test_support::Checked;

enum class Code { kBroken };

struct Failure {
  Code error = Code::kBroken;
  std::string detail;
};

TEST(CheckedTest, ReturnsTheValueOfARvalue) {
  EXPECT_EQ(Checked(std::expected<int, Failure>(7)), 7);
}

TEST(CheckedTest, ReturnsAReferenceToTheValueOfAnLvalue) {
  std::expected<int, Failure> result(3);
  Checked(result) = 4;
  EXPECT_EQ(*result, 4);
  const std::expected<int, Failure>& view = result;
  EXPECT_EQ(&Checked(view), &*result);
}

TEST(CheckedTest, MovesAMoveOnlyValueOut) {
  std::unique_ptr<int> owned =
      Checked(std::expected<std::unique_ptr<int>, Failure>(std::make_unique<int>(9)));
  ASSERT_NE(owned, nullptr);
  EXPECT_EQ(*owned, 9);
}

TEST(CheckedTest, AcceptsAVoidResult) { Checked(std::expected<void, Failure>()); }

TEST(CheckedDeathTest, ReportsTheDetailOfAnError) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH((void)Checked(std::expected<int, Failure>(
                   std::unexpected(Failure{Code::kBroken, "boom at the fence"}))),
               "boom at the fence");
}

TEST(CheckedDeathTest, ReportsAnErrorWithoutDetail) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH((void)Checked(std::expected<int, int>(std::unexpected(42))), "42");
}

}  // namespace
