// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Cases for the suite-process main's checks (tests/support/gtest_main.cc;
// suite_run_check.cmake runs them): a suite that passes beside a skip, one
// that only skips, and one that fails beside a skip. Never registered as
// tests of their own: SuiteRunFail fails on purpose.

#include <gtest/gtest.h>

#include <cstdlib>

namespace {

TEST(SuiteRunPass, Passes) { SUCCEED(); }
TEST(SuiteRunPass, Skipped) { GTEST_SKIP() << "an environment gate"; }
// A suite process re-executes for death tests (an earlier case may hold a
// CUDA context a forked child cannot use).
TEST(SuiteRunPass, DeathTestsReExecute) {
  EXPECT_EQ(GTEST_FLAG_GET(death_test_style), "threadsafe");
  EXPECT_EXIT(std::_Exit(3), testing::ExitedWithCode(3), "");
}

TEST(SuiteRunSkip, First) { GTEST_SKIP() << "an environment gate"; }
TEST(SuiteRunSkip, Second) { GTEST_SKIP() << "an environment gate"; }

TEST(SuiteRunFail, Fails) { ADD_FAILURE() << "on purpose"; }
TEST(SuiteRunFail, Skipped) { GTEST_SKIP() << "an environment gate"; }

}  // namespace
