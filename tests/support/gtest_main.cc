// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <gtest/internal/gtest-death-test-internal.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

#include "platform/crash_policy.h"

namespace {

// CTest's SKIP_RETURN_CODE for a suite process (CMakeLists.txt llmp_gpu_gtest).
constexpr int kSuiteSkipped = 77;

// GoogleTest's glob: `*` any run of characters, `?` any one.
bool Glob(std::string_view pattern, std::string_view name) {
  if (pattern.empty()) return name.empty();
  if (pattern.front() == '*')
    return Glob(pattern.substr(1), name) || (!name.empty() && Glob(pattern, name.substr(1)));
  return !name.empty() && (pattern.front() == '?' || pattern.front() == name.front()) &&
         Glob(pattern.substr(1), name.substr(1));
}

bool AnyOf(std::string_view patterns, std::string_view name) {
  while (!patterns.empty()) {
    const auto colon = patterns.find(':');
    if (Glob(patterns.substr(0, colon), name)) return true;
    if (colon == std::string_view::npos) break;
    patterns.remove_prefix(colon + 1);
  }
  return false;
}

// GoogleTest's filter: positive patterns, then `-` and negative ones; no
// positive pattern means `*`.
bool Matches(std::string_view filter, std::string_view name) {
  const auto dash = filter.find('-');
  const auto positive = filter.substr(0, dash);
  if (!positive.empty() && !AnyOf(positive, name)) return false;
  return dash == std::string_view::npos || !AnyOf(filter.substr(dash + 1), name);
}

// A suite process narrowed by LLMP_TEST_CASES: the cases both its own filter
// and that one match, named one by one (a filter has no intersection); one
// that matches no test when none is left.
void NarrowToCases(std::string_view cases) {
  const std::string own = GTEST_FLAG_GET(filter);
  std::string selected;
  const testing::UnitTest& unit = *testing::UnitTest::GetInstance();
  for (int i = 0; i < unit.total_test_suite_count(); ++i) {
    const testing::TestSuite& suite = *unit.GetTestSuite(i);
    for (int j = 0; j < suite.total_test_count(); ++j) {
      const std::string name = std::string(suite.name()) + "." + suite.GetTestInfo(j)->name();
      if (Matches(own, name) && Matches(cases, name))
        selected += (selected.empty() ? "" : ":") + name;
    }
  }
  GTEST_FLAG_SET(filter, selected.empty() ? std::string("-*") : selected);
}

}  // namespace

int main(int argc, char** argv) {
  testing::InitGoogleMock(&argc, argv);
  // Intentional death tests must not invoke host crash collection. A zero
  // core limit does not suppress piped collectors, and QEMU/ASan fatal-signal
  // collection can take minutes. Re-executed death-test
  // children run main again, since exec resets the dumpable attribute.
  if (const auto marked = llmp::platform::MarkNonDumpable(); !marked) {
    std::fprintf(stderr, "cannot disable test core dumps: %s\n", marked.error().c_str());
    // GTest redirects a death child's stderr; keep startup failures visible
    // to the outer test harness as well as its internal error pipe.
    std::fputs("test startup: cannot disable core dumps\n", stdout);
    std::fflush(stdout);
    // An exit code could satisfy either EXPECT_DEATH or EXPECT_EXIT. Report
    // GTest's pinned 'I' (internal error) pipe record to a re-exec parent so
    // setup failure cannot satisfy either assertion's exit predicate.
    if (const auto* flag = testing::internal::ParseInternalRunDeathTestFlag()) {
      constexpr char error[] = "Icannot disable test core dumps";
      ssize_t written;
      do {
        written = write(flag->write_fd(), error, sizeof(error) - 1);
      } while (written < 0 && errno == EINTR);
      std::_Exit(1);
    }
    return 1;
  }
  // A suite process (CMakeLists.txt llmp_gpu_gtest) runs one suite's cases
  // together.
  const char* suite_run = std::getenv("LLMP_TEST_SUITE_RUN");  // NOLINT(concurrency-mt-unsafe)
  if (suite_run == nullptr || suite_run[0] == '\0') return RUN_ALL_TESTS();
  // An earlier case may have initialized CUDA in this process, which a
  // forked death-test child cannot use: children re-execute instead. The
  // re-executed child inherits LLMP_TEST_SUITE_RUN and needs the same style
  // to run its statement rather than fork again.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  if (testing::internal::ParseInternalRunDeathTestFlag() != nullptr) return RUN_ALL_TESTS();
  const char* cases = std::getenv("LLMP_TEST_CASES");  // NOLINT(concurrency-mt-unsafe)
  const bool narrowed = cases != nullptr && cases[0] != '\0';
  if (narrowed) NarrowToCases(cases);
  const int result = RUN_ALL_TESTS();
  const testing::UnitTest& unit = *testing::UnitTest::GetInstance();
  if (unit.test_to_run_count() == 0) {
    // What GROUPS leave of a suite may be nothing (CMakeLists.txt).
    const char* remainder =
        std::getenv("LLMP_TEST_SUITE_REMAINDER");  // NOLINT(concurrency-mt-unsafe)
    if (remainder != nullptr && remainder[0] != '\0') {
      std::printf("no case outside the suite's groups\n");
      return 0;
    }
    if (narrowed) {
      std::printf("LLMP_TEST_CASES=%s selects no case of this suite: narrow with -R too\n", cases);
      return 1;
    }
    std::printf("the suite's filter %s selects no case: its registration is wrong\n",
                GTEST_FLAG_GET(filter).c_str());
    return 1;
  }
  // Skipped only when nothing failed and nothing passed: a partial skip
  // passes, with its skipped cases listed above (RE-053: read them with -V).
  if (result == 0 && unit.failed_test_count() == 0 &&
      unit.skipped_test_count() == unit.test_to_run_count()) {
    std::printf("every selected case skipped\n");
    return kSuiteSkipped;
  }
  return result;
}
