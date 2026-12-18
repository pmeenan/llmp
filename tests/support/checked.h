// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Taking the value of a std::expected that a test needs to succeed (RE-130).
//
// With exceptions off (D-066), `result.value()` on a result that holds an
// error is libstdc++'s `__builtin_abort()`: the test process ends with
// "Subprocess aborted" and no word of what failed. A GPU fixture that opens
// a device, creates a stream, records or queries a fence or allocates
// memory this way loses the provider's detail exactly when it matters (a
// device fault surfacing at a fence, an event the driver could not create).
// Checked() takes the value the same way, but on an error first reports a
// test failure at the caller's line with the error's detail, then aborts:
//
//   execution_ = Checked(cuda::OpenDeviceExecution(0));
//   const FenceId fence = Checked(execution_->Record(stream_));
//
// It aborts rather than returning, so it fits any context `.value()` did
// (a helper that returns a value, a constructor, an initializer); in a test
// body or a void helper, `ASSERT_TRUE(r.has_value()) << r.error().detail`
// serves as well. Never in production code: this header is test support.

#ifndef LLMP_TESTS_SUPPORT_CHECKED_H_
#define LLMP_TESTS_SUPPORT_CHECKED_H_

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <expected>
#include <source_location>
#include <string>
#include <type_traits>
#include <utility>

namespace llmp::test_support {

namespace checked_internal {

// The error's `detail` when it carries one (provider, kernel, plan and
// resource failures do), with its `error` code when that prints; otherwise
// what GoogleTest prints for the error itself.
template <typename E>
std::string Describe(const E& failure) {
  if constexpr (requires { std::string(failure.detail); }) {
    std::string out;
    if constexpr (requires { failure.error; }) {
      out = "error " + ::testing::PrintToString(failure.error) + ": ";
    }
    out += failure.detail.empty() ? std::string("(no detail)") : std::string(failure.detail);
    return out;
  } else {
    return ::testing::PrintToString(failure);
  }
}

[[noreturn]] inline void Fail(const std::string& what, const std::source_location& where) {
  ADD_FAILURE_AT(where.file_name(), static_cast<int>(where.line()))
      << "expected a value, got " << what;
  // GoogleTest prints the failure to stdout; stderr carries it too, where a
  // death test (and a log that keeps only stderr) can see it.
  std::fprintf(stderr, "Checked(): %s:%u: expected a value, got %s\n", where.file_name(),
               static_cast<unsigned>(where.line()), what.c_str());
  std::fflush(stdout);
  std::fflush(stderr);
  std::abort();
}

}  // namespace checked_internal

// The value of a result that must succeed; on an error, a reported test
// failure with the error's detail, then abort.
template <typename T, typename E>
T Checked(std::expected<T, E>&& result,
          const std::source_location where = std::source_location::current()) {
  if (!result.has_value()) {
    checked_internal::Fail(checked_internal::Describe(result.error()), where);
  }
  if constexpr (!std::is_void_v<T>) {
    return std::move(*result);
  }
}

template <typename T, typename E>
  requires(!std::is_void_v<T>)
T& Checked(std::expected<T, E>& result,
           const std::source_location where = std::source_location::current()) {
  if (!result.has_value()) {
    checked_internal::Fail(checked_internal::Describe(result.error()), where);
  }
  return *result;
}

template <typename T, typename E>
  requires(!std::is_void_v<T>)
const T& Checked(const std::expected<T, E>& result,
                 const std::source_location where = std::source_location::current()) {
  if (!result.has_value()) {
    checked_internal::Fail(checked_internal::Describe(result.error()), where);
  }
  return *result;
}

}  // namespace llmp::test_support

#endif  // LLMP_TESTS_SUPPORT_CHECKED_H_
