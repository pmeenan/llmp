// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// What a models test says when a published v1 artifact it needs is not on
// the host (tests/support/v1_frozen.h, AbsentPublished; M6 F65): a known
// name the store lacks skips naming how to import it, a name the pinned map
// lacks fails (a typo is neither a skip nor a pass), and without the pinned
// map a name skips saying how to provide it.

#include "v1_frozen.h"

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>

namespace {

namespace ts = llmp::test_support;

// A fresh directory under the test's temporary directory, removed after.
class TempDir {
 public:
  explicit TempDir(const std::string& name)
      : path_(std::filesystem::path(::testing::TempDir()) / ("v1_frozen_test-" + name)) {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
    std::filesystem::create_directories(path_);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  ~TempDir() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

// Sets an environment variable for its scope, restoring the old value.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const std::string& value) : name_(name) {
    if (const char* old = std::getenv(name); old != nullptr) old_ = old;  // NOLINT
    ::setenv(name, value.c_str(), 1);                                     // NOLINT
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;
  ~ScopedEnv() {
    if (old_)
      ::setenv(name_, old_->c_str(), 1);  // NOLINT(concurrency-mt-unsafe)
    else
      ::unsetenv(name_);  // NOLINT(concurrency-mt-unsafe)
  }

 private:
  const char* name_;
  std::optional<std::string> old_;
};

// A name the pinned map has, and its v1 ID.
constexpr const char* kKnown = "gemma2";
std::string KnownId() {
  const auto id = ts::V1IdNamed(kKnown);
  return id.value_or("");
}

TEST(AbsentPublished, AKnownNameTheStoreLacksSkipsNamingItsImport) {
  ASSERT_TRUE(ts::ReadV1IdMap().loaded()) << ts::V1IdsPath();
  const std::string id = KnownId();
  ASSERT_EQ(id.size(), 64U);
  const TempDir store("empty-store");
  const std::array<std::string, 1> needed{kKnown};
  const std::string absent = ts::AbsentPublished(needed, store.path().string());
  EXPECT_TRUE(absent.starts_with("model absent: published v1 artifact gemma2 (" + id + ")"))
      << absent;
  EXPECT_NE(absent.find("llmp import <checkpoint> --store " + store.path().string()),
            std::string::npos)
      << absent;
  EXPECT_NE(absent.find("archive:catalog -- show gemma2"), std::string::npos) << absent;
  // The same by its v1 ID, which needs no map.
  const std::array<std::string, 1> by_id{id};
  EXPECT_TRUE(ts::AbsentPublished(by_id, store.path().string())
                  .starts_with("model absent: published v1 artifact " + id + " is not in"));
  // There (any entry under its ID, a link included), it is not absent.
  std::ofstream(store.path() / id).put('x');
  EXPECT_EQ(ts::AbsentPublished(needed, store.path().string()), "");
  EXPECT_EQ(ts::AbsentPublished(by_id, store.path().string()), "");
  // Without a store to look in, it is absent.
  EXPECT_TRUE(ts::AbsentPublished(needed, "").starts_with("model absent: no published v1 store"));
}

TEST(AbsentPublished, ANameThePinnedMapLacksFails) {
  ASSERT_TRUE(ts::ReadV1IdMap().loaded()) << ts::V1IdsPath();
  const TempDir store("store");
  std::ofstream(store.path() / KnownId()).put('x');
  const std::array<std::string, 2> needed{"gemma2", "gemma-two"};
  const std::string where = store.path().string();
  std::string absent;
  EXPECT_NONFATAL_FAILURE(absent = ts::AbsentPublished(needed, where),
                          "names no artifact 'gemma-two'");
  // Never a skip alone: its message names it, and the known one present adds nothing.
  EXPECT_EQ(absent, "unknown artifact name: gemma-two\n");
}

TEST(AbsentPublished, WithoutThePinnedMapANameSkipsSayingHowToProvideIt) {
  const TempDir data("no-data");
  const ScopedEnv env("LLMP_TEST_DATA", data.path().string());
  ASSERT_FALSE(ts::ReadV1IdMap().loaded());
  const TempDir store("store-no-map");
  const std::array<std::string, 1> needed{kKnown};
  const std::string absent = ts::AbsentPublished(needed, store.path().string());
  EXPECT_TRUE(absent.starts_with("test data absent: the pinned v1 ID map " +
                                 (data.path() / "v1_frozen" / "v1-ids.json").string()))
      << absent;
  EXPECT_NE(absent.find("Run the test under CTest, or set LLMP_TEST_DATA"), std::string::npos)
      << absent;
  // A v1 ID needs no map: absent from the store, it skips as a model absent.
  const std::array<std::string, 1> by_id{std::string(64, 'a')};
  EXPECT_TRUE(ts::AbsentPublished(by_id, store.path().string()).starts_with("model absent:"));
}

// LLMP_SKIP_UNLESS_PUBLISHED reads the store the environment names and runs
// on when the artifact is there.
TEST(AbsentPublished, TheMacroRunsOnWhenTheStoreHoldsTheArtifact) {
  ASSERT_TRUE(ts::ReadV1IdMap().loaded()) << ts::V1IdsPath();
  const TempDir store("macro-store");
  std::ofstream(store.path() / KnownId()).put('x');
  const ScopedEnv env("LLMP_TEST_V1_STORE", store.path().string());
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2");
  EXPECT_FALSE(IsSkipped());
}

}  // namespace
