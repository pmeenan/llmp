// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The golden loader (support/golden.h) on a synthetic experiment tree and
// model archive: what it accepts, and each provenance or archive mismatch it
// refuses.

#include "support/golden.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/sha256.h"
#include "support/expected_error.h"

namespace llmp::test_support::golden {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kRepo = "org/model";
constexpr std::string_view kRevision = "0123456789abcdef0123456789abcdef01234567";
constexpr std::string_view kImage =
    "example/ref@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
constexpr std::string_view kAllowedImage =
    "example/base@sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
constexpr std::string_view kWeights = "weights-bytes";

std::string Hex(std::string_view bytes) {
  base::Sha256 h;
  h.Update(bytes);
  return base::ToHex(h.Finish());
}

template <typename T>
std::string Err(const std::expected<T, std::string>& result) {
  return Failed(result).value_or(std::string());
}

void Write(const fs::path& path, std::string_view text) {
  fs::create_directories(path.parent_path());
  std::ofstream(path, std::ios::binary) << text;
}

class GoldenTest : public ::testing::Test {
 protected:
  void SetUp() override {
    root_ = fs::temp_directory_path() / std::format("llmp-golden-test-{}", ::getpid());
    fs::remove_all(root_);
    paths_ = {.source_root = root_ / "src",
              .experiments = root_ / "experiments",
              .archive = root_ / "archive"};
    Write(paths_.source_root / "tools/reference/x_y.py", "# generator\n");
    Write(paths_.source_root / "tools/reference/images/images.json",
          std::format(R"({{"ref": {{"image_id": "sha256:{}"}},
                         "allowed_images": [{{"image": "{}"}}]}})",
                      std::string(64, 'b'), kAllowedImage));
    WriteManifest(kRepo, kRevision, Hex(kWeights), kWeights.size());
    Write(revision_dir() / "w.safetensors", kWeights);
  }
  void TearDown() override { fs::remove_all(root_); }

  fs::path revision_dir() const {
    return paths_.archive / "hf" / std::format("{}@{}", kRepo, kRevision);
  }
  fs::path golden_dir() const { return paths_.experiments / "exp" / "golden"; }

  void WriteManifest(std::string_view repo, std::string_view commit, const std::string& sha,
                     std::size_t size) {
    Write(revision_dir() / "llmp-archive.json",
          std::format(R"({{"format": "llmp-archive-checkpoint", "format_version": 1,
                        "repo": "{}", "commit": "{}",
                        "files": [{{"path": "w.safetensors", "size": {}, "sha256": "{}",
                                   "present": true}}]}})",
                      repo, commit, size, sha));
  }

  // A golden file and its provenance; `output` overrides the recorded bytes.
  void WriteGolden(std::string_view name, std::string_view bytes, std::string_view image = kImage,
                   std::string_view revision = kRevision, std::string recorded_sha = {}) {
    Write(golden_dir() / name, bytes);
    if (recorded_sha.empty()) recorded_sha = Hex(bytes);
    Write(golden_dir() / "provenance.json",
          std::format(R"({{"format": "llmp-golden-provenance/1",
              "generator": "tools/reference/x_y.py", "command": "tools/reference/x_y.sh OUT",
              "image": "{}", "source_pin": "upstream@abc", "host": "spark-b",
              "date": "2026-11-03T00:00:00Z",
              "checkpoints": [{{"repo": "{}", "revision": "{}",
                 "files": [{{"path": "w.safetensors", "size": {}, "sha256": "{}"}}]}}],
              "outputs": {{"{}": {{"bytes": {}, "sha256": "{}"}}}}}})",
                      image, kRepo, revision, kWeights.size(), Hex(kWeights), name, bytes.size(),
                      recorded_sha));
  }

  fs::path root_;
  Paths paths_;
};

TEST_F(GoldenTest, LoadsJsonWithVerifiedCheckpoint) {
  WriteGolden("values.json", R"({"logits": [1.5, -2.25]})");
  auto golden = LoadJson(paths_, "exp", "values.json");
  ASSERT_TRUE(golden.has_value()) << golden.error();
  EXPECT_EQ(golden->provenance().image, kImage);
  const auto logits = golden->root().find("logits");
  ASSERT_TRUE(logits.has_value());
  if (logits) EXPECT_EQ(logits->at(1).float64().value_or(0.0), -2.25);
  auto ckpt = golden->checkpoint(kRepo);
  ASSERT_TRUE(ckpt.has_value()) << ckpt.error();
  EXPECT_EQ((*ckpt)->dir, revision_dir());
  EXPECT_FALSE(golden->checkpoint("org/other").has_value());
}

// One arm of an experiment (experiment/arm, its own golden/: slice P1c);
// deeper, empty or escaping names are refused.
TEST_F(GoldenTest, LoadsAnArmsGoldenAndRefusesOtherNestedNames) {
  WriteGolden("values.json", R"({"logits": [1.5]})");
  const fs::path arm = paths_.experiments / "exp" / "arm" / "golden";
  fs::create_directories(arm);
  fs::copy(golden_dir(), arm, fs::copy_options::recursive);
  auto golden = LoadJson(paths_, "exp/arm", "values.json");
  ASSERT_TRUE(golden.has_value()) << golden.error();
  for (const std::string_view bad : {"exp/arm/golden", "/exp", "exp/", "exp//arm", "exp/../exp"}) {
    auto refused = LoadJson(paths_, bad, "values.json");
    ASSERT_FALSE(refused.has_value()) << bad;
    EXPECT_NE(Err(refused).find("bad golden name"), std::string::npos) << bad;
  }
}

TEST_F(GoldenTest, RefusesMissingProvenance) {
  Write(golden_dir() / "values.json", "{}");
  auto golden = LoadJson(paths_, "exp", "values.json");
  ASSERT_FALSE(golden.has_value());
  EXPECT_NE(Err(golden).find("without provenance"), std::string::npos);
}

TEST_F(GoldenTest, RefusesChangedGoldenBytes) {
  WriteGolden("values.json", "{}", kImage, kRevision, Hex("{ }"));
  auto golden = LoadJson(paths_, "exp", "values.json");
  ASSERT_FALSE(golden.has_value());
  EXPECT_NE(Err(golden).find("not the bytes"), std::string::npos);
}

TEST_F(GoldenTest, RefusesUnpinnedImage) {
  WriteGolden("values.json", "{}", "example/ref:latest");
  auto golden = LoadJson(paths_, "exp", "values.json");
  ASSERT_FALSE(golden.has_value());
  EXPECT_NE(Err(golden).find("not pinned by digest"), std::string::npos);
}

TEST_F(GoldenTest, AcceptsAllowlistedImage) {
  WriteGolden("values.json", "{}", kAllowedImage);
  auto golden = LoadJson(paths_, "exp", "values.json");
  EXPECT_TRUE(golden.has_value()) << Err(golden);
}

TEST_F(GoldenTest, RefusesUnregisteredImage) {
  WriteGolden(
      "values.json", "{}",
      "example/other@sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd");
  auto golden = LoadJson(paths_, "exp", "values.json");
  ASSERT_FALSE(golden.has_value());
  EXPECT_NE(Err(golden).find("not registered"), std::string::npos);
}

TEST_F(GoldenTest, RefusesMissingGenerator) {
  WriteGolden("values.json", "{}");
  fs::remove(paths_.source_root / "tools/reference/x_y.py");
  auto golden = LoadJson(paths_, "exp", "values.json");
  ASSERT_FALSE(golden.has_value());
  EXPECT_NE(Err(golden).find("not a file of the source tree"), std::string::npos);
}

TEST_F(GoldenTest, RefusesRevisionNotInArchive) {
  WriteGolden("values.json", "{}", kImage, "fedcba9876543210fedcba9876543210fedcba98");
  auto golden = LoadJson(paths_, "exp", "values.json");
  ASSERT_FALSE(golden.has_value());
  EXPECT_NE(Err(golden).find("not in the archive"), std::string::npos);
}

TEST_F(GoldenTest, RefusesManifestOfAnotherCommit) {
  WriteGolden("values.json", "{}");
  WriteManifest(kRepo, "fedcba9876543210fedcba9876543210fedcba98", Hex(kWeights), kWeights.size());
  auto golden = LoadJson(paths_, "exp", "values.json");
  ASSERT_FALSE(golden.has_value());
  EXPECT_NE(Err(golden).find("manifest names"), std::string::npos);
}

TEST_F(GoldenTest, RefusesInputFileTheArchiveHoldsDifferently) {
  WriteGolden("values.json", "{}");
  WriteManifest(kRepo, kRevision, Hex("other"), kWeights.size());
  auto golden = LoadJson(paths_, "exp", "values.json");
  ASSERT_FALSE(golden.has_value());
  EXPECT_NE(Err(golden).find("differs from the provenance"), std::string::npos);
}

TEST_F(GoldenTest, RefusesTruncatedArchiveFile) {
  WriteGolden("values.json", "{}");
  Write(revision_dir() / "w.safetensors", "short");
  auto golden = LoadJson(paths_, "exp", "values.json");
  ASSERT_FALSE(golden.has_value());
  EXPECT_NE(Err(golden).find("on disk"), std::string::npos);
}

TEST_F(GoldenTest, RefusesEscapingNames) {
  EXPECT_FALSE(LoadJson(paths_, "../exp", "values.json").has_value());
  EXPECT_FALSE(LoadJson(paths_, "exp", "../values.json").has_value());
  EXPECT_FALSE(LoadJson(paths_, "exp", "provenance.json").has_value());
}

std::string Safetensors(std::string_view header, std::string_view data) {
  std::string out(8, '\0');
  const std::uint64_t n = header.size();
  std::memcpy(out.data(), &n, sizeof(n));
  out += header;
  out += data;
  return out;
}

TEST_F(GoldenTest, LoadsSafetensors) {
  const std::array<float, 2> f32{0.5F, -3.0F};
  const std::uint16_t bf16 = 0x3FC0;  // 1.5
  std::string data(reinterpret_cast<const char*>(f32.data()), sizeof(f32));
  data.append(reinterpret_cast<const char*>(&bf16), sizeof(bf16));
  WriteGolden("t.safetensors", Safetensors(R"({"__metadata__": {"k": "v"},
                              "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                              "b": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [8, 10]}})",
                                           data));
  auto golden = LoadSafetensors(paths_, "exp", "t.safetensors");
  ASSERT_TRUE(golden.has_value()) << golden.error();
  ASSERT_EQ(golden->tensors().size(), 2U);
  auto a = golden->find("a");
  ASSERT_TRUE(a.has_value());
  auto av = (*a)->AsFloats();
  ASSERT_TRUE(av.has_value());
  EXPECT_EQ(*av, (std::vector<float>{0.5F, -3.0F}));
  auto b = golden->find("b");
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ((*b)->AsDoubles().value(), std::vector<double>{1.5});
  ASSERT_EQ(golden->metadata().size(), 1U);
}

TEST(GoldenSafetensorsTest, RefusesInconsistentOffsets) {
  const std::string bytes = Safetensors(
      R"({"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}})", std::string(8, '\0'));
  EXPECT_FALSE(ParseSafetensors(std::as_bytes(std::span(bytes))).has_value());
  const std::string past = Safetensors(
      R"({"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}})", std::string(8, '\0'));
  EXPECT_FALSE(ParseSafetensors(std::as_bytes(std::span(past))).has_value());
  const std::string dtype = Safetensors(
      R"({"a": {"dtype": "F8_E4M3", "shape": [1], "data_offsets": [0, 1]}})", std::string(1, '\0'));
  EXPECT_FALSE(ParseSafetensors(std::as_bytes(std::span(dtype))).has_value());
}

}  // namespace
}  // namespace llmp::test_support::golden
