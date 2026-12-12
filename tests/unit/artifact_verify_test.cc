// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Deep artifact verification, standalone llmp-verify (including --confine),
// and `llmp verify` CLI subcommand tests (D-009, D-054, D-056).

#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/error.h"
#include "artifact/verify.h"
#include "artifact_writer.h"
#include "cli/cli.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "platform/process.h"

namespace {

namespace fs = std::filesystem;
namespace artifact = llmp::artifact;
namespace format = llmp::format;
using artifact::GroupKind;
using artifact::Rule;
using format::Encoding;
using format::Layout;
using format::TensorFormat;
using llmp::test::V1Group;
using llmp::test::V1Plan;
using llmp::test::V1Resource;

std::string Env(const char* name) {
  const char* value = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
  return value == nullptr ? std::string() : std::string(value);
}

fs::path Scratch(std::string_view name) {
  const std::string base = Env("LLMP_TEST_SCRATCH");
  const fs::path root = base.empty() ? fs::path(::testing::TempDir()) : fs::path(base);
  const fs::path dir = root / "artifact-verify" / name;
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);
  return dir;
}

TensorFormat Dense(Encoding e, std::initializer_list<std::uint64_t> ne) {
  TensorFormat f{.encoding = e, .layout = Layout::kDense};
  f.shape = *format::ShapeOf(std::vector<std::uint64_t>(ne));
  return f;
}

V1Plan SamplePlan() {
  V1Plan plan;
  plan.meta = {{"config.json", R"({"arch":"toy"})"}};
  plan.groups = {
      V1Group{
          .kind = GroupKind::kLayer,
          .layer = 0,
          .resources =
              {
                  V1Resource{.name = "layers.0.w1", .format = Dense(Encoding::kF32, {16, 4})},
                  V1Resource{.name = "layers.0.w2", .format = Dense(Encoding::kF32, {8, 4})},
              },
      },
  };
  return plan;
}

std::string ReadAllFile(std::FILE* f) {
  std::rewind(f);
  std::string out;
  std::array<char, 4096> buf{};
  for (;;) {
    const std::size_t n = std::fread(buf.data(), 1, buf.size(), f);
    if (n == 0) break;
    out.append(buf.data(), n);
  }
  return out;
}

void FlipByteAt(const fs::path& path, std::uint64_t offset, std::uint8_t xor_mask = 0x01) {
  std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
  ASSERT_TRUE(file.is_open()) << path;
  file.seekg(static_cast<std::streamoff>(offset));
  char c = 0;
  ASSERT_TRUE(file.read(&c, 1));
  c = static_cast<char>(static_cast<std::uint8_t>(c) ^ xor_mask);
  file.seekp(static_cast<std::streamoff>(offset));
  ASSERT_TRUE(file.write(&c, 1));
  file.flush();
}

TEST(ArtifactVerifyTest, ValidArtifactPassesDeepVerification) {
  const fs::path store = Scratch("valid");
  const fs::path art = llmp::test::Publish(store, llmp::test::Render(SamplePlan()));

  auto report = artifact::VerifyArtifactDeep(art);
  ASSERT_TRUE(report.has_value()) << report.error().ToString();
  EXPECT_EQ(report->shards_checked, 1U);
  EXPECT_EQ(report->chunks_checked, 1U);
  EXPECT_EQ(report->metadata_checked, 1U);
  EXPECT_GT(report->bytes_checked, 0U);
}

TEST(ArtifactVerifyTest, DetectsBitFlipInChunkPayload) {
  const fs::path store = Scratch("bitflip");
  const fs::path art = llmp::test::Publish(store, llmp::test::Render(SamplePlan()));
  auto opened = artifact::Artifact::Open(art);
  ASSERT_TRUE(opened.has_value()) << opened.error().ToString();

  // Flip the first byte of the first tensor payload in shard 0.
  const std::uint64_t payload_offset = opened->shards()[0].data_offset.value();
  FlipByteAt(art / opened->shards()[0].path, payload_offset);

  auto report = artifact::VerifyArtifactDeep(art);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().rule, Rule::kChunkHash) << report.error().ToString();
}

TEST(ArtifactVerifyTest, DetectsNonZeroPadByteInGapAndTail) {
  const fs::path store = Scratch("pad");
  const fs::path art = llmp::test::Publish(store, llmp::test::Render(SamplePlan()));
  auto opened = artifact::Artifact::Open(art);
  ASSERT_TRUE(opened.has_value()) << opened.error().ToString();

  // Group tail padding lies at [used, stored). Flip the last byte of the shard.
  const auto& shard = opened->shards()[0];
  const std::uint64_t tail_byte = shard.data_offset.value() + shard.data_bytes.value() - 1;
  FlipByteAt(art / shard.path, tail_byte, 0xFF);

  auto report = artifact::VerifyArtifactDeep(art);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().rule, Rule::kPad) << report.error().ToString();
}

TEST(ArtifactVerifyTest, DetectsTruncatedShard) {
  const fs::path store = Scratch("truncated");
  const fs::path art = llmp::test::Publish(store, llmp::test::Render(SamplePlan()));
  auto opened = artifact::Artifact::Open(art);
  ASSERT_TRUE(opened.has_value()) << opened.error().ToString();

  const fs::path shard_path = art / opened->shards()[0].path;
  const auto orig_size = fs::file_size(shard_path);
  ASSERT_GT(orig_size, 16U);
  fs::resize_file(shard_path, orig_size - 16);

  auto report = artifact::VerifyArtifactDeep(art);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().rule, Rule::kFileSize) << report.error().ToString();
}

TEST(ArtifactVerifyTest, DetectsExtraFileAndSymlinkAndHardlink) {
  // Extra unexpected file.
  {
    const fs::path store = Scratch("extra-file");
    const fs::path art = llmp::test::Publish(store, llmp::test::Render(SamplePlan()));
    std::ofstream(art / "stray.txt") << "unexpected";
    auto report = artifact::VerifyArtifactDeep(art);
    ASSERT_FALSE(report.has_value());
    EXPECT_EQ(report.error().rule, Rule::kFileSet) << report.error().ToString();
  }
  // Symlink inside artifact.
  {
    const fs::path store = Scratch("symlink");
    const fs::path art = llmp::test::Publish(store, llmp::test::Render(SamplePlan()));
    fs::create_symlink(art / "manifest.json", art / "meta" / "link.json");
    auto report = artifact::VerifyArtifactDeep(art);
    ASSERT_FALSE(report.has_value());
    EXPECT_EQ(report.error().rule, Rule::kFileType) << report.error().ToString();
  }
  // Hardlink inside artifact: rejected by default, permitted with reject_hardlinks=false.
  {
    const fs::path store = Scratch("hardlink");
    const fs::path art = llmp::test::Publish(store, llmp::test::Render(SamplePlan()));
    const fs::path external_link = store / "external-hardlink";
    fs::create_hard_link(art / "data" / "00000.safetensors", external_link);

    auto strict = artifact::VerifyArtifactDeep(art);
    ASSERT_FALSE(strict.has_value());
    EXPECT_EQ(strict.error().rule, Rule::kFileType) << strict.error().ToString();

    auto allowed = artifact::VerifyArtifactDeep(art, {.reject_hardlinks = false});
    EXPECT_TRUE(allowed.has_value()) << allowed.error().ToString();
  }
}

TEST(ArtifactVerifyTest, DetectsCorruptedKeptMetadata) {
  const fs::path store = Scratch("bad-meta");
  const fs::path art = llmp::test::Publish(store, llmp::test::Render(SamplePlan()));
  FlipByteAt(art / "meta" / "config.json", 0);

  auto report = artifact::VerifyArtifactDeep(art);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().rule, Rule::kHash) << report.error().ToString();
}

TEST(ArtifactVerifyTest, CliVerifySingleArtifactAndStore) {
  const fs::path store = Scratch("cli-verify");
  const fs::path art = llmp::test::Publish(store, llmp::test::Render(SamplePlan()));

  const auto run_cli = [](std::vector<std::string_view> args, std::string& out, std::string& err) {
    std::FILE* f_out = std::tmpfile();
    std::FILE* f_err = std::tmpfile();
    const int rc = llmp::cli::Run(args, f_out, f_err);
    out = ReadAllFile(f_out);
    err = ReadAllFile(f_err);
    std::fclose(f_out);
    std::fclose(f_err);
    return rc;
  };

  std::string out;
  std::string err;
  const std::string art_str = art.string();
  const std::string store_str = store.string();
  EXPECT_EQ(run_cli({"verify", art_str}, out, err), llmp::cli::kExitOk) << err;
  EXPECT_NE(out.find("ok "), std::string::npos) << out;

  EXPECT_EQ(run_cli({"verify", store_str}, out, err), llmp::cli::kExitOk) << err;
  EXPECT_NE(out.find("verified 1 artifacts (1 ok, 0 failed)"), std::string::npos) << out;

  // Corrupt metadata and confirm store verify fails.
  FlipByteAt(art / "meta" / "config.json", 0);
  EXPECT_EQ(run_cli({"verify", store_str}, out, err), llmp::cli::kExitFailure);
  EXPECT_NE(err.find("hash:"), std::string::npos) << err;

  // Missing manifest.json on a single artifact must fail (never silently pass as empty store).
  fs::remove(art / "manifest.json");
  EXPECT_EQ(run_cli({"verify", art_str}, out, err), llmp::cli::kExitFailure);
  // Store verify must also fail on a malformed artifact subdirectory missing manifest.json.
  EXPECT_EQ(run_cli({"verify", store_str}, out, err), llmp::cli::kExitFailure);
}

TEST(ArtifactVerifyTest, StandaloneVerifierExecutableAndConfinement) {
  const std::string program = Env("LLMP_VERIFY_PROGRAM");
  if (program.empty()) {
    GTEST_SKIP() << "LLMP_VERIFY_PROGRAM is not set";
  }
  const fs::path store = Scratch("standalone");
  const fs::path art = llmp::test::Publish(store, llmp::test::Render(SamplePlan()));

  const std::vector<std::string> args = {"--confine", art.string()};
  auto proc = llmp::platform::RunCapturing(program, args, {}, 1U << 20U, {});
  ASSERT_TRUE(proc.has_value()) << proc.error();
  if (proc->exit_code != 0 && proc->err.find("Landlock") != std::string::npos) {
    // Fallback check without --confine if kernel lacks Landlock ABI 6.
    const std::vector<std::string> plain_args = {art.string()};
    proc = llmp::platform::RunCapturing(program, plain_args, {}, 1U << 20U, {});
    ASSERT_TRUE(proc.has_value()) << proc.error();
  }
  EXPECT_EQ(proc->exit_code, 0) << proc->err;
  EXPECT_NE(proc->out.find("ok "), std::string::npos) << proc->out;

  // Flip payload byte and confirm non-zero exit with chunk-hash diagnostic.
  auto opened = artifact::Artifact::Open(art);
  ASSERT_TRUE(opened.has_value());
  FlipByteAt(art / opened->shards()[0].path, opened->shards()[0].data_offset.value());
  const std::vector<std::string> bad_args = {art.string()};
  auto bad = llmp::platform::RunCapturing(program, bad_args, {}, 1U << 20U, {});
  ASSERT_TRUE(bad.has_value()) << bad.error();
  EXPECT_EQ(bad->exit_code, 1);
  EXPECT_NE(bad->err.find("chunk-hash"), std::string::npos) << bad->err;
}

}  // namespace
