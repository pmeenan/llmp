// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Importer hardening and cleanup tests (M3.5 review #17/#18, D-054, D-063):
// strict symlink/hardlink rejection, statvfs space pre-check with candidate
// removable artifacts, moved FoldDsparkMarkovHead, and explicit
// SamplingDefaultsOptions model-card fallback control.

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "artifact/artifact.h"
#include "artifact_writer.h"
#include "base/sha256.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/error.h"
#include "import/files.h"
#include "import/markov_head_fold.h"
#include "import/reader.h"
#include "import/sampling_defaults.h"
#include "import/space_check.h"
#include "spec/spec.h"

namespace {

namespace fs = std::filesystem;
namespace import = llmp::import;
namespace format = llmp::format;
using import::LinkPolicy;
using import::Rule;
using import::ScopedLinkPolicy;

std::string Env(const char* name) {
  const char* value = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
  return value == nullptr ? std::string() : std::string(value);
}

fs::path Scratch(std::string_view name) {
  const std::string base = Env("LLMP_TEST_SCRATCH");
  const fs::path root = base.empty() ? fs::path(::testing::TempDir()) : fs::path(base);
  const fs::path dir = root / "import-hardening" / name;
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);
  return dir;
}

std::uint16_t F32ToBf16(float value) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  bits += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(bits >> 16U);
}

float Bf16ToF32(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

void WriteBytes(const fs::path& path, std::string_view data) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

TEST(ImportHardeningTest, StrictLinkPolicyRejectsSymlinksAndHardlinks) {
  const fs::path dir = Scratch("links");
  const fs::path real_file = dir / "real.bin";
  WriteBytes(real_file, "payload");

  const fs::path sym_file = dir / "sym.bin";
  fs::create_symlink(real_file, sym_file);

  const fs::path hard_file = dir / "hard.bin";
  fs::create_hard_link(real_file, hard_file);

  const fs::path real_dir = dir / "ckpt_real";
  fs::create_directories(real_dir);
  const fs::path sym_dir = dir / "ckpt_sym";
  fs::create_symlink(real_dir, sym_dir);

  // Default policy follows symlinks and allows hardlinks.
  EXPECT_TRUE(import::OpenCheckpointFile(sym_file, 0).has_value());
  EXPECT_TRUE(import::OpenCheckpointFile(hard_file, 0).has_value());
  EXPECT_TRUE(import::CheckpointDirectory(sym_dir).has_value());

  // Strict policy rejects symlinks, hardlinks, and symlinked checkpoint dirs.
  {
    const ScopedLinkPolicy strict(LinkPolicy::kStrictNoLinks);

    auto sym_res = import::OpenCheckpointFile(sym_file, 0);
    ASSERT_FALSE(sym_res.has_value());
    EXPECT_EQ(sym_res.error().rule, Rule::kFileType) << sym_res.error().ToString();

    auto hard_res = import::OpenCheckpointFile(hard_file, 0);
    ASSERT_FALSE(hard_res.has_value());
    EXPECT_EQ(hard_res.error().rule, Rule::kFileType) << hard_res.error().ToString();

    auto dir_res = import::CheckpointDirectory(sym_dir);
    ASSERT_FALSE(dir_res.has_value());
    EXPECT_EQ(dir_res.error().rule, Rule::kFileType) << dir_res.error().ToString();

    // Trailing slash on a symlinked checkpoint directory must still be rejected.
    auto dir_slash_res = import::CheckpointDirectory(sym_dir / "");
    ASSERT_FALSE(dir_slash_res.has_value());
    EXPECT_EQ(dir_slash_res.error().rule, Rule::kFileType) << dir_slash_res.error().ToString();

    // Intermediate symlinked subdirectory inside checkpoint must be rejected by ResolvesInside.
    const fs::path outside_dir = dir / "outside";
    fs::create_directories(outside_dir);
    WriteBytes(outside_dir / "escape.bin", "escape");
    fs::create_symlink(outside_dir, real_dir / "sub_sym");
    EXPECT_FALSE(import::ResolvesInside(real_dir, real_dir / "sub_sym" / "escape.bin"));

    // A regular unlinked file still opens cleanly under strict policy.
    const fs::path solo_file = dir / "solo.bin";
    WriteBytes(solo_file, "solo");
    EXPECT_TRUE(import::OpenCheckpointFile(solo_file, 0).has_value());
  }

  // Policy restores on scope exit.
  EXPECT_EQ(import::CurrentLinkPolicy(), LinkPolicy::kFollowRegular);
}

TEST(ImportHardeningTest, SpaceCheckReportsDeficitAndRemovableCandidates) {
  const fs::path store = Scratch("space-check");

  // Populate store with two synthetic artifacts of distinct sizes.
  const fs::path small_art = store / "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const fs::path large_art = store / "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
  fs::create_directories(small_art / "data");
  fs::create_directories(large_art / "data");
  WriteBytes(small_art / "manifest.json", "{}");
  WriteBytes(small_art / "data" / "00000.safetensors", std::string(1024, '\0'));
  WriteBytes(large_art / "manifest.json", "{}");
  WriteBytes(large_art / "data" / "00000.safetensors", std::string(8192, '\0'));

  // Sufficient space succeeds.
  auto ok = import::CheckImportSpace(store, 4096, 1024, /*available_override=*/10000);
  ASSERT_TRUE(ok.has_value()) << ok.error().ToString();
  EXPECT_EQ(ok->deficit_bytes, 0U);

  // Insufficient space fails with required/reserve/available/deficit and largest candidate first.
  auto fail = import::CheckImportSpace(store, 10000, 2000, /*available_override=*/5000);
  ASSERT_FALSE(fail.has_value());
  EXPECT_EQ(fail.error().rule, Rule::kIo);
  const std::string_view detail = fail.error().detail.view();
  EXPECT_NE(detail.find("need 12000 bytes"), std::string_view::npos) << detail;
  EXPECT_NE(detail.find("deficit 7000 bytes"), std::string_view::npos) << detail;
  const std::size_t pos_large = detail.find("bbbbbbbb");
  const std::size_t pos_small = detail.find("aaaaaaaa");
  ASSERT_NE(pos_large, std::string_view::npos) << detail;
  ASSERT_NE(pos_small, std::string_view::npos) << detail;
  EXPECT_LT(pos_large, pos_small) << detail;
}

TEST(ImportHardeningTest, FoldDsparkMarkovHeadComputesExpectedProjectionAndCleansTempFile) {
  const fs::path dir = Scratch("markov-fold");
  const fs::path store = dir / "store";
  fs::create_directories(store);

  // Target artifact with BF16 unembed.weight [width=2, vocab_rows=3].
  constexpr std::uint64_t kWidth = 2;
  constexpr std::uint64_t kVocab = 3;
  constexpr std::uint64_t kRank = 2;

  llmp::test::V1Plan plan;
  format::TensorFormat unembed_fmt{.encoding = format::Encoding::kBF16,
                                   .layout = format::Layout::kDense};
  unembed_fmt.shape = *format::ShapeOf(std::vector<std::uint64_t>{kWidth, kVocab});
  plan.groups = {
      llmp::test::V1Group{
          .kind = llmp::artifact::GroupKind::kHead,
          .resources = {llmp::test::V1Resource{.name = "unembed.weight", .format = unembed_fmt}},
      },
  };
  auto rendered = llmp::test::Render(plan);
  const fs::path target_dir = llmp::test::Publish(store, rendered);
  auto target_art = llmp::artifact::Artifact::Open(target_dir);
  ASSERT_TRUE(target_art.has_value()) << target_art.error().ToString();

  // Overwrite unembed.weight payload in the shard with known BF16 values:
  // row 0: [1, 2], row 1: [3, 4], row 2: [-1, 0.5]
  const auto res_idx = target_art->FindResource("unembed.weight");
  ASSERT_TRUE(res_idx.has_value());
  const auto placement = target_art->ResourcePlacement(*res_idx);
  ASSERT_TRUE(placement.has_value());
  const auto& grp = target_art->groups()[placement->group];
  const auto& sh = target_art->shards()[grp.shard];
  const std::uint64_t unembed_off =
      sh.data_offset.value() + grp.offset.value() + placement->offset.value();
  const std::vector<std::uint16_t> lm_vals = {
      F32ToBf16(1.0F),  F32ToBf16(2.0F),   // row 0
      F32ToBf16(3.0F),  F32ToBf16(4.0F),   // row 1
      F32ToBf16(-1.0F), F32ToBf16(0.5F),   // row 2
  };
  {
    std::fstream sf(target_dir / sh.path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(sf.is_open());
    sf.seekp(static_cast<std::streamoff>(unembed_off));
    sf.write(reinterpret_cast<const char*>(lm_vals.data()),
             static_cast<std::streamsize>(lm_vals.size() * sizeof(std::uint16_t)));
  }

  // Write hidden_out.weight ([rank=2, width=2]: [[2, 0], [0, 3]]) and hidden_out.bias ([1, -1]).
  const fs::path drafter_bin = dir / "drafter.bin";
  const std::vector<std::uint16_t> h_weight = {
      F32ToBf16(2.0F), F32ToBf16(0.0F),  // k=0
      F32ToBf16(0.0F), F32ToBf16(3.0F),  // k=1
  };
  const std::vector<std::uint16_t> h_bias = {F32ToBf16(1.0F), F32ToBf16(-1.0F)};
  {
    std::ofstream out(drafter_bin, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(h_weight.data()),
              static_cast<std::streamsize>(h_weight.size() * sizeof(std::uint16_t)));
    out.write(reinterpret_cast<const char*>(h_bias.data()),
              static_cast<std::streamsize>(h_bias.size() * sizeof(std::uint16_t)));
  }

  import::Checkpoint ckpt;
  ckpt.files.push_back({.name = "drafter.bin",
                        .path = drafter_bin,
                        .bytes = (h_weight.size() + h_bias.size()) * sizeof(std::uint16_t)});
  format::TensorFormat hw_fmt{.encoding = format::Encoding::kBF16,
                              .layout = format::Layout::kDense};
  hw_fmt.shape = *format::ShapeOf(std::vector<std::uint64_t>{kRank, kWidth});
  format::TensorFormat hb_fmt{.encoding = format::Encoding::kBF16,
                              .layout = format::Layout::kDense};
  hb_fmt.shape = *format::ShapeOf(std::vector<std::uint64_t>{kWidth});
  ckpt.tensors.push_back({.name = "markov_head.hidden_out.weight",
                          .format = hw_fmt,
                          .extent = {.file = 0, .offset = 0, .bytes = h_weight.size() * 2}});
  ckpt.tensors.push_back(
      {.name = "markov_head.hidden_out.bias",
       .format = hb_fmt,
       .extent = {.file = 0, .offset = h_weight.size() * 2, .bytes = h_bias.size() * 2}});

  llmp::spec::ModelSpec target_model;
  fs::path temp_path;
  {
    import::FoldedMarkovHeadFile temp_file;
    auto folded = import::FoldDsparkMarkovHead(*target_art, target_dir, target_model, dir, ckpt,
                                               temp_file);
    ASSERT_TRUE(folded.has_value()) << folded.error().ToString();
    EXPECT_TRUE(*folded);
    temp_path = temp_file.path();
    EXPECT_TRUE(fs::exists(temp_path));

    ASSERT_EQ(ckpt.tensors.size(), 2U);
    EXPECT_EQ(ckpt.tensors[0].name, "markov_head.fold_weight");
    EXPECT_EQ(ckpt.tensors[1].name, "markov_head.fold_bias");

    // Verify folded values:
    // fold_weight[v, r]: row 0 -> [2, 6], row 1 -> [6, 12], row 2 -> [-2, 1.5]
    // fold_bias[v]:      row 0 -> 1*1 + 2*(-1) = -1, row 1 -> 3 - 4 = -1, row 2 -> -1 - 0.5 = -1.5
    std::ifstream in(temp_path, std::ios::binary);
    ASSERT_TRUE(in.is_open());
    std::vector<std::uint16_t> fw(kVocab * kRank);
    std::vector<float> fb(kVocab);
    ASSERT_TRUE(in.read(reinterpret_cast<char*>(fw.data()),
                        static_cast<std::streamsize>(fw.size() * sizeof(std::uint16_t))));
    ASSERT_TRUE(in.read(reinterpret_cast<char*>(fb.data()),
                        static_cast<std::streamsize>(fb.size() * sizeof(float))));

    EXPECT_NEAR(Bf16ToF32(fw[0]), 2.0F, 1e-3F);
    EXPECT_NEAR(Bf16ToF32(fw[1]), 6.0F, 1e-3F);
    EXPECT_NEAR(Bf16ToF32(fw[2]), 6.0F, 1e-3F);
    EXPECT_NEAR(Bf16ToF32(fw[3]), 12.0F, 1e-3F);
    EXPECT_NEAR(Bf16ToF32(fw[4]), -2.0F, 1e-3F);
    EXPECT_NEAR(Bf16ToF32(fw[5]), 1.5F, 1e-3F);

    EXPECT_NEAR(fb[0], -1.0F, 1e-5F);
    EXPECT_NEAR(fb[1], -1.0F, 1e-5F);
    EXPECT_NEAR(fb[2], -1.5F, 1e-5F);
  }
  // FoldedMarkovHeadFile removes its temporary file on destruction.
  EXPECT_FALSE(fs::exists(temp_path));
}

TEST(ImportHardeningTest, SamplingDefaultsModelCardFallbackIsExplicitlyControllable) {
  const fs::path dir = Scratch("sampling-defaults");
  const fs::path readme = dir / "README.md";
  const std::string text = "Recommended settings:\n- temperature: 0.7\n- top_p: 0.9\n";
  WriteBytes(readme, text);
  auto opened = import::OpenCheckpointFile(readme, 0);
  ASSERT_TRUE(opened.has_value()) << opened.error().ToString();

  import::Checkpoint ckpt;
  ckpt.files.push_back({.name = "README.md",
                        .path = readme,
                        .bytes = opened->bytes,
                        .device = opened->device,
                        .inode = opened->inode,
                        .parsed = {opened->bytes, llmp::base::Sha256().Update(text).Finish()}});

  auto budget = import::SamplingDefaultsBound(ckpt);
  ASSERT_TRUE(budget.has_value()) << budget.error().ToString();

  // Disabled fallback ignores README.md.
  auto disabled = import::ReadSamplingDefaults(ckpt, *budget, {}, {.allow_model_card_fallback = false});
  ASSERT_TRUE(disabled.has_value()) << disabled.error().ToString();
  EXPECT_FALSE(disabled->temperature.has_value());
  EXPECT_FALSE(disabled->top_p.has_value());

  // Enabled fallback (default) extracts README.md defaults.
  auto enabled = import::ReadSamplingDefaults(ckpt, *budget, {}, {.allow_model_card_fallback = true});
  ASSERT_TRUE(enabled.has_value()) << enabled.error().ToString();
  ASSERT_TRUE(enabled->temperature.has_value());
  ASSERT_TRUE(enabled->top_p.has_value());
  EXPECT_DOUBLE_EQ(*enabled->temperature, 0.7);
  EXPECT_DOUBLE_EQ(*enabled->top_p, 0.9);
}

}  // namespace
