// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "artifact_writer.h"
#include "base/media.h"
#include "config/node_config.h"
#include "expected_error.h"
#include "runtime/model_settings.h"
#include "tokenizer/tokenizer.h"

namespace {

// An independent small ModelProto writer: one unknown, BOS/EOS, byte
// fallback and two normal pieces. Omitting scores supplies protobuf's 0.
std::string Varint(std::uint64_t value) {
  std::string bytes;
  do {
    const auto low = value & 127U;
    value >>= 7U;
    bytes.push_back(static_cast<char>(low | (value != 0 ? 128U : 0U)));
  } while (value != 0);
  return bytes;
}
std::string Scalar(unsigned field, std::uint64_t value) {
  return Varint(std::uint64_t{field} << 3U) + Varint(value);
}
std::string Bytes(unsigned field, std::string_view bytes) {
  return Varint((std::uint64_t{field} << 3U) | 2U) + Varint(bytes.size()) + std::string(bytes);
}
std::string Model() {
  std::string model;
  const auto piece = [&](std::string_view text, unsigned kind) {
    model += Bytes(1, Bytes(1, text) + Scalar(3, kind));
  };
  piece("<unk>", 2);
  piece("<bos>", 3);
  piece("<eos>", 3);
  constexpr std::string_view hex = "0123456789ABCDEF";
  for (unsigned b = 0; b < 256; ++b) {
    std::string text = "<0x00>";
    text[3] = hex[b >> 4U];
    text[4] = hex[b & 15U];
    piece(text, 6);
  }
  piece("▁", 1);
  piece("a", 1);
  model += Bytes(2, Scalar(3, 2) + Scalar(35, 1) + Scalar(40, 0) + Scalar(41, 1) + Scalar(42, 2));
  model += Bytes(3, Bytes(1, "identity") + Scalar(3, 0) + Scalar(4, 0));
  return model;
}

class TokenizerAssets : public testing::Test {
 protected:
  void SetUp() override {
    const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
    ASSERT_NE(scratch, nullptr);
    path_ = std::filesystem::path(scratch) / "tokenizer-assets" /
            testing::UnitTest::GetInstance()->current_test_info()->name();
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }
  void TearDown() override { std::filesystem::remove_all(path_); }
  std::filesystem::path path_;
};

TEST_F(TokenizerAssets, KeptSentencePieceLoadsAndAppliesTheKeptConfig) {
  llmp::test::V1Plan plan;
  plan.container = "safetensors";
  plan.groups = {{.kind = llmp::artifact::GroupKind::kGlobal,
                  .resources = {{.name = "weight",
                                 .format = {.encoding = llmp::format::Encoding::kBF16,
                                            .layout = llmp::format::Layout::kDense,
                                            .shape = {.ne = {1, 1, 1, 1}, .rank = 1}}}}}};
  plan.meta = {{"tokenizer.model", Model()},
               {"tokenizer_config.json",
                R"({"bos_token":"<bos>","eos_token":"<eos>","add_bos_token":true,)"
                R"("add_eos_token":false,"chat_template":"{{ bos_token }}{{ messages }}"})"}};
  const auto artifact =
      llmp::artifact::Artifact::Open(llmp::test::Publish(path_, llmp::test::Render(plan)));
  ASSERT_TRUE(artifact)
      << llmp::test_support::Failed(artifact, &llmp::artifact::Error::ToString).value_or("");
  auto assets = llmp::runtime::ReadChatAssets(*artifact, {});
  ASSERT_TRUE(assets) << llmp::test_support::Failed(assets).value_or("");
  EXPECT_EQ(assets->from, "tokenizer.model");
  EXPECT_TRUE(assets->chat_template);
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(std::move(assets->spec));
  ASSERT_TRUE(tokenizer)
      << llmp::test_support::Failed(tokenizer, &llmp::tokenizer::Error::ToString).value_or("");
  std::vector<llmp::tokenizer::TokenId> ids;
  ASSERT_TRUE(tokenizer->Encode("a", {.add_bos_eos = true}, ids));
  EXPECT_EQ(ids, (std::vector<llmp::tokenizer::TokenId>{1, 260}));
}

TEST_F(TokenizerAssets, AKeptMalformedJsonDoesNotFallBackToTheModel) {
  llmp::test::V1Plan plan;
  plan.container = "safetensors";
  plan.groups = {{.kind = llmp::artifact::GroupKind::kGlobal,
                  .resources = {{.name = "weight",
                                 .format = {.encoding = llmp::format::Encoding::kBF16,
                                            .layout = llmp::format::Layout::kDense,
                                            .shape = {.ne = {1, 1, 1, 1}, .rank = 1}}}}}};
  plan.meta = {{"tokenizer.model", Model()}, {"tokenizer.json", "{ malformed"}};
  const auto artifact =
      llmp::artifact::Artifact::Open(llmp::test::Publish(path_, llmp::test::Render(plan)));
  ASSERT_TRUE(artifact)
      << llmp::test_support::Failed(artifact, &llmp::artifact::Error::ToString).value_or("");
  const auto assets = llmp::runtime::ReadChatAssets(*artifact, {});
  ASSERT_FALSE(assets);
  EXPECT_NE(assets.error().find("tokenizer.json:"), std::string::npos);
}

// One BF16 weight and the given kept files.
std::filesystem::path PublishWith(const std::filesystem::path& path,
                                  std::vector<std::pair<std::string, std::string>> meta) {
  llmp::test::V1Plan plan;
  plan.container = "safetensors";
  plan.groups = {{.kind = llmp::artifact::GroupKind::kGlobal,
                  .resources = {{.name = "weight",
                                 .format = {.encoding = llmp::format::Encoding::kBF16,
                                            .layout = llmp::format::Layout::kDense,
                                            .shape = {.ne = {1, 1, 1, 1}, .rank = 1}}}}}};
  plan.meta = std::move(meta);
  return llmp::test::Publish(path, llmp::test::Render(plan));
}

// Self-contained artifacts (owner, 2026-11-16): an artifact that keeps no
// tokenizer is refused, naming the re-import, even when its source
// checkpoint's tokenizer sits beside it; nothing reads a source directory.
TEST_F(TokenizerAssets, AnArtifactKeepingNoTokenizerIsRefusedNotCompletedFromItsSource) {
  const auto source = path_ / "checkpoint";
  std::filesystem::create_directories(source);
  {
    std::FILE* out = std::fopen((source / "tokenizer.model").c_str(), "wb");
    ASSERT_NE(out, nullptr);
    const std::string model = Model();
    ASSERT_EQ(std::fwrite(model.data(), 1, model.size(), out), model.size());
    std::fclose(out);
  }
  const auto artifact = llmp::artifact::Artifact::Open(
      PublishWith(path_ / "store", {{"config.json", R"({"architectures":["X"]})"}}));
  ASSERT_TRUE(artifact)
      << llmp::test_support::Failed(artifact, &llmp::artifact::Error::ToString).value_or("");
  llmp::config::ModelEntry entry;
  entry.name = "m";
  const auto assets = llmp::runtime::ReadChatAssets(*artifact, entry);
  ASSERT_FALSE(assets);
  EXPECT_NE(assets.error().find("keeps no tokenizer"), std::string::npos) << assets.error();
  EXPECT_NE(assets.error().find("re-import"), std::string::npos) << assets.error();
}

// The configuration's paths override what the artifact keeps (a patched
// template, a tokenizer experiment); unset, the kept files serve.
TEST_F(TokenizerAssets, ConfiguredPathsOverrideTheKeptFiles) {
  const auto artifact = llmp::artifact::Artifact::Open(PublishWith(
      path_ / "store",
      {{"tokenizer.json", "{ malformed"}, {"chat_template.jinja", "kept {{ messages }}"}}));
  ASSERT_TRUE(artifact)
      << llmp::test_support::Failed(artifact, &llmp::artifact::Error::ToString).value_or("");
  llmp::config::ModelEntry entry;
  entry.name = "m";
  // Unset: the kept (malformed) tokenizer.json is read and refused.
  ASSERT_FALSE(llmp::runtime::ReadChatAssets(*artifact, entry));
  const auto write = [&](const std::filesystem::path& file, const std::string& text) {
    std::FILE* out = std::fopen(file.c_str(), "wb");
    ASSERT_NE(out, nullptr);
    ASSERT_EQ(std::fwrite(text.data(), 1, text.size(), out), text.size());
    std::fclose(out);
  };
  write(path_ / "override.model", Model());
  write(path_ / "override.jinja", "override {{ messages }}");
  entry.tokenizer = path_ / "override.model";
  auto assets = llmp::runtime::ReadChatAssets(*artifact, entry);
  ASSERT_TRUE(assets) << llmp::test_support::Failed(assets).value_or("");
  EXPECT_EQ(assets->from, (path_ / "override.model").string());
  ASSERT_TRUE(assets->chat_template);
  EXPECT_EQ(*assets->chat_template, "kept {{ messages }}");
  entry.chat_template = path_ / "override.jinja";
  assets = llmp::runtime::ReadChatAssets(*artifact, entry);
  ASSERT_TRUE(assets) << llmp::test_support::Failed(assets).value_or("");
  ASSERT_TRUE(assets->chat_template);
  EXPECT_EQ(*assets->chat_template, "override {{ messages }}");
}

// Config overrides win over valid kept metadata too, and a broken override
// path fails cleanly rather than falling back to the kept files.
TEST_F(TokenizerAssets, ValidKeptAssetsAreOverriddenAndMissingOverrideDoesNotFallBack) {
  const auto artifact = llmp::artifact::Artifact::Open(
      PublishWith(path_ / "store",
                  {{"tokenizer.model", Model()}, {"chat_template.jinja", "kept {{ messages }}"}}));
  ASSERT_TRUE(artifact)
      << llmp::test_support::Failed(artifact, &llmp::artifact::Error::ToString).value_or("");
  const auto write = [&](const std::filesystem::path& file, const std::string& text) {
    std::FILE* out = std::fopen(file.c_str(), "wb");
    ASSERT_NE(out, nullptr);
    ASSERT_EQ(std::fwrite(text.data(), 1, text.size(), out), text.size());
    std::fclose(out);
  };
  const std::string hf_tokenizer =
      R"({"added_tokens":[],"decoder":{"type":"ByteLevel"},"model":{"type":"BPE",)"
      R"("vocab":{"a":0,"b":1},"merges":[]},"pre_tokenizer":{"type":"ByteLevel",)"
      R"("add_prefix_space":false,"use_regex":false}})";
  write(path_ / "override.json", hf_tokenizer);
  write(path_ / "override.jinja", "override {{ messages }}");

  // Chat template override alone keeps the artifact's own tokenizer.
  llmp::config::ModelEntry template_only;
  template_only.name = "m";
  template_only.chat_template = path_ / "override.jinja";
  auto assets = llmp::runtime::ReadChatAssets(*artifact, template_only);
  ASSERT_TRUE(assets) << llmp::test_support::Failed(assets).value_or("");
  EXPECT_EQ(assets->from, "tokenizer.model");
  ASSERT_TRUE(assets->chat_template);
  EXPECT_EQ(*assets->chat_template, "override {{ messages }}");

  // Tokenizer override (.json) wins over the valid kept tokenizer.model.
  llmp::config::ModelEntry tokenizer_only;
  tokenizer_only.name = "m";
  tokenizer_only.tokenizer = path_ / "override.json";
  assets = llmp::runtime::ReadChatAssets(*artifact, tokenizer_only);
  ASSERT_TRUE(assets) << llmp::test_support::Failed(assets).value_or("");
  EXPECT_EQ(assets->from, (path_ / "override.json").string());
  ASSERT_TRUE(assets->chat_template);
  EXPECT_EQ(*assets->chat_template, "kept {{ messages }}");

  // A missing override path fails cleanly and does not fall back.
  llmp::config::ModelEntry missing_tokenizer;
  missing_tokenizer.name = "m";
  missing_tokenizer.tokenizer = path_ / "does-not-exist.json";
  EXPECT_FALSE(llmp::runtime::ReadChatAssets(*artifact, missing_tokenizer));

  llmp::config::ModelEntry missing_template;
  missing_template.name = "m";
  missing_template.chat_template = path_ / "does-not-exist.jinja";
  EXPECT_FALSE(llmp::runtime::ReadChatAssets(*artifact, missing_template));
}

TEST_F(TokenizerAssets, KeptTiktokenModelLoadsAndAppliesTheKeptConfig) {
  std::string tiktoken;
  for (unsigned b = 0; b < 256; ++b) {
    const std::uint8_t byte = static_cast<std::uint8_t>(b);
    tiktoken += llmp::base::Base64Encode(std::span<const std::uint8_t>(&byte, 1));
    tiktoken += ' ';
    tiktoken += std::to_string(b);
    tiktoken += '\n';
  }
  const std::uint8_t hi[] = {'h', 'i'};
  tiktoken += llmp::base::Base64Encode(hi) + " 256\n";
  const std::string config =
      R"({"eos_token":"<|im_end|>","pretokenize_regex":"\\S+|\\s+",)"
      R"("added_tokens_decoder":{"257":{"content":"<|im_end|>","lstrip":false,)"
      R"("normalized":false,"rstrip":false,"single_word":false,"special":true}}})";
  const auto artifact = llmp::artifact::Artifact::Open(PublishWith(
      path_ / "store", {{"tiktoken.model", tiktoken}, {"tokenizer_config.json", config}}));
  ASSERT_TRUE(artifact)
      << llmp::test_support::Failed(artifact, &llmp::artifact::Error::ToString).value_or("");
  auto assets = llmp::runtime::ReadChatAssets(*artifact, {});
  ASSERT_TRUE(assets) << llmp::test_support::Failed(assets).value_or("");
  EXPECT_EQ(assets->from, "tiktoken.model");
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(std::move(assets->spec));
  ASSERT_TRUE(tokenizer)
      << llmp::test_support::Failed(tokenizer, &llmp::tokenizer::Error::ToString).value_or("");
  std::vector<llmp::tokenizer::TokenId> ids;
  ASSERT_TRUE(tokenizer->Encode("hi<|im_end|>",
                                {.special = llmp::tokenizer::SpecialTokens::kParse}, ids));
  EXPECT_EQ(ids, (std::vector<llmp::tokenizer::TokenId>{256, 257}));
}

}  // namespace
