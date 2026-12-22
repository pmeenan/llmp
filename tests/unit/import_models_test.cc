// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The container readers (import/) on the real checkpoints of the current
// models: the Gemma 2 and Gemma 3 source GGUFs give, through their mappings
// and their own metadata, the spec their published v1 artifacts store,
// tensor for tensor in the same formats, and the GGUFs of Gemma 4, its
// assistants, DeepSeek V4, DSpark and Qwen3.8 the formats of theirs; the
// split and single GGUFs read whole; Qwen3.8's ModelOpt checkpoint pairs
// every NVFP4 and MXFP8 weight; Qwen-Image-2.1's pipeline is its v1
// composition's components tensor for tensor and byte for byte; the Qwen2.5
// EXL3 fixtures are their v1 imports; Qwen3.8's MLX checkpoint pairs every
// quantized module and decodes within its quantization of the native
// checkpoint's weights; and the safetensors reader leaves an MLX
// checkpoint to its reader. Needs the model files (label `models`); each
// case fails without its files.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/composition.h"
#include "artifact/format_json.h"
#include "artifact/layout.h"
#include "base/json.h"
#include "base/sha256.h"
#include "cli/import.h"
#include "components/step.h"
#include "expected_error.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/error.h"
#include "import/image_pipeline.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/readers/gguf.h"
#include "import/readers/safetensors.h"
#include "kernels/reference/decode.h"
#include "qwen38_gguf_normalization_fixture.h"
#include "spec/mapping.h"
#include "spec/spec.h"
#include "spec/stored.h"
#include "staged_source.h"
#include "v1_frozen.h"

namespace llmp::import {
namespace {

std::filesystem::path Models() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): tests read, never set, the environment
  if (const char* dir = std::getenv("LLMP_TEST_MODELS"); dir != nullptr) {
    return dir;
  }
  const char* home = std::getenv("HOME");  // NOLINT(concurrency-mt-unsafe)
  return home != nullptr ? std::filesystem::path(home) / ".local/share/llmp" : "";
}

bool Exists(const std::filesystem::path& path) {
  std::error_code error;
  return std::filesystem::exists(path, error);
}

// Every tensor inside its file, its format the size rule's for its bytes.
void ExpectWellFormed(const Checkpoint& c) {
  for (const Tensor& t : c.tensors) {
    ASSERT_LT(t.extent.file, c.files.size()) << t.name;
    EXPECT_LE(t.extent.offset + t.extent.bytes, c.files[t.extent.file].bytes) << t.name;
    const auto parts = format::PartsOf(t.format);
    ASSERT_TRUE(parts.has_value()) << t.name;
    const auto part = parts->Find(t.part);
    ASSERT_TRUE(part.has_value()) << t.name;
    const auto source_bytes = SourcePartBytes(t);
    ASSERT_TRUE(source_bytes) << t.name;
    EXPECT_EQ(*source_bytes, t.extent.bytes) << t.name;
  }
}

std::string InventoryDigest(const spec::Source& source) {
  std::map<std::string, const spec::SourceTensor*, std::less<>> ordered;
  for (const auto& tensor : source.tensors) ordered.emplace(tensor.name, &tensor);
  base::Sha256 hash;
  for (const auto& [name, tensor] : ordered) {
    std::string format;
    artifact::AppendFormatJson(tensor->format, format);
    hash.Update(name).Update("\n").Update(format);
    hash.Update(tensor->experts ? "experts\n" : "dense\n");
    hash.Update(format::PartRoleName(tensor->part)).Update("\n");
  }
  return base::ToHex(hash.Finish());
}

void ReportNormalized(std::string_view name, const NormalizedPlan& plan) {
  const auto spec = base::ToHex(plan.spec().Digest());
  const auto inventory = InventoryDigest(plan.canonical());
  std::printf("normalized %.*s spec=%s inventory=%s\n", static_cast<int>(name.size()), name.data(),
              spec.c_str(), inventory.c_str());
}

// Uses pinned real config/index bytes, but generates tensor descriptors only.
// It never opens or invents the absent 27B weight payloads.
TEST(ImportGemmaMetadataTest, Official27BConfigsAndIndexNamesProduceTheDeclaredTextSpecs) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): tests read, never set, the environment
  const char* metadata_root = std::getenv("LLMP_TEST_GEMMA27_METADATA");
  const auto root =
      std::filesystem::path(metadata_root ? metadata_root : "/mnt/llm/checkpoints/hf/google");
  for (const bool gemma3 : {false, true}) {
    const auto directory =
        root / (gemma3 ? "gemma-3-27b-it@005ad3404e59d6023443cb575daa05336842228a"
                       : "gemma-2-27b-it@aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0");
    if (!Exists(directory / "config.json") || !Exists(directory / "model.safetensors.index.json")) {
      // NOLINTNEXTLINE(concurrency-mt-unsafe): tests read, never set, the environment
      ASSERT_EQ(std::getenv("LLMP_REQUIRE_GEMMA27_METADATA"), nullptr) << directory;
      GTEST_FAIL() << "pinned Gemma 27B config/index metadata is absent: " << directory;
    }
    const auto read = [&](std::string_view name) {
      auto file = OpenCheckpointFile(directory / name, 0);
      EXPECT_TRUE(file);
      return file ? ReadDocument(*file, 2ULL << 20U, 0)
                  : std::expected<std::string, Error>(std::unexpected(file.error()));
    };
    auto config_text = read("config.json");
    auto index_text = read("model.safetensors.index.json");
    ASSERT_TRUE(config_text);
    ASSERT_TRUE(index_text);
    EXPECT_EQ(base::ToHex(base::Sha256().Update(*config_text).Finish()),
              gemma3 ? "cabd884f5e0d4f01a5bd7fe14bd4bacd0bd83f3725a02acbdc4e72dc001835fa"
                     : "8e560335c5f3156a7340edd8087e9a23339b71072338016f46f3f5ef89b8eb05");
    EXPECT_EQ(base::ToHex(base::Sha256().Update(*index_text).Finish()),
              gemma3 ? "71567cc4dcf16476da69af42108fb6b30b24f6cf49a4f71f9917da57715f74c5"
                     : "0912fde150e64f7ea677c29e73dd59f7aaadbfac8cbb338745ce93321572ce43");
    auto config = base::json::Parse(*config_text);
    auto index = base::json::Parse(*index_text);
    ASSERT_TRUE(config);
    ASSERT_TRUE(index);
    const auto model_config_root = config->root();
    const auto text = gemma3 ? *model_config_root.find("text_config") : model_config_root;
    const auto integer = [&](std::string_view key) {
      return static_cast<std::uint64_t>(*text.find(key)->int64());
    };
    const auto width = integer("hidden_size"), hidden = integer("intermediate_size");
    const auto heads = integer("num_attention_heads"), kv = integer("num_key_value_heads");
    const auto dim = integer("head_dim"), layers = integer("num_hidden_layers");
    // The official Gemma3 config omits this architecture-default vocabulary.
    const auto vocabulary = gemma3 ? 262208ULL : integer("vocab_size");
    Checkpoint source{.container = "safetensors",
                      .architecture = gemma3 ? "gemma3" : "gemma2",
                      .files = {{.name = "descriptor-only"}}};
    auto metadata = FlattenMetadata(model_config_root);
    ASSERT_TRUE(metadata);
    source.metadata = std::move(*metadata);
    const auto* mapping = FindImportMapping(source.container, source.architecture);
    ASSERT_NE(mapping, nullptr);
    auto selected = spec::ResolveSourceMapping(*mapping, source.architecture, source.container);
    ASSERT_TRUE(selected) << selected.error();
    const auto* table = &selected->mapping;
    const auto weights = index->root().find("weight_map");
    ASSERT_TRUE(weights && weights->is_object());
    for (std::size_t i = 0; i < weights->size(); ++i) {
      const auto name = weights->key(i);
      const std::string_view pfx = table->tensor_prefix;
      const std::string_view unprefixed =
          !pfx.empty() && name.starts_with(pfx) ? name.substr(pfx.size()) : std::string_view{};
      const auto alias = std::ranges::find_if(table->tensor_aliases, [&](const auto& candidate) {
        const std::string_view target = pfx.empty() ? name : unprefixed;
        return !target.empty() && normalization_detail::Match(candidate.source, target,
                                                              static_cast<std::uint32_t>(layers))
                                      .has_value();
      });
      std::vector<std::uint64_t> shape{1};
      if (alias == table->tensor_aliases.end()) {
        ASSERT_TRUE(std::ranges::any_of(table->ignored_tensor_prefixes, [&](auto prefix) {
          return name.starts_with(prefix);
        })) << name;
      } else {
        const auto role =
            std::ranges::find(table->tensors, alias->canonical, &spec::TensorRule::pattern);
        ASSERT_NE(role, table->tensors.end());
        if (role->slot == "embedding" || role->slot == "output")
          shape = {width, vocabulary};
        else if (role->slot == "final_norm")
          shape = {width};
        else if (role->role == "norm" || role->role == "post_norm")
          shape = {width};
        else if (role->role == "q_norm" || role->role == "k_norm")
          shape = {dim};
        else if (role->slot == "ffn")
          shape = role->role == "down" ? std::vector<std::uint64_t>{hidden, width}
                                       : std::vector<std::uint64_t>{width, hidden};
        else if (role->role == "q")
          shape = {width, heads * dim};
        else if (role->role == "k" || role->role == "v")
          shape = {width, kv * dim};
        else if (role->role == "output")
          shape = {heads * dim, width};
        else
          FAIL() << name;
      }
      format::TensorFormat descriptor{.encoding = format::Encoding::kBF16,
                                      .layout = format::Layout::kDense,
                                      .shape = *format::ShapeOf(shape)};
      const auto bytes = (*format::PartsOf(descriptor))[0].bytes;
      const auto offset = source.files.front().bytes;
      std::ranges::reverse(shape);
      source.tensors.push_back({.name = std::string(name),
                                .format = descriptor,
                                .extent = {.offset = offset, .bytes = bytes},
                                .dtype = "BF16",
                                .dims = std::move(shape)});
      source.files.front().bytes += bytes;
    }
    auto plan = Normalize(std::move(source), {2ULL << 30U, 1ULL << 45U});
    ASSERT_TRUE(plan) << test_support::Failed(plan, &Error::ToString).value_or("");
    const auto& stage = plan->spec().stages.front();
    EXPECT_EQ(stage.layers.size(), layers);
    EXPECT_EQ(stage.context, gemma3 ? 131072U : 8192U);
    EXPECT_EQ(stage.stream.width, width);
    EXPECT_EQ(plan->canonical().tensors.size(), gemma3 ? 808U : 508U);
    const auto& attention = stage.layers.front().components.front();
    EXPECT_DOUBLE_EQ(std::get<double>(attention.Find("scale")->value),
                     1.0 / std::sqrt(gemma3 ? 168.0 : 144.0));
    EXPECT_DOUBLE_EQ(std::get<double>(attention.Find("eps")->value), 1e-6);
    if (gemma3) {
      const auto& global = stage.layers[5].components.front();
      EXPECT_EQ(std::get<double>(global.Find("rope_base")->value), 1000000.0);
      EXPECT_EQ(std::get<double>(global.Find("rope_scale")->value), 0.125);
    }
  }
}

struct GemmaCase {
  std::string_view architecture;
  std::string_view gguf;
  std::string_view artifact;  // the store's v1-ids.json name
  std::size_t tensors;
};

class ImportGemmaTest : public testing::TestWithParam<GemmaCase> {};

TEST_P(ImportGemmaTest, SourceGgufGivesTheV1ArtifactsSpec) {
  const GemmaCase& c = GetParam();
  const std::filesystem::path gguf = Models() / c.gguf;
  LLMP_SKIP_UNLESS_STAGED(gguf);
  const auto id = test_support::V1IdNamed(c.artifact);
  if (!id) {
    GTEST_FAIL() << "no published v1 " << c.artifact << " in " << test_support::V1Store();
  }
  LLMP_SKIP_UNLESS_PUBLISHED(c.artifact);
  const std::filesystem::path path = std::filesystem::path(test_support::V1Store()) / *id;
  auto checkpoint = ReadCheckpoint(gguf);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->container, "gguf");
  EXPECT_EQ(checkpoint->architecture, c.architecture);
  EXPECT_EQ(checkpoint->tensors.size(), c.tensors);
  ASSERT_EQ(checkpoint->files.size(), 1U);
  ExpectWellFormed(*checkpoint);

  auto artifact = artifact::Artifact::Open(path, {.expected_id = {}});
  ASSERT_TRUE(artifact.has_value()) << artifact.error().ToString();
  // The artifact was imported from this file.
  ASSERT_EQ(artifact->sources().size(), 1U);
  EXPECT_EQ(artifact->sources()[0].name, gguf.filename().string());
  EXPECT_EQ(artifact->sources()[0].bytes.value(), checkpoint->files[0].bytes);

  // Tensor for tensor, the v1 artifact's formats.
  const auto v1 = spec::SourceOf(*artifact);
  ASSERT_TRUE(v1.has_value()) << v1.error();
  const spec::Source source = SourceOf(*checkpoint);
  EXPECT_EQ(source.container, v1->container);
  ASSERT_EQ(source.tensors.size(), v1->tensors.size());
  std::map<std::string, const spec::SourceTensor*> by_name;
  for (const spec::SourceTensor& t : source.tensors) {
    by_name.emplace(t.name, &t);
  }
  for (const spec::SourceTensor& t : v1->tensors) {
    const auto found = by_name.find(t.name);
    ASSERT_NE(found, by_name.end()) << t.name;
    EXPECT_EQ(found->second->format, t.format) << t.name;
    EXPECT_EQ(found->second->part, t.part) << t.name;
    EXPECT_EQ(found->second->experts, t.experts) << t.name;
  }

  // The spec from the checkpoint's own metadata is the one the v1 artifact
  // stores.
  const spec::Mapping* mapping = spec::FindMapping(checkpoint->architecture);
  ASSERT_NE(mapping, nullptr);
  const auto stored = spec::StoredSpec(*artifact);
  ASSERT_TRUE(stored.has_value()) << stored.error();
  const auto from_gguf = spec::Synthesize(*mapping, source, ValuesOf(*checkpoint));
  ASSERT_TRUE(from_gguf.has_value()) << from_gguf.error();
  EXPECT_EQ(*from_gguf, *stored);
  EXPECT_EQ(spec::ToJson(*from_gguf), spec::ToJson(*stored));
  RecordProperty("metadata_keys", static_cast<int>(checkpoint->metadata.size()));
  const auto bound = NormalizationBound(*checkpoint);
  ASSERT_TRUE(bound) << test_support::Failed(bound, &Error::ToString).value_or("");
  auto normalized = Normalize(std::move(*checkpoint), {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(normalized) << test_support::Failed(normalized, &Error::ToString).value_or("");
  EXPECT_EQ(normalized->spec(), *stored);
  EXPECT_EQ(InventoryDigest(normalized->canonical()), InventoryDigest(*v1));
  ReportNormalized(c.artifact, *normalized);
  ASSERT_EQ(normalized->canonical().tensors.size(), source.tensors.size());
  ASSERT_EQ(normalized->routes().size(), source.tensors.size());
  ASSERT_EQ(normalized->metadata().size(), normalized->source().metadata.size());
  std::uint64_t payload = 0;
  for (std::size_t i = 0; i < source.tensors.size(); ++i) {
    const auto& actual = normalized->canonical().tensors[i];
    EXPECT_EQ(actual.name, source.tensors[i].name);
    EXPECT_EQ(actual.format, source.tensors[i].format);
    EXPECT_EQ(actual.part, source.tensors[i].part);
    const auto& route = normalized->routes()[i];
    EXPECT_EQ(route.source_tensor, i);
    EXPECT_EQ(route.extent, normalized->source().tensors[i].extent);
    payload += route.extent.bytes;
    auto cursor = normalized->CursorFor(i);
    ASSERT_TRUE(cursor);
    const auto copy = cursor->Next(route.extent.bytes);
    ASSERT_TRUE(copy && *copy);
    EXPECT_EQ((**copy).file, route.extent.file);
    EXPECT_EQ((**copy).source_offset, route.extent.offset);
    EXPECT_EQ((**copy).output_offset, 0U);
    EXPECT_EQ((**copy).bytes, route.extent.bytes);
    const auto end = cursor->Next(1);
    EXPECT_TRUE(end && !*end);
  }
  EXPECT_EQ(payload, normalized->cost().payload_bytes);
}

INSTANTIATE_TEST_SUITE_P(
    Gemma, ImportGemmaTest,
    testing::Values(
        GemmaCase{.architecture = "gemma2",
                  .gguf = "models/bartowski/gemma-2-2b-it-GGUF@855f67ca/gemma-2-2b-it-Q8_0.gguf",
                  .artifact = "gemma2",
                  .tensors = 288},
        GemmaCase{.architecture = "gemma3",
                  .gguf = "models/ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d0/"
                          "gemma-3-4b-it-qat-Q4_0.gguf",
                  .artifact = "gemma3",
                  .tensors = 444}),
    [](const testing::TestParamInfo<GemmaCase>& info) {
      return std::string(info.param.architecture);
    });

INSTANTIATE_TEST_SUITE_P(Qwen2, ImportGemmaTest,
                         testing::Values(GemmaCase{
                             .architecture = "qwen2",
                             .gguf = "models/Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db/"
                                     "qwen2.5-0.5b-instruct-fp16.gguf",
                             .artifact = "qwen2-fp16",
                             .tensors = 291}),
                         [](const testing::TestParamInfo<GemmaCase>& info) {
                           return std::string(info.param.architecture);
                         });

struct GgufCase {
  std::string_view name;
  std::string_view path;  // the file, or a split's first file
  std::size_t files;
};

class ImportGgufTest : public testing::TestWithParam<GgufCase> {};

TEST_P(ImportGgufTest, ReadsWhole) {
  const GgufCase& c = GetParam();
  const std::filesystem::path path = Models() / c.path;
  LLMP_SKIP_UNLESS_STAGED(path);
  const auto checkpoint = ReadGguf(path);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->files.size(), c.files);
  EXPECT_FALSE(checkpoint->architecture.empty());
  EXPECT_FALSE(checkpoint->tensors.empty());
  ExpectWellFormed(*checkpoint);
  if (c.files > 1) {
    const MetaValue* count = checkpoint->FindValue("split.tensors.count");
    ASSERT_NE(count, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(*count),
              static_cast<std::int64_t>(checkpoint->tensors.size()));
  }
  std::size_t experts = 0;
  for (const Tensor& t : checkpoint->tensors) {
    experts += t.experts ? 1 : 0;
  }
  RecordProperty("architecture", checkpoint->architecture);
  RecordProperty("tensors", static_cast<int>(checkpoint->tensors.size()));
  RecordProperty("expert_arrays", static_cast<int>(experts));
  RecordProperty("metadata_keys", static_cast<int>(checkpoint->metadata.size()));
}

INSTANTIATE_TEST_SUITE_P(
    Models, ImportGgufTest,
    testing::Values(
        GgufCase{.name = "deepseek_v4_ud_q2",
                 .path = "models/unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93/UD-Q2_K_XL/"
                         "DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf",
                 .files = 3},
        GgufCase{.name = "deepseek_v4_antirez",
                 .path = "models/antirez/deepseek-v4-gguf@f71f23d5/"
                         "DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-"
                         "0731.gguf",
                 .files = 1},
        GgufCase{.name = "dspark_q8",
                 .path = "models/unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93/"
                         "dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf",
                 .files = 1},
        GgufCase{.name = "qwen38_ud_iq3",
                 .path = "reference-models/Q/UD-IQ3_XXS/"
                         "Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf",
                 .files = 3},
        GgufCase{.name = "gemma4_26b",
                 .path = "reference-models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
                 .files = 1},
        GgufCase{.name = "gemma4_31b",
                 .path = "reference-models/gemma-4-31B-it-UD-Q4_K_XL.gguf",
                 .files = 1},
        GgufCase{.name = "gemma4_26b_mtp",
                 .path = "reference-models/mtp-gemma-4-26B-A4B-it.gguf",
                 .files = 1}),
    [](const testing::TestParamInfo<GgufCase>& info) { return std::string(info.param.name); });

struct V1Case {
  std::string_view name;
  std::string_view artifact;  // the store's v1-ids.json name
  std::string_view gguf;      // its source, or the first of its splits
};

class ImportV1FormatsTest : public testing::TestWithParam<V1Case> {};

// Every tensor of a v1 artifact imported from GGUF has the format the
// reader gives the source's tensor of that name (expert arrays as the
// GGUF's three-dimensional expert tensors), but those its import folded or
// relaid out, which it records by name.
TEST_P(ImportV1FormatsTest, SourceFormatsAreTheArtifacts) {
  const V1Case& c = GetParam();
  const std::filesystem::path gguf = Models() / c.gguf;
  LLMP_SKIP_UNLESS_STAGED(gguf);
  const auto id = test_support::V1IdNamed(c.artifact);
  if (!id) {
    GTEST_FAIL() << "no published v1 " << c.artifact << " in " << test_support::V1Store();
  }
  LLMP_SKIP_UNLESS_PUBLISHED(c.artifact);
  const std::filesystem::path path = std::filesystem::path(test_support::V1Store()) / *id;
  const auto checkpoint = ReadGguf(gguf);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
  auto artifact = artifact::Artifact::Open(path, {.expected_id = {}});
  ASSERT_TRUE(artifact.has_value()) << artifact.error().ToString();
  ASSERT_EQ(artifact->sources().size(), checkpoint->files.size());
  for (std::size_t i = 0; i < checkpoint->files.size(); ++i) {
    EXPECT_EQ(artifact->sources()[i].name, checkpoint->files[i].name);
    EXPECT_EQ(artifact->sources()[i].bytes.value(), checkpoint->files[i].bytes);
  }
  EXPECT_EQ(artifact->model().architecture, checkpoint->architecture);
  const auto v1 = spec::SourceOf(*artifact);
  ASSERT_TRUE(v1.has_value()) << v1.error();
  std::set<std::string> transformed;
  for (const artifact::AppliedFold& f : artifact->folds()) {
    transformed.insert(f.tensors.begin(), f.tensors.end());
  }
  for (const artifact::Relayout& r : artifact->relayouts()) {
    transformed.insert(r.tensors.begin(), r.tensors.end());
  }
  std::map<std::string, const Tensor*> by_name;
  for (const Tensor& t : checkpoint->tensors) {
    by_name.emplace(t.name, &t);
  }
  std::size_t compared = 0;
  for (const spec::SourceTensor& t : v1->tensors) {
    const auto found = by_name.find(t.name);
    ASSERT_NE(found, by_name.end()) << t.name;
    EXPECT_EQ(found->second->experts, t.experts) << t.name;
    if (transformed.contains(t.name)) {
      continue;
    }
    EXPECT_EQ(found->second->format, t.format) << t.name;
    ++compared;
  }
  if (const auto* table = FindImportMapping(checkpoint->container, checkpoint->architecture)) {
    const auto bound = NormalizationBound(*checkpoint);
    ASSERT_TRUE(bound) << test_support::Failed(bound, &Error::ToString).value_or("");
    std::optional<NormalizationTarget> target;
    if (table->role == spec::StageRole::kDrafter) {
      const std::string_view target_name = c.artifact == "gemma26-assistant"   ? "gemma26"
                                           : c.artifact == "gemma31-assistant" ? "gemma31"
                                                                               : "deepseek";
      const auto target_id = test_support::V1IdNamed(target_name);
      ASSERT_TRUE(target_id) << target_name;
      LLMP_SKIP_UNLESS_PUBLISHED(target_name);
      auto opened_target =
          artifact::Artifact::Open(std::filesystem::path(test_support::V1Store()) / *target_id);
      ASSERT_TRUE(opened_target);
      auto target_model = spec::StoredSpec(*opened_target);
      auto target_source = spec::SourceOf(*opened_target);
      ASSERT_TRUE(target_model);
      ASSERT_TRUE(target_source);
      const auto* mapping =
          spec::FindMapping(target_source->architecture, target_source->container);
      target.emplace(
          NormalizationTarget{mapping, std::move(*target_model), std::move(*target_source)});
    }
    auto normalized = Normalize(*checkpoint, {bound->metadata_bytes, bound->work_units},
                                target ? &*target : nullptr);
    ASSERT_TRUE(normalized) << test_support::Failed(normalized, &Error::ToString).value_or("");
    if (table->role == spec::StageRole::kTarget) {
      const auto expected = spec::StoredSpec(*artifact);
      ASSERT_TRUE(expected) << test_support::Failed(expected).value_or("");
      EXPECT_EQ(normalized->spec(), *expected);
    } else {
      ASSERT_EQ(normalized->spec().stages.size(), 2U);
      EXPECT_EQ(normalized->spec().stages[1].role, spec::StageRole::kDrafter);
    }
    ReportNormalized(c.name, *normalized);
    EXPECT_EQ(InventoryDigest(normalized->canonical()), InventoryDigest(*v1));
    RecordProperty("normalized_spec_digest", base::ToHex(normalized->spec().Digest()));
    RecordProperty("normalized_inventory_digest", InventoryDigest(normalized->canonical()));
    ASSERT_EQ(normalized->routes().size(), checkpoint->tensors.size());
    std::uint64_t payload = 0;
    for (std::size_t i = 0; i < checkpoint->tensors.size(); ++i) {
      const auto& source = checkpoint->tensors[i];
      const auto& canonical = normalized->canonical().tensors[i];
      EXPECT_EQ(canonical.name, source.name);
      EXPECT_EQ(canonical.format, source.format);
      EXPECT_EQ(canonical.experts, source.experts);
      EXPECT_EQ(normalized->routes()[i].extent, source.extent);
      EXPECT_EQ(normalized->routes()[i].source_tensor, i);
      payload += source.extent.bytes;
    }
    EXPECT_EQ(normalized->cost().payload_bytes, payload);
  }
  RecordProperty("v1_tensors", static_cast<int>(v1->tensors.size()));
  RecordProperty("v1_tensors_compared", static_cast<int>(compared));
  RecordProperty("source_tensors", static_cast<int>(checkpoint->tensors.size()));
}

INSTANTIATE_TEST_SUITE_P(
    M3, ImportV1FormatsTest,
    testing::Values(V1Case{.name = "gemma4_26b",
                           .artifact = "gemma26",
                           .gguf = "reference-models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"},
                    V1Case{.name = "gemma4_31b",
                           .artifact = "gemma31",
                           .gguf = "reference-models/gemma-4-31B-it-UD-Q4_K_XL.gguf"},
                    V1Case{.name = "gemma4_26b_assistant",
                           .artifact = "gemma26-assistant",
                           .gguf = "reference-models/mtp-gemma-4-26B-A4B-it.gguf"},
                    V1Case{.name = "gemma4_31b_assistant",
                           .artifact = "gemma31-assistant",
                           .gguf = "reference-models/mtp-gemma-4-31B-it.gguf"},
                    V1Case{.name = "deepseek_v4_ud_q2",
                           .artifact = "deepseek",
                           .gguf = "models/unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93/UD-Q2_K_XL/"
                                   "DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf"},
                    V1Case{.name = "dspark_q8",
                           .artifact = "dspark",
                           .gguf = "models/unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93/"
                                   "dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf"},
                    V1Case{.name = "qwen38_ud_iq3",
                           .artifact = "qwen38-gguf",
                           .gguf = "reference-models/Q/UD-IQ3_XXS/"
                                   "Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf"}),
    [](const testing::TestParamInfo<V1Case>& info) { return std::string(info.param.name); });

constexpr std::string_view kQwen38 = "models/Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6";
constexpr std::string_view kMlx = "models/TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80";

class ImportSafetensorsModelsTest : public testing::Test {};

TEST_F(ImportSafetensorsModelsTest, Qwen38ModelOptPairsEveryWeight) {
  const std::filesystem::path path = Models() / kQwen38;
  LLMP_SKIP_UNLESS_STAGED(path);
  const auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->container, "safetensors");
  EXPECT_EQ(checkpoint->architecture, "qwen3_8_flash_next");
  EXPECT_EQ(checkpoint->quantization, "modelopt MIXED_PRECISION");
  ExpectWellFormed(*checkpoint);
  // The shards the index names (34 and the input scales'), then
  // config.json, hf_quant_config.json, the index, four kept tokenizer documents and
  // the image and video preprocessor configurations.
  EXPECT_EQ(checkpoint->files.size(), 35U + 3U + 4U + 2U);
  std::map<std::pair<format::Encoding, format::PartRole>, std::size_t> parts;
  std::size_t tensor_scaled = 0;
  for (const Tensor& t : checkpoint->tensors) {
    ++parts[{t.format.encoding, t.part}];
    tensor_scaled += t.part == format::PartRole::kCodes && t.format.params.tensor_scale ? 1 : 0;
  }
  using E = format::Encoding;
  using P = format::PartRole;
  // The checkpoint's U8 weights with E4M3 scales (the routed experts, MTP
  // and vision fc2 under the config; the n-gram table's 128 shards by
  // their dtypes), and its E4M3 weights with E8M0 scales.
  EXPECT_EQ((parts[{E::kNvfp4, P::kCodes}]), 75419U);
  EXPECT_EQ((parts[{E::kNvfp4, P::kBlockScales}]), 75419U);
  // Each its own tensor scale but the n-gram shards, which share their
  // table's.
  EXPECT_EQ((parts[{E::kNvfp4, P::kTensorScale}]), 75292U);
  EXPECT_EQ(tensor_scaled, 75419U);
  EXPECT_EQ((parts[{E::kMxfp8, P::kCodes}]), 467U);
  EXPECT_EQ((parts[{E::kMxfp8, P::kBlockScales}]), 467U);
  const Tensor* ngram = checkpoint->FindTensor(
      "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight");
  ASSERT_NE(ngram, nullptr);
  EXPECT_EQ(ngram->format.encoding, E::kNvfp4);
  EXPECT_EQ(ngram->format.layout, format::Layout::kSplit);
  EXPECT_EQ(ngram->format.shape.ne[0], 160U);
  EXPECT_TRUE(ngram->format.params.tensor_scale);
  const Tensor* table_scale = checkpoint->FindTensor(
      "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2");
  ASSERT_NE(table_scale, nullptr);
  EXPECT_EQ(table_scale->part, P::kTensorScale);
  EXPECT_EQ(table_scale->format, ngram->format);
  const MetaValue* layers = checkpoint->FindValue("text_config.num_hidden_layers");
  ASSERT_NE(layers, nullptr);
  EXPECT_TRUE(std::holds_alternative<std::int64_t>(*layers));
  RecordProperty("tensors", static_cast<int>(checkpoint->tensors.size()));
  RecordProperty("metadata_keys", static_cast<int>(checkpoint->metadata.size()));
}

TEST_F(ImportSafetensorsModelsTest, ReadsQwenImagesTextEncoder) {
  const std::filesystem::path path = Models() / "models/Qwen/Qwen-Image-2.1@790c9263/text_encoder";
  LLMP_SKIP_UNLESS_STAGED(path);
  const auto checkpoint = ReadSafetensors(path);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->architecture, "qwen3_vl");
  EXPECT_TRUE(checkpoint->quantization.empty());
  ExpectWellFormed(*checkpoint);
  RecordProperty("tensors", static_cast<int>(checkpoint->tensors.size()));
}

TEST_F(ImportSafetensorsModelsTest, LeavesOtherReadersCheckpointsToThem) {
  // A diffusers component alone reads by its _class_name; an MLX
  // checkpoint (its shards in MLX's format) is the MLX reader's, which
  // the safetensors reader hands it to.
  const std::filesystem::path transformer =
      Models() / "models/Qwen/Qwen-Image-2.1@790c9263/transformer";
  if (Exists(transformer)) {
    const auto c = ReadSafetensors(transformer);
    ASSERT_TRUE(c.has_value()) << c.error().ToString();
    EXPECT_EQ(c->architecture, "QwenImage21Transformer2DModel");
  }
  const std::filesystem::path mlx = Models() / kMlx;
  if (Exists(mlx)) {
    const auto c = ReadSafetensors(mlx);
    ASSERT_TRUE(c.has_value()) << c.error().ToString();
    EXPECT_EQ(c->container, "mlx");
    EXPECT_EQ(c->quantization, "mlx affine");
  }
  if (!Exists(transformer) && !Exists(mlx)) {
    GTEST_SKIP() << test_support::StageMessage(transformer) << "\n or "
                 << test_support::StageMessage(mlx);
  }
}

// ---------------------------------------------------------------- byte checks

// An artifact resource's bytes and a checkpoint tensor's are equal, read in
// chunks (never the bytes themselves in a failure). Each chunk read is
// dropped from the page cache after it is compared: on the GB10 the cache
// shares the GPU's memory, and tens of GB of it would starve the GPU
// tests ctest runs beside this one (their startup guards count free
// device memory).
testing::AssertionResult SameResourceBytes(const std::filesystem::path& root,
                                           const artifact::Artifact& a, std::uint32_t resource,
                                           const Checkpoint& c, const Tensor& t) {
  const auto p = a.ResourcePlacement(resource);
  if (!p) {
    return testing::AssertionFailure() << "no placement";
  }
  if (p->bytes.value() != t.extent.bytes) {
    return testing::AssertionFailure() << "sizes " << p->bytes.value() << " and " << t.extent.bytes;
  }
  const artifact::Group& g = a.groups()[p->group];
  const artifact::Shard& shard = a.shards()[g.shard];
  const artifact::FileDescriptor stored(::open((root / shard.path).c_str(), O_RDONLY | O_CLOEXEC));
  if (!stored.valid()) {
    return testing::AssertionFailure() << "cannot open an artifact shard";
  }
  const std::uint64_t base = shard.data_offset.value() + g.offset.value() + p->offset.value();
  // The source file, for dropping what was read from the page cache.
  const artifact::FileDescriptor source(
      ::open(c.files.at(t.extent.file).path.c_str(), O_RDONLY | O_CLOEXEC));
  constexpr std::uint64_t kChunk = std::uint64_t{64} << 20U;
  std::vector<std::byte> want;
  std::vector<std::byte> got;
  for (std::uint64_t at = 0; at < t.extent.bytes; at += kChunk) {
    const std::uint64_t n = std::min(kChunk, t.extent.bytes - at);
    want.resize(n);
    got.resize(n);
    if (::pread(stored.get(), want.data(), n, static_cast<off_t>(base + at)) !=
        static_cast<ssize_t>(n)) {
      return testing::AssertionFailure() << "short artifact read";
    }
    if (auto ok = c.Read(t.extent, at, got); !ok) {
      return testing::AssertionFailure() << ok.error().ToString();
    }
    ::posix_fadvise(stored.get(), static_cast<off_t>(base + at), static_cast<off_t>(n),
                    POSIX_FADV_DONTNEED);
    ::posix_fadvise(source.get(), static_cast<off_t>(t.extent.offset + at), static_cast<off_t>(n),
                    POSIX_FADV_DONTNEED);
    const auto [x, y] = std::ranges::mismatch(want, got);
    if (x != want.end()) {
      return testing::AssertionFailure()
             << "first difference at byte " << (at + static_cast<std::uint64_t>(x - want.begin()));
    }
  }
  return testing::AssertionSuccess();
}

// Every resource of an artifact is the checkpoint tensor of each of its
// roles, byte for byte; returns the bytes compared.
std::uint64_t ExpectResourcesAreTheCheckpoints(const std::filesystem::path& root,
                                               const artifact::Artifact& a, const Checkpoint& c) {
  std::uint64_t bytes = 0;
  for (std::uint32_t r = 0; r < a.resources().size(); ++r) {
    for (const std::string& role : a.resources()[r].roles) {
      const Tensor* t = c.FindTensor(role);
      EXPECT_NE(t, nullptr) << role;
      if (t != nullptr) {
        EXPECT_TRUE(SameResourceBytes(root, a, r, c, *t)) << role;
        bytes += t->extent.bytes;
      }
    }
  }
  return bytes;
}

// A widened resource (an f32_read norm scale): the artifact's F32 values are
// the source's BF16, F16 or F32 values exactly (small: read whole).
testing::AssertionResult SameWidenedBytes(const std::filesystem::path& root,
                                          const artifact::Artifact& a, std::uint32_t resource,
                                          const Checkpoint& c, const Tensor& t) {
  const auto p = a.ResourcePlacement(resource);
  if (!p) return testing::AssertionFailure() << "no placement";
  const auto encoding = t.format.encoding;
  const std::uint64_t width = encoding == format::Encoding::kF32 ? 4 : 2;
  if ((encoding != format::Encoding::kF32 && encoding != format::Encoding::kBF16 &&
       encoding != format::Encoding::kF16) ||
      t.extent.bytes % width != 0 || p->bytes.value() != t.extent.bytes / width * 4 ||
      p->bytes.value() > (std::uint64_t{4} << 20U))
    return testing::AssertionFailure()
           << "widened sizes " << p->bytes.value() << " and " << t.extent.bytes;
  const artifact::Group& g = a.groups()[p->group];
  const artifact::Shard& shard = a.shards()[g.shard];
  const artifact::FileDescriptor stored(::open((root / shard.path).c_str(), O_RDONLY | O_CLOEXEC));
  if (!stored.valid()) return testing::AssertionFailure() << "cannot open an artifact shard";
  const std::uint64_t base = shard.data_offset.value() + g.offset.value() + p->offset.value();
  std::vector<std::byte> want(p->bytes.value());
  std::vector<std::byte> got(t.extent.bytes);
  if (::pread(stored.get(), want.data(), want.size(), static_cast<off_t>(base)) !=
      static_cast<ssize_t>(want.size()))
    return testing::AssertionFailure() << "short artifact read";
  if (auto ok = c.Read(t.extent, 0, got); !ok)
    return testing::AssertionFailure() << ok.error().ToString();
  for (std::uint64_t e = 0; e < want.size() / 4; ++e) {
    float source = 0.0F;
    if (encoding == format::Encoding::kF32) {
      std::memcpy(&source, got.data() + e * 4, 4);
    } else {
      std::uint16_t h = 0;
      std::memcpy(&h, got.data() + e * 2, 2);
      source = encoding == format::Encoding::kBF16 ? std::bit_cast<float>(std::uint32_t{h} << 16U)
                                                   : static_cast<float>(std::bit_cast<_Float16>(h));
    }
    std::uint32_t stored_bits = 0;
    std::memcpy(&stored_bits, want.data() + e * 4, 4);
    if (stored_bits != std::bit_cast<std::uint32_t>(source))
      return testing::AssertionFailure() << "widened value " << e << " differs";
  }
  return testing::AssertionSuccess();
}

// ---------------------------------------------------------------- diffusers

// Qwen-Image-2.1's pipeline as the diffusers reader gives it against the
// published v1 composition of the same directory: the same components and
// architectures, the kept files the composition keeps, and in each
// component every tensor the v1 artifact holds, in its format and with its
// bytes (all ~33 GB compared).
TEST(ImportPipelineModelsTest, QwenImageComponentsAreTheV1Imports) {
  const std::filesystem::path path = Models() / "models/Qwen/Qwen-Image-2.1@790c9263";
  const std::filesystem::path store = test_support::V1Store();
  const auto id = test_support::V1IdNamed("qwen-image");
  ASSERT_TRUE(id.has_value());
  const std::filesystem::path composition = store / *id;
  LLMP_SKIP_UNLESS_STAGED(path);
  LLMP_SKIP_UNLESS_PUBLISHED("qwen-image", "qwen-image-text-encoder", "qwen-image-transformer",
                             "qwen-image-vae");
  if (!Exists(composition)) GTEST_FAIL() << "no published qwen-image composition " << composition;
  const auto c = ReadCheckpoint(path);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->container, "diffusers");
  EXPECT_TRUE(c->tensors.empty());
  const auto plan = PlanImagePipeline(*c);
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  const auto v1 = artifact::OpenComposition(composition);
  ASSERT_TRUE(v1.has_value()) << v1.error().ToString();
  EXPECT_EQ(c->architecture, v1->architecture());
  // The kept files: model_index.json, the scheduler's and the processor's,
  // by name and size.
  std::map<std::string, std::uint64_t> kept;
  for (const SourceFile& f : c->files) {
    kept.emplace(std::filesystem::path(f.name).filename().string(), f.bytes);
  }
  std::map<std::string, std::uint64_t> v1_kept;
  for (const artifact::Source& s : v1->sources()) {
    v1_kept.emplace(std::filesystem::path(s.name).filename().string(), s.bytes.value());
  }
  EXPECT_EQ(kept, v1_kept);
  ASSERT_EQ(c->components.size(), v1->components().size());
  ASSERT_EQ(plan->components.size(), c->components.size());
  std::uint64_t compared = 0;
  for (std::size_t i = 0; i < c->components.size(); ++i) {
    const Checkpoint& component = c->components[i];
    const ComponentPlan& cp = plan->components[i];
    const artifact::CompositionComponent& want = v1->components()[i];
    SCOPED_TRACE(component.role);
    EXPECT_EQ(component.role, want.role);
    EXPECT_EQ(component.architecture, want.architecture);
    ExpectWellFormed(component);
    const std::filesystem::path root = store / want.artifact;
    auto a = artifact::Artifact::Open(root, {.expected_id = {}});
    ASSERT_TRUE(a.has_value()) << a.error().ToString();
    // Every shard the reader opened is a source the v1 artifact recorded,
    // and every file both have is of one size.
    for (const SourceFile& f : component.files) {
      const auto s = std::ranges::find(a->sources(), f.name, &artifact::Source::name);
      if (s != a->sources().end()) {
        EXPECT_EQ(f.bytes, s->bytes.value()) << f.name;
      } else {
        EXPECT_FALSE(f.name.ends_with(".safetensors")) << f.name;
      }
    }
    const auto stored = spec::StoredSpec(*a);
    ASSERT_TRUE(stored.has_value()) << stored.error();
    EXPECT_EQ(cp.spec, *stored);
    const auto source = spec::SourceOf(*a);
    ASSERT_TRUE(source.has_value()) << source.error();
    EXPECT_EQ(source->tensors.size(), cp.canonical.tensors.size());
    // Each canonical tensor's raw source and route: a plain copy keeps the
    // source's format and bytes; a fold route (an f32_read norm scale,
    // RE-088) holds the planned F32 tensor, the source's values widened.
    std::map<std::string_view, std::size_t> by_canonical;
    for (std::size_t j = 0; j < cp.canonical.tensors.size(); ++j)
      by_canonical.emplace(cp.canonical.tensors[j].name, j);
    const auto raw = [&](std::size_t j) -> const Tensor& {
      return cp.checkpoint.tensors[cp.routes[j].source_tensor];
    };
    std::size_t widened = 0;
    for (const spec::SourceTensor& t : source->tensors) {
      const auto found = by_canonical.find(t.name);
      ASSERT_NE(found, by_canonical.end()) << t.name;
      const std::size_t j = found->second;
      if (cp.routes[j].fold.has_value()) {
        EXPECT_EQ(cp.canonical.tensors[j].format, t.format) << t.name;
        EXPECT_EQ(t.format.encoding, format::Encoding::kF32) << t.name;
        EXPECT_EQ(t.format.shape.ne, raw(j).format.shape.ne) << t.name;
        ++widened;
      } else {
        EXPECT_EQ(raw(j).format, t.format) << t.name;
      }
      EXPECT_EQ(raw(j).part, t.part) << t.name;
    }
    RecordProperty(std::format("component_{}_widened", i), std::to_string(widened));
    for (std::uint32_t r = 0; r < a->resources().size(); ++r) {
      for (const std::string& role : a->resources()[r].roles) {
        const auto found = by_canonical.find(role);
        EXPECT_NE(found, by_canonical.end()) << role;
        if (found == by_canonical.end()) continue;
        const Tensor& t = raw(found->second);
        if (cp.routes[found->second].fold.has_value()) {
          EXPECT_TRUE(SameWidenedBytes(root, *a, r, cp.checkpoint, t)) << role;
        } else {
          EXPECT_TRUE(SameResourceBytes(root, *a, r, cp.checkpoint, t)) << role;
        }
        compared += t.extent.bytes;
      }
    }
  }
  RecordProperty("bytes_compared", std::to_string(compared));
}

// ---------------------------------------------------------------- EXL3

struct Exl3Case {
  std::string_view name;
  std::string_view source;
  std::string_view artifact;  // the store's v1-ids.json name
};

class ImportExl3ModelsTest : public testing::TestWithParam<Exl3Case> {};

// The Qwen2.5 EXL3 fixtures' source checkpoints as the EXL3 reader gives
// them against their published v1 imports: every resource the checkpoint
// tensor of its name, in the format and part v1 records (every linear (169)
// a trellis of four parts), and with its bytes.
TEST_P(ImportExl3ModelsTest, FixturesAreTheirV1Imports) {
  const Exl3Case& e = GetParam();
  const std::filesystem::path path = Models() / e.source;
  LLMP_SKIP_UNLESS_STAGED(path);
  const auto id = test_support::V1IdNamed(e.artifact);
  if (!id) {
    GTEST_FAIL() << "no published v1 " << e.artifact << " in " << test_support::V1Store();
  }
  LLMP_SKIP_UNLESS_PUBLISHED(e.artifact);
  const std::filesystem::path root = std::filesystem::path(test_support::V1Store()) / *id;
  const auto c = ReadCheckpoint(path);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->container, "exl3");
  EXPECT_EQ(c->architecture, "qwen2");
  ExpectWellFormed(*c);
  auto a = artifact::Artifact::Open(root, {.expected_id = {}});
  ASSERT_TRUE(a.has_value()) << a.error().ToString();
  for (const SourceFile& f : c->files) {
    const auto s = std::ranges::find(a->sources(), f.name, &artifact::Source::name);
    if (s == a->sources().end()) {
      // Old v1 imports predate preservation of optional tokenizer documents.
      constexpr std::array<std::string_view, 14> documents{"tokenizer.json",
                                                           "tokenizer_config.json",
                                                           "special_tokens_map.json",
                                                           "generation_config.json",
                                                           "chat_template.jinja",
                                                           "chat_template.json",
                                                           "tokenizer.model",
                                                           "README.md",
                                                           "added_tokens.json",
                                                           "preprocessor_config.json",
                                                           "processor_config.json",
                                                           "image_processor_config.json",
                                                           "video_preprocessor_config.json",
                                                           "feature_extractor_config.json"};
      EXPECT_TRUE(std::ranges::contains(documents, f.name)) << f.name;
      EXPECT_EQ(f.parsed.bytes, f.bytes) << f.name;
      continue;
    }
    EXPECT_EQ(s->bytes.value(), f.bytes) << f.name;
  }
  std::size_t trellises = 0;
  for (const artifact::Resource& r : a->resources()) {
    const Tensor* t = c->FindTensor(r.name);
    ASSERT_NE(t, nullptr) << r.name;
    ASSERT_TRUE(r.format.has_value()) << r.name;
    EXPECT_EQ(t->part, r.part) << r.name;
    EXPECT_EQ(t->format, *r.format) << r.name;
    if (r.format->encoding == format::Encoding::kExl3Trellis &&
        r.part == format::PartRole::kCodes) {
      ++trellises;
    }
  }
  EXPECT_EQ(trellises, 169U);
  EXPECT_EQ(a->resources().size(), c->tensors.size());
  const auto bound = NormalizationBound(*c);
  ASSERT_TRUE(bound) << test_support::Failed(bound, &Error::ToString).value_or("");
  auto normalized = Normalize(*c, {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(normalized) << test_support::Failed(normalized, &Error::ToString).value_or("");
  const auto stored = spec::StoredSpec(*a);
  ASSERT_TRUE(stored);
  EXPECT_EQ(normalized->spec(), *stored);
  const auto stored_source = spec::SourceOf(*a);
  ASSERT_TRUE(stored_source);
  EXPECT_EQ(InventoryDigest(normalized->canonical()), InventoryDigest(*stored_source));
  RecordProperty("normalized_spec_digest", base::ToHex(normalized->spec().Digest()));
  RecordProperty("normalized_inventory_digest", InventoryDigest(normalized->canonical()));
  ReportNormalized(e.name, *normalized);
  RecordProperty("bytes_compared", std::to_string(ExpectResourcesAreTheCheckpoints(root, *a, *c)));
}

INSTANTIATE_TEST_SUITE_P(Fixtures, ImportExl3ModelsTest,
                         testing::Values(Exl3Case{.name = "exl3_4_0bpw",
                                                  .source = "exl3-reference-20260922/models/4.0bpw",
                                                  .artifact = "qwen2-exl3-4.0"},
                                         Exl3Case{.name = "exl3_4_5bpw",
                                                  .source = "exl3-reference-20260922/models/4.5bpw",
                                                  .artifact = "qwen2-exl3-4.5"}),
                         [](const testing::TestParamInfo<Exl3Case>& info) {
                           return std::string(info.param.name);
                         });

// ---------------------------------------------------------------- MLX

// Every MLX module with scales is paired: codes, scales and biases in
// one affine format (4 bits, group 32, BF16 scales), the switch_mlp ones
// as expert arrays.
TEST(ImportMlxModelsTest, Qwen38MlxPairsEveryWeight) {
  const std::filesystem::path path = Models() / kMlx;
  LLMP_SKIP_UNLESS_STAGED(path);
  const auto c = ReadCheckpoint(path);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->container, "mlx");
  EXPECT_EQ(c->architecture, "qwen4_exp");
  EXPECT_EQ(c->quantization, "mlx affine");
  ExpectWellFormed(*c);
  std::size_t scales = 0;
  std::size_t experts = 0;
  std::map<format::PartRole, std::size_t> parts;
  for (const Tensor& t : c->tensors) {
    if (t.name.ends_with(".scales") &&
        c->FindTensor(t.name.substr(0, t.name.size() - 7) + ".weight") != nullptr) {
      ++scales;
    }
    if (t.format.encoding != format::Encoding::kAffine) {
      continue;
    }
    ++parts[t.part];
    experts += t.experts && t.part == format::PartRole::kCodes ? 1 : 0;
    EXPECT_EQ(t.format.params.bits, 4) << t.name;
    EXPECT_EQ(t.format.params.group, 32U) << t.name;
    EXPECT_EQ(t.format.params.scale, format::AffineScale::kBF16) << t.name;
  }
  EXPECT_EQ(parts[format::PartRole::kCodes], scales);
  EXPECT_EQ(parts[format::PartRole::kBlockScales], scales);
  EXPECT_EQ(parts[format::PartRole::kBiases], scales);
  // gate, up and down of each of 48 layers and the MTP layer.
  EXPECT_EQ(experts, 49U * 3U);
  const Tensor* down =
      c->FindTensor("language_model.model.layers.1.mlp.switch_mlp.down_proj.weight");
  ASSERT_NE(down, nullptr);
  EXPECT_EQ(down->format.shape, (format::Shape{.ne = {640, 2560, 512, 1}, .rank = 3}));
  RecordProperty("tensors", static_cast<int>(c->tensors.size()));
  RecordProperty("quantized", static_cast<int>(scales));
}

// Rows [first, first + count) of matrix `matrix` of the logical tensor
// whose parts are `names`, decoded by the reference from just those rows'
// bytes.
std::vector<float> DecodeSlice(const Checkpoint& c, std::initializer_list<std::string> names,
                               std::uint64_t matrix, std::uint64_t first, std::uint64_t count) {
  const Tensor* any = c.FindTensor(*names.begin());
  EXPECT_NE(any, nullptr) << *names.begin();
  if (any == nullptr) {
    return {};
  }
  const format::TensorFormat whole = any->format;
  format::TensorFormat slice = whole;
  slice.shape.ne[1] = count;
  slice.shape.ne[2] = 1;
  slice.shape.ne[3] = 1;
  slice.shape.rank = 2;
  std::vector<std::vector<std::byte>> bytes;
  std::vector<kernels::reference::PartView> views;
  bytes.reserve(names.size());
  for (const std::string& name : names) {
    const Tensor* t = c.FindTensor(name);
    EXPECT_NE(t, nullptr) << name;
    if (t == nullptr) {
      return {};
    }
    EXPECT_EQ(t->format, whole) << name;
    std::uint64_t offset = matrix * 4;
    std::uint64_t n = 4;
    if (t->part != format::PartRole::kTensorScale) {
      const std::uint64_t row = format::RowBytes(whole, t->part).value();
      offset = (matrix * (t->extent.bytes / format::Matrices(whole))) + (first * row);
      n = count * row;
    }
    bytes.emplace_back(n);
    const auto ok = c.Read(t->extent, offset, bytes.back());
    EXPECT_TRUE(ok.has_value()) << name;
    views.push_back({.role = t->part, .bytes = bytes.back()});
  }
  std::vector<float> out(count * whole.shape.ne[0]);
  const auto ok = kernels::reference::DecodeRows(slice, views, 0, 0, count, out);
  EXPECT_TRUE(ok.has_value()) << *names.begin();
  return out;
}

double RelativeRms(const std::vector<float>& got, const std::vector<float>& want) {
  double diff = 0;
  double norm = 0;
  for (std::size_t i = 0; i < got.size() && i < want.size(); ++i) {
    diff += (static_cast<double>(got[i]) - want[i]) * (static_cast<double>(got[i]) - want[i]);
    norm += static_cast<double>(want[i]) * want[i];
  }
  return norm > 0 ? std::sqrt(diff / norm) : 0.0;
}

// The MLX checkpoint's weights decoded by the reference against the same
// weights of Qwen3.8's native checkpoint (both quantized from one set of
// BF16 weights). Where the native one is BF16 (the head, the token
// table), every MLX value is within one step s of it, plus the BF16
// rounding of the stored scale and bias (15 · |s| · 2^-8 + |b| · 2^-8):
// mx.quantize keeps zero exact (scale = edge / round(edge / scale),
// mlx/backend/cpu/quantized.cpp), which can leave a group's far end up to
// one step short and clamp it there, so its documented s / 2 is s. Where
// the native one is MXFP8 or NVFP4 too, the two agree within 0.15
// relative RMS, both quantizations' noise (MLX's own against BF16 is
// about 0.09 here).
TEST(ImportMlxModelsTest, DecodesLikeTheNativeCheckpoint) {
  const std::filesystem::path mlx_path = Models() / kMlx;
  const std::filesystem::path native_path = Models() / kQwen38;
  LLMP_SKIP_UNLESS_STAGED(mlx_path);
  LLMP_SKIP_UNLESS_STAGED(native_path);
  const auto mlx = ReadCheckpoint(mlx_path);
  ASSERT_TRUE(mlx.has_value()) << mlx.error().ToString();
  const auto native = ReadCheckpoint(native_path);
  ASSERT_TRUE(native.has_value()) << native.error().ToString();
  const std::string m = "language_model.";
  const std::string n = "model.language_model.";
  // BF16 natives: the bound per element.
  struct Dense {
    std::string mlx, native;
    std::uint64_t first, count;
  };
  for (const Dense& d : {Dense{m + "lm_head", "lm_head.weight", 0, 256},
                         Dense{m + "lm_head", "lm_head.weight", 248320 - 64, 64},
                         Dense{m + "model.embed_tokens", n + "embed_tokens.weight", 1000, 256}}) {
    SCOPED_TRACE(d.mlx);
    const std::vector<float> got = DecodeSlice(
        *mlx, {d.mlx + ".weight", d.mlx + ".scales", d.mlx + ".biases"}, 0, d.first, d.count);
    const std::vector<float> want = DecodeSlice(*native, {d.native}, 0, d.first, d.count);
    // The stored scales and biases of these rows.
    const Tensor* s = mlx->FindTensor(d.mlx + ".scales");
    const Tensor* b = mlx->FindTensor(d.mlx + ".biases");
    ASSERT_TRUE(s != nullptr && b != nullptr);
    const std::uint64_t row = format::RowBytes(s->format, format::PartRole::kBlockScales).value();
    std::vector<std::byte> sb(d.count * row);
    std::vector<std::byte> bb(d.count * row);
    ASSERT_TRUE(mlx->Read(s->extent, d.first * row, sb).has_value());
    ASSERT_TRUE(mlx->Read(b->extent, d.first * row, bb).has_value());
    const std::uint64_t k = s->format.shape.ne[0];
    ASSERT_EQ(got.size(), want.size());
    double worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const std::size_t g = (i / k * (k / 32)) + ((i % k) / 32);
      std::uint16_t sv = 0;
      std::uint16_t bv = 0;
      std::memcpy(&sv, sb.data() + (2 * g), 2);
      std::memcpy(&bv, bb.data() + (2 * g), 2);
      const double scale = std::abs(kernels::reference::Bf16ToF32(sv));
      const double bias = std::abs(kernels::reference::Bf16ToF32(bv));
      const double bound = scale + (15 * scale / 256) + (bias / 256) + 1e-12;
      ASSERT_TRUE(std::isfinite(got[i]) && std::isfinite(want[i])) << "non-finite at i=" << i;
      worst = std::max(worst, std::abs(static_cast<double>(got[i]) - want[i]) / bound);
    }
    EXPECT_LE(worst, 1.0);
    RecordProperty(std::format("{}_{}_worst_over_bound", d.mlx, d.first), std::to_string(worst));
    RecordProperty(std::format("{}_{}_relative_rms", d.mlx, d.first),
                   std::to_string(RelativeRms(got, want)));
  }
  // Quantized natives: MXFP8 (the shared expert, a full-attention q_proj)
  // and NVFP4 with a tensor scale (routed expert 7).
  const std::string se = "layers.1.mlp.shared_expert.gate_proj";
  const std::vector<float> se_got = DecodeSlice(
      *mlx,
      {m + "model." + se + ".weight", m + "model." + se + ".scales", m + "model." + se + ".biases"},
      0, 0, 640);
  const std::vector<float> se_want =
      DecodeSlice(*native, {n + se + ".weight", n + se + ".weight_scale"}, 0, 0, 640);
  const std::string q = "layers.3.self_attn.q_proj";
  const std::vector<float> q_got = DecodeSlice(
      *mlx,
      {m + "model." + q + ".weight", m + "model." + q + ".scales", m + "model." + q + ".biases"}, 0,
      0, 512);
  const std::vector<float> q_want =
      DecodeSlice(*native, {n + q + ".weight", n + q + ".weight_scale"}, 0, 0, 512);
  const std::string sw = m + "model.layers.1.mlp.switch_mlp.down_proj";
  const std::string ex = n + "layers.1.mlp.experts.7.down_proj";
  const std::vector<float> ex_got =
      DecodeSlice(*mlx, {sw + ".weight", sw + ".scales", sw + ".biases"}, 7, 0, 256);
  const std::vector<float> ex_want = DecodeSlice(
      *native, {ex + ".weight", ex + ".weight_scale", ex + ".weight_scale_2"}, 0, 0, 256);
  const double se_rms = RelativeRms(se_got, se_want);
  const double q_rms = RelativeRms(q_got, q_want);
  const double ex_rms = RelativeRms(ex_got, ex_want);
  RecordProperty("shared_expert_relative_rms", std::to_string(se_rms));
  RecordProperty("q_proj_relative_rms", std::to_string(q_rms));
  RecordProperty("expert7_relative_rms", std::to_string(ex_rms));
  EXPECT_LT(se_rms, 0.15);
  EXPECT_LT(q_rms, 0.15);
  EXPECT_LT(ex_rms, 0.15);
}

TEST(ImportGgufModelsTest, NormalizesClosedQwen38TargetHeadersWithoutPayloadReads) {
  // An explicitly named LLMP_TEST_QWEN38_GGUF must exist; the standing copy skips unstaged.
  // NOLINTNEXTLINE(concurrency-mt-unsafe): immutable launcher input
  const char* selected = std::getenv("LLMP_TEST_QWEN38_GGUF");
  const auto path =
      selected != nullptr
          ? std::filesystem::path(selected)
          : Models() /
                "reference-models/Q/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf";
  if (selected == nullptr) LLMP_SKIP_UNLESS_STAGED(path);
  ASSERT_TRUE(Exists(path));
  auto source = ReadGguf(path);
  ASSERT_TRUE(source) << test_support::Failed(source, &Error::ToString).value_or("");
  ASSERT_EQ(source->files.size(), 3U);
  EXPECT_EQ(source->files[0].bytes, 10946624U);
  EXPECT_EQ(source->files[1].bytes, 49567921344ULL);
  EXPECT_EQ(source->files[2].bytes, 32382955968ULL);
  constexpr std::array<std::uint64_t, 3> header_bytes{10946618, 29604, 48297};
  constexpr std::array<std::string_view, 3> header_hashes{
      "7c1460a95eb2e95377c32b14deb92cf74fe504d4feb5a62a40d48f78e9e0dcb8",
      "7744187256a32b79476b0c443b912a887160258793dddf86782608874b31de64",
      "77ceba7e90d26ca4e93b4e39b96573e52d69022c32369c0cd0ed441f3eac4c0f"};
  for (std::size_t i = 0; i < source->files.size(); ++i) {
    EXPECT_EQ(source->files[i].parsed.bytes, header_bytes[i]);
    EXPECT_EQ(base::ToHex(source->files[i].parsed.sha256), header_hashes[i]);
  }
  ASSERT_EQ(source->tensors.size(), 1224U);
  const auto fixture = test_support::Qwen38GgufCheckpoint();
  for (const auto& tensor : source->tensors) {
    const auto* expected = fixture.FindTensor(tensor.name);
    ASSERT_NE(expected, nullptr) << tensor.name;
    EXPECT_EQ(tensor.format, expected->format) << tensor.name;
    EXPECT_EQ(tensor.dims, expected->dims) << tensor.name;
    EXPECT_EQ(tensor.experts, expected->experts) << tensor.name;
  }
  auto cost = NormalizationBound(*source);
  ASSERT_TRUE(cost) << test_support::Failed(cost, &Error::ToString).value_or("");
  ASSERT_LT(cost->metadata_bytes, std::uint64_t{512} << 20U);
  auto normalized = Normalize(std::move(*source), {cost->metadata_bytes, cost->work_units});
  ASSERT_TRUE(normalized) << test_support::Failed(normalized, &Error::ToString).value_or("");
  ASSERT_EQ(normalized->routes().size(), 1224U);
  for (std::size_t i = 0; i < normalized->routes().size(); ++i) {
    EXPECT_EQ(normalized->routes()[i].source_tensor, i);
    EXPECT_EQ(normalized->routes()[i].extent, normalized->source().tensors[i].extent);
  }
  std::size_t selected_keys = 0;
  for (const auto& entry : normalized->metadata())
    selected_keys += entry.classification == MetadataClass::kSelected;
  EXPECT_EQ(normalized->spec().stages[0].side.size(), 1U);
  EXPECT_EQ(normalized->applied_folds().size(), 3U);
  RecordProperty("normalized_tensors", "1224");
  RecordProperty("source_files", "3");
  RecordProperty("selected_keys", std::to_string(selected_keys));
  RecordProperty("normalization_metadata_bound", std::to_string(cost->metadata_bytes));
  RecordProperty("source_payload_bytes", std::to_string(cost->payload_bytes));
  RecordProperty("scope", "actual headers only; no payload hash, publication or execution");
}

TEST_F(ImportSafetensorsModelsTest, TensorFoldMlxAffineCheckpointsQualifyEndToEnd) {
  const std::filesystem::path tensorfold_dir = "/mnt/llm/checkpoints/hf/TensorFold";
  ASSERT_TRUE(Exists(tensorfold_dir)) << "TensorFold directory absent: " << tensorfold_dir;

  struct MlxCase {
    const char* relative_path;
    const char* expected_source_arch;
    std::uint32_t expected_group;
    std::uint32_t expected_bits;
    const char* test_tensor_prefix;
    const char* gate_weight_name;
  };

  const std::array<MlxCase, 4> cases = {{
      {
          .relative_path =
              "Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa8066e3be900a0d148d0f5a2f4eb1cf6534",
          .expected_source_arch = "qwen4_exp",
          .expected_group = 32,
          .expected_bits = 4,
          .test_tensor_prefix = "language_model.model.embed_tokens",
          .gate_weight_name = nullptr,
      },
      {
          .relative_path = "Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f",
          .expected_source_arch = "qwen3_5",
          .expected_group = 64,
          .expected_bits = 4,
          .test_tensor_prefix = "language_model.model.embed_tokens",
          .gate_weight_name = nullptr,
      },
      {
          .relative_path = "Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9bc511a27c1b4eedb77a2cd98ced431847",
          .expected_source_arch = "qwen3_5_moe",
          .expected_group = 64,
          .expected_bits = 4,
          .test_tensor_prefix = "language_model.model.embed_tokens",
          .gate_weight_name = "language_model.model.layers.0.mlp.gate",
      },
      {
          .relative_path = "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit@"
                           "8bbcb5b6a46a4409d47832b6fdc2fcc9183c83e8",
          .expected_source_arch = "nemotron_h",
          .expected_group = 64,
          .expected_bits = 4,
          .test_tensor_prefix = "backbone.embeddings",
          .gate_weight_name = nullptr,
      },
  }};

  for (const auto& c : cases) {
    SCOPED_TRACE(c.relative_path);
    const auto checkpoint_dir = tensorfold_dir / c.relative_path;
    ASSERT_TRUE(Exists(checkpoint_dir / "config.json")) << "Checkpoint missing: " << checkpoint_dir;

    auto checkpoint = ReadCheckpoint(checkpoint_dir);
    ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
    EXPECT_EQ(checkpoint->container, "mlx");
    EXPECT_EQ(checkpoint->architecture, c.expected_source_arch);

    // Verify format of test tensor
    const std::string w_name = std::string(c.test_tensor_prefix) + ".weight";
    const std::string s_name = std::string(c.test_tensor_prefix) + ".scales";
    const std::string b_name = std::string(c.test_tensor_prefix) + ".biases";
    const Tensor* w_tensor = checkpoint->FindTensor(w_name);
    const Tensor* s_tensor = checkpoint->FindTensor(s_name);
    const Tensor* b_tensor = checkpoint->FindTensor(b_name);
    ASSERT_NE(w_tensor, nullptr) << w_name;
    ASSERT_NE(s_tensor, nullptr) << s_name;
    ASSERT_NE(b_tensor, nullptr) << b_name;
    EXPECT_EQ(w_tensor->format.encoding, format::Encoding::kAffine);
    EXPECT_EQ(w_tensor->format.params.bits, c.expected_bits);
    EXPECT_EQ(w_tensor->format.params.group, c.expected_group);

    // Decode row 0 of test tensor and verify every column against w = fma(s, q, b)
    const std::vector<float> decoded = DecodeSlice(*checkpoint, {w_name, s_name, b_name}, 0, 0, 1);
    ASSERT_FALSE(decoded.empty());

    const std::uint64_t w_row =
        format::RowBytes(w_tensor->format, format::PartRole::kCodes).value();
    const std::uint64_t s_row =
        format::RowBytes(s_tensor->format, format::PartRole::kBlockScales).value();
    const std::uint64_t b_row =
        format::RowBytes(b_tensor->format, format::PartRole::kBiases).value();
    std::vector<std::byte> wb(w_row);
    std::vector<std::byte> sb(s_row);
    std::vector<std::byte> bb(b_row);
    ASSERT_TRUE(checkpoint->Read(w_tensor->extent, 0, wb).has_value());
    ASSERT_TRUE(checkpoint->Read(s_tensor->extent, 0, sb).has_value());
    ASSERT_TRUE(checkpoint->Read(b_tensor->extent, 0, bb).has_value());

    for (std::size_t col = 0; col < decoded.size(); ++col) {
      const std::size_t g = col / c.expected_group;
      std::uint16_t s_bits = 0;
      std::uint16_t b_bits = 0;
      std::memcpy(&s_bits, sb.data() + g * 2U, 2);
      std::memcpy(&b_bits, bb.data() + g * 2U, 2);
      const float s_val = kernels::reference::Bf16ToF32(s_bits);
      const float b_val = kernels::reference::Bf16ToF32(b_bits);
      const std::uint8_t byte_val = static_cast<std::uint8_t>(wb[col / 2U]);
      const std::uint8_t q_val = (col % 2U == 0U) ? (byte_val & 0x0FU) : ((byte_val >> 4U) & 0x0FU);
      const float expected_w = std::fma(s_val, static_cast<float>(q_val), b_val);
      EXPECT_FLOAT_EQ(decoded[col], expected_w) << "col=" << col;
    }

    // If gate override is present, verify 8-bit affine group 64 format and decoding
    if (c.gate_weight_name != nullptr) {
      const std::string gw_name = std::string(c.gate_weight_name) + ".weight";
      const std::string gs_name = std::string(c.gate_weight_name) + ".scales";
      const std::string gb_name = std::string(c.gate_weight_name) + ".biases";
      const Tensor* gw = checkpoint->FindTensor(gw_name);
      const Tensor* gs = checkpoint->FindTensor(gs_name);
      const Tensor* gb = checkpoint->FindTensor(gb_name);
      ASSERT_NE(gw, nullptr) << gw_name;
      ASSERT_NE(gs, nullptr) << gs_name;
      ASSERT_NE(gb, nullptr) << gb_name;
      EXPECT_EQ(gw->format.encoding, format::Encoding::kAffine);
      EXPECT_EQ(gw->format.params.bits, 8);
      EXPECT_EQ(gw->format.params.group, 64);

      const std::vector<float> gate_decoded =
          DecodeSlice(*checkpoint, {gw_name, gs_name, gb_name}, 0, 0, 1);
      ASSERT_FALSE(gate_decoded.empty());

      const std::uint64_t gw_row = format::RowBytes(gw->format, format::PartRole::kCodes).value();
      const std::uint64_t gs_row =
          format::RowBytes(gs->format, format::PartRole::kBlockScales).value();
      const std::uint64_t gb_row = format::RowBytes(gb->format, format::PartRole::kBiases).value();
      std::vector<std::byte> gwb(gw_row);
      std::vector<std::byte> gsb(gs_row);
      std::vector<std::byte> gbb(gb_row);
      ASSERT_TRUE(checkpoint->Read(gw->extent, 0, gwb).has_value());
      ASSERT_TRUE(checkpoint->Read(gs->extent, 0, gsb).has_value());
      ASSERT_TRUE(checkpoint->Read(gb->extent, 0, gbb).has_value());

      for (std::size_t col = 0; col < gate_decoded.size(); ++col) {
        const std::size_t g = col / 64U;
        std::uint16_t gs_bits = 0;
        std::uint16_t gb_bits = 0;
        std::memcpy(&gs_bits, gsb.data() + g * 2U, 2);
        std::memcpy(&gb_bits, gbb.data() + g * 2U, 2);
        const float gs_val = kernels::reference::Bf16ToF32(gs_bits);
        const float gb_val = kernels::reference::Bf16ToF32(gb_bits);
        const std::uint8_t gq_val = static_cast<std::uint8_t>(gwb[col]);  // 8-bit affine
        const float expected_gw = std::fma(gs_val, static_cast<float>(gq_val), gb_val);
        EXPECT_FLOAT_EQ(gate_decoded[col], expected_gw) << "col=" << col;
      }
    }

    // Normalization and execution qualification
    auto bound = NormalizationBound(*checkpoint);
    ASSERT_TRUE(bound) << bound.error().ToString();
    auto plan = Normalize(std::move(*checkpoint), {bound->metadata_bytes, bound->work_units});
    ASSERT_TRUE(plan) << plan.error().ToString();
    ASSERT_FALSE(plan->spec().stages.empty());

    auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors);
    ASSERT_TRUE(valid) << valid.error();

    const auto layout = components::StageLayout(plan->spec(), 0, 4096, 64);
    ASSERT_TRUE(layout.has_value()) << layout.error();

    const components::Bindings bindings{.tensors = plan->canonical().tensors, .state = &*layout};
    const planner::StepShape shape{
        .segments = {
            planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 64, .outputs = 1}}};
    auto step = components::BuildStep(plan->spec(), 0, shape, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
  }
}

// These cases exercise the one generic planner on the owner-approved proof
// checkpoints. Payload publication is covered by the supervised CLI proofs.
class ImportGenericModelsTest : public testing::TestWithParam<const char*> {};
TEST_P(ImportGenericModelsTest, NativeHeadersProduceAValidStoredSpec) {
  const auto directory = std::filesystem::path("/mnt/llm/checkpoints/hf") / GetParam();
  if (!Exists(directory / "config.json"))
    GTEST_FAIL() << "the archived proof checkpoint " << directory
                 << " is absent (the NAS model archive, docs/model-archive.md)";
  auto source = ReadCheckpoint(directory);
  ASSERT_TRUE(source) << source.error().ToString();
  auto plan = Normalize(std::move(*source), {8ULL << 30U, 1ULL << 48U});
  ASSERT_TRUE(plan) << plan.error().ToString();
  auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors);
  ASSERT_TRUE(valid) << valid.error();
  const auto stored = spec::ToJson(plan->spec());
  auto recovered = spec::FromJson(stored);
  ASSERT_TRUE(recovered) << recovered.error();
  EXPECT_EQ(*recovered, plan->spec());
  ReportNormalized(GetParam(), *plan);
}
INSTANTIATE_TEST_SUITE_P(
    ProofCheckpoints, ImportGenericModelsTest,
    testing::Values(
        "nvidia/Llama-3.3-70B-Instruct-NVFP4@f792b707002f2c613e0729c6b37bbcedc4efa94e",
        "nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6",
        "TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f",
        "Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6c14c6c9442ef83e8f05b5a3c39304f69",
        "nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6887e18c089fdea8509a33e63429a3300",
        "TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa8066e3be900a0d148d0f5a2f4eb1cf6534"));

// Qwen3-TTS's talker (slice P6a-2b; spec/mappings/qwen3_tts.cc): every
// archived 12 Hz talker checkpoint, sizes and voice kinds together, is one
// Qwen3 decoder whose rows are embedding.sum's, its codec head the output;
// the code predictor's 15 tables stacked by `{expert}` (the importer
// assembles them by index, contiguous from 0), the rest of the predictor
// and any speaker encoder outside this stage.
class ImportQwen3TtsTalkerTest : public testing::TestWithParam<const char*> {};
TEST_P(ImportQwen3TtsTalkerTest, IsAQwen3DecoderOverSummedRows) {
  const auto directory = std::filesystem::path("/mnt/llm/checkpoints/hf/Qwen") / GetParam();
  if (!Exists(directory / "config.json"))
    GTEST_FAIL() << "the archived checkpoint " << directory
                 << " is absent (the NAS model archive, docs/model-archive.md)";
  auto source = ReadCheckpoint(directory);
  ASSERT_TRUE(source) << source.error().ToString();
  auto plan = Normalize(std::move(*source), {8ULL << 30U, 1ULL << 48U});
  ASSERT_TRUE(plan) << plan.error().ToString();
  auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors);
  ASSERT_TRUE(valid) << valid.error();
  ASSERT_EQ(plan->spec().stages.size(), 1U);
  const spec::Stage& stage = plan->spec().stages.front();
  const std::uint64_t width = stage.stream.width;
  const bool large = std::string_view(GetParam()).contains("1.7B");
  EXPECT_EQ(width, large ? 2048U : 1024U);
  EXPECT_EQ(stage.layers.size(), 28U);
  const auto integer = [](const spec::ComponentRef& c, std::string_view name) {
    const spec::Param* p = c.Find(name);
    return p && std::holds_alternative<std::int64_t>(p->value) ? std::get<std::int64_t>(p->value)
                                                               : -1;
  };
  ASSERT_TRUE(stage.embedding);
  const spec::ComponentRef& embedding = *stage.embedding;
  EXPECT_EQ(embedding.kind, "embedding.sum");
  EXPECT_EQ(integer(embedding, "table_rows"), 3072);
  EXPECT_EQ(integer(embedding, "stack"), 15);
  EXPECT_EQ(integer(embedding, "stack_rows"), 2048);
  EXPECT_EQ(integer(embedding, "text_rows"), 151936);
  EXPECT_EQ(integer(embedding, "text_width"), 2048);
  EXPECT_EQ(integer(embedding, "projection_hidden"), 2048);
  for (const auto& layer : stage.layers) {
    ASSERT_EQ(layer.components.size(), 2U);
    const spec::ComponentRef& attention = layer.components[0];
    EXPECT_EQ(attention.kind, "attention.dense");
    const spec::Param* sections = attention.Find("rope_sections");
    ASSERT_NE(sections, nullptr);
    EXPECT_EQ(std::get<std::vector<std::int64_t>>(sections->value),
              (std::vector<std::int64_t>{24, 20, 20, 0}));
    const spec::Param* qk = attention.Find("qk_norm");
    ASSERT_NE(qk, nullptr);
    EXPECT_TRUE(std::get<bool>(qk->value));
    EXPECT_EQ(integer(attention, "rope_dims"), 128);
    EXPECT_EQ(integer(attention, "heads"), 16);
    EXPECT_EQ(integer(attention, "kv_heads"), 8);
    EXPECT_EQ(integer(attention, "key_dim"), 128);
    const auto real = [&](std::string_view name) {
      const spec::Param* p = attention.Find(name);
      return p && std::holds_alternative<double>(p->value) ? std::get<double>(p->value) : -1.0;
    };
    EXPECT_DOUBLE_EQ(real("eps"), 1e-6);
    EXPECT_DOUBLE_EQ(real("rope_base"), 1e6);
    EXPECT_DOUBLE_EQ(real("scale"), 1.0 / std::sqrt(128.0));
    EXPECT_EQ(layer.components[1].kind, "ffn.glu");
  }
  ASSERT_TRUE(stage.heads.output);
  EXPECT_EQ(stage.heads.output->kind, "head.linear");
  // The stack: [width, 2048, 15], one whole weight; the tables and head as
  // their sources state them.
  const auto shape = [&](std::string_view name) -> std::vector<std::uint64_t> {
    for (const auto& t : plan->canonical().tensors)
      if (t.name == name)
        return {t.format.shape.ne.begin(), t.format.shape.ne.begin() + t.format.shape.rank};
    return {};
  };
  EXPECT_EQ(shape("codec_embd_stack.weight"), (std::vector<std::uint64_t>{width, 2048, 15}));
  EXPECT_EQ(shape("codec_embd.weight"), (std::vector<std::uint64_t>{width, 3072}));
  EXPECT_EQ(shape("text_embd.weight"), (std::vector<std::uint64_t>{2048, 151936}));
  EXPECT_EQ(shape("codec_output.weight"), (std::vector<std::uint64_t>{width, 3072}));
  // The text projection [in, out]: 2048 -> 2048 -> width, its biases.
  EXPECT_EQ(shape("text_proj.fc1.weight"), (std::vector<std::uint64_t>{2048, 2048}));
  EXPECT_EQ(shape("text_proj.fc1.bias"), (std::vector<std::uint64_t>{2048}));
  EXPECT_EQ(shape("text_proj.fc2.weight"), (std::vector<std::uint64_t>{2048, width}));
  EXPECT_EQ(shape("text_proj.fc2.bias"), (std::vector<std::uint64_t>{width}));
  // A prompt step builds: its rows read the caller's side ids.
  const auto layout = components::StageLayout(plan->spec(), 0, 4096, 64);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  const components::Bindings bindings{.tensors = plan->canonical().tensors, .state = &*layout};
  const planner::StepShape step_shape{
      .segments = {
          planner::Segment{.slot = 0, .rows = 4, .past = 0, .read_cells = 64, .outputs = 1}}};
  auto step = components::BuildStep(plan->spec(), 0, step_shape, bindings);
  ASSERT_TRUE(step.has_value()) << step.error();
  ReportNormalized(GetParam(), *plan);
}
INSTANTIATE_TEST_SUITE_P(
    Archived, ImportQwen3TtsTalkerTest,
    testing::Values("Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5",
                    "Qwen3-TTS-12Hz-0.6B-Base@5d83992436eae1d760afd27aff78a71d676296fc",
                    "Qwen3-TTS-12Hz-1.7B-CustomVoice@0c0e3051f131929182e2c023b9537f8b1c68adfe",
                    "Qwen3-TTS-12Hz-1.7B-Base@fd4b254389122332181a7c3db7f27e918eec64e3",
                    "Qwen3-TTS-12Hz-1.7B-VoiceDesign@5ecdb67327fd37bb2e042aab12ff7391903235d3"));

// The code predictor (`--component predictor`, slice P6a-2d) imports from
// the 0.6B CustomVoice talker; a talker whose codebooks a frame differ from
// its predictor's is refused (slice P6a-2e: the side rows' tables and the
// predictor's steps are one count).
TEST(ImportQwen3TtsPredictorTest, ImportsAndRefusesUnequalCodebooks) {
  const auto directory = std::filesystem::path("/mnt/llm/checkpoints/hf/Qwen") /
                         "Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5";
  if (!Exists(directory / "config.json"))
    GTEST_FAIL() << "the archived checkpoint " << directory
                 << " is absent (the NAS model archive, docs/model-archive.md)";
  auto source = ReadCheckpoint(directory);
  ASSERT_TRUE(source) << source.error().ToString();
  auto plan = Normalize(*source, {4ULL << 30U, 1ULL << 48U}, nullptr, {.component = "predictor"});
  ASSERT_TRUE(plan) << plan.error().ToString();
  auto changed = std::move(*source);
  const auto key = std::ranges::find(changed.metadata, std::string("talker_config.num_code_groups"),
                                     &MetaEntry::key);
  ASSERT_NE(key, changed.metadata.end());
  ASSERT_TRUE(std::holds_alternative<std::int64_t>(key->value));
  key->value = std::int64_t{8};
  EXPECT_FALSE(Normalize(std::move(changed), {4ULL << 30U, 1ULL << 48U}, nullptr,
                         {.component = "predictor"}));
}

TEST(ImportGenericModelsTest, NativeMathMetadataCannotDisappearIntoAuxiliaryNamespaces) {
  const auto directory = std::filesystem::path("/mnt/llm/checkpoints/hf/TensorFold/") /
                         "Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f";
  if (!Exists(directory / "config.json"))
    GTEST_FAIL() << "the archived proof checkpoint " << directory
                 << " is absent (the NAS model archive, docs/model-archive.md)";
  auto source = ReadCheckpoint(directory);
  ASSERT_TRUE(source) << source.error().ToString();
  auto non_interleaved = *source;
  for (auto& entry : non_interleaved.metadata)
    if (entry.key == "text_config.rope_parameters.mrope_interleaved") entry.value = false;
  // Multimodal qwen3_5 runs interleaved M-RoPE on 3D (t, h, w) media positions, so
  // mrope_interleaved=false must be refused honestly rather than silently mis-rotated.
  auto refused_mrope = Normalize(std::move(non_interleaved), {4ULL << 30U, 1ULL << 48U});
  EXPECT_FALSE(refused_mrope);
  for (const auto& [key, value] : std::vector<MetaEntry>{
           {"text_config.use_bidirectional_attention", true},
           {"text_config.rope_parameters.rope_type", std::string("dynamic")},
           {"text_config.rope_parameters.unrecognized_frequency_scale", 2.0},
           {"text_config.indexer_kv_heads", std::int64_t{2}},
           {"text_config.rope_parameters.mrope_interleaved", std::string("unknown")}}) {
    auto changed = *source;
    std::erase_if(changed.metadata, [&](const auto& entry) { return entry.key == key; });
    changed.metadata.push_back({key, value});
    std::ranges::sort(changed.metadata, {}, &MetaEntry::key);
    auto plan = Normalize(std::move(changed), {4ULL << 30U, 1ULL << 48U});
    EXPECT_FALSE(plan) << key;
  }
}

TEST_F(ImportSafetensorsModelsTest, FlareComparatorCheckpointsReadCleanly) {
  const std::filesystem::path qwen_nvfp4 =
      "/mnt/llm/checkpoints/hf/nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80";
  const std::filesystem::path qwen_csf =
      "/mnt/llm/checkpoints/hf/local-inference-lab/"
      "Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD@dc5b8ab2fa14bc4fecd6886273b7ebc6095662e2";
  const std::filesystem::path bolt =
      "/mnt/llm/checkpoints/hf/nvidia/"
      "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8ffa353403213d6b9b18aaf8eb684d705a";
  const std::filesystem::path lilicorr =
      "/mnt/llm/checkpoints/hf/nvidia/"
      "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr@abd478065678ee83a93821c4b3f512da24e4cecb";
  const std::filesystem::path glm_m4 =
      "/mnt/llm/checkpoints/hf/local-inference-lab/"
      "GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD@dec48abd33efa73c3bb7c95b74eee10cad34f9be";
  const std::filesystem::path deepseek_m4 =
      "/mnt/llm/checkpoints/hf/local-inference-lab/"
      "DeepSeek-V4-Flash-Vision-Exp-lossless-CSF@45fd997626821b131a904b1ae2304bb673c9458d";

  auto ShardCount = [](const Checkpoint& cp) {
    std::size_t count = 0;
    for (const auto& f : cp.files) {
      if (f.name.ends_with(".safetensors")) count++;
    }
    return count;
  };

  ASSERT_TRUE(Exists(qwen_nvfp4)) << qwen_nvfp4;
  {
    auto c = ReadCheckpoint(qwen_nvfp4);
    ASSERT_TRUE(c.has_value()) << "Qwen3.8-27B-NVFP4: " << c.error().ToString();
    EXPECT_EQ(c->container, "safetensors");
    EXPECT_EQ(ShardCount(*c), 3U);
    EXPECT_EQ(c->tensors.size(), 2194U);
    EXPECT_EQ(c->architecture, "qwen3_5");
    std::size_t nvfp4_codes = 0, nvfp4_scales = 0, nvfp4_tensor_scales = 0;
    for (const auto& t : c->tensors) {
      if (t.format.encoding == format::Encoding::kNvfp4) {
        if (t.part == format::PartRole::kCodes)
          nvfp4_codes++;
        else if (t.part == format::PartRole::kBlockScales)
          nvfp4_scales++;
        else if (t.part == format::PartRole::kTensorScale)
          nvfp4_tensor_scales++;
      }
    }
    EXPECT_EQ(nvfp4_codes, 193U);
    EXPECT_EQ(nvfp4_scales, 193U);
    EXPECT_EQ(nvfp4_tensor_scales, 193U);
  }

  ASSERT_TRUE(Exists(qwen_csf)) << qwen_csf;
  {
    auto c = ReadCheckpoint(qwen_csf);
    ASSERT_TRUE(c.has_value()) << "Qwen3.8-CSF: " << c.error().ToString();
    EXPECT_EQ(c->container, "safetensors");
    EXPECT_EQ(ShardCount(*c), 21U);
    EXPECT_EQ(c->tensors.size(), 375487U);
    EXPECT_EQ(c->architecture, "qwen4_exp");
    std::size_t csf_scales = 0, mxfp8_count = 0;
    for (const auto& t : c->tensors) {
      if (t.csf.has_value() && t.csf->codec == CsfCodec::kNvfp4Csf) csf_scales++;
      if (t.format.encoding == format::Encoding::kMxfp8) mxfp8_count++;
    }
    EXPECT_GT(csf_scales, 0U);
    EXPECT_GT(mxfp8_count, 0U);
  }

  ASSERT_TRUE(Exists(bolt)) << bolt;
  {
    auto c = ReadCheckpoint(bolt);
    ASSERT_TRUE(c.has_value()) << "Bolt-74B: " << c.error().ToString();
    EXPECT_EQ(c->container, "safetensors");
    EXPECT_EQ(ShardCount(*c), 90U);
    EXPECT_EQ(c->tensors.size(), 28885U);
    EXPECT_EQ(c->architecture, "nemotron_h_omni");
    std::size_t bolt_nvfp4_codes = 0, bolt_nvfp4_scales = 0;
    for (const auto& t : c->tensors) {
      if (t.format.encoding == format::Encoding::kNvfp4) {
        if (t.part == format::PartRole::kCodes)
          bolt_nvfp4_codes++;
        else if (t.part == format::PartRole::kBlockScales)
          bolt_nvfp4_scales++;
      }
    }
    EXPECT_EQ(bolt_nvfp4_codes, 80U);
    EXPECT_EQ(bolt_nvfp4_scales, 80U);
  }

  ASSERT_TRUE(Exists(lilicorr)) << lilicorr;
  {
    auto c = ReadCheckpoint(lilicorr);
    ASSERT_TRUE(c.has_value()) << "LiLiCorr: " << c.error().ToString();
    EXPECT_EQ(c->container, "safetensors");
    EXPECT_EQ(ShardCount(*c), 1U);
    EXPECT_EQ(c->tensors.size(), 179U);
    EXPECT_EQ(c->architecture, "qwen3");
    std::size_t lili_nvfp4_codes = 0;
    for (const auto& t : c->tensors) {
      if (t.format.encoding == format::Encoding::kNvfp4 && t.part == format::PartRole::kCodes) {
        lili_nvfp4_codes++;
      }
    }
    EXPECT_GT(lili_nvfp4_codes, 0U);
  }

  ASSERT_TRUE(Exists(glm_m4 / "config.json")) << (glm_m4 / "config.json");
  {
    std::ifstream f(glm_m4 / "config.json");
    ASSERT_TRUE(f.is_open());
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto doc = base::json::Parse(text);
    ASSERT_TRUE(doc.has_value());
    EXPECT_EQ(doc->root().find("model_type")->string(), "glm5_next");
  }

  const auto deepseek_config = deepseek_m4 / "metadata" / "config.json";
  ASSERT_TRUE(Exists(deepseek_config)) << deepseek_config;
  {
    std::ifstream f(deepseek_config);
    ASSERT_TRUE(f.is_open());
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto doc = base::json::Parse(text);
    ASSERT_TRUE(doc.has_value());
    EXPECT_TRUE(doc->root().is_object());
  }
}

// Gemma 4 E4B's safetensors audio tower (`--component audio`): every tensor
// the artifact stores is the checkpoint's value, the depthwise taps and BF16
// norms widened exactly to F32, and `per_dim_scale` softplus'd once (the
// attn.softplus_scale fold, recorded) as llama.cpp's mmproj converter stores it.
// The truth is the checkpoint's own bytes, and softplus computed in long
// double; the mmproj comparison and the encoder's gate against transformers
// are docs/experiments/m35-p4-audio's.
class ImportAudioModelsTest : public testing::Test {};

float Bf16Value(const std::byte* p) {
  std::uint16_t bits = 0;
  std::memcpy(&bits, p, 2);
  return std::bit_cast<float>(std::uint32_t{bits} << 16U);
}

TEST_F(ImportAudioModelsTest, Gemma4SafetensorsTowerStoresTheCheckpointsValues) {
  const std::filesystem::path path = Models() / "models/google/gemma-4-E4B-it@ee0ef602";
  LLMP_SKIP_UNLESS_STAGED(path);
  const auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
  {
    // The plan's digests, which an approval pins.
    const auto bound = NormalizationBound(*checkpoint, {.component = "audio"});
    ASSERT_TRUE(bound.has_value()) << bound.error().ToString();
    const auto plan = Normalize(*checkpoint, {bound->metadata_bytes, bound->work_units}, nullptr,
                                {.component = "audio"});
    ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
    ReportNormalized("gemma-4-e4b-it-audio-safetensors", *plan);
  }
  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const std::filesystem::path scratch =
      base != nullptr ? std::filesystem::path(base) : std::filesystem::path(testing::TempDir());
  std::string root = (scratch / "import-audio-XXXXXX").string();
  ASSERT_NE(mkdtemp(root.data()), nullptr);
  const std::filesystem::path store = std::filesystem::path(root) / "store";
  std::filesystem::create_directory(store);
  ASSERT_EQ(chmod(store.c_str(), 0700), 0);
  const std::string source = path.string(), store_arg = store.string();
  const std::array<std::string_view, 5> args{source, "--store", store_arg, "--component", "audio"};
  std::FILE* out = std::tmpfile();
  std::FILE* err = std::tmpfile();
  ASSERT_TRUE(out != nullptr && err != nullptr);
  const int rc = cli::Import(args, out, err);
  const auto read_all = [](std::FILE* f) {
    std::string text;
    std::rewind(f);
    std::array<char, 4096> buffer{};
    while (const auto n = std::fread(buffer.data(), 1, buffer.size(), f))
      text.append(buffer.data(), n);
    return text;
  };
  ASSERT_EQ(rc, 0) << read_all(err);
  const std::string printed = read_all(out);
  std::fclose(out);
  std::fclose(err);
  const auto space = printed.find(' ');
  ASSERT_NE(space, std::string::npos) << printed;
  const std::string id = printed.substr(space + 1, 64);
  auto opened = artifact::Artifact::Open(store / id);
  ASSERT_TRUE(opened.has_value()) << opened.error().ToString();
  const artifact::Artifact& a = *opened;
  for (const auto& source_file : a.sources())
    std::printf("source %s %s %llu\n", source_file.name.c_str(),
                base::ToHex(source_file.sha256).c_str(),
                static_cast<unsigned long long>(source_file.bytes.value()));
  std::printf("artifact %s architecture %s container %s resources %zu\n", id.c_str(),
              a.model().architecture.c_str(), a.model().container.c_str(), a.resources().size());
  // One recorded fold over the twelve blocks' scales, nothing else.
  ASSERT_EQ(a.folds().size(), 1U);
  EXPECT_EQ(a.folds()[0].name, "attn.softplus_scale");
  EXPECT_EQ(a.folds()[0].tensors.size(), 12U);
  EXPECT_TRUE(a.source_folds().empty());
  const auto stored_spec = spec::StoredSpec(a);
  ASSERT_TRUE(stored_spec.has_value()) << stored_spec.error();
  ASSERT_EQ(stored_spec->stages.size(), 1U);
  EXPECT_EQ(stored_spec->stages[0].folds, std::vector<std::string>{"attn.softplus_scale"});

  const auto bytes_of = [&](const artifact::Placement& p) {
    const artifact::Group& g = a.groups()[p.group];
    const artifact::Shard& shard = a.shards()[g.shard];
    std::ifstream in(store / id / shard.path, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(shard.data_offset.value() + g.offset.value() +
                                         p.offset.value()));
    std::vector<std::byte> bytes(p.bytes.value());
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    EXPECT_TRUE(in.good());
    return bytes;
  };
  std::size_t folded = 0, widened = 0, copied = 0, squeezed = 0;
  for (std::uint32_t r = 0; r < a.resources().size(); ++r) {
    const artifact::Resource& resource = a.resources()[r];
    const Tensor* from = checkpoint->FindTensor(resource.name);
    ASSERT_NE(from, nullptr) << resource.name;
    ASSERT_TRUE(resource.format.has_value());
    const auto stored = bytes_of(a.ResourcePlacement(r).value());
    std::vector<std::byte> source_bytes(from->extent.bytes);
    ASSERT_TRUE(checkpoint->Read(from->extent, 0, source_bytes).has_value()) << resource.name;
    const bool per_dim = resource.name.ends_with(".self_attn.per_dim_scale");
    if (resource.format->encoding == format::Encoding::kF32 &&
        from->format.encoding == format::Encoding::kBF16) {
      ASSERT_EQ(stored.size(), source_bytes.size() * 2) << resource.name;
      for (std::size_t i = 0; i < source_bytes.size() / 2; ++i) {
        float got = 0;
        std::memcpy(&got, stored.data() + i * 4, 4);
        const float value = Bf16Value(source_bytes.data() + i * 2);
        if (per_dim) {
          const long double x = value;
          const long double truth = std::max(x, 0.0L) + std::log1pl(std::exp(-std::fabs(x)));
          const auto want = static_cast<float>(truth);
          // One rounding to F32 of the exact value, up to its last place.
          EXPECT_LE(std::fabs(got - want), std::ldexp(std::fabs(want), -22))
              << resource.name << ' ' << i;
        } else {
          EXPECT_EQ(got, value) << resource.name << ' ' << i;
        }
      }
      folded += per_dim ? 1U : 0U;
      widened += per_dim ? 0U : 1U;
      squeezed += resource.name.ends_with(".depthwise_conv1d.weight") ? 1U : 0U;
    } else {
      EXPECT_FALSE(per_dim) << resource.name;
      EXPECT_EQ(stored, source_bytes) << resource.name;
      ++copied;
    }
  }
  // 12 scales, the 12 depthwise taps and the 12 x 6 + 2 norms, the output
  // bias and the three clamp-free tensors widened; the matrices copied.
  EXPECT_EQ(folded, 12U);
  EXPECT_EQ(squeezed, 12U);
  EXPECT_GT(widened, 12U);
  EXPECT_GT(copied, 100U);
  RecordProperty("resources", static_cast<int>(a.resources().size()));
  std::error_code error;
  std::filesystem::remove_all(root, error);
}

TEST(ImportModelsTest, NemotronSuper120BNvfp4NormalizesCleanly) {
  std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/nvidia/"
      "NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f5493e25d631c9f12b5d55c674229923d02";
  if (!Exists(dir / "config.json")) {
    dir = Models() / "models/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f54";
    LLMP_SKIP_UNLESS_STAGED(dir / "config.json");
  }
  auto checkpoint = ReadCheckpoint(dir);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->container, "safetensors");
  EXPECT_EQ(checkpoint->architecture, "nemotron_h");

  auto plan = Normalize(*checkpoint, {4ULL << 30U, 1ULL << 48U});
  if (!plan.has_value() && plan.error().item < checkpoint->tensors.size()) {
    ADD_FAILURE() << "failed item[" << plan.error().item
                  << "]: " << checkpoint->tensors[plan.error().item].name;
  }
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  EXPECT_EQ(plan->canonical().architecture, "nemotron_h");
  ASSERT_EQ(plan->spec().stages.size(), 1U);
  EXPECT_EQ(plan->spec().stages[0].layers.size(), 88U);
}

TEST(ImportModelsTest, NemotronLightning30BNvfp4NormalizesCleanly) {
  std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/nvidia/"
      "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee7596271d1495f6992ae224aefde4410e816b8";
  if (!Exists(dir / "config.json")) {
    GTEST_SKIP() << "Nemotron 3.5 Lightning 30B NVFP4 checkpoint not present";
  }
  auto checkpoint = ReadCheckpoint(dir);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->container, "safetensors");
  EXPECT_EQ(checkpoint->architecture, "nemotron_h");

  auto plan = Normalize(*checkpoint, {4ULL << 30U, 1ULL << 48U});
  if (!plan.has_value() && plan.error().item < checkpoint->tensors.size()) {
    ADD_FAILURE() << "failed item[" << plan.error().item
                  << "]: " << checkpoint->tensors[plan.error().item].name;
  }
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  EXPECT_EQ(plan->canonical().architecture, "nemotron_h");
  ASSERT_EQ(plan->spec().stages.size(), 1U);
  EXPECT_EQ(plan->spec().stages[0].layers.size(), 52U);
}

TEST(ImportModelsTest, NemotronNano30BAndCascade3NormalizeCleanly) {
  struct Case {
    const char* name;
    const char* archive_rel;
    const char* staged_rel;
    std::uint64_t expected_context;
  };
  constexpr std::array kCases{
      Case{"nano-nvfp4",
           "NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4@6efb4a2a1c1fa277ce7b3df7a1416255011b1c99",
           "models/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4@6efb4a2a", 262144},
      Case{"nano-fp8",
           "NVIDIA-Nemotron-3-Nano-30B-A3B-FP8@9bee19446c0dfd01f356e10979d225b2a6621944",
           "models/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8@9bee1944", 262144},
      Case{"nano-bf16",
           "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16@bf77c3174f68ad409e1c2aa60daeb46e32d1c606",
           "models/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16@bf77c317", 262144},
      Case{"cascade-3-bf16",
           "Nemotron-Labs-Cascade-3-30B-A3B@69f8b672dd1512d2c3025183798d2276ef400c52",
           "models/nvidia/Nemotron-Labs-Cascade-3-30B-A3B@69f8b672", 1048576},
  };
  bool ran_any = false;
  for (const auto& c : kCases) {
    SCOPED_TRACE(c.name);
    std::filesystem::path dir =
        std::filesystem::path("/mnt/llm/checkpoints/hf/nvidia") / c.archive_rel;
    if (!Exists(dir / "config.json")) {
      dir = Models() / c.staged_rel;
      if (!Exists(dir / "config.json")) {
        continue;
      }
    }
    ran_any = true;
    auto checkpoint = ReadCheckpoint(dir);
    ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
    EXPECT_EQ(checkpoint->container, "safetensors");
    EXPECT_EQ(checkpoint->architecture, "nemotron_h");

    auto plan = Normalize(*checkpoint, {4ULL << 30U, 1ULL << 48U});
    if (!plan.has_value() && plan.error().item < checkpoint->tensors.size()) {
      ADD_FAILURE() << "failed item[" << plan.error().item
                    << "]: " << checkpoint->tensors[plan.error().item].name;
    }
    ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
    EXPECT_EQ(plan->canonical().architecture, "nemotron_h");
    ASSERT_EQ(plan->spec().stages.size(), 1U);
    EXPECT_EQ(plan->spec().stages[0].context, c.expected_context);
    EXPECT_EQ(plan->spec().stages[0].layers.size(), 52U);
  }
  if (!ran_any) {
    GTEST_SKIP() << "no Nemotron-3-Nano-30B-A3B or Cascade-3-30B-A3B checkpoints present";
  }
}

TEST(ImportModelsTest, NemotronBolt74BNormalizesCleanly) {
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/nvidia/"
      "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8ffa353403213d6b9b18aaf8eb684d705a";
  if (!Exists(dir / "config.json")) {
    GTEST_SKIP() << "Nemotron 3.5 Bolt 74B checkpoint not present";
  }
  auto checkpoint = ReadCheckpoint(dir);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->container, "safetensors");
  EXPECT_EQ(checkpoint->architecture, "nemotron_h_omni");

  auto plan = Normalize(*checkpoint, {4ULL << 30U, 1ULL << 48U});
  if (!plan.has_value() && plan.error().item < checkpoint->tensors.size()) {
    ADD_FAILURE() << "failed item[" << plan.error().item
                  << "]: " << checkpoint->tensors[plan.error().item].name;
  }
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  // The artifact records the checkpoint's own model type, a source dialect of
  // the nemotron_h mapping (FindApproval matches it through the mapping).
  EXPECT_EQ(plan->canonical().architecture, "nemotron_h_omni");
  EXPECT_EQ(plan->mapping_architecture(), "nemotron_h");
  ASSERT_EQ(plan->spec().stages.size(), 1U);
  EXPECT_EQ(plan->spec().stages[0].layers.size(), 88U);
}

TEST(ImportModelsTest, NemotronSuperVl120BNvfp4TextAndVisionNormalizeCleanly) {
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/nvidia/"
      "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4@da5b2650a835292c678994a1fa3fb653250fb508";
  if (!Exists(dir / "config.json")) {
    GTEST_SKIP() << "Nemotron 3.5 Super VL 120B NVFP4 checkpoint not present";
  }
  auto checkpoint = ReadCheckpoint(dir);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->container, "safetensors");
  EXPECT_EQ(checkpoint->architecture, "nemotron_h_omni");

  // Text backbone normalizes cleanly as nemotron_h (88 layers, 512 experts).
  auto text_plan = Normalize(*checkpoint, {4ULL << 30U, 1ULL << 48U});
  if (!text_plan.has_value() && text_plan.error().item < checkpoint->tensors.size()) {
    ADD_FAILURE() << "failed item[" << text_plan.error().item
                  << "]: " << checkpoint->tensors[text_plan.error().item].name;
  }
  ASSERT_TRUE(text_plan.has_value()) << text_plan.error().ToString();
  EXPECT_EQ(text_plan->canonical().architecture, "nemotron_h_omni");
  EXPECT_EQ(text_plan->mapping_architecture(), "nemotron_h");
  ASSERT_EQ(text_plan->spec().stages.size(), 1U);
  EXPECT_EQ(text_plan->spec().stages[0].layers.size(), 88U);

  // Vision encoder component normalizes cleanly as radio_vision (392 tensors).
  const spec::Mapping* vision_mapping =
      FindImportMapping(checkpoint->container, checkpoint->architecture, "vision");
  ASSERT_NE(vision_mapping, nullptr);
  EXPECT_EQ(vision_mapping->architecture, "radio_vision");
  auto vision_plan = PlanSpatialComponent(*checkpoint, *vision_mapping);
  ASSERT_TRUE(vision_plan.has_value()) << vision_plan.error().ToString();
  EXPECT_EQ(vision_plan->canonical.tensors.size(), 392U);
}

TEST(ImportModelsTest, Inkling2MiniVisionComponentNormalizesCleanly) {
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/thinkingmachines/"
      "Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7";
  if (!Exists(dir / "config.json")) {
    GTEST_SKIP() << "Inkling-2-Mini checkpoint not present";
  }
  auto checkpoint = ReadCheckpoint(dir);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->container, "safetensors");
  EXPECT_EQ(checkpoint->architecture, "inkling2_loop");

  const spec::Mapping* vision_mapping =
      FindImportMapping(checkpoint->container, checkpoint->architecture, "vision");
  ASSERT_NE(vision_mapping, nullptr);
  EXPECT_EQ(vision_mapping->architecture, "inkling2_vision");
  auto vision_plan = PlanSpatialComponent(*checkpoint, *vision_mapping);
  ASSERT_TRUE(vision_plan.has_value()) << vision_plan.error().ToString();
  EXPECT_EQ(vision_plan->canonical.tensors.size(), 422U);
}

}  // namespace
}  // namespace llmp::import
