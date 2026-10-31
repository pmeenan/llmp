// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "base/gguf.h"
#include "components/step.h"
#include "format/encoding.h"
#include "import/checkpoint.h"
#include "import/normalize.h"
#include "import/readers/gguf.h"
#include "planner/step_shape.h"
#include "spec/spec.h"

namespace llmp {
namespace {

struct FixtureCase {
  std::string_view name;
  std::string_view path;
  std::string_view expected_arch;
};

TEST(LegacyBonsaiQualificationTest, EncodingRegistration) {
  const auto& q1 = format::Info(format::Encoding::kQ1_0);
  EXPECT_TRUE(q1.quantized);
  ASSERT_TRUE(q1.ggml.has_value());
  EXPECT_EQ(q1.ggml->type, 41U);
  EXPECT_EQ(q1.ggml->block_elements, 128U);
  EXPECT_EQ(q1.ggml->block_bytes, 18U);

  const auto& q2 = format::Info(format::Encoding::kQ2_0);
  EXPECT_TRUE(q2.quantized);
  ASSERT_TRUE(q2.ggml.has_value());
  EXPECT_EQ(q2.ggml->type, 42U);
  EXPECT_EQ(q2.ggml->block_elements, 128U);
  EXPECT_EQ(q2.ggml->block_bytes, 34U);
}

class SyntheticGgufBuilder {
 public:
  explicit SyntheticGgufBuilder(std::string_view arch = "qwen35") {
    AddStringKv("general.architecture", arch);
  }

  void AddStringKv(std::string_view key, std::string_view value) {
    std::vector<std::byte> kv;
    AppendString(kv, key);
    AppendU32(kv, 8);  // string
    AppendString(kv, value);
    kvs_.push_back(std::move(kv));
  }

  void AddU32Kv(std::string_view key, std::uint32_t value) {
    std::vector<std::byte> kv;
    AppendString(kv, key);
    AppendU32(kv, 4);  // u32
    AppendU32(kv, value);
    kvs_.push_back(std::move(kv));
  }

  void AddTensor(std::string_view name, std::uint32_t type, std::uint64_t ne0) {
    tensors_.push_back(TensorEntry{.name = std::string(name), .type = type, .ne0 = ne0});
  }

  std::vector<std::byte> Build() const {
    std::vector<std::byte> out;
    // Magic and version
    const char magic[] = "GGUF";
    for (char c : magic) {
      if (c != '\0') out.push_back(static_cast<std::byte>(c));
    }
    AppendU32(out, 3);
    AppendU64(out, tensors_.size());
    AppendU64(out, kvs_.size());
    for (const auto& kv : kvs_) {
      out.insert(out.end(), kv.begin(), kv.end());
    }

    std::uint64_t data_offset = 0;
    for (const auto& t : tensors_) {
      AppendString(out, t.name);
      AppendU32(out, 1);  // 1D tensor
      AppendU64(out, t.ne0);
      AppendU32(out, t.type);
      AppendU64(out, data_offset);

      std::uint64_t bytes = 0;
      if (t.type == 0) {
        bytes = t.ne0 * 4;
      } else if (t.type == 41) {
        bytes = (t.ne0 / 128) * 18;
      } else if (t.type == 42) {
        bytes = (t.ne0 / 128) * 34;
      } else {
        bytes = 64;
      }
      data_offset += (bytes + 31) & ~std::uint64_t{31};
    }

    // Align header end to 32 bytes
    while (out.size() % 32 != 0) {
      out.push_back(static_cast<std::byte>(0));
    }

    // Append tensor data section
    out.resize(out.size() + static_cast<std::size_t>(data_offset), static_cast<std::byte>(0));
    return out;
  }

 private:
  struct TensorEntry {
    std::string name;
    std::uint32_t type = 0;
    std::uint64_t ne0 = 128;
  };

  static void AppendU32(std::vector<std::byte>& v, std::uint32_t val) {
    const auto* p = reinterpret_cast<const std::byte*>(&val);
    v.insert(v.end(), p, p + 4);
  }

  static void AppendU64(std::vector<std::byte>& v, std::uint64_t val) {
    const auto* p = reinterpret_cast<const std::byte*>(&val);
    v.insert(v.end(), p, p + 8);
  }

  static void AppendString(std::vector<std::byte>& v, std::string_view s) {
    AppendU64(v, s.size());
    const auto* p = reinterpret_cast<const std::byte*>(s.data());
    v.insert(v.end(), p, p + s.size());
  }

  std::vector<std::vector<std::byte>> kvs_;
  std::vector<TensorEntry> tensors_;
};

TEST(LegacyBonsaiQualificationTest, SyntheticRotatedHadamardGuardRefusals) {
  const std::filesystem::path temp_dir =
      std::filesystem::temp_directory_path() / "llmp_hadamard_test";
  std::filesystem::create_directories(temp_dir);

  // 1. Refusal on prism.hadamard.transform metadata
  {
    SyntheticGgufBuilder b;
    b.AddStringKv("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
    b.AddTensor("token_embd.weight", 0, 128);
    const auto bytes = b.Build();
    const auto file = temp_dir / "hadamard_meta.gguf";
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));

    auto res = import::ReadGguf(file);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, import::Rule::kUnsupported);
    EXPECT_NE(res.error().ToString().find("rotated Hadamard Bonsai weights are unsupported"),
              std::string::npos);
  }

  // 2. Refusal on general.file_type = 141 (PQ2_0)
  {
    SyntheticGgufBuilder b;
    b.AddU32Kv("general.file_type", 141);
    b.AddTensor("token_embd.weight", 0, 128);
    const auto bytes = b.Build();
    const auto file = temp_dir / "filetype_141.gguf";
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));

    auto res = import::ReadGguf(file);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, import::Rule::kUnsupported);
    EXPECT_NE(res.error().ToString().find("rotated Hadamard Bonsai weights are unsupported"),
              std::string::npos);
  }

  // 3. Refusal on general.file_type = 143 (PTQ1_0)
  {
    SyntheticGgufBuilder b;
    b.AddU32Kv("general.file_type", 143);
    b.AddTensor("token_embd.weight", 0, 128);
    const auto bytes = b.Build();
    const auto file = temp_dir / "filetype_143.gguf";
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));

    auto res = import::ReadGguf(file);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, import::Rule::kUnsupported);
    EXPECT_NE(res.error().ToString().find("rotated Hadamard Bonsai weights are unsupported"),
              std::string::npos);
  }

  // 4. Refusal on GGML tensor type 142 (PQ2_0)
  {
    SyntheticGgufBuilder b;
    b.AddTensor("token_embd.weight", 142, 128);
    const auto bytes = b.Build();
    const auto file = temp_dir / "tensor_type_142.gguf";
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));

    auto res = import::ReadGguf(file);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, import::Rule::kUnsupported);
    EXPECT_NE(res.error().ToString().find("rotated Hadamard Bonsai weights are unsupported"),
              std::string::npos);
  }

  // 5. Refusal on GGML tensor type 143 (PTQ1_0)
  {
    SyntheticGgufBuilder b;
    b.AddTensor("token_embd.weight", 143, 128);
    const auto bytes = b.Build();
    const auto file = temp_dir / "tensor_type_143.gguf";
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));

    auto res = import::ReadGguf(file);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, import::Rule::kUnsupported);
    EXPECT_NE(res.error().ToString().find("rotated Hadamard Bonsai weights are unsupported"),
              std::string::npos);
  }

  std::error_code ec;
  std::filesystem::remove_all(temp_dir, ec);
}

TEST(LegacyBonsaiQualificationTest, LegacyApprovedGgufFixtures) {
  const std::array cases = {
      FixtureCase{
          .name = "gemma-3-4b-it-qat-Q4_0",
          .path = "/mnt/llm/checkpoints/hf/ggml-org/"
                  "gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c/"
                  "gemma-3-4b-it-qat-Q4_0.gguf",
          .expected_arch = "gemma3",
      },
      FixtureCase{
          .name = "gemma-2-2b-it-Q8_0",
          .path =
              "/mnt/llm/checkpoints/hf/bartowski/"
              "gemma-2-2b-it-GGUF@855f67caed130e1befc571b52bd181be2e858883/gemma-2-2b-it-Q8_0.gguf",
          .expected_arch = "gemma2",
      },
      FixtureCase{
          .name = "Phi-3.5-mini-instruct-Q8_0",
          .path = "/mnt/llm/checkpoints/hf/bartowski/"
                  "Phi-3.5-mini-instruct-GGUF@6d70da17e749a471ccb62ade694486011a75cda3/"
                  "Phi-3.5-mini-instruct-Q8_0.gguf",
          .expected_arch = "phi3",
      },
      FixtureCase{
          .name = "c4ai-command-r7b-12-2024-Q8_0",
          .path = "/mnt/llm/checkpoints/hf/bartowski/"
                  "c4ai-command-r7b-12-2024-GGUF@bfc7a934c45cb839d84c8ca01d87f1cfa51aaa3f/"
                  "c4ai-command-r7b-12-2024-Q8_0.gguf",
          .expected_arch = "cohere2",
      },
  };

  const planner::StepShape shape{
      .segments = {
          planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 64, .outputs = 1}}};

  bool tested_any = false;
  for (const auto& c : cases) {
    if (!std::filesystem::exists(c.path)) {
      continue;
    }
    tested_any = true;
    SCOPED_TRACE(std::string(c.name));

    auto source = import::ReadGguf(c.path);
    ASSERT_TRUE(source.has_value()) << c.name << " ReadGguf failed: " << source.error().ToString();
    EXPECT_EQ(source->architecture, c.expected_arch);

    auto plan = import::Normalize(*source, {4ULL << 30U, 1ULL << 48U});
    ASSERT_TRUE(plan.has_value()) << c.name << " Normalize failed: " << plan.error().ToString();

    const auto& spec = plan->spec();
    EXPECT_FALSE(spec.stages.empty());

    auto valid = components::ValidateSpec(spec, plan->canonical().tensors);
    ASSERT_TRUE(valid.has_value()) << c.name << " ValidateSpec failed: " << valid.error();

    auto layout = components::StageLayout(spec, 0, 4096, 64);
    ASSERT_TRUE(layout.has_value()) << c.name << " StageLayout failed: " << layout.error();

    const components::Bindings bindings{.tensors = plan->canonical().tensors, .state = &*layout};
    auto step = components::BuildStep(spec, 0, shape, bindings);
    ASSERT_TRUE(step.has_value()) << c.name << " BuildStep failed: " << step.error();
  }

  if (!tested_any) {
    GTEST_SKIP() << "No legacy GGUF fixtures found on /mnt/llm";
  }
}

TEST(LegacyBonsaiQualificationTest, BonsaiGgufFixtures) {
  const std::array cases = {
      FixtureCase{
          .name = "Bonsai-27B-Q1_0",
          .path = "/mnt/llm/checkpoints/hf/prism-ml/"
                  "Bonsai-27B-gguf@f10afb355f104535e3e3e98cf7ab7795c72bd292/Bonsai-27B-Q1_0.gguf",
          .expected_arch = "qwen35",
      },
      FixtureCase{
          .name = "Ternary-Bonsai-27B-Q2_0",
          .path = "/mnt/llm/checkpoints/hf/prism-ml/"
                  "Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d/"
                  "Ternary-Bonsai-27B-Q2_0.gguf",
          .expected_arch = "qwen35",
      },
  };

  const planner::StepShape shape{
      .segments = {
          planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 64, .outputs = 1}}};

  bool tested_any = false;
  for (const auto& c : cases) {
    if (!std::filesystem::exists(c.path)) {
      continue;
    }
    tested_any = true;
    SCOPED_TRACE(std::string(c.name));

    auto source = import::ReadGguf(c.path);
    ASSERT_TRUE(source.has_value()) << c.name << " ReadGguf failed: " << source.error().ToString();
    EXPECT_EQ(source->architecture, c.expected_arch);

    auto plan = import::Normalize(*source, {4ULL << 30U, 1ULL << 48U});
    ASSERT_TRUE(plan.has_value()) << c.name << " Normalize failed: " << plan.error().ToString();

    const auto& spec = plan->spec();
    EXPECT_FALSE(spec.stages.empty());

    auto valid = components::ValidateSpec(spec, plan->canonical().tensors);
    ASSERT_TRUE(valid.has_value()) << c.name << " ValidateSpec failed: " << valid.error();

    auto layout = components::StageLayout(spec, 0, 4096, 64);
    ASSERT_TRUE(layout.has_value()) << c.name << " StageLayout failed: " << layout.error();

    const components::Bindings bindings{.tensors = plan->canonical().tensors, .state = &*layout};
    auto step = components::BuildStep(spec, 0, shape, bindings);
    ASSERT_TRUE(step.has_value()) << c.name << " BuildStep failed: " << step.error();
  }

  if (!tested_any) {
    GTEST_SKIP() << "No Bonsai GGUF fixtures found on /mnt/llm";
  }
}

TEST(LegacyBonsaiQualificationTest, BonsaiDsparkDrafterFixtures) {
  const std::array cases = {
      FixtureCase{
          .name = "Bonsai-27B-dspark-Q4_1",
          .path = "/mnt/llm/checkpoints/hf/prism-ml/"
                  "Bonsai-27B-gguf@f10afb355f104535e3e3e98cf7ab7795c72bd292/"
                  "Bonsai-27B-dspark-Q4_1.gguf",
          .expected_arch = "dspark",
      },
      FixtureCase{
          .name = "Ternary-Bonsai-27B-dspark-Q4_1",
          .path = "/mnt/llm/checkpoints/hf/prism-ml/"
                  "Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d/"
                  "Ternary-Bonsai-27B-dspark-Q4_1.gguf",
          .expected_arch = "dspark",
      },
  };

  bool tested_any = false;
  for (const auto& c : cases) {
    if (!std::filesystem::exists(c.path)) {
      continue;
    }
    tested_any = true;
    SCOPED_TRACE(std::string(c.name));

    auto source = import::ReadGguf(c.path);
    ASSERT_TRUE(source.has_value()) << c.name << " ReadGguf failed: " << source.error().ToString();
    EXPECT_EQ(source->architecture, c.expected_arch);
  }

  if (!tested_any) {
    GTEST_SKIP() << "No Bonsai DSpark drafter fixtures found on /mnt/llm";
  }
}

TEST(LegacyBonsaiQualificationTest, RotatedHadamardBonsaiRefused) {
  const std::array rotated_paths = {
      "/mnt/llm/checkpoints/hf/prism-ml/"
      "Ternary-Bonsai-2-27B-gguf@b072e1d3b35a0a630cece372c2127528e0994386/"
      "Ternary-Bonsai-2-27B-PQ2_0.gguf",
      "/mnt/llm/checkpoints/hf/prism-ml/"
      "Ternary-Bonsai-2-27B-gguf@b072e1d3b35a0a630cece372c2127528e0994386/"
      "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
      "/mnt/llm/checkpoints/hf/prism-ml/"
      "Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d/"
      "Ternary-Bonsai-27B-PQ2_0.gguf",
  };

  bool tested_any = false;
  for (const auto* path : rotated_paths) {
    if (!std::filesystem::exists(path)) {
      continue;
    }
    tested_any = true;
    SCOPED_TRACE(path);

    auto source = import::ReadGguf(path);
    EXPECT_FALSE(source.has_value())
        << "Rotated Hadamard Bonsai should not load successfully: " << path;
    if (!source.has_value()) {
      EXPECT_EQ(source.error().rule, import::Rule::kUnsupported);
      EXPECT_NE(source.error().ToString().find("rotated Hadamard Bonsai weights are unsupported"),
                std::string::npos);
    }
  }

  if (!tested_any) {
    GTEST_SKIP() << "No rotated Hadamard Bonsai checkpoints found on /mnt/llm";
  }
}

}  // namespace
}  // namespace llmp
