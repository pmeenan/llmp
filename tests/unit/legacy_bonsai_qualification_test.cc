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
#include "kernels/reference/decode.h"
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
  EXPECT_EQ(q2.ggml->block_elements, 64U);
  EXPECT_EQ(q2.ggml->block_bytes, 18U);

  const auto& pq2 = format::Info(format::Encoding::kPq2_0);
  EXPECT_TRUE(pq2.quantized);
  EXPECT_FALSE(pq2.ggml.has_value());
  EXPECT_EQ(pq2.block_elements, 128U);
  EXPECT_EQ(pq2.block_bytes, 34U);
  EXPECT_EQ(pq2.name, "pq2_0");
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
      if (t.custom_bytes != 0) {
        bytes = t.custom_bytes;
      } else if (t.type == 0) {
        bytes = t.ne0 * 4;
      } else if (t.type == 41) {
        bytes = (t.ne0 / 128) * 18;
      } else if (t.type == 42 || t.type == 142) {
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

  void AddTensorWithBytes(std::string_view name, std::uint32_t type, std::uint64_t ne0,
                          std::uint64_t custom_bytes) {
    tensors_.push_back(TensorEntry{
        .name = std::string(name), .type = type, .ne0 = ne0, .custom_bytes = custom_bytes});
  }

 private:
  struct TensorEntry {
    std::string name;
    std::uint32_t type = 0;
    std::uint64_t ne0 = 128;
    std::uint64_t custom_bytes = 0;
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

  // 1. Incomplete prism.hadamard metadata is read by ReadGguf and refused by Normalize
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
    ASSERT_TRUE(res.has_value()) << res.error().ToString();
    auto plan = import::Normalize(*res, {4ULL << 30U, 1ULL << 48U});
    ASSERT_FALSE(plan.has_value());
  }

  // 2. Acceptance of unrotated GGML tensor type 142 (PQ2_0, 128 elements / 34 bytes)
  {
    SyntheticGgufBuilder b;
    b.AddU32Kv("general.file_type", 141);
    b.AddTensor("token_embd.weight", 142, 128);
    const auto bytes = b.Build();
    const auto file = temp_dir / "tensor_type_142_ok.gguf";
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));

    auto res = import::ReadGguf(file);
    ASSERT_TRUE(res.has_value()) << res.error().ToString();
    ASSERT_EQ(res->tensors.size(), 1U);
    EXPECT_EQ(res->tensors[0].format.encoding, format::Encoding::kPq2_0);
  }

  // 3. Disambiguation of type 42: 64 elements / 18 bytes -> kQ2_0
  {
    SyntheticGgufBuilder b;
    b.AddTensorWithBytes("token_embd.weight", 42, 2048, 576);
    b.AddTensorWithBytes("output.weight", 42, 2048, 576);
    const auto bytes = b.Build();
    const auto file = temp_dir / "type_42_upstream_q2_0.gguf";
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));

    auto res = import::ReadGguf(file);
    ASSERT_TRUE(res.has_value()) << res.error().ToString();
    ASSERT_EQ(res->tensors.size(), 2U);
    EXPECT_EQ(res->tensors[0].format.encoding, format::Encoding::kQ2_0);
  }

  // 4. Disambiguation of type 42: 128 elements / 34 bytes -> kPq2_0
  {
    SyntheticGgufBuilder b;
    b.AddTensorWithBytes("token_embd.weight", 42, 2048, 544);
    b.AddTensorWithBytes("output.weight", 42, 2048, 544);
    const auto bytes = b.Build();
    const auto file = temp_dir / "type_42_prism_pq2_0.gguf";
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));

    auto res = import::ReadGguf(file);
    ASSERT_TRUE(res.has_value()) << res.error().ToString();
    ASSERT_EQ(res->tensors.size(), 2U);
    EXPECT_EQ(res->tensors[0].format.encoding, format::Encoding::kPq2_0);
  }

  // 5. Refusal on mixed/ambiguous type 42 geometry
  {
    SyntheticGgufBuilder b;
    b.AddTensorWithBytes("token_embd.weight", 42, 2048, 576);
    b.AddTensorWithBytes("output.weight", 42, 2048, 544);
    const auto bytes = b.Build();
    const auto file = temp_dir / "type_42_mixed.gguf";
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));

    auto res = import::ReadGguf(file);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, import::Rule::kQuantization);
  }

  // 6. Refusal on GGML tensor type 143 (PTQ1_0)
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
  }

  // 7. File-wide type-42 disambiguation when a 128-element tensor's 32-byte padded delta (64 bytes)
  // fits both Q2_0 (36 bytes) and PQ2_0 (34 bytes) or when the final tensor is type-42.
  for (const bool is_q2_0 : {false, true}) {
    const std::uint64_t block_bytes = is_q2_0 ? 36U : 34U;
    SyntheticGgufBuilder b;
    b.AddTensorWithBytes("small_type42.weight", 42, 128, block_bytes);
    b.AddTensorWithBytes("large_type42.weight", 42, 2048, 16U * block_bytes);
    b.AddTensorWithBytes("final_type42.weight", 42, 2048, 16U * block_bytes);
    const auto bytes = b.Build();
    const auto file = temp_dir / (is_q2_0 ? "disambiguated_q2_0.gguf" : "disambiguated_pq2_0.gguf");
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));

    auto res = import::ReadGguf(file);
    ASSERT_TRUE(res.has_value()) << res.error().ToString();
    ASSERT_EQ(res->tensors.size(), 3U);
    const auto expected_enc = is_q2_0 ? format::Encoding::kQ2_0 : format::Encoding::kPq2_0;
    for (const auto& t : res->tensors) {
      EXPECT_EQ(t.format.encoding, expected_enc) << t.name;
    }
  }

  std::error_code ec;
  std::filesystem::remove_all(temp_dir, ec);
}

TEST(LegacyBonsaiQualificationModelsTest, LegacyApprovedGgufFixtures) {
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

  for (const auto& c : cases) {
    ASSERT_TRUE(std::filesystem::exists(c.path)) << "Missing /mnt/llm fixture: " << c.path;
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
}

TEST(LegacyBonsaiQualificationModelsTest, BonsaiGgufFixtures) {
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
      FixtureCase{
          .name = "Ternary-Bonsai-27B-PQ2_0",
          .path = "/mnt/llm/checkpoints/hf/prism-ml/"
                  "Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d/"
                  "Ternary-Bonsai-27B-PQ2_0.gguf",
          .expected_arch = "qwen35",
      },
  };

  const planner::StepShape shape{
      .segments = {
          planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 64, .outputs = 1}}};

  std::vector<float> q2_0_decoded_row;
  std::vector<float> pq2_0_decoded_row;

  for (const auto& c : cases) {
    ASSERT_TRUE(std::filesystem::exists(c.path)) << "Missing /mnt/llm fixture: " << c.path;
    SCOPED_TRACE(std::string(c.name));

    auto source = import::ReadGguf(c.path);
    ASSERT_TRUE(source.has_value()) << c.name << " ReadGguf failed: " << source.error().ToString();
    EXPECT_EQ(source->architecture, c.expected_arch);

    // Verify real weight row decoding against independent PrismML Q1_0 / PQ2_0 formula
    const import::Tensor* emb = source->FindTensor("token_embd.weight");
    ASSERT_NE(emb, nullptr);
    const std::uint64_t k = emb->format.shape.ne[0];
    ASSERT_EQ(k % 128U, 0U);
    format::TensorFormat row_fmt = emb->format;
    row_fmt.shape.ne[1] = 1;
    if (c.name == "Bonsai-27B-Q1_0") {
      EXPECT_EQ(emb->format.encoding, format::Encoding::kQ1_0);
      const std::uint64_t row_bytes = (k / 128U) * 18U;
      std::vector<std::byte> raw(row_bytes);
      ASSERT_TRUE(source->Read(emb->extent, 0, raw).has_value());
      std::vector<float> decoded(k, 0.0f);
      const kernels::reference::PartView pv{.role = format::PartRole::kData, .bytes = raw};
      ASSERT_TRUE(
          kernels::reference::DecodeRows(row_fmt, std::span(&pv, 1), 0, 0, 1, decoded).has_value());
      for (std::uint64_t b = 0; b < k / 128U; ++b) {
        std::uint16_t d_bits = 0;
        std::memcpy(&d_bits, raw.data() + b * 18U, 2);
        const float d = kernels::reference::F16ToF32(d_bits);
        for (std::uint64_t j = 0; j < 128U; ++j) {
          const std::uint8_t bit =
              (static_cast<std::uint8_t>(raw[b * 18U + 2U + (j / 8U)]) >> (j % 8U)) & 1U;
          EXPECT_FLOAT_EQ(decoded[b * 128U + j], bit != 0U ? d : -d);
        }
      }
    } else {
      EXPECT_EQ(emb->format.encoding, format::Encoding::kPq2_0);
      const std::uint64_t row_bytes = (k / 128U) * 34U;
      std::vector<std::byte> raw(row_bytes);
      ASSERT_TRUE(source->Read(emb->extent, 0, raw).has_value());
      std::vector<float> decoded(k, 0.0f);
      const kernels::reference::PartView pv{.role = format::PartRole::kData, .bytes = raw};
      ASSERT_TRUE(
          kernels::reference::DecodeRows(row_fmt, std::span(&pv, 1), 0, 0, 1, decoded).has_value());
      for (std::uint64_t b = 0; b < k / 128U; ++b) {
        std::uint16_t d_bits = 0;
        std::memcpy(&d_bits, raw.data() + b * 34U, 2);
        const float d = kernels::reference::F16ToF32(d_bits);
        for (std::uint64_t j = 0; j < 128U; ++j) {
          const std::uint8_t q =
              (static_cast<std::uint8_t>(raw[b * 34U + 2U + (j / 4U)]) >> ((j % 4U) * 2U)) & 0x03U;
          // Ternary-Bonsai uses codes {0, 1, 2} -> {-1, 0, +1} * d
          EXPECT_LE(q, 2U);
          EXPECT_FLOAT_EQ(decoded[b * 128U + j], (static_cast<float>(q) - 1.0f) * d);
        }
      }
      if (c.name == "Ternary-Bonsai-27B-Q2_0") {
        q2_0_decoded_row = std::move(decoded);
      } else {
        pq2_0_decoded_row = std::move(decoded);
      }
    }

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

  ASSERT_FALSE(q2_0_decoded_row.empty());
  EXPECT_EQ(q2_0_decoded_row, pq2_0_decoded_row);
}

TEST(LegacyBonsaiQualificationModelsTest, BonsaiDsparkDrafterFixtures) {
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

  for (const auto& c : cases) {
    ASSERT_TRUE(std::filesystem::exists(c.path)) << "Missing /mnt/llm fixture: " << c.path;
    SCOPED_TRACE(std::string(c.name));

    auto source = import::ReadGguf(c.path);
    ASSERT_TRUE(source.has_value()) << c.name << " ReadGguf failed: " << source.error().ToString();
    EXPECT_EQ(source->architecture, c.expected_arch);
  }
}

TEST(LegacyBonsaiQualificationModelsTest, RotatedHadamardBonsaiFixtures) {
  const std::string pq2_path =
      "/mnt/llm/checkpoints/hf/prism-ml/"
      "Ternary-Bonsai-2-27B-gguf@b072e1d3b35a0a630cece372c2127528e0994386/"
      "Ternary-Bonsai-2-27B-PQ2_0.gguf";
  ASSERT_TRUE(std::filesystem::exists(pq2_path)) << "Missing /mnt/llm fixture: " << pq2_path;

  auto source = import::ReadGguf(pq2_path);
  ASSERT_TRUE(source.has_value()) << source.error().ToString();
  EXPECT_EQ(source->architecture, "qwen35");

  auto plan = import::Normalize(*source, {4ULL << 30U, 1ULL << 48U});
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();

  const auto& spec = plan->spec();
  ASSERT_EQ(spec.stages.size(), 1U);
  ASSERT_TRUE(spec.stages[0].hadamard.has_value());
  const auto& hd = *spec.stages[0].hadamard;
  EXPECT_EQ(hd.block_size, 1024U);
  EXPECT_TRUE(hd.gdn_v_grouped);
  EXPECT_EQ(hd.weights.size(), 401U);
  ASSERT_EQ(hd.inverse.size(), 1U);
  EXPECT_EQ(hd.inverse[0], "token_embd.weight");
  ASSERT_EQ(hd.signs.size(), 3U);
  EXPECT_EQ(hd.signs[0].width, 5120U);
  EXPECT_EQ(hd.signs[1].width, 6144U);
  EXPECT_EQ(hd.signs[2].width, 17408U);

  // Canonical JSON round-trip preserves Hadamard metadata and sign bits.
  const std::string json_text = spec::ToJson(spec);
  auto reparsed = spec::FromJson(json_text);
  ASSERT_TRUE(reparsed.has_value()) << reparsed.error();
  EXPECT_EQ(*reparsed, spec);

  auto valid = components::ValidateSpec(spec, plan->canonical().tensors);
  ASSERT_TRUE(valid.has_value()) << valid.error();

  auto layout = components::StageLayout(spec, 0, 4096, 64);
  ASSERT_TRUE(layout.has_value()) << layout.error();

  const planner::StepShape shape{
      .segments = {
          planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 64, .outputs = 1}}};
  const components::Bindings bindings{.tensors = plan->canonical().tensors, .state = &*layout};
  auto step = components::BuildStep(spec, 0, shape, bindings);
  ASSERT_TRUE(step.has_value()) << step.error();

  std::size_t fwht_nodes = 0;
  for (const ir::Node& n : step->graph.nodes()) {
    if (n.key == ir::Primitive(ir::Op::kFwht)) ++fwht_nodes;
  }
  EXPECT_GT(fwht_nodes, 100U);

  std::size_t sign_inputs = 0;
  for (const components::StepInput& in : step->inputs) {
    if (in.kind == components::InputKind::kHadamardSigns) ++sign_inputs;
  }
  EXPECT_EQ(sign_inputs, 3U);

  // PTQ1_0 (tensor type 143) remains explicitly refused until PTQ1_0 decode lands.
  const std::string ptq1_path =
      "/mnt/llm/checkpoints/hf/prism-ml/"
      "Ternary-Bonsai-2-27B-gguf@b072e1d3b35a0a630cece372c2127528e0994386/"
      "Ternary-Bonsai-2-27B-PTQ1_0.gguf";
  ASSERT_TRUE(std::filesystem::exists(ptq1_path)) << "Missing /mnt/llm fixture: " << ptq1_path;
  auto ptq1_source = import::ReadGguf(ptq1_path);
  EXPECT_FALSE(ptq1_source.has_value());
  if (!ptq1_source.has_value()) {
    EXPECT_EQ(ptq1_source.error().rule, import::Rule::kUnsupported);
  }
}

}  // namespace
}  // namespace llmp
