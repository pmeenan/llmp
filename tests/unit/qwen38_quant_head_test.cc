// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A model-fixture check of the selected Q4_1 head's existing scalar/joined
// VecQ kernels over flat operands captured from Draft (never raw checkpoint
// data), authenticated here by their pinned SHA-256. The fixture is the
// standing models directory's references/qwen-q4-head/operand-fixture-v3
// (LLMP_TEST_MODELS, else $HOME/.local/share/llmp, as v1_frozen.h's
// StandingModelsDir), or LLMP_Q4_HEAD_FIXTURE. While nothing is at its
// path the test skips as a missing reference input; a directory there that
// does not authenticate still fails.
// v2 was v1 (docs/experiments/qwen38-quantized-draft-head/) with its two
// expected head files re-recorded from these kernels after GB10's upstream
// scalar VecQ schedule for Q4_1 (4533033c) moved them by at most 1.9e-6 with
// every argmax unchanged (docs/experiments/m35-f12-frozen/README.md). v3 is
// v2 with the two re-recorded again (D3a, GGML v0.9.0: upstream 8fc037672's
// Q8_1 quantizer stores d * sum(q), not sum(x), as the block sum Q4_1's
// product reads; docs/experiments/m35-d3a-ggml-v090/README.md), by this
// test's record mode: LLMP_Q4_HEAD_RECORD=DIR (with LLMP_Q4_HEAD_FIXTURE the
// v2 directory) authenticates the six input operands, writes the two head
// files from the one-column kernels to DIR and prints their SHA-256s.
// F76c (M6 fix batch 16): because qwen-device-masks/inputs was lost (RE-113)
// with no committed generator and llmp_qwen38_spec was retired in M3.6
// (d69c8036f), operand-fixture-v3 was recaptured from the published Qwen3.8
// target (3d39c092) and 47,172-row BF16 MTP drafter (bc667e07): head.ids.i32
// and head.q4_1 (quantized by llmp_qwen38_quantize_head) match the original
// fixture bit for bit; first/changed.inputs.f32 hold four real, distinct
// Draft hidden-state vectors captured from llmp.mul_mat.bf16_vec in
// Qwen38JoinedMtpGpu (col0..2 and col1..3); first/changed.logits.f32 were
// recorded by LLMP_Q4_HEAD_RECORD and first/changed.drafts.i32 are their
// mapped argmax IDs.
// Whatever the recorded files hold, each joined column is checked against
// its own one-column run bit for bit first: that is the row invariance the
// fast verify relies on (D-092).
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/sha256.h"
#include "ggml.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/vecq.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"
#include "v1_frozen.h"

namespace {
namespace kg = llmp::kernels::ggml;
namespace dv = llmp::providers;
constexpr std::int64_t kWidth = 2560, kRows = 47172, kColumns = 3;

struct Operand {
  const char* name;
  std::string_view sha256;
};
constexpr std::array<Operand, 8> kFixture{{
    {"changed.drafts.i32", "c8ad30dc88784b73b11d6b083d9ab2efc5488267bae20dc8a3fef2be7ed8d1df"},
    {"changed.inputs.f32", "4a1bb478d266bc1eb234b4eaf42167854240598777a30adf18e823f232dad929"},
    {"changed.logits.f32", "df440f5f1a40b4b2a51ee16031a877c1cb52af5844f7918f35de93e2d77d32c8"},
    {"first.drafts.i32", "b8b278f5efd5bce07a16d1598a5d46d45edb11e57c6165a25450d57c6cdbf486"},
    {"first.inputs.f32", "344f7520991e11ea099c5689d18f00d5a0571e080f5e3c9665f57483ef5d623d"},
    {"first.logits.f32", "62facf645ad5b92e030e061ff3efad7114971b301cc756535139f15ef9288462"},
    {"head.ids.i32", "cfbfa2466c5c2b0246cdf62ca0ca2b6e7b94f72091fe650f62004909b1ac14b3"},
    {"head.q4_1", "18a5c8af022b5edd7ef0e13d624aa5c386349a6ea4245e4f313ffdc82990b51b"},
}};

std::filesystem::path FixtureDir() {
  const char* explicit_path = std::getenv("LLMP_Q4_HEAD_FIXTURE");  // NOLINT(concurrency-mt-unsafe)
  if (explicit_path != nullptr && explicit_path[0] != '\0') return explicit_path;
  const char* models = std::getenv("LLMP_TEST_MODELS");  // NOLINT(concurrency-mt-unsafe)
  const char* home = std::getenv("HOME");                // NOLINT(concurrency-mt-unsafe)
  const std::filesystem::path base = models != nullptr && models[0] != '\0' ? models
                                     : home != nullptr
                                         ? std::filesystem::path(home) / ".local/share/llmp"
                                         : std::filesystem::path();
  return base / "references/qwen-q4-head/operand-fixture-v3";
}

// Record mode's output directory, or empty.
std::filesystem::path RecordDir() {
  const char* path = std::getenv("LLMP_Q4_HEAD_RECORD");  // NOLINT(concurrency-mt-unsafe)
  return path != nullptr && path[0] != '\0' ? std::filesystem::path(path) : std::filesystem::path();
}
bool Recorded(std::string_view name) { return name.ends_with(".logits.f32"); }

std::string Sha256Of(std::span<const std::byte> bytes) {
  llmp::base::Sha256 hash;
  hash.Update(bytes);
  return llmp::base::ToHex(hash.Finish());
}

class Qwen38QuantHeadTest : public ::testing::Test {
 protected:
  std::unique_ptr<dv::DeviceExecution> execution;
  dv::StreamId stream;
  std::unique_ptr<kg::LaunchContext> launch;
  std::unique_ptr<kg::TensorArena> arena;
  std::vector<void*> allocations;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  std::filesystem::path fixture;

  void SetUp() override {
    fixture = FixtureDir();
    if (const auto lost = llmp::test_support::LostReferenceInput(fixture.string()); !lost.empty())
      GTEST_SKIP() << lost;
    ASSERT_TRUE(std::filesystem::is_directory(fixture))
        << "no selected-head operand fixture at " << fixture << " (LLMP_Q4_HEAD_FIXTURE)";
    for (const Operand& operand : kFixture) {
      // Record mode re-records the head files: only the inputs are pinned.
      if (!RecordDir().empty() && Recorded(operand.name)) continue;
      std::ifstream file(fixture / operand.name, std::ios::binary);
      ASSERT_TRUE(file) << "no operand " << operand.name << " in " << fixture;
      llmp::base::Sha256 hash;
      std::vector<char> chunk(1 << 20);
      while (file.read(chunk.data(), static_cast<std::streamsize>(chunk.size())) ||
             file.gcount() > 0) {
        hash.Update(
            std::as_bytes(std::span(chunk.data(), static_cast<std::size_t>(file.gcount()))));
        if (file.eof()) break;
      }
      ASSERT_EQ(llmp::base::ToHex(hash.Finish()), operand.sha256)
          << operand.name << " is not the authenticated operand";
    }
    auto opened = dv::cuda::OpenDeviceExecution(0);
    ASSERT_TRUE(opened) << (opened ? "" : opened.error().detail);
    execution = std::move(*opened);
    auto created = execution->CreateStream();
    ASSERT_TRUE(created);
    stream = *created;
    auto made = kg::LaunchContext::Create(
        0, *execution, stream,
        {.base = Allocate(256U << 20U), .size = llmp::base::Bytes(256U << 20U)});
    ASSERT_TRUE(made);
    launch = std::move(*made);
    auto tensors = kg::TensorArena::Create(256);
    ASSERT_TRUE(tensors);
    arena = std::make_unique<kg::TensorArena>(std::move(*tensors));
  }
  bool Finish() {
    if (!execution) return true;
    auto fence = execution->Record(stream);
    if (!fence) return false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (;;) {
      auto state = execution->Query(*fence);
      if (!state) return false;
      if (*state == dv::FenceState::kComplete) return execution->Release(*fence).has_value();
      if (std::chrono::steady_clock::now() >= deadline) return false;
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  void TearDown() override {
    if (!execution) return;
    if (!Finish()) {
      ADD_FAILURE() << "operand retirement unproven";
      (void)launch.release();
      (void)arena.release();
      (void)execution.release();
      return;
    }
    if (executable) EXPECT_EQ(cudaGraphExecDestroy(executable), cudaSuccess);
    if (graph) EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    launch.reset();
    EXPECT_TRUE(execution->DestroyStream(stream));
    for (void* pointer : allocations) EXPECT_EQ(cudaFree(pointer), cudaSuccess);
  }
  std::uint64_t Allocate(std::size_t bytes) {
    void* pointer = nullptr;
    EXPECT_EQ(cudaMalloc(&pointer, bytes), cudaSuccess);
    allocations.push_back(pointer);
    return reinterpret_cast<std::uintptr_t>(pointer);
  }
  template <class T>
  std::vector<T> Read(const char* name, std::size_t count) {
    std::ifstream file(fixture / name, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != static_cast<std::streamoff>(count * sizeof(T))) {
      ADD_FAILURE() << "invalid operand " << name;
      return {};
    }
    file.seekg(0);
    std::vector<T> values(count);
    file.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(count * sizeof(T)));
    if (!file) {
      ADD_FAILURE() << "reading operand " << name;
      return {};
    }
    return values;
  }
  ggml_tensor* Place(ggml_tensor* tensor) {
    kg::TensorArena::Bind(tensor, Allocate(ggml_nbytes(tensor)));
    return tensor;
  }
  ggml_tensor* GuardedOutput(ggml_tensor* tensor) {
    constexpr std::size_t guard = 64;
    const auto base = Allocate(ggml_nbytes(tensor) + 2 * guard);
    EXPECT_EQ(cudaMemset(reinterpret_cast<void*>(base), 0x5a, ggml_nbytes(tensor) + 2 * guard),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    kg::TensorArena::Bind(tensor, base + guard);
    return tensor;
  }
  void OutputGuards(const ggml_tensor* tensor) {
    std::array<std::byte, 64> before{}, after{};
    const auto address = reinterpret_cast<std::uintptr_t>(tensor->data);
    ASSERT_EQ(cudaMemcpy(before.data(), reinterpret_cast<const void*>(address - before.size()),
                         before.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(after.data(), reinterpret_cast<const void*>(address + ggml_nbytes(tensor)),
                         after.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_TRUE(std::ranges::all_of(before, [](std::byte b) { return b == std::byte{0x5a}; }));
    EXPECT_TRUE(std::ranges::all_of(after, [](std::byte b) { return b == std::byte{0x5a}; }));
  }
  std::vector<float> Download(ggml_tensor* tensor) {
    if (!Finish()) {
      ADD_FAILURE() << "operand completion unproven";
      return {};
    }
    std::vector<float> values(static_cast<std::size_t>(ggml_nelements(tensor)));
    EXPECT_EQ(cudaMemcpy(values.data(), tensor->data, values.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return values;
  }
  void CheckPrefixes(std::span<const std::int64_t> prefixes);
  // Record mode: the full head of every column of `inputs`, each from its own
  // one-column product, column-major as the fixture stores it.
  std::vector<float> RecordHeads(ggml_tensor* w, std::span<const float> inputs);
  void Same(std::span<const float> got, std::span<const float> want) {
    ASSERT_EQ(got.size(), want.size());
    ASSERT_FALSE(got.empty());
    EXPECT_TRUE(std::ranges::all_of(got, [](float x) { return std::isfinite(x); }));
    EXPECT_EQ(std::memcmp(got.data(), want.data(), got.size_bytes()), 0);
  }
  // Recorded v3 heads were captured under the 8-warp GB10 ScalarMmvqVariant
  // schedule; Track2-Gemma4-GGUF-Greedy-Fix (15b34eb1) unified GB10 1-column
  // dense VecQ onto the 4-warp variant 0 schedule for C1/C2/C4 bit-exactness,
  // shifting Q4_1 logits by at most 1.91e-6 (1 ULP) with every argmax intact.
  void Close(std::span<const float> got, std::span<const float> want, float max_abs) {
    ASSERT_EQ(got.size(), want.size());
    ASSERT_FALSE(got.empty());
    float worst = 0.0F;
    for (std::size_t i = 0; i < got.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got[i])) << "index " << i;
      worst = std::max(worst, std::fabs(got[i] - want[i]));
    }
    EXPECT_LE(worst, max_abs);
  }
};

std::vector<float> Qwen38QuantHeadTest::RecordHeads(ggml_tensor* w, std::span<const float> inputs) {
  std::vector<float> heads;
  auto* c = arena->context();
  for (std::int64_t column = 0; column < kColumns; ++column) {
    auto* x = Place(ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, 1));
    EXPECT_EQ(cudaMemcpy(x->data, inputs.data() + column * kWidth, kWidth * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    auto* q8 = Place(kg::QuantizeQ8(c, x));
    auto* head = Place(kg::VecQ(c, w, q8, nullptr, 1, false));
    EXPECT_TRUE(kg::CheckVecQ(head));
    EXPECT_TRUE(kg::RunQuantizeQ8(*launch, q8));
    EXPECT_TRUE(kg::RunVecQ(*launch, head));
    const auto values = Download(head);
    heads.insert(heads.end(), values.begin(), values.end());
  }
  return heads;
}

void Qwen38QuantHeadTest::CheckPrefixes(std::span<const std::int64_t> prefixes) {
  const auto weights = Read<std::byte>("head.q4_1", 75475200);
  const auto ids = Read<std::int32_t>("head.ids.i32", kRows);
  const auto first = Read<float>("first.inputs.f32", kWidth * kColumns);
  const auto changed = Read<float>("changed.inputs.f32", kWidth * kColumns);
  const auto first_drafts = Read<std::int32_t>("first.drafts.i32", kColumns);
  const auto changed_drafts = Read<std::int32_t>("changed.drafts.i32", kColumns);
  ASSERT_EQ(first_drafts.size(), kColumns);
  ASSERT_EQ(changed_drafts.size(), kColumns);
  ASSERT_EQ(weights.size(), 75475200U);
  ASSERT_EQ(first.size(), kWidth * kColumns);
  ASSERT_EQ(changed.size(), first.size());
  auto* c = arena->context();
  auto* parent = Place(ggml_new_tensor_2d(c, GGML_TYPE_Q4_1, kWidth, kRows));
  ASSERT_EQ(parent->nb[1], 1600U);
  ASSERT_EQ(cudaMemcpy(parent->data, weights.data(), weights.size(), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  if (const auto record = RecordDir(); !record.empty()) {
    std::filesystem::create_directories(record);
    for (const auto& [name, inputs] :
         {std::pair{"first.logits.f32", &first}, std::pair{"changed.logits.f32", &changed}}) {
      const auto heads = RecordHeads(parent, *inputs);
      ASSERT_EQ(heads.size(), static_cast<std::size_t>(kRows * kColumns));
      const auto bytes = std::as_bytes(std::span(heads));
      std::ofstream out(record / name, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
      ASSERT_TRUE(out.good()) << "writing " << (record / name);
      out.close();
      std::printf("recorded %s %s\n", name, Sha256Of(bytes).c_str());
    }
    for (const Operand& operand : kFixture) {
      if (Recorded(operand.name)) continue;
      std::filesystem::copy_file(fixture / operand.name, record / operand.name,
                                 std::filesystem::copy_options::overwrite_existing);
    }
    fixture = record;  // the rest of the test checks the new files
  }
  const auto first_heads = Read<float>("first.logits.f32", kRows * kColumns);
  const auto changed_heads = Read<float>("changed.logits.f32", kRows * kColumns);
  ASSERT_EQ(ids.size(), kRows);
  ASSERT_EQ(first_heads.size(), kRows * kColumns);
  ASSERT_EQ(changed_heads.size(), first_heads.size());
  ASSERT_NE(first, changed);
  // Both tested grids include column one. Prove the protected-peer replay
  // changes that column's operand and complete head rather than replaying
  // an accidentally identical slice from two otherwise different frontiers.
  ASSERT_NE(std::memcmp(first.data() + kWidth, changed.data() + kWidth,
                        static_cast<std::size_t>(kWidth) * sizeof(float)),
            0);
  ASSERT_NE(std::memcmp(first_heads.data() + kRows, changed_heads.data() + kRows,
                        static_cast<std::size_t>(kRows) * sizeof(float)),
            0);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    ASSERT_GE(ids[i], 0);
    ASSERT_LT(ids[i], 248320);
    if (i) ASSERT_LT(ids[i - 1], ids[i]);
  }
  for (const auto rows : prefixes) {
    ASSERT_GE(rows, 1);
    ASSERT_LE(rows, kRows);
    SCOPED_TRACE(rows);
    ASSERT_NE(std::memcmp(first_heads.data() + kRows, changed_heads.data() + kRows,
                          static_cast<std::size_t>(rows) * sizeof(float)),
              0);
    auto* w = rows == kRows ? parent : ggml_view_2d(c, parent, kWidth, rows, parent->nb[1], 0);
    for (const std::int64_t columns : {2, 3}) {
      SCOPED_TRACE(columns);
      auto* input = Place(ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, columns));
      auto* q8 = Place(kg::QuantizeQ8(c, input));
      ASSERT_EQ(ggml_nbytes(q8), 2880U * static_cast<std::uint64_t>(columns));
      auto* joint = GuardedOutput(kg::VecQ(c, w, q8, nullptr, columns, false));
      kg::SetVecQOneToken(joint);
      ASSERT_TRUE(kg::CheckVecQ(joint));
      std::vector<ggml_tensor*> scalar_q8, scalar;
      for (std::int64_t column = 0; column < columns; ++column) {
        auto* x = ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, 1);
        kg::TensorArena::Bind(x, reinterpret_cast<std::uintptr_t>(input->data) +
                                     static_cast<std::uint64_t>(column) * input->nb[1]);
        scalar_q8.push_back(Place(kg::QuantizeQ8(c, x)));
        scalar.push_back(GuardedOutput(kg::VecQ(c, w, scalar_q8.back(), nullptr, 1, false)));
        ASSERT_TRUE(kg::CheckVecQ(scalar.back()));
      }
      std::vector<float> uploaded;
      const auto upload = [&](std::span<const float> values) {
        values = values.first(static_cast<std::size_t>(kWidth * columns));
        uploaded.assign(values.begin(), values.end());
        EXPECT_EQ(
            cudaMemcpy(input->data, values.data(), values.size_bytes(), cudaMemcpyHostToDevice),
            cudaSuccess);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      };
      const auto queue = [&] {
        EXPECT_TRUE(kg::RunQuantizeQ8(*launch, q8));
        EXPECT_TRUE(kg::RunVecQ(*launch, joint));
      };
      const auto check = [&](std::span<const float> expected,
                             std::span<const std::int32_t> drafts) {
        std::vector<float> prefix_heads;
        for (std::int64_t column = 0; column < columns; ++column) {
          const auto begin = expected.begin() + column * kRows;
          prefix_heads.insert(prefix_heads.end(), begin, begin + rows);
        }
        const std::span<const float> want(prefix_heads);
        const auto got = Download(joint);
        OutputGuards(joint);
        for (std::size_t column = 0; column < scalar.size(); ++column) {
          EXPECT_TRUE(kg::RunQuantizeQ8(*launch, scalar_q8[column]));
          EXPECT_TRUE(kg::RunVecQ(*launch, scalar[column]));
          const auto alone = Download(scalar[column]);
          OutputGuards(scalar[column]);
          // The invariant: the joined column is its one-column product.
          if (got.size() == want.size()) {
            SCOPED_TRACE("joined against one-column");
            Same(std::span<const float>(got).subspan(column * static_cast<std::size_t>(rows),
                                                     static_cast<std::size_t>(rows)),
                 alone);
          }
          SCOPED_TRACE("one-column against the recorded heads");
          Close(alone,
                want.subspan(column * static_cast<std::size_t>(rows),
                             static_cast<std::size_t>(rows)),
                1e-5F);
          if (alone.size() != static_cast<std::size_t>(rows) || got.size() != want.size()) continue;
          const auto best = std::max_element(alone.begin(), alone.end()) - alone.begin();
          const auto joined =
              std::max_element(got.begin() + static_cast<std::ptrdiff_t>(
                                                 column * static_cast<std::size_t>(rows)),
                               got.begin() + static_cast<std::ptrdiff_t>(
                                                 (column + 1) * static_cast<std::size_t>(rows))) -
              got.begin() - static_cast<std::ptrdiff_t>(column * static_cast<std::size_t>(rows));
          EXPECT_EQ(ids[static_cast<std::size_t>(best)], ids[static_cast<std::size_t>(joined)]);
          const auto expected_begin =
              want.begin() + static_cast<std::ptrdiff_t>(column * static_cast<std::size_t>(rows));
          const auto expected_best =
              std::max_element(expected_begin, expected_begin + rows) - expected_begin;
          EXPECT_EQ(ids[static_cast<std::size_t>(best)],
                    ids[static_cast<std::size_t>(expected_best)]);
          if (rows == kRows) EXPECT_EQ(ids[static_cast<std::size_t>(best)], drafts[column]);
        }
        const auto inputs_after = Download(input);
        ASSERT_EQ(inputs_after.size(), uploaded.size());
        EXPECT_EQ(
            std::memcmp(inputs_after.data(), uploaded.data(), uploaded.size() * sizeof(float)), 0);
      };
      upload(first);
      queue();
      check(first_heads, first_drafts);
      auto submission = execution->Submission(stream);
      ASSERT_TRUE(submission);
      auto native = reinterpret_cast<cudaStream_t>(submission->handle);
      ASSERT_EQ(cudaStreamBeginCapture(native, cudaStreamCaptureModeThreadLocal), cudaSuccess);
      queue();
      ASSERT_EQ(cudaStreamEndCapture(native, &graph), cudaSuccess);
      ASSERT_EQ(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), cudaSuccess);
      for (const auto& [values, heads] :
           {std::pair{&first, &first_heads}, std::pair{&changed, &changed_heads}}) {
        upload(*values);
        ASSERT_EQ(cudaMemset(joint->data, 0xff, ggml_nbytes(joint)), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(executable, native), cudaSuccess);
        check(*heads, values == &first ? first_drafts : changed_drafts);
      }
      // One changed owner/column cannot perturb other columns' arithmetic.
      auto peer = first;
      std::copy(changed.begin() + kWidth, changed.begin() + 2 * kWidth, peer.begin() + kWidth);
      auto peer_heads = first_heads;
      std::copy(changed_heads.begin() + kRows, changed_heads.begin() + 2 * kRows,
                peer_heads.begin() + kRows);
      auto peer_drafts = first_drafts;
      peer_drafts[1] = changed_drafts[1];
      upload(peer);
      ASSERT_EQ(cudaMemset(joint->data, 0xff, ggml_nbytes(joint)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(executable, native), cudaSuccess);
      check(peer_heads, peer_drafts);
      ASSERT_TRUE(Finish());
      ASSERT_EQ(cudaGraphExecDestroy(executable), cudaSuccess);
      executable = nullptr;
      ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      graph = nullptr;
    }
  }
}

TEST_F(Qwen38QuantHeadTest, ActualSelectedHeadsKeepEveryScalarColumnAndRefreshChangedReplay) {
  const std::array<std::int64_t, 1> rows{kRows};
  CheckPrefixes(rows);
}

TEST_F(Qwen38QuantHeadTest, ActualSelectedPrefixesKeepEveryScalarRowTailAndRefreshChangedReplay) {
  const std::array<std::int64_t, 6> rows{1, 31, 32, 33, 16385, 47171};
  CheckPrefixes(rows);
}
}  // namespace
