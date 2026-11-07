// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Programmatic dependent launch (PDL) ordering of GGML's flash attention
// (label `gpu`; slice X3, docs/rough-edges.md RE-069). GGML lets each
// kernel's successor launch early (launch_dependents first) and has the
// successor wait (griddepcontrol.wait) before it reads its predecessor's
// output. On sm_121 the vector kernel's query loads went through
// ggml_cuda_memcpy_1, whose __restrict__ const source let the compiler emit
// invariant loads and schedule them above the wait (the first column's of two
// at D128 and D256, both columns' at D192). Query rows then read the queries
// before the kernel writing them had finished (Gemma 4 E4B's KV-shared layers,
// where the query's norm/rope launches straight into the attention).
//
// Each case writes the queries, or the keys, with a slow PDL producer
// (SlowPdlCopy: it lets its successor launch, spins, then writes) over bytes
// left zero, runs the attention straight after it, and compares the output
// bit for bit with the same attention run again once the stream drained. The
// vector entry points at every head size they serve (F16 and Q8_0 keys) at one
// to five query rows, and with the keys produced the D256 vector kernel and
// the tensor-core kernels Gemma serves (GQA2, group 8). A positive control
// first shows PDL is active: a kernel that reads before its wait sees the old
// bytes.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "ggml.h"
#include "kernels/ggml/kv_quant.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_ext.h"
#include "providers/cuda/cuda_device_execution.h"
#include "tests/support/pdl_slow_copy.h"

namespace {

using llmp::base::Bytes;
using llmp::kernels::ggml::KernelFailure;
using llmp::kernels::ggml::LaunchContext;
using llmp::kernels::ggml::TensorArena;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
namespace kg = llmp::kernels::ggml;

constexpr std::uint64_t kWorkspace = 64ULL << 20;
// About 2 ms at the GB10's clock: far longer than a warm kernel's launch. A
// kernel's first launch also loads its module (CUDA's lazy loading), which can
// take longer than that, so every kernel runs once before its timed case (X3:
// unwarmed, the first two-row case and the first control read late).
constexpr std::uint64_t kSpinCycles = 4'000'000;

class GgmlPdlOrderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    execution_ = std::move(llmp::providers::cuda::OpenDeviceExecution(0).value());
    stream_ = execution_->CreateStream().value();
    const std::uint64_t workspace = Allocate(kWorkspace);
    auto launch = LaunchContext::Create(0, *execution_, stream_,
                                        {.base = workspace, .size = Bytes(kWorkspace)});
    ASSERT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    launch_ = std::move(*launch);
    arena_ = std::make_unique<TensorArena>(TensorArena::Create(512).value());
  }

  void TearDown() override {
    Finish();
    launch_.reset();
    ASSERT_TRUE(execution_->DestroyStream(stream_).has_value());
    for (void* pointer : device_) EXPECT_EQ(cudaFree(pointer), cudaSuccess);
  }

  void Finish() {
    const auto fence = execution_->Record(stream_).value();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    FenceState state = FenceState::kPending;
    while ((state = execution_->Query(fence).value()) == FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_EQ(state, FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
  }

  std::uint64_t Allocate(std::size_t bytes) {
    void* pointer = nullptr;
    EXPECT_EQ(cudaMalloc(&pointer, std::max<std::size_t>(bytes, 256)), cudaSuccess);
    EXPECT_EQ(cudaMemset(pointer, 0, std::max<std::size_t>(bytes, 256)), cudaSuccess);
    device_.push_back(pointer);
    return reinterpret_cast<std::uintptr_t>(pointer);
  }

  ggml_context* c() const { return arena_->context(); }

  template <typename T>
  ggml_tensor* Place(ggml_tensor* tensor, const std::vector<T>& data = {}) {
    TensorArena::Bind(tensor, Allocate(ggml_nbytes(tensor)));
    if (!data.empty()) {
      EXPECT_EQ(data.size() * sizeof(T), ggml_nbytes(tensor));
      EXPECT_EQ(cudaMemcpy(tensor->data, data.data(), ggml_nbytes(tensor), cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return tensor;
  }

  std::vector<float> Download(const ggml_tensor* tensor) {
    Finish();
    std::vector<float> values(ggml_nbytes(tensor) / sizeof(float));
    EXPECT_EQ(cudaMemcpy(values.data(), tensor->data, ggml_nbytes(tensor), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return values;
  }

  // What a case's slow producer writes.
  enum class Produced : std::uint8_t { kQueries, kKeys };

  struct Shape {
    std::int64_t d = 256, rows = 4, heads = 4, kv_heads = 2, cells = 256;
    ggml_type kv = GGML_TYPE_F16;  // K's and V's encoding
    Produced produced = Produced::kQueries;
  };

  // One case: every cell visible, the queries (or the keys) written by a
  // slow PDL producer straight before the attention, which must equal the
  // same attention rerun once the stream drained. Returns the number of query
  // rows that differ (each also a failure).
  int Case(const Shape& s,
           const std::function<std::expected<void, KernelFailure>(LaunchContext&, ggml_tensor*)>&
               attention,
           const std::function<bool(const ggml_tensor*)>& accepts, const std::string& what) {
    std::vector<float> q_values(static_cast<std::size_t>(s.d * s.rows * s.heads));
    for (std::size_t i = 0; i < q_values.size(); ++i)
      q_values[i] = static_cast<float>(static_cast<int>((i * 37) % 97) - 48) / 32.0f;
    std::vector<float> kv_values(static_cast<std::size_t>(s.d * s.cells * s.kv_heads));
    for (std::size_t i = 0; i < kv_values.size(); ++i)
      kv_values[i] = static_cast<float>(static_cast<int>((i * 53) % 89) - 44) / 64.0f;
    std::vector<std::uint8_t> kv(ggml_row_size(s.kv, s.d) *
                                 static_cast<std::size_t>(s.cells * s.kv_heads));
    if (s.kv == GGML_TYPE_F16) {
      for (std::size_t i = 0; i < kv_values.size(); ++i) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(kv_values[i]);
        std::memcpy(kv.data() + i * sizeof h, &h, sizeof h);
      }
    } else {
      ggml_quantize_chunk(s.kv, kv_values.data(), kv.data(), 0, s.cells * s.kv_heads, s.d, nullptr);
    }
    std::vector<ggml_fp16_t> mask(static_cast<std::size_t>(s.cells * 32), ggml_fp32_to_fp16(0.0f));
    const bool keys = s.produced == Produced::kKeys;
    auto* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, s.d, s.rows, s.heads),
                    keys ? q_values : std::vector<float>{});  // zero until produced
    auto* k = Place(ggml_new_tensor_3d(c(), s.kv, s.d, s.cells, s.kv_heads),
                    keys ? std::vector<std::uint8_t>{} : kv);
    auto* v = Place(ggml_new_tensor_3d(c(), s.kv, s.d, s.cells, s.kv_heads), kv);
    auto* m = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, s.cells, 32), mask);
    ggml_tensor* source =
        keys ? Place(ggml_new_tensor_3d(c(), s.kv, s.d, s.cells, s.kv_heads), kv)
             : Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, s.d, s.rows, s.heads), q_values);
    auto* node = ggml_flash_attn_ext(c(), q, k, v, m, 0.125f, 0.0f, 0.0f);
    ggml_prec_set_acc(node, GGML_PREC_F32);
    Place<float>(node);
    EXPECT_TRUE(accepts(node)) << what << " is not this entry point's";
    if (!accepts(node)) return 0;
    // Warm: the attention's module loaded before the timed launch.
    EXPECT_TRUE(attention(*launch_, node).has_value()) << what << ": warm-up";
    Finish();
    const auto produced =
        llmp::test_support::SlowPdlCopy(*launch_, source, keys ? k : q, kSpinCycles);
    EXPECT_TRUE(produced.has_value()) << produced.error().detail;
    const auto raced = attention(*launch_, node);
    EXPECT_TRUE(raced.has_value()) << what << ": " << (raced ? "" : raced.error().detail);
    const std::vector<float> after_producer = Download(node);
    const auto settled = attention(*launch_, node);
    EXPECT_TRUE(settled.has_value()) << what << ": " << (settled ? "" : settled.error().detail);
    const std::vector<float> want = Download(node);
    EXPECT_EQ(after_producer.size(), want.size());
    if (!produced || !raced || !settled || after_producer.size() != want.size()) return 0;
    // The output is [D, heads, rows]: name each row that differs.
    int differing = 0;
    for (std::int64_t r = 0; r < s.rows; ++r) {
      const auto at = static_cast<std::ptrdiff_t>(r * s.d * s.heads);
      const auto n = static_cast<std::ptrdiff_t>(s.d * s.heads);
      const bool same = std::equal(after_producer.begin() + at, after_producer.begin() + at + n,
                                   want.begin() + at);
      differing += same ? 0 : 1;
      EXPECT_TRUE(same) << what << ": query row " << r << " read its "
                        << (keys ? "keys" : "queries") << " before their producer finished";
    }
    return differing;
  }

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_;
  std::vector<void*> device_;
  std::unique_ptr<LaunchContext> launch_;
  std::unique_ptr<TensorArena> arena_;
};

// The positive control: a kernel that reads before its wait, after the slow
// producer, must see the old bytes. Otherwise PDL is not letting kernels start
// early on this host, and the cases below guard nothing.
TEST_F(GgmlPdlOrderTest, AnEarlyReaderSeesTheOldBytesSoPdlIsActive) {
  constexpr std::int64_t kWords = 4096;
  std::vector<float> values(kWords);
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i + 1);
  auto* source = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kWords), values);
  auto* middle = Place<float>(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kWords));  // zero
  auto* read = Place<float>(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kWords));
  // Warm both kernels (their modules load at first launch), then reset.
  ASSERT_TRUE(llmp::test_support::SlowPdlCopy(*launch_, read, read, 0).has_value());
  ASSERT_TRUE(llmp::test_support::EarlyPdlCopy(*launch_, read, read).has_value());
  Finish();
  ASSERT_TRUE(llmp::test_support::SlowPdlCopy(*launch_, source, middle, kSpinCycles).has_value());
  ASSERT_TRUE(llmp::test_support::EarlyPdlCopy(*launch_, middle, read).has_value());
  const std::vector<float> got = Download(read);
  EXPECT_EQ(Download(middle), values);
  const auto old = std::ranges::count(got, 0.0f);
  std::printf("early reader: %lld of %lld words read before the producer wrote them\n",
              static_cast<long long>(old), static_cast<long long>(kWords));
  EXPECT_GT(old, 0) << "PDL did not let the reader start before its producer finished";
}

// Each vector entry point at every head size it serves, at one to five query
// rows (two query columns a block from two rows), F16 keys and the quantized
// ones; then the tensor-core kernels with the keys produced (their K/V loads).
TEST_F(GgmlPdlOrderTest, VectorAttentionReadsItsQueriesOnlyAfterTheirProducerFinishes) {
  int differing = 0;
  for (const std::int64_t rows : {1, 2, 3, 4, 5}) {
    differing += Case(
        {.d = 256, .rows = rows}, kg::FlashAttnVec256,
        [](const ggml_tensor* n) { return kg::CheckFlashAttnVec256(n).has_value(); },
        std::format("D256 vector attention, {} rows", rows));
    differing += Case(
        {.d = 64, .rows = rows}, kg::FlashAttnVec,
        [](const ggml_tensor* n) { return kg::CheckFlashAttnVec(n).has_value(); },
        std::format("D64 vector attention, {} rows", rows));
    for (const std::int64_t d : {64, 128, 192}) {
      differing += Case(
          {.d = d, .rows = rows}, kg::FlashAttnVecCommon,
          [](const ggml_tensor* n) { return kg::CheckFlashAttnVecCommon(n).has_value(); },
          std::format("D{} common vector attention, {} rows", d, rows));
    }
    for (const std::int64_t d : {64, 128, 256}) {
      differing += Case(
          {.d = d, .rows = rows, .kv = GGML_TYPE_Q8_0}, kg::FlashAttnVecQuant,
          [](const ggml_tensor* n) { return kg::CheckFlashAttnVecQuant(n).has_value(); },
          std::format("D{} Q8_0 vector attention, {} rows", d, rows));
    }
  }
  std::printf("vector attention: %d query rows read early\n", differing);
}

TEST_F(GgmlPdlOrderTest, AttentionReadsItsKeysOnlyAfterTheirProducerFinishes) {
  int differing = 0;
  for (const std::int64_t rows : {1, 2, 4, 16}) {
    differing += Case(
        {.d = 256, .rows = rows, .produced = Produced::kKeys}, kg::FlashAttnVec256,
        [](const ggml_tensor* n) { return kg::CheckFlashAttnVec256(n).has_value(); },
        std::format("D256 vector attention, {} rows, keys produced", rows));
    differing += Case(
        {.d = 256, .rows = rows, .produced = Produced::kKeys}, kg::FlashAttnMmaGqa2,
        [](const ggml_tensor* n) { return kg::CheckFlashAttnMmaGqa2(n).has_value(); },
        std::format("D256 GQA2 tensor-core attention, {} rows, keys produced", rows));
    differing += Case(
        {.d = 256, .rows = rows, .heads = 8, .kv_heads = 1, .produced = Produced::kKeys},
        [](LaunchContext& l, ggml_tensor* n) { return kg::FlashAttnMma(l, n); },
        [](const ggml_tensor* n) { return kg::CheckFlashAttnMma(n).has_value(); },
        std::format("D256 group-8 tensor-core attention, {} rows, keys produced", rows));
  }
  std::printf("attention, keys produced: %d query rows read early\n", differing);
}

}  // namespace
