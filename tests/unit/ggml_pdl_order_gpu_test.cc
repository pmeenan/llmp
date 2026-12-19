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
#include <cmath>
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
#include "checked.h"
#include "ggml.h"
#include "kernels/decode/i16_products.h"
#include "kernels/decode/products.h"
#include "kernels/ggml/kv_quant.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_ext.h"
#include "providers/cuda/cuda_device_execution.h"
#include "tests/support/pdl_slow_copy.h"

using llmp::test_support::Checked;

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
// A positive control's producer waits for its early reader's arrival
// (test_support::EarlyPdlCopy's gate) up to about a second, so whether the
// reader started early no longer depends on GPU time-slicing with other
// processes (F72: under another process's GPU work the fixed spin above ran
// out, its cycles counting on while switched out, before the reader ran).
constexpr std::uint64_t kGateCycles = 2'000'000'000;

class GgmlPdlOrderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    execution_ = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    const std::uint64_t workspace = Allocate(kWorkspace);
    auto launch = LaunchContext::Create(0, *execution_, stream_,
                                        {.base = workspace, .size = Bytes(kWorkspace)});
    ASSERT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    launch_ = std::move(*launch);
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(512)));
  }

  void TearDown() override {
    Finish();
    launch_.reset();
    ASSERT_TRUE(execution_->DestroyStream(stream_).has_value());
    for (void* pointer : device_) EXPECT_EQ(cudaFree(pointer), cudaSuccess);
  }

  void Finish() {
    const auto fence = Checked(execution_->Record(stream_));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    FenceState state = FenceState::kPending;
    while ((state = Checked(execution_->Query(fence))) == FenceState::kPending &&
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
    EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    device_.push_back(pointer);
    return reinterpret_cast<std::uintptr_t>(pointer);
  }

  ggml_context* c() const { return arena_->context(); }

  // A zeroed device word for a positive control's gate.
  std::uint32_t* Gate() { return reinterpret_cast<std::uint32_t*>(Allocate(4)); }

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
    bool q16 = false;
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
    std::vector<ggml_fp16_t> mask(static_cast<std::size_t>(s.cells * ((s.rows + 31) / 32 * 32)),
                                  ggml_fp32_to_fp16(0.0f));
    const bool keys = s.produced == Produced::kKeys;
    std::vector<ggml_fp16_t> q_halves(q_values.size());
    std::transform(q_values.begin(), q_values.end(), q_halves.begin(), ggml_fp32_to_fp16);
    auto* q = s.q16 ? Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, s.d, s.rows, s.heads),
                            keys ? q_halves : std::vector<ggml_fp16_t>{})
                    : Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, s.d, s.rows, s.heads),
                            keys ? q_values : std::vector<float>{});  // zero until produced
    auto* k = Place(ggml_new_tensor_3d(c(), s.kv, s.d, s.cells, s.kv_heads),
                    keys ? std::vector<std::uint8_t>{} : kv);
    auto* v = Place(ggml_new_tensor_3d(c(), s.kv, s.d, s.cells, s.kv_heads), kv);
    auto* m = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, s.cells, (s.rows + 31) / 32 * 32), mask);
    ggml_tensor* source =
        keys    ? Place(ggml_new_tensor_3d(c(), s.kv, s.d, s.cells, s.kv_heads), kv)
        : s.q16 ? Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, s.d, s.rows, s.heads), q_halves)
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
  auto* gate = Gate();
  ASSERT_TRUE(
      llmp::test_support::SlowPdlCopy(*launch_, source, middle, kGateCycles, gate).has_value());
  ASSERT_TRUE(llmp::test_support::EarlyPdlCopy(*launch_, middle, read, gate).has_value());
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

TEST_F(GgmlPdlOrderTest, D512TensorCoreAttentionWaitsForQueriesAndKeys) {
  for (const bool q16 : {false, true}) {
    for (const Produced produced : {Produced::kQueries, Produced::kKeys}) {
      for (const std::int64_t rows : {1, 9, 33}) {
        EXPECT_EQ(Case(
                      {.d = 512,
                       .rows = rows,
                       .heads = 16,
                       .kv_heads = 2,
                       .cells = 768,
                       .produced = produced,
                       .q16 = q16},
                      [](LaunchContext& l, ggml_tensor* n) { return kg::FlashAttnMma(l, n); },
                      [](const ggml_tensor* n) { return kg::CheckFlashAttnMma(n).has_value(); },
                      std::format("D512 {} query rows{}, {} produced", q16 ? "F16" : "F32", rows,
                                  produced == Produced::kQueries ? "queries" : "keys")),
                  0);
      }
    }
  }
}

// Exercise the public decode module, rather than a copied CUDA implementation.
// Older-architecture ordinary-launch coverage belongs to decode_gpu_test.
TEST_F(GgmlPdlOrderTest, Q8VectorWaitsForProducedInputsAndWeightsInGraphsAndStreams) {
  namespace de = llmp::kernels::decode;
  namespace fm = llmp::format;
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, 0), cudaSuccess);
  if (properties.major < 9)
    GTEST_SKIP() << "PDL stress requires sm90+; ordinary decoder tests cover fallback";
  const auto native = execution_->Submission(stream_);
  ASSERT_TRUE(native.has_value());
  auto stream = static_cast<cudaStream_t>(native->handle);

  // An even N makes packed Q8 bytes a whole number of four-byte words,
  // including K=32, as required by SlowPdlCopy.
  constexpr std::uint64_t n = 20, first = 3, outputs = 11, guard = 16, y_stride = 16;
  for (const std::uint64_t k : {32U, 160U, 2816U}) {
    for (const std::uint64_t rows : {1U, 2U, 3U, 4U, 8U, 16U}) {
      SCOPED_TRACE(std::format("K={} rows={}", k, rows));
      const auto x_stride = k + 4;
      std::vector<float> values(static_cast<std::size_t>(k * n));
      for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<float>(static_cast<int>(i % 37) - 18) / 32.0f;
      std::vector<std::uint8_t> weights(
          static_cast<std::size_t>(ggml_row_size(GGML_TYPE_Q8_0, static_cast<std::int64_t>(k))) *
          n);
      ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), weights.data(), 0,
                          static_cast<std::int64_t>(n), static_cast<std::int64_t>(k), nullptr);
      std::vector<float> inputs(static_cast<std::size_t>(rows * x_stride));
      for (std::size_t i = 0; i < inputs.size(); ++i)
        inputs[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 16.0f;
      auto* source_w =
          Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(weights.size())),
                weights);
      auto* target_w =
          Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(weights.size())),
                weights);
      auto* source_x = Place(
          ggml_new_tensor_1d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(inputs.size())), inputs);
      auto* target_x = Place(
          ggml_new_tensor_1d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(inputs.size())), inputs);
      auto* out = Place<float>(ggml_new_tensor_1d(
          c(), GGML_TYPE_F32, static_cast<std::int64_t>(2 * guard + rows * y_stride)));
      const auto format = fm::TensorFormat{.encoding = fm::Encoding::kQ8_0,
                                           .layout = fm::Layout::kGgmlBlocks,
                                           .shape = fm::ShapeOf(std::array{k, n}).value()};
      const std::array parts{de::DevicePart{fm::PartRole::kData, target_w->data, weights.size()}};
      const de::Product product{.weight = {.format = format, .parts = parts},
                                .first = first,
                                .outputs = outputs,
                                .x = static_cast<float*>(target_x->data),
                                .rows = rows,
                                .x_stride = x_stride,
                                .y = static_cast<float*>(out->data) + guard,
                                .y_stride = y_stride};
      // Explicit setup completion before the nonblocking stream's reference.
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(out->data, 0xa5, ggml_nbytes(out), stream), cudaSuccess);
      ASSERT_TRUE(de::RunVector(product, stream).has_value());
      const auto expected = Download(out);
      bool nonzero = false;
      for (std::size_t i = 0; i < expected.size(); ++i) {
        const bool active =
            i >= guard && i < guard + rows * y_stride && (i - guard) % y_stride < outputs;
        if (active) {
          ASSERT_TRUE(std::isfinite(expected[i]));
          nonzero |= expected[i] != 0.0f;
        } else {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(expected[i]), 0xa5a5a5a5U);
        }
      }
      ASSERT_TRUE(nonzero);
      // Warm the helper kernels before checking early execution.
      ASSERT_TRUE(llmp::test_support::SlowPdlCopy(*launch_, source_x, target_x, 0).has_value());
      ASSERT_TRUE(llmp::test_support::EarlyPdlCopy(*launch_, source_x, target_x).has_value());
      Finish();
      auto* gate = Gate();
      for (const bool graph : {false, true}) {
        for (const bool produce_weights : {false, true}) {
          auto* source = produce_weights ? source_w : source_x;
          auto* target = produce_weights ? target_w : target_x;
          auto* early = Place<float>(ggml_new_tensor_1d(
              c(), GGML_TYPE_F32, static_cast<std::int64_t>(ggml_nbytes(target) / 4)));
          std::vector<std::uint32_t> produced_words(ggml_nbytes(source) / 4);
          ASSERT_EQ(cudaMemcpy(produced_words.data(), source->data, ggml_nbytes(source),
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          // Capture only the launch sequence; reset and completion stay outside.
          auto submit = [&](bool positive) {
            cudaGraph_t captured = nullptr;
            cudaGraphExec_t executable = nullptr;
            if (graph)
              ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                        cudaSuccess);
            ASSERT_TRUE(llmp::test_support::SlowPdlCopy(*launch_, source, target,
                                                        positive ? kGateCycles : kSpinCycles,
                                                        positive ? gate : nullptr)
                            .has_value());
            if (positive) {
              ASSERT_TRUE(
                  llmp::test_support::EarlyPdlCopy(*launch_, target, early, gate).has_value());
            } else {
              ASSERT_TRUE(de::RunVector(product, stream).has_value());
            }
            if (graph) {
              ASSERT_EQ(cudaStreamEndCapture(stream, &captured), cudaSuccess);
              ASSERT_EQ(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0),
                        cudaSuccess);
              ASSERT_EQ(cudaGraphLaunch(executable, stream), cudaSuccess);
              Finish();
              ASSERT_EQ(cudaGraphExecDestroy(executable), cudaSuccess);
              ASSERT_EQ(cudaGraphDestroy(captured), cudaSuccess);
            }
          };
          ASSERT_EQ(cudaMemsetAsync(target->data, 0, ggml_nbytes(target), stream), cudaSuccess);
          ASSERT_EQ(cudaMemsetAsync(gate, 0, sizeof(*gate), stream), cudaSuccess);
          Finish();
          ASSERT_NO_FATAL_FAILURE(submit(true));
          const auto observed = Download(early);
          std::size_t old_words = 0;
          for (std::size_t i = 0; i < observed.size(); ++i)
            old_words += produced_words[i] != 0 && std::bit_cast<std::uint32_t>(observed[i]) == 0;
          ASSERT_GT(old_words, 0U)
              << "positive control must read old bytes that the producer changes";
          for (int repeat = 0; repeat < 3; ++repeat) {
            ASSERT_EQ(cudaMemsetAsync(target->data, 0, ggml_nbytes(target), stream), cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(out->data, 0xa5, ggml_nbytes(out), stream), cudaSuccess);
            Finish();
            ASSERT_NO_FATAL_FAILURE(submit(false));
            const auto actual = Download(out);
            ASSERT_EQ(actual.size(), expected.size());
            for (std::size_t i = 0; i < actual.size(); ++i)
              ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[i]),
                        std::bit_cast<std::uint32_t>(expected[i]))
                  << "word=" << i << " graph=" << graph << " W=" << produce_weights;
          }
        }
      }
    }
  }
}

TEST_F(GgmlPdlOrderTest, I16EarlyPrepareWaitsForProducedInputsAndWeights) {
  namespace de = llmp::kernels::decode;
  namespace fm = llmp::format;
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, 0), cudaSuccess);
  if (properties.major < 9)
    GTEST_SKIP() << "PDL stress requires sm90+; ordinary decoder tests cover fallback";
  const auto native = execution_->Submission(stream_);
  ASSERT_TRUE(native.has_value());
  auto stream = static_cast<cudaStream_t>(native->handle);

  // An even N makes packed Q8 bytes a whole number of four-byte words,
  // including K=32, as required by SlowPdlCopy.
  constexpr std::uint64_t n = 20, first = 3, outputs = 11, guard = 16, y_stride = 16;
  for (const std::uint64_t k : {32U, 160U}) {
    for (const std::uint64_t rows : {1U, 2U, 8U, 16U}) {
      SCOPED_TRACE(std::format("K={} rows={}", k, rows));
      const auto x_stride = k + 4;
      std::vector<float> values(static_cast<std::size_t>(k * n));
      for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<float>(static_cast<int>(i % 37) - 18) / 32.0f;
      std::vector<std::uint8_t> weights(
          static_cast<std::size_t>(ggml_row_size(GGML_TYPE_Q8_0, static_cast<std::int64_t>(k))) *
          n);
      ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), weights.data(), 0,
                          static_cast<std::int64_t>(n), static_cast<std::int64_t>(k), nullptr);
      std::vector<float> inputs(static_cast<std::size_t>(rows * x_stride));
      for (std::size_t i = 0; i < inputs.size(); ++i)
        inputs[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 16.0f;
      auto* source_w =
          Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(weights.size())),
                weights);
      auto* target_w =
          Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(weights.size())),
                weights);
      auto* source_x = Place(
          ggml_new_tensor_1d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(inputs.size())), inputs);
      auto* target_x = Place(
          ggml_new_tensor_1d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(inputs.size())), inputs);
      auto* out = Place<float>(ggml_new_tensor_1d(
          c(), GGML_TYPE_F32, static_cast<std::int64_t>(2 * guard + rows * y_stride)));
      const auto format = fm::TensorFormat{.encoding = fm::Encoding::kQ8_0,
                                           .layout = fm::Layout::kGgmlBlocks,
                                           .shape = fm::ShapeOf(std::array{k, n}).value()};
      const std::array parts{de::DevicePart{fm::PartRole::kData, target_w->data, weights.size()}};
      const de::Product product{.weight = {.format = format, .parts = parts},
                                .first = first,
                                .outputs = outputs,
                                .x = static_cast<float*>(target_x->data),
                                .rows = rows,
                                .x_stride = x_stride,
                                .y = static_cast<float*>(out->data) + guard,
                                .y_stride = y_stride};
      const auto payload_bytes = Checked(de::i16::WorkspaceBytes(product));
      auto* payload = Place<std::uint8_t>(ggml_new_tensor_1d(
          c(), GGML_TYPE_I8, static_cast<std::int64_t>(payload_bytes + 2 * guard)));
      auto* out2 = Place<float>(ggml_new_tensor_1d(
          c(), GGML_TYPE_F32, static_cast<std::int64_t>(2 * guard + rows * y_stride)));
      auto second = product;
      second.first = first + 1;
      second.y = static_cast<float*>(out2->data) + guard;
      auto* prepared = static_cast<std::byte*>(payload->data) + guard;
      const de::i16::Input input{.x = product.x, .k = k, .rows = rows, .stride = x_stride};
      auto run = [&](bool shared) {
        if (shared) {
          ASSERT_TRUE(de::i16::RunPrepare(input, prepared, payload_bytes, stream));
          ASSERT_TRUE(de::i16::RunPrepared(product, prepared, payload_bytes, stream));
          ASSERT_TRUE(de::i16::RunPrepared(second, prepared, payload_bytes, stream));
        } else {
          ASSERT_TRUE(de::i16::Run(product, prepared, payload_bytes, stream));
          ASSERT_TRUE(de::i16::Run(second, prepared, payload_bytes, stream));
        }
      };
      // Explicit setup completion before the nonblocking stream's reference.
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(out->data, 0xa5, ggml_nbytes(out), stream), cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(out2->data, 0xa5, ggml_nbytes(out2), stream), cudaSuccess);
      ASSERT_EQ(cudaMemset2DAsync(product.y, y_stride * sizeof(float), 0xff,
                                  outputs * sizeof(float), rows, stream),
                cudaSuccess);
      ASSERT_EQ(cudaMemset2DAsync(second.y, y_stride * sizeof(float), 0xff, outputs * sizeof(float),
                                  rows, stream),
                cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(payload->data, 0xa5, ggml_nbytes(payload), stream), cudaSuccess);
      ASSERT_TRUE(de::i16::RunPrepare(input, prepared, payload_bytes, stream));
      Finish();
      ASSERT_TRUE(de::i16::RunPrepared(product, prepared, payload_bytes, stream));
      Finish();
      ASSERT_TRUE(de::i16::RunPrepared(second, prepared, payload_bytes, stream));
      Finish();
      const auto expected = Download(out);
      const auto expected2 = Download(out2);
      const auto expected_payload = Download(payload);  // raw words, not floating arithmetic
      for (std::size_t i = 0; i < guard / 4; ++i) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(expected_payload[i]), 0xa5a5a5a5U);
        EXPECT_EQ(std::bit_cast<std::uint32_t>(expected_payload[expected_payload.size() - 1 - i]),
                  0xa5a5a5a5U);
      }
      for (const auto* reference : {&expected, &expected2}) {
        const auto& result = *reference;
        bool nonzero = false;
        for (std::size_t i = 0; i < result.size(); ++i) {
          const bool active =
              i >= guard && i < guard + rows * y_stride && (i - guard) % y_stride < outputs;
          if (active) {
            ASSERT_TRUE(std::isfinite(result[i]));
            nonzero |= result[i] != 0.0f;
          } else {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(result[i]), 0xa5a5a5a5U);
          }
        }
        ASSERT_TRUE(nonzero);
      }
      // Warm the helper kernels before checking early execution.
      ASSERT_TRUE(llmp::test_support::SlowPdlCopy(*launch_, source_x, target_x, 0).has_value());
      ASSERT_TRUE(llmp::test_support::EarlyPdlCopy(*launch_, source_x, target_x).has_value());
      Finish();
      auto* gate = Gate();
      for (const bool shared : {false, true}) {
        for (const bool graph : {false, true}) {
          for (const bool produce_weights : {false, true}) {
            SCOPED_TRACE(std::format("shared={} graph={} W={}", shared, graph, produce_weights));
            auto* source = produce_weights ? source_w : source_x;
            auto* target = produce_weights ? target_w : target_x;
            auto* early = Place<float>(ggml_new_tensor_1d(
                c(), GGML_TYPE_F32, static_cast<std::int64_t>(ggml_nbytes(target) / 4)));
            std::vector<std::uint32_t> produced_words(ggml_nbytes(source) / 4);
            ASSERT_EQ(cudaMemcpy(produced_words.data(), source->data, ggml_nbytes(source),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            // Capture only the launch sequence; reset and completion stay outside.
            std::array<cudaGraph_t, 2> captures{};
            std::array<cudaGraphExec_t, 2> executables{};
            auto submit = [&](bool positive) {
              const auto index = static_cast<std::size_t>(positive);
              auto& captured = captures[index];
              auto& executable = executables[index];
              if (graph && executable) {
                ASSERT_EQ(cudaGraphLaunch(executable, stream), cudaSuccess);
                Finish();
                return;
              }
              if (graph)
                ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                          cudaSuccess);
              ASSERT_TRUE(llmp::test_support::SlowPdlCopy(*launch_, source, target,
                                                          positive ? kGateCycles : kSpinCycles,
                                                          positive ? gate : nullptr)
                              .has_value());
              if (positive) {
                // This intentionally bad reader starts through Prepare's early
                // signal, while Prepare itself is blocked on the slow producer.
                ASSERT_TRUE(de::i16::RunPrepare(input, prepared, payload_bytes, stream));
                ASSERT_TRUE(
                    llmp::test_support::EarlyPdlCopy(*launch_, target, early, gate).has_value());
              } else {
                ASSERT_NO_FATAL_FAILURE(run(shared));
              }
              if (graph) {
                ASSERT_EQ(cudaStreamEndCapture(stream, &captured), cudaSuccess);
                std::size_t node_count = 0;
                ASSERT_EQ(cudaGraphGetNodes(captured, nullptr, &node_count), cudaSuccess);
                EXPECT_EQ(node_count, positive ? 3U : shared ? 4U : 5U);
                ASSERT_EQ(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0),
                          cudaSuccess);
                ASSERT_EQ(cudaGraphLaunch(executable, stream), cudaSuccess);
                Finish();
              }
            };
            ASSERT_EQ(cudaMemsetAsync(target->data, 0, ggml_nbytes(target), stream), cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(gate, 0, sizeof(*gate), stream), cudaSuccess);
            Finish();
            ASSERT_NO_FATAL_FAILURE(submit(true));
            const auto observed = Download(early);
            std::size_t old_words = 0;
            for (std::size_t i = 0; i < observed.size(); ++i)
              old_words += produced_words[i] != 0 && std::bit_cast<std::uint32_t>(observed[i]) == 0;
            ASSERT_GT(old_words, 0U)
                << "positive control must read old bytes that the producer changes";
            for (int repeat = 0; repeat < 3; ++repeat) {
              ASSERT_EQ(cudaMemsetAsync(target->data, 0, ggml_nbytes(target), stream), cudaSuccess);
              ASSERT_EQ(cudaMemsetAsync(out->data, 0xa5, ggml_nbytes(out), stream), cudaSuccess);
              ASSERT_EQ(cudaMemsetAsync(out2->data, 0xa5, ggml_nbytes(out2), stream), cudaSuccess);
              ASSERT_EQ(cudaMemset2DAsync(product.y, y_stride * sizeof(float), 0xff,
                                          outputs * sizeof(float), rows, stream),
                        cudaSuccess);
              ASSERT_EQ(cudaMemset2DAsync(second.y, y_stride * sizeof(float), 0xff,
                                          outputs * sizeof(float), rows, stream),
                        cudaSuccess);
              ASSERT_EQ(cudaMemsetAsync(payload->data, 0xa5, ggml_nbytes(payload), stream),
                        cudaSuccess);
              Finish();
              ASSERT_NO_FATAL_FAILURE(submit(false));
              const auto actual = Download(out);
              const auto actual2 = Download(out2);
              const auto actual_payload = Download(payload);
              ASSERT_EQ(
                  std::memcmp(actual2.data(), expected2.data(), actual2.size() * sizeof(float)), 0);
              ASSERT_EQ(std::memcmp(actual_payload.data(), expected_payload.data(),
                                    actual_payload.size() * sizeof(float)),
                        0);
              ASSERT_EQ(actual.size(), expected.size());
              for (std::size_t i = 0; i < actual.size(); ++i)
                ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[i]),
                          std::bit_cast<std::uint32_t>(expected[i]))
                    << "word=" << i << " graph=" << graph << " W=" << produce_weights;
            }
            if (graph) {
              for (std::size_t i = 0; i < captures.size(); ++i) {
                ASSERT_EQ(cudaGraphExecDestroy(executables[i]), cudaSuccess);
                ASSERT_EQ(cudaGraphDestroy(captures[i]), cudaSuccess);
              }
            }
          }
        }
      }
    }
  }
}

TEST_F(GgmlPdlOrderTest, MulMatBf16VecReadsInputsOnlyAfterProducerFinishes) {
  struct Case {
    std::int64_t k;
    std::int64_t n;
    std::int64_t rows;
  };
  for (const Case tc : {Case{512, 256, 1}, Case{512, 256, 4}, Case{512, 2048, 4}}) {
    for (const bool produce_weights : {false, true}) {
      SCOPED_TRACE(
          std::format("BF16 K{} N{} M{} produce_weights={}", tc.k, tc.n, tc.rows, produce_weights));
      std::vector<ggml_bf16_t> w_data(static_cast<std::size_t>(tc.k * tc.n));
      for (std::size_t i = 0; i < w_data.size(); ++i) {
        const float v = static_cast<float>(static_cast<int>((i * 29) % 83) - 41) / 32.0f;
        w_data[i] = ggml_fp32_to_bf16(v);
      }
      std::vector<float> x_data(static_cast<std::size_t>(tc.k * tc.rows));
      for (std::size_t i = 0; i < x_data.size(); ++i) {
        x_data[i] = static_cast<float>(static_cast<int>((i * 37) % 97) - 48) / 32.0f;
      }
      auto* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, tc.k, tc.n),
                       produce_weights ? std::vector<ggml_bf16_t>{} : w_data);
      if (produce_weights) ggml_set_input(tw);
      auto* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.k, tc.rows),
                       produce_weights ? x_data : std::vector<float>{});
      auto* src = produce_weights
                      ? Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, tc.k, tc.n), w_data)
                      : Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.k, tc.rows), x_data);
      auto* dst = Place<float>(ggml_mul_mat(c(), tw, tx));
      ASSERT_TRUE(kg::CheckMulMatBf16Vec(dst).has_value());
      // Warm kernel module before timed PDL race.
      ASSERT_TRUE(kg::MulMatBf16Vec(*launch_, dst).has_value());
      Finish();

      ggml_tensor* target = produce_weights ? tw : tx;
      ASSERT_EQ(cudaMemset(target->data, 0, ggml_nbytes(target)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_TRUE(llmp::test_support::SlowPdlCopy(*launch_, src, target, kSpinCycles).has_value());
      ASSERT_TRUE(kg::MulMatBf16Vec(*launch_, dst).has_value());
      const std::vector<float> after_producer = Download(dst);

      ASSERT_TRUE(kg::MulMatBf16Vec(*launch_, dst).has_value());
      const std::vector<float> want = Download(dst);
      ASSERT_EQ(after_producer.size(), want.size());
      for (std::size_t i = 0; i < after_producer.size(); ++i) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(after_producer[i]),
                  std::bit_cast<std::uint32_t>(want[i]))
            << "mismatch at element " << i;
      }
    }
  }
}

TEST_F(GgmlPdlOrderTest, MulMatF32VecReadsInputsOnlyAfterProducerFinishes) {
  struct Case {
    std::int64_t k;
    std::int64_t n;
    std::int64_t rows;
  };
  for (const Case tc : {Case{512, 128, 1}, Case{1024, 128, 4}, Case{1024, 512, 4}}) {
    for (const bool produce_weights : {false, true}) {
      SCOPED_TRACE(
          std::format("F32 K{} N{} M{} produce_weights={}", tc.k, tc.n, tc.rows, produce_weights));
      std::vector<float> w_data(static_cast<std::size_t>(tc.k * tc.n));
      for (std::size_t i = 0; i < w_data.size(); ++i) {
        w_data[i] = static_cast<float>(static_cast<int>((i * 29) % 83) - 41) / 32.0f;
      }
      std::vector<float> x_data(static_cast<std::size_t>(tc.k * tc.rows));
      for (std::size_t i = 0; i < x_data.size(); ++i) {
        x_data[i] = static_cast<float>(static_cast<int>((i * 37) % 97) - 48) / 32.0f;
      }
      auto* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.k, tc.n),
                       produce_weights ? std::vector<float>{} : w_data);
      if (produce_weights) ggml_set_input(tw);
      auto* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.k, tc.rows),
                       produce_weights ? x_data : std::vector<float>{});
      auto* src = produce_weights
                      ? Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.k, tc.n), w_data)
                      : Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.k, tc.rows), x_data);
      auto* dst = Place<float>(ggml_mul_mat(c(), tw, tx));
      ASSERT_TRUE(kg::CheckMulMatBf16Vec(dst).has_value());
      ASSERT_TRUE(kg::MulMatBf16Vec(*launch_, dst).has_value());
      Finish();

      ggml_tensor* target = produce_weights ? tw : tx;
      ASSERT_EQ(cudaMemset(target->data, 0, ggml_nbytes(target)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_TRUE(llmp::test_support::SlowPdlCopy(*launch_, src, target, kSpinCycles).has_value());
      ASSERT_TRUE(kg::MulMatBf16Vec(*launch_, dst).has_value());
      const std::vector<float> after_producer = Download(dst);

      ASSERT_TRUE(kg::MulMatBf16Vec(*launch_, dst).has_value());
      const std::vector<float> want = Download(dst);
      ASSERT_EQ(after_producer.size(), want.size());
      for (std::size_t i = 0; i < after_producer.size(); ++i) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(after_producer[i]),
                  std::bit_cast<std::uint32_t>(want[i]))
            << "mismatch at element " << i;
      }
    }
  }
}

TEST_F(GgmlPdlOrderTest, KdaDecayGateReadsInputsOnlyAfterProducerFinishes) {
  struct Case {
    std::int64_t d;
    std::int64_t h;
    std::int64_t t;
  };
  for (const Case tc : {Case{128, 8, 4}, Case{6, 4, 3}}) {
    for (const bool produce_dt : {false, true}) {
      SCOPED_TRACE(
          std::format("KdaDecayGate {}x{}x{} produce_dt={}", tc.d, tc.h, tc.t, produce_dt));
      const auto n = static_cast<std::size_t>(tc.d * tc.h * tc.t);
      const auto dt_n = static_cast<std::size_t>(tc.d * tc.h);
      std::vector<float> x_data(n);
      std::vector<float> dt_data(dt_n);
      std::vector<float> a_data(static_cast<std::size_t>(tc.h));
      for (std::size_t i = 0; i < n; ++i) {
        x_data[i] = static_cast<float>(static_cast<int>((i * 19) % 79) - 39) / 16.0f;
      }
      for (std::size_t i = 0; i < dt_n; ++i) {
        dt_data[i] = static_cast<float>(static_cast<int>((i * 11) % 31) - 15) / 16.0f;
      }
      for (std::size_t i = 0; i < a_data.size(); ++i) {
        a_data[i] = 0.25f + (static_cast<float>(i % 5) * 0.1f);
      }
      ggml_tensor* tx = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.d, tc.h, tc.t),
                              produce_dt ? x_data : std::vector<float>{});
      ggml_tensor* tdt = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.d, tc.h, 1),
                               produce_dt ? std::vector<float>{} : dt_data);
      ggml_tensor* ta = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, tc.h, 1), a_data);
      ggml_tensor* src =
          produce_dt ? Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.d, tc.h, 1), dt_data)
                     : Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.d, tc.h, tc.t), x_data);
      ggml_tensor* dst = Place<float>(kg::KdaDecayGate(c(), tx, tdt, ta, -5.0f, -1.0f));
      ASSERT_NE(dst, nullptr);
      ASSERT_TRUE(kg::CheckKdaDecayGate(dst).has_value());
      ASSERT_TRUE(kg::RunKdaDecayGate(*launch_, dst).has_value());
      Finish();

      ggml_tensor* target = produce_dt ? tdt : tx;
      ASSERT_EQ(cudaMemset(target->data, 0, ggml_nbytes(target)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_TRUE(llmp::test_support::SlowPdlCopy(*launch_, src, target, kSpinCycles).has_value());
      ASSERT_TRUE(kg::RunKdaDecayGate(*launch_, dst).has_value());
      const std::vector<float> after_producer = Download(dst);

      ASSERT_TRUE(kg::RunKdaDecayGate(*launch_, dst).has_value());
      const std::vector<float> want = Download(dst);
      ASSERT_EQ(after_producer.size(), want.size());
      for (std::size_t i = 0; i < after_producer.size(); ++i) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(after_producer[i]),
                  std::bit_cast<std::uint32_t>(want[i]))
            << "mismatch at element " << i;
      }
    }
  }
}

TEST_F(GgmlPdlOrderTest, GdnConvReadsInputsOnlyAfterProducerFinishes) {
  constexpr std::int64_t kHeadDim = 128;
  constexpr std::int64_t kQkChannels = 4 * kHeadDim;
  constexpr std::int64_t kChannels = kQkChannels + (4 * kHeadDim);
  for (const std::int64_t tokens : {4, 40}) {
    SCOPED_TRACE(std::format("GdnConv tokens={}", tokens));
    const auto x_n = static_cast<std::size_t>(kChannels * tokens);
    const auto h_n = static_cast<std::size_t>(3 * kChannels);
    const auto w_n = static_cast<std::size_t>(4 * kChannels);
    std::vector<float> x_data(x_n);
    std::vector<float> h_data(h_n);
    std::vector<float> w_data(w_n);
    for (std::size_t i = 0; i < x_n; ++i) {
      x_data[i] = static_cast<float>(static_cast<int>((i * 17) % 53) - 26) / 16.0f;
    }
    for (std::size_t i = 0; i < h_n; ++i) {
      h_data[i] = static_cast<float>(static_cast<int>((i * 13) % 37) - 18) / 16.0f;
    }
    for (std::size_t i = 0; i < w_n; ++i) {
      w_data[i] = static_cast<float>(static_cast<int>((i * 7) % 29) - 14) / 32.0f;
    }
    ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kChannels, tokens), x_data);
    ggml_tensor* th = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kChannels, 1), h_data);
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kChannels), w_data);
    ggml_tensor* src_x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kChannels, tokens), x_data);
    ggml_tensor* conv =
        Place<float>(kg::GdnConv(c(), tx, th, tw, kQkChannels, kHeadDim, 1e-6f, 1.0f));
    ASSERT_NE(conv, nullptr);
    ASSERT_TRUE(kg::CheckGdnConv(conv).has_value());
    ASSERT_TRUE(kg::RunGdnConv(*launch_, conv).has_value());
    const std::vector<float> want = Download(conv);

    ASSERT_EQ(cudaMemset(tx->data, 0, ggml_nbytes(tx)), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_TRUE(llmp::test_support::SlowPdlCopy(*launch_, src_x, tx, kSpinCycles).has_value());
    ASSERT_TRUE(kg::RunGdnConv(*launch_, conv).has_value());
    const std::vector<float> after_producer = Download(conv);
    ASSERT_EQ(after_producer.size(), want.size());
    for (std::size_t i = 0; i < after_producer.size(); ++i) {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(after_producer[i]),
                std::bit_cast<std::uint32_t>(want[i]))
          << "mismatch at element " << i;
    }
  }
}

}  // namespace
