// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4's fast plan (kernels/ggml/llmp_ops.h, dsv4_fast.cu; the
// owner's speed before bit exactness, D-085's note) on a GB10 (label
// `gpu`), at the model's widths:
// - llmp.vecq's dense, grouped and routed products over one Q8_1
//   quantization against GGML's own MMVQ launches (the same per-block dot
//   products, other sums: NMSE bounds), every launch configuration built;
//   the routed products with experts shared between tokens (each read once)
//   and repeated within a token, per-slot and broadcast activations, and
//   the SwiGLU (clamped) against the two products' host SwiGLU;
// - a token's sums do not depend on the other tokens of its chunk within one
//   schedule domain (the dense form's reads shared);
// - the routing, the combination, the hyper-connection pre-mix and the
//   compressor against FP64 host references, and the pre-mix's F16 and
//   BF16 weights against their F32 values bit for bit;
// - what their checks refuse, and the registry's declarations.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "execution/registry.h"
#include "families/dsv4.h"
#include "ggml.h"
#include "kernels/ggml/fattn_owner_common.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/qhead.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/vecq.h"
#include "kernels/ggml/weighted_reduce.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace {

using llmp::base::Bytes;
using llmp::kernels::ggml::KernelFailure;
using llmp::kernels::ggml::LaunchContext;
using llmp::kernels::ggml::TensorArena;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
namespace kg = llmp::kernels::ggml;

constexpr std::uint64_t kWorkspace = 256ULL << 20;

std::vector<float> Normal(std::uint64_t seed, std::size_t count, float sigma = 1.0f) {
  std::mt19937_64 random(seed);
  std::normal_distribution<float> normal(0.0f, sigma);
  std::vector<float> values(count);
  for (float& v : values) {
    v = normal(random);
  }
  return values;
}

std::vector<std::uint8_t> Quantize(ggml_type type, std::int64_t k, std::int64_t rows,
                                   std::uint64_t seed) {
  const std::vector<float> source = Normal(seed, static_cast<std::size_t>(k * rows), 0.05f);
  const std::vector<float> importance(static_cast<std::size_t>(k), 1.0f);
  std::vector<std::uint8_t> bytes(ggml_row_size(type, k) * static_cast<std::size_t>(rows));
  ggml_quantize_init(type);
  const std::size_t written =
      ggml_quantize_chunk(type, source.data(), bytes.data(), 0, rows, k,
                          ggml_quantize_requires_imatrix(type) ? importance.data() : nullptr);
  EXPECT_EQ(written, bytes.size());
  return bytes;
}

template <typename T>
double Nmse(const std::vector<float>& got, const std::vector<T>& want) {
  EXPECT_EQ(got.size(), want.size());
  double error = 0.0;
  double norm = 0.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    error += d * d;
    norm += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  return norm > 0.0 ? error / norm : error;
}

template <typename T>
void ExpectNear(const std::vector<float>& got, const std::vector<T>& want, double bound,
                const std::string& what) {
  const double nmse = Nmse(got, want);
  EXPECT_LE(nmse, bound) << what;
  EXPECT_TRUE(std::ranges::all_of(got, [](float v) { return std::isfinite(v); })) << what;
}

void Launched(const std::expected<void, KernelFailure>& result, const std::string& what) {
  EXPECT_TRUE(result.has_value()) << what << ": " << (result ? "" : result.error().detail);
}

std::uint64_t Address(const ggml_tensor* t) { return reinterpret_cast<std::uintptr_t>(t->data); }

double Silu(double x) { return x / (1.0 + std::exp(-x)); }
double Sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

bool LegacyAffineOrOffset(ggml_type type) {
  return type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 ||
         type == GGML_TYPE_Q5_1;
}

// Independent scalar block reference, decoding every nibble/high bit
// rather than reproducing the CUDA packed DP4A loop. Q8_1 stores a rounded
// sum of the original inputs separately from the quantized input values.
// On GB10 affine dot helpers also multiply scales/minima in half precision.
double LegacyBlockProduct(ggml_type type, const std::uint8_t* weight,
                          const std::uint8_t* activation) {
  const auto half_at = [](const std::uint8_t* p) {
    ggml_fp16_t bits = 0;
    std::memcpy(&bits, p, sizeof(bits));
    return ggml_fp16_to_fp32(bits);
  };
  const bool affine = type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1;
  const bool five = type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1;
  const float dw = half_at(weight);
  const float da = half_at(activation);
  const float sa = half_at(activation + 2);
  const std::size_t prefix = affine ? 4U : 2U;
  std::uint32_t high = 0;
  if (five) {
    std::memcpy(&high, weight + prefix, sizeof(high));
  }
  const auto* codes = weight + prefix + (five ? 4U : 0U);
  int sum = 0;
  for (unsigned i = 0; i < 32; ++i) {
    const int low = i < 16 ? codes[i] & 15 : codes[i - 16] >> 4;
    const int code = low + (five ? static_cast<int>((high >> i) & 1U) * 16 : 0);
    sum += code * static_cast<std::int8_t>(activation[4 + i]);
  }
  if (affine) {
    const auto round_half = [](float v) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)); };
    return static_cast<double>(sum) * round_half(dw * da) + round_half(half_at(weight + 2) * sa);
  }
  return static_cast<double>(dw) * (static_cast<double>(sum) * da - (five ? 16.0 : 8.0) * sa);
}

// Scalar Q4_K reference: decode each 32-value scale/minimum and nibble,
// independently of the packed CUDA DP4A arrangement. The minimum uses the
// sum of quantized Q8 codes, unlike affine legacy formats' stored sum.
double Q4KBlockProduct(const std::uint8_t* w, const std::uint8_t* q8) {
  const auto half_at = [](const std::uint8_t* p) {
    ggml_fp16_t bits = 0;
    std::memcpy(&bits, p, sizeof(bits));
    return static_cast<double>(ggml_fp16_to_fp32(bits));
  };
  const auto* scales = w + 4;
  const auto* codes = w + 16;
  double total = 0;
  for (int group = 0; group < 8; ++group) {
    const int scale =
        group < 4 ? scales[group] & 63 : (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
    const int minimum =
        group < 4 ? scales[group + 4] & 63 : (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
    const auto* a = q8 + group * 36;
    int product = 0, sum = 0;
    for (int i = 0; i < 32; ++i) {
      const int code = (codes[(group / 2) * 32 + i] >> ((group % 2) * 4)) & 15;
      const int value = static_cast<std::int8_t>(a[4 + i]);
      product += code * value;
      sum += value;
    }
    total += half_at(a) * (half_at(w) * scale * product - half_at(w + 2) * minimum * sum);
  }
  return total;
}

class Dsv4FastTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto execution = llmp::providers::cuda::OpenDeviceExecution(0);
    ASSERT_TRUE(execution) << execution.error().detail;
    execution_ = std::move(*execution);
    auto stream = execution_->CreateStream();
    ASSERT_TRUE(stream) << stream.error().detail;
    stream_ = *stream;
    const std::uint64_t workspace = Allocate(kWorkspace);
    auto launch = LaunchContext::Create(0, *execution_, stream_,
                                        {.base = workspace, .size = Bytes(kWorkspace)});
    ASSERT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    launch_ = std::move(*launch);
    auto arena = TensorArena::Create(8192);
    ASSERT_TRUE(arena) << arena.error().detail;
    arena_ = std::make_unique<TensorArena>(std::move(*arena));
  }

  void TearDown() override {
    if (stream_.valid()) {
      if (!Finish()) return;  // Never free device allocations without confirmed completion.
      launch_.reset();
      auto destroyed = execution_->DestroyStream(stream_);
      EXPECT_TRUE(destroyed) << destroyed.error().detail;
    }
    for (void* pointer : device_) {
      EXPECT_EQ(cudaFree(pointer), cudaSuccess);
    }
  }

  bool Finish() {
    auto recorded = execution_->Record(stream_);
    EXPECT_TRUE(recorded) << recorded.error().detail;
    if (!recorded) return false;
    const auto fence = *recorded;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    FenceState state = FenceState::kPending;
    do {
      auto queried = execution_->Query(fence);
      EXPECT_TRUE(queried) << queried.error().detail;
      if (!queried) return false;
      state = *queried;
      if (state != FenceState::kPending) break;
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    } while (std::chrono::steady_clock::now() < deadline);
    EXPECT_EQ(state, FenceState::kComplete);
    if (state != FenceState::kComplete) return false;
    auto released = execution_->Release(fence);
    EXPECT_TRUE(released) << released.error().detail;
    return released.has_value();
  }

  std::uint64_t Allocate(std::size_t bytes) {
    void* pointer = nullptr;
    EXPECT_EQ(cudaMalloc(&pointer, std::max<std::size_t>(bytes, 256)), cudaSuccess);
    device_.push_back(pointer);
    return reinterpret_cast<std::uintptr_t>(pointer);
  }

  ggml_context* c() const { return arena_->context(); }
  LaunchContext& launch() { return *launch_; }

  template <typename T = float>
  ggml_tensor* Place(ggml_tensor* tensor, const std::vector<T>& data = {}) {
    const std::size_t size = ggml_nbytes(tensor);
    const std::uint64_t address = Allocate(size);
    TensorArena::Bind(tensor, address);
    if (!data.empty()) {
      EXPECT_EQ(data.size() * sizeof(T), size);
      EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(address), data.data(),
                           size,  // NOLINT
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    return tensor;
  }

  ggml_tensor* Leaf(ggml_type type, std::array<std::int64_t, 4> ne, std::uint64_t address) {
    ggml_tensor* t = ggml_new_tensor_4d(c(), type, ne[0], ne[1], ne[2], ne[3]);
    TensorArena::Bind(t, address);
    return t;
  }

  template <typename T = float>
  std::vector<T> Download(const ggml_tensor* tensor) {
    if (!Finish()) return {};
    std::vector<T> values(ggml_nbytes(tensor) / sizeof(T));
    EXPECT_EQ(cudaMemcpy(values.data(), tensor->data, ggml_nbytes(tensor), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return values;
  }

  // x quantized once, then `node` (a llmp.vecq over it) run.
  std::vector<float> RunVecQ(ggml_tensor* q8, ggml_tensor* node, const std::string& what) {
    Launched(kg::RunQuantizeQ8(launch(), q8), what + " (quantize)");
    Launched(kg::RunVecQ(launch(), node), what);
    return Download(node);
  }

  void CheckScalarSchedule(ggml_type type, std::int64_t k, std::int64_t n, std::int64_t tokens,
                           bool one_token_schedule = true);

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_;
  std::vector<void*> device_;
  std::unique_ptr<LaunchContext> launch_;
  std::unique_ptr<TensorArena> arena_;
};

TEST_F(Dsv4FastTest, GemmaQuantGeGluPreservesFusedSlabAndIndependentRows) {
  constexpr std::int64_t k = 2816, experts = 128, used = 8;
  for (const bool routed : {true, false}) {
    const auto type = routed ? GGML_TYPE_Q4_K : GGML_TYPE_Q8_0;
    const std::int64_t n = routed ? 704 : 2112;
    const std::int64_t count = routed ? experts : 1;
    auto* owner = ggml_new_tensor_3d(c(), type, k, 2 * n, count);
    const std::size_t row = owner->nb[1];
    const std::size_t pitch = owner->nb[2] + ggml_row_size(type, 512);
    owner->nb[2] = pitch;
    owner->nb[3] = pitch * static_cast<std::size_t>(count);
    const auto address = Allocate(owner->nb[3]);
    ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(address), 0, owner->nb[3]), cudaSuccess);
    TensorArena::Bind(owner, address);
    kg::MarkRowPaddingReadable(owner);
    const auto bytes = Quantize(type, k, 2 * n, 491);
    const std::int64_t populated = routed ? 127 : 0;
    ASSERT_EQ(
        cudaMemcpy(reinterpret_cast<void*>(address + static_cast<std::size_t>(populated) * pitch),
                   bytes.data(), bytes.size(), cudaMemcpyHostToDevice),
        cudaSuccess);
    const auto weight_view = [&](std::size_t offset) {
      auto* v = ggml_view_3d(c(), owner, k, n, count, row, pitch, offset);
      TensorArena::Bind(v, address + offset);
      kg::MarkRowPaddingReadable(v);
      return v;
    };
    auto* gate = weight_view(0);
    auto* up = weight_view(static_cast<std::size_t>(n) * row);
    if (routed) EXPECT_NE(pitch % 256, 0);
    for (const std::int64_t tokens : {1, 2, 3, 4}) {
      auto input_values = Normal(492, static_cast<std::size_t>(k * tokens), 0.5f);
      if (tokens == 2)
        for (std::int64_t i = 0; i < k; ++i) input_values[static_cast<std::size_t>(i)] *= 1e-6f;
      if (tokens == 4)
        for (std::int64_t i = 3 * k; i < 4 * k; ++i)
          input_values[static_cast<std::size_t>(i)] *= 10;
      auto* input = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, k, 1, tokens), input_values);
      std::vector<std::int32_t> routes(static_cast<std::size_t>(used * tokens));
      for (std::int64_t t = 0; t < tokens; ++t)
        for (std::int64_t u = 0; u < used; ++u)
          routes[static_cast<std::size_t>(t * used + u)] = (u + t) % 3 == 0 ? 0 : 127;
      auto* ids =
          routed ? Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, used, tokens), routes) : nullptr;
      auto* q8 = Place(kg::QuantizeQ8(c(), input));
      auto* g = Place(kg::VecQ(c(), gate, q8, ids, tokens, false));
      auto* u = Place(kg::VecQ(c(), up, q8, ids, tokens, false));
      auto* reference = Place(ggml_geglu_split(c(), g, u));
      auto* fused = kg::VecQ(c(), up, q8, ids, tokens, false, gate, kg::VecQGlu::kGeGlu);
      const std::size_t size = ggml_nbytes(fused);
      const auto guarded = Allocate(size + 512);
      ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(guarded), 0xa5, size + 512), cudaSuccess);
      TensorArena::Bind(fused, guarded + 256);
      for (auto* node : {g, u, fused}) kg::SetVecQOneToken(node);
      ASSERT_TRUE(kg::CheckVecQ(fused));
      ASSERT_EQ(cudaDeviceSynchronize(),
                cudaSuccess);  // default-stream setup before provider work
      Launched(kg::RunQuantizeQ8(launch(), q8), "prepare");
      Launched(kg::RunVecQ(launch(), g), "gate");
      Launched(kg::RunVecQ(launch(), u), "up");
      Launched(kg::GeGlu(launch(), reference), "unfused GELU-tanh");
      Launched(kg::RunVecQ(launch(), fused), "fused GELU-tanh");
      const auto want = Download(reference), got = Download(fused);
      ASSERT_EQ(got.size(), want.size());
      // Routed K-quant GLU uses warp-rows (variant 4) while unfused gate/up use
      // 4-warp striding (variant 2), so their F32 reduction order differs;
      // dense Q8_0 keeps the same schedule and stays bit-identical.
      ExpectNear(got, want, 1e-10, "fused vs unfused GELU-tanh");
      if (!routed) EXPECT_EQ(std::memcmp(got.data(), want.data(), size), 0);
      const auto submission = execution_->Submission(stream_);
      ASSERT_TRUE(submission);
      const auto native_stream = reinterpret_cast<cudaStream_t>(submission->handle);
      ASSERT_EQ(cudaStreamBeginCapture(native_stream, cudaStreamCaptureModeThreadLocal),
                cudaSuccess);
      Launched(kg::RunQuantizeQ8(launch(), q8), "captured prepare");
      Launched(kg::RunVecQ(launch(), fused), "captured writer");
      cudaGraph_t captured = nullptr;
      cudaGraphExec_t executable = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(native_stream, &captured), cudaSuccess);
      ASSERT_EQ(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(executable, native_stream), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(executable, native_stream), cudaSuccess);
      const auto replayed = Download(fused);
      ASSERT_EQ(replayed.size(), got.size());
      EXPECT_EQ(std::memcmp(replayed.data(), got.data(), size), 0);
      ASSERT_EQ(cudaGraphExecDestroy(executable), cudaSuccess);
      ASSERT_EQ(cudaGraphDestroy(captured), cudaSuccess);
      auto* refused =
          Place(kg::VecQ(c(), up, q8, ids, tokens, false, gate, kg::VecQGlu::kGeGlu, 1.0f));
      ASSERT_EQ(cudaMemset(refused->data, 0xa5, ggml_nbytes(refused)), cudaSuccess);
      const auto before_refusal = Download<std::uint8_t>(refused);
      launch().ResetScratchPeak();
      EXPECT_FALSE(kg::RunVecQ(launch(), refused).has_value());
      EXPECT_EQ(launch().scratch_peak().value(), 0);
      EXPECT_FALSE(launch().faulted());
      EXPECT_EQ(before_refusal, Download<std::uint8_t>(refused));
      const auto gates = Download(g), ups = Download(u);
      std::vector<double> oracle(got.size());
      for (std::size_t i = 0; i < oracle.size(); ++i) {
        const double x = gates[i];
        oracle[i] = 0.5 * x *
                    (1 + std::tanh(std::sqrt(2.0 / std::acos(-1.0)) * x * (1 + 0.044715 * x * x))) *
                    ups[i];
      }
      ExpectNear(got, oracle, 1e-10, "independent FP64 tanh GELU");
      if (routed && tokens == 1) {
        const auto prepared = Download<std::uint8_t>(q8);
        for (const std::int64_t output_row : {0, 17, 703}) {
          double scalar = 0;
          for (std::int64_t block = 0; block < k / 256; ++block)
            scalar += Q4KBlockProduct(bytes.data() + static_cast<std::size_t>(output_row) * row +
                                          static_cast<std::size_t>(block) * 144,
                                      prepared.data() + static_cast<std::size_t>(block) * 8 * 36);
          const auto slot = std::find(routes.begin(), routes.end(), 127) - routes.begin();
          const double value = gates[static_cast<std::size_t>(slot * n + output_row)];
          EXPECT_LE(std::abs(value - scalar), 2e-5 * std::max(1.0, std::abs(scalar)));
        }
      }
      if (routed && tokens == 1) {
        auto* down_weights = ggml_new_tensor_3d(c(), GGML_TYPE_Q5_1, n, k, experts);
        const auto down_pitch = down_weights->nb[2] + ggml_row_size(GGML_TYPE_Q5_1, 512);
        down_weights->nb[2] = down_pitch;
        down_weights->nb[3] = down_pitch * static_cast<std::size_t>(experts);
        EXPECT_EQ(down_pitch % 48, 0);
        EXPECT_NE(down_pitch % 256, 0);
        const auto down_address = Allocate(down_weights->nb[3]);
        ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(down_address), 0, down_weights->nb[3]),
                  cudaSuccess);
        TensorArena::Bind(down_weights, down_address);
        kg::MarkRowPaddingReadable(down_weights);
        const auto down_bytes = Quantize(GGML_TYPE_Q5_1, n, k, 493);
        ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(down_address + 127 * down_pitch),
                             down_bytes.data(), down_bytes.size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto* down_q8 = Place(kg::QuantizeQ8(c(), fused));
        auto* down = Place(kg::VecQ(c(), down_weights, down_q8, ids, tokens, true));
        kg::SetVecQOneToken(down);
        const auto down_got = RunVecQ(down_q8, down, "actual Q5_1 down with per-slot activation");
        const auto prepared = Download<std::uint8_t>(down_q8);
        const auto slot = std::find(routes.begin(), routes.end(), 127) - routes.begin();
        for (const std::int64_t output_row : {0, 17, 2815}) {
          double scalar = 0;
          for (std::int64_t block = 0; block < n / 32; ++block) {
            scalar += LegacyBlockProduct(
                GGML_TYPE_Q5_1,
                down_bytes.data() + static_cast<std::size_t>(output_row) * down_weights->nb[1] +
                    static_cast<std::size_t>(block) * 24,
                prepared.data() + static_cast<std::size_t>(slot) * 32 * 36 +
                    static_cast<std::size_t>(block) * 36);
          }
          const double value = down_got[static_cast<std::size_t>(slot * k + output_row)];
          EXPECT_LE(std::abs(value - scalar), 2e-5 * std::max(1.0, std::abs(scalar)));
        }
        auto* original_down = Place(ggml_mul_mat_id(c(), down_weights, fused, ids));
        Launched(kg::MulMatVecQ(launch(), original_down), "matched ordinary Q5_1 down");
        ExpectNear(down_got, Download(original_down), 1e-10, "complete expert chain down");
      }
      for (std::int64_t t = 0; t < tokens; ++t) {
        auto* solo_input = Place(
            ggml_new_tensor_3d(c(), GGML_TYPE_F32, k, 1, 1),
            std::vector<float>(input_values.begin() + t * k, input_values.begin() + (t + 1) * k));
        auto* solo_q8 = Place(kg::QuantizeQ8(c(), solo_input));
        auto* solo_ids = routed ? Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, used, 1),
                                        std::vector<std::int32_t>(routes.begin() + t * used,
                                                                  routes.begin() + (t + 1) * used))
                                : nullptr;
        auto* solo =
            Place(kg::VecQ(c(), up, solo_q8, solo_ids, 1, false, gate, kg::VecQGlu::kGeGlu));
        kg::SetVecQOneToken(solo);
        const auto alone = RunVecQ(solo_q8, solo, "independent solo");
        EXPECT_EQ(std::memcmp(alone.data(), got.data() + static_cast<std::size_t>(t) * alone.size(),
                              alone.size() * sizeof(float)),
                  0);
      }
      if (tokens > 1) {
        std::fill(input_values.begin(), input_values.begin() + k, 0.0f);
        ASSERT_EQ(cudaMemcpy(input->data, input_values.data(), ggml_nbytes(input),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto inactive = RunVecQ(q8, fused, "zero inactive first row");
        const auto columns = static_cast<std::size_t>(n * (routed ? used : 1));
        EXPECT_TRUE(std::all_of(inactive.begin(),
                                inactive.begin() + static_cast<std::ptrdiff_t>(columns),
                                [](float x) { return x == 0; }));
        EXPECT_EQ(std::memcmp(inactive.data() + columns, got.data() + columns,
                              (got.size() - columns) * sizeof(float)),
                  0);
      }
      std::array<std::uint8_t, 256> before{}, after{};
      ASSERT_EQ(
          cudaMemcpy(before.data(), reinterpret_cast<void*>(guarded), 256, cudaMemcpyDeviceToHost),
          cudaSuccess);
      ASSERT_EQ(cudaMemcpy(after.data(), reinterpret_cast<void*>(guarded + 256 + size), 256,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_TRUE(std::all_of(before.begin(), before.end(), [](auto x) { return x == 0xa5; }));
      EXPECT_EQ(before, after);
    }
  }
}

// First numerical screen: the dense scalar schedule's four-to-eight-warp
// boundary, with real quantized random weights and nonintegral activations.
// The oracle is the incumbent launch over the very same prepared Q8_1 bytes;
// an ordinary MMVQ also checks that sharing preparation preserved its result.
TEST_F(Dsv4FastTest, DenseQ8ScalarScheduleMatchesIncumbentAtPromotion) {
  constexpr std::int64_t k = 2048, n = 64;
  auto* w =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_Q8_0, k, n), Quantize(GGML_TYPE_Q8_0, k, n, 173));
  auto* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, 1), Normal(174, k, 0.73f));
  auto* q8 = Place(kg::QuantizeQ8(c(), x));
  auto* candidate = Place(kg::VecQ(c(), w, q8, nullptr, 1, false));
  auto* prepared = Place(kg::MmvqPrepared(c(), w, q8, x));
  auto* original = Place(ggml_mul_mat(c(), w, x));
  ASSERT_TRUE(kg::CheckVecQ(candidate));
  ASSERT_TRUE(kg::CheckMmvqPrepared(prepared));
  auto quantized = kg::RunQuantizeQ8(launch(), q8);
  ASSERT_TRUE(quantized) << quantized.error().detail;
  auto executed = kg::RunVecQ(launch(), candidate);
  ASSERT_TRUE(executed) << executed.error().detail;
  const auto got = Download(candidate);
  ASSERT_EQ(got.size(), static_cast<std::size_t>(n));
  auto prepared_result = kg::RunMmvqPrepared(launch(), prepared);
  ASSERT_TRUE(prepared_result) << prepared_result.error().detail;
  auto original_result = kg::MulMatVecQ(launch(), original);
  ASSERT_TRUE(original_result) << original_result.error().detail;
  const auto want = Download<std::uint32_t>(prepared);
  EXPECT_EQ(want, Download<std::uint32_t>(original));
  ASSERT_EQ(got.size(), want.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_TRUE(std::isfinite(got[i]));
    EXPECT_EQ(std::bit_cast<std::uint32_t>(got[i]), want[i]) << i;
  }
}

// One nonintegral operand contract shared by the Q8 role regressions and
// the encoding/schedule matrix. Compare identical Q8_1 bytes, not separately
// approximated input values, including the fused and joined-row paths.
void Dsv4FastTest::CheckScalarSchedule(ggml_type type, std::int64_t k, std::int64_t n,
                                       std::int64_t tokens, bool one_token_schedule) {
  SCOPED_TRACE(std::format("{} k{} n{} tokens{}", ggml_type_name(type), k, n, tokens));
  // Fund the original MMVQ's up-to-three tail-row and partial-512 reads.
  // Packed strides and logical row extents stay unchanged; extra bytes are
  // zero.
  const auto weight = [&](std::uint64_t seed) {
    auto* w = ggml_new_tensor_2d(c(), type, k, n);
    auto bytes = Quantize(type, k, n, seed);
    const auto padded = bytes.size() + 3 * ggml_row_size(type, k) + ggml_row_size(type, 512);
    const auto address = Allocate(padded);
    EXPECT_EQ(cudaMemset(reinterpret_cast<void*>(address), 0, padded), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(address), bytes.data(), bytes.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    TensorArena::Bind(w, address);
    kg::MarkRowPaddingReadable(w);
    return w;
  };
  auto* up_weights = weight(175);
  auto* gate_weights = weight(176);
  // Ordinary MMVQ requires complete output blocks. Its independently
  // bounded zero rows extend only the oracle view, never the candidate.
  const auto reference_rows = (n + 3) / 4 * 4;
  const auto reference_view = [&](ggml_tensor* w) {
    auto* view = ggml_new_tensor_2d(c(), type, k, reference_rows);
    TensorArena::Bind(view, Address(w));
    kg::MarkRowPaddingReadable(view);
    return view;
  };
  auto* reference_up = reference_view(up_weights);
  auto* reference_gate = reference_view(gate_weights);
  const auto values = Normal(177, static_cast<std::size_t>(k * tokens), 0.73f);
  // This existing production primitive admits nine encodings. Confirm its
  // actual capability before any product/quantizer work, without widening it.
  const bool prepared_type =
      type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 ||
      type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K ||
      type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_NL;
  auto* probe_x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, 1),
                        std::vector<float>(values.begin(), values.begin() + k));
  auto* probe_q8 = Place(kg::QuantizeQ8(c(), probe_x));
  for (auto* w : {reference_up, reference_gate}) {
    auto* probe = Place(kg::MmvqPrepared(c(), w, probe_q8, probe_x));
    const auto checked = kg::CheckMmvqPrepared(probe);
    if (prepared_type) {
      ASSERT_TRUE(checked) << checked.error().detail;
    } else {
      ASSERT_FALSE(checked);
      ASSERT_EQ(checked.error().detail,
                "ordinary prepared MMVQ requires immutable dense weights and exact "
                "one-to-eight-column input");
    }
  }
  auto* input = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, tokens), values);
  auto* q8 = Place(kg::QuantizeQ8(c(), input));
  auto* joined = Place(kg::VecQ(c(), up_weights, q8, nullptr, tokens, false));
  auto* joined_glu = Place(
      kg::VecQ(c(), up_weights, q8, nullptr, tokens, false, gate_weights, kg::VecQGlu::kGeGlu));
  if (one_token_schedule)
    for (auto* node : {joined, joined_glu}) kg::SetVecQOneToken(node);
  auto quantized = kg::RunQuantizeQ8(launch(), q8);
  ASSERT_TRUE(quantized) << quantized.error().detail;
  for (auto* node : {joined, joined_glu}) {
    auto executed = kg::RunVecQ(launch(), node);
    ASSERT_TRUE(executed) << executed.error().detail;
  }
  const auto joined_bits = Download<std::uint32_t>(joined);
  const auto joined_glu_bits = Download<std::uint32_t>(joined_glu);
  const auto joined_q8 = Download<std::uint8_t>(q8);
  ASSERT_EQ(joined_bits.size(), static_cast<std::size_t>(n * tokens));
  ASSERT_EQ(joined_glu_bits.size(), joined_bits.size());
  ASSERT_EQ(joined_q8.size(), ggml_nbytes(q8));
  if (!one_token_schedule) {
    // This is the actual-column upstream oracle (rather than a collection of
    // one-token calls): its reduction kernel sees the same number of columns
    // as the candidate, over the identical F32 input tensor.
    auto* ordinary_up = Place(ggml_mul_mat(c(), reference_up, input));
    auto* ordinary_gate = Place(ggml_mul_mat(c(), reference_gate, input));
    for (auto* node : {ordinary_up, ordinary_gate}) {
      auto executed = kg::MulMatVecQ(launch(), node);
      ASSERT_TRUE(executed) << executed.error().detail;
    }
    auto* ordinary_glu = Place(ggml_geglu_split(c(), ordinary_gate, ordinary_up));
    auto ordinary_glu_run = kg::GeGlu(launch(), ordinary_glu);
    ASSERT_TRUE(ordinary_glu_run) << ordinary_glu_run.error().detail;
    const auto multi_up = Download<std::uint32_t>(ordinary_up);
    const auto multi_gate = Download<std::uint32_t>(ordinary_gate);
    const auto multi_glu = Download<std::uint32_t>(ordinary_glu);
    ASSERT_EQ(multi_up.size(), static_cast<std::size_t>(reference_rows * tokens));
    ASSERT_EQ(multi_gate.size(), multi_up.size());
    ASSERT_EQ(multi_glu.size(), multi_up.size());
    if (prepared_type) {
      auto* prepared_up = Place(kg::MmvqPrepared(c(), reference_up, q8, input));
      auto* prepared_gate = Place(kg::MmvqPrepared(c(), reference_gate, q8, input));
      for (auto* node : {prepared_up, prepared_gate}) {
        ASSERT_TRUE(kg::CheckMmvqPrepared(node));
        auto executed = kg::RunMmvqPrepared(launch(), node);
        ASSERT_TRUE(executed) << executed.error().detail;
      }
      EXPECT_EQ(Download<std::uint32_t>(prepared_up), multi_up);
      EXPECT_EQ(Download<std::uint32_t>(prepared_gate), multi_gate);
    }
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t r = 0; r < n; ++r) {
        const auto source = static_cast<std::size_t>(t * reference_rows + r);
        const auto target = static_cast<std::size_t>(t * n + r);
        EXPECT_TRUE(std::isfinite(std::bit_cast<float>(joined_bits[target])));
        EXPECT_TRUE(std::isfinite(std::bit_cast<float>(joined_glu_bits[target])));
        EXPECT_EQ(joined_bits[target], multi_up[source])
            << "ordinary column oracle " << t << "," << r;
        EXPECT_EQ(joined_glu_bits[target], multi_glu[source])
            << "ordinary GLU oracle " << t << "," << r;
      }
    }
  }
  for (std::int64_t t = 0; t < tokens; ++t) {
    SCOPED_TRACE(std::format("row{}", t));
    auto* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, 1),
                    std::vector<float>(values.begin() + t * k, values.begin() + (t + 1) * k));
    auto* solo_q8 = Place(kg::QuantizeQ8(c(), x));
    auto prepared = kg::RunQuantizeQ8(launch(), solo_q8);
    ASSERT_TRUE(prepared) << prepared.error().detail;
    const auto solo_bytes = Download<std::uint8_t>(solo_q8);
    ASSERT_EQ(solo_bytes.size() * static_cast<std::size_t>(tokens), joined_q8.size());
    ASSERT_TRUE(std::equal(solo_bytes.begin(), solo_bytes.end(),
                           joined_q8.begin() + t * static_cast<std::ptrdiff_t>(solo_bytes.size())));
    if (!one_token_schedule) continue;
    auto* ordinary_up = Place(ggml_mul_mat(c(), reference_up, x));
    auto* ordinary_gate = Place(ggml_mul_mat(c(), reference_gate, x));
    for (auto* node : {ordinary_up, ordinary_gate}) {
      auto executed = kg::MulMatVecQ(launch(), node);
      ASSERT_TRUE(executed) << executed.error().detail;
    }
    const auto full_want = Download<std::uint32_t>(ordinary_up);
    ASSERT_EQ(full_want.size(), static_cast<std::size_t>(reference_rows));
    const std::vector<std::uint32_t> want(full_want.begin(), full_want.begin() + n);
    if (prepared_type) {
      auto* up = Place(kg::MmvqPrepared(c(), reference_up, solo_q8, x));
      auto* gate = Place(kg::MmvqPrepared(c(), reference_gate, solo_q8, x));
      for (auto* node : {up, gate}) {
        auto executed = kg::RunMmvqPrepared(launch(), node);
        ASSERT_TRUE(executed) << executed.error().detail;
      }
      ASSERT_EQ(Download<std::uint32_t>(up), full_want);
      ASSERT_EQ(Download<std::uint32_t>(gate), Download<std::uint32_t>(ordinary_gate));
    }
    auto* incumbent_glu = Place(ggml_geglu_split(c(), ordinary_gate, ordinary_up));
    auto fused = kg::MulMatVecQGlu(launch(), ordinary_gate, ordinary_up, incumbent_glu);
    ASSERT_TRUE(fused) << fused.error().detail;
    const auto full_want_glu = Download<std::uint32_t>(incumbent_glu);
    ASSERT_EQ(full_want_glu.size(), static_cast<std::size_t>(reference_rows));
    const std::vector<std::uint32_t> want_glu(full_want_glu.begin(), full_want_glu.begin() + n);
    auto* solo = Place(kg::VecQ(c(), up_weights, solo_q8, nullptr, 1, false));
    auto* solo_glu = Place(
        kg::VecQ(c(), up_weights, solo_q8, nullptr, 1, false, gate_weights, kg::VecQGlu::kGeGlu));
    for (auto* node : {solo, solo_glu}) {
      auto executed = kg::RunVecQ(launch(), node);
      ASSERT_TRUE(executed) << executed.error().detail;
    }
    ASSERT_EQ(Download<std::uint32_t>(solo), want);
    ASSERT_EQ(Download<std::uint32_t>(solo_glu), want_glu);
    if (one_token_schedule) {
      ASSERT_TRUE(std::equal(want.begin(), want.end(), joined_bits.begin() + t * n));
      ASSERT_TRUE(std::equal(want_glu.begin(), want_glu.end(), joined_glu_bits.begin() + t * n));
    }
    for (const auto* bits : {&want, &want_glu})
      ASSERT_TRUE(std::ranges::all_of(
          *bits, [](std::uint32_t v) { return std::isfinite(std::bit_cast<float>(v)); }));
    ASSERT_EQ(Download<std::uint8_t>(solo_q8), solo_bytes);
  }
  ASSERT_EQ(Download<std::uint8_t>(q8), joined_q8);
}

// Retain the existing 18 actual/adjacent Q8 widths and three-row controls.
TEST_F(Dsv4FastTest, DenseQ8ScalarSchedulesMatchIncumbentAcrossRolesAndJoinedRows) {
  for (const std::int64_t k : {320, 512, 640, 992, 1024, 1056, 2016, 2048, 2080, 2304, 2560, 4096,
                               5120, 5632, 6144, 8192, 9216, 10240}) {
    CheckScalarSchedule(GGML_TYPE_Q8_0, k, 64, 3);
    ASSERT_FALSE(HasFatalFailure());
  }
}

struct OrdinaryScheduleCase {
  ggml_type type;
  std::int64_t k;
  std::int64_t n;
  std::int64_t tokens;
};

std::vector<OrdinaryScheduleCase> OrdinaryScheduleCases() {
  struct Encoding {
    ggml_type type;
    std::int64_t four_warp_k;
  };
  constexpr std::array<Encoding, 18> encodings = {{
      {GGML_TYPE_Q4_0, 2048},
      {GGML_TYPE_Q4_1, 2048},
      {GGML_TYPE_Q5_0, 2048},
      {GGML_TYPE_Q5_1, 2048},
      {GGML_TYPE_Q8_0, 1024},
      {GGML_TYPE_Q2_K, 2048},
      {GGML_TYPE_IQ2_XXS, 4096},
      {GGML_TYPE_MXFP4, 2048},
      {GGML_TYPE_Q4_K, 2048},
      {GGML_TYPE_Q5_K, 2048},
      {GGML_TYPE_Q6_K, 1024},
      {GGML_TYPE_IQ2_XS, 4096},
      {GGML_TYPE_IQ3_XXS, 4096},
      {GGML_TYPE_Q3_K, 2048},
      {GGML_TYPE_IQ2_S, 4096},
      {GGML_TYPE_IQ3_S, 4096},
      {GGML_TYPE_IQ4_NL, 2048},
      {GGML_TYPE_IQ4_XS, 4096},
  }};
  std::vector<OrdinaryScheduleCase> result;
  for (const auto& encoding : encodings) {
    const auto block = ggml_blck_size(encoding.type);
    const std::int64_t long_k = encoding.type == GGML_TYPE_Q2_K ? 2 * encoding.four_warp_k
                                                                : 2 * encoding.four_warp_k + block;
    const std::array<std::int64_t, 2> ks = {encoding.four_warp_k - block, long_k};
    // Split the column counts across a below-boundary and a long pass, so
    // every encoding covers both K regimes without retaining a large
    // collection of live CUDA allocations in one fixture. Q2_K keeps its
    // long width on the upstream MMVQ-supported 512-value boundary.
    std::vector<std::pair<std::int64_t, std::int64_t>> widths = {
        {ks[0], 2}, {ks[0], 4}, {ks[1], 5}};
    // Pinned upstream MMVQ declines Q2_K at eight columns; do not fabricate
    // a same-column oracle for that unsupported case.
    if (encoding.type != GGML_TYPE_Q2_K) widths.emplace_back(ks[1], 8);
    for (const auto [k, columns] : widths) {
      for (const std::int64_t rows : {64, 65}) {
        result.push_back({encoding.type, k, rows, columns});
      }
    }
  }
  // Actual K-quant widths exercise full model dimensions and non-integral
  // 512-value passes with the two-warp, high-column reduction.
  for (const auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
    for (const std::int64_t k : {5376, 8192, 16384, 21504}) {
      for (const std::int64_t columns : {3, 6, 7}) {
        result.push_back({type, k, 65, columns});
      }
    }
  }
  return result;
}

class OrdinarySchedules : public Dsv4FastTest,
                          public ::testing::WithParamInterface<OrdinaryScheduleCase> {};

TEST_P(OrdinarySchedules, MatchesActualColumnMmvqAndSeparateGlu) {
  const auto& test = GetParam();
  CheckScalarSchedule(test.type, test.k, test.n, test.tokens, false);
}

INSTANTIATE_TEST_SUITE_P(EncodingsAndModelWidths, OrdinarySchedules,
                         ::testing::ValuesIn(OrdinaryScheduleCases()),
                         [](const ::testing::TestParamInfo<OrdinaryScheduleCase>& info) {
                           return std::format("{}_K{}_N{}_C{}", ggml_type_name(info.param.type),
                                              info.param.k, info.param.n, info.param.tokens);
                         });

struct ScalarScheduleCase {
  ggml_type type;
  std::int64_t k;
  std::int64_t n;
};

// Independent test inventory: values per four-warp iteration from the
// pinned MMVQ's qk/qi/VDR. Production does not consult this table.
std::vector<ScalarScheduleCase> ScalarScheduleCases() {
  struct Encoding {
    ggml_type type;
    std::int64_t four_warp_k;
  };
  constexpr std::array<Encoding, 18> encodings = {{
      {GGML_TYPE_Q4_0, 2048},
      {GGML_TYPE_Q4_1, 2048},
      {GGML_TYPE_Q5_0, 2048},
      {GGML_TYPE_Q5_1, 2048},
      {GGML_TYPE_Q8_0, 1024},
      {GGML_TYPE_Q2_K, 2048},
      {GGML_TYPE_IQ2_XXS, 4096},
      {GGML_TYPE_MXFP4, 2048},
      {GGML_TYPE_Q4_K, 2048},
      {GGML_TYPE_Q5_K, 2048},
      {GGML_TYPE_Q6_K, 1024},
      {GGML_TYPE_IQ2_XS, 4096},
      {GGML_TYPE_IQ3_XXS, 4096},
      {GGML_TYPE_Q3_K, 2048},
      {GGML_TYPE_IQ2_S, 4096},
      {GGML_TYPE_IQ3_S, 4096},
      {GGML_TYPE_IQ4_NL, 2048},
      {GGML_TYPE_IQ4_XS, 4096},
  }};
  std::vector<ScalarScheduleCase> result;
  for (const auto& [type, step] : encodings) {
    const auto block = ggml_blck_size(type);
    // Small-K boundary, even trips, rejected odd tails (3/5), and the
    // first accepted odd tail (7). Non-promoted types must remain four.
    for (const std::int64_t k : {step - block, step, step + block, 2 * step, 2 * step + block,
                                 4 * step + block, 6 * step + block}) {
      result.push_back({type, k, 64});
    }
    // Partial output blocks and the four-token sibling's final partial pass.
    result.push_back({type, step - block, 65});
    result.push_back({type, 2 * step + block, 66});
  }
  for (const auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
    for (const std::int64_t k : {5376, 8192, 16384, 21504}) {
      result.push_back({type, k, 64});
    }
  }
  return result;
}

class ScalarSchedules : public Dsv4FastTest,
                        public ::testing::WithParamInterface<ScalarScheduleCase> {};

TEST_P(ScalarSchedules, MatchesOrdinaryPreparedAndJoinedGlu) {
  const auto& test = GetParam();
  CheckScalarSchedule(test.type, test.k, test.n, 5);
}

INSTANTIATE_TEST_SUITE_P(Encodings, ScalarSchedules, ::testing::ValuesIn(ScalarScheduleCases()),
                         [](const ::testing::TestParamInfo<ScalarScheduleCase>& info) {
                           return std::format("{}_K{}_N{}", ggml_type_name(info.param.type),
                                              info.param.k, info.param.n);
                         });

TEST_F(Dsv4FastTest, DenseAndGroupedProductsMatchGgmlsVectorKernel) {
  struct Case {
    ggml_type type;
    std::int64_t k;
    std::int64_t groups;
  };
  // DeepSeek V4 Flash's dense products: q_b (k 1,024), q_a, kv and the
  // compressors (4,096), the shared expert's down (2,048), wo_b (8,192),
  // the head (Q4_K), wo_a's eight groups; the drafter's MXFP4. And Gemma 3
  // 4B QAT's Q4_0 products, which its served decode and scoring rows run
  // on llmp.vecq.dense: q, k, v, gate and up (k 2,560), o (2,048) and down
  // (10,240).
  const std::array<Case, 11> cases = {{{GGML_TYPE_Q8_0, 1024, 1},
                                       {GGML_TYPE_Q8_0, 4096, 1},
                                       {GGML_TYPE_Q8_0, 8192, 1},
                                       {GGML_TYPE_Q8_0, 4096, 8},
                                       {GGML_TYPE_Q5_K, 4096, 1},
                                       {GGML_TYPE_Q6_K, 2048, 1},
                                       {GGML_TYPE_Q4_K, 4096, 1},
                                       {GGML_TYPE_MXFP4, 2048, 1},
                                       {GGML_TYPE_Q4_0, 2560, 1},
                                       {GGML_TYPE_Q4_0, 2048, 1},
                                       {GGML_TYPE_Q4_0, 10240, 1}}};
  constexpr std::int64_t kOut = 256;
  for (const Case& test : cases) {
    const std::vector<std::uint8_t> bytes = Quantize(test.type, test.k, kOut * test.groups, 5);
    ggml_tensor* w = Place(ggml_new_tensor_3d(c(), test.type, test.k, kOut, test.groups), bytes);
    for (const std::int64_t tokens : {1, 2, 4, 8}) {
      const std::string what = std::string(ggml_type_name(test.type)) + " k " +
                               std::to_string(test.k) + " groups " + std::to_string(test.groups) +
                               " x " + std::to_string(tokens);
      // llmpalooza's rows: [k, groups, tokens] (a token's groups together).
      const std::vector<float> x = Normal(6 + static_cast<std::uint64_t>(tokens),
                                          static_cast<std::size_t>(test.k * test.groups * tokens));
      ggml_tensor* input =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, test.k, test.groups, tokens), x);
      ggml_tensor* q8 = Place(kg::QuantizeQ8(c(), input));
      ggml_tensor* node = Place(kg::VecQ(c(), w, q8, nullptr, tokens, test.groups > 1));
      const std::vector<float> got = RunVecQ(q8, node, what);
      // GGML's MMVQ, a group at a time: [n, groups, tokens] from each
      // group's [k, tokens] view.
      std::vector<float> want(static_cast<std::size_t>(kOut * test.groups * tokens));
      for (std::int64_t g = 0; g < test.groups; ++g) {
        ggml_tensor* wg = Leaf(test.type, {test.k, kOut, 1, 1},
                               Address(w) + (w->nb[2] * static_cast<std::uint64_t>(g)));
        std::vector<float> rows(static_cast<std::size_t>(test.k * tokens));
        for (std::int64_t t = 0; t < tokens; ++t) {
          std::copy_n(x.begin() + (((t * test.groups) + g) * test.k), test.k,
                      rows.begin() + (t * test.k));
        }
        ggml_tensor* xg = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, test.k, tokens), rows);
        ggml_tensor* ref = Place(ggml_mul_mat(c(), wg, xg));
        Launched(kg::MulMatVecQ(launch(), ref), what + " (ggml)");
        const std::vector<float> r = Download(ref);
        for (std::int64_t t = 0; t < tokens; ++t) {
          std::copy_n(r.begin() + (t * kOut), kOut,
                      want.begin() + (((t * test.groups) + g) * kOut));
        }
      }
      ExpectNear(got, want, 1e-10, what);
      // A token's sums do not depend on the chunk's other tokens (one
      // configuration, the reads shared): each token alone.
      if (tokens > 1) {
        ggml_tensor* first = Leaf(GGML_TYPE_F32, {test.k, test.groups, 1, 1}, Address(input));
        ggml_tensor* q1 = Place(kg::QuantizeQ8(c(), first));
        ggml_tensor* one = Place(kg::VecQ(c(), w, q1, nullptr, 1, test.groups > 1));
        const std::vector<float> alone = RunVecQ(q1, one, what + " (alone)");
        ExpectNear(std::vector<float>(got.begin(), got.begin() + kOut * test.groups), alone, 1e-10,
                   what + " (token 0 alone)");
      }
    }
  }
}

TEST_F(Dsv4FastTest, OrdinaryMultirowCaptureRefreshesQ8AndGluOutputs) {
  // C2 selects the incumbent four-warp reduction; C5 selects its two-warp
  // reduction and crosses a partial 512-value pass. Both use odd output rows.
  for (const auto [type, k, columns] :
       {std::tuple{GGML_TYPE_Q4_K, std::int64_t{5376}, std::int64_t{2}},
        std::tuple{GGML_TYPE_Q5_K, std::int64_t{5376}, std::int64_t{5}}}) {
    constexpr std::int64_t n = 65;
    SCOPED_TRACE(std::format("{} k{} c{}", ggml_type_name(type), k, columns));
    const auto make_weight = [&](std::uint64_t seed) {
      auto* weight = ggml_new_tensor_2d(c(), type, k, n);
      auto bytes = Quantize(type, k, n, seed);
      const auto padded = bytes.size() + 3 * ggml_row_size(type, k) + ggml_row_size(type, 512);
      const auto address = Allocate(padded);
      EXPECT_EQ(cudaMemset(reinterpret_cast<void*>(address), 0, padded), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(address), bytes.data(), bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
      TensorArena::Bind(weight, address);
      kg::MarkRowPaddingReadable(weight);
      return weight;
    };
    auto* gate = make_weight(9301);
    auto* up = make_weight(9302);
    const auto values = Normal(9303, static_cast<std::size_t>(k * columns), 0.73F);
    auto changed = values;
    for (std::size_t i = 0; i < changed.size(); ++i)
      changed[i] = -values[i] + static_cast<float>((i % 13) + 1) * 0.03125F;
    auto* input = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, columns), values);
    auto* q8 = Place(kg::QuantizeQ8(c(), input));
    auto* candidate =
        Place(kg::VecQ(c(), up, q8, nullptr, columns, false, gate, kg::VecQGlu::kGeGlu));
    const auto reference_rows = (n + 3) / 4 * 4;
    const auto reference = [&](ggml_tensor* weight) {
      auto* view = ggml_new_tensor_2d(c(), type, k, reference_rows);
      TensorArena::Bind(view, Address(weight));
      kg::MarkRowPaddingReadable(view);
      return view;
    };
    auto* reference_gate = reference(gate);
    auto* reference_up = reference(up);
    auto* ordinary_gate = Place(ggml_mul_mat(c(), reference_gate, input));
    auto* ordinary_up = Place(ggml_mul_mat(c(), reference_up, input));
    ASSERT_TRUE(kg::RunQuantizeQ8(launch(), q8));
    ASSERT_TRUE(kg::RunVecQ(launch(), candidate));
    const auto original = Download<std::uint32_t>(candidate);

    const auto submission = execution_->Submission(stream_);
    ASSERT_TRUE(submission);
    const auto native_stream = reinterpret_cast<cudaStream_t>(submission->handle);
    ASSERT_EQ(cudaStreamBeginCapture(native_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ASSERT_TRUE(kg::RunQuantizeQ8(launch(), q8));
    ASSERT_TRUE(kg::RunVecQ(launch(), candidate));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(native_stream, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), cudaSuccess);

    ASSERT_EQ(cudaMemcpy(input->data, changed.data(), ggml_nbytes(input), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (auto* node : {ordinary_gate, ordinary_up}) {
      ASSERT_TRUE(kg::MulMatVecQ(launch(), node));
    }
    auto* ordinary_glu = Place(ggml_geglu_split(c(), ordinary_gate, ordinary_up));
    ASSERT_TRUE(kg::GeGlu(launch(), ordinary_glu));
    const auto expected = Download<std::uint32_t>(ordinary_glu);
    bool changed_output = false;
    for (std::int64_t t = 0; t < columns; ++t)
      for (std::int64_t r = 0; r < n; ++r)
        changed_output |= original[static_cast<std::size_t>(t * n + r)] !=
                          expected[static_cast<std::size_t>(t * reference_rows + r)];
    ASSERT_TRUE(changed_output);
    ASSERT_EQ(cudaMemset(q8->data, 0xFF, ggml_nbytes(q8)), cudaSuccess);
    ASSERT_EQ(cudaMemset(candidate->data, 0xA5, ggml_nbytes(candidate)), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(executable, native_stream), cudaSuccess);
    const auto replayed = Download<std::uint32_t>(candidate);
    ASSERT_EQ(cudaGraphExecDestroy(executable), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    ASSERT_EQ(replayed.size(), static_cast<std::size_t>(n * columns));
    for (std::int64_t t = 0; t < columns; ++t) {
      for (std::int64_t r = 0; r < n; ++r) {
        EXPECT_EQ(replayed[static_cast<std::size_t>(t * n + r)],
                  expected[static_cast<std::size_t>(t * reference_rows + r)])
            << "refreshed ordinary GLU " << t << "," << r;
      }
    }
  }
}

// Compare joined waves only within a fixed ordinary reduction geometry, and
// preserve the explicit one-token and routed-owner regressions.
TEST_F(Dsv4FastTest, WaveLaunchesKeepEachTokensSumsBitForBit) {
  // The first n values of a (from offset at) and b, bit for bit.
  const auto same = [](const std::vector<float>& a, const std::vector<float>& b, std::size_t n,
                       std::size_t at = 0) {
    if (a.size() < at + n || b.size() < n) {
      return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (std::bit_cast<std::uint32_t>(a[at + i]) != std::bit_cast<std::uint32_t>(b[i])) {
        return false;
      }
    }
    return true;
  };
  constexpr std::int64_t kOut = 256;
  // The one-token configurations these shapes take: one row a block (short
  // Q8_0, IQ2_XS), eight warps (long Q8_0 rows, the K-quants' two-pass
  // rows), four rows a block (Q8_0 rows under one pass) — each four tokens
  // a pass under SetVecQOneToken.
  struct Dense {
    ggml_type type;
    std::int64_t k;
  };
  for (const auto& [type, k] :
       {Dense{GGML_TYPE_Q4_0, 704}, Dense{GGML_TYPE_Q4_1, 2816}, Dense{GGML_TYPE_Q5_0, 704},
        Dense{GGML_TYPE_Q5_1, 704}, Dense{GGML_TYPE_IQ4_NL, 2816}, Dense{GGML_TYPE_Q8_0, 4096},
        Dense{GGML_TYPE_Q4_K, 4096}, Dense{GGML_TYPE_Q5_K, 4096}, Dense{GGML_TYPE_Q6_K, 2048},
        Dense{GGML_TYPE_Q8_0, 32768}, Dense{GGML_TYPE_Q8_0, 1056}, Dense{GGML_TYPE_IQ2_XS, 4096},
        Dense{GGML_TYPE_IQ3_XXS, 2048}, Dense{GGML_TYPE_Q6_K, 2560}, Dense{GGML_TYPE_Q8_0, 640},
        Dense{GGML_TYPE_Q8_0, 320}, Dense{GGML_TYPE_Q8_0, 10240}}) {
    const std::vector<std::uint8_t> bytes = Quantize(type, k, kOut, 11);
    ggml_tensor* w = Place(ggml_new_tensor_2d(c(), type, k, kOut), bytes);
    const std::vector<float> x = Normal(12, static_cast<std::size_t>(k * 16));
    for (const bool glu : {false, true}) {
      const std::string what = std::format("{} k{}{}", ggml_type_name(type), k, glu ? " GLU" : "");
      // With the GLU, w is both gate and up (the shared expert's form).
      const auto node_of = [&](ggml_tensor* q8, std::int64_t tokens) {
        return glu ? kg::VecQ(c(), w, q8, nullptr, tokens, false, w, kg::VecQGlu::kSwigluClamp,
                              10.0f)
                   : kg::VecQ(c(), w, q8, nullptr, tokens, false);
      };
      const auto run = [&](std::int64_t first, std::int64_t tokens, bool one_token) {
        ggml_tensor* in =
            Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, tokens),
                  std::vector<float>(x.begin() + (first * k), x.begin() + ((first + tokens) * k)));
        ggml_tensor* q8 = Place(kg::QuantizeQ8(c(), in));
        ggml_tensor* node = Place(node_of(q8, tokens));
        if (one_token) {
          kg::SetVecQOneToken(node);
          EXPECT_TRUE(kg::VecQOneToken(node));
        }
        EXPECT_TRUE(kg::CheckVecQ(node).has_value()) << what;
        return RunVecQ(q8, node, std::format("{} x {}", what, tokens));
      };
      if (!glu) {
        for (const auto [within_domain, joined] : {std::pair{std::int64_t{2}, std::int64_t{4}},
                                                   std::pair{std::int64_t{5}, std::int64_t{8}},
                                                   std::pair{std::int64_t{9}, std::int64_t{16}}}) {
          const std::vector<float> expected = run(0, within_domain, false);
          const std::vector<float> actual = run(0, joined, false);
          EXPECT_TRUE(same(expected, actual, static_cast<std::size_t>(within_domain * kOut)))
              << what << ": joined " << joined << " tokens";
        }
      }
      // A wave's one-token launch, four tokens a pass (and three, a pass
      // part full; and six, a second pass): each token equals that token
      // alone, bit for bit.
      for (const std::int64_t tokens : {4, 3, 6}) {
        const std::vector<float> wave = run(0, tokens, true);
        for (std::int64_t t = 0; t < tokens; ++t) {
          const std::vector<float> alone = run(t, 1, false);
          EXPECT_TRUE(
              same(wave, alone, static_cast<std::size_t>(kOut), static_cast<std::size_t>(t * kOut)))
              << what << ": token " << t << " of a one-token launch of " << tokens;
        }
      }
    }
  }
  // Routed: sixteen tokens of six experts each (96 pairs), token 0 against
  // two tokens, and a one-token launch against each token alone.
  constexpr std::int64_t kExperts = 64;
  constexpr std::int64_t kUsed = 6;
  const ggml_type type = GGML_TYPE_IQ2_XS;
  const std::int64_t k = 4096;
  const std::int64_t slice = static_cast<std::int64_t>(ggml_row_size(type, k)) * kOut;
  ggml_tensor* w = Place(ggml_new_tensor_3d(c(), type, k, kOut, kExperts),
                         Quantize(type, k, kOut * kExperts, 13));
  EXPECT_EQ(static_cast<std::int64_t>(w->nb[2]), slice);
  const std::vector<float> x = Normal(14, static_cast<std::size_t>(k * 16));
  std::vector<std::int32_t> all_ids;
  for (std::int64_t t = 0; t < 16; ++t) {
    for (std::int64_t u = 0; u < kUsed; ++u) {
      all_ids.push_back(static_cast<std::int32_t>(((t * 5) + (u * 7)) % kExperts));
    }
  }
  const auto routed = [&](std::int64_t first, std::int64_t tokens, bool one_token) {
    ggml_tensor* in =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, tokens),
              std::vector<float>(x.begin() + (first * k), x.begin() + ((first + tokens) * k)));
    ggml_tensor* ids =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, tokens),
              std::vector<std::int32_t>(all_ids.begin() + (first * kUsed),
                                        all_ids.begin() + ((first + tokens) * kUsed)));
    ggml_tensor* q8 = Place(kg::QuantizeQ8(c(), in));
    ggml_tensor* node = Place(kg::VecQ(c(), w, q8, ids, tokens, false));
    if (one_token) {
      kg::SetVecQOneToken(node);
    }
    EXPECT_TRUE(kg::CheckVecQ(node).has_value());
    return RunVecQ(q8, node, std::format("routed x {}", tokens));
  };
  const std::vector<float> two = routed(0, 2, false);
  const std::vector<float> sixteen = routed(0, 16, false);
  EXPECT_TRUE(same(two, sixteen, 2 * kUsed * kOut)) << "routed: 16 tokens";
  const std::vector<float> four = routed(0, 4, true);
  for (std::int64_t t = 0; t < 4; ++t) {
    const std::vector<float> alone = routed(t, 1, false);
    EXPECT_TRUE(same(four, alone, static_cast<std::size_t>(kUsed * kOut),
                     static_cast<std::size_t>(t * kUsed * kOut)))
        << "routed token " << t;
  }
  // The routed types of both DeepSeek artifacts, gate/up (GLU) and down,
  // with every token on the same six experts (each expert's block computes
  // all four tokens in one pass): a one-token launch's tokens equal each
  // token alone.
  constexpr std::int64_t kFewExperts = 32;
  struct Routed {
    ggml_type type;
    std::int64_t width;
    bool per_slot;
    std::int64_t used;
  };
  for (const auto& [rtype, width, per_slot, used] :
       {Routed{GGML_TYPE_IQ2_XXS, k, false, kUsed}, Routed{GGML_TYPE_Q2_K, k, false, kUsed},
        Routed{GGML_TYPE_MXFP4, k, false, kUsed}, Routed{GGML_TYPE_IQ3_XXS, k, false, kUsed},
        Routed{GGML_TYPE_IQ2_XS, k, false, kUsed}, Routed{GGML_TYPE_IQ2_S, 2560, false, 10},
        Routed{GGML_TYPE_IQ4_NL, 640, true, 10}, Routed{GGML_TYPE_Q4_0, 2816, false, 8},
        Routed{GGML_TYPE_Q4_1, 2816, false, 8}, Routed{GGML_TYPE_Q5_0, 704, true, 8},
        Routed{GGML_TYPE_Q5_1, 704, true, 8}}) {
    ggml_tensor* rw = Place(ggml_new_tensor_3d(c(), rtype, width, kOut, kFewExperts),
                            Quantize(rtype, width, kOut * kFewExperts, 15));
    const std::int64_t input_rows = per_slot ? used : 1;
    const std::vector<float> values = Normal(16, static_cast<std::size_t>(width * input_rows * 16));
    for (const bool glu : {false, true}) {
      const std::string what = std::format("routed {}{}", ggml_type_name(rtype), glu ? " GLU" : "");
      const auto run = [&](std::int64_t first, std::int64_t tokens, bool one_token) {
        ggml_tensor* in =
            Place(per_slot ? ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, used, tokens)
                           : ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, tokens),
                  std::vector<float>(values.begin() + (first * width * input_rows),
                                     values.begin() + ((first + tokens) * width * input_rows)));
        std::vector<std::int32_t> same_ids;
        for (std::int64_t t = 0; t < tokens; ++t) {
          for (std::int64_t u = 0; u < used; ++u) {
            same_ids.push_back(static_cast<std::int32_t>((u * 2) + 3));
          }
        }
        ggml_tensor* ids = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, used, tokens), same_ids);
        ggml_tensor* q8 = Place(kg::QuantizeQ8(c(), in));
        ggml_tensor* node =
            Place(glu ? kg::VecQ(c(), rw, q8, ids, tokens, per_slot, rw, kg::VecQGlu::kSwiglu)
                      : kg::VecQ(c(), rw, q8, ids, tokens, per_slot));
        if (one_token) {
          kg::SetVecQOneToken(node);
        }
        EXPECT_TRUE(kg::CheckVecQ(node).has_value()) << what;
        return RunVecQ(q8, node, std::format("{} x {}", what, tokens));
      };
      const std::vector<float> wave = run(0, 4, true);
      for (std::int64_t t = 0; t < 4; ++t) {
        const std::vector<float> alone = run(t, 1, false);
        EXPECT_TRUE(same(wave, alone, static_cast<std::size_t>(used * kOut),
                         static_cast<std::size_t>(t * used * kOut)))
            << what << " token " << t;
      }
    }
  }
}

TEST_F(Dsv4FastTest, GemmaQ51DownJoinsTopEightStridedDuplicateRoutesExactly) {
  constexpr std::int64_t k = 704, n = 2816, experts = 128, used = 8;
  auto* w = ggml_new_tensor_3d(c(), GGML_TYPE_Q5_1, k, n, experts);
  const auto raw = Quantize(GGML_TYPE_Q5_1, k, n * experts, 704);
  const std::size_t slice = w->nb[2];
  const std::size_t unit = std::lcm(ggml_type_size(GGML_TYPE_Q5_1), std::size_t{256});
  const std::size_t tail = ggml_row_size(GGML_TYPE_Q5_1, 512);
  w->nb[2] = (slice + tail + unit - 1) / unit * unit;
  w->nb[3] = w->nb[2] * experts;
  std::vector<std::uint8_t> padded(ggml_nbytes(w) + tail, 0);
  for (std::size_t e = 0; e < static_cast<std::size_t>(experts); ++e) {
    std::memcpy(padded.data() + e * w->nb[2], raw.data() + e * slice, slice);
  }
  TensorArena::Bind(w, Allocate(padded.size()));
  ASSERT_EQ(cudaMemcpy(w->data, padded.data(), padded.size(), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  kg::MarkRowPaddingReadable(w);
  const auto values = Normal(705, static_cast<std::size_t>(k * used * 16));
  for (const std::int64_t tokens : {1, 2, 3, 4, 16}) {
    std::vector<std::int32_t> routes(static_cast<std::size_t>((used + 2) * tokens), -1);
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t u = 0; u < used; ++u) {
        routes[static_cast<std::size_t>(t * (used + 2) + u)] =
            static_cast<std::int32_t>((t * 3 + (u / 2) * 7) % experts);
      }
    }
    auto* id_storage = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, used + 2, tokens), routes);
    auto* ids = ggml_view_2d(c(), id_storage, used, tokens, id_storage->nb[1], 0);
    TensorArena::Bind(ids, Address(id_storage));
    auto* input = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, k, used, tokens),
                        std::vector<float>(values.begin(), values.begin() + k * used * tokens));
    auto* q8 = Place(kg::QuantizeQ8(c(), input));
    auto* joined = Place(kg::VecQ(c(), w, q8, ids, tokens, true));
    kg::SetVecQOneToken(joined);
    const auto got = RunVecQ(q8, joined, "Gemma Q5_1 joined top8");
    for (std::int64_t t = 0; t < tokens; ++t) {
      auto* solo_input = Leaf(GGML_TYPE_F32, {k, used, 1, 1},
                              Address(input) + static_cast<std::uint64_t>(t) * input->nb[2]);
      auto* solo_ids = Leaf(GGML_TYPE_I32, {used, 1, 1, 1},
                            Address(ids) + static_cast<std::uint64_t>(t) * ids->nb[1]);
      auto* solo_q8 = Place(kg::QuantizeQ8(c(), solo_input));
      auto* solo = Place(kg::VecQ(c(), w, solo_q8, solo_ids, 1, true));
      const auto want = RunVecQ(solo_q8, solo, "Gemma Q5_1 solo top8");
      EXPECT_EQ(std::memcmp(got.data() + t * used * n, want.data(), want.size() * sizeof(float)),
                0);
      auto* original = Place(ggml_mul_mat_id(c(), w, solo_input, solo_ids));
      Launched(kg::MulMatVecQ(launch(), original), "Gemma Q5_1 original top8");
      ExpectNear(want, Download(original), 1e-10, "Gemma Q5_1 original arithmetic");
    }
    // A departed column can be zeroed without changing other columns.
    // Scheduling/cancellation itself remains the runner's contract.
    ASSERT_EQ(cudaMemset(static_cast<char*>(input->data) +
                             static_cast<std::size_t>(tokens - 1) * input->nb[2],
                         0, static_cast<std::size_t>(k * used) * sizeof(float)),
              cudaSuccess);
    // Default-stream memset is asynchronous relative to our nonblocking
    // execution stream. Complete the host fixture update before preparing Q8.
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto retired = RunVecQ(q8, joined, "Gemma Q5_1 inactive final column");
    EXPECT_EQ(std::memcmp(got.data(), retired.data(),
                          static_cast<std::size_t>((tokens - 1) * used * n) * sizeof(float)),
              0);
    EXPECT_TRUE(std::ranges::all_of(retired.begin() + (tokens - 1) * used * n, retired.end(),
                                    [](float v) { return v == 0.0f; }));
  }
}

TEST_F(Dsv4FastTest, Q51RoutedVecQVariant8And9BitExact) {
  constexpr std::int64_t k = 704, experts = 32, used = 8;
  const std::int64_t y_row = (k + 511) / 512 * 512 / 32;
  const std::size_t type_size = static_cast<std::size_t>(ggml_type_size(GGML_TYPE_Q5_1));
  const auto values = Normal(709, static_cast<std::size_t>(k * used * 16));
  struct Shape {
    std::int64_t n;
    int p4_variant;
    int p1_variant;
  };
  for (const Shape& shape : {Shape{2816, 8, 4}, Shape{129, 9, 3}}) {
    auto* w = ggml_new_tensor_3d(c(), GGML_TYPE_Q5_1, k, shape.n, experts);
    const auto raw =
        Quantize(GGML_TYPE_Q5_1, k, shape.n * experts, 710U + static_cast<std::uint64_t>(shape.n));
    const std::size_t slice = w->nb[2];
    const std::size_t unit = std::lcm(type_size, std::size_t{256});
    const std::size_t tail = ggml_row_size(GGML_TYPE_Q5_1, 512);
    w->nb[2] = (slice + tail + unit - 1) / unit * unit;
    w->nb[3] = w->nb[2] * experts;
    std::vector<std::uint8_t> padded(ggml_nbytes(w) + tail, 0);
    for (std::size_t e = 0; e < static_cast<std::size_t>(experts); ++e) {
      std::memcpy(padded.data() + e * w->nb[2], raw.data() + e * slice, slice);
    }
    TensorArena::Bind(w, Allocate(padded.size()));
    ASSERT_EQ(cudaMemcpy(w->data, padded.data(), padded.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    kg::MarkRowPaddingReadable(w);

    for (const std::int64_t tokens : {4, 16}) {
      std::vector<std::int32_t> routes(static_cast<std::size_t>(used * tokens));
      for (std::int64_t t = 0; t < tokens; ++t) {
        for (std::int64_t u = 0; u < used; ++u) {
          // Deliberately reuse experts across tokens so P=4 hits partial and full passes.
          routes[static_cast<std::size_t>((t * used) + u)] =
              static_cast<std::int32_t>(((t % 5) * 2 + u) % experts);
        }
      }
      auto* ids = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, used, tokens), routes);
      auto* input = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, k, used, tokens),
                          std::vector<float>(values.begin(), values.begin() + k * used * tokens));
      auto* q8 = Place(kg::QuantizeQ8(c(), input));
      Launched(kg::RunQuantizeQ8(launch(), q8), "Q5_1 routed P=4 quantize");

      auto* out_p4 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, shape.n, used, tokens));
      auto* out_p1 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, shape.n, used, tokens));
      auto* out_def = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, shape.n, used, tokens));

      kg::VecQDesc d;
      d.w = w->data;
      d.y = q8->data;
      d.ids = static_cast<const std::int32_t*>(ids->data);
      d.ncols_x = static_cast<int>(k);
      d.nrows = static_cast<int>(shape.n);
      d.stride_row = static_cast<int>(w->nb[1] / type_size);
      d.stride_expert = static_cast<int>(w->nb[2] / type_size);
      d.y_token = static_cast<int>(y_row * used);
      d.y_slot = static_cast<int>(y_row);
      d.ids_stride = static_cast<int>(ids->nb[1] / sizeof(std::int32_t));
      d.used = static_cast<int>(used);
      d.tokens = static_cast<int>(tokens);
      d.dst_token = static_cast<int>(out_p4->nb[2] / sizeof(float));
      d.dst_slot = static_cast<int>(out_p4->nb[1] / sizeof(float));

      d.dst = static_cast<float*>(out_p4->data);
      ASSERT_TRUE(kg::LaunchVecQ(GGML_TYPE_Q5_1, d, shape.p4_variant, nullptr));
      d.dst = static_cast<float*>(out_p1->data);
      ASSERT_TRUE(kg::LaunchVecQ(GGML_TYPE_Q5_1, d, shape.p1_variant, nullptr));
      d.dst = static_cast<float*>(out_def->data);
      ASSERT_TRUE(kg::LaunchVecQ(GGML_TYPE_Q5_1, d, -1, nullptr));
      ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

      const auto got_p4 = Download(out_p4);
      const auto got_p1 = Download(out_p1);
      const auto got_def = Download(out_def);
      EXPECT_EQ(std::memcmp(got_p4.data(), got_p1.data(), got_p4.size() * sizeof(float)), 0)
          << "Q5_1 n=" << shape.n << " tokens=" << tokens << " variant " << shape.p4_variant
          << " vs " << shape.p1_variant;
      EXPECT_EQ(std::memcmp(got_def.data(), got_p4.data(), got_p4.size() * sizeof(float)), 0)
          << "Q5_1 n=" << shape.n << " tokens=" << tokens << " default vs variant "
          << shape.p4_variant;

      if (shape.n % 2 == 0) {
        if (tokens <= 8) {
          auto* mmvq = Place(ggml_mul_mat_id(c(), w, input, ids));
          Launched(kg::MulMatVecQ(launch(), mmvq), "Q5_1 routed MmvqMoe reference");
          const auto ref = Download(mmvq);
          EXPECT_EQ(std::memcmp(got_p4.data(), ref.data(), got_p4.size() * sizeof(float)), 0)
              << "Q5_1 n=" << shape.n << " tokens=" << tokens << " variant " << shape.p4_variant
              << " vs MmvqMoe";
        } else {
          // Upstream MMVQ only selects routed MMVQ up to 8 tokens; compare each
          // token against single-token MmvqMoe bit-for-bit.
          for (std::int64_t t = 0; t < tokens; ++t) {
            auto* solo_in = Leaf(GGML_TYPE_F32, {k, used, 1, 1},
                                 Address(input) + static_cast<std::uint64_t>(t) * input->nb[2]);
            auto* solo_ids = Leaf(GGML_TYPE_I32, {used, 1, 1, 1},
                                  Address(ids) + static_cast<std::uint64_t>(t) * ids->nb[1]);
            auto* mmvq = Place(ggml_mul_mat_id(c(), w, solo_in, solo_ids));
            Launched(kg::MulMatVecQ(launch(), mmvq), "Q5_1 routed solo MmvqMoe reference");
            const auto ref = Download(mmvq);
            EXPECT_EQ(std::memcmp(got_p4.data() + static_cast<std::size_t>(t * used * shape.n),
                                  ref.data(), ref.size() * sizeof(float)),
                      0)
                << "Q5_1 n=" << shape.n << " tokens=" << tokens << " token=" << t << " variant "
                << shape.p4_variant << " vs MmvqMoe";
          }
        }
      }
    }
  }
}

// Every launch configuration on every weight type, dense, with and without
// the GLU, at row counts that leave a warp-form grid's last block partly
// past the rows (130) or that only one-row configurations take (129), and
// at a reduction length that is not a multiple of the activations' 512-value
// padding (1,056, the 32-value types): each writes every output (the
// output starts as NaN) and matches the host's products, and a
// configuration that cannot take the rows refuses them.
TEST_F(Dsv4FastTest, EveryConfigurationCoversEveryTypeTailRowsAndPaddedRows) {
  struct Case {
    ggml_type type;
    std::int64_t k;
  };
  const std::array<Case, 20> cases = {
      {{GGML_TYPE_Q4_0, 704},     {GGML_TYPE_Q4_1, 2816},    {GGML_TYPE_Q5_0, 704},
       {GGML_TYPE_Q5_1, 704},     {GGML_TYPE_IQ4_NL, 2816},  {GGML_TYPE_Q8_0, 1024},
       {GGML_TYPE_Q2_K, 1024},    {GGML_TYPE_IQ2_XXS, 1024}, {GGML_TYPE_Q8_0, 1056},
       {GGML_TYPE_MXFP4, 1024},   {GGML_TYPE_MXFP4, 1056},   {GGML_TYPE_Q4_K, 1024},
       {GGML_TYPE_Q5_K, 1024},    {GGML_TYPE_Q6_K, 1024},    {GGML_TYPE_IQ2_XS, 1024},
       {GGML_TYPE_IQ3_XXS, 1024}, {GGML_TYPE_Q3_K, 1024},    {GGML_TYPE_IQ2_S, 1024},
       {GGML_TYPE_IQ3_S, 1024},   {GGML_TYPE_IQ4_XS, 1024}}};
  constexpr float kLimit = 7.0f;
  // Each configuration's rows a block reads together (vecq.cu kVariants).
  constexpr std::array<std::int64_t, 18> kRows = {1, 1, 2, 1, 2, 4, 1, 2,  2,
                                                  1, 4, 1, 4, 4, 2, 1, 16, 1};
  ASSERT_EQ(kg::VecQVariants(), static_cast<int>(kRows.size()));
  for (const Case& test : cases) {
    for (const std::int64_t nrows : {130, 129}) {
      const std::vector<std::uint8_t> bytes = Quantize(test.type, test.k, nrows, 11);
      ggml_tensor* w = Place(ggml_new_tensor_2d(c(), test.type, test.k, nrows), bytes);
      // 6 and 8: a second pass of four partly and wholly filled.
      for (const std::int64_t tokens : {1, 3, 6, 8}) {
        const std::string what = std::string(ggml_type_name(test.type)) + " k " +
                                 std::to_string(test.k) + " rows " + std::to_string(nrows) + " x " +
                                 std::to_string(tokens);
        const std::vector<float> x = Normal(12 + static_cast<std::uint64_t>(tokens),
                                            static_cast<std::size_t>(test.k * tokens));
        ggml_tensor* input = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, test.k, tokens), x);
        ggml_tensor* q8 = Place(kg::QuantizeQ8(c(), input));
        Launched(kg::RunQuantizeQ8(launch(), q8), what + " (quantize)");
        // The host's FP64 products of the dequantized weights and the
        // device's own Q8_1 activations (GGML's MMVQ is no reference here:
        // it refuses a row of 1,056 and reads past an odd row count's last
        // row).
        const std::vector<std::uint8_t> blocks = Download<std::uint8_t>(q8);
        const std::int64_t y_row = (test.k + 511) / 512 * 512 / 32;
        std::vector<double> plain(static_cast<std::size_t>(nrows * tokens));
        {
          const ggml_type_traits* traits = ggml_get_type_traits(test.type);
          const std::size_t row_bytes = ggml_row_size(test.type, test.k);
          std::vector<float> wrow(static_cast<std::size_t>(test.k));
          for (std::int64_t r = 0; r < nrows; ++r) {
            traits->to_float(bytes.data() + (static_cast<std::size_t>(r) * row_bytes), wrow.data(),
                             test.k);
            for (std::int64_t t = 0; t < tokens; ++t) {
              double sum = 0.0;
              for (std::int64_t i = 0; i < test.k; ++i) {
                const std::size_t block = static_cast<std::size_t>((t * y_row) + (i / 32)) * 36;
                ggml_fp16_t d = 0;
                std::memcpy(&d, blocks.data() + block, sizeof(d));
                const auto q =
                    static_cast<std::int8_t>(blocks[block + 4 + static_cast<std::size_t>(i % 32)]);
                sum += static_cast<double>(wrow[static_cast<std::size_t>(i)]) *
                       (static_cast<double>(ggml_fp16_to_fp32(d)) * q);
              }
              plain[static_cast<std::size_t>((t * nrows) + r)] = sum;
            }
          }
        }
        // Legacy helpers use the Q8_1 half sum (and affine helpers round
        // scale products to half). Ideal dequantized FP64 sums omit those
        // terms. Retain upstream's FP64 bound, then qualify both the original
        // and transferred kernels against independent scalar blocks.
        if (LegacyAffineOrOffset(test.type)) {
          const std::int64_t padded_rows = (nrows + 127) / 128 * 128;
          const std::size_t row_bytes = ggml_row_size(test.type, test.k);
          std::vector<std::uint8_t> reference_weights(
              row_bytes * static_cast<std::size_t>(padded_rows) + ggml_row_size(test.type, 512), 0);
          std::memcpy(reference_weights.data(), bytes.data(), bytes.size());
          auto* original_w = ggml_new_tensor_2d(c(), test.type, test.k, padded_rows);
          TensorArena::Bind(original_w, Allocate(reference_weights.size()));
          ASSERT_EQ(cudaMemcpy(original_w->data, reference_weights.data(), reference_weights.size(),
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
          ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
          kg::MarkRowPaddingReadable(original_w);
          auto* original = Place(ggml_mul_mat(c(), original_w, input));
          Launched(kg::MulMatVecQ(launch(), original), what + " original legacy helper");
          const auto all = Download(original);
          std::vector<float> helper(plain.size());
          for (std::int64_t t = 0; t < tokens; ++t) {
            std::copy_n(all.begin() + t * padded_rows, nrows, helper.begin() + t * nrows);
          }
          ExpectNear(helper, plain, 5e-4, what + " original versus FP64");
          std::fill(plain.begin(), plain.end(), 0.0);
          for (std::int64_t t = 0; t < tokens; ++t) {
            for (std::int64_t r = 0; r < nrows; ++r) {
              double sum = 0.0;
              for (std::int64_t b = 0; b < test.k / 32; ++b) {
                sum += LegacyBlockProduct(
                    test.type,
                    bytes.data() + static_cast<std::size_t>(r) * row_bytes +
                        static_cast<std::size_t>(b) * ggml_type_size(test.type),
                    blocks.data() + static_cast<std::size_t>(t * y_row + b) * 36);
              }
              plain[static_cast<std::size_t>(t * nrows + r)] = sum;
            }
          }
          ExpectNear(helper, plain, 1e-10, what + " original versus independent scalar blocks");
        }
        std::vector<double> glu(plain.size());
        for (std::size_t i = 0; i < plain.size(); ++i) {
          const double r = plain[i];
          glu[i] = Silu(std::min<double>(r, kLimit)) * std::clamp<double>(r, -kLimit, kLimit);
        }
        ggml_tensor* out = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, nrows, tokens));
        for (int v = 0; v < kg::VecQVariants(); ++v) {
          for (const bool with_glu : {false, true}) {
            const std::string name = what + " " + kg::VecQVariantName(v) + (with_glu ? " glu" : "");
            kg::VecQDesc d;
            d.w = w->data;
            d.g = with_glu ? w->data : nullptr;
            d.y = q8->data;
            d.dst = static_cast<float*>(out->data);
            d.ncols_x = static_cast<int>(test.k);
            d.nrows = static_cast<int>(nrows);
            d.stride_row = static_cast<int>(w->nb[1] / ggml_type_size(test.type));
            d.stride_expert = static_cast<int>(w->nb[2] / ggml_type_size(test.type));
            d.y_token = static_cast<int>((test.k + 511) / 512 * 512 / 32);
            d.tokens = static_cast<int>(tokens);
            d.dst_token = static_cast<int>(nrows);
            d.glu = with_glu ? 2 : 0;
            d.limit = kLimit;
            ASSERT_TRUE(Finish());
            // NaN everywhere: an output a configuration does not write shows.
            ASSERT_EQ(cudaMemset(out->data, 0xFF, ggml_nbytes(out)), cudaSuccess);
            bool takes = nrows % kRows[static_cast<std::size_t>(v)] == 0;
            if (v == 16) {
              const bool mma_type = test.type == GGML_TYPE_Q4_K || test.type == GGML_TYPE_Q5_K ||
                                    test.type == GGML_TYPE_Q6_K;
              const bool aligned = test.type == GGML_TYPE_Q6_K
                                       ? ((reinterpret_cast<std::uintptr_t>(d.w) & 1U) == 0)
                                       : ((reinterpret_cast<std::uintptr_t>(d.w) & 15U) == 0);
              takes = takes && mma_type && aligned;
            } else if (v == 17) {
              const bool p16_type = test.type == GGML_TYPE_Q4_K || test.type == GGML_TYPE_Q5_K ||
                                    test.type == GGML_TYPE_Q6_K || test.type == GGML_TYPE_Q8_0;
              takes = takes && p16_type;
            }
            ASSERT_EQ(kg::LaunchVecQ(test.type, d, v, nullptr), takes) << name;
            if (!takes) {
              continue;
            }
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << name;
            std::vector<float> got(ggml_nbytes(out) / sizeof(float));
            ASSERT_EQ(cudaMemcpy(got.data(), out->data, ggml_nbytes(out), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            // The kernel differs from the dequantized weights' products by
            // more than float rounding (IQ2_XS's and IQ3_XXS's integer scale
            // rounding, the K-quants' minimums over the unquantized sums);
            // one output of the 390 missing or misplaced is about 3e-3.
            ExpectNear(got, with_glu ? glu : plain, LegacyAffineOrOffset(test.type) ? 1e-10 : 1e-4,
                       name);
          }
        }
      }
    }
  }
}

TEST_F(Dsv4FastTest, RoutedExpertsReadOnceMatchPerTokenProducts) {
  constexpr std::int64_t kExperts = 16;
  constexpr std::int64_t kUsed = 6;
  constexpr std::int64_t kOut = 128;
  struct Case {
    ggml_type type;
    std::int64_t k;
    bool per_slot;  // the down projection's per-slot rows, else each token's row
    bool glu;
  };
  const std::array<Case, 6> cases = {{{GGML_TYPE_IQ2_XXS, 4096, false, true},
                                      {GGML_TYPE_Q2_K, 2048, true, false},
                                      {GGML_TYPE_IQ2_XS, 4096, false, true},
                                      {GGML_TYPE_IQ3_XXS, 2048, true, false},
                                      {GGML_TYPE_MXFP4, 4096, false, true},
                                      {GGML_TYPE_MXFP4, 2048, true, false}}};
  for (const Case& test : cases) {
    // Experts at a stride larger than their slices (the resident slab).
    const std::int64_t slice = static_cast<std::int64_t>(ggml_row_size(test.type, test.k)) * kOut;
    const std::int64_t stride = slice + (static_cast<std::int64_t>(ggml_type_size(test.type)) * 4);
    std::vector<std::uint8_t> up(static_cast<std::size_t>(stride * kExperts), 0);
    std::vector<std::uint8_t> gate(up.size(), 0);
    const std::vector<std::uint8_t> ub = Quantize(test.type, test.k, kOut * kExperts, 7);
    const std::vector<std::uint8_t> gb = Quantize(test.type, test.k, kOut * kExperts, 8);
    for (std::int64_t e = 0; e < kExperts; ++e) {
      std::copy_n(ub.begin() + (e * slice), slice, up.begin() + (e * stride));
      std::copy_n(gb.begin() + (e * slice), slice, gate.begin() + (e * stride));
    }
    const auto slab = [&](const std::vector<std::uint8_t>& bytes) {
      ggml_tensor* t = ggml_new_tensor_3d(c(), test.type, test.k, kOut, kExperts);
      const std::uint64_t address = Allocate(bytes.size());
      EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(address), bytes.data(),
                           bytes.size(),  // NOLINT
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
      TensorArena::Bind(t, address);
      t->nb[2] = static_cast<std::size_t>(stride);
      t->nb[3] = t->nb[2] * kExperts;
      return t;
    };
    ggml_tensor* wu = slab(up);
    ggml_tensor* wg = test.glu ? slab(gate) : nullptr;
    for (const std::int64_t tokens : {1, 3, 4}) {
      const std::string what = std::string(ggml_type_name(test.type)) + " x " +
                               std::to_string(tokens) + (test.per_slot ? " per slot" : "") +
                               (test.glu ? " glu" : "");
      const std::int64_t rows_in = test.per_slot ? kUsed : 1;
      const std::vector<float> x = Normal(9 + static_cast<std::uint64_t>(tokens),
                                          static_cast<std::size_t>(test.k * rows_in * tokens));
      ggml_tensor* input =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, test.k, rows_in, tokens), x);
      // Experts shared between tokens (token t takes t, t+1, ...), and one
      // repeated within the last token: every pair still computed.
      std::vector<std::int32_t> ids;
      for (std::int64_t t = 0; t < tokens; ++t) {
        for (std::int64_t u = 0; u < kUsed; ++u) {
          ids.push_back(static_cast<std::int32_t>((t + u) % kExperts));
        }
      }
      ids.back() = ids[ids.size() - 2];
      ggml_tensor* id_tensor = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, tokens), ids);
      ggml_tensor* q8 = Place(kg::QuantizeQ8(c(), input));
      ggml_tensor* node =
          Place(kg::VecQ(c(), wu, q8, id_tensor, tokens, test.per_slot, wg,
                         test.glu ? kg::VecQGlu::kSwigluClamp : kg::VecQGlu::kNone, 7.0f));
      const std::vector<float> got = RunVecQ(q8, node, what);
      // GGML's MMVQ with ids, and the host's clamped SwiGLU over its two.
      const auto ggml = [&](ggml_tensor* w) {
        ggml_tensor* ref = Place(ggml_mul_mat_id(c(), w, input, id_tensor));
        Launched(kg::MulMatVecQ(launch(), ref), what + " (ggml)");
        return Download(ref);
      };
      std::vector<double> want;
      const std::vector<float> u_ref = ggml(wu);
      if (test.glu) {
        const std::vector<float> g_ref = ggml(wg);
        for (std::size_t i = 0; i < u_ref.size(); ++i) {
          const double g = std::min<double>(g_ref[i], 7.0);
          const double v = std::clamp<double>(u_ref[i], -7.0, 7.0);
          want.push_back(Silu(g) * v);
        }
      } else {
        want.assign(u_ref.begin(), u_ref.end());
      }
      ExpectNear(got, want, 1e-9, what);
      // Every launch configuration built gives the same products.
      for (int v = 0; v < kg::VecQVariants(); ++v) {
        kg::VecQDesc d;
        d.w = wu->data;
        d.g = wg != nullptr ? wg->data : nullptr;
        d.y = q8->data;
        d.ids = static_cast<const std::int32_t*>(id_tensor->data);
        d.dst = static_cast<float*>(node->data);
        d.ncols_x = static_cast<int>(test.k);
        d.nrows = static_cast<int>(kOut);
        d.stride_row = static_cast<int>(wu->nb[1] / ggml_type_size(test.type));
        d.stride_expert =
            static_cast<int>(stride / static_cast<std::int64_t>(ggml_type_size(test.type)));
        const int y_row = static_cast<int>((test.k + 511) / 512 * 512 / 32);
        d.y_token = test.per_slot ? y_row * static_cast<int>(kUsed) : y_row;
        d.y_slot = test.per_slot ? y_row : 0;
        d.ids_stride = static_cast<int>(kUsed);
        d.used = static_cast<int>(kUsed);
        d.tokens = static_cast<int>(tokens);
        d.dst_token = static_cast<int>(kOut * kUsed);
        d.dst_slot = static_cast<int>(kOut);
        d.glu = test.glu ? 2 : 0;
        d.limit = 7.0f;
        ASSERT_TRUE(Finish());
        ASSERT_EQ(cudaMemset(node->data, 0, ggml_nbytes(node)), cudaSuccess);
        if (v == 16 || v == 17) {
          ASSERT_FALSE(kg::LaunchVecQ(test.type, d, v, nullptr))
              << what << " " << kg::VecQVariantName(v);
          continue;
        }
        ASSERT_TRUE(kg::LaunchVecQ(test.type, d, v, nullptr))
            << what << " " << kg::VecQVariantName(v);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> variant(ggml_nbytes(node) / sizeof(float));
        ASSERT_EQ(cudaMemcpy(variant.data(), node->data, ggml_nbytes(node), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ExpectNear(variant, want, 1e-9, what + " " + kg::VecQVariantName(v));
      }
    }
  }
}

// Track 2AM: verify 100% bit-exact row invariance across 1..16 tokens for
// single-pass 16-row VecQMmaKernel / VecQMmaQ6KKernel (variant 16) and
// block r1 w4 p16 (variant 17) against 1/4/8-token launches on Q4_K, Q5_K,
// Q6_K, and Q8_0 (unfused and fused GLU).
TEST_F(Dsv4FastTest, SinglePass16RowBitExactInvariance) {
  constexpr std::int64_t kK = 1024;
  constexpr std::int64_t kN = 128;
  constexpr std::int64_t kMaxTokens = 16;
  const std::vector<float> x_all = Normal(777, static_cast<std::size_t>(kK * kMaxTokens));
  ggml_tensor* x_full = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kMaxTokens), x_all);
  ggml_tensor* q8_full = Place(kg::QuantizeQ8(c(), x_full));
  Launched(kg::RunQuantizeQ8(launch(), q8_full), "quantize 16 rows");
  const int y_row = static_cast<int>((kK + 511) / 512 * 512 / 32);

  for (const ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
    const std::vector<std::uint8_t> w_bytes = Quantize(type, kK, kN, 801);
    const std::vector<std::uint8_t> g_bytes = Quantize(type, kK, kN, 802);
    ggml_tensor* w = Place(ggml_new_tensor_2d(c(), type, kK, kN), w_bytes);
    ggml_tensor* g = Place(ggml_new_tensor_2d(c(), type, kK, kN), g_bytes);
    ggml_tensor* out = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kN, kMaxTokens));

    auto run_variant = [&](int variant, int tokens, bool with_glu, int q8_tok_offset) {
      kg::VecQDesc d;
      d.w = w->data;
      d.g = with_glu ? g->data : nullptr;
      d.y = static_cast<const std::uint8_t*>(q8_full->data) +
            (static_cast<std::size_t>(q8_tok_offset * y_row) * 36U);
      d.dst = static_cast<float*>(out->data);
      d.ncols_x = static_cast<int>(kK);
      d.nrows = static_cast<int>(kN);
      d.stride_row = static_cast<int>(w->nb[1] / ggml_type_size(type));
      d.stride_expert = static_cast<int>(w->nb[2] / ggml_type_size(type));
      d.y_token = y_row;
      d.tokens = tokens;
      d.dst_token = static_cast<int>(kN);
      d.glu = with_glu ? 3 : 0;  // GeGLU (Gemma 4)
      d.limit = 0.0f;
      EXPECT_TRUE(Finish());
      EXPECT_EQ(cudaMemset(out->data, 0xFF, ggml_nbytes(out)), cudaSuccess);
      EXPECT_TRUE(kg::LaunchVecQ(type, d, variant, nullptr))
          << ggml_type_name(type) << " v=" << variant << " t=" << tokens << " glu=" << with_glu;
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<float> got(static_cast<std::size_t>(kN * tokens));
      EXPECT_EQ(
          cudaMemcpy(got.data(), out->data, got.size() * sizeof(float), cudaMemcpyDeviceToHost),
          cudaSuccess);
      return got;
    };

    for (const bool with_glu : {false, true}) {
      // 1. Variant 17 (block r1 w4 p16) must match variant 0 (block r1 w4 p1)
      //    and variant 7 (block r2 w4 p4) bit-for-bit across all 16 tokens.
      std::vector<float> ref_v0(static_cast<std::size_t>(kN * kMaxTokens));
      for (int t = 0; t < kMaxTokens; ++t) {
        const auto row = run_variant(0, 1, with_glu, t);
        std::copy(row.begin(), row.end(), ref_v0.begin() + static_cast<std::ptrdiff_t>(t * kN));
      }
      for (const int tokens : {9, 13, 16}) {
        const auto got_v17 = run_variant(17, tokens, with_glu, 0);
        for (int i = 0; i < static_cast<int>(kN) * tokens; ++i) {
          ASSERT_EQ(std::memcmp(&got_v17[static_cast<std::size_t>(i)],
                                &ref_v0[static_cast<std::size_t>(i)], sizeof(float)),
                    0)
              << ggml_type_name(type) << " v17 vs v0 glu=" << with_glu << " tokens=" << tokens
              << " idx=" << i << " got=" << got_v17[static_cast<std::size_t>(i)]
              << " ref=" << ref_v0[static_cast<std::size_t>(i)];
        }
      }

      // 2. Variant 16 (VecQMmaKernel / VecQMmaQ6KKernel) at 9, 13, 16 tokens
      //    must match 4-token (C1) and 8-token (C2) launches bit-for-bit!
      if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
        const auto ref_c2_lo = run_variant(16, 8, with_glu, 0);
        const auto ref_c2_hi = run_variant(16, 8, with_glu, 8);
        const auto ref_c1_0 = run_variant(16, 4, with_glu, 0);
        const auto ref_c1_3 = run_variant(16, 4, with_glu, 12);
        for (const int tokens : {9, 13, 16}) {
          const auto got_c4 = run_variant(16, tokens, with_glu, 0);
          for (int t = 0; t < tokens; ++t) {
            const auto& ref_buf = (t < 8) ? ref_c2_lo : ref_c2_hi;
            const int ref_t = t % 8;
            for (int r = 0; r < kN; ++r) {
              const float a = got_c4[static_cast<std::size_t>((t * kN) + r)];
              const float b = ref_buf[static_cast<std::size_t>((ref_t * kN) + r)];
              ASSERT_EQ(std::memcmp(&a, &b, sizeof(float)), 0)
                  << ggml_type_name(type) << " v16(t=" << tokens << ") vs v16(8) glu=" << with_glu
                  << " tok=" << t << " row=" << r << " got=" << a << " ref=" << b;
            }
          }
          if (tokens == 16) {
            for (int t = 0; t < 4; ++t) {
              for (int r = 0; r < kN; ++r) {
                ASSERT_EQ(
                    std::memcmp(&got_c4[static_cast<std::size_t>((t * kN) + r)],
                                &ref_c1_0[static_cast<std::size_t>((t * kN) + r)], sizeof(float)),
                    0);
                ASSERT_EQ(
                    std::memcmp(&got_c4[static_cast<std::size_t>(((12 + t) * kN) + r)],
                                &ref_c1_3[static_cast<std::size_t>((t * kN) + r)], sizeof(float)),
                    0);
              }
            }
          }
        }
      }
    }
  }
}

TEST_F(Dsv4FastTest, RoutingPicksTheTopExpertsAndNormalizesTheirWeights) {
  for (const std::int64_t kExperts : {128, 256}) {
    SCOPED_TRACE(kExperts);
    constexpr std::int64_t kUsed = 6;
    constexpr std::int64_t kTokens = 5;
    constexpr float kClamp = 6.103515625e-5f;
    constexpr float kScale = 1.5f;
    const std::vector<float> logits =
        Normal(21, static_cast<std::size_t>(kExperts * kTokens), 2.0f);
    const std::vector<float> bias = Normal(22, static_cast<std::size_t>(kExperts), 0.1f);
    ggml_tensor* l = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kExperts, kTokens), logits);
    ggml_tensor* b = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), bias);
    ggml_tensor* route =
        Place(kg::Dsv4Route(c(), l, b, nullptr, nullptr, kUsed, true, kClamp, kScale));
    Launched(kg::RunDsv4Route(launch(), route), "route");
    const std::vector<std::int32_t> got = Download<std::int32_t>(route);
    // The hash layers' form: the table's experts, their weights the same way.
    std::vector<std::int32_t> table(static_cast<std::size_t>(kUsed * 10));
    for (std::size_t i = 0; i < table.size(); ++i) {
      table[i] = static_cast<std::int32_t>((i * 37) % static_cast<std::size_t>(kExperts));
    }
    const std::vector<std::int32_t> tokens = {3, 0, 9, 3, 7};
    ggml_tensor* tab = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, 10), table);
    ggml_tensor* tok = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kTokens), tokens);
    ggml_tensor* hashed =
        Place(kg::Dsv4Route(c(), l, nullptr, tab, tok, kUsed, true, kClamp, 1.0f));
    Launched(kg::RunDsv4Route(launch(), hashed), "hashed route");
    const std::vector<std::int32_t> got_hashed = Download<std::int32_t>(hashed);
    for (std::int64_t t = 0; t < kTokens; ++t) {
      std::vector<double> p(static_cast<std::size_t>(kExperts));
      std::vector<std::pair<double, int>> sel;
      for (int e = 0; e < kExperts; ++e) {
        const double v = logits[static_cast<std::size_t>((t * kExperts) + e)];
        p[static_cast<std::size_t>(e)] = std::sqrt(v > 20.0 ? v : std::log1p(std::exp(v)));
        sel.emplace_back(p[static_cast<std::size_t>(e)] + bias[static_cast<std::size_t>(e)], -e);
      }
      std::ranges::sort(sel, std::greater<>());
      const auto check = [&](const std::vector<std::int32_t>& out, std::vector<int> want_ids,
                             double scale, const std::string& what) {
        double sum = 0.0;
        for (const int e : want_ids) {
          sum += p[static_cast<std::size_t>(e)];
        }
        for (std::int64_t k = 0; k < kUsed; ++k) {
          const auto at = static_cast<std::size_t>((t * 2 * kUsed) + k);
          EXPECT_EQ(out[at], want_ids[static_cast<std::size_t>(k)]) << what << " token " << t;
          float w = 0.0f;
          std::memcpy(&w, &out[at + kUsed], sizeof(w));
          const double want = p[static_cast<std::size_t>(want_ids[static_cast<std::size_t>(k)])] /
                              std::max<double>(sum, kClamp) * scale;
          EXPECT_NEAR(w, want, (1e-5 * std::abs(want)) + 1e-7) << what << " token " << t;
        }
      };
      std::vector<int> top;
      top.reserve(kUsed);
      for (std::int64_t k = 0; k < kUsed; ++k) {
        top.push_back(-sel[static_cast<std::size_t>(k)].second);
      }
      check(got, top, kScale, "biased");
      std::vector<int> listed;
      listed.reserve(kUsed);
      for (std::int64_t k = 0; k < kUsed; ++k) {
        listed.push_back(
            table[static_cast<std::size_t>((tokens[static_cast<std::size_t>(t)] * kUsed) + k)]);
      }
      check(got_hashed, listed, 1.0, "hashed");
    }
  }
}

TEST_F(Dsv4FastTest, CombineIsTheWeightedSumPlusTheSharedExpert) {
  constexpr std::int64_t kN = 4096;
  constexpr std::int64_t kUsed = 6;
  constexpr std::int64_t kTokens = 3;
  const std::vector<float> down = Normal(31, kN * kUsed * kTokens);
  const std::vector<float> shared = Normal(32, kN * kTokens);
  const std::vector<float> logits = Normal(33, 256 * kTokens);
  ggml_tensor* l = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 256, kTokens), logits);
  ggml_tensor* b =
      Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 256), std::vector<float>(256, 0.0f));
  ggml_tensor* route = Place(kg::Dsv4Route(c(), l, b, nullptr, nullptr, kUsed, true, 1e-4f, 1.0f));
  Launched(kg::RunDsv4Route(launch(), route), "route");
  const std::vector<std::int32_t> r = Download<std::int32_t>(route);
  ggml_tensor* d = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kN, kUsed, kTokens), down);
  ggml_tensor* s = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kN, kTokens), shared);
  ggml_tensor* out = Place(kg::Dsv4Combine(c(), d, route, s));
  Launched(kg::RunDsv4Combine(launch(), out), "combine");
  const std::vector<float> got = Download(out);
  std::vector<double> want(static_cast<std::size_t>(kN * kTokens));
  for (std::int64_t t = 0; t < kTokens; ++t) {
    for (std::int64_t i = 0; i < kN; ++i) {
      double v = shared[static_cast<std::size_t>((t * kN) + i)];
      for (std::int64_t k = 0; k < kUsed; ++k) {
        float w = 0.0f;
        std::memcpy(&w, &r[static_cast<std::size_t>((t * 2 * kUsed) + kUsed + k)], sizeof(w));
        v += static_cast<double>(w) * down[static_cast<std::size_t>((((t * kUsed) + k) * kN) + i)];
      }
      want[static_cast<std::size_t>((t * kN) + i)] = v;
    }
  }
  ExpectNear(got, want, 1e-12, "combine");
}

TEST_F(Dsv4FastTest, OrderedReductionMatchesSeparateGgmlProductsAndAdds) {
  // One token, the first wide chunk and the admitted maximum exercise
  // both grid dimensions. Compare the actual GPU primitives, including
  // cancellation, signed zero, subnormals and large finite magnitudes.
  constexpr std::array<float, 8> pattern = {0.0f,
                                            -0.0f,
                                            std::numeric_limits<float>::denorm_min(),
                                            -std::numeric_limits<float>::denorm_min(),
                                            1e20f,
                                            -1e20f,
                                            1.0f,
                                            1.0000001f};
  for (const auto [kWidth, kSlots, rows] :
       std::array<std::array<std::int64_t, 3>, 13>{{{4096, 6, 1},
                                                    {4096, 6, 9},
                                                    {4096, 6, 4096},
                                                    {257, 1, 2},
                                                    {257, 3, 9},
                                                    {513, 9, 3},
                                                    {7, 2, 65536},
                                                    {257, 4, 3},
                                                    {257, 5, 3},
                                                    {257, 7, 3},
                                                    {257, 8, 3},
                                                    {7, 9, 65536},
                                                    {65535 * 256 + 1, 1, 1}}}) {
    SCOPED_TRACE(::testing::Message() << kWidth << "/" << kSlots << "/" << rows);
    std::vector<float> input(static_cast<std::size_t>(kWidth * kSlots * rows));
    for (std::size_t i = 0; i < input.size(); ++i) {
      input[i] = pattern[(i + (i / static_cast<std::size_t>(kWidth))) % pattern.size()];
    }
    const auto weights = Normal(903, static_cast<std::size_t>(kSlots * rows), 0.25f);
    auto* down = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, kSlots, rows), input);
    auto* scale = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kSlots, rows), weights);
    auto* product = Place(ggml_mul(c(), down, scale));
    Launched(kg::Mul(launch(), product), "ordinary slot products");
    auto* ordinary = ggml_view_2d(c(), product, kWidth, rows, product->nb[2], 0);
    ordinary->data = product->data;
    for (std::int64_t slot = 1; slot < kSlots; ++slot) {
      auto* view = ggml_view_2d(c(), product, kWidth, rows, product->nb[2],
                                static_cast<std::size_t>(slot) * product->nb[1]);
      view->data = static_cast<std::byte*>(product->data) + view->view_offs;
      auto* sum = Place(ggml_add(c(), ordinary, view));
      Launched(kg::Add(launch(), sum), "ordinary ordered sum");
      ordinary = sum;
    }
    auto* fused = kg::Dsv4OrderedReduce(c(), down, scale);
    const auto bytes = ggml_nbytes(fused);
    const auto address = Allocate(bytes + 256);
    TensorArena::Bind(fused, address);
    const std::array<std::uint8_t, 256> guard = [] {
      std::array<std::uint8_t, 256> value{};
      value.fill(0xa7);
      return value;
    }();
    EXPECT_EQ(cudaMemcpy(static_cast<std::byte*>(fused->data) + bytes, guard.data(), guard.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    Launched(kg::RunDsv4OrderedReduce(launch(), fused), "ordered weighted reduction");
    const auto want = Download(ordinary);
    const auto got = Download(fused);
    ASSERT_EQ(got.size(), want.size());
    EXPECT_EQ(std::memcmp(got.data(), want.data(), bytes), 0) << rows << " rows";
    std::array<std::uint8_t, 256> after{};
    EXPECT_EQ(cudaMemcpy(after.data(), static_cast<std::byte*>(fused->data) + bytes, after.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(after, guard);
  }
}

TEST_F(Dsv4FastTest, OrderedReductionRefusesInvalidBoundsAndAliasesBeforeLaunch) {
  auto* down = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4096, 6, 1));
  auto* weights = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, 6, 1));
  auto* out = Place(kg::Dsv4OrderedReduce(c(), down, weights), std::vector<float>(4096, 17.0f));
  const kg::Dsv4WeightedReduce good{.down = {down, Bytes(ggml_nbytes(down))},
                                    .weights = {weights, Bytes(ggml_nbytes(weights))},
                                    .values = {out, Bytes(ggml_nbytes(out))}};
  ASSERT_TRUE(kg::CheckDsv4OrderedReduce(out).has_value());
  auto short_input = good;
  short_input.down.bytes = Bytes(ggml_nbytes(down) - sizeof(float));
  EXPECT_FALSE(kg::RunDsv4WeightedReduce(launch(), short_input).has_value());
  auto wrapping = good;
  wrapping.down.bytes = Bytes(std::numeric_limits<std::uint64_t>::max());
  EXPECT_FALSE(kg::RunDsv4WeightedReduce(launch(), wrapping).has_value());
  auto alias = *out;
  alias.data = down->data;
  auto overlap = good;
  overlap.values.tensor = &alias;
  EXPECT_FALSE(kg::RunDsv4WeightedReduce(launch(), overlap).has_value());
  auto unaligned = *out;
  unaligned.data = static_cast<std::byte*>(out->data) + 1;
  auto bad_address = good;
  bad_address.values.tensor = &unaligned;
  EXPECT_FALSE(kg::RunDsv4WeightedReduce(launch(), bad_address).has_value());
  auto pitched = *down;
  pitched.nb[2] += sizeof(float);
  auto bad_stride = good;
  bad_stride.down.tensor = &pitched;
  EXPECT_FALSE(kg::RunDsv4WeightedReduce(launch(), bad_stride).has_value());
  auto extra = *out;
  extra.src[2] = weights;
  EXPECT_FALSE(kg::RunDsv4OrderedReduce(launch(), &extra).has_value());
  for (const auto extent : {std::int64_t{0}, std::int64_t{-1}, INT64_MAX}) {
    for (int dim = 0; dim < 3; ++dim) {
      auto invalid = *down;
      invalid.ne[dim] = extent;
      EXPECT_FALSE(kg::Dsv4WeightedReduceFits(&invalid, weights));
      EXPECT_EQ(kg::Dsv4OrderedReduce(c(), &invalid, weights), nullptr);
    }
  }
  // A shape whose canonical prefixes overflow must fail before ggml_nbytes.
  auto huge = *down;
  huge.ne[0] = INT64_MAX / 4;
  huge.nb[1] = static_cast<std::size_t>(huge.ne[0]) * 4;
  EXPECT_FALSE(kg::Dsv4WeightedReduceFits(&huge, weights));
  auto short_output = good;
  short_output.values.bytes = Bytes(ggml_nbytes(out) - 1);
  EXPECT_FALSE(kg::RunDsv4WeightedReduce(launch(), short_output));
  const auto unchanged = Download(out);
  EXPECT_TRUE(std::ranges::all_of(unchanged, [](float value) { return value == 17.0f; }));
}

TEST_F(Dsv4FastTest, TheHyperConnectionPreMixMatchesFp64) {
  constexpr std::int64_t kWidth = 4096;
  constexpr std::int64_t kHc = 4;
  constexpr std::int64_t kMixes = 24;
  constexpr float kRmsEps = 1e-6f;
  constexpr float kHcEps = 1e-6f;
  constexpr int kIterations = 20;
  for (const std::int64_t tokens : {1, 4, 5}) {
    const std::string what = "hc pre x " + std::to_string(tokens);
    const std::vector<float> x = Normal(41 + static_cast<std::uint64_t>(tokens),
                                        static_cast<std::size_t>(kWidth * kHc * tokens));
    const std::vector<float> fn =
        Normal(42, static_cast<std::size_t>(kWidth * kHc * kMixes), 0.01f);
    const std::vector<float> scale = {0.7f, 1.3f, 0.9f};
    const std::vector<float> base = Normal(43, kMixes, 0.5f);
    const std::vector<float> norm = Normal(44, kWidth, 0.3f);
    ggml_tensor* xt = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, kHc, tokens), x);
    ggml_tensor* ft = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth * kHc, kMixes), fn);
    ggml_tensor* st = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), scale);
    ggml_tensor* bt = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kMixes), base);
    ggml_tensor* nt = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kWidth), norm);
    ggml_tensor* mix = Place(kg::Dsv4HcMix(c(), xt, ft));
    ggml_tensor* pre = Place(kg::Dsv4HcPre(c(), mix, xt, st, bt, nt, kRmsEps, kHcEps, kIterations));
    Launched(kg::RunDsv4HcMix(launch(), mix), what);
    Launched(kg::RunDsv4HcPre(launch(), pre), what);
    const std::vector<float> got = Download(pre);
    std::vector<double> want(got.size());
    for (std::int64_t t = 0; t < tokens; ++t) {
      const float* xs = x.data() + (t * kWidth * kHc);
      double ss = 0.0;
      for (std::int64_t k = 0; k < kWidth * kHc; ++k) {
        ss += static_cast<double>(xs[k]) * xs[k];
      }
      const double rms = 1.0 / std::sqrt((ss / static_cast<double>(kWidth * kHc)) + kRmsEps);
      std::array<double, kMixes> m{};
      for (std::int64_t j = 0; j < kMixes; ++j) {
        double dot = 0.0;
        for (std::int64_t k = 0; k < kWidth * kHc; ++k) {
          dot += static_cast<double>(fn[static_cast<std::size_t>((j * kWidth * kHc) + k)]) * xs[k];
        }
        m[static_cast<std::size_t>(j)] = dot * rms;
      }
      std::array<double, kHc> p{};
      double* tail = want.data() + (tokens * kWidth) + (t * kg::kDsv4HcTail);
      for (std::int64_t h = 0; h < kHc; ++h) {
        p[static_cast<std::size_t>(h)] = Sigmoid((m[static_cast<std::size_t>(h)] * scale[0]) +
                                                 base[static_cast<std::size_t>(h)]) +
                                         kHcEps;
        tail[h] = 2.0 * Sigmoid((m[static_cast<std::size_t>(kHc + h)] * scale[1]) +
                                base[static_cast<std::size_t>(kHc + h)]);
      }
      std::array<double, kHc * kHc> comb{};
      for (std::int64_t isrc = 0; isrc < kHc; ++isrc) {
        double mx = -1e300;
        for (std::int64_t idst = 0; idst < kHc; ++idst) {
          const auto idx = static_cast<std::size_t>(idst + (kHc * isrc));
          comb[idx] = (m[(2 * kHc) + idx] * scale[2]) + base[(2 * kHc) + idx];
          mx = std::max(mx, comb[idx]);
        }
        double sum = 0.0;
        for (std::int64_t idst = 0; idst < kHc; ++idst) {
          const auto idx = static_cast<std::size_t>(idst + (kHc * isrc));
          comb[idx] = std::exp(comb[idx] - mx);
          sum += comb[idx];
        }
        for (std::int64_t idst = 0; idst < kHc; ++idst) {
          const auto idx = static_cast<std::size_t>(idst + (kHc * isrc));
          comb[idx] = (comb[idx] / sum) + kHcEps;
        }
      }
      const auto normalize = [&](bool columns) {
        for (std::int64_t a = 0; a < kHc; ++a) {
          double sum = kHcEps;
          for (std::int64_t b2 = 0; b2 < kHc; ++b2) {
            sum += comb[static_cast<std::size_t>(columns ? a + (kHc * b2) : b2 + (kHc * a))];
          }
          for (std::int64_t b2 = 0; b2 < kHc; ++b2) {
            comb[static_cast<std::size_t>(columns ? a + (kHc * b2) : b2 + (kHc * a))] /= sum;
          }
        }
      };
      normalize(true);
      for (int i = 1; i < kIterations; ++i) {
        normalize(false);
        normalize(true);
      }
      for (std::size_t idx = 0; idx < comb.size(); ++idx) {
        tail[kHc + static_cast<std::int64_t>(idx)] = comb[idx];
      }
      std::vector<double> y(static_cast<std::size_t>(kWidth));
      double yy = 0.0;
      for (std::int64_t i = 0; i < kWidth; ++i) {
        double v = 0.0;
        for (std::int64_t h = 0; h < kHc; ++h) {
          v += static_cast<double>(xs[(h * kWidth) + i]) * p[static_cast<std::size_t>(h)];
        }
        y[static_cast<std::size_t>(i)] = v;
        yy += v * v;
      }
      const double r = 1.0 / std::sqrt((yy / static_cast<double>(kWidth)) + kRmsEps);
      for (std::int64_t i = 0; i < kWidth; ++i) {
        want[static_cast<std::size_t>((t * kWidth) + i)] =
            y[static_cast<std::size_t>(i)] * r * norm[static_cast<std::size_t>(i)];
      }
    }
    // The tails' unused floats (after post and comb) are not written.
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t j = kHc + (kHc * kHc); j < kg::kDsv4HcTail; ++j) {
        const auto at = static_cast<std::size_t>((tokens * kWidth) + (t * kg::kDsv4HcTail) + j);
        want[at] = got[at];
      }
    }
    ExpectNear(got, want, 1e-9, what);
  }
}

// F16 and BF16 mixing weights (the community GGUF's are F16) widen to
// their exact F32 values: the mix's partial sums equal the F32 weights'
// launch over those values bit for bit, at one token and several. A
// quantized type is refused (the graph takes GGML's product for it).
TEST_F(Dsv4FastTest, TheMixReadsF16AndBf16WeightsAsTheirF32Values) {
  constexpr std::int64_t kWidth = 4096;
  constexpr std::int64_t kHc = 4;
  constexpr std::int64_t kMixes = 24;
  constexpr std::int64_t kFlat = kWidth * kHc;
  const std::vector<float> source = Normal(61, static_cast<std::size_t>(kFlat * kMixes), 0.01f);
  std::vector<ggml_fp16_t> f16(source.size());
  std::vector<ggml_bf16_t> bf16(source.size());
  ggml_fp32_to_fp16_row(source.data(), f16.data(), static_cast<std::int64_t>(source.size()));
  ggml_fp32_to_bf16_row(source.data(), bf16.data(), static_cast<std::int64_t>(source.size()));
  std::vector<float> f16_wide(source.size());
  std::vector<float> bf16_wide(source.size());
  ggml_fp16_to_fp32_row(f16.data(), f16_wide.data(), static_cast<std::int64_t>(source.size()));
  ggml_bf16_to_fp32_row(bf16.data(), bf16_wide.data(), static_cast<std::int64_t>(source.size()));
  for (const std::int64_t tokens : {1, 5}) {
    const std::vector<float> x =
        Normal(62 + static_cast<std::uint64_t>(tokens), static_cast<std::size_t>(kFlat * tokens));
    ggml_tensor* xt = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, kHc, tokens), x);
    const auto mixed = [&](ggml_tensor* weights) {
      ggml_tensor* mix = Place(kg::Dsv4HcMix(c(), xt, weights));
      Launched(kg::RunDsv4HcMix(launch(), mix),
               std::format("{} x {}", ggml_type_name(weights->type), tokens));
      return Download(mix);
    };
    const auto f32_of = [&](const std::vector<float>& values) {
      return mixed(Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kFlat, kMixes), values));
    };
    const std::vector<float> half_got =
        mixed(Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kFlat, kMixes), f16));
    const std::vector<float> half_want = f32_of(f16_wide);
    ASSERT_EQ(half_got.size(), half_want.size());
    EXPECT_EQ(std::memcmp(half_got.data(), half_want.data(), half_got.size() * sizeof(float)), 0)
        << "F16 x " << tokens;
    const std::vector<float> bf16_got =
        mixed(Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kFlat, kMixes), bf16));
    const std::vector<float> bf16_want = f32_of(bf16_wide);
    ASSERT_EQ(bf16_got.size(), bf16_want.size());
    EXPECT_EQ(std::memcmp(bf16_got.data(), bf16_want.data(), bf16_got.size() * sizeof(float)), 0)
        << "BF16 x " << tokens;
  }
  EXPECT_TRUE(kg::Dsv4HcMixWeightType(GGML_TYPE_F32));
  EXPECT_TRUE(kg::Dsv4HcMixWeightType(GGML_TYPE_F16));
  EXPECT_TRUE(kg::Dsv4HcMixWeightType(GGML_TYPE_BF16));
  EXPECT_FALSE(kg::Dsv4HcMixWeightType(GGML_TYPE_Q8_0));
  ggml_tensor* xt = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, kHc, 1));
  ggml_tensor* quantized = Place(ggml_new_tensor_2d(c(), GGML_TYPE_Q8_0, kFlat, kMixes));
  EXPECT_EQ(kg::Dsv4HcMix(c(), xt, quantized), nullptr);
  ggml_tensor* valid = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kFlat, kMixes));
  ggml_tensor* forged = kg::Dsv4HcMix(c(), xt, valid);
  ASSERT_NE(forged, nullptr);
  Place(forged);
  forged->src[1] = quantized;
  EXPECT_FALSE(kg::CheckDsv4HcMix(forged).has_value());
}

TEST_F(Dsv4FastTest, TheCompressorMatchesFp64AndGivesZerosForMaskedBlocks) {
  for (const bool overlap : {true, false}) {
    const std::int64_t ratio = overlap ? 4 : 128;
    const std::int64_t head = 512;
    const std::int64_t channels = overlap ? 2 * head : head;
    const std::int64_t state_rows = overlap ? 2 * ratio : ratio;
    const std::int64_t tokens = 3;
    const std::int64_t blocks = 2;
    const std::int64_t per_block = overlap ? 2 * ratio : ratio;
    const std::string what = overlap ? "csa" : "hca";
    const std::vector<float> skv = Normal(51, static_cast<std::size_t>(channels * state_rows));
    const std::vector<float> ssc = Normal(52, static_cast<std::size_t>(channels * state_rows));
    const std::vector<float> kv = Normal(53, static_cast<std::size_t>(channels * tokens));
    const std::vector<float> sc = Normal(54, static_cast<std::size_t>(channels * tokens));
    // Block 0 reads real rows; block 1 only the zero row (or out of range),
    // as a dummy block does.
    std::vector<std::int32_t> read(static_cast<std::size_t>(per_block * blocks));
    const auto zero = static_cast<std::int32_t>(state_rows + tokens);
    std::mt19937 random(55);  // NOLINT(bugprone-random-generator-seed): reproducible
    for (std::int64_t i = 0; i < per_block * blocks; ++i) {
      const bool dummy = overlap ? (i / ratio) % 2 == 1 : i >= ratio;
      read[static_cast<std::size_t>(i)] =
          dummy ? zero : static_cast<std::int32_t>(random() % static_cast<unsigned>(zero));
    }
    ggml_tensor* a = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, channels, state_rows), skv);
    ggml_tensor* b = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, channels, state_rows), ssc);
    ggml_tensor* k = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, channels, tokens), kv);
    ggml_tensor* s = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, channels, tokens), sc);
    ggml_tensor* r = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, per_block * blocks), read);
    ggml_tensor* out = Place(kg::Dsv4Compress(c(), a, b, k, s, r, ratio, overlap));
    Launched(kg::RunDsv4Compress(launch(), out), what);
    const std::vector<float> got = Download(out);
    std::vector<double> want(got.size(), 0.0);
    const std::int64_t n_read = ratio * blocks;
    for (std::int64_t blk = 0; blk < blocks; ++blk) {
      for (std::int64_t ch = 0; ch < head; ++ch) {
        std::vector<std::pair<double, double>> terms;
        for (std::int64_t j = 0; j < per_block; ++j) {
          const bool second = overlap && j >= ratio;
          const std::int64_t index =
              second ? n_read + (blk * ratio) + (j - ratio) : (blk * ratio) + j;
          const std::int64_t row = read[static_cast<std::size_t>(index)];
          const std::int64_t col = second ? head + ch : ch;
          if (row < state_rows) {
            terms.emplace_back(ssc[static_cast<std::size_t>((row * channels) + col)],
                               skv[static_cast<std::size_t>((row * channels) + col)]);
          } else if (row < state_rows + tokens) {
            terms.emplace_back(sc[static_cast<std::size_t>(((row - state_rows) * channels) + col)],
                               kv[static_cast<std::size_t>(((row - state_rows) * channels) + col)]);
          }
        }
        if (terms.empty()) {
          continue;  // every score -inf: zeros
        }
        double mx = -1e300;
        for (const auto& [score, value] : terms) {
          mx = std::max(mx, score);
        }
        double sum = 0.0;
        double acc = 0.0;
        for (const auto& [score, value] : terms) {
          sum += std::exp(score - mx);
          acc += std::exp(score - mx) * value;
        }
        want[static_cast<std::size_t>((blk * head) + ch)] = acc / sum;
      }
    }
    ExpectNear(got, want, 1e-10, what);
    for (std::int64_t ch = 0; ch < head; ++ch) {
      EXPECT_EQ(got[static_cast<std::size_t>(head + ch)], 0.0f) << what << ": the dummy block";
    }
  }
}

TEST_F(Dsv4FastTest, TheChecksRefuseWhatTheKernelsDoNotTake) {
  const std::vector<std::uint8_t> bytes = Quantize(GGML_TYPE_Q8_0, 1024, 64, 3);
  ggml_tensor* w = Place(ggml_new_tensor_2d(c(), GGML_TYPE_Q8_0, 1024, 64), bytes);
  // Seventeen tokens: more than a vecq takes.
  ggml_tensor* x17 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1024, 17));
  ggml_tensor* q17 = Place(kg::QuantizeQ8(c(), x17));
  EXPECT_FALSE(kg::CheckVecQ(Place(kg::VecQ(c(), w, q17, nullptr, 17, false))).has_value());
  // A gate of another type.
  const std::vector<std::uint8_t> other = Quantize(GGML_TYPE_Q5_K, 1024, 64, 4);
  ggml_tensor* g = Place(ggml_new_tensor_2d(c(), GGML_TYPE_Q5_K, 1024, 64), other);
  ggml_tensor* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1024, 2));
  ggml_tensor* q = Place(kg::QuantizeQ8(c(), x));
  EXPECT_FALSE(kg::CheckVecQ(Place(kg::VecQ(c(), w, q, nullptr, 2, false, g, kg::VecQGlu::kSwiglu)))
                   .has_value());
  // A GLU without gate weights.
  EXPECT_FALSE(
      kg::CheckVecQ(Place(kg::VecQ(c(), w, q, nullptr, 2, false, nullptr, kg::VecQGlu::kSwiglu)))
          .has_value());
  // Activations quantized for another row count.
  ggml_tensor* x3 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1024, 3));
  ggml_tensor* q3 = Place(kg::QuantizeQ8(c(), x3));
  EXPECT_FALSE(kg::CheckVecQ(Place(kg::VecQ(c(), w, q3, nullptr, 2, false))).has_value());
  EXPECT_TRUE(kg::CheckVecQ(Place(kg::VecQ(c(), w, q, nullptr, 2, false))).has_value());
  // Routing beyond the kernel's 1024 expert lanes.
  ggml_tensor* l = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1025, 2));
  ggml_tensor* bias = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 1025));
  EXPECT_FALSE(
      kg::CheckDsv4Route(Place(kg::Dsv4Route(c(), l, bias, nullptr, nullptr, 6, true, 1e-4f, 1.0f)))
          .has_value());
  // Read indices not a whole number of blocks.
  ggml_tensor* sk = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1024, 8));
  ggml_tensor* ss = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1024, 8));
  ggml_tensor* ck = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1024, 1));
  ggml_tensor* cs = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1024, 1));
  ggml_tensor* r7 = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 7));
  ggml_tensor* comp = kg::Dsv4Compress(c(), sk, ss, ck, cs, r7, 4, true);
  EXPECT_FALSE(kg::CheckDsv4Compress(Place(comp)).has_value());
}

TEST_F(Dsv4FastTest, TheRegistryDeclaresAndBindsTheFastPlansImplementations) {
  auto registry = llmp::execution::Registry::Create(kg::Implementations());
  ASSERT_TRUE(registry.has_value());
  for (const std::string_view name :
       {kg::kQuantizeQ8Name, kg::kVecQName, kg::kDsv4RouteName, kg::kDsv4CombineName,
        kg::kDsv4HcMixName, kg::kDsv4HcPreName, kg::kDsv4CompressName,
        std::string_view{kg::kDsv4WeightedReduceName}}) {
    bool found = false;
    for (const llmp::execution::Implementation& implementation : kg::Implementations()) {
      if (implementation.name == name) {
        found = true;
        EXPECT_TRUE(kg::Kernel::Bind(implementation).has_value()) << name;
      }
    }
    EXPECT_TRUE(found) << name;
  }
}

// ---------------------------------------------------------------- sparse
// attention

// The indexer's inputs with small integer values and weights of a few
// powers of two, so every score is exact in F32 whatever the summation
// order: the kernels' scores equal the host's, and many of them tie.
struct LidCase {
  std::int64_t rows = 0;
  std::int64_t n_kv = 0;
  std::vector<float> q;               // [128, 64, rows]
  std::vector<ggml_fp16_t> k;         // [128, n_kv]
  std::vector<float> w;               // [64, rows]
  std::vector<std::int32_t> visible;  // [rows]
};

LidCase MakeLid(std::int64_t rows, std::int64_t n_kv, std::uint64_t seed) {
  LidCase c;
  c.rows = rows;
  c.n_kv = n_kv;
  std::mt19937_64 random(seed);
  std::uniform_int_distribution<int> small(-2, 2);
  c.q.resize(static_cast<std::size_t>(std::int64_t{128} * 64 * rows));
  for (float& v : c.q) {
    v = static_cast<float>(small(random));
  }
  c.k.resize(static_cast<std::size_t>(128 * n_kv));
  for (ggml_fp16_t& v : c.k) {
    v = ggml_fp32_to_fp16(static_cast<float>(small(random)));
  }
  const std::array<float, 5> weights = {-1.0f, -0.5f, 0.5f, 1.0f, 2.0f};
  c.w.resize(static_cast<std::size_t>(64 * rows));
  for (float& v : c.w) {
    v = weights[random() % weights.size()];
  }
  c.visible.resize(static_cast<std::size_t>(rows));
  for (std::int64_t r = 0; r < rows; ++r) {
    // The whole cache, a few rows, none, fewer than the selection, and
    // anything between.
    const std::array<std::int64_t, 5> fixed = {n_kv, 1, 0, 300, n_kv - 3};
    c.visible[static_cast<std::size_t>(r)] = static_cast<std::int32_t>(
        r < 5 ? std::min(fixed[static_cast<std::size_t>(r)], n_kv)
              : static_cast<std::int64_t>(random() % static_cast<std::uint64_t>(n_kv + 1)));
  }
  return c;
}

// The host's selection: each row's `top` best visible rows by score, the
// lower row first among equals, listed in ascending order, -1 after.
std::vector<std::int32_t> HostLidTopK(const LidCase& c, std::int64_t top) {
  std::vector<std::int32_t> out(static_cast<std::size_t>(top * c.rows), -1);
  for (std::int64_t r = 0; r < c.rows; ++r) {
    const std::int64_t n = std::min<std::int64_t>(c.visible[static_cast<std::size_t>(r)], c.n_kv);
    std::vector<std::pair<double, std::int32_t>> scored;
    for (std::int64_t j = 0; j < n; ++j) {
      double score = 0.0;
      for (std::int64_t h = 0; h < 64; ++h) {
        double dot = 0.0;
        for (std::int64_t d = 0; d < 128; ++d) {
          dot +=
              static_cast<double>(c.q[static_cast<std::size_t>((((r * 64) + h) * 128) + d)]) *
              static_cast<double>(ggml_fp16_to_fp32(c.k[static_cast<std::size_t>((j * 128) + d)]));
        }
        score +=
            static_cast<double>(c.w[static_cast<std::size_t>((r * 64) + h)]) * std::max(dot, 0.0);
      }
      scored.emplace_back(score, static_cast<std::int32_t>(j));
    }
    std::ranges::sort(scored, [](const auto& a, const auto& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    std::vector<std::int32_t> kept;
    for (std::size_t i = 0; i < std::min<std::size_t>(scored.size(), static_cast<std::size_t>(top));
         ++i) {
      kept.push_back(scored[i].second);
    }
    std::ranges::sort(kept);
    std::ranges::copy(kept, out.begin() + (r * top));
  }
  return out;
}

TEST_F(Dsv4FastTest, TheIndexerSelectsItsBestRowsTiesToTheLowerRow) {
  // A few rows over many keys select in two stages (slices of 2,048).
  for (const auto& [rows, keys] : {std::pair<std::int64_t, std::int64_t>{1, 1536},
                                   {2, 1536},
                                   {3, 1536},
                                   {4, 1536},
                                   {9, 1536},
                                   {37, 1536},
                                   {1, 20480},
                                   {3, 20480},
                                   {9, 5000}}) {
    const std::string what = std::to_string(rows) + " rows, " + std::to_string(keys) + " keys";
    const LidCase lc = MakeLid(rows, keys, 60 + static_cast<std::uint64_t>(rows + keys));
    ggml_tensor* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 128, 64, rows), lc.q);
    ggml_tensor* k = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 128, lc.n_kv), lc.k);
    ggml_tensor* w = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 64, rows), lc.w);
    ggml_tensor* v = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows), lc.visible);
    ggml_tensor* top = Place(kg::Dsv4LidTopK(c(), q, k, w, v, 512));
    Launched(kg::RunDsv4LidTopK(launch(), top), what);
    const std::vector<std::int32_t> got = Download<std::int32_t>(top);
    EXPECT_EQ(got, HostLidTopK(lc, 512)) << what;
    // And again, bit for bit.
    ggml_tensor* again = Place(kg::Dsv4LidTopK(c(), q, k, w, v, 512));
    Launched(kg::RunDsv4LidTopK(launch(), again), what);
    EXPECT_EQ(Download<std::int32_t>(again), got) << what << ": a repeat";
  }
}

// Past kDsv4LidScratch the rows are scored in groups; each row's selection
// is its own, the same as a node of that row alone.
TEST_F(Dsv4FastTest, TheIndexersRowGroupsSelectAsEachRowAlone) {
  constexpr std::int64_t kRows = 600;
  constexpr std::int64_t kKeys = 65536;
  ASSERT_GT(kRows * kKeys * 4, kg::kDsv4LidScratch);
  const LidCase lc = MakeLid(kRows, kKeys, 77);
  ggml_tensor* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 128, 64, kRows), lc.q);
  ggml_tensor* k = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 128, kKeys), lc.k);
  ggml_tensor* w = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 64, kRows), lc.w);
  ggml_tensor* v = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kRows), lc.visible);
  ggml_tensor* top = Place(kg::Dsv4LidTopK(c(), q, k, w, v, 512));
  auto scratch = kg::PlanDsv4LidTopK(launch(), top);
  ASSERT_TRUE(scratch.has_value());
  EXPECT_LE(*scratch, static_cast<std::uint64_t>(kg::kDsv4LidScratch));
  Launched(kg::RunDsv4LidTopK(launch(), top), "600 rows");
  const std::vector<std::int32_t> got = Download<std::int32_t>(top);
  for (const std::int64_t r : {0, 1, 3, 5, 511, 512, 599}) {
    ggml_tensor* q1 = ggml_view_3d(c(), q, 128, 64, 1, q->nb[1], q->nb[2],
                                   static_cast<std::size_t>(r) * q->nb[2]);
    ggml_tensor* w1 = ggml_view_2d(c(), w, 64, 1, w->nb[1], static_cast<std::size_t>(r) * w->nb[1]);
    ggml_tensor* v1 = ggml_view_1d(c(), v, 1, static_cast<std::size_t>(r) * sizeof(std::int32_t));
    for (ggml_tensor* view : {q1, w1, v1}) {
      TensorArena::Bind(view, Address(view->view_src) + view->view_offs);
    }
    ggml_tensor* one = Place(kg::Dsv4LidTopK(c(), q1, k, w1, v1, 512));
    Launched(kg::RunDsv4LidTopK(launch(), one), "row " + std::to_string(r));
    const std::vector<std::int32_t> alone = Download<std::int32_t>(one);
    EXPECT_TRUE(std::equal(alone.begin(), alone.end(), got.begin() + (r * 512))) << "row " << r;
  }
  // Two rows against the host's exact selection.
  LidCase two = lc;
  two.rows = 2;
  two.q.resize(static_cast<std::size_t>(128 * 64 * 2));
  two.w.resize(128);
  two.visible.resize(2);
  const std::vector<std::int32_t> want = HostLidTopK(two, 512);
  EXPECT_TRUE(std::equal(want.begin(), want.end(), got.begin()));
}

TEST_F(Dsv4FastTest, TheSparseMaskKeepsTheWindowAndTheSelectedOrVisibleRows) {
  constexpr std::int64_t kRows = 3;
  constexpr std::int64_t kWidth = 256;  // the window mask's
  constexpr std::int64_t kCells = 512;  // the compressed rows start here
  constexpr std::int64_t kKv = 768;
  std::vector<ggml_fp16_t> window(static_cast<std::size_t>(kWidth * kRows));
  for (std::size_t i = 0; i < window.size(); ++i) {
    window[i] = ggml_fp32_to_fp16(i % 3 == 0 ? 0.0f : -INFINITY);
  }
  ggml_tensor* wm = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, kRows), window);
  // A selection from the indexer, and visible counts.
  const LidCase lc = MakeLid(kRows, kKv, 9);
  ggml_tensor* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 128, 64, kRows), lc.q);
  ggml_tensor* k = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 128, kKv), lc.k);
  ggml_tensor* w = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 64, kRows), lc.w);
  ggml_tensor* v = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kRows), lc.visible);
  ggml_tensor* top = Place(kg::Dsv4LidTopK(c(), q, k, w, v, 512));
  Launched(kg::RunDsv4LidTopK(launch(), top), "selection");
  const std::vector<std::int32_t> selected = Download<std::int32_t>(top);
  ggml_tensor* by_top = Place(kg::Dsv4SparseMask(c(), wm, top, nullptr, kCells, kKv));
  ggml_tensor* by_count = Place(kg::Dsv4SparseMask(c(), wm, nullptr, v, kCells, kKv));
  Launched(kg::RunDsv4SparseMask(launch(), by_top), "by selection");
  Launched(kg::RunDsv4SparseMask(launch(), by_count), "by count");
  const std::vector<ggml_fp16_t> got_top = Download<ggml_fp16_t>(by_top);
  const std::vector<ggml_fp16_t> got_count = Download<ggml_fp16_t>(by_count);
  const std::uint16_t zero = 0x0000;
  const std::uint16_t neg = 0xFC00;
  for (std::int64_t r = 0; r < kRows; ++r) {
    std::vector<std::uint16_t> want_top(kCells + kKv, neg);
    std::vector<std::uint16_t> want_count(kCells + kKv, neg);
    for (std::int64_t c0 = 0; c0 < kWidth; ++c0) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, &window[static_cast<std::size_t>((r * kWidth) + c0)], 2);
      want_top[static_cast<std::size_t>(c0)] = bits;
      want_count[static_cast<std::size_t>(c0)] = bits;
    }
    for (std::int64_t j = 0; j < 512; ++j) {
      const std::int32_t s = selected[static_cast<std::size_t>((r * 512) + j)];
      if (s >= 0) {
        want_top[static_cast<std::size_t>(kCells + s)] = zero;
      }
    }
    for (std::int64_t j = 0;
         j < std::min<std::int64_t>(lc.visible[static_cast<std::size_t>(r)], kKv); ++j) {
      want_count[static_cast<std::size_t>(kCells + j)] = zero;
    }
    const auto row = [&](const std::vector<ggml_fp16_t>& got) {
      std::vector<std::uint16_t> bits(static_cast<std::size_t>(kCells + kKv));
      std::memcpy(bits.data(), got.data() + (r * (kCells + kKv)), bits.size() * 2);
      return bits;
    };
    EXPECT_EQ(row(got_top), want_top) << "row " << r;
    EXPECT_EQ(row(got_count), want_count) << "row " << r;
  }
  // A mask whose compressed rows start inside the window's, or whose
  // selection is not the indexer's, is refused.
  EXPECT_FALSE(
      kg::CheckDsv4SparseMask(Place(kg::Dsv4SparseMask(c(), wm, nullptr, v, kWidth - 1, kKv)))
          .has_value());
  EXPECT_FALSE(kg::CheckDsv4SparseMask(Place(kg::Dsv4SparseMask(c(), wm, v, nullptr, kCells, kKv)))
                   .has_value());
  // An indexer of other head widths.
  ggml_tensor* q64 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 64, 64, kRows));
  EXPECT_FALSE(kg::CheckDsv4LidTopK(Place(kg::Dsv4LidTopK(c(), q64, k, w, v, 512))).has_value());
  auto registry = llmp::execution::Registry::Create(kg::Implementations());
  ASSERT_TRUE(registry.has_value());
  for (const std::string_view name : {kg::kDsv4LidTopKName, kg::kDsv4SparseMaskName}) {
    bool found = false;
    for (const llmp::execution::Implementation& implementation : kg::Implementations()) {
      if (implementation.name == name) {
        found = true;
        EXPECT_TRUE(kg::Kernel::Bind(implementation).has_value()) << name;
      }
    }
    EXPECT_TRUE(found) << name;
  }
}

TEST_F(Dsv4FastTest, QHeadRetainsNativeRmsAndRotaryRoundingAtLongPositions) {
  const auto& profile = llmp::test_support::families::Dsv4Flash();
  for (const std::int64_t rows : {33, 2048}) {
    const auto count = static_cast<std::size_t>(512LL * 64 * rows);
    auto* input = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 512, 64, rows), Normal(711, count));
    std::vector<std::int32_t> values(static_cast<std::size_t>(rows));
    constexpr std::array<std::int32_t, 6> positions{0, 97, 4095, 131071, 262143, 1048575};
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = positions[i % positions.size()];
    }
    auto* pos = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows), values);
    auto* norm = Place(ggml_rms_norm(c(), input, profile.rms_eps));
    Launched(kg::RmsNorm(launch(), norm), "native Q-head RMS");
    for (const bool yarn : {false, true}) {
      const float scale = yarn ? 1.0f / profile.rope_scale : 1.0f;
      const kg::Dsv4QHeadParams params{
          .eps = profile.rms_eps,
          .original_context = yarn ? static_cast<std::int32_t>(profile.yarn_original_context) : 0,
          .base = yarn ? profile.compress_rope_base : profile.rope_base,
          .scale = scale,
          .extension = yarn ? 1.0f : 0.0f,
          .attention = yarn ? 1.0f / (1.0f + (0.1f * logf(1.0f / scale))) : 1.0f,
          .beta_fast = yarn ? profile.yarn_beta_fast : 0,
          .beta_slow = yarn ? profile.yarn_beta_slow : 0};
      auto* original = Place(ggml_rope_ext(c(), norm, pos, nullptr, 64, 0, params.original_context,
                                           params.base, params.scale, params.extension,
                                           params.attention, params.beta_fast, params.beta_slow));
      ggml_rope_set_offset(original, 448);
      auto* fused = Place(kg::Dsv4QHead(c(), input, pos, params));
      ASSERT_TRUE(kg::Dsv4QHeadFits(input, pos, params));
      Launched(kg::RopeExt(launch(), original), "native Q-head rotation");
      Launched(kg::RunDsv4QHead(launch(), fused), "fused Q-head");
      const auto want = Download(original);
      const auto got = Download(fused);
      EXPECT_EQ(std::memcmp(want.data(), got.data(), want.size() * sizeof(float)), 0)
          << rows << " rows, YaRN " << yarn;
      const auto address = Address(fused);
      TensorArena::Bind(fused, Address(input));
      EXPECT_FALSE(kg::CheckDsv4QHead(fused).has_value());
      TensorArena::Bind(fused, address);
      auto saved = fused->nb[2];
      fused->nb[2] += sizeof(float);
      EXPECT_FALSE(kg::CheckDsv4QHead(fused).has_value());
      fused->nb[2] = saved;
      EXPECT_TRUE(kg::CheckDsv4QHead(fused).has_value());
    }
  }
}

TEST_F(Dsv4FastTest, FusedMmvqAndVecQMoeMatchUnfusedAcrossGlusBiasesAndBatchSizes) {
  constexpr std::int64_t kK = 256;
  constexpr std::int64_t kN = 256;
  constexpr std::int64_t kExperts = 8;
  constexpr std::int64_t kUsed = 2;

  struct GluCase {
    const char* name;
    ggml_glu_op ggml_op;
    kg::VecQGlu vecq_op;
    float limit;
  };
  constexpr std::array<GluCase, 4> kGlus = {{
      {"swiglu", GGML_GLU_OP_SWIGLU, kg::VecQGlu::kSwiglu, 0.0f},
      {"geglu", GGML_GLU_OP_GEGLU, kg::VecQGlu::kGeGlu, 0.0f},
      {"swiglu_clamp", GGML_GLU_OP_SWIGLU_CLAMP, kg::VecQGlu::kSwigluClamp, 6.0f},
      {"swiglu_oai", GGML_GLU_OP_SWIGLU_OAI, kg::VecQGlu::kSwiGluOai, 7.0f},
  }};

  for (const ggml_type type : {GGML_TYPE_MXFP4, GGML_TYPE_Q4_K}) {
    auto* gate_w = Place(ggml_new_tensor_3d(c(), type, kK, kN, kExperts),
                         Quantize(type, kK, kN * kExperts, 801));
    auto* up_w = Place(ggml_new_tensor_3d(c(), type, kK, kN, kExperts),
                       Quantize(type, kK, kN * kExperts, 802));
    auto* down_w = Place(ggml_new_tensor_3d(c(), type, kN, kK, kExperts),
                         Quantize(type, kN, kK * kExperts, 803));
    kg::MarkRowPaddingReadable(gate_w);
    kg::MarkRowPaddingReadable(up_w);
    kg::MarkRowPaddingReadable(down_w);

    auto* gate_bias = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kN, kExperts),
                            Normal(804, static_cast<std::size_t>(kN * kExperts), 0.25f));
    auto* up_bias = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kN, kExperts),
                          Normal(805, static_cast<std::size_t>(kN * kExperts), 0.25f));
    auto* down_bias = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kExperts),
                            Normal(806, static_cast<std::size_t>(kK * kExperts), 0.25f));

    for (const std::int64_t tokens : {1, 2, 4, 8}) {
      auto x_vals = Normal(810U + static_cast<std::uint64_t>(tokens),
                           static_cast<std::size_t>(kK * tokens), 0.5f);
      auto* x2d = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, tokens), x_vals);
      auto* x3d = ggml_reshape_3d(c(), x2d, kK, 1, tokens);
      TensorArena::Bind(x3d, Address(x2d));
      std::vector<std::int32_t> routes(static_cast<std::size_t>(kUsed * tokens));
      for (std::int64_t t = 0; t < tokens; ++t) {
        for (std::int64_t u = 0; u < kUsed; ++u) {
          routes[static_cast<std::size_t>(t * kUsed + u)] =
              static_cast<std::int32_t>((t * 3 + u * 5) % kExperts);
        }
      }
      auto* ids = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, tokens), routes);

      for (const bool with_bias : {false, true}) {
        ggml_tensor* gb = with_bias ? gate_bias : nullptr;
        ggml_tensor* ub = with_bias ? up_bias : nullptr;

        // 1. Upstream MMVQ / mul_mat_vec_q_moe fusion vs unfused MulMatVecQ + AddId + GLU.
        auto* ref_g = Place(ggml_mul_mat_id(c(), gate_w, x3d, ids));
        auto* ref_u = Place(ggml_mul_mat_id(c(), up_w, x3d, ids));
        if (kg::PlanMulMatVecQ(launch(), ref_g).has_value()) {
          Launched(kg::MulMatVecQ(launch(), ref_g), "mmvq ref gate");
          Launched(kg::MulMatVecQ(launch(), ref_u), "mmvq ref up");
          ggml_tensor* ref_g_in = ref_g;
          ggml_tensor* ref_u_in = ref_u;
          if (with_bias) {
            ref_g_in = Place(ggml_add_id(c(), ref_g, gate_bias, ids));
            ref_u_in = Place(ggml_add_id(c(), ref_u, up_bias, ids));
            Launched(kg::AddId(launch(), ref_g_in), "mmvq ref gate bias");
            Launched(kg::AddId(launch(), ref_u_in), "mmvq ref up bias");
          }
          for (const auto& gc : kGlus) {
            ggml_tensor* ref_glu = nullptr;
            if (gc.ggml_op == GGML_GLU_OP_SWIGLU) {
              ref_glu = Place(ggml_swiglu_split(c(), ref_g_in, ref_u_in));
              Launched(kg::SwiGlu(launch(), ref_glu), "mmvq ref swiglu");
            } else if (gc.ggml_op == GGML_GLU_OP_GEGLU) {
              ref_glu = Place(ggml_geglu_split(c(), ref_g_in, ref_u_in));
              Launched(kg::GeGlu(launch(), ref_glu), "mmvq ref geglu");
            } else if (gc.ggml_op == GGML_GLU_OP_SWIGLU_CLAMP) {
              ref_glu = Place(ggml_swiglu_clamp(c(), ref_g_in, ref_u_in, gc.limit));
              Launched(kg::SwiGluClamp(launch(), ref_glu), "mmvq ref swiglu_clamp");
            } else {
              ref_glu = Place(ggml_swiglu_oai(c(), ref_g_in, ref_u_in, 1.702f, gc.limit));
              Launched(kg::SwiGluOai(launch(), ref_glu), "mmvq ref swiglu_oai");
            }
            auto* fused_mmvq = Place(kg::MmvqMoe(c(), up_w, x2d, ids, gate_w, ub, gb,
                                                 static_cast<int>(gc.ggml_op), gc.limit));
            Launched(kg::RunMmvqMoe(launch(), fused_mmvq), "fused mmvq_moe glu");
            const auto want = Download(ref_glu);
            const auto got = Download(fused_mmvq);
            ASSERT_EQ(want.size(), got.size());
            float max_diff = 0.0f;
            for (std::size_t i = 0; i < want.size(); ++i) {
              max_diff = std::max(max_diff, std::fabs(want[i] - got[i]));
            }
            EXPECT_LE(max_diff, 1e-4f)
                << "mmvq_moe type=" << ggml_type_name(type) << " tokens=" << tokens
                << " bias=" << with_bias << " glu=" << gc.name;
          }
        }

        // 2. llmp.vecq routed GLU + bias fusion vs unfused VecQ + AddId + GLU.
        auto* q8 = Place(kg::QuantizeQ8(c(), x2d));
        Launched(kg::RunQuantizeQ8(launch(), q8), "vecq quantize");
        auto* vg = Place(kg::VecQ(c(), gate_w, q8, ids, tokens, false));
        auto* vu = Place(kg::VecQ(c(), up_w, q8, ids, tokens, false));
        Launched(kg::RunVecQ(launch(), vg), "vecq ref gate");
        Launched(kg::RunVecQ(launch(), vu), "vecq ref up");
        ggml_tensor* vg_in = vg;
        ggml_tensor* vu_in = vu;
        if (with_bias) {
          vg_in = Place(ggml_add_id(c(), vg, gate_bias, ids));
          vu_in = Place(ggml_add_id(c(), vu, up_bias, ids));
          Launched(kg::AddId(launch(), vg_in), "vecq ref gate bias");
          Launched(kg::AddId(launch(), vu_in), "vecq ref up bias");
        }
        for (const auto& gc : kGlus) {
          ggml_tensor* ref_glu = nullptr;
          if (gc.ggml_op == GGML_GLU_OP_SWIGLU) {
            ref_glu = Place(ggml_swiglu_split(c(), vg_in, vu_in));
            Launched(kg::SwiGlu(launch(), ref_glu), "vecq ref swiglu");
          } else if (gc.ggml_op == GGML_GLU_OP_GEGLU) {
            ref_glu = Place(ggml_geglu_split(c(), vg_in, vu_in));
            Launched(kg::GeGlu(launch(), ref_glu), "vecq ref geglu");
          } else if (gc.ggml_op == GGML_GLU_OP_SWIGLU_CLAMP) {
            ref_glu = Place(ggml_swiglu_clamp(c(), vg_in, vu_in, gc.limit));
            Launched(kg::SwiGluClamp(launch(), ref_glu), "vecq ref swiglu_clamp");
          } else {
            ref_glu = Place(ggml_swiglu_oai(c(), vg_in, vu_in, 1.702f, gc.limit));
            Launched(kg::SwiGluOai(launch(), ref_glu), "vecq ref swiglu_oai");
          }
          auto* fused_vecq = Place(
              kg::VecQ(c(), up_w, q8, ids, tokens, false, gate_w, gc.vecq_op, gc.limit, ub, gb));
          Launched(kg::RunVecQ(launch(), fused_vecq), "fused vecq glu");
          const auto want = Download(ref_glu);
          const auto got = Download(fused_vecq);
          ASSERT_EQ(want.size(), got.size());
          float max_diff = 0.0f;
          for (std::size_t i = 0; i < want.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(want[i] - got[i]));
          }
          EXPECT_LE(max_diff, 1e-4f)
              << "vecq_glu type=" << ggml_type_name(type) << " tokens=" << tokens
              << " bias=" << with_bias << " glu=" << gc.name;
        }
      }

      // 3. Down + bias fusion: both llmp.mmvq.moe and llmp.vecq against unfused + AddId.
      auto act_vals = Normal(820U + static_cast<std::uint64_t>(tokens),
                             static_cast<std::size_t>(kN * kUsed * tokens), 0.5f);
      auto* act = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kN, kUsed, tokens), act_vals);
      auto* ref_down = Place(ggml_mul_mat_id(c(), down_w, act, ids));
      if (kg::PlanMulMatVecQ(launch(), ref_down).has_value()) {
        Launched(kg::MulMatVecQ(launch(), ref_down), "mmvq ref down");
        auto* ref_down_add = Place(ggml_add_id(c(), ref_down, down_bias, ids));
        Launched(kg::AddId(launch(), ref_down_add), "mmvq ref down bias");
        auto* fused_down_mmvq =
            Place(kg::MmvqMoe(c(), down_w, act, ids, nullptr, down_bias, nullptr, -1, 0.0f));
        Launched(kg::RunMmvqMoe(launch(), fused_down_mmvq), "fused mmvq_moe down bias");
        const auto want = Download(ref_down_add);
        const auto got = Download(fused_down_mmvq);
        ASSERT_EQ(want.size(), got.size());
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < want.size(); ++i) {
          max_diff = std::max(max_diff, std::fabs(want[i] - got[i]));
        }
        EXPECT_LE(max_diff, 1e-5f)
            << "mmvq_moe down+bias type=" << ggml_type_name(type) << " tokens=" << tokens;
      }

      auto* q8_act = Place(kg::QuantizeQ8(c(), act));
      Launched(kg::RunQuantizeQ8(launch(), q8_act), "vecq quantize act");
      auto* ref_vdown = Place(kg::VecQ(c(), down_w, q8_act, ids, tokens, true));
      Launched(kg::RunVecQ(launch(), ref_vdown), "vecq ref down");
      auto* ref_vdown_add = Place(ggml_add_id(c(), ref_vdown, down_bias, ids));
      Launched(kg::AddId(launch(), ref_vdown_add), "vecq ref down bias");
      auto* fused_vdown = Place(kg::VecQ(c(), down_w, q8_act, ids, tokens, true, nullptr,
                                         kg::VecQGlu::kNone, 0.0f, down_bias, nullptr));
      Launched(kg::RunVecQ(launch(), fused_vdown), "fused vecq down bias");
      {
        const auto want = Download(ref_vdown_add);
        const auto got = Download(fused_vdown);
        ASSERT_EQ(want.size(), got.size());
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < want.size(); ++i) {
          max_diff = std::max(max_diff, std::fabs(want[i] - got[i]));
        }
        EXPECT_LE(max_diff, 1e-5f)
            << "vecq down+bias type=" << ggml_type_name(type) << " tokens=" << tokens;
      }
    }
  }
}

TEST_F(Dsv4FastTest, Q2KAndIq2XxsDotMultiAndRoutedP4BitExact) {
  constexpr std::int64_t kK = 1024;
  constexpr std::int64_t kN = 256;
  constexpr std::int64_t kExperts = 16;
  constexpr std::int64_t kUsed = 4;

  for (const ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_IQ2_XXS}) {
    const auto w_dense_bytes = Quantize(type, kK, kN, 901);
    auto* w_dense = Place(ggml_new_tensor_2d(c(), type, kK, kN), w_dense_bytes);

    for (const int tokens : {2, 3, 4}) {
      const auto x_vals = Normal(910U + static_cast<std::uint64_t>(tokens),
                                 static_cast<std::size_t>(kK * tokens), 0.5f);
      auto* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, tokens), x_vals);
      auto* q8 = Place(kg::QuantizeQ8(c(), x));
      Launched(kg::RunQuantizeQ8(launch(), q8), "q8 quantize");

      auto run_variant = [&](ggml_tensor* w, ggml_tensor* ids, ggml_tensor* dst, int used,
                             int variant) -> std::vector<float> {
        kg::VecQDesc d{};
        d.w = w->data;
        d.y = q8->data;
        d.ids = ids != nullptr ? static_cast<const std::int32_t*>(ids->data) : nullptr;
        d.dst = static_cast<float*>(dst->data);
        d.ncols_x = static_cast<int>(kK);
        d.nrows = static_cast<int>(kN);
        d.stride_row = static_cast<int>(w->nb[1] / ggml_type_size(type));
        d.stride_expert = ids != nullptr ? static_cast<int>(w->nb[2] / ggml_type_size(type)) : 0;
        const int y_row = static_cast<int>((kK + 511) / 512 * 512 / 32);
        d.y_token = y_row;
        d.y_slot = 0;
        d.ids_stride = used;
        d.used = used;
        d.tokens = tokens;
        d.dst_token = static_cast<int>(kN) * used;
        d.dst_slot = static_cast<int>(kN);
        EXPECT_TRUE(Finish());
        EXPECT_EQ(cudaMemset(dst->data, 0, ggml_nbytes(dst)), cudaSuccess);
        EXPECT_TRUE(kg::LaunchVecQ(type, d, variant, nullptr));
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return Download(dst);
      };

      auto* ref_out = Place(kg::VecQ(c(), w_dense, q8, nullptr, tokens, false));
      const auto want = run_variant(w_dense, nullptr, ref_out, 1, /*variant=*/0);

      for (const int variant : {6, 7}) {
        auto* got_t = Place(kg::VecQ(c(), w_dense, q8, nullptr, tokens, false));
        const auto got = run_variant(w_dense, nullptr, got_t, 1, variant);
        ASSERT_EQ(got.size(), want.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
          EXPECT_EQ(std::bit_cast<std::uint32_t>(got[i]), std::bit_cast<std::uint32_t>(want[i]))
              << "dense bit-exact mismatch type=" << ggml_type_name(type) << " tokens=" << tokens
              << " variant=" << variant << " idx=" << i;
        }
      }
    }

    // Routed P=4 (variant 8, warp r2 w4 p4) vs P=1 (variant 4, warp r2 w4 p1) with shared experts.
    const auto w_moe_bytes = Quantize(type, kK, kN * kExperts, 930);
    auto* w_moe = Place(ggml_new_tensor_3d(c(), type, kK, kN, kExperts), w_moe_bytes);
    for (const int tokens : {2, 3, 4, 16}) {
      const auto x_vals = Normal(940U + static_cast<std::uint64_t>(tokens),
                                 static_cast<std::size_t>(kK * tokens), 0.5f);
      auto* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, tokens), x_vals);
      auto* q8 = Place(kg::QuantizeQ8(c(), x));
      Launched(kg::RunQuantizeQ8(launch(), q8), "routed q8 quantize");

      // Intentional collisions: experts 0, 1, 2 shared across all tokens, plus distinct experts.
      std::vector<std::int32_t> id_vals(static_cast<std::size_t>(kUsed * tokens));
      for (int t = 0; t < tokens; ++t) {
        id_vals[static_cast<std::size_t>(t * kUsed) + 0] = 0;
        id_vals[static_cast<std::size_t>(t * kUsed) + 1] = (t < 3) ? 1 : 5;
        id_vals[static_cast<std::size_t>(t * kUsed) + 2] = (t < 2) ? 2 : 6;
        id_vals[static_cast<std::size_t>(t * kUsed) + 3] =
            static_cast<std::int32_t>((7 + t) % kExperts);
      }
      auto* ids = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, tokens), id_vals);

      auto* ref_t = Place(kg::VecQ(c(), w_moe, q8, ids, tokens, false));
      {
        kg::VecQDesc d{};
        d.w = w_moe->data;
        d.y = q8->data;
        d.ids = static_cast<const std::int32_t*>(ids->data);
        d.dst = static_cast<float*>(ref_t->data);
        d.ncols_x = static_cast<int>(kK);
        d.nrows = static_cast<int>(kN);
        d.stride_row = static_cast<int>(w_moe->nb[1] / ggml_type_size(type));
        d.stride_expert = static_cast<int>(w_moe->nb[2] / ggml_type_size(type));
        d.y_token = static_cast<int>((kK + 511) / 512 * 512 / 32);
        d.y_slot = 0;
        d.ids_stride = static_cast<int>(kUsed);
        d.used = static_cast<int>(kUsed);
        d.tokens = tokens;
        d.dst_token = static_cast<int>(kN * kUsed);
        d.dst_slot = static_cast<int>(kN);
        ASSERT_TRUE(Finish());
        ASSERT_EQ(cudaMemset(ref_t->data, 0, ggml_nbytes(ref_t)), cudaSuccess);
        ASSERT_TRUE(kg::LaunchVecQ(type, d, /*variant=*/4, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      }
      const auto want = Download(ref_t);

      // Default schedule (RunVecQ) must match P=1 (variant 4) bit-for-bit,
      // both without and with SetVecQOneToken (owner_row_invariant).
      for (const bool one_token : {false, true}) {
        auto* got_t = Place(kg::VecQ(c(), w_moe, q8, ids, tokens, false));
        if (one_token) kg::SetVecQOneToken(got_t);
        Launched(kg::RunVecQ(launch(), got_t), "routed default");
        const auto got = Download(got_t);
        ASSERT_EQ(got.size(), want.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
          EXPECT_EQ(std::bit_cast<std::uint32_t>(got[i]), std::bit_cast<std::uint32_t>(want[i]))
              << "routed bit-exact mismatch type=" << ggml_type_name(type) << " tokens=" << tokens
              << " one_token=" << one_token << " idx=" << i;
        }
      }
    }
  }
}

TEST_F(Dsv4FastTest, MqaSplitKFlashDecodingD256D512SinksOddKvC1C4) {
  auto to_f16 = [](const std::vector<float>& src) {
    std::vector<ggml_fp16_t> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = ggml_fp32_to_fp16(src[i]);
    return out;
  };
  auto host_ref = [](const std::vector<float>& q, const std::vector<ggml_fp16_t>& k,
                     const std::vector<ggml_fp16_t>& v, const std::vector<ggml_fp16_t>& mask,
                     const std::vector<float>* sinks, int d, int heads, int cells, float scale) {
    std::vector<float> out(static_cast<std::size_t>(d * heads), 0.0f);
    for (int h = 0; h < heads; ++h) {
      double m = -std::numeric_limits<double>::infinity();
      std::vector<double> scores(static_cast<std::size_t>(cells),
                                 -std::numeric_limits<double>::infinity());
      for (int c = 0; c < cells; ++c) {
        const double mv = static_cast<double>(ggml_fp16_to_fp32(mask[static_cast<std::size_t>(c)]));
        if (std::isinf(mv) && mv < 0.0) continue;
        double dot = 0.0;
        for (int i = 0; i < d; ++i) {
          dot += static_cast<double>(q[static_cast<std::size_t>(h * d + i)]) *
                 static_cast<double>(ggml_fp16_to_fp32(k[static_cast<std::size_t>(c * d + i)]));
        }
        const double s = dot * static_cast<double>(scale) + mv;
        scores[static_cast<std::size_t>(c)] = s;
        if (s > m) m = s;
      }
      double sink_val = -std::numeric_limits<double>::infinity();
      if (sinks != nullptr) {
        sink_val = static_cast<double>((*sinks)[static_cast<std::size_t>(h)]);
        if (sink_val > m) m = sink_val;
      }
      double l = 0.0;
      std::vector<double> acc(static_cast<std::size_t>(d), 0.0);
      for (int c = 0; c < cells; ++c) {
        const double s = scores[static_cast<std::size_t>(c)];
        if (std::isinf(s) && s < 0.0) continue;
        const double w = std::exp(s - m);
        l += w;
        for (int i = 0; i < d; ++i) {
          acc[static_cast<std::size_t>(i)] +=
              w * static_cast<double>(ggml_fp16_to_fp32(v[static_cast<std::size_t>(c * d + i)]));
        }
      }
      if (sinks != nullptr && !(std::isinf(sink_val) && sink_val < 0.0)) {
        l += std::exp(sink_val - m);
      }
      const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
      for (int i = 0; i < d; ++i) {
        out[static_cast<std::size_t>(h * d + i)] =
            static_cast<float>(acc[static_cast<std::size_t>(i)] * inv_l);
      }
    }
    return out;
  };

  constexpr int kHeads = 64;
  // 1. Single-owner FlashAttnMma (SupportsSingleMqaSplitK): D=256/512, K==V & K!=V,
  //    sinks != nullptr (including -inf sink and all-masked row), odd & aligned KV lengths.
  for (const int d : {256, 512}) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    for (const int cells : {17, 257, 1024}) {
      for (const bool k_eq_v : {true, false}) {
        for (const bool all_masked : {false, true}) {
          if (all_masked && (cells != 257 || !k_eq_v)) continue;
          const auto q_vals = Normal(1000U + static_cast<std::uint64_t>(d + cells),
                                     static_cast<std::size_t>(d * kHeads), 0.3f);
          const auto k_f32 = Normal(2000U + static_cast<std::uint64_t>(d + cells),
                                    static_cast<std::size_t>(d * cells), 0.3f);
          const auto k_f16 = to_f16(k_f32);
          const auto v_f16 = k_eq_v ? k_f16
                                    : to_f16(Normal(3000U + static_cast<std::uint64_t>(d + cells),
                                                    static_cast<std::size_t>(d * cells), 0.3f));
          std::vector<float> mask_f32(static_cast<std::size_t>(cells), 0.0f);
          for (int c = 0; c < cells; ++c) {
            if (all_masked || (cells > 32 && (c % 5 == 0 || c >= cells - 13))) {
              mask_f32[static_cast<std::size_t>(c)] = -std::numeric_limits<float>::infinity();
            }
          }
          const auto mask_f16 = to_f16(mask_f32);
          auto sinks_f32 = Normal(4000U + static_cast<std::uint64_t>(d), kHeads, 1.5f);
          sinks_f32[0] = -std::numeric_limits<float>::infinity();

          auto* q_t = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, 1, kHeads, 1), q_vals);
          auto* k_t = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, 1, 1), k_f16);
          ggml_tensor* v_t =
              k_eq_v ? k_t : Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, 1, 1), v_f16);
          auto* m_t = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, cells, 1, 1, 1), mask_f16);
          auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), sinks_f32);
          auto* out_t = Place(ggml_flash_attn_ext(c(), q_t, k_t, v_t, m_t, scale, 0.0f, 0.0f));
          ggml_flash_attn_ext_add_sinks(out_t, s_t);

          ASSERT_TRUE(kg::SupportsSingleMqaSplitK(out_t))
              << "d=" << d << " cells=" << cells << " k_eq_v=" << k_eq_v;
          if (cells % 256 == 0) {
            Launched(kg::FlashAttnMma(launch(), out_t, /*wide_sparse=*/false), "mqa splitk mma");
          } else {
            Launched(kg::FlashAttnSingleMqaSplitK(launch(), out_t), "mqa splitk odd cells");
          }
          const auto got = Download(out_t);
          const auto want =
              host_ref(q_vals, k_f16, v_f16, mask_f16, &sinks_f32, d, kHeads, cells, scale);
          ASSERT_EQ(got.size(), want.size());
          float max_diff = 0.0f;
          for (std::size_t i = 0; i < want.size(); ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "nonfinite at " << i;
            max_diff = std::max(max_diff, std::fabs(got[i] - want[i]));
          }
          EXPECT_LE(max_diff, 1e-3f) << "single MQA Split-K d=" << d << " cells=" << cells
                                     << " k_eq_v=" << k_eq_v << " all_masked=" << all_masked;
        }
      }
    }
  }

  // 2. Multi-owner FlashAttnOwnerRootsCommon: C1 (owners=1) vs C4 (owners=4) bit-identical
  //    for D=256 and D=512 with K==V and sinks != nullptr.
  for (const int d : {256, 512}) {
    constexpr int kCells = 1024;
    constexpr int kOwners = 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    const auto q_vals = Normal(5000U + static_cast<std::uint64_t>(d),
                               static_cast<std::size_t>(d * kHeads * kOwners), 0.3f);
    auto sinks_f32 = Normal(6000U + static_cast<std::uint64_t>(d), kHeads, 1.0f);

    std::vector<std::vector<ggml_fp16_t>> k_owners(kOwners);
    std::vector<ggml_tensor*> k_tensors(kOwners);
    std::vector<float> mask_all(static_cast<std::size_t>(kCells * 32 * kOwners), 0.0f);
    for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
      k_owners[o] = to_f16(Normal(7000U + static_cast<std::uint64_t>(d) + (o * 17U),
                                  static_cast<std::size_t>(d * kCells), 0.3f));
      k_tensors[o] = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, kCells, 1, 1), k_owners[o]);
      for (int c = 0; c < kCells; ++c) {
        if (o == 3U || c > (200 + static_cast<int>(o) * 250)) {
          mask_all[(o * 32U * static_cast<std::size_t>(kCells)) + static_cast<std::size_t>(c)] =
              -std::numeric_limits<float>::infinity();
        }
      }
    }
    const auto mask_f16 = to_f16(mask_all);
    auto* q_c4 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, 1, kHeads, kOwners), q_vals);
    auto* m_c4 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kCells, 32, 1, kOwners), mask_f16);
    auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), sinks_f32);
    auto* out_c4 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, kHeads, 1, kOwners));

    kg::FlashAttnOwners in_c4{};
    in_c4.q = q_c4;
    in_c4.mask = m_c4;
    in_c4.sinks = s_t;
    in_c4.output = out_c4;
    in_c4.logical_cohort = kOwners;
    in_c4.owner_count = kOwners;
    in_c4.scale = scale;
    for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
      in_c4.k[o] = k_tensors[o];
      in_c4.v[o] = k_tensors[o];
    }
    Launched(kg::FlashAttnOwnerRootsCommon(launch(), in_c4), "mqa splitk c4");
    const auto got_c4 = Download(out_c4);

    // Run C1 on owner 0 and verify bit-exact parity with C4 owner 0, plus FP64 ref on all 4 owners.
    std::vector<float> q_o0(q_vals.begin(),
                            q_vals.begin() + static_cast<std::ptrdiff_t>(d * kHeads));
    std::vector<ggml_fp16_t> m_o0(mask_f16.begin(),
                                  mask_f16.begin() + static_cast<std::ptrdiff_t>(kCells * 32));
    auto* q_c1 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, 1, kHeads, 1), q_o0);
    auto* m_c1 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kCells, 32, 1, 1), m_o0);
    auto* out_c1 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, kHeads, 1, 1));
    kg::FlashAttnOwners in_c1{};
    in_c1.q = q_c1;
    in_c1.mask = m_c1;
    in_c1.sinks = s_t;
    in_c1.k[0] = k_tensors[0];
    in_c1.v[0] = k_tensors[0];
    in_c1.output = out_c1;
    in_c1.logical_cohort = 1;
    in_c1.owner_count = 1;
    in_c1.scale = scale;
    Launched(kg::FlashAttnOwnerRootsCommon(launch(), in_c1), "mqa splitk c1");
    const auto got_c1 = Download(out_c1);

    for (std::size_t i = 0; i < got_c1.size(); ++i) {
      EXPECT_EQ(std::bit_cast<std::uint32_t>(got_c4[i]), std::bit_cast<std::uint32_t>(got_c1[i]))
          << "C1 vs C4 owner-0 bit-exact mismatch d=" << d << " idx=" << i;
    }
    for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
      std::vector<float> qo(
          q_vals.begin() + static_cast<std::ptrdiff_t>(o * static_cast<std::size_t>(d * kHeads)),
          q_vals.begin() +
              static_cast<std::ptrdiff_t>((o + 1U) * static_cast<std::size_t>(d * kHeads)));
      std::vector<ggml_fp16_t> mo(
          mask_f16.begin() +
              static_cast<std::ptrdiff_t>(o * 32U * static_cast<std::size_t>(kCells)),
          mask_f16.begin() +
              static_cast<std::ptrdiff_t>((o * 32U + 1U) * static_cast<std::size_t>(kCells)));
      const auto want =
          host_ref(qo, k_owners[o], k_owners[o], mo, &sinks_f32, d, kHeads, kCells, scale);
      float max_diff = 0.0f;
      for (std::size_t i = 0; i < want.size(); ++i) {
        const float g = got_c4[(o * static_cast<std::size_t>(d * kHeads)) + i];
        ASSERT_TRUE(std::isfinite(g));
        max_diff = std::max(max_diff, std::fabs(g - want[i]));
      }
      EXPECT_LE(max_diff, 1e-3f) << "C4 owner=" << o << " d=" << d;
    }
  }
}

TEST_F(Dsv4FastTest, MqaSplitKMultiRowMatchesReferenceAndC1Parity) {
  auto to_f16 = [](const std::vector<float>& src) {
    std::vector<ggml_fp16_t> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = ggml_fp32_to_fp16(src[i]);
    return out;
  };
  auto host_ref = [](const std::vector<float>& q, const std::vector<ggml_fp16_t>& k,
                     const std::vector<ggml_fp16_t>& v, const std::vector<ggml_fp16_t>& mask,
                     const std::vector<float>* sinks, int d, int rows, int heads, int cells,
                     float scale) {
    // q layout: [d, rows, heads] with nb[1] = d * heads * 4, nb[2] = d * 4 (matches
    // CheckFlashAttnOwnersCommon / ggml_flash_attn_ext packed row-major [rows, heads, d]).
    // Note: in ggml_new_tensor_4d(c(), F32, d, rows, heads, 1), contiguous layout is
    // element(i, r, h) at (h * rows + r) * d + i; for owner-common it is (r * heads + h) * d + i.
    // This helper takes row-major q_h_r_d when row_outer=false, or r_h_d when row_outer=true.
    std::vector<float> out(static_cast<std::size_t>(d * heads * rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < heads; ++h) {
        double m = -std::numeric_limits<double>::infinity();
        std::vector<double> scores(static_cast<std::size_t>(cells),
                                   -std::numeric_limits<double>::infinity());
        for (int c = 0; c < cells; ++c) {
          const float mv =
              ggml_fp16_to_fp32(mask[static_cast<std::size_t>(r) * static_cast<std::size_t>(cells) +
                                     static_cast<std::size_t>(c)]);
          if (std::isinf(mv) && mv < 0.0f) continue;
          double dot = 0.0;
          for (int i = 0; i < d; ++i) {
            const float qv = q[static_cast<std::size_t>((h * rows + r) * d + i)];
            const float kv = ggml_fp16_to_fp32(k[static_cast<std::size_t>(c * d + i)]);
            dot += static_cast<double>(qv) * static_cast<double>(kv);
          }
          scores[static_cast<std::size_t>(c)] = dot * static_cast<double>(scale) + mv;
          m = std::max(m, scores[static_cast<std::size_t>(c)]);
        }
        if (sinks != nullptr) {
          m = std::max(m, static_cast<double>((*sinks)[static_cast<std::size_t>(h)]));
        }
        double l = 0.0;
        std::vector<double> acc(static_cast<std::size_t>(d), 0.0);
        for (int c = 0; c < cells; ++c) {
          const double s = scores[static_cast<std::size_t>(c)];
          if (!std::isfinite(s)) continue;
          const double w = std::exp(s - m);
          l += w;
          for (int i = 0; i < d; ++i) {
            const float vv = ggml_fp16_to_fp32(v[static_cast<std::size_t>(c * d + i)]);
            acc[static_cast<std::size_t>(i)] += w * static_cast<double>(vv);
          }
        }
        if (sinks != nullptr) {
          const double sv = static_cast<double>((*sinks)[static_cast<std::size_t>(h)]);
          if (std::isfinite(sv)) l += std::exp(sv - m);
        }
        const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
        for (int i = 0; i < d; ++i) {
          out[static_cast<std::size_t>((r * heads + h) * d + i)] =
              static_cast<float>(acc[static_cast<std::size_t>(i)] * inv_l);
        }
      }
    }
    return out;
  };

  constexpr int kD = 512;
  constexpr int kHeads = 64;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

  // 1. Single-owner multi-row (rows=2..4), sinks=true/false, K==V & K!=V, causal mask,
  //    plus n_kv_max > 0. Compare against FP64 reference.
  for (const int rows : {2, 3, 4}) {
    for (const int cells : {256, 1024}) {
      for (const bool with_sinks : {true, false}) {
        for (const bool k_eq_v : {true, false}) {
          if (cells == 256 && (!with_sinks || !k_eq_v)) continue;
          const auto q_vals = Normal(9100U + static_cast<std::uint64_t>(rows * 31 + cells),
                                     static_cast<std::size_t>(kD * rows * kHeads), 0.25f);
          const auto k_f16 = to_f16(Normal(9200U + static_cast<std::uint64_t>(rows * 31 + cells),
                                           static_cast<std::size_t>(kD * cells), 0.25f));
          const auto v_f16 =
              k_eq_v ? k_f16
                     : to_f16(Normal(9300U + static_cast<std::uint64_t>(rows * 31 + cells),
                                     static_cast<std::size_t>(kD * cells), 0.25f));
          const int mask_rows = 32;
          const int base_pos = cells - 11;
          std::vector<float> mask_f32(static_cast<std::size_t>(cells * mask_rows),
                                      -std::numeric_limits<float>::infinity());
          for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cells; ++c) {
              // Causal mask: k_pos <= base_pos + r (and sliding-window head skip on cells==1024).
              const int win_lo = (cells == 1024) ? 64 : 0;
              if (c >= win_lo && c <= base_pos + r) {
                mask_f32[static_cast<std::size_t>(r * cells + c)] = 0.0f;
              }
            }
          }
          const auto mask_f16 = to_f16(mask_f32);
          auto sinks_f32 = Normal(9400U + static_cast<std::uint64_t>(rows), kHeads, 1.5f);
          sinks_f32[0] = -std::numeric_limits<float>::infinity();

          auto* q_t = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kD, rows, kHeads, 1), q_vals);
          auto* k_t = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kD, cells, 1, 1), k_f16);
          ggml_tensor* v_t =
              k_eq_v ? k_t : Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kD, cells, 1, 1), v_f16);
          auto* m_t =
              Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, cells, mask_rows, 1, 1), mask_f16);
          auto* out_t = Place(ggml_flash_attn_ext(c(), q_t, k_t, v_t, m_t, scale, 0.0f, 0.0f));
          if (with_sinks) {
            auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), sinks_f32);
            ggml_flash_attn_ext_add_sinks(out_t, s_t);
          }
          if (cells == 1024) {
            ggml_flash_attn_ext_set_n_kv_max(out_t, 128);
          }

          ASSERT_TRUE(kg::SupportsSingleMqaSplitK(out_t))
              << "rows=" << rows << " cells=" << cells << " sinks=" << with_sinks
              << " k_eq_v=" << k_eq_v;
          Launched(kg::FlashAttnMma(launch(), out_t, /*wide_sparse=*/false), "mqa mr single");
          const auto got = Download(out_t);
          const auto want =
              host_ref(q_vals, k_f16, v_f16, mask_f16, with_sinks ? &sinks_f32 : nullptr, kD, rows,
                       kHeads, cells, scale);
          ASSERT_EQ(got.size(), want.size());
          float max_diff = 0.0f;
          for (std::size_t i = 0; i < want.size(); ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "nonfinite at " << i;
            max_diff = std::max(max_diff, std::fabs(got[i] - want[i]));
          }
          EXPECT_LE(max_diff, 1e-3f) << "single MQA MR rows=" << rows << " cells=" << cells
                                     << " sinks=" << with_sinks << " k_eq_v=" << k_eq_v;
        }
      }
    }
  }

  // 2. Multi-owner FlashAttnOwnerRootsCommon: C1 vs C4 bit-identical at rows=4, D=512,
  //    K==V, sinks != nullptr, causal mask.
  {
    constexpr int kRows = 4;
    constexpr int kCells = 1024;
    constexpr int kOwners = 4;
    const auto q_raw =
        Normal(9500U, static_cast<std::size_t>(kD * kRows * kHeads * kOwners), 0.25f);
    auto sinks_f32 = Normal(9600U, kHeads, 1.0f);

    std::vector<std::vector<ggml_fp16_t>> k_owners(kOwners);
    std::vector<ggml_tensor*> k_tensors(kOwners);
    std::vector<float> mask_all(static_cast<std::size_t>(kCells * 32 * kOwners),
                                -std::numeric_limits<float>::infinity());
    for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
      k_owners[o] = to_f16(Normal(9700U + (o * 19U), static_cast<std::size_t>(kD * kCells), 0.25f));
      k_tensors[o] = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kD, kCells, 1, 1), k_owners[o]);
      const int base_pos = 200 + static_cast<int>(o) * 200;
      for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c <= base_pos + r; ++c) {
          mask_all[(o * 32U * static_cast<std::size_t>(kCells)) +
                   static_cast<std::size_t>(r * kCells + c)] = 0.0f;
        }
      }
    }
    const auto mask_f16 = to_f16(mask_all);

    // Owner-common Q view: [d, rows, heads, owners] with nb1 = d*heads*4, nb2 = d*4.
    auto* q_base_c4 =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kD, kHeads, kRows, kOwners), q_raw);
    auto* q_c4 = ggml_permute(c(), q_base_c4, 0, 2, 1, 3);
    auto* m_c4 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kCells, 32, 1, kOwners), mask_f16);
    auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), sinks_f32);
    auto* out_c4 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kD, kHeads, kRows, kOwners));

    kg::FlashAttnOwners in_c4{};
    in_c4.q = q_c4;
    in_c4.mask = m_c4;
    in_c4.sinks = s_t;
    in_c4.output = out_c4;
    in_c4.logical_cohort = kOwners;
    in_c4.owner_count = kOwners;
    in_c4.scale = 1.0f;
    for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
      in_c4.k[o] = k_tensors[o];
      in_c4.v[o] = k_tensors[o];
    }
    ASSERT_TRUE(kg::CheckFlashAttnOwnersCommon(in_c4).has_value());
    Launched(kg::FlashAttnOwnerRootsCommon(launch(), in_c4), "mqa mr c4");
    const auto got_c4 = Download(out_c4);

    // C1 on owner 0 must be bit-identical to C4 owner 0.
    std::vector<float> q_o0(q_raw.begin(),
                            q_raw.begin() + static_cast<std::ptrdiff_t>(kD * kHeads * kRows));
    std::vector<ggml_fp16_t> m_o0(mask_f16.begin(),
                                  mask_f16.begin() + static_cast<std::ptrdiff_t>(kCells * 32));
    auto* q_base_c1 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kD, kHeads, kRows, 1), q_o0);
    auto* q_c1 = ggml_permute(c(), q_base_c1, 0, 2, 1, 3);
    auto* m_c1 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kCells, 32, 1, 1), m_o0);
    auto* out_c1 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kD, kHeads, kRows, 1));
    kg::FlashAttnOwners in_c1{};
    in_c1.q = q_c1;
    in_c1.mask = m_c1;
    in_c1.sinks = s_t;
    in_c1.k[0] = k_tensors[0];
    in_c1.v[0] = k_tensors[0];
    in_c1.output = out_c1;
    in_c1.logical_cohort = 1;
    in_c1.owner_count = 1;
    in_c1.scale = 1.0f;
    ASSERT_TRUE(kg::CheckFlashAttnOwnersCommon(in_c1).has_value());
    Launched(kg::FlashAttnOwnerRootsCommon(launch(), in_c1), "mqa mr c1");
    const auto got_c1 = Download(out_c1);

    for (std::size_t i = 0; i < got_c1.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got_c1[i]));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(got_c4[i]), std::bit_cast<std::uint32_t>(got_c1[i]))
          << "C1 vs C4 multi-row owner-0 bit-exact mismatch idx=" << i;
    }
  }
}

TEST_F(Dsv4FastTest, VecQQ3KRoutedP4MatchesP1BitExact) {
  constexpr std::int64_t kK = 1024;
  constexpr std::int64_t kExperts = 8;
  constexpr std::int64_t kUsed = 2;
  constexpr std::int64_t kTokens = 6;
  for (const std::int64_t nrows : {128, 129}) {
    const std::vector<std::uint8_t> w_bytes = Quantize(GGML_TYPE_Q3_K, kK, nrows * kExperts, 77);
    auto* w = Place(ggml_new_tensor_3d(c(), GGML_TYPE_Q3_K, kK, nrows, kExperts), w_bytes);
    const std::vector<float> x = Normal(88, static_cast<std::size_t>(kK * kTokens));
    auto* input = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kTokens), x);
    auto* q8 = Place(kg::QuantizeQ8(c(), input));
    Launched(kg::RunQuantizeQ8(launch(), q8), "q3k routed quantize");
    std::vector<std::int32_t> ids_host = {0, 3, 1, 0, 3, 2, 0, 3, 2, 1, 3, 0};
    auto* ids = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids_host);

    const std::size_t type_size = ggml_type_size(GGML_TYPE_Q3_K);
    const std::int64_t y_row = (kK + 511) / 512 * 512 / 32;
    auto run_variant = [&](int variant) {
      auto* out = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, nrows, kUsed, kTokens));
      kg::VecQDesc d{};
      d.w = w->data;
      d.y = q8->data;
      d.ids = static_cast<const std::int32_t*>(ids->data);
      d.dst = static_cast<float*>(out->data);
      d.ncols_x = static_cast<int>(kK);
      d.nrows = static_cast<int>(nrows);
      d.stride_row = static_cast<int>(w->nb[1] / type_size);
      d.stride_expert = static_cast<int>(w->nb[2] / type_size);
      d.y_token = static_cast<int>(y_row);
      d.y_slot = 0;
      d.ids_stride = static_cast<int>(ids->nb[1] / sizeof(std::int32_t));
      d.used = static_cast<int>(kUsed);
      d.tokens = static_cast<int>(kTokens);
      d.dst_token = static_cast<int>(out->nb[2] / sizeof(float));
      d.dst_slot = static_cast<int>(out->nb[1] / sizeof(float));
      EXPECT_TRUE(Finish());
      EXPECT_EQ(cudaMemset(out->data, 0, ggml_nbytes(out)), cudaSuccess);
      EXPECT_TRUE(kg::LaunchVecQ(GGML_TYPE_Q3_K, d, variant, nullptr));
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      return Download(out);
    };
    const int p1_var = (nrows % 2 == 0) ? 4 : 3;
    const int p4_var = (nrows % 2 == 0) ? 8 : 9;
    const auto got_p1 = run_variant(p1_var);
    const auto got_p4 = run_variant(p4_var);
    const auto got_def = run_variant(-1);
    ASSERT_EQ(got_p1.size(), got_p4.size());
    for (std::size_t i = 0; i < got_p1.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got_p4[i]));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(got_p1[i]), std::bit_cast<std::uint32_t>(got_p4[i]))
          << "Q3_K P=4 vs P=1 mismatch nrows=" << nrows << " idx=" << i;
      EXPECT_EQ(std::bit_cast<std::uint32_t>(got_p1[i]), std::bit_cast<std::uint32_t>(got_def[i]))
          << "Q3_K default vs P=1 mismatch nrows=" << nrows << " idx=" << i;
    }
  }
}

TEST_F(Dsv4FastTest, OwnerGrouped4MultiRowMatchesReferenceAndC1Parity) {
  auto to_f16 = [](const std::vector<float>& src) {
    std::vector<ggml_fp16_t> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = ggml_fp32_to_fp16(src[i]);
    return out;
  };
  auto host_ref = [](const std::vector<float>& q, const std::vector<ggml_fp16_t>& k,
                     const std::vector<ggml_fp16_t>& v, const std::vector<ggml_fp16_t>& mask, int d,
                     int rows, int heads, int kv_heads, int cells, float scale) {
    const int gqa = heads / kv_heads;
    std::vector<float> out(static_cast<std::size_t>(d * heads * rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < heads; ++h) {
        const int kvh = h / gqa;
        double m = -std::numeric_limits<double>::infinity();
        std::vector<double> scores(static_cast<std::size_t>(cells),
                                   -std::numeric_limits<double>::infinity());
        for (int c = 0; c < cells; ++c) {
          const float mv =
              ggml_fp16_to_fp32(mask[static_cast<std::size_t>(r) * static_cast<std::size_t>(cells) +
                                     static_cast<std::size_t>(c)]);
          if (std::isinf(mv) && mv < 0.0f) continue;
          double dot = 0.0;
          for (int i = 0; i < d; ++i) {
            const double qv = static_cast<double>(
                q[(static_cast<std::size_t>(r) * static_cast<std::size_t>(heads) +
                   static_cast<std::size_t>(h)) *
                      static_cast<std::size_t>(d) +
                  static_cast<std::size_t>(i)]);
            const double kv = static_cast<double>(ggml_fp16_to_fp32(
                k[(static_cast<std::size_t>(c) * static_cast<std::size_t>(kv_heads) +
                   static_cast<std::size_t>(kvh)) *
                      static_cast<std::size_t>(d) +
                  static_cast<std::size_t>(i)]));
            dot += qv * kv;
          }
          const double s = dot * static_cast<double>(scale) + static_cast<double>(mv);
          scores[static_cast<std::size_t>(c)] = s;
          if (s > m) m = s;
        }
        double l = 0.0;
        std::vector<double> acc(static_cast<std::size_t>(d), 0.0);
        if (std::isfinite(m)) {
          for (int c = 0; c < cells; ++c) {
            if (!std::isfinite(scores[static_cast<std::size_t>(c)])) continue;
            const double p = std::exp(scores[static_cast<std::size_t>(c)] - m);
            l += p;
            for (int i = 0; i < d; ++i) {
              acc[static_cast<std::size_t>(i)] +=
                  p * static_cast<double>(ggml_fp16_to_fp32(
                          v[(static_cast<std::size_t>(c) * static_cast<std::size_t>(kv_heads) +
                             static_cast<std::size_t>(kvh)) *
                                static_cast<std::size_t>(d) +
                            static_cast<std::size_t>(i)]));
            }
          }
        }
        const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
        for (int i = 0; i < d; ++i) {
          out[(static_cast<std::size_t>(r) * static_cast<std::size_t>(heads) +
               static_cast<std::size_t>(h)) *
                  static_cast<std::size_t>(d) +
              static_cast<std::size_t>(i)] =
              static_cast<float>(acc[static_cast<std::size_t>(i)] * inv_l);
        }
      }
    }
    return out;
  };

  constexpr int kHeads = 8;
  constexpr int kKvHeads = 2;
  constexpr int kCells = 512;
  constexpr int kOwners = 2;
  for (const int d : {256, 512}) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    for (const int rows : {2, 3, 5, 8}) {
      SCOPED_TRACE(std::format("OwnerGrouped4 D{} rows={}", d, rows));
      // Q layout for OwnerCommon: [d, rows, heads, owners] with packed strides:
      // nb[0]=4, nb[1]=d*heads*4 (row stride), nb[2]=d*4 (head stride), nb[3]=d*heads*rows*4.
      const auto q_vals = Normal(8100U + static_cast<std::uint64_t>(d + rows),
                                 static_cast<std::size_t>(d * rows * kHeads * kOwners), 0.35f);
      auto* q_c2 = ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, rows, kHeads, kOwners);
      q_c2->nb[0] = sizeof(float);
      q_c2->nb[1] = static_cast<std::size_t>(d * kHeads) * sizeof(float);
      q_c2->nb[2] = static_cast<std::size_t>(d) * sizeof(float);
      q_c2->nb[3] = static_cast<std::size_t>(d * kHeads * rows) * sizeof(float);
      const auto q_c2_addr = Allocate(q_vals.size() * sizeof(float));
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(q_c2_addr), q_vals.data(),
                           q_vals.size() * sizeof(float), cudaMemcpyHostToDevice),
                cudaSuccess);
      TensorArena::Bind(q_c2, q_c2_addr);

      std::vector<std::vector<ggml_fp16_t>> k_owners(kOwners);
      std::vector<std::vector<ggml_fp16_t>> v_owners(kOwners);
      std::vector<ggml_tensor*> k_tensors(kOwners);
      std::vector<ggml_tensor*> v_tensors(kOwners);
      std::vector<float> mask_all(static_cast<std::size_t>(kCells * 32 * kOwners),
                                  -std::numeric_limits<float>::infinity());
      for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
        k_owners[o] = to_f16(Normal(
            8200U + static_cast<std::uint64_t>(d) + (o * 31U) + static_cast<std::uint64_t>(rows),
            static_cast<std::size_t>(d * kKvHeads * kCells), 0.25f));
        v_owners[o] = to_f16(Normal(
            8300U + static_cast<std::uint64_t>(d) + (o * 37U) + static_cast<std::uint64_t>(rows),
            static_cast<std::size_t>(d * kKvHeads * kCells), 0.25f));
        auto bind_kv = [&](const std::vector<ggml_fp16_t>& buf) {
          auto* t = ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, kCells, kKvHeads, 1);
          t->nb[0] = sizeof(ggml_fp16_t);
          t->nb[1] = static_cast<std::size_t>(d * kKvHeads) * sizeof(ggml_fp16_t);
          t->nb[2] = static_cast<std::size_t>(d) * sizeof(ggml_fp16_t);
          t->nb[3] = static_cast<std::size_t>(d * kKvHeads * kCells) * sizeof(ggml_fp16_t);
          const auto addr = Allocate(buf.size() * sizeof(ggml_fp16_t));
          EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(addr), buf.data(),
                               buf.size() * sizeof(ggml_fp16_t), cudaMemcpyHostToDevice),
                    cudaSuccess);
          TensorArena::Bind(t, addr);
          return t;
        };
        k_tensors[o] = bind_kv(k_owners[o]);
        v_tensors[o] = bind_kv(v_owners[o]);
        // Causal mask with odd KV lengths (271 for owner 0, 389 for owner 1).
        const int base_len = (o == 0U) ? 271 : 389;
        for (int r = 0; r < rows; ++r) {
          const int vis = std::min(kCells, base_len + r);
          for (int ci = 0; ci < vis; ++ci) {
            mask_all[(o * 32U + static_cast<std::size_t>(r)) * static_cast<std::size_t>(kCells) +
                     static_cast<std::size_t>(ci)] = 0.0f;
          }
        }
      }
      const auto mask_f16 = to_f16(mask_all);
      auto* m_c2 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kCells, 32, 1, kOwners), mask_f16);
      auto* out_c2 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, kHeads, rows, kOwners));

      kg::FlashAttnOwners in_c2{};
      in_c2.q = q_c2;
      in_c2.mask = m_c2;
      in_c2.output = out_c2;
      in_c2.logical_cohort = kOwners;
      in_c2.owner_count = kOwners;
      in_c2.scale = scale;
      for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
        in_c2.k[o] = k_tensors[o];
        in_c2.v[o] = v_tensors[o];
      }
      auto plan_c2 = kg::PlanFlashAttnOwnersCommon(launch(), in_c2);
      ASSERT_TRUE(plan_c2) << plan_c2.error().detail;
      EXPECT_EQ(plan_c2->group, 4);
      EXPECT_EQ(plan_c2->columns, kg::OwnerCommonGrouped4Columns(rows));
      EXPECT_EQ(plan_c2->query_tiles, 1);
      Launched(kg::FlashAttnOwnerRootsCommon(launch(), in_c2), "grouped4 multirow c2");
      const auto got_c2 = Download(out_c2);

      // Run C1 on owner 0 and verify bit-exact parity with C2 owner 0.
      const std::size_t owner_elems = static_cast<std::size_t>(d * kHeads * rows);
      auto* q_c1 = ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, rows, kHeads, 1);
      q_c1->nb[0] = sizeof(float);
      q_c1->nb[1] = static_cast<std::size_t>(d * kHeads) * sizeof(float);
      q_c1->nb[2] = static_cast<std::size_t>(d) * sizeof(float);
      q_c1->nb[3] = owner_elems * sizeof(float);
      TensorArena::Bind(q_c1, q_c2_addr);
      std::vector<ggml_fp16_t> m_o0(mask_f16.begin(),
                                    mask_f16.begin() + static_cast<std::ptrdiff_t>(kCells * 32));
      auto* m_c1 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kCells, 32, 1, 1), m_o0);
      auto* out_c1 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, kHeads, rows, 1));
      kg::FlashAttnOwners in_c1{};
      in_c1.q = q_c1;
      in_c1.mask = m_c1;
      in_c1.k[0] = k_tensors[0];
      in_c1.v[0] = v_tensors[0];
      in_c1.output = out_c1;
      in_c1.logical_cohort = 1;
      in_c1.owner_count = 1;
      in_c1.scale = scale;
      Launched(kg::FlashAttnOwnerRootsCommon(launch(), in_c1), "grouped4 multirow c1");
      const auto got_c1 = Download(out_c1);
      for (std::size_t i = 0; i < got_c1.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(got_c2[i]), std::bit_cast<std::uint32_t>(got_c1[i]))
            << "C1 vs C2 owner-0 bit-exact mismatch d=" << d << " rows=" << rows << " idx=" << i;
      }

      // Verify both owners against independent FP64 host reference.
      for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
        std::vector<float> qo(q_vals.begin() + static_cast<std::ptrdiff_t>(o * owner_elems),
                              q_vals.begin() + static_cast<std::ptrdiff_t>((o + 1U) * owner_elems));
        std::vector<ggml_fp16_t> mo(
            mask_f16.begin() +
                static_cast<std::ptrdiff_t>(o * 32U * static_cast<std::size_t>(kCells)),
            mask_f16.begin() +
                static_cast<std::ptrdiff_t>((o * 32U + static_cast<std::size_t>(rows)) *
                                            static_cast<std::size_t>(kCells)));
        const auto want =
            host_ref(qo, k_owners[o], v_owners[o], mo, d, rows, kHeads, kKvHeads, kCells, scale);
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < want.size(); ++i) {
          const float g = got_c2[o * owner_elems + i];
          ASSERT_TRUE(std::isfinite(g));
          max_diff = std::max(max_diff, std::fabs(g - want[i]));
        }
        EXPECT_LE(max_diff, 1e-3f) << "owner=" << o << " d=" << d << " rows=" << rows;
      }
    }
  }
}

TEST_F(Dsv4FastTest, LargeVocabQ8AndQ6KR4ColdWeightsBitExact) {
  // Exercise large lm_head geometry (N >= 65536, > 4 MiB weights) on Q8_0 and
  // Q6_K: verifies 4-row r4 w4 p1 + cold-weight streaming is bit-exact against
  // 1-row r1 w4 p1 (variant 0) and across tokens=1 vs tokens=2 SetVecQOneToken.
  constexpr std::int64_t kK = 1536;
  constexpr std::int64_t kN = 65536;
  for (const ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q6_K}) {
    SCOPED_TRACE(std::format("LargeVocab {} K={} N={}", ggml_type_name(type), kK, kN));
    const std::vector<std::uint8_t> bytes = Quantize(type, kK, kN, 9100U);
    ggml_tensor* w = Place(ggml_new_tensor_2d(c(), type, kK, kN), bytes);
    const std::vector<float> x2 = Normal(9101U, static_cast<std::size_t>(kK * 2));
    ggml_tensor* input2 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, 2), x2);
    ggml_tensor* input1 = Leaf(GGML_TYPE_F32, {kK, 1, 1, 1}, Address(input2));
    ggml_tensor* q1 = Place(kg::QuantizeQ8(c(), input1));
    ggml_tensor* q2 = Place(kg::QuantizeQ8(c(), input2));
    ggml_tensor* out_default = Place(kg::VecQ(c(), w, q1, nullptr, 1, false));
    ggml_tensor* out_two = Place(kg::VecQ(c(), w, q2, nullptr, 2, false));
    kg::SetVecQOneToken(out_two);
    const std::vector<float> got1 = RunVecQ(q1, out_default, "large vocab tokens=1");
    const std::vector<float> got2 = RunVecQ(q2, out_two, "large vocab tokens=2 one-token");

    // Compare against explicit variant 0 (block r1 w4 p1) bit-for-bit.
    ggml_tensor* out_v0 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kN, 1));
    kg::VecQDesc desc{};
    desc.w = w->data;
    desc.y = q1->data;
    desc.dst = static_cast<float*>(out_v0->data);
    desc.ncols_x = static_cast<int>(kK);
    desc.nrows = static_cast<int>(kN);
    desc.stride_row = static_cast<int>(w->nb[1] / ggml_type_size(type));
    desc.y_token = static_cast<int>(kK / ggml_blck_size(GGML_TYPE_Q8_1));
    desc.used = 1;
    desc.tokens = 1;
    desc.dst_token = static_cast<int>(kN);
    ASSERT_TRUE(kg::LaunchVecQ(type, desc, /*variant=*/0, nullptr));
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    const std::vector<float> want_v0 = Download(out_v0);

    ASSERT_EQ(got1.size(), want_v0.size());
    for (std::size_t i = 0; i < got1.size(); ++i) {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(got1[i]), std::bit_cast<std::uint32_t>(want_v0[i]))
          << "default r4 vs v0 bit-exact mismatch at row " << i;
      ASSERT_EQ(std::bit_cast<std::uint32_t>(got2[i]), std::bit_cast<std::uint32_t>(got1[i]))
          << "tokens=2 token-0 vs tokens=1 bit-exact mismatch at row " << i;
    }
  }
}

TEST_F(Dsv4FastTest, RoutedIq2XxsVariant8AndSinglePairBitExact) {
  // Verify routed IQ2_XXS tokens=4 (variant 9: warp r1 w4 p4 with n==1 fast
  // path and multi-pair path) is memcmp==0 bit-exact against tokens=1
  // (variant 3: warp r1 w4 p1) for both DSV4-Flash (E=256, U=8) and Bolt-74B
  // (E=240, U=9) routing geometries, both unfused and fused SwiGLU.
  struct RoutedCase {
    std::int64_t experts;
    std::int64_t used;
    std::int64_t k;
    std::int64_t n;
  };
  constexpr std::array<RoutedCase, 2> cases = {{
      {256, 8, 1024, 256},  // DSV4-Flash E=256, U=8 (full 8-row CTAs)
      {240, 9, 1024, 258},  // Bolt-74B E=240, U=9 (even N, partial 8-row CTA tail)
  }};
  constexpr std::int64_t kTokens = 4;
  for (const auto& tc : cases) {
    SCOPED_TRACE(std::format("IQ2_XXS E={} U={} K={} N={}", tc.experts, tc.used, tc.k, tc.n));
    const std::size_t expert_bytes =
        ggml_row_size(GGML_TYPE_IQ2_XXS, tc.k) * static_cast<std::size_t>(tc.n);
    std::vector<std::uint8_t> up_all(expert_bytes * static_cast<std::size_t>(tc.experts));
    std::vector<std::uint8_t> gate_all(expert_bytes * static_cast<std::size_t>(tc.experts));
    // Populate distinct quantized weights for every active expert we will route.
    // Construct routes with both n == 1 (unique experts) and n >= 2 (shared
    // across 2, 3, and 4 tokens) so both VecQKernel paths execute in variant 8.
    std::vector<std::int32_t> routes(static_cast<std::size_t>(tc.used * kTokens));
    for (std::int64_t t = 0; t < kTokens; ++t) {
      routes[static_cast<std::size_t>(t * tc.used + 0)] = 7;  // shared by all 4 tokens (n == 4)
      routes[static_cast<std::size_t>(t * tc.used + 1)] =
          (t < 3) ? 19 : static_cast<std::int32_t>(100 + t);  // n == 3 and n == 1
      routes[static_cast<std::size_t>(t * tc.used + 2)] =
          (t % 2 == 0) ? 42 : 43;  // two experts with n == 2
      for (std::int64_t u = 3; u < tc.used; ++u) {
        routes[static_cast<std::size_t>(t * tc.used + u)] =
            static_cast<std::int32_t>((t * tc.used + u) % (tc.experts - 60) + 55);  // unique n == 1
      }
    }
    std::vector<std::int32_t> unique_experts = routes;
    std::sort(unique_experts.begin(), unique_experts.end());
    unique_experts.erase(std::unique(unique_experts.begin(), unique_experts.end()),
                         unique_experts.end());
    for (const std::int32_t e : unique_experts) {
      const auto up_e =
          Quantize(GGML_TYPE_IQ2_XXS, tc.k, tc.n, 9200U + static_cast<std::uint64_t>(e) * 2U);
      const auto gate_e =
          Quantize(GGML_TYPE_IQ2_XXS, tc.k, tc.n, 9201U + static_cast<std::uint64_t>(e) * 2U);
      std::memcpy(up_all.data() + static_cast<std::size_t>(e) * expert_bytes, up_e.data(),
                  expert_bytes);
      std::memcpy(gate_all.data() + static_cast<std::size_t>(e) * expert_bytes, gate_e.data(),
                  expert_bytes);
    }

    auto* up_w = Place(ggml_new_tensor_3d(c(), GGML_TYPE_IQ2_XXS, tc.k, tc.n, tc.experts), up_all);
    auto* gate_w =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_IQ2_XXS, tc.k, tc.n, tc.experts), gate_all);
    const auto x4 = Normal(9300U + static_cast<std::uint64_t>(tc.experts),
                           static_cast<std::size_t>(tc.k * kTokens), 0.5f);
    auto* input4 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.k, 1, kTokens), x4);
    auto* q8_4 = Place(kg::QuantizeQ8(c(), input4));
    auto* ids4 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, tc.used, kTokens), routes);

    auto* out4_unfused = Place(kg::VecQ(c(), up_w, q8_4, ids4, kTokens, false));
    auto* out4_glu = Place(
        kg::VecQ(c(), up_w, q8_4, ids4, kTokens, false, gate_w, kg::VecQGlu::kSwigluClamp, 7.0f));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Launched(kg::RunQuantizeQ8(launch(), q8_4), "q8 tokens=4");
    Launched(kg::RunVecQ(launch(), out4_unfused), "iq2_xxs routed unfused tokens=4");
    Launched(kg::RunVecQ(launch(), out4_glu), "iq2_xxs routed glu tokens=4");
    const auto got4_unfused = Download(out4_unfused);
    const auto got4_glu = Download(out4_glu);

    const std::size_t token_elems = static_cast<std::size_t>(tc.n * tc.used);
    for (std::int64_t t = 0; t < kTokens; ++t) {
      const std::vector<float> xt(x4.begin() + static_cast<std::ptrdiff_t>(t * tc.k),
                                  x4.begin() + static_cast<std::ptrdiff_t>((t + 1) * tc.k));
      const std::vector<std::int32_t> rt(
          routes.begin() + static_cast<std::ptrdiff_t>(t * tc.used),
          routes.begin() + static_cast<std::ptrdiff_t>((t + 1) * tc.used));
      auto* input1 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.k, 1, 1), xt);
      auto* q8_1 = Place(kg::QuantizeQ8(c(), input1));
      auto* ids1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, tc.used, 1), rt);
      auto* out1_unfused = Place(kg::VecQ(c(), up_w, q8_1, ids1, 1, false));
      auto* out1_glu =
          Place(kg::VecQ(c(), up_w, q8_1, ids1, 1, false, gate_w, kg::VecQGlu::kSwigluClamp, 7.0f));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      Launched(kg::RunQuantizeQ8(launch(), q8_1), "q8 tokens=1");
      Launched(kg::RunVecQ(launch(), out1_unfused), "iq2_xxs routed unfused tokens=1");
      Launched(kg::RunVecQ(launch(), out1_glu), "iq2_xxs routed glu tokens=1");
      const auto got1_unfused = Download(out1_unfused);
      const auto got1_glu = Download(out1_glu);
      ASSERT_EQ(got1_unfused.size(), token_elems);
      ASSERT_EQ(got1_glu.size(), token_elems);
      EXPECT_EQ(std::memcmp(got1_unfused.data(),
                            got4_unfused.data() + static_cast<std::size_t>(t) * token_elems,
                            token_elems * sizeof(float)),
                0)
          << "unfused memcmp mismatch at token " << t;
      EXPECT_EQ(
          std::memcmp(got1_glu.data(), got4_glu.data() + static_cast<std::size_t>(t) * token_elems,
                      token_elems * sizeof(float)),
          0)
          << "glu memcmp mismatch at token " << t;
    }
  }
}

TEST_F(Dsv4FastTest, Iq2XxsAndQ2KVecQMatchesMmvqBitExact) {
  // Verify zero-D-126 kBlock32Q8SumF32 arithmetic identity:
  // 1) Routed ggml.mul_mat_id.mmvq (mul_mat_vec_q_moe) vs llmp.q8_1 +
  //    llmp.vecq.experts (variants 3/4/8/9, 1 warp / 32 lanes per row) is
  //    memcmp==0 bit-exact for IQ2_XXS and Q2_K at tokens=1 and tokens=4,
  //    for both even and odd N.
  // 2) Dense ggml.mul_mat.mmvq (mul_mat_vec_q, 4 warps) vs llmp.q8_1 +
  //    llmp.vecq.dense (variants 0/2/6/7, 4 warps) is memcmp==0 bit-exact
  //    for IQ2_XXS and Q2_K at tokens=1 and tokens=4.
  constexpr std::int64_t kExperts = 32;
  constexpr std::int64_t kUsed = 8;
  constexpr std::int64_t kK = 1024;
  for (const ggml_type type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_K}) {
    for (const std::int64_t n : {std::int64_t{256}, std::int64_t{257}}) {
      const bool odd_n = (n % 2) != 0;
      for (const std::int64_t tokens : {std::int64_t{1}, std::int64_t{4}}) {
        SCOPED_TRACE(std::format("type={} N={} tokens={}", ggml_type_name(type), n, tokens));
        const std::size_t expert_bytes = ggml_row_size(type, kK) * static_cast<std::size_t>(n);
        std::vector<std::uint8_t> weights_all(expert_bytes * static_cast<std::size_t>(kExperts));
        std::vector<std::int32_t> routes(static_cast<std::size_t>(kUsed * tokens));
        for (std::int64_t t = 0; t < tokens; ++t) {
          routes[static_cast<std::size_t>(t * kUsed + 0)] = 3;
          routes[static_cast<std::size_t>(t * kUsed + 1)] = (t % 2 == 0) ? 7 : 8;
          for (std::int64_t u = 2; u < kUsed; ++u) {
            routes[static_cast<std::size_t>(t * kUsed + u)] =
                static_cast<std::int32_t>((t * kUsed + u) % (kExperts - 10) + 10);
          }
        }
        std::vector<std::int32_t> unique_experts = routes;
        std::sort(unique_experts.begin(), unique_experts.end());
        unique_experts.erase(std::unique(unique_experts.begin(), unique_experts.end()),
                             unique_experts.end());
        for (const std::int32_t e : unique_experts) {
          const auto we = Quantize(type, kK, n, 9400U + static_cast<std::uint64_t>(e) * 3U);
          std::memcpy(weights_all.data() + static_cast<std::size_t>(e) * expert_bytes, we.data(),
                      expert_bytes);
        }

        // Routed Op::kMatMulId: ggml.mul_mat_id.mmvq (or guarded mmvq_rows for
        // odd N) vs llmp.q8_1 + llmp.vecq.experts (variants 3/4/8/9).
        auto* w3d = Place(ggml_new_tensor_3d(c(), type, kK, n, kExperts), weights_all);
        kg::MarkRowPaddingReadable(w3d);
        const auto x_data = Normal(9500U + static_cast<std::uint64_t>(tokens),
                                   static_cast<std::size_t>(kK * tokens), 0.5f);
        auto* x3d = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kK, 1, tokens), x_data);
        auto* ids = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, tokens), routes);
        auto* ref_routed = Place(ggml_mul_mat_id(c(), w3d, x3d, ids));
        auto* q8_routed = Place(kg::QuantizeQ8(c(), x3d));
        auto* got_routed = Place(kg::VecQ(c(), w3d, q8_routed, ids, tokens, false));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        if (odd_n) {
          const auto plan_r = kg::PlanMulMatVecQRows(launch(), ref_routed);
          ASSERT_TRUE(plan_r.has_value()) << plan_r.error().detail;
          Launched(kg::MulMatVecQRows(launch(), ref_routed), "mmvq_rows routed");
        } else {
          const auto plan_r = kg::PlanMulMatVecQ(launch(), ref_routed);
          ASSERT_TRUE(plan_r.has_value()) << plan_r.error().detail;
          Launched(kg::MulMatVecQ(launch(), ref_routed), "mmvq routed");
        }
        Launched(kg::RunQuantizeQ8(launch(), q8_routed), "q8 routed");
        Launched(kg::RunVecQ(launch(), got_routed), "vecq routed");
        const auto ref_r = Download(ref_routed);
        const auto got_r = Download(got_routed);
        ASSERT_EQ(ref_r.size(), got_r.size());
        EXPECT_EQ(std::memcmp(ref_r.data(), got_r.data(), ref_r.size() * sizeof(float)), 0)
            << "routed mmvq vs vecq memcmp mismatch";

        // Dense Op::kMatMul: ggml.mul_mat.mmvq (or guarded mmvq_rows for odd N)
        // vs llmp.q8_1 + llmp.vecq.dense.
        const auto w2d_bytes = Quantize(type, kK, n, 9600U + static_cast<std::uint64_t>(n));
        auto* w2d = Place(ggml_new_tensor_2d(c(), type, kK, n), w2d_bytes);
        kg::MarkRowPaddingReadable(w2d);
        auto* x2d = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, tokens), x_data);
        auto* ref_dense = Place(ggml_mul_mat(c(), w2d, x2d));
        auto* q8_dense = Place(kg::QuantizeQ8(c(), x2d));
        auto* got_dense = Place(kg::VecQ(c(), w2d, q8_dense, nullptr, tokens, false));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        if (odd_n) {
          const auto plan_d = kg::PlanMulMatVecQRows(launch(), ref_dense);
          ASSERT_TRUE(plan_d.has_value()) << plan_d.error().detail;
          Launched(kg::MulMatVecQRows(launch(), ref_dense), "mmvq_rows dense");
        } else {
          const auto plan_d = kg::PlanMulMatVecQ(launch(), ref_dense);
          ASSERT_TRUE(plan_d.has_value()) << plan_d.error().detail;
          Launched(kg::MulMatVecQ(launch(), ref_dense), "mmvq dense");
        }
        Launched(kg::RunQuantizeQ8(launch(), q8_dense), "q8 dense");
        Launched(kg::RunVecQ(launch(), got_dense), "vecq dense");
        const auto ref_d = Download(ref_dense);
        const auto got_d = Download(got_dense);
        ASSERT_EQ(ref_d.size(), got_d.size());
        EXPECT_EQ(std::memcmp(ref_d.data(), got_d.data(), ref_d.size() * sizeof(float)), 0)
            << "dense mmvq vs vecq memcmp mismatch";

        // Routed FusedKind::kMatMulIdGlu: ggml.mul_mat_id_glu.mmvq_fused
        // (mul_mat_vec_q_moe with use_gate=true, even N) vs llmp.q8_1 +
        // llmp.vecq.experts_glu (variants 3/4/8 with kGlu=true).
        if (!odd_n) {
          std::vector<std::uint8_t> gate_all(expert_bytes * static_cast<std::size_t>(kExperts));
          for (const std::int32_t e : unique_experts) {
            const auto wg = Quantize(type, kK, n, 9700U + static_cast<std::uint64_t>(e) * 5U);
            std::memcpy(gate_all.data() + static_cast<std::size_t>(e) * expert_bytes, wg.data(),
                        expert_bytes);
          }
          auto* gate3d = Place(ggml_new_tensor_3d(c(), type, kK, n, kExperts), gate_all);
          kg::MarkRowPaddingReadable(gate3d);
          auto* ref_glu = Place(kg::MmvqMoe(c(), w3d, x2d, ids, gate3d, nullptr, nullptr,
                                            static_cast<int>(GGML_GLU_OP_SWIGLU_CLAMP), 7.0F));
          auto* got_glu = Place(kg::VecQ(c(), w3d, q8_dense, ids, tokens, false, gate3d,
                                         kg::VecQGlu::kSwigluClamp, 7.0F));
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          const auto plan_g = kg::PlanMmvqMoe(launch(), ref_glu);
          ASSERT_TRUE(plan_g.has_value()) << plan_g.error().detail;
          Launched(kg::RunMmvqMoe(launch(), ref_glu), "mmvq_moe glu");
          Launched(kg::RunVecQ(launch(), got_glu), "vecq routed glu");
          const auto ref_g = Download(ref_glu);
          const auto got_g = Download(got_glu);
          ASSERT_EQ(ref_g.size(), got_g.size());
          EXPECT_EQ(std::memcmp(ref_g.data(), got_g.data(), ref_g.size() * sizeof(float)), 0)
              << "routed glu mmvq_moe vs vecq memcmp mismatch";
        }
      }
    }
  }
}

TEST_F(Dsv4FastTest, Iq2XsAndIq3XxsRoutedMultiTokenBitExact) {
  // Verify routed IQ2_XS and IQ3_XXS multi-token P=4 (variant 8) produces
  // bit-exact (memcmp == 0) results matching tokens=1 (P=1, variant 4) across
  // tokens=1, 4, 16, both unfused (kGlu=0, broadcast and per-slot) and fused
  // SwiGLU (kGlu=1), and both default and SetVecQOneToken schedules.
  constexpr std::int64_t kExperts = 64;
  constexpr std::int64_t kUsed = 8;
  constexpr std::int64_t kK = 1024;
  constexpr std::int64_t kN = 256;
  for (const ggml_type type : {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS}) {
    const std::size_t expert_bytes = ggml_row_size(type, kK) * static_cast<std::size_t>(kN);
    std::vector<std::uint8_t> up_all(expert_bytes * static_cast<std::size_t>(kExperts));
    std::vector<std::uint8_t> gate_all(expert_bytes * static_cast<std::size_t>(kExperts));
    for (std::int64_t e = 0; e < kExperts; ++e) {
      const auto up_e = Quantize(type, kK, kN, 9800U + static_cast<std::uint64_t>(e) * 2U);
      const auto gate_e = Quantize(type, kK, kN, 9801U + static_cast<std::uint64_t>(e) * 2U);
      std::memcpy(up_all.data() + static_cast<std::size_t>(e) * expert_bytes, up_e.data(),
                  expert_bytes);
      std::memcpy(gate_all.data() + static_cast<std::size_t>(e) * expert_bytes, gate_e.data(),
                  expert_bytes);
    }
    auto* up_w = Place(ggml_new_tensor_3d(c(), type, kK, kN, kExperts), up_all);
    auto* gate_w = Place(ggml_new_tensor_3d(c(), type, kK, kN, kExperts), gate_all);

    for (const std::int64_t tokens : {std::int64_t{1}, std::int64_t{4}, std::int64_t{16}}) {
      for (const bool one_token_schedule : {false, true}) {
        SCOPED_TRACE(std::format("type={} tokens={} one_token={}", ggml_type_name(type), tokens,
                                 one_token_schedule));
        // Routes exercise n == tokens (4 full P=4 passes at tokens=16), n == 3,
        // n == 2, and n == 1 (single-pair fast path).
        std::vector<std::int32_t> routes(static_cast<std::size_t>(kUsed * tokens));
        for (std::int64_t t = 0; t < tokens; ++t) {
          routes[static_cast<std::size_t>(t * kUsed + 0)] = 3;  // shared by all tokens
          routes[static_cast<std::size_t>(t * kUsed + 1)] =
              (t < 3) ? 7 : static_cast<std::int32_t>(10 + t);
          routes[static_cast<std::size_t>(t * kUsed + 2)] = (t % 2 == 0) ? 5 : 6;
          for (std::int64_t u = 3; u < kUsed; ++u) {
            routes[static_cast<std::size_t>(t * kUsed + u)] =
                static_cast<std::int32_t>((t * kUsed + u) % (kExperts - 28) + 28);
          }
        }

        const auto x_bc = Normal(9900U + static_cast<std::uint64_t>(tokens),
                                 static_cast<std::size_t>(kK * tokens), 0.5f);
        const auto x_ps = Normal(9950U + static_cast<std::uint64_t>(tokens),
                                 static_cast<std::size_t>(kK * kUsed * tokens), 0.5f);
        auto* in_bc = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kK, 1, tokens), x_bc);
        auto* in_ps = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kK, kUsed, tokens), x_ps);
        auto* q8_bc = Place(kg::QuantizeQ8(c(), in_bc));
        auto* q8_ps = Place(kg::QuantizeQ8(c(), in_ps));
        auto* ids = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, tokens), routes);

        auto* out_unfused = Place(kg::VecQ(c(), up_w, q8_bc, ids, tokens, false));
        auto* out_ps = Place(kg::VecQ(c(), up_w, q8_ps, ids, tokens, true));
        auto* out_glu = Place(kg::VecQ(c(), up_w, q8_bc, ids, tokens, false, gate_w,
                                       kg::VecQGlu::kSwigluClamp, 7.0f));
        if (one_token_schedule) {
          kg::SetVecQOneToken(out_unfused);
          kg::SetVecQOneToken(out_ps);
          kg::SetVecQOneToken(out_glu);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        Launched(kg::RunQuantizeQ8(launch(), q8_bc), "q8 bc");
        Launched(kg::RunQuantizeQ8(launch(), q8_ps), "q8 ps");
        Launched(kg::RunVecQ(launch(), out_unfused), "vecq unfused");
        Launched(kg::RunVecQ(launch(), out_ps), "vecq per_slot");
        Launched(kg::RunVecQ(launch(), out_glu), "vecq glu");
        const auto got_unfused = Download(out_unfused);
        const auto got_ps = Download(out_ps);
        const auto got_glu = Download(out_glu);

        const std::size_t token_elems = static_cast<std::size_t>(kN * kUsed);
        for (std::int64_t t = 0; t < tokens; ++t) {
          const std::vector<float> xt_bc(x_bc.begin() + static_cast<std::ptrdiff_t>(t * kK),
                                         x_bc.begin() + static_cast<std::ptrdiff_t>((t + 1) * kK));
          const std::vector<float> xt_ps(
              x_ps.begin() + static_cast<std::ptrdiff_t>(t * kUsed * kK),
              x_ps.begin() + static_cast<std::ptrdiff_t>((t + 1) * kUsed * kK));
          const std::vector<std::int32_t> rt(
              routes.begin() + static_cast<std::ptrdiff_t>(t * kUsed),
              routes.begin() + static_cast<std::ptrdiff_t>((t + 1) * kUsed));
          auto* in1_bc = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kK, 1, 1), xt_bc);
          auto* in1_ps = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kK, kUsed, 1), xt_ps);
          auto* q8_1_bc = Place(kg::QuantizeQ8(c(), in1_bc));
          auto* q8_1_ps = Place(kg::QuantizeQ8(c(), in1_ps));
          auto* ids1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, 1), rt);
          auto* ref_unfused = Place(kg::VecQ(c(), up_w, q8_1_bc, ids1, 1, false));
          auto* ref_ps = Place(kg::VecQ(c(), up_w, q8_1_ps, ids1, 1, true));
          auto* ref_glu = Place(kg::VecQ(c(), up_w, q8_1_bc, ids1, 1, false, gate_w,
                                         kg::VecQGlu::kSwigluClamp, 7.0f));
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          Launched(kg::RunQuantizeQ8(launch(), q8_1_bc), "q8_1 bc");
          Launched(kg::RunQuantizeQ8(launch(), q8_1_ps), "q8_1 ps");
          Launched(kg::RunVecQ(launch(), ref_unfused), "ref unfused");
          Launched(kg::RunVecQ(launch(), ref_ps), "ref per_slot");
          Launched(kg::RunVecQ(launch(), ref_glu), "ref glu");
          const auto want_unfused = Download(ref_unfused);
          const auto want_ps = Download(ref_ps);
          const auto want_glu = Download(ref_glu);
          ASSERT_EQ(want_unfused.size(), token_elems);
          EXPECT_EQ(std::memcmp(want_unfused.data(),
                                got_unfused.data() + static_cast<std::size_t>(t) * token_elems,
                                token_elems * sizeof(float)),
                    0)
              << "unfused memcmp mismatch at token " << t;
          EXPECT_EQ(
              std::memcmp(want_ps.data(), got_ps.data() + static_cast<std::size_t>(t) * token_elems,
                          token_elems * sizeof(float)),
              0)
              << "per_slot memcmp mismatch at token " << t;
          EXPECT_EQ(std::memcmp(want_glu.data(),
                                got_glu.data() + static_cast<std::size_t>(t) * token_elems,
                                token_elems * sizeof(float)),
                    0)
              << "glu memcmp mismatch at token " << t;
        }
      }
    }
  }
}

}  // namespace
