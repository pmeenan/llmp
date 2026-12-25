// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4's ds4 prefill stage mechanisms, the fast plan's defaults
// (graph_plan.h SetDsv4PrefillStages;
// docs/experiments/ds4-prefill-stages), on a GB10 (label `gpu`): each
// against the separate launches it replaces, byte for byte:
// - the HC mix input as F16 rows: alone, with the HC post before it, and
//   with the post also forming the ordered expert reduction and the shared
//   expert's add, which it leaves unwritten;
// - the shared F16 copy of an activation and the cuBLAS products reading it;
// - the Q-head's F16 rows, and the D512 MMA flash attention (plain and wide)
//   and the ds4 HCA core reading them in place of F32 Q;
// - output-A's coalesced weight repack;
// - two dense products of one quantized type (Q8_0, Q5_K, Q6_K) sharing one
//   quantization of their activation;
// - the GB10 IQ2 occupancy-two pair's SwiGLU write-back, and its quantizing
//   form with the Q2_K down product that reads it unquantized, at the
//   measured shape;
// and what the planner selects for each, what the checks refuse, and the
// registry's declarations. The model-level selection over whole graphs is
// dsv4_test.cc's.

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
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "execution/registry.h"
#include "families/dsv4.h"
#include "ggml-impl.h"  // ggml_rope_yarn_corr_dims
#include "ggml.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/ggml_support.h"
#include "kernels/ggml/hc_norm.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/outa.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/qhead.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/weighted_reduce.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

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
namespace fam = llmp::test_support::families;

constexpr std::uint64_t kWorkspace = 1ULL << 30;
constexpr std::int64_t kWidth = 4096;
constexpr std::int64_t kStreams = 4;
constexpr std::int64_t kFlat = kWidth * kStreams;
constexpr float kEps = 1e-6f;

std::size_t N(std::int64_t count) { return static_cast<std::size_t>(count); }

std::vector<float> Normal(std::uint64_t seed, std::size_t count, float sigma = 1.0f) {
  std::mt19937_64 random(seed);
  std::normal_distribution<float> normal(0.0f, sigma);
  std::vector<float> values(count);
  for (float& v : values) {
    v = normal(random);
  }
  return values;
}

// Round to nearest, as the launchers' F32-to-F16 conversions round.
std::vector<ggml_fp16_t> Halves(const std::vector<float>& values) {
  std::vector<ggml_fp16_t> halves(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    halves[i] = ggml_fp32_to_fp16(values[i]);
  }
  return halves;
}

// `rows` rows of `k` values of `type` as random blocks, whose F16 scale
// fields (at `scales` within each block) all hold `scale`: every other bit
// pattern is a valid code of these formats.
std::vector<std::uint8_t> RandomBlocks(ggml_type type, std::int64_t k, std::int64_t rows,
                                       std::uint64_t seed,
                                       std::initializer_list<std::size_t> scales, float scale) {
  const std::size_t block = ggml_type_size(type);
  std::vector<std::uint8_t> bytes(ggml_row_size(type, k) * N(rows));
  std::mt19937_64 random(seed);
  for (std::size_t i = 0; i < bytes.size(); i += sizeof(std::uint64_t)) {
    const std::uint64_t word = random();
    std::memcpy(bytes.data() + i, &word, std::min(sizeof(word), bytes.size() - i));
  }
  const ggml_fp16_t half = ggml_fp32_to_fp16(scale);
  for (std::size_t at = 0; at < bytes.size(); at += block) {
    for (const std::size_t offset : scales) {
      std::memcpy(bytes.data() + at + offset, &half, sizeof(half));
    }
  }
  return bytes;
}

template <typename T>
void ExpectSameBytes(const std::vector<T>& got, const std::vector<T>& want,
                     const std::string& what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  if (std::ranges::equal(std::as_bytes(std::span(got)), std::as_bytes(std::span(want)))) {
    return;
  }
  using Bits = std::array<std::byte, sizeof(T)>;
  std::size_t first = got.size();
  std::size_t differing = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (std::bit_cast<Bits>(got[i]) != std::bit_cast<Bits>(want[i]) && differing++ == 0) {
      first = i;
    }
  }
  ADD_FAILURE() << what << ": " << differing << " of " << got.size()
                << " values differ, the first at " << first;
}

void ExpectNmse(const std::vector<float>& got, const std::vector<float>& want, double bound,
                const std::string& what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_TRUE(std::isfinite(got[i])) << what << " non-finite at " << i;
    const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    num += d * d;
    den += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  ASSERT_GT(den, 0.0) << what;
  EXPECT_LE(num / den, bound) << what << ": NMSE=" << (num / den);
}

std::vector<std::uint8_t> QuantizeWeights(ggml_type type, std::int64_t k, std::int64_t rows,
                                          std::uint64_t seed) {
  const std::size_t total = static_cast<std::size_t>(k * rows);
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> source(total);
  for (auto& v : source) v = dist(rng);

  std::vector<std::uint8_t> bytes(ggml_row_size(type, k) * static_cast<std::size_t>(rows));
  if (type == GGML_TYPE_F32) {
    std::memcpy(bytes.data(), source.data(), bytes.size());
    return bytes;
  }
  if (type == GGML_TYPE_F16) {
    auto* dst = reinterpret_cast<ggml_fp16_t*>(bytes.data());
    for (std::size_t i = 0; i < total; ++i) dst[i] = ggml_fp32_to_fp16(source[i]);
    return bytes;
  }
  if (type == GGML_TYPE_BF16) {
    auto* dst = reinterpret_cast<ggml_bf16_t*>(bytes.data());
    for (std::size_t i = 0; i < total; ++i) dst[i] = ggml_fp32_to_bf16(source[i]);
    return bytes;
  }
  ggml_quantize_init(type);
  const std::vector<float> imatrix(static_cast<std::size_t>(k), 1.0f);
  const auto* im = ggml_quantize_requires_imatrix(type) ? imatrix.data() : nullptr;
  const std::size_t written =
      ggml_quantize_chunk(type, source.data(), bytes.data(), 0, rows, k, im);
  EXPECT_EQ(written, bytes.size());
  return bytes;
}

void Launched(const std::expected<void, KernelFailure>& result, const std::string& what) {
  EXPECT_TRUE(result.has_value()) << what << ": " << (result ? "" : result.error().detail);
}

std::uint64_t Address(const ggml_tensor* t) { return reinterpret_cast<std::uintptr_t>(t->data); }

int ComputeCapability() {
  int major = 0;
  int minor = 0;
  EXPECT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  EXPECT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  return (100 * major) + (10 * minor);
}

class Dsv4StagesTest : public ::testing::Test {
 protected:
  void SetUp() override {
    execution_ = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    const Bytes cublas = kg::CublasHandle::UpstreamWorkspace(ComputeCapability());
    auto handle = kg::CublasHandle::Create(0, *execution_, stream_,
                                           {.base = Allocate(cublas.value()), .size = cublas});
    ASSERT_TRUE(handle.has_value()) << (handle ? "" : handle.error().detail);
    cublas_ = std::move(*handle);
    const std::uint64_t workspace = Allocate(kWorkspace);
    auto launch = LaunchContext::Create(
        0, *execution_, stream_, {.base = workspace, .size = Bytes(kWorkspace)}, cublas_.get());
    ASSERT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    launch_ = std::move(*launch);
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(512)));
  }

  void TearDown() override {
    Finish();
    launch_.reset();
    cublas_.reset();
    ASSERT_TRUE(execution_->DestroyStream(stream_).has_value());
    for (void* pointer : device_) {
      EXPECT_EQ(cudaFree(pointer), cudaSuccess);
    }
  }

  void Finish() {
    const auto fence = Checked(execution_->Record(stream_));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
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
      EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(address), data.data(), size,  // NOLINT
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    return tensor;
  }

  // Overwrites a placed tensor with `byte` (so a stale result cannot pass).
  void Poison(const ggml_tensor* tensor, int byte = 0xFF) {
    Finish();
    EXPECT_EQ(cudaMemset(tensor->data, byte, ggml_nbytes(tensor)), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  template <typename T = float>
  std::vector<T> Download(const ggml_tensor* tensor) {
    Finish();
    std::vector<T> values(ggml_nbytes(tensor) / sizeof(T));
    EXPECT_EQ(cudaMemcpy(values.data(), tensor->data, ggml_nbytes(tensor), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return values;
  }

  // The HC post's inputs for `rows` tokens: the block output, the four
  // streams, the post weights and the combination.
  struct HcInputs {
    ggml_tensor* streams;
    ggml_tensor* post;
    ggml_tensor* comb;
  };
  HcInputs PlaceHcInputs(std::int64_t rows, std::uint64_t seed) {
    return PlaceHcInputsGeneral(kWidth, kStreams, rows, seed);
  }

  HcInputs PlaceHcInputsGeneral(std::int64_t width, std::int64_t streams, std::int64_t rows,
                                std::uint64_t seed) {
    const std::int64_t flat = width * streams;
    return {.streams = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, streams, rows),
                             Normal(seed, N(flat * rows))),
            .post = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, streams, rows),
                          Normal(seed + 1, N(streams * rows))),
            .comb = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, streams, streams, rows),
                          Normal(seed + 2, N(streams * streams * rows), 0.5f))};
  }

  // The reference: the HC post, then native rms_norm over its flat view.
  std::pair<std::vector<float>, std::vector<float>> ReferencePostNorm(ggml_tensor* y,
                                                                      const HcInputs& in,
                                                                      std::int64_t rows) {
    return ReferencePostNormGeneral(y, in, kWidth, kStreams, rows);
  }

  std::pair<std::vector<float>, std::vector<float>> ReferencePostNormGeneral(ggml_tensor* y,
                                                                             const HcInputs& in,
                                                                             std::int64_t width,
                                                                             std::int64_t streams,
                                                                             std::int64_t rows) {
    const std::int64_t flat = width * streams;
    auto* post = Place(ggml_dsv4_hc_post(c(), y, in.streams, in.post, in.comb));
    Launched(kg::HcPost(launch(), post), "reference HC post");
    auto* flat_tensor = ggml_reshape_2d(c(), post, flat, rows);
    flat_tensor->data = post->data;
    auto* norm = Place(ggml_rms_norm(c(), flat_tensor, kEps));
    Launched(kg::RmsNorm(launch(), norm), "reference flat norm");
    return {Download(post), Download(norm)};
  }

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_;
  std::vector<void*> device_;
  std::unique_ptr<kg::CublasHandle> cublas_;
  std::unique_ptr<LaunchContext> launch_;
  std::unique_ptr<TensorArena> arena_;
};

TEST_F(Dsv4StagesTest, TheHcMixInputRowsAreTheNativeNormRoundedToNearest) {
  for (const std::int64_t rows : {1, 64, 2048}) {
    const std::string what = std::format("{} rows", rows);
    auto* flat = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kFlat, rows),
                       Normal(300 + static_cast<std::uint64_t>(rows), N(kFlat * rows), 3.0f));
    auto* norm = Place(ggml_rms_norm(c(), flat, kEps));
    Launched(kg::RmsNorm(launch(), norm), what + " native norm");
    ASSERT_TRUE(kg::Dsv4HcNormF16Fits(flat, kEps)) << what;
    auto* rows16 = Place(kg::Dsv4HcNormF16(c(), flat, kEps));
    ASSERT_TRUE(kg::CheckDsv4HcNormF16(rows16).has_value()) << what;
    Launched(kg::RunDsv4HcNormF16(launch(), rows16), what + " F16 rows");
    ExpectSameBytes(Download<ggml_fp16_t>(rows16), Halves(Download(norm)), what);
    // With F32 mixing weights, F32 rows: rms_norm's own output.
    auto* rows32 = Place(kg::Dsv4HcNormF16(c(), flat, kEps, GGML_TYPE_F32));
    ASSERT_TRUE(kg::CheckDsv4HcNormF16(rows32).has_value()) << what;
    Launched(kg::RunDsv4HcNormF16(launch(), rows32), what + " F32 rows");
    ExpectSameBytes(Download(rows32), Download(norm), what + " F32");
  }
  auto* flat = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kFlat, 8));
  EXPECT_FALSE(kg::Dsv4HcNormF16Fits(flat, 0.0f));
  EXPECT_FALSE(kg::Dsv4HcNormF16Fits(flat, std::numeric_limits<float>::quiet_NaN()));
  EXPECT_TRUE(kg::Dsv4HcNormF16Fits(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, 8), kEps));
  EXPECT_FALSE(kg::Dsv4HcNormF16Fits(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFlat, 8, 2), kEps));
  EXPECT_FALSE(kg::Dsv4HcNormF16Fits(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kFlat, 8), kEps));
  auto* aliased = kg::Dsv4HcNormF16(c(), flat, kEps);
  TensorArena::Bind(aliased, Address(flat));
  EXPECT_FALSE(kg::CheckDsv4HcNormF16(aliased).has_value());
}

TEST_F(Dsv4StagesTest, TheHcPostWritesItsStreamsAndTheNextMixInputRows) {
  for (const std::int64_t rows : {1, 64, 2048}) {
    const std::string what = std::format("{} rows", rows);
    auto* y = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, rows),
                    Normal(310 + static_cast<std::uint64_t>(rows), N(kWidth * rows)));
    const HcInputs in = PlaceHcInputs(rows, 320 + static_cast<std::uint64_t>(rows));
    const auto [want_streams, want_norm] = ReferencePostNorm(y, in, rows);
    auto* post = Place(ggml_dsv4_hc_post(c(), y, in.streams, in.post, in.comb));
    auto* flat = ggml_reshape_2d(c(), post, kFlat, rows);
    flat->data = post->data;
    auto* norm = Place(kg::Dsv4HcNormF16(c(), flat, kEps));
    const std::array<ggml_tensor*, 3> nodes = {post, flat, norm};
    const auto found = kg::Dsv4HcPostNormF16At(nodes, 0);
    ASSERT_TRUE(found.has_value()) << what;
    const auto fused_nodes = found.value_or(kg::Dsv4HcPostNormF16Nodes{});
    EXPECT_EQ(fused_nodes.post, post);
    EXPECT_EQ(fused_nodes.norm, norm);
    EXPECT_FALSE(kg::Dsv4HcPostNormF16At(nodes, 1).has_value());
    ASSERT_TRUE(kg::CheckDsv4HcPostNormF16(post, norm).has_value()) << what;
    Launched(kg::RunDsv4HcPostNormF16(launch(), post, norm), what);
    ExpectSameBytes(Download(post), want_streams, what + " streams");
    ExpectSameBytes(Download<ggml_fp16_t>(norm), Halves(want_norm), what + " mix-input rows");
    // F32 rows (F32 mixing weights): the native norm itself.
    auto* norm32 = Place(kg::Dsv4HcNormF16(c(), flat, kEps, GGML_TYPE_F32));
    ASSERT_TRUE(kg::CheckDsv4HcPostNormF16(post, norm32).has_value()) << what;
    Launched(kg::RunDsv4HcPostNormF16(launch(), post, norm32), what + " F32");
    ExpectSameBytes(Download(post), want_streams, what + " streams beside F32 rows");
    ExpectSameBytes(Download(norm32), want_norm, what + " F32 mix-input rows");
    // Outputs over an input are refused before any launch.
    auto alias = *norm;
    alias.data = in.streams->data;
    EXPECT_FALSE(kg::CheckDsv4HcPostNormF16(post, &alias).has_value()) << what;
  }
}

TEST_F(Dsv4StagesTest, GenericHcNormMatchesRmsNormAcrossWidthsAndStreams) {
  struct Case {
    std::int64_t cols;
    std::int64_t rows;
  };
  for (const auto [cols, rows] :
       std::array<Case, 4>{Case{192, 16}, Case{1920, 8}, Case{32, 65537}, Case{512, 1}}) {
    const std::string what = std::format("{} cols, {} rows", cols, rows);
    auto* flat = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, cols, rows),
                       Normal(400 + static_cast<std::uint64_t>(cols + rows), N(cols * rows), 2.0f));
    auto* ref_norm = Place(ggml_rms_norm(c(), flat, kEps));
    Launched(kg::RmsNorm(launch(), ref_norm), what + " native norm");
    const auto want_norm = Download(ref_norm);

    ASSERT_TRUE(kg::Dsv4HcNormF16Fits(flat, kEps)) << what;

    // F32 rows
    auto* norm32 = Place(kg::Dsv4HcNormF16(c(), flat, kEps, GGML_TYPE_F32));
    ASSERT_TRUE(kg::CheckDsv4HcNormF16(norm32).has_value()) << what;
    Launched(kg::RunDsv4HcNormF16(launch(), norm32), what + " F32 rows");
    ExpectSameBytes(Download(norm32), want_norm, what + " F32 bit-exact");

    // F16 rows
    auto* norm16 = Place(kg::Dsv4HcNormF16(c(), flat, kEps, GGML_TYPE_F16));
    ASSERT_TRUE(kg::CheckDsv4HcNormF16(norm16).has_value()) << what;
    Launched(kg::RunDsv4HcNormF16(launch(), norm16), what + " F16 rows");
    ExpectSameBytes(Download<ggml_fp16_t>(norm16), Halves(want_norm), what + " F16 bit-exact");
  }
}

TEST_F(Dsv4StagesTest, GenericHcPostNormMatchesReferenceAcrossWidthsAndStreams) {
  struct Case {
    std::int64_t width;
    std::int64_t streams;
    std::int64_t rows;
  };
  for (const auto [width, streams, rows] : std::array<Case, 10>{
           Case{5120, 4, 3}, Case{8192, 4, 2}, Case{8193, 4, 1}, Case{4097, 3, 2}, Case{3072, 4, 2},
           Case{64, 3, 16}, Case{384, 5, 8}, Case{128, 1, 4}, Case{64, 8, 4}, Case{16, 2, 65537}}) {
    const std::int64_t flat_dim = width * streams;
    const std::string what = std::format("width {}, streams {}, rows {}", width, streams, rows);
    const auto seed = static_cast<std::uint64_t>(width + streams * 100 + rows);
    auto* y =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), Normal(seed, N(width * rows)));
    const HcInputs in = PlaceHcInputsGeneral(width, streams, rows, seed + 10);
    const auto [want_streams, want_norm] = ReferencePostNormGeneral(y, in, width, streams, rows);

    // F16 output
    auto* post16 = Place(ggml_dsv4_hc_post(c(), y, in.streams, in.post, in.comb));
    auto* flat16 = ggml_reshape_2d(c(), post16, flat_dim, rows);
    flat16->data = post16->data;
    auto* norm16 = Place(kg::Dsv4HcNormF16(c(), flat16, kEps));
    const std::array<ggml_tensor*, 3> nodes16 = {post16, flat16, norm16};
    const auto found16 = kg::Dsv4HcPostNormF16At(nodes16, 0);
    ASSERT_TRUE(found16.has_value()) << what;
    EXPECT_EQ(found16->post, post16);
    EXPECT_EQ(found16->norm, norm16);
    ASSERT_TRUE(kg::CheckDsv4HcPostNormF16(post16, norm16).has_value()) << what;
    Launched(kg::RunDsv4HcPostNormF16(launch(), post16, norm16), what + " F16 launch");
    ExpectSameBytes(Download(post16), want_streams, what + " streams");
    ExpectSameBytes(Download<ggml_fp16_t>(norm16), Halves(want_norm), what + " F16 mix rows");

    // F32 output
    auto* post32 = Place(ggml_dsv4_hc_post(c(), y, in.streams, in.post, in.comb));
    auto* flat32 = ggml_reshape_2d(c(), post32, flat_dim, rows);
    flat32->data = post32->data;
    auto* norm32 = Place(kg::Dsv4HcNormF16(c(), flat32, kEps, GGML_TYPE_F32));
    ASSERT_TRUE(kg::CheckDsv4HcPostNormF16(post32, norm32).has_value()) << what;
    Launched(kg::RunDsv4HcPostNormF16(launch(), post32, norm32), what + " F32 launch");
    ExpectSameBytes(Download(post32), want_streams, what + " streams F32");
    ExpectSameBytes(Download(norm32), want_norm, what + " F32 mix rows");
  }
}

TEST_F(Dsv4StagesTest, TheHcPostFormsTheExpertSumItLeavesUnwritten) {
  for (const std::int64_t rows : {9, 2048}) {
    const std::string what = std::format("{} rows", rows);
    const auto seed = static_cast<std::uint64_t>(rows);
    auto* down = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 6, rows),
                       Normal(330 + seed, N(kWidth * 6 * rows)));
    auto* weights = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, 6, rows),
                          Normal(340 + seed, N(6 * rows), 0.25f));
    auto* shared = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, rows),
                         Normal(350 + seed, N(kWidth * rows)));
    const HcInputs in = PlaceHcInputs(rows, 360 + seed);
    // The ordinary order: the ordered reduction, the shared add, the post.
    auto* ref_reduce = Place(kg::Dsv4OrderedReduce(c(), down, weights));
    Launched(kg::RunDsv4OrderedReduce(launch(), ref_reduce), what + " reduction");
    auto* ref_add = Place(ggml_add(c(), ref_reduce, shared));
    Launched(kg::Add(launch(), ref_add), what + " shared add");
    const auto [want_streams, want_norm] = ReferencePostNorm(ref_add, in, rows);

    const std::vector<float> sentinel(N(kWidth * rows), 17.0f);
    auto* reduce = Place(kg::Dsv4OrderedReduce(c(), down, weights), sentinel);
    auto* add = Place(ggml_add(c(), reduce, shared), sentinel);
    auto* post = Place(ggml_dsv4_hc_post(c(), add, in.streams, in.post, in.comb));
    auto* flat = ggml_reshape_2d(c(), post, kFlat, rows);
    flat->data = post->data;
    auto* norm = Place(kg::Dsv4HcNormF16(c(), flat, kEps));
    const std::array<ggml_tensor*, 5> nodes = {reduce, add, post, flat, norm};
    std::size_t at = 0;
    const auto found = kg::Dsv4HcPostExpertsAt(nodes, 0, &at);
    ASSERT_TRUE(found.has_value()) << what;
    const auto fused_nodes = found.value_or(kg::Dsv4HcPostExpertsNodes{});
    EXPECT_EQ(at, 1U);
    EXPECT_EQ(fused_nodes.reduce, reduce);
    EXPECT_EQ(fused_nodes.add, add);
    EXPECT_EQ(fused_nodes.post, post);
    EXPECT_EQ(fused_nodes.norm, norm);
    // General reduction admission must not expand this separately hard-coded fusion.
    auto different_down = *down;
    different_down.ne[1] = 5;
    auto different_reduce = *reduce;
    different_reduce.src[0] = &different_down;
    auto different_add = *add;
    different_add.src[0] = &different_reduce;
    auto different_post = *post;
    different_post.src[0] = &different_add;
    EXPECT_FALSE(kg::CheckDsv4HcPostExpertsNormF16(&different_reduce, &different_add,
                                                   &different_post, norm));
    // A sum another node reads must be written: no fusion then.
    auto* reader = ggml_scale(c(), add, 2.0f);
    const std::array<ggml_tensor*, 6> read = {reduce, add, post, flat, norm, reader};
    EXPECT_FALSE(kg::Dsv4HcPostExpertsAt(read, 0, &at).has_value()) << what;
    ASSERT_TRUE(kg::CheckDsv4HcPostExpertsNormF16(reduce, add, post, norm).has_value()) << what;
    Launched(kg::RunDsv4HcPostExpertsNormF16(launch(), reduce, add, post, norm), what);
    ExpectSameBytes(Download(post), want_streams, what + " streams");
    ExpectSameBytes(Download<ggml_fp16_t>(norm), Halves(want_norm), what + " mix-input rows");
    ExpectSameBytes(Download(reduce), sentinel, what + " reduction unwritten");
    ExpectSameBytes(Download(add), sentinel, what + " sum unwritten");
    // F32 rows (F32 mixing weights): the native norm itself.
    auto* norm32 = Place(kg::Dsv4HcNormF16(c(), flat, kEps, GGML_TYPE_F32));
    ASSERT_TRUE(kg::CheckDsv4HcPostExpertsNormF16(reduce, add, post, norm32).has_value()) << what;
    Launched(kg::RunDsv4HcPostExpertsNormF16(launch(), reduce, add, post, norm32), what + " F32");
    ExpectSameBytes(Download(post), want_streams, what + " streams beside F32 rows");
    ExpectSameBytes(Download(norm32), want_norm, what + " F32 mix-input rows");
  }
}

TEST_F(Dsv4StagesTest, OneSharedF16CopyFeedsTheSameCublasProducts) {
  for (const std::int64_t rows : {64, 2048}) {
    const std::string what = std::format("{} rows", rows);
    const auto values = Normal(370 + static_cast<std::uint64_t>(rows), N(kWidth * rows));
    auto* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, rows), values);
    auto* w = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, 512),
                    Halves(Normal(380, N(kWidth * 512), 0.05f)));
    ASSERT_TRUE(kg::Dsv4F16CopyFits(x)) << what;
    auto* copy = Place(kg::Dsv4F16Copy(c(), x));
    ASSERT_TRUE(kg::CheckDsv4F16Copy(copy).has_value()) << what;
    Launched(kg::RunDsv4F16Copy(launch(), copy), what + " copy");
    ExpectSameBytes(Download<ggml_fp16_t>(copy), Halves(values), what + " copy");
    auto* from_f32 = Place(ggml_mul_mat(c(), w, x));
    Launched(kg::MulMatCublas(launch(), from_f32), what + " F32 activation");
    auto* from_copy = Place(ggml_mul_mat(c(), w, copy));
    // Only the cuBLAS path reads F16 activations.
    EXPECT_FALSE(kg::CheckMulMat(from_copy).has_value()) << what;
    ASSERT_TRUE(kg::CheckMulMatCublasOperands(from_copy).has_value()) << what;
    Launched(kg::MulMatCublas(launch(), from_copy), what + " shared copy");
    ExpectSameBytes(Download(from_copy), Download(from_f32), what + " product");
  }
  EXPECT_FALSE(kg::Dsv4F16CopyFits(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4095, 64)));
  EXPECT_FALSE(kg::Dsv4F16CopyFits(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 64, 2)));
  auto* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, 64));
  auto* aliased = kg::Dsv4F16Copy(c(), x);
  TensorArena::Bind(aliased, Address(x));
  EXPECT_FALSE(kg::CheckDsv4F16Copy(aliased).has_value());
}

TEST_F(Dsv4StagesTest, TheQHeadsF16RowsAreItsF32RowsRoundedToNearest) {
  const auto& profile = fam::Dsv4Flash();
  for (const std::int64_t rows : {64, 2048}) {
    const auto count = N(512LL * 64 * rows);
    auto* input = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 512, 64, rows), Normal(711, count));
    std::vector<std::int32_t> values(N(rows));
    constexpr std::array<std::int32_t, 6> positions{0, 97, 4095, 131071, 262143, 1048575};
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = positions[i % positions.size()];
    }
    auto* pos = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows), values);
    for (const bool yarn : {false, true}) {
      const std::string what = std::format("{} rows, YaRN {}", rows, yarn);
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
      auto* f32 = Place(kg::Dsv4QHead(c(), input, pos, params));
      auto* f16 = Place(kg::Dsv4QHead(c(), input, pos, params, GGML_TYPE_F16));
      EXPECT_EQ(f16->type, GGML_TYPE_F16);
      ASSERT_TRUE(kg::CheckDsv4QHead(f16).has_value()) << what;
      Launched(kg::RunDsv4QHead(launch(), f32), what + " F32");
      Launched(kg::RunDsv4QHead(launch(), f16), what + " F16");
      ExpectSameBytes(Download<ggml_fp16_t>(f16), Halves(Download(f32)), what);
    }
  }
}

// The Q-head's F16 rows, as the graph feeds them to attention: [512, 64,
// rows] permuted to [512, rows, 64].
struct Queries {
  ggml_tensor* f32;
  ggml_tensor* f16;
};

TEST_F(Dsv4StagesTest, D512FlashAttentionReadsF16QueriesAsItRoundsF32Ones) {
  struct Case {
    std::int64_t rows;
    std::int64_t cells;
    std::int32_t n_kv_max;  // > 0: at most this many unmasked cells per row
  };
  for (const Case& test : {Case{64, 1024, 0}, Case{70, 4096, 256}}) {
    const std::string what = std::format("{} rows over {} cells", test.rows, test.cells);
    const auto values = Normal(391, N(512LL * 64 * test.rows), 0.5f);
    auto* packed32 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 512, 64, test.rows), values);
    auto* packed16 =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, 512, 64, test.rows), Halves(values));
    const Queries q{.f32 = ggml_permute(c(), packed32, 0, 2, 1, 3),
                    .f16 = ggml_permute(c(), packed16, 0, 2, 1, 3)};
    auto* kv = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, 512, test.cells, 1, 1),
                     Halves(Normal(392, N(512 * test.cells), 0.5f)));
    std::vector<float> mask(N(test.cells * test.rows), -std::numeric_limits<float>::infinity());
    std::mt19937 random(393);  // NOLINT(bugprone-random-generator-seed): reproducible
    for (std::int64_t r = 0; r < test.rows; ++r) {
      if (test.n_kv_max > 0) {
        std::vector<std::int64_t> chosen(N(test.cells));
        std::ranges::iota(chosen, 0);
        std::shuffle(chosen.begin(), chosen.end(), random);
        for (std::int64_t i = 0; i < test.n_kv_max; ++i) {
          mask[N((r * test.cells) + chosen[N(i)])] = 0.0f;
        }
      } else {
        for (std::int64_t cell = 0; cell < test.cells - test.rows + r + 1; ++cell) {
          mask[N((r * test.cells) + cell)] = 0.0f;
        }
      }
    }
    auto* tm =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, test.cells, test.rows, 1, 1), Halves(mask));
    auto* sinks = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 64), Normal(394, 64));
    const auto make = [&](ggml_tensor* query) {
      auto* node = ggml_flash_attn_ext(c(), query, kv, kv, tm, 0.04419417306780815f, 0, 0);
      ggml_flash_attn_ext_set_sinks(node, sinks);
      if (test.n_kv_max > 0) {
        ggml_flash_attn_ext_set_n_kv_max(node, test.n_kv_max);
      }
      return Place(node);
    };
    for (const bool wide : {false, true}) {
      auto* from_f32 = make(q.f32);
      auto* from_f16 = make(q.f16);
      ASSERT_TRUE(kg::CheckFlashAttnMma(from_f16).has_value()) << what;
      Launched(kg::FlashAttnMma(launch(), from_f32, wide), what + " F32 Q");
      Launched(kg::FlashAttnMma(launch(), from_f16, wide), what + " F16 Q");
      ExpectSameBytes(Download(from_f16), Download(from_f32),
                      what + (wide ? " (wide)" : " (ordinary)"));
    }
  }
  // F16 Q is taken at D512 only.
  auto* q256 =
      ggml_permute(c(), Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, 256, 24, 64)), 0, 2, 1, 3);
  auto* kv256 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, 256, 512, 2, 1));
  auto* mask256 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, 512, 64, 1, 1));
  auto* d256 = Place(ggml_flash_attn_ext(c(), q256, kv256, kv256, mask256, 0.0625f, 0, 0));
  EXPECT_FALSE(kg::CheckFlashAttnMma(d256).has_value());
}

TEST_F(Dsv4StagesTest, TheDs4HcaCoreReadsF16QueriesAsItRoundsF32Ones) {
  if (!kg::internal::IntegratedBlockScaledDevice(0)) {
    GTEST_SKIP()
        << "the ds4 HCA core runs on the measured profile only (IntegratedBlockScaledDevice)";
  }
  constexpr std::int64_t kRaw = 256;
  constexpr std::int64_t kCompressed = 256;
  for (const auto [first, rows] :
       std::array<std::pair<std::uint32_t, std::uint32_t>, 2>{{{0, 3}, {511, 129}}}) {
    const std::string what = std::format("{} rows at {}", rows, first);
    const auto values = Normal(first + 401, N(rows) * 64 * 512, 0.5f);
    auto* packed32 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 512, 64, rows), values);
    auto* packed16 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, 512, 64, rows), Halves(values));
    auto* kv = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 512, kRaw + kCompressed),
                     Halves(Normal(first + 402, (kRaw + kCompressed) * 512, 0.5f)));
    std::vector<float> window(N(kRaw) * rows, -std::numeric_limits<float>::infinity());
    std::vector<std::int32_t> visible(rows);
    for (std::uint32_t row = 0; row < rows; ++row) {
      const auto position = static_cast<std::int64_t>(first) + row;
      for (auto p = std::max<std::int64_t>(0, position - 127); p <= position; ++p) {
        window[(static_cast<std::size_t>(row) * kRaw) + static_cast<std::size_t>(p % kRaw)] = 0;
      }
      visible[row] = static_cast<std::int32_t>((position + 1) / 128);
    }
    auto* mask = Place(kg::Dsv4SparseMask(
        c(), Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kRaw, rows), Halves(window)), nullptr,
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows), visible), kRaw, kCompressed));
    Launched(kg::RunDsv4SparseMask(launch(), mask), what + " mask");
    auto* sinks = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 64), Normal(403, 64));
    const auto make = [&](ggml_tensor* packed) {
      auto* q = ggml_permute(c(), packed, 0, 2, 1, 3);
      auto* node = Place(ggml_flash_attn_ext(c(), q, kv, kv, mask, 0.04419417306780815F, 0, 0));
      ggml_flash_attn_ext_set_sinks(node, sinks);
      EXPECT_TRUE(ggml_prec_set_acc(node, GGML_PREC_F32));
      ggml_flash_attn_ext_set_n_kv_max(node, 128 + kCompressed);
      kg::SetFlashAttnSparseAny(node);
      kg::MarkDsv4HcaTokentile(node, first);
      return node;
    };
    auto* from_f32 = make(packed32);
    auto* from_f16 = make(packed16);
    ASSERT_TRUE(kg::CheckDsv4HcaTokentile(from_f16).has_value()) << what;
    const auto scratch = kg::PlanDsv4HcaTokentile(launch(), from_f16);
    ASSERT_TRUE(scratch.has_value()) << what << ": " << (scratch ? "" : scratch.error().detail);
    ASSERT_TRUE(kg::PlanDsv4HcaTokentile(launch(), from_f32).has_value()) << what;
    Launched(kg::Dsv4HcaTokentile(launch(), from_f32), what + " F32 Q");
    launch().ResetScratchPeak();
    Launched(kg::Dsv4HcaTokentile(launch(), from_f16), what + " F16 Q");
    EXPECT_LE(launch().scratch_peak().value(), *scratch);
    ExpectSameBytes(Download(from_f16), Download(from_f32), what);
  }
}

TEST_F(Dsv4StagesTest, OutputAsCoalescedRepackGivesTheSameProduct) {
  if (!kg::Dsv4OutASupported(launch())) {
    GTEST_SKIP() << "output-A runs on the measured profile only (Dsv4OutASupported)";
  }
  auto* w = Place(ggml_new_tensor_3d(c(), GGML_TYPE_Q8_0, 4096, 1024, 8),
                  RandomBlocks(GGML_TYPE_Q8_0, 4096, 8192, 411, {0}, 1.0f / 4096));
  auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 512, 64, 4096),
                  Normal(412, N(512LL * 64 * 4096), 0.5f));
  std::vector<std::int32_t> positions(4096);
  std::ranges::iota(positions, 1000);
  auto* pos = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 4096), positions);
  const kg::Dsv4OutAParams params{.base = 10000, .scale = 1, .attention = 1};
  ASSERT_TRUE(kg::Dsv4OutAFits(w, x, pos, params));
  auto* original = Place(kg::Dsv4OutA(c(), w, x, pos, params));
  auto* coalesced = Place(kg::Dsv4OutA(c(), w, x, pos, params));
  Launched(kg::RunDsv4OutA(launch(), original), "output-A");
  Launched(kg::RunDsv4OutA(launch(), coalesced, true), "output-A, coalesced repack");
  const auto full = Download(original);
  ExpectSameBytes(Download(coalesced), full, "output-A");
  // A prompt's last, partial chunk: its rows equal the full chunk's first
  // rows byte for byte, and the core's whole 16-row tiles stay inside the
  // output's rounded rows (the guard after them is untouched).
  for (const std::int64_t rows : {std::int64_t{2947}, std::int64_t{64}, std::int64_t{100}}) {
    const std::string what = std::format("output-A, {} rows", rows);
    auto* xs = ggml_view_3d(c(), x, 512, 64, rows, x->nb[1], x->nb[2], 0);
    auto* ps = ggml_view_1d(c(), pos, rows, 0);
    ASSERT_TRUE(kg::Dsv4OutAFits(w, xs, ps, params)) << what;
    auto* partial = kg::Dsv4OutA(c(), w, xs, ps, params);
    ASSERT_EQ(partial->ne[1], kg::Dsv4OutARows(rows)) << what;
    const std::size_t bytes = ggml_nbytes(partial);
    const std::uint64_t address = Allocate(bytes + 256);
    kg::TensorArena::Bind(partial, address);
    std::array<std::uint8_t, 256> guard{};
    guard.fill(0xA5);
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<std::byte*>(address) + bytes,  // NOLINT
                         guard.data(), guard.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    Launched(kg::RunDsv4OutA(launch(), partial, true), what);
    const auto got = Download(partial);
    const auto n = static_cast<std::size_t>(rows * 8192);
    ASSERT_GE(got.size(), n);
    EXPECT_EQ(std::memcmp(got.data(), full.data(), n * sizeof(float)), 0) << what;
    std::array<std::uint8_t, 256> after{};
    ASSERT_EQ(cudaMemcpy(after.data(), reinterpret_cast<std::byte*>(address) + bytes,  // NOLINT
                         after.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(after, guard) << what;
  }
}

TEST_F(Dsv4StagesTest, OutAGenericShapesAndEncodingsMatchOracle) {
  constexpr std::uint64_t per = 64;
  constexpr std::uint64_t o_rank = 16;
  constexpr std::uint64_t groups = 4;
  constexpr std::uint64_t head_dim = 32;
  constexpr std::uint64_t heads = 8;
  constexpr std::uint32_t dims = 16;
  constexpr std::uint32_t offset = 16;
  constexpr std::uint64_t out_cols = o_rank * groups;

  const std::array types = {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
                            GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL,
                            GGML_TYPE_F16,  GGML_TYPE_BF16, GGML_TYPE_F32};

  for (const auto type : types) {
    const auto w_bytes = QuantizeWeights(type, static_cast<std::int64_t>(per),
                                         static_cast<std::int64_t>(o_rank * groups), 501);
    for (const std::int64_t rows : {std::int64_t{64}, std::int64_t{67}}) {
      for (const bool use_yarn : {false, true}) {
        const std::string what =
            std::format("type {} rows {} yarn {}", ggml_type_name(type), rows, use_yarn);
        const kg::Dsv4OutAParams params{
            .original_context = use_yarn ? 4096 : 0,
            .base = 10000.0f,
            .scale = use_yarn ? 2.0f : 1.0f,
            .extension = use_yarn ? 1.0f : 0.0f,
            .attention = 1.0f,
            .beta_fast = use_yarn ? 32.0f : 0.0f,
            .beta_slow = use_yarn ? 1.0f : 0.0f,
            .dims = dims,
            .offset = offset,
        };

        const auto total_heads =
            static_cast<std::size_t>(head_dim * heads * static_cast<std::uint64_t>(rows));
        const auto heads_f = Normal(502 + static_cast<std::uint64_t>(rows), total_heads, 0.2f);
        std::vector<std::int32_t> positions(static_cast<std::size_t>(rows));
        std::ranges::iota(positions, 100);

        auto* w = Place(ggml_new_tensor_3d(c(), type, per, o_rank, groups), w_bytes);
        auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, head_dim, heads, rows), heads_f);
        auto* pos = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows), positions);

        ASSERT_TRUE(kg::Dsv4OutAFits(w, x, pos, params)) << what;
        auto* node = Place(kg::Dsv4OutA(c(), w, x, pos, params));
        Poison(node, 0xAA);
        Launched(kg::RunDsv4OutA(launch(), node), what);
        const auto got = Download(node);

        // Compute FP64 reference oracle:
        std::array<float, 2> corr{};
        if (params.extension != 0.0f) {
          ggml_rope_yarn_corr_dims(static_cast<int>(params.dims), params.original_context,
                                   params.base, params.beta_fast, params.beta_slow,
                                   /*truncate=*/true, corr.data());
        }
        const double corr0 = corr[0];
        const double corr1 = corr[1];
        const double mscale_ext =
            (params.extension != 0.0f)
                ? params.attention * (1.0 + 0.1 * std::log(1.0 / static_cast<double>(params.scale)))
                : static_cast<double>(params.attention);

        std::vector<float> w_dequant(static_cast<std::size_t>(per * o_rank * groups));
        if (type == GGML_TYPE_F32) {
          std::memcpy(w_dequant.data(), w_bytes.data(), w_bytes.size());
        } else if (type == GGML_TYPE_F16) {
          const auto* src = reinterpret_cast<const ggml_fp16_t*>(w_bytes.data());
          for (std::size_t i = 0; i < w_dequant.size(); ++i) {
            w_dequant[i] = ggml_fp16_to_fp32(src[i]);
          }
        } else if (type == GGML_TYPE_BF16) {
          const auto* src = reinterpret_cast<const ggml_bf16_t*>(w_bytes.data());
          for (std::size_t i = 0; i < w_dequant.size(); ++i) {
            w_dequant[i] = ggml_bf16_to_fp32(src[i]);
          }
        } else {
          const auto* traits = ggml_get_type_traits(type);
          ASSERT_NE(traits, nullptr) << what;
          ASSERT_NE(traits->to_float, nullptr) << what;
          const std::size_t row_size = ggml_row_size(type, static_cast<std::int64_t>(per));
          for (std::size_t r = 0; r < o_rank * groups; ++r) {
            traits->to_float(w_bytes.data() + r * row_size, w_dequant.data() + r * per,
                             static_cast<std::int64_t>(per));
          }
        }

        std::vector<double> rot_heads(total_heads);
        for (std::uint64_t r = 0; r < static_cast<std::uint64_t>(rows); ++r) {
          const auto pos_t = static_cast<double>(positions[r]);
          for (std::uint64_t h = 0; h < heads; ++h) {
            const float* in_h = heads_f.data() + ((r * heads + h) * head_dim);
            double* out_h = rot_heads.data() + ((r * heads + h) * head_dim);
            for (std::uint64_t hd = 0; hd < head_dim; ++hd) {
              if (hd < params.offset) {
                out_h[hd] = static_cast<double>(in_h[hd]);
              } else {
                const std::uint32_t rel = static_cast<std::uint32_t>(hd) - params.offset;
                const std::uint32_t i = rel & ~1u;
                const std::uint32_t pair_base = params.offset + i;
                const auto f0 = static_cast<double>(in_h[pair_base]);
                const auto f1 = static_cast<double>(in_h[pair_base + 1]);
                const double theta_extrap =
                    pos_t * std::pow(static_cast<double>(params.base),
                                     -static_cast<double>(i) / static_cast<double>(params.dims));
                const double theta_interp = static_cast<double>(params.scale) * theta_extrap;
                double theta = theta_interp;
                if (params.extension != 0.0f) {
                  const double y =
                      (static_cast<double>(i / 2) - corr0) / std::max(0.001, corr1 - corr0);
                  const double ramp = (1.0 - std::min(1.0, std::max(0.0, y))) *
                                      static_cast<double>(params.extension);
                  theta = theta_interp * (1.0 - ramp) + theta_extrap * ramp;
                }
                const double c = std::cos(theta) * mscale_ext;
                const double s = -std::sin(theta) * mscale_ext;
                out_h[hd] = (rel & 1u) == 0 ? (c * f0 - s * f1) : (s * f0 + c * f1);
              }
            }
          }
        }

        const auto padded_rows = static_cast<std::uint64_t>(kg::Dsv4OutARows(rows));
        const std::size_t want_size = static_cast<std::size_t>(padded_rows * out_cols);
        ASSERT_EQ(got.size(), want_size) << what;

        const std::uint64_t heads_per_group = per / head_dim;
        for (std::uint64_t r = 0; r < padded_rows; ++r) {
          for (std::uint64_t oc = 0; oc < out_cols; ++oc) {
            const std::size_t idx = static_cast<std::size_t>(r * out_cols + oc);
            if (r >= static_cast<std::uint64_t>(rows)) {
              EXPECT_EQ(got[idx], 0.0f) << what << " at row " << r << " col " << oc;
            } else {
              const std::uint64_t g = oc / o_rank;
              const std::uint64_t col = oc % o_rank;
              const float* w_row = w_dequant.data() + (g * o_rank + col) * per;
              double acc = 0.0;
              for (std::uint64_t k = 0; k < per; ++k) {
                const std::uint64_t sub_h = k / head_dim;
                const std::uint64_t hd = k % head_dim;
                const std::uint64_t h = g * heads_per_group + sub_h;
                const double rot_val = rot_heads[(r * heads + h) * head_dim + hd];
                acc += static_cast<double>(w_row[k]) * rot_val;
              }
              EXPECT_NEAR(got[idx], static_cast<float>(acc), 2e-3f)
                  << what << " at row " << r << " col " << oc;
            }
          }
        }
      }
    }
  }
}

TEST_F(Dsv4StagesTest, DenseQ8PairsShareOneQuantizationExactly) {
  // Q8_0 (the community artifact's Q-A/KV and shared experts), and the
  // original artifact's Q5_K shared up/gate, and Q6_K: the F16 scales'
  // byte offsets in each block.
  struct Typed {
    ggml_type type = GGML_TYPE_COUNT;
    std::initializer_list<std::size_t> scales;
  };
  for (const Typed& typed :
       {Typed{GGML_TYPE_Q8_0, {0}}, Typed{GGML_TYPE_Q5_K, {0, 2}}, Typed{GGML_TYPE_Q6_K, {208}}}) {
    auto* w1 = Place(ggml_new_tensor_2d(c(), typed.type, kWidth, 512),
                     RandomBlocks(typed.type, kWidth, 512, 421, typed.scales, 1.0f / 2048));
    auto* w2 = Place(ggml_new_tensor_2d(c(), typed.type, kWidth, 1024),
                     RandomBlocks(typed.type, kWidth, 1024, 422, typed.scales, 1.0f / 2048));
    for (const std::int64_t rows : {64, 2048}) {
      const std::string what = std::format("{} {} rows", ggml_type_name(typed.type), rows);
      auto* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, rows),
                      Normal(423 + static_cast<std::uint64_t>(rows), N(kWidth * rows)));
      auto* ref1 = Place(ggml_mul_mat(c(), w1, x));
      auto* ref2 = Place(ggml_mul_mat(c(), w2, x));
      Launched(kg::MulMatQ(launch(), ref1), what + " first alone");
      Launched(kg::MulMatQ(launch(), ref2), what + " second alone");
      auto* a = Place(ggml_mul_mat(c(), w1, x));
      auto* b = Place(ggml_mul_mat(c(), w2, x));
      ASSERT_TRUE(kg::MulMatQPairDenseFits(a, b)) << what;
      ASSERT_TRUE(kg::CheckMulMatQPairDense(a, b).has_value()) << what;
      const auto scratch = kg::PlanMulMatQPairDense(launch(), a, b);
      ASSERT_TRUE(scratch.has_value()) << what;
      launch().ResetScratchPeak();
      Launched(kg::MulMatQPairDense(launch(), a, b), what + " pair");
      EXPECT_LE(launch().scratch_peak().value(), *scratch) << what;
      ExpectSameBytes(Download(a), Download(ref1), what + " first");
      ExpectSameBytes(Download(b), Download(ref2), what + " second");
    }
    auto* narrow = ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, 63);
    EXPECT_FALSE(
        kg::MulMatQPairDenseFits(ggml_mul_mat(c(), w1, narrow), ggml_mul_mat(c(), w2, narrow)));
    auto* x = ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, 64);
    auto* y = ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, 64);
    EXPECT_FALSE(kg::MulMatQPairDenseFits(ggml_mul_mat(c(), w1, x), ggml_mul_mat(c(), w2, y)));
    // Two types (two Q8_1 layouts, or one layout's two kernels) never pair.
    auto* other = ggml_new_tensor_2d(
        c(), typed.type == GGML_TYPE_Q5_K ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K, kWidth, 512);
    EXPECT_FALSE(kg::MulMatQPairDenseFits(ggml_mul_mat(c(), other, x), ggml_mul_mat(c(), w2, x)));
    auto* odd = ggml_new_tensor_2d(c(), typed.type, kWidth, 96);
    EXPECT_FALSE(kg::MulMatQPairDenseFits(ggml_mul_mat(c(), odd, x), ggml_mul_mat(c(), w2, x)));
  }
  // Float weights never pair.
  auto* x = ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, 64);
  {
    auto* a = ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, 512);
    auto* b = ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, 1024);
    EXPECT_FALSE(kg::MulMatQPairDenseFits(ggml_mul_mat(c(), a, x), ggml_mul_mat(c(), b, x)));
  }
  // MXFP4 and NVFP4 dense pairs share one activation quantization across all
  // supported activation precisions, refusing mismatched precisions.
  const auto quantized_fp4 = [](ggml_type type, std::int64_t k, std::int64_t rows,
                                std::uint64_t seed) {
    const std::size_t row_bytes = ggml_row_size(type, k);
    constexpr std::int64_t kDistinct = 16;
    const auto vals = Normal(seed, N(k * kDistinct), 0.1f);
    std::vector<std::uint8_t> block(row_bytes * N(kDistinct));
    for (std::int64_t r = 0; r < kDistinct; ++r) {
      ggml_quantize_chunk(type, vals.data() + (r * k), block.data() + (row_bytes * N(r)), 0, 1, k,
                          nullptr);
    }
    std::vector<std::uint8_t> out(row_bytes * N(rows));
    for (std::size_t i = 0; i < out.size(); i += block.size()) {
      std::copy_n(block.begin(), std::min(block.size(), out.size() - i),
                  out.begin() + static_cast<std::ptrdiff_t>(i));
    }
    return out;
  };
  for (const auto& [type, precs] :
       {std::pair{GGML_TYPE_MXFP4,
                  std::vector<ggml_prec>{GGML_PREC_UNDEFINED, GGML_PREC_F8, GGML_PREC_Q4}},
        std::pair{GGML_TYPE_NVFP4, std::vector<ggml_prec>{GGML_PREC_UNDEFINED, GGML_PREC_Q4}}}) {
    auto* w1 =
        Place(ggml_new_tensor_2d(c(), type, kWidth, 512), quantized_fp4(type, kWidth, 512, 424));
    auto* w2 =
        Place(ggml_new_tensor_2d(c(), type, kWidth, 1024), quantized_fp4(type, kWidth, 1024, 425));
    auto* xf =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, 64), Normal(426, N(kWidth * 64)));
    for (const ggml_prec prec : precs) {
      const std::string what =
          std::format("{} prec={} 64 rows", ggml_type_name(type), static_cast<int>(prec));
      auto* ref1 = Place(ggml_mul_mat(c(), w1, xf));
      auto* ref2 = Place(ggml_mul_mat(c(), w2, xf));
      ASSERT_TRUE(ggml_prec_set_src(ref1, prec, 1));
      ASSERT_TRUE(ggml_prec_set_src(ref2, prec, 1));
      Launched(kg::MulMatQ(launch(), ref1), what + " first alone");
      Launched(kg::MulMatQ(launch(), ref2), what + " second alone");
      auto* a = Place(ggml_mul_mat(c(), w1, xf));
      auto* b = Place(ggml_mul_mat(c(), w2, xf));
      ASSERT_TRUE(ggml_prec_set_src(a, prec, 1));
      ASSERT_TRUE(ggml_prec_set_src(b, prec, 1));
      ASSERT_TRUE(kg::MulMatQPairDenseFits(a, b)) << what;
      ASSERT_TRUE(kg::CheckMulMatQPairDense(a, b).has_value()) << what;
      const auto scratch = kg::PlanMulMatQPairDense(launch(), a, b);
      ASSERT_TRUE(scratch.has_value()) << what;
      launch().ResetScratchPeak();
      Launched(kg::MulMatQPairDense(launch(), a, b), what + " pair");
      EXPECT_LE(launch().scratch_peak().value(), *scratch) << what;
      ExpectSameBytes(Download(a), Download(ref1), what + " first");
      ExpectSameBytes(Download(b), Download(ref2), what + " second");
    }
    auto* a = ggml_mul_mat(c(), w1, xf);
    auto* b = ggml_mul_mat(c(), w2, xf);
    ASSERT_TRUE(ggml_prec_set_src(a, GGML_PREC_Q4, 1));
    EXPECT_FALSE(kg::MulMatQPairDenseFits(a, b));
  }
}

TEST_F(Dsv4StagesTest, TheIq2PairWritesItsActivationAndTheDownProductsInputExactly) {
  if (!kg::internal::IntegratedBlockScaledDevice(0)) {
    GTEST_SKIP() << "the IQ2 occupancy-two pair runs on the measured profile only";
  }
  // The measured shape: 256 experts, six routes a token, a full 4,096-token
  // chunk and a prompt's last, partial one; the community GGUF's IQ2_XXS
  // gate/up experts, and UD-Q2_K_XL's IQ2_XS (each a block's F16 d first).
  constexpr std::int64_t kInner = 4096;
  constexpr std::int64_t kMiddle = 2048;
  constexpr std::int64_t kExperts = 256;
  constexpr std::int64_t kUsed = 6;
  // (512 tokens: a partial chunk whose F32 activation is smaller than a full
  // chunk's quantized one, which the quantizing write-back still holds.)
  for (const auto& [kPairType, kTokens] : {std::pair{GGML_TYPE_IQ2_XXS, std::int64_t{4096}},
                                           std::pair{GGML_TYPE_IQ2_XXS, std::int64_t{2947}},
                                           std::pair{GGML_TYPE_IQ2_XXS, std::int64_t{512}},
                                           std::pair{GGML_TYPE_IQ2_XS, std::int64_t{4096}}}) {
    SCOPED_TRACE(std::format("{}, {} tokens", ggml_type_name(kPairType), kTokens));
    const float limit = fam::Dsv4Flash().swiglu_limit;
    auto* gate_w =
        Place(ggml_new_tensor_3d(c(), kPairType, kInner, kMiddle, kExperts),
              RandomBlocks(kPairType, kInner, kMiddle * kExperts, 431, {0}, 1.0f / 1024));
    auto* up_w = Place(ggml_new_tensor_3d(c(), kPairType, kInner, kMiddle, kExperts),
                       RandomBlocks(kPairType, kInner, kMiddle * kExperts, 432, {0}, 1.0f / 1024));
    // Q2_K: the F16 d and dmin follow 16 scale and 64 code bytes.
    auto* down_w =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_Q2_K, kMiddle, kInner, kExperts),
              RandomBlocks(GGML_TYPE_Q2_K, kMiddle, kInner * kExperts, 433, {80, 82}, 1.0f / 2048));
    auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, 1, kTokens),
                    Normal(434, N(kInner * kTokens)));
    std::vector<std::int32_t> ids;
    std::mt19937 random(435);  // NOLINT(bugprone-random-generator-seed): reproducible
    std::vector<std::int32_t> experts(N(kExperts));
    std::ranges::iota(experts, 0);
    for (std::int64_t t = 0; t < kTokens; ++t) {
      // Six distinct experts a token, one of them popular, as real routing is.
      std::shuffle(experts.begin(), experts.end(), random);
      if (t % 3 == 0) {
        std::iter_swap(experts.begin(), std::ranges::find(experts, 7));
      }
      ids.insert(ids.end(), experts.begin(), experts.begin() + kUsed);
    }
    auto* routes = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids);
    auto* gate = Place(ggml_mul_mat_id(c(), gate_w, x, routes));
    auto* up = Place(ggml_mul_mat_id(c(), up_w, x, routes));
    auto* glu = Place(ggml_swiglu_clamp(c(), gate, up, limit));
    auto* down = Place(ggml_mul_mat_id(c(), down_w, glu, routes));
    // Both IQ2_XXS and IQ2_XS now use the occupancy-two J64 pair and support
    // the D2S6 quantizing write-back into Q2_K down.
    const bool occ2 = kPairType == GGML_TYPE_IQ2_XXS;
    EXPECT_EQ(kg::IsMulMatIdQPairIq2Occ2(up, gate), occ2);
    ASSERT_TRUE(kg::IsMulMatIdQPairGluPair(up, gate));
    ASSERT_TRUE(kg::MulMatIdQPairGluFits(up, gate, glu));
    ASSERT_TRUE(kg::MulMatIdQCompactPrequantFits(down, glu));
    ASSERT_TRUE(kg::CheckMulMatIdQPairGlu(up, gate, glu).has_value());
    ASSERT_TRUE(kg::CheckMulMatIdQCompactPrequant(down).has_value());

    // The ordinary compact plan: the pair, the activation, the
    // down product with its own quantization.
    Launched(kg::MulMatIdQPair(launch(), gate, up, true), "compact pair");
    Launched(kg::SwiGluClamp(launch(), glu), "SwiGLU clamp");
    Launched(kg::MulMatIdQCompact(launch(), down), "compact down");
    const auto want_gate = Download(gate);
    const auto want_glu = Download(glu);
    const auto want_down = Download(down);
    ASSERT_TRUE(std::ranges::all_of(want_glu, [](float v) { return std::isfinite(v); }));
    ASSERT_TRUE(std::ranges::any_of(want_down, [](float v) { return v != 0.0f; }));

    const auto pair_scratch = kg::PlanMulMatIdQPair(launch(), up, gate, true);
    ASSERT_TRUE(pair_scratch.has_value());
    Poison(gate);
    Poison(glu);
    launch().ResetScratchPeak();
    Launched(kg::MulMatIdQPairGlu(launch(), up, gate, glu), "activation write-back");
    EXPECT_LE(launch().scratch_peak().value(), *pair_scratch);
    ExpectSameBytes(Download(gate), want_gate, "gate beside the write-back");
    ExpectSameBytes(Download(glu), want_glu, "activation write-back");

    Poison(glu);
    Poison(down);
    launch().ResetScratchPeak();
    const auto down_layout = kg::MulMatQ2kPrequantD2s6Fits(launch(), down)
                                 ? kg::PairGluQ8Layout::kD2S6
                                 : kg::PairGluQ8Layout::kD4;
    Launched(kg::MulMatIdQPairGluQ8(launch(), up, gate, glu, down_layout), "quantizing write-back");
    EXPECT_LE(launch().scratch_peak().value(), *pair_scratch);
    const auto down_scratch = kg::PlanMulMatIdQCompact(launch(), down);
    ASSERT_TRUE(down_scratch.has_value());
    launch().ResetScratchPeak();
    Launched(kg::MulMatIdQCompactPrequant(launch(), down), "prequantized down");
    EXPECT_LE(launch().scratch_peak().value(), *down_scratch);
    ExpectSameBytes(Download(down), want_down, "down over the quantizing write-back");

    // An activation over the pair's operands is refused before any launch.
    auto alias = *glu;
    alias.data = x->data;
    EXPECT_FALSE(kg::CheckMulMatIdQPairGlu(up, gate, &alias).has_value());
    // So is a chunk below the compact expert list's floor.
    auto* fewer =
        ggml_view_3d(c(), x, kInner, 1, kg::kDsv4StagePairMinRows - 1, x->nb[1], x->nb[2], 0);
    auto* fewer_routes =
        ggml_view_2d(c(), routes, kUsed, kg::kDsv4StagePairMinRows - 1, routes->nb[1], 0);
    auto* small_gate = Place(ggml_mul_mat_id(c(), gate_w, fewer, fewer_routes));
    auto* small_up = Place(ggml_mul_mat_id(c(), up_w, fewer, fewer_routes));
    auto* small_glu = Place(ggml_swiglu_clamp(c(), small_gate, small_up, limit));
    EXPECT_FALSE(kg::MulMatIdQPairGluFits(small_up, small_gate, small_glu));
  }
}

TEST_F(Dsv4StagesTest, Iq2CompactRelu2Q8MatchesSeparateRelu2AndCompactDown) {
  if (ComputeCapability() < 800) {
    GTEST_SKIP() << "the IQ2_XXS compact relu2 Q8 kernel requires Ampere or newer";
  }
  // Bolt-74B Puzzle LatentMoE geometry: >256 experts (320), 9 active, latent
  // width 1024, expert hidden 1536, ungated relu2, IQ2_XXS up and down.
  constexpr std::int64_t kInner = 1024;
  constexpr std::int64_t kHidden = 1536;
  constexpr std::int64_t kExperts = 320;
  constexpr std::int64_t kUsed = 9;
  for (const std::int64_t kTokens : {std::int64_t{260}, std::int64_t{512}}) {
    SCOPED_TRACE(std::format("IQ2_XXS relu2 Q8, {} tokens", kTokens));
    auto* up_w =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_IQ2_XXS, kInner, kHidden, kExperts),
              RandomBlocks(GGML_TYPE_IQ2_XXS, kInner, kHidden * kExperts, 441, {0}, 1.0f / 1024));
    auto* down_w =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_IQ2_XXS, kHidden, kInner, kExperts),
              RandomBlocks(GGML_TYPE_IQ2_XXS, kHidden, kInner * kExperts, 442, {0}, 1.0f / 1024));
    auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, 1, kTokens),
                    Normal(443, N(kInner * kTokens)));
    std::vector<std::int32_t> ids;
    std::mt19937 random(444);  // NOLINT(bugprone-random-generator-seed): reproducible
    std::vector<std::int32_t> experts(N(kExperts));
    std::ranges::iota(experts, 0);
    for (std::int64_t t = 0; t < kTokens; ++t) {
      std::shuffle(experts.begin(), experts.end(), random);
      if (t % 3 == 0) {
        std::iter_swap(experts.begin(), std::ranges::find(experts, 11));
      }
      ids.insert(ids.end(), experts.begin(), experts.begin() + kUsed);
    }
    auto* routes = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids);
    auto* up = Place(ggml_mul_mat_id(c(), up_w, x, routes));
    auto* act = Place(kg::Relu2(c(), up));
    auto* down = Place(ggml_mul_mat_id(c(), down_w, act, routes));

    ASSERT_TRUE(kg::IsMulMatIdQCompactRelu2(up));
    ASSERT_TRUE(kg::MulMatIdQCompactRelu2Fits(up, act));
    ASSERT_TRUE(kg::MulMatIdQCompactRelu2Q8Supported(launch(), up));
    ASSERT_TRUE(kg::MulMatIdQCompactPrequantFits(down, act));
    ASSERT_TRUE(kg::CheckMulMatIdQCompactRelu2(up, act).has_value());
    ASSERT_TRUE(kg::CheckMulMatIdQCompactPrequant(down).has_value());

    // Reference unfused path: compact up -> llmp.relu2 -> compact down.
    Launched(kg::MulMatIdQCompact(launch(), up), "compact up");
    Launched(kg::RunRelu2(launch(), act), "relu2");
    Launched(kg::MulMatIdQCompact(launch(), down), "compact down");
    const auto want_down = Download(down);
    ASSERT_TRUE(std::ranges::all_of(want_down, [](float v) { return std::isfinite(v); }));
    ASSERT_TRUE(std::ranges::any_of(want_down, [](float v) { return v != 0.0f; }));

    // Fused path: MulMatIdQCompactRelu2Q8 -> MulMatIdQCompactPrequant.
    const auto up_scratch = kg::PlanMulMatIdQCompactRelu2Q8(launch(), up);
    ASSERT_TRUE(up_scratch.has_value());
    const auto down_scratch = kg::PlanMulMatIdQCompact(launch(), down);
    ASSERT_TRUE(down_scratch.has_value());
    Poison(up);
    Poison(act);
    Poison(down);
    launch().ResetScratchPeak();
    Launched(kg::MulMatIdQCompactRelu2Q8(launch(), up, act), "compact relu2 Q8");
    EXPECT_LE(launch().scratch_peak().value(), *up_scratch);
    launch().ResetScratchPeak();
    Launched(kg::MulMatIdQCompactPrequant(launch(), down), "prequantized D4 down");
    EXPECT_LE(launch().scratch_peak().value(), *down_scratch);
    ExpectSameBytes(Download(down), want_down, "down over the relu2 D4 Q8 write-back");

    // Refusal controls: aliased act, below token floor, and non-D4 down type.
    auto alias = *act;
    alias.data = x->data;
    EXPECT_FALSE(kg::CheckMulMatIdQCompactRelu2(up, &alias).has_value());
    auto* fewer =
        ggml_view_3d(c(), x, kInner, 1, kg::kDsv4StagePairMinRows - 1, x->nb[1], x->nb[2], 0);
    auto* fewer_routes =
        ggml_view_2d(c(), routes, kUsed, kg::kDsv4StagePairMinRows - 1, routes->nb[1], 0);
    auto* small_up = Place(ggml_mul_mat_id(c(), up_w, fewer, fewer_routes));
    auto* small_act = Place(kg::Relu2(c(), small_up));
    EXPECT_FALSE(kg::MulMatIdQCompactRelu2Fits(small_up, small_act));
    auto* q4k_w = ggml_new_tensor_3d(c(), GGML_TYPE_Q4_K, kHidden, kInner, kExperts);
    auto* q4k_down = ggml_mul_mat_id(c(), q4k_w, act, routes);
    EXPECT_FALSE(kg::MulMatIdQCompactPrequantFits(q4k_down, act));
  }
}

TEST_F(Dsv4StagesTest, Mxfp4AndNvfp4ExpertPairAndGluWriteBackMatchSeparateProducts) {
  if (!kg::internal::IntegratedBlockScaledDevice(0)) {
    GTEST_SKIP() << "the MXFP4/NVFP4 expert pair and GluPair run on the measured profile only";
  }
  const auto quantized_fp4 = [](ggml_type type, std::int64_t k, std::int64_t rows,
                                std::uint64_t seed) {
    const std::size_t row_bytes = ggml_row_size(type, k);
    constexpr std::int64_t kDistinct = 16;
    const auto vals = Normal(seed, N(k * kDistinct), 0.1f);
    std::vector<std::uint8_t> block(row_bytes * N(kDistinct));
    for (std::int64_t r = 0; r < kDistinct; ++r) {
      ggml_quantize_chunk(type, vals.data() + (r * k), block.data() + (row_bytes * N(r)), 0, 1, k,
                          nullptr);
    }
    std::vector<std::uint8_t> out(row_bytes * N(rows));
    for (std::size_t i = 0; i < out.size(); i += block.size()) {
      std::copy_n(block.begin(), std::min(block.size(), out.size() - i),
                  out.begin() + static_cast<std::ptrdiff_t>(i));
    }
    return out;
  };
  // GLM-4.7-Flash MXFP4_MOE geometry: K=2048, N=1536, 64 experts, 4 active, SwiGLU.
  constexpr std::int64_t kInner = 2048;
  constexpr std::int64_t kMiddle = 1536;
  constexpr std::int64_t kExperts = 64;
  constexpr std::int64_t kUsed = 4;
  constexpr std::int64_t kTokens = 512;

  std::vector<std::int32_t> ids;
  std::mt19937 random(451);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::vector<std::int32_t> experts(N(kExperts));
  std::ranges::iota(experts, 0);
  for (std::int64_t t = 0; t < kTokens; ++t) {
    std::shuffle(experts.begin(), experts.end(), random);
    if (t % 3 == 0) {
      std::iter_swap(experts.begin(), std::ranges::find(experts, 5));
    }
    ids.insert(ids.end(), experts.begin(), experts.begin() + kUsed);
  }
  auto* routes = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids);
  auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, 1, kTokens),
                  Normal(452, N(kInner * kTokens)));

  // 1. MXFP4 + GGML_PREC_F8: Pair, Compact, PairGlu (SwiGLU), PairGluQ8 + CompactPrequant.
  {
    auto* gate_w = Place(ggml_new_tensor_3d(c(), GGML_TYPE_MXFP4, kInner, kMiddle, kExperts),
                         quantized_fp4(GGML_TYPE_MXFP4, kInner, kMiddle * kExperts, 453));
    auto* up_w = Place(ggml_new_tensor_3d(c(), GGML_TYPE_MXFP4, kInner, kMiddle, kExperts),
                       quantized_fp4(GGML_TYPE_MXFP4, kInner, kMiddle * kExperts, 454));
    auto* down_w = Place(ggml_new_tensor_3d(c(), GGML_TYPE_MXFP4, kMiddle, kInner, kExperts),
                         quantized_fp4(GGML_TYPE_MXFP4, kMiddle, kInner * kExperts, 455));
    auto* gate = Place(ggml_mul_mat_id(c(), gate_w, x, routes));
    auto* up = Place(ggml_mul_mat_id(c(), up_w, x, routes));
    auto* glu = Place(ggml_swiglu_split(c(), gate, up));
    auto* down = Place(ggml_mul_mat_id(c(), down_w, glu, routes));
    ASSERT_TRUE(ggml_prec_set_src(gate, GGML_PREC_F8, 1));
    ASSERT_TRUE(ggml_prec_set_src(up, GGML_PREC_F8, 1));
    ASSERT_TRUE(ggml_prec_set_src(down, GGML_PREC_F8, 1));

    // Separate MulMatIdQ reference.
    Launched(kg::MulMatQ(launch(), gate), "ref gate");
    Launched(kg::MulMatQ(launch(), up), "ref up");
    Launched(kg::SwiGlu(launch(), glu), "ref swiglu");
    Launched(kg::MulMatQ(launch(), down), "ref down");
    const auto want_gate = Download(gate);
    const auto want_up = Download(up);
    const auto want_glu = Download(glu);
    const auto want_down = Download(down);
    ASSERT_TRUE(std::ranges::all_of(want_down, [](float v) { return std::isfinite(v); }));
    ASSERT_TRUE(std::ranges::any_of(want_down, [](float v) { return v != 0.0f; }));

    // Paired gate+up and compact down (using non-compact pair first to check ordinary J).
    Poison(gate);
    Poison(up);
    Poison(down);
    Launched(kg::MulMatIdQPair(launch(), gate, up, false), "mxfp4 pair");
    ExpectSameBytes(Download(gate), want_gate, "mxfp4 pair gate");
    ExpectSameBytes(Download(up), want_up, "mxfp4 pair up");
    Launched(kg::SwiGlu(launch(), glu), "swiglu after pair");
    Launched(kg::MulMatIdQCompact(launch(), down), "mxfp4 compact down");
    ExpectSameBytes(Download(down), want_down, "mxfp4 compact down");

    // GluPair F32 write-back (uses J=64 for both gate and up).
    ASSERT_TRUE(kg::IsMulMatIdQPairGluPair(up, gate));
    ASSERT_TRUE(kg::MulMatIdQPairGluFits(up, gate, glu));
    ASSERT_TRUE(kg::MulMatIdQCompactPrequantFits(down, glu));
    const auto pair_scratch = kg::PlanMulMatIdQPair(launch(), up, gate, true);
    ASSERT_TRUE(pair_scratch.has_value());
    Poison(gate);
    Poison(glu);
    launch().ResetScratchPeak();
    Launched(kg::MulMatIdQPairGlu(launch(), up, gate, glu), "mxfp4 pair glu");
    EXPECT_LE(launch().scratch_peak().value(), *pair_scratch);
    ExpectSameBytes(Download(gate), want_gate, "mxfp4 pair glu gate");
    ExpectSameBytes(Download(glu), want_glu, "mxfp4 pair glu activation");

    // GluPair MXFP8 prequant write-back + CompactPrequant down.
    Poison(glu);
    Poison(down);
    launch().ResetScratchPeak();
    Launched(kg::MulMatIdQPairGluQ8(launch(), up, gate, glu), "mxfp4 pair glu mxfp8");
    EXPECT_LE(launch().scratch_peak().value(), *pair_scratch);
    const auto down_scratch = kg::PlanMulMatIdQCompact(launch(), down);
    ASSERT_TRUE(down_scratch.has_value());
    launch().ResetScratchPeak();
    Launched(kg::MulMatIdQCompactPrequant(launch(), down), "mxfp4 prequant down");
    EXPECT_LE(launch().scratch_peak().value(), *down_scratch);
    ExpectSameBytes(Download(down), want_down, "mxfp4 prequant down");
  }

  // 2. NVFP4 + Q8_1 and Q4: Pair and Compact match separate MulMatQ.
  for (const ggml_prec prec : {GGML_PREC_UNDEFINED, GGML_PREC_Q4}) {
    const std::string what = std::format("nvfp4 prec={}", static_cast<int>(prec));
    auto* gate_w = Place(ggml_new_tensor_3d(c(), GGML_TYPE_NVFP4, 512, 256, 32),
                         quantized_fp4(GGML_TYPE_NVFP4, 512, 256 * 32, 461));
    auto* up_w = Place(ggml_new_tensor_3d(c(), GGML_TYPE_NVFP4, 512, 256, 32),
                       quantized_fp4(GGML_TYPE_NVFP4, 512, 256 * 32, 462));
    auto* x_small =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 512, 1, 128), Normal(463, N(512 * 128)));
    std::vector<std::int32_t> small_ids(128 * 2);
    for (std::size_t i = 0; i < small_ids.size(); ++i) {
      small_ids[i] = static_cast<std::int32_t>((i * 7U) % 32U);
    }
    auto* small_routes = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, 2, 128), small_ids);
    auto* gate = Place(ggml_mul_mat_id(c(), gate_w, x_small, small_routes));
    auto* up = Place(ggml_mul_mat_id(c(), up_w, x_small, small_routes));
    ASSERT_TRUE(ggml_prec_set_src(gate, prec, 1));
    ASSERT_TRUE(ggml_prec_set_src(up, prec, 1));
    Launched(kg::MulMatQ(launch(), gate), what + " ref gate");
    Launched(kg::MulMatQ(launch(), up), what + " ref up");
    const auto want_gate = Download(gate);
    const auto want_up = Download(up);
    Poison(gate);
    Poison(up);
    Launched(kg::MulMatIdQPair(launch(), gate, up, true), what + " pair");
    ExpectSameBytes(Download(gate), want_gate, what + " pair gate");
    ExpectSameBytes(Download(up), want_up, what + " pair up");
    Poison(gate);
    Launched(kg::MulMatIdQCompact(launch(), gate), what + " compact");
    ExpectSameBytes(Download(gate), want_gate, what + " compact gate");
  }
}

TEST_F(Dsv4StagesTest, ExtendedGluPairAndPrequantMatchSeparateProducts) {
  if (!kg::internal::IntegratedBlockScaledDevice(0)) {
    GTEST_SKIP() << "the compact GLU pair kernels run on the measured profile only";
  }
  struct Case {
    ggml_type up_type;
    ggml_type down_type;
    std::int64_t experts;
    std::int64_t used;
    std::int64_t k_in;
    std::int64_t n_mid;
    kg::PairGluQ8Layout layout;
    std::size_t up_scale_a;
    std::size_t up_scale_b;
    std::size_t down_scale_a;
    std::size_t down_scale_b;
  };
  constexpr std::size_t kNoSecond = ~std::size_t{0};
  const std::vector<Case> cases = {
      {GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL, 512, 6, 512, 512, kg::PairGluQ8Layout::kD4, 0, kNoSecond,
       0, kNoSecond},
      {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, 512, 6, 512, 512, kg::PairGluQ8Layout::kD4, 0,
       kNoSecond, 0, kNoSecond},
      {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S, 64, 6, 512, 512, kg::PairGluQ8Layout::kD4, 0, kNoSecond, 0,
       kNoSecond},
      {GGML_TYPE_Q3_K, GGML_TYPE_Q3_K, 64, 6, 512, 512, kg::PairGluQ8Layout::kD4, 108, kNoSecond,
       108, kNoSecond},
      {GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, 64, 6, 512, 512, kg::PairGluQ8Layout::kDS4, 0, 2, 0, 2},
      {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 64, 6, 512, 512, kg::PairGluQ8Layout::kD4, 0, 2, 208,
       kNoSecond},
      // Newly unlocked GGUF types + E=16 + skew-headroom down_proj (J=128):
      // n_mid is a multiple of 512 and chosen so ntj * (n_mid / 128) is a
      // multiple of 48 SMs (non-split reference MMQ for ExpectSameBytes).
      {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 16, 6, 512, 1536, kg::PairGluQ8Layout::kD4, 0, kNoSecond, 0,
       kNoSecond},
      {GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, 16, 6, 512, 1536, kg::PairGluQ8Layout::kD4, 208, kNoSecond,
       208, kNoSecond},
      {GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, 16, 6, 512, 1536, kg::PairGluQ8Layout::kDS4, 0, 2, 0, 2},
      {GGML_TYPE_Q4_K, GGML_TYPE_Q2_K, 16, 6, 512, 1536, kg::PairGluQ8Layout::kD2S6, 0, 2, 80, 82},
      {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS, 32, 4, 512, 512, kg::PairGluQ8Layout::kD4, 0, kNoSecond,
       0, kNoSecond},
      {GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, 32, 4, 512, 512, kg::PairGluQ8Layout::kD4, 0, kNoSecond,
       0, kNoSecond},
      {GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 16, 1, 512, 1536, kg::PairGluQ8Layout::kDS4, 0, kNoSecond, 0,
       kNoSecond},
      {GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, 32, 2, 512, 1536, kg::PairGluQ8Layout::kDS4, 0, 2, 0, 2},
      {GGML_TYPE_Q5_0, GGML_TYPE_Q5_0, 32, 2, 512, 1536, kg::PairGluQ8Layout::kD4, 0, kNoSecond, 0,
       kNoSecond},
      {GGML_TYPE_Q5_1, GGML_TYPE_Q5_1, 32, 2, 512, 1536, kg::PairGluQ8Layout::kDS4, 0, 2, 0, 2},
  };
  constexpr std::int64_t kTokens = kg::kDsv4StagePairMinRows;
  auto make_blocks = [](ggml_type type, std::int64_t k, std::int64_t rows, std::uint64_t seed,
                        std::size_t sa, std::size_t sb, float scale) {
    return sb == kNoSecond ? RandomBlocks(type, k, rows, seed, {sa}, scale)
                           : RandomBlocks(type, k, rows, seed, {sa, sb}, scale);
  };
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& tc = cases[ci];
    const auto seed = static_cast<std::uint32_t>(700 + (ci * 10));
    auto* gate_w = Place(ggml_new_tensor_3d(c(), tc.up_type, tc.k_in, tc.n_mid, tc.experts),
                         make_blocks(tc.up_type, tc.k_in, tc.n_mid * tc.experts, seed,
                                     tc.up_scale_a, tc.up_scale_b, 1.0f / 1024));
    auto* up_w = Place(ggml_new_tensor_3d(c(), tc.up_type, tc.k_in, tc.n_mid, tc.experts),
                       make_blocks(tc.up_type, tc.k_in, tc.n_mid * tc.experts, seed + 1,
                                   tc.up_scale_a, tc.up_scale_b, 1.0f / 1024));
    auto* down_w = Place(ggml_new_tensor_3d(c(), tc.down_type, tc.n_mid, tc.k_in, tc.experts),
                         make_blocks(tc.down_type, tc.n_mid, tc.k_in * tc.experts, seed + 2,
                                     tc.down_scale_a, tc.down_scale_b, 1.0f / 2048));
    auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.k_in, 1, kTokens),
                    Normal(seed + 3, N(tc.k_in * kTokens)));
    std::vector<std::int32_t> ids;
    std::mt19937 random(seed + 4);  // NOLINT(bugprone-random-generator-seed): reproducible
    std::vector<std::int32_t> experts(N(tc.experts));
    std::ranges::iota(experts, 0);
    for (std::int64_t t = 0; t < kTokens; ++t) {
      std::shuffle(experts.begin(), experts.end(), random);
      ids.insert(ids.end(), experts.begin(), experts.begin() + tc.used);
    }
    auto* routes = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, tc.used, kTokens), ids);
    auto* gate = Place(ggml_mul_mat_id(c(), gate_w, x, routes));
    auto* up = Place(ggml_mul_mat_id(c(), up_w, x, routes));
    auto* glu = Place(ggml_swiglu_split(c(), gate, up));
    auto* down = Place(ggml_mul_mat_id(c(), down_w, glu, routes));

    ASSERT_TRUE(kg::IsMulMatIdQPairGluPair(up, gate)) << ci;
    ASSERT_TRUE(kg::MulMatIdQPairGluFits(up, gate, glu)) << ci;
    ASSERT_TRUE(kg::MulMatIdQCompactPrequantFits(down, glu)) << ci;

    Launched(kg::MulMatIdQPair(launch(), gate, up, true), "ref pair");
    Launched(kg::SwiGlu(launch(), glu), "ref swiglu");
    Launched(kg::MulMatIdQCompact(launch(), down), "ref compact down");
    const auto want_gate = Download(gate);
    const auto want_glu = Download(glu);
    const auto want_down = Download(down);
    ASSERT_TRUE(std::ranges::all_of(want_glu, [](float v) { return std::isfinite(v); })) << ci;
    ASSERT_TRUE(std::ranges::any_of(want_down, [](float v) { return v != 0.0f; })) << ci;

    Poison(gate);
    Poison(glu);
    Launched(kg::MulMatIdQPairGlu(launch(), up, gate, glu), "fused pair glu");
    // On GB10, the 12 INT8 MMA types (Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K,
    // Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, IQ4_XS) run a single-launch fused
    // gate+up+SwiGLU(+Q8_1_MMQ) kernel that deliberately skips writing the dead
    // intermediate `gate` buffer and uses INT8 MMA K-reduction order. Other
    // types run the two-launch GGML MMQ path (gate written first, then fused
    // up+SwiGLU).
    const bool single_launch_int8_mma =
        tc.up_type == GGML_TYPE_Q4_0 || tc.up_type == GGML_TYPE_Q4_1 ||
        tc.up_type == GGML_TYPE_Q5_0 || tc.up_type == GGML_TYPE_Q5_1 ||
        tc.up_type == GGML_TYPE_Q2_K || tc.up_type == GGML_TYPE_Q3_K ||
        tc.up_type == GGML_TYPE_Q4_K || tc.up_type == GGML_TYPE_Q5_K ||
        tc.up_type == GGML_TYPE_Q6_K || tc.up_type == GGML_TYPE_Q8_0 ||
        tc.up_type == GGML_TYPE_IQ4_NL || tc.up_type == GGML_TYPE_IQ4_XS;
    if (!single_launch_int8_mma) {
      ExpectSameBytes(Download(gate), want_gate, "fused gate");
      ExpectSameBytes(Download(glu), want_glu, "fused swiglu");
    } else {
      ExpectNmse(Download(glu), want_glu, 1e-6, "fused swiglu");
    }

    Poison(glu);
    Poison(down);
    Launched(kg::MulMatIdQPairGluQ8(launch(), up, gate, glu, tc.layout), "fused pair glu q8");
    Launched(kg::MulMatIdQCompactPrequant(launch(), down), "prequantized down");
    if (single_launch_int8_mma) {
      ExpectNmse(Download(down), want_down, 1e-4, "prequantized down");
    } else {
      ExpectSameBytes(Download(down), want_down, "prequantized down bytes");
    }
  }
}

TEST_F(Dsv4StagesTest, TheRegistryDeclaresAndBindsTheStageImplementations) {
  const std::vector<llmp::execution::Implementation> declared = kg::Implementations();
  const auto registry = Checked(llmp::execution::Registry::Create(declared));

  const std::array<std::tuple<std::string_view, llmp::ir::OpKey, std::size_t>, 12> expected = {{
      {kg::kDsv4F16CopyName, llmp::ir::Primitive(llmp::ir::Op::kConvert), 1},
      {kg::kDsv4HcNormF16Name, llmp::ir::Primitive(llmp::ir::Op::kRmsNorm), 1},
      {kg::kDsv4HcPostNormF16Name, llmp::ir::Fused(llmp::ir::FusedKind::kHcNormPost), 2},
      {kg::kDsv4HcPostExpertsNormF16Name, llmp::ir::Primitive(llmp::ir::Op::kHcPost), 4},
      {kg::kDsv4OutAFastPackName, llmp::ir::Fused(llmp::ir::FusedKind::kInverseRopeGroupedMatMul),
       1},
      {kg::kMulMatQPairDense, llmp::ir::Primitive(llmp::ir::Op::kMatMul), 2},
      {kg::kMulMatIdQPairGlu, llmp::ir::Primitive(llmp::ir::Op::kMatMulId), 3},
      {kg::kMulMatIdQPairGluQ8, llmp::ir::Primitive(llmp::ir::Op::kMatMulId), 3},
      {kg::kMulMatIdQPairGluQ8D4, llmp::ir::Primitive(llmp::ir::Op::kMatMulId), 3},
      {kg::kMulMatIdQPairGluQ8Ds4, llmp::ir::Primitive(llmp::ir::Op::kMatMulId), 3},
      {kg::kMulMatIdQCompactRelu2Q8, llmp::ir::Primitive(llmp::ir::Op::kMatMulId), 2},
      {kg::kMulMatIdQCompactPrequant, llmp::ir::Primitive(llmp::ir::Op::kMatMulId), 1},
  }};
  for (const auto& [name, operation, arity] : expected) {
    const std::size_t index = registry.Find(name).value_or(registry.size());
    ASSERT_LT(index, registry.size()) << name;
    EXPECT_EQ(registry.at(index).operation, operation) << name;
    const auto kernel = kg::Kernel::Bind(registry.at(index));
    ASSERT_TRUE(kernel.has_value()) << name;
    EXPECT_EQ(kernel->arity(), arity) << name;
  }
}

}  // namespace
