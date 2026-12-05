// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The GGML operations DeepSeek V4 Flash (GGUF) and Qwen3.8 Flash add
// (kernels/ggml/ops_ext.h) under llmpalooza's launch context on a GB10 (label
// `gpu`), at small cases of the models' shapes:
// - each result against an FP64 reference on the host, judged by the
//   normalized mean squared error, NMSE = sum((got - want)^2) / sum(want^2),
//   within upstream's own bounds for the operation (test-backend-ops.cpp at
//   llama.cpp b29c606e2: 1e-7 by default, 5e-4 for quantized products and
//   flash attention, 2e-2 for MXFP4 products whose activations the GB10
//   quantizes to FP4 on the lossy opt-in (D-130), 1e-6 for the lightning
//   indexer), where upstream judges
//   against GGML's CPU backend; copies, gathers, fills and index results
//   exactly;
// - quantized weights are quantized on the host by GGML's own quantizers
//   and dequantized for the reference by GGML's own to_float;
// - each implementation takes only what upstream's routing would give it on
//   the device, and draws no more scratch than its plan says (the pool
//   enforces the bound);
// - the over-read probe: with operands in device VMM flush against unmapped
//   granules and the workspace sized to the plan, the scratch-drawing and
//   the most intricate operations complete and write what they write in
//   cudaMalloc memory;
// - the registry declares and binds every new implementation (D-053).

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
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "components/graph_io.h"
#include "execution/registry.h"
#include "expected_error.h"
#include "ggml-impl.h"  // ggml_rope_yarn_corr_dims
#include "ggml.h"
#include "ir/builder.h"
#include "kernels/ggml/attention_f32.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/fa2_prefill.h"
#include "kernels/ggml/fattn_mma.h"
#include "kernels/ggml/fattn_owner.h"
#include "kernels/ggml/fattn_owner_common.h"
#include "kernels/ggml/float_route.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/moe_cutlass.h"
#include "kernels/ggml/moe_layout.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/nvfp4_grouped_mma.cuh"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/set_rows_group.h"
#include "kernels/ggml/shared_q8.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/vecq.h"
#include "model/host_mask.h"
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/cuda/cuda_device_memory.h"
#include "providers/device_execution.h"
#include "providers/device_memory.h"
#include "providers/device_runtime.h"

namespace {

using llmp::base::Bytes;
using llmp::kernels::ggml::KernelError;
using llmp::kernels::ggml::KernelFailure;
using llmp::kernels::ggml::LaunchContext;
using llmp::kernels::ggml::QuantMulMatPath;
using llmp::kernels::ggml::TensorArena;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
using llmp::test_support::FailedCode;
namespace kg = llmp::kernels::ggml;
namespace pl = llmp::planner;
namespace co = llmp::components;
namespace kn = llmp::kernels;
namespace ir = llmp::ir;
namespace format = llmp::format;
using format::Encoding;

// Upstream's bounds (test-backend-ops.cpp).
constexpr double kDefaultNmse = 1e-7;
constexpr double kMulMatNmse = 5e-4;
constexpr double kFp4ActivationNmse = 2e-2;
// MXFP8 activations (E4M3 values, one E8M0 scale per 32; G6a, patch 0015):
// round-to-nearest E4M3 keeps 3 mantissa bits, so each scaled activation's
// relative error is at most 2^-4 and a product's error energy at most 2^-8
// of its signal (the weights are exact in both arms): 3.90625e-3, the
// format's bound, not a measured spread. The scale choice (amax / 448
// rounded up to a power of two) keeps every value in range, so only
// subnormal codes (below 2^-6 of the scale) round coarser, absolutely by at
// most 2^-10 of the scale.
constexpr double kMxfp8ActivationNmse = 3.90625e-3;
constexpr double kFlashAttnNmse = 5e-4;
constexpr double kIndexerNmse = 1e-6;

constexpr std::uint64_t kWorkspace = 256ULL << 20;

std::vector<float> Normal(std::uint64_t seed, std::size_t count, float sigma = 1.0f,
                          float mean = 0.0f) {
  std::mt19937_64 random(seed);
  std::normal_distribution<float> normal(mean, sigma);
  std::vector<float> values(count);
  for (float& v : values) {
    v = normal(random);
  }
  return values;
}

std::vector<float> Uniform(std::uint64_t seed, std::size_t count, float low, float high) {
  std::mt19937_64 random(seed);
  std::uniform_real_distribution<float> uniform(low, high);
  std::vector<float> values(count);
  for (float& v : values) {
    v = uniform(random);
  }
  return values;
}

std::vector<ggml_fp16_t> Halves(const std::vector<float>& values) {
  std::vector<ggml_fp16_t> halves(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    halves[i] = ggml_fp32_to_fp16(values[i]);
  }
  return halves;
}

std::vector<float> Widen(const std::vector<ggml_fp16_t>& halves) {
  std::vector<float> values(halves.size());
  for (std::size_t i = 0; i < halves.size(); ++i) {
    values[i] = ggml_fp16_to_fp32(halves[i]);
  }
  return values;
}

double Nmse(const std::vector<float>& got, const std::vector<double>& want) {
  EXPECT_EQ(got.size(), want.size());
  double error = 0.0;
  double norm = 0.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    const double d = static_cast<double>(got[i]) - want[i];
    error += d * d;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? error / norm : error;
}

void ExpectNmse(const std::vector<float>& got, const std::vector<double>& want, double bound,
                const std::string& what) {
  const double nmse = Nmse(got, want);
  EXPECT_LE(nmse, bound) << what;
  EXPECT_TRUE(std::ranges::all_of(got, [](float v) { return std::isfinite(v); })) << what;
  std::cout << what << ": NMSE " << nmse << " (bound " << bound << ")\n";
}

void Launched(const std::expected<void, KernelFailure>& result, const std::string& what) {
  EXPECT_TRUE(result.has_value()) << what << ": " << (result ? "" : result.error().detail);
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

class GgmlExtOpsTest : public ::testing::Test {
 protected:
  void RunCommonOwnerAttention(bool extreme_caps);
  void RunRuntimeOwnerAttention();
  void RunBoundedOwnerAttention();
  void RunMultiCarrierCohortAttention();
  void RunScaledOwnerAttention(std::uint64_t d, std::uint64_t heads, std::uint64_t kv,
                               std::span<const std::uint64_t> widths, float scale,
                               std::string_view implementation);
  void RunScheduleProductsCrossFamilyScreen();
  void SmallOwnerControl(std::uint32_t cap, std::uint32_t small_owners = 0);
  void BoundedOwnerControl(std::uint32_t cap);
  void MultirowOwnerControl(std::span<const std::pair<std::int64_t, std::int64_t>> shapes);
  void SlidingMaskControl(std::uint32_t window, std::uint32_t global_cells,
                          std::uint32_t local_cells, std::int32_t context,
                          std::span<const std::pair<std::uint32_t, std::uint32_t>> cases);
  void UnequalOwnerPaddingControl(std::int64_t heads, std::int64_t d, float q_scale, float k_scale,
                                  std::uint32_t softcap, const char* label, const char* tag);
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
    for (void* pointer : device_) {
      EXPECT_EQ(cudaFree(pointer), cudaSuccess);
    }
  }

  void Finish() {
    const auto fence = execution_->Record(stream_).value();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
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
    device_.push_back(pointer);
    return reinterpret_cast<std::uintptr_t>(pointer);
  }

  ggml_context* c() const { return arena_->context(); }
  LaunchContext& launch() { return *launch_; }

  // Binds `tensor` to new device memory holding `data` if given (bytes).
  template <typename T = float>
  ggml_tensor* Place(ggml_tensor* tensor, const std::vector<T>& data = {}) {
    const std::size_t size = ggml_nbytes(tensor);
    const std::uint64_t address =
        Allocate(size + (ggml_is_quantized(tensor->type) ? ggml_row_size(tensor->type, 512) : 0));
    TensorArena::Bind(tensor, address);
    if (ggml_is_quantized(tensor->type)) {
      EXPECT_EQ(
          cudaMemset(reinterpret_cast<void*>(address + size), 0, ggml_row_size(tensor->type, 512)),
          cudaSuccess);
      if (data.empty()) {
        EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
      }
    }
    if (!data.empty()) {
      EXPECT_EQ(data.size() * sizeof(T), size);
      EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(address), data.data(), size,  // NOLINT
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      // A copy from pageable memory may return before its DMA lands, and
      // the provider's stream does not wait for the legacy stream
      // (CU_STREAM_NON_BLOCKING): wait for it before any launch reads it.
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    return tensor;
  }

  template <typename T = float>
  std::vector<T> Download(const ggml_tensor* tensor) {
    Finish();
    std::vector<T> values(ggml_nbytes(tensor) / sizeof(T));
    EXPECT_EQ(cudaMemcpy(values.data(), tensor->data, ggml_nbytes(tensor), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return values;
  }

  // GGML_CUDA_CC_ADA_LOVELACE: the vector D256 attention is selected from here.
  static constexpr int kAdaLovelace = 890;

  static int ComputeCapability() {
    int major = 0;
    int minor = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
    EXPECT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
    return (100 * major) + (10 * minor);
  }

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_;
  std::vector<void*> device_;
  std::unique_ptr<LaunchContext> launch_;
  std::unique_ptr<TensorArena> arena_;
};

// Gemma 2's and Gemma 3's host masks in closed form (the M3 chunk inputs'
// reference, retired with their runners): per owner after `past` positions
// of `rows` rows, the cells read (the positions up to the next 256, within
// the cache's cells) and the F16 mask of each row, a global cache's cells
// up to the row's position, a ring's cells holding, after the segment, a
// position within the window of the row's.
struct RefOwner {
  std::uint32_t past = 0, rows = 0, global_n_kv = 0, local_n_kv = 0;
  std::vector<std::uint16_t> global_mask, local_mask;
};
struct RefChunk {
  std::vector<std::int32_t> positions;
  std::vector<RefOwner> owners;
};
RefChunk ReferenceChunk(std::uint32_t window, std::uint32_t global_cells, std::uint32_t local_cells,
                        std::span<const std::array<std::uint32_t, 2>> owners) {
  constexpr std::uint16_t kNegInf = 0xFC00;
  const auto read = [](std::uint32_t end, std::uint32_t cells) {
    return std::min<std::uint32_t>(cells, (end + 255) / 256 * 256);
  };
  RefChunk out;
  for (const auto& [past, rows] : owners) {
    RefOwner o;
    o.past = past;
    o.rows = rows;
    const std::uint32_t end = past + rows;
    o.global_n_kv = read(end, global_cells);
    o.local_n_kv = read(end, local_cells);
    o.global_mask.assign(std::size_t{rows} * o.global_n_kv, kNegInf);
    o.local_mask.assign(std::size_t{rows} * o.local_n_kv, kNegInf);
    for (std::uint32_t i = 0; i < rows; ++i) {
      const std::uint64_t pos = past + i;
      out.positions.push_back(static_cast<std::int32_t>(pos));
      for (std::uint64_t cell = 0; cell < o.global_n_kv; ++cell) {
        if (cell <= pos) o.global_mask[(i * o.global_n_kv) + cell] = 0;
      }
      for (std::uint64_t cell = 0; cell < o.local_n_kv; ++cell) {
        if (cell >= end) continue;
        const std::uint64_t held = cell + (((end - 1 - cell) / local_cells) * local_cells);
        if (held <= pos && pos - held < window) o.local_mask[(i * o.local_n_kv) + cell] = 0;
      }
    }
    out.owners.push_back(std::move(o));
  }
  return out;
}

TEST_F(GgmlExtOpsTest, FloatAddHalfReadsTwoByteStridedAndBroadcastOperands) {
  constexpr std::int64_t width = 32, rows = 3;
  std::vector<float> values(static_cast<std::size_t>(width * rows));
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i) * 0.03125f;
  auto* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), values);
  for (const auto& [half_rows, stride] : std::array<std::pair<std::int64_t, std::int64_t>, 3>{
           {{1, width + 1}, {rows, width + 1}, {rows, width}}}) {
    std::vector<ggml_fp16_t> halves(static_cast<std::size_t>((width + 1) * half_rows));
    for (std::size_t i = 0; i < halves.size(); ++i)
      halves[i] = ggml_fp32_to_fp16(static_cast<float>(static_cast<int>(i % 31) - 15) * 0.125f);
    auto* parent = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, width + 1, half_rows), halves);
    auto* half =
        ggml_view_2d(c(), parent, width, half_rows, static_cast<std::size_t>(stride) * 2, 2);
    auto* sum = Place(ggml_add(c(), x, half));
    ASSERT_TRUE(llmp::kernels::ggml::CheckBinary(sum, GGML_OP_ADD));
    Launched(llmp::kernels::ggml::Add(launch(), sum), "F32 plus strided/broadcast F16");
    const auto got = Download(sum);
    for (std::int64_t row = 0; row < rows; ++row)
      for (std::int64_t col = 0; col < width; ++col) {
        const auto at = static_cast<std::size_t>(row * width + col);
        const auto source = static_cast<std::size_t>((row % half_rows) * stride + col + 1);
        EXPECT_FLOAT_EQ(got[at], values[at] + ggml_fp16_to_fp32(halves[source]));
      }
    EXPECT_EQ(Download<ggml_fp16_t>(parent), halves);
  }
  EXPECT_EQ(Download(x), values);
}

TEST_F(GgmlExtOpsTest, SelectCopiesPayloadBitsAndCapturedPredicatesWithoutArithmetic) {
  for (const auto type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_I64}) {
    const auto unit = ggml_type_size(type);
    const std::array<std::uint64_t, 8> bits{0x7d01,     0x8000,
                                            0x7f800001, 0xff800000,
                                            0x7fc12345, 0xffffffffffffffffULL,
                                            0,          0x8000000000000000ULL};
    std::vector<std::uint8_t> bytes(8 * unit), expected(8 * unit, 0xa5);
    for (std::size_t i = 0; i < bits.size(); ++i)
      std::memcpy(bytes.data() + i * unit, &bits[i], unit);
    auto* predicate =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, 1, 2), std::vector<std::int32_t>{-7, 0});
    auto* yes = Place(ggml_new_tensor_2d(c(), type, 4, 2), bytes);
    auto* no = Place(ggml_new_tensor_1d(c(), type, 1), std::vector<std::uint8_t>(unit, 0xa5));
    auto* out = Place(kg::Select(c(), predicate, yes, no));
    std::copy_n(bytes.begin(), 4 * unit, expected.begin());
    ASSERT_TRUE(kg::RunSelect(launch(), out));
    EXPECT_EQ(Download<std::uint8_t>(out), expected);
    auto captured = launch().Capture([&](auto& context) { return kg::RunSelect(context, out); });
    ASSERT_TRUE(captured);
    const std::array<std::int32_t, 2> changed{0, 11};
    ASSERT_EQ(cudaMemcpy(predicate->data, changed.data(), sizeof(changed), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    expected.assign(8 * unit, 0xa5);
    std::copy(bytes.begin() + static_cast<std::ptrdiff_t>(4 * unit), bytes.end(),
              expected.begin() + static_cast<std::ptrdiff_t>(4 * unit));
    ASSERT_TRUE(launch().Launch(*captured));
    EXPECT_EQ(Download<std::uint8_t>(out), expected);
    const auto saved = predicate->type;
    predicate->type = GGML_TYPE_F32;
    EXPECT_FALSE(kg::CheckSelect(out));
    predicate->type = saved;
    EXPECT_FALSE(launch().faulted());
  }
}

// Both owners' global and sliding masks of one chunk, at each (past, rows)
// case: every host byte, eagerly and replayed, the padding and guards
// untouched, a replay after one owner advances, and a refused input type.
void GgmlExtOpsTest::SlidingMaskControl(
    std::uint32_t window, std::uint32_t global_cells, std::uint32_t local_cells,
    std::int32_t context, std::span<const std::pair<std::uint32_t, std::uint32_t>> cases) {
  const auto submission = execution_->Submission(stream_);
  ASSERT_TRUE(submission);
  const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
  for (const auto [past, rows] : cases) {
    std::array<std::array<std::uint32_t, 2>, 2> segments{{{past, rows}, {past + rows, rows}}};
    const auto host = ReferenceChunk(window, global_cells, local_cells, segments);
    auto* positions = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 2 * rows), host.positions);
    for (std::uint32_t segment = 0; segment < 2; ++segment) {
      for (const bool local : {false, true}) {
        const auto& input = host.owners[segment];
        const auto cells = local ? input.local_n_kv : input.global_n_kv;
        auto* mask =
            kg::CausalMask(c(), positions, cells, static_cast<std::int32_t>(segment * rows),
                           static_cast<std::int32_t>(rows),
                           static_cast<std::int32_t>(local ? local_cells : global_cells),
                           local ? static_cast<std::int32_t>(window) : 0, context);
        const auto address = Allocate(ggml_nbytes(mask) + 512);
        kg::TensorArena::Bind(mask, address + 256);
        const auto expected = [&](const auto& fresh) {
          const auto& in = fresh.owners[segment];
          const auto& logical = local ? in.local_mask : in.global_mask;
          std::vector<std::uint16_t> padded(ggml_nbytes(mask) / 2, 0xFC00);
          std::ranges::copy(logical, padded.begin());
          return padded;
        };
        const auto poison = [&] {
          EXPECT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), 0xa5, ggml_nbytes(mask) + 512,
                                    stream),
                    cudaSuccess);
        };
        const auto guards = [&] {
          std::array<std::uint8_t, 256> before{}, after{};
          Finish();
          EXPECT_EQ(cudaMemcpy(before.data(), reinterpret_cast<void*>(address), 256,
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          EXPECT_EQ(
              cudaMemcpy(after.data(), reinterpret_cast<void*>(address + 256 + ggml_nbytes(mask)),
                         256, cudaMemcpyDeviceToHost),
              cudaSuccess);
          EXPECT_TRUE(std::ranges::all_of(before, [](auto x) { return x == 0xa5; }));
          EXPECT_EQ(before, after);
        };
        poison();
        ASSERT_TRUE(kg::RunCausalMask(launch(), mask));
        const auto eager = Download<std::uint16_t>(mask);
        EXPECT_EQ(eager, expected(host));
        auto captured =
            launch().Capture([&](auto& context) { return kg::RunCausalMask(context, mask); });
        ASSERT_TRUE(captured);
        poison();
        ASSERT_TRUE(launch().Launch(*captured));
        EXPECT_EQ(Download<std::uint16_t>(mask), eager);
        guards();
        // Advance only this owner, leaving the peer's offset/positions untouched.
        const std::int32_t delta = (segments[segment][0] + rows) % 256 == 0 ? -1 : 1;
        segments[segment][0] =
            static_cast<std::uint32_t>(static_cast<std::int64_t>(segments[segment][0]) + delta);
        const auto fresh = ReferenceChunk(window, global_cells, local_cells, segments);
        ASSERT_EQ(fresh.owners[segment].global_n_kv, input.global_n_kv);
        ASSERT_EQ(fresh.owners[segment].local_n_kv, input.local_n_kv);
        ASSERT_EQ(cudaMemcpyAsync(positions->data, fresh.positions.data(), ggml_nbytes(positions),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        poison();
        ASSERT_TRUE(launch().Launch(*captured));
        const auto replay = Download<std::uint16_t>(mask);
        EXPECT_EQ(replay, expected(fresh));
        poison();
        ASSERT_TRUE(kg::RunCausalMask(launch(), mask));
        EXPECT_EQ(Download<std::uint16_t>(mask), replay);
        EXPECT_EQ(Download<std::int32_t>(positions), fresh.positions);
        guards();
        segments[segment][0] =
            static_cast<std::uint32_t>(static_cast<std::int64_t>(segments[segment][0]) - delta);
        ASSERT_EQ(cudaMemcpyAsync(positions->data, host.positions.data(), ggml_nbytes(positions),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        const auto saved = positions->type;
        positions->type = GGML_TYPE_F32;
        EXPECT_FALSE(kg::RunCausalMask(launch(), mask));
        positions->type = saved;
        EXPECT_FALSE(launch().faulted());
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, Gemma3DeviceMasksMatchEveryHostByteAcrossWrapAndTrainedMaximum) {
  // Gemma 3 4B's sliding window, and its ring: pad(1024 + 128, 256).
  constexpr std::array kCases{std::pair{1279U, 1U}, std::pair{1152U, 128U},
                              std::pair{130816U, 128U}};
  SlidingMaskControl(1024, 131072, 1280, 131072, kCases);
}

TEST_F(GgmlExtOpsTest, Gemma2DeviceMasksMatchEveryHostByteAcrossWrapAndEightKBoundary) {
  // Gemma 2 2B's sliding window, and its ring: pad(4096 + 128, 256).
  constexpr std::array kCases{std::pair{4351U, 1U}, std::pair{4224U, 128U}, std::pair{7936U, 128U}};
  SlidingMaskControl(4096, 8192, 4352, 8192, kCases);
}

// A frozen read (a drafter's rows over its target's cache, which they never
// store): each row sees the positions before its segment's first, causal
// and within its window, of a global cache (a cell a position) and a ring
// (the latest position a cell held before the segment), whatever the rows'
// own positions.
TEST_F(GgmlExtOpsTest, FrozenMasksSeeOnlyThePositionsBeforeTheSegment) {
  constexpr std::int32_t cells = 512, rows = 2, first = 1, limit = 8192;
  for (const std::int32_t window : {0, 128}) {
    for (const std::int32_t start : {0, 1, 300, 511, 512, 700, 1500}) {
      SCOPED_TRACE(std::format("window={} start={}", window, start));
      const std::int32_t capacity = window == 0 ? limit : cells;
      std::vector<std::int32_t> positions{5, start, start + 1, 9};
      auto* input =
          Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, static_cast<std::int64_t>(positions.size())),
                positions);
      auto* mask =
          kg::CausalRingMask(c(), input, cells, first, rows, capacity, window, limit,
                             kg::CausalMaskRows::kPad32, GGML_TYPE_F16, kg::MaskPolicy::kFrozen);
      TensorArena::Bind(mask, Allocate(ggml_nbytes(mask)));
      ASSERT_TRUE(kg::RunCausalMask(launch(), mask));
      std::vector<std::uint16_t> expected(static_cast<std::size_t>(mask->ne[0] * mask->ne[1]),
                                          0xfc00);
      for (std::int32_t row = 0; row < rows; ++row) {
        const std::int32_t position = start + row;
        for (std::int32_t cell = 0; cell < cells && cell < start; ++cell) {
          const std::int32_t held = cell + (((start - 1 - cell) / capacity) * capacity);
          if (window == 0 || position - held < window) {
            expected[static_cast<std::size_t>((row * cells) + cell)] = 0;
          }
        }
      }
      EXPECT_EQ(Download<std::uint16_t>(mask), expected);
    }
  }
}

TEST_F(GgmlExtOpsTest, SharedCausalMasksMatchF16AndF32AndRefreshCapturedPositions) {
  const auto stream = reinterpret_cast<cudaStream_t>(execution_->Submission(stream_)->handle);
  constexpr std::int32_t cells = 512, rows = 3, first = 3, limit = 2048;
  for (const auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
    for (const auto layout : {kg::CausalMaskRows::kExact, kg::CausalMaskRows::kPad32}) {
      for (const std::int32_t window : {0, 128}) {
        SCOPED_TRACE(std::format("type={} layout={} window={}", static_cast<int>(type),
                                 static_cast<int>(layout), window));
        std::vector<std::int32_t> positions(12, 17);
        positions[first] = 0;
        positions[first + 1] = 511;
        positions[first + 2] = 1023;
        auto* input = Place(
            ggml_new_tensor_1d(c(), GGML_TYPE_I32, static_cast<std::int64_t>(positions.size())),
            positions);
        auto* mask =
            kg::CausalRingMask(c(), input, cells, first, rows, cells, window, limit, layout, type);
        const auto bytes = ggml_nbytes(mask);
        const auto address = Allocate(bytes + 512);
        TensorArena::Bind(mask, address + 256);
        auto poison = [&] {
          return cudaMemsetAsync(reinterpret_cast<void*>(address), 0xa5, bytes + 512, stream);
        };
        auto check = [&] {
          // Derive the latest retained absolute key independently of the
          // kernel's modulo-distance predicate, then compare exact output bits.
          std::vector<std::uint32_t> expected(static_cast<std::size_t>(mask->ne[0] * mask->ne[1]));
          for (std::int64_t row = 0; row < mask->ne[1]; ++row) {
            for (std::int64_t cell = 0; cell < cells; ++cell) {
              bool visible = false;
              if (row < rows) {
                const auto position = positions[static_cast<std::size_t>(first + row)];
                if (position >= 0 && position < limit && cell <= position) {
                  if (window == 0) {
                    visible = cell < limit;
                  } else {
                    const auto latest = cell + ((position - cell) / cells) * cells;
                    visible = position - latest < window;
                  }
                }
              }
              expected[static_cast<std::size_t>(row * cells + cell)] =
                  visible ? 0U : (type == GGML_TYPE_F16 ? 0xfc00U : 0xff800000U);
            }
          }
          if (type == GGML_TYPE_F16) {
            const auto got = Download<std::uint16_t>(mask);
            EXPECT_EQ(std::vector<std::uint32_t>(got.begin(), got.end()), expected);
          } else {
            EXPECT_EQ(Download<std::uint32_t>(mask), expected);
          }
          std::array<std::uint8_t, 256> prefix{}, suffix{};
          EXPECT_EQ(cudaMemcpy(prefix.data(), reinterpret_cast<void*>(address), prefix.size(),
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          EXPECT_EQ(cudaMemcpy(suffix.data(), reinterpret_cast<void*>(address + 256 + bytes),
                               suffix.size(), cudaMemcpyDeviceToHost),
                    cudaSuccess);
          EXPECT_TRUE(std::ranges::all_of(prefix, [](auto value) { return value == 0xa5; }));
          EXPECT_TRUE(std::ranges::all_of(suffix, [](auto value) { return value == 0xa5; }));
          EXPECT_EQ(Download<std::int32_t>(input), positions);
        };
        ASSERT_EQ(poison(), cudaSuccess);
        ASSERT_TRUE(kg::RunCausalMask(launch(), mask));
        check();
        auto graph =
            launch().Capture([&](auto& context) { return kg::RunCausalMask(context, mask); });
        ASSERT_TRUE(graph);
        positions[first] = -1;
        positions[first + 1] = 512;
        positions[first + 2] = limit;
        ASSERT_EQ(cudaMemcpyAsync(input->data, positions.data(), ggml_nbytes(input),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(poison(), cudaSuccess);
        ASSERT_TRUE(launch().Launch(*graph));
        check();

        const auto before = Download<std::uint8_t>(mask);
        for (const std::size_t reserved : {6U, 7U}) {
          // No policy past the frozen one (2), nothing in the reserved word.
          const std::int32_t invalid = reserved == 6 ? 3 : 1, zero = 0;
          auto* parameter = reinterpret_cast<std::byte*>(mask->op_params) + 32 + reserved * 4;
          std::memcpy(parameter, &invalid, 4);
          EXPECT_FALSE(kg::RunCausalMask(launch(), mask));
          std::memcpy(parameter, &zero, 4);
        }
        auto rejected = *mask;
        rejected.type = GGML_TYPE_I32;
        EXPECT_FALSE(kg::RunCausalMask(launch(), &rejected));
        rejected = *mask;
        rejected.data = input->data;
        EXPECT_FALSE(kg::RunCausalMask(launch(), &rejected));
        if (type == GGML_TYPE_F32) {
          rejected = *mask;
          rejected.data = reinterpret_cast<void*>(address + 258);
          EXPECT_FALSE(kg::RunCausalMask(launch(), &rejected));
        }
        rejected = *mask;
        // Coherent cell/capacity endpoints that exceed the signed byte bound
        // must refuse before descriptor byte arithmetic or a device launch.
        rejected.ne[0] = type == GGML_TYPE_F16 ? (1LL << 30) : (1LL << 29);
        const auto oversized_capacity = static_cast<std::int32_t>(rejected.ne[0]);
        std::memcpy(reinterpret_cast<std::byte*>(rejected.op_params) + 32 + 2 * 4,
                    &oversized_capacity, 4);
        EXPECT_FALSE(kg::CausalMaskFits(&rejected));
        EXPECT_EQ(Download<std::uint8_t>(mask), before);
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, SharedBlockMasksMatchF16AndF32AndRefreshCapturedSegments) {
  const auto stream = reinterpret_cast<cudaStream_t>(execution_->Submission(stream_)->handle);
  constexpr std::int32_t cells = 256, first = 3, window = 128;
  for (const std::int32_t rows : {1, 3, 5}) {
    for (const auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
      for (const auto layout : {kg::CausalMaskRows::kExact, kg::CausalMaskRows::kPad32}) {
        SCOPED_TRACE(
            std::format("type={} layout={}", static_cast<int>(type), static_cast<int>(layout)));
        std::vector<std::int32_t> positions(12, 17);
        for (std::int32_t row = 0; row < rows; ++row)
          positions[static_cast<std::size_t>(first + row)] = row;
        auto* input = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 12), positions);
        auto* mask = kg::CausalRingMask(c(), input, cells, first, rows, cells, window, INT32_MAX,
                                        layout, type, kg::MaskPolicy::kBlock);
        const auto bytes = ggml_nbytes(mask);
        const auto address = Allocate(bytes + 512);
        TensorArena::Bind(mask, address + 256);
        const auto poison = [&] {
          return cudaMemsetAsync(reinterpret_cast<void*>(address), 0xa5, bytes + 512, stream);
        };
        const auto check = [&] {
          std::vector<std::uint32_t> expected(static_cast<std::size_t>(cells * mask->ne[1]),
                                              type == GGML_TYPE_F16 ? 0xfc00U : 0xff800000U);
          const std::int64_t start = positions[first];
          const std::int64_t end = start + rows;
          if (start >= 0 && end <= INT32_MAX) {
            // Enumerate actual absolute keys held after the block rather than
            // duplicating the kernel's congruence/latest-cell formula.
            for (std::int32_t row = 0; row < rows; ++row) {
              const std::int64_t query = positions[static_cast<std::size_t>(first + row)];
              if (query != start + row) continue;
              for (auto key = std::max<std::int64_t>(0, end - cells); key < end; ++key) {
                if (key > query || query - key < window)
                  expected[static_cast<std::size_t>(row * cells + key % cells)] = 0;
              }
            }
          }
          if (type == GGML_TYPE_F16) {
            const auto got = Download<std::uint16_t>(mask);
            EXPECT_EQ(std::vector<std::uint32_t>(got.begin(), got.end()), expected);
          } else {
            EXPECT_EQ(Download<std::uint32_t>(mask), expected);
          }
          std::array<std::uint8_t, 256> prefix{}, suffix{};
          EXPECT_EQ(cudaMemcpy(prefix.data(), reinterpret_cast<void*>(address), prefix.size(),
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          EXPECT_EQ(cudaMemcpy(suffix.data(), reinterpret_cast<void*>(address + 256 + bytes),
                               suffix.size(), cudaMemcpyDeviceToHost),
                    cudaSuccess);
          EXPECT_TRUE(std::ranges::all_of(prefix, [](auto value) { return value == 0xa5; }));
          EXPECT_TRUE(std::ranges::all_of(suffix, [](auto value) { return value == 0xa5; }));
          EXPECT_EQ(Download<std::int32_t>(input), positions);
        };
        ASSERT_EQ(poison(), cudaSuccess);
        ASSERT_TRUE(kg::RunCausalMask(launch(), mask));
        check();
        auto graph =
            launch().Capture([&](auto& context) { return kg::RunCausalMask(context, mask); });
        ASSERT_TRUE(graph);
        for (const auto start : {254, 300, INT32_MAX - rows, -1, INT32_MAX}) {
          for (std::int32_t row = 0; row < rows; ++row)
            positions[static_cast<std::size_t>(first + row)] = static_cast<std::int32_t>(
                std::min<std::int64_t>(INT32_MAX, std::int64_t{start} + row));
          ASSERT_EQ(cudaMemcpyAsync(input->data, positions.data(), ggml_nbytes(input),
                                    cudaMemcpyHostToDevice, stream),
                    cudaSuccess);
          ASSERT_EQ(poison(), cudaSuccess);
          ASSERT_TRUE(launch().Launch(*graph));
          check();
        }
        for (std::int32_t row = 0; row < rows; ++row)
          positions[static_cast<std::size_t>(first + row)] = 254 + row;
        positions[static_cast<std::size_t>(first + (rows > 1 ? 1 : 0))] = -1;
        ASSERT_EQ(cudaMemcpyAsync(input->data, positions.data(), ggml_nbytes(input),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(poison(), cudaSuccess);
        ASSERT_TRUE(launch().Launch(*graph));
        check();
        auto rejected = *mask;
        const std::int32_t negative = -1, unknown = 3;  // past kFrozen
        std::memcpy(reinterpret_cast<std::byte*>(rejected.op_params) + 32 + 3 * 4, &negative, 4);
        EXPECT_FALSE(kg::RunCausalMask(launch(), &rejected));
        rejected = *mask;
        std::memcpy(reinterpret_cast<std::byte*>(rejected.op_params) + 32 + 6 * 4, &unknown, 4);
        EXPECT_FALSE(kg::RunCausalMask(launch(), &rejected));
        rejected = *mask;
        const std::int32_t too_wide = cells;
        std::memcpy(reinterpret_cast<std::byte*>(rejected.op_params) + 32 + 3 * 4, &too_wide, 4);
        EXPECT_FALSE(kg::RunCausalMask(launch(), &rejected));
        rejected = *mask;
        rejected.data = input->data;
        EXPECT_FALSE(kg::RunCausalMask(launch(), &rejected));
      }
    }
  }
}

// DeepSeek V4 Flash's raw sliding-window cache as its chunks read it (the
// M3 chunk inputs, retired with their runner), through host_mask.h's
// builders: `cells` of the 128-position window as a ring (pad(128 + 4,096,
// 256) of an 8,704-position state in chunks of 4,096) or a cell a position;
// a ring's chunk reads every cell, a full cache's the positions up to the
// next 256 (at least 256); each row sees the cells holding, after the
// chunk, a position within the window of its own.
struct DeepSeekRawChunk {
  std::uint32_t n_kv = 0;
  std::vector<std::int32_t> positions;
  std::vector<std::uint16_t> mask;
};
DeepSeekRawChunk DeepSeekRaw(std::uint32_t cells, bool ring, std::uint32_t past,
                             std::uint32_t rows) {
  constexpr std::uint64_t kWindow = 128;
  const std::uint64_t total = std::uint64_t{past} + rows;
  DeepSeekRawChunk out;
  out.n_kv = ring
                 ? cells
                 : static_cast<std::uint32_t>(std::min<std::uint64_t>(
                       cells, std::max<std::uint64_t>(
                                  256, (std::min<std::uint64_t>(total, cells) + 255) / 256 * 256)));
  out.mask.assign(std::size_t{rows} * out.n_kv, 0xFC00);
  for (std::uint32_t i = 0; i < rows; ++i) {
    const std::uint64_t pos = std::uint64_t{past} + i;
    out.positions.push_back(static_cast<std::int32_t>(pos));
    const auto visible = llmp::model::HostMaskRing(out.n_kv, pos, total, cells, kWindow);
    EXPECT_TRUE(visible.has_value());
    if (visible)
      llmp::model::FillHostMaskVisible(
          std::span{out.mask}.subspan(std::size_t{i} * out.n_kv, out.n_kv), *visible,
          std::uint16_t{0});
  }
  return out;
}

TEST_F(GgmlExtOpsTest, DeepSeekRawDeviceMasksKeepExactRowsAndRefreshCapturedRingPositions) {
  const auto stream = reinterpret_cast<cudaStream_t>(execution_->Submission(stream_)->handle);
  for (const bool ring : {true, false}) {
    const std::uint32_t raw_cells = ring ? 4352 : 8704;
    for (const std::uint32_t rows : {1U, 3U, 16U, 257U}) {
      for (const std::uint32_t past :
           {0U, std::min(raw_cells - 1, 8704U - rows - 2), 8704U - rows - 2}) {
        const auto chunk = DeepSeekRaw(raw_cells, ring, past, rows);
        // Offset three exercises an actual segment into joined position input.
        std::vector<std::int32_t> positions(rows + 3, 17);
        std::ranges::copy(chunk.positions, positions.begin() + 3);
        auto* input = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows + 3), positions);
        auto* mask = kg::CausalRingMask(
            c(), input, static_cast<std::int32_t>(chunk.n_kv), 3, static_cast<std::int32_t>(rows),
            static_cast<std::int32_t>(raw_cells), 128, 8704, kg::CausalMaskRows::kExact);
        ASSERT_EQ(mask->ne[1], rows);
        ASSERT_EQ(ggml_nbytes(mask), chunk.mask.size() * 2);
        const auto bytes = ggml_nbytes(mask);
        const auto address = Allocate(bytes + 512);
        TensorArena::Bind(mask, address + 256);
        ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), 0xa5, bytes + 512, stream),
                  cudaSuccess);
        ASSERT_TRUE(kg::RunCausalMask(launch(), mask));
        EXPECT_EQ(Download<std::uint16_t>(mask), chunk.mask);
        auto graph =
            launch().Capture([&](auto& context) { return kg::RunCausalMask(context, mask); });
        ASSERT_TRUE(graph);
        // In full-window mode choose positions that keep the same padded cell
        // width; ring shapes retain their width at every position.
        const auto fresh = DeepSeekRaw(raw_cells, ring, past + 1, rows);
        if (fresh.n_kv == chunk.n_kv) {
          std::ranges::copy(fresh.positions, positions.begin() + 3);
          ASSERT_EQ(cudaMemcpyAsync(input->data, positions.data(), ggml_nbytes(input),
                                    cudaMemcpyHostToDevice, stream),
                    cudaSuccess);
          ASSERT_TRUE(launch().Launch(*graph));
          EXPECT_EQ(Download<std::uint16_t>(mask), fresh.mask);
        }
        auto* unexpected = ggml_new_tensor_1d(c(), GGML_TYPE_I32, 1);
        for (std::size_t parent = 1; parent < GGML_MAX_SRC; ++parent) {
          mask->src[parent] = unexpected;
          EXPECT_FALSE(kg::CausalMaskFits(mask));
          mask->src[parent] = nullptr;
        }
        std::int32_t unknown_layout = 2;
        std::memcpy(reinterpret_cast<std::byte*>(mask->op_params) + 32 + 5 * 4, &unknown_layout, 4);
        const auto before = Download<std::uint16_t>(mask);
        EXPECT_FALSE(kg::RunCausalMask(launch(), mask));
        EXPECT_EQ(Download<std::uint16_t>(mask), before);
        std::array<std::uint8_t, 256> prefix{}, suffix{};
        Finish();
        ASSERT_EQ(cudaMemcpy(prefix.data(), reinterpret_cast<void*>(address), 256,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(suffix.data(), reinterpret_cast<void*>(address + 256 + bytes), 256,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_TRUE(std::ranges::all_of(prefix, [](auto byte) { return byte == 0xa5; }));
        EXPECT_TRUE(std::ranges::all_of(suffix, [](auto byte) { return byte == 0xa5; }));
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, GemmaDeviceMasksFillEveryPaddedByteAndRefreshCapturedPositions) {
  const auto submission = execution_->Submission(stream_);
  ASSERT_TRUE(submission);
  const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
  // Both Gemma 4 checkpoints' sliding window.
  for (const int window : {1024}) {
    for (const auto segments : {1, 2, 4, 16}) {
      const int rows = segments == 16 ? 16 : segments;
      const int first_past = segments == 1 ? 0 : segments == 16 ? 262144 - rows - 15 * 7 : 1279;
      const int capacity = 1280;
      const int cells = segments == 16 ? 262144 : segments == 1 ? 256 : 1536;
      std::vector<std::int32_t> positions(static_cast<std::size_t>(rows * segments));
      for (int segment = 0; segment < segments; ++segment)
        for (int r = 0; r < rows; ++r)
          positions[static_cast<std::size_t>(segment * rows + r)] = first_past + segment * 7 + r;
      auto* input = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows * segments), positions);
      for (int segment = 0; segment < segments; ++segment) {
        for (const bool local : {false, true}) {
          const int read_cells = local ? (segments == 1 ? 256 : capacity) : cells;
          auto* node = kg::CausalMask(c(), input, read_cells, segment * rows, rows,
                                      local ? capacity : 262144, local ? window : 0, 262144);
          const auto bytes = ggml_nbytes(node);
          const auto address = Allocate(bytes + 512);
          TensorArena::Bind(node, address + 256);
          ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), 0xa5, bytes + 512, stream),
                    cudaSuccess);
          const auto expected = [&] {
            std::vector<std::uint16_t> mask(bytes / 2, 0xFC00);
            const int end = positions[static_cast<std::size_t>(segment * rows)] + rows;
            for (int r = 0; r < rows; ++r) {
              const int query = positions[static_cast<std::size_t>(segment * rows + r)];
              if (query < 0 || query >= 262144) continue;
              if (!local) {
                std::fill_n(mask.begin() + static_cast<std::ptrdiff_t>(r * read_cells),
                            std::min(read_cells, query + 1), 0);
              } else {
                // Independent latest-retained absolute cell map after whole chunk.
                for (int cell = 0; cell < read_cells; ++cell) {
                  if (cell >= end) continue;
                  const int held = cell + ((end - 1 - cell) / capacity) * capacity;
                  if (held <= query && query - held < window)
                    mask[static_cast<std::size_t>(r * read_cells + cell)] = 0;
                }
              }
            }
            return mask;
          };
          ASSERT_TRUE(kg::CheckCausalMask(node));
          launch().ResetScratchPeak();
          ASSERT_TRUE(kg::RunCausalMask(launch(), node));
          EXPECT_EQ(Download<std::uint16_t>(node), expected());
          EXPECT_EQ(launch().scratch_peak().value(), 0);
          auto captured =
              launch().Capture([&](auto& context) { return kg::RunCausalMask(context, node); });
          ASSERT_TRUE(captured);
          // Every row is a fresh position value; address/shape/capture stay fixed.
          const int delta = segments == 16 ? -32 : 32;
          for (int r = 0; r < rows; ++r)
            positions[static_cast<std::size_t>(segment * rows + r)] += delta;
          ASSERT_EQ(cudaMemcpyAsync(input->data, positions.data(), ggml_nbytes(input),
                                    cudaMemcpyHostToDevice, stream),
                    cudaSuccess);
          ASSERT_TRUE(launch().Launch(*captured));
          EXPECT_EQ(Download<std::uint16_t>(node), expected());
          for (int r = 0; r < rows; ++r)
            positions[static_cast<std::size_t>(segment * rows + r)] -= delta;
          ASSERT_EQ(cudaMemcpyAsync(input->data, positions.data(), ggml_nbytes(input),
                                    cudaMemcpyHostToDevice, stream),
                    cudaSuccess);
          // Invalid position values are safe masked rows, never unsigned indices.
          for (const auto bad_position : {-1, std::numeric_limits<std::int32_t>::max()}) {
            auto invalid = positions;
            invalid[static_cast<std::size_t>(segment * rows)] = bad_position;
            ASSERT_EQ(cudaMemcpyAsync(input->data, invalid.data(), ggml_nbytes(input),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            ASSERT_TRUE(launch().Launch(*captured));
            const auto actual = Download<std::uint16_t>(node);
            EXPECT_TRUE(std::all_of(actual.begin(), actual.begin() + read_cells,
                                    [](auto value) { return value == 0xFC00; }));
          }
          ASSERT_EQ(cudaMemcpyAsync(input->data, positions.data(), ggml_nbytes(input),
                                    cudaMemcpyHostToDevice, stream),
                    cudaSuccess);
          const auto old_type = input->type;
          input->type = GGML_TYPE_F32;
          const auto before = Download<std::uint16_t>(node);
          EXPECT_FALSE(kg::RunCausalMask(launch(), node));
          EXPECT_EQ(before, Download<std::uint16_t>(node));
          EXPECT_FALSE(launch().faulted());
          input->type = old_type;
          std::array<std::uint8_t, 256> prefix{}, suffix{};
          Finish();
          ASSERT_EQ(cudaMemcpy(prefix.data(), reinterpret_cast<void*>(address), 256,
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(suffix.data(), reinterpret_cast<void*>(address + 256 + bytes), 256,
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          EXPECT_TRUE(
              std::all_of(prefix.begin(), prefix.end(), [](auto value) { return value == 0xa5; }));
          EXPECT_EQ(prefix, suffix);
        }
      }
    }
  }
  // Upstream's mask prepass reads 1,025 logical queries rounded to 1,056.
  constexpr int rows = 1025, cells = 1280;
  std::vector<std::int32_t> positions(rows);
  std::iota(positions.begin(), positions.end(), 0);
  auto* input = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows), positions);
  for (const int window : {0, 1024}) {
    auto* mask = Place(
        kg::CausalMask(c(), input, cells, 0, rows, window == 0 ? 262144 : 2304, window, 262144));
    ASSERT_EQ(mask->ne[1], 1056);
    ASSERT_TRUE(kg::RunCausalMask(launch(), mask));
    const auto actual = Download<std::uint16_t>(mask);
    for (int r = 0; r < 1056; ++r)
      for (int cell = 0; cell < cells; ++cell) {
        const bool visible = r < rows && cell <= r && (window == 0 || r - cell < window);
        ASSERT_EQ(actual[static_cast<std::size_t>(r * cells + cell)], visible ? 0 : 0xFC00);
      }
  }
}

// ---- Quantized weights ----

struct Quantized {
  std::vector<std::uint8_t> bytes;  // GGML's blocks, as a GGUF stores them
  std::vector<double> values;       // their dequantized values
};

// `rows` rows of `k` values in `type`, quantized by GGML's own quantizer
// (with a flat importance matrix where the type needs one) and dequantized
// by GGML's own to_float.
Quantized Quantize(ggml_type type, std::int64_t k, std::int64_t rows, std::uint64_t seed) {
  const std::vector<float> source = Normal(seed, static_cast<std::size_t>(k * rows), 0.05f);
  const std::vector<float> importance(static_cast<std::size_t>(k), 1.0f);
  Quantized out;
  out.bytes.resize(ggml_row_size(type, k) * static_cast<std::size_t>(rows));
  const std::size_t written =
      ggml_quantize_chunk(type, source.data(), out.bytes.data(), 0, rows, k,
                          ggml_quantize_requires_imatrix(type) ? importance.data() : nullptr);
  EXPECT_EQ(written, out.bytes.size());
  const auto* traits = ggml_get_type_traits(type);
  std::vector<float> row(static_cast<std::size_t>(k));
  out.values.reserve(static_cast<std::size_t>(k * rows));
  for (std::int64_t r = 0; r < rows; ++r) {
    traits->to_float(out.bytes.data() + (static_cast<std::size_t>(r) * ggml_row_size(type, k)),
                     row.data(), k);
    for (const float v : row) {
      out.values.push_back(v);
    }
  }
  return out;
}

// The quantized products' bound on this device: MXFP4's tile kernel on a
// Blackwell GPU quantizes the activations to FP4 on an explicit Q4 request,
// the lossy per-alias mode (D-130; test-backend-ops.cpp:4850-4855, where
// upstream's default takes it). Undefined requests keep Q8_1 activations.
double QuantizedBound(ggml_type type, QuantMulMatPath path, int cc,
                      ggml_prec precision = GGML_PREC_UNDEFINED) {
  const bool fp4_tile = type == GGML_TYPE_MXFP4 && path == QuantMulMatPath::kTile && cc >= 1200;
  if (fp4_tile && precision == GGML_PREC_Q4) return kFp4ActivationNmse;
  if (fp4_tile && precision == GGML_PREC_F8) return kMxfp8ActivationNmse;
  return kMulMatNmse;
}

// The source precisions a product test runs: FP4 weights take both the
// Q8_1 default and the FP4 opt-in; MXFP4 weights also the MXFP8 activations
// of the E2M1 x E4M3 block-scaled MMA (G6a).
std::vector<ggml_prec> SourcePrecisions(ggml_type type) {
  if (type == GGML_TYPE_MXFP4) return {GGML_PREC_UNDEFINED, GGML_PREC_Q4, GGML_PREC_F8};
  if (type == GGML_TYPE_NVFP4) return {GGML_PREC_UNDEFINED, GGML_PREC_Q4};
  return {GGML_PREC_UNDEFINED};
}

// A product test's label for its source precision.
std::string_view PrecisionLabel(ggml_prec precision) {
  return precision == GGML_PREC_Q4   ? " (FP4 activations)"
         : precision == GGML_PREC_F8 ? " (MXFP8 activations)"
                                     : "";
}

TEST_F(GgmlExtOpsTest, ProductPlansRefuseCombinedWeightBlockOffsets) {
  for (const ggml_type type : kg::QuantizedWeightTypes()) {
    SCOPED_TRACE(ggml_type_name(type));
    auto arena = TensorArena::Create(64).value();
    auto* context = arena.context();
    std::uint64_t next = 1ULL << 44;
    const auto bound = [&next](ggml_tensor* tensor) {
      TensorArena::Bind(tensor, next);
      next += 1ULL << 42;
      return tensor;
    };
    for (const bool routed : {false, true}) {
      for (const bool broadcast : {false, true}) {
        auto* w = bound(ggml_new_tensor_3d(context, type, 512, 128, 3));
        // Each block stride fits an int, but selecting expert/channel 2
        // wraps its combined signed block offset past INT32_MAX.
        w->nb[2] = (1ULL << 30) * ggml_type_size(type);
        w->nb[3] = w->nb[2];  // unused sample stride stays representable
        auto* input = bound(ggml_new_tensor_3d(context, GGML_TYPE_F32, 512,
                                               routed && !broadcast ? 2 : 1, routed ? 1 : 3));
        auto* ids = bound(ggml_new_tensor_2d(context, GGML_TYPE_I32, 2, 1));
        auto* node = bound(routed ? ggml_mul_mat_id(context, w, input, ids)
                                  : ggml_mul_mat(context, w, input));
        EXPECT_FALSE((routed ? kg::CheckMulMatIdQ(node) : kg::CheckMulMatQ(node)).has_value());
        EXPECT_FALSE(kg::PlanMulMatVecQ(launch(), node).has_value());
        EXPECT_FALSE(kg::PlanMulMatVecQRows(launch(), node).has_value());
        EXPECT_FALSE(kg::PlanMulMatQ(launch(), node).has_value());
        // These are planning-only calls over fictional addresses. A
        // rejected product must never try to submit either operand.
        EXPECT_FALSE(launch().faulted());
        w->nb[2] = ((1ULL << 29) * ggml_type_size(type));
        w->nb[3] = w->nb[2];
        EXPECT_TRUE(kg::PlanMulMatVecQ(launch(), node).has_value());
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, OrdinaryMmvqRefusesRoundedWeightRowsBeforeSubmission) {
  for (const ggml_type type : kg::QuantizedWeightTypes()) {
    auto arena = TensorArena::Create(64).value();
    for (const bool routed : {false, true}) {
      for (const std::int64_t columns : {1, 2, 4, 8}) {
        auto* w = Place(ggml_new_tensor_3d(arena.context(), type, 512, 129, routed ? 2 : 1));
        auto* x = Place(ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, 512,
                                           routed ? 1 : columns, routed ? columns : 1));
        auto* ids = routed
                        ? Place(ggml_new_tensor_2d(arena.context(), GGML_TYPE_I32, 2, columns),
                                std::vector<std::int32_t>(static_cast<std::size_t>(2 * columns), 0))
                        : nullptr;
        auto* node = Place(routed ? ggml_mul_mat_id(arena.context(), w, x, ids)
                                  : ggml_mul_mat(arena.context(), w, x));
        const int rpb = kg::MmvqRowsPerBlock(launch(), node);
        if (routed && columns > 1) {
          EXPECT_EQ(rpb, 2);  // pinned dedicated multi-token MoE geometry
        }
        ASSERT_GT(rpb, 0);
        if (rpb == 1) {
          continue;  // this selected one-row launch has no rounded read
        }
        ASSERT_EQ(cudaMemset(node->data, 0xAB, ggml_nbytes(node)), cudaSuccess);
        EXPECT_EQ(FailedCode(kg::PlanMulMatVecQ(launch(), node)), KernelError::kRejected);
        EXPECT_EQ(FailedCode(kg::MulMatVecQ(launch(), node)), KernelError::kRejected);
        const auto untouched = Download<std::uint8_t>(node);
        EXPECT_TRUE(std::ranges::all_of(untouched, [](std::uint8_t b) { return b == 0xAB; }));
        EXPECT_FALSE(launch().faulted());
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, QuantizedProductsMatchTheReferenceAsUpstreamRoutesThem) {
  const int cc = ComputeCapability();
  // DeepSeek V4 Flash UD-Q2_K_XL's weight types, with their projections' k:
  // 4096 into attention, shared-expert gate/up and expert gate/up, 2048
  // into the down projections. MXFP4 also at gpt-oss's K = 2,880 (not a
  // multiple of the tile kernel's 256-value K iteration, so its last
  // iteration reads the zero-padded activations) over 320 rows (no whole
  // 128-row tile, so the fallback loader runs).
  struct Case {
    ggml_type type;
    std::int64_t k;
    std::int64_t rows = 256;  // weight rows (output channels)
  };
  const std::array<Case, 15> cases = {{{GGML_TYPE_Q4_0, 704},
                                       {GGML_TYPE_Q4_1, 2816},
                                       {GGML_TYPE_Q5_0, 2816},
                                       {GGML_TYPE_Q5_1, 704},
                                       {GGML_TYPE_IQ4_NL, 2816},
                                       {GGML_TYPE_Q8_0, 4096},
                                       {GGML_TYPE_Q2_K, 2048},
                                       {GGML_TYPE_IQ2_XXS, 4096},
                                       {GGML_TYPE_Q4_K, 4096},
                                       {GGML_TYPE_Q5_K, 4096},
                                       {GGML_TYPE_Q6_K, 2048},
                                       {GGML_TYPE_IQ2_XS, 4096},
                                       {GGML_TYPE_IQ3_XXS, 2048},
                                       {GGML_TYPE_MXFP4, 2048},
                                       {GGML_TYPE_MXFP4, 2880, 320}}};
  for (const Case& test : cases) {
    const std::int64_t rows_out = test.rows;
    const std::string type = std::string(ggml_type_name(test.type)) + " k " +
                             std::to_string(test.k) + " rows " + std::to_string(test.rows);
    const Quantized weights = Quantize(test.type, test.k, rows_out, 11);
    for (const std::int64_t columns : {1, 2, 4, 16, 48}) {
      std::vector<std::vector<float>> tiles;
      for (const ggml_prec precision : SourcePrecisions(test.type)) {
        ggml_tensor* w = Place(ggml_new_tensor_2d(c(), test.type, test.k, rows_out), weights.bytes);
        kg::MarkRowPaddingReadable(w);
        const std::vector<float> x = Normal(12, static_cast<std::size_t>(test.k * columns));
        ggml_tensor* input = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, test.k, columns), x);
        ggml_tensor* product = Place(ggml_mul_mat(c(), w, input));
        ASSERT_TRUE(ggml_prec_set_src(product, precision, 1));
        const std::string what =
            type + " x " + std::to_string(columns) + std::string(PrecisionLabel(precision));
        auto path = kg::SelectMulMatQ(launch(), product);
        ASSERT_TRUE(path.has_value()) << what << ": " << path.error().detail;
        // Upstream's routing on a GB10: the vector kernel up to 8 columns.
        EXPECT_EQ(*path, columns <= 8 ? QuantMulMatPath::kVector : QuantMulMatPath::kTile) << what;
        if (*path == QuantMulMatPath::kVector) {
          Launched(kg::MulMatVecQ(launch(), product), what);
          EXPECT_EQ(FailedCode(kg::MulMatQ(launch(), product)), KernelError::kRejected) << what;
        } else {
          Launched(kg::MulMatQ(launch(), product), what);
          EXPECT_EQ(FailedCode(kg::MulMatVecQ(launch(), product)), KernelError::kRejected) << what;
        }
        std::vector<double> want(static_cast<std::size_t>(rows_out * columns));
        for (std::int64_t j = 0; j < columns; ++j) {
          for (std::int64_t r = 0; r < rows_out; ++r) {
            double sum = 0.0;
            for (std::int64_t i = 0; i < test.k; ++i) {
              sum += weights.values[static_cast<std::size_t>((r * test.k) + i)] *
                     x[static_cast<std::size_t>((j * test.k) + i)];
            }
            want[static_cast<std::size_t>((j * rows_out) + r)] = sum;
          }
        }
        const auto got = Download(product);
        ExpectNmse(got, want, QuantizedBound(test.type, *path, cc, precision), what);
        if (*path == QuantMulMatPath::kTile) tiles.push_back(got);
      }
      // On Blackwell the FP4 opt-in takes the native W4A4 kernel and the
      // MXFP8 choice the E2M1 x E4M3 kernel, each rounding differently from
      // the Q8_1 default (so neither silently fell back to it).
      if (tiles.size() >= 2 && cc >= 1200) EXPECT_NE(tiles[0], tiles[1]) << type;
      if (tiles.size() == 3 && cc >= 1200) {
        EXPECT_NE(tiles[0], tiles[2]) << type;
        EXPECT_NE(tiles[1], tiles[2]) << type;
      }
    }
  }
}

// The MXFP8 packing's edge blocks (G6a, patch 0015's quantize_mmq_mxfp8),
// through a whole tile product on MXFP4 weights against FP64 on GGML's own
// dequantized weights. One activation row per case:
//  - an all-zero row gives exactly 0 (e = 0, codes 0);
//  - zero blocks between ordinary ones, blocks whose amax is exactly
//    448 * 2^k and just above it (either side of the scale rule's boundary,
//    which amax * fl(1/448) may round to either neighbour), tiny blocks (amax about 2^-100) and
//    huge ones (about 2^60), alone and mixed within one row, all within the MXFP8 bound: each
//    block's scale follows its own amax;
//  - a NaN value: fmaxf drops it from its block's amax, it packs to E4M3 NaN
//    and the MMA propagates it, so that row's every output is NaN (Q8_1
//    packs it to an integer instead; neither is meaningful);
//  - an Inf value: its block's exponent is capped at 253, Inf saturates to
//    448 * 2^126 and its finite neighbours flush to 0, so that row's
//    outputs overflow (some non-finite);
// and neither non-finite row leaks into any other row's outputs.
TEST_F(GgmlExtOpsTest, Mxfp8ActivationEdgeBlocksMatchTheReference) {
  const int cc = ComputeCapability();
  if (cc < 1200) GTEST_SKIP() << "MXFP8 activations take the Blackwell block-scaled MMA";
  constexpr std::int64_t kInner = 2048;  // 64 blocks of 32
  constexpr std::int64_t kRows = 256;
  constexpr std::int64_t kBlock = 32;
  constexpr std::int64_t kBlocks = kInner / kBlock;
  enum Row : std::int64_t {
    kZero,
    kZeroBlocks,
    kExactPower,
    kAbovePower,
    kTiny,
    kHuge,
    kMixed,
    kNan,
    kInf,
    kPlainA,
    kPlainB,
    kPlainC,
    kPlainD,
    kPlainE,
    kPlainF,
    kPlainG,
    kRowCount,  // 16: the tile kernel
  };
  const Quantized weights = Quantize(GGML_TYPE_MXFP4, kInner, kRows, 61);
  std::vector<float> x = Normal(62, static_cast<std::size_t>(kInner * kRowCount));
  const auto at = [&](std::int64_t row, std::int64_t i) -> float& {
    return x[static_cast<std::size_t>((row * kInner) + i)];
  };
  // Scales a block's values so that its amax is exactly `amax`.
  const auto set_amax = [&](std::int64_t row, std::int64_t block, float amax) {
    float largest = 0.0f;
    for (std::int64_t i = block * kBlock; i < (block + 1) * kBlock; ++i) {
      largest = std::max(largest, std::fabs(at(row, i)));
    }
    for (std::int64_t i = block * kBlock; i < (block + 1) * kBlock; ++i) {
      at(row, i) = at(row, i) / largest * amax;
    }
    // Pin the largest value exactly (the division may round it).
    for (std::int64_t i = block * kBlock; i < (block + 1) * kBlock; ++i) {
      if (std::fabs(at(row, i)) >= std::nextafter(amax, 0.0f)) {
        at(row, i) = std::copysign(amax, at(row, i));
      }
    }
  };
  for (std::int64_t i = 0; i < kInner; ++i) at(kZero, i) = 0.0f;
  for (std::int64_t b = 0; b < kBlocks; b += 3) {
    for (std::int64_t i = b * kBlock; i < (b + 1) * kBlock; ++i) at(kZeroBlocks, i) = 0.0f;
  }
  for (std::int64_t b = 0; b < kBlocks; ++b) {
    const int k = static_cast<int>(b % 9) - 4;
    set_amax(kExactPower, b, std::ldexp(448.0f, k));
    set_amax(kAbovePower, b, std::nextafter(std::ldexp(448.0f, k), INFINITY));
    set_amax(kTiny, b, std::ldexp(1.0f, -100 + static_cast<int>(b % 5)));
    set_amax(kHuge, b, std::ldexp(1.0f, 60 - static_cast<int>(b % 5)));
    // Mixed: tiny, ordinary, zero and huge blocks side by side.
    switch (b % 4) {
      case 0:
        set_amax(kMixed, b, std::ldexp(1.0f, -100));
        break;
      case 1:
        set_amax(kMixed, b, 1.0f);
        break;
      case 2:
        for (std::int64_t i = b * kBlock; i < (b + 1) * kBlock; ++i) at(kMixed, i) = 0.0f;
        break;
      default:
        set_amax(kMixed, b, std::ldexp(1.0f, 40));
        break;
    }
  }
  at(kNan, 70) = std::numeric_limits<float>::quiet_NaN();
  at(kInf, 70) = std::numeric_limits<float>::infinity();
  ggml_tensor* w = Place(ggml_new_tensor_2d(c(), GGML_TYPE_MXFP4, kInner, kRows), weights.bytes);
  kg::MarkRowPaddingReadable(w);
  ggml_tensor* input = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kInner, kRowCount), x);
  ggml_tensor* product = Place(ggml_mul_mat(c(), w, input));
  ASSERT_TRUE(ggml_prec_set_src(product, GGML_PREC_F8, 1));
  auto path = kg::SelectMulMatQ(launch(), product);
  ASSERT_TRUE(path.has_value()) << path.error().detail;
  ASSERT_EQ(*path, QuantMulMatPath::kTile);
  Launched(kg::MulMatQ(launch(), product), "MXFP8 edge blocks");
  const auto got = Download(product);
  ASSERT_EQ(got.size(), static_cast<std::size_t>(kRows * kRowCount));
  const auto output = [&](std::int64_t row) {
    return std::vector<float>(got.begin() + (row * kRows), got.begin() + ((row + 1) * kRows));
  };
  for (std::int64_t row = 0; row < kRowCount; ++row) {
    const std::string what = "MXFP8 edge row " + std::to_string(row);
    const std::vector<float> out = output(row);
    if (row == kZero) {
      EXPECT_TRUE(std::ranges::all_of(out, [](float v) { return v == 0.0f; })) << what;
      continue;
    }
    if (row == kNan) {
      EXPECT_TRUE(std::ranges::all_of(out, [](float v) { return std::isnan(v); })) << what;
      continue;
    }
    if (row == kInf) {
      EXPECT_FALSE(std::ranges::all_of(out, [](float v) { return std::isfinite(v); })) << what;
      continue;
    }
    std::vector<double> want(static_cast<std::size_t>(kRows));
    for (std::int64_t r = 0; r < kRows; ++r) {
      double sum = 0.0;
      for (std::int64_t i = 0; i < kInner; ++i) {
        sum += weights.values[static_cast<std::size_t>((r * kInner) + i)] *
               static_cast<double>(at(row, i));
      }
      want[static_cast<std::size_t>(r)] = sum;
    }
    ExpectNmse(out, want, kMxfp8ActivationNmse, what);
  }
  EXPECT_FALSE(launch().faulted());
}

// Wide dense tile products take their stream-k tiles in column groups
// (third_party/patches/ggml/0014): every output tile is still written once,
// with or without stream-k's split tiles and fixup, for whole and partial
// row (fallback) and column tiles, alone and as a dense pair, in upstream's
// order and in groups of 8 and 3 (forced through the A/B override), and as
// the launcher chooses. Against the FP64 product of GGML's own dequantized
// weights. The output starts as NaN, so a tile the order skipped fails the
// finiteness check. The switch must take effect: where stream-k splits
// tiles, grouped and upstream orders split different tiles and so differ
// in bits; a group spanning every column tile is upstream's order bit for
// bit, and the launcher's own choice gives the bits of the group
// MmqDenseColumnGroup reports, forced.
TEST_F(GgmlExtOpsTest, WideTileProductsInColumnGroupsMatchTheReference) {
  struct Case {
    std::int64_t rows;     // weight rows (output channels); 320 is no whole 128-row tile
    std::int64_t columns;  // the step's rows
    bool split;            // stream-k splits tiles (a fixup runs)
    const char* note;
  };
  // 384 x 2,100: 3 x 17 tiles of 128, under 90% of two 48-SM waves, so the
  // launch splits tiles and runs the fixup; 320 x 4,096: the fallback
  // configuration, 3 x 32 whole column tiles in two whole waves; 256 x
  // 2,500: 20 column tiles, the last partial, in groups of 8, 8 and 4.
  constexpr std::array<Case, 3> kCases = {{{384, 2100, true, "split tiles and fixup"},
                                           {320, 4096, false, "fallback rows"},
                                           {256, 2500, true, "partial column tile and group"}}};
  constexpr std::int64_t kInner = 512;
  constexpr std::int64_t kTileColumns = 128;
  struct Restore {
    ~Restore() { kg::SetMmqColumnGroupOverride(0); }
  } restore;
  const auto bits = [](const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  };
  for (const ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
    for (const Case& test : kCases) {
      const std::string what = std::string(ggml_type_name(type)) + " " + std::to_string(test.rows) +
                               "x" + std::to_string(test.columns) + " (" + test.note + ")";
      const Quantized weights = Quantize(type, kInner, test.rows, 21);
      const Quantized other = Quantize(type, kInner, test.rows, 22);
      const std::vector<float> x = Normal(23, static_cast<std::size_t>(kInner * test.columns));
      const std::vector<float> nan(static_cast<std::size_t>(test.rows * test.columns),
                                   std::numeric_limits<float>::quiet_NaN());
      ggml_tensor* w = Place(ggml_new_tensor_2d(c(), type, kInner, test.rows), weights.bytes);
      ggml_tensor* w2 = Place(ggml_new_tensor_2d(c(), type, kInner, test.rows), other.bytes);
      kg::MarkRowPaddingReadable(w);
      kg::MarkRowPaddingReadable(w2);
      ggml_tensor* input = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kInner, test.columns), x);
      const auto reference = [&](const Quantized& q) {
        std::vector<double> want(static_cast<std::size_t>(test.rows * test.columns));
        for (std::int64_t j = 0; j < test.columns; ++j) {
          for (std::int64_t r = 0; r < test.rows; ++r) {
            double sum = 0.0;
            for (std::int64_t i = 0; i < kInner; ++i) {
              sum += q.values[static_cast<std::size_t>((r * kInner) + i)] *
                     x[static_cast<std::size_t>((j * kInner) + i)];
            }
            want[static_cast<std::size_t>((j * test.rows) + r)] = sum;
          }
        }
        return want;
      };
      const std::vector<double> want = reference(weights);
      const std::vector<double> want_other = reference(other);
      const auto run = [&](int group, const std::string& arm) {
        kg::SetMmqColumnGroupOverride(group);
        ggml_tensor* product = Place(ggml_mul_mat(c(), w, input), nan);
        auto path = kg::SelectMulMatQ(launch(), product);
        EXPECT_TRUE(path.has_value() && *path == QuantMulMatPath::kTile) << what << " " << arm;
        Launched(kg::MulMatQ(launch(), product), what + " " + arm);
        std::vector<float> got = Download(product);
        ExpectNmse(got, want, kMulMatNmse, what + " " + arm);
        kg::SetMmqColumnGroupOverride(0);
        return got;
      };
      const std::vector<float> upstream = run(-1, "upstream");
      const std::vector<float> group8 = run(8, "groups of 8");
      const std::vector<float> group3 = run(3, "groups of 3");
      const std::vector<float> whole = run(kg::kMaxMmqColumnGroup, "one group of every tile");
      const std::vector<float> chosen = run(0, "launcher's choice");
      const int column_tiles = static_cast<int>((test.columns + kTileColumns - 1) / kTileColumns);
      const int group =
          kg::MmqDenseColumnGroup(launch().device(), column_tiles, kTileColumns, kInner);
      EXPECT_TRUE(bits(whole, upstream)) << what << ": a group of every tile is upstream's order";
      // Whether a group reorders the accumulation is the device's own stream-k
      // partition (the case table was sized for GB10's 48 SMs): the first
      // case differs from upstream's order on every device the suite runs on,
      // which shows the groups take effect; the partial-tile case differs on
      // GB10 only, where a 80-SM partition leaves it one order. Correctness
      // against FP64 is checked for every arm above.
      int sms = 0;
      EXPECT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
      if (test.split && (&test == &kCases[0] || sms == 48)) {
        EXPECT_FALSE(bits(group8, upstream)) << what << ": groups of 8 did not change the order";
        EXPECT_FALSE(bits(group3, upstream)) << what << ": groups of 3 did not change the order";
      }
      const auto facts = llmp::providers::QueryDeviceFacts(launch().device());
      const bool custom_int8_mma =
          facts.has_value() && facts->int8_mma && facts->bf16_mma &&
          facts->shared_mem_per_block_optin >= 96 * 1024 + 512 &&
          (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0);
      if (!custom_int8_mma) {
        if (group >= column_tiles) {
          EXPECT_TRUE(bits(chosen, upstream)) << what << ": the launcher chose upstream's order";
        } else {
          EXPECT_TRUE(bits(chosen, run(group, "the launcher's group, forced")))
              << what << ": the launcher did not take group " << group;
        }
      }
      if (test.rows % 128 != 0) {
        continue;  // the dense pair takes whole 128-row tiles only
      }
      for (const int pair_group : {-1, 8}) {
        kg::SetMmqColumnGroupOverride(pair_group);
        const std::string arm = pair_group < 0 ? " pair upstream" : " pair groups of 8";
        ggml_tensor* first = Place(ggml_mul_mat(c(), w, input), nan);
        ggml_tensor* second = Place(ggml_mul_mat(c(), w2, input), nan);
        ASSERT_TRUE(kg::CheckMulMatQPairDense(first, second).has_value()) << what;
        Launched(kg::MulMatQPairDense(launch(), first, second), what + arm);
        ExpectNmse(Download(first), want, kMulMatNmse, what + arm + " first");
        ExpectNmse(Download(second), want_other, kMulMatNmse, what + arm + " second");
        kg::SetMmqColumnGroupOverride(0);
      }
    }
  }
}

// The launcher's own choice on a product wide enough to group on this
// device: the group the rule gives for the device's own facts (its L2 from
// QueryDeviceFacts, so plumbing that lost the L2 fails here rather than
// falling back to upstream's order), the same bits as that group forced,
// and other bits than upstream's order, whose split tiles differ. Only a
// device whose facts say the L2 holds the sweep keeps upstream's order.
TEST_F(GgmlExtOpsTest, TheLauncherGroupsWideDenseProductsByTheDevicesL2) {
  constexpr std::int64_t kInner = 4096;
  constexpr std::int64_t kRows = 384;
  constexpr std::int64_t kColumns = 4200;  // 33 column tiles: stream-k splits tiles
  constexpr std::int64_t kTileColumns = 128;
  struct Restore {
    ~Restore() { kg::SetMmqColumnGroupOverride(0); }
  } restore;
  kg::SetMmqColumnGroupOverride(0);
  const int column_tiles = static_cast<int>((kColumns + kTileColumns - 1) / kTileColumns);
  const int group = kg::MmqDenseColumnGroup(launch().device(), column_tiles, kTileColumns, kInner);
  ASSERT_GE(group, 1);
  ASSERT_LE(group, column_tiles);
  const auto facts = llmp::providers::QueryDeviceFacts(launch().device());
  ASSERT_TRUE(facts.has_value());
  ASSERT_GT(facts->l2_cache_bytes, 0U) << "the device reports no L2";
  const int expected = kg::MmqColumnGroupRule(static_cast<std::int64_t>(facts->l2_cache_bytes),
                                              facts->multiprocessors, column_tiles, kTileColumns,
                                              kInner, kg::kMmqQ81BytesPer128, true, 0);
  EXPECT_EQ(group, expected) << "the launcher's L2 or SM count is not the device's";
  const std::int64_t sweep = column_tiles * kTileColumns * kInner * kg::kMmqQ81BytesPer128 / 128;
  if (2 * sweep > static_cast<std::int64_t>(facts->l2_cache_bytes) && facts->multiprocessors >= 6) {
    EXPECT_LT(group, column_tiles) << "a sweep past half the L2 kept upstream's order";
  }
  // No device (no L2 recorded) keeps upstream's order: never a guess.
  for (const int tiles : {1, 2, 8, 33, 64}) {
    EXPECT_EQ(kg::MmqDenseColumnGroup(-1, tiles, kTileColumns, kInner), tiles);
  }
  const Quantized weights = Quantize(GGML_TYPE_Q4_K, kInner, kRows, 31);
  const std::vector<float> x = Normal(32, static_cast<std::size_t>(kInner * kColumns));
  ggml_tensor* w = Place(ggml_new_tensor_2d(c(), GGML_TYPE_Q4_K, kInner, kRows), weights.bytes);
  kg::MarkRowPaddingReadable(w);
  ggml_tensor* input = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kInner, kColumns), x);
  const auto run = [&](int override_group) {
    kg::SetMmqColumnGroupOverride(override_group);
    ggml_tensor* product = Place(ggml_mul_mat(c(), w, input));
    Launched(kg::MulMatQ(launch(), product), "override " + std::to_string(override_group));
    kg::SetMmqColumnGroupOverride(0);
    return Download(product);
  };
  const std::vector<float> chosen = run(0);
  const std::vector<float> upstream = run(-1);
  const std::vector<float> forced = run(group);
  const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  };
  const bool custom_int8_mma = facts->int8_mma && facts->bf16_mma &&
                               facts->shared_mem_per_block_optin >= 96 * 1024 + 512;
  if (!custom_int8_mma) {
    EXPECT_TRUE(same(chosen, forced)) << "the launcher did not take group " << group;
    if (group < column_tiles) {
      EXPECT_FALSE(same(chosen, upstream)) << "group " << group << " ran upstream's order";
    } else {
      std::cout << "[ INFO ] this device's L2 holds the sweep: upstream's order\n";
      EXPECT_TRUE(same(chosen, upstream));
    }
  } else {
    ASSERT_EQ(chosen.size(), forced.size());
    float max_abs = 0.0F;
    for (std::size_t i = 0; i < chosen.size(); ++i) {
      max_abs = std::max(max_abs, std::abs(chosen[i] - forced[i]));
    }
    EXPECT_LE(max_abs, 1e-3F);
  }
}

// The rule (patch 0014's mmq_llmp_column_group_rule) at its edges: a GB10
// (24 MiB L2, 48 SMs) at K = 5,120 keeps upstream's order to 17 column
// tiles of Q8_1 activations (sweep 12,533,760 bytes, under half the L2) and
// takes groups of 48 / 3 = 16 from 18; FP4 activations (half the bytes)
// move the edge to 34 / 35 tiles. No L2, a product that is not dense, a
// share of the SMs under 2 tiles, or a share at least the column tiles keep
// upstream's order (ncols); the override replaces the rule.
TEST(GgmlMmqColumnGroup, TheRuleGroupsPastHalfTheL2InAThirdOfTheSms) {
  constexpr std::int64_t kL2 = 25165824;
  constexpr std::int64_t kQ8 = kg::kMmqQ81BytesPer128;
  constexpr std::int64_t kFp4 = 72;
  const auto rule = [](std::int64_t l2, int sms, int tiles, std::int64_t bytes, bool dense = true,
                       int override_group = 0) {
    return kg::MmqColumnGroupRule(l2, sms, tiles, 128, 5120, bytes, dense, override_group);
  };
  EXPECT_EQ(rule(kL2, 48, 16, kQ8), 16);
  EXPECT_EQ(rule(kL2, 48, 17, kQ8), 17);
  EXPECT_EQ(rule(kL2, 48, 18, kQ8), 16);
  EXPECT_EQ(rule(kL2, 48, 64, kQ8), 16);
  EXPECT_EQ(rule(kL2, 48, 34, kFp4), 34);
  EXPECT_EQ(rule(kL2, 48, 35, kFp4), 16);
  EXPECT_EQ(rule(0, 48, 64, kQ8), 64);
  EXPECT_EQ(rule(kL2, 48, 64, kQ8, false), 64);
  EXPECT_EQ(rule(kL2, 5, 64, kQ8), 64);  // 5 / 3 = 1 tile: upstream's order
  EXPECT_EQ(rule(kL2, 6, 64, kQ8), 2);
  EXPECT_EQ(rule(kL2, 132, 40, kQ8), 40);  // 44 >= 40 tiles: upstream's order
  EXPECT_EQ(rule(kL2, 132, 45, kQ8), 44);
  EXPECT_EQ(rule(6291456, 80, 27, kQ8), 26);  // an 80-SM, 6 MiB device: groups of 26
  EXPECT_EQ(rule(kL2, 48, 1, kQ8), 1);
  EXPECT_EQ(rule(kL2, 48, 17, kQ8, false, 3), 3);
  EXPECT_EQ(rule(kL2, 48, 64, kQ8, true, -1), 64);
}

// LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP's value: 0 is upstream's order (-1), N a
// group of N tiles, anything else nothing (the environment read aborts).
TEST(GgmlMmqDiagnostic, ColumnGroupValuesParseStrictly) {
  EXPECT_EQ(kg::ParseMmqColumnGroup("0"), -1);
  EXPECT_EQ(kg::ParseMmqColumnGroup("1"), 1);
  EXPECT_EQ(kg::ParseMmqColumnGroup("8"), 8);
  EXPECT_EQ(kg::ParseMmqColumnGroup("65535"), kg::kMaxMmqColumnGroup);
  for (const char* bad : {"", "O", "-1", "0x0", " 0", "0 ", "65536", "8k", "+8"}) {
    EXPECT_FALSE(kg::ParseMmqColumnGroup(bad).has_value()) << "'" << bad << "'";
  }
}

// Upstream's fused one-column gate/up/GLU MMVQ (stock's decode FFN) writes
// what the two products and the split GLU write, bit for bit, for Gemma's
// GeGLU and SwiGLU; it is refused where upstream does not fuse.
TEST_F(GgmlExtOpsTest, SharedPreparationKeepsOrdinaryScalarThroughEightMmvqAndChangedReplayExact) {
  // A non-512-aligned width requires authentic readable weight padding; the
  // original launch and the shared producer must agree on every padded byte.
  constexpr std::int64_t kWidth = 2304;
  constexpr std::array<std::int64_t, 3> kOutputs{128, 64, 64};
  for (const auto type :
       {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
        GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL}) {
    for (const std::int64_t columns : {1, 2, 3, 4, 5, 6, 7, 8}) {
      SCOPED_TRACE(std::format("{} C{}", ggml_type_name(type), columns));
      auto metadata = TensorArena::Create(32);
      ASSERT_TRUE(metadata);
      auto* context = metadata->context();
      auto first = Normal(194, static_cast<std::size_t>(kWidth * columns));
      auto changed = first;
      for (std::int64_t i = 0; i < kWidth; ++i)
        changed[static_cast<std::size_t>(i)] = -first[static_cast<std::size_t>(i)] + 0.25F;
      auto* x = Place(ggml_new_tensor_2d(context, GGML_TYPE_F32, kWidth, columns), first);
      kg::SharedQ8Inputs shared(context);
      const auto guarded = [&](ggml_tensor* tensor) {
        const auto bytes = ggml_nbytes(tensor);
        const auto address = Allocate(bytes + 256);
        TensorArena::Bind(tensor, address);
        EXPECT_EQ(cudaMemset(reinterpret_cast<void*>(address + bytes), 0xA5, 256), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        return tensor;
      };
      auto* q8 = guarded(shared.Get(x));
      ASSERT_EQ(shared.Get(x), q8);
      std::array<ggml_tensor*, 3> ordinary{}, candidate{}, consumed{}, weights{};
      std::array<std::vector<std::uint8_t>, 3> weight_bytes;
      for (std::size_t i = 0; i < kOutputs.size(); ++i) {
        const auto quant =
            Quantize(type, kWidth, kOutputs[i], 195U + static_cast<std::uint64_t>(i));
        auto* w = Place(ggml_new_tensor_2d(context, type, kWidth, kOutputs[i]), quant.bytes);
        kg::MarkRowPaddingReadable(w);
        weights[i] = w;
        weight_bytes[i] = quant.bytes;
        ordinary[i] = Place(ggml_mul_mat(context, w, x));
        candidate[i] =
            guarded(shared.Product(w, x, true, kg::DeviceChoicesOf(launch()).dense_mmvq_shape));
        ASSERT_EQ(kg::LlmpOpOf(candidate[i]), kg::LlmpOp::kMmvqPrepared);
        ASSERT_EQ(candidate[i]->src[1], q8);
        ASSERT_EQ(candidate[i]->src[2], x);
        consumed[i] = guarded(ggml_scale(context, candidate[i], 2.0F));
        const auto original_plan = kg::PlanMulMatVecQ(launch(), ordinary[i]);
        ASSERT_TRUE(original_plan);
        EXPECT_EQ(*original_plan, static_cast<std::uint64_t>(kg::Q8Bytes(kWidth, columns)));
        const auto plan = kg::PlanMmvqPrepared(launch(), candidate[i]);
        ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
        EXPECT_EQ(*plan, 0U);
      }
      const auto run = [&](auto& context) -> std::expected<void, KernelFailure> {
        if (auto r = kg::RunQuantizeQ8(context, q8); !r) return r;
        for (auto* product : candidate)
          if (auto r = kg::RunMmvqPrepared(context, product); !r) return r;
        // Consume the last signaled product first: its output must not be
        // read until the PDL wait observes all predecessor writes.
        for (auto at = consumed.rbegin(); at != consumed.rend(); ++at)
          if (auto r = kg::Scale(context, *at); !r) return r;
        return {};
      };
      std::array<std::vector<float>, 3> baseline;
      for (std::size_t i = 0; i < ordinary.size(); ++i) {
        ASSERT_TRUE(kg::MulMatVecQ(launch(), ordinary[i]));
        baseline[i] = Download(ordinary[i]);
      }
      ASSERT_TRUE(run(launch()));
      for (std::size_t i = 0; i < candidate.size(); ++i) {
        const auto got = Download(candidate[i]);
        ASSERT_EQ(got.size(), static_cast<std::size_t>(kOutputs[i] * columns));
        ASSERT_TRUE(std::ranges::all_of(got, [](float v) { return std::isfinite(v); }));
        EXPECT_EQ(got, baseline[i]);
        EXPECT_EQ(std::memcmp(got.data(), baseline[i].data(), got.size() * sizeof(float)), 0);
        const auto doubled = Download(consumed[i]);
        ASSERT_EQ(doubled.size(), got.size());
        for (std::size_t j = 0; j < got.size(); ++j) EXPECT_EQ(doubled[j], 2.0F * got[j]);
      }
      auto graph = launch().Capture(run);
      ASSERT_TRUE(graph);
      ASSERT_EQ(cudaMemcpy(x->data, changed.data(), ggml_nbytes(x), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::array<std::vector<float>, 3> expected;
      for (std::size_t i = 0; i < ordinary.size(); ++i) {
        ASSERT_TRUE(kg::MulMatVecQ(launch(), ordinary[i]));
        expected[i] = Download(ordinary[i]);
        ASSERT_NE(expected[i], baseline[i]);
        if (columns > 1)
          EXPECT_TRUE(std::equal(expected[i].begin() + kOutputs[i], expected[i].end(),
                                 baseline[i].begin() + kOutputs[i]));
      }
      ASSERT_EQ(cudaMemset(q8->data, 0xFF, ggml_nbytes(q8)), cudaSuccess);
      for (auto* output : candidate)
        ASSERT_EQ(cudaMemset(output->data, 0xFF, ggml_nbytes(output)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_TRUE(launch().Launch(*graph));
      for (std::size_t i = 0; i < candidate.size(); ++i) {
        const auto got = Download(candidate[i]);
        EXPECT_EQ(got, expected[i]);
        EXPECT_EQ(std::memcmp(got.data(), expected[i].data(), got.size() * sizeof(float)), 0);
        const auto doubled = Download(consumed[i]);
        ASSERT_EQ(doubled.size(), got.size());
        for (std::size_t j = 0; j < got.size(); ++j) EXPECT_EQ(doubled[j], 2.0F * got[j]);
      }
      EXPECT_EQ(Download(x), changed);
      for (std::size_t i = 0; i < weights.size(); ++i)
        EXPECT_EQ(Download<std::uint8_t>(weights[i]), weight_bytes[i]);
      for (const auto* tensor :
           {q8, candidate[0], candidate[1], candidate[2], consumed[0], consumed[1], consumed[2]}) {
        std::array<std::uint8_t, 256> guard{};
        ASSERT_EQ(cudaMemcpy(guard.data(),
                             static_cast<const std::byte*>(tensor->data) + ggml_nbytes(tensor),
                             guard.size(), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_TRUE(std::ranges::all_of(guard, [](auto v) { return v == 0xA5; }));
      }
      const auto output_before = Download(candidate[0]);
      const auto saved_op = weights[0]->op;
      weights[0]->op = GGML_OP_SCALE;
      EXPECT_FALSE(kg::RunMmvqPrepared(launch(), candidate[0]));
      weights[0]->op = saved_op;
      const auto saved_q8 = *q8;
      q8->nb[0] = 0;
      EXPECT_FALSE(kg::RunQuantizeQ8(launch(), q8));
      EXPECT_FALSE(kg::RunMmvqPrepared(launch(), candidate[0]));
      *q8 = saved_q8;
      auto refused = *candidate[0];
      refused.src[2] = candidate[1];
      EXPECT_FALSE(kg::RunMmvqPrepared(launch(), &refused));
      refused = *candidate[0];
      refused.data = q8->data;
      EXPECT_FALSE(kg::RunMmvqPrepared(launch(), &refused));
      refused = *candidate[0];
      refused.src[7] = x;
      EXPECT_FALSE(kg::RunMmvqPrepared(launch(), &refused));
      EXPECT_EQ(Download(candidate[0]), output_before);
    }
  }
}

TEST_F(GgmlExtOpsTest, FusedQuantizedGluEqualsItsProductsAndGlu) {
  constexpr std::int64_t kK = 5376;
  constexpr std::int64_t kOut = 512;
  for (const ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0}) {
    const Quantized gate_w = Quantize(type, kK, kOut, 21);
    const Quantized up_w = Quantize(type, kK, kOut, 22);
    for (const bool geglu : {true, false}) {
      const std::string what = std::string(ggml_type_name(type)) + (geglu ? " GeGLU" : " SwiGLU");
      ggml_tensor* wg = Place(ggml_new_tensor_2d(c(), type, kK, kOut), gate_w.bytes);
      ggml_tensor* wu = Place(ggml_new_tensor_2d(c(), type, kK, kOut), up_w.bytes);
      kg::MarkRowPaddingReadable(wg);
      kg::MarkRowPaddingReadable(wu);
      for (const std::int64_t columns : {1, 4, 33}) {
        ggml_tensor* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, columns),
                               Normal(23, static_cast<std::size_t>(kK * columns)));
        ggml_tensor* gate = Place(ggml_mul_mat(c(), wg, x));
        ggml_tensor* up = Place(ggml_mul_mat(c(), wu, x));
        ggml_tensor* glu =
            Place(geglu ? ggml_geglu_split(c(), gate, up) : ggml_swiglu_split(c(), gate, up));
        if (columns > 32) {
          EXPECT_FALSE(kg::MulMatVecQGluFusible(launch(), gate, up, glu)) << what;
          EXPECT_EQ(FailedCode(kg::MulMatVecQGlu(launch(), gate, up, glu)), KernelError::kRejected)
              << what;
          continue;
        }
        if (columns != 1) {
          EXPECT_TRUE(kg::MulMatVecQGluFusible(launch(), gate, up, glu)) << what;
          continue;
        }
        ASSERT_TRUE(kg::MulMatVecQGluFusible(launch(), gate, up, glu)) << what;
        Launched(kg::MulMatVecQ(launch(), gate), what + " gate");
        Launched(kg::MulMatVecQ(launch(), up), what + " up");
        Launched(geglu ? kg::GeGlu(launch(), glu) : kg::SwiGlu(launch(), glu), what + " GLU");
        const auto separate = Download(glu);
        Launched(kg::MulMatVecQGlu(launch(), gate, up, glu), what + " fused");
        const auto fused = Download(glu);
        ASSERT_EQ(fused.size(), separate.size());
        EXPECT_EQ(std::memcmp(fused.data(), separate.data(), fused.size() * sizeof(float)), 0)
            << what;
        // A different gate input is not the up product's: no fusion.
        ggml_tensor* other = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, 1),
                                   Normal(24, static_cast<std::size_t>(kK)));
        ggml_tensor* gate2 = Place(ggml_mul_mat(c(), wg, other));
        ggml_tensor* glu2 = Place(ggml_geglu_split(c(), gate2, up));
        EXPECT_FALSE(kg::MulMatVecQGluFusible(launch(), gate2, up, glu2)) << what;
      }
    }
  }
  EXPECT_FALSE(launch().faulted());
}

TEST_F(GgmlExtOpsTest, FusedMulMatQGluMatchesSeparateMmqAndGlu) {
  if (ComputeCapability() < 750) {
    GTEST_SKIP() << "fused MMQ GLU requires Turing+ MMA";
  }
  constexpr std::int64_t kK = 512;
  constexpr std::int64_t kOut = 512;
  constexpr std::int64_t kCols = 64;
  for (const ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
    const Quantized gate_w = Quantize(type, kK, kOut, 31);
    const Quantized up_w = Quantize(type, kK, kOut, 32);
    for (const bool geglu : {true, false}) {
      const std::string what =
          std::string(ggml_type_name(type)) + (geglu ? " MMQ GeGLU" : " MMQ SwiGLU");
      ggml_tensor* wg = Place(ggml_new_tensor_2d(c(), type, kK, kOut), gate_w.bytes);
      ggml_tensor* wu = Place(ggml_new_tensor_2d(c(), type, kK, kOut), up_w.bytes);
      ggml_tensor* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kCols),
                             Normal(33, static_cast<std::size_t>(kK * kCols)));
      ggml_tensor* gate = Place(ggml_mul_mat(c(), wg, x));
      ggml_tensor* up = Place(ggml_mul_mat(c(), wu, x));
      ggml_tensor* glu =
          Place(geglu ? ggml_geglu_split(c(), gate, up) : ggml_swiglu_split(c(), gate, up));
      ASSERT_TRUE(kg::MulMatQGluFusible(launch(), gate, up, glu)) << what;
      Launched(kg::MulMatQ(launch(), gate), what + " gate");
      Launched(kg::MulMatQ(launch(), up), what + " up");
      Launched(geglu ? kg::GeGlu(launch(), glu) : kg::SwiGlu(launch(), glu), what + " GLU");
      const auto separate = Download(glu);
      Launched(kg::MulMatQGlu(launch(), gate, up, glu), what + " fused");
      const auto fused = Download(glu);
      ASSERT_EQ(fused.size(), separate.size());
      float max_abs = 0.0F;
      for (std::size_t i = 0; i < fused.size(); ++i) {
        ASSERT_TRUE(std::isfinite(fused[i]) && std::isfinite(separate[i]))
            << what << " non-finite at i=" << i;
        max_abs = std::max(max_abs, std::abs(fused[i] - separate[i]));
      }
      EXPECT_LE(max_abs, 1e-4F) << what;
      // One column routes to MMVQ, not MMQ.
      ggml_tensor* x1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, 1),
                              Normal(34, static_cast<std::size_t>(kK)));
      ggml_tensor* gate1 = Place(ggml_mul_mat(c(), wg, x1));
      ggml_tensor* up1 = Place(ggml_mul_mat(c(), wu, x1));
      ggml_tensor* glu1 = Place(ggml_geglu_split(c(), gate1, up1));
      EXPECT_FALSE(kg::MulMatQGluFusible(launch(), gate1, up1, glu1)) << what;
    }
  }
  // Rows not divisible by 128 need fallback, which fused MMQ refuses.
  constexpr std::int64_t kOddOut = 192;
  const Quantized odd_g = Quantize(GGML_TYPE_Q8_0, kK, kOddOut, 35);
  const Quantized odd_u = Quantize(GGML_TYPE_Q8_0, kK, kOddOut, 36);
  ggml_tensor* wg = Place(ggml_new_tensor_2d(c(), GGML_TYPE_Q8_0, kK, kOddOut), odd_g.bytes);
  ggml_tensor* wu = Place(ggml_new_tensor_2d(c(), GGML_TYPE_Q8_0, kK, kOddOut), odd_u.bytes);
  ggml_tensor* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kCols),
                         Normal(37, static_cast<std::size_t>(kK * kCols)));
  ggml_tensor* gate = Place(ggml_mul_mat(c(), wg, x));
  ggml_tensor* up = Place(ggml_mul_mat(c(), wu, x));
  ggml_tensor* glu = Place(ggml_geglu_split(c(), gate, up));
  EXPECT_FALSE(kg::MulMatQGluFusible(launch(), gate, up, glu));
  EXPECT_EQ(FailedCode(kg::MulMatQGlu(launch(), gate, up, glu)), KernelError::kRejected);
  EXPECT_FALSE(launch().faulted());
}

TEST_F(GgmlExtOpsTest, FusedMulMatQAddMatchesSeparateMmqAndAdd) {
  constexpr std::int64_t kK = 512;
  for (const ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K}) {
    for (const std::int64_t out : {256, 192}) {  // aligned and fallback
      const Quantized w_q = Quantize(type, kK, out, 41);
      for (const std::int64_t cols : {16, 64, 160}) {  // stream-k + fixup + multi-tile
        for (const bool swapped : {false, true}) {
          const std::string what = std::string(ggml_type_name(type)) + " N=" + std::to_string(out) +
                                   " M=" + std::to_string(cols) + (swapped ? " rev" : "");
          ggml_tensor* w = Place(ggml_new_tensor_2d(c(), type, kK, out), w_q.bytes);
          ggml_tensor* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, cols),
                                 Normal(42, static_cast<std::size_t>(kK * cols)));
          ggml_tensor* res = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, out, cols),
                                   Normal(43, static_cast<std::size_t>(out * cols)));
          ggml_tensor* prod = Place(ggml_mul_mat(c(), w, x));
          ggml_tensor* add = Place(swapped ? ggml_add(c(), res, prod) : ggml_add(c(), prod, res));
          ASSERT_TRUE(kg::CheckMulMatQAdd(prod, add).has_value()) << what;
          Launched(kg::MulMatQ(launch(), prod), what + " mmq");
          Launched(kg::Add(launch(), add), what + " add");
          const auto separate = Download(add);
          Launched(kg::MulMatQAdd(launch(), prod, add), what + " fused");
          const auto fused = Download(add);
          ASSERT_EQ(fused.size(), separate.size());
          float max_abs = 0.0F;
          for (std::size_t i = 0; i < fused.size(); ++i) {
            ASSERT_TRUE(std::isfinite(fused[i]) && std::isfinite(separate[i])) << what;
            max_abs = std::max(max_abs, std::abs(fused[i] - separate[i]));
          }
          EXPECT_LE(max_abs, 1e-4F) << what;
        }
      }
    }
  }
  EXPECT_FALSE(launch().faulted());
}

TEST_F(GgmlExtOpsTest, FusedGluMulMatQMatchesSeparateGluAndMmq) {
  constexpr std::int64_t kK = 512;
  constexpr std::int64_t kOut = 256;
  constexpr std::int64_t kCols = 64;
  for (const ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K}) {
    const Quantized w_q = Quantize(type, kK, kOut, 51);
    for (const bool geglu : {false, true}) {
      for (const bool with_add : {false, true}) {
        const std::string what = std::string(ggml_type_name(type)) +
                                 (geglu ? " GeGLU" : " SwiGLU") + (with_add ? " +Add" : "");
        ggml_tensor* w = Place(ggml_new_tensor_2d(c(), type, kK, kOut), w_q.bytes);
        ggml_tensor* gate = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kCols),
                                  Normal(52, static_cast<std::size_t>(kK * kCols)));
        ggml_tensor* up = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kCols),
                                Normal(53, static_cast<std::size_t>(kK * kCols)));
        ggml_tensor* glu =
            Place(geglu ? ggml_geglu_split(c(), gate, up) : ggml_swiglu_split(c(), gate, up));
        ggml_tensor* prod = Place(ggml_mul_mat(c(), w, glu));
        ggml_tensor* res =
            with_add ? Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kOut, kCols),
                             Normal(54, static_cast<std::size_t>(kOut * kCols)))
                     : nullptr;
        ggml_tensor* add = with_add ? Place(ggml_add(c(), prod, res)) : nullptr;
        ASSERT_TRUE(kg::CheckGluMulMatQ(glu, prod, add).has_value()) << what;
        Launched(geglu ? kg::GeGlu(launch(), glu) : kg::SwiGlu(launch(), glu), what + " glu");
        Launched(kg::MulMatQ(launch(), prod), what + " mmq");
        if (with_add) {
          Launched(kg::Add(launch(), add), what + " add");
        }
        const auto separate = Download(with_add ? add : prod);
        Launched(kg::GluMulMatQ(launch(), glu, prod, add), what + " fused");
        const auto fused = Download(with_add ? add : prod);
        ASSERT_EQ(fused.size(), separate.size());
        float max_abs = 0.0F;
        for (std::size_t i = 0; i < fused.size(); ++i) {
          ASSERT_TRUE(std::isfinite(fused[i]) && std::isfinite(separate[i])) << what;
          max_abs = std::max(max_abs, std::abs(fused[i] - separate[i]));
        }
        // SwiGLU matches within 1e-4F; GeGLU uses fast-math tanhf whose 1-ULP
        // rounding difference before Q8_1 quantization can flip an isolated
        // roundf(x * d_inv) boundary (~1/127 * scale, ~2.5e-3F).
        EXPECT_LE(max_abs, geglu ? 1e-2F : 1e-4F) << what;
      }
    }
  }
  EXPECT_FALSE(launch().faulted());
}

TEST_F(GgmlExtOpsTest, FusedMulMatQGluQ8AndPrequantMatchesSeparate) {
  if (ComputeCapability() < 750) {
    GTEST_SKIP() << "fused MMQ GLU Q8_1 epilogue requires Turing+ MMA";
  }
  constexpr std::int64_t kK = 512;
  constexpr std::int64_t kInter = 512;
  constexpr std::int64_t kOut = 256;
  for (const ggml_type down_type :
       {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K}) {
    const ggml_type up_type = down_type == GGML_TYPE_Q2_K ? GGML_TYPE_Q4_K : down_type;
    const Quantized wg_q = Quantize(up_type, kK, kInter, 61);
    const Quantized wu_q = Quantize(up_type, kK, kInter, 62);
    const Quantized wd_q = Quantize(down_type, kInter, kOut, 63);
    for (const std::int64_t cols : {64, 160}) {
      for (const bool geglu : {false, true}) {
        for (const bool with_add : {false, true}) {
          const std::string what = std::string(ggml_type_name(down_type)) +
                                   " M=" + std::to_string(cols) + (geglu ? " GeGLU" : " SwiGLU") +
                                   (with_add ? " +Add" : "");
          ggml_tensor* wg = Place(ggml_new_tensor_2d(c(), up_type, kK, kInter), wg_q.bytes);
          ggml_tensor* wu = Place(ggml_new_tensor_2d(c(), up_type, kK, kInter), wu_q.bytes);
          ggml_tensor* wd = Place(ggml_new_tensor_2d(c(), down_type, kInter, kOut), wd_q.bytes);
          ggml_tensor* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, cols),
                                 Normal(64, static_cast<std::size_t>(kK * cols)));
          ggml_tensor* gate = Place(ggml_mul_mat(c(), wg, x));
          ggml_tensor* up = Place(ggml_mul_mat(c(), wu, x));
          ggml_tensor* glu =
              Place(geglu ? ggml_geglu_split(c(), gate, up) : ggml_swiglu_split(c(), gate, up));
          ggml_tensor* down = Place(ggml_mul_mat(c(), wd, glu));
          ggml_tensor* res =
              with_add ? Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kOut, cols),
                               Normal(65, static_cast<std::size_t>(kOut * cols)))
                       : nullptr;
          ggml_tensor* add = with_add ? Place(ggml_add(c(), down, res)) : nullptr;
          ASSERT_TRUE(kg::MulMatQGluQ8Fits(gate, up, glu, down)) << what;
          const int layout = kg::MulMatQGluQ8Layout(down);
          ASSERT_GE(layout, 0) << what;
          Launched(kg::MulMatQGlu(launch(), gate, up, glu), what + " sep_glu");
          Launched(kg::MulMatQ(launch(), down), what + " sep_down");
          if (with_add) {
            Launched(kg::Add(launch(), add), what + " sep_add");
          }
          const auto separate = Download(with_add ? add : down);
          Launched(kg::MulMatQGluQ8(launch(), gate, up, glu, layout), what + " fused_q8");
          Launched(kg::MulMatQPrequant(launch(), down, add), what + " prequant");
          const auto fused = Download(with_add ? add : down);
          ASSERT_EQ(fused.size(), separate.size());
          float max_abs = 0.0F;
          for (std::size_t i = 0; i < fused.size(); ++i) {
            ASSERT_TRUE(std::isfinite(fused[i]) && std::isfinite(separate[i])) << what;
            max_abs = std::max(max_abs, std::abs(fused[i] - separate[i]));
          }
          EXPECT_LE(max_abs, 1e-4F) << what;
        }
      }
    }
  }
  EXPECT_FALSE(launch().faulted());
}

TEST_F(GgmlExtOpsTest, ExpertProductsMatchTheReferenceAsUpstreamRoutesThem) {
  const int cc = ComputeCapability();
  // DeepSeek V4's MoE at small scale: 16 experts of 64 rows, 6 selected per
  // token. Gate and up (IQ2_XS) read each token's one activation row
  // (broadcast over the selected experts); down (IQ3_XXS and MXFP4) reads
  // one row per selected expert. MXFP4 also as gpt-oss's gate/up reads it:
  // broadcast at K = 2,880, so the MXFP8 packing takes its scatter
  // quantizer (one physical row per token, written to every selected slot).
  constexpr std::int64_t kExperts = 16;
  constexpr std::int64_t kUsed = 6;
  constexpr std::int64_t kOut = 64;
  struct Case {
    ggml_type type;
    std::int64_t k;
    bool broadcast;
  };
  const std::array<Case, 9> cases = {{{GGML_TYPE_Q4_1, 2816, true},
                                      {GGML_TYPE_Q5_0, 2816, true},
                                      {GGML_TYPE_Q5_1, 704, false},
                                      {GGML_TYPE_IQ2_XXS, 4096, true},
                                      {GGML_TYPE_Q2_K, 2048, false},
                                      {GGML_TYPE_IQ2_XS, 4096, true},
                                      {GGML_TYPE_IQ3_XXS, 2048, false},
                                      {GGML_TYPE_MXFP4, 2048, false},
                                      {GGML_TYPE_MXFP4, 2880, true}}};
  for (const Case& test : cases) {
    const Quantized weights = Quantize(test.type, test.k, kOut * kExperts, 21);
    for (const std::int64_t tokens : {1, 3, 40}) {
      for (const ggml_prec precision : SourcePrecisions(test.type)) {
        const std::string what = std::string(ggml_type_name(test.type)) + " experts x " +
                                 std::to_string(tokens) + (test.broadcast ? " (broadcast)" : "") +
                                 std::string(PrecisionLabel(precision));
        ggml_tensor* w =
            Place(ggml_new_tensor_3d(c(), test.type, test.k, kOut, kExperts), weights.bytes);
        kg::MarkRowPaddingReadable(w);
        const std::int64_t rows_in = test.broadcast ? 1 : kUsed;
        const std::vector<float> x =
            Normal(22, static_cast<std::size_t>(test.k * rows_in * tokens));
        ggml_tensor* input =
            Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, test.k, rows_in, tokens), x);
        // Distinct experts per token, as routing selects them.
        std::mt19937 random(static_cast<unsigned>(23 + tokens));
        std::vector<std::int32_t> ids;
        for (std::int64_t t = 0; t < tokens; ++t) {
          std::vector<std::int32_t> experts(kExperts);
          std::ranges::iota(experts, 0);
          std::shuffle(experts.begin(), experts.end(), random);
          ids.insert(ids.end(), experts.begin(), experts.begin() + kUsed);
        }
        ggml_tensor* id_tensor = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, tokens), ids);
        ggml_tensor* product = Place(ggml_mul_mat_id(c(), w, input, id_tensor));
        ASSERT_TRUE(ggml_prec_set_src(product, precision, 1));
        auto path = kg::SelectMulMatQ(launch(), product);
        ASSERT_TRUE(path.has_value()) << what << ": " << path.error().detail;
        EXPECT_EQ(*path, tokens <= 8 ? QuantMulMatPath::kVector : QuantMulMatPath::kTile) << what;
        Launched(*path == QuantMulMatPath::kVector ? kg::MulMatVecQ(launch(), product)
                                                   : kg::MulMatQ(launch(), product),
                 what);
        std::vector<double> want(static_cast<std::size_t>(kOut * kUsed * tokens));
        for (std::int64_t t = 0; t < tokens; ++t) {
          for (std::int64_t s = 0; s < kUsed; ++s) {
            const std::int64_t expert = ids[static_cast<std::size_t>((t * kUsed) + s)];
            const std::int64_t row_in = test.broadcast ? 0 : s;
            for (std::int64_t r = 0; r < kOut; ++r) {
              double sum = 0.0;
              for (std::int64_t i = 0; i < test.k; ++i) {
                const auto wi = static_cast<std::size_t>((((expert * kOut) + r) * test.k) + i);
                const auto xi = static_cast<std::size_t>((((t * rows_in) + row_in) * test.k) + i);
                sum += weights.values[wi] * x[xi];
              }
              want[static_cast<std::size_t>((((t * kUsed) + s) * kOut) + r)] = sum;
            }
          }
        }
        ExpectNmse(Download(product), want, QuantizedBound(test.type, *path, cc, precision), what);
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, ExpertProductsCoverSkewedRoutingAndEmptyExperts) {
  constexpr std::int64_t kExperts = 64;
  constexpr std::int64_t kUsed = 2;
  constexpr std::int64_t kOut = 128;
  constexpr std::int64_t kInner = 512;
  constexpr std::int64_t kTokens = 257;
  for (const ggml_type type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_K, GGML_TYPE_Q8_0}) {
    for (const bool broadcast : {true, false}) {
      const auto weights = Quantize(type, kInner, kOut * kExperts, 37);
      auto* w = Place(ggml_new_tensor_3d(c(), type, kInner, kOut, kExperts), weights.bytes);
      const std::int64_t rows_in = broadcast ? 1 : kUsed;
      const auto x = Normal(38, static_cast<std::size_t>(kInner * rows_in * kTokens));
      auto* input = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, rows_in, kTokens), x);
      std::vector<std::int32_t> ids;
      for (std::int64_t t = 0; t < kTokens; ++t) {
        ids.push_back(0);  // one expert has many full tiles and a partial tail
        ids.push_back(static_cast<std::int32_t>(1 + (t % 31)));  // others are empty
      }
      auto* id_tensor = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids);
      auto* product = Place(ggml_mul_mat_id(c(), w, input, id_tensor));
      const std::string what =
          std::string(ggml_type_name(type)) + (broadcast ? " broadcast" : " slots");
      Launched(kg::MulMatQ(launch(), product), what);
      std::vector<double> want(static_cast<std::size_t>(kOut * kUsed * kTokens));
      for (std::int64_t t = 0; t < kTokens; ++t) {
        for (std::int64_t s = 0; s < kUsed; ++s) {
          const auto expert = ids[static_cast<std::size_t>((t * kUsed) + s)];
          for (std::int64_t r = 0; r < kOut; ++r) {
            double sum = 0;
            for (std::int64_t i = 0; i < kInner; ++i) {
              sum +=
                  weights.values[static_cast<std::size_t>((((expert * kOut) + r) * kInner) + i)] *
                  x[static_cast<std::size_t>((((t * rows_in) + (broadcast ? 0 : s)) * kInner) + i)];
            }
            want[static_cast<std::size_t>((((t * kUsed) + s) * kOut) + r)] = sum;
          }
        }
      }
      ExpectNmse(Download(product), want, kMulMatNmse, what);
    }
  }
}

// Expert (ids) tile products take upstream's expert tile list in column
// groups of about one expert's entries (third_party/patches/ggml/0016): every
// output tile is still written once (the output starts as NaN) and each
// tile's arithmetic is unchanged, so with whole-tile launches (asserted: no
// stream-k fixup on this device) the bits are upstream's order's. One expert
// holds 600 of the 1,200 routed rows, the others about 19 each; an expert's
// mean share (19 columns) picks J = 24.
// Against the FP64 product of GGML's own dequantized weights, for Q4_K, Q8_0
// and MXFP4 under each activation packing it takes.
TEST_F(GgmlExtOpsTest, ExpertTileProductsInOneExpertGroupsKeepUpstreamsBits) {
  const int cc = ComputeCapability();
  constexpr std::int64_t kExperts = 16;
  constexpr std::int64_t kUsed = 2;
  constexpr std::int64_t kOut = 640;
  constexpr std::int64_t kInner = 256;
  constexpr std::int64_t kTokens = 2048;
  // 4,096 routed rows across 16 experts: upstream's mean share (256 -> 2 tiles
  // at J=128 vs 3 at J=112) and ExpertColumnsOpt's skew-headroom share
  // (256 + 128 = 384 -> 3 tiles at J=128 vs 4 at J=112) both pick J = 128 on
  // Ampere and Blackwell, giving 32 seam entries + 16 experts = 48 column
  // tiles (kExpertTiles = MmqExpertTiles(48, 16) = 2) and 5 x 48 = 240 tiles
  // (100% wave efficiency on both 48-SM GB10 and 80-SM RTX 3080 Ti, so every
  // arm is non-split and shares the exact same J = 128 tile geometry).
  constexpr int kExpertTiles = 2;
  ASSERT_EQ(kg::MmqExpertTiles(48, kExperts), kExpertTiles);
  struct Restore {
    ~Restore() { kg::SetMmqColumnGroupOverride(0); }
  } restore;
  std::vector<std::int32_t> ids;
  for (std::int64_t t = 0; t < kTokens; ++t) {
    ids.push_back(0);
    ids.push_back(static_cast<std::int32_t>(1 + (t % (kExperts - 1))));
  }
  const auto x = Normal(41, static_cast<std::size_t>(kInner * kUsed * kTokens));
  for (const ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
    const auto weights = Quantize(type, kInner, kOut * kExperts, 42);
    std::vector<double> want(static_cast<std::size_t>(kOut * kUsed * kTokens));
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t s = 0; s < kUsed; ++s) {
        const auto expert = ids[static_cast<std::size_t>((t * kUsed) + s)];
        for (std::int64_t r = 0; r < kOut; ++r) {
          double sum = 0;
          for (std::int64_t i = 0; i < kInner; ++i) {
            sum += weights.values[static_cast<std::size_t>((((expert * kOut) + r) * kInner) + i)] *
                   x[static_cast<std::size_t>((((t * kUsed) + s) * kInner) + i)];
          }
          want[static_cast<std::size_t>((((t * kUsed) + s) * kOut) + r)] = sum;
        }
      }
    }
    const std::vector<float> nan(want.size(), std::numeric_limits<float>::quiet_NaN());
    for (const ggml_prec precision : SourcePrecisions(type)) {
      const std::string what =
          std::string(ggml_type_name(type)) + std::string(PrecisionLabel(precision));
      const auto run = [&](int group, const std::string& arm) {
        kg::SetMmqColumnGroupOverride(group);
        auto* w = Place(ggml_new_tensor_3d(c(), type, kInner, kOut, kExperts), weights.bytes);
        kg::MarkRowPaddingReadable(w);
        auto* input = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, kUsed, kTokens), x);
        auto* route = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids);
        auto* product = Place(ggml_mul_mat_id(c(), w, input, route), nan);
        EXPECT_TRUE(ggml_prec_set_src(product, precision, 1)) << what;
        auto path = kg::SelectMulMatQ(launch(), product);
        EXPECT_TRUE(path.has_value() && *path == QuantMulMatPath::kTile) << what << " " << arm;
        const auto fixup = kg::MulMatQStreamKFixupBytes(launch(), product);
        EXPECT_TRUE(fixup.has_value() && *fixup == 0) << what << " " << arm << ": a split launch";
        Launched(kg::MulMatQ(launch(), product), what + " " + arm);
        std::vector<float> got = Download(product);
        ExpectNmse(got, want, QuantizedBound(type, QuantMulMatPath::kTile, cc, precision),
                   what + " " + arm);
        kg::SetMmqColumnGroupOverride(0);
        return got;
      };
      const std::vector<float> upstream = run(-1, "upstream");
      const std::vector<float> chosen = run(0, "launcher's choice");
      const std::vector<float> forced = run(kExpertTiles, "one expert's tiles, forced");
      const std::vector<float> three = run(3, "groups of 3");
      ASSERT_EQ(chosen.size(), upstream.size());
      const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
      };
      // GGML's column-group ordering (override != 0) preserves upstream's exact bits.
      EXPECT_TRUE(same(forced, upstream)) << what << ": a tile's bits changed with the order";
      EXPECT_TRUE(same(three, upstream)) << what;
      // When CanUseQ4KQ80Int8Mma is eligible (kInt8Mma + kBf16Mma + smpbo >= 96 KiB + 512 B),
      // override == 0 dispatches Q4_K/Q8_0 to the INT8 MMA kernel, whose K-reduction order
      // differs from GGML MMQ.
      const auto facts = llmp::providers::QueryDeviceFacts(launch().device());
      const bool custom_int8_mma = facts.has_value() && facts->int8_mma && facts->bf16_mma &&
                                   facts->shared_mem_per_block_optin >= 96 * 1024 + 512;
      if (custom_int8_mma && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q8_0)) {
        const std::vector<double> upstream_f64(upstream.begin(), upstream.end());
        ExpectNmse(chosen, upstream_f64, 1e-6, what + " chosen (INT8 MMA) vs upstream (GGML MMQ)");
      } else {
        EXPECT_TRUE(same(chosen, upstream)) << what << ": a tile's bits changed with the order";
        EXPECT_TRUE(same(chosen, forced)) << what;
      }
    }
  }
  EXPECT_FALSE(launch().faulted());
}

// The same order on a split launch over upstream's tile list: 8 experts,
// N 640, 1,024 tokens with expert 0 on every token (2,048 routed rows, an
// expert's mean share 256, so J = 128): 16 seam entries plus 8, and five row
// tiles give 5 x 24 = 120 tiles, 83% of three 48-SM waves on a GB10 and 75%
// of two 80-SM waves on an RTX 3080 Ti, so stream-k splits tiles across
// blocks and runs the fixup on both (asserted for every arm). Split points
// move with the order, so each order is checked against the FP64 product
// (NaN-initialized output: every tile written). The launcher's choice must
// equal the forced group of MmqExpertTiles(24, 8) = 2 bit for bit (the same
// group gives the same blocks, splits and fixup) and, under the Q8_1 and
// MXFP8 packings, differ from upstream's order and from groups of one, which
// split other tiles: that pins the launcher's argument. (The FP4-activation
// packing's K iterations are 512 values, two a tile here, and its split
// sums were measured equal in every order, so it does not discriminate.)
TEST_F(GgmlExtOpsTest, SplitExpertTileProductsInOneExpertGroupsMatchTheReference) {
  const int cc = ComputeCapability();
  constexpr std::int64_t kExperts = 8;
  constexpr std::int64_t kUsed = 2;
  constexpr std::int64_t kOut = 640;
  constexpr std::int64_t kInner = 1024;
  constexpr std::int64_t kTokens = 1024;
  constexpr int kExpertTiles = 2;  // MmqExpertTiles(24, 8)
  ASSERT_EQ(kg::MmqExpertTiles(24, kExperts), kExpertTiles);
  struct Restore {
    ~Restore() { kg::SetMmqColumnGroupOverride(0); }
  } restore;
  std::vector<std::int32_t> ids;
  for (std::int64_t t = 0; t < kTokens; ++t) {
    ids.push_back(0);
    ids.push_back(static_cast<std::int32_t>(1 + (t % (kExperts - 1))));
  }
  const auto x = Normal(51, static_cast<std::size_t>(kInner * kUsed * kTokens));
  for (const ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
    const auto weights = Quantize(type, kInner, kOut * kExperts, 52);
    std::vector<double> want(static_cast<std::size_t>(kOut * kUsed * kTokens));
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t s = 0; s < kUsed; ++s) {
        const auto expert = ids[static_cast<std::size_t>((t * kUsed) + s)];
        for (std::int64_t r = 0; r < kOut; ++r) {
          double sum = 0;
          for (std::int64_t i = 0; i < kInner; ++i) {
            sum += weights.values[static_cast<std::size_t>((((expert * kOut) + r) * kInner) + i)] *
                   x[static_cast<std::size_t>((((t * kUsed) + s) * kInner) + i)];
          }
          want[static_cast<std::size_t>((((t * kUsed) + s) * kOut) + r)] = sum;
        }
      }
    }
    const std::vector<float> nan(want.size(), std::numeric_limits<float>::quiet_NaN());
    for (const ggml_prec precision : SourcePrecisions(type)) {
      const std::string what =
          std::string(ggml_type_name(type)) + std::string(PrecisionLabel(precision));
      const bool custom_mxfp4_f8 =
          type == GGML_TYPE_MXFP4 && precision == GGML_PREC_F8 && cc >= 1200;
      const auto run = [&](int group, const std::string& arm) {
        kg::SetMmqColumnGroupOverride(group);
        auto* w = Place(ggml_new_tensor_3d(c(), type, kInner, kOut, kExperts), weights.bytes);
        kg::MarkRowPaddingReadable(w);
        auto* input = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, kUsed, kTokens), x);
        auto* route = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids);
        auto* product = Place(ggml_mul_mat_id(c(), w, input, route), nan);
        EXPECT_TRUE(ggml_prec_set_src(product, precision, 1)) << what;
        auto path = kg::SelectMulMatQ(launch(), product);
        EXPECT_TRUE(path.has_value() && *path == QuantMulMatPath::kTile) << what << " " << arm;
        const auto fixup = kg::MulMatQStreamKFixupBytes(launch(), product);
        if (custom_mxfp4_f8 && group == 0) {
          EXPECT_TRUE(fixup.has_value() && *fixup == 0)
              << what << " " << arm << ": custom MXFP4xMXFP8 kernel needs no stream-k fixup";
        } else {
          EXPECT_TRUE(fixup.has_value() && *fixup > 0) << what << " " << arm << ": no stream-k split";
        }
        Launched(kg::MulMatQ(launch(), product), what + " " + arm);
        std::vector<float> got = Download(product);
        ExpectNmse(got, want, QuantizedBound(type, QuantMulMatPath::kTile, cc, precision),
                   what + " " + arm);
        kg::SetMmqColumnGroupOverride(0);
        return got;
      };
      const std::vector<float> chosen = run(0, "launcher's choice");
      const std::vector<float> forced = run(kExpertTiles, "one expert's tiles, forced");
      const std::vector<float> upstream = run(-1, "upstream");
      const std::vector<float> one = run(1, "groups of 1");
      ASSERT_EQ(chosen.size(), forced.size());
      const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
      };
      const auto facts = llmp::providers::QueryDeviceFacts(launch().device());
      const bool custom_int8_mma_q4k_q80 =
          facts.has_value() && facts->int8_mma && facts->bf16_mma &&
          facts->shared_mem_per_block_optin >= 96 * 1024 + 512 &&
          (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q8_0);
      if (!custom_mxfp4_f8 && !custom_int8_mma_q4k_q80) {
        EXPECT_TRUE(same(chosen, forced)) << what << ": the launcher did not take its expert group";
        if (precision != GGML_PREC_Q4) {
          EXPECT_FALSE(same(chosen, upstream)) << what << ": the launch did not split differently";
          EXPECT_FALSE(same(chosen, one)) << what << ": the launch did not split differently";
        }
      }
    }
  }
  EXPECT_FALSE(launch().faulted());
}

TEST_F(GgmlExtOpsTest, BlackwellQ4KQ80Int8MmaMatchesReferenceAndTailShapes) {
  const int cc = ComputeCapability();
  struct Restore {
    ~Restore() { kg::SetMmqColumnGroupOverride(0); }
  } restore;

  // 1. Dense Q4_K and Q8_0 with tail M, tail N, and non-128 K (for Q8_0).
  struct DenseCase {
    ggml_type type;
    std::int64_t k;
    std::int64_t n;
    std::int64_t m;
  };
  const std::vector<DenseCase> dense_cases = {
      {GGML_TYPE_Q4_K, 256, 137, 131},
      {GGML_TYPE_Q4_K, 512, 192, 259},
      {GGML_TYPE_Q8_0, 288, 137, 3075},
      {GGML_TYPE_Q8_0, 512, 192, 3100},
  };
  for (const auto& tc : dense_cases) {
    const std::string what = std::string(ggml_type_name(tc.type)) + " K=" + std::to_string(tc.k) +
                             " N=" + std::to_string(tc.n) + " M=" + std::to_string(tc.m);
    const auto w_q = Quantize(tc.type, tc.k, tc.n, 61);
    const auto x = Normal(62, static_cast<std::size_t>(tc.k * tc.m));
    std::vector<double> want(static_cast<std::size_t>(tc.n * tc.m));
    for (std::int64_t col = 0; col < tc.m; ++col) {
      for (std::int64_t row = 0; row < tc.n; ++row) {
        double sum = 0.0;
        for (std::int64_t i = 0; i < tc.k; ++i) {
          sum += w_q.values[static_cast<std::size_t>(row * tc.k + i)] *
                 x[static_cast<std::size_t>(col * tc.k + i)];
        }
        want[static_cast<std::size_t>(col * tc.n + row)] = sum;
      }
    }
    const std::vector<float> nan(want.size(), std::numeric_limits<float>::quiet_NaN());
    auto* w = Place(ggml_new_tensor_2d(c(), tc.type, tc.k, tc.n), w_q.bytes);
    kg::MarkRowPaddingReadable(w);
    auto* inp = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.k, tc.m), x);
    auto* out = Place(ggml_mul_mat(c(), w, inp), nan);

    kg::SetMmqColumnGroupOverride(0);
    Launched(kg::MulMatQ(launch(), out), what + " mma");
    const auto got = Download(out);
    ExpectNmse(got, want, QuantizedBound(tc.type, QuantMulMatPath::kTile, cc, GGML_PREC_Q8),
               what + " mma");

    kg::SetMmqColumnGroupOverride(-1);
    auto* out_ref = Place(ggml_mul_mat(c(), w, inp), nan);
    Launched(kg::MulMatQ(launch(), out_ref), what + " upstream");
    const auto ref = Download(out_ref);
    kg::SetMmqColumnGroupOverride(0);
    ASSERT_EQ(got.size(), ref.size());
    float max_abs = 0.0F;
    for (std::size_t i = 0; i < got.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got[i]) && std::isfinite(ref[i])) << what;
      max_abs = std::max(max_abs, std::abs(got[i] - ref[i]));
    }
    EXPECT_LE(max_abs, 1e-3F) << what;
  }

  // 2. Dense fused MulMatQAdd and MulMatQGlu / MulMatQGluQ8 at tail M=259.
  for (const ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
    constexpr std::int64_t kK = 512;
    constexpr std::int64_t kOut = 256;
    constexpr std::int64_t kM = 259;
    const std::string what = std::string(ggml_type_name(type)) + " fused tail M=259";
    const auto wg_q = Quantize(type, kK, kOut, 71);
    const auto wu_q = Quantize(type, kK, kOut, 72);
    const auto x = Normal(73, static_cast<std::size_t>(kK * kM));
    const auto res = Normal(74, static_cast<std::size_t>(kOut * kM));
    auto* wg = Place(ggml_new_tensor_2d(c(), type, kK, kOut), wg_q.bytes);
    auto* wu = Place(ggml_new_tensor_2d(c(), type, kK, kOut), wu_q.bytes);
    auto* inp = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kM), x);
    auto* residual = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kOut, kM), res);
    auto* gate = Place(ggml_mul_mat(c(), wg, inp));
    auto* up = Place(ggml_mul_mat(c(), wu, inp));
    auto* add = Place(ggml_add(c(), up, residual));
    auto* glu = Place(ggml_swiglu_split(c(), gate, up));

    kg::SetMmqColumnGroupOverride(0);
    Launched(kg::MulMatQAdd(launch(), up, add), what + " add mma");
    const auto got_add = Download(add);
    kg::SetMmqColumnGroupOverride(-1);
    Launched(kg::MulMatQAdd(launch(), up, add), what + " add ref");
    const auto ref_add = Download(add);
    float max_add = 0.0F;
    for (std::size_t i = 0; i < got_add.size(); ++i) {
      max_add = std::max(max_add, std::abs(got_add[i] - ref_add[i]));
    }
    EXPECT_LE(max_add, 1e-3F) << what << " add";

    kg::SetMmqColumnGroupOverride(0);
    Launched(kg::MulMatQGlu(launch(), gate, up, glu), what + " glu mma");
    const auto got_glu = Download(glu);
    kg::SetMmqColumnGroupOverride(-1);
    Launched(kg::MulMatQGlu(launch(), gate, up, glu), what + " glu ref");
    const auto ref_glu = Download(glu);
    kg::SetMmqColumnGroupOverride(0);
    float max_glu = 0.0F;
    for (std::size_t i = 0; i < got_glu.size(); ++i) {
      max_glu = std::max(max_glu, std::abs(got_glu[i] - ref_glu[i]));
    }
    EXPECT_LE(max_glu, 1e-3F) << what << " glu";
  }

  // 3. Routed MoE Q4_K and Q8_0 with high M_e (J_best >= 64) and tail N.
  constexpr std::int64_t kExperts = 4;
  constexpr std::int64_t kUsed = 2;
  constexpr std::int64_t kTokens = 140;  // mean M_e = 70 -> J_best = 64
  constexpr std::int64_t kMoeOut = 137;
  std::vector<std::int32_t> ids;
  ids.reserve(static_cast<std::size_t>(kTokens * kUsed));
  for (std::int64_t t = 0; t < kTokens; ++t) {
    ids.push_back(static_cast<std::int32_t>(t % kExperts));
    ids.push_back(static_cast<std::int32_t>((t + 1) % kExperts));
  }
  for (const auto [type, k_inner] :
       std::array<std::pair<ggml_type, std::int64_t>, 2>{{{GGML_TYPE_Q4_K, 256},
                                                          {GGML_TYPE_Q8_0, 288}}}) {
    const std::string what = std::string(ggml_type_name(type)) + " MoE tail";
    const auto weights = Quantize(type, k_inner, kMoeOut * kExperts, 81);
    const auto x = Normal(82, static_cast<std::size_t>(k_inner * kUsed * kTokens));
    std::vector<double> want(static_cast<std::size_t>(kMoeOut * kUsed * kTokens));
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t s = 0; s < kUsed; ++s) {
        const auto expert = ids[static_cast<std::size_t>(t * kUsed + s)];
        for (std::int64_t r = 0; r < kMoeOut; ++r) {
          double sum = 0.0;
          for (std::int64_t i = 0; i < k_inner; ++i) {
            sum += weights.values[static_cast<std::size_t>(((expert * kMoeOut + r) * k_inner) + i)] *
                   x[static_cast<std::size_t>(((t * kUsed + s) * k_inner) + i)];
          }
          want[static_cast<std::size_t>((t * kUsed + s) * kMoeOut + r)] = sum;
        }
      }
    }
    const std::vector<float> nan(want.size(), std::numeric_limits<float>::quiet_NaN());
    auto* w = Place(ggml_new_tensor_3d(c(), type, k_inner, kMoeOut, kExperts), weights.bytes);
    kg::MarkRowPaddingReadable(w);
    auto* inp = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, k_inner, kUsed, kTokens), x);
    auto* route = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids);
    auto* prod = Place(ggml_mul_mat_id(c(), w, inp, route), nan);
    kg::SetMmqColumnGroupOverride(0);
    Launched(kg::MulMatQ(launch(), prod), what);
    const auto got = Download(prod);
    ExpectNmse(got, want, QuantizedBound(type, QuantMulMatPath::kTile, cc, GGML_PREC_Q8), what);
  }
  EXPECT_FALSE(launch().faulted());
}

// Patch 0016's expert rule: about one expert's list entries per group,
// upstream's order when that is every tile or unknown, and the override
// replaces it. The group is the seam entries' mean per expert, rounded up.
TEST(GgmlMmqColumnGroup, TheExpertRuleTakesOneExpertsTilesPerGroup) {
  EXPECT_EQ(kg::MmqExpertTiles(24, 8), 2);     // 16 seams over 8 experts
  EXPECT_EQ(kg::MmqExpertTiles(25, 8), 3);     // 17 seams: rounded up
  EXPECT_EQ(kg::MmqExpertTiles(114, 64), 1);   // fewer seams than experts
  EXPECT_EQ(kg::MmqExpertTiles(8, 8), 1);      // no seams
  EXPECT_EQ(kg::MmqExpertTiles(256, 128), 1);  // gpt-oss-120b at 4,096 tokens, J 128
  EXPECT_EQ(kg::MmqExpertColumnGroupRule(32, 32 * 128, 0), 32);
  EXPECT_EQ(kg::MmqExpertColumnGroupRule(1, 128, 0), 1);
  EXPECT_EQ(kg::MmqExpertColumnGroupRule(4, 4, 0), 4);    // one expert: upstream's order
  EXPECT_EQ(kg::MmqExpertColumnGroupRule(0, 64, 0), 64);  // unknown: upstream's order
  EXPECT_EQ(kg::MmqExpertColumnGroupRule(32, 4096, 3), 3);
  EXPECT_EQ(kg::MmqExpertColumnGroupRule(32, 4096, -1), 4096);
}

TEST_F(GgmlExtOpsTest, PairedExpertPreparationMatchesSeparateProductsExactly) {
  constexpr std::int64_t kInner = 512;
  constexpr std::int64_t kOut = 128;
  constexpr std::int64_t kExperts = 64;
  constexpr std::int64_t kUsed = 2;
  constexpr std::int64_t kTokens = 257;
  for (const auto type : kg::QuantizedWeightTypes()) {
    if (type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4) {
      continue;
    }
    for (const bool broadcast : {true, false}) {
      std::array<ggml_tensor*, 2> weights{};
      for (std::size_t wi = 0; wi < weights.size(); ++wi) {
        auto quantized = Quantize(type, kInner, kOut * kExperts, static_cast<unsigned>(51 + wi));
        auto* w = ggml_new_tensor_3d(c(), type, kInner, kOut, kExperts);
        const std::size_t slice = w->nb[2];
        const std::size_t unit = std::lcm(ggml_type_size(type), std::size_t{256});
        ASSERT_NE(unit, 0U);
        const std::size_t stride = ((slice + (3000 * wi) + unit - 1) / unit) * unit;
        w->nb[2] = stride;
        w->nb[3] = stride * kExperts;
        std::vector<std::uint8_t> padded(ggml_nbytes(w), 0xAB);
        for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
          std::memcpy(padded.data() + (e * stride), quantized.bytes.data() + (e * slice), slice);
        }
        weights[wi] = Place(w, padded);
      }
      const auto slots = broadcast ? 1 : kUsed;
      auto* input = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, slots, kTokens),
                          Normal(53, static_cast<std::size_t>(kInner * slots * kTokens)));
      std::vector<std::int32_t> ids;
      for (std::int64_t t = 0; t < kTokens; ++t) {
        ids.push_back(0);
        ids.push_back(static_cast<std::int32_t>(1 + (t % 7)));
      }
      auto* routing = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids);
      auto* first = Place(ggml_mul_mat_id(c(), weights[0], input, routing));
      auto* second = Place(ggml_mul_mat_id(c(), weights[1], input, routing));
      const std::string what =
          std::string(ggml_type_name(type)) + (broadcast ? " broadcast" : " slots");
      Launched(kg::MulMatQ(launch(), first), what);
      const auto want_first = Download(first);
      Launched(kg::MulMatQ(launch(), second), what);
      const auto want_second = Download(second);
      // Compact tiles use a full-K reduction; an ordinary low-efficiency
      // grid can instead split K and add its fixup. Bound only that
      // reduction movement tightly, before target comparisons.
      constexpr double kCompactNmse = 1e-10;
      const std::vector<double> compact_want_first(want_first.begin(), want_first.end());
      const std::vector<double> compact_want_second(want_second.begin(), want_second.end());
      const auto compact_scratch = kg::PlanMulMatIdQCompact(launch(), first);
      ASSERT_TRUE(compact_scratch.has_value()) << what << ": " << compact_scratch.error().detail;
      ASSERT_EQ(cudaMemset(first->data, 0xFF, ggml_nbytes(first)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      launch().ResetScratchPeak();
      Launched(kg::MulMatIdQCompact(launch(), first), what);
      EXPECT_LE(launch().scratch_peak().value(), *compact_scratch);
      ExpectNmse(Download(first), compact_want_first, kCompactNmse, what);
      const auto scratch = kg::PlanMulMatIdQPair(launch(), first, second);
      ASSERT_TRUE(scratch.has_value()) << what << ": " << scratch.error().detail;
      ASSERT_EQ(cudaMemset(first->data, 0xFF, ggml_nbytes(first)), cudaSuccess);
      ASSERT_EQ(cudaMemset(second->data, 0xFF, ggml_nbytes(second)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      launch().ResetScratchPeak();
      Launched(kg::MulMatIdQPair(launch(), first, second), what);
      EXPECT_LE(launch().scratch_peak().value(), *scratch);
      EXPECT_EQ(Download(first), want_first) << what;
      EXPECT_EQ(Download(second), want_second) << what;
      const auto compact_pair_scratch = kg::PlanMulMatIdQPair(launch(), first, second, true);
      ASSERT_TRUE(compact_pair_scratch.has_value())
          << what << ": " << compact_pair_scratch.error().detail;
      ASSERT_EQ(cudaMemset(first->data, 0xFF, ggml_nbytes(first)), cudaSuccess);
      ASSERT_EQ(cudaMemset(second->data, 0xFF, ggml_nbytes(second)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      launch().ResetScratchPeak();
      Launched(kg::MulMatIdQPair(launch(), first, second, true), what);
      EXPECT_LE(launch().scratch_peak().value(), *compact_pair_scratch);
      // Compact pair for Q2_K broadcast selects J=64 (GluPair), which on GB10
      // dispatches to Q2KInt8MmaKernel (exact INT32 sub-block scales + FP32
      // dmin*m) while the separate MulMatQ reference at J<32 uses legacy MMQ
      // (which rounds Q2_K sub-block d*sc and dmin*m to FP16 in SMEM).
      const double pair_compact_nmse =
          (type == GGML_TYPE_Q2_K && broadcast) ? 2e-6 : kCompactNmse;
      ExpectNmse(Download(first), compact_want_first, pair_compact_nmse, what);
      ExpectNmse(Download(second), compact_want_second, pair_compact_nmse, what);
      const auto enc = format::EncodingOfGgmlType(ggml_type_name(type));
      if (!enc) continue;
      const auto w_layout =
          *enc == Encoding::kNvfp4 ? format::Layout::kGgmlNvfp4Blocks : format::Layout::kGgmlBlocks;
      const format::TensorFormat w_fmt{
          .encoding = *enc,
          .layout = w_layout,
          .shape =
              ir::ShapeOf({static_cast<std::uint64_t>(kInner), static_cast<std::uint64_t>(kOut),
                           static_cast<std::uint64_t>(kExperts)})};
      ir::Builder b;
      b.SetOwner(0);
      const ir::WeightRef ref1{.layer = 0, .expert_array = true};
      const ir::WeightRef ref2{.layer = 1, .expert_array = true};
      const auto w1 = b.Weight(w_fmt, ref1);
      const auto w2 = b.Weight(w_fmt, ref2);
      const auto x_in =
          b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({static_cast<std::uint64_t>(kInner),
                                                         static_cast<std::uint64_t>(slots),
                                                         static_cast<std::uint64_t>(kTokens)})));
      const auto ids_in = b.Input(ir::Dense(
          Encoding::kI32,
          ir::ShapeOf({static_cast<std::uint64_t>(kUsed), static_cast<std::uint64_t>(kTokens)})));
      const auto prod1 = b.MatMulId(w1, x_in, ids_in);
      const auto prod2 = b.MatMulId(w2, x_in, ids_in);
      b.Output(prod1);
      b.Output(prod2);
      auto g = std::move(b).Finish();
      ASSERT_TRUE(g) << g.error().detail;
      const auto registry = llmp::execution::Registry::Create(kg::Implementations()).value();
      const pl::DeviceFacts facts{
          .device_class = "sm_121", .arch = 121, .features = llmp::execution::kBf16Mma};
      const pl::StepShape shape{.segments = {{.rows = static_cast<std::uint32_t>(kTokens)}}};
      const auto all_off = []() {
        pl::ProductPolicy p{};
        p.compact_experts = false;
        p.dense_pair = false;
        p.pair_experts = false;
        p.pair_glu = false;
        p.pair_glu_q8 = false;
        p.d2r_experts = false;
        p.vector_floats = false;
        return p;
      };
      const auto make_plan = [&](pl::ProductPolicy products) {
        pl::Policy policy{};
        products.compact_expert_min_rows = 1;
        policy.products = products;
        return pl::Plan(g->Clone(), registry, facts, policy, {.shape = &shape});
      };
      const std::vector<co::StepWeight> step_weights{
          {.tensor = w1, .ref = ref1, .parts = {{"w1", format::PartRole::kData}}},
          {.tensor = w2, .ref = ref2, .parts = {{"w2", format::PartRole::kData}}}};
      const co::GraphBuildIO io{*g, g->inputs(), g->outputs(), step_weights};
      const kn::Addresses addresses{};

      auto choices = kg::DeviceChoicesOf(launch());
      auto plan = make_plan(all_off());
      ASSERT_TRUE(plan);
      const auto primitive = kg::LowerStep({*plan, io, addresses}, registry, choices);
      ASSERT_TRUE(primitive.has_value()) << what << ": " << primitive.error().detail;
      ASSERT_EQ(primitive->plan.steps.size(), 2U);
      EXPECT_EQ(primitive->plan.steps[0].implementation, kg::kMulMatIdQ);
      EXPECT_EQ(primitive->plan.steps[1].implementation, kg::kMulMatIdQ);

      auto p_pair = all_off();
      p_pair.pair_experts = true;
      plan = make_plan(p_pair);
      ASSERT_TRUE(plan);
      const auto paired = kg::LowerStep({*plan, io, addresses}, registry, choices);
      ASSERT_TRUE(paired.has_value()) << what << ": " << paired.error().detail;
      ASSERT_EQ(paired->plan.steps.size(), 1U);
      EXPECT_EQ(paired->plan.steps[0].implementation, kg::kMulMatIdQPair);
      EXPECT_EQ(paired->plan.steps[0].nodes.size(), 2U);

      auto p_cpair = all_off();
      p_cpair.compact_experts = true;
      p_cpair.pair_experts = true;
      plan = make_plan(p_cpair);
      ASSERT_TRUE(plan);
      const auto compact_pair = kg::LowerStep({*plan, io, addresses}, registry, choices);
      ASSERT_TRUE(compact_pair.has_value()) << what << ": " << compact_pair.error().detail;
      ASSERT_EQ(compact_pair->plan.steps.size(), 1U);
      EXPECT_EQ(compact_pair->plan.steps[0].implementation, kg::kMulMatIdQPairCompact);

      auto p_compact = all_off();
      p_compact.compact_experts = true;
      plan = make_plan(p_compact);
      ASSERT_TRUE(plan);
      const auto compact = kg::LowerStep({*plan, io, addresses}, registry, choices);
      ASSERT_TRUE(compact.has_value()) << what << ": " << compact.error().detail;
      ASSERT_EQ(compact->plan.steps.size(), 2U);
      EXPECT_EQ(compact->plan.steps[0].implementation, kg::kMulMatIdQCompact);
      EXPECT_EQ(compact->plan.steps[1].implementation, kg::kMulMatIdQCompact);
    }
  }
}

TEST_F(GgmlExtOpsTest, RawQ2D2rPreservesItsOwnCapturedProductAndPlansAllScratch) {
  constexpr std::int64_t k = 512;
  constexpr std::int64_t m = 130;
  constexpr std::int64_t experts = 16;
  constexpr std::int64_t used = 6;
  constexpr std::int64_t tokens = 129;
  auto weights = Quantize(GGML_TYPE_Q2_K, k, m * experts, 71);
  auto* w = Place(ggml_new_tensor_3d(c(), GGML_TYPE_Q2_K, k, m, experts), weights.bytes);
  auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, k, used, tokens),
                  Normal(72, static_cast<std::size_t>(k * used * tokens)));
  std::vector<std::int32_t> ids(static_cast<std::size_t>(used * tokens));
  for (std::int64_t t = 0; t < tokens; ++t) {
    for (std::int64_t slot = 0; slot < used; ++slot) {
      ids[static_cast<std::size_t>((t * used) + slot)] = static_cast<std::int32_t>(slot);
    }
  }
  auto* routes = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, used, tokens), ids);
  auto* product = Place(ggml_mul_mat_id(c(), w, x, routes));
  auto* other = Place(ggml_mul_mat_id(c(), w, x, routes));
  const auto scratch = kg::PlanMulMatIdQ2D2r(launch(), product);
  ASSERT_TRUE(scratch.has_value()) << (scratch ? "" : scratch.error().detail);
  const kg::GraphPlan plan{.steps = {{.operation = llmp::ir::Primitive(llmp::ir::Op::kMatMulId),
                                      .implementation = kg::kMulMatIdQ2D2r,
                                      .nodes = {product},
                                      .lane = 0}},
                           .regions = {}};
  const auto planned = kg::PlanScratch(launch(), plan);
  ASSERT_TRUE(planned.has_value()) << (planned ? "" : planned.error().detail);
  EXPECT_EQ(*planned, *scratch);
  EXPECT_GT(*scratch, 0U);
  auto insufficient = LaunchContext::Create(
      0, *execution_, stream_, {.base = Allocate(*scratch), .size = Bytes(*scratch - 1)});
  ASSERT_TRUE(insufficient.has_value()) << (insufficient ? "" : insufficient.error().detail);
  const auto refused = kg::MulMatIdQ2D2r(**insufficient, product);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().error, KernelError::kRejected);
  insufficient->reset();
  launch().ResetScratchPeak();
  Launched(kg::MulMatIdQ2D2r(launch(), product), "raw Q2 warmup");
  EXPECT_LE(launch().scratch_peak().value(), *scratch);
  const auto first = Download(product);
  Launched(kg::MulMatIdQ2D2r(launch(), product), "raw Q2 own repeat");
  EXPECT_EQ(Download(product), first);
  Launched(kg::MulMatIdQCompact(launch(), other), "raw Q2 original control");
  const auto control = Download(other);
  ExpectNmse(first, std::vector<double>(control.begin(), control.end()), kMulMatNmse,
             "raw Q2 versus native compact approximation");
  auto graph = launch().Capture([&](LaunchContext& l) -> std::expected<void, KernelFailure> {
    if (auto r = kg::MulMatIdQ2D2r(l, product); !r) return r;
    // A second operation reuses the same pool after the raw consumer.
    return kg::MulMatIdQCompact(l, other);
  });
  ASSERT_TRUE(graph.has_value()) << (graph ? "" : graph.error().detail);
  for (const bool concentrated : {false, true, false}) {
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t slot = 0; slot < used; ++slot) {
        ids[static_cast<std::size_t>((t * used) + slot)] =
            static_cast<std::int32_t>(concentrated ? slot : (slot + t) % experts);
      }
    }
    ASSERT_EQ(cudaMemcpy(routes->data, ids.data(), ids.size() * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Launched(kg::MulMatIdQ2D2r(launch(), product), "raw Q2 changing routes");
    const auto want = Download(product);
    Launched(kg::MulMatIdQCompact(launch(), other), "compact changing routes");
    const auto want_other = Download(other);
    Launched(launch().Launch(*graph), "raw Q2 graph and scratch reuse");
    EXPECT_EQ(Download(product), want);
    EXPECT_EQ(Download(other), want_other);
  }
  ir::Builder b;
  b.SetOwner(0);
  const ir::WeightRef w_ref{.layer = 0, .expert_array = true};
  const auto wt = b.Weight(
      format::TensorFormat{
          .encoding = Encoding::kQ2_K,
          .layout = format::Layout::kGgmlBlocks,
          .shape = ir::ShapeOf({static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(m),
                                static_cast<std::uint64_t>(experts)})},
      w_ref);
  const auto xt = b.Input(ir::Dense(
      Encoding::kF32, ir::ShapeOf({static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(used),
                                   static_cast<std::uint64_t>(tokens)})));
  const auto idst = b.Input(ir::Dense(
      Encoding::kI32,
      ir::ShapeOf({static_cast<std::uint64_t>(used), static_cast<std::uint64_t>(tokens)})));
  b.Output(b.MatMulId(wt, xt, idst));
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g) << g.error().detail;
  const auto registry = llmp::execution::Registry::Create(kg::Implementations()).value();
  const pl::DeviceFacts facts{
      .device_class = "sm_121", .arch = 121, .features = llmp::execution::kBf16Mma};
  auto step_plan = pl::Plan(g->Clone(), registry, facts, {});
  ASSERT_TRUE(step_plan);
  const std::vector<co::StepWeight> step_weights{
      {.tensor = wt, .ref = w_ref, .parts = {{"w", format::PartRole::kData}}}};
  co::StepGraph step{std::move(*g), {}, {}, {}};
  step.weights = step_weights;
  for (const ir::TensorId in : step.graph.inputs()) {
    step.inputs.push_back({.tensor = in, .kind = co::InputKind::kFeatures});
  }
  const pl::StepShape shape{.segments = {{.rows = static_cast<std::uint32_t>(tokens)}}};
  const kn::Addresses addresses{};

  auto choices = kg::DeviceChoicesOf(launch());
  auto ordinary = kg::LowerStep({*step_plan, step, shape, addresses}, registry, choices);
  ASSERT_TRUE(ordinary.has_value()) << (ordinary ? "" : ordinary.error().detail);
  EXPECT_EQ(ordinary->plan.steps[0].implementation, kg::kMulMatIdQ);

  pl::Policy d2r_policy{};
  d2r_policy.products.d2r_experts = true;
  auto d2r_plan = pl::Plan(step.graph.Clone(), registry, facts, d2r_policy);
  ASSERT_TRUE(d2r_plan);
  auto selected = kg::LowerStep({*d2r_plan, step, shape, addresses}, registry, choices);
  ASSERT_TRUE(selected.has_value()) << (selected ? "" : selected.error().detail);
  // D2R's kernels are GB10's alone (MulMatIdQ2D2rFits: the DGX Spark's cc and
  // 64 to 4,096 tokens); another device takes the ordinary MMQ product, and
  // the policy never forces D2R onto it.
  EXPECT_EQ(kg::MulMatIdQ2D2rFits(launch(), product), ComputeCapability() == 1210);
  EXPECT_EQ(selected->plan.steps[0].implementation,
            ComputeCapability() == 1210 ? kg::kMulMatIdQ2D2r : kg::kMulMatIdQ);

  choices.q2_d2r_fits = [](const ggml_tensor*) {
    return false;
  };  // explicit rejection falls back to mmq
  auto fallback = kg::LowerStep({*d2r_plan, step, shape, addresses}, registry, choices);
  ASSERT_TRUE(fallback.has_value()) << (fallback ? "" : fallback.error().detail);
  EXPECT_EQ(fallback->plan.steps[0].implementation, kg::kMulMatIdQ);

  choices = kg::DeviceChoicesOf(launch());
  choices.row_invariant = true;
  EXPECT_FALSE(kg::LowerStep({*d2r_plan, step, shape, addresses}, registry, choices)
                   .has_value());  // original verify bound wins
}

// A prompt's last, partial prefill chunk takes D2R as a full chunk does: a
// token's rows do not depend on the other tokens of its chunk (the first 77
// tokens of 129 alone equal theirs among all 129 byte for byte), and the
// automatic selection admits DeepSeek V4's down experts over any chunk of
// 64 to 4,096 tokens.
TEST_F(GgmlExtOpsTest, RawQ2D2rRowsDoNotDependOnTheChunkAndPartialChunksSelectIt) {
  constexpr std::int64_t k = 512;
  constexpr std::int64_t m = 130;
  constexpr std::int64_t experts = 16;
  constexpr std::int64_t used = 6;
  constexpr std::int64_t tokens = 129;
  constexpr std::int64_t part = 77;
  auto weights = Quantize(GGML_TYPE_Q2_K, k, m * experts, 81);
  auto* w = Place(ggml_new_tensor_3d(c(), GGML_TYPE_Q2_K, k, m, experts), weights.bytes);
  auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, k, used, tokens),
                  Normal(82, static_cast<std::size_t>(k * used * tokens)));
  std::vector<std::int32_t> ids(static_cast<std::size_t>(used * tokens));
  for (std::int64_t t = 0; t < tokens; ++t) {
    for (std::int64_t slot = 0; slot < used; ++slot) {
      ids[static_cast<std::size_t>((t * used) + slot)] =
          static_cast<std::int32_t>((slot + (3 * t)) % experts);
    }
  }
  auto* routes = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, used, tokens), ids);
  auto* whole = Place(ggml_mul_mat_id(c(), w, x, routes));
  auto* x_part = ggml_view_3d(c(), x, k, used, part, x->nb[1], x->nb[2], 0);
  auto* routes_part = ggml_view_2d(c(), routes, used, part, routes->nb[1], 0);
  auto* partial = Place(ggml_mul_mat_id(c(), w, x_part, routes_part));
  Launched(kg::MulMatIdQ2D2r(launch(), whole), "raw Q2 whole chunk");
  Launched(kg::MulMatIdQ2D2r(launch(), partial), "raw Q2 partial chunk");
  const auto all = Download(whole);
  const auto some = Download(partial);
  ASSERT_EQ(some.size(), static_cast<std::size_t>(m * used * part));
  EXPECT_EQ(std::memcmp(some.data(), all.data(), some.size() * sizeof(float)), 0);

  // The selection predicate over the model's shapes (bound, never read).
  const auto model = [&](std::int64_t chunk) {
    auto* mw = ggml_new_tensor_3d(c(), GGML_TYPE_Q2_K, 2048, 4096, 256);
    auto* mx = ggml_new_tensor_3d(c(), GGML_TYPE_F32, 2048, 6, chunk);
    auto* mi = ggml_new_tensor_2d(c(), GGML_TYPE_I32, 6, chunk);
    auto* node = ggml_mul_mat_id(c(), mw, mx, mi);
    std::uint64_t at = std::uint64_t{1} << 44U;
    for (ggml_tensor* t : {mw, mx, mi, node}) {
      TensorArena::Bind(t, at);
      at += (ggml_nbytes(t) + 4095) / 4096 * 4096;
    }
    return kg::MulMatIdQ2D2rFits(launch(), node);
  };
  if (ComputeCapability() == 1210) {
    for (const std::int64_t chunk :
         {kg::kDsv4StageMinRows, std::int64_t{2947}, kg::kDsv4StageMaxRows}) {
      EXPECT_TRUE(model(chunk)) << chunk;
    }
  }
  for (const std::int64_t chunk : {kg::kDsv4StageMinRows - 1, kg::kDsv4StageMaxRows + 1}) {
    EXPECT_FALSE(model(chunk)) << chunk;
  }
}

TEST_F(GgmlExtOpsTest, CompactExpertTilesPreservePartialRowsAndFallbackShapes) {
  constexpr std::int64_t kInner = 1024;
  constexpr std::int64_t kUsed = 2;
  struct Shape {
    std::int64_t rows, experts, tokens;
  };
  for (const auto type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_K, GGML_TYPE_Q8_0}) {
    // T256 leaves poor wave occupancy in the original stream-K grid on
    // GB10 and exercises its split-K/fixup comparison; T257 has tails.
    const std::array<Shape, 4> shapes = {
        {{129, 64, 256}, {129, 64, 257}, {64, 64, 257}, {129, 16, 257}}};
    for (const auto& [rows, experts, tokens] : shapes) {
      auto weights = Quantize(type, kInner, rows * experts, 57);
      auto* w = Place(ggml_new_tensor_3d(c(), type, kInner, rows, experts), weights.bytes);
      auto* input = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, kUsed, tokens),
                          Normal(58, static_cast<std::size_t>(kInner * kUsed * tokens)));
      std::vector<std::int32_t> ids;
      for (std::int64_t t = 0; t < tokens; ++t) {
        ids.push_back(static_cast<std::int32_t>(experts - 1));
        ids.push_back(static_cast<std::int32_t>(t % 7));
      }
      auto* route = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, tokens), ids);
      auto* product = Place(ggml_mul_mat_id(c(), w, input, route));
      const std::string what = std::string(ggml_type_name(type)) + " M" + std::to_string(rows) +
                               " E" + std::to_string(experts) + " T" + std::to_string(tokens);
      Launched(kg::MulMatQ(launch(), product), what);
      const auto want = Download(product);
      const auto scratch = kg::PlanMulMatIdQCompact(launch(), product);
      ASSERT_TRUE(scratch.has_value()) << what << ": " << scratch.error().detail;
      ASSERT_EQ(cudaMemset(product->data, 0xFF, ggml_nbytes(product)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      launch().ResetScratchPeak();
      Launched(kg::MulMatIdQCompact(launch(), product), what);
      EXPECT_LE(launch().scratch_peak().value(), *scratch);
      ExpectNmse(Download(product), std::vector<double>(want.begin(), want.end()), 1e-10, what);
    }
  }
}

TEST_F(GgmlExtOpsTest, CapturedCompactPairsRebuildTilesFromEachReplaysRouting) {
  constexpr std::int64_t kInner = 1024;
  constexpr std::int64_t kOut = 129;
  constexpr std::int64_t kExperts = 64;
  constexpr std::int64_t kTokens = 257;
  const auto a = Quantize(GGML_TYPE_Q2_K, kInner, kOut * kExperts, 59);
  const auto b = Quantize(GGML_TYPE_Q2_K, kInner, kOut * kExperts, 60);
  auto* wa = Place(ggml_new_tensor_3d(c(), GGML_TYPE_Q2_K, kInner, kOut, kExperts), a.bytes);
  auto* wb = Place(ggml_new_tensor_3d(c(), GGML_TYPE_Q2_K, kInner, kOut, kExperts), b.bytes);
  auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, 1, kTokens),
                  Normal(61, static_cast<std::size_t>(kInner * kTokens)));
  std::vector<std::int32_t> ids(static_cast<std::size_t>(2 * kTokens));
  for (std::size_t i = 0; i < ids.size(); ++i) {
    ids[i] = static_cast<std::int32_t>(i % static_cast<std::size_t>(kExperts));
  }
  auto* routes = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, 2, kTokens), ids);
  auto* first = Place(ggml_mul_mat_id(c(), wa, x, routes));
  auto* second = Place(ggml_mul_mat_id(c(), wb, x, routes));
  Launched(kg::MulMatIdQPair(launch(), first, second, true), "compact graph warmup");
  Finish();
  auto graph =
      launch().Capture([&](LaunchContext& l) { return kg::MulMatIdQPair(l, first, second, true); });
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;
  EXPECT_GE(graph->nodes(), 4U);  // maps + tile list, Q8, and each product
  for (const bool concentrated : {true, false, true}) {
    for (std::int64_t t = 0; t < kTokens; ++t) {
      ids[static_cast<std::size_t>(2 * t)] = concentrated ? 0 : 63;
      ids[static_cast<std::size_t>((2 * t) + 1)] =
          concentrated ? 1 : static_cast<std::int32_t>(17 + (t % 8));
    }
    ASSERT_EQ(cudaMemcpy(routes->data, ids.data(), ids.size() * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Launched(kg::MulMatIdQPair(launch(), first, second, true), "fresh compact control");
    const auto want_first = Download(first);
    const auto want_second = Download(second);
    ASSERT_EQ(cudaMemset(first->data, 0xFF, ggml_nbytes(first)), cudaSuccess);
    ASSERT_EQ(cudaMemset(second->data, 0xFF, ggml_nbytes(second)), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Launched(launch().Launch(*graph), "compact graph replay");
    EXPECT_EQ(Download(first), want_first);
    EXPECT_EQ(Download(second), want_second);
  }
}

// The resident expert layout (M3; docs/artifact-format.md#executable-views):
// the repacked expert groups laid out at a uniform stride S, a whole number
// of blocks, with other bytes between the slices, give mul_mat_id's stock
// kernels exactly what the GGUF's packed [k, n, experts] tensor gives them,
// on both kernel families.
TEST_F(GgmlExtOpsTest, ExpertsAtAUniformStrideComputeWhatThePackedLayoutComputes) {
  constexpr std::int64_t kExperts = 16;
  constexpr std::int64_t kUsed = 6;
  constexpr std::int64_t kOut = 64;
  struct Case {
    ggml_type type;
    std::int64_t k;
    bool broadcast;
  };
  const std::array<Case, 5> cases = {{{GGML_TYPE_IQ2_XXS, 4096, true},
                                      {GGML_TYPE_Q2_K, 2048, false},
                                      {GGML_TYPE_IQ2_XS, 4096, true},
                                      {GGML_TYPE_IQ3_XXS, 2048, false},
                                      {GGML_TYPE_MXFP4, 2048, false}}};
  for (const Case& test : cases) {
    const Quantized weights = Quantize(test.type, test.k, kOut * kExperts, 41);
    const std::size_t slice = ggml_row_size(test.type, test.k) * kOut;
    // The smallest multiple of the block size and 16 bytes past the slice
    // and a 3,000-byte gap (the other projections of a group).
    const std::size_t unit = std::lcm(ggml_type_size(test.type), std::size_t{16});
    ASSERT_GT(unit, 0U);
    const std::size_t stride = (slice + 3000 + unit - 1) / unit * unit;
    std::vector<std::uint8_t> slab(stride * kExperts, 0xAB);
    for (std::int64_t e = 0; e < kExperts; ++e) {
      std::memcpy(slab.data() + (static_cast<std::size_t>(e) * stride),
                  weights.bytes.data() + (static_cast<std::size_t>(e) * slice), slice);
    }
    for (const std::int64_t tokens : {1, 3, 40}) {
      const std::string what = std::string(ggml_type_name(test.type)) + " x " +
                               std::to_string(tokens) + " at stride " + std::to_string(stride);
      ggml_tensor* packed =
          Place(ggml_new_tensor_3d(c(), test.type, test.k, kOut, kExperts), weights.bytes);
      ggml_tensor* strided = ggml_new_tensor_3d(c(), test.type, test.k, kOut, kExperts);
      strided->nb[2] = stride;
      strided->nb[3] = stride * kExperts;
      ASSERT_EQ(ggml_nbytes(strided), (stride * (kExperts - 1)) + slice);
      TensorArena::Bind(strided, Allocate(slab.size()));
      ASSERT_EQ(cudaMemcpy(strided->data, slab.data(), slab.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const std::int64_t rows_in = test.broadcast ? 1 : kUsed;
      const std::vector<float> x = Normal(42, static_cast<std::size_t>(test.k * rows_in * tokens));
      ggml_tensor* input =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, test.k, rows_in, tokens), x);
      std::mt19937 random(static_cast<unsigned>(43 + tokens));
      std::vector<std::int32_t> ids;
      for (std::int64_t t = 0; t < tokens; ++t) {
        std::vector<std::int32_t> experts(kExperts);
        std::ranges::iota(experts, 0);
        std::shuffle(experts.begin(), experts.end(), random);
        ids.insert(ids.end(), experts.begin(), experts.begin() + kUsed);
      }
      ggml_tensor* id_tensor = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, tokens), ids);
      ggml_tensor* reference = Place(ggml_mul_mat_id(c(), packed, input, id_tensor));
      ggml_tensor* product = Place(ggml_mul_mat_id(c(), strided, input, id_tensor));
      auto path = kg::SelectMulMatQ(launch(), product);
      ASSERT_TRUE(path.has_value()) << what;
      auto reference_path = kg::SelectMulMatQ(launch(), reference);
      ASSERT_TRUE(reference_path.has_value()) << what;
      EXPECT_EQ(*path, *reference_path) << what;
      const auto run = [&](ggml_tensor* node) {
        return *path == QuantMulMatPath::kVector ? kg::MulMatVecQ(launch(), node)
                                                 : kg::MulMatQ(launch(), node);
      };
      Launched(run(reference), what + " (packed)");
      Launched(run(product), what + " (strided)");
      const std::vector<std::uint32_t> want = Download<std::uint32_t>(reference);
      const std::vector<std::uint32_t> got = Download<std::uint32_t>(product);
      ASSERT_EQ(got.size(), want.size());
      EXPECT_TRUE(got == want) << what << ": the strided layout's output differs";
    }
  }
  // A stride that is not a whole number of blocks is refused, never
  // truncated to one.
  ggml_tensor* torn = ggml_new_tensor_3d(c(), GGML_TYPE_IQ2_XS, 4096, kOut, kExperts);
  torn->nb[2] = (ggml_row_size(GGML_TYPE_IQ2_XS, 4096) * kOut) + 1;
  torn->nb[3] = torn->nb[2] * kExperts;
  TensorArena::Bind(torn, Allocate(torn->nb[3]));
  ggml_tensor* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4096, 1, 1), Normal(44, 4096));
  ggml_tensor* one = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, 1),
                           std::vector<std::int32_t>{0, 1, 2, 3, 4, 5});
  ggml_tensor* bad = Place(ggml_mul_mat_id(c(), torn, x, one));
  EXPECT_EQ(FailedCode(kg::MulMatVecQ(launch(), bad)), KernelError::kRejected);
}

TEST_F(GgmlExtOpsTest, QuantizedChecksRefuseWhatTheLaunchersWouldNotTake) {
  // A row that is not a whole 512-element step (GGML pads buffers, llmpalooza
  // does not), an uncompiled type, and F16 activations.
  const Quantized weights = Quantize(GGML_TYPE_Q8_0, 4096, 32, 31);
  ggml_tensor* w = Place(ggml_new_tensor_2d(c(), GGML_TYPE_Q8_0, 4096, 32), weights.bytes);
  ggml_tensor* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4096, 2));
  ggml_tensor* good = Place(ggml_mul_mat(c(), w, x));
  EXPECT_TRUE(kg::CheckMulMatQ(good).has_value());
  ggml_tensor* short_w = ggml_view_2d(c(), w, 4064, 32, w->nb[1], 0);
  ggml_tensor* short_x = ggml_view_2d(c(), x, 4064, 2, x->nb[1], 0);
  ggml_tensor* short_rows = Place(ggml_mul_mat(c(), short_w, short_x));
  EXPECT_EQ(FailedCode(kg::CheckMulMatQ(short_rows)), KernelError::kRejected);
  ggml_tensor* iq1_m = Place(ggml_new_tensor_2d(c(), GGML_TYPE_IQ1_M, 4096, 32));
  EXPECT_EQ(FailedCode(kg::CheckMulMatQ(Place(ggml_mul_mat(c(), iq1_m, x)))),
            KernelError::kRejected);
  ggml_tensor* x16 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 4096, 2));
  EXPECT_EQ(FailedCode(kg::CheckMulMatQ(Place(ggml_mul_mat(c(), w, x16)))), KernelError::kRejected);
  // Nothing was launched for a refused node: the context still runs.
  Launched(kg::MulMatVecQ(launch(), good), "after refusals");
}

// ---- The Hadamard rotation ----

TEST_F(GgmlExtOpsTest, TheHadamardHintRunsTheNormalizedWalshHadamardTransform) {
  // DeepSeek V4's indexer rotation: 128-element heads; and 512.
  for (const std::int64_t n : {128, 512}) {
    const std::int64_t rows = std::int64_t{64} * 3;
    const std::vector<float> x = Normal(41, static_cast<std::size_t>(n * rows));
    ggml_tensor* rotation = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, n, n));
    ggml_tensor* input = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, n, rows), x);
    ggml_tensor* product = ggml_mul_mat(c(), rotation, input);
    ggml_mul_mat_set_hint(product, GGML_HINT_SRC0_IS_HADAMARD);
    Place(product);
    Launched(kg::MulMatHadamard(launch(), product), "fwht");
    // Sylvester's Hadamard matrix, H[i][j] = (-1)^popcount(i & j) / sqrt(n).
    std::vector<double> want(static_cast<std::size_t>(n * rows));
    const double scale = 1.0 / std::sqrt(static_cast<double>(n));
    for (std::int64_t r = 0; r < rows; ++r) {
      for (std::int64_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (std::int64_t j = 0; j < n; ++j) {
          const double sign = std::popcount(static_cast<std::uint64_t>(i & j)) % 2 == 0 ? 1 : -1;
          sum += sign * x[static_cast<std::size_t>((r * n) + j)];
        }
        want[static_cast<std::size_t>((r * n) + i)] = sum * scale;
      }
    }
    ExpectNmse(Download(product), want, kDefaultNmse, "fwht " + std::to_string(n));
  }
  // Without the hint the transform is not this implementation's.
  ggml_tensor* rotation = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 128, 128));
  ggml_tensor* input = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 128, 4));
  EXPECT_EQ(FailedCode(kg::MulMatHadamard(launch(), Place(ggml_mul_mat(c(), rotation, input)))),
            KernelError::kRejected);
}

// ---- Elementwise ----

TEST_F(GgmlExtOpsTest, ElementwiseFunctionsMatchTheReference) {
  constexpr std::int64_t kWidth = 4096;
  constexpr std::int64_t kRows = 3;
  constexpr std::size_t kCount = kWidth * kRows;
  const std::vector<float> x = Normal(51, kCount, 3.0f);
  const std::vector<float> positive = Uniform(52, kCount, 0.001f, 50.0f);
  struct Function {
    const char* name;
    ggml_tensor* (*build)(ggml_context*, ggml_tensor*);
    double (*reference)(double);
    bool positive;
  };
  const std::array<Function, 11> functions = {{
      {"abs", ggml_abs, [](double v) { return std::abs(v); }, false},
      {"sgn", ggml_sgn,
       [](double v) {
         if (v > 0) {
           return 1.0;
         }
         return v < 0 ? -1.0 : 0.0;
       },
       false},
      {"neg", ggml_neg, [](double v) { return -v; }, false},
      {"silu", ggml_silu, [](double v) { return v / (1.0 + std::exp(-v)); }, false},
      {"tanh", ggml_tanh, [](double v) { return std::tanh(v); }, false},
      {"relu", ggml_relu, [](double v) { return v > 0 ? v : 0.0; }, false},
      {"sigmoid", ggml_sigmoid, [](double v) { return 1.0 / (1.0 + std::exp(-v)); }, false},
      {"exp", ggml_exp, [](double v) { return std::exp(v); }, false},
      {"softplus", ggml_softplus, [](double v) { return v > 20.0 ? v : std::log1p(std::exp(v)); },
       false},
      {"sqrt", ggml_sqrt, [](double v) { return std::sqrt(v); }, true},
      {"gelu_erf", ggml_gelu_erf,
       [](double v) { return 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0))); }, false},
  }};
  for (const Function& function : functions) {
    const std::vector<float>& in = function.positive ? positive : x;
    ggml_tensor* source = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kRows), in);
    ggml_tensor* node = Place(function.build(c(), source));
    Launched(kg::Unary(launch(), node), function.name);
    std::vector<double> want(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
      want[i] = function.reference(in[i]);
    }
    ExpectNmse(Download(node), want, kDefaultNmse, function.name);
  }
  // In place, as the graphs apply sigmoid to a gate.
  ggml_tensor* gate = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kRows), x);
  ggml_tensor* in_place = ggml_sigmoid_inplace(c(), gate);
  Launched(kg::Unary(launch(), in_place), "sigmoid in place");
  std::vector<double> want(kCount);
  for (std::size_t i = 0; i < kCount; ++i) {
    want[i] = 1.0 / (1.0 + std::exp(-static_cast<double>(x[i])));
  }
  ExpectNmse(Download(gate), want, kDefaultNmse, "sigmoid in place");
  // A function not launched here is refused.
  ggml_tensor* other = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kRows), x);
  EXPECT_EQ(FailedCode(kg::Unary(launch(), Place(ggml_gelu_quick(c(), other)))),
            KernelError::kRejected);
}

TEST_F(GgmlExtOpsTest, ScaleClampFillRepeatSubAndDivMatchTheReference) {
  // DeepSeek V4's hyper-connection pre weights: scale_bias over [4, tokens].
  const std::vector<float> x = Normal(61, std::size_t{24} * 5);
  ggml_tensor* mixes = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 24, 5), x);
  ggml_tensor* scaled = Place(ggml_scale_bias(c(), mixes, 0.75f, 1e-6f));
  Launched(kg::Scale(launch(), scaled), "scale_bias");
  std::vector<double> want(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    want[i] = (0.75 * x[i]) + 1e-6;
  }
  ExpectNmse(Download(scaled), want, kDefaultNmse, "scale_bias");

  // The MoE's clamp of the expert logits, and Qwen3.8's.
  const std::vector<float> wide = Normal(62, std::size_t{2048} * 3, 20.0f);
  ggml_tensor* logits = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 2048, 3), wide);
  ggml_tensor* clamped = Place(ggml_clamp(c(), logits, -10.0f, 10.0f));
  Launched(kg::Clamp(launch(), clamped), "clamp");
  const auto got_clamp = Download(clamped);
  for (std::size_t i = 0; i < wide.size(); ++i) {
    ASSERT_EQ(got_clamp[i], std::clamp(wide[i], -10.0f, 10.0f)) << i;
  }

  // DeepSeek V4's top-k mask starts as -inf F16, its zeros as F16.
  ggml_tensor* mask_shape = ggml_new_tensor_2d(c(), GGML_TYPE_F16, 1000, 7);
  ggml_tensor* filled = Place(ggml_fill(c(), mask_shape, -std::numeric_limits<float>::infinity()));
  Launched(kg::Fill(launch(), filled), "fill F16");
  for (const ggml_fp16_t v : Download<ggml_fp16_t>(filled)) {
    ASSERT_EQ(std::bit_cast<std::uint16_t>(v), 0xFC00U);
  }
  ggml_tensor* ones = Place(ggml_fill(c(), ggml_new_tensor_1d(c(), GGML_TYPE_F32, 4096), 1.5f));
  Launched(kg::Fill(launch(), ones), "fill F32");
  for (const float v : Download(ones)) {
    ASSERT_EQ(v, 1.5f);
  }

  // repeat_4d: one row tiled over a chunk, as the delta net's decay mask.
  const std::vector<float> row = Normal(63, 64);
  ggml_tensor* one = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 64, 1), row);
  ggml_tensor* tiled = Place(ggml_repeat_4d(c(), one, 64, 64, 3, 1));
  Launched(kg::Repeat(launch(), tiled), "repeat");
  const auto got_tiled = Download(tiled);
  for (std::size_t i = 0; i < got_tiled.size(); ++i) {
    ASSERT_EQ(got_tiled[i], row[i % 64]) << i;
  }

  // sub and div with broadcasting: the hyper-connections' normalization of
  // [4, 4, tokens] by a row sum [1, 4, tokens].
  const std::vector<float> a = Uniform(64, std::size_t{16} * 5, 0.1f, 2.0f);
  const std::vector<float> b = Uniform(65, std::size_t{4} * 5, 0.5f, 3.0f);
  ggml_tensor* ta = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, 5), a);
  ggml_tensor* tb = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, 4, 5), b);
  ggml_tensor* quotient = Place(ggml_div(c(), ta, tb));
  ggml_tensor* difference = Place(ggml_sub(c(), ta, tb));
  Launched(kg::Div(launch(), quotient), "div");
  Launched(kg::Sub(launch(), difference), "sub");
  std::vector<double> want_div(a.size());
  std::vector<double> want_sub(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double divisor = b[i / 4];
    want_div[i] = a[i] / divisor;
    want_sub[i] = a[i] - divisor;
  }
  ExpectNmse(Download(quotient), want_div, kDefaultNmse, "div");
  ExpectNmse(Download(difference), want_sub, kDefaultNmse, "sub");
}

TEST_F(GgmlExtOpsTest, ConcatAndSumRowsMatchTheReference) {
  // DeepSeek V4 concatenates caches and masks along each dimension; F32 and
  // F16, contiguous and a strided view.
  for (const int dim : {0, 1, 2}) {
    for (const ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
      const std::array<std::int64_t, 3> shape_a = {64, 5, 3};
      std::array<std::int64_t, 3> shape_b = shape_a;
      shape_b[static_cast<std::size_t>(dim)] = 7;
      const auto count = [](const std::array<std::int64_t, 3>& s) {
        return static_cast<std::size_t>(s[0] * s[1] * s[2]);
      };
      const std::vector<float> va = Normal(71, count(shape_a));
      const std::vector<float> vb = Normal(72, count(shape_b));
      ggml_tensor* ta = ggml_new_tensor_3d(c(), type, shape_a[0], shape_a[1], shape_a[2]);
      ggml_tensor* tb = ggml_new_tensor_3d(c(), type, shape_b[0], shape_b[1], shape_b[2]);
      if (type == GGML_TYPE_F16) {
        Place(ta, Halves(va));
        Place(tb, Halves(vb));
      } else {
        Place(ta, va);
        Place(tb, vb);
      }
      ggml_tensor* joined = Place(ggml_concat(c(), ta, tb, dim));
      const std::string what =
          std::string("concat dim ") + std::to_string(dim) + " " + ggml_type_name(type);
      Launched(kg::Concat(launch(), joined), what);
      const std::vector<float> got =
          type == GGML_TYPE_F16 ? Widen(Download<ggml_fp16_t>(joined)) : Download(joined);
      const auto round = [type](float v) {
        return type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)) : v;
      };
      for (std::int64_t i2 = 0; i2 < joined->ne[2]; ++i2) {
        for (std::int64_t i1 = 0; i1 < joined->ne[1]; ++i1) {
          for (std::int64_t i0 = 0; i0 < joined->ne[0]; ++i0) {
            const std::array<std::int64_t, 3> index = {i0, i1, i2};
            const bool first =
                index[static_cast<std::size_t>(dim)] < shape_a[static_cast<std::size_t>(dim)];
            std::array<std::int64_t, 3> at = index;
            if (!first) {
              at[static_cast<std::size_t>(dim)] -= shape_a[static_cast<std::size_t>(dim)];
            }
            const auto& shape = first ? shape_a : shape_b;
            const auto from =
                static_cast<std::size_t>(at[0] + (shape[0] * (at[1] + (shape[1] * at[2]))));
            const float want = round((first ? va : vb)[from]);
            const auto to =
                static_cast<std::size_t>(i0 + (joined->ne[0] * (i1 + (joined->ne[1] * i2))));
            ASSERT_EQ(got[to], want) << what;
          }
        }
      }
    }
  }
  // A strided source: the first 48 elements of each row (the slow kernel).
  const std::vector<float> va = Normal(73, std::size_t{64} * 5);
  const std::vector<float> vb = Normal(74, std::size_t{48} * 5);
  ggml_tensor* ta = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 64, 5), va);
  ggml_tensor* view = ggml_view_2d(c(), ta, 48, 5, ta->nb[1], 0);
  ggml_tensor* tb = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 48, 5), vb);
  ggml_tensor* joined = Place(ggml_concat(c(), view, tb, 1));
  Launched(kg::Concat(launch(), joined), "concat of a view");
  const auto got = Download(joined);
  for (std::int64_t r = 0; r < 10; ++r) {
    for (std::int64_t i = 0; i < 48; ++i) {
      const float want = r < 5 ? va[static_cast<std::size_t>((r * 64) + i)]
                               : vb[static_cast<std::size_t>(((r - 5) * 48) + i)];
      ASSERT_EQ(got[static_cast<std::size_t>((r * 48) + i)], want);
    }
  }

  // sum_rows: DeepSeek V4's expert weight normalization over 6 and a
  // hidden-width sum.
  for (const std::int64_t width : {6, 4096}) {
    const std::vector<float> x = Normal(75, static_cast<std::size_t>(width * 9));
    ggml_tensor* in = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, 9), x);
    ggml_tensor* sums = Place(ggml_sum_rows(c(), in));
    Launched(kg::SumRows(launch(), sums), "sum_rows");
    std::vector<double> want(9);
    for (std::size_t r = 0; r < 9; ++r) {
      for (std::int64_t i = 0; i < width; ++i) {
        want[r] += x[(r * static_cast<std::size_t>(width)) + static_cast<std::size_t>(i)];
      }
    }
    ExpectNmse(Download(sums), want, kDefaultNmse, "sum_rows " + std::to_string(width));
  }
}

// ---- Routing ----

TEST_F(GgmlExtOpsTest, ArgsortAndTopKFindTheLargestValues) {
  // Argsort of DeepSeek V4's 256 and Qwen3.8's 512 expert scores, as
  // ggml_argsort_top_k views it, and top-k 512 of an indexer row.
  for (const std::int64_t experts : {256, 512}) {
    std::vector<float> scores(static_cast<std::size_t>(experts * 5));
    std::mt19937 random(81);  // NOLINT(bugprone-random-generator-seed): reproducible
    for (std::size_t r = 0; r < 5; ++r) {
      std::vector<float> row(static_cast<std::size_t>(experts));
      // Distinct: no ties. std::ranges::iota needs an incrementable type.
      std::iota(row.begin(), row.end(), 0.0f);  // NOLINT(modernize-use-ranges)
      std::shuffle(row.begin(), row.end(), random);
      std::ranges::copy(row, scores.begin() + static_cast<std::ptrdiff_t>(r * row.size()));
    }
    ggml_tensor* in = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, experts, 5), scores);
    ggml_tensor* order = Place(ggml_argsort(c(), in, GGML_SORT_ORDER_DESC));
    Launched(kg::Argsort(launch(), order), "argsort");
    const auto got = Download<std::int32_t>(order);
    const auto width = static_cast<std::size_t>(experts);
    for (std::size_t r = 0; r < 5; ++r) {
      for (std::size_t i = 0; i < width; ++i) {
        const auto index =
            static_cast<std::size_t>(got[(r * static_cast<std::size_t>(experts)) + i]);
        ASSERT_EQ(scores[(r * static_cast<std::size_t>(experts)) + index],
                  static_cast<float>(experts - 1 - static_cast<std::int64_t>(i)));
      }
    }
  }
  for (const std::int64_t cells : {600, 20000}) {
    const std::int64_t rows = 3;
    const std::int64_t k = 512;
    std::vector<float> scores(static_cast<std::size_t>(cells * rows));
    std::mt19937 random(82);  // NOLINT(bugprone-random-generator-seed): reproducible
    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
      std::vector<float> row(static_cast<std::size_t>(cells));
      std::iota(row.begin(), row.end(), 0.0f);  // NOLINT(modernize-use-ranges)
      std::shuffle(row.begin(), row.end(), random);
      std::ranges::copy(row, scores.begin() + static_cast<std::ptrdiff_t>(r * row.size()));
    }
    ggml_tensor* in = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, cells, rows), scores);
    ggml_tensor* top = Place(ggml_top_k(c(), in, static_cast<int>(k)));
    const auto scratch = kg::PlanTopK(launch(), top);
    ASSERT_TRUE(scratch.has_value());
    launch().ResetScratchPeak();
    Launched(kg::TopK(launch(), top), "top_k");
    EXPECT_LE(launch().scratch_peak().value(), (*scratch + 255) / 256 * 256);
    const auto got = Download<std::int32_t>(top);
    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
      // The radix select leaves the k indices in no particular order:
      // compare as sets.
      std::set<float> values;
      for (std::size_t i = 0; i < static_cast<std::size_t>(k); ++i) {
        values.insert(scores[(r * static_cast<std::size_t>(cells)) +
                             static_cast<std::size_t>(got[(r * static_cast<std::size_t>(k)) + i])]);
      }
      ASSERT_EQ(values.size(), static_cast<std::size_t>(k));
      EXPECT_EQ(*values.begin(), static_cast<float>(cells - k));
      EXPECT_EQ(*values.rbegin(), static_cast<float>(cells - 1));
    }
  }
  // Rows beyond the bitonic kernel take CUB's sort upstream, which llmpalooza's
  // build does not have: refused.
  ggml_tensor* long_rows = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 2048, 2));
  EXPECT_EQ(
      FailedCode(kg::Argsort(launch(), Place(ggml_argsort(c(), long_rows, GGML_SORT_ORDER_DESC)))),
      KernelError::kRejected);
}

// RE-031: llmp.top_k.stable selects ir::kTopK as GGML's radix select does
// but keeps the lower index among equal values, so a selection repeats
// exactly. Scores as QSA's are: each value four times (a block's), ReLU's
// many zeros and causal -inf padding, so the k-th value is tied. One block
// a row, and the two stages of a few long rows.
TEST_F(GgmlExtOpsTest, StableTopKKeepsTheLowerIndexAmongTiesAndRepeats) {
  struct Case {
    std::int64_t rows, cells, k;
  };
  for (const Case& t : {Case{3, 600, 64}, Case{12, 20000, 512}, Case{4, 9000, 2051},
                        Case{2, 70000, 512}, Case{5, 1500, 1500}}) {
    SCOPED_TRACE(std::format("rows {} cells {} k {}", t.rows, t.cells, t.k));
    const auto width = static_cast<std::size_t>(t.cells);
    std::vector<float> scores(width * static_cast<std::size_t>(t.rows));
    std::mt19937 random(83);  // NOLINT(bugprone-random-generator-seed): reproducible
    std::uniform_int_distribution<int> level(-6, 9);
    for (std::size_t r = 0; r < static_cast<std::size_t>(t.rows); ++r) {
      for (std::size_t i = 0; i < width; i += 4) {
        const float v = static_cast<float>(std::max(level(random), 0)) * 0.25F;
        for (std::size_t j = i; j < std::min(width, i + 4); ++j) scores[(r * width) + j] = v;
      }
      // The causal tail of the row, and a -0 that ties +0.
      for (std::size_t j = width - (width / 8); j < width; ++j)
        scores[(r * width) + j] = -std::numeric_limits<float>::infinity();
      scores[(r * width) + 1] = -0.0F;
    }
    // The reference: a stable descending order's first k, ascending.
    std::vector<std::int32_t> want;
    for (std::size_t r = 0; r < static_cast<std::size_t>(t.rows); ++r) {
      std::vector<std::int32_t> order(width);
      std::iota(order.begin(), order.end(), 0);  // NOLINT(modernize-use-ranges)
      const float* row = &scores[r * width];
      std::ranges::stable_sort(order, [row](std::int32_t a, std::int32_t b) {
        return row[static_cast<std::size_t>(a)] > row[static_cast<std::size_t>(b)];
      });
      order.resize(static_cast<std::size_t>(t.k));
      std::ranges::sort(order);
      want.insert(want.end(), order.begin(), order.end());
    }
    ggml_tensor* in = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, t.cells, t.rows), scores);
    ggml_tensor* top = Place(ggml_top_k(c(), in, static_cast<int>(t.k)));
    ASSERT_TRUE(kg::CheckStableTopK(top));
    const auto scratch = kg::PlanStableTopK(launch(), top);
    ASSERT_TRUE(scratch.has_value());
    for (int run = 0; run < 3; ++run) {
      launch().ResetScratchPeak();
      Launched(kg::RunStableTopK(launch(), top), "stable top_k");
      EXPECT_LE(launch().scratch_peak().value(), (*scratch + 255) / 256 * 256);
      EXPECT_EQ(Download<std::int32_t>(top), want) << "run " << run;
    }
  }
  // Beyond its k bound the incumbent's GGML select remains the candidate.
  ggml_tensor* wide = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 70000, 1));
  EXPECT_FALSE(kg::CheckStableTopK(Place(ggml_top_k(c(), wide, 65537))));
}

TEST_F(GgmlExtOpsTest, ClampedSwiGluMatchesTheReference) {
  // DeepSeek V4's experts and shared expert: swiglu_clamp at 10, split.
  constexpr std::int64_t kFfn = 2048;
  constexpr std::int64_t kTokens = 3;
  const std::vector<float> gate = Normal(91, kFfn * kTokens, 8.0f);
  const std::vector<float> up = Normal(92, kFfn * kTokens, 8.0f);
  ggml_tensor* tg = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kFfn, kTokens), gate);
  ggml_tensor* tu = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kFfn, kTokens), up);
  ggml_tensor* glu = Place(ggml_swiglu_clamp(c(), tg, tu, 10.0f));
  Launched(kg::SwiGluClamp(launch(), glu), "swiglu_clamp");
  std::vector<double> want(gate.size());
  for (std::size_t i = 0; i < gate.size(); ++i) {
    const double g = std::min<double>(gate[i], 10.0);
    const double u = std::clamp<double>(up[i], -10.0, 10.0);
    want[i] = g / (1.0 + std::exp(-g)) * u;
  }
  ExpectNmse(Download(glu), want, kDefaultNmse, "swiglu_clamp");
}

// ---- RoPE ----

// ggml's rotation of one pair (rope.cu:15-44), in FP64.
std::pair<double, double> RopeAngle(double theta_extrap, int pair, double freq_scale,
                                    const std::array<float, 2>& corr, double ext_factor,
                                    double attn_factor, bool forward) {
  const double theta_interp = freq_scale * theta_extrap;
  double theta = theta_interp;
  double mscale = attn_factor;
  if (ext_factor != 0.0) {
    const double y = (pair - static_cast<double>(corr[0])) /
                     std::max(0.001, static_cast<double>(corr[1]) - corr[0]);
    const double ramp = (1.0 - std::min(1.0, std::max(0.0, y))) * ext_factor;
    theta = (theta_interp * (1 - ramp)) + (theta_extrap * ramp);
    mscale *= 1.0 + (0.1 * std::log(1.0 / freq_scale));
  }
  return {std::cos(theta) * mscale, std::sin(theta) * mscale * (forward ? 1.0 : -1.0)};
}

TEST_F(GgmlExtOpsTest, RopeWithOffsetsYarnAndSectionsMatchesTheReference) {
  // DeepSeek V4: normal rotation of the last 64 of 512 channels (offset
  // 448), YaRN at 16x, forward on Q and backward on the output; the
  // indexer's 128-channel heads rotate at offset 64. Qwen3.8: interleaved
  // multi-section rotation of the first 64 of 256.
  struct Case {
    const char* name;
    std::int64_t head;
    std::int64_t heads;
    int n_dims;
    int offset;
    int mode;
    bool forward;
    float freq_base;
    float freq_scale;
    float ext_factor;
  };
  const std::array<Case, 4> cases = {{
      {"deepseek q", 512, 8, 64, 448, 0, true, 10000.0f, 1.0f / 16.0f, 1.0f},
      {"deepseek output (back)", 512, 8, 64, 448, 0, false, 10000.0f, 1.0f / 16.0f, 1.0f},
      {"deepseek indexer", 128, 64, 64, 64, 0, true, 160000.0f, 1.0f / 16.0f, 1.0f},
      {"qwen3.8 imrope", 256, 24, 64, 0, GGML_ROPE_TYPE_IMROPE, true, 1e7f, 1.0f, 0.0f},
  }};
  constexpr std::int64_t kTokens = 5;
  constexpr int kContext = 65536;
  constexpr float kAttn = 1.0f;
  constexpr float kBetaFast = 32.0f;
  constexpr float kBetaSlow = 1.0f;
  std::array<int, GGML_MROPE_SECTIONS> sections = {11, 11, 10, 0};
  const std::array<std::int32_t, kTokens> positions = {0, 1, 17, 300, 999};
  for (const Case& test : cases) {
    const bool multi = test.mode == GGML_ROPE_TYPE_IMROPE;
    std::vector<std::int32_t> pos;
    for (int s = 0; s < (multi ? 4 : 1); ++s) {
      for (const std::int32_t p : positions) {
        pos.push_back(s == 0 ? p : p + (7 * s));  // distinct per section
      }
    }
    const std::vector<float> x =
        Normal(101, static_cast<std::size_t>(test.head * test.heads * kTokens));
    ggml_tensor* in =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, test.head, test.heads, kTokens), x);
    ggml_tensor* p =
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, static_cast<std::int64_t>(pos.size())), pos);
    ggml_tensor* node = nullptr;
    if (multi) {
      node = ggml_rope_multi(c(), in, p, nullptr, test.n_dims, sections.data(), test.mode, kContext,
                             test.freq_base, test.freq_scale, test.ext_factor, kAttn, kBetaFast,
                             kBetaSlow);
    } else if (test.forward) {
      node = ggml_rope_ext(c(), in, p, nullptr, test.n_dims, test.mode, kContext, test.freq_base,
                           test.freq_scale, test.ext_factor, kAttn, kBetaFast, kBetaSlow);
    } else {
      node =
          ggml_rope_ext_back(c(), in, p, nullptr, test.n_dims, test.mode, kContext, test.freq_base,
                             test.freq_scale, test.ext_factor, kAttn, kBetaFast, kBetaSlow);
    }
    node = ggml_rope_set_offset(node, test.offset);
    Place(node);
    Launched(kg::RopeExt(launch(), node), test.name);

    std::array<float, 2> corr{};
    ggml_rope_yarn_corr_dims(test.n_dims, kContext, test.freq_base, kBetaFast, kBetaSlow,
                             /*truncate=*/true, corr.data());
    const double theta_scale = std::pow(static_cast<double>(test.freq_base), -2.0 / test.n_dims);
    std::vector<double> want(x.begin(), x.end());
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t h = 0; h < test.heads; ++h) {
        const auto row = static_cast<std::size_t>(((t * test.heads) + h) * test.head);
        for (int pair = 0; pair < test.n_dims / 2; ++pair) {
          int component = 0;
          if (multi) {
            const int sector = pair % sect_dims;
            if (sector % 3 == 1 && sector < 3 * sections[1]) {
              component = 1;
            } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
              component = 2;
            } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
              component = 0;
            } else {
              component = 3;
            }
          }
          const double position = pos[static_cast<std::size_t>((component * kTokens) + t)];
          const auto [cos_t, sin_t] =
              RopeAngle(position * std::pow(theta_scale, pair), pair, test.freq_scale, corr,
                        test.ext_factor, kAttn, test.forward);
          // Normal: adjacent pairs; NEOX-ordered for the multi-section modes.
          const std::size_t i0 =
              row + static_cast<std::size_t>(test.offset + (multi ? pair : 2 * pair));
          const std::size_t i1 = multi ? i0 + static_cast<std::size_t>(test.n_dims / 2) : i0 + 1;
          const double x0 = x[i0];
          const double x1 = x[i1];
          want[i0] = (x0 * cos_t) - (x1 * sin_t);
          want[i1] = (x0 * sin_t) + (x1 * cos_t);
        }
      }
    }
    ExpectNmse(Download(node), want, kDefaultNmse, test.name);
  }
}

// ---- Gathers and scatters ----

TEST_F(GgmlExtOpsTest, LegacyGetRowsDequantizesAllApprovedFormats) {
  constexpr std::int64_t k = 2816, rows = 8;
  const std::vector<std::int32_t> indices = {7, 0, 3, 3};
  for (const ggml_type type :
       {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL}) {
    const auto quantized = Quantize(type, k, rows, 2816);
    auto* w = Place(ggml_new_tensor_2d(c(), type, k, rows), quantized.bytes);
    auto* ids = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 4), indices);
    auto* gathered = Place(ggml_get_rows(c(), w, ids));
    Launched(kg::GetRowsExt(launch(), gathered), ggml_type_name(type));
    std::vector<double> want;
    for (const auto index : indices) {
      want.insert(want.end(), quantized.values.begin() + index * k,
                  quantized.values.begin() + (index + 1) * k);
    }
    ExpectNmse(Download(gathered), want, 1e-10, ggml_type_name(type));
  }
}

TEST_F(GgmlExtOpsTest, GetRowsDequantizesAndSetRowsWritesExactly) {
  // DeepSeek V4's Q5_K token embedding, and its hash-routing table of I32
  // expert ids (ffn_gate_tid2eid [6, vocabulary]).
  const Quantized table = Quantize(GGML_TYPE_Q5_K, 4096, 40, 111);
  ggml_tensor* embd = Place(ggml_new_tensor_2d(c(), GGML_TYPE_Q5_K, 4096, 40), table.bytes);
  const std::vector<std::int32_t> tokens = {3, 39, 0, 17, 17};
  ggml_tensor* ids = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 5), tokens);
  ggml_tensor* rows = Place(ggml_get_rows(c(), embd, ids));
  Launched(kg::GetRowsExt(launch(), rows), "get_rows Q5_K");
  const auto got = Download(rows);
  for (std::size_t r = 0; r < tokens.size(); ++r) {
    for (std::size_t i = 0; i < 4096; ++i) {
      ASSERT_EQ(got[(r * 4096) + i],
                static_cast<float>(table.values[(static_cast<std::size_t>(tokens[r]) * 4096) + i]))
          << r << ", " << i;
    }
  }
  std::vector<std::int32_t> hash(std::size_t{6} * 1000);
  std::ranges::iota(hash, 0);
  ggml_tensor* tid2eid = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, 6, 1000), hash);
  const std::vector<std::int32_t> vocab = {999, 0, 512};
  ggml_tensor* vocab_ids = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 3), vocab);
  ggml_tensor* routed = Place(ggml_get_rows(c(), tid2eid, vocab_ids));
  Launched(kg::GetRowsExt(launch(), routed), "get_rows I32");
  const auto got_routed = Download<std::int32_t>(routed);
  for (std::size_t r = 0; r < vocab.size(); ++r) {
    for (std::size_t i = 0; i < 6; ++i) {
      ASSERT_EQ(got_routed[(r * 6) + i], (vocab[r] * 6) + static_cast<std::int32_t>(i));
    }
  }

  // DeepSeek V4's top-k mask: F16 zeros written at I32 cells of a -inf F16
  // mask; and F32 rows into F32 at I32 indices.
  const std::vector<float> minus_inf(std::size_t{1024} * 3,
                                     -std::numeric_limits<float>::infinity());
  ggml_tensor* mask =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 1, std::int64_t{1024} * 3), Halves(minus_inf));
  const std::vector<std::int32_t> cells = {5, 700, 1023, 2048, 3071};
  ggml_tensor* zeros =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 1, 5), Halves(std::vector<float>(5, 0.0f)));
  ggml_tensor* cell_ids = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 5), cells);
  ggml_tensor* written = ggml_set_rows(c(), mask, zeros, cell_ids);
  Launched(kg::SetRowsExt(launch(), written), "set_rows F16 at I32");
  const auto got_mask = Widen(Download<ggml_fp16_t>(mask));
  for (std::size_t i = 0; i < got_mask.size(); ++i) {
    const bool set = std::ranges::find(cells, static_cast<std::int32_t>(i)) != cells.end();
    ASSERT_EQ(got_mask[i], set ? 0.0f : -std::numeric_limits<float>::infinity()) << i;
  }
  const std::vector<float> values = Normal(112, std::size_t{64} * 3);
  ggml_tensor* dst =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 64, 10), std::vector<float>(640, 0.0f));
  ggml_tensor* src = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 64, 3), values);
  const std::vector<std::int32_t> slots = {9, 2, 4};
  ggml_tensor* slot_ids = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 3), slots);
  Launched(kg::SetRowsExt(launch(), ggml_set_rows(c(), dst, src, slot_ids)), "set_rows F32");
  const auto got_rows = Download(dst);
  for (std::size_t r = 0; r < 3; ++r) {
    for (std::size_t i = 0; i < 64; ++i) {
      ASSERT_EQ(got_rows[(static_cast<std::size_t>(slots[r]) * 64) + i], values[(r * 64) + i]);
    }
  }
}

TEST_F(GgmlExtOpsTest, Bf16IndexedStorePreservesBitsAndUntouchedRows) {
  constexpr std::size_t width = 64;
  constexpr std::size_t rows = 5;
  const std::vector<std::int32_t> cells32 = {4, 0, 2};
  const std::vector<std::int64_t> cells64(cells32.begin(), cells32.end());
  // Include signed zero, subnormals, infinities and NaN payloads. This is a
  // same-type copy, so the complete BF16 representation must survive.
  constexpr std::array<std::uint16_t, 12> bits = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080,
                                                  0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc1, 0x7fa5};
  std::vector<std::uint16_t> values(width * cells32.size());
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = bits[i % bits.size()];
  const std::vector<std::uint16_t> initial(width * rows, 0x4020);
  for (const bool wide_indices : {false, true}) {
    SCOPED_TRACE(wide_indices);
    auto* destination = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, width, rows), initial);
    auto* source = Place(
        ggml_new_tensor_2d(c(), GGML_TYPE_BF16, width, static_cast<std::int64_t>(cells32.size())),
        values);
    auto* indices =
        wide_indices
            ? Place(
                  ggml_new_tensor_1d(c(), GGML_TYPE_I64, static_cast<std::int64_t>(cells64.size())),
                  cells64)
            : Place(
                  ggml_new_tensor_1d(c(), GGML_TYPE_I32, static_cast<std::int64_t>(cells32.size())),
                  cells32);
    Launched(kg::SetRowsExt(launch(), ggml_set_rows(c(), destination, source, indices)),
             "BF16 indexed copy");
    auto expected = initial;
    for (std::size_t row = 0; row < cells32.size(); ++row)
      std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(row * width), width,
                  expected.begin() +
                      static_cast<std::ptrdiff_t>(static_cast<std::size_t>(cells32[row]) * width));
    EXPECT_EQ(Download<std::uint16_t>(destination), expected);
    EXPECT_EQ(Download<std::uint16_t>(source), values);
  }
}

TEST_F(GgmlExtOpsTest, GroupedStoresMixedF32AndF16MatchesSeparateBitExact) {
  // Verify GroupedStores with mixed F32 -> F16 (K) and F16 -> F16 (V) stores
  // across 4 owners (8 stores total, matching C4 EXL3 attention hoisting)
  // matches separate SetRows / SetRowsExt bit-for-bit (memcmp == 0), including
  // strided source views and special FP16 bit patterns (signed zero,
  // subnormals, infinities, NaN payloads).
  constexpr std::int64_t kWidth = 128;
  constexpr std::int64_t kCacheRows = 16;
  constexpr std::size_t kOwners = 4;
  constexpr std::array<std::int64_t, kOwners> kOwnerRows = {1, 2, 1, 3};
  constexpr std::int64_t kTotalRows = 7;

  const std::vector<float> k_src_host = Normal(7711, static_cast<std::size_t>(kWidth * kTotalRows));
  constexpr std::array<std::uint16_t, 12> kSpecialF16 = {0x0000, 0x8000, 0x0001, 0x8001,
                                                         0x03ff, 0x0400, 0x3c00, 0xbc00,
                                                         0x7c00, 0xfc00, 0x7e01, 0x7d23};
  std::vector<std::uint16_t> v_src_host(static_cast<std::size_t>(kWidth * kTotalRows));
  for (std::size_t i = 0; i < v_src_host.size(); ++i) {
    v_src_host[i] = kSpecialF16[i % kSpecialF16.size()];
  }
  const std::vector<std::uint16_t> initial_cache(static_cast<std::size_t>(kWidth * kCacheRows),
                                                 0x4200);

  ggml_tensor* k_all =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kTotalRows), k_src_host);
  ggml_tensor* v_all =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, kTotalRows), v_src_host);

  std::vector<ggml_tensor*> grouped_nodes;
  std::vector<ggml_tensor*> sep_nodes;
  std::vector<ggml_tensor*> grouped_caches;
  std::vector<ggml_tensor*> sep_caches;
  std::int64_t first_row = 0;
  for (std::size_t s = 0; s < kOwners; ++s) {
    const std::int64_t r = kOwnerRows[s];
    std::vector<std::int64_t> ids_host(static_cast<std::size_t>(r));
    for (std::int64_t i = 0; i < r; ++i) {
      ids_host[static_cast<std::size_t>(i)] =
          (static_cast<std::int64_t>(s) * 3 + i * 2) % kCacheRows;
    }
    ggml_tensor* ids = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, r), ids_host);

    ggml_tensor* k_slice = ggml_view_2d(c(), k_all, kWidth, r, k_all->nb[1],
                                        static_cast<std::size_t>(first_row) * k_all->nb[1]);
    ggml_tensor* v_slice = ggml_view_2d(c(), v_all, kWidth, r, v_all->nb[1],
                                        static_cast<std::size_t>(first_row) * v_all->nb[1]);

    ggml_tensor* k_grp =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, kCacheRows), initial_cache);
    ggml_tensor* v_grp =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, kCacheRows), initial_cache);
    ggml_tensor* k_sep =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, kCacheRows), initial_cache);
    ggml_tensor* v_sep =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, kCacheRows), initial_cache);

    grouped_caches.push_back(k_grp);
    grouped_caches.push_back(v_grp);
    sep_caches.push_back(k_sep);
    sep_caches.push_back(v_sep);

    grouped_nodes.push_back(ggml_set_rows(c(), k_grp, k_slice, ids));
    grouped_nodes.push_back(ggml_set_rows(c(), v_grp, v_slice, ids));
    sep_nodes.push_back(ggml_set_rows(c(), k_sep, k_slice, ids));
    sep_nodes.push_back(ggml_set_rows(c(), v_sep, v_slice, ids));
    first_row += r;
  }

  Launched(kg::RunSetRowsGroup(launch(), grouped_nodes), "grouped mixed F32/F16 stores");
  for (std::size_t i = 0; i < sep_nodes.size(); ++i) {
    Launched(kg::SetRowsExt(launch(), sep_nodes[i]), "separate set_rows");
  }

  for (std::size_t i = 0; i < grouped_caches.size(); ++i) {
    const auto got = Download<std::uint16_t>(grouped_caches[i]);
    const auto want = Download<std::uint16_t>(sep_caches[i]);
    ASSERT_EQ(got.size(), want.size()) << "cache " << i;
    EXPECT_EQ(std::memcmp(got.data(), want.data(), got.size() * sizeof(std::uint16_t)), 0)
        << "bit-exact mismatch at cache " << i;
  }
}

TEST_F(GgmlExtOpsTest, GroupedStoresF32AndI32IdsMatchSeparateBitExact) {
  constexpr std::int64_t kWidthA = 128;
  constexpr std::int64_t kWidthB = 48;
  constexpr std::int64_t kCacheRows = 16;
  constexpr std::int64_t kRows = 7;

  std::vector<std::uint32_t> f32_bits(static_cast<std::size_t>(kWidthA * kRows));
  constexpr std::array<std::uint32_t, 8> kSpecialF32 = {0x00000000U, 0x80000000U, 0x00000001U,
                                                        0x3f800000U, 0xbf800000U, 0x7f800000U,
                                                        0xff800000U, 0x7fc01234U};
  for (std::size_t i = 0; i < f32_bits.size(); ++i) {
    f32_bits[i] = kSpecialF32[i % kSpecialF32.size()] ^ static_cast<std::uint32_t>(i < 8 ? 0 : i);
  }
  const std::vector<float> f32_small = Normal(9901, static_cast<std::size_t>(kWidthB * kRows));
  const std::vector<std::uint32_t> init_f32_a(static_cast<std::size_t>(kWidthA * kCacheRows),
                                              0x42424242U);
  const std::vector<std::uint32_t> init_f32_b(static_cast<std::size_t>(kWidthB * kCacheRows),
                                              0x41414141U);
  const std::vector<std::uint16_t> init_f16(static_cast<std::size_t>(kWidthB * kCacheRows), 0x4200);
  const std::vector<std::int64_t> ids64_host = {15, 2, 9, 0, 11, 4, 7};
  const std::vector<std::int32_t> ids32_host = {14, 1, 8, 3, 12, 5, 6};

  ggml_tensor* src_f32_a = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidthA, kRows), f32_bits);
  ggml_tensor* src_f32_b = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidthB, kRows), f32_small);
  ggml_tensor* ids64 = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, kRows), ids64_host);
  ggml_tensor* ids32 = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kRows), ids32_host);

  ggml_tensor* dst_f32_i64_grp =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidthA, kCacheRows), init_f32_a);
  ggml_tensor* dst_f32_i64_sep =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidthA, kCacheRows), init_f32_a);
  ggml_tensor* dst_f32_i32_grp =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidthB, kCacheRows), init_f32_b);
  ggml_tensor* dst_f32_i32_sep =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidthB, kCacheRows), init_f32_b);
  ggml_tensor* dst_f16_i32_grp =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidthB, kCacheRows), init_f16);
  ggml_tensor* dst_f16_i32_sep =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidthB, kCacheRows), init_f16);

  std::array<ggml_tensor*, 3> grouped{ggml_set_rows(c(), dst_f32_i64_grp, src_f32_a, ids64),
                                      ggml_set_rows(c(), dst_f32_i32_grp, src_f32_b, ids32),
                                      ggml_set_rows(c(), dst_f16_i32_grp, src_f32_b, ids32)};
  std::array<ggml_tensor*, 3> separate{ggml_set_rows(c(), dst_f32_i64_sep, src_f32_a, ids64),
                                       ggml_set_rows(c(), dst_f32_i32_sep, src_f32_b, ids32),
                                       ggml_set_rows(c(), dst_f16_i32_sep, src_f32_b, ids32)};

  Launched(kg::RunSetRowsGroup(launch(), grouped), "grouped F32/F16 + I64/I32 stores");
  for (ggml_tensor* node : separate) {
    Launched(kg::SetRowsExt(launch(), node), "separate set_rows_ext");
  }

  const auto got_a = Download<std::uint32_t>(dst_f32_i64_grp);
  const auto want_a = Download<std::uint32_t>(dst_f32_i64_sep);
  EXPECT_EQ(std::memcmp(got_a.data(), want_a.data(), got_a.size() * sizeof(std::uint32_t)), 0);

  const auto got_b = Download<std::uint32_t>(dst_f32_i32_grp);
  const auto want_b = Download<std::uint32_t>(dst_f32_i32_sep);
  EXPECT_EQ(std::memcmp(got_b.data(), want_b.data(), got_b.size() * sizeof(std::uint32_t)), 0);

  const auto got_c = Download<std::uint16_t>(dst_f16_i32_grp);
  const auto want_c = Download<std::uint16_t>(dst_f16_i32_sep);
  EXPECT_EQ(std::memcmp(got_c.data(), want_c.data(), got_c.size() * sizeof(std::uint16_t)), 0);
}

// ---- Qwen3.8's linear attention ----

TEST_F(GgmlExtOpsTest, CausalConvolutionMatchesTheReference) {
  // Qwen3.8's Gated DeltaNet input convolution: 2 x 16 x 128 + 48 x 128
  // channels, kernel 4, for one token and a 64-token prefill (past 32
  // tokens, whole 32-token blocks: RE-032).
  constexpr std::int64_t kChannels = 10240;
  constexpr std::int64_t kConv = 4;
  for (const std::int64_t tokens : {1, 64}) {
    const std::int64_t window = kConv - 1 + tokens;
    const std::vector<float> x = Normal(121, static_cast<std::size_t>(window * kChannels));
    const std::vector<float> w = Normal(122, static_cast<std::size_t>(kConv * kChannels), 0.5f);
    ggml_tensor* tx = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, window, kChannels, 1), x);
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kConv, kChannels), w);
    ggml_tensor* conv = Place(ggml_ssm_conv(c(), tx, tw));
    Launched(kg::SsmConv(launch(), conv), "ssm_conv");
    std::vector<double> want(static_cast<std::size_t>(kChannels * tokens));
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t ch = 0; ch < kChannels; ++ch) {
        double sum = 0.0;
        for (std::int64_t j = 0; j < kConv; ++j) {
          sum += static_cast<double>(x[static_cast<std::size_t>((ch * window) + t + j)]) *
                 w[static_cast<std::size_t>((ch * kConv) + j)];
        }
        want[static_cast<std::size_t>((t * kChannels) + ch)] = sum;
      }
    }
    ExpectNmse(Download(conv), want, kDefaultNmse, "ssm_conv x " + std::to_string(tokens));
  }
}

TEST_F(GgmlExtOpsTest, GatedDeltaRuleMatchesTheReference) {
  // Qwen3.8: 16 query/key heads and 48 value heads of 128, a scalar gate.
  constexpr std::int64_t kS = 128;
  constexpr std::int64_t kHk = 16;
  constexpr std::int64_t kHv = 48;
  for (const std::int64_t tokens : {1, 6}) {
    const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
    // Unit-norm q and k rows, as the graph's L2 normalization leaves them.
    std::vector<float> q = Normal(131, n(kS * kHk * tokens));
    std::vector<float> k = Normal(132, n(kS * kHk * tokens));
    for (std::vector<float>* rows : {&q, &k}) {
      for (std::size_t r = 0; r < rows->size() / kS; ++r) {
        double norm = 0.0;
        for (std::size_t i = 0; i < kS; ++i) {
          norm += (*rows)[(r * kS) + i] * (*rows)[(r * kS) + i];
        }
        for (std::size_t i = 0; i < kS; ++i) {
          (*rows)[(r * kS) + i] = static_cast<float>((*rows)[(r * kS) + i] / std::sqrt(norm));
        }
      }
    }
    const std::vector<float> v = Normal(133, n(kS * kHv * tokens));
    const std::vector<float> g = Uniform(134, n(kHv * tokens), -2.0f, -0.01f);  // log decay
    const std::vector<float> beta = Uniform(135, n(kHv * tokens), 0.0f, 1.0f);
    const std::vector<float> state = Normal(136, n(kS * kS * kHv), 0.1f);
    ggml_tensor* tq = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kS, kHk, tokens, 1), q);
    ggml_tensor* tk = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kS, kHk, tokens, 1), k);
    ggml_tensor* tv = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kS, kHv, tokens, 1), v);
    ggml_tensor* tg = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), g);
    ggml_tensor* tb = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), beta);
    ggml_tensor* ts = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kS, kS, kHv, 1), state);
    ggml_tensor* out = Place(ggml_gated_delta_net(c(), tq, tk, tv, tg, tb, ts, 1));
    Launched(kg::GatedDeltaNet(launch(), out), "gated_delta_net");

    // The kernel's recurrence (gated_delta_net.cu:52-110), with its layouts:
    // the state is S[i][col] at state[(h * S + col) * S + i]; value head h
    // reads query/key head h mod Hk; the output is the attention
    // [S, Hv, tokens] then the final state.
    std::vector<double> want(n((kS * kHv * tokens) + (kS * kS * kHv)));
    const double scale = 1.0 / std::sqrt(static_cast<double>(kS));
    for (std::int64_t h = 0; h < kHv; ++h) {
      std::vector<double> s(n(kS * kS));  // s[col * S + i] = S[i][col]
      for (std::size_t i = 0; i < s.size(); ++i) {
        s[i] = state[(n(h) * n(kS * kS)) + i];
      }
      const std::int64_t hk = h % kHk;
      for (std::int64_t t = 0; t < tokens; ++t) {
        const double decay = std::exp(static_cast<double>(g[n((t * kHv) + h)]));
        const double b = beta[n((t * kHv) + h)];
        const std::size_t qk_row = n(((t * kHk) + hk) * kS);
        const std::size_t v_row = n(((t * kHv) + h) * kS);
        for (std::int64_t col = 0; col < kS; ++col) {
          double kv = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) {
            kv += s[n((col * kS) + i)] * k[qk_row + n(i)];
          }
          const double delta = (v[v_row + n(col)] - (decay * kv)) * b;
          double attn = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) {
            double& cell = s[n((col * kS) + i)];
            cell = (decay * cell) + (k[qk_row + n(i)] * delta);
            attn += cell * q[qk_row + n(i)];
          }
          want[n(((t * kHv) + h) * kS) + n(col)] = attn * scale;
        }
      }
      for (std::size_t i = 0; i < s.size(); ++i) {
        want[n(kS * kHv * tokens) + (n(h) * n(kS * kS)) + i] = s[i];
      }
    }
    ExpectNmse(Download(out), want, kDefaultNmse, "gated_delta_net x " + std::to_string(tokens));
  }
}

// ---- DeepSeek V4's indexer and hyper-connections ----

TEST_F(GgmlExtOpsTest, LightningIndexerMatchesTheReference) {
  constexpr std::int64_t kEmbd = 128;
  constexpr std::int64_t kHeads = 64;
  for (const std::int64_t batch : {1, 5}) {
    const std::int64_t cells = 1000;  // not a whole number of 32-cell blocks
    const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
    const std::vector<float> q = Normal(141, n(kEmbd * kHeads * batch));
    const std::vector<float> k = Normal(142, n(kEmbd * cells));
    const std::vector<float> w =
        Normal(143, n(kHeads * batch), 1.0f / std::sqrt(static_cast<float>(kEmbd * kHeads)));
    std::vector<float> mask(n(cells * batch), 0.0f);
    for (std::int64_t b = 0; b < batch; ++b) {
      for (std::int64_t cell = cells - 100 + (10 * b); cell < cells; ++cell) {
        mask[n((b * cells) + cell)] = -std::numeric_limits<float>::infinity();
      }
    }
    const std::vector<ggml_fp16_t> k16 = Halves(k);
    const std::vector<ggml_fp16_t> mask16 = Halves(mask);
    ggml_tensor* tq = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kEmbd, kHeads, batch, 1), q);
    ggml_tensor* tk = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kEmbd, 1, cells, 1), k16);
    ggml_tensor* tw = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kHeads, batch, 1, 1), w);
    ggml_tensor* tm = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, cells, batch, 1, 1), mask16);
    ggml_tensor* scores = Place(ggml_lightning_indexer(c(), tq, tk, tw, tm));
    Launched(kg::LightningIndexer(launch(), scores), "lightning_indexer");
    std::vector<double> want(n(cells * batch));
    std::vector<float> finite_got;
    std::vector<double> finite_want;
    const auto got = Download(scores);
    for (std::int64_t b = 0; b < batch; ++b) {
      for (std::int64_t cell = 0; cell < cells; ++cell) {
        double score = 0.0;
        for (std::int64_t h = 0; h < kHeads; ++h) {
          double dot = 0.0;
          for (std::int64_t i = 0; i < kEmbd; ++i) {
            dot += static_cast<double>(q[n(((b * kHeads) + h) * kEmbd) + n(i)]) *
                   ggml_fp16_to_fp32(k16[n((cell * kEmbd) + i)]);
          }
          score += std::max(dot, 0.0) * w[n((b * kHeads) + h)];
        }
        const float m = mask[n((b * cells) + cell)];
        if (std::isinf(m)) {
          EXPECT_EQ(got[n((b * cells) + cell)], m);
        } else {
          finite_got.push_back(got[n((b * cells) + cell)]);
          finite_want.push_back(score + m);
        }
      }
    }
    ExpectNmse(finite_got, finite_want, kIndexerNmse,
               "lightning_indexer x " + std::to_string(batch));
  }
}

TEST_F(GgmlExtOpsTest, HyperConnectionsMatchTheReference) {
  constexpr std::int64_t kHc = 4;
  constexpr std::int64_t kEmbd = 4096;
  constexpr float kEps = 1e-6f;
  constexpr int kIterations = 20;
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  for (const std::int64_t tokens : {1, 5}) {
    // comb: softmax over destinations, then Sinkhorn normalization.
    const std::vector<float> mixes = Normal(151, n(24 * tokens));
    const std::vector<float> scale = {0.5f, 0.7f, 0.9f};
    const std::vector<float> base = Normal(152, 24, 0.2f);
    ggml_tensor* tm = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 24, tokens), mixes);
    ggml_tensor* tscale = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), scale);
    ggml_tensor* tbase = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), base);
    ggml_tensor* comb = Place(ggml_dsv4_hc_comb(c(), tm, tscale, tbase, kEps, kIterations));
    Launched(kg::HcComb(launch(), comb), "hc_comb");
    std::vector<double> want_comb(n(kHc * kHc * tokens));
    for (std::int64_t t = 0; t < tokens; ++t) {
      std::array<double, 16> m{};  // m[dst + 4 * src]
      constexpr std::size_t kStreams = 4;
      for (std::size_t src = 0; src < kStreams; ++src) {
        double max = -std::numeric_limits<double>::infinity();
        for (std::size_t dst = 0; dst < kStreams; ++dst) {
          const std::size_t idx = dst + (4 * src);
          m[idx] = (mixes[n(t * 24) + 8 + idx] * static_cast<double>(scale[2])) + base[8 + idx];
          max = std::max(max, m[idx]);
        }
        double sum = 0.0;
        for (std::size_t dst = 0; dst < kStreams; ++dst) {
          m[dst + (4 * src)] = std::exp(m[dst + (4 * src)] - max);
          sum += m[dst + (4 * src)];
        }
        for (std::size_t dst = 0; dst < kStreams; ++dst) {
          m[dst + (4 * src)] = (m[dst + (4 * src)] / sum) + kEps;
        }
      }
      const auto cols = [&m] {
        for (std::size_t dst = 0; dst < kStreams; ++dst) {
          double sum = kEps;
          for (std::size_t src = 0; src < kStreams; ++src) {
            sum += m[dst + (4 * src)];
          }
          for (std::size_t src = 0; src < kStreams; ++src) {
            m[dst + (4 * src)] /= sum;
          }
        }
      };
      const auto rows = [&m] {
        for (std::size_t src = 0; src < kStreams; ++src) {
          double sum = kEps;
          for (std::size_t dst = 0; dst < kStreams; ++dst) {
            sum += m[dst + (4 * src)];
          }
          for (std::size_t dst = 0; dst < kStreams; ++dst) {
            m[dst + (4 * src)] /= sum;
          }
        }
      };
      cols();
      for (int i = 1; i < kIterations; ++i) {
        rows();
        cols();
      }
      // dst[idst, isrc, t] at idst + 4 * isrc + 16 * t.
      for (int i = 0; i < 16; ++i) {
        want_comb[n((t * 16) + i)] = m[static_cast<std::size_t>(i)];
      }
    }
    ExpectNmse(Download(comb), want_comb, kDefaultNmse, "hc_comb x " + std::to_string(tokens));

    // pre: the streams folded by their weights; post: spread back.
    const std::vector<float> x = Normal(153, n(kEmbd * kHc * tokens));
    const std::vector<float> weights = Normal(154, n(kHc * tokens));
    ggml_tensor* tx = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kEmbd, kHc, tokens), x);
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kHc, tokens), weights);
    ggml_tensor* pre = Place(ggml_dsv4_hc_pre(c(), tx, tw));
    Launched(kg::HcPre(launch(), pre), "hc_pre");
    std::vector<double> want_pre(n(kEmbd * tokens));
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t i = 0; i < kEmbd; ++i) {
        double sum = 0.0;
        for (std::int64_t h = 0; h < kHc; ++h) {
          sum +=
              static_cast<double>(x[n((((t * kHc) + h) * kEmbd) + i)]) * weights[n((t * kHc) + h)];
        }
        want_pre[n((t * kEmbd) + i)] = sum;
      }
    }
    ExpectNmse(Download(pre), want_pre, kDefaultNmse, "hc_pre x " + std::to_string(tokens));

    const std::vector<float> y = Normal(155, n(kEmbd * tokens));
    const std::vector<float> post = Normal(156, n(kHc * tokens));
    const std::vector<float> mix = Normal(157, n(kHc * kHc * tokens));
    ggml_tensor* ty = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kEmbd, tokens), y);
    ggml_tensor* tpost = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kHc, tokens), post);
    ggml_tensor* tmix = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kHc, kHc, tokens), mix);
    ggml_tensor* spread = Place(ggml_dsv4_hc_post(c(), ty, tx, tpost, tmix));
    Launched(kg::HcPost(launch(), spread), "hc_post");
    std::vector<double> want_post(n(kEmbd * kHc * tokens));
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t dst = 0; dst < kHc; ++dst) {
        for (std::int64_t i = 0; i < kEmbd; ++i) {
          double sum = static_cast<double>(y[n((t * kEmbd) + i)]) * post[n((t * kHc) + dst)];
          for (std::int64_t src = 0; src < kHc; ++src) {
            sum += static_cast<double>(x[n((((t * kHc) + src) * kEmbd) + i)]) *
                   mix[n((t * 16) + dst + (4 * src))];
          }
          want_post[n((((t * kHc) + dst) * kEmbd) + i)] = sum;
        }
      }
    }
    ExpectNmse(Download(spread), want_post, kDefaultNmse, "hc_post x " + std::to_string(tokens));
  }
}

// ---- Flash attention ----

TEST_F(GgmlExtOpsTest, GemmaLocalAttentionRefusesOverflowingTotalIterationsBeforeSubmission) {
  // Each extent, Q stride and output index fits the primitive's contract,
  // but output tiles times KV tiles exceeds the pinned launcher's int.
  // Symbolic bindings make this a metadata-only check: no large buffers
  // are allocated and no kernel may dereference these addresses.
  constexpr std::int64_t rows = 131040, cells = 2097152, heads = 16, sequences = 4;
  auto arena = TensorArena::Create(16).value();
  auto* context = arena.context();
  std::uint64_t next = 1ULL << 44;
  const auto bound = [&next](ggml_tensor* tensor) {
    TensorArena::Bind(tensor, next);
    next += 1ULL << 42;
    return tensor;
  };
  auto* q = bound(ggml_new_tensor_4d(context, GGML_TYPE_F32, 256, rows, heads, sequences));
  q->nb[1] = 0;
  q->nb[2] = 16;
  q->nb[3] = 0;
  auto* k = bound(ggml_new_tensor_4d(context, GGML_TYPE_F16, 256, cells, heads / 2, sequences));
  auto* v = bound(ggml_new_tensor_4d(context, GGML_TYPE_F16, 256, cells, heads / 2, sequences));
  for (auto* tensor : {k, v}) tensor->nb[2] = tensor->nb[3] = 16;
  auto* mask = bound(ggml_new_tensor_4d(context, GGML_TYPE_F16, cells, rows, 1, sequences));
  // A shared visibility row is valid for every query and sequence; unused
  // dimension strides need not describe an enormous packed mask.
  auto* node = bound(ggml_flash_attn_ext(context, q, k, v, mask, 1, 0, 0));
  mask->nb[1] = 0;
  mask->nb[2] = 16;
  mask->nb[3] = 0;
  ggml_prec_set_acc(node, GGML_PREC_F32);
  const auto checked = kg::CheckFlashAttnMmaGqa2(node);
  ASSERT_TRUE(checked.has_value()) << (checked ? "" : checked.error().detail);
  EXPECT_EQ(FailedCode(kg::PlanFlashAttnMmaGqa2(launch(), node)), KernelError::kRejected);
  const kg::GraphPlan graph{.steps = {{.operation = ir::Primitive(ir::Op::kAttention),
                                       .implementation = kg::kFlashAttnMmaGqa2Name,
                                       .nodes = {node}}},
                            .regions = {}};
  EXPECT_EQ(FailedCode(kg::PlanScratch(launch(), graph)), KernelError::kRejected);
  launch().ResetScratchPeak();
  EXPECT_EQ(FailedCode(kg::FlashAttnMmaGqa2(launch(), node)), KernelError::kRejected);
  EXPECT_EQ(launch().scratch_peak().value(), 0);
  EXPECT_FALSE(launch().faulted());
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

// XM2's FA2-class prefill attention (fa2_prefill.h) against an FP64 reference
// over the F16 K and V: head sizes 64, 96, 128 and 256, GQA ratios 1, 2, 6 and 8,
// masks of every kind the kernel classifies (causal at an offset, a sliding
// window that hides whole key tiles, a block mask with finite non-zero biases,
// chunked causal attention whose 0/-inf tiles are not one diagonal band (XM2b:
// they must stay mixed), none), per-head sinks, query rows that end inside a tile, rows with
// nothing visible (zero, or the sink's zero contribution), and Q and K/V read through strided
// (head-interleaved) views.
TEST_F(GgmlExtOpsTest, Fa2PrefillMatchesTheReference) {
  enum class Mask { kCausal, kWindow, kBlock, kNone, kEmptyRows, kGap, kHiddenTile, kChunked };
  struct Case {
    std::int64_t head, heads, kv_heads, rows, cells;
    Mask mask;
    bool sinks;
  };
  const std::array<Case, 31> cases = {{
      {64, 8, 1, 300, 640, Mask::kChunked, false},
      {64, 8, 2, 200, 512, Mask::kCausal, false},
      {64, 14, 2, 200, 512, Mask::kCausal, false},
      {128, 8, 2, 300, 640, Mask::kChunked, true},
      {256, 6, 1, 200, 512, Mask::kChunked, false},
      // Whole key tiles hidden between visible ones (cells 128-383), and whole
      // query tiles with nothing visible (rows 0-127: the kernel's zero exit).
      {128, 8, 1, 300, 768, Mask::kGap, true},
      {64, 4, 4, 300, 768, Mask::kGap, false},
      {128, 8, 1, 300, 512, Mask::kHiddenTile, true},
      {64, 8, 1, 200, 512, Mask::kCausal, true},
      {64, 8, 1, 300, 640, Mask::kWindow, true},
      {96, 4, 4, 130, 384, Mask::kCausal, false},
      {128, 8, 1, 257, 768, Mask::kCausal, false},
      {128, 6, 1, 96, 512, Mask::kBlock, false},
      {128, 4, 2, 64, 256, Mask::kNone, false},
      {128, 4, 4, 200, 1024, Mask::kWindow, false},
      {128, 8, 1, 70, 256, Mask::kEmptyRows, true},
      {128, 8, 1, 70, 256, Mask::kEmptyRows, false},
      {256, 4, 2, 150, 512, Mask::kCausal, false},
      {256, 6, 1, 90, 384, Mask::kBlock, true},
      {256, 4, 4, 65, 256, Mask::kWindow, false},
      // XM2d (from kFirstWide): D256 with more 64-row tiles than multiprocessors (88 or 96
      // here, against GB10's 48 and the RTX 3080 Ti's 80) takes the two-block 64 x 32 tile
      // with Q in registers and the ballot search; with fewer, 64 x 64 (the cases above).
      // More than 32 hidden key tiles above a query tile's last visible one (a first chunk's
      // causal mask over 44 key tiles) and below its first (a window at the end of 4,096
      // cells): the ballot's scans cross a 32-tile boundary on both sides. Then hidden key
      // tiles between the first and last visible (kGap), query tiles with nothing visible
      // (kHiddenTile: the zero exit) and finite biases read without the mask prefetch
      // (kBlock). Cells stay whole 128-cell tiles (CheckFlashAttnFa2).
      {256, 4, 2, 1408, 1408, Mask::kCausal, false},
      {256, 16, 4, 384, 4096, Mask::kWindow, true},
      {256, 16, 2, 384, 1024, Mask::kCausal, false},
      {256, 16, 4, 384, 1024, Mask::kChunked, true},
      {256, 16, 2, 384, 768, Mask::kGap, false},
      {256, 16, 4, 384, 512, Mask::kHiddenTile, true},
      {256, 16, 2, 384, 768, Mask::kBlock, true},
      // Query rows that end inside the last 64-row tile on the 64 x 32 tile
      // (a decision record's 390 to 646 rows; slice DSFAIL).
      {256, 16, 2, 390, 512, Mask::kCausal, false},
      {256, 8, 2, 646, 768, Mask::kCausal, true},
      {256, 16, 4, 607, 640, Mask::kBlock, false},
      {256, 16, 2, 455, 768, Mask::kGap, false},
  }};
  constexpr std::size_t kFirstWide = 20;
  int sms = 0, major = 0, minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  constexpr std::int64_t kWindow = 160;
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const Case t = cases[index];
    SCOPED_TRACE(std::format("D{} heads {}/{} rows {} cells {} mask {} sinks {}", t.head, t.heads,
                             t.kv_heads, t.rows, t.cells, static_cast<int>(t.mask), t.sinks));
    if (index >= kFirstWide) {
      // The cases exist for the 64 x 32 tile: on a device with too many
      // multiprocessors for it they would test 64 x 64 again, so they are skipped.
      const int block_n =
          kg::fa2::TileFor(static_cast<int>(t.head), (10 * major) + minor, sms,
                           static_cast<int>(t.rows), static_cast<int>(t.heads), true)
              .block_n;
      if (sms > 80) {
        if (block_n != 32) continue;
      } else {
        ASSERT_EQ(block_n, 32);
      }
    }
    const std::int64_t d = t.head;
    const std::int64_t mask_rows = (t.rows + 31) / 32 * 32;
    const std::int64_t past = t.cells - t.rows;
    // Q as the roped [D, heads, rows] rows read as [D, rows, heads]; K and V
    // interleaved by KV head ([D, kv_heads, cells] read as [D, cells, kv_heads]).
    const std::vector<float> q = Normal(301, n(d * t.heads * t.rows));
    const std::vector<ggml_fp16_t> k16 = Halves(Normal(302, n(d * t.cells * t.kv_heads)));
    const std::vector<ggml_fp16_t> v16 = Halves(Normal(303, n(d * t.cells * t.kv_heads)));
    const std::vector<float> sink = Normal(304, n(t.heads));
    std::vector<float> maskf(n(t.cells * mask_rows), -std::numeric_limits<float>::infinity());
    const std::vector<float> bias = Normal(305, n(t.cells * mask_rows), 2.0f);
    for (std::int64_t r = 0; r < t.rows; ++r) {
      for (std::int64_t c = 0; c < t.cells; ++c) {
        const std::int64_t pos = past + r;
        bool visible = true;
        float value = 0.0F;
        switch (t.mask) {
          case Mask::kCausal:
            visible = c <= pos;
            break;
          case Mask::kWindow:
            visible = c <= pos && pos - c < kWindow;
            break;
          case Mask::kBlock:
            visible = (c / 64 + r / 32) % 3 != 0;
            value = visible ? bias[n((r * t.cells) + c)] : 0.0F;
            break;
          case Mask::kNone:
            break;
          case Mask::kEmptyRows:
            visible = r % 7 != 3 && c <= pos;
            break;
          case Mask::kGap:
            visible = c <= pos && (c < 128 || c >= 384);
            break;
          case Mask::kHiddenTile:
            visible = r >= 128 && c <= pos;
            break;
          case Mask::kChunked:  // chunks of 96 cells: the left edge steps within a tile
            visible = c <= pos && c / 96 == pos / 96;
            break;
        }
        maskf[n((r * t.cells) + c)] = visible ? value : -std::numeric_limits<float>::infinity();
      }
    }
    const std::vector<ggml_fp16_t> mask16 = Halves(maskf);
    std::vector<double> maskd(maskf.size());
    for (std::size_t i = 0; i < maskf.size(); ++i) maskd[i] = ggml_fp16_to_fp32(mask16[i]);
    ggml_tensor* tq0 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, d, t.heads, t.rows), q);
    ggml_tensor* tq = ggml_permute(c(), tq0, 0, 2, 1, 3);
    ggml_tensor* tk0 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, t.kv_heads, t.cells), k16);
    ggml_tensor* tk = ggml_permute(c(), tk0, 0, 2, 1, 3);
    ggml_tensor* tv0 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, t.kv_heads, t.cells), v16);
    ggml_tensor* tv = ggml_permute(c(), tv0, 0, 2, 1, 3);
    ggml_tensor* tm =
        t.mask == Mask::kNone
            ? nullptr
            : Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, t.cells, mask_rows), mask16);
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    ggml_tensor* node = ggml_flash_attn_ext(c(), tq, tk, tv, tm, scale, 0.0F, 0.0F);
    ggml_prec_set_acc(node, GGML_PREC_F32);
    if (t.sinks)
      ggml_flash_attn_ext_add_sinks(node,
                                    Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, t.heads), sink));
    Place(node);
    for (ggml_tensor* view : {tq, tk, tv}) {
      view->data = view->view_src->data;
    }
    const auto checked = kg::CheckFlashAttnFa2(node);
    ASSERT_TRUE(checked.has_value()) << checked.error().detail;
    const auto plan = kg::PlanFlashAttnFa2(launch(), node);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    launch().ResetScratchPeak();
    Launched(kg::FlashAttnFa2(launch(), node), "FA2 prefill attention");
    EXPECT_LE(launch().scratch_peak().value(), *plan);
    const auto got = Download(node);
    std::vector<double> want(n(d * t.heads * t.rows));
    std::vector<double> logits(n(t.cells));
    const std::int64_t ratio = t.heads / t.kv_heads;
    for (std::int64_t h = 0; h < t.heads; ++h) {
      const std::int64_t kvh = h / ratio;
      for (std::int64_t r = 0; r < t.rows; ++r) {
        double max =
            t.sinks ? static_cast<double>(sink[n(h)]) : -std::numeric_limits<double>::infinity();
        for (std::int64_t cell = 0; cell < t.cells; ++cell) {
          const double m = t.mask == Mask::kNone ? 0.0 : maskd[n((r * t.cells) + cell)];
          if (m == -std::numeric_limits<double>::infinity()) {
            logits[n(cell)] = m;
            continue;
          }
          double dot = 0.0;
          for (std::int64_t j = 0; j < d; ++j)
            dot += static_cast<double>(q[n((((r * t.heads) + h) * d) + j)]) *
                   ggml_fp16_to_fp32(k16[n((((cell * t.kv_heads) + kvh) * d) + j)]);
          logits[n(cell)] = (dot * scale) + m;
          max = std::max(max, logits[n(cell)]);
        }
        double sum = t.sinks ? std::exp(static_cast<double>(sink[n(h)]) - max) : 0.0;
        std::vector<double> out(n(d));
        for (std::int64_t cell = 0; cell < t.cells; ++cell) {
          if (logits[n(cell)] == -std::numeric_limits<double>::infinity()) continue;
          const double p = std::exp(logits[n(cell)] - max);
          sum += p;
          for (std::int64_t j = 0; j < d; ++j)
            out[n(j)] += p * ggml_fp16_to_fp32(v16[n((((cell * t.kv_heads) + kvh) * d) + j)]);
        }
        for (std::int64_t j = 0; j < d; ++j)
          want[n((((r * t.heads) + h) * d) + j)] = sum > 0.0 ? out[n(j)] / sum : 0.0;
      }
    }
    ExpectNmse(got, want, kFlashAttnNmse, "FA2 prefill attention");
    if (t.mask == Mask::kHiddenTile) {
      for (std::int64_t i = 0; i < 128 * t.heads * d; ++i) EXPECT_EQ(got[n(i)], 0.0F) << i;
    }
    if (t.mask == Mask::kEmptyRows) {
      // A row with nothing visible is exactly zero, with or without a sink.
      for (std::int64_t r = 3; r < t.rows; r += 7)
        for (std::int64_t j = 0; j < d * t.heads; ++j)
          EXPECT_EQ(got[n((r * t.heads * d) + j)], 0.0F) << "row " << r;
    }
  }
}

// XM2d: two sequences batched into one prompt node, as a two-request wave's
// chunk is: a block-diagonal causal mask, each sequence's rows seeing only its
// own cells (history then its rows). D256 with more 64-row tiles than
// multiprocessors takes the two-block 64 x 32 tile (all five layouts on GB10's
// 48; the last four on the RTX 3080 Ti's 80, asserted). Both sequences match the FP64
// reference, and the owner's output is bit-identical whatever the peer's rows
// and cells hold (no cross-request leak). Layouts: the sequences' rows and
// cells meeting on a tile edge or inside a tile, the owner first or second.
TEST_F(GgmlExtOpsTest, Fa2PrefillKeepsBatchedSequencesApart) {
  constexpr std::int64_t d = 256, heads = 16, kv_heads = 8;
  struct Layout {
    std::int64_t owner_rows, peer_rows, owner_past, peer_past;
    bool owner_first;
  };
  const std::array<Layout, 5> layouts = {{
      {128, 128, 300, 84, true},   // 2 x 128 rows: the rows meet on a tile edge
      {200, 184, 400, 112, true},  // rows and cells meet inside tiles
      {150, 234, 250, 6, false},   // the owner's rows and cells second
      {256, 256, 96, 416, true},   // the owner's cells end on a 32-cell edge
      {750, 0, 0, 18, true},       // one prompt, stale cells past its end (Gemma 4 26B's)
  }};
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  int sms = 0, major = 0, minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  for (std::size_t index = 0; index < layouts.size(); ++index) {
    const Layout l = layouts[index];
    const std::int64_t rows = l.owner_rows + l.peer_rows;
    // The tile these layouts exist for (the comment above's devices).
    if (sms <= 48 || (sms <= 80 && index > 0))
      ASSERT_EQ(kg::fa2::TileFor(static_cast<int>(d), (10 * major) + minor, sms,
                                 static_cast<int>(rows), static_cast<int>(heads), true)
                    .block_n,
                32);
    const std::int64_t owner_cells = l.owner_past + l.owner_rows;
    const std::int64_t cells = owner_cells + l.peer_past + l.peer_rows;
    SCOPED_TRACE(std::format("owner {}+{} peer {}+{} owner first {}", l.owner_past, l.owner_rows,
                             l.peer_past, l.peer_rows, l.owner_first));
    ASSERT_EQ(cells % 64, 0);
    const std::int64_t mask_rows = (rows + 31) / 32 * 32;
    const auto owner_row = [&](std::int64_t r) {
      return l.owner_first ? r < l.owner_rows : r >= l.peer_rows;
    };
    const auto owner_cell = [&](std::int64_t x) {
      return l.owner_first ? x < owner_cells : x >= cells - owner_cells;
    };
    // A row's and a cell's position within its own sequence.
    const auto row_pos = [&](std::int64_t r) {
      const bool owner = owner_row(r);
      const std::int64_t first = owner == l.owner_first ? 0 : (owner ? l.peer_rows : l.owner_rows);
      return (owner ? l.owner_past : l.peer_past) + r - first;
    };
    const auto cell_pos = [&](std::int64_t x) {
      const bool owner = owner_cell(x);
      return owner == l.owner_first ? x : x - (owner ? cells - owner_cells : owner_cells);
    };
    std::vector<float> maskf(n(cells * mask_rows), -std::numeric_limits<float>::infinity());
    for (std::int64_t r = 0; r < rows; ++r)
      for (std::int64_t x = 0; x < cells; ++x)
        if (owner_row(r) == owner_cell(x) && cell_pos(x) <= row_pos(r))
          maskf[n((r * cells) + x)] = 0.0F;
    const std::vector<ggml_fp16_t> mask16 = Halves(maskf);
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    std::array<std::vector<float>, 2> outputs;
    for (const std::uint64_t peer : {0U, 1U}) {
      // The owner's values fixed; the peer's from its own seed, larger in the second run.
      std::vector<float> q = Normal(401, n(d * heads * rows));
      std::vector<float> kf = Normal(402, n(d * cells * kv_heads));
      std::vector<float> vf = Normal(403, n(d * cells * kv_heads));
      const float sigma = peer == 0 ? 1.0F : 4.0F;
      const std::vector<float> pq = Normal(501 + peer, q.size(), sigma);
      const std::vector<float> pk = Normal(502 + peer, kf.size(), sigma);
      const std::vector<float> pv = Normal(503 + peer, vf.size(), sigma);
      const std::int64_t q_run = heads * d;
      const std::int64_t kv_run = kv_heads * d;
      for (std::int64_t r = 0; r < rows; ++r)
        if (!owner_row(r)) std::copy_n(pq.begin() + (r * q_run), q_run, q.begin() + (r * q_run));
      for (std::int64_t x = 0; x < cells; ++x)
        if (!owner_cell(x)) {
          std::copy_n(pk.begin() + (x * kv_run), kv_run, kf.begin() + (x * kv_run));
          std::copy_n(pv.begin() + (x * kv_run), kv_run, vf.begin() + (x * kv_run));
        }
      const std::vector<ggml_fp16_t> k16 = Halves(kf);
      const std::vector<ggml_fp16_t> v16 = Halves(vf);
      ggml_tensor* tq0 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, d, heads, rows), q);
      ggml_tensor* tq = ggml_permute(c(), tq0, 0, 2, 1, 3);
      ggml_tensor* tk0 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, kv_heads, cells), k16);
      ggml_tensor* tk = ggml_permute(c(), tk0, 0, 2, 1, 3);
      ggml_tensor* tv0 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, kv_heads, cells), v16);
      ggml_tensor* tv = ggml_permute(c(), tv0, 0, 2, 1, 3);
      ggml_tensor* tm = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, cells, mask_rows), mask16);
      ggml_tensor* node = ggml_flash_attn_ext(c(), tq, tk, tv, tm, scale, 0.0F, 0.0F);
      ggml_prec_set_acc(node, GGML_PREC_F32);
      Place(node);
      for (ggml_tensor* view : {tq, tk, tv}) view->data = view->view_src->data;
      ASSERT_TRUE(kg::CheckFlashAttnFa2(node).has_value());
      const auto plan = kg::PlanFlashAttnFa2(launch(), node);
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      Launched(kg::FlashAttnFa2(launch(), node), "FA2 prefill attention");
      outputs[peer] = Download(node);
      // FP64 reference over the F16 K and V, both sequences.
      std::vector<double> want(n(d * heads * rows));
      std::vector<double> logits(n(cells));
      for (std::int64_t h = 0; h < heads; ++h) {
        const std::int64_t kvh = h / (heads / kv_heads);
        for (std::int64_t r = 0; r < rows; ++r) {
          double max = -std::numeric_limits<double>::infinity();
          for (std::int64_t cell = 0; cell < cells; ++cell) {
            logits[n(cell)] = -std::numeric_limits<double>::infinity();
            if (maskf[n((r * cells) + cell)] != 0.0F) continue;
            double dot = 0.0;
            for (std::int64_t j = 0; j < d; ++j)
              dot += static_cast<double>(q[n((((r * heads) + h) * d) + j)]) *
                     ggml_fp16_to_fp32(k16[n((((cell * kv_heads) + kvh) * d) + j)]);
            logits[n(cell)] = dot * scale;
            max = std::max(max, logits[n(cell)]);
          }
          double sum = 0.0;
          std::vector<double> out(n(d));
          for (std::int64_t cell = 0; cell < cells; ++cell) {
            if (logits[n(cell)] == -std::numeric_limits<double>::infinity()) continue;
            const double p = std::exp(logits[n(cell)] - max);
            sum += p;
            for (std::int64_t j = 0; j < d; ++j)
              out[n(j)] += p * ggml_fp16_to_fp32(v16[n((((cell * kv_heads) + kvh) * d) + j)]);
          }
          for (std::int64_t j = 0; j < d; ++j)
            want[n((((r * heads) + h) * d) + j)] = out[n(j)] / sum;
        }
      }
      ExpectNmse(outputs[peer], want, kFlashAttnNmse, "FA2 prefill attention");
    }
    std::int64_t leaked = 0;
    for (std::int64_t r = 0; r < rows; ++r)
      if (owner_row(r))
        for (std::int64_t j = 0; j < heads * d; ++j)
          leaked += static_cast<std::int64_t>(outputs[0][n((r * heads * d) + j)] !=
                                              outputs[1][n((r * heads * d) + j)]);
    EXPECT_EQ(leaked, 0) << "owner values that changed with the peer's";
  }
}

// IMGB: an image batch's attention (ggml_flash_attn_ext's ne[3]: one
// independent attention an image, slice IMGB's spatial images axis), each
// image under its own mask plane (F16 [cells, rows, 1, images]: a padded
// prompt's hidden text rows differ by image) or one plane all images share.
// Every image matches its own FP64 reference, and an image's output is
// bit-identical whatever another image's queries, keys and values hold.
TEST_F(GgmlExtOpsTest, Fa2PrefillRunsImagesApart) {
  struct Case {
    std::int64_t head, heads, kv_heads, rows, cells, images;
    bool planes;  // a mask plane an image (else one shared plane)
  };
  const std::array<Case, 4> cases = {{
      {128, 6, 6, 300, 384, 3, true},
      {128, 4, 4, 130, 256, 2, false},
      {64, 8, 2, 200, 256, 4, true},
      {256, 4, 4, 140, 256, 2, true},
  }};
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  for (const Case& t : cases) {
    SCOPED_TRACE(std::format("D{} heads {}/{} rows {} cells {} images {} planes {}", t.head,
                             t.heads, t.kv_heads, t.rows, t.cells, t.images, t.planes));
    const std::int64_t d = t.head;
    const std::int64_t mask_rows = (t.rows + 31) / 32 * 32;
    const std::int64_t planes = t.planes ? t.images : 1;
    // Image i hides its last 20 * i cells from its rows below them (a
    // shorter prompt's padding) and its rows see cells up to row + 64.
    std::vector<float> maskf(n(t.cells * mask_rows * planes),
                             -std::numeric_limits<float>::infinity());
    for (std::int64_t i = 0; i < planes; ++i)
      for (std::int64_t r = 0; r < t.rows; ++r)
        for (std::int64_t x = 0; x < t.cells; ++x)
          if (x < t.cells - (20 * i) && x <= r + 64)
            maskf[n((((i * mask_rows) + r) * t.cells) + x)] = 0.0F;
    const std::vector<ggml_fp16_t> mask16 = Halves(maskf);
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    const std::int64_t q_image = d * t.heads * t.rows;
    const std::int64_t kv_image = d * t.kv_heads * t.cells;
    std::array<std::vector<float>, 2> outputs;
    for (const std::uint64_t peer : {0U, 1U}) {
      // Image 0's values fixed; the others' from their own seed, larger in the second run.
      std::vector<float> q = Normal(601, n(q_image * t.images));
      std::vector<float> kf = Normal(602, n(kv_image * t.images));
      std::vector<float> vf = Normal(603, n(kv_image * t.images));
      const float sigma = peer == 0 ? 1.0F : 4.0F;
      const std::vector<float> pq = Normal(701 + peer, q.size(), sigma);
      const std::vector<float> pk = Normal(702 + peer, kf.size(), sigma);
      std::copy(pq.begin() + q_image, pq.end(), q.begin() + q_image);
      std::copy(pk.begin() + kv_image, pk.end(), kf.begin() + kv_image);
      std::copy(pk.begin() + kv_image, pk.end(), vf.begin() + kv_image);
      const std::vector<ggml_fp16_t> k16 = Halves(kf);
      const std::vector<ggml_fp16_t> v16 = Halves(vf);
      ggml_tensor* tq = ggml_permute(
          c(), Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, t.heads, t.rows, t.images), q), 0, 2,
          1, 3);
      ggml_tensor* tk = ggml_permute(
          c(), Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, t.kv_heads, t.cells, t.images), k16),
          0, 2, 1, 3);
      ggml_tensor* tv = ggml_permute(
          c(), Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, t.kv_heads, t.cells, t.images), v16),
          0, 2, 1, 3);
      ggml_tensor* tm =
          Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, t.cells, mask_rows, 1, planes), mask16);
      ggml_tensor* node = ggml_flash_attn_ext(c(), tq, tk, tv, tm, scale, 0.0F, 0.0F);
      ggml_prec_set_acc(node, GGML_PREC_F32);
      Place(node);
      for (ggml_tensor* view : {tq, tk, tv}) view->data = view->view_src->data;
      const auto checked = kg::CheckFlashAttnFa2(node);
      ASSERT_TRUE(checked.has_value()) << checked.error().detail;
      const auto plan = kg::PlanFlashAttnFa2(launch(), node);
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      Launched(kg::FlashAttnFa2(launch(), node), "FA2 prefill attention");
      outputs[peer] = Download(node);  // [d, heads, rows, images]
      std::vector<double> want(outputs[peer].size());
      std::vector<double> logits(n(t.cells));
      for (std::int64_t i = 0; i < t.images; ++i) {
        const std::int64_t plane = t.planes ? i : 0;
        for (std::int64_t h = 0; h < t.heads; ++h) {
          const std::int64_t kvh = h / (t.heads / t.kv_heads);
          for (std::int64_t r = 0; r < t.rows; ++r) {
            double max = -std::numeric_limits<double>::infinity();
            for (std::int64_t x = 0; x < t.cells; ++x) {
              logits[n(x)] = -std::numeric_limits<double>::infinity();
              if (maskf[n((((plane * mask_rows) + r) * t.cells) + x)] != 0.0F) continue;
              double dot = 0.0;
              for (std::int64_t j = 0; j < d; ++j)
                dot +=
                    static_cast<double>(q[n((i * q_image) + (((r * t.heads) + h) * d) + j)]) *
                    ggml_fp16_to_fp32(k16[n((i * kv_image) + (((x * t.kv_heads) + kvh) * d) + j)]);
              logits[n(x)] = dot * scale;
              max = std::max(max, logits[n(x)]);
            }
            double sum = 0.0;
            std::vector<double> out(n(d));
            for (std::int64_t x = 0; x < t.cells; ++x) {
              if (logits[n(x)] == -std::numeric_limits<double>::infinity()) continue;
              const double p = std::exp(logits[n(x)] - max);
              sum += p;
              for (std::int64_t j = 0; j < d; ++j)
                out[n(j)] += p * ggml_fp16_to_fp32(
                                     v16[n((i * kv_image) + (((x * t.kv_heads) + kvh) * d) + j)]);
            }
            for (std::int64_t j = 0; j < d; ++j)
              want[n((i * q_image) + (((r * t.heads) + h) * d) + j)] = out[n(j)] / sum;
          }
        }
      }
      ExpectNmse(outputs[peer], want, kFlashAttnNmse, "FA2 prefill attention over images");
    }
    std::int64_t leaked = 0;
    for (std::int64_t j = 0; j < q_image; ++j)
      leaked += static_cast<std::int64_t>(outputs[0][n(j)] != outputs[1][n(j)]);
    EXPECT_EQ(leaked, 0) << "image 0 values that changed with the other images'";
  }
}

// XM2c: FA2 nodes on one mask share its tile classification for a run
// (executor.h PlanStepScoped): two masks interleaved as Gemma's local and
// global layers are, and a third read once. The shared run, and a captured
// graph replayed after the masks changed, write exactly the bytes each node
// writes alone (the classification is exact), and the plan shares nothing
// across a write of the mask, a prologue step, a lane step or a routed cut.
TEST_F(GgmlExtOpsTest, Fa2LayersShareTheirMaskClassification) {
  constexpr std::int64_t d = 128, heads = 8, kv_heads = 2, rows = 300, cells = 640;
  constexpr std::int64_t mask_rows = 320, past = cells - rows;
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  const auto mask_of = [&](int kind) {
    std::vector<float> m(n(cells * mask_rows), -std::numeric_limits<float>::infinity());
    for (std::int64_t r = 0; r < rows; ++r)
      for (std::int64_t c = 0; c < cells; ++c) {
        const std::int64_t pos = past + r;
        const bool visible = kind == 0   ? c <= pos
                             : kind == 1 ? c <= pos && pos - c < 160
                             : kind == 2 ? c <= pos && c / 96 == pos / 96
                                         : c <= pos && pos - c < 96;
        if (visible) m[n((r * cells) + c)] = 0.0F;
      }
    return Halves(m);
  };
  ggml_tensor* masks[3];
  for (int i = 0; i < 3; ++i)
    masks[i] = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, cells, mask_rows), mask_of(i));
  ggml_tensor* tk0 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, kv_heads, cells),
                           Halves(Normal(402, n(d * cells * kv_heads))));
  ggml_tensor* tv0 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, kv_heads, cells),
                           Halves(Normal(403, n(d * cells * kv_heads))));
  // Layers: global, local, global, local, global, then one on the third mask.
  constexpr std::array<int, 6> kLayerMask = {0, 1, 0, 1, 0, 2};
  kg::GraphPlan plan;
  std::vector<ggml_tensor*> nodes;
  for (std::size_t layer = 0; layer < kLayerMask.size(); ++layer) {
    ggml_tensor* tq0 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, d, heads, rows),
                             Normal(410 + layer, n(d * heads * rows)));
    ggml_tensor* tq = ggml_permute(c(), tq0, 0, 2, 1, 3);
    ggml_tensor* tk = ggml_permute(c(), tk0, 0, 2, 1, 3);
    ggml_tensor* tv = ggml_permute(c(), tv0, 0, 2, 1, 3);
    for (ggml_tensor* view : {tq, tk, tv}) view->data = view->view_src->data;
    ggml_tensor* node = ggml_flash_attn_ext(c(), tq, tk, tv, masks[kLayerMask[layer]],
                                            1.0F / std::sqrt(static_cast<float>(d)), 0.0F, 0.0F);
    ggml_prec_set_acc(node, GGML_PREC_F32);
    Place(node);
    ASSERT_TRUE(kg::CheckFlashAttnFa2(node).has_value());
    if (!kg::PlanFlashAttnFa2(launch(), node).has_value()) GTEST_SKIP() << "no FA2 tile here";
    nodes.push_back(node);
    plan.steps.push_back({.operation = llmp::ir::Primitive(llmp::ir::Op::kAttention),
                          .implementation = kg::kFlashAttnFa2Name,
                          .nodes = {node}});
  }
  const auto alone = [&] {
    std::vector<std::vector<float>> out;
    for (ggml_tensor* node : nodes) {
      Launched(kg::FlashAttnFa2(launch(), node), "FA2 alone");
      out.push_back(Download(node));
    }
    return out;
  };
  const auto clear = [&] {
    for (ggml_tensor* node : nodes)
      ASSERT_EQ(cudaMemset(node->data, 0xff, ggml_nbytes(node)), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  };
  const auto scoped = kg::PlanStepScoped(launch(), plan);
  ASSERT_TRUE(scoped.has_value()) << scoped.error().detail;
  EXPECT_EQ(scoped->buffers, 2U);
  ASSERT_EQ(scoped->entries.size(), 5U);  // the third mask's one node keeps its own
  const std::array<bool, 5> ready = {false, false, true, true, true};
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(scoped->entries[i].step, i);
    EXPECT_EQ(scoped->entries[i].ready, ready[i]) << i;
  }
  EXPECT_EQ(scoped->entries[0].offset, scoped->entries[2].offset);
  EXPECT_NE(scoped->entries[0].offset, scoped->entries[1].offset);
  auto registry = llmp::execution::Registry::Create(kg::Implementations());
  ASSERT_TRUE(registry.has_value());
  auto bound = kg::BoundGraph::Bind(*registry, plan);
  ASSERT_TRUE(bound.has_value()) << bound.error().detail;
  const auto scratch = kg::PlanScratch(launch(), plan);
  ASSERT_TRUE(scratch.has_value());
  const std::uint64_t base = kg::StepScopedBase(*scratch);
  ASSERT_LE(base + scoped->bytes, launch().scratch_size(0).value());
  ASSERT_TRUE(bound->Scope(*scoped, launch().workspace().base + base, base).has_value());
  EXPECT_EQ(bound->scoped_steps(), 5U);
  const auto want = alone();
  clear();
  ASSERT_TRUE(bound->Run(launch()).has_value());
  for (std::size_t i = 0; i < nodes.size(); ++i)
    ExpectSameBytes(Download(nodes[i]), want[i], std::format("shared layer {}", i));
  // A captured graph reclassifies at each replay: the masks change between.
  auto captured = launch().Capture([&](auto& context) { return bound->Run(context); });
  ASSERT_TRUE(captured.has_value()) << captured.error().detail;
  // Six attention kernels and three classifications (one a mask), not six.
  EXPECT_EQ(captured->nodes(), 9U);
  const auto upload = [&](ggml_tensor* mask, const std::vector<ggml_fp16_t>& values) {
    ASSERT_EQ(cudaMemcpy(mask->data, values.data(), ggml_nbytes(mask), cudaMemcpyHostToDevice),
              cudaSuccess);
  };
  upload(masks[0], mask_of(3));
  upload(masks[1], mask_of(2));
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto changed = alone();
  clear();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_TRUE(launch().Launch(*captured).has_value());
  for (std::size_t i = 0; i < nodes.size(); ++i)
    ExpectSameBytes(Download(nodes[i]), changed[i], std::format("replayed layer {}", i));
  for (std::size_t i = 0; i + 1 < nodes.size(); ++i)
    EXPECT_FALSE(std::ranges::equal(changed[i], want[i])) << "the mask change shows, layer " << i;
  EXPECT_FALSE(launch().faulted());

  // What ends or prevents sharing.
  const auto planned = [&](const kg::GraphPlan& p, std::span<const std::size_t> skipped,
                           std::span<const std::size_t> cuts) {
    auto s = kg::PlanStepScoped(launch(), p, skipped, cuts);
    EXPECT_TRUE(s.has_value());
    std::vector<std::pair<std::uint32_t, bool>> out;
    for (const auto& e : s->entries) out.emplace_back(e.step, e.ready);
    return out;
  };
  using Got = std::vector<std::pair<std::uint32_t, bool>>;
  {
    // A write into the global mask's storage after layer 2: layer 4 derives anew.
    kg::GraphPlan written = plan;
    ggml_tensor* source = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, cells, mask_rows));
    ggml_tensor* write = ggml_cpy(c(), source, masks[0]);
    written.steps.insert(written.steps.begin() + 3,
                         {.operation = llmp::ir::Primitive(llmp::ir::Op::kCont),
                          .implementation = "ggml.cpy",
                          .nodes = {write}});
    EXPECT_EQ(planned(written, {}, {}), (Got{{0, false}, {1, false}, {2, true}, {4, true}}));
  }
  {
    const std::array<std::size_t, 1> prologue = {0};
    EXPECT_EQ(planned(plan, prologue, {}), (Got{{1, false}, {2, false}, {3, true}, {4, true}}));
    const std::array<std::size_t, 1> cut = {2};
    EXPECT_EQ(planned(plan, {}, cut), (Got{{2, false}, {4, true}}));
    kg::GraphPlan laned = plan;
    laned.steps[2].lane = 1;
    // Lane-0 steps outside regions still share; the non-zero lane step is skipped.
    EXPECT_EQ(planned(laned, {}, {}), (Got{{0, false}, {1, false}, {3, true}, {4, true}}));
  }
}

// gpt-oss's prefill attention (D64, 64 query heads over 8 KV heads, F32
// sinks, 256-padded cells, one mask plane) takes the common MMA kernel's
// upstream GQA tile, 8 query heads of a KV head (ncols2 8) by 8 rows, at 64
// rows; a ratio of 4 takes K2's 4-head tile (ncols2 4) by 16 rows, and 4
// rows or fewer keep the group-one tile (F4, K2; fattn_mma.cu
// PlanFlashAttnMmaCommon).
TEST_F(GgmlExtOpsTest, CommonMmaGroupsEightQueryHeadsForGptOssPrefill) {
  struct Case {
    std::int64_t rows, heads, kv_heads;
    int group, columns;
  };
  for (const Case c : {Case{64, 64, 8, 8, 8}, Case{64, 64, 16, 4, 16}, Case{4, 64, 8, 1, 8}}) {
    SCOPED_TRACE(std::format("rows {} heads {} kv {}", c.rows, c.heads, c.kv_heads));
    auto arena = TensorArena::Create(16).value();
    auto* context = arena.context();
    std::uint64_t next = 1ULL << 40;
    const auto bound = [&next](ggml_tensor* tensor) {
      TensorArena::Bind(tensor, next);
      next += 1ULL << 32;
      return tensor;
    };
    constexpr std::int64_t kCells = 512;
    auto* q = bound(ggml_new_tensor_4d(context, GGML_TYPE_F32, 64, c.rows, c.heads, 1));
    auto* k = bound(ggml_new_tensor_4d(context, GGML_TYPE_F16, 64, kCells, c.kv_heads, 1));
    auto* v = bound(ggml_new_tensor_4d(context, GGML_TYPE_F16, 64, kCells, c.kv_heads, 1));
    auto* mask = bound(ggml_new_tensor_2d(context, GGML_TYPE_F16, kCells, c.rows));
    auto* node = bound(ggml_flash_attn_ext(context, q, k, v, mask, 0.125F, 0, 0));
    // Sinks where the tensor-core kernel takes them (whole groups of 8, RE-030).
    if ((c.heads / c.kv_heads) % 8 == 0)
      ggml_flash_attn_ext_add_sinks(node,
                                    bound(ggml_new_tensor_1d(context, GGML_TYPE_F32, c.heads)));
    ggml_prec_set_acc(node, GGML_PREC_F32);
    ASSERT_TRUE(kg::CheckFlashAttnMmaCommon(node).has_value());
    const auto plan = kg::PlanFlashAttnMmaCommon(launch(), node);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->head, 64);
    EXPECT_EQ(plan->group, c.group);
    EXPECT_EQ(plan->columns, c.columns);
  }
}

// The encoder towers' bidirectional attention (VEncFA): no mask, every
// query row over every cell, at the towers' head sizes (D72: Qwen3-VL and
// SigLIP, 16 heads; D64: Gemma 4 E4B's 12), MHA, cells that are not a
// multiple of any KV tile (the tail tile bounds itself), and query tiles of
// 8, 16, 32 and 64 rows. Each is held to an FP64 reference over the F16 K
// and V that sums exactly the real cells.
TEST_F(GgmlExtOpsTest, MasklessTowerAttentionMatchesTheReference) {
  struct Case {
    std::int64_t head, heads, rows;
    int columns;
  };
  const std::array<Case, 10> cases = {{
      {72, 16, 5, 8},
      {72, 16, 13, 16},
      {72, 16, 29, 32},
      {72, 16, 900, 64},
      {72, 16, 1111, 64},
      // 1,024 or more rows over cells that are a multiple of 256: where a
      // masked call takes the mask pre-pass; the maskless one has none.
      {72, 16, 1024, 64},
      // D64 follows upstream's four tiles (F9a: 64 rows beyond 32 query rows, as D72).
      {64, 12, 9, 16},
      {64, 12, 37, 64},
      {64, 12, 1111, 64},
      {64, 12, 1280, 64},
  }};
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  for (const Case& test : cases) {
    SCOPED_TRACE(std::format("D{} heads {} rows {}", test.head, test.heads, test.rows));
    const std::int64_t cells = test.rows;  // one image's patches attend each other
    const std::int64_t d = test.head;
    const std::vector<float> q = Normal(181, n(d * test.rows * test.heads));
    const std::vector<ggml_fp16_t> k16 = Halves(Normal(182, n(d * cells * test.heads)));
    const std::vector<ggml_fp16_t> v16 = Halves(Normal(183, n(d * cells * test.heads)));
    ggml_tensor* tq = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, test.rows, test.heads, 1), q);
    ggml_tensor* tk = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, test.heads, 1), k16);
    ggml_tensor* tv = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, test.heads, 1), v16);
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    ggml_tensor* node = ggml_flash_attn_ext(c(), tq, tk, tv, nullptr, scale, 0.0F, 0.0F);
    ggml_prec_set_acc(node, GGML_PREC_F32);
    Place(node);
    ASSERT_TRUE(kg::CheckFlashAttnMmaCommon(node).has_value());
    const auto plan = kg::PlanFlashAttnMmaCommon(launch(), node);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->group, 1);
    EXPECT_EQ(plan->columns, test.columns);
    EXPECT_FALSE(plan->mask_prepass);
    launch().ResetScratchPeak();
    Launched(kg::FlashAttnMmaCommon(launch(), node), "maskless tower attention");
    EXPECT_LE(launch().scratch_peak().value(), plan->scratch);
    const auto got = Download(node);
    // The output is [D, heads, rows].
    std::vector<double> want(n(d * test.heads * test.rows));
    std::vector<double> logits(n(cells));
    for (std::int64_t h = 0; h < test.heads; ++h) {
      for (std::int64_t r = 0; r < test.rows; ++r) {
        double max = -std::numeric_limits<double>::infinity();
        for (std::int64_t cell = 0; cell < cells; ++cell) {
          double dot = 0.0;
          for (std::int64_t j = 0; j < d; ++j)
            dot += static_cast<double>(q[n((((h * test.rows) + r) * d) + j)]) *
                   ggml_fp16_to_fp32(k16[n((((h * cells) + cell) * d) + j)]);
          logits[n(cell)] = dot * scale;
          max = std::max(max, logits[n(cell)]);
        }
        double sum = 0.0;
        std::vector<double> out(n(d));
        for (std::int64_t cell = 0; cell < cells; ++cell) {
          const double p = std::exp(logits[n(cell)] - max);
          sum += p;
          for (std::int64_t j = 0; j < d; ++j)
            out[n(j)] += p * ggml_fp16_to_fp32(v16[n((((h * cells) + cell) * d) + j)]);
        }
        for (std::int64_t j = 0; j < d; ++j)
          want[n((((r * test.heads) + h) * d) + j)] = out[n(j)] / sum;
      }
    }
    ExpectNmse(got, want, kFlashAttnNmse, "maskless tower attention");
  }
}

TEST_F(GgmlExtOpsTest, CommonMmaD96DecodeSplitKMatchesFp64) {
  struct Case {
    std::int64_t heads, kv_heads, cells, active_start, active_end;
    bool use_mask;
  };
  const std::array<Case, 4> cases = {{
      // Phi-3.5 MHA shape with causal trailing padding (splits > 1).
      {32, 32, 768, 0, 517, true},
      // Short context (splits == 1 direct write bypass) with leading+trailing mask.
      {32, 32, 128, 19, 103, true},
      // Maskless decode (splits > 1).
      {16, 16, 512, 0, 512, false},
      // GQA=4 decode with mask (splits > 1).
      {32, 8, 512, 5, 389, true},
  }};
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  constexpr std::int64_t kD = 96;
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const Case& tc = cases[ci];
    SCOPED_TRACE(std::format("case {} H{} KV{} C{} [{}, {}) mask={}", ci, tc.heads, tc.kv_heads,
                             tc.cells, tc.active_start, tc.active_end, tc.use_mask));
    const std::vector<float> q = Normal(static_cast<std::uint32_t>(301 + ci * 3), n(kD * tc.heads));
    const std::vector<ggml_fp16_t> k16 =
        Halves(Normal(static_cast<std::uint32_t>(302 + ci * 3), n(kD * tc.cells * tc.kv_heads)));
    const std::vector<ggml_fp16_t> v16 =
        Halves(Normal(static_cast<std::uint32_t>(303 + ci * 3), n(kD * tc.cells * tc.kv_heads)));
    ggml_tensor* tq = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kD, 1, tc.heads, 1), q);
    ggml_tensor* tk =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kD, tc.cells, tc.kv_heads, 1), k16);
    ggml_tensor* tv =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kD, tc.cells, tc.kv_heads, 1), v16);
    ggml_tensor* tm = nullptr;
    std::vector<float> mask_f32(n(tc.cells), 0.0F);
    if (tc.use_mask) {
      std::vector<ggml_fp16_t> mask16(n(tc.cells));
      for (std::int64_t cell = 0; cell < tc.cells; ++cell) {
        const float mv = (cell >= tc.active_start && cell < tc.active_end)
                             ? 0.0F
                             : -std::numeric_limits<float>::infinity();
        mask16[n(cell)] = ggml_fp32_to_fp16(mv);
        mask_f32[n(cell)] = ggml_fp16_to_fp32(mask16[n(cell)]);
      }
      tm = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, tc.cells, 1), mask16);
    }
    ggml_tensor* node = ggml_flash_attn_ext(c(), tq, tk, tv, tm, scale, 0.0F, 0.0F);
    ggml_prec_set_acc(node, GGML_PREC_F32);
    Place(node);
    ASSERT_TRUE(kg::CheckFlashAttnMmaCommon(node).has_value());
    const auto plan = kg::PlanFlashAttnMmaCommon(launch(), node);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->head, kD);
    EXPECT_EQ(plan->columns, 1);
    launch().ResetScratchPeak();
    Launched(kg::FlashAttnMmaCommon(launch(), node), "D96 decode split-K");
    EXPECT_LE(launch().scratch_peak().value(), plan->scratch);
    const auto got = Download(node);
    const std::int64_t gqa = tc.heads / tc.kv_heads;
    std::vector<double> want(n(kD * tc.heads), 0.0);
    std::vector<double> logits(n(tc.cells));
    for (std::int64_t h = 0; h < tc.heads; ++h) {
      const std::int64_t kvh = h / gqa;
      double max_l = -std::numeric_limits<double>::infinity();
      for (std::int64_t cell = 0; cell < tc.cells; ++cell) {
        if (std::isinf(mask_f32[n(cell)]) && mask_f32[n(cell)] < 0.0F) {
          logits[n(cell)] = -std::numeric_limits<double>::infinity();
          continue;
        }
        double dot = 0.0;
        for (std::int64_t j = 0; j < kD; ++j) {
          dot += static_cast<double>(q[n((h * kD) + j)]) *
                 ggml_fp16_to_fp32(k16[n((((kvh * tc.cells) + cell) * kD) + j)]);
        }
        logits[n(cell)] =
            (dot * static_cast<double>(scale)) + static_cast<double>(mask_f32[n(cell)]);
        max_l = std::max(max_l, logits[n(cell)]);
      }
      double sum = 0.0;
      std::vector<double> out(n(kD), 0.0);
      for (std::int64_t cell = 0; cell < tc.cells; ++cell) {
        if (!std::isfinite(logits[n(cell)])) continue;
        const double p = std::exp(logits[n(cell)] - max_l);
        sum += p;
        for (std::int64_t j = 0; j < kD; ++j) {
          out[n(j)] += p * ggml_fp16_to_fp32(v16[n((((kvh * tc.cells) + cell) * kD) + j)]);
        }
      }
      for (std::int64_t j = 0; j < kD; ++j) {
        want[n((h * kD) + j)] = sum > 0.0 ? (out[n(j)] / sum) : 0.0;
      }
    }
    ExpectNmse(got, want, kFlashAttnNmse, "D96 decode split-K");
  }
}

TEST_F(GgmlExtOpsTest, Tf32FlashAttentionMatchesReference) {
  struct Case {
    std::int64_t head, heads, kv_heads, nq, nk, batch;
    bool v_transposed;
    bool with_mask;
  };
  const std::array<Case, 7> cases = {{
      {64, 12, 12, 65, 65, 1, true, false},
      {72, 16, 16, 73, 73, 1, true, false},
      {80, 8, 4, 37, 51, 1, false, true},
      {88, 16, 16, 70, 70, 5, true, false},
      {96, 8, 8, 64, 96, 2, false, true},
      {112, 4, 4, 19, 35, 1, true, false},
      {128, 8, 8, 130, 130, 1, true, true},
  }};
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  for (const Case& test : cases) {
    SCOPED_TRACE(std::format("D{} h={} kvh={} nq={} nk={} b={} vt={} mask={}", test.head,
                             test.heads, test.kv_heads, test.nq, test.nk, test.batch,
                             test.v_transposed, test.with_mask));
    const std::int64_t d = test.head;
    const std::vector<float> q = Normal(211, n(d * test.nq * test.heads * test.batch));
    const std::vector<float> k = Normal(212, n(d * test.nk * test.kv_heads * test.batch));
    const std::vector<float> v = Normal(213, n(d * test.nk * test.kv_heads * test.batch));
    ggml_tensor* tq =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, test.nq, test.heads, test.batch), q);
    ggml_tensor* tk =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, test.nk, test.kv_heads, test.batch), k);
    ggml_tensor* tv = nullptr;
    if (test.v_transposed) {
      std::vector<float> vt(v.size());
      for (std::int64_t b = 0; b < test.batch; ++b)
        for (std::int64_t h = 0; h < test.kv_heads; ++h)
          for (std::int64_t cell = 0; cell < test.nk; ++cell)
            for (std::int64_t j = 0; j < d; ++j)
              vt[n((((b * test.kv_heads + h) * d + j) * test.nk) + cell)] =
                  v[n((((b * test.kv_heads + h) * test.nk + cell) * d) + j)];
      ggml_tensor* tv_raw =
          Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, test.nk, d, test.kv_heads, test.batch), vt);
      tv = ggml_transpose(c(), tv_raw);
    } else {
      tv = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, test.nk, test.kv_heads, test.batch), v);
    }
    std::vector<float> mask_vals;
    ggml_tensor* tmask = nullptr;
    if (test.with_mask) {
      mask_vals.resize(n(test.nk * test.nq));
      for (std::int64_t r = 0; r < test.nq; ++r)
        for (std::int64_t col = 0; col < test.nk; ++col)
          mask_vals[n(r * test.nk + col)] = (col > r + 16) ? -1.0e4F : 0.0F;
      tmask = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, test.nk, test.nq, 1, 1), mask_vals);
    }
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    ggml_tensor* node = ggml_flash_attn_ext(c(), tq, tk, tv, nullptr, scale, 0.0F, 0.0F);
    node->src[3] = tmask;
    ggml_prec_set_acc(node, GGML_PREC_F32);
    Place(node);
    ASSERT_TRUE(kg::CheckAttentionTf32(node).has_value());
    Launched(kg::AttentionTf32(launch(), node), "tf32 flash attention");
    const auto got = Download(node);
    std::vector<double> want(n(d * test.heads * test.nq * test.batch));
    std::vector<double> logits(n(test.nk));
    const std::int64_t gqa = test.heads / test.kv_heads;
    for (std::int64_t b = 0; b < test.batch; ++b) {
      for (std::int64_t h = 0; h < test.heads; ++h) {
        const std::int64_t kvh = h / gqa;
        for (std::int64_t r = 0; r < test.nq; ++r) {
          double max = -std::numeric_limits<double>::infinity();
          for (std::int64_t cell = 0; cell < test.nk; ++cell) {
            double dot = 0.0;
            for (std::int64_t j = 0; j < d; ++j)
              dot +=
                  static_cast<double>(q[n((((b * test.heads + h) * test.nq + r) * d) + j)]) *
                  static_cast<double>(k[n((((b * test.kv_heads + kvh) * test.nk + cell) * d) + j)]);
            double s = dot * scale;
            if (test.with_mask) s += static_cast<double>(mask_vals[n(r * test.nk + cell)]);
            logits[n(cell)] = s;
            max = std::max(max, s);
          }
          double sum = 0.0;
          std::vector<double> out(n(d));
          for (std::int64_t cell = 0; cell < test.nk; ++cell) {
            const double p = std::exp(logits[n(cell)] - max);
            sum += p;
            for (std::int64_t j = 0; j < d; ++j)
              out[n(j)] += p * static_cast<double>(
                                   v[n((((b * test.kv_heads + kvh) * test.nk + cell) * d) + j)]);
          }
          for (std::int64_t j = 0; j < d; ++j)
            want[n((((b * test.nq + r) * test.heads + h) * d) + j)] = out[n(j)] / sum;
        }
      }
    }
    ExpectNmse(got, want, kFlashAttnNmse, "tf32 flash attention");
  }
}

TEST_F(GgmlExtOpsTest, RelativeWindowAttnMatchesFp64) {
  struct Case {
    std::int64_t d, t, heads;
    std::uint32_t window;
    float softcap;
  };
  const std::array<Case, 3> cases = {{
      {128, 64, 4, 12, 50.0f},  // Gemma 4 audio fast Vec4<1> path
      {192, 33, 2, 8, 50.0f},   // Vec4<2> path
      {30, 25, 2, 10, 0.0f},    // General scalar path, no softcap
  }};
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  for (const Case& tc : cases) {
    const std::int64_t r = static_cast<std::int64_t>(tc.window) + 1;
    const std::vector<float> q = Normal(301, n(tc.d * tc.t * tc.heads));
    const std::vector<float> k = Normal(302, n(tc.d * tc.t * tc.heads));
    const std::vector<float> v = Normal(303, n(tc.d * tc.t * tc.heads));
    const std::vector<float> rel = Normal(304, n(tc.d * r * tc.heads));
    ggml_tensor* tq = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.d, tc.t, tc.heads), q);
    ggml_tensor* tk = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.d, tc.t, tc.heads), k);
    ggml_tensor* tv = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.d, tc.t, tc.heads), v);
    ggml_tensor* tr = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.d, r, tc.heads), rel);
    ggml_tensor* out = Place(kg::RelativeWindowAttn(c(), tq, tk, tv, tr, tc.window, tc.softcap));
    Launched(kg::RunRelativeWindowAttn(launch(), out), "relative window attention");
    const std::vector<float> got = Download(out);
    std::vector<double> want(got.size(), 0.0);
    for (std::int64_t h = 0; h < tc.heads; ++h) {
      for (std::int64_t p = 0; p < tc.t; ++p) {
        const std::int64_t count = std::min<std::int64_t>(p + 1, tc.window);
        std::vector<double> s(static_cast<std::size_t>(count));
        double mx = -std::numeric_limits<double>::infinity();
        for (std::int64_t m = 0; m < count; ++m) {
          const std::int64_t c_idx = p - m;
          const std::int64_t r_idx = static_cast<std::int64_t>(tc.window) - m;
          double dot = 0.0;
          for (std::int64_t i = 0; i < tc.d; ++i) {
            const double qv = q[n(((h * tc.t) + p) * tc.d + i)];
            const double kv = k[n(((h * tc.t) + c_idx) * tc.d + i)];
            const double rv = rel[n(((h * r) + r_idx) * tc.d + i)];
            dot += qv * (kv + rv);
          }
          const double sc = tc.softcap > 0.0f ? (tc.softcap * std::tanh(dot / tc.softcap)) : dot;
          s[n(m)] = sc;
          mx = std::max(mx, sc);
        }
        double sum = 0.0;
        for (double& sv : s) {
          sv = std::exp(sv - mx);
          sum += sv;
        }
        for (std::int64_t i = 0; i < tc.d; ++i) {
          double acc = 0.0;
          for (std::int64_t m = 0; m < count; ++m)
            acc += (s[n(m)] / sum) * v[n(((h * tc.t) + (p - m)) * tc.d + i)];
          want[n(((h * tc.t) + p) * tc.d + i)] = acc;
        }
      }
    }
    ExpectNmse(got, want, 1e-10, "relative window attention");
  }
}

TEST_F(GgmlExtOpsTest, ClampRmsNormMatchesFp64) {
  for (const bool weighted : {false, true}) {
    for (const std::int64_t width : {64, 192}) {
      constexpr std::int64_t kRows = 17;
      const std::vector<float> x = Normal(311, static_cast<std::size_t>(width * kRows));
      const std::vector<float> w = Normal(312, static_cast<std::size_t>(width));
      ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, kRows), x);
      ggml_tensor* tcl = Place(ggml_clamp(c(), tx, -0.5f, 0.75f));
      ggml_tensor* tn = Place(ggml_rms_norm(c(), tcl, 1e-6f));
      ggml_tensor* tw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), w);
      ggml_tensor* tm = weighted ? Place(ggml_mul(c(), tn, tw)) : nullptr;
      Launched(kg::RunClampRmsNorm(launch(), tcl, tn, tm), "clamp rms norm");
      const std::vector<float> got = Download(weighted ? tm : tn);
      std::vector<double> want(got.size(), 0.0);
      for (std::int64_t r = 0; r < kRows; ++r) {
        double ss = 0.0;
        for (std::int64_t i = 0; i < width; ++i) {
          const double v =
              std::clamp<double>(x[static_cast<std::size_t>(r * width + i)], -0.5, 0.75);
          ss += v * v;
        }
        const double sc = 1.0 / std::sqrt(ss / static_cast<double>(width) + 1e-6);
        for (std::int64_t i = 0; i < width; ++i) {
          const double v =
              std::clamp<double>(x[static_cast<std::size_t>(r * width + i)], -0.5, 0.75);
          want[static_cast<std::size_t>(r * width + i)] =
              weighted ? (v * sc * w[static_cast<std::size_t>(i)]) : (v * sc);
        }
      }
      ExpectNmse(got, want, 1e-10, "clamp rms norm");
    }
  }
}

TEST_F(GgmlExtOpsTest, GluClampBf16MatchesFp64) {
  for (const bool gelu : {false, true}) {
    for (const bool pre_clamp : {false, true}) {
      constexpr std::int64_t kN = 1024;
      const std::vector<float> g = Normal(321, kN);
      const std::vector<float> u = Normal(322, kN);
      ggml_tensor* tg = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kN), g);
      ggml_tensor* tu = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kN), u);
      ggml_tensor* tgc = pre_clamp ? Place(ggml_clamp(c(), tg, -0.8f, 0.8f)) : nullptr;
      ggml_tensor* tuc = pre_clamp ? Place(ggml_clamp(c(), tu, -0.7f, 0.9f)) : nullptr;
      ggml_tensor* tglu =
          Place(gelu ? ggml_geglu_split(c(), pre_clamp ? tgc : tg, pre_clamp ? tuc : tu)
                     : ggml_swiglu_split(c(), pre_clamp ? tgc : tg, pre_clamp ? tuc : tu));
      ggml_tensor* toc = Place(ggml_clamp(c(), tglu, -0.6f, 0.6f));
      ggml_tensor* tbf = Place(kg::ToBf16(c(), toc));
      Launched(kg::RunGluClampBf16(launch(), tgc, tuc, tglu, toc, tbf), "glu clamp bf16");
      const std::vector<ggml_bf16_t> raw = Download<ggml_bf16_t>(tbf);
      std::vector<float> got(kN);
      std::vector<double> want(kN);
      for (std::size_t i = 0; i < kN; ++i) {
        got[i] = ggml_bf16_to_fp32(raw[i]);
        double gv = pre_clamp ? std::clamp<double>(g[i], -0.8, 0.8) : static_cast<double>(g[i]);
        double uv = pre_clamp ? std::clamp<double>(u[i], -0.7, 0.9) : static_cast<double>(u[i]);
        double act = gelu
                         ? (0.5 * gv *
                            (1.0 + std::tanh(0.7978845608028654 * gv * (1.0 + 0.044715 * gv * gv))))
                         : (gv / (1.0 + std::exp(-gv)));
        want[i] = std::clamp<double>(act * uv, -0.6, 0.6);
      }
      ExpectNmse(got, want, 1e-4, "glu clamp bf16");
    }
  }
}

TEST_F(GgmlExtOpsTest, Rope2dMatchesFp64) {
  for (const bool neox : {false, true}) {
    for (const bool transpose : {false, true}) {
      constexpr std::int64_t kD = 64, kH = 4, kN = 19;
      const std::vector<float> x = Normal(331, static_cast<std::size_t>(kD * kH * kN));
      std::vector<std::int32_t> p0(kN), p1(kN);
      for (std::size_t i = 0; i < kN; ++i) {
        p0[i] = static_cast<std::int32_t>(i % 5);
        p1[i] = static_cast<std::int32_t>(i / 5);
      }
      ggml_tensor* tx = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kD, kH, kN), x);
      ggml_tensor* tp0 = Place<std::int32_t>(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kN), p0);
      ggml_tensor* tp1 = Place<std::int32_t>(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kN), p1);
      const int mode = neox ? GGML_ROPE_TYPE_NEOX : GGML_ROPE_TYPE_NORMAL;
      const float base = 10000.0f;
      const float scale1 = neox ? 1.0f : std::pow(base, -2.0f / static_cast<float>(kD));
      ggml_tensor* r1 = Place(ggml_rope_ext(c(), tx, tp0, nullptr, kD / 2, mode, 0, base, 1.0f,
                                            0.0f, 1.0f, 0.0f, 0.0f));
      ggml_tensor* r2 = Place(ggml_rope_ext(c(), r1, tp1, nullptr, kD / 2, mode, 0, base, scale1,
                                            0.0f, 1.0f, 0.0f, 0.0f));
      r2->op_params[15] = static_cast<std::int32_t>(kD / 2);
      ggml_tensor* cont =
          transpose ? Place(ggml_cont(c(), ggml_permute(c(), r2, 0, 2, 1, 3))) : nullptr;
      Launched(kg::RunRope2d(launch(), r1, r2, cont), "rope 2d");
      const std::vector<float> got = Download(transpose ? cont : r2);
      std::vector<double> want(got.size(), 0.0);
      for (std::int64_t t = 0; t < kN; ++t) {
        for (std::int64_t h = 0; h < kH; ++h) {
          const std::int64_t in_base = (t * kH + h) * kD;
          const std::int64_t out_base = transpose ? ((h * kN + t) * kD) : in_base;
          for (int axis = 0; axis < 2; ++axis) {
            const double pos = static_cast<double>(axis == 0 ? p0[static_cast<std::size_t>(t)]
                                                             : p1[static_cast<std::size_t>(t)]);
            const double sc = axis == 0 ? 1.0 : static_cast<double>(scale1);
            for (int i = 0; i < kD / 4; ++i) {
              const double theta =
                  pos *
                  std::pow(static_cast<double>(base), -2.0 * i / static_cast<double>(kD / 2)) * sc;
              const double cs = std::cos(theta);
              const double sn = std::sin(theta);
              const int i0 = neox ? (axis * (kD / 2) + i) : (axis * (kD / 2) + 2 * i);
              const int i1 = neox ? (i0 + kD / 4) : (i0 + 1);
              const double x0 = x[static_cast<std::size_t>(in_base + i0)];
              const double x1 = x[static_cast<std::size_t>(in_base + i1)];
              want[static_cast<std::size_t>(out_base + i0)] = x0 * cs - x1 * sn;
              want[static_cast<std::size_t>(out_base + i1)] = x0 * sn + x1 * cs;
            }
          }
        }
      }
      ExpectNmse(got, want, 1e-10, "rope 2d");
    }
  }
}

TEST_F(GgmlExtOpsTest, RopeNdTransposeInMatchesFp64) {
  for (const bool transpose : {false, true}) {
    constexpr std::int64_t kD = 128, kH = 4, kN = 37;
    // Source stored as [N, D, H] (N contiguous), permuted to [D, H, N] via leading Cont.
    const std::vector<float> src_ndh = Normal(577, static_cast<std::size_t>(kN * kD * kH));
    std::array<std::vector<std::int32_t>, 4> pos;
    for (std::size_t a = 0; a < 4; ++a) {
      pos[a].resize(kN);
      for (std::size_t i = 0; i < kN; ++i) {
        pos[a][i] = static_cast<std::int32_t>((i + a * 3) % (7 + a * 2));
      }
    }
    ggml_tensor* tsrc = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kN, kD, kH), src_ndh);
    ggml_tensor* lperm = ggml_permute(c(), tsrc, 2, 0, 1, 3);  // [D, H, N, 1]
    ggml_tensor* lead = Place(ggml_cont(c(), lperm));
    std::array<ggml_tensor*, 4> tp{};
    std::array<ggml_tensor*, 4> r{};
    const float base = 2000.0f;
    for (std::size_t a = 0; a < 4; ++a) {
      tp[a] = Place<std::int32_t>(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kN), pos[a]);
      ggml_tensor* in = (a == 0) ? lead : r[a - 1];
      r[a] = Place(ggml_rope_ext(c(), in, tp[a], nullptr, kD / 4, GGML_ROPE_TYPE_NORMAL, 0, base,
                                 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
      r[a]->op_params[15] = static_cast<std::int32_t>(a * static_cast<std::size_t>(kD / 4));
    }
    ggml_tensor* cont =
        transpose ? Place(ggml_cont(c(), ggml_permute(c(), r[3], 0, 2, 1, 3))) : nullptr;
    Launched(kg::RunRopeNd(launch(), r, cont, lead), "rope nd transpose in");
    const std::vector<float> got = Download(transpose ? cont : r[3]);
    std::vector<double> want(got.size(), 0.0);
    for (std::int64_t t = 0; t < kN; ++t) {
      for (std::int64_t h = 0; h < kH; ++h) {
        const std::int64_t out_base = transpose ? ((h * kN + t) * kD) : ((t * kH + h) * kD);
        for (std::size_t axis = 0; axis < 4; ++axis) {
          const double p = static_cast<double>(pos[axis][static_cast<std::size_t>(t)]);
          for (int i = 0; i < kD / 8; ++i) {
            const double theta =
                p * std::pow(static_cast<double>(base), -2.0 * i / static_cast<double>(kD / 4));
            const double cs = std::cos(theta);
            const double sn = std::sin(theta);
            const int i0 = static_cast<int>(axis) * static_cast<int>(kD / 4) + 2 * i;
            const int i1 = i0 + 1;
            const double x0 = src_ndh[static_cast<std::size_t>((h * kD + i0) * kN + t)];
            const double x1 = src_ndh[static_cast<std::size_t>((h * kD + i1) * kN + t)];
            want[static_cast<std::size_t>(out_base + i0)] = x0 * cs - x1 * sn;
            want[static_cast<std::size_t>(out_base + i1)] = x0 * sn + x1 * cs;
          }
        }
      }
    }
    ExpectNmse(got, want, 1e-10, "rope nd transpose in");
  }
}

TEST_F(GgmlExtOpsTest, QkvBiasRopeMatchesUnfused) {
  // 1. 7-node EXL3 Qwen2.5-0.5B C4 shape: F16 bias + F16->F32 convert + NEOX RoPE (Q & K)
  //    plus F16 V bias add, compared directly against unfused GGML ops.
  {
    constexpr std::int64_t kD = 64, kHq = 14, kHk = 2, kT = 4;
    const auto q_in_f32 = Normal(701, static_cast<std::size_t>(kD * kHq * kT));
    const auto q_bias_f32 = Normal(702, static_cast<std::size_t>(kD * kHq));
    const auto k_in_f32 = Normal(703, static_cast<std::size_t>(kD * kHk * kT));
    const auto k_bias_f32 = Normal(704, static_cast<std::size_t>(kD * kHk));
    const auto v_in_f32 = Normal(705, static_cast<std::size_t>(kD * kHk * kT));
    const auto v_bias_f32 = Normal(706, static_cast<std::size_t>(kD * kHk));
    const std::vector<std::int32_t> pos{0, 17, 128, 1025};

    ggml_tensor* tq_in =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kD * kHq, kT), Halves(q_in_f32));
    ggml_tensor* tq_bias =
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_F16, kD * kHq), Halves(q_bias_f32));
    ggml_tensor* tk_in =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kD * kHk, kT), Halves(k_in_f32));
    ggml_tensor* tk_bias =
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_F16, kD * kHk), Halves(k_bias_f32));
    ggml_tensor* tv_in =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kD * kHk, kT), Halves(v_in_f32));
    ggml_tensor* tv_bias =
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_F16, kD * kHk), Halves(v_bias_f32));
    ggml_tensor* tpos = Place<std::int32_t>(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kT), pos);

    // Unfused reference path.
    ggml_tensor* rq_add = Place(ggml_add(c(), tq_in, tq_bias));
    ggml_tensor* rq_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kD * kHq, kT));
    ggml_tensor* rq_conv = ggml_cpy(c(), rq_add, rq_dst);
    ggml_tensor* rq_rope =
        Place(ggml_rope_ext(c(), ggml_reshape_3d(c(), rq_conv, kD, kHq, kT), tpos, nullptr, kD,
                            GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    ggml_tensor* rk_add = Place(ggml_add(c(), tk_in, tk_bias));
    ggml_tensor* rk_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kD * kHk, kT));
    ggml_tensor* rk_conv = ggml_cpy(c(), rk_add, rk_dst);
    ggml_tensor* rk_rope =
        Place(ggml_rope_ext(c(), ggml_reshape_3d(c(), rk_conv, kD, kHk, kT), tpos, nullptr, kD,
                            GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    ggml_tensor* rv_add = Place(ggml_add(c(), tv_in, tv_bias));

    Launched(kg::Add(launch(), rq_add), "ref q_add");
    Launched(kg::Convert(launch(), rq_conv), "ref q_conv");
    Launched(kg::RopeExt(launch(), rq_rope), "ref q_rope");
    Launched(kg::Add(launch(), rk_add), "ref k_add");
    Launched(kg::Convert(launch(), rk_conv), "ref k_conv");
    Launched(kg::RopeExt(launch(), rk_rope), "ref k_rope");
    Launched(kg::Add(launch(), rv_add), "ref v_add");

    const std::vector<float> ref_q = Download(rq_rope);
    const std::vector<float> ref_k = Download(rk_rope);
    const std::vector<ggml_fp16_t> ref_v = Download<ggml_fp16_t>(rv_add);

    // Fused 7-node path.
    ggml_tensor* fq_add = Place(ggml_add(c(), tq_in, tq_bias));
    ggml_tensor* fq_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kD * kHq, kT));
    ggml_tensor* fq_conv = ggml_cpy(c(), fq_add, fq_dst);
    ggml_tensor* fq_rope =
        Place(ggml_rope_ext(c(), ggml_reshape_3d(c(), fq_conv, kD, kHq, kT), tpos, nullptr, kD,
                            GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    ggml_tensor* fk_add = Place(ggml_add(c(), tk_in, tk_bias));
    ggml_tensor* fk_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kD * kHk, kT));
    ggml_tensor* fk_conv = ggml_cpy(c(), fk_add, fk_dst);
    ggml_tensor* fk_rope =
        Place(ggml_rope_ext(c(), ggml_reshape_3d(c(), fk_conv, kD, kHk, kT), tpos, nullptr, kD,
                            GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    ggml_tensor* fv_add = Place(ggml_add(c(), tv_in, tv_bias));

    std::array<ggml_tensor*, 7> fused_nodes{fq_add,  fq_conv, fv_add, fk_add,
                                            fk_conv, fq_rope, fk_rope};
    Launched(kg::RunQkvBiasRope(launch(), fused_nodes), "fused qkv_bias_rope 7-node");

    const std::vector<float> got_q = Download(fq_rope);
    const std::vector<float> got_k = Download(fk_rope);
    const std::vector<ggml_fp16_t> got_v = Download<ggml_fp16_t>(fv_add);

    ASSERT_EQ(got_q.size(), ref_q.size());
    ASSERT_EQ(got_k.size(), ref_k.size());
    ASSERT_EQ(got_v.size(), ref_v.size());
    for (std::size_t i = 0; i < got_q.size(); ++i) EXPECT_NEAR(got_q[i], ref_q[i], 1e-5f);
    for (std::size_t i = 0; i < got_k.size(); ++i) EXPECT_NEAR(got_k[i], ref_k[i], 1e-5f);
    for (std::size_t i = 0; i < got_v.size(); ++i) EXPECT_EQ(got_v[i], ref_v[i]);
  }

  // 2. 5-node F32 biased Q+K+V with partial normal RoPE (n_dims < head_dim), plus
  //    2-node unbiased Q+K RoPE pair.
  {
    constexpr std::int64_t kD = 96, kDims = 64, kHq = 8, kHk = 2, kT = 5;
    const auto q_in = Normal(711, static_cast<std::size_t>(kD * kHq * kT));
    const auto q_bias = Normal(712, static_cast<std::size_t>(kD * kHq));
    const auto k_in = Normal(713, static_cast<std::size_t>(kD * kHk * kT));
    const auto k_bias = Normal(714, static_cast<std::size_t>(kD * kHk));
    const auto v_in = Normal(715, static_cast<std::size_t>(kD * kHk * kT));
    const auto v_bias = Normal(716, static_cast<std::size_t>(kD * kHk));
    const std::vector<std::int32_t> pos{3, 19, 42, 77, 512};

    ggml_tensor* tq_in = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kD * kHq, kT), q_in);
    ggml_tensor* tq_bias = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kD * kHq), q_bias);
    ggml_tensor* tk_in = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kD * kHk, kT), k_in);
    ggml_tensor* tk_bias = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kD * kHk), k_bias);
    ggml_tensor* tv_in = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kD * kHk, kT), v_in);
    ggml_tensor* tv_bias = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kD * kHk), v_bias);
    ggml_tensor* tpos = Place<std::int32_t>(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kT), pos);

    ggml_tensor* rq_add = Place(ggml_add(c(), tq_in, tq_bias));
    ggml_tensor* rq_rope =
        Place(ggml_rope_ext(c(), ggml_reshape_3d(c(), rq_add, kD, kHq, kT), tpos, nullptr, kDims,
                            GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    ggml_tensor* rk_add = Place(ggml_add(c(), tk_in, tk_bias));
    ggml_tensor* rk_rope =
        Place(ggml_rope_ext(c(), ggml_reshape_3d(c(), rk_add, kD, kHk, kT), tpos, nullptr, kDims,
                            GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    ggml_tensor* rv_add = Place(ggml_add(c(), tv_in, tv_bias));

    Launched(kg::Add(launch(), rq_add), "ref f32 q_add");
    Launched(kg::RopeExt(launch(), rq_rope), "ref f32 q_rope");
    Launched(kg::Add(launch(), rk_add), "ref f32 k_add");
    Launched(kg::RopeExt(launch(), rk_rope), "ref f32 k_rope");
    Launched(kg::Add(launch(), rv_add), "ref f32 v_add");

    const std::vector<float> ref_q = Download(rq_rope);
    const std::vector<float> ref_k = Download(rk_rope);
    const std::vector<float> ref_v = Download(rv_add);

    ggml_tensor* fq_add = Place(ggml_add(c(), tq_in, tq_bias));
    ggml_tensor* fq_rope =
        Place(ggml_rope_ext(c(), ggml_reshape_3d(c(), fq_add, kD, kHq, kT), tpos, nullptr, kDims,
                            GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    ggml_tensor* fk_add = Place(ggml_add(c(), tk_in, tk_bias));
    ggml_tensor* fk_rope =
        Place(ggml_rope_ext(c(), ggml_reshape_3d(c(), fk_add, kD, kHk, kT), tpos, nullptr, kDims,
                            GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    ggml_tensor* fv_add = Place(ggml_add(c(), tv_in, tv_bias));

    std::array<ggml_tensor*, 5> fused5{fq_add, fv_add, fk_add, fq_rope, fk_rope};
    Launched(kg::RunQkvBiasRope(launch(), fused5), "fused qkv_bias_rope 5-node");

    const std::vector<float> got_q = Download(fq_rope);
    const std::vector<float> got_k = Download(fk_rope);
    const std::vector<float> got_v = Download(fv_add);
    for (std::size_t i = 0; i < got_q.size(); ++i) EXPECT_NEAR(got_q[i], ref_q[i], 1e-5f);
    for (std::size_t i = 0; i < got_k.size(); ++i) EXPECT_NEAR(got_k[i], ref_k[i], 1e-5f);
    for (std::size_t i = 0; i < got_v.size(); ++i) EXPECT_EQ(got_v[i], ref_v[i]);

    // 2-node unbiased Q+K RoPE pair.
    ggml_tensor* uq_rope =
        Place(ggml_rope_ext(c(), ggml_reshape_3d(c(), rq_add, kD, kHq, kT), tpos, nullptr, kDims,
                            GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    ggml_tensor* uk_rope =
        Place(ggml_rope_ext(c(), ggml_reshape_3d(c(), rk_add, kD, kHk, kT), tpos, nullptr, kDims,
                            GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    std::array<ggml_tensor*, 2> fused2{uq_rope, uk_rope};
    Launched(kg::RunQkvBiasRope(launch(), fused2), "fused qkv_bias_rope 2-node");
    const std::vector<float> got_uq = Download(uq_rope);
    const std::vector<float> got_uk = Download(uk_rope);
    for (std::size_t i = 0; i < got_uq.size(); ++i) EXPECT_NEAR(got_uq[i], ref_q[i], 1e-5f);
    for (std::size_t i = 0; i < got_uk.size(); ++i) EXPECT_NEAR(got_uk[i], ref_k[i], 1e-5f);
  }
}

// A causal prompt chunk of 1,024 rows or more over 256-padded cells takes the
// mask pre-pass, which reads whole query tiles; the framework pads masks to 32
// rows (components/step.h kMaskRowAlign). Where the 64-row tiles' tail would
// read past them (rows 1,032: 1,056 mask rows, 17 tiles of 64 need 1,088), the
// group-one MMA runs its 32-row tile instead; at a whole number of 64-row
// tiles it keeps 64 (MLA-MHA2: the expanded MLA prompt form's K 128 / V 128
// and K 256 / V 256 at one query head a KV head). Each is held to an FP64
// reference over the F16 K and V.
TEST_F(GgmlExtOpsTest, CommonMmaTakesThirtyTwoRowTilesWhereTheMaskEndsInsideASixtyFourRowTile) {
  struct Case {
    std::int64_t head, rows;
    int columns;
  };
  constexpr std::int64_t kHeads = 4;
  constexpr std::int64_t kCells = 1280;
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  for (const Case test : {Case{128, 1032, 32}, Case{128, 1088, 64}, Case{256, 1032, 32}}) {
    SCOPED_TRACE(std::format("D{} rows {}", test.head, test.rows));
    const std::int64_t d = test.head;
    const std::int64_t mask_rows = (test.rows + 31) / 32 * 32;
    const std::int64_t past = kCells - test.rows;
    const std::vector<float> q = Normal(191, n(d * test.rows * kHeads));
    const std::vector<ggml_fp16_t> k16 = Halves(Normal(192, n(d * kCells * kHeads)));
    const std::vector<ggml_fp16_t> v16 = Halves(Normal(193, n(d * kCells * kHeads)));
    // Causal over the cells: row r sees cells up to past + r; the padding
    // rows see none.
    std::vector<ggml_fp16_t> mask16(n(kCells * mask_rows));
    for (std::int64_t r = 0; r < mask_rows; ++r)
      for (std::int64_t cell = 0; cell < kCells; ++cell)
        mask16[n((r * kCells) + cell)] = ggml_fp32_to_fp16(
            r < test.rows && cell <= past + r ? 0.0F : -std::numeric_limits<float>::infinity());
    ggml_tensor* tq = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, test.rows, kHeads, 1), q);
    ggml_tensor* tk = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, kCells, kHeads, 1), k16);
    ggml_tensor* tv = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, kCells, kHeads, 1), v16);
    ggml_tensor* tm = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kCells, mask_rows), mask16);
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    ggml_tensor* node = ggml_flash_attn_ext(c(), tq, tk, tv, tm, scale, 0.0F, 0.0F);
    ggml_prec_set_acc(node, GGML_PREC_F32);
    Place(node);
    ASSERT_TRUE(kg::CheckFlashAttnMmaCommon(node).has_value());
    const auto plan = kg::PlanFlashAttnMmaCommon(launch(), node);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->group, 1);
    EXPECT_EQ(plan->columns, test.columns);
    EXPECT_TRUE(plan->mask_prepass);
    launch().ResetScratchPeak();
    Launched(kg::FlashAttnMmaCommon(launch(), node), "causal group-one attention");
    EXPECT_LE(launch().scratch_peak().value(), plan->scratch);
    const auto got = Download(node);
    // The output is [D, heads, rows].
    std::vector<double> want(n(d * kHeads * test.rows));
    std::vector<double> logits(n(kCells));
    for (std::int64_t h = 0; h < kHeads; ++h) {
      for (std::int64_t r = 0; r < test.rows; ++r) {
        const std::int64_t seen = past + r + 1;
        double max = -std::numeric_limits<double>::infinity();
        for (std::int64_t cell = 0; cell < seen; ++cell) {
          double dot = 0.0;
          for (std::int64_t j = 0; j < d; ++j)
            dot += static_cast<double>(q[n((((h * test.rows) + r) * d) + j)]) *
                   ggml_fp16_to_fp32(k16[n((((h * kCells) + cell) * d) + j)]);
          logits[n(cell)] = dot * scale;
          max = std::max(max, logits[n(cell)]);
        }
        double sum = 0.0;
        std::vector<double> out(n(d));
        for (std::int64_t cell = 0; cell < seen; ++cell) {
          const double p = std::exp(logits[n(cell)] - max);
          sum += p;
          for (std::int64_t j = 0; j < d; ++j)
            out[n(j)] += p * ggml_fp16_to_fp32(v16[n((((h * kCells) + cell) * d) + j)]);
        }
        for (std::int64_t j = 0; j < d; ++j)
          want[n((((r * kHeads) + h) * d) + j)] = out[n(j)] / sum;
      }
    }
    ExpectNmse(got, want, kFlashAttnNmse, "causal group-one attention");
  }
}

// Muse Glimmer's attention (D128, 32 query heads over 2 KV heads, one mask
// plane, 256-padded cells) takes upstream's kernel choice
// (ggml_cuda_get_best_fattn_kernel, fattn.cu:632-664, on a device of Ada or
// later): the vector kernel for one row over cells below 8,192 (the sliding
// layers' decode), the tensor-core kernel with 8 query heads a tile ("grouped",
// ncols1 1, 2, 4 or 8 rows a head group) for the global layers' decode over
// 8,192 or more cells and for every row count above one. Each is held to an
// FP64 reference over the F16 K and V; a window mask (2,048 positions) and a
// causal one are both run (F3).
TEST_F(GgmlExtOpsTest, Head128GroupedAttentionTakesUpstreamsKernelChoiceAndMatchesTheReference) {
  struct Case {
    std::int64_t rows, cells, window;  // window 0: causal
    bool vector;
    int columns;
    std::int64_t head = 128, heads = 32, kv_heads = 2;
    int group = 8;  // query heads a tile
  };
  // D128 at 16 query heads a KV head (8-head tiles), and K2's 4-head tiles:
  // Llama 3.2 1B's D64 at 32 over 8, D128 at that ratio, and a ratio of 3
  // (a partial head tile) at both.
  const std::array<Case, 21> cases = {{
      {1, 512, 0, true, 0},
      {1, 2304, 2048, true, 0},
      {1, 8448, 0, false, 1},
      {1, 8448, 2048, false, 1},
      {2, 512, 0, false, 2},
      {3, 1024, 2048, false, 4},
      {4, 2304, 2048, false, 4},
      {7, 1024, 0, false, 8},
      {64, 1024, 0, false, 8},
      {96, 1536, 2048, false, 8},
      {512, 2560, 2048, false, 8},
      {5, 512, 0, false, 8, 64, 32, 8, 4},
      {9, 1024, 0, false, 16, 64, 32, 8, 4},
      {300, 2304, 2048, false, 16, 64, 32, 8, 4},
      {20, 1024, 0, false, 16, 64, 24, 8, 4},
      {1, 512, 0, false, 2, 128, 32, 8, 4},
      {3, 1024, 2048, false, 4, 128, 32, 8, 4},
      {7, 1024, 0, false, 8, 128, 32, 8, 4},
      {100, 1536, 0, false, 16, 128, 32, 8, 4},
      {9, 1024, 0, false, 16, 128, 24, 8, 4},
      {1, 512, 0, false, 2, 128, 24, 8, 4},
  }};
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  for (const Case& test : cases) {
    SCOPED_TRACE(std::format("D{} heads {}/{} rows {} cells {} window {}", test.head, test.heads,
                             test.kv_heads, test.rows, test.cells, test.window));
    const std::int64_t kHead = test.head, kHeads = test.heads, kKvHeads = test.kv_heads;
    const std::vector<float> q = Normal(171, n(kHead * test.rows * kHeads));
    const std::vector<ggml_fp16_t> k16 = Halves(Normal(172, n(kHead * test.cells * kKvHeads)));
    const std::vector<ggml_fp16_t> v16 = Halves(Normal(173, n(kHead * test.cells * kKvHeads)));
    std::vector<float> mask(n(test.cells * test.rows), -std::numeric_limits<float>::infinity());
    for (std::int64_t r = 0; r < test.rows; ++r) {
      const std::int64_t last = test.cells - test.rows + r - 37;  // the row's own position
      const std::int64_t first =
          test.window > 0 ? std::max<std::int64_t>(0, last - test.window + 1) : 0;
      for (std::int64_t cell = first; cell <= last; ++cell) mask[n((r * test.cells) + cell)] = 0.0f;
    }
    const std::vector<ggml_fp16_t> mask16 = Halves(mask);
    ggml_tensor* tq = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kHead, test.rows, kHeads, 1), q);
    ggml_tensor* tk =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kHead, test.cells, kKvHeads, 1), k16);
    ggml_tensor* tv =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kHead, test.cells, kKvHeads, 1), v16);
    ggml_tensor* tm =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, test.cells, test.rows, 1, 1), mask16);
    const float scale = 1.0F / std::sqrt(static_cast<float>(kHead));
    ggml_tensor* node = ggml_flash_attn_ext(c(), tq, tk, tv, tm, scale, 0.0F, 0.0F);
    ggml_prec_set_acc(node, GGML_PREC_F32);
    Place(node);
    if (test.vector) {
      ASSERT_TRUE(kg::PlanFlashAttnVecCommon(launch(), node).has_value());
      Launched(kg::FlashAttnVecCommon(launch(), node), "head 128 vector");
    } else {
      const auto plan = kg::PlanFlashAttnMmaCommon(launch(), node);
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      EXPECT_EQ(plan->group, test.group);
      EXPECT_EQ(plan->columns, test.columns);
      launch().ResetScratchPeak();
      Launched(kg::FlashAttnMmaCommon(launch(), node), "head 128 grouped");
      EXPECT_LE(launch().scratch_peak().value(), plan->scratch);
    }
    const auto got = Download(node);
    // The output is [D, heads, rows].
    std::vector<double> want(n(kHead * kHeads * test.rows));
    const std::int64_t gqa = kHeads / kKvHeads;
    std::vector<double> logits(n(test.cells));
    for (std::int64_t h = 0; h < kHeads; ++h) {
      const std::int64_t kh = h / gqa;
      for (std::int64_t r = 0; r < test.rows; ++r) {
        double max = -std::numeric_limits<double>::infinity();
        for (std::int64_t cell = 0; cell < test.cells; ++cell) {
          const float m = ggml_fp16_to_fp32(mask16[n((r * test.cells) + cell)]);
          if (std::isinf(m)) {
            logits[n(cell)] = -std::numeric_limits<double>::infinity();
            continue;
          }
          double dot = 0.0;
          for (std::int64_t d = 0; d < kHead; ++d) {
            dot += static_cast<double>(q[n((((h * test.rows) + r) * kHead) + d)]) *
                   ggml_fp16_to_fp32(k16[n((((kh * test.cells) + cell) * kHead) + d)]);
          }
          logits[n(cell)] = (dot * scale) + m;
          max = std::max(max, logits[n(cell)]);
        }
        double sum = 0.0;
        std::vector<double> out(n(kHead));
        for (std::int64_t cell = 0; cell < test.cells; ++cell) {
          if (std::isinf(logits[n(cell)])) continue;
          const double p = std::exp(logits[n(cell)] - max);
          sum += p;
          for (std::int64_t d = 0; d < kHead; ++d)
            out[n(d)] += p * ggml_fp16_to_fp32(v16[n((((kh * test.cells) + cell) * kHead) + d)]);
        }
        for (std::int64_t d = 0; d < kHead; ++d)
          want[n((((r * kHeads) + h) * kHead) + d)] = out[n(d)] / sum;
      }
    }
    ExpectNmse(got, want, kFlashAttnNmse, "head 128 grouped attention");
  }
}

TEST_F(GgmlExtOpsTest, Head192Value128GroupedAttentionMatchesTheReference) {
  struct Case {
    std::int64_t rows, cells, window;
    std::int64_t heads, kv_heads;
    bool sinks;
    int group, columns;
  };
  const std::array<Case, 11> cases = {{
      // Group 16 (GQA 16): decode 1/2/4 rows and prefill > 4 rows, causal + window + sinks.
      {1, 256, 0, 64, 4, false, 16, 1},
      {1, 1024, 0, 64, 4, false, 16, 1},
      {1, 8192, 0, 64, 4, false, 16, 1},
      {2, 512, 0, 64, 4, false, 16, 2},
      {4, 512, 0, 64, 4, false, 16, 4},
      {16, 1024, 0, 64, 4, true, 16, 4},
      // Group 8 (GQA 8): decode 1/2/4 rows and prefill > 4 rows, window + sinks.
      {1, 256, 128, 64, 8, true, 8, 1},
      {2, 512, 128, 64, 8, true, 8, 2},
      {4, 512, 128, 64, 8, false, 8, 4},
      {8, 1024, 0, 64, 8, true, 8, 8},
      // Non-multiple-of-8 GQA (GQA 4): retains group-1 fallback.
      {1, 256, 0, 16, 4, false, 1, 8},
  }};
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  constexpr std::int64_t kKd = 192;
  constexpr std::int64_t kVd = 128;
  for (const Case& test : cases) {
    SCOPED_TRACE(std::format("D192/128 heads {}/{} rows {} cells {} window {} sinks {}", test.heads,
                             test.kv_heads, test.rows, test.cells, test.window, test.sinks));
    const std::vector<float> q = Normal(191, n(kKd * test.rows * test.heads));
    const std::vector<ggml_fp16_t> k16 = Halves(Normal(192, n(kKd * test.cells * test.kv_heads)));
    const std::vector<ggml_fp16_t> v16 = Halves(Normal(193, n(kVd * test.cells * test.kv_heads)));
    std::vector<float> mask(n(test.cells * test.rows), -std::numeric_limits<float>::infinity());
    for (std::int64_t r = 0; r < test.rows; ++r) {
      const std::int64_t last = test.cells - test.rows + r - 17;
      const std::int64_t first =
          test.window > 0 ? std::max<std::int64_t>(0, last - test.window + 1) : 0;
      for (std::int64_t cell = first; cell <= last; ++cell) mask[n((r * test.cells) + cell)] = 0.0f;
    }
    const std::vector<ggml_fp16_t> mask16 = Halves(mask);
    std::vector<float> sinks;
    ggml_tensor* tsinks = nullptr;
    if (test.sinks) {
      sinks = Normal(194, n(test.heads));
      tsinks = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, test.heads), sinks);
    }
    ggml_tensor* tq =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kKd, test.rows, test.heads, 1), q);
    ggml_tensor* tk =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kKd, test.cells, test.kv_heads, 1), k16);
    ggml_tensor* tv =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kVd, test.cells, test.kv_heads, 1), v16);
    ggml_tensor* tm =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, test.cells, test.rows, 1, 1), mask16);
    const float scale = 1.0F / std::sqrt(static_cast<float>(kKd));
    ggml_tensor* node = ggml_flash_attn_ext(c(), tq, tk, tv, tm, scale, 0.0F, 0.0F);
    if (tsinks != nullptr) ggml_flash_attn_ext_add_sinks(node, tsinks);
    ggml_prec_set_acc(node, GGML_PREC_F32);
    Place(node);
    const auto plan = kg::PlanFlashAttnMmaCommon(launch(), node);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->group, test.group);
    EXPECT_EQ(plan->columns, test.columns);
    launch().ResetScratchPeak();
    Launched(kg::FlashAttnMmaCommon(launch(), node), "head 192/128 grouped");
    EXPECT_LE(launch().scratch_peak().value(), plan->scratch);
    const auto got = Download(node);
    std::vector<double> want(n(kVd * test.heads * test.rows));
    const std::int64_t gqa = test.heads / test.kv_heads;
    std::vector<double> logits(n(test.cells));
    for (std::int64_t h = 0; h < test.heads; ++h) {
      const std::int64_t kh = h / gqa;
      for (std::int64_t r = 0; r < test.rows; ++r) {
        double max = test.sinks ? static_cast<double>(sinks[n(h)])
                                : -std::numeric_limits<double>::infinity();
        for (std::int64_t cell = 0; cell < test.cells; ++cell) {
          const float m = ggml_fp16_to_fp32(mask16[n((r * test.cells) + cell)]);
          if (std::isinf(m)) {
            logits[n(cell)] = -std::numeric_limits<double>::infinity();
            continue;
          }
          double dot = 0.0;
          for (std::int64_t d = 0; d < kKd; ++d) {
            dot += static_cast<double>(q[n((((h * test.rows) + r) * kKd) + d)]) *
                   ggml_fp16_to_fp32(k16[n((((kh * test.cells) + cell) * kKd) + d)]);
          }
          logits[n(cell)] = (dot * scale) + m;
          max = std::max(max, logits[n(cell)]);
        }
        double sum = test.sinks ? std::exp(static_cast<double>(sinks[n(h)]) - max) : 0.0;
        std::vector<double> out(n(kVd));
        for (std::int64_t cell = 0; cell < test.cells; ++cell) {
          if (std::isinf(logits[n(cell)])) continue;
          const double p = std::exp(logits[n(cell)] - max);
          sum += p;
          for (std::int64_t d = 0; d < kVd; ++d)
            out[n(d)] += p * ggml_fp16_to_fp32(v16[n((((kh * test.cells) + cell) * kVd) + d)]);
        }
        for (std::int64_t d = 0; d < kVd; ++d)
          want[n((((r * test.heads) + h) * kVd) + d)] = out[n(d)] / sum;
      }
    }
    ExpectNmse(got, want, kFlashAttnNmse, "head 192/128 grouped attention");
  }
}

TEST_F(GgmlExtOpsTest, GemmaAndLegacyMmaPlansBoundTheLastPaddedKvTile) {
  // The pinned Ampere+ configurations use KV tiles of 64 at D256/group2
  // with eight query columns, 64 at D256/group8 with one query column,
  // 64 at D512/group8 with one query column, and 128 at unmasked D128/MHA
  // with eight query columns. Each case below has
  // a final safe 256-cell block after including the kernel's transient
  // addition of one extra KV tile before modulo. The next padding block
  // is refused. Only metadata is bound; admitted plans never run.
  struct Shape {
    std::int64_t d, rows, heads, kv_heads, kv_tile;
  };
  for (const Shape shape : {Shape{256, 8, 128, 64, 64}, Shape{256, 1, 1024, 128, 64},
                            Shape{512, 1, 512, 64, 64}, Shape{128, 8, 256, 256, 128}}) {
    SCOPED_TRACE(
        std::format("D{} rows{} heads{} KV{}", shape.d, shape.rows, shape.heads, shape.kv_heads));
    auto arena = TensorArena::Create(16).value();
    auto* context = arena.context();
    std::uint64_t next = 1ULL << 44;
    const auto bound = [&next](ggml_tensor* tensor) {
      TensorArena::Bind(tensor, next);
      next += 1ULL << 42;
      return tensor;
    };
    const std::int64_t dst_tiles = shape.kv_heads;
    const std::int64_t max_iterations = (1LL << 31) / (dst_tiles + 1);
    const std::int64_t cells = (max_iterations * shape.kv_tile / 256) * 256;
    EXPECT_LE((cells / shape.kv_tile) * (dst_tiles + 1), 1LL << 31);
    EXPECT_GT(((cells + 256) / shape.kv_tile) * (dst_tiles + 1), 1LL << 31);
    auto* q =
        bound(ggml_new_tensor_4d(context, GGML_TYPE_F32, shape.d, shape.rows, shape.heads, 1));
    auto* k = bound(ggml_new_tensor_4d(context, GGML_TYPE_F16, shape.d, cells, shape.kv_heads, 1));
    auto* v = bound(ggml_new_tensor_4d(context, GGML_TYPE_F16, shape.d, cells, shape.kv_heads, 1));
    for (auto* tensor : {k, v}) {
      tensor->nb[1] = 0;
      tensor->nb[2] = tensor->nb[3] = 16;
    }
    ggml_tensor* mask = nullptr;
    if (shape.d != 128) {
      mask = bound(ggml_new_tensor_2d(context, GGML_TYPE_F16, cells, shape.rows));
    }
    auto* node = bound(ggml_flash_attn_ext(context, q, k, v, mask, 1, 0, 0));
    if (mask != nullptr) {
      mask->nb[1] = 0;
      mask->nb[2] = mask->nb[3] = 16;
    }
    ggml_prec_set_acc(node, GGML_PREC_F32);
    const bool group2 = shape.heads / shape.kv_heads == 2;
    const auto check = [&] {
      if (shape.d == 128) return kg::CheckFlashAttnMma128(node);
      return group2 ? kg::CheckFlashAttnMmaGqa2(node) : kg::CheckFlashAttnMma(node);
    };
    const auto plan = [&] {
      if (shape.d == 128) return kg::PlanFlashAttnMma128(launch(), node);
      return group2 ? kg::PlanFlashAttnMmaGqa2(launch(), node)
                    : kg::PlanFlashAttnMma(launch(), node);
    };
    ASSERT_TRUE(check().has_value());
    const auto admitted = plan();
    ASSERT_TRUE(admitted.has_value()) << (admitted ? "" : admitted.error().detail);
    EXPECT_EQ(admitted->columns, shape.rows);
    k->ne[1] += 256;
    v->ne[1] += 256;
    if (mask != nullptr) mask->ne[0] += 256;
    ASSERT_TRUE(check().has_value());
    EXPECT_EQ(FailedCode(plan()), KernelError::kRejected);
    // The total-only endpoint is also refused: a last partial
    // partition can overflow kbc+iter_k or kb0_start+kbc_stop before
    // subtraction/modulo, even though total iterations fit signed int.
    const std::int64_t total_only_iterations = ((1LL << 31) - 1) / dst_tiles;
    k->ne[1] = v->ne[1] = (total_only_iterations * shape.kv_tile / 256) * 256;
    if (mask != nullptr) mask->ne[0] = k->ne[1];
    EXPECT_LE((k->ne[1] / shape.kv_tile) * dst_tiles, (1LL << 31) - 1);
    EXPECT_GT((k->ne[1] / shape.kv_tile) * (dst_tiles + 1), 1LL << 31);
    ASSERT_TRUE(check().has_value());
    EXPECT_EQ(FailedCode(plan()), KernelError::kRejected);
    EXPECT_FALSE(launch().faulted());
  }
}

TEST_F(GgmlExtOpsTest, UnpaddedD128CellsKeepThePinnedCeilingSumRepresentable) {
  // This unmasked primitive permits unpadded cells. Its pinned eight-query
  // configuration has 128-cell KV tiles and forms (ne11+127) in int.
  // Small output/Q storage and broadcast KV rows keep other bounds valid.
  // Only metadata is planned; these fictional addresses never execute.
  constexpr std::int64_t cells = (1LL << 31) - 128;
  auto arena = TensorArena::Create(16).value();
  auto* context = arena.context();
  std::uint64_t next = 1ULL << 44;
  const auto bound = [&next](ggml_tensor* tensor) {
    TensorArena::Bind(tensor, next);
    next += 1ULL << 42;
    return tensor;
  };
  auto* q = bound(ggml_new_tensor_3d(context, GGML_TYPE_F32, 128, 1, 1));
  auto* k = bound(ggml_new_tensor_3d(context, GGML_TYPE_F16, 128, cells, 1));
  auto* v = bound(ggml_new_tensor_3d(context, GGML_TYPE_F16, 128, cells, 1));
  for (auto* kv : {k, v}) {
    kv->nb[1] = 0;
    kv->nb[2] = kv->nb[3] = 16;
  }
  auto* node = bound(ggml_flash_attn_ext(context, q, k, v, nullptr, 1, 0, 0));
  ggml_prec_set_acc(node, GGML_PREC_F32);
  ASSERT_TRUE(kg::CheckFlashAttnMma128(node).has_value());
  const auto admitted = kg::PlanFlashAttnMma128(launch(), node);
  ASSERT_TRUE(admitted.has_value()) << (admitted ? "" : admitted.error().detail);
  EXPECT_EQ(admitted->columns, 8);
  EXPECT_EQ(cells + 127, (1LL << 31) - 1);
  k->ne[1] = v->ne[1] = cells + 1;
  ASSERT_TRUE(kg::CheckFlashAttnMma128(node).has_value());
  EXPECT_EQ(k->ne[1] + 127, 1LL << 31);
  EXPECT_EQ(FailedCode(kg::PlanFlashAttnMma128(launch(), node)), KernelError::kRejected);
  EXPECT_FALSE(launch().faulted());
}

TEST_F(GgmlExtOpsTest, GemmaAndLegacyVectorPlansBoundTailEfficiencyArithmetic) {
  // The pinned launcher multiplies its trial block count by 100 in int.
  // Probe the final 256-cell padding block admitted by that bound and the
  // next block at both the existing D64 and new D256 vector identities.
  // KV row/head broadcasts keep the symbolic backing spans small.
  for (const std::int64_t d : {64, 256}) {
    SCOPED_TRACE(d);
    auto arena = TensorArena::Create(16).value();
    auto* context = arena.context();
    std::uint64_t next = 1ULL << 44;
    const auto bound = [&next](ggml_tensor* tensor) {
      TensorArena::Bind(tensor, next);
      next += 1ULL << 42;
      return tensor;
    };
    const std::int64_t cells = d == 64 ? 85899264 : 343597312;
    auto* q = bound(ggml_new_tensor_3d(context, GGML_TYPE_F32, d, 1, 16));
    auto* k = bound(ggml_new_tensor_3d(context, GGML_TYPE_F16, d, cells, 8));
    auto* v = bound(ggml_new_tensor_3d(context, GGML_TYPE_F16, d, cells, 8));
    for (auto* tensor : {k, v}) {
      tensor->nb[1] = 0;
      tensor->nb[2] = tensor->nb[3] = 16;
    }
    auto* mask = bound(ggml_new_tensor_2d(context, GGML_TYPE_F16, cells, 1));
    auto* node = bound(ggml_flash_attn_ext(context, q, k, v, mask, 1, 0, 0));
    ggml_prec_set_acc(node, GGML_PREC_F32);
    const auto check = [&] {
      return d == 64 ? kg::CheckFlashAttnVec(node) : kg::CheckFlashAttnVec256(node);
    };
    const auto plan = [&] {
      return d == 64 ? kg::PlanFlashAttnVec(launch(), node)
                     : kg::PlanFlashAttnVec256(launch(), node);
    };
    ASSERT_TRUE(check().has_value());
    const auto admitted = plan();
    ASSERT_TRUE(admitted.has_value()) << (admitted ? "" : admitted.error().detail);
    k->ne[1] += 256;
    v->ne[1] += 256;
    mask->ne[0] += 256;
    for (int i = 1; i < GGML_MAX_DIMS; ++i) mask->nb[i] += 512;
    ASSERT_TRUE(check().has_value());
    EXPECT_EQ(FailedCode(plan()), KernelError::kRejected);
    EXPECT_FALSE(launch().faulted());
  }
}

TEST_F(GgmlExtOpsTest, GemmaLocalPrefillRefusesUnfundedQueryTilesBeforeSubmission) {
  constexpr std::int64_t rows = 1025, padded = 1056, cells = 1280, heads = 16;
  auto* q = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 256, rows, heads, 1),
                  Normal(361, static_cast<std::size_t>(256 * rows * heads), 0.1f));
  auto* k = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, 256, cells, heads / 2, 1),
                  Halves(Normal(362, static_cast<std::size_t>(256 * cells * heads / 2), 0.1f)));
  auto* v = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, 256, cells, heads / 2, 1),
                  Halves(Normal(363, static_cast<std::size_t>(256 * cells * heads / 2))));
  std::vector<float> visibility(static_cast<std::size_t>(cells * padded),
                                -std::numeric_limits<float>::infinity());
  for (std::int64_t row = 0; row < rows; ++row) {
    visibility[static_cast<std::size_t>(row * cells + row % cells)] = 0;
  }
  auto* mask = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, cells, padded), Halves(visibility));
  auto* node = Place(ggml_flash_attn_ext(c(), q, k, v, mask, 1, 0, 0));
  ggml_prec_set_acc(node, GGML_PREC_F32);
  ASSERT_EQ(cudaMemset(node->data, 0xAB, ggml_nbytes(node)), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  mask->ne[1] = rows;
  EXPECT_EQ(FailedCode(kg::PlanFlashAttnMmaGqa2(launch(), node)), KernelError::kRejected);
  EXPECT_EQ(FailedCode(kg::FlashAttnMmaGqa2(launch(), node)), KernelError::kRejected);
  const auto untouched = Download<std::uint8_t>(node);
  EXPECT_TRUE(std::ranges::all_of(untouched, [](std::uint8_t b) { return b == 0xAB; }));
  EXPECT_FALSE(launch().faulted());
  mask->ne[1] = padded;
  const auto plan = kg::PlanFlashAttnMmaGqa2(launch(), node);
  ASSERT_TRUE(plan.has_value());
  EXPECT_TRUE(plan->mask_prepass);
  EXPECT_EQ(plan->columns, 32);
  launch().ResetScratchPeak();
  Launched(kg::FlashAttnMmaGqa2(launch(), node), "funded partial-query prefill tile");
  EXPECT_LE(launch().scratch_peak().value(), plan->scratch);
  const auto got = Download(node);
  // Widen the actual uploaded F16 bytes. A single visible cell has the
  // independent mathematical result V; also require pinned-case agreement.
  const auto values = Download<ggml_fp16_t>(v);
  std::vector<double> want(got.size());
  for (std::int64_t row = 0; row < rows; ++row) {
    for (std::int64_t h = 0; h < heads; ++h) {
      for (std::int64_t i = 0; i < 256; ++i) {
        want[static_cast<std::size_t>((row * heads + h) * 256 + i)] = ggml_fp16_to_fp32(
            values[static_cast<std::size_t>(((h / 2) * cells + row % cells) * 256 + i)]);
      }
    }
  }
  Launched(launch().Run(llmp::base::Bytes(plan->scratch),
                        [node](ggml_backend_cuda_context& context) {
                          kg::detail::FlashAttnMmaCaseGqa2(32)(context, node);
                        }),
           "pinned partial-query prefill tile");
  const auto reference = Download(node);
  EXPECT_EQ(std::memcmp(got.data(), reference.data(), got.size() * sizeof(float)), 0);
  ExpectNmse(reference, want, kMulMatNmse, "pinned prefill single-visible-cell V reference");
  ExpectNmse(got, want, kMulMatNmse, "registered prefill single-visible-cell V reference");
}

TEST_F(GgmlExtOpsTest, EightStreamMmaMatchesTwoFourRootCohortPartitionsExactly) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "Owner implementation is GB10 only";
  for (const std::int64_t d : {256, 512})
    for (const std::int64_t cells : {256, 1024}) {
      SCOPED_TRACE(std::to_string(d) + "/" + std::to_string(cells));
      constexpr std::int64_t heads = 32, owners = 8;
      const auto kvh = heads / (d == 256 ? 2 : 8);
      const auto n = [](std::int64_t value) { return static_cast<std::size_t>(value); };
      auto arena = TensorArena::Create(128).value();
      auto* ctx = arena.context();
      auto* packed_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, owners),
                             Normal(8101, n(d * heads * owners), 0.25F));
      auto* q = ggml_permute(ctx, packed_q, 0, 2, 1, 3);
      TensorArena::Bind(q, reinterpret_cast<std::uintptr_t>(packed_q->data));
      const auto kdata = Halves(Normal(8102, n(d * kvh * cells * owners), 0.25F));
      const auto vdata = Halves(Normal(8103, n(d * kvh * cells * owners), 0.25F));
      auto* packed_k = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), kdata);
      auto* packed_v = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), vdata);
      auto* k = ggml_permute(ctx, packed_k, 0, 2, 1, 3);
      auto* v = ggml_permute(ctx, packed_v, 0, 2, 1, 3);
      TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(packed_k->data));
      TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(packed_v->data));
      std::vector<float> masks(n(cells * 32 * owners), -std::numeric_limits<float>::infinity());
      for (std::int64_t owner = 0; owner < owners; ++owner)
        for (std::int64_t cell = 0; cell < cells - 37 - owner * 3; ++cell)
          masks[n(owner * cells * 32 + cell)] = 0;
      auto* mask =
          Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, owners), Halves(masks));
      auto* whole = Place(ggml_flash_attn_ext(ctx, q, k, v, mask, 1, 0, 0));
      ggml_prec_set_acc(whole, GGML_PREC_F32);
      const auto full_plan = d == 256 ? kg::PlanFlashAttnMmaGqa2(launch(), whole)
                                      : kg::PlanFlashAttnMma(launch(), whole);
      ASSERT_TRUE(full_plan) << llmp::test_support::Failed(full_plan)->detail;
      ASSERT_EQ(full_plan->blocks % 2, 0);
      EXPECT_EQ(full_plan->columns, d == 256 ? 4 : 1);
      EXPECT_EQ(full_plan->group, d == 256 ? 2 : 8);
      EXPECT_FALSE(full_plan->sparse);
      const auto run_whole = [&](LaunchContext& l) {
        return d == 256 ? kg::FlashAttnMmaGqa2(l, whole) : kg::FlashAttnMma(l, whole);
      };
      std::array<kg::FlashAttnOwners, 2> quads;
      for (std::size_t quad = 0; quad < quads.size(); ++quad) {
        const auto first = quad * 4;
        const auto view = [&](ggml_tensor* tensor, std::array<std::int64_t, 4> ne) {
          const auto offset = first * tensor->nb[3];
          auto* slice = ggml_view_4d(ctx, tensor, ne[0], ne[1], ne[2], ne[3], tensor->nb[1],
                                     tensor->nb[2], tensor->nb[3], offset);
          TensorArena::Bind(slice, reinterpret_cast<std::uintptr_t>(tensor->data) + offset);
          return slice;
        };
        auto& in = quads[quad];
        in.q = view(q, {d, 1, heads, 4});
        in.mask = view(mask, {cells, 32, 1, 4});
        in.output = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, 4));
        in.logical_cohort = 8;
        for (std::size_t owner = 0; owner < 4; ++owner) {
          const auto part = n(d * kvh * cells);
          const auto begin = static_cast<std::ptrdiff_t>((first + owner) * part);
          const auto end = begin + static_cast<std::ptrdiff_t>(part);
          // Separate allocations authenticate actual roots; their bytes match
          // the corresponding planes of the contiguous eight-stream control.
          auto* raw_k = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                              std::vector<ggml_fp16_t>(kdata.begin() + begin, kdata.begin() + end));
          auto* raw_v = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                              std::vector<ggml_fp16_t>(vdata.begin() + begin, vdata.begin() + end));
          in.k[owner] = ggml_permute(ctx, raw_k, 0, 2, 1, 3);
          in.v[owner] = ggml_permute(ctx, raw_v, 0, 2, 1, 3);
          TensorArena::Bind(const_cast<ggml_tensor*>(in.k[owner]),
                            reinterpret_cast<std::uintptr_t>(raw_k->data));
          TensorArena::Bind(const_cast<ggml_tensor*>(in.v[owner]),
                            reinterpret_cast<std::uintptr_t>(raw_v->data));
        }
        const auto plan = kg::PlanFlashAttnOwners(launch(), in);
        ASSERT_TRUE(plan) << llmp::test_support::Failed(plan)->detail;
        EXPECT_EQ(plan->effective_cohort, 8U);
        const bool d512_splitk = d == 512 && kg::SupportsOwnerD512Gqa8SplitK(in);
        if (d512_splitk) {
          EXPECT_GT(plan->cohort_blocks, 0);
          EXPECT_EQ(plan->original.blocks, plan->cohort_blocks);
        } else {
          EXPECT_EQ(plan->cohort_blocks, full_plan->blocks);
          EXPECT_EQ(plan->original.blocks * 2, full_plan->blocks);
          const auto quad_tiles = static_cast<int>(kvh) * 4;
          EXPECT_EQ(plan->original.blocks % quad_tiles == 0,
                    full_plan->blocks % (quad_tiles * 2) == 0);
        }
        std::cout << "OWNER_C8_PLAN D=" << d << " cells=" << cells
                  << " full_blocks=" << full_plan->blocks
                  << " quad_blocks=" << plan->original.blocks
                  << " effective_cohort=" << plan->effective_cohort
                  << " scratch=" << plan->original.scratch << '\n';
        auto legacy = in;
        legacy.logical_cohort = 4;
        const auto legacy_plan = kg::PlanFlashAttnOwners(launch(), legacy);
        ASSERT_TRUE(legacy_plan);
        EXPECT_EQ(legacy_plan->effective_cohort, 4U);
        EXPECT_LE(plan->original.scratch, legacy_plan->original.scratch);
        launch().ResetScratchPeak();
        ASSERT_TRUE(kg::FlashAttnOwnerRoots(launch(), in));
        EXPECT_LE(launch().scratch_peak().value(), plan->original.scratch);
      }
      ASSERT_TRUE(run_whole(launch()));
      const auto expected = Download(whole);
      EXPECT_TRUE(std::ranges::all_of(expected, [](float x) { return std::isfinite(x); }));
      const bool d512_splitk = d == 512 && kg::SupportsOwnerD512Gqa8SplitK(quads[0]);
      const auto compare = [&] {
        for (std::size_t quad = 0; quad < quads.size(); ++quad) {
          const auto actual = Download(quads[quad].output);
          const auto offset = quad * actual.size();
          if (d512_splitk) {
            std::vector<double> ref(
                expected.begin() + static_cast<std::ptrdiff_t>(offset),
                expected.begin() + static_cast<std::ptrdiff_t>(offset + actual.size()));
            ExpectNmse(actual, ref, 1e-6, "owner C8 D512 Split-K");
          } else {
            EXPECT_EQ(
                std::memcmp(actual.data(), expected.data() + offset, actual.size() * sizeof(float)),
                0);
          }
        }
      };
      compare();
      auto graph = launch().Capture([&](LaunchContext& l) -> std::expected<void, KernelFailure> {
        if (auto r = run_whole(l); !r) return r;
        for (const auto& quad : quads)
          if (auto r = kg::FlashAttnOwnerRoots(l, quad); !r) return r;
        return {};
      });
      ASSERT_TRUE(graph);
      ASSERT_TRUE(launch().Launch(*graph));
      EXPECT_EQ(std::memcmp(Download(whole).data(), expected.data(), expected.size() * 4), 0);
      compare();
    }
}

TEST_F(GgmlExtOpsTest, TwelveStreamMmaMatchesThreeFourRootCohortPartitionsExactly) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "Owner implementation is GB10 only";
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, launch().device()),
            cudaSuccess);
  ASSERT_GT(sms, 0);
  for (const std::int64_t heads : {16, 32})
    for (const std::int64_t d : {256, 512})
      for (const std::int64_t cells : {256, 1024}) {
        SCOPED_TRACE(std::to_string(heads) + "/" + std::to_string(d) + "/" + std::to_string(cells));
        constexpr std::int64_t owners = 12;
        const auto kvh = heads / (d == 256 ? 2 : 8);
        const auto n = [](std::int64_t value) { return static_cast<std::size_t>(value); };
        auto arena = TensorArena::Create(128).value();
        auto* ctx = arena.context();
        auto* packed_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, owners),
                               Normal(12101, n(d * heads * owners), 0.25F));
        auto* q = ggml_permute(ctx, packed_q, 0, 2, 1, 3);
        TensorArena::Bind(q, reinterpret_cast<std::uintptr_t>(packed_q->data));
        const auto kdata = Halves(Normal(12102, n(d * kvh * cells * owners), 0.25F));
        const auto vdata = Halves(Normal(12103, n(d * kvh * cells * owners), 0.25F));
        auto* packed_k =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), kdata);
        auto* packed_v =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), vdata);
        auto* k = ggml_permute(ctx, packed_k, 0, 2, 1, 3);
        auto* v = ggml_permute(ctx, packed_v, 0, 2, 1, 3);
        TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(packed_k->data));
        TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(packed_v->data));
        std::vector<float> masks(n(cells * 32 * owners), -std::numeric_limits<float>::infinity());
        for (std::int64_t owner = 0; owner < owners; ++owner)
          for (std::int64_t cell = 0; cell < cells - 37 - owner * 3; ++cell)
            masks[n(owner * cells * 32 + cell)] = 0;
        auto* mask =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, owners), Halves(masks));
        auto* whole = Place(ggml_flash_attn_ext(ctx, q, k, v, mask, 1, 0, 0));
        ggml_prec_set_acc(whole, GGML_PREC_F32);
        const auto full_plan = d == 256 ? kg::PlanFlashAttnMmaGqa2(launch(), whole)
                                        : kg::PlanFlashAttnMma(launch(), whole);
        ASSERT_TRUE(full_plan) << llmp::test_support::Failed(full_plan)->detail;
        ASSERT_EQ(full_plan->blocks % 3, 0);
        EXPECT_EQ(full_plan->columns, d == 256 ? 4 : 1);
        EXPECT_EQ(full_plan->group, d == 256 ? 2 : 8);
        EXPECT_FALSE(full_plan->sparse);
        EXPECT_TRUE(full_plan->mask_prepass);
        const auto run_whole = [&](LaunchContext& l) {
          return d == 256 ? kg::FlashAttnMmaGqa2(l, whole) : kg::FlashAttnMma(l, whole);
        };
        std::array<kg::FlashAttnOwners, 3> quads;
        std::array<kg::FlashAttnOwnersPlan, 3> plans;
        auto scratch = full_plan->scratch;
        for (std::size_t quad = 0; quad < quads.size(); ++quad) {
          const auto first = quad * 4;
          const auto view = [&](ggml_tensor* tensor, std::array<std::int64_t, 4> ne) {
            const auto offset = first * tensor->nb[3];
            auto* slice = ggml_view_4d(ctx, tensor, ne[0], ne[1], ne[2], ne[3], tensor->nb[1],
                                       tensor->nb[2], tensor->nb[3], offset);
            TensorArena::Bind(slice, reinterpret_cast<std::uintptr_t>(tensor->data) + offset);
            return slice;
          };
          auto& in = quads[quad];
          in.q = view(q, {d, 1, heads, 4});
          in.mask = view(mask, {cells, 32, 1, 4});
          in.output = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, 4));
          in.logical_cohort = 12;
          for (std::size_t owner = 0; owner < 4; ++owner) {
            const auto part = n(d * kvh * cells);
            const auto begin = static_cast<std::ptrdiff_t>((first + owner) * part);
            const auto end = begin + static_cast<std::ptrdiff_t>(part);
            // Separate allocations authenticate actual roots; their bytes match
            // the corresponding planes of the contiguous twelve-stream control.
            auto* raw_k =
                Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                      std::vector<ggml_fp16_t>(kdata.begin() + begin, kdata.begin() + end));
            auto* raw_v =
                Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                      std::vector<ggml_fp16_t>(vdata.begin() + begin, vdata.begin() + end));
            in.k[owner] = ggml_permute(ctx, raw_k, 0, 2, 1, 3);
            in.v[owner] = ggml_permute(ctx, raw_v, 0, 2, 1, 3);
            TensorArena::Bind(const_cast<ggml_tensor*>(in.k[owner]),
                              reinterpret_cast<std::uintptr_t>(raw_k->data));
            TensorArena::Bind(const_cast<ggml_tensor*>(in.v[owner]),
                              reinterpret_cast<std::uintptr_t>(raw_v->data));
          }
          const auto plan = kg::PlanFlashAttnOwners(launch(), in);
          ASSERT_TRUE(plan) << llmp::test_support::Failed(plan)->detail;
          EXPECT_EQ(plan->effective_cohort, 12U);
          EXPECT_EQ(plan->original.head, full_plan->head);
          EXPECT_EQ(plan->original.columns, full_plan->columns);
          EXPECT_EQ(plan->original.group, full_plan->group);
          EXPECT_FALSE(plan->original.sparse);
          const bool d512_splitk = d == 512 && kg::SupportsOwnerD512Gqa8SplitK(in);
          if (d512_splitk) {
            EXPECT_GT(plan->cohort_blocks, 0);
            EXPECT_EQ(plan->original.blocks, plan->cohort_blocks);
          } else {
            EXPECT_EQ(plan->original.mask_prepass, full_plan->mask_prepass);
            EXPECT_GT(plan->original_blocks_per_sm, 0);
            EXPECT_GT(plan->owner_blocks_per_sm, 0);
            EXPECT_EQ(plan->cohort_blocks, full_plan->blocks);
            EXPECT_EQ(plan->original.blocks * 3, full_plan->blocks);
            const auto quad_tiles = static_cast<int>(kvh) * 4;
            EXPECT_EQ(plan->original.blocks % quad_tiles == 0,
                      full_plan->blocks % (quad_tiles * 3) == 0);
          }
          std::cout << "OWNER_C12_PLAN heads=" << heads << " D=" << d << " cells=" << cells
                    << " sms=" << sms << " original_blocks_per_sm=" << plan->original_blocks_per_sm
                    << " owner_blocks_per_sm=" << plan->owner_blocks_per_sm
                    << " full_blocks=" << full_plan->blocks
                    << " quad_blocks=" << plan->original.blocks
                    << " effective_cohort=" << plan->effective_cohort
                    << " scratch=" << plan->original.scratch << '\n';
          auto legacy = in;
          legacy.logical_cohort = 4;
          const auto legacy_plan = kg::PlanFlashAttnOwners(launch(), legacy);
          ASSERT_TRUE(legacy_plan);
          EXPECT_EQ(legacy_plan->effective_cohort, 4U);
          EXPECT_LE(plan->original.scratch, legacy_plan->original.scratch);
          plans[quad] = *plan;
          scratch = std::max(scratch, plan->original.scratch);
        }
        // Sequential launches reuse the same explicitly funded
        // workspace. Do not fund three simultaneous quad workspaces or borrow
        // the fixture's larger pool for this proof.
        auto context = LaunchContext::Create(launch().device(), *execution_, stream_,
                                             {.base = Allocate(scratch), .size = Bytes(scratch)});
        ASSERT_TRUE(context) << llmp::test_support::Failed(context)->detail;
        auto& bounded = **context;
        EXPECT_EQ(bounded.workspace().size.value(), scratch);
        EXPECT_TRUE(bounded.UsesStream(*execution_, stream_));
        const auto submission = execution_->Submission(stream_);
        ASSERT_TRUE(submission);
        const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
        ASSERT_EQ(cudaMemsetAsync(whole->data, 0xFF, ggml_nbytes(whole), stream), cudaSuccess);
        for (std::size_t quad = 0; quad < quads.size(); ++quad) {
          ASSERT_EQ(cudaMemsetAsync(quads[quad].output->data, 0xFF, ggml_nbytes(quads[quad].output),
                                    stream),
                    cudaSuccess);
          bounded.ResetScratchPeak();
          ASSERT_TRUE(kg::FlashAttnOwnerRoots(bounded, quads[quad]));
          EXPECT_LE(bounded.scratch_peak().value(), plans[quad].original.scratch);
        }
        bounded.ResetScratchPeak();
        ASSERT_TRUE(run_whole(bounded));
        EXPECT_LE(bounded.scratch_peak().value(), full_plan->scratch);
        const auto expected = Download(whole);
        EXPECT_TRUE(std::ranges::all_of(expected, [](float x) { return std::isfinite(x); }));
        const bool d512_splitk = d == 512 && kg::SupportsOwnerD512Gqa8SplitK(quads[0]);
        const auto compare = [&] {
          for (std::size_t quad = 0; quad < quads.size(); ++quad) {
            const auto actual = Download(quads[quad].output);
            const auto offset = quad * actual.size();
            if (d512_splitk) {
              std::vector<double> ref(
                  expected.begin() + static_cast<std::ptrdiff_t>(offset),
                  expected.begin() + static_cast<std::ptrdiff_t>(offset + actual.size()));
              ExpectNmse(actual, ref, 1e-6, "owner C12 D512 Split-K");
            } else {
              EXPECT_EQ(std::memcmp(actual.data(), expected.data() + offset,
                                    actual.size() * sizeof(float)),
                        0);
            }
          }
        };
        compare();
        bounded.ResetScratchPeak();
        auto graph = bounded.Capture([&](LaunchContext& l) -> std::expected<void, KernelFailure> {
          if (auto r = run_whole(l); !r) return r;
          for (const auto& quad : quads)
            if (auto r = kg::FlashAttnOwnerRoots(l, quad); !r) return r;
          return {};
        });
        ASSERT_TRUE(graph) << llmp::test_support::Failed(graph)->detail;
        EXPECT_LE(bounded.scratch_peak().value(), scratch);
        for (int replay = 0; replay < 2; ++replay) {
          SCOPED_TRACE("capture replay " + std::to_string(replay));
          ASSERT_EQ(cudaMemsetAsync(whole->data, 0xFF, ggml_nbytes(whole), stream), cudaSuccess);
          for (const auto& quad : quads)
            ASSERT_EQ(cudaMemsetAsync(quad.output->data, 0xFF, ggml_nbytes(quad.output), stream),
                      cudaSuccess);
          ASSERT_TRUE(bounded.Launch(*graph));
          EXPECT_EQ(
              std::memcmp(Download(whole).data(), expected.data(), expected.size() * sizeof(float)),
              0);
          compare();
        }
        EXPECT_FALSE(bounded.faulted());
        Finish();
      }
}

TEST(FlashAttnOwnersPartitionTest, WideMultirowBoundDoesNotWidenDecodeOrOtherGrids) {
  EXPECT_TRUE(kg::detail::PlanOwnerPartition(96, 512, 4, 2, true));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 513, 4, 2, true));
  EXPECT_TRUE(kg::detail::PlanOwnerPartition(96, 4096, 16, 2, true, true));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 4097, 16, 2, true, true));
  for (const int tiles : {4, 8, 12, 16})
    EXPECT_TRUE(kg::detail::PlanOwnerPartition(96, 4096, tiles, 2, true, true));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 4096, 6, 2, true, true));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 4096, 16, 3, true, true));
}

TEST(FlashAttnOwnersPartitionTest, LargerQueryTilesDoNotWidenTheKvOrDecodeBounds) {
  EXPECT_TRUE(kg::detail::PlanOwnerPartition(96, 512, 32, 2, true, false, 8));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 513, 32, 2, true, false, 8));
  EXPECT_TRUE(kg::detail::PlanOwnerPartition(96, 4096, 32, 2, true, true, 8));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 4097, 32, 2, true, true, 8));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 512, 32, 2, true));
  EXPECT_TRUE(kg::detail::PlanOwnerPartition(96, 512, 64, 2, true, false, 16));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 513, 64, 2, true, false, 16));
  EXPECT_TRUE(kg::detail::PlanOwnerPartition(96, 4096, 64, 2, true, true, 16));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 4097, 64, 2, true, true, 16));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 512, 64, 2, true));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 512, 68, 2, true, false, 17));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 512, 64, 2, true, false, 15));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 512, 64, 3, true, false, 16));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 512, 32, 2, true, false, 7));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 512, 32, 3, true, false, 8));
  EXPECT_FALSE(kg::detail::PlanOwnerPartition(96, 512, 4, 2, true, false, -1));
  for (const int query_tiles : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})
    EXPECT_TRUE(
        kg::detail::PlanOwnerPartition(96, 512, 4 * query_tiles, 2, true, false, query_tiles));
}

TEST(FlashAttnOwnersPartitionTest, WholeTilePreferenceMatchesTheReleaseEfficiencyBoundary) {
  for (const std::uint32_t cohort : {5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U}) {
    const int tiles = 4 * static_cast<int>(cohort);
    const auto whole = kg::detail::PlanOwnerPartition(tiles, 16, 4, cohort, true);
    ASSERT_TRUE(whole) << whole.error().detail;
    EXPECT_EQ(whole->cohort_blocks, tiles);
    EXPECT_EQ(whole->effective_cohort, cohort);
    const auto under = kg::detail::PlanOwnerPartition(tiles * 2, 16, 4, cohort, true);
    const auto ordinary = kg::detail::PlanOwnerPartition(tiles * 2, 16, 4, cohort, false);
    ASSERT_TRUE(under) << under.error().detail;
    ASSERT_TRUE(ordinary) << ordinary.error().detail;
    EXPECT_EQ(under->cohort_blocks, ordinary->cohort_blocks);
    EXPECT_EQ(under->quad_blocks, ordinary->quad_blocks);
  }
  const auto boundary = kg::detail::PlanOwnerPartition(64, 16, 4, 12, true);
  const auto below = kg::detail::PlanOwnerPartition(65, 16, 4, 12, true);
  ASSERT_TRUE(boundary) << boundary.error().detail;
  ASSERT_TRUE(below) << below.error().detail;
  EXPECT_EQ(boundary->cohort_blocks, 48);  // 75 percent, no split-K metadata
  EXPECT_NE(below->cohort_blocks, 48);     // 73 percent, stream-K (four-root fallback)
}

TEST(FlashAttnOwnersPartitionTest, SingleRowDecodeMatchesSoloSplitPerOwner) {
  // Single-row decode cohorts C2/C3/C4 preserve solo flash_attn_ext's exact
  // Stream-K split count per owner so softmax reduction order is cohort-invariant.
  for (const int tiles_per_owner : {4, 8, 16}) {
    const int solo = std::min(96, 4 * tiles_per_owner);
    for (const std::uint32_t cohort : {2U, 3U, 4U}) {
      const auto part = kg::detail::PlanOwnerPartition(96, 4, tiles_per_owner, cohort, true);
      ASSERT_TRUE(part) << part.error().detail;
      EXPECT_EQ(part->effective_cohort, cohort);
      EXPECT_EQ(part->cohort_blocks, solo * static_cast<int>(cohort));
      EXPECT_EQ(part->quad_blocks, solo * static_cast<int>(cohort));
    }
  }
}

TEST(FlashAttnOwnersPartitionTest, NonDivisibleTwelveStreamGridPreservesFourRootGeometry) {
  // A real provider with this occupancy limit cannot split the original
  // twelve-stream grid into three integral block ranges. Preserve the
  // ordinary four-root grid; do not claim equality with a full-twelve call.
  const auto four = kg::detail::PlanOwnerPartition(47, 4, 16, 4);
  const auto twelve = kg::detail::PlanOwnerPartition(47, 4, 16, 12);
  ASSERT_TRUE(four);
  ASSERT_TRUE(twelve);
  ASSERT_EQ(four->cohort_blocks, 47 * 4);
  EXPECT_EQ(twelve->effective_cohort, 4U);
  EXPECT_EQ(twelve->cohort_blocks, four->cohort_blocks);
  EXPECT_EQ(twelve->quad_blocks, four->quad_blocks);
}

TEST_F(GgmlExtOpsTest, GemmaLocalAttentionPreservesIndependentRingMasksAndPlansScratch) {
  constexpr std::int64_t d = 256, cells = 1280;
  for (const std::int64_t heads : {16, 32}) {
    for (const std::int64_t rows : {1, 2, 4, 8, 16, 33}) {
      std::vector<float> first_sequence;
      for (const std::int64_t sequences : {1, 2, 4}) {
        auto arena = TensorArena::Create(128).value();
        auto* ctx = arena.context();
        const auto count = [](std::int64_t n) { return static_cast<std::size_t>(n); };
        const auto q = Normal(371, count(d * rows * heads * sequences), 0.25f);
        const auto k = Halves(Normal(372, count(d * cells * (heads / 2) * sequences), 0.25f));
        const auto v = Halves(Normal(373, count(d * cells * (heads / 2) * sequences)));
        const std::int64_t columns = rows <= 4 ? 4 : rows <= 8 ? 8 : rows <= 16 ? 16 : 32;
        const std::int64_t mask_rows = (rows + columns - 1) / columns * columns;
        std::vector<float> mask(count(cells * mask_rows * sequences),
                                -std::numeric_limits<float>::infinity());
        for (std::int64_t seq = 0; seq < sequences; ++seq) {
          const std::int64_t first = cells - 2 + seq * 17;
          for (std::int64_t r = 0; r < rows; ++r) {
            const auto position = first + r;
            for (std::int64_t p = position - 1023; p <= position; ++p) {
              mask[count((seq * mask_rows + r) * cells + p % cells)] = 0;
            }
          }
        }
        // Projection outputs are packed [D,heads,rows,sequence]. Attention
        // consumes their permuted view [D,rows,heads,sequence] without a copy.
        std::vector<float> projection(q.size());
        for (std::int64_t seq = 0; seq < sequences; ++seq)
          for (std::int64_t h = 0; h < heads; ++h)
            for (std::int64_t r = 0; r < rows; ++r)
              for (std::int64_t i = 0; i < d; ++i)
                projection[count(((seq * rows + r) * heads + h) * d + i)] =
                    q[count(((seq * heads + h) * rows + r) * d + i)];
        auto* packed_q =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, rows, sequences), projection);
        auto* tq = ggml_permute(ctx, packed_q, 0, 2, 1, 3);
        TensorArena::Bind(tq, reinterpret_cast<std::uintptr_t>(packed_q->data));
        auto* tk = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, cells, heads / 2, sequences), k);
        auto* tv = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, cells, heads / 2, sequences), v);
        auto* tm = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, mask_rows, 1, sequences),
                         Halves(mask));
        auto* node = Place(ggml_flash_attn_ext(ctx, tq, tk, tv, tm, 1, 0, 0));
        ggml_prec_set_acc(node, GGML_PREC_F32);
        const bool vector = rows == 1 && sequences == 1;
        // The overall selector takes the vector kernel on Ada and newer only
        // (fattn.cu FlashAttnVec256Selected); the kernel itself runs, and is
        // checked below, wherever the test calls it.
        EXPECT_EQ(kg::FlashAttnVec256Selected(launch(), node),
                  vector && ComputeCapability() >= kAdaLovelace);
        const bool selects_vec = vector && ComputeCapability() >= kAdaLovelace;
        const kg::GraphPlan graph{
            .steps = {{.operation = ir::Primitive(ir::Op::kAttention),
                       .implementation =
                           selects_vec ? kg::kFlashAttnVec256Name : kg::kFlashAttnMmaGqa2Name,
                       .nodes = {node}}},
            .regions = {}};
        const auto scratch = kg::PlanScratch(launch(), graph);
        ASSERT_TRUE(scratch.has_value());
        auto mma = kg::PlanFlashAttnMmaGqa2(launch(), node);
        ASSERT_TRUE(mma.has_value()) << (mma ? "" : mma.error().detail);
        EXPECT_EQ(mma->group, 2);
        EXPECT_EQ(mma->columns, columns);
        EXPECT_EQ(mma->mask_prepass, sequences > 1);
        launch().ResetScratchPeak();
        Launched(
            vector ? kg::FlashAttnVec256(launch(), node) : kg::FlashAttnMmaGqa2(launch(), node),
            "selected local attention");
        EXPECT_LE(launch().scratch_peak().value(), *scratch);
        const auto got = Download(node);
        if (sequences == 1)
          first_sequence = got;
        else {
          std::vector<float> first(
              got.begin(), got.begin() + static_cast<std::ptrdiff_t>(first_sequence.size()));
          ExpectNmse(first, std::vector<double>(first_sequence.begin(), first_sequence.end()),
                     kMulMatNmse, "independent first sequence matches solo");
        }
        // Pinned original case, separately launched with the checked paid scratch.
        Launched(launch().Run(llmp::base::Bytes(mma->scratch),
                              [node, columns](ggml_backend_cuda_context& context) {
                                kg::detail::FlashAttnMmaCaseGqa2(static_cast<int>(columns))(context,
                                                                                            node);
                              }),
                 "pinned group2 reference");
        const auto reference = Download(node);
        if (!vector)
          EXPECT_EQ(std::memcmp(got.data(), reference.data(), got.size() * sizeof(float)), 0);
        std::vector<double> want(got.size());
        std::vector<double> logits(count(cells));
        for (std::int64_t seq = 0; seq < sequences; ++seq) {
          for (std::int64_t h = 0; h < heads; ++h) {
            for (std::int64_t r = 0; r < rows; ++r) {
              double max = -std::numeric_limits<double>::infinity();
              for (std::int64_t cell = 0; cell < cells; ++cell) {
                if (std::isinf(mask[count((seq * mask_rows + r) * cells + cell)])) {
                  logits[count(cell)] = -std::numeric_limits<double>::infinity();
                  continue;
                }
                double dot = 0;
                for (std::int64_t i = 0; i < d; ++i) {
                  dot += static_cast<double>(q[count(((seq * heads + h) * rows + r) * d + i)]) *
                         ggml_fp16_to_fp32(
                             k[count(((seq * (heads / 2) + h / 2) * cells + cell) * d + i)]);
                }
                logits[count(cell)] = dot;  // scale1, never inverse sqrt(D)
                max = std::max(max, dot);
              }
              double sum = 0;
              for (double l : logits)
                if (std::isfinite(l)) sum += std::exp(l - max);
              for (std::int64_t cell = 0; cell < cells; ++cell) {
                if (!std::isfinite(logits[count(cell)])) continue;
                const double probability = std::exp(logits[count(cell)] - max) / sum;
                for (std::int64_t i = 0; i < d; ++i) {
                  want[count(((seq * rows + r) * heads + h) * d + i)] +=
                      probability *
                      ggml_fp16_to_fp32(
                          v[count(((seq * (heads / 2) + h / 2) * cells + cell) * d + i)]);
                }
              }
            }
          }
        }
        ExpectNmse(got, want, kMulMatNmse, "Gemma local independent FP64 ring attention");
        Launched(
            vector ? kg::FlashAttnVec256(launch(), node) : kg::FlashAttnMmaGqa2(launch(), node),
            "local exact repeat");
        const auto repeated = Download(node);
        EXPECT_EQ(std::memcmp(got.data(), repeated.data(), got.size() * sizeof(float)), 0);
        if (sequences > 1) {
          const auto saved = tm->ne[1];
          tm->ne[1] = rows;
          if (rows % columns != 0) {
            EXPECT_EQ(FailedCode(kg::PlanFlashAttnMmaGqa2(launch(), node)), KernelError::kRejected);
          }
          tm->ne[1] = saved;
          tm->ne[3] = 1;  // broadcast masks cannot fund this pre-pass
          EXPECT_EQ(FailedCode(kg::PlanFlashAttnMmaGqa2(launch(), node)), KernelError::kRejected);
          tm->ne[3] = sequences;
        }
      }
    }
  }
}

// Gemma2 operator qualification only: these cases do not admit a model or
// owner-attention adapter. Scale is the actual 2B 1/sqrt(D256) contract.
TEST_F(GgmlExtOpsTest, Gemma2SoftcapUsesFundedSpecializationsAndMatchesFp64) {
  constexpr std::int64_t d = 256, heads = 8, kv_heads = 4, cells = 512;
  constexpr float scale = 0.0625F;
  struct Case {
    bool vector;
    std::int64_t rows;
    std::int64_t sequences = 1;
  };
  int underfunded_vector = 0, underfunded_mma = 0;
  std::vector<std::vector<float>> uncapped;
  for (const float cap : {0.0F, 50.0F, 25.0F}) {
    std::size_t case_index = 0;
    for (const auto shape : {Case{true, 1}, Case{true, 3}, Case{false, 1}, Case{false, 5},
                             Case{false, 9}, Case{false, 17}, Case{false, 5, 2}}) {
      SCOPED_TRACE(std::format("softcap={} vector={} rows={}", cap, shape.vector, shape.rows));
      auto arena = TensorArena::Create(32).value();
      auto* ctx = arena.context();
      const auto n = [](std::int64_t x) { return static_cast<std::size_t>(x); };
      const auto rows = shape.rows;
      const auto sequences = shape.sequences;
      const auto q = Normal(471, n(d * rows * heads * sequences), 8.0F);
      const auto k = Halves(Normal(472, n(d * cells * kv_heads * sequences), 4.0F));
      const auto v = Halves(Normal(473, n(d * cells * kv_heads * sequences)));
      const auto columns = rows <= 4 ? 4 : rows <= 8 ? 8 : rows <= 16 ? 16 : 32;
      const auto mask_rows = (rows + columns - 1) / columns * columns;
      std::vector<float> mask(n(cells * mask_rows * sequences),
                              -std::numeric_limits<float>::infinity());
      for (std::int64_t seq = 0; seq < sequences; ++seq)
        for (std::int64_t r = 0; r < rows; ++r)
          for (std::int64_t cell = 224 + r; cell <= 351 + r; ++cell)
            mask[n((seq * mask_rows + r) * cells + cell)] = 0;
      auto* tq = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, rows, heads, sequences), q);
      auto* tk = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, cells, kv_heads, sequences), k);
      auto* tv = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, cells, kv_heads, sequences), v);
      auto* tm = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, mask_rows, 1, sequences),
                       Halves(mask));
      auto* node = Place(ggml_flash_attn_ext(ctx, tq, tk, tv, tm, scale, 0, cap));
      ggml_prec_set_acc(node, GGML_PREC_F32);
      if (sequences == 1) ASSERT_TRUE(kg::CheckFlashAttnVec256(node));
      ASSERT_TRUE(kg::CheckFlashAttnMmaGqa2(node));
      const bool is_vec = rows == 1 && sequences == 1;
      EXPECT_EQ(kg::FlashAttnVec256Selected(launch(), node),
                is_vec && ComputeCapability() >= kAdaLovelace);
      const bool selects_vec = is_vec && ComputeCapability() >= kAdaLovelace;
      const kg::GraphPlan selected_graph{
          .steps = {{.operation = ir::Primitive(ir::Op::kAttention),
                     .implementation =
                         selects_vec ? kg::kFlashAttnVec256Name : kg::kFlashAttnMmaGqa2Name,
                     .nodes = {node}}},
          .regions = {}};
      EXPECT_TRUE(kg::PlanScratch(launch(), selected_graph));
      const auto run = [&](LaunchContext& l) {
        return shape.vector ? kg::FlashAttnVec256(l, node) : kg::FlashAttnMmaGqa2(l, node);
      };
      std::uint64_t scratch = 0;
      if (shape.vector) {
        auto plan = kg::PlanFlashAttnVec256(launch(), node);
        ASSERT_TRUE(plan) << plan.error().detail;
        EXPECT_EQ(plan->columns_per_block, rows == 1 ? 1 : 2);
        scratch = plan->scratch;
        std::cout << "SOFTCAP_VECTOR cap=" << cap << " rows=" << rows
                  << " parallel=" << plan->parallel_blocks << " scratch=" << scratch << '\n';
      } else {
        auto plan = kg::PlanFlashAttnMmaGqa2(launch(), node);
        ASSERT_TRUE(plan) << plan.error().detail;
        auto selected = kg::detail::FlashAttnMmaShapeGqa2(columns, launch().device(), cap != 0);
        ASSERT_TRUE(selected) << selected.error();
        ASSERT_GT(selected->blocks_per_sm, 0);
        EXPECT_EQ(plan->columns, columns);
        EXPECT_EQ(plan->group, 2);
        EXPECT_EQ(plan->mask_prepass, sequences > 1);
        scratch = plan->scratch;
        // Existing owner and zero-softcap callers omit the new argument.
        auto default_zero = kg::detail::FlashAttnMmaShapeGqa2(columns, launch().device());
        auto explicit_zero = kg::detail::FlashAttnMmaShapeGqa2(columns, launch().device(), false);
        ASSERT_TRUE(default_zero);
        ASSERT_TRUE(explicit_zero);
        EXPECT_EQ(default_zero->kv_batch, explicit_zero->kv_batch);
        EXPECT_EQ(default_zero->blocks_per_sm, explicit_zero->blocks_per_sm);
        EXPECT_EQ(default_zero->async_kv_preload, explicit_zero->async_kv_preload);
        std::cout << "SOFTCAP_MMA cap=" << cap << " rows=" << rows
                  << " per_sm=" << selected->blocks_per_sm << " kv_batch=" << selected->kv_batch
                  << " blocks=" << plan->blocks << " scratch=" << scratch << '\n';
      }
      auto paid = LaunchContext::Create(0, *execution_, stream_,
                                        {.base = Allocate(scratch), .size = Bytes(scratch)});
      ASSERT_TRUE(paid) << paid.error().detail;
      if (scratch > 0) {
        auto short_pool = LaunchContext::Create(
            0, *execution_, stream_, {.base = Allocate(scratch), .size = Bytes(scratch - 1)});
        ASSERT_TRUE(short_pool);
        EXPECT_EQ(FailedCode(run(**short_pool)), KernelError::kRejected);
        EXPECT_FALSE((*short_pool)->faulted());
        (shape.vector ? underfunded_vector : underfunded_mma)++;
      }
      ASSERT_TRUE(run(**paid));
      EXPECT_LE((*paid)->scratch_peak().value(), scratch);
      const auto got = Download(node);
      if (cap == 0)
        uncapped.push_back(got);
      else
        EXPECT_NE(got, uncapped.at(case_index));
      ++case_index;
      ASSERT_TRUE(std::ranges::all_of(got, [](float x) { return std::isfinite(x); }));
      const auto expect_bits = [&] {
        const auto actual = Download(node);
        ASSERT_EQ(got.size(), actual.size());
        EXPECT_EQ(std::memcmp(got.data(), actual.data(), got.size() * sizeof(float)), 0);
      };
      // The separately invoked pinned case consumes the same actual paid
      // workspace; equality catches occupancy-dependent reduction changes.
      if (!shape.vector) {
        ASSERT_TRUE((*paid)->Run(Bytes(scratch), [=](ggml_backend_cuda_context& context) {
          kg::detail::FlashAttnMmaCaseGqa2(static_cast<int>(columns))(context, node);
        }));
        expect_bits();
      }
      std::vector<double> want(got.size());
      std::vector<double> logits(n(cells));
      for (std::int64_t seq = 0; seq < sequences; ++seq)
        for (std::int64_t h = 0; h < heads; ++h) {
          for (std::int64_t r = 0; r < rows; ++r) {
            double maximum = -std::numeric_limits<double>::infinity();
            for (std::int64_t cell = 0; cell < cells; ++cell) {
              if (!std::isfinite(mask[n((seq * mask_rows + r) * cells + cell)])) {
                logits[n(cell)] = -std::numeric_limits<double>::infinity();
                continue;
              }
              double dot = 0;
              for (std::int64_t i = 0; i < d; ++i)
                dot += static_cast<double>(q[n(((seq * heads + h) * rows + r) * d + i)]) *
                       ggml_fp16_to_fp32(k[n(((seq * kv_heads + h / 2) * cells + cell) * d + i)]);
              dot *= scale;
              logits[n(cell)] = cap == 0 ? dot : cap * std::tanh(dot / cap);
              maximum = std::max(maximum, logits[n(cell)]);
            }
            double sum = 0;
            for (const double l : logits)
              if (std::isfinite(l)) sum += std::exp(l - maximum);
            for (std::int64_t cell = 0; cell < cells; ++cell) {
              if (!std::isfinite(logits[n(cell)])) continue;
              const double probability = std::exp(logits[n(cell)] - maximum) / sum;
              for (std::int64_t i = 0; i < d; ++i)
                want[n(((seq * rows + r) * heads + h) * d + i)] +=
                    probability *
                    ggml_fp16_to_fp32(v[n(((seq * kv_heads + h / 2) * cells + cell) * d + i)]);
            }
          }
        }
      ExpectNmse(got, want, kFlashAttnNmse, "softcap independent FP64 reference");
      ASSERT_TRUE(run(**paid));
      expect_bits();
      for (int fresh = 0; fresh < 2; ++fresh) {
        auto graph = (*paid)->Capture([&](LaunchContext& l) { return run(l); });
        ASSERT_TRUE(graph) << graph.error().detail;
        for (int replay = 0; replay < 2; ++replay) {
          ASSERT_TRUE((*paid)->Launch(*graph));
          expect_bits();
          EXPECT_LE((*paid)->scratch_peak().value(), scratch);
        }
      }
      if (sequences > 1) {
        tm->ne[1] = rows;
        EXPECT_EQ(FailedCode(kg::PlanFlashAttnMmaGqa2(launch(), node)), KernelError::kRejected);
        tm->ne[1] = mask_rows;
        tm->ne[3] = 1;
        EXPECT_EQ(FailedCode(kg::PlanFlashAttnMmaGqa2(launch(), node)), KernelError::kRejected);
        tm->ne[3] = sequences;
        EXPECT_FALSE(launch().faulted());
      }
    }
  }
  EXPECT_GT(underfunded_vector, 0);
  EXPECT_GT(underfunded_mma, 0);
}

TEST_F(GgmlExtOpsTest, Gemma2SoftcapRejectsInvalidParametersAndOtherAttentionContracts) {
  const auto build = [&](std::int64_t d, std::int64_t h, std::int64_t kv) {
    auto* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, d, 1, h));
    auto* k = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, 256, kv));
    auto* v = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, 256, kv));
    auto* m = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 256, 4));
    auto* node = Place(ggml_flash_attn_ext(c(), q, k, v, m, 0.0625F, 0, 50));
    ggml_prec_set_acc(node, GGML_PREC_F32);
    return node;
  };
  auto* node = build(256, 8, 4);
  for (const float bad :
       {-1.0F, std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()}) {
    std::memcpy(node->op_params + 2, &bad, sizeof(bad));
    EXPECT_EQ(FailedCode(kg::PlanFlashAttnVec256(launch(), node)), KernelError::kRejected);
    EXPECT_EQ(FailedCode(kg::FlashAttnVec256(launch(), node)), KernelError::kRejected);
    EXPECT_EQ(FailedCode(kg::PlanFlashAttnMmaGqa2(launch(), node)), KernelError::kRejected);
    EXPECT_EQ(FailedCode(kg::FlashAttnMmaGqa2(launch(), node)), KernelError::kRejected);
    EXPECT_FALSE(launch().faulted());
  }
  const float cap = 50;
  std::memcpy(node->op_params + 2, &cap, sizeof(cap));
  for (const float bad : {0.0F, -1.0F, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
    std::memcpy(node->op_params, &bad, sizeof(bad));
    EXPECT_FALSE(kg::CheckFlashAttnVec256(node));
    EXPECT_FALSE(kg::CheckFlashAttnMmaGqa2(node));
  }
  const float scale = 0.0625F;
  std::memcpy(node->op_params, &scale, sizeof(scale));
  const float bias = 1;
  std::memcpy(node->op_params + 1, &bias, sizeof(bias));
  EXPECT_FALSE(kg::CheckFlashAttnVec256(node));
  EXPECT_FALSE(kg::CheckFlashAttnMmaGqa2(node));
  EXPECT_FALSE(kg::CheckFlashAttnVec(build(64, 8, 4)));
  EXPECT_FALSE(kg::CheckFlashAttnMma(build(256, 24, 2)));
  EXPECT_FALSE(kg::CheckFlashAttnMma(build(512, 64, 1)));
  EXPECT_FALSE(kg::CheckFlashAttnMma128(build(128, 4, 4)));
  // D256 vector attention serves 2 to 4 query heads per KV head (I2); one
  // and eight are still refused.
  EXPECT_FALSE(kg::CheckFlashAttnVec256(build(256, 2, 2)));
  EXPECT_FALSE(kg::CheckFlashAttnVec256(build(256, 16, 2)));
  EXPECT_FALSE(kg::CheckFlashAttnMmaGqa2(build(256, 8, 2)));
}

struct Attention {
  std::int64_t head{};
  std::int64_t heads{};
  std::int64_t kv_heads{};
  std::int64_t rows{};
  std::int64_t cells{};
  bool sinks{};
  std::int32_t n_kv_max{};  // > 0: at most this many unmasked cells per row
  const char* name{};
  int sparse_pattern = 0;  // 0: random, 1: identical lists, 2: disjoint lists
  bool empty_last = false;
};

TEST_F(GgmlExtOpsTest, TensorCoreFlashAttentionMatchesTheReference) {
  // DeepSeek V4: D = 512, 64 query heads over one KV head that is both K and
  // V, with sinks; one row, a few, a chunk, and one row over a long
  // compressed cache whose mask leaves at most 256 cells (sparse). Qwen3.8:
  // D = 256, 24 heads over 2 KV heads. K2: Gemma 4 E4B's D256 and D512 at 8
  // query heads over 2 KV heads and Qwen3.5-9B's D256 at 16 over 4 (tiles of
  // 4 query heads), partial query tiles, a group of 3 (a partial head tile)
  // and of 6 (an 8-head tile, partial).
  const std::array<Attention, 28> cases = {{
      {512, 64, 1, 1, 512, true, 0, "deepseek decode"},
      {512, 64, 1, 3, 512, true, 0, "deepseek 3 rows"},
      {512, 64, 1, 9, 768, true, 0, "deepseek 9 rows"},
      {512, 64, 1, 1, 4096, true, 256, "deepseek sparse"},
      {512, 64, 1, 8, 4096, true, 256, "deepseek sparse tile"},
      {512, 64, 1, 17, 4096, true, 256, "deepseek sparse partial and empty tail"},
      {256, 24, 2, 1, 512, false, 0, "qwen3.8 decode"},
      {256, 24, 2, 2, 512, false, 0, "qwen3.8 2 rows"},
      {256, 24, 2, 20, 1024, false, 0, "qwen3.8 20 rows"},
      {256, 24, 2, 1, 4096, false, 128, "D256 sparse decode"},
      {256, 24, 2, 17, 4096, false, 128, "D256 sparse partial tile"},
      {512, 64, 1, 13, 4096, true, 128, "D512 overlapping lists and finite bias", 1},
      {512, 64, 1, 17, 4096, true, 128, "D512 disjoint lists and dummy cells", 2},
      {256, 24, 2, 13, 4096, false, 128, "D256 overlapping lists and finite bias", 1},
      {256, 24, 2, 17, 4096, false, 128, "D256 disjoint lists and dummy cells", 2},
      {512, 8, 1, 17, 4096, false, 128, "D512 sparse empty tail without sinks", 0, true},
      {256, 8, 2, 1, 512, false, 0, "D256 group 4 decode"},
      {256, 8, 2, 3, 512, false, 0, "D256 group 4, 3 rows"},
      {256, 8, 2, 20, 1024, false, 0, "D256 group 4, 20 rows (partial 16-row tile)"},
      {256, 16, 4, 33, 1024, false, 0, "D256 16 over 4, 33 rows"},
      {512, 8, 2, 1, 512, false, 0, "D512 group 4 decode"},
      {512, 8, 2, 2, 512, false, 0, "D512 group 4, 2 rows (8 columns, DV split)"},
      {512, 8, 2, 7, 768, false, 0, "D512 group 4, 7 rows"},
      {512, 8, 2, 37, 1024, false, 0, "D512 group 4, 37 rows"},
      {512, 8, 2, 5, 512, true, 0, "D512 group 4 with sinks"},
      {256, 6, 2, 9, 512, false, 0, "D256 group 3 (partial head tile)"},
      {512, 6, 2, 9, 512, false, 0, "D512 group 3 (partial head tile)"},
      {256, 12, 2, 5, 512, false, 0, "D256 group 6 (partial 8-head tile)"},
  }};
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  for (const bool q16 : {false, true}) {
    for (const Attention& test : cases) {
      // Exercise the experimental D512 Q16 copy on dense and sparse cases.
      if (q16 && test.head != 512) continue;
      SCOPED_TRACE(q16 ? "F16 queries" : "F32 queries");
      // Tiles of 4 query heads for a group of 3 or 4 (K2), dense only.
      const bool group4 = test.heads / test.kv_heads <= 4;
      const bool shared_kv = test.kv_heads == 1;
      const auto q_raw = Normal(161, n(test.head * test.rows * test.heads));
      const auto q = q16 ? Widen(Halves(q_raw)) : q_raw;
      const std::vector<ggml_fp16_t> k16 =
          Halves(Normal(162, n(test.head * test.cells * test.kv_heads)));
      const std::vector<ggml_fp16_t> v16 =
          shared_kv ? k16 : Halves(Normal(163, n(test.head * test.cells * test.kv_heads)));
      // A causal mask over the cache's last rows, or for the sparse case 256
      // chosen cells per row.
      std::vector<float> mask(n(test.cells * test.rows), -std::numeric_limits<float>::infinity());
      std::mt19937 random(164);  // NOLINT(bugprone-random-generator-seed): reproducible
      for (std::int64_t r = 0; r < test.rows; ++r) {
        if (test.n_kv_max > 0) {
          if ((test.sinks || test.empty_last) && test.rows > 1 && r == test.rows - 1) {
            continue;  // a tile with no visible cells must still produce zeros
          }
          std::vector<std::int64_t> chosen(n(test.cells));
          std::ranges::iota(chosen, 0);
          if (test.sparse_pattern == 0) {
            std::shuffle(chosen.begin(), chosen.end(), random);
          }
          const auto count = test.sparse_pattern == 0 ? test.n_kv_max : test.n_kv_max - (r % 17);
          for (std::int64_t i = 0; i < count; ++i) {
            const auto cell =
                test.sparse_pattern == 2 ? ((r % 8) * test.n_kv_max) + i : chosen[n(i)];
            mask[n((r * test.cells) + cell)] =
                test.sparse_pattern == 0 ? 0.0f : -static_cast<float>((r + i) % 7) / 8.0f;
          }
        } else {
          const std::int64_t visible = test.cells - test.rows + r + 1 - 37;
          for (std::int64_t cell = 0; cell < visible; ++cell) {
            mask[n((r * test.cells) + cell)] = 0.0f;
          }
        }
      }
      const std::vector<ggml_fp16_t> mask16 = Halves(mask);
      const std::vector<float> sinks = Normal(165, n(test.heads));
      ggml_tensor* tq =
          q16 ? Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, test.head, test.rows, test.heads, 1),
                      Halves(q))
              : Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, test.head, test.rows, test.heads, 1),
                      q);
      ggml_tensor* tk = Place(
          ggml_new_tensor_4d(c(), GGML_TYPE_F16, test.head, test.cells, test.kv_heads, 1), k16);
      ggml_tensor* tv = shared_kv ? tk
                                  : Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, test.head,
                                                             test.cells, test.kv_heads, 1),
                                          v16);
      ggml_tensor* tm =
          Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, test.cells, test.rows, 1, 1), mask16);
      const float scale = 1.0f / std::sqrt(static_cast<float>(test.head));
      ggml_tensor* node = ggml_flash_attn_ext(c(), tq, tk, tv, tm, scale, 0.0f, 0.0f);
      if (test.sinks) {
        ggml_flash_attn_ext_add_sinks(
            node, Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, test.heads), sinks));
      }
      if (test.n_kv_max > 0) {
        ggml_flash_attn_ext_set_n_kv_max(node, test.n_kv_max);
      }
      constexpr std::size_t guard_bytes = 256;
      const auto output_address = Allocate(ggml_nbytes(node) + 2 * guard_bytes);
      ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(output_address), 0xa5,
                           ggml_nbytes(node) + 2 * guard_bytes),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      TensorArena::Bind(node, output_address + guard_bytes);
      const auto original = kg::PlanFlashAttnMma(launch(), node);
      if (q16 && group4) {
        // Only the 8-head D512 cases have an F16-Q copy: refused, not run.
        EXPECT_FALSE(original.has_value()) << test.name;
        continue;
      }
      ASSERT_TRUE(original.has_value()) << test.name << ": " << original.error().detail;
      const bool single_mqa_splitk = !q16 && test.n_kv_max == 0 && test.head == 512 &&
                                     test.heads == 64 && test.kv_heads == 1 && test.rows >= 1 &&
                                     test.rows <= 4;
      EXPECT_EQ(original->group, single_mqa_splitk ? (test.rows > 1 ? 8 : 16) : (group4 ? 4 : 8))
          << test.name;
      EXPECT_EQ(original->sparse, !group4 && test.n_kv_max > 0 && test.head == 512) << test.name;
      if (original->sparse) {
        EXPECT_EQ(original->columns, 1) << test.name;
      }
      // The wide sparse gather is compiled for 8-head tiles only.
      EXPECT_EQ(kg::PlanFlashAttnMma(launch(), node, true).has_value(), !group4) << test.name;
      const bool wide = !group4;
      const auto plan = kg::PlanFlashAttnMma(launch(), node, wide);
      ASSERT_TRUE(plan.has_value()) << test.name << ": " << plan.error().detail;
      EXPECT_EQ(plan->sparse, wide && test.n_kv_max > 0) << test.name;
      EXPECT_EQ(plan->columns, single_mqa_splitk   ? test.rows
                               : group4            ? (test.rows <= 2   ? 2
                                                      : test.rows <= 4 ? 4
                                                      : test.rows <= 8 ? 8
                                                                       : 16)
                               : test.n_kv_max > 0 ? (test.rows > 4 ? 8 : 1)
                               : test.rows <= 1    ? 1
                               : test.rows <= 2    ? 2
                               : test.rows <= 4    ? 4
                                                   : 8)
          << test.name;
      launch().ResetScratchPeak();
      Launched(kg::FlashAttnMma(launch(), node, wide), test.name);
      EXPECT_LE(launch().scratch_peak().value(), plan->scratch) << test.name;
      const auto got = Download(node);
      // Repeated launches exercise shared alias reuse across KV/query tiles,
      // including partial tiles and the grid's fixup seams.
      for (int repeat = 0; repeat < 4; ++repeat) {
        Launched(kg::FlashAttnMma(launch(), node, wide), test.name);
      }
      EXPECT_EQ(got, Download(node)) << test.name;
      std::array<std::uint8_t, guard_bytes> prefix{}, suffix{};
      ASSERT_EQ(cudaMemcpy(prefix.data(), reinterpret_cast<void*>(output_address), guard_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(suffix.data(),
                     reinterpret_cast<void*>(output_address + guard_bytes + ggml_nbytes(node)),
                     guard_bytes, cudaMemcpyDeviceToHost),
          cudaSuccess);
      EXPECT_TRUE(std::ranges::all_of(prefix, [](auto v) { return v == 0xa5; })) << test.name;
      EXPECT_TRUE(std::ranges::all_of(suffix, [](auto v) { return v == 0xa5; })) << test.name;

      // FP64 reference over the F16 K and V; the output is [D, heads, rows].
      std::vector<double> want(n(test.head * test.heads * test.rows));
      const std::int64_t gqa = test.heads / test.kv_heads;
      std::vector<double> logits(n(test.cells));
      for (std::int64_t h = 0; h < test.heads; ++h) {
        const std::int64_t kh = h / gqa;
        for (std::int64_t r = 0; r < test.rows; ++r) {
          double max = test.sinks ? static_cast<double>(sinks[n(h)])
                                  : -std::numeric_limits<double>::infinity();
          for (std::int64_t cell = 0; cell < test.cells; ++cell) {
            const float m = ggml_fp16_to_fp32(mask16[n((r * test.cells) + cell)]);
            if (std::isinf(m)) {
              logits[n(cell)] = -std::numeric_limits<double>::infinity();
              continue;
            }
            double dot = 0.0;
            for (std::int64_t d = 0; d < test.head; ++d) {
              dot += static_cast<double>(q[n((((h * test.rows) + r) * test.head) + d)]) *
                     ggml_fp16_to_fp32(k16[n((((kh * test.cells) + cell) * test.head) + d)]);
            }
            logits[n(cell)] = (dot * scale) + m;
            max = std::max(max, logits[n(cell)]);
          }
          double sum = test.sinks ? std::exp(static_cast<double>(sinks[n(h)]) - max) : 0.0;
          std::vector<double> out(n(test.head));
          for (std::int64_t cell = 0; cell < test.cells; ++cell) {
            if (std::isinf(logits[n(cell)])) {
              continue;
            }
            const double p = std::exp(logits[n(cell)] - max);
            sum += p;
            for (std::int64_t d = 0; d < test.head; ++d) {
              out[n(d)] +=
                  p * ggml_fp16_to_fp32(v16[n((((kh * test.cells) + cell) * test.head) + d)]);
            }
          }
          for (std::int64_t d = 0; d < test.head; ++d) {
            want[n((((r * test.heads) + h) * test.head) + d)] = sum > 0 ? out[n(d)] / sum : 0;
          }
        }
      }
      ExpectNmse(got, want, kFlashAttnNmse, test.name);
    }
  }
}

TEST_F(GgmlExtOpsTest, TensorCoreEmptyRowsWithoutSinksAreExactlyZero) {
  constexpr int d = 512, heads = 64, cells = 256;
  int multiprocessors = 0;
  ASSERT_EQ(
      cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, launch().device()),
      cudaSuccess);
  const int rows = std::max(65, 8 * (multiprocessors / 8 + 1) + 1);
  const int mask_rows = (rows + 31) / 32 * 32;
  for (const bool q16 : {false, true}) {
    auto* q = q16 ? Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, rows, heads),
                          std::vector<ggml_fp16_t>(static_cast<std::size_t>(d * rows * heads),
                                                   ggml_fp32_to_fp16(0)))
                  : Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, d, rows, heads),
                          std::vector<float>(static_cast<std::size_t>(d * rows * heads), 0));
    auto* kv = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, d, cells),
                     std::vector<ggml_fp16_t>(d * cells, ggml_fp32_to_fp16(0)));
    auto* mask =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, cells, mask_rows),
              std::vector<ggml_fp16_t>(static_cast<std::size_t>(cells * mask_rows),
                                       ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity())));
    auto* node = Place(ggml_flash_attn_ext(c(), q, kv, kv, mask, 0.125f, 0, 0));
    const auto plan = kg::PlanFlashAttnMma(launch(), node);
    ASSERT_TRUE(plan.has_value());
    ASSERT_EQ(plan->columns, 8);
    const int output_tiles = ((rows + 7) / 8) * (heads / 8);
    std::printf("empty rows Q%s: output_tiles%d blocks%d; full tiles reach inline normalization\n",
                q16 ? "16" : "32", output_tiles, plan->blocks);
    ASSERT_GE(output_tiles, plan->blocks);
    Launched(kg::FlashAttnMma(launch(), node), "all masked no-sinks rows");
    const auto got = Download(node);
    EXPECT_EQ(std::ranges::count(got, 0.0f), static_cast<std::ptrdiff_t>(got.size()))
        << (q16 ? "F16 queries" : "F32 queries");
  }
}

// The raw upstream indexed entry point remains available even though the
// native checked API does not expose KV-row maps yet. Compare its actual
// gather with identical bytes materialized into a contiguous dense cache.
TEST_F(GgmlExtOpsTest, TensorCoreIndexedRowsMatchExplicitlyGatheredDenseCache) {
  constexpr int cells = 512, selected = 256, heads = 8;
  for (const float softcap : {0.0f, 4.0f}) {
    for (const int d : {256, 512}) {
      for (const int rows : {1, 9}) {
        SCOPED_TRACE(std::format("D{} rows{} cap{}", d, rows, softcap));
        auto q = Normal(616, static_cast<std::size_t>(d * rows * heads));
        auto k = Halves(Normal(617, static_cast<std::size_t>(d * cells)));
        auto v = Halves(Normal(618, static_cast<std::size_t>(d * cells)));
        std::vector<std::int32_t> indices(selected);
        std::vector<ggml_fp16_t> gathered_k(static_cast<std::size_t>(d * selected));
        std::vector<ggml_fp16_t> gathered_v(gathered_k.size());
        constexpr int mask_rows = 32;
        std::vector<ggml_fp16_t> mask(static_cast<std::size_t>(selected * mask_rows),
                                      ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity()));
        for (int i = 0; i < selected; ++i) {
          indices[static_cast<std::size_t>(i)] = i % 13 == 0 ? -1 : (i * 37 + 11) % cells;
          const int source = std::max(indices[static_cast<std::size_t>(i)], 0);
          std::copy_n(k.begin() + source * d, d, gathered_k.begin() + i * d);
          std::copy_n(v.begin() + source * d, d, gathered_v.begin() + i * d);
          for (int r = 0; r < rows; ++r) {
            mask[static_cast<std::size_t>(r * selected + i)] = ggml_fp32_to_fp16(
                indices[static_cast<std::size_t>(i)] < 0 ? -std::numeric_limits<float>::infinity()
                                                         : -float((r + i) % 5) / 8);
          }
        }
        auto* tq = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, d, rows, heads), q);
        auto* tk = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, d, cells), k);
        auto* tv = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, d, cells), v);
        auto* gk = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, d, selected), gathered_k);
        auto* gv = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, d, selected), gathered_v);
        auto* tm = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, selected, mask_rows), mask);
        auto* ti = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, selected), indices);
        auto* indexed =
            Place(ggml_flash_attn_ext_rows(c(), tq, tk, tv, tm, ti, 0.125f, 0, softcap));
        auto* dense = Place(ggml_flash_attn_ext(c(), tq, gk, gv, tm, 0.125f, 0, softcap));
        const auto run = d == 512 ? kg::detail::FlashAttnMmaCase512(rows == 1 ? 1 : 8)
                                  : kg::detail::FlashAttnMmaCase256(rows == 1 ? 1 : 8);
        ASSERT_NE(run, nullptr);
        for (auto* node : {dense, indexed}) {
          Launched(launch().Run(Bytes(kWorkspace),
                                [=](ggml_backend_cuda_context& context) { run(context, node); }),
                   "indexed/dense raw case");
        }
        EXPECT_EQ(Download(indexed), Download(dense));
      }
    }
  }
}

// The ds4 HCA core plans its whole scratch, repeats its own output exactly
// (also after the ordinary sparse attention reuses the same pool offsets),
// and refuses a capture: its chunk's first position is a launch parameter
// a replay would keep.
TEST_F(GgmlExtOpsTest, Ds4HcaPlansItsWholeScratchRefusesCaptureAndPreservesOwnRepeats) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "the measured ds4 HCA arm is GB10 only";
  const auto exact = [](const std::vector<float>& got, const std::vector<float>& want) {
    ASSERT_EQ(got.size(), want.size());
    EXPECT_EQ(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)), 0);
  };
  constexpr std::int64_t raw_cells = 256;
  constexpr std::int64_t compressed = 256;
  for (const auto [first, rows] :
       std::array<std::pair<std::uint32_t, std::uint32_t>, 3>{{{0, 3}, {127, 5}, {511, 129}}}) {
    auto queries = Normal(first + 131, static_cast<std::size_t>(rows) * 64 * 512, 0.5F);
    auto* packed_q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 512, 64, rows), queries);
    auto* q = ggml_permute(c(), packed_q, 0, 2, 1, 3);
    auto* kv = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 512, raw_cells + compressed),
                     Halves(Normal(first + 137, (raw_cells + compressed) * 512, 0.5F)));
    std::vector<float> window(static_cast<std::size_t>(raw_cells) * rows,
                              -std::numeric_limits<float>::infinity());
    std::vector<std::int32_t> visible(rows);
    for (std::uint32_t row = 0; row < rows; ++row) {
      const auto position = static_cast<std::int64_t>(first) + row;
      for (auto p = std::max<std::int64_t>(0, position - 127); p <= position; ++p)
        window[(static_cast<std::size_t>(row) * raw_cells) +
               static_cast<std::size_t>(p % raw_cells)] = 0;
      visible[row] = static_cast<std::int32_t>((position + 1) / 128);
    }
    auto* mask = Place(kg::Dsv4SparseMask(
        c(), Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, raw_cells, rows), Halves(window)),
        nullptr, Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows), visible), raw_cells,
        compressed));
    Launched(kg::RunDsv4SparseMask(launch(), mask), "ds4 HCA causal mask");
    auto* sinks = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 64), Normal(139, 64));
    const auto make = [&] {
      auto* node = Place(ggml_flash_attn_ext(c(), q, kv, kv, mask, 0.04419417306780815F, 0, 0));
      ggml_flash_attn_ext_add_sinks(node, sinks);
      EXPECT_TRUE(ggml_prec_set_acc(node, GGML_PREC_F32));
      ggml_flash_attn_ext_set_n_kv_max(node, 128 + compressed);
      kg::SetFlashAttnSparseAny(node);
      kg::MarkDsv4HcaTokentile(node, first);
      return node;
    };
    auto* node = make();
    auto* control = make();
    const auto scratch = kg::PlanDsv4HcaTokentile(launch(), node);
    ASSERT_TRUE(scratch.has_value()) << (scratch ? "" : scratch.error().detail);
    const kg::GraphPlan plan{.steps = {{.operation = llmp::ir::Primitive(llmp::ir::Op::kAttention),
                                        .implementation = kg::kDsv4HcaTokentileName,
                                        .nodes = {node},
                                        .lane = 0}},
                             .regions = {}};
    const auto planned = kg::PlanScratch(launch(), plan);
    ASSERT_TRUE(planned.has_value());
    EXPECT_EQ(*planned, *scratch);
    auto insufficient = LaunchContext::Create(
        0, *execution_, stream_, {.base = Allocate(*scratch), .size = Bytes(*scratch - 1)});
    ASSERT_TRUE(insufficient.has_value());
    EXPECT_EQ(FailedCode(kg::Dsv4HcaTokentile(**insufficient, node)), KernelError::kRejected);
    insufficient->reset();
    launch().ResetScratchPeak();
    Launched(kg::Dsv4HcaTokentile(launch(), node), "ds4 HCA warmup");
    EXPECT_LE(launch().scratch_peak().value(), *scratch);
    const auto original = Download(node);
    Launched(kg::Dsv4HcaTokentile(launch(), node), "ds4 HCA repeat");
    exact(Download(node), original);
    Launched(kg::FlashAttnMma(launch(), control), "ds4 HCA native approximation");
    const auto native = Download(control);
    ExpectNmse(original, std::vector<double>(native.begin(), native.end()), kFlashAttnNmse,
               "ds4 HCA versus native approximation");
    // A capture is refused, with the context as it was.
    const auto graph = launch().Capture(
        [&](LaunchContext& context) { return kg::Dsv4HcaTokentile(context, node); });
    EXPECT_EQ(FailedCode(graph), KernelError::kRejected);
    for (const float scale : {1.0F, 0.5F}) {
      auto changed = queries;
      for (auto& value : changed) value *= scale;
      ASSERT_EQ(cudaMemcpy(packed_q->data, changed.data(), changed.size() * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      Launched(kg::Dsv4HcaTokentile(launch(), node), "ds4 HCA changed query");
      const auto want = Download(node);
      Launched(kg::FlashAttnMma(launch(), control), "native changed query");
      const auto want_control = Download(control);
      for (int repeat = 0; repeat < 2; ++repeat) {
        // Ordinary sparse preparation overwrites the same pool offsets.
        Launched(kg::Dsv4HcaTokentile(launch(), node), "ds4 HCA repeat after pool reuse");
        Launched(kg::FlashAttnMma(launch(), control), "native repeat");
        exact(Download(node), want);
        exact(Download(control), want_control);
      }
    }
  }
}

// Qwen-Image-2.1's denoiser attention on GGML's kernels: D = 128, one query
// head per KV head, no mask, cells not a multiple of 256 (the last KV tile
// bounds-checked). The A/B its native kernel won (docs/experiments/
// qwen-image-native); kept so that the comparison reruns.
TEST_F(GgmlExtOpsTest, TensorCoreFlashAttentionAt128WithoutMaskMatchesTheReference) {
  struct Case {
    std::int64_t heads, rows, cells;
    int columns;
    std::int64_t mask_cells = 0;
  };
  const std::array<Case, 6> cases = {{{4, 1, 77, 8},
                                      {4, 12, 300, 16},
                                      {3, 20, 1000, 32},
                                      {2, 100, 257, 64},
                                      {2, 300, 4121, 64},
                                      {4, 12, 300, 16, 512}}};
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  constexpr std::int64_t kHead = 128;
  for (const Case& test : cases) {
    const std::string name =
        std::format("{} heads, {} rows, {} cells", test.heads, test.rows, test.cells);
    const std::vector<float> q = Normal(171, n(kHead * test.rows * test.heads));
    const std::vector<ggml_fp16_t> k16 = Halves(Normal(172, n(kHead * test.cells * test.heads)));
    const std::vector<ggml_fp16_t> v16 = Halves(Normal(173, n(kHead * test.cells * test.heads)));
    ggml_tensor* tq =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kHead, test.rows, test.heads, 1), q);
    ggml_tensor* tk =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kHead, test.cells, test.heads, 1), k16);
    ggml_tensor* tv =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kHead, test.cells, test.heads, 1), v16);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHead));
    std::vector<float> mask(n(test.mask_cells * test.rows), -1000.0F);
    for (std::int64_t r = 0; r < test.rows && test.mask_cells != 0; ++r)
      for (std::int64_t cell = 0; cell < test.cells; ++cell)
        mask[n(r * test.mask_cells + cell)] = (cell + r) % 7 == 0 ? -2.0F : 0.0F;
    auto* tm = test.mask_cells == 0
                   ? nullptr
                   : Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, test.mask_cells, test.rows),
                           Halves(mask));
    ggml_tensor* node = Place(ggml_flash_attn_ext(c(), tq, tk, tv, tm, scale, 0.0f, 0.0f));
    ASSERT_TRUE(kg::CheckFlashAttnMma128(node).has_value()) << name;
    const auto plan = kg::PlanFlashAttnMma128(launch(), node);
    ASSERT_TRUE(plan.has_value()) << name << ": " << plan.error().detail;
    EXPECT_EQ(plan->columns, test.columns) << name;
    launch().ResetScratchPeak();
    Launched(kg::FlashAttnMma128(launch(), node), name);
    EXPECT_LE(launch().scratch_peak().value(), plan->scratch) << name;
    const auto got = Download(node);
    std::vector<double> want(n(kHead * test.heads * test.rows));
    std::vector<double> logits(n(test.cells));
    for (std::int64_t h = 0; h < test.heads; ++h) {
      for (std::int64_t r = 0; r < test.rows; ++r) {
        double max = -std::numeric_limits<double>::infinity();
        for (std::int64_t cell = 0; cell < test.cells; ++cell) {
          double dot = 0.0;
          for (std::int64_t d = 0; d < kHead; ++d) {
            dot += static_cast<double>(q[n((((h * test.rows) + r) * kHead) + d)]) *
                   ggml_fp16_to_fp32(k16[n((((h * test.cells) + cell) * kHead) + d)]);
          }
          logits[n(cell)] =
              dot * scale + (test.mask_cells == 0 ? 0.0 : mask[n(r * test.mask_cells + cell)]);
          max = std::max(max, logits[n(cell)]);
        }
        double sum = 0.0;
        std::vector<double> out(n(kHead));
        for (std::int64_t cell = 0; cell < test.cells; ++cell) {
          const double p = std::exp(logits[n(cell)] - max);
          sum += p;
          for (std::int64_t d = 0; d < kHead; ++d) {
            out[n(d)] += p * ggml_fp16_to_fp32(v16[n((((h * test.cells) + cell) * kHead) + d)]);
          }
        }
        for (std::int64_t d = 0; d < kHead; ++d) {
          want[n((((r * test.heads) + h) * kHead) + d)] = out[n(d)] / sum;
        }
      }
    }
    ExpectNmse(got, want, kFlashAttnNmse, name);
  }
  // The checks: an F16 additive mask over every cell is taken (the masked
  // F32 path packs into this kernel, masked_attention_gpu_test.cc); any other
  // mask, grouped heads, sinks or another head size are the other kernels'
  // (or none).
  const auto build = [this](std::int64_t head, std::int64_t heads, std::int64_t kv_heads, bool mask,
                            ggml_type mask_type = GGML_TYPE_F16, std::int64_t mask_cells = 300) {
    ggml_tensor* q = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, head, 2, heads, 1));
    ggml_tensor* k = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, head, 300, kv_heads, 1));
    ggml_tensor* m =
        mask ? Place(ggml_new_tensor_4d(c(), mask_type, mask_cells, 2, 1, 1)) : nullptr;
    return Place(ggml_flash_attn_ext(c(), q, k, k, m, 0.1f, 0.0f, 0.0f));
  };
  EXPECT_TRUE(kg::CheckFlashAttnMma128(build(128, 4, 4, false)).has_value());
  EXPECT_TRUE(kg::CheckFlashAttnMma128(build(128, 4, 4, true)).has_value());
  EXPECT_TRUE(kg::CheckFlashAttnMma128(build(128, 4, 4, true, GGML_TYPE_F16, 512)));
  {
    auto* short_mask = build(128, 4, 4, true);
    short_mask->src[3]->ne[0] = 299;
    EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma128(short_mask)), KernelError::kRejected);
  }
  {
    // ggml_flash_attn_ext asserts an F16 mask, so swap one in afterwards.
    ggml_tensor* node = build(128, 4, 4, false);
    node->src[3] = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 300, 2, 1, 1));
    EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma128(node)), KernelError::kRejected);
  }
  EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma128(build(128, 8, 2, false))), KernelError::kRejected);
  EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma128(build(256, 4, 4, false))), KernelError::kRejected);
  ggml_tensor* sinks = build(128, 4, 4, false);
  ggml_flash_attn_ext_add_sinks(sinks, Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 4)));
  EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma128(sinks)), KernelError::kRejected);
}

TEST_F(GgmlExtOpsTest, StridedI32ContPreservesBitsAndOutputGuards) {
  std::vector<std::int32_t> bits(128);
  for (std::size_t i = 0; i < bits.size(); ++i)
    bits[i] = std::bit_cast<std::int32_t>(std::uint32_t{0x7fc00001U} +
                                          static_cast<std::uint32_t>(i) * 0x01010101U);
  auto* root = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 128), bits);
  auto* src = ggml_view_4d(c(), root, 3, 2, 2, 2, 40, 120, 320, 0);
  src->nb[0] = 8;
  auto* out = ggml_cont(c(), src);
  constexpr std::size_t kGuard = 256;
  const auto bytes = ggml_nbytes(out);
  const auto allocation = Allocate(bytes + 2 * kGuard);
  ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(allocation), 0xa5, bytes + 2 * kGuard), cudaSuccess);
  TensorArena::Bind(out, allocation + kGuard);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto checked = kg::CheckCont(out);
  ASSERT_TRUE(checked) << checked.error().detail;
  EXPECT_EQ(*checked, kg::ContCopy::kScalar);
  ASSERT_TRUE(kg::Cont(launch(), out));
  const auto got = Download<std::int32_t>(out);
  std::size_t index = 0;
  for (std::size_t i3 = 0; i3 != 2; ++i3)
    for (std::size_t i2 = 0; i2 != 2; ++i2)
      for (std::size_t i1 = 0; i1 != 2; ++i1)
        for (std::size_t i0 = 0; i0 != 3; ++i0)
          EXPECT_EQ(got.at(index++), bits.at((i0 * 8 + i1 * 40 + i2 * 120 + i3 * 320) / 4));
  std::vector<unsigned char> guarded(bytes + 2 * kGuard);
  ASSERT_EQ(cudaMemcpy(guarded.data(), reinterpret_cast<void*>(allocation), guarded.size(),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_TRUE(std::ranges::all_of(std::span(guarded).first(kGuard),
                                  [](auto value) { return value == 0xa5; }));
  EXPECT_TRUE(std::ranges::all_of(std::span(guarded).last(kGuard),
                                  [](auto value) { return value == 0xa5; }));
  // The new integer path retains the same alias and alignment refusal.
  TensorArena::Bind(out, reinterpret_cast<std::uintptr_t>(src->data));
  EXPECT_FALSE(kg::CheckCont(out));
  TensorArena::Bind(out, allocation + kGuard + 1);
  EXPECT_FALSE(kg::CheckCont(out));
}

TEST_F(GgmlExtOpsTest, FusedRouteIdsMaterializeBeforeLogicalLayoutReaders) {
  namespace ir = llmp::ir;
  namespace pl = llmp::planner;
  namespace fmt = llmp::format;
  ir::Builder b;
  const auto logits = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({4, 3})));
  const auto route = b.Route(logits, {}, {}, {}, {.normalize = true, .experts = 4, .used = 2});
  // Row 1 starts at logical byte 8, but at physical byte 16 in the sort.
  b.Output(b.View(route[0], ir::ShapeOf({2, 1}), b.tensor(route[0]).nb, 8));
  const auto flat = b.Reshape(route[0], ir::ShapeOf({6}));
  b.Output(flat);
  b.Output(b.Cont(b.Transpose(route[0])));
  b.Output(b.View(flat, ir::ShapeOf({2}), b.tensor(flat).nb, 8));
  b.Output(route[0]);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  auto registry = llmp::execution::Registry::Create(kg::Implementations());
  ASSERT_TRUE(registry);
  auto plan = pl::Plan(graph->Clone(), *registry, {.device_class = "sm_121", .arch = 121}, {},
                       {.written = kg::WrittenBytes, .within = kg::WithinRoot});
  ASSERT_TRUE(plan) << plan.error().detail;
  EXPECT_EQ(std::ranges::count_if(plan->steps,
                                  [&](const auto& step) {
                                    return registry->at(step.implementation).name ==
                                           "ggml.topk_moe.route.fused";
                                  }),
            1);
  // One shared compact ID root, plus the explicit transposed output's Cont.
  EXPECT_EQ(std::ranges::count_if(plan->steps,
                                  [&](const auto& step) {
                                    return registry->at(step.implementation).name == kg::kContName;
                                  }),
            2);
  llmp::kernels::Addresses addresses{};
  addresses.activations = Allocate(plan->placement.extent);
  addresses.activation_bytes = plan->placement.extent;
  llmp::components::StepGraph step{
      .graph = std::move(*graph),
      .inputs = {{.tensor = logits, .kind = llmp::components::InputKind::kFeatures}},
      .weights = {},
      .state = {}};
  const pl::StepShape shape{.segments = {{.rows = 3, .outputs = 0, .want_head = false}}};
  auto lowered =
      kg::LowerStep({*plan, step, shape, addresses}, *registry, kg::DeviceChoicesOf(launch()));
  ASSERT_TRUE(lowered) << lowered.error().detail;
  ASSERT_EQ(lowered->leaves.size(), 1U);
  const std::array<float, 12> scores{8, 7, 1, 0, 0, 1, 7, 8, 0, 9, 1, 8};
  ASSERT_EQ(cudaMemcpy(lowered->leaves[0].tensor->data, scores.data(), sizeof(scores),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  auto bound = kg::BoundGraph::Bind(*registry, lowered->plan);
  ASSERT_TRUE(bound) << bound.error().detail;
  ASSERT_TRUE(bound->Run(launch()));
  const std::array<std::vector<std::int32_t>, 5> want{
      {{3, 2}, {0, 1, 3, 2, 1, 3}, {0, 3, 1, 1, 2, 3}, {3, 2}, {0, 1, 3, 2, 1, 3}}};
  ASSERT_EQ(lowered->keep.size(), want.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(Download<std::int32_t>(lowered->keep[i]), want[i]);
  }
}

TEST_F(GgmlExtOpsTest, FlashAttentionChecksRefuseWhatTheKernelsWouldNotTake) {
  const auto build = [this](std::int64_t head, std::int64_t heads, std::int64_t kv_heads,
                            std::int64_t cells, float max_bias) {
    ggml_tensor* q = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, head, 2, heads, 1));
    ggml_tensor* k = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, head, cells, kv_heads, 1));
    ggml_tensor* mask = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, cells, 2, 1, 1));
    return Place(ggml_flash_attn_ext(c(), q, k, k, mask, 0.1f, max_bias, 0.0f));
  };
  // The old shape contract also accepts an equal-length indexed mask.
  // Native implementations must refuse the map before funding or launching.
  const auto rejects_indexed = [&](ggml_tensor* node, const auto check) {
    SCOPED_TRACE(std::format("head {} query heads {} KV heads {}", node->src[0]->ne[0],
                             node->src[0]->ne[2], node->src[1]->ne[2]));
    ggml_prec_set_acc(node, GGML_PREC_F32);
    const auto valid = check(node);
    ASSERT_TRUE(valid) << (valid ? "" : valid.error().detail);
    node->src[5] = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 256));
    EXPECT_EQ(FailedCode(check(node)), KernelError::kRejected);
    node->src[5] = nullptr;
    EXPECT_TRUE(check(node));
  };
  rejects_indexed(build(512, 64, 1, 256, 0.0f), kg::CheckFlashAttnMma);
  rejects_indexed(build(256, 8, 4, 256, 0.0f), kg::CheckFlashAttnMmaGqa2);
  rejects_indexed(build(128, 4, 4, 256, 0.0f), kg::CheckFlashAttnMma128);
  rejects_indexed(build(64, 4, 2, 256, 0.0f), kg::CheckFlashAttnVec);
  rejects_indexed(build(256, 4, 2, 256, 0.0f), kg::CheckFlashAttnVec256);
  auto* mla_q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 576, 2, 4));
  auto* mla_k = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, 576, 256, 1));
  auto* mla_v = ggml_view_3d(c(), mla_k, 512, 256, 1, mla_k->nb[1], mla_k->nb[2], 0);
  TensorArena::Bind(mla_v, reinterpret_cast<std::uint64_t>(mla_k->data));
  auto* mla_mask = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 256, 2));
  auto* mla = Place(ggml_flash_attn_ext(c(), mla_q, mla_k, mla_v, mla_mask, 0.1f, 0, 0));
  rejects_indexed(mla, kg::CheckFlashAttnMmaMla);
  EXPECT_TRUE(kg::CheckFlashAttnMma(build(512, 64, 1, 256, 0.0f)).has_value());
  EXPECT_TRUE(kg::CheckFlashAttnMma(build(256, 24, 2, 256, 0.0f)).has_value());
  // A query-head group of 3 or 4 takes the 4-head tiles (K2).
  EXPECT_TRUE(kg::CheckFlashAttnMma(build(256, 8, 2, 256, 0.0f)).has_value());
  EXPECT_TRUE(kg::CheckFlashAttnMma(build(512, 6, 2, 256, 0.0f)).has_value());
  // Head sizes without these kernels, ALiBi, unpadded cells, and a query
  // group of 2 or fewer.
  EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma(build(128, 16, 2, 256, 0.0f))),
            KernelError::kRejected);
  EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma(build(512, 64, 1, 256, 1.0f))),
            KernelError::kRejected);
  EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma(build(512, 64, 1, 300, 0.0f))),
            KernelError::kRejected);
  EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma(build(256, 4, 2, 256, 0.0f))), KernelError::kRejected);
  EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma(build(512, 2, 2, 256, 0.0f))), KernelError::kRejected);
  // Sinks where a 4-head tile would read past the last head's (a group of 3).
  ggml_tensor* three = build(256, 6, 2, 256, 0.0f);
  ggml_flash_attn_ext_add_sinks(three, Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 6)));
  EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma(three)), KernelError::kRejected);
  // Sinks where a group of 8 would read past the last head's: Qwen3.8's 12
  // query heads per KV head. DeepSeek's 64 take them.
  ggml_tensor* qwen = build(256, 24, 2, 256, 0.0f);
  ggml_flash_attn_ext_add_sinks(qwen, Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24)));
  EXPECT_EQ(FailedCode(kg::CheckFlashAttnMma(qwen)), KernelError::kRejected);
  ggml_tensor* deepseek = build(512, 64, 1, 256, 0.0f);
  ggml_flash_attn_ext_add_sinks(deepseek, Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 64)));
  EXPECT_TRUE(kg::CheckFlashAttnMma(deepseek).has_value());
}

// ---- Reads, writes and scratch stay within bounds ----

// The over-read probe, as for the EXL3 plan's operations
// (ggml_exl3_ops_test.cc): every operand, and the pool workspace sized
// exactly to the operation's plan, in device VMM, first ending flush against
// an unmapped granule, then starting flush after one. Each operation must
// complete without a fault, draw no more scratch than planned (the pool
// would end the process), and write what it writes in cudaMalloc memory.
TEST_F(GgmlExtOpsTest, OperationsReadWriteAndDrawOnlyWhatTheyShould) {
  enum class Where : std::uint8_t { kMalloc, kEnd, kStart };
  auto memory = std::move(llmp::providers::cuda::OpenDeviceMemory(0).value());
  std::size_t device_class = 0;
  for (std::size_t i = 0; i < memory->Classes().size(); ++i) {
    if (memory->Classes()[i].kind == llmp::providers::BackingKind::kDevice) {
      device_class = i;
    }
  }
  const std::uint64_t granule = memory->Granularity().value();
  struct Mapped {
    llmp::providers::ReservationId reservation;
    llmp::providers::BackingId backing;
    std::uint64_t offset;
    std::uint64_t size;
  };
  std::vector<Mapped> mapped;
  const auto allocate = [&](Where where, std::uint64_t bytes) -> std::uint64_t {
    if (where == Where::kMalloc) {
      return Allocate(bytes);
    }
    const std::uint64_t size = (bytes + granule - 1) / granule * granule;
    const auto reservation = memory->Reserve(Bytes(size + granule)).value();
    const auto backing = memory->Create(device_class, Bytes(size)).value();
    const std::uint64_t offset = where == Where::kStart ? granule : 0;
    EXPECT_TRUE(memory->Map(reservation, Bytes(offset), backing).has_value());
    EXPECT_TRUE(memory
                    ->SetAccess(reservation, Bytes(offset), Bytes(size),
                                llmp::providers::Access::kReadWrite)
                    .has_value());
    mapped.push_back({reservation, backing, offset, size});
    const std::uint64_t base = memory->RangeOf(reservation).value().base + offset;
    return where == Where::kEnd ? base + size - bytes : base;
  };
  const auto drained = [&]() -> bool {
    const auto fence = execution_->Record(stream_);
    if (!fence) {
      return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (std::chrono::steady_clock::now() < deadline) {
      const auto state = execution_->Query(*fence);
      if (!state) {
        return false;
      }
      if (*state == FenceState::kComplete) {
        return execution_->Release(*fence).has_value();
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return false;
  };

  using PlaceFn = std::function<ggml_tensor*(ggml_tensor*)>;
  using Plan = std::function<std::expected<std::uint64_t, KernelFailure>(const LaunchContext&)>;
  using Run = std::function<std::expected<void, KernelFailure>(LaunchContext&)>;
  struct Built {
    std::vector<ggml_tensor*> outputs;
    Plan plan;
    Run run;
  };
  const auto bytes_of = [](const auto& values) {
    const auto view = std::as_bytes(std::span(values));
    return std::vector<std::byte>(view.begin(), view.end());
  };
  const auto check = [&](const std::string& what,
                         const std::vector<std::vector<std::byte>>& operands,
                         const std::function<Built(ggml_context*, const PlaceFn&)>& build) {
    SCOPED_TRACE(what);
    std::vector<std::vector<std::byte>> first;
    for (const Where where : {Where::kMalloc, Where::kEnd, Where::kStart}) {
      auto arena = TensorArena::Create(64).value();
      std::size_t placed = 0;
      const PlaceFn place = [&](ggml_tensor* tensor) {
        const std::size_t size = ggml_nbytes(tensor);
        const std::uint64_t address = allocate(where, size);
        TensorArena::Bind(tensor, address);
        void* data = reinterpret_cast<void*>(address);  // NOLINT(performance-no-int-to-ptr)
        if (placed < operands.size() && !operands[placed].empty()) {
          EXPECT_EQ(operands[placed].size(), size) << "operand " << placed;
          EXPECT_EQ(cudaMemcpy(data, operands[placed].data(),
                               std::min(size, operands[placed].size()), cudaMemcpyHostToDevice),
                    cudaSuccess);
        } else {
          EXPECT_EQ(cudaMemset(data, 0xA5, size), cudaSuccess);
        }
        ++placed;
        return tensor;
      };
      const Built built = build(arena.context(), place);
      ASSERT_EQ(placed, operands.size());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::uint64_t scratch = 0;
      {
        auto planner =
            LaunchContext::Create(0, *execution_, stream_, {.base = 0, .size = Bytes(0)});
        ASSERT_TRUE(planner.has_value()) << planner.error().detail;
        const auto planned = built.plan(**planner);
        ASSERT_TRUE(planned.has_value()) << planned.error().detail;
        scratch = *planned;
      }
      // The workspace's base is 256-byte aligned (launch.h), so its size is
      // the plan's rounded up to the pool's blocks.
      scratch = (scratch + 255) / 256 * 256;
      const std::uint64_t pool = scratch == 0 ? 0 : allocate(where, scratch);
      auto launch =
          LaunchContext::Create(0, *execution_, stream_, {.base = pool, .size = Bytes(scratch)});
      ASSERT_TRUE(launch.has_value()) << launch.error().detail;
      const auto ran = built.run(**launch);
      ASSERT_TRUE(ran.has_value()) << ran.error().detail;
      ASSERT_TRUE(drained()) << "a fault with operands at placement " << static_cast<int>(where);
      launch->reset();
      for (std::size_t o = 0; o < built.outputs.size(); ++o) {
        std::vector<std::byte> out(ggml_nbytes(built.outputs[o]));
        ASSERT_EQ(
            cudaMemcpy(out.data(), built.outputs[o]->data, out.size(), cudaMemcpyDeviceToHost),
            cudaSuccess);
        if (where == Where::kMalloc) {
          first.push_back(std::move(out));
        } else {
          EXPECT_TRUE(out == first[o])
              << "output " << o << " at placement " << static_cast<int>(where);
        }
      }
    }
  };
  const Plan no_scratch = [](const LaunchContext&) -> std::expected<std::uint64_t, KernelFailure> {
    return 0;
  };

  // The quantized products at both families, dense and over experts: the
  // weights' last row read in whole 512-element steps and no further.
  for (const auto& [type, columns] : std::vector<std::pair<ggml_type, std::int64_t>>{
           {GGML_TYPE_Q8_0, 3}, {GGML_TYPE_Q5_K, 40}, {GGML_TYPE_MXFP4, 40}}) {
    const Quantized w = Quantize(type, 2048, 96, 201);
    check(std::string("mul_mat ") + ggml_type_name(type) + " x " + std::to_string(columns),
          {bytes_of(w.bytes), bytes_of(Normal(202, static_cast<std::size_t>(2048 * columns))), {}},
          [&](ggml_context* ctx, const PlaceFn& place) {
            ggml_tensor* tw = place(ggml_new_tensor_2d(ctx, type, 2048, 96));
            ggml_tensor* tx = place(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, columns));
            ggml_tensor* node = place(ggml_mul_mat(ctx, tw, tx));
            const bool vector = columns <= 8;
            return Built{.outputs = {node},
                         .plan =
                             [node, vector](const LaunchContext& l) {
                               return vector ? kg::PlanMulMatVecQ(l, node)
                                             : kg::PlanMulMatQ(l, node);
                             },
                         .run =
                             [node, vector](LaunchContext& l) {
                               return vector ? kg::MulMatVecQ(l, node) : kg::MulMatQ(l, node);
                             }};
          });
  }
  for (const std::int64_t tokens : {2, 24}) {
    const Quantized w = Quantize(GGML_TYPE_IQ2_XS, 2048, std::int64_t{32} * 8, 203);
    std::vector<std::int32_t> ids;
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int32_t e = 0; e < 6; ++e) {
        ids.push_back(static_cast<std::int32_t>((t + (std::int64_t{e} * 3)) % 8));  // 7 among them
      }
    }
    check("mul_mat_id IQ2_XS x " + std::to_string(tokens),
          {bytes_of(w.bytes),
           bytes_of(Normal(204, static_cast<std::size_t>(2048 * tokens))),
           bytes_of(ids),
           {}},
          [&](ggml_context* ctx, const PlaceFn& place) {
            ggml_tensor* tw = place(ggml_new_tensor_3d(ctx, GGML_TYPE_IQ2_XS, 2048, 32, 8));
            ggml_tensor* tx = place(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, tokens));
            ggml_tensor* tids = place(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 6, tokens));
            ggml_tensor* node = place(ggml_mul_mat_id(ctx, tw, tx, tids));
            const bool vector = tokens <= 8;
            return Built{.outputs = {node},
                         .plan =
                             [node, vector](const LaunchContext& l) {
                               return vector ? kg::PlanMulMatVecQ(l, node)
                                             : kg::PlanMulMatQ(l, node);
                             },
                         .run =
                             [node, vector](LaunchContext& l) {
                               return vector ? kg::MulMatVecQ(l, node) : kg::MulMatQ(l, node);
                             }};
          });
  }

  // Expert tails: empty leading/middle experts, partial token/output-row
  // tiles, and ordinary/compact single/paired preparation. T257 keeps the
  // original stream-K grid fully occupied on GB10, so no later fixup
  // allocation can hide the final quantized-column over-read. Include raw
  // FP4's ordinary preparation; compact/pair contracts remain non-FP4.
  for (const auto type :
       {GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
    constexpr std::int64_t k = 512;
    constexpr std::int64_t out = 129;
    constexpr std::int64_t experts = 64;
    constexpr std::int64_t tokens = 257;
    const auto a = Quantize(type, k, out * experts, 221);
    const auto b = Quantize(type, k, out * experts, 222);
    std::vector<std::int32_t> ids;
    for (std::int64_t t = 0; t < tokens; ++t) {
      ids.push_back(63);
      ids.push_back(static_cast<std::int32_t>(17 + (t % 8)));
    }
    const bool fp4 = type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4;
    // Mode 4: FP4 weights' ordinary preparation with the FP4-activation
    // opt-in (D-130), whose packing draws other scratch. Mode 5: MXFP4's
    // with MXFP8 activations (G6a).
    for (const int mode : {0, 1, 2, 3, 4, 5}) {
      if (mode == 5 ? type != GGML_TYPE_MXFP4 : fp4 ? mode != 0 && mode != 4 : mode == 4) {
        continue;
      }
      const bool paired = mode % 2 != 0 && mode != 5;
      const bool compact = mode == 2 || mode == 3;
      const ggml_prec precision = mode == 4   ? GGML_PREC_Q4
                                  : mode == 5 ? GGML_PREC_F8
                                              : GGML_PREC_UNDEFINED;
      check(std::string(compact ? "compact experts " : "ordinary experts ") + ggml_type_name(type) +
                (paired ? " pair" : " one") + std::string(PrecisionLabel(precision)),
            {bytes_of(a.bytes),
             bytes_of(b.bytes),
             bytes_of(Normal(223, static_cast<std::size_t>(k * tokens))),
             bytes_of(ids),
             {},
             {}},
            [&](ggml_context* ctx, const PlaceFn& place) {
              auto* wa = place(ggml_new_tensor_3d(ctx, type, k, out, experts));
              auto* wb = place(ggml_new_tensor_3d(ctx, type, k, out, experts));
              auto* x = place(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, tokens));
              auto* routes = place(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, tokens));
              auto* first = place(ggml_mul_mat_id(ctx, wa, x, routes));
              auto* second = place(ggml_mul_mat_id(ctx, wb, x, routes));
              ggml_prec_set_src(first, precision, 1);
              ggml_prec_set_src(second, precision, 1);
              return Built{.outputs = paired ? std::vector{first, second} : std::vector{first},
                           .plan =
                               [first, second, paired, compact](const LaunchContext& l) {
                                 if (paired) {
                                   return kg::PlanMulMatIdQPair(l, first, second, compact);
                                 }
                                 return compact ? kg::PlanMulMatIdQCompact(l, first)
                                                : kg::PlanMulMatQ(l, first);
                               },
                           .run =
                               [first, second, paired, compact](LaunchContext& l) {
                                 if (paired) {
                                   return kg::MulMatIdQPair(l, first, second, compact);
                                 }
                                 return compact ? kg::MulMatIdQCompact(l, first)
                                                : kg::MulMatQ(l, first);
                               }};
            });
    }
  }

  // Flash attention: DeepSeek's decode, its sparse gather and a chunk;
  // Qwen3.8's rows.
  struct Fa {
    std::int64_t head, heads, kv_heads, rows, cells;
    std::int32_t n_kv_max;
  };
  for (const Fa& fa :
       {Fa{512, 64, 1, 1, 256, 0}, Fa{512, 64, 1, 1, 4096, 128}, Fa{512, 64, 1, 17, 4096, 128},
        Fa{256, 24, 2, 17, 4096, 128}, Fa{512, 64, 1, 9, 512, 0}, Fa{256, 24, 2, 5, 256, 0}}) {
    const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
    std::vector<float> mask(n(fa.cells * fa.rows), -std::numeric_limits<float>::infinity());
    for (std::int64_t r = 0; r < fa.rows; ++r) {
      const std::int64_t visible = fa.n_kv_max > 0 ? fa.n_kv_max : fa.cells - fa.rows + r + 1;
      for (std::int64_t cell = 0; cell < visible; ++cell) {
        mask[n((r * fa.cells) + (fa.n_kv_max > 0 ? cell * 31 : cell))] = 0.0f;
      }
    }
    check("flash_attn D " + std::to_string(fa.head) + " x " + std::to_string(fa.rows) +
              (fa.n_kv_max > 0 ? " sparse" : ""),
          {bytes_of(Normal(205, n(fa.head * fa.rows * fa.heads))),
           bytes_of(Halves(Normal(206, n(fa.head * fa.cells * fa.kv_heads)))),
           bytes_of(Halves(Normal(207, n(fa.head * fa.cells * fa.kv_heads)))),
           bytes_of(Halves(mask)),
           bytes_of(Normal(208, n(fa.heads))),
           {}},
          [&](ggml_context* ctx, const PlaceFn& place) {
            ggml_tensor* q =
                place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, fa.head, fa.rows, fa.heads, 1));
            ggml_tensor* k =
                place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, fa.head, fa.cells, fa.kv_heads, 1));
            ggml_tensor* v =
                place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, fa.head, fa.cells, fa.kv_heads, 1));
            ggml_tensor* m = place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, fa.cells, fa.rows, 1, 1));
            ggml_tensor* sinks = place(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, fa.heads));
            ggml_tensor* node = ggml_flash_attn_ext(ctx, q, k, v, m, 0.05f, 0.0f, 0.0f);
            // Sinks only where the heads per KV head are whole groups of 8
            // (validate_ext.h): DeepSeek's.
            if ((fa.heads / fa.kv_heads) % 8 == 0) {
              ggml_flash_attn_ext_add_sinks(node, sinks);
            }
            if (fa.n_kv_max > 0) {
              ggml_flash_attn_ext_set_n_kv_max(node, fa.n_kv_max);
            }
            place(node);
            return Built{
                .outputs = {node},
                .plan =
                    [node](const LaunchContext& l) -> std::expected<std::uint64_t, KernelFailure> {
                  auto plan = kg::PlanFlashAttnMma(l, node, true);
                  if (!plan) {
                    return std::unexpected(plan.error());
                  }
                  return plan->scratch;
                },
                .run = [node](LaunchContext& l) { return kg::FlashAttnMma(l, node, true); }};
          });
  }

  // The indexer's scores and top-k (the radix select and the bitonic
  // argsort), and a dequantizing gather of the table's last rows.
  check("lightning_indexer",
        {bytes_of(Normal(209, std::size_t{128} * 64 * 3)),
         bytes_of(Halves(Normal(210, std::size_t{128} * 1000))),
         bytes_of(Normal(211, std::size_t{64} * 3)),
         bytes_of(Halves(std::vector<float>(std::size_t{1000} * 3, 0.0f))),
         {}},
        [&](ggml_context* ctx, const PlaceFn& place) {
          ggml_tensor* q = place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 64, 3, 1));
          ggml_tensor* k = place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 128, 1, 1000, 1));
          ggml_tensor* w = place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 3, 1, 1));
          ggml_tensor* m = place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1000, 3, 1, 1));
          ggml_tensor* node = place(ggml_lightning_indexer(ctx, q, k, w, m));
          return Built{.outputs = {node}, .plan = no_scratch, .run = [node](LaunchContext& l) {
                         return kg::LightningIndexer(l, node);
                       }};
        });
  for (const std::int64_t cells : {700, 5000}) {
    std::vector<float> scores(static_cast<std::size_t>(cells * 2));
    // Distinct: one answer. std::ranges::iota needs an incrementable type.
    std::iota(scores.begin(), scores.end(), 0.0f);  // NOLINT(modernize-use-ranges)
    check("top_k of " + std::to_string(cells), {bytes_of(scores), {}},
          [&](ggml_context* ctx, const PlaceFn& place) {
            ggml_tensor* in = place(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cells, 2));
            ggml_tensor* node = place(ggml_top_k(ctx, in, 512));
            return Built{.outputs = {},  // the radix select's order is not fixed
                         .plan = [node](const LaunchContext& l) { return kg::PlanTopK(l, node); },
                         .run = [node](LaunchContext& l) { return kg::TopK(l, node); }};
          });
  }
  {
    const Quantized table = Quantize(GGML_TYPE_Q5_K, 4096, 16, 212);
    const std::vector<std::int32_t> rows = {15, 0, 15, 7};
    check("get_rows Q5_K", {bytes_of(table.bytes), bytes_of(rows), {}},
          [&](ggml_context* ctx, const PlaceFn& place) {
            ggml_tensor* t = place(ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, 4096, 16));
            ggml_tensor* ids = place(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4));
            ggml_tensor* node = place(ggml_get_rows(ctx, t, ids));
            return Built{.outputs = {node}, .plan = no_scratch, .run = [node](LaunchContext& l) {
                           return kg::GetRowsExt(l, node);
                         }};
          });
  }

  // Qwen3.8's linear attention.
  check("ssm_conv",
        {bytes_of(Normal(213, std::size_t{3 + 5} * 1024)),
         bytes_of(Normal(214, std::size_t{4} * 1024)),
         {}},
        [&](ggml_context* ctx, const PlaceFn& place) {
          ggml_tensor* x = place(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3 + 5, 1024, 1));
          ggml_tensor* w = place(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1024));
          ggml_tensor* node = place(ggml_ssm_conv(ctx, x, w));
          return Built{.outputs = {node}, .plan = no_scratch, .run = [node](LaunchContext& l) {
                         return kg::SsmConv(l, node);
                       }};
        });
  check("gated_delta_net",
        {bytes_of(Normal(215, std::size_t{128} * 16 * 3)),
         bytes_of(Normal(216, std::size_t{128} * 16 * 3)),
         bytes_of(Normal(217, std::size_t{128} * 48 * 3)),
         bytes_of(Uniform(218, std::size_t{48} * 3, -1.0f, -0.1f)),
         bytes_of(Uniform(219, std::size_t{48} * 3, 0.0f, 1.0f)),
         bytes_of(Normal(220, std::size_t{128} * 128 * 48, 0.1f)),
         {}},
        [&](ggml_context* ctx, const PlaceFn& place) {
          ggml_tensor* q = place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 16, 3, 1));
          ggml_tensor* k = place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 16, 3, 1));
          ggml_tensor* v = place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 48, 3, 1));
          ggml_tensor* g = place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 48, 3, 1));
          ggml_tensor* b = place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 48, 3, 1));
          ggml_tensor* s = place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 128, 48, 1));
          ggml_tensor* node = place(ggml_gated_delta_net(ctx, q, k, v, g, b, s, 1));
          return Built{.outputs = {node}, .plan = no_scratch, .run = [node](LaunchContext& l) {
                         return kg::GatedDeltaNet(l, node);
                       }};
        });

  Finish();
  for (const Mapped& m : mapped) {
    EXPECT_TRUE(memory->Unmap(m.reservation, Bytes(m.offset), Bytes(m.size)).has_value());
    EXPECT_TRUE(memory->Release(m.backing).has_value());
    EXPECT_TRUE(memory->Free(m.reservation).has_value());
  }
}

// ---- The registry ----

TEST_F(GgmlExtOpsTest, TheRegistryDeclaresAndBindsEveryNewImplementation) {
  const std::vector<llmp::execution::Implementation> declared = kg::Implementations();
  const auto registry = llmp::execution::Registry::Create(declared).value();
  const std::array<std::pair<const char*, llmp::ir::OpKey>, 33> expected = {{
      {"ggml.mul_mat.mmvq", llmp::ir::Primitive(llmp::ir::Op::kMatMul)},
      {"ggml.mul_mat.mmq", llmp::ir::Primitive(llmp::ir::Op::kMatMul)},
      {"ggml.mul_mat.fwht", llmp::ir::Primitive(llmp::ir::Op::kMatMul)},
      {"ggml.mul_mat_id.mmvq", llmp::ir::Primitive(llmp::ir::Op::kMatMulId)},
      {"ggml.mul_mat_id.mmq", llmp::ir::Primitive(llmp::ir::Op::kMatMulId)},
      {"llmp.mul_mat_id.mmq_pair", llmp::ir::Primitive(llmp::ir::Op::kMatMulId)},
      {"llmp.mul_mat_id.mmq_compact", llmp::ir::Primitive(llmp::ir::Op::kMatMulId)},
      {"llmp.mul_mat_id.mmq_pair_compact", llmp::ir::Primitive(llmp::ir::Op::kMatMulId)},
      {"llmp.mul_mat_id.q2_d2r", llmp::ir::Primitive(llmp::ir::Op::kMatMulId)},
      {"ggml.sub", llmp::ir::Primitive(llmp::ir::Op::kSub)},
      {"ggml.div", llmp::ir::Primitive(llmp::ir::Op::kDiv)},
      {"ggml.scale", llmp::ir::Primitive(llmp::ir::Op::kScale)},
      {"ggml.unary", llmp::ir::Primitive(llmp::ir::Op::kUnary)},
      {"ggml.clamp", llmp::ir::Primitive(llmp::ir::Op::kClamp)},
      {"ggml.fill", llmp::ir::Primitive(llmp::ir::Op::kFill)},
      {"ggml.repeat", llmp::ir::Primitive(llmp::ir::Op::kRepeat)},
      {"ggml.concat", llmp::ir::Primitive(llmp::ir::Op::kConcat)},
      {"ggml.sum_rows", llmp::ir::Primitive(llmp::ir::Op::kSumRows)},
      {"ggml.argsort.bitonic", llmp::ir::Primitive(llmp::ir::Op::kArgsort)},
      {"ggml.top_k.radix", llmp::ir::Primitive(llmp::ir::Op::kTopK)},
      {"ggml.swiglu_clamp", llmp::ir::Primitive(llmp::ir::Op::kGlu)},
      {"ggml.rope.ext", llmp::ir::Primitive(llmp::ir::Op::kRope)},
      {"ggml.get_rows.ext", llmp::ir::Primitive(llmp::ir::Op::kGetRows)},
      {"ggml.set_rows.ext", llmp::ir::Primitive(llmp::ir::Op::kCacheStore)},
      {"ggml.ssm_conv", llmp::ir::Primitive(llmp::ir::Op::kSsmConv)},
      {"ggml.gated_delta_net", llmp::ir::Primitive(llmp::ir::Op::kGatedDeltaNet)},
      {"ggml.lightning_indexer.wmma", llmp::ir::Primitive(llmp::ir::Op::kIndexScore)},
      {"ggml.hc_comb", llmp::ir::Primitive(llmp::ir::Op::kHcMix)},
      {"ggml.hc_pre", llmp::ir::Primitive(llmp::ir::Op::kHcPre)},
      {"ggml.hc_post", llmp::ir::Primitive(llmp::ir::Op::kHcPost)},
      {"ggml.flash_attn_ext.mma", llmp::ir::Primitive(llmp::ir::Op::kAttention)},
      {"llmp.mqa.hca_tokentile", llmp::ir::Primitive(llmp::ir::Op::kAttention)},
      {"ggml.flash_attn_ext.mma_d128", llmp::ir::Primitive(llmp::ir::Op::kAttention)},
  }};
  for (const auto& [name, operation] : expected) {
    const std::size_t index = registry.Find(name).value_or(registry.size());
    ASSERT_LT(index, registry.size()) << name;
    EXPECT_EQ(registry.at(index).operation, operation) << name;
    const auto kernel = kg::Kernel::Bind(registry.at(index));
    ASSERT_TRUE(kernel.has_value()) << name;
    EXPECT_EQ(kernel->name(), name);
    EXPECT_EQ(kernel->arity(), std::string_view(name) == kg::kMulMatIdQPair ||
                                       std::string_view(name) == kg::kMulMatIdQPairCompact
                                   ? 2U
                                   : 1U)
        << name;
  }
  // A bound kernel checks and runs its node: scale through the registry.
  const auto scale = kg::Kernel::Bind(declared[registry.Find("ggml.scale").value_or(0)]).value();
  const std::vector<float> x = Normal(171, 64);
  ggml_tensor* in = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 64), x);
  ggml_tensor* node = Place(ggml_scale(c(), in, 2.0f));
  const std::array<ggml_tensor*, 1> nodes = {node};
  Launched(scale.Run(launch(), nodes), "ggml.scale through the registry");
  const auto got = Download(node);
  for (std::size_t i = 0; i < x.size(); ++i) {
    ASSERT_EQ(got[i], 2.0f * x[i]);
  }
  // A node of another operation is refused before any launch.
  const std::array<const ggml_tensor*, 1> wrong = {Place(ggml_relu(c(), in))};
  EXPECT_EQ(FailedCode(scale.Check(wrong)), KernelError::kRejected);
}

// Compare the owner's closed packed launcher with the independent original
// packed MMA while giving every inactive coordinate a different legal pitch.
// This includes the one-row Q permutation canonicalized by native lowering.
TEST_F(GgmlExtOpsTest, OwnerAttentionIgnoresOnlySingletonStrides) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "Owner implementation is GB10 only";
  constexpr std::int64_t cells = 512, owners = 2;
  for (const auto [d, heads, cap] :
       {std::array<std::int64_t, 3>{256, 8, 50}, {256, 8, 0}, {256, 16, 0}, {512, 32, 0}}) {
    SCOPED_TRACE(d);
    SCOPED_TRACE(heads);
    SCOPED_TRACE(cap);
    const auto kvh = heads / (d == 256 ? 2 : 8);
    const auto n = [](std::int64_t x) { return static_cast<std::size_t>(x); };
    auto arena = TensorArena::Create(64).value();
    auto* ctx = arena.context();
    auto* raw_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, owners),
                        Normal(28601, n(d * heads * owners)));
    auto* raw_k = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners),
                        Halves(Normal(28602, n(d * kvh * cells * owners))));
    auto* raw_v = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners),
                        Halves(Normal(28603, n(d * kvh * cells * owners))));
    const auto permute = [&](ggml_tensor* tensor) {
      auto* view = ggml_permute(ctx, tensor, 0, 2, 1, 3);
      TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(tensor->data));
      return view;
    };
    auto* q = permute(raw_q);
    std::vector<ggml_fp16_t> masks(n(cells * 32 * owners), ggml_fp32_to_fp16(-INFINITY));
    for (std::int64_t owner = 0; owner < owners; ++owner)
      std::fill_n(masks.begin() + owner * cells * 32, cells - owner * 32, ggml_fp16_t{0});
    auto* mask = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, owners), masks);
    auto* reference = Place(ggml_flash_attn_ext(ctx, q, permute(raw_k), permute(raw_v), mask, 1, 0,
                                                static_cast<float>(cap)));
    ggml_prec_set_acc(reference, GGML_PREC_F32);
    std::array<ggml_tensor*, 4> keys{}, values{};
    for (std::int64_t owner = 0; owner < owners; ++owner)
      for (const bool value : {false, true}) {
        auto* root = value ? raw_v : raw_k;
        auto* view = ggml_view_4d(ctx, root, d, kvh, cells, 1, n(d * 2), n(d * kvh * 2),
                                  n(d * kvh * cells * 2), n(owner * d * kvh * cells * 2));
        TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(root->data) + view->view_offs);
        (value ? values : keys)[n(owner)] = permute(view);
      }
    auto* output = Place(
        kg::FlashAttnOwnersNode(ctx, q, mask, keys, values, 2, 2, 0, static_cast<float>(cap)));
    auto original = d == 256 ? kg::PlanFlashAttnMmaGqa2(launch(), reference)
                             : kg::PlanFlashAttnMma(launch(), reference);
    ASSERT_TRUE(original) << original.error().detail;
    auto initial = kg::FlashAttnOwnersFromNode(output);
    ASSERT_TRUE(initial) << initial.error().detail;
    auto planned = kg::PlanFlashAttnOwners(launch(), *initial);
    ASSERT_TRUE(planned) << planned.error().detail;
    ASSERT_LE(original->scratch, kWorkspace);
    ASSERT_LE(planned->original.scratch, kWorkspace);
    if (d == 256)
      ASSERT_TRUE(kg::FlashAttnMmaGqa2(launch(), reference));
    else
      ASSERT_TRUE(kg::FlashAttnMma(launch(), reference));
    const auto want = Download(reference);
    std::array<ggml_tensor, 7> descriptors{*q,       *mask,      *output,   *keys[0],
                                           *keys[1], *values[0], *values[1]};
    for (auto& descriptor : descriptors)
      for (std::size_t axis = 0; axis < 4; ++axis)
        if (descriptor.ne[axis] == 1) descriptor.nb[axis] = 4;
    // The real lowered Q chooses this unused row pitch, rather than its
    // historical whole-head-plane pitch. Neither changes an addressed byte.
    descriptors[0].nb[1] = n(d) * sizeof(float);
    auto normalized = *initial;
    normalized.q = &descriptors[0];
    normalized.mask = &descriptors[1];
    normalized.output = &descriptors[2];
    normalized.k[0] = &descriptors[3];
    normalized.k[1] = &descriptors[4];
    normalized.v[0] = &descriptors[5];
    normalized.v[1] = &descriptors[6];
    ASSERT_TRUE(kg::CheckFlashAttnOwners(*initial));
    ASSERT_TRUE(kg::FlashAttnOwnerRoots(launch(), *initial));
    const auto baseline = Download(output);
    ASSERT_TRUE(kg::CheckFlashAttnOwners(normalized));
    ASSERT_TRUE(kg::FlashAttnOwnerRoots(launch(), normalized));
    const auto got = Download(output);
    ASSERT_EQ(got.size(), baseline.size());
    ASSERT_EQ(std::memcmp(got.data(), baseline.data(), got.size() * sizeof(float)), 0);
    ASSERT_EQ(got.size(), want.size());
    ExpectNmse(got, std::vector<double>(want.begin(), want.end()), kFlashAttnNmse,
               "owner singleton strides");
    // Every real row/head/owner pitch remains mandatory. Inactive pitches
    // do not license an altered stream layout or a stale view address.
    for (auto& descriptor : descriptors)
      for (std::size_t axis = 0; axis < 4; ++axis)
        if (descriptor.ne[axis] > 1) {
          const auto before = descriptor.nb[axis];
          descriptor.nb[axis] += 16;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(normalized));
          descriptor.nb[axis] = before;
        }
    const auto data = descriptors[0].data;
    descriptors[0].data = static_cast<std::byte*>(data) + 16;
    EXPECT_FALSE(kg::CheckFlashAttnOwners(normalized));
    descriptors[0].data = data;
  }
}

void GgmlExtOpsTest::MultirowOwnerControl(
    std::span<const std::pair<std::int64_t, std::int64_t>> shapes) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "Owner implementation is GB10 only";
  constexpr std::int64_t d = 256, heads = 8, kvh = 4, owners = 2;
  const auto n = [](std::int64_t value) { return static_cast<std::size_t>(value); };
  const auto submission = execution_->Submission(stream_);
  ASSERT_TRUE(submission);
  const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
  for (const int cap : {0, 50}) {
    for (const auto [rows, cells] : shapes) {
      if (cap == 50 && cells > 16384) continue;
      SCOPED_TRACE(cap);
      SCOPED_TRACE(cells);
      SCOPED_TRACE(rows);
      const auto padded_rows = (rows + 31) / 32 * 32;
      auto arena = TensorArena::Create(64).value();
      auto* ctx = arena.context();
      auto qdata = Normal(18301, n(d * heads * rows * owners), 8.0F);
      const auto kdata = Halves(Normal(18302, n(d * kvh * cells * owners), 4.0F));
      const auto vdata = Halves(Normal(18303, n(d * kvh * cells * owners)));
      auto* raw_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, rows, owners), qdata);
      auto* raw_k = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), kdata);
      auto* raw_v = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), vdata);
      const auto permute = [&](ggml_tensor* tensor) {
        auto* view = ggml_permute(ctx, tensor, 0, 2, 1, 3);
        TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(tensor->data));
        return view;
      };
      auto* q = permute(raw_q);
      std::array<ggml_tensor*, 4> keys{}, values{};
      const auto part = n(d * kvh * cells);
      for (std::size_t owner = 0; owner < 2; ++owner) {
        const auto begin = static_cast<std::ptrdiff_t>(owner * part);
        const auto end = begin + static_cast<std::ptrdiff_t>(part);
        keys[owner] =
            permute(Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                          std::vector<ggml_fp16_t>(kdata.begin() + begin, kdata.begin() + end)));
        values[owner] =
            permute(Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                          std::vector<ggml_fp16_t>(vdata.begin() + begin, vdata.begin() + end)));
      }
      std::vector<ggml_fp16_t> masks(n(cells * padded_rows * owners), 0xFC00);
      const auto fresh_masks = [&](std::int64_t shift) {
        std::fill(masks.begin(), masks.end(), ggml_fp16_t{0xFC00});
        for (std::int64_t owner = 0; owner < owners; ++owner)
          for (std::int64_t row = 0; row < rows; ++row) {
            const auto visible = cells - rows - owner * 32 - shift + row + 1;
            ASSERT_GE(visible, 0);
            ASSERT_LE(visible, cells);
            std::fill_n(
                masks.begin() + static_cast<std::ptrdiff_t>((owner * padded_rows + row) * cells),
                visible, ggml_fp16_t{0});
          }
      };
      fresh_masks(0);
      auto* mask =
          Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, padded_rows, 1, owners), masks);
      auto* packed = Place(ggml_flash_attn_ext(ctx, q, permute(raw_k), permute(raw_v), mask, 1, 0,
                                               static_cast<float>(cap)));
      ggml_prec_set_acc(packed, GGML_PREC_F32);
      auto* node = Place(
          kg::FlashAttnOwnersNode(ctx, q, mask, keys, values, 2, 2, 0, static_cast<float>(cap)));
      auto inputs = kg::FlashAttnOwnersFromNode(node);
      ASSERT_TRUE(inputs) << inputs.error().detail;
      auto original = kg::PlanFlashAttnMmaGqa2(launch(), packed);
      auto actual = kg::PlanFlashAttnOwners(launch(), *inputs);
      ASSERT_TRUE(original && actual);
      const int columns = rows <= 4 ? 4 : rows <= 8 ? 8 : rows <= 16 ? 16 : 32;
      EXPECT_EQ(actual->original.columns, columns);
      EXPECT_EQ(actual->original.columns, original->columns);
      EXPECT_EQ(actual->original.group, 2);
      EXPECT_EQ(actual->original.blocks, original->blocks);
      EXPECT_EQ(actual->original.scratch, original->scratch);
      EXPECT_TRUE(actual->original.mask_prepass);
      const auto scratch = original->scratch;
      auto paid = LaunchContext::Create(0, *execution_, stream_,
                                        {.base = Allocate(scratch), .size = Bytes(scratch)});
      ASSERT_TRUE(paid);
      auto short_pool = LaunchContext::Create(
          0, *execution_, stream_, {.base = Allocate(scratch), .size = Bytes(scratch - 1)});
      ASSERT_TRUE(short_pool);
      EXPECT_EQ(FailedCode(kg::FlashAttnOwnerRoots(**short_pool, *inputs)), KernelError::kRejected);
      EXPECT_FALSE((*short_pool)->faulted());
      const auto run = [&](LaunchContext& launch) -> std::expected<void, KernelFailure> {
        if (auto result = kg::FlashAttnMmaGqa2(launch, packed); !result) return result;
        return kg::FlashAttnOwnerRoots(launch, *inputs);
      };
      const auto compare = [&]() {
        const auto reference = Download(packed), got = Download(node);
        ASSERT_EQ(got.size(), n(d * heads * rows * owners));
        ASSERT_EQ(got.size(), reference.size());
        ASSERT_TRUE(std::ranges::all_of(got, [](float value) { return std::isfinite(value); }));
        ASSERT_EQ(std::memcmp(got.data(), reference.data(), got.size() * sizeof(float)), 0);
      };
      ASSERT_TRUE(run(**paid));
      compare();
      auto graph = (*paid)->Capture(run);
      ASSERT_TRUE(graph) << graph.error().detail;
      const auto first = Download(node);
      for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
          qdata = Normal(18304, qdata.size(), 8.0F);
          fresh_masks(32);
          ASSERT_EQ(cudaMemcpyAsync(raw_q->data, qdata.data(), ggml_nbytes(raw_q),
                                    cudaMemcpyHostToDevice, stream),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpyAsync(mask->data, masks.data(), ggml_nbytes(mask),
                                    cudaMemcpyHostToDevice, stream),
                    cudaSuccess);
        }
        const std::vector<float> poison(n(d * heads * rows * owners),
                                        std::numeric_limits<float>::quiet_NaN());
        ASSERT_EQ(cudaMemcpyAsync(node->data, poison.data(), ggml_nbytes(node),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(packed->data, poison.data(), ggml_nbytes(packed),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_TRUE((*paid)->Launch(*graph));
        compare();
        if (pass == 1) EXPECT_NE(first, Download(node));
      }
      auto bad = *inputs;
      bad.logit_softcap = 1;
      EXPECT_EQ(FailedCode(kg::CheckFlashAttnOwners(bad)), KernelError::kRejected);
      bad = *inputs;
      bad.bounded_roots = true;
      EXPECT_EQ(FailedCode(kg::CheckFlashAttnOwners(bad)), KernelError::kRejected);
      bad = *inputs;
      bad.logical_cohort = 3;
      EXPECT_EQ(FailedCode(kg::CheckFlashAttnOwners(bad)), KernelError::kRejected);
      bad = *inputs;
      bad.k[1] = bad.k[0];
      EXPECT_EQ(FailedCode(kg::CheckFlashAttnOwners(bad)), KernelError::kRejected);
      ggml_tensor malformed = *mask;
      malformed.ne[0] = cap == 0 ? 131328 : 16640;
      bad = *inputs;
      bad.mask = &malformed;
      EXPECT_EQ(FailedCode(kg::CheckFlashAttnOwners(bad)), KernelError::kRejected);
      // Keep all row-dependent dimensions/strides coherent: the explicit
      // range gate, not a layout inconsistency, must refuse the next row.
      ggml_tensor too_many_q = *q, too_many_mask = *mask, too_many_output = *node;
      too_many_q.ne[1] = 513;
      too_many_q.nb[3] = n(d * heads * 513) * sizeof(float);
      too_many_mask.ne[1] = 544;
      too_many_mask.nb[2] = too_many_mask.nb[3] = n(cells * 544) * sizeof(ggml_fp16_t);
      too_many_output.ne[2] = 513;
      too_many_output.nb[3] = n(d * heads * 513) * sizeof(float);
      bad = *inputs;
      bad.q = &too_many_q;
      bad.mask = &too_many_mask;
      bad.output = &too_many_output;
      const auto range_refused = kg::CheckFlashAttnOwners(bad);
      ASSERT_FALSE(range_refused);
      EXPECT_EQ(range_refused.error().error, KernelError::kRejected);
      EXPECT_NE(range_refused.error().detail.find("2-to-512-row"), std::string::npos);
      malformed = *mask;
      malformed.ne[1] = 127;
      bad = *inputs;
      bad.mask = &malformed;
      EXPECT_EQ(FailedCode(kg::CheckFlashAttnOwners(bad)), KernelError::kRejected);
      malformed = *node;
      malformed.data = q->data;
      bad = *inputs;
      bad.output = &malformed;
      EXPECT_EQ(FailedCode(kg::CheckFlashAttnOwners(bad)), KernelError::kRejected);
      malformed = *node;
      malformed.data = mask->data;
      bad = *inputs;
      bad.output = &malformed;
      EXPECT_EQ(FailedCode(kg::CheckFlashAttnOwners(bad)), KernelError::kRejected);
      ggml_tensor mask_parent = *mask;
      malformed = *mask;
      malformed.view_src = &mask_parent;
      bad = *inputs;
      bad.mask = &malformed;
      EXPECT_TRUE(kg::CheckFlashAttnOwners(bad));
      malformed.view_offs = 16;
      EXPECT_EQ(FailedCode(kg::CheckFlashAttnOwners(bad)), KernelError::kRejected);
      malformed.view_offs = 0;
      mask_parent.nb[3] = 1ULL << 30U;
      EXPECT_EQ(FailedCode(kg::CheckFlashAttnOwners(bad)), KernelError::kRejected);
      std::cout << "GEMMA_MULTIROW_OWNER cap=" << cap << " rows=" << rows << " cells=" << cells
                << " columns=" << actual->original.columns << " blocks=" << actual->original.blocks
                << " scratch=" << scratch << " exact_eager_and_changed_replay=1\n";
    }
  }
}
TEST_F(GgmlExtOpsTest, GemmaMultirowOwnerRootsMatchPackedMmaEagerAndChangedReplay) {
  std::vector<std::pair<std::int64_t, std::int64_t>> shapes;
  for (const auto rows : {2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128})
    shapes.emplace_back(rows, 512);
  for (const auto cells : {256, 4352, 16384, 32768, 131072}) shapes.emplace_back(128, cells);
  for (const auto cells : {4352, 16384}) shapes.emplace_back(64, cells);
  shapes.emplace_back(5, 32768);
  shapes.emplace_back(33, 131072);
  MultirowOwnerControl(shapes);
}

TEST_F(GgmlExtOpsTest, GemmaLargerMultirowOwnersMatchPackedMmaEagerAndChangedReplay) {
  const std::array shapes{std::pair<std::int64_t, std::int64_t>{129, 512},
                          std::pair<std::int64_t, std::int64_t>{256, 512},
                          std::pair<std::int64_t, std::int64_t>{256, 4352},
                          std::pair<std::int64_t, std::int64_t>{256, 16384},
                          std::pair<std::int64_t, std::int64_t>{129, 131072}};
  MultirowOwnerControl(shapes);
}

TEST_F(GgmlExtOpsTest, GemmaLargestMultirowMaskMatchesPackedMmaEagerAndChangedReplay) {
  const std::array shapes{std::pair<std::int64_t, std::int64_t>{256, 131072}};
  MultirowOwnerControl(shapes);
}

TEST_F(GgmlExtOpsTest, Gemma512QueryTilesMatchPackedMmaEagerAndChangedReplay) {
  const std::array shapes{std::pair<std::int64_t, std::int64_t>{511, 4608},
                          std::pair<std::int64_t, std::int64_t>{512, 4608}};
  MultirowOwnerControl(shapes);
}

TEST_F(GgmlExtOpsTest, Gemma512LargestMaskMatchesPackedMmaEagerAndChangedReplay) {
  const std::array shapes{std::pair<std::int64_t, std::int64_t>{512, 131072}};
  MultirowOwnerControl(shapes);
}

TEST_F(GgmlExtOpsTest, Gemma3PrefillCommonOperandsExposePackedAndSplitMmaGeometry) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "GB10 prefill diagnostic";
  constexpr std::int64_t d = 256, heads = 8, kvh = 4, rows = 128, owners = 2;
  const auto n = [](std::int64_t x) { return static_cast<std::size_t>(x); };
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, launch().device()),
            cudaSuccess);
  const auto submission = execution_->Submission(stream_);
  ASSERT_TRUE(submission);
  const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
  for (const std::int64_t cells : {256, 512}) {
    auto arena = TensorArena::Create(64).value();
    auto* ctx = arena.context();
    auto qdata = Normal(731, n(d * heads * rows * owners), 0.0625F);
    const auto kdata = Halves(Normal(732, n(d * kvh * cells * owners)));
    const auto vdata = Halves(Normal(733, n(d * kvh * cells * owners)));
    auto* raw_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, rows, owners), qdata);
    auto* raw_k = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), kdata);
    auto* raw_v = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), vdata);
    const auto permute = [&](ggml_tensor* raw) {
      auto* t = ggml_permute(ctx, raw, 0, 2, 1, 3);
      TensorArena::Bind(t, reinterpret_cast<std::uintptr_t>(raw->data));
      return t;
    };
    auto* q = permute(raw_q);
    auto* k = permute(raw_k);
    auto* v = permute(raw_v);
    std::vector<ggml_fp16_t> mask_data(n(cells * rows * owners), 0xFC00);
    const auto fresh_mask = [&](std::int64_t past) {
      std::fill(mask_data.begin(), mask_data.end(), 0xFC00);
      for (std::int64_t s = 0; s < owners; ++s)
        for (std::int64_t r = 0; r < rows; ++r)
          std::fill_n(mask_data.begin() + static_cast<std::ptrdiff_t>((s * rows + r) * cells),
                      past + r + 1, ggml_fp16_t{0});
    };
    fresh_mask(0);
    auto* mask = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, rows, 1, owners), mask_data);
    const auto node = [&](ggml_tensor* tq, ggml_tensor* tk, ggml_tensor* tv, ggml_tensor* tm) {
      auto* out = Place(ggml_flash_attn_ext(ctx, tq, tk, tv, tm, 1, 0, 0));
      ggml_prec_set_acc(out, GGML_PREC_F32);
      return out;
    };
    auto* packed = node(q, k, v, mask);
    std::array<ggml_tensor*, 2> split{};
    const auto view = [&](ggml_tensor* t, std::int64_t s) {
      const auto offset = n(s) * t->nb[3];
      auto* part = ggml_view_4d(ctx, t, t->ne[0], t->ne[1], t->ne[2], 1, t->nb[1], t->nb[2],
                                t->nb[3], offset);
      TensorArena::Bind(part, reinterpret_cast<std::uintptr_t>(t->data) + offset);
      return part;
    };
    for (std::int64_t s = 0; s < owners; ++s)
      split[n(s)] = node(view(q, s), view(k, s), view(v, s), view(mask, s));
    const auto full = kg::PlanFlashAttnMmaGqa2(launch(), packed);
    const auto single = kg::PlanFlashAttnMmaGqa2(launch(), split[0]);
    ASSERT_TRUE(full && single);
    const auto shape = kg::detail::FlashAttnMmaShapeGqa2(32, launch().device());
    ASSERT_TRUE(shape);
    EXPECT_EQ(full->columns, 32);
    EXPECT_EQ(single->columns, 32);
    EXPECT_TRUE(full->mask_prepass);
    EXPECT_FALSE(single->mask_prepass);
    const auto scratch = std::max(full->scratch, single->scratch);
    auto paid = LaunchContext::Create(0, *execution_, stream_,
                                      {.base = Allocate(scratch), .size = Bytes(scratch)});
    ASSERT_TRUE(paid);
    const auto run = [&](LaunchContext& launch) -> std::expected<void, KernelFailure> {
      if (auto result = kg::FlashAttnMmaGqa2(launch, packed); !result) return result;
      for (auto* part : split)
        if (auto result = kg::FlashAttnMmaGqa2(launch, part); !result) return result;
      return {};
    };
    ASSERT_TRUE(run(**paid));
    auto eager_packed = Download(packed);
    const auto read_split = [&] {
      std::vector<float> result;
      for (auto* part : split) {
        const auto data = Download(part);
        result.insert(result.end(), data.begin(), data.end());
      }
      return result;
    };
    auto eager_split = read_split();
    auto captured = (*paid)->Capture(run);
    ASSERT_TRUE(captured);
    std::vector<float> prior_packed, prior_split;
    for (int pass = 0; pass < 2; ++pass) {
      if (pass == 1) {
        qdata = Normal(734, qdata.size(), 0.0625F);
        fresh_mask(32);
        ASSERT_EQ(cudaMemcpyAsync(raw_q->data, qdata.data(), ggml_nbytes(raw_q),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(mask->data, mask_data.data(), ggml_nbytes(mask),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_TRUE(run(**paid));
        eager_packed = Download(packed);
        eager_split = read_split();
      }
      ASSERT_TRUE((*paid)->Launch(*captured));
      const auto whole = Download(packed);
      const auto parts = read_split();
      ASSERT_EQ(whole.size(), parts.size());
      EXPECT_EQ(std::memcmp(whole.data(), eager_packed.data(), whole.size() * sizeof(float)), 0);
      EXPECT_EQ(std::memcmp(parts.data(), eager_split.data(), parts.size() * sizeof(float)), 0);
      EXPECT_TRUE(std::ranges::all_of(whole, [](float x) { return std::isfinite(x); }));
      EXPECT_TRUE(std::ranges::all_of(parts, [](float x) { return std::isfinite(x); }));
      std::size_t changed = 0;
      float max_raw_difference = 0;
      for (std::size_t i = 0; i < whole.size(); ++i) {
        changed += std::bit_cast<std::uint32_t>(whole[i]) != std::bit_cast<std::uint32_t>(parts[i]);
        max_raw_difference = std::max(max_raw_difference, std::abs(whole[i] - parts[i]));
      }
      if (pass == 1) {
        EXPECT_NE(whole, prior_packed);
        EXPECT_NE(parts, prior_split);
      }
      std::vector<double> want(whole.size());
      std::vector<double> logits(n(cells));
      for (std::int64_t owner = 0; owner < owners; ++owner)
        for (std::int64_t r = 0; r < rows; ++r)
          for (std::int64_t h = 0; h < heads; ++h) {
            double maximum = -std::numeric_limits<double>::infinity();
            const auto visible = (pass == 0 ? 0 : 32) + r + 1;
            for (std::int64_t cell = 0; cell < visible; ++cell) {
              double dot = 0;
              for (std::int64_t i = 0; i < d; ++i)
                dot += static_cast<double>(qdata[n(((owner * rows + r) * heads + h) * d + i)]) *
                       ggml_fp16_to_fp32(kdata[n(((owner * cells + cell) * kvh + h / 2) * d + i)]);
              logits[n(cell)] = dot;
              maximum = std::max(maximum, dot);
            }
            double sum = 0;
            for (std::int64_t cell = 0; cell < visible; ++cell)
              sum += std::exp(logits[n(cell)] - maximum);
            for (std::int64_t cell = 0; cell < visible; ++cell) {
              const double probability = std::exp(logits[n(cell)] - maximum) / sum;
              for (std::int64_t i = 0; i < d; ++i)
                want[n(((owner * rows + r) * heads + h) * d + i)] +=
                    probability *
                    ggml_fp16_to_fp32(vdata[n(((owner * cells + cell) * kvh + h / 2) * d + i)]);
            }
          }
      ExpectNmse(whole, want, kFlashAttnNmse, "packed C2 common operands");
      ExpectNmse(parts, want, kFlashAttnNmse, "two C1 common operands");
      ASSERT_TRUE((*paid)->Launch(*captured));
      const auto repeated_packed = Download(packed);
      EXPECT_EQ(std::memcmp(whole.data(), repeated_packed.data(), whole.size() * sizeof(float)), 0);
      for (std::size_t s = 0; s < split.size(); ++s) {
        const auto repeated = Download(split[s]);
        EXPECT_EQ(std::memcmp(parts.data() + s * repeated.size(), repeated.data(),
                              repeated.size() * sizeof(float)),
                  0);
      }
      EXPECT_EQ(Download(raw_q), qdata);
      EXPECT_EQ(Download<ggml_fp16_t>(raw_k), kdata);
      EXPECT_EQ(Download<ggml_fp16_t>(raw_v), vdata);
      EXPECT_EQ(Download<ggml_fp16_t>(mask), mask_data);
      std::cout << "GEMMA3_PREFILL_COMMON cells=" << cells << " pass=" << pass
                << " columns=" << full->columns << " sms=" << sms
                << " blocks_per_sm=" << shape->blocks_per_sm << " kv_batch=" << shape->kv_batch
                << " split_tiles=16 packed_tiles=32 split_blocks=" << single->blocks
                << " packed_blocks=" << full->blocks << " split_scan=" << single->mask_prepass
                << " packed_scan=" << full->mask_prepass << " raw_differences=" << changed
                << " max_raw=" << max_raw_difference << " scratch=" << scratch << '\n';
      prior_packed = whole;
      prior_split = parts;
    }
  }
}

// Two owners of unequal length (512 and 1024 source cells, the shorter
// zero-padded with invisible cells) against the funded common stream at
// one head shape: byte-equal to the whole MMA, near the FP64 reference,
// a changed input's replay, and every source left as it was. A nonzero
// softcap applies to both and to the reference.
void GgmlExtOpsTest::UnequalOwnerPaddingControl(std::int64_t heads, std::int64_t d, float q_scale,
                                                float k_scale, std::uint32_t softcap,
                                                const char* label, const char* tag) {
  const std::int64_t gqa = d == 256 ? 2 : 8, kvh = heads / gqa;
  constexpr std::int64_t short_cells = 512, cells = 1024;
  const auto n = [](std::int64_t x) { return static_cast<std::size_t>(x); };
  auto arena = TensorArena::Create(96).value();
  auto* ctx = arena.context();
  auto qdata = Normal(741, n(d * heads * 2), q_scale);
  auto kdata = Halves(Normal(742, n(d * kvh * (short_cells + cells)), k_scale));
  auto vdata = Halves(Normal(743, n(d * kvh * (short_cells + cells)), 0.25F));
  auto* raw_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, 2), qdata);
  auto* q = ggml_permute(ctx, raw_q, 0, 2, 1, 3);
  TensorArena::Bind(q, reinterpret_cast<std::uintptr_t>(raw_q->data));
  std::array<ggml_tensor*, 2> raw_k{}, raw_v{}, masks{};
  for (std::size_t owner = 0; owner < 2; ++owner) {
    const auto count = owner == 0 ? short_cells : cells;
    const auto begin = owner == 0 ? 0 : n(d * kvh * short_cells);
    const auto slice = [&](const auto& data) {
      return std::vector<ggml_fp16_t>(
          data.begin() + static_cast<std::ptrdiff_t>(begin),
          data.begin() + static_cast<std::ptrdiff_t>(begin + n(d * kvh * count)));
    };
    raw_k[owner] = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, count, 1), slice(kdata));
    raw_v[owner] = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, count, 1), slice(vdata));
    masks[owner] = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, count, 32, 1, 1));
  }
  const auto filled = [&](std::array<std::int64_t, 4> dims, float value) {
    auto* out = ggml_fill(ctx, ggml_new_tensor(ctx, GGML_TYPE_F16, 4, dims.data()), value);
    out->src[0] = nullptr;  // shape-only template; fill reads no source
    return Place(out);
  };
  auto* zeros = filled({d, kvh, cells - short_cells, 1}, 0);
  auto* invisible = filled({cells - short_cells, 32, 1, 1}, -INFINITY);
  auto* padded_k = Place(ggml_concat(ctx, raw_k[0], zeros, 2));
  auto* padded_v = Place(ggml_concat(ctx, raw_v[0], zeros, 2));
  auto* padded_mask = Place(ggml_concat(ctx, masks[0], invisible, 0));
  auto* owner_mask = Place(ggml_concat(ctx, padded_mask, masks[1], 3));
  kg::FlashAttnOwners in;
  in.q = q;
  in.mask = owner_mask;
  in.output = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, 2));
  in.owner_count = in.logical_cohort = 2;
  in.logit_softcap = static_cast<float>(softcap);
  for (std::size_t owner = 0; owner < 2; ++owner) {
    auto* key = owner == 0 ? padded_k : raw_k[1];
    auto* value = owner == 0 ? padded_v : raw_v[1];
    in.k[owner] = ggml_permute(ctx, key, 0, 2, 1, 3);
    in.v[owner] = ggml_permute(ctx, value, 0, 2, 1, 3);
    TensorArena::Bind(const_cast<ggml_tensor*>(in.k[owner]),
                      reinterpret_cast<std::uintptr_t>(key->data));
    TensorArena::Bind(const_cast<ggml_tensor*>(in.v[owner]),
                      reinterpret_cast<std::uintptr_t>(value->data));
  }
  auto* physical_k = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 2));
  auto* physical_v = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 2));
  auto* physical_mask = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, 2));
  auto* k = ggml_permute(ctx, physical_k, 0, 2, 1, 3);
  auto* v = ggml_permute(ctx, physical_v, 0, 2, 1, 3);
  TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(physical_k->data));
  TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(physical_v->data));
  auto* whole =
      Place(ggml_flash_attn_ext(ctx, q, k, v, physical_mask, 1, 0, static_cast<float>(softcap)));
  ggml_prec_set_acc(whole, GGML_PREC_F32);
  auto plan = (d == 256 ? kg::PlanFlashAttnMmaGqa2(launch(), whole)
                        : kg::PlanFlashAttnMma(launch(), whole));
  auto owners = kg::PlanFlashAttnOwners(launch(), in);
  ASSERT_TRUE(plan);
  ASSERT_TRUE(owners);
  EXPECT_EQ(plan->columns, d == 256 ? 4 : 1);
  EXPECT_EQ(owners->original.columns, plan->columns);
  const bool d512_splitk = d == 512 && kg::SupportsOwnerD512Gqa8SplitK(in);
  if (d512_splitk) {
    EXPECT_GT(owners->cohort_blocks, 0);
  } else {
    EXPECT_EQ(owners->original.mask_prepass, plan->mask_prepass);
    EXPECT_GT(owners->cohort_blocks, 0);
    EXPECT_EQ(owners->cohort_blocks % 2, 0);
  }
  EXPECT_TRUE(plan->mask_prepass);
  if (softcap != 0) {
    const auto shape = kg::detail::FlashAttnMmaShapeGqa2(4, launch().device(), true);
    ASSERT_TRUE(shape);
    EXPECT_EQ(owners->original_blocks_per_sm, shape->blocks_per_sm);
    EXPECT_GT(owners->owner_blocks_per_sm, 0);
  }
  const auto scratch = std::max(plan->scratch, owners->original.scratch);
  auto paid = LaunchContext::Create(launch().device(), *execution_, stream_,
                                    {.base = Allocate(scratch), .size = Bytes(scratch)});
  ASSERT_TRUE(paid);
  const auto submission = execution_->Submission(stream_);
  ASSERT_TRUE(submission);
  const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
  const auto run = [&](LaunchContext& context) -> std::expected<void, KernelFailure> {
    for (auto* fill : {zeros, invisible})
      if (auto x = kg::Fill(context, fill); !x) return x;
    for (auto* concat : {padded_k, padded_v, padded_mask, owner_mask})
      if (auto x = kg::Concat(context, concat); !x) return x;
    if (auto x =
            (d == 256 ? kg::FlashAttnMmaGqa2(context, whole) : kg::FlashAttnMma(context, whole));
        !x)
      return x;
    return kg::FlashAttnOwnerRoots(context, in);
  };
  std::vector<float> prior;
  std::optional<kg::CapturedGraph> graph;
  for (std::size_t pass = 0; pass < 3; ++pass) {
    if (pass != 0) {
      const auto begin = pass == 1 ? 0U : n(d * kvh * short_cells);
      const auto end = pass == 1 ? n(d * kvh * short_cells) : kdata.size();
      for (std::size_t i = begin; i < end; ++i) {
        kdata[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(kdata[i]) * 0.75F);
        vdata[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(vdata[i]) + 0.125F);
      }
    }
    std::vector<ggml_fp16_t> pk(n(d * kvh * cells * 2), 0), pv(pk.size(), 0);
    std::vector<ggml_fp16_t> mask(n(cells * 32 * 2), ggml_fp32_to_fp16(-INFINITY));
    for (std::size_t owner = 0; owner < 2; ++owner) {
      const auto count = owner == 0 ? short_cells : cells;
      const auto begin = owner == 0 ? 0U : n(d * kvh * short_cells);
      const auto length = n(d * kvh * count);
      const auto prefix = [&](const auto& data) { return std::span(data).subspan(begin, length); };
      const auto copy = [&](ggml_tensor* tensor, auto data) {
        return cudaMemcpyAsync(tensor->data, data.data(), data.size_bytes(), cudaMemcpyHostToDevice,
                               stream);
      };
      ASSERT_EQ(copy(raw_k[owner], prefix(kdata)), cudaSuccess);
      ASSERT_EQ(copy(raw_v[owner], prefix(vdata)), cudaSuccess);
      std::ranges::copy(prefix(kdata),
                        pk.begin() + static_cast<std::ptrdiff_t>(owner * n(d * kvh * cells)));
      std::ranges::copy(prefix(vdata),
                        pv.begin() + static_cast<std::ptrdiff_t>(owner * n(d * kvh * cells)));
      const auto visible = (owner == 0 ? 260 : 772) - static_cast<int>(pass);
      std::fill_n(mask.begin() + static_cast<std::ptrdiff_t>(owner * n(cells * 32)), visible, 0);
      std::vector<ggml_fp16_t> own_mask(n(count * 32), ggml_fp32_to_fp16(-INFINITY));
      std::fill_n(own_mask.begin(), visible, 0);
      ASSERT_EQ(copy(masks[owner], std::span(own_mask)), cudaSuccess);
    }
    ASSERT_EQ(cudaMemcpyAsync(physical_k->data, pk.data(), ggml_nbytes(physical_k),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(physical_v->data, pv.data(), ggml_nbytes(physical_v),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(physical_mask->data, mask.data(), ggml_nbytes(physical_mask),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_TRUE(run(**paid));
    const auto eager = Download(in.output);
    const auto expected = Download(whole);
    ExpectNmse(eager, std::vector<double>(expected.begin(), expected.end()), 1e-6, label);
    ASSERT_TRUE(std::ranges::all_of(eager, [](float x) { return std::isfinite(x); }));
    std::vector<double> want(n(d * heads * 2));
    for (std::int64_t owner = 0; owner < 2; ++owner)
      for (std::int64_t head = 0; head < heads; ++head) {
        const auto visible = (owner == 0 ? 260 : 772) - static_cast<int>(pass);
        std::vector<double> scores(n(visible));
        double largest = -std::numeric_limits<double>::infinity();
        for (std::int64_t cell = 0; cell < visible; ++cell) {
          double dot = 0;
          for (std::int64_t i = 0; i < d; ++i)
            dot += static_cast<double>(qdata[n((owner * heads + head) * d + i)]) *
                   ggml_fp16_to_fp32(pk[n(((owner * cells + cell) * kvh + head / gqa) * d + i)]);
          scores[n(cell)] = softcap != 0 ? softcap * std::tanh(dot / softcap) : dot;
          largest = std::max(largest, scores[n(cell)]);
        }
        double sum = 0;
        for (double score : scores) sum += std::exp(score - largest);
        for (std::int64_t cell = 0; cell < visible; ++cell)
          for (std::int64_t i = 0; i < d; ++i)
            want[n((owner * heads + head) * d + i)] +=
                std::exp(scores[n(cell)] - largest) / sum *
                ggml_fp16_to_fp32(pv[n(((owner * cells + cell) * kvh + head / gqa) * d + i)]);
      }
    ExpectNmse(eager, want, kFlashAttnNmse, label);
    if (pass != 0) EXPECT_NE(eager, prior);
    if (!graph) {
      auto captured = (*paid)->Capture(run);
      ASSERT_TRUE(captured);
      graph.emplace(std::move(*captured));
    }
    for (int replay = 0; replay < 2; ++replay) {
      ASSERT_EQ(cudaMemsetAsync(zeros->data, 0xFF, ggml_nbytes(zeros), stream), cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(invisible->data, 0, ggml_nbytes(invisible), stream), cudaSuccess);
      ASSERT_TRUE((*paid)->Launch(*graph));
      const auto actual = Download(in.output);
      EXPECT_EQ(std::memcmp(actual.data(), eager.data(), actual.size() * sizeof(float)), 0);
      EXPECT_EQ(Download<ggml_fp16_t>(zeros),
                std::vector<ggml_fp16_t>(n(d * kvh * (cells - short_cells)), 0));
      EXPECT_EQ(Download<ggml_fp16_t>(owner_mask), mask);
      EXPECT_EQ(Download<ggml_fp16_t>(padded_k),
                std::vector<ggml_fp16_t>(
                    pk.begin(), pk.begin() + static_cast<std::ptrdiff_t>(n(d * kvh * cells))));
    }
    EXPECT_EQ(raw_k[0]->ne[2], short_cells);
    EXPECT_EQ(raw_k[1]->ne[2], cells);
    EXPECT_EQ(Download(raw_q), qdata);
    for (std::size_t owner = 0; owner < 2; ++owner) {
      const auto count = owner == 0 ? short_cells : cells;
      const auto begin = owner == 0 ? 0U : n(d * kvh * short_cells);
      for (const auto& source : {std::pair{raw_k[owner], &kdata}, std::pair{raw_v[owner], &vdata}})
        EXPECT_EQ(
            Download<ggml_fp16_t>(source.first),
            std::vector<ggml_fp16_t>(
                source.second->begin() + static_cast<std::ptrdiff_t>(begin),
                source.second->begin() + static_cast<std::ptrdiff_t>(begin + n(d * kvh * count))));
      std::vector<ggml_fp16_t> original_mask(n(count * 32), ggml_fp32_to_fp16(-INFINITY));
      std::fill_n(original_mask.begin(), (owner == 0 ? 260 : 772) - static_cast<int>(pass), 0);
      EXPECT_EQ(Download<ggml_fp16_t>(masks[owner]), original_mask);
    }
    std::cout << tag << "_UNEQUAL_PADDING heads=" << heads << " d=" << d << " pass=" << pass
              << " source_cells=512/1024 common_cells=1024"
              << " columns=" << plan->columns << " blocks=" << plan->blocks
              << " scan=" << plan->mask_prepass << " scratch=" << scratch << '\n';
    prior = eager;
  }
}

TEST_F(GgmlExtOpsTest, Gemma3UnequalOwnerPaddingMatchesTheFundedCommonStream) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "GB10 two-owner control";
  UnequalOwnerPaddingControl(8, 256, 0.0625F, 0.25F, 0, "unequal padded owner FP64", "GEMMA3");
}

TEST_F(GgmlExtOpsTest, Gemma4UnequalOwnerPaddingMatchesBothHeadDimensions) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "GB10 two-owner control";
  for (const std::int64_t heads : {16, 32})
    for (const std::int64_t d : {256, 512})
      UnequalOwnerPaddingControl(heads, d, 0.0625F, 0.25F, 0, "unequal padded owner FP64",
                                 "GEMMA4");
}

TEST_F(GgmlExtOpsTest, Gemma4BoundedOwnerRootsMatchBothHeadDimensionsAndThePaddedOracle) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "GB10 two-owner control";
  std::array<int, 2> empty_fixups_by_specialization{};
  for (const std::int64_t heads : {16, 32})
    for (const std::int64_t d : {256, 512}) {
      const std::int64_t gqa = d == 256 ? 2 : 8, kvh = heads / gqa;
      for (const auto widths : {std::array<std::int64_t, 2>{512, 1024}, {256, 1536}})
        for (const std::size_t short_owner : {0U, 1U}) {
          const auto short_cells = widths[0], cells = widths[1];
          const auto actual_cells = [&](std::size_t owner) {
            return owner == short_owner ? short_cells : cells;
          };
          const auto visible_cells = [&](std::size_t owner) {
            return owner == short_owner ? (short_cells == 512 ? 260 : 196)
                                        : static_cast<int>(cells) - 252;
          };
          const auto n = [](std::int64_t x) { return static_cast<std::size_t>(x); };
          auto arena = TensorArena::Create(128).value();
          auto* ctx = arena.context();
          auto qdata = Normal(741, n(d * heads * 2), 0.75F);
          auto kdata = Halves(Normal(742, n(d * kvh * (short_cells + cells)), 1.5F));
          auto vdata = Halves(Normal(743, n(d * kvh * (short_cells + cells)), 0.25F));
          auto* raw_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, 2), qdata);
          auto* q = ggml_permute(ctx, raw_q, 0, 2, 1, 3);
          TensorArena::Bind(q, reinterpret_cast<std::uintptr_t>(raw_q->data));
          std::array<ggml_tensor*, 2> raw_k{}, raw_v{}, parents_k{}, parents_v{};
          const auto begin_offset = [&](std::size_t owner) {
            return owner == 0 ? 0U : n(d * kvh * actual_cells(0));
          };
          for (std::size_t owner = 0; owner < 2; ++owner) {
            const auto count = actual_cells(owner);
            const auto begin = begin_offset(owner);
            const auto slice = [&](const auto& data) {
              return std::vector<ggml_fp16_t>(
                  data.begin() + static_cast<std::ptrdiff_t>(begin),
                  data.begin() + static_cast<std::ptrdiff_t>(begin + n(d * kvh * count)));
            };
            for (const bool value : {false, true}) {
              std::vector<ggml_fp16_t> guarded(n(d * kvh * (count + 256)), ggml_fp32_to_fp16(NAN));
              const auto source = slice(value ? vdata : kdata);
              std::ranges::copy(source, guarded.begin());
              auto* parent =
                  Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, count + 256, 1), guarded);
              auto* view = ggml_view_4d(ctx, parent, d, kvh, count, 1, n(d * 2), n(d * kvh * 2),
                                        n(d * kvh * count * 2), 0);
              TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(parent->data));
              (value ? parents_v[owner] : parents_k[owner]) = parent;
              (value ? raw_v[owner] : raw_k[owner]) = view;
            }
          }
          auto* owner_mask = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, 2));
          kg::FlashAttnOwners in;
          in.q = q;
          in.mask = owner_mask;
          in.output = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, 2));
          in.owner_count = in.logical_cohort = 2;
          in.logit_softcap = 0;
          in.bounded_roots = true;
          for (std::size_t owner = 0; owner < 2; ++owner) {
            auto* key = raw_k[owner];
            auto* value = raw_v[owner];
            in.k[owner] = ggml_permute(ctx, key, 0, 2, 1, 3);
            in.v[owner] = ggml_permute(ctx, value, 0, 2, 1, 3);
            TensorArena::Bind(const_cast<ggml_tensor*>(in.k[owner]),
                              reinterpret_cast<std::uintptr_t>(key->data));
            TensorArena::Bind(const_cast<ggml_tensor*>(in.v[owner]),
                              reinterpret_cast<std::uintptr_t>(value->data));
          }
          ASSERT_TRUE(kg::CheckFlashAttnOwners(in));
          auto invalid = in;
          invalid.logical_cohort = 4;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          invalid = in;
          invalid.owner_offset = 1;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          invalid = in;
          invalid.logit_softcap = 50;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          invalid = in;
          invalid.bounded_roots = false;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          invalid = in;
          invalid.k[1] = in.k[0];
          invalid.v[1] = in.v[0];
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          for (const std::int64_t bad : {255, 513, 16640}) {
            auto descriptor = *in.k[short_owner];
            descriptor.ne[1] = bad;
            invalid = in;
            invalid.k[short_owner] = &descriptor;
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          auto narrow_mask = *in.mask;
          narrow_mask.ne[0] = short_cells;
          invalid = in;
          invalid.mask = &narrow_mask;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          auto* physical_k = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 2));
          auto* physical_v = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 2));
          auto* physical_mask = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, 2));
          auto* k = ggml_permute(ctx, physical_k, 0, 2, 1, 3);
          auto* v = ggml_permute(ctx, physical_v, 0, 2, 1, 3);
          TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(physical_k->data));
          TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(physical_v->data));
          auto* whole = Place(ggml_flash_attn_ext(ctx, q, k, v, physical_mask, 1, 0, 0));
          ggml_prec_set_acc(whole, GGML_PREC_F32);
          auto plan = d == 256 ? kg::PlanFlashAttnMmaGqa2(launch(), whole)
                               : kg::PlanFlashAttnMma(launch(), whole);
          auto owners = kg::PlanFlashAttnOwners(launch(), in);
          ASSERT_TRUE(plan);
          ASSERT_TRUE(owners);
          EXPECT_EQ(plan->columns, d == 256 ? 4 : 1);
          EXPECT_EQ(owners->original.columns, plan->columns);
          const bool d512_splitk = d == 512 && kg::SupportsOwnerD512Gqa8SplitK(in);
          EXPECT_TRUE(plan->mask_prepass);
          const auto shape = d == 256
                                 ? kg::detail::FlashAttnMmaShapeGqa2(4, launch().device(), false)
                                 : kg::detail::FlashAttnMmaShape512(1, false, launch().device());
          ASSERT_TRUE(shape);
          if (d512_splitk) {
            EXPECT_GT(owners->cohort_blocks, 0);
          } else {
            EXPECT_GT(owners->cohort_blocks, 0);
            EXPECT_EQ(owners->cohort_blocks % 2, 0);
            EXPECT_EQ(owners->original.mask_prepass, plan->mask_prepass);
            EXPECT_EQ(owners->original_blocks_per_sm, shape->blocks_per_sm);
            EXPECT_GT(owners->owner_blocks_per_sm, 0);
          }
          EXPECT_EQ(256 % shape->kv_batch, 0);
          int empty_completion = 0, empty_fixup = 0;
          const int iter = static_cast<int>(cells) / shape->kv_batch;
          const int logical_tiles = static_cast<int>(kvh * 2);
          for (int block = 0; block < plan->blocks; ++block) {
            int first = block * iter * logical_tiles / plan->blocks;
            const int stop = (block + 1) * iter * logical_tiles / plan->blocks;
            int begin = first % iter;
            int end = std::min(iter, begin + stop - first);
            while (first < stop && end == iter) {
              const auto owner = static_cast<std::size_t>(first / (iter * kvh));
              empty_completion += begin >= actual_cells(owner) / shape->kv_batch;
              first += iter;
              first -= first % iter;
              begin = 0;
              end = std::min(iter, stop - first);
            }
            if (first < stop) {
              const auto owner = static_cast<std::size_t>(first / (iter * kvh));
              empty_fixup += begin >= actual_cells(owner) / shape->kv_batch;
            }
          }
          EXPECT_GT(empty_completion, 0);
          empty_fixups_by_specialization[d == 256 ? 0U : 1U] += empty_fixup;
          const auto scratch = std::max(plan->scratch, owners->original.scratch);
          const auto workspace = Allocate(scratch);
          auto paid = LaunchContext::Create(launch().device(), *execution_, stream_,
                                            {.base = workspace, .size = Bytes(scratch)});
          ASSERT_TRUE(paid);
          auto short_paid = LaunchContext::Create(
              launch().device(), *execution_, stream_,
              {.base = workspace, .size = Bytes(owners->original.scratch - 1)});
          ASSERT_TRUE(short_paid);
          EXPECT_FALSE(kg::FlashAttnOwnerRoots(**short_paid, in));
          const auto submission = execution_->Submission(stream_);
          ASSERT_TRUE(submission);
          const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
          const auto run = [&](LaunchContext& context) -> std::expected<void, KernelFailure> {
            if (auto x = d == 256 ? kg::FlashAttnMmaGqa2(context, whole)
                                  : kg::FlashAttnMma(context, whole);
                !x)
              return x;
            if (cudaMemsetAsync(reinterpret_cast<void*>(workspace), 0xA5, scratch, stream) !=
                    cudaSuccess ||
                cudaMemsetAsync(in.output->data, 0xFF, ggml_nbytes(in.output), stream) !=
                    cudaSuccess)
              return std::unexpected(
                  KernelFailure{.error = kg::KernelError::kUnknown, .detail = "poison refused"});
            return kg::FlashAttnOwnerRoots(context, in);
          };
          std::vector<float> prior;
          std::optional<kg::CapturedGraph> graph;
          for (std::size_t pass = 0; pass < 3; ++pass) {
            if (pass != 0) {
              const auto begin = pass == 1 ? 0U : begin_offset(1);
              const auto end = pass == 1 ? n(d * kvh * actual_cells(0)) : kdata.size();
              for (std::size_t i = begin; i < end; ++i) {
                kdata[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(kdata[i]) * 0.75F);
                vdata[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(vdata[i]) + 0.125F);
              }
            }
            std::vector<ggml_fp16_t> pk(n(d * kvh * cells * 2), 0), pv(pk.size(), 0);
            std::vector<ggml_fp16_t> mask(n(cells * 32 * 2), ggml_fp32_to_fp16(-INFINITY));
            for (std::size_t owner = 0; owner < 2; ++owner) {
              const auto count = actual_cells(owner);
              const auto begin = begin_offset(owner);
              const auto length = n(d * kvh * count);
              const auto prefix = [&](const auto& data) {
                return std::span(data).subspan(begin, length);
              };
              const auto copy = [&](ggml_tensor* tensor, auto data) {
                return cudaMemcpyAsync(tensor->data, data.data(), data.size_bytes(),
                                       cudaMemcpyHostToDevice, stream);
              };
              ASSERT_EQ(copy(raw_k[owner], prefix(kdata)), cudaSuccess);
              ASSERT_EQ(copy(raw_v[owner], prefix(vdata)), cudaSuccess);
              std::ranges::copy(prefix(kdata), pk.begin() + static_cast<std::ptrdiff_t>(
                                                                owner * n(d * kvh * cells)));
              std::ranges::copy(prefix(vdata), pv.begin() + static_cast<std::ptrdiff_t>(
                                                                owner * n(d * kvh * cells)));
              const auto visible = visible_cells(owner) - static_cast<int>(pass);
              std::fill_n(mask.begin() + static_cast<std::ptrdiff_t>(owner * n(cells * 32)),
                          visible, 0);
            }
            ASSERT_EQ(cudaMemcpyAsync(physical_k->data, pk.data(), ggml_nbytes(physical_k),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(physical_v->data, pv.data(), ggml_nbytes(physical_v),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(physical_mask->data, mask.data(), ggml_nbytes(physical_mask),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            auto poisoned_mask = mask;
            // Force the scan to admit the entire logical stream even though the short
            // owner has no physical cells there. All padded query rows are poisoned too.
            for (std::int64_t row = 0; row < 32; ++row)
              std::fill(poisoned_mask.begin() +
                            static_cast<std::ptrdiff_t>((short_owner * 32 + n(row)) * n(cells) +
                                                        n(short_cells)),
                        poisoned_mask.begin() +
                            static_cast<std::ptrdiff_t>((short_owner * 32 + n(row) + 1) * n(cells)),
                        ggml_fp32_to_fp16(0.0F));
            ASSERT_EQ(cudaMemcpyAsync(owner_mask->data, poisoned_mask.data(),
                                      ggml_nbytes(owner_mask), cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            ASSERT_TRUE(run(**paid));
            const auto eager = Download(in.output);
            const auto expected = Download(whole);
            ExpectNmse(eager, std::vector<double>(expected.begin(), expected.end()), kFlashAttnNmse,
                       "bounded owner roots");
            ASSERT_TRUE(std::ranges::all_of(eager, [](float x) { return std::isfinite(x); }));
            std::vector<double> want(n(d * heads * 2));
            for (std::int64_t owner = 0; owner < 2; ++owner)
              for (std::int64_t head = 0; head < heads; ++head) {
                const auto visible = visible_cells(n(owner)) - static_cast<int>(pass);
                std::vector<double> scores(n(visible));
                double largest = -std::numeric_limits<double>::infinity();
                for (std::int64_t cell = 0; cell < visible; ++cell) {
                  double dot = 0;
                  for (std::int64_t i = 0; i < d; ++i)
                    dot += static_cast<double>(qdata[n((owner * heads + head) * d + i)]) *
                           ggml_fp16_to_fp32(
                               pk[n(((owner * cells + cell) * kvh + head / gqa) * d + i)]);
                  scores[n(cell)] = dot;
                  largest = std::max(largest, scores[n(cell)]);
                }
                double sum = 0;
                for (double score : scores) sum += std::exp(score - largest);
                for (std::int64_t cell = 0; cell < visible; ++cell)
                  for (std::int64_t i = 0; i < d; ++i)
                    want[n((owner * heads + head) * d + i)] +=
                        std::exp(scores[n(cell)] - largest) / sum *
                        ggml_fp16_to_fp32(
                            pv[n(((owner * cells + cell) * kvh + head / gqa) * d + i)]);
              }
            ExpectNmse(eager, want, kFlashAttnNmse, "Gemma4 bounded actual owner FP64");
            if (pass != 0) EXPECT_NE(eager, prior);
            if (!graph) {
              auto captured = (*paid)->Capture(run);
              ASSERT_TRUE(captured);
              graph.emplace(std::move(*captured));
            }
            for (int replay = 0; replay < 2; ++replay) {
              ASSERT_TRUE((*paid)->Launch(*graph));
              const auto actual = Download(in.output);
              EXPECT_EQ(std::memcmp(actual.data(), eager.data(), actual.size() * sizeof(float)), 0);
              EXPECT_EQ(Download<ggml_fp16_t>(owner_mask), poisoned_mask);
            }
            EXPECT_EQ(raw_k[0]->ne[2], actual_cells(0));
            EXPECT_EQ(raw_k[1]->ne[2], actual_cells(1));
            EXPECT_EQ(Download(raw_q), qdata);
            for (std::size_t owner = 0; owner < 2; ++owner) {
              const auto count = actual_cells(owner);
              const auto begin = begin_offset(owner);
              for (const auto& source :
                   {std::pair{raw_k[owner], &kdata}, std::pair{raw_v[owner], &vdata}})
                EXPECT_EQ(Download<ggml_fp16_t>(source.first),
                          std::vector<ggml_fp16_t>(
                              source.second->begin() + static_cast<std::ptrdiff_t>(begin),
                              source.second->begin() +
                                  static_cast<std::ptrdiff_t>(begin + n(d * kvh * count))));
              for (auto* parent : {parents_k[owner], parents_v[owner]}) {
                const auto retained = Download<ggml_fp16_t>(parent);
                EXPECT_TRUE(
                    std::ranges::all_of(std::span(retained).subspan(n(d * kvh * count)),
                                        [](ggml_fp16_t x) { return x == ggml_fp32_to_fp16(NAN); }));
              }
            }
            std::cout << "GEMMA4_BOUNDED_ROOTS heads=" << heads << " d=" << d << " pass=" << pass
                      << " actual0=" << actual_cells(0) << " actual1=" << actual_cells(1)
                      << " common_cells=" << cells << " empty_completion=" << empty_completion
                      << " empty_fixup=" << empty_fixup
                      << " bounded_occupancy=" << owners->owner_blocks_per_sm
                      << " columns=" << plan->columns << " blocks=" << plan->blocks
                      << " scan=" << plan->mask_prepass << " scratch=" << scratch << '\n';
            prior = eager;
          }
        }
    }
  // Heads are runtime inputs to the same D256/D512 specializations. Some
  // original grids have no absent final partial tile; require both banks across
  // the actual unchanged partitions rather than inventing a different grid.
  EXPECT_GT(empty_fixups_by_specialization[0], 0);
  EXPECT_GT(empty_fixups_by_specialization[1], 0);
}

void GgmlExtOpsTest::SmallOwnerControl(std::uint32_t cap, std::uint32_t small_owners) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "Owner implementation is GB10 only";
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, launch().device()),
            cudaSuccess);
  ASSERT_GT(sms, 0);
  for (const std::int64_t heads : {8, 16, 32})
    for (const std::int64_t owners : {2, 3, 4})
      for (const std::int64_t d : {256, 512})
        for (const std::int64_t cells : {256, 512, 1024, 4352}) {
          if (small_owners ? (heads != 8 || owners != small_owners || d != 256 ||
                              (cells != 256 && cells != 1024))
                           : owners == 4)
            continue;
          if (cap != 0 && (heads != 8 || owners != 2 || d != 256)) continue;
          if (heads == 8 ? (d != 256 || (!small_owners && owners != 2)) : cells != 1024) continue;
          SCOPED_TRACE(std::to_string(heads) + "/" + std::to_string(d) + "/" +
                       std::to_string(cells));

          const auto kvh = heads / (d == 256 ? 2 : 8);
          const auto n = [](std::int64_t value) { return static_cast<std::size_t>(value); };
          auto arena = TensorArena::Create(128).value();
          auto* ctx = arena.context();
          auto qdata = Normal(12101, n(d * heads * owners), cap == 0 ? 0.25F : 8.0F);
          auto* packed_q =
              Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, owners), qdata);
          auto* q = ggml_permute(ctx, packed_q, 0, 2, 1, 3);
          TensorArena::Bind(q, reinterpret_cast<std::uintptr_t>(packed_q->data));
          const auto kdata =
              Halves(Normal(12102, n(d * kvh * cells * owners), cap == 0 ? 0.25F : 4.0F));
          const auto vdata = Halves(Normal(12103, n(d * kvh * cells * owners), 0.25F));
          auto* packed_k =
              Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), kdata);
          auto* packed_v =
              Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), vdata);
          auto* k = ggml_permute(ctx, packed_k, 0, 2, 1, 3);
          auto* v = ggml_permute(ctx, packed_v, 0, 2, 1, 3);
          TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(packed_k->data));
          TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(packed_v->data));
          std::vector<float> masks(n(cells * 32 * owners), -std::numeric_limits<float>::infinity());
          for (std::int64_t owner = 0; owner < owners; ++owner)
            for (std::int64_t cell = 0; cell < cells - 37 - owner * 3; ++cell)
              masks[n(owner * cells * 32 + cell)] = 0;
          auto* mask =
              Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, owners), Halves(masks));
          auto* whole =
              Place(ggml_flash_attn_ext(ctx, q, k, v, mask, 1, 0, static_cast<float>(cap)));
          ggml_prec_set_acc(whole, GGML_PREC_F32);
          const auto full_plan = d == 256 ? kg::PlanFlashAttnMmaGqa2(launch(), whole)
                                          : kg::PlanFlashAttnMma(launch(), whole);
          ASSERT_TRUE(full_plan) << llmp::test_support::Failed(full_plan)->detail;

          EXPECT_EQ(full_plan->columns, d == 256 ? 4 : 1);
          EXPECT_EQ(full_plan->group, d == 256 ? 2 : 8);
          EXPECT_FALSE(full_plan->sparse);
          EXPECT_TRUE(full_plan->mask_prepass);
          const auto run_whole = [&](LaunchContext& l) {
            return d == 256 ? kg::FlashAttnMmaGqa2(l, whole) : kg::FlashAttnMma(l, whole);
          };
          std::array<kg::FlashAttnOwners, 1> quads;
          std::array<kg::FlashAttnOwnersPlan, 1> plans;
          auto scratch = full_plan->scratch;
          for (std::size_t quad = 0; quad < quads.size(); ++quad) {
            const auto first = quad * 4;
            const auto view = [&](ggml_tensor* tensor, std::array<std::int64_t, 4> ne) {
              const auto offset = first * tensor->nb[3];
              auto* slice = ggml_view_4d(ctx, tensor, ne[0], ne[1], ne[2], ne[3], tensor->nb[1],
                                         tensor->nb[2], tensor->nb[3], offset);
              TensorArena::Bind(slice, reinterpret_cast<std::uintptr_t>(tensor->data) + offset);
              return slice;
            };
            auto& in = quads[quad];
            in.q = view(q, {d, 1, heads, owners});
            in.mask = view(mask, {cells, 32, 1, owners});
            in.output = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, owners));
            in.logit_softcap = static_cast<float>(cap);
            in.logical_cohort = static_cast<std::uint32_t>(owners);
            in.owner_count = static_cast<std::uint32_t>(owners);
            for (std::size_t owner = 0; owner < n(owners); ++owner) {
              const auto part = n(d * kvh * cells);
              const auto begin = static_cast<std::ptrdiff_t>((first + owner) * part);
              const auto end = begin + static_cast<std::ptrdiff_t>(part);
              // Separate allocations authenticate actual roots; their bytes match
              // the corresponding planes of the contiguous physical-stream control.
              auto* raw_k =
                  Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                        std::vector<ggml_fp16_t>(kdata.begin() + begin, kdata.begin() + end));
              auto* raw_v =
                  Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                        std::vector<ggml_fp16_t>(vdata.begin() + begin, vdata.begin() + end));
              in.k[owner] = ggml_permute(ctx, raw_k, 0, 2, 1, 3);
              in.v[owner] = ggml_permute(ctx, raw_v, 0, 2, 1, 3);
              TensorArena::Bind(const_cast<ggml_tensor*>(in.k[owner]),
                                reinterpret_cast<std::uintptr_t>(raw_k->data));
              TensorArena::Bind(const_cast<ggml_tensor*>(in.v[owner]),
                                reinterpret_cast<std::uintptr_t>(raw_v->data));
            }
            const auto plan = kg::PlanFlashAttnOwners(launch(), in);
            ASSERT_TRUE(plan) << llmp::test_support::Failed(plan)->detail;
            EXPECT_EQ(plan->effective_cohort, static_cast<std::uint32_t>(owners));
            EXPECT_EQ(plan->original.head, full_plan->head);
            EXPECT_EQ(plan->original.columns, full_plan->columns);
            EXPECT_EQ(plan->original.group, full_plan->group);
            EXPECT_FALSE(plan->original.sparse);
            const bool d512_splitk = d == 512 && kg::SupportsOwnerD512Gqa8SplitK(in);
            if (d512_splitk) {
              EXPECT_GT(plan->cohort_blocks, 0);
              EXPECT_EQ(plan->original.blocks, plan->cohort_blocks);
            } else {
              EXPECT_EQ(plan->original.mask_prepass, full_plan->mask_prepass);
              EXPECT_GT(plan->original_blocks_per_sm, 0);
              if (d == 256) {
                auto actual_shape =
                    kg::detail::FlashAttnMmaShapeGqa2(4, launch().device(), cap != 0);
                ASSERT_TRUE(actual_shape);
                EXPECT_EQ(plan->original_blocks_per_sm, actual_shape->blocks_per_sm);
              }
              EXPECT_GT(plan->owner_blocks_per_sm, 0);
              EXPECT_GT(plan->cohort_blocks, 0);
              EXPECT_EQ(plan->original.blocks, plan->cohort_blocks);
              EXPECT_EQ(plan->cohort_blocks % static_cast<int>(owners), 0);
            }
            std::cout << "OWNER_SMALL_PLAN cap=" << cap << " owners=" << owners
                      << " heads=" << heads << " D=" << d << " cells=" << cells << " sms=" << sms
                      << " original_blocks_per_sm=" << plan->original_blocks_per_sm
                      << " owner_blocks_per_sm=" << plan->owner_blocks_per_sm
                      << " full_blocks=" << full_plan->blocks
                      << " quad_blocks=" << plan->original.blocks
                      << " effective_cohort=" << plan->effective_cohort
                      << " scratch=" << plan->original.scratch << '\n';
            auto invalid = in;
            if (owners < 4) {
              invalid.k[n(owners)] = in.k[0];
              EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
            }
            invalid = in;
            invalid.v[n(owners) - 1] = nullptr;
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
            invalid = in;
            invalid.logical_cohort = owners == 2 ? 3U : 2U;
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
            for (const auto bad : {0U, 1U, 5U}) {
              invalid = in;
              invalid.owner_count = bad;
              EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
            }
            if (cap != 0 || small_owners != 0) {
              for (const auto bad : {1U, 25U, 51U, UINT32_MAX}) {
                invalid = in;
                invalid.logit_softcap = static_cast<float>(bad);
                EXPECT_FALSE(kg::PlanFlashAttnOwners(launch(), invalid));
              }
              std::array<ggml_tensor*, 4> roots_k{}, roots_v{};
              for (std::size_t owner = 0; owner < n(owners); ++owner) {
                roots_k[owner] = const_cast<ggml_tensor*>(in.k[owner]);
                roots_v[owner] = const_cast<ggml_tensor*>(in.v[owner]);
              }
              auto* encoded = Place(kg::FlashAttnOwnersNode(
                  ctx, const_cast<ggml_tensor*>(in.q), const_cast<ggml_tensor*>(in.mask), roots_k,
                  roots_v, static_cast<std::uint32_t>(owners), static_cast<std::uint32_t>(owners),
                  0, static_cast<float>(cap)));
              auto decoded = kg::FlashAttnOwnersFromNode(encoded);
              ASSERT_TRUE(decoded);
              EXPECT_EQ(decoded->logit_softcap, cap);
              EXPECT_EQ(decoded->owner_count, static_cast<std::uint32_t>(owners));
              EXPECT_EQ(decoded->logical_cohort, static_cast<std::uint32_t>(owners));
              EXPECT_TRUE(kg::CheckFlashAttnOwners(*decoded));
            }
            plans[quad] = *plan;
            scratch = std::max(scratch, plan->original.scratch);
          }
          // The original and independent-root calls reuse one explicitly funded
          // workspace; do not borrow the fixture's larger pool for this proof.
          auto context = LaunchContext::Create(launch().device(), *execution_, stream_,
                                               {.base = Allocate(scratch), .size = Bytes(scratch)});
          ASSERT_TRUE(context) << llmp::test_support::Failed(context)->detail;
          auto& bounded = **context;
          if ((cap != 0 || small_owners != 0) && plans[0].original.scratch > 0) {
            const auto owner_scratch = plans[0].original.scratch;
            auto short_pool = LaunchContext::Create(
                launch().device(), *execution_, stream_,
                {.base = Allocate(owner_scratch), .size = Bytes(owner_scratch - 1)});
            ASSERT_TRUE(short_pool);
            EXPECT_EQ(FailedCode(kg::FlashAttnOwnerRoots(**short_pool, quads[0])),
                      KernelError::kRejected);
            EXPECT_FALSE((*short_pool)->faulted());
          }
          EXPECT_EQ(bounded.workspace().size.value(), scratch);
          EXPECT_TRUE(bounded.UsesStream(*execution_, stream_));
          const auto submission = execution_->Submission(stream_);
          ASSERT_TRUE(submission);
          const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
          ASSERT_EQ(cudaMemsetAsync(whole->data, 0xFF, ggml_nbytes(whole), stream), cudaSuccess);
          for (std::size_t quad = 0; quad < quads.size(); ++quad) {
            ASSERT_EQ(cudaMemsetAsync(quads[quad].output->data, 0xFF,
                                      ggml_nbytes(quads[quad].output), stream),
                      cudaSuccess);
            bounded.ResetScratchPeak();
            ASSERT_TRUE(kg::FlashAttnOwnerRoots(bounded, quads[quad]));
            EXPECT_LE(bounded.scratch_peak().value(), plans[quad].original.scratch);
          }
          bounded.ResetScratchPeak();
          ASSERT_TRUE(run_whole(bounded));
          EXPECT_LE(bounded.scratch_peak().value(), full_plan->scratch);
          auto expected = Download(whole);
          EXPECT_TRUE(std::ranges::all_of(expected, [](float x) { return std::isfinite(x); }));
          const auto compare = [&] {
            for (std::size_t quad = 0; quad < quads.size(); ++quad) {
              const auto actual = Download(quads[quad].output);
              const auto offset = quad * actual.size();
              std::vector<double> ref(
                  expected.begin() + static_cast<std::ptrdiff_t>(offset),
                  expected.begin() + static_cast<std::ptrdiff_t>(offset + actual.size()));
              ExpectNmse(actual, ref, 1e-6, "small owner cohort");
            }
          };
          if (heads == 8) {
            // Scalar GQA2 reference on exactly the uploaded F16 cache values.
            // The ordinary and independent-root paths must also be byte-exact.
            const auto keys = Widen(kdata), values = Widen(vdata);
            std::vector<double> want(n(d * heads * owners));
            for (std::int64_t owner = 0; owner < owners; ++owner)
              for (std::int64_t head = 0; head < heads; ++head) {
                const auto visible = cells - 37 - owner * 3;
                std::vector<double> scores(n(visible));
                for (std::int64_t cell = 0; cell < visible; ++cell)
                  for (std::int64_t col = 0; col < d; ++col)
                    scores[n(cell)] += double(qdata[n((owner * heads + head) * d + col)]) *
                                       keys[n(((owner * cells + cell) * kvh + head / 2) * d + col)];
                if (cap != 0)
                  for (auto& score : scores) score = cap * std::tanh(score / cap);
                const auto peak = *std::max_element(scores.begin(), scores.end());
                double total = 0;
                for (auto& score : scores) {
                  score = std::exp(score - peak);
                  total += score;
                }
                for (std::int64_t col = 0; col < d; ++col)
                  for (std::int64_t cell = 0; cell < visible; ++cell)
                    want[n((owner * heads + head) * d + col)] +=
                        scores[n(cell)] / total *
                        values[n(((owner * cells + cell) * kvh + head / 2) * d + col)];
              }
            ExpectNmse(expected, want, kFlashAttnNmse, "H8 packed/independent FP64");
            ExpectNmse(Download(quads[0].output), want, kFlashAttnNmse, "H8 owners FP64");
          }
          compare();
          bounded.ResetScratchPeak();
          auto graph = bounded.Capture([&](LaunchContext& l) -> std::expected<void, KernelFailure> {
            if (auto r = run_whole(l); !r) return r;
            for (const auto& quad : quads)
              if (auto r = kg::FlashAttnOwnerRoots(l, quad); !r) return r;
            return {};
          });
          ASSERT_TRUE(graph) << llmp::test_support::Failed(graph)->detail;
          EXPECT_LE(bounded.scratch_peak().value(), scratch);
          for (int replay = 0; replay < 2; ++replay) {
            SCOPED_TRACE("capture replay " + std::to_string(replay));
            ASSERT_EQ(cudaMemsetAsync(whole->data, 0xFF, ggml_nbytes(whole), stream), cudaSuccess);
            for (const auto& quad : quads)
              ASSERT_EQ(cudaMemsetAsync(quad.output->data, 0xFF, ggml_nbytes(quad.output), stream),
                        cudaSuccess);
            ASSERT_TRUE(bounded.Launch(*graph));
            EXPECT_EQ(std::memcmp(Download(whole).data(), expected.data(),
                                  expected.size() * sizeof(float)),
                      0);
            compare();
          }
          if (heads == 8) {
            // Replay must read fresh Q and masks from the same stable addresses.
            qdata = Normal(12104, qdata.size(), cap == 0 ? 0.25F : 8.0F);
            for (std::int64_t owner = 0; owner < owners; ++owner)
              masks[n(owner * cells * 32 + cells - 38 - owner * 3)] =
                  -std::numeric_limits<float>::infinity();
            const auto fresh_masks = Halves(masks);
            ASSERT_EQ(cudaMemcpyAsync(packed_q->data, qdata.data(), qdata.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(mask->data, fresh_masks.data(), fresh_masks.size() * 2,
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            ASSERT_TRUE(run_whole(bounded));
            const auto fresh_expected = Download(whole);
            ASSERT_TRUE(
                std::ranges::all_of(fresh_expected, [](float x) { return std::isfinite(x); }));
            EXPECT_NE(std::memcmp(fresh_expected.data(), expected.data(), expected.size() * 4), 0);
            expected = fresh_expected;
            ASSERT_TRUE(bounded.Launch(*graph));
            EXPECT_EQ(std::memcmp(Download(whole).data(), expected.data(), expected.size() * 4), 0);
            compare();
            EXPECT_EQ(std::memcmp(Download(packed_q).data(), qdata.data(), qdata.size() * 4), 0);
            const auto downloaded_mask = Download<ggml_fp16_t>(mask);
            EXPECT_EQ(downloaded_mask, fresh_masks);
            EXPECT_EQ(Download<ggml_fp16_t>(packed_k), kdata);
            EXPECT_EQ(Download<ggml_fp16_t>(packed_v), vdata);
          }
          EXPECT_FALSE(bounded.faulted());
          Finish();
        }
}

TEST_F(GgmlExtOpsTest, Gemma2PackedPrefillMatchesTheSoftcappedPhysicalStream) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "GB10 softcap50 packed prefill control";
  constexpr std::int64_t d = 256, heads = 8, kvh = 4, rows = 128, owners = 2;
  const auto n = [](std::int64_t x) { return static_cast<std::size_t>(x); };
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, launch().device()),
            cudaSuccess);
  const auto submission = execution_->Submission(stream_);
  ASSERT_TRUE(submission);
  const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
  for (const std::int64_t cells : {512, 1024}) {
    auto arena = TensorArena::Create(96).value();
    auto* ctx = arena.context();
    auto qdata = Normal(731, n(d * heads * rows * owners), 0.75F);
    auto kdata = Halves(Normal(732, n(d * kvh * cells * owners), 1.5F));
    auto vdata = Halves(Normal(733, n(d * kvh * cells * owners), 0.25F));
    auto* raw_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, rows, owners), qdata);
    auto* raw_k = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), kdata);
    auto* raw_v = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), vdata);
    const auto permute = [&](ggml_tensor* raw) {
      auto* t = ggml_permute(ctx, raw, 0, 2, 1, 3);
      TensorArena::Bind(t, reinterpret_cast<std::uintptr_t>(raw->data));
      return t;
    };
    auto* q = permute(raw_q);
    auto* k = permute(raw_k);
    auto* v = permute(raw_v);
    std::vector<ggml_fp16_t> mask_data(n(cells * rows * owners), 0xFC00);
    const auto fresh_mask = [&](std::int64_t past) {
      std::fill(mask_data.begin(), mask_data.end(), 0xFC00);
      for (std::int64_t s = 0; s < owners; ++s)
        for (std::int64_t r = 0; r < rows; ++r)
          std::fill_n(mask_data.begin() + static_cast<std::ptrdiff_t>((s * rows + r) * cells),
                      past + r + 1, ggml_fp16_t{0});
    };
    fresh_mask(0);
    auto* mask = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, rows, 1, owners), mask_data);
    const auto node = [&](ggml_tensor* tq, ggml_tensor* tk, ggml_tensor* tv, ggml_tensor* tm) {
      auto* out = Place(ggml_flash_attn_ext(ctx, tq, tk, tv, tm, 1, 0, 50));
      ggml_prec_set_acc(out, GGML_PREC_F32);
      return out;
    };
    auto* packed = node(q, k, v, mask);
    std::array<ggml_tensor*, 2> owner_k{}, owner_v{};
    const auto part = n(d * kvh * cells);
    for (std::size_t owner = 0; owner < 2; ++owner) {
      const auto slice = [&](const auto& data) {
        return std::vector<ggml_fp16_t>(
            data.begin() + static_cast<std::ptrdiff_t>(owner * part),
            data.begin() + static_cast<std::ptrdiff_t>((owner + 1) * part));
      };
      owner_k[owner] =
          Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1), slice(kdata));
      owner_v[owner] =
          Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1), slice(vdata));
    }
    auto* joined_k = Place(ggml_concat(ctx, owner_k[0], owner_k[1], 3));
    auto* joined_v = Place(ggml_concat(ctx, owner_v[0], owner_v[1], 3));
    auto* candidate = node(q, permute(joined_k), permute(joined_v), mask);
    const auto full = kg::PlanFlashAttnMmaGqa2(launch(), packed);
    const auto single = kg::PlanFlashAttnMmaGqa2(launch(), candidate);
    ASSERT_TRUE(full && single);
    const auto shape = kg::detail::FlashAttnMmaShapeGqa2(32, launch().device(), true);
    ASSERT_TRUE(shape);
    EXPECT_EQ(full->columns, 32);
    EXPECT_EQ(single->columns, 32);
    EXPECT_TRUE(full->mask_prepass);
    EXPECT_TRUE(single->mask_prepass);
    EXPECT_EQ(full->blocks, single->blocks);
    EXPECT_EQ(full->scratch, single->scratch);
    EXPECT_GT(shape->blocks_per_sm, 0);
    const auto scratch = std::max(full->scratch, single->scratch);
    auto paid = LaunchContext::Create(0, *execution_, stream_,
                                      {.base = Allocate(scratch), .size = Bytes(scratch)});
    ASSERT_TRUE(paid);
    const auto run = [&](LaunchContext& launch) -> std::expected<void, KernelFailure> {
      if (auto result = kg::FlashAttnMmaGqa2(launch, packed); !result) return result;
      if (auto result = kg::Concat(launch, joined_k); !result) return result;
      if (auto result = kg::Concat(launch, joined_v); !result) return result;
      if (auto result = kg::FlashAttnMmaGqa2(launch, candidate); !result) return result;
      return {};
    };
    ASSERT_TRUE(run(**paid));
    auto eager_packed = Download(packed);
    const auto read_split = [&] { return Download(candidate); };
    auto eager_split = read_split();
    auto captured = (*paid)->Capture(run);
    ASSERT_TRUE(captured);
    std::vector<float> prior_packed, prior_split;
    for (int pass = 0; pass < 2; ++pass) {
      if (pass == 1) {
        qdata = Normal(734, qdata.size(), 0.75F);
        fresh_mask(32);
        for (std::size_t i = part; i < kdata.size(); ++i) {
          kdata[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(kdata[i]) * 0.75F);
          vdata[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(vdata[i]) + 0.125F);
        }
        for (const auto& source : {std::pair{raw_k, &kdata}, std::pair{raw_v, &vdata}})
          ASSERT_EQ(cudaMemcpyAsync(source.first->data, source.second->data(),
                                    ggml_nbytes(source.first), cudaMemcpyHostToDevice, stream),
                    cudaSuccess);
        for (std::size_t owner = 0; owner < 2; ++owner)
          for (const auto& source :
               {std::pair{owner_k[owner], &kdata}, std::pair{owner_v[owner], &vdata}})
            ASSERT_EQ(cudaMemcpyAsync(source.first->data, source.second->data() + owner * part,
                                      ggml_nbytes(source.first), cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(raw_q->data, qdata.data(), ggml_nbytes(raw_q),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(mask->data, mask_data.data(), ggml_nbytes(mask),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_TRUE(run(**paid));
        eager_packed = Download(packed);
        eager_split = read_split();
      }
      for (auto* output : {joined_k, joined_v, packed, candidate})
        ASSERT_EQ(cudaMemsetAsync(output->data, 0xFF, ggml_nbytes(output), stream), cudaSuccess);
      ASSERT_TRUE((*paid)->Launch(*captured));
      const auto whole = Download(packed);
      const auto parts = read_split();
      ASSERT_EQ(whole.size(), parts.size());
      EXPECT_EQ(std::memcmp(whole.data(), parts.data(), whole.size() * sizeof(float)), 0);
      EXPECT_EQ(std::memcmp(whole.data(), eager_packed.data(), whole.size() * sizeof(float)), 0);
      EXPECT_EQ(std::memcmp(parts.data(), eager_split.data(), parts.size() * sizeof(float)), 0);
      EXPECT_TRUE(std::ranges::all_of(whole, [](float x) { return std::isfinite(x); }));
      EXPECT_TRUE(std::ranges::all_of(parts, [](float x) { return std::isfinite(x); }));
      std::size_t changed = 0;
      float max_raw_difference = 0;
      for (std::size_t i = 0; i < whole.size(); ++i) {
        changed += std::bit_cast<std::uint32_t>(whole[i]) != std::bit_cast<std::uint32_t>(parts[i]);
        max_raw_difference = std::max(max_raw_difference, std::abs(whole[i] - parts[i]));
      }
      if (pass == 1) {
        EXPECT_NE(whole, prior_packed);
        EXPECT_NE(parts, prior_split);
      }
      std::vector<double> want(whole.size());
      std::vector<double> logits(n(cells));
      for (std::int64_t owner = 0; owner < owners; ++owner)
        for (std::int64_t r = 0; r < rows; ++r)
          for (std::int64_t h = 0; h < heads; ++h) {
            double maximum = -std::numeric_limits<double>::infinity();
            const auto visible = (pass == 0 ? 0 : 32) + r + 1;
            for (std::int64_t cell = 0; cell < visible; ++cell) {
              double dot = 0;
              for (std::int64_t i = 0; i < d; ++i)
                dot += static_cast<double>(qdata[n(((owner * rows + r) * heads + h) * d + i)]) *
                       ggml_fp16_to_fp32(kdata[n(((owner * cells + cell) * kvh + h / 2) * d + i)]);
              logits[n(cell)] = 50.0 * std::tanh(dot / 50.0);
              maximum = std::max(maximum, logits[n(cell)]);
            }
            double sum = 0;
            for (std::int64_t cell = 0; cell < visible; ++cell)
              sum += std::exp(logits[n(cell)] - maximum);
            for (std::int64_t cell = 0; cell < visible; ++cell) {
              const double probability = std::exp(logits[n(cell)] - maximum) / sum;
              for (std::int64_t i = 0; i < d; ++i)
                want[n(((owner * rows + r) * heads + h) * d + i)] +=
                    probability *
                    ggml_fp16_to_fp32(vdata[n(((owner * cells + cell) * kvh + h / 2) * d + i)]);
            }
          }
      ExpectNmse(whole, want, kFlashAttnNmse, "softcap50 physical C2 FP64");
      ExpectNmse(parts, want, kFlashAttnNmse, "softcap50 concatenated C2 FP64");
      ASSERT_TRUE((*paid)->Launch(*captured));
      const auto repeated_packed = Download(packed);
      EXPECT_EQ(std::memcmp(whole.data(), repeated_packed.data(), whole.size() * sizeof(float)), 0);
      const auto repeated = Download(candidate);
      EXPECT_EQ(std::memcmp(parts.data(), repeated.data(), parts.size() * sizeof(float)), 0);
      EXPECT_EQ(Download<ggml_fp16_t>(joined_k), kdata);
      EXPECT_EQ(Download<ggml_fp16_t>(joined_v), vdata);
      for (std::size_t owner = 0; owner < 2; ++owner) {
        EXPECT_NE(owner_k[owner]->data, joined_k->data);
        const auto slice = [&](const auto& data) {
          return std::vector<ggml_fp16_t>(
              data.begin() + static_cast<std::ptrdiff_t>(owner * part),
              data.begin() + static_cast<std::ptrdiff_t>((owner + 1) * part));
        };
        EXPECT_EQ(Download<ggml_fp16_t>(owner_k[owner]), slice(kdata));
        EXPECT_EQ(Download<ggml_fp16_t>(owner_v[owner]), slice(vdata));
      }
      EXPECT_EQ(Download(raw_q), qdata);
      EXPECT_EQ(Download<ggml_fp16_t>(raw_k), kdata);
      EXPECT_EQ(Download<ggml_fp16_t>(raw_v), vdata);
      EXPECT_EQ(Download<ggml_fp16_t>(mask), mask_data);
      std::cout << "GEMMA2_PREFILL_COMMON cells=" << cells << " pass=" << pass
                << " columns=" << full->columns << " sms=" << sms
                << " blocks_per_sm=" << shape->blocks_per_sm << " kv_batch=" << shape->kv_batch
                << " candidate_tiles=32 packed_tiles=32 candidate_blocks=" << single->blocks
                << " packed_blocks=" << full->blocks << " split_scan=" << single->mask_prepass
                << " packed_scan=" << full->mask_prepass << " raw_differences=" << changed
                << " max_raw=" << max_raw_difference << " scratch=" << scratch << '\n';
      prior_packed = whole;
      prior_split = parts;
    }
  }
}

TEST_F(GgmlExtOpsTest, Gemma2UnequalOwnerPaddingMatchesTheSoftcappedCommonStream) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "GB10 two-owner control";
  UnequalOwnerPaddingControl(8, 256, 0.75F, 1.5F, 50, "softcap50 unequal padded owner FP64",
                             "GEMMA2");
}

void GgmlExtOpsTest::BoundedOwnerControl(std::uint32_t cap) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "GB10 two-owner control";
  constexpr std::int64_t d = 256, heads = 8, kvh = 4;
  for (const auto widths : {std::array<std::int64_t, 2>{512, 1024}, {256, 1536}})
    for (const std::size_t short_owner : {0U, 1U}) {
      const auto short_cells = widths[0], cells = widths[1];
      const auto actual_cells = [&](std::size_t owner) {
        return owner == short_owner ? short_cells : cells;
      };
      const auto visible_cells = [&](std::size_t owner) {
        return owner == short_owner ? (short_cells == 512 ? 260 : 196)
                                    : static_cast<int>(cells) - 252;
      };
      const auto n = [](std::int64_t x) { return static_cast<std::size_t>(x); };
      auto arena = TensorArena::Create(128).value();
      auto* ctx = arena.context();
      auto qdata = Normal(741, n(d * heads * 2), 0.75F);
      auto kdata = Halves(Normal(742, n(d * kvh * (short_cells + cells)), 1.5F));
      auto vdata = Halves(Normal(743, n(d * kvh * (short_cells + cells)), 0.25F));
      auto* raw_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, 2), qdata);
      auto* q = ggml_permute(ctx, raw_q, 0, 2, 1, 3);
      TensorArena::Bind(q, reinterpret_cast<std::uintptr_t>(raw_q->data));
      std::array<ggml_tensor*, 2> raw_k{}, raw_v{}, parents_k{}, parents_v{};
      const auto begin_offset = [&](std::size_t owner) {
        return owner == 0 ? 0U : n(d * kvh * actual_cells(0));
      };
      for (std::size_t owner = 0; owner < 2; ++owner) {
        const auto count = actual_cells(owner);
        const auto begin = begin_offset(owner);
        const auto slice = [&](const auto& data) {
          return std::vector<ggml_fp16_t>(
              data.begin() + static_cast<std::ptrdiff_t>(begin),
              data.begin() + static_cast<std::ptrdiff_t>(begin + n(d * kvh * count)));
        };
        for (const bool value : {false, true}) {
          std::vector<ggml_fp16_t> guarded(n(d * kvh * (count + 256)), ggml_fp32_to_fp16(NAN));
          const auto source = slice(value ? vdata : kdata);
          std::ranges::copy(source, guarded.begin());
          auto* parent =
              Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, count + 256, 1), guarded);
          auto* view = ggml_view_4d(ctx, parent, d, kvh, count, 1, d * 2, d * kvh * 2,
                                    n(d * kvh * count * 2), 0);
          TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(parent->data));
          (value ? parents_v[owner] : parents_k[owner]) = parent;
          (value ? raw_v[owner] : raw_k[owner]) = view;
        }
      }
      auto* owner_mask = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, 2));
      kg::FlashAttnOwners in;
      in.q = q;
      in.mask = owner_mask;
      in.output = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, 2));
      in.owner_count = in.logical_cohort = 2;
      in.logit_softcap = static_cast<float>(cap);
      in.bounded_roots = true;
      for (std::size_t owner = 0; owner < 2; ++owner) {
        auto* key = raw_k[owner];
        auto* value = raw_v[owner];
        in.k[owner] = ggml_permute(ctx, key, 0, 2, 1, 3);
        in.v[owner] = ggml_permute(ctx, value, 0, 2, 1, 3);
        TensorArena::Bind(const_cast<ggml_tensor*>(in.k[owner]),
                          reinterpret_cast<std::uintptr_t>(key->data));
        TensorArena::Bind(const_cast<ggml_tensor*>(in.v[owner]),
                          reinterpret_cast<std::uintptr_t>(value->data));
      }
      auto* physical_k = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 2));
      auto* physical_v = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 2));
      auto* physical_mask = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, 2));
      auto* k = ggml_permute(ctx, physical_k, 0, 2, 1, 3);
      auto* v = ggml_permute(ctx, physical_v, 0, 2, 1, 3);
      TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(physical_k->data));
      TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(physical_v->data));
      auto* whole =
          Place(ggml_flash_attn_ext(ctx, q, k, v, physical_mask, 1, 0, static_cast<float>(cap)));
      ggml_prec_set_acc(whole, GGML_PREC_F32);
      auto plan = kg::PlanFlashAttnMmaGqa2(launch(), whole);
      auto owners = kg::PlanFlashAttnOwners(launch(), in);
      ASSERT_TRUE(plan);
      ASSERT_TRUE(owners);
      EXPECT_EQ(plan->columns, 4);
      EXPECT_EQ(owners->original.columns, plan->columns);
      EXPECT_GT(owners->cohort_blocks, 0);
      EXPECT_EQ(owners->cohort_blocks % 2, 0);
      EXPECT_EQ(owners->original.mask_prepass, plan->mask_prepass);
      EXPECT_TRUE(plan->mask_prepass);
      const auto shape = kg::detail::FlashAttnMmaShapeGqa2(4, launch().device(), cap != 0);
      ASSERT_TRUE(shape);
      EXPECT_EQ(owners->original_blocks_per_sm, shape->blocks_per_sm);
      EXPECT_GT(owners->owner_blocks_per_sm, 0);
      EXPECT_EQ(shape->kv_batch, 64);
      int empty_completion = 0, empty_fixup = 0;
      const int iter = static_cast<int>(cells) / shape->kv_batch;
      const int logical_tiles = static_cast<int>(kvh * 2);
      for (int block = 0; block < plan->blocks; ++block) {
        int first = block * iter * logical_tiles / plan->blocks;
        const int stop = (block + 1) * iter * logical_tiles / plan->blocks;
        int begin = first % iter;
        int end = std::min(iter, begin + stop - first);
        while (first < stop && end == iter) {
          const auto owner = static_cast<std::size_t>(first / (iter * kvh));
          empty_completion += begin >= actual_cells(owner) / shape->kv_batch;
          first += iter;
          first -= first % iter;
          begin = 0;
          end = std::min(iter, stop - first);
        }
        if (first < stop) {
          const auto owner = static_cast<std::size_t>(first / (iter * kvh));
          empty_fixup += begin >= actual_cells(owner) / shape->kv_batch;
        }
      }
      EXPECT_GT(empty_completion, 0);
      EXPECT_GT(empty_fixup, 0);
      const auto scratch = std::max(plan->scratch, owners->original.scratch);
      const auto workspace = Allocate(scratch);
      auto paid = LaunchContext::Create(launch().device(), *execution_, stream_,
                                        {.base = workspace, .size = Bytes(scratch)});
      ASSERT_TRUE(paid);
      auto short_paid =
          LaunchContext::Create(launch().device(), *execution_, stream_,
                                {.base = workspace, .size = Bytes(owners->original.scratch - 1)});
      ASSERT_TRUE(short_paid);
      EXPECT_FALSE(kg::FlashAttnOwnerRoots(**short_paid, in));
      const auto submission = execution_->Submission(stream_);
      ASSERT_TRUE(submission);
      const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
      const auto run = [&](LaunchContext& context) -> std::expected<void, KernelFailure> {
        if (auto x = kg::FlashAttnMmaGqa2(context, whole); !x) return x;
        if (cudaMemsetAsync(reinterpret_cast<void*>(workspace), 0xA5, scratch, stream) !=
                cudaSuccess ||
            cudaMemsetAsync(in.output->data, 0xFF, ggml_nbytes(in.output), stream) != cudaSuccess)
          return std::unexpected(
              KernelFailure{.error = kg::KernelError::kUnknown, .detail = "poison refused"});
        return kg::FlashAttnOwnerRoots(context, in);
      };
      std::vector<float> prior;
      std::optional<kg::CapturedGraph> graph;
      for (std::size_t pass = 0; pass < 3; ++pass) {
        if (pass != 0) {
          const auto begin = pass == 1 ? 0U : begin_offset(1);
          const auto end = pass == 1 ? n(d * kvh * actual_cells(0)) : kdata.size();
          for (std::size_t i = begin; i < end; ++i) {
            kdata[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(kdata[i]) * 0.75F);
            vdata[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(vdata[i]) + 0.125F);
          }
        }
        std::vector<ggml_fp16_t> pk(n(d * kvh * cells * 2), 0), pv(pk.size(), 0);
        std::vector<ggml_fp16_t> mask(n(cells * 32 * 2), ggml_fp32_to_fp16(-INFINITY));
        for (std::size_t owner = 0; owner < 2; ++owner) {
          const auto count = actual_cells(owner);
          const auto begin = begin_offset(owner);
          const auto length = n(d * kvh * count);
          const auto prefix = [&](const auto& data) {
            return std::span(data).subspan(begin, length);
          };
          const auto copy = [&](ggml_tensor* tensor, auto data) {
            return cudaMemcpyAsync(tensor->data, data.data(), data.size_bytes(),
                                   cudaMemcpyHostToDevice, stream);
          };
          ASSERT_EQ(copy(raw_k[owner], prefix(kdata)), cudaSuccess);
          ASSERT_EQ(copy(raw_v[owner], prefix(vdata)), cudaSuccess);
          std::ranges::copy(prefix(kdata),
                            pk.begin() + static_cast<std::ptrdiff_t>(owner * n(d * kvh * cells)));
          std::ranges::copy(prefix(vdata),
                            pv.begin() + static_cast<std::ptrdiff_t>(owner * n(d * kvh * cells)));
          const auto visible = visible_cells(owner) - static_cast<int>(pass);
          std::fill_n(mask.begin() + static_cast<std::ptrdiff_t>(owner * n(cells * 32)), visible,
                      0);
        }
        ASSERT_EQ(cudaMemcpyAsync(physical_k->data, pk.data(), ggml_nbytes(physical_k),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(physical_v->data, pv.data(), ggml_nbytes(physical_v),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(physical_mask->data, mask.data(), ggml_nbytes(physical_mask),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        auto poisoned_mask = mask;
        // Force the scan to admit the entire logical stream even though the short
        // owner has no physical cells there. All padded query rows are poisoned too.
        for (std::int64_t row = 0; row < 32; ++row)
          std::fill(
              poisoned_mask.begin() + static_cast<std::ptrdiff_t>(
                                          (short_owner * 32 + n(row)) * n(cells) + n(short_cells)),
              poisoned_mask.begin() +
                  static_cast<std::ptrdiff_t>((short_owner * 32 + n(row) + 1) * n(cells)),
              ggml_fp32_to_fp16(0.0F));
        ASSERT_EQ(cudaMemcpyAsync(owner_mask->data, poisoned_mask.data(), ggml_nbytes(owner_mask),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_TRUE(run(**paid));
        const auto eager = Download(in.output);
        const auto expected = Download(whole);
        ExpectNmse(eager, std::vector<double>(expected.begin(), expected.end()), 1e-6,
                   "bounded owner roots GQA2");
        ASSERT_TRUE(std::ranges::all_of(eager, [](float x) { return std::isfinite(x); }));
        std::vector<double> want(n(d * heads * 2));
        for (std::int64_t owner = 0; owner < 2; ++owner)
          for (std::int64_t head = 0; head < heads; ++head) {
            const auto visible = visible_cells(n(owner)) - static_cast<int>(pass);
            std::vector<double> scores(n(visible));
            double largest = -std::numeric_limits<double>::infinity();
            for (std::int64_t cell = 0; cell < visible; ++cell) {
              double dot = 0;
              for (std::int64_t i = 0; i < d; ++i)
                dot += static_cast<double>(qdata[n((owner * heads + head) * d + i)]) *
                       ggml_fp16_to_fp32(pk[n(((owner * cells + cell) * kvh + head / 2) * d + i)]);
              scores[n(cell)] = cap == 0 ? dot : double(cap) * std::tanh(dot / double(cap));
              largest = std::max(largest, scores[n(cell)]);
            }
            double sum = 0;
            for (double score : scores) sum += std::exp(score - largest);
            for (std::int64_t cell = 0; cell < visible; ++cell)
              for (std::int64_t i = 0; i < d; ++i)
                want[n((owner * heads + head) * d + i)] +=
                    std::exp(scores[n(cell)] - largest) / sum *
                    ggml_fp16_to_fp32(pv[n(((owner * cells + cell) * kvh + head / 2) * d + i)]);
          }
        ExpectNmse(eager, want, kFlashAttnNmse, "bounded actual owner FP64");
        if (pass != 0) EXPECT_NE(eager, prior);
        if (!graph) {
          auto captured = (*paid)->Capture(run);
          ASSERT_TRUE(captured);
          graph.emplace(std::move(*captured));
        }
        for (int replay = 0; replay < 2; ++replay) {
          ASSERT_TRUE((*paid)->Launch(*graph));
          const auto actual = Download(in.output);
          EXPECT_EQ(std::memcmp(actual.data(), eager.data(), actual.size() * sizeof(float)), 0);
          EXPECT_EQ(Download<ggml_fp16_t>(owner_mask), poisoned_mask);
        }
        EXPECT_EQ(raw_k[0]->ne[2], actual_cells(0));
        EXPECT_EQ(raw_k[1]->ne[2], actual_cells(1));
        EXPECT_EQ(Download(raw_q), qdata);
        for (std::size_t owner = 0; owner < 2; ++owner) {
          const auto count = actual_cells(owner);
          const auto begin = begin_offset(owner);
          for (const auto& source :
               {std::pair{raw_k[owner], &kdata}, std::pair{raw_v[owner], &vdata}})
            EXPECT_EQ(Download<ggml_fp16_t>(source.first),
                      std::vector<ggml_fp16_t>(
                          source.second->begin() + static_cast<std::ptrdiff_t>(begin),
                          source.second->begin() +
                              static_cast<std::ptrdiff_t>(begin + n(d * kvh * count))));
          for (auto* parent : {parents_k[owner], parents_v[owner]}) {
            const auto retained = Download<ggml_fp16_t>(parent);
            EXPECT_TRUE(
                std::ranges::all_of(std::span(retained).subspan(n(d * kvh * count)),
                                    [](ggml_fp16_t x) { return x == ggml_fp32_to_fp16(NAN); }));
          }
        }
        std::cout << "GEMMA_BOUNDED_ROOTS cap=" << cap << " pass=" << pass
                  << " actual0=" << actual_cells(0) << " actual1=" << actual_cells(1)
                  << " common_cells=" << cells << " empty_completion=" << empty_completion
                  << " empty_fixup=" << empty_fixup
                  << " bounded_occupancy=" << owners->owner_blocks_per_sm
                  << " columns=" << plan->columns << " blocks=" << plan->blocks
                  << " scan=" << plan->mask_prepass << " scratch=" << scratch << '\n';
        prior = eager;
      }
    }
}

TEST_F(GgmlExtOpsTest, Gemma2BoundedOwnerRootsMatchThePaddedOracleAndFp64) {
  BoundedOwnerControl(50);
}

TEST_F(GgmlExtOpsTest, Gemma3BoundedOwnerRootsMatchThePaddedOracleAndFp64) {
  BoundedOwnerControl(0);
}

TEST_F(GgmlExtOpsTest, Gemma3ThreeRealRootsMatchWholePhysicalStreamAndFp64) {
  SmallOwnerControl(0, 3);
}

TEST_F(GgmlExtOpsTest, Gemma3FourRealRootsMatchWholePhysicalStreamAndFp64) {
  SmallOwnerControl(0, 4);
}

TEST_F(GgmlExtOpsTest, TwoAndThreeRealRootsMatchWholePhysicalStreamMmaExactly) {
  SmallOwnerControl(0);
}

TEST_F(GgmlExtOpsTest, Gemma2SoftcapOwnersMatchWholePhysicalStreamAndFp64) {
  SmallOwnerControl(50);
}

TEST_F(GgmlExtOpsTest, Gemma3GroupedWholeAndPartialRootsMatchThePhysicalCohortAndFp64) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "Owner implementation is GB10 only";
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, launch().device()),
            cudaSuccess);
  ASSERT_GT(sms, 0);
  for (const std::int64_t owners : {5, 6, 7, 8, 9, 10, 11, 12})
    for (const std::int64_t heads : {8})
      for (const std::int64_t d : {256}) {
        constexpr std::int64_t cells = 512;
        const bool partial = kg::detail::PartialOwnerCohort(static_cast<std::uint32_t>(owners));
        SCOPED_TRACE(std::to_string(heads) + "/" + std::to_string(d) + "/" + std::to_string(cells));

        const auto kvh = heads / (d == 256 ? 2 : 8);
        const auto n = [](std::int64_t value) { return static_cast<std::size_t>(value); };
        auto arena = TensorArena::Create(128).value();
        auto* ctx = arena.context();
        auto qdata = Normal(12101, n(d * heads * owners), 0.25F);
        auto* packed_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, owners), qdata);
        auto* q = ggml_permute(ctx, packed_q, 0, 2, 1, 3);
        TensorArena::Bind(q, reinterpret_cast<std::uintptr_t>(packed_q->data));
        const auto kdata = Halves(Normal(12102, n(d * kvh * cells * owners), 0.25F));
        const auto vdata = Halves(Normal(12103, n(d * kvh * cells * owners), 0.25F));
        auto* packed_k =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), kdata);
        auto* packed_v =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), vdata);
        auto* k = ggml_permute(ctx, packed_k, 0, 2, 1, 3);
        auto* v = ggml_permute(ctx, packed_v, 0, 2, 1, 3);
        TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(packed_k->data));
        TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(packed_v->data));
        std::vector<float> masks(n(cells * 32 * owners), -std::numeric_limits<float>::infinity());
        for (std::int64_t owner = 0; owner < owners; ++owner)
          for (std::int64_t cell = 0; cell < cells - 37 - owner * 3; ++cell)
            masks[n(owner * cells * 32 + cell)] = 0;
        auto* mask =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, owners), Halves(masks));
        auto* whole = Place(ggml_flash_attn_ext(ctx, q, k, v, mask, 1, 0, 0));
        ggml_prec_set_acc(whole, GGML_PREC_F32);
        const auto full_plan = d == 256 ? kg::PlanFlashAttnMmaGqa2(launch(), whole)
                                        : kg::PlanFlashAttnMma(launch(), whole);
        ASSERT_TRUE(full_plan) << llmp::test_support::Failed(full_plan)->detail;

        EXPECT_EQ(full_plan->columns, d == 256 ? 4 : 1);
        EXPECT_EQ(full_plan->group, d == 256 ? 2 : 8);
        EXPECT_FALSE(full_plan->sparse);
        EXPECT_TRUE(full_plan->mask_prepass);
        const auto run_whole = [&](LaunchContext& l) {
          return d == 256 ? kg::FlashAttnMmaGqa2(l, whole) : kg::FlashAttnMma(l, whole);
        };
        std::array<kg::FlashAttnOwners, 3> quads;
        const auto groups = n((owners + 3) / 4);
        std::array<kg::FlashAttnOwnersPlan, 3> plans;
        auto scratch = full_plan->scratch;
        for (std::size_t quad = 0; quad < groups; ++quad) {
          const auto first = quad * 4;
          const auto active = std::min(std::size_t{4}, n(owners) - first);
          const auto view = [&](ggml_tensor* tensor, std::array<std::int64_t, 4> ne) {
            const auto offset = first * tensor->nb[3];
            auto* slice = ggml_view_4d(ctx, tensor, ne[0], ne[1], ne[2], ne[3], tensor->nb[1],
                                       tensor->nb[2], tensor->nb[3], offset);
            TensorArena::Bind(slice, reinterpret_cast<std::uintptr_t>(tensor->data) + offset);
            return slice;
          };
          auto& in = quads[quad];
          in.q = view(q, {d, 1, heads, static_cast<std::int64_t>(active)});
          in.mask = view(mask, {cells, 32, 1, static_cast<std::int64_t>(active)});
          in.output = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1,
                                               static_cast<std::int64_t>(active)));
          in.logical_cohort = static_cast<std::uint32_t>(owners);
          in.owner_count = static_cast<std::uint32_t>(active);
          in.owner_offset = partial ? static_cast<std::uint32_t>(first) : 0;
          for (std::size_t owner = 0; owner < active; ++owner) {
            const auto part = n(d * kvh * cells);
            const auto begin = static_cast<std::ptrdiff_t>((first + owner) * part);
            const auto end = begin + static_cast<std::ptrdiff_t>(part);
            // Separate allocations authenticate actual roots; their bytes match
            // the corresponding planes of the contiguous physical-stream control.
            auto* raw_k =
                Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                      std::vector<ggml_fp16_t>(kdata.begin() + begin, kdata.begin() + end));
            auto* raw_v =
                Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                      std::vector<ggml_fp16_t>(vdata.begin() + begin, vdata.begin() + end));
            in.k[owner] = ggml_permute(ctx, raw_k, 0, 2, 1, 3);
            in.v[owner] = ggml_permute(ctx, raw_v, 0, 2, 1, 3);
            TensorArena::Bind(const_cast<ggml_tensor*>(in.k[owner]),
                              reinterpret_cast<std::uintptr_t>(raw_k->data));
            TensorArena::Bind(const_cast<ggml_tensor*>(in.v[owner]),
                              reinterpret_cast<std::uintptr_t>(raw_v->data));
          }
          const auto plan = kg::PlanFlashAttnOwners(launch(), in);
          ASSERT_TRUE(plan) << llmp::test_support::Failed(plan)->detail;
          EXPECT_EQ(plan->effective_cohort, static_cast<std::uint32_t>(owners));
          EXPECT_EQ(plan->original.head, full_plan->head);
          EXPECT_EQ(plan->original.columns, full_plan->columns);
          EXPECT_EQ(plan->original.group, full_plan->group);
          EXPECT_EQ(plan->original.mask_prepass, full_plan->mask_prepass);
          EXPECT_FALSE(plan->original.sparse);
          EXPECT_GT(plan->original_blocks_per_sm, 0);
          EXPECT_GT(plan->owner_blocks_per_sm, 0);
          EXPECT_EQ(plan->cohort_blocks, full_plan->blocks);
          EXPECT_EQ(plan->original.blocks * (partial ? 1 : static_cast<int>(groups)),
                    full_plan->blocks);
          const auto quad_tiles = static_cast<int>(kvh * (partial ? owners : 4));
          EXPECT_EQ(plan->original.blocks % quad_tiles == 0,
                    (partial ? full_plan->blocks : full_plan->blocks / static_cast<int>(groups)) %
                            quad_tiles ==
                        0);
          // Whole cohorts divide the original grid; partial cohorts filter
          // canonical global sequence offsets while retaining that whole grid.
          // Occupancy, KV batch and whole-tile preference can change across pins.
          const auto fixup = quad_tiles % plan->original.blocks == 0   ? "none"
                             : plan->original.blocks % quad_tiles == 0 ? "uniform"
                                                                       : "general";
          std::cout << "GEMMA3_GROUPED_PLAN owners=" << owners << " active=" << active
                    << " offset=" << first << " heads=" << heads << " D=" << d << " cells=" << cells
                    << " sms=" << sms << " original_blocks_per_sm=" << plan->original_blocks_per_sm
                    << " owner_blocks_per_sm=" << plan->owner_blocks_per_sm
                    << " full_blocks=" << full_plan->blocks
                    << " quad_blocks=" << plan->original.blocks
                    << " effective_cohort=" << plan->effective_cohort
                    << " scratch=" << plan->original.scratch << " fixup=" << fixup << '\n';
          auto invalid = in;
          if (active < 4) {
            invalid.k[active] = in.k[0];
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          invalid = in;
          invalid.v[active - 1] = nullptr;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          for (const auto bad : {0U, 1U, 2U, 3U, 4U, 5U}) {
            if (bad == active) continue;
            invalid = in;
            invalid.owner_count = bad;
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          for (const auto bad : {1U, 3U, 5U, UINT32_MAX}) {
            invalid = in;
            invalid.owner_offset = bad;
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          invalid = in;
          invalid.logical_cohort = 1;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          invalid = in;
          invalid.logit_softcap = 50;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          invalid = in;
          invalid.bounded_roots = true;
          EXPECT_EQ(kg::CheckFlashAttnOwners(invalid).has_value(), owners == 12);
          invalid = in;
          invalid.logical_cohort = 16;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          if (active > 1) {
            invalid = in;
            invalid.k[1] = invalid.k[0];
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          plans[quad] = *plan;
          scratch = std::max(scratch, plan->original.scratch);
        }
        // The original and independent-root calls reuse one explicitly funded
        // workspace; do not borrow the fixture's larger pool for this proof.
        const auto workspace = Allocate(scratch);
        auto context = LaunchContext::Create(launch().device(), *execution_, stream_,
                                             {.base = workspace, .size = Bytes(scratch)});
        ASSERT_TRUE(context) << llmp::test_support::Failed(context)->detail;
        auto& bounded = **context;
        EXPECT_EQ(bounded.workspace().size.value(), scratch);
        EXPECT_TRUE(bounded.UsesStream(*execution_, stream_));
        const auto submission = execution_->Submission(stream_);
        ASSERT_TRUE(submission);
        const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
        ASSERT_EQ(cudaMemsetAsync(whole->data, 0xFF, ggml_nbytes(whole), stream), cudaSuccess);
        for (std::size_t quad = 0; quad < groups; ++quad) {
          ASSERT_EQ(cudaMemsetAsync(quads[quad].output->data, 0xFF, ggml_nbytes(quads[quad].output),
                                    stream),
                    cudaSuccess);
          ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(workspace), 0xA5, scratch, stream),
                    cudaSuccess);
          bounded.ResetScratchPeak();
          ASSERT_TRUE(kg::FlashAttnOwnerRoots(bounded, quads[quad]));
          EXPECT_LE(bounded.scratch_peak().value(), plans[quad].original.scratch);
        }
        for (std::size_t group = 0; group < groups; ++group) {
          const auto bytes = plans[group].original.scratch;
          ASSERT_GT(bytes, 0U);
          auto short_context =
              LaunchContext::Create(launch().device(), *execution_, stream_,
                                    {.base = Allocate(bytes), .size = Bytes(bytes - 1)});
          ASSERT_TRUE(short_context);
          EXPECT_EQ(FailedCode(kg::FlashAttnOwnerRoots(**short_context, quads[group])),
                    KernelError::kRejected);
          EXPECT_FALSE((*short_context)->faulted());
        }
        bounded.ResetScratchPeak();
        ASSERT_TRUE(run_whole(bounded));
        EXPECT_LE(bounded.scratch_peak().value(), full_plan->scratch);
        auto expected = Download(whole);
        EXPECT_TRUE(std::ranges::all_of(expected, [](float x) { return std::isfinite(x); }));
        const auto compare = [&] {
          for (std::size_t quad = 0; quad < groups; ++quad) {
            const auto actual = Download(quads[quad].output);
            const auto offset = quad * 4 * n(d * heads);
            EXPECT_EQ(
                std::memcmp(actual.data(), expected.data() + offset, actual.size() * sizeof(float)),
                0);
          }
        };
        compare();
        const auto keys = Widen(kdata), values = Widen(vdata);
        std::vector<double> want(n(d * heads * owners));
        for (std::int64_t owner = 0; owner < owners; ++owner)
          for (std::int64_t head = 0; head < heads; ++head) {
            const auto visible = cells - 37 - owner * 3;
            std::vector<double> scores(n(visible));
            for (std::int64_t cell = 0; cell < visible; ++cell)
              for (std::int64_t col = 0; col < d; ++col)
                scores[n(cell)] += double(qdata[n((owner * heads + head) * d + col)]) *
                                   keys[n(((owner * cells + cell) * kvh + head / 2) * d + col)];
            const auto peak = *std::max_element(scores.begin(), scores.end());
            double total = 0;
            for (auto& score : scores) {
              score = std::exp(score - peak);
              total += score;
            }
            for (std::int64_t col = 0; col < d; ++col)
              for (std::int64_t cell = 0; cell < visible; ++cell)
                want[n((owner * heads + head) * d + col)] +=
                    scores[n(cell)] / total *
                    values[n(((owner * cells + cell) * kvh + head / 2) * d + col)];
          }
        ExpectNmse(expected, want, kFlashAttnNmse,
                   "H8 grouped physical FP64 C" + std::to_string(owners));
        for (std::size_t group = 0; group < groups; ++group) {
          const auto actual = Download(quads[group].output);
          const auto offset = group * 4 * n(d * heads);
          std::vector<double> part(
              want.begin() + static_cast<std::ptrdiff_t>(offset),
              want.begin() + static_cast<std::ptrdiff_t>(offset + actual.size()));
          ExpectNmse(actual, part, kFlashAttnNmse, "H8 group FP64 " + std::to_string(group));
        }
        bounded.ResetScratchPeak();
        auto graph = bounded.Capture([&](LaunchContext& l) -> std::expected<void, KernelFailure> {
          if (auto r = run_whole(l); !r) return r;
          for (const auto& quad : std::span(quads).first(groups)) {
            if (cudaMemsetAsync(reinterpret_cast<void*>(workspace), 0xA5, scratch, stream) !=
                cudaSuccess)
              return std::unexpected(
                  KernelFailure{.error = KernelError::kUnknown, .detail = "scratch poison failed"});
            if (auto r = kg::FlashAttnOwnerRoots(l, quad); !r) return r;
          }
          return {};
        });
        ASSERT_TRUE(graph) << llmp::test_support::Failed(graph)->detail;
        EXPECT_LE(bounded.scratch_peak().value(), scratch);
        for (int replay = 0; replay < 2; ++replay) {
          SCOPED_TRACE("capture replay " + std::to_string(replay));
          ASSERT_EQ(cudaMemsetAsync(whole->data, 0xFF, ggml_nbytes(whole), stream), cudaSuccess);
          for (const auto& quad : std::span(quads).first(groups))
            ASSERT_EQ(cudaMemsetAsync(quad.output->data, 0xFF, ggml_nbytes(quad.output), stream),
                      cudaSuccess);
          ASSERT_TRUE(bounded.Launch(*graph));
          EXPECT_EQ(
              std::memcmp(Download(whole).data(), expected.data(), expected.size() * sizeof(float)),
              0);
          compare();
        }
        qdata = Normal(12104, qdata.size(), 0.25F);
        for (std::int64_t owner = 0; owner < owners; ++owner)
          masks[n(owner * cells * 32 + cells - 38 - owner * 3)] =
              -std::numeric_limits<float>::infinity();
        const auto fresh_masks = Halves(masks);
        ASSERT_EQ(cudaMemcpyAsync(packed_q->data, qdata.data(), qdata.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(mask->data, fresh_masks.data(), fresh_masks.size() * 2,
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_TRUE(run_whole(bounded));
        const auto fresh_expected = Download(whole);
        ASSERT_TRUE(std::ranges::all_of(fresh_expected, [](float x) { return std::isfinite(x); }));
        EXPECT_NE(
            std::memcmp(fresh_expected.data(), expected.data(), expected.size() * sizeof(float)),
            0);
        expected = fresh_expected;
        ASSERT_TRUE(bounded.Launch(*graph));
        EXPECT_EQ(
            std::memcmp(Download(whole).data(), expected.data(), expected.size() * sizeof(float)),
            0);
        compare();
        EXPECT_EQ(
            std::memcmp(Download(packed_q).data(), qdata.data(), qdata.size() * sizeof(float)), 0);
        EXPECT_EQ(Download<ggml_fp16_t>(mask), fresh_masks);
        EXPECT_EQ(Download<ggml_fp16_t>(packed_k), kdata);
        EXPECT_EQ(Download<ggml_fp16_t>(packed_v), vdata);
        for (std::size_t group = 0; group < groups; ++group)
          for (std::size_t owner = 0; owner < quads[group].owner_count; ++owner) {
            const auto part = n(d * kvh * cells), first = (group * 4 + owner) * part;
            EXPECT_EQ(Download<ggml_fp16_t>(quads[group].k[owner]),
                      std::vector<ggml_fp16_t>(
                          kdata.begin() + static_cast<std::ptrdiff_t>(first),
                          kdata.begin() + static_cast<std::ptrdiff_t>(first + part)));
            EXPECT_EQ(Download<ggml_fp16_t>(quads[group].v[owner]),
                      std::vector<ggml_fp16_t>(
                          vdata.begin() + static_cast<std::ptrdiff_t>(first),
                          vdata.begin() + static_cast<std::ptrdiff_t>(first + part)));
          }
        EXPECT_FALSE(bounded.faulted());
        Finish();
      }
}

TEST_F(GgmlExtOpsTest, Gemma3WholeTwelveBoundedRootsMatchPaddedCohortAndFp64) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "Owner implementation is GB10 only";
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, launch().device()),
            cudaSuccess);
  ASSERT_GT(sms, 0);
  for (const std::int64_t owners : {12})
    for (const std::int64_t heads : {8})
      for (const std::int64_t d : {256}) {
        constexpr std::int64_t cells = 1024;
        const auto actual_cells = [](std::int64_t owner) {
          // Mixed, all-short, all-long groups under ONE cohort-wide maximum.
          return (owner == 2 || owner == 3 || owner >= 8) ? 1024 : 512;
        };
        const bool partial = kg::detail::PartialOwnerCohort(static_cast<std::uint32_t>(owners));
        SCOPED_TRACE(std::to_string(heads) + "/" + std::to_string(d) + "/" + std::to_string(cells));

        const auto kvh = heads / (d == 256 ? 2 : 8);
        const auto n = [](std::int64_t value) { return static_cast<std::size_t>(value); };
        auto arena = TensorArena::Create(128).value();
        auto* ctx = arena.context();
        auto qdata = Normal(12101, n(d * heads * owners), 0.25F);
        auto* packed_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, owners), qdata);
        auto* q = ggml_permute(ctx, packed_q, 0, 2, 1, 3);
        TensorArena::Bind(q, reinterpret_cast<std::uintptr_t>(packed_q->data));
        auto kdata = Halves(Normal(12102, n(d * kvh * cells * owners), 0.25F));
        auto vdata = Halves(Normal(12103, n(d * kvh * cells * owners), 0.25F));
        for (std::int64_t owner = 0; owner < owners; ++owner) {
          const auto first = n((owner * cells + actual_cells(owner)) * d * kvh);
          const auto stop = n((owner + 1) * cells * d * kvh);
          std::fill(kdata.begin() + static_cast<std::ptrdiff_t>(first),
                    kdata.begin() + static_cast<std::ptrdiff_t>(stop), 0);
          std::fill(vdata.begin() + static_cast<std::ptrdiff_t>(first),
                    vdata.begin() + static_cast<std::ptrdiff_t>(stop), 0);
        }
        auto* packed_k =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), kdata);
        auto* packed_v =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), vdata);
        auto* k = ggml_permute(ctx, packed_k, 0, 2, 1, 3);
        auto* v = ggml_permute(ctx, packed_v, 0, 2, 1, 3);
        TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(packed_k->data));
        TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(packed_v->data));
        std::vector<float> masks(n(cells * 32 * owners), -std::numeric_limits<float>::infinity());
        for (std::int64_t owner = 0; owner < owners; ++owner)
          for (std::int64_t cell = 0; cell < actual_cells(owner) - 37 - owner * 3; ++cell)
            masks[n(owner * cells * 32 + cell)] = 0;
        auto* mask =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, owners), Halves(masks));
        auto* whole = Place(ggml_flash_attn_ext(ctx, q, k, v, mask, 1, 0, 0));
        ggml_prec_set_acc(whole, GGML_PREC_F32);
        const auto full_plan = d == 256 ? kg::PlanFlashAttnMmaGqa2(launch(), whole)
                                        : kg::PlanFlashAttnMma(launch(), whole);
        ASSERT_TRUE(full_plan) << llmp::test_support::Failed(full_plan)->detail;

        EXPECT_EQ(full_plan->columns, d == 256 ? 4 : 1);
        EXPECT_EQ(full_plan->group, d == 256 ? 2 : 8);
        EXPECT_FALSE(full_plan->sparse);
        EXPECT_TRUE(full_plan->mask_prepass);
        const auto run_whole = [&](LaunchContext& l) {
          return d == 256 ? kg::FlashAttnMmaGqa2(l, whole) : kg::FlashAttnMma(l, whole);
        };
        std::array<kg::FlashAttnOwners, 3> quads;
        const auto groups = n((owners + 3) / 4);
        std::array<kg::FlashAttnOwnersPlan, 3> plans;
        auto scratch = full_plan->scratch;
        for (std::size_t quad = 0; quad < groups; ++quad) {
          const auto first = quad * 4;
          const auto active = std::min(std::size_t{4}, n(owners) - first);
          const auto view = [&](ggml_tensor* tensor, std::array<std::int64_t, 4> ne) {
            const auto offset = first * tensor->nb[3];
            auto* slice = ggml_view_4d(ctx, tensor, ne[0], ne[1], ne[2], ne[3], tensor->nb[1],
                                       tensor->nb[2], tensor->nb[3], offset);
            TensorArena::Bind(slice, reinterpret_cast<std::uintptr_t>(tensor->data) + offset);
            return slice;
          };
          auto& in = quads[quad];
          in.q = view(q, {d, 1, heads, static_cast<std::int64_t>(active)});
          in.mask = view(mask, {cells, 32, 1, static_cast<std::int64_t>(active)});
          in.output = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1,
                                               static_cast<std::int64_t>(active)));
          in.logical_cohort = static_cast<std::uint32_t>(owners);
          in.owner_count = static_cast<std::uint32_t>(active);
          in.owner_offset = partial ? static_cast<std::uint32_t>(first) : 0;
          in.bounded_roots = true;
          for (std::size_t owner = 0; owner < active; ++owner) {
            const auto part = n(d * kvh * cells);
            const auto begin = static_cast<std::ptrdiff_t>((first + owner) * part);
            const auto actual = actual_cells(static_cast<std::int64_t>(first + owner));
            const auto end = begin + static_cast<std::ptrdiff_t>(n(d * kvh * actual));
            const auto guarded = [&](const auto& data) {
              std::vector<ggml_fp16_t> values(data.begin() + begin, data.begin() + end);
              values.resize(n(d * kvh * (actual + 256)), ggml_fp32_to_fp16(NAN));
              return values;
            };
            // Actual views exclude a poisoned physical guard tile. The padded
            // packed oracle instead owns real zero bytes through logical1024.
            const auto root = [&](const auto& data) {
              auto* parent = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, actual + 256, 1),
                                   guarded(data));
              auto* view =
                  ggml_view_4d(ctx, parent, d, kvh, actual, 1, static_cast<std::size_t>(d * 2),
                               static_cast<std::size_t>(d * kvh * 2), n(d * kvh * actual * 2), 0);
              TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(parent->data));
              return view;
            };
            auto* raw_k = root(kdata);
            auto* raw_v = root(vdata);
            in.k[owner] = ggml_permute(ctx, raw_k, 0, 2, 1, 3);
            in.v[owner] = ggml_permute(ctx, raw_v, 0, 2, 1, 3);
            TensorArena::Bind(const_cast<ggml_tensor*>(in.k[owner]),
                              reinterpret_cast<std::uintptr_t>(raw_k->data));
            TensorArena::Bind(const_cast<ggml_tensor*>(in.v[owner]),
                              reinterpret_cast<std::uintptr_t>(raw_v->data));
          }
          const auto plan = kg::PlanFlashAttnOwners(launch(), in);
          ASSERT_TRUE(plan) << llmp::test_support::Failed(plan)->detail;
          EXPECT_EQ(plan->effective_cohort, static_cast<std::uint32_t>(owners));
          EXPECT_EQ(plan->original.head, full_plan->head);
          EXPECT_EQ(plan->original.columns, full_plan->columns);
          EXPECT_EQ(plan->original.group, full_plan->group);
          EXPECT_EQ(plan->original.mask_prepass, full_plan->mask_prepass);
          EXPECT_FALSE(plan->original.sparse);
          EXPECT_GT(plan->original_blocks_per_sm, 0);
          EXPECT_GT(plan->owner_blocks_per_sm, 0);
          EXPECT_EQ(plan->cohort_blocks, full_plan->blocks);
          EXPECT_EQ(plan->original.blocks * (partial ? 1 : static_cast<int>(groups)),
                    full_plan->blocks);
          const auto quad_tiles = static_cast<int>(kvh * (partial ? owners : 4));
          EXPECT_EQ(plan->original.blocks % quad_tiles == 0,
                    (partial ? full_plan->blocks : full_plan->blocks / static_cast<int>(groups)) %
                            quad_tiles ==
                        0);
          // Whole cohorts divide the original grid; partial cohorts filter
          // canonical global sequence offsets while retaining that whole grid.
          // Occupancy, KV batch and whole-tile preference can change across pins.
          const auto fixup = quad_tiles % plan->original.blocks == 0   ? "none"
                             : plan->original.blocks % quad_tiles == 0 ? "uniform"
                                                                       : "general";
          std::cout << "GEMMA3_BOUNDED12_PLAN owners=" << owners << " active=" << active
                    << " offset=" << first << " heads=" << heads << " D=" << d << " cells=" << cells
                    << " sms=" << sms << " original_blocks_per_sm=" << plan->original_blocks_per_sm
                    << " owner_blocks_per_sm=" << plan->owner_blocks_per_sm
                    << " full_blocks=" << full_plan->blocks
                    << " quad_blocks=" << plan->original.blocks
                    << " effective_cohort=" << plan->effective_cohort
                    << " scratch=" << plan->original.scratch << " fixup=" << fixup << '\n';
          auto invalid = in;
          if (active < 4) {
            invalid.k[active] = in.k[0];
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          invalid = in;
          invalid.v[active - 1] = nullptr;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          for (const auto bad : {0U, 1U, 2U, 3U, 4U, 5U}) {
            if (bad == active) continue;
            invalid = in;
            invalid.owner_count = bad;
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          for (const auto bad : {1U, 3U, 5U, UINT32_MAX}) {
            invalid = in;
            invalid.owner_offset = bad;
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          invalid = in;
          invalid.logical_cohort = 1;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          invalid = in;
          invalid.logit_softcap = 50;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          for (const auto logical : {4U, 8U, 9U, 10U, 11U}) {
            invalid = in;
            invalid.logical_cohort = logical;
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          if (quad < 2) {
            invalid = in;
            invalid.bounded_roots = false;
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          invalid = in;
          invalid.logical_cohort = 16;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          if (active > 1) {
            invalid = in;
            invalid.k[1] = invalid.k[0];
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          plans[quad] = *plan;
          scratch = std::max(scratch, plan->original.scratch);
        }
        // The original and independent-root calls reuse one explicitly funded
        // workspace; do not borrow the fixture's larger pool for this proof.
        const auto workspace = Allocate(scratch);
        auto context = LaunchContext::Create(launch().device(), *execution_, stream_,
                                             {.base = workspace, .size = Bytes(scratch)});
        ASSERT_TRUE(context) << llmp::test_support::Failed(context)->detail;
        auto& bounded = **context;
        EXPECT_EQ(bounded.workspace().size.value(), scratch);
        EXPECT_TRUE(bounded.UsesStream(*execution_, stream_));
        const auto submission = execution_->Submission(stream_);
        ASSERT_TRUE(submission);
        const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
        ASSERT_EQ(cudaMemsetAsync(whole->data, 0xFF, ggml_nbytes(whole), stream), cudaSuccess);
        for (std::size_t quad = 0; quad < groups; ++quad) {
          ASSERT_EQ(cudaMemsetAsync(quads[quad].output->data, 0xFF, ggml_nbytes(quads[quad].output),
                                    stream),
                    cudaSuccess);
          ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(workspace), 0xA5, scratch, stream),
                    cudaSuccess);
          bounded.ResetScratchPeak();
          ASSERT_TRUE(kg::FlashAttnOwnerRoots(bounded, quads[quad]));
          EXPECT_LE(bounded.scratch_peak().value(), plans[quad].original.scratch);
        }
        for (std::size_t group = 0; group < groups; ++group) {
          const auto bytes = plans[group].original.scratch;
          ASSERT_GT(bytes, 0U);
          auto short_context =
              LaunchContext::Create(launch().device(), *execution_, stream_,
                                    {.base = Allocate(bytes), .size = Bytes(bytes - 1)});
          ASSERT_TRUE(short_context);
          EXPECT_EQ(FailedCode(kg::FlashAttnOwnerRoots(**short_context, quads[group])),
                    KernelError::kRejected);
          EXPECT_FALSE((*short_context)->faulted());
        }
        bounded.ResetScratchPeak();
        ASSERT_TRUE(run_whole(bounded));
        EXPECT_LE(bounded.scratch_peak().value(), full_plan->scratch);
        auto expected = Download(whole);
        EXPECT_TRUE(std::ranges::all_of(expected, [](float x) { return std::isfinite(x); }));
        const auto compare = [&] {
          for (std::size_t quad = 0; quad < groups; ++quad) {
            const auto actual = Download(quads[quad].output);
            const auto offset = quad * 4 * n(d * heads);
            EXPECT_EQ(
                std::memcmp(actual.data(), expected.data() + offset, actual.size() * sizeof(float)),
                0);
          }
        };
        compare();
        const auto keys = Widen(kdata), values = Widen(vdata);
        std::vector<double> want(n(d * heads * owners));
        for (std::int64_t owner = 0; owner < owners; ++owner)
          for (std::int64_t head = 0; head < heads; ++head) {
            const auto visible = actual_cells(owner) - 37 - owner * 3;
            std::vector<double> scores(n(visible));
            for (std::int64_t cell = 0; cell < visible; ++cell)
              for (std::int64_t col = 0; col < d; ++col)
                scores[n(cell)] += double(qdata[n((owner * heads + head) * d + col)]) *
                                   keys[n(((owner * cells + cell) * kvh + head / 2) * d + col)];
            const auto peak = *std::max_element(scores.begin(), scores.end());
            double total = 0;
            for (auto& score : scores) {
              score = std::exp(score - peak);
              total += score;
            }
            for (std::int64_t col = 0; col < d; ++col)
              for (std::int64_t cell = 0; cell < visible; ++cell)
                want[n((owner * heads + head) * d + col)] +=
                    scores[n(cell)] / total *
                    values[n(((owner * cells + cell) * kvh + head / 2) * d + col)];
          }
        ExpectNmse(expected, want, kFlashAttnNmse,
                   "H8 grouped physical FP64 C" + std::to_string(owners));
        for (std::size_t group = 0; group < groups; ++group) {
          const auto actual = Download(quads[group].output);
          const auto offset = group * 4 * n(d * heads);
          std::vector<double> part(
              want.begin() + static_cast<std::ptrdiff_t>(offset),
              want.begin() + static_cast<std::ptrdiff_t>(offset + actual.size()));
          ExpectNmse(actual, part, kFlashAttnNmse, "H8 group FP64 " + std::to_string(group));
        }
        bounded.ResetScratchPeak();
        auto graph = bounded.Capture([&](LaunchContext& l) -> std::expected<void, KernelFailure> {
          if (auto r = run_whole(l); !r) return r;
          for (const auto& quad : std::span(quads).first(groups)) {
            if (cudaMemsetAsync(reinterpret_cast<void*>(workspace), 0xA5, scratch, stream) !=
                cudaSuccess)
              return std::unexpected(
                  KernelFailure{.error = KernelError::kUnknown, .detail = "scratch poison failed"});
            if (auto r = kg::FlashAttnOwnerRoots(l, quad); !r) return r;
          }
          return {};
        });
        ASSERT_TRUE(graph) << llmp::test_support::Failed(graph)->detail;
        EXPECT_LE(bounded.scratch_peak().value(), scratch);
        for (int replay = 0; replay < 2; ++replay) {
          SCOPED_TRACE("capture replay " + std::to_string(replay));
          ASSERT_EQ(cudaMemsetAsync(whole->data, 0xFF, ggml_nbytes(whole), stream), cudaSuccess);
          for (const auto& quad : std::span(quads).first(groups))
            ASSERT_EQ(cudaMemsetAsync(quad.output->data, 0xFF, ggml_nbytes(quad.output), stream),
                      cudaSuccess);
          ASSERT_TRUE(bounded.Launch(*graph));
          EXPECT_EQ(
              std::memcmp(Download(whole).data(), expected.data(), expected.size() * sizeof(float)),
              0);
          compare();
        }
        qdata = Normal(12104, qdata.size(), 0.25F);
        for (std::int64_t owner = 0; owner < owners; ++owner)
          masks[n(owner * cells * 32 + actual_cells(owner) - 38 - owner * 3)] =
              -std::numeric_limits<float>::infinity();
        const auto fresh_masks = Halves(masks);
        ASSERT_EQ(cudaMemcpyAsync(packed_q->data, qdata.data(), qdata.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(mask->data, fresh_masks.data(), fresh_masks.size() * 2,
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_TRUE(run_whole(bounded));
        const auto fresh_expected = Download(whole);
        ASSERT_TRUE(std::ranges::all_of(fresh_expected, [](float x) { return std::isfinite(x); }));
        EXPECT_NE(
            std::memcmp(fresh_expected.data(), expected.data(), expected.size() * sizeof(float)),
            0);
        expected = fresh_expected;
        ASSERT_TRUE(bounded.Launch(*graph));
        EXPECT_EQ(
            std::memcmp(Download(whole).data(), expected.data(), expected.size() * sizeof(float)),
            0);
        compare();
        EXPECT_EQ(
            std::memcmp(Download(packed_q).data(), qdata.data(), qdata.size() * sizeof(float)), 0);
        EXPECT_EQ(Download<ggml_fp16_t>(mask), fresh_masks);
        EXPECT_EQ(Download<ggml_fp16_t>(packed_k), kdata);
        EXPECT_EQ(Download<ggml_fp16_t>(packed_v), vdata);
        for (std::size_t group = 0; group < groups; ++group)
          for (std::size_t owner = 0; owner < quads[group].owner_count; ++owner) {
            const auto part = n(d * kvh * cells), first = (group * 4 + owner) * part;
            const auto actual = actual_cells(static_cast<std::int64_t>(group * 4 + owner));
            for (const auto& source : {std::pair{quads[group].k[owner], &kdata},
                                       std::pair{quads[group].v[owner], &vdata}}) {
              EXPECT_EQ(Download<ggml_fp16_t>(source.first),
                        std::vector<ggml_fp16_t>(
                            source.second->begin() + static_cast<std::ptrdiff_t>(first),
                            source.second->begin() +
                                static_cast<std::ptrdiff_t>(first + n(d * kvh * actual))));
              // Download the backing parent's guard to establish no writes.
              const auto* parent = source.first->view_src;
              while (parent->view_src) parent = parent->view_src;
              const auto backing = Download<ggml_fp16_t>(parent);
              EXPECT_TRUE(std::all_of(
                  backing.begin() + static_cast<std::ptrdiff_t>(n(d * kvh * actual)), backing.end(),
                  [](auto x) { return std::isnan(ggml_fp16_to_fp32(x)); }));
            }
          }
        EXPECT_FALSE(bounded.faulted());
        Finish();
      }
}

TEST_F(GgmlExtOpsTest, PartialPhysicalStreamsMatchOffsetFilteredRealRootGroupsExactly) {
  if (ComputeCapability() != 1210) GTEST_SKIP() << "Owner implementation is GB10 only";
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, launch().device()),
            cudaSuccess);
  ASSERT_GT(sms, 0);
  for (const std::int64_t owners : {5, 6, 7, 9})
    for (const std::int64_t heads : {16, 32})
      for (const std::int64_t d : {256, 512}) {
        constexpr std::int64_t cells = 1024;
        SCOPED_TRACE(std::to_string(heads) + "/" + std::to_string(d) + "/" + std::to_string(cells));

        const auto kvh = heads / (d == 256 ? 2 : 8);
        const auto n = [](std::int64_t value) { return static_cast<std::size_t>(value); };
        auto arena = TensorArena::Create(128).value();
        auto* ctx = arena.context();
        auto* packed_q = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1, owners),
                               Normal(12101, n(d * heads * owners), 0.25F));
        auto* q = ggml_permute(ctx, packed_q, 0, 2, 1, 3);
        TensorArena::Bind(q, reinterpret_cast<std::uintptr_t>(packed_q->data));
        const auto kdata = Halves(Normal(12102, n(d * kvh * cells * owners), 0.25F));
        const auto vdata = Halves(Normal(12103, n(d * kvh * cells * owners), 0.25F));
        auto* packed_k =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), kdata);
        auto* packed_v =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, owners), vdata);
        auto* k = ggml_permute(ctx, packed_k, 0, 2, 1, 3);
        auto* v = ggml_permute(ctx, packed_v, 0, 2, 1, 3);
        TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(packed_k->data));
        TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(packed_v->data));
        std::vector<float> masks(n(cells * 32 * owners), -std::numeric_limits<float>::infinity());
        for (std::int64_t owner = 0; owner < owners; ++owner)
          for (std::int64_t cell = 0; cell < cells - 37 - owner * 3; ++cell)
            masks[n(owner * cells * 32 + cell)] = 0;
        auto* mask =
            Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 32, 1, owners), Halves(masks));
        auto* whole = Place(ggml_flash_attn_ext(ctx, q, k, v, mask, 1, 0, 0));
        ggml_prec_set_acc(whole, GGML_PREC_F32);
        const auto full_plan = d == 256 ? kg::PlanFlashAttnMmaGqa2(launch(), whole)
                                        : kg::PlanFlashAttnMma(launch(), whole);
        ASSERT_TRUE(full_plan) << llmp::test_support::Failed(full_plan)->detail;

        EXPECT_EQ(full_plan->columns, d == 256 ? 4 : 1);
        EXPECT_EQ(full_plan->group, d == 256 ? 2 : 8);
        EXPECT_FALSE(full_plan->sparse);
        EXPECT_TRUE(full_plan->mask_prepass);
        const auto run_whole = [&](LaunchContext& l) {
          return d == 256 ? kg::FlashAttnMmaGqa2(l, whole) : kg::FlashAttnMma(l, whole);
        };
        std::array<kg::FlashAttnOwners, 3> quads;
        const auto groups = n((owners + 3) / 4);
        std::array<kg::FlashAttnOwnersPlan, 3> plans;
        auto scratch = full_plan->scratch;
        for (std::size_t quad = 0; quad < groups; ++quad) {
          const auto first = quad * 4;
          const auto active = std::min(std::size_t{4}, n(owners) - first);
          const auto view = [&](ggml_tensor* tensor, std::array<std::int64_t, 4> ne) {
            const auto offset = first * tensor->nb[3];
            auto* slice = ggml_view_4d(ctx, tensor, ne[0], ne[1], ne[2], ne[3], tensor->nb[1],
                                       tensor->nb[2], tensor->nb[3], offset);
            TensorArena::Bind(slice, reinterpret_cast<std::uintptr_t>(tensor->data) + offset);
            return slice;
          };
          auto& in = quads[quad];
          in.q = view(q, {d, 1, heads, static_cast<std::int64_t>(active)});
          in.mask = view(mask, {cells, 32, 1, static_cast<std::int64_t>(active)});
          in.output = Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, 1,
                                               static_cast<std::int64_t>(active)));
          in.logical_cohort = static_cast<std::uint32_t>(owners);
          in.owner_count = static_cast<std::uint32_t>(active);
          in.owner_offset = static_cast<std::uint32_t>(first);
          for (std::size_t owner = 0; owner < active; ++owner) {
            const auto part = n(d * kvh * cells);
            const auto begin = static_cast<std::ptrdiff_t>((first + owner) * part);
            const auto end = begin + static_cast<std::ptrdiff_t>(part);
            // Separate allocations authenticate actual roots; their bytes match
            // the corresponding planes of the contiguous physical-stream control.
            auto* raw_k =
                Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                      std::vector<ggml_fp16_t>(kdata.begin() + begin, kdata.begin() + end));
            auto* raw_v =
                Place(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kvh, cells, 1),
                      std::vector<ggml_fp16_t>(vdata.begin() + begin, vdata.begin() + end));
            in.k[owner] = ggml_permute(ctx, raw_k, 0, 2, 1, 3);
            in.v[owner] = ggml_permute(ctx, raw_v, 0, 2, 1, 3);
            TensorArena::Bind(const_cast<ggml_tensor*>(in.k[owner]),
                              reinterpret_cast<std::uintptr_t>(raw_k->data));
            TensorArena::Bind(const_cast<ggml_tensor*>(in.v[owner]),
                              reinterpret_cast<std::uintptr_t>(raw_v->data));
          }
          const auto plan = kg::PlanFlashAttnOwners(launch(), in);
          ASSERT_TRUE(plan) << llmp::test_support::Failed(plan)->detail;
          EXPECT_EQ(plan->effective_cohort, static_cast<std::uint32_t>(owners));
          EXPECT_EQ(plan->original.head, full_plan->head);
          EXPECT_EQ(plan->original.columns, full_plan->columns);
          EXPECT_EQ(plan->original.group, full_plan->group);
          EXPECT_EQ(plan->original.mask_prepass, full_plan->mask_prepass);
          EXPECT_FALSE(plan->original.sparse);
          EXPECT_GT(plan->original_blocks_per_sm, 0);
          EXPECT_GT(plan->owner_blocks_per_sm, 0);
          EXPECT_EQ(plan->cohort_blocks, full_plan->blocks);
          EXPECT_EQ(plan->original.blocks, full_plan->blocks);
          const auto quad_tiles = static_cast<int>(kvh * owners);
          EXPECT_EQ(plan->original.blocks % quad_tiles == 0, full_plan->blocks % quad_tiles == 0);
          // Use the actual release's planned whole grid, matching QueuePartial.
          // Occupancy, KV batch and whole-tile preference can change across pins.
          const auto fixup = quad_tiles % plan->original.blocks == 0   ? "none"
                             : plan->original.blocks % quad_tiles == 0 ? "uniform"
                                                                       : "general";
          std::cout << "OWNER_PARTIAL_PLAN owners=" << owners << " active=" << active
                    << " offset=" << first << " heads=" << heads << " D=" << d << " cells=" << cells
                    << " sms=" << sms << " original_blocks_per_sm=" << plan->original_blocks_per_sm
                    << " owner_blocks_per_sm=" << plan->owner_blocks_per_sm
                    << " full_blocks=" << full_plan->blocks
                    << " quad_blocks=" << plan->original.blocks
                    << " effective_cohort=" << plan->effective_cohort
                    << " scratch=" << plan->original.scratch << " fixup=" << fixup << '\n';
          auto invalid = in;
          if (active < 4) {
            invalid.k[active] = in.k[0];
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          invalid = in;
          invalid.v[active - 1] = nullptr;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          for (const auto bad : {0U, 1U, 2U, 3U, 4U, 5U}) {
            if (bad == active) continue;
            invalid = in;
            invalid.owner_count = bad;
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          for (const auto bad : {1U, 3U, 5U, UINT32_MAX}) {
            invalid = in;
            invalid.owner_offset = bad;
            EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          }
          invalid = in;
          invalid.logical_cohort = 1;
          EXPECT_FALSE(kg::CheckFlashAttnOwners(invalid));
          plans[quad] = *plan;
          scratch = std::max(scratch, plan->original.scratch);
        }
        // The original and independent-root calls reuse one explicitly funded
        // workspace; do not borrow the fixture's larger pool for this proof.
        auto context = LaunchContext::Create(launch().device(), *execution_, stream_,
                                             {.base = Allocate(scratch), .size = Bytes(scratch)});
        ASSERT_TRUE(context) << llmp::test_support::Failed(context)->detail;
        auto& bounded = **context;
        EXPECT_EQ(bounded.workspace().size.value(), scratch);
        EXPECT_TRUE(bounded.UsesStream(*execution_, stream_));
        const auto submission = execution_->Submission(stream_);
        ASSERT_TRUE(submission);
        const auto stream = reinterpret_cast<cudaStream_t>(submission->handle);
        ASSERT_EQ(cudaMemsetAsync(whole->data, 0xFF, ggml_nbytes(whole), stream), cudaSuccess);
        for (std::size_t quad = 0; quad < groups; ++quad) {
          ASSERT_EQ(cudaMemsetAsync(quads[quad].output->data, 0xFF, ggml_nbytes(quads[quad].output),
                                    stream),
                    cudaSuccess);
          bounded.ResetScratchPeak();
          ASSERT_TRUE(kg::FlashAttnOwnerRoots(bounded, quads[quad]));
          EXPECT_LE(bounded.scratch_peak().value(), plans[quad].original.scratch);
        }
        bounded.ResetScratchPeak();
        ASSERT_TRUE(run_whole(bounded));
        EXPECT_LE(bounded.scratch_peak().value(), full_plan->scratch);
        const auto expected = Download(whole);
        EXPECT_TRUE(std::ranges::all_of(expected, [](float x) { return std::isfinite(x); }));
        const auto compare = [&] {
          for (std::size_t quad = 0; quad < groups; ++quad) {
            const auto actual = Download(quads[quad].output);
            const auto offset = quad * 4 * n(d * heads);
            EXPECT_EQ(
                std::memcmp(actual.data(), expected.data() + offset, actual.size() * sizeof(float)),
                0);
          }
        };
        compare();
        bounded.ResetScratchPeak();
        auto graph = bounded.Capture([&](LaunchContext& l) -> std::expected<void, KernelFailure> {
          if (auto r = run_whole(l); !r) return r;
          for (const auto& quad : std::span(quads).first(groups))
            if (auto r = kg::FlashAttnOwnerRoots(l, quad); !r) return r;
          return {};
        });
        ASSERT_TRUE(graph) << llmp::test_support::Failed(graph)->detail;
        EXPECT_LE(bounded.scratch_peak().value(), scratch);
        for (int replay = 0; replay < 2; ++replay) {
          SCOPED_TRACE("capture replay " + std::to_string(replay));
          ASSERT_EQ(cudaMemsetAsync(whole->data, 0xFF, ggml_nbytes(whole), stream), cudaSuccess);
          for (const auto& quad : std::span(quads).first(groups))
            ASSERT_EQ(cudaMemsetAsync(quad.output->data, 0xFF, ggml_nbytes(quad.output), stream),
                      cudaSuccess);
          ASSERT_TRUE(bounded.Launch(*graph));
          EXPECT_EQ(
              std::memcmp(Download(whole).data(), expected.data(), expected.size() * sizeof(float)),
              0);
          compare();
        }
        EXPECT_FALSE(bounded.faulted());
        Finish();
      }
}

// F32 weights included: they never take MMF (TF32 MMA; G1), in the physical
// route and in its mirror alike.
TEST_F(GgmlExtOpsTest, FloatExpansionPredicateMatchesPinnedPhysicalRoute) {
  for (const auto type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
    for (const std::int64_t k : {62, 64, 96}) {
      for (const std::int64_t n : {30, 32, 512, 514}) {
        for (const std::int64_t rows : {1, 3, 7, 8, 9, 16, 17, 64}) {
          for (const std::int64_t batches : {1, 2}) {
            auto arena = TensorArena::Create(8);
            ASSERT_TRUE(arena);
            auto* weights = ggml_new_tensor_3d(arena->context(), type, k, n, batches);
            auto* x = ggml_new_tensor_3d(arena->context(), GGML_TYPE_F32, k, rows, batches);
            auto* out = ggml_mul_mat(arena->context(), weights, x);
            TensorArena::Bind(weights, 0x1000000);
            TensorArena::Bind(x, 0x2000000);
            TensorArena::Bind(out, 0x3000000);
            const auto physical = kg::SelectMulMat(launch(), out);
            ASSERT_TRUE(physical) << physical.error().detail;
            std::array<llmp::execution::OperandFormat, 3> operands{};
            for (std::size_t i = 0; i < operands.size(); ++i) {
              const auto* t = i == 0 ? weights : i == 1 ? x : out;
              auto& o = operands[i];
              o.operand = i == 2 ? llmp::execution::kOutputOperand : static_cast<std::uint8_t>(i);
              o.encoding = i == 0 && type == GGML_TYPE_F16    ? llmp::format::Encoding::kF16
                           : i == 0 && type == GGML_TYPE_BF16 ? llmp::format::Encoding::kBF16
                                                              : llmp::format::Encoding::kF32;
              o.layout = llmp::format::Layout::kDense;
              for (std::size_t d = 0; d < 4; ++d) o.ne[d] = static_cast<std::uint64_t>(t->ne[d]);
              o.memory = llmp::execution::OperandMemory{};
              std::ranges::copy(t->nb, o.memory->nb.begin());
            }
            const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
            const llmp::execution::CapabilityQuery query{
                .op = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                .operands = operands,
                .rows = static_cast<std::uint64_t>(rows),
                .k = static_cast<std::uint64_t>(k),
                .n = static_cast<std::uint64_t>(n),
                .arch = arch,
                .features = llmp::execution::FeaturesForArch(arch)};
            EXPECT_EQ(kg::FloatProductUsesCublas(query), *physical == kg::MulMatPath::kCublas)
                << "type " << type << " K " << k << " N " << n << " rows " << rows << " batches "
                << batches;
          }
        }
      }
    }
  }
}

// The selected IR recipe executes non-reference dimensions with actual owned
// cache parents. All values are checked independently; a second launch through
// the same captured graph reads changed Q/K/V/masks after workspace poisoning.
void GgmlExtOpsTest::RunCommonOwnerAttention(bool extreme_caps) {
  const auto registry = llmp::execution::Registry::Create(kg::Implementations()).value();
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  struct Case {
    std::uint64_t d, rows, heads, kv, owners;
    float cap;
  };
  std::vector<Case> cases;
  for (const std::uint64_t d : {64U, 80U, 96U, 112U, 128U, 192U, 256U, 512U})
    for (const std::uint64_t rows : {1U, 9U}) cases.push_back({d, rows, 15, 5, 3, 0});
  for (const std::uint64_t d : {128U, 256U, 512U})
    for (const std::uint64_t rows : {1U, 9U}) cases.push_back({d, rows, 10, 2, 2, 2.75F});
  // More than 64 prepass integers: the aligned mask allocation exceeds the
  // legacy fixed 256-byte prefix. Also exercise MHA and one-root carriers.
  cases.push_back({80, 513, 1, 1, 4, 0});
  cases.push_back({192, 1, 1, 1, 1, 0});
  // Both variants can compute these: automatic planning must retain the
  // qualified recipe and its existing execution, not the common fallback.
  cases.push_back({256, 1, 8, 4, 2, 50});
  cases.push_back({512, 1, 32, 4, 4, 0});
  // Head size 128, a ratio of a multiple of 8, one row an owner: eight query heads a tile (F3,
  // Muse Glimmer's 32 over 2); two rows an owner and a ratio of 5 keep the group-one tile.
  cases.push_back({128, 1, 32, 2, 4, 0});
  cases.push_back({128, 1, 32, 2, 2, 0});
  cases.push_back({128, 1, 16, 2, 3, 0});
  cases.push_back({128, 2, 32, 2, 3, 0});
  // Head sizes 256 and 512, GQA ratio 4, one row an owner: four query heads a tile
  // (Columns = 2, Group = 4; F16e-E4B-CT-SPEED).
  cases.push_back({256, 1, 8, 2, 4, 0});
  cases.push_back({512, 1, 8, 2, 4, 0});
  if (extreme_caps) {
    cases.clear();
    for (const auto d : {128U, 256U, 512U})
      for (const auto rows : {1U, 9U})
        for (const float cap :
             {1e-6F, 1e7F, 1e8F, 1e38F, std::numeric_limits<float>::max(),
              std::numeric_limits<float>::min(), std::numeric_limits<float>::denorm_min()})
          cases.push_back({d, rows, 10, 2, 2, cap});
  }
  for (const auto test : cases) {
    const auto [d, rows, heads, kv, owners, cap] = test;
    SCOPED_TRACE(std::format("D{} R{} H{} KV{} C{} cap{}", d, rows, heads, kv, owners, cap));
    const bool qualified =
        (d == 256 && heads == 8 && kv == 4) || (d == 512 && heads == 32 && kv == 4);
    const std::string_view recipe =
        qualified ? kg::kFlashAttnOwnersName : kg::kFlashAttnOwnersCommonName;
    constexpr std::uint64_t cells = 512;
    const auto mask_rows = (rows + 31) / 32 * 32;
    ir::Builder b;
    // The explicit-port graph owns these allocations; logical attention
    // owners are the independent root operands, not token segment metadata.
    b.SetOwner(0);
    const auto q_input = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({d, heads, rows, owners})));
    const auto query = b.Permute(q_input, {0, 2, 1, 3});
    const auto mask =
        b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({cells, mask_rows, 1, owners})));
    std::vector<ir::TensorId> sources{query, mask}, parents;
    for (std::uint64_t n = 0; n < 2 * owners; ++n) {
      const auto parent = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({d, kv, cells + 1, 1})));
      parents.push_back(parent);
      const auto view = b.View(parent, ir::ShapeOf({d, kv, cells, 1}), b.tensor(parent).nb,
                               d * kv * sizeof(ggml_fp16_t));
      sources.push_back(b.Permute(view, {0, 2, 1, 3}));
    }
    const auto output =
        b.Fused(ir::FusedKind::kOwnerAttention, sources,
                ir::OwnerAttnParams{.attn = {.scale = 1, .softcap = cap},
                                    .owners = static_cast<std::uint32_t>(owners),
                                    .cohort = static_cast<std::uint32_t>(owners)})[0];
    b.Output(output);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    const std::vector<ir::TensorId> staged(graph->inputs().begin(), graph->inputs().end());
    auto plan = pl::Plan(graph->Clone(), registry, {.device_class = "owner-test", .arch = arch}, {},
                         {.staged = staged,
                          .written = kg::WrittenBytes,
                          .within = kg::WithinRoot,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_EQ(plan->steps.size(), 1U);
    ASSERT_EQ(registry.at(plan->steps[0].implementation).name, recipe);
    const co::GraphBuildIO io{
        .graph = *graph, .inputs = graph->inputs(), .outputs = graph->outputs(), .weights = {}};
    kn::Addresses addresses{};
    addresses.activation_alignment = 256;
    const auto choices = kg::DeviceChoicesOf(launch());
    auto measured = kg::LowerStep({*plan, io, addresses}, registry, choices);
    ASSERT_TRUE(measured) << measured.error().detail;
    addresses.activation_bytes = std::max(plan->placement.extent, measured->extent);
    addresses.activations = Allocate(addresses.activation_bytes);
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, choices);
    ASSERT_TRUE(lowered) << lowered.error().detail;
    ASSERT_EQ(lowered->plan.steps.size(), 1U);
    ASSERT_EQ(lowered->plan.steps[0].implementation, recipe);
    auto* node = lowered->plan.steps[0].nodes[0];
    auto inputs = kg::FlashAttnOwnersCommonFromNode(node);
    ASSERT_TRUE(inputs) << inputs.error().detail;
    EXPECT_EQ(std::bit_cast<std::uint32_t>(inputs->logit_softcap),
              std::bit_cast<std::uint32_t>(cap));
    ASSERT_NE(inputs->k[0]->view_src, nullptr);
    ASSERT_NE(inputs->v[0]->view_src, nullptr);
    auto geometry = kg::PlanFlashAttnOwnersCommon(launch(), *inputs);
    ASSERT_TRUE(geometry) << geometry.error().detail;
    EXPECT_EQ(geometry->gqa, heads / kv);
    const auto sd = static_cast<std::int64_t>(d);
    const auto srows = static_cast<std::int64_t>(rows);
    const auto sheads = static_cast<std::int64_t>(heads);
    const auto skv = static_cast<std::int64_t>(kv);
    const int expected_group =
        kg::OwnerCommonGroupedDecode(sd, sd, srows, sheads, skv, cap)              ? 8
        : kg::OwnerCommonGrouped4Decode(sd, sd, srows, sheads, skv, cap)           ? 4
        : kg::OwnerCommonGrouped2Decode(sd, sd, srows, sheads, skv, cap)           ? 2
        : ((sd == 256 || sd == 512) && srows == 1 && skv > 0 && sheads == skv * 2) ? 2
                                                                                   : 1;
    EXPECT_EQ(geometry->group, expected_group);
    if (expected_group == 8 && (sd == 256 || sd == 512)) {
      const int expected_columns = srows == 1 ? 1 : kg::OwnerCommonGrouped8Columns(srows);
      EXPECT_EQ(geometry->columns, expected_columns);
    } else if (expected_group == 4) {
      const int expected_columns =
          (sd == 256 || sd == 512) && srows == 1 ? 1 : kg::OwnerCommonGrouped4Columns(srows);
      EXPECT_EQ(geometry->columns, expected_columns);
    } else if (expected_group == 2 && srows >= 2) {
      EXPECT_EQ(geometry->columns, kg::OwnerCommonGrouped2Columns(srows));
    }
    auto scratch = kg::PlanScratch(launch(), lowered->plan);
    ASSERT_TRUE(scratch) << scratch.error().detail;
    if (!qualified) EXPECT_EQ(*scratch, geometry->scratch);
    if (rows == 513) EXPECT_GT(*scratch, 256U);
    const auto workspace = Allocate(*scratch);
    auto paid = LaunchContext::Create(0, *execution_, stream_,
                                      {.base = workspace, .size = Bytes(*scratch)});
    auto short_paid = LaunchContext::Create(0, *execution_, stream_,
                                            {.base = workspace, .size = Bytes(*scratch - 1)});
    ASSERT_TRUE(paid && short_paid);
    auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
    ASSERT_TRUE(bound) << bound.error().detail;
    EXPECT_EQ(FailedCode(bound->Run(**short_paid)), KernelError::kRejected);
    EXPECT_FALSE((*short_paid)->faulted());
    const auto run = [&](LaunchContext& context) { return bound->Run(context); };
    auto captured = (*paid)->Capture(run);
    ASSERT_TRUE(captured) << captured.error().detail;
    std::cout << std::format(
        "owner geometry D{} R{} H{} KV{} C{} cap{} blocks{} tiles{} kv_tiles{} scratch{}\n", d,
        rows, heads, kv, owners, cap, geometry->blocks, geometry->tiles, geometry->kv_tiles,
        *scratch);
    const auto visible_cells = [&](std::uint64_t o, std::uint64_t r, int pass) {
      if (extreme_caps && pass == 0) return std::uint64_t{2};
      if (pass >= 2) return cells - static_cast<std::uint64_t>(pass - 2) * 17 - o - r % 7;
      return 9 + o + r % 7 + static_cast<std::uint64_t>(pass) * 4;
    };
    std::vector<float> previous;
    const int passes = extreme_caps || cap == 2.75F ? 4 : 2;
    for (int pass = 0; pass < passes; ++pass) {
      auto qdata =
          Normal(7310 + static_cast<std::uint64_t>(pass), d * heads * rows * owners, 0.25F);
      std::vector<std::vector<ggml_fp16_t>> cache;
      for (std::size_t n = 0; n < parents.size(); ++n)
        cache.push_back(Halves(
            Normal(7320 + n + static_cast<std::uint64_t>(pass) * 31, d * kv * (cells + 1), 0.25F)));
      if (extreme_caps && pass == 0) {
        std::ranges::fill(qdata, 0.0F);
        for (std::size_t i = 0; i < qdata.size(); i += d) qdata[i] = 1.0F;
        for (std::size_t n = 0; n < cache.size(); ++n) {
          std::ranges::fill(cache[n], ggml_fp16_t{0});
          for (std::uint64_t h = 0; h < kv; ++h) {
            if (n < owners)
              cache[n][(kv + h) * d] = ggml_fp32_to_fp16(1.0F);
            else
              for (std::uint64_t i = 0; i < d; ++i) {
                cache[n][(kv + h) * d + i] = ggml_fp32_to_fp16(2.0F);
                cache[n][(2 * kv + h) * d + i] = ggml_fp16_t{0};
              }
          }
        }
      }
      std::vector<ggml_fp16_t> masks(cells * mask_rows * owners, ggml_fp32_to_fp16(-INFINITY));
      for (std::uint64_t o = 0; o < owners; ++o)
        for (std::uint64_t r = 0; r < rows; ++r)
          std::fill_n(masks.begin() + static_cast<std::ptrdiff_t>((o * mask_rows + r) * cells),
                      visible_cells(o, r, pass), ggml_fp16_t{0});
      const auto upload = [&](ir::TensorId tensor, auto& data) {
        const auto at = std::ranges::find(lowered->inputs, tensor, &kn::InputSlot::tensor);
        ASSERT_NE(at, lowered->inputs.end());
        ASSERT_EQ(at->bytes, data.size() * sizeof(data[0]));
        ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(at->device_address), data.data(), at->bytes,
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
      };
      upload(q_input, qdata);
      upload(mask, masks);
      for (std::size_t n = 0; n < parents.size(); ++n) upload(parents[n], cache[n]);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_TRUE(run(**paid));
      const auto eager = Download(node);
      std::vector<double> want(eager.size(), 0);
      for (std::uint64_t o = 0; o < owners; ++o)
        for (std::uint64_t r = 0; r < rows; ++r)
          for (std::uint64_t h = 0; h < heads; ++h) {
            const auto visible = visible_cells(o, r, pass);
            std::vector<double> logits(visible);
            const auto qoff = ((o * rows + r) * heads + h) * d;
            for (std::uint64_t cell = 0; cell < visible; ++cell) {
              const auto off = ((cell + 1) * kv + h / (heads / kv)) * d;
              double dot = 0;
              for (std::uint64_t i = 0; i < d; ++i)
                dot += static_cast<double>(qdata[qoff + i]) * ggml_fp16_to_fp32(cache[o][off + i]);
              logits[cell] = cap == 0 ? dot : cap * std::tanh(dot / cap);
            }
            const double maximum = *std::ranges::max_element(logits);
            double sum = 0;
            for (auto& value : logits) {
              value = std::exp(value - maximum);
              sum += value;
            }
            for (std::uint64_t cell = 0; cell < visible; ++cell) {
              const auto off = ((cell + 1) * kv + h / (heads / kv)) * d;
              for (std::uint64_t i = 0; i < d; ++i)
                want[qoff + i] +=
                    logits[cell] / sum * ggml_fp16_to_fp32(cache[owners + o][off + i]);
            }
          }
      ExpectNmse(eager, want, kFlashAttnNmse, "selected owner common MMA FP64 oracle");
      ASSERT_TRUE(std::ranges::all_of(eager, [](float x) { return std::isfinite(x); }));
      ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(workspace), 0xFF, *scratch), cudaSuccess);
      ASSERT_EQ(cudaMemset(node->data, 0xFF, ggml_nbytes(node)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_TRUE((*paid)->Launch(*captured));
      const auto replay = Download(node);
      EXPECT_EQ(replay, eager);
      ExpectNmse(replay, want, kFlashAttnNmse, "poisoned changed-input owner capture FP64 oracle");
      if (pass) EXPECT_NE(previous, replay);
      previous = replay;
      EXPECT_LE((*paid)->scratch_peak().value(), *scratch);
    }
    // Metadata refusals must not execute and must leave the paid context usable.
    auto bad = *inputs;
    ggml_tensor fake = *inputs->q;
    fake.ne[1] = std::numeric_limits<std::int64_t>::max();
    bad.q = &fake;
    EXPECT_FALSE(kg::CheckFlashAttnOwnersCommon(bad));
    fake = *inputs->q;
    fake.data = static_cast<std::byte*>(fake.data) + 16;
    EXPECT_FALSE(kg::CheckFlashAttnOwnersCommon(bad));
    fake = *inputs->q;
    fake.nb[0] += 16;  // D is observable even for singleton head/row cases.
    EXPECT_FALSE(kg::CheckFlashAttnOwnersCommon(bad));
    if (heads == 1) {
      fake = *inputs->q;
      fake.nb[2] += 16;
      EXPECT_TRUE(kg::CheckFlashAttnOwnersCommon(bad));  // singleton stride is unobserved
    }
    fake = *inputs->q;
    fake.view_src = &fake;
    EXPECT_FALSE(kg::CheckFlashAttnOwnersCommon(bad));
    bad = *inputs;
    fake = *inputs->k[0];
    ggml_tensor short_parent = *fake.view_src;
    std::fill(std::begin(short_parent.ne), std::end(short_parent.ne), 1);
    fake.view_src = &short_parent;
    bad.k[0] = &fake;
    EXPECT_FALSE(kg::CheckFlashAttnOwnersCommon(bad));
    fake = *inputs->k[0];
    fake.data = reinterpret_cast<void*>(std::numeric_limits<std::uintptr_t>::max() - 15);
    bad.k[0] = &fake;
    EXPECT_FALSE(kg::CheckFlashAttnOwnersCommon(bad));
    bad = *inputs;
    if (owners > 1) {
      bad.k[1] = bad.k[0];
      EXPECT_FALSE(kg::CheckFlashAttnOwnersCommon(bad));
    }
    bad = *inputs;
    fake = *inputs->output;
    fake.data = inputs->q->data;
    bad.output = &fake;
    EXPECT_FALSE(kg::CheckFlashAttnOwnersCommon(bad));
    for (const float cap_bad : {-1.0F, INFINITY, NAN}) {
      bad = *inputs;
      bad.logit_softcap = cap_bad;
      EXPECT_FALSE(kg::CheckFlashAttnOwnersCommon(bad));
    }
    for (const std::uint32_t bad_owners : {0U, 5U, 64U}) {
      bad = *inputs;
      bad.owner_count = bad_owners;
      EXPECT_FALSE(kg::CheckFlashAttnOwnersCommon(bad));
    }
    ASSERT_TRUE(run(**paid));
    Finish();
  }
}

TEST(GgmlExtOpsCheckTest, CheckFlashAttnOwnersCommonRejectsOutOfRangeOwnerCount) {
  ggml_tensor dummy{};
  kg::FlashAttnOwners bad{};
  bad.q = &dummy;
  bad.mask = &dummy;
  bad.output = &dummy;
  bad.k[0] = &dummy;
  bad.v[0] = &dummy;
  for (const std::uint32_t bad_owners : {0U, 5U, 1024U}) {
    bad.owner_count = bad_owners;
    EXPECT_FALSE(kg::CheckFlashAttnOwnersCommon(bad)) << bad_owners;
  }
}

TEST_F(GgmlExtOpsTest, CommonOwnerAttentionSelectedValuesViewsAndReplay) {
  RunCommonOwnerAttention(false);
}
TEST_F(GgmlExtOpsTest, CommonOwnerAttentionExtremeSoftcapValuesAndReplay) {
  RunCommonOwnerAttention(true);
}

void GgmlExtOpsTest::RunRuntimeOwnerAttention() {
  const auto registry = llmp::execution::Registry::Create(kg::Implementations()).value();
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  struct Case {
    std::uint64_t kd, vd, rows, heads, kv, owners, cells;
    float cap;
  };
  const std::vector<Case> cases{
      {48, 48, 1, 4, 2, 2, 256, 0.0F}, {72, 72, 3, 4, 2, 2, 256, 0.0F},
      {96, 64, 2, 4, 2, 3, 256, 0.0F}, {64, 64, 1, 4, 2, 2, 256, 15.0F},
      {64, 64, 1, 4, 2, 2, 300, 0.0F},
  };
  for (const auto& test : cases) {
    const auto [kd, vd, rows, heads, kv, owners, cells, cap] = test;
    SCOPED_TRACE(std::format("kd{} vd{} rows{} heads{} kv{} owners{} cells{} cap{}", kd, vd, rows,
                             heads, kv, owners, cells, cap));
    const auto mask_rows = (rows + 31) / 32 * 32;
    ir::Builder b;
    b.SetOwner(0);
    const auto q_input = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kd, heads, rows, owners})));
    const auto query = b.Permute(q_input, {0, 2, 1, 3});
    const auto mask =
        b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({cells, mask_rows, 1, owners})));
    std::vector<ir::TensorId> sources{query, mask}, k_parents, v_parents;
    for (std::uint64_t o = 0; o < owners; ++o) {
      const auto kp = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kd, kv, cells + 1, 1})));
      k_parents.push_back(kp);
      const auto kview = b.View(kp, ir::ShapeOf({kd, kv, cells, 1}), b.tensor(kp).nb,
                                kd * kv * sizeof(ggml_fp16_t));
      sources.push_back(b.Permute(kview, {0, 2, 1, 3}));
    }
    for (std::uint64_t o = 0; o < owners; ++o) {
      const auto vp = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({vd, kv, cells + 1, 1})));
      v_parents.push_back(vp);
      const auto vview = b.View(vp, ir::ShapeOf({vd, kv, cells, 1}), b.tensor(vp).nb,
                                vd * kv * sizeof(ggml_fp16_t));
      sources.push_back(b.Permute(vview, {0, 2, 1, 3}));
    }
    const auto output =
        b.Fused(ir::FusedKind::kOwnerAttention, sources,
                ir::OwnerAttnParams{.attn = {.scale = 1.0F, .softcap = cap},
                                    .owners = static_cast<std::uint32_t>(owners),
                                    .cohort = static_cast<std::uint32_t>(owners)})[0];
    b.Output(output);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    const std::vector<ir::TensorId> staged(graph->inputs().begin(), graph->inputs().end());
    auto plan = pl::Plan(graph->Clone(), registry, {.device_class = "owner-test", .arch = arch}, {},
                         {.staged = staged,
                          .written = kg::WrittenBytes,
                          .within = kg::WithinRoot,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_EQ(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, kg::kFlashAttnOwnersCommonName);
    const co::GraphBuildIO io{
        .graph = *graph, .inputs = graph->inputs(), .outputs = graph->outputs(), .weights = {}};
    kn::Addresses addresses{};
    addresses.activation_alignment = 256;
    const auto choices = kg::DeviceChoicesOf(launch());
    auto measured = kg::LowerStep({*plan, io, addresses}, registry, choices);
    ASSERT_TRUE(measured) << measured.error().detail;
    addresses.activation_bytes = std::max(plan->placement.extent, measured->extent);
    addresses.activations = Allocate(addresses.activation_bytes);
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, choices);
    ASSERT_TRUE(lowered) << lowered.error().detail;
    ASSERT_EQ(lowered->plan.steps.size(), 1U);
    EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kFlashAttnOwnersCommonName);
    auto* node = lowered->plan.steps[0].nodes[0];
    auto inputs = kg::FlashAttnOwnersCommonFromNode(node);
    ASSERT_TRUE(inputs) << inputs.error().detail;
    auto scratch = kg::PlanScratch(launch(), lowered->plan);
    ASSERT_TRUE(scratch) << scratch.error().detail;
    EXPECT_EQ(*scratch, 0U);
    const auto workspace = Allocate(std::max<std::uint64_t>(*scratch, 256U));
    auto paid =
        LaunchContext::Create(0, *execution_, stream_, {.base = workspace, .size = Bytes(256)});
    ASSERT_TRUE(paid);
    auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
    ASSERT_TRUE(bound) << bound.error().detail;
    const auto run = [&](LaunchContext& context) { return bound->Run(context); };
    auto captured = (*paid)->Capture(run);
    ASSERT_TRUE(captured) << captured.error().detail;

    for (int pass = 0; pass < 2; ++pass) {
      auto qdata =
          Normal(8100 + static_cast<std::uint64_t>(pass), kd * heads * rows * owners, 0.25F);
      std::vector<std::vector<ggml_fp16_t>> k_cache, v_cache;
      for (std::size_t n = 0; n < k_parents.size(); ++n)
        k_cache.push_back(Halves(Normal(8200 + n + static_cast<std::uint64_t>(pass) * 17,
                                        kd * kv * (cells + 1), 0.25F)));
      for (std::size_t n = 0; n < v_parents.size(); ++n)
        v_cache.push_back(Halves(Normal(8300 + n + static_cast<std::uint64_t>(pass) * 19,
                                        vd * kv * (cells + 1), 0.25F)));
      std::vector<ggml_fp16_t> masks(cells * mask_rows * owners, ggml_fp32_to_fp16(-INFINITY));
      for (std::uint64_t o = 0; o < owners; ++o)
        for (std::uint64_t r = 0; r < rows; ++r) {
          if (pass == 1 && o == 1 && r == 0) continue;
          const std::uint64_t vis = std::min<std::uint64_t>(
              cells, 16U + o * 10U + r * 5U + static_cast<std::uint64_t>(pass) * 7U);
          std::fill_n(masks.begin() + static_cast<std::ptrdiff_t>((o * mask_rows + r) * cells), vis,
                      ggml_fp16_t{0});
        }
      const auto upload = [&](ir::TensorId tensor, auto& data) {
        const auto at = std::ranges::find(lowered->inputs, tensor, &kn::InputSlot::tensor);
        ASSERT_NE(at, lowered->inputs.end());
        ASSERT_EQ(at->bytes, data.size() * sizeof(data[0]));
        ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(at->device_address), data.data(), at->bytes,
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
      };
      upload(q_input, qdata);
      upload(mask, masks);
      for (std::size_t n = 0; n < k_parents.size(); ++n) upload(k_parents[n], k_cache[n]);
      for (std::size_t n = 0; n < v_parents.size(); ++n) upload(v_parents[n], v_cache[n]);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_TRUE(run(**paid));
      const auto eager = Download(node);

      std::vector<double> want(eager.size(), 0.0);
      for (std::uint64_t o = 0; o < owners; ++o)
        for (std::uint64_t r = 0; r < rows; ++r)
          for (std::uint64_t h = 0; h < heads; ++h) {
            const auto kvh = h / (heads / kv);
            std::vector<double> logits(cells, 0.0);
            double max_logit = -INFINITY;
            for (std::uint64_t c = 0; c < cells; ++c) {
              const auto mask_v = ggml_fp16_to_fp32(masks[(o * mask_rows + r) * cells + c]);
              if (mask_v <= -10000.0F) {
                logits[c] = -INFINITY;
                continue;
              }
              double dot = 0.0;
              const auto qoff = ((o * rows + r) * heads + h) * kd;
              const auto koff = ((c + 1) * kv + kvh) * kd;
              for (std::uint64_t i = 0; i < kd; ++i) {
                dot += static_cast<double>(qdata[qoff + i]) *
                       static_cast<double>(ggml_fp16_to_fp32(k_cache[o][koff + i]));
              }
              dot *= (cap != 0.0F ? (1.0 / cap) : 1.0);
              if (cap != 0.0F) dot = cap * std::tanh(dot);
              dot += mask_v;
              logits[c] = dot;
              max_logit = std::max(max_logit, dot);
            }
            double sum = 0.0;
            if (std::isfinite(max_logit)) {
              for (std::uint64_t c = 0; c < cells; ++c) {
                if (logits[c] <= -10000.0F) {
                  logits[c] = 0.0;
                  continue;
                }
                logits[c] = std::exp(logits[c] - max_logit);
                sum += logits[c];
              }
            }
            const auto out_off = ((o * rows + r) * heads + h) * vd;
            if (sum == 0.0) continue;
            for (std::uint64_t c = 0; c < cells; ++c) {
              if (logits[c] == 0.0) continue;
              const auto voff = ((c + 1) * kv + kvh) * vd;
              for (std::uint64_t i = 0; i < vd; ++i) {
                want[out_off + i] += logits[c] / sum * ggml_fp16_to_fp32(v_cache[o][voff + i]);
              }
            }
          }

      for (std::size_t i = 0; i < eager.size(); ++i) {
        EXPECT_NEAR(eager[i], static_cast<float>(want[i]), 2e-3F);
      }
      ASSERT_EQ(cudaMemset(node->data, 0xFF, ggml_nbytes(node)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_TRUE((*paid)->Launch(*captured));
      const auto replay = Download(node);
      EXPECT_EQ(replay, eager);
    }
    Finish();
  }
}

void GgmlExtOpsTest::RunBoundedOwnerAttention() {
  const auto registry = llmp::execution::Registry::Create(kg::Implementations()).value();
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  struct Case {
    std::uint64_t kd, vd, rows, heads, kv, owners, cells;
    float cap;
    std::vector<std::uint64_t> kv_cells;
  };
  const std::vector<Case> cases{
      {128, 128, 1, 4, 2, 3, 1024, 0.0F, {512, 256, 768}},
      // Eight query heads a tile (32 heads over 2 KV heads, one row an owner; F3).
      {128, 128, 1, 32, 2, 3, 1024, 0.0F, {512, 256, 768}},
      {72, 64, 2, 4, 2, 3, 512, 0.0F, {192, 120, 300}},
  };
  for (const auto& test : cases) {
    const auto [kd, vd, rows, heads, kv, owners, cells, cap, kv_cells] = test;
    SCOPED_TRACE(std::format("bounded kd{} vd{} rows{} heads{} kv{} owners{} cells{}", kd, vd, rows,
                             heads, kv, owners, cells));
    const auto mask_rows = (rows + 31) / 32 * 32;
    ir::Builder b;
    b.SetOwner(0);
    const auto q_input = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kd, heads, rows, owners})));
    const auto query = b.Permute(q_input, {0, 2, 1, 3});
    const auto mask =
        b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({cells, mask_rows, 1, owners})));
    std::vector<ir::TensorId> sources{query, mask}, k_parents, v_parents;
    for (std::uint64_t o = 0; o < owners; ++o) {
      const auto kp = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kd, kv, kv_cells[o] + 1, 1})));
      k_parents.push_back(kp);
      const auto kview = b.View(kp, ir::ShapeOf({kd, kv, kv_cells[o], 1}), b.tensor(kp).nb,
                                kd * kv * sizeof(ggml_fp16_t));
      sources.push_back(b.Permute(kview, {0, 2, 1, 3}));
    }
    for (std::uint64_t o = 0; o < owners; ++o) {
      const auto vp = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({vd, kv, kv_cells[o] + 1, 1})));
      v_parents.push_back(vp);
      const auto vview = b.View(vp, ir::ShapeOf({vd, kv, kv_cells[o], 1}), b.tensor(vp).nb,
                                vd * kv * sizeof(ggml_fp16_t));
      sources.push_back(b.Permute(vview, {0, 2, 1, 3}));
    }
    const auto output =
        b.Fused(ir::FusedKind::kOwnerAttention, sources,
                ir::OwnerAttnParams{.attn = {.scale = 1.0F, .softcap = cap},
                                    .owners = static_cast<std::uint32_t>(owners),
                                    .cohort = static_cast<std::uint32_t>(owners)})[0];
    b.Output(output);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    const std::vector<ir::TensorId> staged(graph->inputs().begin(), graph->inputs().end());
    auto plan = pl::Plan(graph->Clone(), registry, {.device_class = "owner-test", .arch = arch}, {},
                         {.staged = staged,
                          .written = kg::WrittenBytes,
                          .within = kg::WithinRoot,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_EQ(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, kg::kFlashAttnOwnersCommonName);
    const co::GraphBuildIO io{
        .graph = *graph, .inputs = graph->inputs(), .outputs = graph->outputs(), .weights = {}};
    kn::Addresses addresses{};
    addresses.activation_alignment = 256;
    const auto choices = kg::DeviceChoicesOf(launch());
    auto measured = kg::LowerStep({*plan, io, addresses}, registry, choices);
    ASSERT_TRUE(measured) << measured.error().detail;
    addresses.activation_bytes = std::max(plan->placement.extent, measured->extent);
    addresses.activations = Allocate(addresses.activation_bytes);
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, choices);
    ASSERT_TRUE(lowered) << lowered.error().detail;
    ASSERT_EQ(lowered->plan.steps.size(), 1U);
    EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kFlashAttnOwnersCommonName);
    auto* node = lowered->plan.steps[0].nodes[0];
    auto inputs = kg::FlashAttnOwnersCommonFromNode(node);
    ASSERT_TRUE(inputs) << inputs.error().detail;
    EXPECT_TRUE(inputs->bounded_roots);
    auto scratch = kg::PlanScratch(launch(), lowered->plan);
    ASSERT_TRUE(scratch) << scratch.error().detail;
    const auto workspace = Allocate(std::max<std::uint64_t>(*scratch, 256U));
    auto paid = LaunchContext::Create(
        0, *execution_, stream_,
        {.base = workspace, .size = Bytes(std::max<std::uint64_t>(*scratch, 256U))});
    ASSERT_TRUE(paid);
    auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
    ASSERT_TRUE(bound) << bound.error().detail;
    const auto run = [&](LaunchContext& context) { return bound->Run(context); };
    auto captured = (*paid)->Capture(run);
    ASSERT_TRUE(captured) << captured.error().detail;

    for (int pass = 0; pass < 2; ++pass) {
      auto qdata =
          Normal(8400 + static_cast<std::uint64_t>(pass), kd * heads * rows * owners, 0.25F);
      std::vector<std::vector<ggml_fp16_t>> k_cache, v_cache;
      for (std::size_t n = 0; n < k_parents.size(); ++n)
        k_cache.push_back(Halves(Normal(8500 + n + static_cast<std::uint64_t>(pass) * 17,
                                        kd * kv * (kv_cells[n] + 1), 0.25F)));
      for (std::size_t n = 0; n < v_parents.size(); ++n)
        v_cache.push_back(Halves(Normal(8600 + n + static_cast<std::uint64_t>(pass) * 19,
                                        vd * kv * (kv_cells[n] + 1), 0.25F)));
      std::vector<ggml_fp16_t> masks(cells * mask_rows * owners, ggml_fp32_to_fp16(-INFINITY));
      for (std::uint64_t o = 0; o < owners; ++o)
        for (std::uint64_t r = 0; r < rows; ++r) {
          const std::uint64_t vis = std::min<std::uint64_t>(
              kv_cells[o], 20U + o * 10U + r * 5U + static_cast<std::uint64_t>(pass) * 7U);
          std::fill_n(masks.begin() + static_cast<std::ptrdiff_t>((o * mask_rows + r) * cells), vis,
                      ggml_fp16_t{0});
        }
      const auto upload = [&](ir::TensorId tensor, auto& data) {
        const auto at = std::ranges::find(lowered->inputs, tensor, &kn::InputSlot::tensor);
        ASSERT_NE(at, lowered->inputs.end());
        ASSERT_EQ(at->bytes, data.size() * sizeof(data[0]));
        ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(at->device_address), data.data(), at->bytes,
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
      };
      upload(q_input, qdata);
      upload(mask, masks);
      for (std::size_t n = 0; n < k_parents.size(); ++n) upload(k_parents[n], k_cache[n]);
      for (std::size_t n = 0; n < v_parents.size(); ++n) upload(v_parents[n], v_cache[n]);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_TRUE(run(**paid));
      const auto eager = Download(node);

      std::vector<double> want(eager.size(), 0.0);
      for (std::uint64_t o = 0; o < owners; ++o)
        for (std::uint64_t r = 0; r < rows; ++r)
          for (std::uint64_t h = 0; h < heads; ++h) {
            const auto kvh = h / (heads / kv);
            std::vector<double> logits(cells, 0.0);
            double max_logit = -INFINITY;
            for (std::uint64_t c = 0; c < kv_cells[o]; ++c) {
              const auto mask_v = ggml_fp16_to_fp32(masks[(o * mask_rows + r) * cells + c]);
              if (mask_v <= -10000.0F) {
                logits[c] = -INFINITY;
                continue;
              }
              double dot = 0.0;
              const auto qoff = ((o * rows + r) * heads + h) * kd;
              const auto koff = ((c + 1) * kv + kvh) * kd;
              for (std::uint64_t i = 0; i < kd; ++i) {
                dot += static_cast<double>(qdata[qoff + i]) *
                       static_cast<double>(ggml_fp16_to_fp32(k_cache[o][koff + i]));
              }
              dot *= (cap != 0.0F ? (1.0 / cap) : 1.0);
              if (cap != 0.0F) dot = cap * std::tanh(dot);
              dot += mask_v;
              logits[c] = dot;
              max_logit = std::max(max_logit, dot);
            }
            double sum = 0.0;
            if (std::isfinite(max_logit)) {
              for (std::uint64_t c = 0; c < kv_cells[o]; ++c) {
                if (logits[c] <= -10000.0F) {
                  logits[c] = 0.0;
                  continue;
                }
                logits[c] = std::exp(logits[c] - max_logit);
                sum += logits[c];
              }
            }
            const auto out_off = ((o * rows + r) * heads + h) * vd;
            if (sum == 0.0) continue;
            for (std::uint64_t c = 0; c < kv_cells[o]; ++c) {
              if (logits[c] == 0.0) continue;
              const auto voff = ((c + 1) * kv + kvh) * vd;
              for (std::uint64_t i = 0; i < vd; ++i) {
                want[out_off + i] += logits[c] / sum * ggml_fp16_to_fp32(v_cache[o][voff + i]);
              }
            }
          }

      for (std::size_t i = 0; i < eager.size(); ++i) {
        EXPECT_NEAR(eager[i], static_cast<float>(want[i]), 2e-3F);
      }
      ASSERT_EQ(cudaMemset(node->data, 0xFF, ggml_nbytes(node)), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_TRUE((*paid)->Launch(*captured));
      const auto replay = Download(node);
      EXPECT_EQ(replay, eager);
    }
    Finish();
  }
}

void GgmlExtOpsTest::RunMultiCarrierCohortAttention() {
  const auto registry = llmp::execution::Registry::Create(kg::Implementations()).value();
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  for (const std::uint32_t cohort : {6U, 9U}) {
    SCOPED_TRACE(std::format("cohort{}", cohort));
    constexpr std::uint64_t d = 64, rows = 1, heads = 2, kv = 2, cells = 256;
    const auto mask_rows = (rows + 31) / 32 * 32;
    ir::Builder b;
    b.SetOwner(0);
    const auto q_input = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({d, heads, rows, cohort})));
    b.Keep(q_input);
    const auto query = b.Permute(q_input, {0, 2, 1, 3});
    const auto mask =
        b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({cells, mask_rows, 1, cohort})));
    b.Keep(mask);
    std::vector<ir::TensorId> k_parents, v_parents;
    for (std::uint64_t o = 0; o < cohort; ++o) {
      const auto kp = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({d, kv, cells + 1, 1})));
      b.Keep(kp);
      k_parents.push_back(kp);
      const auto vp = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({d, kv, cells + 1, 1})));
      b.Keep(vp);
      v_parents.push_back(vp);
    }
    const std::uint32_t expected_carriers = (cohort + 3) / 4;
    std::vector<ir::TensorId> carrier_outputs;
    for (std::uint32_t c = 0; c < expected_carriers; ++c) {
      const std::uint32_t first = c * 4;
      const std::uint32_t active = std::min(4U, cohort - first);
      const auto qn = b.tensor(query).nb;
      const auto q = b.View(query, ir::ShapeOf({d, rows, heads, active}), qn, first * qn[3]);
      const auto mn = b.tensor(mask).nb;
      const auto m = b.View(mask, ir::ShapeOf({cells, mask_rows, 1, active}), mn, first * mn[3]);
      std::vector<ir::TensorId> sources{q, m};
      for (std::uint32_t o = first; o < first + active; ++o) {
        const auto kview = b.View(k_parents[o], ir::ShapeOf({d, kv, cells, 1}),
                                  b.tensor(k_parents[o]).nb, d * kv * sizeof(ggml_fp16_t));
        sources.push_back(b.Permute(kview, {0, 2, 1, 3}));
      }
      for (std::uint32_t o = first; o < first + active; ++o) {
        const auto vview = b.View(v_parents[o], ir::ShapeOf({d, kv, cells, 1}),
                                  b.tensor(v_parents[o]).nb, d * kv * sizeof(ggml_fp16_t));
        sources.push_back(b.Permute(vview, {0, 2, 1, 3}));
      }
      const auto output = b.Fused(
          ir::FusedKind::kOwnerAttention, sources,
          ir::OwnerAttnParams{
              .attn = {.scale = 1.0F}, .owners = active, .cohort = cohort, .offset = first})[0];
      carrier_outputs.push_back(output);
      b.Output(output);
    }
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    const std::vector<ir::TensorId> staged(graph->inputs().begin(), graph->inputs().end());
    auto plan = pl::Plan(graph->Clone(), registry, {.device_class = "owner-test", .arch = arch}, {},
                         {.staged = staged,
                          .written = kg::WrittenBytes,
                          .within = kg::WithinRoot,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_EQ(plan->steps.size(), expected_carriers);
    for (std::size_t i = 0; i < expected_carriers; ++i) {
      EXPECT_EQ(registry.at(plan->steps[i].implementation).name, kg::kFlashAttnOwnersCommonName);
    }

    const co::GraphBuildIO io{
        .graph = *graph, .inputs = graph->inputs(), .outputs = graph->outputs(), .weights = {}};
    kn::Addresses addresses{};
    addresses.activation_alignment = 256;
    const auto choices = kg::DeviceChoicesOf(launch());
    auto measured = kg::LowerStep({*plan, io, addresses}, registry, choices);
    ASSERT_TRUE(measured) << measured.error().detail;
    addresses.activation_bytes = std::max(plan->placement.extent, measured->extent);
    addresses.activations = Allocate(addresses.activation_bytes);
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, choices);
    ASSERT_TRUE(lowered) << lowered.error().detail;
    ASSERT_EQ(lowered->plan.steps.size(), expected_carriers);
    for (std::uint32_t c = 0; c < expected_carriers; ++c) {
      auto* node = lowered->plan.steps[c].nodes[0];
      auto inputs = kg::FlashAttnOwnersCommonFromNode(node);
      ASSERT_TRUE(inputs) << inputs.error().detail;
      EXPECT_EQ(inputs->logical_cohort, cohort);
      EXPECT_EQ(inputs->owner_offset, c * 4);
      EXPECT_EQ(inputs->owner_count, std::min(4U, cohort - c * 4));
    }

    auto scratch = kg::PlanScratch(launch(), lowered->plan);
    ASSERT_TRUE(scratch) << scratch.error().detail;
    const auto workspace = Allocate(std::max<std::uint64_t>(*scratch, 256U));
    auto paid = LaunchContext::Create(
        0, *execution_, stream_,
        {.base = workspace, .size = Bytes(std::max<std::uint64_t>(*scratch, 256U))});
    ASSERT_TRUE(paid);
    auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
    ASSERT_TRUE(bound) << bound.error().detail;
    const auto run = [&](LaunchContext& context) { return bound->Run(context); };
    auto captured = (*paid)->Capture(run);
    ASSERT_TRUE(captured) << captured.error().detail;

    auto qdata = Normal(8700, d * heads * rows * cohort, 0.25F);
    std::vector<std::vector<ggml_fp16_t>> k_cache, v_cache;
    for (std::size_t n = 0; n < cohort; ++n)
      k_cache.push_back(Halves(Normal(8800 + n, d * kv * (cells + 1), 0.25F)));
    for (std::size_t n = 0; n < cohort; ++n)
      v_cache.push_back(Halves(Normal(8900 + n, d * kv * (cells + 1), 0.25F)));
    std::vector<ggml_fp16_t> masks(cells * mask_rows * cohort, ggml_fp32_to_fp16(-INFINITY));
    for (std::uint64_t o = 0; o < cohort; ++o) {
      for (std::uint64_t r = 0; r < rows; ++r) {
        const std::uint64_t vis = std::min<std::uint64_t>(cells, 32U + o * 16U + r * 8U);
        std::fill_n(masks.begin() + static_cast<std::ptrdiff_t>((o * mask_rows + r) * cells), vis,
                    ggml_fp16_t{0});
      }
    }

    const auto upload = [&](ir::TensorId tensor, auto& data) {
      const auto at = std::ranges::find(lowered->inputs, tensor, &kn::InputSlot::tensor);
      ASSERT_NE(at, lowered->inputs.end());
      ASSERT_EQ(at->bytes, data.size() * sizeof(data[0]));
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(at->device_address), data.data(), at->bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    };
    upload(q_input, qdata);
    upload(mask, masks);
    for (std::size_t n = 0; n < cohort; ++n) {
      upload(k_parents[n], k_cache[n]);
      upload(v_parents[n], v_cache[n]);
    }

    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_TRUE(run(**paid));

    std::vector<std::vector<float>> eager_outputs;
    for (std::uint32_t c = 0; c < expected_carriers; ++c) {
      const std::uint32_t first = c * 4;
      const std::uint32_t active = std::min(4U, cohort - first);
      auto* node = lowered->plan.steps[c].nodes[0];
      const auto eager = Download(node);
      eager_outputs.push_back(eager);

      std::vector<double> want(eager.size(), 0.0);
      for (std::uint64_t loc = 0; loc < active; ++loc) {
        const std::uint64_t o = first + loc;
        for (std::uint64_t r = 0; r < rows; ++r) {
          for (std::uint64_t h = 0; h < heads; ++h) {
            const auto kvh = h / (heads / kv);
            std::vector<double> logits(cells, 0.0);
            double max_logit = -INFINITY;
            for (std::uint64_t cell = 0; cell < cells; ++cell) {
              const auto mask_v = ggml_fp16_to_fp32(masks[(o * mask_rows + r) * cells + cell]);
              if (mask_v <= -10000.0F) {
                logits[cell] = -INFINITY;
                continue;
              }
              double dot = 0.0;
              const auto qoff = ((o * rows + r) * heads + h) * d;
              const auto koff = ((cell + 1) * kv + kvh) * d;
              for (std::uint64_t i = 0; i < d; ++i) {
                dot += static_cast<double>(qdata[qoff + i]) *
                       static_cast<double>(ggml_fp16_to_fp32(k_cache[o][koff + i]));
              }
              dot += mask_v;
              logits[cell] = dot;
              max_logit = std::max(max_logit, dot);
            }
            double sum = 0.0;
            if (std::isfinite(max_logit)) {
              for (std::uint64_t cell = 0; cell < cells; ++cell) {
                if (logits[cell] <= -10000.0F) {
                  logits[cell] = 0.0;
                  continue;
                }
                logits[cell] = std::exp(logits[cell] - max_logit);
                sum += logits[cell];
              }
            }
            const auto out_off = ((loc * rows + r) * heads + h) * d;
            if (sum == 0.0) continue;
            for (std::uint64_t cell = 0; cell < cells; ++cell) {
              if (logits[cell] == 0.0) continue;
              const auto voff = ((cell + 1) * kv + kvh) * d;
              for (std::uint64_t i = 0; i < d; ++i) {
                want[out_off + i] += logits[cell] / sum * ggml_fp16_to_fp32(v_cache[o][voff + i]);
              }
            }
          }
        }
      }

      for (std::size_t i = 0; i < eager.size(); ++i) {
        EXPECT_NEAR(eager[i], static_cast<float>(want[i]), 2e-3F);
      }
    }

    for (std::uint32_t c = 0; c < expected_carriers; ++c) {
      auto* node = lowered->plan.steps[c].nodes[0];
      ASSERT_EQ(cudaMemset(node->data, 0x55, ggml_nbytes(node)), cudaSuccess);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_TRUE((*paid)->Launch(*captured));
    for (std::uint32_t c = 0; c < expected_carriers; ++c) {
      auto* node = lowered->plan.steps[c].nodes[0];
      const auto replay = Download(node);
      EXPECT_EQ(replay, eager_outputs[c]);
    }
    Finish();
  }
}

TEST_F(GgmlExtOpsTest, CommonOwnerAttentionRuntimeHeadValuesAndReplay) {
  RunRuntimeOwnerAttention();
}

TEST_F(GgmlExtOpsTest, CommonOwnerAttentionBoundedRootsValuesAndReplay) {
  RunBoundedOwnerAttention();
}

TEST_F(GgmlExtOpsTest, CommonOwnerAttentionMultiCarrierCohortEndToEndAndReplay) {
  RunMultiCarrierCohortAttention();
}

// Slice AttnSeg: the common owner recipe with a score scale other than 1
// (attention.dense's scale_scores, the dense decoders' decode), each owner
// one row at the end of its own cache read at its own width (bounded roots
// under the widest mask), planned, lowered and run as the owner_attention
// rewrite emits it, against a direct FP64 evaluation; a captured replay
// gives the same bits.
void GgmlExtOpsTest::RunScaledOwnerAttention(std::uint64_t d, std::uint64_t heads, std::uint64_t kv,
                                             std::span<const std::uint64_t> widths, float scale,
                                             std::string_view implementation) {
  const auto registry = llmp::execution::Registry::Create(kg::Implementations()).value();
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  const auto n = static_cast<std::uint32_t>(widths.size());
  const std::uint64_t cells = *std::ranges::max_element(widths), mask_rows = 32;
  SCOPED_TRACE(std::format("D{} {} over {}, {} owners to {} cells, scale {}", d, heads, kv, n,
                           cells, scale));
  ir::Builder b;
  b.SetOwner(0);
  const auto q_input = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({d, heads, 1, n})));
  const auto mask = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({cells, mask_rows, 1, n})));
  // Inputs kept, so no result takes their place between runs.
  b.Keep(q_input);
  b.Keep(mask);
  std::vector<ir::TensorId> sources{b.Permute(q_input, {0, 2, 1, 3}), mask};
  std::vector<ir::TensorId> k_in, v_in;
  for (const bool values : {false, true}) {
    for (std::uint32_t o = 0; o < n; ++o) {
      b.SetOwner(static_cast<std::uint8_t>(o));
      const auto t = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({d, kv, widths[o]})));
      b.Keep(t);
      (values ? v_in : k_in).push_back(t);
      sources.push_back(b.Permute(t, {0, 2, 1, 3}));
    }
  }
  b.SetJoined();
  const auto out =
      b.Fused(ir::FusedKind::kOwnerAttention, sources,
              ir::OwnerAttnParams{.attn = {.scale = scale, .accumulate = ir::Accumulate::kF32},
                                  .owners = n})[0];
  b.SetOwner(0);
  const auto zero = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({d, heads, 1, n})));
  b.Keep(zero);
  b.Output(b.Add(out, zero));
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  const std::vector<ir::TensorId> staged(graph->inputs().begin(), graph->inputs().end());
  auto plan = pl::Plan(graph->Clone(), registry, {.device_class = "owner-test", .arch = arch}, {},
                       {.staged = staged,
                        .written = kg::WrittenBytes,
                        .within = kg::WithinRoot,
                        .activation_alignment = 256,
                        .alignment_staged = staged});
  ASSERT_TRUE(plan) << plan.error().detail;
  ASSERT_TRUE(std::ranges::any_of(plan->steps, [&](const auto& step) {
    return registry.at(step.implementation).name == kg::kFlashAttnOwnersCommonName;
  }));
  const co::GraphBuildIO io{
      .graph = *graph, .inputs = graph->inputs(), .outputs = graph->outputs(), .weights = {}};
  kn::Addresses addresses{};
  addresses.activation_alignment = 256;
  const auto choices = kg::DeviceChoicesOf(launch());
  auto measured = kg::LowerStep({*plan, io, addresses}, registry, choices);
  ASSERT_TRUE(measured) << measured.error().detail;
  addresses.activation_bytes = std::max(plan->placement.extent, measured->extent);
  addresses.activations = Allocate(addresses.activation_bytes);
  auto lowered = kg::LowerStep({*plan, io, addresses}, registry, choices);
  ASSERT_TRUE(lowered) << lowered.error().detail;
  ggml_tensor* node = nullptr;
  for (const auto& step : lowered->plan.steps)
    for (auto* t : step.nodes)
      if (kg::FlashAttnOwnersCommonFromNode(t)) node = t;
  ASSERT_NE(node, nullptr);
  const auto inputs = kg::FlashAttnOwnersCommonFromNode(node);
  ASSERT_TRUE(inputs) << inputs.error().detail;
  EXPECT_EQ(inputs->scale, scale);
  auto plan_common = kg::PlanFlashAttnOwnersCommon(launch(), *inputs);
  ASSERT_TRUE(plan_common) << plan_common.error().detail;
  EXPECT_EQ(plan_common->columns == 1 && plan_common->group == 1 ? "runtime"
            : plan_common->group > 1                             ? "grouped"
                                                                 : "columns",
            implementation);
  auto scratch = kg::PlanScratch(launch(), lowered->plan);
  ASSERT_TRUE(scratch) << scratch.error().detail;
  const auto workspace = Allocate(std::max<std::uint64_t>(*scratch, 256U));
  auto paid = LaunchContext::Create(
      0, *execution_, stream_,
      {.base = workspace, .size = Bytes(std::max<std::uint64_t>(*scratch, 256U))});
  ASSERT_TRUE(paid);
  auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
  ASSERT_TRUE(bound) << bound.error().detail;
  const auto run = [&](LaunchContext& context) { return bound->Run(context); };

  const auto qdata = Normal(9100, d * heads * n, 1.0F);
  std::vector<std::vector<ggml_fp16_t>> k_cache, v_cache;
  for (std::uint32_t o = 0; o < n; ++o) {
    k_cache.push_back(Halves(Normal(9200 + o, d * kv * widths[o], 1.0F)));
    v_cache.push_back(Halves(Normal(9300 + o, d * kv * widths[o], 1.0F)));
  }
  // Owner o sees its first widths[o] - 7 * o - 1 cells (a decode row a
  // little short of its read's end).
  std::vector<std::uint64_t> seen(n);
  std::vector<ggml_fp16_t> masks(cells * mask_rows * n, ggml_fp32_to_fp16(-INFINITY));
  for (std::uint32_t o = 0; o < n; ++o) {
    seen[o] = widths[o] - (7 * o) - 1;
    std::fill_n(masks.begin() + static_cast<std::ptrdiff_t>(o * mask_rows * cells), seen[o],
                ggml_fp16_t{0});
  }
  const std::vector<float> zeros(d * heads * n, 0.0F);
  const auto upload = [&](ir::TensorId tensor, const auto& data) {
    const auto at = std::ranges::find(lowered->inputs, tensor, &kn::InputSlot::tensor);
    ASSERT_NE(at, lowered->inputs.end());
    ASSERT_EQ(at->bytes, data.size() * sizeof(data[0]));
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(at->device_address), data.data(), at->bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  };
  upload(q_input, qdata);
  upload(mask, masks);
  upload(zero, zeros);
  for (std::uint32_t o = 0; o < n; ++o) {
    upload(k_in[o], k_cache[o]);
    upload(v_in[o], v_cache[o]);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_TRUE(run(**paid));
  const auto eager = Download(node);
  ASSERT_EQ(eager.size(), d * heads * n);
  double worst = 0.0;
  for (std::uint32_t o = 0; o < n; ++o) {
    for (std::uint64_t h = 0; h < heads; ++h) {
      const auto kvh = h / (heads / kv);
      std::vector<double> p(seen[o]);
      double top = -INFINITY;
      for (std::uint64_t cell = 0; cell < seen[o]; ++cell) {
        double dot = 0.0;
        for (std::uint64_t i = 0; i < d; ++i)
          dot += static_cast<double>(qdata[((o * heads) + h) * d + i]) *
                 ggml_fp16_to_fp32(k_cache[o][((cell * kv) + kvh) * d + i]);
        p[cell] = dot * scale;
        top = std::max(top, p[cell]);
      }
      double sum = 0.0;
      for (double& x : p) sum += (x = std::exp(x - top));
      for (std::uint64_t i = 0; i < d; ++i) {
        double want = 0.0;
        for (std::uint64_t cell = 0; cell < seen[o]; ++cell)
          want += p[cell] / sum * ggml_fp16_to_fp32(v_cache[o][((cell * kv) + kvh) * d + i]);
        const double got = eager[((o * heads) + h) * d + i];
        ASSERT_TRUE(std::isfinite(got));
        worst = std::max(worst, std::abs(got - want));
      }
    }
  }
  // The existing owner tests' bound (F16 operands, F32 accumulation).
  EXPECT_LE(worst, 2e-3) << "worst error against FP64";
  const auto report = [&](const std::vector<float>& got, const char* what) {
    std::string per;
    for (std::uint32_t o = 0; o < n; ++o) {
      std::size_t diff = 0, zeros = 0;
      for (std::size_t i = o * d * heads; i < (o + 1) * d * heads; ++i) {
        diff += got[i] != eager[i];
        zeros += got[i] == 0.0F;
      }
      per += std::format(" o{}: {} differ {} zero;", o, diff, zeros);
    }
    ADD_FAILURE() << what << per;
  };
  ASSERT_EQ(cudaMemset(node->data, 0x55, ggml_nbytes(node)), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  ASSERT_TRUE(run(**paid));
  if (auto again = Download(node); again != eager) report(again, "eager again");
  auto captured = (*paid)->Capture(run);
  ASSERT_TRUE(captured) << captured.error().detail;
  ASSERT_EQ(cudaMemset(node->data, 0x55, ggml_nbytes(node)), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_TRUE((*paid)->Launch(*captured));
  if (auto replay = Download(node); replay != eager) report(replay, "replay");
  Finish();
}

TEST_F(GgmlExtOpsTest, CommonOwnerAttentionTakesScoreScales) {
  // Llama 3.3 70B's decode (D128, 64 over 8: the grouped tile), equal and
  // bounded widths, two and four owners. Scaled owners take only the
  // grouped D128 tile to 4,096 cells (OwnerCommonScaledPays).
  const std::uint64_t equal[] = {1280, 1280, 1280, 1280};
  const std::uint64_t bounded[] = {2048, 1280, 512, 256};
  const std::uint64_t pair[] = {768, 1536};
  RunScaledOwnerAttention(128, 64, 8, equal, 0.08838835F, "grouped");
  RunScaledOwnerAttention(128, 64, 8, bounded, 0.08838835F, "grouped");
  RunScaledOwnerAttention(128, 64, 8, pair, 0.25F, "grouped");
}

TEST_F(GgmlExtOpsTest, D128SoftcapCommonAttentionMatchesFp64) {
  // Gemma 2 27B (D128, 32 over 16, scale 1/12, softcap 50.0): vector decode (1 row)
  // and MMA prefill (16 rows) via common attention.
  constexpr std::size_t d = 128, heads = 32, kv = 16, cells = 256;
  constexpr float scale = 1.0F / 12.0F, softcap = 50.0F;
  for (const std::size_t rows : {1UZ, 16UZ}) {
    SCOPED_TRACE(std::format("D128 softcap rows {}", rows));
    const std::size_t mask_rows = (rows + 31) / 32 * 32;
    const auto qdata = Normal(9400ULL + rows, d * rows * heads, 1.0F);
    const auto kdata = Halves(Normal(9410ULL + rows, d * cells * kv, 1.0F));
    const auto vdata = Halves(Normal(9420ULL + rows, d * cells * kv, 1.0F));
    std::vector<ggml_fp16_t> mdata(cells * mask_rows, ggml_fp32_to_fp16(0.0F));
    auto* q =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(d),
                                 static_cast<std::int64_t>(rows), static_cast<std::int64_t>(heads)),
              qdata);
    auto* k =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, static_cast<std::int64_t>(d),
                                 static_cast<std::int64_t>(cells), static_cast<std::int64_t>(kv)),
              kdata);
    auto* v =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, static_cast<std::int64_t>(d),
                                 static_cast<std::int64_t>(cells), static_cast<std::int64_t>(kv)),
              vdata);
    auto* m = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, static_cast<std::int64_t>(cells),
                                       static_cast<std::int64_t>(mask_rows)),
                    mdata);
    auto* node = Place(ggml_flash_attn_ext(c(), q, k, v, m, scale, 0.0F, softcap));
    ggml_prec_set_acc(node, GGML_PREC_F32);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    if (rows == 1) {
      ASSERT_TRUE(kg::CheckFlashAttnVecCommon(node));
      ASSERT_TRUE(kg::FlashAttnVecCommon(launch(), node));
    } else {
      ASSERT_TRUE(kg::CheckFlashAttnMmaCommon(node));
      ASSERT_TRUE(kg::FlashAttnMmaCommon(launch(), node));
    }
    const auto got = Download(node);
    double worst = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t h = 0; h < heads; ++h) {
        const std::size_t kvh = h / (heads / kv);
        std::vector<double> p(cells);
        double top = -INFINITY;
        for (std::size_t cell = 0; cell < cells; ++cell) {
          double dot = 0.0;
          for (std::size_t i = 0; i < d; ++i)
            dot += static_cast<double>(qdata[(h * rows + r) * d + i]) *
                   ggml_fp16_to_fp32(kdata[(kvh * cells + cell) * d + i]);
          p[cell] = static_cast<double>(softcap) * std::tanh(dot * scale / softcap);
          top = std::max(top, p[cell]);
        }
        double sum = 0.0;
        for (double& x : p) sum += (x = std::exp(x - top));
        for (std::size_t i = 0; i < d; ++i) {
          double want = 0.0;
          for (std::size_t cell = 0; cell < cells; ++cell)
            want += p[cell] / sum * ggml_fp16_to_fp32(vdata[(kvh * cells + cell) * d + i]);
          const float gv = got[(r * heads + h) * d + i];
          ASSERT_TRUE(std::isfinite(gv) && std::isfinite(want))
              << "non-finite at r=" << r << " h=" << h << " i=" << i;
          worst = std::max(worst, std::abs(gv - want));
        }
      }
    }
    EXPECT_LE(worst, 2e-3);
  }
}

TEST(GgmlOwnerCapabilityTest, ScaledOwnersRefuseSoftcaps) {
  // A score scale combines with no softcap (the MMA kernel caps after its
  // product, its queries unscaled), and is finite and positive.
  kg::OwnerCommonShape shape{.head = 128,
                             .kd = 128,
                             .vd = 128,
                             .cells = 1280,
                             .rows = 1,
                             .q_heads = 64,
                             .heads = 64,
                             .kv_heads = 8,
                             .owners = 2,
                             .cohort = 2,
                             .scale = 0.08838835F,
                             .mma_compiled = true};
  EXPECT_TRUE(kg::CheckOwnerCommonShape(shape));
  shape.softcap = 50.0F;
  EXPECT_FALSE(kg::CheckOwnerCommonShape(shape));
  shape.scale = 1.0F;
  EXPECT_TRUE(kg::CheckOwnerCommonShape(shape));
  // Where scaled owners pay: the grouped decode tile for any cohort >= 2 (chunked
  // into 4-owner carrier nodes by OwnerAttentionMatch) up to 4,096 cells.
  EXPECT_TRUE(kg::OwnerCommonScaledPays(128, 128, 1, 64, 8, 0.0F, true, 1280, 4));
  EXPECT_TRUE(kg::OwnerCommonScaledPays(64, 64, 1, 64, 8, 0.0F, true, 1280, 4));
  EXPECT_TRUE(kg::OwnerCommonScaledPays(64, 64, 1, 14, 2, 0.0F, true, 1024, 2));   // D64 GQA7 C2
  EXPECT_TRUE(kg::OwnerCommonScaledPays(64, 64, 1, 14, 2, 0.0F, true, 4096, 4));   // D64 GQA7 C4
  EXPECT_FALSE(kg::OwnerCommonScaledPays(64, 64, 1, 14, 2, 0.0F, true, 8192, 4));  // >4096 cells
  EXPECT_TRUE(kg::OwnerCommonScaledPays(64, 64, 1, 14, 2, 0.0F, true, 1024, 5));   // C5 chunked
  EXPECT_TRUE(kg::OwnerCommonScaledPays(64, 64, 1, 14, 2, 0.0F, true, 1024, 12));  // C12 chunked
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(64, 64, 1, 14, 2, 0.0F));               // D64 GQA7
  EXPECT_FALSE(kg::OwnerCommonGroupedWhole(14, 2));                                // partial group
  EXPECT_FALSE(
      kg::OwnerCommonScaledPays(128, 128, 1, 64, 8, 0.0F, false, 1280, 4));        // runtime kernel
  EXPECT_TRUE(kg::OwnerCommonScaledPays(64, 64, 1, 32, 8, 0.0F, true, 1280, 4));  // D64 GQA 4
  EXPECT_TRUE(kg::OwnerCommonScaledPays(64, 64, 1, 16, 8, 0.0F, true, 1280, 4));  // D64 GQA 2
  EXPECT_FALSE(
      kg::OwnerCommonScaledPays(64, 64, 1, 32, 8, 0.0F, true, 1280, 4, true));    // D64 GQA 4 sinks
  EXPECT_FALSE(kg::OwnerCommonScaledPays(64, 64, 1, 24, 8, 0.0F, true, 1280, 4));  // D64 GQA 3
  EXPECT_FALSE(kg::OwnerCommonScaledPays(128, 128, 1, 28, 4, 0.0F, true, 1280, 4));  // GQA 7
  EXPECT_FALSE(kg::OwnerCommonScaledPays(128, 128, 2, 64, 8, 0.0F, true, 1280, 4));  // two rows
  EXPECT_FALSE(kg::OwnerCommonScaledPays(256, 256, 1, 64, 8, 0.0F, true, 1280, 4));  // D256
  // Qwen3.8-27B's D256 24 over 4 (Q35-C5): any cohort >= 2 up to 4,096 cells.
  EXPECT_TRUE(kg::OwnerCommonScaledPays(256, 256, 1, 24, 4, 0.0F, true, 4096, 4));
  EXPECT_TRUE(kg::OwnerCommonScaledPays(256, 256, 1, 24, 4, 0.0F, true, 1024, 2));
  EXPECT_FALSE(kg::OwnerCommonScaledPays(256, 256, 1, 24, 4, 0.0F, true, 8192, 4));
  EXPECT_TRUE(kg::OwnerCommonScaledPays(256, 256, 1, 24, 4, 0.0F, true, 1024, 5));
  EXPECT_TRUE(kg::OwnerCommonScaledPays(256, 256, 1, 24, 4, 0.0F, true, 1024, 8));
  EXPECT_TRUE(kg::OwnerCommonScaledPays(256, 256, 1, 24, 4, 0.0F, true, 1024, 16));
  EXPECT_TRUE(kg::OwnerCommonScaledPays(192, 128, 1, 64, 4, 0.0F, true, 1024, 8));
  EXPECT_TRUE(kg::OwnerCommonScaledPays(192, 128, 1, 64, 4, 0.0F, true, 1024, 12));
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(256, 256, 1, 24, 4, 0.0F));
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(256, 256, 4, 24, 4, 0.0F));  // Qwen3.8-27B verify
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(256, 256, 8, 24, 4, 0.0F));  // Qwen3.8-27B DFlash2
  EXPECT_FALSE(kg::OwnerCommonGroupedDecode(256, 256, 9, 24, 4, 0.0F));
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(512, 512, 1, 16, 1, 0.0F));  // Gemma 4 12B global
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(512, 512, 4, 32, 4, 0.0F));  // Gemma 4 31B global verify
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(512, 512, 8, 16, 2, 0.0F));  // Gemma 4 26B global verify
  EXPECT_FALSE(kg::OwnerCommonGroupedDecode(512, 512, 9, 32, 4, 0.0F));
  EXPECT_EQ(kg::OwnerCommonGrouped8Columns(1), 1);
  EXPECT_EQ(kg::OwnerCommonGrouped8Columns(2), 2);
  EXPECT_EQ(kg::OwnerCommonGrouped8Columns(4), 4);
  EXPECT_EQ(kg::OwnerCommonGrouped8Columns(8), 8);
  EXPECT_FALSE(kg::OwnerCommonGroupedDecode(256, 256, 1, 8, 1, 0.0F));  // E2B keeps group-one
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(256, 256, 2, 8, 1, 0.0F));
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(256, 256, 4, 8, 1, 0.0F));
  EXPECT_FALSE(
      kg::OwnerCommonGroupedDecode(256, 256, 1, 64, 1, 0.0F));          // DSV4 1-row uses MqaSplitK
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(256, 256, 2, 64, 1, 0.0F));  // DSV4 verify Group=8
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(256, 256, 4, 64, 1, 0.0F));  // DSV4 C4 verify Group=8
  EXPECT_TRUE(kg::OwnerCommonGroupedDecode(256, 256, 8, 64, 1, 0.0F));  // DSV4 8-row verify Group=8
  EXPECT_FALSE(kg::OwnerCommonGroupedDecode(256, 256, 9, 64, 1, 0.0F));
  EXPECT_TRUE(kg::OwnerCommonGroupedWhole(64, 1));
  EXPECT_TRUE(kg::OwnerCommonGrouped2Decode(256, 256, 1, 32, 16, 0.0F));  // Gemma 4 31B 1-row
  EXPECT_TRUE(kg::OwnerCommonGrouped2Decode(512, 512, 1, 16, 8, 0.0F));
  EXPECT_TRUE(kg::OwnerCommonGrouped2Decode(256, 256, 4, 32, 16, 0.0F));  // Gemma 4 31B sliding
  EXPECT_TRUE(kg::OwnerCommonGrouped2Decode(256, 256, 8, 16, 8, 0.0F));   // Gemma 4 26B sliding
  EXPECT_TRUE(kg::OwnerCommonGrouped2Decode(512, 512, 2, 16, 8, 0.0F));
  EXPECT_FALSE(kg::OwnerCommonGrouped2Decode(256, 256, 0, 32, 16, 0.0F));
  EXPECT_FALSE(kg::OwnerCommonGrouped2Decode(256, 256, 9, 32, 16, 0.0F));
  EXPECT_FALSE(kg::OwnerCommonGrouped2Decode(256, 256, 4, 32, 16, 30.0F));
  EXPECT_EQ(kg::OwnerCommonGrouped2Columns(1), 4);
  EXPECT_EQ(kg::OwnerCommonGrouped2Columns(2), 4);
  EXPECT_EQ(kg::OwnerCommonGrouped2Columns(4), 4);
  EXPECT_EQ(kg::OwnerCommonGrouped2Columns(5), 8);
  EXPECT_EQ(kg::OwnerCommonGrouped2Columns(8), 8);
  EXPECT_TRUE(kg::OwnerCommonGrouped4Decode(256, 256, 1, 8, 2, 0.0F));
  EXPECT_TRUE(kg::OwnerCommonGrouped4Decode(512, 512, 1, 8, 2, 0.0F));
  EXPECT_TRUE(kg::OwnerCommonGrouped4Decode(256, 256, 2, 8, 2, 0.0F));
  EXPECT_TRUE(kg::OwnerCommonGrouped4Decode(256, 256, 5, 8, 2, 0.0F));
  EXPECT_TRUE(kg::OwnerCommonGrouped4Decode(512, 512, 8, 8, 2, 0.0F));
  EXPECT_EQ(kg::OwnerCommonGrouped4Columns(1), 2);
  EXPECT_EQ(kg::OwnerCommonGrouped4Columns(2), 2);
  EXPECT_EQ(kg::OwnerCommonGrouped4Columns(3), 4);
  EXPECT_EQ(kg::OwnerCommonGrouped4Columns(4), 4);
  EXPECT_EQ(kg::OwnerCommonGrouped4Columns(5), 8);
  EXPECT_EQ(kg::OwnerCommonGrouped4Columns(8), 8);
  EXPECT_FALSE(kg::OwnerCommonGrouped4Decode(256, 256, 0, 8, 2, 0.0F));
  EXPECT_FALSE(kg::OwnerCommonGrouped4Decode(256, 256, 9, 8, 2, 0.0F));
  EXPECT_FALSE(kg::OwnerCommonGrouped4Decode(256, 256, 1, 8, 1, 0.0F));
  EXPECT_FALSE(kg::OwnerCommonGrouped4Decode(256, 256, 1, 8, 2, 30.0F));
  EXPECT_FALSE(kg::OwnerCommonGrouped4Decode(128, 128, 1, 8, 2, 0.0F));
  EXPECT_TRUE(kg::OwnerCommonScaledPays(128, 128, 1, 64, 8, 0.0F, true, 4096, 4));
  EXPECT_FALSE(kg::OwnerCommonScaledPays(128, 128, 1, 64, 8, 0.0F, true, 4352, 4));  // long reads
  EXPECT_TRUE(kg::OwnerCommonScaledPays(128, 128, 1, 64, 8, 0.0F, true, 1280, 8));
  EXPECT_TRUE(kg::OwnerCommonScaledPays(128, 128, 1, 64, 8, 0.0F, true, 1280, 12));
  EXPECT_TRUE(kg::OwnerCommonScaledPays(128, 128, 1, 64, 8, 0.0F, true, 1280, 16));
  EXPECT_FALSE(kg::OwnerCommonScaledPays(128, 128, 1, 64, 8, 0.0F, true, 1280, 1));  // lone owner
  shape.softcap = 0.0F;
  for (const float bad : {0.0F, -1.0F, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
    shape.scale = bad;
    EXPECT_FALSE(kg::CheckOwnerCommonShape(shape)) << bad;
  }
}

TEST(GgmlOwnerCapabilityTest, GroupOneDecodeKeepsEachOwnersAttention) {
  // F7d: at D128 and one row an owner, the measured GQA ratios 4 to 7 the
  // grouped tile cannot take (Llama 4 Scout's 40 over 8; AttnSeg's 32 over 8
  // and 28 over 4) keep each owner's own attention at any scale; the grouped
  // ratios, the unmeasured ratios (2, 3, past 8), two rows, other heads and
  // softcaps keep their selections.
  EXPECT_TRUE(kg::OwnerCommonGroupOneDecodeLoses(128, 128, 1, 40, 8, 0.0F));    // GQA 5
  EXPECT_TRUE(kg::OwnerCommonGroupOneDecodeLoses(128, 128, 1, 32, 8, 0.0F));    // GQA 4
  EXPECT_TRUE(kg::OwnerCommonGroupOneDecodeLoses(128, 128, 1, 48, 8, 0.0F));    // GQA 6
  EXPECT_TRUE(kg::OwnerCommonGroupOneDecodeLoses(128, 128, 1, 28, 4, 0.0F));    // GQA 7
  EXPECT_FALSE(kg::OwnerCommonGroupOneDecodeLoses(128, 128, 1, 64, 8, 0.0F));   // grouped
  EXPECT_FALSE(kg::OwnerCommonGroupOneDecodeLoses(128, 128, 1, 32, 2, 0.0F));   // grouped
  EXPECT_FALSE(kg::OwnerCommonGroupOneDecodeLoses(128, 128, 1, 32, 16, 0.0F));  // GQA 2
  EXPECT_FALSE(kg::OwnerCommonGroupOneDecodeLoses(128, 128, 1, 15, 5, 0.0F));   // GQA 3
  EXPECT_FALSE(kg::OwnerCommonGroupOneDecodeLoses(128, 128, 1, 96, 8, 0.0F));   // GQA 12
  EXPECT_FALSE(kg::OwnerCommonGroupOneDecodeLoses(128, 128, 2, 40, 8, 0.0F));   // two rows
  EXPECT_FALSE(kg::OwnerCommonGroupOneDecodeLoses(256, 256, 1, 40, 8, 0.0F));   // D256
  EXPECT_FALSE(kg::OwnerCommonGroupOneDecodeLoses(64, 64, 1, 40, 8, 0.0F));     // D64
  EXPECT_FALSE(kg::OwnerCommonGroupOneDecodeLoses(128, 128, 1, 40, 8, 50.0F));  // softcap
}

void GgmlExtOpsTest::RunScheduleProductsCrossFamilyScreen() {
  const auto native_stream =
      static_cast<cudaStream_t>(execution_->Submission(stream_).value().handle);
  constexpr std::size_t kFlushBytes = 512ULL << 20;
  void* flush_dev = nullptr;
  ASSERT_EQ(cudaMalloc(&flush_dev, kFlushBytes), cudaSuccess);
  cudaEvent_t start_event = nullptr, stop_event = nullptr;
  ASSERT_EQ(cudaEventCreate(&start_event), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop_event), cudaSuccess);

  const auto run_checked = [](const std::expected<void, KernelFailure>& r) {
    if (!r) ADD_FAILURE() << r.error().detail;
  };

  std::cout
      << "\n================ Schedule Products Cross-Family Screen (Part A) ================\n";
  std::cout << "| Configuration                                        |   Ord Med |   Ord Min |   "
               "Ord Max |  Cand Med |  Cand Min |  Cand Max |   Ratio |\n";
  std::cout << "|:-----------------------------------------------------|----------:|----------:|---"
               "-------:|----------:|----------:|----------:|--------:|\n";

  auto measure = [&](std::string_view name, const std::function<void()>& run_ordinary,
                     const std::function<void()>& run_candidate) {
    const std::array<std::function<void()>, 2> arms = {run_ordinary, run_candidate};
    std::array<std::vector<float>, 2> samples;
    for (int sample = -2; sample < 9; ++sample) {
      for (int order = 0; order < 2; ++order) {
        const auto arm = static_cast<std::size_t>((order + sample + 2) % 2);
        EXPECT_EQ(cudaMemsetAsync(flush_dev, 0, kFlushBytes, native_stream), cudaSuccess);
        EXPECT_EQ(cudaEventRecord(start_event, native_stream), cudaSuccess);
        arms[arm]();
        EXPECT_EQ(cudaEventRecord(stop_event, native_stream), cudaSuccess);
        EXPECT_EQ(cudaEventSynchronize(stop_event), cudaSuccess);
        float ms = 0.0f;
        EXPECT_EQ(cudaEventElapsedTime(&ms, start_event, stop_event), cudaSuccess);
        if (sample >= 0) {
          samples[arm].push_back(ms * 1000.0f);
        }
      }
    }
    for (auto& s : samples) std::ranges::sort(s);
    const float ord_med = samples[0][4], ord_min = samples[0][0], ord_max = samples[0][8];
    const float cand_med = samples[1][4], cand_min = samples[1][0], cand_max = samples[1][8];
    const float ratio = ord_med > 0.0f ? cand_med / ord_med : 0.0f;
    std::cout << std::format(
        "| {:<52} | {:>7.2f} us | {:>7.2f} us | {:>7.2f} us | {:>7.2f} us | {:>7.2f} us | {:>7.2f} "
        "us | {:>7.4f} |\n",
        name, ord_med, ord_min, ord_max, cand_med, cand_min, cand_max, ratio);
  };

  const auto place_expert_weights = [&](ggml_type type, std::int64_t k, std::int64_t out,
                                        std::int64_t experts, std::uint64_t seed) -> ggml_tensor* {
    auto* tensor = ggml_new_tensor_3d(c(), type, k, out, experts);
    const std::size_t total_bytes = ggml_nbytes(tensor);
    const std::uint64_t addr = Allocate(total_bytes + ggml_row_size(type, 512));
    TensorArena::Bind(tensor, addr);
    kg::MarkRowPaddingReadable(tensor);
    EXPECT_EQ(cudaMemset(reinterpret_cast<void*>(addr + total_bytes), 0, ggml_row_size(type, 512)),
              cudaSuccess);
    const auto one_expert = Quantize(type, k, out, seed);
    const std::size_t expert_bytes = one_expert.bytes.size();
    EXPECT_EQ(expert_bytes * static_cast<std::size_t>(experts), total_bytes);
    EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(addr), one_expert.bytes.data(), expert_bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    for (std::int64_t e = 1; e < experts; ++e) {
      EXPECT_EQ(
          cudaMemcpyAsync(
              reinterpret_cast<void*>(addr + static_cast<std::size_t>(e) * expert_bytes),
              reinterpret_cast<void*>(addr), expert_bytes, cudaMemcpyDeviceToDevice, native_stream),
          cudaSuccess);
    }
    EXPECT_EQ(cudaStreamSynchronize(native_stream), cudaSuccess);
    return tensor;
  };

  const auto make_routes = [&](std::int64_t used, std::int64_t tokens, std::int64_t experts,
                               bool popular) -> ggml_tensor* {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(used * tokens));
    for (std::int64_t t = 0; t < tokens; ++t) {
      if (popular) {
        ids[static_cast<std::size_t>(t * used)] = 0;
        for (std::int64_t s = 1; s < used; ++s) {
          ids[static_cast<std::size_t>(t * used + s)] =
              static_cast<std::int32_t>(1 + ((t * 7 + s * 13) % (experts - 1)));
        }
      } else {
        for (std::int64_t s = 0; s < used; ++s) {
          ids[static_cast<std::size_t>(t * used + s)] = static_cast<std::int32_t>(s % experts);
        }
      }
    }
    auto* r = ggml_new_tensor_2d(c(), GGML_TYPE_I32, used, tokens);
    Place(r, ids);
    return r;
  };

  // 1. Qwen3.8 GGUF MoE (E = 512, used = 10)
  for (const auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S}) {
    constexpr std::int64_t k = 2560;
    constexpr std::int64_t m = 640;
    constexpr std::int64_t experts = 512;
    constexpr std::int64_t used = 10;
    auto* wa = place_expert_weights(type, k, m, experts, 301);
    auto* wb = place_expert_weights(type, k, m, experts, 302);
    for (const std::int64_t tokens : {std::int64_t{2048}, std::int64_t{4096}}) {
      auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, k, 1, tokens),
                      Normal(303 + static_cast<std::uint64_t>(tokens),
                             static_cast<std::size_t>(k * tokens), 0.25f));
      for (const bool popular : {true, false}) {
        const std::string dist_str = popular ? "pop" : "conc";
        const std::string prefix =
            std::format("Qwen3.8 GGUF {} T{} {}", ggml_type_name(type), tokens, dist_str);
        auto* routes = make_routes(used, tokens, experts, popular);

        auto* first_ord = Place(ggml_mul_mat_id(c(), wa, x, routes));
        auto* second_ord = Place(ggml_mul_mat_id(c(), wb, x, routes));
        auto* first_p = Place(ggml_mul_mat_id(c(), wa, x, routes));
        auto* second_p = Place(ggml_mul_mat_id(c(), wb, x, routes));
        auto* first_c = Place(ggml_mul_mat_id(c(), wa, x, routes));
        auto* second_c = Place(ggml_mul_mat_id(c(), wb, x, routes));
        auto* first_pc = Place(ggml_mul_mat_id(c(), wa, x, routes));
        auto* second_pc = Place(ggml_mul_mat_id(c(), wb, x, routes));

        Launched(kg::MulMatQ(launch(), first_ord), prefix + " ord1");
        Launched(kg::MulMatQ(launch(), second_ord), prefix + " ord2");
        Launched(kg::MulMatIdQPair(launch(), first_p, second_p, false), prefix + " pair");
        Launched(kg::MulMatIdQCompact(launch(), first_c), prefix + " comp1");
        Launched(kg::MulMatIdQCompact(launch(), second_c), prefix + " comp2");
        Launched(kg::MulMatIdQPair(launch(), first_pc, second_pc, true), prefix + " pair_comp");

        ExpectSameBytes(Download(first_p), Download(first_ord), prefix + " pair gate");
        ExpectSameBytes(Download(second_p), Download(second_ord), prefix + " pair up");
        ExpectSameBytes(Download(first_c), Download(first_ord), prefix + " compact gate");
        ExpectSameBytes(Download(second_c), Download(second_ord), prefix + " compact up");
        ExpectSameBytes(Download(first_pc), Download(first_ord), prefix + " pair_compact gate");
        ExpectSameBytes(Download(second_pc), Download(second_ord), prefix + " pair_compact up");

        measure(
            prefix + " pair_experts",
            [&] {
              run_checked(kg::MulMatQ(launch(), first_ord));
              run_checked(kg::MulMatQ(launch(), second_ord));
            },
            [&] { run_checked(kg::MulMatIdQPair(launch(), first_p, second_p, false)); });
        measure(
            prefix + " compact_experts",
            [&] {
              run_checked(kg::MulMatQ(launch(), first_ord));
              run_checked(kg::MulMatQ(launch(), second_ord));
            },
            [&] {
              run_checked(kg::MulMatIdQCompact(launch(), first_c));
              run_checked(kg::MulMatIdQCompact(launch(), second_c));
            });
        measure(
            prefix + " pair_compact",
            [&] {
              run_checked(kg::MulMatQ(launch(), first_ord));
              run_checked(kg::MulMatQ(launch(), second_ord));
            },
            [&] { run_checked(kg::MulMatIdQPair(launch(), first_pc, second_pc, true)); });
      }
    }
  }

  // Qwen3.8 Down product (K = 640, M = 2560, E = 512, used = 10, per-slot x [640, 10, T], IQ4_NL)
  {
    constexpr std::int64_t k = 640;
    constexpr std::int64_t m = 2560;
    constexpr std::int64_t experts = 512;
    constexpr std::int64_t used = 10;
    auto* w_down = place_expert_weights(GGML_TYPE_IQ4_NL, k, m, experts, 310);
    for (const std::int64_t tokens : {std::int64_t{2048}, std::int64_t{4096}}) {
      auto* x_down = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, k, used, tokens),
                           Normal(311 + static_cast<std::uint64_t>(tokens),
                                  static_cast<std::size_t>(k * used * tokens), 0.25f));
      for (const bool popular : {true, false}) {
        const std::string dist_str = popular ? "pop" : "conc";
        const std::string prefix = std::format("Qwen3.8 GGUF IQ4_NL down T{} {}", tokens, dist_str);
        auto* routes = make_routes(used, tokens, experts, popular);
        auto* down_ord = Place(ggml_mul_mat_id(c(), w_down, x_down, routes));
        auto* down_c = Place(ggml_mul_mat_id(c(), w_down, x_down, routes));

        Launched(kg::MulMatQ(launch(), down_ord), prefix + " ord");
        Launched(kg::MulMatIdQCompact(launch(), down_c), prefix + " comp");
        ExpectSameBytes(Download(down_c), Download(down_ord), prefix + " compact down");

        measure(
            prefix + " compact_experts", [&] { run_checked(kg::MulMatQ(launch(), down_ord)); },
            [&] { run_checked(kg::MulMatIdQCompact(launch(), down_c)); });
      }
    }
  }

  // 2. Gemma 4 26B-A4B MoE (E = 128, used = 8)
  for (const auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
    constexpr std::int64_t k_gate = 2816;
    constexpr std::int64_t m_gate = 1408;
    constexpr std::int64_t experts = 128;
    constexpr std::int64_t used = 8;
    auto* w_gate = place_expert_weights(type, k_gate, m_gate, experts, 320);
    for (const std::int64_t tokens : {std::int64_t{1024}, std::int64_t{2048}}) {
      auto* x_gate = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, k_gate, 1, tokens),
                           Normal(322 + static_cast<std::uint64_t>(tokens),
                                  static_cast<std::size_t>(k_gate * tokens), 0.25f));
      for (const bool popular : {true, false}) {
        const std::string dist_str = popular ? "pop" : "conc";
        const std::string prefix_gate =
            std::format("Gemma4 26B {} gate_up T{} {}", ggml_type_name(type), tokens, dist_str);
        auto* routes = make_routes(used, tokens, experts, popular);

        auto* gate_ord = Place(ggml_mul_mat_id(c(), w_gate, x_gate, routes));
        auto* gate_c = Place(ggml_mul_mat_id(c(), w_gate, x_gate, routes));
        Launched(kg::MulMatQ(launch(), gate_ord), prefix_gate + " ord");
        Launched(kg::MulMatIdQCompact(launch(), gate_c), prefix_gate + " comp");
        ExpectSameBytes(Download(gate_c), Download(gate_ord), prefix_gate + " compact");
        measure(
            prefix_gate + " compact_experts", [&] { run_checked(kg::MulMatQ(launch(), gate_ord)); },
            [&] { run_checked(kg::MulMatIdQCompact(launch(), gate_c)); });
      }
    }
  }

  {
    constexpr std::int64_t k_down = 704;
    constexpr std::int64_t m_down = 2816;
    constexpr std::int64_t experts = 128;
    constexpr std::int64_t used = 8;
    auto* w_down = place_expert_weights(GGML_TYPE_Q8_0, k_down, m_down, experts, 321);
    for (const std::int64_t tokens : {std::int64_t{1024}, std::int64_t{2048}}) {
      auto* x_down = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, k_down, used, tokens),
                           Normal(323 + static_cast<std::uint64_t>(tokens),
                                  static_cast<std::size_t>(k_down * used * tokens), 0.25f));
      for (const bool popular : {true, false}) {
        const std::string dist_str = popular ? "pop" : "conc";
        const std::string prefix_down =
            std::format("Gemma4 26B Q8_0 down T{} {}", tokens, dist_str);
        auto* routes = make_routes(used, tokens, experts, popular);
        auto* down_ord = Place(ggml_mul_mat_id(c(), w_down, x_down, routes));
        auto* down_c = Place(ggml_mul_mat_id(c(), w_down, x_down, routes));
        Launched(kg::MulMatQ(launch(), down_ord), prefix_down + " ord");
        Launched(kg::MulMatIdQCompact(launch(), down_c), prefix_down + " comp");
        ExpectSameBytes(Download(down_c), Download(down_ord), prefix_down + " compact");
        measure(
            prefix_down + " compact_experts", [&] { run_checked(kg::MulMatQ(launch(), down_ord)); },
            [&] { run_checked(kg::MulMatIdQCompact(launch(), down_c)); });
      }
    }
  }

  // 3. dense_pair (MulMatQPairDense vs 2x MulMatQ)
  struct DenseCase {
    std::string_view label;
    ggml_type type;
    std::int64_t k;
    std::int64_t n1;
    std::int64_t n2;
    std::int64_t t;
  };
  const std::vector<DenseCase> dense_cases = {
      {"Qwen3.8 GDN Q8_0 T4096", GGML_TYPE_Q8_0, 2560, 8192, 4096, 4096},
      {"Qwen3.8 Full-Attn Q8_0 T4096", GGML_TYPE_Q8_0, 2560, 8192, 512, 4096},
      {"Qwen3.8 Shared-Exp Q8_0 T4096", GGML_TYPE_Q8_0, 2560, 640, 640, 4096},
      {"Qwen3.8 Shared-Exp Q6_K T4096", GGML_TYPE_Q6_K, 2560, 640, 640, 4096},
      {"Gemma4 26B Q4_K T1024", GGML_TYPE_Q4_K, 2816, 4096, 2048, 1024},
      {"Gemma4 26B Q8_0 T1024", GGML_TYPE_Q8_0, 2816, 4096, 2048, 1024},
      {"Gemma2 Attn Q8_0 T128", GGML_TYPE_Q8_0, 3584, 4096, 2048, 128},
      {"Gemma2 FFN Q8_0 T128", GGML_TYPE_Q8_0, 3584, 14336, 14336, 128},
      {"Gemma3 Attn Q4_0 T128", GGML_TYPE_Q4_0, 5376, 4096, 2048, 128},
      {"Gemma4 31B FFN Q4_K T256", GGML_TYPE_Q4_K, 5376, 21504, 21504, 256},
  };
  for (const auto& dc : dense_cases) {
    auto* w1 = Place(ggml_new_tensor_2d(c(), dc.type, dc.k, dc.n1),
                     Quantize(dc.type, dc.k, dc.n1, 331).bytes);
    auto* w2 = Place(ggml_new_tensor_2d(c(), dc.type, dc.k, dc.n2),
                     Quantize(dc.type, dc.k, dc.n2, 332).bytes);
    kg::MarkRowPaddingReadable(w1);
    kg::MarkRowPaddingReadable(w2);
    auto* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, dc.k, dc.t),
                    Normal(333, static_cast<std::size_t>(dc.k * dc.t), 0.25f));
    auto* ref1 = Place(ggml_mul_mat(c(), w1, x));
    auto* ref2 = Place(ggml_mul_mat(c(), w2, x));
    auto* a = Place(ggml_mul_mat(c(), w1, x));
    auto* b = Place(ggml_mul_mat(c(), w2, x));

    Launched(kg::MulMatQ(launch(), ref1), std::string(dc.label) + " ord1");
    Launched(kg::MulMatQ(launch(), ref2), std::string(dc.label) + " ord2");
    ASSERT_TRUE(kg::MulMatQPairDenseFits(a, b)) << dc.label;
    Launched(kg::MulMatQPairDense(launch(), a, b), std::string(dc.label) + " pair");

    ExpectSameBytes(Download(a), Download(ref1), std::string(dc.label) + " first");
    ExpectSameBytes(Download(b), Download(ref2), std::string(dc.label) + " second");

    measure(
        std::string(dc.label) + " dense_pair",
        [&] {
          run_checked(kg::MulMatQ(launch(), ref1));
          run_checked(kg::MulMatQ(launch(), ref2));
        },
        [&] { run_checked(kg::MulMatQPairDense(launch(), a, b)); });
  }

  // 4. vector_floats (MulMatVecFRows vs MulMatF) at T = 4, 8 rows
  struct FloatCase {
    std::string_view label;
    std::int64_t k;
    std::int64_t n;
  };
  const std::vector<FloatCase> float_cases = {
      {"Qwen3.8 router", 2560, 512},
      {"Gemma4 26B router", 2816, 128},
  };
  for (const auto& fc : float_cases) {
    for (const auto type : {GGML_TYPE_BF16, GGML_TYPE_F16}) {
      const auto source_w = Normal(340, static_cast<std::size_t>(fc.k * fc.n), 0.25f);
      std::vector<std::uint8_t> w_bytes;
      if (type == GGML_TYPE_BF16) {
        w_bytes.resize(source_w.size() * sizeof(ggml_bf16_t));
        auto* dst = reinterpret_cast<ggml_bf16_t*>(w_bytes.data());
        for (std::size_t i = 0; i < source_w.size(); ++i) dst[i] = ggml_fp32_to_bf16(source_w[i]);
      } else {
        w_bytes.resize(source_w.size() * sizeof(ggml_fp16_t));
        auto* dst = reinterpret_cast<ggml_fp16_t*>(w_bytes.data());
        for (std::size_t i = 0; i < source_w.size(); ++i) dst[i] = ggml_fp32_to_fp16(source_w[i]);
      }
      auto* w = Place(ggml_new_tensor_2d(c(), type, fc.k, fc.n), w_bytes);
      for (const std::int64_t rows : {std::int64_t{4}, std::int64_t{8}}) {
        const std::string prefix =
            std::format("{} {} {} rows", fc.label, ggml_type_name(type), rows);
        auto* x = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, fc.k, rows),
                        Normal(341 + static_cast<std::uint64_t>(rows),
                               static_cast<std::size_t>(fc.k * rows), 0.25f));
        auto* out_ord = Place(ggml_mul_mat(c(), w, x));
        auto* out_vec = Place(ggml_mul_mat(c(), w, x));

        Launched(kg::MulMatF(launch(), out_ord), prefix + " ord");
        Launched(kg::MulMatVecFRows(launch(), out_vec), prefix + " vec");

        measure(
            prefix + " vector_floats", [&] { run_checked(kg::MulMatF(launch(), out_ord)); },
            [&] { run_checked(kg::MulMatVecFRows(launch(), out_vec)); });
      }
    }
  }

  cudaEventDestroy(start_event);
  cudaEventDestroy(stop_event);
  cudaFree(flush_dev);
  std::cout
      << "================================================================================\n\n";
  Finish();
}

TEST_F(GgmlExtOpsTest, ScheduleProductsCrossFamilyScreen) {
  RunScheduleProductsCrossFamilyScreen();
}

TEST_F(GgmlExtOpsTest, FlashAttnCausalMaskHintMatchesReferenceForCausalAndNonCausalMasks) {
  struct ShapeCase {
    const char* name;
    std::size_t d;
    std::size_t dv;
    std::size_t hq;
    std::size_t hkv;
    std::size_t rows;
    std::size_t cells;
  };
  // At rows=1024, cells=1024 (2R >= C, scan_mask active), patch 0026 fires on
  // GB10 when kFlashAttnCausalMaskParam == 1 and stays on stream-K when == 0.
  const std::array cases{
      ShapeCase{"d576_g4", 576, 512, 20, 1, 1024, 1024},
      ShapeCase{"d576_g16", 576, 512, 16, 1, 1024, 1024},
      ShapeCase{"d320_g32", 320, 256, 32, 1, 1024, 1024},
      ShapeCase{"d512_g8", 512, 512, 16, 2, 1024, 1024},
      ShapeCase{"d256_g1", 256, 256, 8, 8, 1024, 1024},
  };

  const auto fp64_row = [](const std::vector<float>& q, const std::vector<ggml_fp16_t>& k,
                           const std::vector<ggml_fp16_t>& v, const std::vector<ggml_fp16_t>& mask,
                           std::size_t d, std::size_t dv, std::size_t hq, std::size_t hkv,
                           std::size_t rows, std::size_t cells, std::size_t row, std::size_t head,
                           float scale) {
    const std::size_t kvh = head / (hq / hkv);
    std::vector<double> logits(cells);
    double max_l = -std::numeric_limits<double>::infinity();
    for (std::size_t col = 0; col < cells; ++col) {
      const double mv = static_cast<double>(ggml_fp16_to_fp32(mask[row * cells + col]));
      if (!std::isfinite(mv)) {
        logits[col] = -std::numeric_limits<double>::infinity();
        continue;
      }
      double dot = 0.0;
      const std::size_t q_off = (head * rows + row) * d;
      const std::size_t k_off = (kvh * cells + col) * d;
      for (std::size_t i = 0; i < d; ++i) {
        dot += static_cast<double>(q[q_off + i]) *
               static_cast<double>(ggml_fp16_to_fp32(k[k_off + i]));
      }
      const double l = dot * static_cast<double>(scale) + mv;
      logits[col] = l;
      max_l = std::max(max_l, l);
    }
    double denom = 0.0;
    for (double& l : logits) {
      l = std::isfinite(l) ? std::exp(l - max_l) : 0.0;
      denom += l;
    }
    std::vector<double> out(dv, 0.0);
    for (std::size_t col = 0; col < cells; ++col) {
      if (logits[col] == 0.0) continue;
      const double w = logits[col] / denom;
      const std::size_t v_off = (kvh * cells + col) * dv;
      for (std::size_t i = 0; i < dv; ++i) {
        out[i] += w * static_cast<double>(ggml_fp16_to_fp32(v[v_off + i]));
      }
    }
    return out;
  };

  for (const ShapeCase& sc : cases) {
    SCOPED_TRACE(sc.name);
    const std::size_t q_n = sc.d * sc.rows * sc.hq;
    const std::size_t k_n = sc.d * sc.cells * sc.hkv;
    const std::size_t v_n = sc.dv * sc.cells * sc.hkv;
    const auto q_host = Normal(701, q_n, 0.25f);
    const auto k_f32 = Normal(702, k_n, 0.25f);
    std::vector<ggml_fp16_t> k_host(k_n);
    for (std::size_t i = 0; i < k_n; ++i) k_host[i] = ggml_fp32_to_fp16(k_f32[i]);
    std::vector<ggml_fp16_t> v_host(v_n);
    if (sc.d == 576 && sc.dv == 512) {
      for (std::size_t h = 0; h < sc.hkv; ++h) {
        for (std::size_t col = 0; col < sc.cells; ++col) {
          for (std::size_t i = 0; i < sc.dv; ++i) {
            v_host[(h * sc.cells + col) * sc.dv + i] = k_host[(h * sc.cells + col) * sc.d + i];
          }
        }
      }
    } else {
      const auto v_f32 = Normal(703, v_n, 0.25f);
      for (std::size_t i = 0; i < v_n; ++i) v_host[i] = ggml_fp32_to_fp16(v_f32[i]);
    }

    const auto i64 = [](std::size_t n) { return static_cast<std::int64_t>(n); };
    auto* q_dev = Place(
        ggml_new_tensor_4d(c(), GGML_TYPE_F32, i64(sc.d), i64(sc.rows), i64(sc.hq), 1), q_host);
    auto* k_dev = Place(
        ggml_new_tensor_4d(c(), GGML_TYPE_F16, i64(sc.d), i64(sc.cells), i64(sc.hkv), 1), k_host);
    ggml_tensor* v_dev = nullptr;
    if (sc.d == 576 && sc.dv == 512) {
      v_dev = ggml_view_4d(c(), k_dev, i64(sc.dv), i64(sc.cells), i64(sc.hkv), 1, k_dev->nb[1],
                           k_dev->nb[2], k_dev->nb[3], 0);
      TensorArena::Bind(v_dev, reinterpret_cast<std::uint64_t>(k_dev->data));
    } else {
      v_dev =
          Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, i64(sc.dv), i64(sc.cells), i64(sc.hkv), 1),
                v_host);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(sc.d));
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());

    // 1. Strictly causal mask with causal hint enabled (op_params[9] == 1).
    // 2. Non-causal bidirectional-block mask with causal hint disabled (default 0).
    for (const bool causal : {true, false}) {
      SCOPED_TRACE(causal ? "causal" : "non_causal");
      std::vector<ggml_fp16_t> mask_host(sc.cells * sc.rows, neg_inf);
      for (std::size_t r = 0; r < sc.rows; ++r) {
        const std::size_t hi = causal ? (r + 1) : sc.cells;
        for (std::size_t col = 0; col < hi; ++col) {
          mask_host[r * sc.cells + col] = zero;
        }
      }
      auto* m_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, i64(sc.cells), i64(sc.rows), 1, 1),
                          mask_host);
      auto* out = Place(ggml_flash_attn_ext(c(), q_dev, k_dev, v_dev, m_dev, scale, 0.0f, 0.0f));
      ggml_prec_set_acc(out, GGML_PREC_F32);
      EXPECT_FALSE(kg::FlashAttnCausalMask(out));
      if (causal) {
        kg::SetFlashAttnCausalMask(out);
        EXPECT_TRUE(kg::FlashAttnCausalMask(out));
      }

      const bool mla = sc.d == 576 || sc.d == 320;
      const bool common = !mla && sc.d != 512;
      auto ran = mla      ? kg::FlashAttnMmaMla(launch(), out)
                 : common ? kg::FlashAttnMmaCommon(launch(), out)
                          : kg::FlashAttnMma(launch(), out);
      ASSERT_TRUE(ran) << (ran ? "" : ran.error().detail);
      const auto got = Download<float>(out);

      // Verify sampled rows across the chunk (early, middle, late) and multiple heads.
      for (const std::size_t row :
           {std::size_t{0}, std::size_t{17}, std::size_t{511}, std::size_t{1023}}) {
        for (const std::size_t head : {std::size_t{0}, sc.hq - 1}) {
          const auto want = fp64_row(q_host, k_host, v_host, mask_host, sc.d, sc.dv, sc.hq, sc.hkv,
                                     sc.rows, sc.cells, row, head, scale);
          // ggml_flash_attn_ext output layout: [dv, hq, rows, 1].
          const std::size_t base = (row * sc.hq + head) * sc.dv;
          double max_err = 0.0;
          for (std::size_t i = 0; i < sc.dv; ++i) {
            ASSERT_TRUE(std::isfinite(got[base + i]) && std::isfinite(want[i]))
                << "non-finite at row=" << row << " head=" << head << " i=" << i;
            max_err = std::max(max_err, std::abs(static_cast<double>(got[base + i]) - want[i]));
          }
          EXPECT_LT(max_err, 5e-3) << "row=" << row << " head=" << head;
        }
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, GeGluBf16MatchesFp64AndGeGluThenBf16) {
  auto gelu_tanh_f64 = [](double x) {
    constexpr double kCoefA = 0.044715;
    constexpr double kSqrt2OverPi = 0.79788456080286535587989211986876;
    return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * x * (1.0 + kCoefA * x * x)));
  };
  for (const std::int64_t n : {std::int64_t{1024}, std::int64_t{1027}}) {
    SCOPED_TRACE(n);
    std::vector<float> g_f32(static_cast<std::size_t>(n));
    std::vector<float> u_f32(static_cast<std::size_t>(n));
    std::vector<ggml_bf16_t> g_bf16(static_cast<std::size_t>(n));
    std::vector<ggml_bf16_t> u_bf16(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
      const float gv = static_cast<float>((i % 37) - 18) * 0.17f;
      const float uv = static_cast<float>((i % 29) - 14) * 0.13f;
      g_f32[static_cast<std::size_t>(i)] = gv;
      u_f32[static_cast<std::size_t>(i)] = uv;
      g_bf16[static_cast<std::size_t>(i)] = ggml_fp32_to_bf16(gv);
      u_bf16[static_cast<std::size_t>(i)] = ggml_fp32_to_bf16(uv);
    }
    // F32 inputs: compare against ggml_geglu_split -> Bf16 and FP64 truth.
    auto* g_dev = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, n, 1), g_f32);
    auto* u_dev = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, n, 1), u_f32);
    auto* fused = Place(kg::GeGluBf16(c(), g_dev, u_dev));
    auto* sep_f32 = Place(ggml_geglu_split(c(), g_dev, u_dev));
    auto* sep_bf16 = Place(kg::ToBf16(c(), sep_f32));
    ASSERT_TRUE(kg::RunGeGluBf16(launch(), fused));
    ASSERT_TRUE(kg::GeGlu(launch(), sep_f32));
    ASSERT_TRUE(kg::RunBf16(launch(), sep_bf16));
    const auto got_fused = Download<ggml_bf16_t>(fused);
    const auto got_sep = Download<ggml_bf16_t>(sep_bf16);
    for (std::size_t i = 0; i < got_fused.size(); ++i) {
      const float fv = ggml_bf16_to_fp32(got_fused[i]);
      const float sv = ggml_bf16_to_fp32(got_sep[i]);
      const double want = gelu_tanh_f64(g_f32[i]) * u_f32[i];
      EXPECT_LE(std::abs(fv - sv), std::max(1e-5f, std::abs(sv) * 1e-2f)) << "i=" << i;
      EXPECT_LE(std::abs(static_cast<double>(fv) - want), std::max(5e-3, std::abs(want) * 1e-2))
          << "i=" << i;
    }
    // BF16 inputs (Vec8 when n % 8 == 0, scalar tail when odd).
    auto* gb_dev = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, n, 1), g_bf16);
    auto* ub_dev = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, n, 1), u_bf16);
    auto* bf16_out = Place(kg::GeGluBf16(c(), gb_dev, ub_dev));
    ASSERT_TRUE(kg::RunGeGluBf16(launch(), bf16_out));
    const auto got_bf16 = Download<ggml_bf16_t>(bf16_out);
    for (std::size_t i = 0; i < got_bf16.size(); ++i) {
      const float fv = ggml_bf16_to_fp32(got_bf16[i]);
      const double want =
          gelu_tanh_f64(ggml_bf16_to_fp32(g_bf16[i])) * ggml_bf16_to_fp32(u_bf16[i]);
      EXPECT_LE(std::abs(static_cast<double>(fv) - want), std::max(5e-3, std::abs(want) * 1e-2))
          << "i=" << i;
    }
  }
}

TEST_F(GgmlExtOpsTest, SwiGluF16AndGeGluF16MatchFp64AndReferencePaths) {
  auto silu_f64 = [](double x) { return x / (1.0 + std::exp(-x)); };
  auto gelu_tanh_f64 = [](double x) {
    constexpr double kCoefA = 0.044715;
    constexpr double kSqrt2OverPi = 0.79788456080286535587989211986876;
    return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * x * (1.0 + kCoefA * x * x)));
  };
  // Covers Vec8 (n=1024), pair-aligned (n=1026), odd-tail (n=1027), and unaligned scalar fallback.
  for (const std::int64_t n : {std::int64_t{1024}, std::int64_t{1026}, std::int64_t{1027}}) {
    SCOPED_TRACE(n);
    std::vector<float> g_f32(static_cast<std::size_t>(n + 1));
    std::vector<float> u_f32(static_cast<std::size_t>(n + 1));
    std::vector<ggml_fp16_t> g_f16(static_cast<std::size_t>(n + 1));
    std::vector<ggml_fp16_t> u_f16(static_cast<std::size_t>(n + 1));
    for (std::int64_t i = 0; i <= n; ++i) {
      const float gv = static_cast<float>((i % 37) - 18) * 0.17f;
      const float uv = static_cast<float>((i % 29) - 14) * 0.13f;
      g_f32[static_cast<std::size_t>(i)] = gv;
      u_f32[static_cast<std::size_t>(i)] = uv;
      g_f16[static_cast<std::size_t>(i)] = ggml_fp32_to_fp16(gv);
      u_f16[static_cast<std::size_t>(i)] = ggml_fp32_to_fp16(uv);
    }
    auto* gf32_base = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, n + 1, 1), g_f32);
    auto* uf32_base = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, n + 1, 1), u_f32);
    auto* gf16_base = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, n + 1, 1), g_f16);
    auto* uf16_base = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, n + 1, 1), u_f16);
    // Offset 0 = aligned (Vec8 / pair); offset 1 element = 2B (F16) or 4B (F32) unaligned scalar.
    for (const std::size_t elem_off : {std::size_t{0}, std::size_t{1}}) {
      SCOPED_TRACE(elem_off);
      auto* gf32 = ggml_view_2d(c(), gf32_base, n, 1, static_cast<std::size_t>(n) * sizeof(float),
                                elem_off * sizeof(float));
      auto* uf32 = ggml_view_2d(c(), uf32_base, n, 1, static_cast<std::size_t>(n) * sizeof(float),
                                elem_off * sizeof(float));
      auto* gf16 =
          ggml_view_2d(c(), gf16_base, n, 1, static_cast<std::size_t>(n) * sizeof(ggml_fp16_t),
                       elem_off * sizeof(ggml_fp16_t));
      auto* uf16 =
          ggml_view_2d(c(), uf16_base, n, 1, static_cast<std::size_t>(n) * sizeof(ggml_fp16_t),
                       elem_off * sizeof(ggml_fp16_t));

      auto* swi_f32_out = Place(kg::SwiGluF16(c(), gf32, uf32));
      auto* swi_f16_out = Place(kg::SwiGluF16(c(), gf16, uf16));
      auto* ge_f32_out = Place(kg::GeGluF16(c(), gf32, uf32));
      auto* ge_f16_out = Place(kg::GeGluF16(c(), gf16, uf16));
      ASSERT_TRUE(kg::RunSwiGluF16(launch(), swi_f32_out));
      ASSERT_TRUE(kg::RunSwiGluF16(launch(), swi_f16_out));
      ASSERT_TRUE(kg::RunGeGluF16(launch(), ge_f32_out));
      ASSERT_TRUE(kg::RunGeGluF16(launch(), ge_f16_out));

      const auto got_swi_f32 = Download<ggml_fp16_t>(swi_f32_out);
      const auto got_swi_f16 = Download<ggml_fp16_t>(swi_f16_out);
      const auto got_ge_f32 = Download<ggml_fp16_t>(ge_f32_out);
      const auto got_ge_f16 = Download<ggml_fp16_t>(ge_f16_out);
      for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
        const double g32 = g_f32[i + elem_off];
        const double u32 = u_f32[i + elem_off];
        const double g16 = ggml_fp16_to_fp32(g_f16[i + elem_off]);
        const double u16 = ggml_fp16_to_fp32(u_f16[i + elem_off]);
        const double want_swi_f32 = silu_f64(g32) * u32;
        const double want_swi_f16 = silu_f64(g16) * u16;
        const double want_ge_f32 = gelu_tanh_f64(g32) * u32;
        const double want_ge_f16 = gelu_tanh_f64(g16) * u16;
        EXPECT_LE(std::abs(static_cast<double>(ggml_fp16_to_fp32(got_swi_f32[i])) - want_swi_f32),
                  std::max(2e-3, std::abs(want_swi_f32) * 3e-3))
            << "swi f32 i=" << i;
        EXPECT_LE(std::abs(static_cast<double>(ggml_fp16_to_fp32(got_swi_f16[i])) - want_swi_f16),
                  std::max(2e-3, std::abs(want_swi_f16) * 3e-3))
            << "swi f16 i=" << i;
        EXPECT_LE(std::abs(static_cast<double>(ggml_fp16_to_fp32(got_ge_f32[i])) - want_ge_f32),
                  std::max(2e-3, std::abs(want_ge_f32) * 3e-3))
            << "ge f32 i=" << i;
        EXPECT_LE(std::abs(static_cast<double>(ggml_fp16_to_fp32(got_ge_f16[i])) - want_ge_f16),
                  std::max(2e-3, std::abs(want_ge_f16) * 3e-3))
            << "ge f16 i=" << i;
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, OwnerCommonAsymmetricHead192DecodeMatchesFp64) {
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  if (arch < 80) GTEST_SKIP() << "owner common MMA requires sm_80+";
  const auto registry = llmp::execution::Registry::Create(kg::Implementations()).value();
  struct Case {
    std::uint64_t heads;
    std::uint64_t kv;
    int expected_group;
  };
  for (const Case test : {Case{32, 4, 8}, Case{64, 4, 16}}) {
    constexpr std::uint64_t dkq = 192;
    constexpr std::uint64_t dv = 128;
    constexpr std::uint64_t rows = 1;
    constexpr std::uint64_t owners = 4;
    constexpr std::uint64_t cells = 256;
    constexpr std::uint64_t mask_rows = 32;
    SCOPED_TRACE(
        std::format("DKQ{} DV{} H{} KV{} G{}", dkq, dv, test.heads, test.kv, test.expected_group));
    EXPECT_TRUE(kg::OwnerCommonScaledPays(
        static_cast<std::int64_t>(dkq), static_cast<std::int64_t>(dv),
        static_cast<std::int64_t>(rows), static_cast<std::int64_t>(test.heads),
        static_cast<std::int64_t>(test.kv), 0.0F, true, 1024, static_cast<std::int64_t>(owners)));
    ir::Builder b;
    b.SetOwner(0);
    const auto q_input =
        b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({dkq, test.heads, rows, owners})));
    const auto query = b.Permute(q_input, {0, 2, 1, 3});
    const auto mask =
        b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({cells, mask_rows, 1, owners})));
    std::vector<ir::TensorId> sources{query, mask}, parents;
    for (std::uint64_t n = 0; n < 2 * owners; ++n) {
      const std::uint64_t hd = n < owners ? dkq : dv;
      const auto parent =
          b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({hd, test.kv, cells + 1, 1})));
      parents.push_back(parent);
      const auto view = b.View(parent, ir::ShapeOf({hd, test.kv, cells, 1}), b.tensor(parent).nb,
                               hd * test.kv * sizeof(ggml_fp16_t));
      sources.push_back(b.Permute(view, {0, 2, 1, 3}));
    }
    const auto output =
        b.Fused(ir::FusedKind::kOwnerAttention, sources,
                ir::OwnerAttnParams{.attn = {.scale = 1.0F / std::sqrt(static_cast<float>(dkq))},
                                    .owners = static_cast<std::uint32_t>(owners),
                                    .cohort = static_cast<std::uint32_t>(owners)})[0];
    b.Output(output);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    const std::vector<ir::TensorId> staged(graph->inputs().begin(), graph->inputs().end());
    auto plan = pl::Plan(graph->Clone(), registry, {.device_class = "owner-test", .arch = arch}, {},
                         {.staged = staged,
                          .written = kg::WrittenBytes,
                          .within = kg::WithinRoot,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_EQ(plan->steps.size(), 1U);
    ASSERT_EQ(registry.at(plan->steps[0].implementation).name, kg::kFlashAttnOwnersCommonName);
    const co::GraphBuildIO io{
        .graph = *graph, .inputs = graph->inputs(), .outputs = graph->outputs(), .weights = {}};
    kn::Addresses addresses{};
    addresses.activation_alignment = 256;
    const auto choices = kg::DeviceChoicesOf(launch());
    auto measured = kg::LowerStep({*plan, io, addresses}, registry, choices);
    ASSERT_TRUE(measured) << measured.error().detail;
    addresses.activation_bytes = std::max(plan->placement.extent, measured->extent);
    addresses.activations = Allocate(addresses.activation_bytes);
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, choices);
    ASSERT_TRUE(lowered) << lowered.error().detail;
    auto* node = lowered->plan.steps[0].nodes[0];
    auto inputs = kg::FlashAttnOwnersCommonFromNode(node);
    ASSERT_TRUE(inputs) << inputs.error().detail;
    auto geometry = kg::PlanFlashAttnOwnersCommon(launch(), *inputs);
    ASSERT_TRUE(geometry) << geometry.error().detail;
    EXPECT_EQ(geometry->group, test.expected_group);
    auto scratch = kg::PlanScratch(launch(), lowered->plan);
    ASSERT_TRUE(scratch) << scratch.error().detail;
    const auto workspace = Allocate(*scratch);
    auto paid = LaunchContext::Create(0, *execution_, stream_,
                                      {.base = workspace, .size = Bytes(*scratch)});
    ASSERT_TRUE(paid);
    auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
    ASSERT_TRUE(bound) << bound.error().detail;
    const auto run = [&](LaunchContext& context) { return bound->Run(context); };
    auto captured = (*paid)->Capture(run);
    ASSERT_TRUE(captured) << captured.error().detail;

    auto qdata = Normal(9100 + test.heads, dkq * test.heads * rows * owners, 0.25F);
    std::vector<std::vector<ggml_fp16_t>> cache;
    for (std::size_t n = 0; n < parents.size(); ++n) {
      const std::uint64_t hd = n < owners ? dkq : dv;
      cache.push_back(Halves(Normal(9200 + n, hd * test.kv * (cells + 1), 0.25F)));
    }
    std::vector<ggml_fp16_t> masks(cells * mask_rows * owners, ggml_fp32_to_fp16(-INFINITY));
    for (std::uint64_t o = 0; o < owners; ++o) {
      const std::uint64_t vis = 37 + o * 19;
      std::fill_n(masks.begin() + static_cast<std::ptrdiff_t>(o * mask_rows * cells), vis,
                  ggml_fp16_t{0});
    }
    const auto upload = [&](ir::TensorId tensor, auto& data) {
      const auto at = std::ranges::find(lowered->inputs, tensor, &kn::InputSlot::tensor);
      ASSERT_NE(at, lowered->inputs.end());
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(at->device_address), data.data(), at->bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    };
    upload(q_input, qdata);
    upload(mask, masks);
    for (std::size_t n = 0; n < parents.size(); ++n) upload(parents[n], cache[n]);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_TRUE(run(**paid));
    const auto eager = Download(node);
    const double scale = 1.0 / std::sqrt(static_cast<double>(dkq));
    std::vector<double> want(eager.size(), 0.0);
    for (std::uint64_t o = 0; o < owners; ++o) {
      const std::uint64_t vis = 37 + o * 19;
      for (std::uint64_t h = 0; h < test.heads; ++h) {
        std::vector<double> logits(vis);
        const auto qoff = (o * test.heads + h) * dkq;
        const auto ooff = (o * test.heads + h) * dv;
        for (std::uint64_t cell = 0; cell < vis; ++cell) {
          const auto koff = ((cell + 1) * test.kv + h / (test.heads / test.kv)) * dkq;
          double dot = 0.0;
          for (std::uint64_t i = 0; i < dkq; ++i)
            dot += static_cast<double>(qdata[qoff + i]) * ggml_fp16_to_fp32(cache[o][koff + i]);
          logits[cell] = dot * scale;
        }
        const double maximum = *std::ranges::max_element(logits);
        double sum = 0.0;
        for (auto& value : logits) {
          value = std::exp(value - maximum);
          sum += value;
        }
        for (std::uint64_t cell = 0; cell < vis; ++cell) {
          const auto voff = ((cell + 1) * test.kv + h / (test.heads / test.kv)) * dv;
          for (std::uint64_t i = 0; i < dv; ++i)
            want[ooff + i] += logits[cell] / sum * ggml_fp16_to_fp32(cache[owners + o][voff + i]);
        }
      }
    }
    ExpectNmse(eager, want, kFlashAttnNmse, "asymmetric DKQ=192 DV=128 owner common MMA");
    ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(workspace), 0xFF, *scratch), cudaSuccess);
    ASSERT_EQ(cudaMemset(node->data, 0xFF, ggml_nbytes(node)), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_TRUE((*paid)->Launch(*captured));
    EXPECT_EQ(Download(node), eager);
  }
}

TEST_F(GgmlExtOpsTest, FlashAttnFa2SoftcapMatchesFp64) {
  constexpr std::size_t d = 128;
  constexpr std::size_t hq = 4;
  constexpr std::size_t hkv = 2;
  constexpr std::size_t rows = 128;
  constexpr std::size_t cells = 256;
  constexpr float scale = 1.0f / 12.0f;  // 1 / sqrt(144), Gemma 2 27B
  constexpr float softcap = 50.0f;

  std::vector<float> q_host(d * rows * hq);
  std::vector<ggml_fp16_t> k_host(d * cells * hkv);
  std::vector<ggml_fp16_t> v_host(d * cells * hkv);
  for (std::size_t i = 0; i < q_host.size(); ++i)
    q_host[i] = static_cast<float>(static_cast<int>((i * 17) % 23) - 11) * 0.15f;
  for (std::size_t i = 0; i < k_host.size(); ++i)
    k_host[i] = ggml_fp32_to_fp16(static_cast<float>(static_cast<int>((i * 13) % 19) - 9) * 0.15f);
  for (std::size_t i = 0; i < v_host.size(); ++i)
    v_host[i] = ggml_fp32_to_fp16(static_cast<float>(static_cast<int>((i * 11) % 17) - 8) * 0.12f);

  const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
  const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
  std::vector<ggml_fp16_t> mask_host(cells * rows, neg_inf);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t col = 0; col <= r + 128; ++col) {
      mask_host[r * cells + col] = zero;
    }
  }

  auto* q_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, rows, hq, 1), q_host);
  auto* k_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, hkv, 1), k_host);
  auto* v_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, hkv, 1), v_host);
  auto* m_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, cells, rows, 1, 1), mask_host);
  auto* out = Place(ggml_flash_attn_ext(c(), q_dev, k_dev, v_dev, m_dev, scale, 0.0f, softcap));
  ggml_prec_set_acc(out, GGML_PREC_F32);
  ASSERT_TRUE(kg::FlashAttnFa2(launch(), out));
  // Subnormal softcap whose reciprocal overflows must be rejected.
  auto* bad = Place(ggml_flash_attn_ext(c(), q_dev, k_dev, v_dev, m_dev, scale, 0.0f,
                                        std::numeric_limits<float>::denorm_min()));
  EXPECT_FALSE(kg::CheckFlashAttnFa2(bad));
  const auto got = Download<float>(out);

  for (const std::size_t row : {std::size_t{0}, std::size_t{19}, std::size_t{127}}) {
    for (const std::size_t head : {std::size_t{0}, hq - 1}) {
      const std::size_t kv_head = head / (hq / hkv);
      std::vector<double> scores(cells, -std::numeric_limits<double>::infinity());
      double mx = -std::numeric_limits<double>::infinity();
      for (std::size_t col = 0; col < cells; ++col) {
        const double mval = ggml_fp16_to_fp32(mask_host[row * cells + col]);
        if (!std::isfinite(mval)) continue;
        double dot = 0.0;
        for (std::size_t i = 0; i < d; ++i) {
          const double qv = q_host[(head * rows + row) * d + i];
          const double kv = ggml_fp16_to_fp32(k_host[(kv_head * cells + col) * d + i]);
          dot += qv * kv;
        }
        const double s =
            static_cast<double>(softcap) * std::tanh(dot * static_cast<double>(scale) / softcap) +
            mval;
        scores[col] = s;
        mx = std::max(mx, s);
      }
      double sum = 0.0;
      for (double& s : scores) {
        s = std::isfinite(s) ? std::exp(s - mx) : 0.0;
        sum += s;
      }
      double max_err = 0.0;
      for (std::size_t i = 0; i < d; ++i) {
        double acc = 0.0;
        for (std::size_t col = 0; col < cells; ++col) {
          acc += (scores[col] / sum) * ggml_fp16_to_fp32(v_host[(kv_head * cells + col) * d + i]);
        }
        const float gv = got[(row * hq + head) * d + i];
        ASSERT_TRUE(std::isfinite(gv) && std::isfinite(acc))
            << "non-finite at row=" << row << " head=" << head << " i=" << i;
        max_err = std::max(max_err, std::abs(static_cast<double>(gv) - acc));
      }
      EXPECT_LT(max_err, 5e-3) << "row=" << row << " head=" << head;
    }
  }
}

TEST_F(GgmlExtOpsTest, FlashAttnFa2SplitD512MatchesFp64) {
  constexpr std::size_t d = 512;
  constexpr std::size_t hq = 8;
  constexpr std::size_t hkv = 2;
  constexpr std::size_t rows = 130;
  constexpr std::size_t cells = 256;
  constexpr float scale = 1.0f / 22.627417f;  // 1 / sqrt(512)

  std::vector<float> q_host(d * rows * hq);
  std::vector<ggml_fp16_t> k_host(d * cells * hkv);
  std::vector<ggml_fp16_t> v_host(d * cells * hkv);
  for (std::size_t i = 0; i < q_host.size(); ++i)
    q_host[i] = static_cast<float>(static_cast<int>((i * 17) % 23) - 11) * 0.08f;
  for (std::size_t i = 0; i < k_host.size(); ++i)
    k_host[i] = ggml_fp32_to_fp16(static_cast<float>(static_cast<int>((i * 13) % 19) - 9) * 0.08f);
  for (std::size_t i = 0; i < v_host.size(); ++i)
    v_host[i] = ggml_fp32_to_fp16(static_cast<float>(static_cast<int>((i * 11) % 17) - 8) * 0.10f);

  const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
  const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
  std::vector<ggml_fp16_t> mask_host(cells * rows, neg_inf);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t col = 0; col <= r + 64 && col < cells; ++col) {
      mask_host[r * cells + col] = zero;
    }
  }

  auto* q_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, rows, hq, 1), q_host);
  auto* k_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, hkv, 1), k_host);
  auto* v_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, hkv, 1), v_host);
  auto* m_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, cells, rows, 1, 1), mask_host);
  auto* out = Place(ggml_flash_attn_ext(c(), q_dev, k_dev, v_dev, m_dev, scale, 0.0f, 0.0f));
  ggml_prec_set_acc(out, GGML_PREC_F32);
  ASSERT_TRUE(kg::CheckFlashAttnFa2(out).has_value());
  ASSERT_TRUE(kg::FlashAttnFa2(launch(), out).has_value());
  const auto got = Download<float>(out);

  for (const std::size_t row : {std::size_t{0}, std::size_t{63}, std::size_t{64}, rows - 1}) {
    for (const std::size_t head : {std::size_t{0}, std::size_t{3}, hq - 1}) {
      const std::size_t kv_head = head / (hq / hkv);
      std::vector<double> scores(cells, -std::numeric_limits<double>::infinity());
      double mx = -std::numeric_limits<double>::infinity();
      for (std::size_t col = 0; col < cells; ++col) {
        const double mval = ggml_fp16_to_fp32(mask_host[row * cells + col]);
        if (!std::isfinite(mval)) continue;
        double dot = 0.0;
        for (std::size_t i = 0; i < d; ++i) {
          dot += static_cast<double>(q_host[(head * rows + row) * d + i]) *
                 static_cast<double>(ggml_fp16_to_fp32(k_host[(kv_head * cells + col) * d + i]));
        }
        const double s = dot * static_cast<double>(scale) + mval;
        scores[col] = s;
        mx = std::max(mx, s);
      }
      double sum = 0.0;
      for (double& s : scores) {
        s = std::isfinite(s) ? std::exp(s - mx) : 0.0;
        sum += s;
      }
      double max_err = 0.0;
      for (std::size_t i = 0; i < d; ++i) {
        double acc = 0.0;
        for (std::size_t col = 0; col < cells; ++col) {
          acc += (scores[col] / sum) * ggml_fp16_to_fp32(v_host[(kv_head * cells + col) * d + i]);
        }
        const float gv = got[(row * hq + head) * d + i];
        ASSERT_TRUE(std::isfinite(gv) && std::isfinite(acc))
            << "non-finite at row=" << row << " head=" << head << " i=" << i;
        max_err = std::max(max_err, std::abs(static_cast<double>(gv) - acc));
      }
      EXPECT_LT(max_err, 5e-3) << "row=" << row << " head=" << head;
    }
  }
}

TEST_F(GgmlExtOpsTest, FlashAttnFa2AnalyticalMaskMatches2D) {
  constexpr std::size_t d = 128;
  constexpr std::size_t hq = 4;
  constexpr std::size_t hkv = 2;
  constexpr std::size_t rows = 130;
  constexpr std::size_t cells = 256;
  constexpr float scale = 1.0f / 11.313708f;

  std::vector<float> q_host(d * rows * hq);
  std::vector<ggml_fp16_t> k_host(d * cells * hkv);
  std::vector<ggml_fp16_t> v_host(d * cells * hkv);
  for (std::size_t i = 0; i < q_host.size(); ++i)
    q_host[i] = static_cast<float>(static_cast<int>((i * 17) % 23) - 11) * 0.12f;
  for (std::size_t i = 0; i < k_host.size(); ++i)
    k_host[i] = ggml_fp32_to_fp16(static_cast<float>(static_cast<int>((i * 13) % 19) - 9) * 0.12f);
  for (std::size_t i = 0; i < v_host.size(); ++i)
    v_host[i] = ggml_fp32_to_fp16(static_cast<float>(static_cast<int>((i * 11) % 17) - 8) * 0.10f);

  auto* q_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, rows, hq, 1), q_host);
  auto* k_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, hkv, 1), k_host);
  auto* v_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, hkv, 1), v_host);

  // 1. CausalRingMask cases (causal, window, wrapped ring window, block/ahead, frozen).
  struct RingCase {
    const char* name;
    int first;
    int capacity;
    int window;
    int limit;
    kg::MaskPolicy policy;
    int pos_base;
  };
  const std::array<RingCase, 5> ring_cases{{
      {"causal", 0, 256, 0, 512, kg::MaskPolicy::kCausal, 0},
      {"window_unwrapped", 0, 256, 64, 512, kg::MaskPolicy::kCausal, 32},
      {"window_wrapped", 0, 256, 96, 1024, kg::MaskPolicy::kCausal, 200},
      {"ahead_block", 0, 256, 64, 512, kg::MaskPolicy::kBlock, 64},
      {"frozen", 0, 256, 96, 512, kg::MaskPolicy::kFrozen, 128},
  }};
  for (const auto& rc : ring_cases) {
    SCOPED_TRACE(rc.name);
    std::vector<std::int32_t> pos_host(rows);
    for (std::size_t r = 0; r < rows; ++r) {
      pos_host[r] = rc.pos_base + static_cast<std::int32_t>(r);
    }
    auto* pos_dev = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows), pos_host);
    auto* cm_node = Place(kg::CausalRingMask(c(), pos_dev, cells, rc.first, static_cast<int>(rows),
                                             rc.capacity, rc.window, rc.limit,
                                             kg::CausalMaskRows::kExact, GGML_TYPE_F16, rc.policy));
    ASSERT_TRUE(kg::RunCausalMask(launch(), cm_node).has_value());
    const auto mask_2d_host = Download<ggml_fp16_t>(cm_node);
    // Overwrite cm_node with NaN so any read of the 2D buffer fails loudly.
    std::vector<ggml_fp16_t> poison(mask_2d_host.size(),
                                    ggml_fp32_to_fp16(std::numeric_limits<float>::quiet_NaN()));
    auto* cm_poison =
        Place(kg::CausalRingMask(c(), pos_dev, cells, rc.first, static_cast<int>(rows), rc.capacity,
                                 rc.window, rc.limit, kg::CausalMaskRows::kExact, GGML_TYPE_F16,
                                 rc.policy),
              poison);
    auto* plain_mask = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, cells, rows, 1, 1), mask_2d_host);
    auto* out_2d = Place(ggml_flash_attn_ext(c(), q_dev, k_dev, v_dev, plain_mask, scale, 0.0f, 0.0f));
    auto* out_ana =
        Place(ggml_flash_attn_ext(c(), q_dev, k_dev, v_dev, cm_poison, scale, 0.0f, 0.0f));
    ggml_prec_set_acc(out_2d, GGML_PREC_F32);
    ggml_prec_set_acc(out_ana, GGML_PREC_F32);
    ASSERT_TRUE(kg::FlashAttnFa2AnalyticalMaskEligible(cm_poison));
    ASSERT_TRUE(kg::FlashAttnFa2(launch(), out_2d).has_value());
    ASSERT_TRUE(kg::FlashAttnFa2(launch(), out_ana).has_value());
    EXPECT_EQ(Download<float>(out_ana), Download<float>(out_2d));
  }

  // 2. General AnalyticalMaskKind::kPositions modes (kCausal, kWindow, chunked kWindow, kAhead,
  //    kBidirectional, and q_end bidirectional spans creating kMixed tiles).
  struct PosCase {
    const char* name;
    kg::fa2::PositionMaskMode mode;
    int window;
    bool chunked;
    bool use_q_end;
  };
  const std::array<PosCase, 6> pos_cases{{
      {"pos_causal", kg::fa2::PositionMaskMode::kCausal, 0, false, false},
      {"pos_window", kg::fa2::PositionMaskMode::kWindow, 64, false, false},
      {"pos_window_chunked", kg::fa2::PositionMaskMode::kWindow, 64, true, false},
      {"pos_ahead", kg::fa2::PositionMaskMode::kAhead, 64, false, false},
      {"pos_bidirectional", kg::fa2::PositionMaskMode::kBidirectional, 80, false, false},
      {"pos_q_end_spans", kg::fa2::PositionMaskMode::kWindow, 96, false, true},
  }};
  const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
  const ggml_fp16_t ninf_h = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
  std::vector<std::int32_t> q_pos_h(rows), q_end_h(rows), c_pos_h(cells);
  for (std::size_t r = 0; r < rows; ++r) {
    q_pos_h[r] = static_cast<std::int32_t>(32 + r);
    // Inject a bidirectional span on rows [40..75].
    q_end_h[r] = (r >= 40 && r <= 75) ? static_cast<std::int32_t>(32 + 75) : q_pos_h[r];
  }
  for (std::size_t col = 0; col < cells; ++col) {
    c_pos_h[col] = col < 200 ? static_cast<std::int32_t>(col) : -1;
  }
  auto* qp_dev = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows), q_pos_h);
  auto* qe_dev = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows), q_end_h);
  auto* cp_dev = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, cells), c_pos_h);

  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, launch().device()), cudaSuccess);
  const int cc = prop.major * 10 + prop.minor;
  const int sms = prop.multiProcessorCount;
  const auto native_stream =
      static_cast<cudaStream_t>(execution_->Submission(stream_).value().handle);
  const auto tile = kg::fa2::TileFor(d, cc, sms, rows, hq, /*masked=*/true);
  ASSERT_GT(tile.block_m, 0);
  const std::size_t cls_bytes = kg::fa2::TileClassBytes(tile, rows, cells, 1);
  auto* cls_dev = Place(ggml_new_tensor_1d(
      c(), GGML_TYPE_I32, static_cast<std::int64_t>(cls_bytes / sizeof(std::int32_t))));

  for (const auto& pc : pos_cases) {
    SCOPED_TRACE(pc.name);
    std::vector<ggml_fp16_t> mask_host(cells * rows, ninf_h);
    for (std::size_t r = 0; r < rows; ++r) {
      const std::int64_t p = q_pos_h[r];
      const std::int64_t e = pc.use_q_end ? q_end_h[r] : p;
      for (std::size_t col = 0; col < cells; ++col) {
        const std::int64_t cp = c_pos_h[col];
        bool vis = false;
        if (cp >= 0) {
          switch (pc.mode) {
            case kg::fa2::PositionMaskMode::kCausal:
              vis = cp <= e;
              break;
            case kg::fa2::PositionMaskMode::kWindow: {
              const auto w = static_cast<std::uint64_t>(pc.window);
              vis = cp <= e &&
                    (pc.chunked ? (p >= 0 && (static_cast<std::uint64_t>(p) / w) ==
                                                 (static_cast<std::uint64_t>(cp) / w))
                                : (p - cp < pc.window));
              break;
            }
            case kg::fa2::PositionMaskMode::kAhead:
              vis = cp > p || pc.window == 0 || (p - cp < pc.window);
              break;
            case kg::fa2::PositionMaskMode::kBidirectional:
              vis = pc.window == 0 || std::abs(p - cp) < pc.window;
              break;
            case kg::fa2::PositionMaskMode::kBlock:
              vis = false;
              break;
          }
        }
        if (vis) mask_host[r * cells + col] = zero_h;
      }
    }
    auto* m_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, cells, rows, 1, 1), mask_host);
    auto* out_2d = Place(ggml_flash_attn_ext(c(), q_dev, k_dev, v_dev, m_dev, scale, 0.0f, 0.0f));
    ggml_prec_set_acc(out_2d, GGML_PREC_F32);
    ASSERT_TRUE(kg::FlashAttnFa2(launch(), out_2d).has_value());

    auto* out_ana = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, hq, rows, 1));
    kg::fa2::Args args;
    args.q = q_dev->data;
    args.k = k_dev->data;
    args.v = v_dev->data;
    args.mask = nullptr;
    args.o = out_ana->data;
    args.classes = static_cast<std::uint32_t*>(cls_dev->data);
    args.q_row = static_cast<std::int64_t>(q_dev->nb[1] / sizeof(float));
    args.q_head = static_cast<std::int64_t>(q_dev->nb[2] / sizeof(float));
    args.k_row = static_cast<std::int64_t>(k_dev->nb[1] / sizeof(ggml_fp16_t));
    args.k_head = static_cast<std::int64_t>(k_dev->nb[2] / sizeof(ggml_fp16_t));
    args.v_row = static_cast<std::int64_t>(v_dev->nb[1] / sizeof(ggml_fp16_t));
    args.v_head = static_cast<std::int64_t>(v_dev->nb[2] / sizeof(ggml_fp16_t));
    args.o_head = static_cast<std::int64_t>(out_ana->nb[1] / sizeof(float));
    args.o_row = static_cast<std::int64_t>(out_ana->nb[2] / sizeof(float));
    args.rows = static_cast<int>(rows);
    args.cells = static_cast<int>(cells);
    args.heads = static_cast<int>(hq);
    args.kv_heads = static_cast<int>(hkv);
    args.scale = scale;
    args.analytical_mask = {
        .kind = kg::fa2::AnalyticalMaskKind::kPositions,
        .mode = pc.mode,
        .chunked = pc.chunked,
        .q_pos = static_cast<const std::int32_t*>(qp_dev->data),
        .cell_pos = static_cast<const std::int32_t*>(cp_dev->data),
        .q_end = pc.use_q_end ? static_cast<const std::int32_t*>(qe_dev->data) : nullptr,
        .rows = static_cast<int>(rows),
        .window = pc.window,
    };
    ASSERT_TRUE(kg::fa2::Launch(args, d, cc, sms, native_stream));
    ASSERT_EQ(cudaStreamSynchronize(native_stream), cudaSuccess);
    EXPECT_EQ(Download<float>(out_ana), Download<float>(out_2d));
  }
}

TEST_F(GgmlExtOpsTest, FlashAttnFa2HalfIoBitExact) {
  for (const std::size_t d : {std::size_t{128}, std::size_t{512}}) {
    SCOPED_TRACE(d);
    const auto d64 = static_cast<std::int64_t>(d);
    constexpr std::size_t hq = 4;
    constexpr std::size_t hkv = 2;
    constexpr std::size_t rows = 130;
    constexpr std::size_t cells = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> q_f32_host(d * rows * hq);
    std::vector<ggml_fp16_t> q_f16_host(d * rows * hq);
    std::vector<ggml_fp16_t> k_host(d * cells * hkv);
    std::vector<ggml_fp16_t> v_host(d * cells * hkv);
    for (std::size_t i = 0; i < q_f32_host.size(); ++i) {
      q_f32_host[i] = static_cast<float>(static_cast<int>((i * 19) % 29) - 14) * 0.11f;
      q_f16_host[i] = ggml_fp32_to_fp16(q_f32_host[i]);
    }
    for (std::size_t i = 0; i < k_host.size(); ++i)
      k_host[i] = ggml_fp32_to_fp16(static_cast<float>(static_cast<int>((i * 13) % 19) - 9) * 0.10f);
    for (std::size_t i = 0; i < v_host.size(); ++i)
      v_host[i] = ggml_fp32_to_fp16(static_cast<float>(static_cast<int>((i * 11) % 17) - 8) * 0.10f);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    std::vector<ggml_fp16_t> mask_host(cells * rows, neg_inf);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t col = 0; col <= r + 64 && col < cells; ++col) {
        mask_host[r * cells + col] = zero;
      }
    }

    auto* q_f32 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d64, rows, hq, 1), q_f32_host);
    auto* q_f16 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d64, rows, hq, 1), q_f16_host);
    auto* k_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d64, cells, hkv, 1), k_host);
    auto* v_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d64, cells, hkv, 1), v_host);
    auto* m_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, cells, rows, 1, 1), mask_host);

    auto* out_ref = Place(ggml_flash_attn_ext(c(), q_f32, k_dev, v_dev, m_dev, scale, 0.0f, 0.0f));
    ggml_prec_set_acc(out_ref, GGML_PREC_F32);
    ASSERT_TRUE(kg::FlashAttnFa2(launch(), out_ref).has_value());
    const auto ref_f32 = Download<float>(out_ref);

    // 1. Direct F16 Q -> F32 O must be 100% bit-exact with F32 Q -> F32 O.
    auto* out_q16 = Place(ggml_flash_attn_ext(c(), q_f16, k_dev, v_dev, m_dev, scale, 0.0f, 0.0f));
    ggml_prec_set_acc(out_q16, GGML_PREC_F32);
    ASSERT_TRUE(kg::CheckFlashAttnFa2(out_q16).has_value());
    ASSERT_TRUE(kg::FlashAttnFa2(launch(), out_q16).has_value());
    EXPECT_EQ(Download<float>(out_q16), ref_f32);

    // 2. Direct BF16 O via FlashAttnFa2Out(fa2, llmp.bf16) must be 100% bit-exact with RunBf16.
    auto* ref_2d = ggml_reshape_2d(c(), out_ref, d64 * static_cast<std::int64_t>(hq), rows);
    auto* ref_bf16 = Place(kg::ToBf16(c(), ref_2d));
    ASSERT_TRUE(kg::RunBf16(launch(), ref_bf16).has_value());
    auto* fa2_for_bf16 =
        Place(ggml_flash_attn_ext(c(), q_f32, k_dev, v_dev, m_dev, scale, 0.0f, 0.0f));
    ggml_prec_set_acc(fa2_for_bf16, GGML_PREC_F32);
    auto* fused_bf16_in =
        ggml_reshape_2d(c(), fa2_for_bf16, d64 * static_cast<std::int64_t>(hq), rows);
    auto* fused_bf16 = Place(kg::ToBf16(c(), fused_bf16_in));
    ASSERT_TRUE(kg::CheckFlashAttnFa2Out(fa2_for_bf16, fused_bf16).has_value());
    ASSERT_TRUE(kg::FlashAttnFa2Out(launch(), fa2_for_bf16, fused_bf16).has_value());
    EXPECT_EQ(Download<std::uint16_t>(fused_bf16), Download<std::uint16_t>(ref_bf16));

    // 3. Direct F16 O via FlashAttnFa2Out(fa2, ggml_cpy F16) must be 100% bit-exact with Convert.
    auto* ref_f16_dst =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, d64 * static_cast<std::int64_t>(hq), rows));
    auto* ref_f16_cpy = ggml_cpy(c(), ref_2d, ref_f16_dst);
    ASSERT_TRUE(kg::Convert(launch(), ref_f16_cpy).has_value());
    auto* fused_f16_dst =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, d64 * static_cast<std::int64_t>(hq), rows));
    auto* fused_f16_cpy = ggml_cpy(c(), fused_bf16_in, fused_f16_dst);
    ASSERT_TRUE(kg::CheckFlashAttnFa2Out(fa2_for_bf16, fused_f16_cpy).has_value());
    ASSERT_TRUE(kg::FlashAttnFa2Out(launch(), fa2_for_bf16, fused_f16_cpy).has_value());
    EXPECT_EQ(Download<std::uint16_t>(fused_f16_dst), Download<std::uint16_t>(ref_f16_dst));
  }

  // 4. RmsNormMulRopeScaledF16 -> FlashAttnFa2F16QOut bit-exact vs F32 RmsNormMulRopeScaled ->
  //    FlashAttnFa2 -> RunBf16.
  {
    constexpr std::size_t d = 128;
    constexpr std::size_t hq = 4;
    constexpr std::size_t hkv = 2;
    constexpr std::size_t rows = 130;
    constexpr std::size_t cells = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> x_host(d * hq * rows);
    std::vector<float> w_host(d);
    std::vector<std::int32_t> pos_host(rows);
    std::vector<ggml_fp16_t> k_host(d * cells * hkv);
    std::vector<ggml_fp16_t> v_host(d * cells * hkv);
    for (std::size_t i = 0; i < x_host.size(); ++i)
      x_host[i] = static_cast<float>(static_cast<int>((i * 17) % 23) - 11) * 0.15f;
    for (std::size_t i = 0; i < d; ++i) w_host[i] = 0.75f + 0.01f * static_cast<float>(i % 13);
    for (std::size_t r = 0; r < rows; ++r) pos_host[r] = static_cast<std::int32_t>(r);
    for (std::size_t i = 0; i < k_host.size(); ++i)
      k_host[i] = ggml_fp32_to_fp16(static_cast<float>(static_cast<int>((i * 13) % 19) - 9) * 0.12f);
    for (std::size_t i = 0; i < v_host.size(); ++i)
      v_host[i] = ggml_fp32_to_fp16(static_cast<float>(static_cast<int>((i * 11) % 17) - 8) * 0.10f);

    auto* x_dev = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, d, hq, rows), x_host);
    auto* w_dev = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, d), w_host);
    auto* pos_dev = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rows), pos_host);
    auto* k_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, hkv, 1), k_host);
    auto* v_dev = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, d, cells, hkv, 1), v_host);
    auto* cm_node = Place(kg::CausalRingMask(c(), pos_dev, cells, 0, static_cast<int>(rows), 256, 0,
                                             512, kg::CausalMaskRows::kExact, GGML_TYPE_F16,
                                             kg::MaskPolicy::kCausal));

    auto* norm_ref = Place(ggml_rms_norm(c(), x_dev, 1e-6f));
    auto* mul_ref = Place(ggml_mul(c(), norm_ref, w_dev));
    auto* rope_ref = Place(ggml_rope_ext(c(), mul_ref, pos_dev, nullptr, d, GGML_ROPE_TYPE_NEOX, 0,
                                         1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    ASSERT_TRUE(kg::RmsNormMulRopeScaled(launch(), norm_ref, mul_ref, rope_ref).has_value());
    auto* q_ref = ggml_permute(c(), rope_ref, 0, 2, 1, 3);
    auto* fa2_ref = Place(ggml_flash_attn_ext(c(), q_ref, k_dev, v_dev, cm_node, scale, 0.0f, 0.0f));
    ggml_prec_set_acc(fa2_ref, GGML_PREC_F32);
    ASSERT_TRUE(kg::FlashAttnFa2(launch(), fa2_ref).has_value());
    auto* bf16_ref = Place(kg::ToBf16(c(), ggml_reshape_2d(c(), fa2_ref, d * hq, rows)));
    ASSERT_TRUE(kg::RunBf16(launch(), bf16_ref).has_value());

    auto* norm_f16 = Place(ggml_rms_norm(c(), x_dev, 1e-6f));
    auto* mul_f16 = Place(ggml_mul(c(), norm_f16, w_dev));
    auto* rope_f16 = Place(ggml_rope_ext(c(), mul_f16, pos_dev, nullptr, d, GGML_ROPE_TYPE_NEOX, 0,
                                         1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    ASSERT_TRUE(kg::CheckRmsNormMulRopeScaledF16(norm_f16, mul_f16, rope_f16).has_value());
    ASSERT_TRUE(kg::RmsNormMulRopeScaledF16(launch(), norm_f16, mul_f16, rope_f16).has_value());
    auto* q_f16p = ggml_permute(c(), rope_f16, 0, 2, 1, 3);
    auto* fa2_f16p =
        Place(ggml_flash_attn_ext(c(), q_f16p, k_dev, v_dev, cm_node, scale, 0.0f, 0.0f));
    ggml_prec_set_acc(fa2_f16p, GGML_PREC_F32);
    auto* bf16_fused = Place(kg::ToBf16(c(), ggml_reshape_2d(c(), fa2_f16p, d * hq, rows)));
    ASSERT_TRUE(kg::CheckFlashAttnFa2F16QOut(fa2_f16p, bf16_fused).has_value());
    ASSERT_TRUE(kg::FlashAttnFa2F16QOut(launch(), fa2_f16p, bf16_fused).has_value());
    EXPECT_EQ(Download<std::uint16_t>(bf16_fused), Download<std::uint16_t>(bf16_ref));
  }
}

TEST_F(GgmlExtOpsTest, ConcatRowsAndConcatBf16MatchReference) {
  constexpr std::int64_t width = 256;
  constexpr std::array<std::int64_t, 4> seg_rows{16, 24, 12, 20};
  std::vector<std::vector<float>> seg_host(4);
  std::vector<ggml_tensor*> segs(4);
  std::vector<float> expected;
  for (std::size_t s = 0; s < 4; ++s) {
    seg_host[s].resize(static_cast<std::size_t>(width * seg_rows[s]));
    for (std::size_t i = 0; i < seg_host[s].size(); ++i) {
      seg_host[s][i] = static_cast<float>(static_cast<int>((i * 7 + s * 31) % 29) - 14) * 0.25f;
    }
    expected.insert(expected.end(), seg_host[s].begin(), seg_host[s].end());
    segs[s] = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, seg_rows[s]), seg_host[s]);
  }
  auto* c0 = Place(ggml_concat(c(), segs[0], segs[1], 1));
  auto* c1 = Place(ggml_concat(c(), c0, segs[2], 1));
  auto* c2 = Place(ggml_concat(c(), c1, segs[3], 1));
  auto* bf16 = Place(kg::ToBf16(c(), c2));

  const std::array<ggml_tensor*, 3> f32_nodes{c0, c1, c2};
  ASSERT_TRUE(kg::RunConcatRows(launch(), f32_nodes, false).has_value());
  const auto got_f32 = Download<float>(c2);
  ASSERT_EQ(got_f32.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(got_f32[i], expected[i]) << "f32 i=" << i;
  }

  const std::array<ggml_tensor*, 4> bf16_nodes{c0, c1, c2, bf16};
  ASSERT_TRUE(kg::RunConcatRows(launch(), bf16_nodes, true).has_value());
  const auto got_bf16 = Download<ggml_bf16_t>(bf16);
  ASSERT_EQ(got_bf16.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(got_bf16[i].bits, ggml_fp32_to_bf16(expected[i]).bits) << "bf16 i=" << i;
  }

  // BF16 -> BF16 single-pass concat (both vectorized width % 8 == 0 and scalar fallback).
  for (const std::int64_t bw : {std::int64_t{256}, std::int64_t{258}}) {
    std::vector<ggml_tensor*> bsegs(4);
    std::vector<ggml_bf16_t> bexpected;
    for (std::size_t s = 0; s < 4; ++s) {
      std::vector<ggml_bf16_t> host(static_cast<std::size_t>(bw * seg_rows[s]));
      for (std::size_t i = 0; i < host.size(); ++i) {
        host[i] = ggml_fp32_to_bf16(
            static_cast<float>(static_cast<int>((i * 5 + s * 17) % 23) - 11) * 0.25f);
      }
      bexpected.insert(bexpected.end(), host.begin(), host.end());
      bsegs[s] = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, bw, seg_rows[s]), host);
    }
    auto* bc0 = Place(ggml_concat(c(), bsegs[0], bsegs[1], 1));
    auto* bc1 = Place(ggml_concat(c(), bc0, bsegs[2], 1));
    auto* bc2 = Place(ggml_concat(c(), bc1, bsegs[3], 1));
    const std::array<ggml_tensor*, 3> bf16_in_nodes{bc0, bc1, bc2};
    ASSERT_TRUE(kg::RunConcatRows(launch(), bf16_in_nodes, false).has_value());
    const auto got = Download<ggml_bf16_t>(bc2);
    ASSERT_EQ(got.size(), bexpected.size());
    for (std::size_t i = 0; i < bexpected.size(); ++i) {
      EXPECT_EQ(got[i].bits, bexpected[i].bits) << "bf16_in width=" << bw << " i=" << i;
    }
  }
}

TEST_F(GgmlExtOpsTest, NormAddNormBf16MatchesSeparateOps) {
  constexpr std::size_t width = 2816;
  constexpr std::size_t rows = 16;
  constexpr float eps = 1e-6f;
  std::vector<float> x1_h(width * rows), res_h(width * rows), w1_h(width), w2_h(width);
  for (std::size_t i = 0; i < x1_h.size(); ++i) {
    x1_h[i] = static_cast<float>(static_cast<int>((i * 19) % 37) - 18) * 0.125f;
    res_h[i] = static_cast<float>(static_cast<int>((i * 11) % 31) - 15) * 0.1f;
  }
  for (std::size_t i = 0; i < w1_h.size(); ++i) {
    w1_h[i] = 0.5f + static_cast<float>((i * 7) % 17) * 0.05f;
    w2_h[i] = 0.4f + static_cast<float>((i * 13) % 19) * 0.05f;
  }
  auto* x1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(width),
                                      static_cast<std::int64_t>(rows)),
                   x1_h);
  auto* res = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(width),
                                       static_cast<std::int64_t>(rows)),
                    res_h);
  auto* w1 = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(width)), w1_h);
  auto* w2 = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(width)), w2_h);

  auto* norm1 = Place(ggml_rms_norm(c(), x1, eps));
  auto* mul1 = Place(ggml_mul(c(), norm1, w1));
  auto* add1 = Place(ggml_add(c(), res, mul1));
  auto* norm2 = Place(ggml_rms_norm(c(), add1, eps));
  auto* mul2 = Place(ggml_mul(c(), norm2, w2));
  auto* bf16 = Place(kg::ToBf16(c(), mul2));
  ASSERT_TRUE(kg::RunNormAddNormBf16(launch(), norm1, mul1, add1, norm2, mul2, bf16).has_value());
  const auto got_h = Download<float>(add1);
  const auto got_b = Download<ggml_bf16_t>(bf16);

  for (std::size_t r = 0; r < rows; ++r) {
    double s1 = 0.0;
    for (std::size_t j = 0; j < width; ++j) {
      const double v = x1_h[r * width + j];
      s1 += v * v;
    }
    const double sc1 = 1.0 / std::sqrt(s1 / static_cast<double>(width) + eps);
    std::vector<double> h_ref(width);
    double s2 = 0.0;
    for (std::size_t j = 0; j < width; ++j) {
      h_ref[j] = res_h[r * width + j] + sc1 * x1_h[r * width + j] * w1_h[j];
      EXPECT_NEAR(got_h[r * width + j], static_cast<float>(h_ref[j]), 1e-5f);
      s2 += h_ref[j] * h_ref[j];
    }
    const double sc2 = 1.0 / std::sqrt(s2 / static_cast<double>(width) + eps);
    for (std::size_t j = 0; j < width; ++j) {
      const float want = static_cast<float>(sc2 * h_ref[j] * w2_h[j]);
      EXPECT_NEAR(ggml_bf16_to_fp32(got_b[r * width + j]), want, 2e-2f);
    }
  }
}

TEST_F(GgmlExtOpsTest, ParallelPostNormMatchesReference) {
  constexpr std::size_t width = 2816;
  constexpr std::size_t rows = 8;
  constexpr float eps = 1e-6f;
  constexpr float layer_sc = 0.75f;
  std::vector<float> dn_h(width * rows), rt_h(width * rows), res_h(width * rows);
  std::vector<float> wdn_h(width), wrt_h(width), wp_h(width), wnx_h(width), sc_h(1, layer_sc);
  for (std::size_t i = 0; i < dn_h.size(); ++i) {
    dn_h[i] = static_cast<float>(static_cast<int>((i * 17) % 31) - 15) * 0.1f;
    rt_h[i] = static_cast<float>(static_cast<int>((i * 13) % 29) - 14) * 0.1f;
    res_h[i] = static_cast<float>(static_cast<int>((i * 7) % 23) - 11) * 0.1f;
  }
  for (std::size_t i = 0; i < width; ++i) {
    wdn_h[i] = 0.5f + static_cast<float>((i * 5) % 13) * 0.04f;
    wrt_h[i] = 0.6f + static_cast<float>((i * 9) % 17) * 0.04f;
    wp_h[i] = 0.7f + static_cast<float>((i * 11) % 19) * 0.03f;
    wnx_h[i] = 0.4f + static_cast<float>((i * 3) % 11) * 0.05f;
  }
  const auto w_i = static_cast<std::int64_t>(width);
  const auto r_i = static_cast<std::int64_t>(rows);
  auto* x_dn = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, w_i, r_i), dn_h);
  auto* x_rt = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, w_i, r_i), rt_h);
  auto* res = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, w_i, r_i), res_h);
  auto* w_dn = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, w_i), wdn_h);
  auto* w_rt = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, w_i), wrt_h);
  auto* w_p = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, w_i), wp_h);
  auto* w_nx = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, w_i), wnx_h);
  auto* sc = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 1), sc_h);

  auto* dn_norm = Place(ggml_rms_norm(c(), x_dn, eps));
  auto* dn_mul = Place(ggml_mul(c(), dn_norm, w_dn));
  auto* rt_norm = Place(ggml_rms_norm(c(), x_rt, eps));
  auto* rt_mul = Place(ggml_mul(c(), rt_norm, w_rt));
  auto* rt_add = Place(ggml_add(c(), dn_mul, rt_mul));
  auto* p_norm = Place(ggml_rms_norm(c(), rt_add, eps));
  auto* p_mul = Place(ggml_mul(c(), p_norm, w_p));
  auto* p_add = Place(ggml_add(c(), res, p_mul));
  auto* sc_mul = Place(ggml_mul(c(), p_add, sc));
  auto* nx_norm = Place(ggml_rms_norm(c(), sc_mul, eps));
  auto* nx_mul = Place(ggml_mul(c(), nx_norm, w_nx));
  auto* nx_bf16 = Place(kg::ToBf16(c(), nx_mul));

  const std::array<ggml_tensor*, 12> nodes{dn_norm, dn_mul, rt_norm, rt_mul,  rt_add, p_norm,
                                           p_mul,   p_add,  sc_mul,  nx_norm, nx_mul, nx_bf16};
  ASSERT_TRUE(kg::RunParallelPostNorm(launch(), nodes).has_value());
  const auto got_h = Download<float>(sc_mul);
  const auto got_b = Download<ggml_bf16_t>(nx_bf16);

  const auto rms_scale = [&](const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return 1.0 / std::sqrt(s / static_cast<double>(width) + eps);
  };
  for (std::size_t r = 0; r < rows; ++r) {
    std::vector<double> vd(width), vr(width), vs(width), vh(width);
    for (std::size_t j = 0; j < width; ++j) {
      vd[j] = dn_h[r * width + j];
      vr[j] = rt_h[r * width + j];
    }
    const double sd = rms_scale(vd);
    const double sr = rms_scale(vr);
    for (std::size_t j = 0; j < width; ++j) vs[j] = sd * vd[j] * wdn_h[j] + sr * vr[j] * wrt_h[j];
    const double sp = rms_scale(vs);
    for (std::size_t j = 0; j < width; ++j) {
      vh[j] = (res_h[r * width + j] + sp * vs[j] * wp_h[j]) * layer_sc;
      EXPECT_NEAR(got_h[r * width + j], static_cast<float>(vh[j]), 1e-5f);
    }
    const double sn = rms_scale(vh);
    for (std::size_t j = 0; j < width; ++j) {
      EXPECT_NEAR(ggml_bf16_to_fp32(got_b[r * width + j]),
                  static_cast<float>(sn * vh[j] * wnx_h[j]), 2e-2f);
    }
  }
}

TEST_F(GgmlExtOpsTest, NormAddDualNormBf16MatchesReference) {
  constexpr std::size_t width = 2816;
  constexpr std::size_t rows = 8;
  constexpr float eps = 1e-6f;
  const float factor = 1.0f / std::sqrt(static_cast<float>(width));
  std::vector<float> x1_h(width * rows), res_h(width * rows);
  std::vector<float> w1_h(width), wd_h(width), wr_h(width);
  for (std::size_t i = 0; i < x1_h.size(); ++i) {
    x1_h[i] = static_cast<float>(static_cast<int>((i * 19) % 37) - 18) * 0.1f;
    res_h[i] = static_cast<float>(static_cast<int>((i * 11) % 29) - 14) * 0.1f;
  }
  for (std::size_t i = 0; i < width; ++i) {
    w1_h[i] = 0.5f + static_cast<float>((i * 7) % 13) * 0.05f;
    wd_h[i] = 0.6f + static_cast<float>((i * 5) % 17) * 0.04f;
    wr_h[i] = 0.4f + static_cast<float>((i * 3) % 11) * 0.06f;
  }
  const auto w_i = static_cast<std::int64_t>(width);
  const auto r_i = static_cast<std::int64_t>(rows);
  auto* x1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, w_i, r_i), x1_h);
  auto* res = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, w_i, r_i), res_h);
  auto* w1 = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, w_i), w1_h);
  auto* wd = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, w_i), wd_h);
  auto* wr = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, w_i), wr_h);

  auto* n1 = Place(ggml_rms_norm(c(), x1, eps));
  auto* m1 = Place(ggml_mul(c(), n1, w1));
  auto* a1 = Place(ggml_add(c(), res, m1));
  auto* dn = Place(ggml_rms_norm(c(), a1, eps));
  auto* dm = Place(ggml_mul(c(), dn, wd));
  auto* db = Place(kg::ToBf16(c(), dm));
  auto* rn = Place(ggml_rms_norm(c(), a1, eps));
  auto* rs = Place(ggml_scale(c(), rn, factor));
  auto* rm = Place(ggml_mul(c(), rs, wr));
  auto* rb = Place(kg::ToBf16(c(), rm));

  const std::array<ggml_tensor*, 10> nodes{n1, m1, a1, dn, dm, db, rn, rs, rm, rb};
  ASSERT_TRUE(kg::RunNormAddDualNormBf16(launch(), nodes).has_value());
  const auto got_h = Download<float>(a1);
  const auto got_d = Download<ggml_bf16_t>(db);
  const auto got_r = Download<ggml_bf16_t>(rb);

  for (std::size_t r = 0; r < rows; ++r) {
    double s1 = 0.0;
    for (std::size_t j = 0; j < width; ++j)
      s1 += static_cast<double>(x1_h[r * width + j]) * x1_h[r * width + j];
    const double sc1 = 1.0 / std::sqrt(s1 / static_cast<double>(width) + eps);
    std::vector<double> h_ref(width);
    double s2 = 0.0;
    for (std::size_t j = 0; j < width; ++j) {
      h_ref[j] = res_h[r * width + j] + sc1 * x1_h[r * width + j] * w1_h[j];
      EXPECT_NEAR(got_h[r * width + j], static_cast<float>(h_ref[j]), 1e-5f);
      s2 += h_ref[j] * h_ref[j];
    }
    const double sc2 = 1.0 / std::sqrt(s2 / static_cast<double>(width) + eps);
    for (std::size_t j = 0; j < width; ++j) {
      EXPECT_NEAR(ggml_bf16_to_fp32(got_d[r * width + j]),
                  static_cast<float>(sc2 * h_ref[j] * wd_h[j]), 2e-2f);
      EXPECT_NEAR(ggml_bf16_to_fp32(got_r[r * width + j]),
                  static_cast<float>(sc2 * h_ref[j] * factor * wr_h[j]), 2e-2f);
    }
  }
}

TEST_F(GgmlExtOpsTest, RmsNormMulRopeScaledMatchesUnfused) {
  constexpr std::int64_t d = 512;
  constexpr std::int64_t heads = 4;
  constexpr std::int64_t tokens = 6;
  constexpr float eps = 1e-6f;
  std::vector<float> x_h(static_cast<std::size_t>(d * heads * tokens));
  std::vector<float> w_h(static_cast<std::size_t>(d));
  for (std::size_t i = 0; i < x_h.size(); ++i)
    x_h[i] = static_cast<float>(static_cast<int>((i * 13) % 31) - 15) * 0.1f;
  for (std::size_t i = 0; i < w_h.size(); ++i)
    w_h[i] = 0.5f + static_cast<float>((i * 7) % 13) * 0.04f;
  const std::vector<std::int32_t> pos_h{0, 1, 7, 128, 1024, 4095};

  auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, d, heads, tokens), x_h);
  auto* w = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, d), w_h);
  auto* pos = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, tokens), pos_h);

  auto* n_ref = Place(ggml_rms_norm(c(), x, eps));
  auto* m_ref = Place(ggml_mul(c(), n_ref, w));
  auto* r_ref =
      Place(ggml_rope_ext(c(), m_ref, pos, nullptr, static_cast<int>(d), GGML_ROPE_TYPE_NEOX, 0,
                          1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
  r_ref->op_params[11] = 128 + 1;  // proportional rotation of 128 dims

  Launched(kg::RmsNorm(launch(), n_ref), "rms_norm ref");
  Launched(kg::Mul(launch(), m_ref), "mul ref");
  Launched(kg::Rope(launch(), r_ref), "rope ref");

  auto* n_fus = Place(ggml_rms_norm(c(), x, eps));
  auto* m_fus = Place(ggml_mul(c(), n_fus, w));
  auto* r_fus =
      Place(ggml_rope_ext(c(), m_fus, pos, nullptr, static_cast<int>(d), GGML_ROPE_TYPE_NEOX, 0,
                          1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
  r_fus->op_params[11] = 128 + 1;

  ASSERT_TRUE(kg::RmsNormMulRopeScaled(launch(), n_fus, m_fus, r_fus).has_value());
  const auto want = Download<float>(r_ref);
  const auto got = Download<float>(r_fus);
  ASSERT_EQ(got.size(), want.size());
  std::vector<double> want_d(want.begin(), want.end());
  ExpectNmse(got, want_d, kDefaultNmse, "rms_norm_mul_rope_scaled");
}

TEST_F(GgmlExtOpsTest, ShortConvDecodePrefillDynamicAndSigmoidMulBf16MatchReference) {
  auto run_short_conv = [&](int width, int n, int owners, int kernel, int dynamic_heads,
                            bool residual, float scale) {
    const int total = n * owners;
    const int hist_len = kernel - 1;
    const auto sz = [](int v) { return static_cast<std::size_t>(v); };
    const std::vector<float> x =
        Normal(static_cast<std::uint64_t>(1201 + n + owners), sz(width) * sz(total), 1.0f);
    const std::vector<float> taps =
        Normal(static_cast<std::uint64_t>(1202 + n), sz(kernel) * sz(width), 0.5f);
    std::vector<std::vector<float>> hists_host(sz(owners));
    for (int o = 0; o < owners; ++o) {
      hists_host[sz(o)] =
          Normal(static_cast<std::uint64_t>(1210 + o), sz(hist_len) * sz(width), 1.0f);
    }
    std::vector<float> coeffs_host;
    if (dynamic_heads > 0) {
      coeffs_host = Normal(1230, sz(kernel) * sz(dynamic_heads) * sz(total), 0.3f);
    }
    ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, total), x);
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kernel, width), taps);
    std::vector<ggml_tensor*> th(sz(owners));
    for (int o = 0; o < owners; ++o) {
      th[sz(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hist_len * width, 1), hists_host[sz(o)]);
    }
    ggml_tensor* tc =
        dynamic_heads > 0
            ? Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kernel, dynamic_heads, total),
                    coeffs_host)
            : nullptr;
    ggml_tensor* out = Place(kg::ShortConv(c(), tx, tw, th, tc, scale,
                                           static_cast<std::uint32_t>(dynamic_heads), residual));
    ASSERT_TRUE(kg::CheckShortConv(out));
    Launched(kg::RunShortConv(launch(), out), "short_conv");

    std::vector<double> want_y(sz(width) * sz(total), 0.0);
    const int head_dim = dynamic_heads > 0 ? (width / dynamic_heads) : 0;
    for (int o = 0; o < owners; ++o) {
      const auto& h_in = hists_host[sz(o)];
      auto at = [&](int ch, int idx) -> double {
        if (idx < hist_len) return h_in[sz((ch * hist_len) + idx)];
        const int gt = (o * n) + (idx - hist_len);
        return x[sz((gt * width) + ch)];
      };
      for (int t = 0; t < n; ++t) {
        const int gt = (o * n) + t;
        for (int ch = 0; ch < width; ++ch) {
          double sum = 0.0;
          for (int j = 0; j < kernel; ++j) {
            double tap = taps[sz((ch * kernel) + j)];
            if (dynamic_heads > 0) {
              const int head = ch / head_dim;
              const int lag = kernel - 1 - j;
              tap += coeffs_host[sz((((gt * dynamic_heads) + head) * kernel) + lag)];
            }
            sum += tap * at(ch, t + j);
          }
          if (residual) sum += x[sz((gt * width) + ch)];
          want_y[sz((gt * width) + ch)] = sum * static_cast<double>(scale);
        }
      }
      std::vector<double> want_h(sz(hist_len) * sz(width));
      for (int ch = 0; ch < width; ++ch) {
        for (int j = 0; j < hist_len; ++j) {
          want_h[sz((ch * hist_len) + j)] = at(ch, n + j);
        }
      }
      ExpectNmse(Download(th[sz(o)]), want_h, 1e-10, "short_conv history");
    }
    ExpectNmse(Download(out), want_y, 1e-10, "short_conv output");
  };

  // Multi-owner decode (ShortConvDecodeKernel, in-place history update)
  run_short_conv(64, 2, 2, 4, 0, true, 0.4472136f);
  // Multi-owner dynamic decode
  run_short_conv(64, 1, 4, 4, 2, true, 1.0f / 3.0f);
  // Single-owner prefill > 32 tokens (ShortConvPrefillKernel + ShortConvHistoryTailKernel)
  run_short_conv(64, 64, 1, 4, 2, true, 1.0f / 3.0f);
  // Wide prefill >= 256 tokens (tile_t = 64 path)
  run_short_conv(64, 300, 1, 4, 0, true, 0.4472136f);

  // SigmoidMulBf16
  constexpr std::int64_t kN = 1024;
  const std::vector<float> xv = Normal(1240, kN, 1.5f);
  const std::vector<float> gv = Normal(1241, kN, 2.0f);
  ggml_tensor* tx = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kN), xv);
  ggml_tensor* tg = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kN), gv);
  ggml_tensor* sig = Place(ggml_sigmoid(c(), tg));
  ggml_tensor* mul = Place(ggml_mul(c(), tx, sig));
  ggml_tensor* bf16 = Place(kg::ToBf16(c(), mul));
  ASSERT_TRUE(kg::CheckSigmoidMulBf16(sig, mul, bf16));
  Launched(kg::RunSigmoidMulBf16(launch(), sig, mul, bf16), "sigmoid_mul_bf16");
  const auto got_bf16 = Download<ggml_bf16_t>(bf16);
  std::vector<float> got_f32(kN);
  std::vector<double> want_f32(kN);
  for (std::size_t i = 0; i < kN; ++i) {
    got_f32[i] = ggml_bf16_to_fp32(got_bf16[i]);
    want_f32[i] = static_cast<double>(xv[i]) / (1.0 + std::exp(-static_cast<double>(gv[i])));
  }
  ExpectNmse(got_f32, want_f32, 1e-4, "sigmoid_mul_bf16");

  // Strided 2D-collapsible gate into RunSigmoidMul and RunSigmoidMulBf16 (matches
  // interleaved [q, gate] layout from Qwen3.8-27B full-attention Q projection).
  {
    constexpr std::int64_t kDim = 256;
    constexpr std::int64_t kHeads = 8;
    constexpr std::int64_t kRows = 5;
    const auto full_elems = static_cast<std::size_t>(kDim * 2 * kHeads * kRows);
    const auto att_elems = static_cast<std::size_t>(kDim * kHeads * kRows);
    const std::vector<float> q_full_v = Normal(1242, full_elems, 1.8f);
    const std::vector<float> att_v = Normal(1243, att_elems, 1.3f);
    ggml_tensor* q_full =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kDim * 2 * kHeads, kRows), q_full_v);
    ggml_tensor* att_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kDim * kHeads, kRows), att_v);
    ggml_tensor* gate_view = ggml_view_3d(c(), q_full, kDim, kHeads, kRows, kDim * 2 * 4,
                                          kDim * 2 * kHeads * 4, kDim * 4);
    ggml_tensor* gate_cont = Place(ggml_cont_2d(c(), gate_view, kDim * kHeads, kRows));
    Launched(kg::Cont(launch(), gate_cont), "cont gate_view");
    ggml_tensor* sig_ref = Place(ggml_sigmoid(c(), gate_cont));
    ggml_tensor* mul_ref = Place(ggml_mul(c(), att_t, sig_ref));
    ASSERT_TRUE(kg::CheckSigmoidMul(sig_ref, mul_ref));
    Launched(kg::RunSigmoidMul(launch(), sig_ref, mul_ref), "sigmoid_mul ref");

    ggml_tensor* sig_strided = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kDim * kHeads, kRows));
    sig_strided->op = GGML_OP_UNARY;
    sig_strided->op_params[0] = static_cast<std::int32_t>(GGML_UNARY_OP_SIGMOID);
    sig_strided->src[0] = gate_view;
    ggml_tensor* mul_strided = Place(ggml_mul(c(), att_t, sig_strided));
    ASSERT_TRUE(kg::CheckSigmoidMul(sig_strided, mul_strided));
    Launched(kg::RunSigmoidMul(launch(), sig_strided, mul_strided), "sigmoid_mul strided");

    const auto want = Download<float>(mul_ref);
    const auto got = Download<float>(mul_strided);
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
      ASSERT_EQ(got[i], want[i]) << "strided sigmoid_mul mismatch at " << i;
    }

    ggml_tensor* bf16_ref = Place(kg::ToBf16(c(), mul_ref));
    ggml_tensor* bf16_strided = Place(kg::ToBf16(c(), mul_strided));
    ASSERT_TRUE(kg::CheckSigmoidMulBf16(sig_ref, mul_ref, bf16_ref));
    ASSERT_TRUE(kg::CheckSigmoidMulBf16(sig_strided, mul_strided, bf16_strided));
    Launched(kg::RunSigmoidMulBf16(launch(), sig_ref, mul_ref, bf16_ref), "sigmoid_mul_bf16 ref");
    Launched(kg::RunSigmoidMulBf16(launch(), sig_strided, mul_strided, bf16_strided),
             "sigmoid_mul_bf16 strided");
    const auto want_b = Download<ggml_bf16_t>(bf16_ref);
    const auto got_b = Download<ggml_bf16_t>(bf16_strided);
    ASSERT_EQ(got_b.size(), want_b.size());
    for (std::size_t i = 0; i < want_b.size(); ++i) {
      ASSERT_EQ(got_b[i].bits, want_b[i].bits) << "strided sigmoid_mul_bf16 mismatch at " << i;
    }
  }

  // Track 2DC: 3D strided-head gate (head_dim=256, heads=24, rows=16) for both
  // Qwen3.8-27B interleaved [q, gate] (nb[2] == heads * nb[1]) and true 3D
  // padded-row strided views (nb[2] > heads * nb[1]), memcmp == 0 bit-exact.
  for (const std::int64_t extra_row_heads : {std::int64_t{0}, std::int64_t{4}}) {
    constexpr std::int64_t kDim = 256;
    constexpr std::int64_t kHeads = 24;
    constexpr std::int64_t kRows = 16;
    const std::int64_t row_floats = (kDim * 2 * kHeads) + (extra_row_heads * kDim);
    const auto full_elems = static_cast<std::size_t>(row_floats * kRows);
    const auto att_elems = static_cast<std::size_t>(kDim * kHeads * kRows);
    const std::vector<float> q_full_v =
        Normal(1244U + static_cast<std::uint64_t>(extra_row_heads), full_elems, 1.8f);
    const std::vector<float> att_v =
        Normal(1245U + static_cast<std::uint64_t>(extra_row_heads), att_elems, 1.3f);
    ggml_tensor* q_full =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, row_floats, kRows), q_full_v);
    ggml_tensor* att_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kDim * kHeads, kRows), att_v);
    ggml_tensor* gate_view = ggml_view_3d(c(), q_full, kDim, kHeads, kRows, kDim * 2 * 4,
                                          static_cast<std::size_t>(row_floats) * 4, kDim * 4);
    ASSERT_TRUE(kg::MatchStrided3dF32(gate_view).has_value());
    if (extra_row_heads > 0) {
      ASSERT_FALSE(kg::CollapseStrided2dF32(gate_view).has_value());
    }
    ggml_tensor* gate_cont = Place(ggml_cont_2d(c(), gate_view, kDim * kHeads, kRows));
    Launched(kg::Cont(launch(), gate_cont), "cont gate_view 3d");
    ggml_tensor* sig_ref = Place(ggml_sigmoid(c(), gate_cont));
    ggml_tensor* mul_ref = Place(ggml_mul(c(), att_t, sig_ref));
    ggml_tensor* bf16_ref = Place(kg::ToBf16(c(), mul_ref));

    ggml_tensor* sig_strided = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kDim * kHeads, kRows));
    sig_strided->op = GGML_OP_UNARY;
    sig_strided->op_params[0] = static_cast<std::int32_t>(GGML_UNARY_OP_SIGMOID);
    sig_strided->src[0] = gate_view;
    ggml_tensor* mul_strided = Place(ggml_mul(c(), att_t, sig_strided));
    ggml_tensor* bf16_strided = Place(kg::ToBf16(c(), mul_strided));

    ASSERT_TRUE(kg::CheckSigmoidMul(sig_ref, mul_ref));
    ASSERT_TRUE(kg::CheckSigmoidMul(sig_strided, mul_strided));
    Launched(kg::RunSigmoidMul(launch(), sig_ref, mul_ref), "sigmoid_mul 3d ref");
    Launched(kg::RunSigmoidMul(launch(), sig_strided, mul_strided), "sigmoid_mul 3d strided");
    const auto want_f = Download<float>(mul_ref);
    const auto got_f = Download<float>(mul_strided);
    ASSERT_EQ(got_f.size(), want_f.size());
    ASSERT_EQ(std::memcmp(got_f.data(), want_f.data(), want_f.size() * sizeof(float)), 0)
        << "extra_row_heads=" << extra_row_heads;

    ASSERT_TRUE(kg::CheckSigmoidMulBf16(sig_ref, mul_ref, bf16_ref));
    ASSERT_TRUE(kg::CheckSigmoidMulBf16(sig_strided, mul_strided, bf16_strided));
    Launched(kg::RunSigmoidMulBf16(launch(), sig_ref, mul_ref, bf16_ref),
             "sigmoid_mul_bf16 3d ref");
    Launched(kg::RunSigmoidMulBf16(launch(), sig_strided, mul_strided, bf16_strided),
             "sigmoid_mul_bf16 3d strided");
    const auto want_b = Download<ggml_bf16_t>(bf16_ref);
    const auto got_b = Download<ggml_bf16_t>(bf16_strided);
    ASSERT_EQ(got_b.size(), want_b.size());
    ASSERT_EQ(std::memcmp(got_b.data(), want_b.data(), want_b.size() * sizeof(ggml_bf16_t)), 0)
        << "extra_row_heads=" << extra_row_heads;
  }

  // DualRmsNormConcatBf16: bit-identical to DualRmsNormConcat + ToBf16 for both
  // register-cached (w <= 4096) and uncached (w > 4096) widths.
  for (const std::int64_t width : {std::int64_t{2304}, std::int64_t{4608}}) {
    constexpr std::int64_t kRows = 5;
    const auto elems = static_cast<std::size_t>(width * kRows);
    const std::vector<float> av = Normal(1250U + static_cast<std::uint64_t>(width), elems, 1.2f);
    const std::vector<float> bv = Normal(1251U + static_cast<std::uint64_t>(width), elems, 0.9f);
    ggml_tensor* ta = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, kRows), av);
    ggml_tensor* tb = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, kRows), bv);
    ggml_tensor* dual = Place(kg::DualRmsNormConcat(c(), ta, tb, 1e-6f));
    ggml_tensor* ref_bf16 = Place(kg::ToBf16(c(), dual));
    ggml_tensor* fused_bf16 = Place(kg::ToBf16(c(), dual));
    ASSERT_TRUE(kg::CheckDualRmsNormConcat(dual));
    ASSERT_TRUE(kg::CheckDualRmsNormConcatBf16(dual, fused_bf16));
    Launched(kg::RunDualRmsNormConcat(launch(), dual), "dual_rms_norm_concat ref");
    Launched(kg::RunBf16(launch(), ref_bf16), "bf16 ref");
    Launched(kg::RunDualRmsNormConcatBf16(launch(), dual, fused_bf16), "dual_rms_norm_concat_bf16");
    const auto want_bits = Download<ggml_bf16_t>(ref_bf16);
    const auto got_bits = Download<ggml_bf16_t>(fused_bf16);
    ASSERT_EQ(got_bits.size(), want_bits.size());
    for (std::size_t i = 0; i < want_bits.size(); ++i) {
      ASSERT_EQ(got_bits[i].bits, want_bits[i].bits) << "width=" << width << " idx=" << i;
    }
  }
}

TEST_F(GgmlExtOpsTest, Relu2CoversVec4ScalarTailViewsSpecialValuesAndRefusesOverlap) {
  const auto check_relu2 = [](const std::vector<float>& in, const std::vector<float>& got) {
    ASSERT_EQ(in.size(), got.size());
    for (std::size_t i = 0; i < in.size(); ++i) {
      const float r = in[i] > 0.0f ? in[i] : 0.0f;
      const float want = r * r;
      EXPECT_FLOAT_EQ(got[i], want) << "index " << i << " input " << in[i];
    }
  };

  // 1. Aligned vec4 path (n % 4 == 0) including negative, -0.0f, +0.0f, positive, NaN.
  std::vector<float> v4 = {-3.5f, -0.0f,  0.0f, 2.25f, std::numeric_limits<float>::quiet_NaN(),
                           1.5f,  -1e-6f, 4.0f};
  for (int i = 0; i < 64; ++i) v4.push_back(static_cast<float>(i - 32) * 0.25f);
  ggml_tensor* tx4 =
      Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, static_cast<int64_t>(v4.size())), v4);
  ggml_tensor* ty4 = Place(kg::Relu2(c(), tx4));
  ASSERT_TRUE(kg::CheckRelu2(ty4));
  Launched(kg::RunRelu2(launch(), ty4), "relu2 vec4");
  check_relu2(v4, Download(ty4));

  // 2. Scalar tail path (n % 4 != 0).
  const std::vector<float> vtail = {
      -2.0f, 0.0f, 3.0f, -0.5f, 1.25f, std::numeric_limits<float>::quiet_NaN(), 2.5f};
  ggml_tensor* txt =
      Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, static_cast<int64_t>(vtail.size())), vtail);
  ggml_tensor* tyt = Place(kg::Relu2(c(), txt));
  ASSERT_TRUE(kg::CheckRelu2(tyt));
  Launched(kg::RunRelu2(launch(), tyt), "relu2 scalar tail");
  check_relu2(vtail, Download(tyt));

  // 3. Unaligned 4-byte offset view (forces scalar path even when n % 4 == 0).
  const std::vector<float> vbase = {99.0f, -1.5f, 2.0f, 0.0f, 3.5f, -4.0f, 0.5f, 1.0f, 2.5f};
  ggml_tensor* tbase =
      Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, static_cast<int64_t>(vbase.size())), vbase);
  ggml_tensor* tunaligned = ggml_view_1d(c(), tbase, 8, sizeof(float));
  ggml_tensor* tyu = Place(kg::Relu2(c(), tunaligned));
  ASSERT_TRUE(kg::CheckRelu2(tyu));
  Launched(kg::RunRelu2(launch(), tyu), "relu2 unaligned offset");
  check_relu2(std::vector<float>(vbase.begin() + 1, vbase.end()), Download(tyu));

  // 4. Singleton-axis view with non-packed singleton stride (ne = {7, 1, 3, 1}, nb[1] != 28).
  const std::vector<float> vsing = Normal(1250, 21, 2.0f);
  ggml_tensor* tsing_base = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 21), vsing);
  ggml_tensor* tsing = ggml_view_4d(c(), tsing_base, 7, 1, 3, 1, 1024, 7 * sizeof(float), 4096, 0);
  ggml_tensor* tys = Place(kg::Relu2(c(), tsing));
  ASSERT_TRUE(kg::CheckRelu2(tys));
  Launched(kg::RunRelu2(launch(), tys), "relu2 singleton stride view");
  check_relu2(vsing, Download(tys));

  // 5. Overlap refusal (output aliases input).
  ggml_tensor* toverlap = kg::Relu2(c(), tx4);
  toverlap->data = tx4->data;
  EXPECT_FALSE(kg::CheckRelu2(toverlap).has_value());
}

TEST_F(GgmlExtOpsTest, AddRmsNormMulMatchesReferenceAndRejectsInvalid) {
  constexpr float kEps = 1e-6f;
  for (const std::int64_t width : {std::int64_t{64}, std::int64_t{5120}, std::int64_t{77}}) {
    for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{4}}) {
      SCOPED_TRACE(std::format("width={} rows={}", width, rows));
      const auto n = static_cast<std::size_t>(width * rows);
      const std::vector<float> av = Normal(1301, n, 1.5f);
      const std::vector<float> bv = Normal(1302, n, 1.5f);
      const std::vector<float> wv = Normal(1303, static_cast<std::size_t>(width), 1.0f);
      ggml_tensor* ta = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), av);
      ggml_tensor* tb = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), bv);
      ggml_tensor* tw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), wv);
      ggml_tensor* add = Place(ggml_add(c(), ta, tb));
      ggml_tensor* norm = Place(ggml_rms_norm(c(), add, kEps));
      ggml_tensor* mul = Place(ggml_mul(c(), norm, tw));
      ASSERT_TRUE(kg::AddRmsNormMulPairs(add, norm, mul));
      ASSERT_TRUE(kg::CheckAddRmsNormMul(add, norm, mul));
      Launched(kg::RunAddRmsNormMul(launch(), add, norm, mul), "add_rms_norm_mul");

      std::vector<double> want_add(n);
      std::vector<double> want_mul(n);
      for (std::int64_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (std::int64_t j = 0; j < width; ++j) {
          const auto idx = static_cast<std::size_t>((r * width) + j);
          const double h = static_cast<double>(av[idx]) + static_cast<double>(bv[idx]);
          want_add[idx] = h;
          ss += h * h;
        }
        const double scale = 1.0 / std::sqrt((ss / static_cast<double>(width)) + kEps);
        for (std::int64_t j = 0; j < width; ++j) {
          const auto idx = static_cast<std::size_t>((r * width) + j);
          want_mul[idx] =
              want_add[idx] * scale * static_cast<double>(wv[static_cast<std::size_t>(j)]);
        }
      }
      ExpectNmse(Download(add), want_add, kDefaultNmse, "add_rms_norm_mul add");
      ExpectNmse(Download(mul), want_mul, kDefaultNmse, "add_rms_norm_mul mul");

      // Exact in-place reuse of a for add is allowed and matches reference.
      ggml_tensor* ta2 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), av);
      ggml_tensor* add2 = ggml_add(c(), ta2, tb);
      add2->data = ta2->data;
      ggml_tensor* norm2 = Place(ggml_rms_norm(c(), add2, kEps));
      ggml_tensor* mul2 = Place(ggml_mul(c(), norm2, tw));
      ASSERT_TRUE(kg::CheckAddRmsNormMul(add2, norm2, mul2));
      Launched(kg::RunAddRmsNormMul(launch(), add2, norm2, mul2), "add_rms_norm_mul in-place");
      ExpectNmse(Download(add2), want_add, kDefaultNmse, "add_rms_norm_mul in-place add");
      ExpectNmse(Download(mul2), want_mul, kDefaultNmse, "add_rms_norm_mul in-place mul");

      // Rejects output aliasing between add and mul, and output aliasing weight.
      ggml_tensor* bad_mul = ggml_mul(c(), norm, tw);
      bad_mul->data = add->data;
      EXPECT_EQ(FailedCode(kg::CheckAddRmsNormMul(add, norm, bad_mul)), KernelError::kRejected);
      bad_mul->data = tw->data;
      EXPECT_EQ(FailedCode(kg::CheckAddRmsNormMul(add, norm, bad_mul)), KernelError::kRejected);
    }
  }
}

TEST_F(GgmlExtOpsTest, AddRmsNormMulF16MatchesReference) {
  constexpr float kEps = 1e-6f;
  for (const std::int64_t width : {std::int64_t{64}, std::int64_t{4096}, std::int64_t{77}}) {
    for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{4}}) {
      for (const bool write_mul : {true, false}) {
        SCOPED_TRACE(std::format("width={} rows={} write_mul={}", width, rows, write_mul));
        const auto n = static_cast<std::size_t>(width * rows);
        const std::vector<float> av = Normal(1401, n, 1.5f);
        const std::vector<float> bv = Normal(1402, n, 1.5f);
        const std::vector<float> wv = Normal(1403, static_cast<std::size_t>(width), 1.0f);
        ggml_tensor* ta = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), av);
        ggml_tensor* tb = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), bv);
        ggml_tensor* tw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), wv);
        ggml_tensor* add = Place(ggml_add(c(), ta, tb));
        ggml_tensor* norm = Place(ggml_rms_norm(c(), add, kEps));
        ggml_tensor* mul = Place(ggml_mul(c(), norm, tw));
        ggml_tensor* half = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, width, rows));
        ggml_tensor* copy = ggml_cpy(c(), mul, half);
        copy->data = half->data;
        ASSERT_TRUE(kg::AddRmsNormMulF16Pairs(add, norm, mul, copy));
        ASSERT_TRUE(kg::CheckAddRmsNormMulF16(add, norm, mul, copy));
        Launched(kg::RunAddRmsNormMulF16(launch(), add, norm, mul, copy, write_mul),
                 "add_rms_norm_mul_f16");

        std::vector<double> want_add(n);
        std::vector<double> want_mul(n);
        for (std::int64_t r = 0; r < rows; ++r) {
          double ss = 0.0;
          for (std::int64_t j = 0; j < width; ++j) {
            const auto idx = static_cast<std::size_t>((r * width) + j);
            const double h = static_cast<double>(av[idx]) + static_cast<double>(bv[idx]);
            want_add[idx] = h;
            ss += h * h;
          }
          const double scale = 1.0 / std::sqrt((ss / static_cast<double>(width)) + kEps);
          for (std::int64_t j = 0; j < width; ++j) {
            const auto idx = static_cast<std::size_t>((r * width) + j);
            want_mul[idx] =
                want_add[idx] * scale * static_cast<double>(wv[static_cast<std::size_t>(j)]);
          }
        }
        ExpectNmse(Download(add), want_add, kDefaultNmse, "add_rms_norm_mul_f16 add");
        if (write_mul) {
          ExpectNmse(Download(mul), want_mul, kDefaultNmse, "add_rms_norm_mul_f16 mul");
        }
        const auto got_half = Download<ggml_fp16_t>(half);
        std::vector<float> got_f32(n);
        for (std::size_t i = 0; i < n; ++i) got_f32[i] = ggml_fp16_to_fp32(got_half[i]);
        ExpectNmse(got_f32, want_mul, 1e-5, "add_rms_norm_mul_f16 f16");
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, RmsNormMulF16ElideAndBf16Vec256MatchReference) {
  constexpr float kEps = 1e-6f;
  for (const std::int64_t width : {std::int64_t{64}, std::int64_t{4096}, std::int64_t{77}}) {
    for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{4}}) {
      for (const bool write_mul : {true, false}) {
        SCOPED_TRACE(std::format("width={} rows={} write_mul={}", width, rows, write_mul));
        const auto n = static_cast<std::size_t>(width * rows);
        const std::vector<float> xv = Normal(1411, n, 1.5f);
        const std::vector<float> wv = Normal(1412, static_cast<std::size_t>(width), 1.0f);
        std::vector<double> want_mul(n);
        for (std::int64_t r = 0; r < rows; ++r) {
          double ss = 0.0;
          for (std::int64_t j = 0; j < width; ++j) {
            const double v = static_cast<double>(xv[static_cast<std::size_t>((r * width) + j)]);
            ss += v * v;
          }
          const double scale = 1.0 / std::sqrt((ss / static_cast<double>(width)) + kEps);
          for (std::int64_t j = 0; j < width; ++j) {
            const auto idx = static_cast<std::size_t>((r * width) + j);
            want_mul[idx] =
                static_cast<double>(xv[idx]) * scale * static_cast<double>(wv[static_cast<std::size_t>(j)]);
          }
        }

        // F16 path (Vec256 when write_mul=false, RmsNormOrder vec when write_mul=true)
        ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), xv);
        ggml_tensor* tw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), wv);
        ggml_tensor* norm = Place(ggml_rms_norm(c(), tx, kEps));
        ggml_tensor* mul = Place(ggml_mul(c(), norm, tw));
        ggml_tensor* half = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, width, rows));
        ggml_tensor* copy = ggml_cpy(c(), mul, half);
        copy->data = half->data;
        ASSERT_TRUE(kg::RmsNormMulF16Pairs(norm, mul, copy));
        ASSERT_TRUE(kg::CheckRmsNormMulF16(norm, mul, copy));
        Launched(kg::RunRmsNormMulF16(launch(), norm, mul, copy, write_mul), "rms_norm_mul_f16");
        if (write_mul) {
          ExpectNmse(Download(mul), want_mul, kDefaultNmse, "rms_norm_mul_f16 mul");
        }
        const auto got_half = Download<ggml_fp16_t>(half);
        std::vector<float> got_f16(n);
        for (std::size_t i = 0; i < n; ++i) got_f16[i] = ggml_fp16_to_fp32(got_half[i]);
        ExpectNmse(got_f16, want_mul, 1e-5, "rms_norm_mul_f16 f16");

        // BF16 path (Vec256 for both write_mul=true and write_mul=false)
        ggml_tensor* bnorm = Place(ggml_rms_norm(c(), tx, kEps));
        ggml_tensor* bmul = Place(ggml_mul(c(), bnorm, tw));
        ggml_tensor* bf16 = Place(kg::ToBf16(c(), bmul));
        ASSERT_TRUE(kg::RmsNormMulBf16Pairs(bnorm, bmul, bf16));
        ASSERT_TRUE(kg::CheckRmsNormMulBf16(bnorm, bmul, bf16));
        Launched(kg::RunRmsNormMulBf16(launch(), bnorm, bmul, bf16, write_mul),
                 "rms_norm_mul_bf16");
        if (write_mul) {
          ExpectNmse(Download(bmul), want_mul, kDefaultNmse, "rms_norm_mul_bf16 mul");
        }
        const auto got_bf16 = Download<ggml_bf16_t>(bf16);
        std::vector<float> got_bf32(n);
        for (std::size_t i = 0; i < n; ++i) got_bf32[i] = ggml_bf16_to_fp32(got_bf16[i]);
        ExpectNmse(got_bf32, want_mul, 1e-4, "rms_norm_mul_bf16 bf16");
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, AddRmsNormMulBf16Vec256AndInPlaceMatchReference) {
  constexpr float kEps = 1e-6f;
  for (const std::int64_t width : {std::int64_t{64}, std::int64_t{4096}, std::int64_t{77}}) {
    for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{4}}) {
      for (const bool write_mul : {true, false}) {
        SCOPED_TRACE(std::format("width={} rows={} write_mul={}", width, rows, write_mul));
        const auto n = static_cast<std::size_t>(width * rows);
        const std::vector<float> av = Normal(1421, n, 1.5f);
        const std::vector<float> bv = Normal(1422, n, 1.5f);
        const std::vector<float> wv = Normal(1423, static_cast<std::size_t>(width), 1.0f);
        ggml_tensor* ta = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), av);
        ggml_tensor* tb = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), bv);
        ggml_tensor* tw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), wv);
        ggml_tensor* add = Place(ggml_add(c(), ta, tb));
        ggml_tensor* norm = Place(ggml_rms_norm(c(), add, kEps));
        ggml_tensor* mul = Place(ggml_mul(c(), norm, tw));
        ggml_tensor* bf16 = Place(kg::ToBf16(c(), mul));
        ASSERT_TRUE(kg::AddRmsNormMulBf16Pairs(add, norm, mul, bf16));
        ASSERT_TRUE(kg::CheckAddRmsNormMulBf16(add, norm, mul, bf16));
        Launched(kg::RunAddRmsNormMulBf16(launch(), add, norm, mul, bf16, write_mul),
                 "add_rms_norm_mul_bf16");

        std::vector<double> want_add(n);
        std::vector<double> want_mul(n);
        for (std::int64_t r = 0; r < rows; ++r) {
          double ss = 0.0;
          for (std::int64_t j = 0; j < width; ++j) {
            const auto idx = static_cast<std::size_t>((r * width) + j);
            const double h = static_cast<double>(av[idx]) + static_cast<double>(bv[idx]);
            want_add[idx] = h;
            ss += h * h;
          }
          const double scale = 1.0 / std::sqrt((ss / static_cast<double>(width)) + kEps);
          for (std::int64_t j = 0; j < width; ++j) {
            const auto idx = static_cast<std::size_t>((r * width) + j);
            want_mul[idx] =
                want_add[idx] * scale * static_cast<double>(wv[static_cast<std::size_t>(j)]);
          }
        }
        ExpectNmse(Download(add), want_add, kDefaultNmse, "add_rms_norm_mul_bf16 add");
        if (write_mul) {
          ExpectNmse(Download(mul), want_mul, kDefaultNmse, "add_rms_norm_mul_bf16 mul");
        }
        const auto got_bf16 = Download<ggml_bf16_t>(bf16);
        std::vector<float> got_f32(n);
        for (std::size_t i = 0; i < n; ++i) got_f32[i] = ggml_bf16_to_fp32(got_bf16[i]);
        ExpectNmse(got_f32, want_mul, 1e-4, "add_rms_norm_mul_bf16 bf16");

        // Exact in-place reuse of a for add is allowed and matches reference.
        ggml_tensor* ta2 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), av);
        ggml_tensor* add2 = ggml_add(c(), ta2, tb);
        add2->data = ta2->data;
        ggml_tensor* norm2 = Place(ggml_rms_norm(c(), add2, kEps));
        ggml_tensor* mul2 = Place(ggml_mul(c(), norm2, tw));
        ggml_tensor* bf16_2 = Place(kg::ToBf16(c(), mul2));
        ASSERT_TRUE(kg::CheckAddRmsNormMulBf16(add2, norm2, mul2, bf16_2));
        Launched(kg::RunAddRmsNormMulBf16(launch(), add2, norm2, mul2, bf16_2, write_mul),
                 "add_rms_norm_mul_bf16 in-place");
        ExpectNmse(Download(add2), want_add, kDefaultNmse, "add_rms_norm_mul_bf16 in-place add");
        const auto got_bf16_2 = Download<ggml_bf16_t>(bf16_2);
        for (std::size_t i = 0; i < n; ++i) got_f32[i] = ggml_bf16_to_fp32(got_bf16_2[i]);
        ExpectNmse(got_f32, want_mul, 1e-4, "add_rms_norm_mul_bf16 in-place bf16");
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, NormAddNormF32WithF16OutputMatchesSeparateOps) {
  constexpr std::int64_t width = 5376;
  constexpr std::int64_t rows = 4;
  constexpr float eps = 1e-6f;
  const auto n = static_cast<std::size_t>(width * rows);
  const std::vector<float> x1_h = Normal(1501, n, 1.0f);
  const std::vector<float> res_h = Normal(1502, n, 1.0f);
  const std::vector<float> w1_h = Normal(1503, static_cast<std::size_t>(width), 1.0f);
  const std::vector<float> w2_h = Normal(1504, static_cast<std::size_t>(width), 1.0f);
  const std::vector<float> sc_h{0.75f};

  ggml_tensor* x1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), x1_h);
  ggml_tensor* res = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), res_h);
  ggml_tensor* w1 = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), w1_h);
  ggml_tensor* w2 = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), w2_h);
  ggml_tensor* sc = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 1), sc_h);

  ggml_tensor* norm1 = Place(ggml_rms_norm(c(), x1, eps));
  ggml_tensor* mul1 = Place(ggml_mul(c(), norm1, w1));
  ggml_tensor* add1 = Place(ggml_add(c(), res, mul1));
  ggml_tensor* scale_mul = Place(ggml_mul(c(), add1, sc));
  ggml_tensor* norm2 = Place(ggml_rms_norm(c(), scale_mul, eps));
  ggml_tensor* mul2 = Place(ggml_mul(c(), norm2, w2));
  ggml_tensor* half = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, width, rows));
  ggml_tensor* copy = ggml_cpy(c(), mul2, half);
  copy->data = half->data;

  std::array<ggml_tensor*, 7> nodes{norm1, mul1, add1, scale_mul, norm2, mul2, copy};
  std::array<const ggml_tensor*, 7> cnodes{norm1, mul1, add1, scale_mul, norm2, mul2, copy};
  ASSERT_TRUE(kg::NormAddNormF32Pairs(cnodes));
  ASSERT_TRUE(kg::CheckNormAddNormF32(cnodes));
  Launched(kg::RunNormAddNormF32(launch(), nodes), "norm_add_norm_f32_with_f16");

  const auto got_out2 = Download(mul2);
  const auto got_half = Download<ggml_fp16_t>(half);
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_EQ(got_half[i], ggml_fp32_to_fp16(got_out2[i])) << "index " << i;
  }
}

TEST_F(GgmlExtOpsTest, AddSoftplusMulMatchesReferenceAndRejectsInvalid) {
  constexpr std::int64_t kNe0 = 48;
  constexpr std::int64_t kRows = 7;
  const auto n = static_cast<std::size_t>(kNe0 * kRows);
  const std::vector<float> av = Normal(1311, n, 4.0f);
  const std::vector<float> bv_bcast = Normal(1312, static_cast<std::size_t>(kNe0), 2.0f);
  const std::vector<float> cv_bcast = Normal(1313, static_cast<std::size_t>(kNe0), 1.5f);
  const std::vector<float> bv_full = Normal(1314, n, 2.0f);
  const std::vector<float> cv_full = Normal(1315, n, 1.5f);

  for (const bool bcast : {true, false}) {
    SCOPED_TRACE(bcast ? "broadcast" : "same_shape");
    ggml_tensor* ta = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kNe0, kRows), av);
    ggml_tensor* tb = bcast ? Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kNe0), bv_bcast)
                            : Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kNe0, kRows), bv_full);
    ggml_tensor* tc = bcast ? Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kNe0), cv_bcast)
                            : Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kNe0, kRows), cv_full);
    ggml_tensor* add = Place(ggml_add(c(), ta, tb));
    ggml_tensor* sp = Place(ggml_softplus(c(), add));
    ggml_tensor* mul = Place(ggml_mul(c(), sp, tc));
    ASSERT_TRUE(kg::AddSoftplusMulPairs(add, sp, mul));
    ASSERT_TRUE(kg::CheckAddSoftplusMul(add, sp, mul));
    Launched(kg::RunAddSoftplusMul(launch(), add, sp, mul), "add_softplus_mul");

    std::vector<double> want(n);
    const auto& bv = bcast ? bv_bcast : bv_full;
    const auto& cv = bcast ? cv_bcast : cv_full;
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t col = i % static_cast<std::size_t>(kNe0);
      const double s = static_cast<double>(av[i]) + static_cast<double>(bv[bcast ? col : i]);
      const double sv = (s > 20.0) ? s : std::log1p(std::exp(s));
      want[i] = sv * static_cast<double>(cv[bcast ? col : i]);
    }
    ExpectNmse(Download(mul), want, kDefaultNmse, "add_softplus_mul");

    // In-place reuse of a for mul is allowed and matches reference.
    ggml_tensor* ta2 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kNe0, kRows), av);
    ggml_tensor* add2 = Place(ggml_add(c(), ta2, tb));
    ggml_tensor* sp2 = Place(ggml_softplus(c(), add2));
    ggml_tensor* mul2 = ggml_mul(c(), sp2, tc);
    mul2->data = ta2->data;
    ASSERT_TRUE(kg::CheckAddSoftplusMul(add2, sp2, mul2));
    Launched(kg::RunAddSoftplusMul(launch(), add2, sp2, mul2), "add_softplus_mul in-place");
    ExpectNmse(Download(mul2), want, kDefaultNmse, "add_softplus_mul in-place");
  }

  // Rejects self-operand mul(sp, sp) and mul(sp, add), overlap with b/c, and non-F32.
  ggml_tensor* ta = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kNe0, kRows), av);
  ggml_tensor* tb = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kNe0), bv_bcast);
  ggml_tensor* tc = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kNe0), cv_bcast);
  ggml_tensor* add = Place(ggml_add(c(), ta, tb));
  ggml_tensor* sp = Place(ggml_softplus(c(), add));
  ggml_tensor* mul_self_sp = Place(ggml_mul(c(), sp, sp));
  EXPECT_FALSE(kg::AddSoftplusMulPairs(add, sp, mul_self_sp));
  EXPECT_EQ(FailedCode(kg::CheckAddSoftplusMul(add, sp, mul_self_sp)), KernelError::kRejected);
  ggml_tensor* mul_self_add = Place(ggml_mul(c(), sp, add));
  EXPECT_FALSE(kg::AddSoftplusMulPairs(add, sp, mul_self_add));
  EXPECT_EQ(FailedCode(kg::CheckAddSoftplusMul(add, sp, mul_self_add)), KernelError::kRejected);
  ggml_tensor* mul_overlap_c = ggml_mul(c(), sp, tc);
  mul_overlap_c->data = tc->data;
  EXPECT_EQ(FailedCode(kg::CheckAddSoftplusMul(add, sp, mul_overlap_c)), KernelError::kRejected);
}

TEST_F(GgmlExtOpsTest, OwnerAttentionLayersShareMaskRange) {
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  if (arch < 80) GTEST_SKIP() << "owner common requires sm_80+";
  constexpr std::int64_t d = 128, heads = 16, kv_heads = 2, rows = 1, cells = 512, owners = 4;
  constexpr std::int64_t mask_rows = 32;
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  const auto mask_of = [&](int kind) {
    std::vector<float> m(n(cells * mask_rows * owners), -std::numeric_limits<float>::infinity());
    for (std::int64_t o = 0; o < owners; ++o) {
      const std::int64_t end = kind == 0   ? 120 + (o * 80)
                               : kind == 1 ? 64 + (o * 48)
                               : kind == 2 ? 200 + (o * 64)
                                           : 96 + (o * 32);
      const std::int64_t start = kind == 1 ? std::max<std::int64_t>(0, end - 96) : 0;
      for (std::int64_t c = start; c < std::min(end, cells); ++c) {
        m[n((o * mask_rows * cells) + c)] = 0.0F;
      }
    }
    return Halves(m);
  };
  ggml_tensor* masks[3];
  for (int i = 0; i < 3; ++i) {
    masks[i] =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, cells, mask_rows, 1, owners), mask_of(i));
  }
  std::array<ggml_tensor*, 4> ks{}, vs{};
  for (std::int64_t o = 0; o < owners; ++o) {
    ggml_tensor* tk0 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, kv_heads, cells),
                             Halves(Normal(n(1400 + o), n(d * kv_heads * cells))));
    ggml_tensor* tv0 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, kv_heads, cells),
                             Halves(Normal(n(1410 + o), n(d * kv_heads * cells))));
    ks[n(o)] = ggml_permute(c(), tk0, 0, 2, 1, 3);
    vs[n(o)] = ggml_permute(c(), tv0, 0, 2, 1, 3);
    ks[n(o)]->data = tk0->data;
    vs[n(o)]->data = tv0->data;
  }
  // Six layers interleaved across 2 shared masks (like Gemma local/global) + 1 unshared mask.
  constexpr std::array<int, 6> kLayerMask = {0, 1, 0, 1, 0, 2};
  kg::GraphPlan plan;
  std::vector<ggml_tensor*> nodes;
  for (std::size_t layer = 0; layer < kLayerMask.size(); ++layer) {
    ggml_tensor* tq0 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, heads, rows, owners),
                             Normal(1420 + layer, n(d * heads * rows * owners)));
    ggml_tensor* tq = ggml_permute(c(), tq0, 0, 2, 1, 3);
    tq->data = tq0->data;
    ggml_tensor* node = Place(kg::FlashAttnOwnersNode(
        c(), tq, masks[kLayerMask[layer]], ks, vs, static_cast<std::uint32_t>(owners),
        static_cast<std::uint32_t>(owners), 0, 0.0F, false, nullptr,
        1.0F / std::sqrt(static_cast<float>(d))));
    ASSERT_TRUE(kg::CheckFlashAttnOwnersCommonNode(node).has_value());
    nodes.push_back(node);
    plan.steps.push_back({.operation = llmp::ir::Fused(llmp::ir::FusedKind::kOwnerAttention),
                          .implementation = kg::kFlashAttnOwnersCommonName,
                          .nodes = {node}});
  }
  const auto scoped = kg::PlanStepScoped(launch(), plan);
  ASSERT_TRUE(scoped.has_value()) << scoped.error().detail;
  EXPECT_EQ(scoped->buffers, 2U);
  ASSERT_EQ(scoped->entries.size(), 5U);
  const std::array<bool, 5> ready = {false, false, true, true, true};
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(scoped->entries[i].step, i);
    EXPECT_EQ(scoped->entries[i].ready, ready[i]) << i;
  }
  EXPECT_EQ(scoped->entries[0].offset, scoped->entries[2].offset);
  EXPECT_NE(scoped->entries[0].offset, scoped->entries[1].offset);

  auto registry = llmp::execution::Registry::Create(kg::Implementations());
  ASSERT_TRUE(registry.has_value());
  auto bound = kg::BoundGraph::Bind(*registry, plan);
  ASSERT_TRUE(bound.has_value()) << bound.error().detail;
  const auto scratch = kg::PlanScratch(launch(), plan);
  ASSERT_TRUE(scratch.has_value());
  const std::uint64_t base = kg::StepScopedBase(*scratch);
  ASSERT_LE(base + scoped->bytes, launch().scratch_size(0).value());
  ASSERT_TRUE(bound->Scope(*scoped, launch().workspace().base + base, base).has_value());

  const auto alone = [&] {
    std::vector<std::vector<float>> out;
    for (ggml_tensor* node : nodes) {
      auto in = kg::FlashAttnOwnersCommonFromNode(node);
      EXPECT_TRUE(in.has_value());
      Launched(kg::FlashAttnOwnerRootsCommon(launch(), *in), "owner alone");
      out.push_back(Download(node));
    }
    return out;
  };
  const auto clear = [&] {
    for (ggml_tensor* node : nodes)
      ASSERT_EQ(cudaMemset(node->data, 0xff, ggml_nbytes(node)), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  };
  const auto want = alone();
  clear();
  ASSERT_TRUE(bound->Run(launch()).has_value());
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    ExpectSameBytes(Download(nodes[i]), want[i], std::format("scoped owner layer {}", i));
  }

  // Capture & replay after changing both shared masks.
  auto captured = launch().Capture([&](auto& context) { return bound->Run(context); });
  ASSERT_TRUE(captured.has_value()) << captured.error().detail;
  const auto upload = [&](ggml_tensor* mask, const std::vector<ggml_fp16_t>& values) {
    ASSERT_EQ(cudaMemcpy(mask->data, values.data(), ggml_nbytes(mask), cudaMemcpyHostToDevice),
              cudaSuccess);
  };
  upload(masks[0], mask_of(3));
  upload(masks[1], mask_of(2));
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto changed = alone();
  clear();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_TRUE(launch().Launch(*captured).has_value());
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    ExpectSameBytes(Download(nodes[i]), changed[i], std::format("replayed owner layer {}", i));
  }
  EXPECT_FALSE(launch().faulted());
}

TEST_F(GgmlExtOpsTest, OwnerCommonD128SplitKDecodeMatchesFp64) {
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  if (arch < 80) GTEST_SKIP() << "owner common requires sm_80+";
  struct Case {
    std::int64_t heads;
    std::int64_t kv_heads;
    std::int64_t owners;
    std::int64_t cells;
    int expected_group;
  };
  for (const Case tc : {Case{64, 8, 4, 512, 8}, Case{32, 16, 4, 512, 2}, Case{32, 8, 2, 256, 4}}) {
    SCOPED_TRACE(std::format("H{} KV{} O{} C{} G{}", tc.heads, tc.kv_heads, tc.owners, tc.cells,
                             tc.expected_group));
    constexpr std::int64_t d = 128;
    constexpr std::int64_t mask_rows = 32;
    const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));

    const auto q_vals = Normal(n(1500 + tc.heads), n(d * tc.heads * tc.owners));
    ggml_tensor* tq0 =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, tc.heads, 1, tc.owners), q_vals);
    ggml_tensor* tq = ggml_permute(c(), tq0, 0, 2, 1, 3);
    tq->data = tq0->data;

    std::vector<float> mask_vals(n(tc.cells * mask_rows * tc.owners),
                                 -std::numeric_limits<float>::infinity());
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      const std::int64_t start = (o % 2 == 1) ? 40 : 0;
      const std::int64_t end = std::min(tc.cells, 130 + (o * 73));
      for (std::int64_t c_idx = start; c_idx < end; ++c_idx) {
        mask_vals[n((o * mask_rows * tc.cells) + c_idx)] = 0.0F;
      }
    }
    const auto mask_h = Halves(mask_vals);
    ggml_tensor* mask =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, tc.cells, mask_rows, 1, tc.owners), mask_h);

    std::array<ggml_tensor*, 4> ks{}, vs{};
    std::vector<std::vector<ggml_fp16_t>> k_host(n(tc.owners)), v_host(n(tc.owners));
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      k_host[n(o)] = Halves(Normal(n(1510 + o), n(d * tc.kv_heads * tc.cells)));
      v_host[n(o)] = Halves(Normal(n(1520 + o), n(d * tc.kv_heads * tc.cells)));
      ggml_tensor* tk0 =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, tc.kv_heads, tc.cells), k_host[n(o)]);
      ggml_tensor* tv0 =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, tc.kv_heads, tc.cells), v_host[n(o)]);
      ks[n(o)] = ggml_permute(c(), tk0, 0, 2, 1, 3);
      vs[n(o)] = ggml_permute(c(), tv0, 0, 2, 1, 3);
      ks[n(o)]->data = tk0->data;
      vs[n(o)]->data = tv0->data;
    }
    ggml_tensor* node = Place(kg::FlashAttnOwnersNode(
        c(), tq, mask, ks, vs, static_cast<std::uint32_t>(tc.owners),
        static_cast<std::uint32_t>(tc.owners), 0, 0.0F, false, nullptr, scale));
    auto in = kg::FlashAttnOwnersCommonFromNode(node);
    ASSERT_TRUE(in.has_value()) << in.error().detail;
    auto plan = kg::PlanFlashAttnOwnersCommon(launch(), *in);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->group, tc.expected_group);
    Launched(kg::FlashAttnOwnerRootsCommon(launch(), *in), "d128 splitk");

    // FP64 oracle.
    std::vector<double> want(n(d * tc.heads * tc.owners), 0.0);
    const std::int64_t gqa = tc.heads / tc.kv_heads;
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      for (std::int64_t h = 0; h < tc.heads; ++h) {
        const std::int64_t kvh = h / gqa;
        std::vector<double> scores(n(tc.cells), -std::numeric_limits<double>::infinity());
        double max_s = -std::numeric_limits<double>::infinity();
        for (std::int64_t c_idx = 0; c_idx < tc.cells; ++c_idx) {
          const double mv = ggml_fp16_to_fp32(mask_h[n((o * mask_rows * tc.cells) + c_idx)]);
          if (!std::isfinite(mv)) continue;
          double dot = 0.0;
          for (std::int64_t i = 0; i < d; ++i) {
            const double qv = q_vals[n(((o * tc.heads) + h) * d + i)];
            const double kv =
                ggml_fp16_to_fp32(k_host[n(o)][n(((c_idx * tc.kv_heads) + kvh) * d + i)]);
            dot += qv * kv;
          }
          scores[n(c_idx)] = dot * static_cast<double>(scale) + mv;
          max_s = std::max(max_s, scores[n(c_idx)]);
        }
        double denom = 0.0;
        for (std::int64_t c_idx = 0; c_idx < tc.cells; ++c_idx) {
          if (!std::isfinite(scores[n(c_idx)])) continue;
          const double p = std::exp(scores[n(c_idx)] - max_s);
          denom += p;
          for (std::int64_t i = 0; i < d; ++i) {
            const double vv =
                ggml_fp16_to_fp32(v_host[n(o)][n(((c_idx * tc.kv_heads) + kvh) * d + i)]);
            want[n(((o * tc.heads) + h) * d + i)] += p * vv;
          }
        }
        for (std::int64_t i = 0; i < d; ++i) {
          want[n(((o * tc.heads) + h) * d + i)] /= denom;
        }
      }
    }
    ExpectNmse(Download(node), want, 1e-6, "d128 splitk vs fp64");
  }
}

TEST_F(GgmlExtOpsTest, OwnerCommonD64SplitKDecodeMatchesFp64) {
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  if (arch < 80) GTEST_SKIP() << "owner common requires sm_80+";
  struct Case {
    std::int64_t heads;
    std::int64_t kv_heads;
    std::int64_t owners;
    std::int64_t cells;
    int expected_group;
    bool bounded;
  };
  for (const Case tc : {Case{32, 8, 4, 512, 4, false}, Case{32, 8, 4, 512, 4, true},
                        Case{32, 8, 2, 256, 4, false}, Case{64, 8, 4, 512, 8, false},
                        Case{32, 16, 4, 512, 2, false}}) {
    SCOPED_TRACE(std::format("D64 H{} KV{} O{} C{} G{} B{}", tc.heads, tc.kv_heads, tc.owners,
                             tc.cells, tc.expected_group, tc.bounded ? 1 : 0));
    constexpr std::int64_t d = 64;
    constexpr std::int64_t mask_rows = 32;
    const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));

    const auto q_vals = Normal(n(1600 + tc.heads), n(d * tc.heads * tc.owners));
    ggml_tensor* tq0 =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, tc.heads, 1, tc.owners), q_vals);
    ggml_tensor* tq = ggml_permute(c(), tq0, 0, 2, 1, 3);
    tq->data = tq0->data;

    std::vector<std::int64_t> owner_cells(n(tc.owners), tc.cells);
    if (tc.bounded) {
      for (std::int64_t o = 0; o < tc.owners; ++o) {
        owner_cells[n(o)] = (o % 2 == 0) ? tc.cells : 256;
      }
    }
    std::vector<float> mask_vals(n(tc.cells * mask_rows * tc.owners),
                                 -std::numeric_limits<float>::infinity());
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      const std::int64_t start = (o % 2 == 1) ? 40 : 0;
      const std::int64_t end = std::min(owner_cells[n(o)], 130 + (o * 73));
      for (std::int64_t c_idx = start; c_idx < end; ++c_idx) {
        mask_vals[n((o * mask_rows * tc.cells) + c_idx)] = 0.0F;
      }
    }
    const auto mask_h = Halves(mask_vals);
    ggml_tensor* mask =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, tc.cells, mask_rows, 1, tc.owners), mask_h);

    std::array<ggml_tensor*, 4> ks{}, vs{};
    std::vector<std::vector<ggml_fp16_t>> k_host(n(tc.owners)), v_host(n(tc.owners));
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      const std::int64_t oc = owner_cells[n(o)];
      k_host[n(o)] = Halves(Normal(n(1610 + o), n(d * tc.kv_heads * oc)));
      v_host[n(o)] = Halves(Normal(n(1620 + o), n(d * tc.kv_heads * oc)));
      ggml_tensor* tk0 =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, tc.kv_heads, oc), k_host[n(o)]);
      ggml_tensor* tv0 =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, tc.kv_heads, oc), v_host[n(o)]);
      ks[n(o)] = ggml_permute(c(), tk0, 0, 2, 1, 3);
      vs[n(o)] = ggml_permute(c(), tv0, 0, 2, 1, 3);
      ks[n(o)]->data = tk0->data;
      vs[n(o)]->data = tv0->data;
    }
    ggml_tensor* node = Place(kg::FlashAttnOwnersNode(
        c(), tq, mask, ks, vs, static_cast<std::uint32_t>(tc.owners),
        static_cast<std::uint32_t>(tc.owners), 0, 0.0F, tc.bounded, nullptr, scale));
    auto in = kg::FlashAttnOwnersCommonFromNode(node);
    ASSERT_TRUE(in.has_value()) << in.error().detail;
    auto plan = kg::PlanFlashAttnOwnersCommon(launch(), *in);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->group, tc.expected_group);
    Launched(kg::FlashAttnOwnerRootsCommon(launch(), *in), "d64 splitk");

    std::vector<double> want(n(d * tc.heads * tc.owners), 0.0);
    const std::int64_t gqa = tc.heads / tc.kv_heads;
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      const std::int64_t oc = owner_cells[n(o)];
      for (std::int64_t h = 0; h < tc.heads; ++h) {
        const std::int64_t kvh = h / gqa;
        std::vector<double> scores(n(oc), -std::numeric_limits<double>::infinity());
        double max_s = -std::numeric_limits<double>::infinity();
        for (std::int64_t c_idx = 0; c_idx < oc; ++c_idx) {
          const double mv = ggml_fp16_to_fp32(mask_h[n((o * mask_rows * tc.cells) + c_idx)]);
          if (!std::isfinite(mv)) continue;
          double dot = 0.0;
          for (std::int64_t i = 0; i < d; ++i) {
            const double qv = q_vals[n(((o * tc.heads) + h) * d + i)];
            const double kv =
                ggml_fp16_to_fp32(k_host[n(o)][n(((c_idx * tc.kv_heads) + kvh) * d + i)]);
            dot += qv * kv;
          }
          scores[n(c_idx)] = dot * static_cast<double>(scale) + mv;
          max_s = std::max(max_s, scores[n(c_idx)]);
        }
        double denom = 0.0;
        for (std::int64_t c_idx = 0; c_idx < oc; ++c_idx) {
          if (!std::isfinite(scores[n(c_idx)])) continue;
          const double p = std::exp(scores[n(c_idx)] - max_s);
          denom += p;
          for (std::int64_t i = 0; i < d; ++i) {
            const double vv =
                ggml_fp16_to_fp32(v_host[n(o)][n(((c_idx * tc.kv_heads) + kvh) * d + i)]);
            want[n(((o * tc.heads) + h) * d + i)] += p * vv;
          }
        }
        for (std::int64_t i = 0; i < d; ++i) {
          want[n(((o * tc.heads) + h) * d + i)] /= denom;
        }
      }
    }
    ExpectNmse(Download(node), want, 1e-6, "d64 splitk vs fp64");
  }
}

TEST_F(GgmlExtOpsTest, OwnerCommonD256GroupSplitKDecodeMatchesFp64) {
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  if (arch < 80) GTEST_SKIP() << "owner common requires sm_80+";
  struct Case {
    std::int64_t heads;
    std::int64_t kv_heads;
    std::int64_t owners;
    std::int64_t cells;
    float softcap;
    int expected_group;
    std::int64_t mask_rows;
  };
  for (const Case tc : {Case{8, 4, 4, 512, 0.0F, 2, 32}, Case{8, 4, 4, 512, 50.0F, 2, 32},
                        Case{16, 4, 2, 256, 0.0F, 4, 32}, Case{24, 4, 4, 512, 0.0F, 6, 32},
                        Case{24, 4, 4, 512, 50.0F, 6, 32}, Case{24, 2, 4, 512, 0.0F, 12, 1},
                        Case{24, 2, 4, 512, 0.0F, 12, 32}}) {
    SCOPED_TRACE(std::format("H{} KV{} O{} C{} SC{} G{} MR{}", tc.heads, tc.kv_heads, tc.owners,
                             tc.cells, tc.softcap, tc.expected_group, tc.mask_rows));
    constexpr std::int64_t d = 256;
    const std::int64_t mask_rows = tc.mask_rows;
    const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
    const float scale = tc.softcap > 0.0F ? 1.0F : (1.0F / std::sqrt(static_cast<float>(d)));

    const auto q_vals = Normal(n(1600 + tc.heads), n(d * tc.heads * tc.owners));
    ggml_tensor* tq0 =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, tc.heads, 1, tc.owners), q_vals);
    ggml_tensor* tq = ggml_permute(c(), tq0, 0, 2, 1, 3);
    tq->data = tq0->data;

    std::vector<float> mask_vals(n(tc.cells * mask_rows * tc.owners),
                                 -std::numeric_limits<float>::infinity());
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      const std::int64_t start = (o % 2 == 1) ? 40 : 0;
      const std::int64_t end = std::min(tc.cells, 130 + (o * 73));
      for (std::int64_t c_idx = start; c_idx < end; ++c_idx) {
        mask_vals[n((o * mask_rows * tc.cells) + c_idx)] = 0.0F;
      }
    }
    const auto mask_h = Halves(mask_vals);
    ggml_tensor* mask =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, tc.cells, mask_rows, 1, tc.owners), mask_h);

    std::array<ggml_tensor*, 4> ks{}, vs{};
    std::vector<std::vector<ggml_fp16_t>> k_host(n(tc.owners)), v_host(n(tc.owners));
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      k_host[n(o)] = Halves(Normal(n(1610 + o), n(d * tc.kv_heads * tc.cells)));
      v_host[n(o)] = Halves(Normal(n(1620 + o), n(d * tc.kv_heads * tc.cells)));
      ggml_tensor* tk0 =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, tc.kv_heads, tc.cells), k_host[n(o)]);
      ggml_tensor* tv0 =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, tc.kv_heads, tc.cells), v_host[n(o)]);
      ks[n(o)] = ggml_permute(c(), tk0, 0, 2, 1, 3);
      vs[n(o)] = ggml_permute(c(), tv0, 0, 2, 1, 3);
      ks[n(o)]->data = tk0->data;
      vs[n(o)]->data = tv0->data;
    }
    ggml_tensor* node = Place(kg::FlashAttnOwnersNode(
        c(), tq, mask, ks, vs, static_cast<std::uint32_t>(tc.owners),
        static_cast<std::uint32_t>(tc.owners), 0, tc.softcap, false, nullptr, scale));
    auto in = kg::FlashAttnOwnersCommonFromNode(node);
    ASSERT_TRUE(in.has_value()) << in.error().detail;
    auto plan = kg::PlanFlashAttnOwnersCommon(launch(), *in);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->group, tc.expected_group);
    Launched(kg::FlashAttnOwnerRootsCommon(launch(), *in), "d256 group splitk");

    // FP64 oracle.
    std::vector<double> want(n(d * tc.heads * tc.owners), 0.0);
    const std::int64_t gqa = tc.heads / tc.kv_heads;
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      for (std::int64_t h = 0; h < tc.heads; ++h) {
        const std::int64_t kvh = h / gqa;
        std::vector<double> scores(n(tc.cells), -std::numeric_limits<double>::infinity());
        double max_s = -std::numeric_limits<double>::infinity();
        for (std::int64_t c_idx = 0; c_idx < tc.cells; ++c_idx) {
          const double mv = ggml_fp16_to_fp32(mask_h[n((o * mask_rows * tc.cells) + c_idx)]);
          if (!std::isfinite(mv)) continue;
          double dot = 0.0;
          for (std::int64_t i = 0; i < d; ++i) {
            const double qv = q_vals[n(((o * tc.heads) + h) * d + i)];
            const double kv =
                ggml_fp16_to_fp32(k_host[n(o)][n(((c_idx * tc.kv_heads) + kvh) * d + i)]);
            dot += qv * kv;
          }
          double s = dot * static_cast<double>(scale);
          if (tc.softcap > 0.0F) {
            s = static_cast<double>(tc.softcap) * std::tanh(s / static_cast<double>(tc.softcap));
          }
          scores[n(c_idx)] = s + mv;
          max_s = std::max(max_s, scores[n(c_idx)]);
        }
        double denom = 0.0;
        for (std::int64_t c_idx = 0; c_idx < tc.cells; ++c_idx) {
          if (!std::isfinite(scores[n(c_idx)])) continue;
          const double p = std::exp(scores[n(c_idx)] - max_s);
          denom += p;
          for (std::int64_t i = 0; i < d; ++i) {
            const double vv =
                ggml_fp16_to_fp32(v_host[n(o)][n(((c_idx * tc.kv_heads) + kvh) * d + i)]);
            want[n(((o * tc.heads) + h) * d + i)] += p * vv;
          }
        }
        for (std::int64_t i = 0; i < d; ++i) {
          want[n(((o * tc.heads) + h) * d + i)] /= denom;
        }
      }
    }
    ExpectNmse(Download(node), want, 1e-6, "d256 group splitk vs fp64");
  }
}

TEST_F(GgmlExtOpsTest, OwnerCommonD512Group8SplitKDecodeMatchesFp64) {
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  if (arch < 80) GTEST_SKIP() << "owner common requires sm_80+";
  struct Case {
    std::int64_t owners;
    std::int64_t cells;
    float softcap;
  };
  for (const Case tc : {Case{1, 512, 0.0F}, Case{4, 512, 0.0F}, Case{4, 512, 50.0F}}) {
    SCOPED_TRACE(std::format("D512 G8 O{} C{} SC{}", tc.owners, tc.cells, tc.softcap));
    constexpr std::int64_t d = 512;
    constexpr std::int64_t heads = 32;
    constexpr std::int64_t kv_heads = 4;
    constexpr std::int64_t mask_rows = 32;
    const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
    const float scale = tc.softcap > 0.0F ? 1.0F : (1.0F / std::sqrt(static_cast<float>(d)));

    const auto q_vals = Normal(n(1700 + tc.owners), n(d * heads * tc.owners));
    ggml_tensor* tq0 =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, d, heads, 1, tc.owners), q_vals);
    ggml_tensor* tq = ggml_permute(c(), tq0, 0, 2, 1, 3);
    tq->data = tq0->data;

    std::vector<float> mask_vals(n(tc.cells * mask_rows * tc.owners),
                                 -std::numeric_limits<float>::infinity());
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      const std::int64_t start = (o % 2 == 1) ? 32 : 0;
      const std::int64_t end = std::min(tc.cells, 161 + (o * 63));
      for (std::int64_t c_idx = start; c_idx < end; ++c_idx) {
        mask_vals[n((o * mask_rows * tc.cells) + c_idx)] = 0.0F;
      }
    }
    const auto mask_h = Halves(mask_vals);
    ggml_tensor* mask =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, tc.cells, mask_rows, 1, tc.owners), mask_h);

    std::array<ggml_tensor*, 4> ks{}, vs{};
    std::vector<std::vector<ggml_fp16_t>> k_host(n(tc.owners)), v_host(n(tc.owners));
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      k_host[n(o)] = Halves(Normal(n(1710 + o), n(d * kv_heads * tc.cells)));
      v_host[n(o)] = Halves(Normal(n(1720 + o), n(d * kv_heads * tc.cells)));
      ggml_tensor* tk0 =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, kv_heads, tc.cells), k_host[n(o)]);
      ggml_tensor* tv0 =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, d, kv_heads, tc.cells), v_host[n(o)]);
      ks[n(o)] = ggml_permute(c(), tk0, 0, 2, 1, 3);
      vs[n(o)] = ggml_permute(c(), tv0, 0, 2, 1, 3);
      ks[n(o)]->data = tk0->data;
      vs[n(o)]->data = tv0->data;
    }

    ggml_tensor* node = nullptr;
    if (tc.owners == 1) {
      node = Place(ggml_flash_attn_ext(c(), tq, ks[0], vs[0], mask, scale, 0.0F, tc.softcap));
      ASSERT_TRUE(kg::SupportsSingleD512Gqa8SplitK(node));
      auto scoped_key = kg::FlashAttnSingleD512Gqa8SplitKScoped(launch(), node);
      ASSERT_TRUE(scoped_key.has_value());
      EXPECT_EQ(scoped_key->bytes, sizeof(int));
      auto plan = kg::PlanFlashAttnMma(launch(), node, false);
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      EXPECT_EQ(plan->group, 8);
      Launched(kg::FlashAttnMma(launch(), node, false), "single d512 gqa8 splitk");
    } else {
      node = Place(kg::FlashAttnOwnersNode(
          c(), tq, mask, ks, vs, static_cast<std::uint32_t>(tc.owners),
          static_cast<std::uint32_t>(tc.owners), 0, tc.softcap, false, nullptr, scale));
      auto in = kg::FlashAttnOwnersCommonFromNode(node);
      ASSERT_TRUE(in.has_value()) << in.error().detail;
      auto plan = kg::PlanFlashAttnOwnersCommon(launch(), *in);
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      EXPECT_EQ(plan->group, 8);
      Launched(kg::FlashAttnOwnerRootsCommon(launch(), *in), "d512 group8 splitk");
    }

    std::vector<double> want(n(d * heads * tc.owners), 0.0);
    constexpr std::int64_t gqa = heads / kv_heads;
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      for (std::int64_t h = 0; h < heads; ++h) {
        const std::int64_t kvh = h / gqa;
        std::vector<double> scores(n(tc.cells), -std::numeric_limits<double>::infinity());
        double max_s = -std::numeric_limits<double>::infinity();
        for (std::int64_t c_idx = 0; c_idx < tc.cells; ++c_idx) {
          const double mv = ggml_fp16_to_fp32(mask_h[n((o * mask_rows * tc.cells) + c_idx)]);
          if (!std::isfinite(mv)) continue;
          double dot = 0.0;
          for (std::int64_t i = 0; i < d; ++i) {
            const double qv = q_vals[n(((o * heads) + h) * d + i)];
            const double kv =
                ggml_fp16_to_fp32(k_host[n(o)][n(((c_idx * kv_heads) + kvh) * d + i)]);
            dot += qv * kv;
          }
          double s = dot * static_cast<double>(scale);
          if (tc.softcap > 0.0F) {
            s = static_cast<double>(tc.softcap) * std::tanh(s / static_cast<double>(tc.softcap));
          }
          scores[n(c_idx)] = s + mv;
          max_s = std::max(max_s, scores[n(c_idx)]);
        }
        double denom = 0.0;
        for (std::int64_t c_idx = 0; c_idx < tc.cells; ++c_idx) {
          if (!std::isfinite(scores[n(c_idx)])) continue;
          const double p = std::exp(scores[n(c_idx)] - max_s);
          denom += p;
          for (std::int64_t i = 0; i < d; ++i) {
            const double vv =
                ggml_fp16_to_fp32(v_host[n(o)][n(((c_idx * kv_heads) + kvh) * d + i)]);
            want[n(((o * heads) + h) * d + i)] += p * vv;
          }
        }
        for (std::int64_t i = 0; i < d; ++i) {
          want[n(((o * heads) + h) * d + i)] /= denom;
        }
      }
    }
    ExpectNmse(Download(node), want, 1e-6, "d512 group8 splitk vs fp64");
  }
}

TEST_F(GgmlExtOpsTest, OwnerCommonGrouped8And2MultiRowMatchesReferenceAndC1Parity) {
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  if (arch < 80) GTEST_SKIP() << "owner common requires sm_80+";
  auto host_ref = [](const std::vector<float>& q, const std::vector<ggml_fp16_t>& k,
                     const std::vector<ggml_fp16_t>& v, const std::vector<ggml_fp16_t>& mask, int d,
                     int rows, int heads, int kv_heads, int cells, float scale) {
    const int gqa = heads / kv_heads;
    std::vector<float> out(static_cast<std::size_t>(d * heads * rows), 0.0F);
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < heads; ++h) {
        const int kvh = h / gqa;
        double m = -std::numeric_limits<double>::infinity();
        std::vector<double> scores(static_cast<std::size_t>(cells),
                                   -std::numeric_limits<double>::infinity());
        for (int ci = 0; ci < cells; ++ci) {
          const float mv = ggml_fp16_to_fp32(
              mask[(static_cast<std::size_t>(r) * static_cast<std::size_t>(cells)) +
                   static_cast<std::size_t>(ci)]);
          if (std::isinf(mv) && mv < 0.0F) continue;
          double dot = 0.0;
          for (int i = 0; i < d; ++i) {
            const double qv = static_cast<double>(
                q[(((static_cast<std::size_t>(r) * static_cast<std::size_t>(heads)) +
                    static_cast<std::size_t>(h)) *
                   static_cast<std::size_t>(d)) +
                  static_cast<std::size_t>(i)]);
            const double kv = static_cast<double>(ggml_fp16_to_fp32(
                k[(((static_cast<std::size_t>(ci) * static_cast<std::size_t>(kv_heads)) +
                    static_cast<std::size_t>(kvh)) *
                   static_cast<std::size_t>(d)) +
                  static_cast<std::size_t>(i)]));
            dot += qv * kv;
          }
          const double s = (dot * static_cast<double>(scale)) + static_cast<double>(mv);
          scores[static_cast<std::size_t>(ci)] = s;
          if (s > m) m = s;
        }
        double l = 0.0;
        std::vector<double> acc(static_cast<std::size_t>(d), 0.0);
        if (std::isfinite(m)) {
          for (int ci = 0; ci < cells; ++ci) {
            if (!std::isfinite(scores[static_cast<std::size_t>(ci)])) continue;
            const double p = std::exp(scores[static_cast<std::size_t>(ci)] - m);
            l += p;
            for (int i = 0; i < d; ++i) {
              acc[static_cast<std::size_t>(i)] +=
                  p * static_cast<double>(ggml_fp16_to_fp32(
                          v[(((static_cast<std::size_t>(ci) * static_cast<std::size_t>(kv_heads)) +
                              static_cast<std::size_t>(kvh)) *
                             static_cast<std::size_t>(d)) +
                            static_cast<std::size_t>(i)]));
            }
          }
        }
        const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
        for (int i = 0; i < d; ++i) {
          out[(((static_cast<std::size_t>(r) * static_cast<std::size_t>(heads)) +
                static_cast<std::size_t>(h)) *
               static_cast<std::size_t>(d)) +
              static_cast<std::size_t>(i)] =
              static_cast<float>(acc[static_cast<std::size_t>(i)] * inv_l);
        }
      }
    }
    return out;
  };

  struct ShapeCase {
    int d;
    int heads;
    int kv_heads;
    int expected_group;
  };
  constexpr std::array<ShapeCase, 5> kCases = {{
      {.d = 256, .heads = 12, .kv_heads = 2, .expected_group = 8},  // partial GQA=6 (Qwen3.8-27B)
      {.d = 256, .heads = 64, .kv_heads = 1, .expected_group = 8},  // GQA=64 (DSpark-DSV4 verify)
      {.d = 512, .heads = 8, .kv_heads = 1, .expected_group = 8},   // GQA=8 (Gemma 4 global)
      {.d = 256, .heads = 4, .kv_heads = 2, .expected_group = 2},   // GQA=2 (Gemma 4 sliding)
      {.d = 512, .heads = 4, .kv_heads = 2, .expected_group = 2},   // GQA=2 D512
  }};
  constexpr int kCells = 512;
  constexpr int kOwners = 2;

  for (const ShapeCase& tc : kCases) {
    const float scale = 1.0F / std::sqrt(static_cast<float>(tc.d));
    for (const int rows : {2, 3, 5, 8}) {
      SCOPED_TRACE(std::format("OwnerCommonGrouped{} D{} H{} KV{} rows={}", tc.expected_group, tc.d,
                               tc.heads, tc.kv_heads, rows));
      const std::size_t owner_elems = static_cast<std::size_t>(tc.d) *
                                      static_cast<std::size_t>(tc.heads) *
                                      static_cast<std::size_t>(rows);
      const auto q_vals =
          Normal(8400U + static_cast<std::uint64_t>((tc.d * 3) + (tc.heads * 7) + rows),
                 owner_elems * static_cast<std::size_t>(kOwners), 0.35F);
      auto* q_c2 = ggml_new_tensor_4d(c(), GGML_TYPE_F32, tc.d, rows, tc.heads, kOwners);
      q_c2->nb[0] = sizeof(float);
      q_c2->nb[1] = static_cast<std::size_t>(tc.d * tc.heads) * sizeof(float);
      q_c2->nb[2] = static_cast<std::size_t>(tc.d) * sizeof(float);
      q_c2->nb[3] = owner_elems * sizeof(float);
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
        k_owners[o] = Halves(
            Normal(8500U + static_cast<std::uint64_t>(tc.d + (tc.heads * 5) + rows) + (o * 31U),
                   static_cast<std::size_t>(tc.d * tc.kv_heads * kCells), 0.25F));
        v_owners[o] = Halves(
            Normal(8600U + static_cast<std::uint64_t>(tc.d + (tc.heads * 5) + rows) + (o * 37U),
                   static_cast<std::size_t>(tc.d * tc.kv_heads * kCells), 0.25F));
        auto bind_kv = [&](const std::vector<ggml_fp16_t>& buf) {
          auto* t = ggml_new_tensor_4d(c(), GGML_TYPE_F16, tc.d, kCells, tc.kv_heads, 1);
          t->nb[0] = sizeof(ggml_fp16_t);
          t->nb[1] = static_cast<std::size_t>(tc.d * tc.kv_heads) * sizeof(ggml_fp16_t);
          t->nb[2] = static_cast<std::size_t>(tc.d) * sizeof(ggml_fp16_t);
          t->nb[3] = static_cast<std::size_t>(tc.d * tc.kv_heads * kCells) * sizeof(ggml_fp16_t);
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
            mask_all[(((o * 32U) + static_cast<std::size_t>(r)) *
                      static_cast<std::size_t>(kCells)) +
                     static_cast<std::size_t>(ci)] = 0.0F;
          }
        }
      }
      const auto mask_f16 = Halves(mask_all);
      auto* m_c2 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kCells, 32, 1, kOwners), mask_f16);
      auto* out_c2 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, tc.d, tc.heads, rows, kOwners));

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
      EXPECT_EQ(plan_c2->group, tc.expected_group);
      const int expected_cols = tc.expected_group == 8 ? kg::OwnerCommonGrouped8Columns(rows)
                                                       : kg::OwnerCommonGrouped2Columns(rows);
      EXPECT_EQ(plan_c2->columns, expected_cols);
      EXPECT_EQ(plan_c2->query_tiles, 1);
      Launched(kg::FlashAttnOwnerRootsCommon(launch(), in_c2), "grouped8/2 multirow c2");
      const auto got_c2 = Download(out_c2);

      // Run C1 on owner 0 and verify bit-exact parity with C2 owner 0.
      auto* q_c1 = ggml_new_tensor_4d(c(), GGML_TYPE_F32, tc.d, rows, tc.heads, 1);
      q_c1->nb[0] = sizeof(float);
      q_c1->nb[1] = static_cast<std::size_t>(tc.d * tc.heads) * sizeof(float);
      q_c1->nb[2] = static_cast<std::size_t>(tc.d) * sizeof(float);
      q_c1->nb[3] = owner_elems * sizeof(float);
      TensorArena::Bind(q_c1, q_c2_addr);
      std::vector<ggml_fp16_t> m_o0(mask_f16.begin(),
                                    mask_f16.begin() + static_cast<std::ptrdiff_t>(kCells * 32));
      auto* m_c1 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kCells, 32, 1, 1), m_o0);
      auto* out_c1 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, tc.d, tc.heads, rows, 1));
      kg::FlashAttnOwners in_c1{};
      in_c1.q = q_c1;
      in_c1.mask = m_c1;
      in_c1.k[0] = k_tensors[0];
      in_c1.v[0] = v_tensors[0];
      in_c1.output = out_c1;
      in_c1.logical_cohort = 1;
      in_c1.owner_count = 1;
      in_c1.scale = scale;
      Launched(kg::FlashAttnOwnerRootsCommon(launch(), in_c1), "grouped8/2 multirow c1");
      const auto got_c1 = Download(out_c1);
      for (std::size_t i = 0; i < got_c1.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(got_c2[i]), std::bit_cast<std::uint32_t>(got_c1[i]))
            << "C1 vs C2 owner-0 bit-exact mismatch d=" << tc.d << " rows=" << rows << " idx=" << i;
      }

      // Verify both owners against independent FP64 host reference.
      for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
        std::vector<float> qo(q_vals.begin() + static_cast<std::ptrdiff_t>(o * owner_elems),
                              q_vals.begin() + static_cast<std::ptrdiff_t>((o + 1U) * owner_elems));
        std::vector<ggml_fp16_t> mo(
            mask_f16.begin() +
                static_cast<std::ptrdiff_t>(o * 32U * static_cast<std::size_t>(kCells)),
            mask_f16.begin() +
                static_cast<std::ptrdiff_t>(((o * 32U) + static_cast<std::size_t>(rows)) *
                                            static_cast<std::size_t>(kCells)));
        const auto want = host_ref(qo, k_owners[o], v_owners[o], mo, tc.d, rows, tc.heads,
                                   tc.kv_heads, kCells, scale);
        float max_diff = 0.0F;
        for (std::size_t i = 0; i < want.size(); ++i) {
          const float g = got_c2[(o * owner_elems) + i];
          ASSERT_TRUE(std::isfinite(g));
          max_diff = std::max(max_diff, std::fabs(g - want[i]));
        }
        EXPECT_LE(max_diff, 1e-3F) << "owner=" << o << " d=" << tc.d << " rows=" << rows;
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, MulMatBf16VecF16MatchesReference) {
  struct Case {
    std::int64_t k;
    std::int64_t n;
    std::int64_t rows;
  };
  for (const Case tc : {Case{512, 256, 1}, Case{512, 256, 2}, Case{512, 256, 4}, Case{4608, 64, 4},
                        Case{512, 2049, 4}}) {
    SCOPED_TRACE(std::format("F16 K{} N{} M{}", tc.k, tc.n, tc.rows));
    const auto w_f32 =
        Normal(static_cast<std::uint64_t>(1600 + tc.rows), static_cast<std::size_t>(tc.k * tc.n));
    const auto w_f16 = Halves(w_f32);
    const auto x_f32 = Normal(static_cast<std::uint64_t>(1610 + tc.rows),
                              static_cast<std::size_t>(tc.k * tc.rows));
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, tc.k, tc.n), w_f16);
    ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.k, tc.rows), x_f32);
    ggml_tensor* dst = Place(ggml_mul_mat(c(), tw, tx));
    ASSERT_TRUE(kg::CheckMulMatBf16Vec(dst).has_value());
    Launched(kg::MulMatBf16Vec(launch(), dst), "f16 vec128");
    std::vector<double> want(static_cast<std::size_t>(tc.n * tc.rows), 0.0);
    for (std::int64_t r = 0; r < tc.rows; ++r) {
      for (std::int64_t col = 0; col < tc.n; ++col) {
        double acc = 0.0;
        for (std::int64_t i = 0; i < tc.k; ++i) {
          acc += static_cast<double>(
                     ggml_fp16_to_fp32(w_f16[static_cast<std::size_t>(col * tc.k + i)])) *
                 static_cast<double>(x_f32[static_cast<std::size_t>(r * tc.k + i)]);
        }
        want[static_cast<std::size_t>(r * tc.n + col)] = acc;
      }
    }
    ExpectNmse(Download(dst), want, 1e-10, "f16 vec128 vs fp64");
  }
}

TEST_F(GgmlExtOpsTest, MulMatBf16VecBf16MatchesReferenceAndIsRowInvariant) {
  struct Case {
    std::int64_t k;
    std::int64_t n;
    std::int64_t rows;
  };
  // Covers kOutRows=2 (M=1,2,8; N<2048; N=1 and odd N tail), kOutRows=4 (M=3,4; N>=2048;
  // non-mult-4 N), and 128-bit fallback (K%16==8).
  for (const Case tc : {Case{256, 1, 4}, Case{264, 129, 4}, Case{512, 257, 1}, Case{512, 257, 4},
                        Case{5376, 2049, 3}, Case{5376, 2049, 4}, Case{512, 256, 8}}) {
    SCOPED_TRACE(std::format("BF16 K{} N{} M{}", tc.k, tc.n, tc.rows));
    const auto w_f32 = Normal(static_cast<std::uint64_t>(1700 + tc.rows + tc.n),
                              static_cast<std::size_t>(tc.k * tc.n));
    std::vector<ggml_bf16_t> w_bf16(w_f32.size());
    for (std::size_t i = 0; i < w_f32.size(); ++i) w_bf16[i] = ggml_fp32_to_bf16(w_f32[i]);
    const auto x_f32 = Normal(static_cast<std::uint64_t>(1710 + tc.rows),
                              static_cast<std::size_t>(tc.k * tc.rows));
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, tc.k, tc.n), w_bf16);
    ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.k, tc.rows), x_f32);
    ggml_tensor* dst = Place(ggml_mul_mat(c(), tw, tx));
    ASSERT_TRUE(kg::CheckMulMatBf16Vec(dst).has_value());
    Launched(kg::MulMatBf16Vec(launch(), dst), "bf16 vec256");
    const auto got = Download(dst);
    std::vector<double> want(static_cast<std::size_t>(tc.n * tc.rows), 0.0);
    for (std::int64_t r = 0; r < tc.rows; ++r) {
      for (std::int64_t col = 0; col < tc.n; ++col) {
        double acc = 0.0;
        for (std::int64_t i = 0; i < tc.k; ++i) {
          acc += static_cast<double>(
                     ggml_bf16_to_fp32(w_bf16[static_cast<std::size_t>(col * tc.k + i)])) *
                 static_cast<double>(x_f32[static_cast<std::size_t>(r * tc.k + i)]);
        }
        want[static_cast<std::size_t>(r * tc.n + col)] = acc;
      }
    }
    ExpectNmse(got, want, 1e-10, "bf16 vec256 vs fp64");

    // Verify bit-exact row invariance between M=1 (kOutRows=2) and M=rows (kOutRows=2 or 4).
    if (tc.rows > 1 && tc.rows <= 4) {
      for (std::int64_t r = 0; r < tc.rows; ++r) {
        std::vector<float> x_single(x_f32.begin() + r * tc.k, x_f32.begin() + (r + 1) * tc.k);
        ggml_tensor* tx1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.k, 1), x_single);
        ggml_tensor* dst1 = Place(ggml_mul_mat(c(), tw, tx1));
        ASSERT_TRUE(kg::CheckMulMatBf16Vec(dst1).has_value());
        Launched(kg::MulMatBf16Vec(launch(), dst1), "bf16 vec256 single");
        const auto got1 = Download(dst1);
        ASSERT_EQ(got1.size(), static_cast<std::size_t>(tc.n));
        for (std::int64_t col = 0; col < tc.n; ++col) {
          EXPECT_EQ(got[static_cast<std::size_t>(r * tc.n + col)],
                    got1[static_cast<std::size_t>(col)])
              << "bit mismatch at row=" << r << " col=" << col;
        }
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, SsmOwnersScanFusedDtMatchesUnfusedAndPdlChain) {
  constexpr std::int64_t kHeads = 8;
  constexpr std::int64_t kHeadDim = 64;
  constexpr std::int64_t kStateSize = 128;
  constexpr std::int64_t kGroups = 2;
  constexpr std::int64_t kInner = kHeads * kHeadDim;
  constexpr std::int64_t kConvCh = kInner + (2 * kGroups * kStateSize);
  constexpr std::int64_t kStateElems = kStateSize * kInner;
  constexpr std::int64_t kProjTot = kInner + kConvCh + kHeads;

  struct Case {
    int owners;
    int rows_per_owner;
    bool has_dt_clamp;
    float dt_min;
    float dt_max;
    bool bf16_gn;
  };
  const float kInf = std::numeric_limits<float>::infinity();
  const std::array cases = {
      Case{1, 1, true, 0.05f, 0.5f, false}, Case{1, 3, false, 0.0f, 0.0f, true},
      Case{1, 8, true, -kInf, kInf, false}, Case{2, 2, true, 0.05f, 0.5f, true},
      Case{4, 1, true, 0.05f, 0.5f, false}, Case{4, 2, false, 0.0f, 0.0f, true},
      Case{4, 2, true, -kInf, kInf, false},
  };

  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const Case tc = cases[ci];
    const std::int64_t tot = static_cast<std::int64_t>(tc.owners) * tc.rows_per_owner;
    SCOPED_TRACE(std::format("case={} owners={} rpo={} clamp={} bf16={}", ci, tc.owners,
                             tc.rows_per_owner, tc.has_dt_clamp, tc.bf16_gn));

    // Build wide in_proj buffer so z, xbc, and dt_raw are strided views.
    std::vector<float> proj_v = Normal(2100 + ci, static_cast<std::size_t>(kProjTot * tot), 1.0f);
    // Inject extreme dt_raw values to hit x > 20.0f softplus threshold and both clamp bounds.
    for (std::int64_t t = 0; t < tot; ++t) {
      for (std::int64_t h = 0; h < kHeads; ++h) {
        const float v =
            (h == 0)   ? 25.0f
            : (h == 1) ? -25.0f
            : (h == 2)
                ? 0.0f
                : proj_v[static_cast<std::size_t>((t * kProjTot) + kInner + kConvCh + h)] * 5.0f;
        proj_v[static_cast<std::size_t>((t * kProjTot) + kInner + kConvCh + h)] = v;
      }
    }
    const auto cw_v = Normal(2110 + ci, static_cast<std::size_t>(4 * kConvCh), 0.3f);
    const auto cb_v = Normal(2120 + ci, static_cast<std::size_t>(kConvCh), 0.2f);
    const auto dt_bias_v = Normal(2130 + ci, static_cast<std::size_t>(kHeads), 0.5f);
    auto a_v = Normal(2140 + ci, static_cast<std::size_t>(kHeads), 0.5f);
    for (float& x : a_v) x = -std::fabs(x) - 0.1f;
    const auto d_v = Normal(2150 + ci, static_cast<std::size_t>(kHeads), 0.5f);
    const auto nw_v = Normal(2160 + ci, static_cast<std::size_t>(kInner), 0.5f);

    std::vector<std::vector<float>> hist_init(static_cast<std::size_t>(tc.owners));
    std::vector<std::vector<float>> state_init(static_cast<std::size_t>(tc.owners));
    for (int o = 0; o < tc.owners; ++o) {
      hist_init[static_cast<std::size_t>(o)] =
          Normal(2200 + (ci * 16) + static_cast<std::size_t>(o),
                 static_cast<std::size_t>(3 * kConvCh), 0.4f);
      state_init[static_cast<std::size_t>(o)] =
          Normal(2300 + (ci * 16) + static_cast<std::size_t>(o),
                 static_cast<std::size_t>(kStateElems), 0.2f);
    }

    ggml_tensor* t_proj = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kProjTot, tot), proj_v);
    const std::size_t el = sizeof(float);
    ggml_tensor* t_z = ggml_view_2d(c(), t_proj, kInner, tot, kProjTot * el, 0);
    ggml_tensor* t_xbc = ggml_view_2d(c(), t_proj, kConvCh, tot, kProjTot * el,
                                      static_cast<std::size_t>(kInner) * el);
    ggml_tensor* t_dt_raw = ggml_view_2d(c(), t_proj, kHeads, tot, kProjTot * el,
                                         static_cast<std::size_t>(kInner + kConvCh) * el);
    ggml_tensor* t_cw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kConvCh), cw_v);
    ggml_tensor* t_cb = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kConvCh), cb_v);
    ggml_tensor* t_dt_bias = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), dt_bias_v);
    ggml_tensor* t_a = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), a_v);
    ggml_tensor* t_d = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), d_v);
    ggml_tensor* t_nw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kInner), nw_v);

    // Run 1: Unfused GPU dt gate (Add -> Softplus -> Clamp? -> Mul) + unfused SsmOwnersScan.
    ggml_tensor* t_add = Place(ggml_add(c(), t_dt_raw, t_dt_bias));
    Launched(kg::Add(launch(), t_add), "dt add");
    ggml_tensor* t_dt_pre = Place(ggml_softplus(c(), t_add));
    Launched(kg::Unary(launch(), t_dt_pre), "dt softplus");
    if (tc.has_dt_clamp) {
      t_dt_pre = Place(ggml_clamp(c(), t_dt_pre, tc.dt_min, tc.dt_max));
      Launched(kg::Clamp(launch(), t_dt_pre), "dt clamp");
    }
    ggml_tensor* t_dt_u = ggml_reshape_3d(c(), t_dt_pre, 1, kHeads, tot);
    ggml_tensor* t_a_r = ggml_reshape_3d(c(), t_a, 1, kHeads, 1);
    ggml_tensor* t_gate_u = Place(ggml_mul(c(), t_dt_u, t_a_r));
    Launched(kg::Mul(launch(), t_gate_u), "dt mul a");

    std::vector<ggml_tensor*> hist_u(static_cast<std::size_t>(tc.owners));
    std::vector<ggml_tensor*> state_u(static_cast<std::size_t>(tc.owners));
    for (int o = 0; o < tc.owners; ++o) {
      hist_u[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kConvCh, 1),
                hist_init[static_cast<std::size_t>(o)]);
      state_u[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kStateElems, 1),
                state_init[static_cast<std::size_t>(o)]);
    }
    ggml_tensor* conv_u = Place(kg::SsmOwnersConv(c(), t_xbc, t_cw, t_cb, hist_u));
    ggml_tensor* scan_u = Place(kg::SsmOwnersScan(c(), conv_u, t_gate_u, t_dt_u, t_d, nullptr,
                                                  state_u, kHeads, kHeadDim, kStateSize, kGroups,
                                                  /*fused_dt=*/false));
    ggml_tensor* scan_u_2d = ggml_reshape_2d(c(), scan_u, kInner, tot);
    ggml_tensor* gn_u = Place(kg::SsmGateNorm(c(), scan_u_2d, t_z, t_nw, kGroups, 1e-5f,
                                              tc.bf16_gn ? GGML_TYPE_BF16 : GGML_TYPE_F32));
    Launched(kg::RunSsmOwnersConv(launch(), conv_u), "ssm_owners_conv unfused");
    Launched(kg::RunSsmOwnersScan(launch(), scan_u), "ssm_owners_scan unfused");
    Launched(kg::RunSsmGateNorm(launch(), gn_u), "ssm_gate_norm unfused");

    // Run 2: Fused dt path (SsmOwnersConv -> SsmOwnersScan(fused_dt) -> SsmGateNorm).
    std::vector<ggml_tensor*> hist_f(static_cast<std::size_t>(tc.owners));
    std::vector<ggml_tensor*> state_f(static_cast<std::size_t>(tc.owners));
    for (int o = 0; o < tc.owners; ++o) {
      hist_f[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kConvCh, 1),
                hist_init[static_cast<std::size_t>(o)]);
      state_f[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kStateElems, 1),
                state_init[static_cast<std::size_t>(o)]);
    }
    ggml_tensor* conv_f = Place(kg::SsmOwnersConv(c(), t_xbc, t_cw, t_cb, hist_f));
    ggml_tensor* scan_f = Place(kg::SsmOwnersScan(
        c(), conv_f, t_dt_raw, t_dt_bias, t_d, t_a, state_f, kHeads, kHeadDim, kStateSize, kGroups,
        /*fused_dt=*/true, tc.has_dt_clamp, tc.dt_min, tc.dt_max));
    ggml_tensor* scan_f_2d = ggml_reshape_2d(c(), scan_f, kInner, tot);
    ggml_tensor* gn_f = Place(kg::SsmGateNorm(c(), scan_f_2d, t_z, t_nw, kGroups, 1e-5f,
                                              tc.bf16_gn ? GGML_TYPE_BF16 : GGML_TYPE_F32));
    Launched(kg::RunSsmOwnersConv(launch(), conv_f), "ssm_owners_conv fused");
    Launched(kg::RunSsmOwnersScan(launch(), scan_f), "ssm_owners_scan fused");
    Launched(kg::RunSsmGateNorm(launch(), gn_f), "ssm_gate_norm fused");

    const auto got_scan_u = Download(scan_u);
    const auto got_scan_f = Download(scan_f);
    ASSERT_EQ(got_scan_f.size(), got_scan_u.size());
    for (std::size_t i = 0; i < got_scan_u.size(); ++i) {
      EXPECT_EQ(got_scan_f[i], got_scan_u[i]) << "scan bit mismatch at " << i;
    }
    for (int o = 0; o < tc.owners; ++o) {
      const auto su = Download(state_u[static_cast<std::size_t>(o)]);
      const auto sf = Download(state_f[static_cast<std::size_t>(o)]);
      ASSERT_EQ(sf.size(), su.size());
      for (std::size_t i = 0; i < su.size(); ++i) {
        EXPECT_EQ(sf[i], su[i]) << "state bit mismatch owner=" << o << " idx=" << i;
      }
    }
    if (tc.bf16_gn) {
      const auto gnu = Download<ggml_bf16_t>(gn_u);
      const auto gnf = Download<ggml_bf16_t>(gn_f);
      ASSERT_EQ(gnf.size(), gnu.size());
      for (std::size_t i = 0; i < gnu.size(); ++i) {
        EXPECT_EQ(gnf[i].bits, gnu[i].bits) << "gn bf16 bit mismatch at " << i;
      }
    } else {
      const auto gnu = Download(gn_u);
      const auto gnf = Download(gn_f);
      ASSERT_EQ(gnf.size(), gnu.size());
      for (std::size_t i = 0; i < gnu.size(); ++i) {
        EXPECT_EQ(gnf[i], gnu[i]) << "gn f32 bit mismatch at " << i;
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, SsmOwnersConvScanFusedMatchesUnfusedBitExact) {
  constexpr std::int64_t kHeads = 16;
  constexpr std::int64_t kHeadDim = 64;
  constexpr std::int64_t kStateSize = 128;
  constexpr std::int64_t kGroups = 4;
  constexpr std::int64_t kInner = kHeads * kHeadDim;
  constexpr std::int64_t kConvCh = kInner + (2 * kGroups * kStateSize);
  constexpr std::int64_t kStateElems = kStateSize * kInner;
  constexpr std::int64_t kProjTot = kInner + kConvCh + kHeads;

  struct Case {
    int owners;
    bool has_bias;
    bool fused_dt;
    bool has_dt_clamp;
  };
  const std::array cases = {
      Case{1, true, true, true}, Case{1, false, false, false}, Case{2, true, true, false},
      Case{4, true, true, true}, Case{4, false, true, false},  Case{4, true, false, false},
  };

  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const Case tc = cases[ci];
    const std::int64_t tot = tc.owners;
    SCOPED_TRACE(std::format("case={} owners={} bias={} fused_dt={} clamp={}", ci, tc.owners,
                             tc.has_bias, tc.fused_dt, tc.has_dt_clamp));

    const auto cw_v = Normal(7110 + ci, static_cast<std::size_t>(4 * kConvCh), 0.3f);
    const auto cb_v = Normal(7120 + ci, static_cast<std::size_t>(kConvCh), 0.2f);
    const auto dt_bias_v = Normal(7130 + ci, static_cast<std::size_t>(kHeads), 0.5f);
    auto a_v = Normal(7140 + ci, static_cast<std::size_t>(kHeads), 0.5f);
    for (float& x : a_v) x = -std::fabs(x) - 0.1f;
    const auto d_v = Normal(7150 + ci, static_cast<std::size_t>(kHeads), 0.5f);

    ggml_tensor* t_cw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kConvCh), cw_v);
    ggml_tensor* t_cb =
        tc.has_bias ? Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kConvCh), cb_v) : nullptr;
    ggml_tensor* t_dt_bias = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), dt_bias_v);
    ggml_tensor* t_a = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), a_v);
    ggml_tensor* t_d = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), d_v);

    std::vector<ggml_tensor*> hist_u(static_cast<std::size_t>(tc.owners));
    std::vector<ggml_tensor*> state_u(static_cast<std::size_t>(tc.owners));
    std::vector<ggml_tensor*> hist_f(static_cast<std::size_t>(tc.owners));
    std::vector<ggml_tensor*> state_f(static_cast<std::size_t>(tc.owners));
    for (int o = 0; o < tc.owners; ++o) {
      const auto h_init = Normal(7200 + (ci * 16) + static_cast<std::size_t>(o),
                                 static_cast<std::size_t>(3 * kConvCh), 0.4f);
      const auto s_init = Normal(7300 + (ci * 16) + static_cast<std::size_t>(o),
                                 static_cast<std::size_t>(kStateElems), 0.2f);
      hist_u[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kConvCh, 1), h_init);
      state_u[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kStateElems, 1), s_init);
      hist_f[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kConvCh, 1), h_init);
      state_f[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kStateElems, 1), s_init);
    }

    // Run 3 back-to-back steps to verify atomic counter reset and stateful parity.
    for (int step = 0; step < 3; ++step) {
      const auto proj_v = Normal(7400 + (ci * 8) + static_cast<std::size_t>(step),
                                 static_cast<std::size_t>(kProjTot * tot), 1.0f);
      ggml_tensor* t_proj = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kProjTot, tot), proj_v);
      const std::size_t el = sizeof(float);
      ggml_tensor* t_xbc = ggml_view_2d(c(), t_proj, kConvCh, tot, kProjTot * el,
                                        static_cast<std::size_t>(kInner) * el);
      ggml_tensor* t_dt_raw = ggml_view_2d(c(), t_proj, kHeads, tot, kProjTot * el,
                                           static_cast<std::size_t>(kInner + kConvCh) * el);

      ggml_tensor* s1 = t_dt_raw;
      ggml_tensor* s2 = t_dt_bias;
      ggml_tensor* ah = t_a;
      if (!tc.fused_dt) {
        const auto gate_v = Normal(7500 + (ci * 8) + static_cast<std::size_t>(step),
                                   static_cast<std::size_t>(kHeads * tot), 0.3f);
        auto dt_v = Normal(7600 + (ci * 8) + static_cast<std::size_t>(step),
                           static_cast<std::size_t>(kHeads * tot), 0.3f);
        for (float& v : dt_v) v = std::fabs(v) + 0.05f;
        s1 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, tot), gate_v);
        s2 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, tot), dt_v);
        ah = nullptr;
      }

      ggml_tensor* conv_u = Place(kg::SsmOwnersConv(c(), t_xbc, t_cw, t_cb, hist_u));
      ggml_tensor* scan_u =
          Place(kg::SsmOwnersScan(c(), conv_u, s1, s2, t_d, ah, state_u, kHeads, kHeadDim,
                                  kStateSize, kGroups, tc.fused_dt, tc.has_dt_clamp, 0.05f, 0.5f));
      Launched(kg::RunSsmOwnersConv(launch(), conv_u), "ssm_owners_conv ref");
      Launched(kg::RunSsmOwnersScan(launch(), scan_u), "ssm_owners_scan ref");

      ggml_tensor* conv_f = Place(kg::SsmOwnersConv(c(), t_xbc, t_cw, t_cb, hist_f));
      ggml_tensor* scan_f =
          Place(kg::SsmOwnersScan(c(), conv_f, s1, s2, t_d, ah, state_f, kHeads, kHeadDim,
                                  kStateSize, kGroups, tc.fused_dt, tc.has_dt_clamp, 0.05f, 0.5f));
      ASSERT_TRUE(kg::SsmOwnersConvScanPairs(conv_f, scan_f));
      Launched(kg::RunSsmOwnersConvScan(launch(), conv_f, scan_f), "ssm_owners_conv_scan fused");

      const auto got_u = Download(scan_u);
      const auto got_f = Download(scan_f);
      ASSERT_EQ(got_f.size(), got_u.size());
      for (std::size_t i = 0; i < got_u.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(got_f[i]), std::bit_cast<std::uint32_t>(got_u[i]))
            << "step=" << step << " dst bit mismatch at " << i;
      }
      for (int o = 0; o < tc.owners; ++o) {
        const auto hu = Download(hist_u[static_cast<std::size_t>(o)]);
        const auto hf = Download(hist_f[static_cast<std::size_t>(o)]);
        ASSERT_EQ(hf.size(), hu.size());
        for (std::size_t i = 0; i < hu.size(); ++i) {
          EXPECT_EQ(std::bit_cast<std::uint32_t>(hf[i]), std::bit_cast<std::uint32_t>(hu[i]))
              << "step=" << step << " history bit mismatch owner=" << o << " idx=" << i;
        }
        const auto su = Download(state_u[static_cast<std::size_t>(o)]);
        const auto sf = Download(state_f[static_cast<std::size_t>(o)]);
        ASSERT_EQ(sf.size(), su.size());
        for (std::size_t i = 0; i < su.size(); ++i) {
          EXPECT_EQ(std::bit_cast<std::uint32_t>(sf[i]), std::bit_cast<std::uint32_t>(su[i]))
              << "step=" << step << " state bit mismatch owner=" << o << " idx=" << i;
        }
      }
    }
  }

  // Verify 4B-aligned (non-16B-aligned) state tensor takes the scalar fallback cleanly.
  {
    const auto proj_v = Normal(7701, static_cast<std::size_t>(kProjTot), 1.0f);
    const auto cw_v = Normal(7702, static_cast<std::size_t>(4 * kConvCh), 0.3f);
    const auto cb_v = Normal(7703, static_cast<std::size_t>(kConvCh), 0.2f);
    const auto dt_bias_v = Normal(7704, static_cast<std::size_t>(kHeads), 0.5f);
    auto a_v = Normal(7705, static_cast<std::size_t>(kHeads), 0.5f);
    for (float& x : a_v) x = -std::fabs(x) - 0.1f;
    const auto d_v = Normal(7706, static_cast<std::size_t>(kHeads), 0.5f);
    const auto h_init = Normal(7707, static_cast<std::size_t>(3 * kConvCh), 0.4f);
    const auto s_init = Normal(7708, static_cast<std::size_t>(kStateElems), 0.2f);
    std::vector<float> s_padded(static_cast<std::size_t>(kStateElems + 1), 0.0f);
    std::copy(s_init.begin(), s_init.end(), s_padded.begin() + 1);

    ggml_tensor* t_proj = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kProjTot, 1), proj_v);
    const std::size_t el = sizeof(float);
    ggml_tensor* t_xbc =
        ggml_view_2d(c(), t_proj, kConvCh, 1, kProjTot * el, static_cast<std::size_t>(kInner) * el);
    ggml_tensor* t_dt_raw = ggml_view_2d(c(), t_proj, kHeads, 1, kProjTot * el,
                                         static_cast<std::size_t>(kInner + kConvCh) * el);
    ggml_tensor* t_cw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kConvCh), cw_v);
    ggml_tensor* t_cb = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kConvCh), cb_v);
    ggml_tensor* t_dt_bias = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), dt_bias_v);
    ggml_tensor* t_a = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), a_v);
    ggml_tensor* t_d = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), d_v);

    ggml_tensor* h_u = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kConvCh, 1), h_init);
    ggml_tensor* s_u = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kStateElems, 1), s_init);
    ggml_tensor* h_f = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kConvCh, 1), h_init);
    ggml_tensor* s_f_base =
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kStateElems + 1), s_padded);
    ggml_tensor* s_f =
        ggml_view_2d(c(), s_f_base, kStateElems, 1, static_cast<std::size_t>(kStateElems) * el, el);
    ASSERT_NE(reinterpret_cast<std::uintptr_t>(s_f->data) % 16, 0U);

    std::array<ggml_tensor*, 1> hu_arr{h_u};
    std::array<ggml_tensor*, 1> su_arr{s_u};
    std::array<ggml_tensor*, 1> hf_arr{h_f};
    std::array<ggml_tensor*, 1> sf_arr{s_f};
    ggml_tensor* conv_u = Place(kg::SsmOwnersConv(c(), t_xbc, t_cw, t_cb, hu_arr));
    ggml_tensor* scan_u = Place(kg::SsmOwnersScan(c(), conv_u, t_dt_raw, t_dt_bias, t_d, t_a,
                                                  su_arr, kHeads, kHeadDim, kStateSize, kGroups,
                                                  /*fused_dt=*/true));
    Launched(kg::RunSsmOwnersConv(launch(), conv_u), "unaligned ref conv");
    Launched(kg::RunSsmOwnersScan(launch(), scan_u), "unaligned ref scan");

    ggml_tensor* conv_f = Place(kg::SsmOwnersConv(c(), t_xbc, t_cw, t_cb, hf_arr));
    ggml_tensor* scan_f = Place(kg::SsmOwnersScan(c(), conv_f, t_dt_raw, t_dt_bias, t_d, t_a,
                                                  sf_arr, kHeads, kHeadDim, kStateSize, kGroups,
                                                  /*fused_dt=*/true));
    Launched(kg::RunSsmOwnersConvScan(launch(), conv_f, scan_f), "unaligned fused conv_scan");

    const auto got_u = Download(scan_u);
    const auto got_f = Download(scan_f);
    ASSERT_EQ(got_f.size(), got_u.size());
    for (std::size_t i = 0; i < got_u.size(); ++i) {
      EXPECT_EQ(std::bit_cast<std::uint32_t>(got_f[i]), std::bit_cast<std::uint32_t>(got_u[i]))
          << "unaligned dst bit mismatch at " << i;
    }
    const auto su = Download(s_u);
    const auto sf_full = Download(s_f_base);
    ASSERT_EQ(sf_full.size(), su.size() + 1);
    for (std::size_t i = 0; i < su.size(); ++i) {
      EXPECT_EQ(std::bit_cast<std::uint32_t>(sf_full[i + 1]), std::bit_cast<std::uint32_t>(su[i]))
          << "unaligned state bit mismatch at " << i;
    }
  }

  // Verify Nemotron-H packed-head regimes: (heads=64, groups=8, owners=4 ->
  // heads_per_cta=1, sv_tiles=1) and (heads=128, groups=8, owners=4 ->
  // heads_per_cta=2, sv_tiles=1) across 2 back-to-back steps.
  for (const std::int64_t heads : {std::int64_t{64}, std::int64_t{128}}) {
    constexpr int kOwners = 4;
    constexpr std::int64_t kDim = 64;
    constexpr std::int64_t kSk = 128;
    constexpr std::int64_t kGrps = 8;
    const std::int64_t inner = heads * kDim;
    const std::int64_t conv_ch = inner + (2 * kGrps * kSk);
    const std::int64_t state_elems = kSk * inner;
    const std::int64_t proj_tot = inner + conv_ch + heads;
    const std::size_t seed_base = heads == 64 ? 7800 : 7900;
    SCOPED_TRACE(std::format("packed heads={} groups={} owners={}", heads, kGrps, kOwners));

    const auto cw_v = Normal(seed_base + 1, static_cast<std::size_t>(4 * conv_ch), 0.3f);
    const auto cb_v = Normal(seed_base + 2, static_cast<std::size_t>(conv_ch), 0.2f);
    const auto dt_bias_v = Normal(seed_base + 3, static_cast<std::size_t>(heads), 0.5f);
    auto a_v = Normal(seed_base + 4, static_cast<std::size_t>(heads), 0.5f);
    for (float& x : a_v) x = -std::fabs(x) - 0.1f;
    const auto d_v = Normal(seed_base + 5, static_cast<std::size_t>(heads), 0.5f);

    ggml_tensor* t_cw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, conv_ch), cw_v);
    ggml_tensor* t_cb = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, conv_ch), cb_v);
    ggml_tensor* t_dt_bias = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, heads), dt_bias_v);
    ggml_tensor* t_a = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, heads), a_v);
    ggml_tensor* t_d = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, heads), d_v);

    std::vector<ggml_tensor*> hist_u(kOwners), state_u(kOwners), hist_f(kOwners), state_f(kOwners);
    for (int o = 0; o < kOwners; ++o) {
      const auto h_init = Normal(seed_base + 10 + static_cast<std::size_t>(o),
                                 static_cast<std::size_t>(3 * conv_ch), 0.4f);
      const auto s_init = Normal(seed_base + 20 + static_cast<std::size_t>(o),
                                 static_cast<std::size_t>(state_elems), 0.2f);
      hist_u[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * conv_ch, 1), h_init);
      state_u[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, state_elems, 1), s_init);
      hist_f[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * conv_ch, 1), h_init);
      state_f[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, state_elems, 1), s_init);
    }

    for (int step = 0; step < 2; ++step) {
      const auto proj_v = Normal(seed_base + 30 + static_cast<std::size_t>(step),
                                 static_cast<std::size_t>(proj_tot * kOwners), 1.0f);
      ggml_tensor* t_proj =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, proj_tot, kOwners), proj_v);
      const std::size_t el = sizeof(float);
      ggml_tensor* t_xbc =
          ggml_view_2d(c(), t_proj, conv_ch, kOwners, static_cast<std::size_t>(proj_tot) * el,
                       static_cast<std::size_t>(inner) * el);
      ggml_tensor* t_dt_raw =
          ggml_view_2d(c(), t_proj, heads, kOwners, static_cast<std::size_t>(proj_tot) * el,
                       static_cast<std::size_t>(inner + conv_ch) * el);

      ggml_tensor* conv_u = Place(kg::SsmOwnersConv(c(), t_xbc, t_cw, t_cb, hist_u));
      ggml_tensor* scan_u = Place(kg::SsmOwnersScan(c(), conv_u, t_dt_raw, t_dt_bias, t_d, t_a,
                                                    state_u, heads, kDim, kSk, kGrps,
                                                    /*fused_dt=*/true));
      Launched(kg::RunSsmOwnersConv(launch(), conv_u), "packed ref conv");
      Launched(kg::RunSsmOwnersScan(launch(), scan_u), "packed ref scan");

      ggml_tensor* conv_f = Place(kg::SsmOwnersConv(c(), t_xbc, t_cw, t_cb, hist_f));
      ggml_tensor* scan_f = Place(kg::SsmOwnersScan(c(), conv_f, t_dt_raw, t_dt_bias, t_d, t_a,
                                                    state_f, heads, kDim, kSk, kGrps,
                                                    /*fused_dt=*/true));
      Launched(kg::RunSsmOwnersConvScan(launch(), conv_f, scan_f), "packed fused conv_scan");

      const auto got_u = Download(scan_u);
      const auto got_f = Download(scan_f);
      ASSERT_EQ(got_f.size(), got_u.size());
      for (std::size_t i = 0; i < got_u.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(got_f[i]), std::bit_cast<std::uint32_t>(got_u[i]))
            << "step=" << step << " dst bit mismatch at " << i;
      }
      for (int o = 0; o < kOwners; ++o) {
        const auto hu = Download(hist_u[static_cast<std::size_t>(o)]);
        const auto hf = Download(hist_f[static_cast<std::size_t>(o)]);
        ASSERT_EQ(hf.size(), hu.size());
        for (std::size_t i = 0; i < hu.size(); ++i) {
          EXPECT_EQ(std::bit_cast<std::uint32_t>(hf[i]), std::bit_cast<std::uint32_t>(hu[i]))
              << "step=" << step << " history bit mismatch owner=" << o << " idx=" << i;
        }
        const auto su = Download(state_u[static_cast<std::size_t>(o)]);
        const auto sf = Download(state_f[static_cast<std::size_t>(o)]);
        ASSERT_EQ(sf.size(), su.size());
        for (std::size_t i = 0; i < su.size(); ++i) {
          EXPECT_EQ(std::bit_cast<std::uint32_t>(sf[i]), std::bit_cast<std::uint32_t>(su[i]))
              << "step=" << step << " state bit mismatch owner=" << o << " idx=" << i;
        }
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, SsmChunkFusedDtMatchesUnfused) {
  constexpr std::int64_t kHeads = 4;
  constexpr std::int64_t kHeadDim = 64;
  constexpr std::int64_t kStateSize = 128;
  constexpr std::int64_t kGroups = 2;
  constexpr std::int64_t kInner = kHeads * kHeadDim;
  constexpr std::int64_t kConvCh = kInner + (2 * kGroups * kStateSize);
  constexpr std::int64_t kProjTot = kInner + kConvCh + kHeads;

  struct Case {
    std::int64_t tokens;
    bool has_dt_clamp;
    float dt_min;
    float dt_max;
  };
  const float kInf = std::numeric_limits<float>::infinity();
  const std::array cases = {
      Case{64, true, 0.05f, 0.5f},
      Case{64, false, 0.0f, 0.0f},
      Case{128, true, -kInf, kInf},
  };

  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const Case tc = cases[ci];
    SCOPED_TRACE(std::format("case={} tokens={} clamp={}", ci, tc.tokens, tc.has_dt_clamp));

    std::vector<float> proj_v =
        Normal(2500 + ci, static_cast<std::size_t>(kProjTot * tc.tokens), 0.5f);
    for (std::int64_t t = 0; t < tc.tokens; ++t) {
      proj_v[static_cast<std::size_t>((t * kProjTot) + kInner + kConvCh + 0)] =
          (t % 2 == 0) ? 25.0f : -25.0f;
    }
    const auto hist_v = Normal(2510 + ci, static_cast<std::size_t>(3 * kConvCh), 0.3f);
    const auto cw_v = Normal(2520 + ci, static_cast<std::size_t>(4 * kConvCh), 0.3f);
    const auto cb_v = Normal(2530 + ci, static_cast<std::size_t>(kConvCh), 0.2f);
    const auto state_v =
        Normal(2540 + ci, static_cast<std::size_t>(kStateSize * kHeadDim * kHeads), 0.2f);
    const auto dt_bias_v = Normal(2550 + ci, static_cast<std::size_t>(kHeads), 0.5f);
    auto a_v = Normal(2560 + ci, static_cast<std::size_t>(kHeads), 0.5f);
    for (float& x : a_v) x = -std::fabs(x) - 0.1f;
    const auto d_v = Normal(2570 + ci, static_cast<std::size_t>(kHeads), 0.5f);

    ggml_tensor* t_proj =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kProjTot, tc.tokens), proj_v);
    const std::size_t el = sizeof(float);
    ggml_tensor* t_xbc = ggml_view_2d(c(), t_proj, kConvCh, tc.tokens, kProjTot * el,
                                      static_cast<std::size_t>(kInner) * el);
    ggml_tensor* t_dt_raw = ggml_view_2d(c(), t_proj, kHeads, tc.tokens, kProjTot * el,
                                         static_cast<std::size_t>(kInner + kConvCh) * el);
    ggml_tensor* t_hist = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kConvCh, 1), hist_v);
    ggml_tensor* t_cw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kConvCh), cw_v);
    ggml_tensor* t_cb = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kConvCh), cb_v);
    ggml_tensor* t_state =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kStateSize, kHeadDim, kHeads), state_v);
    ggml_tensor* t_dt_bias = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), dt_bias_v);
    ggml_tensor* t_a = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), a_v);
    ggml_tensor* t_d = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), d_v);

    // Unfused GPU dt gate (Add -> Softplus -> Clamp? -> Mul).
    ggml_tensor* t_add = Place(ggml_add(c(), t_dt_raw, t_dt_bias));
    Launched(kg::Add(launch(), t_add), "chunk dt add");
    ggml_tensor* t_dt_pre = Place(ggml_softplus(c(), t_add));
    Launched(kg::Unary(launch(), t_dt_pre), "chunk dt softplus");
    if (tc.has_dt_clamp) {
      t_dt_pre = Place(ggml_clamp(c(), t_dt_pre, tc.dt_min, tc.dt_max));
      Launched(kg::Clamp(launch(), t_dt_pre), "chunk dt clamp");
    }
    ggml_tensor* t_dt_u = ggml_reshape_3d(c(), t_dt_pre, 1, kHeads, tc.tokens);
    ggml_tensor* t_a_r = ggml_reshape_3d(c(), t_a, 1, kHeads, 1);
    ggml_tensor* t_gate_u = Place(ggml_mul(c(), t_dt_u, t_a_r));
    Launched(kg::Mul(launch(), t_gate_u), "chunk dt mul a");

    ggml_tensor* out_u =
        Place(kg::SsmChunk(c(), t_xbc, t_hist, t_cw, t_gate_u, t_dt_u, t_state, t_d, t_cb, nullptr,
                           kHeads, kHeadDim, kStateSize, kGroups, /*fused_dt=*/false));
    ggml_tensor* out_f = Place(kg::SsmChunk(
        c(), t_xbc, t_hist, t_cw, t_dt_raw, t_dt_bias, t_state, t_d, t_cb, t_a, kHeads, kHeadDim,
        kStateSize, kGroups, /*fused_dt=*/true, tc.has_dt_clamp, tc.dt_min, tc.dt_max));
    Launched(kg::RunSsmChunk(launch(), out_u), "ssm_chunk unfused");
    Launched(kg::RunSsmChunk(launch(), out_f), "ssm_chunk fused");

    const auto got_u = Download(out_u);
    const auto got_f = Download(out_f);
    ASSERT_EQ(got_f.size(), got_u.size());
    for (std::size_t i = 0; i < got_u.size(); ++i) {
      EXPECT_EQ(got_f[i], got_u[i]) << "ssm_chunk bit mismatch at " << i;
    }
  }
}

TEST_F(GgmlExtOpsTest, SsmQ16_0StateMatchesF32AcrossChunkOwnersAndConvScan) {
  constexpr std::int64_t kHeads = 8;
  constexpr std::int64_t kHeadDim = 64;
  constexpr std::int64_t kStateSize = 128;
  constexpr std::int64_t kGroups = 2;
  constexpr std::int64_t kInner = kHeads * kHeadDim;
  constexpr std::int64_t kConvCh = kInner + (2 * kGroups * kStateSize);
  constexpr std::int64_t kProjTot = kInner + kConvCh + kHeads;
  constexpr std::size_t kStateElems = static_cast<std::size_t>(kStateSize * kInner);
  constexpr std::size_t kStateRows = static_cast<std::size_t>(kInner);

  auto encode_q16_0 = [](const std::vector<float>& src) {
    const std::size_t n_blocks = src.size() / 128U;
    std::vector<std::int16_t> out(n_blocks * static_cast<std::size_t>(kg::kQ16_0BlockI16), 0);
    for (std::size_t b = 0; b < n_blocks; ++b) {
      float amax = 0.0f;
      for (std::size_t i = 0; i < 128U; ++i) {
        amax = std::max(amax, std::fabs(src[(b * 128U) + i]));
      }
      const bool valid = amax > 1e-30f && std::isfinite(amax);
      const float sc = valid ? (amax * (1.0f / 32767.0f)) : 0.0f;
      const float inv = valid ? (32767.0f / amax) : 0.0f;
      std::int16_t* dst = &out[b * static_cast<std::size_t>(kg::kQ16_0BlockI16)];
      std::memcpy(dst, &sc, sizeof(float));
      for (std::size_t i = 0; i < 128U; ++i) {
        const float q =
            valid ? std::nearbyint(std::clamp(src[(b * 128U) + i] * inv, -32767.0f, 32767.0f))
                  : 0.0f;
        dst[2 + i] = static_cast<std::int16_t>(q);
      }
    }
    return out;
  };
  auto decode_q16_0 = [](const std::vector<std::int16_t>& src) {
    const std::size_t n_blocks = src.size() / static_cast<std::size_t>(kg::kQ16_0BlockI16);
    std::vector<float> out(n_blocks * 128U, 0.0f);
    for (std::size_t b = 0; b < n_blocks; ++b) {
      const std::int16_t* blk = &src[b * static_cast<std::size_t>(kg::kQ16_0BlockI16)];
      float sc = 0.0f;
      std::memcpy(&sc, blk, sizeof(float));
      for (std::size_t i = 0; i < 128U; ++i) {
        out[(b * 128U) + i] = static_cast<float>(blk[2 + i]) * sc;
      }
    }
    return out;
  };
  auto nmse_of = [](const std::vector<float>& ref, const std::vector<float>& got) {
    double err2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
      err2 += d * d;
      ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return ref2 > 0.0 ? (err2 / ref2) : err2;
  };

  // 1. SsmChunk prefill with Q16_0 initial state (including odd rows at 260 B stride) vs F32.
  {
    constexpr std::int64_t kTokens = 64;
    const auto proj_v = Normal(7101, static_cast<std::size_t>(kProjTot * kTokens), 0.35f);
    const auto hist_v = Normal(7102, static_cast<std::size_t>(3 * kConvCh), 0.35f);
    const auto cw_v = Normal(7103, static_cast<std::size_t>(4 * kConvCh), 0.35f);
    const auto cb_v = Normal(7104, static_cast<std::size_t>(kConvCh), 0.2f);
    const auto state_v = Normal(7105, kStateElems, 0.5f);
    const auto state_q16 = encode_q16_0(state_v);
    const auto dt_bias_v = Normal(7106, static_cast<std::size_t>(kHeads), 0.5f);
    std::vector<float> a_v(static_cast<std::size_t>(kHeads));
    for (std::size_t h = 0; h < a_v.size(); ++h) a_v[h] = -0.15f - (0.04f * static_cast<float>(h));
    const auto d_v = Normal(7107, static_cast<std::size_t>(kHeads), 0.5f);

    ggml_tensor* t_proj =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kProjTot, kTokens), proj_v);
    const std::size_t el = sizeof(float);
    ggml_tensor* t_xbc = ggml_view_2d(c(), t_proj, kConvCh, kTokens, kProjTot * el,
                                      static_cast<std::size_t>(kInner) * el);
    ggml_tensor* t_dt_raw = ggml_view_2d(c(), t_proj, kHeads, kTokens, kProjTot * el,
                                         static_cast<std::size_t>(kInner + kConvCh) * el);
    ggml_tensor* t_hist = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kConvCh, 1), hist_v);
    ggml_tensor* t_cw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kConvCh), cw_v);
    ggml_tensor* t_cb = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kConvCh), cb_v);
    ggml_tensor* t_state_f32 =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kStateSize, kHeadDim, kHeads), state_v);
    ggml_tensor* t_state_q16 =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_I16, kg::kQ16_0BlockI16, kHeadDim, kHeads),
              state_q16);
    ggml_tensor* t_dt_bias = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), dt_bias_v);
    ggml_tensor* t_a = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), a_v);
    ggml_tensor* t_d = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), d_v);

    ggml_tensor* out_f32 = Place(kg::SsmChunk(
        c(), t_xbc, t_hist, t_cw, t_dt_raw, t_dt_bias, t_state_f32, t_d, t_cb, t_a, kHeads,
        kHeadDim, kStateSize, kGroups, /*fused_dt=*/true));
    ggml_tensor* out_q16 = Place(kg::SsmChunk(
        c(), t_xbc, t_hist, t_cw, t_dt_raw, t_dt_bias, t_state_q16, t_d, t_cb, t_a, kHeads,
        kHeadDim, kStateSize, kGroups, /*fused_dt=*/true));
    Launched(kg::RunSsmChunk(launch(), out_f32), "ssm_chunk f32");
    Launched(kg::RunSsmChunk(launch(), out_q16), "ssm_chunk q16_0");

    const auto got_f32 = Download(out_f32);
    const auto got_q16 = Download(out_q16);
    ASSERT_EQ(got_q16.size(), got_f32.size());
    EXPECT_LT(nmse_of(got_f32, got_q16), 1e-8);
  }

  // 2. SsmOwnersScan & SsmOwnersConvScan with Q16_0 state across C1 and C4 owners:
  //    - SsmOwnersConvScan(Q16_0) matches unfused SsmOwnersConv + SsmOwnersScan(Q16_0) bit-exact
  //    - Both match F32 reference to NMSE < 1e-8 on output and updated state (all even & odd rows).
  for (const std::size_t owners : {std::size_t{1}, std::size_t{4}}) {
    const auto proj_v = Normal(7200U + owners, static_cast<std::size_t>(kProjTot) * owners, 0.35f);
    const auto cw_v = Normal(7210U + owners, static_cast<std::size_t>(4 * kConvCh), 0.35f);
    const auto cb_v = Normal(7220U + owners, static_cast<std::size_t>(kConvCh), 0.2f);
    const auto dt_bias_v = Normal(7230U + owners, static_cast<std::size_t>(kHeads), 0.5f);
    std::vector<float> a_v(static_cast<std::size_t>(kHeads));
    for (std::size_t h = 0; h < a_v.size(); ++h) a_v[h] = -0.15f - (0.04f * static_cast<float>(h));
    const auto d_v = Normal(7240U + owners, static_cast<std::size_t>(kHeads), 0.5f);

    const auto owners_i64 = static_cast<std::int64_t>(owners);
    ggml_tensor* t_proj =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kProjTot, owners_i64), proj_v);
    const std::size_t el = sizeof(float);
    ggml_tensor* t_xbc = ggml_view_2d(c(), t_proj, kConvCh, owners_i64, kProjTot * el,
                                      static_cast<std::size_t>(kInner) * el);
    ggml_tensor* t_dt_raw = ggml_view_2d(c(), t_proj, kHeads, owners_i64, kProjTot * el,
                                         static_cast<std::size_t>(kInner + kConvCh) * el);
    ggml_tensor* t_cw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kConvCh), cw_v);
    ggml_tensor* t_cb = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kConvCh), cb_v);
    ggml_tensor* t_dt_bias = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), dt_bias_v);
    ggml_tensor* t_a = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), a_v);
    ggml_tensor* t_d = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), d_v);

    std::vector<ggml_tensor*> hist_f32(owners);
    std::vector<ggml_tensor*> hist_u(owners);
    std::vector<ggml_tensor*> hist_f(owners);
    std::vector<ggml_tensor*> state_f32(owners);
    std::vector<ggml_tensor*> state_u(owners);
    std::vector<ggml_tensor*> state_f(owners);
    for (std::size_t o = 0; o < owners; ++o) {
      const auto hv =
          Normal(7300U + (o * 10U) + owners, static_cast<std::size_t>(3 * kConvCh), 0.3f);
      const auto sv = Normal(7400U + (o * 10U) + owners, kStateElems, 0.5f);
      const auto sq = encode_q16_0(sv);
      hist_f32[o] = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kConvCh, 1), hv);
      hist_u[o] = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kConvCh, 1), hv);
      hist_f[o] = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kConvCh, 1), hv);
      state_f32[o] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kStateElems), 1),
                sv);
      state_u[o] = Place(
          ggml_new_tensor_2d(c(), GGML_TYPE_I16,
                             static_cast<std::int64_t>(kStateRows) * kg::kQ16_0BlockI16, 1),
          sq);
      state_f[o] = Place(
          ggml_new_tensor_2d(c(), GGML_TYPE_I16,
                             static_cast<std::int64_t>(kStateRows) * kg::kQ16_0BlockI16, 1),
          sq);
    }

    ggml_tensor* conv_f32 = Place(kg::SsmOwnersConv(c(), t_xbc, t_cw, t_cb, hist_f32));
    ggml_tensor* scan_f32 = Place(kg::SsmOwnersScan(
        c(), conv_f32, t_dt_raw, t_dt_bias, t_d, t_a, state_f32, kHeads, kHeadDim, kStateSize,
        kGroups, /*fused_dt=*/true));
    Launched(kg::RunSsmOwnersConvScan(launch(), conv_f32, scan_f32), "conv_scan f32");

    ggml_tensor* conv_u = Place(kg::SsmOwnersConv(c(), t_xbc, t_cw, t_cb, hist_u));
    ggml_tensor* scan_u = Place(kg::SsmOwnersScan(
        c(), conv_u, t_dt_raw, t_dt_bias, t_d, t_a, state_u, kHeads, kHeadDim, kStateSize, kGroups,
        /*fused_dt=*/true));
    Launched(kg::RunSsmOwnersConv(launch(), conv_u), "conv q16_0 unfused");
    Launched(kg::RunSsmOwnersScan(launch(), scan_u), "scan q16_0 unfused");

    ggml_tensor* conv_f = Place(kg::SsmOwnersConv(c(), t_xbc, t_cw, t_cb, hist_f));
    ggml_tensor* scan_f = Place(kg::SsmOwnersScan(
        c(), conv_f, t_dt_raw, t_dt_bias, t_d, t_a, state_f, kHeads, kHeadDim, kStateSize, kGroups,
        /*fused_dt=*/true));
    ASSERT_TRUE(kg::SsmOwnersConvScanPairs(conv_f, scan_f));
    Launched(kg::RunSsmOwnersConvScan(launch(), conv_f, scan_f), "conv_scan q16_0 fused");

    const auto out_f32 = Download(scan_f32);
    const auto out_u = Download(scan_u);
    const auto out_f = Download(scan_f);
    ASSERT_EQ(out_f.size(), out_u.size());
    for (std::size_t i = 0; i < out_u.size(); ++i) {
      EXPECT_EQ(out_f[i], out_u[i]) << "q16_0 conv_scan vs unfused mismatch at " << i;
    }
    EXPECT_LT(nmse_of(out_f32, out_f), 1e-8) << "owners=" << owners;

    for (std::size_t o = 0; o < owners; ++o) {
      const auto sf32 = Download(state_f32[o]);
      std::vector<std::int16_t> su_raw(kStateRows * static_cast<std::size_t>(kg::kQ16_0BlockI16));
      std::vector<std::int16_t> sf_raw(kStateRows * static_cast<std::size_t>(kg::kQ16_0BlockI16));
      ASSERT_EQ(cudaMemcpy(su_raw.data(), state_u[o]->data, su_raw.size() * sizeof(std::int16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(sf_raw.data(), state_f[o]->data, sf_raw.size() * sizeof(std::int16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(sf_raw, su_raw) << "q16_0 state bytes mismatch for owner " << o;
      const auto sf_dec = decode_q16_0(sf_raw);
      EXPECT_LT(nmse_of(sf32, sf_dec), 1e-8) << "q16_0 state NMSE for owner " << o;
    }
  }
}

TEST_F(GgmlExtOpsTest, BlockMixMultiCtaSmemAndTanhGateMixPdlMatchReference) {
  constexpr float kEps = 1e-6f;
  auto block_mix_ref = [](const std::vector<float>& entries, const std::vector<float>& partial,
                          const std::vector<float>& queries, std::size_t w, std::size_t n_entries,
                          std::size_t q, std::size_t rows) {
    const std::size_t total_n = n_entries + (partial.empty() ? 0U : 1U);
    std::vector<double> out(w * q * rows, 0.0);
    const double inv_w = 1.0 / static_cast<double>(w);
    const double inv_sqrt_w = 1.0 / std::sqrt(static_cast<double>(w));
    for (std::size_t r = 0; r < rows; ++r) {
      std::vector<double> inv_rms(total_n, 0.0);
      std::vector<std::vector<double>> dots(q, std::vector<double>(total_n));
      auto entry_at = [&](std::size_t i, std::size_t c) -> double {
        if (i < n_entries) {
          return static_cast<double>(entries[((r * n_entries) + i) * w + c]);
        }
        return static_cast<double>(partial[(r * w) + c]);
      };
      for (std::size_t i = 0; i < total_n; ++i) {
        double ss = 0.0;
        for (std::size_t c = 0; c < w; ++c) {
          const double x = entry_at(i, c);
          ss += x * x;
          for (std::size_t k = 0; k < q; ++k) {
            dots[k][i] += x * static_cast<double>(queries[(k * w) + c]);
          }
        }
        inv_rms[i] = 1.0 / std::sqrt((ss * inv_w) + kEps);
      }
      std::vector<std::vector<double>> w_eff(q, std::vector<double>(total_n));
      for (std::size_t k = 0; k < q; ++k) {
        double m = -1e300;
        std::vector<double> sc(total_n);
        for (std::size_t i = 0; i < total_n; ++i) {
          sc[i] = dots[k][i] * inv_rms[i] * inv_sqrt_w;
          m = std::max(m, sc[i]);
        }
        double sum = 0.0;
        for (std::size_t i = 0; i < total_n; ++i) sum += std::exp(sc[i] - m);
        for (std::size_t i = 0; i < total_n; ++i) {
          w_eff[k][i] = (std::exp(sc[i] - m) / sum) * inv_rms[i];
        }
      }
      for (std::size_t k = 0; k < q; ++k) {
        for (std::size_t c = 0; c < w; ++c) {
          double acc = 0.0;
          for (std::size_t i = 0; i < total_n; ++i) {
            acc += w_eff[k][i] * entry_at(i, c);
          }
          out[(((r * q) + k) * w) + c] = acc;
        }
      }
    }
    return out;
  };

  // Inkling width w=2304, n_entries=5 + partial (total_n=6): exercises the
  // 4-CTA cluster path on sm_90+ (rows <= 4) and opt-in SMEM on sm_86+, plus
  // rows=6 (non-cluster) for bit-exact row-invariance.
  constexpr std::size_t kW = 2304;
  constexpr std::size_t kN = 5;
  constexpr std::size_t kMaxRows = 6;
  const std::vector<float> e_all = Normal(17001, kW * kN * kMaxRows, 0.8f);
  const std::vector<float> p_all = Normal(17002, kW * kMaxRows, 0.8f);
  for (const std::size_t q : {std::size_t{1}, std::size_t{3}}) {
    const std::vector<float> qv = Normal(17010U + q, kW * q, 0.5f);
    std::vector<float> row0_ref_bits;
    for (const std::size_t rows :
         {std::size_t{6}, std::size_t{4}, std::size_t{2}, std::size_t{1}}) {
      const std::vector<float> e_sub(e_all.begin(),
                                     e_all.begin() + static_cast<std::ptrdiff_t>(kW * kN * rows));
      const std::vector<float> p_sub(p_all.begin(),
                                     p_all.begin() + static_cast<std::ptrdiff_t>(kW * rows));
      ggml_tensor* te =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kW),
                                   static_cast<std::int64_t>(kN), static_cast<std::int64_t>(rows)),
                e_sub);
      ggml_tensor* tq = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kW),
                                                 static_cast<std::int64_t>(q)),
                              qv);
      ggml_tensor* tp = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kW),
                                                 static_cast<std::int64_t>(rows)),
                              p_sub);
      ggml_tensor* out = Place(kg::BlockMix(c(), te, tq, kEps, tp));
      ASSERT_TRUE(kg::CheckBlockMix(out));
      Launched(kg::RunBlockMix(launch(), out), "block_mix");
      const auto got = Download(out);
      const auto want = block_mix_ref(e_sub, p_sub, qv, kW, kN, q, rows);
      ExpectNmse(got, want, 1e-10, "block_mix w=2304");
      const std::size_t row0_elems = kW * q;
      if (row0_ref_bits.empty()) {
        row0_ref_bits.assign(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(row0_elems));
      } else {
        for (std::size_t i = 0; i < row0_elems; ++i) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(got[i]),
                    std::bit_cast<std::uint32_t>(row0_ref_bits[i]))
              << "block_mix row-invariance mismatch q=" << q << " rows=" << rows << " i=" << i;
        }
      }
    }
  }

  // TanhGateMix PDL: both vec4 (n=4608) and scalar tail (n=37).
  for (const std::int64_t n : {std::int64_t{4608}, std::int64_t{37}}) {
    const auto sz_n = static_cast<std::size_t>(n);
    const std::vector<float> xv = Normal(17100U + sz_n, sz_n, 1.0f);
    const std::vector<float> mv = Normal(17200U + sz_n, sz_n, 1.0f);
    const std::vector<float> fv = Normal(17300U + sz_n, sz_n, 1.0f);
    const std::vector<float> gv = Normal(17400U + sz_n, sz_n, 1.0f);
    ggml_tensor* tx = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, n), xv);
    ggml_tensor* tm = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, n), mv);
    ggml_tensor* tf = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, n), fv);
    ggml_tensor* tg = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, n), gv);
    ggml_tensor* out = Place(kg::TanhGateMix(c(), tx, tm, tf, tg));
    ASSERT_TRUE(kg::CheckTanhGateMix(out));
    Launched(kg::RunTanhGateMix(launch(), out), "tanh_gate_mix");
    const auto got = Download(out);
    std::vector<double> want(sz_n);
    for (std::size_t i = 0; i < sz_n; ++i) {
      want[i] = (static_cast<double>(xv[i]) -
                 std::tanh(static_cast<double>(fv[i])) * static_cast<double>(xv[i])) +
                std::tanh(static_cast<double>(gv[i])) * static_cast<double>(mv[i]);
    }
    ExpectNmse(got, want, 1e-11, "tanh_gate_mix");
  }
}

TEST_F(GgmlExtOpsTest, OwnerCommonGrouped2OneRowFourOwnersMatchesReference) {
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  if (arch < 80) GTEST_SKIP() << "owner common requires sm_80+";
  constexpr int kD = 256;
  constexpr int kRows = 1;
  constexpr int kHeads = 8;
  constexpr int kKvHeads = 4;  // GQA = 2
  constexpr int kOwners = 4;
  constexpr int kCells = 512;
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));

  ASSERT_TRUE(kg::OwnerCommonGrouped2Decode(kD, kD, kRows, kHeads, kKvHeads, 0.0F));
  ASSERT_EQ(kg::OwnerCommonGrouped2Columns(kRows), 4);

  auto host_ref = [](const std::vector<float>& q, const std::vector<ggml_fp16_t>& k,
                     const std::vector<ggml_fp16_t>& v, const std::vector<ggml_fp16_t>& mask,
                     const std::vector<float>* sinks, int d, int heads, int kv_heads, int cells,
                     float s_scale) {
    const int gqa = heads / kv_heads;
    std::vector<float> out(static_cast<std::size_t>(d * heads), 0.0F);
    for (int h = 0; h < heads; ++h) {
      const int kvh = h / gqa;
      double m = -std::numeric_limits<double>::infinity();
      std::vector<double> scores(static_cast<std::size_t>(cells),
                                 -std::numeric_limits<double>::infinity());
      for (int ci = 0; ci < cells; ++ci) {
        const float mv = ggml_fp16_to_fp32(mask[static_cast<std::size_t>(ci)]);
        if (std::isinf(mv) && mv < 0.0F) continue;
        double dot = 0.0;
        for (int i = 0; i < d; ++i) {
          const double qv =
              static_cast<double>(q[(static_cast<std::size_t>(h) * static_cast<std::size_t>(d)) +
                                    static_cast<std::size_t>(i)]);
          const double kv = static_cast<double>(ggml_fp16_to_fp32(
              k[(((static_cast<std::size_t>(ci) * static_cast<std::size_t>(kv_heads)) +
                  static_cast<std::size_t>(kvh)) *
                 static_cast<std::size_t>(d)) +
                static_cast<std::size_t>(i)]));
          dot += qv * kv;
        }
        const double s = (dot * static_cast<double>(s_scale)) + static_cast<double>(mv);
        scores[static_cast<std::size_t>(ci)] = s;
        if (s > m) m = s;
      }
      if (sinks != nullptr) {
        m = std::max(m, static_cast<double>((*sinks)[static_cast<std::size_t>(h)]));
      }
      double l = (sinks != nullptr && std::isfinite(m))
                     ? std::exp(static_cast<double>((*sinks)[static_cast<std::size_t>(h)]) - m)
                     : 0.0;
      std::vector<double> acc(static_cast<std::size_t>(d), 0.0);
      if (std::isfinite(m)) {
        for (int ci = 0; ci < cells; ++ci) {
          if (!std::isfinite(scores[static_cast<std::size_t>(ci)])) continue;
          const double p = std::exp(scores[static_cast<std::size_t>(ci)] - m);
          l += p;
          for (int i = 0; i < d; ++i) {
            acc[static_cast<std::size_t>(i)] +=
                p * static_cast<double>(ggml_fp16_to_fp32(
                        v[(((static_cast<std::size_t>(ci) * static_cast<std::size_t>(kv_heads)) +
                            static_cast<std::size_t>(kvh)) *
                           static_cast<std::size_t>(d)) +
                          static_cast<std::size_t>(i)]));
          }
        }
      }
      const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
      for (int i = 0; i < d; ++i) {
        out[(static_cast<std::size_t>(h) * static_cast<std::size_t>(d)) +
            static_cast<std::size_t>(i)] =
            static_cast<float>(acc[static_cast<std::size_t>(i)] * inv_l);
      }
    }
    return out;
  };

  constexpr std::size_t kOwnerElems =
      static_cast<std::size_t>(kD) * static_cast<std::size_t>(kHeads);
  const auto q_vals = Normal(17501U, kOwnerElems * static_cast<std::size_t>(kOwners), 0.35F);
  auto* q_c4 = ggml_new_tensor_4d(c(), GGML_TYPE_F32, kD, kRows, kHeads, kOwners);
  q_c4->nb[0] = sizeof(float);
  q_c4->nb[1] = static_cast<std::size_t>(kD * kHeads) * sizeof(float);
  q_c4->nb[2] = static_cast<std::size_t>(kD) * sizeof(float);
  q_c4->nb[3] = kOwnerElems * sizeof(float);
  const auto q_c4_addr = Allocate(q_vals.size() * sizeof(float));
  ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(q_c4_addr), q_vals.data(),
                       q_vals.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  TensorArena::Bind(q_c4, q_c4_addr);

  std::vector<std::vector<ggml_fp16_t>> k_owners(kOwners);
  std::vector<std::vector<ggml_fp16_t>> v_owners(kOwners);
  std::vector<ggml_tensor*> k_tensors(kOwners);
  std::vector<ggml_tensor*> v_tensors(kOwners);
  std::vector<float> mask_all(static_cast<std::size_t>(kCells * 32 * kOwners),
                              -std::numeric_limits<float>::infinity());
  constexpr std::array<int, 4> kVisLens = {137, 271, 389, 503};
  for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
    k_owners[o] =
        Halves(Normal(17520U + (o * 31U), static_cast<std::size_t>(kD * kKvHeads * kCells), 0.25F));
    v_owners[o] =
        Halves(Normal(17560U + (o * 37U), static_cast<std::size_t>(kD * kKvHeads * kCells), 0.25F));
    auto bind_kv = [&](const std::vector<ggml_fp16_t>& buf) {
      auto* t = ggml_new_tensor_4d(c(), GGML_TYPE_F16, kD, kCells, kKvHeads, 1);
      t->nb[0] = sizeof(ggml_fp16_t);
      t->nb[1] = static_cast<std::size_t>(kD * kKvHeads) * sizeof(ggml_fp16_t);
      t->nb[2] = static_cast<std::size_t>(kD) * sizeof(ggml_fp16_t);
      t->nb[3] = static_cast<std::size_t>(kD * kKvHeads * kCells) * sizeof(ggml_fp16_t);
      const auto addr = Allocate(buf.size() * sizeof(ggml_fp16_t));
      EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(addr), buf.data(),
                           buf.size() * sizeof(ggml_fp16_t), cudaMemcpyHostToDevice),
                cudaSuccess);
      TensorArena::Bind(t, addr);
      return t;
    };
    k_tensors[o] = bind_kv(k_owners[o]);
    v_tensors[o] = bind_kv(v_owners[o]);
    for (int ci = 0; ci < kVisLens[o]; ++ci) {
      mask_all[(o * 32U * static_cast<std::size_t>(kCells)) + static_cast<std::size_t>(ci)] = 0.0F;
    }
  }
  const auto mask_f16 = Halves(mask_all);
  auto* m_c4 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, kCells, 32, 1, kOwners), mask_f16);
  const std::vector<float> sink_vals = Normal(17600U, static_cast<std::size_t>(kHeads), 0.5F);
  auto* sinks_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kHeads), sink_vals);

  // Test both without sinks (Split-K Group=2) and with sinks (MMA Group=2, Columns=4
  // via OwnerCommonGrouped2Decode at rows=1).
  for (const bool with_sinks : {false, true}) {
    SCOPED_TRACE(with_sinks ? "with_sinks (MMA Group=2 Columns=4)" : "no_sinks (SplitK Group=2)");
    auto* out_c4 = Place(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kD, kHeads, kRows, kOwners));
    kg::FlashAttnOwners in_c4{};
    in_c4.q = q_c4;
    in_c4.mask = m_c4;
    in_c4.sinks = with_sinks ? sinks_t : nullptr;
    in_c4.output = out_c4;
    in_c4.logical_cohort = kOwners;
    in_c4.owner_count = kOwners;
    in_c4.scale = scale;
    for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
      in_c4.k[o] = k_tensors[o];
      in_c4.v[o] = v_tensors[o];
    }
    auto plan_c4 = kg::PlanFlashAttnOwnersCommon(launch(), in_c4);
    ASSERT_TRUE(plan_c4) << plan_c4.error().detail;
    EXPECT_EQ(plan_c4->group, 2);
    EXPECT_EQ(plan_c4->columns, with_sinks ? 4 : 1);
    EXPECT_EQ(plan_c4->query_tiles, 1);
    Launched(kg::FlashAttnOwnerRootsCommon(launch(), in_c4), "grouped2 1-row c4");
    const auto got_c4 = Download(out_c4);

    for (std::size_t o = 0; o < static_cast<std::size_t>(kOwners); ++o) {
      std::vector<float> qo(q_vals.begin() + static_cast<std::ptrdiff_t>(o * kOwnerElems),
                            q_vals.begin() + static_cast<std::ptrdiff_t>((o + 1U) * kOwnerElems));
      std::vector<ggml_fp16_t> mo(
          mask_f16.begin() +
              static_cast<std::ptrdiff_t>(o * 32U * static_cast<std::size_t>(kCells)),
          mask_f16.begin() +
              static_cast<std::ptrdiff_t>((o * 32U + 1U) * static_cast<std::size_t>(kCells)));
      const auto want =
          host_ref(qo, k_owners[o], v_owners[o], mo, with_sinks ? &sink_vals : nullptr, kD, kHeads,
                   kKvHeads, kCells, scale);
      float max_diff = 0.0F;
      for (std::size_t i = 0; i < want.size(); ++i) {
        const float g = got_c4[(o * kOwnerElems) + i];
        ASSERT_TRUE(std::isfinite(g));
        max_diff = std::max(max_diff, std::fabs(g - want[i]));
      }
      EXPECT_LE(max_diff, 1e-3F) << "owner=" << o << " with_sinks=" << with_sinks;
    }
  }
}

TEST_F(GgmlExtOpsTest, VecQVariant13WideRowsBitExactAcrossTokens) {
  constexpr int kK = 256;
  constexpr int kRows = 65536;  // >= 65536 and > 4 MiB in Q8_0 (~17.8 MiB) -> kColdWeights=true
  constexpr int kMaxTokens = 8;
  const Quantized weights = Quantize(GGML_TYPE_Q8_0, kK, kRows, 17701U);
  const std::vector<float> x = Normal(17702U, static_cast<std::size_t>(kK * kMaxTokens), 0.5F);

  ggml_tensor* w = Place(ggml_new_tensor_2d(c(), GGML_TYPE_Q8_0, kK, kRows), weights.bytes);
  ggml_tensor* x_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kMaxTokens), x);
  ggml_tensor* q8 = Place(kg::QuantizeQ8(c(), x_t));
  Launched(kg::RunQuantizeQ8(launch(), q8), "quantize q8 for vecq variant 13");

  const int q8_blocks_per_tok = kK / 32;  // QK8_1 == 32
  const int w_blocks_per_row = kK / 32;   // QK8_0 == 32

  // Compute per-token 1-token reference with variant 10 (block r4 w4 p1 + evict_first).
  std::vector<float> ref_all(static_cast<std::size_t>(kRows * kMaxTokens));
  ggml_tensor* dst1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kRows, 1));
  for (int t = 0; t < kMaxTokens; ++t) {
    kg::VecQDesc d1{};
    d1.w = w->data;
    d1.y = static_cast<const std::uint8_t*>(q8->data) +
           static_cast<std::size_t>(t) * ggml_row_size(GGML_TYPE_Q8_1, kK);
    d1.dst = static_cast<float*>(dst1->data);
    d1.ncols_x = kK;
    d1.nrows = kRows;
    d1.stride_row = w_blocks_per_row;
    d1.y_token = q8_blocks_per_tok;
    d1.used = 1;
    d1.tokens = 1;
    d1.dst_token = kRows;
    ASSERT_TRUE(kg::LaunchVecQ(GGML_TYPE_Q8_0, d1, /*variant=*/10, nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto tok_out = Download(dst1);
    std::copy(tok_out.begin(), tok_out.end(),
              ref_all.begin() + static_cast<std::ptrdiff_t>(t * kRows));
  }

  // Verify variant 13 (block r4 w4 p4 + evict_first) is bit-exact with variant 10
  // across tokens = 1..8, plus variant 7 (R=2, P=4) and variant 17 (R=1, P=16).
  ggml_tensor* dst_n = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kRows, kMaxTokens));
  for (int tokens = 1; tokens <= kMaxTokens; ++tokens) {
    kg::VecQDesc dn{};
    dn.w = w->data;
    dn.y = q8->data;
    dn.dst = static_cast<float*>(dst_n->data);
    dn.ncols_x = kK;
    dn.nrows = kRows;
    dn.stride_row = w_blocks_per_row;
    dn.y_token = q8_blocks_per_tok;
    dn.used = 1;
    dn.tokens = tokens;
    dn.dst_token = kRows;
    ASSERT_TRUE(kg::LaunchVecQ(GGML_TYPE_Q8_0, dn, /*variant=*/13, nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = Download(dst_n);
    const std::size_t elems = static_cast<std::size_t>(kRows) * static_cast<std::size_t>(tokens);
    EXPECT_EQ(std::memcmp(got.data(), ref_all.data(), elems * sizeof(float)), 0)
        << "variant 13 vs variant 10 bit-exact mismatch at tokens=" << tokens;
  }
  for (const int variant : {7, 17}) {
    kg::VecQDesc dn{};
    dn.w = w->data;
    dn.y = q8->data;
    dn.dst = static_cast<float*>(dst_n->data);
    dn.ncols_x = kK;
    dn.nrows = kRows;
    dn.stride_row = w_blocks_per_row;
    dn.y_token = q8_blocks_per_tok;
    dn.used = 1;
    dn.tokens = kMaxTokens;
    dn.dst_token = kRows;
    ASSERT_TRUE(kg::LaunchVecQ(GGML_TYPE_Q8_0, dn, variant, nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = Download(dst_n);
    EXPECT_EQ(std::memcmp(got.data(), ref_all.data(), ref_all.size() * sizeof(float)), 0)
        << "variant " << variant << " vs variant 10 bit-exact mismatch at tokens=" << kMaxTokens;
  }
}

TEST_F(GgmlExtOpsTest, Track2CCBf16VecDualGateProjTanhMixAndShortConvAddBitExact) {
  const auto arch = static_cast<std::uint32_t>(ComputeCapability() / 10);
  if (arch < 80) GTEST_SKIP() << "Track 2CC BF16/PDL kernels require sm_80+";

  // 1. Float16Vec256PdlKernel: kBlockSize=128 (k<=3072) & 256 (k>3072), kOutRows=4 (n>=512) & 2.
  struct VecShape {
    std::int64_t k;
    std::int64_t n;
  };
  for (const VecShape s : {VecShape{2304, 2304}, VecShape{2304, 128}, VecShape{4096, 2304}}) {
    const std::size_t w_elems = static_cast<std::size_t>(s.k * s.n);
    const std::vector<float> wf =
        Normal(21000U + static_cast<std::size_t>(s.k + s.n), w_elems, 0.1f);
    std::vector<ggml_bf16_t> wb(w_elems);
    for (std::size_t i = 0; i < w_elems; ++i) wb[i] = ggml_fp32_to_bf16(wf[i]);
    const std::vector<float> x_all = Normal(21100U + static_cast<std::size_t>(s.k + s.n),
                                            static_cast<std::size_t>(s.k * 4), 0.5f);
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, s.k, s.n), wb);
    std::vector<float> row0_ref;
    for (const std::int64_t rows : {1, 2, 3, 4}) {
      std::vector<float> xr(x_all.begin(), x_all.begin() + (s.k * rows));
      ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, s.k, rows), xr);
      ggml_tensor* dst = Place(ggml_mul_mat(c(), tw, tx));
      ASSERT_TRUE(kg::CheckMulMatBf16Vec(dst));
      Launched(kg::MulMatBf16Vec(launch(), dst), "bf16_vec");
      const auto got = Download(dst);
      std::vector<double> want(static_cast<std::size_t>(s.n * rows), 0.0);
      for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t o = 0; o < s.n; ++o) {
          double acc = 0.0;
          for (std::int64_t j = 0; j < s.k; ++j) {
            acc +=
                static_cast<double>(ggml_bf16_to_fp32(wb[static_cast<std::size_t>(o * s.k + j)])) *
                static_cast<double>(xr[static_cast<std::size_t>(r * s.k + j)]);
          }
          want[static_cast<std::size_t>(r * s.n + o)] = acc;
        }
      }
      ExpectNmse(got, want, 1e-11, "bf16_vec");
      if (rows == 1) {
        row0_ref = got;
      } else {
        EXPECT_EQ(
            std::memcmp(got.data(), row0_ref.data(), static_cast<std::size_t>(s.n) * sizeof(float)),
            0)
            << "bf16_vec C1..C4 bit-exact mismatch k=" << s.k << " n=" << s.n << " rows=" << rows;
      }
    }
  }

  // 1b. Float32Vec256PdlKernel: kBlockSize=64 (k<1024), 128 (1024<=k<4096), 256 (k>=4096);
  // kOutRows=1 (n<512), 2 (512<=n<2048), 4 (n>=2048); rows 1..8 bit-exact row-invariant.
  for (const VecShape s :
       {VecShape{512, 128}, VecShape{2688, 128}, VecShape{2688, 512}, VecShape{4096, 2048}}) {
    const std::size_t w_elems = static_cast<std::size_t>(s.k * s.n);
    const std::vector<float> wf =
        Normal(21500U + static_cast<std::size_t>(s.k + s.n), w_elems, 0.1f);
    const std::vector<float> x_all = Normal(21600U + static_cast<std::size_t>(s.k + s.n),
                                            static_cast<std::size_t>(s.k * 8), 0.5f);
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, s.k, s.n), wf);
    std::vector<float> row0_ref;
    for (const std::int64_t rows : {1, 2, 3, 4, 5, 8}) {
      std::vector<float> xr(x_all.begin(), x_all.begin() + (s.k * rows));
      ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, s.k, rows), xr);
      ggml_tensor* dst = Place(ggml_mul_mat(c(), tw, tx));
      ASSERT_TRUE(kg::CheckMulMatBf16Vec(dst));
      Launched(kg::MulMatBf16Vec(launch(), dst), "f32_vec");
      const auto got = Download(dst);
      std::vector<double> want(static_cast<std::size_t>(s.n * rows), 0.0);
      for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t o = 0; o < s.n; ++o) {
          double acc = 0.0;
          for (std::int64_t j = 0; j < s.k; ++j) {
            acc += static_cast<double>(wf[static_cast<std::size_t>(o * s.k + j)]) *
                   static_cast<double>(xr[static_cast<std::size_t>(r * s.k + j)]);
          }
          want[static_cast<std::size_t>(r * s.n + o)] = acc;
        }
      }
      ExpectNmse(got, want, 1e-11, "f32_vec");
      double max_abs = 0.0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i]) && std::isfinite(want[i]))
            << "f32_vec non-finite at i=" << i << " k=" << s.k << " n=" << s.n << " rows=" << rows;
        max_abs = std::max(max_abs, std::abs(static_cast<double>(got[i]) - want[i]));
      }
      EXPECT_LE(max_abs, 1e-5) << "f32_vec max_abs k=" << s.k << " n=" << s.n << " rows=" << rows;
      if (rows == 1) {
        row0_ref = got;
      } else {
        EXPECT_EQ(
            std::memcmp(got.data(), row0_ref.data(), static_cast<std::size_t>(s.n) * sizeof(float)),
            0)
            << "f32_vec C1..C8 bit-exact mismatch k=" << s.k << " n=" << s.n << " rows=" << rows;
      }
    }
  }

  // 2. DualGateProjTanhMix: BF16, F16, F32 weights, width=2304 k=64, width=37 k=16, and
  // width=37 k=8, across decode (rows=1..4) and tiled prefill (rows=5, 64, 131).
  struct GateCase {
    ggml_type type;
    std::int64_t width;
    std::int64_t k;
  };
  constexpr std::int64_t kMaxGateRows = 131;
  for (const GateCase gc : {GateCase{GGML_TYPE_BF16, 2304, 64}, GateCase{GGML_TYPE_F16, 2304, 64},
                            GateCase{GGML_TYPE_F32, 2304, 64}, GateCase{GGML_TYPE_BF16, 37, 16},
                            GateCase{GGML_TYPE_F32, 37, 8}}) {
    const std::size_t w_elems = static_cast<std::size_t>(gc.k * gc.width);
    const std::vector<float> fw_f32 = Normal(22000U + w_elems, w_elems, 0.2f);
    const std::vector<float> gw_f32 = Normal(22100U + w_elems, w_elems, 0.2f);
    const std::vector<float> x_all =
        Normal(22200U + w_elems, static_cast<std::size_t>(gc.width * kMaxGateRows), 1.0f);
    const std::vector<float> m_all =
        Normal(22300U + w_elems, static_cast<std::size_t>(gc.width * kMaxGateRows), 1.0f);
    const std::vector<float> d_all =
        Normal(22400U + w_elems, static_cast<std::size_t>(gc.k * kMaxGateRows), 0.5f);

    std::vector<float> fw_ref(w_elems);
    std::vector<float> gw_ref(w_elems);
    ggml_tensor* tfw = nullptr;
    ggml_tensor* tgw = nullptr;
    if (gc.type == GGML_TYPE_BF16) {
      std::vector<ggml_bf16_t> fb(w_elems);
      std::vector<ggml_bf16_t> gb(w_elems);
      for (std::size_t i = 0; i < w_elems; ++i) {
        fb[i] = ggml_fp32_to_bf16(fw_f32[i]);
        gb[i] = ggml_fp32_to_bf16(gw_f32[i]);
        fw_ref[i] = ggml_bf16_to_fp32(fb[i]);
        gw_ref[i] = ggml_bf16_to_fp32(gb[i]);
      }
      tfw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, gc.k, gc.width), fb);
      tgw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, gc.k, gc.width), gb);
    } else if (gc.type == GGML_TYPE_F16) {
      std::vector<ggml_fp16_t> fh(w_elems);
      std::vector<ggml_fp16_t> gh(w_elems);
      for (std::size_t i = 0; i < w_elems; ++i) {
        fh[i] = ggml_fp32_to_fp16(fw_f32[i]);
        gh[i] = ggml_fp32_to_fp16(gw_f32[i]);
        fw_ref[i] = ggml_fp16_to_fp32(fh[i]);
        gw_ref[i] = ggml_fp16_to_fp32(gh[i]);
      }
      tfw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, gc.k, gc.width), fh);
      tgw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, gc.k, gc.width), gh);
    } else {
      fw_ref = fw_f32;
      gw_ref = gw_f32;
      tfw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, gc.k, gc.width), fw_f32);
      tgw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, gc.k, gc.width), gw_f32);
    }

    std::vector<float> row0_ref;
    for (const std::int64_t rows : {1, 2, 3, 4, 5, 64, 131}) {
      std::vector<float> xr(x_all.begin(), x_all.begin() + (gc.width * rows));
      std::vector<float> mr(m_all.begin(), m_all.begin() + (gc.width * rows));
      std::vector<float> dr(d_all.begin(), d_all.begin() + (gc.k * rows));
      ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, gc.width, rows), xr);
      ggml_tensor* tm = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, gc.width, rows), mr);
      ggml_tensor* td = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, gc.k, rows), dr);
      ggml_tensor* out = Place(kg::DualGateProjTanhMix(c(), tx, tm, td, tfw, tgw));
      ASSERT_TRUE(kg::CheckDualGateProjTanhMix(out));
      Launched(kg::RunDualGateProjTanhMix(launch(), out), "dual_gate_proj_tanh_mix");
      const auto got = Download(out);
      std::vector<double> want(static_cast<std::size_t>(gc.width * rows));
      for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t w = 0; w < gc.width; ++w) {
          double fdot = 0.0;
          double gdot = 0.0;
          for (std::int64_t j = 0; j < gc.k; ++j) {
            const double dv = static_cast<double>(dr[static_cast<std::size_t>(r * gc.k + j)]);
            fdot += static_cast<double>(fw_ref[static_cast<std::size_t>(w * gc.k + j)]) * dv;
            gdot += static_cast<double>(gw_ref[static_cast<std::size_t>(w * gc.k + j)]) * dv;
          }
          const std::size_t idx = static_cast<std::size_t>(r * gc.width + w);
          const double xv = static_cast<double>(xr[idx]);
          const double mv = static_cast<double>(mr[idx]);
          want[idx] = (xv - std::tanh(fdot) * xv) + std::tanh(gdot) * mv;
        }
      }
      ExpectNmse(got, want, 1e-11, "dual_gate_proj_tanh_mix");
      if (rows == 1) {
        row0_ref = got;
      } else if (rows <= 4) {
        EXPECT_EQ(std::memcmp(got.data(), row0_ref.data(),
                              static_cast<std::size_t>(gc.width) * sizeof(float)),
                  0)
            << "dual_gate_proj_tanh_mix C1..C4 bit-exact mismatch width=" << gc.width
            << " rows=" << rows;
      }
    }
  }

  // 3. ShortConv with contiguous and strided Slot addend: memcmp == 0 vs standalone ShortConv +
  // Add.
  struct ConvCase {
    std::int64_t width;
    std::int64_t n;
    std::int64_t owners;
    bool strided;
  };
  for (const ConvCase cc : {ConvCase{256, 4, 2, false}, ConvCase{256, 4, 2, true},
                            ConvCase{256, 40, 1, false}, ConvCase{256, 40, 1, true}}) {
    const std::int64_t total = cc.n * cc.owners;
    const std::int64_t kernel = 4;
    const std::size_t x_elems = static_cast<std::size_t>(cc.width * total);
    const std::size_t h_elems = static_cast<std::size_t>((kernel - 1) * cc.width);
    const std::vector<float> xv = Normal(23000U + x_elems, x_elems, 1.0f);
    const std::vector<float> wv =
        Normal(23100U + x_elems, static_cast<std::size_t>(kernel * cc.width), 0.3f);
    std::vector<std::vector<float>> h_init(static_cast<std::size_t>(cc.owners));
    for (std::int64_t o = 0; o < cc.owners; ++o) {
      h_init[static_cast<std::size_t>(o)] =
          Normal(23200U + static_cast<std::size_t>(o), h_elems, 0.5f);
    }

    const std::int64_t streams = cc.strided ? 4 : 1;
    const std::vector<float> add_buf =
        Normal(23300U + x_elems, static_cast<std::size_t>(cc.width * streams * total), 1.0f);

    // Baseline: standalone ShortConv (no addend) + float add.
    ggml_tensor* tx0 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, cc.width, total), xv);
    ggml_tensor* tw0 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kernel, cc.width), wv);
    std::vector<ggml_tensor*> th0(static_cast<std::size_t>(cc.owners));
    for (std::int64_t o = 0; o < cc.owners; ++o) {
      th0[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(h_elems), 1),
                h_init[static_cast<std::size_t>(o)]);
    }
    ggml_tensor* base_out = Place(kg::ShortConv(c(), tx0, tw0, th0, nullptr, 0.75f, 0, true));
    ASSERT_TRUE(kg::CheckShortConv(base_out));
    Launched(kg::RunShortConv(launch(), base_out), "short_conv_base");
    auto expected = Download(base_out);
    for (std::int64_t r = 0; r < total; ++r) {
      for (std::int64_t col = 0; col < cc.width; ++col) {
        const std::size_t dst_i = static_cast<std::size_t>(r * cc.width + col);
        const std::size_t src_i =
            cc.strided ? static_cast<std::size_t>((r * streams + 2) * cc.width + col) : dst_i;
        expected[dst_i] = expected[dst_i] + add_buf[src_i];
      }
    }

    // Fused: ShortConv with contiguous or strided Slot addend.
    ggml_tensor* tx1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, cc.width, total), xv);
    ggml_tensor* tw1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kernel, cc.width), wv);
    std::vector<ggml_tensor*> th1(static_cast<std::size_t>(cc.owners));
    for (std::int64_t o = 0; o < cc.owners; ++o) {
      th1[static_cast<std::size_t>(o)] =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(h_elems), 1),
                h_init[static_cast<std::size_t>(o)]);
    }
    ggml_tensor* addend = nullptr;
    if (!cc.strided) {
      addend = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, cc.width, total), add_buf);
    } else {
      ggml_tensor* res =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, cc.width, streams, total), add_buf);
      addend = ggml_view_2d(c(), res, cc.width, total, res->nb[2], 2 * res->nb[1]);
    }
    ggml_tensor* fused_out =
        Place(kg::ShortConv(c(), tx1, tw1, th1, nullptr, 0.75f, 0, true, addend));
    ASSERT_TRUE(kg::CheckShortConv(fused_out));
    Launched(kg::RunShortConv(launch(), fused_out), "short_conv_add");
    const auto got = Download(fused_out);
    EXPECT_EQ(std::memcmp(got.data(), expected.data(), x_elems * sizeof(float)), 0)
        << "short_conv_add bit-exact mismatch n=" << cc.n << " strided=" << cc.strided;
  }
}

TEST_F(GgmlExtOpsTest, MulMatBf16SiblingsBitExactVsStandalone) {
  struct SiblingCase {
    std::int64_t k;
    std::vector<std::int64_t> ns;
    ggml_type w_type;
  };
  const std::vector<SiblingCase> cases = {
      // M = 2 (k < 4096 -> block 128)
      {.k = 2304, .ns = {2304, 18}, .w_type = GGML_TYPE_BF16},
      // M = 4 (k >= 4096 -> block 256, mixed small/odd/large n)
      {.k = 4096, .ns = {1024, 17, 511, 512}, .w_type = GGML_TYPE_BF16},
      // M = 6 (Inkling-2-Mini sliding attention: wq_du, wv_dv, wk_dv, wr_du, attn_sink_proj, gate)
      {.k = 2304, .ns = {2304, 256, 256, 1152, 18, 2304}, .w_type = GGML_TYPE_BF16},
      // M = 6 F16 weights
      {.k = 2304, .ns = {512, 128, 128, 256, 18, 512}, .w_type = GGML_TYPE_F16},
  };
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& sc = cases[ci];
    const std::size_t m = sc.ns.size();
    std::vector<ggml_tensor*> ws(m, nullptr);
    for (std::size_t i = 0; i < m; ++i) {
      const std::size_t elems = static_cast<std::size_t>(sc.k * sc.ns[i]);
      const std::vector<float> wf = Normal(31000U + ci * 100U + i, elems, 0.1f);
      if (sc.w_type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> wb(elems);
        for (std::size_t e = 0; e < elems; ++e) wb[e] = ggml_fp32_to_bf16(wf[e]);
        ws[i] = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, sc.k, sc.ns[i]), wb);
      } else {
        std::vector<ggml_fp16_t> wh(elems);
        for (std::size_t e = 0; e < elems; ++e) wh[e] = ggml_fp32_to_fp16(wf[e]);
        ws[i] = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, sc.k, sc.ns[i]), wh);
      }
    }
    const std::vector<float> x_all =
        Normal(32000U + ci * 100U, static_cast<std::size_t>(sc.k * 4), 0.5f);
    for (const std::int64_t rows : {1, 2, 3, 4}) {
      std::vector<float> xr(x_all.begin(), x_all.begin() + (sc.k * rows));
      ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, sc.k, rows), xr);
      ggml_tensor* blob = Place(kg::Bf16Siblings(c(), ws, tx));
      ASSERT_NE(blob, nullptr);
      ASSERT_TRUE(kg::CheckBf16Siblings(blob).has_value());
      Launched(kg::MulMatBf16Siblings(launch(), blob), "bf16_siblings");
      kg::Bf16SiblingsLayout layout{};
      layout.rows = rows;
      layout.count = static_cast<int>(m);
      for (std::size_t i = 0; i < m; ++i) layout.n[i] = sc.ns[i];
      for (std::size_t i = 0; i < m; ++i) {
        ggml_tensor* view = ggml_view_2d(c(), blob, sc.ns[i], rows,
                                         static_cast<std::size_t>(sc.ns[i]) * sizeof(float),
                                         layout.offset(static_cast<int>(i)));
        view->type = GGML_TYPE_F32;
        view->nb[0] = sizeof(float);
        view->nb[1] = static_cast<std::size_t>(sc.ns[i]) * sizeof(float);
        view->nb[2] = view->nb[1] * static_cast<std::size_t>(rows);
        view->nb[3] = view->nb[2];
        view->data = static_cast<char*>(blob->data) + view->view_offs;
        const auto got = Download(view);
        ggml_tensor* ref = Place(ggml_mul_mat(c(), ws[i], tx));
        ASSERT_TRUE(kg::CheckMulMatBf16Vec(ref).has_value());
        Launched(kg::MulMatBf16Vec(launch(), ref), "bf16_vec_ref");
        const auto want = Download(ref);
        ASSERT_EQ(got.size(), want.size());
        // Standalone MulMatBf16Vec routes n >= 256, k >= 1024 to the 32-lane
        // Float16Vec256WarpPdlKernel (Wave 26A), which has a different F32
        // reduction tree than MulMatBf16Siblings's 128/256-thread block kernel.
        if (sc.ns[i] >= 256 && sc.k >= 1024) {
          for (std::size_t j = 0; j < got.size(); ++j) {
            ASSERT_TRUE(std::isfinite(got[j]) && std::isfinite(want[j]))
                << "non-finite case=" << ci << " sibling=" << i << " j=" << j;
            const float tol = 1e-5f * std::max(1.0f, std::abs(want[j]));
            EXPECT_NEAR(got[j], want[j], tol)
                << "bf16_siblings mismatch case=" << ci << " sibling=" << i
                << " n=" << sc.ns[i] << " rows=" << rows << " j=" << j;
          }
        } else {
          EXPECT_EQ(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), 0)
              << "bf16_siblings bit-exact mismatch case=" << ci << " sibling=" << i
              << " n=" << sc.ns[i] << " rows=" << rows;
        }
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, Mxfp8SiblingsBitExactVsStandalone) {
  struct SiblingCase {
    std::int64_t k;
    std::vector<std::int64_t> ns;
    std::uint32_t atoms_mask;
  };
  const std::vector<SiblingCase> cases = {
      {.k = 2048, .ns = {512, 256}, .atoms_mask = 0U},
      {.k = 2048, .ns = {1024, 256, 256}, .atoms_mask = 0b111U},
      {.k = 1024, .ns = {128, 17, 64, 96, 33}, .atoms_mask = 0b10101U},
  };
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& sc = cases[ci];
    const std::size_t m = sc.ns.size();
    std::vector<ggml_tensor*> codes_list(m, nullptr);
    std::vector<ggml_tensor*> scales_list(m, nullptr);
    const std::int64_t blocks = sc.k / 32;
    for (std::size_t i = 0; i < m; ++i) {
      const bool atoms = ((sc.atoms_mask >> i) & 1U) != 0U;
      const auto n = sc.ns[i];
      std::vector<std::int8_t> codes(static_cast<std::size_t>(sc.k * n));
      for (std::size_t idx = 0; idx < codes.size(); ++idx) {
        const auto raw = static_cast<std::uint8_t>((idx * 37U + ci * 13U + i * 7U) & 0x77U);
        codes[idx] = static_cast<std::int8_t>(raw);
      }
      codes_list[i] = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, sc.k, n), codes);
      if (atoms) {
        const std::uint64_t swiz_bytes = kg::mxfp8::SwizzledScaleBytes(
            static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(sc.k));
        std::vector<std::int8_t> swiz(swiz_bytes);
        for (std::size_t idx = 0; idx < swiz.size(); ++idx) {
          swiz[idx] = static_cast<std::int8_t>(120 + ((idx + i * 5U) % 15U));
        }
        scales_list[i] = Place(
            ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(swiz_bytes)), swiz);
      } else {
        std::vector<std::int8_t> sc_raw(static_cast<std::size_t>(blocks * n));
        for (std::size_t idx = 0; idx < sc_raw.size(); ++idx) {
          sc_raw[idx] = static_cast<std::int8_t>(120 + ((idx + i * 3U) % 15U));
        }
        scales_list[i] = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, blocks, n), sc_raw);
      }
    }
    const std::vector<float> x_all =
        Normal(34000U + ci * 100U, static_cast<std::size_t>(sc.k * 16), 0.5f);
    for (const std::int64_t rows : {1, 2, 3, 4, 6, 8, 12, 16}) {
      std::vector<float> xr(x_all.begin(), x_all.begin() + (sc.k * rows));
      ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, sc.k, rows), xr);
      ggml_tensor* blob = Place(kg::Mxfp8Siblings(c(), codes_list, scales_list, tx, sc.atoms_mask));
      ASSERT_NE(blob, nullptr);
      ASSERT_TRUE(kg::CheckMxfp8Siblings(blob).has_value());
      Launched(kg::RunMxfp8Siblings(launch(), blob), "mxfp8_siblings");
      kg::Mxfp8SiblingsLayout layout{};
      layout.rows = rows;
      layout.count = static_cast<int>(m);
      for (std::size_t i = 0; i < m; ++i) layout.n[i] = sc.ns[i];
      for (std::size_t i = 0; i < m; ++i) {
        ggml_tensor* view = ggml_view_2d(c(), blob, sc.ns[i], rows,
                                         static_cast<std::size_t>(sc.ns[i]) * sizeof(float),
                                         layout.offset(static_cast<int>(i)));
        view->type = GGML_TYPE_F32;
        view->nb[0] = sizeof(float);
        view->nb[1] = static_cast<std::size_t>(sc.ns[i]) * sizeof(float);
        view->nb[2] = view->nb[1] * static_cast<std::size_t>(rows);
        view->nb[3] = view->nb[2];
        view->data = static_cast<char*>(blob->data) + view->view_offs;
        const auto got = Download(view);
        const bool atoms = ((sc.atoms_mask >> i) & 1U) != 0U;
        ggml_tensor* ref = Place(kg::Mxfp8MulMatVec(c(), codes_list[i], scales_list[i], tx, atoms));
        ASSERT_TRUE(kg::CheckMxfp8MulMatVec(ref).has_value());
        Launched(kg::RunMxfp8MulMatVec(launch(), ref), "mxfp8_vec_ref");
        const auto want = Download(ref);
        ASSERT_EQ(got.size(), want.size());
        EXPECT_EQ(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), 0)
            << "mxfp8_siblings bit-exact mismatch case=" << ci << " sibling=" << i
            << " n=" << sc.ns[i] << " rows=" << rows;
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, MulMatBf16VecLargeNWarpPdlMatchesReferenceAndIsRowInvariant) {
  constexpr std::int64_t k = 2048;
  constexpr std::int64_t n = 16384;
  const std::vector<float> wf = Normal(35001U, static_cast<std::size_t>(k * n), 0.05f);
  std::vector<ggml_bf16_t> wb(wf.size());
  for (std::size_t i = 0; i < wf.size(); ++i) wb[i] = ggml_fp32_to_bf16(wf[i]);
  ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, k, n), wb);
  const std::vector<float> x_all = Normal(35002U, static_cast<std::size_t>(k * 4), 0.5f);
  std::vector<float> c1_cols;
  for (std::int64_t col = 0; col < 4; ++col) {
    std::vector<float> x1(x_all.begin() + col * k, x_all.begin() + (col + 1) * k);
    ggml_tensor* tx1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, 1), x1);
    ggml_tensor* dst1 = Place(ggml_mul_mat(c(), tw, tx1));
    ASSERT_TRUE(kg::CheckMulMatBf16Vec(dst1).has_value());
    Launched(kg::MulMatBf16Vec(launch(), dst1), "bf16_vec_large_n_c1");
    const auto got1 = Download(dst1);
    c1_cols.insert(c1_cols.end(), got1.begin(), got1.end());
  }
  ggml_tensor* tx4 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, 4), x_all);
  ggml_tensor* dst4 = Place(ggml_mul_mat(c(), tw, tx4));
  ASSERT_TRUE(kg::CheckMulMatBf16Vec(dst4).has_value());
  Launched(kg::MulMatBf16Vec(launch(), dst4), "bf16_vec_large_n_c4");
  const auto got4 = Download(dst4);
  ASSERT_EQ(got4.size(), c1_cols.size());
  EXPECT_EQ(std::memcmp(got4.data(), c1_cols.data(), got4.size() * sizeof(float)), 0)
      << "bf16_vec large-N warp PDL C1 vs C4 bit-exact mismatch";
  // Check first 16 rows against FP64 reference.
  for (std::int64_t col = 0; col < 4; ++col) {
    for (std::int64_t r = 0; r < 16; ++r) {
      double acc = 0.0;
      for (std::int64_t i = 0; i < k; ++i) {
        acc += static_cast<double>(ggml_bf16_to_fp32(wb[static_cast<std::size_t>(r * k + i)])) *
               static_cast<double>(x_all[static_cast<std::size_t>(col * k + i)]);
      }
      EXPECT_NEAR(got4[static_cast<std::size_t>(col * n + r)], static_cast<float>(acc), 1e-3f);
    }
  }
}

TEST_F(GgmlExtOpsTest, Track2CQFusedL2ClipBitExact) {
  // 1. Mul(x, head_weight) -> L2Clip -> [Mul(row_scale)]: memcmp == 0 vs unfused ops.
  struct ClipCase {
    std::int64_t dim;
    std::int64_t heads;
    std::int64_t rows;
    float threshold;
    bool with_row_scale;
  };
  for (const ClipCase cc :
       {ClipCase{128, 18, 1, 22.627417f, false}, ClipCase{128, 18, 4, 22.627417f, false},
        ClipCase{16, 18, 1, 8.0f, true}, ClipCase{16, 18, 4, 8.0f, true}}) {
    const std::size_t elems = static_cast<std::size_t>(cc.dim * cc.heads * cc.rows);
    const std::size_t w_elems = static_cast<std::size_t>(cc.dim * cc.heads);
    const std::vector<float> xv = Normal(41000U + elems, elems, 3.0f);
    const std::vector<float> wv = Normal(41100U + w_elems, w_elems, 1.5f);
    const std::vector<float> rsv =
        Normal(41200U + static_cast<std::size_t>(cc.rows), static_cast<std::size_t>(cc.rows), 1.0f);
    ggml_tensor* tx = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, cc.dim, cc.heads, cc.rows), xv);
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, cc.dim, cc.heads), wv);
    ggml_tensor* trs = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, 1, cc.rows), rsv);

    // Unfused reference: Mul -> L2Clip [-> Mul(row_scale)].
    ggml_tensor* ref_mul = Place(ggml_mul(c(), tx, tw));
    Launched(kg::Mul(launch(), ref_mul), "ref_mul");
    ggml_tensor* ref_clip = Place(kg::L2Clip(c(), ref_mul, cc.threshold, 1e-6f));
    Launched(kg::RunL2Clip(launch(), ref_clip), "ref_clip");
    ggml_tensor* ref_out = ref_clip;
    if (cc.with_row_scale) {
      ref_out = Place(ggml_mul(c(), ref_clip, trs));
      Launched(kg::Mul(launch(), ref_out), "ref_row_mul");
    }
    const auto want = Download(ref_out);

    // Fused execution in one L2ClipKernel pass.
    ggml_tensor* f_mul = Place(ggml_mul(c(), tx, tw));
    ggml_tensor* f_clip = Place(kg::L2Clip(c(), f_mul, cc.threshold, 1e-6f));
    std::vector<ggml_tensor*> chain{f_mul, f_clip};
    if (cc.with_row_scale) {
      ggml_tensor* f_rmul = Place(ggml_mul(c(), f_clip, trs));
      chain.push_back(f_rmul);
    }
    ASSERT_TRUE(kg::CheckFusedL2Clip(std::span<const ggml_tensor* const>(
        const_cast<const ggml_tensor* const*>(chain.data()), chain.size())));
    Launched(kg::RunFusedL2Clip(launch(), chain), "fused_l2_clip");
    const auto got = Download(chain.back());
    ASSERT_EQ(got.size(), want.size());
    EXPECT_EQ(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), 0)
        << "fused_l2_clip bit-exact mismatch dim=" << cc.dim << " rows=" << cc.rows
        << " with_row_scale=" << cc.with_row_scale;
  }

  // 2. Full chain RmsNorm -> Mul(head_weight) -> L2Clip -> Scale across single-pass (128),
  //    multi-pass vec4 (192), and scalar fallback (37).
  for (const std::int64_t dim : {std::int64_t{128}, std::int64_t{192}, std::int64_t{37}}) {
    constexpr std::int64_t kHeads = 4;
    constexpr std::int64_t kRows = 2;
    constexpr float kRmsEps = 1e-6f;
    constexpr float kThreshold = 4.0f;
    constexpr float kClipEps = 1e-6f;
    constexpr float kPostScale = 0.08838835f;
    const std::size_t elems = static_cast<std::size_t>(dim * kHeads * kRows);
    const std::size_t w_elems = static_cast<std::size_t>(dim * kHeads);
    const std::vector<float> xv = Normal(42000U + elems, elems, 2.5f);
    const std::vector<float> wv = Normal(42100U + w_elems, w_elems, 1.2f);
    ggml_tensor* tx = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, dim, kHeads, kRows), xv);
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, dim, kHeads), wv);
    ggml_tensor* tn = Place(ggml_rms_norm(c(), tx, kRmsEps));
    ggml_tensor* tm = Place(ggml_mul(c(), tn, tw));
    ggml_tensor* tc = Place(kg::L2Clip(c(), tm, kThreshold, kClipEps));
    ggml_tensor* ts = Place(ggml_scale(c(), tc, kPostScale));
    std::array<ggml_tensor*, 4> chain{tn, tm, tc, ts};
    std::array<const ggml_tensor*, 4> cchain{tn, tm, tc, ts};
    ASSERT_TRUE(kg::CheckFusedL2Clip(cchain));
    Launched(kg::RunFusedL2Clip(launch(), chain), "fused_l2_clip_full");
    const auto got = Download(ts);

    std::vector<double> want(elems, 0.0);
    for (std::int64_t r = 0; r < kHeads * kRows; ++r) {
      const std::int64_t h = r % kHeads;
      double rms_ss = 0.0;
      for (std::int64_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(xv[static_cast<std::size_t>(r * dim + i)]);
        rms_ss += v * v;
      }
      const double rms_inv = 1.0 / std::sqrt(rms_ss / static_cast<double>(dim) + kRmsEps);
      std::vector<double> tmp(static_cast<std::size_t>(dim));
      double ss = 0.0;
      for (std::int64_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(xv[static_cast<std::size_t>(r * dim + i)]) * rms_inv *
                         static_cast<double>(wv[static_cast<std::size_t>(h * dim + i)]);
        tmp[static_cast<std::size_t>(i)] = v;
        ss += v * v;
      }
      const double inv = 1.0 / std::max(1.0, (std::sqrt(ss) + kClipEps) / kThreshold);
      for (std::int64_t i = 0; i < dim; ++i) {
        want[static_cast<std::size_t>(r * dim + i)] =
            tmp[static_cast<std::size_t>(i)] * inv * kPostScale;
      }
    }
    ExpectNmse(got, want, 1e-11, "fused_l2_clip_full");
  }
}

TEST_F(GgmlExtOpsTest, BlockMixRmsNormMatchesStandalone) {
  constexpr float kMixEps = 1e-6f;
  constexpr float kNormEps = 1e-5f;
  constexpr std::size_t kW = 2304;
  constexpr std::size_t kN = 4;
  constexpr std::size_t kMaxRows = 5;

  const std::vector<float> e_all = Normal(23101, kW * kN * kMaxRows, 0.8f);
  const std::vector<float> p_all = Normal(23102, kW * kMaxRows, 0.8f);

  // q = 1: weighted RmsNormMul (emit_mix = false and true), unweighted RmsNorm, and Bf16 elide.
  {
    const std::vector<float> qv = Normal(23103, kW, 0.5f);
    const std::vector<float> wv = Normal(23104, kW, 1.0f);
    for (const std::size_t rows :
         {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{5}}) {
      const std::vector<float> e_sub(e_all.begin(),
                                     e_all.begin() + static_cast<std::ptrdiff_t>(kW * kN * rows));
      const std::vector<float> p_sub(p_all.begin(),
                                     p_all.begin() + static_cast<std::ptrdiff_t>(kW * rows));
      ggml_tensor* te =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kW),
                                   static_cast<std::int64_t>(kN), static_cast<std::int64_t>(rows)),
                e_sub);
      ggml_tensor* tq =
          Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kW), 1), qv);
      ggml_tensor* tp = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kW),
                                                 static_cast<std::int64_t>(rows)),
                              p_sub);
      ggml_tensor* tw =
          Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kW)), wv);

      // Standalone reference: RunBlockMix -> Reshape -> RmsNormMul.
      ggml_tensor* ref_mix = Place(kg::BlockMix(c(), te, tq, kMixEps, tp));
      Launched(kg::RunBlockMix(launch(), ref_mix), "ref_block_mix");
      ggml_tensor* ref_flat = ggml_reshape_2d(c(), ref_mix, static_cast<std::int64_t>(kW),
                                              static_cast<std::int64_t>(rows));
      ggml_tensor* ref_norm = Place(ggml_rms_norm(c(), ref_flat, kNormEps));
      ggml_tensor* ref_mul = Place(ggml_mul(c(), ref_norm, tw));
      Launched(kg::RmsNormMul(launch(), ref_norm, ref_mul), "ref_rms_norm_mul");
      const auto want_mix = Download(ref_mix);
      const auto want_mul = Download(ref_mul);

      for (const bool emit_mix : {false, true}) {
        const std::vector<float> sentinel(kW * rows, -123.5f);
        ggml_tensor* mix = Place(kg::BlockMix(c(), te, tq, kMixEps, tp), sentinel);
        ggml_tensor* flat = ggml_reshape_2d(c(), mix, static_cast<std::int64_t>(kW),
                                            static_cast<std::int64_t>(rows));
        ggml_tensor* norm = Place(ggml_rms_norm(c(), flat, kNormEps));
        ggml_tensor* mul = Place(ggml_mul(c(), norm, tw));
        std::array<ggml_tensor*, 3> nodes{mix, norm, mul};
        std::array<const ggml_tensor*, 3> cnodes{mix, norm, mul};
        ASSERT_TRUE(kg::CheckBlockMixRmsNorm(cnodes, emit_mix, true));
        Launched(kg::RunBlockMixRmsNorm(launch(), nodes, emit_mix, true), "block_mix_rms_norm_mul");
        const auto got_mix = Download(mix);
        const auto got_mul = Download(mul);
        for (std::size_t i = 0; i < got_mul.size(); ++i) {
          ASSERT_NEAR(got_mul[i], want_mul[i], 1e-6f + 1e-6f * std::abs(want_mul[i]))
              << "q=1 rows=" << rows << " emit_mix=" << emit_mix << " i=" << i;
        }
        if (emit_mix) {
          for (std::size_t i = 0; i < got_mix.size(); ++i) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(got_mix[i]),
                      std::bit_cast<std::uint32_t>(want_mix[i]))
                << "emit_mix mismatch rows=" << rows << " i=" << i;
          }
        } else {
          for (std::size_t i = 0; i < got_mix.size(); ++i) {
            ASSERT_EQ(got_mix[i], -123.5f) << "elided mix was written at i=" << i;
          }
        }
      }

      // Unweighted RmsNorm (emit_mix = false).
      {
        ggml_tensor* ref_unw = Place(ggml_rms_norm(c(), ref_flat, kNormEps));
        Launched(kg::RmsNorm(launch(), ref_unw), "ref_rms_norm");
        const auto want_unw = Download(ref_unw);

        ggml_tensor* mix = Place(kg::BlockMix(c(), te, tq, kMixEps, tp));
        ggml_tensor* flat = ggml_reshape_2d(c(), mix, static_cast<std::int64_t>(kW),
                                            static_cast<std::int64_t>(rows));
        ggml_tensor* norm = Place(ggml_rms_norm(c(), flat, kNormEps));
        std::array<ggml_tensor*, 2> nodes{mix, norm};
        Launched(kg::RunBlockMixRmsNorm(launch(), nodes, false, true), "block_mix_rms_norm_unw");
        const auto got_unw = Download(norm);
        for (std::size_t i = 0; i < got_unw.size(); ++i) {
          ASSERT_NEAR(got_unw[i], want_unw[i], 1e-6f + 1e-6f * std::abs(want_unw[i]))
              << "unweighted rows=" << rows << " i=" << i;
        }
      }

      // Bf16 elided F32 output.
      if (rows == 1 || rows == 4) {
        ggml_tensor* mix = Place(kg::BlockMix(c(), te, tq, kMixEps, tp));
        ggml_tensor* flat = ggml_reshape_2d(c(), mix, static_cast<std::int64_t>(kW),
                                            static_cast<std::int64_t>(rows));
        ggml_tensor* norm = Place(ggml_rms_norm(c(), flat, kNormEps));
        ggml_tensor* mul = Place(ggml_mul(c(), norm, tw));
        ggml_tensor* bf16 = Place(kg::ToBf16(c(), mul));
        std::array<ggml_tensor*, 4> nodes{mix, norm, mul, bf16};
        Launched(kg::RunBlockMixRmsNorm(launch(), nodes, false, false),
                 "block_mix_rms_norm_bf16_elide");
        const auto raw_bf16 = Download<std::uint16_t>(bf16);
        ASSERT_EQ(raw_bf16.size(), kW * rows);
        for (std::size_t i = 0; i < raw_bf16.size(); ++i) {
          const std::uint32_t bits = static_cast<std::uint32_t>(raw_bf16[i]) << 16;
          const float got_f = std::bit_cast<float>(bits);
          ASSERT_NEAR(got_f, want_mul[i], 1e-2f + 1e-2f * std::abs(want_mul[i]))
              << "bf16 rows=" << rows << " i=" << i;
        }
      }
    }
  }

  // q = 3 (full-attention Q/K/V): 3 distinct norm weights, rows = 1 and 4, emit_mix false/true.
  {
    constexpr std::size_t kQ = 3;
    const std::vector<float> qv = Normal(23201, kW * kQ, 0.5f);
    std::array<std::vector<float>, kQ> wv;
    for (std::size_t k = 0; k < kQ; ++k) wv[k] = Normal(23210U + k, kW, 1.0f);
    for (const std::size_t rows : {std::size_t{1}, std::size_t{4}}) {
      const std::vector<float> e_sub(e_all.begin(),
                                     e_all.begin() + static_cast<std::ptrdiff_t>(kW * kN * rows));
      const std::vector<float> p_sub(p_all.begin(),
                                     p_all.begin() + static_cast<std::ptrdiff_t>(kW * rows));
      ggml_tensor* te =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kW),
                                   static_cast<std::int64_t>(kN), static_cast<std::int64_t>(rows)),
                e_sub);
      ggml_tensor* tq = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kW),
                                                 static_cast<std::int64_t>(kQ)),
                              qv);
      ggml_tensor* tp = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kW),
                                                 static_cast<std::int64_t>(rows)),
                              p_sub);
      std::array<ggml_tensor*, kQ> tw{};
      for (std::size_t k = 0; k < kQ; ++k) {
        tw[k] = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, static_cast<std::int64_t>(kW)), wv[k]);
      }

      // Reference: standalone BlockMix + Cont(View) + RmsNormMul for each query.
      ggml_tensor* ref_mix = Place(kg::BlockMix(c(), te, tq, kMixEps, tp));
      Launched(kg::RunBlockMix(launch(), ref_mix), "ref_block_mix_q3");
      const auto want_mix = Download(ref_mix);
      std::array<std::vector<float>, kQ> want_mul;
      for (std::size_t k = 0; k < kQ; ++k) {
        ggml_tensor* view =
            ggml_view_2d(c(), ref_mix, static_cast<std::int64_t>(kW),
                         static_cast<std::int64_t>(rows), ref_mix->nb[2], k * ref_mix->nb[1]);
        ggml_tensor* cont = Place(ggml_cont(c(), view));
        Launched(kg::Cont(launch(), cont), "ref_cont_q3");
        ggml_tensor* rn = Place(ggml_rms_norm(c(), cont, kNormEps));
        ggml_tensor* rm = Place(ggml_mul(c(), rn, tw[k]));
        Launched(kg::RmsNormMul(launch(), rn, rm), "ref_rms_norm_mul_q3");
        want_mul[k] = Download(rm);
      }

      for (const bool emit_mix : {false, true}) {
        ggml_tensor* mix = Place(kg::BlockMix(c(), te, tq, kMixEps, tp));
        std::array<ggml_tensor*, 1 + 2 * kQ> nodes{};
        std::array<const ggml_tensor*, 1 + 2 * kQ> cnodes{};
        nodes[0] = mix;
        cnodes[0] = mix;
        std::array<ggml_tensor*, kQ> muls{};
        for (std::size_t k = 0; k < kQ; ++k) {
          ggml_tensor* view =
              ggml_view_2d(c(), mix, static_cast<std::int64_t>(kW), static_cast<std::int64_t>(rows),
                           mix->nb[2], k * mix->nb[1]);
          ggml_tensor* cont = Place(ggml_cont(c(), view));
          ggml_tensor* rn = Place(ggml_rms_norm(c(), cont, kNormEps));
          ggml_tensor* rm = Place(ggml_mul(c(), rn, tw[k]));
          nodes[1 + 2 * k] = rn;
          nodes[2 + 2 * k] = rm;
          cnodes[1 + 2 * k] = rn;
          cnodes[2 + 2 * k] = rm;
          muls[k] = rm;
        }
        ASSERT_TRUE(kg::CheckBlockMixRmsNorm(cnodes, emit_mix, true));
        Launched(kg::RunBlockMixRmsNorm(launch(), nodes, emit_mix, true), "block_mix_rms_norm_q3");
        for (std::size_t k = 0; k < kQ; ++k) {
          const auto got = Download(muls[k]);
          for (std::size_t i = 0; i < got.size(); ++i) {
            ASSERT_NEAR(got[i], want_mul[k][i], 1e-6f + 1e-6f * std::abs(want_mul[k][i]))
                << "q=3 k=" << k << " rows=" << rows << " emit_mix=" << emit_mix << " i=" << i;
          }
        }
        if (emit_mix) {
          const auto got_mix = Download(mix);
          for (std::size_t i = 0; i < got_mix.size(); ++i) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(got_mix[i]),
                      std::bit_cast<std::uint32_t>(want_mix[i]))
                << "q=3 emit_mix mismatch rows=" << rows << " i=" << i;
          }
        }
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, RmsNormVec256MatchesReferenceAndIsRowInvariant) {
  constexpr float kEps = 1e-6f;
  // Cover every kVpt in [2..8], both exact multiples of 1024 and non-multiples.
  for (const std::int64_t width :
       {std::int64_t{1028}, std::int64_t{1536}, std::int64_t{2048}, std::int64_t{2560},
        std::int64_t{3072}, std::int64_t{4096}, std::int64_t{5120}, std::int64_t{6144},
        std::int64_t{7168}, std::int64_t{8192}}) {
    const auto w_u = static_cast<std::size_t>(width);
    const std::vector<float> xv_full = Normal(2401, w_u * 16U, 1.5f);
    const std::vector<float> wv = Normal(2402, w_u, 1.0f);
    std::vector<float> solo_mul_row0;
    for (const std::int64_t rows :
         {std::int64_t{1}, std::int64_t{2}, std::int64_t{4}, std::int64_t{16}}) {
      SCOPED_TRACE(std::format("mul width={} rows={}", width, rows));
      const std::vector<float> xv(xv_full.begin(),
                                  xv_full.begin() + static_cast<std::ptrdiff_t>(width * rows));
      ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), xv);
      ggml_tensor* tw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), wv);

      ggml_tensor* ref_norm = Place(ggml_rms_norm(c(), tx, kEps));
      ggml_tensor* ref_mul = Place(ggml_mul(c(), ref_norm, tw));
      Launched(kg::RmsNormMul(launch(), ref_norm, ref_mul), "ref_rms_norm_mul");
      const auto want = Download(ref_mul);

      ggml_tensor* norm = Place(ggml_rms_norm(c(), tx, kEps));
      ggml_tensor* mul = Place(ggml_mul(c(), norm, tw));
      ASSERT_TRUE(kg::RmsNormMulVec256Pairs(norm, mul));
      ASSERT_TRUE(kg::CheckRmsNormMulVec256(norm, mul));
      Launched(kg::RunRmsNormMulVec256(launch(), norm, mul), "rms_norm_mul_vec256");
      const auto got = Download(mul);
      ASSERT_EQ(got.size(), want.size());
      for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_NEAR(got[i], want[i], 1e-5f) << "i=" << i;
      }
      if (rows == 1) {
        solo_mul_row0 = got;
      } else {
        for (std::size_t i = 0; i < w_u; ++i) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(got[i]),
                    std::bit_cast<std::uint32_t>(solo_mul_row0[i]))
              << "row0 bit-exact invariance mismatch at i=" << i;
        }
      }
    }
  }

  // Unweighted RmsNormVec256 + exact in-place + row invariance.
  for (const std::int64_t width : {std::int64_t{1536}, std::int64_t{5120}, std::int64_t{8192}}) {
    const auto w_u = static_cast<std::size_t>(width);
    const std::vector<float> xv_full = Normal(2410, w_u * 4U, 1.5f);
    std::vector<float> solo_row0;
    for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{2}, std::int64_t{4}}) {
      SCOPED_TRACE(std::format("unweighted width={} rows={}", width, rows));
      const std::vector<float> xv(xv_full.begin(),
                                  xv_full.begin() + static_cast<std::ptrdiff_t>(width * rows));
      ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), xv);
      ggml_tensor* ref_norm = Place(ggml_rms_norm(c(), tx, kEps));
      Launched(kg::RmsNorm(launch(), ref_norm), "ref_rms_norm");
      const auto want = Download(ref_norm);

      ggml_tensor* norm = Place(ggml_rms_norm(c(), tx, kEps));
      ASSERT_TRUE(kg::RmsNormVec256Pairs(norm));
      ASSERT_TRUE(kg::CheckRmsNormVec256(norm));
      Launched(kg::RunRmsNormVec256(launch(), norm), "rms_norm_vec256");
      const auto got = Download(norm);
      for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_NEAR(got[i], want[i], 1e-5f) << "i=" << i;
      }
      if (rows == 1) {
        solo_row0 = got;
      } else {
        for (std::size_t i = 0; i < w_u; ++i) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(got[i]),
                    std::bit_cast<std::uint32_t>(solo_row0[i]))
              << "unweighted row0 bit-exact invariance mismatch at i=" << i;
        }
      }

      // Exact in-place unweighted norm.
      ggml_tensor* tx_ip = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), xv);
      ggml_tensor* norm_ip = ggml_rms_norm(c(), tx_ip, kEps);
      norm_ip->data = tx_ip->data;
      ASSERT_TRUE(kg::CheckRmsNormVec256(norm_ip));
      Launched(kg::RunRmsNormVec256(launch(), norm_ip), "rms_norm_vec256 in-place");
      const auto got_ip = Download(norm_ip);
      for (std::size_t i = 0; i < got_ip.size(); ++i) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(got_ip[i]), std::bit_cast<std::uint32_t>(got[i]))
            << "in-place mismatch at i=" << i;
      }
    }
  }

  // Exact in-place weighted norm + rejection of out-of-range widths and weight overlap.
  {
    constexpr std::int64_t kW = 5120;
    constexpr std::int64_t kR = 4;
    const std::vector<float> xv = Normal(2420, static_cast<std::size_t>(kW * kR), 1.5f);
    const std::vector<float> wv = Normal(2421, static_cast<std::size_t>(kW), 1.0f);
    ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, kR), xv);
    ggml_tensor* tw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kW), wv);
    ggml_tensor* norm = Place(ggml_rms_norm(c(), tx, kEps));
    ggml_tensor* mul = Place(ggml_mul(c(), norm, tw));
    Launched(kg::RunRmsNormMulVec256(launch(), norm, mul), "vec256 out-of-place");
    const auto want_ip = Download(mul);

    ggml_tensor* tx2 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, kR), xv);
    ggml_tensor* norm2 = Place(ggml_rms_norm(c(), tx2, kEps));
    ggml_tensor* mul2 = ggml_mul(c(), norm2, tw);
    mul2->data = tx2->data;
    ASSERT_TRUE(kg::CheckRmsNormMulVec256(norm2, mul2));
    Launched(kg::RunRmsNormMulVec256(launch(), norm2, mul2), "vec256 in-place");
    const auto got_ip = Download(mul2);
    for (std::size_t i = 0; i < got_ip.size(); ++i) {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(got_ip[i]), std::bit_cast<std::uint32_t>(want_ip[i]))
          << "mul in-place mismatch at i=" << i;
    }

    // Weight overlap rejected.
    ggml_tensor* bad_mul = ggml_mul(c(), norm, tw);
    bad_mul->data = tw->data;
    EXPECT_EQ(FailedCode(kg::CheckRmsNormMulVec256(norm, bad_mul)), KernelError::kRejected);

    // Out-of-range widths rejected.
    for (const std::int64_t bad_w : {std::int64_t{1024}, std::int64_t{8196}, std::int64_t{5122}}) {
      ggml_tensor* bx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, bad_w, 1));
      ggml_tensor* bw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, bad_w));
      ggml_tensor* bn = Place(ggml_rms_norm(c(), bx, kEps));
      ggml_tensor* bm = Place(ggml_mul(c(), bn, bw));
      EXPECT_FALSE(kg::RmsNormVec256Pairs(bn));
      EXPECT_FALSE(kg::RmsNormMulVec256Pairs(bn, bm));
    }
  }

  // AddRmsNormMul Vec256 path row-invariance across rows=1, 2, 4 at width=5120 and 8192.
  for (const std::int64_t width : {std::int64_t{5120}, std::int64_t{8192}}) {
    const auto w_u = static_cast<std::size_t>(width);
    const std::vector<float> av_full = Normal(2430, w_u * 4U, 1.5f);
    const std::vector<float> bv_full = Normal(2431, w_u * 4U, 1.5f);
    const std::vector<float> wv = Normal(2432, w_u, 1.0f);
    std::vector<float> solo_mul;
    for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{2}, std::int64_t{4}}) {
      SCOPED_TRACE(std::format("add_rms_norm_mul width={} rows={}", width, rows));
      const std::vector<float> av(av_full.begin(),
                                  av_full.begin() + static_cast<std::ptrdiff_t>(width * rows));
      const std::vector<float> bv(bv_full.begin(),
                                  bv_full.begin() + static_cast<std::ptrdiff_t>(width * rows));
      ggml_tensor* ta = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), av);
      ggml_tensor* tb = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), bv);
      ggml_tensor* tw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), wv);
      ggml_tensor* add = Place(ggml_add(c(), ta, tb));
      ggml_tensor* norm = Place(ggml_rms_norm(c(), add, kEps));
      ggml_tensor* mul = Place(ggml_mul(c(), norm, tw));
      Launched(kg::RunAddRmsNormMul(launch(), add, norm, mul), "add_rms_norm_mul_vec256");
      const auto got_mul = Download(mul);
      if (rows == 1) {
        solo_mul = got_mul;
      } else {
        for (std::size_t i = 0; i < w_u; ++i) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(got_mul[i]),
                    std::bit_cast<std::uint32_t>(solo_mul[i]))
              << "add_rms_norm_mul row0 bit-exact invariance mismatch at i=" << i;
        }
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, MoeCombineAddAndHcMatchUnfused) {
  constexpr std::int64_t kWidth = 256;
  constexpr std::int64_t kUsed = 4;
  constexpr std::int64_t kExperts = 8;
  constexpr std::int64_t kTokens = 3;
  constexpr std::int64_t kHc = 4;

  const auto down_v = Normal(2501, static_cast<std::size_t>(kWidth * kUsed * kTokens), 1.0f);
  const auto scale_v = Normal(2502, static_cast<std::size_t>(kExperts), 0.5f);
  const auto weights_v = Normal(2503, static_cast<std::size_t>(kUsed * kTokens), 0.5f);
  const auto shared_v = Normal(2504, static_cast<std::size_t>(kWidth * kTokens), 1.0f);
  const auto gate_v = Normal(2505, static_cast<std::size_t>(kTokens), 1.0f);
  const auto residual_v = Normal(2506, static_cast<std::size_t>(kWidth * kTokens), 1.0f);
  const auto hc_res_v = Normal(2507, static_cast<std::size_t>(kWidth * kHc * kTokens), 1.0f);
  const auto hc_inj_v = Normal(2508, static_cast<std::size_t>(kHc * kTokens), 1.0f);
  std::vector<std::int32_t> ids_v(static_cast<std::size_t>(kUsed * kTokens));
  for (std::size_t i = 0; i < ids_v.size(); ++i) {
    ids_v[i] = static_cast<std::int32_t>((i * 3U + 1U) % static_cast<std::size_t>(kExperts));
  }

  ggml_tensor* down = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, kUsed, kTokens), down_v);
  ggml_tensor* ids = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids_v);
  ggml_tensor* scale = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), scale_v);
  ggml_tensor* weights = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kUsed, kTokens), weights_v);
  ggml_tensor* shared = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kTokens), shared_v);
  ggml_tensor* gate = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1, kTokens), gate_v);
  ggml_tensor* residual =
      Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kTokens), residual_v);

  // 1. Standard MoeCombine (scaled + weighted + gated shared) + ResidualAdd
  ggml_tensor* ref_comb = Place(kg::MoeCombine(c(), down, ids, scale, weights, shared, gate));
  Launched(kg::RunMoeCombine(launch(), ref_comb), "ref_moe_combine");
  const auto comb_out = Download(ref_comb);
  std::vector<float> want_add(comb_out.size());
  for (std::size_t i = 0; i < comb_out.size(); ++i) want_add[i] = residual_v[i] + comb_out[i];

  ggml_tensor* fused_comb = Place(kg::MoeCombine(c(), down, ids, scale, weights, shared, gate));
  ggml_tensor* fused_add = Place(ggml_add(c(), residual, fused_comb));
  ASSERT_TRUE(kg::CheckMoeCombineAdd(fused_comb, fused_add));
  Launched(kg::RunMoeCombineAdd(launch(), fused_comb, fused_add), "moe_combine_add");
  const auto got_add = Download(fused_add);
  for (std::size_t i = 0; i < want_add.size(); ++i) {
    ASSERT_EQ(std::bit_cast<std::uint32_t>(got_add[i]), std::bit_cast<std::uint32_t>(want_add[i]))
        << "moe_combine_add mismatch at i=" << i;
  }

  // 2. In-place residual (add->data == residual->data)
  ggml_tensor* ip_res = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kTokens), residual_v);
  ggml_tensor* ip_add = ggml_add(c(), fused_comb, ip_res);
  ip_add->data = ip_res->data;
  ASSERT_TRUE(kg::CheckMoeCombineAdd(fused_comb, ip_add));
  Launched(kg::RunMoeCombineAdd(launch(), fused_comb, ip_add), "moe_combine_add_inplace");
  const auto got_ip = Download(ip_add);
  for (std::size_t i = 0; i < want_add.size(); ++i) {
    ASSERT_EQ(std::bit_cast<std::uint32_t>(got_ip[i]), std::bit_cast<std::uint32_t>(want_add[i]))
        << "moe_combine_add in-place mismatch at i=" << i;
  }

  // 3. CombineSelectedWeights + ResidualAdd
  ggml_tensor* w2d = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kUsed, kTokens), weights_v);
  ggml_tensor* sel_ref = Place(kg::CombineSelectedWeights(c(), down, w2d, shared));
  Launched(kg::RunDsv4Combine(launch(), sel_ref), "ref_sel_combine");
  const auto sel_out = Download(sel_ref);
  ggml_tensor* sel_add = Place(ggml_add(c(), residual, sel_ref));
  ASSERT_TRUE(kg::CheckMoeCombineAdd(sel_ref, sel_add));
  Launched(kg::RunMoeCombineAdd(launch(), sel_ref, sel_add), "sel_combine_add");
  const auto got_sel = Download(sel_add);
  for (std::size_t i = 0; i < sel_out.size(); ++i) {
    EXPECT_NEAR(got_sel[i], residual_v[i] + sel_out[i], 1e-6f) << "sel_combine_add i=" << i;
  }

  // 4. MoeCombine + HcCombine matches unfused bit-for-bit
  ggml_tensor* hc_res =
      Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, kHc, kTokens), hc_res_v);
  ggml_tensor* hc_inj = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kHc, kTokens), hc_inj_v);
  ggml_tensor* hc_ref = Place(kg::HcCombine(c(), hc_res, ref_comb, hc_inj));
  Launched(kg::RunHcCombine(launch(), hc_ref), "ref_hc_combine");
  const auto want_hc = Download(hc_ref);

  ggml_tensor* hc_fused = Place(kg::HcCombine(c(), hc_res, fused_comb, hc_inj));
  ASSERT_TRUE(kg::CheckMoeCombineHc(fused_comb, hc_fused));
  Launched(kg::RunMoeCombineHc(launch(), fused_comb, hc_fused), "moe_combine_hc");
  const auto got_hc = Download(hc_fused);
  for (std::size_t i = 0; i < want_hc.size(); ++i) {
    ASSERT_EQ(std::bit_cast<std::uint32_t>(got_hc[i]), std::bit_cast<std::uint32_t>(want_hc[i]))
        << "moe_combine_hc mismatch at i=" << i;
  }
}

TEST_F(GgmlExtOpsTest, VecQGluQ8MatchesSeparateGluAndQuantize) {
  constexpr std::int64_t kInner = 512;
  constexpr std::int64_t kExperts = 6;
  constexpr std::int64_t kUsed = 2;
  for (const ggml_type type :
       {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ3_XXS, GGML_TYPE_MXFP4}) {
    for (const std::int64_t nrows : {std::int64_t{160}, std::int64_t{512}}) {
      for (const std::int64_t tokens : {std::int64_t{1}, std::int64_t{2}, std::int64_t{4}}) {
        SCOPED_TRACE(std::format("type={} nrows={} tokens={}", ggml_type_name(type), nrows, tokens));
        const Quantized w_up = Quantize(type, kInner, nrows * kExperts, 2601);
        const Quantized w_gate = Quantize(type, kInner, nrows * kExperts, 2602);
        const auto x_v = Normal(2603, static_cast<std::size_t>(kInner * tokens), 0.7f);
        std::vector<std::int32_t> ids_v(static_cast<std::size_t>(kUsed * tokens));
        for (std::size_t i = 0; i < ids_v.size(); ++i) {
          ids_v[i] = static_cast<std::int32_t>((i * 2U + 1U) % static_cast<std::size_t>(kExperts));
        }

        // Routed experts GLU + Q8_1 (matches separate routed VecQ + QuantizeQ8 bit-for-bit!)
        ggml_tensor* wu =
            Place(ggml_new_tensor_3d(c(), type, kInner, nrows, kExperts), w_up.bytes);
        ggml_tensor* wg =
            Place(ggml_new_tensor_3d(c(), type, kInner, nrows, kExperts), w_gate.bytes);
        ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kInner, tokens), x_v);
        ggml_tensor* tids = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, tokens), ids_v);
        ggml_tensor* q8_in = Place(kg::QuantizeQ8(c(), tx));
        Launched(kg::RunQuantizeQ8(launch(), q8_in), "q8_in");

        ggml_tensor* ref_glu =
            Place(kg::VecQ(c(), wu, q8_in, tids, tokens, false, wg, kg::VecQGlu::kSwiglu));
        ggml_tensor* ref_q8 = Place(kg::QuantizeQ8(c(), ref_glu));
        Launched(kg::RunVecQ(launch(), ref_glu), "ref_vecq_routed_glu");
        Launched(kg::RunQuantizeQ8(launch(), ref_q8), "ref_q8_out");

        ggml_tensor* fused_glu =
            Place(kg::VecQ(c(), wu, q8_in, tids, tokens, false, wg, kg::VecQGlu::kSwiglu));
        ggml_tensor* fused_q8 = Place(kg::QuantizeQ8(c(), fused_glu));
        ASSERT_TRUE(kg::CheckVecQGluQ8(fused_glu, fused_q8));
        Launched(kg::RunVecQGluQ8(launch(), fused_glu, fused_q8), "fused_vecq_routed_glu_q8");

        const auto want_bytes = Download<std::uint8_t>(ref_q8);
        const auto got_bytes = Download<std::uint8_t>(fused_q8);
        ASSERT_EQ(got_bytes.size(), want_bytes.size());
        if (tokens >= 2 || type != GGML_TYPE_Q8_0) {
          // Routed kWarpRows=true uses the exact same 32-lane warp reduction tree.
          EXPECT_EQ(got_bytes, want_bytes);
        }
        // Narrow dense GLU (< 4096 rows) is rejected to keep high-CTA VecQKernel.
        const std::size_t dense_bytes =
            ggml_row_size(type, kInner) * static_cast<std::size_t>(nrows);
        const std::vector<std::uint8_t> dwu_bytes(
            w_up.bytes.begin(), w_up.bytes.begin() + static_cast<std::ptrdiff_t>(dense_bytes));
        const std::vector<std::uint8_t> dwg_bytes(
            w_gate.bytes.begin(), w_gate.bytes.begin() + static_cast<std::ptrdiff_t>(dense_bytes));
        ggml_tensor* dwu = Place(ggml_new_tensor_2d(c(), type, kInner, nrows), dwu_bytes);
        ggml_tensor* dwg = Place(ggml_new_tensor_2d(c(), type, kInner, nrows), dwg_bytes);
        ggml_tensor* d_fused_glu =
            Place(kg::VecQ(c(), dwu, q8_in, nullptr, tokens, false, dwg, kg::VecQGlu::kSwiglu));
        ggml_tensor* d_fused_q8 = Place(kg::QuantizeQ8(c(), d_fused_glu));
        EXPECT_FALSE(kg::CheckVecQGluQ8(d_fused_glu, d_fused_q8).has_value());
      }
    }
  }
}

TEST_F(GgmlExtOpsTest, VecQSiblingsMatchesSeparateVecQ) {
  constexpr std::int64_t kInner = 512;
  struct GroupCase {
    std::string_view label;
    std::vector<ggml_type> types;
    std::vector<std::int64_t> rows;
  };
  const std::vector<GroupCase> cases = {
      {"qkv_q4k", {GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K}, {512, 128, 128}},
      {"qkv_q8_0_odd", {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0}, {257, 129, 63}},
      {"mixed_unsloth_qkv", {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}, {384, 128, 128}},
      {"two_sibs_mixed", {GGML_TYPE_Q5_K, GGML_TYPE_Q4_0}, {256, 130}},
  };
  for (const auto& tc : cases) {
    for (const std::int64_t tokens : {std::int64_t{1}, std::int64_t{2}, std::int64_t{4}, std::int64_t{6}}) {
      SCOPED_TRACE(std::format("{} tokens={}", tc.label, tokens));
      const auto x_v = Normal(2701U + static_cast<unsigned>(tokens),
                              static_cast<std::size_t>(kInner * tokens), 0.7f);
      ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kInner, tokens), x_v);
      ggml_tensor* q8_in = Place(kg::QuantizeQ8(c(), tx));
      Launched(kg::RunQuantizeQ8(launch(), q8_in), "q8_in");

      std::vector<ggml_tensor*> refs;
      std::vector<ggml_tensor*> sibs;
      std::vector<const ggml_tensor*> const_sibs;
      for (std::size_t s = 0; s < tc.types.size(); ++s) {
        const Quantized wq =
            Quantize(tc.types[s], kInner, tc.rows[s], 2710U + static_cast<unsigned>(s));
        ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), tc.types[s], kInner, tc.rows[s]), wq.bytes);
        ggml_tensor* ref = Place(kg::VecQ(c(), tw, q8_in, nullptr, tokens, false));
        kg::SetVecQOneToken(ref);
        Launched(kg::RunVecQ(launch(), ref), "ref_vecq");
        refs.push_back(ref);

        ggml_tensor* sib = Place(kg::VecQ(c(), tw, q8_in, nullptr, tokens, false));
        sibs.push_back(sib);
        const_sibs.push_back(sib);
      }
      ASSERT_TRUE(kg::CheckVecQSiblings(const_sibs).has_value());
      Launched(kg::RunVecQSiblings(launch(), sibs), "fused_vecq_siblings");
      for (std::size_t s = 0; s < sibs.size(); ++s) {
        const auto want = Download<float>(refs[s]);
        const auto got = Download<float>(sibs[s]);
        ASSERT_EQ(got.size(), want.size());
        for (std::size_t i = 0; i < got.size(); ++i) {
          EXPECT_NEAR(got[i], want[i], 1e-4f) << "sib=" << s << " idx=" << i;
        }
      }
    }
  }
  // Rejection checks: single node or mismatched q8_1 input must be refused.
  {
    const auto x_v = Normal(2790U, static_cast<std::size_t>(kInner), 0.5f);
    ggml_tensor* tx0 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kInner, 1), x_v);
    ggml_tensor* tx1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kInner, 1), x_v);
    ggml_tensor* q8_0 = Place(kg::QuantizeQ8(c(), tx0));
    ggml_tensor* q8_1 = Place(kg::QuantizeQ8(c(), tx1));
    const Quantized wq = Quantize(GGML_TYPE_Q4_K, kInner, 128, 2791U);
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_Q4_K, kInner, 128), wq.bytes);
    ggml_tensor* n0 = Place(kg::VecQ(c(), tw, q8_0, nullptr, 1, false));
    ggml_tensor* n1 = Place(kg::VecQ(c(), tw, q8_1, nullptr, 1, false));
    const std::array<const ggml_tensor*, 1> solo = {n0};
    const std::array<const ggml_tensor*, 2> diff_q8 = {n0, n1};
    EXPECT_FALSE(kg::CheckVecQSiblings(solo).has_value());
    EXPECT_FALSE(kg::CheckVecQSiblings(diff_q8).has_value());
  }
}

TEST_F(GgmlExtOpsTest, Int8MmaQ6KQ5KIq4DenseAndTailShapesMatchReference) {
  struct Case {
    ggml_type type;
    std::int64_t k;
    std::int64_t n;
    std::int64_t m;
  };
  const std::array<Case, 13> cases = {{
      {GGML_TYPE_Q2_K, 512, 192, 64},
      {GGML_TYPE_Q2_K, 1024, 133, 137},
      {GGML_TYPE_Q3_K, 512, 192, 4096},
      {GGML_TYPE_Q3_K, 512, 133, 4101},
      {GGML_TYPE_Q6_K, 512, 192, 128},
      {GGML_TYPE_Q6_K, 1024, 133, 137},
      {GGML_TYPE_Q5_K, 512, 192, 128},
      {GGML_TYPE_Q5_K, 1024, 133, 137},
      {GGML_TYPE_IQ4_XS, 512, 192, 128},
      {GGML_TYPE_IQ4_XS, 1024, 133, 137},
      {GGML_TYPE_IQ4_NL, 512, 192, 128},
      {GGML_TYPE_IQ4_NL, 1024, 133, 137},
      {GGML_TYPE_Q4_K, 512, 133, 137},
  }};
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& tc = cases[ci];
    SCOPED_TRACE(std::format("case={} type={} K={} N={} M={}", ci, ggml_type_name(tc.type), tc.k,
                             tc.n, tc.m));
    const Quantized w = Quantize(tc.type, tc.k, tc.n, static_cast<std::uint32_t>(3100 + ci));
    const auto x_v =
        Normal(static_cast<std::uint32_t>(3200 + ci), static_cast<std::size_t>(tc.k * tc.m), 0.5f);
    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), tc.type, tc.k, tc.n), w.bytes);
    ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.k, tc.m), x_v);
    ggml_tensor* prod = Place(ggml_mul_mat(c(), tw, tx));
    Launched(kg::MulMatQ(launch(), prod), "dense int8 mma");

    std::vector<double> want(static_cast<std::size_t>(tc.n * tc.m), 0.0);
    for (std::int64_t col = 0; col < tc.m; ++col) {
      for (std::int64_t row = 0; row < tc.n; ++row) {
        double acc = 0.0;
        for (std::int64_t kk = 0; kk < tc.k; ++kk) {
          acc += w.values[static_cast<std::size_t>(row * tc.k + kk)] *
                 static_cast<double>(x_v[static_cast<std::size_t>(col * tc.k + kk)]);
        }
        want[static_cast<std::size_t>(col * tc.n + row)] = acc;
      }
    }
    ExpectNmse(Download(prod), want, 1e-3, "dense int8 mma");
  }
}

TEST_F(GgmlExtOpsTest, Int8MmaRoutedMoePairGluAndQ8DstMatchReference) {
  struct Case {
    ggml_type type;
    ggml_type down_type;
    kg::PairGluQ8Layout layout;
  };
  const std::array<Case, 9> cases = {{
      {GGML_TYPE_Q2_K, GGML_TYPE_Q2_K, kg::PairGluQ8Layout::kD2S6},
      {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, kg::PairGluQ8Layout::kD4},
      {GGML_TYPE_Q3_K, GGML_TYPE_Q3_K, kg::PairGluQ8Layout::kD4},
      {GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, kg::PairGluQ8Layout::kDS4},
      {GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, kg::PairGluQ8Layout::kDS4},
      {GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, kg::PairGluQ8Layout::kD4},
      {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS, kg::PairGluQ8Layout::kD4},
      {GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, kg::PairGluQ8Layout::kD4},
      {GGML_TYPE_Q4_K, GGML_TYPE_Q2_K, kg::PairGluQ8Layout::kD2S6},
  }};
  constexpr std::int64_t kInner = 512;
  constexpr std::int64_t kInter = 512;
  constexpr std::int64_t kExperts = 16;
  constexpr std::int64_t kUsed = 4;
  constexpr std::int64_t kTokens = kg::kDsv4StagePairMinRows;

  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& tc = cases[ci];
    SCOPED_TRACE(std::format("case={} type={} down={}", ci, ggml_type_name(tc.type),
                             ggml_type_name(tc.down_type)));
    const Quantized w_gate =
        Quantize(tc.type, kInner, kInter * kExperts, static_cast<std::uint32_t>(3300 + ci));
    const Quantized w_up =
        Quantize(tc.type, kInner, kInter * kExperts, static_cast<std::uint32_t>(3400 + ci));
    const Quantized w_down =
        Quantize(tc.down_type, kInter, kInner * kExperts, static_cast<std::uint32_t>(3500 + ci));
    const auto x_v = Normal(static_cast<std::uint32_t>(3600 + ci),
                            static_cast<std::size_t>(kInner * kTokens), 0.5f);
    std::vector<std::int32_t> ids_v;
    ids_v.reserve(static_cast<std::size_t>(kUsed * kTokens));
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t u = 0; u < kUsed; ++u) {
        ids_v.push_back(static_cast<std::int32_t>((t * 3 + u * 5) % kExperts));
      }
    }
    ggml_tensor* tw_gate =
        Place(ggml_new_tensor_3d(c(), tc.type, kInner, kInter, kExperts), w_gate.bytes);
    ggml_tensor* tw_up =
        Place(ggml_new_tensor_3d(c(), tc.type, kInner, kInter, kExperts), w_up.bytes);
    ggml_tensor* tw_down =
        Place(ggml_new_tensor_3d(c(), tc.down_type, kInter, kInner, kExperts), w_down.bytes);
    ggml_tensor* tx = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, 1, kTokens), x_v);
    ggml_tensor* tids = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids_v);

    ggml_tensor* gate = Place(ggml_mul_mat_id(c(), tw_gate, tx, tids));
    ggml_tensor* up = Place(ggml_mul_mat_id(c(), tw_up, tx, tids));
    ggml_tensor* glu = Place(ggml_swiglu_split(c(), gate, up));
    ggml_tensor* down = Place(ggml_mul_mat_id(c(), tw_down, glu, tids));

    if (!kg::MulMatIdQPairGluSupported(launch(), up, gate)) {
      GTEST_SKIP() << "MulMatIdQPairGluSupported is GB10-only";
    }
    Launched(kg::MulMatIdQPair(launch(), gate, up, true), "ref pair");
    Launched(kg::SwiGlu(launch(), glu), "ref swiglu");
    Launched(kg::MulMatIdQCompact(launch(), down), "ref compact down");
    const auto to_dbl = [](const std::vector<float>& v) {
      return std::vector<double>(v.begin(), v.end());
    };
    const auto want_glu = to_dbl(Download(glu));
    const auto want_down = to_dbl(Download(down));

    Launched(kg::MulMatIdQPairGlu(launch(), up, gate, glu), "fused pair glu");
    ExpectNmse(Download(glu), want_glu, 1e-5, "fused pair glu");

    Launched(kg::MulMatIdQPairGluQ8(launch(), up, gate, glu, tc.layout), "fused pair glu q8");
    Launched(kg::MulMatIdQCompactPrequant(launch(), down), "prequant down");
    ExpectNmse(Download(down), want_down, 1e-4, "prequant down");
  }
}

TEST_F(GgmlExtOpsTest, MulMatIdQBf16DownAndPairGluQ8MatchReference) {
  struct Case {
    ggml_type type;
    ggml_type down_type;
    kg::PairGluQ8Layout layout;
    std::int64_t inter;
  };
  const std::array<Case, 3> cases{{
      {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, kg::PairGluQ8Layout::kD4, 256},
      {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, kg::PairGluQ8Layout::kDS4, 256},
      {GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL, kg::PairGluQ8Layout::kD4, 384},
  }};
  constexpr std::int64_t kInner = 512;
  constexpr std::int64_t kExperts = 16;
  constexpr std::int64_t kUsed = 4;
  constexpr std::int64_t kTokens = 256;
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& tc = cases[ci];
    SCOPED_TRACE(std::format("case={} type={} down={} inter={}", ci, ggml_type_name(tc.type),
                             ggml_type_name(tc.down_type), tc.inter));
    const Quantized w_gate =
        Quantize(tc.type, kInner, tc.inter * kExperts, static_cast<std::uint32_t>(3800 + ci));
    const Quantized w_up =
        Quantize(tc.type, kInner, tc.inter * kExperts, static_cast<std::uint32_t>(3900 + ci));
    const Quantized w_down =
        Quantize(tc.down_type, tc.inter, kInner * kExperts, static_cast<std::uint32_t>(4000 + ci));
    const auto x_v = Normal(static_cast<std::uint32_t>(4100 + ci),
                            static_cast<std::size_t>(kInner * kTokens), 0.5f);
    std::vector<std::int32_t> ids_v;
    ids_v.reserve(static_cast<std::size_t>(kUsed * kTokens));
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t u = 0; u < kUsed; ++u) {
        ids_v.push_back(static_cast<std::int32_t>((t * 3 + u * 5) % kExperts));
      }
    }
    ggml_tensor* tw_gate =
        Place(ggml_new_tensor_3d(c(), tc.type, kInner, tc.inter, kExperts), w_gate.bytes);
    ggml_tensor* tw_up =
        Place(ggml_new_tensor_3d(c(), tc.type, kInner, tc.inter, kExperts), w_up.bytes);
    ggml_tensor* tw_down =
        Place(ggml_new_tensor_3d(c(), tc.down_type, tc.inter, kInner, kExperts), w_down.bytes);
    if (tc.inter % 512 != 0) {
      kg::MarkRowPaddingReadable(tw_down);
    }
    ggml_tensor* tx = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, 1, kTokens), x_v);
    ggml_tensor* tids = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids_v);

    ggml_tensor* gate = Place(ggml_mul_mat_id(c(), tw_gate, tx, tids));
    ggml_tensor* up = Place(ggml_mul_mat_id(c(), tw_up, tx, tids));
    ggml_tensor* glu = Place(ggml_swiglu_split(c(), gate, up));
    ggml_tensor* down_f32 = Place(ggml_mul_mat_id(c(), tw_down, glu, tids));
    ggml_tensor* down_bf16 = ggml_mul_mat_id(c(), tw_down, glu, tids);
    down_bf16->type = GGML_TYPE_BF16;
    down_bf16->nb[0] = sizeof(ggml_bf16_t);
    down_bf16->nb[1] = down_bf16->nb[0] * static_cast<std::size_t>(down_bf16->ne[0]);
    down_bf16->nb[2] = down_bf16->nb[1] * static_cast<std::size_t>(down_bf16->ne[1]);
    down_bf16->nb[3] = down_bf16->nb[2] * static_cast<std::size_t>(down_bf16->ne[2]);
    down_bf16 = Place(down_bf16);

    if (!kg::MulMatIdQPairGluSupported(launch(), up, gate)) {
      GTEST_SKIP() << "MulMatIdQPairGluSupported is GB10-only";
    }
    Launched(kg::MulMatIdQPair(launch(), gate, up, true), "ref pair");
    Launched(kg::SwiGlu(launch(), glu), "ref swiglu");
    Launched(kg::MulMatIdQCompact(launch(), down_f32), "ref compact f32 down");
    const auto want_down = Download(down_f32);
    const std::vector<double> want_down_d(want_down.begin(), want_down.end());

    Launched(kg::MulMatIdQCompact(launch(), down_bf16), "compact bf16 down");
    const auto got_bf16_compact = Download<ggml_bf16_t>(down_bf16);
    std::vector<float> got_compact_f32(got_bf16_compact.size());
    for (std::size_t i = 0; i < got_bf16_compact.size(); ++i) {
      got_compact_f32[i] = ggml_bf16_to_fp32(got_bf16_compact[i]);
    }
    ExpectNmse(got_compact_f32, want_down_d, 1e-4, "compact bf16 down");

    ASSERT_TRUE(kg::MulMatIdQCompactPrequantFits(down_bf16, glu));
    Launched(kg::MulMatIdQPairGluQ8(launch(), up, gate, glu, tc.layout), "fused pair glu q8");
    Launched(kg::MulMatIdQCompactPrequant(launch(), down_bf16), "prequant bf16 down");
    const auto got_bf16_prequant = Download<ggml_bf16_t>(down_bf16);
    std::vector<float> got_prequant_f32(got_bf16_prequant.size());
    for (std::size_t i = 0; i < got_bf16_prequant.size(); ++i) {
      got_prequant_f32[i] = ggml_bf16_to_fp32(got_bf16_prequant[i]);
    }
    ExpectNmse(got_prequant_f32, want_down_d, 1e-4, "prequant bf16 down");
  }
}

TEST_F(GgmlExtOpsTest, RmsNormMulQ8AndAddRmsNormMulQ8MatchSeparate) {
  struct Shape {
    std::int64_t width;
    std::int64_t rows;
  };
  const std::array<Shape, 5> shapes = {{{96, 3}, {256, 3}, {2048, 4}, {5120, 5}, {9216, 2}}};
  for (const auto& sh : shapes) {
    SCOPED_TRACE(std::format("width={} rows={}", sh.width, sh.rows));
    const auto a_v = Normal(3701, static_cast<std::size_t>(sh.width * sh.rows), 0.7f);
    const auto b_v = Normal(3702, static_cast<std::size_t>(sh.width * sh.rows), 0.7f);
    const auto w_v = Normal(3703, static_cast<std::size_t>(sh.width), 0.5f);

    ggml_tensor* ta = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, sh.width, sh.rows), a_v);
    ggml_tensor* tb = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, sh.width, sh.rows), b_v);
    ggml_tensor* tw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, sh.width), w_v);

    // 1. RmsNormMulQ8 (write_mul = true and false)
    ggml_tensor* ref_norm = Place(ggml_rms_norm(c(), ta, 1e-5f));
    ggml_tensor* ref_mul = Place(ggml_mul(c(), ref_norm, tw));
    ggml_tensor* ref_q8 = Place(kg::QuantizeQ8(c(), ref_mul));
    Launched(kg::RmsNormMul(launch(), ref_norm, ref_mul), "ref rms_norm_mul");
    Launched(kg::RunQuantizeQ8(launch(), ref_q8), "ref quantize_q8");
    const auto to_dbl = [](const std::vector<float>& v) {
      return std::vector<double>(v.begin(), v.end());
    };
    const auto want_mul = to_dbl(Download(ref_mul));
    const auto want_q8 = Download<std::uint8_t>(ref_q8);

    for (const bool write_mul : {true, false}) {
      ggml_tensor* f_norm = Place(ggml_rms_norm(c(), ta, 1e-5f));
      ggml_tensor* f_mul = Place(ggml_mul(c(), f_norm, tw));
      ggml_tensor* f_q8 = Place(kg::QuantizeQ8(c(), f_mul));
      ASSERT_TRUE(kg::RmsNormMulQ8Pairs(f_norm, f_mul, f_q8));
      ASSERT_TRUE(kg::CheckRmsNormMulQ8(f_norm, f_mul, f_q8));
      Launched(kg::RunRmsNormMulQ8(launch(), f_norm, f_mul, f_q8, write_mul), "rms_norm_mul_q8");
      if (write_mul) {
        ExpectNmse(Download(f_mul), want_mul, 1e-10, "rms_norm_mul_q8 f32");
      }
      const auto got_q8 = Download<std::uint8_t>(f_q8);
      ASSERT_EQ(got_q8.size(), want_q8.size());
      // Verify dequantized Q8_1 values match ref_q8 tightly (within 1 ULP of rounding).
      std::size_t byte_diffs = 0;
      for (std::size_t i = 0; i < got_q8.size(); ++i) {
        if (got_q8[i] != want_q8[i]) ++byte_diffs;
      }
      EXPECT_LE(byte_diffs, static_cast<std::size_t>(sh.rows * 4));
    }

    // 2. AddRmsNormMulQ8 (write_mul = true and false)
    ggml_tensor* ref_add = Place(ggml_add(c(), ta, tb));
    ggml_tensor* ref_anorm = Place(ggml_rms_norm(c(), ref_add, 1e-5f));
    ggml_tensor* ref_amul = Place(ggml_mul(c(), ref_anorm, tw));
    ggml_tensor* ref_aq8 = Place(kg::QuantizeQ8(c(), ref_amul));
    Launched(kg::Add(launch(), ref_add), "ref add");
    Launched(kg::RmsNormMul(launch(), ref_anorm, ref_amul), "ref add_rms_norm_mul");
    Launched(kg::RunQuantizeQ8(launch(), ref_aq8), "ref add_q8");
    const auto want_add = to_dbl(Download(ref_add));
    const auto want_amul = to_dbl(Download(ref_amul));
    const auto want_aq8 = Download<std::uint8_t>(ref_aq8);

    for (const bool write_mul : {true, false}) {
      ggml_tensor* f_add = Place(ggml_add(c(), ta, tb));
      ggml_tensor* f_norm = Place(ggml_rms_norm(c(), f_add, 1e-5f));
      ggml_tensor* f_mul = Place(ggml_mul(c(), f_norm, tw));
      ggml_tensor* f_q8 = Place(kg::QuantizeQ8(c(), f_mul));
      ASSERT_TRUE(kg::AddRmsNormMulQ8Pairs(f_add, f_norm, f_mul, f_q8));
      ASSERT_TRUE(kg::CheckAddRmsNormMulQ8(f_add, f_norm, f_mul, f_q8));
      Launched(kg::RunAddRmsNormMulQ8(launch(), f_add, f_norm, f_mul, f_q8, write_mul),
               "add_rms_norm_mul_q8");
      ExpectNmse(Download(f_add), want_add, 1e-12, "add_rms_norm_mul_q8 add");
      if (write_mul) {
        ExpectNmse(Download(f_mul), want_amul, 1e-10, "add_rms_norm_mul_q8 mul");
      }
      const auto got_aq8 = Download<std::uint8_t>(f_q8);
      ASSERT_EQ(got_aq8.size(), want_aq8.size());
      std::size_t byte_diffs = 0;
      for (std::size_t i = 0; i < got_aq8.size(); ++i) {
        if (got_aq8[i] != want_aq8[i]) ++byte_diffs;
      }
      EXPECT_LE(byte_diffs, static_cast<std::size_t>(sh.rows * 4));
    }
  }
}

namespace {

double DecodeE2m1(std::uint8_t nibble) {
  static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  const double v = kMag[nibble & 7U];
  return (nibble & 8U) != 0 ? -v : v;
}

double DecodeUe4m3(std::uint8_t byte) {
  const int sign = (byte & 0x80U) != 0 ? -1 : 1;
  const int exp = (byte >> 3U) & 0xFU;
  const int man = byte & 0x7U;
  if (exp == 0) {
    return static_cast<double>(sign) * std::ldexp(static_cast<double>(man) / 8.0, -6);
  }
  return static_cast<double>(sign) * std::ldexp(1.0 + (static_cast<double>(man) / 8.0), exp - 7);
}

std::size_t PaddedScaleRows(std::size_t rows) { return (rows + 127U) / 128U * 128U; }

}  // namespace

TEST_F(GgmlExtOpsTest, Nvfp4GroupedMmaAccuracyAndEdgeCases) {
  int major = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  if (major < 12) {
    GTEST_SKIP() << "NVFP4 grouped MMA requires Blackwell sm_120+ (device major=" << major << ")";
  }
  namespace moe = llmp::kernels::ggml::moe;
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);

  struct Case {
    const char* name;
    int groups;
    int n;
    int k;
    std::vector<int> m_counts;
    int force_bm;
    int force_bn;
    moe::Nvfp4OutputDtype dtype;
    bool separate_scales;
  };

  // Build odd-m_e and empty-expert cases across E=128 and E=512.
  std::vector<int> odd_m = {0, 1, 3, 0, 7, 16, 17, 0, 33, 64, 0, 129};
  std::vector<int> e128_m(128, 0);
  for (int e = 0; e < 128; ++e) {
    if (e % 3 != 0) e128_m[static_cast<std::size_t>(e)] = (e % 19) + 1;
  }
  std::vector<int> e512_m(512, 0);
  for (int e = 0; e < 512; ++e) {
    if (e % 7 == 0) e512_m[static_cast<std::size_t>(e)] = (e % 11) + 1;
  }

  const std::vector<Case> cases = {
      {"odd_m_bm16_bn128_bf16", static_cast<int>(odd_m.size()), 192, 320, odd_m, 16, 128,
       moe::Nvfp4OutputDtype::kBf16, false},
      {"odd_m_bm32_bn128_f32", static_cast<int>(odd_m.size()), 704, 704, odd_m, 32, 128,
       moe::Nvfp4OutputDtype::kF32, true},
      {"odd_m_bm16_bn64_bf16", static_cast<int>(odd_m.size()), 640, 640, odd_m, 16, 64,
       moe::Nvfp4OutputDtype::kBf16, false},
      {"odd_m_bm8_bn128_f32", static_cast<int>(odd_m.size()), 256, 192, odd_m, 8, 128,
       moe::Nvfp4OutputDtype::kF32, false},
      {"e128_sparse_auto", 128, 256, 256, e128_m, 0, 0, moe::Nvfp4OutputDtype::kBf16, false},
      {"e512_sparse_auto", 512, 128, 256, e512_m, 0, 0, moe::Nvfp4OutputDtype::kBf16, true},
      {"deep_k2816_bm16", static_cast<int>(odd_m.size()), 256, 2816, odd_m, 16, 128,
       moe::Nvfp4OutputDtype::kBf16, false},
  };

  std::mt19937 rng(20261202U);
  for (const Case& tc : cases) {
    SCOPED_TRACE(tc.name);
    std::vector<std::int32_t> offsets(static_cast<std::size_t>(tc.groups + 1), 0);
    for (int e = 0; e < tc.groups; ++e) {
      offsets[static_cast<std::size_t>(e + 1)] =
          offsets[static_cast<std::size_t>(e)] + tc.m_counts[static_cast<std::size_t>(e)];
    }
    const int slots = offsets.back();
    const std::size_t k_blocks = static_cast<std::size_t>(tc.k / 16);
    const std::size_t a_code_bytes = static_cast<std::size_t>(slots) * static_cast<std::size_t>(tc.k / 2);
    const std::size_t a_scale_bytes = static_cast<std::size_t>(slots) * k_blocks;
    std::vector<std::uint8_t> a_codes(a_code_bytes);
    std::vector<std::uint8_t> a_scales(a_scale_bytes);
    for (auto& b : a_codes) b = static_cast<std::uint8_t>(rng() & 0xFFU);
    for (auto& s : a_scales) s = static_cast<std::uint8_t>(0x20U + (rng() % 0x28U));  // positive finite ue4m3

    const std::size_t w_codes_per_e = static_cast<std::size_t>(tc.n) * static_cast<std::size_t>(tc.k / 2);
    const std::size_t w_scales_per_e = PaddedScaleRows(static_cast<std::size_t>(tc.n)) * k_blocks;
    const std::size_t w_stride = tc.separate_scales ? w_codes_per_e : (w_codes_per_e + w_scales_per_e);
    std::vector<std::uint8_t> w_slab(static_cast<std::size_t>(tc.groups) * w_stride, 0);
    std::vector<std::uint8_t> w_sep_scales(
        tc.separate_scales ? (static_cast<std::size_t>(tc.groups) * w_scales_per_e) : 0U, 0);
    for (int e = 0; e < tc.groups; ++e) {
      auto* wc = w_slab.data() + (static_cast<std::size_t>(e) * w_stride);
      auto* ws = tc.separate_scales
                     ? (w_sep_scales.data() + (static_cast<std::size_t>(e) * w_scales_per_e))
                     : (wc + w_codes_per_e);
      for (std::size_t i = 0; i < w_codes_per_e; ++i) wc[i] = static_cast<std::uint8_t>(rng() & 0xFFU);
      for (int row = 0; row < tc.n; ++row) {
        for (std::size_t b = 0; b < k_blocks; ++b) {
          ws[moe::SfOffset(static_cast<std::uint64_t>(row), b, k_blocks)] =
              static_cast<std::uint8_t>(0x20U + (rng() % 0x28U));
        }
      }
    }

    const std::size_t out_elem_bytes = tc.dtype == moe::Nvfp4OutputDtype::kF32 ? 4U : 2U;
    const std::size_t out_bytes =
        static_cast<std::size_t>(slots) * static_cast<std::size_t>(tc.n) * out_elem_bytes;
    const std::size_t scratch_bytes = moe::Nvfp4GroupedGemmScratch(tc.groups, slots);

    std::int32_t* d_offsets = nullptr;
    std::uint8_t* d_a = nullptr;
    std::uint8_t* d_as = nullptr;
    std::uint8_t* d_w = nullptr;
    std::uint8_t* d_ws = nullptr;
    std::uint8_t* d_out = nullptr;
    std::uint8_t* d_scratch = nullptr;
    ASSERT_EQ(cudaMalloc(&d_offsets, offsets.size() * sizeof(std::int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_a, a_codes.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_as, a_scales.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_w, w_slab.size()), cudaSuccess);
    if (tc.separate_scales) ASSERT_EQ(cudaMalloc(&d_ws, w_sep_scales.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out, out_bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_scratch, scratch_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_a, a_codes.data(), a_codes.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_as, a_scales.data(), a_scales.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w, w_slab.data(), w_slab.size(), cudaMemcpyHostToDevice), cudaSuccess);
    if (tc.separate_scales) {
      ASSERT_EQ(cudaMemcpy(d_ws, w_sep_scales.data(), w_sep_scales.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    ASSERT_EQ(cudaMemset(d_out, 0xA5, out_bytes), cudaSuccess);

    const moe::Nvfp4GroupedGemm args{
        .groups = tc.groups,
        .slots = slots,
        .n = tc.n,
        .k = tc.k,
        .offsets = d_offsets,
        .a = d_a,
        .a_scales = d_as,
        .weights = d_w,
        .expert_stride = w_stride,
        .codes_offset = 0,
        .scales_offset = tc.separate_scales ? 0ULL : static_cast<std::uint64_t>(w_codes_per_e),
        .b_scales = d_ws,
        .b_scales_stride = tc.separate_scales ? w_scales_per_e : 0ULL,
        .d = d_out,
        .out_dtype = tc.dtype,
        .scratch = d_scratch,
        .force_bm = tc.force_bm,
        .force_bn = tc.force_bn};
    ASSERT_EQ(moe::RunNvfp4GroupedGemm(args, sms, nullptr), 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::uint8_t> out_h(out_bytes);
    ASSERT_EQ(cudaMemcpy(out_h.data(), d_out, out_bytes, cudaMemcpyDeviceToHost), cudaSuccess);

    // Verify sampled rows across every non-empty expert against exact FP64 dot product.
    double worst = 0.0;
    for (int e = 0; e < tc.groups; ++e) {
      const int r0 = offsets[static_cast<std::size_t>(e)];
      const int r1 = offsets[static_cast<std::size_t>(e + 1)];
      if (r0 == r1) continue;
      const auto* wc = w_slab.data() + (static_cast<std::size_t>(e) * w_stride);
      const auto* ws = tc.separate_scales
                           ? (w_sep_scales.data() + (static_cast<std::size_t>(e) * w_scales_per_e))
                           : (wc + w_codes_per_e);
      const int step_r = std::max(1, (r1 - r0) / 3);
      for (int r = r0; r < r1; r += step_r) {
        std::vector<double> av(static_cast<std::size_t>(tc.k));
        for (int i = 0; i < tc.k; ++i) {
          const std::uint8_t byte =
              a_codes[(static_cast<std::size_t>(r) * static_cast<std::size_t>(tc.k / 2)) +
                      static_cast<std::size_t>(i / 2)];
          const std::uint8_t nib = (i & 1) == 0 ? (byte & 0xFU) : (byte >> 4U);
          av[static_cast<std::size_t>(i)] =
              DecodeE2m1(nib) *
              DecodeUe4m3(a_scales[(static_cast<std::size_t>(r) * k_blocks) +
                                   static_cast<std::size_t>(i / 16)]);
        }
        const int step_n = std::max(1, tc.n / 13);
        for (int col = 0; col < tc.n; col += step_n) {
          double sum = 0.0;
          double mag = 0.0;
          for (int i = 0; i < tc.k; ++i) {
            const std::uint8_t byte =
                wc[(static_cast<std::size_t>(col) * static_cast<std::size_t>(tc.k / 2)) +
                   static_cast<std::size_t>(i / 2)];
            const std::uint8_t nib = (i & 1) == 0 ? (byte & 0xFU) : (byte >> 4U);
            const double wv =
                DecodeE2m1(nib) *
                DecodeUe4m3(ws[moe::SfOffset(static_cast<std::uint64_t>(col),
                                             static_cast<std::uint64_t>(i / 16), k_blocks)]);
            const double term = av[static_cast<std::size_t>(i)] * wv;
            sum += term;
            mag += std::abs(term);
          }
          double got = 0.0;
          if (tc.dtype == moe::Nvfp4OutputDtype::kF32) {
            float fv = 0.0f;
            std::memcpy(&fv,
                        out_h.data() + ((static_cast<std::size_t>(r) * static_cast<std::size_t>(tc.n) +
                                         static_cast<std::size_t>(col)) *
                                        4U),
                        4U);
            got = static_cast<double>(fv);
          } else {
            std::uint16_t bits = 0;
            std::memcpy(&bits,
                        out_h.data() + ((static_cast<std::size_t>(r) * static_cast<std::size_t>(tc.n) +
                                         static_cast<std::size_t>(col)) *
                                        2U),
                        2U);
            got = static_cast<double>(std::bit_cast<float>(std::uint32_t{bits} << 16U));
          }
          ASSERT_TRUE(std::isfinite(got)) << tc.name << " r=" << r << " col=" << col;
          const double tol =
              tc.dtype == moe::Nvfp4OutputDtype::kF32
                  ? ((std::abs(sum) * 1e-5) + (mag * 1e-6) + 1e-6)
                  : ((std::abs(sum) * 0x1p-7) + (mag * 1e-6) + 1e-5);
          worst = std::max(worst, std::abs(got - sum) / tol);
        }
      }
    }
    EXPECT_LE(worst, 1.0) << tc.name << " worst normalized error=" << worst;

    cudaFree(d_offsets);
    cudaFree(d_a);
    cudaFree(d_as);
    cudaFree(d_w);
    if (d_ws != nullptr) cudaFree(d_ws);
    cudaFree(d_out);
    cudaFree(d_scratch);
  }
}

TEST_F(GgmlExtOpsTest, Nvfp4GroupedMmaFusedGluQuantMatchesReference) {
  int major = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  if (major < 12) {
    GTEST_SKIP() << "NVFP4 grouped MMA requires Blackwell sm_120+";
  }
  namespace moe = llmp::kernels::ggml::moe;
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);

  struct GluCase {
    const char* name;
    moe::Nvfp4GluKind kind;
    int ffn;
    int k;
    float gate_cap;
    float up_cap;
    bool weighted;
  };
  const std::vector<GluCase> cases = {
      {"swiglu_f640_k320", moe::Nvfp4GluKind::kSwiGlu, 640, 320, 0.0f, 0.0f, false},
      {"swiglu_f640_k320_weighted", moe::Nvfp4GluKind::kSwiGlu, 640, 320, 0.0f, 0.0f, true},
      {"geglu_f704_k256", moe::Nvfp4GluKind::kGeGluTanh, 704, 256, 0.0f, 0.0f, false},
      {"geglu_f704_k256_weighted", moe::Nvfp4GluKind::kGeGluTanh, 704, 256, 0.0f, 0.0f, true},
      {"softcap_f640_k256", moe::Nvfp4GluKind::kSwiGlu, 640, 256, 7.0f, 7.0f, false},
      {"softcap_f640_k256_weighted", moe::Nvfp4GluKind::kSwiGlu, 640, 256, 7.0f, 7.0f, true},
      {"relu2_f704_k320", moe::Nvfp4GluKind::kRelu2, 704, 320, 0.0f, 0.0f, false},
      {"relu2_f704_k320_weighted", moe::Nvfp4GluKind::kRelu2, 704, 320, 0.0f, 0.0f, true},
  };
  const std::vector<int> m_counts_small = {0, 1, 3, 7, 16, 17, 0, 33};
  const std::vector<int> m_counts_big = {0, 65, 97, 33};  // avg_m = 49 > 48 -> exercises kBM=32
  std::mt19937 rng(20261203U);
  for (const bool big_m : {false, true}) {
    const std::vector<int>& m_counts = big_m ? m_counts_big : m_counts_small;
    const int groups = static_cast<int>(m_counts.size());
    std::vector<std::int32_t> offsets(static_cast<std::size_t>(groups + 1), 0);
    for (int e = 0; e < groups; ++e) {
      offsets[static_cast<std::size_t>(e + 1)] =
          offsets[static_cast<std::size_t>(e)] + m_counts[static_cast<std::size_t>(e)];
    }
    const int slots = offsets.back();
    constexpr int kUsed = 4;
    const int tokens = (slots + kUsed - 1) / kUsed;
    std::vector<std::int32_t> token_of_row(static_cast<std::size_t>(slots), 0);
    std::vector<std::int32_t> position_of_slot(static_cast<std::size_t>(tokens * kUsed), -1);
    std::vector<float> slot_weights_h(static_cast<std::size_t>(tokens * kUsed), 0.0f);
    std::vector<float> row_slot_weight(static_cast<std::size_t>(slots), 1.0f);
    for (int r = 0; r < slots; ++r) {
      // Non-trivial bijection between sorted rows and (token, slot) pairs.
      // gcd(23, 77) = 1 and gcd(23, 195) = 1, so this is a bijection for both sizes.
      const int perm = (r * 23 + 7) % slots;
      const int t = perm / kUsed;
      const int j = perm % kUsed;
      token_of_row[static_cast<std::size_t>(r)] = t;
      position_of_slot[static_cast<std::size_t>(perm)] = r;
      const float w = 0.35f + (0.17f * static_cast<float>((t + (3 * j)) % 7));
      slot_weights_h[static_cast<std::size_t>(perm)] = w;
      row_slot_weight[static_cast<std::size_t>(r)] = w;
    }

    for (const GluCase& tc : cases) {
      if (big_m && tc.weighted) continue;  // weighted already covered across all 4 kinds in small_m
      SCOPED_TRACE(std::string(tc.name) + (big_m ? "_bm32" : "_bm16"));
    const bool gated = tc.kind != moe::Nvfp4GluKind::kRelu2;
    const int n_rows = gated ? (2 * tc.ffn) : tc.ffn;
    const std::size_t k_blocks = static_cast<std::size_t>(tc.k / 16);
    const std::size_t f_blocks = static_cast<std::size_t>(tc.ffn / 16);
    std::vector<std::uint8_t> a_codes(static_cast<std::size_t>(slots) * static_cast<std::size_t>(tc.k / 2));
    std::vector<std::uint8_t> a_scales(static_cast<std::size_t>(slots) * k_blocks);
    std::vector<float> in_row_scales(static_cast<std::size_t>(slots));
    std::vector<float> gate_scales(static_cast<std::size_t>(groups));
    std::vector<float> up_scales(static_cast<std::size_t>(groups));
    for (auto& b : a_codes) b = static_cast<std::uint8_t>(rng() & 0xFFU);
    for (auto& s : a_scales) s = static_cast<std::uint8_t>(0x24U + (rng() % 0x18U));
    for (int r = 0; r < slots; ++r) {
      in_row_scales[static_cast<std::size_t>(r)] = 0.02f + (0.001f * static_cast<float>(r % 11));
    }
    for (int e = 0; e < groups; ++e) {
      gate_scales[static_cast<std::size_t>(e)] = 0.08f + (0.005f * static_cast<float>(e));
      up_scales[static_cast<std::size_t>(e)] = 0.09f - (0.004f * static_cast<float>(e));
    }

    const std::size_t w_codes_per_e = static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(tc.k / 2);
    const std::size_t w_scales_per_e = PaddedScaleRows(static_cast<std::size_t>(n_rows)) * k_blocks;
    const std::size_t w_stride = w_codes_per_e + w_scales_per_e;
    std::vector<std::uint8_t> w_slab(static_cast<std::size_t>(groups) * w_stride, 0);
    for (int e = 0; e < groups; ++e) {
      auto* wc = w_slab.data() + (static_cast<std::size_t>(e) * w_stride);
      auto* ws = wc + w_codes_per_e;
      for (std::size_t i = 0; i < w_codes_per_e; ++i) wc[i] = static_cast<std::uint8_t>(rng() & 0xFFU);
      for (int row = 0; row < n_rows; ++row) {
        for (std::size_t b = 0; b < k_blocks; ++b) {
          ws[moe::SfOffset(static_cast<std::uint64_t>(row), b, k_blocks)] =
              static_cast<std::uint8_t>(0x24U + (rng() % 0x18U));
        }
      }
    }

    const std::size_t out_code_bytes =
        static_cast<std::size_t>(slots) * static_cast<std::size_t>(tc.ffn / 2);
    const std::size_t out_scale_bytes = static_cast<std::size_t>(slots) * f_blocks;
    const std::size_t scratch_bytes =
        moe::Nvfp4GroupedGemmGluQuantScratch(groups, slots, tc.ffn, sms);

    std::int32_t* d_offsets = nullptr;
    std::int32_t* d_token = nullptr;
    std::int32_t* d_position = nullptr;
    float* d_slot_weights = nullptr;
    std::uint8_t* d_a = nullptr;
    std::uint8_t* d_as = nullptr;
    float* d_in_rs = nullptr;
    std::uint8_t* d_w = nullptr;
    float* d_gs = nullptr;
    float* d_us = nullptr;
    std::uint8_t* d_oc = nullptr;
    std::uint8_t* d_os = nullptr;
    float* d_ors = nullptr;
    std::uint8_t* d_scratch = nullptr;
    ASSERT_EQ(cudaMalloc(&d_offsets, offsets.size() * sizeof(std::int32_t)), cudaSuccess);
    if (tc.weighted) {
      ASSERT_EQ(cudaMalloc(&d_token, token_of_row.size() * sizeof(std::int32_t)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_position, position_of_slot.size() * sizeof(std::int32_t)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_slot_weights, slot_weights_h.size() * sizeof(float)), cudaSuccess);
    }
    ASSERT_EQ(cudaMalloc(&d_a, a_codes.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_as, a_scales.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_in_rs, in_row_scales.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_w, w_slab.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_gs, gate_scales.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_us, up_scales.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_oc, out_code_bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_os, out_scale_bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ors, static_cast<std::size_t>(slots) * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_scratch, scratch_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    if (tc.weighted) {
      ASSERT_EQ(cudaMemcpy(d_token, token_of_row.data(),
                           token_of_row.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_position, position_of_slot.data(),
                           position_of_slot.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_slot_weights, slot_weights_h.data(),
                           slot_weights_h.size() * sizeof(float), cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    ASSERT_EQ(cudaMemcpy(d_a, a_codes.data(), a_codes.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_as, a_scales.data(), a_scales.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_in_rs, in_row_scales.data(), in_row_scales.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w, w_slab.data(), w_slab.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gs, gate_scales.data(), gate_scales.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_us, up_scales.data(), up_scales.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    const moe::Nvfp4GroupedGemmGluQuant args{
        .groups = groups,
        .slots = slots,
        .ffn = tc.ffn,
        .k = tc.k,
        .offsets = d_offsets,
        .token = d_token,
        .position = d_position,
        .used = tc.weighted ? kUsed : 0,
        .a = d_a,
        .a_scales = d_as,
        .in_row_scales = d_in_rs,
        .weights = d_w,
        .expert_stride = w_stride,
        .codes_offset = 0,
        .scales_offset = static_cast<std::uint64_t>(w_codes_per_e),
        .gate_scale = gated ? d_gs : nullptr,
        .up_scale = d_us,
        .slot_weights = d_slot_weights,
        .gate_cap = tc.gate_cap,
        .up_cap = tc.up_cap,
        .glu_kind = tc.kind,
        .out_codes = d_oc,
        .out_scales = d_os,
        .out_row_scales = d_ors,
        .scratch = d_scratch};
    ASSERT_EQ(moe::RunNvfp4GroupedGemmGluQuant(args, sms, nullptr), 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::uint8_t> oc_h(out_code_bytes);
    std::vector<std::uint8_t> os_h(out_scale_bytes);
    std::vector<float> ors_h(static_cast<std::size_t>(slots));
    ASSERT_EQ(cudaMemcpy(oc_h.data(), d_oc, out_code_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(os_h.data(), d_os, out_scale_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(ors_h.data(), d_ors, static_cast<std::size_t>(slots) * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    // Compare dequantized output against exact FP64 GLU reference (NMSE <= 2e-2 for FP4 quant).
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (int e = 0; e < groups; ++e) {
      const int r0 = offsets[static_cast<std::size_t>(e)];
      const int r1 = offsets[static_cast<std::size_t>(e + 1)];
      if (r0 == r1) continue;
      const auto* wc = w_slab.data() + (static_cast<std::size_t>(e) * w_stride);
      const auto* ws = wc + w_codes_per_e;
      for (int r = r0; r < r1; r += std::max(1, (r1 - r0) / 2)) {
        std::vector<double> av(static_cast<std::size_t>(tc.k));
        for (int i = 0; i < tc.k; ++i) {
          const std::uint8_t byte =
              a_codes[(static_cast<std::size_t>(r) * static_cast<std::size_t>(tc.k / 2)) +
                      static_cast<std::size_t>(i / 2)];
          const std::uint8_t nib = (i & 1) == 0 ? (byte & 0xFU) : (byte >> 4U);
          av[static_cast<std::size_t>(i)] =
              DecodeE2m1(nib) *
              DecodeUe4m3(a_scales[(static_cast<std::size_t>(r) * k_blocks) +
                                   static_cast<std::size_t>(i / 16)]);
        }
        const double g_in = static_cast<double>(in_row_scales[static_cast<std::size_t>(r)]) *
                            (tc.weighted ? static_cast<double>(row_slot_weight[static_cast<std::size_t>(r)])
                                         : 1.0);
        const double gs_e = static_cast<double>(gate_scales[static_cast<std::size_t>(e)]);
        const double us_e = static_cast<double>(up_scales[static_cast<std::size_t>(e)]);
        const double rs = static_cast<double>(ors_h[static_cast<std::size_t>(r)]);
        for (int col = 0; col < tc.ffn; col += 7) {
          auto dot_row = [&](int w_row) {
            double s = 0.0;
            for (int i = 0; i < tc.k; ++i) {
              const std::uint8_t byte =
                  wc[(static_cast<std::size_t>(w_row) * static_cast<std::size_t>(tc.k / 2)) +
                     static_cast<std::size_t>(i / 2)];
              const std::uint8_t nib = (i & 1) == 0 ? (byte & 0xFU) : (byte >> 4U);
              const double wv =
                  DecodeE2m1(nib) *
                  DecodeUe4m3(ws[moe::SfOffset(static_cast<std::uint64_t>(w_row),
                                               static_cast<std::uint64_t>(i / 16), k_blocks)]);
              s += av[static_cast<std::size_t>(i)] * wv;
            }
            return s;
          };
          double want = 0.0;
          if (!gated) {
            const double u = std::max(dot_row(col) * g_in * us_e, 0.0);
            want = u * u;
          } else {
            const double gval = dot_row(col) * g_in * gs_e;
            const double uval = dot_row(tc.ffn + col) * g_in * us_e;
            if (tc.kind == moe::Nvfp4GluKind::kGeGluTanh) {
              constexpr double kAlpha = 0.79788456080286535588;
              constexpr double kBeta = 0.044715;
              const double gelu =
                  0.5 * gval * (1.0 + std::tanh(kAlpha * gval * (1.0 + (kBeta * gval * gval))));
              want = gelu * uval;
            } else if (tc.gate_cap > 0.0f) {
              const double gc = static_cast<double>(tc.gate_cap);
              const double uc = static_cast<double>(tc.up_cap);
              want = (gc * std::tanh(gval / gc) / (1.0 + std::exp(-gval))) *
                     (uc * std::tanh(uval / uc));
            } else {
              want = (gval / (1.0 + std::exp(-gval))) * uval;
            }
          }
          const std::uint8_t ob =
              oc_h[(static_cast<std::size_t>(r) * static_cast<std::size_t>(tc.ffn / 2)) +
                   static_cast<std::size_t>(col / 2)];
          const std::uint8_t onib = (col & 1) == 0 ? (ob & 0xFU) : (ob >> 4U);
          const double got =
              DecodeE2m1(onib) *
              DecodeUe4m3(os_h[(static_cast<std::size_t>(r) * f_blocks) +
                               static_cast<std::size_t>(col / 16)]) *
              rs;
          const double diff = got - want;
          err_sq += diff * diff;
          ref_sq += want * want;
        }
      }
    }
    const double nmse = ref_sq > 0.0 ? (err_sq / ref_sq) : err_sq;
    EXPECT_LT(nmse, 0.02) << tc.name << " NMSE=" << nmse;

    cudaFree(d_offsets);
    cudaFree(d_token);
    cudaFree(d_position);
    cudaFree(d_slot_weights);
    cudaFree(d_a);
    cudaFree(d_as);
    cudaFree(d_in_rs);
    cudaFree(d_w);
    cudaFree(d_gs);
    cudaFree(d_us);
    cudaFree(d_oc);
    cudaFree(d_os);
    cudaFree(d_ors);
    cudaFree(d_scratch);
    }
  }
}

TEST_F(GgmlExtOpsTest, DISABLED_Nvfp4GroupedMmaCrossoverBench) {
  int major = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  if (major < 12) {
    GTEST_SKIP() << "requires Blackwell sm_120+";
  }
  namespace moe = llmp::kernels::ggml::moe;
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);

  struct Shape {
    const char* name;
    int groups;
    int n;
    int k;
  };
  const std::vector<Shape> shapes = {
      {"qwen38_gu_E512_N1280_K2560", 512, 1280, 2560},
      {"qwen38_dn_E512_N2560_K640", 512, 2560, 640},
      {"gemma4_gu_E128_N1408_K2816", 128, 1408, 2816},
      {"gemma4_dn_E128_N2816_K704", 128, 2816, 704},
      {"nemotron_up_E128_N1856_K2688", 128, 1856, 2688},
  };
  const std::vector<int> avg_ms = {16, 32, 48, 64, 96, 128, 160, 192, 256};

  for (const Shape& sh : shapes) {
    const std::size_t k_blocks = static_cast<std::size_t>(sh.k / 16);
    const std::size_t w_codes_per_e = static_cast<std::size_t>(sh.n) * static_cast<std::size_t>(sh.k / 2);
    const std::size_t w_scales_per_e = PaddedScaleRows(static_cast<std::size_t>(sh.n)) * k_blocks;
    const std::size_t w_stride = w_codes_per_e + w_scales_per_e;
    std::uint8_t* d_w = nullptr;
    ASSERT_EQ(cudaMalloc(&d_w, static_cast<std::size_t>(sh.groups) * w_stride), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_w, 0x38, static_cast<std::size_t>(sh.groups) * w_stride), cudaSuccess);

    std::cout << "\n=== " << sh.name << " ===\n";
    std::cout << "avg_m | cutlass_us (TFLOPS) | mma_auto_us (TFLOPS) | speedup | bm8_us | bm16_us | bm32_us\n";

    for (const int avg_m : avg_ms) {
      const int slots = sh.groups * avg_m;
      std::vector<std::int32_t> offsets(static_cast<std::size_t>(sh.groups + 1), 0);
      std::vector<std::int32_t> sf_rows(static_cast<std::size_t>(sh.groups + 1), 0);
      for (int e = 0; e < sh.groups; ++e) {
        offsets[static_cast<std::size_t>(e + 1)] = offsets[static_cast<std::size_t>(e)] + avg_m;
        sf_rows[static_cast<std::size_t>(e + 1)] =
            sf_rows[static_cast<std::size_t>(e)] + ((avg_m + 127) / 128 * 128);
      }
      const std::size_t a_code_bytes = static_cast<std::size_t>(slots) * static_cast<std::size_t>(sh.k / 2);
      const std::size_t a_sf_bytes = static_cast<std::size_t>(sf_rows.back()) * k_blocks;
      const std::size_t out_bytes = static_cast<std::size_t>(slots) * static_cast<std::size_t>(sh.n) * 2U;
      const std::size_t cut_scratch = moe::GroupedGemmScratch(sh.groups, sms);
      const std::size_t mma_scratch = moe::Nvfp4GroupedGemmScratch(sh.groups, slots);

      std::int32_t* d_offsets = nullptr;
      std::int32_t* d_sf_rows = nullptr;
      std::uint8_t* d_a = nullptr;
      std::uint8_t* d_as = nullptr;
      std::uint8_t* d_out = nullptr;
      std::uint8_t* d_scratch = nullptr;
      ASSERT_EQ(cudaMalloc(&d_offsets, offsets.size() * sizeof(std::int32_t)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_sf_rows, sf_rows.size() * sizeof(std::int32_t)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_a, a_code_bytes), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_as, a_sf_bytes), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_out, out_bytes), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_scratch, std::max(cut_scratch, mma_scratch)), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(std::int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_sf_rows, sf_rows.data(), sf_rows.size() * sizeof(std::int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemset(d_a, 0x22, a_code_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(d_as, 0x38, a_sf_bytes), cudaSuccess);

      cudaEvent_t ev0, ev1;
      cudaEventCreate(&ev0);
      cudaEventCreate(&ev1);
      constexpr int kWarm = 5;
      constexpr int kIters = 20;

      auto bench = [&](auto&& fn) -> double {
        for (int i = 0; i < kWarm; ++i) fn();
        cudaEventRecord(ev0);
        for (int i = 0; i < kIters; ++i) fn();
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        return static_cast<double>(ms) * 1000.0 / static_cast<double>(kIters);
      };

      const moe::GroupedGemm cut_args{.groups = sh.groups,
                                      .n = sh.n,
                                      .k = sh.k,
                                      .offsets = d_offsets,
                                      .sf_rows = d_sf_rows,
                                      .a = d_a,
                                      .a_scales = d_as,
                                      .weights = d_w,
                                      .expert_stride = w_stride,
                                      .codes_offset = 0,
                                      .scales_offset = static_cast<std::uint64_t>(w_codes_per_e),
                                      .d = d_out,
                                      .scratch = d_scratch};
      const double cut_us = bench([&] {
        (void)cudaMemsetAsync(d_as, 0, a_sf_bytes, nullptr);
        ASSERT_EQ(moe::RunGroupedGemm(cut_args, sms, nullptr), 0);
      });

      auto bench_mma = [&](int force_bm) -> double {
        const moe::Nvfp4GroupedGemm mma_args{
            .groups = sh.groups,
            .slots = slots,
            .n = sh.n,
            .k = sh.k,
            .offsets = d_offsets,
            .a = d_a,
            .a_scales = d_as,
            .weights = d_w,
            .expert_stride = w_stride,
            .codes_offset = 0,
            .scales_offset = static_cast<std::uint64_t>(w_codes_per_e),
            .d = d_out,
            .out_dtype = moe::Nvfp4OutputDtype::kBf16,
            .scratch = d_scratch,
            .force_bm = force_bm};
        return bench([&] { ASSERT_EQ(moe::RunNvfp4GroupedGemm(mma_args, sms, nullptr), 0); });
      };

      const double auto_us = bench_mma(0);
      const double bm8_us = bench_mma(8);
      const double bm16_us = bench_mma(16);
      const double bm32_us = bench_mma(32);
      const double flops = 2.0 * static_cast<double>(slots) * static_cast<double>(sh.n) *
                           static_cast<double>(sh.k);
      std::cout << std::format("{:5d} | {:8.1f} ({:5.1f} TF) | {:8.1f} ({:5.1f} TF) | {:6.3f}x | {:7.1f} | {:7.1f} | {:7.1f}\n",
                               avg_m, cut_us, flops / (cut_us * 1e6), auto_us,
                               flops / (auto_us * 1e6), cut_us / auto_us, bm8_us, bm16_us, bm32_us);

      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
      cudaFree(d_offsets);
      cudaFree(d_sf_rows);
      cudaFree(d_a);
      cudaFree(d_as);
      cudaFree(d_out);
      cudaFree(d_scratch);
    }
    cudaFree(d_w);
  }
}

TEST_F(GgmlExtOpsTest, DISABLED_Nvfp4GroupedMmaFusedGluCrossoverBench) {
  int major = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  if (major < 12) {
    GTEST_SKIP() << "requires Blackwell sm_120+";
  }
  namespace moe = llmp::kernels::ggml::moe;
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);

  struct Shape {
    const char* name;
    int groups;
    int ffn;
    int k;
    moe::Nvfp4GluKind kind;
  };
  const std::vector<Shape> shapes = {
      {"qwen38_gu_E512_F640_K2560", 512, 640, 2560, moe::Nvfp4GluKind::kSwiGlu},
      {"gemma4_gu_E128_F704_K2816", 128, 704, 2816, moe::Nvfp4GluKind::kGeGluTanh},
      {"nemotron_up_E128_F1856_K2688", 128, 1856, 2688, moe::Nvfp4GluKind::kRelu2},
  };
  const std::vector<int> avg_ms = {16, 32, 48, 64, 96, 128, 160, 192, 256};

  for (const Shape& sh : shapes) {
    const bool gated = sh.kind != moe::Nvfp4GluKind::kRelu2;
    const int n_rows = gated ? (2 * sh.ffn) : sh.ffn;
    const std::size_t k_blocks = static_cast<std::size_t>(sh.k / 16);
    const std::size_t f_blocks = static_cast<std::size_t>(sh.ffn / 16);
    const std::size_t w_codes_per_e =
        static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(sh.k / 2);
    const std::size_t w_scales_per_e = PaddedScaleRows(static_cast<std::size_t>(n_rows)) * k_blocks;
    const std::size_t w_stride = w_codes_per_e + w_scales_per_e;
    std::uint8_t* d_w = nullptr;
    float* d_gs = nullptr;
    float* d_us = nullptr;
    ASSERT_EQ(cudaMalloc(&d_w, static_cast<std::size_t>(sh.groups) * w_stride), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_w, 0x38, static_cast<std::size_t>(sh.groups) * w_stride), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_gs, static_cast<std::size_t>(sh.groups) * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_us, static_cast<std::size_t>(sh.groups) * sizeof(float)), cudaSuccess);
    const std::vector<float> ones_e(static_cast<std::size_t>(sh.groups), 0.1f);
    ASSERT_EQ(cudaMemcpy(d_gs, ones_e.data(), ones_e.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_us, ones_e.data(), ones_e.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);

    std::cout << "\n=== FUSED GLU+QUANT: " << sh.name << " ===\n";
    std::cout << "avg_m | cutlass_gemm_us | mma_gemm_us | fused_glu_us | cut/fused | mma/fused\n";

    for (const int avg_m : avg_ms) {
      const int slots = sh.groups * avg_m;
      std::vector<std::int32_t> offsets(static_cast<std::size_t>(sh.groups + 1), 0);
      std::vector<std::int32_t> sf_rows(static_cast<std::size_t>(sh.groups + 1), 0);
      for (int e = 0; e < sh.groups; ++e) {
        offsets[static_cast<std::size_t>(e + 1)] = offsets[static_cast<std::size_t>(e)] + avg_m;
        sf_rows[static_cast<std::size_t>(e + 1)] =
            sf_rows[static_cast<std::size_t>(e)] + ((avg_m + 127) / 128 * 128);
      }
      const std::size_t a_code_bytes =
          static_cast<std::size_t>(slots) * static_cast<std::size_t>(sh.k / 2);
      const std::size_t a_sf_bytes = static_cast<std::size_t>(sf_rows.back()) * k_blocks;
      const std::size_t d_out_bytes =
          static_cast<std::size_t>(slots) * static_cast<std::size_t>(n_rows) * 2U;
      const std::size_t oc_bytes =
          static_cast<std::size_t>(slots) * static_cast<std::size_t>(sh.ffn / 2);
      const std::size_t os_bytes = static_cast<std::size_t>(slots) * f_blocks;
      const std::size_t cut_scratch = moe::GroupedGemmScratch(sh.groups, sms);
      const std::size_t mma_scratch = moe::Nvfp4GroupedGemmScratch(sh.groups, slots);
      const std::size_t fused_scratch =
          moe::Nvfp4GroupedGemmGluQuantScratch(sh.groups, slots, sh.ffn, sms);

      std::int32_t* d_offsets = nullptr;
      std::int32_t* d_sf_rows = nullptr;
      std::uint8_t* d_a = nullptr;
      std::uint8_t* d_as = nullptr;
      float* d_in_rs = nullptr;
      std::uint8_t* d_out = nullptr;
      std::uint8_t* d_oc = nullptr;
      std::uint8_t* d_os = nullptr;
      float* d_ors = nullptr;
      std::uint8_t* d_scratch = nullptr;
      ASSERT_EQ(cudaMalloc(&d_offsets, offsets.size() * sizeof(std::int32_t)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_sf_rows, sf_rows.size() * sizeof(std::int32_t)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_a, a_code_bytes), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_as, a_sf_bytes), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_in_rs, static_cast<std::size_t>(slots) * sizeof(float)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_out, d_out_bytes), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_oc, oc_bytes), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_os, os_bytes), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_ors, static_cast<std::size_t>(slots) * sizeof(float)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_scratch, std::max({cut_scratch, mma_scratch, fused_scratch})),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(std::int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_sf_rows, sf_rows.data(), sf_rows.size() * sizeof(std::int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemset(d_a, 0x22, a_code_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(d_as, 0x38, a_sf_bytes), cudaSuccess);
      const std::vector<float> rs_h(static_cast<std::size_t>(slots), 0.05f);
      ASSERT_EQ(cudaMemcpy(d_in_rs, rs_h.data(), rs_h.size() * sizeof(float), cudaMemcpyHostToDevice),
                cudaSuccess);

      cudaEvent_t ev0, ev1;
      cudaEventCreate(&ev0);
      cudaEventCreate(&ev1);
      constexpr int kWarm = 5;
      constexpr int kIters = 20;
      auto bench = [&](auto&& fn) -> double {
        for (int i = 0; i < kWarm; ++i) fn();
        cudaEventRecord(ev0);
        for (int i = 0; i < kIters; ++i) fn();
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        return static_cast<double>(ms) * 1000.0 / static_cast<double>(kIters);
      };

      const moe::GroupedGemm cut_args{.groups = sh.groups,
                                      .n = n_rows,
                                      .k = sh.k,
                                      .offsets = d_offsets,
                                      .sf_rows = d_sf_rows,
                                      .a = d_a,
                                      .a_scales = d_as,
                                      .weights = d_w,
                                      .expert_stride = w_stride,
                                      .codes_offset = 0,
                                      .scales_offset = static_cast<std::uint64_t>(w_codes_per_e),
                                      .d = d_out,
                                      .scratch = d_scratch};
      const double cut_us = bench([&] {
        (void)cudaMemsetAsync(d_as, 0, a_sf_bytes, nullptr);
        ASSERT_EQ(moe::RunGroupedGemm(cut_args, sms, nullptr), 0);
      });

      const moe::Nvfp4GroupedGemm mma_args{
          .groups = sh.groups,
          .slots = slots,
          .n = n_rows,
          .k = sh.k,
          .offsets = d_offsets,
          .a = d_a,
          .a_scales = d_as,
          .weights = d_w,
          .expert_stride = w_stride,
          .codes_offset = 0,
          .scales_offset = static_cast<std::uint64_t>(w_codes_per_e),
          .d = d_out,
          .out_dtype = moe::Nvfp4OutputDtype::kBf16,
          .scratch = d_scratch};
      const double mma_us = bench([&] { ASSERT_EQ(moe::RunNvfp4GroupedGemm(mma_args, sms, nullptr), 0); });

      const moe::Nvfp4GroupedGemmGluQuant fused_args{
          .groups = sh.groups,
          .slots = slots,
          .ffn = sh.ffn,
          .k = sh.k,
          .offsets = d_offsets,
          .a = d_a,
          .a_scales = d_as,
          .in_row_scales = d_in_rs,
          .weights = d_w,
          .expert_stride = w_stride,
          .codes_offset = 0,
          .scales_offset = static_cast<std::uint64_t>(w_codes_per_e),
          .gate_scale = gated ? d_gs : nullptr,
          .up_scale = d_us,
          .glu_kind = sh.kind,
          .out_codes = d_oc,
          .out_scales = d_os,
          .out_row_scales = d_ors,
          .scratch = d_scratch};
      const double fused_us =
          bench([&] { ASSERT_EQ(moe::RunNvfp4GroupedGemmGluQuant(fused_args, sms, nullptr), 0); });

      std::cout << std::format("{:5d} | {:15.1f} | {:11.1f} | {:12.1f} | {:8.3f}x | {:8.3f}x\n",
                               avg_m, cut_us, mma_us, fused_us, cut_us / fused_us,
                               mma_us / fused_us);

      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
      cudaFree(d_offsets);
      cudaFree(d_sf_rows);
      cudaFree(d_a);
      cudaFree(d_as);
      cudaFree(d_in_rs);
      cudaFree(d_out);
      cudaFree(d_oc);
      cudaFree(d_os);
      cudaFree(d_ors);
      cudaFree(d_scratch);
    }
    cudaFree(d_w);
    cudaFree(d_gs);
    cudaFree(d_us);
  }
}

TEST_F(GgmlExtOpsTest, Mxfp8CompactMmaMatchesReference) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  if ((major * 10 + minor) != 121 || !kg::mxfp8::Available()) {
    GTEST_SKIP() << "Mxfp8CompactMma requires sm_121a";
  }

  struct Case {
    std::int64_t k;
    std::int64_t n;
    std::int64_t t;
  };
  const std::array<Case, 6> cases = {{
      {512, 256, 5},
      {1024, 512, 8},
      {2048, 1024, 12},
      {2048, 2048, 12},
      {2048, 3072, 12},
      {2048, 4096, 16},
  }};

  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto [k, n, t] = cases[ci];
    const std::int64_t blocks = k / 32;
    std::vector<std::int8_t> codes(static_cast<std::size_t>(k * n));
    for (std::size_t idx = 0; idx < codes.size(); ++idx) {
      std::uint8_t raw = static_cast<std::uint8_t>((idx * 73U + ci * 19U + 11U) & 0xffU);
      if ((raw & 0x7fU) == 0x7fU) raw ^= 0x01U;
      codes[idx] = static_cast<std::int8_t>(raw);
    }
    std::vector<std::int8_t> scales(static_cast<std::size_t>(blocks * n));
    for (std::size_t idx = 0; idx < scales.size(); ++idx) {
      scales[idx] = static_cast<std::int8_t>(120 + ((idx + ci * 5U) % 13U));
    }
    const std::vector<float> x_h =
        Normal(38000U + ci * 17U, static_cast<std::size_t>(k * t), 0.75f);
    const std::vector<float> res_h =
        Normal(39000U + ci * 17U, static_cast<std::size_t>(n * t), 0.5f);

    ggml_tensor* tcodes = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, k, n), codes);
    ggml_tensor* tscales = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, blocks, n), scales);
    ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, t), x_h);
    ggml_tensor* tres = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, n, t), res_h);

    ggml_tensor* tq = Place(kg::Mxfp8Quantize(c(), tx));
    ggml_tensor* tsw = Place(kg::Mxfp8Swizzle(c(), tscales));
    ggml_tensor* ty_f32 = Place(kg::Mxfp8Gemm(c(), tq, tcodes, tsw, GGML_TYPE_F32, t));
    ggml_tensor* ty_bf16 = Place(kg::Mxfp8Gemm(c(), tq, tcodes, tsw, GGML_TYPE_BF16, t));
    ggml_tensor* ty_add = Place(kg::Mxfp8GemmAdd(c(), tq, tcodes, tsw, tres, t));
    ggml_tensor* tref = Place(kg::Mxfp8MulMatVec(c(), tcodes, tsw, tx, true));

    ASSERT_TRUE(kg::CheckMxfp8Quantize(tq).has_value());
    ASSERT_TRUE(kg::CheckMxfp8Swizzle(tsw).has_value());
    ASSERT_TRUE(kg::CheckMxfp8Gemm(ty_f32).has_value());
    ASSERT_TRUE(kg::CheckMxfp8Gemm(ty_bf16).has_value());
    ASSERT_TRUE(kg::CheckMxfp8GemmAdd(ty_add).has_value());
    ASSERT_TRUE(kg::CheckMxfp8MulMatVec(tref).has_value());

    // Compact MMA requires 0 bytes of scratch.
    auto scratch = kg::PlanMxfp8Gemm(launch(), ty_f32);
    ASSERT_TRUE(scratch.has_value());
    EXPECT_EQ(*scratch, 0U) << "k=" << k << " n=" << n << " t=" << t;

    Launched(kg::RunMxfp8Quantize(launch(), tq), "mxfp8_quantize");
    Launched(kg::RunMxfp8Swizzle(launch(), tsw), "mxfp8_swizzle");
    Launched(kg::RunMxfp8Gemm(launch(), ty_f32), "mxfp8_compact_f32");
    Launched(kg::RunMxfp8Gemm(launch(), ty_bf16), "mxfp8_compact_bf16");
    Launched(kg::RunMxfp8GemmAdd(launch(), ty_add), "mxfp8_compact_add");
    Launched(kg::RunMxfp8MulMatVec(launch(), tref), "mxfp8_vec_ref");

    const auto got_f32 = Download(ty_f32);
    const auto got_add = Download(ty_add);
    const auto got_ref = Download(tref);
    std::vector<ggml_bf16_t> got_bf16(static_cast<std::size_t>(n * t));
    ASSERT_EQ(cudaMemcpy(got_bf16.data(), ty_bf16->data, got_bf16.size() * sizeof(ggml_bf16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    const std::string tag =
        std::format("Mxfp8CompactMma k={} n={} t={}", k, n, t);
    const std::vector<double> ref_d(got_ref.begin(), got_ref.end());
    ExpectNmse(got_f32, ref_d, kMxfp8ActivationNmse, tag + " f32");

    std::vector<float> bf16_f32(got_bf16.size());
    for (std::size_t i = 0; i < got_bf16.size(); ++i) {
      bf16_f32[i] = ggml_bf16_to_fp32(got_bf16[i]);
    }
    const std::vector<double> f32_d(got_f32.begin(), got_f32.end());
    ExpectNmse(bf16_f32, f32_d, 1e-4, tag + " bf16_vs_f32");

    for (std::size_t i = 0; i < got_add.size(); ++i) {
      EXPECT_NEAR(got_add[i], got_f32[i] + res_h[i], 1e-4f) << tag << " add idx=" << i;
    }
  }
}

TEST_F(GgmlExtOpsTest, DISABLED_BenchMxfp8CompactMmaVsWide) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  if ((major * 10 + minor) != 121 || !kg::mxfp8::Available()) {
    GTEST_SKIP() << "requires sm_121a";
  }

  constexpr std::int64_t k = 2048;
  constexpr std::int64_t blocks = k / 32;
  std::cout << "\n  M |     N | Wide (us) | MMA-only (us) | Q+MMA (us) | Speedup(MMA) | Speedup(Q+MMA)\n";
  for (const std::int64_t t : {8, 12, 16}) {
    const std::vector<float> x_h = Normal(40000U + static_cast<std::uint64_t>(t),
                                          static_cast<std::size_t>(k * t), 0.75f);
    ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, t), x_h);
    ggml_tensor* tq = Place(kg::Mxfp8Quantize(c(), tx));
    for (const std::int64_t n : {256, 512, 1024, 2048, 3072, 4096, 6144}) {
      std::vector<std::int8_t> codes(static_cast<std::size_t>(k * n), 1);
      std::vector<std::int8_t> scales(static_cast<std::size_t>(blocks * n), 127);
      ggml_tensor* tcodes = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, k, n), codes);
      ggml_tensor* tscales = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, blocks, n), scales);
      ggml_tensor* tsw = Place(kg::Mxfp8Swizzle(c(), tscales));
      ggml_tensor* ty_mma = Place(kg::Mxfp8Gemm(c(), tq, tcodes, tsw, GGML_TYPE_F32, t));
      ggml_tensor* ty_wide = Place(kg::Mxfp8MulMatVec(c(), tcodes, tsw, tx, true));

      Launched(kg::RunMxfp8Swizzle(launch(), tsw), "sw");
      Launched(kg::RunMxfp8Quantize(launch(), tq), "q");

      auto* stream = static_cast<cudaStream_t>(launch().active_stream().handle);
      cudaEvent_t ev0 = nullptr;
      cudaEvent_t ev1 = nullptr;
      cudaEventCreate(&ev0);
      cudaEventCreate(&ev1);
      auto bench = [&](auto&& fn) -> double {
        for (int i = 0; i < 10; ++i) fn();
        cudaStreamSynchronize(stream);
        constexpr int kIters = 100;
        cudaEventRecord(ev0, stream);
        for (int i = 0; i < kIters; ++i) fn();
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        return (static_cast<double>(ms) * 1000.0) / kIters;
      };

      const double wide_us =
          bench([&] { ASSERT_TRUE(kg::RunMxfp8MulMatVec(launch(), ty_wide).has_value()); });
      const double mma_us =
          bench([&] { ASSERT_TRUE(kg::RunMxfp8Gemm(launch(), ty_mma).has_value()); });
      const double qmma_us = bench([&] {
        ASSERT_TRUE(kg::RunMxfp8Quantize(launch(), tq).has_value());
        ASSERT_TRUE(kg::RunMxfp8Gemm(launch(), ty_mma).has_value());
      });
      std::cout << std::format("{:3d} | {:5d} | {:9.2f} | {:13.2f} | {:10.2f} | {:11.2f}x | {:13.2f}x\n",
                               t, n, wide_us, mma_us, qmma_us, wide_us / mma_us,
                               wide_us / qmma_us);
      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
    }
  }
}

TEST_F(GgmlExtOpsTest, Bf16CompactMmaMatchesReference) {
  int major = 0;
  int minor = 0;
  int sms = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
  if ((major * 10 + minor) < 80) {
    GTEST_SKIP() << "Bf16CompactMma requires sm_80+";
  }

  const std::int64_t n_bn16 = 514;  // tail-N (not a multiple of 8/16), hits BN=16 on sms > 17
  const std::int64_t n_bn32 = std::min<std::int64_t>(16384, std::max<std::int64_t>(512, sms * 32) + 2);
  const std::int64_t n_bn64 =
      std::min<std::int64_t>(16384, std::max<std::int64_t>(10240, sms * 64) + 2);

  struct Case {
    std::int64_t k;
    std::int64_t n;
    std::int64_t t;
    bool bf16_out;
  };
  const std::array<Case, 10> cases = {{
      {64, n_bn16, 2, false},    // BN=16 F32, num_k_stages=1, tail-N
      {128, n_bn16, 7, true},    // BN=16 BF16, num_k_stages=2, tail-N
      {64, n_bn32, 5, false},    // BN=32 F32, num_k_stages=1, tail-N
      {128, n_bn32, 9, true},    // BN=32 BF16, num_k_stages=2, tail-N
      {128, n_bn64, 11, false},  // BN=64 F32, num_k_stages=2, tail-N
      {64, n_bn64, 15, true},    // BN=64 BF16, num_k_stages=1, tail-N
      {320, 10240, 2, true},     // hc_up BF16 BN=64
      {320, 10240, 6, true},     // hc_up BF16 BN=64
      {320, 10240, 12, true},    // hc_up BF16 BN=64
      {320, 10240, 16, true},    // hc_up BF16 BN=64
  }};

  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto [k, n, t, bf16_out] = cases[ci];
    const std::vector<float> w_f =
        Normal(42000U + ci * 13U, static_cast<std::size_t>(k * n), 0.25f);
    const std::vector<float> x_f =
        Normal(43000U + ci * 13U, static_cast<std::size_t>(k * t), 0.5f);
    std::vector<ggml_bf16_t> w_bf16(w_f.size());
    std::vector<ggml_bf16_t> x_bf16(x_f.size());
    for (std::size_t i = 0; i < w_f.size(); ++i) w_bf16[i] = ggml_fp32_to_bf16(w_f[i]);
    for (std::size_t i = 0; i < x_f.size(); ++i) x_bf16[i] = ggml_fp32_to_bf16(x_f[i]);

    ggml_tensor* tw = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, k, n), w_bf16);
    ggml_tensor* tx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, k, t), x_bf16);
    const ggml_type out_type = bf16_out ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    ggml_tensor* ty = Place(kg::GemmBf16(c(), tw, tx, out_type));
    ASSERT_TRUE(kg::CheckGemmBf16(ty).has_value());
    Launched(kg::RunGemmBf16(launch(), ty), "bf16_compact_mma");

    std::vector<float> got(static_cast<std::size_t>(n * t));
    if (bf16_out) {
      ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(launch().active_stream().handle)),
                cudaSuccess);
      std::vector<ggml_bf16_t> raw(got.size());
      ASSERT_EQ(cudaMemcpy(raw.data(), ty->data, raw.size() * sizeof(ggml_bf16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (std::size_t i = 0; i < got.size(); ++i) got[i] = ggml_bf16_to_fp32(raw[i]);
    } else {
      got = Download(ty);
    }

    std::vector<double> want(static_cast<std::size_t>(n * t), 0.0);
    for (std::int64_t m = 0; m < t; ++m) {
      for (std::int64_t col = 0; col < n; ++col) {
        double acc = 0.0;
        for (std::int64_t j = 0; j < k; ++j) {
          acc += static_cast<double>(
                     ggml_bf16_to_fp32(w_bf16[static_cast<std::size_t>(col * k + j)])) *
                 static_cast<double>(
                     ggml_bf16_to_fp32(x_bf16[static_cast<std::size_t>(m * k + j)]));
        }
        want[static_cast<std::size_t>(m * n + col)] = acc;
      }
    }
    ExpectNmse(got, want, bf16_out ? 1e-4 : 1e-6,
               std::format("Bf16CompactMma k={} n={} t={} bf16={}", k, n, t, bf16_out));
  }
}

TEST_F(GgmlExtOpsTest, MoeCombineHcPrepAndBf16StreamsMatchF32Reference) {
  constexpr std::int64_t width = 128;
  constexpr std::int64_t hc = 4;
  constexpr std::int64_t rows = 20;
  constexpr std::int64_t used = 4;
  constexpr float eps = 1e-6f;

  auto fill = [](std::size_t n, std::uint32_t seed, float scale = 0.5f) {
    std::vector<float> v(n);
    std::uint32_t s = seed;
    for (float& x : v) {
      s = (s * 1664525U) + 1013904223U;
      x = ((static_cast<float>(s & 0xFFFFU) / 32768.0f) - 1.0f) * scale;
    }
    return v;
  };

  const auto x_h = fill(static_cast<std::size_t>(width * hc * rows), 11U, 1.0f);
  const auto norm_h = fill(static_cast<std::size_t>(width * hc), 22U, 0.5f);
  const auto inject_f = fill(static_cast<std::size_t>(width * hc * hc), 33U, 0.25f);
  std::vector<ggml_bf16_t> inject_h(inject_f.size());
  for (std::size_t i = 0; i < inject_f.size(); ++i) inject_h[i] = ggml_fp32_to_bf16(inject_f[i]);
  const auto down_f = fill(static_cast<std::size_t>(width * used * rows), 44U, 0.5f);
  std::vector<ggml_bf16_t> down_h(down_f.size());
  for (std::size_t i = 0; i < down_f.size(); ++i) down_h[i] = ggml_fp32_to_bf16(down_f[i]);
  const auto weights_h = fill(static_cast<std::size_t>(used * rows), 55U, 0.5f);
  const auto shared_h = fill(static_cast<std::size_t>(width * rows), 66U, 0.5f);
  const auto gate_h = fill(static_cast<std::size_t>(rows), 77U, 0.5f);
  const auto logits_in_h = fill(static_cast<std::size_t>(hc * rows), 88U, 0.5f);
  constexpr std::int64_t experts = 8;
  std::vector<std::int32_t> ids_h(static_cast<std::size_t>(used * rows));
  for (std::size_t i = 0; i < ids_h.size(); ++i) ids_h[i] = static_cast<std::int32_t>(i % experts);
  const auto scale_h = fill(static_cast<std::size_t>(experts), 99U, 0.5f);

  auto* x_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, hc, rows), x_h);
  auto* norm_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width * hc), norm_h);
  auto* inject_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, width * hc, hc), inject_h);
  auto* down_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_BF16, width, used, rows), down_h);
  auto* ids_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, used, rows), ids_h);
  auto* scale_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, experts), scale_h);
  auto* weights_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, used, rows), weights_h);
  auto* shared_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), shared_h);
  auto* gate_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1, rows), gate_h);
  auto* logits_in_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hc, rows), logits_in_h);

  // Unfused reference: RunMoeCombine + RunHcPrep (F32 streams).
  auto* comb_ref = Place(kg::MoeCombine(c(), down_t, ids_t, scale_t, weights_t, shared_t, gate_t));
  auto* prep_ref = Place(kg::HcPrep(c(), x_t, norm_t, inject_t, comb_ref, logits_in_t, eps));
  Launched(kg::RunMoeCombine(launch(), comb_ref), "moe_combine_ref");
  Launched(kg::RunHcPrep(launch(), prep_ref), "hc_prep_ref");

  // Fused F32: RunMoeCombineHcPrepEx(false, false) must match unfused tightly.
  auto* comb_f32 = Place(kg::MoeCombine(c(), down_t, ids_t, scale_t, weights_t, shared_t, gate_t));
  auto* prep_f32 = Place(kg::HcPrep(c(), x_t, norm_t, inject_t, comb_f32, logits_in_t, eps));
  ASSERT_TRUE(kg::CheckMoeCombineHcPrep(comb_f32, prep_f32).has_value());
  Launched(kg::RunMoeCombineHcPrepEx(launch(), comb_f32, prep_f32, false, false),
           "moe_combine_hc_prep_f32");

  const kg::HcPrepLayout layout{.width = width, .hc = hc, .t = rows, .combine = true, .inject = true};
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(launch().active_stream().handle)),
            cudaSuccess);
  auto copy_f32 = [&](const ggml_tensor* blob, std::uint64_t off, std::size_t n) {
    std::vector<float> out(n);
    EXPECT_EQ(cudaMemcpy(out.data(), static_cast<const char*>(blob->data) + off,
                         n * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return out;
  };
  const auto streams_ref = copy_f32(prep_ref, kg::HcPrepLayout::streams(), x_h.size());
  const auto streams_f32 = copy_f32(prep_f32, kg::HcPrepLayout::streams(), x_h.size());
  const auto logits_ref = copy_f32(prep_ref, layout.logits(), logits_in_h.size());
  const auto logits_f32 = copy_f32(prep_f32, layout.logits(), logits_in_h.size());
  for (std::size_t i = 0; i < streams_ref.size(); ++i) {
    EXPECT_NEAR(streams_f32[i], streams_ref[i], 1e-5f);
  }
  for (std::size_t i = 0; i < logits_ref.size(); ++i) {
    EXPECT_NEAR(logits_f32[i], logits_ref[i], 1e-4f);
  }

  // BF16 internal residual chain:
  //   HcPrep(bf16_out) -> MoeCombineHcPrep(bf16_in, bf16_out) -> HcCombine(bf16_in)
  // vs F32 reference chain.
  auto view_streams = [&](ggml_tensor* blob) {
    ggml_tensor* v = ggml_view_3d(c(), blob, width, hc, rows, width * sizeof(float),
                                  width * hc * sizeof(float), kg::HcPrepLayout::streams());
    v->type = GGML_TYPE_F32;
    v->nb[0] = sizeof(float);
    v->nb[1] = static_cast<std::size_t>(width) * sizeof(float);
    v->nb[2] = static_cast<std::size_t>(width * hc) * sizeof(float);
    v->nb[3] = static_cast<std::size_t>(width * hc * rows) * sizeof(float);
    v->data = blob->data;
    return v;
  };
  auto* p1_bf16 = Place(kg::HcPrep(c(), x_t, norm_t, inject_t, shared_t, logits_in_t, eps));
  auto* p1_streams = view_streams(p1_bf16);
  auto* comb2 = Place(kg::MoeCombine(c(), down_t, ids_t, scale_t, weights_t, shared_t, gate_t));
  auto* p2_bf16 = Place(kg::HcPrep(c(), p1_streams, norm_t, inject_t, comb2, logits_in_t, eps));
  auto* p2_streams = view_streams(p2_bf16);
  auto* hc_end_bf16 = Place(kg::HcCombine(c(), p2_streams, shared_t, logits_in_t));

  Launched(kg::RunHcPrepEx(launch(), p1_bf16, false, true), "hc_prep_bf16_out");
  Launched(kg::RunMoeCombineHcPrepEx(launch(), comb2, p2_bf16, true, true),
           "moe_combine_hc_prep_bf16");
  Launched(kg::RunHcCombineEx(launch(), hc_end_bf16, true), "hc_combine_bf16_in");

  // Matching F32 chain.
  auto* p1_f32 = Place(kg::HcPrep(c(), x_t, norm_t, inject_t, shared_t, logits_in_t, eps));
  auto* p1_f32_s = view_streams(p1_f32);
  auto* comb2_f32 = Place(kg::MoeCombine(c(), down_t, ids_t, scale_t, weights_t, shared_t, gate_t));
  auto* p2_f32 = Place(kg::HcPrep(c(), p1_f32_s, norm_t, inject_t, comb2_f32, logits_in_t, eps));
  auto* p2_f32_s = view_streams(p2_f32);
  auto* hc_end_f32 = Place(kg::HcCombine(c(), p2_f32_s, shared_t, logits_in_t));

  Launched(kg::RunHcPrep(launch(), p1_f32), "hc_prep_f32_chain1");
  Launched(kg::RunMoeCombineHcPrepEx(launch(), comb2_f32, p2_f32, false, false),
           "moe_combine_hc_prep_f32_chain2");
  Launched(kg::RunHcCombine(launch(), hc_end_f32), "hc_combine_f32_end");

  const auto got_end = Download(hc_end_bf16);
  const auto want_end = Download(hc_end_f32);
  std::vector<double> want_d(want_end.begin(), want_end.end());
  ExpectNmse(got_end, want_d, 1e-4, "HcBf16InternalResidualChain");
}

TEST_F(GgmlExtOpsTest, MulMatIdQCompactHonorsTokenStrideForBf16AndF32) {
  constexpr std::int64_t kInner = 512;
  constexpr std::int64_t kRows = 128;
  constexpr std::int64_t kExperts = 4;
  constexpr std::int64_t kUsed = 2;
  constexpr std::int64_t kSlots = 3;
  constexpr std::int64_t kTokens = 128;
  constexpr float kSentinel = -123.5F;

  const auto weights = Quantize(GGML_TYPE_Q4_K, kInner, kRows * kExperts, 771);
  auto* w = Place(ggml_new_tensor_3d(c(), GGML_TYPE_Q4_K, kInner, kRows, kExperts), weights.bytes);
  auto* input = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kInner, kUsed, kTokens),
                      Normal(772, static_cast<std::size_t>(kInner * kUsed * kTokens)));
  std::vector<std::int32_t> ids;
  ids.reserve(static_cast<std::size_t>(kUsed * kTokens));
  for (std::int64_t t = 0; t < kTokens; ++t) {
    ids.push_back(static_cast<std::int32_t>(t % kExperts));
    ids.push_back(static_cast<std::int32_t>((t + 1) % kExperts));
  }
  auto* route = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kTokens), ids);

  // Reference tightly-packed F32 result via MulMatQ.
  auto* ref_prod = Place(ggml_mul_mat_id(c(), w, input, route));
  Launched(kg::MulMatQ(launch(), ref_prod), "MulMatIdQ ref");
  const auto want = Download(ref_prod);

  // 1. BF16 MulMatIdQCompact with padded token stride (nb[2] = kSlots * nb[1], kSlots > kUsed).
  {
    const ggml_bf16_t sentinel_bf16 = ggml_fp32_to_bf16(kSentinel);
    std::vector<ggml_bf16_t> init(static_cast<std::size_t>(kRows * kSlots * kTokens),
                                  sentinel_bf16);
    auto* backing = Place(ggml_new_tensor_3d(c(), GGML_TYPE_BF16, kRows, kSlots, kTokens), init);
    auto* prod = ggml_mul_mat_id(c(), w, input, route);
    prod->type = GGML_TYPE_BF16;
    prod->nb[0] = sizeof(ggml_bf16_t);
    prod->nb[1] = static_cast<std::size_t>(kRows) * sizeof(ggml_bf16_t);
    prod->nb[2] = static_cast<std::size_t>(kSlots) * prod->nb[1];
    prod->nb[3] = static_cast<std::size_t>(kTokens) * prod->nb[2];
    kg::TensorArena::Bind(prod, reinterpret_cast<std::uintptr_t>(backing->data));

    ASSERT_TRUE(kg::CheckMulMatIdQCompact(prod).has_value());
    Launched(kg::MulMatIdQCompact(launch(), prod), "MulMatIdQCompact BF16 strided");
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<ggml_bf16_t> raw(init.size());
    ASSERT_EQ(cudaMemcpy(raw.data(), backing->data, raw.size() * sizeof(ggml_bf16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::vector<float> active_got;
    active_got.reserve(want.size());
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t s = 0; s < kUsed; ++s) {
        for (std::int64_t r = 0; r < kRows; ++r) {
          const std::size_t idx = static_cast<std::size_t>(((t * kSlots) + s) * kRows + r);
          active_got.push_back(ggml_bf16_to_fp32(raw[idx]));
        }
      }
      // Padding slot (s == kUsed) must remain bit-exact sentinel.
      for (std::int64_t r = 0; r < kRows; ++r) {
        const std::size_t idx = static_cast<std::size_t>(((t * kSlots) + kUsed) * kRows + r);
        EXPECT_EQ(raw[idx].bits, sentinel_bf16.bits) << "token=" << t << " row=" << r;
      }
    }
    ExpectNmse(active_got, std::vector<double>(want.begin(), want.end()), 1e-4,
               "MulMatIdQCompact BF16 strided");
  }

  // 2. F32 MulMatIdQCompact with padded token stride (nb[2] = kSlots * nb[1]).
  {
    std::vector<float> init(static_cast<std::size_t>(kRows * kSlots * kTokens), kSentinel);
    auto* backing = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kRows, kSlots, kTokens), init);
    auto* prod = ggml_mul_mat_id(c(), w, input, route);
    prod->nb[2] = static_cast<std::size_t>(kSlots) * prod->nb[1];
    prod->nb[3] = static_cast<std::size_t>(kTokens) * prod->nb[2];
    kg::TensorArena::Bind(prod, reinterpret_cast<std::uintptr_t>(backing->data));

    ASSERT_TRUE(kg::CheckMulMatIdQCompact(prod).has_value());
    Launched(kg::MulMatIdQCompact(launch(), prod), "MulMatIdQCompact F32 strided");
    const auto raw = Download(backing);
    std::vector<float> active_got;
    active_got.reserve(want.size());
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t s = 0; s < kUsed; ++s) {
        for (std::int64_t r = 0; r < kRows; ++r) {
          const std::size_t idx = static_cast<std::size_t>(((t * kSlots) + s) * kRows + r);
          active_got.push_back(raw[idx]);
        }
      }
      for (std::int64_t r = 0; r < kRows; ++r) {
        const std::size_t idx = static_cast<std::size_t>(((t * kSlots) + kUsed) * kRows + r);
        EXPECT_EQ(raw[idx], kSentinel) << "token=" << t << " row=" << r;
      }
    }
    ExpectNmse(active_got, std::vector<double>(want.begin(), want.end()), 1e-10,
               "MulMatIdQCompact F32 strided");
  }
}

TEST_F(GgmlExtOpsTest, CheckMulMatQAddRejectsOverflowingElementSpan) {
  auto* w = ggml_new_tensor_2d(c(), GGML_TYPE_Q4_K, 512, 128);
  auto* x = ggml_new_tensor_2d(c(), GGML_TYPE_F32, 512, 4);
  auto* prod = ggml_mul_mat(c(), w, x);
  auto* res = ggml_new_tensor_2d(c(), GGML_TYPE_F32, 128, 4);
  auto* add = ggml_add(c(), prod, res);

  // Give each tensor a distinct non-overlapping fake aligned pointer.
  w->data = reinterpret_cast<void*>(0x100000ULL);
  x->data = reinterpret_cast<void*>(0x200000ULL);
  prod->data = reinterpret_cast<void*>(0x300000ULL);
  res->data = reinterpret_cast<void*>(0x400000ULL);
  add->data = reinterpret_cast<void*>(0x500000ULL);

  // Baseline contiguous residual/add passes.
  ASSERT_TRUE(kg::CheckMulMatQAdd(prod, add).has_value());

  // Inflate residual->nb[1] so individual stride <= INT32_MAX (1<<30 elements),
  // but full span 3 * (1<<30) + 127 > INT32_MAX: CheckMulMatQAdd must reject it!
  res->nb[1] = (std::size_t{1} << 30) * sizeof(float);
  res->nb[2] = res->nb[1];
  res->nb[3] = res->nb[1];
  EXPECT_FALSE(kg::CheckMulMatQAdd(prod, add).has_value());
}

}  // namespace
