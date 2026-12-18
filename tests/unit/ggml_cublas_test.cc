// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GGML's cuBLAS matrix multiplication under llmpalooza's launch context, on
// llmpalooza's cuBLAS handle, on a GB10 (label `gpu`; docs/backend-proof.md,
// P1):
// - the handle carries upstream's state but default math (F32 products in
//   F32, as the graph declares, not TF32; G1) and the provider's stream,
//   and GGML finds it instead of creating its own;
// - each cuBLAS entry point the Qwen2 shapes use (GemmEx, strided and
//   pointer-array batched) gives identical results in cudaMalloc memory,
//   device VMM and host VMM (BP-N3, D-034), close to a CPU reference;
// - the scratch each draws is the plan's bound, and for the output head it
//   equals GGML's pool peaks recorded in P0;
// - what the path cannot run, or upstream would not route to it, is
//   refused before anything is queued.

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda.h>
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
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <print>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "execution/format_coverage.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "ggml.h"
#include "ir/op.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/products.h"
#include "kernels/exl3/implementations.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/ggml_support.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate.h"
#include "kernels/reference/decode.h"
#include "legacy_stream.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/cuda/cuda_device_memory.h"
#include "providers/device_execution.h"
#include "providers/device_memory.h"

using llmp::test_support::Checked;

namespace {

using llmp::test_support::AwaitLegacySetup;

using llmp::base::Bytes;

// Whether this device's F16 cuBLAS products write F32 (mul_mat_cublas.cu
// F32Output): the GB10's measured profile since F11
// (IntegratedBlockScaledDevice), and Volta as upstream; other NVIDIA parts
// keep upstream's F16 output.
bool F16ProductsWriteF32() {
  int device = 0;
  cudaDeviceProp props{};
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaGetDeviceProperties(&props, device) != cudaSuccess) {
    return false;
  }
  const int cc = (100 * props.major) + (10 * props.minor);
  return cc == 700 || llmp::kernels::ggml::internal::IntegratedBlockScaledDevice(device);
}
using llmp::execution::CapabilityQuery;
using llmp::execution::OperandFormat;
using llmp::format::Encoding;
using llmp::format::Layout;
using llmp::ir::Op;
using llmp::ir::Primitive;
using llmp::kernels::ggml::BoundGraph;
using llmp::kernels::ggml::CublasGemm;
using llmp::kernels::ggml::CublasHandle;
using llmp::kernels::ggml::CublasOperand;
using llmp::kernels::ggml::GraphPlan;
using llmp::kernels::ggml::KernelError;
using llmp::kernels::ggml::kMulMatCublasQ;
using llmp::kernels::ggml::LaunchContext;
using llmp::kernels::ggml::PlanScratch;
using llmp::kernels::ggml::TensorArena;
using llmp::providers::Access;
using llmp::providers::BackingKind;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
using llmp::providers::VmmProvider;

constexpr std::int64_t kWidth = 896;     // Qwen2.5-0.5B's hidden size
constexpr std::int64_t kVocab = 151936;  // and its vocabulary
constexpr std::int64_t kHeadDim = 64;
constexpr std::int64_t kHeads = 14;
constexpr std::int64_t kKvHeads = 2;
constexpr std::int64_t kTokens = 32;   // above MMF's 16 columns: upstream picks cuBLAS
constexpr std::int64_t kKv = 256;      // KV cells in use
constexpr std::int64_t kKvSize = 512;  // KV cells in the cache
constexpr Bytes kScratch(16ULL << 20);

enum class Memory : std::uint8_t { kCudaMalloc, kDeviceVmm, kHostVmm };

// Deterministic inputs in [-1, 1).
float Value(std::uint64_t seed, std::uint64_t i) {
  std::uint64_t x = (seed * 0x9E3779B97F4A7C15ULL) ^ (i + 0x632BE59BD9B4E019ULL);
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 29;
  return static_cast<float>(static_cast<double>(x >> 40) / static_cast<double>(1ULL << 23)) - 1.0f;
}

// F16 values as the device sees them.
float Half(std::uint64_t seed, std::uint64_t i, float scale) {
  return ggml_fp16_to_fp32(ggml_fp32_to_fp16(Value(seed, i) * scale));
}

std::vector<std::uint32_t> Bits(const std::vector<float>& values) {
  std::vector<std::uint32_t> bits;
  bits.reserve(values.size());
  for (const float value : values) {
    bits.push_back(std::bit_cast<std::uint32_t>(value));
  }
  return bits;
}

// The largest difference relative to 1 + |reference|; infinite if the
// lengths differ or any value is not finite, which std::max would skip.
double Worst(const std::vector<float>& got, const std::vector<double>& want) {
  if (got.size() != want.size() || got.empty()) {
    return std::numeric_limits<double>::infinity();
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
      return std::numeric_limits<double>::infinity();
    }
    worst = std::max(worst, std::abs(got[i] - want[i]) / (1.0 + std::abs(want[i])));
  }
  return worst;
}

class GgmlCublasTest : public ::testing::Test {
 protected:
  void SetUp() override {
    memory_ = Checked(llmp::providers::cuda::OpenDeviceMemory(0));
    execution_ = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    staging_ = Vmm(BackingKind::kHost, Bytes(64ULL << 20));
  }

  void TearDown() override {
    Finish();
    ASSERT_TRUE(execution_->DestroyStream(stream_).has_value());
    for (void* pointer : malloced_) {
      EXPECT_EQ(cudaFree(pointer), cudaSuccess);
    }
    for (const auto& [reservation, backing, size] : mapped_) {
      ASSERT_TRUE(memory_->Unmap(reservation, Bytes(0), size).has_value());
      ASSERT_TRUE(memory_->Release(backing).has_value());
      ASSERT_TRUE(memory_->Free(reservation).has_value());
    }
  }

  std::uint64_t Vmm(BackingKind kind, Bytes size) {
    const std::uint64_t granule = memory_->Granularity().value();
    const Bytes rounded((size.value() + granule - 1) / granule * granule);
    std::size_t kind_class = 0;
    for (std::size_t i = 0; i < memory_->Classes().size(); ++i) {
      if (memory_->Classes()[i].kind == kind) {
        kind_class = i;
      }
    }
    const auto reservation = Checked(memory_->Reserve(rounded));
    const auto backing = Checked(memory_->Create(kind_class, rounded));
    EXPECT_TRUE(memory_->Map(reservation, Bytes(0), backing).has_value());
    EXPECT_TRUE(memory_->SetAccess(reservation, Bytes(0), rounded, Access::kReadWrite).has_value());
    mapped_.push_back({reservation, backing, rounded});
    return Checked(memory_->RangeOf(reservation)).base;
  }

  std::uint64_t Allocate(Memory memory, std::size_t size) {
    switch (memory) {
      case Memory::kCudaMalloc: {
        void* pointer = nullptr;
        EXPECT_EQ(cudaMalloc(&pointer, size), cudaSuccess);
        malloced_.push_back(pointer);
        return reinterpret_cast<std::uintptr_t>(pointer);
      }
      case Memory::kDeviceVmm:
        return Vmm(BackingKind::kDevice, Bytes(size));
      case Memory::kHostVmm:
        return Vmm(BackingKind::kHost, Bytes(size));
    }
    return 0;
  }

  // Upstream's handle, on a workspace of upstream's size for this device.
  std::unique_ptr<CublasHandle> Handle() {
    int major = 0;
    int minor = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
    EXPECT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
    const Bytes size = CublasHandle::UpstreamWorkspace((100 * major) + (10 * minor));
    auto handle = CublasHandle::Create(0, *execution_, stream_,
                                       {.base = Vmm(BackingKind::kDevice, size), .size = size});
    EXPECT_TRUE(handle.has_value()) << (handle ? "" : handle.error().detail);
    return handle ? std::move(*handle) : nullptr;
  }

  std::unique_ptr<LaunchContext> Launcher(CublasHandle* cublas, Bytes scratch = kScratch) {
    const std::uint64_t base = Vmm(BackingKind::kDevice, scratch);
    auto launch =
        LaunchContext::Create(0, *execution_, stream_, {.base = base, .size = scratch}, cublas);
    EXPECT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    return launch ? std::move(*launch) : nullptr;
  }

  // Everything queued on `stream` so far has run.
  void Finish(StreamId stream) {
    const auto fence = Checked(execution_->Record(stream));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    FenceState state = FenceState::kPending;
    while ((state = Checked(execution_->Query(fence))) == FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_EQ(state, FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
  }
  void Finish() { Finish(stream_); }

  // Copies host bytes to `address` through the staging region, and waits,
  // so the region can be reused.
  void Upload(std::uint64_t address, const void* data, std::size_t size) {
    for (std::size_t done = 0; done < size;) {
      const std::size_t part = std::min<std::size_t>(size - done, 64ULL << 20);
      std::memcpy(reinterpret_cast<void*>(staging_),  // NOLINT(performance-no-int-to-ptr)
                  static_cast<const std::byte*>(data) + done, part);
      ASSERT_TRUE(execution_->Copy(stream_, address + done, staging_, Bytes(part)).has_value());
      Finish();
      done += part;
    }
  }

  std::vector<float> Download(std::uint64_t address, std::size_t count) {
    std::vector<float> values(count);
    const std::size_t size = count * sizeof(float);
    for (std::size_t done = 0; done < size;) {
      const std::size_t part = std::min<std::size_t>(size - done, 64ULL << 20);
      EXPECT_TRUE(execution_->Copy(stream_, staging_, address + done, Bytes(part)).has_value());
      Finish();
      const void* staged =
          reinterpret_cast<const void*>(staging_);  // NOLINT(performance-no-int-to-ptr)
      std::memcpy(reinterpret_cast<std::byte*>(values.data()) + done, staged, part);
      done += part;
    }
    return values;
  }

  void RunMulMatTransposedWCase(LaunchContext& launch, const char* label, ggml_type w_type,
                                ggml_type x_type, std::int64_t k, std::int64_t m,
                                std::int64_t batch, std::int64_t n, std::int64_t extra_m,
                                bool strided_x, bool bench, std::int64_t head_stride_mult = 1) {
    SCOPED_TRACE(label);
    const cudaStream_t stream =
        reinterpret_cast<cudaStream_t>(Checked(execution_->Submission(stream_)).handle);
    auto arena = Checked(TensorArena::Create(32));
    ggml_context* ctx = arena.context();

    const std::int64_t lda = m + extra_m;
    const std::size_t w_elem = ggml_type_size(w_type);
    const std::size_t x_elem = ggml_type_size(x_type);

    ggml_tensor* kvb_raw = ggml_new_tensor_2d(ctx, w_type, lda, k * head_stride_mult * batch);
    const std::uint64_t w_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(kvb_raw));
    TensorArena::Bind(kvb_raw, w_addr);
    const auto w_count = static_cast<std::size_t>(lda * k * head_stride_mult * batch);
    std::vector<double> w_ref(w_count);
    if (w_type == GGML_TYPE_F16) {
      std::vector<ggml_fp16_t> w_h(w_count);
      for (std::size_t i = 0; i < w_count; ++i) {
        const float v = Value(401, i) * 0.25f;
        w_h[i] = ggml_fp32_to_fp16(v);
        w_ref[i] = static_cast<double>(ggml_fp16_to_fp32(w_h[i]));
      }
      Upload(w_addr, w_h.data(), ggml_nbytes(kvb_raw));
    } else {
      std::vector<ggml_bf16_t> w_b(w_count);
      for (std::size_t i = 0; i < w_count; ++i) {
        const float v = Value(401, i) * 0.25f;
        w_b[i] = ggml_fp32_to_bf16(v);
        w_ref[i] = static_cast<double>(ggml_bf16_to_fp32(w_b[i]));
      }
      Upload(w_addr, w_b.data(), ggml_nbytes(kvb_raw));
    }

    const std::size_t row_bytes = static_cast<std::size_t>(lda) * w_elem;
    const std::size_t head_bytes = static_cast<std::size_t>(k * head_stride_mult) * row_bytes;
    ggml_tensor* merged = ggml_view_4d(ctx, kvb_raw, m, k, batch, 1, row_bytes, head_bytes,
                                       head_bytes * static_cast<std::size_t>(batch), 0);
    ggml_tensor* perm_w = ggml_permute(ctx, merged, 1, 0, 2, 3);
    ggml_tensor* cont = ggml_cont(ctx, perm_w);
    const std::uint64_t cont_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(cont));
    TensorArena::Bind(cont, cont_addr);

    // Input x: either packed [k, n, batch] or strided permute of [k, batch, n] (real MLA shape).
    ggml_tensor* x_base = strided_x ? ggml_new_tensor_3d(ctx, x_type, k, batch, n)
                                    : ggml_new_tensor_3d(ctx, x_type, k, n, batch);
    const std::uint64_t x_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(x_base));
    TensorArena::Bind(x_base, x_addr);
    const std::size_t x_count = static_cast<std::size_t>(k * n * batch);
    std::vector<double> x_ref(x_count);
    if (x_type == GGML_TYPE_F16) {
      std::vector<ggml_fp16_t> x_h(x_count);
      for (std::size_t i = 0; i < x_count; ++i) {
        const float v = Value(701, i) * 0.25f;
        x_h[i] = ggml_fp32_to_fp16(v);
        x_ref[i] = static_cast<double>(ggml_fp16_to_fp32(x_h[i]));
      }
      Upload(x_addr, x_h.data(), ggml_nbytes(x_base));
    } else {
      std::vector<float> x_f(x_count);
      for (std::size_t i = 0; i < x_count; ++i) {
        const float v = Value(701, i) * 0.25f;
        x_f[i] = v;
        x_ref[i] = static_cast<double>(v);
      }
      Upload(x_addr, x_f.data(), ggml_nbytes(x_base));
    }
    ggml_tensor* x = strided_x ? ggml_permute(ctx, x_base, 0, 2, 1, 3) : x_base;
    ggml_tensor* mul = ggml_mul_mat(ctx, cont, x);
    const std::uint64_t mul_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(mul));
    TensorArena::Bind(mul, mul_addr);

    ASSERT_TRUE(llmp::kernels::ggml::RunMulMatTransposedW(launch, cont, mul).has_value());
    Finish();

    const std::vector<float> got = Download(mul_addr, static_cast<std::size_t>(m * n * batch));
    double max_err = 0.0;
    for (std::int64_t h = 0; h < batch; ++h) {
      for (std::int64_t col = 0; col < n; ++col) {
        for (std::int64_t row = 0; row < m; ++row) {
          double acc = 0.0;
          for (std::int64_t d = 0; d < k; ++d) {
            const double wv =
                w_ref[static_cast<std::size_t>(row + ((d + (h * k * head_stride_mult)) * lda))];
            const std::size_t x_idx = strided_x
                                          ? static_cast<std::size_t>(d + (h + col * batch) * k)
                                          : static_cast<std::size_t>(d + (col + h * n) * k);
            acc += wv * x_ref[x_idx];
          }
          const double g =
              static_cast<double>(got[static_cast<std::size_t>(row + (col + h * n) * m)]);
          max_err = std::max(max_err, std::abs(g - acc) / (1.0 + std::abs(acc)));
        }
      }
    }
    EXPECT_LT(max_err, w_type == GGML_TYPE_BF16 ? 5e-2 : 1e-2) << label << " max_err=" << max_err;

    if (bench) {
      // Also test across 4 weight buffers (4 x 16 MB = 64 MB > L2) to measure true cold DRAM BW.
      constexpr int kRing = 4;
      std::vector<ggml_tensor*> conts(kRing, cont);
      std::vector<ggml_tensor*> muls(kRing, mul);
      for (int r = 1; r < kRing; ++r) {
        ggml_tensor* r_raw = ggml_new_tensor_2d(ctx, w_type, lda, k * head_stride_mult * batch);
        const std::uint64_t r_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(r_raw));
        TensorArena::Bind(r_raw, r_addr);
        EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(r_addr), reinterpret_cast<const void*>(w_addr),
                             ggml_nbytes(r_raw), cudaMemcpyDeviceToDevice),
                  cudaSuccess);
        ggml_tensor* r_merged = ggml_view_4d(ctx, r_raw, m, k, batch, 1, row_bytes, head_bytes,
                                             head_bytes * static_cast<std::size_t>(batch), 0);
        ggml_tensor* r_perm = ggml_permute(ctx, r_merged, 1, 0, 2, 3);
        ggml_tensor* r_cont = ggml_cont(ctx, r_perm);
        TensorArena::Bind(r_cont, Allocate(Memory::kDeviceVmm, ggml_nbytes(r_cont)));
        ggml_tensor* r_mul = ggml_mul_mat(ctx, r_cont, x);
        TensorArena::Bind(r_mul, Allocate(Memory::kDeviceVmm, ggml_nbytes(r_mul)));
        conts[static_cast<std::size_t>(r)] = r_cont;
        muls[static_cast<std::size_t>(r)] = r_mul;
      }
      AwaitLegacySetup();
      cudaEvent_t ev0{}, ev1{};
      ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
      ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
      for (int i = 0; i < 8; ++i) {
        ASSERT_TRUE(llmp::kernels::ggml::RunMulMatTransposedW(
                        launch, conts[static_cast<std::size_t>(i % kRing)],
                        muls[static_cast<std::size_t>(i % kRing)])
                        .has_value());
      }
      Finish();
      constexpr int kIters = 40;
      ASSERT_EQ(cudaEventRecord(ev0, stream), cudaSuccess);
      for (int i = 0; i < kIters; ++i) {
        ASSERT_TRUE(llmp::kernels::ggml::RunMulMatTransposedW(
                        launch, conts[static_cast<std::size_t>(i % kRing)],
                        muls[static_cast<std::size_t>(i % kRing)])
                        .has_value());
      }
      ASSERT_EQ(cudaEventRecord(ev1, stream), cudaSuccess);
      Finish();
      float total_ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&total_ms, ev0, ev1), cudaSuccess);
      ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
      ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
      const double us = (total_ms * 1000.0) / static_cast<double>(kIters);
      const double total_bytes = static_cast<double>(k * m * batch) * static_cast<double>(w_elem) +
                                 static_cast<double>(k * n * batch) * static_cast<double>(x_elem) +
                                 static_cast<double>(m * n * batch) * sizeof(float);
      const double gbps = (total_bytes / 1e9) / (us / 1e6);
      std::printf("Bench COLD %-31s : %7.2f us  (%6.1f GB/s, rel=%.2e)\n", label, us, gbps,
                  max_err);
    }
  }

  std::unique_ptr<VmmProvider> memory_;
  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_;
  std::uint64_t staging_ = 0;
  std::vector<void*> malloced_;
  struct Mapped {
    llmp::providers::ReservationId reservation;
    llmp::providers::BackingId backing;
    Bytes size;
  };
  std::vector<Mapped> mapped_;
};

TEST_F(GgmlCublasTest, TheHandleCarriesUpstreamsStateAndGgmlFindsIt) {
  EXPECT_EQ(CublasHandle::UpstreamWorkspace(1210), Bytes(32ULL << 20));
  EXPECT_EQ(CublasHandle::UpstreamWorkspace(860), Bytes(4ULL << 20));
  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  cublasMath_t math = CUBLAS_DEFAULT_MATH;
  ASSERT_EQ(cublasGetMathMode(handle->native(), &math), CUBLAS_STATUS_SUCCESS);
  EXPECT_EQ(math, CUBLAS_DEFAULT_MATH);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cublasGetStream(handle->native(), &stream), CUBLAS_STATUS_SUCCESS);
  EXPECT_EQ(static_cast<void*>(stream), handle->native_stream().handle);
  int sm_target = -1;
  ASSERT_EQ(cublasGetSmCountTarget(handle->native(), &sm_target), CUBLAS_STATUS_SUCCESS);
  EXPECT_EQ(sm_target, 0);  // cuBLAS's default: every SM

  auto launch = Launcher(handle.get());
  ASSERT_NE(launch, nullptr);
  EXPECT_EQ(launch->cublas(), handle.get());
  const auto looked_up = launch->Run(Bytes(0), [&handle](ggml_backend_cuda_context& context) {
    // What every GGML cuBLAS call site asks for.
    EXPECT_EQ(llmp::kernels::ggml::internal::CublasHandleOf(context), handle->native());
    EXPECT_FALSE(llmp::kernels::ggml::internal::HoldsCublasWorkspace(context));
  });
  EXPECT_TRUE(looked_up.has_value());
  launch.reset();  // before the handle it borrows
}

TEST_F(GgmlCublasTest, AHandleMustFitItsContextAndWorkspace) {
  // cuBLAS refuses a workspace aligned to less than 256 bytes.
  const std::uint64_t base = Vmm(BackingKind::kDevice, Bytes(4ULL << 20));
  const auto misaligned =
      CublasHandle::Create(0, *execution_, stream_, {.base = base + 128, .size = Bytes(1 << 20)});
  ASSERT_FALSE(misaligned.has_value());
  EXPECT_EQ(misaligned.error().error, KernelError::kRejected);

  // cuBLAS's own numerics switches would change the executed plan.
  for (const char* name : {"NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG"}) {
    ASSERT_EQ(setenv(name, "0", 1), 0);  // NOLINT(concurrency-mt-unsafe): one thread
    const auto switched =
        CublasHandle::Create(0, *execution_, stream_, {.base = base, .size = Bytes(1 << 20)});
    ASSERT_EQ(unsetenv(name), 0);  // NOLINT(concurrency-mt-unsafe)
    ASSERT_FALSE(switched.has_value()) << name;
    EXPECT_NE(switched.error().detail.find(name), std::string::npos) << switched.error().detail;
  }

  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  // A handle for another stream, or a scratch workspace inside the
  // handle's, is refused.
  const StreamId other = Checked(execution_->CreateStream());
  const auto elsewhere = LaunchContext::Create(
      0, *execution_, other, {.base = base, .size = Bytes(1 << 20)}, handle.get());
  ASSERT_FALSE(elsewhere.has_value());
  EXPECT_EQ(elsewhere.error().error, KernelError::kRejected);
  // Taking the stream counted as queued work: a fence releases it.
  Finish(other);
  ASSERT_TRUE(execution_->DestroyStream(other).has_value());
  const auto overlapping = LaunchContext::Create(
      0, *execution_, stream_, {.base = handle->workspace().base, .size = Bytes(1 << 20)},
      handle.get());
  ASSERT_FALSE(overlapping.has_value());
  EXPECT_EQ(overlapping.error().error, KernelError::kRejected);
}

TEST_F(GgmlCublasTest, OperandsMayNotOverlapAWorkspace) {
  auto handle = Handle();
  auto launch = Launcher(handle.get());
  auto arena = Checked(TensorArena::Create(8));
  ggml_context* context = arena.context();
  const std::uint64_t memory = Vmm(BackingKind::kDevice, Bytes(8ULL << 20));
  ggml_tensor* w = ggml_new_tensor_2d(context, GGML_TYPE_F16, kWidth, 1024);
  ggml_tensor* x = ggml_new_tensor_2d(context, GGML_TYPE_F32, kWidth, kTokens);
  TensorArena::Bind(x, memory);
  ggml_tensor* y = ggml_mul_mat(context, w, x);
  TensorArena::Bind(y, memory + (4ULL << 20));
  // Weights in the scratch would be overwritten by the input's F16 copy
  // before the GEMM read them; in the cuBLAS workspace, by cuBLAS.
  for (const std::uint64_t at : {launch->workspace().base, handle->workspace().base}) {
    TensorArena::Bind(w, at);
    const auto refused = llmp::kernels::ggml::MulMatCublas(*launch, y);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().error, KernelError::kRejected);
  }
  EXPECT_FALSE(launch->faulted());
  launch.reset();
}

TEST_F(GgmlCublasTest, DestructionRestoresTheCallersContext) {
  auto handle = Handle();
  CUcontext owner = nullptr;
  ASSERT_EQ(cuCtxGetCurrent(&owner), CUDA_SUCCESS);
  ASSERT_NE(owner, nullptr);
  // The handle is destroyed in its own context whatever is current, and
  // the caller's (here none) is current again afterwards.
  ASSERT_EQ(cuCtxSetCurrent(nullptr), CUDA_SUCCESS);
  handle.reset();
  CUcontext after = owner;
  ASSERT_EQ(cuCtxGetCurrent(&after), CUDA_SUCCESS);
  EXPECT_EQ(after, nullptr);
  ASSERT_EQ(cuCtxSetCurrent(owner), CUDA_SUCCESS);
}

// One cuBLAS product of each kind the Qwen2 plans use, in one memory.
struct Products {
  std::vector<float> linear;   // a projection, 32 rows: GemmEx, F16
  std::vector<float> kq;       // K·Q over grouped heads: batched pointers, F32
  std::vector<float> kqv;      // V·softmax: batched pointers, F16
  std::vector<float> strided;  // two heads without grouping: strided batched, F16
  std::vector<float> packed;   // K·Q with K gathered from a wider cache: packed conversion
  std::vector<float> single;   // one F32 matrix: Sgemm (F32)
  std::vector<float> bf16;     // BF16 weights: GemmEx, BF16 inputs, F32 output
  std::vector<float> samples;  // grouping within each of two samples: batched pointers
  std::vector<float> loose;    // weights 4-byte aligned: GemmEx on other kernels
};

constexpr std::int64_t kWideHeads = 3;  // KV heads in the wider cache

class GgmlCublasMemoryTest : public GgmlCublasTest {
 protected:
  Products Run(Memory memory) {
    auto arena = Checked(TensorArena::Create(64));
    ggml_context* context = arena.context();

    // A projection: F16 weights, F32 rows.
    std::vector<ggml_fp16_t> weights(kWidth * 1024);
    std::vector<float> rows(kWidth * kTokens);
    for (std::size_t i = 0; i < weights.size(); ++i) {
      weights[i] = ggml_fp32_to_fp16(Value(1, i) * 0.1f);
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
      rows[i] = Value(2, i);
    }
    ggml_tensor* w = ggml_new_tensor_2d(context, GGML_TYPE_F16, kWidth, 1024);
    ggml_tensor* x = ggml_new_tensor_2d(context, GGML_TYPE_F32, kWidth, kTokens);
    TensorArena::Bind(w, Allocate(memory, weights.size() * sizeof(ggml_fp16_t)));
    TensorArena::Bind(x, Allocate(memory, rows.size() * sizeof(float)));
    Upload(reinterpret_cast<std::uintptr_t>(w->data), weights.data(),
           weights.size() * sizeof(ggml_fp16_t));
    Upload(reinterpret_cast<std::uintptr_t>(x->data), rows.data(), rows.size() * sizeof(float));
    ggml_tensor* linear = ggml_mul_mat(context, w, x);
    TensorArena::Bind(linear, Allocate(memory, ggml_nbytes(linear)));

    // Attention without flash attention, as llama.cpp builds it: K and V
    // views of an F16 cache (V transposed), grouped over the query heads.
    std::vector<ggml_fp16_t> k_cache(kHeadDim * kKvHeads * kKvSize);
    std::vector<ggml_fp16_t> v_cache(kKvSize * kHeadDim * kKvHeads);
    std::vector<float> queries(kHeadDim * kHeads * kTokens);
    for (std::size_t i = 0; i < k_cache.size(); ++i) {
      k_cache[i] = ggml_fp32_to_fp16(Value(3, i));
      v_cache[i] = ggml_fp32_to_fp16(Value(4, i));
    }
    for (std::size_t i = 0; i < queries.size(); ++i) {
      queries[i] = Value(5, i) * 0.125f;
    }
    ggml_tensor* kc = ggml_new_tensor_2d(context, GGML_TYPE_F16, kHeadDim * kKvHeads, kKvSize);
    ggml_tensor* vc = ggml_new_tensor_2d(context, GGML_TYPE_F16, kKvSize, kHeadDim * kKvHeads);
    ggml_tensor* qt = ggml_new_tensor_3d(context, GGML_TYPE_F32, kHeadDim, kHeads, kTokens);
    TensorArena::Bind(kc, Allocate(memory, ggml_nbytes(kc)));
    TensorArena::Bind(vc, Allocate(memory, ggml_nbytes(vc)));
    TensorArena::Bind(qt, Allocate(memory, ggml_nbytes(qt)));
    Upload(reinterpret_cast<std::uintptr_t>(kc->data), k_cache.data(), ggml_nbytes(kc));
    Upload(reinterpret_cast<std::uintptr_t>(vc->data), v_cache.data(), ggml_nbytes(vc));
    Upload(reinterpret_cast<std::uintptr_t>(qt->data), queries.data(), ggml_nbytes(qt));
    ggml_tensor* k = ggml_permute(context,
                                  ggml_view_3d(context, kc, kHeadDim, kKvHeads, kKv,
                                               ggml_row_size(kc->type, kHeadDim), kc->nb[1], 0),
                                  0, 2, 1, 3);
    ggml_tensor* q = ggml_permute(context, qt, 0, 2, 1, 3);
    ggml_tensor* kq = ggml_mul_mat(context, k, q);
    EXPECT_TRUE(ggml_prec_set_acc(kq, GGML_PREC_F32));
    TensorArena::Bind(kq, Allocate(memory, ggml_nbytes(kq)));
    ggml_tensor* v =
        ggml_view_3d(context, vc, kKv, kHeadDim, kKvHeads, vc->nb[1], vc->nb[1] * kHeadDim, 0);
    ggml_tensor* kqv = ggml_mul_mat(context, v, kq);
    TensorArena::Bind(kqv, Allocate(memory, ggml_nbytes(kqv)));

    // Two heads each with their own keys: no grouping, packed operands.
    ggml_tensor* keys = ggml_new_tensor_3d(context, GGML_TYPE_F16, kHeadDim, kKv, kKvHeads);
    ggml_tensor* per_head = ggml_new_tensor_3d(context, GGML_TYPE_F32, kHeadDim, kTokens, kKvHeads);
    TensorArena::Bind(keys, reinterpret_cast<std::uintptr_t>(kc->data));  // same bytes
    TensorArena::Bind(per_head, reinterpret_cast<std::uintptr_t>(qt->data));
    ggml_tensor* strided = ggml_mul_mat(context, keys, per_head);
    TensorArena::Bind(strided, Allocate(memory, ggml_nbytes(strided)));

    // Two of three KV heads of a wider cache: the view has gaps, so the
    // path gathers it into packed rows (convert_nc).
    std::vector<ggml_fp16_t> wide_cache(kHeadDim * kWideHeads * kKvSize);
    for (std::size_t i = 0; i < wide_cache.size(); ++i) {
      wide_cache[i] = ggml_fp32_to_fp16(Value(6, i));
    }
    ggml_tensor* wc = ggml_new_tensor_2d(context, GGML_TYPE_F16, kHeadDim * kWideHeads, kKvSize);
    TensorArena::Bind(wc, Allocate(memory, ggml_nbytes(wc)));
    Upload(reinterpret_cast<std::uintptr_t>(wc->data), wide_cache.data(), ggml_nbytes(wc));
    ggml_tensor* gapped =
        ggml_permute(context,
                     ggml_view_3d(context, wc, kHeadDim, kKvHeads, kKv,
                                  ggml_row_size(wc->type, kHeadDim), wc->nb[1], 0),
                     0, 2, 1, 3);
    ggml_tensor* packed = ggml_mul_mat(context, gapped, q);
    EXPECT_TRUE(ggml_prec_set_acc(packed, GGML_PREC_F32));
    TensorArena::Bind(packed, Allocate(memory, ggml_nbytes(packed)));

    // One F32 matrix.
    std::vector<float> square(kHeadDim * 128);
    for (std::size_t i = 0; i < square.size(); ++i) {
      square[i] = Value(7, i);
    }
    ggml_tensor* sq = ggml_new_tensor_2d(context, GGML_TYPE_F32, kHeadDim, 128);
    TensorArena::Bind(sq, Allocate(memory, ggml_nbytes(sq)));
    Upload(reinterpret_cast<std::uintptr_t>(sq->data), square.data(), ggml_nbytes(sq));
    // Against the first head's rows alone: one matrix.
    ggml_tensor* first = ggml_view_2d(context, per_head, kHeadDim, kTokens, per_head->nb[1], 0);
    ggml_tensor* single = ggml_mul_mat(context, sq, first);
    TensorArena::Bind(single, Allocate(memory, ggml_nbytes(single)));

    // BF16 weights against the projection's rows.
    std::vector<ggml_bf16_t> brain(kWidth * 256);
    for (std::size_t i = 0; i < brain.size(); ++i) {
      brain[i] = ggml_fp32_to_bf16(Value(9, i) * 0.1f);
    }
    ggml_tensor* wb = ggml_new_tensor_2d(context, GGML_TYPE_BF16, kWidth, 256);
    TensorArena::Bind(wb, Allocate(memory, ggml_nbytes(wb)));
    Upload(reinterpret_cast<std::uintptr_t>(wb->data), brain.data(), ggml_nbytes(wb));
    ggml_tensor* bf16 = ggml_mul_mat(context, wb, x);
    TensorArena::Bind(bf16, Allocate(memory, ggml_nbytes(bf16)));

    // Two samples of four channels over two weight channels each.
    std::vector<ggml_fp16_t> sample_weights(kHeadDim * 128 * 2 * 2);
    std::vector<float> sample_rows(kHeadDim * kTokens * 4 * 2);
    for (std::size_t i = 0; i < sample_weights.size(); ++i) {
      sample_weights[i] = ggml_fp32_to_fp16(Value(10, i));
    }
    for (std::size_t i = 0; i < sample_rows.size(); ++i) {
      sample_rows[i] = Value(11, i);
    }
    ggml_tensor* sw = ggml_new_tensor_4d(context, GGML_TYPE_F16, kHeadDim, 128, 2, 2);
    ggml_tensor* sr = ggml_new_tensor_4d(context, GGML_TYPE_F32, kHeadDim, kTokens, 4, 2);
    TensorArena::Bind(sw, Allocate(memory, ggml_nbytes(sw)));
    TensorArena::Bind(sr, Allocate(memory, ggml_nbytes(sr)));
    Upload(reinterpret_cast<std::uintptr_t>(sw->data), sample_weights.data(), ggml_nbytes(sw));
    Upload(reinterpret_cast<std::uintptr_t>(sr->data), sample_rows.data(), ggml_nbytes(sr));
    ggml_tensor* samples = ggml_mul_mat(context, sw, sr);
    TensorArena::Bind(samples, Allocate(memory, ggml_nbytes(samples)));

    // F16 weights 4 bytes past a 256-byte boundary.
    ggml_tensor* lw = ggml_new_tensor_2d(context, GGML_TYPE_F16, kHeadDim, 128);
    TensorArena::Bind(lw, Allocate(memory, ggml_nbytes(lw) + 256) + 4);
    Upload(reinterpret_cast<std::uintptr_t>(lw->data), sample_weights.data(), ggml_nbytes(lw));
    ggml_tensor* loose = ggml_mul_mat(context, lw, first);
    TensorArena::Bind(loose, Allocate(memory, ggml_nbytes(loose)));

    auto handle = Handle();
    // Each product in a fresh context, so its peak is its own.
    const auto expect = [this, &handle](ggml_tensor* node, CublasGemm gemm, ggml_type compute,
                                        CublasOperand weights, std::uint64_t alignment) {
      auto launch = Launcher(handle.get());
      const auto plan = llmp::kernels::ggml::PlanMulMatCublas(*launch, node);
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      EXPECT_EQ(plan->gemm, gemm);
      EXPECT_EQ(plan->compute, compute);
      EXPECT_EQ(plan->weights, weights);
      EXPECT_EQ(plan->alignment, alignment);
      const auto ran = llmp::kernels::ggml::MulMatCublas(*launch, node);
      ASSERT_TRUE(ran.has_value()) << ran.error().detail;
      EXPECT_EQ(launch->scratch_peak().value(), plan->scratch);  // the bound is exact
      EXPECT_FALSE(launch->faulted());
    };
    // Alignments: 256 unless a row of 64 F16 elements (128 bytes: an input's
    // F16 copy or an F16 output row) or the loose weights set it. Since F11
    // F16 products write F32 rows on the GB10, so there kqv's 64 outputs a
    // row no longer set 128.
    expect(linear, CublasGemm::kGemmEx, GGML_TYPE_F16, CublasOperand::kDirect, 256);
    expect(kq, CublasGemm::kGemmBatchedEx, GGML_TYPE_F32, CublasOperand::kConverted, 256);
    expect(kqv, CublasGemm::kGemmBatchedEx, GGML_TYPE_F16, CublasOperand::kDirect,
           F16ProductsWriteF32() ? 256 : 128);
    expect(strided, CublasGemm::kGemmStridedBatchedEx, GGML_TYPE_F16, CublasOperand::kDirect, 128);
    expect(packed, CublasGemm::kGemmBatchedEx, GGML_TYPE_F32, CublasOperand::kPacked, 256);
    expect(single, CublasGemm::kSgemm, GGML_TYPE_F32, CublasOperand::kDirect, 256);
    expect(bf16, CublasGemm::kGemmEx, GGML_TYPE_BF16, CublasOperand::kDirect, 256);
    expect(samples, CublasGemm::kGemmBatchedEx, GGML_TYPE_F16, CublasOperand::kDirect, 128);
    expect(loose, CublasGemm::kGemmEx, GGML_TYPE_F16, CublasOperand::kDirect, 4);

    Products products{.linear = Download(reinterpret_cast<std::uintptr_t>(linear->data),
                                         static_cast<std::size_t>(ggml_nelements(linear))),
                      .kq = Download(reinterpret_cast<std::uintptr_t>(kq->data),
                                     static_cast<std::size_t>(ggml_nelements(kq))),
                      .kqv = Download(reinterpret_cast<std::uintptr_t>(kqv->data),
                                      static_cast<std::size_t>(ggml_nelements(kqv))),
                      .strided = Download(reinterpret_cast<std::uintptr_t>(strided->data),
                                          static_cast<std::size_t>(ggml_nelements(strided))),
                      .packed = Download(reinterpret_cast<std::uintptr_t>(packed->data),
                                         static_cast<std::size_t>(ggml_nelements(packed))),
                      .single = Download(reinterpret_cast<std::uintptr_t>(single->data),
                                         static_cast<std::size_t>(ggml_nelements(single))),
                      .bf16 = Download(reinterpret_cast<std::uintptr_t>(bf16->data),
                                       static_cast<std::size_t>(ggml_nelements(bf16))),
                      .samples = Download(reinterpret_cast<std::uintptr_t>(samples->data),
                                          static_cast<std::size_t>(ggml_nelements(samples))),
                      .loose = Download(reinterpret_cast<std::uintptr_t>(loose->data),
                                        static_cast<std::size_t>(ggml_nelements(loose)))};
    return products;
  }
};

TEST_F(GgmlCublasMemoryTest, HostAndDeviceVmmMatchCudaMallocBitForBit) {
  const Products control = Run(Memory::kCudaMalloc);
  for (const Memory memory : {Memory::kDeviceVmm, Memory::kHostVmm}) {
    const Products got = Run(memory);
    EXPECT_EQ(Bits(got.linear), Bits(control.linear));
    EXPECT_EQ(Bits(got.kq), Bits(control.kq));
    EXPECT_EQ(Bits(got.kqv), Bits(control.kqv));
    EXPECT_EQ(Bits(got.strided), Bits(control.strided));
    EXPECT_EQ(Bits(got.packed), Bits(control.packed));
    EXPECT_EQ(Bits(got.single), Bits(control.single));
    EXPECT_EQ(Bits(got.bf16), Bits(control.bf16));
    EXPECT_EQ(Bits(got.samples), Bits(control.samples));
    EXPECT_EQ(Bits(got.loose), Bits(control.loose));
  }

  // CPU references in double precision, from the values the device holds.
  std::vector<double> linear(1024 * kTokens);
  for (std::int64_t t = 0; t < kTokens; ++t) {
    for (std::int64_t o = 0; o < 1024; ++o) {
      double sum = 0.0;
      for (std::int64_t c = 0; c < kWidth; ++c) {
        sum += static_cast<double>(Half(1, static_cast<std::uint64_t>((o * kWidth) + c), 0.1f)) *
               Half(2, static_cast<std::uint64_t>((t * kWidth) + c), 1.0f);
      }
      linear[static_cast<std::size_t>((t * 1024) + o)] = sum;
    }
  }
  // K[cell][kv head][d] and Q[token][head][d], as uploaded.
  const auto key = [](std::int64_t cell, std::int64_t kv_head, std::int64_t d) {
    return static_cast<double>(
        Half(3, static_cast<std::uint64_t>((cell * kHeadDim * kKvHeads) + (kv_head * kHeadDim) + d),
             1.0f));
  };
  const auto query = [](std::int64_t token, std::int64_t head, std::int64_t d) {
    return static_cast<double>(
        Value(5, static_cast<std::uint64_t>((token * kHeadDim * kHeads) + (head * kHeadDim) + d)) *
        0.125f);
  };
  std::vector<double> kq(kKv * kTokens * kHeads);
  for (std::int64_t h = 0; h < kHeads; ++h) {
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t cell = 0; cell < kKv; ++cell) {
        double sum = 0.0;
        for (std::int64_t d = 0; d < kHeadDim; ++d) {
          sum += key(cell, h / (kHeads / kKvHeads), d) * query(t, h, d);
        }
        kq[static_cast<std::size_t>((((h * kTokens) + t) * kKv) + cell)] = sum;
      }
    }
  }
  // KQV reads KQ as the device computed it, rounded to F16 by the path.
  std::vector<double> kqv(kHeadDim * kTokens * kHeads);
  for (std::int64_t h = 0; h < kHeads; ++h) {
    const std::int64_t g = h / (kHeads / kKvHeads);
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t d = 0; d < kHeadDim; ++d) {
        double sum = 0.0;
        for (std::int64_t cell = 0; cell < kKv; ++cell) {
          const double value =
              Half(4, static_cast<std::uint64_t>((((g * kHeadDim) + d) * kKvSize) + cell), 1.0f);
          sum += value *
                 ggml_fp16_to_fp32(ggml_fp32_to_fp16(
                     control.kq[static_cast<std::size_t>((((h * kTokens) + t) * kKv) + cell)]));
        }
        kqv[static_cast<std::size_t>((((h * kTokens) + t) * kHeadDim) + d)] = sum;
      }
    }
  }
  // The same cache bytes as [head][cell][d] keys, and the query bytes as
  // [head][token][d] rows.
  std::vector<double> strided(kKv * kTokens * kKvHeads);
  for (std::int64_t h = 0; h < kKvHeads; ++h) {
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t cell = 0; cell < kKv; ++cell) {
        double sum = 0.0;
        for (std::int64_t d = 0; d < kHeadDim; ++d) {
          sum += static_cast<double>(Half(
                     3, static_cast<std::uint64_t>((((h * kKv) + cell) * kHeadDim) + d), 1.0f)) *
                 Value(5, static_cast<std::uint64_t>((((h * kTokens) + t) * kHeadDim) + d)) *
                 0.125f;
        }
        strided[static_cast<std::size_t>((((h * kTokens) + t) * kKv) + cell)] = sum;
      }
    }
  }
  // Heads 0 and 1 of the wider cache: K[cell][kv head][d] at a row of three.
  std::vector<double> packed(kKv * kTokens * kHeads);
  for (std::int64_t h = 0; h < kHeads; ++h) {
    for (std::int64_t t = 0; t < kTokens; ++t) {
      for (std::int64_t cell = 0; cell < kKv; ++cell) {
        double sum = 0.0;
        for (std::int64_t d = 0; d < kHeadDim; ++d) {
          const std::int64_t kv_head = h / (kHeads / kKvHeads);
          sum +=
              static_cast<double>(Half(6,
                                       static_cast<std::uint64_t>((cell * kHeadDim * kWideHeads) +
                                                                  (kv_head * kHeadDim) + d),
                                       1.0f)) *
              query(t, h, d);
        }
        packed[static_cast<std::size_t>((((h * kTokens) + t) * kKv) + cell)] = sum;
      }
    }
  }
  // The F32 matrix against the first head's rows.
  std::vector<double> single(128 * kTokens);
  for (std::int64_t t = 0; t < kTokens; ++t) {
    for (std::int64_t o = 0; o < 128; ++o) {
      double sum = 0.0;
      for (std::int64_t d = 0; d < kHeadDim; ++d) {
        sum += static_cast<double>(Value(7, static_cast<std::uint64_t>((o * kHeadDim) + d))) *
               Value(5, static_cast<std::uint64_t>((t * kHeadDim) + d)) * 0.125f;
      }
      single[static_cast<std::size_t>((t * 128) + o)] = sum;
    }
  }
  // BF16 weights and rows, accumulated in F32.
  std::vector<double> bf16(256 * kTokens);
  for (std::int64_t t = 0; t < kTokens; ++t) {
    for (std::int64_t o = 0; o < 256; ++o) {
      double sum = 0.0;
      for (std::int64_t c = 0; c < kWidth; ++c) {
        const auto w = static_cast<std::uint64_t>((o * kWidth) + c);
        const auto r = static_cast<std::uint64_t>((t * kWidth) + c);
        sum += static_cast<double>(ggml_bf16_to_fp32(ggml_fp32_to_bf16(Value(9, w) * 0.1f))) *
               ggml_bf16_to_fp32(ggml_fp32_to_bf16(Value(2, r)));
      }
      bf16[static_cast<std::size_t>((t * 256) + o)] = sum;
    }
  }
  // Sample s, channel c reads weight channel c / 2 of the same sample.
  std::vector<double> samples(128 * kTokens * 4 * 2);
  for (std::int64_t s = 0; s < 2; ++s) {
    for (std::int64_t c = 0; c < 4; ++c) {
      for (std::int64_t t = 0; t < kTokens; ++t) {
        for (std::int64_t o = 0; o < 128; ++o) {
          double sum = 0.0;
          for (std::int64_t d = 0; d < kHeadDim; ++d) {
            const auto w =
                static_cast<std::uint64_t>((((((s * 2) + (c / 2)) * 128) + o) * kHeadDim) + d);
            const auto r =
                static_cast<std::uint64_t>((((((s * 4) + c) * kTokens) + t) * kHeadDim) + d);
            sum += static_cast<double>(Half(10, w, 1.0f)) * Value(11, r);
          }
          samples[static_cast<std::size_t>((((((s * 4) + c) * kTokens) + t) * 128) + o)] = sum;
        }
      }
    }
  }
  // The loose weights hold the first 64 × 128 sample weights.
  std::vector<double> loose(128 * kTokens);
  for (std::int64_t t = 0; t < kTokens; ++t) {
    for (std::int64_t o = 0; o < 128; ++o) {
      double sum = 0.0;
      for (std::int64_t d = 0; d < kHeadDim; ++d) {
        sum += static_cast<double>(Half(10, static_cast<std::uint64_t>((o * kHeadDim) + d), 1.0f)) *
               Value(5, static_cast<std::uint64_t>((t * kHeadDim) + d)) * 0.125f;
      }
      loose[static_cast<std::size_t>((t * 128) + o)] = sum;
    }
  }
  // F32 accumulation for every product (F16 ones too on the GB10, since F11). These
  // catch a misplaced operand, head or stride, which is off by O(1).
  EXPECT_LT(Worst(control.linear, linear), 5e-2);
  EXPECT_LT(Worst(control.kq, kq), 1e-2);
  EXPECT_LT(Worst(control.kqv, kqv), 5e-2);
  EXPECT_LT(Worst(control.strided, strided), 5e-2);
  EXPECT_LT(Worst(control.packed, packed), 1e-2);
  EXPECT_LT(Worst(control.single, single), 1e-2);
  EXPECT_LT(Worst(control.bf16, bf16), 1e-2);
  EXPECT_LT(Worst(control.samples, samples), 5e-2);
  EXPECT_LT(Worst(control.loose, loose), 5e-2);
}

// The output head's pool peaks: the F16 copy of its input. The F16 output
// temporary the FP16 bridge recorded in P0 (docs/experiments/backend-proof-p0/
// README.md, "FP16 executed plan and workspace") is gone since F11: F16
// products accumulate and write F32 on the GB10 (mul_mat_cublas.cu F32Output).
TEST_F(GgmlCublasTest, TheOutputHeadDrawsTheRecordedPoolPeaks) {
  auto arena = Checked(TensorArena::Create(8));
  ggml_tensor* head = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F16, kWidth, kVocab);
  TensorArena::Bind(head, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(head))));
  // Zeros would do; the values only have to be finite.
  const std::vector<ggml_fp16_t> zeros(static_cast<std::size_t>(kWidth) * 4096,
                                       ggml_fp32_to_fp16(0.0f));
  for (std::size_t done = 0; done < ggml_nbytes(head); done += zeros.size() * 2) {
    Upload(reinterpret_cast<std::uintptr_t>(head->data) + done, zeros.data(),
           std::min(zeros.size() * 2, ggml_nbytes(head) - done));
  }
  auto handle = Handle();
  // F32 output: the F16 copy of the input alone; F16 output (upstream, off
  // the GB10): that copy plus the F16 output temporary.
  const bool f32_output = F16ProductsWriteF32();
  const auto peaks = f32_output ? std::array{std::pair<std::int64_t, std::uint64_t>{17, 30'464},
                                             std::pair<std::int64_t, std::uint64_t>{32, 57'344}}
                                : std::array{std::pair<std::int64_t, std::uint64_t>{17, 5'196'288},
                                             std::pair<std::int64_t, std::uint64_t>{32, 9'781'248}};
  for (const auto& [rows, peak] : peaks) {
    ggml_tensor* x = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, kWidth, rows);
    TensorArena::Bind(x, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(x))));
    Upload(reinterpret_cast<std::uintptr_t>(x->data), zeros.data(), ggml_nbytes(x));
    ggml_tensor* logits = ggml_mul_mat(arena.context(), head, x);
    TensorArena::Bind(logits, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(logits))));
    auto launch = Launcher(handle.get());
    const auto plan = llmp::kernels::ggml::PlanMulMatCublas(*launch, logits);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->gemm, CublasGemm::kGemmEx);
    EXPECT_EQ(plan->weights, CublasOperand::kDirect);
    EXPECT_EQ(plan->input, CublasOperand::kConverted);
    EXPECT_EQ(plan->f32_output, f32_output);
    EXPECT_EQ(plan->alignment, 256U);
    EXPECT_EQ(plan->scratch, peak) << rows;
    ASSERT_TRUE(llmp::kernels::ggml::MulMatCublas(*launch, logits).has_value());
    EXPECT_EQ(launch->scratch_peak(), Bytes(peak)) << rows;
    const std::vector<float> got =
        Download(reinterpret_cast<std::uintptr_t>(logits->data), static_cast<std::size_t>(kVocab));
    EXPECT_TRUE(std::ranges::all_of(got, [](float v) { return v == 0.0f; }));
  }
}

TEST_F(GgmlCublasTest, WhatThePathCannotRunIsRefusedBeforeLaunch) {
  auto arena = Checked(TensorArena::Create(16));
  ggml_context* context = arena.context();
  const std::uint64_t memory = Vmm(BackingKind::kDevice, Bytes(64ULL << 20));
  ggml_tensor* w = ggml_new_tensor_2d(context, GGML_TYPE_F16, kWidth, 1024);
  ggml_tensor* x = ggml_new_tensor_2d(context, GGML_TYPE_F32, kWidth, kTokens);
  TensorArena::Bind(w, memory);
  TensorArena::Bind(x, memory + (8ULL << 20));
  ggml_tensor* y = ggml_mul_mat(context, w, x);
  TensorArena::Bind(y, memory + (16ULL << 20));

  // Without a handle GGML would create its own, with its own workspace.
  auto bare = Launcher(nullptr);
  const auto no_handle = llmp::kernels::ggml::MulMatCublas(*bare, y);
  ASSERT_FALSE(no_handle.has_value());
  EXPECT_EQ(no_handle.error().error, KernelError::kRejected);
  EXPECT_FALSE(bare->faulted());

  auto handle = Handle();
  // Scratch short of the F16 input copy (1.75 MiB; the F32 output is the
  // node's own since F11).
  auto tight = Launcher(handle.get(), Bytes(1ULL << 20));
  ggml_tensor* wide = ggml_new_tensor_2d(context, GGML_TYPE_F32, kWidth, 1024);
  TensorArena::Bind(wide, memory + (24ULL << 20));
  ggml_tensor* big = ggml_mul_mat(context, w, wide);
  TensorArena::Bind(big, memory + (40ULL << 20));
  const auto too_big = llmp::kernels::ggml::MulMatCublas(*tight, big);
  ASSERT_FALSE(too_big.has_value());
  EXPECT_EQ(too_big.error().error, KernelError::kRejected);
  EXPECT_FALSE(tight->faulted());

  auto launch = Launcher(handle.get());
  // Sixteen rows go to MMF upstream, one to MMVF: not this path's.
  for (const std::int64_t rows : {16, 1}) {
    ggml_tensor* narrow = ggml_view_2d(context, x, kWidth, rows, x->nb[1], 0);
    ggml_tensor* product = ggml_mul_mat(context, w, narrow);
    TensorArena::Bind(product, memory + (16ULL << 20));
    const auto refused = llmp::kernels::ggml::MulMatCublas(*launch, product);
    ASSERT_FALSE(refused.has_value()) << rows;
    EXPECT_EQ(refused.error().error, KernelError::kRejected);
  }
  EXPECT_FALSE(launch->faulted());
  launch.reset();
  tight.reset();
}

void FillQ1_0(std::span<std::byte> bytes, std::int64_t elements) {
  const std::size_t n_blocks = static_cast<std::size_t>(elements / 128);
  for (std::size_t b = 0; b < n_blocks; ++b) {
    auto blk = bytes.subspan(b * 18, 18);
    const float scale_val = 0.02f + 0.005f * static_cast<float>((b % 7) + 1);
    const ggml_fp16_t scale_fp16 = ggml_fp32_to_fp16(scale_val);
    std::memcpy(blk.data(), &scale_fp16, sizeof(scale_fp16));
    for (std::size_t i = 2; i < 18; ++i) {
      blk[i] = static_cast<std::byte>((b * 31 + i * 17) & 0xFF);
    }
  }
}

void FillIQ1_M(std::span<std::byte> bytes, std::int64_t elements) {
  const std::size_t n_blocks = static_cast<std::size_t>(elements / 256);
  for (std::size_t b = 0; b < n_blocks; ++b) {
    auto blk = bytes.subspan(b * 56, 56);
    for (std::size_t i = 0; i < 48; ++i) {
      blk[i] = static_cast<std::byte>((b * 19 + i * 23) & 0xFF);
    }
    for (std::size_t i = 48; i < 56; ++i) {
      blk[i] = static_cast<std::byte>((b * 13 + i * 7) & 0xFF);
    }
    const std::uint16_t target_scale = 0x2400U;
    for (std::size_t nibble = 0; nibble < 4; ++nibble) {
      auto& high = blk[49 + 2 * nibble];
      high = (high & static_cast<std::byte>(0x0F)) |
             static_cast<std::byte>(((target_scale >> (4 * nibble)) & 0x0FU) << 4U);
    }
  }
}

void FillQ8_1(std::span<std::byte> bytes, std::int64_t elements) {
  const std::size_t n_blocks = static_cast<std::size_t>(elements / 32);
  for (std::size_t b = 0; b < n_blocks; ++b) {
    auto blk = bytes.subspan(b * 36, 36);
    const float scale_val = 0.01f + 0.002f * static_cast<float>((b % 5) + 1);
    const ggml_fp16_t scale_fp16 = ggml_fp32_to_fp16(scale_val);
    std::memcpy(blk.data(), &scale_fp16, sizeof(scale_fp16));
    const ggml_fp16_t s_fp16 = 0;
    std::memcpy(blk.data() + 2, &s_fp16, sizeof(s_fp16));
    for (std::size_t i = 4; i < 36; ++i) {
      blk[i] = static_cast<std::byte>((b * 13 + i * 7) & 0x7F);
    }
  }
}

void FillQ8_K(std::span<std::byte> bytes, std::int64_t elements) {
  const std::size_t n_blocks = static_cast<std::size_t>(elements / 256);
  for (std::size_t b = 0; b < n_blocks; ++b) {
    auto blk = bytes.subspan(b * 292, 292);
    const float scale_val = 0.005f + 0.001f * static_cast<float>((b % 4) + 1);
    std::memcpy(blk.data(), &scale_val, sizeof(scale_val));
    for (std::size_t i = 4; i < 4 + 256; ++i) {
      blk[i] = static_cast<std::byte>((b * 17 + i * 11) & 0x7F);
    }
    std::memset(blk.data() + 260, 0, 32);
  }
}

void FillTQ1_0(std::span<std::byte> bytes, std::int64_t elements) {
  const std::size_t n_blocks = static_cast<std::size_t>(elements / 256);
  for (std::size_t b = 0; b < n_blocks; ++b) {
    auto blk = bytes.subspan(b * 54, 54);
    for (std::size_t i = 0; i < 48; ++i) {
      blk[i] = static_cast<std::byte>((b * 17 + i * 11) & 0xFF);
    }
    for (std::size_t i = 48; i < 52; ++i) {
      blk[i] = static_cast<std::byte>((b * 7 + i * 13) & 0xFF);
    }
    const float scale_val = 0.02f + 0.003f * static_cast<float>((b % 5) + 1);
    const ggml_fp16_t scale_fp16 = ggml_fp32_to_fp16(scale_val);
    std::memcpy(blk.data() + 52, &scale_fp16, sizeof(scale_fp16));
  }
}

void FillTQ2_0(std::span<std::byte> bytes, std::int64_t elements) {
  const std::size_t n_blocks = static_cast<std::size_t>(elements / 256);
  for (std::size_t b = 0; b < n_blocks; ++b) {
    auto blk = bytes.subspan(b * 66, 66);
    for (std::size_t i = 0; i < 64; ++i) {
      blk[i] = static_cast<std::byte>((b * 23 + i * 19) & 0xFF);
    }
    const float scale_val = 0.015f + 0.004f * static_cast<float>((b % 5) + 1);
    const ggml_fp16_t scale_fp16 = ggml_fp32_to_fp16(scale_val);
    std::memcpy(blk.data() + 64, &scale_fp16, sizeof(scale_fp16));
  }
}

void FillWeight(ggml_type type, std::span<std::byte> bytes, std::int64_t elements) {
  switch (type) {
    case GGML_TYPE_Q1_0:
      FillQ1_0(bytes, elements);
      break;
    case GGML_TYPE_IQ1_M:
      FillIQ1_M(bytes, elements);
      break;
    case GGML_TYPE_Q8_1:
      FillQ8_1(bytes, elements);
      break;
    case GGML_TYPE_Q8_K:
      FillQ8_K(bytes, elements);
      break;
    case GGML_TYPE_TQ1_0:
      FillTQ1_0(bytes, elements);
      break;
    case GGML_TYPE_TQ2_0:
      FillTQ2_0(bytes, elements);
      break;
    default:
      break;
  }
}

std::vector<float> DequantizeCpu(ggml_type type, const void* data, std::int64_t elements) {
  std::vector<float> out(static_cast<std::size_t>(elements));
  const auto* traits = ggml_get_type_traits(type);
  if (traits != nullptr && traits->to_float != nullptr) {
    traits->to_float(data, out.data(), elements);
  } else if (type == GGML_TYPE_Q8_1 || type == GGML_TYPE_Q8_K) {
    const auto enc = (type == GGML_TYPE_Q8_1) ? Encoding::kQ8_1 : Encoding::kQ8_K;
    const auto& g = *llmp::format::Info(enc).ggml;
    const std::uint64_t bytes =
        (static_cast<std::uint64_t>(elements) / g.block_elements) * g.block_bytes;
    const llmp::kernels::reference::PartView part{
        .role = llmp::format::PartRole::kData,
        .bytes = std::span(static_cast<const std::byte*>(data), bytes)};
    llmp::format::TensorFormat fmt;
    fmt.encoding = enc;
    fmt.layout = Layout::kGgmlBlocks;
    fmt.shape = *llmp::format::ShapeOf(
        std::array<std::uint64_t, 3>{static_cast<std::uint64_t>(elements), 1, 1});
    const auto decoded =
        llmp::kernels::reference::DecodeRows(fmt, std::span(&part, 1), 0, 0, 1, out);
    EXPECT_TRUE(decoded.has_value());
  }
  return out;
}

std::vector<double> GemmReference(const std::vector<float>& w_f32, const std::vector<float>& x_f32,
                                  std::int64_t k, std::int64_t n, std::int64_t rows,
                                  std::int64_t batch, bool broadcast_w) {
  std::vector<double> y(static_cast<std::size_t>(n * rows * batch));
  for (std::int64_t b = 0; b < batch; ++b) {
    const std::int64_t wb = broadcast_w ? 0 : b;
    for (std::int64_t r = 0; r < rows; ++r) {
      for (std::int64_t c = 0; c < n; ++c) {
        double sum = 0.0;
        for (std::int64_t i = 0; i < k; ++i) {
          sum += static_cast<double>(w_f32[static_cast<std::size_t>((wb * n + c) * k + i)]) *
                 static_cast<double>(x_f32[static_cast<std::size_t>((b * rows + r) * k + i)]);
        }
        y[static_cast<std::size_t>((b * rows + r) * n + c)] = sum;
      }
    }
  }
  return y;
}

double CosineSimilarity(const std::vector<float>& got, const std::vector<double>& want) {
  if (got.size() != want.size() || got.empty()) return 0.0;
  double dot = 0.0, norm_got = 0.0, norm_want = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    dot += static_cast<double>(got[i]) * want[i];
    norm_got += static_cast<double>(got[i]) * static_cast<double>(got[i]);
    norm_want += want[i] * want[i];
  }
  if (norm_got <= 0.0 || norm_want <= 0.0) return 0.0;
  return dot / (std::sqrt(norm_got) * std::sqrt(norm_want));
}

TEST_F(GgmlCublasTest, PlanAndRunMulMatCublasQDirectMatchesCpuReference) {
  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  auto launch = Launcher(handle.get(), Bytes(64ULL << 20));
  ASSERT_NE(launch, nullptr);

  for (const ggml_type type : {GGML_TYPE_Q1_0, GGML_TYPE_IQ1_M, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0,
                               GGML_TYPE_Q8_1, GGML_TYPE_Q8_K}) {
    SCOPED_TRACE(ggml_type_name(type));
    const std::int64_t k = 256;
    const std::int64_t n = 128;

    for (const std::int64_t rows : {1, 16, 64, 128}) {
      SCOPED_TRACE(rows);
      auto arena = Checked(TensorArena::Create(16));
      ggml_context* context = arena.context();

      ggml_tensor* w = ggml_new_tensor_2d(context, type, k, n);
      ggml_tensor* x = ggml_new_tensor_2d(context, GGML_TYPE_F32, k, rows);
      TensorArena::Bind(w, Allocate(Memory::kDeviceVmm, ggml_nbytes(w)));
      TensorArena::Bind(x, Allocate(Memory::kDeviceVmm, ggml_nbytes(x)));

      std::vector<std::byte> w_host(ggml_nbytes(w));
      FillWeight(type, w_host, k * n);
      Upload(reinterpret_cast<std::uintptr_t>(w->data), w_host.data(), w_host.size());

      std::vector<float> x_host(static_cast<std::size_t>(k * rows));
      for (std::size_t i = 0; i < x_host.size(); ++i) {
        x_host[i] = Value(7, i) * 0.1f;
      }
      Upload(reinterpret_cast<std::uintptr_t>(x->data), x_host.data(),
             x_host.size() * sizeof(float));

      ggml_tensor* out = ggml_mul_mat(context, w, x);
      TensorArena::Bind(out, Allocate(Memory::kDeviceVmm, ggml_nbytes(out)));

      const auto plan = llmp::kernels::ggml::PlanMulMatCublasQ(*launch, out);
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      EXPECT_EQ(plan->weights, CublasOperand::kConverted);
      EXPECT_GT(plan->scratch, 0U);

      const auto ran = llmp::kernels::ggml::MulMatCublasQ(*launch, out);
      ASSERT_TRUE(ran.has_value()) << ran.error().detail;
      Finish();

      const std::vector<float> got =
          Download(reinterpret_cast<std::uintptr_t>(out->data), static_cast<std::size_t>(n * rows));
      const std::vector<float> w_f32 = DequantizeCpu(type, w_host.data(), k * n);
      const std::vector<double> want = GemmReference(w_f32, x_host, k, n, rows, 1, false);

      EXPECT_LT(Worst(got, want), 2e-2);
      EXPECT_GE(CosineSimilarity(got, want), 0.9999);
    }

    // Batched product with broadcast weights: w is [k, n, 1], x is [k, 32, 2].
    {
      const std::int64_t rows = 32;
      const std::int64_t batch = 2;
      SCOPED_TRACE(std::format("batched {}", ggml_type_name(type)));
      auto arena = Checked(TensorArena::Create(16));
      ggml_context* context = arena.context();

      ggml_tensor* w = ggml_new_tensor_3d(context, type, k, n, 1);
      ggml_tensor* x = ggml_new_tensor_3d(context, GGML_TYPE_F32, k, rows, batch);
      TensorArena::Bind(w, Allocate(Memory::kDeviceVmm, ggml_nbytes(w)));
      TensorArena::Bind(x, Allocate(Memory::kDeviceVmm, ggml_nbytes(x)));

      std::vector<std::byte> w_host(ggml_nbytes(w));
      FillWeight(type, w_host, k * n);
      Upload(reinterpret_cast<std::uintptr_t>(w->data), w_host.data(), w_host.size());

      std::vector<float> x_host(static_cast<std::size_t>(k * rows * batch));
      for (std::size_t i = 0; i < x_host.size(); ++i) {
        x_host[i] = Value(11, i) * 0.1f;
      }
      Upload(reinterpret_cast<std::uintptr_t>(x->data), x_host.data(),
             x_host.size() * sizeof(float));

      ggml_tensor* out = ggml_mul_mat(context, w, x);
      TensorArena::Bind(out, Allocate(Memory::kDeviceVmm, ggml_nbytes(out)));

      const auto plan = llmp::kernels::ggml::PlanMulMatCublasQ(*launch, out);
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      EXPECT_EQ(plan->weights, CublasOperand::kConverted);
      EXPECT_EQ(plan->gemm, CublasGemm::kGemmBatchedEx);
      EXPECT_GT(plan->scratch, 0U);

      const auto ran = llmp::kernels::ggml::MulMatCublasQ(*launch, out);
      ASSERT_TRUE(ran.has_value()) << ran.error().detail;
      Finish();

      const std::vector<float> got = Download(reinterpret_cast<std::uintptr_t>(out->data),
                                              static_cast<std::size_t>(n * rows * batch));
      const std::vector<float> w_f32 = DequantizeCpu(type, w_host.data(), k * n);
      const std::vector<double> want = GemmReference(w_f32, x_host, k, n, rows, batch, true);

      EXPECT_LT(Worst(got, want), 2e-2);
      EXPECT_GE(CosineSimilarity(got, want), 0.9999);
    }
  }
}

TEST_F(GgmlCublasTest, MulMatCublasQPlannerSelectsPrefillAndExecutesBoundGraph) {
  if (!llmp::kernels::ggml::CompiledFor(121))
    GTEST_SKIP()
        << "plans for sm_121; this build has no sm_121 code (narrow LLMP_CUDA_ARCHITECTURES)";
  std::vector<llmp::execution::Implementation> impls = llmp::kernels::ggml::Implementations();
  for (const auto& impl : llmp::kernels::decode::Implementations()) {
    impls.push_back(impl);
  }
  auto reg = llmp::execution::Registry::Create(impls);
  ASSERT_TRUE(reg.has_value());

  // 1. IQ1_M candidate selection:
  {
    const std::array operands{OperandFormat{.operand = 0,
                                            .encoding = Encoding::kIQ1_M,
                                            .layout = Layout::kGgmlBlocks,
                                            .ne = {256, 128, 1, 1}},
                              OperandFormat{.operand = 1,
                                            .encoding = Encoding::kF32,
                                            .layout = Layout::kDense,
                                            .ne = {256, 8, 1, 1}},
                              OperandFormat{.operand = llmp::execution::kOutputOperand,
                                            .encoding = Encoding::kF32,
                                            .layout = Layout::kDense,
                                            .ne = {128, 8, 1, 1}}};

    // Decode query (rows = 8 <= max_decode_rows = 8):
    CapabilityQuery decode_q{.op = Primitive(Op::kMatMul),
                             .operands = operands,
                             .rows = 8,
                             .k = 256,
                             .n = 128,
                             .arch = 121,
                             .features = llmp::execution::kBf16Mma,
                             .policy = {.max_decode_rows = 8}};
    auto best_decode = llmp::execution::BestCandidate(*reg, decode_q);
    ASSERT_TRUE(best_decode.has_value());
    EXPECT_NE(reg->at(*best_decode).name, "ggml.mul_mat.cublas_q");
    EXPECT_TRUE(reg->at(*best_decode).name.starts_with("llmp.decode."));

    // Prefill query (rows = 32 > max_decode_rows = 8):
    // For IQ1_M, priority_for returns 2, beating llmp.decode.matrix_fma.iq1_m (priority 1).
    std::array prefill_operands = operands;
    prefill_operands[1].ne[1] = 32;
    prefill_operands[2].ne[1] = 32;
    CapabilityQuery prefill_q{.op = Primitive(Op::kMatMul),
                              .operands = prefill_operands,
                              .rows = 32,
                              .k = 256,
                              .n = 128,
                              .arch = 121,
                              .features = llmp::execution::kBf16Mma,
                              .policy = {.max_decode_rows = 8}};
    auto best_prefill = llmp::execution::BestCandidate(*reg, prefill_q);
    ASSERT_TRUE(best_prefill.has_value());
    EXPECT_EQ(reg->at(*best_prefill).name, "ggml.mul_mat.cublas_q");
  }

  // 2. Q1_0 candidate selection:
  {
    const std::array operands{OperandFormat{.operand = 0,
                                            .encoding = Encoding::kQ1_0,
                                            .layout = Layout::kGgmlBlocks,
                                            .ne = {256, 128, 1, 1}},
                              OperandFormat{.operand = 1,
                                            .encoding = Encoding::kF32,
                                            .layout = Layout::kDense,
                                            .ne = {256, 32, 1, 1}},
                              OperandFormat{.operand = llmp::execution::kOutputOperand,
                                            .encoding = Encoding::kF32,
                                            .layout = Layout::kDense,
                                            .ne = {128, 32, 1, 1}}};

    // On sm_80+ with kBf16Mma, llmp.decode.matrix.q1_0 has priority 2 and beats cublas_q (priority
    // 1):
    CapabilityQuery mma_q{.op = Primitive(Op::kMatMul),
                          .operands = operands,
                          .rows = 32,
                          .k = 256,
                          .n = 128,
                          .arch = 121,
                          .features = llmp::execution::kBf16Mma,
                          .policy = {.max_decode_rows = 8}};
    auto best_mma = llmp::execution::BestCandidate(*reg, mma_q);
    ASSERT_TRUE(best_mma.has_value());
    EXPECT_EQ(reg->at(*best_mma).name, "llmp.decode.matrix.q1_0.ggml_blocks");

    // Without kBf16Mma (or on arch < 80), priority_for returns 2, and llmp.decode.matrix.q1_0 is
    // rejected:
    CapabilityQuery no_mma_q{.op = Primitive(Op::kMatMul),
                             .operands = operands,
                             .rows = 32,
                             .k = 256,
                             .n = 128,
                             .arch = 121,
                             .features = 0,
                             .policy = {.max_decode_rows = 8}};
    auto best_no_mma = llmp::execution::BestCandidate(*reg, no_mma_q);
    ASSERT_TRUE(best_no_mma.has_value());
    EXPECT_EQ(reg->at(*best_no_mma).name, "ggml.mul_mat.cublas_q");
  }

  // 3. Q8_K candidate selection:
  {
    const std::array operands{OperandFormat{.operand = 0,
                                            .encoding = Encoding::kQ8_K,
                                            .layout = Layout::kGgmlBlocks,
                                            .ne = {256, 128, 1, 1}},
                              OperandFormat{.operand = 1,
                                            .encoding = Encoding::kF32,
                                            .layout = Layout::kDense,
                                            .ne = {256, 8, 1, 1}},
                              OperandFormat{.operand = llmp::execution::kOutputOperand,
                                            .encoding = Encoding::kF32,
                                            .layout = Layout::kDense,
                                            .ne = {128, 8, 1, 1}}};

    // Decode query (rows = 8 <= max_decode_rows = 8):
    CapabilityQuery decode_q{.op = Primitive(Op::kMatMul),
                             .operands = operands,
                             .rows = 8,
                             .k = 256,
                             .n = 128,
                             .arch = 121,
                             .features = llmp::execution::kBf16Mma,
                             .policy = {.max_decode_rows = 8}};
    auto best_decode = llmp::execution::BestCandidate(*reg, decode_q);
    ASSERT_TRUE(best_decode.has_value());
    EXPECT_NE(reg->at(*best_decode).name, "ggml.mul_mat.cublas_q");
    EXPECT_TRUE(reg->at(*best_decode).name.starts_with("llmp.decode."));

    // Prefill query (rows = 32 > max_decode_rows = 8):
    // For Q8_K, priority_for returns 2, beating llmp.decode.matrix_fma.q8_k (priority 1).
    std::array prefill_operands = operands;
    prefill_operands[1].ne[1] = 32;
    prefill_operands[2].ne[1] = 32;
    CapabilityQuery prefill_q{.op = Primitive(Op::kMatMul),
                              .operands = prefill_operands,
                              .rows = 32,
                              .k = 256,
                              .n = 128,
                              .arch = 121,
                              .features = llmp::execution::kBf16Mma,
                              .policy = {.max_decode_rows = 8}};
    auto best_prefill = llmp::execution::BestCandidate(*reg, prefill_q);
    ASSERT_TRUE(best_prefill.has_value());
    EXPECT_EQ(reg->at(*best_prefill).name, "ggml.mul_mat.cublas_q");
  }

  // 4. BoundGraph execution with ggml.mul_mat.cublas_q for all 6 types:
  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  auto launch = Launcher(handle.get(), Bytes(64ULL << 20));
  ASSERT_NE(launch, nullptr);

  for (const auto [enc, type] :
       {std::pair{Encoding::kQ1_0, GGML_TYPE_Q1_0}, std::pair{Encoding::kIQ1_M, GGML_TYPE_IQ1_M},
        std::pair{Encoding::kTQ1_0, GGML_TYPE_TQ1_0}, std::pair{Encoding::kTQ2_0, GGML_TYPE_TQ2_0},
        std::pair{Encoding::kQ8_1, GGML_TYPE_Q8_1}, std::pair{Encoding::kQ8_K, GGML_TYPE_Q8_K}}) {
    const std::int64_t rows = (enc == Encoding::kQ1_0) ? 32 : 64;
    auto arena = Checked(TensorArena::Create(16));
    ggml_context* ctx = arena.context();
    const std::int64_t k = 256, n = 128;
    ggml_tensor* w = ggml_new_tensor_2d(ctx, type, k, n);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
    ggml_tensor* out = ggml_mul_mat(ctx, w, x);

    TensorArena::Bind(w, Allocate(Memory::kDeviceVmm, ggml_nbytes(w)));
    TensorArena::Bind(x, Allocate(Memory::kDeviceVmm, ggml_nbytes(x)));
    TensorArena::Bind(out, Allocate(Memory::kDeviceVmm, ggml_nbytes(out)));

    std::vector<std::byte> w_host(ggml_nbytes(w));
    FillWeight(type, w_host, k * n);
    Upload(reinterpret_cast<std::uintptr_t>(w->data), w_host.data(), w_host.size());

    std::vector<float> x_host(static_cast<std::size_t>(k * rows), 0.05f);
    Upload(reinterpret_cast<std::uintptr_t>(x->data), x_host.data(), x_host.size() * sizeof(float));

    GraphPlan plan;
    plan.steps.push_back(
        {.operation = Primitive(Op::kMatMul), .implementation = kMulMatCublasQ, .nodes = {out}});

    auto scratch = PlanScratch(*launch, plan);
    ASSERT_TRUE(scratch.has_value());
    EXPECT_GT(*scratch, 0U);

    auto bound = BoundGraph::Bind(*reg, plan);
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;

    auto ran = bound->Run(*launch);
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;
    Finish();

    auto out_vals =
        Download(reinterpret_cast<std::uintptr_t>(out->data), static_cast<std::size_t>(n * rows));
    EXPECT_TRUE(std::ranges::all_of(out_vals, [](float v) { return std::isfinite(v); }));
  }
}

TEST_F(GgmlCublasTest, FormatCoverageAllAcceptedFormatsHaveDevicePaths) {
  if (!llmp::kernels::ggml::CompiledFor(121))
    GTEST_SKIP()
        << "plans for sm_121; this build has no sm_121 code (narrow LLMP_CUDA_ARCHITECTURES)";
  std::vector<llmp::execution::Implementation> impls = llmp::kernels::ggml::Implementations();
  for (const auto& impl : llmp::kernels::decode::Implementations()) {
    impls.push_back(impl);
  }
  for (const auto& impl : llmp::kernels::exl3::Implementations()) {
    impls.push_back(impl);
  }
  auto reg = llmp::execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value()) << reg.error().detail;

  const auto rows = llmp::execution::FormatCoverage(*reg, 121, llmp::execution::FeaturesForArch(121));
  EXPECT_EQ(rows.size(), 105U);

  for (const auto& r : rows) {
    if (r.role == llmp::execution::CoverageRole::kWeight) {
      EXPECT_FALSE(r.decode_impl.empty())
          << "Missing decode path for weight " << llmp::format::Info(r.format.encoding).name << " "
          << llmp::format::Info(r.format.layout).name;
      EXPECT_FALSE(r.prefill_impl.empty())
          << "Missing prefill path for weight " << llmp::format::Info(r.format.encoding).name << " "
          << llmp::format::Info(r.format.layout).name;
    } else if (r.role == llmp::execution::CoverageRole::kState) {
      if (r.format.encoding == Encoding::kBF16 || r.format.encoding == Encoding::kMxfp8) {
        // Unsupported on GB10 / no attention kernel accepted by importer/runtime
        EXPECT_TRUE(r.decode_impl.empty());
      } else {
        EXPECT_FALSE(r.decode_impl.empty())
            << "Missing decode path for state " << llmp::format::Info(r.format.encoding).name << " "
            << llmp::format::Info(r.format.layout).name;
        EXPECT_FALSE(r.prefill_impl.empty())
            << "Missing prefill path for state " << llmp::format::Info(r.format.encoding).name
            << " " << llmp::format::Info(r.format.layout).name;
      }
    }
  }

  const std::string text =
      llmp::execution::FormatCoverageText(*reg, 121, llmp::execution::FeaturesForArch(121));
  EXPECT_TRUE(text.contains("# Format Coverage Matrix"));
  std::cout << "\n" << text << "\n";
}

// Act-order affine weights (format::Layout::kPermutedSplit, D-133) are taken only by their
// own decoder (affine.permuted_split, whose products gather the input by the order, then run
// affine.split's kernel): no other
// implementation of the full registry (products, expert products, the GLU fusions, row
// gathers) admits one, so none reads its codes unpermuted; planning selects it for products.
TEST_F(GgmlCublasTest, PermutedAffineWeightsSelectOnlyTheirOwnDecoder) {
  if (!llmp::kernels::ggml::CompiledFor(121))
    GTEST_SKIP()
        << "plans for sm_121; this build has no sm_121 code (narrow LLMP_CUDA_ARCHITECTURES)";
  std::vector<llmp::execution::Implementation> impls = llmp::kernels::ggml::Implementations();
  for (const auto& impl : llmp::kernels::decode::Implementations()) impls.push_back(impl);
  for (const auto& impl : llmp::kernels::exl3::Implementations()) impls.push_back(impl);
  // No implementation of any operation, for any operand, names the layout
  // except affine.permuted_split's. An operand rule names the formats it
  // takes (an empty list takes any); an operand of a weight-reading
  // operation whose rule takes any format must be decided by a predicate:
  // only the decode module's mixed-format GLUs have such operands
  // (kernels/decode/implementations.cc Declare and AcceptsMixed, which take
  // exactly their two decoders' encoding and layout), so each is asked with a
  // permuted weight beside each format a GLU partner can have.
  using llmp::format::Layout;
  using llmp::format::TensorFormat;
  const llmp::format::EncodingParams affine_params{
      .bits = 4, .group = 128, .scale = llmp::format::AffineScale::kF16, .zero_point = true};
  const std::array<std::pair<TensorFormat, bool>, 8> partners = {{
      {{.encoding = Encoding::kAffine, .params = affine_params, .layout = Layout::kPermutedSplit},
       true},
      {{.encoding = Encoding::kAffine, .params = affine_params, .layout = Layout::kSplit}, false},
      {{.encoding = Encoding::kBF16, .layout = Layout::kDense}, false},
      {{.encoding = Encoding::kQ8_0, .layout = Layout::kGgmlBlocks}, false},
      {{.encoding = Encoding::kMxfp8, .layout = Layout::kSplit}, false},
      {{.encoding = Encoding::kMxfp8, .layout = Layout::kScaleAtoms}, false},
      {{.encoding = Encoding::kNvfp4, .layout = Layout::kSplit}, false},
      {{.encoding = Encoding::kMxfp4, .layout = Layout::kSplit}, false},
  }};
  const auto operand = [](std::uint8_t at, const TensorFormat& f) {
    return llmp::execution::OperandFormat{.operand = at,
                                          .encoding = f.encoding,
                                          .layout = f.layout,
                                          .params = f.params,
                                          .ne = {256, 256, 1, 1}};
  };
  using llmp::ir::FusedKind;
  using llmp::ir::Op;
  // The operations that read a weight: products, expert products, their
  // fusions and prepared forms, and row gathers.
  const std::array weight_ops = {llmp::ir::Primitive(Op::kMatMul),
                                 llmp::ir::Primitive(Op::kMatMulId),
                                 llmp::ir::Primitive(Op::kGetRows),
                                 llmp::ir::Fused(FusedKind::kMatMulGlu),
                                 llmp::ir::Fused(FusedKind::kMatMulAdd),
                                 llmp::ir::Fused(FusedKind::kMatMulIdGlu),
                                 llmp::ir::Fused(FusedKind::kMoeGlu),
                                 llmp::ir::Fused(FusedKind::kMoeExperts),
                                 llmp::ir::Fused(FusedKind::kMoeCombine),
                                 llmp::ir::Fused(FusedKind::kMoeRouter),
                                 llmp::ir::Fused(FusedKind::kGroupedMatMul),
                                 llmp::ir::Fused(FusedKind::kInverseRopeGroupedMatMul),
                                 llmp::ir::Fused(FusedKind::kGroupedStores),
                                 llmp::ir::Fused(FusedKind::kPreparedProducts),
                                 llmp::ir::Fused(FusedKind::kPreparedI16Product),
                                 llmp::ir::Fused(FusedKind::kPreparedFp8Product)};
  std::size_t scanned = 0, predicated = 0;
  std::vector<std::string> open_elsewhere;  // open weight-op operands outside the mixed GLUs
  for (const auto& impl : impls) {
    if (!impl.capability) continue;
    ++scanned;
    const bool reads_weight = std::ranges::contains(weight_ops, impl.capability->op);
    const bool glu = impl.capability->op == llmp::ir::Fused(FusedKind::kMatMulGlu);
    bool open = false;  // a weight-op operand rule that takes any format
    for (const auto& rule : impl.capability->operands) {
      const bool affine =
          rule.encodings.empty() || std::ranges::contains(rule.encodings, Encoding::kAffine);
      const bool permuted =
          rule.layouts.empty() || std::ranges::contains(rule.layouts, Layout::kPermutedSplit);
      if (rule.encodings.empty() && rule.layouts.empty()) {
        if (reads_weight && rule.operand < llmp::execution::kOutputOperand) open = true;
        continue;
      }
      EXPECT_TRUE(!(affine && permuted) || impl.name.contains("affine.permuted_split"))
          << impl.name << " operand " << static_cast<int>(rule.operand);
    }
    if (!open) continue;
    if (!glu || impl.capability->accepts == nullptr) {
      open_elsewhere.push_back(impl.name);
      continue;
    }
    ++predicated;
    const auto query = [&](const TensorFormat& gate, const TensorFormat& up) {
      llmp::execution::CapabilityQuery q;
      q.op = impl.capability->op;
      q.rows = 1;
      q.k = 256;
      q.n = 256;
      q.arch = 121;
      q.features = llmp::execution::kBf16Mma;
      const std::array operands = {
          operand(0, gate), operand(1, up),
          llmp::execution::OperandFormat{.operand = 2,
                                         .encoding = Encoding::kF32,
                                         .layout = Layout::kDense,
                                         .ne = {256, 1, 1, 1}},
          llmp::execution::OperandFormat{.operand = llmp::execution::kOutputOperand,
                                         .encoding = Encoding::kF32,
                                         .layout = Layout::kDense,
                                         .ne = {256, 1, 1, 1}}};
      q.operands = operands;
      return impl.capability->accepts(q);
    };
    // The control: the predicate takes some pair of unpermuted formats (its own).
    bool takes_own = false;
    for (const auto& [gate, gate_permuted] : partners)
      for (const auto& [up, up_permuted] : partners)
        takes_own = takes_own || (!gate_permuted && !up_permuted && query(gate, up));
    EXPECT_TRUE(takes_own) << impl.name << " takes none of the formats queried";
    for (const auto& [partner, partner_permuted] : partners) {
      for (const bool swapped : {false, true}) {
        const TensorFormat permuted{.encoding = Encoding::kAffine,
                                    .params = affine_params,
                                    .layout = Layout::kPermutedSplit};
        EXPECT_FALSE(swapped ? query(partner, permuted) : query(permuted, partner))
            << impl.name << " with a permuted weight beside "
            << llmp::format::Info(partner.encoding).name << " "
            << llmp::format::Info(partner.layout).name << (swapped ? " (swapped)" : "")
            << (partner_permuted ? " (both permuted)" : "");
      }
    }
  }
  EXPECT_GT(scanned, 0U);
  EXPECT_GT(predicated, 0U);  // the mixed-format GLUs
  for (const auto& name : open_elsewhere) ADD_FAILURE() << name << " takes any format";
  auto reg = llmp::execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value()) << reg.error().detail;
  for (const auto layout : {llmp::format::Layout::kSplit, llmp::format::Layout::kPermutedSplit}) {
    for (const std::uint64_t rows : {1U, 64U}) {
      llmp::execution::CapabilityQuery q;
      q.op = llmp::ir::Primitive(llmp::ir::Op::kMatMul);
      q.rows = rows;
      q.k = 256;
      q.n = 256;
      q.arch = 121;
      q.features = llmp::execution::kBf16Mma;
      q.row_invariant = false;
      q.capturable = false;
      const std::array operands = {
          llmp::execution::OperandFormat{.operand = 0,
                                         .encoding = Encoding::kAffine,
                                         .layout = layout,
                                         .params = {.bits = 4,
                                                    .group = 128,
                                                    .scale = llmp::format::AffineScale::kF16,
                                                    .zero_point = true},
                                         .ne = {256, 256, 1, 1}},
          llmp::execution::OperandFormat{.operand = 1,
                                         .encoding = Encoding::kF32,
                                         .layout = llmp::format::Layout::kDense,
                                         .ne = {256, rows, 1, 1}},
          llmp::execution::OperandFormat{.operand = llmp::execution::kOutputOperand,
                                         .encoding = Encoding::kF32,
                                         .layout = llmp::format::Layout::kDense,
                                         .ne = {256, rows, 1, 1}},
      };
      q.operands = operands;
      const auto best = llmp::execution::BestCandidate(*reg, q);
      ASSERT_TRUE(best.has_value()) << llmp::format::Info(layout).name << " rows " << rows;
      EXPECT_EQ(reg->at(*best).name.contains("affine.permuted_split"),
                layout == llmp::format::Layout::kPermutedSplit)
          << reg->at(*best).name << " rows " << rows;
    }
  }
}

TEST_F(GgmlCublasTest, PrefillDequantCublasCrossoverBenchmark) {
  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  auto launch = Launcher(handle.get(), Bytes(256ULL << 20));
  ASSERT_NE(launch, nullptr);

  const std::int64_t k = 4096;
  const cudaStream_t stream =
      reinterpret_cast<cudaStream_t>(Checked(execution_->Submission(stream_)).handle);

  cudaEvent_t start{}, end{};
  EXPECT_EQ(cudaEventCreate(&start), cudaSuccess);
  EXPECT_EQ(cudaEventCreate(&end), cudaSuccess);

  std::cout << "\n================================================================================="
               "=======\n";
  std::cout << "Prefill Dequant-to-F16 cuBLAS vs Decode GEMM (GB10 sm_121)\n";
  std::cout << "Encoding | Shape [K, N]  | M    | decode.gemm (us) | TFLOPS | cublas_q (us) | "
               "TFLOPS | Speedup\n";
  std::cout << "-----------------------------------------------------------------------------------"
               "-----\n";

  struct Config {
    Encoding encoding;
    ggml_type type;
    std::int64_t n;
    std::vector<std::int64_t> rows_list;
  };

  const std::vector<Config> configs = {
      {Encoding::kQ1_0, GGML_TYPE_Q1_0, 4096, {16, 32, 64, 128, 256, 512}},
      {Encoding::kIQ1_M, GGML_TYPE_IQ1_M, 4096, {16, 32, 64, 128, 256, 512}},
      {Encoding::kQ1_0, GGML_TYPE_Q1_0, 12288, {16, 32, 128, 512}},
      {Encoding::kIQ1_M, GGML_TYPE_IQ1_M, 12288, {16, 32, 128, 512}},
  };

  for (const auto& cfg : configs) {
    const std::int64_t n = cfg.n;
    auto arena = Checked(TensorArena::Create(64));
    ggml_context* ctx = arena.context();

    ggml_tensor* w_tensor = ggml_new_tensor_2d(ctx, cfg.type, k, n);
    const std::uint64_t w_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(w_tensor));
    TensorArena::Bind(w_tensor, w_addr);

    std::vector<std::byte> w_host(ggml_nbytes(w_tensor));
    if (cfg.type == GGML_TYPE_Q1_0) {
      FillQ1_0(w_host, k * n);
    } else {
      FillIQ1_M(w_host, k * n);
    }
    Upload(w_addr, w_host.data(), w_host.size());

    llmp::format::TensorFormat fmt;
    fmt.encoding = cfg.encoding;
    fmt.layout = Layout::kGgmlBlocks;
    fmt.shape =
        llmp::format::ShapeOf(std::array<std::uint64_t, 3>{static_cast<std::uint64_t>(k),
                                                           static_cast<std::uint64_t>(n), 1})
            .value();
    llmp::kernels::decode::DevicePart part{.role = llmp::format::PartRole::kData,
                                           .address = reinterpret_cast<const void*>(w_addr),
                                           .bytes = w_host.size()};
    llmp::kernels::decode::Weight dw{.format = fmt, .parts = std::span(&part, 1), .matrix = 0};
    const auto decode_path = (cfg.encoding == Encoding::kQ1_0)
                                 ? llmp::kernels::decode::MatrixPath::kMma
                                 : llmp::kernels::decode::MatrixPath::kFma;

    for (const std::int64_t rows : cfg.rows_list) {
      const std::size_t x_bytes = static_cast<std::size_t>(k * rows) * sizeof(float);
      const std::size_t y_bytes = static_cast<std::size_t>(n * rows) * sizeof(float);
      const std::uint64_t x_addr = Allocate(Memory::kDeviceVmm, x_bytes);
      const std::uint64_t y_decode_addr = Allocate(Memory::kDeviceVmm, y_bytes);
      const std::uint64_t y_cublas_addr = Allocate(Memory::kDeviceVmm, y_bytes);

      std::vector<float> x_host(static_cast<std::size_t>(k * rows), 0.01f);
      Upload(x_addr, x_host.data(), x_bytes);

      // 1. Measure decode.gemm
      llmp::kernels::decode::Product prod;
      prod.weight = dw;
      prod.first = 0;
      prod.outputs = static_cast<std::uint64_t>(n);
      prod.x = reinterpret_cast<const float*>(x_addr);
      prod.rows = static_cast<std::uint64_t>(rows);
      prod.x_stride = static_cast<std::uint64_t>(k);
      prod.y = reinterpret_cast<float*>(y_decode_addr);
      prod.y_stride = static_cast<std::uint64_t>(n);

      for (int i = 0; i < 8; ++i) {
        ASSERT_TRUE(llmp::kernels::decode::RunMatrix(prod, decode_path, stream).has_value());
      }
      Finish();

      std::vector<double> decode_batch_us;
      for (int b = 0; b < 7; ++b) {
        EXPECT_EQ(cudaEventRecord(start, stream), cudaSuccess);
        for (int i = 0; i < 64; ++i) {
          (void)llmp::kernels::decode::RunMatrix(prod, decode_path, stream);
        }
        EXPECT_EQ(cudaEventRecord(end, stream), cudaSuccess);
        EXPECT_EQ(cudaEventSynchronize(end), cudaSuccess);
        float ms = 0.0f;
        EXPECT_EQ(cudaEventElapsedTime(&ms, start, end), cudaSuccess);
        decode_batch_us.push_back((ms * 1000.0) / 64.0);
      }
      std::ranges::sort(decode_batch_us);
      const double decode_med_us = decode_batch_us[3];

      // 2. Measure ggml.mul_mat.cublas_q
      ggml_tensor* x_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
      TensorArena::Bind(x_tensor, x_addr);
      ggml_tensor* out_tensor = ggml_mul_mat(ctx, w_tensor, x_tensor);
      TensorArena::Bind(out_tensor, y_cublas_addr);

      for (int i = 0; i < 8; ++i) {
        ASSERT_TRUE(llmp::kernels::ggml::MulMatCublasQ(*launch, out_tensor).has_value());
      }
      Finish();

      std::vector<double> cublas_batch_us;
      for (int b = 0; b < 7; ++b) {
        EXPECT_EQ(cudaEventRecord(start, stream), cudaSuccess);
        for (int i = 0; i < 64; ++i) {
          (void)llmp::kernels::ggml::MulMatCublasQ(*launch, out_tensor);
        }
        EXPECT_EQ(cudaEventRecord(end, stream), cudaSuccess);
        EXPECT_EQ(cudaEventSynchronize(end), cudaSuccess);
        float ms = 0.0f;
        EXPECT_EQ(cudaEventElapsedTime(&ms, start, end), cudaSuccess);
        cublas_batch_us.push_back((ms * 1000.0) / 64.0);
      }
      std::ranges::sort(cublas_batch_us);
      const double cublas_med_us = cublas_batch_us[3];

      const double flops =
          2.0 * static_cast<double>(rows) * static_cast<double>(n) * static_cast<double>(k);
      const double decode_tflops = (flops / (decode_med_us * 1e-6)) / 1e12;
      const double cublas_tflops = (flops / (cublas_med_us * 1e-6)) / 1e12;
      const double speedup = decode_med_us / cublas_med_us;

      std::cout << std::format(
          "{:<8} | [{:4}, {:5}] | {:<4} | {:16.2f} | {:6.2f} | {:13.2f} | {:6.2f} | {:6.2f}x\n",
          llmp::format::Info(cfg.encoding).name, k, n, rows, decode_med_us, decode_tflops,
          cublas_med_us, cublas_tflops, speedup);

      EXPECT_GT(cublas_med_us, 0.0);
      EXPECT_GT(decode_med_us, 0.0);
      // For IQ1_M, cuBLAS Tensor Core GEMM is substantially faster than F32 FMA decode:
      if (cfg.encoding == Encoding::kIQ1_M && rows >= 128) {
        EXPECT_GT(speedup, 1.0) << "Expected cublas_q to be faster than decode for IQ1_M at rows "
                                << rows;
      }
    }
  }
  std::cout << "==================================================================================="
               "=====\n";

  EXPECT_EQ(cudaEventDestroy(start), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(end), cudaSuccess);
}

// G5: a product lowered with ir::ProductArithmetic::kTf32F32 (the TF32 flag,
// validate.h Tf32Product) runs the F32 compute type with TF32 multiplicands,
// and only there. At Qwen3.8's GDN alpha shape (2,560 x 48) and 512 columns
// on deterministic data: exact F32 stays within 1e-3 of a double evaluation;
// TF32 is within its own bound (both operands rounded to 10-bit mantissas:
// at most about 2^-10 of sum |w x| per output) and differs from F32. A TF32
// product never takes F16 compute, and MMVF/MMF's check refuses it.
TEST_F(GgmlCublasTest, Tf32ProductsRunTf32OnlyWhereAsked) {
  constexpr std::int64_t kInner = 2560, kOut = 48, kColumns = 512;
  auto arena = Checked(TensorArena::Create(16));
  ggml_context* context = arena.context();
  std::vector<float> wv(static_cast<std::size_t>(kInner * kOut));
  std::vector<float> xv(static_cast<std::size_t>(kInner * kColumns));
  std::uint32_t state = 12345;
  const auto next = [&state] {
    state = (state * 1664525U) + 1013904223U;
    return (static_cast<float>(state >> 8) / 8388608.0f) - 1.0f;  // [-1, 1)
  };
  for (float& v : wv) v = next();
  for (float& v : xv) v = next();
  ggml_tensor* w = ggml_new_tensor_2d(context, GGML_TYPE_F32, kInner, kOut);
  ggml_tensor* x = ggml_new_tensor_2d(context, GGML_TYPE_F32, kInner, kColumns);
  TensorArena::Bind(w, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(w))));
  TensorArena::Bind(x, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(x))));
  Upload(reinterpret_cast<std::uintptr_t>(w->data), wv.data(), ggml_nbytes(w));
  Upload(reinterpret_cast<std::uintptr_t>(x->data), xv.data(), ggml_nbytes(x));
  std::vector<double> exact(static_cast<std::size_t>(kOut * kColumns));
  std::vector<double> magnitude(exact.size());
  constexpr auto kIn = static_cast<std::size_t>(kInner);
  constexpr auto kOuts = static_cast<std::size_t>(kOut);
  for (std::size_t c = 0; c < static_cast<std::size_t>(kColumns); ++c) {
    for (std::size_t o = 0; o < kOuts; ++o) {
      double sum = 0.0, abs = 0.0;
      for (std::size_t i = 0; i < kIn; ++i) {
        const double term = static_cast<double>(wv[(o * kIn) + i]) * xv[(c * kIn) + i];
        sum += term;
        abs += std::fabs(term);
      }
      exact[(c * kOuts) + o] = sum;
      magnitude[(c * kOuts) + o] = abs;
    }
  }
  auto handle = Handle();
  const auto run = [&](bool tf32) {
    ggml_tensor* y = ggml_mul_mat(context, w, x);
    y->op_params[llmp::kernels::ggml::kTf32OpParam] = tf32 ? 1 : 0;
    TensorArena::Bind(y, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(y))));
    auto launch = Launcher(handle.get());
    const auto plan = llmp::kernels::ggml::PlanMulMatCublas(*launch, y);
    EXPECT_TRUE(plan.has_value()) << (plan ? "" : plan.error().detail);
    if (plan) {
      EXPECT_EQ(plan->tf32, tf32);
      EXPECT_EQ(plan->compute, GGML_TYPE_F32);
    }
    const auto ran = llmp::kernels::ggml::MulMatCublas(*launch, y);
    EXPECT_TRUE(ran.has_value()) << (ran ? "" : ran.error().detail);
    Finish();
    return Download(reinterpret_cast<std::uintptr_t>(y->data), exact.size());
  };
  const std::vector<float> f32 = run(false);
  const std::vector<float> tf32 = run(true);
  // TF32 is asked per call: the handle stays on default math, and an F32
  // product after a TF32 one is exact F32 again, bit for bit.
  cublasMath_t math = CUBLAS_TF32_TENSOR_OP_MATH;
  ASSERT_EQ(cublasGetMathMode(handle->native(), &math), CUBLAS_STATUS_SUCCESS);
  EXPECT_EQ(math, CUBLAS_DEFAULT_MATH);
  EXPECT_EQ(run(false), f32);
  double f32_worst = 0.0, tf32_excess = 0.0;
  std::size_t differ = 0;
  for (std::size_t i = 0; i < exact.size(); ++i) {
    ASSERT_TRUE(std::isfinite(f32[i]) && std::isfinite(tf32[i]) && std::isfinite(exact[i]))
        << "non-finite at i=" << i;
    f32_worst = std::max(f32_worst, std::fabs(f32[i] - exact[i]));
    // Each product term's relative error is at most about 2 * 2^-11 (both
    // operands rounded to nearest at 10 stored bits); accumulation adds F32's.
    const double bound = (2.0 * std::ldexp(1.0, -11) * magnitude[i]) + 1e-3;
    tf32_excess = std::max(tf32_excess, std::fabs(tf32[i] - exact[i]) - bound);
    differ += tf32[i] != f32[i] ? 1 : 0;
  }
  EXPECT_LT(f32_worst, 1e-3);
  EXPECT_LE(tf32_excess, 0.0);
  EXPECT_GT(differ, exact.size() / 2) << "the TF32 run computed exact F32";

  // F16 weights without F32 accumulation compute in F16: refused, as is the
  // flag on MMVF/MMF's operand check.
  ggml_tensor* wh = ggml_new_tensor_2d(context, GGML_TYPE_F16, kInner, kOut);
  TensorArena::Bind(wh, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(wh))));
  ggml_tensor* yh = ggml_mul_mat(context, wh, x);
  yh->op_params[llmp::kernels::ggml::kTf32OpParam] = 1;
  TensorArena::Bind(yh, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(yh))));
  auto launch = Launcher(handle.get());
  EXPECT_FALSE(llmp::kernels::ggml::PlanMulMatCublas(*launch, yh).has_value());
  ggml_prec_set_acc(yh, GGML_PREC_F32);
  EXPECT_TRUE(llmp::kernels::ggml::PlanMulMatCublas(*launch, yh).has_value());
  EXPECT_FALSE(llmp::kernels::ggml::CheckMulMat(yh).has_value());
}

// Regression test: small F32 GEMMs (m <= 256, n <= 32, even k) with 4-byte-only
// aligned views must not dispatch to MMVF (which loads float2 and faults on
// 4-byte alignment); they must fall back cleanly to cublasSgemm.
TEST_F(GgmlCublasTest, SmallF32GemmWithFourByteAlignedViewsFallsBackToCublas) {
  auto arena = Checked(TensorArena::Create(16));
  ggml_context* context = arena.context();
  constexpr std::int64_t kInner = 64;
  constexpr std::int64_t kOut = 16;
  constexpr std::int64_t kColumns = 8;

  std::vector<float> wv(static_cast<std::size_t>(kInner * kOut));
  std::vector<float> xv(static_cast<std::size_t>(kInner * kColumns));
  for (std::size_t i = 0; i < wv.size(); ++i) {
    wv[i] = static_cast<float>(static_cast<int>((i * 37U + 11U) % 200U) - 100) * 0.01f;
  }
  for (std::size_t i = 0; i < xv.size(); ++i) {
    xv[i] = static_cast<float>(static_cast<int>((i * 53U + 7U) % 200U) - 100) * 0.01f;
  }

  // Allocate backing buffers with 1 extra leading float so views at byte offset
  // 4 have address % 8 == 4 (valid 4-byte F32 alignment, not 8-byte aligned).
  ggml_tensor* w_base = ggml_new_tensor_1d(context, GGML_TYPE_F32, (kInner * kOut) + 1);
  ggml_tensor* x_base = ggml_new_tensor_1d(context, GGML_TYPE_F32, (kInner * kColumns) + 1);
  TensorArena::Bind(w_base, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(w_base))));
  TensorArena::Bind(x_base, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(x_base))));
  ASSERT_EQ(reinterpret_cast<std::uintptr_t>(w_base->data) % 8U, 0U);
  ASSERT_EQ(reinterpret_cast<std::uintptr_t>(x_base->data) % 8U, 0U);

  std::vector<float> w_padded(1, 0.0f);
  w_padded.insert(w_padded.end(), wv.begin(), wv.end());
  std::vector<float> x_padded(1, 0.0f);
  x_padded.insert(x_padded.end(), xv.begin(), xv.end());
  Upload(reinterpret_cast<std::uintptr_t>(w_base->data), w_padded.data(), ggml_nbytes(w_base));
  Upload(reinterpret_cast<std::uintptr_t>(x_base->data), x_padded.data(), ggml_nbytes(x_base));

  ggml_tensor* w_view =
      ggml_view_2d(context, w_base, kInner, kOut, static_cast<std::size_t>(kInner) * 4U, 4U);
  ggml_tensor* x_view =
      ggml_view_2d(context, x_base, kInner, kColumns, static_cast<std::size_t>(kInner) * 4U, 4U);
  ASSERT_EQ(reinterpret_cast<std::uintptr_t>(w_view->data) % 8U, 4U);
  ASSERT_EQ(reinterpret_cast<std::uintptr_t>(x_view->data) % 8U, 4U);

  ggml_tensor* y = ggml_mul_mat(context, w_view, x_view);
  TensorArena::Bind(y, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(y))));

  auto handle = Handle();
  auto launch = Launcher(handle.get());
  const auto plan = llmp::kernels::ggml::PlanMulMatCublas(*launch, y);
  ASSERT_TRUE(plan.has_value()) << plan.error().detail;
  EXPECT_EQ(plan->gemm, CublasGemm::kSgemm);
  const auto ran = llmp::kernels::ggml::MulMatCublas(*launch, y);
  ASSERT_TRUE(ran.has_value()) << ran.error().detail;
  Finish();

  const std::vector<float> got = Download(reinterpret_cast<std::uintptr_t>(y->data),
                                          static_cast<std::size_t>(kOut * kColumns));
  double worst = 0.0;
  for (std::size_t c = 0; c < static_cast<std::size_t>(kColumns); ++c) {
    for (std::size_t o = 0; o < static_cast<std::size_t>(kOut); ++o) {
      double acc = 0.0;
      for (std::size_t i = 0; i < static_cast<std::size_t>(kInner); ++i) {
        acc += static_cast<double>(wv[(o * static_cast<std::size_t>(kInner)) + i]) *
               static_cast<double>(xv[(c * static_cast<std::size_t>(kInner)) + i]);
      }
      const float gv = got[(c * static_cast<std::size_t>(kOut)) + o];
      ASSERT_TRUE(std::isfinite(gv)) << "non-finite at c=" << c << " o=" << o;
      worst = std::max(worst, std::fabs(static_cast<double>(gv) - acc));
    }
  }
  EXPECT_LT(worst, 1e-4);
}

// Exercises SmallMF32GemmKernel (m in [1, 32], n > 32, k >= 128, k % 4 == 0,
// 16-byte-aligned contiguous operands): boundary m=1/24/32, non-multiple-of-8
// n, non-multiple-of-128 k, large-K shape (m=24, n=1024, k=16384), and
// 8-byte-only aligned fallback to cublasSgemm.
TEST_F(GgmlCublasTest, SmallMF32GemmKernelMatchesReferenceAndChecksAlignment) {
  struct Case {
    std::int64_t m;
    std::int64_t n;
    std::int64_t k;
    bool spot_check;
  };
  const Case cases[] = {
      {1, 33, 132, false},
      {24, 45, 388, false},
      {32, 40, 256, false},
      {24, 1024, 16384, true},
  };
  auto handle = Handle();
  for (const Case& tc : cases) {
    SCOPED_TRACE(testing::Message() << "m=" << tc.m << " n=" << tc.n << " k=" << tc.k);
    auto arena = Checked(TensorArena::Create(16));
    ggml_context* context = arena.context();
    std::vector<float> wv(static_cast<std::size_t>(tc.k * tc.m));
    std::vector<float> xv(static_cast<std::size_t>(tc.k * tc.n));
    for (std::size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>(static_cast<int>((i * 37U + 11U) % 200U) - 100) * 0.005f;
    }
    for (std::size_t i = 0; i < xv.size(); ++i) {
      xv[i] = static_cast<float>(static_cast<int>((i * 53U + 7U) % 200U) - 100) * 0.005f;
    }
    ggml_tensor* w = ggml_new_tensor_2d(context, GGML_TYPE_F32, tc.k, tc.m);
    ggml_tensor* x = ggml_new_tensor_2d(context, GGML_TYPE_F32, tc.k, tc.n);
    ggml_tensor* y = ggml_mul_mat(context, w, x);
    TensorArena::Bind(w, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(w))));
    TensorArena::Bind(x, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(x))));
    TensorArena::Bind(y, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(y))));
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(w->data) % 16U, 0U);
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(x->data) % 16U, 0U);
    Upload(reinterpret_cast<std::uintptr_t>(w->data), wv.data(), ggml_nbytes(w));
    Upload(reinterpret_cast<std::uintptr_t>(x->data), xv.data(), ggml_nbytes(x));

    auto launch = Launcher(handle.get());
    const auto plan = llmp::kernels::ggml::PlanMulMatCublas(*launch, y);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->gemm, CublasGemm::kSgemm);
    const auto ran = llmp::kernels::ggml::MulMatCublas(*launch, y);
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;
    Finish();

    const std::vector<float> got = Download(reinterpret_cast<std::uintptr_t>(y->data),
                                            static_cast<std::size_t>(tc.m * tc.n));
    for (float gv : got) {
      ASSERT_TRUE(std::isfinite(gv));
    }
    double worst = 0.0;
    const auto check_col = [&](std::size_t c) {
      for (std::size_t o = 0; o < static_cast<std::size_t>(tc.m); ++o) {
        double acc = 0.0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(tc.k); ++i) {
          acc += static_cast<double>(wv[(o * static_cast<std::size_t>(tc.k)) + i]) *
                 static_cast<double>(xv[(c * static_cast<std::size_t>(tc.k)) + i]);
        }
        const float gv = got[(c * static_cast<std::size_t>(tc.m)) + o];
        worst = std::max(worst, std::fabs(static_cast<double>(gv) - acc));
      }
    };
    if (tc.spot_check) {
      for (std::size_t c : {0UL, 1UL, 7UL, 8UL, 31UL, 32UL, 511UL, 512UL, 1022UL, 1023UL}) {
        check_col(c);
      }
    } else {
      for (std::size_t c = 0; c < static_cast<std::size_t>(tc.n); ++c) {
        check_col(c);
      }
    }
    EXPECT_LT(worst, 1e-3);
  }

  // 8-byte aligned (not 16-byte aligned) views with m <= 32, n > 32, k >= 128
  // must skip SmallMF32GemmKernel (float4 loads) and fall back to cublasSgemm.
  {
    auto arena = Checked(TensorArena::Create(16));
    ggml_context* context = arena.context();
    constexpr std::int64_t kInner = 128;
    constexpr std::int64_t kOut = 16;
    constexpr std::int64_t kColumns = 40;
    std::vector<float> wv(static_cast<std::size_t>(kInner * kOut));
    std::vector<float> xv(static_cast<std::size_t>(kInner * kColumns));
    for (std::size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>(static_cast<int>((i * 19U + 3U) % 200U) - 100) * 0.01f;
    }
    for (std::size_t i = 0; i < xv.size(); ++i) {
      xv[i] = static_cast<float>(static_cast<int>((i * 29U + 5U) % 200U) - 100) * 0.01f;
    }
    ggml_tensor* w_base = ggml_new_tensor_1d(context, GGML_TYPE_F32, (kInner * kOut) + 2);
    ggml_tensor* x_base = ggml_new_tensor_1d(context, GGML_TYPE_F32, (kInner * kColumns) + 2);
    TensorArena::Bind(w_base, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(w_base))));
    TensorArena::Bind(x_base, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(x_base))));
    std::vector<float> w_pad(2, 0.0f);
    w_pad.insert(w_pad.end(), wv.begin(), wv.end());
    std::vector<float> x_pad(2, 0.0f);
    x_pad.insert(x_pad.end(), xv.begin(), xv.end());
    Upload(reinterpret_cast<std::uintptr_t>(w_base->data), w_pad.data(), ggml_nbytes(w_base));
    Upload(reinterpret_cast<std::uintptr_t>(x_base->data), x_pad.data(), ggml_nbytes(x_base));
    ggml_tensor* w_view =
        ggml_view_2d(context, w_base, kInner, kOut, static_cast<std::size_t>(kInner) * 4U, 8U);
    ggml_tensor* x_view =
        ggml_view_2d(context, x_base, kInner, kColumns, static_cast<std::size_t>(kInner) * 4U, 8U);
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(w_view->data) % 16U, 8U);
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(x_view->data) % 16U, 8U);
    ggml_tensor* y = ggml_mul_mat(context, w_view, x_view);
    TensorArena::Bind(y, Vmm(BackingKind::kDevice, Bytes(ggml_nbytes(y))));

    auto launch = Launcher(handle.get());
    const auto plan = llmp::kernels::ggml::PlanMulMatCublas(*launch, y);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->gemm, CublasGemm::kSgemm);
    const auto ran = llmp::kernels::ggml::MulMatCublas(*launch, y);
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;
    Finish();

    const std::vector<float> got = Download(reinterpret_cast<std::uintptr_t>(y->data),
                                            static_cast<std::size_t>(kOut * kColumns));
    double worst = 0.0;
    for (std::size_t c = 0; c < static_cast<std::size_t>(kColumns); ++c) {
      for (std::size_t o = 0; o < static_cast<std::size_t>(kOut); ++o) {
        double acc = 0.0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(kInner); ++i) {
          acc += static_cast<double>(wv[(o * static_cast<std::size_t>(kInner)) + i]) *
                 static_cast<double>(xv[(c * static_cast<std::size_t>(kInner)) + i]);
        }
        worst = std::max(worst, std::fabs(static_cast<double>(got[(c * kOut) + o]) - acc));
      }
    }
    EXPECT_LT(worst, 1e-4);
  }
}

TEST_F(GgmlCublasTest, MulMatTransposedWGemvMatchesReference) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const int cc = (100 * major) + (10 * minor);
  if (cc < 800) GTEST_SKIP() << "Requires Ampere+ hardware";

  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  auto launch = Launcher(handle.get(), Bytes(64ULL << 20));
  ASSERT_NE(launch, nullptr);

  // Correctness across odd/edge/BF16/F16/F32 and cuBLAS fallback shapes (run without *Benchmark*).
  RunMulMatTransposedWCase(*launch, "odd_k40_m72_n3_f16_f32", GGML_TYPE_F16, GGML_TYPE_F32, 40, 72,
                           8, 3, 16, true, false);
  RunMulMatTransposedWCase(*launch, "odd_k40_m72_n7_bf16_f32", GGML_TYPE_BF16, GGML_TYPE_F32, 40,
                           72, 8, 7, 8, true, false);
  RunMulMatTransposedWCase(*launch, "fallback_m20_n2_f16_f32", GGML_TYPE_F16, GGML_TYPE_F32, 24, 20,
                           4, 2, 0, true, false);
  RunMulMatTransposedWCase(*launch, "f16_f16_k256_m512_n1", GGML_TYPE_F16, GGML_TYPE_F16, 256, 512,
                           64, 1, 0, false, false);
  RunMulMatTransposedWCase(*launch, "f16_f16_k256_m512_n4", GGML_TYPE_F16, GGML_TYPE_F16, 256, 512,
                           64, 4, 0, true, false);
  RunMulMatTransposedWCase(*launch, "f16_f16_k256_m512_n8", GGML_TYPE_F16, GGML_TYPE_F16, 256, 512,
                           64, 8, 0, true, false);
  RunMulMatTransposedWCase(*launch, "f16_f16_k256_m512_n32", GGML_TYPE_F16, GGML_TYPE_F16, 256, 512,
                           64, 32, 0, true, false);
  RunMulMatTransposedWCase(*launch, "bf16_f32_k256_m512_n4", GGML_TYPE_BF16, GGML_TYPE_F32, 256,
                           512, 64, 4, 0, true, false);
  RunMulMatTransposedWCase(*launch, "n16_cublas_k256_m512", GGML_TYPE_F16, GGML_TYPE_F32, 256, 512,
                           64, 16, 0, true, false);
}

TEST_F(GgmlCublasTest, BatchedF16InputsRouteAndRunThroughCublas) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  if ((100 * major) + (10 * minor) < 800) GTEST_SKIP() << "Requires Ampere+ hardware";

  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  auto launch = Launcher(handle.get(), Bytes(64ULL << 20));
  ASSERT_NE(launch, nullptr);

  // Batched 3D F16 * F16 -> F32 at small N (where upstream F32-only MMVF/MMF would match weights)
  // must be accepted by PlanMulMatCublas and MulMatCublas without failing UpstreamSelectsCublas.
  constexpr std::int64_t k = 256;
  constexpr std::int64_t m = 512;
  constexpr std::int64_t batch = 64;
  for (const std::int64_t n : {1, 4, 16}) {
    SCOPED_TRACE("batched_f16_cublas_n=" + std::to_string(n));
    auto arena = Checked(TensorArena::Create(16));
    ggml_context* ctx = arena.context();
    ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, k, m, batch);
    ggml_tensor* x_base = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, k, batch, n);
    const std::uint64_t w_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(w));
    const std::uint64_t x_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(x_base));
    TensorArena::Bind(w, w_addr);
    TensorArena::Bind(x_base, x_addr);

    std::vector<ggml_fp16_t> w_h(static_cast<std::size_t>(k * m * batch));
    std::vector<double> w_ref(w_h.size());
    for (std::size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = ggml_fp32_to_fp16(Value(503, i) * 0.25f);
      w_ref[i] = static_cast<double>(ggml_fp16_to_fp32(w_h[i]));
    }
    std::vector<ggml_fp16_t> x_h(static_cast<std::size_t>(k * batch * n));
    std::vector<double> x_ref(x_h.size());
    for (std::size_t i = 0; i < x_h.size(); ++i) {
      x_h[i] = ggml_fp32_to_fp16(Value(809, i) * 0.25f);
      x_ref[i] = static_cast<double>(ggml_fp16_to_fp32(x_h[i]));
    }
    Upload(w_addr, w_h.data(), ggml_nbytes(w));
    Upload(x_addr, x_h.data(), ggml_nbytes(x_base));

    ggml_tensor* x = ggml_permute(ctx, x_base, 0, 2, 1, 3);
    ggml_tensor* mul = ggml_mul_mat(ctx, w, x);
    const std::uint64_t mul_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(mul));
    TensorArena::Bind(mul, mul_addr);

    const auto sel = llmp::kernels::ggml::SelectMulMat(*launch, mul);
    ASSERT_TRUE(sel.has_value()) << sel.error().detail;
    EXPECT_EQ(*sel, llmp::kernels::ggml::MulMatPath::kCublas);
    const auto plan = llmp::kernels::ggml::PlanMulMatCublas(*launch, mul);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    ASSERT_TRUE(llmp::kernels::ggml::MulMatCublas(*launch, mul).has_value());
    Finish();

    const std::vector<float> got = Download(mul_addr, static_cast<std::size_t>(m * n * batch));
    double max_err = 0.0;
    for (std::int64_t h = 0; h < batch; ++h) {
      for (std::int64_t col = 0; col < n; ++col) {
        for (std::int64_t row = 0; row < m; ++row) {
          double acc = 0.0;
          for (std::int64_t d = 0; d < k; ++d) {
            acc += w_ref[static_cast<std::size_t>(d + (row + h * m) * k)] *
                   x_ref[static_cast<std::size_t>(d + (h + col * batch) * k)];
          }
          const double g =
              static_cast<double>(got[static_cast<std::size_t>(row + (col + h * n) * m)]);
          max_err = std::max(max_err, std::abs(g - acc) / (1.0 + std::abs(acc)));
        }
      }
    }
    EXPECT_LT(max_err, 1e-2) << "n=" << n << " max_err=" << max_err;
  }
}

TEST_F(GgmlCublasTest, MulMatTransposedWGemvBenchmark) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const int cc = (100 * major) + (10 * minor);
  if (cc < 800) GTEST_SKIP() << "Requires Ampere+ hardware";

  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  auto launch = Launcher(handle.get(), Bytes(64ULL << 20));
  ASSERT_NE(launch, nullptr);

  // GLM-5.3 / MLA decode & compact verify shapes: W_kb [K=256,M=512,H=64] & W_vb [K=512,M=256,H=64]
  for (const std::int64_t n : {1, 2, 4, 8}) {
    char name_kb[64];
    std::snprintf(name_kb, sizeof(name_kb), "W_kb_F16_K256_M512_H64_n%lld",
                  static_cast<long long>(n));
    RunMulMatTransposedWCase(*launch, name_kb, GGML_TYPE_F16, GGML_TYPE_F32, 256, 512, 64, n, 0,
                             true, true);
  }
  for (const std::int64_t n : {1, 2, 4, 8}) {
    std::array<char, 64> name_kb{};
    (void)std::snprintf(name_kb.data(), name_kb.size(), "W_kb_512KiB_F16_K256_M512_H64_n%lld",
                        static_cast<long long>(n));
    RunMulMatTransposedWCase(*launch, name_kb.data(), GGML_TYPE_F16, GGML_TYPE_F32, 256, 512, 64, n,
                             0, true, true, 2);
  }
  for (const std::int64_t n : {1, 2, 4, 8}) {
    char name_vb[64];
    std::snprintf(name_vb, sizeof(name_vb), "W_vb_F16_K512_M256_H64_n%lld",
                  static_cast<long long>(n));
    RunMulMatTransposedWCase(*launch, name_vb, GGML_TYPE_F16, GGML_TYPE_F32, 512, 256, 64, n, 0,
                             true, true);
  }
}

TEST_F(GgmlCublasTest, Wave8CWvbAndRouterBenchmark) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const int cc = (100 * major) + (10 * minor);
  if (cc < 800) GTEST_SKIP() << "Requires Ampere+ hardware";

  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  auto launch = Launcher(handle.get(), Bytes(256ULL << 20));
  ASSERT_NE(launch, nullptr);
  const cudaStream_t stream =
      reinterpret_cast<cudaStream_t>(Checked(execution_->Submission(stream_)).handle);
  auto* lt_h = reinterpret_cast<cublasLtHandle_t>(handle->native());
  const auto ws = handle->workspace();
  void* ws_ptr = reinterpret_cast<void*>(ws.base);
  const std::size_t ws_bytes = ws.size.value();

  auto time_fn = [&](const char* name, int iters, auto&& fn) {
    for (int i = 0; i < 3; ++i) fn();
    Finish();
    cudaEvent_t e0{}, e1{};
    ASSERT_EQ(cudaEventCreate(&e0), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&e1), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(e0, stream), cudaSuccess);
    for (int i = 0; i < iters; ++i) fn();
    ASSERT_EQ(cudaEventRecord(e1, stream), cudaSuccess);
    Finish();
    float ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&ms, e0, e1), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(e0), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(e1), cudaSuccess);
    const double per_ms = static_cast<double>(ms) / static_cast<double>(iters);
    std::printf("[W8C-BENCH] %-48s : %7.3f ms/call\n", name, per_ms);
  };

  // --- 1. W_vb [K=512, M=256, H=64] x [K=512, N=8192, H=64] (real GLM-5.3 strides) ---
  {
    constexpr std::int64_t k = 512;
    constexpr std::int64_t m = 256;
    constexpr std::int64_t n = 8192;
    constexpr std::int64_t batch = 64;
    auto arena = Checked(TensorArena::Create(16));
    ggml_context* ctx = arena.context();
    // Merged kv_b: [512, 512 * 64] F16; w_vb is second half of each head's 512 rows.
    ggml_tensor* kvb = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, (256 + m) * batch);
    const std::uint64_t kvb_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(kvb));
    TensorArena::Bind(kvb, kvb_addr);
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(kvb_addr), 0x3c, ggml_nbytes(kvb), stream),
              cudaSuccess);

    const std::size_t row_b = static_cast<std::size_t>(k) * sizeof(ggml_fp16_t);
    const std::size_t head_b = static_cast<std::size_t>(256 + m) * row_b;
    ggml_tensor* w_vb = ggml_view_4d(ctx, kvb, k, m, batch, 1, row_b, head_b,
                                     head_b * static_cast<std::size_t>(batch), 256 * row_b);
    ggml_tensor* att_base = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, k, batch, n);
    const std::uint64_t att_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(att_base));
    TensorArena::Bind(att_base, att_addr);
    ASSERT_EQ(
        cudaMemsetAsync(reinterpret_cast<void*>(att_addr), 0x3c, ggml_nbytes(att_base), stream),
        cudaSuccess);
    ggml_tensor* att_perm = ggml_permute(ctx, att_base, 0, 2, 1, 3);
    ggml_tensor* v_out = ggml_mul_mat(ctx, w_vb, att_perm);
    const std::uint64_t out_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(v_out));
    TensorArena::Bind(v_out, out_addr);
    const std::uint64_t out_f16_addr =
        Allocate(Memory::kDeviceVmm, static_cast<std::size_t>(m * n * batch) * sizeof(ggml_fp16_t));
    Finish();

    time_fn("w_vb MulMatCublas (current baseline)", 10,
            [&] { ASSERT_TRUE(llmp::kernels::ggml::MulMatCublas(*launch, v_out).has_value()); });

    // Probe cublasLt strided-batched F16->F32 and F16->F16 heuristics.
    for (const bool out_f16 : {false, true}) {
      cublasLtMatmulDesc_t op = nullptr;
      cublasLtMatrixLayout_t a_lay = nullptr;
      cublasLtMatrixLayout_t b_lay = nullptr;
      cublasLtMatrixLayout_t d_lay = nullptr;
      const cublasOperation_t transa = CUBLAS_OP_T;
      ASSERT_EQ(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(
          cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)),
          CUBLAS_STATUS_SUCCESS);
      const int bc = static_cast<int>(batch);
      const std::int64_t sma = static_cast<std::int64_t>(256 + m) * k;
      const std::int64_t ldb = k * batch;
      const std::int64_t smb = k;
      const std::int64_t smd = m * n;
      ASSERT_EQ(cublasLtMatrixLayoutCreate(&a_lay, CUDA_R_16F, k, m, k), CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatrixLayoutSetAttribute(a_lay, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc,
                                                 sizeof(bc)),
                CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatrixLayoutSetAttribute(a_lay, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                 &sma, sizeof(sma)),
                CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatrixLayoutCreate(&b_lay, CUDA_R_16F, k, n, ldb), CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatrixLayoutSetAttribute(b_lay, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc,
                                                 sizeof(bc)),
                CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatrixLayoutSetAttribute(b_lay, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                 &smb, sizeof(smb)),
                CUBLAS_STATUS_SUCCESS);
      const cudaDataType_t dt = out_f16 ? CUDA_R_16F : CUDA_R_32F;
      ASSERT_EQ(cublasLtMatrixLayoutCreate(&d_lay, dt, m, n, m), CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatrixLayoutSetAttribute(d_lay, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc,
                                                 sizeof(bc)),
                CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatrixLayoutSetAttribute(d_lay, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                 &smd, sizeof(smd)),
                CUBLAS_STATUS_SUCCESS);

      cublasLtMatmulPreference_t pref = nullptr;
      ASSERT_EQ(cublasLtMatmulPreferenceCreate(&pref), CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &ws_bytes, sizeof(ws_bytes)),
                CUBLAS_STATUS_SUCCESS);
      std::array<cublasLtMatmulHeuristicResult_t, 16> res{};
      int found = 0;
      const cublasStatus_t hs =
          cublasLtMatmulAlgoGetHeuristic(lt_h, op, a_lay, b_lay, d_lay, d_lay, pref,
                                         static_cast<int>(res.size()), res.data(), &found);
      std::printf("[W8C-BENCH] w_vb cublasLt(%s) heuristic status=%d found=%d\n",
                  out_f16 ? "F16->F16" : "F16->F32", static_cast<int>(hs), found);
      const float alpha = 1.0f;
      const float beta = 0.0f;
      void* dptr = reinterpret_cast<void*>(out_f16 ? out_f16_addr : out_addr);
      for (int i = 0; i < std::min(found, 6); ++i) {
        if (res[static_cast<std::size_t>(i)].state != CUBLAS_STATUS_SUCCESS) continue;
        int algo_id = -1;
        int splitk = -1;
        std::size_t sz = 0;
        (void)cublasLtMatmulAlgoConfigGetAttribute(&res[static_cast<std::size_t>(i)].algo,
                                                   CUBLASLT_ALGO_CONFIG_ID, &algo_id,
                                                   sizeof(algo_id), &sz);
        (void)cublasLtMatmulAlgoConfigGetAttribute(&res[static_cast<std::size_t>(i)].algo,
                                                   CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk,
                                                   sizeof(splitk), &sz);
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "w_vb lt(%s) #%d id=%d sk=%d ws=%zu",
                      out_f16 ? "F16" : "F32", i, algo_id, splitk,
                      res[static_cast<std::size_t>(i)].workspaceSize);
        time_fn(lbl, 10, [&] {
          ASSERT_EQ(
              cublasLtMatmul(lt_h, op, &alpha, w_vb->data, a_lay, att_perm->data, b_lay, &beta,
                             dptr, d_lay, dptr, d_lay, &res[static_cast<std::size_t>(i)].algo,
                             ws_ptr, res[static_cast<std::size_t>(i)].workspaceSize, stream),
              CUBLAS_STATUS_SUCCESS);
        });
      }
      (void)cublasLtMatmulPreferenceDestroy(pref);
      (void)cublasLtMatrixLayoutDestroy(d_lay);
      (void)cublasLtMatrixLayoutDestroy(b_lay);
      (void)cublasLtMatrixLayoutDestroy(a_lay);
      (void)cublasLtMatmulDescDestroy(op);
    }
  }

  // --- 2. MoE Router [M=288, K=4096] x [K=4096, N=8192] ---
  {
    constexpr std::int64_t k = 4096;
    constexpr std::int64_t m = 288;
    constexpr std::int64_t n = 8192;
    auto arena = Checked(TensorArena::Create(16));
    ggml_context* ctx = arena.context();
    ggml_tensor* w_f16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, m);
    ggml_tensor* w_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    ggml_tensor* x_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    const std::uint64_t wf16_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(w_f16));
    const std::uint64_t wf32_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(w_f32));
    const std::uint64_t xf32_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(x_f32));
    TensorArena::Bind(w_f16, wf16_addr);
    TensorArena::Bind(w_f32, wf32_addr);
    TensorArena::Bind(x_f32, xf32_addr);
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(wf16_addr), 0x3c, ggml_nbytes(w_f16), stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(wf32_addr), 0x3f, ggml_nbytes(w_f32), stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(xf32_addr), 0x3f, ggml_nbytes(x_f32), stream),
              cudaSuccess);

    ggml_tensor* mul_f32prec = ggml_mul_mat(ctx, w_f16, x_f32);
    ggml_prec_set_acc(mul_f32prec, GGML_PREC_F32);
    const std::uint64_t out_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(mul_f32prec));
    TensorArena::Bind(mul_f32prec, out_addr);

    ggml_tensor* mul_f16 = ggml_mul_mat(ctx, w_f16, x_f32);
    TensorArena::Bind(mul_f16, out_addr);

    ggml_tensor* mul_tf32 = ggml_mul_mat(ctx, w_f16, x_f32);
    ggml_prec_set_acc(mul_tf32, GGML_PREC_F32);
    mul_tf32->op_params[llmp::kernels::ggml::kTf32OpParam] = 1;
    TensorArena::Bind(mul_tf32, out_addr);
    Finish();

    time_fn("router MulMatCublas GGML_PREC_F32 (baseline)", 20, [&] {
      ASSERT_TRUE(llmp::kernels::ggml::MulMatCublas(*launch, mul_f32prec).has_value());
    });
    time_fn("router cublasSgemm 1024-chunked (exact F32)", 20, [&] {
      const float alpha = 1.0f;
      const float beta = 0.0f;
      for (int col = 0; col < n; col += 1024) {
        ASSERT_EQ(
            cublasSgemm(
                handle->native(), CUBLAS_OP_T, CUBLAS_OP_N, m, 1024, k, &alpha,
                reinterpret_cast<const float*>(wf32_addr), k,
                reinterpret_cast<const float*>(xf32_addr) + (static_cast<std::size_t>(col) * k), k,
                &beta, reinterpret_cast<float*>(out_addr) + (static_cast<std::size_t>(col) * m), m),
            CUBLAS_STATUS_SUCCESS);
      }
    });
    time_fn("router MulMatCublas TF32 (plan.tf32=true)", 20, [&] {
      const auto r = llmp::kernels::ggml::MulMatCublas(*launch, mul_tf32);
      ASSERT_TRUE(r.has_value()) << r.error().detail;
    });
    time_fn("router MulMatCublas F16-TC (no PREC_F32)", 20,
            [&] { ASSERT_TRUE(llmp::kernels::ggml::MulMatCublas(*launch, mul_f16).has_value()); });

    // Also probe cublasLt exact FP32 (CUBLAS_COMPUTE_32F) for [288, 4096] x [4096, 8192].
    {
      cublasLtMatmulDesc_t op = nullptr;
      cublasLtMatrixLayout_t a_lay = nullptr;
      cublasLtMatrixLayout_t b_lay = nullptr;
      cublasLtMatrixLayout_t d_lay = nullptr;
      const cublasOperation_t transa = CUBLAS_OP_T;
      ASSERT_EQ(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(
          cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)),
          CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatrixLayoutCreate(&a_lay, CUDA_R_32F, k, m, k), CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatrixLayoutCreate(&b_lay, CUDA_R_32F, k, n, k), CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatrixLayoutCreate(&d_lay, CUDA_R_32F, m, n, m), CUBLAS_STATUS_SUCCESS);
      cublasLtMatmulPreference_t pref = nullptr;
      ASSERT_EQ(cublasLtMatmulPreferenceCreate(&pref), CUBLAS_STATUS_SUCCESS);
      ASSERT_EQ(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &ws_bytes, sizeof(ws_bytes)),
                CUBLAS_STATUS_SUCCESS);
      std::array<cublasLtMatmulHeuristicResult_t, 8> res{};
      int found = 0;
      const cublasStatus_t hs =
          cublasLtMatmulAlgoGetHeuristic(lt_h, op, a_lay, b_lay, d_lay, d_lay, pref,
                                         static_cast<int>(res.size()), res.data(), &found);
      std::printf("[W8C-BENCH] router lt(exact F32) status=%d found=%d\n", static_cast<int>(hs),
                  found);
      const float alpha = 1.0f;
      const float beta = 0.0f;
      for (int i = 0; i < std::min(found, 4); ++i) {
        if (res[static_cast<std::size_t>(i)].state != CUBLAS_STATUS_SUCCESS) continue;
        int algo_id = -1;
        std::size_t sz = 0;
        (void)cublasLtMatmulAlgoConfigGetAttribute(&res[static_cast<std::size_t>(i)].algo,
                                                   CUBLASLT_ALGO_CONFIG_ID, &algo_id,
                                                   sizeof(algo_id), &sz);
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "router lt(exact F32) #%d id=%d", i, algo_id);
        time_fn(lbl, 20, [&] {
          ASSERT_EQ(cublasLtMatmul(lt_h, op, &alpha, reinterpret_cast<const void*>(wf32_addr),
                                   a_lay, reinterpret_cast<const void*>(xf32_addr), b_lay, &beta,
                                   reinterpret_cast<void*>(out_addr), d_lay,
                                   reinterpret_cast<void*>(out_addr), d_lay,
                                   &res[static_cast<std::size_t>(i)].algo, ws_ptr,
                                   res[static_cast<std::size_t>(i)].workspaceSize, stream),
                    CUBLAS_STATUS_SUCCESS);
        });
      }
      (void)cublasLtMatmulPreferenceDestroy(pref);
      (void)cublasLtMatrixLayoutDestroy(d_lay);
      (void)cublasLtMatrixLayoutDestroy(b_lay);
      (void)cublasLtMatrixLayoutDestroy(a_lay);
      (void)cublasLtMatmulDescDestroy(op);
    }
  }
}

TEST_F(GgmlCublasTest, Tf32HalfWeightRouterParityAndRouting) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  if ((100 * major) + (10 * minor) < 800) GTEST_SKIP() << "Requires Ampere+ hardware";

  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  auto launch = Launcher(handle.get(), Bytes(64ULL << 20));
  ASSERT_NE(launch, nullptr);

  constexpr std::int64_t k = 256;
  constexpr std::int64_t m = 288;
  for (const ggml_type w_type : {GGML_TYPE_F16, GGML_TYPE_BF16}) {
    // At n=17 (just above MMF's 16-column cap) and n=64, D-126 TF32 on
    // F16/BF16 router_f32 weights must plan & execute through MulMatCublas with
    // TF32 parity against FP64 reference. At n=8 and n=16 (inside MMVF/MMF
    // bands), it must stay rejected by PlanMulMatCublas so decode/verify keeps
    // exact/native paths and D-108 max_decode_rows stays consistent.
    for (const std::int64_t n : {8, 16, 17, 64}) {
      SCOPED_TRACE(std::string(w_type == GGML_TYPE_F16 ? "F16" : "BF16") +
                   "_n=" + std::to_string(n));
      auto arena = Checked(TensorArena::Create(16));
      ggml_context* ctx = arena.context();
      ggml_tensor* w = ggml_new_tensor_2d(ctx, w_type, k, m);
      ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
      const std::uint64_t w_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(w));
      const std::uint64_t x_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(x));
      TensorArena::Bind(w, w_addr);
      TensorArena::Bind(x, x_addr);

      std::vector<double> w_ref(static_cast<std::size_t>(k * m));
      if (w_type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> w_h(w_ref.size());
        for (std::size_t i = 0; i < w_h.size(); ++i) {
          w_h[i] = ggml_fp32_to_fp16(Value(613, i) * 0.25f);
          w_ref[i] = static_cast<double>(ggml_fp16_to_fp32(w_h[i]));
        }
        Upload(w_addr, w_h.data(), ggml_nbytes(w));
      } else {
        std::vector<ggml_bf16_t> w_b(w_ref.size());
        for (std::size_t i = 0; i < w_b.size(); ++i) {
          w_b[i] = ggml_fp32_to_bf16(Value(613, i) * 0.25f);
          w_ref[i] = static_cast<double>(ggml_bf16_to_fp32(w_b[i]));
        }
        Upload(w_addr, w_b.data(), ggml_nbytes(w));
      }
      std::vector<float> x_f(static_cast<std::size_t>(k * n));
      std::vector<double> x_ref(x_f.size());
      for (std::size_t i = 0; i < x_f.size(); ++i) {
        x_f[i] = Value(919, i) * 0.25f;
        x_ref[i] = static_cast<double>(x_f[i]);
      }
      Upload(x_addr, x_f.data(), ggml_nbytes(x));

      ggml_tensor* mul = ggml_mul_mat(ctx, w, x);
      ggml_prec_set_acc(mul, GGML_PREC_F32);
      mul->op_params[llmp::kernels::ggml::kTf32OpParam] = 1;
      const std::uint64_t out_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(mul));
      TensorArena::Bind(mul, out_addr);

      const auto plan = llmp::kernels::ggml::PlanMulMatCublas(*launch, mul);
      if (n <= 16) {
        EXPECT_FALSE(plan.has_value());
        continue;
      }
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      EXPECT_TRUE(plan->tf32);
      EXPECT_EQ(plan->compute, GGML_TYPE_F32);
      ASSERT_TRUE(llmp::kernels::ggml::MulMatCublas(*launch, mul).has_value());
      Finish();

      const std::vector<float> got = Download(out_addr, static_cast<std::size_t>(m * n));
      std::vector<double> want(static_cast<std::size_t>(m * n), 0.0);
      for (std::int64_t col = 0; col < n; ++col) {
        for (std::int64_t row = 0; row < m; ++row) {
          double acc = 0.0;
          for (std::int64_t d = 0; d < k; ++d) {
            acc += w_ref[static_cast<std::size_t>(d + row * k)] *
                   x_ref[static_cast<std::size_t>(d + col * k)];
          }
          want[static_cast<std::size_t>(row + col * m)] = acc;
        }
      }
      EXPECT_LT(Worst(got, want), 5e-3);
    }
  }
}

TEST_F(GgmlCublasMemoryTest, StridedBatchedF16ToF16MatchesF32Output) {
  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  auto launch = Launcher(handle.get(), Bytes(64ULL << 20));
  ASSERT_NE(launch, nullptr);

  constexpr std::int64_t kK = 512;
  constexpr std::int64_t kM = 256;
  constexpr std::int64_t kN = 64;
  constexpr std::int64_t kBatchHeads = 64;

  auto arena = Checked(TensorArena::Create(16));
  ggml_context* ctx = arena.context();
  ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kK, kM, kBatchHeads);
  ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kK, kN, kBatchHeads);
  const std::uint64_t w_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(w));
  const std::uint64_t x_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(x));
  TensorArena::Bind(w, w_addr);
  TensorArena::Bind(x, x_addr);

  std::vector<ggml_fp16_t> w_h(static_cast<std::size_t>(ggml_nelements(w)));
  for (std::size_t i = 0; i < w_h.size(); ++i) w_h[i] = ggml_fp32_to_fp16(Value(701, i) * 0.05f);
  std::vector<ggml_fp16_t> x_h(static_cast<std::size_t>(ggml_nelements(x)));
  for (std::size_t i = 0; i < x_h.size(); ++i) x_h[i] = ggml_fp32_to_fp16(Value(709, i) * 0.1f);
  Upload(w_addr, w_h.data(), ggml_nbytes(w));
  Upload(x_addr, x_h.data(), ggml_nbytes(x));

  ggml_tensor* mul_f32 = ggml_mul_mat(ctx, w, x);
  const std::uint64_t out_f32_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(mul_f32));
  TensorArena::Bind(mul_f32, out_f32_addr);

  ggml_tensor* mul_f16 = ggml_mul_mat(ctx, w, x);
  mul_f16->type = GGML_TYPE_F16;
  mul_f16->nb[0] = sizeof(ggml_fp16_t);
  mul_f16->nb[1] = mul_f16->nb[0] * static_cast<std::size_t>(mul_f16->ne[0]);
  mul_f16->nb[2] = mul_f16->nb[1] * static_cast<std::size_t>(mul_f16->ne[1]);
  mul_f16->nb[3] = mul_f16->nb[2] * static_cast<std::size_t>(mul_f16->ne[2]);
  const std::uint64_t out_f16_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(mul_f16));
  TensorArena::Bind(mul_f16, out_f16_addr);

  const auto plan_f16 = llmp::kernels::ggml::PlanMulMatCublas(*launch, mul_f16);
  ASSERT_TRUE(plan_f16.has_value()) << plan_f16.error().detail;
  EXPECT_EQ(plan_f16->gemm, llmp::kernels::ggml::CublasGemm::kGemmStridedBatchedEx);
  EXPECT_EQ(plan_f16->compute, GGML_TYPE_F16);
  EXPECT_EQ(plan_f16->scratch, 0U);

  ASSERT_TRUE(llmp::kernels::ggml::MulMatCublas(*launch, mul_f32).has_value());
  ASSERT_TRUE(llmp::kernels::ggml::MulMatCublas(*launch, mul_f16).has_value());
  Finish();

  const std::size_t total = static_cast<std::size_t>(ggml_nelements(mul_f32));
  const std::vector<float> got_f32 = Download(out_f32_addr, total);
  std::vector<ggml_fp16_t> got_f16_raw(total);
  ASSERT_EQ(cudaMemcpy(got_f16_raw.data(), reinterpret_cast<const void*>(out_f16_addr),
                       total * sizeof(ggml_fp16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);

  double worst = 0.0;
  for (std::size_t i = 0; i < total; ++i) {
    const double ref = static_cast<double>(ggml_fp16_to_fp32(ggml_fp32_to_fp16(got_f32[i])));
    const double got = static_cast<double>(ggml_fp16_to_fp32(got_f16_raw[i]));
    worst = std::max(worst, std::abs(got - ref));
  }
  EXPECT_LT(worst, 2e-3);
}

TEST_F(GgmlCublasMemoryTest, StridedBatchedWvbBenchmarkAndParity) {
  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  auto launch = Launcher(handle.get(), Bytes(64ULL << 20));
  ASSERT_NE(launch, nullptr);

  // GLM-5.3 MLA w_vb 8K prefill shape:
  // w_vb: [512, 256, 64] F16, att_in: [512, 64, 8192] F16 permuted {0, 2, 1, 3}
  // -> perm_in: [512, 8192, 64] F16 with ldb = 512*64 = 32768, smb = 512.
  constexpr std::int64_t kK = 512;
  constexpr std::int64_t kM = 256;
  constexpr std::int64_t kN = 8192;
  constexpr std::int64_t kBatchHeads = 64;

  auto arena = Checked(TensorArena::Create(32));
  ggml_context* ctx = arena.context();
  ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kK, kM, kBatchHeads);
  ggml_tensor* x_base = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kK, kBatchHeads, kN);
  const std::uint64_t w_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(w));
  const std::uint64_t x_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(x_base));
  TensorArena::Bind(w, w_addr);
  TensorArena::Bind(x_base, x_addr);

  auto dev_ptr = [](std::uint64_t addr) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<void*>(addr);
  };

  // Fill with small deterministic F16 values.
  {
    std::vector<ggml_fp16_t> w_h(static_cast<std::size_t>(ggml_nelements(w)));
    for (std::size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = ggml_fp32_to_fp16(Value(733, i) * 0.05f);
    }
    ASSERT_EQ(cudaMemcpy(dev_ptr(w_addr), w_h.data(), ggml_nbytes(w), cudaMemcpyHostToDevice),
              cudaSuccess);
    std::vector<ggml_fp16_t> x_h(static_cast<std::size_t>(ggml_nelements(x_base)));
    for (std::size_t i = 0; i < x_h.size(); ++i) {
      x_h[i] = ggml_fp32_to_fp16(Value(743, i) * 0.1f);
    }
    ASSERT_EQ(cudaMemcpy(dev_ptr(x_addr), x_h.data(), ggml_nbytes(x_base), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  AwaitLegacySetup();

  ggml_tensor* x_perm = ggml_permute(ctx, x_base, 0, 2, 1, 3);
  TensorArena::Bind(x_perm, x_addr);

  ggml_tensor* mul_packed = ggml_mul_mat(ctx, w, x_perm);
  const std::uint64_t packed_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(mul_packed));
  TensorArena::Bind(mul_packed, packed_addr);

  ggml_tensor* out_perm_view = ggml_permute(ctx, mul_packed, 0, 2, 1, 3);
  TensorArena::Bind(out_perm_view, packed_addr);
  ggml_tensor* out_cont = ggml_cont(ctx, out_perm_view);
  const std::uint64_t cont_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(out_cont));
  TensorArena::Bind(out_cont, cont_addr);

  const std::uint64_t strided_ex_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(out_cont));
  const std::uint64_t strided_lt_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(out_cont));

  const void* w_ptr = dev_ptr(w_addr);
  const void* x_ptr = dev_ptr(x_addr);
  void* packed_ptr = dev_ptr(packed_addr);
  void* strided_ex_ptr = dev_ptr(strided_ex_addr);
  void* strided_lt_ptr = dev_ptr(strided_lt_addr);

  const int m = static_cast<int>(kM);
  const int n = static_cast<int>(kN);
  const int k = static_cast<int>(kK);
  const int batch = static_cast<int>(kBatchHeads);
  const int lda = k;
  const long long sma = static_cast<long long>(k) * m;
  const int ldb = static_cast<int>(k * kBatchHeads);
  const long long smb = k;
  const int ldc_p = m;
  const long long smc_p = static_cast<long long>(m) * n;
  const int ldc_s = static_cast<int>(m * kBatchHeads);
  const long long smc_s = m;
  const float alpha = 1.0f;
  const float beta = 0.0f;

  cublasHandle_t cublas_h = handle->native();
  auto* cu_stream = reinterpret_cast<cudaStream_t>(Checked(execution_->Submission(stream_)).handle);
  ASSERT_EQ(cublasSetStream(cublas_h, cu_stream), CUBLAS_STATUS_SUCCESS);

  // Build cublasLt strided-batched F16xF16->F32 heuristic for both packed and strided C.
  auto* lt_h = reinterpret_cast<cublasLtHandle_t>(cublas_h);
  auto make_lt = [&](int ldc_val, long long smc_val, cublasLtMatmulDesc_t& op,
                     cublasLtMatrixLayout_t& la, cublasLtMatrixLayout_t& lb,
                     cublasLtMatrixLayout_t& ld, cublasLtMatmulAlgo_t& algo,
                     std::size_t& ws_size) -> bool {
    const cublasOperation_t transa = CUBLAS_OP_T;
    if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)) !=
        CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    auto set_b = [&](cublasLtMatrixLayout_t layout, long long stride) {
      const std::int64_t s64 = stride;
      return cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch,
                                              sizeof(batch)) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                              &s64, sizeof(s64)) == CUBLAS_STATUS_SUCCESS;
    };
    if (cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(m), lda) != CUBLAS_STATUS_SUCCESS ||
        !set_b(la, sma) ||
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(n), ldb) != CUBLAS_STATUS_SUCCESS ||
        !set_b(lb, smb) ||
        cublasLtMatrixLayoutCreate(&ld, CUDA_R_32F, static_cast<std::uint64_t>(m),
                                   static_cast<std::uint64_t>(n),
                                   ldc_val) != CUBLAS_STATUS_SUCCESS ||
        !set_b(ld, smc_val)) {
      return false;
    }
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    const std::size_t max_ws = handle->workspace().size.value();
    (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                               &max_ws, sizeof(max_ws));
    std::array<cublasLtMatmulHeuristicResult_t, 16> res{};
    int found = 0;
    const auto st = cublasLtMatmulAlgoGetHeuristic(
        lt_h, op, la, lb, ld, ld, pref, static_cast<int>(res.size()), res.data(), &found);
    (void)cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || found <= 0) return false;
    const auto count = std::min(static_cast<std::size_t>(found), res.size());
    std::size_t pick = res.size();
    for (std::size_t i = 0; i < count; ++i) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > max_ws) continue;
      int algo_id = 0;
      std::size_t sz = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id,
                                               sizeof(algo_id), &sz) == CUBLAS_STATUS_SUCCESS &&
          algo_id == 67) {
        pick = i;
        break;
      }
      if (pick == res.size()) pick = i;
    }
    if (pick == res.size()) return false;
    algo = res[pick].algo;
    ws_size = res[pick].workspaceSize;
    int chosen_id = 0;
    std::size_t sz = 0;
    (void)cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_ID, &chosen_id,
                                               sizeof(chosen_id), &sz);
    std::println("  cublasLt (ldc={}, smc={}): found={} picked={} algo_id={} ws={}", ldc_val,
                 smc_val, found, pick, chosen_id, ws_size);
    return true;
  };

  cublasLtMatmulDesc_t op_p = nullptr;
  cublasLtMatmulDesc_t op_s = nullptr;
  cublasLtMatrixLayout_t la_p = nullptr;
  cublasLtMatrixLayout_t lb_p = nullptr;
  cublasLtMatrixLayout_t ld_p = nullptr;
  cublasLtMatrixLayout_t la_s = nullptr;
  cublasLtMatrixLayout_t lb_s = nullptr;
  cublasLtMatrixLayout_t ld_s = nullptr;
  cublasLtMatmulAlgo_t algo_p{};
  cublasLtMatmulAlgo_t algo_s{};
  std::size_t ws_p = 0;
  std::size_t ws_s = 0;
  const bool has_lt_packed = make_lt(ldc_p, smc_p, op_p, la_p, lb_p, ld_p, algo_p, ws_p);
  const bool has_lt_strided = make_lt(ldc_s, smc_s, op_s, la_s, lb_s, ld_s, algo_s, ws_s);
  void* lt_ws = dev_ptr(handle->workspace().base);

  // 1) Run baseline (packed Ex + Cont(Permute))
  ASSERT_EQ(cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w_ptr,
                                       CUDA_R_16F, lda, sma, x_ptr, CUDA_R_16F, ldb, smb, &beta,
                                       packed_ptr, CUDA_R_32F, ldc_p, smc_p, batch,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            CUBLAS_STATUS_SUCCESS);
  ASSERT_TRUE(llmp::kernels::ggml::Cont(*launch, out_cont).has_value());

  // 2) Run strided Ex
  ASSERT_EQ(cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w_ptr,
                                       CUDA_R_16F, lda, sma, x_ptr, CUDA_R_16F, ldb, smb, &beta,
                                       strided_ex_ptr, CUDA_R_32F, ldc_s, smc_s, batch,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            CUBLAS_STATUS_SUCCESS);

  // 3) Run strided Lt (if available)
  if (has_lt_strided) {
    ASSERT_EQ(
        cublasLtMatmul(lt_h, op_s, &alpha, w_ptr, la_s, x_ptr, lb_s, &beta, strided_lt_ptr, ld_s,
                       strided_lt_ptr, ld_s, &algo_s, ws_s > 0 ? lt_ws : nullptr, ws_s, cu_stream),
        CUBLAS_STATUS_SUCCESS);
  }
  Finish();

  // Verify parity on all elements.
  const auto total = static_cast<std::size_t>(ggml_nelements(out_cont));
  std::vector<float> ref(total);
  std::vector<float> got_ex(total);
  ASSERT_EQ(
      cudaMemcpy(ref.data(), dev_ptr(cont_addr), total * sizeof(float), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(got_ex.data(), dev_ptr(strided_ex_addr), total * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  std::size_t exact_mismatches = 0;
  double max_diff_ex = 0.0;
  for (std::size_t i = 0; i < total; ++i) {
    if (std::bit_cast<std::uint32_t>(ref[i]) != std::bit_cast<std::uint32_t>(got_ex[i])) {
      ++exact_mismatches;
    }
    max_diff_ex = std::max(max_diff_ex, std::abs(static_cast<double>(ref[i]) - got_ex[i]));
  }
  std::println("  Parity Ex strided vs packed+cont: bit_mismatches={}/{} max_abs_diff={:.6g}",
               exact_mismatches, total, max_diff_ex);
  EXPECT_LT(max_diff_ex, 1e-4);

  if (has_lt_strided) {
    std::vector<float> got_lt(total);
    ASSERT_EQ(cudaMemcpy(got_lt.data(), dev_ptr(strided_lt_addr), total * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    double max_diff_lt = 0.0;
    for (std::size_t i = 0; i < total; ++i) {
      max_diff_lt = std::max(max_diff_lt, std::abs(static_cast<double>(ref[i]) - got_lt[i]));
    }
    std::println("  Parity Lt strided vs packed+cont: max_abs_diff={:.6g}", max_diff_lt);
    EXPECT_LT(max_diff_lt, 1e-4);
  }

  // Benchmark with CUDA events (3 warmup, 10 timed).
  auto bench = [&](const char* label, auto&& fn) {
    for (int i = 0; i < 3; ++i) fn();
    Finish();
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
    constexpr int kIters = 10;
    for (int i = 0; i < kIters; ++i) fn();
    ASSERT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
    float ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
    (void)cudaEventDestroy(ev0);
    (void)cudaEventDestroy(ev1);
    const double per_call = static_cast<double>(ms) / kIters;
    std::println("  Bench {:<34}: {:.3f} ms/call (11x = {:.2f} ms)", label, per_call,
                 per_call * 11.0);
  };

  bench("Ex packed (ldc=256) only", [&]() {
    ASSERT_EQ(cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w_ptr,
                                         CUDA_R_16F, lda, sma, x_ptr, CUDA_R_16F, ldb, smb, &beta,
                                         packed_ptr, CUDA_R_32F, ldc_p, smc_p, batch,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
              CUBLAS_STATUS_SUCCESS);
  });
  bench("Cont(Permute) only",
        [&]() { ASSERT_TRUE(llmp::kernels::ggml::Cont(*launch, out_cont).has_value()); });
  bench("Ex packed + Cont(Permute)", [&]() {
    ASSERT_EQ(cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w_ptr,
                                         CUDA_R_16F, lda, sma, x_ptr, CUDA_R_16F, ldb, smb, &beta,
                                         packed_ptr, CUDA_R_32F, ldc_p, smc_p, batch,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
              CUBLAS_STATUS_SUCCESS);
    ASSERT_TRUE(llmp::kernels::ggml::Cont(*launch, out_cont).has_value());
  });
  bench("Ex strided (ldc=16384, smc=256)", [&]() {
    ASSERT_EQ(cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w_ptr,
                                         CUDA_R_16F, lda, sma, x_ptr, CUDA_R_16F, ldb, smb, &beta,
                                         strided_ex_ptr, CUDA_R_32F, ldc_s, smc_s, batch,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
              CUBLAS_STATUS_SUCCESS);
  });
  if (has_lt_packed) {
    bench("Lt packed (ldc=256) + Cont", [&]() {
      ASSERT_EQ(
          cublasLtMatmul(lt_h, op_p, &alpha, w_ptr, la_p, x_ptr, lb_p, &beta, packed_ptr, ld_p,
                         packed_ptr, ld_p, &algo_p, ws_p > 0 ? lt_ws : nullptr, ws_p, cu_stream),
          CUBLAS_STATUS_SUCCESS);
      ASSERT_TRUE(llmp::kernels::ggml::Cont(*launch, out_cont).has_value());
    });
  }
  if (has_lt_strided) {
    bench("Lt strided (ldc=16384, smc=256)", [&]() {
      ASSERT_EQ(cublasLtMatmul(lt_h, op_s, &alpha, w_ptr, la_s, x_ptr, lb_s, &beta, strided_lt_ptr,
                               ld_s, strided_lt_ptr, ld_s, &algo_s, ws_s > 0 ? lt_ws : nullptr,
                               ws_s, cu_stream),
                CUBLAS_STATUS_SUCCESS);
    });
  }

  if (ld_p != nullptr) (void)cublasLtMatrixLayoutDestroy(ld_p);
  if (lb_p != nullptr) (void)cublasLtMatrixLayoutDestroy(lb_p);
  if (la_p != nullptr) (void)cublasLtMatrixLayoutDestroy(la_p);
  if (op_p != nullptr) (void)cublasLtMatmulDescDestroy(op_p);
  if (ld_s != nullptr) (void)cublasLtMatrixLayoutDestroy(ld_s);
  if (lb_s != nullptr) (void)cublasLtMatrixLayoutDestroy(lb_s);
  if (la_s != nullptr) (void)cublasLtMatrixLayoutDestroy(la_s);
  if (op_s != nullptr) (void)cublasLtMatmulDescDestroy(op_s);
}

TEST_F(GgmlCublasMemoryTest, StridedBatchedTransposedOutputPlanAndLaunch) {
  auto handle = Handle();
  ASSERT_NE(handle, nullptr);
  auto launch = Launcher(handle.get(), Bytes(64ULL << 20));
  ASSERT_NE(launch, nullptr);

  constexpr std::int64_t kK = 128;
  constexpr std::int64_t kM = 64;
  constexpr std::int64_t kN = 96;
  constexpr std::int64_t kBatchHeads = 16;

  auto arena = Checked(TensorArena::Create(32));
  ggml_context* ctx = arena.context();
  ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kK, kM, kBatchHeads);
  ggml_tensor* x_base = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kK, kBatchHeads, kN);
  const std::uint64_t w_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(w));
  const std::uint64_t x_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(x_base));
  TensorArena::Bind(w, w_addr);
  TensorArena::Bind(x_base, x_addr);

  std::vector<ggml_fp16_t> w_h(static_cast<std::size_t>(ggml_nelements(w)));
  for (std::size_t i = 0; i < w_h.size(); ++i) w_h[i] = ggml_fp32_to_fp16(Value(811, i) * 0.05f);
  std::vector<ggml_fp16_t> x_h(static_cast<std::size_t>(ggml_nelements(x_base)));
  for (std::size_t i = 0; i < x_h.size(); ++i) x_h[i] = ggml_fp32_to_fp16(Value(821, i) * 0.1f);
  Upload(w_addr, w_h.data(), ggml_nbytes(w));
  Upload(x_addr, x_h.data(), ggml_nbytes(x_base));

  ggml_tensor* x_perm = ggml_permute(ctx, x_base, 0, 2, 1, 3);
  TensorArena::Bind(x_perm, x_addr);

  // Reference: packed F32 + Cont(Permute({0, 2, 1, 3})).
  ggml_tensor* mul_ref = ggml_mul_mat(ctx, w, x_perm);
  const std::uint64_t ref_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(mul_ref));
  TensorArena::Bind(mul_ref, ref_addr);
  ggml_tensor* perm_ref = ggml_permute(ctx, mul_ref, 0, 2, 1, 3);
  TensorArena::Bind(perm_ref, ref_addr);
  ggml_tensor* cont_ref = ggml_cont(ctx, perm_ref);
  const std::uint64_t cont_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(cont_ref));
  TensorArena::Bind(cont_ref, cont_addr);

  ASSERT_TRUE(llmp::kernels::ggml::MulMatCublas(*launch, mul_ref).has_value());
  ASSERT_TRUE(llmp::kernels::ggml::Cont(*launch, cont_ref).has_value());

  // Strided F32 output via PlanMulMatCublas + MulMatCublas.
  ggml_tensor* mul_strided = ggml_mul_mat(ctx, w, x_perm);
  mul_strided->nb[1] = cont_ref->nb[2];
  mul_strided->nb[2] = cont_ref->nb[1];
  mul_strided->nb[3] = cont_ref->nb[3];
  const std::uint64_t strided_addr = Allocate(Memory::kDeviceVmm, ggml_nbytes(cont_ref));
  TensorArena::Bind(mul_strided, strided_addr);

  const auto plan_f32 = llmp::kernels::ggml::PlanMulMatCublas(*launch, mul_strided);
  ASSERT_TRUE(plan_f32.has_value()) << plan_f32.error().detail;
  EXPECT_EQ(plan_f32->gemm, CublasGemm::kGemmStridedBatchedEx);
  EXPECT_TRUE(plan_f32->f32_output);
  EXPECT_EQ(plan_f32->scratch, 0U);
  ASSERT_TRUE(llmp::kernels::ggml::MulMatCublas(*launch, mul_strided).has_value());

  // Strided F16 output via PlanMulMatCublas + MulMatCublas.
  ggml_tensor* mul_strided_f16 = ggml_mul_mat(ctx, w, x_perm);
  mul_strided_f16->type = GGML_TYPE_F16;
  mul_strided_f16->nb[0] = sizeof(ggml_fp16_t);
  mul_strided_f16->nb[2] = sizeof(ggml_fp16_t) * static_cast<std::size_t>(kM);
  mul_strided_f16->nb[1] = mul_strided_f16->nb[2] * static_cast<std::size_t>(kBatchHeads);
  mul_strided_f16->nb[3] = mul_strided_f16->nb[1] * static_cast<std::size_t>(kN);
  const std::uint64_t strided_f16_addr = Allocate(Memory::kDeviceVmm, mul_strided_f16->nb[3]);
  TensorArena::Bind(mul_strided_f16, strided_f16_addr);

  const auto plan_f16 = llmp::kernels::ggml::PlanMulMatCublas(*launch, mul_strided_f16);
  ASSERT_TRUE(plan_f16.has_value()) << plan_f16.error().detail;
  EXPECT_EQ(plan_f16->gemm, CublasGemm::kGemmStridedBatchedEx);
  EXPECT_EQ(plan_f16->scratch, 0U);
  ASSERT_TRUE(llmp::kernels::ggml::MulMatCublas(*launch, mul_strided_f16).has_value());
  Finish();

  const auto total = static_cast<std::size_t>(ggml_nelements(cont_ref));
  const std::vector<float> ref_f32 = Download(cont_addr, total);
  const std::vector<float> got_f32 = Download(strided_addr, total);
  // Both against the FP64 product of the F16 inputs, in cont_ref's layout
  // [M, heads, N]: cuBLAS may pick another algorithm (and summation order) for
  // the strided output, so the two paths agree in quality, not in bits. Each
  // error is relative to the element's sum of |w·x|; the strided path is held
  // to the packed path's own error (twice it, or FP32 rounding at K=128).
  std::vector<double> truth(total);
  std::vector<double> magnitude(total);
  for (std::int64_t n = 0; n < kN; ++n) {
    for (std::int64_t h = 0; h < kBatchHeads; ++h) {
      for (std::int64_t m = 0; m < kM; ++m) {
        double sum = 0.0;
        double abs_sum = 0.0;
        for (std::int64_t k = 0; k < kK; ++k) {
          const double wv =
              ggml_fp16_to_fp32(w_h[static_cast<std::size_t>(k + (kK * (m + (kM * h))))]);
          const double xv =
              ggml_fp16_to_fp32(x_h[static_cast<std::size_t>(k + (kK * (h + (kBatchHeads * n))))]);
          sum += wv * xv;
          abs_sum += std::abs(wv * xv);
        }
        const auto at = static_cast<std::size_t>(m + (kM * (h + (kBatchHeads * n))));
        truth[at] = sum;
        magnitude[at] = std::max(abs_sum, 1e-30);
      }
    }
  }
  double worst_ref = 0.0;
  double worst_got = 0.0;
  for (std::size_t i = 0; i < total; ++i) {
    worst_ref =
        std::max(worst_ref, std::abs(static_cast<double>(ref_f32[i]) - truth[i]) / magnitude[i]);
    worst_got =
        std::max(worst_got, std::abs(static_cast<double>(got_f32[i]) - truth[i]) / magnitude[i]);
  }
  EXPECT_LE(worst_got, std::max(2.0 * worst_ref, static_cast<double>(kK) * 0x1p-24))
      << "strided " << worst_got << " packed " << worst_ref;

  std::vector<ggml_fp16_t> got_f16_raw(total);
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  ASSERT_EQ(cudaMemcpy(got_f16_raw.data(), reinterpret_cast<const void*>(strided_f16_addr),
                       total * sizeof(ggml_fp16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  double worst_f16 = 0.0;
  for (std::size_t i = 0; i < total; ++i) {
    const auto ref_v =
        static_cast<double>(ggml_fp16_to_fp32(ggml_fp32_to_fp16(static_cast<float>(truth[i]))));
    const auto got_v = static_cast<double>(ggml_fp16_to_fp32(got_f16_raw[i]));
    worst_f16 = std::max(worst_f16, std::abs(got_v - ref_v));
  }
  EXPECT_LT(worst_f16, 2e-3);

  // Negative check: arbitrary padded stride (not {0,2,1,3}) must be rejected.
  ggml_tensor* mul_bad = ggml_mul_mat(ctx, w, x_perm);
  mul_bad->nb[1] = sizeof(float) * static_cast<std::size_t>(kM + 8);
  mul_bad->nb[2] = mul_bad->nb[1] * static_cast<std::size_t>(kN);
  mul_bad->nb[3] = mul_bad->nb[2] * static_cast<std::size_t>(kBatchHeads);
  const std::uint64_t bad_addr = Allocate(Memory::kDeviceVmm, mul_bad->nb[3]);
  TensorArena::Bind(mul_bad, bad_addr);
  EXPECT_FALSE(llmp::kernels::ggml::PlanMulMatCublas(*launch, mul_bad).has_value());
}

}  // namespace
