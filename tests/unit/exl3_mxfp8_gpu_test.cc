// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GPU parity and speed tests for dense EXL3 MXFP8 reconstruction + CUTLASS
// block-scaled GEMM (kernels/exl3/mxfp8_recon.h) against the F16
// `reconstruct_had_kernel` + cuBLASLt reference.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <print>
#include <random>
#include <vector>

#include "checked.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "kernels/device/mxfp8_cutlass.h"
#include "kernels/exl3/launch.h"
#include "kernels/exl3/linear.h"
#include "kernels/exl3/mxfp8_recon.h"
#include "kernels/exl3/recon_gemm.h"
#include "kernels/exl3/validate.h"
#include "legacy_stream.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

using llmp::test_support::Checked;

namespace {

using llmp::test_support::AwaitLegacySetup;

namespace exl3 = llmp::kernels::exl3;

struct DeviceBuffer {
  void* ptr = nullptr;
  std::uint64_t bytes = 0;

  DeviceBuffer() = default;
  explicit DeviceBuffer(std::uint64_t n) : bytes(n) {
    if (n > 0) {
      EXPECT_EQ(cudaMalloc(&ptr, n), cudaSuccess);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      if (ptr != nullptr) cudaFree(ptr);
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  ~DeviceBuffer() {
    if (ptr != nullptr) cudaFree(ptr);
  }
  std::uint64_t addr() const { return reinterpret_cast<std::uint64_t>(ptr); }
};

std::uint32_t QueryDeviceFeatures(int device, int& sms) {
  int major = 0;
  int minor = 0;
  sms = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
    return 0;
  }
  return llmp::execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
}

double CosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) {
  EXPECT_EQ(a.size(), b.size());
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_TRUE(std::isfinite(a[i])) << "non-finite reference at " << i;
    EXPECT_TRUE(std::isfinite(b[i])) << "non-finite mxfp8 at " << i;
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na == 0.0 || nb == 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

struct SyntheticExl3 {
  DeviceBuffer trellis;
  DeviceBuffer suh;
  DeviceBuffer svh;
  exl3::Weights weights;
};

SyntheticExl3 MakeWeights(int k, int n, int bits, llmp::format::Codebook codebook,
                          std::uint32_t seed) {
  std::mt19937 rng(seed);
  const std::uint64_t trellis_words = (static_cast<std::uint64_t>(k) / 16ULL) *
                                      (static_cast<std::uint64_t>(n) / 16ULL) *
                                      static_cast<std::uint64_t>(16 * bits);
  std::vector<std::uint16_t> h_trellis(trellis_words);
  for (auto& w : h_trellis) {
    w = static_cast<std::uint16_t>(rng());
  }
  std::vector<__half> h_suh(static_cast<std::size_t>(k));
  std::vector<__half> h_svh(static_cast<std::size_t>(n));
  for (auto& s : h_suh) s = __float2half((rng() & 1U) != 0U ? 1.0f : -1.0f);
  for (auto& s : h_svh) s = __float2half((rng() & 1U) != 0U ? 1.0f : -1.0f);

  SyntheticExl3 out;
  out.trellis = DeviceBuffer(trellis_words * sizeof(std::uint16_t));
  out.suh = DeviceBuffer(static_cast<std::uint64_t>(k) * sizeof(__half));
  out.svh = DeviceBuffer(static_cast<std::uint64_t>(n) * sizeof(__half));
  EXPECT_EQ(
      cudaMemcpy(out.trellis.ptr, h_trellis.data(), out.trellis.bytes, cudaMemcpyHostToDevice),
      cudaSuccess);
  EXPECT_EQ(cudaMemcpy(out.suh.ptr, h_suh.data(), out.suh.bytes, cudaMemcpyHostToDevice),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpy(out.svh.ptr, h_svh.data(), out.svh.bytes, cudaMemcpyHostToDevice),
            cudaSuccess);
  out.weights = exl3::Weights{
      .trellis = out.trellis.addr(),
      .suh = out.suh.addr(),
      .svh = out.svh.addr(),
      .k = k,
      .n = n,
      .bits = bits,
      .codebook = codebook,
      .half_bit = false,
  };
  return out;
}

TEST(Exl3Mxfp8GpuTest, RefusesUnsupportedCapabilities) {
  EXPECT_FALSE(exl3::DenseMxfp8Supported(0U));
  EXPECT_FALSE(exl3::DenseMxfp8Supported(llmp::execution::kHwFp8));
  EXPECT_FALSE(exl3::DenseMxfp8Supported(llmp::execution::kBlockScaledMma));

  // Even when a device has kHwFp8 | kBlockScaledMma (e.g. sm_100), dense MXFP8
  // must refuse if the build has no compiled CUTLASS image for that arch.
  constexpr std::uint32_t kBoth = llmp::execution::kHwFp8 | llmp::execution::kBlockScaledMma;
  EXPECT_FALSE(llmp::kernels::device::mxfp8::CompiledForDevice(86U));
  EXPECT_FALSE(llmp::kernels::device::mxfp8::CompiledForDevice(100U));
  EXPECT_FALSE(exl3::DenseMxfp8Supported(kBoth, 86U));
  EXPECT_FALSE(exl3::DenseMxfp8Supported(kBoth, 100U));

  // Probing active-device CUTLASS image availability must never pollute CUDA
  // error state, whether the active GPU has a compiled image or not.
  int count = 0;
  if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
    cudaDeviceProp prop{};
    ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
    const auto arch = static_cast<std::uint32_t>((prop.major * 10) + prop.minor);
    const bool compiled = llmp::kernels::device::mxfp8::CompiledForDevice(arch);
    EXPECT_EQ(llmp::kernels::device::mxfp8::Available(), compiled);
    EXPECT_EQ(llmp::kernels::device::mxfp8::GroupedGemmAvailable(), compiled);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    if (compiled) {
      EXPECT_TRUE(exl3::DenseMxfp8Supported(llmp::execution::FeaturesForArch(arch), arch));
    }
  }

  const exl3::DenseMxfp8Operands empty{};
  auto res = exl3::LaunchDenseMxfp8(nullptr, 0, 48, 0U, empty);
  ASSERT_FALSE(res);
  EXPECT_EQ(res.error().error, exl3::KernelError::kRejected);
}

TEST(Exl3Mxfp8GpuTest, DenseMxfp8ParityAndSpeed) {
  int sms = 0;
  const std::uint32_t features = QueryDeviceFeatures(0, sms);
  if (!exl3::DenseMxfp8Supported(features)) {
    GTEST_SKIP() << "device lacks HW FP8 + block-scaled MMA or MXFP8 kernels";
  }

  auto exec = llmp::providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(exec) << exec.error().detail;
  auto stream_id = (*exec)->CreateStream();
  ASSERT_TRUE(stream_id) << stream_id.error().detail;
  DeviceBuffer locks(exl3::kLockBytes);
  auto launch = exl3::LaunchContext::Create(0, **exec, *stream_id, locks.addr());
  ASSERT_TRUE(launch) << launch.error().detail;
  auto recon_gemm = exl3::ReconGemm::Create();
  ASSERT_TRUE(recon_gemm) << recon_gemm.error().detail;

  struct Case {
    int m;
    int k;
    int n;
    int bits;
    llmp::format::Codebook cb;
    exl3::Output output;
    bool x_is_f32;
    int iters;
  };
  const std::vector<Case> cases{
      {512, 4096, 4096, 5, llmp::format::Codebook::kMcg, exl3::Output::kF16, false, 10},
      {512, 4096, 4096, 5, llmp::format::Codebook::kMcg, exl3::Output::kF32, true, 10},
      {2048, 4096, 4096, 5, llmp::format::Codebook::kMcg, exl3::Output::kF16, false, 10},
      {8192, 4096, 4096, 5, llmp::format::Codebook::kMcg, exl3::Output::kF16, false, 10},
      {512, 4096, 24576, 5, llmp::format::Codebook::kMcg, exl3::Output::kF16, false, 5},
      {8192, 4096, 24576, 5, llmp::format::Codebook::kMcg, exl3::Output::kF16, false, 5},
  };

  for (const auto& c : cases) {
    SyntheticExl3 w = MakeWeights(c.k, c.n, c.bits, c.cb, 42U + static_cast<std::uint32_t>(c.m));
    const std::uint32_t x_seed = 123U + static_cast<std::uint32_t>(c.n);
    std::mt19937 rng(x_seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    const std::size_t x_elems = static_cast<std::size_t>(c.m) * static_cast<std::size_t>(c.k);
    std::vector<__half> h_x_f16(x_elems);
    std::vector<float> h_x_f32(x_elems);
    for (std::size_t i = 0; i < x_elems; ++i) {
      const float v = dist(rng);
      h_x_f16[i] = __float2half(v);
      h_x_f32[i] = __half2float(h_x_f16[i]);
    }
    DeviceBuffer d_x_f16(x_elems * sizeof(__half));
    DeviceBuffer d_x_f32(c.x_is_f32 ? x_elems * sizeof(float) : 0ULL);
    ASSERT_EQ(cudaMemcpy(d_x_f16.ptr, h_x_f16.data(), d_x_f16.bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    if (c.x_is_f32) {
      ASSERT_EQ(cudaMemcpy(d_x_f32.ptr, h_x_f32.data(), d_x_f32.bytes, cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    AwaitLegacySetup();

    const auto out_elem_bytes = static_cast<std::uint64_t>(exl3::OutputBytes(c.output));
    const std::uint64_t y_bytes =
        static_cast<std::uint64_t>(c.m) * static_cast<std::uint64_t>(c.n) * out_elem_bytes;
    DeviceBuffer d_y_ref(y_bytes);
    DeviceBuffer d_y_mxfp8(y_bytes);
    DeviceBuffer d_w_f16(exl3::ReconstructScratchBytes(w.weights));
    DeviceBuffer d_ws(exl3::kReconWorkspaceBytes);

    // Reference: F16 reconstruct_had_kernel + cuBLASLt heuristic GEMM.
    const std::vector<int> slices = exl3::ReconstructSlices(c.n);
    std::vector<exl3::LtAlgorithm> algos;
    algos.reserve(slices.size());
    for (const int cols : slices) {
      algos.push_back(exl3::LtAlgorithm{
          .config = {}, .m = c.m, .k = c.k, .n = cols, .ldc = c.n, .output = c.output});
    }
    const exl3::ReconstructedOperands ref_op{
        .weights = w.weights,
        .x = d_x_f16.addr(),
        .xh = 0,
        .w = d_w_f16.addr(),
        .y = d_y_ref.addr(),
        .output = c.output,
        .m = c.m,
        .bias = 0,
        .workspace = d_ws.addr(),
    };
    auto ref_run = exl3::ReconstructedLinear(**launch, **recon_gemm, ref_op, /*fused=*/true, algos);
    ASSERT_TRUE(ref_run) << ref_run.error().detail;

    // Candidate: LaunchDenseMxfp8.
    const std::uint64_t x_mxfp8_bytes = exl3::DenseMxfp8InputScratchBytes(c.m, c.k);
    const std::uint64_t w_mxfp8_bytes =
        exl3::DenseMxfp8WeightScratchBytes(std::min(c.n, exl3::kReconstructSliceColumns), c.k);
    const std::uint64_t ws_mxfp8_bytes =
        exl3::DenseMxfp8WorkspaceBytes(c.m, c.n, c.k, c.output, sms, 0);
    EXPECT_LT(w_mxfp8_bytes, exl3::ReconstructScratchBytes(w.weights));
    DeviceBuffer d_x_mxfp8(x_mxfp8_bytes);
    DeviceBuffer d_w_mxfp8(w_mxfp8_bytes);
    DeviceBuffer d_ws_mxfp8(ws_mxfp8_bytes);

    const exl3::DenseMxfp8Operands mxfp8_op{
        .weights = w.weights,
        .x = c.x_is_f32 ? d_x_f32.addr() : d_x_f16.addr(),
        .x_mxfp8 = d_x_mxfp8.addr(),
        .w_mxfp8 = d_w_mxfp8.addr(),
        .y = d_y_mxfp8.addr(),
        .workspace = d_ws_mxfp8.addr(),
        .workspace_bytes = d_ws_mxfp8.bytes,
        .output = c.output,
        .m = c.m,
        .x_is_f32 = c.x_is_f32,
        .x_already_quantized = false,
    };
    auto cand_run = (*launch)->Run(
        [&](void* stream) { return exl3::LaunchDenseMxfp8(stream, 0, sms, features, mxfp8_op); });
    ASSERT_TRUE(cand_run) << cand_run.error().detail;
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Compare outputs on a strided sample (or full when small) to keep host readback fast.
    const std::size_t total_out = static_cast<std::size_t>(c.m) * static_cast<std::size_t>(c.n);
    std::vector<float> ref_f(total_out);
    std::vector<float> mxfp8_f(total_out);
    if (c.output == exl3::Output::kF32) {
      ASSERT_EQ(cudaMemcpy(ref_f.data(), d_y_ref.ptr, y_bytes, cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(mxfp8_f.data(), d_y_mxfp8.ptr, y_bytes, cudaMemcpyDeviceToHost),
                cudaSuccess);
    } else {
      std::vector<__half> ref_h(total_out);
      std::vector<__half> mxfp8_h(total_out);
      ASSERT_EQ(cudaMemcpy(ref_h.data(), d_y_ref.ptr, y_bytes, cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(mxfp8_h.data(), d_y_mxfp8.ptr, y_bytes, cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (std::size_t i = 0; i < total_out; ++i) {
        ref_f[i] = __half2float(ref_h[i]);
        mxfp8_f[i] = __half2float(mxfp8_h[i]);
      }
    }
    const double cos = CosineSimilarity(ref_f, mxfp8_f);
    EXPECT_GE(cos, 0.999) << "M=" << c.m << " K=" << c.k << " N=" << c.n;

    // Timed comparison via CUDA events on the same stream.
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);

    auto native = (*exec)->Submission(*stream_id);
    ASSERT_TRUE(native);
    auto* cu_stream = static_cast<cudaStream_t>(native->handle);

    // Warmup
    for (int i = 0; i < 2; ++i) {
      ASSERT_TRUE(exl3::ReconstructedLinear(**launch, **recon_gemm, ref_op, true, algos));
      ASSERT_TRUE((*launch)->Run(
          [&](void* s) { return exl3::LaunchDenseMxfp8(s, 0, sms, features, mxfp8_op); }));
    }
    ASSERT_EQ(cudaStreamSynchronize(cu_stream), cudaSuccess);

    ASSERT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
    for (int i = 0; i < c.iters; ++i) {
      ASSERT_TRUE(exl3::ReconstructedLinear(**launch, **recon_gemm, ref_op, true, algos));
    }
    ASSERT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
    float f16_ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&f16_ms, ev0, ev1), cudaSuccess);
    f16_ms /= static_cast<float>(c.iters);

    ASSERT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
    for (int i = 0; i < c.iters; ++i) {
      ASSERT_TRUE((*launch)->Run(
          [&](void* s) { return exl3::LaunchDenseMxfp8(s, 0, sms, features, mxfp8_op); }));
    }
    ASSERT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
    float mxfp8_ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&mxfp8_ms, ev0, ev1), cudaSuccess);
    mxfp8_ms /= static_cast<float>(c.iters);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    std::println(
        "ReconMxfp8 M={} K={} N={} bits={} out={} x_f32={}: cosine={:.6f} "
        "f16_ms={:.3f} mxfp8_ms={:.3f} speedup={:.2f}x",
        c.m, c.k, c.n, c.bits, c.output == exl3::Output::kF16 ? "F16" : "F32", c.x_is_f32 ? 1 : 0,
        cos, f16_ms, mxfp8_ms, f16_ms / mxfp8_ms);
  }

  auto fence = (*exec)->Record(*stream_id);
  ASSERT_TRUE(fence) << fence.error().detail;
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  while (Checked((*exec)->Query(*fence)) == llmp::providers::FenceState::kPending) {
  }
  ASSERT_TRUE((*exec)->Release(*fence));
  launch->reset();
  ASSERT_TRUE((*exec)->DestroyStream(*stream_id));
}

TEST(Exl3Mxfp8GpuTest, CheckDenseMxfp8EnforcesDisjointScratchAndInputSizing) {
  exl3::Weights w{.trellis = 0x10000000ULL,
                  .suh = 0x20000000ULL,
                  .svh = 0x21000000ULL,
                  .k = 256,
                  .n = 256,
                  .bits = 4,
                  .codebook = llmp::format::Codebook::kMul1,
                  .half_bit = false};
  // Even for m = 1 (< 4), x_mxfp8 must be sized with DenseMxfp8InputScratchBytes(m, k)
  // (padded rows + swizzled scales > m * k * 2), never aliased to F16 xh.
  const std::uint64_t x_mxfp8_bytes = exl3::DenseMxfp8InputScratchBytes(1, w.k);
  const std::uint64_t xh_bytes = static_cast<std::uint64_t>(1 * w.k * 2);
  EXPECT_GT(x_mxfp8_bytes, xh_bytes);

  exl3::DenseMxfp8Operands op{.weights = w,
                              .x = 0x30000000ULL,
                              .x_mxfp8 = 0x40000000ULL,
                              .w_mxfp8 = 0x50000000ULL,
                              .y = 0x60000000ULL,
                              .workspace = 0x70000000ULL,
                              .workspace_bytes = 4096,
                              .output = exl3::Output::kF16,
                              .m = 1,
                              .x_is_f32 = false,
                              .x_already_quantized = false};
  EXPECT_TRUE(exl3::CheckDenseMxfp8(op).has_value());

  // Placing w_mxfp8 right after F16 xh_bytes overlaps x_mxfp8's padded scales!
  exl3::DenseMxfp8Operands bad_small_m = op;
  bad_small_m.w_mxfp8 = op.x_mxfp8 + ((xh_bytes + 255ULL) & ~255ULL);
  EXPECT_FALSE(exl3::CheckDenseMxfp8(bad_small_m).has_value());

  // Overlapping w_mxfp8 and workspace must be rejected.
  exl3::DenseMxfp8Operands bad_ws = op;
  bad_ws.workspace = op.w_mxfp8;
  EXPECT_FALSE(exl3::CheckDenseMxfp8(bad_ws).has_value());
}

TEST(Exl3Mxfp8GpuTest, QuantizeInputMxfp8BitExactAndSpeed) {
  int sms = 0;
  const std::uint32_t features = QueryDeviceFeatures(0, sms);
  if (!exl3::DenseMxfp8Supported(features)) {
    GTEST_SKIP() << "device lacks HW FP8 + block-scaled MMA or MXFP8 kernels";
  }

  // Host reference matching device::mxfp8::ScaleCode / InverseScale.
  const auto ref_scale_code = [](float amax) -> std::uint8_t {
    const float scaled = amax * (1.0f / 448.0f);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &scaled, sizeof(bits));
    std::uint32_t e = (bits >> 23U) & 0xffU;
    if ((bits & 0x7fffffU) != 0U) ++e;
    return static_cast<std::uint8_t>(e > 253U ? 253U : e);
  };
  const auto decode_e4m3 = [](std::uint8_t code) -> float {
    const float sign = (code & 0x80U) != 0U ? -1.0f : 1.0f;
    const int exp = static_cast<int>((code >> 3U) & 0x0fU);
    const int mant = static_cast<int>(code & 0x07U);
    if (exp == 0) return sign * std::ldexp(static_cast<float>(mant) / 8.0f, -6);
    return sign * std::ldexp(1.0f + (static_cast<float>(mant) / 8.0f), exp - 7);
  };

  // Correctness across non-aligned row counts (verifies padded tail zeroing + scales + codes).
  struct Shape {
    int m;
    int k;
  };
  for (const Shape s :
       std::vector<Shape>{{1, 128}, {13, 256}, {127, 512}, {128, 256}, {129, 128}}) {
    const std::size_t elems = static_cast<std::size_t>(s.m) * static_cast<std::size_t>(s.k);
    std::mt19937 rng(991U + static_cast<std::uint32_t>(s.m * 31 + s.k));
    std::normal_distribution<float> dist(0.0f, 1.5f);
    std::vector<float> h_f32(elems);
    std::vector<__half> h_f16(elems);
    for (std::size_t i = 0; i < elems; ++i) {
      h_f16[i] = __float2half(dist(rng));
      h_f32[i] = __half2float(h_f16[i]);
    }
    DeviceBuffer d_f32(elems * sizeof(float));
    DeviceBuffer d_f16(elems * sizeof(__half));
    ASSERT_EQ(cudaMemcpy(d_f32.ptr, h_f32.data(), d_f32.bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_f16.ptr, h_f16.data(), d_f16.bytes, cudaMemcpyHostToDevice),
              cudaSuccess);

    const llmp::kernels::device::mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(s.k),
                                                          .rows = static_cast<std::uint64_t>(s.m)};
    DeviceBuffer d_out_f32(layout.bytes());
    DeviceBuffer d_out_f16(layout.bytes());
    // Poison output buffers to ensure padded tail scales are explicitly zeroed.
    ASSERT_EQ(cudaMemset(d_out_f32.ptr, 0xAA, d_out_f32.bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_out_f16.ptr, 0xAA, d_out_f16.bytes), cudaSuccess);

    ASSERT_TRUE(
        exl3::LaunchQuantizeInputMxfp8(nullptr, d_f32.addr(), d_out_f32.addr(), s.m, s.k, true));
    ASSERT_TRUE(
        exl3::LaunchQuantizeInputMxfp8(nullptr, d_f16.addr(), d_out_f16.addr(), s.m, s.k, false));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::uint8_t> h_out_f32(layout.bytes());
    std::vector<std::uint8_t> h_out_f16(layout.bytes());
    ASSERT_EQ(cudaMemcpy(h_out_f32.data(), d_out_f32.ptr, layout.bytes(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_out_f16.data(), d_out_f16.ptr, layout.bytes(), cudaMemcpyDeviceToHost),
              cudaSuccess);

    // Since h_f32 holds exact values of h_f16, F32 and F16 quantization outputs must be bit-exact.
    EXPECT_EQ(h_out_f32, h_out_f16) << "F32 vs F16 mismatch for m=" << s.m << " k=" << s.k;

    const int blocks = s.k / 32;
    const auto padded = static_cast<int>(llmp::kernels::device::mxfp8::PaddedRows(layout.rows));
    const std::uint8_t* codes = h_out_f32.data() + layout.codes();
    const std::uint8_t* scales = h_out_f32.data() + layout.scales();
    for (int r = 0; r < padded; ++r) {
      for (int b = 0; b < blocks; ++b) {
        const auto at = llmp::kernels::device::mxfp8::SfOffset(static_cast<std::uint64_t>(r),
                                                               static_cast<std::uint64_t>(b),
                                                               static_cast<std::uint64_t>(blocks));
        if (r >= s.m) {
          ASSERT_EQ(scales[at], 0U) << "non-zero padded scale at r=" << r << " b=" << b;
          continue;
        }
        const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(s.k);
        const std::size_t blk_off = row_off + (static_cast<std::size_t>(b) * 32U);
        float amax = 0.0f;
        for (std::size_t j = 0; j < 32U; ++j) {
          amax = std::max(amax, std::fabs(h_f32[blk_off + j]));
        }
        const std::uint8_t expected_e = ref_scale_code(amax);
        ASSERT_EQ(scales[at], expected_e) << "scale mismatch at r=" << r << " b=" << b;
        const float scale = std::ldexp(1.0f, static_cast<int>(expected_e) - 127);
        for (std::size_t j = 0; j < 32U; ++j) {
          const float orig = h_f32[blk_off + j];
          const float deq = decode_e4m3(codes[blk_off + j]) * scale;
          // E4M3 has 3 mantissa bits (step <= 1/8 = 12.5% of magnitude, max rounding error <= 6.25%
          // + subnormal).
          const float tol = std::max(0.07f * std::fabs(orig), 0.02f * scale);
          ASSERT_LE(std::fabs(orig - deq), tol)
              << "code mismatch at r=" << r << " b=" << b << " j=" << j;
        }
      }
    }
  }

  // Standalone 8192 x 4096 benchmark (F32 and F16, cold + warm).
  constexpr int kBenchM = 8192;
  constexpr int kBenchK = 4096;
  const std::size_t bench_elems =
      static_cast<std::size_t>(kBenchM) * static_cast<std::size_t>(kBenchK);
  DeviceBuffer d_x_f32(bench_elems * sizeof(float));
  DeviceBuffer d_x_f16(bench_elems * sizeof(__half));
  const llmp::kernels::device::mxfp8::RowsLayout bench_layout{
      .k = static_cast<std::uint64_t>(kBenchK), .rows = static_cast<std::uint64_t>(kBenchM)};
  DeviceBuffer d_out(bench_layout.bytes());
  ASSERT_EQ(cudaMemset(d_x_f32.ptr, 0x3F, d_x_f32.bytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_x_f16.ptr, 0x3C, d_x_f16.bytes), cudaSuccess);

  cudaEvent_t ev0 = nullptr;
  cudaEvent_t ev1 = nullptr;
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);

  const auto bench_dtype = [&](bool is_f32) {
    const std::uint64_t x_addr = is_f32 ? d_x_f32.addr() : d_x_f16.addr();
    const double total_bytes = static_cast<double>(bench_elems) * (is_f32 ? 4.0 : 2.0) +
                               static_cast<double>(bench_layout.bytes());

    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(ev0, nullptr), cudaSuccess);
    ASSERT_TRUE(
        exl3::LaunchQuantizeInputMxfp8(nullptr, x_addr, d_out.addr(), kBenchM, kBenchK, is_f32));
    ASSERT_EQ(cudaEventRecord(ev1, nullptr), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
    float cold_ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&cold_ms, ev0, ev1), cudaSuccess);

    for (int i = 0; i < 5; ++i) {
      ASSERT_TRUE(
          exl3::LaunchQuantizeInputMxfp8(nullptr, x_addr, d_out.addr(), kBenchM, kBenchK, is_f32));
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    constexpr int kIters = 50;
    ASSERT_EQ(cudaEventRecord(ev0, nullptr), cudaSuccess);
    for (int i = 0; i < kIters; ++i) {
      ASSERT_TRUE(
          exl3::LaunchQuantizeInputMxfp8(nullptr, x_addr, d_out.addr(), kBenchM, kBenchK, is_f32));
    }
    ASSERT_EQ(cudaEventRecord(ev1, nullptr), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
    float warm_ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&warm_ms, ev0, ev1), cudaSuccess);
    warm_ms /= static_cast<float>(kIters);

    const double warm_us = static_cast<double>(warm_ms) * 1000.0;
    const double cold_us = static_cast<double>(cold_ms) * 1000.0;
    const double gb_s = (total_bytes / 1e9) / (static_cast<double>(warm_ms) / 1e3);
    std::println("QuantizeInputMxfp8 {}x{} {}: cold={:.1f} us warm={:.1f} us bw={:.1f} GB/s",
                 kBenchM, kBenchK, is_f32 ? "F32" : "F16", cold_us, warm_us, gb_s);
  };

  bench_dtype(true);
  bench_dtype(false);

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
}

TEST(Exl3Mxfp8GpuTest, GluToMxfp8BitExactParityAndSpeed) {
  int sms = 0;
  const std::uint32_t features = QueryDeviceFeatures(0, sms);
  if (!exl3::DenseMxfp8Supported(features)) {
    GTEST_SKIP() << "device lacks HW FP8 + block-scaled MMA or MXFP8 kernels";
  }

  // Exact host GLU formulas matching ApplyGlu in mxfp8_recon.cu.
  const auto host_glu = [](float gate, float up, exl3::Mxfp8GluKind kind, float limit,
                           float alpha) -> float {
    if (kind == exl3::Mxfp8GluKind::kSwiGluClamp) {
      gate = std::fmin(gate, limit);
      up = std::fmax(std::fmin(up, limit), -limit);
      return (gate / (1.0f + std::exp(-gate))) * up;
    }
    if (kind == exl3::Mxfp8GluKind::kSwiGluOai) {
      gate = std::fmin(gate, limit);
      up = std::fmax(std::fmin(up, limit), -limit);
      return (gate / (1.0f + std::exp(-gate * alpha))) * (1.0f + up);
    }
    return (gate / (1.0f + std::exp(-gate))) * up;
  };

  struct Case {
    int m;
    int k;
    bool is_f32;
    exl3::Mxfp8GluKind kind;
    float limit;
    float alpha;
  };
  const std::vector<Case> cases{
      {130, 2048, true, exl3::Mxfp8GluKind::kSwiGluClamp, 7.0f, 0.0f},
      {130, 2048, false, exl3::Mxfp8GluKind::kSwiGluClamp, 7.0f, 0.0f},
      {512, 2048, true, exl3::Mxfp8GluKind::kSwiGlu, 0.0f, 0.0f},
      {256, 2048, true, exl3::Mxfp8GluKind::kSwiGluOai, 7.0f, 1.702f},
  };

  for (const auto& c : cases) {
    const std::size_t elems = static_cast<std::size_t>(c.m) * static_cast<std::size_t>(c.k);
    std::mt19937 rng(777U + static_cast<std::uint32_t>(c.m) + static_cast<std::uint32_t>(c.kind));
    std::normal_distribution<float> dist(0.0f, 2.5f);
    std::vector<float> h_gate_f32(elems);
    std::vector<float> h_up_f32(elems);
    std::vector<__half> h_gate_f16(elems);
    std::vector<__half> h_up_f16(elems);
    std::vector<float> h_glu_ref(elems);
    for (std::size_t i = 0; i < elems; ++i) {
      const float g = dist(rng);
      const float u = dist(rng);
      if (c.is_f32) {
        h_gate_f32[i] = g;
        h_up_f32[i] = u;
        h_glu_ref[i] = host_glu(g, u, c.kind, c.limit, c.alpha);
      } else {
        h_gate_f16[i] = __float2half(g);
        h_up_f16[i] = __float2half(u);
        h_glu_ref[i] = host_glu(__half2float(h_gate_f16[i]), __half2float(h_up_f16[i]), c.kind,
                                c.limit, c.alpha);
      }
    }

    DeviceBuffer d_gate(elems * (c.is_f32 ? sizeof(float) : sizeof(__half)));
    DeviceBuffer d_up(elems * (c.is_f32 ? sizeof(float) : sizeof(__half)));
    DeviceBuffer d_glu_ref(elems * sizeof(float));
    if (c.is_f32) {
      ASSERT_EQ(cudaMemcpy(d_gate.ptr, h_gate_f32.data(), d_gate.bytes, cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_up.ptr, h_up_f32.data(), d_up.bytes, cudaMemcpyHostToDevice),
                cudaSuccess);
    } else {
      ASSERT_EQ(cudaMemcpy(d_gate.ptr, h_gate_f16.data(), d_gate.bytes, cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_up.ptr, h_up_f16.data(), d_up.bytes, cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    ASSERT_EQ(cudaMemcpy(d_glu_ref.ptr, h_glu_ref.data(), d_glu_ref.bytes, cudaMemcpyHostToDevice),
              cudaSuccess);

    const llmp::kernels::device::mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(c.k),
                                                          .rows = static_cast<std::uint64_t>(c.m)};
    DeviceBuffer d_ref_mxfp8(layout.bytes());
    DeviceBuffer d_fused_mxfp8(layout.bytes());
    ASSERT_EQ(cudaMemset(d_ref_mxfp8.ptr, 0xAA, d_ref_mxfp8.bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_fused_mxfp8.ptr, 0x55, d_fused_mxfp8.bytes), cudaSuccess);

    ASSERT_TRUE(exl3::LaunchQuantizeInputMxfp8(nullptr, d_glu_ref.addr(), d_ref_mxfp8.addr(), c.m,
                                               c.k,
                                               /*x_is_f32=*/true));
    ASSERT_TRUE(exl3::LaunchGluToMxfp8(nullptr, d_gate.addr(), d_up.addr(), d_fused_mxfp8.addr(),
                                       c.m, c.k, c.is_f32, c.kind, c.limit, c.alpha));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::uint8_t> h_ref(layout.bytes());
    std::vector<std::uint8_t> h_fused(layout.bytes());
    ASSERT_EQ(cudaMemcpy(h_ref.data(), d_ref_mxfp8.ptr, layout.bytes(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_fused.data(), d_fused_mxfp8.ptr, layout.bytes(), cudaMemcpyDeviceToHost),
              cudaSuccess);

    // Scales (including padded rows) must match bit-for-bit; fast-math expf vs host
    // std::exp can differ by at most 1 ULP on rare tie-break E4M3 codes (< 0.01%).
    const std::size_t scale_bytes = layout.bytes() - layout.scales();
    int scale_diffs = 0;
    for (std::size_t i = 0; i < scale_bytes; ++i) {
      if (h_ref[layout.scales() + i] != h_fused[layout.scales() + i]) {
        ++scale_diffs;
      }
    }
    EXPECT_EQ(scale_diffs, 0) << "scale mismatch for m=" << c.m << " f32=" << c.is_f32;

    int code_diffs = 0;
    for (std::size_t i = 0; i < elems; ++i) {
      if (h_ref[i] != h_fused[i]) {
        ++code_diffs;
      }
    }
    EXPECT_LE(code_diffs, static_cast<int>(elems / 10000U))
        << "code diffs=" << code_diffs << " / " << elems;
  }

  // End-to-end 8192 x 2048 -> 4096 (GLM-5.3 shared expert down projection)
  // fused GluToMxfp8 + DenseMxfp8(x_already_quantized=true) vs unfused
  // QuantizeInputMxfp8 + DenseMxfp8.
  constexpr int kBenchM = 8192;
  constexpr int kBenchK = 2048;
  constexpr int kBenchN = 4096;
  SyntheticExl3 w = MakeWeights(kBenchK, kBenchN, 4, llmp::format::Codebook::kMul1, 2026U);
  const std::size_t in_elems =
      static_cast<std::size_t>(kBenchM) * static_cast<std::size_t>(kBenchK);
  DeviceBuffer d_gate_f32(in_elems * sizeof(float));
  DeviceBuffer d_up_f32(in_elems * sizeof(float));
  DeviceBuffer d_glu_f32(in_elems * sizeof(float));
  ASSERT_EQ(cudaMemset(d_gate_f32.ptr, 0x3F, d_gate_f32.bytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_up_f32.ptr, 0x3F, d_up_f32.bytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_glu_f32.ptr, 0x3F, d_glu_f32.bytes), cudaSuccess);

  const std::uint64_t x_mxfp8_bytes = exl3::DenseMxfp8InputScratchBytes(kBenchM, kBenchK);
  const std::uint64_t w_mxfp8_bytes = exl3::DenseMxfp8WeightScratchBytes(
      std::min(kBenchN, exl3::kReconstructSliceColumns), kBenchK);
  const std::uint64_t ws_mxfp8_bytes =
      exl3::DenseMxfp8WorkspaceBytes(kBenchM, kBenchN, kBenchK, exl3::Output::kF32, sms, 0);
  DeviceBuffer d_x_mxfp8(x_mxfp8_bytes);
  DeviceBuffer d_w_mxfp8(w_mxfp8_bytes);
  DeviceBuffer d_ws_mxfp8(ws_mxfp8_bytes);
  DeviceBuffer d_y_unfused(static_cast<std::uint64_t>(kBenchM) * kBenchN * sizeof(float));
  DeviceBuffer d_y_fused(static_cast<std::uint64_t>(kBenchM) * kBenchN * sizeof(float));

  const exl3::DenseMxfp8Operands unfused_op{
      .weights = w.weights,
      .x = d_glu_f32.addr(),
      .x_mxfp8 = d_x_mxfp8.addr(),
      .w_mxfp8 = d_w_mxfp8.addr(),
      .y = d_y_unfused.addr(),
      .workspace = d_ws_mxfp8.addr(),
      .workspace_bytes = ws_mxfp8_bytes,
      .output = exl3::Output::kF32,
      .m = kBenchM,
      .x_is_f32 = true,
      .x_already_quantized = false,
  };
  const exl3::DenseMxfp8Operands fused_op{
      .weights = w.weights,
      .x = 0,
      .x_mxfp8 = d_x_mxfp8.addr(),
      .w_mxfp8 = d_w_mxfp8.addr(),
      .y = d_y_fused.addr(),
      .workspace = d_ws_mxfp8.addr(),
      .workspace_bytes = ws_mxfp8_bytes,
      .output = exl3::Output::kF32,
      .m = kBenchM,
      .x_is_f32 = true,
      .x_already_quantized = true,
  };

  cudaEvent_t ev0 = nullptr;
  cudaEvent_t ev1 = nullptr;
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);

  // Warmup
  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(exl3::LaunchGluToMxfp8(nullptr, d_gate_f32.addr(), d_up_f32.addr(),
                                       d_x_mxfp8.addr(), kBenchM, kBenchK, true,
                                       exl3::Mxfp8GluKind::kSwiGluClamp, 7.0f, 0.0f));
    ASSERT_TRUE(exl3::LaunchDenseMxfp8(nullptr, 0, sms, features, fused_op));
    ASSERT_TRUE(exl3::LaunchDenseMxfp8(nullptr, 0, sms, features, unfused_op));
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  constexpr int kIters = 20;
  // 1. Standalone GluToMxfp8 (8192 x 2048 F32)
  ASSERT_EQ(cudaEventRecord(ev0, nullptr), cudaSuccess);
  for (int i = 0; i < kIters; ++i) {
    ASSERT_TRUE(exl3::LaunchGluToMxfp8(nullptr, d_gate_f32.addr(), d_up_f32.addr(),
                                       d_x_mxfp8.addr(), kBenchM, kBenchK, true,
                                       exl3::Mxfp8GluKind::kSwiGluClamp, 7.0f, 0.0f));
  }
  ASSERT_EQ(cudaEventRecord(ev1, nullptr), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
  float glu_q_ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&glu_q_ms, ev0, ev1), cudaSuccess);
  glu_q_ms /= static_cast<float>(kIters);

  // 2. Standalone QuantizeInputMxfp8 (8192 x 2048 F32)
  ASSERT_EQ(cudaEventRecord(ev0, nullptr), cudaSuccess);
  for (int i = 0; i < kIters; ++i) {
    ASSERT_TRUE(exl3::LaunchQuantizeInputMxfp8(nullptr, d_glu_f32.addr(), d_x_mxfp8.addr(), kBenchM,
                                               kBenchK, true));
  }
  ASSERT_EQ(cudaEventRecord(ev1, nullptr), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
  float q_only_ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&q_only_ms, ev0, ev1), cudaSuccess);
  q_only_ms /= static_cast<float>(kIters);

  // 3. Fused GluToMxfp8 + DenseMxfp8(x_already_quantized=true) (8192 x 2048 -> 4096)
  ASSERT_EQ(cudaEventRecord(ev0, nullptr), cudaSuccess);
  for (int i = 0; i < kIters; ++i) {
    ASSERT_TRUE(exl3::LaunchGluToMxfp8(nullptr, d_gate_f32.addr(), d_up_f32.addr(),
                                       d_x_mxfp8.addr(), kBenchM, kBenchK, true,
                                       exl3::Mxfp8GluKind::kSwiGluClamp, 7.0f, 0.0f));
    ASSERT_TRUE(exl3::LaunchDenseMxfp8(nullptr, 0, sms, features, fused_op));
  }
  ASSERT_EQ(cudaEventRecord(ev1, nullptr), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
  float fused_ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&fused_ms, ev0, ev1), cudaSuccess);
  fused_ms /= static_cast<float>(kIters);

  // 4. Unfused DenseMxfp8(x_already_quantized=false) (8192 x 2048 -> 4096, excluding SwiGluClamp)
  ASSERT_EQ(cudaEventRecord(ev0, nullptr), cudaSuccess);
  for (int i = 0; i < kIters; ++i) {
    ASSERT_TRUE(exl3::LaunchDenseMxfp8(nullptr, 0, sms, features, unfused_op));
  }
  ASSERT_EQ(cudaEventRecord(ev1, nullptr), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
  float unfused_gemm_ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&unfused_gemm_ms, ev0, ev1), cudaSuccess);
  unfused_gemm_ms /= static_cast<float>(kIters);

  std::println(
      "Bench SwiGluClampToMxfp8 8192x2048->4096 F32: GluToMxfp8={:.3f} ms, "
      "QuantizeOnly={:.3f} ms, Fused(GluToMxfp8+GEMM)={:.3f} ms, Unfused(Quantize+GEMM)={:.3f} ms "
      "(45x GluToMxfp8={:.1f} ms vs 45x SwiGluClamp+Quantize)",
      glu_q_ms, q_only_ms, fused_ms, unfused_gemm_ms, glu_q_ms * 45.0f);

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
}

}  // namespace
