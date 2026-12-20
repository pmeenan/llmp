// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// XM4's fused forms of the block-FP8 prefill GEMM (kernels/decode/fp8_gemm.h,
// fp8_glu.cu, products.h RunFp8Gemm), on a GB10 (label `gpu`) and on a
// discrete GPU (`gpu-discrete`, where only the declarations are checked):
// - fp8::GluQuantize writes exactly the codes and scales of GGML's own CUDA
//   GLU (unary.cu's swiglu, geglu, geglu_erf, swiglu_clamp and swiglu_oai,
//   run here as the lowering runs them) into F32 and then fp8::Quantize,
//   byte for byte, at rows 1 to 300 and K 128 to 17,408, with exact zeros,
//   large magnitudes, values past the clamp limit and F32 subnormals;
// - RunFp8Gemm with `up` writes the bits of RunFp8Gemm over GGML's GLU
//   output, and with `c` the bits of the product plus c added in F32 (the
//   graph's separate add: one rounding);
// - the epilogue's residual at 1,024 rows and up (the planner's band) is the
//   product then the add, bit for byte;
// - it refuses, writing nothing, a misaligned residual, a residual or up
//   overlapping the output, a swapped or unknown GLU;
// - the fused declarations (llmp.decode.fp8_glu_gemm and fp8_gemm_add)
//   admit sm_121 only, as fp8_gemm does.
// - XM1: RunFp8Prepare writes exactly the codes and scales RunFp8Gemm
//   quantizes into its own scratch, and RunFp8Gemm over those prepared rows
//   writes each sibling product's own bits (with and without a residual,
//   packed and strided inputs, rows not a multiple of 128); prepared rows
//   that are misaligned, split, or given with a GLU are refused; the
//   declarations (prepare_fp8_rows, prepared_fp8_gemm) admit sm_121 only.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ggml.h"
#include "ir/op.h"
#include "kernels/decode/fp8_gemm.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/products.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

using llmp::test_support::Checked;

// Upstream's GLUs (unary.cu), as the lowering runs them.
struct ggml_backend_cuda_context;
void ggml_cuda_op_swiglu(ggml_backend_cuda_context& ctx, ggml_tensor* dst);
void ggml_cuda_op_geglu(ggml_backend_cuda_context& ctx, ggml_tensor* dst);
void ggml_cuda_op_geglu_erf(ggml_backend_cuda_context& ctx, ggml_tensor* dst);
void ggml_cuda_op_swiglu_clamp(ggml_backend_cuda_context& ctx, ggml_tensor* dst);
void ggml_cuda_op_swiglu_oai(ggml_backend_cuda_context& ctx, ggml_tensor* dst);

namespace {

using llmp::base::Bytes;
using llmp::format::Encoding;
using llmp::format::Layout;
using llmp::kernels::ggml::KernelFailure;
using llmp::kernels::ggml::LaunchContext;
using llmp::kernels::ggml::TensorArena;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
namespace decode = llmp::kernels::decode;
namespace fp8 = llmp::kernels::decode::fp8;
namespace ir = llmp::ir;
namespace format = llmp::format;

constexpr std::uint64_t kWorkspace = 64ULL << 20U;
constexpr float kLimit = 7.0F;
constexpr float kUpLimit = 11.0F;

int Arch() {
  int major = 0, minor = 0;
  EXPECT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  EXPECT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  return (10 * major) + minor;
}

void Launched(const std::expected<void, KernelFailure>& result, const std::string& what) {
  EXPECT_TRUE(result.has_value()) << what << ": " << (result ? "" : result.error().detail);
}

class Fp8GluTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (Arch() != 121) return;
    execution_ = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    const std::uint64_t workspace = Allocate(kWorkspace);
    auto launch = LaunchContext::Create(0, *execution_, stream_,
                                        {.base = workspace, .size = Bytes(kWorkspace)});
    ASSERT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    launch_ = std::move(*launch);
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
  }
  void TearDown() override {
    if (execution_) {
      Finish();
      launch_.reset();
      ASSERT_TRUE(execution_->DestroyStream(stream_).has_value());
    }
    for (void* pointer : device_) EXPECT_EQ(cudaFree(pointer), cudaSuccess);
  }
  void Finish() {
    const auto fence = Checked(execution_->Record(stream_));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    FenceState state = FenceState::kPending;
    while ((state = Checked(execution_->Query(fence))) == FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    ASSERT_EQ(state, FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }
  std::uint64_t Allocate(std::size_t bytes) {
    void* pointer = nullptr;
    EXPECT_EQ(cudaMalloc(&pointer, std::max<std::size_t>(bytes, 256)), cudaSuccess);
    device_.push_back(pointer);
    return reinterpret_cast<std::uintptr_t>(pointer);
  }
  template <typename T>
  T* Upload(const std::vector<T>& data) {
    auto* p = reinterpret_cast<T*>(Allocate(data.size() * sizeof(T)));
    EXPECT_EQ(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    return p;
  }
  template <typename T>
  std::vector<T> Get(const void* p, std::size_t count) {
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<T> out(count);
    EXPECT_EQ(cudaMemcpy(out.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    return out;
  }
  ggml_tensor* Bound(ggml_tensor* t, const void* address) {
    TensorArena::Bind(t, reinterpret_cast<std::uintptr_t>(address));
    return t;
  }

  // GGML's GLU of gate and up ([k, rows] F32, packed) into a new F32 tensor.
  float* GgmlGlu(ir::GluKind kind, const float* gate, const float* up, std::int64_t k,
                 std::int64_t rows) {
    ggml_context* c = arena_->context();
    ggml_tensor* g = Bound(ggml_new_tensor_2d(c, GGML_TYPE_F32, k, rows), gate);
    ggml_tensor* u = Bound(ggml_new_tensor_2d(c, GGML_TYPE_F32, k, rows), up);
    ggml_tensor* node = nullptr;
    void (*op)(ggml_backend_cuda_context&, ggml_tensor*) = nullptr;
    switch (kind) {
      case ir::GluKind::kSwiGlu:
        node = ggml_swiglu_split(c, g, u), op = &ggml_cuda_op_swiglu;
        break;
      case ir::GluKind::kGeGluTanh:
        node = ggml_geglu_split(c, g, u), op = &ggml_cuda_op_geglu;
        break;
      case ir::GluKind::kGeGluErf:
        node = ggml_glu_split(c, g, u, GGML_GLU_OP_GEGLU_ERF), op = &ggml_cuda_op_geglu_erf;
        break;
      case ir::GluKind::kSwiGluClamp:
        node = ggml_swiglu_clamp(c, g, u, kLimit), op = &ggml_cuda_op_swiglu_clamp;
        break;
      case ir::GluKind::kSwiGluOai:
        node = ggml_swiglu_oai(c, g, u, ir::kSwiGluOaiAlpha, kLimit), op = &ggml_cuda_op_swiglu_oai;
        break;
      case ir::GluKind::kSwiGluSoftcap: {
        node = llmp::kernels::ggml::SwiGluSoftcap(c, g, u, kLimit, kUpLimit);
        auto* out = reinterpret_cast<float*>(Allocate(static_cast<std::size_t>(k * rows) * 4));
        Bound(node, out);
        Launched(llmp::kernels::ggml::RunSwiGluSoftcap(*launch_, node), "SwiGluSoftcap");
        Finish();
        return out;
      }
      case ir::GluKind::kSigmoidMul:
        ADD_FAILURE() << "sigmoid_mul is tested via Mul(up, Sigmoid(gate))";
        return nullptr;
      case ir::GluKind::kRelu2:
        ADD_FAILURE() << "relu2 is not tested on FP8 GLU";
        return nullptr;
    }
    auto* out = reinterpret_cast<float*>(Allocate(static_cast<std::size_t>(k * rows) * 4));
    Bound(node, out);
    Launched(launch_->Run(Bytes(0),
                          [node, op](ggml_backend_cuda_context& context) { op(context, node); }),
             "GGML's GLU");
    Finish();
    return out;
  }

  // Values a GLU's inputs take: normal draws, and every 61st value one of
  // the edges (zero, signed zero, a subnormal, past the clamp, large).
  static std::vector<float> Values(std::size_t n, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.0F, 3.0F);
    constexpr std::array<float, 8> kEdges = {0.0F, -0.0F,  1e-40F, -3e-39F,
                                             9.5F, -12.0F, 80.0F,  -1e4F};
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i)
      v[i] = i % 61 == 7 ? kEdges.at((i / 61) % kEdges.size()) : normal(rng);
    return v;
  }

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_{};
  std::vector<void*> device_;
  std::unique_ptr<LaunchContext> launch_;
  std::unique_ptr<TensorArena> arena_;
};

constexpr std::array kKinds = {ir::GluKind::kSwiGlu,    ir::GluKind::kGeGluErf,
                               ir::GluKind::kGeGluTanh, ir::GluKind::kSwiGluClamp,
                               ir::GluKind::kSwiGluOai, ir::GluKind::kSwiGluSoftcap};

TEST_F(Fp8GluTest, DeclaredForSm121Only) {
  const auto all = decode::Implementations();
  for (const std::string_view name :
       {"llmp.decode.fp8_glu_gemm.fp8_scaled.split", "llmp.decode.fp8_gemm_add.fp8_scaled.split"}) {
    SCOPED_TRACE(name);
    const auto at = std::ranges::find(all, name, &llmp::execution::Implementation::name);
    ASSERT_EQ(at != all.end(), fp8::Available());
    if (at == all.end()) continue;
    const auto& c = *at->capability;
    EXPECT_EQ(c.device.min_arch, 0U);
    EXPECT_EQ(c.device.max_arch, 0xFFFFFFFFU);
    EXPECT_EQ(c.device.needs, llmp::execution::kHwFp8 | llmp::execution::kTma);
    EXPECT_EQ(c.shape.min_rows, name.find("add") != std::string_view::npos
                                    ? decode::kFp8AddMinRows
                                    : decode::kFp8FusedMinRows);
    EXPECT_FALSE(c.row_invariant);
    EXPECT_EQ(c.op, name.find("glu") != std::string_view::npos
                        ? ir::Fused(ir::FusedKind::kGluMatMul)
                        : ir::Fused(ir::FusedKind::kMatMulAdd));
    const auto arch = static_cast<std::uint32_t>(Arch());
    const std::uint32_t features = llmp::execution::FeaturesForArch(arch);
    EXPECT_EQ((features & c.device.needs) == c.device.needs, arch >= 90U) << "admits sm_" << arch;
  }
}

TEST_F(Fp8GluTest, GluQuantizeIsGgmlGluThenQuantize) {
  if (Arch() != 121) GTEST_SKIP() << "fp8_glu.cu is sm_121a's";
  std::mt19937 rng(41);
  struct Shape {
    std::uint32_t k, rows;
  };
  for (const Shape s : {Shape{128, 1}, Shape{1024, 37}, Shape{17408, 64}, Shape{384, 300}}) {
    const std::size_t n = static_cast<std::size_t>(s.k) * s.rows;
    const float* gate = Upload(Values(n, rng));
    const float* up = Upload(Values(n, rng));
    for (const auto kind : kKinds) {
      SCOPED_TRACE(std::format("glu {} k {} rows {}", static_cast<int>(kind), s.k, s.rows));
      const float* glu = GgmlGlu(kind, gate, up, s.k, s.rows);
      const std::size_t scales = static_cast<std::size_t>(s.k / 128) * s.rows;
      auto* codes0 = reinterpret_cast<std::uint8_t*>(Allocate(n));
      auto* codes1 = reinterpret_cast<std::uint8_t*>(Allocate(n));
      auto* scales0 = reinterpret_cast<float*>(Allocate(scales * 4));
      auto* scales1 = reinterpret_cast<float*>(Allocate(scales * 4));
      ASSERT_EQ(fp8::Quantize(glu, s.rows, s.k, s.k, codes0, scales0, nullptr), 0);
      const float glu_second = kind == ir::GluKind::kSwiGluSoftcap ? kUpLimit : ir::kSwiGluOaiAlpha;
      ASSERT_EQ(fp8::GluQuantize(static_cast<fp8::GluForm>(kind), kLimit, glu_second, gate, s.k, up,
                                 s.k, s.rows, s.k, codes1, scales1, nullptr),
                0);
      const auto c0 = Get<std::uint8_t>(codes0, n), c1 = Get<std::uint8_t>(codes1, n);
      if (kind == ir::GluKind::kSwiGluSoftcap) {
        // llmp_ops.cu's SwiGluSoftcapKernel compiles without -use_fast_math,
        // while fp8_glu.cu uses -use_fast_math (~1e-5 tanhf/expf difference).
        const auto s0 = Get<float>(scales0, scales), s1 = Get<float>(scales1, scales);
        double max_rel = 0.0;
        for (std::size_t i = 0; i < scales; ++i) {
          const double denom = std::max<double>(std::fabs(s0[i]), 1e-6);
          max_rel = std::max(max_rel, std::fabs(static_cast<double>(s0[i]) - s1[i]) / denom);
        }
        EXPECT_LT(max_rel, 1e-4) << "softcap scales diverge";
        std::size_t code_diffs = 0;
        for (std::size_t i = 0; i < n; ++i) {
          if (c0[i] != c1[i]) ++code_diffs;
        }
        EXPECT_LT(static_cast<double>(code_diffs) / static_cast<double>(n), 1e-3)
            << "softcap codes diverge on too many elements";
      } else {
        const auto s0 = Get<std::uint32_t>(scales0, scales),
                   s1 = Get<std::uint32_t>(scales1, scales);
        EXPECT_EQ(std::ranges::mismatch(c0, c1).in1 - c0.begin(), static_cast<std::ptrdiff_t>(n))
            << "the codes differ";
        EXPECT_EQ(s0, s1) << "the scales differ";
      }
    }
  }
}

// A declared-W8A8 128 x 128 block-FP8 weight of k x n with random codes
// (no NaN) and small positive scales.
struct DeviceWeight {
  format::TensorFormat format;
  std::vector<decode::DevicePart> parts;
};

TEST_F(Fp8GluTest, FusedGemmsAreTheSeparateOperations) {
  if (Arch() != 121 || !fp8::Available()) GTEST_SKIP() << "the FP8 GEMM is sm_121a's";
  std::mt19937 rng(43);
  struct Case {
    std::uint64_t k, n, rows;
  };
  for (const Case cs : {Case{1024, 768, 32}, Case{2048, 512, 300}, Case{17408, 1024, 513}}) {
    SCOPED_TRACE(std::format("k {} n {} rows {}", cs.k, cs.n, cs.rows));
    DeviceWeight w;
    w.format = format::TensorFormat{.encoding = Encoding::kFp8Scaled,
                                    .layout = Layout::kSplit,
                                    .stacked = 1,
                                    .shape = ir::ShapeOf({cs.k, cs.n})};
    w.format.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
    w.format.params.fp8_inputs = true;
    for (const auto& e : Checked(format::PartsOf(w.format)).parts()) {
      std::vector<std::uint8_t> bytes(e.bytes);
      if (e.role == format::PartRole::kBlockScales) {
        for (std::size_t j = 0; j + 3 < bytes.size(); j += 4) {
          const float v = 1e-3F * static_cast<float>(1 + (rng() % 64));
          std::memcpy(bytes.data() + j, &v, 4);
        }
      } else {
        for (auto& v : bytes) {
          v = static_cast<std::uint8_t>(rng());
          if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);
        }
      }
      w.parts.push_back({.role = e.role, .address = Upload(bytes), .bytes = e.bytes});
    }
    const std::size_t xn = cs.k * cs.rows, yn = cs.n * cs.rows;
    const float* gate = Upload(Values(xn, rng));
    const float* up = Upload(Values(xn, rng));
    const auto residual_host = Values(yn, rng);
    const float* residual = Upload(residual_host);
    const std::uint64_t need = decode::Fp8GemmScratch(cs.k, cs.n, cs.rows, true);
    void* scratch = reinterpret_cast<void*>(Allocate(need));
    const auto run = [&](const float* x, const float* u, const float* c, float* y) {
      decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                        .outputs = cs.n,
                        .x = x,
                        .rows = cs.rows,
                        .x_stride = cs.k,
                        .y = y,
                        .y_stride = cs.n,
                        .scratch = scratch,
                        .scratch_bytes = need};
      p.up = u;
      p.up_stride = cs.k;
      p.c = c;
      p.c_stride = cs.n;
      return decode::RunFp8Gemm(p, nullptr);
    };
    const auto poison = std::vector<float>(yn, std::numeric_limits<float>::quiet_NaN());
    // The residual: the product, then the add (F32, one rounding).
    {
      auto* y0 = Upload(poison);
      auto* y1 = Upload(poison);
      ASSERT_TRUE(run(gate, nullptr, nullptr, y0).has_value());
      ASSERT_TRUE(run(gate, nullptr, residual, y1).has_value());
      auto want = Get<float>(y0, yn);
      for (std::size_t i = 0; i < yn; ++i) want[i] += residual_host[i];
      const auto got = Get<float>(y1, yn);
      EXPECT_EQ(std::memcmp(want.data(), got.data(), yn * 4), 0) << "the epilogue's add differs";
    }
    // The GLU, with and without the residual, against GGML's GLU stored.
    for (const auto kind : kKinds) {
      SCOPED_TRACE(std::format("glu {}", static_cast<int>(kind)));
      const float* glu = GgmlGlu(kind, gate, up, static_cast<std::int64_t>(cs.k),
                                 static_cast<std::int64_t>(cs.rows));
      for (const bool with_c : {false, true}) {
        auto* y0 = Upload(poison);
        auto* y1 = Upload(poison);
        ASSERT_TRUE(run(glu, nullptr, with_c ? residual : nullptr, y0).has_value());
        const auto r = [&] {
          decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                            .outputs = cs.n,
                            .x = gate,
                            .rows = cs.rows,
                            .x_stride = cs.k,
                            .y = y1,
                            .y_stride = cs.n,
                            .scratch = scratch,
                            .scratch_bytes = need};
          p.up = up;
          p.up_stride = cs.k;
          p.glu = ir::GluParams{.kind = kind, .limit = kLimit, .up_limit = kUpLimit};
          p.c = with_c ? residual : nullptr;
          p.c_stride = cs.n;
          return decode::RunFp8Gemm(p, nullptr);
        }();
        ASSERT_TRUE(r.has_value()) << r.error();
        const auto want = Get<float>(y0, yn), got = Get<float>(y1, yn);
        if (kind == ir::GluKind::kSwiGluSoftcap) {
          double max_diff = 0.0;
          double max_abs = 0.0;
          double sum_sq_diff = 0.0;
          double sum_sq_want = 0.0;
          for (std::size_t i = 0; i < yn; ++i) {
            const double wv = static_cast<double>(want[i]);
            const double d = wv - static_cast<double>(got[i]);
            max_abs = std::max(max_abs, std::fabs(wv));
            max_diff = std::max(max_diff, std::fabs(d));
            sum_sq_diff += d * d;
            sum_sq_want += wv * wv;
          }
          EXPECT_LT(std::sqrt(sum_sq_diff / std::max(sum_sq_want, 1e-12)), 2e-3)
              << "the fused softcap GLU product RMS diverges"
              << (with_c ? " (with the residual)" : "");
          EXPECT_LT(max_diff / std::max(max_abs, 1e-6), 2e-2)
              << "the fused softcap GLU product diverges" << (with_c ? " (with the residual)" : "");
        } else {
          EXPECT_EQ(std::memcmp(want.data(), got.data(), yn * 4), 0)
              << "the fused GLU product differs" << (with_c ? " (with the residual)" : "");
        }
      }
    }
    // Refusals write nothing.
    auto* y = Upload(poison);
    const auto refused = [&](decode::Product p, const char* what) {
      EXPECT_FALSE(decode::RunFp8Gemm(p, nullptr).has_value()) << what;
    };
    decode::Product base{.weight = {.format = w.format, .parts = w.parts},
                         .outputs = cs.n,
                         .x = gate,
                         .rows = cs.rows,
                         .x_stride = cs.k,
                         .y = y,
                         .y_stride = cs.n,
                         .scratch = scratch,
                         .scratch_bytes = need};
    auto p = base;
    p.c = residual + 1;
    p.c_stride = cs.n;
    refused(p, "a misaligned residual");
    p = base;
    p.c = y;
    p.c_stride = cs.n;
    refused(p, "a residual that is the output");
    p = base;
    p.up = y;
    p.up_stride = cs.k;
    refused(p, "an up overlapping the output");
    p = base;
    p.up = up;
    p.up_stride = cs.k;
    p.glu.swapped = true;
    refused(p, "a swapped GLU");
    p.glu.swapped = false;
    p.glu.kind = static_cast<ir::GluKind>(9);
    refused(p, "an unknown GLU");
    for (const float v : Get<float>(y, yn)) ASSERT_TRUE(std::isnan(v)) << "a refusal wrote y";
  }
}

// The residual add in the epilogue (`fp8_gemm_add`, a stateless product_add:
// no state, the weight, x and the residual in, y out) at the band the planner
// gives it (kFp8FusedMinRows and up), against the same product written to
// memory and then added in F32 (one rounding): bit-equal, XM4's property.
TEST_F(Fp8GluTest, ProductAddInTheEpilogueIsTheProductThenTheAddAtTheFusedBand) {
  if (Arch() != 121 || !fp8::Available()) GTEST_SKIP() << "the FP8 GEMM is sm_121a's";
  std::mt19937 rng(47);
  struct Case {
    std::uint64_t k, n, rows;
  };
  for (const Case cs : {Case{1024, 768, decode::kFp8FusedMinRows}, Case{2048, 512, 1536},
                        Case{4096, 1024, 2051}, Case{5120, 256, 4096}}) {
    SCOPED_TRACE(std::format("k {} n {} rows {}", cs.k, cs.n, cs.rows));
    ASSERT_GE(cs.rows, decode::kFp8FusedMinRows);
    DeviceWeight w;
    w.format = format::TensorFormat{.encoding = Encoding::kFp8Scaled,
                                    .layout = Layout::kSplit,
                                    .stacked = 1,
                                    .shape = ir::ShapeOf({cs.k, cs.n})};
    w.format.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
    w.format.params.fp8_inputs = true;
    for (const auto& e : Checked(format::PartsOf(w.format)).parts()) {
      std::vector<std::uint8_t> bytes(e.bytes);
      if (e.role == format::PartRole::kBlockScales) {
        for (std::size_t j = 0; j + 3 < bytes.size(); j += 4) {
          const float v = 1e-3F * static_cast<float>(1 + (rng() % 64));
          std::memcpy(bytes.data() + j, &v, 4);
        }
      } else {
        for (auto& v : bytes) {
          v = static_cast<std::uint8_t>(rng());
          if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);
        }
      }
      w.parts.push_back({.role = e.role, .address = Upload(bytes), .bytes = e.bytes});
    }
    const std::size_t yn = cs.n * cs.rows;
    const float* x = Upload(Values(cs.k * cs.rows, rng));
    const auto residual_host = Values(yn, rng);
    const float* residual = Upload(residual_host);
    const std::uint64_t need = decode::Fp8GemmScratch(cs.k, cs.n, cs.rows, true);
    void* scratch = reinterpret_cast<void*>(Allocate(need));
    const auto poison = std::vector<float>(yn, std::numeric_limits<float>::quiet_NaN());
    auto* separate = Upload(poison);
    auto* fused = Upload(poison);
    for (const bool add : {false, true}) {
      decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                        .outputs = cs.n,
                        .x = x,
                        .rows = cs.rows,
                        .x_stride = cs.k,
                        .y = add ? fused : separate,
                        .y_stride = cs.n,
                        .scratch = scratch,
                        .scratch_bytes = need};
      p.c = add ? residual : nullptr;
      p.c_stride = cs.n;
      const auto r = decode::RunFp8Gemm(p, nullptr);
      ASSERT_TRUE(r.has_value()) << r.error();
    }
    auto want = Get<float>(separate, yn);
    for (std::size_t i = 0; i < yn; ++i) want[i] += residual_host[i];
    const auto got = Get<float>(fused, yn);
    EXPECT_EQ(std::memcmp(want.data(), got.data(), yn * 4), 0) << "the epilogue's add differs";
  }
}

// XM5: the GEMM's measured tile and swizzle (fp8_gemm.cu) only regroup and
// reorder the same per-block arithmetic: every forced tile and swizzle gives
// the measured choice's bits, plain and with the epilogue residual. The tile
// rule: 64 rows to 256, 128 past 384, and between them 64 only while the
// 128-row grid fills at most half the SMs.
TEST_F(Fp8GluTest, TilesAndSwizzlesGiveTheSameBits) {
  if (Arch() != 121 || !fp8::Available()) GTEST_SKIP() << "the FP8 GEMM is sm_121a's";
  int device = 0, sms = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), cudaSuccess);
  EXPECT_EQ(fp8::TileRows(256, 17408, 5120), 64);
  EXPECT_EQ(fp8::TileRows(385, 128, 5120), 128);
  EXPECT_EQ(fp8::TileRows(385, 1024, 5120), 128);
  EXPECT_EQ(fp8::TileRows(257, 1024, 5120), 8 * 3 * 2 <= sms ? 64 : 128);
  EXPECT_EQ(fp8::TileRows(384, 1024, 5120), 8 * 3 * 2 <= sms ? 64 : 128);
  EXPECT_EQ(fp8::TileRows(320, 1024, 5120), 8 * 3 * 2 <= sms ? 64 : 128);
  EXPECT_EQ(fp8::TileRows(320, 17408, 5120), 128);
  std::mt19937 rng(53);
  struct Case {
    std::uint64_t k, n, rows;
  };
  // Qwen3.8-27B's kv_proj in the narrow-fill band; gdn_z (N x K past the
  // L2) at eight 128-row tiles, the swizzle-2 band; a short-K one.
  for (const Case cs : {Case{5120, 1024, 352}, Case{5120, 6144, 1000}, Case{1536, 2048, 300}}) {
    SCOPED_TRACE(std::format("k {} n {} rows {}", cs.k, cs.n, cs.rows));
    DeviceWeight w;
    w.format = format::TensorFormat{.encoding = Encoding::kFp8Scaled,
                                    .layout = Layout::kSplit,
                                    .stacked = 1,
                                    .shape = ir::ShapeOf({cs.k, cs.n})};
    w.format.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
    w.format.params.fp8_inputs = true;
    for (const auto& e : Checked(format::PartsOf(w.format)).parts()) {
      std::vector<std::uint8_t> bytes(e.bytes);
      if (e.role == format::PartRole::kBlockScales) {
        for (std::size_t j = 0; j + 3 < bytes.size(); j += 4) {
          const float v = 1e-3F * static_cast<float>(1 + (rng() % 64));
          std::memcpy(bytes.data() + j, &v, 4);
        }
      } else {
        for (auto& v : bytes) {
          v = static_cast<std::uint8_t>(rng());
          if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);
        }
      }
      w.parts.push_back({.role = e.role, .address = Upload(bytes), .bytes = e.bytes});
    }
    const std::size_t yn = cs.n * cs.rows;
    const float* x = Upload(Values(cs.k * cs.rows, rng));
    const float* residual = Upload(Values(yn, rng));
    const auto poison = std::vector<float>(yn, std::numeric_limits<float>::quiet_NaN());
    for (const bool add : {false, true}) {
      const std::uint64_t need = decode::Fp8GemmScratch(cs.k, cs.n, cs.rows, add);
      void* scratch = reinterpret_cast<void*>(Allocate(need));
      const auto run = [&](std::uint32_t tile, std::uint32_t swizzle) {
        float* y = Upload(poison);
        decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                          .outputs = cs.n,
                          .x = x,
                          .rows = cs.rows,
                          .x_stride = cs.k,
                          .y = y,
                          .y_stride = cs.n,
                          .scratch = scratch,
                          .scratch_bytes = need};
        p.c = add ? residual : nullptr;
        p.c_stride = cs.n;
        p.gemm_tile = tile;
        p.gemm_swizzle = swizzle;
        const auto r = decode::RunFp8Gemm(p, nullptr);
        EXPECT_TRUE(r.has_value()) << r.error();
        return Get<float>(y, yn);
      };
      const auto want = run(0, 0);
      for (const auto& [tile, swizzle] : std::vector<std::pair<std::uint32_t, std::uint32_t>>{
               {64, 0}, {128, 0}, {0, 1}, {0, 2}, {0, 4}, {0, 8}, {64, 8}, {128, 2}}) {
        SCOPED_TRACE(std::format("add {} tile {} swizzle {}", add, tile, swizzle));
        const auto got = run(tile, swizzle);
        EXPECT_EQ(std::memcmp(want.data(), got.data(), yn * 4), 0);
      }
    }
  }
}

// XM1: sibling products of one input share one quantization, bit for bit
// each product's own.
TEST_F(Fp8GluTest, PreparedRowsAreEachProductsOwnQuantization) {
  const auto all = decode::Implementations();
  for (const std::string_view name : {"llmp.decode.prepare_fp8_rows.fp8_scaled.split",
                                      "llmp.decode.prepared_fp8_gemm.fp8_scaled.split"}) {
    SCOPED_TRACE(name);
    const auto at = std::ranges::find(all, name, &llmp::execution::Implementation::name);
    ASSERT_EQ(at != all.end(), fp8::Available());
    if (at == all.end()) continue;
    const auto& c = *at->capability;
    EXPECT_EQ(c.device.min_arch, 0U);
    EXPECT_EQ(c.device.max_arch, 0xFFFFFFFFU);
    EXPECT_EQ(c.device.needs, llmp::execution::kHwFp8 | llmp::execution::kTma);
    EXPECT_EQ(c.shape.min_rows, decode::kFp8GemmMinRows);
    EXPECT_EQ(c.shape.max_rows, decode::kMaxMatrixRows);
    EXPECT_FALSE(c.row_invariant);
    EXPECT_EQ(c.op, name.find("prepare_") != std::string_view::npos
                        ? ir::Fused(ir::FusedKind::kPrepareFp8Rows)
                        : ir::Fused(ir::FusedKind::kPreparedFp8Product));
  }
  if (Arch() != 121 || !fp8::Available()) GTEST_SKIP() << "the FP8 GEMM is sm_121a's";
  std::mt19937 rng(47);
  struct Case {
    std::uint64_t k, rows, x_stride;
    std::vector<std::uint64_t> n;
  };
  for (const Case& cs :
       {Case{256, 32, 256, {384, 128, 256}}, Case{1024, 300, 1024 + 64, {512, 256}},
        Case{5120, 513, 5120, {1024, 128, 128}}, Case{5120, 129, 5120 + 128, {6144, 1024}}}) {
    SCOPED_TRACE(std::format("k {} rows {} x_stride {}", cs.k, cs.rows, cs.x_stride));
    const std::size_t xn = cs.x_stride * (cs.rows - 1) + cs.k;
    const float* x = Upload(Values(xn, rng));
    const std::uint64_t bytes = ir::Fp8PreparedBytes(cs.k, cs.rows);
    ASSERT_NE(bytes, 0U);
    auto* payload = reinterpret_cast<std::byte*>(Allocate(bytes));
    ASSERT_EQ(cudaMemset(payload, 0xA5, bytes), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    ASSERT_TRUE(decode::RunFp8Prepare(x, cs.rows, cs.x_stride, cs.k, payload, bytes, nullptr));
    const auto prepared_bytes = Get<std::uint8_t>(payload, bytes);
    const auto* scales =
        reinterpret_cast<const float*>(payload + ir::Fp8PreparedScalesOffset(cs.k, cs.rows));
    for (const std::uint64_t n : cs.n) {
      SCOPED_TRACE(std::format("n {}", n));
      DeviceWeight w;
      w.format = format::TensorFormat{.encoding = Encoding::kFp8Scaled,
                                      .layout = Layout::kSplit,
                                      .stacked = 1,
                                      .shape = ir::ShapeOf({cs.k, n})};
      w.format.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
      w.format.params.fp8_inputs = true;
      for (const auto& e : Checked(format::PartsOf(w.format)).parts()) {
        std::vector<std::uint8_t> b(e.bytes);
        if (e.role == format::PartRole::kBlockScales) {
          for (std::size_t j = 0; j + 3 < b.size(); j += 4) {
            const float v = 1e-3F * static_cast<float>(1 + (rng() % 64));
            std::memcpy(b.data() + j, &v, 4);
          }
        } else {
          for (auto& v : b) {
            v = static_cast<std::uint8_t>(rng());
            if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);
          }
        }
        w.parts.push_back({.role = e.role, .address = Upload(b), .bytes = e.bytes});
      }
      const std::size_t yn = n * cs.rows;
      const auto residual_host = Values(yn, rng);
      const float* residual = Upload(residual_host);
      const auto poison = std::vector<float>(yn, std::numeric_limits<float>::quiet_NaN());
      for (const bool with_c : {false, true}) {
        SCOPED_TRACE(with_c ? "with a residual" : "plain");
        const std::uint64_t need = decode::Fp8GemmScratch(cs.k, n, cs.rows, with_c);
        const std::uint64_t need_prepared =
            decode::Fp8GemmScratch(cs.k, n, cs.rows, with_c, /*prepared=*/true);
        EXPECT_LT(need_prepared, need);
        auto* scratch = reinterpret_cast<std::byte*>(Allocate(need));
        void* workspace =
            need_prepared ? reinterpret_cast<void*>(Allocate(need_prepared)) : nullptr;
        decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                          .outputs = n,
                          .x = x,
                          .rows = cs.rows,
                          .x_stride = cs.x_stride,
                          .y = Upload(poison),
                          .y_stride = n,
                          .scratch = scratch,
                          .scratch_bytes = need};
        p.c = with_c ? residual : nullptr;
        p.c_stride = n;
        ASSERT_TRUE(decode::RunFp8Gemm(p, nullptr).has_value());
        // The product's own quantization is the prepared payload, byte for byte.
        const auto own = Get<std::uint8_t>(scratch, bytes);
        EXPECT_EQ(std::memcmp(own.data(), prepared_bytes.data(), cs.rows * cs.k), 0)
            << "the prepared codes differ";
        const std::size_t at = ir::Fp8PreparedScalesOffset(cs.k, cs.rows);
        EXPECT_EQ(std::memcmp(own.data() + at, prepared_bytes.data() + at, bytes - at), 0)
            << "the prepared scales differ";
        auto q = p;
        q.y = Upload(poison);
        q.scratch = workspace;
        q.scratch_bytes = need_prepared;
        q.prepared_codes = payload;
        q.prepared_scales = scales;
        const auto r = decode::RunFp8Gemm(q, nullptr);
        ASSERT_TRUE(r.has_value()) << r.error();
        const auto want = Get<float>(p.y, yn), got = Get<float>(q.y, yn);
        EXPECT_EQ(std::memcmp(want.data(), got.data(), yn * 4), 0)
            << "the product over prepared rows differs";
        // Refusals write nothing.
        auto* y = Upload(poison);
        const auto refused = [&](decode::Product bad, const char* what) {
          bad.y = y;
          EXPECT_FALSE(decode::RunFp8Gemm(bad, nullptr).has_value()) << what;
        };
        auto bad = q;
        bad.prepared_scales = nullptr;
        refused(bad, "codes without scales");
        bad = q;
        bad.prepared_scales = scales + 4;
        refused(bad, "scales apart from the codes");
        bad = q;
        bad.prepared_codes = payload + 4;
        refused(bad, "misaligned codes");
        bad = q;
        bad.up = x;
        bad.up_stride = cs.x_stride;
        refused(bad, "a GLU over prepared rows");
        bad = q;
        bad.prepared_codes = y;
        bad.prepared_scales = reinterpret_cast<const float*>(
            reinterpret_cast<const std::byte*>(y) + ir::Fp8PreparedScalesOffset(cs.k, cs.rows));
        refused(bad, "prepared rows overlapping the output");
        for (const float v : Get<float>(y, yn)) ASSERT_TRUE(std::isnan(v)) << "a refusal wrote y";
      }
    }
    // The prepare refuses a short or misaligned payload and K off the group.
    EXPECT_FALSE(decode::RunFp8Prepare(x, cs.rows, cs.x_stride, cs.k, payload, bytes - 1, nullptr));
    EXPECT_FALSE(
        decode::RunFp8Prepare(x, cs.rows, cs.x_stride, cs.k, payload + 4, bytes - 4, nullptr));
    EXPECT_FALSE(
        decode::RunFp8Prepare(x, cs.rows, cs.x_stride, cs.k - 64, payload, bytes, nullptr));
  }
}

TEST_F(Fp8GluTest, Bf16QuantizeAndGluQuantizeMatchF32OfBf16Values) {
  if (Arch() != 121 || !fp8::Available()) GTEST_SKIP() << "the FP8 GEMM is sm_121a's";
  const auto to_bf16 = [](float v) -> std::uint16_t {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t lsb = (bits >> 16U) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16U);
  };
  const auto from_bf16 = [](std::uint16_t b) -> float {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16U;
    float v = 0.0F;
    std::memcpy(&v, &bits, 4);
    return v;
  };
  std::mt19937 rng(73);
  constexpr std::uint32_t kRows = 64, kK = 256, kN = 128;
  const auto raw_g = Values(kRows * kK, rng);
  const auto raw_u = Values(kRows * kK, rng);
  std::vector<std::uint16_t> g_bf16(raw_g.size()), u_bf16(raw_u.size());
  std::vector<float> g_f32(raw_g.size()), u_f32(raw_u.size());
  for (std::size_t i = 0; i < raw_g.size(); ++i) {
    g_bf16[i] = to_bf16(raw_g[i]);
    u_bf16[i] = to_bf16(raw_u[i]);
    g_f32[i] = from_bf16(g_bf16[i]);
    u_f32[i] = from_bf16(u_bf16[i]);
  }
  const void* dg_bf16 = Upload(g_bf16);
  const void* du_bf16 = Upload(u_bf16);
  const float* dg_f32 = Upload(g_f32);
  const float* du_f32 = Upload(u_f32);

  // 1. Plain QuantizeBf16 matches Quantize on BF16-rounded F32 inputs bit for bit.
  const std::size_t code_bytes = static_cast<std::size_t>(kRows) * kK;
  const std::size_t scale_elems = static_cast<std::size_t>(kRows) * (kK / fp8::kGroup);
  auto* c_want = reinterpret_cast<std::uint8_t*>(Allocate(code_bytes));
  auto* s_want = reinterpret_cast<float*>(Allocate(scale_elems * 4));
  auto* c_got = reinterpret_cast<std::uint8_t*>(Allocate(code_bytes));
  auto* s_got = reinterpret_cast<float*>(Allocate(scale_elems * 4));
  ASSERT_EQ(fp8::Quantize(dg_f32, kRows, kK, kK, c_want, s_want, nullptr), 0);
  ASSERT_EQ(fp8::QuantizeBf16(dg_bf16, kRows, kK, kK, c_got, s_got, nullptr), 0);
  EXPECT_EQ(Get<std::uint8_t>(c_got, code_bytes), Get<std::uint8_t>(c_want, code_bytes));
  EXPECT_EQ(Get<float>(s_got, scale_elems), Get<float>(s_want, scale_elems));

  // 2. GluQuantizeBf16 matches GluQuantize for every supported GLU form.
  for (const fp8::GluForm form :
       {fp8::GluForm::kSwiGlu, fp8::GluForm::kGeGluErf, fp8::GluForm::kGeGluTanh,
        fp8::GluForm::kSwiGluClamp, fp8::GluForm::kSwiGluOai, fp8::GluForm::kSwiGluSoftcap,
        fp8::GluForm::kSigmoidMul}) {
    SCOPED_TRACE(static_cast<int>(form));
    const float second = form == fp8::GluForm::kSwiGluSoftcap ? kUpLimit : 1.702F;
    ASSERT_EQ(fp8::GluQuantize(form, 7.0F, second, dg_f32, kK, du_f32, kK, kRows, kK, c_want,
                               s_want, nullptr),
              0);
    ASSERT_EQ(fp8::GluQuantizeBf16(form, 7.0F, second, dg_bf16, kK, du_bf16, kK, kRows, kK, c_got,
                                   s_got, nullptr),
              0);
    EXPECT_EQ(Get<std::uint8_t>(c_got, code_bytes), Get<std::uint8_t>(c_want, code_bytes));
    EXPECT_EQ(Get<float>(s_got, scale_elems), Get<float>(s_want, scale_elems));
  }

  // 3. RunFp8Gemm with BF16 plain input and BF16 GLU input matches F32 bit for bit.
  DeviceWeight w;
  w.format = format::TensorFormat{.encoding = Encoding::kFp8Scaled,
                                  .layout = Layout::kSplit,
                                  .stacked = 1,
                                  .shape = ir::ShapeOf({kK, kN})};
  w.format.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
  w.format.params.fp8_inputs = true;
  for (const auto& e : Checked(format::PartsOf(w.format)).parts()) {
    std::vector<std::uint8_t> b(e.bytes);
    if (e.role == format::PartRole::kBlockScales) {
      for (std::size_t j = 0; j + 3 < b.size(); j += 4) {
        const float v = 1e-3F * static_cast<float>(1 + (rng() % 64));
        std::memcpy(b.data() + j, &v, 4);
      }
    } else {
      for (auto& v : b) {
        v = static_cast<std::uint8_t>(rng());
        if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);
      }
    }
    w.parts.push_back({.role = e.role, .address = Upload(b), .bytes = e.bytes});
  }
  const std::size_t yn = static_cast<std::size_t>(kRows) * kN;
  const float* residual = Upload(Values(yn, rng));
  const std::uint64_t need = decode::Fp8GemmScratch(kK, kN, kRows, /*residual=*/true);
  void* scratch = reinterpret_cast<void*>(Allocate(need));
  for (const bool is_glu : {false, true}) {
    auto* y_want = reinterpret_cast<float*>(Allocate(yn * 4));
    auto* y_got = reinterpret_cast<float*>(Allocate(yn * 4));
    decode::Product pf{.weight = {.format = w.format, .parts = w.parts},
                       .outputs = kN,
                       .x = dg_f32,
                       .rows = kRows,
                       .x_stride = kK,
                       .y = y_want,
                       .y_stride = kN,
                       .scratch = scratch,
                       .scratch_bytes = need,
                       .up = is_glu ? du_f32 : nullptr,
                       .up_stride = is_glu ? kK : 0,
                       .glu = {.kind = ir::GluKind::kSwiGlu},
                       .c = residual,
                       .c_stride = kN};
    decode::Product pb = pf;
    pb.x = nullptr;
    pb.x_bf16 = dg_bf16;
    pb.up = nullptr;
    pb.up_bf16 = is_glu ? du_bf16 : nullptr;
    pb.y = y_got;
    ASSERT_TRUE(decode::RunFp8Gemm(pf, nullptr).has_value());
    ASSERT_TRUE(decode::RunFp8Gemm(pb, nullptr).has_value());
    const auto want = Get<float>(y_want, yn);
    const auto got = Get<float>(y_got, yn);
    EXPECT_EQ(std::memcmp(want.data(), got.data(), yn * 4), 0);
  }
}

TEST_F(Fp8GluTest, StridedHeadGateAndRmsNormBf16Projs) {
  if (Arch() != 121 || !fp8::Available()) GTEST_SKIP() << "the FP8 GEMM is sm_121a's";
  const auto to_bf16 = [](float v) -> std::uint16_t {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t lsb = (bits >> 16U) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16U);
  };
  const auto from_bf16 = [](std::uint16_t b) -> float {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16U;
    float v = 0.0F;
    std::memcpy(&v, &bits, 4);
    return v;
  };
  std::mt19937 rng(91);

  // 1. GluQuantize with 3D interleaved strided gate [head_dim=256, heads=4, rows=19]
  // inside [2*head_dim, heads, rows] matches contiguous gate bit for bit.
  {
    constexpr std::uint32_t kRows = 19, kHeadDim = 256, kHeads = 4;
    constexpr std::uint32_t kK = kHeadDim * kHeads;
    constexpr std::uint64_t kHeadStride = 2 * kHeadDim;
    constexpr std::uint64_t kRowStride = kHeadStride * kHeads;
    const auto q_full = Values(kRows * kRowStride, rng);
    const auto up = Values(kRows * kK, rng);
    std::vector<float> gate_cont(kRows * kK);
    for (std::uint32_t r = 0; r < kRows; ++r) {
      for (std::uint32_t h = 0; h < kHeads; ++h) {
        for (std::uint32_t i = 0; i < kHeadDim; ++i) {
          gate_cont[(r * kK) + (h * kHeadDim) + i] =
              q_full[(r * kRowStride) + (h * kHeadStride) + kHeadDim + i];
        }
      }
    }
    const float* dq_full = Upload(q_full);
    const float* dgate_cont = Upload(gate_cont);
    const float* dup = Upload(up);
    const std::size_t code_bytes = static_cast<std::size_t>(kRows) * kK;
    const std::size_t scale_elems = static_cast<std::size_t>(kRows) * (kK / fp8::kGroup);
    auto* c_want = reinterpret_cast<std::uint8_t*>(Allocate(code_bytes));
    auto* s_want = reinterpret_cast<float*>(Allocate(scale_elems * 4));
    auto* c_got = reinterpret_cast<std::uint8_t*>(Allocate(code_bytes));
    auto* s_got = reinterpret_cast<float*>(Allocate(scale_elems * 4));
    ASSERT_EQ(fp8::GluQuantize(fp8::GluForm::kSigmoidMul, 0.0F, 0.0F, dgate_cont, kK, dup, kK,
                               kRows, kK, c_want, s_want, nullptr),
              0);
    ASSERT_EQ(
        fp8::GluQuantize(fp8::GluForm::kSigmoidMul, 0.0F, 0.0F, dq_full + kHeadDim, kRowStride, dup,
                         kK, kRows, kK, c_got, s_got, nullptr, kHeadDim, kHeadStride),
        0);
    EXPECT_EQ(Get<std::uint8_t>(c_got, code_bytes), Get<std::uint8_t>(c_want, code_bytes));
    EXPECT_EQ(Get<float>(s_got, scale_elems), Get<float>(s_want, scale_elems));
  }

  // 2. RmsNormQuantizeBf16Projs (K=5120, rows=71, n0=48, n1=48) matches
  // RmsNormQuantize codes/scales and exact BF16 matmul for y0/y1.
  {
    constexpr std::uint32_t kRows = 71, kK = 5120, kN0 = 48, kN1 = 48;
    constexpr float kEps = 1e-6F;
    const auto x = Values(kRows * kK, rng);
    const auto norm_w = Values(kK, rng);
    const auto w0_f = Values(kN0 * kK, rng);
    const auto w1_f = Values(kN1 * kK, rng);
    std::vector<std::uint16_t> w0_b(w0_f.size()), w1_b(w1_f.size());
    for (std::size_t i = 0; i < w0_f.size(); ++i) w0_b[i] = to_bf16(w0_f[i]);
    for (std::size_t i = 0; i < w1_f.size(); ++i) w1_b[i] = to_bf16(w1_f[i]);

    const float* dx = Upload(x);
    const float* dw = Upload(norm_w);
    const void* dw0 = Upload(w0_b);
    const void* dw1 = Upload(w1_b);
    const std::size_t code_bytes = static_cast<std::size_t>(kRows) * kK;
    const std::size_t scale_elems = static_cast<std::size_t>(kRows) * (kK / fp8::kGroup);
    auto* c_ref = reinterpret_cast<std::uint8_t*>(Allocate(code_bytes));
    auto* s_ref = reinterpret_cast<float*>(Allocate(scale_elems * 4));
    auto* norm_bf16_ref = reinterpret_cast<std::uint16_t*>(Allocate(code_bytes * 2));
    auto* c_got = reinterpret_cast<std::uint8_t*>(Allocate(code_bytes));
    auto* s_got = reinterpret_cast<float*>(Allocate(scale_elems * 4));
    auto* dy0 = reinterpret_cast<float*>(Allocate(static_cast<std::size_t>(kRows) * kN0 * 4));
    auto* dy1 = reinterpret_cast<float*>(Allocate(static_cast<std::size_t>(kRows) * kN1 * 4));

    ASSERT_EQ(fp8::RmsNormQuantize(dx, kK, dw, kEps, kRows, kK, c_ref, s_ref, norm_bf16_ref,
                                   /*norm_bf16=*/true, nullptr),
              0);
    ASSERT_EQ(fp8::RmsNormQuantizeBf16Projs(dx, kK, dw, kEps, kRows, kK, c_got, s_got, dw0, kN0,
                                            dw1, kN1, dy0, dy1, nullptr),
              0);
    const auto norm_b = Get<std::uint16_t>(norm_bf16_ref, code_bytes);
    const auto sc_ref = Get<float>(s_ref, scale_elems);
    const auto sc_got = Get<float>(s_got, scale_elems);
    float max_sc_rel = 0.0F;
    for (std::size_t i = 0; i < scale_elems; ++i) {
      max_sc_rel = std::max(
          max_sc_rel, std::fabs(sc_got[i] - sc_ref[i]) / std::max(1e-7F, std::fabs(sc_ref[i])));
    }
    EXPECT_LT(max_sc_rel, 1e-5F);

    const auto y0_got = Get<float>(dy0, static_cast<std::size_t>(kRows) * kN0);
    const auto y1_got = Get<float>(dy1, static_cast<std::size_t>(kRows) * kN1);
    double max_rel0 = 0.0, max_rel1 = 0.0;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      for (std::uint32_t j = 0; j < kN0; ++j) {
        double acc = 0.0;
        for (std::uint32_t c = 0; c < kK; ++c) {
          acc += static_cast<double>(from_bf16(norm_b[(r * kK) + c])) *
                 static_cast<double>(from_bf16(w0_b[(j * kK) + c]));
        }
        const double denom = std::max(1.0, std::fabs(acc));
        const float y0v = y0_got[(r * kN0) + j];
        ASSERT_TRUE(std::isfinite(y0v)) << "non-finite y0 at r=" << r << " j=" << j;
        max_rel0 = std::max(max_rel0, std::fabs(static_cast<double>(y0v) - acc) / denom);
      }
      for (std::uint32_t j = 0; j < kN1; ++j) {
        double acc = 0.0;
        for (std::uint32_t c = 0; c < kK; ++c) {
          acc += static_cast<double>(from_bf16(norm_b[(r * kK) + c])) *
                 static_cast<double>(from_bf16(w1_b[(j * kK) + c]));
        }
        const double denom = std::max(1.0, std::fabs(acc));
        const float y1v = y1_got[(r * kN1) + j];
        ASSERT_TRUE(std::isfinite(y1v)) << "non-finite y1 at r=" << r << " j=" << j;
        max_rel1 = std::max(max_rel1, std::fabs(static_cast<double>(y1v) - acc) / denom);
      }
    }
    EXPECT_LT(max_rel0, 5e-3);
    EXPECT_LT(max_rel1, 5e-3);
  }
}

// FP8 GLU capability selection accepts valid kSwiGluSoftcap (positive finite
// gate/up caps) and rejects invalid caps or unsupported kinds (e.g. kRelu2).
TEST_F(Fp8GluTest, PlannerAcceptsValidSwiGluSoftcapForFp8GluGemm) {
  if (!fp8::Available()) GTEST_SKIP() << "FP8 GEMM not compiled";
  const auto all = decode::Implementations();
  const auto at =
      std::ranges::find(all, std::string_view{"llmp.decode.fp8_glu_gemm.fp8_scaled.split"},
                        &llmp::execution::Implementation::name);
  ASSERT_NE(at, all.end());
  ASSERT_NE(at->capability->accepts, nullptr);

  format::EncodingParams w_params{.block_rows = 128, .block_cols = 128};
  w_params.fp8_inputs = true;
  const std::array<llmp::execution::OperandFormat, 4> operands{{
      {.operand = 0,
       .stacked = 1,
       .encoding = Encoding::kFp8Scaled,
       .layout = Layout::kSplit,
       .params = w_params,
       .ne = {256, 256, 1, 1}},
      {.operand = 1, .encoding = Encoding::kF32, .layout = Layout::kDense, .ne = {256, 128, 1, 1}},
      {.operand = 2, .encoding = Encoding::kF32, .layout = Layout::kDense, .ne = {256, 128, 1, 1}},
      {.operand = llmp::execution::kOutputOperand,
       .encoding = Encoding::kF32,
       .layout = Layout::kDense,
       .ne = {256, 128, 1, 1}},
  }};
  const std::array<std::string_view, 1> policy_opts{llmp::execution::kDeclaredFp8Inputs};

  const auto query_kind = [&](ir::GluKind kind, float limit = 7.0f, float up_limit = 11.0f) {
    ir::GluParams p{.kind = kind, .limit = limit, .up_limit = up_limit};
    std::array<std::byte, sizeof(p)> raw{};
    std::memcpy(raw.data(), &p, sizeof(p));
    llmp::execution::CapabilityQuery q{};
    q.op = ir::Fused(ir::FusedKind::kGluMatMul);
    q.arch = 121;
    q.operands = operands;
    q.params = raw;
    q.rows = 128;
    q.policy.options = policy_opts;
    return at->capability->accepts(q);
  };

  EXPECT_TRUE(query_kind(ir::GluKind::kSwiGlu));
  EXPECT_TRUE(query_kind(ir::GluKind::kSigmoidMul));
  EXPECT_TRUE(query_kind(ir::GluKind::kSwiGluSoftcap, 7.0f, 11.0f));
  EXPECT_FALSE(query_kind(ir::GluKind::kSwiGluSoftcap, 0.0f, 11.0f));
  EXPECT_FALSE(query_kind(ir::GluKind::kSwiGluSoftcap, 7.0f, 0.0f));
  EXPECT_FALSE(query_kind(ir::GluKind::kRelu2));
}

// Regression test: unstacked per-tensor-scaled W8A8 FP8 GEMM accepts any
// 16-multiple output width (uniform ScaleGranularityN = 16 CUTLASS path), while
// rejecting non-16-multiple widths, stacked non-128 widths, and block-scaled
// non-128 widths.
TEST_F(Fp8GluTest, Fp8GemmTensorScaledN16Acceptance) {
  if (!fp8::Available()) GTEST_SKIP() << "FP8 GEMM not compiled";
  const auto make_tensor_scaled = [](std::uint64_t k, std::uint64_t n, std::uint8_t stacked = 1) {
    format::TensorFormat f{.encoding = Encoding::kFp8Scaled,
                           .layout = Layout::kSplit,
                           .stacked = stacked,
                           .shape = ir::ShapeOf({k, n})};
    f.params = format::EncodingParams{
        .block_rows = static_cast<std::uint32_t>(n / stacked),
        .block_cols = static_cast<std::uint32_t>(k),
    };
    f.params.fp8_inputs = true;
    return f;
  };
  const auto make_block_scaled = [](std::uint64_t k, std::uint64_t n) {
    format::TensorFormat f{.encoding = Encoding::kFp8Scaled,
                           .layout = Layout::kSplit,
                           .stacked = 1,
                           .shape = ir::ShapeOf({k, n})};
    f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
    f.params.fp8_inputs = true;
    return f;
  };

  EXPECT_TRUE(decode::Fp8GemmFits(make_tensor_scaled(256, 144), 0, 144));
  EXPECT_TRUE(decode::Fp8GemmFits(make_tensor_scaled(256, 192), 0, 192));
  EXPECT_TRUE(decode::Fp8GemmFits(make_tensor_scaled(2688, 10304), 0, 10304));
  EXPECT_TRUE(decode::Fp8GemmFits(make_tensor_scaled(256, 256), 0, 256));
  EXPECT_FALSE(decode::Fp8GemmFits(make_tensor_scaled(256, 136), 0, 136));
  EXPECT_FALSE(decode::Fp8GemmFits(make_tensor_scaled(256, 288, 2), 0, 288));
  EXPECT_FALSE(decode::Fp8GemmFits(make_block_scaled(256, 144), 0, 144));
  EXPECT_TRUE(decode::Fp8GemmFits(make_block_scaled(256, 256), 0, 256));

  const auto all = decode::Implementations();
  const auto at = std::ranges::find(all, std::string_view{"llmp.decode.fp8_gemm.fp8_scaled.split"},
                                    &llmp::execution::Implementation::name);
  ASSERT_NE(at, all.end());
  ASSERT_NE(at->capability->accepts, nullptr);

  const std::array<std::string_view, 1> policy_opts{llmp::execution::kDeclaredFp8Inputs};
  const auto accepts_format = [&](const format::TensorFormat& f) {
    const std::uint64_t k = f.shape.ne[0];
    const std::uint64_t n = f.shape.ne[1];
    const std::array<llmp::execution::OperandFormat, 3> operands{{
        {.operand = 0,
         .stacked = f.stacked,
         .encoding = f.encoding,
         .layout = f.layout,
         .params = f.params,
         .ne = {k, n, 1, 1}},
        {.operand = 1, .encoding = Encoding::kF32, .layout = Layout::kDense, .ne = {k, 128, 1, 1}},
        {.operand = llmp::execution::kOutputOperand,
         .encoding = Encoding::kF32,
         .layout = Layout::kDense,
         .ne = {n, 128, 1, 1}},
    }};
    llmp::execution::CapabilityQuery q{};
    q.op = ir::Primitive(ir::Op::kMatMul);
    q.arch = 121;
    q.features = llmp::execution::FeaturesForArch(121);
    q.operands = operands;
    q.rows = 128;
    q.policy.options = policy_opts;
    return at->capability->accepts(q);
  };
  EXPECT_TRUE(accepts_format(make_tensor_scaled(256, 144)));
  EXPECT_TRUE(accepts_format(make_tensor_scaled(2688, 10304)));
  EXPECT_TRUE(accepts_format(make_tensor_scaled(256, 256)));
  EXPECT_FALSE(accepts_format(make_tensor_scaled(256, 136)));
  EXPECT_FALSE(accepts_format(make_block_scaled(256, 144)));
}

// GPU accuracy test for ScaleGranularityN = 16 uniform W8A8 CUTLASS FP8 on
// N % 128 == 64 (including Nemotron Mamba-2 in_proj width N = 10,304), covering
// Narrow16 (64 rows), Wide16 (512 rows), prepared rows, residual, BF16 output,
// and BF16 input against an FP64 reference over the exact E4M3 codes and scales.
TEST_F(Fp8GluTest, Fp8GemmTensorScaledN16UniformAccuracy) {
  if (Arch() != 121) GTEST_SKIP() << "fp8_gemm.cu is sm_121a's";
  EXPECT_EQ(fp8::TileRows(64, 192, 256), 64);
  EXPECT_EQ(fp8::TileRows(512, 192, 256), 128);
  const auto decode_e4m3 = [](std::uint8_t b) -> double {
    const double sign = (b & 0x80U) != 0 ? -1.0 : 1.0;
    const int exp = (b >> 3U) & 0xFU;
    const int mant = b & 0x7U;
    if (exp == 0) return sign * std::ldexp(static_cast<double>(mant), -9);
    return sign * std::ldexp(static_cast<double>(8 + mant), exp - 10);
  };
  const auto to_bf16 = [](float v) -> std::uint16_t {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const std::uint32_t rounding = 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>((u + rounding) >> 16U);
  };
  const auto from_bf16 = [](std::uint16_t b) -> float {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
    float v = 0.0F;
    std::memcpy(&v, &u, 4);
    return v;
  };

  std::mt19937 rng(1201);
  struct Case {
    std::uint64_t k, n, rows;
    bool check_variants;
  };
  for (const Case cs :
       {Case{256, 192, 64, true}, Case{256, 192, 512, true}, Case{256, 10304, 32, false}}) {
    SCOPED_TRACE(std::format("k {} n {} rows {}", cs.k, cs.n, cs.rows));
    format::TensorFormat wf{.encoding = Encoding::kFp8Scaled,
                            .layout = Layout::kSplit,
                            .stacked = 1,
                            .shape = ir::ShapeOf({cs.k, cs.n})};
    wf.params = format::EncodingParams{
        .block_rows = static_cast<std::uint32_t>(cs.n),
        .block_cols = static_cast<std::uint32_t>(cs.k),
    };
    wf.params.fp8_inputs = true;
    ASSERT_TRUE(decode::Fp8TensorScaled(wf));
    ASSERT_TRUE(decode::Fp8GemmFits(wf, 0, cs.n));

    std::vector<std::uint8_t> w_codes(cs.n * cs.k);
    for (auto& v : w_codes) {
      v = static_cast<std::uint8_t>(rng());
      if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);
    }
    const float w_scale = 0.0175F;
    std::vector<float> w_scales{w_scale};
    const auto parts_spec = Checked(format::PartsOf(wf));
    std::vector<decode::DevicePart> parts;
    for (const auto& e : parts_spec.parts()) {
      if (e.role == format::PartRole::kBlockScales) {
        ASSERT_EQ(e.bytes, sizeof(float));
        parts.push_back({.role = e.role, .address = Upload(w_scales), .bytes = e.bytes});
      } else {
        ASSERT_EQ(e.bytes, w_codes.size());
        parts.push_back({.role = e.role, .address = Upload(w_codes), .bytes = e.bytes});
      }
    }

    const auto x_host = Values(cs.rows * cs.k, rng);
    const float* dx = Upload(x_host);
    const std::uint64_t need =
        decode::Fp8GemmScratch(cs.k, cs.n, cs.rows, /*residual=*/true, /*prepared=*/false,
                               /*tensor_scaled=*/true, /*bf16_out=*/false);
    ASSERT_GT(need, 0U);
    void* scratch = reinterpret_cast<void*>(Allocate(need));
    const std::size_t yn = cs.rows * cs.n;
    auto* dy = Upload(std::vector<float>(yn, std::numeric_limits<float>::quiet_NaN()));

    decode::Product p{.weight = {.format = wf, .parts = parts},
                      .outputs = cs.n,
                      .x = dx,
                      .rows = cs.rows,
                      .x_stride = cs.k,
                      .y = dy,
                      .y_stride = cs.n,
                      .scratch = scratch,
                      .scratch_bytes = need};
    ASSERT_TRUE(decode::RunFp8Gemm(p, nullptr).has_value());
    const auto y_got = Get<float>(dy, yn);

    // Prepare the exact same E4M3 codes/scales to build an independent FP64 reference.
    const std::uint64_t prep_bytes = ir::Fp8PreparedBytes(cs.k, cs.rows);
    void* prep = reinterpret_cast<void*>(Allocate(prep_bytes));
    ASSERT_TRUE(
        decode::RunFp8Prepare(dx, cs.rows, cs.k, cs.k, prep, prep_bytes, nullptr).has_value());
    const std::uint64_t codes_padded = (cs.rows * cs.k + 255) / 256 * 256;
    const auto a_codes = Get<std::uint8_t>(prep, cs.rows * cs.k);
    const auto a_scales = Get<float>(static_cast<const std::byte*>(prep) + codes_padded,
                                     (cs.k / fp8::kGroup) * cs.rows);

    // Verify full output on smaller N, or representative slices including the N % 128 tail on
    // 10304.
    std::vector<std::uint64_t> check_cols;
    if (cs.n <= 256) {
      for (std::uint64_t j = 0; j < cs.n; ++j) check_cols.push_back(j);
    } else {
      for (std::uint64_t j = 0; j < 16; ++j) check_cols.push_back(j);
      for (std::uint64_t j = 5120; j < 5136; ++j) check_cols.push_back(j);
      for (std::uint64_t j = cs.n - 64; j < cs.n; ++j) check_cols.push_back(j);
    }
    const std::uint64_t check_rows = std::min<std::uint64_t>(cs.rows, 8);
    double max_rel = 0.0;
    for (std::uint64_t r = 0; r < check_rows; ++r) {
      for (const std::uint64_t j : check_cols) {
        double acc = 0.0;
        for (std::uint64_t c = 0; c < cs.k; ++c) {
          const double a_val = decode_e4m3(a_codes[(r * cs.k) + c]) *
                               static_cast<double>(a_scales[((c / fp8::kGroup) * cs.rows) + r]);
          const double b_val = decode_e4m3(w_codes[(j * cs.k) + c]) * static_cast<double>(w_scale);
          acc += a_val * b_val;
        }
        const float got = y_got[(r * cs.n) + j];
        ASSERT_TRUE(std::isfinite(got)) << "non-finite at r=" << r << " j=" << j;
        const double rel =
            std::fabs(static_cast<double>(got) - acc) / std::max(1.0, std::fabs(acc));
        max_rel = std::max(max_rel, rel);
      }
    }
    EXPECT_LT(max_rel, 1e-4);

    if (cs.check_variants) {
      // 1. Prepared rows: bit-identical to plain RunFp8Gemm.
      const std::uint64_t prep_need =
          decode::Fp8GemmScratch(cs.k, cs.n, cs.rows, /*residual=*/false, /*prepared=*/true,
                                 /*tensor_scaled=*/true, /*bf16_out=*/false);
      void* prep_scratch = reinterpret_cast<void*>(Allocate(prep_need));
      auto* dy_prep = Upload(std::vector<float>(yn, std::numeric_limits<float>::quiet_NaN()));
      decode::Product pp = p;
      pp.y = dy_prep;
      pp.scratch = prep_scratch;
      pp.scratch_bytes = prep_need;
      pp.prepared_codes = prep;
      pp.prepared_scales =
          reinterpret_cast<const float*>(static_cast<const std::byte*>(prep) + codes_padded);
      ASSERT_TRUE(decode::RunFp8Gemm(pp, nullptr).has_value());
      const auto y_prep = Get<float>(dy_prep, yn);
      EXPECT_EQ(std::memcmp(y_got.data(), y_prep.data(), yn * sizeof(float)), 0);

      // 2. Residual epilogue: bit-identical to y + c.
      const auto c_host = Values(yn, rng);
      const float* dc = Upload(c_host);
      auto* dy_c = Upload(std::vector<float>(yn, std::numeric_limits<float>::quiet_NaN()));
      decode::Product pc = p;
      pc.y = dy_c;
      pc.c = dc;
      pc.c_stride = cs.n;
      ASSERT_TRUE(decode::RunFp8Gemm(pc, nullptr).has_value());
      const auto y_c = Get<float>(dy_c, yn);
      std::vector<float> want_c(yn);
      for (std::size_t i = 0; i < yn; ++i) want_c[i] = y_got[i] + c_host[i];
      EXPECT_EQ(std::memcmp(want_c.data(), y_c.data(), yn * sizeof(float)), 0);

      // 3. BF16 output: matches F32 output within BF16 rounding.
      const std::uint64_t bf16_need =
          decode::Fp8GemmScratch(cs.k, cs.n, cs.rows, /*residual=*/false, /*prepared=*/false,
                                 /*tensor_scaled=*/true, /*bf16_out=*/true);
      void* bf16_scratch = reinterpret_cast<void*>(Allocate(bf16_need));
      auto* dy_bf16 = reinterpret_cast<std::uint16_t*>(Allocate(yn * 2));
      decode::Product pb = p;
      pb.y = nullptr;
      pb.y_bf16 = dy_bf16;
      pb.scratch = bf16_scratch;
      pb.scratch_bytes = bf16_need;
      ASSERT_TRUE(decode::RunFp8Gemm(pb, nullptr).has_value());
      const auto y_bf16 = Get<std::uint16_t>(dy_bf16, yn);
      double max_bf16_rel = 0.0;
      for (std::size_t i = 0; i < yn; ++i) {
        const float got_f = from_bf16(y_bf16[i]);
        const double rel = std::fabs(static_cast<double>(got_f) - static_cast<double>(y_got[i])) /
                           std::max(1.0, std::fabs(static_cast<double>(y_got[i])));
        max_bf16_rel = std::max(max_bf16_rel, rel);
      }
      EXPECT_LT(max_bf16_rel, 1e-2);

      // 4. BF16 input: matches plain F32 over the BF16-rounded x.
      std::vector<std::uint16_t> x_bf16_host(cs.rows * cs.k);
      std::vector<float> x_bf16_as_f32(cs.rows * cs.k);
      for (std::size_t i = 0; i < x_host.size(); ++i) {
        x_bf16_host[i] = to_bf16(x_host[i]);
        x_bf16_as_f32[i] = from_bf16(x_bf16_host[i]);
      }
      const auto* dx_bf16 = Upload(x_bf16_host);
      const auto* dx_bf16_f32 = Upload(x_bf16_as_f32);
      auto* dy_from_bf16 = Upload(std::vector<float>(yn, std::numeric_limits<float>::quiet_NaN()));
      auto* dy_from_f32 = Upload(std::vector<float>(yn, std::numeric_limits<float>::quiet_NaN()));
      decode::Product pxb = p;
      pxb.x = nullptr;
      pxb.x_bf16 = dx_bf16;
      pxb.y = dy_from_bf16;
      ASSERT_TRUE(decode::RunFp8Gemm(pxb, nullptr).has_value());
      decode::Product pxf = p;
      pxf.x = dx_bf16_f32;
      pxf.y = dy_from_f32;
      ASSERT_TRUE(decode::RunFp8Gemm(pxf, nullptr).has_value());
      const auto got_bx = Get<float>(dy_from_bf16, yn);
      const auto want_bx = Get<float>(dy_from_f32, yn);
      EXPECT_EQ(std::memcmp(want_bx.data(), got_bx.data(), yn * sizeof(float)), 0);
    }
  }
}

}  // namespace
