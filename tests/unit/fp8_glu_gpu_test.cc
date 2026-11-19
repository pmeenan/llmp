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
#include <vector>

#include "base/bytes.h"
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
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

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
    execution_ = std::move(llmp::providers::cuda::OpenDeviceExecution(0).value());
    stream_ = execution_->CreateStream().value();
    const std::uint64_t workspace = Allocate(kWorkspace);
    auto launch = LaunchContext::Create(0, *execution_, stream_,
                                        {.base = workspace, .size = Bytes(kWorkspace)});
    ASSERT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    launch_ = std::move(*launch);
    arena_ = std::make_unique<TensorArena>(TensorArena::Create(64).value());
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
    const auto fence = execution_->Record(stream_).value();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    FenceState state = FenceState::kPending;
    while ((state = execution_->Query(fence).value()) == FenceState::kPending &&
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

constexpr std::array kKinds = {ir::GluKind::kSwiGlu, ir::GluKind::kGeGluErf,
                               ir::GluKind::kGeGluTanh, ir::GluKind::kSwiGluClamp,
                               ir::GluKind::kSwiGluOai};

TEST_F(Fp8GluTest, DeclaredForSm121Only) {
  const auto all = decode::Implementations();
  for (const std::string_view name :
       {"llmp.decode.fp8_glu_gemm.fp8_scaled.split", "llmp.decode.fp8_gemm_add.fp8_scaled.split"}) {
    SCOPED_TRACE(name);
    const auto at = std::ranges::find(all, name, &llmp::execution::Implementation::name);
    ASSERT_EQ(at != all.end(), fp8::Available());
    if (at == all.end()) continue;
    const auto& c = *at->capability;
    EXPECT_EQ(c.device.min_arch, 121U);
    EXPECT_EQ(c.device.max_arch, 121U);
    EXPECT_EQ(c.shape.min_rows, decode::kFp8FusedMinRows);
    EXPECT_FALSE(c.row_invariant);
    EXPECT_EQ(c.op, name.find("glu") != std::string_view::npos
                        ? ir::Fused(ir::FusedKind::kGluMatMul)
                        : ir::Fused(ir::FusedKind::kMatMulAdd));
    const auto arch = static_cast<std::uint32_t>(Arch());
    EXPECT_EQ(arch >= c.device.min_arch && arch <= c.device.max_arch, arch == 121U)
        << "admits sm_" << arch;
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
      ASSERT_EQ(fp8::GluQuantize(static_cast<fp8::GluForm>(kind), kLimit, ir::kSwiGluOaiAlpha, gate,
                                 s.k, up, s.k, s.rows, s.k, codes1, scales1, nullptr),
                0);
      const auto c0 = Get<std::uint8_t>(codes0, n), c1 = Get<std::uint8_t>(codes1, n);
      const auto s0 = Get<std::uint32_t>(scales0, scales), s1 = Get<std::uint32_t>(scales1, scales);
      EXPECT_EQ(std::ranges::mismatch(c0, c1).in1 - c0.begin(), static_cast<std::ptrdiff_t>(n))
          << "the codes differ";
      EXPECT_EQ(s0, s1) << "the scales differ";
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
    for (const auto& e : format::PartsOf(w.format).value().parts()) {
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
          p.glu = ir::GluParams{.kind = kind, .limit = kLimit};
          p.c = with_c ? residual : nullptr;
          p.c_stride = cs.n;
          return decode::RunFp8Gemm(p, nullptr);
        }();
        ASSERT_TRUE(r.has_value()) << r.error();
        const auto want = Get<float>(y0, yn), got = Get<float>(y1, yn);
        EXPECT_EQ(std::memcmp(want.data(), got.data(), yn * 4), 0)
            << "the fused GLU product differs" << (with_c ? " (with the residual)" : "");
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
    for (const auto& e : format::PartsOf(w.format).value().parts()) {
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

}  // namespace
