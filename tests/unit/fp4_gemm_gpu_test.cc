// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// NV4P's declared-W4A4 NVFP4 prefill GEMM in the decode module
// (kernels/decode/fp4_gemm.h, fp4_quant.cu, products.h RunFp4Gemm), on a
// GB10 (label `gpu`) and a discrete GPU (`gpu-discrete`, where only the
// declarations are checked):
// - RunFp4Gemm writes exactly the bits of llmp.nvfp4.gemm.cutlass (the GGML
//   module's RunNvfp4Gemm over the same weight in scale atoms), at K 1,024
//   to 17,408, rows not a multiple of 128, packed and strided inputs, with
//   exact zeros, subnormals and large magnitudes in the input;
// - with `up` it writes the bits of the plain form over GGML's own CUDA GLU
//   output (each of the five GLUs), and with `c` the bits of the product
//   plus c added in F32 (the graph's separate add: one rounding);
// - RunFp4Prepare writes one payload whose prepared products are each
//   product's own bits (with and without a residual), and a slice of a
//   stacked weight (its own tensor scale) is the projection's product;
// - it refuses, writing nothing, a slice that is not a whole atom row or
//   crosses a projection, a misaligned residual, prepared rows with a GLU;
// - the declarations (fp4_gemm, fp4_glu_gemm, fp4_gemm_add,
//   prepare_fp4_rows, prepared_fp4_gemm) admit sm_121 only.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ggml.h"
#include "ir/op.h"
#include "kernels/decode/fp4_gemm.h"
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
namespace fp4 = llmp::kernels::decode::fp4;
namespace kg = llmp::kernels::ggml;
namespace ir = llmp::ir;
namespace format = llmp::format;

constexpr std::uint64_t kWorkspace = 256ULL << 20U;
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

// A declared-W4A4 NVFP4 weight of k x n (stacked projections) in scale
// atoms: random codes, E4M3 scales of small positive values, one tensor
// scale a projection.
struct DeviceWeight {
  format::TensorFormat format;
  std::vector<decode::DevicePart> parts;
  const void* codes = nullptr;
  const void* atoms = nullptr;
  const float* tensor_scales = nullptr;
};

class Fp4GemmTest : public ::testing::Test {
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

  DeviceWeight Weight(std::uint64_t k, std::uint64_t n, std::uint64_t stacked, std::mt19937& rng) {
    DeviceWeight w;
    w.format = format::TensorFormat{.encoding = Encoding::kNvfp4,
                                    .layout = Layout::kScaleAtoms,
                                    .stacked = static_cast<std::uint8_t>(stacked),
                                    .shape = ir::ShapeOf({k, n})};
    w.format.params.tensor_scale = true;
    w.format.params.fp4_inputs = true;
    const auto parts = format::PartsOf(w.format);
    EXPECT_TRUE(parts.has_value());
    for (const auto& e : parts.value().parts()) {
      std::vector<std::uint8_t> bytes(e.bytes);
      if (e.role == format::PartRole::kTensorScale) {
        for (std::size_t j = 0; j + 3 < bytes.size(); j += 4) {
          const float v = 0.25F * static_cast<float>(1 + (rng() % 8));
          std::memcpy(bytes.data() + j, &v, 4);
        }
      } else if (e.role == format::PartRole::kBlockScales) {
        for (auto& v : bytes) v = static_cast<std::uint8_t>(0x28 + (rng() % 0x20));  // E4M3
      } else {
        for (auto& v : bytes) v = static_cast<std::uint8_t>(rng());
      }
      const auto* address = Upload(bytes);
      w.parts.push_back({.role = e.role, .address = address, .bytes = e.bytes});
      if (e.role == format::PartRole::kTensorScale)
        w.tensor_scales = reinterpret_cast<const float*>(address);
      else if (e.role == format::PartRole::kBlockScales)
        w.atoms = address;
      else
        w.codes = address;
    }
    return w;
  }

  // llmp.nvfp4.gemm.cutlass (kernels/ggml/llmp_moe.cu RunNvfp4Gemm) over
  // rows [first, first + n) of the weight.
  float* GgmlGemm(const DeviceWeight& w, std::uint64_t first, std::uint64_t n, const float* x,
                  std::uint64_t rows, std::uint64_t x_stride) {
    const std::uint64_t k = w.format.shape.ne[0];
    const std::uint64_t per = w.format.shape.ne[1] / w.format.stacked;
    ggml_context* c = arena_->context();
    ggml_tensor* xt = ggml_new_tensor_2d(c, GGML_TYPE_F32, static_cast<std::int64_t>(k),
                                         static_cast<std::int64_t>(rows));
    xt->nb[1] = x_stride * sizeof(float);
    xt->nb[2] = xt->nb[3] = xt->nb[1] * rows;
    Bound(xt, x);
    ggml_tensor* codes =
        Bound(ggml_new_tensor_1d(c, GGML_TYPE_I8, static_cast<std::int64_t>(n * (k / 2))),
              static_cast<const std::uint8_t*>(w.codes) + first * (k / 2));
    ggml_tensor* scales =
        Bound(ggml_new_tensor_1d(c, GGML_TYPE_I8,
                                 static_cast<std::int64_t>(fp4::PaddedRows(n) * (k / 16))),
              static_cast<const std::uint8_t*>(w.atoms) + first * (k / 16));
    ggml_tensor* ts = Bound(ggml_new_tensor_1d(c, GGML_TYPE_F32, 1), w.tensor_scales + first / per);
    ggml_tensor* node = kg::Nvfp4Gemm(c, xt, codes, scales, ts, static_cast<std::int64_t>(n), true);
    auto* out = reinterpret_cast<float*>(Allocate(n * rows * 4));
    Bound(node, out);
    Launched(kg::RunNvfp4Gemm(*launch_, node), "llmp.nvfp4.gemm.cutlass");
    Finish();
    return out;
  }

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
        ADD_FAILURE() << "sigmoid_mul is not tested on FP4";
        return nullptr;
      case ir::GluKind::kRelu2:
        ADD_FAILURE() << "relu2 is not tested on FP4";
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

bool BitEqual(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

TEST_F(Fp4GemmTest, DeclaredForSm121Only) {
  const auto all = decode::Implementations();
  for (const std::string_view name :
       {"llmp.decode.fp4_gemm.nvfp4.scale_atoms", "llmp.decode.fp4_gemm_add.nvfp4.scale_atoms",
        "llmp.decode.fp4_glu_gemm.nvfp4.scale_atoms",
        "llmp.decode.prepare_fp4_rows.nvfp4.scale_atoms",
        "llmp.decode.prepared_fp4_gemm.nvfp4.scale_atoms"}) {
    SCOPED_TRACE(name);
    const auto at = std::ranges::find(all, name, &llmp::execution::Implementation::name);
    ASSERT_EQ(at != all.end(), fp4::Available());
    if (at == all.end()) continue;
    const auto& c = *at->capability;
    EXPECT_EQ(c.device.min_arch, 0U);
    EXPECT_EQ(c.device.max_arch, 0xFFFFFFFFU);
    EXPECT_EQ(c.device.needs,
              llmp::execution::kHwFp4 | llmp::execution::kBlockScaledMma | llmp::execution::kTma);
    EXPECT_FALSE(c.row_invariant);
    if (name.find("add") != std::string_view::npos)
      EXPECT_EQ(c.shape.min_rows, decode::kFp4AddMinRows);
    if (name.find("glu") != std::string_view::npos)
      EXPECT_EQ(c.shape.min_rows, decode::kFp4GluMinRows);
    const auto arch = static_cast<std::uint32_t>(Arch());
    const std::uint32_t features = llmp::execution::FeaturesForArch(arch);
    EXPECT_EQ((features & c.device.needs) == c.device.needs, arch >= 100U) << "admits sm_" << arch;
  }
}

// The forms that quantize their own input give way to llmp.nvfp4.gemm.cutlass
// at an input row of 16,384 or more where the operator screens measured them
// slower: the plain form from 256 to 511 rows (nv4bias) and from 256 rows
// past fp4::kOnePassMaxK, the residual form from 256 rows (NV4P; unmeasured
// at long K since); the GLU form only past fp4::kOnePassMaxK.
bool Accepts(std::string_view name, std::uint64_t k, std::uint64_t rows) {
  const auto all = decode::Implementations();

  const auto at = std::ranges::find(all, name, &llmp::execution::Implementation::name);
  if (at == all.end()) return false;
  llmp::execution::OperandFormat w{.operand = 0,
                                   .encoding = llmp::format::Encoding::kNvfp4,
                                   .layout = llmp::format::Layout::kScaleAtoms};
  w.ne = {k, 5120, 1, 1};
  w.stacked = 1;
  w.params.tensor_scale = true;
  w.params.fp4_inputs = true;
  const std::array operands = {w};
  const std::array<std::string_view, 1> named{llmp::execution::kDeclaredFp4Inputs};
  llmp::execution::CapabilityQuery q{.op = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                                     .operands = operands,
                                     .rows = rows,
                                     .k = k,
                                     .n = 5120,
                                     .arch = 121,
                                     .features = llmp::execution::FeaturesForArch(121)};
  q.policy.options = std::span<const std::string_view>(named);
  return at->capability->accepts(q);
}

TEST_F(Fp4GemmTest, LongInputsFromRowsGiveWayToTheGgmlGemm) {
  const auto accepts = [](std::string_view name, std::uint64_t k, std::uint64_t rows) {
    return Accepts(name, k, rows);
  };
  if (!fp4::Available()) GTEST_SKIP() << "the FP4 GEMM is sm_121a's";
  constexpr std::string_view kPlain = "llmp.decode.fp4_gemm.nvfp4.scale_atoms";
  EXPECT_TRUE(accepts(kPlain, 8192, 8192));
  EXPECT_TRUE(accepts(kPlain, 17408, 255));
  EXPECT_FALSE(accepts(kPlain, 17408, 256));
  EXPECT_FALSE(accepts(kPlain, 17408, 511));
  EXPECT_TRUE(accepts(kPlain, 17408, 512));
  EXPECT_TRUE(accepts(kPlain, 28672, 8192));
  // Past fp4::kOnePassMaxK the two-pass quantization: the whole rule again,
  // and no GLU form (measured only over the one-pass quantization).
  EXPECT_TRUE(accepts(kPlain, 32768, 8192));
  EXPECT_FALSE(accepts(kPlain, 32832, 8192));
  EXPECT_TRUE(accepts(kPlain, 36864, 255));
  constexpr std::string_view kGlu = "llmp.decode.fp4_glu_gemm.nvfp4.scale_atoms";
  EXPECT_TRUE(accepts(kGlu, 17408, 256));
  EXPECT_TRUE(accepts(kGlu, 16384, 128));
  EXPECT_TRUE(accepts(kGlu, 14336, 128));  // unlocked via kGluOnePassMinK
  EXPECT_TRUE(accepts(kGlu, 16320, 8192));
  EXPECT_FALSE(accepts(kGlu, 448, 128));  // below kGluOnePassMinK (512)
  EXPECT_TRUE(accepts(kGlu, 32768, 8192));
  EXPECT_FALSE(accepts(kGlu, 32832, 512));
  // The residual form matches the plain form's long-K rule (one-pass
  // quantization wins from 512 rows through kOnePassMaxK) and excludes
  // (64, 512) for F32 residuals where 128/256 rows dip on GB10.
  constexpr std::string_view kAdd = "llmp.decode.fp4_gemm_add.nvfp4.scale_atoms";
  EXPECT_TRUE(accepts(kAdd, 8192, 64));
  EXPECT_FALSE(accepts(kAdd, 8192, 128));
  EXPECT_FALSE(accepts(kAdd, 8192, 256));
  EXPECT_TRUE(accepts(kAdd, 8192, 512));
  EXPECT_TRUE(accepts(kAdd, 8192, 8192));
  EXPECT_TRUE(accepts(kAdd, 17408, 64));
  EXPECT_FALSE(accepts(kAdd, 17408, 256));
  EXPECT_TRUE(accepts(kAdd, 17408, 512));
  EXPECT_TRUE(accepts(kAdd, 28672, 8192));
  EXPECT_FALSE(accepts(kAdd, 32832, 8192));
}

// The exact boundary: K 16,320 (the largest multiple of 64 below 16,384) is
// the FP4 GEMM's, 16,384 is handed off from 256 to 511 rows (and past
// kOnePassMaxK from 256 rows).
TEST_F(Fp4GemmTest, LongKBoundaryIsSixteenThousandThreeHundredEightyFour) {
  if (!fp4::Available()) GTEST_SKIP() << "the FP4 GEMM is sm_121a's";
  constexpr std::string_view kPlain = "llmp.decode.fp4_gemm.nvfp4.scale_atoms";
  constexpr std::string_view kAdd = "llmp.decode.fp4_gemm_add.nvfp4.scale_atoms";
  EXPECT_TRUE(Accepts(kPlain, 16320, 300));
  EXPECT_FALSE(Accepts(kPlain, 16384, 300));
  EXPECT_TRUE(Accepts(kAdd, 16384, 8192));
  EXPECT_TRUE(Accepts(kPlain, 16384, 8192));
  EXPECT_TRUE(Accepts(kPlain, 16320, 256));
  EXPECT_FALSE(Accepts(kPlain, 16384, 256));
  EXPECT_TRUE(Accepts(kPlain, 16384, 255));  // below the rows, K does not matter
}

struct Case {
  std::uint64_t k, n, rows, x_stride;
};
// K covers the two-pass quantization below 16,384 and past 32,768 and the
// one-pass kernel between (fp4_quant.cu).
constexpr std::array kCases = {
    Case{1024, 512, 1, 1024},    Case{17408, 768, 1, 17408},  Case{5120, 132, 2, 5120},
    Case{17408, 768, 3, 17408},  Case{17408, 768, 4, 17408},  Case{1024, 512, 33, 1024},
    Case{5120, 1024, 300, 5184}, Case{12288, 256, 65, 12288}, Case{17408, 768, 129, 17408},
    Case{36864, 128, 7, 36864},  Case{256, 128, 4097, 256}};

TEST_F(Fp4GemmTest, PlainResidualAndPreparedAreTheGgmlGemm) {
  if (Arch() != 121 || !fp4::Available()) GTEST_SKIP() << "the FP4 GEMM is sm_121a's";
  std::mt19937 rng(47);
  for (const Case cs : kCases) {
    SCOPED_TRACE(std::format("k {} n {} rows {} stride {}", cs.k, cs.n, cs.rows, cs.x_stride));
    const DeviceWeight w = Weight(cs.k, cs.n, 1, rng);
    const float* x = Upload(Values(cs.x_stride * cs.rows, rng));
    const std::size_t yn = cs.n * cs.rows;
    const auto reference = Get<float>(GgmlGemm(w, 0, cs.n, x, cs.rows, cs.x_stride), yn);
    const auto residual_host = Values(yn, rng);
    const float* residual = Upload(residual_host);
    const std::uint64_t need = decode::Fp4GemmScratch(cs.k, cs.n, cs.rows, true);
    void* scratch = reinterpret_cast<void*>(Allocate(need));
    const auto poison = std::vector<float>(yn, std::numeric_limits<float>::quiet_NaN());
    const auto product = [&](const float* c, const void* prepared) {
      float* y = Upload(poison);
      decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                        .outputs = cs.n,
                        .x = x,
                        .rows = cs.rows,
                        .x_stride = cs.x_stride,
                        .y = y,
                        .y_stride = cs.n,
                        .scratch = scratch,
                        .scratch_bytes = need};
      p.c = c;
      p.c_stride = cs.n;
      p.prepared_codes = prepared;
      const auto ran = decode::RunFp4Gemm(p, nullptr);
      EXPECT_TRUE(ran.has_value()) << (ran ? "" : ran.error());
      return Get<float>(y, yn);
    };
    EXPECT_TRUE(BitEqual(product(nullptr, nullptr), reference)) << "plain";
    std::vector<float> added(yn);
    for (std::size_t i = 0; i < yn; ++i) added[i] = reference[i] + residual_host[i];
    EXPECT_TRUE(BitEqual(product(residual, nullptr), added)) << "residual";
    const std::uint64_t bytes = ir::Fp4PreparedBytes(cs.k, cs.rows);
    ASSERT_NE(bytes, 0U);
    void* payload = reinterpret_cast<void*>(Allocate(bytes));
    const auto prepared =
        decode::RunFp4Prepare(x, cs.rows, cs.x_stride, cs.k, payload, bytes, nullptr);
    ASSERT_TRUE(prepared.has_value()) << (prepared ? "" : prepared.error());
    EXPECT_TRUE(BitEqual(product(nullptr, payload), reference)) << "prepared";
    EXPECT_TRUE(BitEqual(product(residual, payload), added)) << "prepared residual";
  }
}

TEST_F(Fp4GemmTest, ResidualAliasingTheOutputIsRefused) {
  if (Arch() != 121 || !fp4::Available()) GTEST_SKIP() << "the FP4 GEMM is sm_121a's";
  std::mt19937 rng(53);
  constexpr std::uint64_t k = 1024, n = 512, rows = 33;
  const DeviceWeight w = Weight(k, n, 1, rng);
  const float* x = Upload(Values(k * rows, rng));
  const std::uint64_t need = decode::Fp4GemmScratch(k, n, rows, true);
  void* scratch = reinterpret_cast<void*>(Allocate(need));
  float* y = Upload(Values(n * rows, rng));
  const auto run = [&](const float* c) {
    decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                      .outputs = n,
                      .x = x,
                      .rows = rows,
                      .x_stride = k,
                      .y = y,
                      .y_stride = n,
                      .scratch = scratch,
                      .scratch_bytes = need};
    p.c = c;
    p.c_stride = n;
    return decode::RunFp4Gemm(p, nullptr);
  };
  const auto same = run(y);
  ASSERT_FALSE(same.has_value());
  EXPECT_NE(same.error().find("residual overlaps the output"), std::string::npos) << same.error();
  const auto partial = run(y + n);  // a row's offset into the same buffer still overlaps
  ASSERT_FALSE(partial.has_value());
  EXPECT_NE(partial.error().find("residual overlaps the output"), std::string::npos);
  const float* apart = Upload(Values(n * rows, rng));
  const auto ok = run(apart);
  EXPECT_TRUE(ok.has_value()) << (ok ? "" : ok.error());
}

TEST_F(Fp4GemmTest, GluFormIsGgmlGluThenTheGemm) {
  if (Arch() != 121 || !fp4::Available()) GTEST_SKIP() << "the FP4 GEMM is sm_121a's";
  std::mt19937 rng(53);
  for (const Case cs : {Case{1024, 256, 37, 1024}, Case{12288, 128, 9, 12288},
                        Case{17408, 512, 130, 17408}, Case{36864, 128, 5, 36864}}) {
    const DeviceWeight w = Weight(cs.k, cs.n, 1, rng);
    const std::size_t xn = cs.k * cs.rows, yn = cs.n * cs.rows;
    const float* gate = Upload(Values(xn, rng));
    const float* up = Upload(Values(xn, rng));
    const float* residual = Upload(Values(yn, rng));
    const std::uint64_t need = decode::Fp4GemmScratch(cs.k, cs.n, cs.rows, true);
    void* scratch = reinterpret_cast<void*>(Allocate(need));
    for (const auto kind : kKinds) {
      SCOPED_TRACE(std::format("glu {} k {} rows {}", static_cast<int>(kind), cs.k, cs.rows));
      const float* glu = GgmlGlu(kind, gate, up, static_cast<std::int64_t>(cs.k),
                                 static_cast<std::int64_t>(cs.rows));
      const auto run = [&](const float* x, const float* u, const float* c) {
        float* y = reinterpret_cast<float*>(Allocate(yn * 4));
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
        p.glu = ir::GluParams{.kind = kind, .limit = kLimit, .up_limit = kUpLimit};
        p.c = c;
        p.c_stride = cs.n;
        const auto ran = decode::RunFp4Gemm(p, nullptr);
        EXPECT_TRUE(ran.has_value()) << (ran ? "" : ran.error());
        return Get<float>(y, yn);
      };
      const auto check_out = [&](const std::vector<float>& got, const std::vector<float>& want,
                                 const char* label) {
        if (kind == ir::GluKind::kSwiGluSoftcap) {
          ASSERT_EQ(got.size(), want.size());
          double max_diff = 0.0;
          double max_abs = 0.0;
          double sum_sq_diff = 0.0;
          double sum_sq_want = 0.0;
          for (std::size_t i = 0; i < want.size(); ++i) {
            const double wv = static_cast<double>(want[i]);
            const double d = wv - static_cast<double>(got[i]);
            max_abs = std::max(max_abs, std::fabs(wv));
            max_diff = std::max(max_diff, std::fabs(d));
            sum_sq_diff += d * d;
            sum_sq_want += wv * wv;
          }
          EXPECT_LT(std::sqrt(sum_sq_diff / std::max(sum_sq_want, 1e-12)), 2e-3) << label;
          EXPECT_LT(max_diff / std::max(max_abs, 1e-6), 2e-2) << label;
        } else {
          EXPECT_TRUE(BitEqual(got, want)) << label;
        }
      };
      check_out(run(gate, up, nullptr), run(glu, nullptr, nullptr), "glu");
      check_out(run(gate, up, residual), run(glu, nullptr, residual), "glu with a residual");
    }
  }
}

TEST_F(Fp4GemmTest, StackedSlicesTakeTheirProjectionAndRefuseOthers) {
  if (Arch() != 121 || !fp4::Available()) GTEST_SKIP() << "the FP4 GEMM is sm_121a's";
  std::mt19937 rng(59);
  constexpr std::uint64_t k = 2048, per = 384, rows = 65;
  const DeviceWeight w = Weight(k, 2 * per, 2, rng);
  const float* x = Upload(Values(k * rows, rng));
  const std::uint64_t need = decode::Fp4GemmScratch(k, per, rows, true);
  void* scratch = reinterpret_cast<void*>(Allocate(need));
  const auto run = [&](std::uint64_t first, std::uint64_t outputs, float* y, const float* c) {
    decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                      .first = first,
                      .outputs = outputs,
                      .x = x,
                      .rows = rows,
                      .x_stride = k,
                      .y = y,
                      .y_stride = outputs,
                      .scratch = scratch,
                      .scratch_bytes = need};
    p.c = c;
    p.c_stride = outputs;
    return decode::RunFp4Gemm(p, nullptr);
  };
  for (const std::uint64_t first : {std::uint64_t{0}, per}) {
    SCOPED_TRACE(first);
    float* y = reinterpret_cast<float*>(Allocate(per * rows * 4));
    const auto ran = run(first, per, y, nullptr);
    ASSERT_TRUE(ran.has_value()) << ran.error();
    EXPECT_TRUE(BitEqual(Get<float>(y, per * rows),
                         Get<float>(GgmlGemm(w, first, per, x, rows, k), per * rows)));
  }
  float* y = reinterpret_cast<float*>(Allocate(2 * per * rows * 4));
  EXPECT_FALSE(run(0, 2 * per, y, nullptr).has_value()) << "crosses a projection";
  EXPECT_FALSE(run(64, 128, y, nullptr).has_value()) << "not a whole atom row";
  const auto* misaligned = reinterpret_cast<const float*>(Allocate(per * rows * 4 + 16)) + 1;
  EXPECT_FALSE(run(0, per, y, misaligned).has_value()) << "a misaligned residual";
  decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                    .outputs = per,
                    .x = x,
                    .rows = rows,
                    .x_stride = k,
                    .y = y,
                    .y_stride = per,
                    .scratch = scratch,
                    .scratch_bytes = need};
  p.up = x;
  p.up_stride = k;
  p.prepared_codes = scratch;
  EXPECT_FALSE(decode::RunFp4Gemm(p, nullptr).has_value()) << "prepared rows with a GLU";
}

// NV4P: a per-tensor-scaled FP8 weight (ModelOpt's FP8: one block a
// projection) declaring FP8 inputs takes the block-FP8 GEMM, its scale read
// as a 128 x 128 grid of that value: the bits of the same codes described
// with that grid, for a whole weight and for each projection of a stacked
// one, with and without a residual.
TEST_F(Fp4GemmTest, Fp8TensorScaledIsItsBlockGrid) {
  if (Arch() != 121 || !llmp::kernels::decode::fp8::Available())
    GTEST_SKIP() << "the FP8 GEMM is sm_121a's";
  std::mt19937 rng(61);
  constexpr std::uint64_t k = 1024, per = 384, rows = 300;
  for (const std::uint64_t stacked : {std::uint64_t{1}, std::uint64_t{2}}) {
    SCOPED_TRACE(stacked);
    const std::uint64_t n = per * stacked;
    std::vector<std::uint8_t> codes(n * k);
    for (auto& v : codes) {
      v = static_cast<std::uint8_t>(rng());
      if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);
    }
    std::vector<float> scale(stacked);
    for (auto& v : scale) v = 1e-3F * static_cast<float>(1 + (rng() % 64));
    std::vector<float> grid((n / 128) * (k / 128));
    for (std::size_t g = 0; g < n / 128; ++g)
      for (std::size_t c = 0; c < k / 128; ++c) grid[(g * (k / 128)) + c] = scale[(g * 128) / per];
    const auto weight = [&](std::uint32_t block_rows, std::uint32_t block_cols,
                            const std::vector<float>& scales) {
      DeviceWeight w;
      w.format = format::TensorFormat{.encoding = Encoding::kFp8Scaled,
                                      .layout = Layout::kSplit,
                                      .stacked = static_cast<std::uint8_t>(stacked),
                                      .shape = ir::ShapeOf({k, n})};
      w.format.params = format::EncodingParams{.block_rows = block_rows, .block_cols = block_cols};
      w.format.params.fp8_inputs = true;
      const auto parts = format::PartsOf(w.format);
      EXPECT_TRUE(parts.has_value());
      for (const auto& e : parts.value().parts()) {
        if (e.role == format::PartRole::kCodes) {
          EXPECT_EQ(e.bytes, codes.size());
          w.parts.push_back({.role = e.role, .address = Upload(codes), .bytes = e.bytes});
        } else {
          EXPECT_EQ(e.bytes, scales.size() * 4);
          w.parts.push_back({.role = e.role,
                             .address = reinterpret_cast<const std::uint8_t*>(Upload(scales)),
                             .bytes = e.bytes});
        }
      }
      return w;
    };
    const DeviceWeight tensor = weight(per, k, scale);
    const DeviceWeight blocks = weight(128, 128, grid);
    ASSERT_TRUE(decode::Fp8TensorScaled(tensor.format));
    ASSERT_FALSE(decode::Fp8TensorScaled(blocks.format));
    const float* x = Upload(Values(k * rows, rng));
    const float* residual = Upload(Values(per * rows, rng));
    for (std::uint64_t j = 0; j < stacked; ++j) {
      for (const float* c : {static_cast<const float*>(nullptr), residual}) {
        const auto run = [&](const DeviceWeight& w) {
          const std::uint64_t need = decode::Fp8GemmScratch(k, per, rows, c != nullptr, false,
                                                            decode::Fp8TensorScaled(w.format));
          void* scratch = reinterpret_cast<void*>(Allocate(need));
          float* y = reinterpret_cast<float*>(Allocate(per * rows * 4));
          decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                            .first = j * per,
                            .outputs = per,
                            .x = x,
                            .rows = rows,
                            .x_stride = k,
                            .y = y,
                            .y_stride = per,
                            .scratch = scratch,
                            .scratch_bytes = need};
          p.c = c;
          p.c_stride = per;
          const auto ran = decode::RunFp8Gemm(p, nullptr);
          EXPECT_TRUE(ran.has_value()) << (ran ? "" : ran.error());
          return Get<float>(y, per * rows);
        };
        EXPECT_TRUE(BitEqual(run(tensor), run(blocks))) << "projection " << j;
      }
    }
  }
}

namespace {
std::uint16_t FloatToBf16Rne(float x) {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7FFFFFFFU) > 0x7F800000U) return static_cast<std::uint16_t>((u >> 16U) | 0x0040U);
  const std::uint32_t rounding = 0x7FFFU + ((u >> 16U) & 1U);
  return static_cast<std::uint16_t>((u + rounding) >> 16U);
}
float Bf16ToFloat(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
  float x = 0.0F;
  std::memcpy(&x, &u, 4);
  return x;
}
}  // namespace

TEST_F(Fp4GemmTest, Bf16OutputAndBf16GluMatchF32Reference) {
  if (Arch() != 121 || !fp4::Available()) GTEST_SKIP() << "the FP4 GEMM is sm_121a's";
  std::mt19937 rng(73);
  constexpr std::uint64_t k = 16384;
  constexpr std::uint64_t n = 256;
  constexpr std::uint64_t rows = 65;
  const DeviceWeight w = Weight(k, n, 1, rng);
  // 1. Plain FP4 GEMM BF16 output matches F32 output rounded to BF16 RNE
  // across both narrow-M (1..4) and wide-M (65).
  for (const std::uint64_t r : {std::uint64_t{1}, std::uint64_t{4}, rows}) {
    SCOPED_TRACE(std::format("bf16 out rows {}", r));
    const float* x = Upload(Values(k * r, rng));
    const std::uint64_t need_f32 = decode::Fp4GemmScratch(k, n, r, false, false, false);
    const std::uint64_t need_bf16 = decode::Fp4GemmScratch(k, n, r, false, false, true);
    void* scratch = reinterpret_cast<void*>(Allocate(std::max(need_f32, need_bf16)));
    float* y_f32 = reinterpret_cast<float*>(Allocate(n * r * 4));
    void* y_bf16 = reinterpret_cast<void*>(Allocate(n * r * 2));
    decode::Product pf{.weight = {.format = w.format, .parts = w.parts},
                       .outputs = n,
                       .x = x,
                       .rows = r,
                       .x_stride = k,
                       .y = y_f32,
                       .y_stride = n,
                       .scratch = scratch,
                       .scratch_bytes = need_f32};
    ASSERT_TRUE(decode::RunFp4Gemm(pf, nullptr).has_value());
    decode::Product pb = pf;
    pb.y = nullptr;
    pb.y_bf16 = y_bf16;
    pb.scratch_bytes = need_bf16;
    ASSERT_TRUE(decode::RunFp4Gemm(pb, nullptr).has_value());
    const auto got_f32 = Get<float>(y_f32, n * r);
    const auto got_bf16 = Get<std::uint16_t>(reinterpret_cast<const std::uint16_t*>(y_bf16), n * r);
    for (std::size_t i = 0; i < got_f32.size(); ++i) {
      EXPECT_EQ(got_bf16[i], FloatToBf16Rne(got_f32[i])) << "index " << i;
    }
  }
  // 2. FP4 GLU GEMM over BF16 gate/up matches F32 GLU GEMM over the exact same
  // BF16-rounded values bit-for-bit.
  {
    const auto gate_raw = Values(k * rows, rng);
    const auto up_raw = Values(k * rows, rng);
    std::vector<std::uint16_t> gate_b(gate_raw.size()), up_b(up_raw.size());
    std::vector<float> gate_f(gate_raw.size()), up_f(up_raw.size());
    for (std::size_t i = 0; i < gate_raw.size(); ++i) {
      gate_b[i] = FloatToBf16Rne(gate_raw[i]);
      up_b[i] = FloatToBf16Rne(up_raw[i]);
      gate_f[i] = Bf16ToFloat(gate_b[i]);
      up_f[i] = Bf16ToFloat(up_b[i]);
    }
    const float* d_gate_f = Upload(gate_f);
    const float* d_up_f = Upload(up_f);
    const std::uint16_t* d_gate_b = Upload(gate_b);
    const std::uint16_t* d_up_b = Upload(up_b);
    const float* d_res = Upload(Values(n * rows, rng));
    const std::uint64_t need = decode::Fp4GemmScratch(k, n, rows, true);
    void* scratch = reinterpret_cast<void*>(Allocate(need));
    float* y_f32 = reinterpret_cast<float*>(Allocate(n * rows * 4));
    float* y_bf16_in = reinterpret_cast<float*>(Allocate(n * rows * 4));
    decode::Product pf{.weight = {.format = w.format, .parts = w.parts},
                       .outputs = n,
                       .x = d_gate_f,
                       .rows = rows,
                       .x_stride = k,
                       .y = y_f32,
                       .y_stride = n,
                       .scratch = scratch,
                       .scratch_bytes = need};
    pf.up = d_up_f;
    pf.up_stride = k;
    pf.glu = ir::GluParams{.kind = ir::GluKind::kSwiGlu};
    pf.c = d_res;
    pf.c_stride = n;
    ASSERT_TRUE(decode::RunFp4Gemm(pf, nullptr).has_value());
    decode::Product pb = pf;
    pb.x = nullptr;
    pb.up = nullptr;
    pb.x_bf16 = d_gate_b;
    pb.up_bf16 = d_up_b;
    pb.y = y_bf16_in;
    ASSERT_TRUE(decode::RunFp4Gemm(pb, nullptr).has_value());
    EXPECT_TRUE(BitEqual(Get<float>(y_f32, n * rows), Get<float>(y_bf16_in, n * rows)));
  }
}

TEST_F(Fp4GemmTest, RmsNormPrepareFp4MatchesSeparateNormAndPrepare) {
  if (Arch() != 121 || !fp4::Available()) GTEST_SKIP() << "the FP4 GEMM is sm_121a's";
  std::mt19937 rng(91);
  for (const std::uint64_t k : {std::uint64_t{256}, std::uint64_t{5120}, std::uint64_t{12288}}) {
    constexpr std::uint64_t rows = 33;
    constexpr float eps = 1e-6F;
    const auto x_host = Values(k * rows, rng);
    const auto w_host = Values(k, rng);
    const float* d_x = Upload(x_host);
    const float* d_w = Upload(w_host);
    const std::uint64_t p_bytes = ir::Fp4PreparedBytes(k, rows);
    void* p_fused1 = reinterpret_cast<void*>(Allocate(p_bytes));
    void* p_fused2 = reinterpret_cast<void*>(Allocate(p_bytes));
    void* p_fused_bf16 = reinterpret_cast<void*>(Allocate(p_bytes));
    void* p_sep = reinterpret_cast<void*>(Allocate(p_bytes));
    float* normed_f32 = reinterpret_cast<float*>(Allocate(k * rows * 4));
    std::uint16_t* normed_bf16 = reinterpret_cast<std::uint16_t*>(Allocate(k * rows * 2));
    ASSERT_TRUE(decode::RunRmsNormFp4Prepare(d_x, rows, k, d_w, eps, k, p_fused1, p_bytes, nullptr,
                                             false, nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunRmsNormFp4Prepare(d_x, rows, k, d_w, eps, k, p_fused2, p_bytes,
                                             normed_f32, false, nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunRmsNormFp4Prepare(d_x, rows, k, d_w, eps, k, p_fused_bf16, p_bytes,
                                             normed_bf16, true, nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunFp4Prepare(normed_f32, rows, k, k, p_sep, p_bytes, nullptr).has_value());
    const auto b_fused1 = Get<std::uint8_t>(static_cast<const std::uint8_t*>(p_fused1), p_bytes);
    const auto b_fused2 = Get<std::uint8_t>(static_cast<const std::uint8_t*>(p_fused2), p_bytes);
    const auto b_bf16p = Get<std::uint8_t>(static_cast<const std::uint8_t*>(p_fused_bf16), p_bytes);
    const auto b_sep = Get<std::uint8_t>(static_cast<const std::uint8_t*>(p_sep), p_bytes);
    EXPECT_EQ(b_fused1, b_sep) << "1-output payload differs at k=" << k;
    EXPECT_EQ(b_fused2, b_sep) << "2-output F32 payload differs at k=" << k;
    EXPECT_EQ(b_bf16p, b_sep) << "2-output BF16 payload differs at k=" << k;
    const auto nf = Get<float>(normed_f32, k * rows);
    const auto nb = Get<std::uint16_t>(normed_bf16, k * rows);
    for (std::size_t i = 0; i < nf.size(); ++i) {
      EXPECT_EQ(nb[i], FloatToBf16Rne(nf[i])) << "normed BF16 mismatch at k=" << k << " i=" << i;
    }
  }
}

TEST_F(Fp4GemmTest, DecodeQuantizeBitExactAgainstReference) {
  if (Arch() != 121 || !fp4::Available()) GTEST_SKIP() << "the FP4 GEMM is sm_121a's";
  std::mt19937 rng(107);
  for (const std::uint64_t k :
       {std::uint64_t{2112}, std::uint64_t{5120}, std::uint64_t{17408}, std::uint64_t{28672}}) {
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4},
                                     std::uint64_t{8}, std::uint64_t{16}}) {
      for (const std::uint64_t stride : {k, k + 64}) {
        SCOPED_TRACE(std::format("k {} rows {} stride {}", k, rows, stride));
        // Reference: prepend `rows` identical rows into a 32-row batch (> kDecodeMaxRows)
        // so RunFp4Prepare uses the single-CTA QuantizeRowsOnePass / QuantizeRowsKernel path.
        constexpr std::uint64_t kRefRows = 32;
        auto x_ref_host = Values(stride * kRefRows, rng);
        const float* d_x = Upload(x_ref_host);
        const std::uint64_t dec_bytes = ir::Fp4PreparedBytes(k, rows);
        const std::uint64_t ref_bytes = ir::Fp4PreparedBytes(k, kRefRows);
        ASSERT_NE(dec_bytes, 0U);
        ASSERT_NE(ref_bytes, 0U);
        // Poison output buffers to ensure padded rows are explicitly zeroed.
        const auto poison_dec = std::vector<std::uint8_t>(dec_bytes, 0xA5);
        auto* d_dec = Upload(poison_dec);
        auto* d_ref = reinterpret_cast<std::uint8_t*>(Allocate(ref_bytes));
        ASSERT_TRUE(
            decode::RunFp4Prepare(d_x, rows, stride, k, d_dec, dec_bytes, nullptr).has_value());
        ASSERT_TRUE(
            decode::RunFp4Prepare(d_x, kRefRows, stride, k, d_ref, ref_bytes, nullptr).has_value());
        const auto dec = Get<std::uint8_t>(d_dec, dec_bytes);
        const auto ref = Get<std::uint8_t>(d_ref, ref_bytes);
        const fp4::RowsLayout ql_dec{.k = k, .rows = rows};
        const fp4::RowsLayout ql_ref{.k = k, .rows = kRefRows};
        // 1. Codes: bit-exact for all active rows.
        const std::uint64_t code_bytes = rows * (k / 2);
        EXPECT_EQ(std::memcmp(dec.data(), ref.data(), code_bytes), 0) << "codes mismatch";
        // 2. Scales: bit-exact for all active rows, zero for all padded rows.
        const std::uint64_t blocks = k / fp4::kBlock;
        const std::uint64_t padded = fp4::PaddedRows(rows);
        for (std::uint64_t t = 0; t < padded; ++t) {
          for (std::uint64_t b = 0; b < blocks; ++b) {
            const std::uint64_t off = fp4::AtomOffset(t, b, blocks);
            const std::uint8_t got = dec[ql_dec.scales() + off];
            const std::uint8_t want = t < rows ? ref[ql_ref.scales() + off] : 0U;
            ASSERT_EQ(got, want) << "scale mismatch at row=" << t << " block=" << b;
          }
        }
        // 3. Row scales: bit-exact for active rows, 0.0f for padded rows.
        for (std::uint64_t t = 0; t < padded; ++t) {
          std::uint32_t got_bits = 0;
          std::uint32_t want_bits = 0;
          std::memcpy(&got_bits, dec.data() + ql_dec.row_scales() + (t * 4), 4);
          if (t < rows) {
            std::memcpy(&want_bits, ref.data() + ql_ref.row_scales() + (t * 4), 4);
          }
          ASSERT_EQ(got_bits, want_bits) << "row_scale mismatch at row=" << t;
        }
      }
    }
  }
}

TEST_F(Fp4GemmTest, OnePassQuantizeAndGluBf16AreBitExactAtK16384AndK17408) {
  if (Arch() != 121 || !fp4::Available()) GTEST_SKIP() << "the FP4 GEMM is sm_121a's";
  std::mt19937 rng(131);
  constexpr std::uint64_t rows = 20;
  for (const std::uint64_t k : {std::uint64_t{16384}, std::uint64_t{17408}}) {
    SCOPED_TRACE(std::format("k {}", k));
    auto gate_raw = Values(k * rows, rng);
    auto up_raw = Values(k * rows, rng);
    // Inject an all-zero 16-element block in row 0 to exercise the zero-block fast path.
    for (std::size_t i = 32; i < 48; ++i) {
      gate_raw[i] = 0.0f;
      up_raw[i] = 0.0f;
    }
    std::vector<std::uint16_t> gate_b(gate_raw.size()), up_b(up_raw.size());
    std::vector<float> gate_f(gate_raw.size()), up_f(up_raw.size());
    for (std::size_t i = 0; i < gate_raw.size(); ++i) {
      gate_b[i] = FloatToBf16Rne(gate_raw[i]);
      up_b[i] = FloatToBf16Rne(up_raw[i]);
      gate_f[i] = Bf16ToFloat(gate_b[i]);
      up_f[i] = Bf16ToFloat(up_b[i]);
    }
    const float* d_gate_f = Upload(gate_f);
    const float* d_up_f = Upload(up_f);
    const std::uint16_t* d_gate_b = Upload(gate_b);
    const std::uint16_t* d_up_b = Upload(up_b);
    const fp4::RowsLayout ql{.k = k, .rows = rows};
    const auto poison = std::vector<std::uint8_t>(ql.bytes(), 0xA5);
    auto* d_f32 = Upload(poison);
    auto* d_bf16 = Upload(poison);
    for (const auto form : {llmp::kernels::decode::fp8::GluForm::kSwiGlu,
                            llmp::kernels::decode::fp8::GluForm::kSwiGluClamp,
                            llmp::kernels::decode::fp8::GluForm::kSwiGluSoftcap}) {
      SCOPED_TRACE(static_cast<int>(form));
      const float limit = 7.0f;
      const float second =
          form == llmp::kernels::decode::fp8::GluForm::kSwiGluSoftcap ? kUpLimit : 0.0f;
      ASSERT_EQ(fp4::GluQuantize(form, limit, second, d_gate_f, k, d_up_f, k,
                                 static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(k),
                                 nullptr, d_f32 + ql.codes(), d_f32 + ql.scales(),
                                 reinterpret_cast<float*>(d_f32 + ql.row_scales()), nullptr),
                0);
      ASSERT_EQ(
          fp4::GluQuantizeBf16(form, limit, second, d_gate_b, k, d_up_b, k,
                               static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(k),
                               nullptr, d_bf16 + ql.codes(), d_bf16 + ql.scales(),
                               reinterpret_cast<float*>(d_bf16 + ql.row_scales()), nullptr),
          0);
      const auto got_f32 = Get<std::uint8_t>(d_f32, ql.bytes());
      const auto got_bf16 = Get<std::uint8_t>(d_bf16, ql.bytes());
      EXPECT_EQ(
          std::memcmp(got_f32.data() + ql.codes(), got_bf16.data() + ql.codes(), rows * (k / 2)), 0)
          << "codes mismatch";
      EXPECT_EQ(std::memcmp(got_f32.data() + ql.scales(), got_bf16.data() + ql.scales(),
                            ql.scale_bytes()),
                0)
          << "scales mismatch";
      EXPECT_EQ(std::memcmp(got_f32.data() + ql.row_scales(), got_bf16.data() + ql.row_scales(),
                            fp4::PaddedRows(rows) * 4),
                0)
          << "row_scales mismatch";
    }
  }
}

TEST_F(Fp4GemmTest, Bf16ResidualMatchesF32Reference) {
  if (Arch() != 121 || !fp4::Available()) GTEST_SKIP() << "the FP4 GEMM is sm_121a's";
  std::mt19937 rng(149);
  for (const Case cs :
       {Case{1024, 256, 5, 1024}, Case{5120, 512, 65, 5184}, Case{16384, 256, 129, 16384}}) {
    SCOPED_TRACE(std::format("k {} n {} rows {} stride {}", cs.k, cs.n, cs.rows, cs.x_stride));
    const DeviceWeight w = Weight(cs.k, cs.n, 1, rng);
    const float* x = Upload(Values(cs.x_stride * cs.rows, rng));
    const std::size_t yn = cs.n * cs.rows;
    const auto reference = Get<float>(GgmlGemm(w, 0, cs.n, x, cs.rows, cs.x_stride), yn);
    const auto c_raw = Values(yn, rng);
    std::vector<std::uint16_t> c_bf16_host(yn);
    std::vector<float> added_f32(yn);
    std::vector<std::uint16_t> added_bf16(yn);
    for (std::size_t i = 0; i < yn; ++i) {
      c_bf16_host[i] = FloatToBf16Rne(c_raw[i]);
      added_f32[i] = reference[i] + Bf16ToFloat(c_bf16_host[i]);
      added_bf16[i] = FloatToBf16Rne(added_f32[i]);
    }
    const std::uint16_t* c_bf16 = Upload(c_bf16_host);
    const std::uint64_t need_f32 =
        decode::Fp4GemmScratch(cs.k, cs.n, cs.rows, true, false, false, true);
    const std::uint64_t need_bf16 =
        decode::Fp4GemmScratch(cs.k, cs.n, cs.rows, true, false, true, true);
    void* scratch = reinterpret_cast<void*>(Allocate(std::max(need_f32, need_bf16)));
    // 1. BF16 residual -> F32 output (ResidualBf16C)
    {
      float* y = reinterpret_cast<float*>(Allocate(yn * 4));
      decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                        .outputs = cs.n,
                        .x = x,
                        .rows = cs.rows,
                        .x_stride = cs.x_stride,
                        .y = y,
                        .y_stride = cs.n,
                        .scratch = scratch,
                        .scratch_bytes = need_f32};
      p.c_bf16 = c_bf16;
      p.c_stride = cs.n;
      const auto ran = decode::RunFp4Gemm(p, nullptr);
      ASSERT_TRUE(ran.has_value()) << ran.error();
      EXPECT_TRUE(BitEqual(Get<float>(y, yn), added_f32)) << "bf16 residual -> f32 out";
    }
    // 2. BF16 residual -> BF16 output (ResidualBf16)
    {
      std::uint16_t* y = reinterpret_cast<std::uint16_t*>(Allocate(yn * 2));
      decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                        .outputs = cs.n,
                        .x = x,
                        .rows = cs.rows,
                        .x_stride = cs.x_stride,
                        .y = nullptr,
                        .y_stride = cs.n,
                        .scratch = scratch,
                        .scratch_bytes = need_bf16};
      p.c_bf16 = c_bf16;
      p.c_stride = cs.n;
      p.y_bf16 = y;
      const auto ran = decode::RunFp4Gemm(p, nullptr);
      ASSERT_TRUE(ran.has_value()) << ran.error();
      EXPECT_EQ(Get<std::uint16_t>(y, yn), added_bf16) << "bf16 residual -> bf16 out";
    }
  }
  // 3. Refusals: both c and c_bf16, F32 c + BF16 y, misaligned c_bf16, overlap.
  {
    constexpr std::uint64_t k = 1024, n = 256, rows = 17;
    const DeviceWeight w = Weight(k, n, 1, rng);
    const float* x = Upload(Values(k * rows, rng));
    const float* c_f32 = Upload(Values(n * rows, rng));
    const std::uint16_t* c_b = Upload(std::vector<std::uint16_t>(n * rows, 0x3F80U));
    const std::uint64_t need = decode::Fp4GemmScratch(k, n, rows, true, false, true, true);
    void* scratch = reinterpret_cast<void*>(Allocate(need));
    float* y_f32 = reinterpret_cast<float*>(Allocate(n * rows * 4));
    std::uint16_t* y_b = reinterpret_cast<std::uint16_t*>(Allocate(n * rows * 2));
    decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                      .outputs = n,
                      .x = x,
                      .rows = rows,
                      .x_stride = k,
                      .y = y_f32,
                      .y_stride = n,
                      .scratch = scratch,
                      .scratch_bytes = need};
    p.c = c_f32;
    p.c_bf16 = c_b;
    p.c_stride = n;
    EXPECT_FALSE(decode::RunFp4Gemm(p, nullptr).has_value()) << "both c and c_bf16";
    p.c_bf16 = nullptr;
    p.y = nullptr;
    p.y_bf16 = y_b;
    EXPECT_FALSE(decode::RunFp4Gemm(p, nullptr).has_value()) << "f32 c with bf16 y";
    p.c = nullptr;
    p.c_bf16 = y_b;
    EXPECT_FALSE(decode::RunFp4Gemm(p, nullptr).has_value()) << "overlapping c_bf16 and y_bf16";
    p.c_bf16 = c_b + 1;
    EXPECT_FALSE(decode::RunFp4Gemm(p, nullptr).has_value()) << "misaligned c_bf16";
  }
}

TEST_F(Fp4GemmTest, Fp4GemmRelu2MatchesF32Reference) {
  if (!fp4::Available()) GTEST_SKIP() << "device lacks kHwFp4 / block-scaled MMA";
  std::mt19937 rng(173);
  constexpr std::uint64_t k = 1024;
  constexpr std::uint64_t n = 256;
  const DeviceWeight w = Weight(k, n, 1, rng);
  for (const std::uint64_t r : {std::uint64_t{1}, std::uint64_t{4}, std::uint64_t{65}}) {
    SCOPED_TRACE(std::format("fp4_gemm_relu2 rows {}", r));
    const float* x = Upload(Values(k * r, rng));
    const std::uint64_t need_plain = decode::Fp4GemmScratch(k, n, r, false, false, false, false);
    const std::uint64_t need_f32 =
        decode::Fp4GemmScratch(k, n, r, false, false, false, false, true);
    const std::uint64_t need_bf16 =
        decode::Fp4GemmScratch(k, n, r, false, false, true, false, true);
    void* scratch = reinterpret_cast<void*>(Allocate(std::max({need_plain, need_f32, need_bf16})));
    float* y_plain = reinterpret_cast<float*>(Allocate(n * r * 4));
    float* y_relu2 = reinterpret_cast<float*>(Allocate(n * r * 4));
    std::uint16_t* y_bf16 = reinterpret_cast<std::uint16_t*>(Allocate(n * r * 2));
    decode::Product p{.weight = {.format = w.format, .parts = w.parts},
                      .outputs = n,
                      .x = x,
                      .rows = r,
                      .x_stride = k,
                      .y = y_plain,
                      .y_stride = n,
                      .scratch = scratch,
                      .scratch_bytes = need_plain};
    ASSERT_TRUE(decode::RunFp4Gemm(p, nullptr).has_value());

    p.y = y_relu2;
    p.relu2 = true;
    p.scratch_bytes = need_f32;
    const auto rf = decode::RunFp4Gemm(p, nullptr);
    ASSERT_TRUE(rf.has_value()) << rf.error();

    p.y = nullptr;
    p.y_bf16 = y_bf16;
    p.scratch_bytes = need_bf16;
    const auto rb = decode::RunFp4Gemm(p, nullptr);
    ASSERT_TRUE(rb.has_value()) << rb.error();

    const auto plain = Get<float>(y_plain, n * r);
    const auto got_f32 = Get<float>(y_relu2, n * r);
    const auto got_bf16 = Get<std::uint16_t>(y_bf16, n * r);
    std::vector<float> ref_f32(plain.size());
    for (std::size_t i = 0; i < plain.size(); ++i) {
      const float v = plain[i] > 0.0f ? plain[i] : 0.0f;
      ref_f32[i] = v * v;
      EXPECT_EQ(got_bf16[i], FloatToBf16Rne(ref_f32[i])) << "bf16 relu2 mismatch at " << i;
    }
    EXPECT_TRUE(BitEqual(got_f32, ref_f32));
  }
  // Residual + relu2 is refused.
  EXPECT_EQ(fp4::Workspace(65, static_cast<int>(n), static_cast<int>(k), true, false, false, true),
            0U);
  const float* x = Upload(Values(k * 65, rng));
  const float* c = Upload(Values(n * 65, rng));
  float* y = reinterpret_cast<float*>(Allocate(n * 65 * 4));
  const std::uint64_t need = decode::Fp4GemmScratch(k, n, 65, true, false, false, false, false);
  void* scratch = reinterpret_cast<void*>(Allocate(need));
  decode::Product bad{.weight = {.format = w.format, .parts = w.parts},
                      .outputs = n,
                      .x = x,
                      .rows = 65,
                      .x_stride = k,
                      .y = y,
                      .y_stride = n,
                      .scratch = scratch,
                      .scratch_bytes = need};
  bad.c = c;
  bad.c_stride = n;
  bad.relu2 = true;
  EXPECT_FALSE(decode::RunFp4Gemm(bad, nullptr).has_value());
}

}  // namespace
