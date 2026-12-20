// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3.8's routed experts over the CUTLASS layout (kernels/ggml/
// moe_layout.h, llmp_ops.h) on a GB10 (label `gpu`), at the model's
// expert shapes (hidden 640, width 2560) with 16 experts, 10 selected:
// - the routing sorts every slot by expert, token order within an expert;
// - the grouped GEMM equals the FP64 product of its quantized inputs (the
//   activations' codes and scales as quantized, the weights as stored) to
//   BF16's rounding;
// - the whole wider prefill path (route, quantize, gate and up GEMM, SwiGLU and
//   quantize, down GEMM, weighted sum with the shared expert) is within
//   NMSE 1e-3 of GGML's MMQ path over the same weights in GGML's layout
//   (which quantizes the activations the same way; kAgainstMmq), and no
//   further from the FP64 reference than that path (within 5%, and 3e-2:
//   FP4 activations); small rows retain the same absolute FP64 and
//   BF16-product bounds;
// - decode's vector products (activations quantized to 8 bits as MMVQ
//   quantizes them) are within upstream's quantized bound (5e-4) of the
//   FP64 product, and a wave's expert-major form (2 to 16 tokens) is the
//   per-slot form bit for bit.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "execution/registry.h"
#include "ggml.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/fusion.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/moe_cutlass.h"
#include "kernels/ggml/moe_layout.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate_ext.h"
#include "legacy_stream.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

using llmp::test_support::Checked;

namespace {

// Whether device 0 runs the SM120-family block-scaled MMA kernels: its queried
// capability and this build's SASS (BlockScaledMmaRuns), never its number.
bool BlockScaledMmaDevice() {
  int major = 0;
  int minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess)
    return false;
  return llmp::kernels::ggml::BlockScaledMmaRuns(static_cast<std::uint32_t>((major * 10) + minor));
}

using llmp::test_support::AwaitLegacySetup;

using llmp::base::Bytes;
using llmp::kernels::ggml::LaunchContext;
using llmp::kernels::ggml::TensorArena;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
namespace kg = llmp::kernels::ggml;
namespace moe = llmp::kernels::ggml::moe;

constexpr std::int64_t kExperts = 16;
constexpr std::int64_t kUsed = 10;
constexpr std::int64_t kFfn = 640;
constexpr std::int64_t kWidth = 2560;
constexpr std::uint64_t kWorkspace = 128ULL << 20;
// The prefill path against GGML's MMQ path: both quantize the activations
// the same way, but the grouped GEMM's BF16 gate and up products move some
// SwiGLU outputs across an FP4 rounding boundary when they are quantized
// again for the down projection (measured 5.1e-4 to 5.7e-4 here, each path
// about 2e-2 from FP64).
constexpr double kAgainstMmq = 1e-3;
// Decode's vector products quantize the activations to 8 bits as GGML's
// MMVQ does (a scale per 16 values rather than per 32): upstream's bound for
// quantized products.
constexpr double kGemvNmse = 5e-4;

double E4m3(std::uint8_t b) {
  const int sign = (b & 0x80) != 0 ? -1 : 1;
  const int e = (b >> 3) & 0xF;
  const int m = b & 7;
  if ((b & 0x7F) == 0x7F) {
    return std::nan("");
  }
  if (e == 0) {
    return sign * std::ldexp(m / 8.0, -6);
  }
  return sign * std::ldexp(1.0 + (m / 8.0), e - 7);
}

double E2m1(std::uint8_t code) {
  constexpr std::array<double, 8> kValues = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  return ((code & 8) != 0 ? -1.0 : 1.0) * kValues[code & 7];
}

double Nmse(const std::vector<float>& got, const std::vector<double>& want) {
  double error = 0.0;
  double norm = 0.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    const double d = static_cast<double>(got[i]) - want[i];
    error += d * d;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? error / norm : error;
}

// One projection's weights, ModelOpt style: n rows of k E2M1 codes (element
// 2i in the low nibble of byte i) and E4M3 scales per 16.
struct Weights {
  std::vector<std::uint8_t> codes;
  std::vector<std::uint8_t> scales;
  std::int64_t n = 0;
  std::int64_t k = 0;
  double At(std::int64_t row, std::int64_t i) const {
    static const auto kCodes = [] {
      std::array<double, 16> v{};
      for (std::size_t c = 0; c < v.size(); ++c) {
        v[c] = E2m1(static_cast<std::uint8_t>(c));
      }
      return v;
    }();
    static const auto kScales = [] {
      std::array<double, 256> v{};
      for (std::size_t c = 0; c < v.size(); ++c) {
        v[c] = E4m3(static_cast<std::uint8_t>(c));
      }
      return v;
    }();
    const std::uint8_t byte = codes[static_cast<std::size_t>((row * k / 2) + (i / 2))];
    const auto code = static_cast<std::size_t>(i % 2 == 0 ? byte & 15 : byte >> 4);
    return kCodes[code] * kScales[scales[static_cast<std::size_t>((row * k / 16) + (i / 16))]];
  }
};

std::size_t U(std::int64_t v) { return static_cast<std::size_t>(v); }

Weights Random(std::int64_t seed, std::int64_t n, std::int64_t k) {
  std::mt19937_64 random(U(seed));
  Weights w;
  w.n = n;
  w.k = k;
  w.codes.resize(static_cast<std::size_t>(n * k / 2));
  w.scales.resize(static_cast<std::size_t>(n * k / 16));
  for (auto& b : w.codes) {
    b = static_cast<std::uint8_t>(random() & 0xFF);
  }
  for (auto& s : w.scales) {
    s = static_cast<std::uint8_t>(((1 + (random() % 5)) << 3) | (random() % 8));  // 2^-6 .. 2^-2
  }
  return w;
}

// Into GGML's block_nvfp4 rows (as the importer repacks them).
std::vector<std::uint8_t> ToGgml(const Weights& w) {
  std::vector<std::uint8_t> out;
  for (std::int64_t r = 0; r < w.n; ++r) {
    for (std::int64_t blk = 0; blk < w.k / 64; ++blk) {
      for (std::int64_t s = 0; s < 4; ++s) {
        out.push_back(w.scales[static_cast<std::size_t>((r * w.k / 16) + (blk * 4) + s)]);
      }
      for (std::int64_t sub = 0; sub < 4; ++sub) {
        const auto element = [&](std::int64_t e) {
          const std::int64_t i = (blk * 64) + (sub * 16) + e;
          const std::uint8_t byte = w.codes[static_cast<std::size_t>((r * w.k / 2) + (i / 2))];
          return static_cast<std::uint8_t>(i % 2 == 0 ? byte & 15 : byte >> 4);
        };
        for (std::int64_t j = 0; j < 8; ++j) {
          out.push_back(static_cast<std::uint8_t>(element(j) | (element(j + 8) << 4)));
        }
      }
    }
  }
  return out;
}

std::vector<float> Normal(std::int64_t seed, std::size_t n, float scale) {
  std::mt19937_64 random(U(seed));
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<float> out(n);
  for (float& v : out) {
    v = normal(random);
  }
  return out;
}

class Qwen38MoeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    execution_ = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    auto launch = LaunchContext::Create(0, *execution_, stream_,
                                        {.base = Allocate(kWorkspace), .size = Bytes(kWorkspace)});
    ASSERT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    launch_ = std::move(*launch);
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(1024)));
    auto registry = llmp::execution::Registry::Create(kg::Implementations());
    ASSERT_TRUE(registry.has_value());
    registry_ = std::make_unique<llmp::execution::Registry>(std::move(*registry));
    // The experts' slab in GGML's layout: gate, up and down slices at the
    // artifact's offsets, a stride of the layout rounded as the harness's.
    for (std::int64_t e = 0; e < kExperts; ++e) {
      gate_.push_back(Random(100 + e, kFfn, kWidth));
      up_.push_back(Random(200 + e, kFfn, kWidth));
      down_.push_back(Random(300 + e, kWidth, kFfn));
    }
    // The down slices' 640-value rows read up to 216 bytes past each slice
    // (GGML's 512-value steps); the stride holds them, and is whole 36-byte
    // blocks and 16 bytes (a multiple of 144), as the harness's.
    const std::size_t slice = ToGgml(gate_[0]).size();
    stride_ = ((3 * slice) + 256 + 143) / 144 * 144;
    std::vector<std::uint8_t> slab(stride_ * kExperts, 0);
    for (std::int64_t e = 0; e < kExperts; ++e) {
      std::size_t at = static_cast<std::size_t>(e) * stride_;
      for (const Weights* w : {&gate_[U(e)], &up_[U(e)], &down_[U(e)]}) {
        const auto bytes = ToGgml(*w);
        std::ranges::copy(bytes, slab.begin() + static_cast<std::ptrdiff_t>(at));
        at += slice;
      }
    }
    ggml_slab_ = slab;
    slab_ = Allocate(slab.size());
    ASSERT_EQ(cudaMemcpy(Pointer(slab_), slab.data(), slab.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    slice_ = slice;
  }

  void TearDown() override {
    Finish();
    launch_.reset();
    ASSERT_TRUE(execution_->DestroyStream(stream_).has_value());
    for (void* pointer : device_) {
      EXPECT_EQ(cudaFree(pointer), cudaSuccess);
    }
  }

  static void* Pointer(std::uint64_t address) {
    return reinterpret_cast<void*>(address);  // NOLINT(performance-no-int-to-ptr)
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
    EXPECT_EQ(cudaMemset(pointer, 0, std::max<std::size_t>(bytes, 256)), cudaSuccess);
    // The memset runs on the legacy stream, which the provider's
    // non-blocking stream does not wait for: it must land before any kernel
    // writes the memory.
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    device_.push_back(pointer);
    return reinterpret_cast<std::uintptr_t>(pointer);
  }

  ggml_context* c() const { return arena_->context(); }
  LaunchContext& launch() { return *launch_; }

  template <typename T>
  ggml_tensor* Leaf(ggml_tensor* tensor, const std::vector<T>& data) {
    TensorArena::Bind(tensor, Allocate(ggml_nbytes(tensor)));
    EXPECT_EQ(data.size() * sizeof(T), ggml_nbytes(tensor));
    EXPECT_EQ(cudaMemcpy(tensor->data, data.data(), ggml_nbytes(tensor), cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);  // as Allocate's memset
    return tensor;
  }

  void Run(std::vector<ggml_tensor*> outputs) {
    const std::vector<ggml_tensor*> nodes = kg::GraphOrder(outputs);
    for (ggml_tensor* node : nodes) {
      if (node->view_src == nullptr && node->data == nullptr) {
        TensorArena::Bind(node, Allocate(ggml_nbytes(node)));
      }
    }
    kg::BindViews(nodes);
    kg::GraphPlan plan;
    for (ggml_tensor* node : nodes) {
      if (kg::LaunchesNothing(node)) continue;
      std::string_view name;
      if (node->op == GGML_OP_MUL_MAT_ID) {
        const auto path = kg::SelectMulMatQ(launch(), node);
        ASSERT_TRUE(path.has_value()) << path.error().detail;
        name = *path == kg::QuantMulMatPath::kVector ? kg::kMulMatIdVecQ : kg::kMulMatIdQ;
      } else if (node->op == GGML_OP_CUSTOM) {
        switch (kg::LlmpOpOf(node)) {
          case kg::LlmpOp::kMoeCombine:
            name = kg::kMoeCombineName;
            break;
          case kg::LlmpOp::kMoeCombineSorted:
            name = kg::kMoeCombineSortedName;
            break;
          case kg::LlmpOp::kMoeGemm:
            name = kg::kMoeGemmName;
            break;
          case kg::LlmpOp::kMoeGemv:
            name = kg::kMoeGemvName;
            break;
          case kg::LlmpOp::kMoeGlu:
            name = kg::kMoeGluName;
            break;
          case kg::LlmpOp::kMoeGluQuantize:
            name = kg::kMoeGluQuantizeName;
            break;
          case kg::LlmpOp::kMoeQuantize:
            name = kg::kMoeQuantizeName;
            break;
          case kg::LlmpOp::kMoeRoute:
            name = kg::kMoeRouteName;
            break;
          default:
            break;
        }
      }
      ASSERT_FALSE(name.empty()) << ggml_op_name(node->op);
      const auto index = registry_->Find(name);
      ASSERT_TRUE(index.has_value()) << name;
      plan.steps.push_back(
          {.operation = registry_->at(*index).operation, .implementation = name, .nodes = {node}});
    }
    auto bound = kg::BoundGraph::Bind(*registry_, plan);
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;
    auto ran = bound->Run(launch());
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;
    ASSERT_FALSE(launch().faulted());
  }

  template <typename T = float>
  std::vector<T> Download(const ggml_tensor* tensor, std::size_t bytes = 0) {
    Finish();
    std::vector<T> values((bytes != 0 ? bytes : ggml_nbytes(tensor)) / sizeof(T));
    EXPECT_EQ(
        cudaMemcpy(values.data(), tensor->data, values.size() * sizeof(T), cudaMemcpyDeviceToHost),
        cudaSuccess);
    return values;
  }

  // Rewrites the slab in the CUTLASS layout (moe_layout.h ExpertLayout),
  // as the importer writes it (import/expert_relayout.h): each expert's
  // gate and up codes rows, their scales at the scale atoms' offsets, then
  // down's; the slot's other bytes zero.
  void ToCutlass() {
    const moe::ExpertLayout l{.ffn = kFfn, .width = kWidth};
    std::vector<std::uint8_t> slab(stride_ * kExperts, 0);
    const auto place = [&](std::uint8_t* slot, const Weights& w, std::uint64_t codes,
                           std::uint64_t scales, std::int64_t row0) {
      const auto blocks = static_cast<std::uint64_t>(w.k / 16);
      for (std::int64_t r = 0; r < w.n; ++r) {
        const auto row = static_cast<std::uint64_t>(row0 + r);
        std::copy_n(w.codes.begin() + (r * w.k / 2), w.k / 2,
                    slot + codes + (row * static_cast<std::uint64_t>(w.k / 2)));
        for (std::uint64_t b = 0; b < blocks; ++b) {
          slot[scales + moe::SfOffset(row, b, blocks)] =
              w.scales[static_cast<std::size_t>((static_cast<std::uint64_t>(r) * blocks) + b)];
        }
      }
    };
    for (std::int64_t e = 0; e < kExperts; ++e) {
      std::uint8_t* slot = slab.data() + (static_cast<std::size_t>(e) * stride_);
      place(slot, gate_[U(e)], moe::ExpertLayout::gate_up_codes(), l.gate_up_scales(), 0);
      place(slot, up_[U(e)], moe::ExpertLayout::gate_up_codes(), l.gate_up_scales(), kFfn);
      place(slot, down_[U(e)], l.down_codes(), l.down_scales(), 0);
    }
    Finish();
    ASSERT_EQ(cudaMemcpy(Pointer(slab_), slab.data(), slab.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  // Restores the slab in GGML's layout.
  void RestoreGgml() {
    Finish();
    ASSERT_EQ(
        cudaMemcpy(Pointer(slab_), ggml_slab_.data(), ggml_slab_.size(), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  // Routes: each token's 10 distinct experts of 16, and softmax-like weights.
  static std::vector<std::int32_t> Routes(std::int64_t t, std::int64_t seed) {
    std::mt19937 random(static_cast<unsigned>(seed));
    std::vector<std::int32_t> ids;
    for (std::int64_t r = 0; r < t; ++r) {
      std::vector<std::int32_t> all(kExperts);
      std::ranges::iota(all, 0);
      std::ranges::shuffle(all, random);
      ids.insert(ids.end(), all.begin(), all.begin() + kUsed);
    }
    return ids;
  }

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_;
  std::vector<void*> device_;
  std::unique_ptr<LaunchContext> launch_;
  std::unique_ptr<TensorArena> arena_;
  std::unique_ptr<llmp::execution::Registry> registry_;
  std::vector<Weights> gate_, up_, down_;
  std::vector<std::uint8_t> ggml_slab_;
  std::uint64_t slab_ = 0;
  std::uint64_t stride_ = 0;
  std::uint64_t slice_ = 0;
};

// The prefill path against GGML's MMQ path, the grouped GEMM against the
// FP64 product of its quantized inputs, and the whole against FP64.
TEST_F(Qwen38MoeTest, ThePrefillPathMatchesMmqAndTheReference) {
  if (!BlockScaledMmaDevice() || !moe::GroupedGemmAvailable()) {
    GTEST_SKIP() << "NVFP4 grouped GEMM needs block-scaled MMA and its SASS (BlockScaledMmaRuns)";
  }
  for (const std::int64_t t : {1, 4, 9, 37, 300}) {
    const std::string what = "grouped t " + std::to_string(t);
    const auto x_h = Normal(7 + t, static_cast<std::size_t>(kWidth * t), 1.0f);
    const auto routes = Routes(t, 11 + t);
    std::vector<float> w_h(static_cast<std::size_t>(kUsed * t));
    for (std::size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = 0.05f + (0.01f * static_cast<float>(i % 7));
    }
    const auto sh_h = Normal(13, static_cast<std::size_t>(kWidth * t), 0.2f);
    const auto sg_h = Normal(14, static_cast<std::size_t>(t), 1.0f);
    std::vector<float> gs_h(kExperts);
    std::vector<float> us_h(kExperts);
    std::vector<float> ds_h(kExperts);
    for (std::int64_t e = 0; e < kExperts; ++e) {
      gs_h[static_cast<std::size_t>(e)] = 0.9f + (0.01f * static_cast<float>(e));
      us_h[static_cast<std::size_t>(e)] = 1.1f - (0.01f * static_cast<float>(e));
      ds_h[static_cast<std::size_t>(e)] = 0.7f + (0.02f * static_cast<float>(e));
    }
    ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, t), x_h);
    ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, t), routes);
    ggml_tensor* weights = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kUsed, t), w_h);
    ggml_tensor* sh = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, t), sh_h);
    ggml_tensor* sg = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1, t), sg_h);
    ggml_tensor* gs = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), gs_h);
    ggml_tensor* us = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), us_h);
    ggml_tensor* ds = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), ds_h);

    // GGML's path over the GGML layout: the model's unfused-scale products
    // with the fused SwiGLU and sum (qwen38_graph.cc). The grouped GEMM is
    // W4A4, the checkpoint's own arithmetic, so its same-format comparator
    // is MMQ with FP4 activations: the explicit Q4 request that the
    // per-alias opt-in puts on these products (D-130). MMQ's default for
    // FP4 weights is Q8_1 activations.
    std::vector<ggml_tensor*> mmq_nodes;
    ggml_tensor* mmq_out = nullptr;
    {
      const auto slice3 = [&](std::uint64_t offset, std::int64_t k, std::int64_t n) {
        ggml_tensor* w3 = ggml_new_tensor_3d(c(), GGML_TYPE_NVFP4, k, n, kExperts);
        w3->nb[2] = stride_;
        w3->nb[3] = stride_ * kExperts;
        TensorArena::Bind(w3, slab_ + offset);
        kg::MarkRowPaddingReadable(w3);
        return w3;
      };
      const auto w4a4 = [](ggml_tensor* product) {
        EXPECT_TRUE(ggml_prec_set_src(product, GGML_PREC_Q4, 1));
        return product;
      };
      ggml_tensor* x3 = ggml_reshape_3d(c(), x, kWidth, 1, t);
      ggml_tensor* g = w4a4(ggml_mul_mat_id(c(), slice3(0, kWidth, kFfn), x3, ids));
      ggml_tensor* u = w4a4(ggml_mul_mat_id(c(), slice3(slice_, kWidth, kFfn), x3, ids));
      ggml_tensor* act = kg::MoeGlu(c(), g, u, ids, gs, us);
      ggml_tensor* d = w4a4(ggml_mul_mat_id(c(), slice3(2 * slice_, kFfn, kWidth), act, ids));
      mmq_out = kg::MoeCombine(c(), d, ids, ds, weights, sh, sg);
    }
    Run({mmq_out});
    const std::vector<float> mmq = Download(mmq_out);

    // The CUTLASS path over the converted slab.
    ToCutlass();
    ggml_tensor* experts =
        ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(stride_), kExperts);
    TensorArena::Bind(experts, slab_);
    const moe::ExpertLayout l{.ffn = kFfn, .width = kWidth};
    ggml_tensor* route = kg::MoeRoute(c(), ids, kExperts);
    ggml_tensor* a1 = kg::MoeQuantize(c(), x, route);
    ggml_tensor* d1 = kg::MoeGemm(c(), a1, route, experts, 2 * kFfn,
                                  moe::ExpertLayout::gate_up_codes(), l.gate_up_scales());
    ggml_tensor* a2 = kg::MoeGluQuantize(c(), d1, a1, route, gs, us);
    ggml_tensor* d2 = kg::MoeGemm(c(), a2, route, experts, kWidth, l.down_codes(), l.down_scales());
    ggml_tensor* out = kg::MoeCombineSorted(c(), d2, a2, route, ds, weights, sh, sg);
    Run({out});
    const std::vector<float> got = Download(out);

    // The routing: every slot's row holds its token and expert, rows in
    // token order within an expert.
    const moe::RouteLayout rl{.experts = kExperts,
                              .slots = kUsed * t,
                              .chunks = (t + moe::kRouteChunk - 1) / moe::kRouteChunk};
    const auto ri = Download<std::int32_t>(route);
    const std::int32_t* offsets = ri.data() + moe::RouteLayout::offsets();
    const std::int32_t* position = ri.data() + rl.position();
    const std::int32_t* token = ri.data() + rl.token();
    const std::int32_t* expert = ri.data() + rl.expert();
    EXPECT_EQ(offsets[kExperts], kUsed * t);
    for (std::int64_t s = 0; s < kUsed * t; ++s) {
      const std::int32_t p = position[s];
      ASSERT_GE(p, 0);
      EXPECT_EQ(token[p], s / kUsed);
      EXPECT_EQ(expert[p], routes[static_cast<std::size_t>(s)]);
      EXPECT_GE(p, offsets[expert[p]]);
      EXPECT_LT(p, offsets[expert[p] + 1]);
      if (p > offsets[expert[p]]) {
        EXPECT_LT(token[p - 1], token[p]);
      }
    }

    // The gate/up GEMM against the FP64 product of its quantized inputs.
    const moe::QuantLayout q1{
        .k = kWidth, .slots = static_cast<std::uint64_t>(kUsed * t), .experts = kExperts};
    const auto a1_bytes = Download<std::uint8_t>(a1);
    const auto d1_bits = Download<std::uint16_t>(d1);
    const std::int32_t* scale_rows = ri.data() + rl.scale_rows();
    double worst = 0.0;
    for (std::int64_t r = 0; r < kUsed * t; r += 37) {
      const std::int32_t e = expert[r];
      std::vector<double> xq(kWidth);
      const auto srow = static_cast<std::uint64_t>(scale_rows[e] + (r - offsets[e]));
      for (std::int64_t i = 0; i < kWidth; ++i) {
        const std::uint8_t byte = a1_bytes[moe::QuantLayout::codes() +
                                           static_cast<std::uint64_t>((r * kWidth / 2) + (i / 2))];
        const auto code = static_cast<std::uint8_t>(i % 2 == 0 ? byte & 15 : byte >> 4);
        xq[static_cast<std::size_t>(i)] =
            E2m1(code) *
            E4m3(a1_bytes[q1.scales() +
                          moe::SfOffset(srow, static_cast<std::uint64_t>(i / 16), kWidth / 16)]);
      }
      for (std::int64_t n = 0; n < 2 * kFfn; n += 11) {
        const Weights& w = n < kFfn ? gate_[U(e)] : up_[U(e)];
        double sum = 0.0;
        double magnitude = 0.0;
        for (std::int64_t i = 0; i < kWidth; ++i) {
          const double term = xq[static_cast<std::size_t>(i)] * w.At(n % kFfn, i);
          sum += term;
          magnitude += std::abs(term);
        }
        const double gotv = static_cast<double>(std::bit_cast<float>(
            std::uint32_t{d1_bits[static_cast<std::size_t>((r * 2 * kFfn) + n)]} << 16U));
        ASSERT_TRUE(std::isfinite(gotv) && std::isfinite(sum))
            << what << " non-finite at r=" << r << " n=" << n;
        const double error = std::abs(gotv - sum) / ((std::abs(sum) * 0x1p-8) + (magnitude * 1e-6));
        ASSERT_TRUE(std::isfinite(error)) << what << " non-finite error at r=" << r << " n=" << n;
        worst = std::max(worst, error);
      }
    }
    EXPECT_LE(worst, 1.0) << what << ": the GEMM beyond BF16 rounding of its exact product";

    // Against GGML's product (every token) and the FP64 reference (up to
    // four tokens). At <=8 rows GGML uses Q8 MMVQ rather than FP4 MMQ, so
    // only the wider shapes share the MMQ comparison bounds below.
    const auto checked = std::min<std::int64_t>(4, t);
    std::vector<double> ref(static_cast<std::size_t>(kWidth * checked));
    for (std::int64_t r = 0; r < checked; ++r) {
      std::vector<double> total(kWidth, 0.0);
      for (std::int64_t j = 0; j < kUsed; ++j) {
        const auto e = static_cast<std::size_t>(routes[static_cast<std::size_t>((r * kUsed) + j)]);
        std::vector<double> act(kFfn);
        for (std::int64_t n = 0; n < kFfn; ++n) {
          double g = 0.0;
          double u = 0.0;
          for (std::int64_t i = 0; i < kWidth; ++i) {
            const double xi = x_h[static_cast<std::size_t>((r * kWidth) + i)];
            g += gate_[e].At(n, i) * xi;
            u += up_[e].At(n, i) * xi;
          }
          g *= gs_h[e];
          u *= us_h[e];
          act[static_cast<std::size_t>(n)] = g / (1.0 + std::exp(-g)) * u;
        }
        for (std::int64_t n = 0; n < kWidth; ++n) {
          double d = 0.0;
          for (std::int64_t i = 0; i < kFfn; ++i) {
            d += down_[e].At(n, i) * act[static_cast<std::size_t>(i)];
          }
          total[static_cast<std::size_t>(n)] +=
              d * ds_h[e] * w_h[static_cast<std::size_t>((r * kUsed) + j)];
        }
      }
      const double gate =
          1.0 / (1.0 + std::exp(-static_cast<double>(sg_h[static_cast<std::size_t>(r)])));
      for (std::int64_t n = 0; n < kWidth; ++n) {
        const auto at = static_cast<std::size_t>((r * kWidth) + n);
        ref[at] = total[static_cast<std::size_t>(n)] + (sh_h[at] * gate);
      }
    }
    std::vector<double> mmq_d(mmq.begin(), mmq.end());
    const double against_mmq = Nmse(got, mmq_d);
    const std::vector<float> got_first(got.begin(), got.begin() + (kWidth * checked));
    const std::vector<float> mmq_first(mmq.begin(), mmq.begin() + (kWidth * checked));
    const double against_ref = Nmse(got_first, ref);
    const double mmq_against_ref = Nmse(mmq_first, ref);
    std::cout << what << ": NMSE " << against_mmq << " against MMQ, " << against_ref
              << " against FP64 (MMQ's " << mmq_against_ref << ")\n";
    if (t > 8) {
      EXPECT_LE(against_mmq, kAgainstMmq) << what;
      EXPECT_LE(against_ref, 1.05 * mmq_against_ref) << what;
    }
    EXPECT_LE(against_ref, 3e-2) << what;
    EXPECT_TRUE(std::ranges::all_of(got, [](float v) { return std::isfinite(v); })) << what;
    // Back to GGML's layout for the next shape.
    RestoreGgml();
  }
}

// Decode's vector products against the FP64 product, and a NaN for an id
// outside the experts.
TEST_F(Qwen38MoeTest, TheVectorProductsMatchTheReference) {
  ToCutlass();
  ggml_tensor* experts =
      ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(stride_), kExperts);
  TensorArena::Bind(experts, slab_);
  const moe::ExpertLayout l{.ffn = kFfn, .width = kWidth};
  for (const std::int64_t t : {1, 3, 8}) {
    const std::string what = "gemv t " + std::to_string(t);
    const auto x_h = Normal(21 + t, static_cast<std::size_t>(kWidth * t), 1.0f);
    const auto act_h = Normal(22 + t, static_cast<std::size_t>(kFfn * kUsed * t), 1.0f);
    auto routes = Routes(t, 23 + t);
    routes[1] = kExperts;  // outside
    ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 1, t), x_h);
    ggml_tensor* act = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFfn, kUsed, t), act_h);
    ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, t), routes);
    std::vector<float> gs_h(kExperts);
    std::vector<float> us_h(kExperts);
    for (std::int64_t e = 0; e < kExperts; ++e) {
      gs_h[static_cast<std::size_t>(e)] = 0.9f + (0.01f * static_cast<float>(e));
      us_h[static_cast<std::size_t>(e)] = 1.1f - (0.01f * static_cast<float>(e));
    }
    ggml_tensor* gs = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), gs_h);
    ggml_tensor* us = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), us_h);
    ggml_tensor* gate = kg::MoeGemv(c(), experts, x, ids, kFfn, 0, 2 * kFfn,
                                    moe::ExpertLayout::gate_up_codes(), l.gate_up_scales());
    ggml_tensor* up = kg::MoeGemv(c(), experts, x, ids, kFfn, kFfn, 2 * kFfn,
                                  moe::ExpertLayout::gate_up_codes(), l.gate_up_scales());
    ggml_tensor* glu = kg::MoeGlu(c(), gate, up, ids, gs, us);
    ggml_tensor* swiglu = kg::MoeGemvSwiglu(c(), experts, x, ids, kFfn, gs, us,
                                            moe::ExpertLayout::gate_up_codes(), l.gate_up_scales());
    ggml_tensor* down =
        kg::MoeGemv(c(), experts, act, ids, kWidth, 0, kWidth, l.down_codes(), l.down_scales());
    Run({glu, swiglu, down});
    const auto got_up = Download(up);
    const auto got_down = Download(down);
    // The SwiGLU form is the two products and llmp.moe.glu, bit for bit
    // (NaN where the id is outside).
    const auto got_glu = Download(glu);
    const auto got_swiglu = Download(swiglu);
    ASSERT_EQ(got_glu.size(), got_swiglu.size());
    for (std::size_t i = 0; i < got_glu.size(); ++i) {
      ASSERT_TRUE(std::bit_cast<std::uint32_t>(got_glu[i]) ==
                      std::bit_cast<std::uint32_t>(got_swiglu[i]) ||
                  (std::isnan(got_glu[i]) && std::isnan(got_swiglu[i])))
          << what << " at " << i;
    }
    std::vector<float> finite_up;
    std::vector<double> want_up;
    std::vector<float> finite_down;
    std::vector<double> want_down;
    for (std::int64_t r = 0; r < t; ++r) {
      for (std::int64_t j = 0; j < kUsed; ++j) {
        const std::int32_t e = routes[static_cast<std::size_t>((r * kUsed) + j)];
        const auto slot = static_cast<std::size_t>((r * kUsed) + j);
        if (e >= kExperts) {
          EXPECT_TRUE(std::isnan(got_up[slot * kFfn])) << what;
          EXPECT_TRUE(std::isnan(got_down[slot * kWidth])) << what;
          continue;
        }
        for (std::int64_t n = 0; n < kFfn; ++n) {
          double sum = 0.0;
          for (std::int64_t i = 0; i < kWidth; ++i) {
            sum += up_[U(e)].At(n, i) * x_h[static_cast<std::size_t>((r * kWidth) + i)];
          }
          finite_up.push_back(got_up[(slot * kFfn) + static_cast<std::size_t>(n)]);
          want_up.push_back(sum);
        }
        for (std::int64_t n = 0; n < kWidth; n += 3) {
          double sum = 0.0;
          for (std::int64_t i = 0; i < kFfn; ++i) {
            sum += down_[U(e)].At(n, i) * act_h[(slot * kFfn) + static_cast<std::size_t>(i)];
          }
          finite_down.push_back(got_down[(slot * kWidth) + static_cast<std::size_t>(n)]);
          want_down.push_back(sum);
        }
      }
    }
    EXPECT_LE(Nmse(finite_up, want_up), kGemvNmse) << what;
    EXPECT_LE(Nmse(finite_down, want_down), kGemvNmse) << what;
    std::cout << what << ": NMSE " << Nmse(finite_up, want_up) << " (up), "
              << Nmse(finite_down, want_down) << " (down) against FP64\n";
  }
}

// Several tokens' vector products in one launch (a speculative verify's
// rows, docs/experiments/qwen38-mtp/): each slot's outputs are the
// one-token launch's bit for bit (NaN where its id is outside the experts).
TEST_F(Qwen38MoeTest, SeveralTokensGetEachTokensOwnProducts) {
  ToCutlass();
  ggml_tensor* experts =
      ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(stride_), kExperts);
  TensorArena::Bind(experts, slab_);
  const moe::ExpertLayout l{.ffn = kFfn, .width = kWidth};
  std::vector<float> gs_h(kExperts);
  std::vector<float> us_h(kExperts);
  for (std::int64_t e = 0; e < kExperts; ++e) {
    gs_h[static_cast<std::size_t>(e)] = 0.9f + (0.01f * static_cast<float>(e));
    us_h[static_cast<std::size_t>(e)] = 1.1f - (0.01f * static_cast<float>(e));
  }
  ggml_tensor* gs = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), gs_h);
  ggml_tensor* us = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), us_h);
  const auto same = [](float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b) ||
           (std::isnan(a) && std::isnan(b));
  };
  for (const std::int64_t t : {2, 4, 8}) {
    const std::string what = "gemv t " + std::to_string(t);
    const auto x_h = Normal(41 + t, static_cast<std::size_t>(kWidth * t), 1.0f);
    const auto act_h = Normal(42 + t, static_cast<std::size_t>(kFfn * kUsed * t), 1.0f);
    auto routes = Routes(t, 43 + t);
    routes[static_cast<std::size_t>(kUsed + 2)] = kExperts;  // outside, in the second token
    ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 1, t), x_h);
    ggml_tensor* act = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFfn, kUsed, t), act_h);
    ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, t), routes);
    std::vector<ggml_tensor*> outputs = {
        kg::MoeGemvSwiglu(c(), experts, x, ids, kFfn, gs, us, moe::ExpertLayout::gate_up_codes(),
                          l.gate_up_scales()),
        kg::MoeGemv(c(), experts, act, ids, kWidth, 0, kWidth, l.down_codes(), l.down_scales())};
    for (std::int64_t r = 0; r < t; ++r) {
      const auto at = [&](const std::vector<float>& v, std::int64_t per) {
        return std::vector<float>(v.begin() + (r * per), v.begin() + ((r + 1) * per));
      };
      ggml_tensor* x1 = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 1, 1), at(x_h, kWidth));
      ggml_tensor* act1 =
          Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFfn, kUsed, 1), at(act_h, kFfn * kUsed));
      const std::vector<std::int32_t> ids1_h(routes.begin() + (r * kUsed),
                                             routes.begin() + ((r + 1) * kUsed));
      ggml_tensor* ids1 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, 1), ids1_h);
      outputs.push_back(kg::MoeGemvSwiglu(c(), experts, x1, ids1, kFfn, gs, us,
                                          moe::ExpertLayout::gate_up_codes(), l.gate_up_scales()));
      outputs.push_back(kg::MoeGemv(c(), experts, act1, ids1, kWidth, 0, kWidth, l.down_codes(),
                                    l.down_scales()));
    }
    Run(outputs);
    const auto whole_glu = Download(outputs[0]);
    const auto whole_down = Download(outputs[1]);
    for (std::int64_t r = 0; r < t; ++r) {
      const auto glu = Download(outputs[static_cast<std::size_t>(2 + (2 * r))]);
      const auto down = Download(outputs[static_cast<std::size_t>(3 + (2 * r))]);
      const auto glu_at = static_cast<std::size_t>(r * kUsed * kFfn);
      const auto down_at = static_cast<std::size_t>(r * kUsed * kWidth);
      for (std::size_t i = 0; i < glu.size(); ++i) {
        ASSERT_TRUE(same(whole_glu[glu_at + i], glu[i])) << what << ", token " << r << " at " << i;
      }
      for (std::size_t i = 0; i < down.size(); ++i) {
        ASSERT_TRUE(same(whole_down[down_at + i], down[i]))
            << what << ", token " << r << " at " << i;
      }
    }
    EXPECT_TRUE(std::isnan(whole_glu[static_cast<std::size_t>((kUsed + 2) * kFfn)])) << what;
  }
}

// A Qwen3.8 wave's routed products join up to four requests' verify rows:
// past four tokens the expert-major kernel
// reads each chosen expert's rows once for every slot that chose it. Each
// slot's outputs are the per-slot kernel's (at most four tokens a launch)
// bit for bit: the SwiGLU form; the plain form over part of the up rows,
// from an unaligned first row, at an output count that leaves the last
// tile short; and the down projection over each slot's own input at
// another such count. The routes repeat an expert within each token (more
// than eight slots on it: several leading blocks, across the scan's
// 32-slot steps) and hold ids outside the experts (NaN, each slot alone).
TEST_F(Qwen38MoeTest, ExpertMajorProductsMatchTheirPerSlotProducts) {
  ToCutlass();
  ggml_tensor* experts =
      ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(stride_), kExperts);
  TensorArena::Bind(experts, slab_);
  const moe::ExpertLayout l{.ffn = kFfn, .width = kWidth};
  std::vector<float> gs_h(kExperts);
  std::vector<float> us_h(kExperts);
  for (std::int64_t e = 0; e < kExperts; ++e) {
    gs_h[static_cast<std::size_t>(e)] = 0.9f + (0.01f * static_cast<float>(e));
    us_h[static_cast<std::size_t>(e)] = 1.1f - (0.01f * static_cast<float>(e));
  }
  ggml_tensor* gs = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), gs_h);
  ggml_tensor* us = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), us_h);
  const auto same = [](float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b) ||
           (std::isnan(a) && std::isnan(b));
  };
  constexpr std::int64_t kUpRow0 = kFfn + 24;
  constexpr std::int64_t kUpRows = kFfn - 40;      // 600: the last 64-row tile is short
  constexpr std::int64_t kDownRows = kWidth - 60;  // 2,500: likewise
  constexpr std::int64_t kChunk = 4;               // the per-slot kernel's tokens
  const auto build = [&](ggml_tensor* x, ggml_tensor* act, ggml_tensor* ids) {
    return std::array<ggml_tensor*, 3>{
        kg::MoeGemvSwiglu(c(), experts, x, ids, kFfn, gs, us, moe::ExpertLayout::gate_up_codes(),
                          l.gate_up_scales()),
        kg::MoeGemv(c(), experts, x, ids, kUpRows, kUpRow0, 2 * kFfn,
                    moe::ExpertLayout::gate_up_codes(), l.gate_up_scales()),
        kg::MoeGemv(c(), experts, act, ids, kDownRows, 0, kWidth, l.down_codes(), l.down_scales())};
  };
  // The per-slot form forced for the parts (17: never expert-major), the
  // expert-major form for the whole wave (2: from 2 tokens; F7e's policy
  // also takes it below 5 tokens when the routings share enough reads).
  struct Restore {
    ~Restore() { kg::SetMoeGemvMajorTokensOverride(0); }
  } restore;
  for (const std::int64_t t : {2, 3, 4, 5, 8, 12, 16}) {
    const std::string what = "tokens " + std::to_string(t);
    const auto x_h = Normal(61 + t, static_cast<std::size_t>(kWidth * t), 1.0f);
    const auto act_h = Normal(62 + t, static_cast<std::size_t>(kFfn * kUsed * t), 1.0f);
    auto routes = Routes(t, 63 + t);
    for (std::int64_t r = 0; r < t; ++r) {
      // Expert 5 twice in every token: at least 2t slots on it.
      routes[static_cast<std::size_t>(r * kUsed)] = 5;
      routes[static_cast<std::size_t>((r * kUsed) + 6)] = 5;
    }
    // Inside the wave's t · kUsed slots (at 2 tokens, 18).
    const std::int64_t second = std::min((2 * kUsed) + 4, (t * kUsed) - 2);
    const std::vector<std::size_t> outside = {static_cast<std::size_t>(kUsed + 3),
                                              static_cast<std::size_t>(second),
                                              static_cast<std::size_t>((t * kUsed) - 1)};
    routes[outside[0]] = kExperts;
    routes[outside[1]] = -1;
    routes[outside[2]] = kExperts;
    ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 1, t), x_h);
    ggml_tensor* act = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFfn, kUsed, t), act_h);
    ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, t), routes);
    const auto whole = build(x, act, ids);
    kg::SetMoeGemvMajorTokensOverride(2);
    Run(std::vector<ggml_tensor*>(whole.begin(), whole.end()));
    std::vector<ggml_tensor*> outputs(whole.begin(), whole.end());
    for (std::int64_t first = 0; first < t; first += kChunk) {
      const std::int64_t n = std::min(kChunk, t - first);
      const auto slice = [&](const auto& v, std::int64_t per) {
        using T = std::decay_t<decltype(v)>::value_type;
        return std::vector<T>(v.begin() + (first * per), v.begin() + ((first + n) * per));
      };
      const auto part = build(
          Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 1, n), slice(x_h, kWidth)),
          Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFfn, kUsed, n), slice(act_h, kFfn * kUsed)),
          Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, n), slice(routes, kUsed)));
      outputs.insert(outputs.end(), part.begin(), part.end());
    }
    kg::SetMoeGemvMajorTokensOverride(17);
    Run(std::vector<ggml_tensor*>(outputs.begin() + static_cast<std::ptrdiff_t>(whole.size()),
                                  outputs.end()));
    for (std::size_t form = 0; form < whole.size(); ++form) {
      const auto got = Download(whole[form]);
      const auto per_slot = static_cast<std::size_t>(whole[form]->ne[0]);
      std::vector<float> want;
      for (std::size_t i = whole.size() + form; i < outputs.size(); i += whole.size()) {
        const auto part = Download(outputs[i]);
        want.insert(want.end(), part.begin(), part.end());
      }
      ASSERT_EQ(got.size(), want.size()) << what;
      ASSERT_EQ(got.size(), per_slot * static_cast<std::size_t>(kUsed * t)) << what;
      for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_TRUE(same(got[i], want[i]))
            << what << ", form " << form << ", slot " << (i / per_slot) << ", output "
            << (i % per_slot) << ": " << got[i] << " vs " << want[i];
      }
      for (const std::size_t slot : outside) {
        EXPECT_TRUE(std::isnan(got[slot * per_slot])) << what << ", form " << form;
        EXPECT_TRUE(std::isnan(got[((slot + 1) * per_slot) - 1])) << what << ", form " << form;
      }
      EXPECT_TRUE(std::ranges::all_of(
          got.begin(), got.begin() + static_cast<std::ptrdiff_t>(outside[0] * per_slot),
          [](float v) { return std::isfinite(v); }))
          << what << ", form " << form;
    }
  }
}

// Default policy (no override) at T = 1, 2, 4, 6 with explicit m_count = 1, 2,
// and 3+ shared experts across tokens: every slot's SwiGLU and plain down
// outputs are memcmp == 0 bit-exact against T = 1 per-slot Gemv.
TEST_F(Qwen38MoeTest, SharedExpertCountsMatchSingleTokenBitExact) {
  ToCutlass();
  ggml_tensor* experts =
      ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(stride_), kExperts);
  TensorArena::Bind(experts, slab_);
  const moe::ExpertLayout l{.ffn = kFfn, .width = kWidth};
  std::vector<float> gs_h(kExperts);
  std::vector<float> us_h(kExperts);
  for (std::int64_t e = 0; e < kExperts; ++e) {
    gs_h[static_cast<std::size_t>(e)] = 0.9f + (0.01f * static_cast<float>(e));
    us_h[static_cast<std::size_t>(e)] = 1.1f - (0.01f * static_cast<float>(e));
  }
  ggml_tensor* gs = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), gs_h);
  ggml_tensor* us = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), us_h);
  for (const std::int64_t t : {1, 2, 4, 6}) {
    const std::string what = "shared_counts t " + std::to_string(t);
    const auto x_h = Normal(81 + t, static_cast<std::size_t>(kWidth * t), 1.0f);
    const auto act_h = Normal(82 + t, static_cast<std::size_t>(kFfn * kUsed * t), 1.0f);
    // Construct routes with unique (m_count=1), paired (m_count=2), and
    // 3+-way shared experts across tokens (all valid, distinct per token).
    std::vector<std::int32_t> routes(static_cast<std::size_t>(kUsed * t));
    for (std::int64_t r = 0; r < t; ++r) {
      for (std::int64_t j = 0; j < kUsed; ++j) {
        std::int32_t e = static_cast<std::int32_t>((3 + (r * kUsed) + j) % kExperts);
        if (j == 0) {
          e = 0;  // shared by all t tokens (m_count == t: 1, 2, 4, 6)
        } else if (j == 1 && r < 2) {
          e = 1;  // shared by tokens 0 and 1 (m_count == min(t, 2))
        } else if (j == 2 && r < 3) {
          e = 2;  // shared by tokens 0, 1, 2 (m_count == min(t, 3))
        } else if (e <= 2) {
          e = static_cast<std::int32_t>(3 + j);
        }
        routes[static_cast<std::size_t>((r * kUsed) + j)] = e;
      }
    }
    ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 1, t), x_h);
    ggml_tensor* act = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFfn, kUsed, t), act_h);
    ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, t), routes);
    std::vector<ggml_tensor*> outputs = {
        kg::MoeGemvSwiglu(c(), experts, x, ids, kFfn, gs, us, moe::ExpertLayout::gate_up_codes(),
                          l.gate_up_scales()),
        kg::MoeGemv(c(), experts, act, ids, kWidth, 0, kWidth, l.down_codes(), l.down_scales())};
    for (std::int64_t r = 0; r < t; ++r) {
      const auto at = [&](const std::vector<float>& v, std::int64_t per) {
        return std::vector<float>(v.begin() + (r * per), v.begin() + ((r + 1) * per));
      };
      ggml_tensor* x1 = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 1, 1), at(x_h, kWidth));
      ggml_tensor* act1 =
          Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFfn, kUsed, 1), at(act_h, kFfn * kUsed));
      const std::vector<std::int32_t> ids1_h(routes.begin() + (r * kUsed),
                                             routes.begin() + ((r + 1) * kUsed));
      ggml_tensor* ids1 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, 1), ids1_h);
      outputs.push_back(kg::MoeGemvSwiglu(c(), experts, x1, ids1, kFfn, gs, us,
                                          moe::ExpertLayout::gate_up_codes(), l.gate_up_scales()));
      outputs.push_back(kg::MoeGemv(c(), experts, act1, ids1, kWidth, 0, kWidth, l.down_codes(),
                                    l.down_scales()));
    }
    Run(outputs);
    const auto whole_glu = Download(outputs[0]);
    const auto whole_down = Download(outputs[1]);
    for (std::int64_t r = 0; r < t; ++r) {
      const auto glu = Download(outputs[static_cast<std::size_t>(2 + (2 * r))]);
      const auto down = Download(outputs[static_cast<std::size_t>(3 + (2 * r))]);
      const auto glu_at = static_cast<std::size_t>(r * kUsed * kFfn);
      const auto down_at = static_cast<std::size_t>(r * kUsed * kWidth);
      ASSERT_EQ(std::memcmp(whole_glu.data() + glu_at, glu.data(), glu.size() * sizeof(float)), 0)
          << what << ", glu token " << r;
      ASSERT_EQ(std::memcmp(whole_down.data() + down_at, down.data(), down.size() * sizeof(float)),
                0)
          << what << ", down token " << r;
    }
  }
}

// Input-scaled routing (components/moe.cc EmitExperts' scale_expert_input:
// each slot's input times its weight, the slots summed unweighted) with an
// ungated shared expert (its product added as it is), the form
// fused.moe_experts takes with scale_input and no gate logit: the kernels
// scale each slot's gate and up products by its weight instead (both
// activation quantizations are scale-invariant per row). Against the FP64
// reference of the component's arithmetic, with this kernel's bounds: the
// prefill path within kAgainstMmq of GGML's MMQ path over the slots' own
// scaled inputs (t > 8) and no further from FP64 than it (5%, and 3e-2);
// decode's vector products (1 to 16 tokens, the per-slot and expert-major
// forms) within kGemvNmse of FP64, and with unit weights the unweighted
// SwiGLU form bit for bit.
TEST_F(Qwen38MoeTest, InputScaledRoutingWithAnUngatedSharedExpertMatchesTheReference) {
  std::vector<float> gs_h(kExperts);
  std::vector<float> us_h(kExperts);
  std::vector<float> ds_h(kExperts);
  for (std::int64_t e = 0; e < kExperts; ++e) {
    gs_h[U(e)] = 0.9f + (0.01f * static_cast<float>(e));
    us_h[U(e)] = gs_h[U(e)];  // one vector tied to gate and up
    ds_h[U(e)] = 0.7f + (0.02f * static_cast<float>(e));
  }
  ggml_tensor* gs = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), gs_h);
  ggml_tensor* us = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), us_h);
  ggml_tensor* ds = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), ds_h);
  const moe::ExpertLayout l{.ffn = kFfn, .width = kWidth};
  // The FP64 reference of the component's arithmetic for token r.
  const auto reference = [&](const std::vector<float>& x_h, const std::vector<std::int32_t>& routes,
                             const std::vector<float>& w_h, const std::vector<float>& sh_h,
                             std::int64_t r, std::vector<double>& out) {
    std::vector<double> total(kWidth, 0.0);
    for (std::int64_t j = 0; j < kUsed; ++j) {
      const auto slot = static_cast<std::size_t>((r * kUsed) + j);
      const auto e = static_cast<std::size_t>(routes[slot]);
      const double w = w_h[slot];
      std::vector<double> act(kFfn);
      for (std::int64_t n = 0; n < kFfn; ++n) {
        double g = 0.0;
        double u = 0.0;
        for (std::int64_t i = 0; i < kWidth; ++i) {
          const double xi =
              w * static_cast<double>(x_h[static_cast<std::size_t>((r * kWidth) + i)]);
          g += gate_[e].At(n, i) * xi;
          u += up_[e].At(n, i) * xi;
        }
        g *= gs_h[e];
        u *= us_h[e];
        act[static_cast<std::size_t>(n)] = g / (1.0 + std::exp(-g)) * u;
      }
      for (std::int64_t n = 0; n < kWidth; ++n) {
        double d = 0.0;
        for (std::int64_t i = 0; i < kFfn; ++i) {
          d += down_[e].At(n, i) * act[static_cast<std::size_t>(i)];
        }
        total[static_cast<std::size_t>(n)] += d * ds_h[e];
      }
    }
    for (std::int64_t n = 0; n < kWidth; ++n) {
      const auto at = static_cast<std::size_t>((r * kWidth) + n);
      out.push_back(total[static_cast<std::size_t>(n)] + sh_h[at]);
    }
  };
  const auto inputs = [&](std::int64_t t, std::int64_t seed) {
    struct Inputs {
      std::vector<float> x, w, sh;
      std::vector<std::int32_t> routes;
    } in;
    in.x = Normal(seed, static_cast<std::size_t>(kWidth * t), 1.0f);
    in.routes = Routes(t, seed + 1);
    in.w.resize(static_cast<std::size_t>(kUsed * t));
    for (std::size_t i = 0; i < in.w.size(); ++i) {
      in.w[i] = 0.2f + (0.07f * static_cast<float>(i % 11));  // sigmoid-like, 0.2 to 0.9
    }
    in.sh = Normal(seed + 2, static_cast<std::size_t>(kWidth * t), 0.2f);
    return in;
  };

  // Prefill: the grouped GEMMs.
  if (!BlockScaledMmaDevice() || !moe::GroupedGemmAvailable()) {
    std::cout << "no block-scaled MMA or its SASS (BlockScaledMmaRuns): the prefill half skipped\n";
  } else {
    for (const std::int64_t t : {17, 37, 300}) {
      const std::string what = "input-scaled grouped t " + std::to_string(t);
      const auto in = inputs(t, 41 + t);
      ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, t), in.x);
      ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, t), in.routes);
      ggml_tensor* weights = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kUsed, t), in.w);
      ggml_tensor* sh = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, t), in.sh);
      // GGML's MMQ path over each slot's scaled input (W4A4, as the
      // existing prefill test's comparator), an unweighted, ungated sum.
      std::vector<float> xs_h(static_cast<std::size_t>(kWidth * kUsed * t));
      for (std::int64_t r = 0; r < t; ++r) {
        for (std::int64_t j = 0; j < kUsed; ++j) {
          const float w = in.w[static_cast<std::size_t>((r * kUsed) + j)];
          for (std::int64_t i = 0; i < kWidth; ++i) {
            xs_h[static_cast<std::size_t>((((r * kUsed) + j) * kWidth) + i)] =
                w * in.x[static_cast<std::size_t>((r * kWidth) + i)];
          }
        }
      }
      ggml_tensor* xs = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, kUsed, t), xs_h);
      ggml_tensor* mmq_out = nullptr;
      {
        const auto slice3 = [&](std::uint64_t offset, std::int64_t k, std::int64_t n) {
          ggml_tensor* w3 = ggml_new_tensor_3d(c(), GGML_TYPE_NVFP4, k, n, kExperts);
          w3->nb[2] = stride_;
          w3->nb[3] = stride_ * kExperts;
          TensorArena::Bind(w3, slab_ + offset);
          kg::MarkRowPaddingReadable(w3);
          return w3;
        };
        const auto w4a4 = [](ggml_tensor* product) {
          EXPECT_TRUE(ggml_prec_set_src(product, GGML_PREC_Q4, 1));
          return product;
        };
        ggml_tensor* g = w4a4(ggml_mul_mat_id(c(), slice3(0, kWidth, kFfn), xs, ids));
        ggml_tensor* u = w4a4(ggml_mul_mat_id(c(), slice3(slice_, kWidth, kFfn), xs, ids));
        ggml_tensor* act = kg::MoeGlu(c(), g, u, ids, gs, us);
        ggml_tensor* d = w4a4(ggml_mul_mat_id(c(), slice3(2 * slice_, kFfn, kWidth), act, ids));
        mmq_out = kg::MoeCombine(c(), d, ids, ds, nullptr, sh, nullptr);
      }
      Run({mmq_out});
      const std::vector<float> mmq = Download(mmq_out);

      ToCutlass();
      ggml_tensor* experts =
          ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(stride_), kExperts);
      TensorArena::Bind(experts, slab_);
      ggml_tensor* route = kg::MoeRoute(c(), ids, kExperts);
      ggml_tensor* a1 = kg::MoeQuantize(c(), x, route);
      ggml_tensor* d1 = kg::MoeGemm(c(), a1, route, experts, 2 * kFfn,
                                    moe::ExpertLayout::gate_up_codes(), l.gate_up_scales());
      ggml_tensor* a2 = kg::MoeGluQuantize(c(), d1, a1, route, gs, us, weights);
      ggml_tensor* d2 =
          kg::MoeGemm(c(), a2, route, experts, kWidth, l.down_codes(), l.down_scales());
      ggml_tensor* out = kg::MoeCombineSorted(c(), d2, a2, route, ds, nullptr, sh, nullptr);
      Run({out});
      const std::vector<float> got = Download(out);

      const auto checked = std::min<std::int64_t>(4, t);
      std::vector<double> ref;
      for (std::int64_t r = 0; r < checked; ++r) reference(in.x, in.routes, in.w, in.sh, r, ref);
      const double against_mmq = Nmse(got, std::vector<double>(mmq.begin(), mmq.end()));
      const std::vector<float> got_first(got.begin(), got.begin() + (kWidth * checked));
      const std::vector<float> mmq_first(mmq.begin(), mmq.begin() + (kWidth * checked));
      const double against_ref = Nmse(got_first, ref);
      const double mmq_against_ref = Nmse(mmq_first, ref);
      std::cout << what << ": NMSE " << against_mmq << " against MMQ, " << against_ref
                << " against FP64 (MMQ's " << mmq_against_ref << ")\n";
      EXPECT_LE(against_mmq, kAgainstMmq) << what;
      EXPECT_LE(against_ref, 1.05 * mmq_against_ref) << what;
      EXPECT_LE(against_ref, 3e-2) << what;
      EXPECT_TRUE(std::ranges::all_of(got, [](float v) { return std::isfinite(v); })) << what;
      RestoreGgml();
    }
  }

  // Decode: the vector products.
  ToCutlass();
  ggml_tensor* experts =
      ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(stride_), kExperts);
  TensorArena::Bind(experts, slab_);
  for (const std::int64_t t : {1, 3, 8, 16}) {
    const std::string what = "input-scaled gemv t " + std::to_string(t);
    const auto in = inputs(t, 61 + t);
    ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 1, t), in.x);
    ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, t), in.routes);
    ggml_tensor* weights = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kUsed, t), in.w);
    ggml_tensor* ones = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kUsed, t),
                             std::vector<float>(static_cast<std::size_t>(kUsed * t), 1.0f));
    ggml_tensor* sh = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, t), in.sh);
    ggml_tensor* act =
        kg::MoeGemvSwiglu(c(), experts, x, ids, kFfn, gs, us, moe::ExpertLayout::gate_up_codes(),
                          l.gate_up_scales(), weights);
    ggml_tensor* down =
        kg::MoeGemv(c(), experts, act, ids, kWidth, 0, kWidth, l.down_codes(), l.down_scales());
    ggml_tensor* out = kg::MoeCombine(c(), down, ids, ds, nullptr, sh, nullptr);
    ggml_tensor* plain = kg::MoeGemvSwiglu(c(), experts, x, ids, kFfn, gs, us,
                                           moe::ExpertLayout::gate_up_codes(), l.gate_up_scales());
    ggml_tensor* unit =
        kg::MoeGemvSwiglu(c(), experts, x, ids, kFfn, gs, us, moe::ExpertLayout::gate_up_codes(),
                          l.gate_up_scales(), ones);
    Run({out, plain, unit});
    const auto got = Download(out);
    const auto got_plain = Download(plain);
    const auto got_unit = Download(unit);
    ASSERT_EQ(got_plain.size(), got_unit.size());
    for (std::size_t i = 0; i < got_plain.size(); ++i) {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(got_plain[i]),
                std::bit_cast<std::uint32_t>(got_unit[i]))
          << what << " at " << i;
    }
    std::vector<double> ref;
    for (std::int64_t r = 0; r < t; ++r) reference(in.x, in.routes, in.w, in.sh, r, ref);
    const double against_ref = Nmse(got, ref);
    std::cout << what << ": NMSE " << against_ref << " against FP64\n";
    EXPECT_LE(against_ref, kGemvNmse) << what;
    EXPECT_TRUE(std::ranges::all_of(got, [](float v) { return std::isfinite(v); })) << what;
  }
}

// The checks refuse a slab stride short of the layout, rows that are not
// whole scale atoms, too many tokens for the vector product, and a route of
// other extents.
TEST_F(Qwen38MoeTest, TheChecksRefuseWhatTheKernelsCannotRun) {
  const moe::ExpertLayout l{.ffn = kFfn, .width = kWidth};
  const auto bytes = [&](std::int64_t stride) {
    ggml_tensor* e = ggml_new_tensor_2d(c(), GGML_TYPE_I8, stride, kExperts);
    TensorArena::Bind(e, slab_);
    return e;
  };
  ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 1, 9),
                        std::vector<float>(static_cast<std::size_t>(kWidth * 9), 1.0f));
  ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, 9),
                          std::vector<std::int32_t>(static_cast<std::size_t>(kUsed * 9), 0));
  const auto place = [&](ggml_tensor* node) {
    TensorArena::Bind(node, Allocate(ggml_nbytes(node)));
    return node;
  };
  // Up to kMoeGemvSparseMaxTokens (64) for the vector product, and not one more.
  constexpr std::int64_t kMost = kg::kMoeGemvSparseMaxTokens;
  ggml_tensor* x17 = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 1, kMost + 1),
                          std::vector<float>(static_cast<std::size_t>(kWidth * (kMost + 1)), 1.0f));
  ggml_tensor* ids17 =
      Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kMost + 1),
           std::vector<std::int32_t>(static_cast<std::size_t>(kUsed * (kMost + 1)), 0));
  ggml_tensor* x16 = ggml_view_3d(c(), x17, kWidth, 1, kMost, x17->nb[1], x17->nb[2], 0);
  ggml_tensor* ids16 = ggml_view_2d(c(), ids17, kUsed, kMost, ids17->nb[1], 0);
  ggml_tensor* x1 = ggml_view_3d(c(), x, kWidth, 1, 1, x->nb[1], x->nb[2], 0);
  ggml_tensor* ids1 = ggml_view_2d(c(), ids, kUsed, 1, ids->nb[1], 0);
  const std::vector<ggml_tensor*> views = {x16, ids16, x1, ids1};
  kg::BindViews(views);
  EXPECT_FALSE(
      kg::CheckMoeGemv(
          place(kg::MoeGemv(c(), bytes(static_cast<std::int64_t>(stride_)), x17, ids17, kFfn, 0,
                            2 * kFfn, moe::ExpertLayout::gate_up_codes(), l.gate_up_scales())))
          .has_value());
  EXPECT_TRUE(
      kg::CheckMoeGemv(
          place(kg::MoeGemv(c(), bytes(static_cast<std::int64_t>(stride_)), x16, ids16, kFfn, 0,
                            2 * kFfn, moe::ExpertLayout::gate_up_codes(), l.gate_up_scales())))
          .has_value());
  // A stride short of the layout's rows.
  EXPECT_FALSE(
      kg::CheckMoeGemv(place(kg::MoeGemv(c(), bytes(static_cast<std::int64_t>(l.gate_up_scales())),
                                         x1, ids1, kFfn, 0, 2 * kFfn,
                                         moe::ExpertLayout::gate_up_codes(), l.gate_up_scales())))
          .has_value());
  // Rows that are not whole 128-row scale atoms.
  EXPECT_FALSE(
      kg::CheckMoeGemv(place(kg::MoeGemv(c(), bytes(static_cast<std::int64_t>(stride_)), x1, ids1,
                                         kFfn, 0, (2 * kFfn) - 64,
                                         moe::ExpertLayout::gate_up_codes(), l.gate_up_scales())))
          .has_value());
  // And the one that fits.
  EXPECT_TRUE(
      kg::CheckMoeGemv(
          place(kg::MoeGemv(c(), bytes(static_cast<std::int64_t>(stride_)), x1, ids1, kFfn, 0,
                            2 * kFfn, moe::ExpertLayout::gate_up_codes(), l.gate_up_scales())))
          .has_value());
  // The SwiGLU form: scales for every expert, and not for fewer.
  ggml_tensor* scales = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts),
                             std::vector<float>(static_cast<std::size_t>(kExperts), 1.0f));
  ggml_tensor* short_scales = ggml_view_1d(c(), scales, kExperts - 1, 0);
  const std::vector<ggml_tensor*> scale_views = {short_scales};
  kg::BindViews(scale_views);
  EXPECT_TRUE(
      kg::CheckMoeGemv(place(kg::MoeGemvSwiglu(
                           c(), bytes(static_cast<std::int64_t>(stride_)), x1, ids1, kFfn, scales,
                           scales, moe::ExpertLayout::gate_up_codes(), l.gate_up_scales())))
          .has_value());
  EXPECT_FALSE(
      kg::CheckMoeGemv(place(kg::MoeGemvSwiglu(
                           c(), bytes(static_cast<std::int64_t>(stride_)), x1, ids1, kFfn, scales,
                           short_scales, moe::ExpertLayout::gate_up_codes(), l.gate_up_scales())))
          .has_value());
  // A quantization over another route's extents.
  ggml_tensor* x2 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, 9),
                         std::vector<float>(static_cast<std::size_t>(kWidth * 9), 1.0f));
  ggml_tensor* route = place(kg::MoeRoute(c(), ids, kExperts));
  ggml_tensor* short_x = ggml_view_2d(c(), x2, kWidth, 8, x2->nb[1], 0);
  const std::vector<ggml_tensor*> more = {short_x};
  kg::BindViews(more);
  EXPECT_TRUE(kg::CheckMoeQuantize(place(kg::MoeQuantize(c(), x2, route))).has_value());
  EXPECT_FALSE(kg::CheckMoeQuantize(place(kg::MoeQuantize(c(), short_x, route))).has_value());
  // A product over rows that another route of the same extents sorted.
  ggml_tensor* a = place(kg::MoeQuantize(c(), x2, route));
  ggml_tensor* other = place(kg::MoeRoute(c(), ids, kExperts));
  const auto gemm = [&](ggml_tensor* by) {
    return kg::CheckMoeGemm(
        place(kg::MoeGemm(c(), a, by, bytes(static_cast<std::int64_t>(stride_)), 2 * kFfn,
                          moe::ExpertLayout::gate_up_codes(), l.gate_up_scales())));
  };
  EXPECT_TRUE(gemm(route).has_value());
  EXPECT_FALSE(gemm(other).has_value());
}

TEST_F(Qwen38MoeTest, UngatedRelu2GemvAndGroupedGemmMatchFp64) {
  ToCutlass();
  const moe::ExpertLayout l{.ffn = kFfn, .width = kWidth};
  auto make_part = [&](std::uint64_t per_expert_bytes, std::uint64_t offset) {
    ggml_tensor* t = ggml_new_tensor_2d(c(), GGML_TYPE_I8,
                                        static_cast<std::int64_t>(per_expert_bytes), kExperts);
    t->nb[1] = stride_;
    t->nb[2] = stride_ * static_cast<std::uint64_t>(kExperts);
    t->nb[3] = t->nb[2];
    TensorArena::Bind(t, slab_ + offset);
    return t;
  };
  // Use the first kFfn rows of gate_up (gate_[e]) as ungated up_experts, and
  // down_[e] as down_experts, bound as separate strided codes & scale-atoms parts.
  ggml_tensor* up_codes = make_part(kFfn * (kWidth / 2), moe::ExpertLayout::gate_up_codes());
  ggml_tensor* up_scales = make_part(kFfn * (kWidth / 16), l.gate_up_scales());
  ggml_tensor* down_codes = make_part(kWidth * (kFfn / 2), l.down_codes());
  ggml_tensor* down_scales = make_part(kWidth * (kFfn / 16), l.down_scales());

  std::vector<float> us_h(kExperts);
  std::vector<float> ds_h(kExperts);
  for (std::int64_t e = 0; e < kExperts; ++e) {
    us_h[static_cast<std::size_t>(e)] = 0.85f + (0.02f * static_cast<float>(e));
    ds_h[static_cast<std::size_t>(e)] = 1.15f - (0.015f * static_cast<float>(e));
  }
  ggml_tensor* us = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), us_h);
  ggml_tensor* ds = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), ds_h);

  const auto fp64_ref = [&](const std::vector<float>& x_h, const std::vector<std::int32_t>& routes,
                            const std::vector<float>& w_h, std::int64_t t) {
    std::vector<double> ref(static_cast<std::size_t>(t * kWidth), 0.0);
    for (std::int64_t r = 0; r < t; ++r) {
      for (std::int64_t j = 0; j < kUsed; ++j) {
        const std::size_t slot = static_cast<std::size_t>((r * kUsed) + j);
        const std::int32_t e = routes[slot];
        std::vector<double> act(static_cast<std::size_t>(kFfn), 0.0);
        for (std::int64_t n = 0; n < kFfn; ++n) {
          double sum = 0.0;
          for (std::int64_t i = 0; i < kWidth; ++i) {
            sum += gate_[U(e)].At(n, i) * x_h[static_cast<std::size_t>((r * kWidth) + i)];
          }
          const double scaled = sum * static_cast<double>(us_h[static_cast<std::size_t>(e)]);
          const double rv = scaled > 0.0 ? scaled : 0.0;
          act[static_cast<std::size_t>(n)] = rv * rv;
        }
        for (std::int64_t n = 0; n < kWidth; ++n) {
          double sum = 0.0;
          for (std::int64_t i = 0; i < kFfn; ++i) {
            sum += down_[U(e)].At(n, i) * act[static_cast<std::size_t>(i)];
          }
          ref[static_cast<std::size_t>((r * kWidth) + n)] +=
              sum * static_cast<double>(ds_h[static_cast<std::size_t>(e)]) *
              static_cast<double>(w_h[slot]);
        }
      }
    }
    return ref;
  };

  // 1. Decode GEMV path (t = 1, 2, 4, 8 covering T=1, pair_tokens, small_match, kMaxMatched).
  for (const std::int64_t t :
       {std::int64_t{1}, std::int64_t{2}, std::int64_t{4}, std::int64_t{8}}) {
    SCOPED_TRACE(std::format("relu2_gemv t={}", t));
    const std::vector<float> x_h = Normal(100 + t, static_cast<std::size_t>(t * kWidth), 0.25f);
    const std::vector<std::int32_t> routes = Routes(t, 200 + t);
    const std::vector<float> w_h = Normal(300 + t, static_cast<std::size_t>(t * kUsed), 0.5f);
    ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 1, t), x_h);
    ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, t), routes);
    ggml_tensor* weights = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kUsed, t), w_h);
    ggml_tensor* act = kg::MoeGemvRelu2(c(), up_codes, up_scales, x, ids, kFfn, us);
    ggml_tensor* down =
        kg::MoeGemv(c(), down_codes, act, ids, kWidth, 0, kWidth, 0, 0, down_scales);
    ggml_tensor* out = kg::MoeCombine(c(), down, ids, ds, weights, nullptr, nullptr);
    Run({out});
    const std::vector<float> got = Download(out);
    const std::vector<double> want = fp64_ref(x_h, routes, w_h, t);
    EXPECT_LE(Nmse(got, want), 1e-3) << "Relu2 GEMV diverged from FP64";
    if (t >= 2) {
      ggml_tensor* act_pq =
          kg::MoeGemvRelu2(c(), up_codes, up_scales, x, ids, kFfn, us, nullptr, false, true);
      ggml_tensor* down_pq = kg::MoeGemv(c(), down_codes, act_pq, ids, kWidth, 0, kWidth, 0, 0,
                                         down_scales, false, true);
      ggml_tensor* out_pq = kg::MoeCombine(c(), down_pq, ids, ds, weights, nullptr, nullptr);
      Run({out_pq});
      const std::vector<float> got_pq = Download(out_pq);
      ASSERT_EQ(got_pq.size(), got.size());
      EXPECT_EQ(std::memcmp(got_pq.data(), got.data(), got.size() * sizeof(float)), 0)
          << "prequant Relu2+Down GEMV must be bit-exact with F32 round-trip";
    }
  }

  // 2. Prefill CUTLASS grouped GEMM path (sm_121 only).
  int cc_major = 0;
  int cc_minor = 0;
  (void)cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
  (void)cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, 0);
  if (moe::GroupedGemmAvailable() && cc_major == 12 && cc_minor == 1) {
    const std::int64_t t = 24;
    const std::vector<float> x_h = Normal(400, static_cast<std::size_t>(t * kWidth), 0.25f);
    const std::vector<std::int32_t> routes = Routes(t, 500);
    const std::vector<float> w_h = Normal(600, static_cast<std::size_t>(t * kUsed), 0.5f);
    ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, t), x_h);
    ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, t), routes);
    ggml_tensor* weights = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kUsed, t), w_h);
    ggml_tensor* route = kg::MoeRoute(c(), ids, kExperts);
    ggml_tensor* a1 = kg::MoeQuantize(c(), x, route);
    ggml_tensor* d1 = kg::MoeGemm(c(), a1, route, up_codes, kFfn, 0, 0, up_scales);
    ggml_tensor* a2 =
        kg::MoeGluQuantize(c(), d1, a1, route, us, us, nullptr, 0.0f, 0.0f, kg::MoeGluKind::kRelu2);
    ggml_tensor* d2 = kg::MoeGemm(c(), a2, route, down_codes, kWidth, 0, 0, down_scales);
    ggml_tensor* out = kg::MoeCombineSorted(c(), d2, a2, route, ds, weights, nullptr, nullptr);
    Run({out});
    const std::vector<float> got = Download(out);
    const std::vector<double> want = fp64_ref(x_h, routes, w_h, t);
    EXPECT_LE(Nmse(got, want), 3e-2) << "Relu2 CUTLASS grouped GEMM diverged from FP64";
  }
}

// Track 2BY: pre-quantized Q8 inputs, zero-SMEM gate for tokens <= 4, and
// short-K (k <= 512 -> tiles = 2) tile grouping must be memcmp == 0 bit-exact
// against T = 1 per-slot Gemv for k = 512 (qwen3.8-flash-next-modelopt down)
// and k = 2688 (lightning-30b width), for both broadcast (x_slot == 0) and
// per-slot (x_slot != 0) inputs across m_count = 1, 2, 3, 4.
TEST_F(Qwen38MoeTest, PrequantAndShortKTileGroupingBitExact) {
  struct Shape {
    std::int64_t k;
    std::int64_t n;
  };
  for (const Shape s : {Shape{512, 2048}, Shape{1856, 512}, Shape{2688, 512}}) {
    const std::size_t codes_per_e = static_cast<std::size_t>(s.n * (s.k / 2));
    const std::size_t scales_per_e = static_cast<std::size_t>(s.n * (s.k / 16));
    std::vector<std::int8_t> codes_h(codes_per_e * static_cast<std::size_t>(kExperts));
    std::vector<std::int8_t> scales_h(scales_per_e * static_cast<std::size_t>(kExperts));
    std::mt19937 rng(static_cast<std::uint32_t>(700 + s.k));
    for (auto& b : codes_h) {
      b = static_cast<std::int8_t>(rng() & 0xffU);
    }
    for (auto& b : scales_h) {
      b = static_cast<std::int8_t>(0x28U + (rng() % 0x20U));
    }
    ggml_tensor* w_codes = Leaf(
        ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(codes_per_e), kExperts),
        codes_h);
    ggml_tensor* w_scales = Leaf(
        ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(scales_per_e), kExperts),
        scales_h);

    for (const std::int64_t t : {std::int64_t{1}, std::int64_t{2}, std::int64_t{4}}) {
      for (const bool per_slot_x : {false, true}) {
        SCOPED_TRACE(std::format("k={} n={} t={} per_slot_x={}", s.k, s.n, t, per_slot_x));
        const std::int64_t x_ne1 = per_slot_x ? kUsed : 1;
        const auto x_h = Normal(800 + s.k + t + (per_slot_x ? 17 : 0),
                                static_cast<std::size_t>(s.k * x_ne1 * t), 1.0f);
        // Construct routes with explicit m_count = 1, 2, 3, and (at t=4) 4.
        std::vector<std::int32_t> routes(static_cast<std::size_t>(kUsed * t));
        for (std::int64_t r = 0; r < t; ++r) {
          routes[static_cast<std::size_t>(r * kUsed + 0)] = 0;  // shared by all t tokens
          routes[static_cast<std::size_t>(r * kUsed + 1)] = (r < 2) ? 1 : 2;  // m_count = 2
          routes[static_cast<std::size_t>(r * kUsed + 2)] = (r < 3) ? 3 : 4;  // m_count = 3 at t=4
          for (std::int64_t j = 3; j < kUsed; ++j) {
            routes[static_cast<std::size_t>(r * kUsed + j)] =
                static_cast<std::int32_t>((5 + (r * 3) + j) % kExperts);
          }
        }
        ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, s.k, x_ne1, t), x_h);
        ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, t), routes);
        ggml_tensor* whole =
            kg::MoeGemv(c(), w_codes, x, ids, s.n, 0, s.n, 0, 0, w_scales, /*split_scales=*/true);

        std::vector<ggml_tensor*> outputs = {whole};
        for (std::int64_t r = 0; r < t; ++r) {
          const std::int64_t per = s.k * x_ne1;
          const std::vector<float> x1_h(x_h.begin() + (r * per), x_h.begin() + ((r + 1) * per));
          const std::vector<std::int32_t> ids1_h(routes.begin() + (r * kUsed),
                                                 routes.begin() + ((r + 1) * kUsed));
          ggml_tensor* x1 = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, s.k, x_ne1, 1), x1_h);
          ggml_tensor* ids1 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, 1), ids1_h);
          outputs.push_back(kg::MoeGemv(c(), w_codes, x1, ids1, s.n, 0, s.n, 0, 0, w_scales,
                                        /*split_scales=*/true));
        }
        Run(outputs);

        const auto planned = kg::PlanMoeGemv(launch(), whole);
        ASSERT_TRUE(planned.has_value()) << planned.error().detail;
        const auto align16 = [](std::uint64_t v) { return (v + 15ULL) & ~15ULL; };
        const std::uint64_t x_blocks =
            static_cast<std::uint64_t>(x_ne1 * t) * static_cast<std::uint64_t>(s.k / 16);
        const std::uint64_t slots = static_cast<std::uint64_t>(kUsed * t);
        const std::uint64_t expected_scratch =
            t >= 2 ? (align16(x_blocks * sizeof(int4)) + align16(x_blocks * sizeof(float)) + 16ULL +
                      align16(slots * 24ULL))
                   : 0ULL;
        EXPECT_EQ(*planned, expected_scratch);

        const auto got = Download(whole);
        const std::size_t per_tok = static_cast<std::size_t>(kUsed * s.n);
        for (std::int64_t r = 0; r < t; ++r) {
          const auto want = Download(outputs[static_cast<std::size_t>(1 + r)]);
          ASSERT_EQ(want.size(), per_tok);
          ASSERT_EQ(std::memcmp(got.data() + (static_cast<std::size_t>(r) * per_tok), want.data(),
                                per_tok * sizeof(float)),
                    0)
              << "token " << r << " differed from T=1 per-slot Gemv";
        }
      }
    }
  }
}

// End-to-end verification of fused RunNvfp4GroupedGemmGluQuant wiring in
// llmp_moe.cu: with E = 32 >= 32 and avg_m <= kNvfp4GroupedMmaMaxAvgM,
// RunMoeGemm skips the BF16 [slots, 2*ffn] (or [slots, ffn]) intermediate
// write and RunMoeGluQuantize computes gate+up -> GLU -> linear NVFP4 in one
// pass. Verifies both gated SwiGLU (unweighted and slot-weighted) and ungated
// ReLU2 against exact FP64 references, and confirms d1 stays untouched.
TEST_F(Qwen38MoeTest, FusedNvfp4GroupedMmaGluQuantEndToEnd) {
  if (!BlockScaledMmaDevice() || !moe::GroupedGemmAvailable()) {
    GTEST_SKIP() << "NVFP4 grouped MMA needs block-scaled MMA and its SASS (BlockScaledMmaRuns)";
  }
  constexpr std::int64_t kE = 32;
  constexpr std::int64_t kT = 24;
  constexpr std::int64_t kU = 4;
  const moe::ExpertLayout layout{.ffn = kFfn, .width = kWidth};
  const std::uint64_t stride = (layout.bytes() + 15ULL) & ~15ULL;

  std::vector<Weights> gate_w;
  std::vector<Weights> up_w;
  std::vector<Weights> down_w;
  std::vector<std::uint8_t> slab(static_cast<std::size_t>(stride * kE), 0);
  std::vector<float> gs_h(kE), us_h(kE), ds_h(kE);
  for (std::int64_t e = 0; e < kE; ++e) {
    gate_w.push_back(Random(900 + (3 * e), kFfn, kWidth));
    up_w.push_back(Random(901 + (3 * e), kFfn, kWidth));
    down_w.push_back(Random(902 + (3 * e), kWidth, kFfn));
    gs_h[U(e)] = 0.08f + (0.002f * static_cast<float>(e));
    us_h[U(e)] = 0.09f - (0.001f * static_cast<float>(e));
    ds_h[U(e)] = 0.11f + (0.001f * static_cast<float>(e % 7));
    std::uint8_t* dst = slab.data() + (stride * U(e));
    auto pack = [&](const Weights& w, std::uint64_t codes_off, std::uint64_t scales_off,
                    std::int64_t row_base) {
      std::memcpy(dst + codes_off + U(row_base * (w.k / 2)), w.codes.data(), w.codes.size());
      const auto k_blocks = static_cast<std::uint64_t>(w.k / 16);
      for (std::int64_t r = 0; r < w.n; ++r) {
        for (std::uint64_t b = 0; b < k_blocks; ++b) {
          dst[scales_off + moe::SfOffset(static_cast<std::uint64_t>(row_base + r), b, k_blocks)] =
              w.scales[U((r * (w.k / 16)) + static_cast<std::int64_t>(b))];
        }
      }
    };
    pack(gate_w.back(), moe::ExpertLayout::gate_up_codes(), layout.gate_up_scales(), 0);
    pack(up_w.back(), moe::ExpertLayout::gate_up_codes(), layout.gate_up_scales(), kFfn);
    pack(down_w.back(), layout.down_codes(), layout.down_scales(), 0);
  }

  const std::vector<float> x_h = Normal(950, U(kT * kWidth), 0.35f);
  std::vector<std::int32_t> routes(U(kT * kU));
  std::vector<float> w_h(U(kT * kU));
  for (std::int64_t t = 0; t < kT; ++t) {
    for (std::int64_t j = 0; j < kU; ++j) {
      routes[U((t * kU) + j)] = static_cast<std::int32_t>(((t * 5) + (j * 7) + 3) % kE);
      w_h[U((t * kU) + j)] = 0.25f + (0.15f * static_cast<float>((t + j) % 4));
    }
  }

  ggml_tensor* experts =
      Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(stride), kE), slab);
  ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kT), x_h);
  ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kU, kT), routes);
  ggml_tensor* slot_w = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kU, kT), w_h);
  ggml_tensor* gs = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kE), gs_h);
  ggml_tensor* us = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kE), us_h);
  ggml_tensor* ds = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kE), ds_h);

  for (const bool input_weighted : {false, true}) {
    SCOPED_TRACE(input_weighted ? "swiglu_input_weighted" : "swiglu_output_weighted");
    ggml_tensor* route = kg::MoeRoute(c(), ids, kE);
    ggml_tensor* a1 = kg::MoeQuantize(c(), x, route);
    ggml_tensor* d1 = kg::MoeGemm(c(), a1, route, experts, 2 * kFfn,
                                  moe::ExpertLayout::gate_up_codes(), layout.gate_up_scales());
    ggml_tensor* a2 =
        kg::MoeGluQuantize(c(), d1, a1, route, gs, us, input_weighted ? slot_w : nullptr);
    ggml_tensor* d2 =
        kg::MoeGemm(c(), a2, route, experts, kWidth, layout.down_codes(), layout.down_scales());
    ggml_tensor* out = kg::MoeCombineSorted(c(), d2, a2, route, ds,
                                            input_weighted ? nullptr : slot_w, nullptr, nullptr);

    // Pre-bind d1 with a sentinel byte pattern to verify RunMoeGemm(d1) skips writing it.
    const std::vector<std::uint8_t> sentinel(ggml_nbytes(d1), 0xA5U);
    TensorArena::Bind(d1, Allocate(ggml_nbytes(d1)));
    ASSERT_EQ(cudaMemcpy(d1->data, sentinel.data(), sentinel.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
    AwaitLegacySetup();

    Run({out});

    const auto d1_after = Download<std::uint8_t>(d1);
    EXPECT_EQ(d1_after, sentinel) << "d1 should not be written when fused GLU+quant is active";

    const auto got = Download(out);
    std::vector<double> ref(U(kT * kWidth), 0.0);
    for (std::int64_t t = 0; t < kT; ++t) {
      std::vector<double> xt(U(kWidth));
      for (std::int64_t i = 0; i < kWidth; ++i) xt[U(i)] = x_h[U((t * kWidth) + i)];
      for (std::int64_t j = 0; j < kU; ++j) {
        const std::int64_t e = routes[U((t * kU) + j)];
        const double w = w_h[U((t * kU) + j)];
        const double in_mul = input_weighted ? w : 1.0;
        const double out_mul = input_weighted ? 1.0 : w;
        std::vector<double> act(U(kFfn));
        for (std::int64_t f = 0; f < kFfn; ++f) {
          double gv = 0.0;
          double uv = 0.0;
          for (std::int64_t i = 0; i < kWidth; ++i) {
            gv += gate_w[U(e)].At(f, i) * xt[U(i)];
            uv += up_w[U(e)].At(f, i) * xt[U(i)];
          }
          gv *= static_cast<double>(gs_h[U(e)]) * in_mul;
          uv *= static_cast<double>(us_h[U(e)]) * in_mul;
          act[U(f)] = (gv / (1.0 + std::exp(-gv))) * uv;
        }
        for (std::int64_t o = 0; o < kWidth; ++o) {
          double sum = 0.0;
          for (std::int64_t f = 0; f < kFfn; ++f) {
            sum += down_w[U(e)].At(o, f) * act[U(f)];
          }
          ref[U((t * kWidth) + o)] += sum * static_cast<double>(ds_h[U(e)]) * out_mul;
        }
      }
    }
    const double nmse = Nmse(got, ref);
    EXPECT_LT(nmse, 3e-2) << "NMSE=" << nmse;
    EXPECT_TRUE(std::ranges::all_of(got, [](float v) { return std::isfinite(v); }));
  }
}

// End-to-end verification of decoupled fused BM=64 gate+up+GLU+quant (writing
// CUTLASS-swizzled a2 scales) feeding CUTLASS RunGroupedGemm for down_proj at
// avg_m > 96 (with empty experts and M not a multiple of 64).
TEST_F(Qwen38MoeTest, FusedNvfp4GroupedMmaGluQuantBm64DecoupledEndToEnd) {
  if (!BlockScaledMmaDevice() || !moe::GroupedGemmAvailable()) {
    GTEST_SKIP() << "NVFP4 grouped MMA needs block-scaled MMA and its SASS (BlockScaledMmaRuns)";
  }
  constexpr std::int64_t kE = 32;
  constexpr std::int64_t kT = 1088;  // slots = 4352, avg_m = 136 > 128 -> BM=64 + CUTLASS down
  constexpr std::int64_t kU = 4;
  const moe::ExpertLayout layout{.ffn = kFfn, .width = kWidth};
  const std::uint64_t stride = (layout.bytes() + 15ULL) & ~15ULL;

  std::vector<Weights> gate_w;
  std::vector<Weights> up_w;
  std::vector<Weights> down_w;
  std::vector<std::uint8_t> slab(static_cast<std::size_t>(stride * kE), 0);
  std::vector<float> gs_h(kE), us_h(kE), ds_h(kE);
  for (std::int64_t e = 0; e < kE; ++e) {
    gate_w.push_back(Random(1200 + (3 * e), kFfn, kWidth));
    up_w.push_back(Random(1201 + (3 * e), kFfn, kWidth));
    down_w.push_back(Random(1202 + (3 * e), kWidth, kFfn));
    gs_h[U(e)] = 0.08f + (0.002f * static_cast<float>(e));
    us_h[U(e)] = 0.09f - (0.001f * static_cast<float>(e));
    ds_h[U(e)] = 0.11f + (0.001f * static_cast<float>(e % 7));
    std::uint8_t* dst = slab.data() + (stride * U(e));
    auto pack = [&](const Weights& w, std::uint64_t codes_off, std::uint64_t scales_off,
                    std::int64_t row_base) {
      std::memcpy(dst + codes_off + U(row_base * (w.k / 2)), w.codes.data(), w.codes.size());
      const auto k_blocks = static_cast<std::uint64_t>(w.k / 16);
      for (std::int64_t r = 0; r < w.n; ++r) {
        for (std::uint64_t b = 0; b < k_blocks; ++b) {
          dst[scales_off + moe::SfOffset(static_cast<std::uint64_t>(row_base + r), b, k_blocks)] =
              w.scales[U((r * (w.k / 16)) + static_cast<std::int64_t>(b))];
        }
      }
    };
    pack(gate_w.back(), moe::ExpertLayout::gate_up_codes(), layout.gate_up_scales(), 0);
    pack(up_w.back(), moe::ExpertLayout::gate_up_codes(), layout.gate_up_scales(), kFfn);
    pack(down_w.back(), layout.down_codes(), layout.down_scales(), 0);
  }

  const std::vector<float> x_h = Normal(1250, U(kT * kWidth), 0.35f);
  std::vector<std::int32_t> routes(U(kT * kU));
  std::vector<float> w_h(U(kT * kU));
  // Skewed routing: leave experts 0 and 15 empty, give others non-multiple-of-64 counts.
  for (std::int64_t t = 0; t < kT; ++t) {
    for (std::int64_t j = 0; j < kU; ++j) {
      std::int64_t e = ((t * 5) + (j * 7) + 1) % (kE - 2);
      if (e >= 0) e += 1;
      if (e >= 15) e += 1;
      routes[U((t * kU) + j)] = static_cast<std::int32_t>(e);
      w_h[U((t * kU) + j)] = 0.25f + (0.15f * static_cast<float>((t + j) % 4));
    }
  }

  ggml_tensor* experts =
      Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(stride), kE), slab);
  ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kT), x_h);
  ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kU, kT), routes);
  ggml_tensor* slot_w = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kU, kT), w_h);
  ggml_tensor* gs = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kE), gs_h);
  ggml_tensor* us = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kE), us_h);
  ggml_tensor* ds = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kE), ds_h);

  ggml_tensor* route = kg::MoeRoute(c(), ids, kE);
  ggml_tensor* a1 = kg::MoeQuantize(c(), x, route, kFfn);
  ggml_tensor* d1 = kg::MoeGemm(c(), a1, route, experts, 2 * kFfn,
                                moe::ExpertLayout::gate_up_codes(), layout.gate_up_scales());
  ggml_tensor* a2 = kg::MoeGluQuantize(c(), d1, a1, route, gs, us, nullptr);
  ggml_tensor* d2 =
      kg::MoeGemm(c(), a2, route, experts, kWidth, layout.down_codes(), layout.down_scales());
  ggml_tensor* out = kg::MoeCombineSorted(c(), d2, a2, route, ds, slot_w, nullptr, nullptr);

  // Pre-bind d1 with sentinel to verify fused BM=64 gate+up skips writing d1.
  const std::vector<std::uint8_t> sentinel(ggml_nbytes(d1), 0xA5U);
  TensorArena::Bind(d1, Allocate(ggml_nbytes(d1)));
  ASSERT_EQ(cudaMemcpy(d1->data, sentinel.data(), sentinel.size(), cudaMemcpyHostToDevice),
            cudaSuccess);
  AwaitLegacySetup();

  Run({out});

  const auto d1_after = Download<std::uint8_t>(d1);
  EXPECT_EQ(d1_after, sentinel) << "d1 should not be written when fused BM=64 GLU+quant is active";

  const auto got = Download(out);
  EXPECT_TRUE(std::ranges::all_of(got, [](float v) { return std::isfinite(v); }));
  double err_sq = 0.0;
  double ref_sq = 0.0;
  for (std::int64_t t = 0; t < kT; t += 41) {
    std::vector<double> xt(U(kWidth));
    for (std::int64_t i = 0; i < kWidth; ++i) xt[U(i)] = x_h[U((t * kWidth) + i)];
    std::vector<double> ref_t(U(kWidth), 0.0);
    for (std::int64_t j = 0; j < kU; ++j) {
      const std::int64_t e = routes[U((t * kU) + j)];
      const double w = w_h[U((t * kU) + j)];
      std::vector<double> act(U(kFfn));
      for (std::int64_t f = 0; f < kFfn; ++f) {
        double gv = 0.0;
        double uv = 0.0;
        for (std::int64_t i = 0; i < kWidth; ++i) {
          gv += gate_w[U(e)].At(f, i) * xt[U(i)];
          uv += up_w[U(e)].At(f, i) * xt[U(i)];
        }
        gv *= static_cast<double>(gs_h[U(e)]);
        uv *= static_cast<double>(us_h[U(e)]);
        act[U(f)] = (gv / (1.0 + std::exp(-gv))) * uv;
      }
      for (std::int64_t o = 0; o < kWidth; ++o) {
        double sum = 0.0;
        for (std::int64_t f = 0; f < kFfn; ++f) {
          sum += down_w[U(e)].At(o, f) * act[U(f)];
        }
        ref_t[U(o)] += sum * static_cast<double>(ds_h[U(e)]) * w;
      }
    }
    for (std::int64_t o = 0; o < kWidth; ++o) {
      const double diff = static_cast<double>(got[U((t * kWidth) + o)]) - ref_t[U(o)];
      err_sq += diff * diff;
      ref_sq += ref_t[U(o)] * ref_t[U(o)];
    }
  }
  const double nmse = ref_sq > 0.0 ? (err_sq / ref_sq) : err_sq;
  EXPECT_LT(nmse, 3e-2) << "BM=64 decoupled NMSE=" << nmse;
}

}  // namespace
