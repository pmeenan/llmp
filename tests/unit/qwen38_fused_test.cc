// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Llmpalooza's fusions of Qwen3.8's hyper-connection and MoE-output nodes
// (kernels/ggml/llmp_ops.h) on a GB10 (label `gpu`), at the model's
// widths: each result equals, bit for bit, that of the GGML nodes it
// replaces (built as qwen38_graph.cc builds them unfused, planned and run
// through the registry), and is within the default float bound (NMSE 1e-7)
// of an FP64 reference; the BF16 product equals GGML's cuBLAS product over
// the same F32 activations, and the BF16 norm equals the F32 norm rounded to
// nearest. Also: an expert id outside the scales gives NaN, and the checks
// refuse what the kernels cannot run.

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
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "components/step.h"
#include "execution/registry.h"
#include "expected_error.h"
#include "families/qwen.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/fusion.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate.h"
#include "planner/plan.h"
#include "planner/policy.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"
#include "providers/device_runtime.h"
#include "qwen38_fixture.h"
#include "spec/mapping.h"
#include "spec/mappings/qwen38.h"
#include "state_layouts.h"

using llmp::test_support::Checked;

namespace {

using llmp::base::Bytes;
using llmp::kernels::ggml::CublasHandle;
using llmp::kernels::ggml::KernelError;
using llmp::kernels::ggml::LaunchContext;
using llmp::kernels::ggml::TensorArena;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
using llmp::test_support::FailedCode;
namespace kg = llmp::kernels::ggml;
namespace co = llmp::components;
namespace ir = llmp::ir;
namespace pl = llmp::planner;
namespace sp = llmp::spec;
namespace fx = llmp::test_support::qwen38;
namespace fam = llmp::test_support::families;

constexpr double kDefaultNmse = 1e-7;
constexpr std::uint64_t kWorkspace = 64ULL << 20;
constexpr std::int64_t kWidth = 2560;
constexpr std::int64_t kHc = 4;
constexpr float kEps = 1e-6f;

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

void ExpectNear(const std::vector<float>& got, const std::vector<double>& want,
                const std::string& what) {
  const double nmse = Nmse(got, want);
  EXPECT_LE(nmse, kDefaultNmse) << what;
  EXPECT_TRUE(std::ranges::all_of(got, [](float v) { return std::isfinite(v); })) << what;
  std::cout << what << ": NMSE " << nmse << " against FP64\n";
}

// Bit for bit.
void ExpectSame(const std::vector<float>& got, const std::vector<float>& want,
                const std::string& what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  std::size_t differing = 0;
  std::size_t first = got.size();
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(want[i])) {
      ++differing;
      first = std::min(first, i);
    }
  }
  EXPECT_EQ(differing, 0U) << what << ": first at " << first << ", "
                           << (first < got.size() ? got[first] : 0.0f) << " against "
                           << (first < got.size() ? want[first] : 0.0f);
}

std::vector<float> Normal(std::uint64_t seed, std::size_t n, float scale = 1.0f,
                          float mean = 0.0f) {
  std::mt19937_64 random(seed);
  std::normal_distribution<float> normal(mean, scale);
  std::vector<float> out(n);
  for (float& v : out) {
    v = normal(random);
  }
  return out;
}

double Sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// Round to nearest even, as __float2bfloat16 does (no NaNs here).
std::uint16_t Bf16Bits(float v) {
  const auto bits = std::bit_cast<std::uint32_t>(v);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
}

float FromBf16(std::uint16_t b) { return std::bit_cast<float>(std::uint32_t{b} << 16U); }

class Qwen38FusedTest : public ::testing::Test {
 protected:
  void SetUp() override {
    execution_ = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    int major = 0;
    int minor = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
    const Bytes cublas_bytes = CublasHandle::UpstreamWorkspace((100 * major) + (10 * minor));
    auto handle = CublasHandle::Create(
        0, *execution_, stream_, {.base = Allocate(cublas_bytes.value()), .size = cublas_bytes});
    ASSERT_TRUE(handle.has_value()) << (handle ? "" : handle.error().detail);
    cublas_ = std::move(*handle);
    auto launch = LaunchContext::Create(0, *execution_, stream_,
                                        {.base = Allocate(kWorkspace), .size = Bytes(kWorkspace)},
                                        cublas_.get());
    ASSERT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    launch_ = std::move(*launch);
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(1024)));
    auto registry = llmp::execution::Registry::Create(kg::Implementations());
    ASSERT_TRUE(registry.has_value());
    registry_ = std::make_unique<llmp::execution::Registry>(std::move(*registry));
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

  // Binds a leaf to new device memory holding `data`.
  template <typename T = float>
  ggml_tensor* Leaf(ggml_tensor* tensor, const std::vector<T>& data) {
    const std::uint64_t address = Allocate(ggml_nbytes(tensor));
    TensorArena::Bind(tensor, address);
    EXPECT_EQ(data.size() * sizeof(T), ggml_nbytes(tensor));
    EXPECT_EQ(cudaMemcpy(tensor->data, data.data(), ggml_nbytes(tensor), cudaMemcpyHostToDevice),
              cudaSuccess);
    // A pageable copy may return before its DMA lands, and the provider's
    // non-blocking stream does not wait for the legacy stream.
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return tensor;
  }

  // Places every computed tensor the outputs need, binds the views, and
  // runs the plan the registry binds (fusion off), as the model does.
  static std::string_view MapNode(const ggml_tensor* node) {
    if (node == nullptr) return {};
    if (node->op == GGML_OP_CUSTOM) {
      switch (kg::LlmpOpOf(node)) {
        case kg::LlmpOp::kHcCombine:
          return kg::kHcCombineName;
        case kg::LlmpOp::kHcPrep:
          return kg::kHcPrepName;
        case kg::LlmpOp::kPleMix:
          return kg::kPleMixName;
        case kg::LlmpOp::kHcNorm:
          return kg::kHcNormName;
        case kg::LlmpOp::kHcMix:
          return kg::kHcMixName;
        case kg::LlmpOp::kHcMixBf16:
          return kg::kHcMixBf16Name;
        case kg::LlmpOp::kMoeGlu:
          return kg::kMoeGluName;
        case kg::LlmpOp::kMoeCombine:
          return kg::kMoeCombineName;
        case kg::LlmpOp::kBf16:
          return kg::kBf16Name;
        case kg::LlmpOp::kGemmBf16:
          return kg::GemmBf16Pinned(node) ? kg::kGemmBf16LtName : kg::kGemmBf16Name;
        case kg::LlmpOp::kGdnConv:
          return kg::kGdnConvName;
        case kg::LlmpOp::kGdnNormGate:
          return kg::kGdnNormGateName;
        default:
          return {};
      }
    }
    switch (node->op) {
      case GGML_OP_MUL_MAT:
        return (node->src[1] != nullptr && node->src[1]->ne[1] == 1) ? kg::kMulMatVector
                                                                     : kg::kMulMatCublas;
      case GGML_OP_GATED_DELTA_NET:
        return kg::GatedDeltaNetChunkedFits(node) ? kg::kGatedDeltaNetChunkedName
               : kg::GatedDeltaNetLanesFits(node) ? kg::kGatedDeltaNetLanesName
                                                  : kg::kGatedDeltaNetColumnsName;
      case GGML_OP_RMS_NORM:
        return kg::kRmsNormName;
      case GGML_OP_MUL:
        return kg::kMulName;
      case GGML_OP_ADD:
        return kg::kAddName;
      case GGML_OP_SUB:
        return kg::kSubName;
      case GGML_OP_DIV:
        return kg::kDivName;
      case GGML_OP_SCALE:
        return kg::kScaleName;
      case GGML_OP_GLU:
        return kg::kSwiGluName;
      case GGML_OP_UNARY:
      case GGML_OP_SQRT:
        return kg::kUnaryName;
      case GGML_OP_SUM_ROWS:
        return kg::kSumRowsName;
      case GGML_OP_CLAMP:
        return kg::kClampName;
      case GGML_OP_REPEAT:
        return kg::kRepeatName;
      case GGML_OP_GET_ROWS:
        return kg::kGetRowsName;
      case GGML_OP_CONT:
        return kg::kContName;
      case GGML_OP_CONCAT:
        return kg::kConcatName;
      case GGML_OP_SSM_CONV:
        return kg::kSsmConvName;
      default:
        return {};
    }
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
      std::string_view name = MapNode(node);
      ASSERT_FALSE(name.empty()) << ggml_op_desc(node);
      const auto at = registry_->Find(name);
      ASSERT_TRUE(at.has_value()) << name;
      plan.steps.push_back(
          {.operation = registry_->at(*at).operation, .implementation = name, .nodes = {node}});
    }
    auto bound = kg::BoundGraph::Bind(*registry_, plan);
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;
    ASSERT_TRUE(bound->Run(launch()).has_value());
  }

  // Fills `tensor` with NaN bytes, so a launch that writes nothing fails.
  void Poison(const ggml_tensor* tensor) {
    Finish();
    ASSERT_EQ(cudaMemset(tensor->data, 0xFF, ggml_nbytes(tensor)), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  // Binds and runs `node` alone as `implementation`.
  void RunAs(ggml_tensor* node, std::string_view implementation) {
    const auto at = registry_->Find(implementation);
    ASSERT_TRUE(at.has_value()) << implementation;
    kg::GraphPlan plan;
    plan.steps.push_back({.operation = registry_->at(*at).operation,
                          .implementation = implementation,
                          .nodes = {node}});
    auto bound = kg::BoundGraph::Bind(*registry_, plan);
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;
    ASSERT_TRUE(bound->Run(launch()).has_value());
  }

  // The implementation the plan names for a lone node.
  std::string PlannedFor(ggml_tensor* node) {
    using llmp::format::Encoding;
    const auto shape_of = [](const ggml_tensor* t) {
      const auto n0 = static_cast<std::uint64_t>(t->ne[0]);
      const auto n1 = static_cast<std::uint64_t>(t->ne[1]);
      const auto n2 = static_cast<std::uint64_t>(t->ne[2]);
      const auto n3 = static_cast<std::uint64_t>(t->ne[3]);
      switch (ggml_n_dims(t)) {
        case 1:
          return ir::ShapeOf({n0});
        case 2:
          return ir::ShapeOf({n0, n1});
        case 3:
          return ir::ShapeOf({n0, n1, n2});
        default:
          return ir::ShapeOf({n0, n1, n2, n3});
      }
    };
    const auto enc_of = [](ggml_type type) {
      switch (type) {
        case GGML_TYPE_I32:
          return Encoding::kI32;
        case GGML_TYPE_BF16:
          return Encoding::kBF16;
        case GGML_TYPE_F16:
          return Encoding::kF16;
        default:
          return Encoding::kF32;
      }
    };
    ir::Builder b;
    b.SetOwner(0);
    std::vector<ir::TensorId> staged;
    const auto in = [&](const ggml_tensor* t) {
      const ir::TensorId id = b.Input(ir::Dense(enc_of(t->type), shape_of(t)));
      staged.push_back(id);
      return id;
    };
    const std::array<Encoding, 1> out_enc = {enc_of(node->type)};
    if (node->op == GGML_OP_CUSTOM) {
      switch (kg::LlmpOpOf(node)) {
        case kg::LlmpOp::kHcCombine: {
          const std::array src{in(node->src[0]), in(node->src[1]), in(node->src[2])};
          b.Output(b.Fused(ir::FusedKind::kHcCombine, src,
                           ir::HcParams{.streams = static_cast<std::uint32_t>(node->ne[1])},
                           out_enc)[0]);
          break;
        }
        case kg::LlmpOp::kHcNorm: {
          const std::array src{in(node->src[0]), in(node->src[1])};
          b.Output(b.Fused(ir::FusedKind::kHcNorm, src, ir::NormParams{.eps = kg::LlmpOpEps(node)},
                           out_enc)[0]);
          break;
        }
        case kg::LlmpOp::kHcMix: {
          const std::array src{in(node->src[0]), in(node->src[1]), in(node->src[2])};
          b.Output(
              b.Fused(ir::FusedKind::kHcFold, src,
                      ir::HcFoldParams{.streams = static_cast<std::uint32_t>(node->src[0]->ne[1]),
                                       .eps = kg::LlmpOpEps(node)},
                      out_enc)[0]);
          break;
        }
        case kg::LlmpOp::kMoeGlu: {
          const std::array src{in(node->src[0]), in(node->src[1]), in(node->src[2]),
                               in(node->src[3]), in(node->src[4])};
          b.Output(b.Fused(ir::FusedKind::kMoeGlu, src, ir::GluParams{.kind = ir::GluKind::kSwiGlu},
                           out_enc)[0]);
          break;
        }
        case kg::LlmpOp::kMoeCombine: {
          const bool unscaled = kg::LlmpOpInt(node, 0) == 1;
          const ir::TensorId down = in(node->src[0]);
          const ir::TensorId ids = in(node->src[1]);
          const ir::TensorId w_src = in(unscaled ? node->src[2] : node->src[3]);
          const ir::TensorId w =
              b.Reshape(w_src, ir::ShapeOf({static_cast<std::uint64_t>(node->src[1]->ne[0]),
                                            static_cast<std::uint64_t>(node->src[1]->ne[1])}));
          const ir::TensorId sh = in(unscaled ? node->src[3] : node->src[4]);
          const ir::TensorId sg = in(unscaled ? node->src[4] : node->src[5]);
          if (unscaled) {
            const std::array src{down, ids, w, sh, sg};
            b.Output(b.Fused(ir::FusedKind::kMoeCombine, src, out_enc)[0]);
          } else {
            const std::array src{down, ids, w, sh, sg, in(node->src[2])};
            b.Output(b.Fused(ir::FusedKind::kMoeCombine, src, out_enc)[0]);
          }
          break;
        }
        case kg::LlmpOp::kGdnConv: {
          const std::array src{in(node->src[0]), in(node->src[1]), in(node->src[2])};
          b.Output(b.Fused(
              ir::FusedKind::kGdnConv, src,
              ir::GdnConvParams{.eps = std::bit_cast<float>(kg::LlmpOpInt(node, 2)),
                                .scale = std::bit_cast<float>(kg::LlmpOpInt(node, 3)),
                                .qk_channels = static_cast<std::uint32_t>(kg::LlmpOpInt(node, 0)),
                                .head = static_cast<std::uint32_t>(kg::LlmpOpInt(node, 1))},
              out_enc)[0]);
          break;
        }
        case kg::LlmpOp::kGdnNormGate: {
          const ir::TensorId o = in(node->src[0]);
          const ir::TensorId w = in(node->src[1]);
          const ir::TensorId z = b.Input(ir::Dense(
              Encoding::kF32, ir::ShapeOf({static_cast<std::uint64_t>(node->src[0]->ne[0]),
                                           static_cast<std::uint64_t>(node->src[0]->ne[1]),
                                           static_cast<std::uint64_t>(node->src[0]->ne[2])})));
          staged.push_back(z);
          const std::array src{o, w, z};
          b.Output(
              b.Fused(ir::FusedKind::kNormGate, src,
                      ir::NormGateParams{
                          .eps = kEps, .gate = static_cast<ir::NormGateFn>(kg::LlmpOpInt(node, 1))},
                      out_enc)[0]);
          break;
        }
        default:
          return {};
      }
    } else if (node->op == GGML_OP_MUL_MAT) {
      b.Output(b.MatMul(in(node->src[0]), in(node->src[1])));
    } else if (node->op == GGML_OP_GATED_DELTA_NET) {
      const ir::Outputs outs =
          b.GatedDeltaNet(in(node->src[0]), in(node->src[1]), in(node->src[2]), in(node->src[3]),
                          in(node->src[4]), in(node->src[5]));
      b.Output(outs[0]);
      b.Output(outs[1]);
    } else {
      return {};
    }
    auto graph = std::move(b).Finish();
    EXPECT_TRUE(graph.has_value()) << (graph ? "" : graph.error().detail);
    if (!graph) return {};
    co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
    for (const ir::TensorId id : staged) {
      step.inputs.push_back({.tensor = id, .kind = co::InputKind::kFeatures});
    }
    const pl::DeviceFacts device{.device_class = "sm_121", .arch = 121};
    auto plan = pl::Plan(step.graph.Clone(), *registry_, device, {},
                         {.staged = staged, .written = &kg::WrittenBytes});
    EXPECT_TRUE(plan.has_value()) << (plan ? "" : plan.error().detail);
    if (!plan) return {};
    const pl::StepShape shape{};
    const llmp::kernels::Addresses addresses{};
    auto lowered =
        kg::LowerStep({*plan, step, shape, addresses}, *registry_, kg::DeviceChoicesOf(launch()));
    EXPECT_TRUE(lowered.has_value()) << (lowered ? "" : lowered.error().detail);
    if (!lowered || lowered->plan.steps.empty()) return {};
    return std::string(lowered->plan.steps.back().implementation);
  }

  template <typename T = float>
  std::vector<T> Download(const ggml_tensor* tensor) {
    Finish();
    std::vector<T> values(ggml_nbytes(tensor) / sizeof(T));
    EXPECT_EQ(cudaMemcpy(values.data(), tensor->data, ggml_nbytes(tensor), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return values;
  }

  // Scales for 512 experts, of the size a checkpoint's global scales have.
  static std::vector<float> ExpertScales(std::uint64_t seed) {
    std::vector<float> s = Normal(seed, 512, 0.2f, 1.0f);
    for (float& v : s) {
      v = std::abs(v) * 3e-4f;
    }
    return s;
  }

  // Expert ids [used, t] as the top-k view of a wider sort, as the model's.
  ggml_tensor* Ids(std::int64_t used, std::int64_t t, std::uint64_t seed) {
    constexpr std::int64_t kRow = 16;
    std::mt19937 random(static_cast<unsigned>(seed));
    std::vector<std::int32_t> ids(static_cast<std::size_t>(kRow * t));
    for (std::int64_t r = 0; r < t; ++r) {
      for (std::int64_t j = 0; j < kRow; ++j) {
        ids[static_cast<std::size_t>((r * kRow) + j)] = static_cast<std::int32_t>(random() % 512);
      }
    }
    ggml_tensor* all = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kRow, t), ids);
    ids_host_ = ids;
    return ggml_view_2d(c(), all, used, t, all->nb[1], 0);
  }
  std::int32_t Id(std::int64_t r, std::int64_t j) const {
    return ids_host_[static_cast<std::size_t>((r * 16) + j)];
  }

  // The unfused per-expert scale of build_lora_mm_id: [1, used, t].
  ggml_tensor* ScaleRows(ggml_tensor* scale, ggml_tensor* ids) {
    const std::int64_t n = scale->ne[0];
    ggml_tensor* s = ggml_reshape_3d(c(), scale, 1, n, 1);
    s = ggml_repeat_4d(c(), s, 1, n, ids->ne[1], 1);
    return ggml_get_rows(c(), s, ids);
  }

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_;
  std::vector<void*> device_;
  std::unique_ptr<CublasHandle> cublas_;
  std::unique_ptr<LaunchContext> launch_;
  std::unique_ptr<TensorArena> arena_;
  std::unique_ptr<llmp::execution::Registry> registry_;
  std::vector<std::int32_t> ids_host_;
};

TEST_F(Qwen38FusedTest, CombineIsTheUnfusedNodes) {
  for (const std::int64_t t : {1, 7, 33}) {
    const auto res_h = Normal(1, static_cast<std::size_t>(kWidth * kHc * t));
    const auto out_h = Normal(2, static_cast<std::size_t>(kWidth * t), 0.5f);
    const auto inj_h = Normal(3, static_cast<std::size_t>(kHc * t), 3.0f);
    ggml_tensor* res = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, kHc, t), res_h);
    ggml_tensor* out = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, t), out_h);
    ggml_tensor* inj = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kHc, t), inj_h);
    // build_hc_combine, unfused.
    ggml_tensor* w = ggml_sigmoid(c(), ggml_scale(c(), inj, 1.0f / static_cast<float>(kHc)));
    w = ggml_reshape_3d(c(), ggml_scale(c(), w, 2.0f), 1, kHc, t);
    ggml_tensor* b =
        ggml_repeat_4d(c(), ggml_reshape_3d(c(), out, kWidth, 1, t), kWidth, kHc, t, 1);
    ggml_tensor* unfused = ggml_add(c(), res, ggml_mul(c(), b, w));
    ggml_tensor* fused = kg::HcCombine(c(), res, out, inj);
    Run({unfused, fused});
    EXPECT_EQ(PlannedFor(fused), kg::kHcCombineName);
    const auto got = Download(fused);
    ExpectSame(got, Download(unfused), "combine t " + std::to_string(t));
    std::vector<double> want(got.size());
    for (std::int64_t r = 0; r < t; ++r) {
      for (std::int64_t k = 0; k < kHc; ++k) {
        const double g = 2.0 * Sigmoid(inj_h[static_cast<std::size_t>((r * kHc) + k)] / 4.0);
        for (std::int64_t i = 0; i < kWidth; ++i) {
          const auto at = static_cast<std::size_t>((((r * kHc) + k) * kWidth) + i);
          want[at] = res_h[at] + (out_h[static_cast<std::size_t>((r * kWidth) + i)] * g);
        }
      }
    }
    ExpectNear(got, want, "combine t " + std::to_string(t));
  }
}

// FP64 rms_norm of each stream times the weight: [width · hc, t].
std::vector<double> NormReference(const std::vector<float>& x, const std::vector<float>& w,
                                  std::int64_t t, std::int64_t width = kWidth,
                                  std::int64_t hc = kHc, float eps = kEps) {
  std::vector<double> out(x.size());
  for (std::int64_t row = 0; row < t * hc; ++row) {
    double sum = 0.0;
    for (std::int64_t i = 0; i < width; ++i) {
      const double v = x[static_cast<std::size_t>((row * width) + i)];
      sum += v * v;
    }
    const double scale = 1.0 / std::sqrt((sum / static_cast<double>(width)) + eps);
    for (std::int64_t i = 0; i < width; ++i) {
      const auto at = static_cast<std::size_t>((row * width) + i);
      out[at] = x[at] * scale * w[static_cast<std::size_t>(((row % hc) * width) + i)];
    }
  }
  return out;
}

// Streams whose scales differ, as the residual's do.
std::vector<float> Streams(std::uint64_t seed, std::int64_t t, std::int64_t width = kWidth,
                           std::int64_t hc = kHc) {
  std::vector<float> x = Normal(seed, static_cast<std::size_t>(width * hc * t));
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] *= static_cast<float>(1 + ((i / static_cast<std::size_t>(width)) % 7));
  }
  return x;
}

struct HcNormCase {
  std::int64_t width, streams, rows;
  float eps;
};
constexpr std::array kHcNormCases{
    HcNormCase{kWidth, kHc, 1, kEps},  HcNormCase{kWidth, kHc, 7, kEps},
    HcNormCase{kWidth, kHc, 33, kEps}, HcNormCase{1, 2, 3, 0.0F},
    HcNormCase{33, 1, 2, -0.0F},       HcNormCase{31, 3, 2, 0.03F},
    HcNormCase{255, 8, 1, 1e-12F},     HcNormCase{256, 9, 3, 0.0F},
    HcNormCase{257, 17, 2, 0.1F},      HcNormCase{1023, 9, 3, 0.2F},
    HcNormCase{1024, 17, 1, 1e-3F},    HcNormCase{1025, 8, 2, kEps},
    HcNormCase{4097, 9, 1, 0.0F}};

TEST_F(Qwen38FusedTest, NormIsTheUnfusedNodesInF32AndRoundedInBf16) {
  for (const auto [width, hc, t, eps] : kHcNormCases) {
    SCOPED_TRACE(std::to_string(width) + "/" + std::to_string(hc) + "/" + std::to_string(t));
    const auto x_h = Streams(4, t, width, hc);
    const auto w_h = Normal(5, static_cast<std::size_t>(width * hc), 0.3f, 1.0f);
    ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, hc, t), x_h);
    ggml_tensor* w = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width * hc), w_h);
    ggml_tensor* unfused =
        ggml_mul(c(), ggml_reshape_2d(c(), ggml_rms_norm(c(), x, eps), width * hc, t), w);
    ggml_tensor* f32 = kg::HcNorm(c(), x, w, eps, GGML_TYPE_F32);
    ggml_tensor* bf16 = kg::HcNorm(c(), x, w, eps, GGML_TYPE_BF16);
    Run({unfused, f32, bf16});
    EXPECT_EQ(PlannedFor(f32), kg::kHcNormName);
    const auto want = Download(unfused);
    const auto got = Download(f32);
    ExpectSame(got, want, "norm t " + std::to_string(t));
    ExpectNear(got, NormReference(x_h, w_h, t, width, hc, eps), "norm t " + std::to_string(t));
    const auto rounded = Download<std::uint16_t>(bf16);
    std::size_t differing = 0;
    for (std::size_t i = 0; i < rounded.size(); ++i) {
      differing += rounded[i] != Bf16Bits(want[i]);
    }
    EXPECT_EQ(differing, 0U) << "bf16 norm t " << t;
  }
}

// llmp.rms_norm_mul_f16 (a norm before a trellis product's F16 input): its F32
// rows are ggml.rms_norm_mul.fused's and the unfused nodes' bit for bit, and its
// F16 rows their round-to-nearest conversion, for both of GGML's reduction
// variants (float4 at widths that are multiples of 4 with aligned rows, scalar
// otherwise). The fused norm takes packed rows only, so its pair does too.
TEST_F(Qwen38FusedTest, NormMulF16IsTheFusedNormAndItsConversion) {
  struct Case {
    std::int64_t width, rows;
    float eps;
  };
  for (const auto [width, rows, eps] :
       {Case{5120, 1, 1e-6F}, Case{5120, 4, 1e-6F}, Case{5120, 7, 1e-6F}, Case{5124, 3, 1e-6F},
        Case{4096, 4, 0.0F}, Case{1024, 2, 1e-5F}, Case{1000, 3, 1e-5F}, Case{17, 2, 0.1F},
        Case{16388, 2, 1e-6F}, Case{2560, 33, 1e-6F}}) {
    SCOPED_TRACE(std::to_string(width) + "x" + std::to_string(rows));
    const std::int64_t stride = width;
    const auto x_h = Normal(31, static_cast<std::size_t>(stride * rows), 2.0f, 0.5f);
    const auto w_h = Normal(32, static_cast<std::size_t>(width), 0.3f, 1.0f);
    ggml_tensor* x_all = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, stride, rows), x_h);
    ggml_tensor* x = ggml_view_2d(c(), x_all, width, rows, x_all->nb[1], 0);
    ggml_tensor* w = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), w_h);
    // The unfused nodes through the module's own recipes.
    ggml_tensor* unfused = ggml_mul(c(), ggml_rms_norm(c(), ggml_cont(c(), x), eps), w);
    Run({unfused});
    const auto want = Download(unfused);
    // GGML's fused norm and the fused conversion, each on its own nodes.
    const auto nodes = [&]() {
      ggml_tensor* norm = ggml_rms_norm(c(), x, eps);
      ggml_tensor* mul = ggml_mul(c(), norm, w);
      ggml_tensor* half = ggml_new_tensor_2d(c(), GGML_TYPE_F16, width, rows);
      ggml_tensor* copy = ggml_cpy(c(), mul, half);
      for (ggml_tensor* t : {norm, mul, half}) TensorArena::Bind(t, Allocate(ggml_nbytes(t)));
      const std::vector<ggml_tensor*> all = {norm, mul, half, copy};
      kg::BindViews(all);
      return std::array{norm, mul, copy};
    };
    const auto ggml_fused = nodes();
    ASSERT_TRUE(kg::RmsNormMul(launch(), ggml_fused[0], ggml_fused[1]).has_value());
    const auto ours = nodes();
    ASSERT_TRUE(kg::RmsNormMulF16Pairs(ours[0], ours[1], ours[2]));
    ASSERT_TRUE(kg::RunRmsNormMulF16(launch(), ours[0], ours[1], ours[2]).has_value());
    ExpectSame(Download(ours[1]), want, "F32 rows against the unfused nodes");
    ExpectSame(Download(ours[1]), Download(ggml_fused[1]), "F32 rows against the fused norm");
    const auto halves = Download<std::uint16_t>(ours[2]->src[1]);
    std::size_t differing = 0;
    for (std::size_t i = 0; i < halves.size(); ++i) {
      differing += halves[i] != ggml_fp32_to_fp16(want[i]);
    }
    EXPECT_EQ(differing, 0U) << "F16 rows against their RN conversion";
  }
}

TEST_F(Qwen38FusedTest, NormMulF16RefusesOverlapsAndOtherShapes) {
  ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 256, 4), Normal(41, 1024));
  ggml_tensor* w = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 256), Normal(42, 256));
  ggml_tensor* norm = ggml_rms_norm(c(), x, 1e-6F);
  ggml_tensor* mul = ggml_mul(c(), norm, w);
  TensorArena::Bind(norm, Allocate(ggml_nbytes(norm)));
  TensorArena::Bind(mul, Allocate(ggml_nbytes(mul)));
  // F16 rows over x's bytes: another block may still read them.
  ggml_tensor* over = ggml_new_tensor_2d(c(), GGML_TYPE_F16, 256, 4);
  over->data = x->data;
  ggml_tensor* copy = ggml_cpy(c(), mul, over);
  std::vector<ggml_tensor*> all = {norm, mul, over, copy};
  kg::BindViews(all);
  EXPECT_TRUE(kg::RmsNormMulF16Pairs(norm, mul, copy));
  EXPECT_EQ(FailedCode(kg::RunRmsNormMulF16(launch(), norm, mul, copy)), KernelError::kRejected);
  // A copy of something else, and a weight that is not one row.
  ggml_tensor* other = ggml_cpy(c(), x, ggml_new_tensor_2d(c(), GGML_TYPE_F16, 256, 4));
  EXPECT_FALSE(kg::RmsNormMulF16Pairs(norm, mul, other));
  ggml_tensor* w2 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 256, 4), Normal(43, 1024));
  ggml_tensor* mul2 = ggml_mul(c(), norm, w2);
  ggml_tensor* copy2 = ggml_cpy(c(), mul2, ggml_new_tensor_2d(c(), GGML_TYPE_F16, 256, 4));
  EXPECT_FALSE(kg::RmsNormMulF16Pairs(norm, mul2, copy2));
}

TEST_F(Qwen38FusedTest, MixIsTheUnfusedNodes) {
  for (const auto [width, hc, t, eps] : kHcNormCases) {
    SCOPED_TRACE(std::to_string(width) + "/" + std::to_string(hc) + "/" + std::to_string(t));
    const auto x_h = Streams(6, t, width, hc);
    const auto w_h = Normal(7, static_cast<std::size_t>(width * hc), 0.3f, 1.0f);
    const auto g_h = Normal(8, static_cast<std::size_t>(width * hc * t), 3.0f);
    ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, hc, t), x_h);
    ggml_tensor* w = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width * hc), w_h);
    ggml_tensor* g = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width * hc, t), g_h);
    // build_hc_mix's gate and fold, unfused.
    ggml_tensor* xn =
        ggml_mul(c(), ggml_reshape_2d(c(), ggml_rms_norm(c(), x, eps), width * hc, t), w);
    ggml_tensor* gated =
        ggml_reshape_3d(c(), ggml_mul(c(), xn, ggml_sigmoid(c(), g)), width, hc, t);
    const std::size_t row = ggml_row_size(GGML_TYPE_F32, width);
    ggml_tensor* unfused =
        ggml_cont(c(), ggml_view_2d(c(), gated, width, t, row * static_cast<std::size_t>(hc), 0));
    for (std::int64_t k = 1; k < hc; ++k) {
      unfused = ggml_add(c(), unfused,
                         ggml_view_2d(c(), gated, width, t, row * static_cast<std::size_t>(hc),
                                      row * static_cast<std::size_t>(k)));
    }
    unfused = ggml_scale(c(), unfused, 1.0f / static_cast<float>(hc));
    ggml_tensor* fused = kg::HcMix(c(), x, w, g, eps);
    Run({unfused, fused});
    EXPECT_EQ(PlannedFor(fused), kg::kHcMixName);
    const auto got = Download(fused);
    ExpectSame(got, Download(unfused), "mix t " + std::to_string(t));
    const std::vector<double> norm = NormReference(x_h, w_h, t, width, hc, eps);
    std::vector<double> want(got.size(), 0.0);
    for (std::int64_t r = 0; r < t; ++r) {
      for (std::int64_t k = 0; k < hc; ++k) {
        for (std::int64_t i = 0; i < width; ++i) {
          const auto at = static_cast<std::size_t>((((r * hc) + k) * width) + i);
          want[static_cast<std::size_t>((r * width) + i)] +=
              norm[at] * Sigmoid(g_h[at]) / static_cast<double>(hc);
        }
      }
    }
    ExpectNear(got, want, "mix t " + std::to_string(t));
  }
}

TEST_F(Qwen38FusedTest, HcNormAndFoldCrossThePhysicalGridWithIntactCanaries) {
  for (const bool many_streams : {false, true}) {
    const std::int64_t hc = many_streams ? 65536 : 9;
    const std::int64_t rows = many_streams ? 1 : 65536;
    auto* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, hc, rows),
                   std::vector<float>(static_cast<std::size_t>(hc * rows), 1.0F));
    auto* w = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, hc),
                   std::vector<float>(static_cast<std::size_t>(hc), 1.0F));
    auto* g = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hc, rows),
                   std::vector<float>(static_cast<std::size_t>(hc * rows), 0.0F));
    auto* norm = kg::HcNorm(c(), x, w, 0.0F, GGML_TYPE_F32);
    auto* mix = many_streams ? nullptr : kg::HcMix(c(), x, w, g, 0.0F);
    for (auto* node : {norm, mix}) {
      if (!node) continue;
      const auto bytes = ggml_nbytes(node);
      TensorArena::Bind(node, Allocate(bytes + 64));
      ASSERT_EQ(cudaMemset(node->data, 0x6b, bytes + 64), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      Run({node});
      const auto got = Download(node);
      EXPECT_TRUE(
          std::ranges::all_of(got, [&](float v) { return v == (node == norm ? 1.0F : 0.5F); }));
      std::array<unsigned char, 64> canary{};
      ASSERT_EQ(cudaMemcpy(canary.data(), static_cast<char*>(node->data) + bytes, canary.size(),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_TRUE(std::ranges::all_of(canary, [](auto v) { return v == 0x6b; }));
    }
  }
}

TEST_F(Qwen38FusedTest, HcNormAndFoldRefuseInvalidStorageAndOperands) {
  auto* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 257, 9, 2), Normal(123, 257 * 9 * 2));
  auto* w = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 257 * 9), Normal(124, 257 * 9));
  auto* g = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 257 * 9, 2), Normal(125, 257 * 9 * 2));
  auto* norm = kg::HcNorm(c(), x, w, 0.03F, GGML_TYPE_F32);
  auto* mix = kg::HcMix(c(), x, w, g, 0.03F);
  Run({norm, mix});
  for (auto* node : {norm, mix}) {
    const auto check = [&](const ggml_tensor* n) {
      return (node == norm ? kg::CheckHcNorm(n) : kg::CheckHcMix(n)).has_value();
    };
    ASSERT_TRUE(check(node));
    auto bad = *node;
    bad.data = x->data;
    EXPECT_FALSE(check(&bad));
    bad = *node;
    bad.data = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(node->data) + 1);
    EXPECT_FALSE(check(&bad));
    auto input = *x;
    input.ne[0] = INT64_MAX;
    bad = *node;
    bad.src[0] = &input;
    EXPECT_FALSE(check(&bad));
    input = *x;
    input.nb[1] += sizeof(float);
    EXPECT_FALSE(check(&bad));
    input = *x;
    input.data = reinterpret_cast<void*>(UINTPTR_MAX - 3);
    EXPECT_FALSE(check(&bad));
    bad = *node;
    bad.src[node == norm ? 2 : 3] = w;
    EXPECT_FALSE(check(&bad));
    input = *x;
    input.ne[0] = INT64_MAX;
    EXPECT_EQ(kg::HcNorm(c(), &input, w, 0.0F, GGML_TYPE_F32), nullptr);
    EXPECT_EQ(kg::HcMix(c(), &input, w, g, 0.0F), nullptr);
  }
}

TEST_F(Qwen38FusedTest, ExpertGluIsTheUnfusedNodes) {
  constexpr std::int64_t kFfn = 640;
  constexpr std::int64_t kUsed = 10;
  for (const std::int64_t t : {1, 7, 33}) {
    const auto gate_h = Normal(9, static_cast<std::size_t>(kFfn * kUsed * t), 3000.0f);
    const auto up_h = Normal(10, static_cast<std::size_t>(kFfn * kUsed * t), 3000.0f);
    const auto gs_h = ExpertScales(11);
    const auto us_h = ExpertScales(12);
    ggml_tensor* gate = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFfn, kUsed, t), gate_h);
    ggml_tensor* up = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFfn, kUsed, t), up_h);
    ggml_tensor* gs = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 512), gs_h);
    ggml_tensor* us = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 512), us_h);
    ggml_tensor* ids = Ids(kUsed, t, 13);
    ggml_tensor* unfused = ggml_swiglu_split(c(), ggml_mul(c(), gate, ScaleRows(gs, ids)),
                                             ggml_mul(c(), up, ScaleRows(us, ids)));
    ggml_tensor* fused = kg::MoeGlu(c(), gate, up, ids, gs, us);
    Run({unfused, fused});
    EXPECT_EQ(PlannedFor(fused), kg::kMoeGluName);
    const auto got = Download(fused);
    ExpectSame(got, Download(unfused), "glu t " + std::to_string(t));
    std::vector<double> want(got.size());
    for (std::int64_t r = 0; r < t; ++r) {
      for (std::int64_t j = 0; j < kUsed; ++j) {
        const auto e = static_cast<std::size_t>(Id(r, j));
        for (std::int64_t i = 0; i < kFfn; ++i) {
          const auto at = static_cast<std::size_t>((((r * kUsed) + j) * kFfn) + i);
          const double g = static_cast<double>(gate_h[at]) * gs_h[e];
          want[at] = g * Sigmoid(g) * (static_cast<double>(up_h[at]) * us_h[e]);
        }
      }
    }
    ExpectNear(got, want, "glu t " + std::to_string(t));
  }
}

TEST_F(Qwen38FusedTest, ExpertCombineIsTheUnfusedNodes) {
  constexpr std::int64_t kUsed = 10;
  for (const std::int64_t t : {1, 7, 33}) {
    const auto down_h = Normal(14, static_cast<std::size_t>(kWidth * kUsed * t), 2000.0f);
    const auto ds_h = ExpertScales(15);
    std::vector<float> w_h = Normal(16, static_cast<std::size_t>(kUsed * t), 0.05f, 0.1f);
    for (float& v : w_h) {
      v = std::abs(v);
    }
    const auto sh_h = Normal(17, static_cast<std::size_t>(kWidth * t), 0.3f);
    const auto sg_h = Normal(18, static_cast<std::size_t>(t), 2.0f);
    ggml_tensor* down = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, kUsed, t), down_h);
    ggml_tensor* ds = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 512), ds_h);
    ggml_tensor* weights = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kUsed, t), w_h);
    ggml_tensor* sh = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, t), sh_h);
    ggml_tensor* sg = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1, t), sg_h);
    ggml_tensor* ids = Ids(kUsed, t, 19);
    // build_moe_ffn's weighted sum and the gated shared expert, unfused.
    ggml_tensor* e = ggml_mul(c(), ggml_mul(c(), down, ScaleRows(ds, ids)), weights);
    ggml_tensor* unfused = ggml_view_2d(c(), e, kWidth, t, e->nb[2], 0);
    for (std::int64_t j = 1; j < kUsed; ++j) {
      unfused = ggml_add(
          c(), unfused,
          ggml_view_2d(c(), e, kWidth, t, e->nb[2], static_cast<std::size_t>(j) * e->nb[1]));
    }
    unfused = ggml_add(c(), unfused, ggml_mul(c(), sh, ggml_sigmoid(c(), sg)));
    ggml_tensor* fused = kg::MoeCombine(c(), down, ids, ds, weights, sh, sg);
    Run({unfused, fused});
    EXPECT_EQ(PlannedFor(fused), kg::kMoeCombineName);
    const auto got = Download(fused);
    ExpectSame(got, Download(unfused), "combine experts t " + std::to_string(t));
    std::vector<double> want(got.size());
    for (std::int64_t r = 0; r < t; ++r) {
      for (std::int64_t i = 0; i < kWidth; ++i) {
        double sum = 0.0;
        for (std::int64_t j = 0; j < kUsed; ++j) {
          sum += static_cast<double>(
                     down_h[static_cast<std::size_t>((((r * kUsed) + j) * kWidth) + i)]) *
                 ds_h[static_cast<std::size_t>(Id(r, j))] *
                 w_h[static_cast<std::size_t>((r * kUsed) + j)];
        }
        const auto at = static_cast<std::size_t>((r * kWidth) + i);
        want[at] = sum + (sh_h[at] * Sigmoid(sg_h[static_cast<std::size_t>(r)]));
      }
    }
    ExpectNear(got, want, "combine experts t " + std::to_string(t));
  }
}

// Experts without global scales (a GGUF checkpoint's): the combine's
// unscaled form is GGML's unfused nodes without the scale's product, bit
// for bit.
TEST_F(Qwen38FusedTest, UnscaledExpertCombineIsTheUnfusedNodes) {
  constexpr std::int64_t kUsed = 10;
  for (const std::int64_t t : {1, 7, 33}) {
    const auto down_h = Normal(24, static_cast<std::size_t>(kWidth * kUsed * t), 2.0f);
    std::vector<float> w_h = Normal(25, static_cast<std::size_t>(kUsed * t), 0.05f, 0.1f);
    for (float& v : w_h) {
      v = std::abs(v);
    }
    const auto sh_h = Normal(26, static_cast<std::size_t>(kWidth * t), 0.3f);
    const auto sg_h = Normal(27, static_cast<std::size_t>(t), 2.0f);
    ggml_tensor* down = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, kUsed, t), down_h);
    ggml_tensor* weights = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kUsed, t), w_h);
    ggml_tensor* sh = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, t), sh_h);
    ggml_tensor* sg = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1, t), sg_h);
    ggml_tensor* ids = Ids(kUsed, t, 28);
    ggml_tensor* e = ggml_mul(c(), down, weights);
    ggml_tensor* unfused = ggml_view_2d(c(), e, kWidth, t, e->nb[2], 0);
    for (std::int64_t j = 1; j < kUsed; ++j) {
      unfused = ggml_add(
          c(), unfused,
          ggml_view_2d(c(), e, kWidth, t, e->nb[2], static_cast<std::size_t>(j) * e->nb[1]));
    }
    unfused = ggml_add(c(), unfused, ggml_mul(c(), sh, ggml_sigmoid(c(), sg)));
    ggml_tensor* fused = kg::MoeCombine(c(), down, ids, nullptr, weights, sh, sg);
    Run({unfused, fused});
    EXPECT_EQ(PlannedFor(fused), kg::kMoeCombineName);
    ExpectSame(Download(fused), Download(unfused), "unscaled combine t " + std::to_string(t));
  }
}

// The BF16 product over activations converted once is GGML's cuBLAS
// product over the F32 activations, at the mixer's and the router's shapes.
TEST_F(Qwen38FusedTest, Bf16ProductIsGgmlsCublasProduct) {
  for (const auto& [k, n] : {std::pair{std::int64_t{10240}, std::int64_t{320}},
                             {std::int64_t{2560}, std::int64_t{512}},
                             {std::int64_t{10240}, std::int64_t{4}}}) {
    constexpr std::int64_t t = 33;
    const auto w_f = Normal(20, static_cast<std::size_t>(k * n), 0.02f);
    std::vector<std::uint16_t> w_h(w_f.size());
    std::ranges::transform(w_f, w_h.begin(), Bf16Bits);
    const auto x_h = Normal(21, static_cast<std::size_t>(k * t));
    ggml_tensor* w = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, k, n), w_h);
    ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, k, t), x_h);
    ggml_tensor* ggml_product = ggml_mul_mat(c(), w, x);
    ggml_tensor* converted = kg::ToBf16(c(), x);
    ggml_tensor* fused = kg::GemmBf16(c(), w, converted);
    Run({ggml_product, fused});
    EXPECT_EQ(PlannedFor(ggml_product), kg::kMulMatCublas);
    const std::string what = "bf16 product " + std::to_string(k) + "x" + std::to_string(n);
    const auto got = Download(fused);
    const auto cublas = Download(ggml_product);
    std::vector<double> want(got.size(), 0.0);
    for (std::int64_t r = 0; r < t; ++r) {
      for (std::int64_t o = 0; o < n; ++o) {
        double sum = 0.0;
        for (std::int64_t i = 0; i < k; ++i) {
          sum += static_cast<double>(FromBf16(w_h[static_cast<std::size_t>((o * k) + i)])) *
                 FromBf16(Bf16Bits(x_h[static_cast<std::size_t>((r * k) + i)]));
        }
        want[static_cast<std::size_t>((r * n) + o)] = sum;
      }
    }
    ExpectNear(cublas, want, what + " (cublas)");
    ExpectNear(got, want, what);
  }
}

// The draft-head experiment retains the F32-input vector arithmetic after
// BF16 round-to-nearest-even and exact widening: the widened input plans
// the same product kernel as the rounded vector does (whichever the device's
// capabilities select) and matches it bit for bit, within the FP64 bound.
// Include halfway cases, signed zero and a partial output tile, independently
// of the graph.
TEST_F(Qwen38FusedTest, RoundedDraftInputKeepsTheOriginalVectorProduct) {
  constexpr std::int64_t kRows = 260;
  auto x_h = Normal(231, static_cast<std::size_t>(kWidth));
  std::size_t at = 0;
  for (const std::uint32_t bits : {0x3F808000U, 0x3F818000U, 0xBF808000U, 0xBF818000U, 0x00000000U,
                                   0x80000000U, 0x00018000U, 0x80018000U}) {
    x_h[at++] = std::bit_cast<float>(bits);
  }
  std::vector<float> rounded_h(x_h.size());
  std::ranges::transform(x_h, rounded_h.begin(), [](float v) { return FromBf16(Bf16Bits(v)); });
  const auto w_f = Normal(232, static_cast<std::size_t>(kWidth * kRows), 0.02f);
  std::vector<std::uint16_t> w_h(w_f.size());
  std::ranges::transform(w_f, w_h.begin(), Bf16Bits);
  ggml_tensor* w = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kWidth, kRows), w_h);
  ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, 1), x_h);
  ggml_tensor* expected = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, 1), rounded_h);
  ggml_tensor* zero = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 1), std::vector<std::int32_t>{0});
  ggml_tensor* widened = ggml_get_rows(c(), kg::ToBf16(c(), x), zero);
  ggml_tensor* got = ggml_mul_mat(c(), w, widened);
  ggml_tensor* control = ggml_mul_mat(c(), w, expected);
  Run({got, control});
  EXPECT_EQ(PlannedFor(got), PlannedFor(control));
  ExpectSame(Download(widened), rounded_h, "draft BF16 round/widen");
  const auto product = Download(got);
  ExpectSame(product, Download(control), "original vector product over rounded input");
  std::vector<double> want(static_cast<std::size_t>(kRows), 0.0);
  for (std::int64_t o = 0; o < kRows; ++o) {
    double sum = 0.0;
    for (std::int64_t i = 0; i < kWidth; ++i) {
      sum += static_cast<double>(FromBf16(w_h[static_cast<std::size_t>((o * kWidth) + i)])) *
             rounded_h[static_cast<std::size_t>(i)];
    }
    want[static_cast<std::size_t>(o)] = sum;
  }
  ExpectNear(product, want, "vector product over rounded input");
  // Run() binds GGML's vector product; the product the device plans may be
  // another kernel (llmp.mul_mat.bf16_vec on BF16-MMA parts). It too keeps
  // the rounded input's arithmetic, bit for bit.
  const std::string planned = PlannedFor(got);
  Poison(got);
  Poison(control);
  RunAs(got, planned);
  RunAs(control, planned);
  const auto planned_product = Download(got);
  ExpectSame(planned_product, Download(control), planned + " over rounded input");
  ExpectNear(planned_product, want, planned + " over rounded input");
}

// Llmpalooza's column-blocked recurrence is upstream's gated_delta_net bit for
// bit at Qwen3.8's shape (16 query/key and 48 value heads of 128, q, k and v
// viewed out of the convolution's output as the graph views them), and
// within the default bound of the FP64 recurrence.
TEST_F(Qwen38FusedTest, GatedDeltaNetColumnsIsUpstreamsRecurrence) {
  constexpr std::int64_t kS = 128;
  constexpr std::int64_t kHk = 16;
  constexpr std::int64_t kHv = 48;
  constexpr std::int64_t kChannels = kS * ((2 * kHk) + kHv);
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  for (const std::int64_t tokens : {1, 6, 40}) {
    // The convolution's output [channels, tokens]: q, k (unit-norm rows, as
    // the graph's L2 norm leaves them) and v.
    std::vector<float> conv = Normal(131, n(kChannels * tokens));
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t head = 0; head < 2 * kHk; ++head) {
        float* row = conv.data() + n((t * kChannels) + (head * kS));
        double norm = 0.0;
        for (std::int64_t i = 0; i < kS; ++i) {
          norm += static_cast<double>(row[i]) * row[i];
        }
        for (std::int64_t i = 0; i < kS; ++i) {
          row[i] = static_cast<float>(row[i] / std::sqrt(norm));
        }
      }
    }
    std::vector<float> g = Normal(134, n(kHv * tokens), 0.5f, -1.0f);
    for (float& v : g) {
      v = -std::abs(v);  // a log decay
    }
    std::vector<float> beta = Normal(135, n(kHv * tokens), 0.2f, 0.5f);
    for (float& v : beta) {
      v = std::clamp(v, 0.0f, 1.0f);
    }
    const std::vector<float> state = Normal(136, n(kS * kS * kHv), 0.1f);
    ggml_tensor* c_all = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kChannels, tokens), conv);
    const std::size_t head = ggml_row_size(GGML_TYPE_F32, kS);
    const std::size_t token = c_all->nb[1];
    ggml_tensor* tq =
        ggml_view_4d(c(), c_all, kS, kHk, tokens, 1, head, token, token * n(tokens), 0);
    ggml_tensor* tk =
        ggml_view_4d(c(), c_all, kS, kHk, tokens, 1, head, token, token * n(tokens), head * n(kHk));
    ggml_tensor* tv = ggml_view_4d(c(), c_all, kS, kHv, tokens, 1, head, token, token * n(tokens),
                                   head * n(2 * kHk));
    ggml_tensor* tg = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), g);
    ggml_tensor* tb = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), beta);
    ggml_tensor* ts = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kS, kS, kHv, 1), state);
    ggml_tensor* upstream = ggml_gated_delta_net_ext(c(), tq, tk, tv, tg, tb, ts, nullptr, nullptr,
                                                     nullptr, nullptr, false);
    ggml_tensor* columns = ggml_gated_delta_net_ext(c(), tq, tk, tv, tg, tb, ts, nullptr, nullptr,
                                                    nullptr, nullptr, false);
    ggml_tensor* lanes = ggml_gated_delta_net_ext(c(), tq, tk, tv, tg, tb, ts, nullptr, nullptr,
                                                  nullptr, nullptr, false);
    for (ggml_tensor* out : {upstream, columns, lanes}) {
      TensorArena::Bind(out, Allocate(ggml_nbytes(out)));
    }
    const std::vector<ggml_tensor*> views = {tq, tk, tv};
    kg::BindViews(views);
    // The plan takes the lanes kernel past 16 tokens (prefill), the columns
    // kernel below.
    EXPECT_EQ(PlannedFor(columns), tokens > kg::kGatedDeltaNetLanesTokens
                                       ? kg::kGatedDeltaNetLanesName
                                       : kg::kGatedDeltaNetColumnsName);
    ASSERT_TRUE(kg::GatedDeltaNet(launch(), upstream).has_value());
    ASSERT_TRUE(kg::RunGatedDeltaNetColumns(launch(), columns).has_value());
    ASSERT_TRUE(kg::RunGatedDeltaNetLanes(launch(), lanes).has_value());
    const auto got = Download(columns);
    const std::string what = "gated_delta_net x " + std::to_string(tokens);
    const auto want_upstream = Download(upstream);
    ExpectSame(got, want_upstream, what);
    // The lanes kernel sums in another order: against upstream's, within
    // F32 rounding of those sums (NMSE 1e-12), and as close to FP64.
    const auto got_lanes = Download(lanes);
    const std::vector<double> upstream_d(want_upstream.begin(), want_upstream.end());
    EXPECT_LE(Nmse(got_lanes, upstream_d), 1e-12) << what << " (lanes)";
    std::cout << what << " (lanes): NMSE " << Nmse(got_lanes, upstream_d)
              << " against upstream's\n";
    // The FP64 recurrence: S[i][col] at state[(h · S + col) · S + i], value
    // head h reading query/key head h mod 16; the attention [S, Hv, tokens],
    // then the final state.
    std::vector<double> want(got.size());
    const double scale = 1.0 / std::sqrt(static_cast<double>(kS));
    for (std::int64_t h = 0; h < kHv; ++h) {
      std::vector<double> s(state.begin() + static_cast<std::ptrdiff_t>(h * kS * kS),
                            state.begin() + static_cast<std::ptrdiff_t>((h + 1) * kS * kS));
      for (std::int64_t t = 0; t < tokens; ++t) {
        const double decay = std::exp(static_cast<double>(g[n((t * kHv) + h)]));
        const double b = beta[n((t * kHv) + h)];
        const float* qt = conv.data() + n((t * kChannels) + ((h % kHk) * kS));
        const float* kt = qt + (kHk * kS);
        const float* vt = conv.data() + n((t * kChannels) + (((2 * kHk) + h) * kS));
        for (std::int64_t col = 0; col < kS; ++col) {
          double kv = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) {
            kv += s[n((col * kS) + i)] * kt[i];
          }
          const double delta = (vt[col] - (decay * kv)) * b;
          double attn = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) {
            double& cell = s[n((col * kS) + i)];
            cell = (decay * cell) + (kt[i] * delta);
            attn += cell * qt[i];
          }
          want[n(((t * kHv) + h) * kS) + n(col)] = attn * scale;
        }
      }
      std::ranges::copy(
          s, want.begin() + static_cast<std::ptrdiff_t>((kS * kHv * tokens) + (h * kS * kS)));
    }
    ExpectNear(got, want, what);
    ExpectNear(got_lanes, want, what + " (lanes)");
  }
}

// The chunked recurrence (llmp.gated_delta_net.chunked) against the FP64
// token recurrence at Qwen3.8's shape (16 query/key and 48 value heads of
// 128 viewed out of the convolution's output, tiled), over whole and partial
// 64-token chunks and a nonzero state: its products take every operand as
// a BF16 pair (hi + lo, three MMAs) and v in F32, so its error is about
// 16-bit rounding's (NMSE about 6e-11 measured on GB10 and sm_86,
// against 4e-15 for the F32 lanes kernel and 1.6e-5 for BF16 operands),
// bounded here at 2e-10, and it does not grow with the chunks. A weak decay (g in [-0.05, 0], some
// exactly 0) keeps every earlier token of a chunk and the carried state visible, so the inverse's
// off-diagonal blocks and the chunk-end decay are exercised. The plan takes it from 64 tokens.
TEST_F(Qwen38FusedTest, GatedDeltaNetChunkedIsTheRecurrenceInBf16Pairs) {
  constexpr std::int64_t kS = 128;
  constexpr std::int64_t kHk = 16;
  constexpr std::int64_t kHv = 48;
  constexpr std::int64_t kChannels = kS * ((2 * kHk) + kHv);
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  // Modes: 0 the gate as drawn, 1 weak decay, 2 strong decay (g x 20), 3 a
  // zero carried state; 65 and 127 tokens end in 1- and 63-row chunks.
  for (const auto [tokens, mode] : {std::pair<std::int64_t, int>{64, 0},
                                    {100, 0},
                                    {1000, 0},
                                    {65, 3},
                                    {127, 1},
                                    {129, 2},
                                    {200, 1},
                                    {1000, 1}}) {
    const bool weak = mode == 1;
    std::vector<float> conv = Normal(231, n(kChannels * tokens));
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t head = 0; head < 2 * kHk; ++head) {
        float* row = conv.data() + n((t * kChannels) + (head * kS));
        double norm = 0.0;
        for (std::int64_t i = 0; i < kS; ++i) norm += static_cast<double>(row[i]) * row[i];
        for (std::int64_t i = 0; i < kS; ++i) row[i] = static_cast<float>(row[i] / std::sqrt(norm));
      }
    }
    std::vector<float> g = Normal(234, n(kHv * tokens), 0.5f, -1.0f);
    for (float& v : g) v = -std::abs(v);
    if (weak) {
      for (std::size_t i = 0; i < g.size(); ++i)
        g[i] = i % 7 == 0 ? 0.0f : 0.05f * std::max(g[i], -1.0f);
    }
    if (mode == 2) {
      for (float& v : g) v *= 20.0f;
    }
    std::vector<float> beta = Normal(235, n(kHv * tokens), 0.2f, 0.5f);
    for (float& v : beta) v = std::clamp(v, 0.0f, 1.0f);
    std::vector<float> state = Normal(236, n(kS * kS * kHv), 0.1f);
    if (mode == 3) std::fill(state.begin(), state.end(), 0.0f);
    ggml_tensor* c_all = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kChannels, tokens), conv);
    const std::size_t head = ggml_row_size(GGML_TYPE_F32, kS);
    const std::size_t token = c_all->nb[1];
    ggml_tensor* tq =
        ggml_view_4d(c(), c_all, kS, kHk, tokens, 1, head, token, token * n(tokens), 0);
    ggml_tensor* tk =
        ggml_view_4d(c(), c_all, kS, kHk, tokens, 1, head, token, token * n(tokens), head * n(kHk));
    ggml_tensor* tv = ggml_view_4d(c(), c_all, kS, kHv, tokens, 1, head, token, token * n(tokens),
                                   head * n(2 * kHk));
    ggml_tensor* tg = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), g);
    ggml_tensor* tb = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), beta);
    ggml_tensor* ts = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kS, kS, kHv, 1), state);
    ggml_tensor* chunked = ggml_gated_delta_net_ext(c(), tq, tk, tv, tg, tb, ts, nullptr, nullptr,
                                                    nullptr, nullptr, false);
    TensorArena::Bind(chunked, Allocate(ggml_nbytes(chunked)));
    const std::vector<ggml_tensor*> views = {tq, tk, tv};
    kg::BindViews(views);
    EXPECT_EQ(PlannedFor(chunked), kg::kGatedDeltaNetChunkedName);
    ASSERT_TRUE(kg::RunGatedDeltaNetChunked(launch(), chunked).has_value());
    const auto got = Download(chunked);
    std::vector<double> want(got.size());
    const double scale = 1.0 / std::sqrt(static_cast<double>(kS));
    for (std::int64_t h = 0; h < kHv; ++h) {
      std::vector<double> s(state.begin() + static_cast<std::ptrdiff_t>(h * kS * kS),
                            state.begin() + static_cast<std::ptrdiff_t>((h + 1) * kS * kS));
      for (std::int64_t t = 0; t < tokens; ++t) {
        const double decay = std::exp(static_cast<double>(g[n((t * kHv) + h)]));
        const double b = beta[n((t * kHv) + h)];
        const float* qt = conv.data() + n((t * kChannels) + ((h % kHk) * kS));
        const float* kt = qt + (kHk * kS);
        const float* vt = conv.data() + n((t * kChannels) + (((2 * kHk) + h) * kS));
        for (std::int64_t col = 0; col < kS; ++col) {
          double kv = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) kv += s[n((col * kS) + i)] * kt[i];
          const double delta = (vt[col] - (decay * kv)) * b;
          double attn = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) {
            double& cell = s[n((col * kS) + i)];
            cell = (decay * cell) + (kt[i] * delta);
            attn += cell * qt[i];
          }
          want[n(((t * kHv) + h) * kS) + n(col)] = attn * scale;
        }
      }
      std::ranges::copy(
          s, want.begin() + static_cast<std::ptrdiff_t>((kS * kHv * tokens) + (h * kS * kS)));
    }
    const std::size_t attn_size = n(kS * kHv * tokens);
    const std::vector<float> got_attn(got.begin(),
                                      got.begin() + static_cast<std::ptrdiff_t>(attn_size));
    const std::vector<double> want_attn(want.begin(),
                                        want.begin() + static_cast<std::ptrdiff_t>(attn_size));
    const std::vector<float> got_state(got.begin() + static_cast<std::ptrdiff_t>(attn_size),
                                       got.end());
    const std::vector<double> want_state(want.begin() + static_cast<std::ptrdiff_t>(attn_size),
                                         want.end());
    const std::string what = "chunked gated_delta_net x " + std::to_string(tokens) +
                             (mode == 1   ? " (weak decay)"
                              : mode == 2 ? " (strong decay)"
                              : mode == 3 ? " (zero state)"
                                          : "");
    EXPECT_LE(Nmse(got_attn, want_attn), 2e-10) << what << " (attention)";
    EXPECT_LE(Nmse(got_state, want_state), 2e-10) << what << " (state)";
    std::cout << what << ": NMSE attention " << Nmse(got_attn, want_attn) << ", state "
              << Nmse(got_state, want_state) << " against FP64\n";
  }
}

// fast-llama.cpp RE-008: parallel F32 warp scan rounds [-2147483648, -640, -256, -32] at tokens
// 64..67 so gc[3] - gc[2] = +256 -> expf(256) = +inf -> NaN. Verify valid rows (68, 80),
// padding (67), ultra-extreme (-1e20), finite mixed-sign, and overflowing mixed-sign controls
// against the scalar FP64 reference on both single-CTA and cluster kernels.
TEST_F(Qwen38FusedTest, GatedDeltaNetChunkedRoundedDecayMatchesReference) {
  constexpr std::int64_t kS = 128;
  constexpr std::int64_t kHk = 16;
  constexpr std::int64_t kHv = 48;
  constexpr std::int64_t kChannels = kS * ((2 * kHk) + kHv);
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };

  struct Case {
    const char* name;
    std::int64_t tokens;
    std::vector<float> tail_g;
    bool mixed_sign_control;
  };
  const std::vector<Case> cases = {
      {"re008_68", 68, {-2147483648.0f, -640.0f, -256.0f, -32.0f}, false},
      {"re008_80", 80, {-2147483648.0f, -640.0f, -256.0f, -32.0f}, false},
      {"re008_pad67", 67, {-2147483648.0f, -640.0f, -256.0f}, false},
      {"extreme_neg_68", 68, {-1.0e20f, -640.0f, -256.0f, -32.0f}, false},
      {"safe_scan_68", 68, {-200.0f, -1.0e-5f, -1.0e-5f, -1.0e-5f}, false},
      {"mixed_sign_finite_68", 68, {-200.0f, 10.0f, -10.0f, 4.0f}, false},
      {"mixed_sign_overflow_68", 68, {-2147483648.0f, 120.0f, -120.0f, 32.0f}, true},
  };

  const auto facts = llmp::providers::QueryDeviceFacts(launch().device());
  ASSERT_TRUE(facts.has_value());
  std::vector<kg::GdnClusterPolicy> policies = {kg::GdnClusterPolicy::kDisable};
  if (facts->clusters) {
    policies.push_back(kg::GdnClusterPolicy::kForce);
  }

  for (const auto& tc : cases) {
    std::vector<float> conv = Normal(251, n(kChannels * tc.tokens));
    for (std::int64_t t = 0; t < tc.tokens; ++t) {
      for (std::int64_t head = 0; head < 2 * kHk; ++head) {
        float* row = conv.data() + n((t * kChannels) + (head * kS));
        double norm = 0.0;
        for (std::int64_t i = 0; i < kS; ++i) norm += static_cast<double>(row[i]) * row[i];
        for (std::int64_t i = 0; i < kS; ++i) row[i] = static_cast<float>(row[i] / std::sqrt(norm));
      }
    }
    std::vector<float> g = Normal(254, n(kHv * tc.tokens), 0.25f, -0.5f);
    for (float& v : g) v = -std::abs(v);
    for (std::size_t i = 0; i < tc.tail_g.size(); ++i) {
      const std::int64_t t = 64 + static_cast<std::int64_t>(i);
      for (std::int64_t h = 0; h < kHv; ++h) {
        g[n((t * kHv) + h)] = tc.tail_g[i];
      }
    }
    std::vector<float> beta = Normal(255, n(kHv * tc.tokens), 0.2f, 0.5f);
    for (float& v : beta) v = std::clamp(v, 0.0f, 1.0f);
    std::vector<float> state = Normal(256, n(kS * kS * kHv), 0.1f);

    ggml_tensor* c_all = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kChannels, tc.tokens), conv);
    const std::size_t head = ggml_row_size(GGML_TYPE_F32, kS);
    const std::size_t token = c_all->nb[1];
    ggml_tensor* tq =
        ggml_view_4d(c(), c_all, kS, kHk, tc.tokens, 1, head, token, token * n(tc.tokens), 0);
    ggml_tensor* tk = ggml_view_4d(c(), c_all, kS, kHk, tc.tokens, 1, head, token,
                                   token * n(tc.tokens), head * n(kHk));
    ggml_tensor* tv = ggml_view_4d(c(), c_all, kS, kHv, tc.tokens, 1, head, token,
                                   token * n(tc.tokens), head * n(2 * kHk));
    ggml_tensor* tg = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tc.tokens, 1), g);
    ggml_tensor* tb = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tc.tokens, 1), beta);
    ggml_tensor* ts = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kS, kS, kHv, 1), state);
    ggml_tensor* chunked = ggml_gated_delta_net_ext(c(), tq, tk, tv, tg, tb, ts, nullptr, nullptr,
                                                    nullptr, nullptr, false);
    TensorArena::Bind(chunked, Allocate(ggml_nbytes(chunked)));
    const std::vector<ggml_tensor*> views = {tq, tk, tv};
    kg::BindViews(views);

    // Scalar FP64 reference.
    std::vector<double> want(n(kS * kHv * tc.tokens) + n(kS * kS * kHv));
    const double scale = 1.0 / std::sqrt(static_cast<double>(kS));
    for (std::int64_t h = 0; h < kHv; ++h) {
      std::vector<double> s(state.begin() + static_cast<std::ptrdiff_t>(h * kS * kS),
                            state.begin() + static_cast<std::ptrdiff_t>((h + 1) * kS * kS));
      for (std::int64_t t = 0; t < tc.tokens; ++t) {
        const double decay = std::exp(static_cast<double>(g[n((t * kHv) + h)]));
        const double b = beta[n((t * kHv) + h)];
        const float* qt = conv.data() + n((t * kChannels) + ((h % kHk) * kS));
        const float* kt = qt + (kHk * kS);
        const float* vt = conv.data() + n((t * kChannels) + (((2 * kHk) + h) * kS));
        for (std::int64_t col = 0; col < kS; ++col) {
          double kv = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) kv += s[n((col * kS) + i)] * kt[i];
          const double delta = (vt[col] - (decay * kv)) * b;
          double attn = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) {
            double& cell = s[n((col * kS) + i)];
            cell = (decay * cell) + (kt[i] * delta);
            attn += cell * qt[i];
          }
          want[n(((t * kHv) + h) * kS) + n(col)] = attn * scale;
        }
      }
      std::ranges::copy(
          s, want.begin() + static_cast<std::ptrdiff_t>((kS * kHv * tc.tokens) + (h * kS * kS)));
    }
    const std::size_t attn_size = n(kS * kHv * tc.tokens);

    for (const auto policy : policies) {
      ASSERT_TRUE(kg::RunGatedDeltaNetChunked(launch(), chunked, policy).has_value())
          << tc.name;
      const auto got = Download(chunked);
      const std::string what =
          std::string(tc.name) +
          (policy == kg::GdnClusterPolicy::kForce ? " (cluster)" : " (single)");
      if (tc.mixed_sign_control) {
        // Mixed-sign overflow control: tokens 0..63 must still match the FP64 reference
        // accurately, while expf(+120) at token 65 overflows F32 (positive gate not clamped).
        const std::size_t prefix_size = n(64 * kHv * kS);
        for (std::size_t i = 0; i < prefix_size; ++i) {
          ASSERT_TRUE(std::isfinite(got[i])) << what << " non-finite prefix at " << i;
        }
        const std::vector<float> got_prefix(got.begin(),
                                            got.begin() + static_cast<std::ptrdiff_t>(prefix_size));
        const std::vector<double> want_prefix(
            want.begin(), want.begin() + static_cast<std::ptrdiff_t>(prefix_size));
        EXPECT_LE(Nmse(got_prefix, want_prefix), 2e-10) << what << " (prefix 0..63)";
        bool saw_nonfinite = false;
        for (std::size_t i = n(65 * kHv * kS); i < n(66 * kHv * kS); ++i) {
          if (!std::isfinite(got[i])) {
            saw_nonfinite = true;
            break;
          }
        }
        EXPECT_TRUE(saw_nonfinite) << what << " expected positive-gate overflow";
        continue;
      }
      for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << what << " non-finite at " << i;
      }
      const std::vector<float> got_attn(got.begin(),
                                        got.begin() + static_cast<std::ptrdiff_t>(attn_size));
      const std::vector<double> want_attn(want.begin(),
                                          want.begin() + static_cast<std::ptrdiff_t>(attn_size));
      const std::vector<float> got_state(got.begin() + static_cast<std::ptrdiff_t>(attn_size),
                                         got.end());
      const std::vector<double> want_state(want.begin() + static_cast<std::ptrdiff_t>(attn_size),
                                           want.end());
      EXPECT_LE(Nmse(got_attn, want_attn), 2e-10) << what << " (attention)";
      EXPECT_LE(Nmse(got_state, want_state), 2e-10) << what << " (state)";
    }
  }
}

// llmp.gdn.chunk (GDNP2): the convolution in the chunked recurrence's loads.
// Against FP64 (the convolution over the history then the rows, SiLU, the
// q and k heads' L2 norms, then the token recurrence with value head h
// reading key head h / 3 key-grouped, h % 16 tiled) within the chunked
// kernel's bound (2e-10), for F32 and BF16 rows, whole and partial last
// chunks, a nonzero history and state; and, tiled, bit for bit the unfused
// pair it replaces (llmp.gdn.conv, then llmp.gated_delta_net.chunked over the
// convolution's views): the same arithmetic, only its loads moved.
TEST_F(Qwen38FusedTest, GdnChunkIsTheConvolutionAndChunkedRecurrence) {
  constexpr std::int64_t kS = 128;
  constexpr std::int64_t kHk = 16;
  constexpr std::int64_t kHv = 48;
  constexpr std::int64_t kChannels = kS * ((2 * kHk) + kHv);
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  const float eps = kEps / static_cast<float>(kS);
  const float l2 = 1.0f / std::sqrt(static_cast<float>(kS));
  for (const auto [tokens, bf16, grouped] : {std::tuple<std::int64_t, bool, bool>{64, false, false},
                                             {129, false, true},
                                             {100, true, false},
                                             {200, true, true},
                                             {1000, false, false},
                                             {1000, false, true}}) {
    std::vector<float> rows = Normal(241 + n(tokens), n(kChannels * tokens));
    std::vector<std::uint16_t> rows16;
    if (bf16) {
      rows16.resize(rows.size());
      for (std::size_t i = 0; i < rows.size(); ++i) {
        rows16[i] = Bf16Bits(rows[i]);
        rows[i] = FromBf16(rows16[i]);
      }
    }
    const std::vector<float> history = Normal(242, n(3 * kChannels));
    const std::vector<float> weight = Normal(243, n(4 * kChannels), 0.5f);
    std::vector<float> g = Normal(244, n(kHv * tokens), 0.5f, -1.0f);
    for (float& v : g) v = -std::abs(v);
    std::vector<float> beta = Normal(245, n(kHv * tokens), 0.2f, 0.5f);
    for (float& v : beta) v = std::clamp(v, 0.0f, 1.0f);
    const std::vector<float> state = Normal(246, n(kS * kS * kHv), 0.1f);
    ggml_tensor* x = bf16 ? Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kChannels, tokens), rows16)
                          : Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kChannels, tokens), rows);
    ggml_tensor* th = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kChannels, 1), history);
    ggml_tensor* tw = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kChannels), weight);
    ggml_tensor* tg = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), g);
    ggml_tensor* tb = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), beta);
    ggml_tensor* ts = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kS, kS, kHv, 1), state);
    ggml_tensor* fused = kg::GdnChunk(c(), x, th, tw, tg, tb, ts, kHk, grouped, eps, l2);
    TensorArena::Bind(fused, Allocate(ggml_nbytes(fused)));
    ASSERT_TRUE(kg::CheckGdnChunk(fused).has_value());
    ASSERT_TRUE(kg::RunGdnChunk(launch(), fused).has_value());
    const auto got = Download(fused);
    // FP64: the convolution's output, then the recurrence.
    std::vector<double> conv(n(kChannels * tokens));
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t ch = 0; ch < kChannels; ++ch) {
        double sum = 0.0;
        for (std::int64_t j = 0; j < 4; ++j) {
          const std::int64_t tau = t + j;  // time in the history-then-rows sequence
          const double in =
              tau < 3 ? history[n((ch * 3) + tau)] : rows[n(((tau - 3) * kChannels) + ch)];
          sum += in * weight[n((ch * 4) + j)];
        }
        conv[n((t * kChannels) + ch)] = sum / (1.0 + std::exp(-sum));
      }
      for (std::int64_t head = 0; head < 2 * kHk; ++head) {
        double* row = conv.data() + n((t * kChannels) + (head * kS));
        double ss = 0.0;
        for (std::int64_t i = 0; i < kS; ++i) ss += row[i] * row[i];
        const double inv = l2 / std::sqrt((ss / kS) + eps);
        for (std::int64_t i = 0; i < kS; ++i) row[i] *= inv;
      }
    }
    std::vector<double> want(got.size());
    const double scale = 1.0 / std::sqrt(static_cast<double>(kS));
    for (std::int64_t h = 0; h < kHv; ++h) {
      const std::int64_t hq = grouped ? h / (kHv / kHk) : h % kHk;
      std::vector<double> s(state.begin() + static_cast<std::ptrdiff_t>(h * kS * kS),
                            state.begin() + static_cast<std::ptrdiff_t>((h + 1) * kS * kS));
      for (std::int64_t t = 0; t < tokens; ++t) {
        const double decay = std::exp(static_cast<double>(g[n((t * kHv) + h)]));
        const double b = beta[n((t * kHv) + h)];
        const double* qt = conv.data() + n((t * kChannels) + (hq * kS));
        const double* kt = qt + (kHk * kS);
        const double* vt = conv.data() + n((t * kChannels) + (((2 * kHk) + h) * kS));
        for (std::int64_t col = 0; col < kS; ++col) {
          double kv = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) kv += s[n((col * kS) + i)] * kt[i];
          const double delta = (vt[col] - (decay * kv)) * b;
          double attn = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) {
            double& cell = s[n((col * kS) + i)];
            cell = (decay * cell) + (kt[i] * delta);
            attn += cell * qt[i];
          }
          want[n(((t * kHv) + h) * kS) + n(col)] = attn * scale;
        }
      }
      std::ranges::copy(
          s, want.begin() + static_cast<std::ptrdiff_t>((kS * kHv * tokens) + (h * kS * kS)));
    }
    const std::size_t attn_size = n(kS * kHv * tokens);
    const auto at = [](const auto& v, std::size_t from, std::size_t to) {
      using T = typename std::decay_t<decltype(v)>::value_type;
      return std::vector<T>(v.begin() + static_cast<std::ptrdiff_t>(from),
                            v.begin() + static_cast<std::ptrdiff_t>(to));
    };
    const std::string what = "gdn chunk x " + std::to_string(tokens) + (bf16 ? " BF16" : " F32") +
                             (grouped ? " key-grouped" : " tiled");
    const double attn_nmse = Nmse(at(got, 0, attn_size), at(want, 0, attn_size));
    const double state_nmse =
        Nmse(at(got, attn_size, got.size()), at(want, attn_size, want.size()));
    EXPECT_LE(attn_nmse, 2e-10) << what << " (attention)";
    EXPECT_LE(state_nmse, 2e-10) << what << " (state)";
    std::cout << what << ": NMSE attention " << attn_nmse << ", state " << state_nmse
              << " against FP64\n";
    // GDNP3: the gated output norm in the epilogue (each head's RMS norm
    // times the weight and sigmoid(z) or SiLU(z), F32 or BF16 z), against
    // FP64's of the FP64 attention within the same bound; the state is the
    // ungated node's bit for bit.
    for (const auto [zbf16, silu] : {std::pair{false, false}, std::pair{true, true}}) {
      std::vector<float> zf = Normal(247 + n(tokens), attn_size);
      std::vector<std::uint16_t> z16;
      if (zbf16) {
        z16.resize(zf.size());
        for (std::size_t i = 0; i < zf.size(); ++i) {
          z16[i] = Bf16Bits(zf[i]);
          zf[i] = FromBf16(z16[i]);
        }
      }
      const std::vector<float> nw = Normal(248, n(kS), 0.3f, 1.0f);
      ggml_tensor* tz = zbf16 ? Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_BF16, kS, kHv, tokens), z16)
                              : Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kHv, tokens), zf);
      ggml_tensor* tn = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kS), nw);
      ggml_tensor* gated =
          kg::GdnChunk(c(), x, th, tw, tg, tb, ts, kHk, grouped, eps, l2,
                       kg::GdnChunkGate{.z = tz, .w = tn, .fn = silu ? 2 : 1, .eps = kEps});
      TensorArena::Bind(gated, Allocate(ggml_nbytes(gated)));
      ASSERT_TRUE(kg::CheckGdnChunk(gated).has_value());
      ASSERT_TRUE(kg::RunGdnChunk(launch(), gated).has_value());
      const auto gg = Download(gated);
      std::vector<double> wg(attn_size);
      for (std::size_t r = 0; r < attn_size / n(kS); ++r) {
        double ss = 0.0;
        for (std::size_t i = 0; i < n(kS); ++i) ss += want[(r * n(kS)) + i] * want[(r * n(kS)) + i];
        const double inv = 1.0 / std::sqrt((ss / kS) + kEps);
        for (std::size_t i = 0; i < n(kS); ++i) {
          const double zz = zf[(r * n(kS)) + i];
          const double gate = silu ? zz / (1.0 + std::exp(-zz)) : 1.0 / (1.0 + std::exp(-zz));
          wg[(r * n(kS)) + i] = want[(r * n(kS)) + i] * inv * nw[i] * gate;
        }
      }
      const double gated_nmse = Nmse(at(gg, 0, attn_size), wg);
      EXPECT_LE(gated_nmse, 2e-10) << what << (silu ? " SiLU" : " sigmoid") << " gated";
      ExpectSame(at(gg, attn_size, gg.size()), at(got, attn_size, got.size()),
                 what + " gated state");
      std::cout << what << (zbf16 ? " BF16 z" : " F32 z") << (silu ? " SiLU" : " sigmoid")
                << ": NMSE gated " << gated_nmse << " against FP64\n";
      // BF16 gated output: bit-exact RNE of F32 gated output and bit-exact state.
      ggml_tensor* gated_bf16 = kg::GdnChunk(
          c(), x, th, tw, tg, tb, ts, kHk, grouped, eps, l2,
          kg::GdnChunkGate{.z = tz, .w = tn, .fn = silu ? 2 : 1, .eps = kEps, .out_bf16 = true});
      TensorArena::Bind(gated_bf16, Allocate(ggml_nbytes(gated_bf16)));
      ASSERT_TRUE(kg::CheckGdnChunk(gated_bf16).has_value());
      ASSERT_TRUE(kg::RunGdnChunk(launch(), gated_bf16).has_value());
      const auto gbf_raw = Download(gated_bf16);
      const std::size_t bf16_floats = attn_size / 2;
      std::vector<std::uint16_t> got_bf16(attn_size);
      std::memcpy(got_bf16.data(), gbf_raw.data(), attn_size * sizeof(std::uint16_t));
      for (std::size_t i = 0; i < attn_size; ++i) {
        ASSERT_EQ(got_bf16[i], Bf16Bits(gg[i])) << what << " BF16 gated mismatch at element " << i;
      }
      ExpectSame(at(gbf_raw, bf16_floats, gbf_raw.size()), at(got, attn_size, got.size()),
                 what + " BF16 gated state");
    }
    if (grouped) continue;
    // The unfused pair over the same operands, tiled.
    ggml_tensor* conv_node = kg::GdnConv(c(), x, th, tw, 2 * kHk * kS, kS, eps, l2);
    TensorArena::Bind(conv_node, Allocate(ggml_nbytes(conv_node)));
    const std::size_t head = ggml_row_size(GGML_TYPE_F32, kS);
    const std::size_t token = conv_node->nb[1];
    ggml_tensor* tq =
        ggml_view_4d(c(), conv_node, kS, kHk, tokens, 1, head, token, token * n(tokens), 0);
    ggml_tensor* tk = ggml_view_4d(c(), conv_node, kS, kHk, tokens, 1, head, token,
                                   token * n(tokens), head * n(kHk));
    ggml_tensor* tv = ggml_view_4d(c(), conv_node, kS, kHv, tokens, 1, head, token,
                                   token * n(tokens), head * n(2 * kHk));
    ggml_tensor* chunked = ggml_gated_delta_net_ext(c(), tq, tk, tv, tg, tb, ts, nullptr, nullptr,
                                                    nullptr, nullptr, false);
    TensorArena::Bind(chunked, Allocate(ggml_nbytes(chunked)));
    const std::vector<ggml_tensor*> views = {tq, tk, tv};
    kg::BindViews(views);
    ASSERT_TRUE(kg::RunGdnConv(launch(), conv_node).has_value());
    ASSERT_TRUE(kg::RunGatedDeltaNetChunked(launch(), chunked).has_value());
    ExpectSame(got, Download(chunked), what + " against the unfused pair");
  }
}

// 2-CTA cluster split (kBV=64, clusterDim.y=2, gated on kClusters) vs single-CTA
// fallback (kBV=128) and FP64 reference across T=1, 17, 32, 65, 256, 1024 at
// Qwen4-35B-A3B's head shape (32 value heads, 16 key heads, kD=128), with and
// without kGate (F32/BF16 z, F32/BF16 output), non-zero initial state and final
// state verification.
TEST_F(Qwen38FusedTest, GdnChunkClusterMatchesSingleCtaAndFp64) {
  constexpr std::int64_t kS = 128;
  constexpr std::int64_t kHk = 16;
  constexpr std::int64_t kHv = 32;
  constexpr std::int64_t kChannels = kS * ((2 * kHk) + kHv);
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  const auto at = [](const auto& v, std::size_t from, std::size_t to) {
    using T = typename std::decay_t<decltype(v)>::value_type;
    return std::vector<T>(v.begin() + static_cast<std::ptrdiff_t>(from),
                          v.begin() + static_cast<std::ptrdiff_t>(to));
  };
  const float eps = kEps / static_cast<float>(kS);
  const float l2 = 1.0f / std::sqrt(static_cast<float>(kS));
  const auto facts = llmp::providers::QueryDeviceFacts(launch().device());
  ASSERT_TRUE(facts.has_value());
  const bool has_clusters = facts->clusters;

  for (const auto [tokens, bf16, grouped] : {std::tuple<std::int64_t, bool, bool>{1, false, false},
                                             {17, false, false},
                                             {32, false, false},
                                             {64, false, false},
                                             {65, true, true},
                                             {256, true, false},
                                             {1024, true, true}}) {
    std::vector<float> rows = Normal(311 + n(tokens), n(kChannels * tokens));
    std::vector<std::uint16_t> rows16;
    if (bf16) {
      rows16.resize(rows.size());
      for (std::size_t i = 0; i < rows.size(); ++i) {
        rows16[i] = Bf16Bits(rows[i]);
        rows[i] = FromBf16(rows16[i]);
      }
    }
    const std::vector<float> history = Normal(312, n(3 * kChannels));
    const std::vector<float> weight = Normal(313, n(4 * kChannels), 0.5f);
    std::vector<float> g = Normal(314, n(kHv * tokens), 0.5f, -1.0f);
    for (float& v : g) v = -std::abs(v);
    std::vector<float> beta = Normal(315, n(kHv * tokens), 0.2f, 0.5f);
    for (float& v : beta) v = std::clamp(v, 0.0f, 1.0f);
    const std::vector<float> state = Normal(316, n(kS * kS * kHv), 0.1f);
    const std::size_t attn_size = n(kS * kHv * tokens);

    // FP64 reference (conv + SiLU + L2 norm + token recurrence).
    std::vector<double> conv(n(kChannels * tokens));
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t ch = 0; ch < kChannels; ++ch) {
        double sum = 0.0;
        for (std::int64_t j = 0; j < 4; ++j) {
          const std::int64_t tau = t + j;
          const double in =
              tau < 3 ? history[n((ch * 3) + tau)] : rows[n(((tau - 3) * kChannels) + ch)];
          sum += in * weight[n((ch * 4) + j)];
        }
        conv[n((t * kChannels) + ch)] = sum / (1.0 + std::exp(-sum));
      }
      for (std::int64_t head = 0; head < 2 * kHk; ++head) {
        double* row = conv.data() + n((t * kChannels) + (head * kS));
        double ss = 0.0;
        for (std::int64_t i = 0; i < kS; ++i) ss += row[i] * row[i];
        const double inv = l2 / std::sqrt((ss / kS) + eps);
        for (std::int64_t i = 0; i < kS; ++i) row[i] *= inv;
      }
    }
    std::vector<double> want(attn_size + state.size());
    const double scale = 1.0 / std::sqrt(static_cast<double>(kS));
    for (std::int64_t h = 0; h < kHv; ++h) {
      const std::int64_t hq = grouped ? h / (kHv / kHk) : h % kHk;
      std::vector<double> s(state.begin() + static_cast<std::ptrdiff_t>(h * kS * kS),
                            state.begin() + static_cast<std::ptrdiff_t>((h + 1) * kS * kS));
      for (std::int64_t t = 0; t < tokens; ++t) {
        const double decay = std::exp(static_cast<double>(g[n((t * kHv) + h)]));
        const double b = beta[n((t * kHv) + h)];
        const double* qt = conv.data() + n((t * kChannels) + (hq * kS));
        const double* kt = qt + (kHk * kS);
        const double* vt = conv.data() + n((t * kChannels) + (((2 * kHk) + h) * kS));
        for (std::int64_t col = 0; col < kS; ++col) {
          double kv = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) kv += s[n((col * kS) + i)] * kt[i];
          const double delta = (vt[col] - (decay * kv)) * b;
          double attn = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) {
            double& cell = s[n((col * kS) + i)];
            cell = (decay * cell) + (kt[i] * delta);
            attn += cell * qt[i];
          }
          want[n(((t * kHv) + h) * kS) + n(col)] = attn * scale;
        }
      }
      std::ranges::copy(s, want.begin() + static_cast<std::ptrdiff_t>(attn_size + n(h * kS * kS)));
    }

    ggml_tensor* x = bf16 ? Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kChannels, tokens), rows16)
                          : Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kChannels, tokens), rows);
    ggml_tensor* th = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kChannels, 1), history);
    ggml_tensor* tw = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kChannels), weight);
    ggml_tensor* tg = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), g);
    ggml_tensor* tb = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), beta);
    ggml_tensor* ts = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kS, kS, kHv, 1), state);

    const std::string what = "gdn cluster T=" + std::to_string(tokens) + (bf16 ? " BF16" : " F32") +
                             (grouped ? " grouped" : " tiled");

    // 1 & 2. RunGdnChunk (requires tokens >= kGatedDeltaNetChunkedTokens = 64):
    // ungated and gated (BF16 z + SiLU, F32 out and BF16 out), single-CTA vs cluster vs FP64.
    std::vector<float> got_single;
    if (tokens >= kg::kGatedDeltaNetChunkedTokens) {
      ggml_tensor* out_single = kg::GdnChunk(c(), x, th, tw, tg, tb, ts, kHk, grouped, eps, l2);
      TensorArena::Bind(out_single, Allocate(ggml_nbytes(out_single)));
      ASSERT_TRUE(
          kg::RunGdnChunk(launch(), out_single, kg::GdnClusterPolicy::kDisable).has_value());
      got_single = Download(out_single);
      EXPECT_LE(Nmse(at(got_single, 0, attn_size), at(want, 0, attn_size)), 1e-10)
          << what << " single-CTA attn";
      EXPECT_LE(
          Nmse(at(got_single, attn_size, got_single.size()), at(want, attn_size, want.size())),
          1e-10)
          << what << " single-CTA state";

      ggml_tensor* out_cluster = kg::GdnChunk(c(), x, th, tw, tg, tb, ts, kHk, grouped, eps, l2);
      TensorArena::Bind(out_cluster, Allocate(ggml_nbytes(out_cluster)));
      const auto cluster_res = kg::RunGdnChunk(launch(), out_cluster, kg::GdnClusterPolicy::kForce);
      if (!has_clusters) {
        EXPECT_FALSE(cluster_res.has_value());
        EXPECT_EQ(cluster_res.error().error, kg::KernelError::kRejected);
        ASSERT_TRUE(
            kg::RunGdnChunk(launch(), out_cluster, kg::GdnClusterPolicy::kAuto).has_value());
        ExpectSame(Download(out_cluster), got_single, what + " auto fallback");
      } else {
        ASSERT_TRUE(cluster_res.has_value()) << cluster_res.error().detail;
        const auto got_cluster = Download(out_cluster);
        EXPECT_LE(Nmse(at(got_cluster, 0, attn_size), at(want, 0, attn_size)), 1e-10)
            << what << " cluster attn";
        EXPECT_LE(
            Nmse(at(got_cluster, attn_size, got_cluster.size()), at(want, attn_size, want.size())),
            1e-10)
            << what << " cluster state";
        ExpectSame(got_cluster, got_single, what + " cluster vs single-CTA ungated");
      }

      // 2. Gated RunGdnChunk (BF16 z + SiLU, F32 out and BF16 out): single-CTA vs cluster vs FP64.
      std::vector<float> zf = Normal(317 + n(tokens), attn_size);
      std::vector<std::uint16_t> z16(zf.size());
      for (std::size_t i = 0; i < zf.size(); ++i) {
        z16[i] = Bf16Bits(zf[i]);
        zf[i] = FromBf16(z16[i]);
      }
      const std::vector<float> nw = Normal(318, n(kS), 0.3f, 1.0f);
      ggml_tensor* tz = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_BF16, kS, kHv, tokens), z16);
      ggml_tensor* tn = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kS), nw);

      std::vector<double> want_gated(attn_size);
      for (std::size_t r = 0; r < attn_size / n(kS); ++r) {
        double ss = 0.0;
        for (std::size_t i = 0; i < n(kS); ++i) ss += want[(r * n(kS)) + i] * want[(r * n(kS)) + i];
        const double inv = 1.0 / std::sqrt((ss / kS) + kEps);
        for (std::size_t i = 0; i < n(kS); ++i) {
          const double zz = zf[(r * n(kS)) + i];
          const double gate = zz / (1.0 + std::exp(-zz));
          want_gated[(r * n(kS)) + i] = want[(r * n(kS)) + i] * inv * nw[i] * gate;
        }
      }

      ggml_tensor* g_single =
          kg::GdnChunk(c(), x, th, tw, tg, tb, ts, kHk, grouped, eps, l2,
                       kg::GdnChunkGate{.z = tz, .w = tn, .fn = 2, .eps = kEps});
      TensorArena::Bind(g_single, Allocate(ggml_nbytes(g_single)));
      ASSERT_TRUE(kg::RunGdnChunk(launch(), g_single, kg::GdnClusterPolicy::kDisable).has_value());
      const auto got_g_single = Download(g_single);
      EXPECT_LE(Nmse(at(got_g_single, 0, attn_size), want_gated), 1e-10)
          << what << " single-CTA gated";

      if (has_clusters) {
        ggml_tensor* g_cluster =
            kg::GdnChunk(c(), x, th, tw, tg, tb, ts, kHk, grouped, eps, l2,
                         kg::GdnChunkGate{.z = tz, .w = tn, .fn = 2, .eps = kEps});
        TensorArena::Bind(g_cluster, Allocate(ggml_nbytes(g_cluster)));
        ASSERT_TRUE(kg::RunGdnChunk(launch(), g_cluster, kg::GdnClusterPolicy::kForce).has_value());
        const auto got_g_cluster = Download(g_cluster);
        EXPECT_LE(Nmse(at(got_g_cluster, 0, attn_size), want_gated), 1e-10)
            << what << " cluster gated";
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < attn_size; ++i) {
          max_abs = std::max(max_abs, std::abs(got_g_cluster[i] - got_g_single[i]));
        }
        EXPECT_LE(max_abs, 1e-5f) << what << " cluster vs single-CTA gated max_abs=" << max_abs;
        ExpectSame(at(got_g_cluster, attn_size, got_g_cluster.size()),
                   at(got_single, attn_size, got_single.size()), what + " cluster gated state");

        // BF16 gated output: bit-exact RNE of cluster F32 gated output and bit-exact state.
        ggml_tensor* g_cluster_bf16 = kg::GdnChunk(
            c(), x, th, tw, tg, tb, ts, kHk, grouped, eps, l2,
            kg::GdnChunkGate{.z = tz, .w = tn, .fn = 2, .eps = kEps, .out_bf16 = true});
        TensorArena::Bind(g_cluster_bf16, Allocate(ggml_nbytes(g_cluster_bf16)));
        ASSERT_TRUE(
            kg::RunGdnChunk(launch(), g_cluster_bf16, kg::GdnClusterPolicy::kForce).has_value());
        const auto gbf_raw = Download(g_cluster_bf16);
        const std::size_t bf16_floats = attn_size / 2;
        std::vector<std::uint16_t> got_bf16(attn_size);
        std::memcpy(got_bf16.data(), gbf_raw.data(), attn_size * sizeof(std::uint16_t));
        for (std::size_t i = 0; i < attn_size; ++i) {
          ASSERT_EQ(got_bf16[i], Bf16Bits(got_g_cluster[i]))
              << what << " cluster BF16 gated mismatch at " << i;
        }
        ExpectSame(at(gbf_raw, bf16_floats, gbf_raw.size()),
                   at(got_single, attn_size, got_single.size()),
                   what + " cluster BF16 gated state");
      }
    }

    // 3. Mode 0 (RunGatedDeltaNetChunked) for all tiled sequence lengths (including T=1, 17, 32).
    if (!grouped) {
      ggml_tensor* conv_node = kg::GdnConv(c(), x, th, tw, 2 * kHk * kS, kS, eps, l2);
      TensorArena::Bind(conv_node, Allocate(ggml_nbytes(conv_node)));
      const std::size_t head = ggml_row_size(GGML_TYPE_F32, kS);
      const std::size_t token = conv_node->nb[1];
      ggml_tensor* tq =
          ggml_view_4d(c(), conv_node, kS, kHk, tokens, 1, head, token, token * n(tokens), 0);
      ggml_tensor* tk = ggml_view_4d(c(), conv_node, kS, kHk, tokens, 1, head, token,
                                     token * n(tokens), head * n(kHk));
      ggml_tensor* tv = ggml_view_4d(c(), conv_node, kS, kHv, tokens, 1, head, token,
                                     token * n(tokens), head * n(2 * kHk));
      ggml_tensor* m0_single = ggml_gated_delta_net_ext(c(), tq, tk, tv, tg, tb, ts, nullptr,
                                                        nullptr, nullptr, nullptr, false);
      TensorArena::Bind(m0_single, Allocate(ggml_nbytes(m0_single)));
      const std::vector<ggml_tensor*> views = {tq, tk, tv};
      kg::BindViews(views);
      ASSERT_TRUE(kg::RunGdnConv(launch(), conv_node).has_value());
      ASSERT_TRUE(kg::RunGatedDeltaNetChunked(launch(), m0_single, kg::GdnClusterPolicy::kDisable)
                      .has_value());
      const auto got_m0_single = Download(m0_single);
      EXPECT_LE(Nmse(at(got_m0_single, 0, attn_size), at(want, 0, attn_size)), 1e-10)
          << what << " mode0 single-CTA attn";
      EXPECT_LE(Nmse(at(got_m0_single, attn_size, got_m0_single.size()),
                     at(want, attn_size, want.size())),
                1e-10)
          << what << " mode0 single-CTA state";
      if (!got_single.empty()) {
        ExpectSame(got_m0_single, got_single, what + " mode0 single-CTA");
      }
      if (has_clusters) {
        ggml_tensor* m0_cluster = ggml_gated_delta_net_ext(c(), tq, tk, tv, tg, tb, ts, nullptr,
                                                           nullptr, nullptr, nullptr, false);
        TensorArena::Bind(m0_cluster, Allocate(ggml_nbytes(m0_cluster)));
        ASSERT_TRUE(kg::RunGatedDeltaNetChunked(launch(), m0_cluster, kg::GdnClusterPolicy::kForce)
                        .has_value());
        const auto got_m0_cluster = Download(m0_cluster);
        EXPECT_LE(Nmse(at(got_m0_cluster, 0, attn_size), at(want, 0, attn_size)), 1e-10)
            << what << " mode0 cluster attn";
        EXPECT_LE(Nmse(at(got_m0_cluster, attn_size, got_m0_cluster.size()),
                       at(want, attn_size, want.size())),
                  1e-10)
            << what << " mode0 cluster state";
        ExpectSame(got_m0_cluster, got_m0_single, what + " mode0 cluster vs single-CTA");
      }
    }
  }

  // Exercise !fast_exp fallback: (a) strong decay (gc < -40) and (b) non-monotonic
  // g with intermediate |gc| >= 40 returning to small glast, ensuring neither
  // single-CTA nor 2-CTA cluster produces NaN/Inf and both match FP64.
  for (const int decay_mode : {0, 1}) {
    constexpr std::int64_t tokens = 64;
    const std::vector<float> rows =
        Normal(351U + static_cast<std::uint64_t>(decay_mode), n(kChannels * tokens));
    const std::vector<float> history = Normal(352, n(3 * kChannels));
    const std::vector<float> weight = Normal(353, n(4 * kChannels), 0.5f);
    std::vector<float> g(n(kHv * tokens), 0.0f);
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t h = 0; h < kHv; ++h) {
        if (decay_mode == 0) {
          // Strong decay: cumulative gc reaches ~-128 (< -40) within each 32-token chunk.
          g[n((t * kHv) + h)] = -4.0f;
        } else {
          // Non-monotonic: gc dips below -41 mid-chunk (|gc| >= 40 -> !fast_exp),
          // then positive g brings glast back above -40 (-33.6) while keeping
          // gc[i] - gc[j] <= 8.0 well-conditioned.
          const int local = static_cast<int>(t % 32);
          g[n((t * kHv) + h)] = local < 16 ? -2.6f : 0.5f;
        }
      }
    }
    std::vector<float> beta = Normal(355, n(kHv * tokens), 0.2f, 0.5f);
    for (float& v : beta) v = std::clamp(v, 0.0f, 1.0f);
    const std::vector<float> state = Normal(356, n(kS * kS * kHv), 0.1f);
    const std::size_t attn_size = n(kS * kHv * tokens);

    std::vector<double> conv(n(kChannels * tokens));
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t ch = 0; ch < kChannels; ++ch) {
        double sum = 0.0;
        for (std::int64_t j = 0; j < 4; ++j) {
          const std::int64_t tau = t + j;
          const double in =
              tau < 3 ? history[n((ch * 3) + tau)] : rows[n(((tau - 3) * kChannels) + ch)];
          sum += in * weight[n((ch * 4) + j)];
        }
        conv[n((t * kChannels) + ch)] = sum / (1.0 + std::exp(-sum));
      }
      for (std::int64_t head = 0; head < 2 * kHk; ++head) {
        double* row = conv.data() + n((t * kChannels) + (head * kS));
        double ss = 0.0;
        for (std::int64_t i = 0; i < kS; ++i) ss += row[i] * row[i];
        const double inv = l2 / std::sqrt((ss / kS) + eps);
        for (std::int64_t i = 0; i < kS; ++i) row[i] *= inv;
      }
    }
    std::vector<double> want(attn_size + state.size());
    const double scale = 1.0 / std::sqrt(static_cast<double>(kS));
    for (std::int64_t h = 0; h < kHv; ++h) {
      const std::int64_t hq = h / (kHv / kHk);
      std::vector<double> s(state.begin() + static_cast<std::ptrdiff_t>(h * kS * kS),
                            state.begin() + static_cast<std::ptrdiff_t>((h + 1) * kS * kS));
      for (std::int64_t t = 0; t < tokens; ++t) {
        const double decay = std::exp(static_cast<double>(g[n((t * kHv) + h)]));
        const double b = beta[n((t * kHv) + h)];
        const double* qt = conv.data() + n((t * kChannels) + (hq * kS));
        const double* kt = qt + (kHk * kS);
        const double* vt = conv.data() + n((t * kChannels) + (((2 * kHk) + h) * kS));
        for (std::int64_t col = 0; col < kS; ++col) {
          double kv = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) kv += s[n((col * kS) + i)] * kt[i];
          const double delta = (vt[col] - (decay * kv)) * b;
          double attn = 0.0;
          for (std::int64_t i = 0; i < kS; ++i) {
            double& cell = s[n((col * kS) + i)];
            cell = (decay * cell) + (kt[i] * delta);
            attn += cell * qt[i];
          }
          want[n(((t * kHv) + h) * kS) + n(col)] = attn * scale;
        }
      }
      std::ranges::copy(s, want.begin() + static_cast<std::ptrdiff_t>(attn_size + n(h * kS * kS)));
    }

    ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kChannels, tokens), rows);
    ggml_tensor* th = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kChannels, 1), history);
    ggml_tensor* tw = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kChannels), weight);
    ggml_tensor* tg = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), g);
    ggml_tensor* tb = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, 1, kHv, tokens, 1), beta);
    ggml_tensor* ts = Leaf(ggml_new_tensor_4d(c(), GGML_TYPE_F32, kS, kS, kHv, 1), state);
    const std::string what =
        decay_mode == 0 ? "gdn !fast_exp strong decay" : "gdn !fast_exp non-monotonic positive g";
    ggml_tensor* out_single = kg::GdnChunk(c(), x, th, tw, tg, tb, ts, kHk, true, eps, l2);
    TensorArena::Bind(out_single, Allocate(ggml_nbytes(out_single)));
    ASSERT_TRUE(kg::RunGdnChunk(launch(), out_single, kg::GdnClusterPolicy::kDisable).has_value());
    const auto got_single = Download(out_single);
    for (float v : got_single) ASSERT_TRUE(std::isfinite(v)) << what << " single-CTA non-finite";
    EXPECT_LE(Nmse(at(got_single, 0, attn_size), at(want, 0, attn_size)), 1e-10)
        << what << " single-CTA attn";
    EXPECT_LE(Nmse(at(got_single, attn_size, got_single.size()), at(want, attn_size, want.size())),
              1e-10)
        << what << " single-CTA state";
    if (has_clusters) {
      ggml_tensor* out_cluster = kg::GdnChunk(c(), x, th, tw, tg, tb, ts, kHk, true, eps, l2);
      TensorArena::Bind(out_cluster, Allocate(ggml_nbytes(out_cluster)));
      ASSERT_TRUE(kg::RunGdnChunk(launch(), out_cluster, kg::GdnClusterPolicy::kForce).has_value());
      const auto got_cluster = Download(out_cluster);
      for (float v : got_cluster) ASSERT_TRUE(std::isfinite(v)) << what << " cluster non-finite";
      ExpectSame(got_cluster, got_single, what + " cluster vs single-CTA");
    }
  }
}

// llmp.gdn.gate_products (GDNP3): the alpha and beta products of one input
// and llmp.gdn.gates' epilogue, at Qwen3.8-27B's shape (5,120 deep, 48
// heads), for BF16 weights (the FP8 checkpoint's; x rounded to BF16, as the
// BF16 product's conversion) and F16 (EXL3's; x rounded to F16, as GGML's
// F16 product), F32 and BF16 dt_bias, whole and partial 32-row tiles:
// against FP64 over the same rounded operands within F32 accumulation's
// bound (NMSE 1e-10).
TEST_F(Qwen38FusedTest, GdnGateProductsAreTheProductsAndTheirGates) {
  constexpr std::int64_t kK = 5120;
  constexpr std::int64_t kH = 48;
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  for (const auto [tokens, f16, bf16_dt] : {std::tuple<std::int64_t, bool, bool>{1, true, false},
                                            {2, false, true},
                                            {4, true, true},
                                            {7, false, false},
                                            {64, false, false},
                                            {77, true, true},
                                            {300, false, true},
                                            {1000, true, false}}) {
    std::vector<float> x = Normal(301 + n(tokens), n(kK * tokens));
    std::vector<float> wa = Normal(302, n(kK * kH), 0.02f);
    std::vector<float> wb = Normal(303, n(kK * kH), 0.02f);
    std::vector<float> dt = Normal(304, n(kH), 1.0f);
    const std::vector<float> a = Normal(305, n(kH), 0.5f, -1.0f);
    const auto round16 = [&](std::vector<float>& v, std::vector<std::uint16_t>& bits, bool half) {
      bits.resize(v.size());
      for (std::size_t i = 0; i < v.size(); ++i) {
        bits[i] = half ? ggml_fp32_to_fp16(v[i]) : Bf16Bits(v[i]);
        v[i] = half ? ggml_fp16_to_fp32(bits[i]) : FromBf16(bits[i]);
      }
    };
    std::vector<std::uint16_t> wa16, wb16, dt16, x16;
    round16(wa, wa16, f16);
    round16(wb, wb16, f16);
    std::vector<float> xr = x;
    if (tokens > 16) {
      round16(xr, x16, f16);  // the tiled kernel's rounding of x; decode vec keeps F32 x
    }
    if (bf16_dt) round16(dt, dt16, false);
    const ggml_type wt = f16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
    ggml_tensor* tx = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, tokens), x);
    ggml_tensor* ta = Leaf(ggml_new_tensor_2d(c(), wt, kK, kH), wa16);
    ggml_tensor* tb = Leaf(ggml_new_tensor_2d(c(), wt, kK, kH), wb16);
    ggml_tensor* tdt = bf16_dt ? Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_BF16, kH), dt16)
                               : Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kH), dt);
    ggml_tensor* tsa = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kH), a);
    ggml_tensor* node = kg::GdnGateProducts(c(), tx, ta, tb, tdt, tsa);
    TensorArena::Bind(node, Allocate(ggml_nbytes(node)));
    ASSERT_TRUE(kg::CheckGdnGateProducts(node).has_value());
    ASSERT_TRUE(kg::RunGdnGateProducts(launch(), node).has_value());
    const auto got = Download(node);
    std::vector<double> want(got.size());
    const std::size_t plane = n(kH * tokens);
    for (std::int64_t t = 0; t < tokens; ++t) {
      for (std::int64_t h = 0; h < kH; ++h) {
        double sa = 0.0, sb = 0.0;
        for (std::int64_t k = 0; k < kK; ++k) {
          const double xv = xr[n((t * kK) + k)];
          sa += xv * wa[n((h * kK) + k)];
          sb += xv * wb[n((h * kK) + k)];
        }
        const double z = sa + dt[n(h)];
        const double sp = z > 20.0 ? z : std::log1p(std::exp(z));
        want[n((t * kH) + h)] = sp * a[n(h)];
        want[plane + n((t * kH) + h)] = 1.0 / (1.0 + std::exp(-sb));
      }
    }
    const std::string what = "gate products x " + std::to_string(tokens) +
                             (f16 ? " F16" : " BF16") + (bf16_dt ? " BF16 dt" : " F32 dt");
    const std::vector<float> gg(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(plane));
    const std::vector<double> wg(want.begin(), want.begin() + static_cast<std::ptrdiff_t>(plane));
    const std::vector<float> gb(got.begin() + static_cast<std::ptrdiff_t>(plane), got.end());
    const std::vector<double> wbv(want.begin() + static_cast<std::ptrdiff_t>(plane), want.end());
    EXPECT_LE(Nmse(gg, wg), 1e-10) << what << " (decay)";
    EXPECT_LE(Nmse(gb, wbv), 1e-10) << what << " (beta)";
    std::cout << what << ": NMSE decay " << Nmse(gg, wg) << ", beta " << Nmse(gb, wbv)
              << " against FP64\n";
  }
}

// Decode-band GdnGateProductsVecKernel (1 <= tokens <= 16) supports F16, BF16,
// and F32 weights with exact F32 x, and is bit-identical across batch sizes
// (row-invariant: token r in a multi-token batch matches tokens=1 bit for bit).
TEST_F(Qwen38FusedTest, GdnGateProductsVecIsBitIdenticalAcrossBatchSizes) {
  constexpr std::int64_t kK = 5120;
  constexpr std::int64_t kH = 48;
  constexpr std::int64_t kMaxT = 16;
  const auto n = [](std::int64_t count) { return static_cast<std::size_t>(count); };

  const std::vector<float> x_all = Normal(401, n(kK * kMaxT));
  const std::vector<float> wa_f32 = Normal(402, n(kK * kH), 0.02f);
  const std::vector<float> wb_f32 = Normal(403, n(kK * kH), 0.02f);
  const std::vector<float> dt_f32 = Normal(404, n(kH), 1.0f);
  const std::vector<float> a_f32 = Normal(405, n(kH), 0.5f, -1.0f);

  const auto round16 = [](const std::vector<float>& src, bool half) {
    std::vector<std::uint16_t> bits(src.size());
    std::vector<float> vals(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
      bits[i] = half ? ggml_fp32_to_fp16(src[i]) : Bf16Bits(src[i]);
      vals[i] = half ? ggml_fp16_to_fp32(bits[i]) : FromBf16(bits[i]);
    }
    return std::pair{std::move(bits), std::move(vals)};
  };

  for (const ggml_type wt : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
    for (const bool bf16_dt : {false, true}) {
      std::vector<std::uint16_t> wa16, wb16, dt16;
      std::vector<float> wa_ref = wa_f32, wb_ref = wb_f32, dt_ref = dt_f32;
      if (wt != GGML_TYPE_F32) {
        const bool half = wt == GGML_TYPE_F16;
        std::tie(wa16, wa_ref) = round16(wa_f32, half);
        std::tie(wb16, wb_ref) = round16(wb_f32, half);
      }
      if (bf16_dt) std::tie(dt16, dt_ref) = round16(dt_f32, false);

      const auto run_batch = [&](std::int64_t tokens, std::int64_t offset) {
        std::vector<float> x_sub(
            x_all.begin() + static_cast<std::ptrdiff_t>(offset * kK),
            x_all.begin() + static_cast<std::ptrdiff_t>((offset + tokens) * kK));
        ggml_tensor* tx = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, tokens), x_sub);
        ggml_tensor* ta = wt == GGML_TYPE_F32
                              ? Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kH), wa_f32)
                              : Leaf(ggml_new_tensor_2d(c(), wt, kK, kH), wa16);
        ggml_tensor* tb = wt == GGML_TYPE_F32
                              ? Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kH), wb_f32)
                              : Leaf(ggml_new_tensor_2d(c(), wt, kK, kH), wb16);
        ggml_tensor* tdt = bf16_dt ? Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_BF16, kH), dt16)
                                   : Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kH), dt_f32);
        ggml_tensor* tsa = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kH), a_f32);
        ggml_tensor* node = kg::GdnGateProducts(c(), tx, ta, tb, tdt, tsa);
        TensorArena::Bind(node, Allocate(ggml_nbytes(node)));
        EXPECT_TRUE(kg::CheckGdnGateProducts(node).has_value());
        EXPECT_TRUE(kg::RunGdnGateProducts(launch(), node).has_value());
        return Download(node);
      };

      // Solo reference for each of the 16 tokens.
      std::vector<float> solo_g(n(kH * kMaxT)), solo_b(n(kH * kMaxT));
      for (std::int64_t t = 0; t < kMaxT; ++t) {
        const auto got = run_batch(1, t);
        std::copy_n(got.begin(), n(kH), solo_g.begin() + static_cast<std::ptrdiff_t>(t * kH));
        std::copy_n(got.begin() + static_cast<std::ptrdiff_t>(kH), n(kH),
                    solo_b.begin() + static_cast<std::ptrdiff_t>(t * kH));
      }

      // Verify FP64 accuracy on F32 weights (F16/BF16 already checked above).
      if (wt == GGML_TYPE_F32) {
        std::vector<double> want_g(n(kH * kMaxT)), want_b(n(kH * kMaxT));
        for (std::int64_t t = 0; t < kMaxT; ++t) {
          for (std::int64_t h = 0; h < kH; ++h) {
            double sa = 0.0, sb = 0.0;
            for (std::int64_t k = 0; k < kK; ++k) {
              const double xv = x_all[n((t * kK) + k)];
              sa += xv * wa_ref[n((h * kK) + k)];
              sb += xv * wb_ref[n((h * kK) + k)];
            }
            const double z = sa + dt_ref[n(h)];
            const double sp = z > 20.0 ? z : std::log1p(std::exp(z));
            want_g[n((t * kH) + h)] = sp * a_f32[n(h)];
            want_b[n((t * kH) + h)] = 1.0 / (1.0 + std::exp(-sb));
          }
        }
        EXPECT_LE(Nmse(solo_g, want_g), 1e-10) << "F32 weights decay";
        EXPECT_LE(Nmse(solo_b, want_b), 1e-10) << "F32 weights beta";
      }

      // Multi-token batches (2, 4, 7, 16) must match solo bit-for-bit (memcmp == 0).
      for (const std::int64_t tokens : {2, 4, 7, 16}) {
        const auto got = run_batch(tokens, 0);
        const std::size_t plane = n(kH * tokens);
        ASSERT_EQ(got.size(), plane * 2);
        EXPECT_EQ(std::memcmp(got.data(), solo_g.data(), plane * sizeof(float)), 0)
            << "decay mismatch for wt=" << ggml_type_name(wt) << " tokens=" << tokens
            << " bf16_dt=" << bf16_dt;
        EXPECT_EQ(std::memcmp(got.data() + plane, solo_b.data(), plane * sizeof(float)), 0)
            << "beta mismatch for wt=" << ggml_type_name(wt) << " tokens=" << tokens
            << " bf16_dt=" << bf16_dt;
      }
    }
  }

  // F32 weights are rejected for tiled prefill (tokens > 16).
  ggml_tensor* tx17 =
      Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, 17), std::vector<float>(n(kK * 17), 0.0f));
  ggml_tensor* ta_f32 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kH), wa_f32);
  ggml_tensor* tb_f32 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kK, kH), wb_f32);
  ggml_tensor* tdt = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kH), dt_f32);
  ggml_tensor* tsa = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kH), a_f32);
  ggml_tensor* node17 = kg::GdnGateProducts(c(), tx17, ta_f32, tb_f32, tdt, tsa);
  TensorArena::Bind(node17, Allocate(ggml_nbytes(node17)));
  EXPECT_FALSE(kg::CheckGdnGateProducts(node17).has_value());
}

// Llmpalooza's convolution is the graph's concatenation, ssm_conv, silu and
// the query and key heads' L2 norms bit for bit, at Qwen3.8's channels
// (16 + 16 + 48 heads of 128), and within the float bound of FP64.
TEST_F(Qwen38FusedTest, GdnConvIsTheUnfusedNodes) {
  constexpr std::int64_t kD = 128;
  constexpr std::int64_t kQk = std::int64_t{32} * kD;
  constexpr std::int64_t kC = kQk + (48 * kD);
  const float eps = kEps / static_cast<float>(kD);
  const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
  for (const std::int64_t t : {3, 7, 40}) {
    const auto x_h = Normal(31 + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kC * t));
    const auto hist_h = Normal(32, static_cast<std::size_t>(3 * kC));
    const auto w_h = Normal(33, static_cast<std::size_t>(4 * kC), 0.5f);
    ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kC, t), x_h);
    ggml_tensor* hist = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kC, 1), hist_h);
    ggml_tensor* w = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kC), w_h);
    // The graph's unfused nodes: history then the rows transposed, the
    // convolution, silu, and the L2 norm of the query and key heads.
    ggml_tensor* input = ggml_concat(c(), ggml_reshape_3d(c(), hist, 3, kC, 1),
                                     ggml_cont(c(), ggml_transpose(c(), x)), 0);
    // Past 32 tokens upstream's ssm_conv (ssm_conv_long_token_f32) loads
    // whole 32-token windows, which would read past the window when the
    // tokens are not a multiple of 32 (t = 40 here; RE-032, which
    // CheckSsmConv refuses): the graph pads the window to whole windows
    // with copies of its first columns and drops their outputs, as here.
    const std::int64_t pad = t > 32 && t % 32 != 0 ? 32 - (t % 32) : 0;
    ggml_tensor* windows = nullptr;
    if (pad != 0) {
      ggml_tensor* first = ggml_view_3d(c(), input, pad, kC, 1, input->nb[1], input->nb[2], 0);
      ggml_tensor* padded = ggml_concat(c(), input, ggml_cont(c(), first), 0);
      windows = ggml_ssm_conv(c(), padded, w);
      windows = ggml_view_3d(c(), windows, kC, t, 1, windows->nb[1],
                             windows->nb[1] * static_cast<std::size_t>(t), 0);
    } else {
      windows = ggml_ssm_conv(c(), input, w);
    }
    ggml_tensor* conv = ggml_silu(c(), windows);
    const std::size_t head = ggml_row_size(GGML_TYPE_F32, kD);
    const std::size_t token = ggml_row_size(GGML_TYPE_F32, kC);
    ggml_tensor* qk =
        ggml_cont(c(), ggml_view_3d(c(), conv, kD, std::int64_t{32}, t, head, token, 0));
    ggml_tensor* normed = ggml_scale(c(), ggml_rms_norm(c(), qk, eps), scale);
    ggml_tensor* fused = kg::GdnConv(c(), x, hist, w, kQk, kD, eps, scale);
    Run({conv, normed, fused});
    EXPECT_EQ(PlannedFor(fused), kg::kGdnConvName);
    const auto got = Download(fused);
    const auto plain = Download(conv);
    const auto norm = Download(normed);
    std::vector<float> want(got.size());
    for (std::int64_t r = 0; r < t; ++r) {
      for (std::int64_t ch = 0; ch < kC; ++ch) {
        const auto at = static_cast<std::size_t>((r * kC) + ch);
        want[at] = ch < kQk ? norm[static_cast<std::size_t>((r * kQk) + ch)] : plain[at];
      }
    }
    const std::string what = "gdn conv t " + std::to_string(t);
    ExpectSame(got, want, what);
    // FP64: tap j of channel c reads time r + j of the history then rows.
    std::vector<double> ref(got.size());
    for (std::int64_t r = 0; r < t; ++r) {
      for (std::int64_t ch = 0; ch < kC; ++ch) {
        double sum = 0.0;
        for (std::int64_t j = 0; j < 4; ++j) {
          const std::int64_t tau = r + j;
          const double v = tau < 3 ? hist_h[static_cast<std::size_t>((ch * 3) + tau)]
                                   : x_h[static_cast<std::size_t>(((tau - 3) * kC) + ch)];
          sum += v * w_h[static_cast<std::size_t>((ch * 4) + j)];
        }
        ref[static_cast<std::size_t>((r * kC) + ch)] = sum / (1.0 + std::exp(-sum));
      }
      for (std::int64_t h = 0; h < kQk / kD; ++h) {
        double ss = 0.0;
        for (std::int64_t i = 0; i < kD; ++i) {
          const double v = ref[static_cast<std::size_t>((r * kC) + (h * kD) + i)];
          ss += v * v;
        }
        const double s = 1.0 / std::sqrt((ss / kD) + eps) / std::sqrt(static_cast<double>(kD));
        for (std::int64_t i = 0; i < kD; ++i) {
          ref[static_cast<std::size_t>((r * kC) + (h * kD) + i)] *= s;
        }
      }
    }
    ExpectNear(got, ref, what);
  }
}

TEST_F(Qwen38FusedTest, GdnConvPrefill8KBenchmark) {
  constexpr std::int64_t kD = 128;
  constexpr std::int64_t kQk = std::int64_t{32} * kD;
  constexpr std::int64_t kC = kQk + (48 * kD);
  constexpr std::int64_t kT = 8192;
  const float eps = kEps / static_cast<float>(kD);
  const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

  const auto x_h = Normal(311, static_cast<std::size_t>(kC * kT));
  const auto hist_h = Normal(312, static_cast<std::size_t>(3 * kC));
  const auto w_h = Normal(313, static_cast<std::size_t>(4 * kC), 0.5f);
  ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kC, kT), x_h);
  ggml_tensor* hist = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 3 * kC, 1), hist_h);
  ggml_tensor* w = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kC), w_h);
  ggml_tensor* fused = kg::GdnConv(c(), x, hist, w, kQk, kD, eps, scale);
  ASSERT_NE(fused, nullptr);
  TensorArena::Bind(fused, Allocate(ggml_nbytes(fused)));

  auto* stream = static_cast<cudaStream_t>(launch().native_stream().handle);
  cudaEvent_t ev0{};
  cudaEvent_t ev1{};
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);

  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(kg::RunGdnConv(launch(), fused).has_value());
  }
  Finish();
  constexpr int kIters = 10;
  ASSERT_EQ(cudaEventRecord(ev0, stream), cudaSuccess);
  for (int i = 0; i < kIters; ++i) {
    ASSERT_TRUE(kg::RunGdnConv(launch(), fused).has_value());
  }
  ASSERT_EQ(cudaEventRecord(ev1, stream), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
  float ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
  const double call_ms = static_cast<double>(ms) / static_cast<double>(kIters);
  const double bytes = 2.0 * static_cast<double>(kC * kT) * sizeof(float);
  const double gbps = (bytes / 1e9) / (call_ms / 1e3);
  std::printf("Bench GdnConv 8K PF (C=10240, QK=4096, T=8192, F32) : %.3f ms/call (%.1f GB/s)\n",
              call_ms, gbps);
}

// Llmpalooza's gated norm is the graph's rms_norm, weight, sigmoid and mul bit
// for bit (and rounded to nearest in BF16), at 48 heads of 128.
TEST_F(Qwen38FusedTest, GdnNormGateIsTheUnfusedNodes) {
  constexpr std::int64_t kD = 128;
  constexpr std::int64_t kH = 48;
  for (const std::int32_t gate : {0, 1}) {
    SCOPED_TRACE(gate);
    for (const std::int64_t t : {1, 7, 33}) {
      const auto o_h =
          Normal(41 + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kD * kH * t));
      auto z_h = Normal(42, static_cast<std::size_t>(kD * kH * t), 2.0f);
      constexpr std::array signed_gates{-30.0F, -1.0F, 0.0F, 1.0F, 30.0F};
      std::copy(signed_gates.begin(), signed_gates.end(), z_h.begin());
      const auto w_h = Normal(43, kD, 0.3f, 1.0f);
      ggml_tensor* o = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kD, kH, t), o_h);
      ggml_tensor* z = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kD * kH, t), z_h);
      ggml_tensor* w = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kD), w_h);
      ggml_tensor* shaped = ggml_reshape_3d(c(), z, kD, kH, t);
      ggml_tensor* activated = gate == 1 ? ggml_silu(c(), shaped) : ggml_sigmoid(c(), shaped);
      ggml_tensor* unfused =
          ggml_mul(c(), ggml_mul(c(), ggml_rms_norm(c(), o, kEps), w), activated);
      ggml_tensor* f32 = kg::GdnNormGate(c(), o, w, z, kEps, GGML_TYPE_F32, gate);
      ggml_tensor* bf16 = kg::GdnNormGate(c(), o, w, z, kEps, GGML_TYPE_BF16, gate);
      Run({unfused, f32, bf16});
      EXPECT_EQ(PlannedFor(f32), kg::kGdnNormGateName);
      const auto want = Download(unfused);
      const std::string what = "gdn norm gate t " + std::to_string(t);
      if (gate == 0)
        ExpectSame(Download(f32), want, what);
      else
        ExpectNear(Download(f32), std::vector<double>(want.begin(), want.end()), what);
      const auto rounded = Download<std::uint16_t>(bf16);
      std::size_t differing = 0;
      for (std::size_t i = 0; i < rounded.size(); ++i) {
        differing += rounded[i] != Bf16Bits(want[i]);
      }
      if (gate == 0)
        EXPECT_EQ(differing, 0U) << what;
      else {
        const auto full = Download(f32);
        for (std::size_t i = 0; i < rounded.size(); ++i)
          EXPECT_EQ(rounded[i], Bf16Bits(full[i])) << i;
      }
      std::vector<double> ref(want.size());
      for (std::int64_t row = 0; row < kH * t; ++row) {
        double ss = 0.0;
        for (std::int64_t i = 0; i < kD; ++i) {
          const double v = o_h[static_cast<std::size_t>((row * kD) + i)];
          ss += v * v;
        }
        const double s = 1.0 / std::sqrt((ss / kD) + kEps);
        for (std::int64_t i = 0; i < kD; ++i) {
          const auto at = static_cast<std::size_t>((row * kD) + i);
          ref[at] = o_h[at] * s * w_h[static_cast<std::size_t>(i)] * Sigmoid(z_h[at]) *
                    (gate == 1 ? z_h[at] : 1.0F);
        }
      }
      ExpectNear(Download(f32), ref, what);
    }
  }
}

TEST_F(Qwen38FusedTest, NormGateRejectsUnknownSelector) {
  auto* o = ggml_new_tensor_3d(c(), GGML_TYPE_F32, 128, 1, 1);
  auto* w = ggml_new_tensor_1d(c(), GGML_TYPE_F32, 128);
  auto* z = ggml_new_tensor_2d(c(), GGML_TYPE_F32, 128, 1);
  for (const std::int32_t invalid : {-1, 2})
    EXPECT_FALSE(kg::CheckGdnNormGate(kg::GdnNormGate(c(), o, w, z, kEps, GGML_TYPE_F32, invalid)));
}

TEST_F(Qwen38FusedTest, AnExpertIdOutsideTheScalesGivesNan) {
  constexpr std::int64_t kFfn = 640;
  ggml_tensor* gate = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFfn, 2, 1),
                           Normal(22, static_cast<std::size_t>(kFfn * 2)));
  ggml_tensor* up = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kFfn, 2, 1),
                         Normal(23, static_cast<std::size_t>(kFfn * 2)));
  ggml_tensor* ids =
      Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, 2, 1), std::vector<std::int32_t>{3, 512});
  ggml_tensor* s = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 512), ExpertScales(24));
  ggml_tensor* fused = kg::MoeGlu(c(), gate, up, ids, s, s);
  Run({fused});
  const auto got = Download(fused);
  for (std::int64_t i = 0; i < kFfn; ++i) {
    EXPECT_TRUE(std::isfinite(got[static_cast<std::size_t>(i)])) << i;
    EXPECT_TRUE(std::isnan(got[static_cast<std::size_t>(kFfn + i)])) << i;
  }
}

TEST_F(Qwen38FusedTest, TheChecksRefuseWhatTheKernelsCannotRun) {
  const auto code = [&](ggml_tensor* node) -> std::optional<KernelError> {
    TensorArena::Bind(node, Allocate(ggml_nbytes(node) + 64));
    const std::vector<ggml_tensor*> nodes = {node};
    kg::BindViews(nodes);
    switch (kg::LlmpOpOf(node)) {
      case kg::LlmpOp::kHcCombine:
        return FailedCode(kg::RunHcCombine(launch(), node));
      case kg::LlmpOp::kHcNorm:
        return FailedCode(kg::RunHcNorm(launch(), node));
      case kg::LlmpOp::kHcMix:
        return FailedCode(kg::RunHcMix(launch(), node));
      case kg::LlmpOp::kMoeCombine:
        return FailedCode(kg::RunMoeCombine(launch(), node));
      case kg::LlmpOp::kGemmBf16:
        return FailedCode(kg::RunGemmBf16(launch(), node));
      default:
        return KernelError::kUnknown;
    }
  };
  const auto f32 = [&](std::int64_t a, std::int64_t b, std::int64_t d = 1) {
    return Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, a, b, d),
                std::vector<float>(static_cast<std::size_t>(a * b * d), 1.0f));
  };
  // Nonfinite epsilon is rejected even for a supported short row.
  EXPECT_EQ(code(kg::HcNorm(c(), f32(512, 4, 2), f32(2048, 1),
                            std::numeric_limits<float>::infinity(), GGML_TYPE_F32)),
            KernelError::kRejected);
  // A weight of the wrong length.
  EXPECT_EQ(code(kg::HcMix(c(), f32(1024, 4, 2), f32(1024, 1), f32(4096, 2), kEps)),
            KernelError::kRejected);
  // Rows that are not whole float4s, and a misaligned output.
  EXPECT_EQ(code(kg::HcCombine(c(), f32(1026, 4, 2), f32(1026, 2), f32(4, 2))),
            KernelError::kRejected);
  ggml_tensor* skew = kg::HcCombine(c(), f32(1024, 4, 2), f32(1024, 2), f32(4, 2));
  TensorArena::Bind(skew, Allocate(ggml_nbytes(skew) + 64) + 8);
  EXPECT_EQ(FailedCode(kg::RunHcCombine(launch(), skew)), KernelError::kRejected);
  // Weights for an expert count the ids do not match: ids [used, t] of a
  // different used.
  ggml_tensor* ids =
      Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, 3, 2), std::vector<std::int32_t>(6, 0));
  EXPECT_EQ(code(kg::MoeCombine(c(), f32(1024, 2, 2), ids, f32(512, 1), f32(1, 2, 2), f32(1024, 2),
                                f32(1, 2))),
            KernelError::kRejected);
  // F32 activations for the BF16 product.
  ggml_tensor* w =
      Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, 64, 8), std::vector<std::uint16_t>(512, 0));
  EXPECT_EQ(code(kg::GemmBf16(c(), w, f32(64, 4))), KernelError::kRejected);
}

TEST_F(Qwen38FusedTest, PlansPickFusedOpsOnlyWhenEnabledAndSupported) {
  fam::Qwen38Profile p = fam::Qwen38Flash();
  p.layers = 4;
  std::vector<std::int64_t> offsets;
  std::vector<std::int64_t> vocab;
  for (std::int64_t h = 0; h < 16; ++h) {
    offsets.push_back(h * 20000096);
    vocab.push_back(20000096 - (h * 8));
  }
  const auto hash = fam::CheckQwen38PleHash(p, std::vector<std::int64_t>{3, 5, 7}, offsets, vocab,
                                            fx::kTableRows);
  ASSERT_TRUE(hash.has_value()) << hash.error();
  const auto resources = fx::Resources(p, fx::Form::kGgmlExperts);
  const sp::Source source = fx::SourceOf("qwen4exp", "safetensors", resources, fx::ModelOptFolds());
  const auto values = fx::TargetValues(p, *hash, fx::Form::kGgmlExperts);
  ASSERT_TRUE(values.has_value()) << values.error();
  const auto spec = sp::Synthesize(sp::mappings::Qwen38Mapping(), source, *values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  const auto layout = co::StageLayoutUniform(*spec, 0, 8192, 512, 2ULL << 20U);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  const pl::StepShape shape{
      .phase = pl::Phase::kPrefill,
      .segments = {
          {.slot = 0, .rows = 8, .past = 40, .read_cells = 256, .outputs = 1, .want_head = true}}};
  auto step = co::BuildStep(*spec, 0, shape, {.tensors = source.tensors, .state = &*layout});
  ASSERT_TRUE(step.has_value()) << step.error();
  std::vector<ir::TensorId> staged;
  for (const co::StepInput& in : step->inputs) {
    if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
  }
  const pl::DeviceFacts device{
      .device_class = "sm_121", .arch = 121, .features = llmp::execution::FeaturesForArch(121)};
  const auto count_in = [&](std::span<const std::string_view> disabled,
                            std::string_view implementation) -> std::size_t {
    pl::Policy policy;
    policy.disabled = {"hc_prep", "moe_experts", "gdn_step", "gdn_gates"};
    for (const std::string_view d : disabled) policy.disabled.emplace_back(d);
    pl::Canonicalize(policy);
    auto plan = pl::Plan(step->graph.Clone(), *registry_, device, policy,
                         {.staged = staged,
                          .written = &kg::WrittenBytes,
                          .within = &kg::WithinRoot,
                          .shape = &shape});
    EXPECT_TRUE(plan.has_value()) << (plan ? "" : plan.error().detail);
    if (!plan) return 0;
    const llmp::kernels::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, *step, shape, addresses, 8192}, *registry_,
                                 kg::DeviceChoicesOf(launch()),
                                 {.device_masks = true, .frozen_host_masks = true});
    EXPECT_TRUE(lowered.has_value()) << (lowered ? "" : lowered.error().detail);
    if (!lowered) return 0;
    return static_cast<std::size_t>(std::ranges::count_if(
        lowered->plan.steps, [&](const auto& s) { return s.implementation == implementation; }));
  };
  for (const auto& [pattern, impl] : {std::pair{std::string_view{"hc_combine"}, kg::kHcCombineName},
                                      {std::string_view{"hc_mix"}, kg::kHcNormName},
                                      {std::string_view{"hc_mix"}, kg::kHcMixName},
                                      {std::string_view{"moe_glu"}, kg::kMoeGluName},
                                      {std::string_view{"moe_combine"}, kg::kMoeCombineName},
                                      {std::string_view{"gdn_conv"}, kg::kGdnConvName},
                                      {std::string_view{"gdn_norm_gate"}, kg::kGdnNormGateName}}) {
    EXPECT_GT(count_in({}, impl), 0U) << pattern << " -> " << impl;
    const std::array<std::string_view, 1> off = {pattern};
    EXPECT_EQ(count_in(off, impl), 0U) << pattern << " -> " << impl;
  }

  // Unsupported shapes fall back to primitive decompositions in the planner.
  const auto f32 = [&](std::int64_t a, std::int64_t b, std::int64_t d = 1) {
    return ggml_new_tensor_3d(c(), GGML_TYPE_F32, a, b, d);
  };
  EXPECT_NE(PlannedFor(kg::HcCombine(c(), f32(1026, 4, 2), f32(1026, 2), f32(4, 2))),
            kg::kHcCombineName);
  EXPECT_EQ(PlannedFor(kg::HcNorm(c(), f32(512, 4, 2), f32(2048, 1), kEps, GGML_TYPE_F32)),
            kg::kHcNormName);
  EXPECT_EQ(PlannedFor(kg::HcMix(c(), f32(512, 4, 2), f32(2048, 1), f32(2048, 2), kEps)),
            kg::kHcMixName);
  EXPECT_NE(PlannedFor(kg::GdnConv(c(), f32(10240, 3), f32(20480, 1), f32(3, 10240), 4096, 128,
                                   kEps / 128.0f, 1.0f / std::sqrt(128.0f))),
            kg::kGdnConvName);
  EXPECT_NE(PlannedFor(kg::GdnNormGate(c(), f32(64, 48, 3), f32(64, 1), f32(64 * 48, 3), kEps,
                                       GGML_TYPE_F32)),
            kg::kGdnNormGateName);
}

TEST_F(Qwen38FusedTest, HcPrepQuantizedInjectMatchesBf16) {
  constexpr std::int64_t width = 256;
  constexpr std::int64_t hc = 4;
  constexpr std::int64_t wide = width * hc;
  const auto to_bf16 = [](float v) -> std::uint16_t {
    std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(u >> 16U);
  };
  const auto from_bf16 = [](std::uint16_t h) -> float {
    return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U);
  };
  const auto e4m3_to_f32 = [](std::uint8_t b) -> float {
    const std::uint32_t mag = b & 0x7FU;
    if (mag == 0x7FU) return std::numeric_limits<float>::quiet_NaN();
    const std::uint32_t e = mag >> 3U;
    const std::uint32_t m = mag & 7U;
    const float v = e != 0 ? std::bit_cast<float>(((e + 120U) << 23U) | (m << 20U))
                           : static_cast<float>(m) * 0.001953125f;
    return (b & 0x80U) != 0 ? -v : v;
  };
  const auto e8m0_to_f32 = [](std::uint8_t b) -> float {
    return b != 0 ? std::bit_cast<float>(static_cast<std::uint32_t>(b) << 23U)
                  : std::bit_cast<float>(0x00400000U);
  };

  // 1) Affine 4-bit bias-mode (group=32 and group=64, BF16 scales/biases) vs exact BF16 dequant.
  for (const int group : {32, 64}) {
    SCOPED_TRACE(group);
    for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{4}, std::int64_t{65}}) {
      SCOPED_TRACE(rows);
      const auto seed_r = static_cast<std::uint64_t>(rows) + static_cast<std::uint64_t>(group);
      const auto x_host = Normal(101U + seed_r, static_cast<std::size_t>(wide * rows));
      const auto norm_host = Normal(202U + seed_r, static_cast<std::size_t>(wide), 0.2f, 1.0f);
      const auto out_host = Normal(303U + seed_r, static_cast<std::size_t>(width * rows));
      const auto lin_host = Normal(404U + seed_r, static_cast<std::size_t>(hc * rows));

      const std::int64_t groups = wide / group;
      std::vector<std::uint8_t> codes(static_cast<std::size_t>((wide / 2) * hc));
      std::vector<std::uint16_t> scales(static_cast<std::size_t>(groups * hc));
      std::vector<std::uint16_t> biases(static_cast<std::size_t>(groups * hc));
      std::vector<std::uint16_t> bf16_ref(static_cast<std::size_t>(wide * hc));
      std::mt19937 rng(static_cast<std::uint32_t>(505 + rows + group));
      for (std::int64_t m = 0; m < hc; ++m) {
        for (std::int64_t g = 0; g < groups; ++g) {
          // Power-of-two scales & exact BF16 biases so s * q + b is exact in BF16.
          const std::uint16_t sb = to_bf16(0.0625f * static_cast<float>(1 + (rng() % 4)));
          const std::uint16_t bb = to_bf16(-0.5f + 0.125f * static_cast<float>(rng() % 8));
          scales[static_cast<std::size_t>(m * groups + g)] = sb;
          biases[static_cast<std::size_t>(m * groups + g)] = bb;
          const float sf = from_bf16(sb);
          const float bf = from_bf16(bb);
          for (int i = 0; i < group; i += 2) {
            const std::uint8_t q0 = static_cast<std::uint8_t>(rng() & 15U);
            const std::uint8_t q1 = static_cast<std::uint8_t>(rng() & 15U);
            codes[static_cast<std::size_t>((m * (wide / 2)) + ((g * group + i) / 2))] =
                static_cast<std::uint8_t>(q0 | (q1 << 4U));
            bf16_ref[static_cast<std::size_t>(m * wide + g * group + i)] =
                to_bf16(std::fmaf(sf, static_cast<float>(q0), bf));
            bf16_ref[static_cast<std::size_t>(m * wide + g * group + i + 1)] =
                to_bf16(std::fmaf(sf, static_cast<float>(q1), bf));
          }
        }
      }
      ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, hc, rows), x_host);
      ggml_tensor* norm = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, wide), norm_host);
      ggml_tensor* out = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), out_host);
      ggml_tensor* lin = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hc, rows), lin_host);
      ggml_tensor* w_bf16 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, wide, hc), bf16_ref);
      ggml_tensor* c_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, wide / 2, hc), codes);
      ggml_tensor* s_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, groups * 2, hc), scales);
      ggml_tensor* b_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, groups * 2, hc), biases);

      ggml_tensor* ref_blob = kg::HcPrep(c(), x, norm, w_bf16, out, lin, kEps);
      kg::HcInjectSpec spec{.kind = kg::HcInjectKind::kAffine,
                            .codes = c_t,
                            .scales = s_t,
                            .aux = b_t,
                            .bits = 4,
                            .group = static_cast<std::uint16_t>(group),
                            .scale_elem = 2,
                            .zero_point = false};
      ggml_tensor* q_blob = kg::HcPrepQuantized(c(), x, norm, spec, out, lin, kEps);
      ASSERT_NE(ref_blob, nullptr);
      ASSERT_NE(q_blob, nullptr);
      Run({ref_blob, q_blob});
      const kg::HcPrepLayout l{
          .width = width, .hc = hc, .t = rows, .combine = true, .inject = true};
      const auto ref_bytes = Download<std::uint8_t>(ref_blob);
      const auto q_bytes = Download<std::uint8_t>(q_blob);
      ASSERT_EQ(ref_bytes.size(), q_bytes.size());
      std::vector<float> ref_logits(static_cast<std::size_t>(hc * rows));
      std::vector<float> q_logits(static_cast<std::size_t>(hc * rows));
      std::memcpy(ref_logits.data(), ref_bytes.data() + l.logits(), ref_logits.size() * 4);
      std::memcpy(q_logits.data(), q_bytes.data() + l.logits(), q_logits.size() * 4);
      if (rows > 8) {
        ExpectSame(q_logits, ref_logits, "HcPrep kAffine logits vs BF16");
      } else {
        for (std::size_t i = 0; i < q_logits.size(); ++i) {
          EXPECT_NEAR(q_logits[i], ref_logits[i], 1e-5f * std::max(1.0f, std::fabs(ref_logits[i])))
              << "HcPrep kAffine logits vs BF16 at " << i;
        }
      }
    }
  }

  for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{4}, std::int64_t{65}}) {
    SCOPED_TRACE(rows);
    const auto seed_r = static_cast<std::uint64_t>(rows);
    const auto x_host = Normal(101U + seed_r, static_cast<std::size_t>(wide * rows));
    const auto norm_host = Normal(202U + seed_r, static_cast<std::size_t>(wide), 0.2f, 1.0f);
    const auto out_host = Normal(303U + seed_r, static_cast<std::size_t>(width * rows));
    const auto lin_host = Normal(404U + seed_r, static_cast<std::size_t>(hc * rows));

    // 2) MXFP8 split vs exact BF16 dequant (E4M3 * E8M0 is exact in BF16).
    {
      const std::int64_t blocks = wide / 32;
      std::vector<std::uint8_t> codes(static_cast<std::size_t>(wide * hc));
      std::vector<std::uint8_t> scales(static_cast<std::size_t>(blocks * hc));
      std::vector<std::uint16_t> bf16_ref(static_cast<std::size_t>(wide * hc));
      std::mt19937 rng(static_cast<std::uint32_t>(707 + rows));
      for (std::int64_t m = 0; m < hc; ++m) {
        for (std::int64_t b = 0; b < blocks; ++b) {
          const std::uint8_t sb = static_cast<std::uint8_t>(124 + (rng() % 6));
          scales[static_cast<std::size_t>(m * blocks + b)] = sb;
          const float sf = e8m0_to_f32(sb);
          for (int i = 0; i < 32; ++i) {
            std::uint8_t cb = static_cast<std::uint8_t>(rng() & 0x7EU);
            if ((rng() & 1U) != 0U) cb |= 0x80U;
            codes[static_cast<std::size_t>(m * wide + b * 32 + i)] = cb;
            bf16_ref[static_cast<std::size_t>(m * wide + b * 32 + i)] =
                to_bf16(e4m3_to_f32(cb) * sf);
          }
        }
      }
      ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, hc, rows), x_host);
      ggml_tensor* norm = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, wide), norm_host);
      ggml_tensor* w_bf16 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, wide, hc), bf16_ref);
      ggml_tensor* c_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, wide, hc), codes);
      ggml_tensor* s_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, blocks, hc), scales);
      ggml_tensor* ref_blob = kg::HcPrep(c(), x, norm, w_bf16, nullptr, nullptr, kEps);
      kg::HcInjectSpec spec{.kind = kg::HcInjectKind::kMxfp8Split, .codes = c_t, .scales = s_t};
      ggml_tensor* q_blob = kg::HcPrepQuantized(c(), x, norm, spec, nullptr, nullptr, kEps);
      ASSERT_NE(ref_blob, nullptr);
      ASSERT_NE(q_blob, nullptr);
      Run({ref_blob, q_blob});
      const kg::HcPrepLayout l{
          .width = width, .hc = hc, .t = rows, .combine = false, .inject = true};
      const auto ref_bytes = Download<std::uint8_t>(ref_blob);
      const auto q_bytes = Download<std::uint8_t>(q_blob);
      std::vector<float> ref_logits(static_cast<std::size_t>(hc * rows));
      std::vector<float> q_logits(static_cast<std::size_t>(hc * rows));
      std::memcpy(ref_logits.data(), ref_bytes.data() + l.logits(), ref_logits.size() * 4);
      std::memcpy(q_logits.data(), q_bytes.data() + l.logits(), q_logits.size() * 4);
      if (rows > 8) {
        ExpectSame(q_logits, ref_logits, "HcPrep kMxfp8Split logits vs BF16");
      } else {
        for (std::size_t i = 0; i < q_logits.size(); ++i) {
          EXPECT_NEAR(q_logits[i], ref_logits[i], 1e-5f * std::max(1.0f, std::fabs(ref_logits[i])))
              << "HcPrep kMxfp8Split logits vs BF16 at " << i;
        }
      }
    }
  }
}

TEST_F(Qwen38FusedTest, HcPrepPrefillWideMatchesBf16) {
  // Exercises HcPrepPrefillKernel's multi-step c4 loop (width/4 = 512 > 256)
  // and tail token handling (rows = 65 = 16 * 4 + 1).
  constexpr std::int64_t width = 2048;
  constexpr std::int64_t hc = 4;
  constexpr std::int64_t wide = width * hc;
  constexpr std::int64_t rows = 65;
  constexpr int group = 64;
  const auto to_bf16 = [](float v) -> std::uint16_t {
    std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(u >> 16U);
  };
  const auto from_bf16 = [](std::uint16_t h) -> float {
    return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U);
  };
  const auto x_host = Normal(1101U, static_cast<std::size_t>(wide * rows));
  const auto norm_host = Normal(1202U, static_cast<std::size_t>(wide), 0.2f, 1.0f);
  const auto out_host = Normal(1303U, static_cast<std::size_t>(width * rows));
  const auto lin_host = Normal(1404U, static_cast<std::size_t>(hc * rows));
  const std::int64_t groups = wide / group;
  std::vector<std::uint8_t> codes(static_cast<std::size_t>((wide / 2) * hc));
  std::vector<std::uint16_t> scales(static_cast<std::size_t>(groups * hc));
  std::vector<std::uint16_t> biases(static_cast<std::size_t>(groups * hc));
  std::vector<std::uint16_t> bf16_ref(static_cast<std::size_t>(wide * hc));
  std::mt19937 rng(1505U);
  for (std::int64_t m = 0; m < hc; ++m) {
    for (std::int64_t g = 0; g < groups; ++g) {
      const std::uint16_t sb = to_bf16(0.0625f * static_cast<float>(1 + (rng() % 4)));
      const std::uint16_t bb = to_bf16(-0.5f + 0.125f * static_cast<float>(rng() % 8));
      scales[static_cast<std::size_t>(m * groups + g)] = sb;
      biases[static_cast<std::size_t>(m * groups + g)] = bb;
      const float sf = from_bf16(sb);
      const float bf = from_bf16(bb);
      for (int i = 0; i < group; i += 2) {
        const std::uint8_t q0 = static_cast<std::uint8_t>(rng() & 15U);
        const std::uint8_t q1 = static_cast<std::uint8_t>(rng() & 15U);
        codes[static_cast<std::size_t>((m * (wide / 2)) + ((g * group + i) / 2))] =
            static_cast<std::uint8_t>(q0 | (q1 << 4U));
        bf16_ref[static_cast<std::size_t>(m * wide + g * group + i)] =
            to_bf16(std::fmaf(sf, static_cast<float>(q0), bf));
        bf16_ref[static_cast<std::size_t>(m * wide + g * group + i + 1)] =
            to_bf16(std::fmaf(sf, static_cast<float>(q1), bf));
      }
    }
  }
  ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, hc, rows), x_host);
  ggml_tensor* norm = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, wide), norm_host);
  ggml_tensor* out = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), out_host);
  ggml_tensor* lin = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hc, rows), lin_host);
  ggml_tensor* w_bf16 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, wide, hc), bf16_ref);
  ggml_tensor* c_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, wide / 2, hc), codes);
  ggml_tensor* s_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, groups * 2, hc), scales);
  ggml_tensor* b_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, groups * 2, hc), biases);

  ggml_tensor* ref_blob = kg::HcPrep(c(), x, norm, w_bf16, out, lin, kEps);
  kg::HcInjectSpec spec{.kind = kg::HcInjectKind::kAffine,
                        .codes = c_t,
                        .scales = s_t,
                        .aux = b_t,
                        .bits = 4,
                        .group = group,
                        .scale_elem = 2,
                        .zero_point = false};
  ggml_tensor* q_blob = kg::HcPrepQuantized(c(), x, norm, spec, out, lin, kEps);
  ASSERT_NE(ref_blob, nullptr);
  ASSERT_NE(q_blob, nullptr);
  Run({ref_blob, q_blob});
  const kg::HcPrepLayout l{.width = width, .hc = hc, .t = rows, .combine = true, .inject = true};
  const auto ref_bytes = Download<std::uint8_t>(ref_blob);
  const auto q_bytes = Download<std::uint8_t>(q_blob);
  ASSERT_EQ(ref_bytes.size(), q_bytes.size());
  EXPECT_EQ(std::memcmp(q_bytes.data() + kg::HcPrepLayout::streams(),
                        ref_bytes.data() + kg::HcPrepLayout::streams(), l.streams_bytes()),
            0);
  EXPECT_EQ(std::memcmp(q_bytes.data() + l.normed(), ref_bytes.data() + l.normed(),
                        static_cast<std::size_t>(wide * rows * 2)),
            0);
  std::vector<float> ref_logits(static_cast<std::size_t>(hc * rows));
  std::vector<float> q_logits(static_cast<std::size_t>(hc * rows));
  std::memcpy(ref_logits.data(), ref_bytes.data() + l.logits(), ref_logits.size() * 4);
  std::memcpy(q_logits.data(), q_bytes.data() + l.logits(), q_logits.size() * 4);
  ExpectSame(q_logits, ref_logits, "HcPrepPrefill wide kAffine logits vs BF16");
}

TEST_F(Qwen38FusedTest, HcMixBf16SkipF32MatchesFullAndSkipsMixedWrites) {
  constexpr std::int64_t width = 256;
  constexpr std::int64_t rows = 37;
  const auto to_bf16 = [](float v) -> std::uint16_t {
    std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(u >> 16U);
  };
  for (const std::int64_t hc : {std::int64_t{4}, std::int64_t{2}}) {
    const std::int64_t wide = width * hc;
    const auto xn_f =
        Normal(2100U + static_cast<std::uint64_t>(hc), static_cast<std::size_t>(wide * rows));
    const auto gate_f =
        Normal(2200U + static_cast<std::uint64_t>(hc), static_cast<std::size_t>(wide * rows));
    std::vector<std::uint16_t> xn_b(xn_f.size());
    std::vector<std::uint16_t> gate_b(gate_f.size());
    std::ranges::transform(xn_f, xn_b.begin(), to_bf16);
    std::ranges::transform(gate_f, gate_b.begin(), to_bf16);
    ggml_tensor* xn = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, wide, rows), xn_b);
    ggml_tensor* gate = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, wide, rows), gate_b);
    EXPECT_EQ(kg::HcMixBf16(c(), xn, gate, hc, false, false, false), nullptr);
    ggml_tensor* full = kg::HcMixBf16(c(), xn, gate, hc, true, true, true);
    ggml_tensor* skip = kg::HcMixBf16(c(), xn, gate, hc, true, true, false);
    ASSERT_NE(full, nullptr);
    ASSERT_NE(skip, nullptr);
    Run({full, skip});
    const kg::HcMixLayout layout{.width = width, .t = rows, .mxfp8 = true, .bf16 = true};
    const auto full_bytes = Download<std::uint8_t>(full);
    const auto skip_bytes = Download<std::uint8_t>(skip);
    ASSERT_EQ(full_bytes.size(), skip_bytes.size());
    EXPECT_EQ(std::memcmp(skip_bytes.data() + layout.quantized(),
                          full_bytes.data() + layout.quantized(), layout.quantized_bytes()),
              0);
    EXPECT_EQ(
        std::memcmp(skip_bytes.data() + layout.rounded(), full_bytes.data() + layout.rounded(),
                    static_cast<std::size_t>(width * rows * 2)),
        0);
  }
}

TEST_F(Qwen38FusedTest, PleMixMatchesUnfusedBitForBit) {
  constexpr std::int64_t hc = 4;
  constexpr std::int64_t conv = 4;
  constexpr std::int64_t dil = 1;
  constexpr std::int64_t hist = (conv - 1) * dil;
  struct Case {
    std::int64_t width;
    std::int64_t rows;
  };
  for (const Case tc :
       {Case{256, 1}, Case{256, 4}, Case{256, 65}, Case{256, 4096}, Case{2560, 4}}) {
    SCOPED_TRACE(std::to_string(tc.width) + "x" + std::to_string(tc.rows));
    const std::int64_t width = tc.width;
    const std::int64_t rows = tc.rows;
    const std::int64_t hw = width * hc;
    const auto sw = static_cast<std::uint64_t>(width);
    const auto sr = static_cast<std::uint64_t>(rows);
    const auto res_host = Normal(11U + sr + sw, static_cast<std::size_t>(hw * rows));
    const auto key_host = Normal(22U + sr + sw, static_cast<std::size_t>(hw * rows));
    const auto val_host = Normal(33U + sr + sw, static_cast<std::size_t>(width * rows));
    const auto nk_host = Normal(44U + sw, static_cast<std::size_t>(hw), 0.2f, 1.0f);
    const auto nq_host = Normal(55U + sw, static_cast<std::size_t>(hw), 0.2f, 1.0f);
    const auto nc_host = Normal(66U + sw, static_cast<std::size_t>(hw), 0.2f, 1.0f);
    const auto cw_host = Normal(77U + sw, static_cast<std::size_t>(conv * hw), 0.3f, 0.0f);
    const auto hist_host = Normal(88U + sw, static_cast<std::size_t>(hist * hw));

    ggml_tensor* res = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, hc, rows), res_host);
    ggml_tensor* key_raw = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hw, rows), key_host);
    ggml_tensor* val = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), val_host);
    ggml_tensor* nk = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, hw), nk_host);
    ggml_tensor* nq = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, hw), nq_host);
    ggml_tensor* nc = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, hw), nc_host);
    ggml_tensor* cw = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, conv, hw), cw_host);
    ggml_tensor* h_ref = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hist * hw, 1), hist_host);
    ggml_tensor* h_fused = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hist * hw, 1), hist_host);

    // Unfused PleEmit graph directly in GGML.
    const auto grouped = [&](ggml_tensor* x, ggml_tensor* w) {
      ggml_tensor* t = ggml_rms_norm(c(), ggml_reshape_3d(c(), x, width, hc, rows), kEps);
      t = ggml_mul(c(), ggml_reshape_2d(c(), t, hw, rows), w);
      return ggml_reshape_3d(c(), t, width, hc, rows);
    };
    ggml_tensor* v3 = ggml_repeat(c(), ggml_reshape_3d(c(), val, width, 1, rows),
                                  ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, hc, rows));
    ggml_tensor* key = grouped(key_raw, nk);
    ggml_tensor* query = grouped(res, nq);
    ggml_tensor* s = ggml_scale(c(), ggml_sum_rows(c(), ggml_mul(c(), key, query)),
                                1.0f / std::sqrt(static_cast<float>(width)));
    ggml_tensor* sign = ggml_sgn(c(), s);
    ggml_tensor* mag = ggml_sqrt(
        c(), ggml_clamp(c(), ggml_abs(c(), s), 1e-6f, std::numeric_limits<float>::infinity()));
    ggml_tensor* gate = ggml_sigmoid(c(), ggml_mul(c(), sign, mag));
    ggml_tensor* gated = ggml_mul(c(), v3, gate);
    ggml_tensor* norm_g =
        ggml_reshape_3d(c(), grouped(ggml_reshape_2d(c(), gated, hw, rows), nc), hw, rows, 1);
    ggml_tensor* padded = ggml_concat(c(), ggml_reshape_3d(c(), h_ref, hist, hw, 1),
                                      ggml_cont(c(), ggml_transpose(c(), norm_g)), 0);
    ggml_tensor* tail = ggml_cont(
        c(), ggml_view_3d(c(), padded, hist, hw, 1, padded->nb[1], padded->nb[2],
                          static_cast<std::size_t>(padded->ne[0] - hist) * padded->nb[0]));
    ggml_tensor* ref_hist_next = ggml_reshape_2d(c(), tail, hist * hw, 1);
    ggml_tensor* sum = nullptr;
    for (std::int64_t k = 0; k < conv; ++k) {
      const std::int64_t start = hist - ((conv - 1 - k) * dil);
      ggml_tensor* shifted = ggml_cont(
          c(),
          ggml_transpose(c(), ggml_view_3d(c(), padded, rows, hw, 1, padded->nb[1], padded->nb[2],
                                           static_cast<std::size_t>(start) * padded->nb[0])));
      ggml_tensor* wk =
          ggml_reshape_1d(c(),
                          ggml_cont(c(), ggml_view_2d(c(), cw, 1, hw, cw->nb[1],
                                                      static_cast<std::size_t>(k) * cw->nb[0])),
                          hw);
      ggml_tensor* term = ggml_mul(c(), shifted, wk);
      sum = sum ? ggml_add(c(), sum, term) : term;
    }
    ggml_tensor* conv_out =
        ggml_reshape_3d(c(), ggml_cont(c(), ggml_silu(c(), sum)), width, hc, rows);
    ggml_tensor* ref_out = ggml_add(c(), res, ggml_add(c(), gated, conv_out));

    // Fused PleMix node.
    const std::array<ggml_tensor*, 1> hists = {h_fused};
    ggml_tensor* fused_blob =
        kg::PleMix(c(), res, key_raw, val, nk, nq, nc, cw, hists, conv, dil, kEps);
    ASSERT_NE(fused_blob, nullptr);
    Run({ref_out, ref_hist_next, fused_blob});

    const auto want_out = Download<float>(ref_out);
    const auto want_hist = Download<float>(ref_hist_next);
    const auto fused_bytes = Download<std::uint8_t>(fused_blob);
    std::vector<float> got_out(static_cast<std::size_t>(hw * rows));
    std::memcpy(got_out.data(), fused_bytes.data(), got_out.size() * sizeof(float));
    const auto got_hist = Download<float>(h_fused);
    ExpectSame(got_out, want_out, "PleMix residual output");
    ExpectSame(got_hist, want_hist, "PleMix updated history");
  }

  // Multi-owner (owners = 2 and owners = 4 = kPleOwnersMax, n = 2 rows per owner) bit-for-bit
  // check.
  for (const std::int64_t owners : {std::int64_t{2}, std::int64_t{4}}) {
    constexpr std::int64_t width = 256;
    constexpr std::int64_t n = 2;
    const std::int64_t rows = owners * n;
    constexpr std::int64_t hw = width * hc;
    const auto seed_base = static_cast<unsigned>(500 + (owners * 20));
    const auto res_host = Normal(seed_base + 1U, static_cast<std::size_t>(hw * rows));
    const auto key_host = Normal(seed_base + 2U, static_cast<std::size_t>(hw * rows));
    const auto val_host = Normal(seed_base + 3U, static_cast<std::size_t>(width * rows));
    const auto nk_host = Normal(seed_base + 4U, static_cast<std::size_t>(hw), 0.2f, 1.0f);
    const auto nq_host = Normal(seed_base + 5U, static_cast<std::size_t>(hw), 0.2f, 1.0f);
    const auto nc_host = Normal(seed_base + 6U, static_cast<std::size_t>(hw), 0.2f, 1.0f);
    const auto cw_host = Normal(seed_base + 7U, static_cast<std::size_t>(conv * hw), 0.3f, 0.0f);

    ggml_tensor* res = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, hc, rows), res_host);
    ggml_tensor* key_raw = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hw, rows), key_host);
    ggml_tensor* val = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, rows), val_host);
    ggml_tensor* nk = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, hw), nk_host);
    ggml_tensor* nq = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, hw), nq_host);
    ggml_tensor* nc = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, hw), nc_host);
    ggml_tensor* cw = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, conv, hw), cw_host);
    std::vector<ggml_tensor*> h_ref(static_cast<std::size_t>(owners));
    std::vector<ggml_tensor*> h_fused(static_cast<std::size_t>(owners));
    for (std::int64_t o = 0; o < owners; ++o) {
      const auto h_host =
          Normal(seed_base + 8U + static_cast<unsigned>(o), static_cast<std::size_t>(hist * hw));
      h_ref[static_cast<std::size_t>(o)] =
          Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hist * hw, 1), h_host);
      h_fused[static_cast<std::size_t>(o)] =
          Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hist * hw, 1), h_host);
    }

    const auto grouped = [&](ggml_tensor* x, ggml_tensor* w) {
      ggml_tensor* t = ggml_rms_norm(c(), ggml_reshape_3d(c(), x, width, hc, rows), kEps);
      t = ggml_mul(c(), ggml_reshape_2d(c(), t, hw, rows), w);
      return ggml_reshape_3d(c(), t, width, hc, rows);
    };
    ggml_tensor* v3 = ggml_repeat(c(), ggml_reshape_3d(c(), val, width, 1, rows),
                                  ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, hc, rows));
    ggml_tensor* key = grouped(key_raw, nk);
    ggml_tensor* query = grouped(res, nq);
    ggml_tensor* s = ggml_scale(c(), ggml_sum_rows(c(), ggml_mul(c(), key, query)),
                                1.0f / std::sqrt(static_cast<float>(width)));
    ggml_tensor* gate = ggml_sigmoid(
        c(), ggml_mul(c(), ggml_sgn(c(), s),
                      ggml_sqrt(c(), ggml_clamp(c(), ggml_abs(c(), s), 1e-6f,
                                                std::numeric_limits<float>::infinity()))));
    ggml_tensor* gated = ggml_mul(c(), v3, gate);
    ggml_tensor* norm_g =
        ggml_reshape_3d(c(), grouped(ggml_reshape_2d(c(), gated, hw, rows), nc), hw, rows, 1);
    ggml_tensor* joined = nullptr;
    std::vector<ggml_tensor*> ref_hist_next(static_cast<std::size_t>(owners));
    for (std::int64_t o = 0; o < owners; ++o) {
      ggml_tensor* mine = ggml_view_3d(c(), norm_g, hw, n, 1, norm_g->nb[1], norm_g->nb[1] * n,
                                       static_cast<std::size_t>(o * n) * norm_g->nb[1]);
      ggml_tensor* padded =
          ggml_concat(c(), ggml_reshape_3d(c(), h_ref[static_cast<std::size_t>(o)], hist, hw, 1),
                      ggml_cont(c(), ggml_transpose(c(), mine)), 0);
      ggml_tensor* tail = ggml_cont(
          c(), ggml_view_3d(c(), padded, hist, hw, 1, padded->nb[1], padded->nb[2],
                            static_cast<std::size_t>(padded->ne[0] - hist) * padded->nb[0]));
      ref_hist_next[static_cast<std::size_t>(o)] = ggml_reshape_2d(c(), tail, hist * hw, 1);
      ggml_tensor* sum = nullptr;
      for (std::int64_t k = 0; k < conv; ++k) {
        const std::int64_t start = hist - ((conv - 1 - k) * dil);
        ggml_tensor* shifted = ggml_cont(
            c(),
            ggml_transpose(c(), ggml_view_3d(c(), padded, n, hw, 1, padded->nb[1], padded->nb[2],
                                             static_cast<std::size_t>(start) * padded->nb[0])));
        ggml_tensor* wk =
            ggml_reshape_1d(c(),
                            ggml_cont(c(), ggml_view_2d(c(), cw, 1, hw, cw->nb[1],
                                                        static_cast<std::size_t>(k) * cw->nb[0])),
                            hw);
        ggml_tensor* term = ggml_mul(c(), shifted, wk);
        sum = sum ? ggml_add(c(), sum, term) : term;
      }
      joined = joined ? ggml_concat(c(), joined, sum, 1) : sum;
    }
    ggml_tensor* conv_out =
        ggml_reshape_3d(c(), ggml_cont(c(), ggml_silu(c(), joined)), width, hc, rows);
    ggml_tensor* ref_out = ggml_add(c(), res, ggml_add(c(), gated, conv_out));
    ggml_tensor* fused_blob =
        kg::PleMix(c(), res, key_raw, val, nk, nq, nc, cw, h_fused, conv, dil, kEps);
    ASSERT_NE(fused_blob, nullptr);
    std::vector<ggml_tensor*> targets = {ref_out, fused_blob};
    targets.insert(targets.end(), ref_hist_next.begin(), ref_hist_next.end());
    Run(targets);

    const auto want_out = Download<float>(ref_out);
    const auto fused_bytes = Download<std::uint8_t>(fused_blob);
    std::vector<float> got_out(static_cast<std::size_t>(hw * rows));
    std::memcpy(got_out.data(), fused_bytes.data(), got_out.size() * sizeof(float));
    ExpectSame(got_out, want_out, "PleMix multi-owner residual output");
    for (std::size_t o = 0; o < static_cast<std::size_t>(owners); ++o) {
      ExpectSame(Download<float>(h_fused[o]), Download<float>(ref_hist_next[o]),
                 "PleMix multi-owner updated history");
    }
  }
}

TEST_F(Qwen38FusedTest, PleMixFusedDecodeGridMatchesUnfusedBitForBit) {
  struct Case {
    std::int64_t width;
    std::int64_t hc;
    std::int64_t owners;
    std::int64_t n_per_owner;
    std::int64_t conv;
    std::int64_t dil;
  };
  const std::array<Case, 9> cases = {{
      // Sweep n_per_owner = 1..4, hc = 2..4, hist = (conv-1)*dil = 1..4, widths up to 4096.
      {.width = 256, .hc = 2, .owners = 1, .n_per_owner = 1, .conv = 2, .dil = 1},  // hist=1
      {.width = 256, .hc = 2, .owners = 2, .n_per_owner = 2, .conv = 3, .dil = 1},  // hist=2
      {.width = 256, .hc = 3, .owners = 1, .n_per_owner = 3, .conv = 4, .dil = 1},  // hist=3
      {.width = 256, .hc = 4, .owners = 2, .n_per_owner = 4, .conv = 5, .dil = 1},  // hist=4
      {.width = 256, .hc = 2, .owners = 3, .n_per_owner = 3, .conv = 3, .dil = 2},  // hist=4, dil=2
      {.width = 2560, .hc = 4, .owners = 1, .n_per_owner = 1, .conv = 4, .dil = 1},
      {.width = 2560, .hc = 4, .owners = 2, .n_per_owner = 3, .conv = 4, .dil = 1},
      {.width = 2560, .hc = 4, .owners = 4, .n_per_owner = 4, .conv = 4, .dil = 1},
      {.width = 4096, .hc = 2, .owners = 1, .n_per_owner = 2, .conv = 4, .dil = 1},
  }};
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(1024)));
    const auto& tc = cases[ci];
    const std::int64_t rows = tc.owners * tc.n_per_owner;
    const std::int64_t hw = tc.width * tc.hc;
    const std::int64_t hist = (tc.conv - 1) * tc.dil;
    SCOPED_TRACE("case=" + std::to_string(ci) + " w=" + std::to_string(tc.width) +
                 " hc=" + std::to_string(tc.hc) + " o=" + std::to_string(tc.owners) +
                 " n=" + std::to_string(tc.n_per_owner) + " hist=" + std::to_string(hist));
    const auto seed = static_cast<std::uint64_t>(900 + (ci * 31));
    const auto res_host = Normal(seed + 1U, static_cast<std::size_t>(hw * rows));
    const auto key_host = Normal(seed + 2U, static_cast<std::size_t>(hw * rows));
    const auto val_host = Normal(seed + 3U, static_cast<std::size_t>(tc.width * rows));
    const auto nk_host = Normal(seed + 4U, static_cast<std::size_t>(hw), 0.2f, 1.0f);
    const auto nq_host = Normal(seed + 5U, static_cast<std::size_t>(hw), 0.2f, 1.0f);
    const auto nc_host = Normal(seed + 6U, static_cast<std::size_t>(hw), 0.2f, 1.0f);
    const auto cw_host = Normal(seed + 7U, static_cast<std::size_t>(tc.conv * hw), 0.3f, 0.0f);

    ggml_tensor* res =
        Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.width, tc.hc, rows), res_host);
    ggml_tensor* key_raw = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hw, rows), key_host);
    ggml_tensor* val = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.width, rows), val_host);
    ggml_tensor* nk = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, hw), nk_host);
    ggml_tensor* nq = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, hw), nq_host);
    ggml_tensor* nc = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, hw), nc_host);
    ggml_tensor* cw = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.conv, hw), cw_host);
    std::vector<ggml_tensor*> h_ref(static_cast<std::size_t>(tc.owners));
    std::vector<ggml_tensor*> h_fused(static_cast<std::size_t>(tc.owners));
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      const auto h_host =
          Normal(seed + 8U + static_cast<std::uint64_t>(o), static_cast<std::size_t>(hist * hw));
      h_ref[static_cast<std::size_t>(o)] =
          Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hist * hw, 1), h_host);
      h_fused[static_cast<std::size_t>(o)] =
          Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, hist * hw, 1), h_host);
    }

    const auto grouped = [&](ggml_tensor* x, ggml_tensor* w) {
      ggml_tensor* t = ggml_rms_norm(c(), ggml_reshape_3d(c(), x, tc.width, tc.hc, rows), kEps);
      t = ggml_mul(c(), ggml_reshape_2d(c(), t, hw, rows), w);
      return ggml_reshape_3d(c(), t, tc.width, tc.hc, rows);
    };
    ggml_tensor* v3 = ggml_repeat(c(), ggml_reshape_3d(c(), val, tc.width, 1, rows),
                                  ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.width, tc.hc, rows));
    ggml_tensor* key = grouped(key_raw, nk);
    ggml_tensor* query = grouped(res, nq);
    ggml_tensor* s = ggml_scale(c(), ggml_sum_rows(c(), ggml_mul(c(), key, query)),
                                1.0f / std::sqrt(static_cast<float>(tc.width)));
    ggml_tensor* gate = ggml_sigmoid(
        c(), ggml_mul(c(), ggml_sgn(c(), s),
                      ggml_sqrt(c(), ggml_clamp(c(), ggml_abs(c(), s), 1e-6f,
                                                std::numeric_limits<float>::infinity()))));
    ggml_tensor* gated = ggml_mul(c(), v3, gate);
    ggml_tensor* norm_g =
        ggml_reshape_3d(c(), grouped(ggml_reshape_2d(c(), gated, hw, rows), nc), hw, rows, 1);
    ggml_tensor* joined = nullptr;
    std::vector<ggml_tensor*> ref_hist_next(static_cast<std::size_t>(tc.owners));
    for (std::int64_t o = 0; o < tc.owners; ++o) {
      ggml_tensor* mine =
          ggml_view_3d(c(), norm_g, hw, tc.n_per_owner, 1, norm_g->nb[1],
                       norm_g->nb[1] * static_cast<std::size_t>(tc.n_per_owner),
                       static_cast<std::size_t>(o * tc.n_per_owner) * norm_g->nb[1]);
      ggml_tensor* padded =
          ggml_concat(c(), ggml_reshape_3d(c(), h_ref[static_cast<std::size_t>(o)], hist, hw, 1),
                      ggml_cont(c(), ggml_transpose(c(), mine)), 0);
      ggml_tensor* tail = ggml_cont(
          c(), ggml_view_3d(c(), padded, hist, hw, 1, padded->nb[1], padded->nb[2],
                            static_cast<std::size_t>(padded->ne[0] - hist) * padded->nb[0]));
      ref_hist_next[static_cast<std::size_t>(o)] = ggml_reshape_2d(c(), tail, hist * hw, 1);
      ggml_tensor* sum = nullptr;
      for (std::int64_t k = 0; k < tc.conv; ++k) {
        const std::int64_t start = hist - ((tc.conv - 1 - k) * tc.dil);
        ggml_tensor* shifted = ggml_cont(
            c(),
            ggml_transpose(
                c(), ggml_view_3d(c(), padded, tc.n_per_owner, hw, 1, padded->nb[1], padded->nb[2],
                                  static_cast<std::size_t>(start) * padded->nb[0])));
        ggml_tensor* wk =
            ggml_reshape_1d(c(),
                            ggml_cont(c(), ggml_view_2d(c(), cw, 1, hw, cw->nb[1],
                                                        static_cast<std::size_t>(k) * cw->nb[0])),
                            hw);
        ggml_tensor* term = ggml_mul(c(), shifted, wk);
        sum = sum ? ggml_add(c(), sum, term) : term;
      }
      joined = joined ? ggml_concat(c(), joined, sum, 1) : sum;
    }
    ggml_tensor* conv_out =
        ggml_reshape_3d(c(), ggml_cont(c(), ggml_silu(c(), joined)), tc.width, tc.hc, rows);
    ggml_tensor* ref_out = ggml_add(c(), res, ggml_add(c(), gated, conv_out));
    ggml_tensor* fused_blob =
        kg::PleMix(c(), res, key_raw, val, nk, nq, nc, cw, h_fused, tc.conv, tc.dil, kEps);
    ASSERT_NE(fused_blob, nullptr);
    std::vector<ggml_tensor*> targets = {ref_out, fused_blob};
    targets.insert(targets.end(), ref_hist_next.begin(), ref_hist_next.end());
    Run(targets);

    const auto want_out = Download<float>(ref_out);
    const auto fused_bytes = Download<std::uint8_t>(fused_blob);
    std::vector<float> got_out(static_cast<std::size_t>(hw * rows));
    std::memcpy(got_out.data(), fused_bytes.data(), got_out.size() * sizeof(float));
    ExpectSame(got_out, want_out, "PleMixFusedDecode residual output");
    for (std::size_t o = 0; o < static_cast<std::size_t>(tc.owners); ++o) {
      ExpectSame(Download<float>(h_fused[o]), Download<float>(ref_hist_next[o]),
                 "PleMixFusedDecode updated history");
    }
  }
}

TEST_F(Qwen38FusedTest, GdnStepAndOwnersMultiTokenNormGateMatchUnfused) {
  constexpr std::int64_t kS = 128;
  constexpr std::int64_t kHeads = 8;
  constexpr std::int64_t kKHeads = 4;
  constexpr std::int64_t kCh = ((2 * kKHeads) + kHeads) * kS;

  // 1. Multi-token GdnOwnersStepNormGate (owners=2, n_per_owner=3, F32 & BF16 outputs).
  for (const ggml_type out_type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
    constexpr std::int64_t kOwners = 2;
    constexpr std::int64_t kN = 3;
    constexpr std::int64_t kTotal = kOwners * kN;
    const auto conv_h = Normal(1201U, static_cast<std::size_t>(kCh * kTotal), 0.5f);
    const auto g_h = Normal(1202U, static_cast<std::size_t>(kHeads * kTotal), 0.2f, -0.5f);
    const auto beta_h = Normal(1203U, static_cast<std::size_t>(kHeads * kTotal), 0.1f, 0.5f);
    const auto w_h = Normal(1204U, static_cast<std::size_t>(kS), 0.2f, 1.0f);
    const auto z_h = Normal(1205U, static_cast<std::size_t>(kS * kHeads * kTotal), 0.5f);

    ggml_tensor* conv = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kCh, kTotal), conv_h);
    ggml_tensor* g = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, kTotal), g_h);
    ggml_tensor* beta = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, kTotal), beta_h);
    ggml_tensor* w = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kS), w_h);
    ggml_tensor* z = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kS * kHeads, kTotal), z_h);

    std::array<ggml_tensor*, kOwners> st_ref{};
    std::array<ggml_tensor*, kOwners> st_fused{};
    for (std::size_t o = 0; o < kOwners; ++o) {
      const auto st_h = Normal(1210U + o, static_cast<std::size_t>(kS * kS * kHeads), 0.3f);
      st_ref[o] = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kS, kHeads), st_h);
      st_fused[o] = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kS, kHeads), st_h);
    }

    ggml_tensor* step_ref = kg::GdnOwnersStep(c(), conv, g, beta, st_ref, kKHeads, true);
    ggml_tensor* ng_ref = kg::GdnNormGate(c(), step_ref, w, z, kEps, out_type, 1);
    ggml_tensor* step_fused = kg::GdnOwnersStep(c(), conv, g, beta, st_fused, kKHeads, true);
    ggml_tensor* ng_fused = kg::GdnNormGate(c(), step_fused, w, z, kEps, out_type, 1);
    ASSERT_TRUE(kg::GdnOwnersStepNormGatePairs(step_fused, ng_fused));

    // Bind device buffers and run reference unfused vs fused directly.
    for (ggml_tensor* t : {step_ref, ng_ref, step_fused, ng_fused}) {
      kg::TensorArena::Bind(t, Allocate(ggml_nbytes(t)));
    }
    ASSERT_TRUE(kg::RunGdnOwnersStep(*launch_, step_ref).has_value());
    ASSERT_TRUE(kg::RunGdnNormGate(*launch_, ng_ref).has_value());
    ASSERT_TRUE(kg::RunGdnOwnersStepNormGate(*launch_, step_fused, ng_fused).has_value());
    Finish();

    if (out_type == GGML_TYPE_F32) {
      ExpectSame(Download<float>(ng_fused), Download<float>(ng_ref),
                 "GdnOwnersStepNormGateMulti F32");
    } else {
      EXPECT_EQ(Download<std::uint16_t>(ng_fused), Download<std::uint16_t>(ng_ref));
    }
    for (std::size_t o = 0; o < kOwners; ++o) {
      ExpectSame(Download<float>(st_fused[o]), Download<float>(st_ref[o]),
                 "GdnOwnersStepNormGateMulti state");
    }
  }

  // 1b. Read-only (verify) GdnOwnersConv + GdnOwnersStepNormGateMulti (owners=2, n=3)
  // leaves history and recurrent state untouched, and GdnOwnersCommitHist + GdnOwnersCommitStep
  // with differing per-owner keeps (keep = {1, 3}) matches solo GdnHistory + GdnStep bit-for-bit.
  {
    constexpr std::int64_t kOwners = 2;
    constexpr std::int64_t kN = 3;
    constexpr std::int64_t kTotal = kOwners * kN;
    const auto x_h = Normal(1250U, static_cast<std::size_t>(kCh * kTotal), 0.4f);
    const auto cw_h = Normal(1251U, static_cast<std::size_t>(4 * kCh), 0.3f);
    const auto g_h = Normal(1252U, static_cast<std::size_t>(kHeads * kTotal), 0.2f, -0.5f);
    const auto beta_h = Normal(1253U, static_cast<std::size_t>(kHeads * kTotal), 0.1f, 0.5f);
    const auto nw_h = Normal(1254U, static_cast<std::size_t>(kS), 0.2f, 1.0f);
    const auto z_h = Normal(1255U, static_cast<std::size_t>(kS * kHeads * kTotal), 0.5f);
    std::array<std::vector<float>, kOwners> hist_init;
    std::array<std::vector<float>, kOwners> st_init;
    std::array<ggml_tensor*, kOwners> hist_ro{};
    std::array<ggml_tensor*, kOwners> st_ro{};
    for (std::size_t o = 0; o < kOwners; ++o) {
      hist_init[o] = Normal(1260U + o, static_cast<std::size_t>(3 * kCh), 0.3f);
      st_init[o] = Normal(1270U + o, static_cast<std::size_t>(kS * kS * kHeads), 0.3f);
      hist_ro[o] = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3 * kCh), hist_init[o]);
      st_ro[o] = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kS, kHeads), st_init[o]);
    }
    ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kCh, kTotal), x_h);
    ggml_tensor* cw = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kCh), cw_h);
    ggml_tensor* g = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, kTotal), g_h);
    ggml_tensor* beta = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, kTotal), beta_h);
    ggml_tensor* nw = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kS), nw_h);
    ggml_tensor* z = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kS * kHeads, kTotal), z_h);

    ggml_tensor* conv_ro =
        kg::GdnOwnersConv(c(), x, cw, hist_ro, 2 * kKHeads * kS, kS, kEps, 1.0f, /*write=*/false);
    ggml_tensor* step_ro =
        kg::GdnOwnersStep(c(), conv_ro, g, beta, st_ro, kKHeads, true, /*write=*/false);
    ggml_tensor* ng_ro = kg::GdnNormGate(c(), step_ro, nw, z, kEps, GGML_TYPE_F32, 1);
    ASSERT_TRUE(kg::GdnOwnersStepNormGatePairs(step_ro, ng_ro));
    for (ggml_tensor* t : {conv_ro, step_ro, ng_ro}) {
      kg::TensorArena::Bind(t, Allocate(ggml_nbytes(t)));
    }
    ASSERT_TRUE(kg::RunGdnOwnersConv(*launch_, conv_ro).has_value());
    ASSERT_TRUE(kg::RunGdnOwnersStepNormGate(*launch_, step_ro, ng_ro).has_value());
    Finish();
    // Read-only verify must not modify history or recurrent state.
    for (std::size_t o = 0; o < kOwners; ++o) {
      ExpectSame(Download<float>(hist_ro[o]), hist_init[o], "GdnOwnersConv read_only history");
      ExpectSame(Download<float>(st_ro[o]), st_init[o], "GdnOwnersStepNormGate read_only state");
    }

    // Batched commit with differing keeps: owner 0 keeps 1, owner 1 keeps 3.
    const std::array<std::int32_t, kOwners> keeps{1, 3};
    std::vector<std::int32_t> pos_h(static_cast<std::size_t>(kTotal), 0);
    for (std::size_t o = 0; o < kOwners; ++o) {
      for (std::int64_t r = 0; r < kN; ++r) {
        pos_h[(o * static_cast<std::size_t>(kN)) + static_cast<std::size_t>(r)] =
            keeps[o] + static_cast<std::int32_t>(r);
      }
    }
    ggml_tensor* pos = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kTotal), pos_h);
    const auto conv_out_h = Download<float>(conv_ro);
    std::array<ggml_tensor*, 2 * kOwners> hist_pairs{};
    std::array<ggml_tensor*, 4 * kOwners> step_quads{};
    std::array<ggml_tensor*, kOwners> ref_hist{};
    std::array<ggml_tensor*, kOwners> ref_st{};
    for (std::size_t o = 0; o < kOwners; ++o) {
      const std::size_t row0 = o * static_cast<std::size_t>(kN);
      std::vector<float> qkv_o(x_h.begin() + static_cast<std::ptrdiff_t>(row0 * kCh),
                               x_h.begin() + static_cast<std::ptrdiff_t>((row0 + kN) * kCh));
      std::vector<float> conv_o(
          conv_out_h.begin() + static_cast<std::ptrdiff_t>(row0 * kCh),
          conv_out_h.begin() + static_cast<std::ptrdiff_t>((row0 + kN) * kCh));
      std::vector<float> g_o(g_h.begin() + static_cast<std::ptrdiff_t>(row0 * kHeads),
                             g_h.begin() + static_cast<std::ptrdiff_t>((row0 + kN) * kHeads));
      std::vector<float> b_o(beta_h.begin() + static_cast<std::ptrdiff_t>(row0 * kHeads),
                             beta_h.begin() + static_cast<std::ptrdiff_t>((row0 + kN) * kHeads));
      hist_pairs[2 * o] = hist_ro[o];
      hist_pairs[(2 * o) + 1] = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kCh, kN), qkv_o);
      step_quads[4 * o] = st_ro[o];
      step_quads[(4 * o) + 1] = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kCh, kN), conv_o);
      step_quads[(4 * o) + 2] = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kHeads, kN), g_o);
      step_quads[(4 * o) + 3] = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kHeads, kN), b_o);

      // Reference solo commit for owner o with `keeps[o]` rows.
      const std::int64_t k = keeps[o];
      std::vector<float> qkv_k(qkv_o.begin(), qkv_o.begin() + static_cast<std::ptrdiff_t>(k * kCh));
      std::vector<float> conv_k(conv_o.begin(),
                                conv_o.begin() + static_cast<std::ptrdiff_t>(k * kCh));
      std::vector<float> g_k(g_o.begin(), g_o.begin() + static_cast<std::ptrdiff_t>(k * kHeads));
      std::vector<float> b_k(b_o.begin(), b_o.begin() + static_cast<std::ptrdiff_t>(k * kHeads));
      ggml_tensor* h_in = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3 * kCh), hist_init[o]);
      ggml_tensor* qkv_kt = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kCh, k), qkv_k);
      ref_hist[o] = kg::GdnHistory(c(), qkv_kt, 3, k < 3 ? h_in : nullptr);
      kg::TensorArena::Bind(ref_hist[o], Allocate(ggml_nbytes(ref_hist[o])));
      ASSERT_TRUE(kg::RunGdnHistory(*launch_, ref_hist[o]).has_value());

      ref_st[o] = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kS, kHeads), st_init[o]);
      ggml_tensor* conv_kt = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kCh, k), conv_k);
      ggml_tensor* g_kt = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, k), g_k);
      ggml_tensor* b_kt = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, k), b_k);
      ggml_tensor* ref_step =
          kg::GdnOwnersStep(c(), conv_kt, g_kt, b_kt, std::span(&ref_st[o], 1), kKHeads, true);
      kg::TensorArena::Bind(ref_step, Allocate(ggml_nbytes(ref_step)));
      ASSERT_TRUE(kg::RunGdnOwnersStep(*launch_, ref_step).has_value());
    }
    ggml_tensor* chist = kg::GdnOwnersCommitHist(c(), pos, hist_pairs, kN, 0, 3);
    ggml_tensor* cstep = kg::GdnOwnersCommitStep(c(), pos, step_quads, kKHeads, kN, 0, true);
    kg::TensorArena::Bind(chist, Allocate(ggml_nbytes(chist)));
    kg::TensorArena::Bind(cstep, Allocate(ggml_nbytes(cstep)));
    ASSERT_TRUE(kg::RunGdnOwnersCommitHist(*launch_, chist).has_value());
    ASSERT_TRUE(kg::RunGdnOwnersCommitStep(*launch_, cstep).has_value());
    Finish();
    for (std::size_t o = 0; o < kOwners; ++o) {
      ExpectSame(Download<float>(hist_ro[o]), Download<float>(ref_hist[o]), "GdnOwnersCommitHist");
      ExpectSame(Download<float>(st_ro[o]), Download<float>(ref_st[o]), "GdnOwnersCommitStep");
    }
  }

  // 1c. Four-owner GdnOwnersCommitHist + GdnOwnersCommitStep (owners=4, n=3)
  // with differing per-owner keeps {1, 3, 2, 1} matches solo commits bit-for-bit.
  {
    constexpr std::int64_t kOwners = 4;
    constexpr std::int64_t kN = 3;
    constexpr std::int64_t kTotal = kOwners * kN;
    const std::array<std::int32_t, kOwners> keeps{1, 3, 2, 1};
    std::vector<std::int32_t> pos_h(static_cast<std::size_t>(kTotal), 0);
    for (std::size_t o = 0; o < kOwners; ++o) {
      for (std::int64_t r = 0; r < kN; ++r) {
        pos_h[(o * static_cast<std::size_t>(kN)) + static_cast<std::size_t>(r)] =
            keeps[o] + static_cast<std::int32_t>(r);
      }
    }
    ggml_tensor* pos = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kTotal), pos_h);
    std::array<ggml_tensor*, kOwners> hist_ro{};
    std::array<ggml_tensor*, kOwners> st_ro{};
    std::array<ggml_tensor*, 2 * kOwners> hist_pairs{};
    std::array<ggml_tensor*, 4 * kOwners> step_quads{};
    std::array<ggml_tensor*, kOwners> ref_hist{};
    std::array<ggml_tensor*, kOwners> ref_st{};
    for (std::size_t o = 0; o < kOwners; ++o) {
      const auto h_init = Normal(1280U + o, static_cast<std::size_t>(3 * kCh), 0.3f);
      const auto s_init = Normal(1290U + o, static_cast<std::size_t>(kS * kS * kHeads), 0.3f);
      const auto qkv_o = Normal(1300U + o, static_cast<std::size_t>(kCh * kN), 0.4f);
      const auto conv_o = Normal(1310U + o, static_cast<std::size_t>(kCh * kN), 0.3f);
      const auto g_o = Normal(1320U + o, static_cast<std::size_t>(kHeads * kN), 0.2f, -0.5f);
      const auto b_o = Normal(1330U + o, static_cast<std::size_t>(kHeads * kN), 0.1f, 0.5f);
      hist_ro[o] = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3 * kCh), h_init);
      st_ro[o] = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kS, kHeads), s_init);
      hist_pairs[2 * o] = hist_ro[o];
      hist_pairs[(2 * o) + 1] = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kCh, kN), qkv_o);
      step_quads[4 * o] = st_ro[o];
      step_quads[(4 * o) + 1] = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kCh, kN), conv_o);
      step_quads[(4 * o) + 2] = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kHeads, kN), g_o);
      step_quads[(4 * o) + 3] = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kHeads, kN), b_o);

      const std::int64_t k = keeps[o];
      std::vector<float> qkv_k(qkv_o.begin(), qkv_o.begin() + static_cast<std::ptrdiff_t>(k * kCh));
      std::vector<float> conv_k(conv_o.begin(),
                                conv_o.begin() + static_cast<std::ptrdiff_t>(k * kCh));
      std::vector<float> g_k(g_o.begin(), g_o.begin() + static_cast<std::ptrdiff_t>(k * kHeads));
      std::vector<float> b_k(b_o.begin(), b_o.begin() + static_cast<std::ptrdiff_t>(k * kHeads));
      ggml_tensor* h_in = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3 * kCh), h_init);
      ggml_tensor* qkv_kt = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kCh, k), qkv_k);
      ref_hist[o] = kg::GdnHistory(c(), qkv_kt, 3, k < 3 ? h_in : nullptr);
      kg::TensorArena::Bind(ref_hist[o], Allocate(ggml_nbytes(ref_hist[o])));
      ASSERT_TRUE(kg::RunGdnHistory(*launch_, ref_hist[o]).has_value());

      ref_st[o] = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kS, kHeads), s_init);
      ggml_tensor* conv_kt = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kCh, k), conv_k);
      ggml_tensor* g_kt = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, k), g_k);
      ggml_tensor* b_kt = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, k), b_k);
      ggml_tensor* ref_step =
          kg::GdnOwnersStep(c(), conv_kt, g_kt, b_kt, std::span(&ref_st[o], 1), kKHeads, true);
      kg::TensorArena::Bind(ref_step, Allocate(ggml_nbytes(ref_step)));
      ASSERT_TRUE(kg::RunGdnOwnersStep(*launch_, ref_step).has_value());
    }
    ggml_tensor* chist = kg::GdnOwnersCommitHist(c(), pos, hist_pairs, kN, 0, 3);
    ggml_tensor* cstep = kg::GdnOwnersCommitStep(c(), pos, step_quads, kKHeads, kN, 0, true);
    ASSERT_NE(chist, nullptr);
    ASSERT_NE(cstep, nullptr);
    kg::TensorArena::Bind(chist, Allocate(ggml_nbytes(chist)));
    kg::TensorArena::Bind(cstep, Allocate(ggml_nbytes(cstep)));
    ASSERT_TRUE(kg::RunGdnOwnersCommitHist(*launch_, chist).has_value());
    ASSERT_TRUE(kg::RunGdnOwnersCommitStep(*launch_, cstep).has_value());
    Finish();
    for (std::size_t o = 0; o < kOwners; ++o) {
      ExpectSame(Download<float>(hist_ro[o]), Download<float>(ref_hist[o]),
                 "GdnOwnersCommitHist 4-owner");
      ExpectSame(Download<float>(st_ro[o]), Download<float>(ref_st[o]),
                 "GdnOwnersCommitStep 4-owner");
    }
  }

  // 2. Single-owner GdnStepNormGate (write=true and write=false verify, tokens=4).
  for (const bool write : {true, false}) {
    constexpr std::int64_t kT = 4;
    const auto q_h = Normal(1301U, static_cast<std::size_t>(kS * kKHeads * kT), 0.5f);
    const auto k_h = Normal(1302U, static_cast<std::size_t>(kS * kKHeads * kT), 0.5f);
    const auto v_h = Normal(1303U, static_cast<std::size_t>(kS * kHeads * kT), 0.5f);
    const auto g_h = Normal(1304U, static_cast<std::size_t>(kHeads * kT), 0.2f, -0.5f);
    const auto beta_h = Normal(1305U, static_cast<std::size_t>(kHeads * kT), 0.1f, 0.5f);
    const auto w_h = Normal(1306U, static_cast<std::size_t>(kS), 0.2f, 1.0f);
    const auto z_h = Normal(1307U, static_cast<std::size_t>(kS * kHeads * kT), 0.5f);
    const auto st_h = Normal(1308U, static_cast<std::size_t>(kS * kS * kHeads), 0.3f);

    ggml_tensor* q = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kKHeads, kT), q_h);
    ggml_tensor* k = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kKHeads, kT), k_h);
    ggml_tensor* v = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kHeads, kT), v_h);
    ggml_tensor* g = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, kT), g_h);
    ggml_tensor* beta = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kHeads, kT), beta_h);
    ggml_tensor* w = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kS), w_h);
    ggml_tensor* z = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kS * kHeads, kT), z_h);
    ggml_tensor* st_ref = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kS, kHeads), st_h);
    ggml_tensor* st_fused = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kS, kS, kHeads), st_h);

    ggml_tensor* step_ref = kg::GdnStep(c(), q, k, v, g, beta, st_ref, write, false, true);
    ggml_tensor* ng_ref = kg::GdnNormGate(c(), step_ref, w, z, kEps, GGML_TYPE_F32, 1);
    ggml_tensor* step_fused = kg::GdnStep(c(), q, k, v, g, beta, st_fused, write, false, true);
    ggml_tensor* ng_fused = kg::GdnNormGate(c(), step_fused, w, z, kEps, GGML_TYPE_F32, 1);
    ASSERT_TRUE(kg::GdnStepNormGatePairs(step_fused, ng_fused));

    for (ggml_tensor* t : {step_ref, ng_ref, step_fused, ng_fused}) {
      kg::TensorArena::Bind(t, Allocate(ggml_nbytes(t)));
    }
    ASSERT_TRUE(kg::RunGdnStep(*launch_, step_ref).has_value());
    ASSERT_TRUE(kg::RunGdnNormGate(*launch_, ng_ref).has_value());
    ASSERT_TRUE(kg::RunGdnStepNormGate(*launch_, step_fused, ng_fused).has_value());
    Finish();

    ExpectSame(Download<float>(ng_fused), Download<float>(ng_ref), "GdnStepNormGate output");
    ExpectSame(Download<float>(st_fused), Download<float>(st_ref), "GdnStepNormGate state");
    if (!write) {
      ExpectSame(Download<float>(st_fused), st_h, "GdnStepNormGate verify preserves state");
    }
  }
}

TEST_F(Qwen38FusedTest, GemmBf16HcFoldMatchesUnfusedAcrossDecodeAndPrefill) {
  constexpr std::int64_t kRank = 256;
  constexpr std::int64_t kW = 2048;
  constexpr std::int64_t kStreams = 4;
  constexpr std::int64_t kN = kW * kStreams;
  const auto to_bf16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = Bf16Bits(v[i]);
    return out;
  };
  const auto w_h = to_bf16(Normal(1401U, static_cast<std::size_t>(kRank * kN), 0.1f));
  ggml_tensor* w_up = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kRank, kN), w_h);

  for (const std::int64_t t :
       {std::int64_t{1}, std::int64_t{2}, std::int64_t{3}, std::int64_t{4}, std::int64_t{7},
        std::int64_t{8}, std::int64_t{9}, std::int64_t{63}, std::int64_t{64}, std::int64_t{65},
        std::int64_t{256}, std::int64_t{517}}) {
    SCOPED_TRACE(t);
    const auto lob_h = to_bf16(
        Normal(1410U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kRank * t), 0.5f));
    const auto xn_h = to_bf16(
        Normal(1420U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kN * t), 0.5f));
    ggml_tensor* lob = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kRank, t), lob_h);
    ggml_tensor* xn = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kN, t), xn_h);

    // Unfused reference: GemvBf16/GemmBf16 (BF16 gate) + HcMixBf16 (F32).
    ggml_tensor* gate = t <= kg::kGemvBf16Columns ? kg::GemvBf16(c(), w_up, lob, GGML_TYPE_BF16)
                                                  : kg::GemmBf16(c(), w_up, lob, GGML_TYPE_BF16);
    if (t <= kg::kGemvBf16Columns) kg::SetGemvBf16Wide(gate);
    ggml_tensor* mix_ref = kg::HcMixBf16(c(), xn, gate, kStreams);
    ggml_tensor* fused_f32 = kg::GemmBf16HcFold(c(), w_up, lob, xn, kStreams, false);
    ggml_tensor* fused_bf16 = kg::GemmBf16HcFold(c(), w_up, lob, xn, kStreams, true);
    ASSERT_NE(fused_f32, nullptr);
    ASSERT_NE(fused_bf16, nullptr);

    for (ggml_tensor* node : {gate, mix_ref, fused_f32, fused_bf16}) {
      kg::TensorArena::Bind(node, Allocate(ggml_nbytes(node) + 64));
    }
    ASSERT_TRUE(kg::RunGemmBf16(*launch_, gate).has_value());
    ASSERT_TRUE(kg::RunHcMixBf16(*launch_, mix_ref).has_value());
    ASSERT_TRUE(kg::RunGemmBf16HcFold(*launch_, fused_f32).has_value());
    ASSERT_TRUE(kg::RunGemmBf16HcFold(*launch_, fused_bf16).has_value());
    Finish();

    const auto ref = Download<float>(mix_ref);
    const auto got_f32 = Download<float>(fused_f32);
    const auto got_bf16 = Download<std::uint16_t>(fused_bf16);
    ASSERT_EQ(got_f32.size(), ref.size());
    ASSERT_EQ(got_bf16.size(), ref.size());
    if (t <= kg::kGemvBf16Columns) {
      ExpectSame(got_f32, ref, "GemvBf16HcFold F32 exact match");
    } else {
      float max_abs = 0.0f;
      for (std::size_t i = 0; i < ref.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(got_f32[i] - ref[i]));
      }
      EXPECT_LT(max_abs, 2e-3f) << "Bf16GemmHcFold F32 t=" << t;
    }
    for (std::size_t i = 0; i < got_bf16.size(); ++i) {
      EXPECT_EQ(got_bf16[i], Bf16Bits(got_f32[i])) << "t=" << t << " i=" << i;
    }
  }
}

TEST_F(Qwen38FusedTest, GemvBf16HcLoMatchesUnfused) {
  constexpr std::int64_t kK = 8192;
  constexpr std::int64_t kN = 256;
  constexpr float kInvHc = 0.25f;
  const auto to_bf16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = Bf16Bits(v[i]);
    return out;
  };
  const auto w_h = to_bf16(Normal(1501U, static_cast<std::size_t>(kK * kN), 0.05f));
  ggml_tensor* w_down = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kK, kN), w_h);

  for (const std::int64_t t :
       {std::int64_t{1}, std::int64_t{2}, std::int64_t{4}, std::int64_t{8}}) {
    SCOPED_TRACE(t);
    const auto x_h = to_bf16(
        Normal(1510U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kK * t), 0.5f));
    ggml_tensor* xn = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kK, t), x_h);
    ggml_tensor* mm_ref = kg::GemvBf16(c(), w_down, xn, GGML_TYPE_F32);
    kg::SetGemvBf16Wide(mm_ref);
    ggml_tensor* lo_ref = kg::ScaledSiluBf16(c(), mm_ref, kInvHc);
    ggml_tensor* mm_fused = kg::GemvBf16(c(), w_down, xn, GGML_TYPE_F32);
    kg::SetGemvBf16Wide(mm_fused);
    ggml_tensor* lo_fused = kg::ScaledSiluBf16(c(), mm_fused, kInvHc);
    for (ggml_tensor* node : {mm_ref, lo_ref, mm_fused, lo_fused}) {
      kg::TensorArena::Bind(node, Allocate(ggml_nbytes(node) + 64));
    }
    ASSERT_TRUE(kg::RunGemmBf16(*launch_, mm_ref).has_value());
    ASSERT_TRUE(kg::RunHcLo(*launch_, lo_ref).has_value());
    ASSERT_TRUE(kg::RunGemvBf16HcLo(*launch_, mm_fused, lo_fused).has_value());
    Finish();
    EXPECT_EQ(Download<std::uint16_t>(lo_fused), Download<std::uint16_t>(lo_ref)) << "t=" << t;
  }
}

TEST_F(Qwen38FusedTest, GemmF16HcFoldMatchesUnfused) {
  constexpr std::int64_t kRank = 256;
  constexpr std::int64_t kW = 2048;
  constexpr std::int64_t kStreams = 4;
  constexpr std::int64_t kN = kW * kStreams;
  const auto to_f16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = ggml_fp32_to_fp16(v[i]);
    return out;
  };
  const auto w_h = to_f16(Normal(1601U, static_cast<std::size_t>(kRank * kN), 0.1f));
  ggml_tensor* w_up = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kRank, kN), w_h);

  for (const std::int64_t t :
       {std::int64_t{1}, std::int64_t{2}, std::int64_t{3}, std::int64_t{4}, std::int64_t{7},
        std::int64_t{8}, std::int64_t{9}, std::int64_t{63}, std::int64_t{64}, std::int64_t{65},
        std::int64_t{256}, std::int64_t{517}}) {
    SCOPED_TRACE(t);
    const auto lob_h = to_f16(
        Normal(1610U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kRank * t), 0.5f));
    const auto xn_h = to_f16(
        Normal(1620U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kN * t), 0.5f));
    ggml_tensor* lob = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kRank, t), lob_h);
    ggml_tensor* xn = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kN, t), xn_h);

    ggml_tensor* gate = t <= kg::kGemvBf16Columns ? kg::GemvBf16(c(), w_up, lob, GGML_TYPE_F16)
                                                  : kg::GemmBf16(c(), w_up, lob, GGML_TYPE_F16);
    if (t <= kg::kGemvBf16Columns) kg::SetGemvBf16Wide(gate);
    ggml_tensor* mix_ref = kg::HcMixBf16(c(), xn, gate, kStreams);
    ggml_tensor* fused_f32 = kg::GemmBf16HcFold(c(), w_up, lob, xn, kStreams, false);
    ggml_tensor* fused_f16 = kg::GemmBf16HcFold(c(), w_up, lob, xn, kStreams, true);
    ASSERT_NE(fused_f32, nullptr);
    ASSERT_NE(fused_f16, nullptr);
    ASSERT_EQ(fused_f16->type, GGML_TYPE_F16);

    for (ggml_tensor* node : {gate, mix_ref, fused_f32, fused_f16}) {
      kg::TensorArena::Bind(node, Allocate(ggml_nbytes(node) + 64));
    }
    ASSERT_TRUE(kg::RunGemmBf16(*launch_, gate).has_value());
    ASSERT_TRUE(kg::RunHcMixBf16(*launch_, mix_ref).has_value());
    ASSERT_TRUE(kg::RunGemmBf16HcFold(*launch_, fused_f32).has_value());
    ASSERT_TRUE(kg::RunGemmBf16HcFold(*launch_, fused_f16).has_value());
    Finish();

    const auto ref = Download<float>(mix_ref);
    const auto got_f32 = Download<float>(fused_f32);
    const auto got_f16 = Download<std::uint16_t>(fused_f16);
    ASSERT_EQ(got_f32.size(), ref.size());
    ASSERT_EQ(got_f16.size(), ref.size());
    if (t <= kg::kGemvBf16Columns) {
      ExpectSame(got_f32, ref, "GemvF16HcFold F32 exact match");
    } else {
      float max_abs = 0.0f;
      for (std::size_t i = 0; i < ref.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(got_f32[i] - ref[i]));
      }
      EXPECT_LT(max_abs, 2e-3f) << "F16GemmHcFold F32 t=" << t;
    }
    for (std::size_t i = 0; i < got_f16.size(); ++i) {
      EXPECT_EQ(got_f16[i], ggml_fp32_to_fp16(got_f32[i])) << "t=" << t << " i=" << i;
    }
  }
}

TEST_F(Qwen38FusedTest, GemvF16HcLoMatchesUnfused) {
  constexpr std::int64_t kK = 8192;
  constexpr std::int64_t kN = 256;
  constexpr float kInvHc = 0.25f;
  const auto to_f16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = ggml_fp32_to_fp16(v[i]);
    return out;
  };
  const auto w_h = to_f16(Normal(1701U, static_cast<std::size_t>(kK * kN), 0.05f));
  ggml_tensor* w_down = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kK, kN), w_h);

  for (const std::int64_t t :
       {std::int64_t{1}, std::int64_t{2}, std::int64_t{4}, std::int64_t{8}}) {
    SCOPED_TRACE(t);
    const auto x_h = to_f16(
        Normal(1710U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kK * t), 0.5f));
    ggml_tensor* xn = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kK, t), x_h);
    ggml_tensor* mm_ref = kg::GemvBf16(c(), w_down, xn, GGML_TYPE_F32);
    kg::SetGemvBf16Wide(mm_ref);
    ggml_tensor* lo_ref = kg::ScaledSiluBf16(c(), mm_ref, kInvHc, GGML_TYPE_F16);
    ggml_tensor* mm_fused = kg::GemvBf16(c(), w_down, xn, GGML_TYPE_F32);
    kg::SetGemvBf16Wide(mm_fused);
    ggml_tensor* lo_fused = kg::ScaledSiluBf16(c(), mm_fused, kInvHc, GGML_TYPE_F16);
    for (ggml_tensor* node : {mm_ref, lo_ref, mm_fused, lo_fused}) {
      kg::TensorArena::Bind(node, Allocate(ggml_nbytes(node) + 64));
    }
    ASSERT_TRUE(kg::RunGemmBf16(*launch_, mm_ref).has_value());
    ASSERT_TRUE(kg::RunHcLo(*launch_, lo_ref).has_value());
    ASSERT_TRUE(kg::RunGemvBf16HcLo(*launch_, mm_fused, lo_fused).has_value());
    Finish();
    EXPECT_EQ(Download<std::uint16_t>(lo_fused), Download<std::uint16_t>(lo_ref)) << "t=" << t;
  }
}

TEST_F(Qwen38FusedTest, HcPrepF16MatchesReference) {
  constexpr std::int64_t kW = 2048;
  constexpr std::int64_t kStreams = 4;
  constexpr std::int64_t kWide = kW * kStreams;
  constexpr float kNormEps = 1e-6f;
  const auto to_f16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = ggml_fp32_to_fp16(v[i]);
    return out;
  };
  const auto norm_f = Normal(1801U, static_cast<std::size_t>(kWide), 0.3f, 1.0f);
  const auto inject_f = Normal(1802U, static_cast<std::size_t>(kWide * kStreams), 0.05f);
  const auto inject_h = to_f16(inject_f);
  ggml_tensor* norm = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kWide), norm_f);
  ggml_tensor* inject = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWide, kStreams), inject_h);

  for (const std::int64_t t : {std::int64_t{1}, std::int64_t{4}, std::int64_t{32}}) {
    for (const bool combine : {false, true}) {
      SCOPED_TRACE(t * 10 + (combine ? 1 : 0));
      const auto x_f =
          Normal(1810U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kWide * t), 0.5f);
      const auto out_f =
          Normal(1820U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kW * t), 0.5f);
      const auto lin_f = Normal(1830U + static_cast<std::uint64_t>(t),
                                static_cast<std::size_t>(kStreams * t), 0.5f);
      ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, kStreams, t), x_f);
      ggml_tensor* out =
          combine ? Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, t), out_f) : nullptr;
      ggml_tensor* lin =
          combine ? Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kStreams, t), lin_f) : nullptr;
      ggml_tensor* blob = kg::HcPrep(c(), x, norm, inject, out, lin, kNormEps, /*xn_f16=*/true);
      ASSERT_NE(blob, nullptr);
      kg::TensorArena::Bind(blob, Allocate(ggml_nbytes(blob) + 256));
      ASSERT_TRUE(kg::RunHcPrep(*launch_, blob).has_value());
      Finish();

      const kg::HcPrepLayout layout{
          .width = kW, .hc = kStreams, .t = t, .combine = combine, .inject = true};
      const auto bytes = Download<std::uint8_t>(blob);
      const auto* xn_got = reinterpret_cast<const std::uint16_t*>(bytes.data() + layout.normed());
      const auto* logits_got = reinterpret_cast<const float*>(bytes.data() + layout.logits());

      for (std::int64_t ti = 0; ti < t; ++ti) {
        std::array<double, kStreams> dot{};
        for (std::int64_t s = 0; s < kStreams; ++s) {
          const double gain =
              combine ? (2.0 /
                         (1.0 + std::exp(-static_cast<double>(
                                             lin_f[static_cast<std::size_t>((ti * kStreams) + s)]) *
                                         0.25)))
                      : 0.0;
          double sq = 0.0;
          std::vector<double> vals(static_cast<std::size_t>(kW));
          for (std::int64_t j = 0; j < kW; ++j) {
            double v = static_cast<double>(
                x_f[static_cast<std::size_t>((((ti * kStreams) + s) * kW) + j)]);
            if (combine)
              v += gain * static_cast<double>(out_f[static_cast<std::size_t>((ti * kW) + j)]);
            vals[static_cast<std::size_t>(j)] = v;
            sq += v * v;
          }
          const double inv = 1.0 / std::sqrt((sq / static_cast<double>(kW)) + kNormEps);
          for (std::int64_t j = 0; j < kW; ++j) {
            const std::size_t idx = static_cast<std::size_t>((s * kW) + j);
            const double xn_v = inv * vals[static_cast<std::size_t>(j)] * norm_f[idx];
            const std::uint16_t got_bits = xn_got[(((ti * kStreams) + s) * kW) + j];
            const float got_f = ggml_fp16_to_fp32(got_bits);
            EXPECT_NEAR(got_f, static_cast<float>(xn_v), 2e-3f);
            for (std::int64_t m = 0; m < kStreams; ++m) {
              const float iw = ggml_fp16_to_fp32(
                  inject_h[(static_cast<std::size_t>(m) * static_cast<std::size_t>(kWide)) + idx]);
              dot[static_cast<std::size_t>(m)] += xn_v * static_cast<double>(iw);
            }
          }
        }
        for (std::int64_t m = 0; m < kStreams; ++m) {
          EXPECT_NEAR(logits_got[(ti * kStreams) + m],
                      static_cast<float>(dot[static_cast<std::size_t>(m)]), 2e-2f);
        }
      }
    }
  }
}

TEST(HcCorridorTileRowsTest, BudgetSizing) {
  constexpr std::uint64_t kMiB = 1024U * 1024U;
  // 24 MiB L2, hw=8192, w_down=w_up=4 MiB, T=7904:
  // budget=16 MiB, avail=8 MiB -> fused B_T=512, unfused B_T=256.
  EXPECT_EQ(kg::HcCorridorTileRows(24U * kMiB, 8192, 4U * kMiB, 4U * kMiB, 7904, true), 512);
  EXPECT_EQ(kg::HcCorridorTileRows(24U * kMiB, 8192, 4U * kMiB, 4U * kMiB, 7904, false), 256);
  // 6 MiB L2, hw=2048, w_down=w_up=256 KiB, T=2048:
  // budget=4 MiB, avail=3.5 MiB -> fused B_T=896.
  EXPECT_EQ(kg::HcCorridorTileRows(6U * kMiB, 2048, 256U * 1024U, 256U * 1024U, 2048, true), 896);
  // Weights exceeding budget or zero L2 -> no tiling (returns total_t).
  EXPECT_EQ(kg::HcCorridorTileRows(0U, 8192, 4U * kMiB, 4U * kMiB, 7904, true), 7904);
  EXPECT_EQ(kg::HcCorridorTileRows(6U * kMiB, 8192, 4U * kMiB, 4U * kMiB, 7904, true), 7904);
  EXPECT_EQ(kg::HcCorridorTileRows(24U * kMiB, 8192, 4U * kMiB, 4U * kMiB, 128, true), 128);
}

TEST_F(Qwen38FusedTest, MoeCombineSortedHcPrepFast8MatchesUnfused) {
  constexpr std::int64_t kW = 512;
  constexpr std::int64_t kStreams = 4;
  constexpr std::int64_t kWide = kW * kStreams;
  constexpr std::int64_t kExperts = 16;
  constexpr std::int64_t kUsed = 4;
  constexpr std::int64_t kFfn = 64;
  constexpr float kNormEps = 1e-6f;

  const auto to_bf16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = ggml_fp32_to_bf16(v[i]).bits;
    return out;
  };
  const auto to_f16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = ggml_fp32_to_fp16(v[i]);
    return out;
  };

  const auto norm_f = Normal(2101U, static_cast<std::size_t>(kWide), 0.3f, 1.0f);
  const auto inject_f = Normal(2102U, static_cast<std::size_t>(kWide * kStreams), 0.05f);
  const auto inject_bf16 = to_bf16(inject_f);
  const auto inject_f16 = to_f16(inject_f);
  const auto down_scale_f = Normal(2103U, static_cast<std::size_t>(kExperts), 0.1f, 0.8f);
  ggml_tensor* norm = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kWide), norm_f);
  ggml_tensor* inject_b =
      Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kWide, kStreams), inject_bf16);
  ggml_tensor* inject_h = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWide, kStreams), inject_f16);
  ggml_tensor* down_scale = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), down_scale_f);

  for (const bool use_f16 : {false, true}) {
    for (const std::int64_t t : {std::int64_t{4}, std::int64_t{300}}) {
      SCOPED_TRACE((use_f16 ? 1000 : 0) + t);
      const std::int64_t slots = kUsed * t;
      std::vector<std::int32_t> ids_h(static_cast<std::size_t>(slots));
      for (std::int64_t ti = 0; ti < t; ++ti) {
        for (std::int64_t j = 0; j < kUsed; ++j) {
          ids_h[static_cast<std::size_t>((ti * kUsed) + j)] =
              static_cast<std::int32_t>((ti * 3 + j * 5) % kExperts);
        }
      }
      const auto d_f =
          Normal(2110U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kW * slots), 0.4f);
      const auto d_bf16 = to_bf16(d_f);
      const auto w_f = Normal(2120U + static_cast<std::uint64_t>(t),
                              static_cast<std::size_t>(slots), 0.2f, 0.25f);
      const auto sh_f =
          Normal(2130U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kW * t), 0.3f);
      const auto sg_f =
          Normal(2140U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(t), 0.5f);
      const auto x_f =
          Normal(2150U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kWide * t), 0.5f);
      const auto lin_f = Normal(2160U + static_cast<std::uint64_t>(t),
                                static_cast<std::size_t>(kStreams * t), 0.5f);

      ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, t), ids_h);
      ggml_tensor* route = kg::MoeRoute(c(), ids, kExperts);
      ASSERT_NE(route, nullptr);
      kg::TensorArena::Bind(route, Allocate(ggml_nbytes(route) + 256));
      ASSERT_TRUE(kg::RunMoeRoute(*launch_, route).has_value());

      // Build a valid MoeGluQuantize blob so a.row_scales is populated.
      const auto d1_f = Normal(2170U + static_cast<std::uint64_t>(t),
                               static_cast<std::size_t>(2 * kFfn * slots), 0.3f);
      const auto d1_bf16 = to_bf16(d1_f);
      ggml_tensor* d1 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, 2 * kFfn, slots), d1_bf16);
      ggml_tensor* x_q_in = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, t), sh_f);
      ggml_tensor* a1 = kg::MoeQuantize(c(), x_q_in, route);
      ASSERT_NE(a1, nullptr);
      kg::TensorArena::Bind(a1, Allocate(ggml_nbytes(a1) + 256));
      ASSERT_TRUE(kg::RunMoeQuantize(*launch_, a1).has_value());
      const std::vector<float> ones_e(static_cast<std::size_t>(kExperts), 1.0f);
      ggml_tensor* s1 = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), ones_e);
      ggml_tensor* a2 = kg::MoeGluQuantize(c(), d1, a1, route, s1, s1, nullptr);
      ASSERT_NE(a2, nullptr);
      kg::TensorArena::Bind(a2, Allocate(ggml_nbytes(a2) + 256));
      ASSERT_TRUE(kg::RunMoeGluQuantize(*launch_, a2).has_value());

      ggml_tensor* d2 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kW, slots), d_bf16);
      ggml_tensor* weights = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kUsed, t), w_f);
      ggml_tensor* shared = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, t), sh_f);
      ggml_tensor* sgate = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1, t), sg_f);
      ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, kStreams, t), x_f);
      ggml_tensor* lin = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kStreams, t), lin_f);

      ggml_tensor* comb =
          kg::MoeCombineSorted(c(), d2, a2, route, down_scale, weights, shared, sgate);
      ASSERT_NE(comb, nullptr);
      kg::TensorArena::Bind(comb, Allocate(ggml_nbytes(comb) + 256));

      ggml_tensor* inject = use_f16 ? inject_h : inject_b;
      ggml_tensor* ref_prep = kg::HcPrep(c(), x, norm, inject, comb, lin, kNormEps, use_f16);
      ggml_tensor* fused_prep = kg::HcPrep(c(), x, norm, inject, comb, lin, kNormEps, use_f16);
      ASSERT_NE(ref_prep, nullptr);
      ASSERT_NE(fused_prep, nullptr);
      kg::TensorArena::Bind(ref_prep, Allocate(ggml_nbytes(ref_prep) + 256));
      kg::TensorArena::Bind(fused_prep, Allocate(ggml_nbytes(fused_prep) + 256));

      ASSERT_TRUE(kg::RunMoeCombineSorted(*launch_, comb).has_value());
      ASSERT_TRUE(kg::RunHcPrep(*launch_, ref_prep).has_value());
      ASSERT_TRUE(kg::CheckMoeCombineHcPrep(comb, fused_prep).has_value());
      ASSERT_TRUE(kg::RunMoeCombineHcPrepEx(*launch_, comb, fused_prep, false, false).has_value());
      Finish();

      const kg::HcPrepLayout layout{
          .width = kW, .hc = kStreams, .t = t, .combine = true, .inject = true};
      const auto ref_bytes = Download<std::uint8_t>(ref_prep);
      const auto fused_bytes = Download<std::uint8_t>(fused_prep);
      EXPECT_EQ(std::memcmp(fused_bytes.data() + kg::HcPrepLayout::streams(),
                            ref_bytes.data() + kg::HcPrepLayout::streams(), layout.streams_bytes()),
                0);
      EXPECT_EQ(
          std::memcmp(fused_bytes.data() + layout.normed(), ref_bytes.data() + layout.normed(),
                      static_cast<std::size_t>(kWide * t * 2)),
          0);
      const auto* ref_logits = reinterpret_cast<const float*>(ref_bytes.data() + layout.logits());
      const auto* fused_logits =
          reinterpret_cast<const float*>(fused_bytes.data() + layout.logits());
      for (std::int64_t i = 0; i < kStreams * t; ++i) {
        EXPECT_NEAR(fused_logits[i], ref_logits[i], 1e-4f);
      }
    }
  }
}

TEST_F(Qwen38FusedTest, HcCorridorTiledMatchesUnfusedAcrossWaves) {
  constexpr std::int64_t kW = 512;
  constexpr std::int64_t kStreams = 4;
  constexpr std::int64_t kWide = kW * kStreams;
  constexpr std::int64_t kRank = 64;
  // T = 1100 exceeds B_T = 896 on 6 MiB L2 (2 waves: 896 + 204 tail).
  constexpr std::int64_t kT = 1100;
  constexpr float kNormEps = 1e-6f;
  constexpr float kLoScale = 0.25f;

  const auto to_bf16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = ggml_fp32_to_bf16(v[i]).bits;
    return out;
  };
  const auto to_f16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = ggml_fp32_to_fp16(v[i]);
    return out;
  };

  const auto norm_f = Normal(2201U, static_cast<std::size_t>(kWide), 0.3f, 1.0f);
  const auto inject_f = Normal(2202U, static_cast<std::size_t>(kWide * kStreams), 0.05f);
  const auto w_down_f = Normal(2203U, static_cast<std::size_t>(kWide * kRank), 0.05f);
  const auto w_up_f = Normal(2204U, static_cast<std::size_t>(kRank * kWide), 0.05f);
  const auto x_f = Normal(2205U, static_cast<std::size_t>(kWide * kT), 0.5f);
  const auto out_f = Normal(2206U, static_cast<std::size_t>(kW * kT), 0.5f);
  const auto lin_f = Normal(2207U, static_cast<std::size_t>(kStreams * kT), 0.5f);

  ggml_tensor* norm = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kWide), norm_f);
  ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, kStreams, kT), x_f);
  ggml_tensor* out = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, kT), out_f);
  ggml_tensor* lin = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kStreams, kT), lin_f);

  for (const bool use_f16 : {false, true}) {
    for (const bool fused_fold : {true, false}) {
      SCOPED_TRACE((use_f16 ? 10 : 0) + (fused_fold ? 1 : 0));
      const ggml_type half_type = use_f16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
      const auto inject_h = use_f16 ? to_f16(inject_f) : to_bf16(inject_f);
      const auto w_down_h = use_f16 ? to_f16(w_down_f) : to_bf16(w_down_f);
      const auto w_up_h = use_f16 ? to_f16(w_up_f) : to_bf16(w_up_f);
      ggml_tensor* inject = Leaf(ggml_new_tensor_2d(c(), half_type, kWide, kStreams), inject_h);
      ggml_tensor* w_down = Leaf(ggml_new_tensor_2d(c(), half_type, kWide, kRank), w_down_h);
      ggml_tensor* w_up = Leaf(ggml_new_tensor_2d(c(), half_type, kRank, kWide), w_up_h);

      const kg::HcPrepLayout layout{
          .width = kW, .hc = kStreams, .t = kT, .combine = true, .inject = true};
      const auto make_corridor = [&]() {
        struct Corridor {
          ggml_tensor* prep = nullptr;
          ggml_tensor* mm_down = nullptr;
          ggml_tensor* hc_lo = nullptr;
          ggml_tensor* fold = nullptr;
          ggml_tensor* mm_up = nullptr;
          ggml_tensor* mix = nullptr;
        } r;
        r.prep = kg::HcPrep(c(), x, norm, inject, out, lin, kNormEps, use_f16);
        EXPECT_NE(r.prep, nullptr);
        kg::TensorArena::Bind(r.prep, Allocate(ggml_nbytes(r.prep) + 256));
        ggml_tensor* xn = ggml_view_2d(c(), r.prep, kWide, kT, static_cast<std::size_t>(kWide) * 2U,
                                       layout.normed());
        xn->type = half_type;
        xn->nb[0] = 2U;
        xn->nb[1] = static_cast<std::size_t>(kWide) * 2U;
        xn->nb[2] = xn->nb[1] * static_cast<std::size_t>(kT);
        xn->nb[3] = xn->nb[2];
        xn->data = static_cast<std::uint8_t*>(r.prep->data) + layout.normed();
        r.mm_down = kg::GemmBf16(c(), w_down, xn);
        kg::TensorArena::Bind(r.mm_down, Allocate(ggml_nbytes(r.mm_down) + 256));
        r.hc_lo = kg::ScaledSiluBf16(c(), r.mm_down, kLoScale, half_type);
        kg::TensorArena::Bind(r.hc_lo, Allocate(ggml_nbytes(r.hc_lo) + 256));
        if (fused_fold) {
          r.fold = kg::GemmBf16HcFold(c(), w_up, r.hc_lo, xn, kStreams, false);
          kg::TensorArena::Bind(r.fold, Allocate(ggml_nbytes(r.fold) + 256));
        } else {
          r.mm_up = kg::GemmBf16(c(), w_up, r.hc_lo, half_type);
          kg::TensorArena::Bind(r.mm_up, Allocate(ggml_nbytes(r.mm_up) + 256));
          r.mix = kg::HcMixBf16(c(), xn, r.mm_up, kStreams);
          kg::TensorArena::Bind(r.mix, Allocate(ggml_nbytes(r.mix) + 256));
        }
        return r;
      };

      const auto ref = make_corridor();
      const auto tiled = make_corridor();

      ASSERT_TRUE(kg::RunHcPrep(*launch_, ref.prep).has_value());
      ASSERT_TRUE(kg::RunGemmBf16(*launch_, ref.mm_down).has_value());
      ASSERT_TRUE(kg::RunHcLo(*launch_, ref.hc_lo).has_value());
      if (fused_fold) {
        ASSERT_TRUE(kg::RunGemmBf16HcFold(*launch_, ref.fold).has_value());
        std::array<ggml_tensor*, 4> tnodes{tiled.prep, tiled.mm_down, tiled.hc_lo, tiled.fold};
        ASSERT_TRUE(kg::RunHcCorridorTiledEx(*launch_, tnodes, false, false).has_value());
      } else {
        ASSERT_TRUE(kg::RunGemmBf16(*launch_, ref.mm_up).has_value());
        ASSERT_TRUE(kg::RunHcMixBf16(*launch_, ref.mix).has_value());
        std::array<ggml_tensor*, 5> tnodes{tiled.prep, tiled.mm_down, tiled.hc_lo, tiled.mm_up,
                                           tiled.mix};
        ASSERT_TRUE(kg::RunHcCorridorTiledEx(*launch_, tnodes, false, false).has_value());
      }
      Finish();

      const auto ref_bytes = Download<std::uint8_t>(ref.prep);
      const auto tiled_bytes = Download<std::uint8_t>(tiled.prep);
      EXPECT_EQ(std::memcmp(tiled_bytes.data() + kg::HcPrepLayout::streams(),
                            ref_bytes.data() + kg::HcPrepLayout::streams(), layout.streams_bytes()),
                0);
      EXPECT_EQ(
          std::memcmp(tiled_bytes.data() + layout.logits(), ref_bytes.data() + layout.logits(),
                      static_cast<std::size_t>(kStreams * kT) * sizeof(float)),
          0);
      const auto ref_y = Download<float>(fused_fold ? ref.fold : ref.mix);
      const auto tiled_y = Download<float>(fused_fold ? tiled.fold : tiled.mix);
      ASSERT_EQ(tiled_y.size(), ref_y.size());
      for (std::size_t i = 0; i < ref_y.size(); ++i) {
        EXPECT_NEAR(tiled_y[i], ref_y[i], 2e-3f) << "mismatch at " << i;
      }
    }
  }
}

TEST_F(Qwen38FusedTest, HcCorridorTiledWithMoeCombineSortedMatchesUnfusedAcrossWaves) {
  constexpr std::int64_t kW = 512;
  constexpr std::int64_t kStreams = 4;
  constexpr std::int64_t kWide = kW * kStreams;
  constexpr std::int64_t kRank = 64;
  constexpr std::int64_t kExperts = 16;
  constexpr std::int64_t kUsed = 4;
  constexpr std::int64_t kFfn = 64;
  // T = 1100 exceeds B_T = 896 on 6 MiB L2 -> exercises t0 > 0 with combine != nullptr.
  constexpr std::int64_t kT = 1100;
  constexpr std::int64_t kSlots = kUsed * kT;
  constexpr float kNormEps = 1e-6f;
  constexpr float kLoScale = 0.25f;

  const auto to_bf16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = ggml_fp32_to_bf16(v[i]).bits;
    return out;
  };
  const auto to_f16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = ggml_fp32_to_fp16(v[i]);
    return out;
  };

  std::vector<std::int32_t> ids_h(static_cast<std::size_t>(kSlots));
  for (std::int64_t ti = 0; ti < kT; ++ti) {
    for (std::int64_t j = 0; j < kUsed; ++j) {
      ids_h[static_cast<std::size_t>((ti * kUsed) + j)] =
          static_cast<std::int32_t>((ti * 3 + j * 5) % kExperts);
    }
  }
  const auto d1_bf16 = to_bf16(Normal(2301U, static_cast<std::size_t>(2 * kFfn * kSlots), 0.3f));
  const auto d2_bf16 = to_bf16(Normal(2302U, static_cast<std::size_t>(kW * kSlots), 0.4f));
  const auto down_scale_f = Normal(2303U, static_cast<std::size_t>(kExperts), 0.1f, 0.8f);
  const auto w_f = Normal(2304U, static_cast<std::size_t>(kSlots), 0.2f, 0.25f);
  const auto sh_f = Normal(2305U, static_cast<std::size_t>(kW * kT), 0.3f);
  const auto sg_f = Normal(2306U, static_cast<std::size_t>(kT), 0.5f);
  const auto norm_f = Normal(2307U, static_cast<std::size_t>(kWide), 0.3f, 1.0f);
  const auto inject_f = Normal(2308U, static_cast<std::size_t>(kWide * kStreams), 0.05f);
  const auto w_down_f = Normal(2309U, static_cast<std::size_t>(kWide * kRank), 0.05f);
  const auto w_up_f = Normal(2310U, static_cast<std::size_t>(kRank * kWide), 0.05f);
  const auto x_f = Normal(2311U, static_cast<std::size_t>(kWide * kT), 0.5f);
  const auto lin_f = Normal(2312U, static_cast<std::size_t>(kStreams * kT), 0.5f);

  ggml_tensor* ids = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I32, kUsed, kT), ids_h);
  ggml_tensor* route = kg::MoeRoute(c(), ids, kExperts);
  ASSERT_NE(route, nullptr);
  kg::TensorArena::Bind(route, Allocate(ggml_nbytes(route) + 256));
  ASSERT_TRUE(kg::RunMoeRoute(*launch_, route).has_value());

  ggml_tensor* d1 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, 2 * kFfn, kSlots), d1_bf16);
  ggml_tensor* x_q_in = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, kT), sh_f);
  ggml_tensor* a1 = kg::MoeQuantize(c(), x_q_in, route);
  ASSERT_NE(a1, nullptr);
  kg::TensorArena::Bind(a1, Allocate(ggml_nbytes(a1) + 256));
  ASSERT_TRUE(kg::RunMoeQuantize(*launch_, a1).has_value());
  const std::vector<float> ones_e(static_cast<std::size_t>(kExperts), 1.0f);
  ggml_tensor* s1 = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), ones_e);
  ggml_tensor* a2 = kg::MoeGluQuantize(c(), d1, a1, route, s1, s1, nullptr);
  ASSERT_NE(a2, nullptr);
  kg::TensorArena::Bind(a2, Allocate(ggml_nbytes(a2) + 256));
  ASSERT_TRUE(kg::RunMoeGluQuantize(*launch_, a2).has_value());

  ggml_tensor* d2 = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kW, kSlots), d2_bf16);
  ggml_tensor* down_scale = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kExperts), down_scale_f);
  ggml_tensor* weights = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 1, kUsed, kT), w_f);
  ggml_tensor* shared = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, kT), sh_f);
  ggml_tensor* sgate = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 1, kT), sg_f);
  ggml_tensor* comb = kg::MoeCombineSorted(c(), d2, a2, route, down_scale, weights, shared, sgate);
  ASSERT_NE(comb, nullptr);
  kg::TensorArena::Bind(comb, Allocate(ggml_nbytes(comb) + 256));
  ASSERT_TRUE(kg::RunMoeCombineSorted(*launch_, comb).has_value());

  ggml_tensor* norm = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kWide), norm_f);
  ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, kStreams, kT), x_f);
  ggml_tensor* lin = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kStreams, kT), lin_f);

  for (const bool use_f16 : {false, true}) {
    SCOPED_TRACE(use_f16 ? "f16" : "bf16");
    const ggml_type half_type = use_f16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
    const auto inject_h = use_f16 ? to_f16(inject_f) : to_bf16(inject_f);
    const auto w_down_h = use_f16 ? to_f16(w_down_f) : to_bf16(w_down_f);
    const auto w_up_h = use_f16 ? to_f16(w_up_f) : to_bf16(w_up_f);
    ggml_tensor* inject = Leaf(ggml_new_tensor_2d(c(), half_type, kWide, kStreams), inject_h);
    ggml_tensor* w_down = Leaf(ggml_new_tensor_2d(c(), half_type, kWide, kRank), w_down_h);
    ggml_tensor* w_up = Leaf(ggml_new_tensor_2d(c(), half_type, kRank, kWide), w_up_h);

    const kg::HcPrepLayout layout{
        .width = kW, .hc = kStreams, .t = kT, .combine = true, .inject = true};
    const auto make_corridor = [&]() {
      struct Corridor {
        ggml_tensor* prep = nullptr;
        ggml_tensor* mm_down = nullptr;
        ggml_tensor* hc_lo = nullptr;
        ggml_tensor* fold = nullptr;
      } r;
      r.prep = kg::HcPrep(c(), x, norm, inject, comb, lin, kNormEps, use_f16);
      EXPECT_NE(r.prep, nullptr);
      kg::TensorArena::Bind(r.prep, Allocate(ggml_nbytes(r.prep) + 256));
      ggml_tensor* xn = ggml_view_2d(c(), r.prep, kWide, kT, static_cast<std::size_t>(kWide) * 2U,
                                     layout.normed());
      xn->type = half_type;
      xn->nb[0] = 2U;
      xn->nb[1] = static_cast<std::size_t>(kWide) * 2U;
      xn->nb[2] = xn->nb[1] * static_cast<std::size_t>(kT);
      xn->nb[3] = xn->nb[2];
      xn->data = static_cast<std::uint8_t*>(r.prep->data) + layout.normed();
      r.mm_down = kg::GemmBf16(c(), w_down, xn);
      kg::TensorArena::Bind(r.mm_down, Allocate(ggml_nbytes(r.mm_down) + 256));
      r.hc_lo = kg::ScaledSiluBf16(c(), r.mm_down, kLoScale, half_type);
      kg::TensorArena::Bind(r.hc_lo, Allocate(ggml_nbytes(r.hc_lo) + 256));
      r.fold = kg::GemmBf16HcFold(c(), w_up, r.hc_lo, xn, kStreams, false);
      kg::TensorArena::Bind(r.fold, Allocate(ggml_nbytes(r.fold) + 256));
      return r;
    };

    const auto ref = make_corridor();
    const auto tiled = make_corridor();

    ASSERT_TRUE(kg::RunHcPrep(*launch_, ref.prep).has_value());
    ASSERT_TRUE(kg::RunGemmBf16(*launch_, ref.mm_down).has_value());
    ASSERT_TRUE(kg::RunHcLo(*launch_, ref.hc_lo).has_value());
    ASSERT_TRUE(kg::RunGemmBf16HcFold(*launch_, ref.fold).has_value());

    std::array<ggml_tensor*, 5> tnodes{comb, tiled.prep, tiled.mm_down, tiled.hc_lo, tiled.fold};
    ASSERT_TRUE(kg::RunHcCorridorTiledEx(*launch_, tnodes, false, false).has_value());
    Finish();

    const auto ref_bytes = Download<std::uint8_t>(ref.prep);
    const auto tiled_bytes = Download<std::uint8_t>(tiled.prep);
    EXPECT_EQ(std::memcmp(tiled_bytes.data() + kg::HcPrepLayout::streams(),
                          ref_bytes.data() + kg::HcPrepLayout::streams(), layout.streams_bytes()),
              0);
    const auto* ref_logits = reinterpret_cast<const float*>(ref_bytes.data() + layout.logits());
    const auto* tiled_logits = reinterpret_cast<const float*>(tiled_bytes.data() + layout.logits());
    for (std::int64_t i = 0; i < kStreams * kT; ++i) {
      EXPECT_NEAR(tiled_logits[i], ref_logits[i], 1e-4f);
    }
    const auto ref_y = Download<float>(ref.fold);
    const auto tiled_y = Download<float>(tiled.fold);
    ASSERT_EQ(tiled_y.size(), ref_y.size());
    for (std::size_t i = 0; i < ref_y.size(); ++i) {
      EXPECT_NEAR(tiled_y[i], ref_y[i], 2e-3f) << "mismatch at " << i;
    }
  }
}

// Verify GemvBf16Split (4-deep prefetch path for n < sms * 8 && k >= 2048),
// GemvBf16HcFoldKernel (128-thread SMEM-coalesced epilogue), and odd shapes
// (non-power-of-two width, odd n, M=1..8) for both BF16 and F16, including
// D-092 row invariance (column 0 of t>1 bit-identical to t=1).
TEST_F(Qwen38FusedTest, HcDecodeRooflineSplitPrefetchAndFoldOddShapes) {
  const auto to_bf16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = Bf16Bits(v[i]);
    return out;
  };
  const auto to_f16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = ggml_fp32_to_fp16(v[i]);
    return out;
  };

  // 1. GemvBf16Split (kPrefetch4=true): odd n=253, k=2048 and n=256, k=8192, BF16 & F16.
  for (const bool use_f16 : {false, true}) {
    for (const auto& [k, n] : {std::pair{std::int64_t{2048}, std::int64_t{253}},
                               std::pair{std::int64_t{8192}, std::int64_t{256}}}) {
      SCOPED_TRACE((use_f16 ? "f16_" : "bf16_") + std::to_string(k) + "x" + std::to_string(n));
      const ggml_type half_type = use_f16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
      const auto w_f =
          Normal(2401U + static_cast<std::uint64_t>(n), static_cast<std::size_t>(k * n), 0.04f);
      const auto w_h = use_f16 ? to_f16(w_f) : to_bf16(w_f);
      ggml_tensor* w = Leaf(ggml_new_tensor_2d(c(), half_type, k, n), w_h);

      std::vector<float> col0_t1;
      for (const std::int64_t t :
           {std::int64_t{1}, std::int64_t{2}, std::int64_t{3}, std::int64_t{5}, std::int64_t{8}}) {
        auto x_f = Normal(2410U, static_cast<std::size_t>(k * t), 0.5f);
        const auto x_h = use_f16 ? to_f16(x_f) : to_bf16(x_f);
        ggml_tensor* x = Leaf(ggml_new_tensor_2d(c(), half_type, k, t), x_h);
        ggml_tensor* mm = kg::GemvBf16(c(), w, x, GGML_TYPE_F32);
        kg::SetGemvBf16Wide(mm);
        kg::TensorArena::Bind(mm, Allocate(ggml_nbytes(mm) + 64));
        ASSERT_TRUE(kg::RunGemmBf16(*launch_, mm).has_value());
        Finish();
        const auto got = Download<float>(mm);
        ASSERT_EQ(got.size(), static_cast<std::size_t>(n * t));
        if (t == 1) {
          col0_t1 = got;
          std::vector<double> want(static_cast<std::size_t>(n), 0.0);
          for (std::int64_t r = 0; r < n; ++r) {
            double acc = 0.0;
            for (std::int64_t i = 0; i < k; ++i) {
              const double wv =
                  use_f16
                      ? static_cast<double>(
                            ggml_fp16_to_fp32(w_h[static_cast<std::size_t>((r * k) + i)]))
                      : static_cast<double>(FromBf16(w_h[static_cast<std::size_t>((r * k) + i)]));
              const double xv =
                  use_f16 ? static_cast<double>(ggml_fp16_to_fp32(x_h[static_cast<std::size_t>(i)]))
                          : static_cast<double>(FromBf16(x_h[static_cast<std::size_t>(i)]));
              acc += wv * xv;
            }
            want[static_cast<std::size_t>(r)] = acc;
          }
          ExpectNear(got, want, "GemvBf16Split kPrefetch4 vs FP64");
        } else {
          // D-092 row invariance: column 0 of t>1 must be bit-identical to t=1.
          const std::vector<float> col0(got.begin(), got.begin() + n);
          ExpectSame(col0, col0_t1, "GemvBf16Split kPrefetch4 row invariance");
        }
      }
    }
  }

  // 2. GemvBf16HcFoldKernel 128T with non-power-of-two width=288 (9*32 -> 72 CTAs,
  // non-multiple of 48 SMs), BF16 & F16, t=1,3,7,8.
  constexpr std::int64_t kOddW = 288;
  constexpr std::int64_t kStreams = 4;
  constexpr std::int64_t kOddN = kOddW * kStreams;
  constexpr std::int64_t kRank = 256;
  for (const bool use_f16 : {false, true}) {
    const ggml_type half_type = use_f16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
    const auto w_f = Normal(2501U, static_cast<std::size_t>(kRank * kOddN), 0.1f);
    const auto w_h = use_f16 ? to_f16(w_f) : to_bf16(w_f);
    ggml_tensor* w_up = Leaf(ggml_new_tensor_2d(c(), half_type, kRank, kOddN), w_h);
    for (const std::int64_t t :
         {std::int64_t{1}, std::int64_t{3}, std::int64_t{7}, std::int64_t{8}}) {
      SCOPED_TRACE((use_f16 ? "fold_f16_t" : "fold_bf16_t") + std::to_string(t));
      const auto lob_f =
          Normal(2510U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kRank * t), 0.5f);
      const auto xn_f =
          Normal(2520U + static_cast<std::uint64_t>(t), static_cast<std::size_t>(kOddN * t), 0.5f);
      ggml_tensor* lob = Leaf(ggml_new_tensor_2d(c(), half_type, kRank, t),
                              use_f16 ? to_f16(lob_f) : to_bf16(lob_f));
      ggml_tensor* xn = Leaf(ggml_new_tensor_2d(c(), half_type, kOddN, t),
                             use_f16 ? to_f16(xn_f) : to_bf16(xn_f));
      ggml_tensor* gate = kg::GemvBf16(c(), w_up, lob, half_type);
      ASSERT_NE(gate, nullptr);
      kg::SetGemvBf16Wide(gate);
      ggml_tensor* mix_ref = kg::HcMixBf16(c(), xn, gate, kStreams);
      ggml_tensor* fused_f32 = kg::GemmBf16HcFold(c(), w_up, lob, xn, kStreams, false);
      ggml_tensor* fused_half = kg::GemmBf16HcFold(c(), w_up, lob, xn, kStreams, true);
      ASSERT_NE(mix_ref, nullptr);
      ASSERT_NE(fused_f32, nullptr);
      ASSERT_NE(fused_half, nullptr);
      for (ggml_tensor* node : {gate, mix_ref, fused_f32, fused_half}) {
        kg::TensorArena::Bind(node, Allocate(ggml_nbytes(node) + 64));
      }
      ASSERT_TRUE(kg::RunGemmBf16(*launch_, gate).has_value());
      ASSERT_TRUE(kg::RunHcMixBf16(*launch_, mix_ref).has_value());
      ASSERT_TRUE(kg::RunGemmBf16HcFold(*launch_, fused_f32).has_value());
      ASSERT_TRUE(kg::RunGemmBf16HcFold(*launch_, fused_half).has_value());
      Finish();
      const auto got_f32 = Download<float>(fused_f32);
      const auto ref_f32 = Download<float>(mix_ref);
      const auto got_half = Download<std::uint16_t>(fused_half);
      ExpectSame(got_f32, ref_f32, "GemvBf16HcFold 128T non-pow2 width F32 exact match");
      ASSERT_EQ(got_half.size(), got_f32.size());
      for (std::size_t i = 0; i < got_half.size(); ++i) {
        const std::uint16_t want_half =
            use_f16 ? ggml_fp32_to_fp16(got_f32[i]) : Bf16Bits(got_f32[i]);
        EXPECT_EQ(got_half[i], want_half) << "t=" << t << " i=" << i;
      }
    }
  }
}

TEST_F(Qwen38FusedTest, HcCorridorTiledQuantizedAndAffineMatchUnfused) {
  constexpr std::int64_t kW = 512;
  constexpr std::int64_t kStreams = 4;
  constexpr std::int64_t kWide = kW * kStreams;
  constexpr std::int64_t kRank = 64;
  constexpr std::int64_t kT = 256;
  constexpr float kNormEps = 1e-6f;
  constexpr float kLoScale = 0.25f;

  const auto to_bf16 = [](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = ggml_fp32_to_bf16(v[i]).bits;
    return out;
  };
  const auto from_bf16 = [](std::uint16_t bits) {
    ggml_bf16_t b{};
    b.bits = bits;
    return ggml_bf16_to_fp32(b);
  };

  const auto norm_f = Normal(3301U, static_cast<std::size_t>(kWide), 0.3f, 1.0f);
  const auto inject_f = Normal(3302U, static_cast<std::size_t>(kWide * kStreams), 0.05f);
  const auto w_down_f = Normal(3303U, static_cast<std::size_t>(kWide * kRank), 0.05f);
  const auto w_up_f = Normal(3304U, static_cast<std::size_t>(kRank * kWide), 0.05f);
  const auto x_f = Normal(3305U, static_cast<std::size_t>(kWide * kT), 0.5f);
  const auto out_f = Normal(3306U, static_cast<std::size_t>(kW * kT), 0.5f);
  const auto lin_f = Normal(3307U, static_cast<std::size_t>(kStreams * kT), 0.5f);

  ggml_tensor* norm = Leaf(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kWide), norm_f);
  ggml_tensor* x = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, kStreams, kT), x_f);
  ggml_tensor* out = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, kT), out_f);
  ggml_tensor* lin = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kStreams, kT), lin_f);
  ggml_tensor* inject =
      Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kWide, kStreams), to_bf16(inject_f));

  const kg::HcPrepLayout layout{
      .width = kW, .hc = kStreams, .t = kT, .combine = true, .inject = true};
  const auto make_xn_view = [&](ggml_tensor* prep) {
    ggml_tensor* xn =
        ggml_view_2d(c(), prep, kWide, kT, static_cast<std::size_t>(kWide) * 2U, layout.normed());
    xn->type = GGML_TYPE_BF16;
    xn->nb[0] = 2U;
    xn->nb[1] = static_cast<std::size_t>(kWide) * 2U;
    xn->nb[2] = xn->nb[1] * static_cast<std::size_t>(kT);
    xn->nb[3] = xn->nb[2];
    xn->data = static_cast<std::uint8_t*>(prep->data) + layout.normed();
    return xn;
  };

  // Part 1: GGUF Q8_0 weights (both fused_fold=true and tail=4 inline-folded).
  const auto quantize_q8_0 = [&](const std::vector<float>& src, std::int64_t k, std::int64_t n) {
    std::vector<std::uint8_t> bytes(ggml_row_size(GGML_TYPE_Q8_0, k) * static_cast<std::size_t>(n));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), bytes.data(), 0, n, k, nullptr);
    std::vector<float> deq(static_cast<std::size_t>(k * n));
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(bytes.data(), deq.data(), k * n);
    return std::pair{bytes, to_bf16(deq)};
  };
  const auto [q_down_bytes, q_down_bf16] = quantize_q8_0(w_down_f, kWide, kRank);
  const auto [q_up_bytes, q_up_bf16] = quantize_q8_0(w_up_f, kRank, kWide);
  ggml_tensor* w_down_q = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_Q8_0, kWide, kRank), q_down_bytes);
  ggml_tensor* w_up_q = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_Q8_0, kRank, kWide), q_up_bytes);
  ggml_tensor* w_down_ref =
      Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kWide, kRank), q_down_bf16);
  ggml_tensor* w_up_ref = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kRank, kWide), q_up_bf16);

  for (const bool fused_fold : {true, false}) {
    ggml_tensor* ref_prep = kg::HcPrep(c(), x, norm, inject, out, lin, kNormEps, false);
    kg::TensorArena::Bind(ref_prep, Allocate(ggml_nbytes(ref_prep) + 256));
    ggml_tensor* ref_xn = make_xn_view(ref_prep);
    ggml_tensor* ref_down = kg::GemmBf16(c(), w_down_ref, ref_xn);
    kg::TensorArena::Bind(ref_down, Allocate(ggml_nbytes(ref_down) + 256));
    ggml_tensor* ref_lo = kg::ScaledSiluBf16(c(), ref_down, kLoScale, GGML_TYPE_BF16);
    kg::TensorArena::Bind(ref_lo, Allocate(ggml_nbytes(ref_lo) + 256));
    ggml_tensor* ref_fold = kg::GemmBf16HcFold(c(), w_up_ref, ref_lo, ref_xn, kStreams, false);
    kg::TensorArena::Bind(ref_fold, Allocate(ggml_nbytes(ref_fold) + 256));

    ASSERT_TRUE(kg::RunHcPrep(*launch_, ref_prep).has_value());
    ASSERT_TRUE(kg::RunGemmBf16(*launch_, ref_down).has_value());
    ASSERT_TRUE(kg::RunHcLo(*launch_, ref_lo).has_value());
    ASSERT_TRUE(kg::RunGemmBf16HcFold(*launch_, ref_fold).has_value());

    ggml_tensor* t_prep = kg::HcPrep(c(), x, norm, inject, out, lin, kNormEps, false);
    kg::TensorArena::Bind(t_prep, Allocate(ggml_nbytes(t_prep) + 256));
    ggml_tensor* t_xn = make_xn_view(t_prep);
    ggml_tensor* t_down = kg::GemmBf16Quant(c(), w_down_q, t_xn);
    kg::TensorArena::Bind(t_down, Allocate(ggml_nbytes(t_down) + 256));
    ggml_tensor* t_lo = kg::ScaledSiluBf16(c(), t_down, kLoScale, GGML_TYPE_BF16);
    kg::TensorArena::Bind(t_lo, Allocate(ggml_nbytes(t_lo) + 256));
    ggml_tensor* t_out = nullptr;
    if (fused_fold) {
      ggml_tensor* t_fold = kg::GemmBf16HcFold(c(), w_up_q, t_lo, t_xn, kStreams, false);
      kg::TensorArena::Bind(t_fold, Allocate(ggml_nbytes(t_fold) + 256));
      std::array<ggml_tensor*, 4> tnodes{t_prep, t_down, t_lo, t_fold};
      ASSERT_TRUE(kg::RunHcCorridorTiledEx(*launch_, tnodes, false, false).has_value());
      t_out = t_fold;
    } else {
      ggml_tensor* t_up = kg::GemmBf16Quant(c(), w_up_q, t_lo, GGML_TYPE_BF16);
      kg::TensorArena::Bind(t_up, Allocate(ggml_nbytes(t_up) + 256));
      ggml_tensor* t_mix = kg::HcMixBf16(c(), t_xn, t_up, kStreams);
      kg::TensorArena::Bind(t_mix, Allocate(ggml_nbytes(t_mix) + 256));
      std::array<ggml_tensor*, 5> tnodes{t_prep, t_down, t_lo, t_up, t_mix};
      ASSERT_TRUE(kg::RunHcCorridorTiledEx(*launch_, tnodes, false, false).has_value());
      t_out = t_mix;
    }
    Finish();
    const auto ref_y = Download<float>(ref_fold);
    const auto tiled_y = Download<float>(t_out);
    ASSERT_EQ(tiled_y.size(), ref_y.size());
    for (std::size_t i = 0; i < ref_y.size(); ++i) {
      EXPECT_NEAR(tiled_y[i], ref_y[i], 3e-3f) << "Q8_0 fused_fold=" << fused_fold << " i=" << i;
    }
  }

  // Part 2: 8-bit and 4-bit Affine (bias mode, group=64, BF16 scales/biases) via
  // HcAffineWeightMeta + RunHcCorridorTiledEx (inline-folded into Bf16GemmHcFoldKernel).
  for (const std::uint8_t bits : {std::uint8_t{8}, std::uint8_t{4}}) {
    constexpr std::uint32_t kGroup = 64;
    const auto make_affine = [&](const std::vector<float>& src, std::uint32_t k, std::uint32_t n) {
      const std::uint32_t groups = k / kGroup;
      const std::uint32_t row_bytes = (k * bits) / 8U;
      const std::uint32_t scale_row_bytes = groups * 2U;
      std::vector<std::uint8_t> codes(static_cast<std::size_t>(n) * row_bytes, 0);
      std::vector<std::uint16_t> scales(static_cast<std::size_t>(n) * groups, 0);
      std::vector<std::uint16_t> biases(static_cast<std::size_t>(n) * groups, 0);
      std::vector<std::uint16_t> deq_bf16(static_cast<std::size_t>(n) * k, 0);
      const float qmax = static_cast<float>((1U << bits) - 1U);
      for (std::uint32_t r = 0; r < n; ++r) {
        for (std::uint32_t g = 0; g < groups; ++g) {
          float lo = src[(r * k) + (g * kGroup)];
          float hi = lo;
          for (std::uint32_t j = 1; j < kGroup; ++j) {
            const float v = src[(r * k) + (g * kGroup) + j];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
          }
          const float sf = (hi > lo) ? ((hi - lo) / qmax) : 1.0f;
          const std::uint16_t sb = ggml_fp32_to_bf16(sf).bits;
          const std::uint16_t bb = ggml_fp32_to_bf16(lo).bits;
          scales[(r * groups) + g] = sb;
          biases[(r * groups) + g] = bb;
          const float s_eff = from_bf16(sb);
          const float b_eff = from_bf16(bb);
          for (std::uint32_t j = 0; j < kGroup; ++j) {
            const float v = src[(r * k) + (g * kGroup) + j];
            const std::uint32_t q =
                static_cast<std::uint32_t>(std::clamp(std::round((v - b_eff) / s_eff), 0.0f, qmax));
            const std::uint32_t col = (g * kGroup) + j;
            if (bits == 8U) {
              codes[(r * row_bytes) + col] = static_cast<std::uint8_t>(q);
            } else {
              auto& byte = codes[(r * row_bytes) + (col >> 1U)];
              byte |= static_cast<std::uint8_t>((col & 1U) != 0U ? (q << 4U) : q);
            }
            deq_bf16[(r * k) + col] =
                ggml_fp32_to_bf16(std::fmaf(s_eff, static_cast<float>(q), b_eff)).bits;
          }
        }
      }
      struct AffinePack {
        ggml_tensor* codes_t;
        ggml_tensor* scales_t;
        ggml_tensor* biases_t;
        ggml_tensor* ref_bf16_t;
        std::uint32_t row_bytes;
        std::uint32_t scale_row_bytes;
      };
      return AffinePack{
          .codes_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, row_bytes, n), codes),
          .scales_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, scale_row_bytes, n), scales),
          .biases_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_I8, scale_row_bytes, n), biases),
          .ref_bf16_t = Leaf(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, k, n), deq_bf16),
          .row_bytes = row_bytes,
          .scale_row_bytes = scale_row_bytes,
      };
    };

    const auto a_down =
        make_affine(w_down_f, static_cast<std::uint32_t>(kWide), static_cast<std::uint32_t>(kRank));
    const auto a_up =
        make_affine(w_up_f, static_cast<std::uint32_t>(kRank), static_cast<std::uint32_t>(kWide));

    ggml_tensor* ref_prep = kg::HcPrep(c(), x, norm, inject, out, lin, kNormEps, false);
    kg::TensorArena::Bind(ref_prep, Allocate(ggml_nbytes(ref_prep) + 256));
    ggml_tensor* ref_xn = make_xn_view(ref_prep);
    ggml_tensor* ref_down = kg::GemmBf16(c(), a_down.ref_bf16_t, ref_xn);
    kg::TensorArena::Bind(ref_down, Allocate(ggml_nbytes(ref_down) + 256));
    ggml_tensor* ref_lo = kg::ScaledSiluBf16(c(), ref_down, kLoScale, GGML_TYPE_BF16);
    kg::TensorArena::Bind(ref_lo, Allocate(ggml_nbytes(ref_lo) + 256));
    ggml_tensor* ref_fold =
        kg::GemmBf16HcFold(c(), a_up.ref_bf16_t, ref_lo, ref_xn, kStreams, false);
    kg::TensorArena::Bind(ref_fold, Allocate(ggml_nbytes(ref_fold) + 256));

    ASSERT_TRUE(kg::RunHcPrep(*launch_, ref_prep).has_value());
    ASSERT_TRUE(kg::RunGemmBf16(*launch_, ref_down).has_value());
    ASSERT_TRUE(kg::RunHcLo(*launch_, ref_lo).has_value());
    ASSERT_TRUE(kg::RunGemmBf16HcFold(*launch_, ref_fold).has_value());

    ggml_tensor* t_prep = kg::HcPrep(c(), x, norm, inject, out, lin, kNormEps, false);
    kg::TensorArena::Bind(t_prep, Allocate(ggml_nbytes(t_prep) + 256));
    ggml_tensor* t_xn = make_xn_view(t_prep);
    ggml_tensor* t_down = ggml_new_tensor_2d(c(), GGML_TYPE_F32, kRank, kT);
    t_down->op = GGML_OP_CUSTOM;
    t_down->src[0] = a_down.codes_t;
    t_down->src[1] = a_down.scales_t;
    t_down->src[2] = a_down.biases_t;
    t_down->src[3] = t_xn;
    kg::WriteHcAffineWeightMeta(t_down, {.tag = kg::kHcAffineWeightTag,
                                         .k = static_cast<std::uint32_t>(kWide),
                                         .n = static_cast<std::uint32_t>(kRank),
                                         .bits = bits,
                                         .scale_elem = 2U,
                                         .zero_point = 0U,
                                         .has_bias = 1U,
                                         .group = kGroup,
                                         .codes_src = 0U,
                                         .scales_src = 1U,
                                         .bias_src = 2U,
                                         .x_src = 3U,
                                         .row_bytes = a_down.row_bytes,
                                         .scale_row_bytes = a_down.scale_row_bytes,
                                         .bias_row_bytes = a_down.scale_row_bytes});
    kg::TensorArena::Bind(t_down, Allocate(ggml_nbytes(t_down) + 256));
    ggml_tensor* t_lo = kg::ScaledSiluBf16(c(), t_down, kLoScale, GGML_TYPE_BF16);
    kg::TensorArena::Bind(t_lo, Allocate(ggml_nbytes(t_lo) + 256));
    ggml_tensor* t_up = ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kWide, kT);
    t_up->op = GGML_OP_CUSTOM;
    t_up->src[0] = a_up.codes_t;
    t_up->src[1] = a_up.scales_t;
    t_up->src[2] = a_up.biases_t;
    t_up->src[3] = t_lo;
    kg::WriteHcAffineWeightMeta(t_up, {.tag = kg::kHcAffineWeightTag,
                                       .k = static_cast<std::uint32_t>(kRank),
                                       .n = static_cast<std::uint32_t>(kWide),
                                       .bits = bits,
                                       .scale_elem = 2U,
                                       .zero_point = 0U,
                                       .has_bias = 1U,
                                       .group = kGroup,
                                       .codes_src = 0U,
                                       .scales_src = 1U,
                                       .bias_src = 2U,
                                       .x_src = 3U,
                                       .row_bytes = a_up.row_bytes,
                                       .scale_row_bytes = a_up.scale_row_bytes,
                                       .bias_row_bytes = a_up.scale_row_bytes});
    kg::TensorArena::Bind(t_up, Allocate(ggml_nbytes(t_up) + 256));
    ggml_tensor* t_mix = kg::HcMixBf16(c(), t_xn, t_up, kStreams);
    kg::TensorArena::Bind(t_mix, Allocate(ggml_nbytes(t_mix) + 256));
    std::array<ggml_tensor*, 5> tnodes{t_prep, t_down, t_lo, t_up, t_mix};
    ASSERT_TRUE(kg::RunHcCorridorTiledEx(*launch_, tnodes, false, false).has_value());
    Finish();

    const auto ref_y = Download<float>(ref_fold);
    const auto tiled_y = Download<float>(t_mix);
    ASSERT_EQ(tiled_y.size(), ref_y.size());
    for (std::size_t i = 0; i < ref_y.size(); ++i) {
      EXPECT_NEAR(tiled_y[i], ref_y[i], 2e-3f) << "affine bits=" << int(bits) << " i=" << i;
    }
  }
}

// A strided-batched F16 product with F32 activations at 2 to 8 columns:
// the lowering plans MMF where MMF takes its strides, else cuBLAS
// (StridedBatchedF16Gemm), and the launcher of each runs it. An activation
// column stride MMF refuses (not a multiple of four floats) keeps cuBLAS,
// whose launcher must accept what the lowering planned (RE-100: it once
// refused M < 9). Activations exact in F16, so FP64 is the truth.
TEST_F(Qwen38FusedTest, StridedBatchedF16ProductRunsWhereTheLoweringPlansIt) {
  constexpr std::int64_t kK = 192;
  constexpr std::int64_t kN = 256;
  constexpr std::int64_t kB = 8;
  const auto w_f = Normal(510, static_cast<std::size_t>(kK * kN * kB), 0.05f);
  std::vector<std::uint16_t> w_h(w_f.size());
  std::ranges::transform(w_f, w_h.begin(), [](float v) { return ggml_fp32_to_fp16(v); });
  ggml_tensor* w = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F16, kK, kN, kB), w_h);
  for (const bool mmf_strides : {false, true}) {
    for (const std::int64_t m : {2, 5, 8}) {
      SCOPED_TRACE("mmf_strides=" + std::to_string(mmf_strides) + " m=" + std::to_string(m));
      // Columns padded by 2 floats (odd pairs, MMF refuses) or by 4.
      const std::int64_t row = kK + (mmf_strides ? 4 : 2);
      auto x_h =
          Normal(static_cast<std::uint64_t>(511 + m), static_cast<std::size_t>(row * m * kB));
      for (float& v : x_h) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
      ggml_tensor* base = Leaf(ggml_new_tensor_3d(c(), GGML_TYPE_F32, row, m, kB), x_h);
      ggml_tensor* x = ggml_view_3d(c(), base, kK, m, kB, base->nb[1], base->nb[2], 0);
      ggml_tensor* product = ggml_mul_mat(c(), w, x);
      TensorArena::Bind(product, Allocate(ggml_nbytes(product)));
      kg::BindViews(std::vector<ggml_tensor*>{x, product});
      ASSERT_TRUE(kg::StridedBatchedF16Gemm(product));
      ASSERT_TRUE(kg::CheckMulMatCublasOperands(product).has_value());
      EXPECT_EQ(kg::CheckMulMatF(product).has_value(), mmf_strides);
      std::vector<double> want(static_cast<std::size_t>(kN * m * kB), 0.0);
      for (std::int64_t b = 0; b < kB; ++b) {
        for (std::int64_t r = 0; r < m; ++r) {
          for (std::int64_t o = 0; o < kN; ++o) {
            double sum = 0.0;
            for (std::int64_t i = 0; i < kK; ++i) {
              sum += static_cast<double>(ggml_fp16_to_fp32(
                         w_h[static_cast<std::size_t>((((b * kN) + o) * kK) + i)])) *
                     x_h[static_cast<std::size_t>((((b * m) + r) * row) + i)];
            }
            want[static_cast<std::size_t>((((b * m) + r) * kN) + o)] = sum;
          }
        }
      }
      std::vector<std::string_view> runs{kg::kMulMatCublas};
      if (mmf_strides) runs.push_back(kg::kMulMatTensorCore);
      for (const std::string_view implementation : runs) {
        Poison(product);
        RunAs(product, implementation);
        ExpectNear(Download(product), want, std::string(implementation));
      }
    }
  }
}

}  // namespace
