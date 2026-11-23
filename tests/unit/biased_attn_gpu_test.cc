// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fused biased attention (llmp.attn.biased, ir::FusedKind::kBiasedAttention,
// slice INK-6) planned, lowered and run on the GPU against the reference
// executor's explicit-scores decomposition (label `gpu`):
// - Decode (R=1, R=4) with D=128, F16 K/V, F16 mask, both splits=1 (C=256)
//   and splits>1 (C=2048), covering relative bias + row sinks, relative bias
//   only, row sinks only, sliding window, negative cell_pos, out-of-range
//   distances, and fully masked rows.
// - Prefill (R=64, R=256) hitting the FA2 MMA path (D=128, F16 K/V/mask,
//   C=512 and C=1024), causal + sliding window + relative bias + row sinks.
// - Generic fallback (D=40, Dv=48, F32 K/V, F32 mask, non-aligned C=77).

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "components/graph_io.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/step_program.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/reference/exec.h"
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace llmp {
namespace {

namespace ex = llmp::execution;
namespace kg = llmp::kernels::ggml;
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
using format::Encoding;
using providers::FenceState;

constexpr std::uint64_t kPoolBytes = 64ULL << 20;
constexpr std::uint64_t kCublasBytes = 32ULL << 20;

class Gpu {
 public:
  static Gpu& Instance() {
    static Gpu gpu;
    return gpu;
  }
  kg::LaunchContext& launch() { return *launch_; }
  const ex::Registry& registry() const { return *registry_; }
  void Finish() {
    const auto fence = execution_->Record(stream_).value();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    FenceState state = FenceState::kPending;
    while ((state = execution_->Query(fence).value()) == FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_EQ(state, FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
  }

 private:
  Gpu() {
    execution_ = std::move(providers::cuda::OpenDeviceExecution(0).value());
    stream_ = execution_->CreateStream().value();
    EXPECT_EQ(cudaMalloc(&pool_, kPoolBytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&cublas_memory_, kCublasBytes), cudaSuccess);
    cublas_ = std::move(
        kg::CublasHandle::Create(0, *execution_, stream_,
                                 {.base = reinterpret_cast<std::uintptr_t>(cublas_memory_),
                                  .size = base::Bytes(kCublasBytes)})
            .value());
    launch_ = std::move(kg::LaunchContext::Create(0, *execution_, stream_,
                                                  {.base = reinterpret_cast<std::uintptr_t>(pool_),
                                                   .size = base::Bytes(kPoolBytes)},
                                                  cublas_.get())
                            .value());
    registry_ = std::make_unique<ex::Registry>(ex::Registry::Create(kg::Implementations()).value());
  }
  std::unique_ptr<providers::DeviceExecution> execution_;
  providers::StreamId stream_{};
  void* pool_ = nullptr;
  void* cublas_memory_ = nullptr;
  std::unique_ptr<kg::CublasHandle> cublas_;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::unique_ptr<ex::Registry> registry_;
};

struct Device {
  std::vector<void*> blocks;
  ~Device() {
    for (void* p : blocks) EXPECT_EQ(cudaFree(p), cudaSuccess);
  }
  std::uint64_t Allocate(std::size_t bytes) {
    void* p = nullptr;
    const std::size_t rounded = std::max<std::size_t>(((bytes + 255) / 256) * 256, 256);
    EXPECT_EQ(cudaMalloc(&p, rounded), cudaSuccess);
    EXPECT_EQ(cudaMemset(p, 0x5a, rounded), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    blocks.push_back(p);
    return reinterpret_cast<std::uintptr_t>(p);
  }
};

struct Inputs {
  std::vector<std::pair<ir::TensorId, std::vector<float>>> values;
  std::vector<std::pair<ir::TensorId, std::vector<std::int64_t>>> ints;
};

struct Ran {
  std::set<std::string> implementations;
  std::vector<float> device;
  std::vector<float> reference;
};

std::expected<Ran, std::string> RunBoth(const ir::Graph& graph, const Inputs& bind) {
  auto& gpu = Gpu::Instance();
  Device mem;
  auto exec = kn::reference::Executor::Create(graph);
  if (!exec) return std::unexpected(exec.error().detail);
  for (const auto& [id, values] : bind.values) {
    if (!exec->BindValues(id, values)) return std::unexpected("bind values");
  }
  for (const auto& [id, ints] : bind.ints) {
    if (!exec->BindInts(id, ints)) return std::unexpected("bind ints");
  }
  if (auto run = exec->Run(); !run) return std::unexpected("reference: " + run.error().detail);
  Ran ran;
  auto want = exec->Values(graph.outputs()[0]);
  if (!want) return std::unexpected("reference output");
  ran.reference = std::move(*want);

  int sms = 0, major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess) {
    return std::unexpected("device attributes");
  }
  const auto arch = static_cast<std::uint32_t>(10 * major + minor);
  const std::vector<ir::TensorId> staged(graph.inputs().begin(), graph.inputs().end());
  auto plan = pl::Plan(graph.Clone(), gpu.registry(),
                       {.device_class = std::format("sm_{}", arch),
                        .arch = arch,
                        .multiprocessors = static_cast<std::uint32_t>(sms)},
                       pl::Policy{},
                       {.staged = staged,
                        .written = kg::WrittenBytes,
                        .within = kg::WithinRoot,
                        .activation_alignment = 256,
                        .alignment_staged = staged});
  if (!plan) return std::unexpected("plan: " + plan.error().detail);
  for (const auto& step : plan->steps) {
    ran.implementations.insert(std::string(gpu.registry().at(step.implementation).name));
  }
  const components::GraphBuildIO io{
      .graph = graph, .inputs = graph.inputs(), .outputs = graph.outputs(), .weights = {}};
  kn::Addresses addresses;
  addresses.weight = [](const ir::WeightRef&, format::PartRole) -> std::uint64_t { return 0; };
  addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };
  addresses.activations = 0;
  addresses.activation_bytes = 0;
  addresses.activation_alignment = 256;
  const auto choices = kg::DeviceChoicesOf(gpu.launch());
  auto measured = kg::LowerStep({*plan, io, addresses}, gpu.registry(), choices);
  if (!measured) return std::unexpected("measure: " + measured.error().detail);
  const std::uint64_t bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  addresses.activations = mem.Allocate(bytes);
  addresses.activation_bytes = bytes;
  auto lowered = kg::LowerStep({*plan, io, addresses}, gpu.registry(), choices);
  if (!lowered) return std::unexpected("lower: " + lowered.error().detail);
  for (const kn::InputSlot& slot : lowered->inputs) {
    const auto staged_bytes = exec->Bytes(slot.tensor);
    if (staged_bytes.size() != slot.bytes) return std::unexpected("an input slot's size differs");
    EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(slot.device_address), staged_bytes.data(),
                         staged_bytes.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  auto bound = kg::BoundGraph::Bind(gpu.registry(), lowered->plan);
  if (!bound) return std::unexpected("bind: " + bound.error().detail);
  if (auto run = bound->Run(gpu.launch()); !run) {
    return std::unexpected("run: " + run.error().detail);
  }
  gpu.Finish();
  if (lowered->keep.empty()) return std::unexpected("no kept output");
  const ggml_tensor* t = lowered->keep[0];
  ran.device.resize(static_cast<std::size_t>(ggml_nelements(t)));
  EXPECT_EQ(t->type, GGML_TYPE_F32);
  EXPECT_TRUE(ggml_is_contiguous(t));
  EXPECT_EQ(cudaMemcpy(ran.device.data(), t->data, ran.device.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return ran;
}

struct Case {
  std::uint64_t d = 128;
  std::uint64_t dv = 128;
  std::uint64_t rows = 1;
  std::uint64_t cells = 256;
  std::uint64_t heads = 24;
  std::uint64_t kv_heads = 8;
  std::uint64_t rel_extent = 64;
  std::uint64_t rel_dim = 0;  // 0 => precomputed rel_table, >0 => factored rel_states @ rel_proj
  std::uint64_t mask_rows = 0;  // 0 => rows
  Encoding kv_enc = Encoding::kF16;
  Encoding mask_enc = Encoding::kF16;
  bool has_rel = true;
  bool has_sinks = true;
  int window = 0;  // 0 => causal, >0 => sliding window
  bool all_masked_last_row = false;
  float max_abs_tol = 3e-3F;
  std::uint32_t seed = 42;
};

void RunCase(const Case& tc) {
  const std::uint64_t mrows = tc.mask_rows == 0 ? tc.rows : tc.mask_rows;
  const float scale = 1.0F / std::sqrt(static_cast<float>(tc.d));

  ir::Builder b;
  b.SetOwner(0);
  const ir::TensorId q_raw =
      b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({tc.d, tc.heads, tc.rows})));
  const ir::TensorId k_raw =
      b.Input(ir::Dense(tc.kv_enc, ir::ShapeOf({tc.d, tc.kv_heads, tc.cells})));
  const ir::TensorId v_raw =
      b.Input(ir::Dense(tc.kv_enc, ir::ShapeOf({tc.dv, tc.kv_heads, tc.cells})));
  const ir::TensorId mask = b.Input(ir::Dense(tc.mask_enc, ir::ShapeOf({tc.cells, mrows})));
  const ir::TensorId rel_table =
      tc.has_rel
          ? b.Input(ir::Dense(
                Encoding::kF32,
                ir::ShapeOf({tc.rel_dim > 0 ? tc.rel_dim : tc.rel_extent, tc.heads, tc.rows})))
          : ir::TensorId{};
  const ir::TensorId rel_proj =
      (tc.has_rel && tc.rel_dim > 0)
          ? b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({tc.rel_dim, tc.rel_extent})))
          : ir::TensorId{};
  const ir::TensorId q_pos =
      tc.has_rel ? b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({tc.rows}))) : ir::TensorId{};
  const ir::TensorId cell_pos =
      tc.has_rel ? b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({tc.cells}))) : ir::TensorId{};
  const ir::TensorId row_sinks =
      tc.has_sinks ? b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({tc.heads, tc.rows})))
                   : ir::TensorId{};

  const ir::TensorId q = b.Permute(q_raw, {0, 2, 1, 3});
  const ir::TensorId k = b.Permute(k_raw, {0, 2, 1, 3});
  const ir::TensorId v = b.Permute(v_raw, {0, 2, 1, 3});
  const std::array<ir::TensorId, 9> srcs{q,     k,        v,         mask,    rel_table,
                                         q_pos, cell_pos, row_sinks, rel_proj};
  const std::size_t nsrc = rel_proj.valid() ? 9 : 8;
  const ir::TensorId out =
      b.Fused(ir::FusedKind::kBiasedAttention, std::span(srcs).first(nsrc),
              ir::BiasedAttnParams{.scale = scale})
          .ids[0];
  b.Output(out);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;

  std::mt19937 rng(tc.seed);
  std::uniform_real_distribution<float> dist_val(-0.5F, 0.5F);
  std::uniform_real_distribution<float> dist_bias(-1.5F, 1.5F);
  auto make_f32 = [&](std::size_t n, auto& d) {
    std::vector<float> vals(n);
    for (float& x : vals) x = d(rng);
    return vals;
  };

  std::vector<std::int64_t> qpos_vals(tc.rows);
  std::vector<std::int64_t> cpos_vals(tc.cells);
  const std::int64_t base_pos =
      static_cast<std::int64_t>(tc.cells > tc.rows ? tc.cells - tc.rows : 0);
  for (std::uint64_t r = 0; r < tc.rows; ++r)
    qpos_vals[r] = base_pos + static_cast<std::int64_t>(r);
  for (std::uint64_t c = 0; c < tc.cells; ++c) {
    cpos_vals[c] = (c % 53 == 7) ? -1 : static_cast<std::int64_t>(c);
  }

  std::vector<float> mask_vals(tc.cells * mrows, -std::numeric_limits<float>::infinity());
  for (std::uint64_t r = 0; r < tc.rows; ++r) {
    if (tc.all_masked_last_row && r + 1 == tc.rows) continue;
    const std::int64_t qp = qpos_vals[r];
    for (std::uint64_t c = 0; c < tc.cells; ++c) {
      const std::int64_t cp = cpos_vals[c];
      if (cp < 0 || cp > qp) continue;
      if (tc.window > 0 && (qp - cp) >= tc.window) continue;
      mask_vals[r * tc.cells + c] = 0.0F;
    }
  }

  Inputs bind;
  bind.values.push_back({q_raw, make_f32(tc.d * tc.heads * tc.rows, dist_val)});
  bind.values.push_back({k_raw, make_f32(tc.d * tc.kv_heads * tc.cells, dist_val)});
  bind.values.push_back({v_raw, make_f32(tc.dv * tc.kv_heads * tc.cells, dist_val)});
  bind.values.push_back({mask, std::move(mask_vals)});
  if (tc.has_rel) {
    if (tc.rel_dim > 0) {
      bind.values.push_back({rel_table, make_f32(tc.rel_dim * tc.heads * tc.rows, dist_val)});
      bind.values.push_back({rel_proj, make_f32(tc.rel_dim * tc.rel_extent, dist_val)});
    } else {
      bind.values.push_back({rel_table, make_f32(tc.rel_extent * tc.heads * tc.rows, dist_bias)});
    }
    bind.ints.push_back({q_pos, std::move(qpos_vals)});
    bind.ints.push_back({cell_pos, std::move(cpos_vals)});
  }
  if (tc.has_sinks) {
    bind.values.push_back({row_sinks, make_f32(tc.heads * tc.rows, dist_bias)});
  }

  auto ran = RunBoth(*graph, bind);
  ASSERT_TRUE(ran.has_value()) << ran.error();
  EXPECT_TRUE(ran->implementations.contains(std::string(kg::kBiasedAttnName)));
  ASSERT_EQ(ran->device.size(), ran->reference.size());

  float max_abs = 0.0F;
  for (std::size_t i = 0; i < ran->reference.size(); ++i) {
    ASSERT_FALSE(std::isnan(ran->device[i])) << "NaN at index " << i;
    max_abs = std::max(max_abs, std::abs(ran->device[i] - ran->reference[i]));
  }
  EXPECT_LE(max_abs, tc.max_abs_tol)
      << "rows=" << tc.rows << " cells=" << tc.cells << " d=" << tc.d << " dv=" << tc.dv;
}

TEST(BiasedAttnGpuTest, Decode128SingleSplitAndMultiSplit) {
  RunCase({.rows = 1, .cells = 256, .rel_extent = 128, .seed = 101});
  RunCase({.rows = 1, .cells = 2048, .rel_extent = 1024, .window = 1024, .seed = 102});
  RunCase({.rows = 4,
           .cells = 1024,
           .rel_extent = 512,
           .mask_rows = 32,
           .window = 512,
           .all_masked_last_row = true,
           .seed = 103});
}

TEST(BiasedAttnGpuTest, DecodeRelOnlyAndSinksOnly) {
  RunCase({.rows = 1, .cells = 1024, .has_rel = true, .has_sinks = false, .seed = 201});
  RunCase({.rows = 1, .cells = 1024, .has_rel = false, .has_sinks = true, .seed = 202});
  RunCase({.rows = 2,
           .cells = 512,
           .has_rel = false,
           .has_sinks = true,
           .all_masked_last_row = true,
           .seed = 203});
}

TEST(BiasedAttnGpuTest, PrefillFa2CausalAndSlidingWindow) {
  RunCase({.rows = 64,
           .cells = 512,
           .rel_extent = 256,
           .mask_rows = 64,
           .window = 0,
           .max_abs_tol = 4e-3F,
           .seed = 301});
  RunCase({.rows = 256,
           .cells = 1024,
           .rel_extent = 512,
           .mask_rows = 256,
           .window = 512,
           .all_masked_last_row = true,
           .max_abs_tol = 4e-3F,
           .seed = 302});
  RunCase({.rows = 64,
           .cells = 512,
           .rel_extent = 128,
           .has_rel = false,
           .has_sinks = true,
           .max_abs_tol = 4e-3F,
           .seed = 303});
}

TEST(BiasedAttnGpuTest, GenericFallbackArbitraryShapeAndF32Kv) {
  RunCase({.d = 40,
           .dv = 48,
           .rows = 5,
           .cells = 77,
           .heads = 6,
           .kv_heads = 2,
           .rel_extent = 32,
           .mask_rows = 8,
           .kv_enc = Encoding::kF32,
           .mask_enc = Encoding::kF32,
           .window = 32,
           .all_masked_last_row = true,
           .max_abs_tol = 1e-4F,
           .seed = 401});
}

TEST(BiasedAttnGpuTest, FactoredRelProjDecodePrefillAndGeneric) {
  RunCase({.rows = 1, .cells = 256, .rel_extent = 128, .rel_dim = 16, .seed = 501});
  RunCase({.rows = 2,
           .cells = 1024,
           .rel_extent = 512,
           .rel_dim = 16,
           .window = 512,
           .seed = 502});
  RunCase({.rows = 128,
           .cells = 512,
           .rel_extent = 256,
           .rel_dim = 16,
           .mask_rows = 128,
           .window = 256,
           .max_abs_tol = 4e-3F,
           .seed = 503});
  RunCase({.rows = 256,
           .cells = 1024,
           .rel_extent = 512,
           .rel_dim = 16,
           .mask_rows = 256,
           .window = 0,
           .all_masked_last_row = true,
           .max_abs_tol = 4e-3F,
           .seed = 504});
  RunCase({.rows = 64,
           .cells = 256,
           .rel_extent = 128,
           .rel_dim = 24,
           .mask_rows = 64,
           .window = 128,
           .max_abs_tol = 4e-3F,
           .seed = 505});
  RunCase({.d = 40,
           .dv = 48,
           .rows = 5,
           .cells = 77,
           .heads = 6,
           .kv_heads = 2,
           .rel_extent = 32,
           .rel_dim = 12,
           .mask_rows = 8,
           .kv_enc = Encoding::kF32,
           .mask_enc = Encoding::kF32,
           .window = 32,
           .all_masked_last_row = true,
           .max_abs_tol = 2e-3F,
           .seed = 506});
}

}  // namespace
}  // namespace llmp
