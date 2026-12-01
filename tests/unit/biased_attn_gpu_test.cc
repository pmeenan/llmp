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
  std::set<std::string> lowered_implementations;
  std::vector<float> device;
  std::vector<float> reference;
};

std::expected<Ran, std::string> RunWithRegistry(const ir::Graph& graph, const Inputs& bind,
                                                const ex::Registry& registry, bool run_ref = true) {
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
  Ran ran;
  if (run_ref) {
    if (auto run = exec->Run(); !run) return std::unexpected("reference: " + run.error().detail);
    auto want = exec->Values(graph.outputs()[0]);
    if (!want) return std::unexpected("reference output");
    ran.reference = std::move(*want);
  }

  int sms = 0, major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess) {
    return std::unexpected("device attributes");
  }
  const auto arch = static_cast<std::uint32_t>(10 * major + minor);
  const std::vector<ir::TensorId> staged(graph.inputs().begin(), graph.inputs().end());
  auto plan = pl::Plan(graph.Clone(), registry,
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
    ran.implementations.insert(std::string(registry.at(step.implementation).name));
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
  auto measured = kg::LowerStep({*plan, io, addresses}, registry, choices);
  if (!measured) return std::unexpected("measure: " + measured.error().detail);
  const std::uint64_t bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  addresses.activations = mem.Allocate(bytes);
  addresses.activation_bytes = bytes;
  auto lowered = kg::LowerStep({*plan, io, addresses}, registry, choices);
  if (!lowered) return std::unexpected("lower: " + lowered.error().detail);
  for (const auto& step : lowered->plan.steps) {
    ran.lowered_implementations.insert(std::string(step.implementation));
  }
  for (const kn::InputSlot& slot : lowered->inputs) {
    const auto staged_bytes = exec->Bytes(slot.tensor);
    if (staged_bytes.size() != slot.bytes) return std::unexpected("an input slot's size differs");
    EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(slot.device_address), staged_bytes.data(),
                         staged_bytes.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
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

std::expected<Ran, std::string> RunBoth(const ir::Graph& graph, const Inputs& bind) {
  return RunWithRegistry(graph, bind, Gpu::Instance().registry(), true);
}

struct Case {
  std::uint64_t d = 128;
  std::uint64_t dv = 128;
  std::uint64_t rows = 1;
  std::uint64_t cells = 256;
  std::uint64_t heads = 24;
  std::uint64_t kv_heads = 8;
  std::uint64_t rel_extent = 64;
  std::uint64_t rel_dim = 0;    // 0 => precomputed rel_table, >0 => factored rel_states @ rel_proj
  std::uint64_t mask_rows = 0;  // 0 => rows
  Encoding kv_enc = Encoding::kF16;
  Encoding mask_enc = Encoding::kF16;
  bool has_rel = true;
  bool has_sinks = true;
  int window = 0;      // 0 => causal, >0 => sliding window
  int ring_shift = 0;  // >0 => circular ring positions (active window starts at ring_shift)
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
  const ir::TensorId out = b.Fused(ir::FusedKind::kBiasedAttention, std::span(srcs).first(nsrc),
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
  if (tc.ring_shift > 0 && tc.window > 0) {
    // Circular SWA ring: active positions [qpos - window + 1, qpos] live at
    // cells [(ring_shift + i) % cells] for i in [0, window); remaining cells
    // hold stale positions outside the window so their mask entries are -inf.
    const std::int64_t base_q = 8192;
    for (std::uint64_t r = 0; r < tc.rows; ++r) {
      qpos_vals[r] = base_q + static_cast<std::int64_t>(r);
    }
    const std::int64_t oldest_active = base_q - tc.window + 1;
    for (std::uint64_t c = 0; c < tc.cells; ++c) {
      const std::uint64_t offset =
          (c + tc.cells - (static_cast<std::uint64_t>(tc.ring_shift) % tc.cells)) % tc.cells;
      cpos_vals[c] = offset < static_cast<std::uint64_t>(tc.window)
                         ? oldest_active + static_cast<std::int64_t>(offset)
                         : oldest_active - static_cast<std::int64_t>(tc.cells) +
                               static_cast<std::int64_t>(offset);
    }
  } else {
    const std::int64_t base_pos =
        static_cast<std::int64_t>(tc.cells > tc.rows ? tc.cells - tc.rows : 0);
    for (std::uint64_t r = 0; r < tc.rows; ++r)
      qpos_vals[r] = base_pos + static_cast<std::int64_t>(r);
    for (std::uint64_t c = 0; c < tc.cells; ++c) {
      cpos_vals[c] = (c % 53 == 7) ? -1 : static_cast<std::int64_t>(c);
    }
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

TEST(BiasedAttnGpuTest, Decode128WrappedSwaRingMasks) {
  // 50% -inf SWA ring with interior active window [512..1536) (leading + trailing -inf).
  RunCase({.rows = 1,
           .cells = 2048,
           .heads = 24,
           .kv_heads = 8,
           .rel_extent = 1024,
           .rel_dim = 16,
           .window = 1024,
           .ring_shift = 512,
           .seed = 151});
  // 50% -inf wrapped SWA ring with active intervals [0..512) + [1536..2048) (interior -inf gap).
  RunCase({.rows = 1,
           .cells = 2048,
           .heads = 24,
           .kv_heads = 8,
           .rel_extent = 1024,
           .rel_dim = 16,
           .window = 1024,
           .ring_shift = 1536,
           .seed = 152});
  // Non-32-aligned wrapped SWA ring [0..493) + [1517..2048) with 9:1 GQA and no rel bias.
  RunCase({.rows = 1,
           .cells = 2048,
           .heads = 18,
           .kv_heads = 2,
           .has_rel = false,
           .has_sinks = true,
           .window = 1024,
           .ring_shift = 1517,
           .seed = 153});
  // Wrapped SWA ring with precomputed rel_table (kRelMode == 2).
  RunCase({.rows = 1,
           .cells = 2048,
           .heads = 24,
           .kv_heads = 8,
           .rel_extent = 1024,
           .rel_dim = 0,
           .window = 1024,
           .ring_shift = 1536,
           .seed = 154});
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
  RunCase({.rows = 2, .cells = 1024, .rel_extent = 512, .rel_dim = 16, .window = 512, .seed = 502});
  // Inkling-2-Mini 9:1 GQA (18 Q / 2 KV) at 1K and 8K context lengths.
  RunCase({.rows = 1,
           .cells = 1024,
           .heads = 18,
           .kv_heads = 2,
           .rel_extent = 1024,
           .rel_dim = 16,
           .seed = 507});
  RunCase({.rows = 1,
           .cells = 8192,
           .heads = 18,
           .kv_heads = 2,
           .rel_extent = 1024,
           .rel_dim = 16,
           .window = 4096,
           .seed = 508});
  // 8:1 GQA (16 Q / 2 KV) and 6:1 GQA (12 Q / 2 KV) decode paths.
  RunCase({.rows = 1,
           .cells = 1024,
           .heads = 16,
           .kv_heads = 2,
           .rel_extent = 512,
           .rel_dim = 16,
           .seed = 509});
  RunCase({.rows = 1,
           .cells = 1024,
           .heads = 12,
           .kv_heads = 2,
           .rel_extent = 512,
           .rel_dim = 16,
           .seed = 510});
  // 3:1 GQA (24 Q / 8 KV) 8K full causal decode with factored rel_proj (hits 5x-SM split-KV,
  // 4-cell batched loop, and fast mask scan).
  RunCase({.rows = 1,
           .cells = 8192,
           .heads = 24,
           .kv_heads = 8,
           .rel_extent = 1024,
           .rel_dim = 16,
           .seed = 511});
  // 10K buffer with 8K active prefix + trailing -inf (hits word-ballot mask scan).
  RunCase({.rows = 1,
           .cells = 10240,
           .heads = 24,
           .kv_heads = 8,
           .rel_extent = 1024,
           .rel_dim = 16,
           .window = 8192,
           .seed = 512});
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

TEST(BiasedAttnGpuTest, OwnerBiasedGroupedMatchesSolo) {
  std::vector<ex::Implementation> solo_impls;
  for (const auto& impl : kg::Implementations()) {
    if (impl.name != kg::kOwnerBiasedAttnName) solo_impls.push_back(impl);
  }
  const ex::Registry solo_registry = ex::Registry::Create(std::move(solo_impls)).value();

  struct OwnerCase {
    std::uint64_t owners = 4;
    std::uint64_t seg_rows = 1;
    std::array<std::uint64_t, 4> cells = {256, 2048, 512, 1536};
    std::uint64_t heads = 16;
    std::uint64_t kv_heads = 4;
    std::uint64_t rel_dim = 16;
    std::uint64_t rel_extent = 512;
    bool has_rel = true;
    bool has_sinks = true;
    std::uint32_t seed = 601;
  };
  const std::array<OwnerCase, 4> cases = {{
      // 4 owners with mixed cells/splits (256 -> splits=1, 2048/512/1536 -> splits>1),
      // factored rel_states + rel_proj + row_sinks.
      {.owners = 4,
       .seg_rows = 1,
       .cells = {256, 2048, 512, 1536},
       .heads = 16,
       .kv_heads = 4,
       .rel_dim = 16,
       .rel_extent = 512,
       .has_rel = true,
       .has_sinks = true,
       .seed = 601},
      // 4 owners Inkling-2-Mini 9:1 GQA (18 Q / 2 KV) with mixed cells/splits.
      {.owners = 4,
       .seg_rows = 1,
       .cells = {256, 1024, 2048, 4096},
       .heads = 18,
       .kv_heads = 2,
       .rel_dim = 16,
       .rel_extent = 1024,
       .has_rel = true,
       .has_sinks = true,
       .seed = 604},
      // 2 owners with seg_rows=2, precomputed rel_table, no sinks.
      {.owners = 2,
       .seg_rows = 2,
       .cells = {256, 1536, 0, 0},
       .heads = 24,
       .kv_heads = 8,
       .rel_dim = 0,
       .rel_extent = 128,
       .has_rel = true,
       .has_sinks = false,
       .seed = 602},
      // 4 owners sinks-only (no relative bias).
      {.owners = 4,
       .seg_rows = 1,
       .cells = {256, 1024, 384, 2048},
       .heads = 16,
       .kv_heads = 4,
       .rel_dim = 0,
       .rel_extent = 0,
       .has_rel = false,
       .has_sinks = true,
       .seed = 603},
  }};

  for (const OwnerCase& tc : cases) {
    constexpr std::uint64_t kDim = 128;
    const std::uint64_t total_rows = tc.owners * tc.seg_rows;
    const float scale = 1.0F / std::sqrt(static_cast<float>(kDim));

    ir::Builder b;
    b.SetOwner(0);
    const ir::TensorId q =
        b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kDim, tc.heads, total_rows})));
    const ir::TensorId rel_arg =
        tc.has_rel
            ? b.Input(ir::Dense(
                  Encoding::kF32,
                  ir::ShapeOf({tc.rel_dim > 0 ? tc.rel_dim : tc.rel_extent, tc.heads, total_rows})))
            : ir::TensorId{};
    const ir::TensorId rel_proj =
        (tc.has_rel && tc.rel_dim > 0)
            ? b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({tc.rel_dim, tc.rel_extent})))
            : ir::TensorId{};
    const ir::TensorId q_pos =
        tc.has_rel ? b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({total_rows}))) : ir::TensorId{};
    const ir::TensorId row_sinks =
        tc.has_sinks ? b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({tc.heads, total_rows})))
                     : ir::TensorId{};

    const ir::TensorDesc qd = b.tensor(q);
    const ir::TensorDesc rd = tc.has_rel ? b.tensor(rel_arg) : ir::TensorDesc{};
    const ir::TensorDesc qpd = tc.has_rel ? b.tensor(q_pos) : ir::TensorDesc{};
    const ir::TensorDesc sd = tc.has_sinks ? b.tensor(row_sinks) : ir::TensorDesc{};

    std::mt19937 rng(tc.seed);
    std::uniform_real_distribution<float> dist_val(-0.5F, 0.5F);
    std::uniform_real_distribution<float> dist_bias(-1.5F, 1.5F);
    auto make_f32 = [&](std::size_t n, auto& d) {
      std::vector<float> vals(n);
      for (float& x : vals) x = d(rng);
      return vals;
    };

    Inputs bind;
    bind.values.push_back({q, make_f32(kDim * tc.heads * total_rows, dist_val)});
    if (tc.has_rel) {
      if (tc.rel_dim > 0) {
        bind.values.push_back({rel_arg, make_f32(tc.rel_dim * tc.heads * total_rows, dist_val)});
        bind.values.push_back({rel_proj, make_f32(tc.rel_dim * tc.rel_extent, dist_val)});
      } else {
        bind.values.push_back(
            {rel_arg, make_f32(tc.rel_extent * tc.heads * total_rows, dist_bias)});
      }
    }
    if (tc.has_sinks) {
      bind.values.push_back({row_sinks, make_f32(tc.heads * total_rows, dist_bias)});
    }

    std::vector<std::int64_t> all_qpos(total_rows);
    ir::TensorId joined{};
    for (std::uint64_t o = 0; o < tc.owners; ++o) {
      const std::uint64_t c = tc.cells[o];
      const ir::TensorId k_raw =
          b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kDim, tc.kv_heads, c})));
      const ir::TensorId v_raw =
          b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kDim, tc.kv_heads, c})));
      const ir::TensorId mask = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({c, tc.seg_rows})));
      const ir::TensorId cell_pos =
          tc.has_rel ? b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({c}))) : ir::TensorId{};

      const ir::TensorId q_view = b.View(q, ir::ShapeOf({kDim, tc.heads, tc.seg_rows}),
                                         {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2] * tc.seg_rows},
                                         o * tc.seg_rows * qd.nb[2]);
      const ir::TensorId q_o = b.Permute(q_view, {0, 2, 1, 3});
      const ir::TensorId k_o = b.Permute(k_raw, {0, 2, 1, 3});
      const ir::TensorId v_o = b.Permute(v_raw, {0, 2, 1, 3});
      const ir::TensorId rel_o =
          tc.has_rel ? b.View(rel_arg,
                              ir::ShapeOf({tc.rel_dim > 0 ? tc.rel_dim : tc.rel_extent, tc.heads,
                                           tc.seg_rows}),
                              {rd.nb[0], rd.nb[1], rd.nb[2], rd.nb[2] * tc.seg_rows},
                              o * tc.seg_rows * rd.nb[2])
                     : ir::TensorId{};
      const ir::TensorId qpos_o = tc.has_rel
                                      ? b.View(q_pos, ir::ShapeOf({tc.seg_rows}),
                                               {qpd.nb[0], qpd.nb[0] * tc.seg_rows,
                                                qpd.nb[0] * tc.seg_rows, qpd.nb[0] * tc.seg_rows},
                                               o * tc.seg_rows * qpd.nb[0])
                                      : ir::TensorId{};
      const ir::TensorId sinks_o =
          tc.has_sinks
              ? b.View(row_sinks, ir::ShapeOf({tc.heads, tc.seg_rows}),
                       {sd.nb[0], sd.nb[1], sd.nb[1] * tc.seg_rows, sd.nb[1] * tc.seg_rows},
                       o * tc.seg_rows * sd.nb[1])
              : ir::TensorId{};

      const std::array<ir::TensorId, 9> srcs{q_o,    k_o,      v_o,     mask,    rel_o,
                                             qpos_o, cell_pos, sinks_o, rel_proj};
      const std::size_t nsrc = rel_proj.valid() ? 9 : 8;
      const ir::TensorId att = b.Fused(ir::FusedKind::kBiasedAttention, std::span(srcs).first(nsrc),
                                       ir::BiasedAttnParams{.scale = scale})[0];
      const ir::TensorId flat = b.Reshape(att, ir::ShapeOf({kDim * tc.heads, tc.seg_rows}));
      joined = joined.valid() ? b.Concat(joined, flat, 1) : flat;

      std::vector<std::int64_t> cpos_vals(c);
      for (std::uint64_t i = 0; i < c; ++i) {
        cpos_vals[i] = (i % 53 == 7) ? -1 : static_cast<std::int64_t>(i);
      }
      const std::int64_t base_pos = static_cast<std::int64_t>(c - tc.seg_rows);
      std::vector<float> mask_vals(c * tc.seg_rows, -std::numeric_limits<float>::infinity());
      for (std::uint64_t r = 0; r < tc.seg_rows; ++r) {
        const std::int64_t qp = base_pos + static_cast<std::int64_t>(r);
        all_qpos[o * tc.seg_rows + r] = qp;
        for (std::uint64_t i = 0; i < c; ++i) {
          if (cpos_vals[i] >= 0 && cpos_vals[i] <= qp) mask_vals[r * c + i] = 0.0F;
        }
      }
      bind.values.push_back({k_raw, make_f32(kDim * tc.kv_heads * c, dist_val)});
      bind.values.push_back({v_raw, make_f32(kDim * tc.kv_heads * c, dist_val)});
      bind.values.push_back({mask, std::move(mask_vals)});
      if (tc.has_rel) bind.ints.push_back({cell_pos, std::move(cpos_vals)});
    }
    if (tc.has_rel) bind.ints.push_back({q_pos, std::move(all_qpos)});
    b.Output(joined);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    auto grouped = RunWithRegistry(*graph, bind, Gpu::Instance().registry(), false);
    ASSERT_TRUE(grouped.has_value()) << grouped.error();
    EXPECT_TRUE(grouped->implementations.contains(std::string(kg::kOwnerBiasedAttnName)))
        << "seed=" << tc.seed << " owners=" << tc.owners;
    EXPECT_FALSE(grouped->implementations.contains(std::string(kg::kBiasedAttnName)))
        << "seed=" << tc.seed << " owners=" << tc.owners;

    auto solo = RunWithRegistry(*graph, bind, solo_registry, false);
    ASSERT_TRUE(solo.has_value()) << solo.error();
    EXPECT_TRUE(solo->implementations.contains(std::string(kg::kBiasedAttnName)));
    EXPECT_FALSE(solo->implementations.contains(std::string(kg::kOwnerBiasedAttnName)));

    ASSERT_EQ(grouped->device.size(), solo->device.size());
    // Multi-owner decode scales DecodeSplits by owners * groups to avoid
    // oversubscribing splits at C2/C4, so split reduction order differs from
    // solo decode by a few FP32 ULPs.
    float max_abs = 0.0F;
    for (std::size_t i = 0; i < grouped->device.size(); ++i) {
      ASSERT_TRUE(std::isfinite(grouped->device[i]) && std::isfinite(solo->device[i]))
          << "non-finite output at i=" << i << " seed=" << tc.seed << " owners=" << tc.owners;
      max_abs = std::max(max_abs, std::fabs(grouped->device[i] - solo->device[i]));
    }
    EXPECT_TRUE(std::isfinite(max_abs));
    EXPECT_LE(max_abs, 1e-4F) << "seed=" << tc.seed << " owners=" << tc.owners;
  }
}

TEST(BiasedAttnGpuTest, ShortConvKvPrepMatchesReference) {
  struct PrepCase {
    std::uint64_t head_dim = 128;
    std::uint64_t heads = 2;
    std::uint64_t kernel = 4;
    std::uint64_t owners = 2;
    std::uint64_t n = 2;
    bool dynamic = false;
    Encoding cache_enc = Encoding::kF16;
    std::uint32_t seed = 701;
  };
  const std::array<PrepCase, 4> cases = {{
      {.head_dim = 128,
       .heads = 2,
       .kernel = 4,
       .owners = 1,
       .n = 1,
       .dynamic = false,
       .cache_enc = Encoding::kF16,
       .seed = 701},
      {.head_dim = 128,
       .heads = 2,
       .kernel = 4,
       .owners = 2,
       .n = 2,
       .dynamic = true,
       .cache_enc = Encoding::kF16,
       .seed = 702},
      {.head_dim = 64,
       .heads = 2,
       .kernel = 3,
       .owners = 2,
       .n = 2,
       .dynamic = true,
       .cache_enc = Encoding::kF32,
       .seed = 703},
      {.head_dim = 128,
       .heads = 2,
       .kernel = 4,
       .owners = 2,
       .n = 1,
       .dynamic = false,
       .cache_enc = Encoding::kF32,
       .seed = 704},
  }};

  for (const auto& tc : cases) {
    std::mt19937 rng(tc.seed);
    std::uniform_real_distribution<float> dist(-1.5F, 1.5F);
    auto rand_vec = [&](std::size_t count) {
      std::vector<float> v(count);
      for (float& x : v) x = dist(rng);
      return v;
    };

    const std::uint64_t width = tc.head_dim * tc.heads;
    const std::uint64_t total = tc.owners * tc.n;
    const std::uint64_t hist_len = tc.kernel - 1;
    constexpr std::uint64_t kCap = 16;
    const float scale = tc.dynamic ? 0.33333334F : 0.4472136F;
    constexpr float kClip = 5.0F;
    constexpr float kEps = 1e-6F;

    ir::Builder b;
    b.SetOwner(0);
    const auto kx = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, total})));
    const auto vx = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, total})));
    const auto ktaps = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({tc.kernel, width})));
    const auto vtaps = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({tc.kernel, width})));
    const auto state_row = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
    const ir::TensorId kcoeffs =
        tc.dynamic ? b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({tc.kernel, tc.heads, total})))
                   : ir::TensorId{};
    const ir::TensorId vcoeffs =
        tc.dynamic ? b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({tc.kernel, tc.heads, total})))
                   : ir::TensorId{};

    std::vector<ir::TensorId> khists, vhists, kcaches, vcaches, store_ids;
    for (std::uint64_t o = 0; o < tc.owners; ++o) {
      khists.push_back(b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({hist_len * width, 1}))));
      vhists.push_back(b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({hist_len * width, 1}))));
      kcaches.push_back(b.Input(ir::Dense(tc.cache_enc, ir::ShapeOf({width, kCap}))));
      vcaches.push_back(b.Input(ir::Dense(tc.cache_enc, ir::ShapeOf({width, kCap}))));
      store_ids.push_back(b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({tc.n}))));
    }

    const ir::ShortConvParams sp{
        .scale = scale,
        .dynamic_heads = tc.dynamic ? static_cast<std::uint32_t>(tc.heads) : 0U,
        .owners = static_cast<std::uint8_t>(tc.owners),
        .residual = 1};
    std::vector<ir::TensorId> ksrcs{kx, ktaps, state_row, kcoeffs, ir::TensorId{}};
    std::vector<ir::TensorId> vsrcs{vx, vtaps, state_row, vcoeffs, ir::TensorId{}};
    for (std::uint64_t o = 0; o < tc.owners; ++o) {
      ksrcs.push_back(khists[o]);
      vsrcs.push_back(vhists[o]);
    }
    const auto k_conv = b.Fused(ir::FusedKind::kShortConv, ksrcs, sp)[0];
    const auto v_conv = b.Fused(ir::FusedKind::kShortConv, vsrcs, sp)[0];
    const auto v_norm =
        b.RmsNorm(b.Reshape(v_conv, ir::ShapeOf({tc.head_dim, tc.heads, total})), kEps);
    const auto k_clip =
        b.Fused(ir::FusedKind::kL2Clip,
                std::array{b.Reshape(k_conv, ir::ShapeOf({tc.head_dim, tc.heads, total}))},
                ir::L2ClipParams{.threshold = kClip, .eps = kEps})[0];

    const auto k_rows = b.Reshape(k_clip, ir::ShapeOf({width, total}));
    const auto v_rows = b.Reshape(v_norm, ir::ShapeOf({width, total}));
    const auto knb = b.tensor(k_rows).nb;
    const auto vnb = b.tensor(v_rows).nb;
    std::vector<ir::TensorId> kstored, vstored;
    for (std::uint64_t o = 0; o < tc.owners; ++o) {
      const auto sshape = ir::ShapeOf({width, tc.n});
      const auto ks =
          b.View(k_rows, sshape, {knb[0], knb[1], knb[1] * tc.n, knb[1] * tc.n}, o * tc.n * knb[1]);
      const auto vs =
          b.View(v_rows, sshape, {vnb[0], vnb[1], vnb[1] * tc.n, vnb[1] * tc.n}, o * tc.n * vnb[1]);
      kstored.push_back(b.CacheStore(kcaches[o], ks, store_ids[o]));
      vstored.push_back(b.CacheStore(vcaches[o], vs, store_ids[o]));
    }
    auto to_f32_flat = [&](ir::TensorId t) {
      const ir::TensorId f = tc.cache_enc == Encoding::kF32 ? t : b.Convert(t, Encoding::kF32);
      return b.Reshape(f, ir::ShapeOf({width * kCap}));
    };
    // Concatenate all caches (cast to F32) and updated histories into one output for verification.
    ir::TensorId out = to_f32_flat(kstored[0]);
    out = b.Concat(out, to_f32_flat(vstored[0]), 0);
    out = b.Concat(out, b.Reshape(khists[0], ir::ShapeOf({hist_len * width})), 0);
    out = b.Concat(out, b.Reshape(vhists[0], ir::ShapeOf({hist_len * width})), 0);
    for (std::uint64_t o = 1; o < tc.owners; ++o) {
      out = b.Concat(out, to_f32_flat(kstored[o]), 0);
      out = b.Concat(out, to_f32_flat(vstored[o]), 0);
      out = b.Concat(out, b.Reshape(khists[o], ir::ShapeOf({hist_len * width})), 0);
      out = b.Concat(out, b.Reshape(vhists[o], ir::ShapeOf({hist_len * width})), 0);
    }
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    const auto kx_v = rand_vec(width * total);
    const auto vx_v = rand_vec(width * total);
    const auto ktaps_v = rand_vec(tc.kernel * width);
    const auto vtaps_v = rand_vec(tc.kernel * width);
    const auto kcoeffs_v =
        tc.dynamic ? rand_vec(tc.kernel * tc.heads * total) : std::vector<float>{};
    const auto vcoeffs_v =
        tc.dynamic ? rand_vec(tc.kernel * tc.heads * total) : std::vector<float>{};

    Inputs bind;
    bind.values.push_back({kx, kx_v});
    bind.values.push_back({vx, vx_v});
    bind.values.push_back({ktaps, ktaps_v});
    bind.values.push_back({vtaps, vtaps_v});
    bind.ints.push_back({state_row, {0}});
    if (tc.dynamic) {
      bind.values.push_back({kcoeffs, kcoeffs_v});
      bind.values.push_back({vcoeffs, vcoeffs_v});
    }
    std::vector<std::vector<float>> kh_init, vh_init;
    std::vector<std::vector<std::int64_t>> ids_init;
    for (std::uint64_t o = 0; o < tc.owners; ++o) {
      kh_init.push_back(rand_vec(hist_len * width));
      vh_init.push_back(rand_vec(hist_len * width));
      std::vector<std::int64_t> ids(tc.n);
      for (std::uint64_t t = 0; t < tc.n; ++t)
        ids[t] = static_cast<std::int64_t>((o * 4 + t + 3) % kCap);
      ids_init.push_back(ids);
      bind.values.push_back({khists[o], kh_init[o]});
      bind.values.push_back({vhists[o], vh_init[o]});
      bind.values.push_back({kcaches[o], std::vector<float>(width * kCap, 0.0F)});
      bind.values.push_back({vcaches[o], std::vector<float>(width * kCap, 0.0F)});
      bind.ints.push_back({store_ids[o], ids});
    }

    auto res = RunWithRegistry(*graph, bind, Gpu::Instance().registry(), false);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_TRUE(res->lowered_implementations.contains("llmp.short_conv_kv_prep"))
        << "seed=" << tc.seed;
    EXPECT_FALSE(res->lowered_implementations.contains(std::string(kg::kShortConvName)))
        << "seed=" << tc.seed;

    // Compute FP32 CPU reference and compare every cache element and history element.
    auto ref_side = [&](const std::vector<float>& x_v, const std::vector<float>& taps_v,
                        const std::vector<float>& coeffs_v, std::vector<std::vector<float>> hists_v,
                        bool is_clip) {
      std::vector<std::vector<float>> caches_v(tc.owners, std::vector<float>(width * kCap, 0.0F));
      for (std::uint64_t o = 0; o < tc.owners; ++o) {
        for (std::uint64_t t = 0; t < tc.n; ++t) {
          const std::uint64_t gt = o * tc.n + t;
          std::vector<float> y(width, 0.0F);
          for (std::uint64_t c = 0; c < width; ++c) {
            const std::uint64_t h = c / tc.head_dim;
            const float xv = x_v[gt * width + c];
            float sum = 0.0F;
            for (std::uint64_t j = 0; j < hist_len; ++j) {
              float w = taps_v[c * tc.kernel + j];
              if (tc.dynamic)
                w += coeffs_v[((gt * tc.heads + h) * tc.kernel) + (tc.kernel - 1 - j)];
              sum = std::fma(w, hists_v[o][c * hist_len + j], sum);
            }
            float w_cur = taps_v[c * tc.kernel + hist_len];
            if (tc.dynamic) w_cur += coeffs_v[((gt * tc.heads + h) * tc.kernel)];
            sum = std::fma(w_cur, xv, sum);
            sum += xv;
            y[c] = sum * scale;
            for (std::uint64_t j = 0; j + 1 < hist_len; ++j) {
              hists_v[o][c * hist_len + j] = hists_v[o][c * hist_len + j + 1];
            }
            hists_v[o][c * hist_len + hist_len - 1] = xv;
          }
          for (std::uint64_t h = 0; h < tc.heads; ++h) {
            double ss = 0.0;
            for (std::uint64_t d = 0; d < tc.head_dim; ++d) {
              const float v = y[h * tc.head_dim + d];
              ss += static_cast<double>(v) * static_cast<double>(v);
            }
            const float inv =
                is_clip
                    ? (1.0F / std::max(1.0F, (std::sqrt(static_cast<float>(ss)) + kEps) / kClip))
                    : (1.0F /
                       std::sqrt(static_cast<float>(ss) / static_cast<float>(tc.head_dim) + kEps));
            const std::uint64_t dst_row = static_cast<std::uint64_t>(ids_init[o][t]);
            for (std::uint64_t d = 0; d < tc.head_dim; ++d) {
              caches_v[o][dst_row * width + h * tc.head_dim + d] = y[h * tc.head_dim + d] * inv;
            }
          }
        }
      }
      return std::pair{std::move(caches_v), std::move(hists_v)};
    };
    const auto [ref_kc, ref_kh] = ref_side(kx_v, ktaps_v, kcoeffs_v, kh_init, true);
    const auto [ref_vc, ref_vh] = ref_side(vx_v, vtaps_v, vcoeffs_v, vh_init, false);

    std::size_t off = 0;
    const float cache_tol = tc.cache_enc == Encoding::kF16 ? 2e-3F : 1e-5F;
    for (std::uint64_t o = 0; o < tc.owners; ++o) {
      for (std::size_t i = 0; i < width * kCap; ++i) {
        EXPECT_NEAR(res->device[off + i], ref_kc[o][i], cache_tol)
            << "K cache seed=" << tc.seed << " o=" << o << " i=" << i;
      }
      off += width * kCap;
      for (std::size_t i = 0; i < width * kCap; ++i) {
        EXPECT_NEAR(res->device[off + i], ref_vc[o][i], cache_tol)
            << "V cache seed=" << tc.seed << " o=" << o << " i=" << i;
      }
      off += width * kCap;
      for (std::size_t i = 0; i < hist_len * width; ++i) {
        EXPECT_FLOAT_EQ(res->device[off + i], ref_kh[o][i])
            << "K hist seed=" << tc.seed << " o=" << o << " i=" << i;
      }
      off += hist_len * width;
      for (std::size_t i = 0; i < hist_len * width; ++i) {
        EXPECT_FLOAT_EQ(res->device[off + i], ref_vh[o][i])
            << "V hist seed=" << tc.seed << " o=" << o << " i=" << i;
      }
      off += hist_len * width;
    }
  }
}

}  // namespace
}  // namespace llmp
