// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GPU unit tests for Pre-M4 Stream D, Chunk D4:
//   1. CheckDsa* rejects non-packed / unaligned cache buffers.
//   2. Lowered `kGdpRecurrenceF32` routed through pl::Plan -> kg::LowerStep ->
//      BoundGraph::Bind -> Run matches CPU reference across dk=128/64,
//      grouped=false/true, rows=1/4/16, and all outputs are finite.
//   3. Odd `dv` (`dv=63, hv=1, dk=128`) ReplaySSM keeps bit-exact equality
//      between 16B-aligned Verify(4)+Commit(k) and unaligned sequential M=1.
//   4. Lowered `attention.dsa` with `kv_encoding="bf16"` + `fp8_indexer=true`
//      crossing 2048 cells (`read_cells = 2304, top_k = 2048`), exercising
//      `DsaEmit` + `SelectedMask` + `RunDsaIndexerSelectFp8` end-to-end with
//      non-zero distinctive historical cells verified against an independent
//      CPU FP32 reference.

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "catalog_token_gpu.h"
#include "component_catalog_cases.h"
#include "components/component.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/ggml/dsa_ops.h"
#include "kernels/ggml/gdp_householder.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/reference/exec.h"
#include "spec/spec.h"

namespace {

using namespace llmp;
using namespace llmp::kernels::ggml;
using format::Encoding;

planner::DeviceFacts QueryDeviceFacts(const kernels::ggml::LaunchContext& launch) {
  cudaDeviceProp prop{};
  EXPECT_EQ(cudaGetDeviceProperties(&prop, launch.device()), cudaSuccess);
  const auto arch = static_cast<std::uint16_t>((prop.major * 10) + prop.minor);
  return planner::DeviceFacts{
      .device_class = std::format("sm_{}", arch), .arch = arch, .features = 0U};
}

std::uint16_t FloatToBf16Bits(float x) {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const std::uint32_t rounding = 0x7FFFU + ((u >> 16U) & 1U);
  return static_cast<std::uint16_t>((u + rounding) >> 16U);
}

float Bf16BitsToFloat(std::uint16_t bits) {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
  float out = 0.0F;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

float Ue8m0Scale(float amax) {
  const double a = std::max(static_cast<double>(amax), 1e-10);
  const int exp = static_cast<int>(std::ceil(std::log2(a / 448.0)));
  return static_cast<float>(std::ldexp(1.0, exp));
}

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t n = 0;
  explicit DevBuf(std::size_t count) : n(count) {
    if (n > 0) EXPECT_EQ(cudaMalloc(&ptr, n * sizeof(T)), cudaSuccess);
  }
  explicit DevBuf(const std::vector<T>& host) : DevBuf(host.size()) {
    if (n > 0)
      EXPECT_EQ(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  }
  ~DevBuf() {
    if (ptr != nullptr) cudaFree(ptr);
  }
  std::vector<T> ToHost() const {
    std::vector<T> out(n);
    if (n > 0)
      EXPECT_EQ(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    return out;
  }
};

std::vector<float> RunLoweredGdpGraph(const ir::Graph& graph, const std::vector<float>& h_conv,
                                      const std::vector<float>& h_gate,
                                      const std::vector<float>& h_beta,
                                      const std::vector<float>& h_state, ir::TensorId conv,
                                      ir::TensorId gate, ir::TensorId beta, ir::TensorId state,
                                      ir::TensorId out, std::uint32_t rows) {
  namespace co = llmp::components;
  namespace tg_ns = llmp::components::test_gpu;
  namespace kg = llmp::kernels::ggml;
  namespace kn = llmp::kernels;
  namespace pl = llmp::planner;
  namespace ex = llmp::execution;

  auto& env = tg_ns::CatalogGpuEnvironment::Instance();
  tg_ns::DeviceBufferScope mem{env.execution(), env.stream(), {}};

  auto cloned = graph.Clone();
  EXPECT_TRUE(cloned.has_value()) << cloned.error().detail;
  if (!cloned) return {};
  co::StepGraph step{
      .graph = std::move(*cloned),
      .inputs =
          {
              {.tensor = conv, .kind = co::InputKind::kFeatures},
              {.tensor = gate, .kind = co::InputKind::kFeatures},
              {.tensor = beta, .kind = co::InputKind::kFeatures},
              {.tensor = state, .kind = co::InputKind::kFeatures},
          },
      .weights = {},
      .state = {},
      .logits = {},
      .greedy = {},
      .sampled = {},
      .features = {},
      .confidence = {},
      .hidden = {},
      .saves = {},
      .owner_products = {},
  };
  pl::StepShape shape{};
  shape.phase = rows > 1 ? pl::Phase::kPrefill : pl::Phase::kDecode;
  shape.read_align = 256;
  shape.segments.push_back({.slot = 0,
                            .rows = rows,
                            .past = 0,
                            .read_cells = 0,
                            .outputs = rows,
                            .group = 0,
                            .want_head = false,
                            .greedy = false});

  const std::vector<ir::TensorId> staged{conv, gate, beta, state};
  const ex::Registry& registry = env.registry();
  const auto facts = QueryDeviceFacts(env.launch());
  auto plan = pl::Plan(step.graph.Clone(), registry, facts, pl::Policy{},
                       {.staged = staged,
                        .written = kg::WrittenBytes,
                        .within = kg::WithinRoot,
                        .shape = &shape,
                        .activation_alignment = 256,
                        .alignment_staged = staged});
  EXPECT_TRUE(plan.has_value()) << plan.error().detail;
  if (!plan) return {};

  kn::Addresses measure_addrs;
  measure_addrs.activation_alignment = 256;
  measure_addrs.state_alignment = [](const ir::StateRef&) { return 256ULL; };
  measure_addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };
  const auto choices = kg::DeviceChoicesOf(env.launch());
  auto measured = kg::LowerStep({*plan, step, shape, measure_addrs, 0}, registry, choices, {});
  EXPECT_TRUE(measured.has_value()) << measured.error().detail;
  if (!measured) return {};

  const std::uint64_t act_bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  const std::uint64_t act_base = mem.Allocate(act_bytes);
  kn::Addresses bound_addrs = measure_addrs;
  bound_addrs.activations = act_base;
  bound_addrs.activation_bytes = act_bytes;
  auto lowered = kg::LowerStep({*plan, step, shape, bound_addrs, 0}, registry, choices, {});
  EXPECT_TRUE(lowered.has_value()) << lowered.error().detail;
  if (!lowered) return {};

  bool saw_gdp = false;
  for (const auto& op : lowered->plan.steps) {
    if (op.implementation == kg::kGdpRecurrenceF32Name) saw_gdp = true;
  }
  EXPECT_TRUE(saw_gdp) << "missing llmp.gdp.recurrence_f32 in lowered plan";

  const std::array<const std::vector<float>*, 4> payloads{&h_conv, &h_gate, &h_beta, &h_state};
  for (const kn::InputSlot& slot : lowered->inputs) {
    EXPECT_NE(slot.device_address, 0ULL);
    for (std::size_t k = 0; k < staged.size(); ++k) {
      if (slot.tensor == staged[k]) {
        mem.Upload(slot.device_address, std::as_bytes(std::span(*payloads[k])));
      }
    }
  }

  auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
  EXPECT_TRUE(bound.has_value()) << bound.error().detail;
  if (!bound) return {};
  auto ran = bound->Run(env.launch());
  EXPECT_TRUE(ran.has_value()) << ran.error().detail;
  env.Finish();

  const ggml_tensor* gt = nullptr;
  const auto& outs = step.graph.outputs();
  for (std::size_t i = 0; i < outs.size(); ++i) {
    if (outs[i] == out) gt = lowered->keep.at(i);
  }
  EXPECT_NE(gt, nullptr);
  return gt != nullptr ? mem.ReadTensorValues(gt) : std::vector<float>{};
}

TEST(NemoChonkD4Gpu, CheckDsaRejectsNonPackedAndUnalignedCache) {
  ggml_init_params init{.mem_size = 1 << 20, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* ctx = ggml_init(init);
  ASSERT_NE(ctx, nullptr);

  constexpr std::uint32_t kHd = 256;
  constexpr std::uint32_t kIdim = 128;
  constexpr std::uint32_t kIh = 4;
  constexpr std::uint32_t kH = 4;
  constexpr std::uint32_t kTopK = 4;
  constexpr std::uint32_t kCells = 8;
  constexpr std::uint32_t kKvBytes = (2U * kHd) + (8U * (kHd / 128U));
  constexpr std::uint32_t kIdxBytes = kIdim + 4U;

  ggml_tensor* kv_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, kKvBytes, kCells);
  ggml_tensor* idx_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, kIdxBytes, kCells);
  ggml_tensor* k = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHd, 1);
  ggml_tensor* v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHd, 1);
  ggml_tensor* cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
  ggml_tensor* idx_k = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kIdim, 1);
  ggml_tensor* iq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kIdim, kIh, 1);
  ggml_tensor* iw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kIh, 1);
  ggml_tensor* q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kHd, kH, 1);
  ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

  ggml_tensor* kv_store = DsaKvStoreFp8Ds(ctx, kv_cache, k, v, cells, kHd);
  ggml_tensor* idx_store = DsaIndexerStoreFp8(ctx, idx_cache, idx_k, cells, kIdim);
  ggml_tensor* idx_sel =
      DsaIndexerSelectFp8(ctx, iq, iw, idx_cache, pos, kIdim, kIh, kTopK, kCells);
  ggml_tensor* mqa = DsaSparseMqaFp8Ds(ctx, q, kv_cache, pos, nullptr, kH, kHd, 0, kCells);

  alignas(16) std::uint8_t dummy[16384]{};
  auto bind = [&](ggml_tensor* t, std::size_t off) { t->data = dummy + off; };
  bind(kv_cache, 0);
  bind(idx_cache, 4608);
  bind(k, 6144);
  bind(v, 7168);
  bind(cells, 8192);
  bind(idx_k, 8448);
  bind(iq, 9216);
  bind(iw, 11264);
  bind(q, 11520);
  bind(pos, 15616);
  bind(kv_store, 15632);
  bind(idx_store, 15648);
  bind(idx_sel, 15664);
  bind(mqa, 15696);

  EXPECT_TRUE(CheckDsaKvStoreFp8Ds(kv_store).has_value());
  EXPECT_TRUE(CheckDsaIndexerStoreFp8(idx_store).has_value());
  EXPECT_TRUE(CheckDsaIndexerSelectFp8(idx_sel).has_value());
  EXPECT_TRUE(CheckDsaSparseMqaFp8Ds(mqa).has_value());

  kv_cache->data = dummy + 1;
  idx_cache->data = dummy + 4609;
  EXPECT_FALSE(CheckDsaKvStoreFp8Ds(kv_store).has_value());
  EXPECT_FALSE(CheckDsaIndexerStoreFp8(idx_store).has_value());
  EXPECT_FALSE(CheckDsaIndexerSelectFp8(idx_sel).has_value());
  EXPECT_FALSE(CheckDsaSparseMqaFp8Ds(mqa).has_value());

  kv_cache->data = dummy;
  idx_cache->data = dummy + 4608;
  kv_cache->nb[1] += 4;
  idx_cache->nb[1] += 4;
  EXPECT_FALSE(CheckDsaKvStoreFp8Ds(kv_store).has_value());
  EXPECT_FALSE(CheckDsaIndexerStoreFp8(idx_store).has_value());
  EXPECT_FALSE(CheckDsaIndexerSelectFp8(idx_sel).has_value());
  EXPECT_FALSE(CheckDsaSparseMqaFp8Ds(mqa).has_value());

  ggml_free(ctx);
}

TEST(NemoChonkD4Gpu, LoweredGdpRecurrenceF32MatchesCpuReference) {
  struct Case {
    std::uint32_t hk, hv, dk, dv, hh, rows;
    bool grouped;
  };
  const std::vector<Case> cases{
      {2, 4, 128, 64, 3, 1, false}, {2, 4, 128, 64, 3, 4, false}, {2, 4, 128, 64, 3, 16, false},
      {2, 4, 128, 64, 3, 1, true},  {2, 4, 128, 64, 3, 4, true},  {2, 4, 128, 64, 3, 16, true},
      {2, 2, 64, 64, 3, 1, false},  {2, 2, 64, 64, 3, 4, true},   {1, 1, 128, 63, 3, 4, true},
  };

  for (const Case& tc : cases) {
    const std::uint32_t ch = (tc.hk * (1U + tc.hh) * tc.dk) + (tc.hv * tc.hh * tc.dv);
    ir::Builder b;
    const auto conv = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({ch, tc.rows})));
    const auto gate = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, tc.hv, tc.rows})));
    const auto beta = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, tc.hv * tc.hh, tc.rows})));
    const auto state = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({tc.dk, tc.dv, tc.hv})));
    const auto out = b.Fused(ir::FusedKind::kGdpRecurrenceF32, std::array{conv, gate, beta, state},
                             ir::GdpRecurrenceParams{.k_heads = tc.hk,
                                                     .v_heads = tc.hv,
                                                     .k_head_dim = tc.dk,
                                                     .v_head_dim = tc.dv,
                                                     .householder = tc.hh,
                                                     .grouped = tc.grouped ? 1U : 0U})[0];
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    std::mt19937 rng(99 + tc.rows + (tc.dk * 13) + tc.dv + (tc.grouped ? 1000 : 0));
    std::uniform_real_distribution<float> dist(-0.3F, 0.3F);
    std::vector<float> h_conv(ch * tc.rows), h_gate(tc.hv * tc.rows),
        h_beta(tc.hv * tc.hh * tc.rows), h_state(tc.dk * tc.dv * tc.hv);
    for (auto& x : h_conv) x = dist(rng);
    for (auto& x : h_gate) x = -0.05F - std::fabs(dist(rng));
    for (auto& x : h_beta) x = 1.0F / (1.0F + std::exp(-dist(rng)));
    for (auto& x : h_state) x = dist(rng) * 0.1F;

    auto ref = kernels::reference::Executor::Create(*graph);
    ASSERT_TRUE(ref.has_value()) << ref.error().detail;
    ASSERT_TRUE(ref->BindValues(conv, h_conv).has_value());
    ASSERT_TRUE(ref->BindValues(gate, h_gate).has_value());
    ASSERT_TRUE(ref->BindValues(beta, h_beta).has_value());
    ASSERT_TRUE(ref->BindValues(state, h_state).has_value());
    ASSERT_TRUE(ref->Run().has_value());
    const auto ref_out = ref->Values(out);
    ASSERT_TRUE(ref_out.has_value()) << ref_out.error().detail;

    const auto got = RunLoweredGdpGraph(*graph, h_conv, h_gate, h_beta, h_state, conv, gate, beta,
                                        state, out, tc.rows);
    ASSERT_EQ(got.size(), ref_out->size());
    float max_err = 0.0F;
    for (std::size_t i = 0; i < got.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got[i])) << "non-finite GDP output at " << i;
      max_err = std::max(max_err, std::fabs(got[i] - (*ref_out)[i]));
    }
    EXPECT_LT(max_err, 1e-4F) << "dk=" << tc.dk << " dv=" << tc.dv << " grouped=" << tc.grouped
                              << " rows=" << tc.rows;
  }
}

TEST(NemoChonkD4Gpu, GdpRecurrenceOddDvBitExactUnalignedReplay) {
  // Odd dv*hv = 63 means a packed output buffer `[attn_out | next_state]` for
  // M=1 places `next_state` at offset 63 floats (252 B, NOT 16B-aligned), while
  // Verify(4) places `next_state` at offset 4*63 = 252 floats (1008 B, 16B-aligned!).
  // Both paths MUST execute the identical warp-shuffle reduction order so
  // ReplaySSM matches bit-for-bit.
  constexpr std::uint32_t kHk = 1;
  constexpr std::uint32_t kHv = 1;
  constexpr std::uint32_t kDk = 128;
  constexpr std::uint32_t kDv = 63;
  constexpr std::uint32_t kHh = 3;
  constexpr std::uint32_t kRows = 4;
  constexpr std::uint32_t kCh = (kHk * (1U + kHh) * kDk) + (kHv * kHh * kDv);
  constexpr std::size_t kStateElems = std::size_t{kDk} * kDv * kHv;

  std::mt19937 rng(63128);
  std::uniform_real_distribution<float> dist(-0.25F, 0.25F);
  std::vector<float> h_conv(kCh * kRows), h_gate(kHv * kRows), h_beta(kHv * kHh * kRows),
      h_state(kStateElems);
  for (auto& x : h_conv) x = dist(rng);
  for (auto& x : h_gate) x = -0.04F - std::fabs(dist(rng));
  for (auto& x : h_beta) x = 1.0F / (1.0F + std::exp(-dist(rng)));
  for (auto& x : h_state) x = dist(rng) * 0.1F;

  const GdpGeometry geom{.k_heads = kHk,
                         .v_heads = kHv,
                         .k_head_dim = kDk,
                         .v_head_dim = kDv,
                         .householder = kHh,
                         .grouped = true};
  DevBuf<float> d_conv(h_conv), d_gate(h_gate), d_beta(h_beta), d_s0(h_state);

  // Verify(4): out_state offset = 4 * 63 * 4 = 1008 B (16B-aligned).
  DevBuf<float> d_verify((kDv * kHv * kRows) + kStateElems);
  ASSERT_EQ((reinterpret_cast<std::uintptr_t>(d_verify.ptr + (kDv * kHv * kRows)) % 16U), 0U);
  ASSERT_EQ(LaunchGdpRecurrenceF32(d_conv.ptr, d_gate.ptr, d_beta.ptr, d_s0.ptr, d_verify.ptr,
                                   d_verify.ptr + (kDv * kHv * kRows), geom, kRows, kRows, false,
                                   nullptr),
            cudaSuccess);

  // Sequential M=1 with packed output buffers: out_state offset = 63 * 4 = 252 B (unaligned!).
  std::vector<DevBuf<float>> step_bufs;
  step_bufs.reserve(kRows);
  for (std::uint32_t t = 0; t < kRows; ++t) {
    step_bufs.emplace_back((kDv * kHv) + kStateElems);
  }
  const float* cur_state = d_s0.ptr;
  for (std::uint32_t t = 0; t < kRows; ++t) {
    float* out_attn = step_bufs[t].ptr;
    float* out_state = step_bufs[t].ptr + (kDv * kHv);
    ASSERT_NE((reinterpret_cast<std::uintptr_t>(out_state) % 16U), 0U);
    ASSERT_EQ(LaunchGdpRecurrenceF32(d_conv.ptr + (std::size_t{t} * kCh),
                                     d_gate.ptr + (std::size_t{t} * kHv),
                                     d_beta.ptr + (std::size_t{t} * kHv * kHh), cur_state, out_attn,
                                     out_state, geom, 1, 1, false, nullptr),
              cudaSuccess);
    cur_state = out_state;
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const auto v_host = d_verify.ToHost();
  for (float x : v_host) ASSERT_TRUE(std::isfinite(x));
  for (std::uint32_t t = 0; t < kRows; ++t) {
    const auto s_host = step_bufs[t].ToHost();
    ASSERT_EQ(std::memcmp(s_host.data(), v_host.data() + (std::size_t{t} * kDv * kHv),
                          std::size_t{kDv} * kHv * sizeof(float)),
              0)
        << "attn_out bit mismatch at step " << t;
  }
  const auto final_m1 = step_bufs.back().ToHost();
  ASSERT_EQ(std::memcmp(final_m1.data() + (kDv * kHv), v_host.data() + (kDv * kHv * kRows),
                        kStateElems * sizeof(float)),
            0)
      << "next_state bit mismatch between aligned Verify(4) and unaligned M=1";
}

// Lowered GPU test of `attention.dsa` with `kv_encoding="bf16"` +
// `fp8_indexer=true` crossing 2048 cells (`read_cells = 2304, top_k = 2048`),
// exercising `DsaEmit` + `SelectedMask` + `RunDsaIndexerSelectFp8` end-to-end
// with non-zero distinctive historical KV & indexer cells verified against an
// independent CPU FP32 reference.
TEST(NemoChonkD4Gpu, LoweredDsaBf16KvFp8IndexerCrossing2048) {
  namespace co = llmp::components;
  namespace tc_ns = llmp::components::test_catalog;
  namespace tg_ns = llmp::components::test_gpu;
  namespace kg = llmp::kernels::ggml;
  namespace kn = llmp::kernels;
  namespace pl = llmp::planner;
  namespace ex = llmp::execution;

  auto& env = tg_ns::CatalogGpuEnvironment::Instance();
  tg_ns::DeviceBufferScope mem{env.execution(), env.stream(), {}};

  constexpr std::uint64_t kWidth = 128;
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kHeadDim = 128;
  constexpr std::uint64_t kIdxHeads = 2;
  constexpr std::uint64_t kIdxDim = 128;
  constexpr std::uint64_t kTopK = 2048;
  constexpr std::uint64_t kCapacity = 2304;
  constexpr std::uint64_t kPast = 2050;
  constexpr std::uint64_t kRows = 2;  // positions 2050, 2051 -> read_cells = 2304 > 2048

  spec::ComponentRef ref{
      .kind = "attention.dsa",
      .version = 1,
      .params =
          {
              tc_ns::P("eps", tc_ns::R(1e-5)),
              tc_ns::P("fp8_indexer", tc_ns::B(true)),
              tc_ns::P("head_dim", tc_ns::I(kHeadDim)),
              tc_ns::P("heads", tc_ns::I(kHeads)),
              tc_ns::P("index_dim", tc_ns::I(kIdxDim)),
              tc_ns::P("indexer_eps", tc_ns::R(1e-6)),
              tc_ns::P("indexer_heads", tc_ns::I(kIdxHeads)),
              tc_ns::P("kv_encoding", tc_ns::N("bf16")),
              tc_ns::P("kv_heads", tc_ns::I(1)),
              tc_ns::P("sharing", tc_ns::N("full")),
              tc_ns::P("top_k", tc_ns::I(kTopK)),
          },
  };
  co::StageFacts stage{.width = kWidth, .context = 4096};
  auto in = co::MakeInstance(ref, stage, co::Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();

  std::vector<format::TensorFormat> formats;
  formats.reserve(shapes->size());
  for (const auto& s : *shapes) {
    format::Shape sh{.ne = s.ne, .rank = s.rank};
    formats.push_back(ir::Dense(Encoding::kF32, sh));
  }
  const std::vector<std::uint64_t> cells{kCapacity, kCapacity, kCapacity};
  pl::StepShape shape{};
  shape.phase = pl::Phase::kPrefill;
  shape.read_align = 256;
  shape.segments.push_back(tc_ns::Seg(0, kRows, kPast, 2304, kRows));
  auto graph = co::BuildComponent(*in, shape, formats, cells, {});
  ASSERT_TRUE(graph.has_value()) << graph.error();

  co::StepGraph& step = graph->step;
  std::vector<ir::TensorId> staged;
  for (co::StepInput& input : step.inputs) {
    if (input.kind == co::InputKind::kStream || input.kind == co::InputKind::kResidual ||
        input.kind == co::InputKind::kCarry || input.kind == co::InputKind::kSide) {
      input.kind = co::InputKind::kFeatures;
    }
    if (input.kind != co::InputKind::kCellPositions || input.values) {
      staged.push_back(input.tensor);
    }
  }

  std::mt19937 rng(2048);
  std::uniform_real_distribution<float> dist(-0.6F, 0.6F);
  std::map<std::pair<ir::WeightRef, format::PartRole>, std::uint64_t> weight_addrs;
  std::map<std::string_view, std::vector<float>> weight_host;
  for (const auto& w : step.weights) {
    const auto& desc = step.graph.tensor(w.tensor);
    std::uint64_t elems = 1;
    for (std::uint8_t d = 0; d < desc.format.shape.rank; ++d) elems *= desc.format.shape.ne[d];
    const std::uint64_t nbytes = elems * sizeof(float);
    std::vector<float> host(elems);
    for (auto& v : host) v = dist(rng);
    const std::uint64_t addr = mem.Allocate(nbytes);
    mem.Upload(addr, std::as_bytes(std::span<const float>(host)));
    weight_addrs[{w.ref, format::PartRole::kData}] = addr;
    if (!w.parts.empty()) weight_host[w.parts.front().first] = std::move(host);
  }

  // Populate distinctive non-zero historical BF16 K/V cells (state 0, 1) and
  // FP8 indexer K cells (state 2) for positions [0, kPast).
  std::vector<float> hist_k(kCapacity * kHeadDim, 0.0F);
  std::vector<float> hist_v(kCapacity * kHeadDim, 0.0F);
  std::vector<std::uint8_t> hist_idx(kCapacity * (kIdxDim + 4), 0U);
  std::vector<std::uint16_t> hist_k_bf16(kCapacity * kHeadDim, 0U);
  std::vector<std::uint16_t> hist_v_bf16(kCapacity * kHeadDim, 0U);
  std::uniform_real_distribution<float> kv_dist(-0.5F, 0.5F);
  for (std::uint64_t c = 0; c < kPast; ++c) {
    const bool needle = (c == 7 || c == 42 || c == 1337);
    const float mag = needle ? 2.5F : 0.25F;
    float idx_amax = 0.0F;
    std::vector<float> raw_idx(kIdxDim);
    for (std::uint64_t d = 0; d < kHeadDim; ++d) {
      const float kv = needle ? ((d == (c % kHeadDim)) ? mag : 0.1F) : kv_dist(rng) * mag;
      const float vv = needle ? (1.0F + static_cast<float>(d % 7) * 0.1F) : kv_dist(rng) * 0.4F;
      hist_k_bf16[(c * kHeadDim) + d] = FloatToBf16Bits(kv);
      hist_v_bf16[(c * kHeadDim) + d] = FloatToBf16Bits(vv);
      hist_k[(c * kHeadDim) + d] = Bf16BitsToFloat(hist_k_bf16[(c * kHeadDim) + d]);
      hist_v[(c * kHeadDim) + d] = Bf16BitsToFloat(hist_v_bf16[(c * kHeadDim) + d]);
    }
    for (std::uint64_t d = 0; d < kIdxDim; ++d) {
      const float val = needle ? (mag * ((d % 2 == 0) ? 1.0F : 0.5F)) : (kv_dist(rng) * 0.2F);
      raw_idx[d] = val;
      idx_amax = std::max(idx_amax, std::fabs(val));
    }
    const float s = Ue8m0Scale(idx_amax);
    const float inv = 1.0F / s;
    std::uint8_t* cell_ptr = hist_idx.data() + (c * (kIdxDim + 4));
    for (std::uint64_t d = 0; d < kIdxDim; ++d) {
      const float clamped = std::min(std::max(raw_idx[d] * inv, -448.0F), 448.0F);
      const auto code =
          static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
      cell_ptr[d] = code;
    }
    std::memcpy(cell_ptr + kIdxDim, &s, sizeof(float));
  }

  std::map<ir::StateRef, std::pair<std::uint64_t, std::uint64_t>> state_addrs;
  ASSERT_EQ(step.state.size(), 3U);
  for (std::size_t si = 0; si < step.state.size(); ++si) {
    const auto& st = step.state[si];
    const auto& desc = step.graph.tensor(st.tensor);
    const auto parts = format::PartsOf(desc.format);
    ASSERT_TRUE(parts.has_value()) << static_cast<int>(parts.error());
    const std::uint64_t nbytes = parts->parts().front().bytes;
    ASSERT_GT(nbytes, 0ULL);
    const std::uint64_t addr = mem.Allocate(nbytes);
    if (si == 0) {
      ASSERT_EQ(nbytes, hist_k_bf16.size() * sizeof(std::uint16_t));
      mem.Upload(addr, std::as_bytes(std::span<const std::uint16_t>(hist_k_bf16)));
    } else if (si == 1) {
      ASSERT_EQ(nbytes, hist_v_bf16.size() * sizeof(std::uint16_t));
      mem.Upload(addr, std::as_bytes(std::span<const std::uint16_t>(hist_v_bf16)));
    } else {
      ASSERT_EQ(nbytes, hist_idx.size());
      mem.Upload(addr, std::as_bytes(std::span<const std::uint8_t>(hist_idx)));
    }
    state_addrs[st.ref] = {addr, nbytes};
  }

  const ex::Registry& registry = env.registry();
  const auto facts = QueryDeviceFacts(env.launch());
  auto plan = pl::Plan(step.graph.Clone(), registry, facts, pl::Policy{},
                       {.staged = staged,
                        .written = kg::WrittenBytes,
                        .within = kg::WithinRoot,
                        .shape = &shape,
                        .activation_alignment = 256,
                        .alignment_staged = staged});
  ASSERT_TRUE(plan.has_value()) << plan.error().detail;

  kn::Addresses measure_addrs;
  measure_addrs.weight = [&](const ir::WeightRef& wref, format::PartRole role) -> std::uint64_t {
    const auto it = weight_addrs.find({wref, role});
    return it != weight_addrs.end() ? it->second : 0;
  };
  measure_addrs.state = [&](const ir::StateRef& sref) -> std::uint64_t {
    const auto it = state_addrs.find(sref);
    return it != state_addrs.end() ? it->second.first : 0;
  };
  measure_addrs.activation_alignment = 256;
  measure_addrs.state_alignment = [](const ir::StateRef&) { return 256ULL; };
  measure_addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };

  const auto choices = kg::DeviceChoicesOf(env.launch());
  auto measured =
      kg::LowerStep({*plan, step, shape, measure_addrs, static_cast<std::uint32_t>(stage.context)},
                    registry, choices, {});
  ASSERT_TRUE(measured.has_value()) << measured.error().detail;

  const std::uint64_t act_bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  const std::uint64_t act_base = mem.Allocate(act_bytes);
  kn::Addresses bound_addrs = measure_addrs;
  bound_addrs.activations = act_base;
  bound_addrs.activation_bytes = act_bytes;

  auto lowered =
      kg::LowerStep({*plan, step, shape, bound_addrs, static_cast<std::uint32_t>(stage.context)},
                    registry, choices, {});
  ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;

  bool saw_idx_sel = false;
  bool saw_sel_mask = false;
  for (const auto& op : lowered->plan.steps) {
    if (op.implementation == kg::kDsaIndexerSelectFp8Name) saw_idx_sel = true;
    if (op.implementation == "llmp.selected_mask") saw_sel_mask = true;
  }
  EXPECT_TRUE(saw_idx_sel) << "missing llmp.dsa.indexer_select_fp8 in lowered plan";
  EXPECT_TRUE(saw_sel_mask) << "missing llmp.selected_mask in lowered plan";

  std::vector<float> stream_host(kWidth * kRows, 0.0F);
  for (const kn::InputSlot& slot : lowered->inputs) {
    ASSERT_NE(slot.device_address, 0ULL);
    if (slot.kind == kn::InputKind::kFeatures) {
      std::vector<float> host(slot.bytes / sizeof(float));
      for (auto& v : host) v = dist(rng);
      if (host.size() == stream_host.size()) stream_host = host;
      mem.Upload(slot.device_address, std::as_bytes(std::span(host)));
    } else if (slot.kind == kn::InputKind::kPositions) {
      std::vector<std::int32_t> pos(slot.bytes / sizeof(std::int32_t));
      for (std::size_t i = 0; i < pos.size(); ++i) pos[i] = static_cast<std::int32_t>(kPast + i);
      mem.Upload(slot.device_address, std::as_bytes(std::span(pos)));
    } else if (slot.kind == kn::InputKind::kStoreCells) {
      std::vector<std::int64_t> cell_ids(slot.bytes / sizeof(std::int64_t));
      for (std::size_t i = 0; i < cell_ids.size(); ++i)
        cell_ids[i] = static_cast<std::int64_t>(kPast + i);
      mem.Upload(slot.device_address, std::as_bytes(std::span(cell_ids)));
    } else if (slot.kind == kn::InputKind::kCellPositions) {
      std::vector<std::int32_t> cell_pos(slot.bytes / sizeof(std::int32_t));
      for (std::size_t i = 0; i < cell_pos.size(); ++i) {
        cell_pos[i] = i < kPast + kRows ? static_cast<std::int32_t>(i) : -1;
      }
      mem.Upload(slot.device_address, std::as_bytes(std::span(cell_pos)));
    } else if (slot.kind == kn::InputKind::kMask) {
      const std::size_t n = slot.bytes / sizeof(std::uint16_t);
      const std::uint64_t cols = 2304;
      const std::uint64_t mrows = cols > 0 ? n / cols : 0;
      std::vector<std::uint16_t> mask(n, __half_as_ushort(__float2half(-INFINITY)));
      for (std::uint64_t r = 0; r < mrows; ++r) {
        const std::uint64_t max_pos = kPast + r;
        for (std::uint64_t c = 0; c < cols; ++c) {
          if (c <= max_pos && r < kRows) {
            mask[(r * cols) + c] = 0U;
          }
        }
      }
      mem.Upload(slot.device_address, std::as_bytes(std::span(mask)));
    } else if (slot.kind == kn::InputKind::kMaskF32) {
      const std::size_t n = slot.bytes / sizeof(float);
      const std::uint64_t cols = 2304;
      const std::uint64_t mrows = cols > 0 ? n / cols : 0;
      std::vector<float> mask(n, -std::numeric_limits<float>::infinity());
      for (std::uint64_t r = 0; r < mrows; ++r) {
        const std::uint64_t max_pos = kPast + r;
        for (std::uint64_t c = 0; c < cols; ++c) {
          if (c <= max_pos && r < kRows) {
            mask[(r * cols) + c] = 0.0F;
          }
        }
      }
      mem.Upload(slot.device_address, std::as_bytes(std::span(mask)));
    } else {
      std::vector<std::byte> zeros(slot.bytes);
      mem.Upload(slot.device_address, zeros);
    }
  }

  auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
  ASSERT_TRUE(bound.has_value()) << bound.error().detail;
  auto ran = bound->Run(env.launch());
  ASSERT_TRUE(ran.has_value()) << ran.error().detail;
  env.Finish();

  const ir::TensorId out_id = graph->stream_out;
  ASSERT_TRUE(out_id.valid());
  const ggml_tensor* gt = nullptr;
  const auto& outs = step.graph.outputs();
  for (std::size_t i = 0; i < outs.size(); ++i) {
    if (outs[i] == out_id) gt = lowered->keep.at(i);
  }
  ASSERT_NE(gt, nullptr);
  const std::vector<float> out_host = mem.ReadTensorValues(gt);
  ASSERT_EQ(out_host.size(), kWidth * kRows);

  // Verify the newly stored KV cells at [kPast, kPast + kRows) match non-zero
  // written BF16 values (confirming stores fired before attention), and check
  // outputs against the CPU reference executor over the exact same graph with
  // populated historical cells, using finite and non-trivial norm assertions.
  std::vector<std::uint16_t> k_after(kCapacity * kHeadDim);
  std::vector<std::uint16_t> v_after(kCapacity * kHeadDim);
  ASSERT_EQ(cudaMemcpy(k_after.data(),
                       reinterpret_cast<const void*>(state_addrs[step.state[0].ref].first),
                       k_after.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(v_after.data(),
                       reinterpret_cast<const void*>(state_addrs[step.state[1].ref].first),
                       v_after.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  float k_new_norm = 0.0F;
  for (std::uint64_t r = 0; r < kRows; ++r) {
    for (std::uint64_t d = 0; d < kHeadDim; ++d) {
      const float kv = Bf16BitsToFloat(k_after[((kPast + r) * kHeadDim) + d]);
      k_new_norm += kv * kv;
    }
  }
  EXPECT_GT(k_new_norm, 1e-4F) << "new KV rows were not written into state[0]";

  // Independent CPU FP32 sparse attention reference over the exact historical
  // cache + freshly stored current rows (matching `bf16` KV + `fp8_indexer`).
  std::vector<std::uint8_t> idx_after(kCapacity * (kIdxDim + 4));
  ASSERT_EQ(cudaMemcpy(idx_after.data(),
                       reinterpret_cast<const void*>(state_addrs[step.state[2].ref].first),
                       idx_after.size(), cudaMemcpyDeviceToHost),
            cudaSuccess);
  auto matvec = [](const std::vector<float>& w, std::size_t out_n, std::size_t in_n,
                   const float* x) {
    std::vector<float> y(out_n, 0.0F);
    for (std::size_t o = 0; o < out_n; ++o) {
      float acc = 0.0F;
      for (std::size_t i = 0; i < in_n; ++i) acc += w[(o * in_n) + i] * x[i];
      y[o] = acc;
    }
    return y;
  };
  auto rms_norm = [](const std::vector<float>& x, const std::vector<float>& g, float eps) {
    float ss = 0.0F;
    for (float v : x) ss += v * v;
    const float inv = 1.0F / std::sqrt((ss / static_cast<float>(x.size())) + eps);
    std::vector<float> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * g[i];
    return y;
  };
  auto layer_norm = [](const std::vector<float>& x, const std::vector<float>& g,
                       const std::vector<float>& b, float eps) {
    float mean = 0.0F;
    for (float v : x) mean += v;
    mean /= static_cast<float>(x.size());
    float var = 0.0F;
    for (float v : x) var += (v - mean) * (v - mean);
    const float inv = 1.0F / std::sqrt((var / static_cast<float>(x.size())) + eps);
    std::vector<float> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = ((x[i] - mean) * inv * g[i]) + b[i];
    return y;
  };

  // Role lookup matching `attention.dsa` `kDsaRoles`:
  std::map<std::string_view, const std::vector<float>*> role_w;
  for (std::size_t i = 0; i < step.weights.size(); ++i) {
    const auto r = step.weights[i].ref.role;
    if (r < in->def->roles.size()) {
      role_w[in->def->roles[r].name] = &weight_host.at(step.weights[i].parts.front().first);
    }
  }
  const auto* w_q = role_w.contains("q") ? role_w["q"] : nullptr;
  const auto* w_o = role_w.contains("output") ? role_w["output"] : nullptr;
  const auto* w_iq = role_w.contains("idx_q_b") ? role_w["idx_q_b"] : nullptr;
  const auto* w_iq_g = role_w.contains("idx_q_norm_w") ? role_w["idx_q_norm_w"] : nullptr;
  const auto* w_iq_b = role_w.contains("idx_q_norm_b") ? role_w["idx_q_norm_b"] : nullptr;
  const auto* w_iw = role_w.contains("idx_w") ? role_w["idx_w"] : nullptr;
  ASSERT_NE(w_q, nullptr);
  ASSERT_NE(w_o, nullptr);
  ASSERT_NE(w_iq, nullptr);
  ASSERT_NE(w_iq_g, nullptr);
  ASSERT_NE(w_iq_b, nullptr);
  ASSERT_NE(w_iw, nullptr);
  const auto* w_norm = role_w.contains("input_norm") ? role_w["input_norm"] : nullptr;

  float out_norm = 0.0F;
  for (std::size_t i = 0; i < out_host.size(); ++i) {
    ASSERT_TRUE(std::isfinite(out_host[i])) << "non-finite output at index " << i;
    out_norm += out_host[i] * out_host[i];
  }
  EXPECT_GT(out_norm, 1e-6F) << "DSA attention output is unexpectedly zero";

  {
    // Decode indexer cache post-store so reference scores match GPU exact FP8 bytes.
    std::vector<float> idx_deq(kCapacity * kIdxDim, 0.0F);
    for (std::uint64_t c = 0; c < kPast + kRows; ++c) {
      const std::uint8_t* ptr = idx_after.data() + (c * (kIdxDim + 4));
      float s = 0.0F;
      std::memcpy(&s, ptr + kIdxDim, sizeof(float));
      for (std::uint64_t d = 0; d < kIdxDim; ++d) {
        const __half_raw hr = __nv_cvt_fp8_to_halfraw(ptr[d], __NV_E4M3);
        __half h;
        std::memcpy(&h, &hr, sizeof(h));
        idx_deq[(c * kIdxDim) + d] = __half2float(h) * s;
      }
    }
    const float inv_sqrt_idim = 1.0F / std::sqrt(static_cast<float>(kIdxDim * kIdxHeads));
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
    float max_err = 0.0F;
    for (std::uint64_t r = 0; r < kRows; ++r) {
      const std::uint64_t max_pos = kPast + r;
      std::vector<float> s_row(stream_host.begin() + static_cast<std::ptrdiff_t>(r * kWidth),
                               stream_host.begin() + static_cast<std::ptrdiff_t>((r + 1) * kWidth));
      const std::vector<float> x = w_norm != nullptr ? rms_norm(s_row, *w_norm, 1e-5F) : s_row;
      const std::vector<float> x_ln = layer_norm(x, *w_iq_g, *w_iq_b, 1e-6F);
      const std::vector<float> iq_raw = matvec(*w_iq, kIdxDim * kIdxHeads, kWidth, x_ln.data());
      const std::vector<float> iw = matvec(*w_iw, kIdxHeads, kWidth, x.data());
      // Quantize iq identically via UE8M0 E4M3.
      std::vector<float> iq_deq(kIdxDim * kIdxHeads, 0.0F);
      std::vector<float> q_scales(kIdxHeads, 1.0F);
      for (std::uint64_t h = 0; h < kIdxHeads; ++h) {
        float amax = 0.0F;
        for (std::uint64_t d = 0; d < kIdxDim; ++d)
          amax = std::max(amax, std::fabs(iq_raw[(h * kIdxDim) + d]));
        const float qs = Ue8m0Scale(amax);
        q_scales[h] = qs;
        for (std::uint64_t d = 0; d < kIdxDim; ++d) {
          const float c = std::min(std::max(iq_raw[(h * kIdxDim) + d] / qs, -448.0F), 448.0F);
          const auto code =
              static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3));
          const __half_raw hr = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
          __half hh;
          std::memcpy(&hh, &hr, sizeof(hh));
          iq_deq[(h * kIdxDim) + d] = __half2float(hh) * qs;
        }
      }
      std::vector<std::pair<float, std::uint64_t>> scored;
      scored.reserve(max_pos + 1);
      for (std::uint64_t c = 0; c <= max_pos; ++c) {
        float tot = 0.0F;
        for (std::uint64_t h = 0; h < kIdxHeads; ++h) {
          float dot = 0.0F;
          for (std::uint64_t d = 0; d < kIdxDim; ++d)
            dot += iq_deq[(h * kIdxDim) + d] * idx_deq[(c * kIdxDim) + d];
          tot += iw[h] * inv_sqrt_idim * std::max(0.0F, dot);
        }
        scored.emplace_back(tot, c);
      }
      std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
      });
      if (scored.size() > kTopK) scored.resize(kTopK);

      const std::vector<float> q = matvec(*w_q, kHeads * kHeadDim, kWidth, x.data());
      std::vector<float> att(kHeads * kHeadDim, 0.0F);
      std::vector<float> att_uniform(kHeads * kHeadDim, 0.0F);
      for (std::uint64_t h = 0; h < kHeads; ++h) {
        float m = -1e30F;
        std::vector<float> logits(scored.size());
        for (std::size_t idx = 0; idx < scored.size(); ++idx) {
          const std::uint64_t c = scored[idx].second;
          float dot = 0.0F;
          for (std::uint64_t d = 0; d < kHeadDim; ++d)
            dot += q[(h * kHeadDim) + d] * Bf16BitsToFloat(k_after[(c * kHeadDim) + d]);
          logits[idx] = dot * attn_scale;
          m = std::max(m, logits[idx]);
        }
        float den = 0.0F;
        for (float& l : logits) {
          l = std::exp(l - m);
          den += l;
        }
        const float u_p = 1.0F / static_cast<float>(scored.size());
        for (std::size_t idx = 0; idx < scored.size(); ++idx) {
          const std::uint64_t c = scored[idx].second;
          const float p = logits[idx] / den;
          for (std::uint64_t d = 0; d < kHeadDim; ++d) {
            const float vv = Bf16BitsToFloat(v_after[(c * kHeadDim) + d]);
            att[(h * kHeadDim) + d] += p * vv;
            att_uniform[(h * kHeadDim) + d] += u_p * vv;
          }
        }
      }
      const std::vector<float> y = matvec(*w_o, kWidth, kHeads * kHeadDim, att.data());
      const std::vector<float> y_uniform =
          matvec(*w_o, kWidth, kHeads * kHeadDim, att_uniform.data());
      float uniform_err = 0.0F;
      for (std::uint64_t i = 0; i < kWidth; ++i) {
        ASSERT_TRUE(std::isfinite(out_host[(r * kWidth) + i]));
        max_err = std::max(max_err, std::fabs(out_host[(r * kWidth) + i] - y[i]));
        uniform_err = std::max(uniform_err, std::fabs(out_host[(r * kWidth) + i] - y_uniform[i]));
      }
      EXPECT_GT(uniform_err, 5e-4F) << "softmax Q*K sensitivity too small to distinguish uniform";
    }
    EXPECT_LT(max_err, 5e-5F) << "DSA GPU output diverged from independent FP32 reference";
  }
}

TEST(NemoChonkD4Gpu, LoweredClampedRelu2AndWideResidualMatchCpuFp64Reference) {
  namespace co = llmp::components;
  namespace tg_ns = llmp::components::test_gpu;
  namespace kg = llmp::kernels::ggml;
  namespace kn = llmp::kernels;
  namespace pl = llmp::planner;
  namespace ex = llmp::execution;

  auto& env = tg_ns::CatalogGpuEnvironment::Instance();
  const ex::Registry& registry = env.registry();
  const auto facts = QueryDeviceFacts(env.launch());
  const auto choices = kg::DeviceChoicesOf(env.launch());

  auto run_graph = [&](const ir::Graph& graph,
                       const std::vector<std::pair<ir::TensorId, std::vector<float>>>& inputs,
                       std::uint32_t rows, std::string_view expected_pattern,
                       std::string_view expected_impl) -> std::vector<std::vector<float>> {
    tg_ns::DeviceBufferScope mem{env.execution(), env.stream(), {}};
    auto cloned = graph.Clone();
    EXPECT_TRUE(cloned.has_value()) << cloned.error().detail;
    co::StepGraph step{
        .graph = std::move(*cloned),
        .inputs = {},
        .weights = {},
        .state = {},
        .logits = {},
        .greedy = {},
        .sampled = {},
        .features = {},
        .confidence = {},
        .hidden = {},
        .saves = {},
        .owner_products = {},
    };
    std::vector<ir::TensorId> staged;
    for (const auto& [tid, _] : inputs) {
      step.inputs.push_back({.tensor = tid, .kind = co::InputKind::kFeatures});
      staged.push_back(tid);
    }
    pl::StepShape shape{};
    shape.phase = rows > 1 ? pl::Phase::kPrefill : pl::Phase::kDecode;
    shape.read_align = 256;
    shape.segments.push_back({.slot = 0,
                              .rows = rows,
                              .past = 0,
                              .read_cells = 0,
                              .outputs = rows,
                              .group = 0,
                              .want_head = false,
                              .greedy = false});

    auto plan = pl::Plan(step.graph.Clone(), registry, facts, pl::Policy{},
                         {.staged = staged,
                          .written = kg::WrittenBytes,
                          .within = kg::WithinRoot,
                          .shape = &shape,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    EXPECT_TRUE(plan.has_value()) << plan.error().detail;
    if (!expected_pattern.empty()) {
      const bool saw_pat = std::ranges::any_of(
          plan->applied, [&](const auto& a) { return a.pattern == expected_pattern; });
      EXPECT_TRUE(saw_pat) << "missing planner pattern " << expected_pattern;
    }

    kn::Addresses measure_addrs;
    measure_addrs.activation_alignment = 256;
    measure_addrs.state_alignment = [](const ir::StateRef&) { return 256ULL; };
    measure_addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };
    auto measured = kg::LowerStep({*plan, step, shape, measure_addrs, 0}, registry, choices, {});
    EXPECT_TRUE(measured.has_value()) << measured.error().detail;

    const std::uint64_t act_bytes =
        std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
    kn::Addresses bound_addrs = measure_addrs;
    bound_addrs.activations = mem.Allocate(act_bytes);
    bound_addrs.activation_bytes = act_bytes;
    auto lowered = kg::LowerStep({*plan, step, shape, bound_addrs, 0}, registry, choices, {});
    EXPECT_TRUE(lowered.has_value()) << lowered.error().detail;

    if (!expected_impl.empty()) {
      const bool saw_impl = std::ranges::any_of(
          lowered->plan.steps, [&](const auto& s) { return s.implementation == expected_impl; });
      EXPECT_TRUE(saw_impl) << "missing lowered implementation " << expected_impl;
    }

    for (const kn::InputSlot& slot : lowered->inputs) {
      for (const auto& [tid, payload] : inputs) {
        if (slot.tensor == tid) {
          mem.Upload(slot.device_address, std::as_bytes(std::span(payload)));
        }
      }
    }
    auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
    EXPECT_TRUE(bound.has_value()) << bound.error().detail;
    auto ran = bound->Run(env.launch());
    EXPECT_TRUE(ran.has_value()) << ran.error().detail;
    env.Finish();

    std::vector<std::vector<float>> results;
    for (std::size_t i = 0; i < step.graph.outputs().size(); ++i) {
      results.push_back(mem.ReadTensorValues(lowered->keep.at(i)));
    }
    return results;
  };

  // 1. Primitive 7-node clamped_relu2 chain fused by planner into llmp.clamped_relu2
  //    and verified against FP64 CPU reference.
  {
    constexpr std::uint32_t kCols = 256;
    constexpr std::uint32_t kRows = 7;
    constexpr float kClamp = 16.0F;
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kCols, kRows})));
    auto u = b.Scale(x, 1.0F / kClamp);
    u = b.Unary(u, ir::UnaryFn::kTanh);
    u = b.Scale(u, kClamp);
    u = b.Convert(b.Convert(u, Encoding::kBF16), Encoding::kF32);
    const auto r = b.Unary(u, ir::UnaryFn::kRelu);
    const auto y = b.Mul(r, r);
    b.Output(y);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    std::mt19937 rng(20261223);
    std::uniform_real_distribution<float> dist(-40.0F, 40.0F);
    std::vector<float> h_x(kCols * kRows);
    for (auto& v : h_x) v = dist(rng);
    h_x[0] = -0.0F;
    h_x[1] = 0.0F;
    h_x[2] = 16.0F;
    h_x[3] = 1000.0F;

    const auto outs = run_graph(*graph, {{x, h_x}}, kRows, "clamped_relu2", kg::kClampedRelu2Name);
    ASSERT_EQ(outs.size(), 1U);
    ASSERT_EQ(outs[0].size(), h_x.size());
    for (std::size_t i = 0; i < h_x.size(); ++i) {
      const double clamped_d =
          static_cast<double>(kClamp) * std::tanh(static_cast<double>(h_x[i]) / kClamp);
      const double rounded_d =
          static_cast<double>(Bf16BitsToFloat(FloatToBf16Bits(static_cast<float>(clamped_d))));
      const double rel_d = std::max(0.0, rounded_d);
      const double want = rel_d * rel_d;
      EXPECT_NEAR(static_cast<double>(outs[0][i]), want, 1e-4) << "at index " << i;
    }
  }

  // 2. Dual-output kWideReadNorm + kWideWrite lowered end-to-end and verified
  //    against independent FP64 CPU reference.
  {
    constexpr std::uint32_t kW = 128;
    constexpr std::uint32_t kS = 3;
    constexpr std::uint32_t kR = 5;
    constexpr float kEps = 1e-5F;
    constexpr float kMaxForget = 0.1F;

    ir::Builder b;
    const auto res = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kS, kR})));
    const auto rl = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kS})));
    const auto nw = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})));
    const auto srl = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kS})));
    const auto snw = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})));
    const auto wl = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kS})));
    const auto retl = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kS})));
    const auto read_outs = b.Fused(ir::FusedKind::kWideReadNorm, std::array{res, rl, nw, srl, snw},
                                   ir::WideReadNormParams{.eps = kEps, .dual = 1});
    const auto written1 =
        b.Fused(ir::FusedKind::kWideWrite, std::array{res, read_outs[0], wl, retl},
                ir::WideWriteParams{.max_forget = kMaxForget})[0];
    // Chain a second kWideReadNorm + kWideWrite on intermediate activation `written1`
    // (not a graph output) so WithinRoot exercises in-place buffer aliasing (`Inside`).
    const auto mid = b.Fused(ir::FusedKind::kWideReadNorm, std::array{written1, rl, nw},
                             ir::WideReadNormParams{.eps = kEps, .dual = 0})[0];
    const auto written2 = b.Fused(ir::FusedKind::kWideWrite, std::array{written1, mid, wl, retl},
                                  ir::WideWriteParams{.max_forget = kMaxForget})[0];
    b.Output(read_outs[0]);
    b.Output(read_outs[1]);
    b.Output(written2);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    std::mt19937 rng(5150);
    std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
    std::vector<float> h_res(kW * kS * kR), h_rl(kS), h_nw(kW), h_srl(kS), h_snw(kW), h_wl(kS),
        h_retl(kS);
    for (auto* vec : {&h_res, &h_rl, &h_nw, &h_srl, &h_snw, &h_wl, &h_retl}) {
      for (auto& v : *vec) v = dist(rng);
    }

    const auto outs = run_graph(*graph,
                                {{res, h_res},
                                 {rl, h_rl},
                                 {nw, h_nw},
                                 {srl, h_srl},
                                 {snw, h_snw},
                                 {wl, h_wl},
                                 {retl, h_retl}},
                                kR, "", kg::kWideReadNormName);
    ASSERT_EQ(outs.size(), 3U);

    auto round_bf16_d = [](double v) {
      return static_cast<double>(Bf16BitsToFloat(FloatToBf16Bits(static_cast<float>(v))));
    };
    auto ref_read_from = [&](const std::vector<float>& src_res, const std::vector<float>& logits,
                             const std::vector<float>& norm_w) {
      std::vector<double> alpha(kS);
      for (std::uint32_t s = 0; s < kS; ++s) {
        alpha[s] = round_bf16_d(1.0 / (1.0 + std::exp(-static_cast<double>(logits[s]))));
      }
      std::vector<double> y(kW * kR);
      for (std::uint32_t r = 0; r < kR; ++r) {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < kW; ++i) {
          double acc = 0.0;
          for (std::uint32_t s = 0; s < kS; ++s) {
            acc += alpha[s] * static_cast<double>(src_res[(((r * kS) + s) * kW) + i]);
          }
          const double m = round_bf16_d(acc);
          y[(r * kW) + i] = m;
          ss += m * m;
        }
        const double inv = 1.0 / std::sqrt((ss / kW) + static_cast<double>(kEps));
        for (std::uint32_t i = 0; i < kW; ++i) {
          y[(r * kW) + i] *= inv * static_cast<double>(norm_w[i]);
        }
      }
      return y;
    };
    auto ref_write = [&](const std::vector<float>& src_res, const std::vector<double>& blk_out) {
      std::vector<float> next(src_res.size());
      for (std::uint32_t r = 0; r < kR; ++r) {
        for (std::uint32_t s = 0; s < kS; ++s) {
          const double w = 2.0 / (1.0 + std::exp(-static_cast<double>(h_wl[s])));
          const double rho = 1.0 - (static_cast<double>(kMaxForget) /
                                    (1.0 + std::exp(static_cast<double>(h_retl[s]))));
          for (std::uint32_t i = 0; i < kW; ++i) {
            const std::size_t idx = (((r * kS) + s) * kW) + i;
            next[idx] = static_cast<float>(round_bf16_d((rho * static_cast<double>(src_res[idx])) +
                                                        (w * blk_out[(r * kW) + i])));
          }
        }
      }
      return next;
    };
    const auto want_main = ref_read_from(h_res, h_rl, h_nw);
    const auto want_sc = ref_read_from(h_res, h_srl, h_snw);
    const auto want_w1 = ref_write(h_res, want_main);
    const auto want_mid = ref_read_from(want_w1, h_rl, h_nw);
    const auto want_w2 = ref_write(want_w1, want_mid);
    for (std::size_t i = 0; i < want_main.size(); ++i) {
      EXPECT_NEAR(static_cast<double>(outs[0][i]), want_main[i], 1e-4);
      EXPECT_NEAR(static_cast<double>(outs[1][i]), want_sc[i], 1e-4);
    }
    for (std::size_t idx = 0; idx < want_w2.size(); ++idx) {
      EXPECT_NEAR(outs[2][idx], want_w2[idx], 2e-4F);
    }
  }

  // 3. Large NemoChonk full width (kW=3072, Vec4Reg), non-multiple-of-4 scalar
  //    fallback (kW=130, WideReadNormKernel + WideWriteKernel), and multi-row
  //    CTA loop (rows=65600 > 65535, exercising inter-iteration __syncthreads()
  //    barrier in both Vec4Reg and scalar paths) with in-place kWideWrite.
  struct WideShapeCase {
    std::uint32_t w;
    std::uint32_t s;
    std::uint32_t r;
  };
  for (const auto [kW, kS, kR] : std::array<WideShapeCase, 4>{
           WideShapeCase{3072, 3, 4},
           WideShapeCase{130, 3, 3},
           WideShapeCase{16, 3, 65600},
           WideShapeCase{18, 3, 65600},
       }) {
    SCOPED_TRACE(std::format("wide w={} s={} r={}", kW, kS, kR));
    constexpr float kEps = 1e-5F;
    constexpr float kMaxForget = 0.1F;

    ir::Builder b;
    const auto res = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kS, kR})));
    const auto rl = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kS})));
    const auto nw = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})));
    const auto srl = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kS})));
    const auto snw = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})));
    const auto wl = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kS})));
    const auto retl = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kS})));
    const auto read_outs = b.Fused(ir::FusedKind::kWideReadNorm, std::array{res, rl, nw, srl, snw},
                                   ir::WideReadNormParams{.eps = kEps, .dual = 1});
    const auto w1 = b.Fused(ir::FusedKind::kWideWrite, std::array{res, read_outs[0], wl, retl},
                            ir::WideWriteParams{.max_forget = kMaxForget})[0];
    const auto mid = b.Fused(ir::FusedKind::kWideReadNorm, std::array{w1, rl, nw},
                             ir::WideReadNormParams{.eps = kEps, .dual = 0})[0];
    const auto w2 = b.Fused(ir::FusedKind::kWideWrite, std::array{w1, mid, wl, retl},
                            ir::WideWriteParams{.max_forget = kMaxForget})[0];
    b.Output(read_outs[0]);
    b.Output(read_outs[1]);
    b.Output(w2);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    std::mt19937 rng(7777U + kW + kR);
    std::uniform_real_distribution<float> dist(-1.5F, 1.5F);
    std::vector<float> h_res(static_cast<std::size_t>(kW) * kS * kR);
    std::vector<float> h_rl(kS), h_nw(kW), h_srl(kS), h_snw(kW), h_wl(kS), h_retl(kS);
    for (auto& v : h_res) v = dist(rng);
    for (auto* vec : {&h_rl, &h_nw, &h_srl, &h_snw, &h_wl, &h_retl}) {
      for (auto& v : *vec) v = dist(rng);
    }

    const auto outs = run_graph(*graph,
                                {{res, h_res},
                                 {rl, h_rl},
                                 {nw, h_nw},
                                 {srl, h_srl},
                                 {snw, h_snw},
                                 {wl, h_wl},
                                 {retl, h_retl}},
                                kR, "", kg::kWideReadNormName);
    ASSERT_EQ(outs.size(), 3U);

    auto round_bf16_d = [](double v) {
      return static_cast<double>(Bf16BitsToFloat(FloatToBf16Bits(static_cast<float>(v))));
    };
    std::vector<double> alpha_m(kS), alpha_s(kS), w_gate(kS), rho_gate(kS);
    for (std::uint32_t s = 0; s < kS; ++s) {
      alpha_m[s] = round_bf16_d(1.0 / (1.0 + std::exp(-static_cast<double>(h_rl[s]))));
      alpha_s[s] = round_bf16_d(1.0 / (1.0 + std::exp(-static_cast<double>(h_srl[s]))));
      w_gate[s] = 2.0 / (1.0 + std::exp(-static_cast<double>(h_wl[s])));
      rho_gate[s] = 1.0 - (static_cast<double>(kMaxForget) /
                           (1.0 + std::exp(static_cast<double>(h_retl[s]))));
    }
    // Check first 8 rows and last 8 rows (covering second grid-stride wave rows >= 65535).
    std::vector<std::uint32_t> check_rows;
    for (std::uint32_t r = 0; r < std::min<std::uint32_t>(kR, 8U); ++r) check_rows.push_back(r);
    for (std::uint32_t r = (kR > 8U ? kR - 8U : 8U); r < kR; ++r) check_rows.push_back(r);
    for (const std::uint32_t r : check_rows) {
      const auto bf16_ulp = [](double v) {
        return std::ldexp(1.0, std::ilogb(std::max(std::abs(v), 1e-6)) - 7);
      };
      std::vector<double> am_raw(kW), as_raw(kW), m0(kW), ms0(kW);
      double ss_m = 0.0, ss_s = 0.0;
      for (std::uint32_t i = 0; i < kW; ++i) {
        double am = 0.0, as = 0.0;
        for (std::uint32_t s = 0; s < kS; ++s) {
          const double rv =
              static_cast<double>(h_res[(((static_cast<std::size_t>(r) * kS) + s) * kW) + i]);
          am += alpha_m[s] * rv;
          as += alpha_s[s] * rv;
        }
        am_raw[i] = am;
        as_raw[i] = as;
        m0[i] = round_bf16_d(am);
        ms0[i] = round_bf16_d(as);
        ss_m += m0[i] * m0[i];
        ss_s += ms0[i] * ms0[i];
      }
      const double inv_m = 1.0 / std::sqrt((ss_m / kW) + static_cast<double>(kEps));
      const double inv_s = 1.0 / std::sqrt((ss_s / kW) + static_cast<double>(kEps));
      std::vector<float> w1_row(static_cast<std::size_t>(kW) * kS);
      for (std::uint32_t i = 0; i < kW; ++i) {
        const double out_m = m0[i] * inv_m * static_cast<double>(h_nw[i]);
        const double out_s = ms0[i] * inv_s * static_cast<double>(h_snw[i]);
        const double tol_m = (1.05 * bf16_ulp(am_raw[i]) * inv_m * std::abs(h_nw[i])) + 2e-4;
        const double tol_s = (1.05 * bf16_ulp(as_raw[i]) * inv_s * std::abs(h_snw[i])) + 2e-4;
        EXPECT_NEAR(static_cast<double>(outs[0][(static_cast<std::size_t>(r) * kW) + i]), out_m,
                    tol_m);
        EXPECT_NEAR(static_cast<double>(outs[1][(static_cast<std::size_t>(r) * kW) + i]), out_s,
                    tol_s);
        for (std::uint32_t s = 0; s < kS; ++s) {
          const double rv =
              static_cast<double>(h_res[(((static_cast<std::size_t>(r) * kS) + s) * kW) + i]);
          w1_row[(s * kW) + i] =
              static_cast<float>(round_bf16_d((rho_gate[s] * rv) + (w_gate[s] * out_m)));
        }
      }
      std::vector<double> am1_raw(kW), m1(kW);
      double ss_m1 = 0.0;
      for (std::uint32_t i = 0; i < kW; ++i) {
        double am = 0.0;
        for (std::uint32_t s = 0; s < kS; ++s)
          am += alpha_m[s] * static_cast<double>(w1_row[(s * kW) + i]);
        am1_raw[i] = am;
        m1[i] = round_bf16_d(am);
        ss_m1 += m1[i] * m1[i];
      }
      const double inv_m1 = 1.0 / std::sqrt((ss_m1 / kW) + static_cast<double>(kEps));
      for (std::uint32_t s = 0; s < kS; ++s) {
        for (std::uint32_t i = 0; i < kW; ++i) {
          const double out_mid = m1[i] * inv_m1 * static_cast<double>(h_nw[i]);
          const double pre_bf16 =
              (rho_gate[s] * static_cast<double>(w1_row[(s * kW) + i])) + (w_gate[s] * out_mid);
          const double w1_step = bf16_ulp(static_cast<double>(w1_row[(s * kW) + i]));
          const double m1_step = bf16_ulp(am1_raw[i]) * inv_m1 * std::abs(h_nw[i]);
          const double tol_w2 =
              (1.05 * bf16_ulp(pre_bf16)) + (std::abs(rho_gate[s]) * w1_step) +
              (std::abs(w_gate[s]) * (m1_step + (w1_step * inv_m1 * std::abs(h_nw[i])))) + 5e-4;
          const std::size_t idx = (((static_cast<std::size_t>(r) * kS) + s) * kW) + i;
          EXPECT_NEAR(static_cast<double>(outs[2][idx]), pre_bf16, tol_w2);
        }
      }
    }
  }

  // 4. Lowered Relu2Mxfp8Quantize fusion vs unaligned F32 offset-view fallback.
  //    Keep `flat_in` live as a second output so activation placement keeps `prep` disjoint from
  //    `flat_in` (letting `llmp.relu2.mxfp8_quantize` fire whenever `x_view` is 16-byte aligned).
  std::vector<std::uint8_t> aligned_codes;
  std::vector<std::uint8_t> aligned_scales;
  for (const bool unaligned_view : {false, true}) {
    SCOPED_TRACE(std::format("unaligned_view={}", unaligned_view));
    constexpr std::uint32_t kCols = 128;
    constexpr std::uint32_t kRows = 5;
    constexpr float kClamp = 16.0F;

    ir::Builder b2;
    const std::uint32_t total_floats = (kCols * kRows) + (unaligned_view ? 1U : 0U);
    const auto flat_in = b2.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({total_floats})));
    const auto x_view =
        unaligned_view ? b2.View(flat_in, ir::ShapeOf({kCols, kRows}),
                                 {sizeof(float), kCols * sizeof(float),
                                  kCols * kRows * sizeof(float), kCols * kRows * sizeof(float)},
                                 sizeof(float))
                       : b2.Reshape(flat_in, ir::ShapeOf({kCols, kRows}));
    const auto act = b2.Fused(ir::FusedKind::kClampedRelu2, std::array{x_view},
                              ir::ClampedRelu2Params{.clamp_scale = kClamp})[0];
    const auto prep = b2.Prepare(act, Encoding::kMxfp8, format::Layout::kScaleAtoms);
    b2.Output(prep);
    b2.Output(flat_in);
    auto graph = std::move(b2).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    tg_ns::DeviceBufferScope mem{env.execution(), env.stream(), {}};
    auto cloned = graph->Clone();
    ASSERT_TRUE(cloned.has_value());
    co::StepGraph step{
        .graph = std::move(*cloned),
        .inputs = {{.tensor = flat_in, .kind = co::InputKind::kFeatures}},
        .weights = {},
        .state = {},
        .logits = {},
        .greedy = {},
        .sampled = {},
        .features = {},
        .confidence = {},
        .hidden = {},
        .saves = {},
        .owner_products = {},
    };
    const std::vector<ir::TensorId> staged{flat_in};
    pl::StepShape shape{};
    shape.phase = pl::Phase::kPrefill;
    shape.read_align = 256;
    shape.segments.push_back({.slot = 0, .rows = kRows, .outputs = kRows});
    auto plan = pl::Plan(step.graph.Clone(), registry, facts, pl::Policy{},
                         {.staged = staged,
                          .written = kg::WrittenBytes,
                          .within = kg::WithinRoot,
                          .shape = &shape,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    kn::Addresses measure_addrs;
    measure_addrs.activation_alignment = 256;
    measure_addrs.state_alignment = [](const ir::StateRef&) { return 256ULL; };
    measure_addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };
    auto measured = kg::LowerStep({*plan, step, shape, measure_addrs, 0}, registry, choices, {});
    ASSERT_TRUE(measured.has_value()) << measured.error().detail;
    const std::uint64_t act_bytes =
        std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
    kn::Addresses bound_addrs = measure_addrs;
    bound_addrs.activations = mem.Allocate(act_bytes);
    bound_addrs.activation_bytes = act_bytes;
    auto lowered = kg::LowerStep({*plan, step, shape, bound_addrs, 0}, registry, choices, {});
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;

    const bool saw_fused = std::ranges::any_of(lowered->plan.steps, [](const auto& s) {
      return s.implementation == kg::kRelu2Mxfp8QuantizeName;
    });
    EXPECT_EQ(saw_fused, !unaligned_view);

    std::mt19937 rng(9911);
    std::uniform_real_distribution<float> dist(-24.0F, 24.0F);
    std::vector<float> h_flat(total_floats, 0.0F);
    for (std::size_t i = 0; i < kCols * kRows; ++i) {
      h_flat[i + (unaligned_view ? 1U : 0U)] = dist(rng);
    }
    for (const kn::InputSlot& slot : lowered->inputs) {
      if (slot.tensor == flat_in) mem.Upload(slot.device_address, std::as_bytes(std::span(h_flat)));
    }
    auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;
    auto ran = bound->Run(env.launch());
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;
    env.Finish();

    const ggml_tensor* out_t = lowered->keep.at(0);
    std::vector<std::uint8_t> out_bytes(ggml_nbytes(out_t));
    ASSERT_EQ(cudaMemcpy(out_bytes.data(), out_t->data, out_bytes.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    const kg::mxfp8::RowsLayout layout{.k = kCols, .rows = kRows};
    ASSERT_EQ(out_bytes.size(), layout.bytes());
    std::vector<std::uint8_t> codes(out_bytes.begin(),
                                    out_bytes.begin() + static_cast<std::ptrdiff_t>(kCols * kRows));
    std::vector<std::uint8_t> scales(
        out_bytes.begin() + static_cast<std::ptrdiff_t>(layout.scales()), out_bytes.end());
    if (!unaligned_view) {
      aligned_codes = std::move(codes);
      aligned_scales = std::move(scales);
    } else {
      EXPECT_EQ(codes, aligned_codes);
      EXPECT_EQ(scales, aligned_scales);
    }
  }
}

TEST(NemoChonkD4Gpu, LoweredMxfp4MoeRelu2Q8HandlesCompactExpertsOffWithoutNullReadsDeref) {
  namespace co = llmp::components;
  namespace tg_ns = llmp::components::test_gpu;
  namespace kg = llmp::kernels::ggml;
  namespace kn = llmp::kernels;
  namespace pl = llmp::planner;
  namespace ex = llmp::execution;

  auto& env = tg_ns::CatalogGpuEnvironment::Instance();
  const ex::Registry& registry = env.registry();
  const auto facts = QueryDeviceFacts(env.launch());
  const auto choices = kg::DeviceChoicesOf(env.launch());

  constexpr std::uint32_t kIn = 128;
  constexpr std::uint32_t kHid = 128;
  constexpr std::uint32_t kExp = 4;
  constexpr std::uint32_t kUsed = 2;
  constexpr std::uint32_t kRows = 64;

  ir::Builder b;
  const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kIn, 1, kRows})));
  const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kUsed, kRows})));
  const auto w_up = b.Weight(format::TensorFormat{.encoding = Encoding::kMxfp4,
                                                  .layout = format::Layout::kGgmlBlocks,
                                                  .shape = ir::ShapeOf({kIn, kHid, kExp})},
                             ir::WeightRef{.component = 0, .role = 0});
  const auto w_down = b.Weight(format::TensorFormat{.encoding = Encoding::kMxfp4,
                                                    .layout = format::Layout::kGgmlBlocks,
                                                    .shape = ir::ShapeOf({kHid, kIn, kExp})},
                               ir::WeightRef{.component = 0, .role = 1});
  const auto up = b.MatMulId(w_up, x, ids);
  const auto act = b.Fused(ir::FusedKind::kClampedRelu2, std::array{up},
                           ir::ClampedRelu2Params{.clamp_scale = 16.0F})[0];
  const auto down = b.MatMulId(w_down, act, ids);
  b.Output(down);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;

  std::vector<std::uint8_t> up_bytes(static_cast<std::size_t>(kIn / 32) * 17U * kHid * kExp, 0);
  std::vector<std::uint8_t> down_bytes(static_cast<std::size_t>(kHid / 32) * 17U * kIn * kExp, 0);
  for (std::size_t blk = 0; blk < up_bytes.size() / 17U; ++blk) {
    up_bytes[blk * 17U] = 126U;  // scale 0.5
    for (std::size_t j = 1; j < 17U; ++j)
      up_bytes[blk * 17U + j] = static_cast<std::uint8_t>((blk + j) & 0x33U);
  }
  for (std::size_t blk = 0; blk < down_bytes.size() / 17U; ++blk) {
    down_bytes[blk * 17U] = 126U;
    for (std::size_t j = 1; j < 17U; ++j)
      down_bytes[blk * 17U + j] = static_cast<std::uint8_t>((blk * 3U + j) & 0x33U);
  }
  std::vector<float> h_x(static_cast<std::size_t>(kIn) * kRows);
  for (std::size_t i = 0; i < h_x.size(); ++i)
    h_x[i] = std::sin(static_cast<float>(i) * 0.13F) * 2.0F;
  std::vector<std::int32_t> h_ids(static_cast<std::size_t>(kUsed) * kRows);
  for (std::size_t r = 0; r < kRows; ++r) {
    h_ids[r * kUsed + 0] = static_cast<std::int32_t>(r % kExp);
    h_ids[r * kUsed + 1] = static_cast<std::int32_t>((r + 1U) % kExp);
  }

  auto run_with_policy = [&](bool compact_experts, bool mxfp8_act, bool expect_fused) {
    tg_ns::DeviceBufferScope mem{env.execution(), env.stream(), {}};
    auto cloned = graph->Clone();
    EXPECT_TRUE(cloned.has_value());
    co::StepGraph step{
        .graph = std::move(*cloned),
        .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures},
                   {.tensor = ids, .kind = co::InputKind::kFeatures}},
        .weights = {{.tensor = w_up,
                     .ref = {.component = 0, .role = 0},
                     .parts = {{"up", format::PartRole::kData}}},
                    {.tensor = w_down,
                     .ref = {.component = 0, .role = 1},
                     .parts = {{"down", format::PartRole::kData}}}},
        .state = {},
        .logits = {},
        .greedy = {},
        .sampled = {},
        .features = {},
        .confidence = {},
        .hidden = {},
        .saves = {},
        .owner_products = {},
    };
    const std::vector<ir::TensorId> staged{x, ids};
    pl::StepShape shape{};
    shape.phase = pl::Phase::kPrefill;
    shape.read_align = 256;
    shape.segments.push_back({.slot = 0, .rows = kRows, .outputs = kRows});
    pl::Policy pol{};
    pol.products.compact_experts = compact_experts;
    pol.products.pair_glu = expect_fused;
    pol.products.pair_glu_q8 = expect_fused;
    pol.products.mxfp8_activations = mxfp8_act;

    auto plan = pl::Plan(step.graph.Clone(), registry, facts, pol,
                         {.staged = staged,
                          .written = kg::WrittenBytes,
                          .within = kg::WithinRoot,
                          .shape = &shape,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    EXPECT_TRUE(plan.has_value()) << plan.error().detail;

    const std::uint64_t d_wup = mem.Allocate(up_bytes.size());
    const std::uint64_t d_wdown = mem.Allocate(down_bytes.size());
    mem.Upload(d_wup, std::as_bytes(std::span(up_bytes)));
    mem.Upload(d_wdown, std::as_bytes(std::span(down_bytes)));

    kn::Addresses measure_addrs;
    measure_addrs.activation_alignment = 256;
    measure_addrs.state_alignment = [](const ir::StateRef&) { return 256ULL; };
    measure_addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };
    measure_addrs.weight = [&](const ir::WeightRef& ref, format::PartRole) -> std::uint64_t {
      return ref.role == 0 ? d_wup : d_wdown;
    };
    auto measured = kg::LowerStep({*plan, step, shape, measure_addrs, 0}, registry, choices, {});
    EXPECT_TRUE(measured.has_value()) << measured.error().detail;

    const std::uint64_t act_bytes =
        std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
    kn::Addresses bound_addrs = measure_addrs;
    bound_addrs.activations = mem.Allocate(act_bytes);
    bound_addrs.activation_bytes = act_bytes;
    auto lowered = kg::LowerStep({*plan, step, shape, bound_addrs, 0}, registry, choices, {});
    EXPECT_TRUE(lowered.has_value()) << lowered.error().detail;

    if (expect_fused && kg::mxfp8::Available()) {
      const bool saw_relu2_q8 = std::ranges::any_of(lowered->plan.steps, [](const auto& s) {
        return s.implementation == kg::kMulMatIdQCompactRelu2Q8;
      });
      EXPECT_TRUE(saw_relu2_q8);
    }

    for (const kn::InputSlot& slot : lowered->inputs) {
      if (slot.tensor == x) mem.Upload(slot.device_address, std::as_bytes(std::span(h_x)));
      if (slot.tensor == ids) mem.Upload(slot.device_address, std::as_bytes(std::span(h_ids)));
    }
    auto bound = kg::BoundGraph::Bind(registry, lowered->plan);
    EXPECT_TRUE(bound.has_value()) << bound.error().detail;
    auto ran = bound->Run(env.launch());
    EXPECT_TRUE(ran.has_value()) << ran.error().detail;
    env.Finish();
    return mem.ReadTensorValues(lowered->keep.at(0));
  };

  // Exercises P0 path: compact_experts=false && mxfp8_activations=true must lazily emplace `reads`.
  const auto fused_no_compact = run_with_policy(false, true, true);
  const auto unfused_ref = run_with_policy(false, true, false);
  ASSERT_EQ(fused_no_compact.size(), unfused_ref.size());
  for (std::size_t i = 0; i < unfused_ref.size(); ++i) {
    EXPECT_NEAR(fused_no_compact[i], unfused_ref[i], 1e-4F) << "at index " << i;
  }
}

}  // namespace
