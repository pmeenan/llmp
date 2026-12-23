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

}  // namespace
