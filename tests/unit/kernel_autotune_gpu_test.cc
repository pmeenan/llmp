// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "kernels/common/device_backend.h"
#include "kernels/compose/kernel_set.h"
#include "kernels/exl3/packed_tuning.h"
#include "kernels/ggml/step_program.h"
#include "planner/policy.h"
#include "planner/select.h"
#include "providers/cuda/cuda_probe.h"
#include "providers/device_runtime.h"
#include "runtime/kernel_autotune.h"

namespace llmp::runtime {
namespace {

TEST(KernelAutotuneGpuTest, CudaProbeAndDeviceFactsExtendedFields) {
  const auto probed = providers::cuda::ProbeCuda("/");
  ASSERT_TRUE(probed.init_error.empty());
  ASSERT_FALSE(probed.devices.empty());
  const auto& d = probed.devices[0];
  ASSERT_TRUE(d.error.empty());
  ASSERT_TRUE(d.multiprocessors.has_value());
  EXPECT_GT(*d.multiprocessors, 0);
  ASSERT_TRUE(d.regs_per_sm.has_value());
  EXPECT_GE(*d.regs_per_sm, 32768);
  ASSERT_TRUE(d.shared_mem_per_sm.has_value());
  EXPECT_GT(*d.shared_mem_per_sm, 0);
  ASSERT_TRUE(d.shared_mem_per_block_optin.has_value());
  EXPECT_GT(*d.shared_mem_per_block_optin, 0);
  ASSERT_TRUE(d.max_threads_per_sm.has_value());
  EXPECT_GE(*d.max_threads_per_sm, 1024);
  ASSERT_TRUE(d.max_blocks_per_sm.has_value());
  EXPECT_GE(*d.max_blocks_per_sm, 8);
  ASSERT_TRUE(d.l2_cache_bytes.has_value());
  EXPECT_GT(*d.l2_cache_bytes, 0U);
  EXPECT_GT(d.peak_bw_gbps, 0.0);
  EXPECT_GT(d.peak_bf16_tops, 0.0);
  EXPECT_EQ(d.uuid.size(), 32U);

  auto runtime_facts = providers::QueryDeviceFacts(0);
  ASSERT_TRUE(runtime_facts.has_value());
  EXPECT_EQ(runtime_facts->multiprocessors, *d.multiprocessors);
  EXPECT_EQ(runtime_facts->regs_per_sm, *d.regs_per_sm);
  EXPECT_EQ(runtime_facts->max_blocks_per_sm, *d.max_blocks_per_sm);
  EXPECT_GT(runtime_facts->peak_bw_gbps, 0.0);
  EXPECT_GT(runtime_facts->peak_tops.bf16, 0.0);
  EXPECT_EQ(std::string_view(runtime_facts->uuid.data()), d.uuid);

  // Cached KernelResourceFacts introspection on a real CUDA kernel.
  const void* sym = providers::BuiltinProbeKernelSymbol();
  ASSERT_NE(sym, nullptr);
  auto kf1 = providers::QueryKernelResourceFacts(sym, 32, 0, 0);
  ASSERT_TRUE(kf1.has_value());
  EXPECT_GT(kf1->num_regs, 0);
  EXPECT_GT(kf1->active_blocks_per_sm, 0);
  EXPECT_EQ(kf1->wave_blocks, kf1->active_blocks_per_sm * runtime_facts->multiprocessors);
  auto kf2 = providers::QueryKernelResourceFacts(sym, 32, 0, 0);
  ASSERT_TRUE(kf2.has_value());
  EXPECT_EQ(*kf1, *kf2);
}

TEST(KernelAutotuneGpuTest, Exl3DeviceGemvPlanRespectsTunedOverride) {
  // On sm_121 at 2 bpw rows=4, k=5120, n=12288, analytical heuristic declines
  // GEMV, while tuned_prefer_gemv=true admits it and tuned_prefer_gemv=false
  // declines it.
  const auto analytical = kernels::exl3::DeviceGemvPlan(121, format::Codebook::kMcg, 4, 5120,
                                                        12288, 2, 96, 96, false, std::nullopt);
  const auto forced_on = kernels::exl3::DeviceGemvPlan(121, format::Codebook::kMcg, 4, 5120, 12288,
                                                       2, 96, 96, false, true);
  const auto forced_off = kernels::exl3::DeviceGemvPlan(121, format::Codebook::kMcg, 4, 5120, 12288,
                                                        2, 96, 96, false, false);
  EXPECT_FALSE(analytical.has_value());
  EXPECT_TRUE(forced_on.has_value());
  EXPECT_FALSE(forced_off.has_value());
}

// Races two fills of different sizes through the real stream-event timer.
// `bound_time` adds the startup budget and the measured winner, which hold
// only on an unshared GPU; without it the race runs to completion.
void RaceRealStreamFills(bool bound_time) {
  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  auto facts = providers::QueryDeviceFacts(0);
  ASSERT_TRUE(facts.has_value());
  auto stream = dev->execution->CreateStream();
  ASSERT_TRUE(stream.has_value());

  void* scratch = nullptr;
  constexpr std::size_t kBytes = std::size_t{4} << 20U;
  ASSERT_EQ(cudaMalloc(&scratch, kBytes), cudaSuccess);

  static constexpr std::array<format::Encoding, 1> kF16 = {format::Encoding::kF16};
  static constexpr std::array<format::Encoding, 1> kF32 = {format::Encoding::kF32};
  static constexpr std::array<format::Layout, 1> kDense = {format::Layout::kDense};
  static constexpr std::array<execution::OperandRule, 3> kRules = {{
      {.operand = 0, .encodings = kF16, .layouts = kDense},
      {.operand = 1, .encodings = kF32, .layouts = kDense},
      {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
  }};
  std::vector<execution::Implementation> impls = {
      {.name = "gpu.bench.slow",
       .operation = ir::Primitive(ir::Op::kMatMul),
       .source = "bench",
       .revision = "r1",
       .build = "b1",
       .variant = "slow",
       .version = 1,
       .capability = execution::Capability{.op = ir::Primitive(ir::Op::kMatMul),
                                           .operands = kRules,
                                           .priority = 10}},
      {.name = "gpu.bench.fast",
       .operation = ir::Primitive(ir::Op::kMatMul),
       .source = "bench",
       .revision = "r1",
       .build = "b1",
       .variant = "fast",
       .version = 1,
       .capability = execution::Capability{.op = ir::Primitive(ir::Op::kMatMul),
                                           .operands = kRules,
                                           .priority = 5}},
  };
  auto reg = execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  planner::DeviceFacts pfacts{.device_class = "sm_" + std::to_string(facts->architecture / 10),
                              .arch = facts->architecture / 10,
                              .multiprocessors = static_cast<std::uint32_t>(facts->multiprocessors)};
  const planner::Policy policy{};
  const planner::SelectionView sel(*reg, pfacts, policy, false, false);

  std::vector<AutotuneShapeCandidate> shapes = {
      {.op = ir::Primitive(ir::Op::kMatMul),
       .weight_encoding = format::Encoding::kF16,
       .weight_layout = format::Layout::kDense,
       .input_encoding = format::Encoding::kF32,
       .input_layout = format::Layout::kDense,
       .output_encoding = format::Encoding::kF32,
       .output_layout = format::Layout::kDense,
       .k = 4096,
       .n = 4096},
  };

  const CandidateTimer timer = [&](std::string_view impl, const AutotuneShapeCandidate&,
                                   std::uint64_t) -> std::expected<double, std::string> {
    const std::size_t fill_bytes = (impl == "gpu.bench.slow") ? kBytes : (kBytes / 8);
    return TimeOnDeviceStream(
        *dev->execution, *stream, 1, 4,
        [&](providers::NativeStream s) -> std::expected<void, std::string> {
          const auto st = providers::FillAsync(s, scratch, 0, fill_bytes);
          if (!st.ok()) return std::unexpected(st.text());
          return {};
        });
  };

  AutotuneOptions opts;
  opts.rows_to_tune = {1, 2, 4, 8, 16};
  opts.max_total_ms = bound_time ? 50.0 : 0.0;

  auto res = RunStartupAutotune(sel, shapes, timer, opts);
  ASSERT_TRUE(res.has_value());
  if (bound_time) {
    EXPECT_LT(res->elapsed_ms, 50.0);
    EXPECT_EQ(res->winners_found, 5U);
    ASSERT_FALSE(res->tuned.shapes().empty());
    EXPECT_EQ(res->tuned.shapes()[0].implementation, "gpu.bench.fast");
  } else {
    // Both candidates of all five row counts, each a positive event duration.
    EXPECT_EQ(res->shapes_tested, 5U);
    EXPECT_EQ(res->candidates_timed, 10U);
    EXPECT_EQ(res->candidates_succeeded, 10U) << res->last_error;

    // The budget: once it has passed, no further candidate is timed.
    opts.max_total_ms = 20.0;
    std::size_t calls = 0;
    const CandidateTimer outlasts_budget =
        [&](std::string_view impl, const AutotuneShapeCandidate& shape,
            std::uint64_t rows) -> std::expected<double, std::string> {
      ++calls;
      const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
      auto ms = timer(impl, shape, rows);
      std::this_thread::sleep_until(until);
      return ms;
    };
    auto cut = RunStartupAutotune(sel, shapes, outlasts_budget, opts);
    ASSERT_TRUE(cut.has_value());
    EXPECT_LE(calls, 1U);
    EXPECT_EQ(cut->candidates_timed, calls);
    EXPECT_EQ(cut->winners_found, 0U);
  }

  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
  (void)cudaFree(scratch);
}

TEST(KernelAutotuneGpuTest, RealStreamEventTimingBoundedInMemory) {
  RaceRealStreamFills(/*bound_time=*/false);
}

// Label `timing`.
TEST(KernelAutotuneGpuTest, RealStreamEventTimingPicksFasterFillWithinBudget) {
  RaceRealStreamFills(/*bound_time=*/true);
}

TEST(KernelAutotuneGpuTest, RealGgmlBackendStartupAutotuneLowersAndMeasures) {
  ASSERT_TRUE(kernels::RegisterBuildKernels().has_value());
  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value()) << dev.error().detail;
  auto stream = dev->execution->CreateStream();
  ASSERT_TRUE(stream.has_value()) << stream.error().detail;

  auto primary =
      kernels::ggml::CreateDeviceBackend(0, *dev->execution, *stream, {});
  ASSERT_TRUE(primary.has_value()) << primary.error();
  ASSERT_TRUE((*primary)->FundConstruction([](std::uint64_t) { return true; }, [](std::uint64_t) {})
                  .has_value());
  ASSERT_TRUE((*primary)
                  ->Declare({}, [](std::uint64_t) { return true; }, [](std::uint64_t) {})
                  .has_value());

  const planner::DeviceFacts& dev_facts = (*primary)->device();
  const execution::Registry& registry = (*primary)->registry();
  const planner::Policy policy{};

  // Probe common GGUF / dense shapes that have >= 2 numerically qualified real
  // GGML candidates on discrete NVIDIA GPUs (e.g. Q4_K / Q8_0 / F16 MatMul).
  const std::vector<AutotuneShapeCandidate> shapes = {
      {.op = ir::Primitive(ir::Op::kMatMul),
       .weight_encoding = format::Encoding::kQ4_K,
       .weight_layout = format::Layout::kGgmlBlocks,
       .input_encoding = format::Encoding::kF32,
       .input_layout = format::Layout::kDense,
       .output_encoding = format::Encoding::kF32,
       .output_layout = format::Layout::kDense,
       .k = 4096,
       .n = 4096},
      {.op = ir::Primitive(ir::Op::kMatMul),
       .weight_encoding = format::Encoding::kQ8_0,
       .weight_layout = format::Layout::kGgmlBlocks,
       .input_encoding = format::Encoding::kF32,
       .input_layout = format::Layout::kDense,
       .output_encoding = format::Encoding::kF32,
       .output_layout = format::Layout::kDense,
       .k = 4096,
       .n = 4096},
      {.op = ir::Primitive(ir::Op::kMatMul),
       .weight_encoding = format::Encoding::kF16,
       .weight_layout = format::Layout::kDense,
       .input_encoding = format::Encoding::kF32,
       .input_layout = format::Layout::kDense,
       .output_encoding = format::Encoding::kF32,
       .output_layout = format::Layout::kDense,
       .k = 4096,
       .n = 4096},
      {.op = ir::Primitive(ir::Op::kMatMulId),
       .weight_encoding = format::Encoding::kQ4_K,
       .weight_layout = format::Layout::kGgmlBlocks,
       .input_encoding = format::Encoding::kF32,
       .input_layout = format::Layout::kDense,
       .output_encoding = format::Encoding::kF32,
       .output_layout = format::Layout::kDense,
       .k = 2048,
       .n = 2048,
       .experts = 8,
       .active_experts = 2},
      {.op = ir::Primitive(ir::Op::kAttention),
       .weight_encoding = format::Encoding::kF16,
       .weight_layout = format::Layout::kDense,
       .input_encoding = format::Encoding::kF32,
       .input_layout = format::Layout::kDense,
       .output_encoding = format::Encoding::kF32,
       .output_layout = format::Layout::kDense,
       .k = 64,
       .n = 64,
       .heads = 32,
       .kv_heads = 8,
       .kv_len = 512},
  };

  StartupAutotuneConfig cfg{};
  cfg.enabled = true;
  cfg.options.warmup_runs = 1;
  cfg.options.timed_runs = 2;
  cfg.options.rows_to_tune = {1, 4, 32, 256};
  cfg.options.max_total_ms = 5000.0;
  // Require only > 0x speedup here so we verify real GGML lowering, execution,
  // timing, and winner recording deterministically across GPU models.
  cfg.options.min_speedup = 1.0001;

  std::uint64_t charged_bytes = 0;
  std::uint64_t released_bytes = 0;
  auto res = RunBackendStartupAutotune(
      cfg, dev_facts, registry, policy, shapes, *dev->memory, 0, *dev->execution, *stream,
      [&]() {
        kernels::DeviceBackendOptions probe_opts{
            .lower = {.device_masks = true, .frozen_host_masks = false},
            .lanes = {}};
        return kernels::ggml::CreateDeviceBackend(0, *dev->execution, *stream,
                                                  std::move(probe_opts));
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {},
      [&](std::uint64_t bytes) {
        charged_bytes += bytes;
        return true;
      },
      [&](std::uint64_t bytes) { released_bytes += bytes; });
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_GT(charged_bytes, 0U);
  EXPECT_EQ(released_bytes, charged_bytes);
  EXPECT_GE(res->shapes_tested, 1U)
      << "expected at least one multi-candidate GGML shape on " << dev_facts.device_class;
  EXPECT_GE(res->candidates_timed, 2U)
      << "expected at least two real GGML candidates to lower and execute";
  EXPECT_GE(res->candidates_succeeded, 2U)
      << "expected at least two real GGML candidates to succeed lowering & GPU timing"
      << " (shapes_tested=" << res->shapes_tested
      << ", candidates_timed=" << res->candidates_timed
      << ", winners_found=" << res->winners_found
      << ", last_error=" << res->last_error << ")";
  EXPECT_GT(res->elapsed_ms, 0.0);
  // Every recorded winner (if any) must carry a supported op and measured_winner == true.
  for (const auto& win : res->tuned.shapes()) {
    EXPECT_TRUE(win.measured_winner);
    EXPECT_TRUE(win.op == ir::Primitive(ir::Op::kMatMul) ||
                win.op == ir::Primitive(ir::Op::kMatMulId) ||
                win.op == ir::Fused(ir::FusedKind::kMatMulGlu) ||
                win.op == ir::Primitive(ir::Op::kAttention));
    EXPECT_FALSE(win.implementation.empty());
  }

  // Also verify kMatMulId and kAttention individually lower and time cleanly on real GGML.
  for (const auto& extra_shape : {shapes[3], shapes[4]}) {
    StartupAutotuneConfig extra_cfg = cfg;
    extra_cfg.options.rows_to_tune = {1, 4};
    auto extra_res = RunBackendStartupAutotune(
        extra_cfg, dev_facts, registry, policy,
        std::span<const AutotuneShapeCandidate>(&extra_shape, 1), *dev->memory, 0, *dev->execution,
        *stream,
        [&]() {
          kernels::DeviceBackendOptions probe_opts{
              .lower = {.device_masks = true, .frozen_host_masks = false},
              .lanes = {}};
          return kernels::ggml::CreateDeviceBackend(0, *dev->execution, *stream,
                                                    std::move(probe_opts));
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [](std::uint64_t) { return true; }, [](std::uint64_t) {});
    ASSERT_TRUE(extra_res.has_value()) << extra_res.error();
    EXPECT_GE(extra_res->candidates_succeeded, 2U)
        << "op=" << ir::OpKeyName(extra_shape.op)
        << " shapes_tested=" << extra_res->shapes_tested
        << " candidates_timed=" << extra_res->candidates_timed
        << " last_error=" << extra_res->last_error;
  }

  primary->reset();
  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
}

}  // namespace
}  // namespace llmp::runtime
