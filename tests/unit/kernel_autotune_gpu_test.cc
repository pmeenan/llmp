// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "kernels/exl3/packed_tuning.h"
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

TEST(KernelAutotuneGpuTest, RealStreamEventTimingBoundedInMemory) {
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
  opts.max_total_ms = 50.0;

  auto res = RunStartupAutotune(sel, shapes, timer, opts);
  ASSERT_TRUE(res.has_value());
  EXPECT_LT(res->elapsed_ms, 50.0);
  EXPECT_EQ(res->winners_found, 5U);
  EXPECT_EQ(res->tuned.shapes()[0].implementation, "gpu.bench.fast");

  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
  (void)cudaFree(scratch);
}

}  // namespace
}  // namespace llmp::runtime
