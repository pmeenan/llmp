// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/kernel_autotune.h"

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "base/process_retention.h"
#include "base/sha256.h"
#include "engine/component_source.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "planner/plan.h"
#include "planner/policy.h"
#include "planner/select.h"
#include "providers/device_runtime.h"
#include "providers/fake/fake_device_runtime.h"
#include "runtime/runtime.h"

namespace llmp::runtime {
namespace {

base::Sha256Digest DigestOf(std::string_view text) {
  base::Sha256 h;
  h.Update(text);
  return h.Finish();
}

execution::Registry MakeTestMatMulRegistry() {
  static constexpr std::array<format::Encoding, 1> kF16 = {format::Encoding::kF16};
  static constexpr std::array<format::Encoding, 1> kF32 = {format::Encoding::kF32};
  static constexpr std::array<format::Layout, 1> kDense = {format::Layout::kDense};
  static constexpr std::array<execution::OperandRule, 3> kRules = {{
      {.operand = 0, .encodings = kF16, .layouts = kDense},
      {.operand = 1, .encodings = kF32, .layouts = kDense},
      {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
  }};

  std::vector<execution::Implementation> impls;
  impls.push_back(execution::Implementation{
      .name = "test.matmul.default",
      .operation = ir::Primitive(ir::Op::kMatMul),
      .source = "test",
      .revision = "rev1",
      .build = "build1",
      .variant = "default",
      .version = 1,
      .capability =
          execution::Capability{
              .op = ir::Primitive(ir::Op::kMatMul),
              .operands = kRules,
              .rung = execution::Rung::kNative,
              .priority = 10,
          },
  });
  impls.push_back(execution::Implementation{
      .name = "test.matmul.fast_alt",
      .operation = ir::Primitive(ir::Op::kMatMul),
      .source = "test",
      .revision = "rev1",
      .build = "build1",
      .variant = "alt",
      .version = 1,
      .capability =
          execution::Capability{
              .op = ir::Primitive(ir::Op::kMatMul),
              .operands = kRules,
              .rung = execution::Rung::kNative,
              .priority = 5,
          },
  });
  auto reg = execution::Registry::Create(std::move(impls));
  EXPECT_TRUE(reg.has_value());
  return std::move(*reg);
}

TEST(KernelAutotuneTest, ThresholdAndSelectionOverride) {
  const auto registry = MakeTestMatMulRegistry();
  planner::DeviceFacts device{.device_class = "sm_121", .arch = 121, .multiprocessors = 48};
  const planner::Policy policy{};
  const planner::SelectionView selection(registry, device, policy, false, false);

  std::vector<AutotuneShapeCandidate> shapes = {
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kF16,
          .weight_layout = format::Layout::kDense,
          .input_encoding = format::Encoding::kF32,
          .input_layout = format::Layout::kDense,
          .output_encoding = format::Encoding::kF32,
          .output_layout = format::Layout::kDense,
          .k = 4096,
          .n = 4096,
      },
  };

  int timer_calls = 0;
  const CandidateTimer timer = [&](std::string_view impl, const AutotuneShapeCandidate&,
                                   std::uint64_t rows) -> std::expected<double, std::string> {
    ++timer_calls;
    if (impl == "test.matmul.default") return 1.000;
    if (rows == 1) return 0.980;  // 1.020x (< 1.03x threshold -> rejected)
    if (rows == 4) return 0.900;  // 1.111x (>= 1.03x threshold -> accepted)
    return 1.100;                 // slower -> rejected
  };

  AutotuneOptions opts;
  opts.rows_to_tune = {1, 4, 8};
  opts.min_speedup = 1.03;

  auto run1 = RunStartupAutotune(selection, shapes, timer, opts);
  ASSERT_TRUE(run1.has_value());
  EXPECT_EQ(run1->shapes_tested, 3U);
  EXPECT_EQ(run1->winners_found, 1U);
  ASSERT_EQ(run1->tuned.size(), 1U);
  EXPECT_EQ(run1->tuned.shapes()[0].implementation, "test.matmul.fast_alt");
  EXPECT_EQ(run1->tuned.shapes()[0].rows, 4U);
  EXPECT_TRUE(run1->tuned.shapes()[0].measured_winner);
  EXPECT_GT(timer_calls, 0);

  // Repeated in-memory run is deterministic and requires no disk state.
  auto run2 = RunStartupAutotune(selection, shapes, timer, opts);
  ASSERT_TRUE(run2.has_value());
  ASSERT_EQ(run2->tuned.size(), 1U);
  EXPECT_EQ(run2->tuned.shapes()[0], run1->tuned.shapes()[0]);

  // Feeding tuned winners into DeviceFacts promotes fast_alt above default at M=4,
  // while M=1 keeps the analytical default.
  device.tuned.assign(run1->tuned.shapes().begin(), run1->tuned.shapes().end());
  const planner::SelectionView tuned_selection(registry, device, policy, false, false);

  auto query_first = [&](std::uint64_t rows) {
    ir::TensorDesc w{};
    w.format = {.encoding = format::Encoding::kF16,
                .layout = format::Layout::kDense,
                .shape = format::Shape{.ne = {4096, 4096, 1, 1}, .rank = 2}};
    ir::TensorDesc x{};
    x.format = {.encoding = format::Encoding::kF32,
                .layout = format::Layout::kDense,
                .shape = format::Shape{.ne = {4096, rows, 1, 1}, .rank = 2}};
    ir::TensorDesc y{};
    y.format = {.encoding = format::Encoding::kF32,
                .layout = format::Layout::kDense,
                .shape = format::Shape{.ne = {4096, rows, 1, 1}, .rank = 2}};
    const std::array<const ir::TensorDesc*, 2> srcs = {&w, &x};
    const std::array<const ir::TensorDesc*, 1> outs = {&y};
    const auto cands = tuned_selection.Candidates(ir::Primitive(ir::Op::kMatMul), srcs, outs);
    EXPECT_FALSE(cands.empty());
    return registry.at(cands.front()).name;
  };
  EXPECT_EQ(query_first(1), "test.matmul.default");
  EXPECT_EQ(query_first(4), "test.matmul.fast_alt");
}

TEST(KernelAutotuneTest, OwnedDeviceFactsAndPlanKeyDeterminism) {
  planner::DeviceFacts facts{
      .device_class = "sm_121",
      .arch = 121,
      .multiprocessors = 48,
      .regs_per_sm = 65536,
      .shared_mem_per_sm = 102400,
      .shared_mem_per_block_optin = 101376,
      .max_threads_per_sm = 1536,
      .max_blocks_per_sm = 24,
      .l2_cache_bytes = std::uint64_t{24} << 20U,
      .peak_bw_gbps = 273.0,
      .peak_bf16_tops = 118.0,
      .peak_fp8_tops = 236.0,
      .peak_int8_tops = 236.0,
      .peak_fp4_tops = 472.0,
  };
  execution::TunedShape win{};
  win.implementation = "test.matmul.fast_alt";
  win.rows = 4;
  win.k = 4096;
  win.n = 4096;
  win.weight_encoding = format::Encoding::kF16;
  win.measured_winner = true;
  facts.tuned.push_back(win);

  auto bound = planner::OwnedDeviceFacts::Bound(facts);
  ASSERT_TRUE(bound.has_value());
  auto owned_a = planner::OwnedDeviceFacts::Create(facts, *bound);
  auto owned_b = planner::OwnedDeviceFacts::Create(facts, *bound);
  ASSERT_TRUE(owned_a.has_value());
  ASSERT_TRUE(owned_b.has_value());
  EXPECT_EQ(owned_a->facts().l2_cache_bytes, facts.l2_cache_bytes);
  EXPECT_EQ(owned_a->facts().regs_per_sm, 65536U);
  EXPECT_DOUBLE_EQ(owned_a->facts().peak_bw_gbps, 273.0);
  EXPECT_EQ(owned_a->facts().tuned, owned_b->facts().tuned);

  // PlanKey is deterministic for identical inputs.
  const auto key1 = planner::KeyOf(DigestOf("spec"), planner::StepShape{}, planner::Policy{});
  const auto key2 = planner::KeyOf(DigestOf("spec"), planner::StepShape{}, planner::Policy{});
  EXPECT_EQ(key1, key2);
  EXPECT_EQ(execution::HashOf(key1), execution::HashOf(key2));
}

TEST(KernelAutotuneTest, BranchOverlapSaturationGb10VsRtx3080Ti) {
  const planner::DeviceFacts gb10{
      .device_class = "sm_121",
      .arch = 121,
      .multiprocessors = 48,
      .max_blocks_per_sm = 24,
      .l2_cache_bytes = std::uint64_t{24} << 20U,
  };
  const planner::DeviceFacts rtx3080ti{
      .device_class = "sm_86",
      .arch = 86,
      .multiprocessors = 80,
      .max_blocks_per_sm = 16,
      .l2_cache_bytes = std::uint64_t{6} << 20U,
  };

  // Small decode branches under-fill both GPUs -> overlap on both.
  const engine::BranchOverlapMetrics small{
      .cta_a = 32, .cta_b = 32, .working_set_bytes = 256 << 10};
  EXPECT_TRUE(engine::ShouldOverlapBranchRegion(gb10, small));
  EXPECT_TRUE(engine::ShouldOverlapBranchRegion(rtx3080ti, small));

  // Medium branches (64 CTAs each):
  // - GB10 (48 SMs, wave 96): min(64,64) >= 48 and 128 > 96 -> saturated, no overlap.
  // - RTX 3080 Ti (80 SMs, wave 160): min(64,64) < 80 and 128 <= 160 -> overlaps.
  const engine::BranchOverlapMetrics medium{
      .cta_a = 64, .cta_b = 64, .working_set_bytes = 1U << 20U};
  EXPECT_FALSE(engine::ShouldOverlapBranchRegion(gb10, medium));
  EXPECT_TRUE(engine::ShouldOverlapBranchRegion(rtx3080ti, medium));

  // Asymmetric MoE at rows=4 (88 CTAs routed + 44 CTAs dense FFN, e.g. Gemma-4 26B):
  // min(88,44) < 48 and max(88,44) <= 96 -> overlaps on both GB10 and RTX 3080 Ti.
  const engine::BranchOverlapMetrics moe_rows4{
      .cta_a = 88, .cta_b = 44, .working_set_bytes = 1U << 20U};
  EXPECT_TRUE(engine::ShouldOverlapBranchRegion(gb10, moe_rows4));
  EXPECT_TRUE(engine::ShouldOverlapBranchRegion(rtx3080ti, moe_rows4));

  // Saturated MoE at rows=8/16 (176..352 CTAs routed + 44 CTAs dense FFN):
  // routed branch already spans multiple waves on GB10 (wave 96) -> no overlap on GB10.
  const engine::BranchOverlapMetrics moe_c2{
      .cta_a = 176, .cta_b = 44, .working_set_bytes = 2U << 20U};
  EXPECT_FALSE(engine::ShouldOverlapBranchRegion(gb10, moe_c2));
  const engine::BranchOverlapMetrics moe_c4{
      .cta_a = 352, .cta_b = 44, .working_set_bytes = 4U << 20U};
  EXPECT_FALSE(engine::ShouldOverlapBranchRegion(gb10, moe_c4));

  // Asymmetric MoE (128 CTAs routed + 16 CTAs shared expert):
  // - GB10 (wave 96): routed branch exceeds 1 wave -> no overlap.
  // - RTX 3080 Ti (wave 160): 128 + 16 = 144 <= 160 -> overlaps.
  const engine::BranchOverlapMetrics moe_small_shared{
      .cta_a = 128, .cta_b = 16, .working_set_bytes = 2U << 20U};
  EXPECT_FALSE(engine::ShouldOverlapBranchRegion(gb10, moe_small_shared));
  EXPECT_TRUE(engine::ShouldOverlapBranchRegion(rtx3080ti, moe_small_shared));

  // Large working set (8 MiB): exceeds RTX 3080 Ti 6 MiB L2, fits GB10 24 MiB L2.
  const engine::BranchOverlapMetrics large_ws{
      .cta_a = 32, .cta_b = 32, .working_set_bytes = 8U << 20U};
  EXPECT_TRUE(engine::ShouldOverlapBranchRegion(gb10, large_ws));
  EXPECT_FALSE(engine::ShouldOverlapBranchRegion(rtx3080ti, large_ws));
}

TEST(KernelAutotuneTest, PeakRooflineEstimationAndFakeDeviceTiming) {
  const double gb10_bw = providers::EstimatePeakBandwidthGbps(12, 1, 0, 0, true);
  EXPECT_NEAR(gb10_bw, 273.0, 1.0);
  const auto gb10_tops = providers::EstimatePeakTops(12, 1, 48, 2400000);
  EXPECT_GT(gb10_tops.bf16, 100.0);
  EXPECT_GT(gb10_tops.fp8, gb10_tops.bf16);
  EXPECT_GT(gb10_tops.fp4, gb10_tops.fp8);

  const double rtx_bw = providers::EstimatePeakBandwidthGbps(8, 6, 9501000, 384, false);
  EXPECT_GT(rtx_bw, 900.0);
  const auto rtx_tops = providers::EstimatePeakTops(8, 6, 80, 1665000);
  EXPECT_GT(rtx_tops.bf16, 60.0);
  EXPECT_NEAR(rtx_tops.int8, 4.0 * rtx_tops.bf16, 1.0e-6);
  EXPECT_DOUBLE_EQ(rtx_tops.fp4, 0.0);

  // GeForce sm_89 also keeps full 2048 INT8 OPS/clk/SM while throttling BF16->FP32 to 512.
  const auto ada_tops = providers::EstimatePeakTops(8, 9, 76, 2505000);
  EXPECT_NEAR(ada_tops.int8, 4.0 * ada_tops.bf16, 1.0e-6);
  EXPECT_NEAR(ada_tops.fp8, 2.0 * ada_tops.bf16, 1.0e-6);

  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  auto stream = dev->execution->CreateStream();
  ASSERT_TRUE(stream.has_value());
  int launches = 0;
  auto elapsed =
      TimeOnDeviceStream(*dev->execution, *stream, 1, 4,
                         [&](providers::NativeStream) -> std::expected<void, std::string> {
                           ++launches;
                           return {};
                         });
  ASSERT_TRUE(elapsed.has_value());
  EXPECT_EQ(launches, 5);
  EXPECT_GE(*elapsed, 0.0);
  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, CliToggleParsing) {
  const std::array<std::string_view, 1> off = {"--no-autotune"};
  auto parsed_off = ParseArguments(off);
  ASSERT_TRUE(parsed_off.has_value());
  EXPECT_FALSE(parsed_off->command.serving.autotune);

  const std::array<std::string_view, 1> on = {"--autotune"};
  auto parsed_on = ParseArguments(on);
  ASSERT_TRUE(parsed_on.has_value());
  EXPECT_TRUE(parsed_on->command.serving.autotune);
}

TEST(KernelAutotuneTest, ServingOptionsAutotuneWiresAndSkipsStartupAutotune) {
  const auto registry = MakeTestMatMulRegistry();
  planner::DeviceFacts device{.device_class = "sm_121", .arch = 121, .multiprocessors = 48};
  const planner::Policy policy{};
  const planner::SelectionView selection(registry, device, policy, false, false);

  const std::vector<AutotuneShapeCandidate> shapes = {
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kF16,
          .weight_layout = format::Layout::kDense,
          .input_encoding = format::Encoding::kF32,
          .input_layout = format::Layout::kDense,
          .output_encoding = format::Encoding::kF32,
          .output_layout = format::Layout::kDense,
          .k = 4096,
          .n = 4096,
      },
  };

  int timer_calls = 0;
  const CandidateTimer timer = [&](std::string_view impl, const AutotuneShapeCandidate&,
                                   std::uint64_t) -> std::expected<double, std::string> {
    ++timer_calls;
    return (impl == "test.matmul.fast_alt") ? 0.40 : 1.00;
  };

  // --no-autotune -> ServingOptions::autotune = false -> skips RunStartupAutotune.
  const std::array<std::string_view, 1> off_args = {"--no-autotune"};
  auto parsed_off = ParseArguments(off_args);
  ASSERT_TRUE(parsed_off.has_value());
  ASSERT_FALSE(parsed_off->command.serving.autotune);

  StartupAutotuneConfig cfg_off{
      .enabled = parsed_off->command.serving.autotune,
      .options = {.rows_to_tune = {1, 4}},
  };
  auto skipped = MaybeRunStartupAutotune(cfg_off, selection, shapes, timer);
  ASSERT_TRUE(skipped.has_value());
  EXPECT_EQ(timer_calls, 0);
  EXPECT_EQ(skipped->shapes_tested, 0U);
  EXPECT_EQ(skipped->candidates_timed, 0U);
  EXPECT_EQ(skipped->winners_found, 0U);
  EXPECT_TRUE(skipped->tuned.empty());

  // --autotune (and default) -> ServingOptions::autotune = true -> wires RunStartupAutotune
  // and populates DeviceFacts::tuned.
  const std::array<std::string_view, 1> on_args = {"--autotune"};
  auto parsed_on = ParseArguments(on_args);
  ASSERT_TRUE(parsed_on.has_value());
  ASSERT_TRUE(parsed_on->command.serving.autotune);

  StartupAutotuneConfig cfg_on{
      .enabled = parsed_on->command.serving.autotune,
      .options = {.rows_to_tune = {1, 4}},
  };
  auto wired = MaybeRunStartupAutotune(cfg_on, selection, shapes, timer);
  ASSERT_TRUE(wired.has_value());
  EXPECT_EQ(timer_calls, 4);
  EXPECT_EQ(wired->shapes_tested, 2U);
  EXPECT_EQ(wired->winners_found, 2U);
  ASSERT_EQ(wired->tuned.size(), 2U);
  EXPECT_EQ(wired->tuned.shapes()[0].implementation, "test.matmul.fast_alt");
  EXPECT_TRUE(wired->tuned.shapes()[0].measured_winner);

  // RunBackendStartupAutotune with enabled = false performs zero probe backend
  // creation and zero VMM allocations.
  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  auto stream = dev->execution->CreateStream();
  ASSERT_TRUE(stream.has_value());
  bool probe_called = false;
  auto backend_skipped = RunBackendStartupAutotune(
      cfg_off, device, registry, policy, shapes, *dev->memory, 0, *dev->execution, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        probe_called = true;
        return std::unexpected("should not be called");
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {});
  ASSERT_TRUE(backend_skipped.has_value());
  EXPECT_FALSE(probe_called);
  EXPECT_TRUE(backend_skipped->tuned.empty());
  EXPECT_EQ(dev->memory->reservations(), 0U);
  EXPECT_EQ(dev->memory->backings(), 0U);
  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, MultiOpDecodePrefillSelectionAndPersistence) {
  static constexpr std::array<format::Encoding, 1> kF16 = {format::Encoding::kF16};
  static constexpr std::array<format::Encoding, 1> kF32 = {format::Encoding::kF32};
  static constexpr std::array<format::Encoding, 1> kI32 = {format::Encoding::kI32};
  static constexpr std::array<format::Layout, 1> kDense = {format::Layout::kDense};
  static constexpr std::array<execution::OperandRule, 3> kMatMulRules = {{
      {.operand = 0, .encodings = kF16, .layouts = kDense},
      {.operand = 1, .encodings = kF32, .layouts = kDense},
      {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
  }};
  static constexpr std::array<execution::OperandRule, 4> kMatMulGluRules = {{
      {.operand = 0, .encodings = kF16, .layouts = kDense},
      {.operand = 1, .encodings = kF16, .layouts = kDense},
      {.operand = 2, .encodings = kF32, .layouts = kDense},
      {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
  }};
  static constexpr std::array<execution::OperandRule, 4> kMatMulIdRules = {{
      {.operand = 0, .encodings = kF16, .layouts = kDense},
      {.operand = 1, .encodings = kF32, .layouts = kDense},
      {.operand = 2, .encodings = kI32, .layouts = kDense},
      {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
  }};
  static constexpr std::array<execution::OperandRule, 4> kAttnRules = {{
      {.operand = 0, .encodings = kF32, .layouts = kDense},
      {.operand = 1, .encodings = kF16, .layouts = kDense},
      {.operand = 2, .encodings = kF16, .layouts = kDense},
      {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
  }};

  std::vector<execution::Implementation> impls;
  auto add_pair = [&](ir::OpKey op, std::string_view def_name, std::string_view alt_name,
                      std::span<const execution::OperandRule> rules) {
    impls.push_back(execution::Implementation{
        .name = std::string(def_name),
        .operation = op,
        .source = "test",
        .revision = "rev1",
        .build = "build1",
        .variant = "default",
        .version = 1,
        .capability =
            execution::Capability{
                .op = op,
                .operands = rules,
                .rung = execution::Rung::kNative,
                .priority = 10,
            },
    });
    impls.push_back(execution::Implementation{
        .name = std::string(alt_name),
        .operation = op,
        .source = "test",
        .revision = "rev1",
        .build = "build1",
        .variant = "alt",
        .version = 1,
        .capability =
            execution::Capability{
                .op = op,
                .operands = rules,
                .rung = execution::Rung::kNative,
                .priority = 5,
            },
    });
  };
  add_pair(ir::Primitive(ir::Op::kMatMul), "mm.def", "mm.alt", kMatMulRules);
  add_pair(ir::Fused(ir::FusedKind::kMatMulGlu), "mmg.def", "mmg.alt", kMatMulGluRules);
  add_pair(ir::Primitive(ir::Op::kMatMulId), "mmi.def", "mmi.alt", kMatMulIdRules);
  add_pair(ir::Primitive(ir::Op::kAttention), "attn.def", "attn.alt", kAttnRules);

  auto reg = execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  planner::DeviceFacts device{
      .device_class = "generic_gpu",
      .arch = 89,
      .features = execution::FeaturesForArch(89),
      .multiprocessors = 80,
  };
  const planner::Policy policy{};
  const planner::SelectionView selection(*reg, device, policy, false, false);

  std::vector<AutotuneShapeCandidate> shapes = {
      {.op = ir::Primitive(ir::Op::kMatMul), .k = 4096, .n = 4096},
      {.op = ir::Fused(ir::FusedKind::kMatMulGlu), .k = 4096, .n = 11008},
      {.op = ir::Primitive(ir::Op::kMatMulId),
       .k = 2048,
       .n = 1024,
       .experts = 8,
       .active_experts = 2},
      {.op = ir::Primitive(ir::Op::kAttention),
       .k = 128,
       .n = 128,
       .heads = 32,
       .kv_heads = 8,
       .kv_len = 512},
  };

  AutotuneOptions opts{};
  // Default rows_to_tune includes decode and prefill buckets {1, 2, 4, 256, 2048}.
  EXPECT_EQ(opts.rows_to_tune, (std::vector<std::uint64_t>{1, 2, 4, 256, 2048}));

  const CandidateTimer timer = [](std::string_view impl, const AutotuneShapeCandidate&,
                                  std::uint64_t rows) -> std::expected<double, std::string> {
    const bool is_alt = impl.ends_with(".alt");
    // Challenger wins on decode (rows <= 4) and large prefill (rows == 2048).
    if (is_alt && (rows <= 4 || rows == 2048)) return 0.50;
    return 1.00;
  };

  auto res = RunStartupAutotune(selection, shapes, timer, opts);
  ASSERT_TRUE(res.has_value());
  EXPECT_EQ(res->shapes_tested, 4U * 5U);
  EXPECT_EQ(res->winners_found, 4U * 4U);  // rows {1, 2, 4, 2048} across 4 ops

  // Persist to cache keyed by (device_class, driver, build_digest) and reload.
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path state =
      std::filesystem::temp_directory_path() / ("llmp-w37f-ka-" + std::to_string(now));
  const KernelAutotuneCacheKey key{
      .device_class = "generic_gpu",
      .driver = "driver-580.0",
      .build_digest = "build-abc123",
  };
  ASSERT_TRUE(SaveKernelAutotuneCache(state, key, res->tuned).has_value());
  const auto loaded = LoadKernelAutotuneCache(state, key);
  ASSERT_TRUE(loaded.has_value());
  EXPECT_EQ(loaded->size(), res->tuned.size());
  EXPECT_EQ(loaded->shapes()[0].implementation, res->tuned.shapes()[0].implementation);
  EXPECT_TRUE(loaded->shapes()[0].measured_winner);

  // Stale key (different build_digest) misses cleanly.
  const KernelAutotuneCacheKey stale_key{
      .device_class = "generic_gpu",
      .driver = "driver-580.0",
      .build_digest = "build-other",
  };
  EXPECT_FALSE(LoadKernelAutotuneCache(state, stale_key).has_value());

  // Corrupt cache file falls back cleanly to nullopt.
  {
    std::ofstream bad(KernelAutotuneCachePath(state, key));
    bad << "{corrupt";
  }
  EXPECT_FALSE(LoadKernelAutotuneCache(state, key).has_value());

  std::filesystem::remove_all(state);
}

TEST(KernelAutotuneTest, BackendStartupAutotuneAccountsVmmBudgetAndRacesAllSupportedOps) {
  static constexpr std::array<format::Encoding, 1> kF16 = {format::Encoding::kF16};
  static constexpr std::array<format::Encoding, 1> kF32 = {format::Encoding::kF32};
  static constexpr std::array<format::Encoding, 1> kI32 = {format::Encoding::kI32};
  static constexpr std::array<format::Layout, 1> kDense = {format::Layout::kDense};
  static constexpr std::array<execution::OperandRule, 3> kMatMulRules = {{
      {.operand = 0, .encodings = kF16, .layouts = kDense},
      {.operand = 1, .encodings = kF32, .layouts = kDense},
      {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
  }};
  static constexpr std::array<execution::OperandRule, 4> kMatMulGluRules = {{
      {.operand = 0, .encodings = kF16, .layouts = kDense},
      {.operand = 1, .encodings = kF16, .layouts = kDense},
      {.operand = 2, .encodings = kF32, .layouts = kDense},
      {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
  }};
  static constexpr std::array<execution::OperandRule, 4> kMatMulIdRules = {{
      {.operand = 0, .encodings = kF16, .layouts = kDense},
      {.operand = 1, .encodings = kF32, .layouts = kDense},
      {.operand = 2, .encodings = kI32, .layouts = kDense},
      {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
  }};
  static constexpr std::array<execution::OperandRule, 4> kAttnRules = {{
      {.operand = 0, .encodings = kF32, .layouts = kDense},
      {.operand = 1, .encodings = kF16, .layouts = kDense},
      {.operand = 2, .encodings = kF16, .layouts = kDense},
      {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
  }};

  std::vector<execution::Implementation> impls;
  auto add_pair = [&](ir::OpKey op, std::string_view def_name, std::string_view alt_name,
                      std::span<const execution::OperandRule> rules) {
    for (const auto& [name, prio] : std::array<std::pair<std::string_view, std::uint16_t>, 2>{
             {{def_name, 10}, {alt_name, 5}}}) {
      impls.push_back(execution::Implementation{
          .name = std::string(name),
          .operation = op,
          .source = "test",
          .revision = "rev1",
          .build = "build1",
          .variant = "v",
          .version = 1,
          .capability =
              execution::Capability{
                  .op = op, .operands = rules, .rung = execution::Rung::kNative, .priority = prio},
      });
    }
  };
  add_pair(ir::Primitive(ir::Op::kMatMul), "mm.def", "mm.alt", kMatMulRules);
  add_pair(ir::Fused(ir::FusedKind::kMatMulGlu), "mmg.def", "mmg.alt", kMatMulGluRules);
  add_pair(ir::Primitive(ir::Op::kMatMulId), "mmi.def", "mmi.alt", kMatMulIdRules);
  add_pair(ir::Primitive(ir::Op::kAttention), "attn.def", "attn.alt", kAttnRules);

  auto reg = execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  planner::DeviceFacts device{
      .device_class = "test_gpu",
      .arch = 89,
      .features = execution::FeaturesForArch(89),
      .multiprocessors = 80,
  };
  const planner::Policy policy{};

  std::vector<AutotuneShapeCandidate> shapes = {
      {.op = ir::Primitive(ir::Op::kMatMul), .k = 128, .n = 128},
      {.op = ir::Fused(ir::FusedKind::kMatMulGlu), .k = 128, .n = 128},
      {.op = ir::Primitive(ir::Op::kMatMulId),
       .k = 128,
       .n = 128,
       .experts = 4,
       .active_experts = 2},
      {.op = ir::Primitive(ir::Op::kAttention),
       .k = 64,
       .n = 64,
       .heads = 4,
       .kv_heads = 2,
       .kv_len = 64},
  };

  struct FakeLaunch final : kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };

  struct FakeProgram final : kernels::StepProgram {
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 1; }
    std::span<const kernels::InputSlot> inputs() const override { return {}; }
    std::span<const kernels::OutputSlot> outputs() const override { return {}; }
    std::span<const kernels::TensorUse> tensors() const override { return {}; }
    std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch&) override { return {}; }
    std::expected<void, kernels::StepFailure> Run(kernels::StepLaunch&,
                                                  providers::NativeStream) const override {
      return {};
    }
  };

  struct FakeProbeBackend final : kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    std::vector<ir::OpKey>& lowered_ops;
    std::vector<std::string>& lowered_impls;

    FakeProbeBackend(const execution::Registry& r, planner::DeviceFacts d,
                     std::vector<ir::OpKey>& ops, std::vector<std::string>& impl_names)
        : reg_ref(r), dev_facts(std::move(d)), lowered_ops(ops), lowered_impls(impl_names) {}

    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend b;
      b.lower = [this](const kernels::LowerInput& in)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        // Enforce the exact ggml/lower.cc:11588 typed-ports contract,
        // ggml/lower.cc:1202 listed-weights contract, and stateless no-kState contract.
        if (!std::ranges::equal(in.io.inputs, in.plan.graph.inputs()) ||
            !std::ranges::equal(in.io.outputs, in.plan.graph.outputs()) || in.io.inputs.empty() ||
            in.io.outputs.empty()) {
          return std::unexpected("lowering needs the graph's exact typed ports");
        }
        for (const auto& node : in.plan.graph.nodes()) {
          if (node.key.op == ir::Op::kState && !in.token) {
            return std::unexpected("stateless GGML refuses state in the source graph");
          }
          if (node.key.op == ir::Op::kWeight) {
            const ir::TensorId tid = node.out[0];
            const bool listed =
                std::ranges::any_of(in.io.weights, [&](const components::StepWeight& w) {
                  return w.tensor == tid && !w.parts.empty();
                });
            if (!listed) {
              return std::unexpected("a weight the step does not list");
            }
          }
        }
        if (!in.plan.steps.empty()) {
          const auto& impl = reg_ref.at(in.plan.steps[0].implementation);
          lowered_ops.push_back(impl.operation);
          lowered_impls.push_back(impl.name);
        }
        return std::make_unique<FakeProgram>();
      };
      return b;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<FakeLaunch>();
    }
  };

  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  auto stream = dev->execution->CreateStream();
  ASSERT_TRUE(stream.has_value());

  StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {1}},
  };

  // 1) When node VMM budget refuses the temporary allocation, probing is
  // skipped cleanly with zero VMM reservations or backings.
  std::vector<ir::OpKey> skipped_ops;
  std::vector<std::string> skipped_impls;
  std::uint64_t refused_bytes = 0;
  std::uint64_t released_on_refuse = 0;
  auto refused = RunBackendStartupAutotune(
      cfg, device, *reg, policy, shapes, *dev->memory, 0, *dev->execution, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        return std::make_unique<FakeProbeBackend>(*reg, device, skipped_ops, skipped_impls);
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {},
      [&](std::uint64_t bytes) {
        refused_bytes = bytes;
        return false;
      },
      [&](std::uint64_t bytes) { released_on_refuse += bytes; });
  ASSERT_TRUE(refused.has_value()) << refused.error();
  EXPECT_GT(refused_bytes, 0U);
  EXPECT_EQ(released_on_refuse, 0U);
  EXPECT_EQ(refused->shapes_tested, 0U);
  EXPECT_EQ(refused->candidates_timed, 0U);
  EXPECT_TRUE(skipped_ops.empty());
  EXPECT_EQ(dev->memory->reservations(), 0U);
  EXPECT_EQ(dev->memory->backings(), 0U);

  // 2) When node VMM budget accepts the allocation, all 4 supported ops
  // (kMatMul, kMatMulGlu, kMatMulId, kAttention) and all 8 candidates
  // (including challengers like attn.alt) lower and race, then release VMM budget.
  std::vector<ir::OpKey> lowered_ops;
  std::vector<std::string> lowered_impls;
  std::uint64_t charged_bytes = 0;
  std::uint64_t released_bytes = 0;
  int reserve_calls = 0;
  auto raced = RunBackendStartupAutotune(
      cfg, device, *reg, policy, shapes, *dev->memory, 0, *dev->execution, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        return std::make_unique<FakeProbeBackend>(*reg, device, lowered_ops, lowered_impls);
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {},
      [&](std::uint64_t bytes) {
        if (reserve_calls == 0) {
          EXPECT_EQ(dev->memory->reservations(), 0U);
          EXPECT_EQ(dev->memory->backings(), 0U);
        }
        ++reserve_calls;
        charged_bytes += bytes;
        return true;
      },
      [&](std::uint64_t bytes) {
        released_bytes += bytes;
        if (released_bytes == charged_bytes) {
          EXPECT_EQ(dev->memory->reservations(), 0U);
          EXPECT_EQ(dev->memory->backings(), 0U);
        }
      });
  ASSERT_TRUE(raced.has_value()) << raced.error();
  EXPECT_GT(charged_bytes, 0U);
  EXPECT_EQ(released_bytes, charged_bytes);
  EXPECT_GE(reserve_calls, 3);  // Initial VMM pool + MoE host_ids charges.
  EXPECT_EQ(raced->shapes_tested, 4U);
  EXPECT_EQ(raced->candidates_timed, 8U);
  const auto has_op = [&](ir::OpKey op) {
    return std::ranges::find(lowered_ops, op) != lowered_ops.end();
  };
  const auto has_impl = [&](std::string_view name) {
    return std::ranges::find(lowered_impls, name) != lowered_impls.end();
  };
  EXPECT_TRUE(has_op(ir::Primitive(ir::Op::kMatMul)));
  EXPECT_TRUE(has_op(ir::Fused(ir::FusedKind::kMatMulGlu)));
  EXPECT_TRUE(has_op(ir::Primitive(ir::Op::kMatMulId)));
  EXPECT_TRUE(has_op(ir::Primitive(ir::Op::kAttention)));
  for (const std::string_view expected :
       {"mm.def", "mm.alt", "mmg.def", "mmg.alt", "mmi.def", "mmi.alt", "attn.def", "attn.alt"}) {
    EXPECT_TRUE(has_impl(expected)) << "candidate did not lower: " << expected;
  }
  EXPECT_EQ(dev->memory->reservations(), 0U);
  EXPECT_EQ(dev->memory->backings(), 0U);
  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, BackendStartupAutotunePinsVmmAndBudgetOnFailedCompletionFence) {
  const auto reg = MakeTestMatMulRegistry();
  planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  planner::Policy policy{};

  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
      },
  };

  struct FakeLaunch final : kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct FakeProgram final : kernels::StepProgram {
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 1; }
    std::span<const kernels::InputSlot> inputs() const override { return {}; }
    std::span<const kernels::OutputSlot> outputs() const override { return {}; }
    std::span<const kernels::TensorUse> tensors() const override { return {}; }
    std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch&) override { return {}; }
    std::expected<void, kernels::StepFailure> Run(kernels::StepLaunch&,
                                                  providers::NativeStream) const override {
      return {};
    }
  };
  struct TrackingProbeBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    int& release_workspaces_calls;

    TrackingProbeBackend(const execution::Registry& r, planner::DeviceFacts d, int& releases)
        : reg_ref(r), dev_facts(std::move(d)), release_workspaces_calls(releases) {}

    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend b;
      b.lower = [](const kernels::LowerInput& in)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        if (!std::ranges::equal(in.io.inputs, in.plan.graph.inputs()) ||
            !std::ranges::equal(in.io.outputs, in.plan.graph.outputs())) {
          return std::unexpected("lowering needs the graph's exact typed ports");
        }
        return std::make_unique<FakeProgram>();
      };
      return b;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override { ++release_workspaces_calls; }
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<FakeLaunch>();
    }
  };

  struct FailingFenceExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    bool fail_record = false;
    bool fail_query = false;

    explicit FailingFenceExecution(providers::DeviceExecution& e, bool fr, bool fq)
        : inner(e), fail_record(fr), fail_query(fq) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
      if (fail_record) {
        return std::unexpected(providers::Failure{.error = providers::ProviderError::kUnknown,
                                                  .detail = "injected Record failure"});
      }
      return inner.Record(s);
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      if (fail_query) {
        return std::unexpected(providers::Failure{.error = providers::ProviderError::kUnknown,
                                                  .detail = "injected Query failure"});
      }
      return inner.Query(f);
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };

  for (const bool fail_record : {true, false}) {
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    auto stream = dev->execution->CreateStream();
    ASSERT_TRUE(stream.has_value());
    FailingFenceExecution failing_exec(*dev->execution, fail_record, !fail_record);

    int workspace_releases = 0;
    std::uint64_t charged_bytes = 0;
    std::uint64_t released_bytes = 0;
    StartupAutotuneConfig cfg{
        .enabled = true,
        .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {1}},
    };
    auto res = RunBackendStartupAutotune(
        cfg, device, reg, policy, shapes, *dev->memory, 0, failing_exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<TrackingProbeBackend>(reg, device, workspace_releases);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          charged_bytes = bytes;
          return true;
        },
        [&](std::uint64_t bytes) { released_bytes += bytes; });
    EXPECT_FALSE(res.has_value()) << "fail_record=" << fail_record;
    EXPECT_GT(charged_bytes, 0U);
    EXPECT_EQ(released_bytes, 0U) << "budget must stay pinned on failed completion fence";
    EXPECT_EQ(workspace_releases, 0) << "workspaces must stay bound on failed completion fence";
    EXPECT_EQ(dev->memory->reservations(), 1U)
        << "VMM reservation must stay pinned on failed completion fence";
    EXPECT_EQ(dev->memory->backings(), 1U)
        << "VMM backing must stay pinned on failed completion fence";
  }
}

TEST(KernelAutotuneTest, CacheAndMergePreserveDistinctOpsWithIdenticalDimensions) {
  const auto temp_dir =
      std::filesystem::temp_directory_path() / ("llmp-autotune-ops-" + std::to_string(::getpid()));
  std::filesystem::remove_all(temp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{temp_dir};

  const KernelAutotuneCacheKey key{
      .device_class = "sm_121",
      .driver = "580.178.04",
      .build_digest = "test-distinct-ops",
  };

  execution::TunedShape mm{};
  mm.rows = 4;
  mm.k = 4096;
  mm.n = 4096;
  mm.weight_encoding = format::Encoding::kF16;
  mm.output_encoding = format::Encoding::kF32;
  mm.measured_winner = true;
  mm.op = ir::Primitive(ir::Op::kMatMul);

  execution::TunedShape mmg = mm;
  mmg.op = ir::Fused(ir::FusedKind::kMatMulGlu);

  execution::TunedShape attn_a{};
  attn_a.rows = 1;
  attn_a.k = 128;
  attn_a.n = 128;
  attn_a.weight_encoding = format::Encoding::kF16;
  attn_a.output_encoding = format::Encoding::kF32;
  attn_a.measured_winner = true;
  attn_a.op = ir::Primitive(ir::Op::kAttention);
  attn_a.heads = 32;
  attn_a.kv_heads = 8;

  execution::TunedShape attn_b = attn_a;
  attn_b.heads = 16;
  attn_b.kv_heads = 4;

  OwnedTunedShapes first;
  first.Add("mm.winner", mm, 1.15F);
  first.Add("attn.h32", attn_a, 1.10F);
  ASSERT_TRUE(SaveKernelAutotuneCache(temp_dir, key, first).has_value());

  OwnedTunedShapes second;
  second.Add("mmg.winner", mmg, 1.25F);
  second.Add("attn.h16", attn_b, 1.20F);
  ASSERT_TRUE(SaveKernelAutotuneCache(temp_dir, key, second).has_value());

  auto loaded = LoadKernelAutotuneCache(temp_dir, key);
  ASSERT_TRUE(loaded.has_value());
  ASSERT_EQ(loaded->size(), 4U);

  const auto find_impl = [&](std::string_view name) -> const execution::TunedShape* {
    for (const auto& s : loaded->shapes()) {
      if (s.implementation == name) return &s;
    }
    return nullptr;
  };
  const auto* got_mm = find_impl("mm.winner");
  const auto* got_mmg = find_impl("mmg.winner");
  const auto* got_attn_a = find_impl("attn.h32");
  const auto* got_attn_b = find_impl("attn.h16");
  ASSERT_NE(got_mm, nullptr);
  ASSERT_NE(got_mmg, nullptr);
  ASSERT_NE(got_attn_a, nullptr);
  ASSERT_NE(got_attn_b, nullptr);
  EXPECT_EQ(got_mm->op, ir::Primitive(ir::Op::kMatMul));
  EXPECT_EQ(got_mmg->op, ir::Fused(ir::FusedKind::kMatMulGlu));
  EXPECT_EQ(got_attn_a->op, ir::Primitive(ir::Op::kAttention));
  EXPECT_EQ(got_attn_a->heads, 32U);
  EXPECT_EQ(got_attn_a->kv_heads, 8U);
  EXPECT_EQ(got_attn_b->heads, 16U);
  EXPECT_EQ(got_attn_b->kv_heads, 4U);

  // Verify MatchesTunedShape never cross-matches kMatMul and kMatMulGlu.
  const std::array<execution::OperandFormat, 2> mm_ops{{
      {.operand = 0, .encoding = format::Encoding::kF16},
      {.operand = execution::kOutputOperand, .encoding = format::Encoding::kF32},
  }};
  execution::CapabilityQuery mm_q{};
  mm_q.op = ir::Primitive(ir::Op::kMatMul);
  mm_q.operands = mm_ops;
  mm_q.rows = 4;
  mm_q.k = 4096;
  mm_q.n = 4096;
  EXPECT_TRUE(execution::MatchesTunedShape(*got_mm, "mm.winner", mm_q));
  EXPECT_FALSE(execution::MatchesTunedShape(*got_mmg, "mmg.winner", mm_q));

  execution::CapabilityQuery mmg_q = mm_q;
  mmg_q.op = ir::Fused(ir::FusedKind::kMatMulGlu);
  EXPECT_FALSE(execution::MatchesTunedShape(*got_mm, "mm.winner", mmg_q));
  EXPECT_TRUE(execution::MatchesTunedShape(*got_mmg, "mmg.winner", mmg_q));
}

TEST(KernelAutotuneTest, StartupCapEnforcedWhenNodeBudgetZero) {
  // Exact production startup order: node.budget() == 0 with automatic_startup_cap > 0.
  int host_charge_calls = 0;
  const auto host_charge = [&](std::uint64_t) {
    ++host_charge_calls;
    return true;
  };
  constexpr std::uint64_t kCap = std::uint64_t{64} << 20U;
  constexpr std::uint64_t kOcc = std::uint64_t{48} << 20U;
  constexpr std::uint64_t kHost = std::uint64_t{8} << 20U;
  // Remaining headroom under automatic_startup_cap is 8 MiB.
  EXPECT_FALSE(TryReserveStartupAutotuneBudget(0, kCap, kOcc, kHost, 0, 0, std::uint64_t{9} << 20U,
                                               host_charge));
  EXPECT_EQ(host_charge_calls, 0);
  EXPECT_TRUE(TryReserveStartupAutotuneBudget(0, kCap, kOcc, kHost, 0, 0, std::uint64_t{8} << 20U,
                                              host_charge));
  EXPECT_EQ(host_charge_calls, 1);

  // Also verify RunBackendStartupAutotune wired through TryReserveStartupAutotuneBudget
  // refuses VMM allocation when automatic_startup_cap is tight and node_budget == 0.
  const auto reg = MakeTestMatMulRegistry();
  planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  planner::Policy policy{};
  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
      },
  };
  struct MinimalBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    MinimalBackend(const execution::Registry& r, planner::DeviceFacts d)
        : reg_ref(r), dev_facts(std::move(d)) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override { return {}; }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::unexpected("unused");
    }
  };

  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  auto stream = dev->execution->CreateStream();
  ASSERT_TRUE(stream.has_value());
  StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {1}},
  };
  int try_charge_calls = 0;
  auto res = RunBackendStartupAutotune(
      cfg, device, reg, policy, shapes, *dev->memory, 0, *dev->execution, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        return std::make_unique<MinimalBackend>(reg, device);
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {},
      [&](std::uint64_t bytes) {
        return TryReserveStartupAutotuneBudget(/*node_budget=*/0,
                                               /*startup_cap=*/std::uint64_t{8} << 20U,
                                               /*occupancy=*/std::uint64_t{4} << 20U,
                                               /*host_counted=*/0, /*token_charged=*/0,
                                               /*request_charged=*/0, bytes, [&](std::uint64_t) {
                                                 ++try_charge_calls;
                                                 return true;
                                               });
      },
      [](std::uint64_t) {});
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(try_charge_calls, 0);
  EXPECT_EQ(res->shapes_tested, 0U);
  EXPECT_EQ(dev->memory->reservations(), 0U);
  EXPECT_EQ(dev->memory->backings(), 0U);
  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, TransientQueryFailureRecoversOriginalFenceAndAllowsDestroyStream) {
  struct TransientQueryExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    int fail_queries_remaining = 0;

    TransientQueryExecution(providers::DeviceExecution& e, int failures)
        : inner(e), fail_queries_remaining(failures) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
      return inner.Record(s);
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      if (fail_queries_remaining > 0) {
        --fail_queries_remaining;
        return std::unexpected(providers::Failure{.error = providers::ProviderError::kUnknown,
                                                  .detail = "transient Query failure"});
      }
      return inner.Query(f);
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };

  // (a) Direct TimeOnDeviceStream with 1 transient Query failure: PendingSyncGuard
  // retries the original fence ID, releases it cleanly, and DestroyStream succeeds.
  {
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    auto stream = dev->execution->CreateStream();
    ASSERT_TRUE(stream.has_value());
    TransientQueryExecution exec(*dev->execution, /*failures=*/1);
    auto timed = TimeOnDeviceStream(
        exec, *stream, 1, 1,
        [](providers::NativeStream) -> std::expected<void, std::string> { return {}; });
    EXPECT_FALSE(timed.has_value());
    EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
  }

  // (b) RunBackendStartupAutotune with 1 transient Query failure on FillAsync fence:
  // Recovery wait retries and releases the original fence, frees VMM/budget, and
  // DestroyStream succeeds; returns a valid empty AutotuneResult (recoverable,
  // not a fatal model-construction abort).
  {
    const auto reg = MakeTestMatMulRegistry();
    planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
    planner::Policy policy{};
    const std::vector<AutotuneShapeCandidate> shapes{
        AutotuneShapeCandidate{
            .op = ir::Primitive(ir::Op::kMatMul),
            .weight_encoding = format::Encoding::kF16,
            .input_encoding = format::Encoding::kF32,
            .output_encoding = format::Encoding::kF32,
            .k = 64,
            .n = 64,
        },
    };
    struct MinimalBackend final : public kernels::DeviceBackend {
      const execution::Registry& reg_ref;
      planner::DeviceFacts dev_facts;
      MinimalBackend(const execution::Registry& r, planner::DeviceFacts d)
          : reg_ref(r), dev_facts(std::move(d)) {}
      std::uint64_t library_workspace_bytes() const override { return 4096; }
      std::uint64_t persistent_bytes() const override { return 0; }
      std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
      const execution::Registry& registry() const override { return reg_ref; }
      const planner::DeviceFacts& device() const override { return dev_facts; }
      kernels::StepBackend Backend() override { return {}; }
      std::expected<void, std::string> FundConstruction(
          std::function<bool(std::uint64_t)>, std::function<void(std::uint64_t)>) override {
        return {};
      }
      std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                               std::function<bool(std::uint64_t)>,
                                               std::function<void(std::uint64_t)>,
                                               kernels::DeclaredDefaults) override {
        return {};
      }
      std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
        return {};
      }
      void ReleaseWorkspaces() override {}
      std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(
          providers::AddressRange, bool) override {
        return std::unexpected("unused");
      }
    };

    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    auto stream = dev->execution->CreateStream();
    ASSERT_TRUE(stream.has_value());
    TransientQueryExecution exec(*dev->execution, /*failures=*/1);
    std::uint64_t charged = 0;
    std::uint64_t released = 0;
    StartupAutotuneConfig cfg{
        .enabled = true,
        .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {1}},
    };
    auto res = RunBackendStartupAutotune(
        cfg, device, reg, policy, shapes, *dev->memory, 0, exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<MinimalBackend>(reg, device);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          charged = bytes;
          return true;
        },
        [&](std::uint64_t bytes) { released += bytes; });
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_TRUE(res->tuned.empty());
    EXPECT_FALSE(res->last_error.empty());
    EXPECT_GT(charged, 0U);
    EXPECT_EQ(released, charged);
    EXPECT_EQ(dev->memory->reservations(), 0U);
    EXPECT_EQ(dev->memory->backings(), 0U);
    EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
  }
}

TEST(KernelAutotuneTest, CacheAndMergePreserveAttentionKvLenAndMoeExperts) {
  const auto temp_dir = std::filesystem::temp_directory_path() /
                        ("llmp-autotune-kv-moe-" + std::to_string(::getpid()));
  std::filesystem::remove_all(temp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{temp_dir};

  const KernelAutotuneCacheKey key{
      .device_class = "sm_121",
      .driver = "580.196.07",
      .build_digest = "test-kv-moe-keys",
  };

  execution::TunedShape attn_short{};
  attn_short.rows = 1;
  attn_short.k = 128;
  attn_short.n = 128;
  attn_short.weight_encoding = format::Encoding::kF32;
  attn_short.output_encoding = format::Encoding::kF32;
  attn_short.measured_winner = true;
  attn_short.op = ir::Primitive(ir::Op::kAttention);
  attn_short.heads = 32;
  attn_short.kv_heads = 8;
  attn_short.kv_len = 64;

  execution::TunedShape attn_long = attn_short;
  attn_long.kv_len = 8192;

  execution::TunedShape moe_small{};
  moe_small.rows = 4;
  moe_small.k = 2048;
  moe_small.n = 1024;
  moe_small.weight_encoding = format::Encoding::kF16;
  moe_small.output_encoding = format::Encoding::kF32;
  moe_small.measured_winner = true;
  moe_small.op = ir::Primitive(ir::Op::kMatMulId);
  moe_small.experts = 8;
  moe_small.active_experts = 2;

  execution::TunedShape moe_large = moe_small;
  moe_large.experts = 128;
  moe_large.active_experts = 8;

  OwnedTunedShapes batch1;
  batch1.Add("attn.short", attn_short, 1.12F);
  batch1.Add("moe.e8_k2", moe_small, 1.18F);
  ASSERT_TRUE(SaveKernelAutotuneCache(temp_dir, key, batch1).has_value());

  OwnedTunedShapes batch2;
  batch2.Add("attn.long", attn_long, 1.25F);
  batch2.Add("moe.e128_k8", moe_large, 1.31F);
  ASSERT_TRUE(SaveKernelAutotuneCache(temp_dir, key, batch2).has_value());

  auto loaded = LoadKernelAutotuneCache(temp_dir, key);
  ASSERT_TRUE(loaded.has_value());
  ASSERT_EQ(loaded->size(), 4U);

  const auto find_impl = [&](std::string_view name) -> const execution::TunedShape* {
    for (const auto& s : loaded->shapes()) {
      if (s.implementation == name) return &s;
    }
    return nullptr;
  };
  const auto* got_short = find_impl("attn.short");
  const auto* got_long = find_impl("attn.long");
  const auto* got_small = find_impl("moe.e8_k2");
  const auto* got_large = find_impl("moe.e128_k8");
  ASSERT_NE(got_short, nullptr);
  ASSERT_NE(got_long, nullptr);
  ASSERT_NE(got_small, nullptr);
  ASSERT_NE(got_large, nullptr);
  EXPECT_EQ(got_short->kv_len, 64U);
  EXPECT_EQ(got_long->kv_len, 8192U);
  EXPECT_EQ(got_small->experts, 8U);
  EXPECT_EQ(got_small->active_experts, 2U);
  EXPECT_EQ(got_large->experts, 128U);
  EXPECT_EQ(got_large->active_experts, 8U);

  // MatchesTunedShape discriminates kv_len for kAttention and experts/active_experts for kMatMulId.
  const std::array<execution::OperandFormat, 3> attn_short_ops{{
      {.operand = 0, .encoding = format::Encoding::kF32, .ne = {128, 1, 32, 1}},
      {.operand = 1, .encoding = format::Encoding::kF16, .ne = {128, 64, 8, 1}},
      {.operand = execution::kOutputOperand, .encoding = format::Encoding::kF32},
  }};
  execution::CapabilityQuery attn_q{};
  attn_q.op = ir::Primitive(ir::Op::kAttention);
  attn_q.operands = attn_short_ops;
  attn_q.rows = 1;
  attn_q.k = 128;
  attn_q.n = 128;
  EXPECT_TRUE(execution::MatchesTunedShape(*got_short, "attn.short", attn_q));
  EXPECT_FALSE(execution::MatchesTunedShape(*got_long, "attn.long", attn_q));

  const std::array<execution::OperandFormat, 3> moe_large_ops{{
      {.operand = 0, .encoding = format::Encoding::kF16, .ne = {2048, 1024, 128, 1}},
      {.operand = 2, .encoding = format::Encoding::kI32, .ne = {8, 4, 1, 1}},
      {.operand = execution::kOutputOperand, .encoding = format::Encoding::kF32},
  }};
  execution::CapabilityQuery moe_q{};
  moe_q.op = ir::Primitive(ir::Op::kMatMulId);
  moe_q.operands = moe_large_ops;
  moe_q.rows = 4;
  moe_q.k = 2048;
  moe_q.n = 1024;
  EXPECT_FALSE(execution::MatchesTunedShape(*got_small, "moe.e8_k2", moe_q));
  EXPECT_TRUE(execution::MatchesTunedShape(*got_large, "moe.e128_k8", moe_q));
}

TEST(KernelAutotuneTest, ExtractLayer0AutotuneShapesSynthesizesFusedGlu) {
  ir::Builder builder;
  builder.SetOwner(0);
  const format::TensorFormat w_fmt{
      .encoding = format::Encoding::kF16,
      .layout = format::Layout::kDense,
      .shape = format::Shape{.ne = {2048, 4096, 1, 1}, .rank = 2},
  };
  const format::TensorFormat x_fmt{
      .encoding = format::Encoding::kF32,
      .layout = format::Layout::kDense,
      .shape = format::Shape{.ne = {2048, 1, 1, 1}, .rank = 2},
  };
  const auto w_gate = builder.Weight(w_fmt, ir::WeightRef{.component = 0, .layer = 0});
  const auto w_up = builder.Weight(w_fmt, ir::WeightRef{.component = 1, .layer = 0});
  const auto x = builder.Input(x_fmt);
  const auto gate = builder.MatMul(w_gate, x);
  const auto up = builder.MatMul(w_up, x);
  const auto glu = builder.Glu(gate, up, ir::GluParams{.kind = ir::GluKind::kSwiGlu});
  builder.Output(glu);
  auto graph = std::move(builder).Finish();
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;

  const auto shapes = ExtractLayer0AutotuneShapes(*graph);
  const bool has_mm = std::ranges::any_of(shapes, [](const AutotuneShapeCandidate& c) {
    return c.op == ir::Primitive(ir::Op::kMatMul) && c.k == 2048 && c.n == 4096;
  });
  const bool has_glu = std::ranges::any_of(shapes, [](const AutotuneShapeCandidate& c) {
    return c.op == ir::Fused(ir::FusedKind::kMatMulGlu) && c.k == 2048 && c.n == 4096;
  });
  EXPECT_TRUE(has_mm);
  EXPECT_TRUE(has_glu);
}

TEST(KernelAutotuneTest, BackendStartupAutotuneRecoversFromVmmCreateFailureBeforeGpuSubmission) {
  struct FailingCreateVmm final : public providers::VmmProvider {
    std::vector<providers::AllocationClass> classes;
    std::uint64_t next_base = 0x10000000ULL;
    explicit FailingCreateVmm(const providers::VmmProvider& v)
        : providers::VmmProvider(v.Granularity()),
          classes(v.Classes().begin(), v.Classes().end()) {}
    std::span<const providers::AllocationClass> Classes() const override { return classes; }
    std::expected<std::uint64_t, providers::Failure> DoReserve(base::Bytes size) override {
      const std::uint64_t base = next_base;
      next_base += size.value();
      return base;
    }
    std::expected<void, providers::Failure> DoFree(std::uint64_t, base::Bytes) override {
      return {};
    }
    std::expected<Handle, providers::Failure> DoCreate(const providers::AllocationClass&,
                                                       base::Bytes) override {
      return std::unexpected(providers::Failure{
          .error = providers::ProviderError::kOutOfMemory,
          .detail = "simulated VMM Create OOM",
      });
    }
    std::expected<void, providers::Failure> DoRelease(Handle, base::Bytes) override { return {}; }
    std::expected<void, providers::Failure> DoMap(std::uint64_t, base::Bytes, Handle) override {
      return {};
    }
    std::expected<void, providers::Failure> DoSetAccess(std::uint64_t, base::Bytes,
                                                        providers::Access, bool) override {
      return {};
    }
    std::expected<void, providers::Failure> DoUnmap(std::uint64_t, base::Bytes) override {
      return {};
    }
  };

  struct MinimalBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    MinimalBackend(const execution::Registry& r, planner::DeviceFacts d)
        : reg_ref(r), dev_facts(std::move(d)) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override { return {}; }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::unexpected("unused");
    }
  };

  const auto reg = MakeTestMatMulRegistry();
  planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  planner::Policy policy{};
  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
      },
  };

  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  auto stream = dev->execution->CreateStream();
  ASSERT_TRUE(stream.has_value());
  FailingCreateVmm failing_vmm(*dev->memory);
  std::uint64_t charged = 0;
  std::uint64_t released = 0;
  StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {1}},
  };
  auto res = RunBackendStartupAutotune(
      cfg, device, reg, policy, shapes, failing_vmm, 0, *dev->execution, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        return std::make_unique<MinimalBackend>(reg, device);
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {},
      [&](std::uint64_t bytes) {
        charged = bytes;
        return true;
      },
      [&](std::uint64_t bytes) { released += bytes; });
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_TRUE(res->tuned.empty());
  EXPECT_NE(res->last_error.find("autotune Create"), std::string::npos);
  EXPECT_GT(charged, 0U);
  EXPECT_EQ(released, charged);
  EXPECT_EQ(failing_vmm.reservations(), 0U);
  EXPECT_EQ(failing_vmm.backings(), 0U);
  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, QueryCandidatesForShapePopulatesNaturalStridesForAllOps) {
  auto make_stride_checking_impl = [](std::string name, ir::OpKey op, std::uint16_t priority) {
    execution::Implementation impl{};
    impl.name = std::move(name);
    impl.operation = op;
    impl.source = "test";
    impl.revision = "1";
    impl.build = "test";
    impl.variant = "v1";
    impl.version = 1;
    execution::Capability cap{};
    cap.op = op;
    cap.rung = execution::Rung::kNative;
    cap.priority = priority;
    cap.accepts = +[](const execution::CapabilityQuery& q) -> bool {
      if (q.operands.empty()) return false;
      for (const auto& opnd : q.operands) {
        if (!opnd.memory.has_value()) return false;
        if (opnd.memory->nb[0] == 0 || opnd.memory->nb[1] == 0) return false;
      }
      return true;
    };
    impl.capability = cap;
    return impl;
  };

  std::vector<execution::Implementation> impls;
  impls.push_back(make_stride_checking_impl("mm.a", ir::Primitive(ir::Op::kMatMul), 100));
  impls.push_back(make_stride_checking_impl("mm.b", ir::Primitive(ir::Op::kMatMul), 90));
  impls.push_back(make_stride_checking_impl("glu.a", ir::Fused(ir::FusedKind::kMatMulGlu), 100));
  impls.push_back(make_stride_checking_impl("glu.b", ir::Fused(ir::FusedKind::kMatMulGlu), 90));
  impls.push_back(make_stride_checking_impl("moe.a", ir::Primitive(ir::Op::kMatMulId), 100));
  impls.push_back(make_stride_checking_impl("moe.b", ir::Primitive(ir::Op::kMatMulId), 90));
  impls.push_back(make_stride_checking_impl("attn.a", ir::Primitive(ir::Op::kAttention), 100));
  impls.push_back(make_stride_checking_impl("attn.b", ir::Primitive(ir::Op::kAttention), 90));

  auto reg = execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  planner::Policy policy{};
  const planner::SelectionView selection(*reg, device, policy, false, false);

  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kQ8_0,
          .weight_layout = format::Layout::kGgmlBlocks,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 2304,
          .n = 9216,
      },
      AutotuneShapeCandidate{
          .op = ir::Fused(ir::FusedKind::kMatMulGlu),
          .weight_encoding = format::Encoding::kQ8_0,
          .weight_layout = format::Layout::kGgmlBlocks,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 2304,
          .n = 9216,
          .glu_kind = ir::GluKind::kGeGluTanh,
      },
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMulId),
          .weight_encoding = format::Encoding::kQ8_0,
          .weight_layout = format::Layout::kGgmlBlocks,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 256,
          .n = 512,
          .experts = 8,
          .active_experts = 2,
      },
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kAttention),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 128,
          .n = 128,
          .heads = 8,
          .kv_heads = 2,
          .kv_len = 256,
      },
  };

  AutotuneOptions opts{.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {1}};
  auto res = RunStartupAutotune(
      selection, shapes,
      [](std::string_view, const AutotuneShapeCandidate&,
         std::uint64_t) -> std::expected<double, std::string> { return 1.0; },
      opts);
  ASSERT_TRUE(res.has_value()) << res.error();
  // All 4 ops (including 1-row Q8_0 fused FFN at 2304x9216) must pass the
  // non-zero natural-stride predicate and be tested!
  EXPECT_EQ(res->shapes_tested, 4U);
  EXPECT_EQ(res->candidates_timed, 8U);
}

TEST(KernelAutotuneTest, FusedGluPreservesKindAndNonAliasedWeightsAndMoeUploadsDistinctIds) {
  // 1. Verify ExtractLayer0AutotuneShapes preserves GeGluTanh and distinct up_weight_ref.
  {
    ir::Builder builder;
    builder.SetOwner(0);
    const format::TensorFormat w_fmt{
        .encoding = format::Encoding::kF16,
        .layout = format::Layout::kDense,
        .shape = format::Shape{.ne = {128, 256, 1, 1}, .rank = 2},
    };
    const format::TensorFormat x_fmt{
        .encoding = format::Encoding::kF32,
        .layout = format::Layout::kDense,
        .shape = format::Shape{.ne = {128, 1, 1, 1}, .rank = 2},
    };
    const ir::WeightRef gate_ref{.component = 0, .role = 1, .layer = 0};
    const ir::WeightRef up_ref{.component = 0, .role = 2, .layer = 0};
    const auto w_gate = builder.Weight(w_fmt, gate_ref);
    const auto w_up = builder.Weight(w_fmt, up_ref);
    const auto x = builder.Input(x_fmt);
    const auto gate = builder.MatMul(w_gate, x);
    const auto up = builder.MatMul(w_up, x);
    const auto glu = builder.Glu(gate, up, ir::GluParams{.kind = ir::GluKind::kGeGluTanh});
    builder.Output(glu);
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    const auto shapes = ExtractLayer0AutotuneShapes(*graph);
    const auto it = std::ranges::find_if(shapes, [](const AutotuneShapeCandidate& c) {
      return c.op == ir::Fused(ir::FusedKind::kMatMulGlu);
    });
    ASSERT_NE(it, shapes.end());
    EXPECT_EQ(it->glu_kind, ir::GluKind::kGeGluTanh);
    ASSERT_TRUE(it->weight_ref.has_value());
    ASSERT_TRUE(it->up_weight_ref.has_value());
    EXPECT_EQ(*it->weight_ref, gate_ref);
    EXPECT_EQ(*it->up_weight_ref, up_ref);
  }

  // 2. Verify RunBackendStartupAutotune passes non-aliased gate/up addresses,
  // actual GluKind, and distinct int32_t expert IDs for kMatMulId.
  auto make_impl = [](std::string name, ir::OpKey op, std::uint16_t priority) {
    execution::Implementation impl{};
    impl.name = std::move(name);
    impl.operation = op;
    impl.source = "test";
    impl.revision = "1";
    impl.build = "test";
    impl.variant = "v1";
    impl.version = 1;
    execution::Capability cap{};
    cap.op = op;
    cap.rung = execution::Rung::kNative;
    cap.priority = priority;
    impl.capability = cap;
    return impl;
  };
  std::vector<execution::Implementation> impls;
  impls.push_back(make_impl("glu.a", ir::Fused(ir::FusedKind::kMatMulGlu), 100));
  impls.push_back(make_impl("glu.b", ir::Fused(ir::FusedKind::kMatMulGlu), 90));
  impls.push_back(make_impl("moe.a", ir::Primitive(ir::Op::kMatMulId), 100));
  impls.push_back(make_impl("moe.b", ir::Primitive(ir::Op::kMatMulId), 90));
  auto reg = execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  bool saw_non_aliased_glu = false;
  bool saw_geglu_tanh = false;
  bool saw_distinct_moe_ids = false;

  struct InspectLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct InspectProgram final : public kernels::StepProgram {
    std::uint64_t ids_addr = 0;
    std::size_t ids_count = 0;
    bool* distinct_ids_flag = nullptr;
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 1; }
    std::span<const kernels::InputSlot> inputs() const override { return {}; }
    std::span<const kernels::OutputSlot> outputs() const override { return {}; }
    std::span<const kernels::TensorUse> tensors() const override { return {}; }
    std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch&) override { return {}; }
    std::expected<void, kernels::StepFailure> Run(kernels::StepLaunch&,
                                                  providers::NativeStream) const override {
      if (ids_addr != 0 && ids_count > 0 && distinct_ids_flag != nullptr) {
        const auto* ptr = reinterpret_cast<const std::int32_t*>(ids_addr);
        std::vector<std::int32_t> vals(ptr, ptr + ids_count);
        // Expected pattern for rows=2, active=3, experts=8: [0, 1, 2, 3, 4, 5].
        if (vals == std::vector<std::int32_t>({0, 1, 2, 3, 4, 5})) {
          *distinct_ids_flag = true;
        }
      }
      return {};
    }
  };
  struct InspectBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    bool& non_aliased_glu;
    bool& geglu_tanh;
    bool& distinct_moe_ids;
    InspectBackend(const execution::Registry& r, planner::DeviceFacts d, bool& na, bool& gt,
                   bool& dm)
        : reg_ref(r),
          dev_facts(std::move(d)),
          non_aliased_glu(na),
          geglu_tanh(gt),
          distinct_moe_ids(dm) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend sb{};
      sb.lower = [this](const kernels::LowerInput& in)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        auto prog = std::make_unique<InspectProgram>();
        for (const auto& node : in.plan.graph.nodes()) {
          if (node.key == ir::Fused(ir::FusedKind::kMatMulGlu)) {
            if (node.Params<ir::GluParams>().kind == ir::GluKind::kGeGluTanh) geglu_tanh = true;
            if (in.io.weights.size() == 2) {
              const std::uint64_t a0 =
                  in.addresses.weight(in.io.weights[0].ref, format::PartRole::kData);
              const std::uint64_t a1 =
                  in.addresses.weight(in.io.weights[1].ref, format::PartRole::kData);
              if (a0 != 0 && a1 != 0 && a0 != a1) non_aliased_glu = true;
            }
          } else if (node.key == ir::Primitive(ir::Op::kMatMulId)) {
            const ir::TensorId ids_tid = node.src[2];
            for (const auto& [tid, off] : in.plan.placement.offsets) {
              if (tid == ids_tid) {
                prog->ids_addr = in.addresses.activations + off;
                prog->ids_count = static_cast<std::size_t>(in.plan.graph.tensor(ids_tid).ne(0) *
                                                           in.plan.graph.tensor(ids_tid).ne(1));
                prog->distinct_ids_flag = &distinct_moe_ids;
                break;
              }
            }
          }
        }
        return prog;
      };
      return sb;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<InspectLaunch>();
    }
  };

  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  auto stream = dev->execution->CreateStream();
  ASSERT_TRUE(stream.has_value());
  planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  planner::Policy policy{};
  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Fused(ir::FusedKind::kMatMulGlu),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
          .weight_ref = ir::WeightRef{.component = 0, .role = 1, .layer = 0},
          .up_weight_ref = ir::WeightRef{.component = 0, .role = 2, .layer = 0},
          .glu_kind = ir::GluKind::kGeGluTanh,
      },
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMulId),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
          .experts = 8,
          .active_experts = 3,
      },
  };
  StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {2}},
  };
  auto res = RunBackendStartupAutotune(
      cfg, device, *reg, policy, shapes, *dev->memory, 0, *dev->execution, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        return std::make_unique<InspectBackend>(*reg, device, saw_non_aliased_glu, saw_geglu_tanh,
                                                saw_distinct_moe_ids);
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {});
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_TRUE(saw_non_aliased_glu);
  EXPECT_TRUE(saw_geglu_tanh);
  EXPECT_TRUE(saw_distinct_moe_ids);
  EXPECT_EQ(dev->memory->reservations(), 0U);
  EXPECT_EQ(dev->memory->backings(), 0U);
  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, BackendStartupAutotuneMoeCompactExpertStrideAndBoundsCheck) {
  auto make_impl = [](std::string name, std::uint16_t priority) {
    execution::Implementation impl{};
    impl.name = std::move(name);
    impl.operation = ir::Primitive(ir::Op::kMatMulId);
    impl.source = "test";
    impl.revision = "1";
    impl.build = "test";
    impl.variant = "v1";
    impl.version = 1;
    execution::Capability cap{};
    cap.op = ir::Primitive(ir::Op::kMatMulId);
    cap.rung = execution::Rung::kNative;
    cap.priority = priority;
    impl.capability = cap;
    return impl;
  };
  std::vector<execution::Implementation> impls;
  impls.push_back(make_impl("moe.def", 100));
  impls.push_back(make_impl("moe.alt", 90));
  auto reg = execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  const ir::WeightRef moe_ref{.component = 0, .role = 7, .layer = 0, .expert_array = true};
  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMulId),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
          .weight_ref = moe_ref,
          .experts = 16,
          .active_experts = 4,
      },
  };
  const auto compact_stride = ProbeCompactExpertStride(shapes[0]);
  ASSERT_TRUE(compact_stride.has_value()) << compact_stride.error();
  EXPECT_EQ(*compact_stride, 64U * 64U * 2U);

  // Live artifact interleaved stride is larger than compact projection size.
  const std::uint64_t live_interleaved_stride = *compact_stride * 3U;
  const auto probe_stride_fn = MakeProbeExpertStride(shapes);
  EXPECT_EQ(probe_stride_fn(moe_ref), *compact_stride);
  EXPECT_LT(probe_stride_fn(moe_ref), live_interleaved_stride);

  struct MoeLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct MoeProgram final : public kernels::StepProgram {
    std::uint64_t ids_addr = 0;
    std::size_t ids_count = 0;
    bool* saw_expert_15 = nullptr;
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 1; }
    std::span<const kernels::InputSlot> inputs() const override { return {}; }
    std::span<const kernels::OutputSlot> outputs() const override { return {}; }
    std::span<const kernels::TensorUse> tensors() const override { return {}; }
    std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch&) override { return {}; }
    std::expected<void, kernels::StepFailure> Run(kernels::StepLaunch&,
                                                  providers::NativeStream) const override {
      if (ids_addr != 0 && ids_count == 16 && saw_expert_15 != nullptr) {
        const auto* ptr = reinterpret_cast<const std::int32_t*>(ids_addr);
        for (std::size_t i = 0; i < ids_count; ++i) {
          if (ptr[i] == 15) *saw_expert_15 = true;
        }
      }
      return {};
    }
  };
  struct MoeBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    std::uint64_t expected_compact_stride = 0;
    bool& saw_compact_binding;
    bool& saw_expert_15;
    int& lower_calls;
    MoeBackend(const execution::Registry& r, planner::DeviceFacts d, std::uint64_t cs, bool& scb,
               bool& se15, int& lc)
        : reg_ref(r),
          dev_facts(std::move(d)),
          expected_compact_stride(cs),
          saw_compact_binding(scb),
          saw_expert_15(se15),
          lower_calls(lc) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend sb{};
      sb.lower = [this](const kernels::LowerInput& in)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        ++lower_calls;
        auto prog = std::make_unique<MoeProgram>();
        if (in.addresses.expert_part) {
          if (const auto binding = in.addresses.expert_part(0, "autotune.weight.0"); binding) {
            if (binding->pitch == expected_compact_stride &&
                binding->bytes == 16U * expected_compact_stride &&
                (15U * binding->pitch + expected_compact_stride) <= binding->bytes) {
              saw_compact_binding = true;
            }
          }
        }
        for (const auto& node : in.plan.graph.nodes()) {
          if (node.key == ir::Primitive(ir::Op::kMatMulId)) {
            const ir::TensorId ids_tid = node.src[2];
            for (const auto& [tid, off] : in.plan.placement.offsets) {
              if (tid == ids_tid) {
                prog->ids_addr = in.addresses.activations + off;
                prog->ids_count = static_cast<std::size_t>(in.plan.graph.tensor(ids_tid).ne(0) *
                                                           in.plan.graph.tensor(ids_tid).ne(1));
                prog->saw_expert_15 = &saw_expert_15;
                break;
              }
            }
          }
        }
        return prog;
      };
      return sb;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<MoeLaunch>();
    }
  };

  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  auto stream = dev->execution->CreateStream();
  ASSERT_TRUE(stream.has_value());
  planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  planner::Policy policy{};
  StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {4}},
  };

  // A) Live artifact interleaved stride > compact projection size is rejected by the bounds check
  // before lowering/launch.
  bool saw_compact_a = false;
  bool saw_expert_15_a = false;
  int lower_calls_a = 0;
  auto rejected = RunBackendStartupAutotune(
      cfg, device, *reg, policy, shapes, *dev->memory, 0, *dev->execution, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        return std::make_unique<MoeBackend>(*reg, device, *compact_stride, saw_compact_a,
                                            saw_expert_15_a, lower_calls_a);
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {}, {}, {},
      [live_interleaved_stride](const ir::WeightRef&) { return live_interleaved_stride; });
  ASSERT_TRUE(rejected.has_value()) << rejected.error();
  EXPECT_EQ(rejected->candidates_succeeded, 0U);
  EXPECT_EQ(lower_calls_a, 0);
  EXPECT_NE(rejected->last_error.find("exceeds weight buffer"), std::string::npos);

  // B) Compact probe stride passes the bounds check and runs expert ID 15 safely within buffer.
  bool saw_compact_b = false;
  bool saw_expert_15_b = false;
  int lower_calls_b = 0;
  auto accepted = RunBackendStartupAutotune(
      cfg, device, *reg, policy, shapes, *dev->memory, 0, *dev->execution, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        return std::make_unique<MoeBackend>(*reg, device, *compact_stride, saw_compact_b,
                                            saw_expert_15_b, lower_calls_b);
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {}, {}, {}, probe_stride_fn);
  ASSERT_TRUE(accepted.has_value()) << accepted.error();
  EXPECT_EQ(accepted->candidates_succeeded, 2U);
  EXPECT_EQ(lower_calls_b, 2);
  EXPECT_TRUE(saw_compact_b);
  EXPECT_TRUE(saw_expert_15_b);
  EXPECT_EQ(dev->memory->reservations(), 0U);
  EXPECT_EQ(dev->memory->backings(), 0U);
  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, BackendStartupAutotuneFencesBindWorkspacesWhenAllLoweringFails) {
  const auto reg = MakeTestMatMulRegistry();
  planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  planner::Policy policy{};
  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
      },
  };

  struct UnfencedDestroyCheckExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    bool stream_unfenced = false;
    int record_calls = 0;

    explicit UnfencedDestroyCheckExecution(providers::DeviceExecution& e) : inner(e) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      if (stream_unfenced) {
        return std::unexpected(providers::Failure{
            .error = providers::ProviderError::kUnknown,
            .detail = "DestroyStream called while stream had unfenced BindWorkspaces work"});
      }
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
      ++record_calls;
      return inner.Record(s);
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      auto st = inner.Query(f);
      if (st && *st == providers::FenceState::kComplete) {
        stream_unfenced = false;
      }
      return st;
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };

  struct RejectLowerLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct RejectLowerBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    bool& stream_unfenced;

    RejectLowerBackend(const execution::Registry& r, planner::DeviceFacts d, bool& unfenced)
        : reg_ref(r), dev_facts(std::move(d)), stream_unfenced(unfenced) {}

    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend sb{};
      sb.lower = [](const kernels::LowerInput&)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        return std::unexpected("candidate rejected during lowering");
      };
      return sb;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      stream_unfenced = true;
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<RejectLowerLaunch>();
    }
  };

  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  UnfencedDestroyCheckExecution exec(*dev->execution);
  auto stream = exec.CreateStream(providers::StreamPriority{});
  ASSERT_TRUE(stream.has_value());

  StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {1}},
  };
  auto res = RunBackendStartupAutotune(
      cfg, device, reg, policy, shapes, *dev->memory, 0, exec, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        return std::make_unique<RejectLowerBackend>(reg, device, exec.stream_unfenced);
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {});
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->candidates_succeeded, 0U);
  EXPECT_FALSE(exec.stream_unfenced);
  EXPECT_GE(exec.record_calls, 2);  // FillAsync fence + post-BindWorkspaces fence
  EXPECT_EQ(dev->memory->reservations(), 0U);
  EXPECT_EQ(dev->memory->backings(), 0U);
  EXPECT_TRUE(exec.DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, BackendStartupAutotuneMoeIdsRetainedOnlyOnFinalFenceFailure) {
  auto make_impl = [](std::string name, std::uint16_t priority) {
    execution::Implementation impl{};
    impl.name = std::move(name);
    impl.operation = ir::Primitive(ir::Op::kMatMulId);
    impl.source = "test";
    impl.revision = "1";
    impl.build = "test";
    impl.variant = "v1";
    impl.version = 1;
    execution::Capability cap{};
    cap.op = ir::Primitive(ir::Op::kMatMulId);
    cap.rung = execution::Rung::kNative;
    cap.priority = priority;
    impl.capability = cap;
    return impl;
  };
  std::vector<execution::Implementation> impls;
  impls.push_back(make_impl("moe.def", 100));
  impls.push_back(make_impl("moe.alt", 90));
  auto reg = execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMulId),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
          .experts = 8,
          .active_experts = 2,
      },
  };

  struct TransientQueryFailExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    int query_calls = 0;

    explicit TransientQueryFailExecution(providers::DeviceExecution& e) : inner(e) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
      return inner.Record(s);
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      ++query_calls;
      // Call 1: FillAsync fence succeeds.
      // Calls 2 and 3: two transient failures on MoE IDs upload fence (initial + inline retry).
      // Call 4+: outer recovery succeeds.
      if (query_calls == 2 || query_calls == 3) {
        return std::unexpected(
            providers::Failure{.error = providers::ProviderError::kUnknown,
                               .detail = "transient Query failure on MoE ids upload"});
      }
      return inner.Query(f);
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };

  struct DummyLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct DummyProgram final : public kernels::StepProgram {
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 1; }
    std::span<const kernels::InputSlot> inputs() const override { return {}; }
    std::span<const kernels::OutputSlot> outputs() const override { return {}; }
    std::span<const kernels::TensorUse> tensors() const override { return {}; }
    std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch&) override { return {}; }
    std::expected<void, kernels::StepFailure> Run(kernels::StepLaunch&,
                                                  providers::NativeStream) const override {
      return {};
    }
  };
  struct DummyBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    DummyBackend(const execution::Registry& r, planner::DeviceFacts d)
        : reg_ref(r), dev_facts(std::move(d)) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend sb{};
      sb.lower = [](const kernels::LowerInput&)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        return std::make_unique<DummyProgram>();
      };
      return sb;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<DummyLaunch>();
    }
  };

  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  TransientQueryFailExecution exec(*dev->execution);
  auto stream = exec.CreateStream(providers::StreamPriority{});
  ASSERT_TRUE(stream.has_value());

  const std::size_t retained_before = base::ProcessRetained();
  planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  planner::Policy policy{};
  StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {2}},
  };
  std::uint64_t vmm_charged = 0;
  auto res = RunBackendStartupAutotune(
      cfg, device, *reg, policy, shapes, *dev->memory, 0, exec, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        return std::make_unique<DummyBackend>(*reg, device);
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {},
      [&](std::uint64_t bytes) {
        vmm_charged += bytes;
        return true;
      },
      [&](std::uint64_t bytes) {
        ASSERT_GE(vmm_charged, bytes);
        vmm_charged -= bytes;
      });
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_GE(exec.query_calls, 4);
  EXPECT_EQ(vmm_charged, 0U);
  EXPECT_EQ(base::ProcessRetained(), retained_before);
  EXPECT_EQ(dev->memory->reservations(), 0U);
  EXPECT_EQ(dev->memory->backings(), 0U);
  EXPECT_TRUE(exec.DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, CacheAndMatchPreserveDistinctGluKindsAtIdenticalShape) {
  const auto temp_dir = std::filesystem::temp_directory_path() /
                        ("llmp-autotune-glu-kinds-" + std::to_string(::getpid()));
  std::filesystem::remove_all(temp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{temp_dir};

  const KernelAutotuneCacheKey key{
      .device_class = "sm_121",
      .driver = "580.196.07",
      .build_digest = "test-distinct-glu-kinds",
  };

  execution::TunedShape swiglu{};
  swiglu.rows = 4;
  swiglu.k = 2304;
  swiglu.n = 9216;
  swiglu.weight_encoding = format::Encoding::kQ8_0;
  swiglu.output_encoding = format::Encoding::kF32;
  swiglu.measured_winner = true;
  swiglu.op = ir::Fused(ir::FusedKind::kMatMulGlu);
  swiglu.glu_kind = ir::GluKind::kSwiGlu;

  execution::TunedShape geglu = swiglu;
  geglu.glu_kind = ir::GluKind::kGeGluTanh;

  OwnedTunedShapes to_save;
  to_save.Add("ggml.matmul_glu.swiglu_winner", swiglu, 1.12F);
  to_save.Add("ggml.matmul_glu.geglu_winner", geglu, 1.18F);

  ASSERT_TRUE(SaveKernelAutotuneCache(temp_dir, key, to_save).has_value());
  const auto loaded = LoadKernelAutotuneCache(temp_dir, key);
  ASSERT_TRUE(loaded.has_value());
  ASSERT_EQ(loaded->size(), 2U);

  const auto shapes = loaded->shapes();
  const auto swi_it =
      std::ranges::find(shapes, ir::GluKind::kSwiGlu, &execution::TunedShape::glu_kind);
  const auto ge_it =
      std::ranges::find(shapes, ir::GluKind::kGeGluTanh, &execution::TunedShape::glu_kind);
  ASSERT_NE(swi_it, shapes.end());
  ASSERT_NE(ge_it, shapes.end());
  EXPECT_EQ(swi_it->implementation, "ggml.matmul_glu.swiglu_winner");
  EXPECT_EQ(ge_it->implementation, "ggml.matmul_glu.geglu_winner");

  // OwnedDeviceFacts::Bound accepts both winners in the same DeviceFacts without collision.
  planner::DeviceFacts facts{.device_class = "sm_121", .arch = 121};
  facts.tuned.assign(shapes.begin(), shapes.end());
  EXPECT_TRUE(planner::OwnedDeviceFacts::Bound(facts).has_value());

  // MatchesTunedShape must match each winner ONLY for its own GluKind.
  const std::array<execution::OperandFormat, 2> operands{{
      {.operand = 0, .encoding = format::Encoding::kQ8_0},
      {.operand = execution::kOutputOperand, .encoding = format::Encoding::kF32},
  }};
  const ir::GluParams swi_params{.kind = ir::GluKind::kSwiGlu};
  const ir::GluParams ge_params{.kind = ir::GluKind::kGeGluTanh};
  const auto swi_bytes = ir::ToBytes(swi_params);
  const auto ge_bytes = ir::ToBytes(ge_params);

  execution::CapabilityQuery q_swi{};
  q_swi.op = ir::Fused(ir::FusedKind::kMatMulGlu);
  q_swi.operands = operands;
  q_swi.rows = 4;
  q_swi.k = 2304;
  q_swi.n = 9216;
  q_swi.params = swi_bytes;

  execution::CapabilityQuery q_ge = q_swi;
  q_ge.params = ge_bytes;

  EXPECT_TRUE(execution::MatchesTunedShape(*swi_it, "ggml.matmul_glu.swiglu_winner", q_swi));
  EXPECT_FALSE(execution::MatchesTunedShape(*swi_it, "ggml.matmul_glu.swiglu_winner", q_ge));
  EXPECT_TRUE(execution::MatchesTunedShape(*ge_it, "ggml.matmul_glu.geglu_winner", q_ge));
  EXPECT_FALSE(execution::MatchesTunedShape(*ge_it, "ggml.matmul_glu.geglu_winner", q_swi));
}

TEST(KernelAutotuneTest, BackendStartupAutotuneMultiPartMoeAndDuplicateWeightRefDisambiguation) {
  auto make_impl = [](std::string name, std::uint16_t priority) {
    execution::Implementation impl{};
    impl.name = std::move(name);
    impl.operation = ir::Primitive(ir::Op::kMatMulId);
    impl.source = "test";
    impl.revision = "1";
    impl.build = "test";
    impl.variant = "v1";
    impl.version = 1;
    execution::Capability cap{};
    cap.op = ir::Primitive(ir::Op::kMatMulId);
    cap.rung = execution::Rung::kNative;
    cap.priority = priority;
    impl.capability = cap;
    return impl;
  };
  std::vector<execution::Implementation> impls;
  impls.push_back(make_impl("moe.def", 100));
  impls.push_back(make_impl("moe.alt", 90));
  auto reg = execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  // 1) Multi-part kMatMulId (NVFP4 kSplit: kCodes + kBlockScales + kTensorScale)
  // and 2) Two kMatMulId shapes both with weight_ref == std::nullopt (different dimensions).
  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMulId),
          .weight_encoding = format::Encoding::kNvfp4,
          .weight_layout = format::Layout::kSplit,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 128,
          .n = 64,
          .experts = 8,
          .active_experts = 2,
      },
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMulId),
          .weight_encoding = format::Encoding::kF16,
          .weight_layout = format::Layout::kDense,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
          .experts = 8,
          .active_experts = 2,
      },
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMulId),
          .weight_encoding = format::Encoding::kF16,
          .weight_layout = format::Layout::kDense,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 128,
          .n = 128,
          .experts = 8,
          .active_experts = 2,
      },
  };

  const auto probe_stride_fn = MakeProbeExpertStride(shapes);
  const auto s0 = ProbeCompactExpertStride(shapes[0]);
  const auto s1 = ProbeCompactExpertStride(shapes[1]);
  const auto s2 = ProbeCompactExpertStride(shapes[2]);
  ASSERT_TRUE(s0.has_value() && s1.has_value() && s2.has_value());
  EXPECT_NE(*s1, *s2);
  // Disambiguated nullopt WeightRefs get layers 0, 1, 2 with distinct strides.
  EXPECT_EQ(probe_stride_fn(ir::WeightRef{.component = 0, .layer = 0}), *s0);
  EXPECT_EQ(probe_stride_fn(ir::WeightRef{.component = 0, .layer = 1}), *s1);
  EXPECT_EQ(probe_stride_fn(ir::WeightRef{.component = 0, .layer = 2}), *s2);

  struct CheckLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct CheckProgram final : public kernels::StepProgram {
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 1; }
    std::span<const kernels::InputSlot> inputs() const override { return {}; }
    std::span<const kernels::OutputSlot> outputs() const override { return {}; }
    std::span<const kernels::TensorUse> tensors() const override { return {}; }
    std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch&) override { return {}; }
    std::expected<void, kernels::StepFailure> Run(kernels::StepLaunch&,
                                                  providers::NativeStream) const override {
      return {};
    }
  };
  struct CheckBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    const std::function<std::uint64_t(const ir::WeightRef&)>& stride_fn;
    bool& verified_multipart_nvfp4;
    bool& verified_small_f16;
    bool& verified_large_f16;
    CheckBackend(const execution::Registry& r, planner::DeviceFacts d,
                 const std::function<std::uint64_t(const ir::WeightRef&)>& sf, bool& vm, bool& vs,
                 bool& vl)
        : reg_ref(r),
          dev_facts(std::move(d)),
          stride_fn(sf),
          verified_multipart_nvfp4(vm),
          verified_small_f16(vs),
          verified_large_f16(vl) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend sb{};
      sb.lower = [this](const kernels::LowerInput& in)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        if (in.io.weights.size() != 1 || !in.addresses.expert_part) {
          return std::unexpected("expected one MoE weight with expert_part");
        }
        const auto& w = in.io.weights[0];
        const auto& desc = in.plan.graph.tensor(w.tensor);
        format::TensorFormat one_fmt = desc.format;
        one_fmt.shape.rank = 2;
        one_fmt.shape.ne[2] = 1;
        one_fmt.shape.ne[3] = 1;
        const auto expected_parts = format::PartsOf(one_fmt);
        if (!expected_parts || expected_parts->parts().size() != w.parts.size()) {
          return std::unexpected("part count mismatch");
        }
        if (desc.format.encoding == format::Encoding::kNvfp4) {
          if (w.parts.size() < 2) return std::unexpected("NVFP4 kSplit must have multiple parts");
          std::vector<std::string> seen_names;
          std::uint64_t prev_end = 0;
          for (std::size_t i = 0; i < w.parts.size(); ++i) {
            const auto& [name, role] = w.parts[i];
            if (std::ranges::find(seen_names, name) != seen_names.end()) {
              return std::unexpected("duplicate part name");
            }
            seen_names.push_back(name);
            const auto binding = in.addresses.expert_part(w.ref.stage, name);
            if (!binding) return std::unexpected("missing expert_part binding for " + name);
            const auto& exp_part = expected_parts->parts()[i];
            const std::uint64_t ord_addr = in.addresses.weight(w.ref, role);
            if (binding->role != role || binding->role != exp_part.role ||
                binding->format != one_fmt || binding->address == 0 ||
                binding->address != ord_addr || binding->pitch < exp_part.readable ||
                binding->bytes != (7U * binding->pitch + exp_part.readable) ||
                binding->address < prev_end) {
              return std::unexpected("invalid multi-part ExpertPartBinding");
            }
            prev_end = binding->address + binding->bytes;
          }
          verified_multipart_nvfp4 = true;
        } else if (desc.ne(0) == 64 && desc.ne(1) == 64) {
          if (stride_fn(w.ref) == 64U * 64U * 2U) verified_small_f16 = true;
        } else if (desc.ne(0) == 128 && desc.ne(1) == 128) {
          if (stride_fn(w.ref) == 128U * 128U * 2U) verified_large_f16 = true;
        }
        return std::make_unique<CheckProgram>();
      };
      return sb;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<CheckLaunch>();
    }
  };

  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  auto stream = dev->execution->CreateStream();
  ASSERT_TRUE(stream.has_value());
  planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  planner::Policy policy{};
  StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {2}},
  };

  bool verified_multipart_nvfp4 = false;
  bool verified_small_f16 = false;
  bool verified_large_f16 = false;
  auto res = RunBackendStartupAutotune(
      cfg, device, *reg, policy, shapes, *dev->memory, 0, *dev->execution, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        return std::make_unique<CheckBackend>(*reg, device, probe_stride_fn,
                                              verified_multipart_nvfp4, verified_small_f16,
                                              verified_large_f16);
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {}, {}, {}, probe_stride_fn);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->candidates_succeeded, 6U);
  EXPECT_TRUE(verified_multipart_nvfp4);
  EXPECT_TRUE(verified_small_f16);
  EXPECT_TRUE(verified_large_f16);
  EXPECT_EQ(dev->memory->reservations(), 0U);
  EXPECT_EQ(dev->memory->backings(), 0U);
  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, BackendStartupAutotuneEarlyExitAfterBindWorkspacesFenceFailureIsFatal) {
  const auto reg = MakeTestMatMulRegistry();
  const planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  const planner::Policy policy{};
  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
      },
  };

  enum class FailureStage { kBindWorkspaces, kLaunch, kMissingLowerer };

  struct FailSecondRecordExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    int record_calls = 0;

    explicit FailSecondRecordExecution(providers::DeviceExecution& e) : inner(e) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
      ++record_calls;
      // Call 1 is the FillAsync fence (succeeds); call 2 is the post-BindWorkspaces
      // cleanup fence (fails).
      if (record_calls >= 2) {
        return std::unexpected(providers::Failure{.error = providers::ProviderError::kUnknown,
                                                  .detail = "cleanup fence Record failed"});
      }
      return inner.Record(s);
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      return inner.Query(f);
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };

  struct DummyLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };

  struct StageFailBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    FailureStage stage;
    StageFailBackend(const execution::Registry& r, planner::DeviceFacts d, FailureStage s)
        : reg_ref(r), dev_facts(std::move(d)), stage(s) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend sb{};
      if (stage != FailureStage::kMissingLowerer) {
        sb.lower = [](const kernels::LowerInput&)
            -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
          return std::unexpected("unused");
        };
      }
      return sb;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      if (stage == FailureStage::kBindWorkspaces) {
        return std::unexpected("partial BindWorkspaces failure");
      }
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      if (stage == FailureStage::kLaunch) {
        return std::unexpected("Launch creation failed");
      }
      return std::make_unique<DummyLaunch>();
    }
  };

  for (const FailureStage stage :
       {FailureStage::kBindWorkspaces, FailureStage::kLaunch, FailureStage::kMissingLowerer}) {
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    FailSecondRecordExecution exec(*dev->execution);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    std::uint64_t vmm_charged = 0;
    const std::size_t retained_before = base::ProcessRetained();
    StartupAutotuneConfig cfg{
        .enabled = true,
        .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {1}},
    };
    auto res = RunBackendStartupAutotune(
        cfg, device, reg, policy, shapes, *dev->memory, 0, exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<StageFailBackend>(reg, device, stage);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          vmm_charged += bytes;
          return true;
        },
        [&](std::uint64_t bytes) {
          ASSERT_GE(vmm_charged, bytes);
          vmm_charged -= bytes;
        });

    ASSERT_FALSE(res.has_value()) << "expected fatal error when cleanup fence fails";
    EXPECT_NE(res.error().find("autotune fatal stream fence failure"), std::string::npos)
        << res.error();
    EXPECT_EQ(exec.record_calls, 2);
    // VMM reservation, backing, budget charge, and backend handle must remain pinned.
    EXPECT_EQ(dev->memory->reservations(), 1U);
    EXPECT_EQ(dev->memory->backings(), 1U);
    EXPECT_GT(vmm_charged, 0U);
    EXPECT_GT(base::ProcessRetained(), retained_before);
  }
}

TEST(KernelAutotuneTest, BackendStartupAutotuneMoeHostIdsBudgetAccountingAndDenial) {
  auto make_impl = [](std::string name, std::uint16_t priority) {
    execution::Implementation impl{};
    impl.name = std::move(name);
    impl.operation = ir::Primitive(ir::Op::kMatMulId);
    impl.source = "test";
    impl.revision = "1";
    impl.build = "test";
    impl.variant = "v1";
    impl.version = 1;
    execution::Capability cap{};
    cap.op = ir::Primitive(ir::Op::kMatMulId);
    cap.rung = execution::Rung::kNative;
    cap.priority = priority;
    impl.capability = cap;
    return impl;
  };
  std::vector<execution::Implementation> impls;
  impls.push_back(make_impl("moe.def", 100));
  impls.push_back(make_impl("moe.alt", 90));
  auto reg = execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMulId),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
          .experts = 8,
          .active_experts = 2,
      },
  };
  constexpr std::uint64_t kRows = 4;
  constexpr std::uint64_t kExpectedIdsBytes = 2U * kRows * sizeof(std::int32_t);

  struct DummyLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct CountingProgram final : public kernels::StepProgram {
    int& run_calls;
    explicit CountingProgram(int& rc) : run_calls(rc) {}
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 1; }
    std::span<const kernels::InputSlot> inputs() const override { return {}; }
    std::span<const kernels::OutputSlot> outputs() const override { return {}; }
    std::span<const kernels::TensorUse> tensors() const override { return {}; }
    std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch&) override { return {}; }
    std::expected<void, kernels::StepFailure> Run(kernels::StepLaunch&,
                                                  providers::NativeStream) const override {
      ++run_calls;
      return {};
    }
  };
  struct CountingBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    int& run_calls;
    CountingBackend(const execution::Registry& r, planner::DeviceFacts d, int& rc)
        : reg_ref(r), dev_facts(std::move(d)), run_calls(rc) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend sb{};
      sb.lower = [this](const kernels::LowerInput&)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        return std::make_unique<CountingProgram>(run_calls);
      };
      return sb;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<DummyLaunch>();
    }
  };

  const planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  const planner::Policy policy{};
  const StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {kRows}},
  };

  // Case 1: Deny every reserve_vmm call after the initial VMM pool -> candidate skipped cleanly,
  // no IDs uploaded, no kernel runs, and VMM pool budget released cleanly.
  {
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    auto stream = dev->execution->CreateStream();
    ASSERT_TRUE(stream.has_value());

    int run_calls = 0;
    int reserve_calls = 0;
    std::uint64_t charged = 0;
    std::uint64_t denied_bytes = 0;
    auto res = RunBackendStartupAutotune(
        cfg, device, *reg, policy, shapes, *dev->memory, 0, *dev->execution, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<CountingBackend>(*reg, device, run_calls);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          ++reserve_calls;
          if (reserve_calls > 1) {
            denied_bytes = bytes;
            return false;
          }
          charged += bytes;
          return true;
        },
        [&](std::uint64_t bytes) {
          ASSERT_GE(charged, bytes);
          charged -= bytes;
        });

    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->candidates_succeeded, 0U);
    EXPECT_EQ(run_calls, 0);
    EXPECT_GE(reserve_calls, 2);
    EXPECT_EQ(denied_bytes, kExpectedIdsBytes);
    EXPECT_NE(res->last_error.find("budget denied"), std::string::npos) << res->last_error;
    EXPECT_EQ(charged, 0U);
    EXPECT_EQ(dev->memory->reservations(), 0U);
    EXPECT_EQ(dev->memory->backings(), 0U);
    EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
  }

  // Case 2: Normal MoE host_ids charge & release -> both candidates succeed, host_ids bytes
  // charged and released cleanly, net charged == 0.
  {
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    auto stream = dev->execution->CreateStream();
    ASSERT_TRUE(stream.has_value());

    int run_calls = 0;
    std::uint64_t charged = 0;
    std::vector<std::uint64_t> charges;
    std::vector<std::uint64_t> releases;
    auto res = RunBackendStartupAutotune(
        cfg, device, *reg, policy, shapes, *dev->memory, 0, *dev->execution, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<CountingBackend>(*reg, device, run_calls);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          charged += bytes;
          charges.push_back(bytes);
          return true;
        },
        [&](std::uint64_t bytes) {
          ASSERT_GE(charged, bytes);
          charged -= bytes;
          releases.push_back(bytes);
        });

    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->candidates_succeeded, 2U);
    EXPECT_GT(run_calls, 0);
    EXPECT_EQ(charged, 0U);
    // Initial VMM pool + 2 candidate host_ids charges.
    ASSERT_EQ(charges.size(), 3U);
    EXPECT_EQ(charges[1], kExpectedIdsBytes);
    EXPECT_EQ(charges[2], kExpectedIdsBytes);
    ASSERT_EQ(releases.size(), 3U);
    EXPECT_EQ(releases[0], kExpectedIdsBytes);
    EXPECT_EQ(releases[1], kExpectedIdsBytes);
    EXPECT_EQ(releases[2], charges[0]);
    EXPECT_EQ(dev->memory->reservations(), 0U);
    EXPECT_EQ(dev->memory->backings(), 0U);
    EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
  }

  // Case 3: Fatal cleanup fence failure after MoE host_ids upload -> host_ids buffer and its
  // budget charge remain pinned alongside the VMM pool charge.
  {
    struct PermanentQueryFailAfterFillExecution final : public providers::DeviceExecution {
      providers::DeviceExecution& inner;
      int query_calls = 0;

      explicit PermanentQueryFailAfterFillExecution(providers::DeviceExecution& e) : inner(e) {}

      std::expected<providers::StreamId, providers::Failure> CreateStream(
          providers::StreamPriority priority) override {
        return inner.CreateStream(priority);
      }
      std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
        return inner.DestroyStream(s);
      }
      std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                   std::uint64_t src, base::Bytes sz) override {
        return inner.Copy(s, dst, src, sz);
      }
      std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                   base::Bytes sz) override {
        return inner.Zero(s, dst, sz);
      }
      std::expected<providers::NativeStream, providers::Failure> Submission(
          providers::StreamId s) override {
        return inner.Submission(s);
      }
      std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                   providers::FenceId f) override {
        return inner.Wait(s, f);
      }
      std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
        return inner.Record(s);
      }
      std::expected<providers::FenceState, providers::Failure> Query(
          providers::FenceId f) override {
        ++query_calls;
        if (query_calls >= 2) {
          return std::unexpected(
              providers::Failure{.error = providers::ProviderError::kUnknown,
                                 .detail = "permanent Query failure on MoE ids upload"});
        }
        return inner.Query(f);
      }
      std::expected<void, providers::Failure> Release(providers::FenceId f) override {
        return inner.Release(f);
      }
    };

    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    PermanentQueryFailAfterFillExecution exec(*dev->execution);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    int run_calls = 0;
    std::uint64_t vmm_pool_bytes = 0;
    std::uint64_t charged = 0;
    int release_calls = 0;
    const std::size_t retained_before = base::ProcessRetained();
    auto res = RunBackendStartupAutotune(
        cfg, device, *reg, policy, shapes, *dev->memory, 0, exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<CountingBackend>(*reg, device, run_calls);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          if (vmm_pool_bytes == 0) vmm_pool_bytes = bytes;
          charged += bytes;
          return true;
        },
        [&](std::uint64_t bytes) {
          ++release_calls;
          ASSERT_GE(charged, bytes);
          charged -= bytes;
        });

    ASSERT_FALSE(res.has_value());
    EXPECT_NE(res.error().find("autotune fatal stream fence failure"), std::string::npos)
        << res.error();
    EXPECT_EQ(run_calls, 0);
    EXPECT_EQ(release_calls, 0);
    EXPECT_EQ(charged, vmm_pool_bytes + kExpectedIdsBytes);
    EXPECT_GT(base::ProcessRetained(), retained_before);
    EXPECT_EQ(dev->memory->reservations(), 1U);
    EXPECT_EQ(dev->memory->backings(), 1U);
  }
}

TEST(KernelAutotuneTest, BackendStartupAutotuneMoeCopyAsyncQueuedErrorFencesOrRetains) {
  auto make_impl = [](std::string name, std::uint16_t priority) {
    execution::Implementation impl{};
    impl.name = std::move(name);
    impl.operation = ir::Primitive(ir::Op::kMatMulId);
    impl.source = "test";
    impl.revision = "1";
    impl.build = "test";
    impl.variant = "v1";
    impl.version = 1;
    execution::Capability cap{};
    cap.op = ir::Primitive(ir::Op::kMatMulId);
    cap.rung = execution::Rung::kNative;
    cap.priority = priority;
    impl.capability = cap;
    return impl;
  };
  std::vector<execution::Implementation> impls;
  impls.push_back(make_impl("moe.def", 100));
  impls.push_back(make_impl("moe.alt", 90));
  auto reg = execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMulId),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
          .experts = 8,
          .active_experts = 2,
      },
  };
  constexpr std::uint64_t kRows = 4;
  constexpr std::uint64_t kExpectedIdsBytes = 2U * kRows * sizeof(std::int32_t);

  struct DummyLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct DummyProgram final : public kernels::StepProgram {
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 1; }
    std::span<const kernels::InputSlot> inputs() const override { return {}; }
    std::span<const kernels::OutputSlot> outputs() const override { return {}; }
    std::span<const kernels::TensorUse> tensors() const override { return {}; }
    std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch&) override { return {}; }
    std::expected<void, kernels::StepFailure> Run(kernels::StepLaunch&,
                                                  providers::NativeStream) const override {
      return {};
    }
  };
  struct DummyBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    DummyBackend(const execution::Registry& r, planner::DeviceFacts d)
        : reg_ref(r), dev_facts(std::move(d)) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend sb{};
      sb.lower = [](const kernels::LowerInput&)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        return std::make_unique<DummyProgram>();
      };
      return sb;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<DummyLaunch>();
    }
  };
  struct TrackingExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    int fail_record_from = 0;  // 0 = never fail
    int record_calls = 0;
    int completed_fences = 0;

    TrackingExecution(providers::DeviceExecution& e, int fail_from)
        : inner(e), fail_record_from(fail_from) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
      ++record_calls;
      if (fail_record_from > 0 && record_calls >= fail_record_from) {
        return std::unexpected(
            providers::Failure{.error = providers::ProviderError::kUnknown,
                               .detail = "injected Record failure after queued CopyAsync"});
      }
      return inner.Record(s);
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      auto state = inner.Query(f);
      if (state && *state == providers::FenceState::kComplete) {
        ++completed_fences;
      }
      return state;
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };
  struct CopyFailureReset {
    ~CopyFailureReset() { providers::fake::ClearCopyFailure(); }
  };

  const planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  const planner::Policy policy{};
  const StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {kRows}},
  };

  // Case A: CopyAsync queues copy then returns error on 2nd candidate; cleanup fence succeeds.
  // Both host_ids and VMM backing must stay alive until the fence completes.
  {
    CopyFailureReset reset;
    providers::fake::FailNextCopy(providers::CopyKind::kHostToDevice, kExpectedIdsBytes,
                                  /*queue_first=*/true, /*matches_before=*/1);
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    TrackingExecution exec(*dev->execution, /*fail_from=*/0);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    std::uint64_t charged = 0;
    int fences_at_second_ids_release = -1;
    int fences_at_second_ids_charge = -1;
    int ids_charge_count = 0;
    int ids_release_count = 0;
    auto res = RunBackendStartupAutotune(
        cfg, device, *reg, policy, shapes, *dev->memory, 0, exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<DummyBackend>(*reg, device);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          charged += bytes;
          if (bytes == kExpectedIdsBytes) {
            ++ids_charge_count;
            if (ids_charge_count == 2) {
              fences_at_second_ids_charge = exec.completed_fences;
            }
          }
          return true;
        },
        [&](std::uint64_t bytes) {
          ASSERT_GE(charged, bytes);
          charged -= bytes;
          if (bytes == kExpectedIdsBytes) {
            ++ids_release_count;
            if (ids_release_count == 2) {
              fences_at_second_ids_release = exec.completed_fences;
            }
          }
        });

    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->candidates_succeeded, 1U);
    EXPECT_NE(res->last_error.find("CopyAsync"), std::string::npos) << res->last_error;
    EXPECT_EQ(ids_charge_count, 2);
    EXPECT_EQ(ids_release_count, 2);
    // A fence must have completed between charging and releasing the 2nd candidate's host_ids.
    EXPECT_GT(fences_at_second_ids_release, fences_at_second_ids_charge);
    EXPECT_EQ(charged, 0U);
    EXPECT_EQ(dev->memory->reservations(), 0U);
    EXPECT_EQ(dev->memory->backings(), 0U);
    EXPECT_TRUE(exec.DestroyStream(*stream).has_value());
  }

  // Case B: CopyAsync queues copy then returns error on 2nd candidate; cleanup fence fails.
  // Returns fatal error and pins both host_ids (+ charge) and VMM backing (+ charge).
  {
    CopyFailureReset reset;
    providers::fake::FailNextCopy(providers::CopyKind::kHostToDevice, kExpectedIdsBytes,
                                  /*queue_first=*/true, /*matches_before=*/1);
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    // Record calls before 2nd candidate's CopyAsync:
    // 1: initial FillAsync, 2: cand1 CopyAsync, 3: cand1 warmup, 4: cand1 timed.
    // Call 5 is the cleanup fence after cand2's failed CopyAsync -> fail from 5 onward.
    TrackingExecution exec(*dev->execution, /*fail_from=*/5);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    std::uint64_t vmm_pool_bytes = 0;
    std::uint64_t charged = 0;
    const std::size_t retained_before = base::ProcessRetained();
    auto res = RunBackendStartupAutotune(
        cfg, device, *reg, policy, shapes, *dev->memory, 0, exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<DummyBackend>(*reg, device);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          if (vmm_pool_bytes == 0) vmm_pool_bytes = bytes;
          charged += bytes;
          return true;
        },
        [&](std::uint64_t bytes) {
          ASSERT_GE(charged, bytes);
          charged -= bytes;
        });

    ASSERT_FALSE(res.has_value());
    EXPECT_NE(res.error().find("autotune fatal stream fence failure"), std::string::npos)
        << res.error();
    EXPECT_EQ(charged, vmm_pool_bytes + kExpectedIdsBytes);
    EXPECT_EQ(dev->memory->reservations(), 1U);
    EXPECT_EQ(dev->memory->backings(), 1U);
    EXPECT_GT(base::ProcessRetained(), retained_before);
  }
}

TEST(KernelAutotuneTest, BackendStartupAutotuneInitialFillAsyncQueuedErrorFencesOrRetains) {
  const auto reg = MakeTestMatMulRegistry();
  const planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  const planner::Policy policy{};
  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
      },
  };
  const StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {1}},
  };

  struct DummyLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct DummyBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    DummyBackend(const execution::Registry& r, planner::DeviceFacts d)
        : reg_ref(r), dev_facts(std::move(d)) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override { return {}; }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<DummyLaunch>();
    }
  };
  struct TrackingExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    bool fail_record = false;
    int record_calls = 0;
    int completed_fences = 0;

    TrackingExecution(providers::DeviceExecution& e, bool fr) : inner(e), fail_record(fr) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
      ++record_calls;
      if (fail_record) {
        return std::unexpected(
            providers::Failure{.error = providers::ProviderError::kUnknown,
                               .detail = "injected Record failure after queued FillAsync"});
      }
      return inner.Record(s);
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      auto state = inner.Query(f);
      if (state && *state == providers::FenceState::kComplete) {
        ++completed_fences;
      }
      return state;
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };
  struct FillFailureReset {
    ~FillFailureReset() { providers::fake::ClearFillFailure(); }
  };

  // Case A: Initial FillAsync queues work then returns error; cleanup fence succeeds.
  {
    FillFailureReset reset;
    providers::fake::FailNextFill(/*queue_first=*/true);
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    TrackingExecution exec(*dev->execution, /*fail_record=*/false);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    std::uint64_t charged = 0;
    int fences_at_release = 0;
    auto res = RunBackendStartupAutotune(
        cfg, device, reg, policy, shapes, *dev->memory, 0, exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<DummyBackend>(reg, device);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          charged += bytes;
          return true;
        },
        [&](std::uint64_t bytes) {
          fences_at_release = exec.completed_fences;
          ASSERT_GE(charged, bytes);
          charged -= bytes;
        });

    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_NE(res->last_error.find("autotune FillAsync"), std::string::npos) << res->last_error;
    EXPECT_EQ(exec.record_calls, 1);
    EXPECT_EQ(fences_at_release, 1);
    EXPECT_EQ(charged, 0U);
    EXPECT_EQ(dev->memory->reservations(), 0U);
    EXPECT_EQ(dev->memory->backings(), 0U);
    EXPECT_TRUE(exec.DestroyStream(*stream).has_value());
  }

  // Case B: Initial FillAsync queues work then returns error; cleanup fence fails.
  {
    FillFailureReset reset;
    providers::fake::FailNextFill(/*queue_first=*/true);
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    TrackingExecution exec(*dev->execution, /*fail_record=*/true);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    std::uint64_t vmm_pool_bytes = 0;
    std::uint64_t charged = 0;
    const std::size_t retained_before = base::ProcessRetained();
    auto res = RunBackendStartupAutotune(
        cfg, device, reg, policy, shapes, *dev->memory, 0, exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<DummyBackend>(reg, device);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          if (vmm_pool_bytes == 0) vmm_pool_bytes = bytes;
          charged += bytes;
          return true;
        },
        [&](std::uint64_t bytes) {
          ASSERT_GE(charged, bytes);
          charged -= bytes;
        });

    ASSERT_FALSE(res.has_value());
    EXPECT_NE(res.error().find("autotune fatal stream fence failure"), std::string::npos)
        << res.error();
    EXPECT_EQ(exec.record_calls, 1);
    EXPECT_EQ(charged, vmm_pool_bytes);
    EXPECT_EQ(dev->memory->reservations(), 1U);
    EXPECT_EQ(dev->memory->backings(), 1U);
    EXPECT_GT(base::ProcessRetained(), retained_before);
  }
}

TEST(KernelAutotuneTest, BackendStartupAutotuneTimingMarkFailurePreservesWorkspaceWork) {
  static constexpr std::array<format::Encoding, 1> kF16 = {format::Encoding::kF16};
  static constexpr std::array<format::Encoding, 1> kF32 = {format::Encoding::kF32};
  static constexpr std::array<format::Layout, 1> kDense = {format::Layout::kDense};
  static constexpr std::array<execution::OperandRule, 3> kRules = {{
      {.operand = 0, .encodings = kF16, .layouts = kDense},
      {.operand = 1, .encodings = kF32, .layouts = kDense},
      {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
  }};
  std::vector<execution::Implementation> impls;
  for (int i = 0; i < 8; ++i) {
    impls.push_back(execution::Implementation{
        .name = "test.matmul.cand_" + std::to_string(i),
        .operation = ir::Primitive(ir::Op::kMatMul),
        .source = "test",
        .revision = "rev1",
        .build = "build1",
        .variant = "v" + std::to_string(i),
        .version = 1,
        .capability =
            execution::Capability{
                .op = ir::Primitive(ir::Op::kMatMul),
                .operands = kRules,
                .rung = execution::Rung::kNative,
                .priority = static_cast<std::uint16_t>(100 - i),
            },
    });
  }
  auto reg = execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  const planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  const planner::Policy policy{};
  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
      },
  };
  const StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 1, .timed_runs = 1, .rows_to_tune = {1}},
  };

  struct DummyLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct DummyProgram final : public kernels::StepProgram {
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 1; }
    std::span<const kernels::InputSlot> inputs() const override { return {}; }
    std::span<const kernels::OutputSlot> outputs() const override { return {}; }
    std::span<const kernels::TensorUse> tensors() const override { return {}; }
    std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch&) override { return {}; }
    std::expected<void, kernels::StepFailure> Run(kernels::StepLaunch&,
                                                  providers::NativeStream) const override {
      return {};
    }
  };
  struct QueueingWorkspaceBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    providers::DeviceExecution& exec;
    providers::StreamId stream;
    QueueingWorkspaceBackend(const execution::Registry& r, planner::DeviceFacts d,
                             providers::DeviceExecution& e, providers::StreamId s)
        : reg_ref(r), dev_facts(std::move(d)), exec(e), stream(s) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend sb{};
      sb.lower = [](const kernels::LowerInput&)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        return std::make_unique<DummyProgram>();
      };
      return sb;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(
        std::span<const std::uint64_t> workspaces) override {
      auto native = exec.Submission(stream);
      if (!native) return std::unexpected(native.error().detail);
      const auto status =
          providers::FillAsync(*native, reinterpret_cast<void*>(workspaces[0]), 0x5A, 256);
      if (!status.ok()) return std::unexpected(status.text());
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<DummyLaunch>();
    }
  };
  struct TrackingExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    int fail_record_from = 0;
    int record_calls = 0;
    int completed_fences = 0;

    TrackingExecution(providers::DeviceExecution& e, int fail_from)
        : inner(e), fail_record_from(fail_from) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
      ++record_calls;
      if (fail_record_from > 0 && record_calls >= fail_record_from) {
        return std::unexpected(
            providers::Failure{.error = providers::ProviderError::kUnknown,
                               .detail = "injected Record failure on final workspace drain"});
      }
      return inner.Record(s);
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      auto state = inner.Query(f);
      if (state && *state == providers::FenceState::kComplete) {
        ++completed_fences;
      }
      return state;
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };
  struct TimingMarkFailureReset {
    ~TimingMarkFailureReset() { providers::fake::ClearTimingMarkFailure(); }
  };

  // Case A: CreateTimingMark fails across all 8 dense candidates after BindWorkspaces queued
  // work on the stream; finalize_and_drain must fence before releasing VMM backing.
  {
    TimingMarkFailureReset reset;
    providers::fake::FailNextTimingMarkCreation(8);
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    TrackingExecution exec(*dev->execution, /*fail_from=*/0);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    std::uint64_t charged = 0;
    int fences_at_release = 0;
    auto res = RunBackendStartupAutotune(
        cfg, device, *reg, policy, shapes, *dev->memory, 0, exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<QueueingWorkspaceBackend>(*reg, device, exec, *stream);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          charged += bytes;
          return true;
        },
        [&](std::uint64_t bytes) {
          fences_at_release = exec.completed_fences;
          ASSERT_GE(charged, bytes);
          charged -= bytes;
        });

    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->candidates_succeeded, 0U);
    EXPECT_NE(res->last_error.find("CreateTimingMark"), std::string::npos) << res->last_error;
    // 1 fence for initial FillAsync + 1 fence in finalize_and_drain for BindWorkspaces work.
    EXPECT_EQ(exec.record_calls, 2);
    EXPECT_EQ(fences_at_release, 2);
    EXPECT_EQ(charged, 0U);
    EXPECT_EQ(dev->memory->reservations(), 0U);
    EXPECT_EQ(dev->memory->backings(), 0U);
    EXPECT_TRUE(exec.DestroyStream(*stream).has_value());
  }

  // Case B: Same 8 CreateTimingMark failures, but final drain fence fails -> fatal error,
  // VMM backing and budget charge remain pinned.
  {
    TimingMarkFailureReset reset;
    providers::fake::FailNextTimingMarkCreation(8);
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    TrackingExecution exec(*dev->execution, /*fail_from=*/2);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    std::uint64_t vmm_pool_bytes = 0;
    std::uint64_t charged = 0;
    const std::size_t retained_before = base::ProcessRetained();
    auto res = RunBackendStartupAutotune(
        cfg, device, *reg, policy, shapes, *dev->memory, 0, exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<QueueingWorkspaceBackend>(*reg, device, exec, *stream);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          if (vmm_pool_bytes == 0) vmm_pool_bytes = bytes;
          charged += bytes;
          return true;
        },
        [&](std::uint64_t bytes) {
          ASSERT_GE(charged, bytes);
          charged -= bytes;
        });

    ASSERT_FALSE(res.has_value());
    EXPECT_NE(res.error().find("autotune fatal stream fence failure"), std::string::npos)
        << res.error();
    EXPECT_EQ(exec.record_calls, 2);
    EXPECT_EQ(charged, vmm_pool_bytes);
    EXPECT_EQ(dev->memory->reservations(), 1U);
    EXPECT_EQ(dev->memory->backings(), 1U);
    EXPECT_GT(base::ProcessRetained(), retained_before);
  }
}

TEST(KernelAutotuneTest, TimeOnDeviceStreamRetainsInFlightTimingMarksOnFenceFailure) {
  struct FailAllRecordExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    int record_calls = 0;

    explicit FailAllRecordExecution(providers::DeviceExecution& e) : inner(e) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId) override {
      ++record_calls;
      return std::unexpected(
          providers::Failure{.error = providers::ProviderError::kUnknown,
                             .detail = "permanent Record failure after RecordTimingMark"});
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      return inner.Query(f);
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };

  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  FailAllRecordExecution exec(*dev->execution);
  auto stream = exec.CreateStream(providers::StreamPriority{});
  ASSERT_TRUE(stream.has_value());

  const std::size_t retained_before = base::ProcessRetained();
  auto timed = TimeOnDeviceStream(
      exec, *stream, /*warmup_runs=*/0, /*timed_runs=*/1,
      [](providers::NativeStream) -> std::expected<void, std::string> { return {}; });
  ASSERT_FALSE(timed.has_value());
  // Both timed-run loop and PendingSyncGuard attempted Record because unfenced_work stayed true.
  EXPECT_EQ(exec.record_calls, 2);
  // Both begin and end TimingMarks must be retained (not destroyed) while still queued on stream.
  EXPECT_GE(base::ProcessRetained(), retained_before + 2U);

  // Drain the underlying fake stream directly: the queued RecordTimingMark callbacks write to
  // the retained Mark objects. Under ASan this catches any UAF if MarkGuard destroyed them.
  auto drain_fence = dev->execution->Record(*stream);
  ASSERT_TRUE(drain_fence.has_value());
  auto state = dev->execution->Query(*drain_fence);
  ASSERT_TRUE(state.has_value());
  EXPECT_EQ(*state, providers::FenceState::kComplete);
  ASSERT_TRUE(dev->execution->Release(*drain_fence).has_value());
  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, BackendStartupAutotuneRetainsInFlightProgramAndSkipsSubsequentBind) {
  const auto reg = MakeTestMatMulRegistry();
  const planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  const planner::Policy policy{};
  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
      },
  };
  const StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 0, .timed_runs = 1, .rows_to_tune = {1}},
  };

  struct DummyLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct AsyncHostReadingProgram final : public kernels::StepProgram {
    int& bind_calls;
    int& destroyed_count;
    std::uint64_t dst_addr;
    std::vector<std::uint8_t> payload;

    AsyncHostReadingProgram(int& bc, int& dc, std::uint64_t dst)
        : bind_calls(bc), destroyed_count(dc), dst_addr(dst), payload(256, 0xAB) {}
    ~AsyncHostReadingProgram() override { ++destroyed_count; }

    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 1; }
    std::span<const kernels::InputSlot> inputs() const override { return {}; }
    std::span<const kernels::OutputSlot> outputs() const override { return {}; }
    std::span<const kernels::TensorUse> tensors() const override { return {}; }
    std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch&) override {
      ++bind_calls;
      return {};
    }
    std::expected<void, kernels::StepFailure> Run(
        kernels::StepLaunch&, providers::NativeStream native_stream) const override {
      // Queue a host-to-device copy reading this StepProgram's member buffer.
      // If the StepProgram were destroyed before the stream completes, draining
      // the stream would trigger a heap-use-after-free under ASan.
      const auto st =
          providers::CopyAsync(native_stream, reinterpret_cast<void*>(dst_addr), payload.data(),
                               payload.size(), providers::CopyKind::kHostToDevice);
      if (!st.ok()) {
        return std::unexpected(kernels::StepFailure{.detail = st.text()});
      }
      return {};
    }
  };
  struct TrackingBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    int& lower_calls;
    int& bind_calls;
    int& destroyed_count;
    TrackingBackend(const execution::Registry& r, planner::DeviceFacts d, int& lc, int& bc, int& dc)
        : reg_ref(r),
          dev_facts(std::move(d)),
          lower_calls(lc),
          bind_calls(bc),
          destroyed_count(dc) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend sb{};
      sb.lower = [this](const kernels::LowerInput& in)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        ++lower_calls;
        return std::make_unique<AsyncHostReadingProgram>(bind_calls, destroyed_count,
                                                         in.addresses.activations);
      };
      return sb;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<DummyLaunch>();
    }
  };
  struct FailRecordFromSecondExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    int record_calls = 0;

    explicit FailRecordFromSecondExecution(providers::DeviceExecution& e) : inner(e) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
      ++record_calls;
      // Call 1: initial FillAsync (succeeds). Call 2+: candidate 0 timed fence (fails).
      if (record_calls >= 2) {
        return std::unexpected(
            providers::Failure{.error = providers::ProviderError::kUnknown,
                               .detail = "injected Record failure on candidate 0"});
      }
      return inner.Record(s);
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      return inner.Query(f);
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };

  auto dev = providers::OpenDevice(0);
  ASSERT_TRUE(dev.has_value());
  FailRecordFromSecondExecution exec(*dev->execution);
  auto stream = exec.CreateStream(providers::StreamPriority{});
  ASSERT_TRUE(stream.has_value());

  int lower_calls = 0;
  int bind_calls = 0;
  int destroyed_count = 0;
  std::uint64_t charged = 0;
  auto res = RunBackendStartupAutotune(
      cfg, device, reg, policy, shapes, *dev->memory, 0, exec, *stream,
      [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
        return std::make_unique<TrackingBackend>(reg, device, lower_calls, bind_calls,
                                                 destroyed_count);
      },
      [](std::uint64_t) { return true; }, [](std::uint64_t) {},
      [&](std::uint64_t bytes) {
        charged += bytes;
        return true;
      },
      [&](std::uint64_t bytes) {
        ASSERT_GE(charged, bytes);
        charged -= bytes;
      });

  ASSERT_FALSE(res.has_value());
  EXPECT_NE(res.error().find("autotune fatal stream fence failure"), std::string::npos)
      << res.error();
  // Candidate 2 must never lower or rebind *step_launch after candidate 1's fence failed.
  EXPECT_EQ(lower_calls, 1);
  EXPECT_EQ(bind_calls, 1);
  // In-flight StepProgram must be retained, not destroyed.
  EXPECT_EQ(destroyed_count, 0);
  EXPECT_GT(charged, 0U);
  EXPECT_EQ(dev->memory->reservations(), 1U);
  EXPECT_EQ(dev->memory->backings(), 1U);

  // Drain the underlying fake stream directly: the queued CopyAsync reads Program::payload
  // into the retained VMM activation buffer. Under ASan this proves both ends stayed alive.
  auto drain_fence = dev->execution->Record(*stream);
  ASSERT_TRUE(drain_fence.has_value());
  auto state = dev->execution->Query(*drain_fence);
  ASSERT_TRUE(state.has_value());
  EXPECT_EQ(*state, providers::FenceState::kComplete);
  ASSERT_TRUE(dev->execution->Release(*drain_fence).has_value());
  EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
}

TEST(KernelAutotuneTest, UnfencedWorkTracksRetryAndAvoidsDuplicateFences) {
  struct SelectiveFaultExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    int fail_record_call = 0;
    int fail_query_call = 0;
    int record_calls = 0;
    int query_calls = 0;

    SelectiveFaultExecution(providers::DeviceExecution& e, int fr, int fq)
        : inner(e), fail_record_call(fr), fail_query_call(fq) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
      ++record_calls;
      if (record_calls == fail_record_call) {
        return std::unexpected(providers::Failure{.error = providers::ProviderError::kUnknown,
                                                  .detail = "transient Record failure"});
      }
      return inner.Record(s);
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      ++query_calls;
      if (query_calls == fail_query_call) {
        return std::unexpected(providers::Failure{.error = providers::ProviderError::kUnknown,
                                                  .detail = "transient Query failure"});
      }
      return inner.Query(f);
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };

  // Subcase A: Transient Record failure on timed run -> unfenced_work remains true so
  // PendingSyncGuard retries Record, drains the stream, and DestroyStream succeeds.
  {
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    SelectiveFaultExecution exec(*dev->execution, /*fail_record_call=*/1, /*fail_query_call=*/0);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    auto timed = TimeOnDeviceStream(
        exec, *stream, /*warmup_runs=*/0, /*timed_runs=*/1,
        [](providers::NativeStream) -> std::expected<void, std::string> { return {}; });
    ASSERT_FALSE(timed.has_value());
    EXPECT_EQ(exec.record_calls, 2);
    EXPECT_EQ(exec.query_calls, 1);
    EXPECT_TRUE(exec.DestroyStream(*stream).has_value());
  }

  // Subcase B: Transient Query failure on timed run -> unfenced_work was cleared when Record
  // succeeded, so PendingSyncGuard retries Query without recording a duplicate fence.
  {
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    SelectiveFaultExecution exec(*dev->execution, /*fail_record_call=*/0, /*fail_query_call=*/1);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    auto timed = TimeOnDeviceStream(
        exec, *stream, /*warmup_runs=*/0, /*timed_runs=*/1,
        [](providers::NativeStream) -> std::expected<void, std::string> { return {}; });
    ASSERT_FALSE(timed.has_value());
    EXPECT_EQ(exec.record_calls, 1);
    EXPECT_EQ(exec.query_calls, 2);
    EXPECT_TRUE(exec.DestroyStream(*stream).has_value());
  }
}

TEST(KernelAutotuneTest, BackendStartupAutotuneRecoveredFenceDestroysDeferredTimingMarks) {
  const auto reg = MakeTestMatMulRegistry();
  const planner::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  const planner::Policy policy{};
  const std::vector<AutotuneShapeCandidate> shapes{
      AutotuneShapeCandidate{
          .op = ir::Primitive(ir::Op::kMatMul),
          .weight_encoding = format::Encoding::kF16,
          .input_encoding = format::Encoding::kF32,
          .output_encoding = format::Encoding::kF32,
          .k = 64,
          .n = 64,
      },
  };
  const StartupAutotuneConfig cfg{
      .enabled = true,
      .options = {.warmup_runs = 0, .timed_runs = 1, .rows_to_tune = {1}},
  };

  struct DummyLaunch final : public kernels::StepLaunch {
    std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Capture(
        providers::NativeStream,
        const std::function<std::expected<void, kernels::StepFailure>()>&) override {
      return std::unexpected(kernels::StepFailure{.detail = "unused"});
    }
    std::expected<void, kernels::StepFailure> Launch(providers::NativeStream,
                                                     const kernels::Recorded&) override {
      return {};
    }
  };
  struct NoopProgram final : public kernels::StepProgram {
    int& destroyed_count;
    explicit NoopProgram(int& dc) : destroyed_count(dc) {}
    ~NoopProgram() override { ++destroyed_count; }
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 1; }
    std::span<const kernels::InputSlot> inputs() const override { return {}; }
    std::span<const kernels::OutputSlot> outputs() const override { return {}; }
    std::span<const kernels::TensorUse> tensors() const override { return {}; }
    std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch&) override { return {}; }
    std::expected<void, kernels::StepFailure> Run(kernels::StepLaunch&,
                                                  providers::NativeStream) const override {
      return {};
    }
  };
  struct ProbeBackend final : public kernels::DeviceBackend {
    const execution::Registry& reg_ref;
    planner::DeviceFacts dev_facts;
    int& destroyed_count;
    ProbeBackend(const execution::Registry& r, planner::DeviceFacts d, int& dc)
        : reg_ref(r), dev_facts(std::move(d)), destroyed_count(dc) {}
    std::uint64_t library_workspace_bytes() const override { return 4096; }
    std::uint64_t persistent_bytes() const override { return 0; }
    std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t) override { return 0; }
    const execution::Registry& registry() const override { return reg_ref; }
    const planner::DeviceFacts& device() const override { return dev_facts; }
    kernels::StepBackend Backend() override {
      kernels::StepBackend sb{};
      sb.lower = [this](const kernels::LowerInput&)
          -> std::expected<std::unique_ptr<kernels::StepProgram>, std::string> {
        return std::make_unique<NoopProgram>(destroyed_count);
      };
      return sb;
    }
    std::expected<void, std::string> FundConstruction(std::function<bool(std::uint64_t)>,
                                                      std::function<void(std::uint64_t)>) override {
      return {};
    }
    std::expected<void, std::string> Declare(std::span<const execution::TunedShape>,
                                             std::function<bool(std::uint64_t)>,
                                             std::function<void(std::uint64_t)>,
                                             kernels::DeclaredDefaults) override {
      return {};
    }
    std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t>) override {
      return {};
    }
    void ReleaseWorkspaces() override {}
    std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> Launch(providers::AddressRange,
                                                                            bool) override {
      return std::make_unique<DummyLaunch>();
    }
  };
  struct WindowedFailRecordExecution final : public providers::DeviceExecution {
    providers::DeviceExecution& inner;
    int fail_start = 0;
    int fail_end = 0;  // inclusive; 0 means fail forever from fail_start
    int record_calls = 0;

    WindowedFailRecordExecution(providers::DeviceExecution& e, int start, int end)
        : inner(e), fail_start(start), fail_end(end) {}

    std::expected<providers::StreamId, providers::Failure> CreateStream(
        providers::StreamPriority priority) override {
      return inner.CreateStream(priority);
    }
    std::expected<void, providers::Failure> DestroyStream(providers::StreamId s) override {
      return inner.DestroyStream(s);
    }
    std::expected<void, providers::Failure> Copy(providers::StreamId s, std::uint64_t dst,
                                                 std::uint64_t src, base::Bytes sz) override {
      return inner.Copy(s, dst, src, sz);
    }
    std::expected<void, providers::Failure> Zero(providers::StreamId s, std::uint64_t dst,
                                                 base::Bytes sz) override {
      return inner.Zero(s, dst, sz);
    }
    std::expected<providers::NativeStream, providers::Failure> Submission(
        providers::StreamId s) override {
      return inner.Submission(s);
    }
    std::expected<void, providers::Failure> Wait(providers::StreamId s,
                                                 providers::FenceId f) override {
      return inner.Wait(s, f);
    }
    std::expected<providers::FenceId, providers::Failure> Record(providers::StreamId s) override {
      ++record_calls;
      if (record_calls >= fail_start && (fail_end == 0 || record_calls <= fail_end)) {
        return std::unexpected(
            providers::Failure{.error = providers::ProviderError::kUnknown,
                               .detail = "injected Record failure during autotune timing"});
      }
      return inner.Record(s);
    }
    std::expected<providers::FenceState, providers::Failure> Query(providers::FenceId f) override {
      return inner.Query(f);
    }
    std::expected<void, providers::Failure> Release(providers::FenceId f) override {
      return inner.Release(f);
    }
  };

  // Subcase A: Two injected Record failures inside TimeOnDeviceStreamTracked (calls 2 and 3),
  // followed by a successful outer drain in finalize_and_drain (call 4). All timing marks must
  // be destroyed (0 leaked / 0 retained), VMM budget refunded to 0, and DestroyStream succeeds.
  {
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    WindowedFailRecordExecution exec(*dev->execution, /*start=*/2, /*end=*/3);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    const std::size_t marks_before = providers::fake::LiveTimingMarks();
    const std::size_t retained_before = base::ProcessRetained();
    int destroyed_count = 0;
    std::uint64_t charged = 0;
    auto res = RunBackendStartupAutotune(
        cfg, device, reg, policy, shapes, *dev->memory, 0, exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<ProbeBackend>(reg, device, destroyed_count);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          charged += bytes;
          return true;
        },
        [&](std::uint64_t bytes) {
          ASSERT_GE(charged, bytes);
          charged -= bytes;
        });

    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(exec.record_calls, 4);
    EXPECT_EQ(providers::fake::LiveTimingMarks(), marks_before);
    EXPECT_EQ(base::ProcessRetained(), retained_before);
    EXPECT_EQ(destroyed_count, 1);
    EXPECT_EQ(charged, 0U);
    EXPECT_EQ(dev->memory->reservations(), 0U);
    EXPECT_EQ(dev->memory->backings(), 0U);
    EXPECT_TRUE(exec.DestroyStream(*stream).has_value());
  }

  // Subcase B: Outer drain ALSO fails (calls >= 2 all fail). Deferred timing marks must be
  // retained via base::RetainForProcess so draining the underlying fake stream has 0 UAF under
  // ASan and 0 leaks under LSan.
  {
    auto dev = providers::OpenDevice(0);
    ASSERT_TRUE(dev.has_value());
    WindowedFailRecordExecution exec(*dev->execution, /*start=*/2, /*end=*/0);
    auto stream = exec.CreateStream(providers::StreamPriority{});
    ASSERT_TRUE(stream.has_value());

    const std::size_t marks_before = providers::fake::LiveTimingMarks();
    const std::size_t retained_before = base::ProcessRetained();
    int destroyed_count = 0;
    std::uint64_t charged = 0;
    auto res = RunBackendStartupAutotune(
        cfg, device, reg, policy, shapes, *dev->memory, 0, exec, *stream,
        [&]() -> std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string> {
          return std::make_unique<ProbeBackend>(reg, device, destroyed_count);
        },
        [](std::uint64_t) { return true; }, [](std::uint64_t) {},
        [&](std::uint64_t bytes) {
          charged += bytes;
          return true;
        },
        [&](std::uint64_t bytes) {
          ASSERT_GE(charged, bytes);
          charged -= bytes;
        });

    ASSERT_FALSE(res.has_value());
    EXPECT_NE(res.error().find("autotune fatal stream fence failure"), std::string::npos)
        << res.error();
    EXPECT_EQ(exec.record_calls, 4);
    EXPECT_EQ(providers::fake::LiveTimingMarks(), marks_before + 2U);
    EXPECT_GE(base::ProcessRetained(), retained_before + 2U);
    EXPECT_EQ(destroyed_count, 0);
    EXPECT_GT(charged, 0U);
    EXPECT_EQ(dev->memory->reservations(), 1U);
    EXPECT_EQ(dev->memory->backings(), 1U);

    // Drain the underlying fake stream directly: queued RecordTimingMark callbacks write to
    // the retained Mark objects. Under ASan this catches any UAF if CleanupGuard destroyed them.
    auto drain_fence = dev->execution->Record(*stream);
    ASSERT_TRUE(drain_fence.has_value());
    auto state = dev->execution->Query(*drain_fence);
    ASSERT_TRUE(state.has_value());
    EXPECT_EQ(*state, providers::FenceState::kComplete);
    ASSERT_TRUE(dev->execution->Release(*drain_fence).has_value());
    EXPECT_TRUE(dev->execution->DestroyStream(*stream).has_value());
  }
}

// A raced workload is recorded under its own key, even when every default
// stood, so a restart reuses it instead of racing again by wall time; any
// other workload (policy, shapes, rows) misses.
TEST(KernelAutotuneTest, CacheKeepsEachWorkloadsResultIncludingNoWinners) {
  const auto temp_dir = std::filesystem::temp_directory_path() /
                        ("llmp-autotune-workload-" + std::to_string(::getpid()));
  std::filesystem::remove_all(temp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{temp_dir};

  AutotuneShapeCandidate shape{};
  shape.k = 3584;
  shape.n = 14336;
  shape.weight_encoding = format::Encoding::kQ4_0;
  const std::array<AutotuneShapeCandidate, 1> shapes{shape};
  const base::Sha256Digest policy_a{}, policy_b{1};
  const AutotuneOptions options;
  const std::string workload = AutotuneWorkloadDigest(policy_a, shapes, options);
  EXPECT_EQ(workload, AutotuneWorkloadDigest(policy_a, shapes, options));
  EXPECT_NE(workload, AutotuneWorkloadDigest(policy_b, shapes, options));
  auto other_shape = shape;
  other_shape.weight_params.k_bits = 4;
  EXPECT_NE(workload, AutotuneWorkloadDigest(
                          policy_a, std::array<AutotuneShapeCandidate, 1>{other_shape}, options));
  AutotuneOptions other_rows;
  other_rows.rows_to_tune = {1, 2};
  EXPECT_NE(workload, AutotuneWorkloadDigest(policy_a, shapes, other_rows));

  const KernelAutotuneCacheKey none{.device_class = "sm_121",
                                    .driver = "580.178.04",
                                    .build_digest = "test-workload",
                                    .workload = workload};
  EXPECT_FALSE(LoadKernelAutotuneCache(temp_dir, none).has_value());
  ASSERT_TRUE(SaveKernelAutotuneCache(temp_dir, none, OwnedTunedShapes{}).has_value());
  const auto kept = LoadKernelAutotuneCache(temp_dir, none);
  ASSERT_TRUE(kept.has_value());
  EXPECT_TRUE(kept->empty());

  execution::TunedShape mm{};
  mm.rows = 256;
  mm.k = 3584;
  mm.n = 14336;
  mm.measured_winner = true;
  mm.op = ir::Primitive(ir::Op::kMatMul);
  OwnedTunedShapes won;
  won.Add("mm.winner", mm, 1.2F);
  auto other = none;
  other.workload = AutotuneWorkloadDigest(policy_b, shapes, options);
  ASSERT_TRUE(SaveKernelAutotuneCache(temp_dir, other, won).has_value());
  const auto loaded = LoadKernelAutotuneCache(temp_dir, other);
  ASSERT_TRUE(loaded.has_value());
  ASSERT_EQ(loaded->size(), 1U);
  EXPECT_EQ(loaded->shapes()[0].implementation, "mm.winner");
  // The first workload's record is its own, still without winners.
  const auto again = LoadKernelAutotuneCache(temp_dir, none);
  ASSERT_TRUE(again.has_value());
  EXPECT_TRUE(again->empty());
  EXPECT_NE(KernelAutotuneCachePath(temp_dir, none), KernelAutotuneCachePath(temp_dir, other));
}

}  // namespace
}  // namespace llmp::runtime
