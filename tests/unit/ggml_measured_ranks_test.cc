// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

#include "execution/registry.h"
#include "kernels/ggml/fa2_prefill.h"
#include "kernels/ggml/measured_ranks.h"

namespace {
namespace ex = llmp::execution;
namespace ir = llmp::ir;
using ex::Registry;
using llmp::format::Encoding;
using llmp::format::Layout;
ex::Implementation Capable(std::string name, ex::Capability capability, std::uint32_t version = 1) {
  return {.name = std::move(name),
          .operation = capability.op,
          .source = "test",
          .revision = "test",
          .build = "test",
          .variant = "test",
          .version = version,
          .capability = capability};
}
TEST(GgmlMeasuredRanksTest, DeviceRanksRequireEveryMeasuredFactAndUnbatchedOperands) {
  const auto data = llmp::kernels::ggml::MeasuredRanks();
  ASSERT_GE(data.records.size(), 2U);
  for (const auto& record : data.records) {
    SCOPED_TRACE(record.implementation);
    // Routed rows (stacked experts, [k, slots, rows] inputs): their own test
    // below, RoutedMmvqCellsMatchOnlyTheirShapeRowsAndDevice.
    if (record.op == ir::Primitive(ir::Op::kMatMulId)) continue;
    const bool product = record.op == ir::Primitive(ir::Op::kMatMul);
    std::array operands{
        ex::OperandFormat{.operand = 0,
                          .stacked = record.stacked,
                          .encoding = record.encoding,
                          .layout = record.layout,
                          .params = record.params,
                          .ne = {record.k, record.n, 1, 1}},
        ex::OperandFormat{
            .operand = 1,
            .encoding = product ? Encoding::kF32 : Encoding::kI32,
            .layout = Layout::kDense,
            .ne = {product ? record.k : record.rows_min, product ? record.rows_min : 1, 1, 1}},
        ex::OperandFormat{.operand = ex::kOutputOperand,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {product ? record.n : record.k, record.rows_min, 1, 1}},
    };
    const std::uint32_t query_sms =
        record.multiprocessors != 0 ? record.multiprocessors : record.min_multiprocessors;
    ex::CapabilityQuery query{.op = record.op,
                              .operands = operands,
                              .rows = record.rows_min,
                              .k = record.k,
                              .n = record.n,
                              .arch = record.arch,
                              .features = record.min_features,
                              .device_class = record.device_class,
                              .device_model = record.device_model,
                              .multiprocessors = query_sms};
    const std::span<const ex::DeviceMeasuredRank> single_record(&record, 1);
    ASSERT_EQ(ex::DeviceRank(query, record.implementation, single_record, record.version), 0U);
    EXPECT_FALSE(ex::DeviceRank(query, "fake.unmeasured", single_record));
    EXPECT_FALSE(
        ex::DeviceRank(query, record.implementation, single_record, record.version == 1 ? 2U : 1U));
    auto registry =
        Registry::Create(
            {Capable(std::string(record.implementation), {.op = record.op}, record.version),
             Capable("fake.alternative", {.op = record.op, .priority = 100})},
            ex::RankData{{record}})
            .value();
    const auto unranked =
        Registry::Create(
            {Capable(std::string(record.implementation), {.op = record.op}, record.version),
             Capable("fake.alternative", {.op = record.op, .priority = 100})})
            .value();
    EXPECT_EQ(unranked.at(ex::Candidates(unranked, query).front()).name, "fake.alternative");
    EXPECT_EQ(registry.at(ex::Candidates(registry, query).front()).name, record.implementation);
    const auto original = query;
    const auto original_operands = operands;
    const auto misses = [&] {
      EXPECT_FALSE(ex::DeviceRank(query, record.implementation, single_record, record.version));
      query = original;
      operands = original_operands;
    };
    if (!record.device_class.empty()) {
      query.device_class = "sm_89";
      misses();
    }
    if (!record.device_model.empty()) {
      query.device_model = "another device";
      misses();
    }
    if (record.arch != 0) {
      --query.arch;
      misses();
    }
    if (record.multiprocessors != 0) {
      --query.multiprocessors;
      misses();
    }
    if (record.min_features != 0) {
      query.features = 0;
      misses();
    }
    if (record.min_multiprocessors > 0) {
      query.multiprocessors = record.min_multiprocessors - 1;
      misses();
    }
    if (record.max_multiprocessors > 0) {
      query.multiprocessors = record.max_multiprocessors + 1;
      misses();
    }
    query.op = ir::Primitive(ir::Op::kAdd);
    misses();
    operands[0].encoding = Encoding::kBF16;
    misses();
    operands[0].layout = Layout::kDense;
    misses();
    operands[0].params.tensor_scale = !operands[0].params.tensor_scale;
    misses();
    operands[0].params.half_bit = !operands[0].params.half_bit;
    misses();
    auto half_bit_record = record;
    half_bit_record.params.half_bit = !half_bit_record.params.half_bit;
    const auto half_bit_registry =
        Registry::Create(
            {Capable(std::string(record.implementation), {.op = record.op}, record.version),
             Capable("fake.alternative", {.op = record.op, .priority = 100})},
            ex::RankData{{half_bit_record}})
            .value();
    EXPECT_NE(half_bit_registry.RankDigest(), registry.RankDigest());
    ++operands[0].params.block_rows;
    misses();
    ++operands[0].params.block_cols;
    misses();
    auto block_rows_record = record;
    ++block_rows_record.params.block_rows;
    const auto block_rows_registry =
        Registry::Create(
            {Capable(std::string(record.implementation), {.op = record.op}, record.version),
             Capable("fake.alternative", {.op = record.op, .priority = 100})},
            ex::RankData{{block_rows_record}})
            .value();
    EXPECT_NE(block_rows_registry.RankDigest(), registry.RankDigest());
    auto block_cols_record = record;
    ++block_cols_record.params.block_cols;
    const auto block_cols_registry =
        Registry::Create(
            {Capable(std::string(record.implementation), {.op = record.op}, record.version),
             Capable("fake.alternative", {.op = record.op, .priority = 100})},
            ex::RankData{{block_cols_record}})
            .value();
    EXPECT_NE(block_cols_registry.RankDigest(), registry.RankDigest());
    ++operands[0].stacked;
    misses();
    // Outside the rows' band (the product's input carrying the rows too).
    for (const std::uint64_t rows : {record.rows_min - 1, record.rows_max + 1}) {
      query.rows = rows;
      if (product) operands[1].ne[1] = rows;
      misses();
    }
    query.rows = record.rows_max;
    if (product) operands[1].ne[1] = record.rows_max;
    EXPECT_EQ(ex::DeviceRank(query, record.implementation, single_record, record.version), 0U);
    query = original;
    operands = original_operands;
    ++query.k;
    misses();
    ++query.n;
    misses();
    ++operands[0].ne[0];
    misses();
    ++operands[0].ne[1];
    misses();
    ++operands[1].ne[product ? 1 : 0];
    misses();
    for (auto& operand : operands) {
      for (const std::size_t dimension : {2U, 3U}) {
        operand.ne[dimension] = 2;
        misses();
      }
    }
    query.operands = {};
    misses();
    query.operands = std::span(operands).first(1);
    misses();
    const std::array override{ex::MeasuredRank{.implementation = "fake.alternative", .rank = 0}};
    query.measured = override;
    EXPECT_EQ(registry.at(ex::Candidates(registry, query).front()).name, "fake.alternative");
  }
}

TEST(GgmlMeasuredRanksTest, RetiringDenseQ8MmvqPreservesPreparedAndOtherEncodings) {
  const auto ranks = llmp::kernels::ggml::MeasuredMmvqRanks();
  for (const auto encoding : {Encoding::kQ8_0, Encoding::kQ4_0, Encoding::kQ6_K}) {
    for (const std::uint64_t rows : std::array<std::uint64_t, 2>{5, 8}) {
      const std::array operands{ex::OperandFormat{.operand = 0,
                                                  .encoding = encoding,
                                                  .layout = Layout::kGgmlBlocks,
                                                  .ne = {256, 128, 1, 1}},
                                ex::OperandFormat{.operand = 1,
                                                  .encoding = Encoding::kF32,
                                                  .layout = Layout::kDense,
                                                  .ne = {256, rows, 1, 1}}};
      const ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kMatMul),
                                      .operands = operands,
                                      .rows = rows,
                                      .k = 256,
                                      .n = 128,
                                      .arch = 121,
                                      .features = ex::kInt8Mma,
                                      .device_class = "sm_121",
                                      .device_model = "NVIDIA GB10",
                                      .multiprocessors = 48};
      EXPECT_EQ(ex::DeviceRank(query, "ggml.mul_mat.mmvq", ranks).has_value(),
                encoding != Encoding::kQ8_0);
      EXPECT_EQ(ex::DeviceRank(query, "llmp.mmvq.prepared", ranks), 0U);
    }
  }
  // Q4_K at 3..8 rows routes to llmp.vecq.dense (VecQMmaKernel) on GB10 rather than MMVQ.
  for (const std::uint64_t rows : std::array<std::uint64_t, 2>{5, 8}) {
    const std::array operands{ex::OperandFormat{.operand = 0,
                                                .encoding = Encoding::kQ4_K,
                                                .layout = Layout::kGgmlBlocks,
                                                .ne = {256, 128, 1, 1}},
                              ex::OperandFormat{.operand = 1,
                                                .encoding = Encoding::kF32,
                                                .layout = Layout::kDense,
                                                .ne = {256, rows, 1, 1}}};
    const ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kMatMul),
                                    .operands = operands,
                                    .rows = rows,
                                    .k = 256,
                                    .n = 128,
                                    .arch = 121,
                                    .features = ex::kInt8Mma,
                                    .device_class = "sm_121",
                                    .device_model = "NVIDIA GB10",
                                    .multiprocessors = 48};
    EXPECT_FALSE(ex::DeviceRank(query, "ggml.mul_mat.mmvq", ranks).has_value());
    EXPECT_FALSE(ex::DeviceRank(query, "llmp.mmvq.prepared", ranks).has_value());
  }
}

// The implicit conv1d GEMM's per-device gates: measured devices keep their own
// bounds, unlisted Ampere+ devices inherit the capability-based default gate,
// unlisted Blackwell (sm_120+) devices inherit the Blackwell gate, and pre-Ampere
// architectures keep the decomposition.
TEST(GgmlMeasuredRanksTest, ConvGemmGatesInheritCapabilityDefaultsForUnlistedCudaDevices) {
  using llmp::kernels::ggml::ConvGemmGateFor;
  const auto* gb10 = ConvGemmGateFor(121);
  ASSERT_NE(gb10, nullptr);
  EXPECT_EQ(gb10->max_field, 896U);
  EXPECT_EQ(gb10->max_group_outputs, UINT64_MAX);
  EXPECT_EQ(gb10->min_group_inputs, 16U);
  const auto* sm120 = ConvGemmGateFor(120);
  ASSERT_NE(sm120, nullptr);
  EXPECT_EQ(sm120->max_field, 896U);
  EXPECT_EQ(sm120->max_group_outputs, UINT64_MAX);
  const auto* sm86 = ConvGemmGateFor(86);
  ASSERT_NE(sm86, nullptr);
  EXPECT_EQ(sm86->max_field, 896U);
  EXPECT_EQ(sm86->max_group_outputs, 384U);
  EXPECT_EQ(sm86->min_group_inputs, 32U);
  const auto* sm89 = ConvGemmGateFor(89);
  ASSERT_NE(sm89, nullptr);
  EXPECT_EQ(sm89->max_field, 896U);
  EXPECT_EQ(sm89->max_group_outputs, 384U);
  EXPECT_EQ(sm89->min_group_inputs, 32U);
  EXPECT_EQ(ConvGemmGateFor(75), nullptr);
}
// Wide-GPU MMVQ bands are capability- and SM-budget-gated (kInt8Mma, >= 65 SMs)
// so RTX 3080 Ti (80 SMs), RTX 4080 (sm_89, 76 SMs), and future wide GPUs
// inherit the same 2..8-row crossover, while Q4_K/Q6_K stay on llmp.vecq.dense
// and devices without kInt8Mma do not match.
TEST(GgmlMeasuredRanksTest, WideGpuMmvqBandsMatchByCapabilityAndSmBudget) {
  const auto ranks = llmp::kernels::ggml::MeasuredMmvqRanks();
  for (const auto encoding : {Encoding::kQ4_0, Encoding::kIQ4_NL}) {
    for (const std::uint64_t rows : std::array<std::uint64_t, 4>{1, 2, 4, 8}) {
      const std::array operands{ex::OperandFormat{.operand = 0,
                                                  .encoding = encoding,
                                                  .layout = Layout::kGgmlBlocks,
                                                  .ne = {256, 128, 1, 1}},
                                ex::OperandFormat{.operand = 1,
                                                  .encoding = Encoding::kF32,
                                                  .layout = Layout::kDense,
                                                  .ne = {256, rows, 1, 1}}};
      ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kMatMul),
                                .operands = operands,
                                .rows = rows,
                                .k = 256,
                                .n = 128,
                                .arch = 86,
                                .features = ex::kInt8Mma,
                                .device_class = "sm_86",
                                .device_model = "NVIDIA GeForce RTX 3080 Ti",
                                .multiprocessors = 80};
      EXPECT_EQ(ex::DeviceRank(query, "ggml.mul_mat.mmvq", ranks).has_value(), rows >= 2) << rows;
      // RTX 4080 (sm_89, 76 SMs) inherits the wide-GPU tier automatically.
      query.arch = 89;
      query.device_class = "sm_89";
      query.device_model = "NVIDIA GeForce RTX 4080";
      query.multiprocessors = 76;
      EXPECT_EQ(ex::DeviceRank(query, "ggml.mul_mat.mmvq", ranks).has_value(), rows >= 2) << rows;
      // Future wide GPU (170 SMs) also inherits the wide-GPU tier.
      query.arch = 120;
      query.device_class = "sm_120";
      query.device_model = "Future Wide GPU";
      query.multiprocessors = 170;
      EXPECT_EQ(ex::DeviceRank(query, "ggml.mul_mat.mmvq", ranks).has_value(), rows >= 2) << rows;
      // Missing kInt8Mma capability does not match.
      query.features = 0;
      EXPECT_FALSE(ex::DeviceRank(query, "ggml.mul_mat.mmvq", ranks).has_value()) << rows;
    }
  }
  for (const auto encoding : {Encoding::kQ4_K, Encoding::kQ6_K}) {
    for (const std::uint64_t rows : std::array<std::uint64_t, 4>{1, 2, 4, 8}) {
      const std::array operands{ex::OperandFormat{.operand = 0,
                                                  .encoding = encoding,
                                                  .layout = Layout::kGgmlBlocks,
                                                  .ne = {256, 128, 1, 1}},
                                ex::OperandFormat{.operand = 1,
                                                  .encoding = Encoding::kF32,
                                                  .layout = Layout::kDense,
                                                  .ne = {256, rows, 1, 1}}};
      const ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kMatMul),
                                      .operands = operands,
                                      .rows = rows,
                                      .k = 256,
                                      .n = 128,
                                      .arch = 89,
                                      .features = ex::kInt8Mma,
                                      .device_class = "sm_89",
                                      .device_model = "NVIDIA GeForce RTX 4080",
                                      .multiprocessors = 76};
      EXPECT_FALSE(ex::DeviceRank(query, "ggml.mul_mat.mmvq", ranks).has_value()) << rows;
    }
  }
}

TEST(GgmlMeasuredRanksTest, Fa2BandMinRowsPopulatesBaseTierD256AndD512) {
  using llmp::kernels::ggml::fa2::BandMinRows;
  EXPECT_EQ(BandMinRows(/*has_f16_mma=*/true, /*has_tma=*/false, 256, 4), 256);
  EXPECT_EQ(BandMinRows(/*has_f16_mma=*/true, /*has_tma=*/false, 256, 8), 256);
  for (const std::int64_t ratio : {1, 2, 4, 8}) {
    EXPECT_EQ(BandMinRows(/*has_f16_mma=*/true, /*has_tma=*/false, 512, ratio), 128) << ratio;
    EXPECT_EQ(BandMinRows(/*has_f16_mma=*/false, /*has_tma=*/false, 512, ratio), 0) << ratio;
  }
}

// XM7's routed MMVQ cells: a selected-expert product of the measured
// encoding and weight shape (experts stacked in ne[2]) ranks GGML's routed
// MMVQ first at the measured rows on the GB10 only; another shape, row count
// or device has no row (llmp.vecq.experts keeps it where evidence grants).
TEST(GgmlMeasuredRanksTest, RoutedMmvqCellsMatchOnlyTheirShapeRowsAndDevice) {
  const auto ranks = llmp::kernels::ggml::MeasuredRanks().records;
  const auto rank = [&](std::uint64_t k, std::uint64_t n, std::uint64_t rows, std::uint32_t arch) {
    const std::array operands{ex::OperandFormat{.operand = 0,
                                                .encoding = Encoding::kQ4_K,
                                                .layout = Layout::kGgmlBlocks,
                                                .ne = {k, n, 128, 1}},
                              ex::OperandFormat{.operand = 1,
                                                .encoding = Encoding::kF32,
                                                .layout = Layout::kDense,
                                                .ne = {k, 1, rows, 1}},
                              ex::OperandFormat{.operand = 2,
                                                .encoding = Encoding::kI32,
                                                .layout = Layout::kDense,
                                                .ne = {8, rows, 1, 1}}};
    const ex::CapabilityQuery query{
        .op = ir::Primitive(ir::Op::kMatMulId),
        .operands = operands,
        .rows = rows,
        .k = k,
        .n = n,
        .arch = arch,
        .device_class = arch == 121 ? "sm_121" : "sm_86",
        .device_model = arch == 121 ? "NVIDIA GB10" : "NVIDIA GeForce RTX 3080 Ti",
        .multiprocessors = arch == 121 ? 48U : 80U};
    return ex::DeviceRank(query, "ggml.mul_mat_id.mmvq", ranks);
  };
  for (const std::uint64_t rows : {1U, 2U, 4U, 5U, 8U, 9U}) {
    SCOPED_TRACE(rows);
    EXPECT_EQ(rank(2816, 1408, rows, 121).has_value(), rows >= 2 && rows <= 4);
    EXPECT_FALSE(rank(4096, 4096, rows, 121).has_value());  // Mistral Small 4's gate_up
    EXPECT_FALSE(rank(2048, 512, rows, 121).has_value());   // Ornith's gate, up
    EXPECT_FALSE(rank(2816, 1408, rows, 86).has_value());
  }
}

}  // namespace
