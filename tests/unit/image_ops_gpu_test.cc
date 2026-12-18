// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The image's planned kernels (kernels/ggml/llmp_ops.h llmp.image.*)
// against the reference executor's decompositions of their fused kinds:
// the sectioned norm and rotation (both rotation modes, one to three
// sections, F32 and BF16 weights, F32 and BF16 heads), the attention mask
// pack, the rotation table and the attention over BF16 heads.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/ggml/attention_f32.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "kernels/reference/exec.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"
#include "providers/device_runtime.h"

using llmp::test_support::Checked;

namespace {

namespace ir = llmp::ir;
namespace kg = llmp::kernels::ggml;
namespace ref = llmp::kernels::reference;
using llmp::format::Encoding;

constexpr std::size_t kWorkspace = std::size_t{16} << 20U;

std::vector<float> Normal(std::uint32_t seed, std::size_t n) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d(0.0F, 1.0F);
  std::vector<float> v(n);
  for (float& x : v) x = d(rng);
  return v;
}

// Round-to-nearest-even BF16 bits of a finite float.
std::uint16_t Bf16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
}

struct Shape {
  std::int64_t dim = 0;
  std::vector<std::uint32_t> sections;
};

class ImageOpsGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    execution_ = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    int major = 0, minor = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
    EXPECT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
    const llmp::base::Bytes cublas =
        kg::CublasHandle::UpstreamWorkspace((100 * major) + (10 * minor));
    auto handle = kg::CublasHandle::Create(0, *execution_, stream_,
                                           {.base = Allocate(cublas.value()), .size = cublas});
    ASSERT_TRUE(handle.has_value()) << (handle ? "" : handle.error().detail);
    cublas_ = std::move(*handle);
    const std::uint64_t workspace = Allocate(kWorkspace);
    auto launch = kg::LaunchContext::Create(
        0, *execution_, stream_, {.base = workspace, .size = llmp::base::Bytes(kWorkspace)},
        cublas_.get());
    ASSERT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    launch_ = std::move(*launch);
    arena_ = std::make_unique<kg::TensorArena>(Checked(kg::TensorArena::Create(2048)));
  }
  void TearDown() override {
    Finish();
    launch_.reset();
    cublas_.reset();
    ASSERT_TRUE(execution_->DestroyStream(stream_).has_value());
    for (void* pointer : device_) EXPECT_EQ(cudaFree(pointer), cudaSuccess);
  }
  void Finish() {
    const auto fence = Checked(execution_->Record(stream_));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    auto state = llmp::providers::FenceState::kPending;
    while ((state = Checked(execution_->Query(fence))) == llmp::providers::FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    ASSERT_EQ(state, llmp::providers::FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
  }
  std::uint64_t Allocate(std::size_t bytes) {
    void* pointer = nullptr;
    EXPECT_EQ(cudaMalloc(&pointer, std::max<std::size_t>(bytes, 256)), cudaSuccess);
    device_.push_back(pointer);
    return reinterpret_cast<std::uintptr_t>(pointer);
  }
  template <typename T>
  ggml_tensor* Place(ggml_tensor* tensor, const std::vector<T>& data) {
    const std::uint64_t address = Allocate(ggml_nbytes(tensor));
    kg::TensorArena::Bind(tensor, address);
    if (!data.empty()) {
      EXPECT_EQ(data.size() * sizeof(T), ggml_nbytes(tensor));
      EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(address), data.data(), ggml_nbytes(tensor),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    return tensor;
  }

  // The kernel's output and the reference's for one configuration.
  void Compare(const Shape& shape, ir::RopeMode mode, bool bf16_weight, std::uint32_t seed,
               bool bf16_heads = false) {
    SCOPED_TRACE(std::format("D {} sections {} {} weight {} heads {}", shape.dim,
                             shape.sections.size(), mode == ir::RopeMode::kNeox ? "neox" : "normal",
                             bf16_weight ? "BF16" : "F32", bf16_heads ? "BF16" : "F32"));
    constexpr std::int64_t kHeads = 3, kRows = 5;
    constexpr float kEps = 1e-6F, kBase = 10000.0F;
    const auto dim = static_cast<std::uint64_t>(shape.dim);
    std::vector<float> x = Normal(seed, dim * kHeads * kRows);
    std::vector<std::uint16_t> x_bits;
    if (bf16_heads) {
      for (float& v : x) {
        x_bits.push_back(Bf16(v));
        v = std::bit_cast<float>(std::uint32_t{x_bits.back()} << 16U);
      }
    }
    std::vector<float> w = Normal(seed + 1, dim);
    std::vector<std::uint16_t> w_bits;
    if (bf16_weight) {
      for (float& v : w) {
        w_bits.push_back(Bf16(v));
        v = std::bit_cast<float>(std::uint32_t{w_bits.back()} << 16U);
      }
    }
    std::mt19937 rng(seed + 2);
    std::uniform_int_distribution<int> position(0, 63);
    std::vector<std::vector<std::int32_t>> positions(shape.sections.size());
    for (auto& p : positions)
      for (std::int64_t r = 0; r < kRows; ++r) p.push_back(position(rng));
    ir::RopeSectionsParams params{.eps = kEps,
                                  .base = kBase,
                                  .mode = mode,
                                  .sections = static_cast<std::uint8_t>(shape.sections.size())};
    std::ranges::copy(shape.sections, params.dims.begin());

    // The reference: the fused node through its decomposition.
    ir::Builder b;
    const ir::TensorId tx = b.Input(ir::Dense(bf16_heads ? Encoding::kBF16 : Encoding::kF32,
                                              ir::ShapeOf({dim, kHeads, kRows})));
    const ir::TensorId tw =
        b.Input(ir::Dense(bf16_weight ? Encoding::kBF16 : Encoding::kF32, ir::ShapeOf({dim})));
    std::vector<ir::TensorId> sources{tx, tw};
    for (std::size_t i = 0; i < positions.size(); ++i)
      sources.push_back(b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kRows}))));
    const std::array encodings{bf16_heads ? Encoding::kBF16 : Encoding::kF32};
    const ir::TensorId out =
        b.Fused(ir::FusedKind::kRmsNormMulRopeSections, sources, params, encodings)[0];
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    auto exec = ref::Executor::Create(*graph);
    ASSERT_TRUE(exec) << exec.error().detail;
    ASSERT_TRUE(exec->BindValues(tx, x));
    ASSERT_TRUE(exec->BindValues(tw, w));
    for (std::size_t i = 0; i < positions.size(); ++i) {
      const std::vector<std::int64_t> wide(positions[i].begin(), positions[i].end());
      ASSERT_TRUE(exec->BindInts(sources[2 + i], wide));
    }
    ASSERT_TRUE(exec->Run());
    const auto want = exec->Values(out);
    ASSERT_TRUE(want);

    // The kernel.
    ggml_context* c = arena_->context();
    ggml_tensor* gx =
        bf16_heads ? Place(ggml_new_tensor_3d(c, GGML_TYPE_BF16, shape.dim, kHeads, kRows), x_bits)
                   : Place(ggml_new_tensor_3d(c, GGML_TYPE_F32, shape.dim, kHeads, kRows), x);
    ggml_tensor* gw = bf16_weight ? Place(ggml_new_tensor_1d(c, GGML_TYPE_BF16, shape.dim), w_bits)
                                  : Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, shape.dim), w);
    std::vector<ggml_tensor*> gpos;
    for (const auto& p : positions)
      gpos.push_back(Place(ggml_new_tensor_1d(c, GGML_TYPE_I32, kRows), p));
    ggml_tensor* node =
        kg::NormRopeSections(c, gx, gw, gpos, kEps, kBase, mode == ir::RopeMode::kNeox,
                             shape.sections, bf16_heads ? GGML_TYPE_BF16 : GGML_TYPE_F32);
    Place(node, std::vector<float>{});
    auto ran = kg::RunNormRopeSections(*launch_, node);
    ASSERT_TRUE(ran) << ran.error().detail;
    const std::vector<float> got = Read(node);

    ASSERT_EQ(got.size(), want->size());
    double err = 0, norm = 0, worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got[i]) && std::isfinite((*want)[i])) << "non-finite at i=" << i;
      const double d = static_cast<double>(got[i]) - (*want)[i];
      err += d * d;
      norm += static_cast<double>((*want)[i]) * (*want)[i];
      worst = std::max(worst, std::abs(d) / std::max(std::abs((*want)[i]), 1.0F));
    }
    // F32 arithmetic both sides; the angles' powers are formed differently
    // (powf here, GGML's running product there). A BF16 result rounds once
    // on each side, after F32 values a few units apart: at most two units in
    // its last place apart (2^-6 relative).
    EXPECT_LE(std::sqrt(err / norm), bf16_heads ? 4e-3 : 1e-5);
    EXPECT_LE(worst, bf16_heads ? 0x1p-6 : 1e-4);
  }

  // A result as F32 values (F16 and BF16 widened).
  std::vector<float> Read(const ggml_tensor* t) {
    Finish();
    const auto n = static_cast<std::size_t>(ggml_nelements(t));
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
      EXPECT_EQ(cudaMemcpy(out.data(), t->data, n * 4, cudaMemcpyDeviceToHost), cudaSuccess);
      return out;
    }
    std::vector<std::uint16_t> bits(n);
    EXPECT_EQ(cudaMemcpy(bits.data(), t->data, n * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    for (std::size_t i = 0; i < n; ++i)
      out[i] = t->type == GGML_TYPE_BF16 ? std::bit_cast<float>(std::uint32_t{bits[i]} << 16U)
                                         : HalfToFloat(bits[i]);
    return out;
  }
  static float HalfToFloat(std::uint16_t h) {
    const std::uint32_t sign = (h & 0x8000U) << 16U;
    const std::uint32_t exp = (h >> 10U) & 0x1FU;
    const std::uint32_t man = h & 0x3FFU;
    if (exp == 0x1F) return std::bit_cast<float>(sign | 0x7F800000U | (man << 13U));
    if (exp == 0) {
      const float v = static_cast<float>(man) * 0x1p-24F;
      return sign != 0 ? -v : v;
    }
    return std::bit_cast<float>(sign | ((exp + 112U) << 23U) | (man << 13U));
  }

  std::unique_ptr<llmp::providers::DeviceExecution> execution_;
  llmp::providers::StreamId stream_;
  std::vector<void*> device_;
  std::unique_ptr<kg::CublasHandle> cublas_;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::unique_ptr<kg::TensorArena> arena_;
};

TEST_F(ImageOpsGpu, MatchesTheReferenceDecomposition) {
  const std::array shapes{Shape{.dim = 64, .sections = {64}},
                          Shape{.dim = 64, .sections = {32, 32}},
                          Shape{.dim = 128, .sections = {16, 56, 56}}};
  std::uint32_t seed = 10;
  for (const Shape& shape : shapes)
    for (const ir::RopeMode mode : {ir::RopeMode::kNormal, ir::RopeMode::kNeox})
      for (const bool bf16 : {false, true}) {
        Compare(shape, mode, bf16, seed);
        Compare(shape, mode, bf16, seed + 5, /*bf16_heads=*/true);
        seed += 10;
      }
}

TEST_F(ImageOpsGpu, ChecksRefuseSectionsThatLeaveTheHeadOrOverlapTheOutput) {
  ggml_context* c = arena_->context();
  ggml_tensor* x = Place(ggml_new_tensor_3d(c, GGML_TYPE_F32, 64, 2, 3), std::vector<float>{});
  ggml_tensor* w = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, 64), std::vector<float>{});
  ggml_tensor* p = Place(ggml_new_tensor_1d(c, GGML_TYPE_I32, 3), std::vector<std::int32_t>{});
  const std::array<ggml_tensor*, 1> pos{p};
  const std::array<std::uint32_t, 1> whole{64}, part{32};
  ggml_tensor* ok =
      Place(kg::NormRopeSections(c, x, w, pos, 1e-6F, 1e4F, true, whole), std::vector<float>{});
  EXPECT_TRUE(kg::CheckNormRopeSections(ok));
  ggml_tensor* short_sections =
      Place(kg::NormRopeSections(c, x, w, pos, 1e-6F, 1e4F, true, part), std::vector<float>{});
  EXPECT_FALSE(kg::CheckNormRopeSections(short_sections));
  ggml_tensor* in_place = kg::NormRopeSections(c, x, w, pos, 1e-6F, 1e4F, true, whole);
  kg::TensorArena::Bind(in_place, reinterpret_cast<std::uintptr_t>(x->data));
  EXPECT_FALSE(kg::CheckNormRopeSections(in_place));
}

// The packed mask is the mask in F16, -inf past it; a whole row (all zero)
// keeps its zeros (its first -0, the attention's mark).
TEST_F(ImageOpsGpu, MaskPackIsTheMaskInF16PaddedWithInfinity) {
  // A square mask (its columns the attention's keys) marks a whole row with
  // -0 at its first column; a wider one leaves its zeros as they are.
  for (const std::int64_t cols : {std::int64_t{21}, std::int64_t{37}}) {
    constexpr std::int64_t kRows = 21, kCells = 256, kPadded = 24;
    SCOPED_TRACE(std::format("mask [{}, {}]", cols, kRows));
    std::vector<float> mask(static_cast<std::size_t>(cols * kRows), 0.0F);
    for (std::int64_t r = 5; r < kRows; ++r)
      for (std::int64_t c = 0; c < cols; ++c)
        mask[static_cast<std::size_t>(c + cols * r)] =
            c > r ? -INFINITY : 0.25F * static_cast<float>(c % 3);
    ir::Builder b;
    const ir::TensorId tm =
        b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({static_cast<std::uint64_t>(cols), kRows})));
    const ir::MaskPackParams params{.cells = kCells, .rows = kPadded};
    const ir::TensorId out = b.Fused(ir::FusedKind::kAttentionMaskPack, std::array{tm}, params)[0];
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    auto exec = ref::Executor::Create(*graph);
    ASSERT_TRUE(exec) << exec.error().detail;
    ASSERT_TRUE(exec->BindValues(tm, mask));
    ASSERT_TRUE(exec->Run());
    const auto want = exec->Values(out);
    ASSERT_TRUE(want);
    ggml_context* c = arena_->context();
    ggml_tensor* gm = Place(ggml_new_tensor_2d(c, GGML_TYPE_F32, cols, kRows), mask);
    ggml_tensor* node = Place(kg::AttentionMaskPack(c, gm, kCells, kPadded), std::vector<float>{});
    ASSERT_TRUE(kg::CheckAttentionMaskPack(node));
    auto ran = kg::RunAttentionMaskPack(*launch_, node);
    ASSERT_TRUE(ran) << ran.error().detail;
    const std::vector<float> got = Read(node);
    ASSERT_EQ(got.size(), want->size());
    for (std::size_t i = 0; i < got.size(); ++i) ASSERT_EQ(got[i], (*want)[i]) << i;  // -0 is 0
    std::uint16_t first = 0;
    ASSERT_EQ(cudaMemcpy(&first, node->data, 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(first, cols == kRows ? 0x8000U : 0x0000U);
    // Refused: columns not a multiple of 256.
    ggml_tensor* narrow = Place(kg::AttentionMaskPack(c, gm, 128, kPadded), std::vector<float>{});
    EXPECT_EQ(static_cast<bool>(kg::CheckAttentionMaskPack(narrow)), false);
  }
}

TEST_F(ImageOpsGpu, RopeTableIsTheRotationOfOneZero) {
  constexpr std::int64_t kRows = 9;
  const std::array<std::uint32_t, 3> dims{16, 56, 56};
  std::vector<std::vector<std::int32_t>> positions(3);
  for (std::size_t a = 0; a < 3; ++a)
    for (std::int64_t r = 0; r < kRows; ++r)
      positions[a].push_back(
          static_cast<std::int32_t>((r * static_cast<std::int64_t>(a + 3)) % 40));
  ir::RopeSectionsParams params{
      .eps = 0.0F, .base = 10000.0F, .mode = ir::RopeMode::kNormal, .sections = 3, .dims = dims};
  ir::Builder b;
  std::vector<ir::TensorId> sources;
  for (std::size_t a = 0; a < 3; ++a)
    sources.push_back(b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kRows}))));
  const ir::TensorId out = b.Fused(ir::FusedKind::kRopeTable, sources, params)[0];
  b.Output(out);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  auto exec = ref::Executor::Create(*graph);
  ASSERT_TRUE(exec) << exec.error().detail;
  for (std::size_t a = 0; a < 3; ++a) {
    const std::vector<std::int64_t> wide(positions[a].begin(), positions[a].end());
    ASSERT_TRUE(exec->BindInts(sources[a], wide));
  }
  ASSERT_TRUE(exec->Run());
  const auto want = exec->Values(out);
  ASSERT_TRUE(want);
  ggml_context* c = arena_->context();
  std::vector<ggml_tensor*> gpos;
  for (const auto& p : positions)
    gpos.push_back(Place(ggml_new_tensor_1d(c, GGML_TYPE_I32, kRows), p));
  ggml_tensor* node = Place(kg::RopeTable(c, gpos, dims, 10000.0F), std::vector<float>{});
  auto ran = kg::RunRopeTable(*launch_, node);
  ASSERT_TRUE(ran) << ran.error().detail;
  const std::vector<float> got = Read(node);
  ASSERT_EQ(got.size(), want->size());
  double worst = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_TRUE(std::isfinite(got[i]) && std::isfinite((*want)[i])) << "non-finite at i=" << i;
    worst = std::max(worst, std::abs(static_cast<double>(got[i]) - (*want)[i]));
  }
  // Angles of positions under 40: powf and sincosf against the reference's
  // F32 formation.
  EXPECT_LE(worst, 2e-4);
}

// The attention over BF16 heads with the query's norm and rotation in the
// kernel, against its decomposition (one packed mask and table for both).
TEST_F(ImageOpsGpu, QkAttentionMatchesItsDecomposition) {
  const auto check_rows = [this]<std::int64_t kRows>() {
    SCOPED_TRACE(std::format("rows {}", kRows));
    constexpr std::int64_t kD = 128, kH = 4, kHk = 2, kText = 9;
    const auto cells = static_cast<std::uint32_t>((kRows + 255) / 256 * 256);
    const auto bf16 = [](std::vector<float>& v, std::vector<std::uint16_t>& bits) {
      for (float& x : v) {
        bits.push_back(Bf16(x));
        x = std::bit_cast<float>(std::uint32_t{bits.back()} << 16U);
      }
    };
    std::vector<float> q = Normal(41, kD * kH * kRows), k = Normal(42, kD * kHk * kRows),
                       v = Normal(43, kD * kHk * kRows), w = Normal(44, kD);
    // The query norm's weight also as F32 (an importer-widened scale,
    // WeightRole::f32_read): its unrounded values, read as stored.
    const std::vector<float> w_wide = w;
    std::vector<std::uint16_t> qb, kb, vb, wb;
    bf16(q, qb);
    bf16(k, kb);
    bf16(v, vb);
    bf16(w, wb);
    std::vector<float> mask(kRows * kRows, 0.0F);
    for (std::int64_t r = 0; r < kText; ++r)
      for (std::int64_t c = kText; c < kRows; ++c)
        mask[static_cast<std::size_t>(c + kRows * r)] = -INFINITY;
    std::vector<std::vector<std::int32_t>> positions(3);
    for (std::size_t a = 0; a < 3; ++a)
      for (std::int64_t r = 0; r < kRows; ++r)
        positions[a].push_back(
            static_cast<std::int32_t>((r * static_cast<std::int64_t>(a + 1)) % 31));
    const std::array<std::uint32_t, 3> dims{16, 56, 56};
    const ir::RopeSectionsParams rope{
        .eps = 0.0F, .base = 10000.0F, .mode = ir::RopeMode::kNormal, .sections = 3, .dims = dims};
    const ir::QkAttentionParams params{.eps = 1e-6F, .scale = 1.0F / std::sqrt(128.0F)};
    for (const int form : {0, 1, 2, 3}) {
      const bool bf16_out = (form & 1) != 0, wide_weight = (form & 2) != 0;
      SCOPED_TRACE(std::format("{} out, {} weight", bf16_out ? "BF16" : "F32",
                               wide_weight ? "F32" : "BF16"));
      ir::Builder b;
      const auto in = [&](Encoding e, std::initializer_list<std::uint64_t> ne) {
        return b.Input(ir::Dense(e, ir::ShapeOf(ne)));
      };
      const ir::TensorId tq = in(Encoding::kBF16, {kD * kH, kRows});
      const ir::TensorId tw = in(wide_weight ? Encoding::kF32 : Encoding::kBF16, {kD});
      const ir::TensorId tk = in(Encoding::kBF16, {kD * kHk, kRows});
      const ir::TensorId tv = in(Encoding::kBF16, {kD * kHk, kRows});
      const ir::TensorId tm = in(Encoding::kF32, {kRows, kRows});
      std::vector<ir::TensorId> tp;
      for (std::size_t a = 0; a < 3; ++a) tp.push_back(in(Encoding::kI32, {kRows}));
      const ir::MaskPackParams mp{.cells = cells, .rows = static_cast<std::uint32_t>(kRows)};
      const ir::TensorId packed = b.Fused(ir::FusedKind::kAttentionMaskPack, std::array{tm}, mp)[0];
      const ir::TensorId table = b.Fused(ir::FusedKind::kRopeTable, tp, rope)[0];
      const std::array encodings{bf16_out ? Encoding::kBF16 : Encoding::kF32};
      const ir::TensorId out =
          b.Fused(ir::FusedKind::kQkAttention, std::array{tq, tw, tk, tv, packed, table}, params,
                  encodings)[0];
      b.Output(out);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      auto exec = ref::Executor::Create(*graph);
      ASSERT_TRUE(exec) << exec.error().detail;
      ASSERT_TRUE(exec->BindValues(tq, q));
      ASSERT_TRUE(exec->BindValues(tw, wide_weight ? w_wide : w));
      ASSERT_TRUE(exec->BindValues(tk, k));
      ASSERT_TRUE(exec->BindValues(tv, v));
      ASSERT_TRUE(exec->BindValues(tm, mask));
      for (std::size_t a = 0; a < 3; ++a) {
        const std::vector<std::int64_t> wide(positions[a].begin(), positions[a].end());
        ASSERT_TRUE(exec->BindInts(tp[a], wide));
      }
      ASSERT_TRUE(exec->Run());
      const auto want = exec->Values(out);
      ASSERT_TRUE(want);

      ggml_context* c = arena_->context();
      ggml_tensor* gq = Place(ggml_new_tensor_2d(c, GGML_TYPE_BF16, kD * kH, kRows), qb);
      ggml_tensor* gw = wide_weight ? Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, kD), w_wide)
                                    : Place(ggml_new_tensor_1d(c, GGML_TYPE_BF16, kD), wb);
      ggml_tensor* gk = Place(ggml_new_tensor_2d(c, GGML_TYPE_BF16, kD * kHk, kRows), kb);
      ggml_tensor* gv = Place(ggml_new_tensor_2d(c, GGML_TYPE_BF16, kD * kHk, kRows), vb);
      ggml_tensor* gm = Place(ggml_new_tensor_2d(c, GGML_TYPE_F32, kRows, kRows), mask);
      std::vector<ggml_tensor*> gpos;
      for (const auto& p : positions)
        gpos.push_back(Place(ggml_new_tensor_1d(c, GGML_TYPE_I32, kRows), p));
      ggml_tensor* gpacked =
          Place(kg::AttentionMaskPack(c, gm, cells, kRows), std::vector<float>{});
      ggml_tensor* gtable = Place(kg::RopeTable(c, gpos, dims, 10000.0F), std::vector<float>{});
      ggml_tensor* node =
          Place(kg::QkAttention(c, gq, gw, gk, gv, gpacked, gtable, params.eps, params.scale,
                                bf16_out ? GGML_TYPE_BF16 : GGML_TYPE_F32),
                std::vector<float>{});
      ASSERT_TRUE(kg::RunAttentionMaskPack(*launch_, gpacked));
      ASSERT_TRUE(kg::RunRopeTable(*launch_, gtable));
      auto ran = kg::RunQkAttention(*launch_, node);
      ASSERT_TRUE(ran) << ran.error().detail;
      const std::vector<float> got = Read(node);
      ASSERT_EQ(got.size(), want->size());
      double err = 0, norm = 0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i]));
        ASSERT_TRUE(std::isfinite((*want)[i]));
        const double d = static_cast<double>(got[i]) - (*want)[i];
        err += d * d;
        norm += static_cast<double>((*want)[i]) * (*want)[i];
      }
      // The kernel's BF16 query after its norm and rotation, F16 scores and
      // probabilities against the reference's F32.
      EXPECT_LE(std::sqrt(err / norm), 1.5e-2);
    }
  };
  check_rows.operator()<17>();
  ASSERT_FALSE(HasFatalFailure());
  check_rows.operator()<77>();
  ASSERT_FALSE(HasFatalFailure());
  check_rows.operator()<264>();
}

double WorstRelative(std::span<const float> got, std::span<const float> want, double floor);

// Several images (an image batch, slice IMGB): q, k, v and the table over
// N images' rows image after image, the mask a plane each image's, each
// plane its own (a text prefix of its own length, its padding rows seeing
// only themselves). The packed planes are each the single plane's packing,
// each image's attention bit for bit the single image's run on that
// image's rows alone (no row sees another image's), and the run matches
// the batch's decomposition, with a BF16 or an F32 (importer-widened) query
// norm weight.
TEST_F(ImageOpsGpu, QkAttentionOverImagesIsEachImagesAttention) {
  constexpr std::int64_t kD = 128, kH = 4, kHk = 2, kText = 9;
  const auto bf16 = [](std::vector<float>& v, std::vector<std::uint16_t>& bits) {
    for (float& x : v) {
      bits.push_back(Bf16(x));
      x = std::bit_cast<float>(std::uint32_t{bits.back()} << 16U);
    }
  };
  const std::array<std::uint32_t, 3> dims{16, 56, 56};
  const ir::RopeSectionsParams rope{
      .eps = 0.0F, .base = 10000.0F, .mode = ir::RopeMode::kNormal, .sections = 3, .dims = dims};
  const ir::QkAttentionParams params{.eps = 1e-6F, .scale = 1.0F / std::sqrt(128.0F)};
  for (const auto [rows, images] :
       std::array<std::array<std::int64_t, 2>, 3>{{{17, 2}, {77, 3}, {264, 2}}}) {
    SCOPED_TRACE(std::format("rows {} images {}", rows, images));
    const std::int64_t total = rows * images;
    const auto cells = static_cast<std::uint32_t>((rows + 255) / 256 * 256);
    const auto z = [](std::int64_t x) { return static_cast<std::size_t>(x); };
    std::vector<float> q = Normal(61, z(kD * kH * total)), k = Normal(62, z(kD * kHk * total)),
                       v = Normal(63, z(kD * kHk * total)), w = Normal(64, kD);
    // The query norm's weight also as F32 (an importer-widened scale): its
    // unrounded values, read as stored.
    const std::vector<float> w_wide = w;
    std::vector<std::uint16_t> qb, kb, vb, wb;
    bf16(q, qb);
    bf16(k, kb);
    bf16(v, vb);
    bf16(w, wb);
    std::vector<float> mask(static_cast<std::size_t>(rows * rows * images), 0.0F);
    for (std::int64_t n = 0; n < images; ++n) {
      const std::int64_t own = kText - 2 * n;
      float* plane = mask.data() + rows * rows * n;
      for (std::int64_t r = 0; r < rows; ++r)
        for (std::int64_t c = 0; c < rows; ++c) {
          const bool hidden = r < own ? c > r : r < kText ? c != r : (c >= own && c < kText);
          if (hidden) plane[c + rows * r] = -INFINITY;
        }
    }
    std::vector<std::vector<std::int32_t>> positions(3);
    for (std::size_t a = 0; a < 3; ++a)
      for (std::int64_t r = 0; r < total; ++r)
        positions[a].push_back(
            static_cast<std::int32_t>((r * static_cast<std::int64_t>(a + 1) + r / rows) % 31));
    const auto u = [](std::int64_t x) { return static_cast<std::uint64_t>(x); };
    for (const int form : {0, 1, 2, 3}) {
      const bool bf16_out = (form & 1) != 0, wide_weight = (form & 2) != 0;
      SCOPED_TRACE(std::format("{} out, {} weight", bf16_out ? "BF16" : "F32",
                               wide_weight ? "F32" : "BF16"));
      ir::Builder b;
      const auto in = [&](Encoding e, std::initializer_list<std::uint64_t> ne) {
        return b.Input(ir::Dense(e, ir::ShapeOf(ne)));
      };
      const ir::TensorId tq = in(Encoding::kBF16, {u(kD * kH), u(total)});
      const ir::TensorId tw = in(wide_weight ? Encoding::kF32 : Encoding::kBF16, {u(kD)});
      const ir::TensorId tk = in(Encoding::kBF16, {u(kD * kHk), u(total)});
      const ir::TensorId tv = in(Encoding::kBF16, {u(kD * kHk), u(total)});
      const ir::TensorId tm = in(Encoding::kF32, {u(rows), u(rows), 1, u(images)});
      std::vector<ir::TensorId> tp;
      for (std::size_t a = 0; a < 3; ++a) tp.push_back(in(Encoding::kI32, {u(total)}));
      const ir::MaskPackParams mp{.cells = cells, .rows = static_cast<std::uint32_t>(rows)};
      const ir::TensorId packed = b.Fused(ir::FusedKind::kAttentionMaskPack, std::array{tm}, mp)[0];
      const ir::TensorId table = b.Fused(ir::FusedKind::kRopeTable, tp, rope)[0];
      const std::array encodings{bf16_out ? Encoding::kBF16 : Encoding::kF32};
      const ir::TensorId out =
          b.Fused(ir::FusedKind::kQkAttention, std::array{tq, tw, tk, tv, packed, table}, params,
                  encodings)[0];
      b.Output(out);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      ASSERT_EQ(graph->tensor(packed).format.shape.ne,
                ir::ShapeOf({cells, u(rows), 1, u(images)}).ne);
      auto exec = ref::Executor::Create(*graph);
      ASSERT_TRUE(exec) << exec.error().detail;
      ASSERT_TRUE(exec->BindValues(tq, q));
      ASSERT_TRUE(exec->BindValues(tw, wide_weight ? w_wide : w));
      ASSERT_TRUE(exec->BindValues(tk, k));
      ASSERT_TRUE(exec->BindValues(tv, v));
      ASSERT_TRUE(exec->BindValues(tm, mask));
      for (std::size_t a = 0; a < 3; ++a) {
        const std::vector<std::int64_t> wide(positions[a].begin(), positions[a].end());
        ASSERT_TRUE(exec->BindInts(tp[a], wide));
      }
      ASSERT_TRUE(exec->Run());
      const auto want = exec->Values(out);
      ASSERT_TRUE(want);

      const ggml_type out_type = bf16_out ? GGML_TYPE_BF16 : GGML_TYPE_F32;
      // The batch, then each image alone on its own rows.
      const auto run =
          [&](std::int64_t first, std::int64_t count,
              std::int64_t planes) -> std::pair<std::vector<float>, std::vector<float>> {
        ggml_context* c = arena_->context();
        const auto slice = [&](const auto& all, std::int64_t width) {
          using T = typename std::decay_t<decltype(all)>::value_type;
          return std::vector<T>(all.begin() + first * width, all.begin() + (first + count) * width);
        };
        const std::int64_t r = count / planes;
        ggml_tensor* gq =
            Place(ggml_new_tensor_2d(c, GGML_TYPE_BF16, kD * kH, count), slice(qb, kD * kH));
        ggml_tensor* gw = wide_weight ? Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, kD), w_wide)
                                      : Place(ggml_new_tensor_1d(c, GGML_TYPE_BF16, kD), wb);
        ggml_tensor* gk =
            Place(ggml_new_tensor_2d(c, GGML_TYPE_BF16, kD * kHk, count), slice(kb, kD * kHk));
        ggml_tensor* gv =
            Place(ggml_new_tensor_2d(c, GGML_TYPE_BF16, kD * kHk, count), slice(vb, kD * kHk));
        ggml_tensor* gm = Place(
            ggml_new_tensor_4d(c, GGML_TYPE_F32, r, r, 1, planes),
            std::vector<float>(mask.begin() + (first / rows) * rows * rows,
                               mask.begin() + (first / rows) * rows * rows + planes * rows * rows));
        std::vector<ggml_tensor*> gpos;
        for (const auto& p : positions)
          gpos.push_back(Place(ggml_new_tensor_1d(c, GGML_TYPE_I32, count), slice(p, 1)));
        ggml_tensor* gpacked = Place(kg::AttentionMaskPack(c, gm, cells, r), std::vector<float>{});
        EXPECT_EQ(gpacked->ne[3], planes);
        ggml_tensor* gtable = Place(kg::RopeTable(c, gpos, dims, 10000.0F), std::vector<float>{});
        ggml_tensor* node = Place(
            kg::QkAttention(c, gq, gw, gk, gv, gpacked, gtable, params.eps, params.scale, out_type),
            std::vector<float>{});
        EXPECT_TRUE(kg::RunAttentionMaskPack(*launch_, gpacked));
        EXPECT_TRUE(kg::RunRopeTable(*launch_, gtable));
        auto ran = kg::RunQkAttention(*launch_, node);
        EXPECT_TRUE(ran) << (ran ? "" : ran.error().detail);
        return {Read(node), Read(gpacked)};
      };
      const auto [got, got_packed] = run(0, total, images);
      ASSERT_FALSE(HasFailure());
      ASSERT_EQ(got.size(), want->size());
      double err = 0, norm = 0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i]));
        ASSERT_TRUE(std::isfinite((*want)[i]));
        const double d = static_cast<double>(got[i]) - (*want)[i];
        err += d * d;
        norm += static_cast<double>((*want)[i]) * (*want)[i];
      }
      // As the single image's bound (QkAttentionMatchesItsDecomposition).
      EXPECT_LE(std::sqrt(err / norm), 1.5e-2);
      const std::size_t per_image = got.size() / static_cast<std::size_t>(images);
      const std::size_t per_plane = got_packed.size() / static_cast<std::size_t>(images);
      for (std::int64_t n = 0; n < images; ++n) {
        SCOPED_TRACE(std::format("image {}", n));
        const auto [alone, alone_packed] = run(n * rows, rows, 1);
        ASSERT_FALSE(HasFailure());
        ASSERT_EQ(alone.size(), per_image);
        ASSERT_EQ(alone_packed.size(), per_plane);
        for (std::size_t i = 0; i < per_plane; ++i)
          ASSERT_EQ(std::bit_cast<std::uint32_t>(alone_packed[i]),
                    std::bit_cast<std::uint32_t>(got_packed[z(n) * per_plane + i]))
              << "packed " << i;
        for (std::size_t i = 0; i < per_image; ++i)
          ASSERT_EQ(std::bit_cast<std::uint32_t>(alone[i]),
                    std::bit_cast<std::uint32_t>(got[z(n) * per_image + i]))
              << "at " << i;
      }
    }
  }
}

// The split modulations over several images' rows [C, R, N] (an image
// batch's): each image's rows split alike, against an FP64 evaluation of
// the definition per row (row r of each image takes a where r < split).
TEST_F(ImageOpsGpu, SplitModulationsOverImagesSplitEachImage) {
  constexpr float kEps = 1e-6F;
  for (const auto [cols, rows, images, split] : std::array<std::array<std::int64_t, 4>, 4>{
           {{256, 44, 2, 8}, {4096, 17, 3, 5}, {320, 9, 3, 0}, {4096, 77, 2, 77}}}) {
    SCOPED_TRACE(std::format("C {} R {} N {} split {}", cols, rows, images, split));
    const std::int64_t total = rows * images;
    const std::vector<float> x = Normal(71, static_cast<std::size_t>(cols * total));
    const std::vector<float> branch = Normal(72, static_cast<std::size_t>(cols * total));
    const std::vector<float> a = Normal(73, static_cast<std::size_t>(cols));
    const std::vector<float> bv = Normal(74, static_cast<std::size_t>(cols));
    const auto side = [&](std::int64_t row, std::size_t col) {
      return static_cast<double>(row % rows < split ? a[col] : bv[col]);
    };
    // FP64: the gated sum, the modulation of x and of the sum (joined).
    std::vector<float> want_gated(x.size()), want_mod(x.size()), want_joined(x.size());
    const auto modulate = [&](const std::vector<double>& in, std::int64_t row, auto&& put) {
      double mean = 0, var = 0;
      for (std::int64_t c = 0; c < cols; ++c) mean += in[static_cast<std::size_t>(c)];
      mean /= static_cast<double>(cols);
      for (std::int64_t c = 0; c < cols; ++c) {
        const double d = in[static_cast<std::size_t>(c)] - mean;
        var += d * d;
      }
      const double inv = 1.0 / std::sqrt(var / static_cast<double>(cols) + kEps);
      for (std::int64_t c = 0; c < cols; ++c)
        put(c, (in[static_cast<std::size_t>(c)] - mean) * inv *
                   (1.0 + side(row, static_cast<std::size_t>(c))));
    };
    for (std::int64_t row = 0; row < total; ++row) {
      std::vector<double> xr(static_cast<std::size_t>(cols)), sr(xr.size());
      for (std::int64_t c = 0; c < cols; ++c) {
        const auto i = static_cast<std::size_t>(row * cols + c);
        xr[static_cast<std::size_t>(c)] = x[i];
        sr[static_cast<std::size_t>(c)] =
            x[i] + branch[i] * std::tanh(side(row, static_cast<std::size_t>(c)));
        want_gated[i] = static_cast<float>(sr[static_cast<std::size_t>(c)]);
      }
      modulate(xr, row, [&](std::int64_t c, double v) {
        want_mod[static_cast<std::size_t>(row * cols + c)] = static_cast<float>(v);
      });
      modulate(sr, row, [&](std::int64_t c, double v) {
        want_joined[static_cast<std::size_t>(row * cols + c)] = static_cast<float>(v);
      });
    }
    // The decomposition (the reference executor's) is the same definition.
    const auto u = [](std::int64_t v) { return static_cast<std::uint64_t>(v); };
    {
      ir::Builder b;
      const auto rows3 = ir::ShapeOf({u(cols), u(rows), u(images)});
      const ir::TensorId tx = b.Input(ir::Dense(Encoding::kF32, rows3));
      const ir::TensorId tr = b.Input(ir::Dense(Encoding::kF32, rows3));
      const ir::TensorId ta = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({u(cols)})));
      const ir::TensorId tb = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({u(cols)})));
      const ir::SplitModulateParams mp{.eps = kEps, .split = static_cast<std::uint32_t>(split)};
      const ir::Outputs joined = b.Fused(ir::FusedKind::kGatedResidualModulateSplit,
                                         std::array{tx, tr, ta, tb, ta, tb}, mp);
      const ir::TensorId mod =
          b.Fused(ir::FusedKind::kLayerNormModulateSplit, std::array{tx, ta, tb}, mp)[0];
      b.Output(joined[0]);
      b.Output(joined[1]);
      b.Output(mod);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      auto exec = ref::Executor::Create(*graph);
      ASSERT_TRUE(exec) << exec.error().detail;
      ASSERT_TRUE(exec->BindValues(tx, x));
      ASSERT_TRUE(exec->BindValues(tr, branch));
      ASSERT_TRUE(exec->BindValues(ta, a));
      ASSERT_TRUE(exec->BindValues(tb, bv));
      ASSERT_TRUE(exec->Run());
      EXPECT_LE(WorstRelative(Checked(exec->Values(joined[0])), want_gated, 1.0), 1e-5);
      EXPECT_LE(WorstRelative(Checked(exec->Values(joined[1])), want_joined, 1.0), 1e-4);
      EXPECT_LE(WorstRelative(Checked(exec->Values(mod)), want_mod, 1.0), 1e-4);
    }
    ggml_context* c = arena_->context();
    const auto rows3 = [&](ggml_type t, const std::vector<float>& values) {
      return Place(ggml_new_tensor_3d(c, t, cols, rows, images), values);
    };
    ggml_tensor* ga = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, cols), a);
    ggml_tensor* gb = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, cols), bv);
    for (const ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
      SCOPED_TRACE(type == GGML_TYPE_F32 ? "F32" : "BF16");
      ggml_tensor* gx = rows3(GGML_TYPE_F32, x);
      ggml_tensor* node =
          Place(kg::LayerNormModulateSplit(c, gx, ga, gb, kEps, split, type), std::vector<float>{});
      ASSERT_TRUE(kg::CheckLayerNormModulateSplit(node));
      auto ran = kg::RunLayerNormModulateSplit(*launch_, node);
      ASSERT_TRUE(ran) << ran.error().detail;
      EXPECT_LE(WorstRelative(Read(node), want_mod, 1.0), type == GGML_TYPE_F32 ? 1e-4 : 8e-3);
      ggml_tensor* gr = rows3(GGML_TYPE_F32, branch);
      ggml_tensor* gated =
          Place(kg::GatedResidualSplit(c, rows3(GGML_TYPE_F32, x), gr, ga, gb, split),
                std::vector<float>{});
      ASSERT_TRUE(kg::CheckGatedResidualSplit(gated));
      ran = kg::RunGatedResidualSplit(*launch_, gated);
      ASSERT_TRUE(ran) << ran.error().detail;
      EXPECT_LE(WorstRelative(Read(gated), want_gated, 1.0), 1e-4);
      ggml_tensor* residual =
          Place(kg::GatedResidualSplit(c, rows3(GGML_TYPE_F32, x), rows3(GGML_TYPE_F32, branch), ga,
                                       gb, split, GGML_TYPE_F32),
                std::vector<float>{});
      ggml_tensor* modulated = Place(
          kg::LayerNormModulateSplit(c, residual, ga, gb, kEps, split, type), std::vector<float>{});
      kg::MarkJoined(modulated);
      ASSERT_TRUE(kg::CheckGatedResidualModulateSplit(residual, modulated));
      ran = kg::RunGatedResidualModulateSplit(*launch_, residual, modulated);
      ASSERT_TRUE(ran) << ran.error().detail;
      EXPECT_LE(WorstRelative(Read(residual), want_gated, 1.0), 1e-4);
      EXPECT_LE(WorstRelative(Read(modulated), want_joined, 1.0),
                type == GGML_TYPE_F32 ? 1e-4 : 8e-3);
    }
  }
}

// The worst relative error of `got` against `want`, by the larger
// magnitude, at least `floor`.
double WorstRelative(std::span<const float> got, std::span<const float> want, double floor) {
  EXPECT_EQ(got.size(), want.size());
  double worst = 0;
  for (std::size_t i = 0; i < got.size() && i < want.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(want[i]))
      return std::numeric_limits<double>::infinity();
    const double w = want[i];
    worst = std::max(worst, std::abs(got[i] - w) / std::max(std::abs(w), floor));
  }
  return worst;
}

TEST_F(ImageOpsGpu, SplitModulationsMatchTheirDecompositions) {
  constexpr float kEps = 1e-6F;
  // A narrow and the image's 4096 wide row (its kernel apart), a split
  // inside, at the end and at the start.
  for (const auto [cols, rows, split] :
       std::array<std::array<std::int64_t, 3>, 11>{{{320, 37, 12},
                                                    {4096, 9, 4},
                                                    {320, 7, 7},
                                                    {320, 7, 0},
                                                    {256, 17, 1},
                                                    {256, 77, 13},
                                                    {256, 264, 8},
                                                    {4096, 17, 1},
                                                    {4096, 77, 13},
                                                    {4096, 264, 8},
                                                    {8192, 17, 1}}}) {
    const std::vector<float> x = Normal(51, static_cast<std::size_t>(cols * rows));
    const std::vector<float> branch = Normal(52, static_cast<std::size_t>(cols * rows));
    const std::vector<float> a = Normal(53, static_cast<std::size_t>(cols));
    const std::vector<float> bv = Normal(54, static_cast<std::size_t>(cols));
    const auto u = [](std::int64_t v) { return static_cast<std::uint64_t>(v); };
    ir::Builder b;
    const ir::TensorId tx = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({u(cols), u(rows)})));
    const ir::TensorId tr = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({u(cols), u(rows)})));
    const ir::TensorId ta = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({u(cols)})));
    const ir::TensorId tb = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({u(cols)})));
    const ir::SplitModulateParams mp{.eps = kEps, .split = static_cast<std::uint32_t>(split)};
    const ir::TensorId mod =
        b.Fused(ir::FusedKind::kLayerNormModulateSplit, std::array{tx, ta, tb}, mp)[0];
    const ir::SplitModulateParams gp{.eps = 0.0F, .split = static_cast<std::uint32_t>(split)};
    const ir::TensorId gated =
        b.Fused(ir::FusedKind::kGatedResidualSplit, std::array{tx, tr, ta, tb}, gp)[0];
    b.Output(mod);
    b.Output(gated);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    auto exec = ref::Executor::Create(*graph);
    ASSERT_TRUE(exec) << exec.error().detail;
    ASSERT_TRUE(exec->BindValues(tx, x));
    ASSERT_TRUE(exec->BindValues(tr, branch));
    ASSERT_TRUE(exec->BindValues(ta, a));
    ASSERT_TRUE(exec->BindValues(tb, bv));
    ASSERT_TRUE(exec->Run());
    const auto want_mod = exec->Values(mod);
    const auto want_gated = exec->Values(gated);
    ASSERT_TRUE(want_mod && want_gated);
    for (const ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
      SCOPED_TRACE(std::format("C {} R {} split {} {}", cols, rows, split,
                               type == GGML_TYPE_F32 ? "F32" : "BF16"));
      ggml_context* c = arena_->context();
      ggml_tensor* gx = Place(ggml_new_tensor_2d(c, GGML_TYPE_F32, cols, rows), x);
      ggml_tensor* ga = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, cols), a);
      ggml_tensor* gb = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, cols), bv);
      ggml_tensor* node =
          Place(kg::LayerNormModulateSplit(c, gx, ga, gb, kEps, split, type), std::vector<float>{});
      ASSERT_TRUE(kg::CheckLayerNormModulateSplit(node));
      auto ran = kg::RunLayerNormModulateSplit(*launch_, node);
      ASSERT_TRUE(ran) << ran.error().detail;
      EXPECT_LE(WorstRelative(Read(node), *want_mod, 1.0), type == GGML_TYPE_F32 ? 1e-5 : 8e-3);
    }
    for (const bool bf16_branch : {false, true}) {
      SCOPED_TRACE(std::format("gated C {} R {} split {} branch {}", cols, rows, split,
                               bf16_branch ? "BF16" : "F32"));
      ggml_context* c = arena_->context();
      std::vector<std::uint16_t> bits;
      std::vector<float> want = *want_gated;
      if (bf16_branch) {
        // Against the reference over the rounded branch.
        for (std::size_t i = 0; i < branch.size(); ++i) {
          bits.push_back(Bf16(branch[i]));
          const double r = std::bit_cast<float>(std::uint32_t{bits.back()} << 16U);
          const auto row = static_cast<std::int64_t>(i) / cols;
          const auto col = static_cast<std::size_t>(static_cast<std::int64_t>(i) % cols);
          want[i] = static_cast<float>(
              x[i] + r * std::tanh(static_cast<double>(row < split ? a[col] : bv[col])));
        }
      }
      ggml_tensor* gx = Place(ggml_new_tensor_2d(c, GGML_TYPE_F32, cols, rows), x);
      ggml_tensor* gr = bf16_branch
                            ? Place(ggml_new_tensor_2d(c, GGML_TYPE_BF16, cols, rows), bits)
                            : Place(ggml_new_tensor_2d(c, GGML_TYPE_F32, cols, rows), branch);
      ggml_tensor* ga = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, cols), a);
      ggml_tensor* gb = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, cols), bv);
      ggml_tensor* node =
          Place(kg::GatedResidualSplit(c, gx, gr, ga, gb, split), std::vector<float>{});
      ASSERT_TRUE(kg::CheckGatedResidualSplit(node));
      auto ran = kg::RunGatedResidualSplit(*launch_, node);
      ASSERT_TRUE(ran) << ran.error().detail;
      // tanhf's few units in the last place.
      EXPECT_LE(WorstRelative(Read(node), want, 1.0), 1e-4);
    }
    // Joined: the residual's sum and the modulation of it in one pass; the
    // run-time path's form too: a BF16 branch and carry and a BF16 sum.
    for (const ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
      for (const bool bf16_rows : {false, true}) {
        SCOPED_TRACE(std::format("joined C {} R {} split {} {}{}", cols, rows, split,
                                 type == GGML_TYPE_F32 ? "F32" : "BF16",
                                 bf16_rows ? " BF16 rows" : ""));
        const auto row_type = bf16_rows ? Encoding::kBF16 : Encoding::kF32;
        // The rows as the BF16 tensors hold them.
        std::vector<float> xr = x, br = branch;
        std::vector<std::uint16_t> xbits, bbits;
        if (bf16_rows) {
          for (float& v : xr) {
            xbits.push_back(Bf16(v));
            v = std::bit_cast<float>(std::uint32_t{xbits.back()} << 16U);
          }
          for (float& v : br) {
            bbits.push_back(Bf16(v));
            v = std::bit_cast<float>(std::uint32_t{bbits.back()} << 16U);
          }
        }
        ir::Builder jb;
        const auto in = [&](Encoding e, std::initializer_list<std::uint64_t> ne) {
          return jb.Input(ir::Dense(e, ir::ShapeOf(ne)));
        };
        const std::array js{in(row_type, {u(cols), u(rows)}), in(row_type, {u(cols), u(rows)}),
                            in(Encoding::kF32, {u(cols)}),    in(Encoding::kF32, {u(cols)}),
                            in(Encoding::kF32, {u(cols)}),    in(Encoding::kF32, {u(cols)})};
        const std::array encodings{row_type,
                                   type == GGML_TYPE_F32 ? Encoding::kF32 : Encoding::kBF16};
        const ir::Outputs joined =
            jb.Fused(ir::FusedKind::kGatedResidualModulateSplit, js, mp, encodings);
        jb.Output(joined[0]);
        jb.Output(joined[1]);
        auto jgraph = std::move(jb).Finish();
        ASSERT_TRUE(jgraph) << jgraph.error().detail;
        auto jexec = ref::Executor::Create(*jgraph);
        ASSERT_TRUE(jexec) << jexec.error().detail;
        // The carry, the branch, the gate's vectors a and b, the
        // modulation's b and a.
        const std::array<const std::vector<float>*, 6> values{&xr, &br, &a, &bv, &bv, &a};
        for (std::size_t i = 0; i < js.size(); ++i)
          ASSERT_TRUE(jexec->BindValues(js[i], *values[i]));
        ASSERT_TRUE(jexec->Run());
        const auto want_sum = jexec->Values(joined[0]);
        const auto want_out = jexec->Values(joined[1]);
        ASSERT_TRUE(want_sum && want_out);
        ggml_context* c = arena_->context();
        const ggml_type gt = bf16_rows ? GGML_TYPE_BF16 : GGML_TYPE_F32;
        ggml_tensor* gx = bf16_rows ? Place(ggml_new_tensor_2d(c, gt, cols, rows), xbits)
                                    : Place(ggml_new_tensor_2d(c, gt, cols, rows), x);
        ggml_tensor* gr = bf16_rows ? Place(ggml_new_tensor_2d(c, gt, cols, rows), bbits)
                                    : Place(ggml_new_tensor_2d(c, gt, cols, rows), branch);
        ggml_tensor* ga = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, cols), a);
        ggml_tensor* gb = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, cols), bv);
        ggml_tensor* residual =
            Place(kg::GatedResidualSplit(c, gx, gr, ga, gb, split, gt), std::vector<float>{});
        ggml_tensor* modulated =
            Place(kg::LayerNormModulateSplit(c, residual, gb, ga, kEps, split, type),
                  std::vector<float>{});
        EXPECT_FALSE(kg::CheckGatedResidualModulateSplit(residual, modulated));  // unmarked
        kg::MarkJoined(modulated);
        ASSERT_TRUE(kg::CheckGatedResidualModulateSplit(residual, modulated));
        auto ran = kg::RunGatedResidualModulateSplit(*launch_, residual, modulated);
        ASSERT_TRUE(ran) << ran.error().detail;
        // A BF16 sum rounds once on each side (2^-7 relative apart at most
        // after F32 sums a few units apart; 2^-6 bounds it).
        EXPECT_LE(WorstRelative(Read(residual), *want_sum, 1.0), bf16_rows ? 0x1p-6 : 1e-4);
        EXPECT_LE(WorstRelative(Read(modulated), *want_out, 1.0),
                  type == GGML_TYPE_F32 ? 1e-4 : 8e-3);
      }
    }
  }
}

// The BF16 carry needs its unrounded sum cached across the joined norm.
// Above the real shared-row bound, reject before any launch. F32 carry is
// still supported at the same width, so this is not a general shape gate.
TEST_F(ImageOpsGpu, JoinedBf16CarryRefusesBeyondCachedRowBound) {
  constexpr std::int64_t kCols = 8193, kRows = 17;
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  ASSERT_TRUE(facts);
  const auto* capability = kg::CapabilityOf(kg::kGatedResidualModulateSplitName);
  ASSERT_NE(capability, nullptr);
  ASSERT_NE(capability->accepts, nullptr);
  ggml_context* c = arena_->context();
  for (const ggml_type carry : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
    const auto empty = std::vector<float>{};
    auto* x = Place(ggml_new_tensor_2d(c, carry, kCols, kRows), empty);
    auto* branch = Place(ggml_new_tensor_2d(c, carry, kCols, kRows), empty);
    auto* a = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, kCols), empty);
    auto* b = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, kCols), empty);
    auto* residual = Place(kg::GatedResidualSplit(c, x, branch, a, b, 1, carry), empty);
    auto* modulated =
        Place(kg::LayerNormModulateSplit(c, residual, b, a, 1e-6F, 1, GGML_TYPE_BF16), empty);
    kg::MarkJoined(modulated);
    namespace ex = llmp::execution;
    const std::array tensors{x, branch, a, b, b, a, residual, modulated};
    std::array<ex::OperandFormat, 8> operands{};
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      auto& operand = operands[i];
      operand.operand = static_cast<std::uint8_t>(i < 6 ? i : ex::kOutputOperand + i - 6);
      operand.encoding = tensors[i]->type == GGML_TYPE_BF16 ? Encoding::kBF16 : Encoding::kF32;
      operand.memory.emplace();
      for (std::size_t d = 0; d < 4; ++d) {
        operand.ne[d] = static_cast<std::uint64_t>(tensors[i]->ne[d]);
        operand.memory->nb[d] = tensors[i]->nb[d];
      }
    }
    const ir::SplitModulateParams params{.eps = 1e-6F, .split = 1};
    const ex::CapabilityQuery query{.op = capability->op,
                                    .operands = operands,
                                    .rows = kRows,
                                    .arch = facts->architecture / 10,
                                    .params = std::as_bytes(std::span(&params, 1))};
    EXPECT_EQ(capability->accepts(query), carry == GGML_TYPE_F32);
    const auto checked = kg::CheckGatedResidualModulateSplit(residual, modulated);
    if (carry == GGML_TYPE_BF16) {
      ASSERT_FALSE(checked);
      EXPECT_NE(checked.error().detail.find("8192"), std::string::npos);
    } else {
      ASSERT_TRUE(checked) << checked.error().detail;
    }
  }
}

// The channel norm on both sides of each of its kernels' channel bounds
// (the tiled kernel's 8 and 16 warps to 1,024 channels, a pixel a thread
// above), with and without SiLU, against its decomposition.
TEST_F(ImageOpsGpu, SpatialChannelNormMatchesItsDecompositionAtEveryWidth) {
  constexpr std::int64_t kW = 37, kH = 3;  // 111 pixels: a partial tile
  for (const std::int64_t channels : {1, 7, 144, 513, 576, 1024, 1025, 1152}) {
    for (const bool silu : {false, true}) {
      SCOPED_TRACE(std::format("C {} silu {}", channels, silu));
      const auto n = static_cast<std::size_t>(kW * kH * channels);
      const std::vector<float> x = Normal(81 + static_cast<std::uint32_t>(channels), n);
      const std::vector<float> gamma =
          Normal(82 + static_cast<std::uint32_t>(channels), static_cast<std::size_t>(channels));
      const ir::SpatialNormParams params{
          .eps = 1e-12F, .scale = std::sqrt(static_cast<float>(channels)), .silu = silu};
      ir::Builder b;
      const auto u = static_cast<std::uint64_t>(channels);
      const ir::TensorId tx = b.Input(
          ir::Dense(Encoding::kF32, ir::ShapeOf({std::uint64_t{kW}, std::uint64_t{kH}, u})));
      const ir::TensorId tg = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({u})));
      const ir::TensorId out =
          b.Fused(ir::FusedKind::kSpatialChannelNorm, std::array{tx, tg}, params)[0];
      b.Output(out);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      auto exec = ref::Executor::Create(*graph);
      ASSERT_TRUE(exec) << exec.error().detail;
      ASSERT_TRUE(exec->BindValues(tx, x));
      ASSERT_TRUE(exec->BindValues(tg, gamma));
      ASSERT_TRUE(exec->Run());
      const auto want = exec->Values(out);
      ASSERT_TRUE(want);
      ggml_context* c = arena_->context();
      ggml_tensor* gx = Place(ggml_new_tensor_3d(c, GGML_TYPE_F32, kW, kH, channels), x);
      ggml_tensor* gg = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, channels), gamma);
      ggml_tensor* node = Place(kg::SpatialChannelNorm(c, gx, gg, params.eps, params.scale, silu),
                                std::vector<float>{});
      ASSERT_TRUE(kg::CheckSpatialChannelNorm(node));
      auto ran = kg::RunSpatialChannelNorm(*launch_, node);
      ASSERT_TRUE(ran) << ran.error().detail;
      // F32 both sides, the channels' squares summed in another order.
      EXPECT_LE(WorstRelative(Read(node), *want, 1e-3), 1e-5);
    }
  }
}

TEST_F(ImageOpsGpu, DupUpAddAndConv1x1MatchTheirDecompositions) {
  const auto u = [](std::int64_t v) { return static_cast<std::uint64_t>(v); };
  // The duplicate-up: each shortcut channel repeated 2, 16 and 4 times
  // (Co · ft · 4 / Ci), at one and two frames.
  for (const auto [w, h, ci, co, ft] : std::array<std::array<std::int64_t, 5>, 3>{
           {{5, 3, 6, 3, 1}, {4, 4, 4, 8, 2}, {7, 2, 3, 3, 1}}}) {
    SCOPED_TRACE(std::format("dup-up W {} H {} Ci {} Co {} ft {}", w, h, ci, co, ft));
    const std::vector<float> x = Normal(61, static_cast<std::size_t>(4 * w * h * co));
    const std::vector<float> sc = Normal(62, static_cast<std::size_t>(w * h * ci));
    ir::Builder b;
    const ir::TensorId tx =
        b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({u(2 * w), u(2 * h), u(co)})));
    const ir::TensorId ts = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({u(w), u(h), u(ci)})));
    const ir::DupUpParams params{.factor_t = static_cast<std::uint32_t>(ft)};
    const ir::TensorId out = b.Fused(ir::FusedKind::kDupUpAdd, std::array{tx, ts}, params)[0];
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    auto exec = ref::Executor::Create(*graph);
    ASSERT_TRUE(exec) << exec.error().detail;
    ASSERT_TRUE(exec->BindValues(tx, x));
    ASSERT_TRUE(exec->BindValues(ts, sc));
    ASSERT_TRUE(exec->Run());
    const auto want = exec->Values(out);
    ASSERT_TRUE(want);
    ggml_context* c = arena_->context();
    ggml_tensor* gx = Place(ggml_new_tensor_3d(c, GGML_TYPE_F32, 2 * w, 2 * h, co), x);
    ggml_tensor* gs = Place(ggml_new_tensor_3d(c, GGML_TYPE_F32, w, h, ci), sc);
    ggml_tensor* node = Place(kg::DupUpAdd(c, gx, gs, ft), std::vector<float>{});
    ASSERT_TRUE(kg::CheckDupUpAdd(node));
    auto ran = kg::RunDupUpAdd(*launch_, node);
    ASSERT_TRUE(ran) << ran.error().detail;
    const std::vector<float> got = Read(node);
    ASSERT_EQ(got.size(), want->size());
    for (std::size_t i = 0; i < got.size(); ++i) ASSERT_EQ(got[i], (*want)[i]) << i;  // one add
  }
  {
    // A shortcut whose repeats do not divide: refused.
    ggml_context* c = arena_->context();
    ggml_tensor* gx = Place(ggml_new_tensor_3d(c, GGML_TYPE_F32, 4, 4, 3), std::vector<float>{});
    ggml_tensor* gs = Place(ggml_new_tensor_3d(c, GGML_TYPE_F32, 2, 2, 5), std::vector<float>{});
    EXPECT_FALSE(kg::CheckDupUpAdd(Place(kg::DupUpAdd(c, gx, gs, 1), std::vector<float>{})));
  }
  // The 1x1 convolution, against the reference's.
  constexpr std::int64_t kW = 9, kH = 7, kCi = 24, kCo = 10;
  const std::vector<float> x = Normal(71, static_cast<std::size_t>(kW * kH * kCi));
  const std::vector<float> w = Normal(72, static_cast<std::size_t>(kCi * kCo));
  const std::vector<float> bias = Normal(73, static_cast<std::size_t>(kCo));
  ir::Builder b;
  const ir::TensorId tx = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kH, kCi})));
  const ir::TensorId tw = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, 1, kCi, kCo})));
  const ir::TensorId tb = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kCo})));
  const ir::TensorId out = b.Conv2d(tw, tx, tb, {.stride = 1, .padding = 0, .dilation = 1});
  b.Output(out);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  auto exec = ref::Executor::Create(*graph);
  ASSERT_TRUE(exec) << exec.error().detail;
  ASSERT_TRUE(exec->BindValues(tx, x));
  ASSERT_TRUE(exec->BindValues(tw, w));
  ASSERT_TRUE(exec->BindValues(tb, bias));
  ASSERT_TRUE(exec->Run());
  const auto want = exec->Values(out);
  ASSERT_TRUE(want);
  ggml_context* c = arena_->context();
  ggml_tensor* gx = Place(ggml_new_tensor_3d(c, GGML_TYPE_F32, kW, kH, kCi), x);
  ggml_tensor* gw = Place(ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 1, kCi, kCo), w);
  ggml_tensor* gb = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, kCo), bias);
  ggml_tensor* node = Place(kg::Conv1x1(c, gw, gx, gb), std::vector<float>{});
  ASSERT_TRUE(kg::CheckConv1x1(node));
  auto ran = kg::RunConv1x1(*launch_, node);
  ASSERT_TRUE(ran) << ran.error().detail;
  // The lent handle computes F32 products in F32 (cublas.cc, default math
  // since G1). The bound was written for TF32's 10-bit mantissas, so this is
  // not a precision test: it catches a misplaced operand or stride, O(1).
  EXPECT_LE(WorstRelative(Read(node), *want, 1.0), 1e-2);
}

TEST_F(ImageOpsGpu, StridedConv2dReadsBfloatKernelAndBiasWithoutPacking) {
  constexpr std::int64_t kw = 2, kh = 3, kt = 3, ci = 2, co = 3;
  constexpr std::int64_t width = 5, height = 4, images = 2, stride = 2, padding = 1;
  const auto out_w = (width + 2 * padding - kw) / stride + 1;
  const auto out_h = (height + 2 * padding - kh) / stride + 1;
  std::vector<float> input(static_cast<std::size_t>(width * height * ci * images));
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = static_cast<float>(i % 11) * 0.125F - 0.5F;
  std::vector<std::uint16_t> source(static_cast<std::size_t>(kw * kh * kt * ci * co));
  std::vector<float> decoded(source.size());
  for (std::int64_t oc = 0; oc < co; ++oc)
    for (std::int64_t ic = 0; ic < ci; ++ic)
      for (std::int64_t t = 0; t < kt; ++t)
        for (std::int64_t y = 0; y < kh; ++y)
          for (std::int64_t x = 0; x < kw; ++x) {
            const auto i = static_cast<std::size_t>(x + kw * (y + kh * (t + kt * (ic + ci * oc))));
            const float value =
                static_cast<float>(1 + x + 2 * y + 3 * t + 5 * ic - 2 * oc) * 0.03125F;
            source[i] = Bf16(value);
            decoded[i] = std::bit_cast<float>(std::uint32_t{source[i]} << 16U);
          }
  std::vector<float> bias(static_cast<std::size_t>(co));
  for (std::int64_t c = 0; c < co; ++c)
    bias[static_cast<std::size_t>(c)] = 0.125F * static_cast<float>(c - 1);
  std::vector<float> expected(static_cast<std::size_t>(out_w * out_h * co * images));
  for (std::int64_t n = 0; n < images; ++n)
    for (std::int64_t oc = 0; oc < co; ++oc)
      for (std::int64_t oy = 0; oy < out_h; ++oy)
        for (std::int64_t ox = 0; ox < out_w; ++ox) {
          float sum = 0.0F;
          for (std::int64_t ic = 0; ic < ci; ++ic)
            for (std::int64_t ky = 0; ky < kh; ++ky)
              for (std::int64_t kx = 0; kx < kw; ++kx) {
                const auto ix = ox * stride + kx - padding;
                const auto iy = oy * stride + ky - padding;
                if (ix < 0 || iy < 0 || ix >= width || iy >= height) continue;
                const auto xi =
                    static_cast<std::size_t>(ix + width * (iy + height * (ic + ci * n)));
                // The view selects the final temporal plane from the root.
                const auto wi =
                    static_cast<std::size_t>(kx + kw * (ky + kh * (kt - 1 + kt * (ic + ci * oc))));
                sum = std::fma(input[xi], decoded[wi], sum);
              }
          sum += bias[static_cast<std::size_t>(oc)];
          const auto oi = static_cast<std::size_t>(ox + out_w * (oy + out_h * (oc + co * n)));
          expected[oi] = sum;
        }
  ggml_context* c = arena_->context();
  ggml_tensor* gx = Place(ggml_new_tensor_4d(c, GGML_TYPE_F32, width, height, ci, images), input);
  ggml_tensor* root = Place(ggml_new_tensor_4d(c, GGML_TYPE_BF16, kw, kh, kt, ci * co), source);
  const auto elem = static_cast<std::uint64_t>(sizeof(std::uint16_t));
  ggml_tensor* view =
      ggml_view_4d(c, root, kw, kh, ci, co, elem * kw, elem * kw * kh * kt,
                   elem * kw * kh * kt * ci, static_cast<std::size_t>(elem * kw * kh * (kt - 1)));
  ggml_tensor* gb = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, co), bias);
  ggml_tensor* node =
      Place(kg::Conv2dStrided(c, view, gx, gb, stride, padding, 1), std::vector<float>{});
  ASSERT_TRUE(kg::CheckConv2dStrided(node));
  const auto ran = kg::Conv2dStrided(*launch_, node);
  ASSERT_TRUE(ran) << ran.error().detail;
  Finish();
  const auto got = Read(node);
  ASSERT_EQ(got.size(), expected.size());
  for (std::size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], expected[i], 1.0e-6F);
  std::vector<std::uint16_t> source_after(source.size());
  EXPECT_EQ(cudaMemcpy(source_after.data(), root->data, source.size() * sizeof(source[0]),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(source_after, source);
  void* output_data = node->data;
  node->data = gx->data;
  EXPECT_FALSE(kg::CheckConv2dStrided(node));
  node->data = gb->data;
  EXPECT_FALSE(kg::CheckConv2dStrided(node));
  node->data = view->data;
  EXPECT_FALSE(kg::CheckConv2dStrided(node));
  node->data = output_data;
  const auto output_channels = node->ne[2];
  node->ne[2] = output_channels - 1;
  EXPECT_FALSE(kg::CheckConv2dStrided(node));
  node->ne[2] = output_channels;
  const auto bias_channels = gb->ne[0];
  gb->ne[0] = bias_channels - 1;
  EXPECT_FALSE(kg::CheckConv2dStrided(node));
  gb->ne[0] = bias_channels;
  std::array<std::int64_t, GGML_MAX_DIMS> bias_shape{};
  std::copy(std::begin(gb->ne), std::end(gb->ne), bias_shape.begin());
  gb->ne[0] = std::numeric_limits<std::int64_t>::max();
  gb->ne[1] = 2;
  EXPECT_FALSE(kg::CheckConv2dStrided(node));
  std::copy(bias_shape.begin(), bias_shape.end(), std::begin(gb->ne));
  const auto kernel_type = view->type;
  view->type = GGML_TYPE_F16;
  EXPECT_FALSE(kg::CheckConv2dStrided(node));
  view->type = kernel_type;
  const auto kernel_stride = view->nb[0];
  view->nb[0] = 1;
  EXPECT_FALSE(kg::CheckConv2dStrided(node));
  view->nb[0] = kernel_stride;
  const auto old_data = view->data;
  const auto old_offset = view->view_offs;
  view->view_offs = static_cast<std::size_t>(ggml_nbytes(root) - 1);
  view->data = static_cast<char*>(root->data) + view->view_offs;
  EXPECT_FALSE(kg::CheckConv2dStrided(node));
  view->data = old_data;
  view->view_offs = old_offset;
}

TEST_F(ImageOpsGpu, StridedConv2dOutputCannotAliasExcludedSourceRootRegions) {
  ggml_context* c = arena_->context();
  const std::vector<float> temporal_weights{1.0F, 2.0F, 3.0F};
  const std::vector<float> input{0.5F};
  const std::vector<float> bias{0.25F};
  ggml_tensor* kernel_root =
      Place(ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 1, 3, 1), temporal_weights);
  ggml_tensor* kernel_view = ggml_view_4d(c, kernel_root, 1, 1, 1, 1, sizeof(float),
                                          3 * sizeof(float), 3 * sizeof(float), 2 * sizeof(float));
  ggml_tensor* gx = Place(ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 1, 1, 1), input);
  ggml_tensor* gb = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, 1), bias);
  ggml_tensor* node =
      Place(kg::Conv2dStrided(c, kernel_view, gx, gb, 1, 0, 1), std::vector<float>{});
  ASSERT_TRUE(kg::CheckConv2dStrided(node));
  void* output_data = node->data;
  node->data = kernel_root->data;
  EXPECT_FALSE(kg::CheckConv2dStrided(node))
      << "an output in an unused temporal prefix still aliases immutable kernel storage";
  node->data = output_data;

  const std::vector<float> bias_root_values{0.0F, 0.0F, 0.25F};
  ggml_tensor* bias_root = Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, 3), bias_root_values);
  ggml_tensor* bias_view = ggml_view_1d(c, bias_root, 1, 2 * sizeof(float));
  ggml_tensor* bias_node =
      Place(kg::Conv2dStrided(c, kernel_view, gx, bias_view, 1, 0, 1), std::vector<float>{});
  ASSERT_TRUE(kg::CheckConv2dStrided(bias_node));
  output_data = bias_node->data;
  bias_node->data = bias_root->data;
  EXPECT_FALSE(kg::CheckConv2dStrided(bias_node))
      << "an output in an unused bias-root prefix still aliases immutable bias storage";
  bias_node->data = output_data;
}

TEST_F(ImageOpsGpu, StridedConv2dAcceptsF32KernelAndBfloatBiasForSingleTap) {
  ggml_context* c = arena_->context();
  const std::vector<float> input{1.0F, -2.0F, 3.0F, 4.0F, 0.5F, -1.0F};
  const std::vector<float> weight{0.5F};
  const std::vector<std::uint16_t> bias{Bf16(0.25F)};
  ggml_tensor* gx = Place(ggml_new_tensor_3d(c, GGML_TYPE_F32, 3, 2, 1), input);
  ggml_tensor* gw = Place(ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 1, 1, 1), weight);
  ggml_tensor* gb = Place(ggml_new_tensor_1d(c, GGML_TYPE_BF16, 1), bias);
  ggml_tensor* node = Place(kg::Conv2dStrided(c, gw, gx, gb, 1, 0, 1), std::vector<float>{});
  ASSERT_TRUE(kg::CheckConv2dStrided(node));
  const auto ran = kg::Conv2dStrided(*launch_, node);
  ASSERT_TRUE(ran) << ran.error().detail;
  Finish();
  const auto got = Read(node);
  ASSERT_EQ(got.size(), input.size());
  for (std::size_t i = 0; i < got.size(); ++i) EXPECT_FLOAT_EQ(got[i], input[i] * 0.5F + 0.25F);
}

TEST_F(ImageOpsGpu, ClampLaunchesHardtanhBoundaryValues) {
  ggml_context* c = arena_->context();
  const std::vector<float> input{-2.0F, -1.0F, -0.25F, 0.0F, 0.75F, 1.0F, 3.0F};
  ggml_tensor* x =
      Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, static_cast<std::int64_t>(input.size())), input);
  ggml_tensor* node = Place(ggml_clamp(c, x, -1.0F, 1.0F), std::vector<float>{});
  ASSERT_TRUE(kg::CheckClamp(node));
  const auto ran = kg::Clamp(*launch_, node);
  ASSERT_TRUE(ran) << ran.error().detail;
  Finish();
  EXPECT_EQ(Read(node), (std::vector<float>{-1.0F, -1.0F, -0.25F, 0.0F, 0.75F, 1.0F, 1.0F}));
}

}  // namespace
