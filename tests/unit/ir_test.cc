// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The graph IR (D-107): the builder's shape rules, the verifier's
// refusals, the canonical digest and the decompositions' structure. The
// decompositions' values are checked in reference_exec_test.cc.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "expected_error.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/infer.h"
#include "ir/op.h"
#include "ir/op_traits.h"
#include "ir/verify.h"

namespace llmp::ir {
namespace {

using format::Encoding;
using format::Layout;

// The v4 digest of DigestIsStableAcrossBuilds' graph (80-byte node
// parameters; operations by their trait names, not their table rows).
constexpr std::string_view kGoldenDigest =
    "d5a4351e492187ff77cf3630709d576ca5d3c2d949ea945e885bc65ffccc93d2";

format::TensorFormat F32(std::initializer_list<std::uint64_t> ne) {
  return Dense(Encoding::kF32, ShapeOf(ne));
}
format::TensorFormat I32(std::initializer_list<std::uint64_t> ne) {
  return Dense(Encoding::kI32, ShapeOf(ne));
}

// The builder's error, which must be set.
GraphError ErrorOf(const Builder& b) {
  EXPECT_FALSE(b.ok());
  return b.ok() ? GraphError::kShape : b.error()->error;
}

// A small decoder layer in the shape of Gemma's: embedding rows scaled,
// RMS norm and weight, Q/K/V products, NEOX rotation, a cache store,
// masked attention with a softcap, the output product, a residual, a
// GeGLU feed-forward and a tied head with a final softcap.
struct Layer {
  TensorId tokens, positions, cells, store_at, embed, norm, wq, wk, wv, wo, wg, wu, wd, cache_k,
      cache_v, logits;
};

Layer BuildLayer(Builder& b, bool reorder_weights = false, std::string_view prefix = "") {
  constexpr std::uint64_t kWidth = 64;
  constexpr std::uint64_t kHead = 16;
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kKv = 2;
  constexpr std::uint64_t kRows = 3;
  constexpr std::uint64_t kCells = 8;
  constexpr std::uint64_t kVocab = 32;
  constexpr std::uint64_t kFfn = 96;
  Layer l;
  const auto w = [&](std::uint16_t role, std::initializer_list<std::uint64_t> ne) {
    return b.Weight(Dense(Encoding::kF16, ShapeOf(ne)), WeightRef{.component = 1, .role = role},
                    std::string(prefix) + std::to_string(role));
  };
  l.tokens = b.Input(I32({kRows}), "tokens");
  l.positions = b.Input(I32({kRows}), "positions");
  l.cells = b.Input(I32({kCells}), "cells");
  l.store_at = b.Input(Dense(Encoding::kI64, ShapeOf({kRows})), "store_at");
  if (reorder_weights) {
    l.wo = w(5, {kHeads * kHead, kWidth});
    l.wk = w(3, {kWidth, kKv * kHead});
    l.wq = w(2, {kWidth, kHeads * kHead});
  }
  l.embed = w(0, {kWidth, kVocab});
  l.norm = b.Weight(F32({kWidth}), WeightRef{.component = 1, .role = 1});
  if (!reorder_weights) {
    l.wq = w(2, {kWidth, kHeads * kHead});
    l.wk = w(3, {kWidth, kKv * kHead});
  }
  l.wv = w(4, {kWidth, kKv * kHead});
  if (!reorder_weights) {
    l.wo = w(5, {kHeads * kHead, kWidth});
  }
  l.wg = w(6, {kWidth, kFfn});
  l.wu = w(7, {kWidth, kFfn});
  l.wd = w(8, {kFfn, kWidth});
  l.cache_k = b.State(Dense(Encoding::kF16, ShapeOf({kKv * kHead, kCells})), StateRef{.tensor = 0});
  l.cache_v = b.State(Dense(Encoding::kF16, ShapeOf({kKv * kHead, kCells})), StateRef{.tensor = 1});

  TensorId x = b.Scale(b.GetRows(l.embed, l.tokens), 8.0f);
  const TensorId n = b.Mul(b.RmsNorm(x, 1e-6f), l.norm);
  const RopeParams rope{.mode = RopeMode::kNeox, .dims = kHead, .base = 10000.0f};
  const TensorId q =
      b.Rope(b.Reshape(b.MatMul(l.wq, n), ShapeOf({kHead, kHeads, kRows})), l.positions, {}, rope);
  const TensorId k =
      b.Rope(b.Reshape(b.MatMul(l.wk, n), ShapeOf({kHead, kKv, kRows})), l.positions, {}, rope);
  const TensorId kc =
      b.CacheStore(l.cache_k, b.Reshape(k, ShapeOf({kKv * kHead, kRows})), l.store_at);
  const TensorId vc = b.CacheStore(l.cache_v, b.MatMul(l.wv, n), l.store_at);
  const TensorId mask = b.MaskBuild(l.positions, l.cells, kRows, MaskParams{});
  const auto heads = [&](TensorId c) {
    return b.Permute(b.Reshape(c, ShapeOf({kHead, kKv, kCells})), {0, 2, 1, 3});
  };
  const TensorId attn = b.Attention(b.Permute(q, {0, 2, 1, 3}), heads(kc), heads(vc), mask, {},
                                    AttnParams{.scale = 0.25f, .softcap = 50.0f});
  x = b.Add(x, b.MatMul(l.wo, b.Reshape(b.Cont(attn), ShapeOf({kHeads * kHead, kRows}))));
  const TensorId ff =
      b.Glu(b.MatMul(l.wg, x), b.MatMul(l.wu, x), GluParams{.kind = GluKind::kGeGluTanh});
  x = b.Add(x, b.MatMul(l.wd, ff));
  l.logits = b.Softcap(b.MatMul(l.embed, x), 30.0f);
  b.Output(l.logits);
  return l;
}

TEST(IrTest, BuildsAndVerifiesALayer) {
  Builder b;
  const Layer l = BuildLayer(b);
  ASSERT_TRUE(b.ok()) << b.error()->detail;
  EXPECT_EQ(b.tensor(l.logits).shape().ne, (std::array<std::uint64_t, 4>{32, 3, 1, 1}));
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value()) << g.error().detail;
  EXPECT_EQ(g->inputs().size(), 4U);
  EXPECT_EQ(g->outputs().size(), 1U);
  EXPECT_EQ(g->tensor(l.logits).role, Role::kOutput);
  EXPECT_EQ(g->name(l.tokens), "tokens");
  // The cache stores' results are views of the caches.
  std::size_t stores = 0;
  for (const Node& n : g->nodes()) {
    if (n.key.op == Op::kCacheStore) {
      EXPECT_EQ(g->root(n.out[0]), n.src[0]);
      ++stores;
    }
  }
  EXPECT_EQ(stores, 2U);
  EXPECT_TRUE(Verify(*g).has_value());
}

TEST(IrTest, ProductArithmeticConstraintsAreCheckedAndEnterTheGraphDigest) {
  Builder malformed;
  malformed.Fused(FusedKind::kGroupedMatMul, std::span<const TensorId>{}, ProductParams{});
  EXPECT_FALSE(malformed.ok());
  const auto build = [](ProductParams params) {
    Builder b;
    const auto w = b.Weight(ir::Dense(Encoding::kBF16, ShapeOf({4, 4})), {});
    b.Output(b.MatMul(w, b.Input(ir::Dense(Encoding::kBF16, ShapeOf({4, 2}))), params));
    return std::move(b).Finish();
  };
  const auto ordinary = build({});
  const auto constrained = build({.arithmetic = ProductArithmetic::kBf16F32});
  ASSERT_TRUE(ordinary);
  ASSERT_TRUE(constrained);
  EXPECT_NE(ordinary->Digest(), constrained->Digest());
  ProductParams invalid;
  invalid.arithmetic = static_cast<ProductArithmetic>(255);
  EXPECT_FALSE(build(invalid));
  invalid = {};
  invalid.arithmetic_reserved[2] = 1;
  EXPECT_FALSE(build(invalid));
}

TEST(IrTest, PackedSingletonAxesReshapeWithoutCopiesButLiveGapsRefuse) {
  for (const bool single_first : {false, true}) {
    Builder b;
    const auto root = b.Input(F32({12}));
    const auto shape = ShapeOf(single_first ? std::initializer_list<std::uint64_t>{1, 4, 3}
                                            : std::initializer_list<std::uint64_t>{4, 1, 3});
    const std::array<std::uint64_t, 4> strides =
        single_first ? std::array<std::uint64_t, 4>{123456, 4, 16, 987654}
                     : std::array<std::uint64_t, 4>{4, 123456, 16, 987654};
    const auto view = b.View(root, shape, strides, 0);
    ASSERT_TRUE(b.ok());
    EXPECT_TRUE(IsContiguous(b.tensor(view)));
    const auto reshaped = b.Reshape(view, ShapeOf({12}));
    ASSERT_TRUE(b.ok());
    EXPECT_TRUE(b.tensor(reshaped).is_view());
    EXPECT_TRUE(IsContiguous(b.tensor(reshaped)));
    b.Output(reshaped);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    EXPECT_EQ(std::ranges::count(graph->nodes(), Primitive(Op::kCont), &Node::key), 0);
  }
  Builder bad;
  const auto root = bad.Input(F32({16}));
  const auto gap = bad.View(root, ShapeOf({4, 1, 3}), {4, 123456, 20, 987654}, 0);
  ASSERT_TRUE(bad.ok());
  EXPECT_FALSE(IsContiguous(bad.tensor(gap)));
  bad.Reshape(gap, ShapeOf({12}));
  EXPECT_EQ(ErrorOf(bad), GraphError::kShape);
  TensorDesc overflow;
  overflow.format = F32({UINT64_MAX, 2});
  EXPECT_FALSE(IsContiguous(overflow));
}

TEST(IrTest, WholeWeightRowAddressableRegroupingReshapesDirectly) {
  // Row-addressable multipart weight reshapes without copies or layout failure.
  Builder b;
  const format::TensorFormat split{
      .encoding = Encoding::kMxfp8, .layout = Layout::kSplit, .shape = ShapeOf({64, 32})};
  const auto w = b.Weight(split, WeightRef{.role = 1});
  const auto reshaped = b.Reshape(w, ShapeOf({64, 16, 2}));
  ASSERT_TRUE(b.ok());
  EXPECT_TRUE(b.tensor(reshaped).is_view());
  EXPECT_EQ(UnitBytes(b.tensor(reshaped).format), 0U);
  EXPECT_EQ(b.tensor(reshaped).ne(0), 64U);
  EXPECT_EQ(b.tensor(reshaped).ne(1), 16U);
  EXPECT_EQ(b.tensor(reshaped).ne(2), 2U);

  // Non-row-addressable format (scale atoms) fails InferReshape.
  Builder bad_layout;
  const format::TensorFormat atoms{
      .encoding = Encoding::kMxfp8, .layout = Layout::kScaleAtoms, .shape = ShapeOf({128, 128})};
  const auto bad_w = bad_layout.Weight(atoms, WeightRef{.role = 2});
  ASSERT_TRUE(bad_layout.ok());
  bad_layout.Reshape(bad_w, ShapeOf({128, 64, 2}));
  EXPECT_EQ(ErrorOf(bad_layout), GraphError::kShape);

  // Mismatched ne(0) fails InferReshape.
  Builder bad_k;
  const auto bad_kw = bad_k.Weight(split, WeightRef{.role = 3});
  bad_k.Reshape(bad_kw, ShapeOf({32, 32, 2}));
  EXPECT_EQ(ErrorOf(bad_k), GraphError::kShape);

  // Reshaping an existing view of a multipart weight fails.
  Builder bad_view;
  const auto vw = bad_view.Weight(split, WeightRef{.role = 4});
  const auto v1 = bad_view.Reshape(vw, ShapeOf({64, 16, 2}));
  ASSERT_TRUE(bad_view.ok());
  bad_view.Reshape(v1, ShapeOf({64, 8, 4}));
  EXPECT_EQ(ErrorOf(bad_view), GraphError::kShape);

  // Block-row-aligned unstacked kFp8Scaled kSplit reshapes zero-copy (e.g.
  // DeepSeek-V4.1 wo_a [4096, 8192] -> [4096, 1024, 8] with 32x32 blocks).
  Builder fp8_ok;
  const format::TensorFormat fp8_fmt{.encoding = Encoding::kFp8Scaled,
                                     .params = {.block_rows = 32, .block_cols = 32},
                                     .layout = Layout::kSplit,
                                     .shape = ShapeOf({4096, 8192})};
  const auto fp8_w = fp8_ok.Weight(fp8_fmt, WeightRef{.role = 5});
  const auto fp8_r = fp8_ok.Reshape(fp8_w, ShapeOf({4096, 1024, 8}));
  ASSERT_TRUE(fp8_ok.ok());
  EXPECT_TRUE(fp8_ok.tensor(fp8_r).is_view());
  EXPECT_EQ(fp8_ok.tensor(fp8_r).ne(0), 4096U);
  EXPECT_EQ(fp8_ok.tensor(fp8_r).ne(1), 1024U);
  EXPECT_EQ(fp8_ok.tensor(fp8_r).ne(2), 8U);

  // Misaligned kFp8Scaled group rows (not a multiple of block_rows) fail.
  Builder fp8_bad;
  const format::TensorFormat fp8_bad_fmt{.encoding = Encoding::kFp8Scaled,
                                         .params = {.block_rows = 32, .block_cols = 32},
                                         .layout = Layout::kSplit,
                                         .shape = ShapeOf({64, 128})};
  const auto fp8_bw = fp8_bad.Weight(fp8_bad_fmt, WeightRef{.role = 6});
  ASSERT_TRUE(fp8_bad.ok());
  fp8_bad.Reshape(fp8_bw, ShapeOf({64, 16, 8}));
  EXPECT_EQ(ErrorOf(fp8_bad), GraphError::kShape);
}

TEST(IrTest, StorageBytesUsesCheckedStridedEnvelopeAndMultipartParts) {
  TensorDesc strided;
  strided.format = Dense(Encoding::kF32, ShapeOf({4, 3}));
  strided.nb = {4, 24, 72, 72};
  auto strided_bytes = StorageBytes(strided);
  ASSERT_TRUE(strided_bytes);
  EXPECT_EQ(*strided_bytes, 64U);

  TensorDesc multipart;
  multipart.format = {
      .encoding = Encoding::kMxfp8, .layout = Layout::kSplit, .shape = ShapeOf({64, 4})};
  auto multipart_bytes = StorageBytes(multipart);
  ASSERT_TRUE(multipart_bytes);
  EXPECT_EQ(*multipart_bytes, 264U);  // 256 code bytes + 8 scale bytes.

  TensorDesc overflow;
  overflow.format = Dense(Encoding::kF32, ShapeOf({1, 2}));
  overflow.nb = {4, std::numeric_limits<std::uint64_t>::max(), 0, 0};
  EXPECT_FALSE(StorageBytes(overflow));
}

TEST(IrTest, InfersShapesAsGgmlDoes) {
  Builder b;
  const TensorId q = b.Input(F32({64, 5, 8, 1}));
  const TensorId k = b.Input(F32({64, 40, 2, 1}));
  const TensorId v = b.Input(F32({32, 40, 2, 1}));
  EXPECT_EQ(b.tensor(b.Attention(q, k, v, {}, {}, AttnParams{})).shape().ne,
            (std::array<std::uint64_t, 4>{32, 8, 5, 1}));
  const TensorId as = b.Weight(F32({16, 24, 6}), WeightRef{.role = 1});
  const TensorId x = b.Input(F32({16, 1, 7}));
  const TensorId ids = b.Input(I32({2, 7}));
  EXPECT_EQ(b.tensor(b.MatMulId(as, x, ids)).shape().ne,
            (std::array<std::uint64_t, 4>{24, 2, 7, 1}));
  const TensorId table = b.Weight(F32({10, 50}), WeightRef{.role = 2});
  const TensorId rows = b.Input(I32({4}));
  EXPECT_EQ(b.tensor(b.GetRows(table, rows)).shape().ne,
            (std::array<std::uint64_t, 4>{10, 4, 1, 1}));
  const TensorId p = b.Permute(b.Input(F32({2, 3, 4, 5})), {2, 0, 3, 1});
  EXPECT_EQ(b.tensor(p).shape().ne, (std::array<std::uint64_t, 4>{3, 5, 2, 4}));
  EXPECT_FALSE(IsContiguous(b.tensor(p)));
  const TensorId sx = b.Input(F32({3 + 6, 10, 1}));
  const TensorId taps = b.Weight(F32({4, 10}), WeightRef{.role = 3});
  EXPECT_EQ(b.tensor(b.SsmConv(sx, taps)).shape().ne, (std::array<std::uint64_t, 4>{10, 6, 1, 1}));
  const Outputs route = b.Route(b.Input(F32({8, 3})), {}, {}, {},
                                RouteParams{.normalize = true, .experts = 8, .used = 2});
  ASSERT_EQ(route.n, 2);
  EXPECT_EQ(b.tensor(route[0]).format.encoding, Encoding::kI32);
  EXPECT_EQ(b.tensor(route[1]).shape().ne, (std::array<std::uint64_t, 4>{2, 3, 1, 1}));
  // A result may be recorded as BF16; a cast changes the encoding.
  const TensorId half = b.Convert(b.Input(F32({4})), Encoding::kF16);
  EXPECT_EQ(b.tensor(half).format.encoding, Encoding::kF16);
  EXPECT_EQ(b.tensor(b.RmsNorm(half, 1e-6f)).format.encoding, Encoding::kF16);
  ASSERT_TRUE(b.ok()) << b.error()->detail;
  EXPECT_TRUE(std::move(b).Finish().has_value());
}

TEST(IrTest, ViewsOfBlockLayoutsAreRowsOfWholeBlocks) {
  Builder b;
  const format::TensorFormat q8{
      .encoding = Encoding::kQ8_0, .layout = Layout::kGgmlBlocks, .shape = ShapeOf({64, 6, 4})};
  const TensorId w = b.Weight(q8, WeightRef{.role = 1, .expert_array = true});
  const auto nb = b.tensor(w).nb;  // a copy: the builder's tensors move as it grows
  EXPECT_EQ(nb[0], 34U);           // block_q8_0
  EXPECT_EQ(nb[1], 68U);
  // Expert 2 as a matrix.
  const TensorId e2 = b.View(w, ShapeOf({64, 6}), {nb[0], nb[1], nb[2], nb[2]}, 2 * nb[2]);
  EXPECT_EQ(b.tensor(e2).view_offset, 2 * nb[2]);
  EXPECT_TRUE(b.ok());
  // Past the root.
  b.View(w, ShapeOf({64, 6}), {nb[0], nb[1], nb[2], nb[2]}, 4 * nb[2]);
  EXPECT_EQ(ErrorOf(b), GraphError::kBounds);
}

TEST(IrTest, BlockViewsUsePhysicalAddressUnitsAndRespectRootBounds) {
  const format::TensorFormat f{
      .encoding = Encoding::kNvfp4, .layout = Layout::kGgmlNvfp4Blocks, .shape = ShapeOf({128, 3})};
  EXPECT_EQ(UnitBytes(f), 36U);
  EXPECT_EQ(UnitElements(f), 64U);
  EXPECT_EQ(NaturalStrides(f), (std::array<std::uint64_t, 4>{36, 72, 216, 216}));
  Builder b;
  const auto root = b.Weight(f, WeightRef{.role = 1});
  ASSERT_TRUE(b.ok());
  EXPECT_TRUE(IsContiguous(b.tensor(root)));
  const auto nb = b.tensor(root).nb;
  const auto column = b.View(root, ShapeOf({64, 3}), nb, 36);
  ASSERT_TRUE(b.ok()) << b.error()->detail;
  EXPECT_EQ(b.tensor(column).view_offset, 36U);
  EXPECT_FALSE(IsContiguous(b.tensor(column)));
  // The next block would reach into allocation padding, past logical data.
  b.View(root, ShapeOf({64, 3}), nb, 72);
  EXPECT_EQ(ErrorOf(b), GraphError::kBounds);
  auto scaled = f;
  scaled.params.tensor_scale = true;
  EXPECT_EQ(UnitBytes(scaled), 0U);
  EXPECT_EQ(UnitElements(scaled), 0U);
  EXPECT_EQ(NaturalStrides(scaled), (std::array<std::uint64_t, 4>{}));
}

TEST(IrTest, ProportionalRopeValidatesActiveDimensionsAndScalingModes) {
  for (const std::uint32_t active : {0U, 2U, 8U, 3U, 10U}) {
    Builder b;
    const auto x = b.Input(F32({8, 2, 1}));
    b.Rope(x, b.Input(I32({1})), {}, {.mode = RopeMode::kNeox, .dims = 8, .rotated_dims = active});
    EXPECT_EQ(b.ok(), active <= 8 && active % 2 == 0) << active;
  }
  Builder b;
  const auto x = b.Input(F32({8, 2, 1}));
  b.Rope(x, b.Input(I32({1})), {},
         {.mode = RopeMode::kNeox,
          .dims = 8,
          .original_context = 8192,
          .ext_factor = 1.0F,
          .rotated_dims = 4});
  EXPECT_FALSE(b.ok());
}

TEST(IrTest, Llama3RopeRejectsAmbiguousScalingAndNonPositionModes) {
  const RopeParams valid{.mode = RopeMode::kNeox,
                         .llama3 = true,
                         .dims = 8,
                         .original_context = 8192,
                         .scale = 0.125F,
                         .beta_fast = 4.0F,
                         .beta_slow = 1.0F};
  for (unsigned mutation = 0; mutation < 7; ++mutation) {
    Builder b;
    auto p = valid;
    if (mutation == 1) p.original_context = 0;
    if (mutation == 2) p.scale = 1.0F;
    if (mutation == 3) p.beta_slow = 0.0F;
    if (mutation == 4) p.beta_fast = p.beta_slow * 0.5F;
    if (mutation == 5) p.ext_factor = 1.0F;
    if (mutation == 6) {
      p.llama3 = false;
      p.ext_factor = -1.0F;
    }
    const auto x = b.Input(F32({8, 2, 3}));
    b.Rope(x, b.Input(I32({3})), {}, p);
    EXPECT_EQ(b.ok(), mutation == 0) << mutation;
    if (mutation != 0) EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
  // Equal factors (Llama 4 Scout's rope_scaling: both 1) are HF's step with
  // no smoothing band, not an ambiguity.
  Builder b;
  auto p = valid;
  p.beta_fast = p.beta_slow;
  b.Rope(b.Input(F32({8, 2, 3})), b.Input(I32({3})), {}, p);
  EXPECT_TRUE(b.ok());
}

TEST(IrTest, RefusesWhatOpSetV1DoesNotDefine) {
  {
    Builder b;
    b.MatMul(b.Input(F32({8, 4})), b.Input(F32({6, 3})));
    EXPECT_EQ(ErrorOf(b), GraphError::kShape);
    EXPECT_NE(b.error()->detail.find("mul_mat"), std::string::npos) << b.error()->detail;
  }
  {
    Builder b;
    b.MatMul(b.Input(I32({8, 4})), b.Input(F32({8, 3})));
    EXPECT_EQ(ErrorOf(b), GraphError::kFormat);
  }
  {
    Builder b;
    const TensorId x = b.Input(F32({8, 2, 3}));
    b.Rope(x, b.Input(I32({3})), {}, RopeParams{.dims = 3});
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
  {
    Builder b;
    const TensorId x = b.Input(F32({8, 2, 3}));
    b.Rope(x, b.Input(I32({4})), {}, RopeParams{.dims = 8});
    EXPECT_EQ(ErrorOf(b), GraphError::kShape);
  }
  {
    // A reserved parameter byte set.
    Builder b;
    const TensorId x = b.Input(F32({8}));
    GluParams p{};
    p.reserved = 1;
    b.Glu(x, {}, p);
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
  {
    // Sinks the parameters do not announce, and ALiBi without a mask.
    Builder b;
    const TensorId q = b.Input(F32({8, 2, 2}));
    const TensorId k = b.Input(F32({8, 4, 1}));
    b.Attention(q, k, k, {}, {}, AttnParams{.max_bias = 8.0f});
    EXPECT_EQ(ErrorOf(b), GraphError::kArity);
  }
  {
    // A sparse bound without the mask, and the sparse gather without one.
    Builder b;
    const TensorId q = b.Input(F32({8, 2, 2}));
    const TensorId k = b.Input(F32({8, 4, 1}));
    b.Attention(q, k, k, {}, {}, AttnParams{.n_kv_max = 2});
    EXPECT_EQ(ErrorOf(b), GraphError::kArity);
    Builder c;
    const TensorId q2 = c.Input(F32({8, 2, 2}));
    const TensorId k2 = c.Input(F32({8, 4, 1}));
    c.Attention(q2, k2, k2, c.Input(F32({4, 2})), {}, AttnParams{.sparse_any = true});
    EXPECT_EQ(ErrorOf(c), GraphError::kParams);
  }
  {
    // A Hadamard hint on a matrix that is not square, and an unknown
    // accumulation.
    Builder b;
    b.MatMul(b.Input(F32({8, 4})), b.Input(F32({8, 3})),
             ProductParams{.hint = ProductHint::kHadamard});
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
    Builder c;
    ParamBytes raw{};
    raw[0] = std::byte{2};
    c.Emit(Primitive(Op::kMatMul), raw, std::array{c.Input(F32({8, 4})), c.Input(F32({8, 3}))});
    EXPECT_EQ(ErrorOf(c), GraphError::kParams);
  }
  {
    // A routing scale of 0: an unset scale is written 1.
    Builder b;
    b.Route(b.Input(F32({8, 2})), {}, {}, {}, RouteParams{.experts = 8, .used = 2, .scale = 0.0f});
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
  {
    // The MoE combine's expert scales [E] where its optional shared gate
    // [1, T] goes: E divides the width, so a product would broadcast.
    Builder b;
    const TensorId down = b.Input(F32({8, 2, 3}));
    const TensorId ids = b.Input(I32({2, 3}));
    const TensorId weights = b.Input(F32({2, 3}));
    const TensorId shared = b.Input(F32({8, 3}));
    b.Fused(FusedKind::kMoeCombine, std::array{down, ids, weights, shared, b.Input(F32({4}))});
    EXPECT_EQ(ErrorOf(b), GraphError::kShape);
  }
  {
    // A source another builder made.
    Builder other;
    const TensorId foreign = other.Input(F32({4}));
    Builder b;
    b.Unary(TensorId{foreign.v + 5}, UnaryFn::kExp);
    EXPECT_EQ(ErrorOf(b), GraphError::kCycle);
  }
  {
    // A route kind's sources.
    Builder b;
    b.Route(b.Input(F32({8, 2})), {}, {}, {},
            RouteParams{.kind = RouteKind::kSqrtSoftplusBias, .experts = 8, .used = 2});
    EXPECT_EQ(ErrorOf(b), GraphError::kArity);
  }
  {
    // Reshaping a strided view.
    Builder b;
    const TensorId t = b.Transpose(b.Input(F32({4, 3})));
    b.Reshape(t, ShapeOf({12}));
    EXPECT_EQ(ErrorOf(b), GraphError::kShape);
  }
  {
    // A view of a format stored in parts.
    Builder b;
    const format::TensorFormat split{
        .encoding = Encoding::kMxfp8, .layout = Layout::kSplit, .shape = ShapeOf({64, 4})};
    const TensorId w = b.Weight(split, WeightRef{.role = 1});
    b.View(w, ShapeOf({64, 2}), {1, 64, 128, 128}, 0);
    EXPECT_EQ(ErrorOf(b), GraphError::kFormat);
  }
}

TEST(IrTest, VerifyRefusesBindingsAndSegments) {
  {
    Builder b;
    b.Weight(F32({4}), WeightRef{.role = 3});
    b.Weight(F32({4}), WeightRef{.role = 3});
    const auto g = std::move(b).Finish();
    ASSERT_FALSE(g.has_value());
    EXPECT_EQ(g.error().error, GraphError::kBinding);
    EXPECT_EQ(g.error().node, 1U);
  }
  {
    // A per-owner node reads only its owner's state.
    Builder b;
    const TensorId s0 = b.State(F32({4, 8}), StateRef{.tensor = 0, .segment = 0});
    const TensorId s1 = b.State(F32({4, 8}), StateRef{.tensor = 0, .segment = 1});
    b.SetOwner(0);
    b.Add(s0, s0);
    b.Add(s0, s1);
    const auto g = std::move(b).Finish();
    ASSERT_FALSE(g.has_value());
    EXPECT_EQ(g.error().error, GraphError::kBinding);
    EXPECT_EQ(g.error().node, 3U);
  }
  {
    Builder b;
    const TensorId s0 = b.State(F32({4, 8}), StateRef{.tensor = 0, .segment = 2});
    const TensorId joined = b.Input(F32({4, 8}));
    b.SetOwner(2);
    const TensorId y = b.Scale(s0, 2.0f);
    EXPECT_EQ(b.tensor(y).segment, 2);
    // Its weights, and views of joined rows, stay joined.
    const TensorId w = b.Weight(F32({4}), WeightRef{.role = 1});
    const TensorId rows = b.View(joined, ShapeOf({4, 2}), {4, 16, 32, 32}, 0);
    EXPECT_EQ(b.tensor(rows).segment, kJoinedSegment);
    EXPECT_EQ(b.tensor(b.Mul(rows, w)).segment, 2);
    b.SetJoined();
    EXPECT_EQ(b.tensor(b.Add(y, y)).segment, kJoinedSegment);
    EXPECT_TRUE(std::move(b).Finish().has_value());
  }
}

TEST(IrTest, ExactSelectionAndMaskVerifyTheirSeparateTypedContracts) {
  Builder b;
  const auto scores = b.Input(F32({5, 3}));
  const auto counts = b.Input(I32({3}));
  const auto ids = b.VisibleTopK(scores, counts, 8);
  const auto raw = b.Input(Dense(Encoding::kF16, ShapeOf({2, 3})));
  const auto mask = b.SelectedMask(raw, ids, {.raw_cells = 4, .cells = 5});
  EXPECT_EQ(b.tensor(ids).shape().ne, ShapeOf({8, 3}).ne);
  EXPECT_EQ(b.tensor(mask).shape().ne, ShapeOf({9, 3}).ne);
  EXPECT_EQ(b.tensor(mask).format.encoding, Encoding::kF16);
  b.Output(mask);
  ASSERT_TRUE(std::move(b).Finish());
  for (int bad = 0; bad < 6; ++bad) {
    Builder x;
    const auto a = x.Input(Dense(bad == 0 ? Encoding::kF16 : Encoding::kF32, ShapeOf({5, 3})));
    const auto c =
        x.Input(Dense(bad == 1 ? Encoding::kI64 : Encoding::kI32, ShapeOf({bad == 2 ? 2U : 3U})));
    const auto selected = x.VisibleTopK(a, c, bad == 3 ? 0U : 8U);
    const auto r = x.Input(Dense(bad == 4 ? Encoding::kF32 : Encoding::kF16, ShapeOf({2, 3})));
    x.SelectedMask(r, selected, {.raw_cells = bad == 5 ? 1U : 4U, .cells = 5});
    EXPECT_FALSE(std::move(x).Finish()) << bad;
  }
}

TEST(IrTest, RoundedIndexScoreAndPrefixOverwriteHaveStrictTypedContracts) {
  Builder b;
  const auto q = b.Input(F32({128, 64, 3}));
  const auto k = b.Input(Dense(Encoding::kF16, ShapeOf({128, 1, 5})));
  const auto w = b.Input(F32({64, 3}));
  const auto counts = b.Input(I32({3}));
  const auto score = b.RoundedIndexScore(q, k, w, counts);
  const auto copied = b.PrefixOverwrite(score, counts, {.fill_bits = 0x7fa01234});
  EXPECT_EQ(b.tensor(score).shape().ne, ShapeOf({5, 3}).ne);
  EXPECT_EQ(b.tensor(copied).format.encoding, Encoding::kF32);
  b.Output(copied);
  ASSERT_TRUE(std::move(b).Finish());
  EXPECT_TRUE(HasDecomposition(Primitive(Op::kRoundedIndexScore)));
  EXPECT_FALSE(HasDecomposition(Primitive(Op::kPrefixOverwrite)));
  for (int bad = 0; bad < 10; ++bad) {
    Builder x;
    const auto query = x.Input(
        Dense(bad == 0 ? Encoding::kF16 : Encoding::kF32,
              ShapeOf({bad == 1 ? 127U : 128U, bad == 2 ? 63U : 64U, 3, bad == 7 ? 2U : 1U})));
    const auto keys =
        x.Input(Dense(bad == 3 ? Encoding::kF32 : Encoding::kF16, ShapeOf({128, 1, 5})));
    const auto weights = x.Input(F32({bad == 4 ? 63U : 64U, 3}));
    const auto n =
        x.Input(Dense(bad == 5 ? Encoding::kI64 : Encoding::kI32, ShapeOf({bad == 6 ? 2U : 3U})));
    RoundedIndexScoreParams params;
    if (bad == 8) params.query = static_cast<QueryRounding>(2);
    if (bad == 9) params.reserved[0] = 1;
    x.RoundedIndexScore(query, keys, weights, n, params);
    EXPECT_FALSE(std::move(x).Finish()) << bad;
  }
  for (int bad = 0; bad < 4; ++bad) {
    Builder x;
    const auto values = x.Input(
        Dense(bad == 0 ? Encoding::kF16 : Encoding::kF32, ShapeOf({5, 3, bad == 3 ? 2U : 1U})));
    const auto n =
        x.Input(Dense(bad == 1 ? Encoding::kI64 : Encoding::kI32, ShapeOf({bad == 2 ? 2U : 3U})));
    x.PrefixOverwrite(values, n, {.fill_bits = 0xff800000});
    EXPECT_FALSE(std::move(x).Finish()) << bad;
  }
}

TEST(IrTest, SelectRequiresIntegerPredicateAndExactBranchEncodingsAndBroadcasts) {
  for (unsigned bad = 0; bad < 4; ++bad) {
    Builder b;
    const auto condition = b.Input(
        Dense(bad == 1 ? Encoding::kF32 : Encoding::kI32, ShapeOf({1, bad == 2 ? 3U : 2U})));
    const auto yes = b.Input(Dense(Encoding::kF16, ShapeOf({4, 2})));
    const auto no = b.Input(Dense(bad == 3 ? Encoding::kF32 : Encoding::kF16, ShapeOf({1})));
    b.Output(b.Select(condition, yes, no));
    EXPECT_EQ(std::move(b).Finish().has_value(), bad == 0);
  }
  EXPECT_FALSE(HasDecomposition(Primitive(Op::kSelect)));
}

// Inkling 2's learned relative-position logits (slice INK-3): table F32
// [E, H, R], query positions I32 [R], cell positions I32 [C] into F32
// [C, R, H], explicit attention scores' layout.
TEST(IrTest, RelativeBiasHasAStrictTypedContract) {
  const OpTraits* traits = Traits(Primitive(Op::kRelativeBias));
  ASSERT_NE(traits, nullptr);
  EXPECT_EQ(traits->name, "relative_bias");
  EXPECT_EQ(traits->param_bytes, 0U);
  EXPECT_EQ(traits->required_sources, 3);
  EXPECT_EQ(traits->max_sources, 3);
  EXPECT_FALSE(HasDecomposition(Primitive(Op::kRelativeBias)));
  Builder b;
  const auto table = b.Input(F32({16, 4, 3}));
  const auto q_pos = b.Input(I32({3}));
  const auto cell_pos = b.Input(I32({7}));
  const auto bias = b.RelativeBias(table, q_pos, cell_pos);
  EXPECT_EQ(b.tensor(bias).shape().ne, ShapeOf({7, 3, 4}).ne);
  EXPECT_EQ(b.tensor(bias).format.encoding, Encoding::kF32);
  b.Output(bias);
  ASSERT_TRUE(std::move(b).Finish());
  // A wrong encoding or shape of each source is refused.
  for (int bad = 0; bad < 9; ++bad) {
    Builder x;
    const auto t = x.Input(Dense(bad == 0   ? Encoding::kF16
                                 : bad == 1 ? Encoding::kBF16
                                            : Encoding::kF32,
                                 ShapeOf({16, 4, 3, bad == 2 ? 2U : 1U})));
    const auto q =
        x.Input(Dense(bad == 3 ? Encoding::kI64 : Encoding::kI32, bad == 4   ? ShapeOf({2})
                                                                  : bad == 5 ? ShapeOf({3, 2})
                                                                             : ShapeOf({3})));
    const auto c = x.Input(Dense(bad == 6   ? Encoding::kF32
                                 : bad == 7 ? Encoding::kI64
                                            : Encoding::kI32,
                                 bad == 8 ? ShapeOf({7, 2}) : ShapeOf({7})));
    x.RelativeBias(t, q, c);
    EXPECT_FALSE(std::move(x).Finish()) << bad;
  }
  // The natural log is a unary function like the others.
  Builder u;
  const auto positions = u.Input(F32({5}));
  const auto log = u.Unary(positions, UnaryFn::kLog);
  EXPECT_EQ(u.tensor(log).shape().ne, ShapeOf({5}).ne);
  u.Output(log);
  ASSERT_TRUE(std::move(u).Finish());
  EXPECT_EQ(kLastUnaryFn, UnaryFn::kLog);
}

TEST(IrTest, FwhtHasAStrictTypedContract) {
  const OpTraits* traits = Traits(Primitive(Op::kFwht));
  ASSERT_NE(traits, nullptr);
  EXPECT_EQ(traits->name, "fwht");
  EXPECT_EQ(traits->param_bytes, sizeof(FwhtParams));
  EXPECT_EQ(traits->required_sources, 1);
  EXPECT_EQ(traits->max_sources, 2);
  EXPECT_FALSE(HasDecomposition(Primitive(Op::kFwht)));

  Builder b;
  const auto x = b.Input(F32({16, 3}));
  const auto s = b.Input(F32({16}));
  const auto y = b.Fwht(x, s, {.block_size = 8, .signs_after = false});
  EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({16, 3}).ne);
  EXPECT_EQ(b.tensor(y).format.encoding, Encoding::kF32);
  b.Output(y);
  ASSERT_TRUE(std::move(b).Finish());

  // Non-power-of-two block_size, non-divisible width, and mismatched signs are refused.
  {
    Builder bad;
    bad.Fwht(bad.Input(F32({12, 2})), TensorId{}, {.block_size = 6});
    EXPECT_FALSE(std::move(bad).Finish());
  }
  {
    Builder bad;
    bad.Fwht(bad.Input(F32({12, 2})), TensorId{}, {.block_size = 8});
    EXPECT_FALSE(std::move(bad).Finish());
  }
  {
    Builder bad;
    bad.Fwht(bad.Input(F32({16, 2})), bad.Input(F32({8})), {.block_size = 8});
    EXPECT_FALSE(std::move(bad).Finish());
  }
}

TEST(IrTest, PrefixOverwriteLiteralBitsArePartOfItsDigest) {
  const auto make = [](std::uint32_t fill) {
    Builder b;
    const auto values = b.Input(F32({5, 3}));
    const auto counts = b.Input(I32({3}));
    b.Output(b.PrefixOverwrite(values, counts, {.fill_bits = fill}));
    return std::move(b).Finish();
  };
  const auto zero = make(0);
  const auto negative_zero = make(0x80000000);
  const auto nan1 = make(0x7fa00001);
  const auto nan2 = make(0x7fa00002);
  ASSERT_TRUE(zero);
  ASSERT_TRUE(negative_zero);
  ASSERT_TRUE(nan1);
  ASSERT_TRUE(nan2);
  EXPECT_NE(zero->Digest(), negative_zero->Digest());
  EXPECT_NE(nan1->Digest(), nan2->Digest());
}

TEST(IrTest, TraitTableCoversEveryKeyAndPreservesNames) {
  EXPECT_EQ(PrimitiveTraits().size(), kOpCount);
  EXPECT_EQ(FusedTraits().size(), kFusedKindCount);
  for (const auto& traits : PrimitiveTraits()) {
    SCOPED_TRACE(traits.name);
    EXPECT_EQ(OpName(traits.key.op), traits.name);
    EXPECT_LE(traits.required_sources, traits.max_sources);
    EXPECT_LE(traits.max_sources, kMaxSources);
    EXPECT_LE(traits.param_bytes, kMaxParamBytes);
    EXPECT_EQ(HasDecomposition(traits.key), traits.decomposition);
    if (traits.key.op != Op::kFused) EXPECT_EQ(Traits(traits.key), &traits);
  }
  for (const auto& traits : FusedTraits()) {
    SCOPED_TRACE(traits.name);
    EXPECT_EQ(FusedKindName(traits.key.fused), traits.name);
    EXPECT_EQ(Traits(traits.key), &traits);
    EXPECT_LE(traits.required_sources, traits.max_sources);
    EXPECT_LE(traits.max_sources, kMaxSources);
    EXPECT_LE(traits.param_bytes, kMaxParamBytes);
    EXPECT_EQ(HasDecomposition(traits.key), traits.decomposition);
  }
  EXPECT_EQ(Traits(Primitive(static_cast<Op>(kOpCount))), nullptr);
  EXPECT_EQ(Traits(Fused(static_cast<FusedKind>(kFusedKindCount))), nullptr);
  EXPECT_EQ(Traits({.op = Op::kAdd, .fused = FusedKind::kRmsNormMul}), nullptr);
  EXPECT_EQ(OpName(Op::kFused), "fused");
  EXPECT_EQ(FusedKindName(FusedKind::kNone), "none");
}

TEST(IrTest, DeclaredNonDecompositionsRefuseRatherThanDispatchingAnotherHandler) {
  const auto check = [](OpKey key) {
    EXPECT_FALSE(HasDecomposition(key));
    Builder b;
    EXPECT_EQ(Decompose(b, key, {}, {}, {}).n, 0);
    ASSERT_FALSE(b.ok());
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
    EXPECT_NE(b.error()->detail.find("has no decomposition"), std::string::npos);
  };
  for (const auto& traits : PrimitiveTraits())
    if (!traits.decomposition) check(traits.key);
  for (const auto& traits : FusedTraits())
    if (!traits.decomposition) check(traits.key);
  check(Primitive(static_cast<Op>(kOpCount)));
  check(Fused(static_cast<FusedKind>(kFusedKindCount)));
  check({.op = Op::kAdd, .fused = FusedKind::kRmsNormMul});
}

TEST(IrTest, EveryDescriptorChecksParameterTailBeforeItsHandler) {
  TensorDesc source;
  source.format = F32({4, 2});
  source.nb = NaturalStrides(source.format);
  const std::array tensors{source};
  const auto check = [&](const OpTraits& traits) {
    if (traits.key.op == Op::kInput || traits.key.op == Op::kWeight ||
        traits.key.op == Op::kState || traits.param_bytes == kMaxParamBytes)
      return;  // Leaves use their separate input/constant metadata contract.
    SCOPED_TRACE(traits.name);
    std::vector<TensorId> sources(traits.required_sources, TensorId{0});
    ParamBytes params{};
    params[traits.param_bytes] = std::byte{1};
    auto result = Infer(traits.key, params, sources, tensors, {});
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().error, GraphError::kParams);
    EXPECT_NE(result.error().detail.find("set past"), std::string::npos);
  };
  for (const auto& traits : PrimitiveTraits()) check(traits);
  for (const auto& traits : FusedTraits()) check(traits);
}

TEST(IrTest, FusedDescriptorValidatorsRunBeforeDecompositionReadsParameters) {
  // Independent expectations from the parameter layouts, including every kind
  // whose fused descriptor performs a flag/reserved-byte check. The sources are
  // deliberately not valid for the decompositions: the named byte check must
  // win before an unrelated shape error or a read of a noncanonical bool.
  struct Probe {
    FusedKind kind;
    std::size_t offset;
    bool flag;
  };
  constexpr Probe probes[] = {
      {FusedKind::kRopeStore, 1, true},
      {FusedKind::kInverseRopeGroupedMatMul, 1, true},
      {FusedKind::kRmsNormMulRope, 5, true},
      {FusedKind::kMeanPoolNormRopeStore, 9, true},
      {FusedKind::kStateBankAttention, 16, true},
      {FusedKind::kSoftmaxPoolCompress, 4, true},
      {FusedKind::kHcFold, 4, true},
      {FusedKind::kGdnStep, 0, true},
      {FusedKind::kScaledUnary, 5, false},
      {FusedKind::kGroupedMatMul, 2, false},
      {FusedKind::kHcCombine, 2, false},
      {FusedKind::kMatMulGlu, 1, true},
      {FusedKind::kMoeGlu, 1, true},
      {FusedKind::kMoeExperts, 1, true},
      {FusedKind::kMatMulIdGlu, 1, true},
      {FusedKind::kRoutedExperts, 1, true},
      {FusedKind::kMoeRouter, 1, true},
      {FusedKind::kOwnerAttention, 18, true},
      {FusedKind::kBlockSparseAttention, 19, true},
      {FusedKind::kSpatialChannelNorm, 8, true},
      {FusedKind::kRmsNormMulRopeSections, 10, false},
      {FusedKind::kRopeTable, 10, false},
  };
  TensorDesc source;
  source.format = F32({4, 2});
  source.nb = NaturalStrides(source.format);
  const std::array tensors{source};
  for (const auto& probe : probes) {
    SCOPED_TRACE(FusedKindName(probe.kind));
    const auto key = Fused(probe.kind);
    std::vector<TensorId> sources(Traits(key)->required_sources, TensorId{0});
    ParamBytes params{};
    params[probe.offset] = probe.flag ? std::byte{2} : std::byte{1};
    auto result = Infer(key, params, sources, tensors, {});
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().error, GraphError::kParams);
    EXPECT_NE(result.error().detail.find(probe.flag ? "flag at byte" : "reserved parameter byte"),
              std::string::npos)
        << result.error().detail;
  }
}

TEST(IrTest, FusedArityKeepsOptionalHolesAndConditionalStores) {
  for (const bool missing_norm : {false, true}) {
    Builder b;
    const auto x = b.Input(F32({4, 2, 3}));
    const auto norm = missing_norm ? TensorId{} : b.Input(F32({8}));
    const auto out = b.Input(F32({4, 3}));
    const auto logits = b.Input(F32({2, 3}));
    const auto made = b.Fused(FusedKind::kHcPrep, std::array{x, norm, TensorId{}, out, logits},
                              HcNormPostParams{.eps = 1e-6F, .streams = 2});
    if (missing_norm) {
      EXPECT_EQ(ErrorOf(b), GraphError::kArity);
    } else {
      ASSERT_TRUE(b.ok()) << b.error()->detail;
      EXPECT_EQ(made.n, 2);
      EXPECT_TRUE(std::move(b).Finish());
    }
  }
  for (const bool write : {false, true}) {
    for (const bool missing_slot : {false, true}) {
      Builder b;
      const auto q = b.Input(F32({4, 1, 1}));
      const auto k = b.Input(F32({4, 1, 1}));
      const auto v = b.Input(F32({4, 2, 1}));
      const auto g = b.Input(F32({1, 2, 1}));
      const auto beta = b.Input(F32({1, 2, 1}));
      const auto state = b.State(F32({32, 1}), StateRef{.tensor = 0});
      const auto slot = missing_slot ? TensorId{} : b.Input(I32({1}));
      const std::array sources{q, k, v, g, beta, state, slot};
      const auto made = b.Fused(FusedKind::kGdnStep, std::span(sources).first(write ? 7U : 6U),
                                GdnStepParams{.write = write});
      if (write && missing_slot) {
        EXPECT_EQ(ErrorOf(b), GraphError::kArity);
      } else {
        ASSERT_TRUE(b.ok()) << b.error()->detail;
        EXPECT_EQ(made.n, write ? 2 : 1);
        EXPECT_TRUE(std::move(b).Finish());
      }
    }
  }
}

// The owner cohorts' kinds (kGdnOwnersConv, kGdnOwnersStep): each owner's
// history or state a source written in place regardless of the outputs,
// the joined output's shape, the owner count its sources', and their
// decompositions (each owner's per-owner chain) expand fully.
TEST(IrTest, GdnOwnerCohortsInferValidateAndWriteEveryOwnersState) {
  const auto* conv_traits = Traits(Fused(FusedKind::kGdnOwnersConv));
  const auto* step_traits = Traits(Fused(FusedKind::kGdnOwnersStep));
  ASSERT_NE(conv_traits, nullptr);
  ASSERT_NE(step_traits, nullptr);
  EXPECT_EQ(conv_traits->written_sources, 0x7F8U);
  EXPECT_EQ(step_traits->written_sources, 0x7F0U);
  EXPECT_EQ(conv_traits->max_sources, 11U);
  EXPECT_EQ(step_traits->max_sources, 11U);
  // Three owners of two rows; heads of 2, one key head, two value heads.
  constexpr std::uint64_t kOwners = 3, kN = 2, kC = 8, kHv = 2;
  const GdnOwnersConvParams conv_p{
      .conv = {.eps = 1e-6F, .scale = 0.5F, .qk_channels = 4, .head = 2}, .owners = kOwners};
  for (const bool grouped : {false, true}) {
    Builder b;
    const auto rows = b.Input(F32({kC, kOwners * kN}));
    const auto w = b.Input(F32({4, kC}));
    const auto slot = b.Input(I32({1}));
    std::vector<TensorId> conv_src{rows, w, slot};
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      conv_src.push_back(b.State(F32({3 * kC, 1}),
                                 StateRef{.tensor = 0, .segment = static_cast<std::uint8_t>(o)}));
    }
    const auto conv = b.Fused(FusedKind::kGdnOwnersConv, conv_src, conv_p);
    ASSERT_TRUE(b.ok()) << b.error()->detail;
    ASSERT_EQ(conv.n, 1);
    EXPECT_EQ(b.tensor(conv[0]).shape().ne, ShapeOf({kC, kOwners * kN}).ne);
    const auto g = b.Input(F32({1, kHv, kOwners * kN, 1}));
    const auto beta = b.Input(F32({1, kHv, kOwners * kN, 1}));
    std::vector<TensorId> step_src{conv[0], g, beta, slot};
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      step_src.push_back(b.State(F32({2 * 2 * kHv, 1}),
                                 StateRef{.tensor = 1, .segment = static_cast<std::uint8_t>(o)}));
    }
    const auto attn = b.Fused(
        FusedKind::kGdnOwnersStep, step_src,
        GdnOwnersStepParams{.owners = kOwners, .k_heads = 1, .head = 2, .grouped = grouped});
    ASSERT_TRUE(b.ok()) << b.error()->detail;
    ASSERT_EQ(attn.n, 1);
    EXPECT_EQ(b.tensor(attn[0]).shape().ne, ShapeOf({2, kHv, kOwners * kN, 1}).ne);
    b.Output(attn[0]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;
    std::vector<std::size_t> conv_writes, step_writes;
    for (const Node& n : graph->nodes()) {
      if (n.key == Fused(FusedKind::kGdnOwnersConv))
        ForEachWrittenSource(n, [&](std::size_t s) { conv_writes.push_back(s); });
      if (n.key == Fused(FusedKind::kGdnOwnersStep))
        ForEachWrittenSource(n, [&](std::size_t s) { step_writes.push_back(s); });
    }
    EXPECT_EQ(conv_writes, (std::vector<std::size_t>{3, 4, 5}));
    EXPECT_EQ(step_writes, (std::vector<std::size_t>{4, 5, 6}));
    auto expanded = Expand(*graph, true);
    ASSERT_TRUE(expanded.has_value()) << expanded.error().detail;
    std::size_t stores = 0;
    for (const Node& n : expanded->nodes()) {
      EXPECT_FALSE(HasDecomposition(n.key)) << OpKeyName(n.key);
      stores += n.key == Primitive(Op::kCacheStore) ? 1U : 0U;
    }
    EXPECT_EQ(stores, 2 * kOwners);  // each owner's history and state
  }
  // Refused: an owner count other than its sources', a non-canonical flag,
  // reserved bytes, a non-positive eps.
  const auto refused = [](auto params, FusedKind kind, std::size_t owners, std::size_t fixed,
                          GraphError want) {
    Builder b;
    std::vector<TensorId> src;
    for (std::size_t i = 0; i < fixed; ++i) src.push_back(b.Input(F32({8, 2})));
    for (std::size_t o = 0; o < owners; ++o)
      src.push_back(
          b.State(F32({24, 1}), StateRef{.tensor = 0, .segment = static_cast<std::uint8_t>(o)}));
    b.Fused(kind, src, params);
    EXPECT_EQ(ErrorOf(b), want);
  };
  refused(GdnOwnersConvParams{.conv = conv_p.conv, .owners = 2}, FusedKind::kGdnOwnersConv, 3, 3,
          GraphError::kArity);
  refused(GdnOwnersConvParams{.conv = {.eps = 0.0F, .qk_channels = 4, .head = 2}, .owners = 3},
          FusedKind::kGdnOwnersConv, 3, 3, GraphError::kParams);
  refused(GdnOwnersStepParams{.owners = 2, .k_heads = 1, .head = 2}, FusedKind::kGdnOwnersStep, 3,
          4, GraphError::kArity);
  GdnOwnersStepParams flag{.owners = 3, .k_heads = 1, .head = 2};
  std::memset(reinterpret_cast<char*>(&flag) + 12, 2, 1);
  refused(flag, FusedKind::kGdnOwnersStep, 3, 4, GraphError::kParams);
  GdnOwnersStepParams reserved{.owners = 3, .k_heads = 1, .head = 2};
  reserved.reserved[1] = 1;
  refused(reserved, FusedKind::kGdnOwnersStep, 3, 4, GraphError::kParams);
  refused(GdnOwnersStepParams{.owners = 3, .k_heads = 0, .head = 2}, FusedKind::kGdnOwnersStep, 3,
          4, GraphError::kParams);
}

TEST(IrTest, TraitWritesFollowPresentOutputsAndIgnoreStructuralViews) {
  Node node{.key = Fused(FusedKind::kGdnStep), .nsrc = 7, .nout = 1};
  for (std::size_t i = 0; i < node.nsrc; ++i) node.src[i] = TensorId{static_cast<std::uint32_t>(i)};
  std::vector<std::size_t> writes;
  const auto collect = [&](std::size_t source) { writes.push_back(source); };
  ForEachWrittenSource(node, collect);
  EXPECT_TRUE(writes.empty());
  node.nout = 2;
  ForEachWrittenSource(node, collect);
  EXPECT_EQ(writes, (std::vector<std::size_t>{5}));
  writes.clear();
  node.key = Primitive(Op::kCacheStore);
  ForEachWrittenSource(node, collect);
  EXPECT_EQ(writes, (std::vector<std::size_t>{0}));
  writes.clear();
  node.key = Primitive(Op::kView);
  ForEachWrittenSource(node, collect);
  EXPECT_TRUE(writes.empty());
  node.key = Fused(FusedKind::kRopeStore);
  ForEachWrittenSource(node, collect);
  EXPECT_EQ(writes, (std::vector<std::size_t>{2}));
  writes.clear();
  node.key = Fused(FusedKind::kMeanPoolNormRopeStore);
  ForEachWrittenSource(node, collect);
  EXPECT_EQ(writes, (std::vector<std::size_t>{1}));
}

TEST(IrTest, VerifyAcceptsBackendIndependentExtents) {
  // RE-037: [n_kv, rows] F32 permuted puts its plane stride (2^31 bytes
  // here) in a dimension GGML takes as int.
  Builder b;
  const TensorId scores = b.Input(F32({65536, 8192}));
  const TensorId p = b.Permute(scores, {0, 2, 1, 3});
  EXPECT_EQ(b.tensor(p).nb[1], 65536ULL * 8192 * 4);
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value());

  // The same past the rank: a transpose's source's plane stride (GGML's
  // permute holds all four), and flash attention's mask plane at 262,144
  // cells and 4,096 rows (nb32 is int32).
  {
    Builder t;
    t.Transpose(t.Input(F32({65536, 8192})));
    auto r = std::move(t).Finish();
    ASSERT_TRUE(r.has_value());
  }
  {
    Builder a;
    const TensorId q = a.Input(F32({8, 4096}));
    const TensorId k = a.Input(F32({8, 262144}));
    const TensorId mask = a.Input(Dense(Encoding::kF16, ShapeOf({262144, 4096})));
    a.Attention(q, k, k, mask, {}, AttnParams{});
    auto r = std::move(a).Finish();
    ASSERT_TRUE(r.has_value());
  }

  Builder wide;
  wide.Input(F32({std::uint64_t{1} << 31}));
  auto w = std::move(wide).Finish();
  ASSERT_TRUE(w.has_value());

  // A large weight's stride past its rank is also valid.
  Builder ok;
  ok.Weight(Dense(Encoding::kBF16, ShapeOf({4096, 262144})), WeightRef{.role = 1});
  EXPECT_TRUE(std::move(ok).Finish().has_value());
}

base::Sha256Digest DigestOf(bool reorder, std::string_view prefix) {
  Builder b;
  BuildLayer(b, reorder, prefix);
  auto g = std::move(b).Finish();
  EXPECT_TRUE(g.has_value());
  return g ? g->Digest() : base::Sha256Digest{};
}

TEST(IrTest, DigestIsCanonical) {
  const base::Sha256Digest d = DigestOf(false, "");
  // Built again, with weights declared in another order, with other names.
  EXPECT_EQ(DigestOf(false, ""), d);
  EXPECT_EQ(DigestOf(true, ""), d);
  EXPECT_EQ(DigestOf(false, "renamed."), d);

  // Anything the step computes changes it: a parameter, a format, an
  // operand, the outputs.
  const auto variant = [](int which) {
    Builder b;
    const TensorId x = b.Input(F32({8, 2}));
    const TensorId w =
        b.Weight(F32({8, 4}), WeightRef{.role = which == 2 ? std::uint16_t{9} : std::uint16_t{1}});
    const TensorId y = b.MatMul(w, b.RmsNorm(x, which == 1 ? 1e-5f : 1e-6f));
    const TensorId z = which == 3 ? b.Scale(y, 2.0f) : b.Scale(y, 2.0f, which == 4 ? 1.0f : 0.0f);
    if (which != 5) {
      b.Output(z);
    }
    auto g = std::move(b).Finish();
    EXPECT_TRUE(g.has_value());
    return g->Digest();
  };
  const base::Sha256Digest base = variant(0);
  EXPECT_EQ(variant(3), base);  // the same node, written another way
  EXPECT_NE(variant(1), base);
  EXPECT_NE(variant(2), base);
  EXPECT_NE(variant(4), base);
  EXPECT_NE(variant(5), base);
}

TEST(IrTest, Fp8ScaledBlockGeometryEntersGraphDigest) {
  const auto digest = [](std::uint32_t rows, std::uint32_t cols) {
    format::TensorFormat f{.encoding = Encoding::kFp8Scaled,
                           .layout = Layout::kSplit,
                           .shape = {.ne = {8, 6, 1, 1}, .rank = 2}};
    f.params.block_rows = rows;
    f.params.block_cols = cols;
    Builder b;
    b.Weight(f, WeightRef{.role = 1});
    auto graph = std::move(b).Finish();
    EXPECT_TRUE(graph.has_value());
    return graph ? graph->Digest() : base::Sha256Digest{};
  };
  EXPECT_NE(digest(2, 4), digest(3, 4));
  EXPECT_NE(digest(2, 4), digest(2, 3));
}

TEST(IrTest, MlaFp8SplitEntersGraphDigest) {
  const auto digest = [](bool mla_fp8_split) {
    format::TensorFormat f{.encoding = Encoding::kF8E4M3,
                           .layout = Layout::kDense,
                           .shape = {.ne = {256, 2, 1, 1}, .rank = 2}};
    f.params.mla_fp8_split = mla_fp8_split;
    Builder b;
    const TensorId s = b.State(f, StateRef{.tensor = 0});
    b.Output(b.Convert(s, Encoding::kF16));
    auto graph = std::move(b).Finish();
    EXPECT_TRUE(graph.has_value());
    return graph ? graph->Digest() : base::Sha256Digest{};
  };
  EXPECT_NE(digest(false), digest(true));
}

TEST(IrTest, DigestHashesAccumulationAndHints) {
  // Production's per-node choices are part of the graph a lowering
  // reproduces: two graphs that differ only in them digest apart.
  const auto digest = [](const ProductParams& product, const AttnParams& attn) {
    Builder b;
    const TensorId x = b.Input(F32({8, 4}));
    const TensorId w = b.Weight(Dense(Encoding::kF16, ShapeOf({8, 8})), WeightRef{.role = 1});
    const TensorId y = b.MatMul(w, x, product);
    const TensorId q = b.Reshape(y, ShapeOf({8, 4, 1}));
    b.Output(b.Attention(q, q, q, b.Input(F32({4, 4})), {}, attn));
    auto g = std::move(b).Finish();
    EXPECT_TRUE(g.has_value()) << (g ? "" : g.error().detail);
    return g ? base::ToHex(g->Digest()) : std::string();
  };
  const std::string plain = digest({}, {});
  EXPECT_NE(digest({.accumulate = Accumulate::kF32}, {}), plain);
  EXPECT_NE(digest({.hint = ProductHint::kHadamard}, {}), plain);
  EXPECT_NE(digest({}, {.accumulate = Accumulate::kF32}), plain);
  EXPECT_NE(digest({}, {.n_kv_max = 2}), plain);
  EXPECT_NE(digest({}, {.sparse_any = true, .n_kv_max = 2}), digest({}, {.n_kv_max = 2}));
}

TEST(IrTest, DigestIsStableAcrossBuilds) {
  // The canonical form's bytes are part of plan keys: a change to them is
  // a reviewed change (bump the graph digest's version string).
  Builder b;
  const TensorId x = b.Input(F32({8, 2}), "x");
  const TensorId w = b.Weight(Dense(Encoding::kF16, ShapeOf({8, 4})), WeightRef{.role = 1});
  b.Output(b.Unary(b.MatMul(w, x), UnaryFn::kSilu));
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value());
  EXPECT_EQ(base::ToHex(g->Digest()), kGoldenDigest);
}

// Digests name operations by their trait names (op_traits.inc: "names are
// the identity; order is free"), so each name is one operation's.
TEST(IrTest, TraitNamesAreUniqueStableIdentities) {
  std::set<std::string_view> primitives;
  for (const auto& traits : PrimitiveTraits()) {
    SCOPED_TRACE(traits.name);
    EXPECT_FALSE(traits.name.empty());
    EXPECT_TRUE(primitives.insert(traits.name).second);
  }
  std::set<std::string_view> fused;
  for (const auto& traits : FusedTraits()) {
    SCOPED_TRACE(traits.name);
    EXPECT_FALSE(traits.name.empty());
    EXPECT_TRUE(fused.insert(traits.name).second);
  }
  // Every key's full name is its own, primitives and fused kinds together
  // (the kFused row is the fused kinds' op, named by each of them).
  std::set<std::string> keys;
  for (const auto& traits : PrimitiveTraits()) {
    if (traits.key.op != Op::kFused) {
      EXPECT_TRUE(keys.insert(OpKeyName(traits.key)).second);
    }
  }
  for (const auto& traits : FusedTraits()) EXPECT_TRUE(keys.insert(OpKeyName(traits.key)).second);
}

// The digest waits for its first use; a clone and a move carry it, a
// moved-from graph has none, and threads asking at once agree.
TEST(IrTest, DigestIsComputedOnceOnDemandAndSharedSafely) {
  const auto build = [] {
    Builder b;
    const TensorId x = b.Input(F32({8, 2}));
    const TensorId w = b.Weight(F32({8, 4}), WeightRef{.role = 1});
    b.Output(b.Scale(b.MatMul(w, x), 2.0f));
    return std::move(b).Finish();
  };
  auto g = build();
  ASSERT_TRUE(g.has_value());
  auto fresh = build();
  ASSERT_TRUE(fresh.has_value());
  std::array<base::Sha256Digest, 4> seen{};
  std::vector<std::thread> threads;
  for (std::size_t i = 0; i < seen.size(); ++i)
    threads.emplace_back([&, i] { seen[i] = fresh->Digest(); });
  for (auto& t : threads) t.join();
  const base::Sha256Digest d = g->Digest();
  for (const auto& s : seen) EXPECT_EQ(s, d);
  auto clone = g->Clone();
  ASSERT_TRUE(clone.has_value());
  EXPECT_EQ(clone->Digest(), d);
  Graph moved = std::move(*g);
  EXPECT_EQ(moved.Digest(), d);
  EXPECT_EQ(g->Digest(), base::Sha256Digest{});
}

// A view starts at a whole unit (an element, a block) and steps by whole
// units along every axis it has more than one of.
TEST(IrTest, ViewsAreAlignedToTheirUnits) {
  {
    Builder b;
    const TensorId root = b.Input(F32({8, 4}));
    b.View(root, ShapeOf({4, 2}), {4, 32, 64, 64}, 8);
    EXPECT_TRUE(b.ok());
    b.View(root, ShapeOf({4, 2}), {4, 32, 64, 64}, 2);
    EXPECT_EQ(ErrorOf(b), GraphError::kShape);
  }
  {
    Builder b;
    const TensorId root = b.Input(F32({8, 4}));
    b.View(root, ShapeOf({4, 2}), {4, 30, 64, 64}, 0);
    EXPECT_EQ(ErrorOf(b), GraphError::kShape);
  }
  {
    // A singleton axis's stride is never taken.
    Builder b;
    const TensorId root = b.Input(F32({8, 4}));
    b.View(root, ShapeOf({4, 2}), {4, 32, 3, 3}, 0);
    EXPECT_TRUE(b.ok()) << b.error()->detail;
  }
  {
    Builder b;
    const format::TensorFormat q8{
        .encoding = Encoding::kQ8_0, .layout = Layout::kGgmlBlocks, .shape = ShapeOf({64, 4})};
    const TensorId w = b.Weight(q8, WeightRef{.role = 1});
    b.View(w, ShapeOf({32, 4}), {34, 68, 272, 272}, 34);
    EXPECT_TRUE(b.ok()) << b.error()->detail;
    b.View(w, ShapeOf({32, 4}), {34, 68, 272, 272}, 17);  // mid-block
    EXPECT_EQ(ErrorOf(b), GraphError::kShape);
  }
}

// A fused node's inference sees a strided source as its expansion does
// (L3), and is remembered by what decides it, never by the node: two
// stores of one shape into two caches each view their own cache.
// Deliberately build a fresh graph each time: memoization carries shape facts,
// never tensor identities or a graph's storage. Full verification reuses the
// same query and must return the uncached shape/stride/alias results.
std::expected<Graph, VerifyError> MemoGraph(float eps) {
  Builder builder;
  const auto x = builder.Input(F32({8, 4}));
  const auto weight = builder.Weight(F32({8}), WeightRef{.role = 1});
  builder.Output(
      builder.Fused(FusedKind::kRmsNormMul, std::array{x, weight}, NormParams{.eps = eps})[0]);
  return std::move(builder).Finish();
}

TEST(IrTest, CompilerMemoHasAByteBudgetAndEvictsOnlyTheLeastRecentResult) {
  const auto budget = InferenceScope::WorkingSetBytes(1);
  ASSERT_TRUE(budget);
  InferenceScope scope(*budget);
  ASSERT_TRUE(MemoGraph(1e-6F));
  ASSERT_TRUE(MemoGraph(2e-6F));
  ASSERT_EQ(scope.stats().entries, 2U);
  const auto hits = scope.stats().hits;
  ASSERT_TRUE(MemoGraph(1e-6F));  // Make the first query most recent.
  EXPECT_EQ(scope.stats().hits, hits + 1);
  ASSERT_TRUE(MemoGraph(3e-6F));
  EXPECT_EQ(scope.stats().entries, 2U);
  EXPECT_EQ(scope.stats().evictions, 1U);
  ASSERT_TRUE(MemoGraph(1e-6F));
  EXPECT_EQ(scope.stats().hits, hits + 2);
  const auto misses = scope.stats().misses;
  ASSERT_TRUE(MemoGraph(2e-6F));  // The evicted query is recomputed.
  EXPECT_EQ(scope.stats().misses, misses + 1);
  EXPECT_LE(scope.stats().bytes, *budget);
  EXPECT_LE(scope.stats().peak_bytes, *budget);
}

TEST(IrTest, CompilerMemoScopesOwnTheirStorageAndRestoreTheirEnclosingCompiler) {
  const auto budget = InferenceScope::WorkingSetBytes(8);
  ASSERT_TRUE(budget);
  InferenceScope outer(*budget);
  auto reference = MemoGraph(1e-6F);
  ASSERT_TRUE(reference);
  EXPECT_EQ(outer.stats().misses, 1U);
  {
    InferenceScope inner(*budget);
    auto graph = MemoGraph(1e-6F);
    ASSERT_TRUE(graph);
    EXPECT_EQ(graph->Digest(), reference->Digest());
    EXPECT_EQ(inner.stats().misses, 1U);
    EXPECT_EQ(inner.stats().hits, 0U);
    EXPECT_TRUE(Verify(*graph));
    EXPECT_EQ(inner.stats().hits, 1U);
    EXPECT_EQ(outer.stats().hits, 0U);
    inner.Release();
    EXPECT_EQ(inner.stats().bytes, 0U);
    EXPECT_EQ(inner.stats().entries, 0U);
    EXPECT_TRUE(MemoGraph(1e-6F));
    EXPECT_EQ(inner.stats().hits, 1U);
    EXPECT_EQ(outer.stats().hits, 0U);  // Released phase cannot borrow the outer cache.
  }
  {
    InferenceScope disabled(0);
    auto graph = MemoGraph(1e-6F);
    ASSERT_TRUE(graph);
    EXPECT_EQ(graph->Digest(), reference->Digest());
    EXPECT_TRUE(Verify(*graph));
    EXPECT_EQ(disabled.stats().bytes, 0U);
    EXPECT_EQ(outer.stats().hits, 0U);
  }
  EXPECT_TRUE(MemoGraph(1e-6F));
  EXPECT_EQ(outer.stats().hits, 1U);
  EXPECT_EQ(outer.stats().misses, 1U);
}

TEST(IrTest, BorrowedInferenceCacheReusesMemoizedInferencesAcrossConsecutiveScopes) {
  const auto budget = InferenceScope::WorkingSetBytes(16);
  ASSERT_TRUE(budget);
  InferenceCache cache(*budget);
  EXPECT_EQ(cache.generation(), 1U);
  EXPECT_EQ(cache.stats().entries, 0U);

  // First scope borrows cache: executes and memoizes query.
  {
    InferenceScope scope(&cache, *budget);
    auto g1 = MemoGraph(1e-6F);
    ASSERT_TRUE(g1);
    EXPECT_EQ(cache.stats().misses, 1U);
    EXPECT_EQ(cache.stats().hits, 0U);
    EXPECT_EQ(cache.stats().entries, 1U);
    EXPECT_EQ(scope.stats().hits, 0U);
  }

  // Second scope borrows the same cache: executes the same query, results in a hit!
  {
    InferenceScope scope(&cache, *budget);
    auto g2 = MemoGraph(1e-6F);
    ASSERT_TRUE(g2);
    EXPECT_EQ(cache.stats().misses, 1U);
    EXPECT_EQ(cache.stats().hits, 1U);
    EXPECT_EQ(scope.stats().hits, 1U);
  }

  // Reset clears entries and advances generation.
  cache.Reset();
  EXPECT_EQ(cache.generation(), 2U);
  EXPECT_EQ(cache.stats().entries, 0U);
  EXPECT_EQ(cache.stats().hits, 0U);
  EXPECT_EQ(cache.stats().misses, 0U);

  // Subsequent scope after reset misses again.
  {
    InferenceScope scope(&cache, *budget);
    auto g3 = MemoGraph(1e-6F);
    ASSERT_TRUE(g3);
    EXPECT_EQ(cache.stats().misses, 1U);
    EXPECT_EQ(cache.stats().hits, 0U);
    EXPECT_EQ(cache.stats().entries, 1U);
  }
}

TEST(IrTest, InferenceCacheResetAndBudgetShrinkAccountingNeverUnderflows) {
  const auto budget = InferenceScope::WorkingSetBytes(8);
  ASSERT_TRUE(budget);
  InferenceCache cache(*budget);

  // Populate cache with multiple entries to force table allocation and entries
  {
    InferenceScope scope(&cache, *budget);
    for (std::size_t i = 0; i < 8; ++i) {
      ASSERT_TRUE(MemoGraph(static_cast<float>(i + 1) * 1e-6F));
    }
    EXPECT_GT(cache.stats().entries, 0U);
    EXPECT_GT(cache.stats().bytes, InferenceCache::ControlBytes());
  }

  const auto bytes_before_reset = cache.stats().bytes;
  cache.Reset();
  EXPECT_EQ(cache.stats().entries, 0U);
  // Retained table allocation is accounted in bytes
  EXPECT_GT(cache.stats().bytes, InferenceCache::ControlBytes());
  EXPECT_LE(cache.stats().bytes, bytes_before_reset);

  // Populate again
  {
    InferenceScope scope(&cache, *budget);
    for (std::size_t i = 0; i < 4; ++i) {
      ASSERT_TRUE(MemoGraph(static_cast<float>(i + 1) * 1e-6F));
    }
  }

  // Shrink budget below control bytes and table bytes: evicts entries and frees buckets
  cache.SetBudget(InferenceCache::ControlBytes() / 2);
  EXPECT_EQ(cache.stats().entries, 0U);
  EXPECT_LE(cache.stats().bytes, InferenceCache::ControlBytes());

  // Further queries under the shrunk budget do not underflow or crash
  {
    InferenceScope scope(&cache, InferenceCache::ControlBytes() / 2);
    for (std::size_t i = 0; i < 4; ++i) {
      auto g = MemoGraph(static_cast<float>(i + 10) * 1e-6F);
      ASSERT_TRUE(g);
    }
  }
  EXPECT_LE(cache.stats().bytes, InferenceCache::ControlBytes());
}

TEST(IrTest, CompilerMemoMatchesUncachedResultsAndDoesNotCacheFailureStrings) {
  const auto budget = InferenceScope::WorkingSetBytes(32);
  ASSERT_TRUE(budget);
  std::vector<base::Sha256Digest> uncached;
  {
    InferenceScope disabled(0);
    for (std::size_t i = 0; i < 32; ++i) {
      auto graph = MemoGraph(static_cast<float>(i + 1) * 1e-6F);
      ASSERT_TRUE(graph);
      ASSERT_TRUE(Verify(*graph));
      uncached.push_back(graph->Digest());
    }
  }
  InferenceScope memo(*budget);
  for (std::size_t i = 0; i < uncached.size(); ++i) {
    auto graph = MemoGraph(static_cast<float>(i + 1) * 1e-6F);
    ASSERT_TRUE(graph);
    EXPECT_TRUE(Verify(*graph));
    EXPECT_EQ(graph->Digest(), uncached[i]);
  }
  EXPECT_EQ(memo.stats().misses, uncached.size());
  EXPECT_EQ(memo.stats().hits, uncached.size());
  const auto before = memo.stats().entries;
  for (int i = 0; i < 2; ++i) {
    auto failed = MemoGraph(-1.0F);
    EXPECT_FALSE(failed);
  }
  EXPECT_EQ(memo.stats().entries, before);
  EXPECT_LE(memo.stats().peak_bytes, *budget);
  EXPECT_FALSE(InferenceScope::WorkingSetBytes(UINT64_MAX));
}

TEST(IrTest, CompilerMemoHandlesNestedFusedInferenceAtTheMinimumByteBudget) {
  const auto graph = [] {
    Builder builder;
    const auto carry = builder.Input(F32({8, 4}));
    const auto branch = builder.Input(F32({8, 4}));
    const auto gate = builder.Input(F32({8}));
    const auto modulation = builder.Input(F32({8}));
    const auto out = builder.Fused(FusedKind::kGatedResidualModulateSplit,
                                   std::array{carry, branch, gate, modulation},
                                   SplitModulateParams{.eps = 1e-6F});
    builder.Output(out[0]);
    builder.Output(out[1]);
    return std::move(builder).Finish();
  };
  std::optional<base::Sha256Digest> digest;
  for (const auto budget : {InferenceScope::MinimumBytes() - 1, InferenceScope::MinimumBytes(),
                            *InferenceScope::WorkingSetBytes(8)}) {
    InferenceScope scope(budget);
    auto made = graph();
    ASSERT_TRUE(made) << test_support::Failed(made, &VerifyError::detail).value_or("");
    EXPECT_TRUE(Verify(*made));
    if (!digest) digest = made->Digest();
    EXPECT_EQ(*digest, made->Digest());
    EXPECT_LE(scope.stats().peak_bytes, budget);
    if (budget == InferenceScope::MinimumBytes()) {
      EXPECT_EQ(scope.stats().entries, 1U);
      EXPECT_EQ(scope.stats().misses, 3U);
      EXPECT_EQ(scope.stats().evictions, 2U);
      EXPECT_EQ(scope.stats().hits, 1U);
    } else if (budget < InferenceScope::MinimumBytes()) {
      EXPECT_EQ(scope.stats().bytes, 0U);
    }
  }
}

TEST(IrTest, CompilerMemoHasNoFixedEntryCountCliff) {
  const auto budget = InferenceScope::WorkingSetBytes(600);
  ASSERT_TRUE(budget);
  InferenceScope scope(*budget);
  for (std::size_t i = 0; i < 600; ++i) ASSERT_TRUE(MemoGraph(static_cast<float>(i + 1) * 1e-6F));
  EXPECT_EQ(scope.stats().entries, 600U);
  EXPECT_EQ(scope.stats().evictions, 0U);
  EXPECT_TRUE(MemoGraph(1e-6F));
  EXPECT_EQ(scope.stats().hits, 1U);
  EXPECT_LE(scope.stats().peak_bytes, *budget);
}

TEST(IrTest, ConcurrentCompilersHaveIndependentMemoStorage) {
  const auto budget = InferenceScope::WorkingSetBytes(16);
  ASSERT_TRUE(budget);
  std::array<InferenceMemoStats, 2> stats{};
  std::array<bool, 2> valid{true, true};
  std::array<std::thread, 2> workers;
  for (std::size_t t = 0; t < workers.size(); ++t) {
    workers[t] = std::thread([&, t] {
      InferenceScope scope(*budget);
      for (std::size_t i = 0; i < 64; ++i) {
        auto graph = MemoGraph(static_cast<float>(i % 8 + 1) * 1e-6F);
        valid[t] = valid[t] && graph.has_value();
        if (graph) valid[t] = valid[t] && Verify(*graph).has_value();
      }
      stats[t] = scope.stats();
    });
  }
  for (auto& worker : workers) worker.join();
  for (std::size_t t = 0; t < workers.size(); ++t) {
    EXPECT_TRUE(valid[t]);
    EXPECT_EQ(stats[t].misses, 8U);
    EXPECT_EQ(stats[t].hits, 120U);
    EXPECT_LE(stats[t].peak_bytes, *budget);
  }
}

TEST(IrTest, FusedInferenceUsesRealStridesAndRemembersOnlyWhatDecidesIt) {
  InferenceScope inference(*InferenceScope::WorkingSetBytes(16));
  Builder b;
  const TensorId root = b.Input(F32({16, 4}));
  const TensorId rows = b.View(root, ShapeOf({8, 4}), {4, 64, 256, 256}, 32);
  ASSERT_TRUE(b.ok()) << b.error()->detail;
  EXPECT_FALSE(IsContiguous(b.tensor(rows)));
  const TensorId w = b.Weight(F32({8}), WeightRef{.role = 1});
  const TensorId packed = b.Input(F32({8, 4}));
  const TensorId strided =
      b.Fused(FusedKind::kRmsNormMul, std::array{rows, w}, NormParams{.eps = 1e-6f})[0];
  const TensorId plain =
      b.Fused(FusedKind::kRmsNormMul, std::array{packed, w}, NormParams{.eps = 1e-6f})[0];
  ASSERT_TRUE(b.ok()) << b.error()->detail;
  EXPECT_EQ(b.tensor(strided).format, b.tensor(plain).format);
  EXPECT_EQ(b.tensor(strided).nb, b.tensor(plain).nb);
  const TensorId x = b.Input(F32({8, 2, 3}));
  const TensorId pos = b.Input(I32({3}));
  const TensorId idx = b.Input(I32({3}));
  const RopeParams rope{.mode = RopeMode::kNeox, .dims = 8};
  std::array<TensorId, 2> caches{};
  std::array<TensorId, 2> stored{};
  for (std::uint16_t i = 0; i < 2; ++i) {
    caches[i] = b.State(Dense(Encoding::kF16, ShapeOf({16, 10})), StateRef{.tensor = i});
    stored[i] = b.Fused(FusedKind::kRopeStore, std::array{x, pos, caches[i], idx}, rope)[0];
  }
  ASSERT_TRUE(b.ok()) << b.error()->detail;
  EXPECT_EQ(b.tensor(stored[0]).view_of, caches[0]);
  EXPECT_EQ(b.tensor(stored[1]).view_of, caches[1]);
  b.Output(strided);
  b.Output(plain);
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value()) << g.error().detail;
  EXPECT_TRUE(Verify(*g).has_value());
  auto expanded = Expand(*g, false);
  ASSERT_TRUE(expanded.has_value()) << expanded.error().detail;
}

// A builder's graph needs no second inference at Finish (VerifyBuilt), and
// a full Verify of it agrees.
TEST(IrTest, BuiltGraphsVerifyWithoutReinferringButFullVerifyAgrees) {
  Builder b;
  (void)BuildLayer(b, false, "");
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value()) << g.error().detail;
  EXPECT_TRUE(Verify(*g).has_value());
  EXPECT_TRUE(VerifyBuilt(*g).has_value());
  // What inference does not check is still refused: a weight bound twice.
  Builder twice;
  const TensorId a = twice.Weight(F32({8}), WeightRef{.role = 3});
  const TensorId c = twice.Weight(F32({8}), WeightRef{.role = 3});
  twice.Output(twice.Add(a, c));
  const auto refused = std::move(twice).Finish();
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().error, GraphError::kBinding);
}

TEST(IrTest, ExpandLeavesOnlyPrimitives) {
  Builder b;
  const TensorId x = b.Input(F32({16, 4, 3}));  // [width, streams, tokens]
  const TensorId norm = b.Weight(F32({64}), WeightRef{.role = 1});
  const Outputs post =
      b.Fused(FusedKind::kHcNormPost, std::array{b.Input(F32({16, 3})), x, b.Input(F32({4, 3}))},
              HcNormPostParams{.eps = 1e-6f, .streams = 4});
  ASSERT_EQ(post.n, 2);
  const TensorId h = b.Fused(FusedKind::kHcNorm, std::array{post[0], norm}, NormParams{1e-6f},
                             std::array{Encoding::kBF16})[0];
  EXPECT_EQ(b.tensor(h).format.encoding, Encoding::kBF16);
  b.Output(h);
  b.Output(post[1]);
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value()) << g.error().detail;

  auto fused_only = ExpandWithMap(*g, false);
  ASSERT_TRUE(fused_only.has_value()) << fused_only.error().detail;
  bool composite = false;
  for (const Node& n : fused_only->graph.nodes()) {
    EXPECT_NE(n.key.op, Op::kFused);
    composite = composite || n.key.op == Op::kHcPost;
  }
  EXPECT_TRUE(composite);
  EXPECT_EQ(fused_only->graph.tensor(fused_only->map.at(h.v)).format.encoding, Encoding::kBF16);
  EXPECT_EQ(fused_only->graph.outputs().size(), 2U);

  auto all = Expand(*g, true);
  ASSERT_TRUE(all.has_value()) << all.error().detail;
  for (const Node& n : all->nodes()) {
    EXPECT_FALSE(HasDecomposition(n.key)) << OpKeyName(n.key);
  }
}

TEST(IrTest, GroupedMatMulRequiresActualMatchingGroupsAndExpandsCompletely) {
  for (bool matching : {true, false}) {
    Builder b;
    const auto w = b.Input(F32({8, 5, 3}));
    const auto x = b.Input(F32({8, matching ? 3U : 2U, 4}));
    const auto out = b.Fused(FusedKind::kGroupedMatMul, std::array{w, x}, ProductParams{})[0];
    EXPECT_EQ(b.ok(), matching);
    if (!matching) continue;
    EXPECT_EQ(b.tensor(out).shape().ne, ShapeOf({5, 3, 4}).ne);
    EXPECT_TRUE(IsContiguous(b.tensor(out)));
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    auto expanded = Expand(*graph, true);
    ASSERT_TRUE(expanded);
    for (const auto& node : expanded->nodes()) EXPECT_NE(node.key.op, Op::kFused);
  }
}

TEST(IrTest, EveryFusedKindAndCompositeDecomposes) {
  // Every fused kind but grouped_stores, a batch key that is never a node.
  for (std::uint16_t k = 1; k <= static_cast<std::uint16_t>(kLastFusedKind); ++k) {
    EXPECT_EQ(HasDecomposition(Fused(static_cast<FusedKind>(k))),
              static_cast<FusedKind>(k) != FusedKind::kGroupedStores &&
                  static_cast<FusedKind>(k) != FusedKind::kPrepareI16 &&
                  static_cast<FusedKind>(k) != FusedKind::kPreparedI16Product &&
                  static_cast<FusedKind>(k) != FusedKind::kPreparedI16ProductGlu &&
                  static_cast<FusedKind>(k) != FusedKind::kPrepareFp8Rows &&
                  static_cast<FusedKind>(k) != FusedKind::kPreparedFp8Product &&
                  static_cast<FusedKind>(k) != FusedKind::kPrepareFp4Rows &&
                  static_cast<FusedKind>(k) != FusedKind::kPreparedFp4Product &&
                  static_cast<FusedKind>(k) != FusedKind::kPrepareQ8Rows &&
                  static_cast<FusedKind>(k) != FusedKind::kPreparedQ8Product &&
                  static_cast<FusedKind>(k) != FusedKind::kRmsNormPrepareFp8 &&
                  static_cast<FusedKind>(k) != FusedKind::kRmsNormPrepareFp4 &&
                  static_cast<FusedKind>(k) != FusedKind::kLlama4QueryScale &&
                  static_cast<FusedKind>(k) != FusedKind::kStatelessAttention &&
                  static_cast<FusedKind>(k) != FusedKind::kGdnOwnersCommitHist &&
                  static_cast<FusedKind>(k) != FusedKind::kGdnOwnersCommitStep &&
                  static_cast<FusedKind>(k) != FusedKind::kDsaKvStoreFp8Ds &&
                  static_cast<FusedKind>(k) != FusedKind::kDsaIndexerStoreFp8 &&
                  static_cast<FusedKind>(k) != FusedKind::kDsaIndexerSelectFp8 &&
                  static_cast<FusedKind>(k) != FusedKind::kDsaSparseMqaFp8Ds &&
                  static_cast<FusedKind>(k) != FusedKind::kGdpRecurrenceF32)
        << k;
  }
  EXPECT_FALSE(HasDecomposition(Fused(FusedKind::kNone)));
  for (const Op op : {Op::kHcPre, Op::kHcPost, Op::kHcMix, Op::kIndexScore, Op::kRoundedIndexScore,
                      Op::kVisibleTopK, Op::kSelectedMask, Op::kPool, Op::kRoute, Op::kExpertReduce,
                      Op::kSsmConv, Op::kGatedDeltaNet}) {
    EXPECT_TRUE(HasDecomposition(Primitive(op))) << OpName(op);
  }
  EXPECT_FALSE(HasDecomposition(Primitive(Op::kMatMul)));
  EXPECT_EQ(AliasedSource(Fused(FusedKind::kRopeStore), 0), 2U);
  EXPECT_FALSE(AliasedSource(Fused(FusedKind::kGroupedStores), 1).has_value());
  EXPECT_FALSE(AliasedSource(Fused(FusedKind::kRmsNormMul), 0).has_value());
}

TEST(IrTest, FusedStoresAreViewsOfTheirCaches) {
  Builder b;
  const TensorId x = b.Input(F32({8, 2, 3}));
  const TensorId pos = b.Input(I32({3}));
  const TensorId cache = b.State(Dense(Encoding::kF16, ShapeOf({16, 10})), StateRef{.tensor = 4});
  const TensorId idx = b.Input(I32({3}));
  const TensorId stored = b.Fused(FusedKind::kRopeStore, std::array{x, pos, cache, idx},
                                  RopeParams{.mode = RopeMode::kNeox, .dims = 8})[0];
  ASSERT_TRUE(b.ok()) << b.error()->detail;
  EXPECT_EQ(b.tensor(stored).view_of, cache);
  EXPECT_EQ(b.tensor(stored).role, Role::kState);
  EXPECT_TRUE(std::move(b).Finish().has_value());
}

TEST(IrTest, HyperConnectionFusionsRefuseInvalidStreamShapes) {
  for (const std::uint32_t streams : {0U, 3U}) {
    Builder b;
    const TensorId xn = b.Input(F32({8, 2}));
    const TensorId gate = b.Input(F32({8, 2}));
    b.Fused(FusedKind::kHcFold, std::array{xn, gate}, HcFoldParams{.streams = streams});
    EXPECT_EQ(ErrorOf(b), GraphError::kShape);
  }
  for (FusedKind kind : {FusedKind::kHcPrep, FusedKind::kHcFold}) {
    Builder b;
    const TensorId x = b.Input(F32({4, 2, 3}));
    const TensorId norm = b.Input(F32({8}));
    const TensorId gate = b.Input(F32({8, 3}));
    if (kind == FusedKind::kHcPrep) {
      b.Fused(kind, std::array{x, norm}, HcNormPostParams{.eps = 1e-6F, .streams = 1});
    } else {
      b.Fused(kind, std::array{x, norm, gate}, HcFoldParams{.streams = 1, .eps = 1e-6F});
    }
    EXPECT_EQ(ErrorOf(b), GraphError::kShape);
  }
  Builder b;
  const TensorId x = b.Input(F32({4, 2, 3}));
  const TensorId out = b.Input(F32({4, 3}));
  const TensorId logits = b.Input(F32({1, 3}));
  b.Fused(FusedKind::kHcCombine, std::array{x, out, logits}, HcParams{.streams = 1});
  EXPECT_EQ(ErrorOf(b), GraphError::kShape);
}

TEST(IrTest, NewHyperConnectionAndGdnFusionsExpandStridedSources) {
  for (FusedKind kind :
       {FusedKind::kHcFold, FusedKind::kHcCombine, FusedKind::kGdnGates, FusedKind::kGdnHistory}) {
    Builder b;
    Outputs out;
    if (kind == FusedKind::kHcFold) {
      const auto xn = b.Transpose(b.Input(F32({2, 8})));
      const auto gate = b.Transpose(b.Input(F32({2, 8})));
      out = b.Fused(kind, std::array{xn, gate}, HcFoldParams{.streams = 2});
    } else if (kind == FusedKind::kHcCombine) {
      const auto streams = b.Input(F32({4, 2, 3}));
      const auto rows = b.Transpose(b.Input(F32({3, 4})));
      const auto logits = b.Input(F32({2, 3}));
      out = b.Fused(kind, std::array{streams, rows, logits}, HcParams{.streams = 2});
    } else if (kind == FusedKind::kGdnHistory) {
      const auto rows = b.Transpose(b.Input(F32({3, 4})));
      out = b.Fused(kind, std::array{rows}, GdnHistoryParams{.taps = 2});
    } else {
      const auto alpha = b.Transpose(b.Input(F32({3, 2})));
      const auto beta = b.Transpose(b.Input(F32({3, 2})));
      const auto dt = b.Input(F32({2}));
      const auto a = b.Input(F32({2}));
      out = b.Fused(kind, std::array{alpha, beta, dt, a});
    }
    for (const auto id : out.span()) b.Output(id);
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g.has_value()) << g.error().detail;
    auto expanded = Expand(*g, false);
    ASSERT_TRUE(expanded.has_value()) << expanded.error().detail;
    EXPECT_TRUE(std::ranges::none_of(expanded->nodes(),
                                     [](const Node& n) { return n.key.op == Op::kFused; }));
  }
  // A nested helper must leave an invalid parameter as a builder error,
  // not try to describe the invalid tensor returned by the inner helper.
  Builder b;
  const auto streams = b.Input(F32({4, 2, 3}));
  const auto norm = b.Input(F32({8}));
  const auto gate = b.Input(F32({8, 3}));
  b.Fused(FusedKind::kHcFold, std::array{streams, norm, gate},
          HcFoldParams{.streams = 2, .eps = -1.0F});
  EXPECT_FALSE(b.ok());
}

TEST(IrTest, ScaleAndFusedOperationsRejectInvalidParameters) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  for (const auto [scale, bias] :
       {std::pair{nan, 0.0F}, std::pair{inf, 0.0F}, std::pair{1.0F, nan}, std::pair{1.0F, -inf}}) {
    Builder b;
    b.Scale(b.Input(F32({4, 2})), scale, bias);
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
  for (const auto [eps, scale] :
       {std::pair{0.0F, 1.0F}, std::pair{-1e-6F, 1.0F}, std::pair{nan, 1.0F}, std::pair{inf, 1.0F},
        std::pair{1e-6F, nan}, std::pair{1e-6F, inf}}) {
    Builder b;
    const auto rows = b.Input(F32({4, 2}));
    const auto hist = b.Input(F32({12}));
    const auto w = b.Input(F32({4, 4}));
    b.Fused(FusedKind::kGdnConv, std::array{rows, hist, w},
            GdnConvParams{.eps = eps, .scale = scale, .qk_channels = 2, .head = 2});
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
  for (const float eps : {-1e-6F, nan, inf}) {
    Builder b;
    const auto carry = b.Input(F32({4, 2}));
    const auto branch = b.Input(F32({4, 2}));
    const auto gate = b.Input(F32({4}));
    b.Fused(FusedKind::kGatedResidualSplit, std::array{carry, branch, gate},
            SplitModulateParams{.eps = eps, .split = 0});
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
  for (const HcParams& bad :
       {HcParams{.mix = static_cast<HcMixKind>(2), .streams = 2},
        HcParams{.fold = static_cast<HcFold>(2), .streams = 2}, HcParams{.streams = 2, .eps = nan},
        HcParams{.streams = 2, .scale = inf}}) {
    Builder b;
    const auto x = b.Input(F32({4, 2, 3}));
    const auto out = b.Input(F32({4, 3}));
    const auto logits = b.Input(F32({2, 3}));
    b.Fused(FusedKind::kHcCombine, std::array{x, out, logits}, bad);
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
  for (const RopeSectionsParams& bad :
       {RopeSectionsParams{.eps = 1e-6F, .sections = 1, .dims = {4, 0, 0}},
        RopeSectionsParams{.eps = 0.0F, .sections = 1, .dims = {4, 2, 0}},
        RopeSectionsParams{.eps = 0.0F, .sections = 2, .dims = {2, 2, 2}}}) {
    Builder b;
    std::vector<TensorId> pos(bad.sections);
    for (auto& id : pos) id = b.Input(I32({3}));
    b.Fused(FusedKind::kRopeTable, pos, bad);
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
  for (const RopeSectionsParams& bad :
       {RopeSectionsParams{.eps = 1e-6F, .sections = 1, .dims = {4, 2, 0}},
        RopeSectionsParams{.eps = 1e-6F, .sections = 2, .dims = {2, 2, 2}}}) {
    Builder b;
    std::vector<TensorId> sources{b.Input(F32({4, 2, 3})), b.Input(F32({4}))};
    for (std::uint8_t i = 0; i < bad.sections; ++i) sources.push_back(b.Input(I32({3})));
    b.Fused(FusedKind::kRmsNormMulRopeSections, sources, bad);
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
}

// grouped_stores names a batch of store nodes (planner/pattern.h); no node
// is one.
TEST(IrTest, GroupedStoresIsNoNode) {
  Builder b;
  const TensorId cache = b.State(Dense(Encoding::kF16, ShapeOf({16, 10})), StateRef{.tensor = 4});
  const TensorId other = b.State(Dense(Encoding::kF16, ShapeOf({16, 10})), StateRef{.tensor = 5});
  const TensorId src = b.Input(F32({16, 3}));
  const TensorId idx = b.Input(I32({3}));
  b.Fused(FusedKind::kGroupedStores, std::array{cache, src, idx, other, src, idx});
  EXPECT_EQ(ErrorOf(b), GraphError::kParams);
}

TEST(IrTest, NothingStoresIntoAWeightOrAConstant) {
  {
    Builder b;
    const TensorId w = b.Weight(Dense(Encoding::kF16, ShapeOf({8, 10})), WeightRef{.role = 1});
    // Through a view of the weight, too: the root is what is written.
    const TensorId rows = b.View(w, ShapeOf({8, 5}), {2, 16, 80, 80}, 0);
    b.CacheStore(rows, b.Input(F32({8, 2})), b.Input(I32({2})));
    EXPECT_EQ(ErrorOf(b), GraphError::kBinding);
  }
  {
    Builder b;
    const TensorId table = b.Constant(Dense(Encoding::kF16, ShapeOf({16, 10})));
    b.Fused(FusedKind::kRopeStore,
            std::array{b.Input(F32({8, 2, 3})), b.Input(I32({3})), table, b.Input(I32({3}))},
            RopeParams{.mode = RopeMode::kNeox, .dims = 8});
    EXPECT_EQ(ErrorOf(b), GraphError::kBinding);
  }
}

// Shapes a parameter or a request gives are valid formats: a zero extent
// is refused as the builder's error, never a division by zero or a tensor
// of no values.
TEST(IrTest, ZeroExtentResultsAreRefusedNotAborted) {
  {
    Builder b;
    b.Fill(ShapeOf({0, 2}), 1.0F);
    EXPECT_EQ(ErrorOf(b), GraphError::kShape);
  }
  {
    Builder b;
    b.Repeat(b.Input(F32({4, 2})), ShapeOf({0, 2}));
    EXPECT_EQ(ErrorOf(b), GraphError::kShape);
  }
  {
    // A tile of a valid tensor still builds.
    Builder b;
    b.Output(b.Repeat(b.Input(F32({4, 2})), ShapeOf({8, 2})));
    EXPECT_TRUE(std::move(b).Finish().has_value());
  }
}

TEST(IrTest, AViewsSourceMustKeepItsLayout) {
  Builder b;
  const TensorId x = b.Input(F32({4, 6}));
  const TensorId packed = b.Cont(b.View(x, ShapeOf({2, 6}), {4, 16, 96, 96}, 0));
  const TensorId strided = b.View(x, ShapeOf({2, 6}), {4, 16, 96, 96}, 0);
  const TensorId shifted = b.View(x, ShapeOf({2, 6}), {4, 16, 96, 96}, 8);
  EXPECT_TRUE(SameViewSource(b.tensor(packed), b.tensor(packed)));
  EXPECT_FALSE(SameViewSource(b.tensor(packed), b.tensor(strided)));
  EXPECT_FALSE(SameViewSource(b.tensor(strided), b.tensor(shifted)));
}

// Fused kinds' flags are 0 or 1 and their reserved bytes zero, checked
// before a decomposition reads a flag as a bool.
TEST(IrTest, FusedFlagsAndReservedBytesAreChecked) {
  {
    Builder b;
    ParamBytes p = ToBytes(SpatialNormParams{.eps = 1e-6F, .scale = 1.0F, .silu = true});
    p.at(8) = std::byte{2};
    b.FusedBytes(FusedKind::kSpatialChannelNorm,
                 std::array{b.Input(F32({4, 4, 8})), b.Input(F32({8}))}, p, {});
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
  {
    Builder b;
    ParamBytes p = ToBytes(RouteParams{.normalize = true, .experts = 4, .used = 2});
    p.at(2) = std::byte{1};
    b.FusedBytes(FusedKind::kMoeRouter,
                 std::array{b.Input(F32({4, 2})), b.Input(F32({8, 2})), b.Input(F32({8}))}, p, {});
    EXPECT_EQ(ErrorOf(b), GraphError::kParams);
  }
}

// MoeExpertsParams' scale_input (byte 12) is moe_experts' flag, 0 or 1;
// the other kinds of the struct hold it and its reserved bytes zero.
TEST(IrTest, MoeExpertsScaleInputIsMoeExpertsFlagAlone) {
  TensorDesc source;
  source.format = F32({4, 2});
  source.nb = NaturalStrides(source.format);
  const std::array tensors{source};
  const auto infer = [&](FusedKind kind, std::size_t offset, std::byte value) {
    const auto key = Fused(kind);
    std::vector<TensorId> sources(Traits(key)->required_sources, TensorId{0});
    ParamBytes params{};
    params[offset] = value;
    return Infer(key, params, sources, tensors, {});
  };
  const auto refused = [&](FusedKind kind, std::size_t offset, std::byte value,
                           std::string_view why) {
    SCOPED_TRACE(std::format("{} byte {}", FusedKindName(kind), offset));
    const auto result = infer(kind, offset, value);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().error, GraphError::kParams);
    EXPECT_NE(result.error().detail.find(why), std::string::npos) << result.error().detail;
  };
  refused(FusedKind::kMoeExperts, 16, std::byte{2}, "flag at byte 16");
  refused(FusedKind::kMoeExperts, 17, std::byte{2}, "flag at byte 17");
  for (const std::size_t at : {18U, 19U}) {
    refused(FusedKind::kMoeExperts, at, std::byte{1}, "reserved parameter byte");
  }
  for (const std::size_t at : {16U, 17U}) {
    refused(FusedKind::kMatMulIdGlu, at, std::byte{1}, "reserved parameter byte");
  }
  refused(FusedKind::kMatMulIdGlu, 18, std::byte{2}, "flag at byte 18");
  refused(FusedKind::kMatMulIdGlu, 19, std::byte{2}, "flag at byte 19");
  for (const std::size_t at : {16U, 17U, 18U, 19U}) {
    refused(FusedKind::kRoutedExperts, at, std::byte{1}, "reserved parameter byte");
  }
  // Set, the flags pass their check (the stand-in sources fail later, on
  // their shapes, never on the parameters).
  for (const std::size_t at : {16U, 17U}) {
    const auto accepted = infer(FusedKind::kMoeExperts, at, std::byte{1});
    ASSERT_FALSE(accepted);
    EXPECT_NE(accepted.error().error, GraphError::kParams) << accepted.error().detail;
  }
  for (const std::size_t at : {18U, 19U}) {
    const auto accepted = infer(FusedKind::kMatMulIdGlu, at, std::byte{1});
    ASSERT_FALSE(accepted);
    EXPECT_EQ(accepted.error().detail.find("reserved parameter byte"), std::string::npos)
        << accepted.error().detail;
    EXPECT_EQ(accepted.error().detail.find("flag at byte"), std::string::npos)
        << accepted.error().detail;
  }
  // The shared expert (source 5) and gate logit (source 6) are optional: five sources suffice.
  EXPECT_EQ(Traits(Fused(FusedKind::kMoeExperts))->required_sources, 5U);
}

// A plan constant given its content digests by it: the partitioner's
// per-rank tables of one shape are two graphs.
TEST(IrTest, ConstantContentIsPartOfTheDigest) {
  const auto digest = [](std::span<const std::byte> content) {
    Builder b;
    const TensorId c = b.Constant(I32({4}), "table", content);
    b.Output(b.Cont(c));
    auto g = std::move(b).Finish();
    EXPECT_TRUE(g.has_value());
    return g ? g->Digest() : base::Sha256Digest{};
  };
  const std::array<std::int32_t, 4> a{0, 1, 0, 0};
  const std::array<std::int32_t, 4> c{0, 0, 0, 1};
  EXPECT_NE(digest(std::as_bytes(std::span(a))), digest(std::as_bytes(std::span(c))));
  EXPECT_EQ(digest(std::as_bytes(std::span(a))), digest(std::as_bytes(std::span(a))));
  EXPECT_NE(digest(std::as_bytes(std::span(a))), digest({}));
}

// Inverse-RoPE grouped matmul takes a weight of exactly the rows' groups.
TEST(IrTest, InverseRopeGroupedMatMulRefusesAWeightOfAnotherGroupCount) {
  const RopeParams rope{.mode = RopeMode::kNormal, .dims = 64};
  for (const auto& [ne, ok] : {std::pair{std::array<std::uint64_t, 3>{128, 16, 4}, true},
                               std::pair{std::array<std::uint64_t, 3>{128, 16, 2}, false},
                               std::pair{std::array<std::uint64_t, 3>{128, 64, 1}, true},
                               std::pair{std::array<std::uint64_t, 3>{128, 62, 1}, false}}) {
    Builder b;
    const TensorId w = b.Input(ne[2] == 1 ? F32({ne[0], ne[1]}) : F32({ne[0], ne[1], ne[2]}));
    const TensorId x = b.Input(F32({64, 8, 2}));
    const TensorId pos = b.Input(I32({2}));
    const Outputs out = b.Fused(FusedKind::kInverseRopeGroupedMatMul, std::array{w, x, pos}, rope);
    EXPECT_EQ(b.ok(), ok) << ne[1] << " " << ne[2];
    if (ok) {
      b.Output(out[0]);
      EXPECT_TRUE(std::move(b).Finish().has_value());
    } else {
      EXPECT_EQ(ErrorOf(b), GraphError::kShape);
    }
  }
}

TEST(IrTest, RoundedIndexScoreSupportsGeneralHeadDimensionsAndHeadCounts) {
  Builder b;
  const TensorId q = b.Input(F32({64, 16, 3}));
  const TensorId k = b.Input(Dense(Encoding::kF16, ShapeOf({64, 1, 5})));
  const TensorId w = b.Input(F32({16, 3}));
  const TensorId counts = b.Input(I32({3}));
  const TensorId out = b.RoundedIndexScore(q, k, w, counts);
  ASSERT_TRUE(b.ok());
  EXPECT_EQ(b.tensor(out).ne(0), 5U);
  EXPECT_EQ(b.tensor(out).ne(1), 3U);
  b.Output(out);
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value()) << g.error().detail;
  auto expanded = Expand(*g, true);
  ASSERT_TRUE(expanded.has_value()) << expanded.error().detail;
  EXPECT_TRUE(std::ranges::none_of(
      expanded->nodes(), [](const Node& n) { return n.key.op == Op::kRoundedIndexScore; }));
}

TEST(IrTest, ConcatSupportsDenseAndGgmlBlocks) {
  {
    // Dense concat along dim 1.
    Builder b;
    const TensorId x = b.Input(F32({4, 2, 3}));
    const TensorId y = b.Input(F32({4, 5, 3}));
    const TensorId cat = b.Concat(x, y, 1);
    EXPECT_TRUE(b.ok());
    EXPECT_EQ(b.tensor(cat).ne(0), 4U);
    EXPECT_EQ(b.tensor(cat).ne(1), 7U);
    EXPECT_EQ(b.tensor(cat).ne(2), 3U);
  }
  {
    // GGML blocks (Q8_0) along higher dimension.
    Builder b;
    format::TensorFormat f;
    f.encoding = Encoding::kQ8_0;
    f.layout = Layout::kGgmlBlocks;
    f.shape = ShapeOf({64, 4, 8});
    const TensorId x = b.Input(f);
    f.shape = ShapeOf({64, 4, 12});
    const TensorId y = b.Input(f);
    const TensorId cat = b.Concat(x, y, 2);
    EXPECT_TRUE(b.ok());
    EXPECT_EQ(b.tensor(cat).format.layout, Layout::kGgmlBlocks);
    EXPECT_EQ(b.tensor(cat).format.encoding, Encoding::kQ8_0);
    EXPECT_EQ(b.tensor(cat).ne(0), 64U);
    EXPECT_EQ(b.tensor(cat).ne(1), 4U);
    EXPECT_EQ(b.tensor(cat).ne(2), 20U);
  }
  {
    // GGML blocks along dim 0 is refused.
    Builder b;
    format::TensorFormat f;
    f.encoding = Encoding::kQ8_0;
    f.layout = Layout::kGgmlBlocks;
    f.shape = ShapeOf({64, 4, 8});
    const TensorId x = b.Input(f);
    const TensorId y = b.Input(f);
    b.Concat(x, y, 0);
    EXPECT_EQ(ErrorOf(b), GraphError::kFormat);
  }
}

TEST(IrTest, ConcatKeepsItsExistingLayoutDomain) {
  {
    Builder b;
    const format::TensorFormat f{.encoding = Encoding::kNvfp4,
                                 .layout = Layout::kGgmlNvfp4Blocks,
                                 .shape = ShapeOf({128, 3})};
    const auto x = b.Input(f);
    const auto y = b.Input(f);
    ASSERT_TRUE(b.ok()) << b.error()->detail;
    b.Concat(x, y, 1);
    EXPECT_TRUE(b.ok()) << b.error()->detail;
  }
  for (const auto layout : {Layout::kSplit, Layout::kRowInterleaved, Layout::kScaleAtoms}) {
    Builder b;
    const format::TensorFormat f{
        .encoding = Encoding::kNvfp4, .layout = layout, .shape = ShapeOf({128, 3})};
    const auto x = b.Input(f);
    const auto y = b.Input(f);
    ASSERT_TRUE(b.ok()) << b.error()->detail;
    b.Concat(x, y, 1);
    EXPECT_EQ(ErrorOf(b), GraphError::kFormat);
  }
}

TEST(IrTest, VisibleTopKAndSelectedMaskDecomposeToPrimitives) {
  Builder b;
  const TensorId scores = b.Input(F32({12, 3}));
  const TensorId counts = b.Input(I32({3}));
  const TensorId raw = b.Input(Dense(Encoding::kF16, ShapeOf({4, 3})));
  const TensorId top = b.VisibleTopK(scores, counts, 5);
  const TensorId wide_top = b.VisibleTopK(scores, counts, 16);
  const TensorId mask = b.SelectedMask(raw, top, {.raw_cells = 6, .cells = 12});
  ASSERT_TRUE(b.ok()) << b.error()->detail;
  b.Output(wide_top);
  b.Output(mask);
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value()) << g.error().detail;
  auto expanded = Expand(*g, true);
  ASSERT_TRUE(expanded.has_value()) << expanded.error().detail;
  for (const Node& n : expanded->nodes()) {
    EXPECT_FALSE(HasDecomposition(n.key)) << OpKeyName(n.key);
  }
}

TEST(IrTest, HyperConnectionsSupportUnpackedAndOffsetPackingAndWeightedScale) {
  Builder b;
  const TensorId x = b.Input(F32({8, 3, 2}));
  const TensorId w = b.Input(F32({3, 2}));
  const TensorId pre =
      b.HcPre(x, w, HcParams{.fold = HcFold::kWeights, .streams = 3, .scale = 0.5f});
  const TensorId unpacked_mixes = b.Input(F32({9, 2}));
  const TensorId unpacked_scale = b.Input(F32({1}));
  const TensorId unpacked_base = b.Input(F32({9}));
  const TensorId comb_unpacked =
      b.HcMix(unpacked_mixes, unpacked_scale, unpacked_base,
              HcParams{.mix = HcMixKind::kSinkhorn, .streams = 3, .iterations = 4, .eps = 1e-5f});
  const TensorId custom_mixes = b.Input(F32({20, 2}));
  const TensorId custom_scale = b.Input(F32({5}));
  const TensorId custom_base = b.Input(F32({20}));
  const TensorId comb_custom = b.HcMix(custom_mixes, custom_scale, custom_base,
                                       HcParams{.mix = HcMixKind::kSinkhorn,
                                                .streams = 3,
                                                .iterations = 4,
                                                .eps = 1e-5f,
                                                .mix_offset = 5,
                                                .scale_index = 3});
  const TensorId sig_custom = b.HcMix(custom_mixes, custom_scale, custom_base,
                                      HcParams{.mix = HcMixKind::kSigmoid,
                                               .streams = 3,
                                               .eps = 1e-5f,
                                               .mix_offset = 2,
                                               .scale_index = 1});
  ASSERT_TRUE(b.ok()) << b.error()->detail;
  for (const TensorId o : {pre, comb_unpacked, comb_custom, sig_custom}) {
    b.Output(o);
  }
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value()) << g.error().detail;
  auto expanded = Expand(*g, true);
  ASSERT_TRUE(expanded.has_value()) << expanded.error().detail;
  for (const Node& n : expanded->nodes()) {
    EXPECT_FALSE(HasDecomposition(n.key)) << OpKeyName(n.key);
  }
}

TEST(IrTest, GatedDeltaNetExpandsAt4096TokensWithinNodeLimit) {
  constexpr std::uint64_t kTokens = 4096;
  Builder b;
  const TensorId q = b.Input(F32({16, 2, kTokens, 1}));
  const TensorId k = b.Input(F32({16, 2, kTokens, 1}));
  const TensorId v = b.Input(F32({16, 4, kTokens, 1}));
  const TensorId g = b.Input(F32({1, 4, kTokens, 1}));
  const TensorId beta = b.Input(F32({1, 4, kTokens, 1}));
  const TensorId state = b.State(F32({16 * 16 * 4, 1}), StateRef{.tensor = 0});
  const TensorId slot = b.Input(I32({1}));
  const Outputs out = b.Fused(FusedKind::kGdnStep, std::array{q, k, v, g, beta, state, slot},
                              GdnStepParams{.write = true});
  ASSERT_TRUE(b.ok()) << b.error()->detail;
  b.Output(out[0]);
  b.Output(out[1]);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;
  auto expanded = Expand(*graph, true);
  ASSERT_TRUE(expanded.has_value()) << expanded.error().detail;
  EXPECT_LT(expanded->nodes().size(), Graph::kMaxNodes);
  for (const Node& n : expanded->nodes()) {
    EXPECT_FALSE(HasDecomposition(n.key)) << OpKeyName(n.key);
  }
}

TEST(IrTest, InverseRopeGroupedMatMulDecomposesMultipartRowAddressableWeights) {
  const RopeParams rope{.mode = RopeMode::kNormal, .dims = 32, .offset = 32};
  format::TensorFormat w_format{};
  w_format.encoding = format::Encoding::kNvfp4;
  w_format.layout = format::Layout::kSplit;
  w_format.shape = ShapeOf({128, 64});
  Builder b;
  const TensorId w = b.Input(w_format);
  const TensorId x = b.Input(F32({64, 8, 2}));
  const TensorId pos = b.Input(I32({2}));
  const Outputs out = b.Fused(FusedKind::kInverseRopeGroupedMatMul, std::array{w, x, pos}, rope);
  ASSERT_TRUE(b.ok()) << b.error()->detail;
  b.Output(out[0]);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;
  auto expanded = Expand(*graph, true);
  ASSERT_TRUE(expanded.has_value()) << expanded.error().detail;
  bool saw_matmul = false;
  for (const Node& n : expanded->nodes()) {
    EXPECT_FALSE(HasDecomposition(n.key)) << OpKeyName(n.key);
    if (n.key == Primitive(Op::kMatMul)) saw_matmul = true;
  }
  EXPECT_TRUE(saw_matmul);
}

TEST(IrI16, DirectOpaqueOpsRejectMissingExtraAndUnexpectedParameters) {
  for (const auto kind : {FusedKind::kPrepareI16, FusedKind::kPreparedI16Product}) {
    const unsigned required = kind == FusedKind::kPrepareI16 ? 1U : 3U;
    for (const unsigned count : {0U, required - 1, required + 1}) {
      Builder b;
      const auto x = b.Input(F32({64, 2}));
      const std::vector<TensorId> sources(count, x);
      b.Fused(kind, sources, ProductParams{.arithmetic = ProductArithmetic::kBlock32I16F32});
      EXPECT_FALSE(b.ok());
      EXPECT_EQ(ErrorOf(b), GraphError::kArity);
    }
  }
  Builder b;
  const auto x = b.Input(F32({64, 2}));
  b.Fused(FusedKind::kPrepareI16, std::array{x}, std::uint32_t{1});
  EXPECT_FALSE(b.ok());
  EXPECT_EQ(ErrorOf(b), GraphError::kParams);
}

TEST(IrI16, OpaquePreparedBytesAreNotFloatingArithmetic) {
  Builder b;
  const auto x = b.Input(F32({64, 2}));
  const auto p = b.Fused(FusedKind::kPrepareI16, std::array{x})[0];
  b.Add(p, p);
  EXPECT_FALSE(b.ok());
}

TEST(IrI16, OpaquePreparationHasExactSchemaAndNoSurrogateDecomposition) {
  for (unsigned bad = 0; bad < 8; ++bad) {
    SCOPED_TRACE(bad);
    Builder b;
    const auto x = b.Input(F32({64, 2}));
    const auto p = b.Fused(FusedKind::kPrepareI16, std::array{x})[0];
    EXPECT_EQ(b.tensor(p).format.encoding, Encoding::kU8);
    EXPECT_EQ(b.tensor(p).shape().ne, ShapeOf({144, 2}).ne);
    auto payload = p;
    if (bad == 1) payload = b.Input(Dense(Encoding::kI8, ShapeOf({144, 2})));
    if (bad == 2) payload = b.Input(Dense(Encoding::kU8, ShapeOf({143, 2})));
    if (bad == 3) payload = b.Input(Dense(Encoding::kU8, ShapeOf({144, 1})));
    const auto w = b.Weight({.encoding = Encoding::kQ8_0,
                             .layout = bad == 6   ? Layout::kSplit
                                       : bad == 7 ? Layout::kDense
                                                  : Layout::kGgmlBlocks,
                             .shape = ShapeOf({64, 32})},
                            WeightRef{});
    ProductParams params{.arithmetic = ProductArithmetic::kBlock32I16F32};
    if (bad == 4) params.arithmetic = ProductArithmetic::kImplementation;
    if (bad == 5) params.accumulate = Accumulate::kF32;
    const auto y = b.Fused(FusedKind::kPreparedI16Product, std::array{w, x, payload}, params)[0];
    if (bad) {
      EXPECT_FALSE(b.ok());
      continue;
    }
    b.Output(y);
    EXPECT_TRUE(std::move(b).Finish());
  }
  for (const auto kind : {FusedKind::kPrepareI16, FusedKind::kPreparedI16Product}) {
    EXPECT_FALSE(HasDecomposition(Fused(kind)));
    ASSERT_NE(Traits(Fused(kind)), nullptr);
    EXPECT_EQ(Traits(Fused(kind))->reference, ReferencePath::kNone);
  }
}

// XM1: block-FP8 prepared rows have an exact byte schema (codes, then the
// scales from the next 256 bytes), only a declared-FP8 weight's prepared
// product reads them, and neither op has a surrogate decomposition.
TEST(IrFp8Rows, PreparedRowsHaveExactSchemaAndNoSurrogateDecomposition) {
  EXPECT_EQ(Fp8PreparedScalesOffset(256, 3), 768U);
  EXPECT_EQ(Fp8PreparedBytes(256, 3), 768U + (2 * 3 * 4));
  EXPECT_EQ(Fp8PreparedScalesOffset(128, 1), 128U + 128U);
  EXPECT_EQ(Fp8PreparedBytes(128, 1), 256U + 4U);
  EXPECT_EQ(Fp8PreparedBytes(192, 2), 0U);
  EXPECT_EQ(Fp8PreparedBytes(0, 2), 0U);
  for (unsigned bad = 0; bad < 9; ++bad) {
    SCOPED_TRACE(bad);
    Builder b;
    const auto x = b.Input(F32({256, 3}));
    const auto p = b.Fused(FusedKind::kPrepareFp8Rows, std::array{x})[0];
    EXPECT_EQ(b.tensor(p).format.encoding, Encoding::kU8);
    EXPECT_EQ(b.tensor(p).shape().ne, ShapeOf({Fp8PreparedBytes(256, 3)}).ne);
    auto payload = p;
    if (bad == 1) payload = b.Input(Dense(Encoding::kI8, ShapeOf({Fp8PreparedBytes(256, 3)})));
    if (bad == 2) payload = b.Input(Dense(Encoding::kU8, ShapeOf({Fp8PreparedBytes(256, 3) - 1})));
    if (bad == 3) payload = b.Input(Dense(Encoding::kU8, ShapeOf({Fp8PreparedBytes(256, 2)})));
    format::TensorFormat f{.encoding = bad == 6 ? Encoding::kQ8_0 : Encoding::kFp8Scaled,
                           .layout = bad == 6 ? Layout::kGgmlBlocks : Layout::kSplit,
                           .stacked = 1,
                           .shape = ShapeOf({256, 128})};
    if (bad != 6) {
      f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
      f.params.fp8_inputs = bad != 7;
    }
    const auto w = b.Weight(f, WeightRef{});
    ProductParams params{};
    if (bad == 4) params.arithmetic = ProductArithmetic::kBlock32I16F32;
    if (bad == 5) params.accumulate = Accumulate::kF32;
    const auto input = bad == 8 ? b.Input(F32({256, 2})) : x;
    const auto y =
        b.Fused(FusedKind::kPreparedFp8Product, std::array{w, input, payload}, params)[0];
    if (bad) {
      EXPECT_FALSE(b.ok());
      continue;
    }
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({128, 3}).ne);
    b.Output(y);
    EXPECT_TRUE(std::move(b).Finish());
  }
  {
    Builder b;
    b.Fused(FusedKind::kPrepareFp8Rows, std::array{b.Input(F32({192, 3}))});
    EXPECT_FALSE(b.ok()) << "K off the 128-value group";
  }
  for (const auto kind : {FusedKind::kPrepareFp8Rows, FusedKind::kPreparedFp8Product,
                          FusedKind::kRmsNormPrepareFp8, FusedKind::kRmsNormPrepareFp4}) {
    EXPECT_FALSE(HasDecomposition(Fused(kind)));
    ASSERT_NE(Traits(Fused(kind)), nullptr);
    EXPECT_EQ(Traits(Fused(kind))->reference, ReferencePath::kNone);
  }
  {
    Builder b;
    const auto x = b.Input(F32({256, 3}));
    const auto w = b.Input(F32({256}));
    const auto o1 = b.Fused(FusedKind::kRmsNormPrepareFp8, std::array{x, w},
                            NormPrepareParams{.eps = 1e-6f, .emit_norm = false});
    EXPECT_EQ(o1.n, 1U);
    EXPECT_EQ(b.tensor(o1[0]).format.encoding, Encoding::kU8);
    const auto o2 = b.Fused(FusedKind::kRmsNormPrepareFp8, std::array{x, w},
                            NormPrepareParams{.eps = 1e-6f, .emit_norm = true});
    EXPECT_EQ(o2.n, 2U);
    EXPECT_EQ(b.tensor(o2[0]).format.encoding, Encoding::kU8);
    EXPECT_EQ(b.tensor(o2[1]).format.encoding, Encoding::kF32);
    EXPECT_EQ(b.tensor(o2[1]).shape().ne, ShapeOf({256, 3}).ne);
    const auto o2_bf16 =
        b.Fused(FusedKind::kRmsNormPrepareFp8, std::array{x, w},
                NormPrepareParams{.eps = 1e-6f, .emit_norm = true, .norm_bf16 = true});
    EXPECT_EQ(o2_bf16.n, 2U);
    EXPECT_EQ(b.tensor(o2_bf16[1]).format.encoding, Encoding::kBF16);
    const auto fp4_o1 = b.Fused(FusedKind::kRmsNormPrepareFp4, std::array{x, w},
                                NormPrepareParams{.eps = 1e-6f, .emit_norm = false});
    EXPECT_EQ(fp4_o1.n, 1U);
    EXPECT_EQ(b.tensor(fp4_o1[0]).format.encoding, Encoding::kU8);
    const auto fp4_o2 =
        b.Fused(FusedKind::kRmsNormPrepareFp4, std::array{x, w},
                NormPrepareParams{.eps = 1e-6f, .emit_norm = true, .norm_bf16 = true});
    EXPECT_EQ(fp4_o2.n, 2U);
    EXPECT_EQ(b.tensor(fp4_o2[1]).format.encoding, Encoding::kBF16);
    b.Output(o1[0]);
    b.Output(o2[1]);
    b.Output(o2_bf16[1]);
    b.Output(fp4_o1[0]);
    b.Output(fp4_o2[1]);
    EXPECT_TRUE(std::move(b).Finish());
  }
  {
    Builder b;
    const auto x = b.Input(F32({256, 3}));
    const auto w = b.Input(F32({256}));
    const auto bad =
        b.Fused(FusedKind::kRmsNormPrepareFp8, std::array{x, w},
                NormPrepareParams{.eps = 1e-6f, .emit_norm = false, .norm_bf16 = true});
    b.Output(bad[0]);
    EXPECT_FALSE(std::move(b).Finish());
  }
}

TEST(IrTest, SwiGluSoftcapAndBlockMixHaveStrictContracts) {
  {
    Builder b;
    const auto g = b.Input(F32({8, 4}));
    const auto u = b.Input(F32({8, 4}));
    const auto y =
        b.Glu(g, u, GluParams{.kind = GluKind::kSwiGluSoftcap, .limit = 4.0f, .up_limit = 25.0f});
    b.Output(y);
    ASSERT_TRUE(std::move(b).Finish());
  }
  {
    Builder b;
    b.Glu(b.Input(F32({8, 4})), b.Input(F32({8, 4})),
          GluParams{.kind = GluKind::kSwiGluSoftcap, .limit = 4.0f, .up_limit = 0.0f});
    EXPECT_FALSE(b.ok()) << "softcap requires both positive caps";
  }
  {
    Builder b;
    b.Glu(b.Input(F32({8, 4})), b.Input(F32({8, 4})),
          GluParams{.kind = GluKind::kSwiGlu, .up_limit = 25.0f});
    EXPECT_FALSE(b.ok()) << "non-softcap GLU rejects nonzero up_limit";
  }
  {
    Builder b;
    const auto entries = b.Input(F32({16, 3, 2}));
    const auto queries = b.Input(F32({16, 2}));
    const auto y = b.Fused(FusedKind::kBlockMix, std::array{entries, queries},
                           BlockMixParams{.eps = 1e-6f})[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({16, 2, 2}).ne);
    b.Output(y);
    ASSERT_TRUE(std::move(b).Finish());
    EXPECT_TRUE(HasDecomposition(Fused(FusedKind::kBlockMix)));
  }
  {
    Builder b;
    b.Fused(FusedKind::kBlockMix, std::array{b.Input(F32({16, 3, 2})), b.Input(F32({16, 2}))},
            BlockMixParams{.eps = -1.0f});
    EXPECT_FALSE(b.ok()) << "block_mix requires non-negative finite eps";
  }
}

TEST(IrTest, BiasedAttentionHasStrictContract) {
  {
    Builder b;
    const auto q = b.Input(F32({8, 3, 4}));
    const auto k = b.Input(Dense(Encoding::kF16, ShapeOf({8, 16, 2})));
    const auto v = b.Input(Dense(Encoding::kF16, ShapeOf({8, 16, 2})));
    const auto mask = b.Input(Dense(Encoding::kF16, ShapeOf({16, 4})));
    const auto table = b.Input(F32({10, 4, 3}));
    const auto q_pos = b.Input(I32({3}));
    const auto cell_pos = b.Input(I32({16}));
    const auto sinks = b.Input(F32({4, 3}));
    const auto y = b.Fused(FusedKind::kBiasedAttention,
                           std::array{q, k, v, mask, table, q_pos, cell_pos, sinks},
                           BiasedAttnParams{.scale = 0.25f})[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({8, 4, 3}).ne);
    b.Output(y);
    ASSERT_TRUE(std::move(b).Finish());
    EXPECT_TRUE(HasDecomposition(Fused(FusedKind::kBiasedAttention)));
  }
  {
    Builder b;
    const auto q = b.Input(F32({8, 3, 4}));
    const auto k = b.Input(F32({8, 16, 2}));
    const auto v = b.Input(F32({8, 16, 2}));
    const auto mask = b.Input(F32({16, 3}));
    const auto sinks = b.Input(F32({4, 3}));
    const auto y = b.Fused(FusedKind::kBiasedAttention,
                           std::array{q, k, v, mask, TensorId{}, TensorId{}, TensorId{}, sinks},
                           BiasedAttnParams{.scale = 0.5f})[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({8, 4, 3}).ne);
    b.Output(y);
    ASSERT_TRUE(std::move(b).Finish());
  }
  {
    Builder b;
    const auto q = b.Input(F32({8, 3, 4}));
    const auto k = b.Input(F32({8, 16, 2}));
    const auto v = b.Input(F32({8, 16, 2}));
    const auto mask = b.Input(F32({16, 3}));
    b.Fused(FusedKind::kBiasedAttention, std::array{q, k, v, mask},
            BiasedAttnParams{.scale = 0.5f});
    EXPECT_FALSE(b.ok()) << "biased_attention requires rel bias or row_sinks";
  }
  {
    Builder b;
    const auto q = b.Input(F32({8, 3, 4}));
    const auto k = b.Input(F32({8, 16, 2}));
    const auto v = b.Input(F32({8, 16, 2}));
    const auto mask = b.Input(F32({16, 3}));
    const auto sinks = b.Input(F32({4, 3}));
    b.Fused(FusedKind::kBiasedAttention,
            std::array{q, k, v, mask, TensorId{}, TensorId{}, TensorId{}, sinks},
            BiasedAttnParams{.scale = 0.0f});
    EXPECT_FALSE(b.ok()) << "biased_attention requires positive finite scale";
  }
  {
    Builder b;
    const auto q = b.Input(F32({8, 3, 4}));
    const auto k = b.Input(Dense(Encoding::kF16, ShapeOf({8, 16, 2})));
    const auto v = b.Input(Dense(Encoding::kF16, ShapeOf({8, 16, 2})));
    const auto mask = b.Input(Dense(Encoding::kF16, ShapeOf({16, 4})));
    const auto states = b.Input(F32({4, 4, 3}));
    const auto q_pos = b.Input(I32({3}));
    const auto cell_pos = b.Input(I32({16}));
    const auto sinks = b.Input(F32({4, 3}));
    const auto proj = b.Input(F32({4, 10}));
    const auto y = b.Fused(FusedKind::kBiasedAttention,
                           std::array{q, k, v, mask, states, q_pos, cell_pos, sinks, proj},
                           BiasedAttnParams{.scale = 0.25f})[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({8, 4, 3}).ne);
    b.Output(y);
    ASSERT_TRUE(std::move(b).Finish());
  }
  {
    Builder b;
    const auto q = b.Input(F32({8, 3, 4}));
    const auto k = b.Input(F32({8, 16, 2}));
    const auto v = b.Input(F32({8, 16, 2}));
    const auto mask = b.Input(F32({16, 3}));
    const auto sinks = b.Input(F32({4, 3}));
    const auto proj = b.Input(F32({4, 10}));
    b.Fused(FusedKind::kBiasedAttention,
            std::array{q, k, v, mask, TensorId{}, TensorId{}, TensorId{}, sinks, proj},
            BiasedAttnParams{.scale = 0.5f});
    EXPECT_FALSE(b.ok()) << "biased_attention rel_proj requires rel_states";
  }
}

TEST(IrTest, WriteSlotsDualRmsNormConcatAndTanhGateMixContracts) {
  {
    Builder b;
    const auto r = b.Input(F32({16, 7, 4}));
    const auto v0 = b.Input(F32({16, 4}));
    const auto v1 = b.Input(F32({16, 4}));
    WriteSlotsParams params{.count = 2};
    params.slots[0] = 4;
    params.slots[1] = 2;
    const auto y = b.Fused(FusedKind::kWriteSlots, std::array{r, v0, v1}, params)[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({16, 7, 4}).ne);
    b.Output(y);
    ASSERT_TRUE(std::move(b).Finish());
    EXPECT_TRUE(HasDecomposition(Fused(FusedKind::kWriteSlots)));
  }
  {
    Builder b;
    WriteSlotsParams params{.count = 1};
    params.slots[0] = 0;
    params.slots[1] = 3;  // unused slot byte must be zero
    b.Fused(FusedKind::kWriteSlots, std::array{b.Input(F32({16, 4, 2})), b.Input(F32({16, 2}))},
            params);
    EXPECT_FALSE(b.ok());
  }
  {
    Builder b;
    const auto a = b.Input(F32({16, 3}));
    const auto c = b.Input(F32({16, 3}));
    const auto y =
        b.Fused(FusedKind::kDualRmsNormConcat, std::array{a, c}, NormParams{.eps = 1e-6f})[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({32, 3}).ne);
    b.Output(y);
    ASSERT_TRUE(std::move(b).Finish());
    EXPECT_TRUE(HasDecomposition(Fused(FusedKind::kDualRmsNormConcat)));
  }
  {
    Builder b;
    const auto x = b.Input(F32({16, 3}));
    const auto m = b.Input(F32({16, 3}));
    const auto f = b.Input(F32({16, 3}));
    const auto g = b.Input(F32({16, 3}));
    const auto y = b.Fused(FusedKind::kTanhGateMix, std::array{x, m, f, g})[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({16, 3}).ne);
    b.Output(y);
    ASSERT_TRUE(std::move(b).Finish());
    EXPECT_TRUE(HasDecomposition(Fused(FusedKind::kTanhGateMix)));
  }
  {
    Builder b;
    const auto x = b.Input(F32({128, 24, 4}));
    const auto y = b.Fused(FusedKind::kL2Clip, std::array{x},
                           L2ClipParams{.threshold = 50.0f, .eps = 1e-6f})[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({128, 24, 4}).ne);
    b.Output(y);
    ASSERT_TRUE(std::move(b).Finish());
    EXPECT_TRUE(HasDecomposition(Fused(FusedKind::kL2Clip)));
  }
  {
    Builder b;
    const auto x = b.Input(F32({16, 4}));
    const auto taps = b.Weight(F32({4, 16}), WeightRef{.role = 1});
    const auto idx = b.Input(I32({1}));
    const auto h0 = b.State(F32({48, 1}), StateRef{.tensor = 0});
    const auto h1 = b.State(F32({48, 1}), StateRef{.tensor = 1});
    const auto y =
        b.Fused(FusedKind::kShortConv, std::array{x, taps, idx, TensorId{}, TensorId{}, h0, h1},
                ShortConvParams{.scale = 0.5f, .dynamic_heads = 0, .owners = 2, .residual = 1})[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({16, 4}).ne);
    b.Output(y);
    const auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    EXPECT_TRUE(HasDecomposition(Fused(FusedKind::kShortConv)));
    EXPECT_TRUE(Expand(*built, true));
  }
  {
    Builder b;
    const auto x = b.Input(F32({32, 4}));
    const auto taps = b.Weight(F32({4, 32}), WeightRef{.role = 2});
    const auto idx = b.Input(I32({1}));
    const auto coeffs = b.Input(F32({4, 2, 4}));
    const auto addend = b.Input(F32({32, 4}));
    const auto h0 = b.State(F32({96, 1}), StateRef{.tensor = 0});
    const auto y = b.Fused(
        FusedKind::kShortConv, std::array{x, taps, idx, coeffs, addend, h0},
        ShortConvParams{.scale = 0.33333334f, .dynamic_heads = 2, .owners = 1, .residual = 1})[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({32, 4}).ne);
    b.Output(y);
    const auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    EXPECT_TRUE(Expand(*built, true));
  }
  {
    Builder b;
    const auto bcx = b.Input(F32({48, 4}));
    const auto taps = b.Weight(F32({3, 16}), WeightRef{.role = 1});
    const auto idx = b.Input(I32({1}));
    const auto h0 = b.State(F32({32, 1}), StateRef{.tensor = 0});
    const auto h1 = b.State(F32({32, 1}), StateRef{.tensor = 1});
    const auto y = b.Fused(FusedKind::kGatedShortConv, std::array{bcx, taps, idx, h0, h1},
                           GatedShortConvParams{.owners = 2, .save_bx = 0})[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({16, 4}).ne);
    b.Output(y);
    const auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    EXPECT_TRUE(HasDecomposition(Fused(FusedKind::kGatedShortConv)));
    EXPECT_TRUE(Expand(*built, true));
  }
  {
    Builder b;
    const auto bcx = b.Input(F32({48, 6}));
    const auto taps = b.Weight(F32({3, 16}), WeightRef{.role = 1});
    const auto idx = b.Input(I32({1}));
    const auto h0 = b.State(F32({32, 1}), StateRef{.tensor = 0});
    const auto h1 = b.State(F32({32, 1}), StateRef{.tensor = 1});
    const auto outs = b.Fused(FusedKind::kGatedShortConv, std::array{bcx, taps, idx, h0, h1},
                              GatedShortConvParams{.owners = 2, .save_bx = 1});
    EXPECT_EQ(b.tensor(outs[0]).shape().ne, ShapeOf({16, 6}).ne);
    EXPECT_EQ(b.tensor(outs[1]).shape().ne, ShapeOf({16, 6}).ne);
    b.Output(outs[0]);
    b.Output(outs[1]);
    const auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    EXPECT_TRUE(Expand(*built, true));
  }
  {
    Builder b;
    const auto x = b.Input(F32({64, 2}));
    const auto m = b.Input(F32({64, 2}));
    const auto down = b.Input(F32({16, 2}));
    const auto forget_w = b.Weight(
        format::TensorFormat{.encoding = format::Encoding::kBF16, .shape = ShapeOf({16, 64})},
        WeightRef{.role = 1});
    const auto gain_w = b.Weight(
        format::TensorFormat{.encoding = format::Encoding::kBF16, .shape = ShapeOf({16, 64})},
        WeightRef{.role = 2});
    const auto y =
        b.Fused(FusedKind::kDualGateProjTanhMix, std::array{x, m, down, forget_w, gain_w})[0];
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({64, 2}).ne);
    b.Output(y);
    const auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    EXPECT_TRUE(HasDecomposition(Fused(FusedKind::kDualGateProjTanhMix)));
    EXPECT_TRUE(Expand(*built, true));
  }
}

}  // namespace
}  // namespace llmp::ir
