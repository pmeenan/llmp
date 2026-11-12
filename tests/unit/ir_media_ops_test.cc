// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The IR's media operations (I1; ir/op.h, op_traits.inc, ir/signal.h): the
// reference executor's direct definitions and their primitive
// decompositions against upstream PyTorch and Hugging Face transformers
// (media_ops_cases.h's golden, tools/reference/media_ops_golden.py), the
// composites against their decompositions over a wider sweep, and the
// shape and parameter rules' refusals.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/infer.h"
#include "ir/op.h"
#include "ir/signal.h"
#include "kernels/reference/exec.h"
#include "media_ops_cases.h"

namespace llmp::ir {
namespace {

using format::Encoding;
namespace ref = kernels::reference;
namespace mc = test_media;

// Written before the first comparison ran (I1, 2026-11-03): every value of
// both graphs within 2e-5 of upstream's, relative above magnitude one. The
// direct definitions round once to F32; the decompositions round each
// intermediate (taps, gates, frames) to F32, and the HF rotations form
// their angles in F32 as GGML's do, a little differently.
constexpr double kBound = 2e-5;

format::TensorFormat F32Of(std::initializer_list<std::uint64_t> ne) {
  return Dense(Encoding::kF32, ShapeOf(ne));
}

double Gap(std::span<const float> got, std::span<const double> want) {
  if (got.size() != want.size()) return INFINITY;
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double gap =
        std::fabs(static_cast<double>(got[i]) - want[i]) / std::max(1.0, std::fabs(want[i]));
    worst = std::isnan(gap) ? INFINITY : std::max(worst, gap);
  }
  return worst;
}

std::vector<float> RunReference(const Graph& graph, const mc::Bindings& bind,
                                std::span<const TensorId> map, TensorId out) {
  const auto at = [&](TensorId id) { return map.empty() ? id : map[id.v]; };
  auto exec = ref::Executor::Create(graph);
  EXPECT_TRUE(exec) << exec.error().detail;
  if (!exec) return {};
  for (const auto& [id, values] : bind.values) EXPECT_TRUE(exec->BindValues(at(id), values));
  for (const auto& [id, ints] : bind.ints) EXPECT_TRUE(exec->BindInts(at(id), ints));
  auto ran = exec->Run();
  EXPECT_TRUE(ran) << ran.error().detail;
  if (!ran) return {};
  auto values = exec->Values(at(out));
  EXPECT_TRUE(values);
  return values ? *values : std::vector<float>{};
}

TEST(IrMediaOpsTest, GoldenCasesMatchUpstreamDirectlyAndDecomposed) {
  auto cases = mc::LoadMediaCases();
  ASSERT_TRUE(cases) << cases.error();
  ASSERT_EQ(cases->size(), 20U);
  for (const mc::MediaCase& c : *cases) {
    SCOPED_TRACE(c.name);
    auto built = mc::BuildMediaCase(c);
    ASSERT_TRUE(built) << built.error();
    const auto direct = RunReference(built->graph, built->bind, {}, built->out);
    EXPECT_LE(Gap(direct, c.output.expected), kBound) << "direct";
    // The primitive fallback: every composite and fused node decomposed.
    auto expanded = ExpandWithMap(built->graph, true);
    ASSERT_TRUE(expanded) << expanded.error().detail;
    for (const Node& n : expanded->graph.nodes()) {
      EXPECT_NE(n.key.op, Op::kFused);
      EXPECT_FALSE(HasDecomposition(n.key)) << OpKeyName(n.key);
    }
    const auto decomposed = RunReference(expanded->graph, built->bind, expanded->map, built->out);
    EXPECT_LE(Gap(decomposed, c.output.expected), kBound) << "decomposed";
  }
}

// One composite node over random inputs, directly and decomposed.
void Compare(Builder& b, TensorId out, std::span<const TensorId> inputs, std::uint32_t seed,
             const std::string& what) {
  SCOPED_TRACE(what);
  b.Output(out);
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g) << g.error().detail;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  mc::Bindings bind;
  for (const TensorId id : inputs) {
    std::vector<float> v(Elements(g->tensor(id).shape()));
    for (float& x : v) x = u(rng);
    bind.values.emplace_back(id, std::move(v));
  }
  const auto direct = RunReference(*g, bind, {}, g->outputs()[0]);
  auto expanded = ExpandWithMap(*g, true);
  ASSERT_TRUE(expanded) << expanded.error().detail;
  const auto decomposed = RunReference(expanded->graph, bind, expanded->map, g->outputs()[0]);
  const std::vector<double> want(direct.begin(), direct.end());
  ASSERT_FALSE(direct.empty());
  EXPECT_LE(Gap(decomposed, want), 1e-5);
}

TEST(IrMediaOpsTest, ConvolutionsAndPaddingMatchTheirDecompositions) {
  std::uint32_t seed = 1;
  for (const std::uint32_t groups : {1U, 2U, 3U, 6U}) {
    for (const std::uint32_t stride : {1U, 2U, 3U}) {
      for (const std::uint32_t dilation : {1U, 2U}) {
        for (const std::uint32_t padding : {0U, 1U, 4U}) {
          for (const bool bias : {false, true}) {
            const std::uint64_t t = 13, ic = 6, oc = groups == 6 ? 6U : 12U, k = 3, n = 2;
            {
              Builder b;
              const TensorId w = b.Input(F32Of({k, ic / groups, oc}));
              const TensorId x = b.Input(F32Of({t, ic, n}));
              const TensorId bi = bias ? b.Input(F32Of({oc})) : TensorId{};
              const TensorId y = b.Conv1d(w, x, bi,
                                          Conv1dParams{.stride = stride,
                                                       .padding = padding,
                                                       .dilation = dilation,
                                                       .groups = groups});
              std::vector<TensorId> in{w, x};
              if (bias) in.push_back(bi);
              Compare(b, y, in, seed++,
                      std::format("conv1d g{} s{} d{} p{} b{}", groups, stride, dilation, padding,
                                  bias));
            }
            for (std::uint32_t op = 0; op < std::max(stride, dilation); ++op) {
              const std::uint64_t ti = 5;
              if ((ti - 1) * stride + dilation * (k - 1) + op + 1 <= 2 * padding) continue;
              Builder b;
              const TensorId w = b.Input(F32Of({k, oc / groups, ic}));
              const TensorId x = b.Input(F32Of({ti, ic, n}));
              const TensorId bi = bias ? b.Input(F32Of({oc})) : TensorId{};
              const TensorId y = b.ConvTranspose1d(w, x, bi,
                                                   ConvTranspose1dParams{.stride = stride,
                                                                         .padding = padding,
                                                                         .output_padding = op,
                                                                         .dilation = dilation,
                                                                         .groups = groups});
              std::vector<TensorId> in{w, x};
              if (bias) in.push_back(bi);
              Compare(b, y, in, seed++,
                      std::format("conv_transpose1d g{} s{} d{} p{} op{} b{}", groups, stride,
                                  dilation, padding, op, bias));
            }
          }
        }
      }
    }
  }
  for (const auto mode : {PadMode::kConstant, PadMode::kReflect}) {
    for (std::size_t axis = 0; axis < 4; ++axis) {
      Builder b;
      const TensorId x = b.Input(F32Of({5, 4, 3, 3}));
      PadParams p{.mode = mode, .value = mode == PadMode::kConstant ? -1.5F : 0.0F};
      p.lo.at(axis) = 2;
      p.hi.at(axis) = axis == 3 ? 0 : 1;
      p.lo.at((axis + 1) % 4) = 1;
      Compare(
          b, b.Pad(x, p), std::array{x}, seed++,
          std::format("pad {} axis {}", mode == PadMode::kConstant ? "constant" : "reflect", axis));
    }
  }
  // A strided view (time 3 to 13 of wider rows) as the input.
  Builder b;
  const TensorId wide = b.Input(F32Of({20, 4, 2}));
  const TensorId x = b.View(wide, ShapeOf({11, 4, 2}), {4, 80, 320, 640}, 12);
  const TensorId kernel = b.Input(F32Of({3, 4, 6}));
  Compare(
      b,
      b.Conv1d(kernel, x, {}, Conv1dParams{.stride = 2, .padding = 1, .dilation = 1, .groups = 1}),
      std::array{wide, kernel}, seed++, "conv1d over a strided view");
}

TEST(IrMediaOpsTest, LstmDecomposesOverDirectionsAndStates) {
  // The fused kind's meaning is its decomposition (the golden holds it to
  // nn.LSTM); here: its shape rules and that every step's h is placed at
  // its own t in both directions.
  for (const bool reverse : {false, true}) {
    Builder b;
    const TensorId xp = b.Input(F32Of({16, 5, 2}));
    const TensorId w = b.Input(F32Of({4, 16}));
    const TensorId y = b.Fused(FusedKind::kLstm, std::array{xp, w},
                               LstmParams{.reverse = reverse, .hidden = 4})[0];
    ASSERT_TRUE(b.ok()) << b.error()->detail;
    EXPECT_EQ(b.tensor(y).shape().ne, ShapeOf({4, 5, 2}).ne);
    b.Output(y);
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g);
    // With w = 0 each step is independent: h_t from xp[:, t] alone.
    mc::Bindings bind;
    std::vector<float> gates(16 * 5 * 2);
    for (std::size_t i = 0; i < gates.size(); ++i) gates[i] = 0.01F * static_cast<float>(i % 37);
    bind.values.emplace_back(xp, gates);
    bind.values.emplace_back(w, std::vector<float>(64, 0.0F));
    const auto got = RunReference(*g, bind, {}, g->outputs()[0]);
    ASSERT_EQ(got.size(), 40U);
    const auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    for (std::size_t s = 0; s < 2; ++s) {
      for (std::size_t t = 0; t < 5; ++t) {
        // The step's c: from zero after the first step taken; later steps
        // carry c, so only the first step taken is checked exactly.
        const std::size_t first = reverse ? 4 : 0;
        if (t != first) continue;
        for (std::size_t j = 0; j < 4; ++j) {
          const auto z = [&](std::size_t gate) {
            return static_cast<double>(gates[(s * 80) + (t * 16) + (gate * 4) + j]);
          };
          const double c = sig(z(0)) * std::tanh(z(2));
          EXPECT_NEAR(got[(s * 20) + (t * 4) + j], sig(z(3)) * std::tanh(c), 1e-6);
        }
      }
    }
  }
}

TEST(IrMediaOpsTest, ShapeAndParameterRulesRefuse) {
  const auto refused = [](auto&& build) {
    Builder b;
    build(b);
    return !b.ok();
  };
  // Groups that do not divide, a kernel group axis that is not IC / g, a
  // kernel wider than the padded input.
  EXPECT_TRUE(refused([](Builder& b) {
    b.Conv1d(b.Input(F32Of({3, 2, 5})), b.Input(F32Of({9, 4})), {}, Conv1dParams{.groups = 2});
  }));
  EXPECT_TRUE(refused([](Builder& b) {
    b.Conv1d(b.Input(F32Of({3, 4, 4})), b.Input(F32Of({9, 4})), {}, Conv1dParams{.groups = 2});
  }));
  EXPECT_TRUE(refused([](Builder& b) {
    b.Conv1d(b.Input(F32Of({7, 4, 4})), b.Input(F32Of({5, 4})), {}, Conv1dParams{.padding = 0});
  }));
  EXPECT_FALSE(refused([](Builder& b) {
    b.Conv1d(b.Input(F32Of({7, 4, 4})), b.Input(F32Of({5, 4})), {}, Conv1dParams{.padding = 1});
  }));
  EXPECT_TRUE(refused([](Builder& b) {
    b.Conv1d(b.Input(F32Of({3, 4, 4})), b.Input(F32Of({9, 4})), {}, Conv1dParams{.stride = 0});
  }));
  // A bias not one per output channel.
  EXPECT_TRUE(refused([](Builder& b) {
    b.Conv1d(b.Input(F32Of({3, 4, 4})), b.Input(F32Of({9, 4})), b.Input(F32Of({5})), {});
  }));
  // PyTorch's output padding bound, and a padding that crops everything.
  EXPECT_TRUE(refused([](Builder& b) {
    b.ConvTranspose1d(b.Input(F32Of({3, 2, 4})), b.Input(F32Of({5, 4})), {},
                      ConvTranspose1dParams{.stride = 2, .output_padding = 2});
  }));
  EXPECT_FALSE(refused([](Builder& b) {
    b.ConvTranspose1d(b.Input(F32Of({3, 2, 4})), b.Input(F32Of({5, 4})), {},
                      ConvTranspose1dParams{.stride = 2, .output_padding = 1});
  }));
  EXPECT_TRUE(refused([](Builder& b) {
    b.ConvTranspose1d(b.Input(F32Of({1, 2, 4})), b.Input(F32Of({1, 4})), {},
                      ConvTranspose1dParams{.padding = 1});
  }));
  EXPECT_TRUE(refused([](Builder& b) {
    b.ConvTranspose1d(b.Input(F32Of({3, 2, 5})), b.Input(F32Of({5, 4})), {}, {});
  }));
  // A reflection past the axis, a value to reflect, an unknown mode.
  EXPECT_TRUE(refused([](Builder& b) {
    PadParams p{.mode = PadMode::kReflect};
    p.lo[0] = 4;
    b.Pad(b.Input(F32Of({4, 2})), p);
  }));
  EXPECT_TRUE(refused([](Builder& b) {
    PadParams p{.mode = PadMode::kReflect, .value = 1.0F};
    p.lo[0] = 1;
    b.Pad(b.Input(F32Of({4, 2})), p);
  }));
  EXPECT_TRUE(refused([](Builder& b) {
    PadParams p{.mode = static_cast<PadMode>(2)};
    b.Pad(b.Input(F32Of({4, 2})), p);
  }));
  EXPECT_TRUE(refused([](Builder& b) {
    b.Unary(b.Input(F32Of({4})), static_cast<UnaryFn>(static_cast<int>(kLastUnaryFn) + 1));
  }));
  // An LSTM of no hidden units, or whose recurrence is not [H, 4H].
  EXPECT_TRUE(refused([](Builder& b) {
    b.Fused(FusedKind::kLstm, std::array{b.Input(F32Of({16, 5})), b.Input(F32Of({4, 16}))},
            LstmParams{.hidden = 0});
  }));
  EXPECT_TRUE(refused([](Builder& b) {
    b.Fused(FusedKind::kLstm, std::array{b.Input(F32Of({16, 5})), b.Input(F32Of({16, 4}))},
            LstmParams{.hidden = 4});
  }));
}

TEST(IrMediaOpsTest, IstftConstantsRefuseAVanishingEnvelope) {
  const std::vector<float> zero(8, 0.0F);
  EXPECT_FALSE(MakeIstftConstants(8, 2, zero, 4));
  std::vector<float> ones(8, 1.0F);
  EXPECT_FALSE(MakeIstftConstants(8, 9, ones, 4));  // a hop past the frame
  EXPECT_FALSE(MakeIstftConstants(8, 2, std::span(ones).first(7), 4));
  auto k = MakeIstftConstants(8, 2, ones, 4);
  ASSERT_TRUE(k);
  EXPECT_EQ(k->envelope.size(), 2U * 3U);  // hop · (frames - 1)
  EXPECT_EQ(k->basis.size(), 2U * 5U * 8U);
}

}  // namespace
}  // namespace llmp::ir
