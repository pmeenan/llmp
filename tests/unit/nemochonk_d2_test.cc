// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unit tests for Pre-M4 Stream D, Chunk D2: shared NemoChonk components
// (wide.read/write, shortcut latent ffn.moe + clamped relu2, rectangular
// Householder-3 attention.gdn + norm_before_gate=false + FP32 ReplaySSM,
// attention.dsa with UE8M0 ceiling scales + affine LayerNorm) and the
// PackMxfp4Block import streaming route.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/step.h"
#include "format/encoding.h"
#include "import/indexed_parts.h"
#include "import/mistral_quant.h"
#include "import/normalize.h"
#include "import/route.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "spec/spec.h"

namespace {

using namespace llmp;
using namespace llmp::components;

struct ParamKv {
  std::string key;
  spec::ParamValue val;
  ParamKv(std::string_view k, std::int64_t v) : key(k), val(v) {}
  ParamKv(std::string_view k, double v) : key(k), val(v) {}
  ParamKv(std::string_view k, bool v) : key(k), val(v) {}
  ParamKv(std::string_view k, const char* v) : key(k), val(std::string(v)) {}
  ParamKv(std::string_view k, std::string_view v) : key(k), val(std::string(v)) {}
};

std::expected<Params, std::string> ReadParams(const ComponentDef& def,
                                              std::initializer_list<ParamKv> items) {
  spec::ComponentRef ref{.kind = std::string(def.kind), .version = def.version};
  for (const auto& item : items) {
    ref.params.push_back({.name = item.key, .value = item.val});
  }
  std::ranges::sort(ref.params, {}, &spec::Param::name);
  return Params::Of(def.params, ref);
}

float RoundBf16Host(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7F800000U) == 0x7F800000U) {
    if ((bits & 0x007FFFFFU) != 0U) bits |= 0x00400000U;
    bits &= 0xFFFF0000U;
  } else {
    bits = (bits + (0x00007FFFU + ((bits >> 16U) & 1U))) & 0xFFFF0000U;
  }
  float out = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

double SigmoidD(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double SiluD(double x) { return x / (1.0 + std::exp(-x)); }
double SoftplusD(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }

double ClampedRelu2D(double x, float c) {
  const float clamped = c * std::tanh(static_cast<float>(x) / c);
  const double r = std::max(0.0, static_cast<double>(RoundBf16Host(clamped)));
  return r * r;
}

// ------------------------------------------------------------ Wide residuals

TEST(NemoChonkD2, WideResidualReadWriteAndShortcut) {
  const ComponentDef* read_def = Find("wide.read", 1);
  const ComponentDef* write_def = Find("wide.write", 1);
  const ComponentDef* hc_def = Find("residual.hc", 1);
  ASSERT_NE(read_def, nullptr);
  ASSERT_NE(write_def, nullptr);
  ASSERT_NE(hc_def, nullptr);

  StageFacts stage{.width = 4, .streams = 3};
  auto read_p = ReadParams(*read_def, {{"eps", 1e-5}, {"shortcut", true}});
  ASSERT_TRUE(read_p.has_value()) << read_p.error();
  Instance read_in{.def = read_def, .params = *read_p, .stage = stage, .site = Site::kLayer};
  ASSERT_TRUE(read_def->shapes(read_in).has_value());

  // Verify independent sigmoids (NOT softmax, NOT /3) + BF16 rounding + shortcut.
  RefIO io;
  io.instance = &read_in;
  io.segments = {{.rows = 1, .outputs = 1}};
  io.residual = {
      1.0,  2.0,  -1.0, 0.5,   // stream 0
      -0.5, 1.5,  3.0,  -2.0,  // stream 1
      2.5,  -1.0, 0.25, 1.0,   // stream 2
  };
  const std::vector<float> rl{0.0F, 1.0F, -1.0F};
  const std::vector<float> nw{1.0F, 2.0F, 0.5F, 1.5F};
  const std::vector<float> srl{2.0F, -2.0F, 0.5F};
  const std::vector<float> snw{0.5F, 1.0F, 2.0F, 1.0F};
  io.weights = {rl, nw, srl, snw};

  ASSERT_TRUE(read_def->reference(io).has_value());
  ASSERT_EQ(io.stream.size(), 4U);
  ASSERT_EQ(io.carry.size(), 4U);

  auto expected_read = [&](const std::vector<float>& logits, const std::vector<float>& w) {
    std::vector<double> m(4, 0.0);
    double ss = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
      double acc = 0.0;
      for (std::size_t s = 0; s < 3; ++s) {
        const double a = RoundBf16Host(static_cast<float>(SigmoidD(logits[s])));
        acc += a * io.residual[(s * 4) + i];
      }
      m[i] = RoundBf16Host(static_cast<float>(acc));
      ss += m[i] * m[i];
    }
    const double inv = 1.0 / std::sqrt((ss / 4.0) + 1e-5);
    for (std::size_t i = 0; i < 4; ++i) m[i] = m[i] * inv * w[i];
    return m;
  };
  const auto want_stream = expected_read(rl, nw);
  const auto want_carry = expected_read(srl, snw);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(io.stream[i], want_stream[i], 1e-6);
    EXPECT_NEAR(io.carry[i], want_carry[i], 1e-6);
  }
  // Confirm independent sigmoids != softmax-weighted sum.
  EXPECT_GT(std::fabs(SigmoidD(rl[0]) + SigmoidD(rl[1]) + SigmoidD(rl[2]) - 1.0), 0.1);

  // Verify wide.write retention & BF16 rounding.
  auto write_p = ReadParams(*write_def, {{"max_forget", 0.1}});
  ASSERT_TRUE(write_p.has_value()) << write_p.error();
  Instance write_in{.def = write_def, .params = *write_p, .stage = stage, .site = Site::kLayer};
  RefIO wio;
  wio.instance = &write_in;
  wio.segments = {{.rows = 1, .outputs = 1}};
  const std::vector<double> r0 = io.residual;
  wio.residual = r0;
  wio.stream = {0.5, -1.0, 2.0, -0.25};
  const std::vector<float> wl{0.0F, 0.5F, -0.5F};
  const std::vector<float> retl{-2.0F, 0.0F, 2.0F};
  wio.weights = {wl, retl};
  ASSERT_TRUE(write_def->reference(wio).has_value());
  for (std::size_t s = 0; s < 3; ++s) {
    const double ws = 2.0 * SigmoidD(wl[s]);
    const double rho = 1.0 - (0.1 * SigmoidD(-retl[s]));
    for (std::size_t i = 0; i < 4; ++i) {
      const double want =
          RoundBf16Host(static_cast<float>((rho * r0[(s * 4) + i]) + (ws * wio.stream[i])));
      EXPECT_DOUBLE_EQ(wio.residual[(s * 4) + i], want);
    }
  }
}

// -------------------------------------------- Clamped relu2 & Shortcut MoE

TEST(NemoChonkD2, ClampedRelu2DenseFfn) {
  const ComponentDef* ffn_def = Find("ffn.glu", 1);
  ASSERT_NE(ffn_def, nullptr);
  StageFacts stage{.width = 2};

  // Valid ungated relu2 with clamp_scale=16.0.
  auto p_clamped = ReadParams(*ffn_def, {{"placement", "bare"},
                                         {"eps", 1e-5},
                                         {"activation", "relu2"},
                                         {"hidden", std::int64_t{4}},
                                         {"gated", false},
                                         {"ungated", true},
                                         {"clamp_scale", 16.0}});
  ASSERT_TRUE(p_clamped.has_value()) << p_clamped.error();
  Instance in_c{.def = ffn_def, .params = *p_clamped, .stage = stage, .site = Site::kLayer};
  ASSERT_TRUE(ffn_def->shapes(in_c).has_value());

  // Gated relu2 with clamp_scale>0 is honestly rejected.
  auto p_bad = ReadParams(*ffn_def, {{"placement", "bare"},
                                     {"eps", 1e-5},
                                     {"activation", "relu2"},
                                     {"hidden", std::int64_t{4}},
                                     {"gated", true},
                                     {"ungated", false},
                                     {"clamp_scale", 16.0}});
  ASSERT_TRUE(p_bad.has_value());
  Instance in_bad{.def = ffn_def, .params = *p_bad, .stage = stage, .site = Site::kLayer};
  EXPECT_FALSE(ffn_def->shapes(in_bad).has_value());

  // Verify numeric clamp against huge input (50 -> ~16^2=256, NOT 2500!).
  RefIO io;
  io.instance = &in_c;
  io.segments = {{.rows = 1, .outputs = 1}};
  io.stream = {50.0, -50.0};
  // up [2, 4], down [4, 2] identity-ish.
  std::vector<float> up{1, 0, -1, 0, 0, 1, 0, -1};
  std::vector<float> down{1, 0, 0, 0, 0, 1, 0, 0};
  io.weights.resize(7);
  io.weights[2] = up;    // kUp
  io.weights[3] = down;  // kDown
  ASSERT_TRUE(ffn_def->reference(io).has_value());
  EXPECT_NEAR(io.stream[0], ClampedRelu2D(50.0, 16.0), 1e-5);
  EXPECT_NEAR(io.stream[1], 0.0, 1e-6);  // negative clamped -> relu -> 0
  EXPECT_LT(io.stream[0], 260.0);        // far below unclamped 2500
}

TEST(NemoChonkD2, ShortcutLatentMoeAndPostReductionNorm) {
  const ComponentDef* moe_def = Find("ffn.moe", 1);
  ASSERT_NE(moe_def, nullptr);
  StageFacts stage{.width = 4};
  auto p = ReadParams(*moe_def, {{"placement", "normed"},
                                 {"eps", 1e-5},
                                 {"activation", "relu2"},
                                 {"hidden", std::int64_t{2}},
                                 {"experts", std::int64_t{4}},
                                 {"used", std::int64_t{2}},
                                 {"expert_hidden", std::int64_t{2}},
                                 {"latent_dim", std::int64_t{2}},
                                 {"router", "sigmoid_topk"},
                                 {"router_input", "stream"},
                                 {"normalize", true},
                                 {"route_scale", 3.16},
                                 {"router_f32", true},
                                 {"router_bias", true},
                                 {"ungated", true},
                                 {"clamp_scale", 16.0},
                                 {"latent_rms_norm", true},
                                 {"shortcut_routed", true}});
  ASSERT_TRUE(p.has_value()) << p.error();
  Instance in{.def = moe_def, .params = *p, .stage = stage, .site = Site::kLayer};
  auto shapes = moe_def->shapes(in);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();

  // Check latent_rms_norm requires latent_dim > 0.
  auto p_nolat = ReadParams(*moe_def, {{"placement", "normed"},
                                       {"eps", 1e-5},
                                       {"activation", "relu2"},
                                       {"experts", std::int64_t{4}},
                                       {"used", std::int64_t{2}},
                                       {"expert_hidden", std::int64_t{2}},
                                       {"router", "sigmoid_topk"},
                                       {"router_input", "stream"},
                                       {"ungated", true},
                                       {"latent_rms_norm", true}});
  ASSERT_TRUE(p_nolat.has_value());
  Instance in_nolat{.def = moe_def, .params = *p_nolat, .stage = stage, .site = Site::kLayer};
  EXPECT_FALSE(moe_def->shapes(in_nolat).has_value());

  // Build deterministic weights (28 roles in ffn.moe; kLatentNorm is index 27).
  RefIO io;
  io.instance = &in;
  io.segments = {{.rows = 1, .outputs = 1}};
  io.weights.resize(28);
  io.weights[0] = {1, 1, 1, 1};                                      // kNorm
  io.weights[2] = {0.5, 0, 0, 0, 0, 0.5, 0, 0};                      // kUp (shared) [4, 2]
  io.weights[3] = {1, 0, 0, 1, 0, 0, 0, 0};                          // kDown (shared) [2, 4]
  io.weights[5] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};  // kRouter [4, 4]
  io.weights[10].assign(4 * 2 * 2, 0.25F);                           // kUpExperts [2, 2, 4]
  io.weights[11].assign(4 * 2 * 2, 0.5F);                            // kDownExperts [2, 2, 4]
  io.weights[19] = {0.0F, 0.5F, 0.0F, -0.5F};                        // kRouterBias [4]
  io.weights[20] = {1, 0, 0, 0, 0, 1, 0, 0};                         // kLatentIn [4, 2]
  io.weights[21] = {1, 0, 0, 1, 0, 0, 0, 0};                         // kLatentOut [2, 4]
  io.weights[27] = {2.0F, 3.0F};                                     // kLatentNorm [2]

  // Case 1: vary stream (shared branch) while carry (routed branch) stays fixed.
  io.stream = {0.0, 0.0, 0.0, 0.0};
  io.carry = {1.0, 2.0, 0.5, -0.5};
  RefIO io_zero_shared = io;
  ASSERT_TRUE(moe_def->reference(io_zero_shared).has_value());

  // Because latent_norm = {2, 3} is applied post-reduction on equal channels,
  // normalized latent outputs before kLatentOut are exactly {2, 3}!
  EXPECT_NEAR(io_zero_shared.stream[0], 2.0, 1e-4);
  EXPECT_NEAR(io_zero_shared.stream[1], 3.0, 1e-4);
  EXPECT_NEAR(io_zero_shared.stream[2], 0.0, 1e-6);
  EXPECT_NEAR(io_zero_shared.stream[3], 0.0, 1e-6);

  // Now change stream (should add shared expert delta without altering routed output).
  RefIO io_with_shared = io;
  io_with_shared.stream = {2.0, 0.0, 0.0, 0.0};
  ASSERT_TRUE(moe_def->reference(io_with_shared).has_value());
  // Shared input is RMSNorm({2,0,0,0}) = {2,0,0,0}; u = {1, 0}; relu2 = {1, 0}; out[0] += 1.0!
  EXPECT_NEAR(io_with_shared.stream[0] - io_zero_shared.stream[0], 1.0, 1e-4);
  EXPECT_NEAR(io_with_shared.stream[1] - io_zero_shared.stream[1], 0.0, 1e-4);

  // Missing carry is honestly refused.
  RefIO io_no_carry = io;
  io_no_carry.carry.clear();
  EXPECT_FALSE(moe_def->reference(io_no_carry).has_value());
}

TEST(NemoChonkD2, WideReadEmitAndClampedRelu2AvoidSoftcap) {
  // wide.read Emit() must succeed without params.Norm() abort on both layer
  // shortcut and kFinalNorm gather (setting narrowed=true).
  const ComponentDef* read_def = Find("wide.read", 1);
  ASSERT_NE(read_def, nullptr);
  const StageFacts w_stage{.width = 32, .context = 4096, .streams = 3};
  const planner::StepShape layer_shape{.segments = {{.slot = 0, .rows = 3, .outputs = 3}}};
  const planner::StepShape head_shape{.segments = {{.slot = 0, .rows = 3, .outputs = 1}}};
  const std::vector<format::TensorFormat> read_fmts{
      ir::Dense(format::Encoding::kF32, ir::ShapeOf({3})),
      ir::Dense(format::Encoding::kBF16, ir::ShapeOf({32})),
      ir::Dense(format::Encoding::kF32, ir::ShapeOf({3})),
      ir::Dense(format::Encoding::kBF16, ir::ShapeOf({32})),
  };
  {
    spec::ComponentRef ref{
        .kind = "wide.read",
        .version = 1,
        .params = {{.name = "eps", .value = 1e-5}, {.name = "shortcut", .value = true}}};
    auto in = MakeInstance(ref, w_stage, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    auto built = BuildComponent(*in, layer_shape, read_fmts, {}, {.residual = true});
    ASSERT_TRUE(built.has_value()) << built.error();
    EXPECT_TRUE(built->stream_out.valid());
    EXPECT_TRUE(built->carry_out.valid());
    EXPECT_EQ(built->step.graph.tensor(built->stream_out).ne(1), 3U);
  }
  {
    spec::ComponentRef ref{.kind = "wide.read",
                           .version = 1,
                           .params = {{.name = "eps", .value = 1e-5},
                                      {.name = "gather", .value = true},
                                      {.name = "shortcut", .value = false}}};
    auto in = MakeInstance(ref, w_stage, Site::kFinalNorm, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    auto built = BuildComponent(*in, head_shape, read_fmts, {}, {.residual = true});
    ASSERT_TRUE(built.has_value()) << built.error();
    EXPECT_TRUE(built->stream_out.valid());
    EXPECT_EQ(built->step.graph.tensor(built->stream_out).ne(1), 1U);
  }

  // Clamped relu2 in ffn.glu and ffn.moe must NOT emit Op::kSoftcap; it must
  // emit Scale -> Tanh -> Scale (matching blocks.cc final softcap).
  auto has_softcap = [](const ir::Graph& g) {
    return std::ranges::any_of(g.nodes(),
                               [](const ir::Node& n) { return n.key.op == ir::Op::kSoftcap; });
  };
  auto has_tanh = [](const ir::Graph& g) {
    return std::ranges::any_of(g.nodes(), [](const ir::Node& n) {
      if (n.key.op != ir::Op::kUnary) return false;
      ir::UnaryParams p{};
      std::memcpy(&p, n.params.data(), sizeof(p));
      return p.fn == ir::UnaryFn::kTanh;
    });
  };
  {
    spec::ComponentRef ref{.kind = "ffn.glu",
                           .version = 1,
                           .params = {{.name = "activation", .value = std::string("relu2")},
                                      {.name = "clamp_scale", .value = 16.0},
                                      {.name = "eps", .value = 1e-5},
                                      {.name = "gated", .value = false},
                                      {.name = "hidden", .value = std::int64_t{64}},
                                      {.name = "placement", .value = std::string("pre")},
                                      {.name = "ungated", .value = true}}};
    std::ranges::sort(ref.params, {}, &spec::Param::name);
    auto in = MakeInstance(ref, {.width = 32, .context = 4096}, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const std::vector<format::TensorFormat> fmts{
        ir::Dense(format::Encoding::kBF16, ir::ShapeOf({32})),
        ir::Dense(format::Encoding::kF32, ir::ShapeOf({32, 64})),
        ir::Dense(format::Encoding::kF32, ir::ShapeOf({32, 64})),
        ir::Dense(format::Encoding::kF32, ir::ShapeOf({64, 32})),
        ir::Dense(format::Encoding::kBF16, ir::ShapeOf({32})),
    };
    auto built = BuildComponent(*in, layer_shape, fmts, {});
    ASSERT_TRUE(built.has_value()) << built.error();
    EXPECT_FALSE(has_softcap(built->step.graph));
    EXPECT_TRUE(has_tanh(built->step.graph));
  }
  {
    spec::ComponentRef ref{.kind = "ffn.moe",
                           .version = 1,
                           .params = {{.name = "activation", .value = std::string("relu2")},
                                      {.name = "clamp_scale", .value = 16.0},
                                      {.name = "eps", .value = 1e-5},
                                      {.name = "expert_hidden", .value = std::int64_t{32}},
                                      {.name = "experts", .value = std::int64_t{4}},
                                      {.name = "hidden", .value = std::int64_t{32}},
                                      {.name = "latent_dim", .value = std::int64_t{32}},
                                      {.name = "latent_rms_norm", .value = true},
                                      {.name = "normalize", .value = true},
                                      {.name = "placement", .value = std::string("normed")},
                                      {.name = "route_scale", .value = 3.16},
                                      {.name = "router", .value = std::string("sigmoid_topk")},
                                      {.name = "router_bias", .value = true},
                                      {.name = "router_f32", .value = true},
                                      {.name = "router_input", .value = std::string("stream")},
                                      {.name = "shortcut_routed", .value = true},
                                      {.name = "ungated", .value = true},
                                      {.name = "used", .value = std::int64_t{2}}}};
    std::ranges::sort(ref.params, {}, &spec::Param::name);
    auto in = MakeInstance(ref, {.width = 32, .context = 4096}, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const format::TensorFormat dummy = ir::Dense(format::Encoding::kF32, ir::ShapeOf({1}));
    std::vector<format::TensorFormat> fmts(in->def->roles.size(), dummy);
    for (const auto& r : *in->def->shapes(*in)) {
      format::Shape sh;
      sh.rank = r.rank;
      for (std::uint8_t d = 0; d < r.rank; ++d) sh.ne[d] = r.ne[d];
      fmts[r.role] = ir::Dense(format::Encoding::kF32, sh);
    }
    auto built = BuildComponent(*in, layer_shape, fmts, {}, {.carry = 32});
    ASSERT_TRUE(built.has_value()) << built.error();
    EXPECT_FALSE(has_softcap(built->step.graph));
    EXPECT_TRUE(has_tanh(built->step.graph));
  }
}

// --------------------------------------------------- PackMxfp4Block import route

TEST(NemoChonkD2, PackMxfp4BlocksStreamingRouteOddChunks) {
  constexpr std::size_t kBlocks = 4;
  std::vector<std::byte> packed(kBlocks * import::kMxfp4PackedBytesPerBlock);
  auto scales = std::make_shared<std::vector<std::uint8_t>>(kBlocks);
  for (std::size_t b = 0; b < kBlocks; ++b) {
    (*scales)[b] = static_cast<std::uint8_t>(125 + b);
    for (std::size_t i = 0; i < import::kMxfp4PackedBytesPerBlock; ++i) {
      packed[(b * import::kMxfp4PackedBytesPerBlock) + i] = std::byte{
          static_cast<std::uint8_t>(((b * 3 + i) & 0xFU) | (((b * 5 + i + 7) & 0xFU) << 4U))};
    }
  }

  auto plan = import::PartRoutePlan::MistralMxfp4Blocks(packed.size(), scales);
  ASSERT_TRUE(plan.has_value()) << plan.error().reason;
  EXPECT_EQ(plan->input_bytes(), packed.size());
  EXPECT_EQ(plan->output_bytes(), kBlocks * import::kMxfp4GgmlBlockBytes);

  std::vector<std::byte> workspace(plan->workspace_bytes());
  auto exec = plan->Start(workspace);
  ASSERT_TRUE(exec.has_value()) << exec.error().reason;

  std::vector<std::byte> out(plan->output_bytes());
  const std::array<std::size_t, 5> chunks{1, 3, 7, 13, 19};
  std::size_t off = 0;
  std::size_t ci = 0;
  while (off < packed.size()) {
    const std::size_t take = std::min(chunks[ci % chunks.size()], packed.size() - off);
    auto ok =
        exec->Consume(off, std::span(packed).subspan(off, take),
                      [&](std::uint64_t dst_off,
                          std::span<const std::byte> data) -> std::expected<void, import::Error> {
                        std::memcpy(out.data() + dst_off, data.data(), data.size());
                        return {};
                      });
    ASSERT_TRUE(ok.has_value()) << ok.error().reason;
    off += take;
    ++ci;
  }
  ASSERT_TRUE(exec->Finish().has_value());

  for (std::size_t b = 0; b < kBlocks; ++b) {
    std::array<std::byte, import::kMxfp4GgmlBlockBytes> expected{};
    import::PackMxfp4Block(std::span<const std::byte, import::kMxfp4PackedBytesPerBlock>(
                               packed.data() + (b * import::kMxfp4PackedBytesPerBlock),
                               import::kMxfp4PackedBytesPerBlock),
                           (*scales)[b], expected);
    EXPECT_EQ(std::memcmp(out.data() + (b * import::kMxfp4GgmlBlockBytes), expected.data(),
                          expected.size()),
              0);
  }

  // Reject NaN E8M0 scale (0xFF).
  auto bad_scales =
      std::make_shared<std::vector<std::uint8_t>>(std::vector<std::uint8_t>{127, 0xFF, 127, 127});
  EXPECT_FALSE(import::PartRoutePlan::MistralMxfp4Blocks(packed.size(), bad_scales).has_value());
}

TEST(NemoChonkD2, IndexedPartPlanRoutesMistralMxfp4ToGgmlBlocks) {
  constexpr std::uint64_t K = 64;
  constexpr std::uint64_t N = 2;
  constexpr std::size_t kBlocks = (K / 32) * N;
  std::vector<std::byte> packed(kBlocks * import::kMxfp4PackedBytesPerBlock);
  auto scales = std::make_shared<std::vector<std::uint8_t>>(kBlocks);
  for (std::size_t b = 0; b < kBlocks; ++b) {
    (*scales)[b] = static_cast<std::uint8_t>(124 + b);
    for (std::size_t i = 0; i < import::kMxfp4PackedBytesPerBlock; ++i) {
      packed[(b * import::kMxfp4PackedBytesPerBlock) + i] =
          std::byte{static_cast<std::uint8_t>(((b + i) & 0xFU) | (((b * 3 + i + 5) & 0xFU) << 4U))};
    }
  }

  import::Checkpoint ckpt;
  ckpt.container = "safetensors";
  ckpt.files.push_back({.path = "model-00001.safetensors", .bytes = packed.size() + kBlocks});

  format::TensorFormat split_fmt{};
  split_fmt.encoding = format::Encoding::kMxfp4;
  split_fmt.layout = format::Layout::kSplit;
  split_fmt.shape = ir::ShapeOf({K, N});

  import::Tensor codes_t{};
  codes_t.name = "layers.0.moe.experts.0.w1.weight";
  codes_t.dtype = "U8";
  codes_t.format = split_fmt;
  codes_t.part = format::PartRole::kCodes;
  codes_t.extent = {.file = 0, .offset = 0, .bytes = packed.size()};
  codes_t.mistral_mxfp4_packed = true;
  codes_t.mistral_mxfp4_scales = scales;

  import::Tensor scales_t{};
  scales_t.name = "layers.0.moe.experts.0.w1.weight_scale";
  scales_t.dtype = "U8";
  scales_t.format = split_fmt;
  scales_t.part = format::PartRole::kBlockScales;
  scales_t.extent = {.file = 0, .offset = packed.size(), .bytes = kBlocks};
  scales_t.mistral_mxfp4_packed = true;

  ckpt.tensors.push_back(std::move(codes_t));
  ckpt.tensors.push_back(std::move(scales_t));

  format::TensorFormat out_fmt = split_fmt;
  out_fmt.layout = format::Layout::kGgmlBlocks;
  const std::vector<import::TensorAssembly> outputs{{
      .name = "blk.0.ffn_up_exps.0.weight",
      .format = out_fmt,
      .parts = {{.part = format::PartRole::kData,
                 .kind = import::PartAssemblyKind::kCopy,
                 .sources = {0}}},
  }};
  const std::vector<import::SourceDisposition> dispositions{
      {import::SourceDispositionKind::kRouted, 0},
      {import::SourceDispositionKind::kAuxiliary, 1},
  };
  auto bound = import::IndexedPartPlan::Bound(ckpt, outputs);
  ASSERT_TRUE(bound.has_value()) << bound.error().reason;
  auto plan = import::IndexedPartPlan::Make(std::move(ckpt), outputs, dispositions, *bound);
  ASSERT_TRUE(plan.has_value()) << plan.error().reason;
  ASSERT_EQ(plan->outputs().size(), 1U);
  EXPECT_EQ(plan->outputs()[0].format.layout, format::Layout::kGgmlBlocks);
  EXPECT_EQ(plan->outputs()[0].format.encoding, format::Encoding::kMxfp4);
  ASSERT_EQ(plan->outputs()[0].parts.size(), 1U);
  EXPECT_EQ(plan->outputs()[0].parts[0].role, format::PartRole::kData);
  EXPECT_EQ(plan->outputs()[0].parts[0].bytes, kBlocks * import::kMxfp4GgmlBlockBytes);
}

TEST(NemoChonkD2, IndexedPartPlanStacksTwoMistralMxfp4ExpertsDeferred) {
  constexpr std::uint64_t K = 64;
  constexpr std::uint64_t N = 2;
  constexpr std::uint64_t E = 2;
  constexpr std::size_t kBlocks = (K / 32) * N;
  constexpr std::size_t kCodeBytes = kBlocks * import::kMxfp4PackedBytesPerBlock;

  import::Checkpoint ckpt;
  ckpt.container = "safetensors";
  ckpt.files.push_back({.path = "model-00001.safetensors", .bytes = E * (kCodeBytes + kBlocks)});

  format::TensorFormat split_fmt{};
  split_fmt.encoding = format::Encoding::kMxfp4;
  split_fmt.layout = format::Layout::kSplit;
  split_fmt.shape = ir::ShapeOf({K, N});

  std::uint64_t off = 0;
  for (std::uint64_t e = 0; e < E; ++e) {
    import::Tensor codes_t{};
    codes_t.name = "layers.0.experts." + std::to_string(e) + ".w1.weight";
    codes_t.dtype = "U8";
    codes_t.format = split_fmt;
    codes_t.part = format::PartRole::kCodes;
    codes_t.extent = {.file = 0, .offset = off, .bytes = kCodeBytes};
    codes_t.mistral_mxfp4_packed = true;
    codes_t.mistral_mxfp4_scale_extent =
        import::Extent{.file = 0, .offset = off + kCodeBytes, .bytes = kBlocks};
    off += kCodeBytes;

    import::Tensor scales_t{};
    scales_t.name = "layers.0.experts." + std::to_string(e) + ".w1.weight_scale";
    scales_t.dtype = "U8";
    scales_t.format = split_fmt;
    scales_t.part = format::PartRole::kBlockScales;
    scales_t.extent = {.file = 0, .offset = off, .bytes = kBlocks};
    scales_t.mistral_mxfp4_packed = true;
    off += kBlocks;

    ckpt.tensors.push_back(std::move(codes_t));
    ckpt.tensors.push_back(std::move(scales_t));
  }

  format::TensorFormat out_fmt = split_fmt;
  out_fmt.layout = format::Layout::kGgmlBlocks;
  out_fmt.shape = ir::ShapeOf({K, N, E});
  out_fmt.stacked = 1;
  const std::vector<import::TensorAssembly> outputs{{
      .name = "blk.0.ffn_up_exps.weight",
      .format = out_fmt,
      .parts = {{.part = format::PartRole::kData,
                 .kind = import::PartAssemblyKind::kMatrices,
                 .sources = {0, 2}}},
  }};
  const std::vector<import::SourceDisposition> dispositions{
      {import::SourceDispositionKind::kRouted, 0},
      {import::SourceDispositionKind::kAuxiliary, 1},
      {import::SourceDispositionKind::kRouted, 0},
      {import::SourceDispositionKind::kAuxiliary, 1},
  };
  auto bound = import::IndexedPartPlan::Bound(ckpt, outputs);
  ASSERT_TRUE(bound.has_value()) << bound.error().reason;
  auto plan = import::IndexedPartPlan::Make(std::move(ckpt), outputs, dispositions, *bound);
  ASSERT_TRUE(plan.has_value()) << plan.error().reason;
  ASSERT_EQ(plan->outputs().size(), 1U);
  EXPECT_EQ(plan->outputs()[0].format.layout, format::Layout::kGgmlBlocks);
  EXPECT_EQ(plan->outputs()[0].format.encoding, format::Encoding::kMxfp4);
  EXPECT_EQ(plan->outputs()[0].parts[0].bytes, E * kBlocks * import::kMxfp4GgmlBlockBytes);
  ASSERT_EQ(plan->members().size(), 2U);
  std::vector<std::byte> ws(plan->route_workspace_bytes());
  for (std::size_t m = 0; m < 2; ++m) {
    auto exec = plan->members()[m].route.Start(ws);
    ASSERT_TRUE(exec.has_value()) << exec.error().reason;
    EXPECT_TRUE(exec->needs_mistral_mxfp4_scales());
    auto ok_scales =
        std::make_shared<std::vector<std::uint8_t>>(kBlocks, static_cast<std::uint8_t>(127 + m));
    ASSERT_TRUE(exec->SetMistralMxfp4Scales(ok_scales).has_value());
    EXPECT_FALSE(exec->needs_mistral_mxfp4_scales());
    exec->ClearMistralMxfp4Scales();
    EXPECT_TRUE(exec->needs_mistral_mxfp4_scales());
  }
  // Verify Route::Consume deferred MXFP4 scale streaming across the 4096-block
  // batch boundary (4095, 4096, and 4097 blocks).
  for (const std::size_t n_blocks : {std::size_t{4095}, std::size_t{4096}, std::size_t{4097}}) {
    const std::size_t code_bytes = n_blocks * import::kMxfp4PackedBytesPerBlock;
    import::Checkpoint c2;
    c2.container = "safetensors";
    c2.files.push_back({.path = "m.safetensors", .bytes = code_bytes + n_blocks});
    format::TensorFormat fmt2{};
    fmt2.encoding = format::Encoding::kMxfp4;
    fmt2.layout = format::Layout::kSplit;
    fmt2.shape = ir::ShapeOf({32, static_cast<std::uint64_t>(n_blocks)});
    import::Tensor ct{};
    ct.name = "layers.0.experts.0.w1.weight";
    ct.dtype = "U8";
    ct.format = fmt2;
    ct.part = format::PartRole::kCodes;
    ct.extent = {.file = 0, .offset = 0, .bytes = code_bytes};
    ct.mistral_mxfp4_packed = true;
    ct.mistral_mxfp4_scale_extent =
        import::Extent{.file = 0, .offset = code_bytes, .bytes = n_blocks};
    import::Tensor st{};
    st.name = "layers.0.experts.0.w1.weight_scale";
    st.dtype = "U8";
    st.format = fmt2;
    st.part = format::PartRole::kBlockScales;
    st.extent = {.file = 0, .offset = code_bytes, .bytes = n_blocks};
    st.mistral_mxfp4_packed = true;
    c2.tensors.push_back(std::move(ct));
    c2.tensors.push_back(std::move(st));
    format::TensorFormat out2 = fmt2;
    out2.layout = format::Layout::kGgmlBlocks;
    const std::vector<import::TensorAssembly> outs2{{
        .name = "blk.0.ffn_up_exps.0.weight",
        .format = out2,
        .parts = {{.part = format::PartRole::kData,
                   .kind = import::PartAssemblyKind::kCopy,
                   .sources = {0}}},
    }};
    const std::vector<import::SourceDisposition> disps2{
        {import::SourceDispositionKind::kRouted, 0},
        {import::SourceDispositionKind::kAuxiliary, 1},
    };
    auto b2 = import::IndexedPartPlan::Bound(c2, outs2);
    ASSERT_TRUE(b2.has_value()) << b2.error().reason;
    auto p2 = import::IndexedPartPlan::Make(std::move(c2), outs2, disps2, *b2);
    ASSERT_TRUE(p2.has_value()) << p2.error().reason;
    std::vector<std::byte> ws2(p2->route_workspace_bytes());
    auto ex2 = p2->members()[0].route.Start(ws2);
    ASSERT_TRUE(ex2.has_value()) << ex2.error().reason;
    auto sc = std::make_shared<std::vector<std::uint8_t>>(n_blocks);
    for (std::size_t b = 0; b < n_blocks; ++b) (*sc)[b] = static_cast<std::uint8_t>(100 + (b % 50));
    ASSERT_TRUE(ex2->SetMistralMxfp4Scales(sc).has_value());
    std::vector<std::byte> src_bytes(code_bytes);
    for (std::size_t b = 0; b < n_blocks; ++b) {
      for (std::size_t i = 0; i < import::kMxfp4PackedBytesPerBlock; ++i) {
        src_bytes[(b * import::kMxfp4PackedBytesPerBlock) + i] =
            std::byte{static_cast<std::uint8_t>((b * 7 + i * 3) & 0xFFU)};
      }
    }
    std::vector<std::byte> dst_bytes(n_blocks * import::kMxfp4GgmlBlockBytes);
    auto sink = [&](std::uint64_t off,
                    std::span<const std::byte> chunk) -> std::expected<void, import::Error> {
      EXPECT_LE(off + chunk.size(), dst_bytes.size());
      std::memcpy(dst_bytes.data() + off, chunk.data(), chunk.size());
      return {};
    };
    ASSERT_TRUE(ex2->Consume(0, src_bytes, sink).has_value());
    ASSERT_TRUE(ex2->Finish().has_value());
    for (const std::size_t b : {std::size_t{0}, n_blocks / 2, n_blocks - 1}) {
      std::array<std::byte, import::kMxfp4GgmlBlockBytes> want_blk{};
      import::PackMxfp4Block(std::span<const std::byte, import::kMxfp4PackedBytesPerBlock>(
                                 src_bytes.data() + (b * import::kMxfp4PackedBytesPerBlock),
                                 import::kMxfp4PackedBytesPerBlock),
                             (*sc)[b], want_blk);
      EXPECT_EQ(std::memcmp(dst_bytes.data() + (b * import::kMxfp4GgmlBlockBytes), want_blk.data(),
                            import::kMxfp4GgmlBlockBytes),
                0)
          << "packed block mismatch at n_blocks=" << n_blocks << " b=" << b;
    }
  }
}

// --------------------------------------------------- GDP Householder-3

TEST(NemoChonkD2, GdpSeparateL2NormEps) {
  const ComponentDef* gdn_def = Find("attention.gdn", 1);
  ASSERT_NE(gdn_def, nullptr);
  auto make_inst = [&](double l2_eps) {
    auto p = ReadParams(*gdn_def, {{"output_gate", "silu"},
                                   {"placement", "none"},
                                   {"eps", 1e-5},
                                   {"l2_norm_eps", l2_eps},
                                   {"k_heads", std::int64_t{1}},
                                   {"v_heads", std::int64_t{1}},
                                   {"head_dim", std::int64_t{4}},
                                   {"v_head_dim", std::int64_t{4}},
                                   {"num_householder", std::int64_t{1}},
                                   {"norm_before_gate", false},
                                   {"a_log", true},
                                   {"conv", std::int64_t{2}}});
    EXPECT_TRUE(p.has_value());
    return *p;
  };
  const auto p_default = make_inst(1e-5);
  const auto p_gdp = make_inst(1e-6);
  EXPECT_DOUBLE_EQ(p_default.Real("l2_norm_eps"), 1e-5);
  EXPECT_DOUBLE_EQ(p_gdp.Real("l2_norm_eps"), 1e-6);
}

TEST(NemoChonkD2, GdpNanoStateFootprintAndDefaults) {
  const ComponentDef* gdn_def = Find("attention.gdn", 1);
  ASSERT_NE(gdn_def, nullptr);
  StageFacts stage{.width = 3072};
  auto p = ReadParams(*gdn_def, {{"output_gate", "silu"},
                                 {"placement", "none"},
                                 {"eps", 1e-5},
                                 {"k_heads", std::int64_t{24}},
                                 {"v_heads", std::int64_t{24}},
                                 {"head_dim", std::int64_t{128}},
                                 {"v_head_dim", std::int64_t{64}},
                                 {"num_householder", std::int64_t{3}},
                                 {"norm_before_gate", false},
                                 {"a_log", true},
                                 {"conv", std::int64_t{4}}});
  ASSERT_TRUE(p.has_value()) << p.error();
  Instance in{.def = gdn_def, .params = *p, .stage = stage, .site = Site::kLayer};
  ASSERT_TRUE(gdn_def->shapes(in).has_value());

  const auto st = gdn_def->state(in);
  ASSERT_EQ(st.tensors.size(), 2U);
  // 3 * 16896 * 4 = 202,752 B/layer (32 layers = 6.1875 MiB).
  EXPECT_EQ(st.tensors[0].cell_bytes, 3ULL * 16896ULL * 4ULL);
  EXPECT_EQ(st.tensors[0].encoding, format::Encoding::kF32);
  // 128 * 64 * 24 * 4 = 786,432 B/layer (32 layers = 24 MiB), defaults to F32!
  EXPECT_EQ(st.tensors[1].cell_bytes, 128ULL * 64ULL * 24ULL * 4ULL);
  EXPECT_EQ(st.tensors[1].encoding, format::Encoding::kF32);
}

TEST(NemoChonkD2, GdpHouseholder3NormAfterGateAndSingleDecay) {
  const ComponentDef* gdn_def = Find("attention.gdn", 1);
  ASSERT_NE(gdn_def, nullptr);
  constexpr std::uint64_t W = 4;
  constexpr std::uint64_t HK = 1;
  constexpr std::uint64_t HV = 2;
  constexpr std::uint64_t DK = 4;
  constexpr std::uint64_t DV = 2;
  constexpr std::uint64_t HH = 3;
  constexpr std::uint64_t K = 4;
  constexpr std::uint64_t CH = (HK * DK) + (HK * HH * DK) + (HV * HH * DV);  // 4 + 12 + 12 = 28

  auto run = [&](bool norm_before_gate) {
    StageFacts stage{.width = W};
    auto p = ReadParams(*gdn_def, {{"output_gate", "silu"},
                                   {"placement", "none"},
                                   {"eps", 1e-5},
                                   {"k_heads", static_cast<std::int64_t>(HK)},
                                   {"v_heads", static_cast<std::int64_t>(HV)},
                                   {"head_dim", static_cast<std::int64_t>(DK)},
                                   {"v_head_dim", static_cast<std::int64_t>(DV)},
                                   {"num_householder", static_cast<std::int64_t>(HH)},
                                   {"norm_before_gate", norm_before_gate},
                                   {"conv", static_cast<std::int64_t>(K)}});
    EXPECT_TRUE(p.has_value());
    Instance in{.def = gdn_def, .params = *p, .stage = stage, .site = Site::kLayer};
    RefIO io;
    io.instance = &in;
    io.segments = {{.rows = 2, .outputs = 2}};
    io.stream = {0.3, -0.5, 0.7, 0.2, -0.4, 0.8, 0.1, -0.6};
    io.state.resize(1);
    io.state[0].resize(2);
    io.state[0][0].assign((K - 1) * CH, 0.05);
    io.state[0][1].assign(DK * DV * HV, 0.0);
    io.weights.resize(11);
    io.weights[0].assign(W * CH, 0.1F);
    for (std::size_t i = 0; i < io.weights[0].size(); ++i)
      io.weights[0][i] = 0.05F * static_cast<float>(static_cast<int>(i % 7) - 3);
    io.weights[1] = {0.5F, -0.2F, 1.5F,  0.1F, -1.0F, 2.0F,  0.3F, -0.7F,
                     0.2F, 0.9F,  -0.4F, 0.6F, 1.1F,  -0.5F, 0.8F, -0.3F};  // kGate [W, HV*DV]
    io.weights[2].assign(W * HV * HH, 0.2F);                                // kBeta
    io.weights[3].assign(W * HV, 0.3F);                                     // kAlpha
    io.weights[4] = {0.1F, -0.2F};                                          // kDtBias
    io.weights[5] = {-0.5F, -0.8F};                                         // kA
    io.weights[6].assign(K * CH, 0.25F);                                    // kConv
    io.weights[7] = {1.5F, 0.7F, 0.5F, 2.0F};  // kNorm [HV * DV] (per-head!)
    io.weights[8].assign(HV * DV * W, 0.0F);   // kOutput identity-ish
    for (std::uint64_t i = 0; i < HV * DV; ++i) io.weights[8][(i * W) + (i % W)] = 1.0F;
    auto ok = gdn_def->reference(io);
    EXPECT_TRUE(ok.has_value()) << ok.error();
    return io;
  };

  const RefIO after = run(false);
  const RefIO before = run(true);
  // norm_before_gate=false MUST differ from norm_before_gate=true!
  double max_diff = 0.0;
  for (std::size_t i = 0; i < after.stream.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(after.stream[i] - before.stream[i]));
  }
  EXPECT_GT(max_diff, 1e-3);
  // State must be identical regardless of output gate ordering!
  for (std::size_t i = 0; i < after.state[0][1].size(); ++i) {
    EXPECT_NEAR(after.state[0][1][i], before.state[0][1][i], 1e-12);
  }

  // Independent FP64 oracle check verifying single decay per token (NOT 3x decay!),
  // per-head o_norm [HV * DV], and norm_before_gate=false (RMSNorm(o * silu(z)) * w).
  {
    const std::vector<double> x0 = {0.3, -0.5, 0.7, 0.2, -0.4, 0.8, 0.1, -0.6};
    std::vector<double> hist((K - 1) * CH, 0.05);
    std::vector<double> S(DK * DV * HV, 0.0);
    std::vector<double> w_qkv(W * CH);
    for (std::size_t i = 0; i < w_qkv.size(); ++i)
      w_qkv[i] = 0.05F * static_cast<float>(static_cast<int>(i % 7) - 3);
    const std::vector<double> w_z{0.5, -0.2, 1.5,  0.1, -1.0, 2.0,  0.3, -0.7,
                                  0.2, 0.9,  -0.4, 0.6, 1.1,  -0.5, 0.8, -0.3};
    const std::vector<double> w_dt{0.1, -0.2};
    const std::vector<double> w_a{-0.5, -0.8};
    const std::vector<double> w_n{1.5, 0.7, 0.5, 2.0};

    auto matvec = [&](const std::vector<double>& mat, std::uint64_t in_d, std::uint64_t out_d,
                      std::size_t r) {
      std::vector<double> y(out_d, 0.0);
      for (std::uint64_t j = 0; j < out_d; ++j)
        for (std::uint64_t i = 0; i < in_d; ++i) y[j] += mat[(j * in_d) + i] * x0[(r * in_d) + i];
      return y;
    };
    const std::uint64_t qk_off = HK * DK;
    const std::uint64_t v_off = qk_off + (HK * HH * DK);
    std::vector<double> sx((K - 1 + 2) * CH);
    for (std::uint64_t c = 0; c < CH; ++c) {
      for (std::uint64_t j = 0; j < K - 1; ++j) sx[(c * (K - 1 + 2)) + j] = hist[(c * (K - 1)) + j];
    }
    for (std::uint64_t t = 0; t < 2; ++t) {
      const auto qkv = matvec(w_qkv, W, CH, t);
      for (std::uint64_t c = 0; c < CH; ++c) sx[(c * (K - 1 + 2)) + (K - 1) + t] = qkv[c];
    }
    for (std::uint64_t t = 0; t < 2; ++t) {
      std::vector<double> cv(CH, 0.0);
      for (std::uint64_t c = 0; c < CH; ++c) {
        double acc = 0.0;
        for (std::uint64_t j = 0; j < K; ++j) acc += sx[(c * (K - 1 + 2)) + t + j] * 0.25;
        cv[c] = SiluD(acc);
      }
      for (std::uint64_t vec = 0; vec < HK * (1 + HH); ++vec) {
        double ss = 0.0;
        for (std::uint64_t i = 0; i < DK; ++i) ss += cv[(vec * DK) + i] * cv[(vec * DK) + i];
        const double inv = 1.0 / std::sqrt(ss + 1e-5);
        for (std::uint64_t i = 0; i < DK; ++i) cv[(vec * DK) + i] *= inv;
      }
      const auto zt = matvec(w_z, W, HV * DV, t);
      std::vector<double> out_t(HV * DV, 0.0);
      for (std::uint64_t h = 0; h < HV; ++h) {
        const std::uint64_t kh = h % HK;
        double a_raw = 0.0;
        double b_raw = 0.0;
        for (std::uint64_t i = 0; i < W; ++i) {
          a_raw += 0.3 * x0[(t * W) + i];
          b_raw += 0.2 * x0[(t * W) + i];
        }
        const double decay = std::exp(SoftplusD(a_raw + w_dt[h]) * w_a[h]);
        double* s = &S[h * DK * DV];
        // Decay ONCE per token:
        for (std::uint64_t i = 0; i < DK * DV; ++i) s[i] *= decay;
        const double beta = SigmoidD(b_raw);
        for (std::uint64_t u = 0; u < HH; ++u) {
          const double* kp = &cv[qk_off + (((kh * HH) + u) * DK)];
          const double* vp = &cv[v_off + (((h * HH) + u) * DV)];
          for (std::uint64_t c = 0; c < DV; ++c) {
            double kv = 0.0;
            for (std::uint64_t i = 0; i < DK; ++i) kv += s[i + (DK * c)] * kp[i];
            const double delta = beta * (vp[c] - kv);
            for (std::uint64_t i = 0; i < DK; ++i) s[i + (DK * c)] += kp[i] * delta;
          }
        }
        double ss = 0.0;
        for (std::uint64_t c = 0; c < DV; ++c) {
          double a = 0.0;
          for (std::uint64_t i = 0; i < DK; ++i) a += s[i + (DK * c)] * cv[(kh * DK) + i];
          out_t[(h * DV) + c] = (a / std::sqrt(static_cast<double>(DK))) * SiluD(zt[(h * DV) + c]);
          ss += out_t[(h * DV) + c] * out_t[(h * DV) + c];
        }
        const double inv = 1.0 / std::sqrt((ss / DV) + 1e-5);
        for (std::uint64_t c = 0; c < DV; ++c) out_t[(h * DV) + c] *= inv * w_n[(h * DV) + c];
      }
      // Check output row matches after.stream row (kOutput maps i -> i % W).
      for (std::uint64_t j = 0; j < W; ++j) {
        double want = 0.0;
        for (std::uint64_t i = j; i < HV * DV; i += W) want += out_t[i];
        EXPECT_NEAR(after.stream[(t * W) + j], want, 1e-6);
      }
    }
    for (std::size_t i = 0; i < S.size(); ++i) {
      EXPECT_NEAR(after.state[0][1][i], S[i], 1e-6);
    }
  }
  // Also verify split_qkv=true Emit & kHeadRoles covers kQ/kK/kV/kQConv/kKConv/kVConv.
  {
    StageFacts sp_stage{.width = W};
    auto p_split = ReadParams(*gdn_def, {{"output_gate", "silu"},
                                         {"placement", "none"},
                                         {"eps", 1e-5},
                                         {"k_heads", static_cast<std::int64_t>(HK)},
                                         {"v_heads", static_cast<std::int64_t>(HV)},
                                         {"head_dim", static_cast<std::int64_t>(DK)},
                                         {"v_head_dim", static_cast<std::int64_t>(DV)},
                                         {"num_householder", static_cast<std::int64_t>(HH)},
                                         {"norm_before_gate", false},
                                         {"a_log", true},
                                         {"split_qkv", true},
                                         {"conv", static_cast<std::int64_t>(K)}});
    ASSERT_TRUE(p_split.has_value()) << p_split.error();
    Instance sp_in{.def = gdn_def, .params = *p_split, .stage = sp_stage, .site = Site::kLayer};
    auto sp_shapes = gdn_def->shapes(sp_in);
    ASSERT_TRUE(sp_shapes.has_value()) << sp_shapes.error();
    ASSERT_FALSE(gdn_def->splits.empty());
    for (const auto& r : *sp_shapes) {
      const bool covered = std::ranges::any_of(
          gdn_def->splits[0].weights, [&](const RoleSplit& rs) { return rs.role == r.role; });
      EXPECT_TRUE(covered) << "role " << r.role << " missing from kHeadRoles";
    }
    const format::TensorFormat dummy = ir::Dense(format::Encoding::kF32, ir::ShapeOf({1}));
    std::vector<format::TensorFormat> fmts(gdn_def->roles.size(), dummy);
    for (const auto& r : *sp_shapes) {
      format::Shape sh;
      sh.rank = r.rank;
      for (std::uint8_t d = 0; d < r.rank; ++d) sh.ne[d] = r.ne[d];
      fmts[r.role] = ir::Dense(format::Encoding::kF32, sh);
    }
    const planner::StepShape st_shape{
        .segments = {{.slot = 0, .rows = 2, .past = 0, .read_cells = 0, .outputs = 2}}};
    const std::array<std::uint64_t, 2> st_cells{1, 1};
    auto built_split = BuildComponent(sp_in, st_shape, fmts, st_cells);
    ASSERT_TRUE(built_split.has_value()) << built_split.error();
    EXPECT_TRUE(built_split->stream_out.valid());
  }
}

// --------------------------------------------------- DSA sparse MQA

TEST(NemoChonkD2, DsaStateBytesAffineLnAndUe8m0Ceiling) {
  const ComponentDef* dsa_def = Find("attention.dsa", 1);
  ASSERT_NE(dsa_def, nullptr);
  StageFacts stage{.width = 3072};

  // Trunk DSA: fp8_ds KV -> 528 B/tok, FP8 indexer K -> 132 B/tok.
  auto p_trunk = ReadParams(*dsa_def, {{"heads", std::int64_t{16}},
                                       {"kv_heads", std::int64_t{1}},
                                       {"head_dim", std::int64_t{256}},
                                       {"indexer_heads", std::int64_t{4}},
                                       {"index_dim", std::int64_t{128}},
                                       {"top_k", std::int64_t{2048}},
                                       {"kv_encoding", "fp8_ds"},
                                       {"fp8_indexer", true},
                                       {"sharing", "full"}});
  ASSERT_TRUE(p_trunk.has_value()) << p_trunk.error();
  Instance trunk_in{.def = dsa_def, .params = *p_trunk, .stage = stage, .site = Site::kLayer};
  ASSERT_TRUE(dsa_def->shapes(trunk_in).has_value());
  const auto st_trunk = dsa_def->state(trunk_in);
  ASSERT_EQ(st_trunk.tensors.size(), 2U);
  EXPECT_EQ(st_trunk.tensors[0].cell_bytes, 528ULL);
  EXPECT_EQ(st_trunk.tensors[1].cell_bytes, 132ULL);

  // MTP DSA: bf16 KV -> separate K (512 B/tok) + V (512 B/tok) = 1024 B/tok,
  // FP8 indexer K -> 132 B/tok (Rollback::kTruncate for unaligned 132 B cell).
  auto p_mtp = ReadParams(*dsa_def, {{"heads", std::int64_t{16}},
                                     {"kv_heads", std::int64_t{1}},
                                     {"head_dim", std::int64_t{256}},
                                     {"indexer_heads", std::int64_t{4}},
                                     {"index_dim", std::int64_t{128}},
                                     {"top_k", std::int64_t{2048}},
                                     {"kv_encoding", "bf16"},
                                     {"fp8_indexer", true},
                                     {"sharing", "full"}});
  ASSERT_TRUE(p_mtp.has_value()) << p_mtp.error();
  Instance mtp_in{.def = dsa_def, .params = *p_mtp, .stage = stage, .site = Site::kLayer};
  const auto st_mtp = dsa_def->state(mtp_in);
  ASSERT_EQ(st_mtp.tensors.size(), 3U);
  EXPECT_EQ(st_mtp.tensors[0].cell_bytes, 512ULL);
  EXPECT_EQ(st_mtp.tensors[1].cell_bytes, 512ULL);
  EXPECT_EQ(st_mtp.tensors[2].cell_bytes, 132ULL);
  EXPECT_EQ(st_mtp.tensors[2].rollback, model::Rollback::kTruncate);
  EXPECT_EQ(st_trunk.tensors[1].rollback, model::Rollback::kTruncate);

  // DsaEmit() refuses sharing="shared" and fp8_ds/fp8_indexer=true honestly,
  // and emits stateful KV+index_k CacheStores even when !stream_needed for
  // uncompressed f16 + fp8_indexer=false.
  {
    const planner::StepShape s_shape{
        .segments = {{.slot = 0, .rows = 3, .read_cells = 256, .outputs = 0}}};
    const auto dsa_fmts = [&](const Instance& inst) {
      const format::TensorFormat dummy = ir::Dense(format::Encoding::kF32, ir::ShapeOf({1}));
      std::vector<format::TensorFormat> fmts(inst.def->roles.size(), dummy);
      for (const auto& r : *inst.def->shapes(inst)) {
        format::Shape sh;
        sh.rank = r.rank;
        for (std::uint8_t d = 0; d < r.rank; ++d) sh.ne[d] = r.ne[d];
        fmts[r.role] = ir::Dense(format::Encoding::kBF16, sh);
      }
      return fmts;
    };
    const std::array<std::uint64_t, 2> cells2{256, 256};
    const std::array<std::uint64_t, 3> cells3{256, 256, 256};
    EXPECT_TRUE(BuildComponent(trunk_in, s_shape, dsa_fmts(trunk_in), cells2).has_value());
    EXPECT_TRUE(BuildComponent(mtp_in, s_shape, dsa_fmts(mtp_in), cells3).has_value());

    StageFacts f16_stage{.width = 64, .context = 4096};
    auto p_f16 = ReadParams(*dsa_def, {{"heads", std::int64_t{4}},
                                       {"kv_heads", std::int64_t{1}},
                                       {"head_dim", std::int64_t{32}},
                                       {"indexer_heads", std::int64_t{2}},
                                       {"index_dim", std::int64_t{32}},
                                       {"top_k", std::int64_t{2}},
                                       {"kv_encoding", "f16"},
                                       {"fp8_indexer", false},
                                       {"sharing", "full"}});
    ASSERT_TRUE(p_f16.has_value()) << p_f16.error();
    Instance f16_in{.def = dsa_def, .params = *p_f16, .stage = f16_stage, .site = Site::kLayer};
    // State-only step (outputs=0) MUST still emit 3 CacheStores (k, v, index_k).
    auto state_only = BuildComponent(f16_in, s_shape, dsa_fmts(f16_in), cells3);
    ASSERT_TRUE(state_only.has_value()) << state_only.error();
    EXPECT_FALSE(state_only->stream_out.valid());
    const auto stores =
        std::ranges::count_if(state_only->step.graph.nodes(),
                              [](const ir::Node& n) { return n.key.op == ir::Op::kCacheStore; });
    EXPECT_EQ(stores, 3);

    // DsaMasks must NOT set indexer_selected (default rounded_index_mask=true skips it).
    const auto masks = dsa_def->masks(f16_in);
    ASSERT_EQ(masks.size(), 1U);
    EXPECT_FALSE(masks[0].indexer_selected);
    EXPECT_EQ(masks[0].selection_above, 2U);
    // Dense (past=0) and sparse (past=9, read=10 > top_k=2) steps both build cleanly.
    const planner::StepShape dense_step{
        .segments = {{.slot = 0, .rows = 2, .past = 0, .read_cells = 16, .outputs = 2}}};
    const planner::StepShape sparse_step{
        .segments = {{.slot = 0, .rows = 1, .past = 9, .read_cells = 16, .outputs = 1}}};
    const std::array<std::uint64_t, 3> cells16{16, 16, 16};
    auto d_ok = BuildComponent(f16_in, dense_step, dsa_fmts(f16_in), cells16);
    ASSERT_TRUE(d_ok.has_value()) << d_ok.error();
    auto s_ok = BuildComponent(f16_in, sparse_step, dsa_fmts(f16_in), cells16);
    ASSERT_TRUE(s_ok.has_value()) << s_ok.error();
  }

  // Verify DsaEmit for uncompressed bf16/f16 crossing position 2048 uses
  // kSelectedMask (NOT kCacheStore), fp8_ds stores emit 1-element F32 dummies,
  // and sharing="shared" validates producer presence & ordering even when read <= top_k.
  {
    const auto dsa_fmts = [&](const Instance& inst) {
      const format::TensorFormat dummy = ir::Dense(format::Encoding::kF32, ir::ShapeOf({1}));
      std::vector<format::TensorFormat> fmts(inst.def->roles.size(), dummy);
      for (const auto& r : *inst.def->shapes(inst)) {
        format::Shape sh;
        sh.rank = r.rank;
        for (std::uint8_t d = 0; d < r.rank; ++d) sh.ne[d] = r.ne[d];
        fmts[r.role] = ir::Dense(format::Encoding::kBF16, sh);
      }
      return fmts;
    };

    // MTP bf16 crossing position 2048 -> must use kSelectedMask, NOT kCacheStore on mask!
    StageFacts mtp_stage{.width = 64, .context = 4096};
    auto p_mtp_2k = ReadParams(*dsa_def, {{"heads", std::int64_t{4}},
                                          {"kv_heads", std::int64_t{1}},
                                          {"head_dim", std::int64_t{32}},
                                          {"indexer_heads", std::int64_t{2}},
                                          {"index_dim", std::int64_t{32}},
                                          {"top_k", std::int64_t{2048}},
                                          {"kv_encoding", "bf16"},
                                          {"fp8_indexer", false},
                                          {"sharing", "full"},
                                          {"placement", "pre"},
                                          {"shortcut", true}});
    ASSERT_TRUE(p_mtp_2k.has_value()) << p_mtp_2k.error();
    Instance mtp_2k_in{
        .def = dsa_def, .params = *p_mtp_2k, .stage = mtp_stage, .site = Site::kLayer};
    const planner::StepShape cross_2k{
        .segments = {{.slot = 0, .rows = 4, .past = 2046, .read_cells = 2052, .outputs = 4}}};
    const std::array<std::uint64_t, 3> cells_2k{4096, 4096, 4096};
    auto built_2k = BuildComponent(mtp_2k_in, cross_2k, dsa_fmts(mtp_2k_in), cells_2k);
    ASSERT_TRUE(built_2k.has_value()) << built_2k.error();
    EXPECT_TRUE(built_2k->carry_out.valid());
    const auto sel_masks =
        std::ranges::count_if(built_2k->step.graph.nodes(),
                              [](const ir::Node& n) { return n.key.op == ir::Op::kSelectedMask; });
    EXPECT_EQ(sel_masks, 1);

    // State-only (!stream_needed) with placement="pre" + shortcut=true:
    // BuildComponent skips carry when outputs=0; direct Emit with
    // stream_needed=false, carry_needed=true returns raw f.stream (NOT pre-normed x)
    // and preserves carry!
    const planner::StepShape no_out_2k{
        .segments = {{.slot = 0, .rows = 2, .past = 0, .read_cells = 256, .outputs = 0}}};
    auto built_no_out = BuildComponent(mtp_2k_in, no_out_2k, dsa_fmts(mtp_2k_in), cells_2k);
    ASSERT_TRUE(built_no_out.has_value()) << built_no_out.error();
    EXPECT_FALSE(built_no_out->stream_out.valid());
    EXPECT_FALSE(built_no_out->carry_out.valid());
    {
      ir::Builder db;
      StepContext dctx(db, {{.rows = 2, .outputs = 0}}, false);
      const ir::TensorId raw_stream =
          db.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({64, 2})), "stream");
      std::vector<ir::TensorId> st_ids{
          db.State(ir::Dense(format::Encoding::kBF16, ir::ShapeOf({32, 256})),
                   ir::StateRef{.tensor = 0}, "k"),
          db.State(ir::Dense(format::Encoding::kBF16, ir::ShapeOf({32, 256})),
                   ir::StateRef{.tensor = 1}, "v"),
          db.State(ir::Dense(format::Encoding::kF16, ir::ShapeOf({32, 256})),
                   ir::StateRef{.tensor = 2}, "idx"),
      };
      const auto fmts_no = dsa_fmts(mtp_2k_in);
      Fragment frag{.b = db,
                    .instance = mtp_2k_in,
                    .step = dctx,
                    .stream = raw_stream,
                    .weight =
                        [&](std::uint16_t role) {
                          return db.Weight(fmts_no[role], ir::WeightRef{.role = role});
                        },
                    .state = st_ids,
                    .state_tensors = st_ids.size(),
                    .stream_needed = false,
                    .carry_needed = true};
      auto direct = dsa_def->emit(frag);
      ASSERT_TRUE(direct.has_value()) << direct.error();
      EXPECT_EQ(direct->stream, raw_stream);
      EXPECT_TRUE(direct->carry.valid());
    }

    // fp8_ds store outputs are 1-element F32 dummies; select/mqa receive read_cells=256 (not 4096).
    StageFacts fp8_stage{.width = 64, .context = 4096};
    auto p_fp8_s = ReadParams(*dsa_def, {{"heads", std::int64_t{2}},
                                         {"kv_heads", std::int64_t{1}},
                                         {"head_dim", std::int64_t{128}},
                                         {"indexer_heads", std::int64_t{2}},
                                         {"index_dim", std::int64_t{128}},
                                         {"top_k", std::int64_t{2}},
                                         {"kv_encoding", "fp8_ds"},
                                         {"fp8_indexer", true},
                                         {"sharing", "full"}});
    ASSERT_TRUE(p_fp8_s.has_value()) << p_fp8_s.error();
    Instance fp8_in{.def = dsa_def, .params = *p_fp8_s, .stage = fp8_stage, .site = Site::kLayer};
    const planner::StepShape s256{
        .segments = {{.slot = 0, .rows = 2, .past = 10, .read_cells = 256, .outputs = 2}}};
    const std::array<std::uint64_t, 2> cells4k{4096, 4096};
    auto built_fp8 = BuildComponent(fp8_in, s256, dsa_fmts(fp8_in), cells4k);
    ASSERT_TRUE(built_fp8.has_value()) << built_fp8.error();
    for (const ir::Node& n : built_fp8->step.graph.nodes()) {
      if (n.key.op == ir::Op::kFused && (n.key.fused == ir::FusedKind::kDsaKvStoreFp8Ds ||
                                         n.key.fused == ir::FusedKind::kDsaIndexerStoreFp8)) {
        const ir::TensorDesc& out_d = built_fp8->step.graph.tensor(n.out[0]);
        EXPECT_EQ(out_d.format.encoding, format::Encoding::kF32);
        EXPECT_EQ(out_d.ne(0), 1ULL);
      }
      if (n.key.op == ir::Op::kFused && n.key.fused == ir::FusedKind::kDsaIndexerSelectFp8) {
        EXPECT_EQ(n.Params<ir::DsaIndexerSelectParams>().read_cells, 256U);
      }
      if (n.key.op == ir::Op::kFused && n.key.fused == ir::FusedKind::kDsaSparseMqaFp8Ds) {
        EXPECT_EQ(n.Params<ir::DsaSparseMqaParams>().read_cells, 256U);
      }
    }

    // StepContext::SharedIndex enforces producer presence & layer order even when read <= top_k.
    ir::Builder sb;
    StepContext ctx(sb, {{.rows = 2, .outputs = 2}}, false);
    EXPECT_FALSE(ctx.SharedIndex(0, "dsa", 16, 2048, 2, /*consumer_layer=*/5).has_value());
    ctx.PublishSharedIndex(0, "dsa", ir::TensorId{}, 16, 2048, 2, /*producer_layer=*/5);
    EXPECT_FALSE(ctx.SharedIndex(0, "dsa", 16, 2048, 2, /*consumer_layer=*/5).has_value());
    EXPECT_FALSE(ctx.SharedIndex(0, "dsa", 16, 2048, 2, /*consumer_layer=*/4).has_value());
    EXPECT_TRUE(ctx.SharedIndex(0, "dsa", 16, 2048, 2, /*consumer_layer=*/12).has_value());
    EXPECT_FALSE(ctx.SharedIndex(0, "dsa", 16, 2048, 1, /*consumer_layer=*/12).has_value());
    // When read > top_k, invalid indices must be refused.
    ctx.PublishSharedIndex(0, "dsa", ir::TensorId{}, 4096, 2048, 2, /*producer_layer=*/5);
    EXPECT_FALSE(ctx.SharedIndex(0, "dsa", 4096, 2048, 2, /*consumer_layer=*/12).has_value());
  }

  // sharing="shared" refuses honestly when side-channel absent.
  auto p_shared = ReadParams(*dsa_def, {{"heads", std::int64_t{16}},
                                        {"kv_heads", std::int64_t{1}},
                                        {"head_dim", std::int64_t{256}},
                                        {"kv_encoding", "fp8_ds"},
                                        {"sharing", "shared"}});
  ASSERT_TRUE(p_shared.has_value());
  Instance shared_in{.def = dsa_def, .params = *p_shared, .stage = stage, .site = Site::kLayer};
  RefIO bad_io;
  bad_io.instance = &shared_in;
  EXPECT_FALSE(dsa_def->reference(bad_io).has_value());

  // Functional check on small 2Q/1KV D=128 with top_k=2 over 4 tokens (sparse!).
  StageFacts small_stage{.width = 128};
  auto p_small = ReadParams(*dsa_def, {{"heads", std::int64_t{2}},
                                       {"kv_heads", std::int64_t{1}},
                                       {"head_dim", std::int64_t{128}},
                                       {"indexer_heads", std::int64_t{2}},
                                       {"index_dim", std::int64_t{128}},
                                       {"top_k", std::int64_t{2}},
                                       {"kv_encoding", "fp8_ds"},
                                       {"fp8_indexer", true},
                                       {"sharing", "full"}});
  ASSERT_TRUE(p_small.has_value());
  Instance s_in{.def = dsa_def, .params = *p_small, .stage = small_stage, .site = Site::kLayer};
  RefIO sio;
  sio.instance = &s_in;
  sio.segments = {{.rows = 4, .outputs = 4}};
  sio.stream.resize(4 * 128);
  for (std::size_t i = 0; i < sio.stream.size(); ++i)
    sio.stream[i] = (0.25 * static_cast<double>(static_cast<int>(i % 13) - 6)) + 3.0;
  sio.weights.resize(11);
  sio.weights[0].assign(128 * 256, 0.01F);
  sio.weights[1].assign(128 * 128, 0.02F);
  sio.weights[2].assign(128 * 128, 0.02F);
  sio.weights[3].assign(256 * 128, 0.01F);
  sio.weights[4].assign(128, 1.0F);
  sio.weights[5].assign(128, 0.5F);  // non-zero affine bias!
  sio.weights[6].assign(128 * 256, 0.01F);
  sio.weights[7].assign(128 * 128, 0.01F);
  sio.weights[8].assign(128, 1.0F);
  sio.weights[9].assign(128, -0.5F);
  sio.weights[10].assign(128 * 2, 0.1F);
  ASSERT_TRUE(dsa_def->reference(sio).has_value());
  EXPECT_EQ(sio.stream.size(), 4U * 128U);
  for (double v : sio.stream) EXPECT_TRUE(std::isfinite(v));
}

}  // namespace
