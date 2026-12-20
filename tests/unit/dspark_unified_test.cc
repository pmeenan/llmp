// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unified DSpark / DFlash2 component & mapping tests covering all 6 M3.10
// DSpark drafters (LiquidAI LFM2.5-8B-A1B, MiniCPM5-2.6B, MiniCPM5-15B-A2.5B,
// NVIDIA Nemotron-3.5-Lightning-30B-A3B-NVFP4, Unsloth Inkling-2-Mini GGUF
// @ea0c79b2 & @8078d149, PrismML Ternary-Bonsai-27B) plus Emit-vs-Reference
// verification for markov+gather+softcap, confidence with/without markov +
// bias, log_snr_conditioning, causal SWA + sinks, and confidence truncation.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/step.h"
#include "execution/confidence_budget.h"
#include "format/encoding.h"
#include "import/normalize.h"
#include "import/readers/gguf.h"
#include "import/readers/safetensors.h"
#include "ir/graph.h"
#include "kernels/reference/exec.h"
#include "planner/step_shape.h"
#include "spec/mapping.h"
#include "spec/mappings/dense.h"
#include "spec/mappings/drafters.h"
#include "spec/mappings/frontier.h"
#include "spec/mappings/inkling.h"
#include "spec/mappings/lfm2.h"
#include "spec/mappings/nemotron_h.h"
#include "spec/mappings/qwen35.h"
#include "spec/spec.h"

namespace llmp {
namespace {

namespace co = components;
namespace ref = kernels::reference;
namespace sp = spec;
namespace fs = std::filesystem;

using format::Encoding;

constexpr std::uint64_t kWidth = 16;
constexpr double kTol = 2e-4;

sp::Param P(std::string name, sp::ParamValue v) {
  return {.name = std::move(name), .value = std::move(v)};
}
sp::ParamValue I(std::int64_t v) { return v; }
sp::ParamValue R(double v) { return v; }
sp::ParamValue B(bool v) { return v; }
sp::ParamValue N(std::string v) { return v; }

sp::ComponentRef C(std::string kind, std::vector<sp::Param> params = {}) {
  return {.kind = std::move(kind), .version = 1, .params = std::move(params)};
}

format::TensorFormat Vector(std::uint64_t n, Encoding enc = Encoding::kF32) {
  return {.encoding = enc, .shape = {.ne = {n, 1, 1, 1}, .rank = 1}};
}

format::TensorFormat Matrix(Encoding enc, std::uint64_t ne0, std::uint64_t ne1) {
  return {.encoding = enc, .shape = {.ne = {ne0, ne1, 1, 1}, .rank = 2}};
}

planner::Segment Seg(std::uint8_t slot, std::uint32_t rows, std::uint32_t past,
                     std::uint32_t read_cells, std::uint32_t outputs, bool greedy = false) {
  return {.slot = slot,
          .rows = rows,
          .past = past,
          .read_cells = read_cells,
          .outputs = outputs,
          .greedy = greedy};
}

double MaxAbsDiff(std::span<const float> got, std::span<const double> want) {
  EXPECT_EQ(got.size(), want.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    worst = std::max(worst, std::abs(static_cast<double>(got[i]) - want[i]));
  }
  return worst;
}

struct TestStep {
  planner::StepShape shape{};
  std::vector<std::int32_t> tokens{};
};

void CompareComponent(const co::Instance& in, std::span<const format::TensorFormat> role_formats,
                      std::span<const TestStep> steps, double tol = kTol) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);

  std::vector<std::vector<float>> ref_weights(in.def->roles.size());
  std::map<std::uint16_t, std::vector<std::byte>> weights_bytes;
  for (std::uint16_t r = 0; r < role_formats.size(); ++r) {
    const auto& fmt = role_formats[r];
    if (fmt.shape.ne[0] == 1 && fmt.shape.rank == 1 && fmt.encoding == Encoding::kI32) continue;
    const std::size_t n = static_cast<std::size_t>(fmt.shape.ne[0]) * fmt.shape.ne[1] *
                          fmt.shape.ne[2] * fmt.shape.ne[3];
    if (n == 0) continue;
    std::vector<float> vals(n);
    for (float& x : vals) x = dist(rng);
    std::vector<std::byte> bytes(n * sizeof(float));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    ref_weights[r] = std::move(vals);
    weights_bytes[r] = std::move(bytes);
  }

  for (const TestStep& step : steps) {
    auto graph = co::BuildComponent(in, step.shape, role_formats, {});
    ASSERT_TRUE(graph.has_value()) << graph.error();

    auto exec = ref::Executor::Create(graph->step.graph);
    ASSERT_TRUE(exec.has_value()) << exec.error().detail;

    for (std::uint16_t r = 0; r < graph->weights.size(); ++r) {
      if (!graph->weights[r].valid()) continue;
      const auto it = weights_bytes.find(r);
      ASSERT_NE(it, weights_bytes.end()) << "missing weight for role " << r;
      const ref::PartView part{.role = format::PartRole::kData, .bytes = it->second};
      ASSERT_TRUE(exec->Bind(graph->weights[r], std::span(&part, 1)));
    }

    co::RefIO io{.instance = &in, .weights = ref_weights};
    for (const planner::Segment& s : step.shape.segments) {
      io.segments.push_back(
          {.rows = s.rows, .past = s.past, .read_cells = s.read_cells, .outputs = s.outputs});
    }
    for (const co::StepInput& input : graph->step.inputs) {
      if (input.kind == co::InputKind::kStream) {
        std::vector<float> f(ir::Elements(graph->step.graph.tensor(input.tensor).shape()));
        for (float& x : f) x = 1.5F * dist(rng);
        ASSERT_TRUE(exec->BindValues(input.tensor, f));
        io.stream.assign(f.begin(), f.end());
        continue;
      }
      auto vals = co::InputValues(input, step.shape, step.tokens);
      ASSERT_TRUE(vals.has_value()) << vals.error();
      ASSERT_TRUE(exec->BindInts(input.tensor, *vals));
    }
    auto ran = exec->Run();
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;

    io.tokens = step.tokens;
    io.greedy = graph->step.greedy.valid();
    auto r = in.def->reference(io);
    ASSERT_TRUE(r.has_value()) << r.error();

    if (graph->step.logits.valid()) {
      auto got = exec->Values(graph->step.logits);
      ASSERT_TRUE(got.has_value());
      EXPECT_LE(MaxAbsDiff(*got, io.logits), tol) << "logits";
    } else if (graph->stream_out.valid()) {
      auto got = exec->Values(graph->stream_out);
      ASSERT_TRUE(got.has_value());
      EXPECT_LE(MaxAbsDiff(*got, io.stream), tol) << "stream";
    }
    if (graph->step.confidence.valid()) {
      auto got = exec->Values(graph->step.confidence);
      ASSERT_TRUE(got.has_value());
      EXPECT_LE(MaxAbsDiff(*got, io.confidence_out), tol) << "confidence";
    }
    if (graph->step.greedy.valid()) {
      auto got = exec->Ints(graph->step.greedy);
      ASSERT_TRUE(got.has_value());
      ASSERT_EQ(got->size(), io.tokens_out.size());
      for (std::size_t i = 0; i < got->size(); ++i) {
        EXPECT_EQ((*got)[i], io.tokens_out[i]) << "greedy[" << i << "]";
      }
    }
  }
}

// ------------------------------------------------------------ component tests

TEST(DsparkUnifiedComponentTest, MarkovGatherWithSoftcapAndConfidenceMatchesReference) {
  constexpr std::uint64_t kVocab = 32;
  constexpr std::uint64_t kRank = 8;
  const co::StageFacts facts{.width = kWidth, .softcap = 30.0};

  // Case 1: markov + gather + softcap + confidence (width + rank) + bias.
  auto head =
      co::MakeInstance(C("head.linear", {P("gather", B(true)), P("markov", B(true)),
                                         P("confidence", B(true)), P("confidence_bias", B(true))}),
                       facts, co::Site::kOutput, 0, 5);
  ASSERT_TRUE(head.has_value()) << head.error();

  // Roles: weight, projection(unused), ids(unused), markov_w1, markov_w2, conf_proj,
  // conf_proj_bias.
  const std::vector<format::TensorFormat> fmts_with_markov{
      Matrix(Encoding::kF32, kWidth, kVocab),
      Vector(1, Encoding::kI32),
      Vector(1, Encoding::kI32),
      Matrix(Encoding::kF32, kRank, kVocab),
      Matrix(Encoding::kF32, kRank, kVocab),
      Matrix(Encoding::kF32, kWidth + kRank, 1),
      Vector(1, Encoding::kF32),
  };
  const std::vector<TestStep> steps{
      // Uniform multi-segment gathered blocks: 4 rows (1 anchor + 3 outputs) each.
      {.shape = {.phase = planner::Phase::kDraft,
                 .segments = {Seg(0, 4, 8, 256, 3, true), Seg(1, 4, 12, 256, 3, true)}},
       .tokens = {5, 1, 1, 1, 17, 1, 1, 1}},
      // Non-uniform gathered blocks + an inactive segment (outputs = 0).
      {.shape = {.phase = planner::Phase::kDraft,
                 .segments = {Seg(0, 5, 4, 256, 4, true), Seg(1, 2, 0, 256, 0, false),
                              Seg(2, 3, 9, 256, 2, true)}},
       .tokens = {2, 1, 1, 1, 1, 9, 1, 21, 1, 1}},
  };
  CompareComponent(*head, fmts_with_markov, steps);

  // Case 2: markov + gather + confidence (width only, without markov concat) + bias.
  const std::vector<format::TensorFormat> fmts_width_only{
      Matrix(Encoding::kF32, kWidth, kVocab),
      Vector(1, Encoding::kI32),
      Vector(1, Encoding::kI32),
      Matrix(Encoding::kF32, kRank, kVocab),
      Matrix(Encoding::kF32, kRank, kVocab),
      Matrix(Encoding::kF32, kWidth, 1),
      Vector(1, Encoding::kF32),
  };
  CompareComponent(*head, fmts_width_only, steps);
}

TEST(DsparkUnifiedComponentTest, ConfidenceWithoutMarkovMatchesReference) {
  constexpr std::uint64_t kVocab = 24;
  const co::StageFacts facts{.width = kWidth};

  for (const bool gather : {false, true}) {
    auto head = co::MakeInstance(
        C("head.linear", {P("gather", B(gather)), P("markov", B(false)), P("confidence", B(true)),
                          P("confidence_bias", B(true))}),
        facts, co::Site::kOutput, 0, 5);
    ASSERT_TRUE(head.has_value()) << head.error();

    const std::vector<format::TensorFormat> fmts{
        Matrix(Encoding::kF32, kWidth, kVocab),
        Vector(1, Encoding::kI32),
        Vector(1, Encoding::kI32),
        Vector(1, Encoding::kI32),
        Vector(1, Encoding::kI32),
        Matrix(Encoding::kF32, kWidth, 1),
        Vector(1, Encoding::kF32),
    };
    const std::vector<TestStep> steps{
        {.shape = {.phase = planner::Phase::kDraft,
                   .segments = {Seg(0, 4, 5, 256, gather ? 3 : 4, true)}},
         .tokens = {3, 1, 1, 1}},
    };
    CompareComponent(*head, fmts, steps);
  }
}

TEST(DsparkUnifiedComponentTest, LogSnrConditioningAndFullContextCellsZeroMatchReference) {
  constexpr std::uint64_t kVocab = 24;
  const co::StageFacts facts{.width = kWidth};

  auto emb = co::MakeInstance(
      C("embedding.inject",
        {P("eps", R(1e-6)), P("tap", N("features")), P("taps", I(5)), P("cells", I(0)),
         P("log_snr", B(true)), P("min_log_snr", R(-9.0)), P("max_log_snr", R(9.0))}),
      facts, co::Site::kEmbedding, 0, 0);
  ASSERT_TRUE(emb.has_value()) << emb.error();

  // Roles: table, fc, norm, embed_norm(unused), mask_embed(unused), fuse_weight(unused),
  // rnn_norm(unused), log_snr_fc1, log_snr_fc1_bias, log_snr_fc2, log_snr_fc2_bias.
  const std::vector<format::TensorFormat> fmts{
      Matrix(Encoding::kF32, kWidth, kVocab),
      Matrix(Encoding::kF32, 5 * kWidth, kWidth),
      Vector(kWidth, Encoding::kF32),
      Vector(1, Encoding::kI32),
      Vector(1, Encoding::kI32),
      Vector(1, Encoding::kI32),
      Vector(1, Encoding::kI32),
      Matrix(Encoding::kF32, 128, kWidth),
      Vector(kWidth, Encoding::kF32),
      Matrix(Encoding::kF32, kWidth, kWidth),
      Vector(kWidth, Encoding::kF32),
  };
  const std::vector<TestStep> steps{
      {.shape = {.phase = planner::Phase::kDraft,
                 .segments = {Seg(0, 4, 10, 0, 4), Seg(1, 3, 2, 0, 3)}},
       .tokens = {4, 23, 23, 23, 7, 23, 23}},
  };
  CompareComponent(*emb, fmts, steps);

  // Invalid log_snr bounds (max <= min) must be refused.
  EXPECT_FALSE(co::MakeInstance(
      C("embedding.inject",
        {P("eps", R(1e-6)), P("tap", N("features")), P("taps", I(5)), P("cells", I(0)),
         P("log_snr", B(true)), P("min_log_snr", R(9.0)), P("max_log_snr", R(-9.0))}),
      facts, co::Site::kEmbedding, 0, 0));
}

TEST(DsparkUnifiedComponentTest, TwoDimensionalDistinctMaskEmbedMatchesReferenceAndChecksBounds) {
  constexpr std::uint64_t kVocab = 16;
  constexpr std::uint64_t kMaskRows = 4;
  const co::StageFacts facts{.width = kWidth};

  auto emb = co::MakeInstance(
      C("embedding.inject", {P("eps", R(1e-6)), P("tap", N("features")), P("taps", I(4)),
                             P("cells", I(0)), P("raw_taps", B(true)), P("mask_embed", B(true))}),
      facts, co::Site::kEmbedding, 0, 0);
  ASSERT_TRUE(emb.has_value()) << emb.error();

  // Roles: table, fc(unused), norm(unused), embed_norm(unused), mask_embed [kWidth, kMaskRows].
  const std::vector<format::TensorFormat> fmts{
      Matrix(Encoding::kF32, kWidth, kVocab),
      Vector(1, Encoding::kI32),
      Vector(1, Encoding::kI32),
      Vector(1, Encoding::kI32),
      Matrix(Encoding::kF32, kWidth, kMaskRows),
  };
  const std::vector<TestStep> steps{
      {.shape = {.phase = planner::Phase::kDraft,
                 .segments = {Seg(0, 5, 8, 0, 4), Seg(1, 3, 2, 0, 2)}},
       .tokens = {4, 0, 0, 0, 0, 7, 0, 0}},
  };
  CompareComponent(*emb, fmts, steps);

  // Exceeding 2D mask_embed row count (6 rows -> 5 mask positions > 4) must be refused.
  const planner::StepShape too_long{.phase = planner::Phase::kDraft,
                                    .segments = {Seg(0, 6, 8, 0, 5)}};
  EXPECT_FALSE(co::BuildComponent(*emb, too_long, fmts, {}).has_value());
}

TEST(DsparkUnifiedComponentTest, InjectedCausalSlidingWindowWithSinksIsAccepted) {
  const co::StageFacts facts{.width = 2688};
  auto attn = co::MakeInstance(
      C("attention.dense",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(32)), P("kv_heads", I(2)),
         P("key_dim", I(128)), P("value_dim", I(128)), P("scale", R(1.0 / std::sqrt(128.0))),
         P("window", I(1024)), P("rotation", N("neox")), P("rope_dims", I(128)),
         P("rope_base", R(10000.0)), P("rope_scale", R(1.0)), P("qk_norm", B(true)),
         P("cache", N("injected")), P("cells", I(1280)), P("injected_causal", B(true)),
         P("sinks", B(true))}),
      facts, co::Site::kLayer, 0, 6);
  ASSERT_TRUE(attn.has_value()) << attn.error();
  auto shapes = attn->def->shapes(*attn);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();
  const bool has_sinks = std::ranges::any_of(*shapes, [&](const co::RoleShape& rs) {
    return attn->def->roles[rs.role].name == "sinks" && rs.ne[0] == 32;
  });
  EXPECT_TRUE(has_sinks);
}

TEST(DsparkUnifiedComponentTest, ConfidencePrefixTruncationShrinksVerifyBucket) {
  // Trailing low-confidence draft tokens truncate prefix before verify.
  const std::array<float, 6> confs{0.95F, 0.90F, 0.85F, 0.30F, 0.99F, 0.99F};
  // Cumulative: 0.95, 0.855, 0.72675, 0.218... -> threshold 0.5 keeps 3 tokens.
  EXPECT_EQ(execution::AdmitDraftsByConfidence(confs, 0.5F), 3U);
  EXPECT_EQ(execution::AdmitDraftsByConfidence(confs, 0.8F), 2U);
  EXPECT_EQ(execution::AdmitDraftsByConfidence(confs, 0.96F), 0U);
}

// -------------------------------------------------------------- mapping tests

sp::SourceTensor ST(std::string name, std::initializer_list<std::uint64_t> dims,
                    Encoding enc = Encoding::kF16,
                    format::PartRole part = format::PartRole::kData) {
  format::Shape sh{.rank = static_cast<std::uint8_t>(dims.size())};
  std::size_t i = 0;
  for (std::uint64_t d : dims) sh.ne[i++] = d;
  return {.name = std::move(name), .format = {.encoding = enc, .shape = sh}, .part = part};
}

sp::ModelSpec MakeMinimalTarget(std::string_view arch, std::uint32_t layers, std::uint64_t width,
                                std::uint64_t vocab,
                                std::string_view embed_name = "token_embd.weight",
                                std::string_view out_name = "output.weight",
                                std::optional<double> softcap = std::nullopt,
                                std::optional<std::int64_t> out_rows = std::nullopt,
                                std::string_view embed_norm_name = {}) {
  sp::Stage stage;
  stage.name = "target";
  stage.role = sp::StageRole::kTarget;
  stage.artifact = 0;
  stage.context = 131072;
  stage.stream.width = width;
  stage.embedding = sp::ComponentRef{
      .kind = "embedding.token",
      .version = 1,
      .weights = {{.role = "table", .tensor = std::string(embed_name)}},
  };
  if (!embed_norm_name.empty()) {
    stage.embedding->weights.push_back(
        {.role = "embed_norm", .tensor = std::string(embed_norm_name)});
  }
  stage.heads.final_norm = sp::ComponentRef{
      .kind = "norm.rms",
      .version = 1,
      .params = {P("eps", R(1e-6))},
      .weights = {{.role = "weight", .tensor = "output_norm.weight"}},
  };
  stage.heads.output = sp::ComponentRef{
      .kind = "head.linear",
      .version = 1,
      .weights = {{.role = "weight", .tensor = std::string(out_name)}},
  };
  stage.heads.softcap = softcap;
  if (out_rows.has_value()) {
    stage.heads.output->params.push_back(P("rows", I(*out_rows)));
  }
  for (std::uint32_t l = 0; l < layers; ++l) {
    stage.layers.push_back(
        {.components = {sp::ComponentRef{
             .kind = "ffn.glu",
             .version = 1,
             .params = {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("silu")),
                        P("hidden", I(static_cast<std::int64_t>(width)))}}}});
  }
  (void)arch;
  (void)vocab;
  sp::ModelSpec spec;
  spec.version = 1;
  spec.pipeline = sp::PipelineKind::kLlm;
  spec.stages.push_back(std::move(stage));
  sp::Canonicalize(spec);
  return spec;
}

sp::Source MakeDenseDsparkGgufSource(std::uint32_t layers, std::uint64_t width, std::uint64_t ffn,
                                     std::uint64_t heads, std::uint64_t kv_heads,
                                     std::uint64_t head_dim, std::uint64_t taps,
                                     std::uint64_t vocab, std::uint64_t markov_rank, bool has_conf,
                                     bool has_bias) {
  sp::Source s{.architecture = "dflash", .container = "gguf"};
  s.tensors.push_back(ST("fc.weight", {taps * width, width}));
  s.tensors.push_back(ST("enc.output_norm.weight", {width}, Encoding::kF32));
  s.tensors.push_back(ST("output_norm.weight", {width}, Encoding::kF32));
  s.tensors.push_back(ST("markov_w1.weight", {markov_rank, vocab}));
  s.tensors.push_back(ST("markov_w2.weight", {markov_rank, vocab}));
  if (has_conf) {
    s.tensors.push_back(ST("conf_proj.weight", {width + markov_rank, 1}));
    if (has_bias) s.tensors.push_back(ST("conf_proj.bias", {1}, Encoding::kF32));
  }
  for (std::uint32_t i = 0; i < layers; ++i) {
    s.tensors.push_back(ST(std::format("blk.{}.attn_norm.weight", i), {width}, Encoding::kF32));
    s.tensors.push_back(ST(std::format("blk.{}.attn_q.weight", i), {width, heads * head_dim}));
    s.tensors.push_back(ST(std::format("blk.{}.attn_k.weight", i), {width, kv_heads * head_dim}));
    s.tensors.push_back(ST(std::format("blk.{}.attn_v.weight", i), {width, kv_heads * head_dim}));
    s.tensors.push_back(ST(std::format("blk.{}.attn_output.weight", i), {heads * head_dim, width}));
    s.tensors.push_back(
        ST(std::format("blk.{}.attn_q_norm.weight", i), {head_dim}, Encoding::kF32));
    s.tensors.push_back(
        ST(std::format("blk.{}.attn_k_norm.weight", i), {head_dim}, Encoding::kF32));
    s.tensors.push_back(ST(std::format("blk.{}.ffn_norm.weight", i), {width}, Encoding::kF32));
    s.tensors.push_back(ST(std::format("blk.{}.ffn_gate.weight", i), {width, ffn}));
    s.tensors.push_back(ST(std::format("blk.{}.ffn_up.weight", i), {width, ffn}));
    s.tensors.push_back(ST(std::format("blk.{}.ffn_down.weight", i), {ffn, width}));
  }
  return s;
}

TEST(DsparkUnifiedMappingTest, AllThreeGgufDenseDsparkDraftersComposeCleanly) {
  // 1. LFM2.5-8B-A1B-DSpark (sample_from_anchor absent -> defaults true -> anchor_row=false)
  {
    auto target = MakeMinimalTarget("lfm2moe", 24, 2048, 128000);
    auto src = MakeDenseDsparkGgufSource(5, 2048, 6144, 32, 8, 64, 5, 128000, 256, true, true);
    std::vector<sp::SourceValue> vals{
        {"dflash.block_count", I(5)},
        {"dflash.context_length", I(128000)},
        {"dflash.embedding_length", I(2048)},
        {"dflash.feed_forward_length", I(6144)},
        {"dflash.attention.head_count", I(32)},
        {"dflash.attention.head_count_kv", I(8)},
        {"dflash.attention.key_length", I(64)},
        {"dflash.attention.value_length", I(64)},
        {"dflash.rope.freq_base", R(5000000.0)},
        {"dflash.attention.layer_norm_rms_epsilon", R(1e-5)},
        {"dflash.block_size", I(9)},
        {"dflash.target_layers", std::vector<std::int64_t>{3, 7, 11, 15, 19}},
        {"tokenizer.ggml.mask_token_id", I(125017)},
    };
    auto composed = sp::ComposeDrafter(target, sp::mappings::LlamaMapping(),
                                       sp::mappings::DsparkDenseGgufMapping(), src, vals);
    ASSERT_TRUE(composed.has_value()) << composed.error();
    const auto& ds = composed->stages.back();
    ASSERT_TRUE(ds.drafting.has_value());
    const auto* blk = std::get_if<sp::BlockDraft>(&*ds.drafting);
    ASSERT_NE(blk, nullptr);
    EXPECT_FALSE(blk->anchor_row);
    EXPECT_EQ(blk->max_proposals, 9U);
    EXPECT_EQ(blk->fill_token, 125017);
    // Entering taps: [3, 7, 11, 15, 19] -> layers [2, 6, 10, 14, 18].
    ASSERT_EQ(composed->stages.front().taps.size(), 5U);
    EXPECT_EQ(composed->stages.front().taps[0].layer, 2U);
    EXPECT_EQ(composed->stages.front().taps[4].layer, 18U);
  }

  // 2. MiniCPM5-2.6B-DSpark (sample_from_anchor=true, causal=false)
  {
    auto target = MakeMinimalTarget("llama", 42, 2048, 130560);
    auto src = MakeDenseDsparkGgufSource(5, 2048, 6144, 16, 2, 128, 5, 130560, 256, true, true);
    std::vector<sp::SourceValue> vals{
        {"dflash.block_count", I(5)},
        {"dflash.context_length", I(131072)},
        {"dflash.embedding_length", I(2048)},
        {"dflash.feed_forward_length", I(6144)},
        {"dflash.attention.head_count", I(16)},
        {"dflash.attention.head_count_kv", I(2)},
        {"dflash.attention.key_length", I(128)},
        {"dflash.attention.value_length", I(128)},
        {"dflash.rope.freq_base", R(5000000.0)},
        {"dflash.attention.layer_norm_rms_epsilon", R(1e-6)},
        {"dflash.block_size", I(7)},
        {"dflash.target_layers", std::vector<std::int64_t>{2, 11, 21, 31, 40}},
        {"dflash.sample_from_anchor", B(true)},
        {"dflash.has_confidence_head", B(true)},
        {"dflash.attention.causal", B(false)},
        {"tokenizer.ggml.mask_token_id", I(75982)},
    };
    auto composed = sp::ComposeDrafter(target, sp::mappings::LlamaMapping(),
                                       sp::mappings::DsparkDenseGgufMapping(), src, vals);
    ASSERT_TRUE(composed.has_value()) << composed.error();
    const auto* blk = std::get_if<sp::BlockDraft>(&*composed->stages.back().drafting);
    ASSERT_NE(blk, nullptr);
    EXPECT_FALSE(blk->anchor_row);
    EXPECT_EQ(blk->max_proposals, 7U);
    EXPECT_EQ(composed->stages.front().taps[0].layer, 1U);
    EXPECT_EQ(composed->stages.front().taps[4].layer, 39U);
  }

  // 3. MiniCPM5-15B-A2.5B-DSpark
  {
    auto target = MakeMinimalTarget("minicpm5_moe", 32, 2048, 130560);
    auto src = MakeDenseDsparkGgufSource(5, 2048, 8192, 32, 2, 128, 5, 130560, 256, true, true);
    std::vector<sp::SourceValue> vals{
        {"dflash.block_count", I(5)},
        {"dflash.context_length", I(524288)},
        {"dflash.embedding_length", I(2048)},
        {"dflash.feed_forward_length", I(8192)},
        {"dflash.attention.head_count", I(32)},
        {"dflash.attention.head_count_kv", I(2)},
        {"dflash.attention.key_length", I(128)},
        {"dflash.attention.value_length", I(128)},
        {"dflash.rope.freq_base", R(5000000.0)},
        {"dflash.attention.layer_norm_rms_epsilon", R(1e-6)},
        {"dflash.block_size", I(7)},
        {"dflash.target_layers", std::vector<std::int64_t>{2, 8, 14, 20, 26}},
        {"dflash.sample_from_anchor", B(true)},
        {"dflash.has_confidence_head", B(true)},
        {"tokenizer.ggml.mask_token_id", I(5)},
    };
    auto composed = sp::ComposeDrafter(target, sp::mappings::MiniCpm5MoeMapping(),
                                       sp::mappings::DsparkDenseGgufMapping(), src, vals);
    ASSERT_TRUE(composed.has_value()) << composed.error();
    const auto* blk = std::get_if<sp::BlockDraft>(&*composed->stages.back().drafting);
    ASSERT_NE(blk, nullptr);
    EXPECT_FALSE(blk->anchor_row);
    EXPECT_EQ(blk->max_proposals, 7U);
    EXPECT_EQ(composed->stages.front().taps[0].layer, 1U);
    EXPECT_EQ(composed->stages.front().taps[4].layer, 25U);
  }
}

TEST(DsparkUnifiedMappingTest, NemotronHfDsparkComposesWithBonusAnchorCausalSwaAndSinks) {
  // 4. NVIDIA Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark
  auto target = MakeMinimalTarget("nemotron_h", 54, 2688, 131072);
  sp::Source src{.architecture = "qwen3", .container = "safetensors"};
  src.tensors.push_back(ST("token_embd.weight", {2688, 131072}, Encoding::kBF16));
  src.tensors.push_back(ST("fc.weight", {6 * 2688, 2688}, Encoding::kNvfp4));
  src.tensors.push_back(ST("enc.output_norm.weight", {2688}, Encoding::kBF16));
  src.tensors.push_back(ST("output_norm.weight", {2688}, Encoding::kBF16));
  src.tensors.push_back(ST("markov_w1.weight", {512, 131072}, Encoding::kBF16));
  src.tensors.push_back(ST("markov_w2.weight", {512, 131072}, Encoding::kNvfp4));
  for (std::uint32_t i = 0; i < 6; ++i) {
    src.tensors.push_back(ST(std::format("blk.{}.attn_norm.weight", i), {2688}, Encoding::kBF16));
    src.tensors.push_back(
        ST(std::format("blk.{}.attn_q.weight", i), {2688, 4096}, Encoding::kBF16));
    src.tensors.push_back(ST(std::format("blk.{}.attn_k.weight", i), {2688, 256}, Encoding::kBF16));
    src.tensors.push_back(ST(std::format("blk.{}.attn_v.weight", i), {2688, 256}, Encoding::kBF16));
    src.tensors.push_back(
        ST(std::format("blk.{}.attn_output.weight", i), {4096, 2688}, Encoding::kBF16));
    src.tensors.push_back(ST(std::format("blk.{}.attn_q_norm.weight", i), {128}, Encoding::kBF16));
    src.tensors.push_back(ST(std::format("blk.{}.attn_k_norm.weight", i), {128}, Encoding::kBF16));
    src.tensors.push_back(ST(std::format("blk.{}.attn_sinks.weight", i), {32}, Encoding::kF32));
    src.tensors.push_back(ST(std::format("blk.{}.ffn_norm.weight", i), {2688}, Encoding::kBF16));
    src.tensors.push_back(
        ST(std::format("blk.{}.ffn_gate.weight", i), {2688, 6144}, Encoding::kNvfp4));
    src.tensors.push_back(
        ST(std::format("blk.{}.ffn_up.weight", i), {2688, 6144}, Encoding::kNvfp4));
    src.tensors.push_back(
        ST(std::format("blk.{}.ffn_down.weight", i), {6144, 2688}, Encoding::kNvfp4));
  }
  std::vector<sp::SourceValue> vals{
      {"block_count", I(6)},
      {"context_length", I(1048576)},
      {"embedding_length", I(2688)},
      {"feed_forward_length", I(6144)},
      {"attention.head_count", I(32)},
      {"attention.head_count_kv", I(2)},
      {"attention.key_length", I(128)},
      {"rope.freq_base", R(10000.0)},
      {"attention.layer_norm_rms_epsilon", R(1e-6)},
      {"attention.sliding_window", I(1024)},
      {"attention.causal", B(true)},
      {"dflash.block_size", I(8)},
      {"tokenizer.ggml.mask_token_id", I(990)},
      {"target_layers", std::vector<std::int64_t>{1, 5, 19, 29, 41, 51}},
      {"sample_from_anchor", B(false)},
      {"hidden_act", std::string("silu")},
      {"attention_bias", B(false)},
  };
  auto composed = sp::ComposeDrafter(target, sp::mappings::NemotronHMapping(),
                                     sp::mappings::DsparkHfMapping(), src, vals);
  ASSERT_TRUE(composed.has_value()) << composed.error();
  const auto& ds = composed->stages.back();
  const auto* blk = std::get_if<sp::BlockDraft>(&*ds.drafting);
  ASSERT_NE(blk, nullptr);
  EXPECT_TRUE(blk->anchor_row);
  EXPECT_EQ(blk->max_proposals, 7U);  // block_size(8) - 1 bonus anchor
  EXPECT_EQ(blk->fill_token, 990);
  // Exiting taps (entering = false): exact layers [1, 5, 19, 29, 41, 51].
  ASSERT_EQ(composed->stages.front().taps.size(), 6U);
  EXPECT_EQ(composed->stages.front().taps[0].layer, 1U);
  EXPECT_EQ(composed->stages.front().taps[5].layer, 51U);
  // Own embed_tokens bound locally (stage empty), lm_head borrowed from target.
  const auto table_it = std::ranges::find(ds.embedding->weights, "table", &sp::WeightBinding::role);
  ASSERT_NE(table_it, ds.embedding->weights.end());
  EXPECT_TRUE(table_it->stage.empty());
  const auto head_it =
      std::ranges::find(ds.heads.output->weights, "weight", &sp::WeightBinding::role);
  ASSERT_NE(head_it, ds.heads.output->weights.end());
  EXPECT_EQ(head_it->stage, "target");
}

TEST(DsparkUnifiedMappingTest, BonsaiPrismGgufComposesWithExitingTapsAndLogSnr) {
  // 6. PrismML Ternary-Bonsai-27B-dspark-Q4_1.gguf
  auto target = MakeMinimalTarget("qwen35", 64, 5120, 248320);
  sp::Source src{.architecture = "dspark", .container = "gguf"};
  src.tensors.push_back(ST("token_embd.weight", {5120, 248320}, Encoding::kF16));
  src.tensors.push_back(ST("output.weight", {5120, 248320}, Encoding::kQ4_1));
  src.tensors.push_back(ST("fc.weight", {5 * 5120, 5120}, Encoding::kQ4_1));
  src.tensors.push_back(ST("enc.output_norm.weight", {5120}, Encoding::kF32));
  src.tensors.push_back(ST("output_norm.weight", {5120}, Encoding::kF32));
  src.tensors.push_back(ST("log_snr_fc1.weight", {128, 5120}, Encoding::kBF16));
  src.tensors.push_back(ST("log_snr_fc1.bias", {5120}, Encoding::kF32));
  src.tensors.push_back(ST("log_snr_fc2.weight", {5120, 5120}, Encoding::kBF16));
  src.tensors.push_back(ST("log_snr_fc2.bias", {5120}, Encoding::kF32));
  src.tensors.push_back(ST("markov_w1.weight", {256, 248320}, Encoding::kBF16));
  src.tensors.push_back(ST("markov_w2.weight", {256, 248320}, Encoding::kQ4_1));
  src.tensors.push_back(ST("conf_proj.weight", {5376, 1}, Encoding::kQ4_1));
  src.tensors.push_back(ST("conf_proj.bias", {1}, Encoding::kF32));
  for (std::uint32_t i = 0; i < 6; ++i) {
    src.tensors.push_back(ST(std::format("blk.{}.attn_norm.weight", i), {5120}, Encoding::kF32));
    src.tensors.push_back(
        ST(std::format("blk.{}.attn_q.weight", i), {5120, 5120}, Encoding::kQ4_1));
    src.tensors.push_back(ST(std::format("blk.{}.attn_k.weight", i), {5120, 512}, Encoding::kQ4_1));
    src.tensors.push_back(ST(std::format("blk.{}.attn_v.weight", i), {5120, 512}, Encoding::kQ4_1));
    src.tensors.push_back(
        ST(std::format("blk.{}.attn_output.weight", i), {5120, 5120}, Encoding::kQ4_1));
    src.tensors.push_back(ST(std::format("blk.{}.attn_q_norm.weight", i), {128}, Encoding::kF32));
    src.tensors.push_back(ST(std::format("blk.{}.attn_k_norm.weight", i), {128}, Encoding::kF32));
    src.tensors.push_back(ST(std::format("blk.{}.ffn_norm.weight", i), {5120}, Encoding::kF32));
    src.tensors.push_back(
        ST(std::format("blk.{}.ffn_gate.weight", i), {5120, 5120}, Encoding::kQ4_1));
    src.tensors.push_back(
        ST(std::format("blk.{}.ffn_up.weight", i), {5120, 5120}, Encoding::kQ4_1));
    src.tensors.push_back(
        ST(std::format("blk.{}.ffn_down.weight", i), {5120, 5120}, Encoding::kQ4_1));
  }
  std::vector<sp::SourceValue> vals{
      {"dspark.block_count", I(6)},
      {"dspark.context_length", I(4096)},
      {"dspark.embedding_length", I(5120)},
      {"dspark.feed_forward_length", I(5120)},
      {"dspark.attention.head_count", I(40)},
      {"dspark.attention.head_count_kv", I(4)},
      {"dspark.attention.key_length", I(128)},
      {"dspark.attention.value_length", I(128)},
      {"dspark.rope.freq_base", R(10000000.0)},
      {"dspark.attention.layer_norm_rms_epsilon", R(1e-6)},
      {"block_size", I(4)},
      {"mask_token_id", I(248319)},
      {"target_layers", std::vector<std::int64_t>{1, 16, 31, 46, 61}},
      {"min_log_snr", R(-9.0)},
      {"max_log_snr", R(9.0)},
  };
  auto composed = sp::ComposeDrafter(target, sp::mappings::Qwen35Mapping(),
                                     sp::mappings::DsparkPrismGgufMapping(), src, vals);
  ASSERT_TRUE(composed.has_value()) << composed.error();
  const auto& ds = composed->stages.back();
  const auto* blk = std::get_if<sp::BlockDraft>(&*ds.drafting);
  ASSERT_NE(blk, nullptr);
  EXPECT_FALSE(blk->anchor_row);
  EXPECT_EQ(blk->max_proposals, 4U);
  EXPECT_EQ(blk->fill_token, 248319);
  // Exiting taps (entering = false): [1, 16, 31, 46, 61] without off-by-1 shift!
  ASSERT_EQ(composed->stages.front().taps.size(), 5U);
  EXPECT_EQ(composed->stages.front().taps[0].layer, 1U);
  EXPECT_EQ(composed->stages.front().taps[4].layer, 61U);
  // Own token_embd and own output bound locally (stage empty).
  EXPECT_TRUE(ds.embedding->weights[0].stage.empty());
  EXPECT_TRUE(ds.heads.output->weights[0].stage.empty());
}

TEST(DsparkUnifiedMappingTest, Inkling2GgufBothUnfoldedAndFoldedComposeCleanly) {
  // 5. Inkling-2-Mini GGUF (@ea0c79b2 unfolded and @8078d149 folded)
  auto target = MakeMinimalTarget("inkling2_loop", 48, 2304, 201024, "token_embd.weight",
                                  "output.weight", 30.0, 200058, "token_embd_norm.weight");
  for (const bool folded : {false, true}) {
    sp::Source src{.architecture = "dflash", .container = "gguf"};
    if (folded) {
      src.tensors.push_back(ST("token_embd_norm.weight", {2304}, Encoding::kF32));
      src.tensors.push_back(ST("mask_embd.weight", {2304, 7}, Encoding::kF32));
      src.tensors.push_back(ST("markov_ctx_mix.weight", {4}, Encoding::kF32));
      src.tensors.push_back(ST("markov_ctx_norm.weight", {2304}, Encoding::kF32));
      src.tensors.push_back(ST("markov_w2.weight", {256, 200058}, Encoding::kBF16));
      src.tensors.push_back(ST("markov_w2.bias", {200058}, Encoding::kF32));
    } else {
      src.tensors.push_back(ST("mask_embd.weight", {2304}, Encoding::kF32));
      src.tensors.push_back(ST("dspark_fuse.weight", {4, 4}, Encoding::kF32));
      src.tensors.push_back(ST("dspark_norm.weight", {2304}, Encoding::kF32));
      src.tensors.push_back(ST("dspark_hidden_out.weight", {256, 2304}, Encoding::kBF16));
      src.tensors.push_back(ST("dspark_hidden_out.bias", {2304}, Encoding::kF32));
    }
    src.tensors.push_back(ST("markov_w1.weight", {256, 201024}, Encoding::kBF16));
    src.tensors.push_back(ST("joint_proj.weight", {5120, 768}, Encoding::kBF16));
    src.tensors.push_back(ST("joint_proj.bias", {768}, Encoding::kF32));
    src.tensors.push_back(ST("output_norm.weight", {2304}, Encoding::kF32));
    for (std::uint32_t i = 0; i < 3; ++i) {
      src.tensors.push_back(ST(std::format("blk.{}.attn_norm.weight", i), {2304}, Encoding::kF32));
      src.tensors.push_back(
          ST(std::format("blk.{}.attn_q.weight", i), {2304, 3072}, Encoding::kQ8_0));
      src.tensors.push_back(
          ST(std::format("blk.{}.attn_k.weight", i), {2304, 1024}, Encoding::kQ8_0));
      src.tensors.push_back(
          ST(std::format("blk.{}.attn_v.weight", i), {2304, 1024}, Encoding::kQ8_0));
      src.tensors.push_back(
          ST(std::format("blk.{}.attn_output.weight", i), {3072, 2304}, Encoding::kQ8_0));
      src.tensors.push_back(ST(std::format("blk.{}.attn_q_norm.weight", i), {128}, Encoding::kF32));
      src.tensors.push_back(ST(std::format("blk.{}.attn_k_norm.weight", i), {128}, Encoding::kF32));
      src.tensors.push_back(
          ST(std::format("blk.{}.attn_k_ctx.weight", i), {2304, 1024}, Encoding::kQ8_0));
      src.tensors.push_back(
          ST(std::format("blk.{}.attn_v_ctx.weight", i), {2304, 1024}, Encoding::kQ8_0));
      src.tensors.push_back(
          ST(std::format("blk.{}.attn_k_ctx_norm.weight", i), {128}, Encoding::kF32));
      if (folded) {
        src.tensors.push_back(ST(std::format("blk.{}.ctx_mix.weight", i), {4}, Encoding::kF32));
        src.tensors.push_back(ST(std::format("blk.{}.ctx_norm.weight", i), {2304}, Encoding::kF32));
      } else {
        src.tensors.push_back(
            ST(std::format("blk.{}.dflare_norm.weight", i), {2304}, Encoding::kF32));
      }
      src.tensors.push_back(ST(std::format("blk.{}.ffn_norm.weight", i), {2304}, Encoding::kF32));
      src.tensors.push_back(
          ST(std::format("blk.{}.ffn_gate.weight", i), {2304, 9216}, Encoding::kQ8_0));
      src.tensors.push_back(
          ST(std::format("blk.{}.ffn_up.weight", i), {2304, 9216}, Encoding::kQ8_0));
      src.tensors.push_back(
          ST(std::format("blk.{}.ffn_down.weight", i), {9216, 2304}, Encoding::kQ8_0));
    }
    std::vector<sp::SourceValue> vals{
        {"dflash.block_count", I(3)},
        {"dflash.context_length", I(1048576)},
        {"dflash.embedding_length", I(2304)},
        {"dflash.feed_forward_length", I(9216)},
        {"dflash.attention.head_count", I(24)},
        {"dflash.attention.head_count_kv", I(8)},
        {"dflash.attention.key_length", I(128)},
        {"dflash.attention.value_length", I(128)},
        {"dflash.rope.dimension_count", I(128)},
        {"dflash.rope.freq_base", R(1000000.0)},
        {"dflash.attention.layer_norm_rms_epsilon", R(1e-6)},
        {"dflash.attention.sliding_window", I(folded ? 1025 : 1024)},
        {"dflash.attention.sliding_window_pattern", std::vector<std::int64_t>{1, 0, 1}},
        {"dflash.final_logit_softcapping", R(30.0)},
        {"dflash.block_size", I(8)},
        {"dflash.target_layers", std::vector<std::int64_t>{5, 23, 41, 48}},
        {"dflash.sample_from_anchor", B(false)},
        {"dflash.has_confidence_head", B(false)},
    };
    auto composed = sp::ComposeDrafter(target, sp::mappings::InklingMapping(),
                                       sp::mappings::Inkling2DsparkGgufMapping(), src, vals);
    ASSERT_TRUE(composed.has_value()) << (folded ? "folded: " : "unfolded: ") << composed.error();
    const auto* blk = std::get_if<sp::BlockDraft>(&*composed->stages.back().drafting);
    ASSERT_NE(blk, nullptr);
    EXPECT_TRUE(blk->anchor_row);
    EXPECT_EQ(blk->max_proposals, 7U);
    ASSERT_EQ(composed->stages.front().taps.size(), 4U);
    EXPECT_EQ(composed->stages.front().taps[0].layer, 4U);
    EXPECT_EQ(composed->stages.front().taps[3].point, sp::TapPoint::kPostFinalNorm);
    const auto& ds = composed->stages.back();
    const auto table_it =
        std::ranges::find(ds.embedding->weights, "table", &sp::WeightBinding::role);
    ASSERT_NE(table_it, ds.embedding->weights.end());
    EXPECT_EQ(table_it->tensor, "token_embd.weight");
    EXPECT_EQ(table_it->stage, "target");
    const auto norm_it =
        std::ranges::find(ds.embedding->weights, "embed_norm", &sp::WeightBinding::role);
    ASSERT_NE(norm_it, ds.embedding->weights.end());
    EXPECT_EQ(norm_it->tensor, "token_embd_norm.weight");
    EXPECT_EQ(norm_it->stage, folded ? "" : "target");
    const auto out_it =
        std::ranges::find(ds.heads.output->weights, "weight", &sp::WeightBinding::role);
    ASSERT_NE(out_it, ds.heads.output->weights.end());
    EXPECT_EQ(out_it->tensor, "output.weight");
    EXPECT_EQ(out_it->stage, "target");
    // Injected sliding-window ring cells must be rounded up to a multiple of
    // 256 (>= window + 256) so CausalMaskFits accepts odd windows like 1025 -> 1536.
    ASSERT_EQ(ds.layers.size(), 3U);
    const auto find_param = [](const std::vector<sp::Param>& params, std::string_view name) {
      return std::ranges::find(params, name, &sp::Param::name);
    };
    const auto emb_norm_it = find_param(ds.embedding->params, "fuse_normalized");
    ASSERT_NE(emb_norm_it, ds.embedding->params.end());
    EXPECT_EQ(std::get<bool>(emb_norm_it->value), folded);
    for (std::size_t layer = 0; layer < ds.layers.size(); ++layer) {
      const auto attn_it = std::ranges::find(ds.layers[layer].components, "attention.dense",
                                             &sp::ComponentRef::kind);
      ASSERT_NE(attn_it, ds.layers[layer].components.end());
      const auto cells_it = find_param(attn_it->params, "cells");
      ASSERT_NE(cells_it, attn_it->params.end());
      const std::int64_t expected_cells = (layer == 1U) ? 0 : (folded ? 1536 : 1280);
      EXPECT_EQ(std::get<std::int64_t>(cells_it->value), expected_cells)
          << "folded=" << folded << " layer=" << layer;
      EXPECT_EQ(std::get<std::int64_t>(cells_it->value) % 256, 0);
      const auto ctx_norm_it = find_param(attn_it->params, "ctx_fuse_normalized");
      ASSERT_NE(ctx_norm_it, attn_it->params.end());
      EXPECT_EQ(std::get<bool>(ctx_norm_it->value), folded);
    }
  }
}

TEST(DsparkUnifiedMappingTest, RealArchivedCheckpointsBindCleanlyWhenPresent) {
  struct Case {
    std::string_view path;
    std::string_view component;
    bool is_safetensors = false;
  };
  constexpr std::array<Case, 7> kCases{{
      {"/mnt/llm/checkpoints/hf/LiquidAI/"
       "LFM2.5-8B-A1B-DSpark-GGUF@7ba04ee5ff05a4baf2681fe5ddda6d736581ccdf/"
       "LFM2.5-8B-A1B-DSpark-F16.gguf",
       "dspark_dense", false},
      {"/mnt/llm/checkpoints/hf/magnitudedev/"
       "MiniCPM5-2B-DSpark-GGUF@fbc306afa97f19283820af3089f9306f7b2051cb/MiniCPM5-2.6B-DSpark.gguf",
       "dspark_dense", false},
      {"/mnt/llm/checkpoints/hf/openbmb/"
       "MiniCPM5-15B-A2.5B-DSpark-GGUF@fbb7871fae0a29ca526185497e6aafe15e024e99/"
       "MiniCPM5-15B-A2.5B-DSpark.gguf",
       "dspark_dense", false},
      {"/mnt/llm/checkpoints/hf/nvidia/"
       "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark@"
       "8a0177116d138011e63103110f136ec0ca09ebbf",
       "dspark", true},
      {"/mnt/llm/checkpoints/hf/unsloth/"
       "Inkling-2-Mini-GGUF@ea0c79b2ecd73669e774c8519b79bfabfddbc027/"
       "dspark-Inkling-2-Mini-Q8_0.gguf",
       "inkling2_dspark", false},
      {"/mnt/llm/checkpoints/hf/unsloth/"
       "Inkling-2-Mini-GGUF@8078d149286eec7193795413b9e0643da6d11fa1/Mainline_Support/"
       "dspark-Inkling-2-Mini-Q8_0.gguf_file",
       "inkling2_dspark", false},
      {"/mnt/llm/checkpoints/hf/prism-ml/"
       "Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d/"
       "Ternary-Bonsai-27B-dspark-Q4_1.gguf",
       "dspark", false},
  }};
  for (const Case& c : kCases) {
    if (!fs::exists(c.path)) continue;
    auto ckpt = c.is_safetensors ? import::ReadSafetensors(c.path) : import::ReadGguf(c.path);
    ASSERT_TRUE(ckpt.has_value()) << c.path << ": " << ckpt.error().ToString();
    auto bound = import::NormalizationBound(*ckpt, {.component = c.component});
    EXPECT_TRUE(bound.has_value())
        << c.path << " (" << c.component << "): " << bound.error().ToString();
  }
}

TEST(DsparkUnifiedMappingTest, TiedEmbeddingTargetComposesDsparkOutputHead) {
  auto target = MakeMinimalTarget("lfm2moe", 24, 2048, 65536);
  // Tied embeddings: target has no output.weight; heads.output binds token_embd.weight.
  target.stages.front().heads.output->weights = {
      sp::WeightBinding{.role = "weight", .tensor = "token_embd.weight"},
  };
  auto src = MakeDenseDsparkGgufSource(5, 2048, 6144, 32, 8, 64, 5, 65536, 256, true, true);
  std::vector<sp::SourceValue> vals{
      {"dflash.block_count", I(5)},
      {"dflash.context_length", I(128000)},
      {"dflash.embedding_length", I(2048)},
      {"dflash.feed_forward_length", I(6144)},
      {"dflash.attention.head_count", I(32)},
      {"dflash.attention.head_count_kv", I(8)},
      {"dflash.attention.key_length", I(64)},
      {"dflash.attention.value_length", I(64)},
      {"dflash.rope.freq_base", R(5000000.0)},
      {"dflash.attention.layer_norm_rms_epsilon", R(1e-5)},
      {"dflash.block_size", I(9)},
      {"dflash.target_layers", std::vector<std::int64_t>{3, 7, 11, 15, 19}},
      {"tokenizer.ggml.mask_token_id", I(65000)},
  };
  auto composed = sp::ComposeDrafter(target, sp::mappings::Lfm2Mapping(),
                                     sp::mappings::DsparkDenseGgufMapping(), src, vals);
  ASSERT_TRUE(composed.has_value()) << composed.error();
  const auto& drafter_out = composed->stages.back().heads.output;
  ASSERT_TRUE(drafter_out.has_value());
  const auto weight_it =
      std::ranges::find(drafter_out->weights, "weight", &sp::WeightBinding::role);
  ASSERT_NE(weight_it, drafter_out->weights.end());
  EXPECT_EQ(weight_it->tensor, "token_embd.weight");
  EXPECT_EQ(weight_it->stage, "target");
}

TEST(DsparkUnifiedMappingTest, RealLfm25DsparkComposesOntoTiedTargetWhenPresent) {
  constexpr std::string_view kTargetPath =
      "/mnt/llm/checkpoints/hf/LiquidAI/"
      "LFM2.5-8B-A1B-GGUF@49c14831707011e64d70b2ebd8462ba08d608434/"
      "LFM2.5-8B-A1B-Q8_0.gguf";
  constexpr std::string_view kDrafterPath =
      "/mnt/llm/checkpoints/hf/LiquidAI/"
      "LFM2.5-8B-A1B-DSpark-GGUF@7ba04ee5ff05a4baf2681fe5ddda6d736581ccdf/"
      "LFM2.5-8B-A1B-DSpark-F16.gguf";
  if (!fs::exists(kTargetPath) || !fs::exists(kDrafterPath)) {
    GTEST_SKIP() << "NAS LFM2.5-8B-A1B target or DSpark drafter not mounted";
  }
  auto target_ckpt = import::ReadGguf(kTargetPath);
  ASSERT_TRUE(target_ckpt.has_value()) << target_ckpt.error().ToString();
  auto target_cost = import::NormalizationBound(*target_ckpt);
  ASSERT_TRUE(target_cost.has_value()) << target_cost.error().ToString();
  auto target_norm = import::Normalize(*target_ckpt, {.metadata_bytes = target_cost->metadata_bytes,
                                                      .work_units = target_cost->work_units});
  ASSERT_TRUE(target_norm.has_value()) << target_norm.error().ToString();

  auto drafter_ckpt = import::ReadGguf(kDrafterPath);
  ASSERT_TRUE(drafter_ckpt.has_value()) << drafter_ckpt.error().ToString();
  auto drafter_cost = import::NormalizationBound(*drafter_ckpt, {.component = "dspark_dense"});
  ASSERT_TRUE(drafter_cost.has_value()) << drafter_cost.error().ToString();

  import::NormalizationTarget norm_target{
      .mapping = &sp::mappings::Lfm2MoeMapping(),
      .model = target_norm->spec(),
      .source = target_norm->canonical(),
  };
  auto drafter_norm = import::Normalize(
      *drafter_ckpt,
      {.metadata_bytes = drafter_cost->metadata_bytes, .work_units = drafter_cost->work_units},
      &norm_target, {.component = "dspark_dense"});
  ASSERT_TRUE(drafter_norm.has_value()) << drafter_norm.error().ToString();

  const auto& drafter_stage = drafter_norm->spec().stages.back();
  ASSERT_TRUE(drafter_stage.heads.output.has_value());
  const auto weight_it =
      std::ranges::find(drafter_stage.heads.output->weights, "weight", &sp::WeightBinding::role);
  ASSERT_NE(weight_it, drafter_stage.heads.output->weights.end());
  EXPECT_EQ(weight_it->tensor, "token_embd.weight");
  EXPECT_EQ(weight_it->stage, "target");
}

TEST(DsparkUnifiedMappingTest, RealInkling2GgufDsparkPairsComposeWhenPresent) {
  struct Pair {
    std::string_view label;
    std::string_view target_path;
    std::string_view drafter_path;
    bool own_embed_norm;
  };
  constexpr std::array<Pair, 2> kPairs{{
      {.label = "ea0c79b2_unfolded",
       .target_path = "/mnt/llm/checkpoints/hf/unsloth/"
                      "Inkling-2-Mini-GGUF@ea0c79b2ecd73669e774c8519b79bfabfddbc027/"
                      "Inkling-2-Mini-UD-Q8_K_XL.gguf",
       .drafter_path = "/mnt/llm/checkpoints/hf/unsloth/"
                       "Inkling-2-Mini-GGUF@ea0c79b2ecd73669e774c8519b79bfabfddbc027/"
                       "dspark-Inkling-2-Mini-Q8_0.gguf",
       .own_embed_norm = false},
      {.label = "8078d149_folded",
       .target_path =
           "/mnt/llm/checkpoints/hf/unsloth/"
           "Inkling-2-Mini-GGUF@8078d149286eec7193795413b9e0643da6d11fa1/Mainline_Support/"
           "Inkling-2-Mini-UD-Q8_K_XL.gguf_file",
       .drafter_path =
           "/mnt/llm/checkpoints/hf/unsloth/"
           "Inkling-2-Mini-GGUF@8078d149286eec7193795413b9e0643da6d11fa1/Mainline_Support/"
           "dspark-Inkling-2-Mini-Q8_0.gguf_file",
       .own_embed_norm = true},
  }};
  bool ran_any = false;
  for (const Pair& pair : kPairs) {
    if (!fs::exists(pair.target_path) || !fs::exists(pair.drafter_path)) continue;
    ran_any = true;
    SCOPED_TRACE(pair.label);
    auto target_ckpt = import::ReadGguf(pair.target_path);
    ASSERT_TRUE(target_ckpt.has_value()) << target_ckpt.error().ToString();
    auto target_cost = import::NormalizationBound(*target_ckpt);
    ASSERT_TRUE(target_cost.has_value()) << target_cost.error().ToString();
    auto target_norm = import::Normalize(
        *target_ckpt,
        {.metadata_bytes = target_cost->metadata_bytes, .work_units = target_cost->work_units});
    ASSERT_TRUE(target_norm.has_value()) << target_norm.error().ToString();

    auto drafter_ckpt = import::ReadGguf(pair.drafter_path);
    ASSERT_TRUE(drafter_ckpt.has_value()) << drafter_ckpt.error().ToString();
    auto drafter_cost = import::NormalizationBound(*drafter_ckpt, {.component = "inkling2_dspark"});
    ASSERT_TRUE(drafter_cost.has_value()) << drafter_cost.error().ToString();

    import::NormalizationTarget norm_target{
        .mapping = &sp::mappings::InklingMapping(),
        .model = target_norm->spec(),
        .source = target_norm->canonical(),
    };
    auto drafter_norm = import::Normalize(
        *drafter_ckpt,
        {.metadata_bytes = drafter_cost->metadata_bytes, .work_units = drafter_cost->work_units},
        &norm_target, {.component = "inkling2_dspark"});
    ASSERT_TRUE(drafter_norm.has_value()) << drafter_norm.error().ToString();

    const auto& ds = drafter_norm->spec().stages.back();
    ASSERT_TRUE(ds.embedding.has_value());
    const auto table_it =
        std::ranges::find(ds.embedding->weights, "table", &sp::WeightBinding::role);
    ASSERT_NE(table_it, ds.embedding->weights.end());
    EXPECT_EQ(table_it->tensor, "token_embd.weight");
    EXPECT_EQ(table_it->stage, "target");

    const auto norm_it =
        std::ranges::find(ds.embedding->weights, "embed_norm", &sp::WeightBinding::role);
    ASSERT_NE(norm_it, ds.embedding->weights.end());
    EXPECT_EQ(norm_it->tensor, "token_embd_norm.weight");
    EXPECT_EQ(norm_it->stage, pair.own_embed_norm ? "" : "target");

    ASSERT_TRUE(ds.heads.output.has_value());
    const auto out_it =
        std::ranges::find(ds.heads.output->weights, "weight", &sp::WeightBinding::role);
    ASSERT_NE(out_it, ds.heads.output->weights.end());
    EXPECT_EQ(out_it->tensor, "output.weight");
    EXPECT_EQ(out_it->stage, "target");
  }
  if (!ran_any) {
    GTEST_SKIP() << "NAS Inkling-2-Mini GGUF target or DSpark drafter not mounted";
  }
}

}  // namespace
}  // namespace llmp
