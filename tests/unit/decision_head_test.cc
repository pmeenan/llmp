// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The decision head's components (components/decision_head.cc) composed by
// the Clef mapping (spec/mappings/clef.cc), compiled by the spatial compiler
// with the backbone's lexical table as a borrowed weight, against upstream
// PyTorch: joint_schema_model.py's JointSchemaHead in float64 on each real
// archived joint_head.safetensors (the golden of tools/reference/
// clef_head_golden.py, docs/experiments/m35-clef-decision-head-and-execution/
// golden/). The inputs are the golden's exact integer-hash recipe; the head's
// BF16 weights are bound in their source encoding (the reference executor
// decodes them). Bound: 1e-4 absolute on every logit and probability, the
// golden's own bound (fixed before its generator ran, clef_pipeline_test).
//
// Also: each component's FP64 reference chain (SpatialOps::reference) over
// the same inputs, the same bound; a padded geometry (more rows, questions,
// options and tokens than the record) leaves the record's logits within
// 1e-6 of the exact geometry's; and the mapping's refusals.

#include "components/decision_head.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "components/spatial.h"
#include "import/decision_pipeline.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/readers/safetensors.h"
#include "kernels/reference/decode.h"
#include "kernels/reference/exec.h"
#include "spec/decision.h"
#include "spec/mapping.h"
#include "spec/mappings/clef.h"
#include "support/golden.h"

namespace {
namespace co = llmp::components;
namespace sp = llmp::spec;
namespace json = llmp::base::json;
namespace golden = llmp::test_support::golden;

struct Inputs {
  std::uint32_t seq = 0, vocab = 0;
  std::vector<std::int32_t> ids;
  std::vector<co::DecisionQuestion> questions;
  std::uint32_t multiplier = 0;
  struct Recipe {
    std::uint32_t seed = 0;
    int scale_log2 = 0;
  } hidden, table;
  std::vector<float> Hashed(std::size_t count, const Recipe& r) const {
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t h = static_cast<std::uint32_t>(i) * multiplier + r.seed;
      const auto centred = static_cast<std::int32_t>(h >> 8) - (std::int32_t{1} << 23);
      out[i] = std::ldexp(static_cast<float>(centred), r.scale_log2 - 23);
    }
    return out;
  }
};

json::Value Member(const json::Value& v, std::string_view key) {
  auto found = v.find(key);
  EXPECT_TRUE(found.has_value()) << key;
  return *found;
}
std::uint32_t U32(const json::Value& v) { return static_cast<std::uint32_t>(v.int64().value()); }

Inputs ReadInputs(const json::Value& root) {
  Inputs in;
  const auto inputs = Member(root, "inputs");
  in.seq = U32(Member(inputs, "seq_len"));
  in.vocab = U32(Member(inputs, "vocab"));
  in.multiplier = U32(Member(inputs, "hash_multiplier"));
  for (auto [key, out] : {std::pair{"hidden", &in.hidden}, std::pair{"table", &in.table}}) {
    const auto r = Member(inputs, key);
    *out = {.seed = U32(Member(r, "seed")),
            .scale_log2 = static_cast<int>(Member(r, "scale_log2").int64().value())};
  }
  const auto ids = Member(inputs, "input_ids");
  for (std::size_t i = 0; i < ids.size(); ++i)
    in.ids.push_back(static_cast<std::int32_t>(ids.at(i).int64().value()));
  const auto questions = Member(inputs, "questions");
  const auto span = [](const json::Value& v) {
    return std::pair<std::uint32_t, std::uint32_t>{U32(v.at(0)), U32(v.at(1))};
  };
  for (std::size_t q = 0; q < questions.size(); ++q) {
    const auto jq = questions.at(q);
    co::DecisionQuestion dq{.type = static_cast<std::uint8_t>(U32(Member(jq, "type"))),
                            .span = span(Member(jq, "question_span"))};
    const auto spans = Member(jq, "option_spans");
    for (std::size_t o = 0; o < spans.size(); ++o) dq.options.push_back(span(spans.at(o)));
    in.questions.push_back(std::move(dq));
  }
  return in;
}

// The head's artifact view: its tensors as the importer reads them, with
// their bytes.
struct Head {
  llmp::import::Checkpoint checkpoint;
  std::vector<co::BoundTensor> tensors;
  std::map<std::string, std::vector<std::byte>> bytes;
  sp::mappings::ClefHeadFacts facts;
};
std::expected<Head, std::string> ReadHead(const std::filesystem::path& dir) {
  auto read = llmp::import::ReadSafetensorsSidecar(dir, "joint_head.safetensors",
                                                   "joint_head_config.json", "clef_joint_head");
  if (!read) return std::unexpected(read.error().ToString());
  Head head{.checkpoint = std::move(*read), .tensors = {}, .bytes = {}, .facts = {}};
  const auto value = [&](std::string_view key) -> std::uint64_t {
    const auto* v = head.checkpoint.FindValue(key);
    return v != nullptr && std::holds_alternative<std::int64_t>(*v)
               ? static_cast<std::uint64_t>(std::get<std::int64_t>(*v))
               : 0;
  };
  head.facts = {.hidden = value("hidden_size"),
                .width = value("width"),
                .routing_layers = value("routing_layers"),
                .layers = value("layers"),
                .heads = value("heads"),
                .feedforward = value("feedforward"),
                .lexical_tensor = "output.weight"};
  for (std::size_t i = 0; i < head.checkpoint.tensors.size(); ++i) {
    const auto& t = head.checkpoint.tensors[i];
    head.tensors.push_back({.name = t.name, .format = t.format});
    std::vector<std::byte> data(t.extent.bytes);
    auto ok = head.checkpoint.Read(t.extent, 0, data);
    if (!ok) return std::unexpected(ok.error().ToString());
    head.bytes.emplace(t.name, std::move(data));
  }
  return head;
}

struct Run {
  std::vector<double> logits;  // every option, question by question
};

// The head over `geometry` on the reference executor (graph) and the
// components' FP64 references (chain).
std::expected<std::pair<Run, Run>, std::string> RunHead(const Head& head, const Inputs& in,
                                                        const co::DecisionGeometry& geometry) {
  auto stage = sp::mappings::ClefHeadStage(head.facts, "head", "hidden");
  if (!stage) return std::unexpected(stage.error());
  // The typed stage alone, as admission compiles it.
  sp::ModelSpec spec{.pipeline = sp::PipelineKind::kImage, .stages = {}};
  stage->artifact = 0;
  stage->reads.clear();
  spec.stages.push_back(*stage);
  sp::Canonicalize(spec);
  const std::uint64_t h = head.facts.hidden;
  const auto table_values = in.Hashed(std::size_t{in.vocab} * h, in.table);
  const std::vector<co::BoundTensor> backbone{
      {.name = "output.weight",
       .format = llmp::ir::Dense(llmp::format::Encoding::kF32,
                                 llmp::ir::ShapeOf({h, std::uint64_t{in.vocab}}))}};
  const std::array borrowed{
      co::SpatialBuildOptions::Borrowed{.stage = "backbone", .index = 1, .tensors = backbone}};
  auto inputs = co::MakeDecisionInputs(in.ids, in.questions, geometry);
  if (!inputs) return std::unexpected(inputs.error());
  const std::array tables{std::span<const co::BoundTensor>(head.tensors)};
  const std::array owners{co::SpatialOwner{.owner = 0, .shape = {1, geometry.rows, h, 1}}};
  auto graph = co::BuildSpatialStep(
      spec, tables, owners,
      {.charge = [](std::uint64_t) { return true; }, .release = [](std::uint64_t) {}},
      {.reference_buffers = false,
       .inputs = inputs->ports,
       .stage = 0,
       .token_rows = true,
       .borrowed = borrowed});
  if (!graph) return std::unexpected("build: " + graph.error());
  auto exec = llmp::kernels::reference::Executor::Create(graph->graph());
  if (!exec) return std::unexpected("executor: " + exec.error().detail);
  // The rows: F32 [hidden, T], the record's then zero padding.
  auto hidden = in.Hashed(std::size_t{in.seq} * h, in.hidden);
  hidden.resize(std::size_t{geometry.rows} * h, 0.0F);
  const auto roots = graph->graph().inputs();
  if (roots.size() != 1 + inputs->bytes.size()) return std::unexpected("graph inputs differ");
  if (auto r = exec->BindValues(roots[0], hidden); !r) return std::unexpected(r.error().detail);
  for (std::size_t p = 0; p < inputs->bytes.size(); ++p) {
    const std::array part{llmp::kernels::reference::PartView{.bytes = inputs->bytes[p]}};
    if (auto r = exec->Bind(roots[p + 1], part); !r) return std::unexpected(r.error().detail);
  }
  const auto table_bytes = std::as_bytes(std::span(table_values));
  for (const auto& weight : graph->weights()) {
    const auto& name = weight.parts.at(0).first;
    std::span<const std::byte> data;
    if (weight.ref.stage == 1) {
      if (name != "output.weight") return std::unexpected("a borrowed weight is not the table");
      data = table_bytes;
    } else {
      const auto at = head.bytes.find(name);
      if (at == head.bytes.end()) return std::unexpected("no bytes for " + name);
      data = at->second;
    }
    const std::array part{llmp::kernels::reference::PartView{.bytes = data}};
    if (auto r = exec->Bind(weight.tensor, part); !r)
      return std::unexpected(name + ": " + r.error().detail);
  }
  if (auto r = exec->Run(); !r) return std::unexpected("run: " + r.error().detail);
  auto values = exec->Values(graph->graph().outputs()[0]);
  if (!values) return std::unexpected(values.error().detail);
  Run graph_run;
  graph_run.logits.assign(values->begin(), values->end());

  // The FP64 chain: each component's reference over its links' values.
  auto instances = co::InstancesOf(spec, 0);
  if (!instances) return std::unexpected(instances.error());
  std::vector<std::vector<double>> port_values;
  for (std::size_t p = 0; p < inputs->bytes.size(); ++p) {
    const auto& bytes = inputs->bytes[p];
    std::vector<double> v(bytes.size() / 4);
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (inputs->ports[p].encoding == llmp::format::Encoding::kI32) {
        std::int32_t x = 0;
        std::memcpy(&x, bytes.data() + 4 * i, 4);
        v[i] = x;
      } else {
        float x = 0;
        std::memcpy(&x, bytes.data() + 4 * i, 4);
        v[i] = x;
      }
    }
    port_values.push_back(std::move(v));
  }
  // Value 0: the tap rows in the channel layout {1, T, h, 1}.
  std::vector<std::vector<double>> values_of;
  std::vector<co::SpatialShape> shapes_of;
  {
    std::vector<double> channel(hidden.size());
    for (std::uint64_t r = 0; r < geometry.rows; ++r)
      for (std::uint64_t c = 0; c < h; ++c) channel[r + geometry.rows * c] = hidden[r * h + c];
    values_of.push_back(std::move(channel));
    shapes_of.push_back({1, geometry.rows, h, 1});
  }
  std::size_t index = 0;
  for (const auto& layer : instances->layers)
    for (const auto& instance : layer) {
      const auto& link = spec.stages[0].links[index++];
      const auto pick = [&](std::optional<std::uint16_t> value, std::optional<std::uint16_t> port)
          -> std::optional<std::pair<std::span<const double>, co::SpatialShape>> {
        if (port)
          return std::pair{std::span<const double>(port_values[*port]), inputs->ports[*port].shape};
        if (value) return std::pair{std::span<const double>(values_of[*value]), shapes_of[*value]};
        return std::nullopt;
      };
      const auto input =
          pick(link.input_port ? std::nullopt : std::optional(link.input), link.input_port);
      const auto aux = pick(link.auxiliary, link.auxiliary_port);
      const auto carry = pick(link.carry, link.carry_port);
      std::vector<std::vector<float>> decoded_storage;
      for (const auto& binding : instance.ref->weights) {
        std::vector<float> decoded;
        std::span<const std::byte> data;
        llmp::format::TensorFormat format;
        if (!binding.stage.empty()) {
          data = table_bytes;
          format = backbone[0].format;
        } else {
          data = head.bytes.at(binding.tensor);
          format = std::ranges::find(head.tensors, binding.tensor, &co::BoundTensor::name)->format;
        }
        const std::array part{llmp::kernels::reference::PartView{.bytes = data}};
        const auto& ne = format.shape.ne;
        std::vector<float> values_decoded(ne[0] * ne[1] * ne[2] * ne[3]);
        if (!llmp::kernels::reference::DecodeRows(format, part, 0, 0, ne[1] * ne[2] * ne[3],
                                                  values_decoded))
          return std::unexpected("decode " + binding.tensor);
        decoded_storage.push_back(std::move(values_decoded));
      }
      std::vector<std::span<const float>> weights(decoded_storage.begin(), decoded_storage.end());
      co::SpatialRefIO io{.instance = instance,
                          .shape = input->second,
                          .input = input->first,
                          .auxiliary = aux ? aux->first : std::span<const double>{},
                          .auxiliary_shape = aux ? std::optional(aux->second) : std::nullopt,
                          .carry = carry ? carry->first : std::span<const double>{},
                          .carry_shape = carry ? std::optional(carry->second) : std::nullopt,
                          .weights = weights};
      if (auto r = co::RunSpatialReference(io); !r)
        return std::unexpected(std::string(instance.def->kind) + ": " + r.error());
      auto out_shape = co::InferSpatialOutput(
          instance, {.shape = io.shape, .encoding = instance.def->spatial->input_encoding},
          aux ? std::optional(co::SpatialOperand{
                    .shape = aux->second, .encoding = instance.def->spatial->auxiliary_encoding})
              : std::nullopt,
          carry ? std::optional(co::SpatialOperand{
                      .shape = carry->second, .encoding = instance.def->spatial->carry_encoding})
                : std::nullopt);
      if (!out_shape) return std::unexpected(out_shape.error());
      values_of.push_back(std::move(io.output));
      shapes_of.push_back(out_shape->shape);
    }
  Run chain;
  chain.logits = values_of.back();
  return std::pair{std::move(graph_run), std::move(chain)};
}

std::vector<double> Softmax(std::span<const double> logits) {
  double best = -INFINITY, sum = 0;
  for (const double v : logits) best = std::max(best, v);
  std::vector<double> out;
  for (const double v : logits) sum += out.emplace_back(std::exp(v - best));
  for (auto& v : out) v /= sum;
  return out;
}

TEST(DecisionHeadTest, RealCheckpointMatchesUpstreamJointSchemaHead) {
  constexpr double kBound = 1e-4;
  auto doc = golden::LoadJson("m35-clef-decision-head-and-execution", "clef_head_golden.json");
  ASSERT_TRUE(doc.has_value()) << doc.error();
  const auto root = doc->root();
  const auto in = ReadInputs(root);
  auto need = co::DecisionNeeds(in.seq, in.questions);
  ASSERT_TRUE(need) << need.error();
  const auto cases = Member(root, "cases");
  for (std::size_t c = 0; c < cases.size(); ++c) {
    const auto tc = cases.at(c);
    const std::string_view checkpoint = Member(tc, "checkpoint").string();
    // Clef-Omni's joint_schema_model.py differs (its own head): not this
    // mapping's.
    if (checkpoint.starts_with("Cloudflare/clef-omni")) continue;
    auto archived = doc->checkpoint(checkpoint.substr(0, checkpoint.find('@')));
    ASSERT_TRUE(archived.has_value()) << archived.error();
    auto head = ReadHead((*archived)->dir);
    ASSERT_TRUE(head) << head.error();
    ASSERT_EQ(head->facts.hidden, U32(Member(tc, "hidden_size")));
    auto exact = RunHead(*head, in, *need);
    ASSERT_TRUE(exact) << checkpoint << ": " << exact.error();
    // Padding: more rows, questions, options and tokens than the record.
    const co::DecisionGeometry padded{.rows = need->rows + 13,
                                      .questions = need->questions + 2,
                                      .options = need->options + 5,
                                      .tokens = need->tokens + 7};
    auto wide = RunHead(*head, in, padded);
    ASSERT_TRUE(wide) << checkpoint << ": " << wide.error();
    const auto expected = Member(tc, "questions");
    std::size_t at = 0;
    double worst = 0, worst_pad = 0;
    for (std::size_t q = 0; q < expected.size(); ++q) {
      const auto logits = Member(expected.at(q), "logits");
      const auto probs = Member(expected.at(q), "probabilities");
      for (const auto* run : {&exact->first, &exact->second}) {
        const auto mine = Softmax(std::span(run->logits).subspan(at, logits.size()));
        for (std::size_t o = 0; o < logits.size(); ++o) {
          const double logit = logits.at(o).float64().value();
          const double prob = probs.at(o).float64().value();
          EXPECT_NEAR(run->logits[at + o], logit, kBound) << checkpoint << " q" << q << " o" << o;
          EXPECT_NEAR(mine[o], prob, kBound) << checkpoint << " q" << q << " o" << o;
          worst =
              std::max({worst, std::abs(run->logits[at + o] - logit), std::abs(mine[o] - prob)});
        }
      }
      for (std::size_t o = 0; o < logits.size(); ++o) {
        EXPECT_NEAR(wide->first.logits[at + o], exact->first.logits[at + o], 1e-6);
        EXPECT_NEAR(wide->second.logits[at + o], exact->second.logits[at + o], 1e-6);
        worst_pad =
            std::max(worst_pad, std::abs(wide->first.logits[at + o] - exact->first.logits[at + o]));
      }
      at += logits.size();
    }
    std::cout << checkpoint << ": largest deviation from upstream float64 " << worst
              << ", padded geometry from exact " << worst_pad << "\n";
  }
}

TEST(DecisionHeadTest, InputsCarryTheRecordsSpansAndMaskItsPadding) {
  const std::vector<std::int32_t> prompt{5, 6, 7, 8, 9, 10};
  const std::vector<co::DecisionQuestion> questions{
      {.type = 1, .span = {0, 2}, .options = {{2, 3}, {3, 5}}}};
  auto need = co::DecisionNeeds(6, questions);
  ASSERT_TRUE(need);
  EXPECT_EQ(*need, (co::DecisionGeometry{.rows = 6, .questions = 1, .options = 2, .tokens = 3}));
  auto in = co::MakeDecisionInputs(prompt, questions,
                                   {.rows = 8, .questions = 2, .options = 3, .tokens = 4});
  ASSERT_TRUE(in) << in.error();
  ASSERT_EQ(in->bytes.size(), static_cast<std::size_t>(sp::DecisionPort::kCount));
  const auto f32 = [&](sp::DecisionPort p) {
    const auto& b = in->bytes[static_cast<std::size_t>(p)];
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
  };
  const auto i32 = [&](sp::DecisionPort p) {
    const auto& b = in->bytes[static_cast<std::size_t>(p)];
    std::vector<std::int32_t> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
  };
  const auto pool = f32(sp::DecisionPort::kPool);  // [8, 2 + 3 + 1]
  ASSERT_EQ(pool.size(), 8U * 6U);
  EXPECT_EQ(pool[0], 0.5F);
  EXPECT_EQ(pool[1], 0.5F);
  EXPECT_EQ(pool[2 * 8 + 2], 1.0F);  // option 0's mean
  EXPECT_EQ(pool[3 * 8 + 3], 0.5F);  // option 1's
  EXPECT_EQ(pool[5 * 8 + 5], 1.0F);  // the last row
  EXPECT_EQ(i32(sp::DecisionPort::kLexicalIds), (std::vector<std::int32_t>{7, 8, 9, 0}));
  EXPECT_EQ(i32(sp::DecisionPort::kOptionField), (std::vector<std::int32_t>{0, 0, 0}));
  const auto rows = f32(sp::DecisionPort::kRowMask);
  EXPECT_EQ(rows[5], 0.0F);
  EXPECT_TRUE(std::isinf(rows[6]));
  const auto summary = f32(sp::DecisionPort::kSummaryMask);  // [3, 2]
  EXPECT_EQ(summary[0], 0.0F);
  EXPECT_EQ(summary[1], 0.0F);
  EXPECT_TRUE(std::isinf(summary[2]));
  EXPECT_EQ(summary[3], 0.0F);  // a padding field reads option 0
  EXPECT_FALSE(co::MakeDecisionInputs(prompt, questions,
                                      {.rows = 5, .questions = 1, .options = 2, .tokens = 3}));
  EXPECT_FALSE(co::DecisionNeeds(
      6, std::vector<co::DecisionQuestion>{{.span = {0, 7}, .options = {{1, 2}}}}));
  EXPECT_FALSE(co::DecisionNeeds(6, std::vector<co::DecisionQuestion>{{.span = {0, 2}}}));
}

TEST(DecisionHeadTest, TheMappingRefusesHeadsItCannotDescribe) {
  sp::mappings::ClefHeadFacts facts{.hidden = 64,
                                    .width = 32,
                                    .routing_layers = 2,
                                    .layers = 4,
                                    .heads = 5,
                                    .feedforward = 64,
                                    .lexical_tensor = "output.weight"};
  EXPECT_FALSE(sp::mappings::ClefHeadStage(facts, "head", "hidden"));  // heads do not divide
  facts.heads = 4;
  EXPECT_TRUE(sp::mappings::ClefHeadStage(facts, "head", "hidden"));
  facts.lexical_tensor.clear();
  EXPECT_FALSE(sp::mappings::ClefHeadStage(facts, "head", "hidden"));
  facts.lexical_tensor = "output.weight";
  facts.naming = sp::mappings::ClefHeadFacts::Naming::kGguf;
  EXPECT_TRUE(sp::mappings::ClefHeadStage(facts, "head", "hidden"));  // llama.cpp's names
}

TEST(DecisionHeadTest, Qwen3OmniMoeMappingAndClefOmniTemplateValidate) {
  const auto* mapping = sp::FindMapping("qwen3_omni_moe", "safetensors");
  ASSERT_NE(mapping, nullptr);
  EXPECT_EQ(mapping->architecture, "qwen3_omni_moe");
  auto resolved = sp::ResolveSourceMapping(*mapping, "qwen3_omni_moe", "safetensors");
  ASSERT_TRUE(resolved.has_value()) << resolved.error();
  EXPECT_EQ(resolved->mapping.tensor_prefix, "thinker.");
  EXPECT_EQ(resolved->mapping.source_key_prefix, "thinker_config.text_config.");

  const auto* omni_form = sp::DecisionTemplateOf(sp::mappings::kClefOmniDecisionArchitecture);
  ASSERT_NE(omni_form, nullptr);
  EXPECT_EQ(omni_form->max_length, 64000U);
  EXPECT_TRUE(omni_form->media_after_each);
  EXPECT_EQ(omni_form->media_begin, "<|vision_start|>");
  EXPECT_EQ(omni_form->media_end, "<|vision_end|>");
  EXPECT_EQ(omni_form->media_after, "\n");
  EXPECT_EQ(omni_form->audio_begin, "<|audio_start|>");
  EXPECT_EQ(omni_form->audio_end, "<|audio_end|>");
  EXPECT_EQ(omni_form->audio_after, "\n");

  const auto* audio_mapping = sp::FindMapping("qwen3_omni_audio");
  ASSERT_NE(audio_mapping, nullptr);
  EXPECT_EQ(audio_mapping->architecture, "qwen3_omni_audio");
  EXPECT_EQ(audio_mapping->stage, "audio");
}

TEST(DecisionHeadTest, RealClefOmniCheckpointNormalizesAndReadsDecisionHead) {
  const std::filesystem::path dir =
      "/mnt/llm/checkpoints/hf/Cloudflare/clef-omni@0db1cd2607d76a7bdb2a382f659e7b313079f84b";
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    GTEST_SKIP() << "archived clef-omni checkpoint not mounted at " << dir;
  }
  auto ckpt = llmp::import::ReadCheckpoint(dir);
  ASSERT_TRUE(ckpt.has_value()) << ckpt.error().ToString();
  EXPECT_EQ(ckpt->architecture, "qwen3_omni_moe");
  auto plan = llmp::import::Normalize(std::move(*ckpt),
                                      {.metadata_bytes = 4ULL << 30U, .work_units = 1ULL << 48U});
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  ASSERT_EQ(plan->spec().stages.size(), 1U);
  EXPECT_EQ(plan->spec().stages[0].layers.size(), 48U);
  EXPECT_EQ(plan->spec().stages[0].stream.width, 2048U);

  auto head = llmp::import::ReadDecisionHead(dir);
  ASSERT_TRUE(head.has_value()) << head.error().ToString();
  EXPECT_EQ(head->architecture, "clef_omni_joint_head");
  sp::mappings::ClefHeadFacts facts{.hidden = 2048,
                                    .width = 1024,
                                    .routing_layers = 2,
                                    .layers = 4,
                                    .heads = 16,
                                    .feedforward = 4096,
                                    .lexical_tensor = "output.weight"};
  auto spec = sp::mappings::ClefDecisionSpec(plan->spec().stages[0], facts);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  EXPECT_EQ(spec->pipeline, sp::PipelineKind::kDecision);
}

}  // namespace
