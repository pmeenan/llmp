// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// XLM-R sequence classification. Each owner supplies one unpadded pair.
#include "spec/mappings/xlm_roberta.h"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "spec/expr.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

using ex::B;
using ex::E;
using ex::I;
using ex::S;
using ex::U;
using K = ExprKind;
constexpr RecipeValue Key(std::string_view key) { return ex::V(key); }
constexpr RecipeParam P(std::string_view name, const RecipeValue& value) {
  return {.name = name, .value = value};
}
constexpr RecipeWeight W(std::string_view role, std::string_view tensor) {
  return {.role = role, .tensor = tensor};
}
constexpr RecipeRef Link(std::string_view name) {
  return {.kind = RecipeRefKind::kNamedValue, .name = name};
}
constexpr RecipeRef Input() { return {.kind = RecipeRefKind::kStageInput}; }
constexpr RecipeStep Node(const RecipeNode& node) {
  return {.kind = RecipeStep::Kind::kNode, .node = &node};
}

constexpr auto kOne = I(1);
constexpr auto kBlock = ex::Idx("block");
const std::array kChannelsP{P("axis", I(2))};
constexpr RecipeNode LayerNode(std::string_view name, std::string_view kind,
                               std::span<const RecipeParam> params,
                               std::span<const RecipeWeight> weights, RecipeRef input) {
  return {.name = name,
          .component_kind = kind,
          .params = params,
          .weights = weights,
          .input = input,
          .group = RecipeGroupKind::kLayer,
          .group_index = kBlock};
}
const RecipeNode kQk{.name = "qk.{block}",
                     .component_kind = "concat.spatial",
                     .params = kChannelsP,
                     .input = Link("q.{block}"),
                     .auxiliary = Link("k.{block}"),
                     .has_auxiliary = true};
const RecipeNode kQkv{.name = "qkv.{block}",
                      .component_kind = "concat.spatial",
                      .params = kChannelsP,
                      .input = Link("qk.{block}"),
                      .auxiliary = Link("v.{block}"),
                      .has_auxiliary = true};
const RecipeNode kRes1{.name = "res1.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("o.{block}"),
                       .auxiliary = Link("stream.{block}"),
                       .has_auxiliary = true};

constexpr auto kWidth = Key("hidden_size");
constexpr auto kHidden = Key("intermediate_size");
constexpr auto kHeads = Key("num_attention_heads");
constexpr auto kDepth = Key("num_hidden_layers");
constexpr auto kPositions = Key("max_position_embeddings");
constexpr auto kPadding = Key("pad_token_id");
constexpr auto kOffset = E(K::kAdd, kPadding, kOne);
constexpr auto kContext = E(K::kSubtract, kPositions, kOffset);
constexpr auto kVocab = Key("vocab_size");
constexpr auto kTypes = Key("type_vocab_size");
const std::array kLookupP{P("width", kWidth), P("rows", kVocab), P("planes", B(true))};
const std::array kLookupW{W("table", "roberta.embeddings.word_embeddings.weight")};
const RecipeNode kLookup{.name = "tokens",
                         .component_kind = "lookup.rows",
                         .params = kLookupP,
                         .weights = kLookupW,
                         .input = Input()};
const std::array kPosParams{P("channels", kWidth), P("positions", kPositions), P("slice", B(true)),
                            P("offset", kOffset)};
constexpr auto kNormEpsKey = Key("layer_norm_eps");
constexpr auto kNormEpsReal = kNormEpsKey;
constexpr auto kNormEps = U(K::kFloat32, kNormEpsReal);
const std::array kNormParams{P("width", kWidth), P("eps", kNormEps), P("planes", B(true))};
const std::array kLinearParams{P("in_channels", kWidth), P("out_channels", kWidth),
                               P("bias", B(true))};

const std::array kUpParams{P("in_channels", kWidth), P("out_channels", kHidden),
                           P("bias", B(true))};
const std::array kDownParams{P("in_channels", kHidden), P("out_channels", kWidth),
                             P("bias", B(true))};
const std::array kAttnParams{P("heads", kHeads)};
const std::array kPositionW{W("table", "roberta.embeddings.position_embeddings.weight")};
const RecipeNode kPosition{.name = "positioned",
                           .component_kind = "embedding.position",
                           .params = kPosParams,
                           .weights = kPositionW,
                           .input = Link("tokens")};
const std::array kLn1W{
    W("weight", "roberta.encoder.layer.{block}.attention.output.LayerNorm.weight"),
    W("bias", "roberta.encoder.layer.{block}.attention.output.LayerNorm.bias")};
const RecipeNode kLn1 =
    LayerNode("ln1.{block}", "norm.layer", kNormParams, kLn1W, Link("res1.{block}"));
const std::array kQW{W("weight", "roberta.encoder.layer.{block}.attention.self.query.weight"),
                     W("bias", "roberta.encoder.layer.{block}.attention.self.query.bias")};
const RecipeNode kQ =
    LayerNode("q.{block}", "projection.spatial", kLinearParams, kQW, Link("stream.{block}"));
const std::array kKW{W("weight", "roberta.encoder.layer.{block}.attention.self.key.weight"),
                     W("bias", "roberta.encoder.layer.{block}.attention.self.key.bias")};
const RecipeNode kK =
    LayerNode("k.{block}", "projection.spatial", kLinearParams, kKW, Link("stream.{block}"));
const std::array kVW{W("weight", "roberta.encoder.layer.{block}.attention.self.value.weight"),
                     W("bias", "roberta.encoder.layer.{block}.attention.self.value.bias")};
const RecipeNode kV =
    LayerNode("v.{block}", "projection.spatial", kLinearParams, kVW, Link("stream.{block}"));
const std::array kOW{W("weight", "roberta.encoder.layer.{block}.attention.output.dense.weight"),
                     W("bias", "roberta.encoder.layer.{block}.attention.output.dense.bias")};
const RecipeNode kO =
    LayerNode("o.{block}", "projection.spatial", kLinearParams, kOW, Link("attended.{block}"));
const std::array kLn2W{W("weight", "roberta.encoder.layer.{block}.output.LayerNorm.weight"),
                       W("bias", "roberta.encoder.layer.{block}.output.LayerNorm.bias")};
const RecipeNode kLn2 =
    LayerNode("next.{block}", "norm.layer", kNormParams, kLn2W, Link("res2.{block}"));
const std::array kUpW{W("weight", "roberta.encoder.layer.{block}.intermediate.dense.weight"),
                      W("bias", "roberta.encoder.layer.{block}.intermediate.dense.bias")};
const RecipeNode kUp =
    LayerNode("up.{block}", "projection.spatial", kUpParams, kUpW, Link("ln1.{block}"));
const std::array kDownW{W("weight", "roberta.encoder.layer.{block}.output.dense.weight"),
                        W("bias", "roberta.encoder.layer.{block}.output.dense.bias")};
const RecipeNode kDown =
    LayerNode("down.{block}", "projection.spatial", kDownParams, kDownW, Link("activated.{block}"));
const RecipeNode kAttend{.name = "attended.{block}",
                         .component_kind = "attention.spatial",
                         .params = kAttnParams,
                         .input = Link("qkv.{block}")};

const std::array kTypeP{P("channels", kWidth), P("positions", kTypes),
                        P("constant_first", B(true))};
const std::array kTypeW{W("table", "roberta.embeddings.token_type_embeddings.weight")};
const RecipeNode kType{.name = "typed",
                       .component_kind = "embedding.position",
                       .params = kTypeP,
                       .weights = kTypeW,
                       .input = Link("positioned")};
const std::array kEmbW{W("weight", "roberta.embeddings.LayerNorm.weight"),
                       W("bias", "roberta.embeddings.LayerNorm.bias")};
const RecipeNode kEmb{.name = "embedded",
                      .component_kind = "norm.layer",
                      .params = kNormParams,
                      .weights = kEmbW,
                      .input = Link("typed")};
const std::array kActP{P("activation", S("gelu_erf"))};
const RecipeNode kAct{.name = "activated.{block}",
                      .component_kind = "activation.elementwise",
                      .params = kActP,
                      .input = Link("up.{block}")};
const RecipeNode kResidual{.name = "res2.{block}",
                           .component_kind = "residual.spatial",
                           .input = Link("down.{block}"),
                           .auxiliary = Link("ln1.{block}"),
                           .has_auxiliary = true};
const std::array kBody{Node(kQ),      Node(kK),    Node(kV),        Node(kQk),  Node(kQkv),
                       Node(kAttend), Node(kO),    Node(kRes1),     Node(kLn1), Node(kUp),
                       Node(kAct),    Node(kDown), Node(kResidual), Node(kLn2)};
const RecipeRepeat kRepeat{.index = "block",
                           .count = kDepth,
                           .body = kBody,
                           .input = Link("embedded"),
                           .input_name = "stream.{block}",
                           .body_yield = "next.{block}",
                           .yield = "blocks"};
const std::array kFirst{P("start", I(0)), P("rows", kOne)};
const RecipeNode kCls{
    .name = "cls", .component_kind = "slice.spatial", .params = kFirst, .input = Link("blocks")};
const std::array kDenseW{W("weight", "classifier.dense.weight"),
                         W("bias", "classifier.dense.bias")};
const RecipeNode kDense{.name = "dense",
                        .component_kind = "projection.spatial",
                        .params = kLinearParams,
                        .weights = kDenseW,
                        .input = Link("cls")};
const std::array kTanhP{P("activation", S("tanh"))};
const RecipeNode kTanh{.name = "pooled",
                       .component_kind = "activation.elementwise",
                       .params = kTanhP,
                       .input = Link("dense")};
const std::array kHeadP{P("in_channels", kWidth), P("out_channels", kOne), P("bias", B(true))};
const std::array kHeadW{W("weight", "classifier.out_proj.weight"),
                        W("bias", "classifier.out_proj.bias")};
const RecipeNode kHead{.name = "logit",
                       .component_kind = "projection.spatial",
                       .params = kHeadP,
                       .weights = kHeadW,
                       .input = Link("pooled")};
const std::array kSigmoidP{P("activation", S("sigmoid"))};
const RecipeNode kScore{.name = "score",
                        .component_kind = "activation.elementwise",
                        .params = kSigmoidP,
                        .input = Link("logit")};
const std::array kSteps{Node(kLookup),
                        Node(kPosition),
                        Node(kType),
                        Node(kEmb),
                        RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kRepeat},
                        Node(kCls),
                        Node(kDense),
                        Node(kTanh),
                        Node(kHead),
                        Node(kScore)};
const std::array kOutputs{
    RecipeSpatialShape{.width = kOne, .height = kOne, .channels = kOne, .images = kOne}};
constexpr std::array kChecks{
    RecipeCheck{
        .key = "hidden_act", .kind = RecipeCheck::Kind::kString, .text = "gelu", .optional = false},
    RecipeCheck{
        .key = "position_embedding_type", .kind = RecipeCheck::Kind::kString, .text = "absolute"}};
const StageRecipe kRecipe{.name = "rerank",
                          .role = StageRole::kEncoder,
                          .stream_width = kOne,
                          .primary_input = {.shape = {.width = kOne,
                                                      .height = kContext,
                                                      .channels = kOne,
                                                      .images = kOne},
                                            .encoding = format::Encoding::kI32},
                          .steps = kSteps,
                          .expected_outputs = kOutputs,
                          .checks = kChecks};
constexpr std::array<std::string_view, 1> kSources{"xlm-roberta"};
constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
constexpr std::array kAuxiliary{AuxiliaryNamespace{"bos_token_id", "input framing"},
                                AuxiliaryNamespace{"eos_token_id", "input framing"},
                                AuxiliaryNamespace{"id2label.", "label names"},
                                AuxiliaryNamespace{"label2id.", "label names"},
                                AuxiliaryNamespace{"use_cache", "stateless encoder"},
                                AuxiliaryNamespace{"output_past", "stateless encoder"},
                                AuxiliaryNamespace{"classifier_dropout", "training only"},
                                AuxiliaryNamespace{"attention_probs_dropout_prob", "training only"},
                                AuxiliaryNamespace{"hidden_dropout_prob", "training only"},
                                AuxiliaryNamespace{"initializer_range", "training only"},
                                AuxiliaryNamespace{"position_embedding_type", "checked by recipe"},
                                AuxiliaryNamespace{"hidden_act", "checked by recipe"}};
const Mapping kMapping{.architecture = "xlm_roberta_classifier",
                       .source_architectures = kSources,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "rerank",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary};
}  // namespace
const Mapping& XlmRobertaClassifierMapping() { return kMapping; }
}  // namespace llmp::spec::mappings
