// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/ming_image.h"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

#include "spec/expr.h"
#include "spec/mappings/qwen_image_vae.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

constexpr std::string_view kConnector = "connector";
constexpr std::string_view kMllm = "mllm";
constexpr std::string_view kMlp = "mlp";
constexpr std::string_view kFlow = "transformer";
constexpr std::string_view kVae = "vae";
constexpr std::string_view kScheduler = "scheduler/scheduler_config.json";

constexpr std::array<std::string_view, 1> kConnectorKinds{kImageConnectorKind};
constexpr std::array<std::string_view, 1> kMllmKinds{kImageTextKind};
constexpr std::array<std::string_view, 1> kMlpKinds{kImageMlpKind};
constexpr std::array<std::string_view, 2> kFlowKinds{kImageFlowKind, kImageScheduleKind};
constexpr std::array<std::string_view, 1> kVaeKinds{kImageVaeKind};

constexpr std::array<std::string_view, 1> kConnectorArchitectures{"qwen2"};
constexpr std::array<std::string_view, 1> kMllmArchitectures{"bailingmm_moe_v2_lite"};
constexpr std::array<std::string_view, 1> kMlpArchitectures{"MingConditionMlp"};
constexpr std::array<std::string_view, 1> kFlowArchitectures{"DiffusionTransformer"};
constexpr std::array<std::string_view, 1> kVaeArchitectures{"AutoencoderKLQwenImage"};
constexpr std::array<std::string_view, 1> kSafetensorsContainer{"safetensors"};

using ex::B;
using ex::E;
using ex::I;
using ex::Idx;
using ex::R;
using ex::S;
using ex::U;
using ex::V;
using K = ExprKind;

constexpr RecipeParam P(std::string_view name, const RecipeValue& value,
                        std::string_view scalar = {}) {
  return {.name = name, .value = value, .request_scalar = scalar};
}
constexpr RecipeWeight W(std::string_view role, std::string_view tensor, bool experts = false) {
  return {.role = role, .tensor = tensor, .experts = experts};
}
constexpr RecipeRef Link(std::string_view name) {
  return {.kind = RecipeRefKind::kNamedValue, .name = name};
}
constexpr RecipeRef H(std::uint16_t port) {
  return {.kind = RecipeRefKind::kHostPort, .port = port};
}
constexpr RecipeRef StageInput() { return {.kind = RecipeRefKind::kStageInput}; }
constexpr RecipeStep Node(const RecipeNode& node) {
  return {.kind = RecipeStep::Kind::kNode, .node = &node};
}

constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kFour = I(4);
constexpr auto kEight = I(8);
constexpr auto kScaleOne = R(1.0);

// ------------------------------------------------------------------ connector
// Qwen2 1.5B (28 layers, non-causal bidirectional attention over 256 queries).
constexpr auto kConnLayers = V("num_hidden_layers");
constexpr auto kConnWidth = V("hidden_size");
constexpr auto kConnHeads = V("num_attention_heads");
constexpr auto kConnKvHeads = V("num_key_value_heads");
constexpr auto kConnHeadDim = E(K::kDivideFloor, kConnWidth, kConnHeads);
constexpr auto kConnFfn = V("intermediate_size");
constexpr auto kConnEps = V("rms_norm_eps");
constexpr auto kConnRopeTheta = V("rope_theta");
constexpr auto kConnHeadRoot = U(K::kSqrt, kConnHeadDim);
constexpr auto kConnAttnScale = E(K::kRealDivide, kScaleOne, kConnHeadRoot);
constexpr auto kConnQueryRows = I(256);

const std::array kConnNormP{P("channels", kConnWidth), P("eps", kConnEps),
                            P("norm_zero_centered", B(false))};
const std::array kConnAttnP{P("eps", kConnEps),
                            P("heads", kConnHeads),
                            P("key_dim", kConnHeadDim),
                            P("kv_heads", kConnKvHeads),
                            P("placement", S("bare")),
                            P("qk_norm", B(false)),
                            P("qkv_bias", B(true)),
                            P("rope_base", kConnRopeTheta),
                            P("rope_dims", kConnHeadDim),
                            P("rope_scale", R(1.0)),
                            P("rotation", S("neox")),
                            P("scale", kConnAttnScale),
                            P("scale_scores", B(true)),
                            P("softcap", I(0)),
                            P("stateless", B(true)),
                            P("value_dim", kConnHeadDim),
                            P("window", I(0))};
const std::array kConnGluP{P("activation", S("silu")), P("eps", kConnEps), P("hidden", kConnFfn),
                           P("norm_zero_centered", B(false)), P("placement", S("bare"))};

const std::array kConnInNormW{W("weight", "model.layers.{layer}.input_layernorm.weight")};
const std::array kConnAttnW{W("q", "model.layers.{layer}.self_attn.q_proj.weight"),
                            W("q_bias", "model.layers.{layer}.self_attn.q_proj.bias"),
                            W("k", "model.layers.{layer}.self_attn.k_proj.weight"),
                            W("k_bias", "model.layers.{layer}.self_attn.k_proj.bias"),
                            W("v", "model.layers.{layer}.self_attn.v_proj.weight"),
                            W("v_bias", "model.layers.{layer}.self_attn.v_proj.bias"),
                            W("output", "model.layers.{layer}.self_attn.o_proj.weight")};
const std::array kConnPostNormW{
    W("weight", "model.layers.{layer}.post_attention_layernorm.weight")};
const std::array kConnFfnW{W("gate", "model.layers.{layer}.mlp.gate_proj.weight"),
                           W("up", "model.layers.{layer}.mlp.up_proj.weight"),
                           W("down", "model.layers.{layer}.mlp.down_proj.weight")};
const std::array kConnFinalNormW{W("weight", "model.norm.weight")};

const RecipeNode kConnN0{.name = "conn.in_norm.{layer}",
                         .component_kind = "norm.rms",
                         .params = kConnNormP,
                         .weights = kConnInNormW,
                         .input = Link("conn.stream.{layer}"),
                         .group = RecipeGroupKind::kLayer,
                         .group_index = Idx("layer")};
const RecipeNode kConnN1{.name = "conn.attn.{layer}",
                         .component_kind = "attention.dense",
                         .params = kConnAttnP,
                         .weights = kConnAttnW,
                         .input = Link("conn.in_norm.{layer}"),
                         .auxiliary = H(0),
                         .carry = H(1),
                         .has_auxiliary = true,
                         .has_carry = true,
                         .group = RecipeGroupKind::kLayer,
                         .group_index = Idx("layer")};
const RecipeNode kConnN2{.name = "conn.attn_res.{layer}",
                         .component_kind = "residual.spatial",
                         .input = Link("conn.attn.{layer}"),
                         .auxiliary = Link("conn.stream.{layer}"),
                         .has_auxiliary = true};
const RecipeNode kConnN3{.name = "conn.post_norm.{layer}",
                         .component_kind = "norm.rms",
                         .params = kConnNormP,
                         .weights = kConnPostNormW,
                         .input = Link("conn.attn_res.{layer}"),
                         .group = RecipeGroupKind::kLayer,
                         .group_index = Idx("layer")};
const RecipeNode kConnN4{.name = "conn.ffn.{layer}",
                         .component_kind = "ffn.glu",
                         .params = kConnGluP,
                         .weights = kConnFfnW,
                         .input = Link("conn.post_norm.{layer}"),
                         .group = RecipeGroupKind::kLayer,
                         .group_index = Idx("layer")};
const RecipeNode kConnN5{.name = "conn.next.{layer}",
                         .component_kind = "residual.spatial",
                         .input = Link("conn.ffn.{layer}"),
                         .auxiliary = Link("conn.attn_res.{layer}"),
                         .has_auxiliary = true};
const std::array kConnLayerSteps{Node(kConnN0), Node(kConnN1), Node(kConnN2),
                                 Node(kConnN3), Node(kConnN4), Node(kConnN5)};
const RecipeRepeat kConnRepeat{.index = "layer",
                               .count = kConnLayers,
                               .body = kConnLayerSteps,
                               .input = StageInput(),
                               .input_name = "conn.stream.{layer}",
                               .body_yield = "conn.next.{layer}",
                               .yield = "conn.layers_out"};
const RecipeNode kConnFinalNorm{.name = "conn.out",
                                .component_kind = "norm.rms",
                                .params = kConnNormP,
                                .weights = kConnFinalNormW,
                                .input = Link("conn.layers_out")};
const std::array kConnSteps{RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kConnRepeat},
                            Node(kConnFinalNorm)};
const RecipeSpatialOperand kConnPrimary{
    .shape = {.width = kOne, .height = kConnQueryRows, .channels = kConnWidth, .images = kOne}};
const std::array kConnHostPorts{
    RecipeSpatialOperand{
        .shape = {.width = kConnQueryRows, .height = kOne, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32},
    RecipeSpatialOperand{
        .shape = {
            .width = kConnQueryRows, .height = kConnQueryRows, .channels = kOne, .images = kOne}}};
const std::array kConnOutputs{RecipeSpatialShape{
    .width = kOne, .height = kConnQueryRows, .channels = kConnWidth, .images = kOne}};
const std::array kConnExports{Link("conn.out")};
constexpr std::array<std::string_view, 1> kConnLayerPattern{"full_attention"};
constexpr std::array kConnChecks{
    RecipeCheck{.key = "use_sliding_window", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{.key = "layer_types",
                .kind = RecipeCheck::Kind::kRepeatingStrings,
                .strings = kConnLayerPattern},
};
const StageRecipe kConnectorRecipe{.name = "connector",
                                   .role = StageRole::kTextEncoder,
                                   .stream_width = kConnWidth,
                                   .primary_input = kConnPrimary,
                                   .host_ports = kConnHostPorts,
                                   .steps = kConnSteps,
                                   .exports = kConnExports,
                                   .expected_outputs = kConnOutputs,
                                   .checks = kConnChecks};

constexpr std::array<std::string_view, 1> kConnectorIgnored{"model.embed_tokens.weight"};
constexpr std::array<std::string_view, 2> kConnectorNullKeys{"rope_scaling", "sliding_window"};
constexpr std::array kConnectorAuxiliary{
    AuxiliaryNamespace{"attention_dropout", "training dropout, inactive in inference"},
    AuxiliaryNamespace{"bos_token_id", "tokenizer metadata, unused by connector"},
    AuxiliaryNamespace{"dtype", "checkpoint serialization dtype"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer metadata, unused by connector"},
    AuxiliaryNamespace{"hidden_act", "checked by requirement"},
    AuxiliaryNamespace{"initializer_range", "training initializer"},
    AuxiliaryNamespace{"layer_types", "all full_attention"},
    AuxiliaryNamespace{"max_position_embeddings", "context bound, connector runs 256 queries"},
    AuxiliaryNamespace{"max_window_layers", "sliding window disabled"},
    AuxiliaryNamespace{"tie_word_embeddings", "connector has no lm_head"},
    AuxiliaryNamespace{"use_cache", "stateless forward"},
    AuxiliaryNamespace{"use_sliding_window", "sliding window disabled"},
    AuxiliaryNamespace{"vocab_size", "connector takes projected embeddings, not tokens"},
};

// ----------------------------------------------------------------------- mllm
// BailingMM2 MoE MLLM: 20 layers (L0 dense 5120, L1..19 dual-router group-limited
// MoE 256x512 + 1 shared expert, fused QKV + QK-norm + partial video_rope [8,12,12]).
constexpr auto kMllmWidth = V("llm_config.hidden_size");
constexpr auto kMllmHeads = V("llm_config.num_attention_heads");
constexpr auto kMllmKvHeads = V("llm_config.num_key_value_heads");
constexpr auto kMllmHeadDim = V("llm_config.head_dim");
constexpr auto kMllmFfn = V("llm_config.intermediate_size");
constexpr auto kMllmMoeFfn = V("llm_config.moe_intermediate_size");
constexpr auto kMllmExperts = V("llm_config.num_experts");
constexpr auto kMllmTopK = V("llm_config.num_experts_per_tok");
constexpr auto kMllmNGroup = V("llm_config.n_group");
constexpr auto kMllmTopkGroup = V("llm_config.topk_group");
constexpr auto kMllmRouteScale = V("llm_config.routed_scaling_factor");
constexpr auto kMllmEps = V("llm_config.rms_norm_eps");
constexpr auto kMllmRopeTheta = V("llm_config.rope_theta");
constexpr auto kMllmRopeDims = I(64);
constexpr auto kMllmHeadRoot = U(K::kSqrt, kMllmHeadDim);
constexpr auto kMllmAttnScale = E(K::kRealDivide, kScaleOne, kMllmHeadRoot);
// Import check geometry: 14 text tokens + [img_start, 256 queries, img_end] = 272 rows.
constexpr auto kCheckMllmTextRows = I(14);
constexpr auto kCheckMllmPrefixRows = I(15);
constexpr auto kCheckMllmSuffixStart = I(271);
constexpr auto kCheckMllmTotalRows = I(272);
constexpr auto kMllmDirectVlmWidth = E(K::kMultiply, kThree, kMllmWidth);

const RecipeValue kMllmRopeSections{.kind = ExprKind::kLiteral,
                                    .literal = std::vector<std::int64_t>{8, 12, 12, 0}};
const std::array kMllmNormP{P("channels", kMllmWidth), P("eps", kMllmEps),
                            P("norm_zero_centered", B(false))};
const std::array kMllmAttnP{P("eps", kMllmEps),
                            P("heads", kMllmHeads),
                            P("key_dim", kMllmHeadDim),
                            P("kv_heads", kMllmKvHeads),
                            P("placement", S("bare")),
                            P("qk_norm", B(true)),
                            P("qkv_fused", B(true)),
                            P("rope_base", kMllmRopeTheta),
                            P("rope_dims", kMllmRopeDims),
                            P("rope_scale", R(1.0)),
                            P("rope_sections", kMllmRopeSections),
                            P("rotation", S("video_rope")),
                            P("scale", kMllmAttnScale),
                            P("scale_scores", B(true)),
                            P("softcap", I(0)),
                            P("stateless", B(true)),
                            P("value_dim", kMllmHeadDim),
                            P("window", I(0))};
const std::array kMllmDenseGluP{P("activation", S("silu")), P("eps", kMllmEps),
                                P("hidden", kMllmFfn), P("norm_zero_centered", B(false)),
                                P("placement", S("bare"))};
const std::array kMllmMoeP{
    P("activation", S("silu")),        P("dual_router", B(true)),       P("eps", kMllmEps),
    P("expert_hidden", kMllmMoeFfn),   P("experts", kMllmExperts),      P("hidden", kMllmMoeFfn),
    P("n_group", kMllmNGroup),         P("normalize", B(true)),         P("placement", S("none")),
    P("route_scale", kMllmRouteScale), P("router", S("sigmoid_topk")),  P("router_bias", B(true)),
    P("router_input", S("stream")),    P("topk_group", kMllmTopkGroup), P("used", kMllmTopK)};

const std::array kMllmEmbedW{W("table", "model.model.word_embeddings.weight")};
const std::array kMllmL0InNormW{W("weight", "model.model.layers.0.input_layernorm.weight")};
const std::array kMllmL0AttnW{W("qkv", "model.model.layers.0.attention.query_key_value.weight"),
                              W("q_norm", "model.model.layers.0.attention.q_norm.weight"),
                              W("k_norm", "model.model.layers.0.attention.k_norm.weight"),
                              W("output", "model.model.layers.0.attention.dense.weight")};
const std::array kMllmL0PostNormW{
    W("weight", "model.model.layers.0.post_attention_layernorm.weight")};
const std::array kMllmL0FfnW{W("gate", "model.model.layers.0.mlp.gate_proj.weight"),
                             W("up", "model.model.layers.0.mlp.up_proj.weight"),
                             W("down", "model.model.layers.0.mlp.down_proj.weight")};

const std::array kMllmInNormW{W("weight", "model.model.layers.{layer}.input_layernorm.weight")};
const std::array kMllmAttnW{W("qkv", "model.model.layers.{layer}.attention.query_key_value.weight"),
                            W("q_norm", "model.model.layers.{layer}.attention.q_norm.weight"),
                            W("k_norm", "model.model.layers.{layer}.attention.k_norm.weight"),
                            W("output", "model.model.layers.{layer}.attention.dense.weight")};
const std::array kMllmPostNormW{
    W("weight", "model.model.layers.{layer}.post_attention_layernorm.weight")};
const std::array kMllmMoeW{
    W("router", "model.model.layers.{layer}.mlp.gate.weight"),
    W("router_bias", "model.model.layers.{layer}.mlp.gate.expert_bias"),
    W("image_router", "model.model.layers.{layer}.mlp.image_gate.weight"),
    W("image_router_bias", "model.model.layers.{layer}.mlp.image_gate.expert_bias"),
    W("gate_experts", "model.model.layers.{layer}.mlp.experts.gate_proj.weight", true),
    W("up_experts", "model.model.layers.{layer}.mlp.experts.up_proj.weight", true),
    W("down_experts", "model.model.layers.{layer}.mlp.experts.down_proj.weight", true),
    W("gate", "model.model.layers.{layer}.mlp.shared_experts.gate_proj.weight"),
    W("up", "model.model.layers.{layer}.mlp.shared_experts.up_proj.weight"),
    W("down", "model.model.layers.{layer}.mlp.shared_experts.down_proj.weight")};
const std::array kMllmFinalNormW{W("weight", "model.model.norm.weight")};

const RecipeNode kMllmEmbed{.name = "mllm.tok_emb",
                            .component_kind = "embedding.token",
                            .weights = kMllmEmbedW,
                            .input = StageInput(),
                            .group = RecipeGroupKind::kTable};
const std::array kMllmPrefixSliceP{P("start", I(0)),
                                   P("rows", kCheckMllmPrefixRows, "mllm_prefix_rows"),
                                   P("input_rows", kCheckMllmTotalRows, "mllm_total_rows")};
const RecipeNode kMllmPrefixSlice{.name = "mllm.emb_prefix",
                                  .component_kind = "slice.spatial",
                                  .params = kMllmPrefixSliceP,
                                  .input = Link("mllm.tok_emb")};
const std::array kMllmSuffixSliceP{P("start", kCheckMllmSuffixStart, "mllm_suffix_start"),
                                   P("rows", I(1)),
                                   P("input_rows", kCheckMllmTotalRows, "mllm_total_rows")};
const RecipeNode kMllmSuffixSlice{.name = "mllm.emb_suffix",
                                  .component_kind = "slice.spatial",
                                  .params = kMllmSuffixSliceP,
                                  .input = Link("mllm.tok_emb")};
const std::array kConcatRowP{P("axis", I(1))};
const std::array kConcatChP{P("axis", I(2))};
const RecipeNode kMllmSplice0{.name = "mllm.emb_01",
                              .component_kind = "concat.spatial",
                              .params = kConcatRowP,
                              .input = Link("mllm.emb_prefix"),
                              .auxiliary = H(0),
                              .has_auxiliary = true};
const RecipeNode kMllmSplice1{.name = "mllm.stream0",
                              .component_kind = "concat.spatial",
                              .params = kConcatRowP,
                              .input = Link("mllm.emb_01"),
                              .auxiliary = Link("mllm.emb_suffix"),
                              .has_auxiliary = true};

// Layer 0 (dense SwiGLU).
const RecipeNode kMllmL0N0{.name = "mllm.l0.in_norm",
                           .component_kind = "norm.rms",
                           .params = kMllmNormP,
                           .weights = kMllmL0InNormW,
                           .input = Link("mllm.stream0"),
                           .group = RecipeGroupKind::kLayer,
                           .group_index = I(0)};
const RecipeNode kMllmL0N1{.name = "mllm.l0.attn",
                           .component_kind = "attention.dense",
                           .params = kMllmAttnP,
                           .weights = kMllmL0AttnW,
                           .input = Link("mllm.l0.in_norm"),
                           .auxiliary = H(1),
                           .carry = H(2),
                           .has_auxiliary = true,
                           .has_carry = true,
                           .group = RecipeGroupKind::kLayer,
                           .group_index = I(0)};
const RecipeNode kMllmL0N2{.name = "mllm.l0.attn_res",
                           .component_kind = "residual.spatial",
                           .input = Link("mllm.l0.attn"),
                           .auxiliary = Link("mllm.stream0"),
                           .has_auxiliary = true};
const RecipeNode kMllmL0N3{.name = "mllm.l0.post_norm",
                           .component_kind = "norm.rms",
                           .params = kMllmNormP,
                           .weights = kMllmL0PostNormW,
                           .input = Link("mllm.l0.attn_res"),
                           .group = RecipeGroupKind::kLayer,
                           .group_index = I(0)};
const RecipeNode kMllmL0N4{.name = "mllm.l0.ffn",
                           .component_kind = "ffn.glu",
                           .params = kMllmDenseGluP,
                           .weights = kMllmL0FfnW,
                           .input = Link("mllm.l0.post_norm"),
                           .group = RecipeGroupKind::kLayer,
                           .group_index = I(0)};
const RecipeNode kMllmL0N5{.name = "mllm.stream1",
                           .component_kind = "residual.spatial",
                           .input = Link("mllm.l0.ffn"),
                           .auxiliary = Link("mllm.l0.attn_res"),
                           .has_auxiliary = true};

// MoE layers 1..19 (split into 1..4 -> hs5, 5..11 -> hs12, 12..19 -> stream20).
const RecipeNode kMllmMoeN0{.name = "mllm.in_norm.{layer}",
                            .component_kind = "norm.rms",
                            .params = kMllmNormP,
                            .weights = kMllmInNormW,
                            .input = Link("mllm.stream.{layer}"),
                            .group = RecipeGroupKind::kLayer,
                            .group_index = Idx("layer")};
const RecipeNode kMllmMoeN1{.name = "mllm.attn.{layer}",
                            .component_kind = "attention.dense",
                            .params = kMllmAttnP,
                            .weights = kMllmAttnW,
                            .input = Link("mllm.in_norm.{layer}"),
                            .auxiliary = H(1),
                            .carry = H(2),
                            .has_auxiliary = true,
                            .has_carry = true,
                            .group = RecipeGroupKind::kLayer,
                            .group_index = Idx("layer")};
const RecipeNode kMllmMoeN2{.name = "mllm.attn_res.{layer}",
                            .component_kind = "residual.spatial",
                            .input = Link("mllm.attn.{layer}"),
                            .auxiliary = Link("mllm.stream.{layer}"),
                            .has_auxiliary = true};
const RecipeNode kMllmMoeN3{.name = "mllm.post_norm.{layer}",
                            .component_kind = "norm.rms",
                            .params = kMllmNormP,
                            .weights = kMllmPostNormW,
                            .input = Link("mllm.attn_res.{layer}"),
                            .group = RecipeGroupKind::kLayer,
                            .group_index = Idx("layer")};
const RecipeNode kMllmMoeN4{.name = "mllm.moe.{layer}",
                            .component_kind = "ffn.moe",
                            .params = kMllmMoeP,
                            .weights = kMllmMoeW,
                            .input = Link("mllm.post_norm.{layer}"),
                            .carry = H(3),
                            .has_carry = true,
                            .group = RecipeGroupKind::kLayer,
                            .group_index = Idx("layer")};
const RecipeNode kMllmMoeN5{.name = "mllm.next.{layer}",
                            .component_kind = "residual.spatial",
                            .input = Link("mllm.moe.{layer}"),
                            .auxiliary = Link("mllm.attn_res.{layer}"),
                            .has_auxiliary = true};
const std::array kMllmMoeSteps{Node(kMllmMoeN0), Node(kMllmMoeN1), Node(kMllmMoeN2),
                               Node(kMllmMoeN3), Node(kMllmMoeN4), Node(kMllmMoeN5)};

const RecipeRepeat kMllmSeg1{.index = "layer",
                             .count = I(4),
                             .start = I(1),
                             .body = kMllmMoeSteps,
                             .input = Link("mllm.stream1"),
                             .input_name = "mllm.stream.{layer}",
                             .body_yield = "mllm.next.{layer}",
                             .yield = "mllm.hs5"};
const RecipeRepeat kMllmSeg2{.index = "layer",
                             .count = I(7),
                             .start = I(5),
                             .body = kMllmMoeSteps,
                             .input = Link("mllm.hs5"),
                             .input_name = "mllm.stream.{layer}",
                             .body_yield = "mllm.next.{layer}",
                             .yield = "mllm.hs12"};
const RecipeRepeat kMllmSeg3{.index = "layer",
                             .count = I(8),
                             .start = I(12),
                             .body = kMllmMoeSteps,
                             .input = Link("mllm.hs12"),
                             .input_name = "mllm.stream.{layer}",
                             .body_yield = "mllm.next.{layer}",
                             .yield = "mllm.stream20"};
const RecipeNode kMllmFinalNorm{.name = "mllm.hs20",
                                .component_kind = "norm.rms",
                                .params = kMllmNormP,
                                .weights = kMllmFinalNormW,
                                .input = Link("mllm.stream20")};

const std::array kMllmTextSliceP{P("start", I(0)), P("rows", kCheckMllmTextRows, "mllm_text_rows"),
                                 P("input_rows", kCheckMllmTotalRows, "mllm_total_rows")};
const std::array kMllmQuerySliceP{P("start", kCheckMllmPrefixRows, "mllm_prefix_rows"),
                                  P("rows", I(256)),
                                  P("input_rows", kCheckMllmTotalRows, "mllm_total_rows")};
const RecipeNode kMllmHs5Text{.name = "mllm.hs5_text",
                              .component_kind = "slice.spatial",
                              .params = kMllmTextSliceP,
                              .input = Link("mllm.hs5")};
const RecipeNode kMllmHs12Text{.name = "mllm.hs12_text",
                               .component_kind = "slice.spatial",
                               .params = kMllmTextSliceP,
                               .input = Link("mllm.hs12")};
const RecipeNode kMllmHs20Text{.name = "mllm.hs20_text",
                               .component_kind = "slice.spatial",
                               .params = kMllmTextSliceP,
                               .input = Link("mllm.hs20")};
const RecipeNode kMllmHs20Query{.name = "mllm.hs20_query",
                                .component_kind = "slice.spatial",
                                .params = kMllmQuerySliceP,
                                .input = Link("mllm.hs20")};
const RecipeNode kMllmCat01{.name = "mllm.hs5_12",
                            .component_kind = "concat.spatial",
                            .params = kConcatChP,
                            .input = Link("mllm.hs5_text"),
                            .auxiliary = Link("mllm.hs12_text"),
                            .has_auxiliary = true};
const RecipeNode kMllmCatAll{.name = "mllm.directvlm_in",
                             .component_kind = "concat.spatial",
                             .params = kConcatChP,
                             .input = Link("mllm.hs5_12"),
                             .auxiliary = Link("mllm.hs20_text"),
                             .has_auxiliary = true};

const std::array kMllmSteps{Node(kMllmEmbed),
                            Node(kMllmPrefixSlice),
                            Node(kMllmSuffixSlice),
                            Node(kMllmSplice0),
                            Node(kMllmSplice1),
                            Node(kMllmL0N0),
                            Node(kMllmL0N1),
                            Node(kMllmL0N2),
                            Node(kMllmL0N3),
                            Node(kMllmL0N4),
                            Node(kMllmL0N5),
                            RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kMllmSeg1},
                            RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kMllmSeg2},
                            RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kMllmSeg3},
                            Node(kMllmFinalNorm),
                            Node(kMllmHs5Text),
                            Node(kMllmHs12Text),
                            Node(kMllmHs20Text),
                            Node(kMllmHs20Query),
                            Node(kMllmCat01),
                            Node(kMllmCatAll)};
const RecipeSpatialOperand kMllmPrimary{
    .shape = {.width = kOne, .height = kCheckMllmTotalRows, .channels = kOne, .images = kOne},
    .encoding = format::Encoding::kI32};
const std::array kMllmHostPorts{
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kConnQueryRows, .channels = kMllmWidth, .images = kOne}},
    RecipeSpatialOperand{
        .shape = {.width = kCheckMllmTotalRows, .height = kFour, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32},
    RecipeSpatialOperand{.shape = {.width = kCheckMllmTotalRows,
                                   .height = kCheckMllmTotalRows,
                                   .channels = kOne,
                                   .images = kOne}},
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kCheckMllmTotalRows, .channels = kOne, .images = kOne}}};
const std::array kMllmExports{Link("mllm.directvlm_in"), Link("mllm.hs20_query")};
const std::array kMllmOutputs{
    RecipeSpatialShape{.width = kOne,
                       .height = kCheckMllmTextRows,
                       .channels = kMllmDirectVlmWidth,
                       .images = kOne},
    RecipeSpatialShape{
        .width = kOne, .height = kConnQueryRows, .channels = kMllmWidth, .images = kOne}};
constexpr std::array kMllmChecks{
    RecipeCheck{
        .key = "llm_config.num_shared_experts", .kind = RecipeCheck::Kind::kInt, .integer = 1},
    RecipeCheck{
        .key = "llm_config.score_function", .kind = RecipeCheck::Kind::kString, .text = "sigmoid"},
};
const StageRecipe kMllmRecipe{.name = "mllm",
                              .role = StageRole::kTextEncoder,
                              .stream_width = kMllmWidth,
                              .primary_input = kMllmPrimary,
                              .host_ports = kMllmHostPorts,
                              .steps = kMllmSteps,
                              .exports = kMllmExports,
                              .expected_outputs = kMllmOutputs,
                              .checks = kMllmChecks};

constexpr std::array<std::string_view, 3> kMllmIgnored{
    "model.lm_head.weight", "model.model.layers.{layer}.mlp.audio_gate.weight",
    "model.model.layers.{layer}.mlp.audio_gate.expert_bias"};
constexpr std::array<std::string_view, 2> kMllmIgnoredPrefixes{"vision.", "linear_proj."};
constexpr std::array<std::string_view, 1> kMllmNullKeys{"audio_config"};
constexpr std::array kMllmAuxiliary{
    AuxiliaryNamespace{"vision_config.", "vision tower unused in text-to-image"},
    AuxiliaryNamespace{"mlp_depth", "vision projector depth, unused in text-to-image"},
    AuxiliaryNamespace{"llm_config.", "generation and tokenizer metadata in BailingMM2 llm_config"},
};

// ------------------------------------------------------------------------ mlp
// Conditioning MLP: query_tokens_dict.16x16, proj_directvlm, proj_in, proj_out.
constexpr auto kMlpMllmWidth = V("image.text_transformer.width");
constexpr auto kMlpConnWidth = V("image.connector.width");
constexpr auto kMlpDirectVlmIn = E(K::kMultiply, kThree, kMlpMllmWidth);
constexpr auto kMlpCapInDim = V("diffusion_c_input_dim");
constexpr auto kMlpInnerDim = V("diffusion_inner_dim");

const std::array kMlpQueryW{W("table", "query_tokens_dict.16x16")};
const std::array kMlpDvlmNormP{P("channels", kMlpDirectVlmIn), P("eps", R(1.0e-5)),
                               P("norm_zero_centered", B(false))};
const std::array kMlpDvlmNormW{W("weight", "proj_directvlm.0.weight")};
const std::array kMlpDvlmProjP{P("in_channels", kMlpDirectVlmIn), P("out_channels", kMlpInnerDim),
                               P("bias", B(true)), P("silu", B(false)), P("gelu", B(false))};
const std::array kMlpDvlmProjW{W("weight", "proj_directvlm.1.weight"),
                               W("bias", "proj_directvlm.1.bias")};
const std::array kMlpInProjP{P("in_channels", kMlpMllmWidth), P("out_channels", kMlpConnWidth),
                             P("bias", B(true)), P("silu", B(false)), P("gelu", B(false))};
const std::array kMlpInProjW{W("weight", "proj_in.weight"), W("bias", "proj_in.bias")};
const std::array kMlpOutProjP{P("in_channels", kMlpConnWidth), P("out_channels", kMlpCapInDim),
                              P("bias", B(true)), P("silu", B(false)), P("gelu", B(false))};
const std::array kMlpOutProjW{W("weight", "proj_out.weight"), W("bias", "proj_out.bias")};

const RecipeNode kMlpQueryNode{.name = "mlp.query_tokens",
                               .component_kind = "embedding.token",
                               .weights = kMlpQueryW,
                               .input = H(2)};
const RecipeNode kMlpDvlmNorm{.name = "mlp.dvlm_norm",
                              .component_kind = "norm.rms",
                              .params = kMlpDvlmNormP,
                              .weights = kMlpDvlmNormW,
                              .input = StageInput()};
const RecipeNode kMlpDvlmProj{.name = "mlp.cap_feats_2",
                              .component_kind = "projection.spatial",
                              .params = kMlpDvlmProjP,
                              .weights = kMlpDvlmProjW,
                              .input = Link("mlp.dvlm_norm")};
const RecipeNode kMlpInProj{.name = "mlp.conn_in",
                            .component_kind = "projection.spatial",
                            .params = kMlpInProjP,
                            .weights = kMlpInProjW,
                            .input = H(0)};
const RecipeNode kMlpOutProj{.name = "mlp.cap_feats",
                             .component_kind = "projection.spatial",
                             .params = kMlpOutProjP,
                             .weights = kMlpOutProjW,
                             .input = H(1)};
const std::array kMlpSteps{Node(kMlpQueryNode), Node(kMlpDvlmNorm), Node(kMlpDvlmProj),
                           Node(kMlpInProj), Node(kMlpOutProj)};
const RecipeSpatialOperand kMlpPrimary{
    .shape = {
        .width = kOne, .height = kCheckMllmTextRows, .channels = kMlpDirectVlmIn, .images = kOne}};
const std::array kMlpHostPorts{
    RecipeSpatialOperand{.shape = {.width = kOne,
                                   .height = kConnQueryRows,
                                   .channels = kMlpMllmWidth,
                                   .images = kOne}},
    RecipeSpatialOperand{.shape = {.width = kOne,
                                   .height = kConnQueryRows,
                                   .channels = kMlpConnWidth,
                                   .images = kOne}},
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kConnQueryRows, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32}};
const std::array kMlpExports{Link("mlp.query_tokens"), Link("mlp.cap_feats_2"), Link("mlp.conn_in"),
                             Link("mlp.cap_feats")};
const std::array kMlpOutputs{
    RecipeSpatialShape{
        .width = kOne, .height = kConnQueryRows, .channels = kMlpMllmWidth, .images = kOne},
    RecipeSpatialShape{
        .width = kOne, .height = kCheckMllmTextRows, .channels = kMlpInnerDim, .images = kOne},
    RecipeSpatialShape{
        .width = kOne, .height = kConnQueryRows, .channels = kMlpConnWidth, .images = kOne},
    RecipeSpatialShape{
        .width = kOne, .height = kConnQueryRows, .channels = kMlpCapInDim, .images = kOne}};
constexpr std::array<std::int64_t, 3> kMlpTapLayers{5, 12, 20};
constexpr std::array kMlpChecks{
    RecipeCheck{.key = "selected_hidden_states_layers",
                .kind = RecipeCheck::Kind::kInts,
                .ints = kMlpTapLayers},
};
const StageRecipe kMlpRecipe{.name = "mlp",
                             .role = StageRole::kTextEncoder,
                             .stream_width = kMlpMllmWidth,
                             .primary_input = kMlpPrimary,
                             .host_ports = kMlpHostPorts,
                             .steps = kMlpSteps,
                             .exports = kMlpExports,
                             .expected_outputs = kMlpOutputs,
                             .checks = kMlpChecks};

constexpr std::array kMlpAuxiliary{
    AuxiliaryNamespace{"img_gen_scales", "16x16 query scale (256 queries), read via family"},
    AuxiliaryNamespace{"selected_hidden_states_layers", "layers [5, 12, 20] tapped by mllm recipe"},
};

// ---------------------------------------------------------------- transformer
// DiffusionTransformer (Lumina-2 6B DiT) with dual-conditioning concat after
// cap_embedder and fused Euler update.
constexpr auto kDim = V("dim");
constexpr auto kHeads = V("n_heads");
constexpr auto kHeadDim = E(K::kDivideFloor, kDim, kHeads);
constexpr auto kMlpNumerator = E(K::kMultiply, kDim, kEight);
constexpr auto kMlpHidden = E(K::kDivideFloor, kMlpNumerator, kThree);
constexpr auto kCaptionDim = V("cap_feat_dim");
constexpr auto kLatentChannels = V("in_channels");
constexpr auto kPatchSizes = V("all_patch_size");
constexpr auto kFramePatchSizes = V("all_f_patch_size");
constexpr auto kPatchSize = ex::At(kPatchSizes, 0);
constexpr auto kPatchFrames = ex::At(kFramePatchSizes, 0);
constexpr auto kPatchPixels = E(K::kMultiply, kPatchSize, kPatchSize);
constexpr auto kPatchVolume = E(K::kMultiply, kPatchPixels, kPatchFrames);
constexpr auto kPatchFeatures = E(K::kMultiply, kPatchVolume, kLatentChannels);
constexpr auto kRefinerCount = V("n_refiner_layers");
constexpr auto kLayerCount = V("n_layers");
constexpr auto kNormEps = V("norm_eps");
constexpr auto kQkNorm = V("qk_norm");
constexpr auto kRopeTheta = V("rope_theta");
constexpr auto kAxes = V("axes_dims");
constexpr auto kAxis0 = ex::At(kAxes, 0);
constexpr auto kAxis1 = ex::At(kAxes, 1);
constexpr auto kAxis2 = ex::At(kAxes, 2);
constexpr auto kHeadRoot = U(K::kSqrt, kHeadDim);
constexpr auto kAttentionScale = E(K::kRealDivide, kScaleOne, kHeadRoot);
constexpr auto kFourDim = E(K::kMultiply, kFour, kDim);
constexpr auto kTwoRefiners = E(K::kMultiply, kTwo, kRefinerCount);
constexpr auto kBlockIndex = Idx("block");
constexpr auto kContextGroup = E(K::kAdd, kBlockIndex, kRefinerCount);
constexpr auto kJointGroup = E(K::kAdd, kBlockIndex, kTwoRefiners);
constexpr auto kTimeFrequencies = ex::TensorDim("t_embedder.mlp.0.weight", 1);
constexpr auto kTimeHidden = ex::TensorDim("t_embedder.mlp.0.weight", 0);
constexpr auto kTimeWidth = ex::TensorDim("t_embedder.mlp.2.weight", 0);
constexpr auto kCheckCap1Rows = I(256);
constexpr auto kCheckCap2Rows = I(32);
constexpr auto kCheckCapTotal = E(K::kAdd, kCheckCap1Rows, kCheckCap2Rows);
constexpr auto kCheckImgRows = I(32);
constexpr auto kCheckJointRows = E(K::kAdd, kCheckImgRows, kCheckCapTotal);

using WeightSpans = std::array<std::span<const RecipeWeight>, 15>;
const std::array kProjectionModParams{P("in_channels", kTimeWidth), P("out_channels", kFourDim),
                                      P("bias", B(true)), P("silu", B(false)), P("gelu", B(false))};
const std::array kCondition0Params{P("quarter", I(0)), P("quarters", kFour),
                                   P("prefix_rows", I(0))};
const std::array kCondition1Params{P("quarter", I(1)), P("quarters", kFour),
                                   P("prefix_rows", I(0))};
const std::array kCondition2Params{P("quarter", I(2)), P("quarters", kFour),
                                   P("prefix_rows", I(0))};
const std::array kCondition3Params{P("quarter", I(3)), P("quarters", kFour),
                                   P("prefix_rows", I(0))};
const std::array kRmsParams{P("channels", kDim), P("eps", kNormEps),
                            P("norm_zero_centered", B(false))};
const std::array kScaleParams{P("side", S("scale"))};
const std::array kGateParams{P("side", S("gate"))};
const std::array kFlowAttnParams{
    P("eps", R(1.0e-5)),        P("heads", kHeads),          P("key_dim", kHeadDim),
    P("kv_heads", kHeads),      P("placement", S("bare")),   P("qk_norm", kQkNorm),
    P("rope_axis0", kAxis0),    P("rope_axis1", kAxis1),     P("rope_axis2", kAxis2),
    P("rope_base", kRopeTheta), P("rope_dims", kHeadDim),    P("rope_scale", R(1.0)),
    P("rotation", S("normal")), P("scale", kAttentionScale), P("scale_scores", B(true)),
    P("softcap", I(0)),         P("stateless", B(true)),     P("value_dim", kHeadDim),
    P("window", I(0))};
const std::array kFlowGluParams{P("activation", S("silu")), P("eps", kNormEps),
                                P("hidden", kMlpHidden), P("norm_zero_centered", B(false)),
                                P("placement", S("bare"))};

const std::array kNoiseModW{W("weight", "noise_refiner.{block}.adaLN_modulation.0.weight"),
                            W("bias", "noise_refiner.{block}.adaLN_modulation.0.bias")};
const std::array kNoiseAttnNormW{W("weight", "noise_refiner.{block}.attention_norm1.weight")};
const std::array kNoiseAttnW{W("k", "noise_refiner.{block}.attention.to_k.weight"),
                             W("k_norm", "noise_refiner.{block}.attention.norm_k.weight"),
                             W("output", "noise_refiner.{block}.attention.to_out.0.weight"),
                             W("q", "noise_refiner.{block}.attention.to_q.weight"),
                             W("q_norm", "noise_refiner.{block}.attention.norm_q.weight"),
                             W("v", "noise_refiner.{block}.attention.to_v.weight")};
const std::array kNoiseAttnPostNormW{W("weight", "noise_refiner.{block}.attention_norm2.weight")};
const std::array kNoiseFfnNormW{W("weight", "noise_refiner.{block}.ffn_norm1.weight")};
const std::array kNoiseFfnW{W("gate", "noise_refiner.{block}.feed_forward.w1.weight"),
                            W("up", "noise_refiner.{block}.feed_forward.w3.weight"),
                            W("down", "noise_refiner.{block}.feed_forward.w2.weight")};
const std::array kNoiseFfnPostNormW{W("weight", "noise_refiner.{block}.ffn_norm2.weight")};
const WeightSpans kNoiseModWeights{std::span<const RecipeWeight>{kNoiseModW},
                                   {},
                                   {},
                                   {},
                                   {},
                                   std::span<const RecipeWeight>{kNoiseAttnNormW},
                                   {},
                                   std::span<const RecipeWeight>{kNoiseAttnW},
                                   std::span<const RecipeWeight>{kNoiseAttnPostNormW},
                                   {},
                                   std::span<const RecipeWeight>{kNoiseFfnNormW},
                                   {},
                                   std::span<const RecipeWeight>{kNoiseFfnW},
                                   std::span<const RecipeWeight>{kNoiseFfnPostNormW},
                                   {}};

const std::array kJointModW{W("weight", "layers.{block}.adaLN_modulation.0.weight"),
                            W("bias", "layers.{block}.adaLN_modulation.0.bias")};
const std::array kJointAttnNormW{W("weight", "layers.{block}.attention_norm1.weight")};
const std::array kJointAttnW{W("k", "layers.{block}.attention.to_k.weight"),
                             W("k_norm", "layers.{block}.attention.norm_k.weight"),
                             W("output", "layers.{block}.attention.to_out.0.weight"),
                             W("q", "layers.{block}.attention.to_q.weight"),
                             W("q_norm", "layers.{block}.attention.norm_q.weight"),
                             W("v", "layers.{block}.attention.to_v.weight")};
const std::array kJointAttnPostNormW{W("weight", "layers.{block}.attention_norm2.weight")};
const std::array kJointFfnNormW{W("weight", "layers.{block}.ffn_norm1.weight")};
const std::array kJointFfnW{W("gate", "layers.{block}.feed_forward.w1.weight"),
                            W("up", "layers.{block}.feed_forward.w3.weight"),
                            W("down", "layers.{block}.feed_forward.w2.weight")};
const std::array kJointFfnPostNormW{W("weight", "layers.{block}.ffn_norm2.weight")};
const WeightSpans kJointModWeights{std::span<const RecipeWeight>{kJointModW},
                                   {},
                                   {},
                                   {},
                                   {},
                                   std::span<const RecipeWeight>{kJointAttnNormW},
                                   {},
                                   std::span<const RecipeWeight>{kJointAttnW},
                                   std::span<const RecipeWeight>{kJointAttnPostNormW},
                                   {},
                                   std::span<const RecipeWeight>{kJointFfnNormW},
                                   {},
                                   std::span<const RecipeWeight>{kJointFfnW},
                                   std::span<const RecipeWeight>{kJointFfnPostNormW},
                                   {}};

const std::array kContextAttnNormW{W("weight", "context_refiner.{block}.attention_norm1.weight")};
const std::array kContextAttnW{W("k", "context_refiner.{block}.attention.to_k.weight"),
                               W("k_norm", "context_refiner.{block}.attention.norm_k.weight"),
                               W("output", "context_refiner.{block}.attention.to_out.0.weight"),
                               W("q", "context_refiner.{block}.attention.to_q.weight"),
                               W("q_norm", "context_refiner.{block}.attention.norm_q.weight"),
                               W("v", "context_refiner.{block}.attention.to_v.weight")};
const std::array kContextAttnPostNormW{
    W("weight", "context_refiner.{block}.attention_norm2.weight")};
const std::array kContextFfnNormW{W("weight", "context_refiner.{block}.ffn_norm1.weight")};
const std::array kContextFfnW{W("gate", "context_refiner.{block}.feed_forward.w1.weight"),
                              W("up", "context_refiner.{block}.feed_forward.w3.weight"),
                              W("down", "context_refiner.{block}.feed_forward.w2.weight")};
const std::array kContextFfnPostNormW{W("weight", "context_refiner.{block}.ffn_norm2.weight")};

const std::array<std::string_view, 15> kModKinds{
    "projection.spatial", "condition.rows", "condition.rows",  "condition.rows", "condition.rows",
    "norm.rms",           "modulate.scale", "attention.dense", "norm.rms",       "residual.gated",
    "norm.rms",           "modulate.scale", "ffn.glu",         "norm.rms",       "residual.gated"};
const std::array<std::span<const RecipeParam>, 15> kModParams{
    kProjectionModParams, kCondition0Params, kCondition1Params, kCondition2Params,
    kCondition3Params,    kRmsParams,        kScaleParams,      kFlowAttnParams,
    kRmsParams,           kGateParams,       kRmsParams,        kScaleParams,
    kFlowGluParams,       kRmsParams,        kGateParams};
const std::array<bool, 15> kModHasAux{false, true, true,  true, true,  false, true, true,
                                      false, true, false, true, false, false, true};
const std::array<bool, 15> kModHasCarry{false, false, false, false, false, false, false, true,
                                        false, true,  false, false, false, false, true};

constexpr std::array<RecipeNode, 15> MakeModNodes(const std::array<std::string_view, 15>& names,
                                                  const std::array<RecipeRef, 15>& inputs,
                                                  const std::array<RecipeRef, 15>& auxiliaries,
                                                  const std::array<RecipeRef, 15>& carries,
                                                  const WeightSpans& weights,
                                                  const RecipeValue& group_index) {
  std::array<RecipeNode, 15> nodes{};
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    nodes[i] = {.name = names[i],
                .component_kind = kModKinds[i],
                .params = kModParams[i],
                .weights = weights[i],
                .input = inputs[i],
                .auxiliary = auxiliaries[i],
                .carry = carries[i],
                .has_auxiliary = kModHasAux[i],
                .has_carry = kModHasCarry[i],
                .group = weights[i].empty() ? RecipeGroupKind::kWhole : RecipeGroupKind::kLayer,
                .group_index = group_index};
  }
  return nodes;
}

const std::array<std::string_view, 15> kNoiseNames{
    "noise.mod.{block}",           "noise.condition0.{block}", "noise.condition1.{block}",
    "noise.condition2.{block}",    "noise.condition3.{block}", "noise.attn.norm1.{block}",
    "noise.attn.scale.{block}",    "noise.attn.{block}",       "noise.attn.norm2.{block}",
    "noise.attn.residual.{block}", "noise.ffn.norm1.{block}",  "noise.ffn.scale.{block}",
    "noise.ffn.{block}",           "noise.ffn.norm2.{block}",  "noise.ffn.residual.{block}"};
const std::array<RecipeRef, 15> kNoiseInputs{Link("time.raw"),
                                             Link("noise.stream.{block}"),
                                             Link("noise.stream.{block}"),
                                             Link("noise.stream.{block}"),
                                             Link("noise.stream.{block}"),
                                             Link("noise.stream.{block}"),
                                             Link("noise.attn.norm1.{block}"),
                                             Link("noise.attn.scale.{block}"),
                                             Link("noise.attn.{block}"),
                                             Link("noise.attn.norm2.{block}"),
                                             Link("noise.attn.residual.{block}"),
                                             Link("noise.ffn.norm1.{block}"),
                                             Link("noise.ffn.scale.{block}"),
                                             Link("noise.ffn.{block}"),
                                             Link("noise.ffn.norm2.{block}")};
const std::array<RecipeRef, 15> kNoiseAux{RecipeRef{},
                                          Link("noise.mod.{block}"),
                                          Link("noise.mod.{block}"),
                                          Link("noise.mod.{block}"),
                                          Link("noise.mod.{block}"),
                                          {},
                                          Link("noise.condition0.{block}"),
                                          H(2),
                                          {},
                                          Link("noise.condition1.{block}"),
                                          {},
                                          Link("noise.condition2.{block}"),
                                          {},
                                          {},
                                          Link("noise.condition3.{block}")};
const std::array<RecipeRef, 15> kNoiseCarry{
    RecipeRef{}, RecipeRef{}, RecipeRef{}, RecipeRef{}, RecipeRef{},
    {},          {},          H(3),        {},          Link("noise.stream.{block}"),
    {},          {},          {},          {},          Link("noise.attn.residual.{block}")};
const auto kNoiseNodes =
    MakeModNodes(kNoiseNames, kNoiseInputs, kNoiseAux, kNoiseCarry, kNoiseModWeights, kBlockIndex);

const std::array<std::string_view, 15> kJointNames{
    "joint.mod.{block}",           "joint.condition0.{block}", "joint.condition1.{block}",
    "joint.condition2.{block}",    "joint.condition3.{block}", "joint.attn.norm1.{block}",
    "joint.attn.scale.{block}",    "joint.attn.{block}",       "joint.attn.norm2.{block}",
    "joint.attn.residual.{block}", "joint.ffn.norm1.{block}",  "joint.ffn.scale.{block}",
    "joint.ffn.{block}",           "joint.ffn.norm2.{block}",  "joint.ffn.residual.{block}"};
const std::array<RecipeRef, 15> kJointInputs{Link("time.raw"),
                                             Link("joint.stream.{block}"),
                                             Link("joint.stream.{block}"),
                                             Link("joint.stream.{block}"),
                                             Link("joint.stream.{block}"),
                                             Link("joint.stream.{block}"),
                                             Link("joint.attn.norm1.{block}"),
                                             Link("joint.attn.scale.{block}"),
                                             Link("joint.attn.{block}"),
                                             Link("joint.attn.norm2.{block}"),
                                             Link("joint.attn.residual.{block}"),
                                             Link("joint.ffn.norm1.{block}"),
                                             Link("joint.ffn.scale.{block}"),
                                             Link("joint.ffn.{block}"),
                                             Link("joint.ffn.norm2.{block}")};
const std::array<RecipeRef, 15> kJointAux{RecipeRef{},
                                          Link("joint.mod.{block}"),
                                          Link("joint.mod.{block}"),
                                          Link("joint.mod.{block}"),
                                          Link("joint.mod.{block}"),
                                          {},
                                          Link("joint.condition0.{block}"),
                                          H(6),
                                          {},
                                          Link("joint.condition1.{block}"),
                                          {},
                                          Link("joint.condition2.{block}"),
                                          {},
                                          {},
                                          Link("joint.condition3.{block}")};
const std::array<RecipeRef, 15> kJointCarry{
    RecipeRef{}, RecipeRef{}, RecipeRef{}, RecipeRef{}, RecipeRef{},
    {},          {},          H(7),        {},          Link("joint.stream.{block}"),
    {},          {},          {},          {},          Link("joint.attn.residual.{block}")};
const auto kJointNodes =
    MakeModNodes(kJointNames, kJointInputs, kJointAux, kJointCarry, kJointModWeights, kJointGroup);

std::array<RecipeStep, 15> MakeSteps(const std::array<RecipeNode, 15>& nodes) {
  std::array<RecipeStep, 15> steps{};
  for (std::size_t i = 0; i < steps.size(); ++i) steps[i] = Node(nodes[i]);
  return steps;
}
const auto kNoiseSteps = MakeSteps(kNoiseNodes);
const auto kJointSteps = MakeSteps(kJointNodes);

const std::array kContextNodes{RecipeNode{.name = "context.attn.norm1.{block}",
                                          .component_kind = "norm.rms",
                                          .params = kRmsParams,
                                          .weights = kContextAttnNormW,
                                          .input = Link("context.stream.{block}"),
                                          .group = RecipeGroupKind::kLayer,
                                          .group_index = kContextGroup},
                               RecipeNode{.name = "context.attn.{block}",
                                          .component_kind = "attention.dense",
                                          .params = kFlowAttnParams,
                                          .weights = kContextAttnW,
                                          .input = Link("context.attn.norm1.{block}"),
                                          .auxiliary = H(4),
                                          .carry = H(5),
                                          .has_auxiliary = true,
                                          .has_carry = true,
                                          .group = RecipeGroupKind::kLayer,
                                          .group_index = kContextGroup},
                               RecipeNode{.name = "context.attn.norm2.{block}",
                                          .component_kind = "norm.rms",
                                          .params = kRmsParams,
                                          .weights = kContextAttnPostNormW,
                                          .input = Link("context.attn.{block}"),
                                          .group = RecipeGroupKind::kLayer,
                                          .group_index = kContextGroup},
                               RecipeNode{.name = "context.attn.residual.{block}",
                                          .component_kind = "residual.spatial",
                                          .input = Link("context.attn.norm2.{block}"),
                                          .auxiliary = Link("context.stream.{block}"),
                                          .has_auxiliary = true},
                               RecipeNode{.name = "context.ffn.norm1.{block}",
                                          .component_kind = "norm.rms",
                                          .params = kRmsParams,
                                          .weights = kContextFfnNormW,
                                          .input = Link("context.attn.residual.{block}"),
                                          .group = RecipeGroupKind::kLayer,
                                          .group_index = kContextGroup},
                               RecipeNode{.name = "context.ffn.{block}",
                                          .component_kind = "ffn.glu",
                                          .params = kFlowGluParams,
                                          .weights = kContextFfnW,
                                          .input = Link("context.ffn.norm1.{block}"),
                                          .group = RecipeGroupKind::kLayer,
                                          .group_index = kContextGroup},
                               RecipeNode{.name = "context.ffn.norm2.{block}",
                                          .component_kind = "norm.rms",
                                          .params = kRmsParams,
                                          .weights = kContextFfnPostNormW,
                                          .input = Link("context.ffn.{block}"),
                                          .group = RecipeGroupKind::kLayer,
                                          .group_index = kContextGroup},
                               RecipeNode{.name = "context.ffn.residual.{block}",
                                          .component_kind = "residual.spatial",
                                          .input = Link("context.ffn.norm2.{block}"),
                                          .auxiliary = Link("context.attn.residual.{block}"),
                                          .has_auxiliary = true}};
const std::array<RecipeStep, 8> kContextSteps{
    Node(kContextNodes[0]), Node(kContextNodes[1]), Node(kContextNodes[2]), Node(kContextNodes[3]),
    Node(kContextNodes[4]), Node(kContextNodes[5]), Node(kContextNodes[6]), Node(kContextNodes[7])};

const std::array kTime0Params{P("in_channels", kTimeFrequencies), P("out_channels", kTimeHidden),
                              P("bias", B(true)), P("silu", B(true)), P("gelu", B(false))};
const std::array kTime0W{W("weight", "t_embedder.mlp.0.weight"),
                         W("bias", "t_embedder.mlp.0.bias")};
const std::array kTime1Params{P("in_channels", kTimeHidden), P("out_channels", kTimeWidth),
                              P("bias", B(true)), P("silu", B(false)), P("gelu", B(false))};
const std::array kTime1W{W("weight", "t_embedder.mlp.2.weight"),
                         W("bias", "t_embedder.mlp.2.bias")};
const RecipeNode kTime0{.name = "time.hidden",
                        .component_kind = "projection.spatial",
                        .params = kTime0Params,
                        .weights = kTime0W,
                        .input = H(1)};
const RecipeNode kTime1{.name = "time.raw",
                        .component_kind = "projection.spatial",
                        .params = kTime1Params,
                        .weights = kTime1W,
                        .input = Link("time.hidden")};
const std::array kCapNormP{P("channels", kCaptionDim), P("eps", kNormEps),
                           P("norm_zero_centered", B(false))};
const std::array kCapNormW{W("weight", "cap_embedder.0.weight")};
const RecipeNode kCapNorm{.name = "caption.norm",
                          .component_kind = "norm.rms",
                          .params = kCapNormP,
                          .weights = kCapNormW,
                          .input = StageInput()};
const std::array kCapProjP{P("in_channels", kCaptionDim), P("out_channels", kDim),
                           P("bias", B(true)), P("silu", B(false)), P("gelu", B(false))};
const std::array kCapProjW{W("weight", "cap_embedder.1.weight"), W("bias", "cap_embedder.1.bias")};
const RecipeNode kCapProj{.name = "caption.embedded",
                          .component_kind = "projection.spatial",
                          .params = kCapProjP,
                          .weights = kCapProjW,
                          .input = Link("caption.norm")};
// Concat cap_feats (256x3840) with cap_feats_2 (directvlm + alignment zero-pad, H(8)).
const RecipeNode kCapConcat{.name = "caption.all",
                            .component_kind = "concat.spatial",
                            .params = kConcatRowP,
                            .input = Link("caption.embedded"),
                            .auxiliary = H(8),
                            .has_auxiliary = true};
const std::array kImgProjP{P("in_channels", kPatchFeatures), P("out_channels", kDim),
                           P("bias", B(true)), P("silu", B(false)), P("gelu", B(false))};
const std::array kImgProjW{W("weight", "all_x_embedder.2-1.weight"),
                           W("bias", "all_x_embedder.2-1.bias")};
const RecipeNode kImgProj{.name = "image.embedded",
                          .component_kind = "projection.spatial",
                          .params = kImgProjP,
                          .weights = kImgProjW,
                          .input = H(0)};

const RecipeRepeat kNoiseRepeat{.index = "block",
                                .count = kRefinerCount,
                                .body = kNoiseSteps,
                                .input = Link("image.embedded"),
                                .input_name = "noise.stream.{block}",
                                .body_yield = "noise.ffn.residual.{block}",
                                .yield = "noise.final"};
const RecipeRepeat kContextRepeat{.index = "block",
                                  .count = kRefinerCount,
                                  .body = kContextSteps,
                                  .input = Link("caption.all"),
                                  .input_name = "context.stream.{block}",
                                  .body_yield = "context.ffn.residual.{block}",
                                  .yield = "context.final"};
const RecipeNode kJointConcat{.name = "joint.input",
                              .component_kind = "concat.spatial",
                              .params = kConcatRowP,
                              .input = Link("noise.final"),
                              .auxiliary = Link("context.final"),
                              .has_auxiliary = true};
const RecipeRepeat kJointRepeat{.index = "block",
                                .count = kLayerCount,
                                .body = kJointSteps,
                                .input = Link("joint.input"),
                                .input_name = "joint.stream.{block}",
                                .body_yield = "joint.ffn.residual.{block}",
                                .yield = "joint.final"};

const std::array kHeadSiluP{P("activation", S("silu"))};
const RecipeNode kHeadSilu{.name = "head.time.silu",
                           .component_kind = "activation.elementwise",
                           .params = kHeadSiluP,
                           .input = Link("time.raw")};
const std::array kHeadModP{P("in_channels", kTimeWidth), P("out_channels", kDim),
                           P("bias", B(true)), P("silu", B(false)), P("gelu", B(false))};
const std::array kHeadModW{W("weight", "all_final_layer.2-1.adaLN_modulation.1.weight"),
                           W("bias", "all_final_layer.2-1.adaLN_modulation.1.bias")};
const RecipeNode kHeadMod{.name = "head.modulation",
                          .component_kind = "projection.spatial",
                          .params = kHeadModP,
                          .weights = kHeadModW,
                          .input = Link("head.time.silu")};
const std::array kHeadCondP{P("quarter", I(0)), P("quarters", I(1)), P("prefix_rows", I(0))};
const RecipeNode kHeadCond{.name = "head.scale",
                           .component_kind = "condition.rows",
                           .params = kHeadCondP,
                           .input = Link("joint.final"),
                           .auxiliary = Link("head.modulation"),
                           .has_auxiliary = true};
const std::array kHeadNormP{P("side", S("scale")), P("eps", R(1.0e-6))};
const RecipeNode kHeadNorm{.name = "head.norm",
                           .component_kind = "norm.adaptive",
                           .params = kHeadNormP,
                           .input = Link("joint.final"),
                           .auxiliary = Link("head.scale"),
                           .has_auxiliary = true};
const std::array kHeadProjP{P("in_channels", kDim), P("out_channels", kPatchFeatures),
                            P("bias", B(true)), P("silu", B(false)), P("gelu", B(false))};
const std::array kHeadProjW{W("weight", "all_final_layer.2-1.linear.weight"),
                            W("bias", "all_final_layer.2-1.linear.bias")};
const RecipeNode kHeadProj{.name = "head.full",
                           .component_kind = "projection.spatial",
                           .params = kHeadProjP,
                           .weights = kHeadProjW,
                           .input = Link("head.norm")};
const std::array kSlicePredP{P("start", I(0)), P("rows", kCheckImgRows, "latent_rows"),
                             P("input_rows", kCheckJointRows, "joint_rows")};
const RecipeNode kPrediction{.name = "prediction",
                             .component_kind = "slice.spatial",
                             .params = kSlicePredP,
                             .input = Link("head.full")};
const RecipeNode kEuler{.name = "euler",
                        .component_kind = "residual.scaled",
                        .input = Link("prediction"),
                        .auxiliary = H(9),
                        .carry = H(0),
                        .has_auxiliary = true,
                        .has_carry = true};

const std::array kFlowSteps{
    Node(kTime0),
    Node(kTime1),
    Node(kCapNorm),
    Node(kCapProj),
    Node(kCapConcat),
    Node(kImgProj),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kNoiseRepeat},
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kContextRepeat},
    Node(kJointConcat),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kJointRepeat},
    Node(kHeadSilu),
    Node(kHeadMod),
    Node(kHeadCond),
    Node(kHeadNorm),
    Node(kHeadProj),
    Node(kPrediction),
    Node(kEuler)};
const RecipeSpatialOperand kFlowPrimary{
    .shape = {.width = kOne, .height = kCheckCap1Rows, .channels = kCaptionDim, .images = kOne}};
const std::array kFlowHostPorts{
    RecipeSpatialOperand{.shape = {.width = kOne,
                                   .height = kCheckImgRows,
                                   .channels = kPatchFeatures,
                                   .images = kOne}},
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kTimeFrequencies, .images = kOne}},
    RecipeSpatialOperand{
        .shape = {.width = kCheckImgRows, .height = kThree, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32},
    RecipeSpatialOperand{.shape = {.width = kCheckImgRows,
                                   .height = kCheckImgRows,
                                   .channels = kOne,
                                   .images = kOne}},
    RecipeSpatialOperand{
        .shape = {.width = kCheckCapTotal, .height = kThree, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32},
    RecipeSpatialOperand{.shape = {.width = kCheckCapTotal,
                                   .height = kCheckCapTotal,
                                   .channels = kOne,
                                   .images = kOne}},
    RecipeSpatialOperand{
        .shape = {.width = kCheckJointRows, .height = kThree, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32},
    RecipeSpatialOperand{.shape = {.width = kCheckJointRows,
                                   .height = kCheckJointRows,
                                   .channels = kOne,
                                   .images = kOne}},
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kCheckCap2Rows, .channels = kDim, .images = kOne}},
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kOne, .images = kOne}}};
const RecipeSpatialShape kFlowOutShape{
    .width = kOne, .height = kCheckImgRows, .channels = kPatchFeatures, .images = kOne};
const std::array kFlowOutputs{kFlowOutShape, kFlowOutShape};
const std::array kFlowExports{Link("prediction"), Link("euler")};
const StageRecipe kFlowRecipe{.name = "denoiser",
                              .role = StageRole::kDenoiser,
                              .stream_width = kDim,
                              .primary_input = kFlowPrimary,
                              .host_ports = kFlowHostPorts,
                              .steps = kFlowSteps,
                              .exports = kFlowExports,
                              .expected_outputs = kFlowOutputs};

constexpr std::array kFlowAuxiliary{
    AuxiliaryNamespace{"axes_lens", "rotary table precomputation bound"},
    AuxiliaryNamespace{"n_kv_heads", "equals n_heads, checked by projection shapes"},
    AuxiliaryNamespace{"t_scale", "read via family timestep_scale"},
    AuxiliaryNamespace{"alignment_padding_mode", "zero_masked, checked by requirement"},
    AuxiliaryNamespace{"multi_frame_output", "single-frame T2I, checked by requirement"},
};
constexpr std::array<std::string_view, 1> kFlowNullKeys{"siglip_feat_dim"};

// ---------------------------------------------------------------- components
// Sorted alphabetically by role: connector, mllm, mlp, transformer, vae.
constexpr std::array kComponents{
    ImageComponentRule{.role = kConnector,
                       .stage = "connector",
                       .stage_role = StageRole::kTextEncoder,
                       .kinds = kConnectorKinds,
                       .architectures = kConnectorArchitectures,
                       .containers = kSafetensorsContainer,
                       .recipe = &kConnectorRecipe,
                       .ignored_tensors = kConnectorIgnored,
                       .auxiliary = kConnectorAuxiliary,
                       .null_keys = kConnectorNullKeys},
    ImageComponentRule{.role = kMllm,
                       .stage = "mllm",
                       .stage_role = StageRole::kTextEncoder,
                       .kinds = kMllmKinds,
                       .architectures = kMllmArchitectures,
                       .containers = kSafetensorsContainer,
                       .recipe = &kMllmRecipe,
                       .ignored_tensors = kMllmIgnored,
                       .ignored_tensor_prefixes = kMllmIgnoredPrefixes,
                       .auxiliary = kMllmAuxiliary,
                       .null_keys = kMllmNullKeys},
    ImageComponentRule{.role = kMlp,
                       .stage = "mlp",
                       .stage_role = StageRole::kTextEncoder,
                       .kinds = kMlpKinds,
                       .architectures = kMlpArchitectures,
                       .containers = kSafetensorsContainer,
                       .recipe = &kMlpRecipe,
                       .auxiliary = kMlpAuxiliary},
    ImageComponentRule{.role = kFlow,
                       .stage = "denoiser",
                       .stage_role = StageRole::kDenoiser,
                       .kinds = kFlowKinds,
                       .architectures = kFlowArchitectures,
                       .containers = kSafetensorsContainer,
                       .recipe = &kFlowRecipe,
                       .auxiliary = kFlowAuxiliary,
                       .null_keys = kFlowNullKeys},
    ImageComponentRule{.role = kVae,
                       .stage = "vae",
                       .stage_role = StageRole::kVae,
                       .kinds = kVaeKinds,
                       .architectures = kVaeArchitectures,
                       .containers = kSafetensorsContainer,
                       .mapping = &QwenImageVaeMapping},
};

constexpr ImageParamRule Text(std::string_view param, std::string_view key) {
  return {.kind = kImageTextKind, .param = param, .role = kMllm, .value = V(key)};
}
constexpr ImageParamRule Conn(std::string_view param, const RecipeValue& value) {
  return {.kind = kImageConnectorKind, .param = param, .role = kConnector, .value = value};
}
constexpr ImageParamRule MlpP(std::string_view param, const RecipeValue& value,
                              std::string_view role = kMlp) {
  return {.kind = kImageMlpKind, .param = param, .role = role, .value = value};
}
constexpr ImageParamRule Flow(std::string_view param, const RecipeValue& value) {
  return {.kind = kImageFlowKind, .param = param, .role = kFlow, .value = value};
}
constexpr ImageParamRule FlowConst(std::string_view param, const RecipeValue& value) {
  return {.kind = kImageFlowKind, .param = param, .value = value};
}
constexpr ImageParamRule Sched(std::string_view param, const RecipeValue& value,
                               std::string_view file = {}) {
  return {.kind = kImageScheduleKind, .param = param, .file = file, .value = value};
}
constexpr ImageParamRule Vae(std::string_view param, const RecipeValue& value,
                             std::string_view role = kVae) {
  return {.kind = kImageVaeKind, .param = param, .role = role, .value = value};
}

constexpr auto kTemporalDownsample = V("temperal_downsample");
constexpr auto kConnHidden = V("hidden_size");
constexpr auto kConnNumHeads = V("num_attention_heads");
constexpr auto kConnHeadDimExpr = E(K::kDivideFloor, kConnHidden, kConnNumHeads);
constexpr auto kFlowDim = V("dim");
constexpr auto kFlowNumHeads = V("n_heads");
constexpr auto kFlowHeadDimExpr = E(K::kDivideFloor, kFlowDim, kFlowNumHeads);
constexpr auto kFlowPatchList = V("all_patch_size");
constexpr auto kFlowPatch0 = ex::At(kFlowPatchList, 0);

constexpr std::array kParams{
    // mllm/config.json: BailingMM2 MoE language path.
    Text("layers", "llm_config.num_hidden_layers"),
    Text("width", "llm_config.hidden_size"),
    Text("heads", "llm_config.num_attention_heads"),
    Text("kv_heads", "llm_config.num_key_value_heads"),
    Text("head_dim", "llm_config.head_dim"),
    Text("ffn", "llm_config.intermediate_size"),
    Text("vocab", "llm_config.vocab_size"),
    Text("rms_eps", "llm_config.rms_norm_eps"),
    Text("rope_theta", "llm_config.rope_theta"),
    // connector/config.json: Qwen2 1.5B.
    Conn("layers", V("num_hidden_layers")),
    Conn("width", V("hidden_size")),
    Conn("heads", V("num_attention_heads")),
    Conn("kv_heads", V("num_key_value_heads")),
    Conn("head_dim", kConnHeadDimExpr),
    Conn("ffn", V("intermediate_size")),
    Conn("rms_eps", V("rms_norm_eps")),
    Conn("rope_theta", V("rope_theta")),
    // mlp/config.json.
    MlpP("query_tokens", I(256), {}),
    MlpP("diffusion_c_input_dim", V("diffusion_c_input_dim")),
    MlpP("diffusion_inner_dim", V("diffusion_inner_dim")),
    // transformer/config.json.
    Flow("blocks", V("n_layers")),
    Flow("heads", V("n_heads")),
    Flow("head_dim", kFlowHeadDimExpr),
    FlowConst("mlp_ratio", I(3)),
    Flow("in_channels", V("in_channels")),
    Flow("out_channels", V("in_channels")),
    Flow("context", V("cap_feat_dim")),
    Flow("rope_axes", V("axes_dims")),
    Flow("rope_theta", V("rope_theta")),
    Flow("eps", V("norm_eps")),
    FlowConst("timestep_dim", I(256)),
    FlowConst("timestep_divisor", R(1.0)),
    Flow("timestep_scale", V("t_scale")),
    FlowConst("timestep_period", R(10000.0)),
    Flow("patch_size", kFlowPatch0),
    // scheduler/scheduler_config.json (static shift = 6.0, use_dynamic_shifting = false).
    Sched("train_timesteps", V("num_train_timesteps"), kScheduler),
    Sched("base_image_seq_len", I(256)),
    Sched("max_image_seq_len", I(4096)),
    Sched("base_shift", V("shift"), kScheduler),
    Sched("max_shift", V("shift"), kScheduler),
    Sched("shift_terminal", R(0.0)),
    // vae/config.json: AutoencoderKLQwenImage (4-ch RGBA, scalar scaling_factor).
    Vae("z_dim", V("z_dim")),
    Vae("base", V("base_dim")),
    Vae("dim_mult", V("dim_mult")),
    Vae("res_blocks", V("num_res_blocks")),
    Vae("temporal_upsample", ex::Reverse(kTemporalDownsample)),
    Vae("out_channels", V("input_channels")),
    Vae("spatial_factor", I(8), {}),
    Vae("scaling_factor", V("scaling_factor")),
};

constexpr std::array kRequirements{
    ImageRequirement{.role = kConnector, .key = "hidden_act", .value = {.text = "silu"}},
    ImageRequirement{.role = kMllm, .key = "llm_config.hidden_act", .value = {.text = "silu"}},
    ImageRequirement{.role = kMllm,
                     .key = "llm_config.first_k_dense_replace",
                     .type = ValueType::kInt,
                     .value = {.integer = 1}},
    ImageRequirement{.role = kMllm,
                     .key = "llm_config.num_hidden_layers",
                     .type = ValueType::kInt,
                     .value = {.integer = 20}},
    ImageRequirement{.role = kMllm,
                     .key = "llm_config.norm_topk_prob",
                     .type = ValueType::kBool,
                     .value = {.flag = true}},
    ImageRequirement{.role = kMllm,
                     .key = "llm_config.use_expert_bias",
                     .type = ValueType::kBool,
                     .value = {.flag = true}},
    ImageRequirement{
        .role = kMllm, .key = "llm_config.router_type", .value = {.text = "MultiRouter"}},
    ImageRequirement{
        .role = kMllm, .key = "llm_config.rope_scaling.type", .value = {.text = "video_rope"}},
    ImageRequirement{.role = kMllm,
                     .key = "llm_config.partial_rotary_factor",
                     .type = ValueType::kReal,
                     .value = {.real = 0.5}},
    ImageRequirement{.role = kMllm,
                     .key = "llm_config.use_qkv_bias",
                     .type = ValueType::kBool,
                     .value = {.flag = false}},
    ImageRequirement{.role = kMllm,
                     .key = "llm_config.use_bias",
                     .type = ValueType::kBool,
                     .value = {.flag = false}},
    ImageRequirement{
        .role = kMlp, .key = "use_identity_mlp", .type = ValueType::kBool, .value = {.flag = true}},
    ImageRequirement{.role = kMlp,
                     .key = "use_vlm_directvlm_condition",
                     .type = ValueType::kBool,
                     .value = {.flag = true}},
    ImageRequirement{.role = kMlp,
                     .key = "use_learnable_token_condition",
                     .type = ValueType::kBool,
                     .value = {.flag = true}},
    ImageRequirement{.role = kMlp,
                     .key = "text_encoder_norm",
                     .type = ValueType::kBool,
                     .value = {.flag = false}},
    ImageRequirement{
        .role = kMlp, .key = "connector_norm", .type = ValueType::kBool, .value = {.flag = false}},
    ImageRequirement{
        .role = kFlow, .key = "alignment_padding_mode", .value = {.text = "zero_masked"}},
    ImageRequirement{.role = kFlow,
                     .key = "multi_frame_output",
                     .type = ValueType::kBool,
                     .value = {.flag = false}},
};

constexpr PolicyRule kPolicy{.text =
                                 "max_decode_rows 16\n"
                                 "rank sm_121 llmp.gemm.bf16_lt 0\n"};

constexpr ServingRecipe kServing{
    .family = "Ming-Image", .name = "MingImage01Design", .serving_rule = &kPolicy};

// Host inputs declared for Ming-Image's five-component pipeline (stage indices
// match the sorted component order: 0 connector, 1 mllm, 2 mlp, 3 transformer, 4 vae).
constexpr std::array kHostInputs{
    ImageHostInput{0, 1, ImageInputValue::kTextPositions},
    ImageHostInput{0, 2, ImageInputValue::kTextCausalMask},
    ImageHostInput{1, 0, ImageInputValue::kPromptIds},
    ImageHostInput{1, 2, ImageInputValue::kTextPositions},
    ImageHostInput{1, 3, ImageInputValue::kTextCausalMask},
    ImageHostInput{3, 2, ImageInputValue::kTimestepSinusoid},
    ImageHostInput{3, 3, ImageInputValue::kJointPositions},
    ImageHostInput{3, 4, ImageInputValue::kJointMask},
    ImageHostInput{3, 10, ImageInputValue::kEulerDelta},
};

}  // namespace

const ImageMapping& MingImageMapping() {
  static constexpr ImageMapping kMapping{.architecture = "MingImagePipeline",
                                         .version = 1,
                                         .components = kComponents,
                                         .params = kParams,
                                         .requirements = kRequirements,
                                         .serving = &kServing,
                                         .tokenizer = "mllm/tokenizer.json",
                                         .prompt = "ming_image_0_1",
                                         .host_inputs = kHostInputs};
  return kMapping;
}

}  // namespace llmp::spec::mappings
