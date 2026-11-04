// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/drafters.h"

#include <array>
#include <string_view>

#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"
#include "spec/spec.h"

namespace llmp::spec::mappings {
namespace {

using enum ValueType;

constexpr std::array<std::string_view, 1> kDrafterContainers{"safetensors"};

constexpr std::string_view kContext = "context_length";
constexpr std::string_view kWidth = "embedding_length";
constexpr std::string_view kFfn = "feed_forward_length";
constexpr std::string_view kHeads = "attention.head_count";
constexpr std::string_view kKvHeads = "attention.head_count_kv";
constexpr std::string_view kKeyDim = "attention.key_length";
constexpr std::string_view kValDim = "attention.value_length";
constexpr std::string_view kEps = "attention.layer_norm_rms_epsilon";
constexpr std::string_view kRopeDims = "rope.dimension_count";
constexpr std::string_view kRopeBase = "rope.freq_base";

// ----------------------------------------------------------------- eagle3
//
// EAGLE-3 drafters (vLLM's llama_eagle3.py; nvidia/gpt-oss-120b-Eagle3-v3,
// asherszhang/MiniMax-M2.7-EAGLE3): `fc` fuses three of the target's layer
// streams (the streams entering the layers `eagle_aux_hidden_state_layer_ids`
// names: vLLM's `_maybe_add_hidden_state(.., i + 1, ..)` after layer i), the
// one decoder layer reads [norm(token embedding) ; norm(fc output)], then a
// final norm and an own output head. The token embedding is the target's
// (bound by stage; a checkpoint that carries its own table, MiniMax's, is not
// mapped until its target is: its `embed_tokens.weight` is refused, never
// substituted by the target's). The mapping composes onto a target
// (`ComposeDrafter`) and refuses to import without one. vLLM's `fc` has no
// bias and nothing normalizes its output, so an `fc.bias` or a top-level
// `hidden_norm.weight` has no rule and is refused.

constexpr std::array kEagle3Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.eagle3"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kEagle3Tensors = {
    // The target's token embedding, bound by stage (ComposeDrafter).
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .target = true},
    TensorRule{.pattern = "eagle.fc.weight", .slot = "embedding", .role = "fc", .any_part = true},
    TensorRule{.pattern = "eagle.input_norm.weight",
               .slot = "embedding",
               .role = "input_norm",
               .optional = true},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = "blk.{layer}.attn_hidden_norm.weight",
               .slot = "attention",
               .role = "hidden_norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q", .any_part = true},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k", .any_part = true},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v", .any_part = true},
    TensorRule{
        .pattern = names::kAttnQBias.gguf, .slot = "attention", .role = "q_bias", .optional = true},
    TensorRule{
        .pattern = names::kAttnKBias.gguf, .slot = "attention", .role = "k_bias", .optional = true},
    TensorRule{
        .pattern = names::kAttnVBias.gguf, .slot = "attention", .role = "v_bias", .optional = true},
    TensorRule{.pattern = names::kAttnOutput.gguf,
               .slot = "attention",
               .role = "output",
               .any_part = true},
    TensorRule{.pattern = "blk.{layer}.attn_output.bias",
               .slot = "attention",
               .role = "output_bias",
               .optional = true},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up", .any_part = true},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down", .any_part = true},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{
        .pattern = names::kOutput.gguf, .slot = "output", .role = "weight", .any_part = true},
};

// rope.scaling.type: absent, none or default leave the frequencies unscaled
// (a factor beside them is ambiguous and refused); yarn reads the factor,
// the original context and its two betas; any other type is refused by the
// flag's string match, never run as YaRN. YaRN's `truncate` must be true:
// the shared RoPE kernels round the correction range as ggml's
// rope_yarn_corr_dims does, and have no unrounded form.
#define LLMP_EAGLE3_YARN_KEY(PARAM, KEY, TYPE)                                                  \
  When(FromKey("attention", PARAM, KEY, TYPE, Transform::kNone, {}, true), "rope.scaling.type", \
       "yarn")

constexpr std::array kEagle3Params = {
    FromKey(kStageSlot, "context", kContext, kInt),
    FromKey(kStreamSlot, "width", kWidth, kInt),
    FromKey("embedding", "eps", kEps, kReal),
    Int("embedding", "taps", 3),
    FromTensorDim("embedding", "feature_width", "eagle.fc.weight", 1),
    Flag("embedding", "has_table", true),
    FromKey("embedding", "norm_before_fc", "norm_before_fc", kBool, Transform::kNone, {}, true),
    FromTensor("embedding", "norm_before_fc", "eagle.input_norm.weight"),
    Flag("embedding", "norm_before_fc", false),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", kEps, kReal),
    PerLayer("attention", "heads", kHeads, kInt),
    PerLayer("attention", "kv_heads", kKvHeads, kInt),
    FromOrRatio("attention", "key_dim", kKeyDim, kWidth, kHeads, kInt),
    FromKey("attention", "value_dim", kValDim, kInt),
    FromOrRatio("attention", "value_dim", kKeyDim, kWidth, kHeads, kInt),
    FromOrRatio("attention", "scale", kKeyDim, kWidth, kHeads, kReal, Transform::kRsqrt),
    Real("attention", "softcap", 0.0),
    Int("attention", "window", 0),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", kRopeDims, kInt),
    FromOrRatio("attention", "rope_dims", kKeyDim, kWidth, kHeads, kInt),
    FromKey("attention", "rope_base", kRopeBase, kReal, Transform::kNone, {}, true),
    Real("attention", "rope_base", 10000.0),
    KeyEquals("attention", "yarn", "rope.scaling.type", "yarn"),
    When(FromKey("attention", "rope_scale", "rope.scaling.factor", kReal, Transform::kReciprocal,
                 {}, true),
         "rope.scaling.type", "linear"),
    Real("attention", "rope_scale", 1.0),
    LLMP_EAGLE3_YARN_KEY("rope_factor", "rope.scaling.factor", kReal),
    LLMP_EAGLE3_YARN_KEY("yarn_context", "rope.scaling.original_context_length", kInt),
    LLMP_EAGLE3_YARN_KEY("beta_fast", "rope.scaling.yarn_beta_fast", kReal),
    LLMP_EAGLE3_YARN_KEY("beta_slow", "rope.scaling.yarn_beta_slow", kReal),
    When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", {}),
    When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", "none"),
    When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", "default"),
    ParamRule{
        .key = "rope.scaling.truncate", .type = kBool, .value = {.flag = true}, .optional = true},
    FromTensor("attention", "hidden_norm", "blk.{layer}.attn_hidden_norm.weight"),
    Flag("attention", "hidden_norm", false),
    FromTensor("attention", "qkv_bias", names::kAttnQBias.gguf),
    Flag("attention", "qkv_bias", false),
    FromTensor("attention", "output_bias", "blk.{layer}.attn_output.bias"),
    Flag("attention", "output_bias", false),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", kEps, kReal),
    Name("ffn", "activation", "silu"),
    PerLayer("ffn", "hidden", kFfn, kInt),
    FromKey("final_norm", "eps", kEps, kReal),
    Flag("output", "gather", false),
    Require("hidden_act", "silu", true),
    ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "mlp_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    // The architecture vLLM implements: the config keys that would change it
    // are required to say it does not (use_aux_hidden_state false drops fc;
    // no sliding window, one prediction per step).
    ParamRule{
        .key = "use_aux_hidden_state", .type = kBool, .value = {.flag = true}, .optional = true},
    ParamRule{.key = "use_input_layernorm_in_first_layer",
              .type = kBool,
              .value = {.flag = true},
              .optional = true},
    ParamRule{
        .key = "use_last_layernorm", .type = kBool, .value = {.flag = true}, .optional = true},
    ParamRule{
        .key = "use_mtp_layernorm", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{
        .key = "use_sliding_window", .type = kBool, .value = {.flag = false}, .optional = true},
    RequireInt("parallel_draft_step", 1, true),
};
#undef LLMP_EAGLE3_YARN_KEY

// The vLLM spelling (`layers.N.*`, a `model.` prefix, or the single
// `midlayer.*` layer of torchspec exports, which is layer 0).
#define LLMP_EAGLE3_MIDLAYER(SOURCE, CANONICAL) \
  TensorAlias { SOURCE, CANONICAL, true }
constexpr std::array kEagle3TensorAliases = {
    TensorAlias{"fc.weight", "eagle.fc.weight"},
    TensorAlias{"model.fc.weight", "eagle.fc.weight"},
    TensorAlias{"input_norm.weight", "eagle.input_norm.weight"},
    TensorAlias{"layers.{layer}.input_layernorm.weight", names::kAttnNorm.gguf},
    TensorAlias{"model.layers.{layer}.input_layernorm.weight", names::kAttnNorm.gguf},
    TensorAlias{"layers.{layer}.hidden_norm.weight", "blk.{layer}.attn_hidden_norm.weight"},
    TensorAlias{"model.layers.{layer}.hidden_norm.weight", "blk.{layer}.attn_hidden_norm.weight"},
    TensorAlias{"layers.{layer}.self_attn.q_proj.weight", names::kAttnQ.gguf},
    TensorAlias{"model.layers.{layer}.self_attn.q_proj.weight", names::kAttnQ.gguf},
    TensorAlias{"layers.{layer}.self_attn.k_proj.weight", names::kAttnK.gguf},
    TensorAlias{"model.layers.{layer}.self_attn.k_proj.weight", names::kAttnK.gguf},
    TensorAlias{"layers.{layer}.self_attn.v_proj.weight", names::kAttnV.gguf},
    TensorAlias{"model.layers.{layer}.self_attn.v_proj.weight", names::kAttnV.gguf},
    TensorAlias{"layers.{layer}.self_attn.q_proj.bias", names::kAttnQBias.gguf},
    TensorAlias{"model.layers.{layer}.self_attn.q_proj.bias", names::kAttnQBias.gguf},
    TensorAlias{"layers.{layer}.self_attn.k_proj.bias", names::kAttnKBias.gguf},
    TensorAlias{"model.layers.{layer}.self_attn.k_proj.bias", names::kAttnKBias.gguf},
    TensorAlias{"layers.{layer}.self_attn.v_proj.bias", names::kAttnVBias.gguf},
    TensorAlias{"model.layers.{layer}.self_attn.v_proj.bias", names::kAttnVBias.gguf},
    TensorAlias{"layers.{layer}.self_attn.o_proj.weight", names::kAttnOutput.gguf},
    TensorAlias{"model.layers.{layer}.self_attn.o_proj.weight", names::kAttnOutput.gguf},
    TensorAlias{"layers.{layer}.self_attn.o_proj.bias", "blk.{layer}.attn_output.bias"},
    TensorAlias{"model.layers.{layer}.self_attn.o_proj.bias", "blk.{layer}.attn_output.bias"},
    TensorAlias{"layers.{layer}.post_attention_layernorm.weight", names::kFfnNorm.gguf},
    TensorAlias{"model.layers.{layer}.post_attention_layernorm.weight", names::kFfnNorm.gguf},
    TensorAlias{"layers.{layer}.mlp.gate_proj.weight", names::kFfnGate.gguf},
    TensorAlias{"model.layers.{layer}.mlp.gate_proj.weight", names::kFfnGate.gguf},
    TensorAlias{"layers.{layer}.mlp.up_proj.weight", names::kFfnUp.gguf},
    TensorAlias{"model.layers.{layer}.mlp.up_proj.weight", names::kFfnUp.gguf},
    TensorAlias{"layers.{layer}.mlp.down_proj.weight", names::kFfnDown.gguf},
    TensorAlias{"model.layers.{layer}.mlp.down_proj.weight", names::kFfnDown.gguf},
    LLMP_EAGLE3_MIDLAYER("midlayer.input_layernorm.weight", names::kAttnNorm.gguf),
    LLMP_EAGLE3_MIDLAYER("midlayer.hidden_norm.weight", "blk.{layer}.attn_hidden_norm.weight"),
    LLMP_EAGLE3_MIDLAYER("midlayer.self_attn.q_proj.weight", names::kAttnQ.gguf),
    LLMP_EAGLE3_MIDLAYER("midlayer.self_attn.k_proj.weight", names::kAttnK.gguf),
    LLMP_EAGLE3_MIDLAYER("midlayer.self_attn.v_proj.weight", names::kAttnV.gguf),
    LLMP_EAGLE3_MIDLAYER("midlayer.self_attn.q_proj.bias", names::kAttnQBias.gguf),
    LLMP_EAGLE3_MIDLAYER("midlayer.self_attn.k_proj.bias", names::kAttnKBias.gguf),
    LLMP_EAGLE3_MIDLAYER("midlayer.self_attn.v_proj.bias", names::kAttnVBias.gguf),
    LLMP_EAGLE3_MIDLAYER("midlayer.self_attn.o_proj.weight", names::kAttnOutput.gguf),
    LLMP_EAGLE3_MIDLAYER("midlayer.self_attn.o_proj.bias", "blk.{layer}.attn_output.bias"),
    LLMP_EAGLE3_MIDLAYER("midlayer.post_attention_layernorm.weight", names::kFfnNorm.gguf),
    LLMP_EAGLE3_MIDLAYER("midlayer.mlp.gate_proj.weight", names::kFfnGate.gguf),
    LLMP_EAGLE3_MIDLAYER("midlayer.mlp.up_proj.weight", names::kFfnUp.gguf),
    LLMP_EAGLE3_MIDLAYER("midlayer.mlp.down_proj.weight", names::kFfnDown.gguf),
    TensorAlias{"norm.weight", names::kOutputNorm.gguf},
    TensorAlias{"model.norm.weight", names::kOutputNorm.gguf},
    TensorAlias{"lm_head.weight", names::kOutput.gguf},
};
#undef LLMP_EAGLE3_MIDLAYER

constexpr std::array kEagle3KeyAliases = {
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeTheta,
    KeyAlias{"rope_parameters.rope_theta", kRopeBase, "rope_theta"},
    keys::kHiddenAct,
    keys::kAttentionBias,
    KeyAlias{"mlp_bias", "mlp_bias"},
    KeyAlias{"use_sliding_window", "use_sliding_window"},
    KeyAlias{"rope_scaling.rope_type", "rope.scaling.type"},
    KeyAlias{"rope_scaling.type", "rope.scaling.type"},
    KeyAlias{"rope_scaling.factor", "rope.scaling.factor"},
    KeyAlias{"rope_scaling.original_max_position_embeddings",
             "rope.scaling.original_context_length"},
    KeyAlias{"rope_scaling.beta_fast", "rope.scaling.yarn_beta_fast"},
    KeyAlias{"rope_scaling.beta_slow", "rope.scaling.yarn_beta_slow"},
    KeyAlias{"rope_scaling.truncate", "rope.scaling.truncate"},
    // The three target layers whose entering streams `fc` fuses: the config's
    // top-level list, else eagle_config's.
    KeyAlias{"eagle_aux_hidden_state_layer_ids", "target_layers"},
    KeyAlias{"eagle_config.eagle_aux_hidden_state_layer_ids", "target_layers",
             "eagle_aux_hidden_state_layer_ids"},
    KeyAlias{"norm_before_fc", "norm_before_fc"},
    KeyAlias{"eagle_config.norm_before_fc", "norm_before_fc", "norm_before_fc"},
    KeyAlias{"eagle_config.use_aux_hidden_state", "use_aux_hidden_state"},
    KeyAlias{"eagle_config.use_input_layernorm_in_first_layer",
             "use_input_layernorm_in_first_layer"},
    KeyAlias{"eagle_config.use_last_layernorm", "use_last_layernorm"},
    KeyAlias{"eagle_config.use_mtp_layernorm", "use_mtp_layernorm"},
    KeyAlias{"eagle_config.parallel_draft_step", "parallel_draft_step"},
};

constexpr std::array kEagle3ExtraAuxiliary = {
    // Both are stated by the tensors: a draft vocabulary other than the head's
    // rows would come with a mapping table no rule reads.
    AuxiliaryNamespace{"draft_vocab_size", "draft head vocabulary size, stated by its rows",
                       "lm_head.weight", 1},
    // eagle_config repeats these two top-level keys (equal in the archived
    // checkpoint); the top-level ones are read.
    AuxiliaryNamespace{"eagle_config.eagle_aux_hidden_state_layer_ids",
                       "the same tap layers, repeated beside the top-level list"},
    AuxiliaryNamespace{"eagle_config.norm_before_fc",
                       "the same flag, repeated beside the top-level key"},
    AuxiliaryNamespace{"eagle_config.next_layer_regular",
                       "training-time layer layout of the one decoder layer; vLLM ignores it"},
    AuxiliaryNamespace{"eagle_config.parallel_draft_heads_num_layers",
                       "parallel-draft head depth; parallel_draft_step 1 is required"},
};

// A null that vLLM reads as absent.
constexpr std::array<std::string_view, 4> kDrafterNulls{"rope_scaling", "rope_parameters",
                                                        "sliding_window", "pretraining_tp"};

constexpr auto kEagle3Auxiliary = Concat(kNativeAuxiliary, kEagle3ExtraAuxiliary);

// Exactly three fused target layers (the entering streams of the layers named).
constexpr std::array kEagle3Lists = {ListRequirement{.key = "target_layers", .size = 3}};

constexpr std::array kEagle3Reads = {
    ReadRule{.kind = ReadKind::kTap,
             .name = "features_0",
             .point = TapPoint::kLayerOut,
             .layers_key = "target_layers",
             .index = 0,
             .entering = true},
    ReadRule{.kind = ReadKind::kTap,
             .name = "features_1",
             .point = TapPoint::kLayerOut,
             .layers_key = "target_layers",
             .index = 1,
             .entering = true},
    ReadRule{.kind = ReadKind::kTap,
             .name = "features_2",
             .point = TapPoint::kLayerOut,
             .layers_key = "target_layers",
             .index = 2,
             .entering = true},
};

// Its own state and passes, fed by its target's taps: the MTP shape (own
// state, features in, no injection). gpt-oss is the one target mapping an
// archived EAGLE-3 drafter pairs with.
constexpr DraftRecipe kEagle3Draft{.shape = DraftRecipe::Shape::kMtp,
                                   .target_architecture = "gpt-oss"};

// The checkpoint's model_type: a Llama-shaped decoder. The drafter is selected
// by naming its component (stage `eagle3`); nothing else takes "llama" for it.
constexpr std::array<std::string_view, 1> kEagle3SourceArchitectures{"llama"};

constexpr Mapping kEagle3Mapping{
    .architecture = "eagle3",
    .source_architectures = kEagle3SourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "a",
    .slots = kEagle3Slots,
    .tensors = kEagle3Tensors,
    .params = kEagle3Params,
    .role = StageRole::kDrafter,
    .stage = "eagle3",
    .reads = kEagle3Reads,
    .policies = kDensePolicies,
    .draft = &kEagle3Draft,
    .containers = kDrafterContainers,
    .tensor_aliases = kEagle3TensorAliases,
    .key_aliases = kEagle3KeyAliases,
    .auxiliary = kEagle3Auxiliary,
    .lists = kEagle3Lists,
    .extended_components = true,
    .null_semantics = kDrafterNulls,
};

}  // namespace

const Mapping& Eagle3Mapping() { return kEagle3Mapping; }

}  // namespace llmp::spec::mappings
