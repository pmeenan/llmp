// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/drafters.h"

#include <array>
#include <cstdint>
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
// the original context, its two betas and `truncate` (unrounded when false,
// carried through attention.dense's `yarn_truncate`); any other type is
// refused by the flag's string match, never run as YaRN.
#define LLMP_EAGLE3_YARN_KEY(PARAM, KEY, TYPE)                                                  \
  When(FromKey("attention", PARAM, KEY, TYPE, Transform::kNone, {}, true), "rope.scaling.type", \
       "yarn")

constexpr std::array kEagle3Params = {
    FromKey(kStageSlot, "context", kContext, kInt),
    FromKey(kStreamSlot, "width", kWidth, kInt),
    FromKey("embedding", "eps", kEps, kReal),
    Name("embedding", "tap", "features"),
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
    LLMP_EAGLE3_YARN_KEY("yarn_truncate", "rope.scaling.truncate", kBool),
    When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", {}),
    When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", "none"),
    When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", "default"),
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
    // vLLM's LlamaModel.forward carries pre-norm hidden states across
    // autoregressive draft steps (norm_output defaults to false).
    Flag("final_norm", "features", true),
    Flag("final_norm", "pre_norm_features", true),
    Flag("output", "gather", true),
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
    AuxiliaryNamespace{"eagle_config.next_layer_regular",
                       "training-time layer layout of the one decoder layer; vLLM ignores it"},
    AuxiliaryNamespace{"eagle_config.parallel_draft_heads_num_layers",
                       "parallel-draft head depth; parallel_draft_step 1 is required"},
};

// `norm_before_fc` says whether fc's input is RMS-normed by
// `eagle.input_norm.weight`; the stated flag (top-level, else eagle_config's)
// and eagle_config's repeat must each agree with that weight's presence, so a
// contradiction is refused rather than settled by which rule comes first.
constexpr std::array kEagle3Presence{
    TensorPresenceRequirement{
        .flag = "norm_before_fc", .tensor = "eagle.input_norm.weight", .exact = true},
    TensorPresenceRequirement{
        .flag = "eagle_config.norm_before_fc", .tensor = "eagle.input_norm.weight", .exact = true},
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
    .tensor_presence = kEagle3Presence,
};

// --------------------------------------------------------- mistral4_eagle
//
// Mistral Small 4 MLA EAGLE drafter (mistralai/Mistral-Small-4-119B-2603-eagle,
// vLLM's EagleMistralLarge3ForCausalLM): `params.json` + `consolidated.safetensors`
// in per-tensor FP8 (`qscale_weight` / `qscale_act`). Takes the target's single
// post-final-norm hidden state (`TapPoint::kPostFinalNorm`), concatenates
// `[embed; hidden]` without normalizing either input, projects by `eagle_linear`
// (`[2*width, width]`), runs 2 unmodified `attention.mla` + `ffn.glu` layers
// with `plain_softmax = true`, YaRN, and Llama-4 temperature scaling, then
// `norm.rms` (carrying post-norm hidden states to the next autoregressive draft
// step) and the target's `output.weight`. Pairs with both `Mistral-Small-4`
// NVFP4 and GGUF (`mistral4`).

constexpr std::array kMistral4EagleSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.eagle3"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.mla"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kMistral4EagleTensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .target = true},
    TensorRule{
        .pattern = "eagle_linear.weight", .slot = "embedding", .role = "eagle_linear", .any_part = true},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{
        .pattern = "blk.{layer}.attn_q_a.weight", .slot = "attention", .role = "q_a", .any_part = true},
    TensorRule{
        .pattern = "blk.{layer}.attn_q_a_norm.weight", .slot = "attention", .role = "q_a_norm"},
    TensorRule{
        .pattern = "blk.{layer}.attn_q_b.weight", .slot = "attention", .role = "q_b", .any_part = true},
    TensorRule{.pattern = "blk.{layer}.attn_kv_a_mqa.weight",
               .slot = "attention",
               .role = "kv_a",
               .any_part = true},
    TensorRule{
        .pattern = "blk.{layer}.attn_kv_a_norm.weight", .slot = "attention", .role = "kv_a_norm"},
    TensorRule{.pattern = "blk.{layer}.attn_kv_b.weight",
               .slot = "attention",
               .role = "kv_b",
               .any_part = true},
    TensorRule{.pattern = names::kAttnOutput.gguf,
               .slot = "attention",
               .role = "output",
               .any_part = true},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up", .any_part = true},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down", .any_part = true},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf, .slot = "output", .role = "weight", .target = true},
};

constexpr std::array kMistral4EagleParams = {
    FromKey(kStageSlot, "context", kContext, kInt),
    FromKey(kStreamSlot, "width", kWidth, kInt),
    FromKey("embedding", "eps", kEps, kReal),
    Name("embedding", "tap", "features"),
    Int("embedding", "taps", 1),
    Flag("embedding", "has_table", true),
    Flag("embedding", "fuse_linear", true),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", kEps, kReal),
    FromKey("attention", "heads", kHeads, kInt),
    FromKey("attention", "q_lora_rank", "attention.q_lora_rank", kInt),
    FromKey("attention", "kv_lora_rank", "attention.kv_lora_rank", kInt),
    FromKey("attention", "qk_nope_dim", "attention.qk_nope_length", kInt),
    FromKey("attention", "qk_rope_dim", kRopeDims, kInt),
    FromKey("attention", "v_dim", "attention.value_length_mla", kInt),
    FromKey("attention", "rope_base", kRopeBase, kReal, Transform::kNone, {}, true),
    Real("attention", "rope_base", 10000.0),
    FromKey("attention", "rope_factor", "rope.scaling.factor", kReal, Transform::kNone, {}, true),
    Real("attention", "rope_factor", 1.0),
    FromKey("attention", "yarn_context", "rope.scaling.original_context_length", kInt,
            Transform::kNone, {}, true),
    FromKey("attention", "yarn_context", kContext, kInt, Transform::kNone, {}, true),
    FromKey("attention", "beta_fast", "rope.scaling.yarn_beta_fast", kReal, Transform::kNone, {},
            true),
    Real("attention", "beta_fast", 32.0),
    FromKey("attention", "beta_slow", "rope.scaling.yarn_beta_slow", kReal, Transform::kNone, {},
            true),
    Real("attention", "beta_slow", 1.0),
    Flag("attention", "plain_softmax", true),
    Flag("attention", "split_kv_b", false),
    Flag("attention", "nope", false),
    FromTensorDim("attention", "kv_a_width", "blk.{layer}.attn_kv_a_mqa.weight", 0),
    // Quantized merged wkv_b (F8_E4M3) runs directly through expanded KV cache.
    Name("attention", "cache", "expanded"),
    FromKey("attention", "attn_temp_scale", "attention.temperature_scale", kReal, Transform::kNone,
            {}, true),
    FromKey("attention", "attn_temp_length", "attention.temperature_length", kInt, Transform::kNone,
            {}, true),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", kEps, kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", kFfn, kInt),
    FromKey("final_norm", "eps", kEps, kReal),
    // EagleMistralLarge3ForCausalLM.forward returns (hidden_states, hidden_states)
    // after DeepseekV2Model's final norm.
    Flag("final_norm", "features", true),
    Flag("final_norm", "pre_norm_features", false),
    Flag("output", "gather", true),
    ParamRule{.key = "tie_word_embeddings", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "yarn.apply_scale", .type = kBool, .value = {.flag = false}, .optional = true},
};

constexpr std::array kMistral4EagleTensorAliases = {
    TensorAlias{"layers.{layer}.attention_norm.weight", names::kAttnNorm.gguf},
    TensorAlias{"layers.{layer}.attention.wq_a.weight", "blk.{layer}.attn_q_a.weight"},
    TensorAlias{"layers.{layer}.attention.q_a_norm.weight", "blk.{layer}.attn_q_a_norm.weight"},
    TensorAlias{"layers.{layer}.attention.wq_b.weight", "blk.{layer}.attn_q_b.weight"},
    TensorAlias{"layers.{layer}.attention.wkv_a_with_mqa.weight",
                "blk.{layer}.attn_kv_a_mqa.weight"},
    TensorAlias{"layers.{layer}.attention.kv_a_norm.weight", "blk.{layer}.attn_kv_a_norm.weight"},
    TensorAlias{"layers.{layer}.attention.wkv_b.weight", "blk.{layer}.attn_kv_b.weight"},
    TensorAlias{"layers.{layer}.attention.wo.weight", names::kAttnOutput.gguf},
    TensorAlias{"layers.{layer}.ffn_norm.weight", names::kFfnNorm.gguf},
    TensorAlias{"layers.{layer}.feed_forward.w1.weight", names::kFfnGate.gguf},
    TensorAlias{"layers.{layer}.feed_forward.w3.weight", names::kFfnUp.gguf},
    TensorAlias{"layers.{layer}.feed_forward.w2.weight", names::kFfnDown.gguf},
    TensorAlias{"norm.weight", names::kOutputNorm.gguf},
};

constexpr std::array<std::string_view, 10> kMistral4EagleIgnoredTensors = {
    "eagle_linear.qscale_act",
    "layers.{layer}.attention.wq_a.qscale_act",
    "layers.{layer}.attention.wq_b.qscale_act",
    "layers.{layer}.attention.wkv_a_with_mqa.qscale_act",
    "layers.{layer}.attention.wkv_b.qscale_act",
    "layers.{layer}.attention.wo.qscale_act",
    "layers.{layer}.feed_forward.w1.qscale_act",
    "layers.{layer}.feed_forward.w2.qscale_act",
    "layers.{layer}.feed_forward.w3.qscale_act",
    "model.fc.input_scale",
};

constexpr std::array kMistral4EagleKeyAliases = {
    KeyAlias{"n_layers", "block_count"},
    KeyAlias{"dim", kWidth},
    KeyAlias{"hidden_dim", kFfn},
    KeyAlias{"n_heads", kHeads},
    KeyAlias{"norm_eps", kEps},
    KeyAlias{"rope_theta", kRopeBase},
    KeyAlias{"max_position_embeddings", kContext},
    KeyAlias{"q_lora_rank", "attention.q_lora_rank"},
    KeyAlias{"kv_lora_rank", "attention.kv_lora_rank"},
    KeyAlias{"qk_rope_head_dim", kRopeDims},
    KeyAlias{"qk_nope_head_dim", "attention.qk_nope_length"},
    KeyAlias{"v_head_dim", "attention.value_length_mla"},
    KeyAlias{"tied_embeddings", "tie_word_embeddings"},
    KeyAlias{"llama_4_scaling.beta", "attention.temperature_scale"},
    KeyAlias{"llama_4_scaling.original_max_position_embeddings", "attention.temperature_length"},
    KeyAlias{"yarn.factor", "rope.scaling.factor"},
    KeyAlias{"yarn.original_max_position_embeddings", "rope.scaling.original_context_length"},
    KeyAlias{"yarn.beta", "rope.scaling.yarn_beta_fast"},
    KeyAlias{"yarn.alpha", "rope.scaling.yarn_beta_slow"},
    KeyAlias{"yarn.apply_scale", "yarn.apply_scale"},
};

constexpr std::array kMistral4EagleAuxiliary = {
    AuxiliaryNamespace{"model_type", "synthesized params.json architecture tag"},
    AuxiliaryNamespace{"vocab_size", "target vocabulary size (borrowed table and output head)"},
    AuxiliaryNamespace{"head_dim", "nominal head dimension (qk_nope_head_dim + qk_rope_head_dim)"},
    AuxiliaryNamespace{"n_kv_heads", "nominal MLA KV head count (kv_lora_rank states latent width)"},
};

constexpr std::array<std::string_view, 2> kMistral4EagleNulls{"moe", "vision_encoder"};

constexpr std::array kMistral4EagleReads = {
    ReadRule{.kind = ReadKind::kTap, .name = "features_0", .point = TapPoint::kPostFinalNorm},
};

constexpr DraftRecipe kMistral4EagleDraft{.shape = DraftRecipe::Shape::kMtp,
                                          .target_architecture = "mistral4"};

constexpr Mapping kMistral4EagleMapping{
    .architecture = "mistral4_eagle",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "a",
    .slots = kMistral4EagleSlots,
    .tensors = kMistral4EagleTensors,
    .params = kMistral4EagleParams,
    .role = StageRole::kDrafter,
    .stage = "mistral4_eagle",
    .reads = kMistral4EagleReads,
    .policies = kDensePolicies,
    .draft = &kMistral4EagleDraft,
    .containers = kDrafterContainers,
    .tensor_aliases = kMistral4EagleTensorAliases,
    .key_aliases = kMistral4EagleKeyAliases,
    .auxiliary = kMistral4EagleAuxiliary,
    .extended_components = true,
    .ignored_tensors = kMistral4EagleIgnoredTensors,
    .null_semantics = kMistral4EagleNulls,
};

// ---------------------------------------------------------------- dflash2
//
// DFlash2 drafters in llama.cpp's GGUF form (convert_hf_to_gguf.py's
// DFlash2DraftModel: `general.architecture` dflash, keys under `dflash.`,
// a candidate selector's `selector_*` tables; dflash.cpp at the pin
// d81235049, vLLM's qwen3_dflash2.py): a block drafter over its target's
// features. Its target's steps inject the streams entering the layers
// dflash.target_layers names (llama.cpp's layer_inp), joined, projected by
// fc and normed by enc.output_norm, into each layer's K and V
// (embedding.inject, attention.dense's injected cache: its sliding window
// over a ring of the window and a 256-cell step of block rows). Its own
// steps run a block (the anchor, then mask tokens) through its target's
// token table, then each layer: pre-normed non-causal Qwen3 attention (QK
// norms, NEOX rotation of the whole head: the drafter's degenerate M-RoPE
// sections [head/2, 0, 0, 0]) and a SiLU FFN, each wrapped in conv.dynamic;
// the final norm, its target's head, and the candidate selector's walk over
// the block's mask rows (head.linear's selector_top_k). Composed onto a
// qwen35 target; imported only with --target (`llmp import --component
// dflash2`).

// The ring of the drafter's injected cache: the source's window and a step
// of attention's 256-cell reads for the block rows (rows + window <= cells,
// which attention.dense checks for each step's block). Any window the
// source states; attention.dense refuses an inconsistent one (none, or a
// ring no wider than it).
constexpr std::int64_t kDflash2BlockCells = 256;
constexpr ParamRule Dflash2Ring(std::string_view slot) {
  return {.slot = slot,
          .param = "cells",
          .key = "attention.sliding_window",
          .type = ValueType::kInt,
          .transform = Transform::kPlusRoundUp,
          .value = {.integer = kDflash2BlockCells}};
}

constexpr std::array kDflash2Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.inject"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr TensorRule Dflash2Tensor(std::string_view pattern, std::string_view slot,
                                   std::string_view role) {
  return {.pattern = pattern, .slot = slot, .role = role};
}

constexpr std::array kDflash2Tensors = {
    // The target's token table and head, bound by stage (ComposeDrafter).
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .target = true},
    Dflash2Tensor("fc.weight", "embedding", "fc"),
    Dflash2Tensor("enc.output_norm.weight", "embedding", "norm"),
    Dflash2Tensor(names::kAttnNorm.gguf, "attention", "norm"),
    Dflash2Tensor(names::kAttnQ.gguf, "attention", "q"),
    Dflash2Tensor(names::kAttnK.gguf, "attention", "k"),
    Dflash2Tensor(names::kAttnV.gguf, "attention", "v"),
    Dflash2Tensor(names::kAttnOutput.gguf, "attention", "output"),
    Dflash2Tensor("blk.{layer}.attn_q_norm.weight", "attention", "q_norm"),
    Dflash2Tensor("blk.{layer}.attn_k_norm.weight", "attention", "k_norm"),
    TensorRule{.pattern = "blk.{layer}.attn_sinks.weight",
               .slot = "attention",
               .role = "sinks",
               .optional = true},
    Dflash2Tensor("blk.{layer}.attn_conv_base", "attention", "conv_base"),
    Dflash2Tensor("blk.{layer}.attn_conv_proj.weight", "attention", "conv_proj"),
    Dflash2Tensor(names::kFfnNorm.gguf, "ffn", "norm"),
    Dflash2Tensor(names::kFfnGate.gguf, "ffn", "gate"),
    Dflash2Tensor(names::kFfnUp.gguf, "ffn", "up"),
    Dflash2Tensor(names::kFfnDown.gguf, "ffn", "down"),
    Dflash2Tensor("blk.{layer}.ffn_conv_base", "ffn", "conv_base"),
    Dflash2Tensor("blk.{layer}.ffn_conv_proj.weight", "ffn", "conv_proj"),
    Dflash2Tensor(names::kOutputNorm.gguf, "final_norm", "weight"),
    TensorRule{.pattern = names::kOutput.gguf, .slot = "output", .role = "weight", .target = true},
    Dflash2Tensor("selector_hidden.weight", "output", "selector_hidden"),
    Dflash2Tensor("selector_predecessor.weight", "output", "selector_prev"),
    Dflash2Tensor("selector_successor.weight", "output", "selector_next"),
};

constexpr std::array kDflash2BaseParams = {
    FromKey(kStageSlot, "context", kContext, kInt),
    FromKey(kStreamSlot, "width", kWidth, kInt),
    FromKey("embedding", "eps", kEps, kReal),
    Name("embedding", "tap", "features"),
    Int("embedding", "taps", 5),
    Dflash2Ring("embedding"),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", kEps, kReal),
    FromKey("attention", "heads", kHeads, kInt),
    FromKey("attention", "kv_heads", kKvHeads, kInt),
    FromKey("attention", "key_dim", kKeyDim, kInt),
    // V's head width is K's where the source states none (the transformers
    // config's one head_dim).
    FromKey("attention", "value_dim", kValDim, kInt, Transform::kNone, {}, true),
    FromKey("attention", "value_dim", kKeyDim, kInt),
    FromKey("attention", "scale", kKeyDim, kReal, Transform::kRsqrt),
    FromKey("attention", "window", "attention.sliding_window", kInt),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", kKeyDim, kInt),
    FromKey("attention", "rope_base", kRopeBase, kReal),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Name("attention", "cache", "injected"),
    Dflash2Ring("attention"),
    FromKey("attention", "conv_taps", "conv_kernel_size", kInt),
    FromKey("attention", "conv_group", "conv_group_size", kInt),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", kEps, kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", kFfn, kInt),
    FromKey("ffn", "conv_taps", "conv_kernel_size", kInt),
    FromKey("ffn", "conv_group", "conv_group_size", kInt),
    FromKey("final_norm", "eps", kEps, kReal),
    Flag("output", "gather", true),
    FromKey("output", "selector_top_k", "selector_top_k", kInt),
};
constexpr auto kDflash2Params = Concat(
    kDflash2BaseParams,
    std::array{
        // Non-causal block attention (llama.cpp's llama_set_causal_attn(false),
        // vLLM's is_causal false); every layer windowed (the layer types).
        ParamRule{.key = "attention.causal", .type = kBool, .value = {.flag = false}},
    });

// The streams entering the target layers it names (llama.cpp's
// llama_get_embeddings_layer_inp of each).
constexpr ReadRule Dflash2Read(std::string_view name, std::uint32_t index) {
  return {.kind = ReadKind::kTap,
          .name = name,
          .point = TapPoint::kLayerOut,
          .layers_key = "target_layers",
          .index = index,
          .entering = true};
}
constexpr std::array kDflash2Reads = {Dflash2Read("features_0", 0), Dflash2Read("features_1", 1),
                                      Dflash2Read("features_2", 2), Dflash2Read("features_3", 3),
                                      Dflash2Read("features_4", 4)};

// A block of dflash.block_size rows: the anchor, then rows of
// tokenizer.ggml.mask_token_id, each of which proposes its own position's
// token.
constexpr std::array<std::string_view, 2> kDflash2ExtraTargets{"qwen4exp", "glm5_next"};
constexpr DraftRecipe kDflash2Draft{.shape = DraftRecipe::Shape::kBlock,
                                    .depth_key = "dflash.block_size",
                                    .fill_key = "tokenizer.ggml.mask_token_id",
                                    .anchor_row = true,
                                    .target_architecture = "qwen35",
                                    .target_architectures = kDflash2ExtraTargets};

constexpr std::array kDflash2SlidingCodes = {LayerTypeCode{.value = 1, .type = 's'}};
// The degenerate M-RoPE sections of a draft for an M-RoPE target: the
// temporal section alone, the whole head (NEOX over the head at the
// row's position).
constexpr std::array<std::int64_t, 4> kDflash2Sections{64, 0, 0, 0};
constexpr std::array kDflash2Lists = {ListRequirement{.key = "target_layers", .size = 5},
                                      ListRequirement{.key = "rope.dimension_sections",
                                                      .size = 4,
                                                      .exact = kDflash2Sections,
                                                      .sections_of = kKeyDim}};
constexpr std::array kDflash2Requirements{
    ScalarRequirement{.key = "block_size", .positive = true},
    ScalarRequirement{.key = "attention.value_length", .equals_key = "attention.key_length"}};
constexpr auto kDflash2Auxiliary = Concat(
    kGgufAuxiliary,
    std::array{AuxiliaryNamespace{"dflash.selector_rank", "the selector's rank, its tables state",
                                  "selector_hidden.weight", 1}});
constexpr std::array<std::string_view, 1> kDflash2SourceArchitectures{"dflash"};

constexpr Mapping kDflash2GgufMapping{
    .architecture = "dflash2",
    .source_architectures = kDflash2SourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .key_prefix = "dflash",
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "s",
    .layer_type_key = "attention.sliding_window_pattern",
    .layer_type_codes = kDflash2SlidingCodes,
    .slots = kDflash2Slots,
    .tensors = kDflash2Tensors,
    .params = kDflash2Params,
    .role = StageRole::kDrafter,
    .stage = "dflash2",
    .reads = kDflash2Reads,
    .policies = kDensePolicies,
    .draft = &kDflash2Draft,
    .containers = kGgufContainers,
    .auxiliary = kDflash2Auxiliary,
    .requirements = kDflash2Requirements,
    .lists = kDflash2Lists,
    .extended_components = true,
};

// The same drafter as its transformers checkpoint (z-lab/Qwen3.8-27B-DFlash2:
// model_type qwen3, architectures DFlash2DraftModel; vLLM's
// qwen3_dflash2.py), the same canonical tensors under their transformers
// spellings: its dflash_config.target_layer_ids name the target layers
// after which it taps (vLLM's aux hidden states, llama.cpp's converter adds
// one for the layers they enter), its rotation the default (NEOX over the
// whole head), its base kernels widened to F32 at import (small per-channel
// parameters). Selected by naming its component, as the GGUF's.
constexpr std::array kDflash2HfAliases = {
    TensorAlias{"hidden_norm.weight", "enc.output_norm.weight"},
    TensorAlias{"norm.weight", names::kOutputNorm.gguf},
    TensorAlias{"layers.{layer}.input_layernorm.weight", names::kAttnNorm.gguf},
    TensorAlias{"layers.{layer}.self_attn.q_proj.weight", names::kAttnQ.gguf},
    TensorAlias{"layers.{layer}.self_attn.k_proj.weight", names::kAttnK.gguf},
    TensorAlias{"layers.{layer}.self_attn.v_proj.weight", names::kAttnV.gguf},
    TensorAlias{"layers.{layer}.self_attn.o_proj.weight", names::kAttnOutput.gguf},
    TensorAlias{"layers.{layer}.self_attn.q_norm.weight", "blk.{layer}.attn_q_norm.weight"},
    TensorAlias{"layers.{layer}.self_attn.k_norm.weight", "blk.{layer}.attn_k_norm.weight"},
    TensorAlias{"layers.{layer}.self_attn.attention_sink_bias", "blk.{layer}.attn_sinks.weight"},
    TensorAlias{"layers.{layer}.attention_conv.base_kernel", "blk.{layer}.attn_conv_base"},
    TensorAlias{"layers.{layer}.attention_conv.kernel_projection.weight",
                "blk.{layer}.attn_conv_proj.weight"},
    TensorAlias{"layers.{layer}.post_attention_layernorm.weight", names::kFfnNorm.gguf},
    TensorAlias{"layers.{layer}.mlp.gate_proj.weight", names::kFfnGate.gguf},
    TensorAlias{"layers.{layer}.mlp.up_proj.weight", names::kFfnUp.gguf},
    TensorAlias{"layers.{layer}.mlp.down_proj.weight", names::kFfnDown.gguf},
    TensorAlias{"layers.{layer}.mlp_conv.base_kernel", "blk.{layer}.ffn_conv_base"},
    TensorAlias{"layers.{layer}.mlp_conv.kernel_projection.weight",
                "blk.{layer}.ffn_conv_proj.weight"},
    TensorAlias{"candidate_selector.hidden_projection.weight", "selector_hidden.weight"},
    TensorAlias{"candidate_selector.predecessor_codebook", "selector_predecessor.weight"},
    TensorAlias{"candidate_selector.successor_codebook", "selector_successor.weight"},
};
constexpr std::array kDflash2HfKeys = {
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeParametersTheta,
    keys::kRopeParametersType,
    keys::kRopeTheta,
    KeyAlias{"rope_scaling.rope_theta", "rope.freq_base"},
    KeyAlias{"rope_scaling.rope_type", "rope.scaling.type"},
    KeyAlias{"partial_rotary_factor", "rope.partial_rotary_factor"},
    KeyAlias{"rope_parameters.partial_rotary_factor", "rope.partial_rotary_factor"},
    KeyAlias{"rope_scaling.partial_rotary_factor", "rope.partial_rotary_factor"},
    KeyAlias{"rope_parameters.use_fope", "rope.use_fope"},
    KeyAlias{"rope_scaling.use_fope", "rope.use_fope"},
    KeyAlias{"rope_is_neox_style", "rope.is_neox_style"},
    KeyAlias{"is_neox_style", "rope.is_neox_style"},
    keys::kSlidingWindow,
    keys::kHiddenAct,
    keys::kAttentionBias,
    KeyAlias{"use_gemma_norm", "use_gemma_norm"},
    KeyAlias{"has_embed_tokens", "has_embed_tokens"},
    KeyAlias{"is_causal", "attention.causal"},
    KeyAlias{"use_sliding_window", "use_sliding_window"},
    KeyAlias{"tie_word_embeddings", "tie_word_embeddings"},
    KeyAlias{"layer_types", "layer_types"},
    KeyAlias{"block_size", "dflash.block_size"},
    KeyAlias{"dflash_config.block_size", "dflash.block_size"},
    KeyAlias{"dflash_config.mask_token_id", "tokenizer.ggml.mask_token_id"},
    KeyAlias{"dflash_config.conv_kernel_size", "conv_kernel_size"},
    KeyAlias{"dflash_config.conv_group_size", "conv_group_size"},
    KeyAlias{"dflash_config.selector_top_k", "selector_top_k"},
    KeyAlias{"dflash_config.target_layer_ids", "target_layers"},
    KeyAlias{"dflash_config.attention_mode", "dflash.attention_mode"},
    KeyAlias{"dflash_config.output_multiplier", "dflash.output_multiplier"},
};
constexpr std::array kDflash2HfParams = Concat(
    kDflash2BaseParams,
    std::array{FromKey("attention", "injected_causal", "attention.causal", kBool, Transform::kNone,
                       {}, true),
               Require("rope.scaling.type", "default", false),
               ParamRule{.key = "rope.partial_rotary_factor",
                         .type = kReal,
                         .value = {.real = 1.0},
                         .optional = true},
               ParamRule{.key = "rope.use_fope",
                         .type = kBool,
                         .value = {.flag = false},
                         .optional = true},
               ParamRule{.key = "rope.is_neox_style",
                         .type = kBool,
                         .value = {.flag = true},
                         .optional = true},
               ParamRule{.key = "use_gemma_norm",
                         .type = kBool,
                         .value = {.flag = false},
                         .optional = true},
               FromTensor("attention", "sinks", "blk.{layer}.attn_sinks.weight"),
               Flag("attention", "sinks", false),
               ParamRule{.key = "has_embed_tokens",
                         .type = kBool,
                         .value = {.flag = false},
                         .optional = true},
               Require("dflash.attention_mode", "gqa", true),
               ParamRule{.key = "dflash.output_multiplier",
                         .type = kReal,
                         .value = {.real = 1.0},
                         .optional = true},
               ParamRule{.key = "use_sliding_window", .type = kBool, .value = {.flag = true}},
               ParamRule{.key = "tie_word_embeddings", .type = kBool, .value = {.flag = false}},
               ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}},
               Require("hidden_act", "silu", false)});
constexpr ReadRule Dflash2HfRead(std::string_view name, std::uint32_t index) {
  ReadRule r = Dflash2Read(name, index);
  r.entering = false;
  return r;
}
constexpr std::array kDflash2HfReads = {
    Dflash2HfRead("features_0", 0), Dflash2HfRead("features_1", 1), Dflash2HfRead("features_2", 2),
    Dflash2HfRead("features_3", 3), Dflash2HfRead("features_4", 4)};
constexpr std::array kDflash2HfLayerCodes = {
    LayerTypeCode{.value = 1, .type = 's', .label = "sliding_attention"}};
constexpr std::array kDflash2HfLists = {ListRequirement{.key = "target_layers", .size = 5}};
constexpr std::array kDflash2HfRequirements{
    ScalarRequirement{.key = "dflash.block_size", .positive = true}};
constexpr std::array kDflash2HfAuxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"transformers_version", "transformers writer version provenance"},
    AuxiliaryNamespace{"attention_dropout", "training dropout configuration"},
    AuxiliaryNamespace{"bos_token_id", "tokenizer bos token id (its target's tokenizer)"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer eos token id (its target's tokenizer)"},
    AuxiliaryNamespace{"pad_token_id", "tokenizer pad token id (its target's tokenizer)"},
    AuxiliaryNamespace{"initializer_range", "weight initializer scale"},
    AuxiliaryNamespace{"dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"torch_dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"use_cache", "transformers generation cache default"},
    AuxiliaryNamespace{"max_window_layers", "sliding layers, which layer_types states"},
    AuxiliaryNamespace{"num_target_layers",
                       "its target's layer count; target_layer_ids name its taps"},
    AuxiliaryNamespace{"vocab_size", "the vocabulary its selector tables state",
                       "candidate_selector.predecessor_codebook", 1},
    AuxiliaryNamespace{"draft_vocab_size", "the draft vocabulary its selector tables state",
                       "candidate_selector.predecessor_codebook", 1},
    AuxiliaryNamespace{"dflash_config.selector_rank", "the selector's rank, its tables state",
                       "candidate_selector.hidden_projection.weight", 1},
    AuxiliaryNamespace{"dflash_config.num_target_layers",
                       "its target's layer count; target_layer_ids name its taps"},
    AuxiliaryNamespace{"dflash_config.mask_token",
                       "mask token string; dflash_config.mask_token_id supplies the token ID"},
    AuxiliaryNamespace{"dflash_config.final_logit_softcapping",
                       "logit softcap; null when disabled"},
    AuxiliaryNamespace{"dflash_config.projector_type",
                       "projector type; null for default linear fc"},
    AuxiliaryNamespace{"dflash_config.attention_value_scale",
                       "attention value scale; null when disabled"},
    AuxiliaryNamespace{"specforge_artifact.", "SpecForge converter provenance"},
    AuxiliaryNamespace{"attention_sink_bias", "per-head attention sinks, stated by sink weights"},
    AuxiliaryNamespace{"dflash_config.attention_sink_bias",
                       "per-head attention sinks, stated by sink weights"},
};
constexpr std::array<std::string_view, 8> kDflash2HfNulls{
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "num_target_layers",
    "dflash_config.num_target_layers",
    "dflash_config.final_logit_softcapping",
    "dflash_config.projector_type",
    "dflash_config.attention_value_scale",
};
constexpr std::array<std::string_view, 1> kDflash2HfContainers{"safetensors"};
constexpr std::array<std::string_view, 1> kDflash2HfSourceArchitectures{"qwen3"};

// The same canonical architecture as the GGUF mapping (`dflash2`), told
// apart by container: FindMapping(architecture, container) selects each, and
// the container-less FindMapping("dflash2") returns the GGUF one, whose
// draft recipe, policies and serving facts are this one's (the HF mapping
// differs only in source keys, names, layer types and how its taps' layers
// are counted; spec/mapping.h).
constexpr Mapping kDflash2HfMapping = [] {
  Mapping m = kDflash2GgufMapping;
  m.source_architectures = kDflash2HfSourceArchitectures;
  m.key_prefix = {};
  m.layer_type_key = "layer_types";
  m.layer_type_codes = kDflash2HfLayerCodes;
  m.params = kDflash2HfParams;
  m.reads = kDflash2HfReads;
  m.containers = kDflash2HfContainers;
  m.tensor_aliases = kDflash2HfAliases;
  m.key_aliases = kDflash2HfKeys;
  m.auxiliary = kDflash2HfAuxiliary;
  m.requirements = kDflash2HfRequirements;
  m.lists = kDflash2HfLists;
  m.null_semantics = kDflash2HfNulls;
  return m;
}();

// ---------------------------------------------------------- dspark (dense)
//
// Unified dense Qwen3-style DSpark drafters (D-107 "optimize once"):
//   * DsparkDenseGgufMapping (`dspark_dense`, GGUF `general.architecture =
//     dflash`, key_prefix `dflash`, entering taps): LiquidAI LFM2.5-8B-A1B,
//     MiniCPM5-2.6B, MiniCPM5-15B-A2.5B.
//   * DsparkHfMapping (`dspark`, HF safetensors `Qwen3DSparkModel`,
//     exiting taps, NVFP4 multi-part weights, causal SWA + attention_sink_bias,
//     dspark_bonus_anchor / sample_from_anchor): NVIDIA Nemotron-3.5-Lightning.
//   * DsparkPrismGgufMapping (`dspark`, GGUF `general.architecture = dspark`,
//     key_prefix `dspark`, exiting taps per PrismML gguf_dspark_to_dflash.py,
//     GIDD log_snr_conditioning): PrismML Ternary-Bonsai-27B.

constexpr std::array kDsparkDenseSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.inject"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kDsparkDenseTensors = {
    TensorRule{.pattern = names::kTokenEmbd.gguf,
               .slot = "embedding",
               .role = "table",
               .any_part = true,
               .target_fallback = true},
    TensorRule{.pattern = "fc.weight", .slot = "embedding", .role = "fc", .any_part = true},
    TensorRule{.pattern = "enc.output_norm.weight", .slot = "embedding", .role = "norm"},
    TensorRule{.pattern = "log_snr_fc1.weight",
               .slot = "embedding",
               .role = "log_snr_fc1",
               .optional = true},
    TensorRule{.pattern = "log_snr_fc1.bias",
               .slot = "embedding",
               .role = "log_snr_fc1_bias",
               .optional = true},
    TensorRule{.pattern = "log_snr_fc2.weight",
               .slot = "embedding",
               .role = "log_snr_fc2",
               .optional = true},
    TensorRule{.pattern = "log_snr_fc2.bias",
               .slot = "embedding",
               .role = "log_snr_fc2_bias",
               .optional = true},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q", .any_part = true},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k", .any_part = true},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v", .any_part = true},
    TensorRule{
        .pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output", .any_part = true},
    TensorRule{.pattern = "blk.{layer}.attn_q_norm.weight", .slot = "attention", .role = "q_norm"},
    TensorRule{.pattern = "blk.{layer}.attn_k_norm.weight", .slot = "attention", .role = "k_norm"},
    TensorRule{.pattern = "blk.{layer}.attn_sinks.weight",
               .slot = "attention",
               .role = "sinks",
               .optional = true},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up", .any_part = true},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down", .any_part = true},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .any_part = true,
               .target_fallback = true},
    TensorRule{.pattern = "markov_w1.weight",
               .slot = "output",
               .role = "markov_w1",
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = "markov_w2.weight",
               .slot = "output",
               .role = "markov_w2",
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = "conf_proj.weight",
               .slot = "output",
               .role = "conf_proj",
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = "conf_proj.bias",
               .slot = "output",
               .role = "conf_proj_bias",
               .optional = true},
};

constexpr ParamRule DsparkOptionalRing(std::string_view slot) {
  return {.slot = slot,
          .param = "cells",
          .key = "attention.sliding_window",
          .type = ValueType::kInt,
          .transform = Transform::kPlusRoundUp,
          .value = {.integer = kDflash2BlockCells},
          .optional = true};
}

constexpr std::array kDsparkDenseBaseParams = {
    FromKey(kStageSlot, "context", kContext, kInt),
    FromKey(kStreamSlot, "width", kWidth, kInt),
    FromKey("embedding", "eps", kEps, kReal),
    Name("embedding", "tap", "features"),
    FromKey("embedding", "taps", "target_layers", kInt, Transform::kListSize),
    DsparkOptionalRing("embedding"),
    Int("embedding", "cells", 0),
    FromTensor("embedding", "log_snr", "log_snr_fc1.weight"),
    Flag("embedding", "log_snr", false),
    FromKey("embedding", "min_log_snr", "min_log_snr", kReal, Transform::kNone, {}, true),
    FromKey("embedding", "max_log_snr", "max_log_snr", kReal, Transform::kNone, {}, true),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", kEps, kReal),
    FromKey("attention", "heads", kHeads, kInt),
    FromKey("attention", "kv_heads", kKvHeads, kInt),
    FromKey("attention", "key_dim", kKeyDim, kInt),
    FromKey("attention", "value_dim", kValDim, kInt, Transform::kNone, {}, true),
    FromKey("attention", "value_dim", kKeyDim, kInt),
    FromKey("attention", "scale", kKeyDim, kReal, Transform::kRsqrt),
    FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, {}, true),
    Int("attention", "window", 0),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", kRopeDims, kInt, Transform::kNone, {}, true),
    FromKey("attention", "rope_dims", kKeyDim, kInt),
    FromKey("attention", "rope_base", kRopeBase, kReal),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Name("attention", "cache", "injected"),
    DsparkOptionalRing("attention"),
    Int("attention", "cells", 0),
    FromKey("attention", "injected_causal", "attention.causal", kBool, Transform::kNone, {}, true),
    Flag("attention", "injected_causal", false),
    FromTensor("attention", "sinks", "blk.{layer}.attn_sinks.weight"),
    Flag("attention", "sinks", false),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", kEps, kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", kFfn, kInt),
    FromKey("final_norm", "eps", kEps, kReal),
    FromKey("output", "gather", "sample_from_anchor", kBool, Transform::kNot, {}, true),
    Flag("output", "gather", false),
    FromTensor("output", "markov", "markov_w1.weight"),
    Flag("output", "markov", false),
    FromTensor("output", "confidence", "conf_proj.weight"),
    Flag("output", "confidence", false),
    FromTensor("output", "confidence_bias", "conf_proj.bias"),
    Flag("output", "confidence_bias", false),
};

constexpr std::array kDsparkEnteringReads = {
    ReadRule{.kind = ReadKind::kTap,
             .name = "features",
             .point = TapPoint::kLayerOut,
             .layers_key = "target_layers",
             .entering = true,
             .all_layers = true},
};
constexpr std::array kDsparkExitingReads = {
    ReadRule{.kind = ReadKind::kTap,
             .name = "features",
             .point = TapPoint::kLayerOut,
             .layers_key = "target_layers",
             .entering = false,
             .all_layers = true},
};
constexpr std::array kDsparkDenseLists = {
    ListRequirement{.key = "target_layers", .size = 16, .min_size = 1},
};
constexpr std::array kDsparkDenseGgufReqs = {
    ScalarRequirement{.key = "block_size", .positive = true},
    ScalarRequirement{.key = "attention.value_length", .equals_key = "attention.key_length"},
};
constexpr auto kDsparkDenseGgufAuxiliary = Concat(
    kGgufAuxiliary,
    std::array{
        AuxiliaryNamespace{"dflash.has_confidence_head",
                           "confidence head presence, stated by conf_proj.weight"},
        AuxiliaryNamespace{"dflash.dspark.markov_rank",
                           "Markov head rank, stated by markov_w1.weight"},
        AuxiliaryNamespace{"dflash.vocab_size", "vocabulary size, stated by markov/head weights"},
    });
constexpr std::array<std::string_view, 5> kDsparkDenseExtraTargets{
    "llama", "minicpm5_moe", "qwen35", "qwen4exp", "nemotron_h"};
constexpr DraftRecipe kDsparkDenseGgufDraft{
    .shape = DraftRecipe::Shape::kBlock,
    .depth_key = "dflash.block_size",
    .fill_key = "tokenizer.ggml.mask_token_id",
    .anchor_row = false,
    .sample_from_anchor_key = "sample_from_anchor",
    .target_architecture = "lfm2moe",
    .target_architectures = kDsparkDenseExtraTargets,
};

constexpr Mapping kDsparkDenseGgufMapping{
    .architecture = "dspark_dense",
    .source_architectures = kDflash2SourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .key_prefix = "dflash",
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "a",
    .slots = kDsparkDenseSlots,
    .tensors = kDsparkDenseTensors,
    .params = kDsparkDenseBaseParams,
    .role = StageRole::kDrafter,
    .stage = "dspark_dense",
    .reads = kDsparkEnteringReads,
    .policies = kDensePolicies,
    .draft = &kDsparkDenseGgufDraft,
    .containers = kGgufContainers,
    .auxiliary = kDsparkDenseGgufAuxiliary,
    .requirements = kDsparkDenseGgufReqs,
    .lists = kDsparkDenseLists,
    .extended_components = true,
};

// HF safetensors Qwen3DSparkModel (NVIDIA Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark).
constexpr std::array kDsparkHfAliases = {
    TensorAlias{"embed_tokens.weight", names::kTokenEmbd.gguf},
    TensorAlias{"lm_head.weight", names::kOutput.gguf},
    TensorAlias{"hidden_norm.weight", "enc.output_norm.weight"},
    TensorAlias{"norm.weight", names::kOutputNorm.gguf},
    TensorAlias{"layers.{layer}.input_layernorm.weight", names::kAttnNorm.gguf},
    TensorAlias{"layers.{layer}.self_attn.q_proj.weight", names::kAttnQ.gguf},
    TensorAlias{"layers.{layer}.self_attn.k_proj.weight", names::kAttnK.gguf},
    TensorAlias{"layers.{layer}.self_attn.v_proj.weight", names::kAttnV.gguf},
    TensorAlias{"layers.{layer}.self_attn.o_proj.weight", names::kAttnOutput.gguf},
    TensorAlias{"layers.{layer}.self_attn.q_norm.weight", "blk.{layer}.attn_q_norm.weight"},
    TensorAlias{"layers.{layer}.self_attn.k_norm.weight", "blk.{layer}.attn_k_norm.weight"},
    TensorAlias{"layers.{layer}.self_attn.attention_sink_bias", "blk.{layer}.attn_sinks.weight"},
    TensorAlias{"layers.{layer}.post_attention_layernorm.weight", names::kFfnNorm.gguf},
    TensorAlias{"layers.{layer}.mlp.gate_proj.weight", names::kFfnGate.gguf},
    TensorAlias{"layers.{layer}.mlp.up_proj.weight", names::kFfnUp.gguf},
    TensorAlias{"layers.{layer}.mlp.down_proj.weight", names::kFfnDown.gguf},
    TensorAlias{"markov_head.markov_w1.weight", "markov_w1.weight"},
    TensorAlias{"markov_head.markov_w2.weight", "markov_w2.weight"},
    TensorAlias{"confidence_head.proj.weight", "conf_proj.weight"},
    TensorAlias{"confidence_head.proj.bias", "conf_proj.bias"},
};
constexpr std::array kDsparkHfKeys = {
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeParametersTheta,
    keys::kRopeTheta,
    keys::kSlidingWindow,
    KeyAlias{"dflash_config.swa_window_size", "attention.sliding_window", "sliding_window"},
    keys::kHiddenAct,
    keys::kAttentionBias,
    KeyAlias{"dflash_config.causal", "attention.causal"},
    KeyAlias{"dflash_query_causal", "attention.causal", "dflash_config.causal"},
    KeyAlias{"is_causal", "attention.causal", "dflash_config.causal"},
    KeyAlias{"block_size", "dflash.block_size"},
    KeyAlias{"dflash_config.block_size", "dflash.block_size", "block_size"},
    KeyAlias{"mask_token_id", "tokenizer.ggml.mask_token_id"},
    KeyAlias{"dflash_config.mask_token_id", "tokenizer.ggml.mask_token_id", "mask_token_id"},
    KeyAlias{"target_layer_ids", "target_layers"},
    KeyAlias{"dflash_config.target_layer_ids", "target_layers", "target_layer_ids"},
    KeyAlias{"sample_from_anchor", "sample_from_anchor"},
    KeyAlias{"dflash_config.sample_from_anchor", "sample_from_anchor", "sample_from_anchor"},
};
constexpr auto kDsparkHfParams = Concat(
    kDsparkDenseBaseParams,
    std::array{
        ParamRule{.key = "attention_bias",
                  .type = kBool,
                  .value = {.flag = false},
                  .optional = true},
        Require("hidden_act", "silu", true),
    });
constexpr std::array kDsparkHfRequirements = {
    ScalarRequirement{.key = "dflash.block_size", .positive = true},
};
constexpr std::array kDsparkHfAuxiliary = {
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"transformers_version", "transformers writer version provenance"},
    AuxiliaryNamespace{"dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"torch_dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"use_cache", "transformers generation cache default"},
    AuxiliaryNamespace{"vocab_size", "vocabulary size, stated by embedding/markov weights"},
    AuxiliaryNamespace{"draft_vocab_size", "draft vocabulary size (null when full vocab)"},
    AuxiliaryNamespace{"layer_types", "uniform sliding/full attention layer types"},
    AuxiliaryNamespace{"attention_sink_bias", "per-head attention sinks, stated by sink weights"},
    AuxiliaryNamespace{"dflash_config.attention_sink_bias",
                       "per-head attention sinks, stated by sink weights"},
    AuxiliaryNamespace{"dflash_config.use_swa", "sliding-window flag, stated by sliding_window"},
    AuxiliaryNamespace{"dflash_config.swa_window_size", "repeated beside sliding_window"},
    AuxiliaryNamespace{"dflash_config.mask_token_id", "repeated beside mask_token_id"},
    AuxiliaryNamespace{"dflash_config.target_layer_ids", "repeated beside target_layer_ids"},
    AuxiliaryNamespace{"dflash_config.sample_from_anchor", "repeated beside sample_from_anchor"},
    AuxiliaryNamespace{"dflash_query_causal", "repeated beside dflash_config.causal"},
    AuxiliaryNamespace{"eagle_aux_hidden_state_layer_ids",
                       "entering-layer numbering (+1 of target_layer_ids)"},
    AuxiliaryNamespace{"num_aux_layers", "tap count, stated by target_layer_ids"},
    AuxiliaryNamespace{"pard_token", "mask token alias, repeated beside mask_token_id"},
    AuxiliaryNamespace{"dspark_bonus_anchor", "negation of sample_from_anchor"},
    AuxiliaryNamespace{"dspark_fixup_head_type", "Markov head type provenance"},
    AuxiliaryNamespace{"dspark_markov_rank", "Markov rank, stated by markov_w1.weight"},
    AuxiliaryNamespace{"markov_head_type", "Markov head variant provenance"},
    AuxiliaryNamespace{"markov_rank", "Markov rank, stated by markov_w1.weight"},
    AuxiliaryNamespace{"has_embed_tokens", "own embedding presence, stated by embed_tokens.weight"},
    AuxiliaryNamespace{"has_lm_head", "own lm_head presence, stated by lm_head.weight"},
    AuxiliaryNamespace{"train_embed_tokens", "training-time flag"},
    AuxiliaryNamespace{"quantization_config.", "ModelOpt NVFP4 quantization metadata"},
    AuxiliaryNamespace{"quantization.", "ModelOpt NVFP4 quantization metadata"},
    AuxiliaryNamespace{"bos_token_id", "tokenizer bos token id"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer eos token id"},
    AuxiliaryNamespace{"pad_token_id", "tokenizer pad token id"},
    AuxiliaryNamespace{"num_target_layers", "target layer count provenance"},
    AuxiliaryNamespace{"dflash_config.num_target_layers", "target layer count provenance"},
};
constexpr std::array<std::string_view, 9> kDsparkHfNulls{
    "draft_vocab_size",
    "rope_parameters",
    "rope_scaling",
    "sliding_window",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "num_target_layers",
    "dflash_config.num_target_layers",
};
constexpr std::array<std::string_view, 5> kDsparkHfExtraTargets{
    "qwen35", "qwen4exp", "llama", "minicpm5_moe", "lfm2moe"};
constexpr DraftRecipe kDsparkHfDraft{
    .shape = DraftRecipe::Shape::kBlock,
    .depth_key = "dflash.block_size",
    .fill_key = "tokenizer.ggml.mask_token_id",
    .anchor_row = false,
    .sample_from_anchor_key = "sample_from_anchor",
    .target_architecture = "nemotron_h",
    .target_architectures = kDsparkHfExtraTargets,
};

constexpr Mapping kDsparkHfMapping{
    .architecture = "dspark",
    .source_architectures = kDflash2HfSourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "a",
    .slots = kDsparkDenseSlots,
    .tensors = kDsparkDenseTensors,
    .params = kDsparkHfParams,
    .role = StageRole::kDrafter,
    .stage = "dspark",
    .reads = kDsparkExitingReads,
    .policies = kDensePolicies,
    .draft = &kDsparkHfDraft,
    .containers = kDrafterContainers,
    .tensor_aliases = kDsparkHfAliases,
    .key_aliases = kDsparkHfKeys,
    .auxiliary = kDsparkHfAuxiliary,
    .requirements = kDsparkHfRequirements,
    .lists = kDsparkDenseLists,
    .extended_components = true,
    .null_semantics = kDsparkHfNulls,
};

// PrismML legacy `general.architecture = dspark` GGUF (Ternary-Bonsai-27B-dspark-Q4_1.gguf):
// exiting target_layers (PrismML gguf_dspark_to_dflash.py documents +1 shift to entering),
// GIDD log-SNR conditioning, own token_embd/output, Markov + confidence head.
constexpr std::array kDsparkPrismAliases = {
    TensorAlias{"dspark.fc.weight", "fc.weight"},
    TensorAlias{"dspark.hidden_norm.weight", "enc.output_norm.weight"},
    TensorAlias{"dspark.markov_head_a.weight", "markov_w1.weight"},
    TensorAlias{"dspark.markov_head_b.weight", "markov_w2.weight"},
    TensorAlias{"dspark.confidence_head.weight", "conf_proj.weight"},
    TensorAlias{"dspark.confidence_head.bias", "conf_proj.bias"},
    TensorAlias{"dspark.log_snr_fc1.weight", "log_snr_fc1.weight"},
    TensorAlias{"dspark.log_snr_fc1.bias", "log_snr_fc1.bias"},
    TensorAlias{"dspark.log_snr_fc2.weight", "log_snr_fc2.weight"},
    TensorAlias{"dspark.log_snr_fc2.bias", "log_snr_fc2.bias"},
};
constexpr std::array kDsparkPrismKeys = {
    KeyAlias{"dspark.block_size", "block_size"},
    KeyAlias{"dspark.mask_token_id", "mask_token_id"},
    KeyAlias{"dspark.target_layers", "target_layers"},
    KeyAlias{"dspark.min_log_snr", "min_log_snr"},
    KeyAlias{"dspark.max_log_snr", "max_log_snr"},
};
constexpr auto kDsparkPrismAuxiliary = Concat(
    kGgufAuxiliary,
    std::array{
        AuxiliaryNamespace{"dspark.dspark.markov_rank",
                           "Markov head rank, stated by dspark.markov_head_a.weight"},
        AuxiliaryNamespace{"dspark.dspark.confidence_head",
                           "confidence head presence, stated by dspark.confidence_head.weight"},
        AuxiliaryNamespace{"dspark.dspark.confidence_head_with_markov",
                           "confidence head input width, stated by dspark.confidence_head.weight"},
        AuxiliaryNamespace{"dspark.dspark.log_snr_conditioning",
                           "log-SNR conditioning presence, stated by dspark.log_snr_fc1.weight"},
        AuxiliaryNamespace{"dspark.vocab_size", "vocabulary size, stated by token_embd.weight"},
    });
constexpr std::array kDsparkPrismRequirements = {
    ScalarRequirement{.key = "block_size", .positive = true},
    ScalarRequirement{.key = "attention.value_length", .equals_key = "attention.key_length"},
};
constexpr std::array<std::string_view, 1> kDsparkPrismExtraTargets{"qwen35moe"};
constexpr DraftRecipe kDsparkPrismDraft{
    .shape = DraftRecipe::Shape::kBlock,
    .depth_key = "block_size",
    .fill_key = "mask_token_id",
    .anchor_row = false,
    .target_architecture = "qwen35",
    .target_architectures = kDsparkPrismExtraTargets,
};

constexpr Mapping kDsparkPrismGgufMapping{
    .architecture = "dspark",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .key_prefix = "dspark",
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "a",
    .slots = kDsparkDenseSlots,
    .tensors = kDsparkDenseTensors,
    .params = kDsparkDenseBaseParams,
    .role = StageRole::kDrafter,
    .stage = "dspark",
    .reads = kDsparkExitingReads,
    .policies = kDensePolicies,
    .draft = &kDsparkPrismDraft,
    .containers = kGgufContainers,
    .tensor_aliases = kDsparkPrismAliases,
    .key_aliases = kDsparkPrismKeys,
    .auxiliary = kDsparkPrismAuxiliary,
    .requirements = kDsparkPrismRequirements,
    .lists = kDsparkDenseLists,
    .extended_components = true,
};

// -------------------------------------------------------- inkling2_dspark
//
// Inkling 2 Mini DSpark drafter (`mtp.safetensors` + `config.json` `mtp_config`,
// vLLM's `vllm/models/inkling2/nvidia/dspark.py`): 3 dense layers (layers 0, 2
// local sliding window 1,024; layer 1 global full context), each mixing 4 raw
// target feature taps (visits 5, 23, 41 entering + visit 48 post-final-norm)
// with per-layer softmax(fuse_weight) + dflare_norm into separate context K/V
// projections (k_proj_ctx, v_proj_ctx, k_norm_ctx); anchor row uses target's
// embed.weight + embed_norm.weight, mask rows use learned mask_embed; recurrent
// `rnn_hidden` Markov head over the 7 mask rows using target's unembed.weight
// (sliced to unpadded_vocab_size, softcap 30). Composed onto `inkling2_loop`
// via `llmp import <dir> --component dspark --target <id>`.

constexpr std::array kInklingDsparkSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.inject"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kInklingDsparkTensors = {
    TensorRule{.pattern = "embed.weight", .slot = "embedding", .role = "table", .target = true},
    TensorRule{
        .pattern = "embed_norm.weight", .slot = "embedding", .role = "embed_norm", .target = true},
    TensorRule{.pattern = "mask_embed", .slot = "embedding", .role = "mask_embed"},
    TensorRule{.pattern = "fuse_weight", .slot = "embedding", .role = "fuse_weight"},
    TensorRule{
        .pattern = "markov_head.dflare_norm.weight", .slot = "embedding", .role = "rnn_norm"},
    TensorRule{.pattern = "layers.{layer}.input_layernorm.weight",
               .slot = "attention",
               .role = "norm"},
    TensorRule{.pattern = "layers.{layer}.self_attn.q_proj.weight",
               .slot = "attention",
               .role = "q"},
    TensorRule{.pattern = "layers.{layer}.self_attn.k_proj.weight",
               .slot = "attention",
               .role = "k"},
    TensorRule{.pattern = "layers.{layer}.self_attn.v_proj.weight",
               .slot = "attention",
               .role = "v"},
    TensorRule{.pattern = "layers.{layer}.self_attn.o_proj.weight",
               .slot = "attention",
               .role = "output"},
    TensorRule{.pattern = "layers.{layer}.self_attn.q_norm.weight",
               .slot = "attention",
               .role = "q_norm"},
    TensorRule{.pattern = "layers.{layer}.self_attn.k_norm.weight",
               .slot = "attention",
               .role = "k_norm"},
    TensorRule{.pattern = "layers.{layer}.self_attn.k_proj_ctx.weight",
               .slot = "attention",
               .role = "k_ctx"},
    TensorRule{.pattern = "layers.{layer}.self_attn.v_proj_ctx.weight",
               .slot = "attention",
               .role = "v_ctx"},
    TensorRule{.pattern = "layers.{layer}.self_attn.k_norm_ctx.weight",
               .slot = "attention",
               .role = "k_norm_ctx"},
    TensorRule{.pattern = "layers.{layer}.dflare_norm.weight",
               .slot = "attention",
               .role = "ctx_norm"},
    TensorRule{.pattern = "fuse_weight", .slot = "attention", .role = "ctx_fuse"},
    TensorRule{.pattern = "layers.{layer}.post_attention_layernorm.weight",
               .slot = "ffn",
               .role = "norm"},
    TensorRule{.pattern = "layers.{layer}.mlp.gate_proj.weight", .slot = "ffn", .role = "gate"},
    TensorRule{.pattern = "layers.{layer}.mlp.up_proj.weight", .slot = "ffn", .role = "up"},
    TensorRule{.pattern = "layers.{layer}.mlp.down_proj.weight", .slot = "ffn", .role = "down"},
    TensorRule{.pattern = "norm.weight", .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = "unembed.weight", .slot = "output", .role = "weight", .target = true},
    TensorRule{
        .pattern = "markov_head.markov_w1.weight", .slot = "output", .role = "markov_w1"},
    TensorRule{.pattern = "markov_head.rnn_proj.weight", .slot = "output", .role = "rnn_proj"},
    TensorRule{.pattern = "markov_head.rnn_proj.bias", .slot = "output", .role = "rnn_bias"},
    TensorRule{.pattern = "markov_head.hidden_out.weight",
               .slot = "output",
               .role = "hidden_out",
               .optional = true},
    TensorRule{.pattern = "markov_head.hidden_out.bias",
               .slot = "output",
               .role = "hidden_out_bias",
               .optional = true},
    TensorRule{.pattern = "markov_head.fold_weight",
               .slot = "output",
               .role = "markov_fold_weight",
               .optional = true},
    TensorRule{.pattern = "markov_head.fold_bias",
               .slot = "output",
               .role = "markov_fold_bias",
               .optional = true},
};

constexpr ParamRule InklingDsparkRing() {
  return {.slot = "attention",
          .param = "cells",
          .layer_types = "l",
          .key = "attention.sliding_window",
          .type = ValueType::kInt,
          .transform = Transform::kPlusRoundUp,
          .value = {.integer = kDflash2BlockCells}};
}

constexpr std::array kInklingDsparkParams = {
    FromKey(kStageSlot, "context", kContext, kInt),
    FromKey(kStreamSlot, "width", kWidth, kInt),
    FromKey(kHeadsSlot, "softcap", "llmp.target.softcap", kReal),
    FromKey("embedding", "eps", kEps, kReal),
    Name("embedding", "tap", "features"),
    Int("embedding", "taps", 4),
    Int("embedding", "cells", 0),
    Flag("embedding", "raw_taps", true),
    Flag("embedding", "norm_weight", true),
    Flag("embedding", "mask_embed", true),
    Flag("embedding", "rnn_features", true),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", kEps, kReal),
    FromKey("attention", "heads", kHeads, kInt),
    FromKey("attention", "kv_heads", kKvHeads, kInt),
    FromKey("attention", "key_dim", kKeyDim, kInt),
    FromKey("attention", "value_dim", kKeyDim, kInt),
    FromKey("attention", "scale", kKeyDim, kReal, Transform::kRsqrt),
    FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "l"),
    Int("attention", "window", 0, "g"),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", kKeyDim, kInt),
    FromKey("attention", "rope_base", kRopeBase, kReal),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Name("attention", "cache", "injected"),
    InklingDsparkRing(),
    Int("attention", "cells", 0, "g"),
    Flag("attention", "ctx_proj", true),
    Int("attention", "ctx_taps", 4),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", kEps, kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", kFfn, kInt),
    FromKey("final_norm", "eps", kEps, kReal),
    Flag("output", "gather", true),
    Flag("output", "markov_rnn", true),
    FromTensor("output", "markov_folded", "markov_head.fold_weight"),
    FromKey("output", "rows", "llmp.target.vocab_rows", kInt),
    RequireInt("block_count", 3, false),
    Require("markov_head_type", "rnn_hidden", false),
    ParamRule{.key = "q_bias", .type = kBool, .value = {.flag = false}},
    ParamRule{.key = "o_bias", .type = kBool, .value = {.flag = false}},
};

constexpr std::array kInklingDsparkKeys = {
    KeyAlias{"mtp_config.num_hidden_layers", "block_count"},
    KeyAlias{"mtp_config.max_position_embeddings", kContext},
    KeyAlias{"mtp_config.hidden_size", kWidth},
    KeyAlias{"mtp_config.intermediate_size", kFfn},
    KeyAlias{"mtp_config.rms_norm_eps", kEps},
    KeyAlias{"mtp_config.num_attention_heads", kHeads},
    KeyAlias{"mtp_config.num_key_value_heads", kKvHeads},
    KeyAlias{"mtp_config.head_dim", kKeyDim},
    KeyAlias{"mtp_config.rope_theta", kRopeBase},
    KeyAlias{"mtp_config.sliding_window_size", "attention.sliding_window"},
    KeyAlias{"mtp_config.local_layer_ids", "local_layer_ids"},
    KeyAlias{"mtp_config.block_size", "dspark.block_size"},
    KeyAlias{"mtp_config.target_layer_ids", "target_layers"},
    KeyAlias{"mtp_config.markov_head_type", "markov_head_type"},
    KeyAlias{"mtp_config.q_bias", "q_bias"},
    KeyAlias{"mtp_config.o_bias", "o_bias"},
};

constexpr std::array kInklingDsparkReads = {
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
    ReadRule{.kind = ReadKind::kTap,
             .name = "features_3",
             .point = TapPoint::kPostFinalNorm,
             .layers_key = "target_layers",
             .index = 3,
             .entering = true},
};

constexpr DraftRecipe kInklingDsparkDraft{.shape = DraftRecipe::Shape::kBlock,
                                          .depth_key = "dspark.block_size",
                                          .fill_key = {},
                                          .anchor_row = true,
                                          .target_architecture = "inkling2_loop"};

constexpr std::array<std::int64_t, 2> kInklingDsparkLocalLayers{0, 2};
constexpr std::array kInklingDsparkLists = {
    ListRequirement{.key = "target_layers", .size = 4},
    ListRequirement{
        .key = "local_layer_ids", .size = 2, .exact = kInklingDsparkLocalLayers},
};
constexpr std::array kInklingDsparkRequirements{
    ScalarRequirement{.key = "dspark.block_size", .positive = true},
};
constexpr std::array kInklingDsparkAuxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer eos token id"},
    AuxiliaryNamespace{"text_config.", "target text configuration beside mtp_config"},
    AuxiliaryNamespace{"vision_config.", "vision tower configuration beside mtp_config"},
    AuxiliaryNamespace{"quantization_config.", "target quantization configuration"},
    AuxiliaryNamespace{"quantization.", "target quantization configuration"},
    AuxiliaryNamespace{"mtp_config.torch_dtype", "drafter nominal dtype"},
    AuxiliaryNamespace{"mtp_config.markov_rank", "markov rank, stated by markov_w1/hidden_out",
                       "markov_head.markov_w1.weight", 0},
};
constexpr std::array<std::string_view, 1> kInklingDsparkSourceArchitectures{"inkling2_loop"};

constexpr Mapping kInkling2DsparkMapping{
    .architecture = "inkling2_dspark",
    .source_architectures = kInklingDsparkSourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "lgl",
    .slots = kInklingDsparkSlots,
    .tensors = kInklingDsparkTensors,
    .params = kInklingDsparkParams,
    .role = StageRole::kDrafter,
    .stage = "dspark",
    .reads = kInklingDsparkReads,
    .policies = kDensePolicies,
    .draft = &kInklingDsparkDraft,
    .containers = kDrafterContainers,
    .key_aliases = kInklingDsparkKeys,
    .auxiliary = kInklingDsparkAuxiliary,
    .requirements = kInklingDsparkRequirements,
    .lists = kInklingDsparkLists,
    .extended_components = true,
};

// GGUF dialect of Inkling 2 Mini DSpark (`unsloth/Inkling-2-Mini-GGUF`
// `@ea0c79b2` unfolded `dspark_hidden_out` + shared `dspark_fuse`, and
// `@8078d149` folded `markov_w2` + per-layer `ctx_mix`/`ctx_norm` + own
// `token_embd_norm.weight`).
constexpr std::array kInklingDsparkGgufTensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .target = true},
    TensorRule{.pattern = "token_embd_norm.weight",
               .slot = "embedding",
               .role = "embed_norm",
               .target_fallback = true},
    TensorRule{.pattern = "mask_embd.weight", .slot = "embedding", .role = "mask_embed"},
    TensorRule{.pattern = "dspark_fuse.weight",
               .slot = "embedding",
               .role = "fuse_weight",
               .fallback = "markov_ctx_mix.weight"},
    TensorRule{.pattern = "dspark_norm.weight",
               .slot = "embedding",
               .role = "rnn_norm",
               .fallback = "markov_ctx_norm.weight"},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q"},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k"},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v"},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output"},
    TensorRule{.pattern = "blk.{layer}.attn_q_norm.weight", .slot = "attention", .role = "q_norm"},
    TensorRule{.pattern = "blk.{layer}.attn_k_norm.weight", .slot = "attention", .role = "k_norm"},
    TensorRule{.pattern = "blk.{layer}.attn_k_ctx.weight", .slot = "attention", .role = "k_ctx"},
    TensorRule{.pattern = "blk.{layer}.attn_v_ctx.weight", .slot = "attention", .role = "v_ctx"},
    TensorRule{
        .pattern = "blk.{layer}.attn_k_ctx_norm.weight", .slot = "attention", .role = "k_norm_ctx"},
    TensorRule{.pattern = "blk.{layer}.dflare_norm.weight",
               .slot = "attention",
               .role = "ctx_norm",
               .fallback = "blk.{layer}.ctx_norm.weight"},
    TensorRule{.pattern = "blk.{layer}.ctx_mix.weight",
               .slot = "attention",
               .role = "ctx_fuse",
               .fallback = "dspark_fuse.weight"},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate"},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up"},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down"},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf, .slot = "output", .role = "weight", .target = true},
    TensorRule{.pattern = "markov_w1.weight", .slot = "output", .role = "markov_w1"},
    TensorRule{.pattern = "joint_proj.weight", .slot = "output", .role = "rnn_proj"},
    TensorRule{.pattern = "joint_proj.bias", .slot = "output", .role = "rnn_bias"},
    TensorRule{.pattern = "dspark_hidden_out.weight",
               .slot = "output",
               .role = "hidden_out",
               .optional = true},
    TensorRule{.pattern = "dspark_hidden_out.bias",
               .slot = "output",
               .role = "hidden_out_bias",
               .optional = true},
    TensorRule{.pattern = "markov_w2.weight",
               .slot = "output",
               .role = "markov_fold_weight",
               .optional = true},
    TensorRule{.pattern = "markov_w2.bias",
               .slot = "output",
               .role = "markov_fold_bias",
               .optional = true},
};

constexpr std::array kInklingDsparkGgufParams = {
    FromKey(kStageSlot, "context", kContext, kInt),
    FromKey(kStreamSlot, "width", kWidth, kInt),
    FromKey(kHeadsSlot, "softcap", "final_logit_softcapping", kReal, Transform::kNone, {}, true),
    FromKey(kHeadsSlot, "softcap", "llmp.target.softcap", kReal),
    FromKey("embedding", "eps", kEps, kReal),
    Name("embedding", "tap", "features"),
    Int("embedding", "taps", 4),
    Int("embedding", "cells", 0),
    Flag("embedding", "raw_taps", true),
    Flag("embedding", "norm_weight", true),
    Flag("embedding", "mask_embed", true),
    Flag("embedding", "rnn_features", true),
    FromTensor("embedding", "fuse_normalized", "blk.0.ctx_mix.weight"),
    Flag("embedding", "fuse_normalized", false),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", kEps, kReal),
    FromKey("attention", "heads", kHeads, kInt),
    FromKey("attention", "kv_heads", kKvHeads, kInt),
    FromKey("attention", "key_dim", kKeyDim, kInt),
    FromKey("attention", "value_dim", kValDim, kInt, Transform::kNone, {}, true),
    FromKey("attention", "value_dim", kKeyDim, kInt),
    FromKey("attention", "scale", kKeyDim, kReal, Transform::kRsqrt),
    FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "l"),
    Int("attention", "window", 0, "g"),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", kRopeDims, kInt, Transform::kNone, {}, true),
    FromKey("attention", "rope_dims", kKeyDim, kInt),
    FromKey("attention", "rope_base", kRopeBase, kReal),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Name("attention", "cache", "injected"),
    InklingDsparkRing(),
    Int("attention", "cells", 0, "g"),
    Flag("attention", "ctx_proj", true),
    Int("attention", "ctx_taps", 4),
    FromTensor("attention", "ctx_fuse_normalized", "blk.{layer}.ctx_mix.weight"),
    Flag("attention", "ctx_fuse_normalized", false),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", kEps, kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", kFfn, kInt),
    FromKey("final_norm", "eps", kEps, kReal),
    Flag("output", "gather", true),
    Flag("output", "markov_rnn", true),
    FromTensor("output", "markov_folded", "markov_w2.weight"),
    Flag("output", "markov_folded", false),
    FromKey("output", "rows", "vocab_size_unpadded", kInt, Transform::kNone, {}, true),
    FromKey("output", "rows", "llmp.target.vocab_rows", kInt),
    RequireInt("block_count", 3, false),
    ParamRule{
        .key = "sample_from_anchor", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{
        .key = "has_confidence_head", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{
        .key = "attention.causal", .type = kBool, .value = {.flag = false}, .optional = true},
};

constexpr std::array kInklingDsparkGgufCodes = {
    LayerTypeCode{.value = 1, .type = 'l'},
    LayerTypeCode{.value = 0, .type = 'g'},
};
constexpr std::array kInklingDsparkGgufLists = {
    ListRequirement{.key = "target_layers", .size = 4},
};
constexpr std::array kInklingDsparkGgufRequirements = {
    ScalarRequirement{.key = "block_size", .positive = true},
    ScalarRequirement{.key = "attention.value_length", .equals_key = "attention.key_length"},
};
constexpr auto kInklingDsparkGgufAuxiliary = Concat(
    kGgufAuxiliary,
    std::array{
        AuxiliaryNamespace{"dflash.vocab_size", "padded vocabulary size, stated by markov_w1"},
        AuxiliaryNamespace{"dflash.dspark.markov_rank", "Markov rank, stated by markov_w1"},
        AuxiliaryNamespace{"dflash.has_markov_context",
                           "Markov context mixing flag, stated by markov_ctx_mix"},
    });
constexpr DraftRecipe kInklingDsparkGgufDraft{
    .shape = DraftRecipe::Shape::kBlock,
    .depth_key = "dflash.block_size",
    .fill_key = {},
    .anchor_row = true,
    .target_architecture = "inkling2_loop",
};

constexpr std::array kInklingDsparkGgufAliases = {
    TensorAlias{"markov_ctx_mix.weight", "dspark_fuse.weight"},
    TensorAlias{"markov_ctx_norm.weight", "dspark_norm.weight"},
    TensorAlias{"blk.{layer}.ctx_norm.weight", "blk.{layer}.dflare_norm.weight"},
};

constexpr Mapping kInkling2DsparkGgufMapping{
    .architecture = "inkling2_dspark",
    .source_architectures = kDflash2SourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .key_prefix = "dflash",
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "lg",
    .layer_type_key = "attention.sliding_window_pattern",
    .layer_type_codes = kInklingDsparkGgufCodes,
    .slots = kInklingDsparkSlots,
    .tensors = kInklingDsparkGgufTensors,
    .params = kInklingDsparkGgufParams,
    .role = StageRole::kDrafter,
    .stage = "inkling2_dspark",
    .reads = kInklingDsparkReads,
    .policies = kDensePolicies,
    .draft = &kInklingDsparkGgufDraft,
    .containers = kGgufContainers,
    .tensor_aliases = kInklingDsparkGgufAliases,
    .auxiliary = kInklingDsparkGgufAuxiliary,
    .requirements = kInklingDsparkGgufRequirements,
    .lists = kInklingDsparkGgufLists,
    .extended_components = true,
};

// ---------------------------------------------------------------- lilicorr
//
// LiLiCorr block drafter (nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr,
// native W4A16_NVFP4 safetensors and GGUF Li5_SWA; vLLM's lilicorr.py): 5-layer
// non-causal SWA trunk (window 1024, 32Q/2KV, head_dim 128, QK norms, learned
// per-head attention sinks, dynamic conv taps=2 group=16, SiLU GLU FFN) fed by
// 6 target layer taps projected via fc + hidden_norm, followed by a 2-layer
// LiLiCorr candidate-lattice corrector head (hidden 1024, 8 heads, factor_dim
// 1024, top-K 8, logit_scale 8.0) and greedy walk. Native target_layer_ids
// [1,18,35,51,68,85] are post-layer (entering=false); GGUF dflash.target_layers
// [2,19,36,52,69,86] are entering (entering=true), resolving to the exact same
// 6 target layer outputs on `nemotron_h`.

constexpr std::array kLiLiCorrSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.inject"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr TensorRule LiLiCorrTensor(std::string_view pattern, std::string_view slot,
                                    std::string_view role, bool any_part = false,
                                    bool optional = false) {
  return {.pattern = pattern, .slot = slot, .role = role, .optional = optional, .any_part = any_part};
}

constexpr std::array kLiLiCorrTensors = {
    // Borrowed from target stage (`nemotron_h`): token table (embedding + head) and lm_head.
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .target = true},
    LiLiCorrTensor("fc.weight", "embedding", "fc", true),
    LiLiCorrTensor("enc.output_norm.weight", "embedding", "norm"),
    LiLiCorrTensor(names::kAttnNorm.gguf, "attention", "norm"),
    LiLiCorrTensor(names::kAttnQ.gguf, "attention", "q", true),
    LiLiCorrTensor(names::kAttnK.gguf, "attention", "k", true),
    LiLiCorrTensor(names::kAttnV.gguf, "attention", "v", true),
    LiLiCorrTensor(names::kAttnOutput.gguf, "attention", "output", true),
    LiLiCorrTensor("blk.{layer}.attn_q_norm.weight", "attention", "q_norm"),
    LiLiCorrTensor("blk.{layer}.attn_k_norm.weight", "attention", "k_norm"),
    LiLiCorrTensor("blk.{layer}.attn_sinks.weight", "attention", "sinks"),
    LiLiCorrTensor("blk.{layer}.attn_conv_base", "attention", "conv_base"),
    LiLiCorrTensor("blk.{layer}.attn_conv_proj.weight", "attention", "conv_proj"),
    LiLiCorrTensor(names::kFfnNorm.gguf, "ffn", "norm"),
    LiLiCorrTensor(names::kFfnGate.gguf, "ffn", "gate", true),
    LiLiCorrTensor(names::kFfnUp.gguf, "ffn", "up", true),
    LiLiCorrTensor(names::kFfnDown.gguf, "ffn", "down", true),
    LiLiCorrTensor("blk.{layer}.ffn_conv_base", "ffn", "conv_base"),
    LiLiCorrTensor("blk.{layer}.ffn_conv_proj.weight", "ffn", "conv_proj"),
    LiLiCorrTensor(names::kOutputNorm.gguf, "final_norm", "weight"),
    TensorRule{.pattern = names::kOutput.gguf, .slot = "output", .role = "weight", .target = true},
    TensorRule{.pattern = names::kTokenEmbd.gguf,
               .slot = "output",
               .role = "lilicorr_table",
               .target = true},
    LiLiCorrTensor("lilicorr.token_proj.weight", "output", "lilicorr_token_proj", true),
    LiLiCorrTensor("lilicorr.token_proj.bias", "output", "lilicorr_token_bias"),
    LiLiCorrTensor("lilicorr.pass_hidden_proj.weight", "output", "lilicorr_pass_proj", true),
    LiLiCorrTensor("lilicorr.pass_hidden_proj.bias", "output", "lilicorr_pass_bias"),
    LiLiCorrTensor("lilicorr.feature_norm.weight", "output", "lilicorr_feat_norm_w"),
    LiLiCorrTensor("lilicorr.feature_norm.bias", "output", "lilicorr_feat_norm_b"),
    LiLiCorrTensor("lilicorr.feature_mlp.up_proj.weight", "output", "lilicorr_feat_up_w", true),
    LiLiCorrTensor("lilicorr.feature_mlp.up_proj.bias", "output", "lilicorr_feat_up_b"),
    LiLiCorrTensor("lilicorr.feature_mlp.down_proj.weight", "output", "lilicorr_feat_down_w", true),
    LiLiCorrTensor("lilicorr.feature_mlp.down_proj.bias", "output", "lilicorr_feat_down_b"),
    LiLiCorrTensor("lilicorr.slot_embedding.weight", "output", "lilicorr_slot_emb"),
    LiLiCorrTensor("lilicorr.rank_embedding.weight", "output", "lilicorr_rank_emb"),
    LiLiCorrTensor("lilicorr.relative_slot_bias", "output", "lilicorr_rel_bias", false, true),
    LiLiCorrTensor("lilicorr.same_slot_bias", "output", "lilicorr_same_bias", false, true),
    LiLiCorrTensor("lilicorr.attention_bias.bias", "output", "lilicorr_attn_bias", false, true),
    LiLiCorrTensor("lilicorr.context_proj.weight", "output", "lilicorr_ctx_proj", true),
    LiLiCorrTensor("lilicorr.context_proj.bias", "output", "lilicorr_ctx_bias"),
    LiLiCorrTensor("lilicorr.layers.0.attn_norm.weight", "output", "lilicorr_l0_attn_norm"),
    LiLiCorrTensor("lilicorr.layers.0.attn.in_proj.weight", "output", "lilicorr_l0_in_proj_w", true),
    LiLiCorrTensor("lilicorr.layers.0.attn.in_proj.bias", "output", "lilicorr_l0_in_proj_b"),
    LiLiCorrTensor("lilicorr.layers.0.attn.out_proj.weight", "output", "lilicorr_l0_out_proj_w",
                   true),
    LiLiCorrTensor("lilicorr.layers.0.attn.out_proj.bias", "output", "lilicorr_l0_out_proj_b"),
    LiLiCorrTensor("lilicorr.layers.0.mlp_norm.weight", "output", "lilicorr_l0_mlp_norm"),
    LiLiCorrTensor("lilicorr.layers.0.mlp.up_proj.weight", "output", "lilicorr_l0_mlp_up_w", true),
    LiLiCorrTensor("lilicorr.layers.0.mlp.up_proj.bias", "output", "lilicorr_l0_mlp_up_b"),
    LiLiCorrTensor("lilicorr.layers.0.mlp.down_proj.weight", "output", "lilicorr_l0_mlp_down_w",
                   true),
    LiLiCorrTensor("lilicorr.layers.0.mlp.down_proj.bias", "output", "lilicorr_l0_mlp_down_b"),
    LiLiCorrTensor("lilicorr.layers.1.attn_norm.weight", "output", "lilicorr_l1_attn_norm"),
    LiLiCorrTensor("lilicorr.layers.1.attn.in_proj.weight", "output", "lilicorr_l1_in_proj_w", true),
    LiLiCorrTensor("lilicorr.layers.1.attn.in_proj.bias", "output", "lilicorr_l1_in_proj_b"),
    LiLiCorrTensor("lilicorr.layers.1.attn.out_proj.weight", "output", "lilicorr_l1_out_proj_w",
                   true),
    LiLiCorrTensor("lilicorr.layers.1.attn.out_proj.bias", "output", "lilicorr_l1_out_proj_b"),
    LiLiCorrTensor("lilicorr.layers.1.mlp_norm.weight", "output", "lilicorr_l1_mlp_norm"),
    LiLiCorrTensor("lilicorr.layers.1.mlp.up_proj.weight", "output", "lilicorr_l1_mlp_up_w", true),
    LiLiCorrTensor("lilicorr.layers.1.mlp.up_proj.bias", "output", "lilicorr_l1_mlp_up_b"),
    LiLiCorrTensor("lilicorr.layers.1.mlp.down_proj.weight", "output", "lilicorr_l1_mlp_down_w",
                   true),
    LiLiCorrTensor("lilicorr.layers.1.mlp.down_proj.bias", "output", "lilicorr_l1_mlp_down_b"),
    LiLiCorrTensor("lilicorr.output_norm.weight", "output", "lilicorr_out_norm"),
    LiLiCorrTensor("lilicorr.anchor_norm.weight", "output", "lilicorr_anchor_norm"),
    LiLiCorrTensor("lilicorr.factor_input_proj.weight", "output", "lilicorr_factor_w", true),
    LiLiCorrTensor("lilicorr.factor_input_proj.bias", "output", "lilicorr_factor_b"),
    LiLiCorrTensor("lilicorr.out_head.weight", "output", "lilicorr_out_head_w", true),
    LiLiCorrTensor("lilicorr.out_head.bias", "output", "lilicorr_out_head_b"),
    LiLiCorrTensor("lilicorr.in_head.weight", "output", "lilicorr_in_head_w", true),
    LiLiCorrTensor("lilicorr.in_head.bias", "output", "lilicorr_in_head_b"),
    LiLiCorrTensor("lilicorr.anchor_out_head.weight", "output", "lilicorr_anchor_out_w", true),
    LiLiCorrTensor("lilicorr.anchor_out_head.bias", "output", "lilicorr_anchor_out_b"),
};

constexpr std::array kLiLiCorrBaseParams = {
    FromKey(kStageSlot, "context", kContext, kInt),
    FromKey(kStreamSlot, "width", kWidth, kInt),
    FromKey("embedding", "eps", kEps, kReal),
    Name("embedding", "tap", "features"),
    Int("embedding", "taps", 6),
    Dflash2Ring("embedding"),
    Flag("embedding", "rnn_features", true),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", kEps, kReal),
    FromKey("attention", "heads", kHeads, kInt),
    FromKey("attention", "kv_heads", kKvHeads, kInt),
    FromKey("attention", "key_dim", kKeyDim, kInt),
    FromKey("attention", "value_dim", kValDim, kInt, Transform::kNone, {}, true),
    FromKey("attention", "value_dim", kKeyDim, kInt),
    FromKey("attention", "scale", kKeyDim, kReal, Transform::kRsqrt),
    FromKey("attention", "window", "attention.sliding_window", kInt),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", kKeyDim, kInt),
    FromKey("attention", "rope_base", kRopeBase, kReal),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Flag("attention", "sinks", true),
    Name("attention", "cache", "injected"),
    Dflash2Ring("attention"),
    FromKey("attention", "conv_taps", "conv_kernel_size", kInt),
    FromKey("attention", "conv_group", "conv_group_size", kInt),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", kEps, kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", kFfn, kInt),
    FromKey("ffn", "conv_taps", "conv_kernel_size", kInt),
    FromKey("ffn", "conv_group", "conv_group_size", kInt),
    FromKey("final_norm", "eps", kEps, kReal),
    Flag("output", "gather", true),
    FromKey("output", "lilicorr_topk", "lilicorr_candidate_topk", kInt),
    FromKey("output", "lilicorr_hidden", "lilicorr_hidden_size", kInt),
    FromKey("output", "lilicorr_heads", "lilicorr_num_heads", kInt),
    FromTensorDim("output", "lilicorr_mlp_hidden", "lilicorr.layers.0.mlp.up_proj.bias", 0),
    FromKey("output", "lilicorr_factor_dim", "lilicorr_factor_dim", kInt),
    FromKey("output", "lilicorr_block_size", "dflash.block_size", kInt),
    FromKey("output", "lilicorr_eps", kEps, kReal),
    FromKey("output", "lilicorr_vector_eps", "lilicorr_vector_eps", kReal),
    FromKey("output", "lilicorr_logit_scale", "lilicorr_logit_scale", kReal),
    FromTensor("output", "lilicorr_attn_bias", "lilicorr.attention_bias.bias"),
    Flag("output", "lilicorr_attn_bias", false),
    RequireInt("lilicorr_num_layers", 2, false),
};

constexpr auto kLiLiCorrGgufParams = Concat(
    kLiLiCorrBaseParams,
    std::array{
        ParamRule{.key = "attention.causal", .type = kBool, .value = {.flag = false}},
        RequireInt("selector_rank", 0, true),
        RequireInt("selector_top_k", 0, true),
    });

constexpr std::array kLiLiCorrGgufReads = {
    Dflash2Read("features_0", 0), Dflash2Read("features_1", 1), Dflash2Read("features_2", 2),
    Dflash2Read("features_3", 3), Dflash2Read("features_4", 4), Dflash2Read("features_5", 5),
};

constexpr DraftRecipe kLiLiCorrDraft{
    .shape = DraftRecipe::Shape::kBlock,
    .depth_key = "dflash.block_size",
    .fill_key = "tokenizer.ggml.mask_token_id",
    .anchor_row = true,
    .target_architecture = "nemotron_h",
};

constexpr std::array kLiLiCorrGgufLists = {ListRequirement{.key = "target_layers", .size = 6}};
constexpr std::array kLiLiCorrGgufRequirements{
    ScalarRequirement{.key = "block_size", .positive = true},
    ScalarRequirement{.key = "attention.value_length", .equals_key = "attention.key_length"},
};
constexpr auto kLiLiCorrGgufAuxiliary = Concat(
    kGgufAuxiliary,
    std::array{AuxiliaryNamespace{"lilicorr.mlp_hidden_size",
                                  "corrector MLP width, stated by blk.5.ffn_up.bias",
                                  "lilicorr.layers.0.mlp.up_proj.bias", 0}});

constexpr std::array kLiLiCorrGgufKeys = {
    KeyAlias{"lilicorr.hidden_size", "lilicorr_hidden_size"},
    KeyAlias{"lilicorr.candidate_topk", "lilicorr_candidate_topk"},
    KeyAlias{"lilicorr.num_heads", "lilicorr_num_heads"},
    KeyAlias{"lilicorr.num_layers", "lilicorr_num_layers"},
    KeyAlias{"lilicorr.factor_dim", "lilicorr_factor_dim"},
    KeyAlias{"lilicorr.vector_eps", "lilicorr_vector_eps"},
    KeyAlias{"lilicorr.logit_scale", "lilicorr_logit_scale"},
};

constexpr Mapping kLiLiCorrGgufMapping{
    .architecture = "lilicorr",
    .source_architectures = kDflash2SourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .key_prefix = "dflash",
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "s",
    .layer_type_key = "attention.sliding_window_pattern",
    .layer_type_codes = kDflash2SlidingCodes,
    .slots = kLiLiCorrSlots,
    .tensors = kLiLiCorrTensors,
    .params = kLiLiCorrGgufParams,
    .role = StageRole::kDrafter,
    .stage = "lilicorr",
    .reads = kLiLiCorrGgufReads,
    .policies = kDensePolicies,
    .draft = &kLiLiCorrDraft,
    .containers = kGgufContainers,
    .key_aliases = kLiLiCorrGgufKeys,
    .auxiliary = kLiLiCorrGgufAuxiliary,
    .requirements = kLiLiCorrGgufRequirements,
    .lists = kLiLiCorrGgufLists,
    .extended_components = true,
};

constexpr std::array kLiLiCorrHfAliases = {
    TensorAlias{"hidden_norm.weight", "enc.output_norm.weight"},
    TensorAlias{"norm.weight", names::kOutputNorm.gguf},
    TensorAlias{"layers.{layer}.input_layernorm.weight", names::kAttnNorm.gguf},
    TensorAlias{"layers.{layer}.self_attn.q_proj.weight", names::kAttnQ.gguf},
    TensorAlias{"layers.{layer}.self_attn.k_proj.weight", names::kAttnK.gguf},
    TensorAlias{"layers.{layer}.self_attn.v_proj.weight", names::kAttnV.gguf},
    TensorAlias{"layers.{layer}.self_attn.o_proj.weight", names::kAttnOutput.gguf},
    TensorAlias{"layers.{layer}.self_attn.q_norm.weight", "blk.{layer}.attn_q_norm.weight"},
    TensorAlias{"layers.{layer}.self_attn.k_norm.weight", "blk.{layer}.attn_k_norm.weight"},
    TensorAlias{"layers.{layer}.self_attn.attention_sink_bias", "blk.{layer}.attn_sinks.weight"},
    TensorAlias{"layers.{layer}.attention_conv.base_kernel", "blk.{layer}.attn_conv_base"},
    TensorAlias{"layers.{layer}.attention_conv.kernel_projection.weight",
                "blk.{layer}.attn_conv_proj.weight"},
    TensorAlias{"layers.{layer}.post_attention_layernorm.weight", names::kFfnNorm.gguf},
    TensorAlias{"layers.{layer}.mlp.gate_proj.weight", names::kFfnGate.gguf},
    TensorAlias{"layers.{layer}.mlp.up_proj.weight", names::kFfnUp.gguf},
    TensorAlias{"layers.{layer}.mlp.down_proj.weight", names::kFfnDown.gguf},
    TensorAlias{"layers.{layer}.mlp_conv.base_kernel", "blk.{layer}.ffn_conv_base"},
    TensorAlias{"layers.{layer}.mlp_conv.kernel_projection.weight",
                "blk.{layer}.ffn_conv_proj.weight"},
    TensorAlias{"lilicorr.slot_embedding", "lilicorr.slot_embedding.weight"},
    TensorAlias{"lilicorr.rank_embedding", "lilicorr.rank_embedding.weight"},
    TensorAlias{"lilicorr.layers.0.attn.in_proj_weight", "lilicorr.layers.0.attn.in_proj.weight"},
    TensorAlias{"lilicorr.layers.0.attn.in_proj_bias", "lilicorr.layers.0.attn.in_proj.bias"},
    TensorAlias{"lilicorr.layers.1.attn.in_proj_weight", "lilicorr.layers.1.attn.in_proj.weight"},
    TensorAlias{"lilicorr.layers.1.attn.in_proj_bias", "lilicorr.layers.1.attn.in_proj.bias"},
};

constexpr std::array kLiLiCorrHfKeys = {
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeTheta,
    keys::kSlidingWindow,
    KeyAlias{"dflash_config.swa_window_size", "attention.sliding_window", "sliding_window"},
    keys::kHiddenAct,
    keys::kAttentionBias,
    KeyAlias{"attention_sink_bias", "attention_sink_bias"},
    KeyAlias{"dflash_config.attention_sink_bias", "attention_sink_bias", "attention_sink_bias"},
    KeyAlias{"dflash_config.causal", "attention.causal"},
    KeyAlias{"dflash_config.use_swa", "use_swa"},
    KeyAlias{"use_sliding_window", "use_sliding_window"},
    KeyAlias{"tie_word_embeddings", "tie_word_embeddings"},
    KeyAlias{"layer_types", "layer_types"},
    KeyAlias{"block_size", "dflash.block_size"},
    KeyAlias{"dflash_config.block_size", "dflash.block_size", "block_size"},
    KeyAlias{"dflash_config.mask_token_id", "tokenizer.ggml.mask_token_id"},
    KeyAlias{"dflash_config.conv_kernel_size", "conv_kernel_size"},
    KeyAlias{"dflash_config.conv_group_size", "conv_group_size"},
    KeyAlias{"dflash_config.target_layer_ids", "target_layers"},
    KeyAlias{"dflash_config.projector_type", "lilicorr.projector_type"},
    KeyAlias{"dflash_config.lilicorr_enabled", "lilicorr.enabled"},
    KeyAlias{"dflash_config.lilicorr_candidate_topk", "lilicorr_candidate_topk"},
    KeyAlias{"dflash_config.lilicorr_hidden_size", "lilicorr_hidden_size"},
    KeyAlias{"dflash_config.lilicorr_num_layers", "lilicorr_num_layers"},
    KeyAlias{"dflash_config.lilicorr_num_heads", "lilicorr_num_heads"},
    KeyAlias{"dflash_config.lilicorr_factor_dim", "lilicorr_factor_dim"},
    KeyAlias{"dflash_config.lilicorr_vector_eps", "lilicorr_vector_eps"},
    KeyAlias{"dflash_config.lilicorr_logit_scale", "lilicorr_logit_scale"},
};

constexpr auto kLiLiCorrHfParams = Concat(
    kLiLiCorrBaseParams,
    std::array{
        ParamRule{.key = "attention.causal", .type = kBool, .value = {.flag = false}},
        ParamRule{.key = "attention_sink_bias", .type = kBool, .value = {.flag = true}},
        ParamRule{.key = "use_sliding_window", .type = kBool, .value = {.flag = true}},
        ParamRule{
            .key = "use_swa", .type = kBool, .value = {.flag = true}, .optional = true},
        ParamRule{.key = "tie_word_embeddings", .type = kBool, .value = {.flag = false}},
        ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}},
        Require("hidden_act", "silu", false),
        Require("lilicorr.projector_type", "lilicorr", false),
        ParamRule{.key = "lilicorr.enabled", .type = kBool, .value = {.flag = true}},
    });

constexpr std::array kLiLiCorrHfReads = {
    Dflash2HfRead("features_0", 0), Dflash2HfRead("features_1", 1), Dflash2HfRead("features_2", 2),
    Dflash2HfRead("features_3", 3), Dflash2HfRead("features_4", 4), Dflash2HfRead("features_5", 5),
};

constexpr std::array kLiLiCorrHfLists = {ListRequirement{.key = "target_layers", .size = 6}};
constexpr std::array kLiLiCorrHfRequirements{
    ScalarRequirement{.key = "dflash.block_size", .positive = true},
};
constexpr std::array kLiLiCorrHfAuxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"attention_dropout", "training dropout configuration"},
    AuxiliaryNamespace{"initializer_range", "weight initializer scale"},
    AuxiliaryNamespace{"torch_dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"max_window_layers", "sliding layers, which layer_types states"},
    AuxiliaryNamespace{"num_target_layers",
                       "target layer count (0 in Bolt LiLiCorr; target_layer_ids name taps)"},
    AuxiliaryNamespace{"vocab_size", "target vocabulary size (borrowed table and output head)"},
    AuxiliaryNamespace{"dflash_config.lilicorr_mlp_ratio",
                       "corrector MLP ratio, stated by lilicorr.layers.0.mlp.up_proj.bias"},
    AuxiliaryNamespace{"dflash_config.swa_window_size",
                       "sliding window size, repeated beside top-level sliding_window"},
    AuxiliaryNamespace{"dflash_config.attention_sink_bias",
                       "attention sink flag, repeated beside top-level attention_sink_bias"},
};
constexpr std::array<std::string_view, 1> kLiLiCorrHfNulls{"rope_scaling"};

constexpr Mapping kLiLiCorrHfMapping = [] {
  Mapping m = kLiLiCorrGgufMapping;
  m.source_architectures = kDflash2HfSourceArchitectures;
  m.key_prefix = {};
  m.layer_type_key = "layer_types";
  m.layer_type_codes = kDflash2HfLayerCodes;
  m.params = kLiLiCorrHfParams;
  m.reads = kLiLiCorrHfReads;
  m.containers = kDflash2HfContainers;
  m.tensor_aliases = kLiLiCorrHfAliases;
  m.key_aliases = kLiLiCorrHfKeys;
  m.auxiliary = kLiLiCorrHfAuxiliary;
  m.requirements = kLiLiCorrHfRequirements;
  m.lists = kLiLiCorrHfLists;
  m.null_semantics = kLiLiCorrHfNulls;
  return m;
}();

}  // namespace

const Mapping& Eagle3Mapping() { return kEagle3Mapping; }
const Mapping& Mistral4EagleMapping() { return kMistral4EagleMapping; }
const Mapping& Dflash2GgufMapping() { return kDflash2GgufMapping; }
const Mapping& Dflash2HfMapping() { return kDflash2HfMapping; }
const Mapping& DsparkDenseGgufMapping() { return kDsparkDenseGgufMapping; }
const Mapping& DsparkHfMapping() { return kDsparkHfMapping; }
const Mapping& DsparkPrismGgufMapping() { return kDsparkPrismGgufMapping; }
const Mapping& Inkling2DsparkMapping() { return kInkling2DsparkMapping; }
const Mapping& Inkling2DsparkGgufMapping() { return kInkling2DsparkGgufMapping; }
const Mapping& LiLiCorrHfMapping() { return kLiLiCorrHfMapping; }
const Mapping& LiLiCorrGgufMapping() { return kLiLiCorrGgufMapping; }

}  // namespace llmp::spec::mappings
