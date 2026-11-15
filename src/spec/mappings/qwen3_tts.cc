// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Qwen3-TTS talker (slice P6a-2b; written from qwen-tts 0.1.1's
// Qwen3TTSTalkerForConditionalGeneration and Qwen3TTSTalkerModel and the
// 12 Hz checkpoints' config.json): a Qwen3 decoder (pre-norm RMS blocks,
// per-head RMS QK norms, NEOX rotation, a SiLU GLU) under the checkpoint's
// `talker.` tensors and `talker_config` keys. Nothing here is per family
// beyond names: the decoder is the shared attention.dense, ffn.glu and
// norm.rms components, its rows embedding.sum's (the codec table's row,
// one row of each of the code predictor's 15 tables, stacked by
// `{expert}`, and the text table's row through the text projection), its
// head head.linear over the codec head.
//
// The rotation is transformers' interleaved M-RoPE with sections 24/20/20;
// upstream's text-only talker gives every axis the same position
// (get_rope_index), so every frequency reads that one position and the
// rotation is NEOX's. The attention component takes the sections and
// rotates a step without media rows as NEOX (attention.cc), which this
// stage never has.
//
// The code predictor's own layers, norm and heads are a second stage's
// (the per-frame inner loop, owed): this stage reads only its tables.

#include "spec/mappings/qwen3_tts.h"

#include <array>
#include <string_view>

#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"

namespace llmp::spec::mappings {
namespace {
using enum ValueType;

// The canonical names of the talker's own tensors (no GGUF has them).
constexpr std::string_view kCodecTable = "codec_embd.weight";
constexpr std::string_view kCodeStack = "codec_embd_stack.weight";
constexpr std::string_view kTextTable = "text_embd.weight";
constexpr std::string_view kTextFc1 = "text_proj.fc1.weight";
constexpr std::string_view kTextFc1Bias = "text_proj.fc1.bias";
constexpr std::string_view kTextFc2 = "text_proj.fc2.weight";
constexpr std::string_view kTextFc2Bias = "text_proj.fc2.bias";
constexpr std::string_view kCodecHead = "codec_output.weight";

constexpr std::array kSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.sum"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kTensors = {
    TensorRule{.pattern = kCodecTable, .slot = "embedding", .role = "table"},
    TensorRule{.pattern = kCodeStack, .slot = "embedding", .role = "stack"},
    TensorRule{.pattern = kTextTable, .slot = "embedding", .role = "text"},
    TensorRule{.pattern = kTextFc1, .slot = "embedding", .role = "fc1"},
    TensorRule{.pattern = kTextFc1Bias, .slot = "embedding", .role = "fc1_bias"},
    TensorRule{.pattern = kTextFc2, .slot = "embedding", .role = "fc2"},
    TensorRule{.pattern = kTextFc2Bias, .slot = "embedding", .role = "fc2_bias"},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q"},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k"},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v"},
    TensorRule{.pattern = names::kAttnQNorm.gguf, .slot = "attention", .role = "q_norm"},
    TensorRule{.pattern = names::kAttnKNorm.gguf, .slot = "attention", .role = "k_norm"},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output"},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate"},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up"},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down"},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = kCodecHead, .slot = "output", .role = "weight"},
};

// The checkpoint's names once `talker.` is stripped: the decoder's are
// transformers' (names.h), the rest the talker's own.
constexpr auto kDecoderAliases =
    Aliases(names::kAttnNorm, names::kAttnQ, names::kAttnK, names::kAttnV, names::kAttnQNorm,
            names::kAttnKNorm, names::kAttnOutput, names::kFfnNorm, names::kFfnGate, names::kFfnUp,
            names::kFfnDown, names::kOutputNorm);
constexpr std::array kOwnAliases{
    TensorAlias{"model.codec_embedding.weight", kCodecTable},
    TensorAlias{"code_predictor.model.codec_embedding.{expert}.weight", kCodeStack},
    TensorAlias{"model.text_embedding.weight", kTextTable},
    TensorAlias{"text_projection.linear_fc1.weight", kTextFc1},
    TensorAlias{"text_projection.linear_fc1.bias", kTextFc1Bias},
    TensorAlias{"text_projection.linear_fc2.weight", kTextFc2},
    TensorAlias{"text_projection.linear_fc2.bias", kTextFc2Bias},
    TensorAlias{"codec_head.weight", kCodecHead},
};
constexpr auto kAliases = Concat(kDecoderAliases, kOwnAliases);

constexpr std::array kParams{
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    // embedding.sum: each table's rows, the stack's count and the text
    // projection's widths, as the tensors state them (in source order: a
    // table's rows, then its width; the stack's count first).
    FromTensorDim("embedding", "table_rows", kCodecTable, 0),
    FromTensorDim("embedding", "stack_rows", kCodeStack, -2),
    FromTensorDim("embedding", "stack", kCodeStack, -3),
    FromTensorDim("embedding", "text_rows", kTextTable, 0),
    FromTensorDim("embedding", "text_width", kTextTable, 1),
    FromTensorDim("embedding", "projection_hidden", kTextFc1, 0),
    Name("embedding", "activation", "silu"),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length", kInt),
    FromKey("attention", "value_dim", "attention.key_length", kInt),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt),
    Int("attention", "window", 0),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "attention.key_length", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    FromKey("attention", "rope_sections", "rope.dimension_sections", kInts),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    // The activation the blocks and the text projection share
    // (Qwen3TTSTalkerResizeMLP reads config.hidden_act), the rotation's
    // type (no scaling) and its interleaving (both orders agree at equal
    // positions, but the key must be what upstream wrote).
    Require("hidden_act", "silu", false),
    Require("rope.scaling.type", "default", true),
    ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{
        .key = "use_sliding_window", .type = kBool, .value = {.flag = false}, .optional = true},
};

constexpr std::array kKeyAliases{
    keys::kHeadDim,
    keys::kHiddenAct,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kContext,
    keys::kHeads,
    keys::kLayerCount,
    keys::kKvHeads,
    keys::kRmsEps,
    keys::kRopeTheta,
    keys::kAttentionBias,
    KeyAlias{"use_sliding_window", "use_sliding_window"},
    KeyAlias{"rope_scaling.mrope_section", "rope.dimension_sections"},
    KeyAlias{"rope_scaling.interleaved", "rope.mrope_interleaved"},
    KeyAlias{"rope_scaling.rope_type", "rope.scaling.type"},
    KeyAlias{"rope_scaling.type", "rope.scaling.type"},
};

constexpr std::array kRequirements{
    ScalarRequirement{.key = "rope.mrope_interleaved", .boolean = true},
};
// Three sections, of half the head's dimensions together.
constexpr std::array kLists{
    ListRequirement{
        .key = "rope.dimension_sections", .size = 3, .sections_of = "attention.key_length"},
};

// Keys this stage does not read, and why.
constexpr std::string_view kControl = "the prompt's control codes (the speech runner's)";
constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"transformers_version", "transformers writer version provenance"},
    AuxiliaryNamespace{"tokenizer_type", "the codec (another component)"},
    AuxiliaryNamespace{"tts_model_size", "the checkpoint's size class"},
    AuxiliaryNamespace{"tts_model_type",
                       "custom_voice, base or voice_design: the prompt's speaker rows"},
    AuxiliaryNamespace{"assistant_token_id", "the prompt's role tokens (the speech runner's)"},
    AuxiliaryNamespace{"im_start_token_id", "the prompt's role tokens (the speech runner's)"},
    AuxiliaryNamespace{"im_end_token_id", "the prompt's role tokens (the speech runner's)"},
    AuxiliaryNamespace{"tts_bos_token_id", "the prompt's text control rows (the speech runner's)"},
    AuxiliaryNamespace{"tts_eos_token_id", "the prompt's text control rows (the speech runner's)"},
    AuxiliaryNamespace{"tts_pad_token_id", "the prompt's text control rows (the speech runner's)"},
    AuxiliaryNamespace{"talker_config.code_predictor_config.",
                       "the code predictor, the inner loop's stage"},
    AuxiliaryNamespace{"talker_config.codec_bos_id", kControl},
    AuxiliaryNamespace{"talker_config.codec_eos_token_id", kControl},
    AuxiliaryNamespace{"talker_config.codec_pad_id", kControl},
    AuxiliaryNamespace{"talker_config.codec_think_id", kControl},
    AuxiliaryNamespace{"talker_config.codec_nothink_id", kControl},
    AuxiliaryNamespace{"talker_config.codec_think_bos_id", kControl},
    AuxiliaryNamespace{"talker_config.codec_think_eos_id", kControl},
    AuxiliaryNamespace{"talker_config.codec_language_id.", "the languages' control codes"},
    AuxiliaryNamespace{"talker_config.spk_id.", "the CustomVoice speakers' codes"},
    AuxiliaryNamespace{"talker_config.spk_is_dialect.", "the CustomVoice speakers' dialects"},
    AuxiliaryNamespace{"talker_config.num_code_groups",
                       "the codebooks a frame: one plus the stacked tables, as they state"},
    AuxiliaryNamespace{"talker_config.position_id_per_seconds",
                       "positions of timed media rows, which the text-only talker has none of"},
    AuxiliaryNamespace{"talker_config.vocab_size", "the codec table's rows, as it states",
                       "talker.model.codec_embedding.weight", 1},
    AuxiliaryNamespace{"talker_config.text_vocab_size", "the text table's rows, as it states",
                       "talker.model.text_embedding.weight", 1},
    AuxiliaryNamespace{"talker_config.text_hidden_size", "the text table's width, as it states",
                       "talker.model.text_embedding.weight", 0},
    AuxiliaryNamespace{"talker_config.attention_dropout", "training dropout configuration"},
    AuxiliaryNamespace{"talker_config.initializer_range", "weight initializer scale"},
    AuxiliaryNamespace{"talker_config.use_cache", "transformers generation cache default"},
    AuxiliaryNamespace{"talker_config.model_type", "the talker's transformers class"},
    AuxiliaryNamespace{"speaker_encoder_config.",
                       "the Base checkpoints' speaker encoder, a component of its own"},
};
// The code predictor's own layers, norm, input projection (the 1.7B
// talkers': their width to the predictor's) and heads, the inner loop's
// stage; and the Base checkpoints' speaker encoder, a component of its own.
constexpr std::array<std::string_view, 5> kIgnoredPrefixes{
    "talker.code_predictor.model.layers.", "talker.code_predictor.model.norm.",
    "talker.code_predictor.small_to_mtp_projection.", "talker.code_predictor.lm_head.",
    "speaker_encoder."};
constexpr std::array<std::string_view, 1> kNulls{"sliding_window"};
constexpr std::array<std::string_view, 1> kContainers{"safetensors"};

constexpr std::array kDialects{
    SourceDialect{.architecture = "qwen3_tts",
                  .container = "safetensors",
                  .tensor_prefix = "talker.",
                  .source_key_prefix = "talker_config.",
                  .parts = kHfMatrixParts,
                  .tensor_aliases = kAliases,
                  .key_aliases = kKeyAliases,
                  .auxiliary = kAuxiliary,
                  .requirements = kRequirements,
                  .semantic = kHfSemantic,
                  .null_semantics = kNulls,
                  .ignored_tensor_prefixes = kIgnoredPrefixes,
                  .lists = kLists},
};

constexpr Mapping kMapping{
    .architecture = "qwen3_tts",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "g",
    .slots = kSlots,
    .tensors = kTensors,
    .params = kParams,
    .containers = kContainers,
    // The rotation's sections are a list parameter.
    .extended_components = true,
    .dialects = kDialects,
};

}  // namespace

const Mapping& Qwen3TtsTalkerMapping() { return kMapping; }

}  // namespace llmp::spec::mappings
