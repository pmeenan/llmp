// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/pipelines.h"

#include <array>
#include <span>
#include <string_view>

#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"

namespace llmp::spec::mappings {
namespace {

using enum ValueType;

constexpr TensorRule Plain(std::string_view pattern, std::string_view slot, std::string_view role,
                           std::string_view layer_types = {}) {
  return {.pattern = pattern, .slot = slot, .role = role, .layer_types = layer_types};
}

// --------------------------------------------------------- qwen3_embedding

constexpr std::array kEmbeddingSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.embedding"},
};

constexpr std::array kEmbeddingTensors = {
    Plain(names::kTokenEmbd.gguf, "embedding", "table"),
    Plain(names::kAttnNorm.gguf, "attention", "norm"),
    Plain(names::kAttnQ.gguf, "attention", "q"),
    Plain(names::kAttnK.gguf, "attention", "k"),
    Plain(names::kAttnV.gguf, "attention", "v"),
    Plain(names::kAttnQNorm.gguf, "attention", "q_norm"),
    Plain(names::kAttnKNorm.gguf, "attention", "k_norm"),
    Plain(names::kAttnOutput.gguf, "attention", "output"),
    Plain(names::kFfnNorm.gguf, "ffn", "norm"),
    Plain(names::kFfnGate.gguf, "ffn", "gate"),
    Plain(names::kFfnUp.gguf, "ffn", "up"),
    Plain(names::kFfnDown.gguf, "ffn", "down"),
    Plain(names::kOutputNorm.gguf, "final_norm", "weight"),
};

constexpr std::array kEmbeddingParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Real("embedding", "scale", 1.0),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length", kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt),
    Int("attention", "window", 0),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "attention.key_length", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("output", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("output", "dimensions", "embedding.dimensions", kInt, Transform::kNone, {}, true),
    Int("output", "dimensions", 0),
    Flag("output", "normalize", true),
};

constexpr std::array<std::string_view, 1> kEmbeddingSourceArchs{"qwen3_embed"};

constexpr Mapping kQwen3EmbeddingMapping{
    .architecture = "qwen3_embedding",
    .source_architectures = kEmbeddingSourceArchs,
    .version = 1,
    .pipeline = PipelineKind::kEmbedding,
    .layer_count_key = "block_count",
    .layer_types = "a",
    .slots = kEmbeddingSlots,
    .tensors = kEmbeddingTensors,
    .params = kEmbeddingParams,
    .containers = kGgufContainers,
    .auxiliary = kGgufAuxiliary,
};

// -------------------------------------------------------------------- clef

constexpr std::array kClefSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.decision"},
};

constexpr std::array kClefTensors = {
    Plain(names::kTokenEmbd.gguf, "embedding", "table"),
    Plain(names::kAttnNorm.gguf, "attention", "norm"),
    Plain(names::kAttnQ.gguf, "attention", "q"),
    Plain(names::kAttnK.gguf, "attention", "k"),
    Plain(names::kAttnV.gguf, "attention", "v"),
    Plain(names::kAttnOutput.gguf, "attention", "output"),
    Plain(names::kFfnNorm.gguf, "ffn", "norm"),
    Plain(names::kFfnGate.gguf, "ffn", "gate"),
    Plain(names::kFfnUp.gguf, "ffn", "up"),
    Plain(names::kFfnDown.gguf, "ffn", "down"),
    Plain(names::kOutputNorm.gguf, "final_norm", "weight"),
    Plain("decision_criteria.weight", "output", "criteria"),
    Plain(names::kOutput.gguf, "output", "weight"),
};

constexpr std::array kClefParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Real("embedding", "scale", 1.0),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length", kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt),
    Int("attention", "window", 0),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "attention.key_length", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_scale", 1.0),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("output", "criteria", "decision.criteria_count", kInt),
    FromKey("output", "options", "decision.option_count", kInt),
};

constexpr std::array<std::string_view, 1> kClefSourceArchs{"systemone"};

constexpr Mapping kClefMapping{
    .architecture = "clef",
    .source_architectures = kClefSourceArchs,
    .version = 1,
    .pipeline = PipelineKind::kDecision,
    .layer_count_key = "block_count",
    .layer_types = "a",
    .slots = kClefSlots,
    .tensors = kClefTensors,
    .params = kClefParams,
    .containers = kGgufContainers,
    .auxiliary = kGgufAuxiliary,
};

// --------------------------------------------------------------- qwen3_tts

constexpr std::array kTtsSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "audio_encoder", .site = Site::kLayer, .kind = "encoder.audio"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "codec", .site = Site::kLayer, .kind = "codec.speech"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kTtsTensors = {
    Plain(names::kTokenEmbd.gguf, "embedding", "table"),
    Plain("blk.{layer}.audio_norm.weight", "audio_encoder", "norm"),
    Plain("blk.{layer}.audio_up.weight", "audio_encoder", "up"),
    Plain("blk.{layer}.audio_down.weight", "audio_encoder", "down"),
    Plain(names::kAttnNorm.gguf, "attention", "norm"),
    Plain(names::kAttnQ.gguf, "attention", "q"),
    Plain(names::kAttnK.gguf, "attention", "k"),
    Plain(names::kAttnV.gguf, "attention", "v"),
    Plain(names::kAttnOutput.gguf, "attention", "output"),
    Plain(names::kFfnNorm.gguf, "ffn", "norm"),
    Plain(names::kFfnGate.gguf, "ffn", "gate"),
    Plain(names::kFfnUp.gguf, "ffn", "up"),
    Plain(names::kFfnDown.gguf, "ffn", "down"),
    Plain("blk.{layer}.codec_norm.weight", "codec", "norm"),
    Plain("blk.{layer}.codec_down.weight", "codec", "down"),
    Plain("blk.{layer}.codec_up.weight", "codec", "up"),
    Plain(names::kOutputNorm.gguf, "final_norm", "weight"),
    Plain(names::kOutput.gguf, "output", "weight"),
};

constexpr std::array kTtsParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Real("embedding", "scale", 1.0),
    FromKey("audio_encoder", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("audio_encoder", "hidden", "audio.hidden_length", kInt),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length", kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt),
    Int("attention", "window", 0),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "attention.key_length", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_scale", 1.0),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    FromKey("codec", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("codec", "codebooks", "codec.codebook_count", kInt),
    FromKey("codec", "codebook_dim", "codec.codebook_dim", kInt),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
};

constexpr std::array<std::string_view, 1> kTtsSourceArchs{"qwen3_speech"};

constexpr Mapping kQwen3TtsMapping{
    .architecture = "qwen3_tts",
    .source_architectures = kTtsSourceArchs,
    .version = 1,
    .pipeline = PipelineKind::kSpeech,
    .layer_count_key = "block_count",
    .layer_types = "a",
    .slots = kTtsSlots,
    .tensors = kTtsTensors,
    .params = kTtsParams,
    .containers = kGgufContainers,
    .auxiliary = kGgufAuxiliary,
    .extended_components = true,
};

// -------------------------------------------------------------------- ltx2

constexpr std::array kLtx2Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "vision_encoder", .site = Site::kLayer, .kind = "encoder.vision"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "diffusion", .site = Site::kLayer, .kind = "diffusion.video"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kLtx2Tensors = {
    Plain(names::kTokenEmbd.gguf, "embedding", "table"),
    Plain("blk.{layer}.vision_norm.weight", "vision_encoder", "norm"),
    Plain("blk.{layer}.vision_up.weight", "vision_encoder", "up"),
    Plain("blk.{layer}.vision_down.weight", "vision_encoder", "down"),
    Plain(names::kAttnNorm.gguf, "attention", "norm"),
    Plain(names::kAttnQ.gguf, "attention", "q"),
    Plain(names::kAttnK.gguf, "attention", "k"),
    Plain(names::kAttnV.gguf, "attention", "v"),
    Plain(names::kAttnOutput.gguf, "attention", "output"),
    Plain("blk.{layer}.video_norm.weight", "diffusion", "norm"),
    Plain("blk.{layer}.video_gate.weight", "diffusion", "gate"),
    Plain("blk.{layer}.video_up.weight", "diffusion", "up"),
    Plain("blk.{layer}.video_down.weight", "diffusion", "down"),
    Plain(names::kOutputNorm.gguf, "final_norm", "weight"),
    Plain(names::kOutput.gguf, "output", "weight"),
};

constexpr std::array kLtx2Params = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Real("embedding", "scale", 1.0),
    FromKey("vision_encoder", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("vision_encoder", "hidden", "vision.hidden_length", kInt),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length", kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt),
    Int("attention", "window", 0),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "attention.key_length", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_scale", 1.0),
    FromKey("diffusion", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("diffusion", "hidden", "feed_forward_length", kInt),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
};

constexpr std::array<std::string_view, 1> kLtx2SourceArchs{"ltx_video"};

constexpr Mapping kLtx2VideoMapping{
    .architecture = "ltx2",
    .source_architectures = kLtx2SourceArchs,
    .version = 1,
    .pipeline = PipelineKind::kVideo,
    .layer_count_key = "block_count",
    .layer_types = "a",
    .slots = kLtx2Slots,
    .tensors = kLtx2Tensors,
    .params = kLtx2Params,
    .containers = kGgufContainers,
    .auxiliary = kGgufAuxiliary,
    .extended_components = true,
};

// ------------------------------------------------------------------ eagle3

constexpr std::array kEagle3Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.projected"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kEagle3Tensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .target = true},
    Plain("fc.weight", "embedding", "projection"),
    Plain(names::kAttnNorm.gguf, "attention", "norm"),
    Plain(names::kAttnQ.gguf, "attention", "q"),
    Plain(names::kAttnK.gguf, "attention", "k"),
    Plain(names::kAttnV.gguf, "attention", "v"),
    Plain(names::kAttnOutput.gguf, "attention", "output"),
    Plain(names::kFfnNorm.gguf, "ffn", "norm"),
    Plain(names::kFfnGate.gguf, "ffn", "gate"),
    Plain(names::kFfnUp.gguf, "ffn", "up"),
    Plain(names::kFfnDown.gguf, "ffn", "down"),
    Plain(names::kOutputNorm.gguf, "final_norm", "weight"),
    TensorRule{.pattern = names::kOutput.gguf, .slot = "output", .role = "weight", .target = true},
    Plain("fc_out.weight", "output", "projection"),
};

constexpr std::array kEagle3Params = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Real("embedding", "scale", 1.0),
    FromKey("embedding", "feature", "embedding_length", kInt),
    Name("embedding", "tap", "features"),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length", kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt),
    Int("attention", "window", 0),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "attention.key_length", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_scale", 1.0),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Flag("output", "gather", false),
    FromKey("output", "features", "embedding_length", kInt),
};

constexpr std::array kEagle3Reads = {
    ReadRule{.kind = ReadKind::kTap, .name = "features", .point = TapPoint::kPostFinalNorm},
};

constexpr DraftRecipe kEagle3Draft{
    .shape = DraftRecipe::Shape::kMtp, .target_architecture = "llama"};

constexpr Mapping kEagle3DrafterMapping{
    .architecture = "eagle3",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "a",
    .slots = kEagle3Slots,
    .tensors = kEagle3Tensors,
    .params = kEagle3Params,
    .role = StageRole::kDrafter,
    .stage = "eagle3",
    .reads = kEagle3Reads,
    .draft = &kEagle3Draft,
    .containers = kGgufContainers,
    .auxiliary = kGgufAuxiliary,
};

// --------------------------------------------------------- dflash2/lilicorr

constexpr std::int64_t kBlockDrafterRing = 256;

constexpr std::array kBlockDrafterSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.inject"},
    SlotRule{.slot = "streams", .site = Site::kMixing, .kind = "residual.hc"},
    SlotRule{.slot = "attn_mix", .site = Site::kLayer, .kind = "hc.mix"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.mqa"},
    SlotRule{.slot = "attn_combine", .site = Site::kLayer, .kind = "hc.combine"},
    SlotRule{.slot = "ffn_mix", .site = Site::kLayer, .kind = "hc.mix"},
    SlotRule{.slot = "moe", .site = Site::kLayer, .kind = "ffn.moe"},
    SlotRule{.slot = "ffn_combine", .site = Site::kLayer, .kind = "hc.combine"},
    SlotRule{.slot = "output_mix", .site = Site::kFinalNorm, .kind = "hc.mix"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kDflash2Tensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .target = true},
    Plain("fc.weight", "embedding", "fc"),
    Plain("enc.output_norm.weight", "embedding", "norm"),
    Plain("blk.{layer}.hc_attn_norm.weight", "attn_mix", "norm"),
    Plain("blk.{layer}.hc_attn_down.weight", "attn_mix", "down"),
    Plain("blk.{layer}.hc_attn_up.weight", "attn_mix", "up"),
    Plain("blk.{layer}.hc_attn_inject.weight", "attn_combine", "inject"),
    Plain("blk.{layer}.hc_ffn_norm.weight", "ffn_mix", "norm"),
    Plain("blk.{layer}.hc_ffn_down.weight", "ffn_mix", "down"),
    Plain("blk.{layer}.hc_ffn_up.weight", "ffn_mix", "up"),
    Plain("blk.{layer}.hc_ffn_inject.weight", "ffn_combine", "inject"),
    Plain("blk.{layer}.attn_q_a.weight", "attention", "q_a"),
    Plain("blk.{layer}.attn_q_a_norm.weight", "attention", "q_a_norm"),
    Plain("blk.{layer}.attn_q_b.weight", "attention", "q_b"),
    Plain("blk.{layer}.attn_kv.weight", "attention", "kv"),
    Plain("blk.{layer}.attn_kv_norm.weight", "attention", "kv_norm"),
    Plain("blk.{layer}.attn_sinks.weight", "attention", "sinks"),
    Plain("blk.{layer}.attn_output_a.weight", "attention", "out_a"),
    Plain("blk.{layer}.attn_output_b.weight", "attention", "out_b"),
    Plain(names::kFfnGateInp.gguf, "moe", "router"),
    Plain("blk.{layer}.exp_probs_b.bias", "moe", "router_bias"),
    Plain(names::kFfnGateShexp.gguf, "moe", "gate"),
    Plain(names::kFfnUpShexp.gguf, "moe", "up"),
    Plain(names::kFfnDownShexp.gguf, "moe", "down"),
    TensorRule{
        .pattern = names::kFfnGateExps.gguf, .slot = "moe", .role = "gate_experts", .experts = true},
    TensorRule{
        .pattern = names::kFfnUpExps.gguf, .slot = "moe", .role = "up_experts", .experts = true},
    TensorRule{
        .pattern = names::kFfnDownExps.gguf, .slot = "moe", .role = "down_experts", .experts = true},
    Plain("output_hc_norm.weight", "output_mix", "norm"),
    Plain("output_hc_down.weight", "output_mix", "down"),
    Plain("output_hc_up.weight", "output_mix", "up"),
    TensorRule{.pattern = names::kOutput.gguf, .slot = "output", .role = "weight", .target = true},
    Plain("markov_w1.weight", "output", "markov_w1"),
    Plain("markov_w2.weight", "output", "markov_w2"),
};

constexpr auto kLiliCorrTensors = Concat(
    kDflash2Tensors, std::array{Plain("conf_proj.weight", "output", "conf_proj")});

constexpr std::array kDflash2Params = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    FromKey(kStreamSlot, "streams", "hyper_connection.count", kInt),
    Name("streams", "mix", "sigmoid"),
    FromKey("embedding", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("embedding", "tap", "features"),
    Int("embedding", "taps", 1),
    Int("embedding", "cells", kBlockDrafterRing),
    FromKey("attn_mix", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attn_mix", "rank", "hyper_connection.low_rank", kInt),
    Flag("attn_mix", "inject", true),
    FromKey("ffn_mix", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("ffn_mix", "rank", "hyper_connection.low_rank", kInt),
    Flag("ffn_mix", "inject", true),
    FromKey("output_mix", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("output_mix", "rank", "hyper_connection.low_rank", kInt),
    Flag("output_mix", "inject", false),
    Flag("output_mix", "gather", false),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "head_dim", "attention.key_length", kInt),
    FromKey("attention", "q_rank", "attention.q_lora_rank", kInt),
    FromKey("attention", "o_rank", "attention.out_lora_rank", kInt),
    FromKey("attention", "o_groups", "attention.out_lora_groups", kInt),
    FromKey("attention", "window", "attention.sliding_window", kInt),
    FromKey("attention", "rope_dims", "rope.dimension_count", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Name("attention", "cache", "injected"),
    Int("attention", "cells", kBlockDrafterRing),
    Name("moe", "placement", "none"),
    FromKey("moe", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe", "activation", "silu"),
    FromKey("moe", "hidden", "expert_shared_feed_forward_length", kInt),
    FromKey("moe", "experts", "expert_count", kInt),
    FromKey("moe", "used", "expert_used_count", kInt),
    FromKey("moe", "expert_hidden", "expert_feed_forward_length", kInt),
    Name("moe", "router", "sqrt_softplus"),
    Name("moe", "router_input", "stream"),
    Flag("moe", "normalize", false),
    Flag("output", "gather", false),
    Flag("output", "markov", true),
};

constexpr auto kLiliCorrParams = Concat(
    kDflash2Params, std::array{Flag("output", "confidence", true)});

constexpr std::array kBlockDrafterReads = {
    ReadRule{.kind = ReadKind::kTap, .name = "features_0", .point = TapPoint::kStreamMean},
};

constexpr DraftRecipe kDflash2Draft{.shape = DraftRecipe::Shape::kBlock,
                                    .depth_key = "dflash2.block_size",
                                    .fill_key = "tokenizer.ggml.mask_token_id",
                                    .target_architecture = "deepseek4"};

constexpr DraftRecipe kLiliCorrDraft{.shape = DraftRecipe::Shape::kBlock,
                                     .depth_key = "lilicorr.block_size",
                                     .fill_key = "tokenizer.ggml.mask_token_id",
                                     .target_architecture = "deepseek4"};

constexpr std::array kBlockDrafterRequirements{
    ScalarRequirement{.key = "block_size", .positive = true}};

constexpr Mapping kDflash2DrafterMapping{
    .architecture = "dflash2",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "w",
    .slots = kBlockDrafterSlots,
    .tensors = kDflash2Tensors,
    .params = kDflash2Params,
    .role = StageRole::kDrafter,
    .stage = "dflash2",
    .reads = kBlockDrafterReads,
    .draft = &kDflash2Draft,
    .containers = kGgufContainers,
    .auxiliary = kGgufAuxiliary,
    .requirements = kBlockDrafterRequirements,
    .extended_components = true,
};

constexpr Mapping kLiliCorrDrafterMapping{
    .architecture = "lilicorr",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "w",
    .slots = kBlockDrafterSlots,
    .tensors = kLiliCorrTensors,
    .params = kLiliCorrParams,
    .role = StageRole::kDrafter,
    .stage = "lilicorr",
    .reads = kBlockDrafterReads,
    .draft = &kLiliCorrDraft,
    .containers = kGgufContainers,
    .auxiliary = kGgufAuxiliary,
    .requirements = kBlockDrafterRequirements,
    .extended_components = true,
};

}  // namespace

const Mapping& Qwen3EmbeddingMapping() { return kQwen3EmbeddingMapping; }
const Mapping& ClefMapping() { return kClefMapping; }
const Mapping& Qwen3TtsMapping() { return kQwen3TtsMapping; }
const Mapping& Ltx2VideoMapping() { return kLtx2VideoMapping; }
const Mapping& Eagle3DrafterMapping() { return kEagle3DrafterMapping; }
const Mapping& Dflash2DrafterMapping() { return kDflash2DrafterMapping; }
const Mapping& LiliCorrDrafterMapping() { return kLiliCorrDrafterMapping; }

}  // namespace llmp::spec::mappings
