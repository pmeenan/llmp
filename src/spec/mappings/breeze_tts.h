// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_BREEZE_TTS_H_
#define LLMP_SPEC_MAPPINGS_BREEZE_TTS_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

// Breeze-TTS-2 backbone (Qwen3ForCausalLM adapter, Stage 0 token stage):
// 28 Qwen3 decoder layers with tied 16-codebook audio embedding table
// (`depth_decoder.model.embed_tokens.weight`) and `lm_head.weight` ([2052, 2048]).
const Mapping& BreezeTtsBackboneMapping();

// Breeze-TTS-2 depth decoder (`--component predictor`, Stage 1 typed stage):
// 12-layer Llama-style autoregressive depth decoder with Llama-3 RoPE scaling
// and 3-D `codebooks_head.weight` ([15, 1024, 2051]), unrolled into one graph
// per frame choosing codebooks 1..15 in [0, 2047] on-device.
const Mapping& BreezeTtsPredictorMapping();

// Breeze-TTS-2 text encoder (`--component text_encoder`, Stage 3 typed stage):
// 26-layer bidirectional T5Gemma2 text encoder (5:1 sliding:full attention,
// zero-centered RMSNorm with per-head QK norm, linear RoPE on full layers,
// GELU-tanh GLU FFN) plus `text_encoder_proj.weight` ([2048, 1152]).
const Mapping& BreezeTtsTextEncoderMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_BREEZE_TTS_H_
