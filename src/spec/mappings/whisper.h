// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_WHISPER_H_
#define LLMP_SPEC_MAPPINGS_WHISPER_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

// Whisper audio encoder stage (`--component encoder`): 128-mel log-mel input
// (audio.input, style "whisper"), two 1-D convolutions with GELU, learned/
// sinusoidal position embeddings, N pre-LN transformer encoder blocks, final
// LayerNorm -> F32 [max_source_positions, 1, d_model, 1].
const Mapping& WhisperEncoderMapping();

// Whisper cross-attention KV precomputation stage (`--component cross_kv`):
// encoder hidden states F32 [max_source_positions, 1, d_model, 1] -> packed
// per-layer cross-attention K/V F32 [max_source_positions, 1,
// 2 * d_model * decoder_layers, 1], computed once per audio window.
const Mapping& WhisperCrossKvMapping();

// Whisper KV-cached autoregressive decoder stage (`--component decoder`):
// I32 token IDs [1, T, 1, 1] (primary input), host port 0 = I32 [T, L, 1, 1]
// per-layer write positions, host port 1 = F32 [max_target_positions, T, 1, 1]
// causal self-attention mask, host port 2 = precomputed cross-KV, host port 3
// = persistent self-KV cache -> exports (logits [T, 1, vocab_size, 1],
// updated self-KV cache).
const Mapping& WhisperDecoderMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_WHISPER_H_
