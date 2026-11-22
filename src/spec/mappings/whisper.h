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

// Whisper autoregressive decoder stage (`--component decoder`): I32 token IDs
// [1, T, 1, 1] (primary input), encoder hidden states F32 [max_source_positions,
// 1, d_model, 1] (host port 0), and I32 select position [1, 1, 1, 1] (host port
// 1) -> F32 [1, 1, vocab_size, 1] next-token logits via tied embed_tokens.
const Mapping& WhisperDecoderMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_WHISPER_H_
