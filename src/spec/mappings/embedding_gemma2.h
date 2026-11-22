// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Declarative architecture mapping for Google's EmbeddingGemma 2 text encoder
// (transformers EmbeddingGemma2Model / EmbeddingGemma2TextModel,
// model_type "embedding_gemma2" / "embedding_gemma2_text"):
// - 24 bidirectional stateless encoder layers (5:1 sliding:full schedule),
//   sandwich RMSNorm, QK RMSNorm, unweighted V RMSNorm, NeoX RoPE (default
//   base 10000 on sliding layers with head_dim 256 / 2 KV heads / window 512,
//   base 1000000 on full layers with head_dim 512 / 1 KV head), GELU-tanh
//   GLU MLP, projection-only PLE (side.per_layer with projection_only=true),
//   per-layer residual PLE block, per-layer learned scalar, final RMSNorm,
//   and linear embedding projection (512 -> 768).
// - PipelineKind::kEmbedding, StageRole::kTarget.

#ifndef LLMP_SPEC_MAPPINGS_EMBEDDING_GEMMA2_H_
#define LLMP_SPEC_MAPPINGS_EMBEDDING_GEMMA2_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& EmbeddingGemma2Mapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_EMBEDDING_GEMMA2_H_
