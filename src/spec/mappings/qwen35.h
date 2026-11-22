// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3.5's text mapping (qwen3_5, qwen3_5_text): three Gated DeltaNet
// layers (`attention.gdn`) to a gated full-attention one (`attention.dense`
// with QK norms and an output gate), a routed-expert block (`ffn.moe` with
// a gated shared expert) or a dense one (`ffn.glu`) by the checkpoint's
// expert count, zero-centered norms; from GGUF, safetensors and MLX
// checkpoints (the GGUF converter's folds asserted, the native importer's
// recorded).
#ifndef LLMP_SPEC_MAPPINGS_QWEN35_H_
#define LLMP_SPEC_MAPPINGS_QWEN35_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {
const Mapping& Qwen35Mapping();
// llama.cpp's GGUF conversion of the routed-expert series (arch `qwen35moe`):
// Qwen35Mapping's tables under the `qwen35moe.` keys, its trailing MTP block
// left to the drafter that would read it.
const Mapping& Qwen35MoeGgufMapping();
// The dense series' MTP drafter from llama.cpp's GGUF (`mtp-*.gguf`,
// stage "mtp"): one NextN block after the trunk's layers, composed onto a
// qwen35 target (qwen35.cc).
const Mapping& Qwen35MtpMapping();
// The routed-expert series' MTP drafter from llama.cpp's GGUF (`qwen35moe`,
// stage "mtp", e.g., Ornith's trailing `blk.40`): one NextN MoE block after
// the trunk's layers, composed onto a qwen35moe target (qwen35.cc).
const Mapping& Qwen35MoeMtpMapping();
// llama.cpp's GGUF conversion of a Clef decision model (arch `clef`): its
// Qwen3.5 backbone, by Qwen35Mapping's tables under the `clef.` keys; the
// decision head (`decision.*`, `clef.decision.*`) is not this stage's.
const Mapping& ClefBackboneMapping();
}  // namespace llmp::spec::mappings
#endif  // LLMP_SPEC_MAPPINGS_QWEN35_H_
