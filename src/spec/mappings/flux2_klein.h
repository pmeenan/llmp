// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// FLUX.2-klein-9B pipeline (Flux2KleinPipeline) as a declarative image mapping
// (spec/image_family.h): Qwen3ForCausalLM multi-layer text encoder (layers 9,
// 18, 27), Flux2Transformer2DModel (8 dual-stream + 24 single-stream parallel
// DiT blocks, 4-axis RoPE), and AutoencoderKLFlux2 decoder.
#ifndef LLMP_SPEC_MAPPINGS_FLUX2_KLEIN_H_
#define LLMP_SPEC_MAPPINGS_FLUX2_KLEIN_H_

#include "spec/image_family.h"

namespace llmp::spec::mappings {
const ImageMapping& Flux2KleinMapping();
}  // namespace llmp::spec::mappings
#endif  // LLMP_SPEC_MAPPINGS_FLUX2_KLEIN_H_
