// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_VISION_SIGLIP_H_
#define LLMP_SPEC_MAPPINGS_VISION_SIGLIP_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

// GGUF mmproj vision towers (llama.cpp's `clip`), an encoder stage.
const Mapping& VisionClipMapping();

// Native Safetensors encoder components for retrieval.
const Mapping& SiglipMapping();
const Mapping& SiglipTextMapping();
const Mapping& VisionSiglipMapping();
const Mapping& VisionQwen25Mapping();

// Native HF Safetensors / MLX `qwen3vl_merger` vision towers (Qwen4, Qwen3.5;
// `model.visual.*` and `vision_tower.*` without DeepStack).
const Mapping& VisionQwen3VlNativeMapping();

// Trellis-quantized `qwen3vl_merger` vision towers (`model.visual.*` with split
// `q_proj`/`k_proj`/`v_proj` and `.trellis` linear weights).
const Mapping& VisionQwen3VlTrellisMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_VISION_SIGLIP_H_
