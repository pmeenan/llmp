// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3-Omni DeepStack vision encoder mapping (thinker.visual.* in
// qwen3_omni_moe safetensors checkpoints, e.g. Cloudflare/clef-omni):
// dynamic resolution ViT + 3 DeepStack mergers (merger_list.0..2) + main
// merger, exported as one channel-concatenated spatial tensor
// [w_m, h_m, 4 * out_hidden_size, 1] with image.input deepstack_layers=[0,1,2].

#ifndef LLMP_SPEC_MAPPINGS_VISION_QWEN_OMNI_H_
#define LLMP_SPEC_MAPPINGS_VISION_QWEN_OMNI_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& VisionQwenOmniMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_VISION_QWEN_OMNI_H_
