// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Ming-Image-0.1-Design pipeline mapping (M3.5 P7b-Ming; D-107, D-109, D-113):
// five-component declarative diffusers pipeline (connector, mllm, mlp,
// transformer, vae) with dual conditioning (directvlm multi-layer concat +
// Qwen2 non-causal connector over 256 learnable query tokens), BailingMM2 MoE
// MLLM (dual router + group-limited sigmoid top-k + video_rope), Lumina-2
// DiffusionTransformer (2x2 patchified flow matching with alignment zero
// padding), and AutoencoderKLQwenImage 4-channel RGBA decoder.

#ifndef LLMP_SPEC_MAPPINGS_MING_IMAGE_H_
#define LLMP_SPEC_MAPPINGS_MING_IMAGE_H_

#include "spec/image_family.h"

namespace llmp::spec::mappings {

const ImageMapping& MingImageMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_MING_IMAGE_H_
