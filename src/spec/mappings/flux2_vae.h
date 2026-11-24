// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// AutoencoderKLFlux2 decoder mapping (spec/mapping.h + stage_recipe.h):
// weight-backed BatchNorm denormalization, 2x2 unpatchify, post_quant_conv,
// mid_block (2 ResNet blocks + 1 single-head attention block), 4 up_blocks
// with GroupNorm(32) + SiLU + nearest-2x upsamplers, and RGB conv_out.
#ifndef LLMP_SPEC_MAPPINGS_FLUX2_VAE_H_
#define LLMP_SPEC_MAPPINGS_FLUX2_VAE_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {
const Mapping& Flux2VaeMapping();
const Mapping& Ideogram4VaeMapping();
}  // namespace llmp::spec::mappings
#endif  // LLMP_SPEC_MAPPINGS_FLUX2_VAE_H_
