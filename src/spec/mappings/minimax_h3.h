// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// MiniMax-H3 text/image-to-video pipeline mapping (M3.5 slice P8;
// MiniMaxAI/MiniMax-H3@42ed227ee7df40d41602854ae760620d6eb651fe):
//   - text_encoder: Qwen3-VL-32B (50 active layers, hidden_states[50])
//   - transformer:  MiniMaxH3Transformer3DModel (2 token refiner + 50 single-
//                   stream AdaLN blocks, 56 heads x 128 dim, hidden 5376,
//                   3-axis partial MM-RoPE 96/128, joint video+audio sequence)
//   - vae:          AutoencoderKLMiniMaxH3 (36-layer ViT3D decoder, 32 heads x
//                   64 dim, 4 register + 1 zero CLS suffix tokens, 3-axis
//                   partial RoPE 48/64, 16x spatial x 4x temporal patch)

#ifndef LLMP_SPEC_MAPPINGS_MINIMAX_H3_H_
#define LLMP_SPEC_MAPPINGS_MINIMAX_H3_H_

#include "spec/image_family.h"
#include "spec/mapping.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {

const ImageMapping& MiniMaxH3Mapping();
const StageRecipe& MiniMaxH3VaeEncoderRecipe();
const Mapping& MiniMaxH3VaeEncoderMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_MINIMAX_H3_H_
