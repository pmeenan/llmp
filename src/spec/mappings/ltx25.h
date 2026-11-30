// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// LTX-2.5 (LTX25Pipeline) declarative 3-component video generation mapping
// (D-107, D-109, D-128):
//   - text_encoder: Gemma 4 12B (48 hybrid sliding/full layers, 49 per-token
//     RMSNorm tapped hidden states + video_aggregate_embed 188160 -> 4096)
//   - transformer: AVTransformer3DModel video stream (8-layer 1D
//     video_embeddings_connector + 48-layer 3D DiT with gated attention,
//     cross-attention AdaLN, and split-half 3D RoPE; distilled 8-step CFG=1)
//   - vae: CausalVideoAutoencoder (3D Conv VAE decoder with PerChannelRMSNorm,
//     3D depth-to-space upsampling, and 4x4 spatial unpatchify)

#ifndef LLMP_SPEC_MAPPINGS_LTX25_H_
#define LLMP_SPEC_MAPPINGS_LTX25_H_

#include "spec/image_family.h"

namespace llmp::spec::mappings {

const ImageMapping& Ltx25Mapping();

// Sub-recipes for runtime staged execution of LTX-2.5's transformer and VAE
// artifacts: connector (1x), denoiser (8x Euler), VAE encoder (I2V), VAE decoder.
const StageRecipe& Ltx25ConnectorRecipe();
const StageRecipe& Ltx25DenoiserRecipe();
const StageRecipe& Ltx25VaeEncoderRecipe();
const StageRecipe& Ltx25VaeDecoderRecipe();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_LTX25_H_
