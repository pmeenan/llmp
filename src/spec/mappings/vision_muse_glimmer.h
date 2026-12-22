// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_VISION_MUSE_GLIMMER_H_
#define LLMP_SPEC_MAPPINGS_VISION_MUSE_GLIMMER_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

// Muse Glimmer 1.5 ViT-G/14 vision + video encoder stage (`vision`) over
// safetensors checkpoints (BF16, QAD NVFP4 with W4A16 fc1 + MXFP8 attn/fc2,
// and Packed INT4 with int4_affine g=32 + int8_symmetric g=32).
const Mapping& VisionMuseGlimmerMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_VISION_MUSE_GLIMMER_H_
