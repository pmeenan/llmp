// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_VISION_INKLING_H_
#define LLMP_SPEC_MAPPINGS_VISION_INKLING_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

// Inkling 2 vision encoder + 2x2 spatial-merge GELU MLP projector
// (thinkingmachines/Inkling-2-Mini safetensors checkpoints), an encoder stage (`vision`).
const Mapping& VisionInklingMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_VISION_INKLING_H_
