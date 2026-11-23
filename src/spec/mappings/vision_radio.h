// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_VISION_RADIO_H_
#define LLMP_SPEC_MAPPINGS_VISION_RADIO_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

// C-RADIO vision encoder + pixel-shuffle MLP projector (e.g. NemotronH Omni /
// Nemotron 3.5 Super VL safetensors checkpoints), an encoder stage (`vision`).
const Mapping& VisionRadioMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_VISION_RADIO_H_
