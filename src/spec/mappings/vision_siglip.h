// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_VISION_SIGLIP_H_
#define LLMP_SPEC_MAPPINGS_VISION_SIGLIP_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

// GGUF mmproj vision towers (llama.cpp's `clip`), an encoder stage.
const Mapping& VisionClipMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_VISION_SIGLIP_H_
