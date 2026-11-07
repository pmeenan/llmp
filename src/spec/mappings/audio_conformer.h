// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A GGUF mmproj's audio tower as an encoder stage (slice P4).

#ifndef LLMP_SPEC_MAPPINGS_AUDIO_CONFORMER_H_
#define LLMP_SPEC_MAPPINGS_AUDIO_CONFORMER_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& AudioClipMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_AUDIO_CONFORMER_H_
