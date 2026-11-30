// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3-Omni AuT audio encoder (`thinker.audio_tower.*`, used by Clef-Omni)
// as a declarative encoder stage over shared components.

#ifndef LLMP_SPEC_MAPPINGS_AUDIO_QWEN_OMNI_H_
#define LLMP_SPEC_MAPPINGS_AUDIO_QWEN_OMNI_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& AudioQwenOmniMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_AUDIO_QWEN_OMNI_H_
