// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Inkling 2's looped text model (thinkingmachines/Inkling-2-Mini, config
// model_type inkling2_loop; D-141): its ModelOpt safetensors checkpoint's
// `model.llm.` tensors and its GGUF checkpoints (`inkling2_loop` and
// `inkling2`) as the shared components (spec/mappings/inkling.cc).

#ifndef LLMP_SPEC_MAPPINGS_INKLING_H_
#define LLMP_SPEC_MAPPINGS_INKLING_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& InklingMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_INKLING_H_
