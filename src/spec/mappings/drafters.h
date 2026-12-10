// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Declarative mappings for drafter architectures that compose onto a target
// (EAGLE-3, Mistral-4 MLA EAGLE, DFlash2 GGUF/HF, Inkling 2 DSpark, and
// LiLiCorr native/GGUF).

#ifndef LLMP_SPEC_MAPPINGS_DRAFTERS_H_
#define LLMP_SPEC_MAPPINGS_DRAFTERS_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& Eagle3Mapping();
const Mapping& Mistral4EagleMapping();
const Mapping& Dflash2GgufMapping();
const Mapping& Dflash2HfMapping();
const Mapping& DsparkDenseGgufMapping();
const Mapping& DsparkHfMapping();
const Mapping& DsparkPrismGgufMapping();
const Mapping& Inkling2DsparkMapping();
const Mapping& Inkling2DsparkGgufMapping();
const Mapping& LiLiCorrHfMapping();
const Mapping& LiLiCorrGgufMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_DRAFTERS_H_
