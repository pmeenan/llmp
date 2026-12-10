// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Declarative mappings for drafter architectures that compose onto a target
// (EAGLE-3; DFlash2's GGUF form, llama.cpp's `dflash` architecture with a
// candidate selector). LiLiCorr has none: its math is not implemented, so its
// checkpoints (model_type qwen3, which no mapping accepts) are refused. The
// DFlash2 transformers checkpoint maps to the same canonical drafter.

#ifndef LLMP_SPEC_MAPPINGS_DRAFTERS_H_
#define LLMP_SPEC_MAPPINGS_DRAFTERS_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& Eagle3Mapping();
const Mapping& Dflash2GgufMapping();
const Mapping& Dflash2HfMapping();
const Mapping& DsparkDenseGgufMapping();
const Mapping& DsparkHfMapping();
const Mapping& DsparkPrismGgufMapping();
const Mapping& Inkling2DsparkMapping();
const Mapping& Inkling2DsparkGgufMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_DRAFTERS_H_
