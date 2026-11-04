// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Declarative mappings for drafter architectures that compose onto a target
// (EAGLE-3). DFlash2 and LiLiCorr have none: their math is not implemented, so
// their checkpoints (model_type qwen3, which no mapping accepts) are refused.

#ifndef LLMP_SPEC_MAPPINGS_DRAFTERS_H_
#define LLMP_SPEC_MAPPINGS_DRAFTERS_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& Eagle3Mapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_DRAFTERS_H_
