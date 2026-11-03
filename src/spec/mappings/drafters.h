// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Declarative mappings for standalone drafter architectures (EAGLE-3, DFlash2,
// and LiLiCorr).

#ifndef LLMP_SPEC_MAPPINGS_DRAFTERS_H_
#define LLMP_SPEC_MAPPINGS_DRAFTERS_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& Eagle3Mapping();
const Mapping& DFlash2DraftMapping();
const Mapping& LiLiCorrDraftMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_DRAFTERS_H_
