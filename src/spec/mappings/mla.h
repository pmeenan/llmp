// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_MLA_H_
#define LLMP_SPEC_MAPPINGS_MLA_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& KimiLinearMapping();
const Mapping& DeepSeek2Mapping();
const Mapping& Mistral4Mapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_MLA_H_
