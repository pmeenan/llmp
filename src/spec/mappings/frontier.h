// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_FRONTIER_H_
#define LLMP_SPEC_MAPPINGS_FRONTIER_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& GptOssMapping();
const Mapping& Mimo2Mapping();
const Mapping& Llama4Mapping();
const Mapping& MuseGlimmerMapping();
const Mapping& MiniCpm5MoeMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_FRONTIER_H_
