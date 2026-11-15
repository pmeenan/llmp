// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SPEC_MAPPINGS_QWEN3_TTS_H_
#define LLMP_SPEC_MAPPINGS_QWEN3_TTS_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

// Qwen3-TTS's talker (slice P6a-2b): a Qwen3 decoder whose rows are
// embedding.sum's summed codebook, code-predictor and projected text rows,
// and whose head is the codec head.
const Mapping& Qwen3TtsTalkerMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_QWEN3_TTS_H_
