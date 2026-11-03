// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Declarative v1 mappings for media, decision, embedding, speech, video, and
// drafter pipelines over the component catalog and graph IR (D-107).
#ifndef LLMP_SPEC_MAPPINGS_PIPELINES_H_
#define LLMP_SPEC_MAPPINGS_PIPELINES_H_

#include "spec/mapping.h"

namespace llmp::spec::mappings {

const Mapping& Qwen3EmbeddingMapping();
const Mapping& ClefMapping();
const Mapping& Qwen3TtsMapping();
const Mapping& Ltx2VideoMapping();
const Mapping& Eagle3DrafterMapping();
const Mapping& Dflash2DrafterMapping();
const Mapping& LiliCorrDrafterMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_PIPELINES_H_
