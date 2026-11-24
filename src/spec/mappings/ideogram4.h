// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Ideogram 4 (Ideogram4Pipeline) as a declarative 4-component image mapping
// (D-107, D-109): Qwen3-VL-8B-Instruct text encoder (13 interleaved hidden-layer
// taps), conditional and unconditional Ideogram4Transformer2DModel (34 single-
// stream DiT blocks, 18 heads x 256 dim, interleaved M-RoPE), and
// AutoencoderKLFlux2 decoder (with Ideogram's 128-ch affine & patch-first unpatchify).

#ifndef LLMP_SPEC_MAPPINGS_IDEOGRAM4_H_
#define LLMP_SPEC_MAPPINGS_IDEOGRAM4_H_

#include "spec/image_family.h"

namespace llmp::spec::mappings {

const ImageMapping& Ideogram4Mapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_IDEOGRAM4_H_
