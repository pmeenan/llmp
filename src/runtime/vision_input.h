// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A vision encoder stage's input contract as its stored spec states it
// (slice P3a): the geometry and resize of its first component, image.input
// (components/vision_blocks.cc), which serving's host preprocessing
// (chat/image_preprocess.h) follows before the stage normalizes on the
// device.

#ifndef LLMP_RUNTIME_VISION_INPUT_H_
#define LLMP_RUNTIME_VISION_INPUT_H_

#include <expected>
#include <string>

#include "chat/image_preprocess.h"
#include "spec/spec.h"

namespace llmp::runtime {

// The fitted geometry, filter, pad and pad color of `stage`'s image.input
// (its first layer's first component), or why the stage takes no image.
std::expected<chat::ImageInputSpec, std::string> VisionInputOf(const spec::Stage& stage);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_VISION_INPUT_H_
