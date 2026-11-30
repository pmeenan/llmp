// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The component engine's encoder half of D-129's vision LLM
// (runtime/engine_vision.h): its installed component artifact admitted
// (ReadEncoderAdmission: structural validation under D-119 plus pinned
// approval checks when an EncoderApprovals entry names it), its one encoder
// stage compiled alone by the spatial
// compiler over a batch's images (a request edge: each image's fitted
// pixels staged into its owner's port) and lowered by the device backend
// over its weights in their source encodings. CUDA builds only
// (llmp_runtime_serving).

#ifndef LLMP_RUNTIME_COMPONENT_BUILD_VISION_H_
#define LLMP_RUNTIME_COMPONENT_BUILD_VISION_H_

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "engine/paged_node.h"
#include "runtime/engine_vision.h"

namespace llmp::runtime {

// `encoder` (a component artifact in `store`) as model `index`'s encoder
// half, its construction metadata paid under the node's startup execution
// cap `startup_cap`.
// `audio_wrap_clip`, when set, an audio encoder's clip wrap in place of its
// spec's (ServingOptions::diagnostic_audio_wrap_clip).
VisionEncoderBuild ComponentVisionEncoderBuild(engine::PagedNode& node, std::filesystem::path store,
                                               std::string encoder, int index,
                                               std::uint64_t startup_cap,
                                               std::optional<bool> audio_wrap_clip = {});
// Each of `encoders` so (a model entry's encoders, in order).
std::vector<VisionEncoderBuild> ComponentVisionEncoderBuilds(
    engine::PagedNode& node, const std::filesystem::path& store,
    const std::vector<std::string>& encoders, int index, std::uint64_t startup_cap,
    std::optional<bool> audio_wrap_clip = {});

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_COMPONENT_BUILD_VISION_H_
