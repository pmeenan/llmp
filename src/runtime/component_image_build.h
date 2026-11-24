// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_RUNTIME_COMPONENT_IMAGE_BUILD_H_
#define LLMP_RUNTIME_COMPONENT_IMAGE_BUILD_H_

#include <array>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "artifact/composition.h"
#include "engine/execution_contract.h"
#include "model/image_pipeline.h"
#include "runtime/engine_image.h"
#include "spec/image_family.h"

namespace llmp::runtime {
struct ImageApproval;
// An admitted image composition's family: its mapping (its tensor names,
// planning policy and recipe), its stored family spec and the profile it
// gives (spec/image_family.h). Every request, geometry and graph reads it;
// no family is compiled in.
struct ImageFamily {
  const spec::ImageMapping* mapping = nullptr;
  const ImageApproval* approval = nullptr;
  spec::ModelSpec spec{};
  model::ImageProfile profile{};
};
// The family of a v1 composition whose components are opened in its
// component order, admitted against its approval (runtime/approvals.h:
// the composition's and each component's source identity, inventory and
// pinned spec).
std::expected<std::shared_ptr<const ImageFamily>, std::string> ReadImageFamily(
    const artifact::Composition& composition,
    std::span<const artifact::Artifact* const> components);

// Preprocessed condition image for Qwen-Image-2.1 edits (M3.5 P7a).
struct ConditionImageInput {
  std::uint32_t width = 0, height = 0;  // resized pixels (multiple of 32)
  std::uint32_t text_slot_start = 0;    // pre-drop <|image_pad|> start in prompt
  std::uint32_t merged_tokens = 0;      // (height / 32) * (width / 32)
  std::vector<float> vae_rgba;          // F32 WHCN [width, height, 4] in [-1, 1]
  std::vector<float> vision_rgb;        // F32 WHCN [width, height, 3] in [-1, 1]
};

// Caller-paid content for one request. No artifacts, kernels or mappings are
// reopened when preparing another request of the same layout.
struct ImageGenerationRequest {
  std::vector<std::int32_t> prompt;
  std::uint32_t drop = 0;
  // Unpadded prompt rows before right-padding (0 = all rows valid).
  std::uint32_t valid_prompt_rows = 0;
  // Both zero: settings.image_size; otherwise both output dimensions.
  std::uint32_t width = 0, height = 0;
  std::uint32_t num_frames = 1, fps = 24;
  std::vector<std::uint16_t> noise;  // source BF16 [row,channel] boundary
  std::shared_ptr<void> keep;        // caller's paid prompt/noise owner
  std::filesystem::path output{};    // explicit completed RGBA8 export, empty normally
  std::vector<ConditionImageInput>
      condition_images{};  // NOLINT(readability-redundant-member-init)
};
// Initial model source retains the paid artifact owner while its input content
// moves to the independently owned first request. Setup consumes weights once.
struct ImageGenerationModel;
struct ImageGenerationSource : ImageGenerationRequest {
  std::shared_ptr<const artifact::Composition> composition;
  // Read by the build when absent (ReadImageFamily).
  std::shared_ptr<const ImageFamily> family;
  std::vector<std::unique_ptr<engine::PagedWeights>> weights{3};
  std::weak_ptr<ImageGenerationModel> prepared;
  // Ordinary serving may grow its one retained host payment under this node's
  // catalog owner. Null retains the fixed caller-paid diagnostic contract.
  engine::PagedNode* construction_node = nullptr;
  std::uint64_t construction_cap = 0;
};
// Internal serving handoff from paid source preparation. It names the exact
// opened, stopped node that holds the source/construction payment. Server
// snapshots this owner, validates the configured alias/composition, and uses
// the same EngineImage factory as every other caller. No raw parser or runner.
struct PreparedImageGeneration {
  std::string alias;
  engine::PagedNode* node = nullptr;
  int owner = -1;
  std::shared_ptr<ImageGenerationSource> source;
  std::shared_ptr<engine::ExecutionMetadataAllowance> construction;
};
// Pays generated request data before allocation. EngineImage verifies its layout
// against the retained graphs/ports before accepting a completed-boundary change.
std::expected<ImageRequest, std::string> ComponentImageGenerationRequest(
    const std::shared_ptr<const ImageFamily>& family, ImageGenerationRequest&& source,
    const ModelSettings& settings,
    const std::shared_ptr<engine::ExecutionMetadataAllowance>& construction,
    engine::PagedNode* construction_node = nullptr, std::uint64_t construction_cap = 0);
// A batch of requests denoised as one (slice IMGB): one output size and step
// count, at most components::kMaxSpatialOwners; one request is the single
// image's request above.
std::expected<ImageRequest, std::string> ComponentImageGenerationRequest(
    const std::shared_ptr<const ImageFamily>& family, std::vector<ImageGenerationRequest>&& sources,
    const ModelSettings& settings,
    const std::shared_ptr<engine::ExecutionMetadataAllowance>& construction,
    engine::PagedNode* construction_node = nullptr, std::uint64_t construction_cap = 0);
// Builds only paid geometry/request owners against the existing bound source.
// EngineImage publishes this at a completed boundary after measured admission.
std::expected<ImageGeometry, std::string> ComponentImageGenerationGeometry(
    const std::shared_ptr<ImageGenerationSource>& source, ImageGenerationRequest&& request_source,
    const ModelSettings& settings,
    const std::shared_ptr<engine::ExecutionMetadataAllowance>& construction);
// A batch's geometry: its text stages (one each distinct prompt length and
// drop, its members the owners), the denoiser over every member's latents
// as one owner's images and the decoder with a member an owner.
std::expected<ImageGeometry, std::string> ComponentImageGenerationGeometry(
    const std::shared_ptr<ImageGenerationSource>& source,
    std::vector<ImageGenerationRequest>&& request_sources, const ModelSettings& settings,
    const std::shared_ptr<engine::ExecutionMetadataAllowance>& construction);
// One request-shaped generation using settings.image_steps and source geometry.
// Takes already-open, paid artifact owners; no checkpoint payload copies or
// residency admission happen here. EngineImage measures all stage envelopes
// before Start and holds only each executing stage's current weight closure.
// Optional internal tuning owns its names and is paid by the caller before
// construction. Only its tuning tuples are forwarded; provider device facts
// remain authoritative and an absent record preserves default selection.
EngineImageBuild ComponentImageGenerationBuild(
    engine::PagedNode& node, int owner, std::shared_ptr<ImageGenerationSource> source,
    std::shared_ptr<engine::ExecutionMetadataAllowance> construction,
    std::shared_ptr<const planner::OwnedDeviceFacts> tuning = {});
// Existing installed readers and native tokenizer, under the Server's parser
// loan. Keeps one model/source allowance and source-owned request preparation.
EngineImageBuild ComponentImageServingBuild(engine::PagedNode& node, std::filesystem::path store,
                                            std::string composition_id, int owner,
                                            std::string prompt, std::filesystem::path noise,
                                            std::uint64_t parser_loan, std::uint64_t cap);
}  // namespace llmp::runtime
#endif  // LLMP_RUNTIME_COMPONENT_IMAGE_BUILD_H_
