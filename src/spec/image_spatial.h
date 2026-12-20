// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_SPEC_IMAGE_SPATIAL_H_
#define LLMP_SPEC_IMAGE_SPATIAL_H_

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/image_pipeline.h"
#include "spec/graph_links.h"
#include "spec/spec.h"

namespace llmp::spec {
// The Qwen-Image text encoder's stage (its pipeline's one component without
// a stage recipe yet: spec/image_family.h ImageComponentRule::recipe), built
// from its family profile. Every other image stage is its mapping's recipe
// (spec/stage_recipe.h), expanded at import.
struct SpatialComposition {
  ModelSpec spec;
  std::vector<GraphLink> links;
  std::vector<std::uint16_t> exports;
};
// Source text encoder as a stateless typed graph: primary I32 IDs, extra
// I32 positions and explicit causal F32 mask. Exports pre-final-norm features
// after the source prompt prefix; no generation head or token cache is implied.
// Price the derived source inventory and graph before materializing their
// descriptors. The span overload also checks supplied descriptor bounds.
std::expected<std::uint64_t, std::string> ImageTextSpecBound(
    const model::ImageTextProfile& profile);
std::expected<std::uint64_t, std::string> ImageTextSpecBound(
    const model::ImageTextProfile& profile, std::span<const model::ImageTensor> tensors);
std::expected<SpatialComposition, std::string> ImageTextSpec(
    const model::ImageTextProfile& profile, std::uint32_t rows, std::uint32_t drop,
    std::span<const model::ImageTensor> tensors);

// Qwen-Image-2.1 edit stages (M3.5 P7a):
// 1. VAE encoder (AutoencoderKLQwenImage21.encode -> mode -> (z - mean) / std -> flat [1, H*W,
// z_dim, 1]).
std::expected<SpatialComposition, std::string> ImageVaeEncoderSpec(
    const model::ImageVaeEncoderProfile& profile, std::uint32_t latent_height,
    std::uint32_t latent_width);

// 2. Qwen3-VL vision tower (model.visual.* -> exports [vis_embeds, deepstack_0..2]).
std::expected<SpatialComposition, std::string> ImageVisionTowerSpec(
    const model::ImageVisionTowerProfile& profile, std::uint32_t grid_height,
    std::uint32_t grid_width);

// 3. Qwen3-VL text encoder with vision token injection, 4-section interleaved
//    M-RoPE, and DeepStack residual injection after decoder layers 0..2.
std::expected<SpatialComposition, std::string> ImageTextEditSpec(
    const model::ImageTextProfile& profile, std::uint32_t rows, std::uint32_t drop,
    std::span<const model::ImageTensor> tensors,
    std::span<const model::ConditionImageLayout> pre_drop_conds);

// 4. QwenImage21Transformer2DModel denoiser with condition-image latents
//    interleaved into the text stream at <|image_pad|> positions (all prefix
//    tokens modulated at t = 0; only target latents modulated at t and updated).
std::expected<SpatialComposition, std::string> ImageDenoiserEditSpec(
    const model::ImageDenoiserProfile& profile, const model::ImageDenoiserNames& names,
    std::uint32_t text_rows, std::span<const model::ConditionImageLayout> post_drop_conds,
    std::uint32_t target_rows);
}  // namespace llmp::spec
#endif  // LLMP_SPEC_IMAGE_SPATIAL_H_
