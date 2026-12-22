// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "components/component.h"
#include "components/defs.h"

namespace llmp::components {

std::span<const ComponentDef* const> Catalog() {
  // Sorted by (kind, version).
  static const std::array catalog{
      &defs::ActivationElementwise(),
      &defs::AffineChannel(),
      &defs::AffineScalar(),
      &defs::AttentionBorrowed(),
      &defs::AttentionCross(),
      &defs::AttentionDense(),
      &defs::AttentionDsa(),
      &defs::AttentionGdn(),
      &defs::AttentionKda(),
      &defs::AttentionMamba2(),
      &defs::AttentionMla(),
      &defs::AttentionMqa(),
      &defs::AttentionQsa(),
      &defs::AttentionRelative(),
      &defs::AttentionSpatial(),
      &defs::AudioChunk(),
      &defs::AudioInput(),
      &defs::AudioUnchunk(),
      &defs::BiasAdd(),
      &defs::BlockMix(),
      &defs::BroadcastSequence(),
      &defs::CacheKvUpdate(),
      &defs::ConcatSpatial(),
      &defs::ConditionRows(),
      &defs::ConvCausal(),
      &defs::ConvDepthwise(),
      &defs::ConvGatedShort(),
      &defs::Conv1d(),
      &defs::ConvShort(),
      &defs::Conv2d(),
      &defs::ConvTranspose(),
      &defs::DecisionCrossBlock(),
      &defs::DecisionLogits(),
      &defs::DecisionOptionQuery(),
      &defs::DecisionPrior(),
      &defs::DecisionScore(),
      &defs::DecisionSelfBlock(),
      &defs::DecisionSummary(),
      &defs::DenormBatch(),
      &defs::DenormStats(),
      &defs::DownsampleSpaceToDepth3d(),
      &defs::EmbeddingEagle3(),
      &defs::EmbeddingInject(),
      &defs::EmbeddingMtp(),
      &defs::EmbeddingPosition(),
      &defs::EmbeddingProjected(),
      &defs::EmbeddingSinusoid(),
      &defs::EmbeddingSum(),
      &defs::EmbeddingToken(),
      &defs::FfnGlu(),
      &defs::FfnMoe(),
      &defs::FoldChannels(),
      &defs::GateHeads(),
      &defs::GateMessage(),
      &defs::GatherSequence(),
      &defs::GluHalves(),
      &defs::GluSpatial(),
      &defs::HcCombine(),
      &defs::HcMix(),
      &defs::HeadLinear(),
      &defs::ImageInput(),
      &defs::LinearRows(),
      &defs::LookupAdd(),
      &defs::LookupChosen(),
      &defs::LookupCodebook(),
      &defs::LookupRows(),
      &defs::LstmSequence(),
      &defs::MaskCausal(),
      &defs::MergeSpatial(),
      &defs::ModulateScale(),
      &defs::MulSpatial(),
      &defs::NormAdain(),
      &defs::NormAdaptive(),
      &defs::NormChannel(),
      &defs::NormGroup(),
      &defs::NormHead(),
      &defs::NormLayer(),
      &defs::NormPixel(),
      &defs::NormRms(),
      &defs::PadSequence(),
      &defs::PoolAverage(),
      &defs::PoolMatrix(),
      &defs::PoolSequence(),
      &defs::ProjectionSpatial(),
      &defs::ReshapeSpatial(),
      &defs::ResidualBlocks(),
      &defs::ResidualDownsample(),
      &defs::ResidualEngram(),
      &defs::ResidualGated(),
      &defs::ResidualHc(),
      &defs::ResidualPerLayer(),
      &defs::ResidualPle(),
      &defs::ResidualScaled(),
      &defs::ResidualSpatial(),
      &defs::ResidualUpsample(),
      &defs::RopeSpatial(),
      &defs::RopeSplitTable(),
      &defs::RopeTable(),
      &defs::SampleRows(),
      &defs::ScaleChannel(),
      &defs::ScaleLearned(),
      &defs::SideHash(),
      &defs::SideNgram(),
      &defs::SidePerLayer(),
      &defs::SignalIstft(),
      &defs::SliceSpatial(),
      &defs::SnakeAlpha(),
      &defs::SnakeBeta(),
      &defs::StandardizeChannel(),
      &defs::TokenSpatial(),
      &defs::UnpatchifySpatial(),
      &defs::UpsampleDepthToSpace3d(),
      &defs::UpsampleNearest(),
      &defs::UpsampleSequence(),
      &defs::WideRead(),
      &defs::WideWrite(),
      &defs::WindowSpatial(),
  };
  return catalog;
}

const ComponentDef* Find(std::string_view kind, std::uint16_t version) {
  for (const ComponentDef* def : Catalog()) {
    if (def->kind == kind && def->version == version) return def;
  }
  return nullptr;
}

std::optional<std::uint16_t> RoleIndex(const ComponentDef& def, std::string_view name) {
  const auto at = std::ranges::find(def.roles, name, &WeightRole::name);
  if (at == def.roles.end()) return std::nullopt;
  return static_cast<std::uint16_t>(at - def.roles.begin());
}

const ImportTransform* ImportTransformOf(std::string_view kind, std::uint16_t version,
                                         std::string_view role) {
  const ComponentDef* def = Find(kind, version);
  if (def == nullptr) return nullptr;
  const auto index = RoleIndex(*def, role);
  return index ? &def->roles[*index].import_transform : nullptr;
}

}  // namespace llmp::components
