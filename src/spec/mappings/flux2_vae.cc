// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/flux2_vae.h"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

#include "spec/expr.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

using ex::AtBack;
using ex::B;
using ex::E;
using ex::First;
using ex::I;
using ex::Idx;
using ex::R;
using ex::Select;
using ex::U;
using ex::V;
using K = ExprKind;

constexpr RecipeParam P(std::string_view name, const RecipeValue& value,
                        std::string_view scalar = {}) {
  return {.name = name, .value = value, .request_scalar = scalar};
}
constexpr RecipeWeight W(std::string_view role, std::string_view tensor) {
  return {.role = role, .tensor = tensor};
}
constexpr RecipeRef Link(std::string_view name) {
  return {.kind = RecipeRefKind::kNamedValue, .name = name};
}
constexpr RecipeRef Input() { return {.kind = RecipeRefKind::kStageInput}; }
constexpr RecipeStep Node(const RecipeNode& node) {
  return {.kind = RecipeStep::Kind::kNode, .node = &node};
}

constexpr auto kZFamily = V("image.vae_decoder.z_dim");
constexpr auto kZLocal = V("latent_channels");
constexpr auto kZ = First(kZFamily, kZLocal);
constexpr auto kBlockOutFamily = V("image.vae_decoder.block_out_channels");
constexpr auto kBlockOutLocal = V("block_out_channels");
constexpr auto kBlockOut = First(kBlockOutFamily, kBlockOutLocal);
constexpr auto kResBlocksFamily = V("image.vae_decoder.res_blocks");
constexpr auto kResBlocksLocal = V("layers_per_block");
constexpr auto kResBlocks = First(kResBlocksFamily, kResBlocksLocal);
constexpr auto kOutFamily = V("image.vae_decoder.out_channels");
constexpr auto kOutLocal = V("out_channels");
constexpr auto kOut = First(kOutFamily, kOutLocal);
constexpr auto kGroupsFamily = V("image.vae_decoder.norm_groups");
constexpr auto kGroupsLocal = V("norm_num_groups");
constexpr auto kGroups = First(kGroupsFamily, kGroupsLocal);
constexpr auto kBnEpsFamily = V("image.vae_decoder.batch_norm_eps");
constexpr auto kBnEpsLocal = V("batch_norm_eps");
constexpr auto kBnEps = First(kBnEpsFamily, kBnEpsLocal);
constexpr auto kPatchFamily = V("image.vae_decoder.patch_size");
constexpr auto kPatchList = V("patch_size");
constexpr auto kPatchFromList = ex::At(kPatchList, 0);
constexpr auto kPatch = First(kPatchFamily, kPatchFromList);

constexpr auto kZero = I(0);
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kTrue = B(true);
constexpr auto kFalse = B(false);
constexpr auto kGroupEps = R(1e-6);

constexpr auto kPatchSq = E(K::kMultiply, kPatch, kPatch);
constexpr auto kPackedZ = E(K::kMultiply, kZ, kPatchSq);
constexpr auto kLevels = ex::Size(kBlockOut);
constexpr auto kMidChannels = AtBack(kBlockOut, 0);
constexpr auto kOutChannels = ex::At(kBlockOut, 0);
constexpr auto kLevel = Idx("level");
constexpr auto kResidualIndex = Idx("residual");
constexpr auto kLastLevel = E(K::kSubtract, kLevels, kOne);
constexpr auto kIsUp = E(K::kLess, kLevel, kLastLevel);
constexpr auto kLevelZero = E(K::kEqual, kLevel, kZero);
constexpr auto kPrevChannels = AtBack(kBlockOut, "level", -1);
constexpr auto kCin = Select(kLevelZero, kMidChannels, kPrevChannels);
constexpr auto kCout = AtBack(kBlockOut, "level");
constexpr auto kFirstResidual = E(K::kEqual, kResidualIndex, kZero);
constexpr auto kResidualCin = Select(kFirstResidual, kCin, kCout);
constexpr auto kCinEqualsCout = E(K::kEqual, kCin, kCout);
constexpr auto kCinDiffers = U(K::kNot, kCinEqualsCout);
constexpr auto kNeedsShortcut = E(K::kAnd, kFirstResidual, kCinDiffers);
constexpr auto kResCount = E(K::kAdd, kResBlocks, kOne);

// ------------------------------------------------------- head: reshape + BN denorm + unpatchify
const std::array kReshapeParams{P("width", kOne, "latent_width"),
                                P("height", kOne, "latent_height")};
const RecipeNode kReshape{.name = "vae.reshape",
                          .component_kind = "reshape.spatial",
                          .params = kReshapeParams,
                          .input = Input()};
const std::array kBnDenormParams{P("channels", kPackedZ), P("eps", kBnEps)};
const std::array kBnDenormWeights{W("mean", "bn.running_mean"), W("var", "bn.running_var")};
const RecipeNode kBnDenorm{.name = "vae.bn_denorm",
                           .component_kind = "denorm.batch",
                           .params = kBnDenormParams,
                           .weights = kBnDenormWeights,
                           .input = Link("vae.reshape")};
const std::array kUnpatchifyParams{P("patch_size", kPatch)};
const RecipeNode kUnpatchify{.name = "vae.unpatchify",
                             .component_kind = "unpatchify.spatial",
                             .params = kUnpatchifyParams,
                             .input = Link("vae.bn_denorm")};

// Ideogram 4 head: host-supplied 128-channel affine (LATENT_SCALE, LATENT_SHIFT) +
// patch-first unpatchify ((ph, pw, C) -> (C, H*2, W*2)).
constexpr RecipeRef H(std::uint16_t port) {
  return {.kind = RecipeRefKind::kHostPort, .port = port};
}
const RecipeNode kIdeogramAffine{.name = "vae.affine",
                                 .component_kind = "affine.channel",
                                 .input = Link("vae.reshape"),
                                 .auxiliary = H(0),
                                 .has_auxiliary = true};
const std::array kIdeogramUnpatchifyParams{P("patch_size", kPatch), P("patch_first", kTrue)};
const RecipeNode kIdeogramUnpatchify{.name = "vae.unpatchify",
                                     .component_kind = "unpatchify.spatial",
                                     .params = kIdeogramUnpatchifyParams,
                                     .input = Link("vae.affine")};

const std::array kPostQuantParams{P("in_channels", kZ), P("out_channels", kZ), P("kernel", kOne),
                                  P("padding", kZero)};
const std::array kPostQuantWeights{W("kernel", "post_quant_conv.weight"),
                                   W("bias", "post_quant_conv.bias")};
const RecipeNode kPostQuant{.name = "vae.post_quant",
                            .component_kind = "conv.spatial",
                            .params = kPostQuantParams,
                            .weights = kPostQuantWeights,
                            .input = Link("vae.unpatchify")};

const std::array kConvInParams{P("in_channels", kZ), P("out_channels", kMidChannels),
                               P("kernel", kThree), P("padding", kOne)};
const std::array kConvInWeights{W("kernel", "decoder.conv_in.weight"),
                                W("bias", "decoder.conv_in.bias")};
const RecipeNode kConvIn{.name = "vae.conv_in",
                         .component_kind = "conv.spatial",
                         .params = kConvInParams,
                         .weights = kConvInWeights,
                         .input = Link("vae.post_quant")};

// ------------------------------------------------------------- mid_block
const std::array kMidNormSiluParams{P("channels", kMidChannels), P("groups", kGroups),
                                    P("eps", kGroupEps), P("silu", kTrue)};
const std::array kMidNormParams{P("channels", kMidChannels), P("groups", kGroups),
                                P("eps", kGroupEps), P("silu", kFalse)};
const std::array kMidConvParams{P("in_channels", kMidChannels), P("out_channels", kMidChannels),
                                P("kernel", kThree), P("padding", kOne)};

const std::array kMid0Norm1W{W("weight", "decoder.mid_block.resnets.0.norm1.weight"),
                             W("bias", "decoder.mid_block.resnets.0.norm1.bias")};
const RecipeNode kMid0Norm1{.name = "vae.mid.0.norm1",
                            .component_kind = "norm.group",
                            .params = kMidNormSiluParams,
                            .weights = kMid0Norm1W,
                            .input = Link("vae.conv_in")};
const std::array kMid0Conv1W{W("kernel", "decoder.mid_block.resnets.0.conv1.weight"),
                             W("bias", "decoder.mid_block.resnets.0.conv1.bias")};
const RecipeNode kMid0Conv1{.name = "vae.mid.0.conv1",
                            .component_kind = "conv.spatial",
                            .params = kMidConvParams,
                            .weights = kMid0Conv1W,
                            .input = Link("vae.mid.0.norm1")};
const std::array kMid0Norm2W{W("weight", "decoder.mid_block.resnets.0.norm2.weight"),
                             W("bias", "decoder.mid_block.resnets.0.norm2.bias")};
const RecipeNode kMid0Norm2{.name = "vae.mid.0.norm2",
                            .component_kind = "norm.group",
                            .params = kMidNormSiluParams,
                            .weights = kMid0Norm2W,
                            .input = Link("vae.mid.0.conv1")};
const std::array kMid0Conv2W{W("kernel", "decoder.mid_block.resnets.0.conv2.weight"),
                             W("bias", "decoder.mid_block.resnets.0.conv2.bias")};
const RecipeNode kMid0Conv2{.name = "vae.mid.0.conv2",
                            .component_kind = "conv.spatial",
                            .params = kMidConvParams,
                            .weights = kMid0Conv2W,
                            .input = Link("vae.mid.0.norm2")};
const RecipeNode kMid0Add{.name = "vae.mid.0.out",
                          .component_kind = "residual.spatial",
                          .input = Link("vae.mid.0.conv2"),
                          .auxiliary = Link("vae.conv_in"),
                          .has_auxiliary = true};

// mid_block.attentions.0: GroupNorm -> separate to_q, to_k, to_v -> concat -> attention.spatial ->
// to_out.0
const std::array kAttnNormW{W("weight", "decoder.mid_block.attentions.0.group_norm.weight"),
                            W("bias", "decoder.mid_block.attentions.0.group_norm.bias")};
const RecipeNode kAttnNorm{.name = "vae.mid.attn.norm",
                           .component_kind = "norm.group",
                           .params = kMidNormParams,
                           .weights = kAttnNormW,
                           .input = Link("vae.mid.0.out")};
const std::array kAttnProjParams{P("in_channels", kMidChannels), P("out_channels", kMidChannels),
                                 P("bias", kTrue)};
const std::array kAttnQW{W("weight", "decoder.mid_block.attentions.0.to_q.weight"),
                         W("bias", "decoder.mid_block.attentions.0.to_q.bias")};
const std::array kAttnKW{W("weight", "decoder.mid_block.attentions.0.to_k.weight"),
                         W("bias", "decoder.mid_block.attentions.0.to_k.bias")};
const std::array kAttnVW{W("weight", "decoder.mid_block.attentions.0.to_v.weight"),
                         W("bias", "decoder.mid_block.attentions.0.to_v.bias")};
const std::array kAttnOutW{W("weight", "decoder.mid_block.attentions.0.to_out.0.weight"),
                           W("bias", "decoder.mid_block.attentions.0.to_out.0.bias")};
const RecipeNode kAttnQ{.name = "vae.mid.attn.q",
                        .component_kind = "projection.spatial",
                        .params = kAttnProjParams,
                        .weights = kAttnQW,
                        .input = Link("vae.mid.attn.norm")};
const RecipeNode kAttnK{.name = "vae.mid.attn.k",
                        .component_kind = "projection.spatial",
                        .params = kAttnProjParams,
                        .weights = kAttnKW,
                        .input = Link("vae.mid.attn.norm")};
const RecipeNode kAttnV{.name = "vae.mid.attn.v",
                        .component_kind = "projection.spatial",
                        .params = kAttnProjParams,
                        .weights = kAttnVW,
                        .input = Link("vae.mid.attn.norm")};
const std::array kConcatChParams{P("axis", kTwo)};
const RecipeNode kAttnQK{.name = "vae.mid.attn.qk",
                         .component_kind = "concat.spatial",
                         .params = kConcatChParams,
                         .input = Link("vae.mid.attn.q"),
                         .auxiliary = Link("vae.mid.attn.k"),
                         .has_auxiliary = true};
const RecipeNode kAttnQKV{.name = "vae.mid.attn.qkv",
                          .component_kind = "concat.spatial",
                          .params = kConcatChParams,
                          .input = Link("vae.mid.attn.qk"),
                          .auxiliary = Link("vae.mid.attn.v"),
                          .has_auxiliary = true};
const RecipeNode kAttn{.name = "vae.mid.attn",
                       .component_kind = "attention.spatial",
                       .input = Link("vae.mid.attn.qkv")};
const RecipeNode kAttnOut{.name = "vae.mid.attn.proj",
                          .component_kind = "projection.spatial",
                          .params = kAttnProjParams,
                          .weights = kAttnOutW,
                          .input = Link("vae.mid.attn")};
const RecipeNode kAttnAdd{.name = "vae.mid.attn.out",
                          .component_kind = "residual.spatial",
                          .input = Link("vae.mid.attn.proj"),
                          .auxiliary = Link("vae.mid.0.out"),
                          .has_auxiliary = true};

const std::array kMid1Norm1W{W("weight", "decoder.mid_block.resnets.1.norm1.weight"),
                             W("bias", "decoder.mid_block.resnets.1.norm1.bias")};
const RecipeNode kMid1Norm1{.name = "vae.mid.1.norm1",
                            .component_kind = "norm.group",
                            .params = kMidNormSiluParams,
                            .weights = kMid1Norm1W,
                            .input = Link("vae.mid.attn.out")};
const std::array kMid1Conv1W{W("kernel", "decoder.mid_block.resnets.1.conv1.weight"),
                             W("bias", "decoder.mid_block.resnets.1.conv1.bias")};
const RecipeNode kMid1Conv1{.name = "vae.mid.1.conv1",
                            .component_kind = "conv.spatial",
                            .params = kMidConvParams,
                            .weights = kMid1Conv1W,
                            .input = Link("vae.mid.1.norm1")};
const std::array kMid1Norm2W{W("weight", "decoder.mid_block.resnets.1.norm2.weight"),
                             W("bias", "decoder.mid_block.resnets.1.norm2.bias")};
const RecipeNode kMid1Norm2{.name = "vae.mid.1.norm2",
                            .component_kind = "norm.group",
                            .params = kMidNormSiluParams,
                            .weights = kMid1Norm2W,
                            .input = Link("vae.mid.1.conv1")};
const std::array kMid1Conv2W{W("kernel", "decoder.mid_block.resnets.1.conv2.weight"),
                             W("bias", "decoder.mid_block.resnets.1.conv2.bias")};
const RecipeNode kMid1Conv2{.name = "vae.mid.1.conv2",
                            .component_kind = "conv.spatial",
                            .params = kMidConvParams,
                            .weights = kMid1Conv2W,
                            .input = Link("vae.mid.1.norm2")};
const RecipeNode kMid1Add{.name = "vae.mid.1.out",
                          .component_kind = "residual.spatial",
                          .input = Link("vae.mid.1.conv2"),
                          .auxiliary = Link("vae.mid.attn.out"),
                          .has_auxiliary = true};

// -------------------------------------------------------- up_blocks
const std::array kShortcutParams{P("in_channels", kCin), P("out_channels", kCout),
                                 P("kernel", kOne), P("padding", kZero)};
const std::array kShortcutW{
    W("kernel", "decoder.up_blocks.{level}.resnets.{residual}.conv_shortcut.weight"),
    W("bias", "decoder.up_blocks.{level}.resnets.{residual}.conv_shortcut.bias")};
const RecipeNode kShortcut{.name = "vae.up.{level}.{residual}.shortcut",
                           .component_kind = "conv.spatial",
                           .params = kShortcutParams,
                           .weights = kShortcutW,
                           .input = Link("vae.up.{level}.{residual}.source"),
                           .group = RecipeGroupKind::kLayer,
                           .group_index = kLevel};
const std::array kShortcutSteps{Node(kShortcut)};
const RecipeIf kShortcutIf{.condition = kNeedsShortcut,
                           .then_steps = kShortcutSteps,
                           .input = Link("vae.up.{level}.{residual}.stream"),
                           .then_yield = "vae.up.{level}.{residual}.shortcut",
                           .else_yield = "vae.up.{level}.{residual}.source",
                           .yield = "vae.up.{level}.{residual}.skip",
                           .input_name = "vae.up.{level}.{residual}.source"};

const std::array kUpNorm1Params{P("channels", kResidualCin), P("groups", kGroups),
                                P("eps", kGroupEps), P("silu", kTrue)};
const std::array kUpNorm1W{W("weight", "decoder.up_blocks.{level}.resnets.{residual}.norm1.weight"),
                           W("bias", "decoder.up_blocks.{level}.resnets.{residual}.norm1.bias")};
const RecipeNode kUpNorm1{.name = "vae.up.{level}.{residual}.norm1",
                          .component_kind = "norm.group",
                          .params = kUpNorm1Params,
                          .weights = kUpNorm1W,
                          .input = Link("vae.up.{level}.{residual}.stream"),
                          .group = RecipeGroupKind::kLayer,
                          .group_index = kLevel};
const std::array kUpConv1Params{P("in_channels", kResidualCin), P("out_channels", kCout),
                                P("kernel", kThree), P("padding", kOne)};
const std::array kUpConv1W{W("kernel", "decoder.up_blocks.{level}.resnets.{residual}.conv1.weight"),
                           W("bias", "decoder.up_blocks.{level}.resnets.{residual}.conv1.bias")};
const RecipeNode kUpConv1{.name = "vae.up.{level}.{residual}.conv1",
                          .component_kind = "conv.spatial",
                          .params = kUpConv1Params,
                          .weights = kUpConv1W,
                          .input = Link("vae.up.{level}.{residual}.norm1"),
                          .group = RecipeGroupKind::kLayer,
                          .group_index = kLevel};
const std::array kUpNorm2Params{P("channels", kCout), P("groups", kGroups), P("eps", kGroupEps),
                                P("silu", kTrue)};
const std::array kUpNorm2W{W("weight", "decoder.up_blocks.{level}.resnets.{residual}.norm2.weight"),
                           W("bias", "decoder.up_blocks.{level}.resnets.{residual}.norm2.bias")};
const RecipeNode kUpNorm2{.name = "vae.up.{level}.{residual}.norm2",
                          .component_kind = "norm.group",
                          .params = kUpNorm2Params,
                          .weights = kUpNorm2W,
                          .input = Link("vae.up.{level}.{residual}.conv1"),
                          .group = RecipeGroupKind::kLayer,
                          .group_index = kLevel};
const std::array kUpConv2Params{P("in_channels", kCout), P("out_channels", kCout),
                                P("kernel", kThree), P("padding", kOne)};
const std::array kUpConv2W{W("kernel", "decoder.up_blocks.{level}.resnets.{residual}.conv2.weight"),
                           W("bias", "decoder.up_blocks.{level}.resnets.{residual}.conv2.bias")};
const RecipeNode kUpConv2{.name = "vae.up.{level}.{residual}.conv2",
                          .component_kind = "conv.spatial",
                          .params = kUpConv2Params,
                          .weights = kUpConv2W,
                          .input = Link("vae.up.{level}.{residual}.norm2"),
                          .group = RecipeGroupKind::kLayer,
                          .group_index = kLevel};
const RecipeNode kUpResAdd{.name = "vae.up.{level}.{residual}.out",
                           .component_kind = "residual.spatial",
                           .input = Link("vae.up.{level}.{residual}.conv2"),
                           .auxiliary = Link("vae.up.{level}.{residual}.skip"),
                           .has_auxiliary = true};
const std::array kUpResidualBody{
    RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kShortcutIf},
    Node(kUpNorm1),
    Node(kUpConv1),
    Node(kUpNorm2),
    Node(kUpConv2),
    Node(kUpResAdd),
};
const RecipeRepeat kUpResidualRepeat{.index = "residual",
                                     .count = kResCount,
                                     .body = kUpResidualBody,
                                     .input = Link("vae.up.{level}.in"),
                                     .input_name = "vae.up.{level}.{residual}.stream",
                                     .body_yield = "vae.up.{level}.{residual}.out",
                                     .yield = "vae.up.{level}.resnets"};

const std::array kUpsampleParams{P("factor", kTwo)};
const RecipeNode kUpsampleNearest{.name = "vae.up.{level}.nearest",
                                  .component_kind = "upsample.nearest",
                                  .params = kUpsampleParams,
                                  .input = Link("vae.up.{level}.up_in")};
const std::array kUpsampleConvParams{P("in_channels", kCout), P("out_channels", kCout),
                                     P("kernel", kThree), P("padding", kOne)};
const std::array kUpsampleConvW{W("kernel", "decoder.up_blocks.{level}.upsamplers.0.conv.weight"),
                                W("bias", "decoder.up_blocks.{level}.upsamplers.0.conv.bias")};
const RecipeNode kUpsampleConv{.name = "vae.up.{level}.upsample_conv",
                               .component_kind = "conv.spatial",
                               .params = kUpsampleConvParams,
                               .weights = kUpsampleConvW,
                               .input = Link("vae.up.{level}.nearest"),
                               .group = RecipeGroupKind::kLayer,
                               .group_index = kLevel};
const std::array kUpsampleSteps{Node(kUpsampleNearest), Node(kUpsampleConv)};
const RecipeIf kUpsampleIf{.condition = kIsUp,
                           .then_steps = kUpsampleSteps,
                           .input = Link("vae.up.{level}.resnets"),
                           .then_yield = "vae.up.{level}.upsample_conv",
                           .else_yield = "vae.up.{level}.up_in",
                           .yield = "vae.up.{level}.out",
                           .input_name = "vae.up.{level}.up_in"};

const std::array kUpLevelBody{
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kUpResidualRepeat},
    RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kUpsampleIf},
};
const RecipeRepeat kUpLevelsRepeat{.index = "level",
                                   .count = kLevels,
                                   .body = kUpLevelBody,
                                   .input = Link("vae.mid.1.out"),
                                   .input_name = "vae.up.{level}.in",
                                   .body_yield = "vae.up.{level}.out",
                                   .yield = "vae.up.out"};

// ------------------------------------------------------------- tail
const std::array kNormOutParams{P("channels", kOutChannels), P("groups", kGroups),
                                P("eps", kGroupEps), P("silu", kTrue)};
const std::array kNormOutW{W("weight", "decoder.conv_norm_out.weight"),
                           W("bias", "decoder.conv_norm_out.bias")};
const RecipeNode kNormOut{.name = "vae.norm_out",
                          .component_kind = "norm.group",
                          .params = kNormOutParams,
                          .weights = kNormOutW,
                          .input = Link("vae.up.out")};
const std::array kConvOutParams{P("in_channels", kOutChannels), P("out_channels", kOut),
                                P("kernel", kThree), P("padding", kOne)};
const std::array kConvOutW{W("kernel", "decoder.conv_out.weight"),
                           W("bias", "decoder.conv_out.bias")};
const RecipeNode kConvOut{.name = "vae.conv_out",
                          .component_kind = "conv.spatial",
                          .params = kConvOutParams,
                          .weights = kConvOutW,
                          .input = Link("vae.norm_out")};

const std::array kSteps{
    Node(kReshape),
    Node(kBnDenorm),
    Node(kUnpatchify),
    Node(kPostQuant),
    Node(kConvIn),
    Node(kMid0Norm1),
    Node(kMid0Conv1),
    Node(kMid0Norm2),
    Node(kMid0Conv2),
    Node(kMid0Add),
    Node(kAttnNorm),
    Node(kAttnQ),
    Node(kAttnK),
    Node(kAttnV),
    Node(kAttnQK),
    Node(kAttnQKV),
    Node(kAttn),
    Node(kAttnOut),
    Node(kAttnAdd),
    Node(kMid1Norm1),
    Node(kMid1Conv1),
    Node(kMid1Norm2),
    Node(kMid1Conv2),
    Node(kMid1Add),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kUpLevelsRepeat},
    Node(kNormOut),
    Node(kConvOut),
};
const std::array kExports{Link("vae.conv_out")};
const RecipeSpatialOperand kPrimary{
    .shape = {.width = kOne, .height = kOne, .channels = kPackedZ, .images = kOne}};
const RecipeSpatialShape kOutput{.width = I(16), .height = I(16), .channels = kOut, .images = kOne};
const std::array kExpectedOutputs{kOutput};
const StageRecipe kVaeRecipe{.name = "decoder",
                             .role = StageRole::kVae,
                             .stream_width = kPackedZ,
                             .primary_input = kPrimary,
                             .steps = kSteps,
                             .exports = kExports,
                             .expected_outputs = kExpectedOutputs};

constexpr std::array<std::string_view, 1> kArchitectures{"AutoencoderKLFlux2"};
constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
constexpr std::array<std::string_view, 3> kIgnoredTensors{
    "bn.num_batches_tracked",
    "quant_conv.weight",
    "quant_conv.bias",
};
constexpr std::array<std::string_view, 1> kIgnoredPrefixes{"encoder."};
constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"in_channels", "encoder input channels; decoder-only import"},
    AuxiliaryNamespace{"down_block_types", "encoder down blocks; decoder-only import"},
    AuxiliaryNamespace{"up_block_types", "standard UpDecoderBlock2D blocks"},
    AuxiliaryNamespace{"use_quant_conv", "encoder quant_conv; decoder-only import"},
    AuxiliaryNamespace{"batch_norm_momentum",
                       "training EMA momentum; inference uses running stats"},
    AuxiliaryNamespace{"force_upcast", "diffusers upcast hint; llmp runs VAE activations in F32"},
    AuxiliaryNamespace{"sample_size", "default tiling threshold; non-tiled full decode"},
};

const std::array kIdeogramSteps{
    Node(kReshape),
    Node(kIdeogramAffine),
    Node(kIdeogramUnpatchify),
    Node(kPostQuant),
    Node(kConvIn),
    Node(kMid0Norm1),
    Node(kMid0Conv1),
    Node(kMid0Norm2),
    Node(kMid0Conv2),
    Node(kMid0Add),
    Node(kAttnNorm),
    Node(kAttnQ),
    Node(kAttnK),
    Node(kAttnV),
    Node(kAttnQK),
    Node(kAttnQKV),
    Node(kAttn),
    Node(kAttnOut),
    Node(kAttnAdd),
    Node(kMid1Norm1),
    Node(kMid1Conv1),
    Node(kMid1Norm2),
    Node(kMid1Conv2),
    Node(kMid1Add),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kUpLevelsRepeat},
    Node(kNormOut),
    Node(kConvOut),
};
const std::array kIdeogramHostPorts{RecipeSpatialOperand{
    .shape = {.width = kOne, .height = kTwo, .channels = kPackedZ, .images = kOne}}};
const StageRecipe kIdeogramVaeRecipe{.name = "decoder",
                                     .role = StageRole::kVae,
                                     .stream_width = kPackedZ,
                                     .primary_input = kPrimary,
                                     .host_ports = kIdeogramHostPorts,
                                     .steps = kIdeogramSteps,
                                     .exports = kExports,
                                     .expected_outputs = kExpectedOutputs};
constexpr std::array<std::string_view, 5> kIdeogramIgnoredTensors{
    "bn.num_batches_tracked", "bn.running_mean", "bn.running_var",
    "quant_conv.weight",      "quant_conv.bias",
};
constexpr std::array kIdeogramAuxiliary{
    AuxiliaryNamespace{"in_channels", "encoder input channels; decoder-only import"},
    AuxiliaryNamespace{"down_block_types", "encoder down blocks; decoder-only import"},
    AuxiliaryNamespace{"up_block_types", "standard UpDecoderBlock2D blocks"},
    AuxiliaryNamespace{"use_quant_conv", "encoder quant_conv; decoder-only import"},
    AuxiliaryNamespace{"batch_norm_eps", "Ideogram 4 uses explicit 128-ch latent affine"},
    AuxiliaryNamespace{"batch_norm_momentum", "Ideogram 4 uses explicit 128-ch latent affine"},
    AuxiliaryNamespace{"force_upcast", "diffusers upcast hint; llmp runs VAE activations in F32"},
    AuxiliaryNamespace{"sample_size", "default tiling threshold; non-tiled full decode"},
};
constexpr std::array<std::string_view, 1> kIdeogramNullKeys{"decoder_block_out_channels"};

}  // namespace

const Mapping& Flux2VaeMapping() {
  static const Mapping kMapping{
      .architecture = "flux2_vae",
      .source_architectures = kArchitectures,
      .version = 1,
      .pipeline = PipelineKind::kImage,
      .role = StageRole::kVae,
      .stage = "decoder",
      .stage_recipe = &kVaeRecipe,
      .containers = kContainers,
      .auxiliary = kAuxiliary,
      .ignored_tensors = kIgnoredTensors,
      .ignored_tensor_prefixes = kIgnoredPrefixes,
  };
  return kMapping;
}

const Mapping& Ideogram4VaeMapping() {
  static const Mapping kMapping{
      .architecture = "ideogram4_vae",
      .source_architectures = kArchitectures,
      .version = 1,
      .pipeline = PipelineKind::kImage,
      .role = StageRole::kVae,
      .stage = "decoder",
      .stage_recipe = &kIdeogramVaeRecipe,
      .containers = kContainers,
      .auxiliary = kIdeogramAuxiliary,
      .ignored_tensors = kIdeogramIgnoredTensors,
      .null_semantics = kIdeogramNullKeys,
      .ignored_tensor_prefixes = kIgnoredPrefixes,
  };
  return kMapping;
}

}  // namespace llmp::spec::mappings
