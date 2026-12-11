// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Clef's decision composition (PipelineKind::kDecision; D-101): a Qwen3.5
// or Qwen3.8 backbone (the qwen35/qwen38 mappings' target, run as the
// composition's token stage with a post-final-norm tap) and the joint
// schema head (upstream joint_schema_model.py JointSchemaHead) as a typed
// stage of the decision-head components (components/decision_head.cc).
//
// The head reads the backbone's final-norm rows through the tap, and the
// backbone's output-head rows of each option's tokens as a borrowed
// read-only weight (spec::WeightBinding::stage), in their source encoding.
// Its per-request inputs are the typed stage's ports, in slot order
// (DecisionPort): the pooling matrix of the question, option and last-row
// means, the option tokens with their pooling matrix, each option's
// question, each question's type, and the key masks of the rows, of the
// fields and of each field's options. runtime/decision_request.h makes
// them from an encoded record.
#ifndef LLMP_SPEC_MAPPINGS_CLEF_H_
#define LLMP_SPEC_MAPPINGS_CLEF_H_

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

#include "spec/decision.h"
#include "spec/mapping.h"
#include "spec/spec.h"

namespace llmp::spec::mappings {

// Qwen3-Omni MoE thinker text backbone (`qwen3_omni_moe`, used by Clef-Omni):
// a 48-layer Qwen3-MoE decoder (pre-RMSNorm, per-head QK RMSNorm, interleaved
// M-RoPE [24, 20, 20], 128 routed SiLU experts top-8 with normalized top-k
// probabilities, no shared expert) under `thinker.` tensors and
// `thinker_config.text_config.` keys. Talker, code2wav, vision and audio
// sub-models are excluded from this text-backbone import.
const Mapping& Qwen3OmniMoeMapping();

// The head's hyper-parameters (joint_head_config.json, or a Clef GGUF's
// clef.decision.* keys) and where its tensors and the lexical rows are.
struct ClefHeadFacts {
  std::uint64_t hidden = 0, width = 0, routing_layers = 0, layers = 0, heads = 0, feedforward = 0;
  double eps = 1e-5;  // torch.nn.LayerNorm's (and clef.attention.layer_norm_epsilon)
  // The tensor names: upstream's PyTorch state dict (joint_head.safetensors)
  // or llama.cpp's GGUF conversion (decision.*, dec.blk.*, token_types.*).
  enum class Naming : std::uint8_t { kTorch, kGguf } naming = Naming::kTorch;
  // The backbone's output-head tensor the lexical rows read, and its stage.
  std::string lexical_tensor;
  std::string backbone_stage = "backbone";
};

// The head as one typed stage named `name` reading the backbone's
// `tap` (a post-final-norm tap of `facts.hidden` rows); its components'
// weights bind the artifact's tensors by `facts.naming`, the lexical table
// the backbone's. Refused for facts no head of this shape has.
std::expected<Stage, std::string> ClefHeadStage(const ClefHeadFacts& facts, std::string_view name,
                                                std::string_view tap);

// The decision composition's spec: `backbone` (a validated target stage of
// a stored LLM spec, renamed to facts.backbone_stage, given the tap) at
// artifact 0 and the head at artifact 1.
std::expected<ModelSpec, std::string> ClefDecisionSpec(Stage backbone, const ClefHeadFacts& facts);

// The decision composition's architecture (its importer writes it) and
// its record template.
inline constexpr std::string_view kClefDecisionArchitecture = "clef_decision";
inline constexpr std::string_view kClefOmniDecisionArchitecture = "clef_omni_decision";
// The SHA-256 of the joint_schema_model.py each template and head follow:
// - kClefScriptSha256: Cloudflare/clef@2f3de3dd and clef-flash@17f0b0ad
//   (max_length 16,384; trailing newline once after all image placeholders).
// - kClef2ScriptSha256: Cloudflare/clef-2@0fe0dd34
//   (same JointSchemaHead math and 16,384 record template; Qwen4MoE backbone).
// - kClefOmniScriptSha256: Cloudflare/clef-omni@0db1cd26
//   (max_length 64,000; newline after each image placeholder).
// Any other joint_schema_model.py is refused at import.
inline constexpr std::string_view kClefScriptSha256 =
    "0e304cf7c6500e8bb59bef7e2afd2c6373f82596dfb3b57d1aa93c175e2dc3a3";
inline constexpr std::string_view kClef2ScriptSha256 =
    "3f701277df6448ab0dcbd927488e1b87edaf3275ca2353d2a5938a8b9540145e";
inline constexpr std::string_view kClefOmniScriptSha256 =
    "21d05ebb8cbea26a26af65eca3d16cf4b69bf80a320e2d5b203e86f0d632a670";
const DecisionTemplate& ClefRecordTemplate();
const DecisionTemplate& ClefOmniRecordTemplate();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_CLEF_H_
