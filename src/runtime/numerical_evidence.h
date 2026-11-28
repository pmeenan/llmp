// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RUNTIME_NUMERICAL_EVIDENCE_H_
#define LLMP_RUNTIME_NUMERICAL_EVIDENCE_H_

#include <cstdint>
#include <span>
#include <string_view>

#include "components/numerics.h"
#include "planner/select.h"

namespace llmp::runtime {

// Accepted arithmetic evidence, separated from checkpoint approval/defaults.
// These are bounds on optimization evidence, never request admission limits.
// kEncoder: a typed encoder stage compiled alone (a vision or audio tower,
// VEncFA); its records never join the image or speech pipelines', nor theirs it.
// kSpeech: typed stages of a speech pipeline (e.g. Whisper encoder/decoder).
enum class NumericalPipeline : std::uint8_t { kLlm, kImage, kEncoder, kSpeech };

// One component kind and the exact weight roles a record's evidence covers on
// it (D3a-h). Empty roles: that component's activation-only sites. A
// component's declared site joins a record only when the record's scope lists
// the site's component and role; a record with no scope grants nothing, so a
// semantic's evidence never transfers to a component or role it does not list.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct NumericalEvidenceScope {
  std::string_view component;
  std::span<const std::string_view> roles{};
};
// NOLINTEND(readability-redundant-member-init)

// A product weight's exact dimensions, K (its input width) by N.
struct NumericalEvidenceShape {
  std::uint64_t k = 0, n = 0;
};

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct ComponentNumericalEvidence {
  ir::NumericalChange change;
  std::string_view semantic, report, digest;
  std::string_view device_class, device_model;
  std::uint32_t arch, multiprocessors;
  std::span<const format::Encoding> encodings;
  std::span<const NumericalEvidenceScope> scope;
  std::span<const std::uint64_t> rows{};
  // With `rows` empty, an owner-scoped record: it grants steps of 1 to
  // rows_per_owner x min(slots, owners) rows (x the stage's streams when
  // stream_rows, x the row parameter when named) at any slot count, since
  // its changes are row-local (AdmittedNumerics, ORN-DEC).
  std::uint64_t rows_per_owner = 0;
  std::uint32_t owners = 0;
  bool stream_rows = false;
  std::string_view row_parameter{};
  // Its grants' reported status: an accepted incumbent recipe retained
  // (ACCEPTED_INCUMBENT_RECIPE), or, by default, a measured same-quality
  // change (MEASURED_SAME_QUALITY). The pre-U4 approval-attached domains
  // defaulted to incumbent (docs/experiments/m35-component-numerics).
  bool incumbent_recipe = false;
  NumericalPipeline pipeline = NumericalPipeline::kLlm;
  // The D128 attention implementation's real head-size requirement, not a
  // benchmark shape or prompt/image geometry. Other checks stay in capability.
  std::uint64_t attention_head_dim = 0;
  // The exact product weight shapes the report measured, when its claim
  // covers only those (a component and role several mappings share, measured
  // on one of them); empty: any shape of the scoped sites.
  std::span<const NumericalEvidenceShape> weight_shapes{};
  // Explicit exclusion hooks for investigated numerical defects: matching
  // (component, role) or (k, n) shapes never receive a grant from this record.
  std::span<const NumericalEvidenceScope> excluded_scope{};
  std::span<const NumericalEvidenceShape> excluded_weight_shapes{};
  // When true, a proven component-level recipe generalizes to any component
  // and role declaring the same (pipeline, change, semantic, encoding) site
  // unless listed in excluded_scope; `scope` remains recorded as provenance.
  bool generalize_scope = false;
};
// NOLINTEND(readability-redundant-member-init)

std::span<const ComponentNumericalEvidence> ComponentNumericalEvidenceTable();
// Prepared D-126 component/role scopes for qwen4_exp MLX affine BF16 vector
// decode.
std::span<const NumericalEvidenceScope> Qwen4ExpBf16VectorInputScope();
std::span<const NumericalEvidenceScope> Qwen4ExpGdnSigmoidBf16VectorInputScope();
std::span<const NumericalEvidenceScope> Qwen4ExpSelectedBf16VectorInputScope();
// Minimum precision-equivalent CUDA SM architecture (major * 10 + minor) for a
// numerical change: 120 (Blackwell) for FP4/MXFP8 block-scaled MMA, 80 (Ampere+)
// for BF16/TF32/F16/I16/Q8/GELU.
std::uint32_t MinArchForNumericalChange(ir::NumericalChange change);
bool HasImageAttentionEvidence(const planner::DeviceFacts& device, std::uint64_t head_dim);
bool EvidenceDeviceMatches(const ComponentNumericalEvidence& evidence,
                           const planner::DeviceFacts& device);
// Whether the record explicitly excludes this component kind and weight role
// (an excluded entry with empty roles excludes every role of that component).
bool EvidenceExcludesScope(const ComponentNumericalEvidence& evidence, std::string_view component,
                           std::string_view role);
// Whether the record's scope covers this component kind and weight role (an
// empty role: an activation-only site of that component).
bool EvidenceScopeCovers(const ComponentNumericalEvidence& evidence, std::string_view component,
                         std::string_view role);
// The join admission makes between one declared site, at one component kind,
// role and stored encoding, and one record: the same pipeline, change and
// semantic, a scope naming that component and role, the device and the
// encoding. Row/owner domains and dimensions are admission's.
bool EvidenceJoinsSite(const ComponentNumericalEvidence& evidence, NumericalPipeline pipeline,
                       const components::NumericalSite& site, std::string_view component,
                       std::string_view role, format::Encoding encoding,
                       const planner::DeviceFacts& device);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_NUMERICAL_EVIDENCE_H_
