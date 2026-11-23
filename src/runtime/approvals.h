// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The pinned reference checkpoints, as data (D-109, D-118, D-119;
// docs/engine-components.md#admitting-a-checkpoint).
//
// Each entry is one qualified reference checkpoint: its identity (the source
// files' receipts and the native tensor inventory's digest), the stored
// spec the evidence covers (for a drafter, the spec it composes with its qualified
// target), the execution envelope it was qualified for and how its
// mapping's planning policy is selected there. When an artifact's source
// receipts match an entry, the envelope and policy provide measured defaults.
// LLM admission validates stored specs and formats independently; numerical
// evidence is applied only to the native inventory and semantics it covers.
// Image pipeline rows are optional historical overlays recognized only by
// their complete composition/component source closure; structural image
// admission does not depend on a row, and arithmetic evidence is independent.
#ifndef LLMP_RUNTIME_APPROVALS_H_
#define LLMP_RUNTIME_APPROVALS_H_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "artifact/artifact.h"
#include "artifact/composition.h"

namespace llmp::spec {
struct Mapping;
}  // namespace llmp::spec

namespace llmp::runtime {

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
// A source file's receipt: its name, SHA-256 (lower-case hex) and bytes.
struct SourceReceipt {
  std::string_view name{};
  std::string_view sha256{};
  std::uint64_t bytes = 0;
};

// How a target entry's planning policy is selected for an envelope: its
// mapping's first rule whose gate (by `gates`, the source keys the
// checkpoint holds as flags) and envelope hold, refused where none does
// within its qualified envelope (kMapping) or the engine's default where
// none does (kMappingOrNone), or always the engine's default (kNone): the
// target's stage plans with exactly the rule admission chose
// (runtime/component_admission.h AdmittedPolicy), or with none. A drafter
// entry names no rule of its own (kNone): its stage plans with its drafting
// mapping's rule for its values, or a shared route's (component_build.cc).
enum class ApprovedPolicy : std::uint8_t { kMapping, kMappingOrNone, kNone };

// Performance qualification status under D-142 (>= 1.000x on prefill and
// decode separately against the fastest applicable reference in interleaved
// runs), tracked independently from serving approval so working models stay
// served while performance gaps are closed.
enum class PerformanceStatus : std::uint8_t {
  kUnmeasured,
  kUnresolved,
  kSlower,
  kQualified,
};

// An importer transform the artifact records (D-113): an applied fold (by
// its name) or relayout (by the layout its sources held, format::Info's
// name), the tensors it covers and the SHA-256 of their names, sorted, each
// followed by a line feed.
struct ApprovedTransform {
  std::string_view name{};
  std::size_t tensors = 0;
  std::string_view digest{};
};

struct Approval {
  // The entry's stable name, and the label settings' bases use for its
  // qualified envelope ("Gemma26").
  std::string_view name{};
  std::string_view label{};
  std::string_view architecture{};
  bool drafter = false;
  // The source: its container (the v1 manifest's), the importer folds its
  // tensors carry, its files' receipts.
  std::string_view container{};
  std::span<const std::string_view> folds{};
  std::span<const SourceReceipt> sources{};
  // The applied folds' and relayouts' records exactly (each fold of `folds`
  // in its order); empty `fold_tensors`: the folds by name only.
  std::span<const ApprovedTransform> fold_tensors{};
  std::span<const ApprovedTransform> relayouts{};
  // The native tensor inventory: its tensors (resources' and expert arrays'
  // together), its expert arrays and its complete digest.
  std::size_t tensors = 0;
  std::size_t arrays = 0;
  std::string_view inventory{};
  // The SHA-256 of the spec it executes: a target's stored spec.json, a
  // drafter's composition with its approved target (before any per-alias
  // KV encoding). Every entry pins one.
  std::string_view spec{};
  // A target whose output head must read its embedding's tensor.
  bool tied_output = false;
  // The qualified envelope: a stage context and owners at most, and above
  // `wide_context` exactly one owner (0: none). Its settings' default, not
  // a bound: an override past it is served with a warning (D-119).
  std::uint32_t max_context = 0;
  std::uint32_t max_slots = 0;
  std::uint32_t wide_context = 0;
  ApprovedPolicy policy = ApprovedPolicy::kMapping;
  std::span<const std::string_view> gates{};
  // A drafter's approved target (its entry's name).
  std::string_view target{};
  // The mapping its spec was synthesized by (its policies; a drafter's
  // composition and drafting recipe); null: its architecture's.
  const spec::Mapping& (*mapping)() = nullptr;
  // Performance qualification under D-142, tracked separately from serving
  // approval.
  PerformanceStatus performance = PerformanceStatus::kUnmeasured;
};

std::span<const Approval> Approvals();

// An approved image pipeline (spec/image_family.h): its composition's
// architecture and kept files' receipts, the digest of the family spec it
// stores (its spec.json), and its components' entries in the
// composition's (role) order, each an Approval of its own source, of form
// kDense, pinning the component spec it stores, with no envelope (a
// request's geometry is checked against the family) and policy kNone (the
// pipeline's policy is its mapping's).
struct ImageApproval {
  std::string_view name{};
  std::string_view label{};
  std::string_view architecture{};
  std::span<const SourceReceipt> sources{};
  std::string_view spec{};
  std::span<const Approval> components{};
  PerformanceStatus performance = PerformanceStatus::kUnmeasured;
};

// One component of an approved kSpeech composition, paired with its role in
// `composition.components()` (in that order). Its `artifact` pins the
// component artifact's source receipts, transforms, native inventory and
// stored one-stage spec (policy kNone; no LLM envelope).
struct SpeechComponentApproval {
  std::string_view role{};
  Approval artifact{};
};

// An approved speech pipeline (spec::PipelineKind::kSpeech): its composition's
// architecture and kept files' receipts (empty when the composition keeps no
// top-level metadata files of its own, as in Breeze-TTS-2 and Qwen3-TTS, or
// config.json + voices/*.pt as in Kokoro-82M), the digest of the composed
// pipeline spec it stores (its spec.json), and its components' entries in the
// composition's (role) order. Structural speech admission does not depend on a
// row; a matching row is an optional historical overlay.
struct SpeechApproval {
  std::string_view name{};
  std::string_view label{};
  std::string_view architecture{};
  std::span<const SourceReceipt> sources{};
  std::string_view spec{};
  std::span<const SpeechComponentApproval> components{};
  PerformanceStatus performance = PerformanceStatus::kUnmeasured;
};
// NOLINTEND(readability-redundant-member-init)

std::span<const ImageApproval> ImageApprovals();
std::span<const SpeechApproval> SpeechApprovals();

// Vision encoders' component artifacts (D-129, slice P3a): an LLM's
// `encoder`, its mmproj import, pinned as a target is (sources, inventory,
// stored spec); no envelope of its own.
std::span<const Approval> EncoderApprovals();
const Approval* FindEncoderApproval(std::string_view architecture,
                                    std::span<const artifact::Source> sources);

// Whether `sources` are exactly the receipts: every file, each once.
bool SourcesMatch(std::span<const SourceReceipt> receipts,
                  std::span<const artifact::Source> sources);

// The entry whose architecture and source receipts (every file, each once)
// are `architecture` and `sources`; null when none is. An architecture that
// is a source dialect of the entry's mapping (a native import records its
// checkpoint's own model type) names the entry's canonical architecture.
const Approval* FindApproval(std::string_view architecture,
                             std::span<const artifact::Source> sources);
// By name; null when none.
const Approval* FindApprovalNamed(std::string_view name);
// The image pipeline entry whose full opened source closure matches the
// composition: architecture and kept files, then ordered component IDs,
// architectures, containers, receipts and resource counts. Historical
// transforms, inventories and stored specs are checked by image admission;
// mismatch there removes the optional overlay without refusing a valid model.
const ImageApproval* FindImageApproval(
    std::string_view architecture, std::span<const artifact::Source> sources,
    std::span<const artifact::Artifact* const> components,
    std::span<const artifact::CompositionComponent> named_components);
// By name; null when none.
const SpeechApproval* FindSpeechApprovalNamed(std::string_view name);
// The speech pipeline entry whose full opened source closure matches the
// composition: architecture and kept files, then ordered component roles, IDs,
// architectures, containers, folds, receipts and resource counts. Historical
// transforms, inventories and stored specs are checked by pipeline admission;
// mismatch there removes the optional overlay without refusing a valid model.
const SpeechApproval* FindSpeechApproval(
    std::string_view architecture, std::span<const artifact::Source> sources,
    std::span<const artifact::Artifact* const> components,
    std::span<const artifact::CompositionComponent> named_components);

}  // namespace llmp::runtime
#endif  // LLMP_RUNTIME_APPROVALS_H_
