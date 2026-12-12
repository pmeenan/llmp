// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Admission of stored component specs before settings or execution allocation.
// Stored specs and native tensor formats determine execution eligibility.
// Reference approvals provide performance defaults and numerical evidence;
// changing a valid stored spec does not require a new checkpoint allowlist.
#ifndef LLMP_RUNTIME_COMPONENT_ADMISSION_H_
#define LLMP_RUNTIME_COMPONENT_ADMISSION_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/composition.h"
#include "ir/graph.h"
#include "model/image_pipeline.h"
#include "planner/policy.h"
#include "planner/select.h"
#include "runtime/approvals.h"
#include "runtime/model_index_cache.h"
#include "runtime/numerical_evidence.h"
#include "spec/image_family.h"
#include "spec/mapping.h"
#include "spec/spec.h"
#include "spec/stored.h"

namespace llmp::kernels {
struct ConstructionFunder;
struct StepBackend;
}  // namespace llmp::kernels

namespace llmp::runtime {

// Discovery of an existing serving/drafting overlay. Target admission instead
// validates its stored spec and preprocessing, independent of this registry query.
bool OnComponentEngine(std::string_view architecture);
// The mapping a composition uses for a drafter architecture (its drafting
// recipe's replay form, or its own); null when it has none.
const spec::Mapping* ComposedDrafterMapping(std::string_view architecture,
                                            std::string_view container);
// The same for a drafter artifact, using its stored architecture/container
// and the declared composed version. Unknown variants refuse.
const spec::Mapping* ComposedDrafterMapping(const artifact::Artifact& drafter);
// Serving reads format-v1 artifacts only (D-118): a v0 artifact (or any
// other version) is refused with what to do about it, re-importing its
// source with `llmp import`.
std::expected<void, std::string> RequireServedVersion(const artifact::Artifact& artifact);
// A drafter's execution envelope: a context and owners. An approved
// drafter's envelope is its settings' default, not a bound (D-119).
std::expected<void, std::string> ComponentDrafterEnvelope(const spec::Envelope& envelope);
// A drafter's selected draft head by its token map `head_ids` (its drafting
// recipe's): the map's resource and rows, I32 [1, rows] with 0 < rows <=
// `vocab`; nullopt without one; refused for another shape.
struct DraftHeadMap {
  std::uint32_t resource = 0;
  std::uint64_t rows = 0;
};
// Descriptor-only upper bound before parsing the stored execution contract.
// Only a dense own I32 data resource can hold a selected output token map.
std::optional<std::uint64_t> SelectedHeadStorageBytes(const artifact::Resource& resource);
std::expected<std::optional<DraftHeadMap>, std::string> DraftHeadRows(
    const artifact::Artifact& drafter, std::string_view head_ids, std::uint64_t vocab);
// The kept GGUF metadata file's name (a single file's, or the first
// shard's, beneath `meta/`); empty when the artifact keeps none.
std::string KeptGguf(const artifact::Artifact& artifact);
// [0, place.bytes) of `artifact`'s data at `place`, read directly through
// 4 KiB windows within its shard, handed to `each` a window's part at a
// time with its offset from the start; the first refusal (each's, or the
// read's) ends it.
std::expected<void, std::string> ReadPlaced(const artifact::Artifact& artifact,
                                            const artifact::Placement& place,
                                            const std::function<std::expected<void, std::string>(
                                                std::uint64_t, std::span<const std::byte>)>& each);
// A drafter's composition (before any per-alias KV encoding) with `target`:
// one with a drafter stage whose component bindings validate against the
// two artifacts' native tensor descriptions.
std::expected<void, std::string> CheckComposedAdmission(const spec::ModelSpec& composed,
                                                        const artifact::Artifact& target,
                                                        const artifact::Artifact& drafter);
std::expected<void, std::string> CheckComposedAdmission(const spec::ModelSpec& composed,
                                                        const spec::Source& target,
                                                        const spec::Source& drafter);

// `count` integers of a resource, read directly (a draft head's token map).
template <class T>
std::expected<std::vector<T>, std::string> ReadRecipeIntegers(const artifact::Artifact& artifact,
                                                              std::uint32_t resource,
                                                              std::uint64_t count);

// An admitted target (ReadComponentAdmission) or drafter
// (ReadComponentDrafterAdmission): what admission read, checked once, for
// what follows to use rather than check again.
struct ComponentAdmission {
  spec::ModelSpec model;
  spec::Source source;
  const Approval* approval = nullptr;
};
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct ComponentDrafterAdmission {
  std::optional<spec::ModelSpec> model{};
  spec::Source source;
  const Approval* approval = nullptr;
};
// NOLINTEND(readability-redundant-member-init)

// Immutable structure prepared from admitted sources. The canonical numerical
// identity precedes vocabulary narrowing; the effective model is pre-KV. A
// shared owner may reuse this result across failed builds without re-admission.
// Its caller prepays and retains artifact/admission/composition storage.
class PreparedDrafterComposition {
 public:
  static std::expected<std::shared_ptr<const PreparedDrafterComposition>, std::string> Make(
      const artifact::Artifact& target, const spec::ModelSpec& target_model,
      const spec::Source& target_source, const artifact::Artifact& drafter,
      const ComponentDrafterAdmission& admitted, std::uint32_t vocabulary,
      std::uint32_t requested_vocabulary);
  std::expected<void, std::string> CheckBinding(const artifact::Artifact& target,
                                                const artifact::Artifact& drafter,
                                                const spec::ModelSpec& target_model,
                                                std::uint32_t vocabulary,
                                                std::uint32_t requested_vocabulary) const;
  const spec::ModelSpec& model() const { return model_; }
  const base::Sha256Digest& numerical_semantic() const { return numerical_semantic_; }
  std::optional<std::uint32_t> vocabulary() const { return vocabulary_; }
  std::optional<std::uint32_t> available_vocabulary() const {
    return vocabulary_ ? std::optional(available_vocabulary_) : std::nullopt;
  }
  const std::shared_ptr<const std::vector<std::int32_t>>& head_ids() const { return head_ids_; }

 private:
  PreparedDrafterComposition() = default;
  std::string target_, drafter_;
  // Their content digests: an ID survives a re-import (D-138).
  std::string target_content_, drafter_content_;
  base::Sha256Digest target_semantic_{}, numerical_semantic_{};
  std::uint32_t target_vocabulary_ = 0, available_vocabulary_ = 0;
  std::optional<std::uint32_t> vocabulary_;
  bool narrowable_ = false;
  spec::ModelSpec model_;
  std::shared_ptr<const std::vector<std::int32_t>> head_ids_;
};

// The same structural check used by artifact admission, exposed over values
// for descriptor controls: valid provenance, complete stored spec, native
// tensor roles/formats and consistent source/importer folds.
std::expected<void, std::string> CheckComponentAdmission(const spec::ModelSpec& model,
                                                         const spec::Source& source,
                                                         std::span<const artifact::Source> origins);
std::expected<void, std::string> CheckComponentDrafterAdmission(
    const spec::ModelSpec& model, const spec::Source& source,
    std::span<const artifact::Source> origins);

// The artifact-level prerequisites, before its spec or source is read: a v1
// artifact with well-formed source receipts and valid scale-atom expert slots.
std::expected<void, std::string> CheckArtifactPrerequisites(const artifact::Artifact& artifact);
// The whole admission of a target or drafter artifact, by its mapping's
// role (ReadComponentAdmission or ReadComponentDrafterAdmission, results
// dropped): for callers that only ask whether it is admitted.
std::expected<void, std::string> CheckComponentArtifactAdmission(
    const artifact::Artifact& artifact);

// A v1 artifact's routed experts in the scale-atom layout (the importer's
// relayout, import/expert_relayout.h) as the block-scaled grouped GEMM reads
// them: in every expert group of a layer with a stacked scale-atom table,
// that table's codes and scales, then the layer's other tables' codes and
// scales, back to back from the group's start (kernels/ggml/moe_layout.h
// ExpertLayout); layers without one are not checked.
std::expected<void, std::string> CheckScaleAtomSlots(const artifact::Artifact& artifact);

// The stored tables `model` binds whose values a component's arithmetic
// indexes by, each checked by its component (ComponentDef::check_stored:
// side.hash's token-hash table, an I32 [used, tokens] table of consistent
// bytes whose every entry names one of its experts) through bounded
// direct-read windows of `artifact`, before any routed work. No whole-table
// copy or uncharged payload allocation is introduced for stored targets.
std::expected<void, std::string> CheckStoredTables(const artifact::Artifact& artifact,
                                                   const spec::ModelSpec& model);
// A target's admission, once: its prerequisites, then its StoredSpec and
// SourceOf checked (CheckComponentAdmission).
std::expected<ComponentAdmission, std::string> ReadComponentAdmission(
    const artifact::Artifact& artifact);
// A drafter's admission, once: its prerequisites, then its SourceOf checked
// (CheckComponentDrafterAdmission).
std::expected<ComponentDrafterAdmission, std::string> ReadComponentDrafterAdmission(
    const artifact::Artifact& drafter);

// The default context a mapping's rules select across its non-owners-alone
// policies matching `gates`; 0 when none.
std::expected<std::uint32_t, std::string> MappingDefaultContext(
    const spec::Mapping& mapping, std::span<const spec::SourceValue> gates,
    spec::PolicyContext context = {});

// The context a configuration that names none takes within an approval:
// the widest context of its mapping's rule domains that its gates select
// and that join owners (a rule bounded by context, not an owners-alone
// one), else its envelope's.
std::expected<std::uint32_t, std::string> ApprovedDefaultContext(const Approval& approval);

// An image pipeline's admission (spec/image_family.h): structurally validates
// a v1 composition and its ordered component artifacts, source receipts,
// local stages, folds, native formats and stored family profile. A matching
// ImageApproval is retained only as a historical overlay when its complete
// source closure, transforms, inventories and stored specs match.
struct ImageAdmission {
  const spec::ImageMapping* mapping = nullptr;
  const ImageApproval* approval = nullptr;
  spec::ModelSpec family;
  model::ImageProfile profile;
};
// A vision/audio encoder's component artifact (D-129, D-119): structurally
// validated (v1 prerequisites, one encoder stage, admissible native tensor
// inventory, fold receipts, and ValidateSpec). When an entry in
// EncoderApprovals names its architecture and sources, its pinned spec digest,
// tensor count and inventory are also enforced and returned; otherwise nullptr
// is returned for structural admission (matching ReadComponentAdmission).
std::expected<const Approval*, std::string> ReadEncoderAdmission(
    const artifact::Artifact& artifact);

std::expected<ImageAdmission, std::string> ReadImageAdmission(
    const artifact::Composition& composition,
    std::span<const artifact::Artifact* const> components);

// A composite pipeline's admission (decision, embedding, speech, video;
// docs/engine-components.md, "Composite pipelines"), from stored spec data
// only: the v1 composition's spec with its components opened in its order
// (spec::StoredSpec), its stage graph (spec::PipelineStagesOf), and:
//   - the token stage the one its component artifact stores itself (that
//     artifact's single target stage), but for the composition's name,
//     artifact index and taps (the exports the composition adds): the LLM
//     that artifact serves is what runs;
//   - every tap edge the token stage's post-final-norm rows (the only rows
//     the engine's hidden export publishes, I2);
//   - no artifact named by two roles, and no typed stage on the token
//     stage's component (one artifact's weights register once; typed
//     stages of one component share its registration), every one of
//     its components with a stateless spatial fragment, binding only its
//     own artifact's tensors (a borrowed weight-row read, the I2 contract's
//     section 4, needs the spatial compiler's borrowed roles: refused until
//     they exist), and the stage alone (artifact 0, no reads) validated
//     against its component's tensors (components::ValidateSpec).
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct PipelineAdmission {
  spec::ModelSpec spec{};  // the composition's
  spec::PipelineStages stages{};
  // Optional historical overlay for an approved kSpeech composition whose
  // complete source closure, transforms, inventories and stored specs match.
  const SpeechApproval* speech_approval = nullptr;
  // The token stage's component (an index of the composition's
  // components), when the kind has one.
  std::optional<std::uint32_t> token_component{};
  // Each typed stage alone (artifact 0, no reads, of the image kind: a
  // stateless spatial stage as the spatial compiler takes one) and its
  // component, in stages.typed order.
  std::vector<spec::ModelSpec> typed{};
  std::vector<std::uint32_t> typed_components{};
};
// NOLINTEND(readability-redundant-member-init)
std::expected<PipelineAdmission, std::string> ReadPipelineAdmission(
    const artifact::Composition& composition,
    std::span<const artifact::Artifact* const> components);

// Uses the backend's existing paid construction token, independently of
// execution-domain declarations, and retains its exact charge/refund lifetime.
// `admitted_semantic` is the admitted spec's identity, taken before
// composition and per-alias state transformations; a single-stage `model` must
// be that spec or it under the alias-wide quantized KV encoding, which no numerical
// site reads. Exact verified source/spec identity is checked once here.
std::expected<std::shared_ptr<const planner::NumericalQualifications>, std::string>
AdmittedNumerics(const spec::ModelSpec& model, const spec::Source& source,
                 std::span<const artifact::Source> origins,
                 const base::Sha256Digest& admitted_semantic, const spec::Envelope& envelope,
                 std::uint16_t active_stage, const planner::DeviceFacts& device,
                 const std::shared_ptr<const kernels::ConstructionFunder>& funder);
// Serving boundary: declared owners supply the authoritative device facts and
// existing construction payer. Mutable token fields cannot replace either.
std::expected<std::shared_ptr<const planner::NumericalQualifications>, std::string>
AdmittedNumerics(const spec::ModelSpec& model, const spec::Source& source,
                 std::span<const artifact::Source> origins,
                 const base::Sha256Digest& admitted_semantic, const spec::Envelope& envelope,
                 std::uint16_t active_stage, const kernels::StepBackend& backend);
// Join the generated stage's declared component semantics with accepted
// component/device evidence, binding actual graph roles and query dimensions.
// Historical checkpoint approval membership supplies no numerical grants.
std::expected<std::shared_ptr<const planner::NumericalQualifications>, std::string>
AdmittedImageNumerics(const spec::ModelSpec& family, const artifact::Composition& composition,
                      const ir::Graph& graph, const spec::ModelSpec& stage_spec,
                      std::uint16_t stage, const planner::DeviceFacts& device,
                      const std::shared_ptr<const kernels::ConstructionFunder>& funder);
// The same join for a typed stage compiled alone from its own artifact (a
// vision or audio encoder tower): `source` is that stage's source identity
// (the typed build's plan key), `stage_spec` the stage alone as its kImage
// spec, which is also the semantic identity.
std::expected<std::shared_ptr<const planner::NumericalQualifications>, std::string>
AdmittedTypedNumerics(const base::Sha256Digest& source, const ir::Graph& graph,
                      const spec::ModelSpec& stage_spec, std::uint16_t stage,
                      const planner::DeviceFacts& device,
                      const std::shared_ptr<const kernels::ConstructionFunder>& funder,
                      NumericalPipeline pipeline = NumericalPipeline::kEncoder);
// The approval's planning policy rule for an envelope (its mapping's first
// rule whose gate, by the approval's gates, and envelope hold; null: none).
std::expected<const spec::PolicyRule*, std::string> ApprovedRule(const Approval& approval,
                                                                 const spec::Envelope& envelope);

// Whether an envelope lies within an approval's qualified one (its context
// and owners, and one owner above its wide context): its settings' default.
bool WithinApprovedEnvelope(const Approval& approval, const spec::Envelope& envelope);
// An admitted target's planning policy rule for an execution envelope
// within its stored stage context: an approved one's rule (refused where
// its kMapping policy has none within its qualified envelope; past that
// envelope, an override, the engine's default where none holds), an
// unpinned one's mapping's rule for its gates, else the engine's default.
std::expected<spec::PolicyRule, std::string> AdmittedPolicy(const spec::ModelSpec& model,
                                                            const spec::Source& source,
                                                            const Approval* approval,
                                                            const spec::Envelope& envelope);
// CheckComponentAdmission, then AdmittedPolicy (descriptor checks: the
// runtime admits once, ReadComponentAdmission, and asks AdmittedPolicy).
std::expected<spec::PolicyRule, std::string> ComponentAdmissionPolicy(
    const spec::ModelSpec& model, const spec::Source& source,
    std::span<const artifact::Source> origins, const spec::Envelope& envelope);

// Derives a compact ModelIndexEntry from an opened v1 artifact during
// registration, settling support status (via ReadComponentAdmission),
// model summary (architecture, pipeline, modalities, context, parameter count,
// weight bytes, operation set), and estimated first-use F reservation bytes
// for detail + plans.
ModelIndexEntry BuildModelIndexEntry(const artifact::Artifact& artifact,
                                     const ModelIndexEnvironment& env,
                                     const ModelIndexFingerprint& fingerprint = {});

}  // namespace llmp::runtime
#endif  // LLMP_RUNTIME_COMPONENT_ADMISSION_H_
