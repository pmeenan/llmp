// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The model spec as a v1 artifact or composition stores it (D-109, D-113;
// docs/artifact-format.md, "Version 1"), and a stored artifact's tensors as
// a mapping's and the component catalog's source.
//
// A v1 artifact keeps its spec as a document of its own, spec.json, which
// the artifact reader has hashed and checked as strict canonical JSON; its
// schema is read here (FromJson). A model that one artifact holds carries
// its spec in that artifact, every stage running from it (artifact index
// 0); a model of several artifacts (a pipeline's components, a target and
// its drafter) carries it in its composition, the stages' indexes counting
// the composition's components in their order. A component artifact may
// carries its own spec; a drafter includes a target interface carrier beside
// its executable drafter stage.
//
// Source-converter and importer folds, kept as distinct manifest records,
// must be fold catalog names; their union must equal the folds of every
// stage that runs from that artifact (a stage's
// folds are its own artifact's: a composition's stages may come from
// different containers), so that no component applies one again; and each
// must name a tensor some binding of the spec reads from that artifact.

#ifndef LLMP_SPEC_STORED_H_
#define LLMP_SPEC_STORED_H_

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "spec/mapping.h"
#include "spec/spec.h"

namespace llmp::artifact {
class Artifact;
class Composition;
}  // namespace llmp::artifact

namespace llmp::spec {

// The spec a v1 artifact carries: FromJson's, its bytes exactly ToJson's
// (so the digest the manifest lists is the spec's Digest()), every stage
// of artifact 0 (or, for a standalone drafter artifact, a stub target on
// artifact 0 and the drafter stage on artifact 1), every applied fold the
// catalog's, every stage's and naming a tensor the stages bind. Refused for
// a v0 artifact (which stores none: re-import it, D-118) and for an artifact
// that carries none.
std::expected<ModelSpec, std::string> StoredSpec(const artifact::Artifact& artifact);

// Compose a target artifact's stored spec with a standalone drafter
// artifact's stored spec (`stages[0]` stub target on artifact 0 +
// `stages[1]` drafter on artifact 1), optionally setting the drafter's
// output-head / selected-vocabulary rows to `draft_vocab`.
std::expected<ModelSpec, std::string> ComposeStoredDrafter(
    const ModelSpec& target_spec, const ModelSpec& drafter_spec,
    std::optional<std::uint32_t> draft_vocab = std::nullopt);

// The unique output shared by every drafting protocol. Selected maps must be
// its own unambiguous IDs binding; component validation checks actual parts.
std::expected<const ComponentRef*, std::string> DrafterOutput(const Stage& stage);

// Change only an already-composed drafter's output/selected head row extent.
// No stage, tap, source binding or canonical admission is rebuilt. Callers
// retain the pre-change numerical identity and validate actual tensor capacity.
std::expected<void, std::string> ConfigureComposedDraftVocabulary(ModelSpec& model,
                                                                  std::uint32_t rows);

// Enable and bind the Markov confidence head on a composed Block drafter.
std::expected<void, std::string> ConfigureComposedConfidenceHead(
    ModelSpec& model, std::string_view tensor = "conf_proj.weight");

// The spec a v1 composition carries, with its components opened in the
// composition's order (components[i] the artifact components()[i] names,
// whose ID and architecture must be the recorded ones): every stage's
// artifact index below the component count, and every fold a component's
// importer applied the catalog's, among the folds of every stage that runs
// from that component and naming a tensor bound from it. Refused for a v0
// composition and for one that carries no spec.
std::expected<ModelSpec, std::string> StoredSpec(
    const artifact::Composition& composition,
    std::span<const artifact::Artifact* const> components);

// A v1 artifact's tensors as a source (mapping.h): each resource role and
// expert array with the format and part its index records (an expert
// array's slice format with the expert count as ne[2]), its manifest's
// container, and its applied folds, checked against the catalog, as the
// source's folds (so that a spec synthesized from it lists them). Any other
// format version is refused (D-118: re-import a v0 artifact).
std::expected<Source, std::string> SourceOf(const artifact::Artifact& artifact);
// The global spec binds before partitioning. Physical placement still uses
// SourceOf and the rank-local descriptors validated by the artifact reader.
std::expected<Source, std::string> BindingSourceOf(const artifact::Artifact& artifact);

// ------------------------------------------------- composite pipelines (I4)

// How a stage of a composite pipeline runs (docs/engine-components.md,
// "Composite pipelines"): a token stage on the model runner (its slots,
// prefill, waves: an LLM backbone, a TTS talker), a typed stage on the
// staged executor (a stateless spatial graph: a decision head, a codec, a
// vocoder, a DiT, a VAE, an encoder tower).
enum class StageExecution : std::uint8_t { kToken, kTyped };

// What feeds a typed stage's primary input port.
enum class PipelineEdgeKind : std::uint8_t {
  // A token stage's feature tap rows (the typed stage's `reads`, kind
  // kTap): F32 [width, rows] written into the typed stage's device port by
  // the token stage's own job (the engine's row export; the I2/I4 port
  // contract).
  kTap,
  // The token stage's generated token IDs (a speech talker's codes), I32
  // [rows]: published to the host by the generation, staged into the port.
  // After a speech pipeline's tap edge (its frame loop: talker, then code
  // predictor), the frames' codes I32 [codebooks, frames] into the codec.
  kTokens,
  // The previous typed stage's last export (a device carry inside the
  // staged executor, as an image pipeline's stages hand off).
  kCarry,
  // The request's own typed input, staged from the host (a video
  // pipeline's first stage: the conditioning the request prepares).
  kRequest,
};

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them triggers -Werror=missing-field-initializers
// in designated initializers.
struct PipelineEdge {
  std::uint16_t from = 0;  // the producing stage (kTap, kTokens, kCarry); `to` for kRequest
  std::uint16_t to = 0;    // the typed stage it feeds
  PipelineEdgeKind kind = PipelineEdgeKind::kRequest;
  std::string tap{};                     // kTap: the producer's tap
  TapPoint point = TapPoint::kLayerOut;  // kTap: where it is taken
  std::uint32_t layer = 0;               // kTap: its layer
  std::uint64_t width = 0;               // kTap: F32 values a row (the producer's stream width)
  bool operator==(const PipelineEdge&) const = default;
};

// A composite pipeline's stage graph from its stored spec: each stage's
// execution and the one edge into each typed stage, in stage order.
struct PipelineStages {
  PipelineKind kind = PipelineKind::kDecision;
  std::vector<StageExecution> execution{};  // by stage
  std::optional<std::uint16_t> token{};     // the token stage, when the kind has one
  std::vector<std::uint16_t> typed{};       // the typed stages, in execution order
  std::vector<PipelineEdge> edges{};        // edges[i] feeds typed[i]
  bool operator==(const PipelineStages&) const = default;
};
// NOLINTEND(readability-redundant-member-init)

// The stage graph of a composite pipeline's validated spec (Validate's
// rules first), or why it is not one. A stage of role target is a token
// stage; encoder, text encoder, denoiser and VAE stages are typed. Refused:
//   - the llm and image kinds (served by Llm and EngineImage);
//   - a drafter stage (a pipeline's token stage does not speculate yet);
//   - decision, embedding and speech without exactly one token stage, the
//     first; any kind without a typed stage; more than one token stage;
//   - a typed stage with taps (nothing reads a typed stage's rows), a
//     state read (a typed stage keeps and borrows no state), more than one
//     read, or a read of a stage other than the token stage;
//   - a tap read of the hyper-connection streams (kStreams: several rows a
//     position, which no typed stage takes yet), or one whose producer's
//     stream width differs from the reader's;
//   - the first typed stage of decision and embedding without its tap read
//     (nothing else carries the token stage's rows to it), and that of a
//     video pipeline with a token stage but no read;
//   - a later typed stage with a read (only the first reads the token
//     stage; the rest carry the previous typed stage's export).
// The first typed stage of speech without a read takes the generated
// tokens; that of video without a token stage takes the request's input.
std::expected<PipelineStages, std::string> PipelineStagesOf(const ModelSpec& spec);

}  // namespace llmp::spec

#endif  // LLMP_SPEC_STORED_H_
