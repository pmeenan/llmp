// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The model spec (D-107, D-109; docs/engine-components.md#the-model-spec):
// a model as data. A pipeline kind and its stages (a target and its
// drafters, an encoder, a text encoder, a denoiser, a VAE); each stage's
// embedding, residual stream (one, or hyper-connection streams with their
// mixing), per-layer side inputs, layer list of component references with
// their parameters and weight bindings, feature taps, heads (final norm,
// output, logit softcap, MTP heads) and what it reads from another stage
// (a tap, or state it borrows) and the folds its artifact's tensors already
// carry (FoldInfo). The importer writes it into the artifact (spec/
// mapping.h synthesizes it) and the runtime validates it (spec/stored.h).
//
// Component kinds are strings with versions: the spec names them, the
// component catalog (src/components) knows them and validates parameters
// and weights against them. Validate here checks only what the spec itself
// can: structure, names, ranges, order and references between its parts.
//
// The JSON form is the canonical subset of the v0 manifest's JSON
// (artifact/json.h): integers, printable-ASCII strings without escapes,
// sorted keys, no whitespace and one trailing newline, and FromJson takes
// only canonical bytes, so ToJson(FromJson(t)) == t. It is untrusted input
// once an importer writes it: unknown and duplicate keys, out-of-range
// numbers, unknown names and dangling references are refused. Parameter
// values are typed by their JSON: an integer is an integer, true and false a
// flag, a string starting with a letter a name ([a-z][a-z0-9_]*), a string
// starting with a digit or '-' a real (its shortest round-trip decimal,
// std::to_chars' form, which is canonical; finite, and never -0, which
// would be a second encoding of 0), an array of integers a list of
// integers (an empty array too) and an array of real strings a list of
// reals. A layer is the array of its components; the nesting (eight
// levels: the root, stages, a stage, layers, a layer, a component, its
// parameters, a list) is the v0 JSON's limit, so a v1 artifact keeps the
// spec as a document of its own, spec.json (D-113; stored.h reads it).
//
// Digest() hashes the canonical JSON (the format version is in it). The
// kept-state layout and plan keys derive from BoundDigest: the spec's
// digest with the identities of the artifacts its stages bind, since two
// checkpoints of one spec share layouts but not state.

#ifndef LLMP_SPEC_SPEC_H_
#define LLMP_SPEC_SPEC_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "base/sha256.h"
#include "format/encoding.h"
#include "spec/graph_links.h"

namespace llmp::spec {

inline constexpr std::uint32_t kSpecVersion = 1;

inline constexpr std::size_t kMaxSpecBytes = std::size_t{4} << 20U;
inline constexpr std::size_t kMaxStages = 16;
inline constexpr std::size_t kMaxArtifacts = 16;  // a stage's artifact index is below
inline constexpr std::size_t kMaxLayers = 4096;
inline constexpr std::size_t kMaxComponents = 65535;  // a stage's (ir::WeightRef::component)
inline constexpr std::size_t kMaxParams = 64;         // a component's
inline constexpr std::size_t kMaxWeights = 256;       // a component's bindings
inline constexpr std::size_t kMaxList = 4096;         // a list parameter's values
inline constexpr std::size_t kMaxNamed = 256;         // taps, side inputs, reads, MTP heads, folds
inline constexpr std::size_t kMaxText = 256;          // a name's or tensor name's bytes
inline constexpr std::uint32_t kMaxStreams = 16;
inline constexpr std::uint64_t kMaxWidth = std::uint64_t{1} << 24U;
inline constexpr std::uint32_t kMaxContext = std::uint32_t{1} << 30U;

enum class PipelineKind : std::uint8_t { kLlm, kImage, kEmbedding, kSpeech, kDecision, kVideo };
enum class StageRole : std::uint8_t { kTarget, kDrafter, kEncoder, kTextEncoder, kDenoiser, kVae };
enum class TapPoint : std::uint8_t {
  kLayerOut,       // the residual stream after layer `layer`
  kStreams,        // the hyper-connection streams after layer `layer`
  kPostFinalNorm,  // the final norm's output (layer 0)
  kStreamMean,     // the mean of the hyper-connection streams after layer `layer`
  kLayerMixed,     // the mixed single-width input stream of layer `layer` (first `hc.mix` output)
};
enum class ReadKind : std::uint8_t {
  kTap,    // another stage's feature tap
  kState,  // another stage's state, borrowed read-only (named by its component's contract)
};

std::string_view PipelineName(PipelineKind kind);
std::string_view StageRoleName(StageRole role);
std::string_view TapPointName(TapPoint point);
std::string_view ReadKindName(ReadKind kind);

// A component parameter: an integer, a real, a flag, a name, or a list of
// integers or reals.
using ParamValue = std::variant<std::int64_t, double, bool, std::string, std::vector<std::int64_t>,
                                std::vector<double>>;

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them triggers -Werror=missing-field-initializers
// in designated initializers.
struct Param {
  std::string name{};
  ParamValue value{};
  bool operator==(const Param&) const = default;
};

// A component's weight role bound to an artifact tensor: a resource's role
// (its name or a tied alias) or an expert array's name, and the part
// of its format the tensor holds. The tensor is of the artifact the
// component's stage runs from, or with `stage`, of the artifact another
// stage of the spec runs from: a weight the stages share, which that stage
// owns (a drafter reading its target's token table).
struct WeightBinding {
  std::string role{};
  std::string tensor{};
  format::PartRole part = format::PartRole::kData;
  bool experts = false;  // an expert array: every expert's matrix as one tensor
  std::string stage{};   // another stage's artifact holds it; empty: its own stage's
  bool operator==(const WeightBinding&) const = default;
};

struct ComponentRef {
  std::string kind{};  // "attention.dense"
  std::uint16_t version = 1;
  std::vector<Param> params{};           // sorted by name, names unique
  std::vector<WeightBinding> weights{};  // sorted by (role, part), each pair once
  const Param* Find(std::string_view name) const;
  bool operator==(const ComponentRef&) const = default;
};

struct ResidualStream {
  std::uint32_t streams = 1;  // more than one: hyper-connection streams
  std::uint64_t width = 0;
  std::optional<ComponentRef> mixing{};  // exactly when streams > 1
  bool operator==(const ResidualStream&) const = default;
};

// A per-layer input beside the stream (Qwen3.8's n-gram table, DeepSeek's
// token-hash routing table, image or audio features): the component that
// makes it and the layers that read it.
struct SideInput {
  std::string name{};
  ComponentRef source{};
  std::vector<std::uint32_t> layers{};  // ascending
  bool operator==(const SideInput&) const = default;
};

// A layer's components, in execution order.
struct Layer {
  std::vector<ComponentRef> components{};
  bool operator==(const Layer&) const = default;
};

struct FeatureTap {
  std::string name{};
  std::uint32_t layer = 0;
  TapPoint point = TapPoint::kLayerOut;
  bool operator==(const FeatureTap&) const = default;
};

struct Heads {
  std::optional<ComponentRef> final_norm{};
  std::optional<ComponentRef> output{};
  std::optional<double> softcap{};  // the logits' cap · tanh(logits / cap)
  std::vector<ComponentRef> mtp{};  // in-checkpoint multi-token-prediction heads, in depth order
  bool operator==(const Heads&) const = default;
};

struct Read {
  std::string stage{};
  ReadKind kind = ReadKind::kTap;
  std::string name{};
  bool operator==(const Read&) const = default;
};

struct SamplingDefaults {
  std::optional<double> temperature{};
  std::optional<double> top_p{};
  std::optional<std::int64_t> top_k{};
  std::optional<double> min_p{};

  [[nodiscard]] bool empty() const noexcept {
    return !temperature.has_value() && !top_p.has_value() && !top_k.has_value() &&
           !min_p.has_value();
  }
  bool operator==(const SamplingDefaults&) const = default;
};

// A request-dependent integer parameter of a stored stage graph. Component
// IDs use the layer-component numbering of GraphLink (1-based). The source
// names a checked external scalar; it is not an expression or a default.
struct StageScalarBinding {
  std::uint16_t component = 0;
  std::string parameter{};
  std::string source{};
  bool operator==(const StageScalarBinding&) const = default;
};

struct StageScalar {
  std::string_view name{};
  std::int64_t value = 0;
};

// The closed vocabulary of request scalars a stored stage may bind, sorted.
// The runtime supplies every one of them for each image stage request
// (runtime/image_stage.h); Validate refuses a binding to any other name, so
// a recipe naming a scalar nothing supplies fails at import, not at a
// request. latent_width/latent_height are the latent grid, latent_rows its
// area, text_rows the conditioning rows and joint_rows their sum.
inline constexpr std::array<std::string_view, 10> kStageScalarNames{
    "condition_prefix_rows", "joint_rows",       "latent_height",     "latent_rows",
    "latent_width",          "mllm_prefix_rows", "mllm_suffix_start", "mllm_text_rows",
    "mllm_total_rows",       "text_rows"};
[[nodiscard]] bool IsStageScalarName(std::string_view name) noexcept;

// Execution protocol, independent of the checkpoint dialect and performance
// defaults. A selected map names an existing own output-role binding.
struct AnchoredDraft {
  bool operator==(const AnchoredDraft&) const = default;
};
struct BlockDraft {
  std::uint32_t max_proposals = 0;
  std::int32_t fill_token = 0;
  // The block's first row is its anchor and proposes nothing (DFlash's: its
  // mask rows predict the tokens at their own positions, a block of
  // max_proposals + 1 rows); false: every row proposes the next position's
  // token (DSpark's, a block of max_proposals rows).
  bool anchor_row = false;
  bool operator==(const BlockDraft&) const = default;
};
struct MtpDraft {
  bool operator==(const MtpDraft&) const = default;
};
using StageDrafting = std::variant<AnchoredDraft, BlockDraft, MtpDraft>;

// Explicit per-width +/-1 sign vector for a Hadamard-rotated stage
// (prism.hadamard.sign_widths / sign_values): bit i of `bits` (LSB-first) is
// 1 for -1.0f and 0 for +1.0f; unused trailing bits in the last byte are 0.
struct HadamardSigns {
  std::uint64_t width = 0;
  std::vector<std::uint8_t> bits{};
  bool operator==(const HadamardSigns&) const = default;
};

// Stage-level normalized Sylvester Walsh-Hadamard rotation metadata
// (prism.hadamard.*): folded weight tensors expect H(D x) on their matmul
// input; inverse tensors (token_embd.weight) apply D H(x) after row lookup.
struct Hadamard {
  std::uint32_t block_size = 0;
  bool gdn_v_grouped = false;
  std::vector<std::string> weights{};  // sorted unique canonical tensor names
  std::vector<std::string> inverse{};  // sorted unique canonical tensor names
  std::vector<HadamardSigns> signs{};  // sorted unique by width; empty = identity
  bool operator==(const Hadamard&) const = default;
};

struct Stage {
  std::string name{};
  StageRole role = StageRole::kTarget;
  std::uint32_t artifact = 0;  // its artifact: an index into the bound artifacts (a composition's)
  std::uint32_t context = 0;   // the trained context, 0 where none applies
  SamplingDefaults sampling{};
  std::optional<StageDrafting> drafting{};
  std::optional<ComponentRef> embedding{};
  ResidualStream stream{};
  std::vector<SideInput> side{};  // sorted by name
  std::vector<Layer> layers{};
  std::vector<FeatureTap> taps{};  // sorted by name
  Heads heads{};
  std::vector<Read> reads{};  // sorted by (stage, kind, name)
  // The folds the tensors of the stage's artifact carry (FoldInfo names,
  // sorted): its source container converter's and its importer's. A
  // stage's, not the model's: a composition's stages may come from
  // different containers. Stages that run from one artifact list the same
  // folds (Validate). A binding to another stage's tensor
  // (WeightBinding::stage) carries that stage's folds (HoldingStage).
  std::vector<std::string> folds{};
  // Optional non-sequential component wiring and multi-value stage exports
  // (1-based component value IDs across layers, 0 = stage input stream).
  // Empty for sequential stages; serialized in canonical JSON only when
  // non-empty (D-122).
  std::vector<GraphLink> links{};
  std::vector<std::uint16_t> exports{};
  // Sorted by (component, parameter), each target exactly once. Binding a
  // template preserves its topology and removes these unresolved bindings.
  std::vector<StageScalarBinding> scalar_bindings{};
  // Optional PrismML Hadamard weight rotation (prism.hadamard.*). Serialized
  // in canonical JSON only when present.
  std::optional<Hadamard> hadamard{};
  // Optional 0-based decoder layer indices after which additive per-layer
  // visual residuals (DeepStack, e.g. [0, 1, 2] for Qwen3-Omni / Qwen3-VL)
  // are added to the stream at media-span positions. Sorted, unique; serialized
  // in canonical JSON only when non-empty.
  std::vector<std::uint32_t> inject_layers{};
  bool operator==(const Stage&) const = default;
};

// Every component site in execution order. Shared by validation, canonicalization,
// stored-fold checks and metadata extraction; preserves constness.
template <class StageT, class F>
void EachComponent(StageT& stage, const F& visit) {
  const auto maybe = [&](auto& component, std::string_view path) {
    if (component) visit(*component, std::string(path));
  };
  maybe(stage.embedding, "embedding");
  maybe(stage.stream.mixing, "stream.mixing");
  for (std::size_t i = 0; i < stage.side.size(); ++i)
    visit(stage.side[i].source, "side[" + std::to_string(i) + "].source");
  for (std::size_t l = 0; l < stage.layers.size(); ++l)
    for (std::size_t i = 0; i < stage.layers[l].components.size(); ++i)
      visit(stage.layers[l].components[i],
            "layers[" + std::to_string(l) + "][" + std::to_string(i) + "]");
  maybe(stage.heads.final_norm, "heads.final_norm");
  maybe(stage.heads.output, "heads.output");
  for (std::size_t i = 0; i < stage.heads.mtp.size(); ++i)
    visit(stage.heads.mtp[i], "heads.mtp[" + std::to_string(i) + "]");
}

struct ModelSpec {
  std::uint32_t version = kSpecVersion;
  PipelineKind pipeline = PipelineKind::kLlm;
  std::vector<Stage> stages{};

  // SHA-256 of ToJson(*this).
  base::Sha256Digest Digest() const;
  bool operator==(const ModelSpec&) const = default;
};

// The fold catalog: transforms a checkpoint's converter or llmpalooza's
// importer may already have applied to its tensors, which a component then
// must not apply again (Stage::folds). A mapping cannot name any other.
struct FoldInfo {
  std::string_view name{};
  std::string_view meaning{};
};
// NOLINTEND(readability-redundant-member-init)
std::span<const FoldInfo> Folds();
const FoldInfo* FindFold(std::string_view name);

// The stage whose artifact holds a binding's tensor: the one the binding's
// WeightBinding::stage names, or `stage` (the reading stage, one of the
// spec's) when it names none; null for a name the spec does not have
// (which Validate refuses). The tensor is that stage's artifact's and
// carries that stage's folds, never the reading stage's.
const Stage* HoldingStage(const ModelSpec& spec, const Stage& stage, const WeightBinding& binding);

// Sorts every list the spec keeps sorted (parameters, weights, taps, side
// inputs and their layers, reads, each stage's folds); it does not validate.
void Canonicalize(ModelSpec& spec);

// The spec's own rules (see the header comment); the first violation, with
// where it is.
std::expected<void, std::string> Validate(const ModelSpec& spec);

// Copy a validated template and resolve its integer scalar bindings. Scalars
// are sorted by name and unique; missing names refuse rather than using the
// template's literals. Scalars no binding uses are accepted: the runtime
// supplies the whole vocabulary to every stage, and each stage binds only
// what its graph needs. The caller pays for the copied spec before this call.
// Component schema and shape validation still apply to the resulting values.
std::expected<ModelSpec, std::string> BindStageScalars(const ModelSpec& spec,
                                                       std::span<const StageScalar> scalars);

// Canonical JSON with one trailing newline. A spec that Validate refuses
// may write JSON that FromJson refuses.
std::string ToJson(const ModelSpec& spec);
// Canonical JSON only (at most kMaxSpecBytes), validated.
std::expected<ModelSpec, std::string> FromJson(std::string_view text);

// The spec bound to the artifacts its stages run from (each stage's
// `artifact` indexes `artifacts`, their IDs): what kept-state layout IDs
// and plan keys derive from. Refused when Validate refuses the spec, a
// stage's index is past the list or an ID is empty or longer than kMaxText.
std::expected<base::Sha256Digest, std::string> BoundDigest(
    const ModelSpec& spec, std::span<const std::string_view> artifacts);

}  // namespace llmp::spec

#endif  // LLMP_SPEC_SPEC_H_
