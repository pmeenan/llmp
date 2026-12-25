// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A model's settings in three layers (D-103; docs/runtime-serving.md#model-
// settings): every setting the runtime uses for a model resolves once, at
// registration and before the model is constructed, from
//
//   1. a default derived from the artifact itself (its architecture, its
//      kept metadata: the trained context, the checkpoint's sampling
//      defaults, the drafter's block, the vocabulary's reasoning markers),
//      never from a checkpoint's name or hash;
//   2. a calibration measured on this machine, for a measured speed trade
//      (runtime/calibration.h), when one is recorded for this artifact,
//      drafter, device, driver and build;
//   3. the owner's override in [models.<name>] (config/node_config.h
//      ModelKeys),
//
// later layers winning; a setting none of them gives takes its fallback,
// the constant measured on a GB10 that M3 shipped. Each value keeps its
// source and what it came from, logged at registration and listed by
// `llmp-runtime settings`. Vendor-free: the CPU tests drive it, and the
// settings command runs in any build.

#ifndef LLMP_RUNTIME_MODEL_SETTINGS_H_
#define LLMP_RUNTIME_MODEL_SETTINGS_H_

#include <sys/types.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/gguf_metadata.h"
#include "base/sha256.h"
#include "config/node_config.h"
#include "runtime/component_admission.h"
#include "runtime/memory_guard.h"
#include "spec/mapping.h"
#include "spec/spec.h"
#include "tokenizer/tekken.h"
#include "tokenizer/tokenizer.h"

namespace llmp::spec {
struct ServingRecipe;
}
namespace llmp::runtime {

struct Approval;

enum class SettingSource : std::uint8_t { kDerived, kCalibrated, kOverride, kFallback };
std::string_view SourceName(SettingSource source);

template <typename T>
struct Setting {
  T value{};
  SettingSource source = SettingSource::kFallback;
  std::string basis;  // what it came from: a metadata key, a measurement, a constant
};

// ------------------------------------------------------------ fallbacks
// Each the constant M3 measured on one GB10 (spark-b), used until a
// calibration on the machine measures it or the owner overrides it.

// Prefill chunk rows (docs/runtime-serving.md#prefill-chunks-and-
// cancellation) are each architecture's serving recipe's
// (spec/mapping.h ServingRecipe): the fastest through the runtime at 8K and
// 32K within the memory bound (DeepSeek: 4,096 rows 12-15% faster than
// 2,048, 8,192 no faster; its attention mask is sized for the whole
// context, so above 262,144 tokens it takes 2,048 rows: at 1,048,576, 4,096
// would fix 2.14 GiB more and take that from the measured 1M
// conversation's state), as are a speculating model's most owners (DeepSeek
// with DSpark: eight, a verify of at least two of a wave's sixteen rows).
// Request slots: the knee where another slot stops raising the completed
// rate enough to pay for slowing every request (D-104; docs/experiments/
// request-slots).
inline constexpr std::uint32_t kDefaultSlots = 4;
// History drafts a step proposes at most where a model's verify is qualified
// for them without a drafter (history_rows; docs/experiments/
// m35-history-copy-drafts); whether a wave speculates is the speed policy's.
// MoE models and exact_verify stay at 7 (verify_rows = 8); dense models without
// exact_verify default to 15 (verify_rows = 16) since dense multi-row verify is
// compute-amortized with near-flat marginal row cost.
inline constexpr std::uint32_t kDefaultHistoryRows = 7;
inline constexpr std::uint32_t kDefaultDenseHistoryRows = 15;
// The reclaim order's cost of dropped conversation state, recomputed by
// prefill, a token of the conversation (Server::Reclaim): 1.4 ms measured
// for DeepSeek's prefill (16,384 tokens in 22.9 s on a GB10), the slower of
// the two models'. A token, not a byte: a conversation's state is mostly
// fixed rings and windows while short, so a cost a byte measured on short
// prefills would rank long conversations far too cheap to drop.
inline constexpr double kRecomputeMsPerToken = 1.4;
// The drafting and wave settings' measured defaults are each family's
// serving recipe's (spec::ServingRecipe's default_* fields).
// The image pipeline's generation (runtime/engine_image.h).
inline constexpr std::uint32_t kImageSize = 1024;
inline constexpr std::uint32_t kImageSteps = 40;
// The reasoning markers the runtime looks for in a vocabulary.
inline constexpr std::string_view kThinkStart = "<think>";
inline constexpr std::string_view kThinkEnd = "</think>";
inline constexpr std::string_view kMistralThinkStart = "[THINK]";
inline constexpr std::string_view kMistralThinkEnd = "[/THINK]";

// ------------------------------------------------------------ the artifact

// What a model's artifacts say, read before the model is constructed
// (ReadArtifactFacts), including the bound spec identity for shared serving.
// NOLINTNEXTLINE(clang-analyzer-optin.performance.Padding)
struct ArtifactFacts {
  // Every distinct key dimension (head size) of the target's attention
  // components, ascending (empty where it has none): the verify kernel
  // classes `history_rows` is qualified for.
  std::vector<std::uint32_t> attention_head_dims;
  bool has_sparse_indexer = false;
  // Whether the target has components whose multi-row verify is not yet
  // qualified (off by default: post-X3 kv_layer and side.per_layer passed
  // llmp_verify_equiv_check on Gemma-4-E4B-it across widths {2, 4, 8, 16}).
  bool unqualified_verify_components = false;
  // Whether the target has per-layer side inputs (side.per_layer) or
  // KV-shared attention (attention.dense kv_layer): D-092's bit-for-bit
  // exact_verify is not proved on these (Gemma 4 E2B/E4B).
  bool unproved_exact_verify_components = false;
  // Set by the server from ServingOptions::diagnostic_unqualified_history_rows
  // (a measurement diagnostic, never from configuration or the artifact): an
  // explicit history_rows is taken on an unqualified verify. Never a default.
  bool diagnostic_unqualified_verify = false;
  // Encoding used to compute target_spec; independent of speed calibration.
  std::string kv_cache_encoding = "f16";
  // The alias's recurrent_state_encoding ("" for each component's default),
  // also applied to target_spec.
  std::string recurrent_state_encoding;
  // Actual spec/artifact identities for current component serving. No parsed
  // model is retained. Legacy facts leave these absent.
  // NOLINTBEGIN(readability-redundant-member-init)
  // Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
  // includers.
  std::optional<base::Sha256Digest> target_spec{};
  std::optional<base::Sha256Digest> composed_spec{};
  std::optional<std::uint32_t> composed_draft_vocab{};
  // NOLINTEND(readability-redundant-member-init)
  std::string composed_spec_error;  // ignored when speculation is disabled
  // The target's approval (runtime/approvals.h), by its source identity:
  // its envelope's policy rules and label; null for an unapproved source.
  const Approval* approval = nullptr;
  // The drafter's approval, likewise (null: no drafter, or none approved).
  const Approval* drafter_approval = nullptr;
  // The pipeline its spec says (a stored spec's, else its mapping's).
  spec::PipelineKind pipeline = spec::PipelineKind::kLlm;
  // The artifact's architecture as its manifest records it ("deepseek4", or a
  // native import's checkpoint model type such as "qwen3_8_flash_next"); a composition's
  // models are pipelines (composition is true, architecture empty).
  std::string architecture;
  std::string source_architecture;
  std::string container;
  std::uint32_t vocabulary = 0;
  std::vector<spec::SourceValue> policy_gates;
  bool composition = false;
  bool pair_encoder = false;
  // The checkpoint's trained context (GGUF <architecture>.context_length,
  // config.json max_position_embeddings, or a rope-scaled original), and
  // where it came from.
  std::optional<std::uint64_t> trained_context;
  std::string trained_context_from;
  // Why the stored stage's context is below the checkpoint's declared one
  // (spec::StageContextCause), named in a refusal at that ceiling.
  std::string trained_context_cause;
  // The checkpoint's sampling defaults (GGUF general.sampling.*,
  // generation_config.json), each where kept, and where they came from.
  std::optional<double> temperature;
  std::optional<double> top_p;
  std::optional<std::int64_t> top_k;
  std::optional<double> min_p;
  std::string sampling_from;
  // Admitted stored drafting semantics (architecture is only an overlay key).
  std::string drafter_architecture;
  std::optional<std::uint64_t> drafter_block;
  // Its block's first row is its anchor (BlockDraft::anchor_row: DFlash2's).
  bool drafter_anchor_row = false;
  bool drafter_mtp = false;
  // Qwen MTP selected-head rows: the packed BF16 matrix and matching I32
  // token map limit every request, even a larger nominal draft_vocab.
  std::optional<std::uint32_t> drafter_selected_rows;
  std::optional<std::uint32_t> drafter_head_rows;
  // The runner's context ceiling derived from the spec's stage context /
  // position limits (0: no runner / unsupported).
  std::uint32_t context_ceiling = 0;
  // Whether the target stage contains any routed MoE layer (gates bounded
  // policy rules when unpinned).
  bool has_moe = false;
  // Compact target stage geometry extracted at admission for dynamic
  // DerivePrefillChunk (retains no parsed ModelSpec).
  struct PrefillGeometry {
    bool valid = false;
    std::uint64_t experts = 0;
    std::uint64_t experts_used = 0;
    std::uint64_t hidden = 0;
    std::uint64_t streams = 1;
    std::uint64_t dense_hidden = 0;
    std::uint64_t moe_hidden_x_used = 0;
    std::uint64_t attn_width = 0;
    std::uint64_t max_mask_plane_bytes = 2;
    std::uint64_t selection_row_bytes = 0;
  };
  PrefillGeometry prefill_geometry{};
  // Whether the target's or the drafter's artifact holds FP4 (MXFP4 or
  // NVFP4) weights (HoldsFp4Weights): fp4_activation_encoding's reach.
  // Whether the target's artifact holds block-FP8 weights whose checkpoint
  // declares FP8 activations (HoldsDeclaredFp8Matrices): the reach of
  // fp8_activation_encoding.
  bool target_declared_fp8 = false;
  bool target_fp4_weights = false;
  bool drafter_fp4_weights = false;
  // Whether they hold MXFP4 weights (HoldsMxfp4Weights), MXFP8's reach
  // (G6a): NVFP4-only stages keep Q8_1 under it, and the report says so.
  bool target_mxfp4_weights = false;
  bool drafter_mxfp4_weights = false;
  // Dense weight byte totals from artifact resources (used to derive
  // bandwidth-bound MTP depth_cost_ratio when no calibration or recipe exists).
  std::uint64_t target_weight_bytes = 0;
  std::uint64_t drafter_weight_bytes = 0;
};

// Whether an artifact holds FP4 (MXFP4 or NVFP4) weights, by its tensors'
// stored encodings.
bool HoldsFp4Weights(const artifact::Artifact& artifact);
// Whether it holds MXFP4 weights (Mxfp8Activations' reach).
bool HoldsMxfp4Weights(const artifact::Artifact& artifact);
// Whether it holds NVFP4 weights (dense matrices or expert arrays) whose
// checkpoint declares FP4 activations (ModelOpt W4A4; D-130's carve-out):
// the importer records each such weight as its format's fp4_inputs
// (import/normalize.cc DeclaredFp4Weights, artifact-format.md).
bool HoldsDeclaredFp4Matrices(const artifact::Artifact& artifact);
// Whether it holds block-FP8 (`fp8_scaled`) matrices whose checkpoint
// declares dynamic FP8 activations (HF FineGrainedFP8 activation_scheme;
// the importer records each as its format's fp8_inputs, artifact-format.md;
// slice FP8P): fp8_activation_encoding's reach.
bool HoldsDeclaredFp8Matrices(const artifact::Artifact& artifact);

struct ModelSettings;

// Capability predicates over a model's facts or settings.
bool SupportsSpeculativeDrafting(const ArtifactFacts& facts);
bool SupportsWaveForm(const ArtifactFacts& facts);
bool SupportsWaveCosts(const ArtifactFacts& facts);
bool SupportsMtpDrafting(const ArtifactFacts& facts);

bool SupportsSpeculativeDrafting(const ModelSettings& settings);
bool SupportsWaveForm(const ModelSettings& settings);
bool SupportsWaveCosts(const ModelSettings& settings);
bool SupportsMtpDrafting(const ModelSettings& settings);

// Whether a setting key applies to a model with the given facts or settings.
bool KeyAppliesTo(std::string_view key, const ArtifactFacts& facts);
bool KeyAppliesTo(std::string_view key, const ModelSettings& settings);
bool KeyAppliesTo(const config::ModelKeySpec& spec, const ArtifactFacts& facts);
bool KeyAppliesTo(const config::ModelKeySpec& spec, const ModelSettings& settings);

// An installed artifact, opened and its ID checked (who may change the
// store is the filesystem's business, D-073 as amended on 2026-10-09).
std::expected<artifact::Artifact, std::string> OpenRankArtifact(const std::filesystem::path& store,
                                                                std::string_view base_id,
                                                                std::string_view assignment,
                                                                std::uint32_t rank);

std::expected<artifact::Artifact, std::string> OpenInstalled(const std::filesystem::path& store,
                                                             const std::string& id,
                                                             bool dev_pair = false);

// A file the configuration names, or a record the runtime wrote: opened
// as any file is (links followed), a regular file of at most `limit`
// bytes.
std::expected<std::string, std::string> ReadRegularFile(const std::filesystem::path& path,
                                                        std::size_t limit);

// The opened artifacts and their verified admissions from ReadArtifactFacts /
// ArtifactFactsOf, retained by callers (Server::Start -> ComponentLlmBuild,
// PrintSettings) that continue with the same artifacts rather than opening or
// admitting them a second time.
struct OpenedModelArtifacts {
  OpenedModelArtifacts() = default;
  ~OpenedModelArtifacts() = default;
  OpenedModelArtifacts(const OpenedModelArtifacts&) = delete;
  OpenedModelArtifacts& operator=(const OpenedModelArtifacts&) = delete;
  OpenedModelArtifacts(OpenedModelArtifacts&&) noexcept = default;
  OpenedModelArtifacts& operator=(OpenedModelArtifacts&&) = delete;
  // First: release only after every retained artifact/admission field dies.
  // Published as shared const storage; factories and artifact views retain it.
  std::unique_ptr<StartupArtifactPayment> payment;
  std::optional<artifact::Artifact> target;
  std::optional<ComponentAdmission> target_admission;
  std::optional<artifact::Artifact> drafter;
  std::optional<ComponentDrafterAdmission> drafter_admission;
  std::shared_ptr<const PreparedDrafterComposition> composition;
};

using StartupArtifactFunder =
    std::function<std::expected<std::unique_ptr<StartupArtifactPayment>, std::string>(
        const artifact::Artifact&, const artifact::Artifact*)>;

// Analytical prefill workspace/scratch bound for `chunk_rows` at `context` on
// `spec`'s target stage (overflow-safe, saturates to UINT64_MAX).
std::uint64_t PrefillScratchBound(const spec::ModelSpec& spec, std::uint32_t context,
                                  std::uint32_t chunk_rows, bool rounded_selection = true);

// Dynamically derives the prompt prefill chunk size from `spec`, `context`,
// `free_workspace_budget` (0 = unbounded), and `l2_cache_bytes` (0 = unknown),
// combining:
//   (a) MoE saturation target: bit_ceil(clamp(128 * E / U, 2048, 8192)) for MoE
//       with E/U > 16, else 4096;
//   (b) MoE L2 combine-buffer cap (when experts > 1, l2_cache_bytes > 0, and
//       hidden > 0): keeps the hot [chunk, hidden] BF16 combine buffer within
//       <= 2 * l2_cache_bytes (<= 2 L2 passes in LaunchAffineGroupedCombine),
//       floored to a power of 2 and clamped to a compute-saturation floor >= 1024.
//       Dense models (experts <= 1) have no MoE atomic combine buffer and are
//       not clamped by this bound;
//   (c) 32-bit mask/score plane cap (StagePrefillRows / INT32_MAX, RE-037);
//   (d) largest power-of-2 <= min(chunk_sat, l2_cap, chunk_plane, context) whose
//       PrefillScratchBound <= free_workspace_budget.
std::uint32_t DerivePrefillChunk(const spec::ModelSpec& spec, std::uint32_t context,
                                 std::uint64_t free_workspace_budget = 0,
                                 std::uint64_t l2_cache_bytes = 0);

// The facts of a configured model's artifact and drafter: both opened as
// OpenInstalled does, their stored specs and admissions read once.
std::expected<ArtifactFacts, std::string> ReadArtifactFacts(
    const config::ModelEntry& entry, const std::filesystem::path& store,
    OpenedModelArtifacts* opened_out = nullptr, const StartupArtifactFunder& funder = {},
    bool dev_pair = false);
// The same from an opened artifact (and its drafter's, if any).
std::expected<ArtifactFacts, std::string> ArtifactFactsOf(
    const artifact::Artifact& target, const artifact::Artifact* drafter,
    std::string_view kv_cache_encoding = "f16",
    std::optional<std::uint32_t> draft_vocab = std::nullopt,
    OpenedModelArtifacts* opened_out = nullptr, std::string_view recurrent_state_encoding = {});

// A model's tokenizer and chat template, from its artifact's kept metadata
// (a GGUF's, the first shard's; or tokenizer.json and chat_template.jinja):
// an artifact is self-contained (owner, 2026-11-16), and one that keeps no
// tokenizer is refused, never completed from a source checkpoint. The
// configuration's `tokenizer` and `chat_template` paths, when set, override
// what the artifact keeps (a patched template, a tokenizer experiment).
inline constexpr std::size_t kMaxTokenizerBytes = std::size_t{64} << 20U;
struct ChatAssets {
  enum class Role : std::uint8_t { kChat, kRerank, kModeration };
  Role role(std::string_view architecture) const {
    if (architecture != "qwen3" || !chat_template) return Role::kChat;
    const auto& text = *chat_template;
    if (text.contains("<Instruct>:") && text.contains("<Query>:") && text.contains("<Document>:") &&
        text.contains("Judge whether the Document"))
      return Role::kRerank;
    if (text.contains("<BEGIN SAFETY POLICY>") && text.contains("Safety: Controversial") &&
        text.contains("<BEGIN UNSAFE CONTENT CATEGORIES>") && text.contains("Categories: None"))
      return Role::kModeration;
    return Role::kChat;
  }
  tokenizer::TokenizerSpec spec;
  std::optional<std::string> chat_template;  // none: the model has no chat turns
  // Populated when assets were loaded from a Tekken v15 `tekken.json` with
  // `model_settings_builder` (no `chat_template.jinja` shipped).
  std::optional<tokenizer::TekkenModelSettings> tekken_settings = std::nullopt;
  std::string from;  // where they came from, for messages
};
std::expected<ChatAssets, std::string> ReadChatAssets(const artifact::Artifact& target,
                                                      const config::ModelEntry& entry);

// ------------------------------------------------------------ calibration

// Values measured on this machine for one artifact, device, driver and
// build (runtime/calibration.h reads and writes them); each absent until
// measured.
struct Calibration {
  std::optional<std::uint32_t> prefill_chunk;
  std::optional<std::uint32_t> max_slots;
  std::optional<std::uint32_t> prefill_floor_tok_s;
  std::optional<std::uint32_t> decode_floor_tok_s;
  std::optional<double> recompute_ms_per_token;
  // By width from 1, those measured; the rest unmeasured (0).
  std::array<std::optional<double>, config::kMaxWaveCostWidths> wave_costs{};
  // By width from 1: a greedy probe's measured charge beyond its wave cost,
  // in plain waves (execution/adaptive_wave_mode.h ChargeProbe).
  std::array<std::optional<double>, config::kMaxWaveCostWidths> probe_charges{};
  // By width from 1: the greedy average of tokens a draft-verify wave
  // commits a request (AdaptiveWaveMode::RecordedKept), and a steady greedy
  // plain wave's milliseconds (what a probe is charged against).
  std::array<std::optional<double>, config::kMaxWaveCostWidths> wave_kept{};
  std::array<std::optional<double>, config::kMaxWaveCostWidths> plain_wave_ms{};
  std::optional<double> depth_cost_ratio;
  std::string basis;  // where it was measured, for the log

  bool empty() const {
    return !prefill_chunk && !max_slots && !prefill_floor_tok_s && !decode_floor_tok_s &&
           !recompute_ms_per_token && !depth_cost_ratio &&
           std::ranges::none_of(wave_costs, [](const auto& c) { return c.has_value(); }) &&
           std::ranges::none_of(probe_charges, [](const auto& c) { return c.has_value(); }) &&
           std::ranges::none_of(wave_kept, [](const auto& c) { return c.has_value(); }) &&
           std::ranges::none_of(plain_wave_ms, [](const auto& c) { return c.has_value(); });
  }
};

// ------------------------------------------------------------ settings

struct ModelSettings {
  std::string name;
  std::string architecture;  // empty for a composition
  std::string container;
  bool composition = false;
  bool pair_encoder = false;
  // The serving adapter's kind (a composition's: its stored spec's, the
  // image pipeline when it stores none).
  spec::PipelineKind pipeline = spec::PipelineKind::kLlm;
  bool drafter = false;
  bool drafter_mtp = false;
  // Chosen before calibration from the unchanged speculation setting.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::optional<base::Sha256Digest> bound_spec{};

  // Every LLM.
  Setting<std::string> placement{"auto", SettingSource::kDerived, "automatic device placement"};
  Setting<std::string> indexer_precision{"f16", SettingSource::kDerived, "default index scoring"};
  Setting<std::string> kv_cache_encoding{"f16", SettingSource::kDerived,
                                         "dense-attention state default"};
  // The recurrent (Gated DeltaNet) state's encoding: "default" (each
  // component's own), or the alias's "f32" or "f16" (Q35-C8).
  Setting<std::string> recurrent_state_encoding{"default", SettingSource::kDerived,
                                                "each recurrent component's default"};
  // FP4 weights' tile products (D-130 as amended by G6a): by default MXFP4
  // weights' activations at MXFP8 for the E2M1 x E4M3 block-scaled MMA
  // (planner::ProductPolicy::mxfp8_activations) and NVFP4 weights' at Q8_1;
  // "q8_1" puts every FP4 weight's at Q8_1, and "fp4" is the lossy FP4
  // (W4A4) opt-in (fp4_activations). The value is the alias's choice
  // ("mxfp8" when unset); Fp4Activations and Mxfp8Activations say what each
  // stage takes.
  Setting<std::string> fp4_activation_encoding{
      "mxfp8", SettingSource::kDerived,
      "MXFP4 weights' activations at MXFP8, NVFP4 weights' at Q8_1"};
  // Block-FP8 weights whose checkpoint declares FP8 activations (FP8P): by
  // default their prefill products take the declared W8A8 arithmetic
  // (planner::ProductPolicy::declared_fp8_inputs); "bf16" keeps W8A16 (the
  // BF16 tile products). "fp8" is the default spelled out. No mapping sets
  // it; it has no effect where no served weight declares FP8 activations.
  Setting<std::string> fp8_activation_encoding{
      "fp8", SettingSource::kDerived,
      "declared FP8 activations (W8A8) where the checkpoint declares them"};
  Setting<std::uint32_t> context;
  Setting<bool> speculation;
  Setting<std::uint32_t> yoco_keep_rows{0, SettingSource::kFallback, "exact prompt windows"};
  Setting<std::uint32_t> prefill_chunk;  // before the model caps it at its context
  Setting<std::uint32_t> max_slots;
  Setting<std::uint32_t> prefill_floor_tok_s;
  Setting<std::uint32_t> decode_floor_tok_s;
  Setting<double> recompute_ms_per_token;
  Setting<double> temperature;
  Setting<double> top_p;
  Setting<std::uint32_t> top_k;
  Setting<double> min_p;
  // The reasoning markers' texts, each a token of the vocabulary; empty:
  // none. Resolved when the tokenizer is read (ResolveReasoning).
  Setting<std::string> reasoning_start;
  Setting<std::string> reasoning_end;
  // The default chat_template_kwargs, a JSON object as written ("": none); a
  // request's own entries win name by name (CTK).
  Setting<std::string> chat_template_kwargs;
  // Model switching (D-069; config::Switching): the model's override, else
  // [client]'s. The chat route's scheduler reads them from the entry
  // (config::ModelEntry::switching); here for the settings listing.
  Setting<std::string> switching_policy;
  Setting<std::uint32_t> model_turn_seconds;
  Setting<std::uint32_t> minimum_run_seconds;
  Setting<std::uint32_t> max_switch_pauses;
  // The highest request class its clients' hints may give (D-069, D-042).
  Setting<std::string> max_request_class;
  Setting<std::uint32_t> draft_rows;
  // Without a drafter: drafts copied from the request's own history (0: off).
  Setting<std::uint32_t> history_rows;
  // D-092's exact verify: each verify row computes what its one-row decode
  // step computes, bit for bit (row-invariant plans; slower); off by default.
  Setting<bool> exact_verify;
  // Adaptive waves (execution/adaptive_wave_mode.h; the speed policy).
  Setting<config::WaveForm> wave_form;
  Setting<std::vector<double>> wave_costs;  // widths 1 up
  // How many leading widths the owner overrides. The resolved vector alone
  // cannot distinguish equal fallback-valued prefixes that hide different
  // calibrated widths. Internal dependency metadata, not another setting.
  std::size_t wave_costs_override_count = 0;
  // Whether this model's GGUF verify path is D-092 exact-verify qualified
  // (Gemma 3 4B, Gemma 4 26B-A4B and 31B): greedy speculative cohorts keep
  // uniform verify-mode attention rather than mixing explored kPlain waves.
  bool exact_verify_qualified = false;
  // A probe's charge by width from 1 (0: measured in service), recorded or
  // configured; it holds until the service's own first charged pair.
  Setting<std::vector<double>> probe_charges;
  // The greedy average and plain wave time a service starts from, by width
  // from 1 (0: measured in service), recorded or configured.
  Setting<std::vector<double>> wave_kept;
  Setting<std::vector<double>> plain_wave_ms;
  // MTP waves (ServingRecipe::mtp_waves).
  Setting<std::uint32_t> draft_vocab;
  Setting<double> depth_cost_ratio;
  Setting<std::uint32_t> shared_wave_depth;
  Setting<std::uint32_t> draft_wave_max;
  Setting<bool> wave_lanes;
  // A vision LLM's JPEG decode at a reduced DCT scale (P3a-3c,
  // chat::ImageDecodeOptions): lossy against the reference's full decode.
  Setting<bool> image_reduced_decode;
  Setting<std::uint32_t> wave_read_align;
  Setting<std::uint32_t> wave_read_buckets;
  Setting<double> min_draft_confidence;
  // A composition (the image pipeline).
  Setting<std::uint32_t> image_size;
  Setting<std::uint32_t> image_steps;

  // Overrides the model's architecture does not use: ignored, each with
  // why, for the log.
  std::vector<std::string> ignored;
  // Overrides past an approved checkpoint's qualified envelope: served,
  // each with why, for the log (D-119).
  std::vector<std::string> warnings;

  // One setting as listed: its key (ModelKeys'), value, source and basis.
  struct Line {
    std::string_view key;
    std::string value;
    SettingSource source = SettingSource::kFallback;
    std::string basis;
  };
  // Every setting the model uses, in ModelKeys' order.
  std::vector<Line> Lines() const;
  // The settings on one line, "key=value (source)" each, for the log (the
  // ignored overrides are logged on their own).
  std::string Summary() const;
};

// Whether a stage's products of FP4 weights take FP4 (W4A4) activations
// (planner::ProductPolicy::fp4_activations, D-130), from the alias's
// `choice` (ModelSettings::fp4_activation_encoding): an explicit "fp4"
// sets it for every stage and an explicit "q8_1" for none; unset, only a
// drafter stage keeps FP4 (its numerics change acceptance and speed, never
// a token). Never set where it has no effect, so it leaves the plan and
// contract identity alone: on a stage without FP4 weights, or a device
// without FP4 tensor cores.
bool Fp4Activations(const Setting<std::string>& choice, bool drafter_stage, bool fp4_weights,
                    bool fp4_device);

// Whether a stage's block-FP8 products take the checkpoint's declared FP8
// activations (planner::ProductPolicy::declared_fp8_inputs; FP8P), from the
// alias's `choice` (ModelSettings::fp8_activation_encoding): on unless it is
// "bf16". Never set where it has no effect, so it leaves the plan and
// contract identity alone: on an artifact that declares no FP8 activations,
// or a device other than the GB10 (sm_121a's FP8 MMA).
bool DeclaredFp8Inputs(const Setting<std::string>& choice, bool declared_fp8, bool fp8_device);

// Whether a stage's products of MXFP4 weights take MXFP8 activations for
// the E2M1 x E4M3 block-scaled MMA (planner::ProductPolicy::
// mxfp8_activations, D-130 as amended by G6a): an explicit "mxfp8" sets it
// for every stage, an explicit "q8_1" or "fp4" for none; unset, every stage
// but a drafter (which keeps FP4, Fp4Activations). Never set where it has
// no effect (no FP4 weights, or a device without FP4 tensor cores). NVFP4
// weights' products keep Q8_1 under it (the atom takes E8M0 scales per 32,
// not NVFP4's E4M3 per 16), so the lowering requests it on MXFP4 only.
// `fp4_weights`: the stage's artifact holds MXFP4 weights (HoldsMxfp4Weights).
bool Mxfp8Activations(const Setting<std::string>& choice, bool drafter_stage, bool fp4_weights,
                      bool fp4_device);

// The settings of `entry`, whose artifacts say `facts`, with `calibration`
// (null: none recorded); `plain` (the commands' --plain) turns speculation
// off. Refused, saying why, when an override is outside what the artifact
// allows: a context beyond the checkpoint's ceiling, more drafts than the
// drafter proposes. The reasoning markers stay unresolved (their fallback,
// none) until ResolveReasoning.
// trained_max is an internal qualification hook: the runner's ceiling is the
// checkpoint's trained maximum, which its metadata must state (its recipe's
// owner bounds still apply).
std::expected<ModelSettings, std::string> ResolveSettings(const config::ModelEntry& entry,
                                                          const ArtifactFacts& facts,
                                                          const Calibration* calibration,
                                                          bool plain, bool trained_max = false,
                                                          std::uint64_t l2_cache_bytes = 0);

// An architecture's serving recipe (its mapping's; spec/mapping.h); null:
// none is served.
const spec::ServingRecipe* RecipeOf(std::string_view architecture, std::string_view container = {});

// The reasoning markers once the vocabulary is known (`find`: a token's ID
// by its exact text): each override, which must be a token of it (empty:
// none); else derived, "<think>" and "</think>" where the vocabulary has
// both; else none.
using FindToken = std::function<std::optional<std::int32_t>(std::string_view)>;
struct ReasoningSettings {
  Setting<std::string> start, end;
};
std::expected<ReasoningSettings, std::string> ResolveReasoning(const config::ModelEntry& entry,
                                                               const FindToken& find);
std::expected<void, std::string> ResolveReasoning(ModelSettings& settings,
                                                  const config::ModelEntry& entry,
                                                  const FindToken& find);

// `llmp-runtime settings`: every configured model's settings resolved
// (its artifacts, tokenizer and calibration record read), printed to
// `out` as a table, or with `json` one JSON object; problems to `log`.
// It reads and never writes, takes no process lock (a
// running service's settings can be listed beside it) and creates no
// device context. Returns the process's exit status: 1 if any model's
// could not be.
int PrintSettings(const config::NodeConfig& config, bool json, std::FILE* out, std::FILE* log,
                  std::uint64_t l2_cache_bytes = 0);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_MODEL_SETTINGS_H_
