// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The runtime's serving commands (D-096; docs/runtime-serving.md): after the
// startup steps (runtime.h), instead of waiting as the service does, the
// process registers the configured models on its node and runs one command
// in its own process, then stops:
//
//   chat        each --turn MODEL TEXT in order: the model made resident
//               (a full swap when another is), the text rendered as the next
//               user message of that model's conversation with its chat
//               template, and a reply generated (speculatively where the
//               model has a drafter), printed with the swap's parts and the
//               turn's speeds;
//   swap-table  M3's swap table (docs/plan.md): every ordered pair of the
//               configured models, or those named, A→B→A in this process,
//               first use and prepared, with 8K and 0 tokens of saved
//               context, each part of each swap timed, the endpoints and
//               checks of plan.md's table.
//
// Both are local: they run in the runtime's own process, holding its
// process lock, and open no listener (D-014). Parsing is vendor-free; the
// commands themselves need a CUDA build (serving.h).
//
//   settings    every configured model's settings as registration resolves
//               them (D-103, model_settings.h), each with its source; with
//               --json one JSON object. It only reads the configuration,
//               the installed artifacts and the calibration records: no
//               process lock (so it runs beside the service), no device
//               context or memory, any build.

#ifndef LLMP_RUNTIME_COMMANDS_H_
#define LLMP_RUNTIME_COMMANDS_H_

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config/node_config.h"
#include "config/storage_roles.h"

namespace llmp::runtime {

struct PreparedImageGeneration;

// The commands' turns, texts and pairs have no count or byte caps of their
// own (D-102): the command line's own limits bound them (Linux: an argument
// of at most 128 KiB, all of them at most a quarter of the stack limit),
// and --max-tokens and --context-tokens are checked against the model's
// context when they run. The image prompt keeps its bound until the image
// pipeline's own sizes are settled (M3.5's image work).
inline constexpr std::size_t kMaxImagePromptBytes = std::size_t{64} << 10U;
inline constexpr std::string_view kDefaultImagePrompt =
    "A red ceramic teapot on a plain wooden table, soft daylight, no text.";
inline constexpr std::string_view kDefaultShortPrompt =
    "What is the capital of France? Answer in one sentence.";

enum class Command : std::uint8_t { kService, kChat, kSwapTable, kSettings };

struct Turn {
  std::string model;
  std::string text;
};

// What every serving command shares.
// NOLINTNEXTLINE(clang-analyzer-optin.performance.Padding)
struct ServingOptions {
  // Decode plainly even where a model has a drafter.
  bool plain = false;
  // Debug: detailed plan records once per paid cache installation.
  bool debug_plans = false;
  // Bounded startup kernel micro-tuner (Wave 8 Slice 2): races on a model's
  // first load (< 50 ms) and records its result in the state directory for
  // later starts to reuse; --no-autotune disables it cleanly.
  bool autotune = true;
  // Internal matched common-path measurement candidates, default off.
  bool diagnostic_mixed_causal = false, diagnostic_mixed_outputs = false;
  // Internal default-off experiment, only with the paid shared service route.
  bool diagnostic_capture_first_verify = false;
  // NOLINTBEGIN(readability-redundant-member-init)
  // Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
  // includers.
  // Internal: a drafter stage's planning policy in place of its mapping's
  // (ComponentBuildOptions::drafter_policy), absent from CLI/TOML/HTTP.
  std::optional<std::string> diagnostic_drafter_policy{};
  // Internal matched target candidate policy, from the paid diagnostic
  // environment only; absent from CLI/TOML/HTTP and never a quality grant.
  std::optional<std::string> diagnostic_target_policy{};
  // Internal matched A/B: every LLM stage's prompt chunks alone (true) or
  // joined where its components allow (false), in place of its admitted
  // rule's; the service's LLMP_DIAGNOSTIC_PROMPTS_ALONE=1|0. Absent from
  // CLI/TOML/HTTP.
  std::optional<bool> diagnostic_prompts_alone{};
  // Internal matched A/B: every LLM stage's joined prompt step bound in rows
  // (0: unbounded) in place of its admitted rule's `joined_prompt_rows`; the
  // service's LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS=N. Absent from CLI/TOML/HTTP.
  std::optional<std::uint32_t> diagnostic_joined_prompt_rows{};
  // Internal matched A/B: attention.mla's prompt form, "absorbed", "measured"
  // (the default) or "expanded" (planner/pattern.h mla_expanded_prefill); the
  // service's LLMP_DIAGNOSTIC_MLA_PREFILL. Absent from CLI/TOML/HTTP.
  std::optional<std::string> diagnostic_mla_prefill{};
  // Internal matched A/B (slice P4b's S2): an audio encoder's clip in one
  // wrap (true) or each window in its own (false), in place of its spec's
  // audio.input `wrap`. Absent from CLI/TOML/HTTP.
  std::optional<bool> diagnostic_audio_wrap_clip{};
  // NOLINTEND(readability-redundant-member-init)
  // Internal prepared-image migration route, absent from CLI/TOML/HTTP. Each
  // owner was paid on this Server's stopped node; legacy defaults are unchanged.
  std::vector<std::shared_ptr<const PreparedImageGeneration>> diagnostic_prepared_images;
  // Prepaid host compiler/result allowance for bounded startup screens, in
  // place of the default automatic payment. Cataloged before artifact
  // metadata or Setup, retained until node death. Requires a known physical
  // budget cap; zero selects the automatic payment (Server::Start).
  std::uint64_t diagnostic_startup_host_bytes = 0;
  // The automatic payment (a parser loan, then each alias's actual source
  // construction), which zero startup bytes select anyway; the service's
  // LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES=auto.
  bool diagnostic_auto_startup = false;
  // The image pipeline's generation, fixed when it registers (this slice's
  // image runner takes its prompt at setup): its prompt, and its initial
  // latents (BF16, the reference's for its seed), without which an image
  // model is not registered.
  std::string image_prompt{kDefaultImagePrompt};
  std::filesystem::path image_noise;
  // A JSON report of every number, written at the end (optional). It holds
  // prompts' token counts and the generated text only for chat.
  std::filesystem::path report;
  // Configuration source metadata for live reload (SIGHUP / POST /llmp/v1/reload).
  std::filesystem::path config_path;
  std::filesystem::path anchor_path;
  bool config_optional = true;
  // Conversations kept across a restart (D-105): the service keeps them;
  // the commands, which measure from a known start, leave what the service
  // kept alone and spill to unnamed files as before.
  bool keep_conversations = false;
  // Internal maximum-context qualification only; no config/CLI/HTTP route:
  // a context up to the checkpoint's trained maximum (ResolveSettings).
  bool trained_max_context = false;
  // Swaps' handoff evictions keep backing mapped until a load takes it
  // (engine::NodeSettings::lazy_handoff); off is an internal override for
  // matched controls only.
  bool lazy_handoff = true;
  // The whole-model control arm (D-036, D-055), internal for matched
  // controls only, not a product mode: every swap and first load evicts all
  // of every other model's resident weights through the same swap
  // transaction, as M3's whole-model swap did, so partial eviction (the
  // default, D-008) is measured against it.
  bool whole_model_control = false;
  // The time-slicing control arm (M6 P4), internal for matched controls,
  // the swap table (`swap-table` sets it: its rows measure swaps) and the
  // swap's own tests only, not a product mode: every activation swaps, as
  // before co-resident placements, so a placement that fits beside the
  // active models is measured against sending them out.
  bool single_resident_control = false;
  // Overlapped concurrent cohorts (M6 P4b, P4c), internal for measurements
  // and tests only, not a product mode: each LLM beside another maps a
  // workspace of its own, and a request for another active model runs as a
  // lane of its own; the lanes' units run together, each lane's step in
  // flight on its model's stream beside the others' (NodeBackend::
  // AdvanceOverlapped). Off, a request for another active model waits for
  // its model's turn (P4a's switch between co-resident cohorts).
  bool overlapped_lanes = false;
  // A co-resident switch to a model whose whole closure stayed resident
  // skips its after-load checks and prewarm (M6 P4b; its places are still
  // checked). Internal, a measurement arm only, off by default: it missed
  // its rule-11 bounds against P4a's full switch on GB10 (P4b2, n = 8: the
  // warm end-to-end cell unresolved; the cold cell, a switch back after the
  // reclaim order took the model's plans, 3.4x faster without the prewarm;
  // docs/experiments/concurrent-cohorts).
  bool coresident_switch_skip = false;
  // A swap's prewarm (the incoming model's plans and graphs for its
  // canonical shapes) taken off the request's path (M6 P5): the swap ends
  // after its checks, the request's own units lower only what they use,
  // and the prewarm runs once the node is idle, stopping at the first
  // arrival (resumed at the next idle time while the model stays
  // resident). A first load with no model resident still prewarms inside
  // its activation. Off: every activation prewarms before its first unit.
  // On by default since M6 P5b2 (P5's pre-registered rule at n = 4 on three
  // GB10 shapes, docs/experiments/m6-p5-swap-pipelining/); off only as the
  // matched arm (LLMP_DIAGNOSTIC_DEFERRED_PREWARM=0).
  bool deferred_prewarm = true;
  // Per-layer swap overlap (M6 P5c2; D-008): partition incoming closures into
  // first-use load groups (workspace, state, runtime, prelude, layer 0..L-1,
  // head, aux), commit early once the prefix is resident, and run the first
  // prefill unit layer-sliced waiting on per-group completion. Off by default
  // until ABBA gate decides (LLMP_DIAGNOSTIC_PER_LAYER_SWAP_OVERLAP=1).
  bool per_layer_swap_overlap = false;
  // Drafter-last loading and reclaim (M6 P5b4; D-008/D-090): for models with
  // separate drafter weight sets (e.g. DSpark, external MTP), omit drafter
  // weights from the target's activation closure so the target commits and
  // serves its first token without waiting for the drafter, keep speculation
  // disabled until the drafter lands asynchronously and validates, and rank
  // idle drafter weights ahead of their target's weights in the reclaim order.
  // Off by default until ABBA gate decides (LLMP_DIAGNOSTIC_DEFERRED_DRAFTER=1).
  bool deferred_drafter = false;
  // Internal budget ceiling only; no production config/CLI option. Admission
  // selects at most the ordinary dynamic budget, with required footprint intact.
  // Matched controls must record the actual selected capacity of each arm.
  // Unset, startup's execution cap is the node's measured headroom.
  std::optional<std::uint64_t> diagnostic_budget_cap_bytes;
  // The weight files the node keeps open at most, internal for tests only:
  // unset, half the descriptors the runtime keeps for itself beside the
  // chat route's connections (kReservedFiles), the rest for artifact
  // directories, spill files and the node's own.
  std::optional<std::size_t> diagnostic_weight_file_reserve;
  // The shared workspace's mode (Server::Start): unset, resident for the
  // node's life when it fits beside the largest model's weights under the
  // guard, else paged with the active model; true or false forces paged or
  // resident. Internal, for tests and matched controls only.
  std::optional<bool> pageable_workspace;
  // engine::NodeSettings::zero_state and handle_reserve; internal
  // overrides for matched controls only.
  bool zero_state = true;
  std::optional<std::size_t> handle_reserve;  // unset: the node's default
  // Serving prompt prediction and state preparation; internal matched-control
  // overrides, no public setting or output-policy change.
  bool prefill_lookahead = true;
  bool prepare_state = true;
  // Unset selects ordinary non-speculative prefill only; required-stream
  // drafter consumers remain explicit opt-ins.
  std::optional<bool> state_only_prefill;
  // Gate-only (owner, 2026-10-09): the component engine's models save no
  // turn checkpoint (Llm::set_turn_checkpoints), so M3.6's speed gate
  // compares equal work with a baseline whose M3 classes never saved one
  // (docs/experiments/m36-baselines/README.md). Kept for later families'
  // gates. Absent from configuration; the service sets it from
  // LLMP_DIAGNOSTIC_SKIP_TURN_CHECKPOINTS=1, as its test hooks.
  bool diagnostic_skip_turn_checkpoints = false;
  // A measurement diagnostic (slice IMGB): the most images an image batch
  // takes (1: one image at a time, the sequential arm); 0 leaves the
  // pipeline's own capacity. Absent from configuration; the service sets it
  // from LLMP_DIAGNOSTIC_IMAGE_BATCH.
  std::uint32_t diagnostic_image_batch = 0;
  // A test diagnostic (slice P3a): every LLM set up for injected rows
  // (ComponentBuildOptions::injected_prompts), so Branch::BeginMediaPrompt
  // takes an encoder's rows; the chat route does not read it.
  bool diagnostic_injected_prompts = false;
  // A test hook only (NodeSettings::hold_reads, cancellable): while the flag
  // is set the node's storage reads hang, so a hang test reaches rung 1 at a
  // chosen read (a vision LLM's encoder page-in). Never set by the service.
  const std::atomic<bool>* diagnostic_hold_reads = nullptr;
  // A test hook only (NodeSettings::hold_steps): while the flag is set a
  // step's fence reads as pending, so a hang test reaches rung 1 in a
  // chosen unit's step waits. Never set by the service.
  const std::atomic<bool>* diagnostic_hold_steps = nullptr;
  // The drafter calibration screen's per-verify records
  // (Llm::set_draft_calibration_log; docs/experiments/m35-dspark-confidence-budget):
  // a directory, in which each model with a drafter appends
  // <model>.draft-calibration.jsonl (confidences and accepted counts only).
  // Absent from configuration; the service sets it from
  // LLMP_DIAGNOSTIC_DRAFT_CALIBRATION.
  std::filesystem::path diagnostic_draft_calibration;
  // HDraft-b's side measurement (Llm::set_history_probe_log): a directory,
  // in which each model with a drafter appends <model>.history-probe.txt,
  // per unit what the history-copy rule would propose at its anchor and the
  // drafter's kept count (counts only, never tokens). Absent from
  // configuration; the service sets it from LLMP_DIAGNOSTIC_HISTORY_PROBE.
  std::filesystem::path diagnostic_history_probe;
  // Confidence-budgeted verification's matched screen
  // (Llm::set_confidence_budget_costs): each width's measured waves,
  // "W:R=cost,R=cost;W:..." (draft rows verified in all, a wave's cost in
  // any unit).
  // Absent from configuration; the service sets it from
  // LLMP_DIAGNOSTIC_CONFIDENCE_BUDGET.
  std::string diagnostic_confidence_budget;
  // A measurement diagnostic (slice S3g; docs/experiments/
  // m35-history-copy-drafts, section 10): an explicit `history_rows` is taken
  // on a recipe whose multi-row verify is not qualified, so its quality gate
  // can measure it (ArtifactFacts::diagnostic_unqualified_verify). Never a
  // default. Absent from configuration; the service sets it from
  // LLMP_DIAGNOSTIC_UNQUALIFIED_HISTORY_ROWS=1.
  bool diagnostic_unqualified_history_rows = false;
  // SampSpec's measurement arms (Llm::SampledSpeculation): "device", "host"
  // or "plain" for every LLM's sampled owners. Absent from configuration;
  // the service sets it from LLMP_DIAGNOSTIC_SAMPLED_SPECULATION.
  std::string diagnostic_sampled_speculation;
};

struct ChatOptions {
  std::vector<Turn> turns;
  std::uint32_t max_tokens = 256;
  bool ignore_stop = false;  // generate max_tokens whatever the stop tokens
  bool fresh = false;        // every turn starts a new conversation
};

struct SwapTableOptions {
  // Ordered pairs of configured models' names; empty: every ordered pair.
  std::vector<std::pair<std::string, std::string>> pairs;
  std::filesystem::path context_text;  // an LLM A's context, tokenized by A
  std::uint32_t context_tokens = 8192;
  std::uint32_t continue_tokens = 16;
  std::uint32_t cycles = 2;  // the first is first use, the rest prepared
  bool zero_context = true;
  bool handoff = true;
  std::string short_prompt{kDefaultShortPrompt};  // an LLM B's, from a cleared state
  std::string image_expect;                       // the image's pixels' SHA-256, if known
};

struct CommandOptions {
  Command command = Command::kService;
  ServingOptions serving;
  ChatOptions chat;
  SwapTableOptions table;
  bool json = false;  // settings --json
};

// Internal supervised service qualification only. The startup bytes and node
// cap are both absent or both valid; an optional first-Verify capture
// selector requires that pair. Refusal leaves options unchanged. Funding is
// derived and source/config-bound by the caller before starting the process.
std::expected<void, std::string> ApplyServiceDiagnostics(
    ServingOptions& options, std::optional<std::string_view> startup_bytes,
    std::optional<std::string_view> node_cap,
    std::optional<std::string_view> capture_first_verify = std::nullopt);

// Reads the same internal diagnostic tuple before either HTTP or local serving
// constructs its Server. Preserves caller-selected command options.
std::expected<void, std::string> ApplyServiceDiagnosticEnvironment(ServingOptions& options);

// Parses a command's arguments (after its name).
std::expected<CommandOptions, std::string> ParseCommand(std::string_view name,
                                                        std::span<const std::string_view> args);

// The commands' usage text.
extern const std::string_view kCommandUsage;

// Runs a serving command once the startup steps have passed: registers the
// configured models on the node, runs the command (its output to `out`,
// the runtime's log lines to `log`), and tears the node down. Returns the
// process's exit status (runtime.h). A build without CUDA refuses.
int RunServing(const config::NodeConfig& config, const config::RuntimeRoles& roles,
               const CommandOptions& command, std::FILE* out, std::FILE* log);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_COMMANDS_H_
