// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The chat listener's Prometheus `/metrics` data (D-044; docs/plan.md M6
// "vLLM-compatible Prometheus `/metrics` for sparkDash";
// docs/runtime-serving.md#metrics): a plain-data snapshot of counts per
// configured model alias and of the node, the driver's single-writer
// handoff of it to the I/O thread, and its rendering as Prometheus text
// format 0.0.4. Vendor-free.
//
// - Writer. The driver (the node's one driver thread) owns a Metrics: it
//   registers each LLM alias once, adds to the live values at their sources
//   and Publishes at each completed unit. Publish copies the live values
//   into a new immutable Snapshot and swaps it in under a mutex held only
//   for the pointer swap; Latest, on any thread, copies the pointer under
//   the same mutex. The reader never waits on the driver's work and takes
//   no catalog or scheduler lock (D-007).
// - Labels are bounded: `model_name` is a registered alias (the
//   configuration's `[models]`), never a request's field; a hook with an
//   unregistered name finds nothing (Find returns null). Every registered
//   alias's series are written whether or not its model is resident, so
//   counters never vanish across swaps.
// - Counts, alias names, the build version and fixed memory-part names
//   only: no request or output text can reach the output (D-014).
// - vLLM names only where the meaning matches vLLM's. Names, types, HELP
//   text and histogram buckets follow vLLM's `vllm/v1/metrics/loggers.py`,
//   `buckets.py` and `vllm/v1/spec_decode/metrics.py` at commit
//   7ba3df63cbe2e3e7aca19074bed2958311f46400 (main, 2026-09-28). vLLM also
//   labels `engine` (its engine-core index); llmpalooza has no such index
//   and writes `model_name` only. Not published under vLLM names (meanings
//   differ): `num_preemptions`, `cache_config_info`, `iteration_tokens_total`.

#ifndef LLMP_RUNTIME_METRICS_H_
#define LLMP_RUNTIME_METRICS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llmp::runtime::metrics {

// vLLM's TIME_TO_FIRST_TOKEN_BUCKETS and INTER_TOKEN_LATENCY_BUCKETS
// (buckets.py at the commit above), in seconds.
inline constexpr std::array<double, 22> kTimeToFirstTokenBuckets{
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1,  0.25,  0.5,   0.75,
    1.0,   2.5,   5.0,  7.5,  10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0};
inline constexpr std::array<double, 19> kInterTokenLatencyBuckets{
    0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2,  0.3,  0.4, 0.5,
    0.75, 1.0,   2.5,  5.0,   7.5, 10.0, 20.0, 40.0, 80.0};
// llmpalooza's own, for llmp_swap_seconds: a measured Spark swap takes
// seconds (docs/experiments/fast-swap/baselines.md); a slow disk minutes.
inline constexpr std::array<double, 13> kSwapBuckets{0.1,  0.25, 0.5,  1.0,   2.5,   5.0,  10.0,
                                                     20.0, 40.0, 80.0, 160.0, 320.0, 640.0};

// A histogram over fixed upper bounds (ascending, finite; +Inf implied).
class Histogram {
 public:
  explicit Histogram(std::span<const double> bounds);
  // `value` must be finite and not negative (a duration: fatal otherwise).
  void Observe(double value);
  std::span<const double> bounds() const { return bounds_; }
  // Per bucket, not cumulative: counts()[i] holds values in
  // (bounds()[i-1], bounds()[i]]; the last, values above every bound.
  std::span<const std::uint64_t> counts() const { return counts_; }
  double sum() const { return sum_; }
  std::uint64_t count() const { return count_; }

 private:
  std::vector<double> bounds_;  // owned: a snapshot never borrows
  std::vector<std::uint64_t> counts_;
  double sum_ = 0;
  std::uint64_t count_ = 0;
};

// Parts of a completed request's time (M6 S2, request_breakdown.h), each
// llmp_request_part_seconds{part=...}.
enum class RequestPart : std::uint8_t {
  kQueue,       // arrival to first taken up
  kPaging,      // swaps and its own state's spills and restores, while admitted
  kFirstToken,  // device units it took part in, through its first token
  kPaused,      // set aside: queued again after a yield, or preempted in its cohort
  kCount,
};
inline constexpr std::size_t kRequestParts = static_cast<std::size_t>(RequestPart::kCount);
std::string_view RequestPartName(RequestPart part);

// One registered LLM alias's series. Counters only ever grow; the source
// named beside each is where its count arises (docs/runtime-serving.md#metrics).
struct ModelSeries {
  explicit ModelSeries(std::string alias_in) : alias(std::move(alias_in)) {}
  std::string alias;  // the `model_name` label

  // vllm:prompt_tokens_total: reused tokens at admission, then each
  // prefill chunk's rows as it completes.
  std::uint64_t prompt_tokens = 0;
  // vllm:prefix_cache_queries_total / _hits_total (tokens): the turn's
  // prompt tokens and its reused tokens, at admission.
  std::uint64_t prefix_cache_queries = 0;
  std::uint64_t prefix_cache_hits = 0;
  // vllm:generation_tokens_total: tokens each unit commits.
  std::uint64_t generation_tokens = 0;
  // vllm:spec_decode_num_drafts_total / _num_draft_tokens_total /
  // _num_accepted_tokens_total: Llm::Counts' drafts (units that proposed
  // any), drafted, accepted.
  std::uint64_t spec_decode_drafts = 0;
  std::uint64_t spec_decode_draft_tokens = 0;
  std::uint64_t spec_decode_accepted_tokens = 0;
  // vllm:num_requests_running / _waiting (gauges).
  std::uint64_t requests_running = 0;
  std::uint64_t requests_waiting = 0;
  // vllm:kv_cache_usage_perc (gauge, 0–1); no sample without live state.
  std::optional<double> kv_cache_usage;
  // vllm:time_to_first_token_seconds, vllm:inter_token_latency_seconds.
  Histogram time_to_first_token{kTimeToFirstTokenBuckets};
  Histogram inter_token_latency{kInterTokenLatencyBuckets};
  // llmp_request_part_seconds{part}: each completed (200) request's parts,
  // on vLLM's time-to-first-token buckets (they are parts of it).
  std::array<Histogram, kRequestParts> request_parts{
      Histogram{kTimeToFirstTokenBuckets}, Histogram{kTimeToFirstTokenBuckets},
      Histogram{kTimeToFirstTokenBuckets}, Histogram{kTimeToFirstTokenBuckets}};
  Histogram& request_part(RequestPart part) {
    return request_parts[static_cast<std::size_t>(part)];
  }

  // llmp_model_resident (gauge, 0 or 1).
  bool resident = false;
  // llmp_spills_total, llmp_spilled_bytes_total, llmp_spill_seconds_total,
  // llmp_restores_total, llmp_restored_bytes_total,
  // llmp_restore_seconds_total: Llm::SpillStats.
  std::uint64_t spills = 0;
  std::uint64_t spilled_bytes = 0;
  double spill_seconds = 0;
  std::uint64_t restores = 0;
  std::uint64_t restored_bytes = 0;
  double restore_seconds = 0;
};

// Parts of the node budget, each llmp_memory_charged_bytes{part=...}.
enum class MemoryPart : std::uint8_t {
  kFixed,      // Server::fixed_bytes()
  kWorkspace,  // Server::workspace_bytes()
  kPlanFloor,  // Server::plan_floor_bytes()
  kRequest,    // PagedNode::request_charged()
  kToken,      // PagedNode::token_charged()
  kCount,
};
std::string_view MemoryPartName(MemoryPart part);

// The node's series.
struct NodeSeries {
  // Active non-LLM pipelines have no token series. Published with the same snapshot.
  std::vector<std::string> active_pipelines;
  std::string version;                   // llmp_build_info{version}
  std::uint64_t request_yields = 0;      // llmp_request_yields_total
  std::uint64_t swaps = 0;               // llmp_swaps_total
  Histogram swap_seconds{kSwapBuckets};  // llmp_swap_seconds (SwapParts::total)
  std::uint64_t swap_read_bytes = 0;     // llmp_swap_read_bytes_total (SwapParts::read_bytes)
  std::uint64_t page_in_events = 0;      // llmp_page_in_events_total
  // llmp_spill_write_bytes_total: every byte of a spill write retired
  // whole (D-055 as amended 2026-12-17), counted once by the spill write
  // budget: the entry spill store's slots and the conversations'
  // write-backs (a spill's or a swap's).
  std::uint64_t spill_write_bytes = 0;
  std::uint64_t budget_bytes = 0;  // llmp_memory_budget_bytes (Server::budget())
  std::array<std::uint64_t, static_cast<std::size_t>(MemoryPart::kCount)> charged_bytes{};
};

struct Snapshot {
  NodeSeries node;
  std::vector<ModelSeries> models;  // in registration order
};

// Prometheus text format 0.0.4 (Content-Type
// `text/plain; version=0.0.4; charset=utf-8`).
std::string Render(const Snapshot& snapshot);
inline constexpr std::string_view kContentType = "text/plain; version=0.0.4; charset=utf-8";

// The driver's live values and their handoff (see the top of the file).
class Metrics {
 public:
  explicit Metrics(std::string version);
  Metrics(const Metrics&) = delete;
  Metrics& operator=(const Metrics&) = delete;

  // Driver only. Registers an LLM alias (idempotent): its series exist
  // from now on, in every snapshot.
  void Register(std::string_view alias);
  // Driver only. The alias's live series, null if unregistered; valid
  // until the next Register (look it up at the hook, never keep it).
  ModelSeries* Find(std::string_view alias);
  // Driver only: every registered alias's live series (valid as Find's).
  std::span<ModelSeries> models() { return live_.models; }
  NodeSeries& node() { return live_.node; }
  // Driver only: publishes the live values.
  void Publish();

  // Any thread: the last published snapshot (never null: an empty one
  // with the version before the first Publish).
  std::shared_ptr<const Snapshot> Latest() const;

 private:
  Snapshot live_;
  mutable std::mutex mutex_;  // guards published_ only, for a pointer copy
  std::shared_ptr<const Snapshot> published_;
};

}  // namespace llmp::runtime::metrics

#endif  // LLMP_RUNTIME_METRICS_H_
