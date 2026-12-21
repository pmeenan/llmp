// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// `btop`-style live console monitor (`llmp top`) backed by `/metrics`,
// `/llmp/v1/status` (fallback `/llmp/v1/node/status`), and vendor-neutral
// device telemetry (`providers::ProbeDeviceTelemetry()`).

#ifndef LLMP_CLI_TOP_H_
#define LLMP_CLI_TOP_H_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "providers/device_probe.h"

namespace llmp::cli {

struct TopModelMetrics {
  std::string name;
  bool resident = false;
  bool has_resident_metric = false;
  std::uint64_t requests_running = 0;
  std::uint64_t requests_waiting = 0;
  std::uint64_t prompt_tokens = 0;
  std::uint64_t generation_tokens = 0;
  std::uint64_t prefix_cache_queries = 0;
  std::uint64_t prefix_cache_hits = 0;
  std::optional<double> kv_cache_usage_ratio;  // 0.0 .. 1.0
  double ttft_sum_s = 0.0;
  double ttft_count = 0.0;
  double itl_sum_s = 0.0;
  double itl_count = 0.0;
  std::uint64_t spills = 0;
  std::uint64_t spilled_bytes = 0;
  std::uint64_t restores = 0;
  std::uint64_t restored_bytes = 0;
};

struct TopMetrics {
  std::string version;
  std::uint64_t memory_budget_bytes = 0;
  std::uint64_t memory_weights_bytes = 0;
  std::uint64_t memory_state_bytes = 0;
  std::uint64_t memory_spill_bytes = 0;
  std::uint64_t memory_other_bytes = 0;
  std::map<std::string, std::uint64_t> memory_parts;
  std::uint64_t swaps_total = 0;
  double swap_seconds_sum = 0.0;
  double swap_seconds_count = 0.0;
  std::uint64_t swap_read_bytes = 0;
  std::uint64_t spill_write_bytes = 0;
  std::uint64_t page_in_events = 0;
  std::uint64_t request_yields = 0;
  std::uint64_t total_prompt_tokens = 0;
  std::uint64_t total_generation_tokens = 0;
  std::uint64_t total_running = 0;
  std::uint64_t total_waiting = 0;
  std::vector<TopModelMetrics> models;
};

struct TopModelStatus {
  std::string name;
  std::string state;  // "active", "resident", "paged-out", "idle"
  std::uint64_t weight_bytes = 0;
  std::uint64_t weight_resident_bytes = 0;
  std::uint64_t state_resident_bytes = 0;
  std::uint64_t state_spilled_bytes = 0;
  std::uint64_t slots = 0;
  std::uint64_t busy = 0;
  std::uint64_t held = 0;
  std::uint64_t requests_running = 0;
  std::uint64_t requests_waiting = 0;
  std::optional<double> last_swap_ms;
  std::optional<double> kv_cache_usage_ratio;
};

struct TopSnapshot {
  std::string endpoint;
  std::string timestamp_utc;
  std::string status_error;
  std::string metrics_error;
  bool paused = false;
  std::uint32_t interval_ms = 1000;
  std::vector<providers::DeviceTelemetry> devices;
  TopMetrics metrics;
  std::uint64_t budget_bytes = 0;
  std::uint64_t free_bytes = 0;
  std::uint64_t resident_weights_bytes = 0;
  std::uint64_t resident_state_bytes = 0;
  std::uint64_t spill_bytes = 0;
  std::uint64_t reclaimable_bytes = 0;
  std::uint64_t pinned_bytes = 0;
  std::uint64_t total_slots = 0;
  std::uint64_t busy_slots = 0;
  std::vector<TopModelStatus> models;
  double prefill_tok_s = 0.0;
  double decode_tok_s = 0.0;
  double avg_ttft_ms = 0.0;
  std::vector<double> prefill_history;
  std::vector<double> decode_history;
  std::vector<double> ttft_history_ms;
};

// Parses Prometheus text exposition format (gauges, counters, histogram
// _sum/_count) for `llmp_*` and `vllm:*` series.
TopMetrics ParsePrometheusMetrics(std::string_view text);

// Merges `/llmp/v1/status` or `/llmp/v1/node/status` JSON into `snapshot`.
void MergeStatusJson(std::string_view status_json, TopSnapshot& snapshot);

// Renders a Unicode block sparkline (`▁▂▃▄▅▆▇█`) of exactly `width` glyphs.
std::string RenderSparkline(std::span<const double> values, std::size_t width,
                            double min_max = 1.0);

// Renders a `btop`-style ANSI/UTF-8 frame constrained to `cols` x `rows`.
std::string RenderTopFrame(const TopSnapshot& snapshot, std::uint16_t cols, std::uint16_t rows,
                           bool use_color = true);

// Formats a machine-readable JSON snapshot (`llmp top --json`).
std::string FormatTopSnapshotJson(const TopSnapshot& snapshot);

// `llmp top [--endpoint URL] [--management-url URL] [--api-key KEY]
//           [--ca-cert PATH] [--interval MS] [--once] [--json] [--no-color]
//           [--help]`
int RunTop(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_TOP_H_
