// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/metrics.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <functional>
#include <system_error>

#include "base/check.h"

namespace llmp::runtime::metrics {
namespace {

// A sample value as Prometheus' clients write it: integral values with a
// trailing ".0" (as vLLM's prometheus_client does), others in their
// shortest round-trip form, and +Inf, -Inf and NaN by name.
void AppendDouble(std::string& out, double value) {
  if (std::isnan(value)) {
    out += "NaN";
    return;
  }
  if (std::isinf(value)) {
    out += value > 0 ? "+Inf" : "-Inf";
    return;
  }
  std::array<char, 64> buffer{};
  char* const first = buffer.data();
  char* const last = first + buffer.size();
  const bool integral = value == std::trunc(value) && std::fabs(value) < 1e16;
  const auto [end, error] = integral ? std::to_chars(first, last, value, std::chars_format::fixed)
                                     : std::to_chars(first, last, value);
  base::Check(error == std::errc{}, "a metric value fits its buffer");
  out.append(first, end);
  if (integral) out += ".0";
}

void AppendCount(std::string& out, std::uint64_t value) {
  std::array<char, 24> buffer{};
  const auto [end, error] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  base::Check(error == std::errc{}, "a metric count fits its buffer");
  out.append(buffer.data(), end);
  out += ".0";
}

// A label value: backslash, double quote and line feed escaped (0.0.4).
void AppendLabelValue(std::string& out, std::string_view value) {
  for (const char c : value) {
    switch (c) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\n':
        out += "\\n";
        break;
      default:
        out += c;
    }
  }
}

// `key="value"`, escaped.
std::string Label(std::string_view key, std::string_view value) {
  std::string label(key);
  label += "=\"";
  AppendLabelValue(label, value);
  label += '"';
  return label;
}

// HELP text is ours and constant: it holds no backslash or line feed,
// which 0.0.4 would have escaped.
void Header(std::string& out, std::string_view name, std::string_view type, std::string_view help) {
  out += "# HELP ";
  out += name;
  out += ' ';
  out += help;
  out += "\n# TYPE ";
  out += name;
  out += ' ';
  out += type;
  out += '\n';
}

// `name{labels} ` (no braces for no labels); the caller appends the value.
void SampleStart(std::string& out, std::string_view name, std::string_view suffix,
                 std::string_view labels) {
  out += name;
  out += suffix;
  if (!labels.empty()) {
    out += '{';
    out += labels;
    out += '}';
  }
  out += ' ';
}

void CountSample(std::string& out, std::string_view name, std::string_view labels,
                 std::uint64_t value) {
  SampleStart(out, name, "", labels);
  AppendCount(out, value);
  out += '\n';
}

void DoubleSample(std::string& out, std::string_view name, std::string_view labels, double value) {
  SampleStart(out, name, "", labels);
  AppendDouble(out, value);
  out += '\n';
}

// A histogram's samples: cumulative buckets up to +Inf, then sum and count.
void HistogramSamples(std::string& out, std::string_view name, std::string_view labels,
                      const Histogram& histogram) {
  const std::string prefix = labels.empty() ? std::string() : std::string(labels) + ",";
  std::uint64_t cumulative = 0;
  const auto bounds = histogram.bounds();
  const auto counts = histogram.counts();
  for (std::size_t i = 0; i <= bounds.size(); ++i) {
    cumulative += counts[i];
    std::string le = prefix + "le=\"";
    if (i < bounds.size()) {
      AppendDouble(le, bounds[i]);
    } else {
      le += "+Inf";
    }
    le += '"';
    SampleStart(out, name, "_bucket", le);
    AppendCount(out, cumulative);
    out += '\n';
  }
  SampleStart(out, name, "_sum", labels);
  AppendDouble(out, histogram.sum());
  out += '\n';
  SampleStart(out, name, "_count", labels);
  AppendCount(out, histogram.count());
  out += '\n';
}

// One family over every registered model, `get` giving each one's value.
template <typename Get>
void ModelCounts(std::string& out, const Snapshot& snapshot, std::span<const std::string> labels,
                 std::string_view name, std::string_view type, std::string_view help, Get get) {
  Header(out, name, type, help);
  for (std::size_t i = 0; i < snapshot.models.size(); ++i) {
    CountSample(out, name, labels[i], get(snapshot.models[i]));
  }
}

template <typename Get>
void ModelSeconds(std::string& out, const Snapshot& snapshot, std::span<const std::string> labels,
                  std::string_view name, std::string_view help, Get get) {
  Header(out, name, "counter", help);
  for (std::size_t i = 0; i < snapshot.models.size(); ++i) {
    DoubleSample(out, name, labels[i], get(snapshot.models[i]));
  }
}

template <typename Get>
void ModelHistogram(std::string& out, const Snapshot& snapshot, std::span<const std::string> labels,
                    std::string_view name, std::string_view help, Get get) {
  Header(out, name, "histogram", help);
  for (std::size_t i = 0; i < snapshot.models.size(); ++i) {
    HistogramSamples(out, name, labels[i], get(snapshot.models[i]));
  }
}

}  // namespace

Histogram::Histogram(std::span<const double> bounds)
    : bounds_(bounds.begin(), bounds.end()), counts_(bounds.size() + 1, 0) {
  base::Check(std::ranges::adjacent_find(bounds, std::greater_equal<>()) == bounds.end(),
              "histogram bounds ascend");
  base::Check(std::ranges::all_of(bounds, [](double b) { return std::isfinite(b); }),
              "histogram bounds are finite");
}

void Histogram::Observe(double value) {
  base::Check(std::isfinite(value) && value >= 0,
              "an observed duration is finite and not negative");
  // The first bound at or above the value: Prometheus' `le` is inclusive.
  const auto bucket = std::ranges::lower_bound(bounds_, value) - bounds_.begin();
  ++counts_[static_cast<std::size_t>(bucket)];
  sum_ += value;
  ++count_;
}

std::string_view MemoryPartName(MemoryPart part) {
  switch (part) {
    case MemoryPart::kFixed:
      return "fixed";
    case MemoryPart::kWorkspace:
      return "workspace";
    case MemoryPart::kPlanFloor:
      return "plan_floor";
    case MemoryPart::kRequest:
      return "request";
    case MemoryPart::kToken:
      return "token";
    case MemoryPart::kCount:
      break;
  }
  base::Fatal("a memory part has a name");
}

std::string_view RequestPartName(RequestPart part) {
  switch (part) {
    case RequestPart::kQueue:
      return "queue";
    case RequestPart::kPaging:
      return "paging";
    case RequestPart::kFirstToken:
      return "first_token";
    case RequestPart::kPaused:
      return "paused";
    case RequestPart::kCount:
      break;
  }
  base::Fatal("a request part has a name");
}

std::string Render(const Snapshot& snapshot) {
  std::vector<std::string> labels;
  labels.reserve(snapshot.models.size());
  for (const ModelSeries& model : snapshot.models)
    labels.push_back(Label("model_name", model.alias));

  std::string out;
  // vLLM's series (loggers.py, spec_decode/metrics.py; HELP as vLLM's).
  ModelCounts(out, snapshot, labels, "vllm:num_requests_running", "gauge",
              "Number of requests in model execution batches.",
              [](const ModelSeries& m) { return m.requests_running; });
  ModelCounts(out, snapshot, labels, "vllm:num_requests_waiting", "gauge",
              "Number of requests waiting to be processed.",
              [](const ModelSeries& m) { return m.requests_waiting; });
  Header(out, "vllm:kv_cache_usage_perc", "gauge", "KV-cache usage. 1 means 100 percent usage.");
  for (std::size_t i = 0; i < snapshot.models.size(); ++i) {
    if (const auto usage = snapshot.models[i].kv_cache_usage) {
      DoubleSample(out, "vllm:kv_cache_usage_perc", labels[i], *usage);
    }
  }
  ModelCounts(out, snapshot, labels, "vllm:prefix_cache_queries_total", "counter",
              "Prefix cache queries, in terms of number of queried tokens.",
              [](const ModelSeries& m) { return m.prefix_cache_queries; });
  ModelCounts(out, snapshot, labels, "vllm:prefix_cache_hits_total", "counter",
              "Prefix cache hits, in terms of number of cached tokens.",
              [](const ModelSeries& m) { return m.prefix_cache_hits; });
  ModelCounts(out, snapshot, labels, "vllm:prompt_tokens_total", "counter",
              "Number of prefill tokens processed.",
              [](const ModelSeries& m) { return m.prompt_tokens; });
  ModelCounts(out, snapshot, labels, "vllm:generation_tokens_total", "counter",
              "Number of generation tokens processed.",
              [](const ModelSeries& m) { return m.generation_tokens; });
  ModelHistogram(out, snapshot, labels, "vllm:time_to_first_token_seconds",
                 "Histogram of time to first token in seconds.",
                 [](const ModelSeries& m) -> const Histogram& { return m.time_to_first_token; });
  ModelHistogram(out, snapshot, labels, "vllm:inter_token_latency_seconds",
                 "Histogram of inter-token latency in seconds.",
                 [](const ModelSeries& m) -> const Histogram& { return m.inter_token_latency; });
  ModelCounts(out, snapshot, labels, "vllm:spec_decode_num_drafts_total", "counter",
              "Number of spec decoding drafts.",
              [](const ModelSeries& m) { return m.spec_decode_drafts; });
  ModelCounts(out, snapshot, labels, "vllm:spec_decode_num_draft_tokens_total", "counter",
              "Number of draft tokens.",
              [](const ModelSeries& m) { return m.spec_decode_draft_tokens; });
  ModelCounts(out, snapshot, labels, "vllm:spec_decode_num_accepted_tokens_total", "counter",
              "Number of accepted tokens.",
              [](const ModelSeries& m) { return m.spec_decode_accepted_tokens; });

  // llmpalooza's own (D-044's paging measurements).
  const NodeSeries& node = snapshot.node;
  Header(out, "llmp_build_info", "gauge", "The runtime's build; the value is always 1.");
  CountSample(out, "llmp_build_info", Label("version", node.version), 1);
  ModelCounts(out, snapshot, labels, "llmp_model_resident", "gauge",
              "Whether the model is resident (1) or not (0).",
              [](const ModelSeries& m) -> std::uint64_t { return m.resident ? 1 : 0; });
  Header(out, "llmp_request_yields_total", "counter",
         "Requests that yielded their place and were queued again, their state kept.");
  CountSample(out, "llmp_request_yields_total", "", node.request_yields);
  Header(out, "llmp_request_part_seconds", "histogram",
         "Seconds of each completed request spent queued, paging, computing to its first token "
         "or paused.");
  for (std::size_t i = 0; i < snapshot.models.size(); ++i) {
    for (std::size_t p = 0; p < kRequestParts; ++p) {
      HistogramSamples(
          out, "llmp_request_part_seconds",
          labels[i] + "," + Label("part", RequestPartName(static_cast<RequestPart>(p))),
          snapshot.models[i].request_parts[p]);
    }
  }
  Header(out, "llmp_swaps_total", "counter", "Model swaps completed.");
  CountSample(out, "llmp_swaps_total", "", node.swaps);
  Header(out, "llmp_swap_seconds", "histogram",
         "Seconds from a swap's request to its incoming model ready.");
  HistogramSamples(out, "llmp_swap_seconds", "", node.swap_seconds);
  Header(out, "llmp_swap_read_bytes_total", "counter", "Weight and state bytes swaps paged in.");
  CountSample(out, "llmp_swap_read_bytes_total", "", node.swap_read_bytes);
  ModelCounts(out, snapshot, labels, "llmp_spills_total", "counter",
              "Conversation states written back to disk.",
              [](const ModelSeries& m) { return m.spills; });
  ModelCounts(out, snapshot, labels, "llmp_spilled_bytes_total", "counter",
              "Bytes of conversation state written back to disk.",
              [](const ModelSeries& m) { return m.spilled_bytes; });
  ModelSeconds(out, snapshot, labels, "llmp_spill_seconds_total",
               "Seconds spent writing conversation state back to disk.",
               [](const ModelSeries& m) { return m.spill_seconds; });
  ModelCounts(out, snapshot, labels, "llmp_restores_total", "counter",
              "Spilled conversation states restored.",
              [](const ModelSeries& m) { return m.restores; });
  ModelCounts(out, snapshot, labels, "llmp_restored_bytes_total", "counter",
              "Bytes of spilled conversation state restored.",
              [](const ModelSeries& m) { return m.restored_bytes; });
  ModelSeconds(out, snapshot, labels, "llmp_restore_seconds_total",
               "Seconds spent restoring spilled conversation state.",
               [](const ModelSeries& m) { return m.restore_seconds; });
  Header(out, "llmp_spill_write_bytes_total", "counter",
         "Bytes written to the spill directory's state, every model's.");
  CountSample(out, "llmp_spill_write_bytes_total", "", node.spill_write_bytes);
  Header(out, "llmp_page_in_events_total", "counter",
         "Page-in events the scheduler reported for weights or state.");
  CountSample(out, "llmp_page_in_events_total", "", node.page_in_events);
  Header(out, "llmp_memory_budget_bytes", "gauge", "The node's memory budget.");
  CountSample(out, "llmp_memory_budget_bytes", "", node.budget_bytes);
  Header(out, "llmp_memory_charged_bytes", "gauge",
         "Memory set apart or charged inside the node's budget, by part.");
  for (std::size_t i = 0; i < node.charged_bytes.size(); ++i) {
    CountSample(out, "llmp_memory_charged_bytes",
                Label("part", MemoryPartName(static_cast<MemoryPart>(i))), node.charged_bytes[i]);
  }
  return out;
}

Metrics::Metrics(std::string version) {
  live_.node.version = std::move(version);
  published_ = std::make_shared<const Snapshot>(live_);
}

void Metrics::Register(std::string_view alias) {
  if (Find(alias) == nullptr) live_.models.emplace_back(std::string(alias));
}

ModelSeries* Metrics::Find(std::string_view alias) {
  const auto it = std::ranges::find(live_.models, alias, &ModelSeries::alias);
  return it == live_.models.end() ? nullptr : &*it;
}

void Metrics::Publish() {
  auto next = std::make_shared<const Snapshot>(live_);
  const std::lock_guard lock(mutex_);
  published_.swap(next);
  // The old snapshot is released after the lock (`next` goes out of scope
  // last), so no reader waits on its destruction.
}

std::shared_ptr<const Snapshot> Metrics::Latest() const {
  const std::lock_guard lock(mutex_);
  return published_;
}

}  // namespace llmp::runtime::metrics
