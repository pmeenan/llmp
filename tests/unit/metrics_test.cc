// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The `/metrics` snapshot (runtime/metrics.h, D-044): its Prometheus text
// format 0.0.4 (HELP then TYPE per family, label escaping, histogram
// buckets cumulative up to +Inf equal to _count), vLLM's names and
// buckets, bounded labels that no request text can reach (D-014), every
// registered alias's series written whether or not resident, counters that
// never fall across a swap and a yield, and the driver's handoff.

#include "runtime/metrics.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace m = llmp::runtime::metrics;

struct Sample {
  std::string name;
  std::map<std::string, std::string> labels;
  double value = 0;
};

struct Family {
  std::string name, type, help;
  std::vector<Sample> samples;
};

bool ValidName(std::string_view name, bool colon) {
  if (name.empty()) return false;
  for (std::size_t i = 0; i < name.size(); ++i) {
    const char c = name[i];
    const bool alpha =
        (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || (colon && c == ':');
    if (!alpha && !(i > 0 && c >= '0' && c <= '9')) return false;
  }
  return true;
}

// Parses 0.0.4 text strictly enough for the checks below; a malformed line
// fails the test.
std::vector<Family> Parse(const std::string& text) {
  std::vector<Family> families;
  EXPECT_TRUE(text.empty() || text.back() == '\n');
  std::size_t at = 0;
  std::string pending_help_name;
  std::string pending_help;
  while (at < text.size()) {
    const std::size_t end = text.find('\n', at);
    if (end == std::string::npos) {
      ADD_FAILURE() << "an unterminated last line";
      return families;
    }
    const std::string line = text.substr(at, end - at);
    at = end + 1;
    EXPECT_FALSE(line.empty()) << "an empty line";
    if (line.starts_with("# HELP ")) {
      const std::string rest = line.substr(7);
      const std::size_t space = rest.find(' ');
      pending_help_name = rest.substr(0, space);
      pending_help = space == std::string::npos ? "" : rest.substr(space + 1);
      continue;
    }
    if (line.starts_with("# TYPE ")) {
      const std::string rest = line.substr(7);
      const std::size_t space = rest.find(' ');
      Family family{rest.substr(0, space), rest.substr(space + 1), pending_help, {}};
      EXPECT_EQ(family.name, pending_help_name) << "HELP precedes TYPE: " << family.name;
      EXPECT_TRUE(ValidName(family.name, true)) << family.name;
      for (const Family& seen : families) EXPECT_NE(seen.name, family.name) << "one family once";
      families.push_back(std::move(family));
      pending_help_name.clear();
      continue;
    }
    EXPECT_FALSE(line.starts_with("#")) << line;
    EXPECT_FALSE(families.empty()) << "a sample before any TYPE: " << line;
    if (families.empty()) return families;
    Sample sample;
    std::size_t i = 0;
    while (i < line.size() && line[i] != '{' && line[i] != ' ') ++i;
    sample.name = line.substr(0, i);
    if (i < line.size() && line[i] == '{') {
      ++i;
      while (i < line.size() && line[i] != '}') {
        const std::size_t eq = line.find('=', i);
        if (eq == std::string::npos || eq + 1 >= line.size()) {
          ADD_FAILURE() << "a label without a value: " << line;
          return families;
        }
        const std::string key = line.substr(i, eq - i);
        EXPECT_TRUE(ValidName(key, false)) << key;
        EXPECT_EQ(line[eq + 1], '"');
        i = eq + 2;
        std::string value;
        while (i < line.size() && line[i] != '"') {
          if (line[i] == '\\') {
            ++i;
            EXPECT_TRUE(line[i] == '\\' || line[i] == '"' || line[i] == 'n') << line;
            value += line[i] == 'n' ? '\n' : line[i];
          } else {
            EXPECT_NE(line[i], '\n');
            value += line[i];
          }
          ++i;
        }
        if (i >= line.size()) {
          ADD_FAILURE() << "an unterminated label value: " << line;
          return families;
        }
        ++i;  // the closing quote
        EXPECT_TRUE(sample.labels.emplace(key, value).second) << "a label once: " << line;
        if (i < line.size() && line[i] == ',') ++i;
      }
      if (i >= line.size()) {
        ADD_FAILURE() << "an unterminated label set: " << line;
        return families;
      }
      ++i;  // the closing brace
    }
    if (i >= line.size()) {
      ADD_FAILURE() << "a sample without a value: " << line;
      return families;
    }
    EXPECT_EQ(line[i], ' ') << line;
    const std::string value = line.substr(i + 1);
    char* parsed_end = nullptr;
    sample.value = std::strtod(value.c_str(), &parsed_end);
    EXPECT_EQ(*parsed_end, '\0') << "a whole value: " << line;
    families.back().samples.push_back(std::move(sample));
  }
  return families;
}

// The structural rules every rendering keeps.
void CheckWellFormed(const std::vector<Family>& families) {
  std::set<std::pair<std::string, std::map<std::string, std::string>>> series;
  for (const Family& family : families) {
    EXPECT_FALSE(family.help.empty()) << family.name;
    EXPECT_TRUE(family.type == "counter" || family.type == "gauge" || family.type == "histogram")
        << family.name;
    if (family.type == "counter") EXPECT_TRUE(family.name.ends_with("_total")) << family.name;
    // Histogram buckets per label set (without le), in order.
    std::map<std::map<std::string, std::string>, std::vector<std::pair<double, double>>> buckets;
    std::map<std::map<std::string, std::string>, double> counts;
    for (const Sample& sample : family.samples) {
      EXPECT_TRUE(series.emplace(sample.name, sample.labels).second)
          << "one series once: " << sample.name;
      EXPECT_FALSE(std::isnan(sample.value)) << sample.name;
      if (family.type != "histogram") {
        EXPECT_EQ(sample.name, family.name);
        continue;
      }
      auto labels = sample.labels;
      if (sample.name == family.name + "_bucket") {
        ASSERT_TRUE(labels.contains("le")) << sample.name;
        double le = INFINITY;
        if (labels["le"] != "+Inf") {
          char* parsed_end = nullptr;
          le = std::strtod(labels["le"].c_str(), &parsed_end);
          EXPECT_EQ(*parsed_end, '\0') << "a whole bound: " << labels["le"];
        }
        labels.erase("le");
        buckets[labels].emplace_back(le, sample.value);
      } else if (sample.name == family.name + "_count") {
        counts[labels] = sample.value;
      } else {
        EXPECT_EQ(sample.name, family.name + "_sum");
        EXPECT_GE(sample.value, 0);
      }
    }
    for (const auto& [labels, list] : buckets) {
      ASSERT_FALSE(list.empty());
      for (std::size_t i = 1; i < list.size(); ++i) {
        EXPECT_LT(list[i - 1].first, list[i].first) << family.name << ": le ascends";
        EXPECT_LE(list[i - 1].second, list[i].second) << family.name << ": cumulative";
      }
      EXPECT_TRUE(std::isinf(list.back().first)) << family.name << ": ends at +Inf";
      ASSERT_TRUE(counts.contains(labels)) << family.name;
      EXPECT_EQ(list.back().second, counts[labels]) << family.name << ": +Inf is the count";
    }
    EXPECT_EQ(buckets.size(), counts.size()) << family.name;
  }
}

const Family* Find(const std::vector<Family>& families, std::string_view name) {
  for (const Family& family : families) {
    if (family.name == name) return &family;
  }
  return nullptr;
}

// The value of `name` (a sample name) with exactly `labels`, or NaN.
double Value(const std::vector<Family>& families, std::string_view name,
             const std::map<std::string, std::string>& labels) {
  for (const Family& family : families) {
    for (const Sample& sample : family.samples) {
      if (sample.name == name && sample.labels == labels) return sample.value;
    }
  }
  return NAN;
}

std::map<std::string, std::string> Model(std::string alias) { return {{"model_name", alias}}; }

TEST(Metrics, HistogramBucketsAreInclusiveUpperBounds) {
  m::Histogram histogram(m::kInterTokenLatencyBuckets);
  histogram.Observe(0.0);
  histogram.Observe(0.01);   // exactly a bound: its bucket
  histogram.Observe(0.011);  // the next
  histogram.Observe(1000);   // past every bound
  const auto counts = histogram.counts();
  ASSERT_EQ(counts.size(), m::kInterTokenLatencyBuckets.size() + 1);
  EXPECT_EQ(counts[0], 2u);
  EXPECT_EQ(counts[1], 1u);
  EXPECT_EQ(counts.back(), 1u);
  EXPECT_EQ(histogram.count(), 4u);
  EXPECT_NEAR(histogram.sum(), 1000.021, 1e-9);
}

TEST(Metrics, BucketsAreVllms) {
  // vLLM buckets.py at 7ba3df63cbe2 (the header's pin).
  EXPECT_EQ(m::kTimeToFirstTokenBuckets.front(), 0.001);
  EXPECT_EQ(m::kTimeToFirstTokenBuckets.back(), 2560.0);
  EXPECT_EQ(m::kInterTokenLatencyBuckets.front(), 0.01);
  EXPECT_EQ(m::kInterTokenLatencyBuckets.back(), 80.0);
}

TEST(Metrics, RendersPrometheusTextWithVllmNames) {
  m::Metrics metrics("1.2.3");
  metrics.Register("qwen");
  m::ModelSeries& qwen = *metrics.Find("qwen");
  qwen.prompt_tokens += 120;
  qwen.prefix_cache_queries += 120;
  qwen.prefix_cache_hits += 100;
  qwen.generation_tokens += 7;
  qwen.spec_decode_drafts += 2;
  qwen.spec_decode_draft_tokens += 6;
  qwen.spec_decode_accepted_tokens += 4;
  qwen.requests_running = 1;
  qwen.requests_waiting = 2;
  qwen.kv_cache_usage = 0.25;
  qwen.resident = true;
  qwen.time_to_first_token.Observe(0.05);
  qwen.inter_token_latency.Observe(0.02);
  qwen.inter_token_latency.Observe(0.03);
  qwen.request_part(m::RequestPart::kPaging).Observe(1.5);  // a request's breakdown (M6 S2)
  qwen.request_part(m::RequestPart::kQueue).Observe(0.0);
  metrics.node().swaps += 1;
  metrics.node().swap_seconds.Observe(7.5);
  metrics.node().budget_bytes = 1000;
  metrics.node().charged_bytes[static_cast<std::size_t>(m::MemoryPart::kWorkspace)] = 64;
  metrics.Publish();
  const std::string text = m::Render(*metrics.Latest());
  const auto families = Parse(text);
  CheckWellFormed(families);

  // Types as vLLM's prometheus_client writes them: a counter's family is
  // named with its _total.
  const std::map<std::string_view, std::string_view> types = {
      {"vllm:num_requests_running", "gauge"},
      {"vllm:num_requests_waiting", "gauge"},
      {"vllm:kv_cache_usage_perc", "gauge"},
      {"vllm:prompt_tokens_total", "counter"},
      {"vllm:prefix_cache_queries_total", "counter"},
      {"vllm:prefix_cache_hits_total", "counter"},
      {"vllm:generation_tokens_total", "counter"},
      {"vllm:time_to_first_token_seconds", "histogram"},
      {"vllm:inter_token_latency_seconds", "histogram"},
      {"vllm:spec_decode_num_drafts_total", "counter"},
      {"vllm:spec_decode_num_draft_tokens_total", "counter"},
      {"vllm:spec_decode_num_accepted_tokens_total", "counter"},
      {"llmp_build_info", "gauge"},
      {"llmp_model_resident", "gauge"},
      {"llmp_swap_seconds", "histogram"},
      {"llmp_request_part_seconds", "histogram"},
      {"llmp_memory_charged_bytes", "gauge"},
  };
  for (const auto& [name, type] : types) {
    const Family* family = Find(families, name);
    ASSERT_NE(family, nullptr) << name;
    EXPECT_EQ(family->type, type) << name;
  }
  for (const std::string_view absent :
       {"vllm:num_preemptions_total", "vllm:cache_config_info", "vllm:iteration_tokens_total"}) {
    EXPECT_EQ(Find(families, absent), nullptr) << absent;
  }
  EXPECT_NE(text.find("# HELP vllm:generation_tokens_total Number of generation tokens processed.\n"
                      "# TYPE vllm:generation_tokens_total counter\n"
                      "vllm:generation_tokens_total{model_name=\"qwen\"} 7.0\n"),
            std::string::npos)
      << text;
  EXPECT_NE(
      text.find("vllm:time_to_first_token_seconds_bucket{model_name=\"qwen\",le=\"0.04\"} 0.0\n"
                "vllm:time_to_first_token_seconds_bucket{model_name=\"qwen\",le=\"0.06\"} 1.0\n"),
      std::string::npos);
  EXPECT_NE(text.find("le=\"1.0\""), std::string::npos) << "integral bounds as vLLM writes them";
  EXPECT_NE(
      text.find("vllm:inter_token_latency_seconds_bucket{model_name=\"qwen\",le=\"+Inf\"} 2.0\n"),
      std::string::npos);
  EXPECT_NE(text.find("vllm:inter_token_latency_seconds_count{model_name=\"qwen\"} 2.0\n"),
            std::string::npos);
  EXPECT_EQ(Value(families, "vllm:kv_cache_usage_perc", Model("qwen")), 0.25);
  EXPECT_EQ(Value(families, "vllm:prefix_cache_hits_total", Model("qwen")), 100);
  EXPECT_EQ(Value(families, "vllm:spec_decode_num_accepted_tokens_total", Model("qwen")), 4);
  EXPECT_EQ(Value(families, "llmp_build_info", {{"version", "1.2.3"}}), 1);
  EXPECT_EQ(Value(families, "llmp_swap_seconds_count", {}), 1);
  EXPECT_EQ(Value(families, "llmp_memory_budget_bytes", {}), 1000);
  EXPECT_EQ(Value(families, "llmp_memory_charged_bytes", {{"part", "workspace"}}), 64);
  EXPECT_EQ(Value(families, "llmp_memory_charged_bytes", {{"part", "token"}}), 0);
  // Each request part its own series of one family, every part written.
  const auto part = [](std::string name) {
    return std::map<std::string, std::string>{{"model_name", "qwen"}, {"part", std::move(name)}};
  };
  EXPECT_EQ(Value(families, "llmp_request_part_seconds_count", part("paging")), 1);
  EXPECT_EQ(Value(families, "llmp_request_part_seconds_sum", part("paging")), 1.5);
  EXPECT_EQ(Value(families, "llmp_request_part_seconds_count", part("queue")), 1);
  EXPECT_EQ(Value(families, "llmp_request_part_seconds_count", part("first_token")), 0);
  EXPECT_EQ(Value(families, "llmp_request_part_seconds_count", part("paused")), 0);
}

TEST(Metrics, EscapesLabelValues) {
  m::Metrics metrics("v\"1\\\n");
  metrics.Register("we\"ird\\name\nx");
  metrics.Publish();
  const std::string text = m::Render(*metrics.Latest());
  EXPECT_NE(text.find("{model_name=\"we\\\"ird\\\\name\\nx\"}"), std::string::npos) << text;
  EXPECT_NE(text.find("llmp_build_info{version=\"v\\\"1\\\\\\n\"} 1.0\n"), std::string::npos);
  const auto families = Parse(text);
  CheckWellFormed(families);
  EXPECT_EQ(Value(families, "llmp_model_resident", Model("we\"ird\\name\nx")), 0);
}

TEST(Metrics, LabelsAreBoundedAndCarryNoRequestText) {
  m::Metrics metrics("1.0");
  metrics.Register("alpha");
  metrics.Register("beta");
  metrics.Register("alpha");  // idempotent
  // A hook given a request's model field (or any text) finds nothing.
  constexpr std::string_view kPrompt = "Tell me a secret about the user";
  EXPECT_EQ(metrics.Find(kPrompt), nullptr);
  EXPECT_EQ(metrics.Find("gamma"), nullptr);
  metrics.Find("alpha")->generation_tokens += 3;
  metrics.Publish();
  const std::string text = m::Render(*metrics.Latest());
  EXPECT_EQ(text.find(kPrompt), std::string::npos);
  const auto families = Parse(text);
  CheckWellFormed(families);
  // Every label is one of a fixed few, every value an alias, the version,
  // a memory part's name or a bucket bound.
  const std::set<std::string> aliases = {"alpha", "beta"};
  const std::set<std::string> parts = {"fixed", "workspace", "plan_floor",  "request", "token",
                                       "queue", "paging",    "first_token", "paused"};
  for (const Family& family : families) {
    for (const Sample& sample : family.samples) {
      for (const auto& [key, value] : sample.labels) {
        if (key == "model_name") {
          EXPECT_TRUE(aliases.contains(value)) << value;
        } else if (key == "version") {
          EXPECT_EQ(value, "1.0");
        } else if (key == "part") {
          EXPECT_TRUE(parts.contains(value)) << value;
        } else {
          EXPECT_EQ(key, "le") << sample.name;
        }
      }
    }
  }
  // Both aliases have every per-model family's series, resident or not.
  for (const Family& family : families) {
    if (family.name == "vllm:kv_cache_usage_perc" ||
        !family.samples.front().labels.contains("model_name")) {
      continue;
    }
    std::set<std::string> seen;
    for (const Sample& sample : family.samples) seen.insert(sample.labels.at("model_name"));
    EXPECT_EQ(seen, aliases) << family.name;
  }
  // No live state: no KV sample.
  ASSERT_NE(Find(families, "vllm:kv_cache_usage_perc"), nullptr);
  EXPECT_TRUE(Find(families, "vllm:kv_cache_usage_perc")->samples.empty());
}

// Every counter's value, keyed by sample name and labels (histogram
// buckets, sums and counts included).
std::map<std::pair<std::string, std::map<std::string, std::string>>, double> Counters(
    const std::vector<Family>& families) {
  std::map<std::pair<std::string, std::map<std::string, std::string>>, double> values;
  for (const Family& family : families) {
    if (family.type == "gauge") continue;
    for (const Sample& sample : family.samples) values[{sample.name, sample.labels}] = sample.value;
  }
  return values;
}

TEST(Metrics, CountersNeverFallAcrossASwapAndAYield) {
  m::Metrics metrics("1.0");
  metrics.Register("a");
  metrics.Register("b");
  // A turn on a: admission, a prefill chunk, decode.
  metrics.Find("a")->resident = true;
  metrics.Find("a")->prefix_cache_queries += 50;
  metrics.Find("a")->prompt_tokens += 50;
  metrics.Find("a")->generation_tokens += 10;
  metrics.Find("a")->time_to_first_token.Observe(0.2);
  metrics.Find("a")->kv_cache_usage = 0.5;
  metrics.Publish();
  const auto before = Counters(Parse(m::Render(*metrics.Latest())));

  // a's request yields to b's (queued again); a swaps out, spilling.
  metrics.node().request_yields += 1;
  m::ModelSeries& a = *metrics.Find("a");
  a.resident = false;
  a.kv_cache_usage.reset();
  a.spills += 1;
  a.spilled_bytes += 4096;
  a.spill_seconds += 0.01;
  m::ModelSeries& b = *metrics.Find("b");
  b.resident = true;
  metrics.node().swaps += 1;
  metrics.node().swap_seconds.Observe(6.0);
  metrics.node().swap_read_bytes += 1 << 20;
  metrics.node().spill_write_bytes += 4096;
  b.generation_tokens += 5;
  metrics.Publish();
  const auto after_families = Parse(m::Render(*metrics.Latest()));
  CheckWellFormed(after_families);
  const auto after = Counters(after_families);

  for (const auto& [key, value] : before) {
    ASSERT_TRUE(after.contains(key)) << "a counter vanished: " << key.first;
    EXPECT_GE(after.at(key), value) << key.first;
  }
  EXPECT_EQ(Value(after_families, "vllm:generation_tokens_total", Model("a")), 10);
  EXPECT_EQ(Value(after_families, "llmp_model_resident", Model("a")), 0);
  EXPECT_EQ(Value(after_families, "llmp_spilled_bytes_total", Model("a")), 4096);
  EXPECT_EQ(Value(after_families, "llmp_request_yields_total", {}), 1);
  EXPECT_EQ(Value(after_families, "llmp_swap_read_bytes_total", {}), 1 << 20);
  EXPECT_EQ(Value(after_families, "llmp_spill_write_bytes_total", {}), 4096);
}

TEST(Metrics, PublishedSnapshotsAreImmutable) {
  m::Metrics metrics("1.0");
  // Before the first Publish: the version, no models.
  const auto first = metrics.Latest();
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->node.version, "1.0");
  EXPECT_TRUE(first->models.empty());

  metrics.Register("a");
  metrics.Find("a")->generation_tokens += 1;
  // Live changes are invisible until published.
  EXPECT_TRUE(metrics.Latest()->models.empty());
  metrics.Publish();
  const auto second = metrics.Latest();
  metrics.Find("a")->generation_tokens += 1;
  metrics.Publish();
  EXPECT_EQ(second->models.at(0).generation_tokens, 1u) << "a reader's snapshot never changes";
  EXPECT_EQ(metrics.Latest()->models.at(0).generation_tokens, 2u);
  EXPECT_TRUE(first->models.empty());
}

TEST(Metrics, ReaderSeesMonotonicCountsWhileTheDriverPublishes) {
  m::Metrics metrics("1.0");
  metrics.Register("a");
  metrics.Publish();  // the reader's first snapshot already holds "a"
  std::atomic<bool> done{false};
  std::uint64_t reads = 0;
  std::thread reader([&] {
    std::uint64_t last = 0;
    do {
      const auto snapshot = metrics.Latest();
      ASSERT_FALSE(snapshot->models.empty());
      const std::uint64_t now = snapshot->models.front().generation_tokens;
      EXPECT_GE(now, last);
      last = now;
      (void)m::Render(*snapshot);
      ++reads;
    } while (!done.load(std::memory_order_acquire));
  });
  for (int i = 0; i < 2000; ++i) {
    metrics.Find("a")->generation_tokens += 1;
    metrics.Find("a")->inter_token_latency.Observe(0.01);
    metrics.Publish();
  }
  done.store(true, std::memory_order_release);
  reader.join();
  EXPECT_GT(reads, 0u);
  EXPECT_EQ(metrics.Latest()->models.front().generation_tokens, 2000u);
}

}  // namespace
