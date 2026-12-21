// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "cli/bench_cmd.h"
#include "cli/chat_cmd.h"
#include "cli/init.h"
#include "cli/top.h"

namespace llmp::cli {
namespace {

std::string ReadTempFile(std::FILE* f) {
  std::fflush(f);
  std::rewind(f);
  std::string out;
  std::array<char, 4096> buf{};
  while (const std::size_t n = std::fread(buf.data(), 1, buf.size(), f)) {
    out.append(buf.data(), n);
  }
  return out;
}

TEST(CliTopSmokeTest, ParsePrometheusMetrics) {
  constexpr std::string_view kSample = R"(# HELP vllm:num_requests_running Number of requests running.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="qwen4-35b"} 2
vllm:num_requests_waiting{model_name="qwen4-35b"} 1
vllm:kv_cache_usage_perc{model_name="qwen4-35b"} 0.42
vllm:prompt_tokens_total{model_name="qwen4-35b"} 4096
vllm:generation_tokens_total{model_name="qwen4-35b"} 1024
vllm:time_to_first_token_seconds_sum{model_name="qwen4-35b"} 0.5
vllm:time_to_first_token_seconds_count{model_name="qwen4-35b"} 4
# TYPE llmp_build_info gauge
llmp_build_info{version="0.9.0"} 1
llmp_model_resident{model_name="qwen4-35b"} 1
llmp_model_resident{model_name="llama-70b"} 0
llmp_memory_budget_bytes 100000000000
llmp_memory_charged_bytes{part="weights"} 24000000000
llmp_memory_charged_bytes{part="retained_state"} 4000000000
llmp_swaps_total 7
llmp_page_in_events_total 12
llmp_request_yields_total 3
llmp_spills_total{model_name="llama-70b"} 2
llmp_spilled_bytes_total{model_name="llama-70b"} 512000000
llmp_swap_seconds_sum 14.5
llmp_swap_seconds_count 7
)";

  const TopMetrics m = ParsePrometheusMetrics(kSample);
  EXPECT_EQ(m.version, "0.9.0");
  EXPECT_EQ(m.memory_budget_bytes, 100000000000ULL);
  EXPECT_EQ(m.memory_weights_bytes, 24000000000ULL);
  EXPECT_EQ(m.memory_state_bytes, 4000000000ULL);
  EXPECT_EQ(m.swaps_total, 7ULL);
  EXPECT_EQ(m.page_in_events, 12ULL);
  EXPECT_EQ(m.request_yields, 3ULL);
  EXPECT_EQ(m.total_prompt_tokens, 4096ULL);
  EXPECT_EQ(m.total_generation_tokens, 1024ULL);
  EXPECT_EQ(m.total_running, 2ULL);
  EXPECT_EQ(m.total_waiting, 1ULL);
  EXPECT_NEAR(m.swap_seconds_sum, 14.5, 1e-6);
  EXPECT_NEAR(m.swap_seconds_count, 7.0, 1e-6);
  ASSERT_EQ(m.models.size(), 2U);
  EXPECT_EQ(m.models[0].name, "qwen4-35b");
  EXPECT_TRUE(m.models[0].resident);
  EXPECT_TRUE(m.models[0].kv_cache_usage_ratio.has_value());
  EXPECT_NEAR(*m.models[0].kv_cache_usage_ratio, 0.42, 1e-6);
  EXPECT_EQ(m.models[1].name, "llama-70b");
  EXPECT_FALSE(m.models[1].resident);
  EXPECT_EQ(m.models[1].spills, 2ULL);
  EXPECT_EQ(m.models[1].spilled_bytes, 512000000ULL);
}

TEST(CliTopSmokeTest, RenderSparklineWidthAndGlyphs) {
  const std::vector<double> vals = {0.0, 25.0, 50.0, 75.0, 100.0};
  const std::string sp = RenderSparkline(vals, 8, 1.0);
  EXPECT_FALSE(sp.empty());
  // Each UTF-8 block glyph is 3 bytes.
  EXPECT_EQ(sp.size(), 8U * 3U);
  EXPECT_TRUE(sp.ends_with("█"));

  const std::string empty_sp = RenderSparkline({}, 5, 10.0);
  EXPECT_EQ(empty_sp.size(), 5U * 3U);

  const std::string truncated = RenderSparkline(vals, 3, 1.0);
  EXPECT_EQ(truncated.size(), 3U * 3U);
}

TEST(CliTopSmokeTest, MergeStatusRenderFrameAndJson) {
  TopSnapshot snap;
  snap.endpoint = "http://127.0.0.1:8114";
  snap.timestamp_utc = "2026-12-21T06:00:00Z";
  snap.interval_ms = 1000;
  snap.prefill_tok_s = 1234.5;
  snap.decode_tok_s = 45.2;
  snap.avg_ttft_ms = 82.0;
  snap.prefill_history = {200.0, 600.0, 1234.5};
  snap.decode_history = {20.0, 35.0, 45.2};
  snap.ttft_history_ms = {120.0, 95.0, 82.0};
  snap.devices.push_back({.device_index = 0,
                          .name = "Test GPU",
                          .gpu_utilization_pct = 75.0,
                          .mem_utilization_pct = 50.0,
                          .graphics_clock_mhz = 1800,
                          .mem_clock_mhz = 9500,
                          .power_watts = 120.0,
                          .power_limit_watts = 250.0,
                          .temperature_c = 61,
                          .mem_used_bytes = std::uint64_t{16} << 30U,
                          .mem_total_bytes = std::uint64_t{32} << 30U,
                          .unified_memory = false});

  constexpr std::string_view kStatusJson = R"({
    "node": {
      "budget_bytes": 107374182400,
      "free_bytes": 53687091200,
      "occupancy": {
        "idle_bytes": 10737418240,
        "retained_bytes": 5368709120,
        "pinned_bytes": 2147483648
      }
    },
    "spill": {"conversations_bytes": 104857600, "entry_store": {"used_bytes": 52428800}},
    "models": [
      {
        "model": "qwen4-35b",
        "active": true,
        "running": true,
        "weight_bytes": 25769803776,
        "weight_resident_bytes": 25769803776,
        "state_resident_bytes": 2147483648,
        "state_spilled_bytes": 0,
        "slots": 4,
        "busy": 1
      }
    ]
  })";
  MergeStatusJson(kStatusJson, snap);
  EXPECT_EQ(snap.budget_bytes, 107374182400ULL);
  EXPECT_EQ(snap.free_bytes, 53687091200ULL);
  EXPECT_EQ(snap.spill_bytes, 157286400ULL);
  ASSERT_EQ(snap.models.size(), 1U);
  EXPECT_EQ(snap.models[0].name, "qwen4-35b");
  EXPECT_EQ(snap.models[0].state, "active");

  const std::string frame = RenderTopFrame(snap, 100, 30, false);
  EXPECT_NE(frame.find("llmp top"), std::string::npos);
  EXPECT_NE(frame.find("Test GPU"), std::string::npos);
  EXPECT_NE(frame.find("qwen4-35b"), std::string::npos);
  EXPECT_NE(frame.find("Throughput & Queues"), std::string::npos);

  const std::string json_text = FormatTopSnapshotJson(snap);
  auto parsed = base::json::Parse(json_text);
  ASSERT_TRUE(parsed.has_value()) << json_text;
  ASSERT_TRUE(parsed->root().is_object());
  EXPECT_EQ(parsed->root().find("endpoint")->string(), "http://127.0.0.1:8114");
  EXPECT_EQ(parsed->root().find("models")->size(), 1U);
}

TEST(CliTopSmokeTest, SseChatParserHandlesReasoningContentAndUsage) {
  SseChatParser parser;
  std::string reasoning;
  std::string content;
  std::uint64_t prompt_tok = 0;
  std::uint64_t comp_tok = 0;
  bool saw_done = false;

  const auto cb = [&](const SseChatDelta& d) {
    reasoning.append(d.reasoning);
    content.append(d.content);
    if (d.has_usage) {
      prompt_tok = d.prompt_tokens;
      comp_tok = d.completion_tokens;
    }
    if (d.done) saw_done = true;
  };

  parser.Feed("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hmm \"}}]}\n\n", cb);
  // Split across chunks intentionally.
  parser.Feed("data: {\"choices\":[{\"delta\":{\"content\":\"Hel", cb);
  parser.Feed("lo \"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"world\"}}]}\n\n", cb);
  parser.Feed("data: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3}}\n\n", cb);
  parser.Feed("data: [DONE]\n\n", cb);
  parser.Finish(cb);

  EXPECT_EQ(reasoning, "hmm ");
  EXPECT_EQ(content, "Hello world");
  EXPECT_EQ(prompt_tok, 12ULL);
  EXPECT_EQ(comp_tok, 3ULL);
  EXPECT_TRUE(saw_done);
}

TEST(CliTopSmokeTest, SseChatParserHandlesErrorPayloadAndBufferCap) {
  {
    SseChatParser parser;
    std::string err_msg;
    bool has_error = false;
    parser.Feed(
        "data: {\"error\":{\"message\":\"context limit exceeded\",\"type\":\"invalid_request\"}}\n\n",
        [&](const SseChatDelta& d) {
          if (d.has_error) {
            has_error = true;
            err_msg = d.error;
          }
        });
    parser.Finish([&](const SseChatDelta& d) {
      if (d.has_error) {
        has_error = true;
        err_msg = d.error;
      }
    });
    EXPECT_TRUE(has_error);
    EXPECT_EQ(err_msg, "context limit exceeded");
  }
  {
    SseChatParser parser;
    std::string err_msg;
    bool has_error = false;
    parser.Feed("data: {\"error\":\"backend overloaded\"}\n\n", [&](const SseChatDelta& d) {
      if (d.has_error) {
        has_error = true;
        err_msg = d.error;
      }
    });
    EXPECT_TRUE(has_error);
    EXPECT_EQ(err_msg, "backend overloaded");
  }
  {
    SseChatParser parser;
    bool saw_overflow = false;
    const std::string big_chunk(SseChatParser::kMaxBufferBytes + 1024, 'x');
    parser.Feed(big_chunk, [&](const SseChatDelta& d) {
      if (d.has_error && d.overflow) saw_overflow = true;
    });
    EXPECT_TRUE(saw_overflow);
    EXPECT_TRUE(parser.overflowed);
    EXPECT_LE(parser.buffer.size(), SseChatParser::kMaxBufferBytes);
  }
}

TEST(CliTopSmokeTest, TopRejectsNonHttpSchemes) {
  {
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    const std::array<std::string_view, 3> args = {"--endpoint", "file:///etc/passwd", "--once"};
    EXPECT_EQ(RunTop(args, out, err), 2);
    EXPECT_NE(ReadTempFile(err).find("invalid endpoint URL"), std::string::npos);
    std::fclose(out);
    std::fclose(err);
  }
  {
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    const std::array<std::string_view, 3> args = {"--management-url", "file:///etc/passwd",
                                                  "--once"};
    EXPECT_EQ(RunTop(args, out, err), 2);
    EXPECT_NE(ReadTempFile(err).find("invalid management URL"), std::string::npos);
    std::fclose(out);
    std::fclose(err);
  }
}

TEST(CliTopSmokeTest, BenchSummaryAndJsonValid) {
  const std::vector<BenchRunResult> runs = {
      {.prompt_tokens = 128,
       .completion_tokens = 64,
       .ttft_ms = 100.0,
       .total_ms = 1100.0,
       .prefill_tok_s = 1280.0,
       .decode_tok_s = 63.0},
      {.prompt_tokens = 128,
       .completion_tokens = 64,
       .ttft_ms = 200.0,
       .total_ms = 1200.0,
       .prefill_tok_s = 640.0,
       .decode_tok_s = 63.0},
      {.prompt_tokens = 128,
       .completion_tokens = 64,
       .ttft_ms = 150.0,
       .total_ms = 1150.0,
       .prefill_tok_s = 853.3,
       .decode_tok_s = 63.0},
  };
  const BenchSummary s = ComputeBenchSummary("test-model", "http://127.0.0.1:8114", 128, 64, runs);
  EXPECT_NEAR(s.ttft_ms.mean, 150.0, 1e-6);
  EXPECT_NEAR(s.ttft_ms.median, 150.0, 1e-6);

  const std::string tbl = FormatBenchTable(s);
  EXPECT_NE(tbl.find("test-model"), std::string::npos);
  EXPECT_NE(tbl.find("median"), std::string::npos);

  const std::string js = FormatBenchJson(s);
  auto doc = base::json::Parse(js);
  ASSERT_TRUE(doc.has_value()) << js;
  EXPECT_EQ(doc->root().find("model")->string(), "test-model");
}

TEST(CliTopSmokeTest, HelpOutputsWork) {
  const std::array<std::string_view, 1> help_arg = {"--help"};

  {
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    EXPECT_EQ(RunInit(help_arg, out, err), 0);
    EXPECT_NE(ReadTempFile(out).find("llmp init"), std::string::npos);
    std::fclose(out);
    std::fclose(err);
  }
  {
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    EXPECT_EQ(RunChat(help_arg, out, err), 0);
    EXPECT_NE(ReadTempFile(out).find("llmp chat"), std::string::npos);
    std::fclose(out);
    std::fclose(err);
  }
  {
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    EXPECT_EQ(RunBench(help_arg, out, err), 0);
    EXPECT_NE(ReadTempFile(out).find("llmp bench"), std::string::npos);
    std::fclose(out);
    std::fclose(err);
  }
  {
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    EXPECT_EQ(RunTop(help_arg, out, err), 0);
    EXPECT_NE(ReadTempFile(out).find("llmp top"), std::string::npos);
    std::fclose(out);
    std::fclose(err);
  }
}

}  // namespace
}  // namespace llmp::cli
