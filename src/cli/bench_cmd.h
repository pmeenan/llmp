// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Built-in quick local prefill/decode benchmark (`llmp bench`) over streaming
// `/v1/chat/completions`.

#ifndef LLMP_CLI_BENCH_CMD_H_
#define LLMP_CLI_BENCH_CMD_H_

#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::cli {

struct BenchRunResult {
  std::uint64_t prompt_tokens = 0;
  std::uint64_t completion_tokens = 0;
  bool prompt_tokens_estimated = false;
  bool completion_tokens_estimated = false;
  double ttft_ms = 0.0;
  double total_ms = 0.0;
  double prefill_tok_s = 0.0;
  double decode_tok_s = 0.0;
};

struct BenchStats {
  double mean = 0.0;
  double median = 0.0;
};

struct BenchSummary {
  std::string model;
  std::string endpoint;
  std::uint32_t target_prompt_tokens = 0;
  std::uint32_t max_tokens = 0;
  std::vector<BenchRunResult> runs;
  BenchStats ttft_ms;
  BenchStats prefill_tok_s;
  BenchStats decode_tok_s;
  BenchStats total_ms;
};

BenchSummary ComputeBenchSummary(std::string model, std::string endpoint,
                                 std::uint32_t target_prompt_tokens, std::uint32_t max_tokens,
                                 std::vector<BenchRunResult> runs);

std::string FormatBenchTable(const BenchSummary& summary);
std::string FormatBenchJson(const BenchSummary& summary);

// `llmp bench [model] [--prompt-tokens N] [--max-tokens N] [--repeats N]
//             [--endpoint URL] [--api-key KEY] [--ca-cert PATH] [--json]
//             [--help]`
int RunBench(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_BENCH_CMD_H_
