// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The whole-context history index's costs (execution::HistoryIndex, HDraft-b;
// docs/experiments/m35-hdraft-b/): a rebuild from a history of N tokens (what
// a restored, replaced or new conversation pays at its first proposal, in
// place of carrying the index in spills, checkpoints or kept records), and a
// decode step's extend-by-one plus proposal. The history is synthetic, agent
// shaped: random tokens over a 150K vocabulary with a third of it copied
// spans of earlier text. Usage:
//   llmp_history_index_bench [N=262144] [repeats=20]   (N > 4096)

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <vector>

#include "execution/history_drafts.h"

namespace {

double Seconds(std::chrono::steady_clock::duration d) {
  return std::chrono::duration<double>(d).count();
}

}  // namespace

int main(int argc, char** argv) {
  const std::size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 262144;
  const std::size_t repeats = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 20;
  if (n <= 4096 || repeats == 0) {
    std::fprintf(stderr, "usage: llmp_history_index_bench [N > 4096] [repeats > 0]\n");
    return 2;
  }
  std::mt19937_64 rng(20261114);
  std::vector<std::int32_t> tokens;
  tokens.reserve(n + 128);
  while (tokens.size() < n) {
    if (tokens.size() > 64 && rng() % 3 == 0) {
      const std::size_t from = rng() % (tokens.size() - 32);
      const std::size_t length = 8 + (rng() % 120);
      for (std::size_t k = 0; k < length && from + k < tokens.size(); ++k)
        tokens.push_back(tokens[from + k]);
    } else {
      tokens.push_back(static_cast<std::int32_t>(rng() % 150000));
    }
  }
  const std::span<const std::int32_t> all(tokens);
  std::vector<double> rebuild;
  for (std::size_t r = 0; r < repeats; ++r) {
    llmp::execution::HistoryIndex index;
    const auto start = std::chrono::steady_clock::now();
    index.Sync(all.first(n));
    rebuild.push_back(Seconds(std::chrono::steady_clock::now() - start));
  }
  std::ranges::sort(rebuild);
  // Decode steps: extend by one token and propose (7 rows), the last 4,096
  // tokens up to N, within the index's capacity (no doubling rebuild).
  llmp::execution::HistoryIndex index;
  index.Sync(all.first(n - 4096));
  std::size_t proposed = 0;
  const std::uint64_t rebuilds = index.rebuilds();
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t k = 1; k <= 4096; ++k) {
    const auto history = all.first(n - 4096 + k);
    index.Sync(history);
    proposed += index.Propose(history, 7).size();
  }
  const double step = Seconds(std::chrono::steady_clock::now() - start) / 4096.0;
  if (index.rebuilds() != rebuilds) std::fprintf(stderr, "a step rebuilt the index\n");
  std::printf(
      "{\"tokens\": %zu, \"bytes\": %llu, \"rebuild_s_median\": %.6f, \"rebuild_s_min\": %.6f, "
      "\"rebuild_s_max\": %.6f, \"step_s_mean\": %.9f, \"proposed_tokens\": %zu}\n",
      n, static_cast<unsigned long long>(index.bytes()), rebuild[rebuild.size() / 2],
      rebuild.front(), rebuild.back(), step, proposed);
  return 0;
}
