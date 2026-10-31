// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/prefill.h"

#include <algorithm>
#include <chrono>
#include <format>

namespace llmp::runtime {

std::uint32_t PrefillChunkRows(std::uint32_t context, std::optional<std::uint32_t> configured,
                               std::uint32_t preferred, std::uint32_t most) {
  if (context < 2) {
    return 0;
  }
  const std::uint32_t rows = std::min({configured.value_or(preferred), most, context - 1});
  return rows < kPrefillRowTile ? rows : rows - (rows % kPrefillRowTile);
}

std::uint32_t PrefillRows(std::uint32_t remaining, std::uint32_t maximum) {
  std::uint32_t rows = std::min(remaining, maximum);
  if (rows >= kPrefillTiledFrom) rows -= rows % kPrefillRowTile;
  return rows;
}

std::expected<PrefillRun, std::string> RunPrefillChunks(std::uint32_t from, std::uint32_t end,
                                                        std::uint32_t rows,
                                                        const PrefillChunk& chunk,
                                                        const PrefillGoOn& go_on) {
  using Clock = std::chrono::steady_clock;
  PrefillRun run{.end = from, .chunks = 0, .stopped = false, .longest = 0};
  if (rows == 0 && from < end) {
    return std::unexpected("a prefill chunk of 0 rows");
  }
  while (run.end < end) {
    const std::uint32_t n = PrefillRows(end - run.end, rows);
    if (go_on && !go_on(n)) {
      run.stopped = true;
      return run;
    }
    const auto started = Clock::now();
    if (auto r = chunk(run.end, n); !r) {
      return std::unexpected(std::format("the chunk at {}: {}", run.end, r.error()));
    }
    run.longest =
        std::max(run.longest, std::chrono::duration<double>(Clock::now() - started).count());
    run.end += n;
    ++run.chunks;
  }
  return run;
}

std::uint32_t PredictPrefillLaunches(std::uint32_t from, std::uint32_t end, std::uint32_t rows) {
  if (rows == 0 || from >= end) {
    return 0;
  }
  std::uint32_t at = from;
  std::uint32_t count = 0;
  while (at < end) {
    const std::uint32_t n = PrefillRows(end - at, rows);
    if (n == 0) {
      break;
    }
    at += n;
    ++count;
  }
  return count;
}

PrefillHitCheck VerifyPrefillHitLaunches(std::uint32_t prompt_tokens, std::uint32_t reused_tokens,
                                         std::uint32_t chunk_rows,
                                         std::uint32_t observed_launches) {
  const std::uint32_t from = std::min(reused_tokens, prompt_tokens);
  const std::uint32_t predicted = PredictPrefillLaunches(from, prompt_tokens, chunk_rows);
  return PrefillHitCheck{
      .predicted_launches = predicted,
      .observed_launches = observed_launches,
      .matched = (predicted == observed_launches),
  };
}

}  // namespace llmp::runtime
