// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Adaptive speculative draft depth (gamma) controller based on an exponential
// moving average (EMA) of per-step acceptance rate.
//
// Shared across autoregressive drafters (MTP, external assistant drafters) and
// drafterless history-copy speculation (history_rows). Scales gamma smoothly
// across [min_depth .. max_depth] (including beyond K=5, e.g. up to gamma = 8+
// or max_verify_rows - 1) when acceptance is high (code, JSON, RAG, tool calls),
// drops smoothly to 0 (with periodic probing) when acceptance collapses on
// high-entropy prose so overhead stays below ~1%, and periodically overshoot-
// probes gamma + 1 when below max_depth so streams never get stuck low.
//
// Part of the engine core.

#ifndef LLMP_ENGINE_ADAPTIVE_DRAFT_H_
#define LLMP_ENGINE_ADAPTIVE_DRAFT_H_

#include <cstdint>

namespace llmp::engine {

struct AdaptiveDraftConfig {
  std::uint32_t max_depth = 8;
  std::uint32_t min_depth = 0;
  std::uint32_t initial_depth = 3;
  double ema_alpha = 0.25;
  double grow_threshold = 0.70;
  double shrink_threshold = 0.35;
  double skip_threshold = 0.12;
  std::uint32_t probe_interval = 16;      // paused steps at gamma=0 before probing
  std::uint32_t probe_depth = 2;          // draft depth used when probing from gamma=0
  std::uint32_t overshoot_interval = 24;  // active steps at 0 < gamma < max before probing gamma+1
};

// Lightweight numeric prior persisted per (model, drafter_kind) across turns
// and restarts (zero prompt/KV/token content, D-014 privacy-safe).
struct AdaptiveDraftPrior {
  double acceptance_ema = 0.0;
  std::uint32_t initial_depth = 3;
  std::uint64_t samples = 0;
};

class AdaptiveDraftController {
 public:
  explicit AdaptiveDraftController(AdaptiveDraftConfig config = {});

  // Draft depth (gamma) for the next speculative unit. Returns 0 when paused
  // on low acceptance (except on periodic probe steps, when it returns
  // config.probe_depth). When 0 < current_depth < max_depth and
  // overshoot_interval steps have elapsed, probes current_depth + 1.
  std::uint32_t Choose() const;

  // True when the next Choose() is either a paused-state wake-up probe or an
  // active-state overshoot probe (current_depth + 1).
  bool probing() const;

  // Record a completed verify's outcome for this slot. Incomplete units (cut
  // by reply end, context limit, or wave admission) are ignored so they do not
  // bias the EMA. Passing proposed == 0 advances the paused step counter when
  // paused at depth 0.
  void Observe(std::uint32_t proposed, std::uint32_t accepted, bool complete = true);

  // Advance the cooldown counter by one step when speculation was skipped
  // because Choose() returned 0.
  void TickPaused();

  // Reset to initial state (optionally seeded from a persisted prior) at a
  // brand-new conversation boundary.
  void Reset();
  void SeedFromPrior(const AdaptiveDraftPrior& prior);

  // Gently fold this slot's converged EMA into a persisted prior. Returns true
  // when this slot had enough observations to update `prior`.
  bool FoldIntoPrior(AdaptiveDraftPrior& prior) const;

  std::uint32_t current_depth() const { return current_depth_; }
  double acceptance_ema() const { return ema_; }
  std::uint64_t samples() const { return samples_; }
  std::uint32_t paused_steps() const { return paused_steps_; }
  std::uint32_t since_overshoot() const { return since_overshoot_; }
  const AdaptiveDraftConfig& config() const { return config_; }

 private:
  bool IsOvershootProbing() const;

  AdaptiveDraftConfig config_;
  std::uint32_t current_depth_ = 0;
  double ema_ = 0.0;
  std::uint64_t samples_ = 0;
  std::uint64_t observed_samples_ = 0;  // real Observe() calls since Reset/SeedFromPrior
  std::uint32_t full_accept_streak_ = 0;
  std::uint32_t paused_steps_ = 0;
  std::uint32_t since_overshoot_ = 0;
};

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_ADAPTIVE_DRAFT_H_
