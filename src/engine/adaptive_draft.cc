// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/adaptive_draft.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace llmp::engine {

AdaptiveDraftController::AdaptiveDraftController(AdaptiveDraftConfig config) : config_(config) {
  config_.min_depth = std::min(config_.min_depth, config_.max_depth);
  config_.initial_depth = std::clamp(config_.initial_depth, config_.min_depth, config_.max_depth);
  if (!std::isfinite(config_.ema_alpha) || config_.ema_alpha <= 0.0 || config_.ema_alpha > 1.0) {
    config_.ema_alpha = 0.25;
  }
  if (!std::isfinite(config_.grow_threshold)) config_.grow_threshold = 0.70;
  if (!std::isfinite(config_.shrink_threshold)) config_.shrink_threshold = 0.35;
  if (!std::isfinite(config_.skip_threshold)) config_.skip_threshold = 0.12;
  config_.probe_depth =
      config_.max_depth == 0 ? 0U : std::clamp(config_.probe_depth, 1U, config_.max_depth);
  current_depth_ = config_.initial_depth;
}

bool AdaptiveDraftController::IsOvershootProbing() const {
  return config_.max_depth > 0 && current_depth_ > 0 && current_depth_ < config_.max_depth &&
         config_.overshoot_interval > 0 && since_overshoot_ >= config_.overshoot_interval;
}

std::uint32_t AdaptiveDraftController::Choose() const {
  if (config_.max_depth == 0) return 0U;
  if (current_depth_ == 0) {
    if (config_.probe_interval > 0 && paused_steps_ >= config_.probe_interval) {
      return config_.probe_depth;
    }
    return 0U;
  }
  if (IsOvershootProbing()) {
    return std::min(config_.max_depth, current_depth_ + 1U);
  }
  return current_depth_;
}

bool AdaptiveDraftController::probing() const {
  if (config_.max_depth == 0) return false;
  if (current_depth_ == 0) {
    return config_.probe_interval > 0 && paused_steps_ >= config_.probe_interval;
  }
  return IsOvershootProbing();
}

void AdaptiveDraftController::Observe(std::uint32_t proposed, std::uint32_t accepted,
                                      bool complete) {
  if (config_.max_depth == 0) return;
  if (proposed == 0) {
    TickPaused();
    return;
  }
  if (!complete) return;

  const std::uint32_t clamped = std::min(accepted, proposed);
  const double rate = static_cast<double>(clamped) / static_cast<double>(proposed);
  const bool was_overshoot = IsOvershootProbing();

  if (samples_ == 0) {
    ema_ = rate;
  } else if (!was_overshoot || rate >= config_.shrink_threshold) {
    ema_ += config_.ema_alpha * (rate - ema_);
  }
  ++samples_;
  ++observed_samples_;

  if (current_depth_ == 0) {
    // A wake-up probe unit just completed while paused.
    paused_steps_ = 0;
    since_overshoot_ = 0;
    if (rate >= config_.shrink_threshold ||
        (clamped >= 1U && rate >= config_.skip_threshold * 2.0)) {
      current_depth_ =
          std::clamp(std::max(1U, config_.probe_depth), config_.min_depth, config_.max_depth);
      ema_ = std::max(ema_, rate);
      full_accept_streak_ = clamped == proposed ? 1U : 0U;
    }
    return;
  }

  if (was_overshoot) {
    since_overshoot_ = 0;
    if (clamped == proposed || rate >= config_.grow_threshold) {
      current_depth_ = std::min(config_.max_depth, current_depth_ + 1U);
      full_accept_streak_ = clamped == proposed ? 1U : 0U;
    }
    return;
  }

  const std::uint32_t snapped_depth =
      current_depth_ == 0U ? 0U : (std::bit_floor(current_depth_ + 1U) - 1U);
  if (clamped == proposed && proposed >= snapped_depth) {
    ++full_accept_streak_;
    if (current_depth_ < config_.max_depth &&
        (ema_ >= config_.grow_threshold || full_accept_streak_ >= 2U)) {
      if (proposed >= 4U) {
        // Jump directly to the next canonical bucket (e.g. 7 -> 15) so
        // canonical-snapped callers never stall at intermediate depths like 11.
        const std::uint32_t next_bucket = std::bit_ceil(current_depth_ + 2U) - 1U;
        current_depth_ = std::min(config_.max_depth, std::max(current_depth_ + 1U, next_bucket));
      } else {
        const std::uint32_t step = (full_accept_streak_ >= 3U && ema_ >= 0.85) ? 2U : 1U;
        current_depth_ = std::min(config_.max_depth, current_depth_ + step);
      }
      since_overshoot_ = 0;
    } else if (current_depth_ < config_.max_depth) {
      ++since_overshoot_;
    }
    return;
  }

  full_accept_streak_ = 0;
  if (ema_ >= config_.grow_threshold && rate >= config_.grow_threshold &&
      current_depth_ < config_.max_depth) {
    current_depth_ = std::min(config_.max_depth, current_depth_ + 1U);
    since_overshoot_ = 0;
  } else if (config_.min_depth == 0 && samples_ >= 3U && ema_ < config_.skip_threshold) {
    current_depth_ = 0;
    paused_steps_ = 0;
    since_overshoot_ = 0;
  } else if (ema_ < config_.shrink_threshold && current_depth_ > config_.min_depth) {
    current_depth_ = std::max(config_.min_depth, current_depth_ - 1U);
    since_overshoot_ = 0;
    if (current_depth_ == 0) paused_steps_ = 0;
  } else if (current_depth_ < config_.max_depth) {
    ++since_overshoot_;
  }
}

void AdaptiveDraftController::TickPaused() {
  if (current_depth_ == 0 && config_.max_depth > 0) {
    ++paused_steps_;
  }
}

void AdaptiveDraftController::Reset() {
  current_depth_ = config_.initial_depth;
  ema_ = 0.0;
  samples_ = 0;
  observed_samples_ = 0;
  full_accept_streak_ = 0;
  paused_steps_ = 0;
  since_overshoot_ = 0;
}

void AdaptiveDraftController::SeedFromPrior(const AdaptiveDraftPrior& prior) {
  Reset();
  if (config_.max_depth == 0 || prior.samples == 0 || !std::isfinite(prior.acceptance_ema)) return;
  current_depth_ = std::clamp(prior.initial_depth, config_.min_depth, config_.max_depth);
  ema_ = std::clamp(prior.acceptance_ema, 0.0, 1.0);
  // Cap prior pseudo-weight so a fresh conversation adapts rapidly if the user
  // switches domains (e.g. from code to prose or vice versa).
  samples_ = std::min<std::uint64_t>(prior.samples, 4U);
}

bool AdaptiveDraftController::FoldIntoPrior(AdaptiveDraftPrior& prior) const {
  if (config_.max_depth == 0 || observed_samples_ < 4U) return false;
  constexpr double kPriorAlpha = 0.25;
  if (prior.samples == 0 || !std::isfinite(prior.acceptance_ema)) {
    prior.acceptance_ema = ema_;
    prior.initial_depth = current_depth_;
  } else {
    prior.acceptance_ema =
        std::clamp(prior.acceptance_ema + (kPriorAlpha * (ema_ - prior.acceptance_ema)), 0.0, 1.0);
    const double blended_depth = static_cast<double>(prior.initial_depth) +
                                 (kPriorAlpha * (static_cast<double>(current_depth_) -
                                                 static_cast<double>(prior.initial_depth)));
    prior.initial_depth = static_cast<std::uint32_t>(
        std::clamp(std::llround(blended_depth), static_cast<long long>(config_.min_depth),
                   static_cast<long long>(config_.max_depth)));
  }
  prior.samples += observed_samples_;
  return true;
}

}  // namespace llmp::engine
