// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Atomic persistence of the lightweight numeric AdaptiveDraftPrior per
// (model_id, drafter_kind) in the node's state directory.
//
// Stores only smoothed acceptance rate, starting depth, and sample count —
// zero prompt, KV, or token content (D-014 privacy-safe).

#ifndef LLMP_RUNTIME_ADAPTIVE_DRAFT_PRIOR_H_
#define LLMP_RUNTIME_ADAPTIVE_DRAFT_PRIOR_H_

#include <expected>
#include <filesystem>
#include <optional>
#include <string>

#include "engine/adaptive_draft.h"

namespace llmp::runtime {

struct AdaptiveDraftPriorKey {
  std::string model_id;
  std::string drafter_kind;
};

std::filesystem::path AdaptiveDraftPriorPath(const std::filesystem::path& state_dir,
                                             const AdaptiveDraftPriorKey& key);

// Loads a persisted prior, or returns std::nullopt when absent, unreadable, or
// invalid (cold start falls back cleanly to controller defaults).
std::optional<engine::AdaptiveDraftPrior> LoadAdaptiveDraftPrior(
    const std::filesystem::path& state_dir, const AdaptiveDraftPriorKey& key);

// Atomically persists a prior into `<state_dir>/adaptive_draft/` using private
// directory/file permissions (0700 / atomic replace).
std::expected<void, std::string> SaveAdaptiveDraftPrior(const std::filesystem::path& state_dir,
                                                        const AdaptiveDraftPriorKey& key,
                                                        const engine::AdaptiveDraftPrior& prior);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_ADAPTIVE_DRAFT_PRIOR_H_
