// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/adaptive_draft_prior.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <string_view>

#include "base/json.h"
#include "base/sha256.h"
#include "platform/files.h"
#include "platform/kept_files.h"

namespace llmp::runtime {
namespace {

namespace fs = std::filesystem;
namespace json = llmp::base::json;

constexpr std::string_view kPriorDir = "adaptive_draft";
constexpr std::string_view kPriorFormat = "llmp-adaptive-draft-prior-v1";
constexpr std::size_t kMaxPriorBytes = 4096;
constexpr std::uint32_t kMaxPersistedDepth = 64;

std::string PriorFilename(const AdaptiveDraftPriorKey& key) {
  const std::string material = std::format("{}\n{}", key.model_id, key.drafter_kind);
  const std::string digest = base::ToHex(base::Sha256().Update(material).Finish());
  return std::format("{}.json", std::string_view(digest).substr(0, 24));
}

}  // namespace

fs::path AdaptiveDraftPriorPath(const fs::path& state_dir, const AdaptiveDraftPriorKey& key) {
  return state_dir / kPriorDir / PriorFilename(key);
}

std::optional<engine::AdaptiveDraftPrior> LoadAdaptiveDraftPrior(const fs::path& state_dir,
                                                                 const AdaptiveDraftPriorKey& key) {
  if (state_dir.empty() || key.model_id.empty() || key.drafter_kind.empty()) return std::nullopt;
  const auto text = platform::ReadSmallFile(AdaptiveDraftPriorPath(state_dir, key), kMaxPriorBytes);
  if (!text) return std::nullopt;

  json::Limits limits;
  limits.max_bytes = kMaxPriorBytes;
  auto doc = json::Parse(*text, limits);
  if (!doc || !doc->root().is_object()) return std::nullopt;

  const json::Value root = doc->root();
  const auto fmt = root.find("format");
  if (!fmt || !fmt->is_string() || fmt->string() != kPriorFormat) return std::nullopt;

  const auto ema_v = root.find("ema");
  const auto depth_v = root.find("depth");
  const auto samples_v = root.find("samples");
  if (!ema_v || !ema_v->is_number() || !depth_v || !depth_v->is_integer() || !samples_v ||
      !samples_v->is_integer()) {
    return std::nullopt;
  }
  const auto ema = ema_v->float64();
  const auto depth = depth_v->int64();
  const auto samples = samples_v->int64();
  if (!ema || !std::isfinite(*ema) || *ema < 0.0 || *ema > 1.0) return std::nullopt;
  if (!depth || *depth < 0 || *depth > static_cast<std::int64_t>(kMaxPersistedDepth)) {
    return std::nullopt;
  }
  if (!samples || *samples <= 0) return std::nullopt;

  return engine::AdaptiveDraftPrior{
      .acceptance_ema = *ema,
      .initial_depth = static_cast<std::uint32_t>(*depth),
      .samples = static_cast<std::uint64_t>(*samples),
  };
}

std::expected<void, std::string> SaveAdaptiveDraftPrior(const fs::path& state_dir,
                                                        const AdaptiveDraftPriorKey& key,
                                                        const engine::AdaptiveDraftPrior& prior) {
  if (state_dir.empty() || key.model_id.empty() || key.drafter_kind.empty()) {
    return std::unexpected("adaptive draft prior requires a state directory and key");
  }
  if (!std::isfinite(prior.acceptance_ema) || prior.samples == 0) {
    return std::unexpected("adaptive draft prior has no valid observations");
  }
  std::error_code ec;
  fs::create_directories(state_dir, ec);
  if (ec) {
    return std::unexpected(std::format("{}: {}", state_dir.string(), ec.message()));
  }
  const fs::path dir = state_dir / kPriorDir;
  const auto dfd = platform::OpenPrivateDirectory(-1, dir.c_str());
  if (!dfd) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    return std::unexpected(std::format("{}: {}", dir.string(), std::strerror(dfd.error())));
  }
  const double clamped_ema = std::clamp(prior.acceptance_ema, 0.0, 1.0);
  const std::uint32_t clamped_depth = std::min(prior.initial_depth, kMaxPersistedDepth);
  const std::string payload =
      std::format("{{\"format\":\"{}\",\"ema\":{:.6f},\"depth\":{},\"samples\":{}}}\n",
                  kPriorFormat, clamped_ema, clamped_depth, prior.samples);
  const std::string name = PriorFilename(key);
  const auto written = platform::ReplacePrivateFile(*dfd, name.c_str(), payload);
  (void)::close(*dfd);
  if (!written) {
    return std::unexpected(
        // NOLINTNEXTLINE(concurrency-mt-unsafe)
        std::format("{}: {}", (dir / name).string(), std::strerror(written.error())));
  }
  return {};
}

}  // namespace llmp::runtime
