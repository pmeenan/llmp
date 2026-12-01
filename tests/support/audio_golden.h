// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Slice P4's references in tests (docs/experiments/m35-p4-audio): the
// committed clips, the long clip the generator assembles, the pre-registered
// bounds (their SHA-256 printed first), and the goldens kept on the Sparks
// (~/.local/share/llmp/references/m35-p4/<experiment>/golden/, each the
// committed provenance's). Test support only.

#ifndef LLMP_TESTS_SUPPORT_AUDIO_GOLDEN_H_
#define LLMP_TESTS_SUPPORT_AUDIO_GOLDEN_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "chat/audio.h"
#include "support/golden.h"
#include "v1_frozen.h"

namespace llmp::test_support::audio {

inline constexpr std::string_view kExperiment = "m35-p4-audio";

inline std::string ReadBytes(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
inline std::filesystem::path Experiment() {
  return golden::DefaultPaths().experiments / kExperiment;
}

// A committed clip's samples (inputs/<name>), decoded.
inline std::expected<chat::DecodedAudio, std::string> Clip(std::string_view name) {
  const std::string bytes = ReadBytes(Experiment() / "inputs" / name);
  if (bytes.empty()) return std::unexpected(std::format("no clip {}", name));
  return chat::DecodeAudio(
      std::span(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
}
// The generator's clips, in its order; "garden.wav+forecast.wav" is garden,
// half a second of silence and forecast (audio_gemma4_golden.py encode).
inline const std::vector<std::string>& ClipNames() {
  static const std::vector<std::string> names{"lights.wav", "library.wav", "forecast.wav",
                                              "garden.wav", "garden.wav+forecast.wav"};
  return names;
}
inline std::expected<std::vector<float>, std::string> ClipSamples(std::string_view name) {
  std::vector<float> out;
  std::size_t part = 0;
  for (std::size_t at = 0; at <= name.size();) {
    const auto plus = name.find('+', at);
    const auto piece = name.substr(at, plus == std::string_view::npos ? name.npos : plus - at);
    auto clip = Clip(piece);
    if (!clip) return std::unexpected(clip.error());
    if (clip->header.rate != 16000) return std::unexpected("not a 16 kHz clip");
    if (part++ != 0) out.insert(out.end(), 8000, 0.0F);
    out.insert(out.end(), clip->mono.begin(), clip->mono.end());
    if (plus == std::string_view::npos) break;
    at = plus + 1;
  }
  return out;
}

// The pre-registered bounds, their SHA-256 printed first.
inline std::expected<base::json::Document, std::string> Bounds() {
  const auto path = Experiment() / "bounds-p4.json";
  const std::string text = ReadBytes(path);
  if (text.empty()) return std::unexpected(std::format("no {}", path.string()));
  std::printf("bounds %s sha256 %s\n", path.c_str(),
              base::ToHex(base::Sha256().Update(text).Finish()).c_str());
  auto doc = base::json::Parse(text);
  if (!doc) return std::unexpected("bounds do not parse");
  return std::move(*doc);
}

// A golden kept on the Spark, checked to be the committed provenance's.
inline std::expected<golden::TensorGolden, std::string> Standing(std::string_view experiment,
                                                                 std::string_view file) {
  auto paths = golden::DefaultPaths();
  const auto committed = paths.experiments / experiment / "golden" / "provenance.json";
  paths.experiments = std::filesystem::path(StandingModelsDir()) / "references" / "m35-p4";
  const auto standing = paths.experiments / experiment / "golden" / "provenance.json";
  const std::string want = ReadBytes(committed), have = ReadBytes(standing);
  if (want.empty() || want != have)
    return std::unexpected(
        std::format("{} is not the committed {}", standing.string(), committed.string()));
  return golden::LoadSafetensors(paths, experiment, file);
}
// Where the audio tower is imported from: the unsloth mmproj (`mmproj`, the
// archived GGUF's directory) or, with LLMP_AUDIO_TOWER=safetensors, Gemma 4's
// own release (the HF truth's checkpoint, imported with --component audio:
// per_dim_scale softplus'd by the importer's fold, slice AUDIO-2).
inline bool TowerFromSafetensors() {
  const char* tower = std::getenv("LLMP_AUDIO_TOWER");  // NOLINT(concurrency-mt-unsafe)
  return tower != nullptr && std::string_view(tower) == "safetensors";
}
inline std::expected<std::filesystem::path, std::string> TowerSource(
    const std::filesystem::path& mmproj) {
  if (!TowerFromSafetensors()) return mmproj;
  auto hf = Standing("m35-p4-audio-hf", "audio_hf.safetensors");
  if (!hf) return std::unexpected(hf.error());
  auto checkpoint = hf->checkpoint("google/gemma-4-E4B-it");
  if (!checkpoint) return std::unexpected(checkpoint.error());
  return (*checkpoint)->dir;
}
inline std::expected<std::vector<float>, std::string> Floats(const golden::TensorGolden& g,
                                                             std::string_view name) {
  auto t = g.find(name);
  if (!t) return std::unexpected(t.error());
  return (*t)->AsFloats();
}

// a against the reference b (same length, `width` values a row): relative
// RMS over all and the least row cosine.
struct Spread {
  double rel_rms = 0, min_cosine = 1, max_abs = 0;
};
inline Spread Compare(std::span<const float> a, std::span<const float> b, std::size_t width) {
  Spread s;
  double num = 0, den = 0;
  for (std::size_t r = 0; r * width < b.size(); ++r) {
    double dot = 0, na = 0, nb = 0;
    for (std::size_t i = r * width; i < (r + 1) * width; ++i) {
      const double x = a[i], y = b[i];
      num += (x - y) * (x - y);
      den += y * y;
      dot += x * y;
      na += x * x;
      nb += y * y;
      const double diff = std::abs(x - y);
      if (!std::isfinite(diff)) {
        s.max_abs = std::nan("");
      } else if (std::isfinite(s.max_abs)) {
        s.max_abs = std::max(s.max_abs, diff);
      }
    }
    double cos = 1.0;
    if (!std::isfinite(dot) || !std::isfinite(na) || !std::isfinite(nb)) {
      cos = std::nan("");
    } else if (na > 0.0 && nb > 0.0) {
      cos = dot / std::sqrt(na * nb);
    } else if (na > 0.0 || nb > 0.0) {
      cos = std::nan("");
    }
    if (!std::isfinite(cos)) {
      s.min_cosine = std::nan("");
    } else if (std::isfinite(s.min_cosine)) {
      s.min_cosine = std::min(s.min_cosine, cos);
    }
  }
  s.rel_rms = std::sqrt(num / den);
  return s;
}

}  // namespace llmp::test_support::audio

#endif  // LLMP_TESTS_SUPPORT_AUDIO_GOLDEN_H_
