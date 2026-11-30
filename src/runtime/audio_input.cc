// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/audio_input.h"

#include <format>
#include <string_view>
#include <variant>
#include <vector>

namespace llmp::runtime {
namespace {

std::expected<std::int64_t, std::string> Int(const spec::ComponentRef& c, std::string_view name) {
  const spec::Param* p = c.Find(name);
  if (p == nullptr || !std::holds_alternative<std::int64_t>(p->value))
    return std::unexpected(std::format("audio.input states no integer {}", name));
  return std::get<std::int64_t>(p->value);
}
std::expected<double, std::string> Real(const spec::ComponentRef& c, std::string_view name) {
  const spec::Param* p = c.Find(name);
  if (p == nullptr) return std::unexpected(std::format("audio.input states no {}", name));
  if (const auto* d = std::get_if<double>(&p->value)) return *d;
  if (const auto* i = std::get_if<std::int64_t>(&p->value)) return static_cast<double>(*i);
  return std::unexpected(std::format("audio.input's {} is not a number", name));
}
std::expected<std::string, std::string> Text(const spec::ComponentRef& c, std::string_view name) {
  const spec::Param* p = c.Find(name);
  if (p == nullptr) return std::string();
  const auto* bytes = std::get_if<std::vector<std::int64_t>>(&p->value);
  if (bytes == nullptr) return std::unexpected(std::format("audio.input's {} is not text", name));
  std::string out;
  for (const auto b : *bytes) {
    if (b < 1 || b > 255)
      return std::unexpected(std::format("audio.input's {} is not UTF-8", name));
    out.push_back(static_cast<char>(b));
  }
  return out;
}

}  // namespace

std::expected<AudioInput, std::string> AudioInputOf(const spec::Stage& stage) {
  if (stage.layers.empty() || stage.layers.front().components.empty() ||
      stage.layers.front().components.front().kind != "audio.input")
    return std::unexpected(std::format("stage {} does not take audio", stage.name));
  const auto& c = stage.layers.front().components.front();
  AudioInput out;
  for (const auto& [name, into] :
       {std::pair<std::string_view, std::uint32_t*>{"rate", &out.mel.rate},
        {"bins", &out.mel.bins},
        {"frame", &out.mel.frame},
        {"hop", &out.mel.hop},
        {"fft", &out.mel.fft},
        {"max_frames", &out.max_frames}}) {
    auto v = Int(c, name);
    if (!v) return std::unexpected(v.error());
    if (*v < 1 || *v > (1LL << 24))
      return std::unexpected("audio.input's geometry is out of range");
    *into = static_cast<std::uint32_t>(*v);
  }
  auto window = Int(c, "window");
  auto lo = Real(c, "min_hz");
  auto hi = Real(c, "max_hz");
  auto floor = Real(c, "mel_floor");
  auto begin = Text(c, "media_begin");
  auto end = Text(c, "media_end");
  for (const auto* e : {&lo, &hi, &floor})
    if (!*e) return std::unexpected(e->error());
  if (!window) return std::unexpected(window.error());
  if (!begin) return std::unexpected(begin.error());
  if (!end) return std::unexpected(end.error());
  out.mel.window = static_cast<std::uint64_t>(*window);
  out.mel.min_hz = *lo;
  out.mel.max_hz = *hi;
  out.mel.mel_floor = *floor;
  out.media_begin = std::move(*begin);
  out.media_end = std::move(*end);
  auto transcribe = Text(c, "transcribe");
  if (!transcribe) return std::unexpected(transcribe.error());
  out.transcribe = std::move(*transcribe);
  if (const spec::Param* p = c.Find("wrap")) {
    const auto* name = std::get_if<std::string>(&p->value);
    if (name == nullptr || (*name != "window" && *name != "clip"))
      return std::unexpected("audio.input's wrap is not window or clip");
    out.wrap_clip = *name == "clip";
  }
  if (const spec::Param* p = c.Find("transcribe_before")) {
    const auto* flag = std::get_if<bool>(&p->value);
    if (flag == nullptr) return std::unexpected("audio.input's transcribe_before is not a flag");
    out.transcribe_before = *flag;
  }
  if (const spec::Param* p = c.Find("style")) {
    const auto* name = std::get_if<std::string>(&p->value);
    if (name == nullptr || (*name != "gemma4" && *name != "whisper" &&
                            *name != "slaney_magnitude" && *name != "whisper_unpadded"))
      return std::unexpected(
          "audio.input's style is not gemma4, whisper, slaney_magnitude or whisper_unpadded");
    if (*name == "whisper")
      out.mel.style = chat::MelStyle::kWhisper;
    else if (*name == "whisper_unpadded")
      out.mel.style = chat::MelStyle::kWhisperUnpadded;
    else if (*name == "slaney_magnitude")
      out.mel.style = chat::MelStyle::kSlaneyMagnitude;
    else
      out.mel.style = chat::MelStyle::kGemma4;
  }
  if (auto ok = chat::ValidateMelSpec(out.mel); !ok) return std::unexpected(ok.error());
  if (chat::MelFrames(out.mel.window, out.mel) > out.max_frames)
    return std::unexpected("audio.input's window holds more frames than its max_frames");
  return out;
}

}  // namespace llmp::runtime
