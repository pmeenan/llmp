// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/engine_vision.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <utility>
#include <variant>

#include "chat/media_decode.h"
#include "chat/media_intake.h"
#include "components/image_grid.h"
#include "runtime/vision_input.h"

namespace llmp::runtime {
namespace {

std::unexpected<std::string> Error(std::string what) { return std::unexpected(std::move(what)); }

std::uint64_t Nanoseconds(std::chrono::steady_clock::duration d) {
  return static_cast<std::uint64_t>(
      std::max<std::int64_t>(0, std::chrono::duration_cast<std::chrono::nanoseconds>(d).count()));
}

// A typed candidate's ID: the staged executor's handle with this bit set
// (the LLM's handles never carry it; one that would is not offered), as
// the composite runner's (engine_pipeline.cc).
// A video recipe (image.input video_* or paired temporal-patch-2 tower) is
// served only for a model+tower whose reply-score gate (G4) has passed, bound
// to both its recipe kind and its qualified identity:
// - Gemma 4 (VideoText::kMmSs): 26B-A4B (hidden 2816) passed P5b G4
//   (docs/experiments/m35-p5-video/README.md#p5b); 31B (5376) stays refused
//   (controls fell inside on the count clip).
// - Qwen3-VL (VideoText::kSeconds): Qwen3.8-27B + qwen38-vision (hidden 5120,
//   pinned by encoder artifact ID) passed P5c G4
//   (docs/experiments/m35-p5-video/README.md#p5c-qwen3-vl-video); other
//   5120-wide qwen3vl_merger towers (e.g. clef-vision) stay refused until
//   their own G4 passes.
bool VideoQualified(chat::VideoText text, std::uint32_t llm_width, std::string_view artifact) {
  if (text == chat::VideoText::kMmSs) return llm_width == 2816;
  if (text == chat::VideoText::kSeconds) {
    constexpr std::array<std::string_view, 2> kQualifiedQwen3vlArtifacts{
        "2d0e830e04c48163559b8e3a37a3082647446a25a4f026fa05ad5d81c91bb5ad",
        "b397dd9ebd751ebe8877319f0276e508d217aa227922e01ffd01570e4a868a4d"};
    return llm_width == 5120 && std::ranges::find(kQualifiedQwen3vlArtifacts, artifact) !=
                                    kQualifiedQwen3vlArtifacts.end();
  }
  return false;
}

// Bit 57 (under bit 63 + half bits 59..61) tags BindPipelineTyped's compiled
// SpatialGraph cache entries (StagedExecution uses up to bit 56; bit 62 is
// reserved for EnginePipeline's own typed candidates).
constexpr std::uint64_t kTypedGraphCacheBit = std::uint64_t{1} << 57U;
constexpr std::uint64_t kTypedCandidate = std::uint64_t{1} << 63U;
// A typed candidate's half (its encoder's index) in bits 59..61: below bit
// 62, which a pipeline's own typed candidates take (engine_pipeline.cc).
constexpr unsigned kHalfShift = 59U;
constexpr std::uint64_t kHalfMask = std::uint64_t{7} << kHalfShift;
constexpr std::uint64_t kPipelineTypedBit = std::uint64_t{1} << 62U;
constexpr std::uint64_t kTypedTagMask = kTypedCandidate | kHalfMask | kTypedGraphCacheBit;
constexpr std::size_t kMaxEncoderHalves = 8;

// image.input's text parameter (UTF-8 bytes, a spec string being a name).
std::expected<std::string, std::string> Text(const spec::ComponentRef& c, std::string_view name) {
  const spec::Param* p = c.Find(name);
  const auto* bytes = p != nullptr ? std::get_if<std::vector<std::int64_t>>(&p->value) : nullptr;
  if (bytes == nullptr || bytes->empty())
    return Error(std::format("image.input states no {} (the text around an image's rows)", name));
  std::string out;
  for (const std::int64_t b : *bytes) {
    if (b < 1 || b > 255) return Error(std::format("image.input's {} is not UTF-8 bytes", name));
    out.push_back(static_cast<char>(static_cast<unsigned char>(b)));
  }
  return out;
}

}  // namespace

std::expected<VisionContract, std::string> VisionContractOf(const spec::Stage& stage,
                                                            std::string_view artifact,
                                                            std::uint32_t rows,
                                                            std::uint32_t width) {
  if (auto audio = AudioInputOf(stage)) {
    // An audio encoder (P4): its windows' rows attend causally as text (HF
    // Gemma 4's bidirectional attention is the vision tokens' alone).
    if (rows == 0 || width == 0) return Error("the encoder outputs no rows");
    if (audio->media_begin.empty() || audio->media_end.empty())
      return Error("audio.input states no text around a clip's rows");
    VisionContract out{.begin = audio->media_begin,
                       .end = audio->media_end,
                       .rows = rows,
                       .width = width,
                       .spans = VisionSpans::kNone,
                       .audio = true,
                       .audio_input = *audio};
    base::Sha256 identity;
    identity.Update("llmp-audio-encoder-v1");
    identity.Update(artifact);
    const auto& m = audio->mel;
    const std::array<std::uint64_t, 8> fields{
        m.rate, m.bins,   m.frame,           m.hop,
        m.fft,  m.window, audio->max_frames, (std::uint64_t{rows} << 32U) | width};
    identity.Update(std::as_bytes(std::span(fields)));
    const std::array<double, 3> reals{m.min_hz, m.max_hz, m.mel_floor};
    identity.Update(std::as_bytes(std::span(reals)));
    identity.Update(out.begin);
    identity.Update(std::string_view("\0", 1));
    identity.Update(out.end);
    out.identity = identity.Finish();
    return out;
  }
  auto input = VisionInputOf(stage);
  if (!input) return Error(input.error());
  const auto& first = stage.layers.front().components.front();
  std::string begin;
  if (first.Find("media_begin") != nullptr) {
    auto b = Text(first, "media_begin");
    if (!b) return Error(b.error());
    begin = std::move(*b);
  }
  auto end = Text(first, "media_end");
  if (!end) return Error(end.error());
  std::string row_break;
  if (first.Find("media_break") != nullptr) {
    auto rb = Text(first, "media_break");
    if (!rb) return Error(rb.error());
    row_break = std::move(*rb);
  }
  std::string placeholder;
  if (first.Find("media_placeholder") != nullptr) {
    auto ph = Text(first, "media_placeholder");
    if (!ph) return Error(ph.error());
    placeholder = std::move(*ph);
  }
  if (rows == 0 || width == 0) return Error("the encoder outputs no rows");
  VisionContract out{.input = *input,
                     .begin = std::move(begin),
                     .end = *end,
                     .row_break = std::move(row_break),
                     .placeholder = std::move(placeholder),
                     .rows = rows,
                     .width = width,
                     .identity = {}};
  if (first.Find("block_separator")) {
    auto separator = Text(first, "block_separator");
    if (!separator) return Error(separator.error());
    out.block_separator = std::move(*separator);
  }
  if (first.Find("video_begin") || first.Find("video_end")) {
    auto start = Text(first, "video_begin");
    auto stop = Text(first, "video_end");
    if (!start || !stop) return Error("invalid outer video delimiters");
    out.video_begin = std::move(*start);
    out.video_end = std::move(*stop);
  }
  if (const auto* merge = first.Find("row_end_merge")) {
    const auto* value = std::get_if<std::int64_t>(&merge->value);
    if (!value || *value < 2 || *value > 4 || input->align == 0 || input->align % *value != 0 ||
        input->max_pixels == 0 || input->min_pixels > UINT32_MAX)
      return Error("invalid learned row-ending geometry");
    const auto budget = input->max_pixels / input->align / input->align;
    if (budget < 4 || rows < 4) return Error("no room for a row and its boundary tokens");
    out.rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(budget, rows));
    out.row_end_merge = static_cast<std::uint32_t>(*value);
  }
  // How its rows attend in the LLM (absent: every layer, as before).
  if (const spec::Param* p = first.Find("span_layers"); p != nullptr) {
    const auto* name = std::get_if<std::string>(&p->value);
    if (name == nullptr || (*name != "all" && *name != "windowed" && *name != "none"))
      return Error("image.input's span_layers is not all, windowed or none");
    if (*name == "windowed") {
      out.spans = VisionSpans::kWindowed;
    } else if (*name == "none") {
      out.spans = VisionSpans::kNone;
    } else {
      out.spans = VisionSpans::kAll;
    }
  }
  if (const spec::Param* p = first.Find("video_frames"); p != nullptr) {
    const auto* n = std::get_if<std::int64_t>(&p->value);
    const spec::Param* c = first.Find("video_cells");
    const spec::Param* t = first.Find("video_text");
    const auto* cells = c != nullptr ? std::get_if<std::int64_t>(&c->value) : nullptr;
    const auto* text = t != nullptr ? std::get_if<std::string>(&t->value) : nullptr;
    if (n == nullptr || *n < 0 || *n > (1 << 16) || cells == nullptr || *cells <= 0 ||
        text == nullptr || (*text != "mmss" && *text != "seconds" && *text != "seconds_after") ||
        out.input.align == 0)
      return Error(
          "image.input's video_frames needs video_cells, video_text mmss|seconds|seconds_after and "
          "an align");
    const auto opt_int = [&](std::string_view name, std::int64_t fb) -> std::int64_t {
      const spec::Param* fp = first.Find(name);
      const auto* v = fp != nullptr ? std::get_if<std::int64_t>(&fp->value) : nullptr;
      return v != nullptr ? *v : fb;
    };
    const auto opt_real = [&](std::string_view name, double fb) -> double {
      const spec::Param* fp = first.Find(name);
      const auto* v = fp != nullptr ? std::get_if<double>(&fp->value) : nullptr;
      return v != nullptr ? *v : fb;
    };
    const bool is_seconds = *text != "mmss";
    auto video_text = is_seconds ? chat::VideoText::kSeconds : chat::VideoText::kMmSs;
    if (*text == "seconds_after") video_text = chat::VideoText::kSecondsAfter;
    out.video = {.frames = static_cast<std::uint32_t>(*n),
                 .cells = static_cast<std::uint32_t>(*cells),
                 .align = out.input.align,
                 .text = video_text,
                 .fps = opt_real("video_fps", is_seconds ? 2.0 : 0.0),
                 .min_frames = static_cast<std::uint32_t>(
                     std::max<std::int64_t>(0, opt_int("video_min_frames", is_seconds ? 4 : 0))),
                 .temporal_patch = static_cast<std::uint32_t>(std::clamp<std::int64_t>(
                     opt_int("video_temporal_patch", is_seconds ? 2 : 1), 1, 16)),
                 .min_pixels = static_cast<std::uint64_t>(
                     std::max<std::int64_t>(0, opt_int("video_min_pixels", is_seconds ? 4096 : 0))),
                 .max_pixels = static_cast<std::uint64_t>(std::max<std::int64_t>(
                     0, opt_int("video_max_pixels", is_seconds ? 25165824 : 0))),
                 .max_frame_pixels = out.input.max_pixels,
                 .wrap_outer = is_seconds,
                 .pad = out.input.pad,
                 .qualified = VideoQualified(video_text, out.width, artifact)};
  } else if (out.input.align != 0 && out.spans == VisionSpans::kNone) {
    // Paired temporal-patch-2 vision tower (Qwen3-VL / Qwen3.5 qwen3vl_merger):
    // conv.spatial with paired=true collapses 2 frames into 1 spatial grid.
    // Derive the Qwen3VLVideoProcessor recipe from the stored stage without
    // requiring re-import of existing published tower artifacts.
    bool has_paired_conv = false;
    for (const auto& layer : stage.layers) {
      for (const auto& comp : layer.components) {
        if (comp.kind == "conv.spatial") {
          const spec::Param* paired = comp.Find("paired");
          if (paired != nullptr) {
            const auto* b = std::get_if<bool>(&paired->value);
            if (b != nullptr && *b) has_paired_conv = true;
          }
        }
      }
    }
    if (has_paired_conv) {
      out.video = {.frames = 768,
                   .cells = 768,
                   .align = out.input.align,
                   .text = chat::VideoText::kSeconds,
                   .fps = 2.0,
                   .min_frames = 4,
                   .temporal_patch = 2,
                   .min_pixels = 4096,
                   .max_pixels = 25165824,
                   .max_frame_pixels = out.input.max_pixels,
                   .wrap_outer = true,
                   .qualified = VideoQualified(chat::VideoText::kSeconds, out.width, artifact)};
    }
  }
  if (const spec::Param* p = first.Find("deepstack_layers"); p != nullptr) {
    const auto* layers = std::get_if<std::vector<std::int64_t>>(&p->value);
    if (layers == nullptr || layers->size() > engine::kMaxLayerInject)
      return Error("image.input's deepstack_layers is invalid or exceeds limit");
    out.deepstack_layers.reserve(layers->size());
    for (const std::int64_t l : *layers) {
      if (l < 0 || l > 1024) return Error("image.input's deepstack_layers index is out of range");
      out.deepstack_layers.push_back(static_cast<std::uint32_t>(l));
    }
  }
  if (const spec::Param* p = first.Find("on_demand_encoder"); p != nullptr) {
    if (const auto* b = std::get_if<bool>(&p->value); b != nullptr) out.on_demand_encoder = *b;
  }
  base::Sha256 identity;
  identity.Update("llmp-vision-encoder-v1");
  identity.Update(artifact);
  const std::array<std::uint64_t, 8> fields{out.input.width,
                                            out.input.height,
                                            static_cast<std::uint64_t>(out.input.filter),
                                            static_cast<std::uint64_t>(out.input.pad),
                                            out.input.pad_color[0],
                                            out.input.pad_color[1],
                                            out.input.pad_color[2],
                                            (std::uint64_t{rows} << 32U) | width};
  identity.Update(std::as_bytes(std::span(fields)));
  if (out.input.align != 0 || out.spans != VisionSpans::kAll || out.input.max_tiles_per_side != 0) {
    // A dynamic geometry's fit, tiling, and the rows' layers (P3a-3, P3b-2).
    const std::array<std::uint64_t, 5> dynamic{
        out.input.align, out.input.min_pixels, out.input.max_pixels,
        static_cast<std::uint64_t>(out.spans), out.input.max_tiles_per_side};
    identity.Update("dynamic");
    identity.Update(std::as_bytes(std::span(dynamic)));
  }
  if (!out.deepstack_layers.empty()) {
    identity.Update("deepstack");
    identity.Update(std::as_bytes(std::span(out.deepstack_layers)));
  }
  identity.Update(out.begin);
  identity.Update(std::string_view("\0", 1));
  identity.Update(out.end);
  if (!out.row_break.empty()) {
    identity.Update(std::string_view("\0rb", 3));
    identity.Update(out.row_break);
  }
  if (!out.placeholder.empty()) {
    identity.Update(std::string_view("\0ph", 3));
    identity.Update(out.placeholder);
  }
  if (out.input.white_alpha_bg) {
    identity.Update(std::string_view("\0wab", 4));
  }
  out.identity = identity.Finish();
  return out;
}

components::SpatialShape EncoderInputShape(const VisionContract& contract, std::uint32_t width,
                                           std::uint32_t height, std::uint32_t frames) {
  // An audio window's features: planes [bins, frames, 1].
  if (contract.audio) return {width, height, 1, 1};
  if (contract.input.align == 0)
    return {1, std::uint64_t{contract.input.width} * contract.input.height, 3, 1};
  return {width, height, 3, std::max<std::uint32_t>(1, frames)};
}

// Use the same patch grid for planning, reduced decode and actual resize.
// The merger pads partial cells after the transformer, never in pixel space.
chat::ImageInputSpec ImageFit(const VisionContract& contract, std::uint32_t width,
                              std::uint32_t height, std::uint64_t most) {
  auto input = chat::WithMostPixels(contract.input, most);
  if (contract.row_end_merge == 0 || width == 0 || height == 0 || width > 65536 || height > 65536)
    return input;
  const auto cell = input.align;
  const auto limit = std::min<std::uint64_t>(contract.rows, input.max_pixels / cell / cell);
  if (limit < 4) return input;
  const auto plan = components::PlanImageGrid(
      width, height, cell / contract.row_end_merge, contract.row_end_merge,
      static_cast<std::uint32_t>(limit), static_cast<std::uint32_t>(input.min_pixels), 0);
  input.width = plan.best_width;
  input.height = plan.best_height;
  input.align = 0;
  return input;
}

std::expected<EncoderGrid, std::string> EncoderGridOf(const VisionContract& contract,
                                                      std::uint32_t width, std::uint32_t height,
                                                      std::uint64_t most) {
  if (contract.input.align == 0) return EncoderGrid{};
  if (!contract.stage) return Error("the encoder's contract holds no stage");
  auto fitted = chat::FitSizeOf(width, height, ImageFit(contract, width, height, most));
  if (!fitted) return Error(fitted.error());
  auto out = components::InferSpatialStage(
      *contract.stage, EncoderInputShape(contract, fitted->width, fitted->height));
  if (!out) return Error(out.error());
  const std::uint64_t rows = out->width * out->height;
  if (out->images != 1 || rows == 0 || rows > contract.rows ||
      out->channels != contract.row_values())
    return Error(std::format(
        "the encoder's output [{}, {}, {}, {}] for a {} x {} image is not "
        "one image's rows",
        out->width, out->height, out->channels, out->images, fitted->width, fitted->height));
  return EncoderGrid{.width = static_cast<std::uint32_t>(out->width),
                     .height = static_cast<std::uint32_t>(out->height)};
}

std::optional<std::string> MediaChunkRefusal(VisionSpans spans, std::uint32_t chunk,
                                             std::uint32_t rows) {
  // Bidirectional rows are never split across chunks, so the media chunk
  // must hold an image's; causal rows (span_layers none: Qwen3-VL's,
  // Gemma 4 E2B/E4B's) are prompt rows like any other, which any chunk
  // boundary may cut (the chunk is still raised toward them).
  if (spans == VisionSpans::kNone || chunk >= rows) return std::nullopt;
  return std::format("its media chunk holds {} rows, an image takes {}", chunk, rows);
}

std::expected<std::uint32_t, std::string> EncoderRowsOf(const VisionContract& contract,
                                                        std::uint32_t width, std::uint32_t height,
                                                        std::uint64_t most) {
  if (contract.input.max_tiles_per_side != 0) {
    auto tiles = chat::PlanTiles(width, height, contract.input);
    if (!tiles) return Error(tiles.error());
    return tiles->tile_count * contract.rows;
  }
  if (contract.input.align == 0) return contract.rows;
  auto grid = EncoderGridOf(contract, width, height, most);
  if (!grid) return Error(grid.error());
  return grid->width * grid->height;
}

std::expected<std::uint32_t, std::string> AudioRowsOf(const VisionContract& contract,
                                                      std::uint32_t frames) {
  if (!contract.audio || !contract.stage) return Error("the encoder takes no audio");
  if (frames == 0 || frames > contract.audio_input.max_frames)
    return Error(std::format("an audio window of {} frames is outside the encoder's 1 to {}",
                             frames, contract.audio_input.max_frames));
  auto out = components::InferSpatialStage(
      *contract.stage, EncoderInputShape(contract, contract.audio_input.mel.bins, frames));
  if (!out) return Error(out.error());
  const std::uint64_t rows = out->width * out->height;
  if (out->images != 1 || rows == 0 || rows > contract.rows ||
      out->channels != contract.row_values())
    return Error("the encoder's output for an audio window is not its rows");
  return static_cast<std::uint32_t>(rows);
}

namespace {
std::atomic<std::uint64_t> g_audio_plans{0};
}  // namespace

std::uint64_t AudioPlansMade() { return g_audio_plans.load(std::memory_order_relaxed); }

std::expected<AudioPlan, std::string> PlanAudio(const VisionContract& contract,
                                                std::span<const std::uint8_t> bytes) {
  g_audio_plans.fetch_add(1, std::memory_order_relaxed);
  if (!contract.audio) return Error("the encoder takes no audio");
  auto header = chat::InspectAudio(bytes);
  if (!header) return Error(header.error());
  const auto& mel = contract.audio_input.mel;
  AudioPlan plan{.header = *header};
  // The resampler's count (chat::Resample: ceil(n · to / from)).
  if (header->rate == mel.rate) {
    plan.samples = header->frames;
  } else {
    unsigned __int128 product = static_cast<unsigned __int128>(header->frames) * mel.rate;
    plan.samples = static_cast<std::uint64_t>((product / header->rate) +
                                              (product % header->rate != 0 ? 1 : 0));
  }
  const auto content = base::Sha256().Update(std::as_bytes(bytes)).Finish();
  const auto windows = chat::AudioWindows(plan.samples, mel);
  for (std::size_t w = 0; w < windows.size(); ++w) {
    const auto frames = chat::MelFrames(windows[w].end - windows[w].start, mel);
    if (frames == 0) {
      // A clip too short for one frame (or a last window's few samples):
      // a lone empty window is refused, a short trailing one is dropped.
      if (w == 0) return Error("the audio is shorter than one feature frame");
      continue;
    }
    auto rows = AudioRowsOf(contract, static_cast<std::uint32_t>(frames));
    if (!rows) return Error(rows.error());
    base::Sha256 key;
    key.Update("llmp-media-audio-v1");
    key.Update(chat::kResamplerIdentity);
    key.Update(std::as_bytes(std::span(contract.identity)));
    key.Update(std::as_bytes(std::span(content)));
    const std::array<std::uint64_t, 3> place{w, windows[w].start, windows[w].end};
    key.Update(std::as_bytes(std::span(place)));
    plan.spans.push_back({.start = windows[w].start,
                          .end = windows[w].end,
                          .frames = static_cast<std::uint32_t>(frames),
                          .rows = *rows,
                          .digest = key.Finish()});
  }
  return plan;
}

std::string AudioReport(const VisionContract& contract, const AudioPlan& plan) {
  const auto& h = plan.header;
  const auto rate = contract.audio_input.mel.rate;
  std::string rows;
  for (const auto& span : plan.spans)
    rows += std::format("{}{}", rows.empty() ? "" : ",", span.rows);
  const std::string resampled = h.rate == rate
                                    ? std::string("null")
                                    : std::format(R"({{"from":{},"to":{},"resampler":"{}"}})",
                                                  h.rate, rate, chat::kResamplerIdentity);
  return std::format(
      R"({{"container":"{}","rate":{},"channels":{},"bits":{},"seconds":{:.6g},"downmixed":{},)"
      R"("resampled":{},"window_seconds":{:.6g},"windows":{},"rows":[{}]}})",
      h.container, h.rate, h.channels, h.bits,
      static_cast<double>(h.frames) / static_cast<double>(h.rate),
      h.channels > 1 ? "true" : "false", resampled,
      static_cast<double>(contract.audio_input.mel.window) / rate, plan.spans.size(), rows);
}

chat::ImageDecodeOptions DecodeOptionsOf(const VisionContract& contract, std::uint32_t width,
                                         std::uint32_t height, std::uint64_t most,
                                         chat::ImageDetail detail) {
  chat::ImageDecodeOptions out{.white_alpha_bg = contract.input.white_alpha_bg};
  if (!chat::ReducedDecode(detail, contract.reduced_decode) ||
      contract.input.max_tiles_per_side != 0)
    return out;
  auto plan = chat::PlanFit(width, height, ImageFit(contract, width, height, most));
  if (!plan) return out;
  out.least_width = plan->resized.width;
  out.least_height = plan->resized.height;
  return out;
}

base::Sha256Digest MediaDigest(const VisionContract& contract, std::span<const std::uint8_t> bytes,
                               bool bidirectional, chat::FittedSize fitted,
                               chat::ImageDetail detail) {
  // The image's bytes (their own digest first, so the key never holds
  // them), the encoder's identity (its artifact, input contract and
  // output, which carry its preprocessing) and the mask the rows take.
  const auto content =
      chat::VisualDigest(bytes, detail, chat::ReducedDecode(detail, contract.reduced_decode));
  base::Sha256 key;
  key.Update("llmp-media-image-v3");
  key.Update(chat::kImagePixelsIdentity);
  // FFmpeg's decoders (MediaIn) for every format but PNG and JPEG.
  key.Update(chat::media::Identity());
  key.Update(std::as_bytes(std::span(contract.identity)));
  key.Update(std::as_bytes(std::span(content)));
  const std::uint8_t mask = bidirectional ? 1 : 0;
  key.Update(std::as_bytes(std::span(&mask, 1)));
  // VisualDigest already binds the detail and effective JPEG decode policy.
  const std::array<std::uint64_t, 2> fit{fitted.width, fitted.height};
  key.Update(std::as_bytes(std::span(fit)));
  return key.Finish();
}

base::Sha256Digest MediaRowDigest(const base::Sha256Digest& image_digest, std::uint32_t row,
                                  std::uint32_t grid_h) {
  base::Sha256 key;
  key.Update("llmp-media-image-row-v1");
  key.Update(std::as_bytes(std::span(image_digest)));
  const std::array<std::uint32_t, 2> coords{row, grid_h};
  key.Update(std::as_bytes(std::span(coords)));
  return key.Finish();
}

base::Sha256Digest VideoFrameDigest(const VisionContract& contract,
                                    const base::Sha256Digest& content, bool bidirectional,
                                    std::uint64_t index, chat::FittedSize fitted) {
  base::Sha256 key;
  key.Update("llmp-media-video-frame-v1");
  key.Update(chat::kImagePixelsIdentity);
  key.Update(chat::media::Identity());
  key.Update(std::as_bytes(std::span(contract.identity)));
  key.Update(std::as_bytes(std::span(content)));
  const std::uint8_t mask = bidirectional ? 1 : 0;
  key.Update(std::as_bytes(std::span(&mask, 1)));
  const std::array<std::uint64_t, 4> place{index, fitted.width, fitted.height,
                                           static_cast<std::uint64_t>(contract.input.filter)};
  key.Update(std::as_bytes(std::span(place)));
  return key.Finish();
}

base::Sha256Digest VideoSpanDigest(const VisionContract& contract,
                                   const base::Sha256Digest& content, bool bidirectional,
                                   std::span<const std::uint64_t> indices,
                                   chat::FittedSize fitted) {
  if (indices.size() == 1)
    return VideoFrameDigest(contract, content, bidirectional, indices[0], fitted);
  base::Sha256 key;
  key.Update("llmp-media-video-pair-v1");
  key.Update(chat::kImagePixelsIdentity);
  key.Update(chat::media::Identity());
  key.Update(std::as_bytes(std::span(contract.identity)));
  key.Update(std::as_bytes(std::span(content)));
  const std::uint8_t mask = bidirectional ? 1 : 0;
  key.Update(std::as_bytes(std::span(&mask, 1)));
  const std::array<std::uint64_t, 4> place{indices.size(), fitted.width, fitted.height,
                                           static_cast<std::uint64_t>(contract.input.filter)};
  key.Update(std::as_bytes(std::span(place)));
  key.Update(std::as_bytes(indices));
  return key.Finish();
}

std::expected<EncoderGrid, std::string> FrameGridOf(const VisionContract& contract,
                                                    std::uint32_t width, std::uint32_t height) {
  const auto align = contract.input.align;
  if (align == 0 || !contract.stage) return Error("the encoder takes no frames of its own size");
  if (width == 0 || height == 0 || width % align != 0 || height % align != 0)
    return Error("a frame's sides are not multiples of the encoder's cell");
  auto out =
      components::InferSpatialStage(*contract.stage, EncoderInputShape(contract, width, height));
  if (!out) return Error(out.error());
  const std::uint64_t rows = out->width * out->height;
  if (out->images != 1 || rows == 0 || rows > contract.rows ||
      out->channels != contract.row_values())
    return Error(
        std::format("a {} x {} frame's encoder output is not one image's rows", width, height));
  return EncoderGrid{.width = static_cast<std::uint32_t>(out->width),
                     .height = static_cast<std::uint32_t>(out->height)};
}

// ------------------------------------------------------------ the adapter

VisionLlm::VisionLlm(engine::PagedNode& node, const config::ModelEntry& entry,
                     const ModelSettings& settings, const config::RuntimeRoles& roles, int index,
                     LlmBuild build, StartupReaderLoan reader,
                     std::vector<VisionEncoderBuild> encoders, std::shared_ptr<VisionLayout> layout)
    : Llm(node, entry, settings, roles, index, std::move(build), std::move(reader)),
      node_(node),
      index_(index),
      reduced_decode_(settings.image_reduced_decode.value),
      layout_ptr_(std::move(layout)) {
  halves_.reserve(encoders.size());
  for (auto& encoder : encoders) {
    halves_.emplace_back();
    halves_.back().build = std::move(encoder);
  }
}

VisionLlm::~VisionLlm() = default;

const VisionContract& VisionLlm::vision() const {
  static const VisionContract kNone{};
  return halves_.empty() ? kNone : halves_.front().contract;
}
const VisionContract* VisionLlm::image() const {
  for (const auto& half : halves_)
    if (half.typed && !half.contract.audio) return &half.contract;
  return nullptr;
}
const VisionContract* VisionLlm::audio() const {
  for (const auto& half : halves_)
    if (half.typed && half.contract.audio) return &half.contract;
  return nullptr;
}
const VisionContract& VisionLlm::contract(std::uint32_t encoder) const {
  static const VisionContract kNone{};
  return encoder < halves_.size() ? halves_[encoder].contract : kNone;
}
void VisionLlm::SetVideoQualifiedForGate(bool qualified) {
  for (auto& half : halves_)
    if (!half.contract.audio) half.contract.video.qualified = qualified;
}

Status VisionLlm::Setup() {
  if (halves_.empty() && !llm()) return Llm::Setup();
  if (halves_.empty() || !layout_ptr_)
    return Error(std::format("model {}: no encoder build", name()));
  if (halves_.size() > kMaxEncoderHalves)
    return Error(std::format("model {}: {} encoders, at most {}", name(), halves_.size(),
                             kMaxEncoderHalves));
  if (set_up()) return Error(std::format("model {}: its encoder is set up already", name()));
  // The encoders first: each one's first geometry's output is its rows an
  // image (or window), the most of which the LLM's media chunk holds (the
  // build reads media_rows).
  std::vector<VisionEncoderParts> built;
  built.reserve(halves_.size());
  for (auto& half : halves_) {
    if (!half.build) return Error(std::format("model {}: no encoder build", name()));
    auto parts = half.build();
    if (!parts) return Error(std::format("model {}'s encoder: {}", name(), parts.error()));
    auto& typed = parts->typed;
    if (!typed.batch_layout || !typed.batch_request || !typed.batch_geometry)
      return Error(std::format("model {}'s encoder has no batch geometry", name()));
    for (const auto& source : typed.weights)
      if (!source.weights)
        return Error(std::format("model {}'s encoder weights are missing", name()));
    built.push_back(std::move(*parts));
  }
  // Each media kind has at most one encoder (a part names its kind, not an
  // encoder), and their rows' spans must agree where they are
  // bidirectional: the LLM's layers take one rule for all of them
  // (windowed_spans).
  std::uint32_t most_rows = 0;
  bool windowed = false;
  bool all = false;
  for (std::size_t i = 0; i < built.size(); ++i) {
    const auto& contract = built[i].contract;
    for (std::size_t j = 0; j < i; ++j)
      if (built[j].contract.audio == contract.audio)
        return Error(std::format("model {}: two encoders take {}", name(),
                                 contract.audio ? "audio" : "images"));
    if (contract.spans != VisionSpans::kNone) most_rows = std::max(most_rows, contract.rows);
    windowed = windowed || contract.spans == VisionSpans::kWindowed;
    all = all || contract.spans == VisionSpans::kAll;
  }
  if (windowed && all)
    return Error(std::format(
        "model {}: its encoders' rows attend on different layers (windowed and all)", name()));
  layout_ptr_->media_rows = most_rows;
  layout_ptr_->windowed_spans = windowed;
  layout_ptr_->bidirectional_spans = all || windowed;
  if (auto set = Llm::Setup(); !set) return set;
  {
    std::vector<std::int32_t> media_wrap_tokens;
    for (const auto& parts : built) {
      if (!parts.contract.begin.empty()) {
        if (const auto id = tokenizer().Find(parts.contract.begin); id && *id >= 0) {
          media_wrap_tokens.push_back(*id);
        }
      }
      if (!parts.contract.end.empty()) {
        if (const auto id = tokenizer().Find(parts.contract.end); id && *id >= 0) {
          media_wrap_tokens.push_back(*id);
        }
      }
      if (!parts.contract.row_break.empty()) {
        if (const auto id = tokenizer().Find(parts.contract.row_break); id && *id >= 0) {
          media_wrap_tokens.push_back(*id);
        }
      }
      if (!parts.contract.placeholder.empty()) {
        if (const auto id = tokenizer().Find(parts.contract.placeholder); id && *id >= 0) {
          media_wrap_tokens.push_back(*id);
        }
      }
    }
    if (!media_wrap_tokens.empty()) AddExcludedHistoryTokens(media_wrap_tokens);
  }
  // A media prompt runs on a target without drafters (its drafters read the
  // placeholder tokens): a vision LLM with one is refused rather than
  // served without its images' rows.
  if (drafted())
    return Error(std::format(
        "model {}: a vision LLM's media prompts run without a drafter (drafter = ...)", name()));
  // A target stage that reads its history by token ID (side rows, a
  // row-read table: ModelRunner::ReadsHistory) would read an image row's
  // media key (a negative ID, Llm::MediaKey) in its decode steps: refused
  // unless every such reader maps media keys (per-layer inputs: P4b).
  if (runner().ReadsHistory(0) && !runner().HistoryTakesMedia(0))
    return Error(std::format(
        "model {}: its target reads its history by token ID, which an image's rows do not have",
        name()));
  // Their rows are the LLM's injected rows: each one an embedding row wide.
  const std::uint64_t row = runner().embeds_row_bytes();
  for (const auto& parts : built) {
    if (row == 0 || row != std::uint64_t{parts.contract.width} * sizeof(float))
      return Error(std::format(
          "model {}: its encoder's rows are {} values wide, its injected rows {} bytes (0: the "
          "LLM was not set up for injected rows)",
          name(), parts.contract.width, row));
    if (!parts.contract.deepstack_layers.empty() &&
        runner().layer_embeds_count() != parts.contract.deepstack_layers.size())
      return Error(std::format(
          "model {}: its encoder exports {} DeepStack layers, but the LLM supports {}", name(),
          parts.contract.deepstack_layers.size(), runner().layer_embeds_count()));
    if (auto refused = MediaChunkRefusal(parts.contract.spans, media_rows(), parts.contract.rows))
      return Error(std::format("model {}: {}", name(), *refused));
  }
  for (std::size_t i = 0; i < built.size(); ++i) {
    auto& half = halves_[i];
    auto& typed = built[i].typed;
    half.contract = std::move(built[i].contract);
    half.contract.reduced_decode = reduced_decode_;
    half.layout = std::move(typed.batch_layout);
    half.request = std::move(typed.batch_request);
    half.geometry = std::move(typed.batch_geometry);
    half.reclaim_candidates = std::move(typed.reclaim_candidates);
    half.reclaim = std::move(typed.reclaim);
    half.drop_plans = std::move(typed.drop_plans);
    auto owner = engine::StagedExecution::Create(node_, index_);
    if (!owner) return Error(owner.error());
    half.typed = std::move(*owner);
    half.typed->SetPlanReportSink(plan_report_sink_);
    typed.log = log_;
    // Retain encoder geometries without a count cap (Rule 11): multi-image
    // requests with distinct grids reuse compiled plans/graphs, and memory
    // pressure reclaims inactive geometries via ReclaimCandidates / evict_cached.
    typed.retained_geometries = engine::StagedExecutionParts::kRetainAllGeometries;
    if (auto set = half.typed->Setup(static_cast<engine::StagedExecutionParts&&>(typed)); !set)
      return Error(std::format("model {}'s encoder: {}", name(), set.error()));
  }
  return {};
}

Status VisionLlm::Register() {
  if (!set_up()) return Error("a vision LLM before its setup");
  if (auto r = Llm::Register(); !r) return r;
  for (auto& half : halves_)
    if (auto r = half.typed->Register(); !r) return r;
  return {};
}

Status VisionLlm::Bind() {
  if (!set_up()) return Error("a vision LLM before its setup");
  if (auto r = Llm::Bind(); !r) return r;
  for (auto& half : halves_) {
    if (auto r = half.typed->Bind(); !r) return r;
    if (auto r = RefreshTypedClosure(half); !r) return r;
  }
  return {};
}

void VisionLlm::set_log(std::function<void(std::string_view)> log) {
  log_ = log;
  for (auto& half : halves_)
    if (half.typed) half.typed->SetLog(log_);
  Llm::set_log(std::move(log));
}

// A typed half's extents, each with its own bytes (so a union with the
// LLM's closure counts an extent both hold once); then every half's merged.
Status VisionLlm::RefreshTypedClosure(Half& half) {
  const auto refresh = [&]() -> Status {
    const auto& closure = half.typed->everything();
    std::vector<TypedExtent> extents;
    extents.reserve(closure.extents.size());
    for (const auto& [extent, generation] : closure.extents) {
      const std::array one{extent};
      auto own = node_.catalog().ClosureOfExtents(one);
      if (!own) return Error("the encoder's closure is incomplete");
      extents.push_back(
          {.extent = extent, .generation = generation, .bytes = std::move(own->bytes_by_domain)});
    }
    half.extents = std::move(extents);
    auto merge_halves = [&](bool skip_on_demand) {
      std::vector<TypedExtent> merged;
      for (const auto& each : halves_) {
        if (skip_on_demand && each.contract.on_demand_encoder) continue;
        merged.insert(merged.end(), each.extents.begin(), each.extents.end());
      }
      std::ranges::stable_sort(merged, {}, &TypedExtent::extent);
      const auto [first, last] = std::ranges::unique(merged, {}, &TypedExtent::extent);
      merged.erase(first, last);
      return merged;
    };
    typed_extents_ = merge_halves(/*skip_on_demand=*/false);
    resident_typed_extents_ = merge_halves(/*skip_on_demand=*/true);
    merged_stale_ = true;
    activation_stale_ = true;
    return {};
  };
  if (node_.budget().value() != 0) return node_.Call(refresh, "binding the encoder's closure");
  return refresh();
}

const catalog::Closure& VisionLlm::MergeWithTyped(
    const catalog::Closure& llm, std::span<const TypedExtent> typed_extents,
    catalog::Closure& out_closure, std::vector<std::pair<catalog::ExtentId, std::uint64_t>>& from,
    bool& stale) {
  // Made again only when the LLM's closure changed (its state grew or
  // shrank) or an encoder's did: a reference a caller holds stays valid
  // across calls between those changes.
  if (!stale && from == llm.extents) return out_closure;
  catalog::Closure out;
  out.bytes_by_domain = llm.bytes_by_domain;
  out.extents.reserve(llm.extents.size() + typed_extents.size());
  std::size_t i = 0;
  for (const auto& typed : typed_extents) {
    while (i < llm.extents.size() && llm.extents[i].first < typed.extent)
      out.extents.push_back(llm.extents[i++]);
    if (i < llm.extents.size() && llm.extents[i].first == typed.extent) {
      out.extents.push_back(llm.extents[i++]);  // counted in the LLM's bytes
      continue;
    }
    out.extents.emplace_back(typed.extent, typed.generation);
    for (const auto& [domain, bytes] : typed.bytes) {
      auto& total = out.bytes_by_domain[domain];
      total = total.Plus(bytes).value_or(total);
    }
  }
  while (i < llm.extents.size()) out.extents.push_back(llm.extents[i++]);
  out_closure = std::move(out);
  from = llm.extents;
  stale = false;
  return out_closure;
}

const catalog::Closure& VisionLlm::everything() const {
  return MergeWithTyped(Llm::everything(), typed_extents_, everything_, merged_from_,
                        merged_stale_);
}

const catalog::Closure& VisionLlm::activation_closure() const {
  const bool has_on_demand = resident_typed_extents_.size() != typed_extents_.size();
  if (!drafter_pending() && !has_on_demand) return everything();
  // Qualify Llm::everything() when !drafter_pending() because
  // Llm::activation_closure() dispatches virtually to VisionLlm::everything(),
  // which would re-include on-demand encoder extents.
  const catalog::Closure& llm_closure =
      drafter_pending() ? Llm::activation_closure() : Llm::everything();
  return MergeWithTyped(llm_closure, resident_typed_extents_, activation_closure_, activation_from_,
                        activation_stale_);
}

std::uint64_t VisionLlm::activations_needed() const {
  std::uint64_t most = Llm::activations_needed();
  for (const auto& half : halves_)
    if (half.typed) most = std::max(most, half.typed->activations_needed());
  return most;
}
std::uint64_t VisionLlm::pool_needed() const {
  std::uint64_t most = Llm::pool_needed();
  for (const auto& half : halves_)
    if (half.typed) most = std::max(most, half.typed->pool_needed());
  return most;
}
// Each half stages through its own pinned buffers and holds its own plans
// and construction metadata: all at once.
std::uint64_t VisionLlm::host_input_bytes() const {
  std::uint64_t total = Llm::host_input_bytes();
  for (const auto& half : halves_)
    if (half.typed) total += half.typed->host_input_bytes();
  return total;
}
std::uint64_t VisionLlm::plan_floor_bytes() const {
  std::uint64_t total = Llm::plan_floor_bytes();
  for (const auto& half : halves_)
    if (half.typed) total += half.typed->plan_floor_bytes();
  return total;
}
std::uint64_t VisionLlm::host_plan_floor_bytes() const {
  std::uint64_t total = Llm::host_plan_floor_bytes();
  for (const auto& half : halves_)
    if (half.typed) total += half.typed->host_plan_floor_bytes();
  return total;
}
std::uint64_t VisionLlm::device_plan_floor_bytes() const {
  std::uint64_t total = Llm::device_plan_floor_bytes();
  for (const auto& half : halves_)
    if (half.typed) total += half.typed->device_plan_floor_bytes();
  return total;
}
std::uint64_t VisionLlm::startup_host_bytes() const {
  std::uint64_t total = Llm::startup_host_bytes();
  for (const auto& half : halves_)
    if (half.typed) total += half.typed->startup_host_bytes();
  return total;
}
std::string VisionLlm::plan_report() const {
  std::string out = Llm::plan_report();
  for (const auto& half : halves_) {
    if (!half.typed) continue;
    const auto typed = half.typed->plan_report();
    if (!out.empty() && !typed.empty()) out += "; ";
    out += typed;
  }
  return out;
}
void VisionLlm::set_plan_report_sink(kernels::PlanRecordSink sink) {
  plan_report_sink_ = sink;
  for (auto& half : halves_)
    if (half.typed) half.typed->SetPlanReportSink(plan_report_sink_);
  Llm::set_plan_report_sink(std::move(sink));
}
void VisionLlm::ReportPlans(const kernels::PlanRecordSink& sink) const {
  Llm::ReportPlans(sink);
  for (const auto& half : halves_)
    if (half.typed) half.typed->ReportPlans(sink);
}

// A typed candidate's ID: its half's handle with kTypedCandidate set and
// the half's index in the bits below it (0 for a model's first encoder: a
// single encoder's IDs are as they were).
void VisionLlm::ReclaimCandidates(std::uint32_t owner, bool running,
                                  std::vector<memory::ReclaimCandidate>& out) {
  const auto first = out.size();
  Llm::ReclaimCandidates(owner, running, out);
  // An LLM handle that would collide with the typed bit is not offered.
  std::size_t kept = first;
  for (std::size_t i = first; i < out.size(); ++i)
    if ((out[i].id & kTypedCandidate) == 0) out[kept++] = out[i];
  out.resize(kept);
  for (std::size_t h = 0; h < halves_.size(); ++h) {
    if (!halves_[h].typed) continue;
    const std::uint64_t half_tag = kTypedCandidate | (std::uint64_t{h} << kHalfShift);
    std::vector<memory::ReclaimCandidate> typed;
    halves_[h].typed->ReclaimCandidates(owner, running, typed);
    for (auto& candidate : typed) {
      if ((candidate.id & (kTypedTagMask | kPipelineTypedBit)) != 0) continue;
      candidate.id |= half_tag;
      out.push_back(candidate);
    }
    if (halves_[h].reclaim_candidates) {
      std::vector<memory::ReclaimCandidate> cached;
      halves_[h].reclaim_candidates(owner, running, cached);
      for (auto& candidate : cached) {
        if ((candidate.id & (kTypedTagMask | kPipelineTypedBit)) != 0) continue;
        candidate.id |= half_tag | kTypedGraphCacheBit;
        out.push_back(candidate);
      }
    }
  }
}

std::uint64_t VisionLlm::Reclaim(memory::ReclaimKind kind, std::uint64_t id) {
  if ((id & kTypedCandidate) != 0) {
    const auto h = static_cast<std::size_t>((id & kHalfMask) >> kHalfShift);
    if (h >= halves_.size() || !halves_[h].typed) return 0;
    if ((id & kTypedGraphCacheBit) != 0) {
      return halves_[h].reclaim ? halves_[h].reclaim(kind, id & ~kTypedTagMask) : 0;
    }
    return halves_[h].typed->Reclaim(kind, id & ~kTypedTagMask);
  }
  return Llm::Reclaim(kind, id);
}

std::vector<catalog::ExtentId> VisionLlm::weights() const {
  auto out = Llm::weights();
  const auto typed = encoder_weights();
  out.insert(out.end(), typed.begin(), typed.end());
  std::ranges::sort(out);
  const auto [first, last] = std::ranges::unique(out);
  out.erase(first, last);
  return out;
}
std::uint64_t VisionLlm::weight_read_bytes() const {
  std::uint64_t total = Llm::weight_read_bytes();
  for (const auto& half : halves_)
    if (half.typed) total += half.typed->weight_read_bytes();
  return total;
}
Status VisionLlm::AfterLoad() {
  if (auto r = Llm::AfterLoad(); !r) return r;
  for (auto& half : halves_)
    if (half.typed)
      if (auto r = half.typed->AfterLoad(); !r) return r;
  return {};
}
Status VisionLlm::CheckPlaces() {
  if (auto r = Llm::CheckPlaces(); !r) return r;
  if (!set_up()) return Error("a vision LLM before its setup");
  for (auto& half : halves_)
    if (auto r = half.typed->CheckPlaces(); !r) return r;
  return {};
}
void VisionLlm::DropPlans() {
  Llm::DropPlans();
  for (auto& half : halves_) {
    if (half.typed) half.typed->DropPlans();
    if (half.drop_plans) half.drop_plans();
  }
}
// After the stream's fence (which every half acknowledged as a root of it):
// the LLM recovered as an LLM is, the encoders' plans dropped.
Status VisionLlm::RecoverInPlace() {
  if (auto r = Llm::RecoverInPlace(); !r) return r;
  for (auto& half : halves_) {
    if (half.typed) half.typed->DropPlans();
    if (half.drop_plans) half.drop_plans();
  }
  return {};
}
VisionLlm::MediaTimes VisionLlm::media_times() const {
  return {.decode_ns = decode_ns_, .resize_ns = resize_ns_, .tower_ns = tower_ns_};
}
VisionLlm::MediaTimes VisionLlm::last_media_times() const {
  return {.decode_ns = last_decode_ns_, .resize_ns = last_resize_ns_, .tower_ns = last_tower_ns_};
}
std::string VisionLlm::HalfExtra(const Half& half) const {
  return std::format(
      R"({{"images":{},"invocations":{},"under_cohort_lease":{},"geometry_refused":{},"rows_per_image":{},"decode_ns":{},"resize_ns":{},"tower_ns":{},"typed":{}}})",
      half.images, half.batches, half.under_lease, half.geometries_retired, half.contract.rows,
      decode_ns_.load(), resize_ns_.load(), tower_ns_.load(),
      half.typed ? half.typed->extra() : std::string("{}"));
}
std::string VisionLlm::extra() const {
  auto llm = Llm::extra();
  // The LLM's object with the encoders' counts beside it: the first
  // encoder's as "vision", and with several each one's in "encoders"
  // (their host times are the model's).
  // "vision": the image encoder's counts (else the first encoder's).
  const Half* shown = halves_.empty() ? nullptr : &halves_.front();
  for (const auto& half : halves_)
    if (!half.contract.audio) {
      shown = &half;
      break;
    }
  std::string typed =
      std::format(R"("vision":{})", shown == nullptr ? std::string("{}") : HalfExtra(*shown));
  if (halves_.size() > 1) {
    typed += R"(,"encoders":[)";
    for (std::size_t h = 0; h < halves_.size(); ++h)
      typed += (h != 0 ? "," : "") + HalfExtra(halves_[h]);
    typed += "]";
  }
  if (llm.size() >= 2 && llm.back() == '}')
    return llm.substr(0, llm.size() - 1) + (llm.size() > 2 ? "," : "") + typed + "}";
  return "{" + typed + "}";
}

std::expected<VisionImage, std::string> VisionLlm::Fit(std::span<const std::uint8_t> bytes,
                                                       const chat::ImageDecodeBounds& bounds,
                                                       std::uint64_t most,
                                                       const std::function<bool()>* cancelled,
                                                       chat::ImageDetail detail) const {
  if (!set_up()) return Error("a vision LLM before its setup");
  const VisionContract* taken = image();
  if (taken == nullptr) return Error("this model takes no images");
  const VisionContract& own = *taken;
  // The source's size from its header, as shown (its EXIF orientation
  // applied; a reduced decode's pixels are smaller; its fit and rows are
  // the upright source's).
  auto plan = chat::InspectImage(bytes, bounds.max_bytes, bounds.max_pixels);
  if (!plan) return Error(plan.error());
  const auto spec = ImageFit(own, plan->width, plan->height, most);
  auto options = DecodeOptionsOf(own, plan->width, plan->height, most, detail);
  options.cancelled = cancelled;
  const auto decode_start = std::chrono::steady_clock::now();
  auto decoded = chat::DecodeImage(bytes, bounds, options);
  if (!decoded) return Error(decoded.error());
  const auto resize_start = std::chrono::steady_clock::now();
  auto fitted = chat::FitSizeOf(plan->width, plan->height, spec);
  if (!fitted) return Error(fitted.error());
  auto rows = RowsOf(plan->width, plan->height, most);
  if (!rows) return Error(rows.error());
  auto grid = EncoderGridOf(own, plan->width, plan->height, most);
  if (!grid) return Error(grid.error());
  auto image = chat::FitImage(*decoded, spec, plan->width, plan->height);
  if (!image) return Error(image.error());
  auto planes = chat::PlanarUnit(*image);
  const auto resize_end = std::chrono::steady_clock::now();
  const auto decode = Nanoseconds(resize_start - decode_start);
  const auto resize = Nanoseconds(resize_end - resize_start);
  decode_ns_ += decode;
  resize_ns_ += resize;
  last_decode_ns_ = decode;
  last_resize_ns_ = resize;
  const std::uint64_t pixels = std::uint64_t{fitted->width} * fitted->height;
  if (pixels > UINT32_MAX || planes.size() != pixels * 3)
    return Error("a fitted image differs from the encoder's input");
  return VisionImage{
      .planes = std::move(planes),
      .pixels = static_cast<std::uint32_t>(pixels),
      .width = fitted->width,
      .height = fitted->height,
      .rows = *rows,
      .grid_w = grid->width,
      .grid_h = grid->height,
      .digest = MediaDigest(own, bytes, own.spans != VisionSpans::kNone, *fitted, detail),
      .encoder = HalfOf(own)};
}

std::expected<std::vector<VisionImage>, std::string> VisionLlm::FitTiles(
    std::span<const std::uint8_t> bytes, const chat::ImageDecodeBounds& bounds,
    const std::function<bool()>* cancelled, chat::ImageDetail detail) const {
  if (!set_up()) return Error("a vision LLM before its setup");
  const VisionContract* taken = image();
  if (taken == nullptr) return Error("this model takes no images");
  const VisionContract& own = *taken;
  if (own.input.max_tiles_per_side == 0) {
    auto single = Fit(bytes, bounds, 0, cancelled, detail);
    if (!single) return Error(single.error());
    std::vector<VisionImage> out;
    out.push_back(std::move(*single));
    return out;
  }
  auto plan = chat::InspectImage(bytes, bounds.max_bytes, bounds.max_pixels);
  if (!plan) return Error(plan.error());
  chat::ImageDecodeOptions options{};
  options.cancelled = cancelled;
  const auto decode_start = std::chrono::steady_clock::now();
  auto decoded = chat::DecodeImage(bytes, bounds, options);
  if (!decoded) return Error(decoded.error());
  const auto resize_start = std::chrono::steady_clock::now();
  auto tiles = chat::TileImage(*decoded, own.input, plan->width, plan->height);
  if (!tiles) return Error(tiles.error());
  const std::uint32_t half = HalfOf(own);
  const auto content = chat::VisualDigest(bytes, detail, false);
  std::vector<VisionImage> out;
  out.reserve(tiles->size());
  for (std::size_t i = 0; i < tiles->size(); ++i) {
    const auto& tile = (*tiles)[i];
    auto planes = chat::PlanarUnit(tile);
    const std::uint64_t pixels = std::uint64_t{tile.width} * tile.height;
    if (pixels > UINT32_MAX || planes.size() != pixels * 3)
      return Error("a tiled image differs from the encoder's input");
    base::Sha256 key;
    key.Update("llmp-media-image-tile-v1");
    key.Update(chat::kImagePixelsIdentity);
    key.Update(chat::media::Identity());
    key.Update(std::as_bytes(std::span(own.identity)));
    key.Update(std::as_bytes(std::span(content)));
    const std::array<std::uint64_t, 4> place{i, tiles->size(), tile.width, tile.height};
    key.Update(std::as_bytes(std::span(place)));
    out.push_back(VisionImage{.planes = std::move(planes),
                              .pixels = static_cast<std::uint32_t>(pixels),
                              .width = tile.width,
                              .height = tile.height,
                              .rows = own.rows,
                              .grid_w = 0,
                              .grid_h = 0,
                              .digest = key.Finish(),
                              .encoder = half});
  }
  const auto resize_end = std::chrono::steady_clock::now();
  const auto decode = Nanoseconds(resize_start - decode_start);
  const auto resize = Nanoseconds(resize_end - resize_start);
  decode_ns_ += decode;
  resize_ns_ += resize;
  last_decode_ns_ = decode;
  last_resize_ns_ = resize;
  return out;
}

std::expected<std::vector<VisionImage>, std::string> VisionLlm::FitVideo(
    std::span<const std::uint8_t> bytes, std::uint32_t width, std::uint32_t height,
    std::uint32_t stated_width, std::uint32_t stated_height, const chat::VideoSampling& sampling,
    const std::function<bool()>* cancelled, chat::ImageDetail detail) const {
  if (!set_up()) return Error("a vision LLM before its setup");
  const VisionContract* taken = image();
  if (taken == nullptr) return Error("this model takes no images");
  const VisionContract& own = *taken;
  if (own.video.frames == 0) return Error("this model takes no video");
  auto grid = FrameGridOf(own, sampling.frame.width, sampling.frame.height);
  if (!grid) return Error(grid.error());
  if (grid->width * grid->height != sampling.rows)
    return Error("a frame's encoder rows differ from its sampling's");
  const std::uint32_t temporal = std::max<std::uint32_t>(1, sampling.temporal_patch);
  if (temporal != 1 && temporal != 2)
    return Error(std::format("unsupported video temporal patch size {}", temporal));
  const std::size_t spans = sampling.spans();
  if (sampling.indices.size() != spans * temporal)
    return Error("a video sampling's indices differ from its spans");
  const std::size_t unique_frames =
      sampling.sampled_frames > 0 ? sampling.sampled_frames : sampling.indices.size();
  if (unique_frames == 0 || unique_frames > sampling.indices.size())
    return Error("a video sampling holds no frames");
  std::vector<VisionImage> out;
  out.reserve(spans);
  const std::uint64_t pixels = std::uint64_t{sampling.frame.width} * sampling.frame.height;
  const auto content = chat::VisualDigest(bytes, detail, false);
  std::uint64_t resize_ns = 0;
  std::vector<float> pending_planes;
  chat::ImageInputSpec frame_input{.width = sampling.frame.width,
                                   .height = sampling.frame.height,
                                   .pad = chat::ResizePad::kNone};
  if (own.video.pad == chat::ResizePad::kBottomRight) {
    auto input = chat::PaddedFrameInput(chat::VideoForDetail(own.video, own.input, detail),
                                        sampling.sampled_frames);
    if (!input) return Error(input.error());
    frame_input = *input;
  }
  frame_input.filter = own.input.filter;
  // Each frame resized as it decodes: one source frame held at a time.
  // For temporal_patch == 2, consecutive frames are paired into one
  // VisionImage (frames = 2); an odd trailing frame is repeated onto itself.
  const std::function<std::expected<void, std::string>(std::size_t, chat::RgbImage&&)> sink =
      [&](std::size_t i, chat::RgbImage&& frame) -> std::expected<void, std::string> {
    const auto start = std::chrono::steady_clock::now();
    auto resized = chat::FitImage(frame, frame_input);
    if (!resized) return std::unexpected(resized.error());
    frame = {};
    auto planes = chat::PlanarUnit(*resized);
    if (planes.size() != pixels * 3)
      return std::unexpected("a fitted frame differs from the encoder's input");
    if (temporal == 1) {
      out.push_back(
          VisionImage{.planes = std::move(planes),
                      .pixels = static_cast<std::uint32_t>(pixels),
                      .frames = 1,
                      .width = sampling.frame.width,
                      .height = sampling.frame.height,
                      .rows = sampling.rows,
                      .grid_w = grid->width,
                      .grid_h = grid->height,
                      .digest = VideoFrameDigest(own, content, own.spans != VisionSpans::kNone,
                                                 sampling.indices[i], sampling.frame),
                      .encoder = HalfOf(own)});
    } else if (pending_planes.empty()) {
      pending_planes = std::move(planes);
    } else {
      const std::size_t span_idx = out.size();
      pending_planes.insert(pending_planes.end(), planes.begin(), planes.end());
      out.push_back(VisionImage{
          .planes = std::move(pending_planes),
          .pixels = static_cast<std::uint32_t>(pixels),
          .frames = 2,
          .width = sampling.frame.width,
          .height = sampling.frame.height,
          .rows = sampling.rows,
          .grid_w = grid->width,
          .grid_h = grid->height,
          .digest =
              VideoSpanDigest(own, content, own.spans != VisionSpans::kNone,
                              std::span(sampling.indices).subspan(span_idx * 2, 2), sampling.frame),
          .encoder = HalfOf(own)});
      pending_planes.clear();
    }
    resize_ns += Nanoseconds(std::chrono::steady_clock::now() - start);
    return {};
  };
  const auto decode_start = std::chrono::steady_clock::now();
  const auto decode_indices = std::span(sampling.indices).first(unique_frames);
  auto decoded = chat::media::DecodeVideoFrames(bytes, {.indices = decode_indices,
                                                        .width = width,
                                                        .height = height,
                                                        .stated_width = stated_width,
                                                        .stated_height = stated_height,
                                                        .cancelled = cancelled,
                                                        .sink = &sink});
  if (!decoded) return Error(decoded.error());
  if (temporal == 2 && !pending_planes.empty()) {
    // Odd sampled_frames: repeat the last frame to complete the final temporal pair.
    const std::size_t span_idx = out.size();
    const std::size_t half = pending_planes.size();
    pending_planes.resize(half * 2);
    std::copy_n(pending_planes.begin(), half,
                pending_planes.begin() + static_cast<std::ptrdiff_t>(half));
    out.push_back(VisionImage{
        .planes = std::move(pending_planes),
        .pixels = static_cast<std::uint32_t>(pixels),
        .frames = 2,
        .width = sampling.frame.width,
        .height = sampling.frame.height,
        .rows = sampling.rows,
        .grid_w = grid->width,
        .grid_h = grid->height,
        .digest =
            VideoSpanDigest(own, content, own.spans != VisionSpans::kNone,
                            std::span(sampling.indices).subspan(span_idx * 2, 2), sampling.frame),
        .encoder = HalfOf(own)});
  }
  if (out.size() != spans) return Error("the video's frames were not all kept");
  const auto all = Nanoseconds(std::chrono::steady_clock::now() - decode_start);
  decode_ns_ += all - std::min(all, resize_ns);
  resize_ns_ += resize_ns;
  return out;
}

std::expected<std::vector<VisionImage>, std::string> VisionLlm::FitAudio(
    std::span<const std::uint8_t> bytes, const AudioPlan& planned,
    const std::function<bool()>* cancelled) const {
  if (!set_up()) return Error("a vision LLM before its setup");
  const VisionContract* taken = audio();
  if (taken == nullptr) return Error("this model takes no audio");
  const VisionContract& own = *taken;
  // `planned` is the plan of these very bytes: the caller pairs the k-th
  // audio item with the k-th plan (ChatPrompt::audio_plans). A plan of
  // another clip is caught by the sample count below and by each window's
  // frame and value counts.
  const AudioPlan& plan = planned;
  // No more samples than the plan counted (a plan of other bytes stops here).
  auto decoded = chat::DecodeAudio(bytes, plan.header.frames, cancelled);
  if (!decoded) return Error(decoded.error());
  const auto& mel = own.audio_input.mel;
  if (cancelled != nullptr && (*cancelled)()) return Error("cancelled");
  auto samples = chat::Resample(decoded->mono, decoded->header.rate, mel.rate);
  if (!samples) return Error(samples.error());
  decoded->mono = {};
  if (samples->size() != plan.samples) return Error("the resampled clip differs from its plan");
  std::vector<VisionImage> out;
  out.reserve(plan.spans.size());
  for (const auto& span : plan.spans) {
    if (cancelled != nullptr && (*cancelled)()) return Error("cancelled");
    auto features =
        chat::LogMelFeatures(std::span(*samples).subspan(span.start, span.end - span.start), mel);
    if (!features) return Error(features.error());
    const std::uint64_t values = std::uint64_t{span.frames} * mel.bins;
    if (features->size() != values || values > UINT32_MAX)
      return Error("an audio window's features differ from its plan");
    out.push_back(VisionImage{.planes = std::move(*features),
                              .pixels = static_cast<std::uint32_t>(values),
                              .channels = 1,
                              .width = mel.bins,
                              .height = span.frames,
                              .rows = span.rows,
                              .digest = span.digest,
                              .encoder = HalfOf(own)});
  }
  return out;
}

std::expected<std::uint32_t, std::string> VisionLlm::RowsOf(std::uint32_t width,
                                                            std::uint32_t height,
                                                            std::uint64_t most) const {
  if (!set_up()) return Error("a vision LLM before its setup");
  const VisionContract* taken = image();
  if (taken == nullptr) return Error("this model takes no images");
  return EncoderRowsOf(*taken, width, height, most);
}

std::uint32_t VisionLlm::HalfOf(const VisionContract& contract) const {
  for (std::size_t h = 0; h < halves_.size(); ++h)
    if (&halves_[h].contract == &contract) return static_cast<std::uint32_t>(h);
  return 0;
}

// One image an invocation: the encoder's geometry stays its first one (one
// owner of an image's pixels) for a fixed-size input, so an encoding under
// a cohort's lease replaces only the request's content, never the geometry
// (which would allocate and register beneath the lease). A dynamic
// geometry's image of another size is refused under a lease
// (geometry_refused: its caller ends the lease and encodes it again).
std::size_t VisionLlm::encode_capacity() { return 1; }

std::vector<catalog::ExtentId> VisionLlm::encoder_weights() const {
  std::vector<catalog::ExtentId> out;
  for (const auto& half : halves_) {
    if (!half.typed) continue;
    const auto weights = half.typed->weights();
    out.insert(out.end(), weights.begin(), weights.end());
  }
  if (halves_.size() > 1) {
    std::ranges::sort(out);
    const auto [first, last] = std::ranges::unique(out);
    out.erase(first, last);
  }
  return out;
}

// The room relief frees for an encoder's retry: when the last install was
// refused for room, what that geometry fell short (its growth above the
// node-wide high-water workspace, or its acquisition's missing bytes,
// beyond the free budget: StagedExecution::refused_geometry_bytes), so
// nothing is spilled past it; otherwise the encoders' weights and their
// installed geometries' activations.
std::uint64_t VisionLlm::encoder_bytes() const {
  if (!set_up()) return 0;
  if (capacity_refused_ && refused_geometry_bytes_ != 0) return refused_geometry_bytes_;
  std::uint64_t total = 0;
  for (const auto& half : halves_)
    total += half.typed->weight_read_bytes() + half.typed->activations_needed();
  return total;
}

// The image's typed request: the installed graphs when its layout is
// theirs (only the request replaced), new graphs otherwise (only without a
// lease on the stream). At a completed boundary of the typed executor.
Status VisionLlm::InstallBatch(Half& half, std::span<const PipelineOwner> owners) {
  const bool leased = node_.InRequest(paged().stream());
  const auto layout = half.layout(owners);
  const auto installed = half.typed->request_layout();
  if (installed && *installed == layout) {
    auto request = half.request(owners, half.results);
    if (!request) return Error(request.error());
    return half.typed->ReplaceRequest(std::move(*request), leased);
  }
  if (!leased && half.typed->HasLayout(layout)) {
    auto request = half.request(owners, half.results);
    if (!request) return Error(request.error());
    if (auto replaced = half.typed->ReplaceRequest(std::move(*request), false); !replaced)
      return replaced;
    return RefreshTypedClosure(half);
  }
  if (leased) {
    geometry_refused_ = true;
    ++half.geometries_retired;
    return Error(
        "the image's encoder geometry differs from the installed one under a cohort's "
        "lease");
  }
  auto geometry = half.geometry(owners, half.results);
  if (!geometry) {
    auto evicted = half.typed->EvictCachedGeometries();
    if (!evicted) return Error(evicted.error());
    if (*evicted) geometry = half.geometry(owners, half.results);
  }
  if (!geometry) {
    const std::string& msg = geometry.error();
    if (msg.contains("was not funded") || msg.contains("not prepaid") ||
        msg.contains("over budget")) {
      capacity_refused_ = true;
      refused_geometry_bytes_ =
          std::max<std::uint64_t>(half.typed->plan_floor_bytes(), 8ULL << 20U);
    }
    return Error(msg);
  }
  if (auto replaced = half.typed->ReplaceGeometry(std::move(*geometry)); !replaced) {
    // Refused for room: the caller may reclaim that geometry's bytes
    // (encoder_bytes) and encode again, as for a stage refused for room.
    if (half.typed->capacity_refused()) {
      capacity_refused_ = true;
      refused_geometry_bytes_ = half.typed->refused_geometry_bytes();
    }
    return replaced;
  }
  return RefreshTypedClosure(half);
}

std::expected<std::vector<std::vector<float>>, std::string> VisionLlm::Encode(
    std::span<const VisionImage* const> images, const std::function<bool()>& go_on) {
  capacity_refused_ = false;
  geometry_refused_ = false;
  refused_geometry_bytes_ = 0;
  if (!set_up()) return Error("a vision LLM before its setup");
  // Under the LLM's request (a cohort's lease on the stream), the encoder
  // runs beneath it: each stage's lease is its own closure with the LLM's
  // request closure kept (StagedExecution::Run's `keep`), so a peer's state
  // and the LLM's weights stay protected; a refusal for room leaves that
  // lease as it was.
  std::vector<catalog::ExtentId> keep;
  if (node_.InRequest(paged().stream())) {
    // A plain decode may have queued its next step ahead (a pipelined step
    // on this stream, under the cohort's lease): the encoder's stages
    // replace that lease, which needs it drained. A step that ran stays the
    // runner's completed one, as at a request's end (EndRequestBranches).
    if (auto drained = DrainPipelined(/*discard_if_ran=*/false); !drained)
      return Error(drained.error());
    for (const auto& [extent, generation] : Llm::request_closure().extents) keep.push_back(extent);
  }
  // Reversibly unload any on-demand encoder weights touched by this batch on
  // all exit paths (success, error, cancel), keeping `StagedExecution`
  // reusable for subsequent Encode() calls. Only evict `typed->weights()`
  // (never pinned staging extents), and skip any extent held by `keep` or by
  // an open request lease on this stream so a cohort lease is never ended.
  std::vector<bool> touched(halves_.size(), false);
  std::string evict_error;
  auto unload_on_demand = [&]() {
    std::vector<catalog::ExtentId> to_evict;
    const auto stream = paged().stream();
    const bool in_req = node_.InRequest(stream);
    for (std::size_t h = 0; h < halves_.size(); ++h) {
      if (!touched[h] || !halves_[h].contract.on_demand_encoder || !halves_[h].typed) continue;
      if (auto evicted_geom = halves_[h].typed->EvictCachedGeometries(); !evicted_geom) {
        if (evict_error.empty()) evict_error = evicted_geom.error();
      }
      for (const auto extent : halves_[h].typed->weights()) {
        if (std::ranges::contains(keep, extent)) continue;
        if (in_req && node_.RequestLeases(stream, extent)) continue;
        to_evict.push_back(extent);
      }
    }
    if (!to_evict.empty()) {
      std::ranges::sort(to_evict);
      const auto [first, last] = std::ranges::unique(to_evict);
      to_evict.erase(first, last);
      if (auto evicted = node_.Evict(std::move(to_evict)); !evicted) {
        if (evict_error.empty()) evict_error = evicted.error();
      }
    }
  };
  struct OnDemandGuard {
    explicit OnDemandGuard(std::function<void()> unload) : fn(std::move(unload)) {}
    OnDemandGuard(const OnDemandGuard&) = delete;
    OnDemandGuard& operator=(const OnDemandGuard&) = delete;
    OnDemandGuard(OnDemandGuard&&) = delete;
    OnDemandGuard& operator=(OnDemandGuard&&) = delete;
    std::function<void()> fn;
    bool active = true;
    ~OnDemandGuard() {
      if (active && fn) fn();
    }
  } on_demand_guard{unload_on_demand};
  std::vector<std::vector<float>> out;
  out.reserve(images.size());
  for (const VisionImage* image : images) {
    if (go_on && !go_on()) return Error("cancelled");
    if (image == nullptr || image->pixels == 0 || image->rows == 0 || image->frames == 0 ||
        image->planes.size() != std::size_t{image->pixels} * image->channels * image->frames ||
        std::uint64_t{image->width} * image->height != image->pixels)
      return Error("an image to encode is not fitted");
    if (image->encoder >= halves_.size()) return Error("an image names no encoder of this model");
    Half& half = halves_[image->encoder];
    touched[image->encoder] = true;
    const VisionContract& contract = half.contract;
    // The kind its fit made it: an audio window's one channel, an image's
    // or frame's three.
    if ((image->channels == 1) != contract.audio)
      return Error("an image to encode is not its encoder's media kind");
    const auto tower_start = std::chrono::steady_clock::now();
    // A dynamic geometry's owner states its own planes' shape (an audio
    // window's every one).
    const std::array owners{PipelineOwner{
        .rows = static_cast<std::uint32_t>(std::uint64_t{image->pixels} * image->frames),
        .staged = std::as_bytes(std::span(image->planes)),
        .shape = contract.input.align != 0 || contract.audio
                     ? std::optional(
                           EncoderInputShape(contract, image->width, image->height, image->frames))
                     : std::nullopt}};
    if (auto installed = InstallBatch(half, owners); !installed) return Error(installed.error());
    half.results->assign(1, {});
    std::string digest;
    if (auto ran = half.typed->Run(digest, go_on, keep); !ran) {
      capacity_refused_ = half.typed->capacity_refused();
      return Error(ran.error());
    }
    std::vector<PipelineOutput> outputs = std::move(*half.results);
    half.results->clear();
    if (outputs.size() != 1) return Error("the encoder returned another batch");
    auto& output = outputs.front();
    // WHCN [w, h, (1 + D) * width, 1] (row t = x + w y, value c at t + rows c)
    // to contiguous row-major [rows, width] blocks: main embeddings followed by
    // each DeepStack slice (D = contract.deepstack_layers.size()).
    const std::uint64_t rows = output.shape.width * output.shape.height;
    const std::uint64_t slices = 1 + contract.deepstack_layers.size();
    const std::uint64_t total_channels = output.shape.channels;
    const std::uint64_t width = contract.width;
    if (rows != image->rows || total_channels != width * slices || output.shape.images != 1 ||
        output.values.size() != rows * total_channels)
      return Error(std::format("the encoder's output [{}, {}, {}, {}] is not its contract's",
                               output.shape.width, output.shape.height, output.shape.channels,
                               output.shape.images));
    std::vector<float> row_major(output.values.size());
    for (std::uint64_t s = 0; s < slices; ++s) {
      const std::uint64_t dst_base = s * rows * width;
      const std::uint64_t src_chan = s * width;
      for (std::uint64_t r = 0; r < rows; ++r)
        for (std::uint64_t c = 0; c < width; ++c)
          row_major[dst_base + (r * width) + c] = output.values[r + (rows * (src_chan + c))];
    }
    out.push_back(std::move(row_major));
    const auto tower = Nanoseconds(std::chrono::steady_clock::now() - tower_start);
    tower_ns_ += tower;
    last_tower_ns_ = tower;
    ++batches_;
    ++images_;
    ++half.batches;
    ++half.images;
    if (!keep.empty()) ++half.under_lease;
  }
  on_demand_guard.active = false;
  unload_on_demand();
  if (!evict_error.empty()) return Error(evict_error);
  return out;
}

// ------------------------------------------------------------ Llm's part

std::uint32_t Llm::media_rows() const {
  if (!runner_ || runner_->embeds_row_bytes() == 0) return 0;
  auto rows = runner_->slots().layout(0).max_rows;
  if (caps_.max_segment_rows != 0) rows = std::min(rows, caps_.max_segment_rows);
  if (caps_.max_step_rows != 0) rows = std::min(rows, caps_.max_step_rows);
  return std::max(rows, max_rows_);
}

Status Llm::PrepareMediaPrompt(std::span<const std::int32_t> tokens,
                               std::span<const PromptMedia> media, std::uint32_t stable_boundary,
                               std::vector<float>& last, std::uint32_t& reused,
                               const PrefillGoOn& go_on, PrefillRun* run,
                               std::uint32_t prefix_boundary) {
  Branch& branch = default_branch_;
  CheckIdleGeneration(branch);
  branch.capacity_refused_ = false;
  auto opened = branch.BeginMediaPrompt(tokens, media, stable_boundary, false, prefix_boundary);
  if (!opened) return std::unexpected(opened.error());
  auto& session = **opened;
  std::size_t reclaimed = 0;
  // As PreparePrompt's loop: the same unit again once capacity was freed.
  while (!session.done()) {
    auto advanced = session.Advance(go_on, true);
    if (advanced) {
      reclaimed = 0;
      continue;
    }
    if (session.refused()) {
      if (reclaimed < kMaxBranches && ReclaimFor(branch)) {
        ++reclaimed;
        continue;
      }
      branch.capacity_refused_ = true;
      [[maybe_unused]] const auto failed = session.Fail(std::move(advanced.error()));
    }
    break;
  }
  auto result = session.Finish();
  last = std::move(session.last_);
  reused = session.reused();
  if (run != nullptr) *run = session.run();
  return result;
}

}  // namespace llmp::runtime
