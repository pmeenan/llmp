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
// A video recipe (image.input video_*) is served only for an LLM whose
// reply-score gate (G4) has passed, known here by the width its rows enter
// the LLM at: slice P5b's frame-order and frame-count clips pass on Gemma 4
// 26B-A4B (hidden 2816) against its HF F32 truth, every control outside
// (docs/experiments/m35-p5-video/README.md#p5b). 31B (5376) stays refused:
// its real arm passes, but on the count clip the grey and dropped-frames
// controls fall inside its gate (blind there); any other LLM until its gate
// runs.
constexpr std::array<std::uint32_t, 1> kVideoQualifiedWidths{2816};
bool VideoQualified(std::uint32_t llm_width) {
  return std::ranges::find(kVideoQualifiedWidths, llm_width) != kVideoQualifiedWidths.end();
}

constexpr std::uint64_t kTypedCandidate = std::uint64_t{1} << 63U;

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
  auto begin = Text(first, "media_begin");
  if (!begin) return Error(begin.error());
  auto end = Text(first, "media_end");
  if (!end) return Error(end.error());
  if (rows == 0 || width == 0) return Error("the encoder outputs no rows");
  VisionContract out{
      .input = *input, .begin = *begin, .end = *end, .rows = rows, .width = width, .identity = {}};
  // How its rows attend in the LLM (absent: every layer, as before).
  if (const spec::Param* p = first.Find("span_layers"); p != nullptr) {
    const auto* name = std::get_if<std::string>(&p->value);
    if (name == nullptr || (*name != "all" && *name != "windowed" && *name != "none"))
      return Error("image.input's span_layers is not all, windowed or none");
    out.spans = *name == "windowed" ? VisionSpans::kWindowed
                : *name == "none"   ? VisionSpans::kNone
                                    : VisionSpans::kAll;
  }
  if (const spec::Param* p = first.Find("video_frames"); p != nullptr) {
    const auto* n = std::get_if<std::int64_t>(&p->value);
    const spec::Param* c = first.Find("video_cells");
    const spec::Param* t = first.Find("video_text");
    const auto* cells = c != nullptr ? std::get_if<std::int64_t>(&c->value) : nullptr;
    const auto* text = t != nullptr ? std::get_if<std::string>(&t->value) : nullptr;
    if (n == nullptr || *n < 0 || *n > (1 << 16) || cells == nullptr || *cells <= 0 ||
        text == nullptr || *text != "mmss" || out.input.align == 0)
      return Error("image.input's video_frames needs video_cells, video_text mmss and an align");
    out.video = {.frames = static_cast<std::uint32_t>(*n),
                 .cells = static_cast<std::uint32_t>(*cells),
                 .align = out.input.align,
                 .text = chat::VideoText::kMmSs,
                 .qualified = VideoQualified(out.width)};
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
  if (out.input.align != 0 || out.spans != VisionSpans::kAll) {
    // A dynamic geometry's fit and the rows' layers (P3a-3).
    const std::array<std::uint64_t, 4> dynamic{out.input.align, out.input.min_pixels,
                                               out.input.max_pixels,
                                               static_cast<std::uint64_t>(out.spans)};
    identity.Update("dynamic");
    identity.Update(std::as_bytes(std::span(dynamic)));
  }
  identity.Update(out.begin);
  identity.Update(std::string_view("\0", 1));
  identity.Update(out.end);
  out.identity = identity.Finish();
  return out;
}

components::SpatialShape EncoderInputShape(const VisionContract& contract, std::uint32_t width,
                                           std::uint32_t height) {
  // An audio window's features: planes [bins, frames, 1].
  if (contract.audio) return {width, height, 1, 1};
  if (contract.input.align == 0)
    return {1, std::uint64_t{contract.input.width} * contract.input.height, 3, 1};
  return {width, height, 3, 1};
}

std::expected<EncoderGrid, std::string> EncoderGridOf(const VisionContract& contract,
                                                      std::uint32_t width, std::uint32_t height,
                                                      std::uint64_t most) {
  if (contract.input.align == 0) return EncoderGrid{};
  if (!contract.stage) return Error("the encoder's contract holds no stage");
  auto fitted = chat::FitSizeOf(width, height, chat::WithMostPixels(contract.input, most));
  if (!fitted) return Error(fitted.error());
  auto out = components::InferSpatialStage(
      *contract.stage, EncoderInputShape(contract, fitted->width, fitted->height));
  if (!out) return Error(out.error());
  const std::uint64_t rows = out->width * out->height;
  if (out->images != 1 || rows == 0 || rows > contract.rows || out->channels != contract.width)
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
  if (out->images != 1 || rows == 0 || rows > contract.rows || out->channels != contract.width)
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
    plan.samples =
        static_cast<std::uint64_t>(product / header->rate + (product % header->rate != 0 ? 1 : 0));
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
                                         std::uint32_t height, std::uint64_t most) {
  if (!contract.reduced_decode) return {};
  auto plan = chat::PlanFit(width, height, chat::WithMostPixels(contract.input, most));
  if (!plan) return {};
  return {.least_width = plan->resized.width, .least_height = plan->resized.height};
}

base::Sha256Digest MediaDigest(const VisionContract& contract, std::span<const std::uint8_t> bytes,
                               bool bidirectional, chat::FittedSize fitted) {
  // The image's bytes (their own digest first, so the key never holds
  // them), the encoder's identity (its artifact, input contract and
  // output, which carry its preprocessing) and the mask the rows take.
  const auto content = base::Sha256().Update(std::as_bytes(bytes)).Finish();
  base::Sha256 key;
  key.Update("llmp-media-image-v3");
  key.Update(chat::kImagePixelsIdentity);
  // FFmpeg's decoders (MediaIn) for every format but PNG and JPEG.
  key.Update(chat::media::Identity());
  key.Update(std::as_bytes(std::span(contract.identity)));
  key.Update(std::as_bytes(std::span(content)));
  const std::uint8_t mask = bidirectional ? 1 : 0;
  key.Update(std::as_bytes(std::span(&mask, 1)));
  // Its fit (P3a-3c): the fitted size and whether a JPEG decoded reduced.
  const std::array<std::uint64_t, 3> fit{fitted.width, fitted.height,
                                         contract.reduced_decode ? 1U : 0U};
  key.Update(std::as_bytes(std::span(fit)));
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
  if (out->images != 1 || rows == 0 || rows > contract.rows || out->channels != contract.width)
    return Error(
        std::format("a {} x {} frame's encoder output is not one image's rows", width, height));
  return EncoderGrid{.width = static_cast<std::uint32_t>(out->width),
                     .height = static_cast<std::uint32_t>(out->height)};
}

// ------------------------------------------------------------ the adapter

VisionLlm::VisionLlm(engine::PagedNode& node, const config::ModelEntry& entry,
                     const ModelSettings& settings, const config::RuntimeRoles& roles, int index,
                     LlmBuild build, StartupReaderLoan reader, VisionEncoderBuild encoder,
                     std::shared_ptr<VisionLayout> layout)
    : Llm(node, entry, settings, roles, index, std::move(build), std::move(reader)),
      node_(node),
      index_(index),
      reduced_decode_(settings.image_reduced_decode.value),
      build_(std::move(encoder)),
      layout_ptr_(std::move(layout)) {}

VisionLlm::~VisionLlm() = default;

Status VisionLlm::Setup() {
  if (!build_ || !layout_ptr_) return Error(std::format("model {}: no encoder build", name()));
  if (typed_) return Error(std::format("model {}: its encoder is set up already", name()));
  // The encoder first: its first geometry's output is its rows an image,
  // which the LLM's media chunk holds (the build reads media_rows_).
  auto parts = build_();
  if (!parts) return Error(std::format("model {}'s encoder: {}", name(), parts.error()));
  auto& typed = parts->typed;
  if (!typed.batch_layout || !typed.batch_request || !typed.batch_geometry)
    return Error(std::format("model {}'s encoder has no batch geometry", name()));
  for (const auto& source : typed.weights)
    if (!source.weights)
      return Error(std::format("model {}'s encoder weights are missing", name()));
  layout_ptr_->media_rows = parts->contract.rows;
  layout_ptr_->windowed_spans = parts->contract.spans == VisionSpans::kWindowed;
  if (auto set = Llm::Setup(); !set) return set;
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
  // Its rows are the LLM's injected rows: one an embedding row wide.
  const std::uint64_t row = runner().embeds_row_bytes();
  if (row == 0 || row != std::uint64_t{parts->contract.width} * sizeof(float))
    return Error(std::format(
        "model {}: its encoder's rows are {} values wide, its injected rows {} bytes (0: the LLM "
        "was not set up for injected rows)",
        name(), parts->contract.width, row));
  if (auto refused = MediaChunkRefusal(parts->contract.spans, media_rows(), parts->contract.rows))
    return Error(std::format("model {}: {}", name(), *refused));
  contract_ = std::move(parts->contract);
  contract_.reduced_decode = reduced_decode_;
  layout_ = std::move(typed.batch_layout);
  request_ = std::move(typed.batch_request);
  geometry_ = std::move(typed.batch_geometry);
  auto owner = engine::StagedExecution::Create(node_, index_);
  if (!owner) return Error(owner.error());
  typed_ = std::move(*owner);
  typed_->SetPlanReportSink(plan_report_sink_);
  typed.log = log_;
  if (auto set = typed_->Setup(static_cast<engine::StagedExecutionParts&&>(typed)); !set)
    return Error(std::format("model {}'s encoder: {}", name(), set.error()));
  return {};
}

Status VisionLlm::Register() {
  if (!typed_) return Error("a vision LLM before its setup");
  if (auto r = Llm::Register(); !r) return r;
  return typed_->Register();
}

Status VisionLlm::Bind() {
  if (!typed_) return Error("a vision LLM before its setup");
  if (auto r = Llm::Bind(); !r) return r;
  if (auto r = typed_->Bind(); !r) return r;
  return RefreshTypedClosure();
}

void VisionLlm::set_log(std::function<void(std::string_view)> log) {
  log_ = log;
  if (typed_) typed_->SetLog(log_);
  Llm::set_log(std::move(log));
}

// The typed half's extents, each with its own bytes (so a union with the
// LLM's closure counts an extent both hold once).
Status VisionLlm::RefreshTypedClosure() {
  const auto refresh = [&]() -> Status {
    const auto& closure = typed_->everything();
    std::vector<TypedExtent> extents;
    extents.reserve(closure.extents.size());
    for (const auto& [extent, generation] : closure.extents) {
      const std::array one{extent};
      auto own = node_.catalog().ClosureOfExtents(one);
      if (!own) return Error("the encoder's closure is incomplete");
      extents.push_back(
          {.extent = extent, .generation = generation, .bytes = std::move(own->bytes_by_domain)});
    }
    typed_extents_ = std::move(extents);
    merged_stale_ = true;
    return {};
  };
  if (node_.budget().value() != 0) return node_.Call(refresh, "binding the encoder's closure");
  return refresh();
}

const catalog::Closure& VisionLlm::everything() const {
  const auto& llm = Llm::everything();
  // Made again only when the LLM's closure changed (its state grew or
  // shrank) or the encoder's did: a reference a caller holds stays valid
  // across calls between those changes.
  if (!merged_stale_ && merged_from_ == llm.extents) return everything_;
  catalog::Closure out;
  out.bytes_by_domain = llm.bytes_by_domain;
  out.extents.reserve(llm.extents.size() + typed_extents_.size());
  std::size_t i = 0;
  for (const auto& typed : typed_extents_) {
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
  everything_ = std::move(out);
  merged_from_ = llm.extents;
  merged_stale_ = false;
  return everything_;
}

std::uint64_t VisionLlm::activations_needed() const {
  return std::max(Llm::activations_needed(), typed_ ? typed_->activations_needed() : 0);
}
std::uint64_t VisionLlm::pool_needed() const {
  return std::max(Llm::pool_needed(), typed_ ? typed_->pool_needed() : 0);
}
// Each half stages through its own pinned buffers and holds its own plans
// and construction metadata: both at once.
std::uint64_t VisionLlm::host_input_bytes() const {
  return Llm::host_input_bytes() + (typed_ ? typed_->host_input_bytes() : 0);
}
std::uint64_t VisionLlm::plan_floor_bytes() const {
  return Llm::plan_floor_bytes() + (typed_ ? typed_->plan_floor_bytes() : 0);
}
std::uint64_t VisionLlm::startup_host_bytes() const {
  return Llm::startup_host_bytes() + (typed_ ? typed_->startup_host_bytes() : 0);
}
std::string VisionLlm::plan_report() const {
  std::string out = Llm::plan_report();
  if (typed_) {
    const auto typed = typed_->plan_report();
    if (!out.empty() && !typed.empty()) out += "; ";
    out += typed;
  }
  return out;
}
void VisionLlm::set_plan_report_sink(kernels::PlanRecordSink sink) {
  plan_report_sink_ = sink;
  if (typed_) typed_->SetPlanReportSink(plan_report_sink_);
  Llm::set_plan_report_sink(std::move(sink));
}
void VisionLlm::ReportPlans(const kernels::PlanRecordSink& sink) const {
  Llm::ReportPlans(sink);
  if (typed_) typed_->ReportPlans(sink);
}

void VisionLlm::ReclaimCandidates(std::uint32_t owner, bool running,
                                  std::vector<memory::ReclaimCandidate>& out) {
  const auto first = out.size();
  Llm::ReclaimCandidates(owner, running, out);
  // An LLM handle that would collide with the typed bit is not offered.
  std::size_t kept = first;
  for (std::size_t i = first; i < out.size(); ++i)
    if ((out[i].id & kTypedCandidate) == 0) out[kept++] = out[i];
  out.resize(kept);
  if (typed_) {
    std::vector<memory::ReclaimCandidate> typed;
    typed_->ReclaimCandidates(owner, running, typed);
    for (auto& candidate : typed) {
      if ((candidate.id & kTypedCandidate) != 0) continue;
      candidate.id |= kTypedCandidate;
      out.push_back(candidate);
    }
  }
}

std::uint64_t VisionLlm::Reclaim(memory::ReclaimKind kind, std::uint64_t id) {
  if ((id & kTypedCandidate) != 0) return typed_ ? typed_->Reclaim(kind, id & ~kTypedCandidate) : 0;
  return Llm::Reclaim(kind, id);
}

std::vector<catalog::ExtentId> VisionLlm::weights() const {
  auto out = Llm::weights();
  if (typed_) {
    const auto typed = typed_->weights();
    out.insert(out.end(), typed.begin(), typed.end());
  }
  std::ranges::sort(out);
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}
std::uint64_t VisionLlm::weight_read_bytes() const {
  return Llm::weight_read_bytes() + (typed_ ? typed_->weight_read_bytes() : 0);
}
Status VisionLlm::AfterLoad() {
  if (auto r = Llm::AfterLoad(); !r) return r;
  return typed_ ? typed_->AfterLoad() : Status{};
}
Status VisionLlm::CheckPlaces() {
  if (auto r = Llm::CheckPlaces(); !r) return r;
  return typed_ ? typed_->CheckPlaces() : Error("a vision LLM before its setup");
}
void VisionLlm::DropPlans() {
  Llm::DropPlans();
  if (typed_) typed_->DropPlans();
}
// After the stream's fence (which both halves acknowledged as roots of it):
// the LLM recovered as an LLM is, the encoder's plans dropped.
Status VisionLlm::RecoverInPlace() {
  if (auto r = Llm::RecoverInPlace(); !r) return r;
  if (typed_) typed_->DropPlans();
  return {};
}
VisionLlm::MediaTimes VisionLlm::media_times() const {
  return {.decode_ns = decode_ns_, .resize_ns = resize_ns_, .tower_ns = tower_ns_};
}
VisionLlm::MediaTimes VisionLlm::last_media_times() const {
  return {.decode_ns = last_decode_ns_, .resize_ns = last_resize_ns_, .tower_ns = last_tower_ns_};
}
std::string VisionLlm::extra() const {
  auto llm = Llm::extra();
  // The LLM's object with the encoder's counts beside it.
  const auto typed = std::format(
      R"("vision":{{"images":{},"invocations":{},"under_cohort_lease":{},"geometry_refused":{},"rows_per_image":{},"decode_ns":{},"resize_ns":{},"tower_ns":{},"typed":{}}})",
      images_, batches_, under_lease_, geometries_retired_, contract_.rows, decode_ns_.load(),
      resize_ns_.load(), tower_ns_.load(), typed_ ? typed_->extra() : std::string("{}"));
  if (llm.size() >= 2 && llm.back() == '}')
    return llm.substr(0, llm.size() - 1) + (llm.size() > 2 ? "," : "") + typed + "}";
  return "{" + typed + "}";
}

std::expected<VisionImage, std::string> VisionLlm::Fit(
    std::span<const std::uint8_t> bytes, const chat::ImageDecodeBounds& bounds, std::uint64_t most,
    const std::function<bool()>* cancelled) const {
  if (contract_.rows == 0) return Error("a vision LLM before its setup");
  // The source's size from its header, as shown (its EXIF orientation
  // applied; a reduced decode's pixels are smaller; its fit and rows are
  // the upright source's).
  auto plan = chat::InspectImage(bytes, bounds.max_bytes, bounds.max_pixels);
  if (!plan) return Error(plan.error());
  const auto spec = chat::WithMostPixels(contract_.input, most);
  auto options = DecodeOptionsOf(contract_, plan->width, plan->height, most);
  options.cancelled = cancelled;
  const auto decode_start = std::chrono::steady_clock::now();
  auto decoded = chat::DecodeImage(bytes, bounds, options);
  if (!decoded) return Error(decoded.error());
  const auto resize_start = std::chrono::steady_clock::now();
  auto fitted = chat::FitSizeOf(plan->width, plan->height, spec);
  if (!fitted) return Error(fitted.error());
  auto rows = RowsOf(plan->width, plan->height, most);
  if (!rows) return Error(rows.error());
  auto grid = EncoderGridOf(contract_, plan->width, plan->height, most);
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
      .digest = MediaDigest(contract_, bytes, contract_.spans != VisionSpans::kNone, *fitted)};
}

std::expected<std::vector<VisionImage>, std::string> VisionLlm::FitVideo(
    std::span<const std::uint8_t> bytes, std::uint32_t width, std::uint32_t height,
    std::uint32_t stated_width, std::uint32_t stated_height, const chat::VideoSampling& sampling,
    const std::function<bool()>* cancelled) const {
  if (contract_.rows == 0) return Error("a vision LLM before its setup");
  if (contract_.video.frames == 0) return Error("this model takes no video");
  auto grid = FrameGridOf(contract_, sampling.frame.width, sampling.frame.height);
  if (!grid) return Error(grid.error());
  if (grid->width * grid->height != sampling.rows)
    return Error("a frame's encoder rows differ from its sampling's");
  std::vector<VisionImage> out;
  out.reserve(sampling.indices.size());
  const std::uint64_t pixels = std::uint64_t{sampling.frame.width} * sampling.frame.height;
  const auto content = base::Sha256().Update(std::as_bytes(bytes)).Finish();
  std::uint64_t resize_ns = 0;
  // Each frame resized as it decodes: one source frame held at a time.
  const std::function<std::expected<void, std::string>(std::size_t, chat::RgbImage&&)> sink =
      [&](std::size_t i, chat::RgbImage&& frame) -> std::expected<void, std::string> {
    const auto start = std::chrono::steady_clock::now();
    auto resized = chat::ResizeImage(frame, sampling.frame.width, sampling.frame.height,
                                     contract_.input.filter);
    if (!resized) return std::unexpected(resized.error());
    frame = {};
    auto planes = chat::PlanarUnit(*resized);
    if (planes.size() != pixels * 3)
      return std::unexpected("a fitted frame differs from the encoder's input");
    out.push_back(VisionImage{
        .planes = std::move(planes),
        .pixels = static_cast<std::uint32_t>(pixels),
        .width = sampling.frame.width,
        .height = sampling.frame.height,
        .rows = sampling.rows,
        .grid_w = grid->width,
        .grid_h = grid->height,
        .digest = VideoFrameDigest(contract_, content, contract_.spans != VisionSpans::kNone,
                                   sampling.indices[i], sampling.frame)});
    resize_ns += Nanoseconds(std::chrono::steady_clock::now() - start);
    return {};
  };
  const auto decode_start = std::chrono::steady_clock::now();
  auto decoded = chat::media::DecodeVideoFrames(bytes, {.indices = sampling.indices,
                                                        .width = width,
                                                        .height = height,
                                                        .stated_width = stated_width,
                                                        .stated_height = stated_height,
                                                        .cancelled = cancelled,
                                                        .sink = &sink});
  if (!decoded) return Error(decoded.error());
  if (out.size() != sampling.indices.size()) return Error("the video's frames were not all kept");
  const auto all = Nanoseconds(std::chrono::steady_clock::now() - decode_start);
  decode_ns_ += all - std::min(all, resize_ns);
  resize_ns_ += resize_ns;
  return out;
}

std::expected<std::vector<VisionImage>, std::string> VisionLlm::FitAudio(
    std::span<const std::uint8_t> bytes, const AudioPlan& planned,
    const std::function<bool()>* cancelled) const {
  if (contract_.rows == 0) return Error("a vision LLM before its setup");
  // `planned` is the plan of these very bytes: the caller pairs the k-th
  // audio item with the k-th plan (ChatPrompt::audio_plans). A plan of
  // another clip is caught by the sample count below and by each window's
  // frame and value counts.
  const AudioPlan& plan = planned;
  // No more samples than the plan counted (a plan of other bytes stops here).
  auto decoded = chat::DecodeAudio(bytes, plan.header.frames, cancelled);
  if (!decoded) return Error(decoded.error());
  const auto& mel = contract_.audio_input.mel;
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
                              .digest = span.digest});
  }
  return out;
}

std::expected<std::uint32_t, std::string> VisionLlm::RowsOf(std::uint32_t width,
                                                            std::uint32_t height,
                                                            std::uint64_t most) const {
  if (contract_.rows == 0) return Error("a vision LLM before its setup");
  return EncoderRowsOf(contract_, width, height, most);
}

// One image an invocation: the encoder's geometry stays its first one (one
// owner of an image's pixels) for a fixed-size input, so an encoding under
// a cohort's lease replaces only the request's content, never the geometry
// (which would allocate and register beneath the lease). A dynamic
// geometry's image of another size is refused under a lease
// (geometry_refused: its caller ends the lease and encodes it again).
std::size_t VisionLlm::encode_capacity() const { return 1; }

std::vector<catalog::ExtentId> VisionLlm::encoder_weights() const {
  return typed_ ? typed_->weights() : std::vector<catalog::ExtentId>{};
}

// The room relief frees for the encoder's retry: when the last install was
// refused for room, what that geometry fell short (its growth above the
// node-wide high-water workspace, or its acquisition's missing bytes,
// beyond the free budget: StagedExecution::refused_geometry_bytes), so
// nothing is spilled past it; otherwise its weights and its installed
// geometry's activations.
std::uint64_t VisionLlm::encoder_bytes() const {
  if (!typed_) return 0;
  if (capacity_refused_ && refused_geometry_bytes_ != 0) return refused_geometry_bytes_;
  return typed_->weight_read_bytes() + typed_->activations_needed();
}

// The image's typed request: the installed graphs when its layout is
// theirs (only the request replaced), new graphs otherwise (only without a
// lease on the stream). At a completed boundary of the typed executor.
Status VisionLlm::InstallBatch(std::span<const PipelineOwner> owners) {
  const bool leased = node_.InRequest(paged().stream());
  const auto layout = layout_(owners);
  if (const auto installed = typed_->request_layout(); installed && *installed == layout) {
    auto request = request_(owners, results_);
    if (!request) return Error(request.error());
    return typed_->ReplaceRequest(std::move(*request), leased);
  }
  if (leased) {
    geometry_refused_ = true;
    ++geometries_retired_;
    return Error(
        "the image's encoder geometry differs from the installed one under a cohort's "
        "lease");
  }
  auto geometry = geometry_(owners, results_);
  if (!geometry) return Error(geometry.error());
  if (auto replaced = typed_->ReplaceGeometry(std::move(*geometry)); !replaced) {
    // Refused for room: the caller may reclaim that geometry's bytes
    // (encoder_bytes) and encode again, as for a stage refused for room.
    if (typed_->capacity_refused()) {
      capacity_refused_ = true;
      refused_geometry_bytes_ = typed_->refused_geometry_bytes();
    }
    return replaced;
  }
  return RefreshTypedClosure();
}

std::expected<std::vector<std::vector<float>>, std::string> VisionLlm::Encode(
    std::span<const VisionImage* const> images, const std::function<bool()>& go_on) {
  capacity_refused_ = false;
  geometry_refused_ = false;
  refused_geometry_bytes_ = 0;
  if (!typed_) return Error("a vision LLM before its setup");
  // Under the LLM's request (a cohort's lease on the stream), the encoder
  // runs beneath it: each stage's lease is its own closure with the LLM's
  // request closure kept (StagedExecution::Run's `keep`), so a peer's state
  // and the LLM's weights stay protected; a refusal for room leaves that
  // lease as it was.
  std::vector<catalog::ExtentId> keep;
  if (node_.InRequest(paged().stream()))
    for (const auto& [extent, generation] : Llm::request_closure().extents) keep.push_back(extent);
  std::vector<std::vector<float>> out;
  out.reserve(images.size());
  for (const VisionImage* image : images) {
    if (go_on && !go_on()) return Error("cancelled");
    if (image == nullptr || image->pixels == 0 || image->rows == 0 ||
        image->planes.size() != std::size_t{image->pixels} * image->channels ||
        std::uint64_t{image->width} * image->height != image->pixels)
      return Error("an image to encode is not fitted");
    const auto tower_start = std::chrono::steady_clock::now();
    // A dynamic geometry's owner states its own planes' shape (an audio
    // window's every one).
    const std::array owners{PipelineOwner{
        .rows = image->pixels,
        .staged = std::as_bytes(std::span(image->planes)),
        .shape = contract_.input.align != 0 || contract_.audio
                     ? std::optional(EncoderInputShape(contract_, image->width, image->height))
                     : std::nullopt}};
    if (auto installed = InstallBatch(owners); !installed) return Error(installed.error());
    results_->assign(1, {});
    std::string digest;
    if (auto ran = typed_->Run(digest, go_on, keep); !ran) {
      capacity_refused_ = typed_->capacity_refused();
      return Error(ran.error());
    }
    std::vector<PipelineOutput> outputs = std::move(*results_);
    results_->clear();
    if (outputs.size() != 1) return Error("the encoder returned another batch");
    auto& output = outputs.front();
    // WHCN [w, h, width, 1] (row t = x + w y, value c at t + rows c) to
    // the prompt's rows, row-major [rows, width].
    const std::uint64_t rows = output.shape.width * output.shape.height;
    const std::uint64_t width = output.shape.channels;
    if (rows != image->rows || width != contract_.width || output.shape.images != 1 ||
        output.values.size() != rows * width)
      return Error(std::format("the encoder's output [{}, {}, {}, {}] is not its contract's",
                               output.shape.width, output.shape.height, output.shape.channels,
                               output.shape.images));
    std::vector<float> row_major(output.values.size());
    for (std::uint64_t r = 0; r < rows; ++r)
      for (std::uint64_t c = 0; c < width; ++c)
        row_major[r * width + c] = output.values[r + rows * c];
    out.push_back(std::move(row_major));
    const auto tower = Nanoseconds(std::chrono::steady_clock::now() - tower_start);
    tower_ns_ += tower;
    last_tower_ns_ = tower;
    ++batches_;
    ++images_;
    if (!keep.empty()) ++under_lease_;
  }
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
