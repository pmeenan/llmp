// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// D-129's vision LLM: a served LLM (an `artifact`) with its media encoders
// (`encoder`: one, or several of different media kinds, AUDIO-3; each a
// GGUF mmproj tower imported as one encoder stage of shared components)
// served as ONE model (docs/engine-components.md,
// "Vision encoders"; docs/runtime-serving.md). No family code is here: the
// encoder's input contract, its rows an image and the text that wraps an
// image in a prompt are its stored spec's (image.input's parameters).
//
// - The LLM half is the ordinary Llm (this class is its one subclass), set
//   up for injected rows (ComponentBuildOptions::injected_prompts) with its
//   layout's chunk raised to the encoder's rows an image (media_rows), so a
//   media prompt's chunk holds an image whole. Setup builds the encoder
//   first (its first geometry's output gives its rows an image), then the
//   LLM, then installs the encoder's typed executor.
// - The encoder half is the composite runner's typed half (a StagedExecution
//   with a request edge, runtime/engine_pipeline.h BindPipelineTyped) on the
//   same stream: a second model root there, so a fence of the stream
//   acknowledges both (PagedNode::RecoverAfterFence). One image is one
//   typed invocation of the encoder's first geometry; a cohort's images are
//   encoded together before their prompts' first units.
// - Paging, reclaim and swap cover both halves: everything() and weights()
//   are their union (the LLM's closure follows its state as it grows), the
//   reclaim candidates both halves' (a typed candidate's ID names its half
//   in its top bit). A request lease is the LLM's (request_closure); an
//   encoding takes its own lease over the encoder's closure, or runs under
//   the cohort's with the LLM's closure kept (Encode), paging in the
//   encoder's weights when pressure evicted them.
//
// The host side of a chat image (Fit): decoded with its bounds checked from
// the header first (chat/image_decode.h), fitted as the reference processor
// fits it (chat/image_preprocess.h, the stage's image.input contract), and
// keyed by a digest of its bytes, the encoder's identity (its artifact and
// input contract), the preprocessing and the bidirectional flag: the
// prefix cache's media key (Llm::MediaKey).

#ifndef LLMP_RUNTIME_ENGINE_VISION_H_
#define LLMP_RUNTIME_ENGINE_VISION_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/sha256.h"
#include "catalog/catalog.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "chat/video_sample.h"
#include "config/node_config.h"
#include "engine/paged_node.h"
#include "engine/staged_execution.h"
#include "runtime/audio_input.h"
#include "runtime/engine_pipeline.h"
#include "runtime/fit_memo.h"
#include "runtime/serving.h"
#include "spec/spec.h"

namespace llmp::runtime {

// How an encoder's image rows attend in the LLM (image.input's
// span_layers): bidirectionally on every layer, on the sliding-window
// layers only, or causally as text.
enum class VisionSpans : std::uint8_t { kAll, kWindowed, kNone };

// How an encoder's images enter a prompt, from its stored stage alone.
struct VisionContract {
  chat::ImageInputSpec input{};  // the host fit (VisionInputOf)
  // The text before and after an image's rows (image.input's media_begin
  // and media_end: the reference processor's, e.g. llama.cpp mtmd's), each
  // the text of one of the LLM's control tokens.
  // NOLINTBEGIN(readability-redundant-member-init)
  // Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
  // includers.
  std::string begin{}, end{};
  // Optional control token inserted between consecutive rows of a 2-D grid
  // (image.input's media_break, e.g. Pixtral's `[IMG_BREAK]`), and optional
  // placeholder token repeated for each patch row (media_placeholder, e.g.
  // `[IMG]`).
  std::string row_break{}, placeholder{}, video_begin{}, video_end{}, block_separator{};
  // NOLINTEND(readability-redundant-member-init)
  // The encoder's rows an image (its output's width x height): every
  // image's for a fixed geometry; for a dynamic one (input.align) the most
  // any image takes (its largest geometry's), each image's own given by
  // EncoderRowsOf.
  std::uint32_t rows = 0;
  std::uint32_t width = 0;  // a row's values (its output's channels)
  VisionSpans spans = VisionSpans::kAll;
  std::uint32_t row_end_merge = 0;  // Patches per merged cell with learned row endings.
  // The encoder's stage alone (its shapes: EncoderRowsOf).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::shared_ptr<const spec::ModelSpec> stage{};
  // The encoder's identity: its artifact, its input contract, its output.
  base::Sha256Digest identity{};
  // A JPEG may decode at a reduced DCT scale (the model's
  // image_reduced_decode; chat::ImageDecodeOptions): lossy, off by default.
  bool reduced_decode = false;
  // An audio encoder (slice P4; its first component audio.input): its
  // media are audio clips, each 30 s window of a clip one span of its own
  // rows (rows: the most a window takes), `input` unused.
  bool audio = false;
  AudioInput audio_input{};
  // Video as frames of this image input (slice P5; image.input's video_*
  // parameters): frames 0 when the encoder takes no video.
  chat::VideoFrameSpec video{};
  // Mid-layer DeepStack residual injection target decoder layer indices
  // (image.input's deepstack_layers, e.g. [0, 1, 2] for Qwen3-Omni). When
  // non-empty, each encoded image yields (1 + deepstack_layers.size()) *
  // rows * width floats (main embeddings followed by each DeepStack slice).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::uint32_t> deepstack_layers{};
  // When true (e.g. DeepSeek-V4.1's 0.90 GiB BF16 Vision tower), the encoder
  // releases its resident backing and cached geometries after each Encode()
  // call so it consumes 0 MiB when idle while keeping small LLM-side routing
  // biases (e.g. bias_vl) resident in the text stage.
  bool on_demand_encoder = false;
  std::uint64_t row_values() const { return std::uint64_t{width} * (1 + deepstack_layers.size()); }
};

// The input contract, wrap texts and identity of `stage` (an encoder
// stage whose first component is image.input) imported as `artifact`,
// with the rows an image its typed graph outputs (the most, for a dynamic
// geometry).
std::expected<VisionContract, std::string> VisionContractOf(const spec::Stage& stage,
                                                            std::string_view artifact,
                                                            std::uint32_t rows,
                                                            std::uint32_t width);

// The encoder's input of an image fitted to `width` x `height` (its
// FitSizeOf): the fixed geometry's rows [1, w h, 3], or a dynamic one's
// planes [w, h, 3, frames] (frames = 1 for an image, 2 for a temporal pair).
components::SpatialShape EncoderInputShape(const VisionContract& contract, std::uint32_t width,
                                           std::uint32_t height, std::uint32_t frames = 1);
// The rows an image of source size `width` x `height` takes: its fitted
// size's encoder output (width x height of it), fitted to at most `most`
// pixels when given (its detail or the context's scale, P3a-3c;
// chat::WithMostPixels). The fixed geometry's rows for every image.
std::expected<std::uint32_t, std::string> EncoderRowsOf(const VisionContract& contract,
                                                        std::uint32_t width, std::uint32_t height,
                                                        std::uint64_t most = 0);
// Why a vision LLM whose media chunk holds `chunk` rows cannot take an
// image of `rows` rows under `spans`: bidirectional rows must fit one
// chunk; causal rows (kNone) any chunk may split. nullopt: it can.
std::optional<std::string> MediaChunkRefusal(VisionSpans spans, std::uint32_t chunk,
                                             std::uint32_t rows);
// Resolve the same source geometry for charging, cache keys, decode and execution.
chat::ImageInputSpec ImageFit(const VisionContract& contract, std::uint32_t width,
                              std::uint32_t height, std::uint64_t most);
// Its rows' grid (the encoder output's width x height, raster, x fastest:
// a multi-section rotary target's placement of them, M-RoPE); 0 x 0 for a
// fixed geometry, whose rows state no grid.
struct EncoderGrid {
  std::uint32_t width = 0, height = 0;
};
std::expected<EncoderGrid, std::string> EncoderGridOf(const VisionContract& contract,
                                                      std::uint32_t width, std::uint32_t height,
                                                      std::uint64_t most = 0);

// The decode an image of source size `width` x `height` takes under
// `contract`, fitted to at most `most` pixels: full scale, or with
// reduced_decode the least size its fit resizes to (chat::PlanFit).
chat::ImageDecodeOptions DecodeOptionsOf(const VisionContract& contract, std::uint32_t width,
                                         std::uint32_t height, std::uint64_t most = 0,
                                         chat::ImageDetail detail = chat::ImageDetail::kAuto);

// One image of a request, fitted on the host, or one window of an audio
// clip (its log-mel features: planes [bins, frames, 1], width the bins,
// height the frames, channels 1).
struct VisionImage {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<float> planes{};  // F32 [width * height, channels, frames] (chat::PreprocessImage)
  std::uint32_t pixels = 0;
  std::uint32_t channels = 3;
  std::uint32_t frames = 1;              // 1 for an image/single frame; 2 for a temporal pair
  std::uint32_t width = 0, height = 0;   // its fitted size (chat::FitSizeOf)
  std::uint32_t rows = 0;                // its encoder rows (EncoderRowsOf)
  std::uint32_t grid_w = 0, grid_h = 0;  // its rows' grid (EncoderGridOf; 0 for a fixed one)
  base::Sha256Digest digest{};           // the media key's digest (above)
  // Which of its model's encoders takes it (VisionLlm::contract(encoder):
  // the image encoder's for an image or a frame, the audio encoder's for a
  // window).
  std::uint32_t encoder = 0;
};

// The media digest of an image's encoded `bytes` under `contract`
// (bidirectional rows: the image's rows see one another), fitted to
// `fitted` (P3a-3c: its fitted size, which with the bytes, the encoder and
// whether a JPEG decodes reduced determines its pixels exactly; never the
// pixel limit it came from, which a context's fit moves without changing
// the size).
base::Sha256Digest MediaDigest(const VisionContract& contract, std::span<const std::uint8_t> bytes,
                               bool bidirectional, chat::FittedSize fitted,
                               chat::ImageDetail detail = chat::ImageDetail::kAuto);
// Distinct digest for one row span of a row-broken 2-D image grid (e.g.
// Pixtral `[IMG_BREAK]`): binds the parent image digest, row index `row`,
// and total row count `grid_h` so every row span has a unique cache identity.
base::Sha256Digest MediaRowDigest(const base::Sha256Digest& image_digest, std::uint32_t row,
                                  std::uint32_t grid_h);
// A video frame's media key (slice P5): the video's content digest (the
// SHA-256 of its bytes, taken once a video, not once a frame), the frame's
// index and fitted size, the decoder and the encoder's identity.
base::Sha256Digest VideoFrameDigest(const VisionContract& contract,
                                    const base::Sha256Digest& content, bool bidirectional,
                                    std::uint64_t index, chat::FittedSize fitted);
// A video span's media key (single frame or temporal pair of frames).
base::Sha256Digest VideoSpanDigest(const VisionContract& contract,
                                   const base::Sha256Digest& content, bool bidirectional,
                                   std::span<const std::uint64_t> indices, chat::FittedSize fitted);
// The grid of a frame already at `width` x `height` (each side a multiple
// of the input's align; no fit of its own).
std::expected<EncoderGrid, std::string> FrameGridOf(const VisionContract& contract,
                                                    std::uint32_t width, std::uint32_t height);

// An audio clip's spans under an audio contract, planned from its header
// alone (no samples decoded): its source, the 16 kHz samples its resample
// makes, and each window's frames, rows and media digest (the clip's bytes,
// the encoder's identity, the resampler's and the window's place).
struct AudioSpan {
  std::uint64_t start = 0, end = 0;  // the window's resampled samples
  std::uint32_t frames = 0, rows = 0;
  base::Sha256Digest digest{};
};
struct AudioPlan {
  chat::AudioHeader header{};
  std::uint64_t samples = 0;  // at the encoder's rate
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<AudioSpan> spans{};
};
std::expected<AudioPlan, std::string> PlanAudio(const VisionContract& contract,
                                                std::span<const std::uint8_t> bytes);
// How many times PlanAudio has been called in this process, refusals
// included (a request plans each clip once, N3; read by tests).
std::uint64_t AudioPlansMade();
// The encoder rows of one window of `frames` frames (its stage's output).
std::expected<std::uint32_t, std::string> AudioRowsOf(const VisionContract& contract,
                                                      std::uint32_t frames);
// The `llmp.audio` report of a clip's plan (JSON object, no outer braces'
// key): its source rate and channels, duration, the resample applied (or
// none) and its windows' rows.
std::string AudioReport(const VisionContract& contract, const AudioPlan& plan);

// The encoder half's build, made after the LLM's Setup on the node: its
// typed executor's parts and the batch geometry functions over them, the
// first geometry one image's, and the contract.
struct VisionEncoderParts {
  EnginePipelineTyped typed{};
  VisionContract contract{};
};
using VisionEncoderBuild = std::function<std::expected<VisionEncoderParts, std::string>()>;

// What the encoder's setup tells the LLM's build (written by
// VisionLlm::Setup before the LLM's, read by its LlmBuild): its media
// chunk (the most rows an image) and its spans' layers.
struct VisionLayout {
  std::uint32_t media_rows = 0;
  bool windowed_spans = false;
  bool bidirectional_spans = true;
};

// One model may have several typed encoders (AUDIO-3), each its own media
// kind, at most one a kind: an image encoder (images, and video as frames)
// and an audio encoder. Each is its own typed half on the stream; an image
// or window is encoded by its own (VisionImage::encoder).
class VisionLlm : public Llm {
 public:
  VisionLlm(engine::PagedNode& node, const config::ModelEntry& entry, const ModelSettings& settings,
            const config::RuntimeRoles& roles, int index, LlmBuild build, StartupReaderLoan reader,
            std::vector<VisionEncoderBuild> encoders, std::shared_ptr<VisionLayout> layout);
  VisionLlm(const VisionLlm&) = delete;
  VisionLlm& operator=(const VisionLlm&) = delete;
  VisionLlm(VisionLlm&&) = delete;
  VisionLlm& operator=(VisionLlm&&) = delete;
  ~VisionLlm() override;

  bool has_encoder() const { return !halves_.empty(); }
  Status Setup() override;
  Status Register() override;
  Status Bind() override;
  std::uint64_t activations_needed() const override;
  std::uint64_t pool_needed() const override;
  std::uint64_t host_input_bytes() const override;
  std::uint64_t plan_floor_bytes() const override;
  std::uint64_t host_plan_floor_bytes() const override;
  std::uint64_t device_plan_floor_bytes() const override;
  std::uint64_t startup_host_bytes() const override;
  std::string plan_report() const override;
  void set_plan_report_sink(kernels::PlanRecordSink sink) override;
  void ReportPlans(const kernels::PlanRecordSink& sink) const override;
  void ReclaimCandidates(std::uint32_t owner, bool running,
                         std::vector<memory::ReclaimCandidate>& out) override;
  std::uint64_t Reclaim(memory::ReclaimKind kind, std::uint64_t id) override;
  std::vector<catalog::ExtentId> weights() const override;
  const catalog::Closure& everything() const override;
  const catalog::Closure& activation_closure() const override;
  std::uint64_t weight_read_bytes() const override;
  Status AfterLoad() override;
  Status CheckPlaces() override;
  void DropPlans() override;
  Status RecoverInPlace() override;
  std::string extra() const override;
  void set_log(std::function<void(std::string_view)> log) override;

  // Set up: its first encoder's contract (a model with one encoder: its
  // contract). Serving code names a media kind instead (image(), audio()).
  const VisionContract& vision() const;
  // Its image encoder's contract and its audio encoder's (nullptr: it takes
  // no such media), and each encoder's by index (VisionImage::encoder).
  const VisionContract* image() const;
  const VisionContract* audio() const;
  std::size_t encoders() const { return halves_.size(); }
  const VisionContract& contract(std::uint32_t encoder) const;
  // Gate runs only (P5's G3/G4 tests): serve video before it is qualified.
  void SetVideoQualifiedForGate(bool qualified);
  // An image's encoded bytes decoded within `bounds`, fitted (to at most
  // `most` pixels when given: its detail or the context's scale) and keyed.
  // `cancelled`, when given, is polled during a JPEG's decode
  // (chat::ImageDecodeOptions::cancelled).
  // An audio clip's windows decoded, resampled to the encoder's rate and
  // turned into its features (chat/audio.h), one span each (PlanAudio).
  // `plan`: the clip's PlanAudio, made once per request by the caller.
  std::expected<std::vector<VisionImage>, std::string> FitAudio(
      std::span<const std::uint8_t> bytes, const AudioPlan& plan,
      const std::function<bool()>* cancelled = nullptr) const;
  // A video's sampled frames (slice P5): decoded (chat::media), each
  // resized to the sampling's frame size by the input's filter, one image a
  // frame, keyed by VideoFrameDigest. `width` x `height`: the header's
  // frames; `stated_width` x `stated_height`: its container's size, which
  // with them bounds the decoder (media::VideoRequest).
  std::expected<std::vector<VisionImage>, std::string> FitVideo(
      std::span<const std::uint8_t> bytes, std::uint32_t width, std::uint32_t height,
      std::uint32_t stated_width, std::uint32_t stated_height, const chat::VideoSampling& sampling,
      const std::function<bool()>* cancelled = nullptr,
      chat::ImageDetail detail = chat::ImageDetail::kAuto) const;
  std::expected<VisionImage, std::string> Fit(
      std::span<const std::uint8_t> bytes, const chat::ImageDecodeBounds& bounds,
      std::uint64_t most = 0, const std::function<bool()>* cancelled = nullptr,
      chat::ImageDetail detail = chat::ImageDetail::kAuto) const;
  // Multi-tile image fit (llava_uhd, max_tiles_per_side > 0): returns 1 tile
  // for small images or grid_x * grid_y cropped tiles + 1 overview tile,
  // each keyed distinctly for prefix caching.
  std::expected<std::vector<VisionImage>, std::string> FitTiles(
      std::span<const std::uint8_t> bytes, const chat::ImageDecodeBounds& bounds,
      const std::function<bool()>* cancelled = nullptr,
      chat::ImageDetail detail = chat::ImageDetail::kAuto) const;
  // Its fit memo (fit_memo.h): shared with a completion that remembers its
  // images' fits once its reply is known.
  const std::shared_ptr<FitMemo>& fit_memo() const { return fit_memo_; }
  // An image's rows (the contract's for a fixed geometry; its own fitted
  // size's for a dynamic one, at most `most` pixels when given).
  std::expected<std::uint32_t, std::string> RowsOf(std::uint32_t width, std::uint32_t height,
                                                   std::uint64_t most = 0) const;
  // The images one encoder invocation takes: one (encode_capacity, .cc).
  static std::size_t encode_capacity();
  // Each image's rows, F32 [rows, width] row-major, in order, one invocation
  // an image: over its own request lease on the stream, or, while the LLM's
  // request is open there (a cohort's), beneath it with the LLM's request
  // closure kept leased. `go_on`, asked before each image and each typed
  // stage, cancels. A refusal for room under a cohort's lease is clean
  // (capacity_refused; the lease unchanged).
  std::expected<std::vector<std::vector<float>>, std::string> Encode(
      std::span<const VisionImage* const> images, const std::function<bool()>& go_on = {});
  // Images encoded, invocations, and images joined with another's.
  std::uint64_t images_encoded() const { return images_; }
  bool capacity_refused() const { return capacity_refused_; }
  // Whether that refusal was a new geometry's install (its ports, staging,
  // workspace growth or acquisition; the previous geometry still stands),
  // whose shortfall is measured at the step that refused: relieved by that
  // much, the next encode gets past that step.
  bool install_refused_for_room() const {
    return capacity_refused_ && refused_geometry_bytes_ != 0;
  }
  // Whether the last Encode stopped at an image whose geometry is not the
  // installed one while a cohort's lease is open (installing it allocates
  // and registers, which a lease forbids): the caller ends the lease at its
  // completed unit and encodes again (NodeBackend::EncodePendingMedia).
  bool geometry_refused() const { return geometry_refused_; }
  // The encoders' weight extents (their halves of weights()).
  std::vector<catalog::ExtentId> encoder_weights() const;
  // What relief frees for a refused Encode's retry: a geometry refused for
  // room, what it fell short; otherwise the encoder's weights and workspace.
  std::uint64_t encoder_bytes() const;
  std::uint64_t encoder_batches() const { return batches_; }
  // Where an image's time goes (VEncFA): the host's decode (DecodeImage)
  // and resize (FitImage and the planar unit) in Fit, and the tower's
  // install, run and read-back in Encode, as nanoseconds summed over every
  // image and the last image's alone.
  struct MediaTimes {
    std::uint64_t decode_ns = 0, resize_ns = 0, tower_ns = 0;
  };
  MediaTimes media_times() const;
  MediaTimes last_media_times() const;

 private:
  // The typed extents (sorted) with their generation and their own bytes by
  // domain, refreshed when a half's geometry changes; the union with the
  // LLM's closure is made again whenever the LLM's changed.
  struct TypedExtent {
    catalog::ExtentId extent;
    std::uint64_t generation = 0;
    std::map<catalog::DomainId, base::Bytes> bytes;
  };
  // One typed encoder: its build, contract, executor and counts.
  struct Half {
    VisionEncoderBuild build;
    VisionContract contract{};
    engine::StagedExecutionOwner typed;
    EnginePipelineTyped::Results results = std::make_shared<std::vector<PipelineOutput>>();
    std::function<base::Sha256Digest(std::span<const PipelineOwner>)> layout;
    std::function<std::expected<engine::StagedRequest, std::string>(std::span<const PipelineOwner>,
                                                                    EnginePipelineTyped::Results)>
        request;
    std::function<std::expected<engine::StagedGeometry, std::string>(std::span<const PipelineOwner>,
                                                                     EnginePipelineTyped::Results)>
        geometry;
    std::function<void(std::uint32_t, bool, std::vector<memory::ReclaimCandidate>&)>
        reclaim_candidates;
    std::function<std::uint64_t(memory::ReclaimKind, std::uint64_t)> reclaim;
    std::function<void()> drop_plans;
    std::vector<TypedExtent> extents;
    std::uint64_t images = 0, batches = 0, under_lease = 0, geometries_retired = 0;
  };
  Status InstallBatch(Half& half, std::span<const PipelineOwner> owners);
  Status RefreshTypedClosure(Half& half);
  static const catalog::Closure& MergeWithTyped(
      const catalog::Closure& llm, std::span<const TypedExtent> typed_extents,
      catalog::Closure& out_closure, std::vector<std::pair<catalog::ExtentId, std::uint64_t>>& from,
      bool& stale);
  std::string HalfExtra(const Half& half) const;
  // The index of the half whose contract `contract` is.
  std::uint32_t HalfOf(const VisionContract& contract) const;
  // Every half set up (a Setup that failed part way leaves it false).
  bool set_up() const {
    if (halves_.empty()) return !llm() && has_paged();
    return std::ranges::all_of(halves_,
                               [](const Half& half) { return static_cast<bool>(half.typed); });
  }
  engine::PagedNode& node_;
  int index_;
  bool reduced_decode_ = false;  // its image_reduced_decode setting
  std::shared_ptr<FitMemo> fit_memo_ = std::make_shared<FitMemo>();
  // Where Setup writes the encoders' most rows an image and spans' layers
  // before the LLM's build reads them (its ComponentBuildOptions::media_rows,
  // windowed_spans).
  std::shared_ptr<VisionLayout> layout_ptr_;
  // Its encoders, in the entry's order (a vector of stable objects: the
  // halves are built once at Setup and never move after).
  std::vector<Half> halves_;
  kernels::PlanRecordSink plan_report_sink_;
  std::function<void(std::string_view)> log_;
  // Every half's extents, merged (sorted, each extent once).
  std::vector<TypedExtent> typed_extents_;
  // Resident (non-on-demand) halves' extents for activation_closure().
  std::vector<TypedExtent> resident_typed_extents_;
  mutable catalog::Closure everything_;
  mutable std::vector<std::pair<catalog::ExtentId, std::uint64_t>> merged_from_;
  mutable bool merged_stale_ = true;
  mutable catalog::Closure activation_closure_;
  mutable std::vector<std::pair<catalog::ExtentId, std::uint64_t>> activation_from_;
  mutable bool activation_stale_ = true;
  std::uint64_t images_ = 0, batches_ = 0;
  // MediaTimes' counters: Fit is const and may run beside Encode.
  mutable std::atomic<std::uint64_t> decode_ns_{0}, resize_ns_{0}, tower_ns_{0};
  mutable std::atomic<std::uint64_t> last_decode_ns_{0}, last_resize_ns_{0}, last_tower_ns_{0};
  std::uint64_t refused_geometry_bytes_ = 0;
  bool capacity_refused_ = false;
  bool geometry_refused_ = false;
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_ENGINE_VISION_H_
