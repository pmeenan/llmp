// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The composite pipeline runner (docs/engine-components.md, "Composite
// pipelines"; D-107: one engine, every pipeline): one generic runner for a
// stored stage graph of token stages and typed stages
// (spec::PipelineStagesOf), and one thin adapter a pipeline kind
// (EngineDecision, EngineEmbedding, EngineSpeech, EngineVideo) that only
// names its kind. No family code is here.
//
// - The token stage is an ordinary Llm on the pipeline's stream: its slots,
//   prompt chunks and joined waves, paging, the reclaim order's plan and
//   state candidates and fences are the LLM's own. The pipeline keeps no
//   conversation: every request's branch is cleared when its token work
//   ends (prefill-only and generation alike retain no state).
// - The typed stages are one StagedExecution on the same stream (a second
//   model root there: a fence of the stream acknowledges both,
//   PagedNode::RecoverAfterFence). A batch of requests is one geometry: an
//   owner a request (at most components::kOwners), so compatible typed
//   units of independent requests run as one invocation of each stage.
// - The edge into the first typed stage is the stored spec's
//   (spec::PipelineEdge): a token stage's tap rows land in the typed
//   stage's external device ports, written by the token stage's own job
//   (the I2/I4 port contract: Llm::Branch::BeginHiddenPrompt into an
//   engine::HiddenPort, EngineHiddenExport); a
//   speech talker's generated tokens are staged into its I32 ports; a
//   video pipeline's request input is staged from the host.
//
// Memory, paging, reclaim and fences come from the two existing owners;
// the pipeline adds no resource owner and no count or time limit (D-102):
// a batch is what the typed graph's owners and the token stage's slots
// hold.

#ifndef LLMP_RUNTIME_ENGINE_PIPELINE_H_
#define LLMP_RUNTIME_ENGINE_PIPELINE_H_

#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "catalog/catalog.h"
#include "chat/image_preprocess.h"
#include "chat/kokoro_g2p.h"
#include "chat/speech_prompt.h"
#include "components/decision_head.h"
#include "components/spatial.h"
#include "config/node_config.h"
#include "engine/execution_contract.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "engine/prefill.h"
#include "engine/staged_execution.h"
#include "execution/cross_history.h"
#include "execution/sampling.h"
#include "memory/reclaim.h"
#include "planner/policy.h"
#include "runtime/api.h"
#include "runtime/audio_input.h"
#include "runtime/decision_record.h"
#include "runtime/serving.h"
#include "runtime/voice.h"
#include "spec/stored.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/unigram.h"

namespace llmp::runtime {

// One request of a composite pipeline.
struct VisionImage;

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct PipelineInput {
  std::vector<std::int32_t> tokens{};  // the token stage's prompt (none for video)
  // The prompt's side row IDs, each row's together (a token stage whose
  // rows read them, Llm::Branch::BeginSidePrompt: Qwen3-TTS's talker);
  // empty for every other token stage. A tap edge's only.
  std::vector<std::int32_t> side{};
  // A tap edge's exported rows (engine::RowSpan: [first, first + rows)
  // counting the prompt's tokens from 0, sorted, disjoint, nonempty);
  // empty: every row of the prompt.
  std::vector<engine::RowSpan> rows{};
  // A tokens edge's generation: its bound and sampling (absent: greedy).
  std::uint32_t max_tokens = 0;
  std::optional<execution::SamplingParams> sampling{};
  std::uint64_t seed = 0;
  // A request edge's typed input, the first typed stage's exact encoded
  // bytes (F32 [rows] of `width`), with its rows.
  std::vector<std::byte> input{};
  std::uint32_t input_rows = 0;
  // Its own geometry (a dynamic image encoder's planes: PipelineOwner::shape).
  std::optional<components::SpatialShape> input_shape{};
  // A tap edge's first typed stage: the rows it takes (0: the exported
  // rows; more: the exported rows, then rows of zeros, a geometry larger
  // than the request) and its typed ports beside the rows (a decision
  // head's per-request layout, spec/decision.h): each port's shape and
  // encoding in slot order (owner 0) and exact bytes.
  std::uint32_t typed_rows = 0;
  std::vector<components::SpatialInput> typed_ports{};
  std::vector<std::vector<std::byte>> typed_port_bytes{};
  // Its prompt's images (slice P1c), fitted on the host by the token
  // stage's encoder (VisionLlm::Fit), whose rows replace prompt rows
  // [media_first[i], + images[i]->rows): Run encodes them before the token
  // work (no lease on the stream: the encoder takes its own), and the
  // token stage's prompt takes their rows (Branch::BeginHiddenPrompt's
  // media). Needs a token stage with an encoder.
  std::vector<const VisionImage*> images{};
  std::vector<std::uint32_t> media_first{};
};

// One request's result: the last typed stage's F32 output of its owner,
// with its WHCN shape, and the token stage's generated tokens (a tokens
// edge).
struct PipelineOutput {
  std::vector<std::int32_t> tokens{};
  std::vector<float> values{};
  components::SpatialShape shape{};
};

// One owner of a batch's typed geometry: the rows its first typed stage
// takes, and the bytes staged into its port (a tokens edge's I32 IDs, a
// request edge's input; empty for a tap edge, whose port is external).
struct PipelineOwner {
  std::uint32_t rows = 0;
  std::span<const std::byte> staged{};
  // A request edge's input of its own geometry (a dynamic image encoder's
  // planes [width, height, channels]: the same bytes, `rows` their
  // count; a codec's codes [codebooks, frames] on a request or tokens
  // edge); absent: rows [1, rows, the stream's width].
  std::optional<components::SpatialShape> shape{};
  // The first typed stage's ports beside its primary input (shapes in slot
  // order, owner 0) and their exact bytes.
  std::span<const components::SpatialInput> ports{};
  std::span<const std::vector<std::byte>> port_bytes{};
  // Optional per-port persistence flags (parallel to `ports`): when true, an
  // empty port_bytes[k] preserves the port's existing device contents across
  // consecutive runs of the same layout instead of uploading from host.
  std::span<const bool> persistent_ports{};
  // Optional device writeback targets for extra exports (exports 1..E-1) of
  // the last stage: each entry names a 0-based slot in `ports` of the same
  // owner; export 0 is observed on host, extra exports copy D2D back to their
  // target port and are not copied to host.
  std::span<const std::uint16_t> export_to_port{};
  // The typed segment it runs (PipelineTypedSource::edges): 0 the first
  // edge's stages; a speech pipeline's 1 its codec after the frame loop.
  // Every owner of a batch runs the same one.
  std::uint8_t segment = 0;
};

// A multi-codebook frame generation (slice P6a-2f; docs/engine-components.md,
// "Speech talkers"): a token stage whose rows take side IDs (a speech
// talker) chooses each frame's code 0 from its step's logits, its tap edge's
// typed stage (the code predictor) then the frame's codes 1..groups-1 one
// run a code; the frame's codes and the request's next text ID are the next
// step's side row (`row`). The rules are the model's (chat::Qwen3TtsControls).
struct FrameRules {
  std::uint32_t groups = 0;  // codes a frame
  std::int32_t eos = -1;     // the code 0 that ends a generation (not a frame)
  // Frames before EOS may be chosen (upstream's min_new_tokens).
  std::uint32_t min_frames = 0;
  // Code-0 choices never made: [suppress_first, suppress_end), EOS excepted.
  std::int32_t suppress_first = 0, suppress_end = 0;
  // The next step's side IDs after frame `frame`'s codes.
  std::function<std::vector<std::int32_t>(std::span<const std::int32_t> codes,
                                          std::span<const std::int32_t> trailing,
                                          std::size_t frame)>
      row{};
};
// A request's choices of its codes (upstream's generate: do_sample,
// top_k, top_p, temperature for the talker's code 0, subtalker_* for the
// code predictor's, repetition_penalty for code 0). Absent sampling:
// greedy, the first largest (torch's argmax).
struct FrameChoice {
  std::optional<execution::SamplingParams> code0{}, codes{};
  // Over the request's generated code 0s (HF's RepetitionPenaltyLogits-
  // Processor: a positive logit divided by it, a negative one multiplied),
  // never the prompt's placeholders; applied after the suppression and
  // before sampling, as HF's processors precede its warpers.
  float repetition_penalty = 1.0F;
  // A draw's key: this seed, the codebook its stream, the frame its
  // position (execution::SamplingKey), so a request's draws are its own
  // whatever its batch.
  std::uint64_t seed = 0;
};
struct FrameInput {
  std::vector<std::int32_t> tokens{};    // the prompt's rows' history tokens
  std::vector<std::int32_t> side{};      // their side IDs, each row's together
  std::vector<std::int32_t> trailing{};  // the text IDs a frame's row adds
  // Optional cloned speaker row and embedding (P6a-Base): when speaker_row is
  // set, speaker_embedding is added to that prompt row via PromptMedia.
  std::optional<std::uint32_t> speaker_row{};
  std::vector<float> speaker_embedding{};
  // Optional pre-encoded prompt embeddings (P6b Breeze-TTS-2): when non-empty,
  // injected onto prompt rows [0, tokens.size()) via PromptMedia.
  std::vector<std::int32_t> breeze_text_ids{};
  std::vector<float> prompt_embeddings{};
  std::shared_ptr<MemoryCharge> prompt_charge{};
  // Decoded reference audio awaiting voice resolution on the active device
  // (populated by EngineSpeech::Prepare, resolved by Synthesize via VoiceCache).
  std::vector<float> reference_pcm{};
  std::uint32_t reference_rate = 0;
  std::string reference_text{};
  std::shared_ptr<MemoryCharge> reference_charge{};
  // Frames at most (EOS earlier ends it): upstream's max_new_tokens less one
  // (its last code 0 gets no codes).
  std::uint32_t max_frames = 0;
  FrameChoice choice{};
  // Whether its client still waits, checked between frames: a request it
  // ends stops generating (it leaves the batch with the frames it has).
  std::function<bool()> go_on{};
  // Kokoro-82M prepared phoneme chunks, selected voice name, and speed (P6c).
  std::vector<chat::KokoroPhonemeChunk> kokoro_chunks{};
  std::string kokoro_voice{};
  float speed = 1.0F;
  bool kokoro_zero_noise = false;
};
struct FrameOutput {
  std::vector<std::int32_t> codes{};  // [frames, groups], a frame's together
  std::uint32_t frames = 0;
  bool ended = false;  // EOS chosen (else max_frames reached)
};
// The frame loop's counters (ordinary counters for a speed check).
struct FrameCounters {
  std::uint64_t frames = 0, token_steps = 0, typed_runs = 0, decodes = 0;
  double token_seconds = 0, typed_seconds = 0, decode_seconds = 0;
  // Of typed_seconds: the runs' installs (their requests or geometries) and
  // the runs themselves (lease, launch, completion and the logits' copy).
  double typed_install_seconds = 0, typed_run_seconds = 0;
};
// A frame's code 0 from its step's logits: suppressed codes and EOS before
// min_frames refused, the repetition penalty over `seen` (the request's
// generated code 0s), then the choice's sampling or the first largest.
// `scratch` and `candidates` are reused between calls.
std::expected<std::int32_t, std::string> ChooseFrameCode0(
    std::span<const float> logits, const FrameRules& rules, const FrameChoice& choice,
    const std::vector<bool>& seen, std::uint32_t frame, std::vector<float>& scratch,
    std::vector<execution::SamplingCandidate>& candidates);
// The code predictor's sampling row of code `codebook` (1..groups-1) of
// frame `frame` (execution::PackSampleRow, I32 [kSampleRowWords]): the
// choice's codes sampling (greedy, the first largest, at temperature 0 or
// without one), keyed by the seed, the codebook and the frame; `forced`
// when not negative (a teacher-forced code).
std::array<std::int32_t, execution::kSampleRowWords> FrameCodeRow(const FrameChoice& choice,
                                                                  std::uint32_t frame,
                                                                  std::uint32_t codebook,
                                                                  std::int32_t forced = -1);
// The codec's chunks of a request's frames (upstream's chunked_decode:
// chunks of `chunk` frames, each after up to `context` frames before it,
// whose samples are dropped): each chunk's first frame, frames and context.
struct CodecChunk {
  std::uint32_t first = 0, frames = 0, context = 0;
};
std::vector<CodecChunk> CodecChunks(std::uint32_t frames, std::uint32_t chunk,
                                    std::uint32_t context);

// One device port of a multi-stage combined geometry (e.g. encoder -> cross_kv
// -> cached decoder), replicated for each owner 0..owners-1.
struct CombinedPortSpec {
  components::SpatialShape shape{};
  format::Encoding encoding = format::Encoding::kF32;
  bool persistent = false;
};
// One stage of a multi-stage combined geometry.
struct CombinedStageSpec {
  std::uint8_t segment = 0;
  components::SpatialShape input_shape{};
  std::uint32_t rows = 0;
  // Per-owner port slots (0-based in CombinedBatch::ports): primary input
  // followed by extra stage ports in slot order.
  std::vector<std::uint16_t> input_ports{};
  // Per-owner output bindings: nullopt = host-observed output, else D2D writeback
  // to the named port slot of the same owner.
  std::vector<std::optional<std::uint16_t>> output_ports{};
};
struct CombinedBatch {
  std::uint32_t owners = 1;
  std::span<const CombinedPortSpec> ports{};
  std::span<const CombinedStageSpec> stages{};
  // Stage indices into `stages` to execute on this invocation.
  std::span<const std::uint32_t> sequence{};
  // Host bytes [owner][port]: non-empty uploads H2D; empty preserves device
  // contents for persistent ports.
  std::span<const std::span<const std::vector<std::byte>>> port_bytes{};
};

// The typed half's build, made at Setup: its execution parts (the first
// geometry among them, one owner of one row) and the geometries a batch
// takes. Every geometry: one owner a request in batch order; the first
// typed stage's input port of owner i is port i (external for a tap edge,
// its staged bytes otherwise); every typed stage's outputs observed whole
// at the last stage (StagedProgram::observe_all), whose finish writes
// owner i's values and shape into results[i].
struct EnginePipelineTyped : engine::StagedExecutionParts {
  using Results = std::shared_ptr<std::vector<PipelineOutput>>;
  // The layout digest of a batch of these owners' rows: equal layouts take
  // the installed graphs (only their request is replaced).
  std::function<base::Sha256Digest(std::span<const PipelineOwner>)> batch_layout{};
  std::function<std::expected<engine::StagedRequest, std::string>(std::span<const PipelineOwner>,
                                                                  Results)>
      batch_request{};
  std::function<std::expected<engine::StagedGeometry, std::string>(std::span<const PipelineOwner>,
                                                                   Results)>
      batch_geometry{};
  std::function<base::Sha256Digest(const CombinedBatch&)> combined_layout{};
  std::function<std::expected<engine::StagedRequest, std::string>(const CombinedBatch&, Results)>
      combined_request{};
  std::function<std::expected<engine::StagedGeometry, std::string>(const CombinedBatch&, Results)>
      combined_geometry{};
  // Reclaim and plan-drop hooks for the typed graph cache (BindPipelineTyped).
  std::function<void(std::uint32_t owner, bool running, std::vector<memory::ReclaimCandidate>& out)>
      reclaim_candidates{};
  std::function<std::uint64_t(memory::ReclaimKind kind, std::uint64_t id)> reclaim{};
  std::function<void()> drop_plans{};
};
// The typed build, after the token stage's Setup (null when the kind has
// none): its runner holds the weights a typed stage borrows.
using EnginePipelineTypedBuild = std::function<std::expected<EnginePipelineTyped, std::string>(
    const ModelSettings& settings, Llm* token)>;

// The typed stages' geometry from stored spec data, the same in every
// build: each typed stage compiled alone (PipelineAdmission::typed) by the
// spatial compiler over a batch's owners, its ports and the request that
// runs them whole. The backend, weights and payment are the caller's.
struct PipelineTypedSource {
  spec::PipelineEdge first{};             // the edge into the first typed stage
  std::vector<spec::ModelSpec> stages{};  // each typed stage alone, in order
  // Each typed stage's edge in (spec::PipelineStages::edges; empty: `first`,
  // then carries). A stage whose edge is no carry begins a segment, which a
  // geometry holds alone (PipelineOwner::segment): a speech pipeline's code
  // predictor (its tap edge) and its codec (the frames' codes, a tokens
  // edge) run as two geometries of one executor.
  std::vector<spec::PipelineEdge> edges{};
  // Each stage's own tensors (its component artifact's).
  std::vector<std::vector<components::BoundTensor>> tables{};
  // Each stage's weights (an index of the executor's parts.weights): one a
  // distinct component, shared by its stages. Empty: stage t's are t.
  std::vector<std::uint16_t> weights{};
  // A bound tensor's device address in stage `stage`'s weights (0: none).
  std::function<std::uint64_t(std::size_t stage, std::string_view tensor)> address{};
  // Pays the compiler's graph metadata (components::SpatialPayment).
  std::function<bool(std::uint64_t)> charge{};
  std::function<void(std::uint64_t)> release{};
  // Gives back the payment's capacity above its live charge once a stage's
  // graph is built (its compiler's transient metadata, P6a-2h); optional.
  std::function<bool()> trim{};
  base::Sha256Digest identity{};  // the composition's (the plans' key)
  bool sink_layouts = false;      // the planning policy's layout sinking
  // The token stage's tensors a typed stage may borrow (a row-read table,
  // components::WithBorrowed): the stage's name, its tensors and a
  // borrowed tensor's device address in the token stage's resident
  // weights (0: none). Empty name: nothing is lent.
  std::string lender{};
  std::vector<components::BoundTensor> lent{};
  std::function<std::uint64_t(std::string_view tensor)> lent_address{};
  // A typed stage's numerical qualifications over its compiled graph (D-126:
  // the declared sites of `alone`'s components, stages[stage], joined with
  // accepted evidence on the device). Empty, or a null result: the stage
  // plans its exact arithmetic.
  std::function<std::expected<std::shared_ptr<const planner::NumericalQualifications>, std::string>(
      std::size_t stage, const spec::ModelSpec& alone, const ir::Graph& graph)>
      numerics{};
};
// The WeightRef stage of a borrowed weight leaf in a typed graph (beyond
// every typed stage's own index).
inline constexpr std::uint16_t kLentStage = 0x4000;
// The typed build's layout, request and geometry over `source`.
void BindPipelineTyped(const std::shared_ptr<const PipelineTypedSource>& source,
                       EnginePipelineTyped& out);

// The token stage's half of a tap edge (the I2/I4 port contract): each
// request's prompt run as a prefill-only hidden program on its branch, the
// rows `rows` names (all of them when empty) of the final norm written,
// F32 [width, rows] packed in prompt order, into `port` by the token
// stage's own jobs; returning only once the last one completed. The caller
// has selected the branches, holds the token stage's request and clears the
// branches after (no retained state).
struct HiddenExport {
  Llm::Branch* branch = nullptr;
  std::span<const std::int32_t> tokens{};
  std::span<const engine::RowSpan> rows{};
  engine::HiddenPort port{};
  // Its prompt's injected media rows (an encoder's, PipelineInput::media).
  std::span<const Llm::PromptMedia> media{};
  // Its prompt's side row IDs (PipelineInput::side: a token stage whose
  // rows take them, Llm::Branch::BeginSidePrompt).
  std::span<const std::int32_t> side{};
};
using HiddenExportRun = std::function<Status(Llm& token, const spec::PipelineEdge& edge,
                                             std::span<const HiddenExport> requests,
                                             const std::function<bool()>& go_on)>;
// The production binding of a tap edge: the engine's hidden export
// (Llm::Branch::BeginHiddenPrompt, I2), the requests' hidden prompts joined
// in prompt waves (hidden sessions join only one another). It exports the
// final norm's rows only: an edge of any other tap point is refused.
HiddenExportRun EngineHiddenExport();

struct EnginePipelineParts {
  spec::PipelineStages stages{};
  // The token stage (an LLM as configured, not yet set up), when the kind
  // has one.
  std::unique_ptr<Llm> token{};
  EnginePipelineTypedBuild typed{};
  HiddenExportRun hidden{};    // a tap edge's producer
  std::string architecture{};  // the composition's (a decision's record template)
  // The token stage's artifact's kept config.json and generation_config.json
  // (empty when it keeps none): a speech talker's control IDs and upstream's
  // generation defaults (EngineSpeech).
  std::string token_config{}, token_generation{};
  // A speech composition's codec artifact's kept config.json (empty when it
  // keeps none): its waveform's rate (EngineSpeech).
  std::string codec_config{};
  // A Whisper encoder-decoder speech composition's kept tokenizer files and
  // encoder audio.input contract (slice WH; EngineSpeech).
  std::string decoder_tokenizer{}, decoder_tokenizer_config{};
  std::uint32_t embedding_context = 0, embedding_vocab = 0, embedding_dim = 0;
  chat::ImageInputSpec embedding_image{};
  std::optional<AudioInput> audio_input{};
  // An optional speech speaker encoder's audio.input contract and identity
  // (P6a-Base; EngineSpeech).
  std::optional<AudioInput> speaker_audio_input{};
  std::string speaker_identity{};
  // Kokoro-82M voice names and lazy voice-pack loader from composition metadata (P6c).
  std::vector<std::string> kokoro_voices{};
  std::function<std::expected<std::vector<float>, std::string>(std::string_view)>
      kokoro_voice_loader{};
};
// NOLINTEND(readability-redundant-member-init)
using EnginePipelineBuild = std::function<std::expected<EnginePipelineParts, std::string>()>;

// The generic runner: Served for every composite kind. llm() is false: the
// server runs it as it runs an image (no conversation to spill or keep).
class EnginePipeline : public Served {
 public:
  EnginePipeline(engine::PagedNode& node, const config::ModelEntry& entry,
                 const ModelSettings& settings, int index, EnginePipelineBuild build);
  EnginePipeline(const EnginePipeline&) = delete;
  EnginePipeline& operator=(const EnginePipeline&) = delete;
  EnginePipeline(EnginePipeline&&) = delete;
  EnginePipeline& operator=(EnginePipeline&&) = delete;
  ~EnginePipeline() override;

  bool llm() const override { return false; }
  // The token stage's runner when there is one, else the typed executor;
  // the other is a model root of the same stream.
  engine::PagedModel& paged() override;
  bool has_paged() const override;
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
  std::string serial_reason() const override;
  std::string slots_report() const override;
  // Both halves' candidates; a candidate's ID names its half in its top bit.
  void ReclaimCandidates(std::uint32_t owner, bool running,
                         std::vector<memory::ReclaimCandidate>& out) override;
  std::uint64_t Reclaim(memory::ReclaimKind kind, std::uint64_t id) override;
  std::vector<catalog::ExtentId> weights() const override;
  std::vector<catalog::ExtentId> state() const override;
  std::vector<catalog::ExtentId> kept_state() const override;
  const catalog::Closure& everything() const override;
  const catalog::Closure& request_closure() const override;
  std::uint64_t weight_read_bytes() const override;
  Status AfterLoad() override;
  Status CheckPlaces() override;
  void DropPlans() override;
  Status RecoverInPlace() override;
  std::string extra() const override;
  // The token stage's (the typed executor keeps no graph counts, demand
  // reads or violations of its own: its plans report through plan_report).
  std::uint64_t graph_measured_bytes() const override;
  double plan_seconds() const override;
  double demand_seconds() const override;
  std::uint64_t demand_bytes() const override;
  GraphCounts graphs() const override;
  std::string violations() const override;
  std::string allocation_report() const override;
  // Where both halves report (the server's log).
  void set_log(std::function<void(std::string_view)> log);

  const spec::PipelineStages& stages() const { return stages_; }
  const std::string& architecture() const { return architecture_; }
  // Owner `owner`'s external typed port of the installed geometry (a tap
  // edge's), as its writer borrows it.
  std::expected<engine::HiddenPort, std::string> external_port(std::uint32_t owner) const;
  // The token stage (null for a pipeline of typed stages only).
  Llm* token() { return token_.get(); }
  const Llm* token() const { return token_.get(); }
  // The last Run's image encode refused for room (a clean refusal: 503).
  bool encode_refused_for_room() const { return encode_refused_for_room_; }
  // The last Run's wall seconds encoding its images (EncodeMedia, 0
  // without) and running its token stage (RunTokenStage: prefill and
  // heads): ordinary counters for the time's breakdown.
  double last_encode_seconds() const { return last_encode_seconds_; }
  double last_token_seconds() const { return last_token_seconds_; }
  // The most requests one batch takes: the typed graph's owners, and the
  // token stage's slots.
  std::size_t batch_capacity() const;
  // Every request of `inputs` through the stage graph as one batch:
  // the token stage's work joined (its prompt waves; its generation
  // waves), each request's branch cleared after it, then the typed stages
  // once over the batch. Called without a request lease on the stream (it
  // opens and ends its own, as the typed stages replace their geometry
  // between leases). `go_on`, checked between units, cancels the batch.
  std::expected<std::vector<PipelineOutput>, std::string> Run(
      std::span<const PipelineInput> inputs, const std::function<bool()>& go_on = {});
  // Every request of `inputs` generating frames as one batch (FrameRules):
  // a tap edge's pipeline whose token stage takes side IDs and whose first
  // typed stage returns the frame's codes 1..groups-1's logits (F32 [1,
  // (groups-1) F, vocab], block g every frame's code g + 1) from the tap's
  // row and the frame's codes (its port 0, I32 [groups, F]). Each frame: the
  // token stage's side steps joined (Branch::BeginSideStep; the prompt's
  // first), its code 0 chosen on the host, then groups-1 runs of the typed
  // stage over the batch, one a code (greedy: the stage is stateless and
  // causal, so a run's later codes are placeholders it never reads). Each
  // request's branch is cleared when the batch ends. Greedy only.
  std::expected<std::vector<FrameOutput>, std::string> RunFrames(
      std::span<const FrameInput> inputs, const FrameRules& rules,
      const std::function<bool()>& go_on = {});
  // Whether a typed segment after the frame loop decodes its frames (a
  // speech pipeline's codec: its tokens edge), and its waveforms: each
  // request's frames (`groups` codes a frame) through it, in upstream's
  // chunks (CodecChunks: 300 frames after up to 25 of context), the chunks
  // of every request joined as owners of one geometry (as many geometries
  // as the typed graph's owners need), each chunk's context samples
  // dropped: F32 samples, frames x samples-a-frame a request.
  bool decodes_frames() const;
  std::expected<std::vector<std::vector<float>>, std::string> DecodeFrames(
      std::span<const FrameOutput> frames, std::uint32_t groups,
      const std::function<bool()>& go_on = {});
  const FrameCounters& frame_counters() const { return frame_counters_; }
  // After a failed RunFrames or DecodeFrames: the bytes the token stage's
  // state capacity refused a side step (a branch's growth, before dispatch:
  // Branch::capacity_refused), the most any branch asked for, or what a
  // typed stage's install or run fell short (StagedExecution::
  // capacity_refused); 0 when the batch was not refused for room. Relief of
  // that much may let the batch run again.
  std::uint64_t frames_refused_bytes() const { return frames_refused_bytes_; }
  // And then room for the rerun to grow past where it stopped (as much
  // again as each active member's state held, to its frame bound at most;
  // at least frames_refused_bytes): what relief asks for before a rerun.
  std::uint64_t frames_room_bytes() const { return frames_room_bytes_; }
  // How far each member of the refused batch got (its frames generated,
  // past them the codec's pieces): a rerun on which no member still waiting
  // got further made no progress.
  const std::vector<std::uint64_t>& frames_reached() const { return frames_reached_; }
  // Called by RunFrames between a batch's frames, outside every lease, with
  // its branches and the frames the first request holds: a preemption point
  // (an idle branch's state may be spilled there; its next side step
  // restores it). None by default; tests spill there.
  using FrameHook = std::function<Status(std::span<Llm::Branch* const>, std::uint32_t)>;
  void set_frame_hook(FrameHook hook) { frame_hook_ = std::move(hook); }

 protected:
  engine::PagedNode& node() { return node_; }
  std::uint64_t TypedRefusedBytes() const;
  // Runs one typed segment (owners[].segment) over a batch of 1..kMaxSpatialOwners
  // owners, installing/reusing its geometry and returning each owner's output.
  std::expected<std::vector<PipelineOutput>, std::string> RunSegment(
      std::span<const PipelineOwner> owners, const std::function<bool()>& go_on = {});
  // Runs a sequence of stages within a single combined multi-stage geometry so
  // switching stages never triggers ReplaceGeometry and intermediate buffers
  // stay resident on device.
  std::expected<std::vector<PipelineOutput>, std::string> RunCombined(
      const CombinedBatch& batch, const std::function<bool()>& go_on = {});
  // Runs `batch` (initial sequence ending in `loop_stage`), then repeats
  // `loop_stage` under one held request lease while `on_step` returns true
  // (zero per-step ReplaceRequest, lease churn, or persistent-port D2D copies).
  Status RunCombinedLoop(
      const CombinedBatch& batch, std::size_t loop_stage,
      const std::function<bool(std::span<const std::span<const float>> owner_logits,
                               std::vector<engine::StagedExecution::LoopPortUpdate>& next_ports)>&
          on_step,
      const std::function<bool()>& go_on = {});
  // Multi-stage loop variant: runs `batch` (initial sequence ending in a loop
  // stage), then repeatedly runs whichever stage `on_step` selects via
  // `next_stage` under one held request lease (e.g. Whisper switching between
  // 1-row, 4-row, and 8-row decoder stages without ReplaceGeometry).
  Status RunCombinedLoopMulti(
      const CombinedBatch& batch,
      const std::function<bool(std::size_t current_stage,
                               std::span<const std::span<const float>> owner_logits,
                               std::vector<engine::StagedExecution::LoopPortUpdate>& next_ports,
                               std::size_t& next_stage)>& on_step,
      const std::function<bool()>& go_on = {});
  std::function<void(std::string_view)> log_;
  std::string token_config_, token_generation_, codec_config_;  // EnginePipelineParts'
  std::string decoder_tokenizer_, decoder_tokenizer_config_;
  std::uint32_t embedding_context_ = 0, embedding_dim_ = 0;
  std::unique_ptr<tokenizer::Unigram> unigram_;
  chat::ImageInputSpec embedding_image_{};
  std::optional<AudioInput> audio_input_;
  std::optional<AudioInput> speaker_audio_input_;
  std::string speaker_identity_;
  std::vector<std::string> kokoro_voices_;
  std::function<std::expected<std::vector<float>, std::string>(std::string_view)>
      kokoro_voice_loader_;

 private:
  Status SetupOnce();
  // Every input's images through the token stage's encoder (no lease on
  // the stream), each request's media spans over their rows in `media`.
  Status EncodeMedia(std::span<const PipelineInput> inputs,
                     std::vector<std::vector<std::vector<float>>>& rows,
                     std::vector<std::vector<Llm::PromptMedia>>& media,
                     const std::function<bool()>& go_on);
  Status RunTokenStage(std::span<const PipelineInput> inputs,
                       std::span<const std::vector<Llm::PromptMedia>> media,
                       std::span<std::vector<std::int32_t>> generated,
                       const std::function<bool()>& go_on);
  Status InstallBatch(std::span<const PipelineOwner> owners);
  Status RefreshClosures();
  engine::PagedNode& node_;
  int index_;
  EnginePipelineBuild build_;
  spec::PipelineStages stages_;
  std::unique_ptr<Llm> token_;
  // The last Run's image encode refused for room (EncodeMedia; reset per Run).
  bool encode_refused_for_room_ = false;
  // The last RunFrames' (frames_refused_bytes, frames_room_bytes).
  std::uint64_t frames_refused_bytes_ = 0, frames_room_bytes_ = 0;
  std::vector<std::uint64_t> frames_reached_;
  void NoteTypedRefusal(std::vector<std::uint64_t> reached);
  double last_encode_seconds_ = 0, last_token_seconds_ = 0;
  engine::StagedExecutionOwner typed_;
  EnginePipelineTyped::Results results_ = std::make_shared<std::vector<PipelineOutput>>();
  std::function<base::Sha256Digest(std::span<const PipelineOwner>)> layout_;
  std::function<std::expected<engine::StagedRequest, std::string>(std::span<const PipelineOwner>,
                                                                  EnginePipelineTyped::Results)>
      request_;
  std::function<std::expected<engine::StagedGeometry, std::string>(std::span<const PipelineOwner>,
                                                                   EnginePipelineTyped::Results)>
      geometry_;
  std::function<base::Sha256Digest(const CombinedBatch&)> combined_layout_;
  std::function<std::expected<engine::StagedRequest, std::string>(const CombinedBatch&,
                                                                  EnginePipelineTyped::Results)>
      combined_request_;
  std::function<std::expected<engine::StagedGeometry, std::string>(const CombinedBatch&,
                                                                   EnginePipelineTyped::Results)>
      combined_geometry_;
  std::function<void(std::uint32_t, bool, std::vector<memory::ReclaimCandidate>&)>
      typed_reclaim_candidates_;
  std::function<std::uint64_t(memory::ReclaimKind, std::uint64_t)> typed_reclaim_;
  std::function<void()> typed_drop_plans_;
  HiddenExportRun hidden_;
  std::string architecture_;
  kernels::PlanRecordSink plan_report_sink_;
  catalog::Closure everything_, request_closure_;
  std::uint64_t batches_ = 0, requests_ = 0, joined_typed_ = 0;
  std::uint32_t per_owner_ = 1;  // the installed first stage's ports an owner
  bool bound_ = false;
  FrameCounters frame_counters_{};
  FrameHook frame_hook_;
};

// The thin per-kind adapters. Each only names its kind: the stage graph,
// its edges and its typed outputs are the stored spec's. Their routes stay
// refused (400) until a P slice qualifies a composition of the kind.
class EngineDecision final : public EnginePipeline {
 public:
  using EnginePipeline::EnginePipeline;
  // Jev/SystemOne decisions (D-101) of a batch of requests (at most
  // batch_capacity()): each request's record (runtime/decision_record.h,
  // the composition's record template), its rows exported by the token
  // stage and its head ports (components/decision_head.h), then the head
  // once over the batch; per-option logits to answers. The head's geometry
  // is reused while it holds every request (its padding masked), and grows
  // to round counts when it does not, so batches of similar records plan
  // once. `go_on` is checked between units (a cancel).
  //
  // A member's own refusal (a record its template refuses: a 400) is its
  // Prepare's, before any batch: NodeBackend::DecideBatch prepares each
  // member alone, so one bad request never fails its peers.
  struct Prepared {
    DecisionRecord record;
    components::DecisionGeometry need;
    // Its images fitted on the host (slice P1c; the record's media rows'
    // order), and what they and their encoded rows hold of the request
    // memory until the batch ends.
    // NOLINTBEGIN(readability-redundant-member-init)
    // Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers
    // in includers.
    std::vector<std::shared_ptr<const VisionImage>> images{};
    std::shared_ptr<const MemoryCharge> charge{};  // shared by its copies
    // NOLINTEND(readability-redundant-member-init)
  };
  // A request with images needs a token stage with an encoder (`encoder =`
  // on the composition's entry): each image's rows from its header first
  // (the record's length), then each decoded and fitted, its pixels, its
  // decode's peak and its encoded rows charged to `memory` when given.
  std::expected<Prepared, api::Error> Prepare(const api::SystemOneRequest& request,
                                              RequestMemory* memory = nullptr);
  // `prepared[i]` is `requests[i]`'s.
  std::expected<std::vector<api::SystemOneResult>, api::Error> Decide(
      std::span<const api::SystemOneRequest* const> requests,
      std::span<const Prepared* const> prepared, const std::function<bool()>& go_on = {},
      RequestMemory* memory = nullptr);
  // Every request prepared, then decided; any member's refusal is the
  // batch's (a single request's path, and the adapter's tests).
  std::expected<std::vector<api::SystemOneResult>, api::Error> Decide(
      std::span<const api::SystemOneRequest* const> requests,
      const std::function<bool()>& go_on = {}, RequestMemory* memory = nullptr);
  // The installed head geometry (for its tests).
  const std::vector<components::DecisionGeometry>& head_geometry() const { return geometry_; }

 private:
  std::vector<components::DecisionGeometry> geometry_;
};
class PairEncoder final : public EnginePipeline {
 public:
  PairEncoder(engine::PagedNode& node, const config::ModelEntry& entry,
              const ModelSettings& settings, int index, EnginePipelineBuild build,
              std::shared_ptr<engine::ExecutionMetadataAllowance> charge,
              tokenizer::Tokenizer tokenizer)
      : EnginePipeline(node, entry, settings, index, std::move(build)),
        charge_(std::move(charge)),
        tokenizer_(std::move(tokenizer)) {}
  const tokenizer::Tokenizer& tokenizer() const { return tokenizer_; }
  using EnginePipeline::RunSegment;
  std::uint64_t refused_bytes() const { return TypedRefusedBytes(); }
  bool capacity_refused() const { return refused_bytes() != 0; }

 private:
  std::shared_ptr<engine::ExecutionMetadataAllowance> charge_;
  tokenizer::Tokenizer tokenizer_;
};
class EngineEmbedding final : public EnginePipeline {
 public:
  using EnginePipeline::EnginePipeline;
  bool capacity_refused() const { return refused_bytes() != 0; }
  std::uint64_t refused_bytes() const { return frames_refused_bytes(); }
  std::uint32_t embedding_dim() const { return embedding_dim_; }
  bool paired() const { return unigram_ != nullptr; }
  std::uint32_t context() const { return embedding_context_; }
  const chat::ImageInputSpec& image_spec() const { return embedding_image_; }
  const tokenizer::Unigram& text_encoder() const { return *unigram_; }
  using EnginePipeline::RunSegment;
};
// A speech pipeline. Its voice cache is voice cloning's seam (C7): P6a binds
// the model's own speaker encoder and reference codec there; until one is
// bound, a request with reference audio is refused (runtime/voice.h).
//
// It serves /v1/audio/speech (slice P6a-2g; runtime/engine_speech.cc) when
// its token stage is a multi-codebook talker whose artifact keeps the
// control IDs (chat::ReadQwen3TtsControls of its config.json) and its typed
// stages are the frame loop's code predictor and the codec: a request's
// prompt from its text, speaker and language (chat::BuildQwen3TtsPrompt),
// its frames (RunFrames, upstream's generation defaults from the artifact's
// generation_config.json), then its waveform (DecodeFrames), batched.
class EngineSpeech final : public EnginePipeline {
 public:
  using EnginePipeline::EnginePipeline;
  VoiceCache& voices() { return voices_; }
  const VoiceCache& voices() const { return voices_; }
  Status Setup() override;
  void ReclaimCandidates(std::uint32_t owner, bool running,
                         std::vector<memory::ReclaimCandidate>& out) override;
  std::uint64_t Reclaim(memory::ReclaimKind kind, std::uint64_t id) override;
  void DropPlans() override;
  // Whether the route is served (the talker's controls read and a codec
  // after its frame loop); `why_not` names what is missing otherwise.
  bool serves() const { return serves_; }
  // Whether this speech pipeline is a Kokoro-82M four-stage composition.
  bool is_kokoro() const { return kokoro_.has_value(); }
  // Whether /v1/audio/transcriptions is served (Whisper encoder-decoder, WH).
  bool serves_transcription() const { return serves_transcription_; }
  const std::string& why_not() const { return why_not_; }
  // The model's speakers (lowercase), the request's `voice`.
  std::vector<std::string> speakers() const;
  // The waveform's rate: the codec's config.json output_sample_rate.
  std::uint32_t sample_rate() const { return sample_rate_; }
  // A request's frame input (its own refusal is a 400, before any batch).
  std::expected<FrameInput, api::Error> Prepare(const api::AudioSpeechRequest& request,
                                                RequestMemory* memory = nullptr) const;
  // Resolve a prepared request's cloned voice on the active device (per-request
  // error isolation: preserves 400 / 413 / 499 / 500 and leaves healthy batch
  // peers untouched). No-op if the request has no pending reference_pcm.
  std::expected<void, api::Error> ResolveVoice(FrameInput& input,
                                               const std::function<bool()>& go_on = {},
                                               RequestMemory* memory = nullptr);
  // A batch of prepared requests (at most batch_capacity()): their frames
  // generated together, then decoded together; F32 samples a request.
  // `go_on` is checked between units (a cancel).
  std::expected<std::vector<std::vector<float>>, std::string> Synthesize(
      std::span<const FrameInput* const> inputs, const std::function<bool()>& go_on = {},
      RequestMemory* memory = nullptr);
  // Kokoro-82M batch synthesis with per-request error/499/503 isolation and
  // cumulative RequestMemory accounting.
  std::vector<std::expected<std::vector<float>, api::Error>> SynthesizeKokoroBatch(
      std::span<const FrameInput* const> inputs, const std::function<bool()>& go_on = {},
      RequestMemory* memory = nullptr);
  // Run the bound speaker encoder (typed segment 2) on log-mel features
  // [frames, 1, bins, 1] and return the [enc_dim] speaker embedding.
  std::expected<std::vector<float>, std::string> RunSpeakerEncoder(
      std::span<const float> mel_features, std::uint32_t frames, std::uint32_t bins);
  // Run the Breeze-TTS-2 text encoder (typed segment 2) on I32 token IDs
  // [1, T, 1, 1] and return row-major [T, hidden_size] projected embeddings.
  std::expected<std::vector<float>, std::string> RunTextEncoder(
      std::span<const std::int32_t> token_ids, const std::function<bool()>& go_on = {});
  // Whisper transcription over a batch of /v1/audio/transcriptions requests
  // (slice WH): batched encoder + autoregressive decoder over 30 s windows,
  // with per-request error/cancel isolation and RequestMemory accounting.
  std::vector<std::expected<api::AudioTranscriptionResult, api::Error>> TranscribeBatch(
      std::span<const api::AudioTranscriptionRequest* const> requests,
      std::span<const std::function<bool()>> go_ons = {}, RequestMemory* memory = nullptr,
      const std::function<bool(std::size_t, std::string_view)>& emit = {});
  std::expected<api::AudioTranscriptionResult, api::Error> Transcribe(
      const api::AudioTranscriptionRequest& request, const std::function<bool()>& go_on = {},
      RequestMemory* memory = nullptr);
  const FrameRules& rules() const { return rules_; }
  const FrameChoice& defaults() const { return defaults_; }

 private:
  struct WhisperControls {
    std::int32_t decoder_start_token_id = 50258;
    std::int32_t eos_token_id = 50257;
    std::int32_t no_timestamps_token_id = 50364;
    std::int32_t prev_sot_token_id = 50362;
    std::int32_t transcribe_token_id = 50360;
    std::optional<std::int32_t> translate_token_id;
    std::uint32_t max_source_positions = 1500;
    std::uint32_t max_target_positions = 448;
    std::uint32_t d_model = 1280;
    std::uint32_t decoder_layers = 4;
    std::uint32_t decoder_heads = 20;
    std::uint32_t vocab_size = 51866;
    std::map<std::string, std::int32_t, std::less<>> lang_to_id;
    std::vector<std::int32_t> suppress_tokens;
    std::vector<std::int32_t> begin_suppress_tokens;
  };
  struct BreezeControls {
    std::uint32_t groups = 16;
    std::uint32_t audio_vocab_size = 2051;
    std::uint32_t codec_size = 2048;
    std::uint32_t hidden_size = 2048;
    std::uint32_t text_vocab_size = 262158;
    std::int32_t bos_token_id = 2;
    std::int32_t eoi_token_index = 256000;
    std::string ins_bos = "<ins_bos>";
    std::string ins_eos = "<ins_eos>";
    std::vector<std::string> speakers;  // lowercase ("s0".."s9")
  };
  Status SetupBreeze();
  Status SetupWhisper();
  Status SetupKokoro();
  bool ChargeCache(std::uint64_t bytes);
  void ReleaseCache(std::uint64_t bytes);
  void ReconcileVoiceCacheCharge();
  std::expected<std::vector<std::vector<float>>, std::string> SynthesizeKokoro(
      std::span<const FrameInput* const> inputs, const std::function<bool()>& go_on,
      RequestMemory* memory);
  VoiceCache voices_;
  std::shared_ptr<engine::ExecutionMetadataAllowance> cache_allowance_;
  mutable std::mutex voice_reclaim_mutex_;
  std::uint64_t voice_cache_charged_bytes_ = 0;
  std::uint64_t voice_cache_use_tick_ = 0;
  std::uint64_t voice_cache_last_use_ = 0;
  memory::ReclaimStamp voice_cache_stamp_{};
  double voice_cache_restore_seconds_ = 0.0;
  bool serves_ = false;
  bool serves_transcription_ = false;
  std::string why_not_ = "the model is not set up";
  std::optional<chat::Qwen3TtsControls> controls_;
  std::optional<BreezeControls> breeze_;
  std::optional<WhisperControls> whisper_;
  std::unique_ptr<tokenizer::Tokenizer> whisper_tokenizer_;
  std::string whisper_tokenizer_fingerprint_;
  std::unique_ptr<execution::CrossHistoryPool> whisper_cross_history_;
  std::atomic<std::uint64_t> whisper_next_conv_id_{1};
  std::optional<chat::KokoroVocab> kokoro_;
  std::mutex kokoro_voice_mutex_;
  std::unordered_map<std::string, std::vector<float>> kokoro_voice_cache_;
  struct KokoroIstftEntry {
    std::shared_ptr<const std::vector<std::byte>> bytes;
    std::uint64_t size_bytes = 0;
    std::uint64_t charged_bytes = 0;
    double restore_seconds = 0.0;
    std::uint64_t last_use = 0;
    memory::ReclaimStamp stamp{};
  };
  mutable std::mutex kokoro_istft_mutex_;
  std::map<std::uint32_t, KokoroIstftEntry> kokoro_istft_cache_;
  std::uint64_t kokoro_istft_use_tick_ = 0;
  bool kokoro_source_probed_ = false;
  bool kokoro_source_ready_ = false;
  std::array<float, chat::kKokoroHarmonics> kokoro_source_weights_{};
  float kokoro_source_bias_ = 0.0F;
  FrameRules rules_{};
  FrameChoice defaults_{};
  execution::SamplingParams stated_code0_{}, stated_codes_{};
  std::uint32_t max_new_tokens_ = 0;
  std::uint32_t sample_rate_ = 0;
};
class EngineVideo final : public EnginePipeline {
 public:
  using EnginePipeline::EnginePipeline;
};

// The adapter of a composite pipeline's kind (decision, embedding, speech,
// video); refused for any other kind.
std::expected<std::unique_ptr<EnginePipeline>, std::string> MakeEnginePipeline(
    spec::PipelineKind kind, engine::PagedNode& node, const config::ModelEntry& entry,
    const ModelSettings& settings, int index, EnginePipelineBuild build);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_ENGINE_PIPELINE_H_
