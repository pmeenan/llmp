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

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.h"
#include "components/decision_head.h"
#include "components/spatial.h"
#include "config/node_config.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "engine/prefill.h"
#include "engine/staged_execution.h"
#include "execution/sampling.h"
#include "planner/policy.h"
#include "runtime/api.h"
#include "runtime/decision_record.h"
#include "runtime/serving.h"
#include "runtime/voice.h"
#include "spec/stored.h"

namespace llmp::runtime {

// One request of a composite pipeline.
struct VisionImage;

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
  // count); absent: rows [1, rows, the stream's width].
  std::optional<components::SpatialShape> shape{};
  // The first typed stage's ports beside its primary input (shapes in slot
  // order, owner 0) and their exact bytes.
  std::span<const components::SpatialInput> ports{};
  std::span<const std::vector<std::byte>> port_bytes{};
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
  // Over each request's generated code 0s (HF's: a positive logit divided
  // by it, a negative one multiplied), never the prompt's placeholders.
  float repetition_penalty = 1.0F;
  // The next step's side IDs after frame `frame`'s codes.
  std::function<std::vector<std::int32_t>(std::span<const std::int32_t> codes,
                                          std::span<const std::int32_t> trailing,
                                          std::size_t frame)>
      row{};
};
struct FrameInput {
  std::vector<std::int32_t> tokens{};    // the prompt's rows' history tokens
  std::vector<std::int32_t> side{};      // their side IDs, each row's together
  std::vector<std::int32_t> trailing{};  // the text IDs a frame's row adds
  // Frames at most (EOS earlier ends it): upstream's max_new_tokens less one
  // (its last code 0 gets no codes).
  std::uint32_t max_frames = 0;
};
struct FrameOutput {
  std::vector<std::int32_t> codes{};  // [frames, groups], a frame's together
  std::uint32_t frames = 0;
  bool ended = false;  // EOS chosen (else max_frames reached)
};
// The frame loop's counters (ordinary counters for a speed check).
struct FrameCounters {
  std::uint64_t frames = 0, token_steps = 0, typed_runs = 0;
  double token_seconds = 0, typed_seconds = 0;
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
void BindPipelineTyped(std::shared_ptr<const PipelineTypedSource> source, EnginePipelineTyped& out);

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
};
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
  const FrameCounters& frame_counters() const { return frame_counters_; }

 protected:
  std::function<void(std::string_view)> log_;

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
  HiddenExportRun hidden_;
  std::string architecture_;
  kernels::PlanRecordSink plan_report_sink_;
  catalog::Closure everything_, request_closure_;
  std::uint64_t batches_ = 0, requests_ = 0, joined_typed_ = 0;
  std::uint32_t per_owner_ = 1;  // the installed first stage's ports an owner
  bool bound_ = false;
  FrameCounters frame_counters_{};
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
    std::vector<std::shared_ptr<const VisionImage>> images{};
    std::shared_ptr<const MemoryCharge> charge{};  // shared by its copies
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
      std::span<const Prepared* const> prepared, const std::function<bool()>& go_on = {});
  // Every request prepared, then decided; any member's refusal is the
  // batch's (a single request's path, and the adapter's tests).
  std::expected<std::vector<api::SystemOneResult>, api::Error> Decide(
      std::span<const api::SystemOneRequest* const> requests,
      const std::function<bool()>& go_on = {});
  // The installed head geometry (for its tests).
  const std::vector<components::DecisionGeometry>& head_geometry() const { return geometry_; }

 private:
  std::vector<components::DecisionGeometry> geometry_;
};
class EngineEmbedding final : public EnginePipeline {
 public:
  using EnginePipeline::EnginePipeline;
};
// A speech pipeline. Its voice cache is voice cloning's seam (C7): P6a binds
// the model's own speaker encoder and reference codec there; until one is
// bound, a request with reference audio is refused (runtime/voice.h).
class EngineSpeech final : public EnginePipeline {
 public:
  using EnginePipeline::EnginePipeline;
  VoiceCache& voices() { return voices_; }
  const VoiceCache& voices() const { return voices_; }

 private:
  VoiceCache voices_;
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
