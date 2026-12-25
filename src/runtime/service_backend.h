// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
// Internal model adapter: stable request owners and explicit cooperative
// selection/retirement state. Implementations are split at the driver seam.
#ifndef LLMP_RUNTIME_SERVICE_BACKEND_H_
#define LLMP_RUNTIME_SERVICE_BACKEND_H_
#include <array>
#include <chrono>
#include <cstdint>
#include <expected>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "base/check.h"
#include "base/trace.h"
#include "base/xxh3.h"
#include "execution/sampling.h"
#include "runtime/cohort_capacity.h"
#include "runtime/engine_vision.h"
#include "runtime/image_wave_policy.h"
#include "runtime/media_worker.h"
#include "runtime/metrics.h"
#include "runtime/prefill.h"
#include "runtime/service_request.h"
#include "runtime/warm_jobs.h"
#include "scheduler/cohort_schedule.h"
namespace llmp::runtime::service_detail {
inline constexpr std::uint32_t kMinServingSharedPrefixTokens = 64;
inline constexpr std::uint32_t kMinInFlightPrefixTokens = 256;

inline std::uint32_t ServingPrefixBoundary(std::uint32_t prefix_boundary) noexcept {
  return prefix_boundary >= kMinServingSharedPrefixTokens ? prefix_boundary : 0U;
}

// A chat turn's record in the node's release ledger (M6 R4, B2c), from its
// admission until its retirement publishes it, a yield parks it, or it is
// dropped; and the lineage handle its admission returned (the
// `llmp-continuation` header). A cohort member and a serial turn hold one
// alike (NodeBackend::AdmitRetention, RetireRetention).
struct TurnRetention {
  std::optional<RequestId> id;
  std::optional<std::string> handle;
  // R5b3: the room its entry snapshot may take (the retained-state cap),
  // when the turn publishes on a snapshot contract's model; 0: none. Each
  // fresh generation the turn begins (again, after a preemption or a
  // yield before it) wants its capture from this.
  std::uint64_t snapshot_room = 0;
};

// The dispatcher queries both interfaces on the same backend instance.
// NOLINTNEXTLINE(misc-multiple-inheritance)
class NodeBackend final : public api::Backend, public api::CooperativeBackend {
  class ChatWork final : public api::CooperativeBackend::Work {
   public:
    // kMedia: its video is decoded and fitted by the media worker (slice
    // P5b); it has no prompt session until that is done (CollectFittedMedia).
    enum class Stage { kMedia, kPrompt, kGeneration, kOutput, kDone };
    ChatWork(NodeBackend& owner, Llm& model, Llm::Branch& branch, std::size_t slot,
             const api::ChatRequest& request, api::Exchange& exchange, ChatPrompt rendered,
             Floors floors, std::uint64_t swap_bytes,
             std::shared_ptr<api::LiteralOutput> literal = nullptr)
        : owner(owner),
          model(model),
          branch(branch),
          slot(slot),
          request(request),
          exchange(exchange),
          rendered(std::move(rendered)),
          floors(floors),
          swap_bytes(swap_bytes),
          output(model, exchange, this->rendered.reasoning, this->rendered.tools,
                 this->rendered.output_charge),
          literal(std::move(literal)) {
      const std::size_t p_bound = std::min<std::size_t>(
          ServingPrefixBoundary(this->rendered.prefix_boundary), this->rendered.tokens().size());
      if (p_bound > 0) {
        base::Xxh3 p_hasher;
        p_hasher.Update(std::as_bytes(std::span(this->rendered.tokens().data(), p_bound)));
        cached_prefix_hash = p_hasher.Finish64();
        if (cached_prefix_hash == 0) cached_prefix_hash = 1;
        cached_prefix_tokens = static_cast<std::uint32_t>(p_bound);
      }
      options.max_tokens = this->rendered.max_tokens;
      options.stop = this->literal == nullptr || !request.ignore_eos;
      options.principal_scope = request.principal_scope;
      this->branch.set_principal_scope(request.principal_scope);
      if (this->rendered.tools) options.tool_sampling = this->rendered.tools->sampling;
      if (this->rendered.grammar) options.grammar_constraint = this->rendered.grammar;
      if (this->literal == nullptr) options.extra_stops = model.ChatStops();
      if (request.modifiers.active()) options.modifiers = &request.modifiers;
      options.sampling = SamplingOf(request, model);
      if (options.sampling) {
        options.seed = request.seed.value_or(RandomSeed());
      }
      if (this->literal == nullptr)
        options.prepare_output = [this](std::uint32_t tokens) {
          return output.PrepareUnit(tokens);
        };
      options.on_unit = [this] { this->exchange.Generated(); };  // /metrics' TTFT and ITL
      options.on_tokens = [this](std::span<const std::int32_t> fresh) {
        if (!FundTokens(true)) {
          return false;
        }
        if (this->literal == nullptr) {
          return output.Push(fresh);
        }
        bool said = false;
        const bool sent = this->literal->Push(fresh, [this, &said](std::string_view piece) {
          said = true;
          return this->exchange.Content(piece);
        });
        return sent && (said || this->exchange.Continue());
      };
      if (this->literal == nullptr && request.chat_logprobs) {
        output.ScoreInto(options, *request.chat_logprobs,
                         static_cast<std::size_t>(owner.memory_->capacity()));
      }
      if (this->literal != nullptr && this->literal->score_generation()) {
        options.on_logits = [this](std::int32_t id, std::span<const float> row) {
          return this->literal->GeneratedRow(id, row) && this->exchange.Continue();
        };
        // A plain step may score its row on the device instead (T6a-3).
        if (const auto top = this->literal->generated_top();
            top && *top <= execution::kSampleTopMost) {
          options.on_scores = [this](std::int32_t id, const execution::TokenScores& scores) {
            return this->literal->GeneratedRow(id, {}, &scores) && this->exchange.Continue();
          };
          options.score_top = *top;
        }
      }
    }
    ~ChatWork() override {
      base::Check(retired, "a cooperative chat owner was freed before retirement");
      // Every path that neither retired nor parked its record (refused,
      // failed before retirement) leaves the ledger here (M6 R4).
      if (retention.id) {
        owner.DropRetention(*retention.id);
        // Its entry snapshot (R5b3) is no one's either.
        model.DropEntrySnapshot(branch);
      }
    }
    ChatWork(const ChatWork&) = delete;
    ChatWork& operator=(const ChatWork&) = delete;
    ChatWork(ChatWork&&) = delete;
    ChatWork& operator=(ChatWork&&) = delete;
    bool terminal() const override {
      return cancelled || yielding || error.has_value() || stage == Stage::kDone ||
             (generation_session != nullptr && generation_session->done() &&
              (literal != nullptr || output.done()));
    }
    void Cancel() override {
      cancelled = true;
      yielding = false;  // cancelled, it ends; it does not continue
    }
    // Yields a generation under way that is not set aside or waiting for
    // capacity (its continuation is its generation so far), or output not
    // yet delivered (host-only: its continuation finishes it).
    bool Yield() override {
      if ((generation_session == nullptr && stage != Stage::kOutput) ||
          (generation_session && generation_session->done() && output.done()) ||
          generation.tokens.empty() || wait != CapacityWait::kNone || resume || error ||
          cancelled) {
        return false;
      }
      yielding = true;
      return true;
    }
    // Pauses for another model only while device work remains: a member
    // whose generation is complete has only its output to deliver, host-only
    // work that needs no residency, so it finishes in this cohort (or yields
    // its place to a slow reader, Yield) instead of carrying a continuation.
    bool YieldForSwitch() override {
      // A member whose video is still decoding (kMedia) finishes its fit in
      // this cohort first: a pause would cancel the decode for its next turn
      // to start over.
      if (terminal() || stage == Stage::kOutput || stage == Stage::kMedia ||
          (generation_session != nullptr && generation_session->done())) {
        return false;
      }
      if (generation.tokens.empty() && prompt_session != nullptr &&
          prompt_session->remaining_rows() == 0) {
        // The final prefill head may already exist while its checkpoint
        // is still owed. Complete that boundary and choose its anchor
        // before pausing; otherwise cancelling would discard the head
        // and an equal-history resume could recompute a different one.
        return false;
      }
      yielding = true;
      model_paused = true;
      return true;
    }

    bool FundTokens(bool granted) {
      const std::uint64_t held =
          (generation.tokens.capacity() + resume_tokens.capacity()) * sizeof(std::int32_t);
      if (auto refused = FundHistory(token_charge, *owner.memory_, held, granted)) {
        error = std::move(refused);
        return false;
      }
      return true;
    }

    NodeBackend& owner;
    Llm& model;
    Llm::Branch& branch;
    const std::size_t slot;
    const api::ChatRequest& request;
    api::Exchange& exchange;
    const ChatPrompt rendered;
    const Floors floors;
    const std::uint64_t swap_bytes;
    std::uint64_t cached_prefix_hash = 0;
    std::uint32_t cached_prefix_tokens = 0;
    // Cohort-level in-flight prefix leader/follower (BP-19): while waiting
    // for an earlier-admitted leader to publish a shared prefix of length
    // `prefix_wait_tokens`, this follower stays unselected in Phase::kReuse.
    // Identified by monotonic `admitted` id (never a raw pointer).
    std::uint64_t prefix_leader_admitted = 0;
    std::uint32_t prefix_wait_tokens = 0;
    base::Xxh3Digest prefix_wait_digest{};
    std::vector<base::Xxh3Digest> failed_prefix_digests;
    ChatOutput output;
    std::shared_ptr<api::LiteralOutput> literal;
    GenerateOptions options;
    Generation generation;
    std::unique_ptr<Llm::PromptSession> prompt_session;
    std::unique_ptr<Llm::GenerationSession> generation_session;
    std::optional<api::Error> error;
    Stage stage = Stage::kPrompt;
    std::uint32_t reused = 0;
    // Its retention ledger record from admission (M6 R4), until its
    // retirement publishes, parks it (a yield) or the frame drops it.
    TurnRetention retention;
    // Resumed only to finish its output (BeginWork): it runs no native
    // work, so its branch holds no state of its own to publish.
    bool output_only = false;
    bool cancelled = false;
    bool yielding = false;      // yields its place (Yield): retired with a continuation
    bool model_paused = false;  // prompt or generation paused for another model
    bool native_touched = false;
    bool retired = false;
    // Its execution report (M6 P4b; the response's `llmp` "execution"): it
    // took part in a device unit while another model's step was in flight
    // on the device (concurrent, or an earlier turn of it did), or it was
    // set aside for another model's turn (time-sliced).
    bool concurrent = false;  // an earlier turn's (ChatResume)
    bool ran_beside = false;  // this turn's (NodeBackend::MarkBeside)
    bool time_sliced = false;
    bool Concurrent() const { return concurrent || ran_beside; }
    // Its breakdown's accounting (M6 S2; Exchange::Paged, Computed,
    // Preempted): its branch's paging before the unit under way, whether it
    // takes part in that unit, and when a preemption set it aside.
    Llm::Branch::Paged paged_before;
    bool in_unit = false;
    std::optional<Clock::time_point> preempted_at;
    // State capacity (cohort_capacity.h): admission order, whether it
    // waits, the refusal it fails with if it cannot fit alone, and after a
    // preemption mid-generation, the tokens its state is rebuilt from (the
    // prompt and every generated token but the unprocessed anchor).
    std::uint64_t admitted = 0;
    // The schedule's counters (cohort_schedule.h): while it prefills, the
    // other prompt units since its own last; while it generates, the prompt
    // units since its last wave.
    std::uint32_t passed = 0;
    std::uint32_t waited = 0;
    double waited_seconds = 0.0;
    CapacityWait wait = CapacityWait::kNone;
    std::string refusal;
    bool resume = false;
    bool continued = false;      // original cached-token usage survives a prompt pause too
    bool reuse_counted = false;  // its turn's reuse is in /metrics (Llm::CountTurnReuse)
    // Its turn's first reuse, kept when a preemption mid-prompt begins it
    // again (the new session would reuse the rows this turn ran).
    std::optional<std::uint32_t> turn_reuse;
    bool switch_restore = false;  // restore generating peers before resuming their wave
    std::vector<std::int32_t> resume_tokens;
    MemoryCharge token_charge;
    // A vision LLM's images (D-129): each fitted on the host at Start, their
    // rows encoded on the device (one invocation an image, beneath the
    // cohort's lease) before the member's first prompt unit
    // (EncodePendingMedia: media_pending until then) into `media_rows`, which
    // its media prompt session reads; all charged to the request memory.
    std::vector<VisionImage> media_images;
    std::vector<std::vector<float>> media_rows;
    std::vector<Llm::PromptMedia> media;
    bool media_pending = false;
    MemoryCharge media_charge;
    // Its fit on the media worker (Stage::kMedia), what that fit plans, and
    // the largest decode's peak, charged until the job is done.
    std::shared_ptr<MediaWorker::Job> media_job;
    MediaFitPlan media_plan;
    MemoryCharge media_decode;
  };
  static_assert(kCohortSlots == Llm::kMaxBranches);

 public:
  // `memory`: the request memory (intake_limits.h), which the chat route
  // shares; renderings, tokenizations and literal scores are charged to it.
  NodeBackend(Server& server, const config::NodeConfig& config,
              std::shared_ptr<RequestMemory> memory, std::FILE* log, HangLadder* ladder = nullptr);

  // Chat and literal requests share funded independent slots. Unsupported
  // models retain their ordinary entry points.
  api::CooperativeBackend* cooperative() override;

  bool Supports(const api::CooperativeBackend::Request& request) const override;

  std::expected<std::unique_ptr<api::CooperativeBackend::Work>, api::Error> Start(
      const api::CooperativeBackend::Request& request, api::Exchange& exchange) override;

  std::expected<api::CooperativeBackend::Unit, std::string> NextUnit(
      std::span<api::CooperativeBackend::Work* const> work) override;

  std::expected<void, std::string> Advance(
      std::span<api::CooperativeBackend::Work* const> work) override;

  api::CooperativeBackend::Retirement Retire(api::CooperativeBackend::Work& work) override;

  // Whether a request for `model` may join the running cohorts as a lane
  // of its own (M6 P4b): its model is an active LLM, and so is every running
  // lane's (an activation that would send one out never runs beside them).
  bool Concurrent(std::string_view model) const override;
  // How many lanes' units queued a step while another lane's step was still
  // on the device (overlapped lanes, M6 P4c; PagedNode::concurrent_steps).
  // A nested unit that only drained output, or began after the outer step
  // had finished, does not count.
  std::uint64_t overlapped_units() const { return overlapped_units_; }
  // Tests: the starvation bound (D-102; config client.starvation_bound_seconds),
  // a chat work's calibrated wait (its scheduler::ScheduledMember::
  // waited_seconds), and the calibrated unit time a deferred request has been
  // held in the queue for other lanes' prompts (Start, M6 P4e).
  void set_starvation_bound_seconds(double seconds) { starvation_bound_seconds_ = seconds; }
  static double WaitedSeconds(const api::CooperativeBackend::Work& work);
  static double HeldSeconds(const std::shared_ptr<api::CooperativeBackend::Prepared>& prepared);

  void SetRealtimePinnedModels(std::vector<std::string> models) override;
  std::vector<api::ModelInfo> Models() const override;
  std::optional<RegistrationRefusal> CheckRegistrationReady(std::string_view model) const override;
  std::size_t PendingRegistrations() const override;

  std::expected<api::Completion, api::Error> Complete(const api::ChatRequest& request,
                                                      api::Exchange& exchange) override;

  std::expected<api::Completion, api::Error> Resume(const api::ChatRequest& request,
                                                    api::Exchange& exchange,
                                                    const api::Yielded& from) override;

  // A chat request on the serial path, from its rendering, or continuing
  // from where it yielded its place (`resume`).
  std::expected<api::Completion, api::Error> SerialChat(Llm& l, const api::ChatRequest& request,
                                                        api::Exchange& exchange,
                                                        ChatPrompt rendered,
                                                        const ChatResume* resume);

  std::expected<api::Completion, api::Error> Complete(const api::CompletionRequest& request,
                                                      api::Exchange& exchange) override;

  std::expected<std::string, api::Error> InspectTokens(const api::ChatRequest& request,
                                                       const api::CompletionRequest* raw,
                                                       bool decode) override;
  std::expected<std::uint32_t, api::Error> CountTokens(const api::ChatRequest& request) override;

  // Closes a lineage handle in the node's retention entries (D-148).
  void CloseContinuation(std::string_view scope, std::string_view handle) override;
  // A chat-shaped request is tracked in the retention ledger from its
  // arrival (ServingRetention::Track, M6 B2b).
  void Arrived(const std::shared_ptr<const api::Arrival>& arrival) override;

  std::expected<api::RerankResult, api::Error> Rerank(const api::RerankRequest& request,
                                                      api::Exchange& exchange) override;
  std::size_t RerankBatchCapacity(std::string_view model) override;
  std::vector<std::expected<api::RerankResult, api::Error>> RerankBatch(
      std::span<const api::RerankRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override;
  std::expected<api::ModerationResult, api::Error> Moderate(const api::ModerationRequest& request,
                                                            api::Exchange& exchange) override;
  std::size_t ModerationBatchCapacity(std::string_view model) override;
  std::vector<std::expected<api::ModerationResult, api::Error>> ModerateBatch(
      std::span<const api::ModerationRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override;
  std::expected<api::SystemOneResult, api::Error> Decide(const api::SystemOneRequest& request,
                                                         api::Exchange& exchange) override;
  std::size_t DecisionBatchCapacity(std::string_view model) override;
  bool SupportsDecisionAttentionLayout(std::string_view model) const override;
  std::vector<std::expected<api::SystemOneResult, api::Error>> DecideBatch(
      std::span<const api::SystemOneRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override;

  std::expected<api::EmbeddingResult, api::Error> Embed(const api::EmbeddingRequest& request,
                                                        api::Exchange& exchange) override;
  std::size_t EmbeddingBatchCapacity(std::string_view model) override;
  std::vector<std::expected<api::EmbeddingResult, api::Error>> EmbedBatch(
      std::span<const api::EmbeddingRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override;

  std::expected<api::ImageGenerationResult, api::Error> GenerateImages(
      const api::ImageGenerationRequest& request, api::Exchange& exchange) override;
  std::size_t ImageBatchCapacity(std::string_view model) override;
  // The most images one wave of `image` takes (its batch capacity, under the
  // measurement diagnostic's cap).
  std::size_t ImageWaveCapacity(const Image& image) const;
  std::vector<std::expected<api::ImageGenerationResult, api::Error>> GenerateImagesBatch(
      std::span<const api::ImageGenerationRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override;

  std::expected<std::vector<std::uint8_t>, api::Error> SynthesizeSpeech(
      const api::AudioSpeechRequest& request, api::Exchange& exchange) override;
  std::size_t SpeechBatchCapacity(std::string_view model) override;
  std::vector<std::expected<std::vector<std::uint8_t>, api::Error>> SynthesizeSpeechBatch(
      std::span<const api::AudioSpeechRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override;

  std::size_t TranscriptionBatchCapacity(std::string_view model) override;
  std::vector<std::expected<api::AudioTranscriptionResult, api::Error>> TranscribeAudioBatch(
      std::span<const api::AudioTranscriptionRequest* const> requests,
      std::span<api::Exchange* const> exchanges) override;
  std::expected<api::AudioTranscriptionResult, api::Error> TranscribeAudio(
      const api::AudioTranscriptionRequest& request, api::Exchange& exchange) override;

  std::expected<std::vector<std::byte>, api::Error> GenerateVideo(
      const api::VideoJobRequest& request, api::Exchange& exchange) override;

  void AfterResponse() override;

  // Between units and while idle: idle conversations past their retention
  // or the spill budget, and memory pressure from outside (Server::Maintain).
  void Maintain() override;
  // While idle: the resident model's deferred prewarm (M6 P5;
  // Server::RunDeferredPrewarm), stopping at the first arrival.
  void WhileIdle(const std::function<bool()>& arrived) override;
  // Each served LLM's series (registered here once it is served), copied
  // from its counts, and the node's (docs/runtime-serving.md#metrics).
  void SampleMetrics(metrics::Metrics& metrics) override;
  std::map<std::string, std::uint64_t> ResidentWeights() override;
  // The node's status, the admission what-if, the eviction explanations
  // and the M_state control (M6 D1; node_diagnostics.h).
  std::expected<std::string, api::Error> Diagnose(
      std::string_view query, std::string_view body,
      std::span<const ModelPriority> priorities) override;
  std::expected<std::string, api::Error> DiagnoseScoped(std::string_view query,
                                                        std::string_view body,
                                                        std::span<const ModelPriority> priorities,
                                                        std::string_view principal_scope) override;
  // Explicit warm jobs (D-041, M6 W2; warm_jobs.h): their routes are
  // Diagnose's; the idle driver steps them (Server::Warm).
  std::optional<std::chrono::milliseconds> WarmDue() override;
  void WarmStep() override;
  void WarmYielded() override;
  bool healthy() const override;
  std::string failure() const override;
  // Whether `work`'s video is still on the media worker (its job not yet
  // done), for tests and diagnostics; false for any other work.
  static bool DecodingMedia(const api::CooperativeBackend::Work& work);
  // Whether the member waits on the media worker's fit, finished or not: only
  // the driver's next unit ends it (for tests).
  static bool AwaitingMedia(const api::CooperativeBackend::Work& work);
  std::expected<api::ReleaseReport, std::string> ReleaseWorkingSet(
      std::string_view reason = "manual") override;
  // Tests: `work` (a chat member) set aside as the capacity policy's
  // preemption sets it (WaitForCapacity), then begun again as when its
  // peers finish (Rebalance).
  void PreemptForTest(api::CooperativeBackend::Work& work);

 private:
  struct Classification;
  void Classify(std::span<Classification> members);
  struct Lane;
  Status AdvancePrefillWave();
  // NextUnit and Advance for one lane (lane_), its members `work`.
  std::expected<api::CooperativeBackend::Unit, std::string> LaneUnit(
      std::span<api::CooperativeBackend::Work* const> work);
  std::expected<void, std::string> AdvanceLane(
      std::span<api::CooperativeBackend::Work* const> work);
  // Advance's unit for `lane` (its selection loaded), with its accounting.
  std::expected<void, std::string> AdvanceOne(Lane& lane);
  // Overlapped lanes (M6 P4c): overlap_[i]'s unit, and the units of the
  // lanes after it begun beside it. Lane i's unit runs with a step hook
  // (PagedNode::ScopedStepOverlap): once its first device step is queued
  // and in flight on its model's stream, before the driver waits for it,
  // the hook runs lane i+1's unit (and so on), so the lanes' steps run on
  // the GPU together, each on its own stream over its own workspace; while
  // lane i's step is still in flight after them, the lanes after it go on
  // with their next device units (ReselectBeside), so a faster model is not
  // held to a slower one's pace (the slowest lane is overlap_'s first). A
  // unit that queues no step (host-only, or a node without its own driver
  // thread) leaves the next lane's to run after it.
  std::expected<void, std::string> AdvanceOverlapped(std::size_t i);
  // Selects overlap_[i..]'s next units again, each held in its lane: false
  // (nothing held) unless every one is device work that runs now.
  bool ReselectBeside(std::size_t i);
  // The members of overlap_[from, to) that took part in their lanes' last
  // units (in_unit): they ran beside another model's step in flight.
  void MarkBeside(std::size_t from, std::size_t to);
  // After a unit of `seconds` wall time: the members of left_out_'s lanes,
  // and a request held in the queue (held_), wait the unit's calibrated
  // time more (unit_aged_seconds_), as a cohort's members wait for each
  // other's units; the lanes that ran aged their own members as they ran.
  void AgeLanes(double seconds);

  // Image waves' measured costs by output size (GenerateImagesBatch).
  ImageWavePolicy wave_policy_;

  std::uint64_t SwapBytes(Llm& model) const;

  // Reports a completed unit of `seconds` to its lane's members' exchanges
  // (M6 S2): a swap unit as paging (swap_paging_'s bytes), a device unit as
  // compute for the members that took part, and any member's own state
  // spilled or restored during it as paging (not compute).
  void AccountUnit(std::span<api::CooperativeBackend::Work* const> members, bool swap,
                   double seconds);
  // The serial path's: the ActivateFor begun at `began` as the request's
  // paging, if it swapped.
  void ReportSwap(api::Exchange& exchange, Clock::time_point began) const;

  Status CheckCohort(std::span<api::CooperativeBackend::Work* const> work) const;

  bool PairLost();
  bool PairRefused(const std::string& reason);
  Status SelectCohort();

  // BP-19: coordinates in-flight shared-prefix leaders/followers inside
  // lane_ without holding any lock across GPU/disk waits. Populates `held`
  // with followers that stay unselected in Phase::kReuse until their leader
  // publishes (or falls back if cancelled/failed).
  void CoordinatePrefixLeaders(std::span<api::CooperativeBackend::Work* const> work,
                               std::vector<bool>& held);

  static std::expected<std::unique_ptr<Llm::PromptSession>, std::string> WorkPrompt(
      ChatWork& frame);

  // A vision LLM's request (D-129): its images fitted on the host and their
  // rows' storage charged to the request memory, before its prompt session.
  std::optional<api::Error> FitMedia(const VisionLlm& model, const ChatPrompt& rendered,
                                     std::vector<VisionImage>& images,
                                     std::vector<std::vector<float>>& rows,
                                     std::vector<Llm::PromptMedia>& media, MemoryCharge& charge,
                                     const std::function<bool()>& cancelled);
  // Every cohort member's images not yet encoded, encoded (one invocation
  // an image) beneath the cohort's lease before its next device unit. A
  // failure fails those members alone (503 for room, after one relief).
  Status EncodePendingMedia();
  // A member's fit on the media worker (slice P5b): planned and charged
  // here, run there. The members whose fits are done begin their prompts
  // (CollectFittedMedia, between units, on the driver).
  std::optional<api::Error> SubmitMedia(ChatWork& frame, const VisionLlm& model);
  void CollectFittedMedia();
  // The rest of Start once a member's media are fitted: its prompt session
  // (or its output alone, for a continuation with nothing left to generate).
  static std::optional<api::Error> BeginWork(ChatWork& frame);

  static Status BeginChatGeneration(ChatWork& frame);

  // State capacity (cohort_capacity.h; docs/runtime-serving.md#state-
  // capacity-in-a-cohort). The cohort as the policy sees it, and back.
  Cohort Snapshot() const;
  void Apply(const Cohort& cohort);

  // Within Advance, the cohort selected: members whose unit the state's
  // capacity refused (each with its `refusal`, its state usable and its
  // completed prefix kept) wait, fail if they cannot fit alone, or free
  // the youngest waiter's state when no member could otherwise go on.
  void WaitForCapacity(std::span<ChatWork* const> refused);

  // A serial request runs alone, as a cohort of one: refused for capacity,
  // it has the node's reclaim order free what its unit asked for (plans,
  // graphs, idle conversations spilled) and runs again.
  Llm::CapacityReclaim SerialReclaim(Llm& model);
  // A request's room for non-state work (Llm::RoomReclaim), serial or a
  // cohort member's prompt unit: idle state relieved by the reclaim order.
  Llm::RoomReclaim SerialRoom(const Llm& model);

  // Positions only (D-014).
  void RefusedAlone(const Llm& model);

  // A serial request's lease on `model` (Server::InRequest). Refused for
  // room before it opened (the default slot's initial state could not be made
  // resident; `body` never ran, nothing is held), it has the node's reclaim
  // order free what it fell short and opens again, while relief makes that
  // room. `refused` is true when it still could not open: a capacity refusal
  // to answer 503, not a failure of the node. Any other failure is returned
  // as it is.
  Status InRequestRelieving(Llm& model, const std::function<Status()>& body,
                            api::Exchange& exchange, bool& refused);

  // Frees a waiting member's state between its completed units: its
  // sessions end at their completed prefix, the host keeps the tokens to
  // rebuild it from, and its state is discarded (Branch::Clear). It begins
  // again once no other member can run (Rebalance).
  void Preempt(ChatWork& frame);

  // After a unit or a retirement: when no member can go on, waiting
  // members retry, or the oldest preempted one begins its prompt again
  // (host-only; its first unit reuses or clears the branch as usual).
  void Rebalance();

  // What a prompt of `tokens` on `branch` has yet to take of the budget:
  // its state through its tokens and its first step, less what the branch
  // holds now (continued, or cleared for it).
  static std::expected<std::uint64_t, std::string> PromptStateToCome(const Llm& model,
                                                                     const Llm::Branch& branch,
                                                                     std::size_t tokens);

  void Fail(std::string what);

  // The cohort's members' and the serial request's state positions over
  // what the model's slots hold: vLLM's KV-cache usage fraction.
  double KvCacheUsage(const Llm& model) const;

  // The unit NextUnit selected, as a trace span over its Advance (D-147;
  // serving_trace.cc): nothing unless a capture records, and off only an
  // inline load and branch.
  base::trace::Scope TraceUnit() const {
    if (!base::trace::Enabled()) return {};
    return TracedUnit();
  }
  base::trace::Scope TracedUnit() const;

  // Collects ready activation receipts without draining outstanding work.
  void CollectSwaps();

  // Makes `m` resident for requests' work (Server::Activate; D-102,
  // recovery first): nothing, or the error those requests get. A swap whose
  // hung work was cancelled waits for the cancellation to drain (when it
  // does not, rung 3: a HungFailure); a node that cannot go on fails the
  // service (`what` names the model); otherwise only these requests fail,
  // with a 503 to retry.
  std::optional<api::Error> ActivateFor(Served& m, std::string_view what);
  // D-102's hang recovery, rung 2: a unit's work hung and its cancellation
  // drained (the node's waits flag it). The requests that needed it fail
  // with a 503 to retry, and the model is reset in place (Server::
  // RecoverModel); when that cannot be done, rung 3 (the ladder's last
  // resort restarts the process). `what` names the work.
  api::Error RecoverFromHang(Served& m, std::string_view what);
  // After a hang's cancellation (rung 1), the driver waits until it drained
  // (the ladder watches again: the driver moved and nothing the work
  // submitted is still in flight) before it frees or reuses anything the
  // work touched. False when it did not drain within its grace: the ladder
  // entered rung 3 (whose last resort exits; a test's returns).
  bool AwaitDrained();
  static api::Error HungFailure();
  // A cooperative unit's hang (rung 2 in a cohort): every member fails with
  // a 503; the model is reset once the last of them retires (Retire), after
  // a fence of its stream proves their native references retired.
  std::expected<void, std::string> HangCohort(std::string_view what);

  void DropRetention(RequestId id) {
    if (auto* retention = server_.retention_entries()) retention->Drop(id);
  }
  // A chat turn's admission (lookup, of the record its arrival made when
  // `arrival` was tracked; a resumption takes back the record its yield
  // parked) and retirement (publication, or a yield's parked record) in the
  // node's retention entries (M6 R4, B2b), into `record`: one code for a
  // cohort member (its branch) and a serial turn (the default branch, B2c).
  // `literal`: a literal prompt (no entries); `output_only`: the turn ran
  // no native work, so its branch holds no state of its own to publish.
  void AdmitRetention(Llm& model, Llm::Branch& branch, const api::ChatRequest& request,
                      const ChatPrompt& rendered, bool literal, const api::Yielded* resume,
                      const api::Arrival* arrival, TurnRetention& record);
  void RetireRetention(Llm& model, Llm::Branch& branch, const ChatPrompt& rendered,
                       bool output_only, TurnRetention& record, bool publishes,
                       const std::shared_ptr<api::Yielded>& yielded);
  void AdmitRetention(ChatWork& frame, const api::Yielded* resume, const api::Arrival* arrival) {
    AdmitRetention(frame.model, frame.branch, frame.request, frame.rendered,
                   frame.literal != nullptr, resume, arrival, frame.retention);
  }
  void RetireRetention(ChatWork& frame, bool publishes,
                       const std::shared_ptr<api::Yielded>& yielded) {
    RetireRetention(frame.model, frame.branch, frame.rendered, frame.output_only, frame.retention,
                    publishes, yielded);
  }
  std::string_view ResolveModelName(std::string_view requested) const;
  Server& server_;
  const config::NodeConfig& config_;
  // The warm jobs' node: a model's refusal and its steps, over server_.
  class WarmOnNode final : public WarmNode {
   public:
    explicit WarmOnNode(NodeBackend& backend) : backend_(backend) {}
    std::optional<api::Error> Refusal(std::string_view model) override;
    std::expected<WarmStepReport, std::string> Step(std::string_view model,
                                                    std::uint64_t chunk_bytes) override;
    std::expected<bool, std::string> WarmConversation(
        std::string_view model, std::string_view conversation_handle,
        std::string_view principal_scope = {}) override;

   private:
    NodeBackend& backend_;
  };
  WarmJobs warm_;
  WarmOnNode warm_node_{*this};
  double starvation_bound_seconds_ = scheduler::kDefaultStarvationBoundSeconds;
  std::shared_ptr<RequestMemory> memory_;  // the request memory (intake_limits.h)
  std::FILE* log_;
  HangLadder* ladder_ = nullptr;
  // /metrics' swaps (SampleMetrics copies them): completed activations,
  // their seconds and the bytes they read (SwapParts).
  std::uint64_t swaps_ = 0;
  metrics::Histogram swap_seconds_{metrics::kSwapBuckets};
  std::uint64_t swap_read_bytes_ = 0;
  // The LLM a serial request runs on its default branch (KvCacheUsage).
  const Llm* serial_ = nullptr;
  // Each list entry is prepaid with its receipt; a pending entry survives
  // only while that activation owns unfinished work. Completed ones drain
  // between units, responses and activations, without a fixed count cap.
  std::list<SwapParts> pending_swaps_;
  // The last ActivateFor's paging (M6 S2): a swap's restore time and bytes;
  // all zero when it found the model resident or failed.
  api::Paging swap_paging_;
  std::string failure_;  // a node failure: the service stops
  // Concurrent cohorts (M6 P4b, D-144): one lane per model with members,
  // each its model's cohort, batched apart from every other model's. A
  // second lane forms only for a model already active beside the running
  // ones (Concurrent); the lanes' units interleave, one model's completed
  // unit then another's (NextUnit's rotation), each lane holding its own
  // request on its model's stream and its own workspace between them.
  // A lane's unit as NextUnit selected it, held while another lane's unit
  // is selected or runs (overlapped lanes, M6 P4c).
  struct Selection {
    ChatWork* prompt = nullptr;
    std::array<ChatWork*, Llm::kMaxBranches> prefill{};
    std::size_t prefill_count = 0;
    std::vector<ChatWork*> decode;
    std::vector<ChatWork*> output;
    bool swap = false;
    bool media_wait = false;
  };
  // The current selection (the selected_ members), taken and reset; and a
  // held one put back in its place.
  Selection TakeSelection();
  void PutSelection(Selection&& selection);
  struct Lane {
    Llm* model = nullptr;
    std::uint16_t pair_session = 0;
    Selection selected{};         // its unit while overlapped lanes are selected
    double expected_seconds = 0;  // that unit's (NextUnit): the slowest runs outermost
    std::array<ChatWork*, Llm::kMaxBranches> cohort{};
    bool native_touched = false;
    // A hang left its model to reset once its members retire (HangCohort),
    // per lane: overlapped lanes' cohorts may both hang in one unit.
    bool hang_reset = false;
    // The queue's head found no memory for a request slot: it waits until a
    // member retires (Start, Retire).
    MemoryWait memory_wait{};
  };
  // The lane of `model`, or null; LaneFor makes one (Server::BeginLane),
  // and DropEmptyLane drops one with no member left (Server::EndLane).
  Lane* FindLane(const Llm& model);
  Lane* LaneFor(Llm& model);
  // Another model's lane has a member whose prompt is still to run (and
  // runs now: not waiting for state capacity): a request for `model` waits
  // to be admitted until it has run (Start, M6 P4e).
  bool OtherLanePromptWaits(const Llm& model) const;
  void DropEmptyLane(Lane& lane);
  // `work` split by lane: each lane's members, in `work`'s order.
  std::expected<void, std::string> SplitLanes(std::span<api::CooperativeBackend::Work* const> work);
  std::list<Lane> lanes_;  // stable addresses: lane_ and the members' lanes point into it
  // The lane the current call works on: NextUnit's choice for Advance, or
  // Start's and Retire's member's.
  Lane* lane_ = nullptr;
  // Each lane's members in this unit's `work` (SplitLanes), by lane.
  std::vector<std::pair<Lane*, std::vector<api::CooperativeBackend::Work*>>> split_;
  // The lane whose unit ran last (the rotation's place).
  const Lane* last_lane_ = nullptr;
  // The lanes whose units the next Advance runs overlapped (M6 P4c; NextUnit
  // selects them when two or more lanes have a unit that runs now), the
  // longest expected unit first (then split_'s order), each with its
  // selection held; empty: lane_'s unit alone.
  std::vector<Lane*> overlap_;
  // The lanes with work NextUnit left out of the next unit: their members
  // age by that unit's calibrated time (AgeLanes).
  std::vector<const Lane*> left_out_;
  // The next unit's calibrated time, as its lanes' members aged each other
  // (the cohort's accounting: max of the measured wave and its rows at the
  // model's recompute_ms_per_token; the longest of the lanes'), none if it
  // ran no device work; and whether it is a lane's activation (a swap,
  // which ages the lanes left out by its measured time).
  double unit_aged_seconds_ = 0;
  bool unit_swap_ = false;
  // The preparation of the request Start deferred for another lane's
  // prompt (OtherLanePromptWaits) since the last unit: it is the route
  // queue's head, and its held wait (ChatPrepared::held_seconds) grows by
  // each unit's calibrated time (AgeLanes). Weak: the request owns it, and
  // a request that leaves the queue takes its wait with it.
  std::weak_ptr<api::CooperativeBackend::Prepared> held_;
  // overlapped_units()'s count (tests and measurements).
  std::uint64_t overlapped_units_ = 0;
  ChatWork* selected_prompt_ = nullptr;
  std::array<ChatWork*, Llm::kMaxBranches> selected_prefill_{};
  std::size_t selected_prefill_count_ = 0;
  std::vector<ChatWork*> selected_decode_;
  std::vector<ChatWork*> selected_output_;
  std::uint64_t admissions_ = 0;
  bool selected_swap_ = false;
  // Fits members' videos off the driver (slice P5b); made with the first.
  std::unique_ptr<MediaWorker> media_worker_;
  // This unit only waits for a member's media fit (nothing else can run).
  bool selected_media_wait_ = false;
};
}  // namespace llmp::runtime::service_detail
#endif  // LLMP_RUNTIME_SERVICE_BACKEND_H_
