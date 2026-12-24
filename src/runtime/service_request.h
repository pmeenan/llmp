// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
// Paid request rendering, output framing and continuation ownership shared
// by the serial and cooperative service adapters.
#ifndef LLMP_RUNTIME_SERVICE_REQUEST_H_
#define LLMP_RUNTIME_SERVICE_REQUEST_H_
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat/media_intake.h"
#include "runtime/api_server.h"
#include "runtime/completion_tokens.h"
#include "runtime/engine_vision.h"
#include "runtime/prefix_key.h"
#include "runtime/serving.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime::service_detail {
inline constexpr std::uint64_t kExtentBytes = std::uint64_t{2} << 20U;
// The reclaim log's name for an image encoder's refused room (both paths).
inline constexpr std::string_view kEncoderRefused = "an image encoder's room refused";
void Say(std::FILE* log, std::string_view text);
api::Error Failure(int status, std::string message, std::string code = {}, std::string param = {});

std::optional<api::Error> FundHistory(MemoryCharge& charge, RequestMemory& memory,
                                      std::uint64_t held, bool granted);

std::uint64_t RandomSeed();

// A request's sampling: each field it sent, else the model's default (its
// settings: the checkpoint's own, an override, or OpenAI's; D-103). None
// at temperature 0: greedy.
std::optional<execution::SamplingParams> SamplingOf(const api::ChatRequest& request,
                                                    const Llm& model);

// This owner pays the parser, speculative cursor snapshots, tokenizer planning
// storage and output copies. Its fixed part is charged when the request is
// prepared; the output's share grows with the bytes actually generated
// (chat::ToolOutputBytes of the open call), never from max_tokens.
struct ChatTools {
  MemoryCharge charge;
  RequestMemory* memory = nullptr;  // the pool `charge` grows in
  // What `charge` holds besides the output's share (the constrained row's
  // scratch, the span planner, these owners): the output grows on top of it.
  std::uint64_t fixed = 0;
  std::shared_ptr<const api::ToolOptions> options;
  chat::ToolCallFormat format;
  base::json::Limits limits;
  std::shared_ptr<chat::ToolSampling> sampling;
  // Compiled argument schema when a strict: true tool is selected alongside
  // an envelope-based ToolSampling mask; validated in ChatOutput::Send before
  // any ToolUsePart can reach the client.
  std::shared_ptr<const grammar::CompiledGrammarHandle> strict_arguments_grammar;
};
// Grows `tools.charge` to fund an open call (or held text) of `open` bytes:
// within the current grant during a model unit. Preparation between completed
// units can pass granted=false to grow the paid grant through reclaim.
std::optional<api::Error> FundToolOutput(ChatTools& tools, std::size_t open, bool granted = true);

// Decoder state and its largest accepted causal batch. The batch grows before
// allocation and its payment stays with paused/yielded output.
struct ChatOutputMemory {
  RequestMemory* memory = nullptr;
  MemoryCharge fixed;
  MemoryCharge unread;
  std::uint64_t bytes() const { return fixed.bytes() + unread.bytes(); }
};

struct ChatPrompt {
  std::shared_ptr<const api::PromptTokens> prediction = nullptr;
  api::PredictionUsage PredictionCounts(std::span<const std::int32_t> generated) const {
    return prediction ? api::VerifyPrediction(prediction->values(), generated)
                      : api::PredictionUsage{};
  }
  std::shared_ptr<const std::vector<std::int32_t>> PredictionTokens() const {
    if (!prediction) return {};
    return {prediction, &prediction->values()};
  }
  std::shared_ptr<const api::PromptTokens> token_storage;
  const std::vector<std::int32_t>& tokens() const { return token_storage->values(); }
  std::uint32_t stable_boundary = 0;
  std::uint32_t prefix_boundary = 0;
  std::uint32_t max_tokens = 0;
  bool reasoning = false;
  bool may_reason = false;  // ChatRenderOptions::may_reason
  std::shared_ptr<ChatTools> tools;
  std::shared_ptr<GrammarConstraint> grammar;
  std::shared_ptr<ChatOutputMemory> output_charge;
  // NOLINTBEGIN(readability-redundant-member-init)
  // Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
  // includers.
  std::vector<chat::ValidatedMediaItem> validated_media = {};
  // The request memory validated_media's decoded audio holds (slice P4b).
  std::shared_ptr<MemoryCharge> media_charge = {};
  // A vision LLM's images (D-129): validated_media[i]'s rows start at
  // tokens()[media_first[i]] (VisionContract::rows of them, placeholders
  // the encoder's rows replace).
  std::vector<std::uint32_t> media_first = {};
  // An audio encoder's clips, each planned once for the request (N3): the
  // plan of the k-th audio item of validated_media, which the fit and the
  // media keys read instead of planning again.
  std::vector<std::shared_ptr<const AudioPlan>> audio_plans = {};
  // A vision LLM's images as fitted (P3a-3c): the `llmp` response object's
  // members, JSON ("images":[...]); empty without images.
  std::string media_fit = {};
  // Its latest turn's images' fits, remembered once the reply is known
  // (api::Completion::remember_fits); unset without such images.
  api::RememberFits remember_fits = {};
};
// NOLINTEND(readability-redundant-member-init)

// A vision LLM's request (D-129): `rendered`'s images (validated_media,
// their rows at media_first) decoded and fitted on the host within
// `memory`'s room (VisionLlm::Fit), their rows' storage (zero until
// encoded) and fitted pixels charged to `memory` in `charge`, and each
// one's media span over its rows (`media`, for BeginMediaPrompt).
// `cancelled`, when given, is polled during each JPEG's decode (the
// request ended, or the hang ladder stopped its CPU work: D-102).
std::optional<api::Error> FitChatImages(const VisionLlm& model, const ChatPrompt& rendered,
                                        RequestMemory& memory, std::vector<VisionImage>& images,
                                        std::vector<std::vector<float>>& rows,
                                        std::vector<Llm::PromptMedia>& media, MemoryCharge& charge,
                                        const std::function<bool()>& cancelled = {});

// FitChatImages in two parts (slice P5b), so a video's decode can run off
// the driver: the plan (each video's sampling, each image's decode plan,
// what the fitted media hold and the largest decode's peak), made where the
// charges are made; and the fit, which charges nothing (its caller holds
// `held` and `peak`), decodes and fits, polling `cancelled`.
struct MediaFitPlan {
  struct Decode {
    std::uint64_t peak = 0;    // the decode's own peak bytes
    std::uint64_t pixels = 0;  // an image's decoded pixels (its plan's)
  };
  // The images, videos and audio clips, in order (a model with an image
  // encoder and an audio one takes both kinds: AUDIO-3).
  std::vector<const chat::ValidatedMediaItem*> items;
  std::vector<chat::VideoSampling> samplings;  // a video's, by item
  std::vector<Decode> decodes;                 // by item
  std::vector<const AudioPlan*> clips;         // a clip's plan (ChatPrompt::audio_plans), by item
  std::size_t spans = 0;                       // each image one, each frame one, each window one
  std::size_t videos = 0;
  std::uint64_t held = 0;  // the fitted pixels and rows
  std::uint64_t peak = 0;  // the largest decode's peak
};
std::expected<MediaFitPlan, api::Error> PlanChatImages(const VisionLlm& model,
                                                       const ChatPrompt& rendered,
                                                       RequestMemory& memory);
std::optional<api::Error> FitPlannedImages(const VisionLlm& model, const ChatPrompt& rendered,
                                           const MediaFitPlan& plan,
                                           std::vector<VisionImage>& images,
                                           std::vector<std::vector<float>>& rows,
                                           std::vector<Llm::PromptMedia>& media,
                                           const std::function<bool()>& cancelled = {});

// `tokens` (a vision LLM's rendering, or its continuation) with each
// image's rows as the history holds them (their media keys,
// Llm::MediaKey): what a branch's history is compared with to choose the
// branch whose state a turn reuses.
std::vector<std::int32_t> KeyedPromptTokens(const VisionLlm& model, const ChatPrompt& rendered,
                                            std::span<const std::int32_t> tokens);

// Copies encoded image/audio/video batches into `media_rows`, slicing 2-D
// row-broken images (e.g. Pixtral `[IMG_BREAK]`) into their `grid_h` row
// buffers while keeping flat spans 1:1. Returns an error message on mismatch.
std::optional<std::string> AssignEncodedMedia(std::span<const std::vector<float>> encoded,
                                              std::span<const VisionImage> images,
                                              std::span<std::vector<float>> media_rows);

// The context's refusal, for a conversation that cannot fit before it is
// rendered or tokenized.
api::Error ContextExceeded(std::uint32_t usable);

// Renders and counts a chat request on the driver or on the parse worker
// thread (for /v1/messages/count_tokens). Thread-safe with respect to `model`:
// `PrepareChat` reads only immutable model metadata (`Llm::tokenizer()`,
// `Llm::usable_context()`, `Llm::render_bytes()`, and `Llm::RenderChat` const).
// Its bounds are the model's (D-102): a conversation whose text alone is
// longer than a prompt that fits the usable context could render to
// (Llm::render_bytes) is refused before it is copied or rendered; the
// rendering is bounded by its messages' bytes (Llm::RenderChargeFor) and its
// tokens by the usable context. Each step is charged to the request memory
// (`memory`) before it runs: the conversation's copy of the messages, the
// rendering, the tokenization. The exchange is asked as it goes, so a client
// that leaves, the runtime stopping or a configured deadline (set before
// rendering) end a long rendering.
std::expected<ChatPrompt, api::Error> PrepareChat(
    Llm& model, const api::ChatRequest& request, api::Exchange& exchange, RequestMemory& memory,
    config::MidConversationSystemPolicy mid_conversation_system_policy =
        config::MidConversationSystemPolicy::kRewrite,
    std::string* rendered_prompt = nullptr);

// The exact scalar chat decoder and reasoning-boundary rules, with stable
// ownership so an options callback can borrow it across completed units.
class ChatOutput final {
 public:
  ChatOutput(Llm& model, api::Exchange& exchange, bool reasoning,
             std::shared_ptr<ChatTools> tools = nullptr,
             std::shared_ptr<ChatOutputMemory> charge = nullptr)
      : model_(model),
        exchange_(exchange),
        state_(std::make_shared<State>(model.tokenizer(), reasoning, std::move(tools),
                                       std::move(charge))) {}
  // At a completed model boundary, prepay the next causal unit before any
  // callback publishes its tokens. Growth may reclaim only here.
  bool PrepareUnit(std::uint32_t tokens);
  bool Push(std::span<const std::int32_t> fresh);
  // A chat request's `logprobs` (T6a-4): the generation's scores for the
  // answer's tokens, asked of `options` for `top` top scores each (a row on
  // the host past the device's most) and delivered with the text they made
  // (Exchange::Content's scores). Reasoning's tokens, the model's control
  // tokens and the stop token's carry none. Idempotent; the rows' bytes
  // within `limit` (the response's, D-102).
  void ScoreInto(GenerateOptions& options, std::uint32_t top, std::size_t limit);
  bool Drain();
  bool Finish(bool stopped = true);
  bool pending() const;
  bool done() const { return state_->finished; }
  void SetDeferDrain(bool defer) { state_->defer_drain = defer; }
  bool deferred_drain() const { return state_->deferred_drain && pending(); }
  bool has_logprobs() const { return state_->score_top != 0 || state_->rows.has_value(); }
  const std::optional<api::Error>& error() const { return state_->error; }
  struct State {
    State(const tokenizer::Tokenizer& tokenizer, bool reasoning, std::shared_ptr<ChatTools> owner,
          std::shared_ptr<ChatOutputMemory> charge)
        : decoder(tokenizer, {.control_tokens = owner != nullptr}),
          thinking(reasoning),
          tools(std::move(owner)),
          output_charge(std::move(charge)) {
      if (tools) {
        parser.emplace(tools->format, tools->options->request, tools->limits);
        parser->Reasoning(reasoning);
      }
    }
    tokenizer::StreamDecoder decoder;
    bool thinking = false, any_content = false, finished = false;
    bool decoder_finished = false;
    bool defer_drain = false;
    bool deferred_drain = false;
    // The exchange refused an event (the client gone, a deadline, the runtime
    // stopping, a response refusal): the exchange answers for the request, so
    // the parser's resulting cancellation is not an output error.
    bool sink_cancelled = false;
    std::shared_ptr<ChatTools> tools;
    std::shared_ptr<ChatOutputMemory> output_charge;
    std::optional<chat::ToolInterpreter> parser;
    std::vector<std::int32_t> unread;
    std::size_t consumed = 0;
    // Chat logprobs (ScoreInto): the rows' maker and charge, and the scored
    // tokens (in generation order) the output has not yet consumed.
    std::optional<api::LiteralRows> rows;
    std::size_t score_budget = 0;
    std::uint32_t score_top = 0;
    std::deque<api::TokenLogprob> scored;
    std::optional<bool> finishing;
    std::optional<api::Error> error;
  };
  // Shared ownership moves a paused parser and its unread accepted batch across
  // continuation frames without cloning argument payloads or replaying events.
  std::shared_ptr<State> Save() const { return state_; }
  void Restore(std::shared_ptr<State> state) { state_ = std::move(state); }

 private:
  chat::ToolInterpreter::Flow Send(chat::ToolEvent event);
  bool Text(std::string_view text);
  bool Scored(std::expected<api::TokenLogprob, api::Error> row);
  // The next token's score when it is the front one's; else none.
  std::optional<api::TokenLogprob> TakeScore(std::int32_t token);
  bool ReserveUnread(std::size_t capacity, bool granted = true);
  Llm& model_;
  api::Exchange& exchange_;
  std::shared_ptr<State> state_;
};

// The end of a chat request's output, on either path. Once its generation
// is complete (`complete`: stopped, at its token allowance, or ended) its
// output is finished now (the decoder's held tail, the tool parser's final
// flush: host-only work), also when it yields its place (`yielding`). True
// when a continuation is carried: a generation still under way that yields,
// or a finish the yield paused before its last event (its shared state
// carries the paused parser; the resumed output-only frame completes it).
// False when it ends here: finished, or failed (ChatOutput::error()).
bool FinishOrCarry(ChatOutput& output, bool complete, bool stopped, bool yielding);

// A chat request that yielded its place (api::Exchange::Yielding): what it
// continues from, on either path. Its state is kept as a finished turn's
// (resident, or spilled when memory needs it), so taking it up again
// reuses it (Llm::ReusablePrefix) and prefills only what it lost.
struct ChatResume final : api::Yielded {
  ChatResume(const ChatResume&) = delete;
  ChatResume& operator=(const ChatResume&) = delete;
  ChatResume(ChatResume&&) = delete;
  ChatResume& operator=(ChatResume&&) = delete;
  ChatResume(ChatPrompt prompt, Generation so_far, const GenerateOptions& options,
             std::shared_ptr<ChatOutput::State> out, std::uint32_t cached, MemoryCharge charge,
             Llm::Branch* held = nullptr, std::shared_ptr<api::LiteralOutput> literal = nullptr)
      : rendered(std::move(prompt)),
        generation(std::move(so_far)),
        sampling(options.sampling),
        seed(options.seed),
        output(std::move(out)),
        reused(cached),
        token_charge(std::move(charge)),
        held_branch(held),
        literal(std::move(literal)) {
    if (held_branch != nullptr) {
      held_branch->HoldContinuation();
    }
    // The prompt and every generated token but the last (the anchor:
    // reported, and not yet in the state).
    history.reserve(rendered.tokens().size() +
                    (generation.tokens.empty() ? 0 : generation.tokens.size() - 1));
    history.insert(history.end(), rendered.tokens().begin(), rendered.tokens().end());
    if (!generation.tokens.empty()) {
      history.insert(history.end(), generation.tokens.begin(), generation.tokens.end() - 1);
    }
    generation.cancelled = false;
  }
  ~ChatResume() override {
    if (held_branch != nullptr) {
      held_branch->ReleaseContinuation();
    }
  }
  ChatPrompt rendered;
  Generation generation;  // so far
  std::vector<std::int32_t> history;
  std::optional<execution::SamplingParams> sampling;
  std::uint64_t seed = 0;
  std::shared_ptr<ChatOutput::State> output;
  std::uint32_t reused = 0;  // the first turn's cached tokens, for its usage
  MemoryCharge token_charge;
  Llm::Branch* held_branch = nullptr;
  std::shared_ptr<api::LiteralOutput> literal;
  // Its execution report so far (M6 P4b): it ran beside another model's
  // cohort, or was set aside for another model's turn.
  bool concurrent = false;
  bool time_sliced = false;
};

// A chat completion's `llmp` members (api::Completion::media_fit): its
// media fits, if any, then its execution report (M6 P4b): "time_sliced",
// and "concurrent":true only for a completion that ran beside another
// model's lane (ServingOptions::overlapped_lanes).
std::string ExecutionReport(std::string_view media_fit, bool concurrent, bool time_sliced);

std::expected<std::shared_ptr<ChatResume>, api::Error> KeepContinuation(
    const ChatPrompt& prompt, const Generation& generation, const GenerateOptions& options,
    std::shared_ptr<ChatOutput::State> output, std::uint32_t reused, RequestMemory& memory,
    Llm::Branch* branch = nullptr, std::shared_ptr<api::LiteralOutput> literal = nullptr);

// A serial request's state-capacity policy on its model for the request's
// duration (Llm::set_capacity_reclaim); cleared when it ends.
class ScopedReclaim final {
 public:
  ScopedReclaim(Llm& model, Llm::CapacityReclaim reclaim, Llm::RoomReclaim room = {})
      : model_(model) {
    model_.set_capacity_reclaim(std::move(reclaim));
    model_.set_room_reclaim(std::move(room));
  }
  ~ScopedReclaim() {
    model_.set_capacity_reclaim({});
    model_.set_room_reclaim({});
  }
  ScopedReclaim(const ScopedReclaim&) = delete;
  ScopedReclaim& operator=(const ScopedReclaim&) = delete;
  ScopedReclaim(ScopedReclaim&&) = delete;
  ScopedReclaim& operator=(ScopedReclaim&&) = delete;

 private:
  Llm& model_;
};

// A serial request's work under its lease, with the refusal that ended it
// when only the state's capacity did (Branch::capacity_refused): the lease
// then ends normally, and the request alone fails (as a cohort member that
// cannot fit alone). Any other failure is returned for the node to stop.
class SerialCapacity final {
 public:
  explicit SerialCapacity(Llm& model) : model_(model) {}
  Status operator()(const Status& status, std::string_view what) {
    if (!status && model_.default_branch().capacity_refused()) {
      refusal_ = std::format("{}{}", what, status.error());
      return {};
    }
    return status;
  }
  const std::optional<std::string>& refusal() const { return refusal_; }

 private:
  Llm& model_;
  std::optional<std::string> refusal_;
};

}  // namespace llmp::runtime::service_detail
#endif  // LLMP_RUNTIME_SERVICE_REQUEST_H_
