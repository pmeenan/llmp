// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// M3's chat route as a server (D-097 as the owner amended it on 2026-09-28;
// docs/runtime-serving.md#the-chat-route): `GET /v1/models`,
// `GET /v1/models/{id}`, `POST /v1/chat/completions`, non-streaming
// `POST /v1/completions` (D-100) and, for loopback
// peers, `GET /llmp/v1/ignored-fields`, on one listener per resolved
// endpoint (binding.h), over a Backend that runs the requests.
// Vendor-free, so the CPU tests drive it with a fake backend.
//
// Threads. An I/O thread runs an event loop (platform/event_loop.h, epoll
// on Linux) over the listeners and every connection, all non-blocking: it
// reads requests under http.h's bounds, answers the model list and every
// refusal itself, and queues valid chat requests, never waiting on the
// model; a parse thread parses bodies of kParseOffThreadBytes and more, so
// a large one holds up no other connection. Connections persist (HTTP/1.1
// keep-alive, closed after idle_timeout idle), up to max_connections
// open (idle ones closed oldest first to admit a new one); a request that
// arrives on a connection before the previous response has ended
// (pipelining) is not read: that connection closes after the response. A
// request whose head or body sends no byte for request_inactivity gets a
// 408; a slow one that keeps sending is never cut off (D-102).
// The thread that calls Run is the backend's (the node's one driver): it
// takes queued requests in arrival order. Backends without a cooperative
// capability run one to its end; a cooperative backend admits as many
// same-model requests as the model has request slots (at most
// kMaxActiveRequests) and advances declared units, draining before an
// incompatible FIFO head. The driver watches the caller's wake descriptor
// (the runtime's signals) between units. By default the queue has no count
// and no wait limit (D-102); with max_queued set, more get a 429 with
// Retry-After, and with queue_wait set, a non-streaming request that waits
// longer gets the same 429. A stream, held by keepalives, waits its turn.
//
// Progress (watchdog.h). On the serial path every backend Exchange call is
// a beat; Next names the unit that follows (a swap, a prefill chunk,
// decode) and its size, which with the model's floors sets how long it
// may take: `stall` plus kWorkMargin times its expected time.
// Cooperative execution declares and completes units explicitly:
// polling its channels or emitting text never renews an in-flight unit.
// The I/O thread watches the beats: past that allowance the backend is
// unhealthy (health(), the log, `on_health`) until its next beat, which the
// unit it hung in makes when it returns. Detection is not a limit (D-102):
// by default a stall only reports. With stall_fails the active requests
// also end (a 504 before the headers, an in-stream error after), their
// generation is cancelled as when a client leaves, what is queued gets a
// 503 and so do new requests until the next beat. A genuine hang is
// recovered (D-102, hang_ladder.h): the I/O thread feeds the beats and the
// node's progress to the hang ladder, which confirms a hang once nothing at
// all moves for ServerOptions::hang past the unit's allowance, and
// escalates: the driver's node wait cancels the stuck work (the backend
// then fails the requests that needed it and recovers its model), and
// when nothing less frees it the ladder's last resort restarts the
// process for its supervisor. A request has no fixed deadline: a stream runs
// until it is done or its client leaves; a non-streaming one too unless
// deadline_cap is set, when it ends at its scaled deadline (watchdog.h
// ScaledDeadline, capped there).
//
// Output. The driver never touches a socket: a request's response is a
// Channel it appends to (whole events, under the server's lock) and the
// I/O thread writes it out as the socket takes it. A stream whose client
// lets more than stream_buffer bytes pile up gets backpressure: its request
// pauses at its next completed step until the client has taken them (the
// serial path waits there; a cooperative backend leaves a paused request
// out of its units, Exchange::Paused, and the others go on), and the
// watchdog sees a pause, not a stall. A paused request that keeps queued
// requests waiting (the serial path's, or a cohort's that must drain for
// another model or is full) for yield_after yields its place: its
// generation ends at that completed step, its state kept as a finished
// turn's (spilled when memory needs it), and it goes to the back of the
// queue, continuing from there when taken up again (Exchange::Yielding).
// Only with write_inactivity set is a
// client that takes nothing for that long dropped. A connection that
// closes ends its request's generation at the next step; the backend
// releases the request's lease as it returns (completion-aware: the
// channel outlives the connection until the driver lets go of it). A
// client that shuts only its sending side after a whole request gets its
// response, then the connection closes; that looks like a close until
// something is sent, so the server sends at once a probe that a closed
// peer answers with a reset: a stream's start (headers and role chunk) or
// a `: keepalive` comment; before a non-streaming response's head, on
// HTTP/1.1, an interim 102 (HTTP/1.0 runs to its end). A connection
// between requests keeps no large buffer (held_bytes).
// Memory (intake_limits.h): every request's host memory is charged to one
// pool by real size: a body as it arrives, its parse's working set, the
// parsed request while it lives, a stream's unread output, a non-streaming
// response's text and its completed body (which the charge follows to the
// socket). A charge that does not fit is refused before the work (413
// past the whole pool, else 503 with Retry-After).
//
// A request's end. Non-streaming: one JSON body once the outcome is known
// (a 504 past a configured deadline or on a stall with stall_fails, a 503
// when the runtime stops),
// nothing before but that 102. Streaming: the headers and the role chunk
// once the backend admits it, or earlier, once it has waited `keepalive`
// in the queue or its client has half-closed; then a chunk per step's
// text, the finish chunk, the usage chunk if asked for, and
// `[DONE]`, with `: keepalive` comment lines whenever nothing was sent for
// `keepalive` (queued, swapping, prefilling). A failure after the headers
// is an `error` event and the stream ends without `[DONE]`. A stream is
// chunked on HTTP/1.1, so its connection persists. Nothing a request holds
// is logged: each logs an opaque ID, the model, the status and token
// counts; an unknown field's name is logged once, when first seen.

#ifndef LLMP_RUNTIME_API_SERVER_H_
#define LLMP_RUNTIME_API_SERVER_H_

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <variant>
#include <vector>

#include "chat/media_intake.h"
#include "config/node_config.h"
#include "platform/event_loop.h"
#include "runtime/api.h"
#include "runtime/binding.h"
#include "runtime/hang_ladder.h"
#include "runtime/http.h"
#include "runtime/intake_limits.h"
#include "runtime/metrics.h"
#include "runtime/model_index_cache.h"
#include "runtime/node_diagnostics.h"
#include "runtime/request_breakdown.h"
#include "runtime/watchdog.h"
#include "scheduler/switching_policy.h"
#include "tls/context.h"

namespace llmp::runtime::api {

using Clock = std::chrono::steady_clock;

// A connection between requests keeps at most this much of each buffer's
// allocation; a larger one is given back once its request is done, so idle
// connections hold no body's or response's bytes outside the budgets.
inline constexpr std::size_t kKeptBufferBytes = std::size_t{16} << 10U;

struct Arrival;

// One admitted request as the backend sees it. Each call on the serial
// path is watchdog progress; cooperative units declare progress separately.
// Every call returns whether to go on: false ends the
// generation (a stop string, the peer gone, the backend stalled, a
// non-streaming deadline, the runtime stopping).
class Exchange {
 public:
  Exchange() = default;
  Exchange(const Exchange&) = delete;
  Exchange& operator=(const Exchange&) = delete;
  Exchange(Exchange&&) = delete;
  Exchange& operator=(Exchange&&) = delete;
  virtual ~Exchange() = default;

  // Held from speech encoding through handoff to the response queue.
  MemoryCharge speech_charge;

  struct Admission {
    std::uint32_t prompt_tokens = 0;  // the whole conversation, rendered
    std::uint32_t max_tokens = 0;     // the completion's limit
    std::uint64_t swap_bytes = 0;     // what making the model resident pages in (0: it is)
    Floors floors;                    // the model's (its settings, model_settings.h)
    // The lineage handle of the conversation the request continues or
    // starts (ReleaseLedger::Admit; D-148): returned in the `llmp-continuation`
    // response header. None: the request may leave no continuation.
    std::optional<std::string> continuation = std::nullopt;
  };
  // Once, after the model's own checks and before any model work: a
  // streaming response starts here unless it already has (its head then
  // carries the continuation handle), and a non-streaming one's deadline is
  // set from the admission.
  virtual bool Admit(const Admission& admission) = 0;
  // Before a unit of work: a swap paging in `size` bytes, a prefill chunk
  // of `size` rows, decoding (`size` 0: each step is its own beat). The
  // watchdog allows it the stall time plus its expected time at the
  // floors times kWorkMargin.
  virtual bool Next(Phase phase, std::uint64_t size) = 0;
  // Decode ticks cover all this request's images in the current wave.
  // A smaller retry starts again at the last completed image.
  virtual void ImageWave(std::uint32_t /*completed*/, std::uint32_t /*width*/) {}
  // Generated text, in order. Reasoning with empty text: the reasoning
  // block ended having said nothing.
  virtual bool Reasoning(std::string_view text) = 0;
  // Transcription producers emit UTF-8 deltas and return the full transcript.
  // Speech returns the entire encoded waveform for delivery by the I/O thread.
  virtual bool TranscriptDelta(std::string_view) { return false; }
  virtual bool Content(std::string_view text) = 0;
  // The answer's text with the scored tokens that made it (a chat request's
  // `logprobs`, T6a-4; null rows are never sent): by default only the text.
  virtual bool Content(std::string_view text, std::vector<TokenLogprob>&& scores) {
    (void)scores;
    return Content(text);
  }
  virtual bool ToolCall(const chat::ToolUsePart& part) {
    (void)part;
    return false;
  }
  virtual bool Stopped() const { return false; }
  // Between steps that produced no text.
  virtual bool Continue() = 0;
  // A unit (the first token, a step, a verify) committed tokens of the
  // request's output, a stop token included, before they make any text (a
  // tool call's or a stop string's are held back): `/metrics`' time to
  // first token and inter-token latency, as vLLM's engine observes them
  // (D-044; GenerateOptions::on_unit). On the driver, once per unit.
  virtual void Generated() {}
  // Where its time went (M6 S2, request_breakdown.h), on the driver after
  // the unit: paging it waited for while admitted (a swap unit for its
  // model, its own state spilled or restored), a device unit it took part
  // in (its seconds less any such paging), and a preemption within its
  // cohort that ended after `seconds`.
  virtual void Paged(const Paging& paging) { (void)paging; }
  virtual void Computed(double seconds) { (void)seconds; }
  virtual void Preempted(double seconds) { (void)seconds; }
  // Whether the client has more of a stream's output unread than the
  // server buffers (backpressure, D-102): a cooperative backend leaves the
  // request out of its next units until it is not; on the serial path the
  // calls above wait instead. Any thread; cheap.
  virtual bool Paused() const { return false; }
  virtual bool timed_out() const { return false; }
  // Whether the request is to yield its place: paused for its client while
  // it keeps queued requests waiting (on the serial path, or a cohort that
  // must drain or is full), when one of the calls above returned false for
  // it. The backend then ends its generation at that completed step, its
  // state kept as any finished turn's, and returns a Completion with
  // `yielded` (what continues it); the server queues it again, and it
  // continues when it is next taken up (Backend::Complete with `resume`).
  virtual bool Yielding() const { return false; }
  // What the backend tracked the request by from its arrival
  // (Backend::Arrived), for Backend::Complete to admit a chat turn from that
  // record as Start does (CooperativeBackend::Request::arrival; M6 B2c);
  // valid during the call. Null: it was not tracked.
  virtual const Arrival* arrival() const { return nullptr; }
};

// What a backend continues a yielded request from (its own type).
class Yielded {
 public:
  Yielded() = default;
  Yielded(const Yielded&) = delete;
  Yielded& operator=(const Yielded&) = delete;
  Yielded(Yielded&&) = delete;
  Yielded& operator=(Yielded&&) = delete;
  virtual ~Yielded() = default;
};

// Remembers a completion's new images' fits in its vision model's fit
// memo (P3a-3c; runtime::FitMemo) once its reply is known: called by the
// route with the chat::ReplyDigest of the reply it delivered (the text and
// tool calls the client will replay) and the node's request memory, which
// the memo's entries are charged to.
using RememberFits = std::function<void(const std::array<std::uint8_t, 32>& reply,
                                        const std::shared_ptr<RequestMemory>& pool)>;

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct Completion {
  PredictionUsage prediction = {};
  std::uint32_t completion_tokens = 0;   // generated, a stop token included
  std::uint32_t cached_tokens = 0;       // the prompt's tokens the state already held
  std::uint32_t cache_write_tokens = 0;  // prompt tokens newly written to prefix/continuation cache
  bool stopped = false;                  // ended at the model's stop token
  LiteralResult literal{};               // empty for chat completions
  // Set when the request yielded its place (Exchange::Yielding): the
  // counts above are so far, and the response goes on when it continues.
  std::shared_ptr<Yielded> yielded = nullptr;
  // The `llmp` response object's members (P3a-3c: a vision request's
  // images as fitted; M6 P4b: a cooperative chat's "execution", whether it
  // ran concurrently beside another model's cohort or was time-sliced;
  // Usage::llmp). Empty: none.
  std::string media_fit{};
  // Set when the request's latest turn sent images: remembers their fits
  // under their conversation's key once the route knows the reply it
  // delivered (RememberFits).
  RememberFits remember_fits{};
};
// NOLINTEND(readability-redundant-member-init)

// A chat request's arrival (D-148, M6 B2b): what the backend's release
// ledger tracks a request by from when it was received, before its body is
// parsed or rendered (Backend::Arrived), taken from its headers. Its parse,
// then its queued request, holds it; its address names the request to the
// backend (CooperativeBackend::Request::arrival) for as long as that lives.
struct Arrival {
  std::string scope;  // ChatRequest::principal_scope
  std::string claude_session_id;
  std::string claude_agent_id;
  RetainMode retain = RetainMode::kRetain;
  bool context_compacted = false;
};

// Optional native cooperative execution on the node's one driver. Start
// creates host-owned request state; Advance performs one declared unit and
// returns only at its completed boundary. No API object may be borrowed by
// work after Retire proves its references retired, including error outcomes.
class CooperativeBackend {
 public:
  // What Start prepared for a request before it deferred it (its rendering
  // and tokens, already charged to the request memory, or the time it has
  // been held so far): kept with the queued request, so its next Start
  // reuses it rather than rendering it again. The backend may keep a weak
  // reference to the queue head's, to add the time it waits between units
  // (on the driver); it goes with the request when the request leaves.
  class Prepared {
   public:
    Prepared() = default;
    Prepared(const Prepared&) = delete;
    Prepared& operator=(const Prepared&) = delete;
    Prepared(Prepared&&) = delete;
    Prepared& operator=(Prepared&&) = delete;
    virtual ~Prepared() = default;
  };
  struct Request {
    const ChatRequest& options;
    const CompletionRequest* literal = nullptr;
    // A request that yielded its place before, to continue (Exchange::Yielding).
    const Yielded* resume = nullptr;
    // The queued request's preparation (Start's to set and take); null
    // where there is nowhere to keep one.
    std::shared_ptr<Prepared>* prepared = nullptr;
    // What the backend tracked the request by from its arrival
    // (Backend::Arrived); null: it was not.
    const Arrival* arrival = nullptr;
  };
  class Work {
   public:
    Work() = default;
    Work(const Work&) = delete;
    Work& operator=(const Work&) = delete;
    Work(Work&&) = delete;
    Work& operator=(Work&&) = delete;
    virtual ~Work() = default;
    virtual bool terminal() const = 0;
    // Marks only this request. Its outstanding effects still retire.
    virtual void Cancel() = 0;
    // Asks the request to yield its place at its completed step
    // (Exchange::Yielding): it turns terminal, and its Retire returns a
    // Completion with `yielded`. False if it cannot (it has no generation
    // to continue yet): it goes on.
    virtual bool Yield() { return false; }
    // Pause for one other model's turn, at this completed unit. Unlike
    // reader backpressure, a prompt or a capacity waiter may continue too.
    // True makes this work terminal; Retire must supply its continuation.
    // False has no effects and keeps the work running until it can pause.
    virtual bool YieldForSwitch() { return false; }
  };
  struct Unit {
    Phase phase = Phase::kStarting;
    double expected_seconds = 0;
    // False for restore/reuse/checkpoint-only readiness: a resumed cohort must
    // perform useful work before another model turn. Swap is always excluded.
    bool advances_request = true;
    // The model whose lane the unit is (Concurrent): a kSwap loads it. Empty:
    // the cohort's first model. Borrowed until the next call.
    std::string_view model{};
  };
  struct Retirement {
    std::expected<Completion, Error> result;
    // False is an undrainable ownership failure: the server aborts before
    // freeing Work, its Exchange or another active request's frame.
    bool references_retired = false;
  };

  CooperativeBackend() = default;
  CooperativeBackend(const CooperativeBackend&) = delete;
  CooperativeBackend& operator=(const CooperativeBackend&) = delete;
  CooperativeBackend(CooperativeBackend&&) = delete;
  CooperativeBackend& operator=(CooperativeBackend&&) = delete;
  virtual ~CooperativeBackend() = default;
  // Fast host-only eligibility, called with the queue lock held. No waits
  // or callbacks. The driver batches one model, or with Concurrent several
  // (each its own lane), and at most kMaxActiveRequests works; Start defers
  // past the model's own slots.
  // This descriptor is borrowed only for this call.
  virtual bool Supports(const Request& request) const = 0;
  // Concurrent cohorts (M6 P4b): whether a request for `model`, a model
  // other than the running cohort's, may join the driver's work as a lane
  // of its own (batched apart, its units interleaved with the running
  // cohorts') rather than wait for that cohort's turn to end. Host-only, under
  // the queue lock, as Supports. The works then span models: NextUnit and
  // Advance take every lane's.
  virtual bool Concurrent(std::string_view model) const {
    (void)model;
    return false;
  }
  // Validation and admission/session creation only; native work belongs to
  // Advance, but for one exception: admission by memory may give memory
  // back through the node's reclaim order (spilling idle conversations
  // outside the cohort, dropping plans and graphs), completed jobs on the
  // driver between units, as a refused unit's reclaim does
  // (docs/runtime-serving.md#request-slots). A null work means capacity deferred: no Admit, output,
  // mutation or retained reference (but a weak one to Request::prepared, above). With no active
  // work it falls back to Complete. An Error likewise retains no references and ends only this
  // request. A deferral may keep what it prepared, or how long it has been held, in
  // Request::prepared (its only effect). On success, Request itself, its parsed members and
  // Exchange have stable addresses until Retire proves their references retired.
  virtual std::expected<std::unique_ptr<Work>, Error> Start(const Request& request,
                                                            Exchange& exchange) = 0;
  // A unit of Phase::kPaused means every runnable work waits for its
  // client to read (Exchange::Paused); the server then waits for one to
  // read, leave or the runtime to stop. Any other nonterminal work without
  // a next unit is a backend fault, as is a kPaused unit while no work is
  // paused. Both methods run on the driver, without the queue/output lock.
  virtual std::expected<Unit, std::string> NextUnit(std::span<Work* const> work) = 0;
  virtual std::expected<void, std::string> Advance(std::span<Work* const> work) = 0;
  // Cancelled, terminal and failed work all pass through this completion
  // boundary. It may settle native effects; its allowance is the stall
  // interval. It must not return an unproven lifetime as an ordinary Error.
  virtual Retirement Retire(Work& work) = 0;
};

// The most works a cooperative backend runs at once: a model's most request
// slots (engine/request_cohort.h kMaxRequestSlots).
inline constexpr std::size_t kMaxActiveRequests = 16;

class Backend {
 public:
  Backend() = default;
  Backend(const Backend&) = delete;
  Backend& operator=(const Backend&) = delete;
  Backend(Backend&&) = delete;
  Backend& operator=(Backend&&) = delete;
  virtual ~Backend() = default;

  // Called on the socket thread, concurrent with inference. Publish only,
  // without waiting for the driver or touching its model objects.
  // Overrides take ownership of the snapshot.
  // NOLINTNEXTLINE(performance-unnecessary-value-param)
  virtual void SetRealtimePinnedModels(std::vector<std::string> /*models*/) {}

  // The models, once, when the server is made.
  virtual std::vector<ModelInfo> Models() const = 0;
  // Optional model lifecycle readiness check (M5-10): returns a structured
  // refusal (e.g. 503 + Retry-After for kPendingRegistration) if `model` is
  // tracked by the lifecycle registry and not yet ready; nullopt otherwise.
  virtual std::optional<RegistrationRefusal> CheckRegistrationReady(std::string_view model) const {
    (void)model;
    return std::nullopt;
  }
  // Models the lifecycle registry has yet to settle (kPendingRegistration):
  // GET /readyz answers 503 while any remain (D-145). Called on the I/O
  // thread, so cheap: never a wait on the driver, the catalog or the
  // scheduler lock.
  virtual std::size_t PendingRegistrations() const { return 0; }
  // Runs one request on Run's thread: an Error before Admit refuses it (a
  // 4xx, or a 5xx); after Admit, an Error is a failure mid-response.
  virtual std::expected<Completion, Error> Complete(const ChatRequest& request,
                                                    Exchange& exchange) = 0;
  // A request that yielded its place (Completion::yielded) goes on from
  // there, as Complete. Only a backend that yields implements it.
  virtual std::expected<Completion, Error> Resume(const ChatRequest& request, Exchange& exchange,
                                                  const Yielded& from) {
    (void)request;
    (void)exchange;
    (void)from;
    return std::unexpected(Error{.status = 500,
                                 .type = "server_error",
                                 .message = "the request cannot continue",
                                 .param = {},
                                 .code = {}});
  }
  virtual std::expected<Completion, Error> Complete(const CompletionRequest& request,
                                                    Exchange& exchange) {
    (void)request;
    (void)exchange;
    return std::unexpected(Error{.status = 501,
                                 .type = "server_error",
                                 .message = "literal completions are unavailable",
                                 .param = {},
                                 .code = {}});
  }
  virtual std::expected<Completion, Error> Resume(const CompletionRequest& request,
                                                  Exchange& exchange, const Yielded& from) {
    (void)request;
    (void)exchange;
    (void)from;
    return std::unexpected(Error{.status = 500,
                                 .type = "server_error",
                                 .message = "the literal request cannot continue",
                                 .param = {},
                                 .code = {}});
  }
  // `POST /llmp/v1/continuations/close` (D-148, D-041): releases the
  // continuation entries of the lineage `handle` names in the caller's
  // `scope` and suppresses the publications of the requests it covers
  // (ReleaseLedger::Close). Idempotent; a malformed, unknown, expired,
  // released or foreign handle changes nothing, and the caller answers every
  // close alike. On Run's thread, between units; release changes
  // eligibility, never residency (D-007). A backend that issues no handles
  // has nothing to close.
  virtual void CloseContinuation(std::string_view scope, std::string_view handle) {
    (void)scope;
    (void)handle;
  }
  // A chat-shaped request was received (M6 B2b): the backend may track it
  // in its release ledger from here (applying its compaction signal), so a
  // close or compaction received after it covers it while it is parsed or
  // queued. On Run's thread, between units and before the request's Start,
  // in the order received with the closes; the backend keeps `arrival` only
  // weakly (the request owns it: one refused, or whose client left, ends
  // its record), and finds its record at Start by CooperativeBackend::
  // Request::arrival.
  virtual void Arrived(const std::shared_ptr<const Arrival>& arrival) { (void)arrival; }
  virtual std::expected<std::string, Error> InspectTokens(const ChatRequest&,
                                                          const CompletionRequest*, bool) {
    return std::unexpected(
        Error{.status = 501, .message = "token inspection unavailable", .param = {}, .code = {}});
  }
  virtual std::expected<std::uint32_t, Error> CountTokens(const ChatRequest& request) {
    (void)request;
    return std::unexpected(Error{.status = 501,
                                 .type = "server_error",
                                 .message = "token counting is unavailable",
                                 .param = {},
                                 .code = {}});
  }
  // How many decision requests to `model` one DecideBatch takes (1: none
  // are joined).
  virtual std::size_t DecisionBatchCapacity(std::string_view model) {
    (void)model;
    return 1;
  }
  // Whether `model` honors decision_attention_layout on /v1/systemone.
  virtual bool SupportsDecisionAttentionLayout(std::string_view model) const {
    (void)model;
    return false;
  }
  // Several decision requests to one model (each with its exchange), as
  // one batch: a result each, in order. By default each alone.
  virtual std::vector<std::expected<SystemOneResult, Error>> DecideBatch(
      std::span<const SystemOneRequest* const> requests, std::span<Exchange* const> exchanges) {
    std::vector<std::expected<SystemOneResult, Error>> out;
    out.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i)
      out.push_back(Decide(*requests[i], *exchanges[i]));
    return out;
  }
  virtual std::expected<SystemOneResult, Error> Decide(const SystemOneRequest& request,
                                                       Exchange& exchange) {
    (void)request;
    (void)exchange;
    return std::unexpected(Error{.status = 501,
                                 .type = "not_implemented_error",
                                 .message = "decision models are unavailable",
                                 .param = {},
                                 .code = {}});
  }
  virtual std::expected<RerankResult, Error> Rerank(const RerankRequest&, Exchange&) {
    return detail::Bad("reranking is unavailable", "model", "invalid_model_type");
  }
  virtual std::expected<ModerationResult, Error> Moderate(const ModerationRequest&, Exchange&) {
    return detail::Bad("moderation is unavailable", "model", "invalid_model_type");
  }
  virtual std::size_t RerankBatchCapacity(std::string_view model) {
    (void)model;
    return 1;
  }
  virtual std::vector<std::expected<RerankResult, Error>> RerankBatch(
      std::span<const RerankRequest* const> requests, std::span<Exchange* const> exchanges) {
    std::vector<std::expected<RerankResult, Error>> out;
    out.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i)
      out.push_back(Rerank(*requests[i], *exchanges[i]));
    return out;
  }
  virtual std::size_t ModerationBatchCapacity(std::string_view model) {
    (void)model;
    return 1;
  }
  virtual std::vector<std::expected<ModerationResult, Error>> ModerateBatch(
      std::span<const ModerationRequest* const> requests, std::span<Exchange* const> exchanges) {
    std::vector<std::expected<ModerationResult, Error>> out;
    out.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i)
      out.push_back(Moderate(*requests[i], *exchanges[i]));
    return out;
  }
  virtual std::size_t EmbeddingBatchCapacity(std::string_view model) {
    (void)model;
    return 1;
  }
  virtual std::vector<std::expected<EmbeddingResult, Error>> EmbedBatch(
      std::span<const EmbeddingRequest* const> requests, std::span<Exchange* const> exchanges) {
    std::vector<std::expected<EmbeddingResult, Error>> out;
    out.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i)
      out.push_back(Embed(*requests[i], *exchanges[i]));
    return out;
  }
  virtual std::expected<EmbeddingResult, Error> Embed(const EmbeddingRequest& request,
                                                      Exchange& exchange) {
    (void)request;
    (void)exchange;
    return std::unexpected(Error{.status = 501,
                                 .type = "not_implemented_error",
                                 .message = "embedding models are unavailable",
                                 .param = {},
                                 .code = {}});
  }
  virtual std::expected<ImageGenerationResult, Error> GenerateImages(
      const ImageGenerationRequest& request, Exchange& exchange) {
    (void)request;
    (void)exchange;
    return std::unexpected(Error{.status = 501,
                                 .type = "not_implemented_error",
                                 .message = "image generation models are unavailable",
                                 .param = {},
                                 .code = {}});
  }
  // How many image requests to `model` one GenerateImagesBatch takes (1:
  // none are joined).
  virtual std::size_t ImageBatchCapacity(std::string_view model) {
    (void)model;
    return 1;
  }
  // Several image requests to one model (each with its exchange) as one
  // batch: each member's result, in order. By default each alone.
  virtual std::vector<std::expected<ImageGenerationResult, Error>> GenerateImagesBatch(
      std::span<const ImageGenerationRequest* const> requests,
      std::span<Exchange* const> exchanges) {
    std::vector<std::expected<ImageGenerationResult, Error>> out;
    out.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i)
      out.push_back(GenerateImages(*requests[i], *exchanges[i]));
    return out;
  }
  // How many speech requests to `model` one SynthesizeSpeechBatch takes (1:
  // none are joined).
  virtual std::size_t SpeechBatchCapacity(std::string_view model) {
    (void)model;
    return 1;
  }
  // Several speech requests to one model (each with its exchange) as one
  // batch: the encoded audio each, in order. By default each alone.
  virtual std::vector<std::expected<std::vector<std::uint8_t>, Error>> SynthesizeSpeechBatch(
      std::span<const AudioSpeechRequest* const> requests, std::span<Exchange* const> exchanges) {
    std::vector<std::expected<std::vector<std::uint8_t>, Error>> out;
    out.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i)
      out.push_back(SynthesizeSpeech(*requests[i], *exchanges[i]));
    return out;
  }
  virtual std::expected<std::vector<std::uint8_t>, Error> SynthesizeSpeech(
      const AudioSpeechRequest& request, Exchange& exchange) {
    (void)request;
    (void)exchange;
    return std::unexpected(Error{.status = 501,
                                 .type = "not_implemented_error",
                                 .message = "speech synthesis models are unavailable",
                                 .param = {},
                                 .code = {}});
  }
  virtual std::size_t TranscriptionBatchCapacity(std::string_view /*model*/) { return 1; }
  virtual std::vector<std::expected<AudioTranscriptionResult, Error>> TranscribeAudioBatch(
      std::span<const AudioTranscriptionRequest* const> requests,
      std::span<Exchange* const> exchanges) {
    std::vector<std::expected<AudioTranscriptionResult, Error>> out;
    out.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i)
      out.push_back(TranscribeAudio(*requests[i], *exchanges[i]));
    return out;
  }
  virtual std::expected<AudioTranscriptionResult, Error> TranscribeAudio(
      const AudioTranscriptionRequest& request, Exchange& exchange) {
    (void)request;
    (void)exchange;
    return std::unexpected(Error{.status = 501,
                                 .type = "not_implemented_error",
                                 .message = "audio transcription models are unavailable",
                                 .param = {},
                                 .code = {}});
  }
  virtual std::expected<std::vector<std::byte>, Error> GenerateVideo(
      const VideoJobRequest& /*request*/, Exchange& /*exchange*/) {
    return std::unexpected(Error{.status = 501,
                                 .type = "not_implemented_error",
                                 .message = "video generation is not supported by this backend",
                                 .param = {},
                                 .code = "video_unsupported"});
  }
  // The node's diagnostics and controls (M6 D1, D-150; node_diagnostics.h,
  // docs/runtime-serving.md#node-diagnostics), on Run's thread between
  // completed units and while idle (never inside a unit): `query` names
  // the management route ("status", "what-if", "evictions", "memory"),
  // `body` its JSON; `priorities` each model's request class ceiling in
  // force (the driver's, for the status). A 200's body, or a refusal; a
  // backend without a node has none (404).
  virtual std::expected<std::string, Error> Diagnose(std::string_view query, std::string_view body,
                                                     std::span<const ModelPriority> priorities) {
    (void)query;
    (void)body;
    (void)priorities;
    return std::unexpected(Error{.status = 404,
                                 .type = "not_found_error",
                                 .message = "this backend has no node diagnostics",
                                 .param = {},
                                 .code = {}});
  }
  virtual std::expected<std::string, Error> DiagnoseScoped(
      std::string_view query, std::string_view body, std::span<const ModelPriority> priorities,
      std::string_view principal_scope) {
    (void)principal_scope;
    return Diagnose(query, body, priorities);
  }
  // Explicit warm jobs (D-041, M6 W2; runtime/warm_jobs.h; their routes
  // are Diagnose's: "warm" and "warm-jobs..."), on Run's thread and only
  // while it is idle (no request queued or running): when a job's next step
  // is due (none: no job pending; zero: now; else how long its room in
  // flight is waited for, which bounds Run's idle poll), one bounded step
  // of it (a step not yet due does nothing; one may leave the backend
  // unhealthy, and Run returns as a request's failure makes it), and that a
  // request was taken while one was pending (the job yields to serving).
  // Without them, none.
  virtual std::optional<std::chrono::milliseconds> WarmDue() { return std::nullopt; }
  virtual void WarmStep() {}
  virtual void WarmYielded() {}
  // Absent, every request retains the existing serial Complete path.
  virtual CooperativeBackend* cooperative() { return nullptr; }
  // After the response is handed to the I/O thread: work off the
  // request's path. With cooperative execution, this must preserve every
  // other active Work's resources, references and cohort ownership.
  virtual void AfterResponse() {}
  // The backend's own housekeeping, on Run's thread between completed
  // units and while idle (at least every kMaintenanceMs): with cooperative
  // execution, it must preserve every active Work's resources.
  virtual void Maintain() {}
  // On Run's thread while idle (nothing runs, dispatches or waits in the
  // queue), after Maintain: work off every request's path, in steps,
  // stopping before the next once `arrived` says there is something to
  // serve (a request, a release, a close or a node query). M6 P5's
  // deferred prewarm.
  virtual void WhileIdle(const std::function<bool()>& arrived) { (void)arrived; }
  // Driver only. Take the catalog census on demand, never per token.
  virtual std::map<std::string, std::uint64_t> ResidentWeights() { return {}; }
  // Advisory weight preference only. Zero withdraws it. Backends without
  // a preference policy retain their normal pressure-based reclaim order.
  virtual void PreferResident(std::string_view, std::int64_t) {}
  // Before the server publishes its `/metrics` snapshot (on Run's thread,
  // between completed units and while idle): the backend writes its own
  // values into `metrics`' live series (runtime/metrics.h). Host-only and
  // cheap: no wait on the device, the disk or the catalog's lock.
  virtual void SampleMetrics(metrics::Metrics& metrics) { (void)metrics; }
  // False once a failure left the backend unable to serve: Run returns.
  virtual bool healthy() const { return true; }
  virtual std::string failure() const { return {}; }

  using ReleaseReport = api::ReleaseReport;
  virtual std::expected<ReleaseReport, std::string> ReleaseWorkingSet(
      std::string_view reason = "manual") {
    (void)reason;
    return std::unexpected("unsupported");
  }
};

// Auth privilege scope for front-door API keys (M3.11; plugs into W1-A's
// role-scoped api_keys). Anonymous callers always have kAnonymous; DELETE
// /llmp/v1/models/{id} strictly requires kAdmin.
enum class AuthScope : std::uint8_t {
  kAnonymous = 0,
  kInference,
  kAdmin,
};

using KeyScopeResolver = std::function<std::optional<AuthScope>(std::string_view presented_key)>;

// The server's limits, each from [client] (config/node_config.h): every
// default permissive (D-102). An absent optional limit does not apply.
class SileroVad;
struct ServerOptions {
  std::string vad_model;                     // Optional pinned Silero v5.1.2 ONNX path.
  std::vector<config::ClientEndpoint> bind;  // resolved (binding.h)
  HostGuard hosts;                           // the listening ports are added by Listen
  // A request's head or body with no byte arriving for this long: a 408.
  std::chrono::milliseconds request_inactivity{
      std::chrono::seconds(config::kDefaultRequestInactivitySeconds)};
  // A client that takes no output for this long is dropped so stalled clients
  // cannot hold an execution slot forever (D-050); none disables (backpressure
  // only).
  std::optional<std::chrono::milliseconds> write_inactivity{
      std::chrono::seconds(config::kDefaultWriteInactivitySeconds)};
  std::chrono::milliseconds idle_timeout{std::chrono::seconds(config::kDefaultIdleSeconds)};
  std::chrono::milliseconds keepalive{kKeepaliveMs};
  // A non-streaming request's most time in the queue; none: no limit.
  std::optional<std::chrono::milliseconds> queue_wait;
  // The watchdog's stall time; whether a stall also fails the requests
  // ([client] stall_action "fail"); a non-streaming deadline's cap (none:
  // no deadline).
  std::chrono::milliseconds stall{std::chrono::seconds(config::kDefaultStallSeconds)};
  bool stall_fails = false;
  std::optional<std::chrono::milliseconds> deadline_cap;
  std::optional<std::size_t> max_queued{config::kDefaultMaxQueued};
  // Optional inference API keys (D-045, D-014); empty = anonymous access.
  std::vector<std::string> api_keys;
  // Optional admin API keys (M3.11); superset of inference scope, required
  // exclusively for DELETE /llmp/v1/models/{id}.
  std::vector<std::string> admin_api_keys;
  // Optional hook resolving a presented credential to its AuthScope (nullopt
  // means invalid credential). When unset, checks `admin_api_keys` then
  // `api_keys`.
  KeyScopeResolver key_scope_resolver;
  // Optional public CA PEM provider for GET /.well-known/llmp-ca.pem (falls
  // back to `tls->LocalCaPem()` when unset). Must return ONLY the public X.509
  // certificate PEM, never a private key.
  std::function<std::string()> local_ca_pem_provider;
  // Optional explicit live base URL for /.well-known/mcp/server-card.json,
  // skill.md, and /llmp/v1/client-config (inferred from Host + scheme if empty).
  std::string public_base_url;
  // Optional local loopback MCP backend upstream URL (e.g. "http://127.0.0.1:8116")
  // for the off-driver /mcp reverse proxy. Empty returns 503 cleanly.
  std::string mcp_upstream_url;
  // Optional configured default model (or alias) when a request omits `model`,
  // and optional alias -> target model map from `[client.aliases]`.
  std::string default_model;
  std::map<std::string, std::string> model_aliases;
  // Optional read-only inventory paths (M3.11 Wave 5):
  // - `store_dir`: `storage.installed` (for GET /llmp/v1/models imported artifacts).
  // - `archive_dir`: `storage.checkpoints` (for GET /llmp/v1/archive discovery).
  std::filesystem::path store_dir;
  std::filesystem::path archive_dir;
  // Optional front-door control callbacks (run on off-driver control workers so
  // `llmp-runtime` never links libcurl or blocks the driver/I/O thread).
  std::function<std::expected<std::string, Error>(std::string_view model)> unload_model;
  std::function<std::expected<std::string, Error>(std::string_view body)> submit_install_job;
  std::function<std::expected<std::string, Error>()> list_jobs;
  std::function<std::expected<std::string, Error>(std::string_view job_id)> get_job;
  std::function<std::expected<std::string, Error>(std::string_view artifact_id)> delete_model;
  std::function<std::expected<std::string, Error>()> reload_config;
  std::size_t max_connections = std::numeric_limits<std::size_t>::max();  // the process's limit
  // The request memory and what follows from it (intake_limits.h): the
  // pool every request's host memory is charged to, a body's most and a
  // stream's unread output before it pauses. `memory`, when given, is the
  // pool (shared with the backend, which charges renderings to it and
  // grows it); otherwise the server makes a fixed one of
  // intake.request_capacity bytes.
  IntakeLimits intake = NominalIntakeLimits();
  std::shared_ptr<RequestMemory> memory;
  // `GET /metrics` (D-044; not owned, outlives the server): the driver's
  // registry, published at each completed unit and rendered on the I/O
  // thread. Null: the route is not served.
  ::llmp::runtime::metrics::Metrics* metrics = nullptr;
  // A paused stream that keeps queued requests waiting this long yields
  // its place (Exchange::Yielding).
  std::chrono::milliseconds yield_after{std::chrono::seconds(10)};
  // Model turns (D-069; scheduler/cohort_policy.h): the switching policy
  // and guards of a cohort of a model `model_switching` names, else
  // `switching`. A pending other model (or a substitute's paused originals)
  // pauses a cohort at a completed unit when they say so; then one
  // substitute runs and this cohort resumes; yielded substitute
  // continuations rotate behind other waiting models. A scheduling policy,
  // not a request deadline: no request is truncated when its turn ends.
  scheduler::SwitchingRules<std::chrono::steady_clock::duration> switching{
      .quantum = std::chrono::seconds(30)};
  std::map<std::string, scheduler::SwitchingRules<std::chrono::steady_clock::duration>, std::less<>>
      model_switching;
  // The models whose `max_request_class` is "background" (D-069): every
  // request for one is background, whatever its client's hint (D-042).
  std::set<std::string, std::less<>> background_models;
  // Hang recovery (D-102; hang_ladder.h). The I/O thread feeds `ladder` the
  // backend's activity (`activity`: the node's progress count, read each
  // sweep) and advances it; the server's beats tell it each unit and its
  // allowance. Without one the server makes its own, of `hang` (none:
  // DefaultHang) with `on_hang` its last resort (run once, on the I/O
  // thread, with why), as the tests do. Not owned: it outlives the server.
  HangLadder* ladder = nullptr;
  std::optional<std::chrono::milliseconds> hang;
  std::function<std::uint64_t()> activity;
  std::function<void(const std::string&)> on_hang;
  // Optional front-door TLS context (D-065). Non-loopback listeners wrap
  // accepted connections in TLS; loopback listeners remain plaintext unless
  // `tls_on_loopback` is set (for loopback TLS tests).
  std::shared_ptr<tls::ServerContext> tls;
  bool tls_on_loopback = false;
  bool mdns = false;
  std::FILE* log = nullptr;  // one line a request; nullptr: none
  // Called as the backend turns unhealthy or recovers, on the thread that
  // noticed (the I/O thread, the driver), one call at a time, with the
  // health as it is then (not under the server's lock).
  std::function<void(const Health&)> on_health;
  // Terminal video job retention duration before automatic pruning.
  std::chrono::seconds video_job_retention{VideoJobStore::kRetentionSeconds};
  // Directory and byte budget for spilling completed MP4 results to disk (P8).
  std::filesystem::path video_job_spill_dir;
  std::uint64_t video_job_spill_budget_bytes = 0;
  // Maximum time the driver waits to coalesce concurrent /v1/audio/speech
  // requests that are actively reading their HTTP head/body or parsing
  // (e.g. large base64 reference_audio payloads) when SpeechBatchCapacity > 1.
  // Never waits when no other speech request or HTTP head is in flight (zero C1 penalty).
  std::chrono::milliseconds speech_coalesce_window{50};
  // Maximum time the driver waits to coalesce concurrent /v1/systemone
  // requests that are actively reading their HTTP head/body or parsing
  // when DecisionBatchCapacity > 1. Never waits when no other systemone
  // request or HTTP head is in flight (zero C1 penalty).
  std::chrono::milliseconds systemone_coalesce_window{50};
  // Maximum time the cooperative driver waits to coalesce concurrent
  // /v1/chat/completions, /v1/completions, /v1/messages, or
  // /v1/audio/transcriptions requests that are actively reading their HTTP
  // head/body or parsing, so concurrent arrivals join one joined_prefill wave.
  // Never waits when no peer is in flight (zero C1 penalty).
  std::chrono::milliseconds coop_coalesce_window{5};
  // Dedicated worker pool for requests that may hold PDF documents, so slow
  // out-of-process llmp-pdf extractions never stall non-PDF off-thread parses
  // or /v1/messages/count_tokens. `pdf_parse_workers` is clamped to at least 1;
  // `pdf_parse_queue_limit` bounds queued PDF parses (0: unbounded).
  std::size_t pdf_parse_workers = 2;
  std::size_t pdf_parse_queue_limit = 32;
  // Private process-lifetime uploads and generated JSONL share these limits.
  std::size_t max_file_bytes = 64U << 20;
  std::size_t max_files_bytes = 512U << 20;
  std::size_t max_files = 256;
  std::size_t max_batches = 64;
  std::filesystem::path file_spill_dir;
  std::chrono::seconds file_retention{std::chrono::hours(168)};
  std::size_t max_batch_items = 50000;
};

// The hang's default ([client] hang_seconds absent): ten minutes, or this
// many stall times if longer.
inline constexpr std::chrono::minutes kHangFloor{10};
inline constexpr int kHangStalls = 5;
std::chrono::milliseconds DefaultHang(std::chrono::milliseconds stall);

// A body at least this large is parsed on the server's parse thread, so the
// I/O thread goes on serving every other connection meanwhile.
inline constexpr std::size_t kParseOffThreadBytes = std::size_t{64} << 10U;

enum class Route : std::uint8_t {
  kChat = 0,
  kChatImage,
  kCompletion,
  kMessages,
  kCountTokens,
  kInspect,
  kResponses,
  kSystemOne,
  kImageGeneration,
  kImageEdit,
  kSdTxt2Img,
  kSdImg2Img,
  kAudioSpeech,
  kAudioTranscription,
  kVideoJob,
  kEmbeddings,
  kRerank,
  kModeration,
  kGeminiGenerate,
  kGeminiGenerateImage,
  kGeminiStreamGenerate,
  kGeminiCountTokens,
  kFimCompletions,
  kInfill,
  kRealtime,
};

class Server {
 public:
  Server(Backend& backend, ServerOptions options);
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;
  Server(Server&&) = delete;
  Server& operator=(Server&&) = delete;
  ~Server();

  // Binds every listener; the ports they got, in `bind`'s order.
  std::expected<std::vector<std::uint16_t>, std::string> Listen();
  // Serves until `wake_fd` is readable and `on_wake` (which consumes what
  // made it so) returns true, or the backend fails; then refuses what is
  // still queued (503), lets the I/O thread write out what it holds (for
  // at most a second) and returns. The error: the backend's failure.
  std::expected<void, std::string> Run(int wake_fd, const std::function<bool()>& on_wake);

  // The unknown fields seen so far.
  const IgnoredFields& ignored_fields() const { return ignored_; }
  // The bytes the connections' own buffers hold allocated (read and write,
  // by capacity), as of the I/O thread's last pass (at least once a
  // second). Between requests a connection keeps at most 16 KiB of each.
  std::size_t held_bytes() const { return held_bytes_.load(std::memory_order_relaxed); }
  // Response bytes still waiting for sockets, as of the same I/O pass.
  std::size_t output_bytes() const { return output_bytes_.load(std::memory_order_relaxed); }
  // The request memory pool (ServerOptions::memory), and what is charged
  // to it now (requests' bodies, parses, queued requests, unread output
  // and responses).
  RequestMemory& request_memory() const { return *memory_; }
  std::size_t response_bytes() const { return static_cast<std::size_t>(memory_->used()); }
  // The backend's health as the watchdog sees it (for M5's management
  // listener; the log says each change).
  Health health() const;
  // The management API's node routes (M6 D1, D-150; management/server.h):
  // thread-safe. Queued for the driver, which answers between completed
  // units and while idle, as it applies continuation closes: "priority" it
  // applies itself (a model's `max_request_class` in force, D-069, D-149:
  // `{"model": NAME, "max_request_class": "background" | "interactive" |
  // null}`, null the configuration's again; the requests queued after it
  // take it), the rest the backend's (Backend::Diagnose). Waits for the
  // answer however long the running unit takes (no time cap, D-102); only
  // the driver's side refuses, with a 503: when kMaxNodeQueries already
  // wait, while a stalled backend fails its requests (FailStalledLocked),
  // and once the runtime stops (or CloseNodeQueries). A mutation
  // ("priority", "memory", a warm job's submission, cancellation or retry)
  // the driver has taken up is always answered by it, so none runs after its
  // asker was told it failed. Never on the driver's thread.
  static constexpr std::size_t kMaxNodeQueries = 16;
  std::expected<std::string, Error> AskNode(std::string_view query, std::string_view body,
                                            std::string_view principal_scope = {});
  // Refuses every node query waiting and every later one (503), so no
  // AskNode outlives the driver: before the management listener stops on a
  // path where Run never ran or has returned.
  void CloseNodeQueries();
  // The coalescing windows, for tests that must not time them: what a window
  // waits for now, how many windows the driver has armed, and how many times
  // a wait ended at its deadline.
  struct CoalesceState {
    std::size_t queued = 0;
    std::size_t reading_head = 0;
    std::size_t speech = 0;
    std::size_t systemone = 0;
    std::size_t cooperative = 0;
    std::uint64_t armed = 0;
    std::uint64_t expired = 0;
  };
  CoalesceState coalesce_state() const;

  VideoJobStore& video_jobs() { return video_jobs_; }
  const VideoJobStore& video_jobs() const { return video_jobs_; }

  std::string DefaultSdModel() const;
  void SetSdModelCheckpoint(std::string checkpoint);

  // Thread-safe live configuration reload (SIGHUP / POST /llmp/v1/reload, M3.11)
  // applied without dropping in-flight connections or requests.
  struct DynamicOptions {
    std::vector<std::string> api_keys;
    std::vector<std::string> admin_api_keys;
    std::vector<std::string> cors_allowed_origins;
    KeyScopeResolver key_scope_resolver;
    std::optional<std::string> mcp_upstream_url;
    std::optional<std::vector<std::string>> allowed_hosts;
    std::optional<std::string> default_model;
    std::optional<std::map<std::string, std::string>> model_aliases;
  };
  void ReloadDynamicOptions(DynamicOptions next);
  // Checks and reloads TLS certificates immediately; returns a summary string.
  std::string ReloadTls();
  // Stops off-driver control workers and clears control callbacks before
  // referenced management objects are destroyed at shutdown.
  void ClearControlCallbacks();

  struct Channel;
  struct Connection;

 private:
  struct Pending {
    std::shared_ptr<Channel> channel;
    Route route = Route::kChat;
    ChatRequest request;
    std::optional<CompletionRequest> literal;
    std::optional<SystemOneRequest> systemone;
    std::optional<EmbeddingRequest> embedding;
    std::optional<RerankRequest> rerank;
    std::optional<ModerationRequest> moderation;
    std::optional<ImageGenerationRequest> image_gen;
    std::optional<AudioSpeechRequest> audio_speech;
    std::optional<AudioTranscriptionRequest> audio_transcription;
    std::string video_job_id;
    MemoryCharge charge;  // the parsed request's bytes
    // A request that yielded its place: what its backend continues it from
    // and its response's progress (Stream).
    std::shared_ptr<Yielded> resume;
    // What a cooperative Start prepared before it deferred this request.
    std::shared_ptr<CooperativeBackend::Prepared> prepared;
    // What the backend tracks a chat request by from its arrival (Arrived).
    std::shared_ptr<const Arrival> arrival;
    std::optional<OutputText> text;
    Usage usage{};
    std::string reasoning;             // a non-streaming response's text so far
    std::vector<TokenLogprob> scores;  // its content tokens' scores (T6a-4)
    std::uint64_t score_bytes = 0;
    std::string content;
    chat::ReplyDigest reply;  // its reply's digest so far (Stream)
    std::vector<chat::ToolUsePart> tool_calls;
    std::uint64_t tool_count = 0;
    MemoryCharge tool_charge;
    MemoryCharge text_charge;
    std::uint64_t pauses = 0;
    std::optional<Clock::time_point> set_aside;
    std::uint32_t switch_pauses = 0;  // times set aside for a model switch (the pause cap's)
    std::optional<Clock::time_point> started;
    // When a unit last committed its tokens (Stream::Generated; /metrics'
    // TTFT and ITL).
    std::optional<Clock::time_point> emitted;
    // Where its time went so far (M6 S2), across its yields.
    RequestBreakdown breakdown;
  };
  struct PendingRelease {
    std::uint64_t connection = 0;
    std::shared_ptr<Channel> channel;
  };
  // A continuation close (D-148) waiting for the driver.
  struct PendingClose {
    std::shared_ptr<Channel> channel;
    std::string scope;   // the caller's principal scope
    std::string handle;  // as the client sent it
  };
  struct Parse;
  struct Local;

  void PumpBatch();
  void LocalRequest(Connection&, http::Request, MemoryCharge, std::string scope);
  void QueueLocal(std::unique_ptr<Parse>);
  void RunBatch(Parse&);
  void CancelChannelLocked(const std::shared_ptr<Channel>&);
  bool batch_pending_ = false, batch_waiting_ = false;
  Clock::time_point batch_due_ = Clock::time_point::max();
  void BindFiles(Parse&);

  struct SpeechInflightGuard;
  struct SystemOneInflightGuard;
  struct CoopInflightGuard;
  struct HeadReadingGuard;
  class Stream;
  struct Active;

  void AdjustSpeechInflight(int delta);
  void ReleaseSpeechInflightLocked();
  void AdjustSystemOneInflight(int delta);
  void ReleaseSystemOneInflightLocked();
  void AdjustCoopInflight(int delta);
  void ReleaseCoopInflightLocked();
  void AdjustHeadReading(int delta);

  // I/O thread.
  void Loop();
  void AcceptAll(std::size_t index);
  void OnEvent(Connection& c, std::uint32_t events);
  void OnReadable(Connection& c);
  void UpdateRealtimeModels(Connection& c, bool connected);
  std::map<std::string, std::size_t> realtime_clients_;  // socket thread only
  void CloseSocket(Connection& c, unsigned code = 1001, std::string_view echo = {});
  void RealtimeInput(Connection& c, std::string_view input, bool automatic = false,
                     bool replay = false);
  void ProcessVad(Connection& c);
  std::deque<std::uint64_t> vad_ready_;
  void DrainVad(Connection& c);
  void ServeRealtime(Pending& pending, Stream& stream);
  void SocketInput(Connection& c, std::string_view input);
  void CancelChannel(Connection& c);
  void OnRequest(Connection& c, http::Request request);
  // The checks a request's head decides (Host, Origin, route, method, media
  // type): the refusal, if any, before its body is read or charged.
  struct HeadRefusal {
    Error error;
    std::vector<std::string> extra;  // response headers (Allow)
  };
  std::optional<HeadRefusal> Screen(const Connection& c, const http::Request& request) const;
  // A parsed body's request (inline, or from the parse thread): admitted to
  // the queue, or refused.
  void OnParsed(Connection& c, Parse& parse);
  // The parse thread: parses queued bodies, hands each result back.
  void ParseLoop(const std::stop_token& stop);
  // Dedicated PDF parse pool workers: parse queued PDF-bearing bodies.
  void PdfParseLoop(const std::stop_token& stop);
  void ParseWorkerLoop(const std::stop_token& stop, std::mutex& in_mutex,
                       std::condition_variable_any& in_ready,
                       std::deque<std::unique_ptr<Parse>>& in_queue);
  void TakeParsed();
  // Grows a body's buffer by doubling (to hold `more` bytes more), charged
  // to the request memory as it grows: kWait when the memory cannot take it
  // now (the connection is not read until the driver grows it), kRefused
  // (answered) when it never could or the driver could not.
  enum class Growth : std::uint8_t { kOk, kWait, kRefused };
  Growth GrowBody(Connection& c, std::size_t more);
  // A body waiting for the request memory: read again once it fits.
  void RetryBody(Connection& c);
  // A whole body arrived: the request handed on (OnRequest).
  void BodyArrived(Connection& c);
  // Hang recovery's watch (ServerOptions::ladder), without mutex_ held.
  void WatchHang(Clock::time_point now);
  // Answers with an error; `log`: a line with the status (never the
  // message, which may quote the request).
  void Refuse(Connection& c, const Error& error, std::vector<std::string> extra = {},
              bool log = true);
  void Flush(Connection& c);
  void Drop(Connection& c);
  void Linger(Connection& c);
  // The peer shut its sending side after a whole request: the response goes
  // on, then the connection closes; a probe tells a closed peer apart.
  void InputClosed(Connection& c);
  void Watch(Connection& c);
  Clock::time_point Sweep(Clock::time_point now);
  bool EvictIdle();

  // Driver thread. Where a cohort or a serial request ended, answers the
  // waiting working-set releases: run when the node is idle (nothing runs,
  // nothing queued would start), otherwise 409, queued work never held
  // back for a release (D-102); 409 too when the backend still finds state
  // held (a continuation parked until its client reads, which may never).
  void ProcessPendingRelease();
  // Driver thread: a cohort's turn ended with releases waiting, its members
  // still busy: they are answered 409 (CohortPolicy::Action::release_busy).
  void RefusePendingReleases();
  // With mutex_ held: `releases` answered with `report` (a 409 for "busy",
  // a 500 for any other failure), those whose clients left skipped.
  void AnswerReleasesLocked(std::span<const PendingRelease> releases,
                            const std::expected<ReleaseReport, std::string>& report);
  // Driver thread, between units (never inside a backend call) and before
  // each cooperative Start: in the order received, tells the backend of the
  // chat requests received since (Backend::Arrived; those already gone skipped)
  // and applies the waiting continuation closes
  // (Backend::CloseContinuation), answering each 200; a close whose client
  // left is applied all the same.
  void ProcessPendingCloses();
  // Driver thread, between units: answers the waiting node queries
  // (AskNode); with mutex_ held, refuses them (the runtime stops).
  void ProcessNodeQueries();
  void RefuseNodeQueriesLocked(const Error& error);
  std::expected<std::string, Error> SetPriority(std::string_view body);
  // With mutex_ held: the waiting closes refused with `error` (the runtime
  // stops or its backend stopped moving); their connections in `ended`.
  void RefusePendingClosesLocked(const Error& error, std::vector<std::string>& lines,
                                 std::vector<std::uint64_t>* ended);
  void Respond(Pending& pending, int status, std::string_view content_type, std::string body,
               std::vector<std::uint8_t> audio = {}, const Error* failure = nullptr,
               MemoryCharge resp_charge = {});
  void Serve(Pending& pending, int wake_fd, const std::function<bool()>& on_wake);
  // A cohort from `first`; `substitute_for`, a substitute cohort's: the
  // class of the original cohort set aside for it.
  std::expected<void, std::string> ServeCooperative(
      Pending first, CooperativeBackend& cooperative, int wake_fd,
      const std::function<bool()>& on_wake,
      std::optional<scheduler::RequestClass> substitute_for = std::nullopt);
  void FinishResponse(Pending& pending, Stream& stream,
                      const std::expected<Completion, Error>& result, Clock::time_point started);
  // A request that yielded its place goes to the back of the queue, with
  // its response's progress (`stream`'s) and its backend's continuation.
  void Requeue(Pending& pending, Stream& stream, std::shared_ptr<Yielded> yielded);
  // With mutex_ held: whether requests wait on the running ones (queued
  // requests, continuations set aside). A pending working-set release is not
  // counted: a paused member yielding its place to it would only keep its
  // state as a continuation, which leaves the release busy.
  bool WaitersLocked() const;
  // With mutex_ held: whether a working-set release waits (for its turn's end),
  // those whose clients left dropped.
  bool ReleaseWaitingLocked();
  // With mutex_ held: whether such work waits that a paused request keeps
  // from running, and since when a channel paused would make it yield
  // (ServerOptions::yield_after).
  bool YieldDueLocked(const Channel& channel, Clock::time_point now) const;
  // With mutex_ held: a parked request whose client read is queued again.
  void UnparkLocked(Channel& channel);
  // After a large request's memory is freed: the C library's free heap
  // back to the system.
  void TrimIfOwed();
  // `model`: the model a kSwap unit makes resident (its streams' progress
  // events say `loading`; others keep theirs).
  void Progress(Phase next, double expected, std::string_view model = {});
  // The driver's: the requests running and waiting per model, the
  // backend's values (Backend::SampleMetrics), then a new `/metrics`
  // snapshot (ServerOptions::metrics; nothing without one).
  void PublishMetrics();
  void RecordKeepAlive(const Channel& channel, int status);
  // A request yielded its place (llmp_request_yields_total); the driver's.
  void CountYield();
  // Progress (with mutex_ held): the watchdog's beat; when the backend
  // recovered, the recovery's log line (Recovered, without mutex_, logs it
  // and calls on_health).
  std::optional<std::string> BeatLocked(Phase next, double expected, std::string_view model = {});
  void Recovered(const std::optional<std::string>& line) const;
  // Backpressure: waits while `paused` (called with mutex_ held) holds and
  // the runtime is not stopping, the watchdog seeing a pause meanwhile,
  // then resumes the phase it saw before. False when the runtime stops.
  bool AwaitReaders(const std::function<bool()>& paused, int wake_fd,
                    const std::function<bool()>& on_wake);

  // I/O thread: whether the backend stalled; if so it is reported, and
  // with stall_fails the active requests end and the queue is refused
  // (connections to flush in `ended`; FailStalledLocked, mutex_ held).
  void WatchBackend(Clock::time_point now, std::vector<std::uint64_t>& ended);
  // Their log lines go to `lines`, written once mutex_ is released.
  void FailStalledLocked(Clock::duration idle, std::vector<std::uint64_t>& ended,
                         std::vector<std::string>& lines);

  // Any thread.
  void Log(std::string_view line) const;
  void WakeIo() const;
  void HealthChanged() const;  // on_health, if set, with the health as it is
  void ApplyPendingDynamicOptions();
  std::string ResolveRealtimeModel(std::string_view name) const;
  bool AuthConfigured() const;
  AuthScope ResolveAuthScope(const http::Request& request, bool& invalid_presented) const;
  std::string BaseUrlForRequest(const Connection& c, const http::Request& request) const;
  void ReapControlWorkers(bool all);
  bool SpawnControlWorker(Connection& c, std::shared_ptr<Channel> channel,
                          std::function<void(const std::stop_token&)> fn);
  void SendControlReply(const std::shared_ptr<Channel>& channel,
                        const std::expected<std::string, Error>& reply, int ok_status = 200,
                        std::vector<std::string> extra_headers = {});
  void HandleMcpProxy(Connection& c, std::shared_ptr<Channel> channel, http::Request request);

  Backend& backend_;
  ServerOptions options_;
  std::shared_ptr<const SileroVad> vad_;
  // Hang recovery's ladder: options_.ladder, or the server's own.
  std::unique_ptr<HangLadder> own_ladder_;
  HangLadder* ladder_ = nullptr;
  // The request memory (ServerOptions::memory): declared before everything
  // that holds a charge to it, so it outlives them.
  std::shared_ptr<RequestMemory> memory_;
  std::shared_ptr<Local> local_;
  std::unique_ptr<Connection> batch_connection_;
  std::vector<ModelInfo> models_;
  std::map<std::string, std::int64_t> ollama_expiry_;  // driver thread, advisory only
  std::int64_t created_ = 0;
  std::vector<http::Fd> listeners_;
  std::vector<std::jthread> advertisements_;
  std::vector<bool> listener_tls_;
  Clock::time_point tls_reload_at_;
  platform::EventLoop loop_;
  platform::Waker stop_;     // the I/O thread ends
  platform::Waker io_wake_;  // a channel has output
  platform::Waker ready_;    // something was queued
  std::jthread io_;
  IgnoredFields ignored_;

  // The I/O thread's own.
  std::unordered_map<std::uint64_t, std::unique_ptr<Connection>> connections_;  // by ID
  std::uint64_t next_id_ = 0;   // connections are numbered from 1
  std::uint64_t activity_ = 0;  // a clock of connection activity, for eviction
  Clock::time_point accept_paused_until_;
  Clock::time_point out_of_files_logged_;
  bool draining_ = false;
  std::atomic<std::size_t> held_bytes_{0};  // written by the I/O thread, read by any
  std::atomic<std::size_t> output_bytes_{0};

  // Under mutex_: the queue, every channel's shared state, stopping_,
  // the watchdog and the running request.
  mutable std::mutex mutex_;
  std::condition_variable drained_;  // a paused channel's output was taken, or it ended
  mutable std::mutex health_mutex_;  // on_health's calls, one at a time
  void OrderQueueLocked();
  void AdmitTierLocked(Pending& pending) const;
  std::deque<Pending> queue_;
  std::uint64_t enqueued_ = 0;  // requests ever queued (a waiting cohort's wake)
  // Set aside for another model's turn, waiting for a substitute (their
  // Pendings are ServeCooperative's): driver-owned under mutex_.
  std::vector<const Channel*> suspended_;
  std::size_t dispatching_ = 0;         // popped from queue_ and transitioning into running_
  std::size_t speech_inflight_ = 0;     // /v1/audio/speech reading body or parsing (under mutex_)
  std::size_t systemone_inflight_ = 0;  // /v1/systemone reading body or parsing (under mutex_)
  std::size_t coop_inflight_ = 0;       // cooperative routes reading body or parsing (under mutex_)
  std::size_t reading_head_ = 0;        // connections currently reading HTTP head (under mutex_)
  std::uint64_t coalesce_armed_ = 0;    // CoalesceState::armed (under mutex_)
  std::uint64_t coalesce_expired_ = 0;  // CoalesceState::expired (under mutex_)
  std::vector<std::uint64_t> dirty_;    // connections whose channels have new output
  bool stopping_ = false;
  // Requests ahead of the queue that the active ones keep waiting: a
  // cohort draining for another model, or full (the driver's, read by
  // Stream; YieldDueLocked).
  bool blocked_ = false;
  bool trim_owed_ = false;  // the driver's (TrimIfOwed)
  Watchdog watchdog_;
  // The model the current kSwap unit makes resident (empty in any other
  // phase): only its streams' progress events say `loading` (M6 P4). Under
  // mutex_.
  std::string loading_model_;
  void RemoveRunning(const std::shared_ptr<Channel>& channel);
  std::vector<std::shared_ptr<Channel>> running_;  // bounded, driver-owned active requests
  // Requests that yielded their place while their clients do not read:
  // queued again once their clients take their output (Flush), so they are
  // not taken up (and their models swapped in) only to yield again.
  std::deque<Pending> parked_;
  // POST /llmp/v1/memory/release requests waiting, answered together at
  // most at the running turn's end (ProcessPendingRelease where it ends,
  // RefusePendingReleases at a turn's end with its members still busy); the
  // cohort admits, turns and rotates as it would without them (D-124 as
  // amended 2026-10-26).
  std::vector<PendingRelease> pending_releases_;
  // What waits for the driver's release ledger (ProcessPendingCloses), in
  // the order received: chat requests (their parses or queued requests own
  // their Arrivals) and POST /llmp/v1/continuations/close requests (one at
  // most per connection).
  std::vector<std::variant<std::weak_ptr<const Arrival>, PendingClose>> pending_closes_;
  // Node queries waiting for the driver (AskNode), under mutex_; each
  // answered once, through its own slot: the first answer stands.
  struct NodeAnswer {
    std::mutex mutex;
    std::condition_variable answered;
    std::optional<std::expected<std::string, Error>> reply;
    bool mutation = false;  // "priority", "memory" or a warm job's: changes the node
    bool claimed = false;   // the driver took it up
    void Put(std::expected<std::string, Error> value) {
      {
        const std::scoped_lock lock(mutex);
        if (reply) return;
        reply = std::move(value);
      }
      answered.notify_all();
    }
    // The driver takes it up; false when it was refused meanwhile (it is
    // then never run).
    bool Claim() {
      const std::scoped_lock lock(mutex);
      if (reply) return false;
      claimed = true;
      return true;
    }
    // A refusal, unless a mutation is already under way (the driver
    // answers that one, as it ran).
    void Refuse(const Error& error) {
      {
        const std::scoped_lock lock(mutex);
        if (reply || (claimed && mutation)) return;
        reply = std::unexpected(error);
      }
      answered.notify_all();
    }
  };
  struct NodeQuery {
    std::string query;
    std::string body;
    std::string principal_scope;
    std::shared_ptr<NodeAnswer> answer;
  };
  std::vector<NodeQuery> node_queries_;
  // The batch the driver is answering (ProcessNodeQueries), under mutex_:
  // a stall or a stop refuses those it has not finished.
  std::vector<std::shared_ptr<NodeAnswer>> node_answering_;
  bool node_closed_ = false;  // CloseNodeQueries; under mutex_
  // The models whose requests are background by configuration (D-069), as
  // options_.background_models was set: what a priority's null restores.
  std::set<std::string, std::less<>> configured_background_;

  // The parse thread's: bodies to parse and results to hand back (under
  // parse_mutex_), the I/O thread woken for each.
  std::mutex parse_mutex_;
  std::condition_variable_any parse_ready_;
  std::deque<std::unique_ptr<Parse>> parse_in_;
  std::vector<std::unique_ptr<Parse>> parse_out_;
  std::jthread parser_;

  // Dedicated PDF parse pool: bodies that may hold PDF documents (so
  // out-of-process llmp-pdf extraction never stalls non-PDF off-thread parses
  // or count_tokens). Results return via parse_out_ under parse_mutex_.
  std::mutex pdf_parse_mutex_;
  std::condition_variable_any pdf_parse_ready_;
  std::deque<std::unique_ptr<Parse>> pdf_parse_in_;
  std::vector<std::jthread> pdf_parsers_;

  VideoJobStore video_jobs_;
  mutable std::mutex sd_mutex_;
  std::string sd_model_checkpoint_;

  // Dynamic live-reload state (SIGHUP / POST /llmp/v1/reload, M3.11).
  mutable std::mutex dynamic_options_mutex_;
  std::optional<DynamicOptions> pending_dynamic_options_;
  std::atomic<bool> dynamic_options_dirty_{false};
  std::atomic<bool> tls_reload_now_{false};

  // Off-driver control and /mcp reverse-proxy workers (bounded, joined before
  // teardown so callbacks never outlive their targets).
  static constexpr std::size_t kMaxControlWorkers = 16;
  struct ControlWorker {
    std::jthread thread;
    std::shared_ptr<std::atomic<bool>> done;
  };
  std::mutex control_workers_mutex_;
  std::vector<ControlWorker> control_workers_;
  mutable std::mutex control_callbacks_mutex_;
  std::atomic<bool> control_callbacks_cleared_{false};
};

}  // namespace llmp::runtime::api

#endif  // LLMP_RUNTIME_API_SERVER_H_
