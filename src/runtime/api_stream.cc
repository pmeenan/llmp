// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "runtime/api_responses.h"
#include "runtime/api_server_internal.h"
#include "runtime/metrics.h"
#include "runtime/reasoning_sig.h"

namespace llmp::runtime::api {
using server_detail::kJson;
using server_detail::Readable;
using server_detail::Refusal;
using server_detail::Seconds;
Server::Stream::Stream(Server& server, Pending& pending, int wake_fd,
                       const std::function<bool()>& on_wake, Clock::time_point started,
                       bool cooperative)
    : server_(server),
      pending_(pending),
      channel_(*pending.channel),
      wake_fd_(wake_fd),
      on_wake_(on_wake),
      started_(pending.started.value_or(started)),
      text_(pending.text ? std::move(*pending.text) : OutputText(pending.request.stop)),
      usage_(pending.usage),
      reasoning_(std::move(pending.reasoning)),
      scores_(std::move(pending.scores)),
      score_bytes_(pending.score_bytes),
      content_(std::move(pending.content)),
      reply_(pending.reply),
      tool_calls_(std::move(pending.tool_calls)),
      tool_count_(pending.tool_count),
      tool_charge_(std::move(pending.tool_charge)),
      text_charge_(std::move(pending.text_charge)),
      pauses_(pending.pauses),
      cooperative_(cooperative) {
  usage_.tier = channel_.tier;
  pending.text.reset();
  if (!pending_.request.stream && !(pending_.audio_speech && pending_.audio_speech->stream) &&
      !(pending_.audio_transcription && pending_.audio_transcription->stream) &&
      server_.options_.deadline_cap) {
    // Set before any work, so a configured deadline ends a long rendering
    // too; Admit then scales it to the request's work, within the cap.
    deadline_ = started_ + *server_.options_.deadline_cap;
  }
}

bool Server::Stream::Admit(const Admission& admission) {
  // Taken up on the serial path: `/metrics` shows it running from here.
  if (!cooperative_) server_.PublishMetrics();
  usage_.prompt_tokens = admission.prompt_tokens;
  floors_ = admission.floors;
  if (!pending_.request.stream && !(pending_.audio_speech && pending_.audio_speech->stream) &&
      !(pending_.audio_transcription && pending_.audio_transcription->stream) &&
      server_.options_.deadline_cap) {
    // A stream has no deadline, nor by default a non-streaming request
    // (D-102); with a cap configured, its work's, at most the cap.
    deadline_ = started_ + ScaledDeadline(server_.options_.stall, *server_.options_.deadline_cap,
                                          floors_, admission.swap_bytes, admission.prompt_tokens,
                                          admission.max_tokens);
  }
  if (pending_.request.choice == 0 && admission.continuation && !admission.continuation->empty() &&
      std::ranges::all_of(*admission.continuation, [](char c) {
        const auto b = static_cast<unsigned char>(c);
        return b >= 0x21 && b <= 0x7E;  // a header value's visible characters
      })) {
    // Every head sent from here carries it: a stream's now, a
    // non-streaming response's with its outcome (D-148).
    const std::scoped_lock lock(server_.mutex_);
    channel_.continuation = *admission.continuation;
  }
  if (pending_.request.stream && !channel_.realtime) {
    const std::scoped_lock lock(server_.mutex_);
    if (!channel_.gone && !channel_.stalled && !channel_.ended) {
      if (pending_.route == Route::kMessages) {
        channel_.PutStart(usage_);
      } else {
        // Send SSE headers and the initial protocol start event (role delta
        // chunk for Chat Completions) immediately on admission (D-045,
        // client-api-baseline.md).
        channel_.SelectChoice(pending_.request.choice);
        channel_.PutStart();
      }
      if (const std::uint64_t retained = channel_.encoder.RetainedBytes();
          retained > channel_.encoder_charge.bytes()) {
        const std::uint64_t more = retained - channel_.encoder_charge.bytes();
        if (!channel_.encoder_charge.Add(*server_.memory_, more, true)) {
          channel_.encoder_charge.Force(*server_.memory_, more);
        }
      }
      if (const std::uint64_t held = channel_.out.capacity(); held > channel_.unread.bytes()) {
        const std::uint64_t more = held - channel_.unread.bytes();
        if (!channel_.unread.Add(*server_.memory_, more, true)) {
          channel_.unread.Force(*server_.memory_, more);
        }
      }
      Dirty();
    }
  }
  server_.WakeIo();
  return Check(std::nullopt, 0);
}

void Server::Stream::ImageWave(std::uint32_t completed, std::uint32_t width) {
  if (!server_detail::DescribeRoute(pending_.route).is_sd_webui || !pending_.image_gen) return;
  wave_width_ = width;
  const std::scoped_lock lock(server_.mutex_);
  channel_.sd_step = completed * pending_.image_gen->num_inference_steps;
}

bool Server::Stream::Next(Phase phase, std::uint64_t size) {
  // On the serial path the unit before this one has completed: the
  // `/metrics` snapshot follows it (a cooperative backend's units publish
  // in ServeCooperative).
  if (phase == Phase::kDecode && server_detail::DescribeRoute(pending_.route).is_sd_webui) {
    const std::scoped_lock lock(server_.mutex_);
    channel_.sd_step = std::min(channel_.sd_steps, channel_.sd_step + wave_width_);
  }
  if (!cooperative_) server_.PublishMetrics();
  return Check(phase, ExpectedSeconds(phase, size, floors_));
}

void Server::Stream::Generated() {
  // From the request's arrival to its first committed token, then between
  // units that commit its tokens (a yielded request's carry on:
  // Pending::emitted), whether or not it streams or its tokens made text
  // yet. Counts only (D-014).
  const Clock::time_point now = Clock::now();
  if (server_.options_.metrics != nullptr) {
    if (metrics::ModelSeries* series = server_.options_.metrics->Find(channel_.model)) {
      if (pending_.emitted) {
        series->inter_token_latency.Observe(Seconds(now - *pending_.emitted));
      } else {
        series->time_to_first_token.Observe(Seconds(now - channel_.queued_at));
      }
    }
  }
  pending_.emitted = now;
  pending_.breakdown.Emitted(now);
  // On the serial path a committed unit is a completed one: the snapshot
  // follows it (a cooperative backend's units publish in ServeCooperative).
  if (!cooperative_) server_.PublishMetrics();
}

bool Server::Stream::Reasoning(std::string_view text) {
  Emit(text_.Reasoning(text));
  return Backpressure() && Check(std::nullopt, 0);
}

bool Server::Stream::Content(std::string_view text, std::vector<TokenLogprob>&& scores) {
  Emit(text_.Content(text, std::move(scores)));
  if (text_.stopped()) {
    Progress(std::nullopt, 0);  // the answer is whole: nothing else to ask
    return false;
  }
  return Backpressure() && Check(std::nullopt, 0);
}

bool Server::Stream::Content(std::string_view text) {
  Emit(text_.Content(text));
  if (text_.stopped()) {
    Progress(std::nullopt, 0);  // the answer is whole: nothing else to ask
    return false;
  }
  return Backpressure() && Check(std::nullopt, 0);
}

bool Server::Stream::ToolCall(const chat::ToolUsePart& call) {
  if (text_.stopped()) return false;
  Emit(text_.Boundary());
  // One whole call is accepted before applying backpressure. All serialization
  // copies and the growing channel/vector are funded before allocating them.
  const std::uint64_t payload = call.name.size() + call.input_json.size();
  const std::uint64_t identity = channel_.id.size() + channel_.model.size() + 32;
  constexpr std::uint64_t framing = 2048;  // three SSE/HTTP envelopes and JSON fields
  const std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max();
  if (payload > (maximum - framing) / 24 || identity > (maximum - framing - (payload * 24)) / 48)
    return false;
  const std::uint64_t wire = framing + (payload * 24) + (identity * 48);
  const std::string id = std::format("call_{}_{}", channel_.id, tool_count_);
  if (!pending_.request.stream) {
    MemoryCharge scratch;
    const auto refuse = [&]() {
      const auto error = MemoryRefusal(*server_.memory_, wire, "the tool-call response");
      const std::scoped_lock lock(server_.mutex_);
      channel_.encoding_error = error;
      channel_.PutError(error);
      Dirty();
      server_.WakeIo();
      return false;
    };
    if (!scratch.Add(*server_.memory_, wire, true)) return refuse();
    const auto capacity = tool_calls_.size() == tool_calls_.capacity()
                              ? std::max<std::size_t>(1, tool_calls_.capacity() * 2)
                              : tool_calls_.capacity();
    const auto growth = (capacity - tool_calls_.capacity()) * sizeof(chat::ToolUsePart);
    const auto retained = tool_charge_.bytes() + growth + (2 * (id.size() + payload + 3));
    MemoryCharge replacement;
    if (!replacement.Add(*server_.memory_, retained, true)) return refuse();
    tool_calls_.reserve(capacity);
    tool_calls_.push_back({.id = id, .name = call.name, .input_json = call.input_json});
    tool_charge_ = std::move(replacement);
    reply_.ToolCall(call.name, call.input_json);  // in the reply the client is handed
    ++tool_count_;
  } else {
    const auto sat_add = [&](std::uint64_t a, std::uint64_t b) {
      std::uint64_t s = 0;
      return __builtin_add_overflow(a, b, &s) ? maximum : s;
    };
    const auto reconcile_unread = [&]() {
      if (const std::uint64_t held = channel_.out.capacity(); held > channel_.unread.bytes()) {
        const std::uint64_t more = held - channel_.unread.bytes();
        if (!channel_.unread.Add(*server_.memory_, more, true)) {
          channel_.unread.Force(*server_.memory_, more);
        }
      }
    };
    bool failed = false;
    {
      std::unique_lock<std::mutex> lock(server_.mutex_);
      if (channel_.gone || channel_.stalled || channel_.ended) return false;
      channel_.SelectChoice(pending_.request.choice);
      channel_.PutStart();
      if (channel_.ended) return false;
      MemoryCharge tool_scratch;
      bool funded = false;
      bool overflow = false;
      std::uint64_t out_bytes = 0;
      std::uint64_t want = 0;
      for (int attempt = 0; attempt < 2; ++attempt) {
        const auto est = channel_.encoder.EstimateToolStartMemory(id, call.name);
        overflow = wire > maximum - est.output_bytes;
        out_bytes = overflow ? maximum : wire + est.output_bytes;
        const std::uint64_t out_growth = overflow ? maximum : channel_.out.GrowthBytes(out_bytes);
        overflow =
            overflow || (out_growth == maximum) || (channel_.out.capacity() > maximum - out_growth);
        const std::uint64_t target_cap = overflow ? maximum : channel_.out.capacity() + out_growth;
        const std::uint64_t out_more =
            target_cap > channel_.unread.bytes() ? target_cap - channel_.unread.bytes() : 0;
        const std::uint64_t tool_retained =
            pending_.route == Route::kResponses ? sat_add(payload * 6, sat_add(identity, 256)) : 0;
        const std::uint64_t retained_delta = sat_add(est.retained_delta, tool_retained);
        const std::uint64_t est_retained =
            sat_add(channel_.encoder.RetainedBytes(), retained_delta);
        const std::uint64_t retained_more = est_retained > channel_.encoder_charge.bytes()
                                                ? est_retained - channel_.encoder_charge.bytes()
                                                : 0;
        const std::uint64_t scratch_a = sat_add(wire, est.scratch_bytes);
        overflow = overflow || (wire > maximum - est.scratch_bytes) ||
                   (scratch_a > maximum - retained_more);
        const std::uint64_t scratch_need = overflow ? maximum : scratch_a + retained_more;
        overflow = overflow || (out_more > maximum - scratch_need);
        want = overflow ? maximum : out_more + scratch_need;
        tool_scratch.Reset();
        funded = !overflow &&
                 (scratch_need == 0 || tool_scratch.Add(*server_.memory_, scratch_need, true)) &&
                 (out_more == 0 || channel_.unread.Add(*server_.memory_, out_more, true));
        if (funded || overflow || attempt != 0 || cooperative_ || !server_.memory_->grows()) {
          break;
        }
        tool_scratch.Reset();
        lock.unlock();
        server_.memory_->Settle();
        lock.lock();
        if (channel_.gone || channel_.stalled || channel_.ended) return false;
      }
      if (!funded) {
        tool_scratch.Reset();
        channel_.encoding_error = MemoryRefusal(*server_.memory_, want, "the tool-call stream");
        channel_.PutError(*channel_.encoding_error);
        reconcile_unread();
        Dirty();
        failed = true;
      } else {
        channel_.out.ReserveNext(static_cast<std::size_t>(out_bytes));
        if (channel_.ollama != Ollama::kNone)
          channel_.OllamaChunk({}, {}, {&call, 1});
        else {
          channel_.Encoded(
              channel_.encoder.ToolStart(channel_.identity(), id, call.name, channel_.sink()));
          if (!channel_.ended) {
            channel_.Encoded(
                channel_.encoder.ToolInput(channel_.identity(), call.input_json, channel_.sink()));
          }
          if (!channel_.ended) {
            channel_.Encoded(channel_.encoder.ToolEnd(channel_.sink()));
          }
        }
        tool_scratch.Reset();
        if (channel_.encoding_error) {
          channel_.encoder_charge.Reset();
          failed = true;
        } else {
          const std::uint64_t actual_retained = channel_.encoder.RetainedBytes();
          if (actual_retained > channel_.encoder_charge.bytes()) {
            const std::uint64_t more = actual_retained - channel_.encoder_charge.bytes();
            if (!channel_.encoder_charge.Add(*server_.memory_, more, true)) {
              channel_.encoder_charge.Force(*server_.memory_, more);
            }
          } else if (actual_retained < channel_.encoder_charge.bytes()) {
            channel_.encoder_charge.Reset();
            if (actual_retained > 0 &&
                !channel_.encoder_charge.Add(*server_.memory_, actual_retained, true)) {
              channel_.encoder_charge.Force(*server_.memory_, actual_retained);
            }
          }
          // In the reply's digest only once encoded (a call that failed to encode
          // never reached the client).
          reply_.ToolCall(call.name, call.input_json);
        }
        reconcile_unread();
        ++tool_count_;
        if (channel_.out.size() > server_.options_.intake.stream_buffer && !channel_.paused) {
          channel_.paused = true;
          channel_.paused_at = Clock::now();
          ++pauses_;
        }
        Dirty();
      }
    }
    server_.WakeIo();
    if (failed) return false;
    return Backpressure() && Check(std::nullopt, 0);
  }
  server_.WakeIo();
  return Backpressure() && Check(std::nullopt, 0);
}

bool Server::Stream::Continue() { return Backpressure() && Check(std::nullopt, 0); }

bool Server::Stream::Paused() const {
  const std::scoped_lock lock(server_.mutex_);
  return PausedLocked();
}

bool Server::Stream::Yielding() const { return yielding_; }

void Server::Stream::SetYielding() { yielding_ = true; }

void Server::Stream::Carry(Pending& pending, bool taken_up) {
  pending.text = std::move(text_);
  pending.usage = usage_;
  pending.reasoning = std::move(reasoning_);
  pending.scores = std::move(scores_);
  pending.score_bytes = score_bytes_;
  pending.content = std::move(content_);
  pending.reply = reply_;
  pending.tool_calls = std::move(tool_calls_);
  pending.tool_count = tool_count_;
  pending.tool_charge = std::move(tool_charge_);
  pending.text_charge = std::move(text_charge_);
  pending.pauses = pauses_;
  if (taken_up) {
    pending.started = started_;
  }
}

int Server::Stream::End(const std::expected<Completion, Error>& result) {
  {
    const std::scoped_lock lock(server_.mutex_);
    if (channel_.encoding_error) {
      return channel_.encoding_error->status;
    }
    if (channel_.stalled || channel_.gone || channel_.ended) {
      return channel_.stalled ? 504 : 499;
    }
  }
  if (pending_.audio_transcription && pending_.audio_transcription->stream && result &&
      !timed_out_ && !stopping_) {
    Emit(text_.Finish());
    usage_.completion_tokens = result->completion_tokens;
    usage_.cached_tokens = result->cached_tokens;
    usage_.cache_write_tokens = result->cache_write_tokens;
    const bool ok = FinishTranscript(TranscriptText(content_));
    {
      const std::scoped_lock lock(server_.mutex_);
      if (!channel_.ended) {
        channel_.PutEnd();
        Dirty();
      }
    }
    server_.WakeIo();
    return ok ? 200 : 499;
  }
  // A non-streaming body (large literal score arrays among them) is the
  // driver's: made without the shared I/O lock, so another connection can
  // still disconnect or read, and charged to the request memory by its
  // allocation, which follows it to the socket.
  std::optional<std::expected<std::string, Error>> body;
  std::string content_type(kJson);
  MemoryCharge body_charge;
  if (channel_.ollama != Ollama::kNone)
    channel_.durations = pending_.breakdown.Finish(channel_.queued_at, Clock::now());
  const auto metadata = [&] {
    std::string members = result->media_fit;
    if (pending_.request.tier_requested || channel_.tier != ServiceTier::kDefault) {
      if (!members.empty()) members += ",";
      members += std::format(R"("service_tier":"{}","fast_mode":{})", TierName(channel_.tier),
                             RequestsFast(channel_.tier));
    }
    return members;
  };
  if (!pending_.request.stream && result && !timed_out_ && !stopping_) {
    EmitLocked(text_.Finish());  // non-streaming: only local strings
    usage_.prediction = result->prediction;
    usage_.completion_tokens = result->completion_tokens;
    usage_.cached_tokens = result->cached_tokens;
    usage_.cache_write_tokens = result->cache_write_tokens;
    usage_.llmp = metadata();
    const Finish finish = FinishReason(text_.stopped(), result->stopped, tool_count_);
    const std::optional<std::string_view> reasoning_view =
        (reasoning_.empty() || pending_.request.exclude_reasoning)
            ? std::nullopt
            : std::optional<std::string_view>(reasoning_);
    std::string reasoning_sig_storage;
    std::optional<std::string_view> reasoning_sig_view;
    if (reasoning_view) {
      const std::string conv_scope = MakeConversationScope(
          pending_.request.model, pending_.route == Route::kMessages
                                      ? std::string_view(pending_.request.claude_session_id)
                                      : std::string_view{});
      reasoning_sig_storage = SignReasoningBlock(
          ReasoningSigContext{.principal_scope = pending_.request.principal_scope,
                              .conversation_scope = conv_scope},
          *reasoning_view);
      reasoning_sig_view = reasoning_sig_storage;
    }
    const std::optional<std::string_view> stop_seq_view =
        text_.stop_sequence() ? std::optional<std::string_view>(*text_.stop_sequence())
                              : std::nullopt;
    // The body's most: what the request memory could hold besides it.
    const std::uint64_t most = server_.memory_->capacity();
    bool funded = true;
    if (pending_.audio_transcription) {
      // A transcription's body (slice P4b): its formats', charged below
      // as it goes to the socket.
    } else if (pending_.route == Route::kMessages) {
      const auto bound =
          MessageJsonBytes(channel_.id, pending_.request.model, content_, tool_calls_,
                           reasoning_view, stop_seq_view, reasoning_sig_view);
      std::uint64_t peak = 0;
      funded = bound &&
               !__builtin_add_overflow(std::uint64_t{*bound}, 512 + usage_.llmp.size(), &peak) &&
               body_charge.Add(*server_.memory_, peak);
      if (!funded)
        body = std::unexpected(
            MemoryRefusal(*server_.memory_, peak, "serializing the completed response"));
    } else if (pending_.route == Route::kGeminiGenerate) {
      const auto bound =
          GeminiGenerateJsonBytes(pending_.request.model, content_, reasoning_view, tool_calls_);
      std::uint64_t peak = 0;
      funded = bound && !__builtin_add_overflow(std::uint64_t{*bound}, 512, &peak) &&
               body_charge.Add(*server_.memory_, peak);
      if (!funded)
        body = std::unexpected(
            MemoryRefusal(*server_.memory_, peak, "serializing the completed response"));
    } else if (pending_.route == Route::kResponses) {
      const auto bound = ResponsesJsonBytes(channel_.id, pending_.request.model, content_,
                                            reasoning_view, tool_calls_, reasoning_sig_view);
      std::uint64_t peak = 0;
      funded = bound &&
               !__builtin_add_overflow(std::uint64_t{*bound}, 512 + usage_.llmp.size(), &peak) &&
               body_charge.Add(*server_.memory_, peak);
      if (!funded)
        body = std::unexpected(
            MemoryRefusal(*server_.memory_, peak, "serializing the completed response"));
    } else if (channel_.ollama != Ollama::kNone || !pending_.literal ||
               pending_.route == Route::kFimCompletions || pending_.route == Route::kInfill) {
      const auto bound = CompletionJsonBytes(
          channel_.id, pending_.request.model, content_, reasoning_view, tool_calls_, {},
          pending_.request.chat_logprobs ? &scores_ : nullptr, reasoning_sig_view);
      std::uint64_t stop_extra = 0;
      bool stop_ok = true;
      if (pending_.route == Route::kInfill && stop_seq_view) {
        stop_ok = !__builtin_mul_overflow(std::uint64_t{stop_seq_view->size()}, std::uint64_t{6},
                                          &stop_extra);
      }
      std::uint64_t peak = 0;
      funded = bound && stop_ok &&
               !__builtin_add_overflow(std::uint64_t{*bound}, stop_extra, &peak) &&
               !__builtin_add_overflow(peak, 512 + usage_.llmp.size(), &peak) &&
               body_charge.Add(*server_.memory_, peak);
      if (!funded)
        body = std::unexpected(
            MemoryRefusal(*server_.memory_, peak, "serializing the completed response"));
    }
    if (funded) {
      if (channel_.interrogate) {
        body = std::string(R"({"caption":)") + detail::Quoted(content_) + "}";
      } else if (channel_.ollama != Ollama::kNone) {
        body = std::expected<std::string, Error>(
            OllamaReply(channel_.ollama == Ollama::kGenerate, channel_.requested_model,
                        channel_.created, content_, reasoning_view.value_or(""), tool_calls_,
                        finish, usage_, channel_.durations));
      } else if (pending_.audio_transcription) {
        AudioTranscriptionResult transcript;
        transcript.text = TranscriptText(content_);
        transcript.language = pending_.audio_transcription->language.value_or("");
        transcript.duration = pending_.audio_transcription->duration_seconds;
        transcript.llmp = result->media_fit;
        auto [type, payload] =
            FormatAudioTranscriptionResponse(*pending_.audio_transcription, transcript);
        content_type = std::move(type);
        body = std::expected<std::string, Error>(std::move(payload));
      } else if (pending_.route == Route::kMessages) {
        const Finish msg_finish =
            (finish == Finish::kStop && stop_seq_view.has_value()) ? Finish::kStopSequence : finish;
        body = std::expected<std::string, Error>(
            MessageJson(channel_.id, pending_.request.model, content_, msg_finish, usage_,
                        tool_calls_, reasoning_view, stop_seq_view, reasoning_sig_view));
      } else if (pending_.route == Route::kGeminiGenerate) {
        body = std::expected<std::string, Error>(GeminiGenerateJson(
            pending_.request.model, content_, finish, usage_, tool_calls_, reasoning_view));
      } else if (pending_.route == Route::kInfill) {
        const Finish infill_finish =
            (finish == Finish::kStop && stop_seq_view.has_value()) ? Finish::kStopSequence : finish;
        body = std::expected<std::string, Error>(
            InfillJson(pending_.request.model, content_, infill_finish, usage_, stop_seq_view));
      } else if (pending_.route == Route::kFimCompletions) {
        body = std::expected<std::string, Error>(CompletionJson(channel_.id, channel_.created,
                                                                pending_.request.model, content_,
                                                                std::nullopt, finish, usage_));
      } else if (pending_.route == Route::kResponses) {
        body = std::expected<std::string, Error>(
            ResponsesJson(channel_.id, channel_.created, pending_.request.model, content_,
                          reasoning_view, finish, usage_, tool_calls_, reasoning_sig_view));
      } else if (pending_.literal) {
        body =
            LiteralCompletionJson(channel_.id, channel_.created, *pending_.literal, content_,
                                  result->literal, finish, usage_, static_cast<std::size_t>(most));
      } else {
        body = std::expected<std::string, Error>(CompletionJson(
            channel_.id, channel_.created, pending_.request.model, content_, reasoning_view, finish,
            usage_, tool_calls_, {}, pending_.request.chat_logprobs ? &scores_ : nullptr,
            reasoning_sig_view,
            channel_.candidates ? std::optional(pending_.request.choice) : std::nullopt));
      }
    }
    std::string().swap(content_);
    std::string().swap(reasoning_);
    std::vector<TokenLogprob>().swap(scores_);
    text_charge_.Reset();
    // Charged as it goes to the socket (on the driver, the request memory
    // grows for it); one that cannot be held beside what slow readers
    // keep is refused (503), so they cannot retain responses without
    // bound.
    if (*body && (*body)->capacity() > body_charge.bytes() &&
        !body_charge.Add(*server_.memory_, (*body)->capacity() - body_charge.bytes())) {
      body = std::unexpected(
          MemoryRefusal(*server_.memory_, (*body)->capacity(), "the completed response"));
    }
    timed_out_ = timed_out_ || Clock::now() > deadline_;
  }
  int status = 200;
  // A streamed reply's tail (local text only), digested before the lock so
  // the reply's digest is whole when its fits are remembered (below).
  std::optional<OutputText::Out> tail;
  if (pending_.request.stream && result) {
    tail = text_.Finish();
    reply_.Text(tail->content);
  }
  // Its new images' fits, remembered under the reply the client is handed
  // now (P3a-3c; runtime::FitMemo): its later turns replay that reply. Made
  // before the response is handed to the I/O thread, so a client's next
  // turn finds them, and outside the server's lock, so the memo's insert
  // and sweep never stall other connections' I/O. A client that goes in
  // between leaves an entry only an exact replay of that reply matches,
  // holding the fit the reply used.
  if (result && result->remember_fits && !result->yielded && !timed_out_ && !stopping_ &&
      (pending_.request.stream || (body && *body))) {
    bool live = false;
    {
      const std::scoped_lock lock(server_.mutex_);
      live = !channel_.stalled && !channel_.gone && !channel_.encoding_error;
    }
    if (live) result->remember_fits(reply_.Finish(), server_.memory_);
  }
  // The single driver retires siblings in any order. Keep each paid choice
  // until the final envelope, counting prompt work only once.
  if (auto* group = channel_.candidates.get(); group && result) {
    auto& total = group->total;
    if (pending_.request.choice == 0) {
      total.tier = usage_.tier;
      total.prompt_tokens = usage_.prompt_tokens;
      total.cached_tokens = result->cached_tokens;
      total.cache_write_tokens = result->cache_write_tokens;
      total.llmp = metadata();
    }
    total.completion_tokens += result->completion_tokens;
    total.prediction.accepted += result->prediction.accepted;
    total.prediction.rejected += result->prediction.rejected;
    if (!pending_.request.stream && body && *body) {
      group->choices[pending_.request.choice] = std::move(**body);
      group->charges[pending_.request.choice] = std::move(body_charge);
      if (group->finished + 1 == group->choices.size()) {
        std::uint64_t bytes =
            2048 + channel_.id.size() + 6 * channel_.model.size() + total.llmp.size();
        for (auto& choice : group->choices) bytes += choice.size() + 1;
        if (!body_charge.Add(*server_.memory_, 2 * bytes))
          body = std::unexpected(Refusal(503, "insufficient memory for choices"));
        else
          **body =
              ChoicesJson(channel_.id, channel_.created, channel_.model, group->choices, total);
        group->choices.clear();
        group->charges.clear();
      }
    }
  }
  {
    std::unique_lock<std::mutex> lock(server_.mutex_);
    if (channel_.ended && channel_.candidates) return 499;
    if (channel_.candidates) ++channel_.candidates->finished;
    if (channel_.stalled || channel_.gone) {
      // The watchdog answered it (a 504), or the client closed the
      // request or stopped reading (499, logged only).
      return channel_.stalled ? 504 : 499;
    }
    if (!result) {
      Error error = result.error();
      // A transcription's turn content is the route's uploaded file.
      if (pending_.audio_transcription && error.param == "messages") error.param = "file";
      channel_.PutError(error);
      channel_.encoder_charge.Reset();
      status = error.status;
    } else {
      if (tail) {
        for (int attempt = 0; attempt < 2; ++attempt) {
          const bool need_settle = EmitLocked(
              *tail, /*digested=*/true,
              /*allow_settle=*/attempt == 0 && !cooperative_ && server_.memory_->grows());
          if (!need_settle) break;
          lock.unlock();
          server_.memory_->Settle();
          lock.lock();
          if (channel_.stalled || channel_.gone) {
            return channel_.stalled ? 504 : 499;
          }
        }
      }
      usage_.prediction = result->prediction;
      usage_.completion_tokens = result->completion_tokens;
      usage_.cached_tokens = result->cached_tokens;
      usage_.cache_write_tokens = result->cache_write_tokens;
      usage_.llmp = metadata();
      if (channel_.encoding_error) {
        status = channel_.encoding_error->status;
      } else if (timed_out_ || stopping_) {
        const Error error =
            timed_out_ ? Refusal(504, std::format("the request passed its {} s deadline",
                                                  std::chrono::duration_cast<std::chrono::seconds>(
                                                      deadline_ - started_)
                                                      .count()))
                       : Refusal(503, "the runtime is stopping");
        if (stopping_) {
          channel_.keep_alive = false;
        }
        channel_.PutError(error);
        channel_.encoder_charge.Reset();
        status = error.status;
      } else {
        const Finish finish = FinishReason(text_.stopped(), result->stopped, tool_count_);
        if (pending_.request.stream) {
          channel_.SelectChoice(pending_.request.choice);
          channel_.PutStart();
          const auto maximum = std::numeric_limits<std::uint64_t>::max();
          MemoryCharge finish_scratch;
          bool funded = false;
          bool overflow = false;
          std::uint64_t est_out_bytes = 0;
          std::uint64_t want = 0;
          for (int attempt = 0; attempt < 2; ++attempt) {
            const auto est = channel_.encoder.EstimateEndMemory(channel_.identity(), usage_);
            est_out_bytes = est.output_bytes;
            const std::uint64_t out_growth = channel_.out.GrowthBytes(est.output_bytes);
            overflow = (out_growth == maximum) || (channel_.out.capacity() > maximum - out_growth);
            const std::uint64_t target_cap =
                overflow ? maximum : channel_.out.capacity() + out_growth;
            const std::uint64_t out_more =
                target_cap > channel_.unread.bytes() ? target_cap - channel_.unread.bytes() : 0;
            const std::uint64_t scratch_need = est.scratch_bytes > maximum - est.retained_delta
                                                   ? maximum
                                                   : est.scratch_bytes + est.retained_delta;
            overflow = overflow || (est.scratch_bytes > maximum - est.retained_delta) ||
                       (out_more > maximum - scratch_need);
            want = overflow ? maximum : out_more + scratch_need;
            finish_scratch.Reset();
            funded =
                !overflow &&
                (scratch_need == 0 || finish_scratch.Add(*server_.memory_, scratch_need, true)) &&
                (out_more == 0 || channel_.unread.Add(*server_.memory_, out_more, true));
            if (funded || overflow || attempt != 0 || cooperative_ || !server_.memory_->grows()) {
              break;
            }
            finish_scratch.Reset();
            lock.unlock();
            server_.memory_->Settle();
            lock.lock();
            if (channel_.stalled || channel_.gone) {
              return channel_.stalled ? 504 : 499;
            }
          }
          if (!funded) {
            finish_scratch.Reset();
            channel_.encoding_error =
                MemoryRefusal(*server_.memory_, want, "serializing the completed stream");
            channel_.PutError(*channel_.encoding_error);
            channel_.encoder_charge.Reset();
            if (const std::uint64_t held = channel_.out.capacity();
                held > channel_.unread.bytes()) {
              const std::uint64_t more = held - channel_.unread.bytes();
              if (!channel_.unread.Add(*server_.memory_, more, true)) {
                channel_.unread.Force(*server_.memory_, more);
              }
            }
            status = channel_.encoding_error->status;
          } else {
            channel_.out.ReserveNext(static_cast<std::size_t>(est_out_bytes));
            const std::optional<std::string_view> stop_seq_view =
                text_.stop_sequence() ? std::optional<std::string_view>(*text_.stop_sequence())
                                      : std::nullopt;
            const Finish stream_finish = (pending_.route == Route::kMessages &&
                                          finish == Finish::kStop && stop_seq_view.has_value())
                                             ? Finish::kStopSequence
                                             : finish;
            channel_.PutFinish(stream_finish,
                               channel_.candidates ? channel_.candidates->total : usage_,
                               pending_.request.include_usage, stop_seq_view);
            finish_scratch.Reset();
            channel_.encoder_charge.Reset();
            if (const std::uint64_t held = channel_.out.capacity();
                held > channel_.unread.bytes()) {
              const std::uint64_t more = held - channel_.unread.bytes();
              if (!channel_.unread.Add(*server_.memory_, more, true)) {
                channel_.unread.Force(*server_.memory_, more);
              }
            }
            if (channel_.encoding_error) {
              status = channel_.encoding_error->status;
            }
          }
        } else if (!body || !*body) {
          const Error error =
              body ? body->error() : Refusal(500, "the response was not made", "internal");
          channel_.PutError(error);
          channel_.encoder_charge.Reset();
          status = error.status;
        } else {
          if (channel_.candidates && !channel_.identity().last_choice) return 200;
          channel_.PutHead(200, content_type, (*body)->size());
          channel_.response = std::move(body_charge);
          channel_.body = std::move(**body);
          channel_.PutEnd();
        }
      }
    }
    Dirty();
  }
  server_.WakeIo();
  return status;
}

const Usage& Server::Stream::usage() const { return usage_; }

std::uint64_t Server::Stream::pauses() const { return pauses_; }

void Server::Stream::Dirty() {
  if (!channel_.dirty) {
    channel_.dirty = true;
    server_.dirty_.push_back(channel_.connection);
  }
}

bool Server::Stream::EmitLocked(const OutputText::Out& out, bool digested, bool allow_settle) {
  if (!digested) reply_.Text(out.content);  // what the client will replay of the reply
  if (!pending_.request.stream) {
    reasoning_ += out.reasoning;
    content_ += out.content;
    for (const auto& score : out.scores) {
      score_bytes_ += ChatLogprobBytes(std::span(&score, 1)).value_or(0) + sizeof(TokenLogprob);
      scores_.push_back(score);
    }
    // The text so far, charged by its allocation as it grows (bounded by
    // the context's tokens). Already held: past the grant it is charged
    // anyway, for the driver to grow it, and later charges wait.
    const std::uint64_t held = reasoning_.capacity() + content_.capacity() + score_bytes_;
    if (held > text_charge_.bytes()) {
      text_charge_.Force(*server_.memory_, held - text_charge_.bytes());
    }
    return false;
  }
  if (channel_.gone || channel_.stalled || channel_.ended ||
      (out.reasoning.empty() && out.content.empty() && out.scores.empty())) {
    return false;
  }
  channel_.SelectChoice(pending_.request.choice);
  channel_.PutStart();
  const auto maximum = std::numeric_limits<std::uint64_t>::max();
  const auto sat_add = [&](std::uint64_t a, std::uint64_t b) {
    std::uint64_t s = 0;
    return __builtin_add_overflow(a, b, &s) ? maximum : s;
  };
  const bool emit_reasoning = !out.reasoning.empty() && !pending_.request.exclude_reasoning;
  StreamEncoder::MemoryEstimate est;
  if (emit_reasoning) {
    const auto r_est = channel_.encoder.EstimateTextMemory(StreamText::kReasoning, out.reasoning);
    est.retained_delta = sat_add(est.retained_delta, r_est.retained_delta);
    est.output_bytes = sat_add(est.output_bytes, r_est.output_bytes);
    est.scratch_bytes = sat_add(est.scratch_bytes, r_est.scratch_bytes);
  }
  if (!out.content.empty()) {
    const auto c_est = channel_.encoder.EstimateTextMemory(StreamText::kContent, out.content);
    est.retained_delta = sat_add(est.retained_delta, c_est.retained_delta);
    est.output_bytes = sat_add(est.output_bytes, c_est.output_bytes);
    est.scratch_bytes = sat_add(est.scratch_bytes, c_est.scratch_bytes);
    // When both reasoning and content arrive in one chunk on /v1/responses,
    // PutText(kReasoning) opens/extends the thinking block and PutText(kContent)
    // immediately closes it; include worst-case JSON-quoted out.reasoning.
    if (emit_reasoning && pending_.route == Route::kResponses) {
      std::uint64_t q_r = 0;
      const std::uint64_t q_r_bound =
          __builtin_mul_overflow(static_cast<std::uint64_t>(out.reasoning.size()), std::uint64_t{6},
                                 &q_r)
              ? maximum
              : sat_add(q_r, 320);
      const std::uint64_t three_r =
          __builtin_mul_overflow(q_r_bound, std::uint64_t{3}, &q_r) ? maximum : q_r;
      const std::uint64_t two_r =
          __builtin_mul_overflow(q_r_bound, std::uint64_t{2}, &q_r) ? maximum : q_r;
      est.retained_delta = sat_add(est.retained_delta, q_r_bound);
      est.output_bytes = sat_add(est.output_bytes, three_r);
      est.scratch_bytes = sat_add(est.scratch_bytes, two_r);
    }
  }
  const std::uint64_t est_retained = sat_add(channel_.encoder.RetainedBytes(), est.retained_delta);
  const std::uint64_t retained_more = est_retained > channel_.encoder_charge.bytes()
                                          ? est_retained - channel_.encoder_charge.bytes()
                                          : 0;
  const std::uint64_t out_growth =
      est.output_bytes > 0 ? channel_.out.GrowthBytes(est.output_bytes) : 0;
  const bool out_overflow =
      (out_growth == maximum) || (channel_.out.capacity() > maximum - out_growth);
  const std::uint64_t target_cap = out_overflow ? maximum : channel_.out.capacity() + out_growth;
  const std::uint64_t close_out_more = est.output_bytes > 0 && target_cap > channel_.unread.bytes()
                                           ? target_cap - channel_.unread.bytes()
                                           : 0;
  const bool sum_overflow = out_overflow || (est.scratch_bytes > maximum - retained_more) ||
                            ((est.scratch_bytes + retained_more) > maximum - close_out_more);
  const std::uint64_t hold_need = sum_overflow ? maximum : est.scratch_bytes + retained_more;
  const std::uint64_t total_need = sum_overflow ? maximum : hold_need + close_out_more;
  MemoryCharge text_hold;
  const bool funded =
      !sum_overflow && (hold_need == 0 || text_hold.Add(*server_.memory_, hold_need, true)) &&
      (close_out_more == 0 || channel_.unread.Add(*server_.memory_, close_out_more, true));
  if (!funded) {
    if (allow_settle && !sum_overflow) {
      return true;
    }
    const std::uint64_t want = total_need;
    text_hold.Reset();
    channel_.encoding_error = MemoryRefusal(*server_.memory_, want, "the streamed response");
    channel_.PutError(*channel_.encoding_error);
    if (const std::uint64_t held = channel_.out.capacity(); held > channel_.unread.bytes()) {
      const std::uint64_t more = held - channel_.unread.bytes();
      if (!channel_.unread.Add(*server_.memory_, more, true)) {
        channel_.unread.Force(*server_.memory_, more);
      }
    }
    Dirty();
    return false;
  }
  if (est.output_bytes > 0) {
    channel_.out.ReserveNext(static_cast<std::size_t>(est.output_bytes));
  }
  if (emit_reasoning) {
    channel_.PutText(StreamText::kReasoning, out.reasoning);
  }
  if (!out.content.empty() || !out.scores.empty()) {
    std::string scores;
    AppendChatLogprobEntries(out.scores, scores);
    channel_.PutText(StreamText::kContent, out.content, scores);
  }
  text_hold.Reset();
  if (channel_.encoding_error) {
    channel_.encoder_charge.Reset();
  } else {
    const std::uint64_t actual_retained = channel_.encoder.RetainedBytes();
    if (actual_retained > channel_.encoder_charge.bytes()) {
      const std::uint64_t more = actual_retained - channel_.encoder_charge.bytes();
      if (!channel_.encoder_charge.Add(*server_.memory_, more, true)) {
        channel_.encoder_charge.Force(*server_.memory_, more);
      }
    } else if (actual_retained < channel_.encoder_charge.bytes()) {
      channel_.encoder_charge.Reset();
      if (actual_retained > 0 &&
          !channel_.encoder_charge.Add(*server_.memory_, actual_retained, true)) {
        channel_.encoder_charge.Force(*server_.memory_, actual_retained);
      }
    }
  }
  ChargeUnreadLocked();
  return false;
}

void Server::Stream::ChargeUnreadLocked() {
  // The unread output, charged as it grows (within the grant: this is
  // the middle of a unit, where the driver does not reclaim). What the
  // request memory cannot take now is still held, charged past the grant
  // for the driver to grow it, and pauses the request like a reader
  // behind.
  bool over = false;
  if (const std::uint64_t held = channel_.out.capacity(); held > channel_.unread.bytes()) {
    const std::uint64_t more = held - channel_.unread.bytes();
    if (!channel_.unread.Add(*server_.memory_, more, true)) {
      channel_.unread.Force(*server_.memory_, more);
      over = true;
    }
  }
  if (over || channel_.out.size() > server_.options_.intake.stream_buffer) {
    // A reader this far behind gets backpressure (D-102): the request
    // pauses at this completed step until the I/O thread has handed the
    // buffer to the socket (Server::Flush clears it), instead of the
    // buffer growing or the client being dropped.
    if (!channel_.paused) {
      channel_.paused = true;
      channel_.paused_at = Clock::now();
      ++pauses_;
    }
  }
  Dirty();
}

bool Server::Stream::MediaWrite(std::string_view type, std::string_view bytes) {
  {
    const std::scoped_lock lock(server_.mutex_);
    if (channel_.gone || channel_.ended || channel_.stalled) return false;
    if (!channel_.head_sent) {
      channel_.transcript_sent = true;
      channel_.PutHead(200, type, std::nullopt);
    }
    channel_.PutBody(bytes);
    ChargeUnreadLocked();
  }
  server_.WakeIo();
  return Continue();
}

bool Server::Stream::TranscriptDelta(std::string_view text) {
  if (!pending_.audio_transcription || !pending_.audio_transcription->stream) return false;
  return MediaWrite(
      "text/event-stream",
      "event: transcript.text.delta\ndata: {\"type\":\"transcript.text.delta\",\"delta\":" +
          detail::Quoted(text) + "}\n\n");
}
bool Server::Stream::FinishTranscript(std::string_view text) {
  if (!channel_.transcript_sent && !text.empty() && !TranscriptDelta(text)) return false;
  return MediaWrite(
      "text/event-stream",
      "event: transcript.text.done\ndata: {\"type\":\"transcript.text.done\",\"text\":" +
          detail::Quoted(text) + "}\n\n");
}

bool Server::Stream::PausedLocked() const {
  return channel_.paused && !channel_.gone && !channel_.stalled;
}

bool Server::Stream::Backpressure() {
  if (yielding_) {
    return false;
  }
  if (channel_.realtime || cooperative_ ||
      (!pending_.request.stream &&
       !(pending_.audio_transcription && pending_.audio_transcription->stream))) {
    return true;
  }
  {
    const std::scoped_lock lock(server_.mutex_);
    if (!PausedLocked()) {
      return true;
    }
  }
  const bool go_on = server_.AwaitReaders(
      [this] { return PausedLocked() && !server_.YieldDueLocked(channel_, Clock::now()); },
      wake_fd_, on_wake_);
  if (!go_on) {
    stopping_ = true;
    return false;
  }
  const std::scoped_lock lock(server_.mutex_);
  if (PausedLocked() && server_.YieldDueLocked(channel_, Clock::now())) {
    yielding_ = true;
    return false;
  }
  return true;
}

void Server::Stream::Emit(const OutputText::Out& out) {
  if (!pending_.request.stream) {
    (void)EmitLocked(out);  // local text only
    if (pending_.audio_transcription && pending_.audio_transcription->stream &&
        !out.content.empty())
      (void)TranscriptDelta(out.content);
    return;
  }
  for (int attempt = 0; attempt < 2; ++attempt) {
    bool need_settle = false;
    {
      const std::scoped_lock lock(server_.mutex_);
      need_settle =
          EmitLocked(out, /*digested=*/attempt != 0,
                     /*allow_settle=*/attempt == 0 && !cooperative_ && server_.memory_->grows());
    }
    if (!need_settle) {
      break;
    }
    server_.memory_->Settle();
  }
  server_.WakeIo();
}

void Server::Stream::Progress(std::optional<Phase> next, double expected) {
  if (cooperative_) {
    return;  // the driver declares and completes units, not channel polling
  }
  std::optional<std::string> recovered;
  {
    const std::scoped_lock lock(server_.mutex_);
    recovered = server_.BeatLocked(next.value_or(server_.watchdog_.health().phase), expected,
                                   channel_.model);
  }
  server_.Recovered(recovered);
}

bool Server::Stream::Check(std::optional<Phase> next, double expected) {
  Progress(next, expected);
  if (!cooperative_) {
    // Between a serial request's steps the driver settles the request
    // memory (a cohort's settles between its units, Backend::Maintain),
    // so bodies and parses waiting for it do not wait for the request.
    server_.memory_->Settle();
  }
  if (timed_out_ || stopping_ || yielding_) {
    return false;
  }
  {
    const std::scoped_lock lock(server_.mutex_);
    stopping_ = stopping_ || server_.stopping_;
    if (stopping_ || channel_.interrupted || channel_.gone || channel_.stalled || channel_.ended) {
      return false;
    }
  }
  if (Clock::now() > deadline_) {
    timed_out_ = true;
    return false;
  }
  if (Readable(wake_fd_) && on_wake_()) {
    stopping_ = true;
    const std::scoped_lock lock(server_.mutex_);
    server_.stopping_ = true;
    return false;
  }
  return true;
}

}  // namespace llmp::runtime::api
