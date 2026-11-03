// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/service_backend.h"

#include <filesystem>
#include <fstream>
#include <random>
#include <thread>

#include "base/json.h"
#include "base/media.h"

namespace llmp::runtime::service_detail {
namespace {
constexpr auto kDrainPoll = std::chrono::milliseconds(20);
}
NodeBackend::NodeBackend(Server& server, const config::NodeConfig& config,
                         std::shared_ptr<RequestMemory> memory, std::FILE* log, HangLadder* ladder)
    : server_(server),
      config_(config),
      starvation_bound_seconds_(static_cast<double>(config.client.starvation_bound_seconds)),
      memory_(std::move(memory)),
      log_(log),
      ladder_(ladder) {}

api::CooperativeBackend* NodeBackend::cooperative() { return this; }

std::vector<api::ModelInfo> NodeBackend::Models() const {
  std::vector<api::ModelInfo> models;
  for (const config::ModelEntry& entry : config_.models) {
    Served* m = server_.Find(entry.name);
    if (m != nullptr && m->llm()) {
      const auto& l = static_cast<Llm&>(*m);
      models.push_back({.name = entry.name,
                        .chat = true,
                        .context = l.usable_context(),
                        .render_bytes = l.render_bytes(),
                        .image = false,
                        .audio = static_cast<bool>(m->speech_synthesizer()) ||
                                 static_cast<bool>(m->audio_transcriber()),
                        .speech = static_cast<bool>(m->speech_synthesizer()),
                        .transcription = static_cast<bool>(m->audio_transcriber()),
                        .video = static_cast<bool>(m->video_generator())});
      continue;
    }
    const bool is_image = m != nullptr ? (dynamic_cast<const Image*>(m) != nullptr)
                                       : static_cast<bool>(entry.composition);
    const bool is_speech = m != nullptr && static_cast<bool>(m->speech_synthesizer());
    const bool is_transcribe = m != nullptr && static_cast<bool>(m->audio_transcriber());
    const bool is_video = m != nullptr && static_cast<bool>(m->video_generator());
    if (m != nullptr || entry.composition) {
      models.push_back({.name = entry.name,
                        .chat = false,
                        .context = 0,
                        .render_bytes = 0,
                        .image = is_image && !is_speech && !is_transcribe && !is_video,
                        .audio = is_speech || is_transcribe,
                        .speech = is_speech,
                        .transcription = is_transcribe,
                        .video = is_video});
    }
  }
  return models;
}

namespace {
class DummyExchange final : public api::Exchange {
 public:
  bool Admit(const Admission&) override { return true; }
  bool Next(Phase, std::uint64_t) override { return true; }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view) override { return true; }
  bool Continue() override { return true; }
};
}  // namespace

std::expected<api::Completion, api::Error> NodeBackend::Complete(const api::ChatRequest& request,
                                                                 api::Exchange& exchange) {
  Served* m = server_.Find(request.model);
  if (m == nullptr || !m->llm()) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  auto& l = static_cast<Llm&>(*m);
  auto rendered = PrepareChat(l, request, exchange, *memory_);
  if (!rendered) {
    return std::unexpected(rendered.error());
  }
  return SerialChat(l, request, exchange, std::move(*rendered), nullptr);
}

std::expected<api::Completion, api::Error> NodeBackend::Resume(const api::ChatRequest& request,
                                                               api::Exchange& exchange,
                                                               const api::Yielded& from) {
  Served* m = server_.Find(request.model);
  if (m == nullptr || !m->llm()) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  // Only this backend yields, so only its continuations come back.
  const auto& resume = static_cast<const ChatResume&>(from);
  return SerialChat(static_cast<Llm&>(*m), request, exchange, resume.rendered, &resume);
}

std::expected<api::Completion, api::Error> NodeBackend::SerialChat(Llm& l,
                                                                   const api::ChatRequest& request,
                                                                   api::Exchange& exchange,
                                                                   ChatPrompt rendered,
                                                                   const ChatResume* resume) {
  server_.TouchActivity();
  Served* const m = &l;
  // Continuing: the prompt and everything generated so far (the state
  // holds most of it), and the generation's remaining tokens.
  std::vector<std::int32_t> continued;
  if (resume != nullptr) {
    continued = resume->history;
  }
  MemoryCharge token_charge;
  if (auto refused =
          FundHistory(token_charge, *memory_, continued.capacity() * sizeof(std::int32_t), false)) {
    return std::unexpected(*refused);
  }
  const std::vector<std::int32_t>& tokens = resume != nullptr ? continued : rendered.tokens();
  const auto prompt = static_cast<std::uint32_t>(rendered.tokens().size());
  const std::uint32_t done =
      resume != nullptr ? static_cast<std::uint32_t>(resume->generation.tokens.size()) : 0;
  const std::uint32_t max_tokens = rendered.max_tokens - done;
  // What making the model resident pages in: its weights and its state,
  // and the resident conversation's state written back (an upper bound;
  // the watchdog allows the swap for it, watchdog.h).
  std::uint64_t swap_bytes = 0;
  if (server_.resident() != m) {
    swap_bytes = m->weight_read_bytes() + l.state_snapshot_bytes();
    if (Served* out = server_.resident(); out != nullptr && out->llm()) {
      swap_bytes += static_cast<Llm&>(*out).state_snapshot_bytes();
    }
  }
  const Floors floors = l.floors();
  // Its usage: what so far it continues from.
  const auto so_far = [&](std::uint32_t cached) {
    return api::Completion{.completion_tokens = done,
                           .cached_tokens = resume != nullptr ? resume->reused : cached,
                           .stopped = false,
                           .literal = {},
                           .yielded = nullptr};
  };
  if (!exchange.Admit({.prompt_tokens = prompt,
                       .max_tokens = max_tokens,
                       .swap_bytes = swap_bytes,
                       .floors = floors})) {
    return so_far(0);
  }

  GenerateOptions options{.max_tokens = rendered.max_tokens,
                          .extra_stops = l.ChatStops(),
                          .stop = true,
                          .keep_logits = false,
                          .sampling = std::nullopt,
                          .seed = 0,
                          .on_tokens = {}};
  if (resume != nullptr) {
    options.sampling = resume->sampling;
    options.seed = resume->seed;
  } else if (auto sampling = SamplingOf(request, l)) {
    options.sampling = sampling;
    options.seed = request.seed.value_or(RandomSeed());
  }
  ChatOutput output(l, exchange, rendered.reasoning, rendered.tools, rendered.output_charge);
  options.prepare_output = [&](std::uint32_t tokens) { return output.PrepareUnit(tokens); };
  if (rendered.tools) options.tool_sampling = rendered.tools->sampling;
  if (resume != nullptr) {
    output.Restore(resume->output);
  }
  Generation generation = resume != nullptr ? resume->generation : Generation{};
  if (resume != nullptr && !output.Drain()) {
    if (output.error()) return std::unexpected(*output.error());
    if (exchange.Yielding()) {
      auto kept =
          KeepContinuation(rendered, generation, options, output.Save(), resume->reused, *memory_);
      if (!kept) return std::unexpected(kept.error());
      return api::Completion{.completion_tokens = done,
                             .cached_tokens = resume->reused,
                             .stopped = generation.stopped,
                             .literal = {},
                             .yielded = std::move(*kept)};
    }
    return so_far(resume->reused);
  }
  std::optional<api::Error> token_problem;
  std::optional<api::Error> constraint_problem;
  options.on_tokens = [&](std::span<const std::int32_t> fresh) {
    server_.TouchActivity();
    const std::uint64_t held =
        (generation.tokens.capacity() + continued.capacity()) * sizeof(std::int32_t);
    token_problem = FundHistory(token_charge, *memory_, held, true);
    return !token_problem && output.Push(fresh);
  };
  std::uint32_t reused = 0;
  PrefillRun prefill;
  // Each chunk is a unit the watchdog allows for its rows (watchdog.h).
  const PrefillGoOn go_on = [&exchange](std::uint32_t rows) {
    return exchange.Next(Phase::kPrefill, rows);
  };
  const bool needs_model = max_tokens != 0 && !generation.stopped;
  if (needs_model) {
    if (server_.resident() != m && !exchange.Next(Phase::kSwap, swap_bytes)) {
      return so_far(0);
    }
    if (auto refused = ActivateFor(*m, m->name()); refused) {
      return std::unexpected(std::move(*refused));
    }
    // A swap is one program (about 10 s on a Spark), watched as one unit
    // at its bytes; whatever ended the request meanwhile (the client gone,
    // the backend stalled, the deadline, the runtime stopping) ends it
    // here, before any of its model work. The exchange answers for it.
    if (!exchange.Continue()) {
      return so_far(0);
    }
  }
  // Idle branches' retained state gives way to this request, the largest
  // first; a refusal it still meets fails the request alone.
  const ScopedReclaim reclaim(l, SerialReclaim(l));
  SerialCapacity capacity(l);
  const auto run = [&]() -> Status {
    // Between chunks, whatever ends the request (the client gone, the
    // backend stalled, the deadline, the runtime stopping) stops the
    // prefill: an ordinary end, the state holding the chunks that ran
    // (serving.h Llm::Prefill).
    if (max_tokens == 0 || generation.stopped) return {};
    std::vector<float> last;
    if (auto r =
            l.PreparePrompt(tokens, rendered.stable_boundary, last, reused, go_on, &prefill, false,
                            resume != nullptr, rendered.prefix_boundary, rendered.caller_scope);
        !r) {
      return capacity(r, "the prompt could not be processed: ");
    }
    if (prefill.stopped || max_tokens == 0 || generation.stopped ||
        !exchange.Next(Phase::kDecode, 0)) {
      return {};  // the state holds what ran; the exchange answers for why
    }
    auto generated = l.Generate(last, options, generation, resume != nullptr);
    // Any refusal by the request's tool grammar (no allowed candidate, a token
    // or forced span outside it) is this request's alone, as in a cohort.
    if (!generated && options.tool_sampling && options.tool_sampling->refused() &&
        l.generation_cohort_usable()) {
      constraint_problem =
          Failure(500, "the generation was refused by its tool constraint: " + generated.error(),
                  "tool_output_invalid");
      return {};  // EndRequest still authenticates retirement before this is returned.
    }
    return capacity(std::move(generated), "the generation failed: ");
  };
  auto ran = needs_model ? server_.InRequest(*m, run) : Status{};
  if (!ran) {
    if (server_.node().TakeHangCancelled()) {
      return std::unexpected(RecoverFromHang(*m, std::format("{}'s request", m->name())));
    }
    Fail(std::format("{}'s request: {}", m->name(), ran.error()));
    return std::unexpected(Failure(500, "the generation failed; the runtime is stopping"));
  }
  if (server_.node().TakeHangCancelled()) {
    // A step ended after its request was cancelled for a hang: the reply
    // so far stands, and the model is reset for the next.
    (void)RecoverFromHang(*m, std::format("{}'s request", m->name()));
  }
  if (capacity.refusal()) {
    RefusedAlone(l);
    return std::unexpected(Failure(500, *capacity.refusal()));
  }
  if (token_problem) {
    return std::unexpected(*token_problem);
  }
  if (constraint_problem) return std::unexpected(*constraint_problem);
  if (prefill.stopped) {
    // Token counts and times only (D-014); the exchange answers for why.
    Say(log_, std::format("{}'s prefill stopped after {} chunks: the state holds {} of the "
                          "prompt's {} tokens",
                          m->name(), prefill.chunks, l.history().size(), tokens.size()));
    return so_far(reused);
  }
  // Its output finished once its generation is complete, also when it yields
  // its place (FinishOrCarry, as a cohort member's): a finish the yield
  // paused continues, as does a generation under way. There may be no
  // further GPU work, but accepted bytes must still reach the client exactly
  // once.
  const bool continues = !generation.stopped && generation.tokens.size() < rendered.max_tokens;
  const bool carry = FinishOrCarry(output, !continues, generation.stopped, exchange.Yielding());
  if (output.error()) return std::unexpected(*output.error());
  if (carry) {
    auto yielded = KeepContinuation(rendered, generation, options, output.Save(),
                                    resume != nullptr ? resume->reused : reused, *memory_);
    if (!yielded) return std::unexpected(yielded.error());
    return api::Completion{
        .completion_tokens = static_cast<std::uint32_t>(generation.tokens.size()),
        .cached_tokens = (*yielded)->reused,
        .stopped = generation.stopped,
        .literal = {},
        .yielded = std::move(*yielded)};
  }
  if (ladder_ != nullptr) {
    ladder_->Served(m->name());  // a later hang may reset it again
  }
  server_.TouchActivity();
  return api::Completion{.completion_tokens = static_cast<std::uint32_t>(generation.tokens.size()),
                         .cached_tokens = resume != nullptr ? resume->reused : reused,
                         .stopped = generation.stopped,
                         .literal = {},
                         .yielded = nullptr};
}

std::expected<api::Completion, api::Error> NodeBackend::Complete(
    const api::CompletionRequest& request, api::Exchange& exchange) {
  // A request's activity, as a chat turn's (shared mode's idle release).
  server_.TouchActivity();
  const auto& controls = request.options;
  Served* model = server_.Find(controls.model);
  if (model == nullptr || !model->llm()) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  auto& llm = static_cast<Llm&>(*model);
  // A response's most: what the request memory holds (D-102); its score
  // rows are charged to it before any work (below).
  const auto response_bytes = static_cast<std::size_t>(memory_->capacity());
  auto prompt = api::PrepareLiteralPrompt(request, llm.tokenizer(), llm.usable_context(),
                                          response_bytes, memory_.get());
  if (!prompt) {
    return std::unexpected(prompt.error());
  }
  auto prompt_tokens = api::PromptTokens::Hold(std::move(prompt->tokens), *memory_);
  if (!prompt_tokens) {
    return std::unexpected(prompt_tokens.error());
  }
  const auto& tokens = (*prompt_tokens)->values();
  const auto max_tokens = controls.max_tokens.value_or(16);
  const bool score_prompt = request.prompt_logprobs || (request.echo && request.logprobs);
  api::Completion result;
  result.literal.prompt_text = std::move(prompt->text);
  std::size_t budget = 1024 + (6 * result.literal.prompt_text.size());
  if (budget > response_bytes) {
    return std::unexpected(Failure(413, "prompt echo exceeds the response size", {}, "prompt"));
  }
  // The rows it will hold, at most (PrepareLiteralPrompt figured them),
  // and its text: charged while it runs (the completed body is charged
  // in its place when it is made).
  MemoryCharge rows;
  if (const std::uint64_t held = prompt->score_bytes + budget; !rows.Add(*memory_, held)) {
    return std::unexpected(api::MemoryRefusal(*memory_, held, "the completion's scores"));
  }
  std::uint64_t swap_bytes = 0;
  if (server_.resident() != model) {
    swap_bytes = model->weight_read_bytes() + llm.state_snapshot_bytes();
    if (auto* out = server_.resident(); out != nullptr && out->llm()) {
      swap_bytes += static_cast<Llm&>(*out).state_snapshot_bytes();
    }
  }
  Floors floors = llm.floors();
  if (score_prompt) {
    // Pure scoring is one-row target work, not tiled prefill. Its scaled
    // deadline and per-row watchdog allowance must use the decode floor.
    floors.prefill = floors.decode;
  }
  if (!exchange.Admit({.prompt_tokens = static_cast<std::uint32_t>(tokens.size()),
                       .max_tokens = max_tokens,
                       .swap_bytes = swap_bytes,
                       .floors = floors})) {
    return api::Completion{};
  }
  if (server_.resident() != model && !exchange.Next(Phase::kSwap, swap_bytes)) {
    return api::Completion{};
  }
  if (auto refused = ActivateFor(*model, "the literal completion model"); refused) {
    return std::unexpected(std::move(*refused));
  }
  if (!exchange.Continue()) {
    return api::Completion{};
  }
  std::optional<api::Error> output_problem;
  api::LiteralRows prompt_rows(llm.tokenizer(), request.return_tokens_as_token_ids, true, 0, budget,
                               response_bytes);
  api::LiteralRows generated_rows(
      llm.tokenizer(), request.return_tokens_as_token_ids, false,
      request.echo ? api::TextCharacters(result.literal.prompt_text) : 0, budget, response_bytes);
  const std::uint32_t prompt_top = std::max(request.prompt_logprobs.value_or(0),
                                            request.echo ? request.logprobs.value_or(0) : 0);
  const auto add_prompt = [&](std::int32_t id, std::span<const float> row, bool first) {
    auto scored = prompt_rows.Add(id, row, prompt_top, first, first && prompt->added_bos);
    if (!scored) {
      output_problem = scored.error();
      return false;
    }
    if (request.echo && request.logprobs) {
      result.literal.logprobs.push_back(*scored);
    }
    if (request.prompt_logprobs) {
      result.literal.prompt_logprobs.push_back(std::move(*scored));
    }
    return exchange.Continue();
  };
  tokenizer::StreamDecoder decoder(llm.tokenizer(), {});
  GenerateOptions options{.max_tokens = max_tokens,
                          .stop = true,
                          .keep_logits = false,
                          .sampling = std::nullopt,
                          .seed = 0,
                          .on_tokens = {},
                          .on_logits = {}};
  if (auto sampling = SamplingOf(controls, llm)) {
    options.sampling = sampling;
    options.seed = controls.seed.value_or(RandomSeed());
  }
  if (request.logprobs) {
    options.on_logits = [&](std::int32_t id, std::span<const float> row) {
      auto scored = generated_rows.Add(id, row, *request.logprobs);
      if (!scored) {
        output_problem = scored.error();
        return false;
      }
      result.literal.logprobs.push_back(std::move(*scored));
      return exchange.Continue();
    };
  }
  Generation generation;
  MemoryCharge token_charge;
  options.on_tokens = [&](std::span<const std::int32_t> fresh) {
    server_.TouchActivity();
    if (auto refused = FundHistory(token_charge, *memory_,
                                   generation.tokens.capacity() * sizeof(std::int32_t), true)) {
      output_problem = std::move(refused);
      return false;
    }
    std::string piece;
    for (const auto id : fresh) {
      if (!decoder.Push(id, piece)) {
        output_problem = Failure(500, "a generated token cannot be decoded", "invalid_model_token");
        return false;
      }
    }
    if (budget > response_bytes || 6 * piece.size() > response_bytes - budget) {
      output_problem =
          Failure(413, "completion text exceeds the response size", "response_too_large");
      return false;
    }
    budget += 6 * piece.size();
    return piece.empty() ? exchange.Continue() : exchange.Content(piece);
  };
  PrefillRun prefill;
  // As chat's serial turn: idle branches' retained state gives way to this
  // request, and a refusal it still meets fails the request alone.
  const ScopedReclaim reclaim(llm, SerialReclaim(llm));
  SerialCapacity capacity(llm);
  auto ran = server_.InRequest(*model, [&]() -> Status {
    if (auto cleared = llm.Clear(); !cleared) {
      return cleared;
    }
    std::vector<float> last;
    const PrefillGoOn go_on = [&](std::uint32_t rows) {
      return exchange.Next(Phase::kPrefill, rows);
    };
    if (score_prompt) {
      if (!add_prompt(tokens.front(), {}, true)) {
        prefill.stopped = true;
        return {};
      }
      if (auto scored = llm.ScorePrompt(
              tokens, last,
              [&](std::int32_t id, std::span<const float> row) {
                return add_prompt(id, row, false);
              },
              go_on, &prefill);
          !scored) {
        return capacity(scored, "the prompt could not be processed: ");
      }
    } else if (auto filled = llm.Prefill(tokens, last, go_on, &prefill); !filled) {
      return capacity(filled, "the prompt could not be processed: ");
    }
    prompt_rows.Finish();  // same boundary flush as prompt_text, never carried into generation
    if (prefill.stopped || !exchange.Continue() || max_tokens == 0 ||
        !exchange.Next(Phase::kDecode, 0)) {
      return {};
    }
    return capacity(llm.Generate(last, options, generation), "the generation failed: ");
  });
  if (!ran) {
    if (server_.node().TakeHangCancelled()) {
      return std::unexpected(RecoverFromHang(*model, "a literal completion"));
    }
    Fail("the literal completion failed: " + ran.error());
    return std::unexpected(Failure(500, "the completion failed; the runtime is stopping"));
  }
  if (server_.node().TakeHangCancelled()) {
    (void)RecoverFromHang(*model, "a literal completion");
  }
  if (capacity.refusal()) {
    RefusedAlone(llm);
    return std::unexpected(Failure(500, *capacity.refusal()));
  }
  if (output_problem) {
    return std::unexpected(*output_problem);
  }
  std::string rest;
  decoder.Finish(rest);
  generated_rows.Finish();
  if (!rest.empty()) {
    if (budget > response_bytes || 6 * rest.size() > response_bytes - budget) {
      return std::unexpected(Failure(413, "completion text exceeds the response size",
                                     "response_unrepresentable", "logprobs"));
    }
    (void)exchange.Content(rest);
  }
  result.completion_tokens = static_cast<std::uint32_t>(generation.tokens.size());
  result.stopped = max_tokens == 0 || generation.stopped;
  if (ladder_ != nullptr) {
    ladder_->Served(model->name());  // a later hang may reset it again
  }
  server_.TouchActivity();
  return result;
}

std::expected<std::uint32_t, api::Error> NodeBackend::CountTokens(const api::ChatRequest& request) {
  // Thread-safety contract: `CountTokens` may run on the parse worker thread
  // concurrently with driver-thread model execution. `server_.Find()` inspects
  // the post-startup immutable `models_` table, and `PrepareChat()` invokes
  // only post-`Setup()` immutable `Llm` methods (`usable_context()`,
  // `tokenizer()`, `Defaults()`, `RenderChargeFor()`, `RenderChat()`).
  Served* m = server_.Find(request.model);
  if (m == nullptr || !m->llm()) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  auto& l = static_cast<Llm&>(*m);
  DummyExchange dummy;
  auto rendered = PrepareChat(l, request, dummy, *memory_);
  if (!rendered) {
    return std::unexpected(rendered.error());
  }
  return static_cast<std::uint32_t>(rendered->tokens().size());
}

std::expected<api::SystemOneResult, api::Error> NodeBackend::Decide(
    const api::SystemOneRequest& request, api::Exchange& exchange) {
  server_.TouchActivity();
  Served* m = server_.Find(request.model);
  if (m == nullptr || !m->llm()) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  auto& llm = static_cast<Llm&>(*m);
  const auto* clef = llm.clef_decision_head();
  if (clef == nullptr || !clef->extract_hidden_states) {
    return std::unexpected(
        Failure(400,
                std::format("model '{}' is an ordinary language model without a configured Clef "
                            "joint decision head",
                            request.model),
                "invalid_model_type", "model"));
  }
  const std::size_t decision_vocab_size =
      clef->vocab_size > 0 ? clef->vocab_size : llm.tokenizer().size();

  std::uint64_t prep_spec_bytes = request.questions.size() * (sizeof(model::ClefQuestionSpec) +
                                                              sizeof(model::ClefEncodedQuestion));
  std::uint64_t max_temp_str_bytes = 512;
  for (const auto& q : request.questions) {
    const std::uint64_t instr_bytes =
        (q.prompt.empty() && (!q.instructions || q.instructions->empty()))
            ? q.id.size()
            : (q.prompt.size() + (q.instructions ? q.instructions->size() + 1 : 0));
    // Fund spec.question_id, encoded_questions.question_id, and spec.instructions.
    prep_spec_bytes += 2 * q.id.size() + instr_bytes + 64;
    // Fund temporary field_hdr string formatted inside EncodeClefRecord.
    max_temp_str_bytes = std::max<std::uint64_t>(max_temp_str_bytes, q.id.size() + 128);
    if (q.type == api::SystemOneQuestionType::kNoul) {
      prep_spec_bytes +=
          2 * (sizeof(std::pair<std::string, std::string>) + sizeof(std::string) + 64) +
          2 * (q.criteria ? q.criteria->size() : 0) +
          2 * (q.false_criteria ? q.false_criteria->size() : 0);
      if (q.criteria) {
        max_temp_str_bytes =
            std::max<std::uint64_t>(max_temp_str_bytes, 2 * q.criteria->size() + 128);
      }
      if (q.false_criteria) {
        max_temp_str_bytes =
            std::max<std::uint64_t>(max_temp_str_bytes, 2 * q.false_criteria->size() + 128);
      }
    } else {
      prep_spec_bytes += q.options.size() *
                         (sizeof(std::pair<std::string, std::string>) +
                          sizeof(std::pair<std::string_view, std::string_view>) +
                          sizeof(std::pair<std::uint32_t, std::uint32_t>) + sizeof(std::string));
      if (q.criteria) {
        prep_spec_bytes += base::json::ParseWorkingBytes(*q.criteria) + 2 * q.criteria->size() + 64;
        max_temp_str_bytes =
            std::max<std::uint64_t>(max_temp_str_bytes, 2 * q.criteria->size() + 128);
      }
      for (std::size_t i = 0; i < q.options.size(); ++i) {
        const std::string& opt = q.options[i];
        const std::size_t desc_len =
            i < q.option_descriptions.size() ? q.option_descriptions[i].size() : opt.size();
        prep_spec_bytes += 2 * opt.size() + desc_len + 64;
        max_temp_str_bytes =
            std::max<std::uint64_t>(max_temp_str_bytes, 2 * opt.size() + 2 * desc_len + 128);
      }
    }
  }
  prep_spec_bytes += max_temp_str_bytes;
  const std::uint64_t usable_ctx = llm.usable_context();
  const std::uint64_t prep_token_bytes = 2 * usable_ctx * sizeof(std::int32_t);
  const std::uint64_t prep_bytes = prep_spec_bytes + prep_token_bytes;
  MemoryCharge prep_charge;
  if (!prep_charge.Add(*memory_, prep_bytes)) {
    return std::unexpected(api::MemoryRefusal(*memory_, prep_bytes, "decision prompt preparation"));
  }

  std::vector<model::ClefQuestionSpec> clef_questions;
  clef_questions.reserve(request.questions.size());
  for (const auto& q : request.questions) {
    model::ClefQuestionSpec spec;
    spec.question_id = q.id;
    std::string instr;
    const bool has_extra_instr = q.instructions && !q.instructions->empty();
    if (!q.prompt.empty() && has_extra_instr) {
      instr.reserve(q.prompt.size() + 1 + q.instructions->size());
      instr.append(q.prompt);
      instr.push_back('\n');
      instr.append(*q.instructions);
    } else if (!q.prompt.empty()) {
      instr = q.prompt;
    } else if (has_extra_instr) {
      instr = *q.instructions;
    }
    spec.instructions = std::move(instr);

    if (q.type == api::SystemOneQuestionType::kNoul) {
      spec.type = model::ClefQuestionType::kNoul;
      std::optional<base::json::Document> criteria_doc;
      std::optional<std::string_view> true_crit = (q.criteria && !q.criteria->empty())
                                                      ? std::optional<std::string_view>(*q.criteria)
                                                      : std::nullopt;
      std::optional<std::string_view> false_crit =
          (q.false_criteria && !q.false_criteria->empty())
              ? std::optional<std::string_view>(*q.false_criteria)
              : std::nullopt;
      if (q.criteria && !q.criteria->empty() && q.criteria->front() == '{') {
        if (auto parsed = base::json::Parse(*q.criteria); parsed && parsed->root().is_object()) {
          criteria_doc = std::move(*parsed);
          const auto obj = criteria_doc->root();
          true_crit = std::nullopt;
          if (auto t_val = obj.find("true");
              t_val && t_val->is_string() && !t_val->string().empty()) {
            true_crit = t_val->string();
          }
          if (!false_crit) {
            if (auto f_val = obj.find("false");
                f_val && f_val->is_string() && !f_val->string().empty()) {
              false_crit = f_val->string();
            }
          }
        }
      }
      spec.options = model::BuildClefNoulOptions(true_crit, false_crit);
    } else if (q.type == api::SystemOneQuestionType::kChoice) {
      spec.type = model::ClefQuestionType::kChoice;
      std::optional<base::json::Document> criteria_doc;
      if (q.criteria && !q.criteria->empty() && q.criteria->front() == '{') {
        if (auto parsed = base::json::Parse(*q.criteria); parsed && parsed->root().is_object()) {
          criteria_doc = std::move(*parsed);
        }
      }
      std::vector<std::pair<std::string_view, std::string_view>> pairs;
      if (!q.options.empty()) {
        pairs.reserve(q.options.size());
        for (std::size_t i = 0; i < q.options.size(); ++i) {
          const std::string_view opt_id = q.options[i];
          std::string_view opt_desc = opt_id;
          bool found_desc = false;
          if (i < q.option_descriptions.size() && !q.option_descriptions[i].empty() &&
              q.option_descriptions[i] != opt_id) {
            opt_desc = q.option_descriptions[i];
            found_desc = true;
          }
          if (!found_desc && criteria_doc) {
            if (auto desc_val = criteria_doc->root().find(opt_id);
                desc_val && desc_val->is_string() && !desc_val->string().empty()) {
              opt_desc = desc_val->string();
              found_desc = true;
            }
          }
          if (!found_desc && i < q.option_descriptions.size() &&
              !q.option_descriptions[i].empty()) {
            opt_desc = q.option_descriptions[i];
          }
          pairs.emplace_back(opt_id, opt_desc);
        }
      } else if (criteria_doc) {
        const auto obj = criteria_doc->root();
        pairs.reserve(obj.size());
        for (std::size_t i = 0; i < obj.size(); ++i) {
          const std::string_view opt_id = obj.key(i);
          const auto val = obj.member(i);
          const std::string_view opt_desc =
              (val.is_string() && !val.string().empty()) ? val.string() : opt_id;
          pairs.emplace_back(opt_id, opt_desc);
        }
      }
      spec.options = model::BuildClefChoiceOptions(pairs);
    } else {
      spec.type = model::ClefQuestionType::kScore;
      std::vector<std::string_view> crits;
      crits.reserve(q.options.size());
      for (const std::string& opt : q.options) {
        crits.push_back(opt);
      }
      spec.options = model::BuildClefScoreOptions(crits);
    }
    clef_questions.push_back(std::move(spec));
  }

  bool tokenize_failed = false;
  bool context_exceeded = false;
  std::uint64_t cumulative_tokens = 0;
  std::optional<api::Error> tokenize_memory_error;
  const model::ClefTokenizeFn tokenize_fn =
      [&](std::string_view text) -> std::vector<std::int32_t> {
    std::vector<std::int32_t> toks;
    if (text.empty() || tokenize_failed || context_exceeded || tokenize_memory_error.has_value()) {
      return toks;
    }
    const std::uint64_t work_bytes =
        llm.tokenizer().WorkingBytes(text.size()) +
        std::min<std::uint64_t>(llm.tokenizer().OutputTokensBound(text.size()), usable_ctx) *
            sizeof(std::int32_t);
    MemoryCharge tok_charge;
    if (!tok_charge.Add(*memory_, work_bytes)) {
      tokenize_memory_error = api::MemoryRefusal(*memory_, prep_charge.bytes() + work_bytes,
                                                 "decision prompt tokenization");
      return {};
    }
    const tokenizer::EncodeOptions enc{.special = tokenizer::SpecialTokens::kParse,
                                       .add_bos_eos = false,
                                       .max_bytes = text.size(),
                                       .max_tokens = llm.usable_context()};
    auto reserved = llm.tokenizer().ReserveOutput(text, enc, toks, 1);
    if (!reserved) {
      if (reserved.error().rule == tokenizer::Rule::kOutputTooLarge) {
        context_exceeded = true;
      } else {
        tokenize_failed = true;
      }
      return {};
    }
    auto encoded = llm.tokenizer().Encode(text, enc, toks);
    if (!encoded) {
      if (encoded.error().rule == tokenizer::Rule::kOutputTooLarge) {
        context_exceeded = true;
      } else {
        tokenize_failed = true;
      }
      return {};
    }
    if (toks.size() > 2 * usable_ctx || cumulative_tokens > 2 * usable_ctx - toks.size()) {
      context_exceeded = true;
      return {};
    }
    cumulative_tokens += toks.size();
    for (std::int32_t tid : toks) {
      if (tid < 0 || static_cast<std::size_t>(tid) >= decision_vocab_size) {
        tokenize_failed = true;
        return {};
      }
    }
    if (toks.capacity() > toks.size()) {
      std::vector<std::int32_t> exact(toks.begin(), toks.end());
      toks.swap(exact);
    }
    return toks;
  };

  auto encoded_record =
      model::EncodeClefRecord(tokenize_fn, "request", request.state, clef_questions,
                              /*num_images=*/0, /*num_videos=*/0, llm.usable_context());
  std::vector<model::ClefQuestionSpec>().swap(clef_questions);
  if (tokenize_memory_error.has_value()) {
    return std::unexpected(*tokenize_memory_error);
  }
  if (context_exceeded) {
    return std::unexpected(
        Failure(400,
                std::format("the prompt is longer than the model's context of {} tokens",
                            llm.usable_context()),
                "context_length_exceeded", "state"));
  }
  if (tokenize_failed) {
    return std::unexpected(
        Failure(400, "the decision prompt or options cannot be tokenized into vocabulary IDs",
                "invalid_prompt"));
  }
  if (!encoded_record) {
    if (encoded_record.error().find("exceeds max_length") != std::string::npos) {
      return std::unexpected(
          Failure(400,
                  std::format("the prompt is longer than the model's context of {} tokens",
                              llm.usable_context()),
                  "context_length_exceeded", "state"));
    }
    return std::unexpected(
        Failure(400, "the decision prompt could not be encoded: " + encoded_record.error(),
                "invalid_prompt"));
  }

  std::uint64_t retained_record_bytes =
      sizeof(model::ClefEncodedRecord) +
      encoded_record->questions.capacity() * sizeof(model::ClefEncodedQuestion);
  for (const auto& eq : encoded_record->questions) {
    retained_record_bytes +=
        eq.question_id.capacity() +
        eq.option_spans.capacity() * sizeof(std::pair<std::uint32_t, std::uint32_t>) +
        eq.option_ids.capacity() * sizeof(std::string);
    for (const auto& oid : eq.option_ids) {
      retained_record_bytes += oid.capacity();
    }
  }
  const auto seq_len = static_cast<std::uint32_t>(encoded_record->input_ids.size());
  prep_charge.Reset();
  MemoryCharge record_charge;
  if (!record_charge.Add(*memory_, retained_record_bytes)) {
    return std::unexpected(
        api::MemoryRefusal(*memory_, retained_record_bytes, "encoded decision record"));
  }
  auto held_tokens = api::PromptTokens::Hold(std::move(encoded_record->input_ids), *memory_);
  if (!held_tokens) {
    return std::unexpected(held_tokens.error());
  }

  std::uint64_t swap_bytes = 0;
  if (server_.resident() != m) {
    swap_bytes = m->weight_read_bytes() + llm.state_snapshot_bytes();
    if (auto* out = server_.resident(); out != nullptr && out->llm()) {
      swap_bytes += static_cast<Llm&>(*out).state_snapshot_bytes();
    }
  }
  Floors floors = llm.floors();
  const auto decision_tokens =
      std::max<std::uint32_t>(1U, static_cast<std::uint32_t>(request.questions.size()));
  if (!exchange.Admit({.prompt_tokens = std::max<std::uint32_t>(1U, seq_len),
                       .max_tokens = decision_tokens,
                       .swap_bytes = swap_bytes,
                       .floors = floors})) {
    return api::SystemOneResult{.answers = {}, .usage = {}, .model = request.model};
  }
  if (server_.resident() != m && !exchange.Next(Phase::kSwap, swap_bytes)) {
    return api::SystemOneResult{.answers = {}, .usage = {}, .model = request.model};
  }
  if (auto refused = ActivateFor(*m, "the decision model"); refused) {
    return std::unexpected(std::move(*refused));
  }
  if (!exchange.Continue()) {
    return api::SystemOneResult{.answers = {}, .usage = {}, .model = request.model};
  }

  const std::uint32_t hidden_size = clef->config.hidden_size;
  const std::uint64_t hidden_bytes =
      static_cast<std::uint64_t>(seq_len) * hidden_size * sizeof(float);
  const std::uint64_t workspace_bytes =
      model::ClefEvaluationWorkspaceBytes(clef->config, seq_len, *encoded_record);
  const std::uint64_t eval_bytes = hidden_bytes + workspace_bytes;
  MemoryCharge hidden_charge;
  if (!hidden_charge.Add(*memory_, eval_bytes)) {
    return std::unexpected(
        api::MemoryRefusal(*memory_, record_charge.bytes() + (*held_tokens)->bytes() + eval_bytes,
                           "decision hidden states and evaluation workspace"));
  }
  std::vector<float> hidden_states;
  bool row_width_mismatch = false;
  bool cancelled_in_flight = false;
  const auto run = [&]() -> Status {
    if (!exchange.Next(Phase::kPrefill, std::max<std::uint32_t>(1U, seq_len)) ||
        !exchange.Continue()) {
      cancelled_in_flight = true;
      return {};
    }
    auto extracted = clef->extract_hidden_states((*held_tokens)->values());
    if (!extracted) return std::unexpected(extracted.error());
    if (extracted->size() != static_cast<std::size_t>(seq_len) * hidden_size) {
      row_width_mismatch = true;
      return {};
    }
    if (!exchange.Next(Phase::kDecode, decision_tokens) || !exchange.Continue()) {
      cancelled_in_flight = true;
      return {};
    }
    hidden_states = std::move(*extracted);
    return {};
  };
  auto ran = server_.InRequest(*m, run);
  if (!ran) {
    if (server_.node().TakeHangCancelled()) {
      return std::unexpected(RecoverFromHang(*m, std::format("{}'s request", m->name())));
    }
    Fail(std::format("{}'s request: {}", m->name(), ran.error()));
    return std::unexpected(Failure(500, "the decision failed; the runtime is stopping"));
  }
  if (cancelled_in_flight) {
    return api::SystemOneResult{.answers = {}, .usage = {}, .model = request.model};
  }
  if (row_width_mismatch) {
    return std::unexpected(Failure(
        500, "decision model hidden-state width does not match the configured Clef joint head",
        "invalid_decision_head_output"));
  }

  auto record_decision = model::EvaluateClefJointHead(
      clef->weights, clef->config, hidden_states, seq_len, (*held_tokens)->values(),
      *encoded_record, clef->output_embedding_table, clef->vocab_size);
  if (!record_decision) {
    return std::unexpected(
        Failure(500, "Clef joint decision head evaluation failed: " + record_decision.error()));
  }

  api::SystemOneResult result;
  result.model = request.model;
  result.usage = api::Usage{
      .prompt_tokens = seq_len,
      .completion_tokens = 0,
      .cached_tokens = 0,
  };
  for (std::size_t q_idx = 0; q_idx < request.questions.size(); ++q_idx) {
    const auto& q = request.questions[q_idx];
    const auto& q_dec = record_decision->questions[q_idx];
    std::vector<double> option_logits;
    if (q.type == api::SystemOneQuestionType::kNoul) {
      double logit_false = 0.0;
      double logit_true = 0.0;
      for (std::size_t i = 0; i < q_dec.option_ids.size() && i < q_dec.logits.size(); ++i) {
        if (q_dec.option_ids[i] == "false") logit_false = q_dec.logits[i];
        if (q_dec.option_ids[i] == "true") logit_true = q_dec.logits[i];
      }
      option_logits = {logit_false, logit_true};
    } else if (q.type == api::SystemOneQuestionType::kChoice) {
      option_logits.resize(q.options.size(), 0.0);
      for (std::size_t opt_idx = 0; opt_idx < q.options.size(); ++opt_idx) {
        for (std::size_t i = 0; i < q_dec.option_ids.size() && i < q_dec.logits.size(); ++i) {
          if (q_dec.option_ids[i] == q.options[opt_idx]) {
            option_logits[opt_idx] = q_dec.logits[i];
            break;
          }
        }
      }
    } else {
      option_logits.resize(q_dec.logits.size(), 0.0);
      for (std::size_t i = 0; i < q_dec.logits.size(); ++i) {
        option_logits[i] = q_dec.logits[i];
      }
    }
    result.answers.push_back(api::EvaluateSystemOneQuestion(q, option_logits));
  }
  return result;
}

namespace {
struct TempDirRemover {
  std::filesystem::path path;
  ~TempDirRemover() {
    std::error_code ec;
    if (!path.empty()) std::filesystem::remove_all(path, ec);
  }
};
}  // namespace

std::expected<api::ImageGenerationResult, api::Error> NodeBackend::GenerateImages(
    const api::ImageGenerationRequest& request, api::Exchange& exchange) {
  server_.TouchActivity();
  Served* m = server_.Find(request.model);
  if (m == nullptr) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  if (m->llm()) {
    return std::unexpected(Failure(
        400, "The requested model is a text language model, not an image generation pipeline",
        "invalid_model_type", "model"));
  }
  if (request.is_edit || !request.reference_images.empty() || request.mask_image.has_value()) {
    return std::unexpected(
        Failure(400, "image editing is not supported by this image generation pipeline",
                "image_edit_unsupported", "image"));
  }
  if (request.n > 1) {
    return std::unexpected(Failure(
        400, "batch image generation (n > 1) is not supported by this image generation pipeline",
        "unsupported_batch_size", "n"));
  }
  if (request.negative_prompt.has_value() && !request.negative_prompt->empty()) {
    return std::unexpected(
        Failure(400, "negative_prompt is not supported by this unguided image generation pipeline",
                "unsupported_negative_prompt", "negative_prompt"));
  }
  if (!std::isfinite(request.guidance_scale) || request.guidance_scale < 0.0f ||
      (request.has_guidance_scale && request.guidance_scale != 0.0f &&
       request.guidance_scale != 1.0f && request.guidance_scale != 4.0f)) {
    return std::unexpected(
        Failure(400, "guidance_scale is not supported by this unguided image generation pipeline",
                "unsupported_guidance_scale", "guidance_scale"));
  }
  if (!exchange.Continue()) {
    return std::unexpected(
        Failure(499, "image generation cancelled before execution", "cancelled"));
  }
  auto& image = static_cast<Image&>(*m);

  std::filesystem::path temp_dir = config_.storage.spill;
  if (temp_dir.empty()) {
    temp_dir = std::filesystem::temp_directory_path();
  }
  std::random_device rd;
  std::mt19937_64 gen(rd());
  std::filesystem::path temp_output_dir = temp_dir / std::format("llmp-image-{:016x}", gen());
  TempDirRemover remover{.path = temp_output_dir};

  const std::uint64_t base_seed = request.seed.has_value() ? *request.seed : RandomSeed();
  ImageInput input{
      .prompt = request.prompt,
      .width = request.adjusted_width,
      .height = request.adjusted_height,
      .steps = request.num_inference_steps,
      .seed = base_seed,
      .output = temp_output_dir,
  };
  if (auto prepared = image.PrepareRequest(input); !prepared) {
    return std::unexpected(Failure(400, "image request preparation failed: " + prepared.error(),
                                   "invalid_image_request"));
  }
  struct AbandonPreparedImage {
    Image& image;
    bool completed = false;
    ~AbandonPreparedImage() {
      if (!completed) {
        (void)image.Abandon();
      }
    }
  } abandon_image{.image = image};

  std::uint64_t swap_bytes = 0;
  if (server_.resident() != m) {
    swap_bytes = m->weight_read_bytes();
    if (auto* out = server_.resident(); out != nullptr && out->llm()) {
      swap_bytes += static_cast<Llm&>(*out).state_snapshot_bytes();
    }
  }
  const auto prompt_work =
      std::max<std::uint32_t>(1U, static_cast<std::uint32_t>((request.prompt.size() / 4U) + 1U));
  const auto step_scale = std::max<std::uint32_t>(
      1U, (request.adjusted_width * request.adjusted_height) / (256U * 256U));
  const auto step_work = std::max<std::uint32_t>(1U, request.num_inference_steps) * step_scale;
  if (!exchange.Admit({.prompt_tokens = prompt_work,
                       .max_tokens = step_work,
                       .swap_bytes = swap_bytes,
                       .floors = {}})) {
    return std::unexpected(Failure(499, "image generation cancelled at admission", "cancelled"));
  }
  if (server_.resident() != m && !exchange.Next(Phase::kSwap, swap_bytes)) {
    return std::unexpected(
        Failure(499, "image generation cancelled before model swap", "cancelled"));
  }
  if (auto refused = ActivateFor(image, "the image model"); refused) {
    return std::unexpected(std::move(*refused));
  }
  if (!exchange.Continue()) {
    return std::unexpected(
        Failure(499, "image generation cancelled after model swap", "cancelled"));
  }

  std::string step_sha;
  std::string pixels_sha;
  bool cancelled_in_flight = false;
  auto ran = server_.InRequest(image, [&]() -> Status {
    if (!exchange.Next(Phase::kPrefill, prompt_work) || !exchange.Continue()) {
      cancelled_in_flight = true;
      return std::unexpected("cancelled");
    }
    if (auto r = image.FirstOutput(step_sha); !r) return r;
    return image.Finish(pixels_sha, [&]() -> bool {
      if (!exchange.Next(Phase::kDecode, step_scale) || !exchange.Continue()) {
        cancelled_in_flight = true;
        return false;
      }
      return true;
    });
  });
  if (!ran) {
    if (server_.node().TakeHangCancelled()) {
      return std::unexpected(RecoverFromHang(*m, std::format("{}'s request", m->name())));
    }
    if (cancelled_in_flight) {
      return std::unexpected(
          Failure(499, "image generation cancelled during execution", "cancelled"));
    }
    return std::unexpected(Failure(500, "image generation failed: " + ran.error()));
  }
  abandon_image.completed = true;

  const std::filesystem::path rgba_path = temp_output_dir / "image.rgba8";
  const std::uintmax_t expected_rgba_bytes =
      static_cast<std::uintmax_t>(request.adjusted_width) * request.adjusted_height * 4;
  std::error_code ec;
  if (!std::filesystem::exists(rgba_path, ec) ||
      std::filesystem::file_size(rgba_path, ec) != expected_rgba_bytes) {
    return std::unexpected(
        Failure(500, "image generation pipeline did not produce expected RGBA8 output",
                "image_output_missing"));
  }
  const std::uint64_t image_host_bytes = static_cast<std::uint64_t>(expected_rgba_bytes) * 3;
  MemoryCharge image_charge;
  if (!image_charge.Add(*memory_, image_host_bytes)) {
    return std::unexpected(api::MemoryRefusal(*memory_, image_host_bytes, "image output encoding"));
  }
  std::ifstream file(rgba_path, std::ios::binary);
  std::vector<std::uint8_t> rgba_bytes((std::istreambuf_iterator<char>(file)),
                                       std::istreambuf_iterator<char>());
  if (rgba_bytes.size() != expected_rgba_bytes) {
    return std::unexpected(
        Failure(500, "failed to read complete RGBA8 image output", "image_output_truncated"));
  }
  auto encoded_png =
      api::EncodeImageAsBase64Png(rgba_bytes, request.adjusted_width, request.adjusted_height, 4);
  if (!encoded_png) {
    return std::unexpected(encoded_png.error());
  }
  const std::uint64_t resp_json_bytes = 256 + encoded_png->size() * 2;
  if (!image_charge.Add(*memory_, resp_json_bytes)) {
    return std::unexpected(
        api::MemoryRefusal(*memory_, image_charge.bytes() + resp_json_bytes, "image response"));
  }

  api::ImageGenerationResult res;
  res.created = static_cast<std::int64_t>(std::time(nullptr));
  res.width = request.adjusted_width;
  res.height = request.adjusted_height;
  res.seed = base_seed;
  res.size_adjusted = request.size_adjusted;
  res.size_adjustment_log = request.size_adjustment_log;
  res.b64_images.push_back(std::move(*encoded_png));
  if (ladder_ != nullptr) {
    ladder_->Served(m->name());
  }
  server_.TouchActivity();
  return res;
}

std::expected<std::vector<std::uint8_t>, api::Error> NodeBackend::SynthesizeSpeech(
    const api::AudioSpeechRequest& request, api::Exchange& exchange) {
  server_.TouchActivity();
  Served* m = server_.Find(request.model);
  if (m == nullptr) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  if (!m->speech_synthesizer()) {
    return std::unexpected(
        Failure(400, std::format("model '{}' does not support speech synthesis", request.model),
                "invalid_model_type", "model"));
  }
  if (!exchange.Continue()) {
    return std::unexpected(
        Failure(499, "speech synthesis cancelled before execution", "cancelled"));
  }
  std::uint64_t swap_bytes = 0;
  if (server_.resident() != m) {
    swap_bytes = m->weight_read_bytes();
    if (m->llm()) swap_bytes += static_cast<Llm&>(*m).state_snapshot_bytes();
    if (auto* out = server_.resident(); out != nullptr && out->llm()) {
      swap_bytes += static_cast<Llm&>(*out).state_snapshot_bytes();
    }
  }
  Floors floors = m->llm() ? static_cast<Llm&>(*m).floors() : Floors{};
  const auto speech_prompt_tokens =
      std::max<std::uint32_t>(1U, static_cast<std::uint32_t>((request.input.size() / 4U) + 1U));
  const auto speech_max_tokens = std::max<std::uint32_t>(16U, speech_prompt_tokens * 2U);
  if (!exchange.Admit({.prompt_tokens = speech_prompt_tokens,
                       .max_tokens = speech_max_tokens,
                       .swap_bytes = swap_bytes,
                       .floors = floors})) {
    return std::unexpected(Failure(499, "speech synthesis cancelled at admission", "cancelled"));
  }
  if (server_.resident() != m && !exchange.Next(Phase::kSwap, swap_bytes)) {
    return std::unexpected(
        Failure(499, "speech synthesis cancelled before model swap", "cancelled"));
  }
  if (auto refused = ActivateFor(*m, "the speech model"); refused) {
    return std::unexpected(std::move(*refused));
  }
  if (!exchange.Continue()) {
    return std::unexpected(
        Failure(499, "speech synthesis cancelled after model swap", "cancelled"));
  }
  std::expected<std::vector<std::uint8_t>, std::string> out;
  bool cancelled_in_flight = false;
  auto ran = server_.InRequest(*m, [&]() -> Status {
    if (!exchange.Next(Phase::kPrefill, speech_prompt_tokens) || !exchange.Continue()) {
      cancelled_in_flight = true;
      return std::unexpected("cancelled");
    }
    out = m->speech_synthesizer()(request, [&]() {
      if (!exchange.Next(Phase::kDecode, 1) || !exchange.Continue()) {
        cancelled_in_flight = true;
        return false;
      }
      return true;
    });
    if (!out) return std::unexpected(out.error());
    return {};
  });
  if (!ran) {
    if (server_.node().TakeHangCancelled()) {
      return std::unexpected(RecoverFromHang(*m, std::format("{}'s request", m->name())));
    }
    if (cancelled_in_flight) {
      return std::unexpected(
          Failure(499, "speech synthesis cancelled during execution", "cancelled"));
    }
    return std::unexpected(Failure(500, "speech synthesis failed: " + ran.error()));
  }
  MemoryCharge resp_charge;
  const std::uint64_t resp_bytes = std::max<std::uint64_t>(out->size(), out->capacity());
  if (!resp_charge.Add(*memory_, resp_bytes)) {
    return std::unexpected(api::MemoryRefusal(*memory_, resp_bytes, "speech synthesis output"));
  }
  if (ladder_ != nullptr) {
    ladder_->Served(m->name());
  }
  server_.TouchActivity();
  return std::move(*out);
}

std::expected<api::AudioTranscriptionResult, api::Error> NodeBackend::TranscribeAudio(
    const api::AudioTranscriptionRequest& request, api::Exchange& exchange) {
  server_.TouchActivity();
  Served* m = server_.Find(request.model);
  if (m == nullptr) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  if (!m->audio_transcriber()) {
    return std::unexpected(
        Failure(400, std::format("model '{}' does not support audio transcription", request.model),
                "invalid_model_type", "model"));
  }
  if (!exchange.Continue()) {
    return std::unexpected(
        Failure(499, "audio transcription cancelled before execution", "cancelled"));
  }
  MemoryCharge window_charge;
  std::optional<api::AudioTranscriptionRequest> decoded_request;
  const api::AudioTranscriptionRequest* active_request = &request;
  if (request.windows.empty() && !request.audio_bytes.empty()) {
    auto inspect_res =
        model::InspectWavHeader(request.audio_bytes, std::numeric_limits<std::size_t>::max(), 0.0);
    if (!inspect_res) {
      return std::unexpected(
          Failure(400, std::format("invalid WAV audio header: {}", inspect_res.error()),
                  "invalid_wav_header", "file"));
    }
    auto wav_peak_bytes = base::EstimateWavDecodePeakBytes(*inspect_res);
    if (!wav_peak_bytes) {
      return std::unexpected(Failure(400, "audio WAV decode peak memory overflows", {}, "file"));
    }
    MemoryCharge decode_charge;
    if (memory_ != nullptr && !decode_charge.Add(*memory_, *wav_peak_bytes)) {
      return std::unexpected(
          api::MemoryRefusal(*memory_, *wav_peak_bytes, "decoded audio workspace"));
    }
    auto window_res = model::DecodeAndWindowWav(request.audio_bytes, {.window_seconds = 30.0});
    if (!window_res) {
      return std::unexpected(
          Failure(400, std::format("audio decode and windowing failed: {}", window_res.error()),
                  "audio_decode_failed", "file"));
    }
    std::uint64_t retained_bytes = window_res->capacity() * sizeof(model::AudioWindow);
    for (const auto& w : *window_res) {
      retained_bytes += w.samples.capacity() * sizeof(float);
    }
    if (memory_ != nullptr && !window_charge.Add(*memory_, retained_bytes)) {
      return std::unexpected(api::MemoryRefusal(*memory_, retained_bytes, "decoded audio windows"));
    }
    decoded_request.emplace(request);
    decoded_request->windows = std::move(*window_res);
    active_request = &*decoded_request;
  }
  std::uint64_t swap_bytes = 0;
  if (server_.resident() != m) {
    swap_bytes = m->weight_read_bytes();
    if (m->llm()) swap_bytes += static_cast<Llm&>(*m).state_snapshot_bytes();
    if (auto* out = server_.resident(); out != nullptr && out->llm()) {
      swap_bytes += static_cast<Llm&>(*out).state_snapshot_bytes();
    }
  }
  Floors floors = m->llm() ? static_cast<Llm&>(*m).floors() : Floors{};
  const auto audio_prompt_tokens = std::max<std::uint32_t>(
      1U, static_cast<std::uint32_t>((active_request->audio_bytes.size() / 1024U) + 1U));
  const auto audio_max_tokens = std::max<std::uint32_t>(16U, (audio_prompt_tokens / 2U) + 1U);
  if (!exchange.Admit({.prompt_tokens = audio_prompt_tokens,
                       .max_tokens = audio_max_tokens,
                       .swap_bytes = swap_bytes,
                       .floors = floors})) {
    return std::unexpected(Failure(499, "audio transcription cancelled at admission", "cancelled"));
  }
  if (server_.resident() != m && !exchange.Next(Phase::kSwap, swap_bytes)) {
    return std::unexpected(
        Failure(499, "audio transcription cancelled before model swap", "cancelled"));
  }
  if (auto refused = ActivateFor(*m, "the audio transcription model"); refused) {
    return std::unexpected(std::move(*refused));
  }
  if (!exchange.Continue()) {
    return std::unexpected(
        Failure(499, "audio transcription cancelled after model swap", "cancelled"));
  }
  std::expected<api::AudioTranscriptionResult, std::string> out;
  bool cancelled_in_flight = false;
  auto ran = server_.InRequest(*m, [&]() -> Status {
    if (!exchange.Next(Phase::kPrefill, audio_prompt_tokens) || !exchange.Continue()) {
      cancelled_in_flight = true;
      return std::unexpected("cancelled");
    }
    out = m->audio_transcriber()(*active_request, [&]() {
      if (!exchange.Next(Phase::kDecode, 1) || !exchange.Continue()) {
        cancelled_in_flight = true;
        return false;
      }
      return true;
    });
    if (!out) return std::unexpected(out.error());
    return {};
  });
  if (!ran) {
    if (server_.node().TakeHangCancelled()) {
      return std::unexpected(RecoverFromHang(*m, std::format("{}'s request", m->name())));
    }
    if (cancelled_in_flight) {
      return std::unexpected(
          Failure(499, "audio transcription cancelled during execution", "cancelled"));
    }
    return std::unexpected(Failure(500, "audio transcription failed: " + ran.error()));
  }
  std::uint64_t resp_bytes = 256 + out->text.capacity() * 2 + out->language.capacity();
  for (const auto& seg : out->segments) {
    resp_bytes += sizeof(api::AudioSegment) + seg.text.capacity() * 2 + 128;
  }
  MemoryCharge resp_charge;
  if (!resp_charge.Add(*memory_, resp_bytes)) {
    return std::unexpected(api::MemoryRefusal(*memory_, resp_bytes, "audio transcription output"));
  }
  if (ladder_ != nullptr) {
    ladder_->Served(m->name());
  }
  server_.TouchActivity();
  return std::move(*out);
}

std::expected<std::vector<std::byte>, api::Error> NodeBackend::GenerateVideo(
    const api::VideoJobRequest& request, api::Exchange& exchange) {
  server_.TouchActivity();
  Served* m = server_.Find(request.model);
  if (m == nullptr) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  if (!m->video_generator()) {
    return std::unexpected(
        Failure(400, std::format("model '{}' does not support video generation", request.model),
                "invalid_model_type", "model"));
  }
  if (!exchange.Continue()) {
    return std::unexpected(
        Failure(499, "video generation cancelled before execution", "cancelled"));
  }
  std::uint64_t swap_bytes = 0;
  if (server_.resident() != m) {
    swap_bytes = m->weight_read_bytes();
    if (m->llm()) swap_bytes += static_cast<Llm&>(*m).state_snapshot_bytes();
    if (auto* out = server_.resident(); out != nullptr && out->llm()) {
      swap_bytes += static_cast<Llm&>(*out).state_snapshot_bytes();
    }
  }
  Floors floors = m->llm() ? static_cast<Llm&>(*m).floors() : Floors{};
  const auto video_prompt_tokens =
      std::max<std::uint32_t>(1U, static_cast<std::uint32_t>((request.prompt.size() / 4U) + 1U));
  const auto video_frames =
      std::max<std::uint32_t>(1U, std::max<std::uint32_t>(1U, request.num_frames) *
                                      std::max<std::uint32_t>(1U, request.num_inference_steps));
  if (!exchange.Admit({.prompt_tokens = video_prompt_tokens,
                       .max_tokens = video_frames,
                       .swap_bytes = swap_bytes,
                       .floors = floors})) {
    return std::unexpected(Failure(499, "video generation cancelled at admission", "cancelled"));
  }
  if (server_.resident() != m && !exchange.Next(Phase::kSwap, swap_bytes)) {
    return std::unexpected(
        Failure(499, "video generation cancelled before model swap", "cancelled"));
  }
  if (auto refused = ActivateFor(*m, "the video generation model"); refused) {
    return std::unexpected(std::move(*refused));
  }
  if (!exchange.Continue()) {
    return std::unexpected(
        Failure(499, "video generation cancelled after model swap", "cancelled"));
  }
  std::expected<std::vector<std::byte>, std::string> out;
  bool cancelled_in_flight = false;
  auto ran = server_.InRequest(*m, [&]() -> Status {
    if (!exchange.Next(Phase::kPrefill, video_prompt_tokens) || !exchange.Continue()) {
      cancelled_in_flight = true;
      return std::unexpected("cancelled");
    }
    out = m->video_generator()(request, [&]() {
      if (!exchange.Next(Phase::kDecode, 1) || !exchange.Continue()) {
        cancelled_in_flight = true;
        return false;
      }
      return true;
    });
    if (!out) return std::unexpected(out.error());
    return {};
  });
  if (!ran) {
    if (server_.node().TakeHangCancelled()) {
      return std::unexpected(RecoverFromHang(*m, std::format("{}'s request", m->name())));
    }
    if (cancelled_in_flight) {
      return std::unexpected(
          Failure(499, "video generation cancelled during execution", "cancelled"));
    }
    return std::unexpected(Failure(500, "video generation failed: " + ran.error()));
  }
  MemoryCharge resp_charge;
  const std::uint64_t resp_bytes = std::max<std::uint64_t>(out->size(), out->capacity());
  if (!resp_charge.Add(*memory_, resp_bytes)) {
    return std::unexpected(api::MemoryRefusal(*memory_, resp_bytes, "video generation output"));
  }
  if (ladder_ != nullptr) {
    ladder_->Served(m->name());
  }
  server_.TouchActivity();
  return std::move(*out);
}

void NodeBackend::CollectSwaps() {
  for (auto it = pending_swaps_.begin(); it != pending_swaps_.end();) {
    const auto finished = server_.PollSwap(*it);
    if (finished && !*finished) {
      ++it;
      continue;
    }
    if (!finished) {
      Fail("finishing the swap: " + finished.error());
    } else {
      const auto& parts = *it;
      if (parts.ready == Clock::time_point{}) {
        Say(log_, std::format("swap {} -> {} failed; its backing release settled {:.3f} s later "
                              "({} handoffs, {} unused releases)",
                              parts.from.empty() ? "(nothing)" : parts.from, parts.to,
                              parts.release, parts.handed_off, parts.released_unused));
      } else {
        Say(log_, std::format("swap {} -> {}: ready in {:.3f} s (evict {:.3f}, restore {:.3f}, "
                              "page-in {:.3f}, setup {:.3f}; {} graphs reclaimed for it); backing "
                              "released {:.3f} s "
                              "later",
                              parts.from.empty() ? "(nothing)" : parts.from, parts.to, parts.total,
                              parts.evict, parts.restore, parts.page_in, parts.setup,
                              parts.dropped_graphs, parts.release));
      }
    }
    it = pending_swaps_.erase(it);
  }
}

void NodeBackend::AfterResponse() { CollectSwaps(); }

void NodeBackend::Maintain() {
  CollectSwaps();
  if (failure_.empty()) {
    // The request memory grown to what the I/O and parse threads wanted
    // (or a denial counted), or given back toward what is used.
    memory_->Settle();
    server_.Maintain();
  }
}

bool NodeBackend::healthy() const { return failure_.empty(); }

std::string NodeBackend::failure() const { return failure_; }

Llm::CapacityReclaim NodeBackend::SerialReclaim(Llm& model) {
  return [this, &model](const Llm::Branch& refused) {
    const std::uint64_t needed = std::max<std::uint64_t>(model.RefusedBytes(refused), kExtentBytes);
    return server_.RelieveRefusedState(needed) >= needed;
  };
}

void NodeBackend::RefusedAlone(const Llm& model) {
  Say(log_, std::format("{}'s request does not fit the state's capacity alone at {} tokens: "
                        "refused",
                        model.name(), model.history().size()));
}

std::expected<std::uint64_t, std::string> NodeBackend::PromptStateToCome(const Llm& model,
                                                                         const Llm::Branch& branch,
                                                                         std::size_t tokens) {
  const auto positions =
      static_cast<std::uint32_t>(std::min<std::size_t>(tokens + 1, model.context()));
  auto total = model.StateBytesThrough(positions);
  if (!total) {
    return std::unexpected(total.error());
  }
  return StateToCome(*total, model.ResidentStateBytes(branch));
}

void NodeBackend::Fail(std::string what) {
  Say(log_, what);
  if (failure_.empty()) {
    failure_ = std::move(what);
  }
}

std::optional<api::Error> NodeBackend::ActivateFor(Served& m, std::string_view what) {
  if (server_.resident() == &m) {
    return std::nullopt;  // no swap: preserve the preceding activation's measurement
  }
  CollectSwaps();  // observation only: never wait for an earlier release tail
  if (!healthy()) return Failure(500, "the runtime is stopping after a swap release failure");
  (void)server_.node().TakeHangCancelled();  // asked after the work (D-102)
  SwapParts parts;
  auto activated = server_.Activate(m, parts);
  if (parts.requested != Clock::time_point{}) pending_swaps_.push_back(std::move(parts));
  if (activated) {
    return std::nullopt;
  }
  if (server_.node().TakeHangCancelled()) {
    Say(log_,
        "hang recovery: the swap's hung work was cancelled; the swap failed and only "
        "the requests that needed it fail");
    if (!AwaitDrained()) {  // a read still in the drive: rung 3
      return HungFailure();
    }
  }
  if (!server_.NodeHealthy()) {  // otherwise recovered (D-102): these requests only
    Fail(std::format("making {} resident: {}", what, activated.error()));
  }
  return Failure(503, "the model could not be made resident: " + activated.error());
}

api::Error NodeBackend::RecoverFromHang(Served& m, std::string_view what) {
  // Only once the cancellation drained: a read the drive still holds
  // would land in what the reset frees (a stuck read is rung 3's).
  if (!AwaitDrained()) {
    Fail(std::format("{}'s hung work did not drain after its cancellation", m.name()));
    return HungFailure();  // reached only when the last resort returns (a test's)
  }
  if (ladder_ != nullptr) {
    if (auto again = ladder_->Resetting(m.name()); again) {
      ladder_->Restart(*again);
      Fail(*again);  // reached only when the last resort returns (a test's)
      return HungFailure();
    }
  }
  Say(log_, std::format("hang recovery, rung 2 (reset the model in place): {} failed after its "
                        "hung work was cancelled and drained; {} is reset in place",
                        what, m.name()));
  if (auto recovered = server_.RecoverModel(m); !recovered) {
    const std::string why = std::format(
        "rung 2 could not reset model {} in place ({}): nothing less than a restart frees it",
        m.name(), recovered.error());
    if (ladder_ != nullptr) {
      ladder_->Restart(why);
    }
    Fail(why);  // reached only when the last resort returns (a test's): the service stops
  } else {
    Say(log_, std::format("hang recovery, rung 2: model {} was reset in place and evicted; its "
                          "next request loads it whole, and the service goes on",
                          m.name()));
  }
  return HungFailure();
}

bool NodeBackend::AwaitDrained() {
  if (ladder_ == nullptr) {
    return true;
  }
  while (ladder_->rung() == HangLadder::Rung::kCancel) {
    const auto now = Clock::now();
    ladder_->Activity(server_.progress(), now);
    (void)ladder_->Check(now);
    if (ladder_->rung() != HangLadder::Rung::kCancel) {
      break;
    }
    std::this_thread::sleep_for(kDrainPoll);
  }
  return ladder_->rung() != HangLadder::Rung::kRestart;
}

api::Error NodeBackend::HungFailure() {
  return Failure(503,
                 "the model's work hung and was cancelled, and the model was reset: retry the "
                 "request",
                 "backend_hung");
}

std::expected<api::ReleaseReport, std::string> NodeBackend::ReleaseWorkingSet(
    std::string_view reason) {
  for (const ChatWork* w : cohort_) {
    if (w != nullptr) {
      return std::unexpected("busy");
    }
  }
  return server_.ReleaseWorkingSet(reason);
}

}  // namespace llmp::runtime::service_detail
