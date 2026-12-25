// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/service_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <thread>
#include <utility>

#include "base/json.h"
#include "base/media.h"
#include "base/work_pulse.h"
#include "chat/fim.h"
#include "chat/image_decode.h"
#include "chat/media_decode.h"
#include "chat/media_intake.h"
#include "chat/mp4_encode.h"
#include "runtime/api_openapi.h"
#include "runtime/engine_decision_llm.h"
#include "runtime/engine_embedding.h"
#include "runtime/engine_image.h"
#include "runtime/engine_pipeline.h"
#include "runtime/engine_video.h"
#include "runtime/node_diagnostics.h"
#include "runtime/pair_service.h"
#include "runtime/serving_trace.h"
#include "runtime/voice.h"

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

std::string_view NodeBackend::ResolveModelName(std::string_view requested) const {
  const bool use_default =
      requested.empty() || (requested == "default" && !config_.client.aliases.contains("default") &&
                            server_.Find("default") == nullptr);
  std::string_view current = use_default && !config_.client.default_model.empty()
                                 ? std::string_view(config_.client.default_model)
                                 : requested;
  constexpr int kMaxAliasHops = 8;
  for (int hop = 0; hop < kMaxAliasHops; ++hop) {
    const auto it = config_.client.aliases.find(std::string(current));
    if (it == config_.client.aliases.end() || it->second == current) {
      break;
    }
    current = it->second;
  }
  return current;
}

void NodeBackend::SetRealtimePinnedModels(std::vector<std::string> models) {
  server_.SetRealtimePinnedModels(std::move(models));
}

std::vector<api::ModelInfo> NodeBackend::Models() const {
  std::vector<api::ModelInfo> models;
  const std::string_view effective_default = ResolveModelName("");
  for (const config::ModelEntry& entry : config_.models) {
    if (!entry.enabled) continue;
    const std::string artifact_id = entry.artifact.value_or(entry.composition.value_or(""));
    Served* m = server_.Find(entry.name);
    if (m != nullptr && m->llm()) {
      const auto& l = static_cast<Llm&>(*m);
      api::ModelInfo info;
      info.name = entry.name;
      info.rerank = l.role() == ChatAssets::Role::kRerank;
      info.moderation = l.role() == ChatAssets::Role::kModeration;
      info.chat = !info.rerank && !info.moderation;
      info.context = l.usable_context();
      info.render_bytes = l.render_bytes();
      info.display_name = entry.name;
      info.artifact_id = artifact_id;
      info.architecture = l.architecture();
      const std::string_view cat_fmt = api::LookupCatalogFormatForModel(entry.name);
      info.format = cat_fmt.empty() ? std::string("llmp") : std::string(cat_fmt);
      if (const std::string_view cat_repo = api::LookupCatalogRepoForModel(entry.name);
          !cat_repo.empty()) {
        info.source_repo = std::string(cat_repo);
        info.huggingface_url = api::HuggingFaceUrlForRepo(info.source_repo);
        info.hugging_face_id = info.source_repo;
      }
      info.max_slots = l.slots();
      info.size_bytes = l.weight_read_bytes();
      info.max_completion_tokens = l.usable_context();
      info.default_parameters = l.sampling_defaults();
      info.has_default_parameters = true;
      info.tools = info.chat && l.tool_format() != nullptr;
      info.thinking = info.chat && l.think_start().has_value();
      if (!info.architecture.empty()) {
        info.description = std::format("{} ({})", entry.name, info.architecture);
      }
      // D-129: a vision LLM takes chat images (its image encoder set up with
      // it); P4: an audio encoder's takes chat audio, and transcribes when
      // its encoder states the model's instruction; a model with both
      // (AUDIO-3) takes both.
      const auto* vision = dynamic_cast<const VisionLlm*>(&l);
      const auto* audio = vision != nullptr ? vision->audio() : nullptr;
      info.vision = vision != nullptr && vision->image() != nullptr;
      info.audio = audio != nullptr;
      info.translation = false;  // Audio chat translation has no verified model yet.
      info.transcription = audio != nullptr && !audio->audio_input.transcribe.empty();
      info.fim = info.chat && chat::DetectFimTokens(l.tokenizer()).has_value();
      models.push_back(std::move(info));
      continue;
    }
    const auto* img_served = m != nullptr ? dynamic_cast<const Image*>(m) : nullptr;
    const auto* staged_video = m != nullptr ? dynamic_cast<const StagedVideo*>(m) : nullptr;
    const bool is_video =
        (img_served != nullptr && img_served->is_video()) || staged_video != nullptr;
    const bool is_image =
        m != nullptr ? (img_served != nullptr && !is_video) : static_cast<bool>(entry.composition);
    if (m != nullptr || entry.composition) {
      api::ModelInfo info;
      info.name = entry.name;
      info.display_name = entry.name;
      info.artifact_id = artifact_id;
      const std::string_view cat_fmt = api::LookupCatalogFormatForModel(entry.name);
      info.format = cat_fmt.empty() ? std::string("llmp") : std::string(cat_fmt);
      if (const std::string_view cat_repo = api::LookupCatalogRepoForModel(entry.name);
          !cat_repo.empty()) {
        info.source_repo = std::string(cat_repo);
        info.huggingface_url = api::HuggingFaceUrlForRepo(info.source_repo);
        info.hugging_face_id = info.source_repo;
      }
      info.chat = false;
      info.tools = false;
      info.image = is_image;
      info.video = is_video;
      if (img_served != nullptr) {
        info.max_slots =
            static_cast<std::uint32_t>(std::max<std::size_t>(img_served->batch_capacity(), 1));
      }
      const auto* dec = m != nullptr ? dynamic_cast<const EngineDecision*>(m) : nullptr;
      const auto* dec_llm = m != nullptr ? dynamic_cast<const LlmDecisionModel*>(m) : nullptr;
      info.decision = dec != nullptr || dec_llm != nullptr;
      if (dec_llm != nullptr) {
        info.context = dec_llm->max_input_tokens();
        info.max_slots =
            static_cast<std::uint32_t>(std::max<std::size_t>(dec_llm->batch_capacity(), 1));
      } else if (dec != nullptr) {
        info.max_slots =
            static_cast<std::uint32_t>(std::max<std::size_t>(dec->batch_capacity(), 1));
      }
      const auto* speech = m != nullptr ? dynamic_cast<const EngineSpeech*>(m) : nullptr;
      info.speech = speech != nullptr && speech->serves();
      if (speech != nullptr && speech->serves()) {
        info.speech_voices = speech->speakers();
        info.speech_sample_rate = speech->sample_rate();
        info.max_slots =
            static_cast<std::uint32_t>(std::max<std::size_t>(speech->batch_capacity(), 1));
      }
      if (const auto* pair = dynamic_cast<const PairEncoder*>(m)) {
        info.rerank = true;
        info.context = pair->settings().context.value;
        info.max_slots = pair->settings().max_slots.value;
      }
      if (const auto* pair = dynamic_cast<const EngineEmbedding*>(m); pair && pair->paired()) {
        info.embedding = true;
        info.vision = true;
        info.context = pair->context();
        info.max_slots = components::kMaxSpatialOwners;
      }
      const auto* emb = m != nullptr ? dynamic_cast<const EmbeddingModel*>(m) : nullptr;
      if (emb != nullptr) {
        info.embedding = true;
        info.token_embeddings = emb->token_rows();
        info.vision = emb->image() != nullptr;
        info.context = emb->max_input_tokens();
        info.max_slots =
            static_cast<std::uint32_t>(std::max<std::size_t>(emb->batch_capacity(), 1));
      }
      info.transcription = speech != nullptr && speech->serves_transcription();
      info.segment_times = info.transcription;
      // Whisper large-v3-turbo has a translation token but lacks translation training.
      info.translation = false;
      if (m != nullptr) {
        info.size_bytes = m->weight_read_bytes();
      }
      models.push_back(std::move(info));
    }
  }
  std::string_view chosen_default = effective_default;
  if (chosen_default.empty()) {
    for (const api::ModelInfo& m : models) {
      if (api::IsChatOnlyModel(m)) {
        chosen_default = m.name;
        break;
      }
    }
    if (chosen_default.empty() && !models.empty()) {
      chosen_default = models.front().name;
    }
  }
  for (api::ModelInfo& info : models) {
    info.is_default = !chosen_default.empty() && info.name == chosen_default;
    // Use the installed artifact's count when registration has supplied it.
    // Never infer the parameter count from the alias or compressed byte size.
    if (auto entry = server_.lifecycle().EntryOf(info.name); entry && entry->parameter_count) {
      const auto count = entry->parameter_count;
      if (count >= 1'000'000'000)
        info.parameter_size = std::format("{:.3g}B", static_cast<double>(count) / 1e9);
      else if (count >= 1'000'000)
        info.parameter_size = std::format("{:.3g}M", static_cast<double>(count) / 1e6);
      else
        info.parameter_size = std::to_string(count);
    }
    auto quant = api::LookupCatalogFormatForModel(info.name);
    if (quant.starts_with("gguf-"))
      quant.remove_prefix(5);
    else if (quant.starts_with("mlx-"))
      quant.remove_prefix(4);
    info.quantization = std::string(quant);
    for (const auto& [alias, target] : config_.client.aliases) {
      (void)target;
      if (ResolveModelName(alias) == info.name) {
        info.aliases.push_back(alias);
      }
    }
  }
  return models;
}

std::optional<RegistrationRefusal> NodeBackend::CheckRegistrationReady(
    std::string_view model) const {
  if (config_.dev_pair.enabled && (!server_.pair_service() || !server_.pair_service()->ready()))
    return pair::Unavailable();
  if (server_.lifecycle().Contains(model)) {
    return server_.CheckRegistrationReady(model);
  }
  return std::nullopt;
}

std::size_t NodeBackend::PendingRegistrations() const { return server_.lifecycle().PendingCount(); }

namespace {
class DummyExchange final : public api::Exchange {
 public:
  bool Admit(const Admission& /*admission*/) override { return true; }
  bool Next(Phase /*phase*/, std::uint64_t /*size*/) override { return true; }
  bool Reasoning(std::string_view /*piece*/) override { return true; }
  bool Content(std::string_view /*piece*/) override { return true; }
  bool Continue() override { return true; }
};

// The route's exchange with the answer's text kept: a transcription is the
// completion's content, its reasoning dropped.
class TranscriptExchange final : public api::Exchange {
 public:
  TranscriptExchange(api::Exchange& inner, bool stream) : inner_(inner), stream_(stream) {}
  bool Admit(const Admission& admission) override { return inner_.Admit(admission); }
  bool Next(Phase phase, std::uint64_t size) override { return inner_.Next(phase, size); }
  bool Reasoning(std::string_view /*piece*/) override { return inner_.Continue(); }
  bool Content(std::string_view piece) override {
    text.append(piece);
    return stream_ ? inner_.TranscriptDelta(piece) : inner_.Continue();
  }
  bool Continue() override { return inner_.Continue(); }
  void Generated() override { inner_.Generated(); }
  void Paged(const api::Paging& paging) override { inner_.Paged(paging); }
  void Computed(double seconds) override { inner_.Computed(seconds); }
  void Preempted(double seconds) override { inner_.Preempted(seconds); }
  bool Paused() const override { return inner_.Paused(); }
  bool timed_out() const override { return inner_.timed_out(); }
  std::string text;

 private:
  api::Exchange& inner_;
  bool stream_;
};
}  // namespace

std::expected<api::Completion, api::Error> NodeBackend::Complete(const api::ChatRequest& request,
                                                                 api::Exchange& exchange) {
  Served* m = server_.Find(ResolveModelName(request.model));
  if (m == nullptr || !m->llm()) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  auto& l = static_cast<Llm&>(*m);
  auto rendered =
      PrepareChat(l, request, exchange, *memory_, config_.client.mid_conversation_system_policy);
  if (!rendered) {
    return std::unexpected(rendered.error());
  }
  std::string fit = rendered->media_fit;
  api::RememberFits remember = rendered->remember_fits;
  auto done = SerialChat(l, request, exchange, std::move(*rendered), nullptr);
  if (done) {
    done->media_fit = ExecutionReport(fit, /*concurrent=*/false, /*time_sliced=*/false);
    done->remember_fits = std::move(remember);
  }
  return done;
}

std::expected<api::Completion, api::Error> NodeBackend::Resume(const api::ChatRequest& request,
                                                               api::Exchange& exchange,
                                                               const api::Yielded& from) {
  Served* m = server_.Find(ResolveModelName(request.model));
  if (m == nullptr || !m->llm()) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  // Only this backend yields, so only its continuations come back.
  const auto& resume = static_cast<const ChatResume&>(from);
  auto done = SerialChat(static_cast<Llm&>(*m), request, exchange, resume.rendered, &resume);
  if (done) {
    // A continuation's report so far: a serial resumption runs alone.
    done->media_fit =
        ExecutionReport(resume.rendered.media_fit, resume.concurrent, resume.time_sliced);
    done->remember_fits = resume.rendered.remember_fits;
  }
  return done;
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
  // Its record in the release ledger (M6 B2c), admitted as a cohort
  // member's is (NodeBackend::AdmitRetention): from the record its arrival
  // made, or a resumption's parked one; its handle goes out with its
  // admission. Every return that neither retires nor parks it drops it.
  Llm::Branch& branch = l.default_branch();
  branch.SetPrediction(rendered.PredictionTokens(), prompt);
  const bool output_only = max_tokens == 0 || (resume != nullptr && resume->generation.stopped);
  struct Retained {
    Retained(NodeBackend& owner, Llm& model, Llm::Branch& branch)
        : owner(owner), model(model), branch(branch) {}
    Retained(const Retained&) = delete;
    Retained& operator=(const Retained&) = delete;
    Retained(Retained&&) = delete;
    Retained& operator=(Retained&&) = delete;
    ~Retained() {
      if (!record.id) return;
      owner.DropRetention(*record.id);
      // Its snapshot at the input's end (R5b3) is no one's either.
      model.DropEntrySnapshot(branch);
    }
    NodeBackend& owner;
    Llm& model;
    Llm::Branch& branch;
    TurnRetention record;
  } retained(*this, l, branch);
  AdmitRetention(l, branch, request, rendered, /*literal=*/false, resume,
                 resume != nullptr ? nullptr : exchange.arrival(), retained.record);
  const auto retire = [&](bool publishes, const std::shared_ptr<api::Yielded>& yielded) {
    RetireRetention(l, branch, rendered, output_only, retained.record, publishes, yielded);
  };
  if (!exchange.Admit({.prompt_tokens = prompt,
                       .max_tokens = max_tokens,
                       .swap_bytes = swap_bytes,
                       .floors = floors,
                       .continuation = retained.record.handle})) {
    return so_far(0);
  }

  GenerateOptions options{.max_tokens = rendered.max_tokens,
                          .extra_stops = l.ChatStops(),
                          .stop = true,
                          .keep_logits = false,
                          .sampling = std::nullopt,
                          .seed = 0,
                          .on_tokens = {},
                          .principal_scope = request.principal_scope};
  if (request.modifiers.active()) options.modifiers = &request.modifiers;
  if (resume != nullptr) {
    options.sampling = resume->sampling;
    options.seed = resume->seed;
  } else if (auto sampling = SamplingOf(request, l)) {
    options.sampling = sampling;
    options.seed = request.seed.value_or(RandomSeed());
  }
  ChatOutput output(l, exchange, rendered.reasoning, rendered.tools, rendered.output_charge);
  options.prepare_output = [&](std::uint32_t tokens) { return output.PrepareUnit(tokens); };
  if (rendered.tools && rendered.tools->sampling) options.tool_sampling = rendered.tools->sampling;
  if (rendered.grammar) options.grammar_constraint = rendered.grammar;
  if (resume != nullptr) {
    output.Restore(resume->output);
  }
  if (request.chat_logprobs) {
    output.ScoreInto(options, *request.chat_logprobs,
                     static_cast<std::size_t>(memory_->capacity()));
  }
  Generation generation = resume != nullptr ? resume->generation : Generation{};
  if (resume != nullptr && !output.Drain()) {
    if (output.error()) return std::unexpected(*output.error());
    if (exchange.Yielding()) {
      auto kept =
          KeepContinuation(rendered, generation, options, output.Save(), resume->reused, *memory_);
      if (!kept) return std::unexpected(kept.error());
      retire(false, *kept);  // parked with its continuation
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
  options.on_unit = [&exchange] { exchange.Generated(); };  // /metrics' TTFT and ITL
  options.on_tokens = [&](std::span<const std::int32_t> fresh) {
    server_.TouchActivity();
    const std::uint64_t held =
        (generation.tokens.capacity() + continued.capacity()) * sizeof(std::int32_t);
    token_problem = FundHistory(token_charge, *memory_, held, true);
    return !token_problem && output.Push(fresh);
  };
  std::uint32_t reused = 0;
  bool reuse_counted =
      false;  // the turn's first reuse is in /metrics (a retry's is not the turn's)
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
    const auto swap_began = Clock::now();
    if (auto refused = ActivateFor(*m, m->name()); refused) {
      return std::unexpected(std::move(*refused));
    }
    ReportSwap(exchange, swap_began);
    // A swap is one program (about 10 s on a Spark), watched as one unit
    // at its bytes; whatever ended the request meanwhile (the client gone,
    // the backend stalled, the deadline, the runtime stopping) ends it
    // here, before any of its model work. The exchange answers for it.
    if (!exchange.Continue()) {
      return so_far(0);
    }
    l.default_branch().set_principal_scope(request.principal_scope);
  }
  // A vision LLM's images (D-129): fitted, then encoded before the request's
  // lease opens (an encoding takes its own), their rows its prompt's.
  std::vector<VisionImage> media_images;
  std::vector<std::vector<float>> media_rows;
  std::vector<Llm::PromptMedia> media;
  MemoryCharge media_charge;
  if (needs_model && !rendered.media_first.empty()) {
    auto* vision = dynamic_cast<VisionLlm*>(&l);
    if (vision == nullptr)
      return std::unexpected(
          Failure(400, "this model takes no images", "unsupported_content_type", "messages"));
    const std::function<bool()> cancelled = [&exchange] {
      return !base::Pulse() || !exchange.Continue();
    };
    if (auto refused =
            FitMedia(*vision, rendered, media_images, media_rows, media, media_charge, cancelled))
      return std::unexpected(std::move(*refused));
    std::vector<const VisionImage*> images;
    images.reserve(media_images.size());
    for (const auto& image : media_images) images.push_back(&image);
    const auto encode_on = [&exchange] { return base::Pulse() && exchange.Continue(); };
    auto encoded = vision->Encode(images, encode_on);
    // A hung encoding (its waits cancelled by the hang ladder's rung 1):
    // rung 2, as a hung prompt unit (the model reset in place).
    if (!encoded && server_.node().TakeHangCancelled())
      return std::unexpected(RecoverFromHang(*m, std::format("{}'s image encoding", m->name())));
    if (!encoded && !exchange.Continue()) return so_far(0);
    // Refused for room (its request's page-in, or a new geometry's install,
    // over the budget: a clean refusal): the node's reclaim order frees what
    // it fell short (VisionLlm::encoder_bytes) and it encodes again; a
    // geometry's install, measured at the step that refused, again while
    // relief made that room (each retry gets past the step relieved; it ends
    // when relief frees less than asked). Still refused, the request is
    // answered 503 (a retry may fit). Any other failure is answered as it
    // is, nothing evicted.
    for (bool first = true;
         !encoded && vision->capacity_refused() && (first || vision->install_refused_for_room());
         first = false) {
      const std::uint64_t needed = vision->encoder_bytes();
      if (server_.RelieveRefusedState(needed, kEncoderRefused) < needed) break;
      encoded = vision->Encode(images, encode_on);
      if (!encoded && server_.node().TakeHangCancelled())
        return std::unexpected(RecoverFromHang(*m, std::format("{}'s image encoding", m->name())));
      if (!encoded && !exchange.Continue()) return so_far(0);
    }
    if (!encoded) {
      if (!exchange.Continue()) return so_far(0);
      if (vision->capacity_refused())
        return std::unexpected(
            Failure(503, "the request's images could not be encoded for room: " + encoded.error(),
                    "capacity_refused"));
      return std::unexpected(
          Failure(500, "the request's images could not be encoded: " + encoded.error()));
    }
    if (auto err = service_detail::AssignEncodedMedia(*encoded, media_images, media_rows))
      return std::unexpected(Failure(500, "the request's images could not be encoded: " + *err));
  }
  // Idle branches' retained state gives way to this request, the largest
  // first; a refusal it still meets fails the request alone.
  const ScopedReclaim reclaim(l, SerialReclaim(l), SerialRoom(l));
  SerialCapacity capacity(l);
  const auto run = [&]() -> Status {
    // Between chunks, whatever ends the request (the client gone, the
    // backend stalled, the deadline, the runtime stopping) stops the
    // prefill: an ordinary end, the state holding the chunks that ran
    // (serving.h Llm::Prefill).
    if (max_tokens == 0 || generation.stopped) return {};
    std::vector<float> last;
    const std::uint32_t prefix_boundary =
        service_detail::ServingPrefixBoundary(rendered.prefix_boundary);
    auto r = media.empty() ? l.PreparePrompt(tokens, rendered.stable_boundary, last, reused, go_on,
                                             &prefill, false, resume != nullptr, prefix_boundary)
                           : l.PrepareMediaPrompt(tokens, media, rendered.stable_boundary, last,
                                                  reused, go_on, &prefill, prefix_boundary);
    // Its reuse is known: /metrics' prefix-cache query, once a turn.
    if (resume == nullptr && !std::exchange(reuse_counted, true)) l.CountTurnReuse(prompt, reused);
    if (!r) {
      return capacity(r, "the prompt could not be processed: ");
    }
    if (prefill.stopped || max_tokens == 0 || generation.stopped ||
        !exchange.Next(Phase::kDecode, 0)) {
      return {};  // the state holds what ran; the exchange answers for why
    }
    // A fresh generation owes the turn's entry snapshot (R5b3).
    l.WantEntrySnapshot(branch, resume != nullptr ? 0 : retained.record.snapshot_room);
    auto generated = l.Generate(last, options, generation, resume != nullptr);
    // Any refusal by the request's tool or grammar constraint (no allowed
    // candidate, a token or forced span outside it) is this request's alone,
    // as in a cohort.
    if (!generated && options.tool_sampling && options.tool_sampling->refused() &&
        l.generation_cohort_usable()) {
      constraint_problem =
          Failure(500, "the generation was refused by its tool constraint: " + generated.error(),
                  "tool_output_invalid");
      return {};  // EndRequest still authenticates retirement before this is returned.
    }
    if (!generated && options.grammar_constraint && options.grammar_constraint->refused() &&
        l.generation_cohort_usable()) {
      constraint_problem =
          Failure(500, "the generation was refused by its grammar constraint: " + generated.error(),
                  "grammar_output_invalid");
      return {};  // EndRequest still authenticates retirement before this is returned.
    }
    return capacity(generated, "the generation failed: ");
  };
  bool opening_refused = false;
  serial_ = &l;  // /metrics' KV-cache usage reads its default branch while it runs
  auto ran = needs_model ? InRequestRelieving(l, run, exchange, opening_refused) : Status{};
  serial_ = nullptr;
  if (!ran && opening_refused) {
    if (!exchange.Continue()) return so_far(0);
    Say(log_, std::format("{}'s request could not open for room: refused", m->name()));
    return std::unexpected(Failure(503,
                                   "the request's conversation state could not be made resident "
                                   "for room: " +
                                       ran.error(),
                                   "capacity_refused"));
  }
  if (!ran) {
    if (server_.node().TakeHangCancelled()) {
      return std::unexpected(RecoverFromHang(*m, std::format("{}'s request", m->name())));
    }
    if (config_.dev_pair.enabled) return std::unexpected(Failure(503, ran.error()));
    Fail(std::format("{}'s request: {}", m->name(), ran.error()));
    return std::unexpected(Failure(500, "the generation failed; the runtime is stopping"));
  }
  const bool hung = server_.node().TakeHangCancelled();
  if (hung) {
    // A step ended after its request was cancelled for a hang: the reply
    // so far stands, and the model is reset for the next.
    (void)RecoverFromHang(*m, std::format("{}'s request", m->name()));
  }
  if (capacity.refusal()) {
    RefusedAlone(l);
    const std::size_t held = std::max(l.history().size(), tokens.size() + generation.tokens.size());
    const auto positions = static_cast<std::uint32_t>(std::min<std::size_t>(held + 1, l.context()));
    const auto needed = l.StateBytesThrough(positions);
    const std::uint64_t required = needed ? *needed : l.ResidentStateBytes(branch);
    const int status =
        SoloCapacityRefusalStatus(required, server_.state_room_for(l), server_.state_room_known());
    return std::unexpected(Failure(status, *capacity.refusal(), "capacity_refused"));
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
    retire(false, *yielded);  // parked with its continuation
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
  // It retires as a cohort member does (published only by a turn that
  // completed: no error, not cancelled): its continuation published from
  // the default branch, or a final turn's release applied, only once its
  // generation ended (a stop token, its limit, or a stop string) and its
  // output was delivered. A turn cut short (its client gone, stalled or past
  // its deadline, or the runtime stopping, before or during its decode; a
  // hang's cancellation) drops its record: nothing published, nothing
  // released. Its outcome is read, never probed (Continue would wait on a
  // slow reader).
  retire(!hung && output.done() && (!continues || exchange.Stopped()), nullptr);
  const std::uint32_t final_cached = resume != nullptr ? resume->reused : reused;
  const std::uint32_t cache_write = prompt > final_cached ? prompt - final_cached : 0;
  return api::Completion{.prediction = rendered.PredictionCounts(generation.tokens),
                         .completion_tokens = static_cast<std::uint32_t>(generation.tokens.size()),
                         .cached_tokens = final_cached,
                         .cache_write_tokens = cache_write,
                         .stopped = generation.stopped,
                         .literal = {},
                         .yielded = nullptr};
}

std::expected<api::Completion, api::Error> NodeBackend::Complete(
    const api::CompletionRequest& request, api::Exchange& exchange) {
  // A request's activity, as a chat turn's (shared mode's idle release).
  server_.TouchActivity();
  const auto& controls = request.options;
  Served* model = server_.Find(ResolveModelName(controls.model));
  if (model == nullptr || !model->llm()) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  auto& llm = static_cast<Llm&>(*model);
  if (config_.dev_pair.enabled && (request.prompt_logprobs || (request.echo && request.logprobs)))
    return std::unexpected(Failure(400, "paired models do not support prompt scoring"));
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
  const auto max_tokens = prompt->max_tokens;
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
  const auto swap_began = Clock::now();
  if (auto refused = ActivateFor(*model, "the literal completion model"); refused) {
    return std::unexpected(std::move(*refused));
  }
  ReportSwap(exchange, swap_began);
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
                          .stop = !request.options.ignore_eos,
                          .keep_logits = false,
                          .sampling = std::nullopt,
                          .seed = 0,
                          .on_tokens = {},
                          .on_logits = {},
                          .principal_scope = request.options.principal_scope};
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
    if (*request.logprobs <= execution::kSampleTopMost) {
      // A plain step may score its row on the device instead (T6a-3).
      options.on_scores = [&](std::int32_t id, const execution::TokenScores& scores) {
        auto scored = generated_rows.AddScores(id, scores);
        if (!scored) {
          output_problem = scored.error();
          return false;
        }
        result.literal.logprobs.push_back(std::move(*scored));
        return exchange.Continue();
      };
      options.score_top = *request.logprobs;
    }
  }
  Generation generation;
  MemoryCharge token_charge;
  options.on_unit = [&exchange] { exchange.Generated(); };  // /metrics' TTFT and ITL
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
  const ScopedReclaim reclaim(llm, SerialReclaim(llm), SerialRoom(llm));
  SerialCapacity capacity(llm);
  bool opening_refused = false;
  bool prompted = false;  // its prompt began: a prefix-cache query that reuses nothing
  serial_ = &llm;
  auto ran = InRequestRelieving(
      llm,
      [&]() -> Status {
        llm.default_branch().set_principal_scope(request.options.principal_scope);
        if (auto cleared = llm.Clear(); !cleared) {
          return cleared;
        }
        if (!std::exchange(prompted, true)) {
          llm.CountTurnReuse(static_cast<std::uint32_t>(tokens.size()), 0);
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
      },
      exchange, opening_refused);
  serial_ = nullptr;
  if (!ran && opening_refused) {
    Say(log_,
        std::format("{}'s literal completion could not open for room: refused", model->name()));
    return std::unexpected(Failure(503,
                                   "the request's conversation state could not be made resident "
                                   "for room: " +
                                       ran.error(),
                                   "capacity_refused"));
  }
  if (!ran) {
    if (server_.node().TakeHangCancelled()) {
      return std::unexpected(RecoverFromHang(*model, "a literal completion"));
    }
    if (config_.dev_pair.enabled) return std::unexpected(Failure(503, ran.error()));
    Fail("the literal completion failed: " + ran.error());
    return std::unexpected(Failure(500, "the completion failed; the runtime is stopping"));
  }
  if (server_.node().TakeHangCancelled()) {
    (void)RecoverFromHang(*model, "a literal completion");
  }
  if (capacity.refusal()) {
    RefusedAlone(llm);
    const std::size_t held =
        std::max(llm.history().size(), tokens.size() + generation.tokens.size());
    const auto positions =
        static_cast<std::uint32_t>(std::min<std::size_t>(held + 1, llm.context()));
    const auto needed = llm.StateBytesThrough(positions);
    const std::uint64_t required = needed ? *needed : llm.ResidentStateBytes(llm.default_branch());
    const int status = SoloCapacityRefusalStatus(required, server_.state_room_for(llm),
                                                 server_.state_room_known());
    return std::unexpected(Failure(status, *capacity.refusal(), "capacity_refused"));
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

std::expected<std::string, api::Error> NodeBackend::InspectTokens(const api::ChatRequest& request,
                                                                  const api::CompletionRequest* raw,
                                                                  bool decode) {
  Served* m = server_.Find(ResolveModelName(request.model));
  if (!m || !m->llm())
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  auto& model = static_cast<Llm&>(*m);
  if (raw)
    return api::InspectPrompt(model.tokenizer(), model.usable_context(), *memory_, raw, decode, {},
                              {}, false);
  DummyExchange dummy;
  std::string text;
  auto prompt = PrepareChat(model, request, dummy, *memory_,
                            config_.client.mid_conversation_system_policy, &text);
  if (!prompt) return std::unexpected(std::move(prompt.error()));
  return api::InspectPrompt(model.tokenizer(), model.usable_context(), *memory_, nullptr, false,
                            prompt->tokens(), text, request.add_special_tokens);
}

std::expected<std::uint32_t, api::Error> NodeBackend::CountTokens(const api::ChatRequest& request) {
  // Thread-safety contract: `CountTokens` may run on the parse worker thread
  // concurrently with driver-thread model execution. `server_.Find()` inspects
  // the post-startup immutable `models_` table, and `PrepareChat()` invokes
  // only post-`Setup()` immutable `Llm` methods (`usable_context()`,
  // `tokenizer()`, `Defaults()`, `RenderChargeFor()`, `RenderChat()`).
  Served* m = server_.Find(ResolveModelName(request.model));
  if (m == nullptr || !m->llm()) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  auto& l = static_cast<Llm&>(*m);
  DummyExchange dummy;
  auto rendered =
      PrepareChat(l, request, dummy, *memory_, config_.client.mid_conversation_system_policy);
  if (!rendered) {
    return std::unexpected(rendered.error());
  }
  return static_cast<std::uint32_t>(rendered->tokens().size());
}

std::expected<api::SystemOneResult, api::Error> NodeBackend::Decide(
    const api::SystemOneRequest& request, api::Exchange& exchange) {
  const std::array requests{&request};
  const std::array exchanges{&exchange};
  auto out = DecideBatch(requests, exchanges);
  return std::move(out.front());
}

std::size_t NodeBackend::DecisionBatchCapacity(std::string_view model) {
  Served* m = server_.Find(model);
  if (auto* decision = dynamic_cast<EngineDecision*>(m); decision != nullptr) {
    return std::max<std::size_t>(decision->batch_capacity(), 1);
  }
  if (auto* dec_llm = dynamic_cast<LlmDecisionModel*>(m); dec_llm != nullptr) {
    return std::max<std::size_t>(dec_llm->batch_capacity(), 1);
  }
  return 1;
}

bool NodeBackend::SupportsDecisionAttentionLayout(std::string_view model) const {
  return dynamic_cast<const LlmDecisionModel*>(server_.Find(model)) != nullptr;
}

// One decision batch (rule 11: requests to one decision model batch): each
// member's record prepared alone (its own refusal is its own: a bad member
// never fails or names its peers to them), each admitted with the batch's
// whole work (its prefills run one after another), the model swapped in
// once, one EngineDecision::Decide over the members still waiting, each
// answered; a member cancelled before the batch runs is answered 499 and
// left out, one cancelled while it runs is answered 499 (the batch goes on
// while any member waits).
std::vector<std::expected<api::SystemOneResult, api::Error>> NodeBackend::DecideBatch(
    std::span<const api::SystemOneRequest* const> requests,
    std::span<api::Exchange* const> exchanges) {
  using Result = std::expected<api::SystemOneResult, api::Error>;
  std::vector<Result> out(requests.size(), std::unexpected(Failure(500, "not run")));
  server_.TouchActivity();
  if (requests.empty()) return out;
  const auto& model = requests.front()->model;
  Served* m = server_.Find(model);
  if (m == nullptr) {
    for (auto& r : out)
      r = std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
    return out;
  }
  auto* decision = dynamic_cast<EngineDecision*>(m);
  auto* dec_llm = dynamic_cast<LlmDecisionModel*>(m);
  if (decision == nullptr && dec_llm == nullptr) {
    for (auto& r : out)
      r = std::unexpected(
          Failure(400, std::format("model '{}' does not support schema decisions", model),
                  "invalid_model_type", "model"));
    return out;
  }
  if (dec_llm != nullptr) {
    std::uint64_t swap_bytes = 0;
    if (server_.resident() != m) {
      swap_bytes = m->weight_read_bytes();
      if (auto* resident = server_.resident(); resident != nullptr && resident->llm())
        swap_bytes += static_cast<Llm&>(*resident).state_snapshot_bytes();
    }
    std::vector<std::optional<LlmDecisionModel::PreparedRequest>> prepared(requests.size());
    std::vector<std::size_t> live;
    std::uint64_t rows = 0;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      if (requests[i]->model != model) {
        out[i] = std::unexpected(Failure(500, "a decision batch spans two models"));
        continue;
      }
      auto one = dec_llm->Prepare(*requests[i]);
      if (!one) {
        out[i] = std::unexpected(one.error());
        continue;
      }
      rows += one->input_tokens;
      prepared[i] = std::move(*one);
      live.push_back(i);
    }
    const auto work = static_cast<std::uint32_t>(
        std::clamp<std::uint64_t>(rows, 1, std::numeric_limits<std::uint32_t>::max()));
    std::erase_if(live, [&](std::size_t i) {
      if (exchanges[i]->Admit(
              {.prompt_tokens = work, .max_tokens = 1, .swap_bytes = swap_bytes, .floors = {}}))
        return false;
      out[i] = std::unexpected(Failure(499, "decision cancelled at admission", "cancelled"));
      return true;
    });
    const auto drop_cancelled = [&](std::string_view when) {
      std::erase_if(live, [&](std::size_t i) {
        if (exchanges[i]->Continue()) return false;
        out[i] =
            std::unexpected(Failure(499, std::format("decision cancelled {}", when), "cancelled"));
        return true;
      });
    };
    if (live.empty()) return out;
    if (server_.resident() != m) {
      for (const auto i : live) (void)exchanges[i]->Next(Phase::kSwap, swap_bytes);
      drop_cancelled("before model swap");
      if (live.empty()) return out;
    }
    if (auto refused = ActivateFor(*m, "the decision model"); refused) {
      for (const auto i : live) out[i] = std::unexpected(*refused);
      return out;
    }
    for (const auto i : live) (void)exchanges[i]->Next(Phase::kPrefill, work);
    drop_cancelled("after model swap");
    if (live.empty()) return out;
    std::vector<const api::SystemOneRequest*> batch;
    std::vector<const LlmDecisionModel::PreparedRequest*> records;
    for (const auto i : live) {
      const auto& record = prepared[i];
      if (!record) continue;
      batch.push_back(requests[i]);
      records.push_back(&*record);
    }
    const auto go_on = [&] {
      return std::ranges::any_of(live, [&](std::size_t i) { return exchanges[i]->Continue(); });
    };
    auto decided = dec_llm->Decide(batch, records, go_on);
    if (!decided) {
      std::optional<api::Error> hung;
      if (server_.node().TakeHangCancelled())
        hung = RecoverFromHang(*m, std::format("{}'s request", m->name()));
      for (const auto i : live) out[i] = std::unexpected(hung ? *hung : decided.error());
      return out;
    }
    bool served = false;
    for (std::size_t k = 0; k < live.size(); ++k) {
      const auto i = live[k];
      if (exchanges[i]->Continue()) {
        out[i] = Result(std::move((*decided)[k]));
        served = true;
      } else {
        out[i] = Result(
            std::unexpected(Failure(499, "decision cancelled during execution", "cancelled")));
      }
    }
    if (served && ladder_ != nullptr) {
      ladder_->Served(m->name());
    }
    return out;
  }
  for (const auto* request : requests) {
    if (const auto& layout = request->decision_attention_layout) {
      Say(log_, std::format("model '{}': ignoring unsupported decision_attention_layout '{}'",
                            model, *layout));
    }
  }
  std::uint64_t swap_bytes = 0;
  if (server_.resident() != m) {
    swap_bytes = m->weight_read_bytes();
    if (auto* resident = server_.resident(); resident != nullptr && resident->llm())
      swap_bytes += static_cast<Llm&>(*resident).state_snapshot_bytes();
  }
  // Each member's record, alone.
  std::vector<std::optional<EngineDecision::Prepared>> prepared(requests.size());
  std::vector<std::size_t> live;
  std::uint64_t rows = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (requests[i]->model != model) {
      out[i] = std::unexpected(Failure(500, "a decision batch spans two models"));
      continue;
    }
    // Its images decoded and fitted here, charged to the request memory
    // until the batch ends (their rows' storage included).
    auto one = decision->Prepare(*requests[i], memory_.get());
    if (!one) {
      out[i] = std::unexpected(one.error());
      continue;
    }
    rows += one->record.tokens.size();
    prepared[i] = std::move(*one);
    live.push_back(i);
  }
  // The batch's prefills run one after another (the token stage's prompt
  // chunks run alone): every member's deadline and beats allow all of them.
  const auto work = static_cast<std::uint32_t>(
      std::clamp<std::uint64_t>(rows, 1, std::numeric_limits<std::uint32_t>::max()));
  std::erase_if(live, [&](std::size_t i) {
    if (exchanges[i]->Admit(
            {.prompt_tokens = work, .max_tokens = 1, .swap_bytes = swap_bytes, .floors = {}}))
      return false;
    out[i] = std::unexpected(Failure(499, "decision cancelled at admission", "cancelled"));
    return true;
  });
  const auto drop_cancelled = [&](std::string_view when) {
    std::erase_if(live, [&](std::size_t i) {
      if (exchanges[i]->Continue()) return false;
      out[i] =
          std::unexpected(Failure(499, std::format("decision cancelled {}", when), "cancelled"));
      return true;
    });
  };
  if (live.empty()) return out;
  if (server_.resident() != m) {
    for (const auto i : live) (void)exchanges[i]->Next(Phase::kSwap, swap_bytes);
    drop_cancelled("before model swap");
    if (live.empty()) return out;
  }
  if (auto refused = ActivateFor(*m, "the decision model"); refused) {
    for (const auto i : live) out[i] = std::unexpected(*refused);
    return out;
  }
  for (const auto i : live) (void)exchanges[i]->Next(Phase::kPrefill, work);
  drop_cancelled("after model swap");
  if (live.empty()) return out;
  std::vector<const api::SystemOneRequest*> batch;
  std::vector<const EngineDecision::Prepared*> records;
  for (const auto i : live) {
    const auto& prep = prepared[i];
    if (!prep) continue;
    batch.push_back(requests[i]);
    records.push_back(&*prep);
  }
  const auto go_on = [&] {
    return std::ranges::any_of(live, [&](std::size_t i) { return exchanges[i]->Continue(); });
  };
  auto decided = decision->Decide(batch, records, go_on, memory_.get());
  // The token stage's encoder refused for room (P1c: a record's images; its
  // page-in or a new geometry's install): the node's reclaim order frees
  // what it fell short and the batch runs again, as the chat route's
  // encoding does (a geometry's install again while relief made its room).
  // Still refused, every member is answered 503 (a retry may fit).
  if (auto* vision = dynamic_cast<VisionLlm*>(decision->token()); vision != nullptr)
    for (bool first = true;
         !decided && decided.error().type == "capacity_refused" && vision->capacity_refused() &&
         (first || vision->install_refused_for_room());
         first = false) {
      const std::uint64_t needed = vision->encoder_bytes();
      if (server_.RelieveRefusedState(needed, kEncoderRefused) < needed) break;
      decided = decision->Decide(batch, records, go_on, memory_.get());
    }
  if (!decided) {
    std::optional<api::Error> hung;
    if (server_.node().TakeHangCancelled())
      hung = RecoverFromHang(*m, std::format("{}'s request", m->name()));
    for (const auto i : live) out[i] = std::unexpected(hung ? *hung : decided.error());
    return out;
  }
  bool served = false;
  for (std::size_t k = 0; k < live.size(); ++k) {
    const auto i = live[k];
    if (exchanges[i]->Continue()) {
      out[i] = Result(std::move((*decided)[k]));
      served = true;
    } else {
      out[i] =
          Result(std::unexpected(Failure(499, "decision cancelled during execution", "cancelled")));
    }
  }
  if (served && ladder_ != nullptr) {
    ladder_->Served(m->name());
  }
  return out;
}

std::expected<api::EmbeddingResult, api::Error> NodeBackend::Embed(
    const api::EmbeddingRequest& request, api::Exchange& exchange) {
  const std::array requests{&request};
  const std::array exchanges{&exchange};
  auto out = EmbedBatch(requests, exchanges);
  return std::move(out.front());
}

std::size_t NodeBackend::EmbeddingBatchCapacity(std::string_view model) {
  if (auto* pair = dynamic_cast<EngineEmbedding*>(server_.Find(model)); pair && pair->paired())
    return components::kMaxSpatialOwners;
  auto* emb = dynamic_cast<EmbeddingModel*>(server_.Find(model));
  return emb != nullptr ? std::max<std::size_t>(emb->batch_capacity(), 1) : 1;
}

std::vector<std::expected<api::EmbeddingResult, api::Error>> NodeBackend::EmbedBatch(
    std::span<const api::EmbeddingRequest* const> requests,
    std::span<api::Exchange* const> exchanges) {
  using Result = std::expected<api::EmbeddingResult, api::Error>;
  std::vector<Result> out(requests.size());
  for (auto& result : out) result = std::unexpected(Failure(500, "not run"));
  server_.TouchActivity();
  if (requests.empty()) return out;
  const auto& model = requests.front()->model;
  Served* m = server_.Find(model);
  if (m == nullptr) {
    for (auto& r : out)
      r = std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
    return out;
  }
  std::uint64_t swap_bytes = 0;
  if (server_.resident() != m) {
    swap_bytes = m->weight_read_bytes();
    if (auto* resident = server_.resident(); resident != nullptr && resident->llm())
      swap_bytes += static_cast<Llm&>(*resident).state_snapshot_bytes();
  }

  // Bicubic's radius is two. Each axis holds bounds, double coefficients
  // and their fixed-point conversion (chat/image_preprocess.cc).
  const auto resize_scratch = [](const chat::ImageDecodePlan& plan, std::uint64_t width,
                                 std::uint64_t height) {
    const auto axis = [](std::uint64_t in, std::uint64_t out) {
      if (in == out) return std::uint64_t{0};
      const auto radius = (2 * std::max(in, out) + out - 1) / out;
      return out * (2 * sizeof(int) + (2 * radius + 1) * (sizeof(double) + sizeof(std::int32_t)));
    };
    return axis(plan.width, width) + axis(plan.height, height) + plan.height * width * 3;
  };
  if (auto* pair = dynamic_cast<EngineEmbedding*>(m); pair && pair->paired()) {
    struct Item {
      std::size_t request, index;
      std::vector<std::int32_t> tokens;
      std::vector<float> planes;
    };
    std::array<std::vector<Item>, 2> groups;
    std::vector<MemoryCharge> scratch(requests.size());
    const auto& spec = pair->image_spec();
    const std::uint64_t pixels = std::uint64_t{spec.width} * spec.height;
    const chat::MediaIntakeBounds limits;
    const chat::ImageDecodeBounds bounds{limits.max_image_bytes, limits.max_image_pixels,
                                         UINT64_MAX};
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& request = *requests[i];
      if (request.model != model ||
          (!request.input_kinds.empty() && request.input_kinds.size() != request.inputs.size())) {
        out[i] = std::unexpected(Failure(400, "invalid embedding batch"));
        continue;
      }
      const auto dim = pair->embedding_dim();
      if (const auto dims = request.dimensions; dims && (*dims == 0 || *dims > dim)) {
        out[i] =
            std::unexpected(Failure(400, std::format("dimensions must be between 1 and {}", dim),
                                    "invalid_dimensions", "dimensions"));
        continue;
      }
      if (!exchanges[i]->Admit({.prompt_tokens = pair->context(),
                                .max_tokens = 1,
                                .swap_bytes = swap_bytes,
                                .floors = {}})) {
        out[i] = std::unexpected(Failure(499, "embedding cancelled", "cancelled"));
        continue;
      }
      out[i] = api::EmbeddingResult{};
      out[i]->model = model;
      out[i]->embeddings.resize(request.inputs.size());
      const std::function<bool()> cancelled = [&] { return !exchanges[i]->Continue(); };
      auto pay = [&](std::uint64_t bytes) {
        if (!memory_ || scratch[i].Add(*memory_, bytes)) return true;
        out[i] = std::unexpected(
            Failure(503, "embedding inputs exceed request memory", "request_memory_busy"));
        return false;
      };
      for (std::size_t j = 0; j < request.inputs.size(); ++j) {
        if (cancelled()) {
          out[i] = std::unexpected(Failure(499, "embedding cancelled", "cancelled"));
          break;
        }
        const auto& input = request.inputs[j];
        const auto kind =
            request.input_kinds.empty() ? api::EmbeddingInputKind::kText : request.input_kinds[j];
        Item item{i, j, {}, {}};
        if (kind == api::EmbeddingInputKind::kText) {
          if (!pay((input.size() * 128ULL) + (pair->context() * sizeof(std::int32_t)))) break;
          auto ids = pair->text_encoder().Encode(input, cancelled);
          if (!ids && cancelled()) {
            out[i] = std::unexpected(Failure(499, "embedding cancelled", "cancelled"));
            break;
          }
          if (!ids ||
              (ids->size() >= pair->context() && request.truncate == api::Truncation::kNone)) {
            out[i] = std::unexpected(Failure(
                400, ids ? "text exceeds encoder positions" : ids.error(), "invalid_input"));
            break;
          }
          if (ids->size() >= pair->context() && request.truncate == api::Truncation::kStart)
            ids->erase(ids->begin(), ids->end() - static_cast<std::ptrdiff_t>(pair->context() - 1));
          ids->resize(pair->context() - 1, pair->text_encoder().eos());
          ids->push_back(pair->text_encoder().eos());
          item.tokens = std::move(*ids);
        } else {
          if (kind != api::EmbeddingInputKind::kImageUrl) {
            out[i] = std::unexpected(Failure(400, "unresolved image"));
            break;
          }
          const auto held = scratch[i].bytes();
          if (!pay(input.size() + (pixels * 32))) break;
          auto media = chat::ParseMediaSource(input, "image/png", limits.max_image_bytes, false);
          if (!media) {
            out[i] = std::unexpected(Failure(400, media.error(), "invalid_input"));
            break;
          }
          auto plan = chat::PlanImageDecode(media->bytes, bounds);
          if (!plan) {
            out[i] = std::unexpected(Failure(400, plan.error(), "invalid_input"));
            break;
          }
          if (!pay(plan->peak_bytes + resize_scratch(*plan, spec.width, spec.height))) break;
          auto decoded = chat::DecodeImage(media->bytes, bounds, {.cancelled = &cancelled});
          if (!decoded) {
            out[i] = std::unexpected(Failure(cancelled() ? 499 : 400, decoded.error()));
            break;
          }
          auto fitted = chat::FitImage(*decoded, spec);
          if (!fitted) {
            out[i] = std::unexpected(Failure(400, fitted.error()));
            break;
          }
          item.planes = chat::PlanarUnit(*fitted);
          scratch[i].ReduceTo(held + item.planes.capacity() * sizeof(float));
        }
        if (out[i]->prompt_tokens > UINT32_MAX - pair->context()) {
          out[i] = std::unexpected(Failure(400, "token count overflow"));
          break;
        }
        out[i]->prompt_tokens += item.tokens.empty() ? 1 : pair->context();
        groups[item.tokens.empty() ? 1 : 0].push_back(std::move(item));
      }
    }
    if (server_.resident() != m) {
      for (std::size_t i = 0; i < out.size(); ++i) {
        if (!out[i]) continue;
        (void)exchanges[i]->Next(Phase::kSwap, swap_bytes);
        if (!exchanges[i]->Continue())
          out[i] = std::unexpected(Failure(499, "embedding cancelled", "cancelled"));
      }
    }
    if (std::ranges::none_of(out, [](const auto& r) { return r.has_value(); })) return out;
    if (auto refused = ActivateFor(*m, "the paired encoder"); refused) {
      for (auto& r : out)
        if (r) r = std::unexpected(*refused);
      return out;
    }
    for (std::size_t i = 0; i < out.size(); ++i)
      if (out[i]) (void)exchanges[i]->Next(Phase::kPrefill, out[i]->prompt_tokens);
    for (std::size_t segment = 0; segment < groups.size(); ++segment) {
      std::size_t wave = components::kMaxSpatialOwners;
      auto& group = groups[segment];
      for (std::size_t pos = 0; pos < group.size();) {
        const auto start = pos;
        std::vector<PipelineOwner> owners;
        std::vector<const Item*> items;
        while (pos < group.size() && owners.size() < wave) {
          const auto& item = group[pos++];
          auto i = item.request;
          if (!out[i]) continue;
          if (!exchanges[i]->Continue()) {
            out[i] = std::unexpected(Failure(499, "embedding cancelled", "cancelled"));
            continue;
          }
          auto rows = segment ? static_cast<std::uint32_t>(pixels) : pair->context();
          owners.push_back({.rows = rows,
                            .staged = segment ? std::as_bytes(std::span(item.planes))
                                              : std::as_bytes(std::span(item.tokens)),
                            .shape = components::SpatialShape{1, rows, segment ? 3U : 1U, 1},
                            .segment = static_cast<std::uint8_t>(segment)});
          items.push_back(&item);
        }
        if (items.empty()) continue;
        const auto go_on = [&] {
          return base::Pulse() && std::ranges::any_of(items, [&](const auto* item) {
                   return exchanges[item->request]->Continue();
                 });
        };
        auto vectors = pair->RunSegment(owners, go_on);
        for (bool retry = true; !vectors; retry = false) {
          if (server_.node().TakeHangCancelled()) {
            auto error = RecoverFromHang(*m, "paired embedding");
            for (auto& result : out)
              if (result) result = std::unexpected(error);
            return out;
          }
          if (!retry || !pair->capacity_refused() || !go_on()) break;
          const auto needed = pair->refused_bytes();
          if (server_.RelieveRefusedState(needed, kEncoderRefused) < needed) break;
          vectors = pair->RunSegment(owners, go_on);
        }
        if (!vectors && pair->capacity_refused() && items.size() > 1) {
          wave = items.size() / 2;
          pos = start;
          continue;
        }
        for (std::size_t j = 0; j < items.size(); ++j) {
          const auto i = items[j]->request;
          if (!out[i]) continue;
          if (!exchanges[i]->Continue()) {
            out[i] = std::unexpected(Failure(499, "embedding cancelled", "cancelled"));
            continue;
          }
          if (!vectors) {
            out[i] = std::unexpected(pair->capacity_refused()
                                         ? Failure(503, vectors.error(), "capacity_refused")
                                         : Failure(500, vectors.error()));
            continue;
          }
          const auto& values = (*vectors)[j].values;
          if (memory_ && !out[i]->matrix_charge.Add(*memory_, values.size() * sizeof(float))) {
            out[i] =
                std::unexpected(Failure(503, "embedding exceeds memory", "request_memory_busy"));
            continue;
          }
          auto row =
              EmbeddingModel::PoolAndNormalize(values, 1, static_cast<std::uint32_t>(values.size()),
                                               requests[i]->dimensions, requests[i]->normalize);
          if (!row) {
            out[i] = std::unexpected(Failure(400, row.error()));
            continue;
          }
          out[i]->embeddings[items[j]->index] = std::move(*row);
        }
      }
    }
    if (ladder_ && std::ranges::any_of(out, [](const auto& r) { return r.has_value(); }))
      ladder_->Served(m->name());
    return out;
  }
  auto* emb = dynamic_cast<EmbeddingModel*>(m);
  if (emb == nullptr) {
    for (auto& r : out)
      r = std::unexpected(Failure(400, std::format("model '{}' does not support embeddings", model),
                                  "invalid_model_type", "model"));
    return out;
  }
  struct PreparedReq {
    std::vector<std::vector<std::int32_t>> sequences;
    std::vector<EmbeddingModel::DocumentRows> documents;
    std::vector<std::optional<VisionImage>> pages;
    std::vector<MemoryCharge> page_charges;
    std::vector<std::vector<float>> patches;
    MemoryCharge scratch;
    std::uint32_t prompt_tokens = 0;
    MemoryCharge matrix_charge;
  };
  std::vector<std::optional<PreparedReq>> prepared(requests.size());
  std::vector<std::size_t> live;
  std::uint64_t total_rows = 0;
  const std::uint32_t dim = emb->embedding_dim();

  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (requests[i]->model != model) {
      out[i] = std::unexpected(Failure(500, "an embedding batch spans two models"));
      continue;
    }
    if (emb->token_rows() &&
        (requests[i]->protocol != api::TextProtocol::kOpenAI || requests[i]->ollama ||
         requests[i]->encoding_format != api::EmbeddingFormat::kFloat ||
         requests[i]->dimensions.value_or(dim) != dim ||
         requests[i]->truncate != api::Truncation::kNone)) {
      out[i] = std::unexpected(
          Failure(400, "token embeddings require full-width, untruncated OpenAI float output",
                  "invalid_input"));
      continue;
    }
    // A text encoder must never tokenize an image URL or file identifier.
    if (!requests[i]->input_kinds.empty() &&
        (!emb->image() || requests[i]->input_kinds.size() != requests[i]->inputs.size())) {
      out[i] = std::unexpected(
          Failure(400, "model does not support image embeddings", "unsupported_modality", "input"));
      continue;
    }
    if (const auto dims = requests[i]->dimensions; dims && (*dims == 0 || *dims > dim)) {
      out[i] = std::unexpected(Failure(400, std::format("dimensions must be between 1 and {}", dim),
                                       "invalid_dimensions", "dimensions"));
      continue;
    }
    PreparedReq p;
    p.sequences.reserve(requests[i]->inputs.size());
    std::optional<api::Error> err;
    const auto& kinds = requests[i]->input_kinds;
    if (!kinds.empty()) {
      p.documents.resize(kinds.size());
      p.pages.resize(kinds.size());
      p.page_charges.resize(kinds.size());
      p.patches.resize(kinds.size());
    }
    for (const std::string& text : requests[i]->inputs) {
      if (!exchanges[i]->Continue()) {
        err = Failure(499, "embedding cancelled during tokenization", "cancelled");
        break;
      }
      auto toks = [&]() -> std::expected<std::vector<std::int32_t>, api::Error> {
        auto j = p.sequences.size();
        if (kinds.empty() || kinds[j] == api::EmbeddingInputKind::kText)
          return emb->TokenizeInput(text, requests[i]->truncate);
        if (kinds[j] != api::EmbeddingInputKind::kImageUrl)
          return std::unexpected(Failure(400, "unresolved image"));
        auto pay = [&](std::uint64_t bytes) {
          return !memory_ || p.page_charges[j].Add(*memory_, bytes);
        };
        const auto busy = Failure(503, "document exceeds request memory", "request_memory_busy");
        if (!pay(text.size())) return std::unexpected(busy);
        const chat::MediaIntakeBounds limits;
        const chat::ImageDecodeBounds bounds{limits.max_image_bytes, limits.max_image_pixels,
                                             UINT64_MAX};
        auto media = chat::ParseMediaSource(text, "image/png", limits.max_image_bytes, false);
        if (!media) return std::unexpected(Failure(400, media.error()));
        auto plan = chat::PlanImageDecode(media->bytes, bounds);
        if (!plan) return std::unexpected(Failure(400, plan.error()));
        auto size = chat::FitSizeOf(plan->width, plan->height, emb->image()->input);
        if (!size) return std::unexpected(Failure(400, size.error()));
        if (!pay(plan->peak_bytes + resize_scratch(*plan, size->width, size->height) +
                 32ULL * size->width * size->height))
          return std::unexpected(busy);
        const std::function<bool()> cancelled = [&] { return !exchanges[i]->Continue(); };
        auto page = emb->Fit(media->bytes, bounds, 0, &cancelled);
        if (!page) return std::unexpected(Failure(cancelled() ? 499 : 400, page.error()));
        p.page_charges[j].ReduceTo(page->planes.capacity() * sizeof(float));
        if (memory_ && !p.scratch.Add(*memory_, std::uint64_t{page->rows} * emb->image()->width *
                                                    2 * sizeof(float)))
          return std::unexpected(busy);
        p.pages[j] = std::move(*page);
        return emb->DocumentTokens(*p.pages[j], p.documents[j]);
      }();
      if (!toks) {
        err = toks.error();
        break;
      }
      // Fund the retained normalized rows and the temporary projection before dispatch.
      std::uint64_t elements = 0;
      std::uint64_t bytes = 0;
      if (toks->size() > UINT32_MAX - p.prompt_tokens ||
          (emb->token_rows() && (__builtin_mul_overflow(toks->size(), dim, &elements) ||
                                 __builtin_mul_overflow(elements, 2 * sizeof(float), &bytes) ||
                                 (memory_ && !p.matrix_charge.Add(*memory_, bytes))))) {
        err = Failure(503, "embedding rows exceed request memory", "request_memory_busy");
        break;
      }
      p.prompt_tokens += static_cast<std::uint32_t>(toks->size());
      p.sequences.push_back(std::move(*toks));
    }
    if (err) {
      out[i] = std::unexpected(*err);
      continue;
    }
    total_rows += p.prompt_tokens;
    prepared[i] = std::move(p);
    live.push_back(i);
  }

  const auto work = static_cast<std::uint32_t>(
      std::clamp<std::uint64_t>(total_rows, 1, std::numeric_limits<std::uint32_t>::max()));
  std::erase_if(live, [&](std::size_t i) {
    if (exchanges[i]->Admit(
            {.prompt_tokens = work, .max_tokens = 1, .swap_bytes = swap_bytes, .floors = {}}))
      return false;
    out[i] = std::unexpected(Failure(499, "embedding cancelled at admission", "cancelled"));
    return true;
  });
  const auto drop_cancelled = [&](std::string_view when) {
    std::erase_if(live, [&](std::size_t i) {
      if (exchanges[i]->Continue()) return false;
      out[i] =
          std::unexpected(Failure(499, std::format("embedding cancelled {}", when), "cancelled"));
      return true;
    });
  };
  if (live.empty()) return out;
  if (server_.resident() != m) {
    for (const auto i : live) (void)exchanges[i]->Next(Phase::kSwap, swap_bytes);
    drop_cancelled("before model swap");
    if (live.empty()) return out;
  }
  if (auto refused = ActivateFor(*m, "the embedding model"); refused) {
    for (const auto i : live) out[i] = std::unexpected(*refused);
    return out;
  }
  for (const auto i : live) (void)exchanges[i]->Next(Phase::kPrefill, work);
  drop_cancelled("after model swap");
  if (live.empty()) return out;

  std::optional<api::Error> vision_hang;
  std::erase_if(live, [&](std::size_t i) {
    if (vision_hang) return false;
    auto& p = *prepared[i];
    for (std::size_t j = 0; j < p.pages.size(); ++j) {
      if (!p.pages[j]) continue;
      const std::array<const VisionImage*, 1> pages{&*p.pages[j]};
      const auto go_on = [&] { return base::Pulse() && exchanges[i]->Continue(); };
      auto encoded = emb->Encode(pages, go_on);
      for (bool first = true; !encoded; first = false) {
        if (server_.node().TakeHangCancelled()) {
          vision_hang = RecoverFromHang(*m, "embedding vision");
          return false;
        }
        if (!exchanges[i]->Continue()) {
          out[i] = std::unexpected(Failure(499, "embedding cancelled", "cancelled"));
          return true;
        }
        if (!emb->capacity_refused() || (!first && !emb->install_refused_for_room())) break;
        const auto needed = emb->encoder_bytes();
        if (server_.RelieveRefusedState(needed, kEncoderRefused) < needed) break;
        encoded = emb->Encode(pages, go_on);
      }
      if (!encoded) {
        out[i] = std::unexpected(emb->capacity_refused()
                                     ? Failure(503, encoded.error(), "capacity_refused")
                                     : Failure(500, encoded.error()));
        return true;
      }
      p.patches[j] = std::move(encoded->front());
      p.pages[j].reset();
      p.page_charges[j].Reset();
      p.documents[j].patches.values = p.patches[j];
    }
    return false;
  });
  if (vision_hang) {
    for (const auto i : live) out[i] = std::unexpected(*vision_hang);
    return out;
  }
  if (live.empty()) return out;
  std::vector<EmbeddingModel::DocumentRows> documents;
  // Flatten all live requests' sequences into one combined batch on the GPU,
  // carrying per-sequence Matryoshka `dimensions` so mixed-dimension concurrent
  // requests execute in one batched wave and truncate/normalize per sequence.
  std::vector<std::vector<std::int32_t>> all_seqs;
  std::vector<std::optional<std::uint32_t>> all_dims;
  std::vector<std::uint8_t> normalize;
  std::vector<std::size_t> owners;
  std::vector<std::pair<std::size_t, std::size_t>> slices;
  slices.reserve(live.size());
  for (const auto i : live) {
    auto& prep = prepared[i];
    if (!prep) continue;
    const std::size_t start = all_seqs.size();
    for (auto& seq : prep->sequences) {
      if (emb->image())
        documents.push_back(prep->documents.empty() ? EmbeddingModel::DocumentRows{}
                                                    : prep->documents[all_seqs.size() - start]);
      all_seqs.push_back(std::move(seq));
      all_dims.push_back(requests[i]->dimensions);
      normalize.push_back(requests[i]->normalize);
      owners.push_back(i);
    }
    slices.emplace_back(start, all_seqs.size() - start);
  }
  std::vector<std::uint8_t> cancelled(requests.size());
  const auto active = [&](std::size_t sequence) {
    const auto i = owners[sequence];
    if (!cancelled[i] && !exchanges[i]->Continue()) cancelled[i] = 1;
    return !cancelled[i];
  };
  std::uint64_t needed = 0;
  auto vectors = emb->EmbedTokens(all_seqs, all_dims, {}, normalize, active, &needed, documents);
  if (!vectors && needed &&
      server_.RelieveRefusedState(needed, "embedding state refused") >= needed)
    vectors = emb->EmbedTokens(all_seqs, all_dims, {}, normalize, active, nullptr, documents);
  if (!vectors) {
    std::optional<api::Error> hung;
    if (server_.node().TakeHangCancelled()) {
      hung = RecoverFromHang(*m, std::format("{}'s embedding request", m->name()));
    } else if (emb->token_rows() && vectors.error().status == 500) {
      if (auto recovered = emb->RecoverInPlace(); !recovered)
        hung = Failure(500, std::format("embedding recovery failed: {}", recovered.error()));
    }
    for (const auto i : live) {
      if (cancelled[i])
        out[i] = std::unexpected(Failure(499, "embedding cancelled", "cancelled"));
      else
        out[i] = std::unexpected(hung ? *hung : vectors.error());
    }
    return out;
  }
  bool served = false;
  for (std::size_t k = 0; k < live.size(); ++k) {
    const auto i = live[k];
    if (cancelled[i] || !exchanges[i]->Continue()) {
      out[i] = std::unexpected(Failure(499, "embedding cancelled during execution", "cancelled"));
      continue;
    }
    api::EmbeddingResult res;
    res.model = model;
    auto& prep = prepared[i];
    if (prep) res.matrix_charge = std::move(prep->matrix_charge);
    res.prompt_tokens = prep ? prep->prompt_tokens : 0;
    const auto [start, count] = slices[k];
    if (emb->token_rows()) res.row_width = dim;
    res.embeddings.reserve(count);
    for (std::size_t j = 0; j < count; ++j) {
      res.embeddings.push_back(std::move((*vectors)[start + j]));
    }
    out[i] = std::move(res);
    served = true;
  }
  if (served && ladder_ != nullptr) {
    ladder_->Served(m->name());
  }
  return out;
}

namespace {
struct TempDirRemover {
  explicit TempDirRemover(std::filesystem::path p) : path(std::move(p)) {}
  TempDirRemover(const TempDirRemover&) = delete;
  TempDirRemover& operator=(const TempDirRemover&) = delete;
  TempDirRemover(TempDirRemover&&) = delete;
  TempDirRemover& operator=(TempDirRemover&&) = delete;
  std::filesystem::path path;
  ~TempDirRemover() {
    std::error_code ec;
    if (!path.empty()) std::filesystem::remove_all(path, ec);
  }
};

// The refusal of an image request this node's model `m` cannot generate.
std::optional<api::Error> ImageRequestRefusal(const api::ImageGenerationRequest& request,
                                              Served* m) {
  if (m == nullptr) return Failure(404, "The model does not exist", "model_not_found", "model");
  if (m->llm()) {
    return Failure(400,
                   "The requested model is a text language model, not an image generation pipeline",
                   "invalid_model_type", "model");
  }
  // A composite pipeline (decision, speech, video, embedding) is no image
  // generation pipeline either.
  auto* img = dynamic_cast<Image*>(m);
  if (img == nullptr || img->is_video()) {
    return Failure(400, "The requested model is not an image generation pipeline",
                   "invalid_model_type", "model");
  }
  if (request.is_edit || !request.reference_images.empty() || request.mask_image.has_value()) {
    if (!img->supports_edits()) {
      return Failure(400, "image editing is not supported by this image generation pipeline",
                     "image_edit_unsupported", "image");
    }
    if (request.mask_image.has_value()) {
      return Failure(400, "mask inpainting is not supported by this image editing pipeline",
                     "unsupported_mask", "mask");
    }
    if (request.reference_images.empty()) {
      return Failure(400, "image is required for image edit", "invalid_image_request", "image");
    }
    if (request.reference_images.size() > 10) {
      return Failure(400, "at most 10 reference images are supported for image edit",
                     "invalid_image_request", "image");
    }
  }
  if (request.negative_prompt.has_value() && !request.negative_prompt->empty()) {
    return Failure(400,
                   "negative_prompt is not supported by this unguided image generation pipeline",
                   "unsupported_negative_prompt", "negative_prompt");
  }
  if (!std::isfinite(request.guidance_scale) || request.guidance_scale < 0.0f ||
      (request.has_guidance_scale &&
       (img->uses_preset_guidance() || request.guidance_scale != 1.0f))) {
    return Failure(
        400,
        img->uses_preset_guidance()
            ? "guidance_scale is not supported; this pipeline uses a preset guidance schedule"
            : "guidance_scale is not supported by this unguided image generation pipeline",
        "unsupported_guidance_scale", "guidance_scale");
  }
  return std::nullopt;
}
}  // namespace

std::expected<api::ImageGenerationResult, api::Error> NodeBackend::GenerateImages(
    const api::ImageGenerationRequest& request, api::Exchange& exchange) {
  const std::array requests{&request};
  const std::array exchanges{&exchange};
  auto out = GenerateImagesBatch(requests, exchanges);
  return std::move(out.front());
}

std::size_t NodeBackend::ImageBatchCapacity(std::string_view model) {
  auto* image = dynamic_cast<Image*>(server_.Find(model));
  return image != nullptr ? ImageWaveCapacity(*image) : 1;
}

std::size_t NodeBackend::ImageWaveCapacity(const Image& image) const {
  const auto own = std::max<std::size_t>(image.batch_capacity(), 1);
  const auto cap = server_.serving_options().diagnostic_image_batch;
  return cap == 0 ? own : std::min<std::size_t>(own, cap);
}

// Image requests to one model batch (rule 11, slice IMGB): every member's
// images (image i of an n-image request the single image of seed base + i,
// the SD WebUI convention) join waves of one output size and step count, as
// many as the pipeline takes in one batch (Image::batch_capacity) and its
// memory admits: a wave whose geometry is refused for room runs as two
// halves. Each wave's denoising steps run all its images at once, each with
// its own prompt, seed and output. A member refused alone is answered alone
// (its own 400; a bad member never fails its peers); one cancelled before or
// while its wave runs is answered 499 and the wave goes on while any member
// waits. The model swaps in once.
std::vector<std::expected<api::ImageGenerationResult, api::Error>> NodeBackend::GenerateImagesBatch(
    std::span<const api::ImageGenerationRequest* const> requests,
    std::span<api::Exchange* const> exchanges) {
  using Result = std::expected<api::ImageGenerationResult, api::Error>;
  std::vector<Result> out(requests.size(), std::unexpected(Failure(500, "not run")));
  server_.TouchActivity();
  if (requests.empty()) return out;
  Served* m = server_.Find(requests.front()->model);
  const std::size_t members = requests.size();
  std::vector<bool> live(members, false);
  for (std::size_t i = 0; i < members; ++i) {
    // A member naming another model is its own batch.
    if (requests[i]->model != requests.front()->model) {
      const std::array one{requests[i]};
      const std::array ex{exchanges[i]};
      out[i] = std::move(GenerateImagesBatch(one, ex).front());
      continue;
    }
    if (auto refused = ImageRequestRefusal(*requests[i], m)) {
      out[i] = std::unexpected(std::move(*refused));
    } else if (!exchanges[i]->Continue()) {
      out[i] =
          std::unexpected(Failure(499, "image generation cancelled before execution", "cancelled"));
    } else {
      live[i] = true;
    }
  }
  if (std::ranges::none_of(live, std::identity{})) return out;
  auto& image = static_cast<Image&>(*m);

  std::filesystem::path temp_dir = config_.storage.spill;
  if (temp_dir.empty()) {
    std::error_code ec;
    temp_dir = std::filesystem::temp_directory_path(ec);
    if (ec) {
      for (std::size_t i = 0; i < members; ++i) {
        if (live[i]) {
          out[i] =
              std::unexpected(Failure(500, "cannot locate temporary directory for image export"));
        }
      }
      return out;
    }
  }
  std::random_device rd;
  std::mt19937_64 gen(rd());
  const auto temp_base = std::format("llmp-image-{:016x}", gen());
  // One image of a member: its seed and its own output directory.
  struct Job {
    std::size_t member = 0;
    std::uint32_t index = 0;
    std::uint64_t seed = 0;
    std::filesystem::path output;
  };
  std::vector<Job> jobs;
  std::deque<TempDirRemover> removers;
  std::vector<std::uint64_t> base_seeds(members, 0);
  for (std::size_t i = 0; i < members; ++i) {
    if (!live[i]) continue;
    base_seeds[i] = requests[i]->seed.has_value() ? *requests[i]->seed : RandomSeed();
    const std::uint32_t count = std::max<std::uint32_t>(requests[i]->n, 1U);
    for (std::uint32_t index = 0; index < count; ++index) {
      auto output = temp_dir / std::format("{}-{}", temp_base, jobs.size());
      removers.emplace_back(output);
      jobs.push_back(
          {.member = i, .index = index, .seed = base_seeds[i] + index, .output = output});
    }
  }
  const auto& key_of = [&](const Job& job) {
    const auto& r = *requests[job.member];
    return std::array{r.adjusted_width, r.adjusted_height, r.num_inference_steps};
  };
  // Waves: the jobs still waiting of one size and step count, in order, at
  // most `capacity` of them.
  std::size_t capacity = ImageWaveCapacity(image);
  std::vector<bool> done(jobs.size(), false);
  // Without the measurement diagnostic's cap, a wave takes as many images as
  // its size's measured costs say win (ImageWavePolicy).
  const bool measured_waves = server_.serving_options().diagnostic_image_batch == 0;
  const auto is_edit_req = [](const auto& r) { return r.is_edit || !r.reference_images.empty(); };
  const auto wave_key = [&](const auto& r) {
    return ImageWavePolicy::Key{.model = std::string(m->name()),
                                .width = r.adjusted_width,
                                .height = r.adjusted_height,
                                .steps = r.num_inference_steps,
                                .is_edit = is_edit_req(r)};
  };
  const auto next_wave = [&]() {
    std::vector<std::size_t> wave;
    for (std::size_t j = 0; j < jobs.size(); ++j) {
      if (done[j] || !live[jobs[j].member]) continue;
      if (!wave.empty()) {
        const auto& first_req = *requests[jobs[wave.front()].member];
        const auto& cur_req = *requests[jobs[j].member];
        const bool first_edit = is_edit_req(first_req);
        const bool cur_edit = is_edit_req(cur_req);
        if (first_edit != cur_edit) continue;
        if (key_of(jobs[j]) != key_of(jobs[wave.front()])) continue;
        if (first_edit && jobs[j].member != jobs[wave.front()].member &&
            (cur_req.prompt != first_req.prompt ||
             cur_req.reference_images != first_req.reference_images)) {
          continue;
        }
        if (!first_edit && !image.supports_mixed_prompt_batch() &&
            jobs[j].member != jobs[wave.front()].member && cur_req.prompt != first_req.prompt) {
          continue;
        }
      }
      wave.push_back(j);
    }
    std::size_t take = std::min(wave.size(), capacity);
    if (!wave.empty() && measured_waves) {
      const auto& first = *requests[jobs[wave.front()].member];
      take = wave_policy_.Choose(wave_key(first), wave.size(), capacity);
    }
    wave.resize(take);
    return wave;
  };
  std::vector<bool> ran_any(members, false);
  // The prepared batch is abandoned unless its Finish completed.
  struct AbandonPreparedImage {
    explicit AbandonPreparedImage(Image& img) : image(img) {}
    AbandonPreparedImage(const AbandonPreparedImage&) = delete;
    AbandonPreparedImage& operator=(const AbandonPreparedImage&) = delete;
    AbandonPreparedImage(AbandonPreparedImage&&) = delete;
    AbandonPreparedImage& operator=(AbandonPreparedImage&&) = delete;
    Image& image;
    bool prepared = false;
    ~AbandonPreparedImage() {
      if (prepared) {
        [[maybe_unused]] const auto abandoned = image.Abandon();
      }
    }
  } abandon_image{image};
  // Prepares `wave` (outside the lease): its refusal for room halves the
  // waves; any other refusal of a several-image wave tries its images one
  // at a time, and a refused single image is its member's: 400 before any
  // of its images ran, 500 after (the pipeline's state, not the client's).
  const auto prepare = [&](std::vector<std::size_t>& wave) -> bool {
    while (!wave.empty()) {
      std::vector<ImageInput> inputs;
      inputs.reserve(wave.size());
      for (const auto j : wave) {
        const auto& r = *requests[jobs[j].member];
        inputs.push_back({.prompt = r.prompt,
                          .width = r.adjusted_width,
                          .height = r.adjusted_height,
                          .steps = r.num_inference_steps,
                          .seed = jobs[j].seed,
                          .reference_images = r.reference_images,
                          .output = jobs[j].output});
      }
      auto* engine = dynamic_cast<EngineImage*>(&image);
      if (engine != nullptr) engine->ClearCapacityRefusal();
      auto prepared = image.PrepareBatch(inputs);
      if (prepared) {
        abandon_image.prepared = true;
        return true;
      }
      if (wave.size() > 1) {
        // Room: every later wave halves. Anything else: this wave's first
        // image alone, to find whose it is (later waves keep the capacity).
        if (engine != nullptr && engine->capacity_refused()) capacity = (wave.size() + 1) / 2;
        wave.resize(std::min(wave.size(), engine != nullptr && engine->capacity_refused()
                                              ? capacity
                                              : std::size_t{1}));
        continue;
      }
      auto& member = jobs[wave.front()].member;
      out[member] = std::unexpected(Failure(ran_any[member] ? 500 : 400,
                                            "image request preparation failed: " + prepared.error(),
                                            "invalid_image_request"));
      live[member] = false;
      return false;
    }
    return false;
  };
  auto wave = next_wave();
  while (!wave.empty() && !prepare(wave)) wave = next_wave();
  if (wave.empty()) return out;

  std::uint64_t swap_bytes = 0;
  if (server_.resident() != m) {
    swap_bytes = m->weight_read_bytes();
    if (auto* resident = server_.resident(); resident != nullptr && resident->llm()) {
      swap_bytes += static_cast<Llm&>(*resident).state_snapshot_bytes();
    }
  }
  const auto prompt_work_of = [&](std::size_t i) {
    return std::max<std::uint32_t>(
        1U, static_cast<std::uint32_t>((requests[i]->prompt.size() / 4U) + 1U));
  };
  const auto step_scale_of = [&](std::size_t i) {
    return std::max<std::uint32_t>(
        1U, (requests[i]->adjusted_width * requests[i]->adjusted_height) / (256U * 256U));
  };
  // Each member is admitted with the batch's whole work: its images finish
  // with their wave, the waves one after another.
  std::uint64_t prompt_total = 0;
  std::uint64_t step_total = 0;
  for (const auto& job : jobs) {
    if (!live[job.member]) continue;
    prompt_total += prompt_work_of(job.member);
    step_total +=
        std::uint64_t{std::max<std::uint32_t>(1U, requests[job.member]->num_inference_steps)} *
        step_scale_of(job.member);
  }
  const auto clamp32 = [](std::uint64_t v) {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(v, UINT32_MAX));
  };
  for (std::size_t i = 0; i < members; ++i) {
    if (!live[i]) continue;
    if (!exchanges[i]->Admit({.prompt_tokens = clamp32(prompt_total),
                              .max_tokens = clamp32(step_total),
                              .swap_bytes = swap_bytes,
                              .floors = {}})) {
      out[i] =
          std::unexpected(Failure(499, "image generation cancelled at admission", "cancelled"));
      live[i] = false;
    }
  }
  const auto any_live = [&]() { return std::ranges::any_of(live, std::identity{}); };
  if (!any_live()) return out;
  if (server_.resident() != m) {
    for (std::size_t i = 0; i < members; ++i) {
      if (live[i] && !exchanges[i]->Next(Phase::kSwap, swap_bytes)) {
        out[i] = std::unexpected(
            Failure(499, "image generation cancelled before model swap", "cancelled"));
        live[i] = false;
      }
    }
    if (!any_live()) return out;
  }
  if (auto refused = ActivateFor(image, "the image model"); refused) {
    for (std::size_t i = 0; i < members; ++i)
      if (live[i]) out[i] = std::unexpected(*refused);
    return out;
  }
  for (std::size_t i = 0; i < members; ++i) {
    if (live[i] && !exchanges[i]->Continue()) {
      out[i] =
          std::unexpected(Failure(499, "image generation cancelled after model swap", "cancelled"));
      live[i] = false;
    }
  }

  std::vector<api::ImageGenerationResult> results(members);
  std::deque<MemoryCharge> charges(members);
  bool first_wave = true;
  while (any_live()) {
    if (!first_wave) {
      wave = next_wave();
      while (!wave.empty() && !prepare(wave)) wave = next_wave();
      if (wave.empty()) break;
    }
    first_wave = false;
    // The members this wave serves, each once.
    std::vector<std::size_t> in_wave;
    for (const auto j : wave)
      if (std::ranges::find(in_wave, jobs[j].member) == in_wave.end())
        in_wave.push_back(jobs[j].member);
    for (const auto i : in_wave) {
      const auto width = std::ranges::count_if(wave, [&](auto j) { return jobs[j].member == i; });
      exchanges[i]->ImageWave(static_cast<std::uint32_t>(results[i].b64_images.size()),
                              static_cast<std::uint32_t>(width));
    }
    const auto cancel = [&](std::size_t i) {
      out[i] =
          std::unexpected(Failure(499, "image generation cancelled during execution", "cancelled"));
      live[i] = false;
    };
    const auto wave_live = [&]() {
      return std::ranges::any_of(in_wave, [&](std::size_t i) { return live[i]; });
    };
    std::string step_sha;
    std::string pixels_sha;
    bool cancelled_in_flight = false;
    const auto wave_start = std::chrono::steady_clock::now();
    auto ran = server_.InRequest(image, [&]() -> Status {
      for (const auto i : in_wave)
        if (live[i] &&
            (!exchanges[i]->Next(Phase::kPrefill, prompt_work_of(i)) || !exchanges[i]->Continue()))
          cancel(i);
      if (!wave_live()) {
        cancelled_in_flight = true;
        return std::unexpected("cancelled");
      }
      if (auto r = image.FirstOutput(step_sha); !r) return r;
      return image.Finish(pixels_sha, [&]() -> bool {
        for (const auto i : in_wave)
          if (live[i] &&
              (!exchanges[i]->Next(Phase::kDecode, step_scale_of(i)) || !exchanges[i]->Continue()))
            cancel(i);
        if (!wave_live()) {
          cancelled_in_flight = true;
          return false;
        }
        return true;
      });
    });
    if (!ran) {
      if (server_.node().TakeHangCancelled()) {
        const auto recovered = RecoverFromHang(*m, std::format("{}'s request", m->name()));
        for (std::size_t i = 0; i < members; ++i)
          if (live[i]) out[i] = std::unexpected(recovered);
        return out;
      }
      // The stopped wave's generation ends here, so the next wave prepares
      // from an idle boundary.
      [[maybe_unused]] const auto abandoned = image.Abandon();
      abandon_image.prepared = false;
      // A several-image wave refused room while it ran: its images go again
      // in halves.
      auto* engine = dynamic_cast<EngineImage*>(&image);
      if (!cancelled_in_flight && wave.size() > 1 && engine != nullptr &&
          engine->capacity_refused()) {
        capacity = (wave.size() + 1) / 2;
        continue;
      }
      for (const auto j : wave) done[j] = true;
      if (cancelled_in_flight) continue;  // every member of the wave is answered 499
      for (const auto i : in_wave) {
        if (!live[i]) continue;
        out[i] = std::unexpected(Failure(500, "image generation failed: " + ran.error()));
        live[i] = false;
      }
      continue;
    }
    abandon_image.prepared = false;
    {
      // The wave's measured cost an image-step, for later waves of its size.
      const auto& first = *requests[jobs[wave.front()].member];
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - wave_start).count();
      const double steps = std::max<std::uint32_t>(first.num_inference_steps, 1U);
      wave_policy_.Record(wave_key(first), wave.size(),
                          seconds / (steps * static_cast<double>(wave.size())));
    }

    for (const auto j : wave) {
      done[j] = true;
      const auto& job = jobs[j];
      const auto i = job.member;
      if (!live[i]) continue;
      ran_any[i] = true;
      const auto& request = *requests[i];
      const std::uintmax_t expected_rgba_bytes =
          static_cast<std::uintmax_t>(request.adjusted_width) * request.adjusted_height * 4;
      const auto fail = [&](api::Error error) {
        out[i] = std::unexpected(std::move(error));
        live[i] = false;
      };
      const std::filesystem::path rgba_path = job.output / "image.rgba8";
      std::error_code ec;
      if (!std::filesystem::exists(rgba_path, ec) ||
          std::filesystem::file_size(rgba_path, ec) != expected_rgba_bytes) {
        fail(Failure(500, "image generation pipeline did not produce expected RGBA8 output",
                     "image_output_missing"));
        continue;
      }
      // The raw, decoded and encoded copies of this image (the member's
      // earlier images stay charged as their encoded text).
      const std::uint64_t image_host_bytes = static_cast<std::uint64_t>(expected_rgba_bytes) * 3;
      MemoryCharge working;
      if (!working.Add(*memory_, image_host_bytes)) {
        fail(api::MemoryRefusal(*memory_, image_host_bytes, "image output encoding"));
        continue;
      }
      std::vector<std::uint8_t> rgba_bytes;
      {
        std::ifstream file(rgba_path, std::ios::binary);
        rgba_bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
      }
      // Each image's output is its own: a stale file is never served again.
      std::filesystem::remove(rgba_path, ec);
      if (rgba_bytes.size() != expected_rgba_bytes) {
        fail(Failure(500, "failed to read complete RGBA8 image output", "image_output_truncated"));
        continue;
      }
      auto encoded_png = api::EncodeImageAsBase64Png(rgba_bytes, request.adjusted_width,
                                                     request.adjusted_height, 4);
      if (!encoded_png) {
        fail(encoded_png.error());
        continue;
      }
      const std::uint64_t resp_json_bytes = 256 + (encoded_png->size() * 2);
      if (!charges[i].Add(*memory_, resp_json_bytes)) {
        fail(api::MemoryRefusal(*memory_, charges[i].bytes() + resp_json_bytes, "image response"));
        continue;
      }
      results[i].b64_images.push_back(std::move(*encoded_png));
      results[i].seeds.push_back(job.seed);
    }
  }

  bool served = false;
  for (std::size_t i = 0; i < members; ++i) {
    if (!live[i]) continue;
    auto& res = results[i];
    const auto& request = *requests[i];
    res.created = static_cast<std::int64_t>(std::time(nullptr));
    res.width = request.adjusted_width;
    res.height = request.adjusted_height;
    res.seed = base_seeds[i];
    res.size_adjusted = request.size_adjusted;
    res.size_adjustment_log = request.size_adjustment_log;
    out[i] = std::move(res);
    served = true;
  }
  if (served && ladder_ != nullptr) {
    ladder_->Served(m->name());
  }
  server_.TouchActivity();
  return out;
}

std::expected<std::vector<std::uint8_t>, api::Error> NodeBackend::SynthesizeSpeech(
    const api::AudioSpeechRequest& request, api::Exchange& exchange) {
  const std::array requests{&request};
  const std::array exchanges{&exchange};
  auto out = SynthesizeSpeechBatch(requests, exchanges);
  return std::move(out.front());
}

std::size_t NodeBackend::SpeechBatchCapacity(std::string_view model) {
  auto* speech = dynamic_cast<EngineSpeech*>(server_.Find(model));
  return speech != nullptr && speech->serves() ? std::max<std::size_t>(speech->batch_capacity(), 1)
                                               : 1;
}

// One speech batch (rule 11: requests to one speech model batch), as a
// decision batch is: each member prepared alone (its refusal its own), each
// admitted with the batch's whole work, the model swapped in once, one
// EngineSpeech::Synthesize over the members still waiting (their frames
// generated together, then decoded together), each answered with its
// encoded audio; a member cancelled before the batch runs or while it runs
// is answered 499 (the batch goes on while any member waits).
std::vector<std::expected<std::vector<std::uint8_t>, api::Error>>
NodeBackend::SynthesizeSpeechBatch(std::span<const api::AudioSpeechRequest* const> requests,
                                   std::span<api::Exchange* const> exchanges) {
  using Result = std::expected<std::vector<std::uint8_t>, api::Error>;
  std::vector<Result> out(requests.size(), std::unexpected(Failure(500, "not run")));
  server_.TouchActivity();
  if (requests.empty()) return out;
  const auto& model = requests.front()->model;
  Served* m = server_.Find(model);
  if (m == nullptr) {
    for (auto& r : out)
      r = std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
    return out;
  }
  auto* speech = dynamic_cast<EngineSpeech*>(m);
  if (speech == nullptr) {
    for (auto& r : out)
      r = std::unexpected(
          Failure(400, std::format("model '{}' does not support speech synthesis", model),
                  "invalid_model_type", "model"));
    return out;
  }
  std::uint64_t swap_bytes = 0;
  if (server_.resident() != m) {
    swap_bytes = m->weight_read_bytes();
    if (auto* resident = server_.resident(); resident != nullptr && resident->llm())
      swap_bytes += static_cast<Llm&>(*resident).state_snapshot_bytes();
  }
  std::vector<std::optional<FrameInput>> prepared(requests.size());
  std::vector<std::size_t> live;
  std::uint64_t rows = 0;
  std::uint64_t frames = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (requests[i]->model != model) {
      out[i] = std::unexpected(Failure(500, "a speech batch spans two models"));
      continue;
    }
    // Voice cloning only from the model's own bound encoders (C7, rule 11):
    // without them a reference is refused, never stood in for.
    if (auto refused = RefuseCloning(*requests[i], model, &speech->voices())) {
      out[i] = std::unexpected(std::move(*refused));
      continue;
    }
    auto one = speech->Prepare(*requests[i], memory_.get());
    if (!one) {
      out[i] = std::unexpected(one.error());
      continue;
    }
    rows += one->tokens.size();
    frames = std::max<std::uint64_t>(frames, one->max_frames);
    prepared[i] = std::move(*one);
    live.push_back(i);
  }
  const auto bounded = [](std::uint64_t n) {
    return static_cast<std::uint32_t>(
        std::clamp<std::uint64_t>(n, 1, std::numeric_limits<std::uint32_t>::max()));
  };
  std::erase_if(live, [&](std::size_t i) {
    if (exchanges[i]->Admit({.prompt_tokens = bounded(rows),
                             .max_tokens = bounded(frames),
                             .swap_bytes = swap_bytes,
                             .floors = {}}))
      return false;
    out[i] = std::unexpected(Failure(499, "speech cancelled at admission", "cancelled"));
    return true;
  });
  const auto drop_cancelled = [&](std::string_view when) {
    std::erase_if(live, [&](std::size_t i) {
      if (exchanges[i]->Continue()) return false;
      out[i] = std::unexpected(Failure(499, std::format("speech cancelled {}", when), "cancelled"));
      return true;
    });
  };
  if (live.empty()) return out;
  if (server_.resident() != m) {
    for (const auto i : live) (void)exchanges[i]->Next(Phase::kSwap, swap_bytes);
    drop_cancelled("before model swap");
    if (live.empty()) return out;
  }
  if (auto refused = ActivateFor(*m, "the speech model"); refused) {
    for (const auto i : live) out[i] = std::unexpected(*refused);
    return out;
  }
  for (const auto i : live) (void)exchanges[i]->Next(Phase::kPrefill, bounded(rows));
  drop_cancelled("after model swap");
  if (live.empty()) return out;
  // Resolve cloned voices per request on the active model so a failing,
  // over-budget, or cancelled cloning request never fails healthy peers and
  // preserves its own HTTP status (400 / 413 / 499 / 500).
  std::optional<api::Error> resolve_hung;
  std::erase_if(live, [&](std::size_t i) {
    if (resolve_hung) {
      out[i] = std::unexpected(*resolve_hung);
      return true;
    }
    auto resolved = speech->ResolveVoice(
        *prepared[i], [exchange = exchanges[i]] { return exchange->Continue(); }, memory_.get());
    if (resolved) return false;
    if (server_.node().TakeHangCancelled()) {
      resolve_hung = RecoverFromHang(*m, std::format("{}'s voice resolution", m->name()));
      out[i] = std::unexpected(*resolve_hung);
      return true;
    }
    out[i] = std::unexpected(std::move(resolved.error()));
    return true;
  });
  if (resolve_hung) {
    for (const auto i : live) out[i] = std::unexpected(*resolve_hung);
    return out;
  }
  if (live.empty()) return out;
  std::vector<const FrameInput*> batch;
  for (const auto i : live) {
    auto& prep = prepared[i];
    if (!prep) continue;
    // A member its client left stops generating between frames.
    prep->go_on = [exchange = exchanges[i]] { return exchange->Continue(); };
    batch.push_back(&*prep);
  }
  const auto go_on = [&] {
    return std::ranges::any_of(live, [&](std::size_t i) { return exchanges[i]->Continue(); });
  };
  std::vector<std::expected<std::vector<float>, api::Error>> per_audio;
  if (speech->is_kokoro()) {
    per_audio = speech->SynthesizeKokoroBatch(batch, go_on, memory_.get());
    if (server_.node().TakeHangCancelled()) {
      const api::Error hung = RecoverFromHang(*m, std::format("{}'s request", m->name()));
      for (const auto i : live) out[i] = std::unexpected(hung);
      return out;
    }
  } else {
    auto audio = speech->Synthesize(batch, go_on, memory_.get());
    std::optional<std::vector<std::uint64_t>> last_reached;
    while (!audio && speech->frames_refused_bytes() > 0 && go_on()) {
      const auto& reached = speech->frames_reached();
      if (last_reached) {
        bool further = false;
        for (std::size_t k = 0; k < live.size(); ++k)
          if (exchanges[live[k]]->Continue() && k < reached.size() && k < last_reached->size() &&
              reached[k] > (*last_reached)[k])
            further = true;
        if (!further) {
          Say(log_, std::format("{}'s speech batch was refused again no further: no progress",
                                m->name()));
          break;
        }
      }
      last_reached = reached;
      const std::uint64_t step =
          std::max<std::uint64_t>(speech->frames_refused_bytes(), kExtentBytes);
      const std::uint64_t needed = std::max<std::uint64_t>(speech->frames_room_bytes(), step);
      const std::uint64_t relieved = server_.RelieveRefusedState(needed);
      Say(log_, std::format("{}'s speech batch was refused for room: {} of {} bytes relieved{}",
                            m->name(), relieved, needed, relieved < step ? "" : ", running again"));
      if (relieved < step) break;
      audio = speech->Synthesize(batch, go_on, memory_.get());
    }
    if (!audio) {
      std::optional<api::Error> hung;
      if (server_.node().TakeHangCancelled())
        hung = RecoverFromHang(*m, std::format("{}'s request", m->name()));
      const bool room = speech->frames_refused_bytes() > 0;
      for (const auto i : live) {
        if (hung) {
          out[i] = std::unexpected(*hung);
        } else if (!exchanges[i]->Continue()) {
          out[i] = std::unexpected(Failure(499, "speech cancelled during execution", "cancelled"));
        } else if (room) {
          out[i] = std::unexpected(Failure(
              503, "the speech batch was refused for room: " + audio.error(), "capacity_refused"));
        } else {
          out[i] = std::unexpected(Failure(500, audio.error(), "server_error"));
        }
      }
      return out;
    }
    per_audio.reserve(audio->size());
    for (auto& samples : *audio) per_audio.emplace_back(std::move(samples));
  }
  bool served = false;
  for (std::size_t k = 0; k < live.size(); ++k) {
    const auto i = live[k];
    if (!per_audio[k]) {
      out[i] = std::unexpected(std::move(per_audio[k].error()));
      continue;
    }
    if (!exchanges[i]->Continue()) {
      out[i] = std::unexpected(Failure(499, "speech cancelled during execution", "cancelled"));
      continue;
    }
    auto& samples = *per_audio[k];
    // The engine has already produced the waveform. Hold its capacity and
    // encoding workspace until the response owns the encoded bytes.
    const float speed = speech->is_kokoro() ? 1.F : requests[i]->speed;
    if (!std::ranges::all_of(samples, [](float x) { return std::isfinite(x); })) {
      out[i] = std::unexpected(
          Failure(500, "speech synthesis produced non-finite audio samples", "server_error"));
      continue;
    }
    const auto count = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(static_cast<double>(samples.size()) / speed)));
    const auto& format = requests[i]->response_format;
    const bool compressed = format != "pcm" && format != "wav";
    const auto rate = speech->sample_rate();
    // The bounded mux sink overlaps the right-sized result. A buffered
    // HTTP response later copies that result into its string body.
    const auto output = compressed ? chat::media::AudioOutputBound(count, rate) : (count * 2) + 44;
    const auto resampled = rate ? ((count * 48000) / rate) + 1 : 0;
    const auto workspace = compressed ? (8ULL << 20) + (resampled * sizeof(float)) : 0;
    const auto stretched_bytes = speed == 1.F ? 0 : count * sizeof(float);
    const std::uint64_t held =
        (samples.capacity() * sizeof(float)) + stretched_bytes + (2 * output) + workspace;
    MemoryCharge charge;
    if (!charge.Add(*memory_, held)) {
      out[i] = std::unexpected(api::MemoryRefusal(*memory_, held, "the speech waveform"));
      continue;
    }
    if (speed != 1.F) {
      auto stretched = api::StretchSpeech(samples, speech->sample_rate(), speed,
                                          [&] { return exchanges[i]->Continue(); });
      if (!stretched) {
        out[i] = std::unexpected(std::move(stretched.error()));
        continue;
      }
      samples = std::move(*stretched);
    }
    if (compressed) {
      auto encoded = chat::media::EncodeAudio(
          samples, rate, format, [&] { return exchanges[i]->Continue(); }, requests[i]->stream);
      if (!encoded) {
        if (encoded.error() == "speech encoding cancelled")
          out[i] = std::unexpected(Failure(499, encoded.error(), "cancelled"));
        else
          out[i] = std::unexpected(api::Error{.status = 500,
                                              .type = "server_error",
                                              .message = encoded.error(),
                                              .param = {},
                                              .code = "audio_encode_failed"});
      } else {
        out[i] = std::move(*encoded);
      }
    } else if (format == "pcm") {
      std::vector<std::uint8_t> pcm(samples.size() * 2);
      for (std::size_t s = 0; s < samples.size(); ++s) {
        const float x = std::clamp(samples[s], -1.0F, 1.0F);
        const auto v = static_cast<std::int16_t>(std::lrint(x * 32767.0F));
        const auto offset = 2 * s;
        pcm[offset] = static_cast<std::uint8_t>(static_cast<std::uint16_t>(v) & 0xFFU);
        pcm[offset + 1] = static_cast<std::uint8_t>(static_cast<std::uint16_t>(v) >> 8U);
      }
      out[i] = std::move(pcm);
    } else {
      out[i] = api::EncodeAudioSpeechWav(samples, speech->sample_rate());
    }
    std::vector<float>().swap(samples);
    if (out[i]) {
      served = true;
      charge.ReduceTo(out[i]->capacity() * (requests[i]->stream ? 1U : 2U));
      exchanges[i]->speech_charge = std::move(charge);
    }
  }
  if (served && ladder_ != nullptr) {
    ladder_->Served(m->name());
  }
  server_.TouchActivity();
  return out;
}

std::size_t NodeBackend::TranscriptionBatchCapacity(std::string_view model) {
  auto* speech = dynamic_cast<EngineSpeech*>(server_.Find(model));
  return speech != nullptr && speech->serves_transcription() ? components::kMaxSpatialOwners : 1;
}

std::vector<std::expected<api::AudioTranscriptionResult, api::Error>>
NodeBackend::TranscribeAudioBatch(std::span<const api::AudioTranscriptionRequest* const> requests,
                                  std::span<api::Exchange* const> exchanges) {
  std::vector<std::expected<api::AudioTranscriptionResult, api::Error>> out(
      requests.size(), std::unexpected(Failure(500, "transcription did not run", "server_error")));
  if (requests.empty()) return out;
  server_.TouchActivity();
  auto* model = server_.Find(requests.front()->model);
  auto* speech = dynamic_cast<EngineSpeech*>(model);
  if (speech != nullptr && speech->serves_transcription()) {
    std::uint64_t swap_bytes = 0;
    if (server_.resident() != model) {
      swap_bytes = model->weight_read_bytes();
      if (auto* resident = server_.resident(); resident != nullptr && resident->llm())
        swap_bytes += static_cast<Llm&>(*resident).state_snapshot_bytes();
    }
    std::vector<std::size_t> live;
    live.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
      if (exchanges[i]->Admit(
              {.prompt_tokens = 1, .max_tokens = 1, .swap_bytes = swap_bytes, .floors = {}})) {
        live.push_back(i);
      } else {
        out[i] = std::unexpected(Failure(499, "transcription cancelled at admission", "cancelled"));
      }
    }
    const auto drop_cancelled = [&](std::string_view when) {
      std::erase_if(live, [&](std::size_t i) {
        if (base::Pulse() && exchanges[i]->Continue()) return false;
        out[i] = std::unexpected(
            Failure(499, std::format("transcription cancelled {}", when), "cancelled"));
        return true;
      });
    };
    if (live.empty()) return out;
    if (server_.resident() != model) {
      for (const auto i : live) (void)exchanges[i]->Next(Phase::kSwap, swap_bytes);
      drop_cancelled("before model swap");
      if (live.empty()) return out;
    }
    if (auto refused = ActivateFor(*model, "the transcription model"); refused) {
      for (const auto i : live) out[i] = std::unexpected(*refused);
      return out;
    }
    for (const auto i : live) (void)exchanges[i]->Next(Phase::kPrefill, 1);
    drop_cancelled("after model swap");
    if (live.empty()) return out;

    std::vector<const api::AudioTranscriptionRequest*> batch_reqs;
    std::vector<std::function<bool()>> go_ons;
    batch_reqs.reserve(live.size());
    go_ons.reserve(live.size());
    for (const auto i : live) {
      batch_reqs.push_back(requests[i]);
      go_ons.emplace_back([ex = exchanges[i]] { return base::Pulse() && ex->Continue(); });
    }
    auto res = speech->TranscribeBatch(batch_reqs, go_ons, memory_.get(),
                                       [&](std::size_t r, std::string_view piece) {
                                         return exchanges[live[r]]->TranscriptDelta(piece);
                                       });
    std::optional<api::Error> hung;
    if (server_.node().TakeHangCancelled())
      hung = RecoverFromHang(*model, std::format("{}'s transcription request", model->name()));
    bool served = false;
    for (std::size_t k = 0; k < live.size(); ++k) {
      const std::size_t i = live[k];
      if (!res[k] && hung && exchanges[i]->Continue()) {
        out[i] = std::unexpected(*hung);
      } else {
        if (res[k].has_value()) served = true;
        out[i] = std::move(res[k]);
      }
    }
    if (served && ladder_ != nullptr) {
      ladder_->Served(model->name());
    }
    server_.TouchActivity();
    return out;
  }
  for (std::size_t i = 0; i < requests.size(); ++i)
    out[i] = TranscribeAudio(*requests[i], *exchanges[i]);
  return out;
}

std::expected<api::AudioTranscriptionResult, api::Error> NodeBackend::TranscribeAudio(
    const api::AudioTranscriptionRequest& request, api::Exchange& exchange) {
  server_.TouchActivity();
  auto* model = server_.Find(request.model);
  if (model == nullptr) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  if (auto* speech = dynamic_cast<EngineSpeech*>(model);
      speech != nullptr && speech->serves_transcription()) {
    const std::array<const api::AudioTranscriptionRequest*, 1> reqs{&request};
    const std::array<api::Exchange*, 1> exs{&exchange};
    return std::move(TranscribeAudioBatch(reqs, exs).front());
  }
  // An audio LLM (P4) transcribes as a chat completion: the clip, then the
  // instruction, in one user turn, its answer the transcript. The clip is
  // decoded, resampled and split as a chat clip is (the `llmp.audio`
  // report, in the result's `llmp`).
  const auto* vision = dynamic_cast<const VisionLlm*>(model);
  if (vision == nullptr || vision->audio() == nullptr)
    return std::unexpected(
        Failure(400, std::format("model '{}' does not support audio transcription", request.model),
                "invalid_model_type", "model"));
  if (request.audio == nullptr)
    return std::unexpected(Failure(400, "the audio file is missing", "invalid_media", "file"));
  // Counted within the memory free for its samples (mono and resampled
  // floats; D-102): a compressed clip is counted by decoding it.
  const auto used = memory_->used();
  const auto free_bytes = memory_->capacity() - std::min(used, memory_->capacity());
  constexpr auto kFrameBytes = 2 * sizeof(float);
  if (free_bytes < kFrameBytes && !chat::media::SniffAudio(*request.audio).empty())
    return std::unexpected(api::MemoryRefusal(*memory_, kFrameBytes, "decoded audio"));
  bool limited = false;
  // Stops with the server (not exchange.Continue(), which admits and may
  // ask a valid clip to yield before its turn).
  const std::function<bool()> cancelled = [] { return !base::Pulse(); };
  auto header =
      chat::InspectAudio(*request.audio, 0, free_bytes / kFrameBytes, &cancelled, &limited);
  if (limited)
    return std::unexpected(api::MemoryRefusal(*memory_, free_bytes + 1, "decoded audio"));
  if (!header) return std::unexpected(Failure(400, header.error(), "invalid_media", "file"));
  // The serial route (a backend whose cohort cannot take it); the
  // dispatcher's cohort runs the same chat turn (api::TranscriptionChat).
  TranscriptExchange transcript(exchange, request.stream);
  auto done = Complete(api::TranscriptionChat(request), transcript);
  if (!done) {
    api::Error error = done.error();
    // The turn's content is the route's uploaded file.
    if (error.param == "messages") error.param = "file";
    return std::unexpected(std::move(error));
  }
  api::AudioTranscriptionResult out;
  out.text = api::TranscriptText(transcript.text);
  out.language = request.language.value_or("");
  out.duration = static_cast<double>(header->frames) / static_cast<double>(header->rate);
  out.llmp = done->media_fit;
  return out;
}

std::expected<std::vector<std::byte>, api::Error> NodeBackend::GenerateVideo(
    const api::VideoJobRequest& request, api::Exchange& exchange) {
  server_.TouchActivity();
  Served* m = server_.Find(request.model);
  if (m == nullptr) {
    return std::unexpected(Failure(404, "The model does not exist", "model_not_found", "model"));
  }
  if (auto* staged_video = dynamic_cast<StagedVideo*>(m); staged_video != nullptr) {
    if (!std::isfinite(request.guidance_scale) || request.guidance_scale < 0.0f ||
        (request.guidance_scale != 1.0f && request.guidance_scale != 6.0f)) {
      return std::unexpected(
          Failure(400, "guidance_scale is not supported by this unguided video generation pipeline",
                  "unsupported_guidance_scale", "guidance_scale"));
    }
    if (request.adjusted_width == 0 || request.adjusted_height == 0 ||
        request.adjusted_width % 32U != 0 || request.adjusted_height % 32U != 0) {
      return std::unexpected(Failure(400, "video width and height must be positive multiples of 32",
                                     "invalid_size", "size"));
    }
    const std::uint32_t fps = request.fps ? request.fps : 24U;
    const std::uint64_t seed = request.seed.has_value() ? *request.seed : RandomSeed();

    std::uint64_t swap_bytes = 0;
    if (server_.resident() != m) {
      swap_bytes = m->weight_read_bytes();
      if (auto* resident = server_.resident(); resident != nullptr && resident->llm()) {
        swap_bytes += static_cast<Llm&>(*resident).state_snapshot_bytes();
      }
    }
    const auto prompt_work =
        std::max<std::uint32_t>(1U, static_cast<std::uint32_t>((request.prompt.size() / 4U) + 1U));
    const std::uint64_t video_pixels =
        std::uint64_t{request.adjusted_width} * std::uint64_t{request.adjusted_height} *
        std::uint64_t{std::max<std::uint32_t>(1U, request.num_frames)};
    const auto step_scale = static_cast<std::uint32_t>(
        std::clamp<std::uint64_t>(video_pixels / (256ULL * 256ULL), 1ULL, UINT32_MAX));
    const auto step_total = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        std::uint64_t{std::max<std::uint32_t>(1U, request.num_inference_steps)} * step_scale,
        UINT32_MAX));
    if (!exchange.Admit({.prompt_tokens = prompt_work,
                         .max_tokens = step_total,
                         .swap_bytes = swap_bytes,
                         .floors = {}})) {
      return std::unexpected(Failure(499, "video generation cancelled at admission", "cancelled"));
    }
    if (server_.resident() != m) {
      if (!exchange.Next(Phase::kSwap, swap_bytes)) {
        return std::unexpected(
            Failure(499, "video generation cancelled before model swap", "cancelled"));
      }
    }
    if (auto refused = ActivateFor(*staged_video, "the video model"); refused) {
      return std::unexpected(*refused);
    }
    if (!exchange.Continue()) {
      return std::unexpected(
          Failure(499, "video generation cancelled after model swap", "cancelled"));
    }

    std::span<const std::uint8_t> ref_image;
    if (request.image.has_value() && !request.image->empty()) {
      ref_image = std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t*>(request.image->data()), request.image->size());
    }
    VideoGenerationInput input{
        .prompt = request.prompt,
        .width = request.adjusted_width,
        .height = request.adjusted_height,
        .num_frames = request.num_frames,
        .fps = fps,
        .num_inference_steps = request.num_inference_steps,
        .seed = seed,
        .has_reference_image = !ref_image.empty(),
        .reference_image = ref_image,
        .keyframe_encode_seed = seed,
    };
    std::expected<VideoGenerationOutput, std::string> result =
        std::unexpected(std::string("video generation did not execute"));
    bool cancelled_in_flight = false;
    auto ran = server_.InRequest(*staged_video, [&]() -> Status {
      if (!exchange.Next(Phase::kPrefill, prompt_work) || !exchange.Continue()) {
        cancelled_in_flight = true;
        return std::unexpected("cancelled");
      }
      result = staged_video->Generate(input, [&]() -> bool {
        if (!exchange.Next(Phase::kDecode, step_scale) || !exchange.Continue()) {
          cancelled_in_flight = true;
          return false;
        }
        return true;
      });
      if (!result) return std::unexpected(result.error());
      return {};
    });
    if (!ran) {
      if (server_.node().TakeHangCancelled()) {
        return std::unexpected(RecoverFromHang(*m, std::format("{}'s video request", m->name())));
      }
      if (cancelled_in_flight) {
        return std::unexpected(
            Failure(499, "video generation cancelled during execution", "cancelled"));
      }
      if (ran.error().starts_with("400:")) {
        return std::unexpected(Failure(400, ran.error().substr(4), "invalid_video_request"));
      }
      return std::unexpected(Failure(500, "video generation failed: " + ran.error()));
    }
    if (ladder_ != nullptr) {
      ladder_->Served(m->name());
    }
    return std::move(result->mp4_bytes);
  }
  auto* video = dynamic_cast<Image*>(m);
  if (video == nullptr || !video->is_video()) {
    return std::unexpected(
        Failure(400, std::format("model '{}' does not support video generation", request.model),
                "invalid_model_type", "model"));
  }
  if (!std::isfinite(request.guidance_scale) || request.guidance_scale < 0.0f ||
      (request.guidance_scale != 1.0f && request.guidance_scale != 6.0f)) {
    return std::unexpected(Failure(
        400,
        video->uses_preset_guidance()
            ? "guidance_scale is not supported; this pipeline uses a preset guidance schedule"
            : "guidance_scale is not supported by this unguided video generation pipeline",
        "unsupported_guidance_scale", "guidance_scale"));
  }
  if (request.adjusted_width == 0 || request.adjusted_height == 0 ||
      request.adjusted_width % 32U != 0 || request.adjusted_height % 32U != 0) {
    return std::unexpected(Failure(400, "video width and height must be positive multiples of 32",
                                   "invalid_size", "size"));
  }
  if (request.num_frames == 0 || (request.num_frames - 1U) % 8U != 0) {
    return std::unexpected(Failure(400, "video num_frames must satisfy (num_frames - 1) % 8 == 0",
                                   "invalid_num_frames", "num_frames"));
  }
  const std::uint32_t fps = request.fps ? request.fps : 24U;
  const std::uint64_t seed = request.seed.has_value() ? *request.seed : RandomSeed();

  std::filesystem::path temp_dir = config_.storage.spill;
  if (temp_dir.empty()) {
    std::error_code ec;
    temp_dir = std::filesystem::temp_directory_path(ec);
    if (ec)
      return std::unexpected(Failure(500, "cannot locate temporary directory for video export"));
  }
  std::random_device rd;
  std::mt19937_64 gen(rd());
  const auto output_dir = temp_dir / std::format("llmp-video-{:016x}", gen());
  TempDirRemover remover{output_dir};

  struct AbandonPreparedVideo {
    explicit AbandonPreparedVideo(Image& v) : video(v) {}
    AbandonPreparedVideo(const AbandonPreparedVideo&) = delete;
    AbandonPreparedVideo& operator=(const AbandonPreparedVideo&) = delete;
    AbandonPreparedVideo(AbandonPreparedVideo&&) = delete;
    AbandonPreparedVideo& operator=(AbandonPreparedVideo&&) = delete;
    Image& video;
    bool prepared = false;
    ~AbandonPreparedVideo() {
      if (prepared) {
        [[maybe_unused]] const auto abandoned = video.Abandon();
      }
    }
  } abandon{*video};

  const bool explicit_steps = request.num_inference_steps_set || request.num_inference_steps != 30U;
  constexpr std::uint32_t kDefaultComponentVideoSteps = 8U;
  const std::uint32_t effective_steps =
      explicit_steps ? request.num_inference_steps : kDefaultComponentVideoSteps;
  ImageInput input{.prompt = request.prompt,
                   .width = request.adjusted_width,
                   .height = request.adjusted_height,
                   .steps = explicit_steps ? request.num_inference_steps : 0U,
                   .num_frames = request.num_frames,
                   .fps = fps,
                   .seed = seed,
                   .output = output_dir};
  if (request.image.has_value() && !request.image->empty()) {
    input.reference_images = std::span<const std::vector<std::uint8_t>>(&*request.image, 1);
  }
  if (auto prepared = video->PrepareRequest(input); !prepared) {
    return std::unexpected(Failure(400, "video request preparation failed: " + prepared.error(),
                                   "invalid_video_request"));
  }
  abandon.prepared = true;

  std::uint64_t swap_bytes = 0;
  if (server_.resident() != m) {
    swap_bytes = m->weight_read_bytes();
    if (auto* resident = server_.resident(); resident != nullptr && resident->llm()) {
      swap_bytes += static_cast<Llm&>(*resident).state_snapshot_bytes();
    }
  }
  const auto prompt_work =
      std::max<std::uint32_t>(1U, static_cast<std::uint32_t>((request.prompt.size() / 4U) + 1U));
  const std::uint64_t video_pixels = std::uint64_t{request.adjusted_width} *
                                     std::uint64_t{request.adjusted_height} *
                                     std::uint64_t{request.num_frames};
  const auto step_scale = static_cast<std::uint32_t>(
      std::clamp<std::uint64_t>(video_pixels / (256ULL * 256ULL), 1ULL, UINT32_MAX));
  const auto step_total = static_cast<std::uint32_t>(std::min<std::uint64_t>(
      std::uint64_t{std::max<std::uint32_t>(1U, effective_steps)} * step_scale, UINT32_MAX));
  if (!exchange.Admit({.prompt_tokens = prompt_work,
                       .max_tokens = step_total,
                       .swap_bytes = swap_bytes,
                       .floors = {}})) {
    return std::unexpected(Failure(499, "video generation cancelled at admission", "cancelled"));
  }
  if (server_.resident() != m) {
    if (!exchange.Next(Phase::kSwap, swap_bytes)) {
      return std::unexpected(
          Failure(499, "video generation cancelled before model swap", "cancelled"));
    }
  }
  if (auto refused = ActivateFor(*video, "the video model"); refused) {
    return std::unexpected(*refused);
  }
  if (!exchange.Continue()) {
    return std::unexpected(
        Failure(499, "video generation cancelled after model swap", "cancelled"));
  }

  std::string step_sha;
  std::string frames_sha;
  bool cancelled_in_flight = false;
  auto ran = server_.InRequest(*video, [&]() -> Status {
    if (!exchange.Next(Phase::kPrefill, prompt_work) || !exchange.Continue()) {
      cancelled_in_flight = true;
      return std::unexpected("cancelled");
    }
    if (auto r = video->FirstOutput(step_sha); !r) return r;
    return video->Finish(frames_sha, [&]() -> bool {
      if (!exchange.Next(Phase::kDecode, step_scale) || !exchange.Continue()) {
        cancelled_in_flight = true;
        return false;
      }
      return true;
    });
  });
  if (!ran) {
    if (server_.node().TakeHangCancelled()) {
      return std::unexpected(RecoverFromHang(*m, std::format("{}'s video request", m->name())));
    }
    [[maybe_unused]] const auto abandoned = video->Abandon();
    abandon.prepared = false;
    if (cancelled_in_flight) {
      return std::unexpected(
          Failure(499, "video generation cancelled during execution", "cancelled"));
    }
    return std::unexpected(Failure(500, "video generation failed: " + ran.error()));
  }
  abandon.prepared = false;

  const auto rgb_path = output_dir / "video.rgb8";
  std::uint64_t wh = 0;
  std::uint64_t pixels = 0;
  std::uint64_t expected_rgb = 0;
  std::uint64_t mp4_work = 0;
  if (__builtin_mul_overflow(std::uint64_t{request.adjusted_width},
                             std::uint64_t{request.adjusted_height}, &wh) ||
      __builtin_mul_overflow(wh, std::uint64_t{request.num_frames}, &pixels) ||
      __builtin_mul_overflow(pixels, std::uint64_t{3}, &expected_rgb) ||
      expected_rgb > std::numeric_limits<std::size_t>::max() ||
      expected_rgb > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
      __builtin_add_overflow(expected_rgb, (expected_rgb / 2U) + 65536U, &mp4_work)) {
    if (memory_ != nullptr) {
      return std::unexpected(api::MemoryRefusal(*memory_, std::numeric_limits<std::uint64_t>::max(),
                                                "generated video frame buffer"));
    }
    return std::unexpected(Failure(413, "generated video frame buffer size exceeds memory bounds",
                                   "request_too_large"));
  }
  MemoryCharge video_charge;
  if (memory_ != nullptr && !video_charge.Add(*memory_, mp4_work)) {
    return std::unexpected(api::MemoryRefusal(*memory_, mp4_work, "generated video frame buffer"));
  }
  std::ifstream in(rgb_path, std::ios::binary);
  if (!in) return std::unexpected(Failure(500, "cannot read generated video frame buffer"));
  std::vector<std::uint8_t> rgb8(static_cast<std::size_t>(expected_rgb));
  in.read(reinterpret_cast<char*>(rgb8.data()), static_cast<std::streamsize>(expected_rgb));
  if (std::cmp_not_equal(in.gcount(), expected_rgb)) {
    return std::unexpected(Failure(500, "generated video frame buffer is truncated"));
  }
  auto mp4 = chat::EncodeMp4Rgb8(rgb8, request.adjusted_width, request.adjusted_height,
                                 request.num_frames, fps);
  if (!mp4) {
    return std::unexpected(Failure(500, "MP4 encoding failed: " + mp4.error()));
  }
  if (ladder_ != nullptr) {
    ladder_->Served(m->name());
  }
  return std::move(*mp4);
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
                              "page-in {:.3f}, setup {:.3f}; {} graphs reclaimed for it; {}); "
                              "backing released {:.3f} s later",
                              parts.from.empty() ? "(nothing)" : parts.from, parts.to, parts.total,
                              parts.evict, parts.restore, parts.page_in, parts.setup,
                              parts.dropped_graphs, DescribeDisplacement(parts), parts.release));
      }
    }
    it = pending_swaps_.erase(it);
  }
}

void NodeBackend::ReportSwap(api::Exchange& exchange, Clock::time_point began) const {
  if (!swap_paging_.swap) return;  // its model was resident: nothing paged
  api::Paging paging = swap_paging_;
  paging.seconds = std::chrono::duration<double>(Clock::now() - began).count();
  exchange.Paged(paging);
}

void NodeBackend::AfterResponse() { CollectSwaps(); }

void NodeBackend::Maintain() {
  if (auto* pair = server_.pair_service()) pair->Poll();
  CollectSwaps();
  if (failure_.empty()) {
    // The request memory grown to what the I/O and parse threads wanted
    // (or a denial counted), or given back toward what is used.
    memory_->Settle();
    server_.Maintain();
  }
}

void NodeBackend::WhileIdle(const std::function<bool()>& arrived) {
  if (!failure_.empty()) return;
  if (server_.drafter_deferred()) server_.RunDeferredDrafter(arrived);
  if (server_.prewarm_deferred() && !server_.drafter_deferred()) {
    server_.RunDeferredPrewarm(arrived);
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

Llm::RoomReclaim NodeBackend::SerialRoom(const Llm& model) {
  return [this, &model](std::uint64_t bytes) {
    const std::uint64_t needed = std::max<std::uint64_t>(bytes, kExtentBytes);
    const std::uint64_t relieved = server_.RelieveRoom(needed, "a scoring batch's head rows");
    Say(log_, std::format("{}'s scoring batch asked for room: {} of {} bytes relieved",
                          model.name(), relieved, needed));
    return relieved;
  };
}

Status NodeBackend::InRequestRelieving(Llm& model, const std::function<Status()>& body,
                                       api::Exchange& exchange, bool& refused) {
  auto ran = server_.InRequest(model, body, &refused);
  while (!ran && refused && exchange.Continue()) {
    const std::uint64_t needed =
        std::max<std::uint64_t>(model.RefusedBytes(model.default_branch()), kExtentBytes);
    const std::uint64_t relieved = server_.RelieveRefusedState(needed);
    Say(log_,
        std::format("{}'s request lease was refused for room: {} of {} bytes relieved{}",
                    model.name(), relieved, needed, relieved < needed ? "" : ", opening again"));
    if (relieved < needed) break;
    ran = server_.InRequest(model, body, &refused);
  }
  return ran;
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
  swap_paging_ = {};
  if (config_.dev_pair.enabled) {
    if (!server_.pair_service() || !server_.pair_service()->ready())
      return pair::Unavailable().error;
    SwapParts paired;
    if (auto r = server_.Activate(m, paired); !r) return Failure(503, r.error());
    if (config_.dev_pair.backend != "rdma")
      return Failure(400, "paired phase execution provider unavailable", "unsupported");
    return std::nullopt;
  }
  if (server_.resident() == &m) {
    return std::nullopt;  // no swap: preserve the preceding activation's measurement
  }
  CollectSwaps();  // observation only: never wait for an earlier release tail
  if (!healthy()) return Failure(500, "the runtime is stopping after a swap release failure");
  (void)server_.node().TakeHangCancelled();  // asked after the work (D-102)
  SwapParts parts;
  auto activated = server_.Activate(m, parts);
  if (activated) {  // a completed swap (SwapParts' measurements, /metrics)
    ++swaps_;
    swap_seconds_.Observe(parts.total);
    swap_read_bytes_ += parts.read_bytes;
    swap_paging_ = {.restore_seconds = parts.restore,
                    .read_bytes = parts.read_bytes,
                    .written_bytes = parts.spilled_bytes,
                    .swap = true};
  }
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

double NodeBackend::KvCacheUsage(const Llm& model) const {
  const std::uint64_t capacity = std::uint64_t{model.slots()} * model.usable_context();
  if (capacity == 0) return 0.0;
  std::uint64_t held = 0;
  if (const auto lane = std::ranges::find(lanes_, &model, &Lane::model); lane != lanes_.end()) {
    for (const ChatWork* frame : lane->cohort) {
      if (frame != nullptr) held += model.StatePositions(frame->branch);
    }
  }
  if (serial_ == &model) held += model.StatePositions(model.default_branch());
  return std::min(1.0, static_cast<double>(held) / static_cast<double>(capacity));
}

std::map<std::string, std::uint64_t> NodeBackend::ResidentWeights() {
  std::map<std::string, std::uint64_t> bytes;
  for (const auto& row : server_.DescribeNode().models)
    if (row.active) bytes.emplace(row.alias, row.weight_resident_bytes);
  return bytes;
}

void NodeBackend::SampleMetrics(metrics::Metrics& metrics) {
  // The served LLMs never change after Start: registered in their order
  // the first time, then walked alongside them (no lookup per alias).
  std::size_t at = 0;
  auto& pipelines = metrics.node().active_pipelines;
  pipelines.clear();
  for (const auto& served : server_.models()) {
    if (!served->llm()) {
      if (served->residency().active) pipelines.push_back(served->name());
      continue;
    }
    const auto& l = static_cast<const Llm&>(*served);
    std::span<metrics::ModelSeries> all = metrics.models();
    metrics::ModelSeries* found = at < all.size() && all[at].alias == l.name() ? &all[at] : nullptr;
    if (found == nullptr) {
      metrics.Register(l.name());
      found = metrics.Find(l.name());
    }
    ++at;
    metrics::ModelSeries& series = *found;
    const Llm::Counts& counts = l.counts();
    series.prefix_cache_queries = counts.prefix_queries;
    series.prefix_cache_hits = counts.prefix_hits;
    // The turns' reused tokens and every prompt row run since: the
    // prompts' tokens, cache hits included, as vLLM counts them.
    series.prompt_tokens = counts.prefix_hits + counts.prompt_rows;
    series.generation_tokens = counts.generated_tokens;
    series.spec_decode_drafts = counts.drafts;
    series.spec_decode_draft_tokens = counts.drafted;
    series.spec_decode_accepted_tokens = counts.accepted;
    const Llm::SpillStats& spill = l.spill_stats();
    series.spills = spill.spills;
    series.spilled_bytes = spill.spilled_bytes;
    series.spill_seconds = spill.spill_seconds;
    series.restores = spill.restores;
    series.restored_bytes = spill.restored_bytes;
    series.restore_seconds = spill.restore_seconds;
    series.resident = served->residency().active;
    series.kv_cache_usage = series.resident ? std::optional<double>(KvCacheUsage(l)) : std::nullopt;
  }
  metrics::NodeSeries& node = metrics.node();
  node.swaps = swaps_;
  node.swap_seconds = swap_seconds_;
  node.swap_read_bytes = swap_read_bytes_;
  node.page_in_events = server_.page_in_events();
  // Every spill write retired whole, each counted once: the entry store's
  // and the slots' write-backs (a spill's or a swap's), all charged to the
  // spill write budget.
  node.spill_write_bytes = server_.spill_writes().written_bytes();
  node.budget_bytes = server_.budget();
  const auto charged = [&node](metrics::MemoryPart part) -> std::uint64_t& {
    return node.charged_bytes.at(static_cast<std::size_t>(part));
  };
  charged(metrics::MemoryPart::kFixed) = server_.fixed_bytes();
  charged(metrics::MemoryPart::kWorkspace) = server_.workspace_bytes();
  charged(metrics::MemoryPart::kPlanFloor) = server_.plan_floor_bytes();
  charged(metrics::MemoryPart::kRequest) = server_.node().request_charged();
  charged(metrics::MemoryPart::kToken) = server_.node().token_charged();
}

std::expected<std::string, api::Error> NodeBackend::Diagnose(
    std::string_view query, std::string_view body, std::span<const ModelPriority> priorities) {
  return DiagnoseScoped(query, body, priorities, {});
}

std::expected<std::string, api::Error> NodeBackend::DiagnoseScoped(
    std::string_view query, std::string_view body, std::span<const ModelPriority> priorities,
    std::string_view principal_scope) {
  std::vector<std::string> names;
  for (const auto& served : server_.models()) names.push_back(served->name());
  if (query == "status") return RenderStatus(server_.DescribeNode(), priorities);
  if (query == "evictions") return RenderReclaimLog(server_.reclaim_log(), names);
  if (WarmJobs::Handles(query)) return warm_.Answer(query, body, warm_node_, principal_scope);
  if (query == "unload") {
    auto doc = base::json::Parse(body);
    if (!doc || !doc->root().is_object()) {
      return std::unexpected(Failure(400, "the body must be a JSON object"));
    }
    const auto root = doc->root();
    for (std::size_t i = 0; i < root.size(); ++i) {
      if (root.key(i) != "model") {
        return std::unexpected(Failure(400, "unknown field in an unload request"));
      }
    }
    const auto model = root.find("model");
    if (!model || !model->is_string() || model->string().empty()) {
      return std::unexpected(Failure(400, "an unload names its \"model\""));
    }
    const std::string_view resolved = ResolveModelName(model->string());
    auto unloaded = server_.UnloadModel(resolved);
    if (!unloaded) {
      if (unloaded.error() == "model not found") {
        return std::unexpected(
            Failure(404, "The model does not exist", "model_not_found", "model"));
      }
      if (unloaded.error() == "busy") {
        return std::unexpected(Failure(409, "server is busy with active work", "busy"));
      }
      return std::unexpected(Failure(500, unloaded.error()));
    }
    std::string quoted_model;
    base::json::AppendQuoted(unloaded->evicted_model, quoted_model);
    std::string evicted_models = "[";
    for (std::size_t i = 0; i < unloaded->evicted_models.size(); ++i) {
      if (i != 0) evicted_models += ',';
      base::json::AppendQuoted(unloaded->evicted_models[i], evicted_models);
    }
    evicted_models += ']';
    return std::format(
        R"({{"evicted_model":{},"evicted_models":{},"spilled_bytes":{},"reclaimed_bytes":{},)"
        R"("released_backings":{}}})",
        quoted_model, evicted_models, unloaded->spilled_bytes, unloaded->reclaimed_bytes,
        unloaded->released_backings);
  }
  if (query != "what-if" && query != "memory")
    return std::unexpected(Failure(404, "no such route"));
  auto doc = base::json::Parse(body);
  if (!doc || !doc->root().is_object()) {
    return std::unexpected(Failure(400, "the body must be a JSON object"));
  }
  const auto root = doc->root();
  if (query == "memory") {
    // A residency policy (D-055's M_state): `[memory] retained_state_gib`
    // in force until the process ends; null, the configuration's again.
    if (root.size() != 1 || root.key(0) != "retained_state_gib") {
      return std::unexpected(Failure(400, "the body sets \"retained_state_gib\" alone"));
    }
    const auto value = root.member(0);
    std::optional<std::uint64_t> gib;
    if (!value.is_null()) {
      gib = value.uint64();
      // The configuration's bounds (config::NodeConfig, `[memory]`).
      constexpr std::uint64_t kMostGib = 1048576;
      if (!gib || *gib > kMostGib) {
        return std::unexpected(
            Failure(400, "\"retained_state_gib\" is an integer from 0 to 1048576, or null"));
      }
    }
    server_.SetRetainedStateGib(gib);
    return std::format(
        "{{\"retained_state_gib\":{},\"configured_retained_state_gib\":{},\"overridden\":{},"
        "\"cap_bytes\":{}}}\n",
        server_.retained_state_gib(), config_.memory.retained_state_gib.value,
        server_.retained_state_overridden() ? "true" : "false", server_.RetainedCap());
  }
  // The admission what-if: {"model": NAME} for its activation, with
  // "tokens": N for a new conversation's prompt on it once it runs.
  for (std::size_t i = 0; i < root.size(); ++i) {
    if (root.key(i) != "model" && root.key(i) != "tokens") {
      return std::unexpected(Failure(400, "unknown field in a what-if"));
    }
  }
  const auto model = root.find("model");
  if (!model || !model->is_string()) {
    return std::unexpected(Failure(400, "a what-if names its \"model\""));
  }
  Served* const m = server_.Find(ResolveModelName(model->string()));
  if (m == nullptr) return std::unexpected(Failure(404, "no such model"));
  if (const auto tokens = root.find("tokens"); tokens) {
    const auto count = tokens->uint64();
    if (!count || *count == 0) {
      return std::unexpected(Failure(400, "\"tokens\" is a positive integer"));
    }
    if (!m->llm()) return std::unexpected(Failure(400, "\"tokens\" applies to a language model"));
    auto& l = static_cast<Llm&>(*m);
    if (*count > l.context()) {
      return std::unexpected(Failure(400, "\"tokens\" exceeds the model's context"));
    }
    auto what_if = server_.WhatIfRequest(l, static_cast<std::size_t>(*count));
    if (!what_if) return std::unexpected(Failure(409, what_if.error()));
    return RenderRequestWhatIf(m->name(), *what_if, names);
  }
  auto what_if = server_.WhatIfActivation(*m);
  if (!what_if) return std::unexpected(Failure(500, what_if.error()));
  return RenderActivationWhatIf(m->name(), *what_if, names);
}

std::optional<std::chrono::milliseconds> NodeBackend::WarmDue() {
  if (!failure_.empty()) return std::nullopt;
  return warm_.Due(WarmJobs::Clock::now());
}

void NodeBackend::WarmStep() {
  if (!failure_.empty()) return;
  warm_.Step(warm_node_, WarmJobs::Clock::now());
}

void NodeBackend::WarmYielded() { warm_.Yielded(); }

std::optional<api::Error> NodeBackend::WarmOnNode::Refusal(std::string_view model) {
  // Never an implicit download (D-041): an alias the node does not serve,
  // still registering or whose artifact failed is refused as a request is.
  const std::string_view resolved = backend_.ResolveModelName(model);
  if (auto refusal = backend_.CheckRegistrationReady(resolved)) return refusal->error;
  if (backend_.config_.dev_pair.enabled)
    return Failure(400, "local warming unavailable for paired models", "unsupported");
  Served* const m = backend_.server_.Find(resolved);
  if (m == nullptr) return Failure(404, "no such model");
  if (m->weights().empty()) return Failure(400, "the model has no paged weights to warm");
  return std::nullopt;
}

std::expected<WarmStepReport, std::string> NodeBackend::WarmOnNode::Step(
    std::string_view model, std::uint64_t chunk_bytes) {
  NodeBackend& b = backend_;
  if (!b.healthy()) return std::unexpected("the runtime is stopping");
  const std::string_view resolved = b.ResolveModelName(model);
  Served* const m = b.server_.Find(resolved);
  if (m == nullptr) return std::unexpected("the model is no longer served");
  (void)b.server_.node().TakeHangCancelled();  // asked after the work (D-102)
  auto stepped = b.server_.Warm(*m, chunk_bytes);
  if (stepped) return stepped;
  if (b.server_.node().TakeHangCancelled()) {
    Say(b.log_, std::format("hang recovery: {}'s warm read hung and was cancelled; the warm job "
                            "fails and the service goes on",
                            resolved));
    if (!b.AwaitDrained()) {  // a read still in the drive: rung 3
      b.Fail(std::format("{}'s hung warm read did not drain after its cancellation", resolved));
    }
  }
  if (!b.server_.NodeHealthy()) b.Fail(std::format("warming {}: {}", resolved, stepped.error()));
  return stepped;
}

std::expected<bool, std::string> NodeBackend::WarmOnNode::WarmConversation(
    std::string_view model, std::string_view conversation_handle,
    std::string_view principal_scope) {
  NodeBackend& b = backend_;
  if (!b.healthy()) return std::unexpected("the runtime is stopping");
  const std::string_view resolved = b.ResolveModelName(model);
  Served* const m = b.server_.Find(resolved);
  if (m == nullptr) return std::unexpected("the model is no longer served");
  return b.server_.WarmConversation(*m, conversation_handle, principal_scope);
}

std::expected<api::ReleaseReport, std::string> NodeBackend::ReleaseWorkingSet(
    std::string_view reason) {
  if (!lanes_.empty()) return std::unexpected("busy");
  Llm::SharedCrossHistoryPool().ClearAll();
  return server_.ReleaseWorkingSet(reason);
}

}  // namespace llmp::runtime::service_detail
