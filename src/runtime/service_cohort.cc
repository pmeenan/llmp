// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "base/work_pulse.h"
#include "base/xxh3.h"
#include "runtime/pair_service.h"
#include "runtime/service_backend.h"
#include "runtime/turn_reuse.h"

namespace llmp::runtime::service_detail {
namespace {
// What a deferred request keeps with it in the queue (Start): its
// rendering, once rendered, and the calibrated unit time it has been held
// for other lanes' prompts (M6 P4e; AgeLanes adds to it while it is the
// held head).
struct ChatPrepared final : api::CooperativeBackend::Prepared {
  ChatPrepared() = default;
  ChatPrepared(ChatPrompt prompt, std::shared_ptr<api::LiteralOutput> output)
      : rendered(std::move(prompt)), literal(std::move(output)) {}
  std::optional<ChatPrompt> rendered;
  std::shared_ptr<api::LiteralOutput> literal;
  double held_seconds = 0;
};

template <typename WorkFrame>
scheduler::BatchCandidate MakeCohortCandidate(const WorkFrame& frame, std::uint64_t id,
                                              std::uint8_t stage_tag, std::uint64_t mem_bytes) {
  base::Xxh3 group_hasher;
  group_hasher.Update(frame.model.name());
  group_hasher.Update(std::as_bytes(std::span(&stage_tag, 1)));
  const std::uint8_t spec_flag = frame.model.speculative() ? 1U : 0U;
  group_hasher.Update(std::as_bytes(std::span(&spec_flag, 1)));
  const std::uint64_t comp_group = group_hasher.Finish64();

  return scheduler::BatchCandidate{
      .id = id,
      .admitted = frame.admitted,
      .compatibility_group = comp_group,
      .prefix_hash = frame.cached_prefix_hash,
      .prefix_tokens = frame.cached_prefix_tokens,
      .memory_bytes = std::max<std::uint64_t>(mem_bytes, 1ULL),
      .waited_seconds = frame.waited_seconds,
  };
}
}  // namespace

bool NodeBackend::Supports(const api::CooperativeBackend::Request& request) const {
  if (config_.dev_pair.enabled && config_.dev_pair.backend != "rdma") return false;
  // Literal prompt scoring uses a different phase and retains its
  // existing paired refusal in NodeBackend::Complete.
  if (config_.dev_pair.enabled && request.literal &&
      (request.literal->prompt_logprobs || (request.literal->echo && request.literal->logprobs)))
    return false;
  Served* model = server_.Find(request.options.model);
  return model != nullptr && model->llm() && Llm::supports_generation_waves();
}

std::expected<std::unique_ptr<api::CooperativeBackend::Work>, api::Error> NodeBackend::Start(
    const api::CooperativeBackend::Request& request, api::Exchange& exchange) {
  if (!Supports(request)) {
    return std::unique_ptr<api::CooperativeBackend::Work>{};
  }
  auto& model = static_cast<Llm&>(*server_.Find(request.options.model));
  // A model without a lane forms one beside the running lanes only as a
  // concurrent cohort (M6 P4b); otherwise it waits for their turn to end.
  if (FindLane(model) == nullptr && !lanes_.empty() && !Concurrent(model.name())) {
    return std::unique_ptr<api::CooperativeBackend::Work>{};
  }
  // Overlapped lanes (M6 P4e): another model's prompt admitted before this
  // request runs before it (scheduler::ChooseLanes, the oldest prompt
  // first), so this request is admitted (rendered, its lane formed) once
  // those prompts have run: admitted now, its host work would delay that
  // model's first tokens and bring its own no sooner. The wait is the
  // request's own (ChatPrepared::held_seconds, in calibrated unit time):
  // held for the starvation bound, it is admitted, its member aged by that
  // wait (D-102). With nowhere to keep that wait, it is not held.
  auto* kept = request.prepared != nullptr && *request.prepared != nullptr
                   ? static_cast<ChatPrepared*>(request.prepared->get())
                   : nullptr;
  const double held_wait = kept != nullptr ? kept->held_seconds : 0.0;
  if (request.prepared != nullptr && held_wait < starvation_bound_seconds_ &&
      OtherLanePromptWaits(model)) {
    if (kept == nullptr) *request.prepared = std::make_shared<ChatPrepared>();
    held_ = *request.prepared;
    return std::unique_ptr<api::CooperativeBackend::Work>{};
  }
  lane_ = LaneFor(model);
  // A lane that gets no member here goes again.
  struct Unclaimed {
    Unclaimed(NodeBackend& b, Lane& l) : backend(b), lane(l) {}
    Unclaimed(const Unclaimed&) = delete;
    Unclaimed& operator=(const Unclaimed&) = delete;
    Unclaimed(Unclaimed&&) = delete;
    Unclaimed& operator=(Unclaimed&&) = delete;
    ~Unclaimed() { backend.DropEmptyLane(lane); }
    NodeBackend& backend;
    Lane& lane;
  } unclaimed(*this, *lane_);
  const auto claimed =
      std::ranges::count_if(lane_->cohort, [](const ChatWork* frame) { return frame != nullptr; });
  // Let the previous session's members retire before admitting a new turn.
  if (auto* service = server_.pair_service();
      service && claimed &&
      (lane_->pair_session != service->session() || !model.generation_cohort_usable()))
    return std::unique_ptr<api::CooperativeBackend::Work>{};
  if (static_cast<std::size_t>(claimed) >= model.generation_wave_capacity() ||
      std::ranges::find(lane_->cohort, nullptr) == lane_->cohort.end()) {
    return std::unique_ptr<api::CooperativeBackend::Work>{};
  }
  // Members waiting for state capacity come first (FIFO): a new prompt
  // would compete for the capacity they wait for.
  if (!AdmissionOpen(Snapshot())) {
    return std::unique_ptr<api::CooperativeBackend::Work>{};
  }
  // A request already found no memory for a slot waits for a peer to
  // retire before it is looked at again (below).
  if (lane_->memory_wait.Blocked(static_cast<std::size_t>(claimed))) {
    return std::unique_ptr<api::CooperativeBackend::Work>{};
  }
  // A request that yielded its place continues from its generation so far
  // (ChatResume); one deferred after it was rendered, from that rendering
  // (ChatPrepared, only this backend's); any other is rendered now.
  const auto* resume = static_cast<const ChatResume*>(request.resume);
  const ChatPrepared* cached = kept != nullptr && kept->rendered ? kept : nullptr;
  std::shared_ptr<api::LiteralOutput> literal = resume != nullptr ? resume->literal : nullptr;
  std::expected<ChatPrompt, api::Error> rendered;
  if (resume != nullptr) {
    rendered = resume->rendered;
  } else if (cached != nullptr) {
    rendered = *cached->rendered;
    literal = cached->literal;
  } else if (request.literal != nullptr) {
    auto prepared =
        api::PrepareLiteralPrompt(*request.literal, model.tokenizer(), model.usable_context(),
                                  memory_->capacity(), memory_.get());
    if (!prepared) {
      return std::unexpected(prepared.error());
    }
    auto output =
        api::LiteralOutput::Create(*request.literal, *prepared, model.tokenizer(), *memory_);
    if (!output) {
      return std::unexpected(output.error());
    }
    literal = std::move(*output);
    auto held = api::PromptTokens::Hold(std::move(prepared->tokens), *memory_);
    if (!held) {
      return std::unexpected(held.error());
    }
    rendered = ChatPrompt{.token_storage = std::move(*held),
                          .stable_boundary = 0,
                          .prefix_boundary = 0,
                          .max_tokens = request.options.max_tokens.value_or(16),
                          .reasoning = false,
                          .may_reason = false,
                          .tools = nullptr,
                          .grammar = nullptr,
                          .output_charge = nullptr,
                          .validated_media = {}};
  } else {
    rendered = PrepareChat(model, request.options, exchange, *memory_,
                           config_.client.mid_conversation_system_policy);
  }
  if (!rendered) {
    return std::unexpected(rendered.error());
  }
  // Deferred from here on (no slot, no memory for one), it keeps its
  // rendering for its next Start.
  const auto defer = [&]() {
    if (resume == nullptr && cached == nullptr && request.prepared != nullptr) {
      if (kept != nullptr) {
        kept->rendered = *rendered;  // its held wait stays with it
        kept->literal = literal;
      } else {
        *request.prepared = std::make_shared<ChatPrepared>(*rendered, literal);
      }
    }
    return std::unique_ptr<api::CooperativeBackend::Work>{};
  };
  const std::vector<std::int32_t>& plain = resume != nullptr ? resume->history : rendered->tokens();
  // A vision LLM's images are compared as its history keys them.
  const auto* keyed_model = dynamic_cast<const VisionLlm*>(&model);
  const std::vector<std::int32_t> keyed = keyed_model != nullptr && !rendered->media_first.empty()
                                              ? KeyedPromptTokens(*keyed_model, *rendered, plain)
                                              : std::vector<std::int32_t>{};
  const std::vector<std::int32_t>& wanted = keyed.empty() ? plain : keyed;
  // Choose only an unclaimed model-owned branch. Prefix matching is a
  // reuse preference, never conversation identity or retention policy:
  // the branch whose state this prompt can actually reuse the most of
  // (Llm::ReusablePrefix: its live history continued, or a turn
  // checkpoint inside the common prefix); with none, the lowest-index
  // empty branch (independent of Clear() timestamps), then the least
  // recently used idle branch, so a new conversation does not discard
  // an idle one's state while an empty branch is free.
  std::size_t slot = lane_->cohort.size();
  std::size_t best = 0;
  bool best_empty = false;
  Clock::time_point best_used;
  for (std::size_t i = 0;
       i < std::min<std::size_t>(model.branches(), model.slots()) && i < lane_->cohort.size();
       ++i) {
    if (lane_->cohort[i] != nullptr) {
      continue;
    }
    auto branch = model.branch(i);
    if (!branch) {
      return std::unexpected(Failure(500, "the model's conversation branch is unavailable"));
    }
    if (resume != nullptr && resume->held_branch != nullptr && *branch != resume->held_branch) {
      continue;  // logical identity survives the swap; prefix matching is insufficient
    }
    if ((*branch)->HeldByContinuation() && (resume == nullptr || resume->held_branch != *branch)) {
      continue;
    }
    const std::size_t reusable = literal != nullptr ? 0 : model.ReusablePrefix(**branch, wanted);
    const bool empty = !(*branch)->HasRetainedState();
    const Clock::time_point used = model.LastUsed(**branch);
    const bool better = slot == lane_->cohort.size() || reusable > best ||
                        (reusable == best &&
                         ((empty && !best_empty) || (!empty && !best_empty && used < best_used)));
    if (better) {
      slot = i;
      best = reusable;
      best_empty = empty;
      best_used = used;
    }
  }
  if (slot == lane_->cohort.size()) {
    return defer();
  }
  auto branch = model.branch(slot);
  if (!branch) {
    return std::unexpected(Failure(500, "the model's conversation branch is unavailable"));
  }
  // Request slots follow memory (docs/runtime-serving.md#request-slots):
  // beside its peers, a request joins only where the budget holds its
  // prompt's state and what its peers' prompts have yet to take, free or
  // freed through the reclaim order (idle conversations spilled, stale
  // plans and graphs dropped). Otherwise it waits first in the queue until
  // a peer retires. A lone request always starts: the capacity policy
  // governs it as before.
  // Measured only once its model runs (its lane ready): a request for a
  // model still to be swapped in joins its peers as P4a's did.
  if (claimed != 0 && server_.LaneReady(model)) {
    // An estimate that failed is no estimate of nothing: the request is
    // refused, not admitted for room the budget may lack.
    auto needed = PromptStateToCome(model, **branch, rendered->tokens().size());
    for (const ChatWork* peer : lane_->cohort) {
      if (needed && peer != nullptr && !peer->terminal() &&
          (peer->stage == ChatWork::Stage::kPrompt || peer->stage == ChatWork::Stage::kMedia)) {
        auto more = PromptStateToCome(model, peer->branch, peer->rendered.tokens().size());
        needed = more ? std::expected<std::uint64_t, std::string>(*needed + *more) : more;
      }
    }
    if (!needed) {
      return std::unexpected(Failure(
          500, "the request's state could not be measured for a request slot: " + needed.error()));
    }
    if (*needed != 0 && !server_.RoomFor(*needed, "a request slot", *branch)) {
      lane_->memory_wait.NoRoom();
      Say(log_, std::format("{}'s request waits for memory for a request slot: {:.1f} MiB of "
                            "prompt state to come for {} tokens beside {} active requests",
                            model.name(), static_cast<double>(*needed) / (1U << 20U),
                            rendered->tokens().size(), claimed));
      return defer();
    }
  }
  Floors floors = model.floors();
  if (literal != nullptr && literal->score_prompt()) {
    floors.prefill = floors.decode;  // teacher forcing is one-row target work
  }
  const auto swap_bytes = SwapBytes(model);
  if (request.prepared != nullptr) request.prepared->reset();  // the frame owns it now
  auto frame =
      std::make_unique<ChatWork>(*this, model, **branch, slot, request.options, exchange,
                                 std::move(*rendered), floors, swap_bytes, std::move(literal));
  // Its lookup before any unit can change a branch's state (D-055: a
  // queued request pinned nothing), or a resumption's record from its one
  // admission; every later refusal drops it.
  frame->branch.SetPrediction(frame->rendered.PredictionTokens(), frame->rendered.tokens().size());
  AdmitRetention(*frame, resume, request.arrival);
  if (resume != nullptr) {
    // Its state rebuilt to the history it yielded at (restored, reused or
    // prefilled), then its generation continues from the anchor
    // (BeginChatGeneration's resume): nothing is chosen or sent again.
    frame->resume = !resume->generation.tokens.empty();
    frame->continued = true;
    frame->switch_restore = resume->held_branch != nullptr;
    frame->concurrent = resume->concurrent;
    frame->time_sliced = resume->time_sliced;
    frame->resume_tokens = resume->history;
    frame->generation = resume->generation;
    frame->options.sampling = resume->sampling;
    frame->options.seed = resume->seed;
    frame->output.Restore(resume->output);
    frame->reused = resume->reused;
    if (!frame->FundTokens(false)) {
      frame->retired = true;  // no session or native work borrowed it
      return std::unexpected(
          frame->error
              ? *frame->error
              : api::Error{
                    .status = 500, .message = "token funding failed", .param = {}, .code = {}});
    }
  }
  // A vision LLM's images: fitted on the host (its rows' storage charged),
  // encoded before its first prompt unit (EncodePendingMedia). Images are
  // fitted now; a video's frames by the media worker (slice P5b), the member
  // waiting in kMedia meanwhile, since its decode is linear in the stream.
  bool fitting = false;
  if (!frame->rendered.media_first.empty()) {
    const auto* vision = dynamic_cast<const VisionLlm*>(&model);
    if (vision == nullptr) {
      frame->retired = true;
      return std::unexpected(
          Failure(400, "this model takes no images", "unsupported_content_type", "messages"));
    }
    fitting = std::ranges::any_of(frame->rendered.validated_media, [](const auto& item) {
      return item.kind == chat::MediaKind::kVideo;
    });
    if (fitting) {
      if (auto refused = SubmitMedia(*frame, *vision)) {
        frame->retired = true;  // nothing was queued; no session or native work borrowed it
        return std::unexpected(std::move(*refused));
      }
      frame->stage = ChatWork::Stage::kMedia;
    } else {
      // Its decode stops when the request ends or the hang ladder stops CPU
      // work (each poll beats the driver's pulse, D-102).
      const std::function<bool()> cancelled = [&exchange] {
        return !base::Pulse() || !exchange.Continue();
      };
      if (auto refused = FitMedia(*vision, frame->rendered, frame->media_images, frame->media_rows,
                                  frame->media, frame->media_charge, cancelled)) {
        frame->retired = true;  // no session or native work borrowed it
        return std::unexpected(std::move(*refused));
      }
      frame->media_pending = true;
    }
  }
  if (!fitting) {
    if (auto failed = BeginWork(*frame)) {
      frame->retired = true;  // no session or native work retained a reference
      return std::unexpected(std::move(*failed));
    }
  }
  if (!exchange.Admit({.prompt_tokens = static_cast<std::uint32_t>(frame->rendered.tokens().size()),
                       .max_tokens = frame->rendered.max_tokens,
                       .swap_bytes = swap_bytes,
                       .floors = floors,
                       .continuation = frame->retention.handle})) {
    frame->Cancel();  // retired normally; no native unit has run
  }
  frame->admitted = ++admissions_;
  // Held in the queue for other lanes' prompts, it has waited that long:
  // it ages from there (NextCohortUnit within its lane, ChooseLanes across).
  frame->waited_seconds = held_wait;
  lane_->model = &model;
  lane_->cohort[slot] = frame.get();
  return std::unique_ptr<api::CooperativeBackend::Work>(std::move(frame));
}

std::string ExecutionReport(std::string_view media_fit, bool concurrent, bool time_sliced) {
  // "concurrent" only when it ran beside another lane (the off-by-default
  // overlapped lanes arm, M6 P4c): the default response stays as P4b2 left it.
  return std::format(R"({}{}"execution":{{{}"time_sliced":{}}})", media_fit,
                     media_fit.empty() ? "" : ",", concurrent ? R"("concurrent":true,)" : "",
                     time_sliced);
}

NodeBackend::Lane* NodeBackend::FindLane(const Llm& model) {
  const auto at = std::ranges::find(lanes_, &model, &Lane::model);
  return at == lanes_.end() ? nullptr : &*at;
}

void NodeBackend::DropEmptyLane(Lane& lane) {
  if (std::ranges::any_of(lane.cohort, [](const ChatWork* frame) { return frame != nullptr; }))
    return;
  server_.EndLane(*lane.model);
  if (lane_ == &lane) lane_ = nullptr;
  if (last_lane_ == &lane) last_lane_ = nullptr;
  std::erase_if(split_, [&](const auto& entry) { return entry.first == &lane; });
  std::erase(overlap_, &lane);
  std::erase(left_out_, &lane);
  lanes_.remove_if([&](const Lane& other) { return &other == &lane; });
}

bool NodeBackend::OtherLanePromptWaits(const Llm& model) const {
  return std::ranges::any_of(lanes_, [&](const Lane& lane) {
    return lane.model != &model && std::ranges::any_of(lane.cohort, [](const ChatWork* frame) {
             return frame != nullptr && frame->stage == ChatWork::Stage::kPrompt &&
                    frame->wait == CapacityWait::kNone && !frame->terminal();
           });
  });
}

NodeBackend::Lane* NodeBackend::LaneFor(Llm& model) {
  if (Lane* lane = FindLane(model); lane != nullptr) return lane;
  lanes_.push_back(Lane{.model = &model});
  if (auto* service = server_.pair_service()) lanes_.back().pair_session = service->session();
  server_.BeginLane(model);
  return &lanes_.back();
}

bool NodeBackend::Concurrent(std::string_view model) const {
  if (config_.dev_pair.enabled || !server_.overlapped_lanes()) return false;
  const auto& models = server_.models();
  const auto found =
      std::ranges::find_if(models, [&](const auto& m) { return m->name() == model; });
  if (found == models.end() || !(*found)->llm() || !(*found)->residency().active) return false;
  return std::ranges::all_of(lanes_,
                             [](const Lane& lane) { return lane.model->residency().active; });
}

std::expected<void, std::string> NodeBackend::SplitLanes(
    std::span<api::CooperativeBackend::Work* const> work) {
  for (auto& [lane, members] : split_) members.clear();
  for (auto* base : work) {
    if (base == nullptr) return std::unexpected("the chat cohort has a null owner");
    const auto& frame = static_cast<const ChatWork&>(*base);
    if (&frame.owner != this) return std::unexpected("the chat cohort has a foreign owner");
    Lane* lane = FindLane(frame.model);
    if (lane == nullptr) return std::unexpected("a chat owner has no lane");
    auto at = std::ranges::find(split_, lane, &decltype(split_)::value_type::first);
    if (at == split_.end()) {
      split_.emplace_back(lane, std::vector<api::CooperativeBackend::Work*>{});
      at = std::prev(split_.end());
    }
    at->second.push_back(base);
  }
  // Only lanes with members in this unit, in lanes_' order (the rotation's).
  std::erase_if(split_, [](const auto& entry) { return entry.second.empty(); });
  std::ranges::sort(split_, [this](const auto& a, const auto& b) {
    const auto index = [this](const Lane* lane) {
      return std::ranges::distance(
          lanes_.begin(), std::ranges::find_if(lanes_, [&](const Lane& l) { return &l == lane; }));
    };
    return index(a.first) < index(b.first);
  });
  if (split_.empty())
    return std::unexpected("the chat cohort has no active model or exceeds its bound");
  return {};
}

NodeBackend::Selection NodeBackend::TakeSelection() {
  Selection taken{.prompt = std::exchange(selected_prompt_, nullptr),
                  .prefill = std::exchange(selected_prefill_, {}),
                  .prefill_count = std::exchange(selected_prefill_count_, 0),
                  .decode = std::exchange(selected_decode_, {}),
                  .output = std::exchange(selected_output_, {}),
                  .swap = std::exchange(selected_swap_, false),
                  .media_wait = std::exchange(selected_media_wait_, false)};
  return taken;
}

void NodeBackend::PutSelection(Selection&& selection) {
  selected_prompt_ = selection.prompt;
  selected_prefill_ = selection.prefill;
  selected_prefill_count_ = selection.prefill_count;
  selected_decode_ = std::move(selection.decode);
  selected_output_ = std::move(selection.output);
  selected_swap_ = selection.swap;
  selected_media_wait_ = selection.media_wait;
  selection = {};
}

// Concurrent cohorts (M6 P4b): every lane's members come in `work`, and
// scheduler::ChooseLanes picks the lanes whose units run (M6 P4e: a swap,
// then a lane past the starvation bound, then one prefill alone, the lane
// whose oldest prompt was admitted first, then every decoding lane). Two or
// more decoding lanes (a decode step or output) overlap (M6 P4c:
// AdvanceOverlapped). The rotation (from the lane after the one that ran
// last) breaks ties; a lane whose members all wait for their readers, or
// only for a media fit, goes on only when no other lane has work.
std::expected<api::CooperativeBackend::Unit, std::string> NodeBackend::NextUnit(
    std::span<api::CooperativeBackend::Work* const> work) {
  for (Lane* held : std::exchange(overlap_, {})) held->selected = {};
  left_out_.clear();
  unit_aged_seconds_ = 0;
  unit_swap_ = false;
  if (auto split = SplitLanes(work); !split) return std::unexpected(split.error());
  if (split_.size() == 1) {
    lane_ = split_.front().first;
    auto unit = LaneUnit(split_.front().second);
    if (unit) unit_swap_ = unit->phase == Phase::kSwap;
    return unit;
  }
  std::size_t start = 0;
  for (std::size_t i = 0; i < split_.size(); ++i)
    if (split_[i].first == last_lane_) start = i + 1;
  // Each lane's unit, its selection held in the lane.
  std::vector<api::CooperativeBackend::Unit> units;
  units.reserve(split_.size());
  for (auto& [lane, members] : split_) {
    lane_ = lane;
    auto unit = LaneUnit(members);
    if (!unit) {
      for (auto& [held, unused] : split_) held->selected = {};
      return unit;
    }
    lane->selected = TakeSelection();
    units.push_back(*unit);
  }
  // The lanes whose units run (scheduler::ChooseLanes, M6 P4e): a swap,
  // then a lane past the starvation bound (its calibrated wait), then the
  // prompts (output first, the lane whose oldest prompt was admitted first,
  // alone), then every decoding lane, overlapped.
  std::vector<scheduler::LaneUnit> kinds;
  for (std::size_t i = 0; i < split_.size(); ++i) {
    const Selection& selected = split_[i].first->selected;
    const bool prefill = units[i].phase == Phase::kPrefill;
    // Its oldest member still waiting for a prompt unit (a prefill's), and
    // its runnable members' longest wait (a prompt, or a generation whose
    // client reads: the members its schedule chooses among).
    std::uint64_t admitted = std::numeric_limits<std::uint64_t>::max();
    double waited = 0;
    for (const auto* base : split_[i].second) {
      const auto& frame = static_cast<const ChatWork&>(*base);
      if (frame.wait != CapacityWait::kNone || frame.terminal()) continue;
      const bool prompt = frame.stage == ChatWork::Stage::kPrompt;
      if (prompt && prefill) admitted = std::min(admitted, frame.admitted);
      if (prompt || (frame.stage == ChatWork::Stage::kGeneration && !frame.exchange.Paused()))
        waited = std::max(waited, frame.waited_seconds);
    }
    kinds.push_back({.waits = selected.media_wait || units[i].phase == Phase::kPaused,
                     .media = selected.media_wait,
                     .swap = selected.swap,
                     .prefill = prefill,
                     .output = !selected.swap && selected.prompt == nullptr &&
                               selected.decode.empty() && !selected.output.empty(),
                     .expected_seconds = units[i].expected_seconds,
                     .admitted = admitted,
                     .waited_seconds = waited});
  }
  const scheduler::LaneChoice choice =
      scheduler::ChooseLanes(kinds, start, starvation_bound_seconds_);
  for (std::size_t i = 0; i < split_.size(); ++i) {
    if (std::ranges::find(choice.lanes, i) != choice.lanes.end()) continue;
    split_[i].first->selected = {};
    if (!kinds[i].waits) left_out_.push_back(split_[i].first);
  }
  if (choice.overlapped) {
    // A decode unit (only decoding lanes overlap), its expected time their
    // sum's (a bound: overlapped, they take no longer).
    api::CooperativeBackend::Unit combined{
        .phase = Phase::kDecode, .expected_seconds = 0, .advances_request = false};
    for (const std::size_t i : choice.lanes) {
      overlap_.push_back(split_[i].first);
      split_[i].first->expected_seconds = units[i].expected_seconds;
      combined.expected_seconds += units[i].expected_seconds;
      combined.advances_request = combined.advances_request || units[i].advances_request;
    }
    // The slowest step outermost: the others' units run, and go on, while
    // it is in flight.
    std::ranges::stable_sort(overlap_, std::ranges::greater{}, &Lane::expected_seconds);
    lane_ = overlap_.front();
    return combined;
  }
  const std::size_t i = choice.lanes.front();
  lane_ = split_[i].first;
  PutSelection(std::move(lane_->selected));
  unit_swap_ = units[i].phase == Phase::kSwap;
  return units[i];
}

void NodeBackend::AgeLanes(double seconds) {
  // The cohort's accounting (AdvanceLane): a unit that ran device work ages
  // the others by the longer of its measured time (here the whole unit's,
  // every lane's part) and its calibrated time; one that ran none (output,
  // a reuse, a media wait) ages no one. A lane's activation ages the lanes
  // left out by its measured time; its own members wait on (it is not the
  // work they wait for).
  const double waited =
      unit_aged_seconds_ > 0 || unit_swap_ ? std::max(seconds, unit_aged_seconds_) : 0.0;
  if (waited > 0) {
    // Each member of a lane left out waits as it would for a peer's unit in
    // its own cohort, so the bound holds per request across lanes (D-102);
    // its lane's next unit ages and resets them as its schedule runs them.
    for (const Lane* lane : left_out_) {
      for (ChatWork* member : lane->cohort) {
        if (member == nullptr || member->terminal()) continue;
        if (member->stage == ChatWork::Stage::kPrompt ||
            member->stage == ChatWork::Stage::kGeneration)
          member->waited_seconds += waited;
      }
    }
    if (const auto held = held_.lock(); held != nullptr)
      static_cast<ChatPrepared&>(*held).held_seconds += waited;
  }
  left_out_.clear();
  held_.reset();
}

double NodeBackend::WaitedSeconds(const api::CooperativeBackend::Work& work) {
  return static_cast<const ChatWork&>(work).waited_seconds;
}

double NodeBackend::HeldSeconds(
    const std::shared_ptr<api::CooperativeBackend::Prepared>& prepared) {
  return prepared != nullptr ? static_cast<const ChatPrepared&>(*prepared).held_seconds : 0.0;
}

std::expected<void, std::string> NodeBackend::Advance(
    std::span<api::CooperativeBackend::Work* const> work) {
  server_.TouchActivity();
  if (auto split = SplitLanes(work); !split) return split;
  if (!overlap_.empty()) {
    for (Lane* lane : overlap_) {
      if (std::ranges::find(split_, lane, &decltype(split_)::value_type::first) == split_.end())
        return std::unexpected("advancing overlapped lanes without their members");
    }
    // Each lane's host times hold the others' work while they overlap: no
    // calibration sample comes from them (Llm::HoldSamples).
    const auto began = Clock::now();
    for (Lane* lane : overlap_) lane->model->HoldSamples(true);
    auto advanced = AdvanceOverlapped(0);
    for (Lane* lane : overlap_) lane->model->HoldSamples(false);
    // The rotation goes on after the last of them in lane order.
    for (const auto& entry : split_)
      if (std::ranges::find(overlap_, entry.first) != overlap_.end()) last_lane_ = entry.first;
    AgeLanes(std::chrono::duration<double>(Clock::now() - began).count());
    for (Lane* held : std::exchange(overlap_, {})) held->selected = {};
    return advanced;
  }
  const auto at = std::ranges::find(split_, lane_, &decltype(split_)::value_type::first);
  if (lane_ == nullptr || at == split_.end())
    return std::unexpected("advancing chat without its declared lane");
  const auto began = Clock::now();
  auto advanced = AdvanceOne(*lane_);
  AgeLanes(std::chrono::duration<double>(Clock::now() - began).count());
  return advanced;
}

std::expected<void, std::string> NodeBackend::AdvanceOverlapped(std::size_t i) {
  Lane& lane = *overlap_[i];
  PutSelection(std::move(lane.selected));
  if (i + 1 == overlap_.size()) return AdvanceOne(lane);
  std::optional<std::expected<void, std::string>> rest;
  std::expected<void, std::string> own;
  {
    // Once this lane's step is queued (on the driver, inside the node's step
    // and before its wait), the next lanes' units begin beside it. Their
    // selections and the running model are this lane's again after them.
    bool beside_outer = false;
    const engine::PagedNode::ScopedStepOverlap beside(
        server_.node(), [this, i, &lane, &rest, &beside_outer] {
          Selection held = TakeSelection();
          const engine::PagedNode& node = server_.node();
          // A nested unit counts, and its members and this lane's report that
          // they ran concurrently, only when it queued a step while this lane's
          // was still on the device (PagedNode::concurrent_steps).
          const auto nested = [&] {
            const std::uint64_t before = node.concurrent_steps();
            rest = AdvanceOverlapped(i + 1);
            if (node.concurrent_steps() == before) return;
            ++overlapped_units_;
            MarkBeside(i + 1, overlap_.size());
            beside_outer = true;
          };
          nested();
          // This lane's step still in flight: the lanes beside it go on with
          // their next device units, not held to its pace.
          while (*rest && !server_.node().OverlappedStepDone() && ReselectBeside(i + 1)) nested();
          lane_ = &lane;
          PutSelection(std::move(held));
          if (auto back = server_.RunLane(*lane.model); !back && *rest)
            rest = std::unexpected(back.error());
        });
    own = AdvanceOne(lane);
    // This lane's members in its unit ran beside the nested ones.
    if (beside_outer) MarkBeside(i, i + 1);
  }
  // A lane that failed launches nothing more against the node; a unit its
  // hook already ran is settled (it ran to its end inside the hook).
  if (!own) return own;
  if (!rest) rest = AdvanceOverlapped(i + 1);  // this lane queued no step
  return *rest;
}

void NodeBackend::MarkBeside(std::size_t from, std::size_t to) {
  for (std::size_t k = from; k < to; ++k) {
    const auto at = std::ranges::find(split_, overlap_[k], &decltype(split_)::value_type::first);
    if (at == split_.end()) continue;
    for (auto* base : at->second) {
      auto& frame = static_cast<ChatWork&>(*base);
      if (frame.in_unit) frame.ran_beside = true;
    }
  }
}

bool NodeBackend::ReselectBeside(std::size_t i) {
  const auto drop = [this, i](std::size_t end) {
    for (std::size_t k = i; k < end; ++k) overlap_[k]->selected = {};
    (void)TakeSelection();
    return false;
  };
  for (std::size_t k = i; k < overlap_.size(); ++k) {
    Lane& lane = *overlap_[k];
    const auto at = std::ranges::find(split_, &lane, &decltype(split_)::value_type::first);
    if (at == split_.end()) return drop(k);
    lane_ = &lane;
    const auto unit = LaneUnit(at->second);
    // Decode steps only, as ChooseLanes overlaps them (a prefill runs alone).
    const bool device = unit && unit->phase == Phase::kDecode && !selected_swap_ &&
                        !selected_media_wait_ && selected_prompt_ == nullptr &&
                        !selected_decode_.empty();
    if (!device) return drop(k);
    lane.selected = TakeSelection();
  }
  return true;
}

std::expected<void, std::string> NodeBackend::AdvanceOne(Lane& lane) {
  lane_ = &lane;
  const auto at = std::ranges::find(split_, lane_, &decltype(split_)::value_type::first);
  if (at == split_.end()) return std::unexpected("advancing chat without its declared lane");
  last_lane_ = lane_;
  const auto began = Clock::now();  // the unit's wall time (M6 S2): no device wait
  const bool swap = selected_swap_;
  const bool device = !selected_swap_ && (selected_prompt_ != nullptr || !selected_decode_.empty());
  for (auto* base : at->second) {
    auto& frame = static_cast<ChatWork&>(*base);
    frame.paged_before = frame.branch.paged();
    frame.in_unit = false;
  }
  if (device) {
    for (ChatWork* frame : std::span(selected_prefill_).first(selected_prefill_count_))
      frame->in_unit = true;
    for (ChatWork* frame : selected_decode_) frame->in_unit = true;
  }
  // Another lane ran last: its model hands over at this completed unit,
  // without an activation when this lane's request is open (Server::RunLane).
  if (device && PairLost()) return {};
  if (device && server_.resident() != lane_->model) {
    if (auto ran = server_.RunLane(*lane_->model); !ran) {
      Fail(std::format("switching to {}'s lane: {}", lane_->model->name(), ran.error()));
      return ran;
    }
  }
  // `at` stays valid: a lane run beside this one (AdvanceOverlapped) only
  // reads split_.
  auto advanced = AdvanceLane(at->second);
  if (device && PairLost()) return {};
  const auto ended = Clock::now();
  if (advanced) AccountUnit(at->second, swap, std::chrono::duration<double>(ended - began).count());
  return advanced;
}

void NodeBackend::AccountUnit(std::span<api::CooperativeBackend::Work* const> members, bool swap,
                              double seconds) {
  for (auto* base : members) {
    auto& frame = static_cast<ChatWork&>(*base);
    const Llm::Branch::Paged& was = frame.paged_before;
    const Llm::Branch::Paged& now = frame.branch.paged();
    api::Paging own{.seconds = (now.spill_seconds - was.spill_seconds) +
                               (now.restore_seconds - was.restore_seconds),
                    .restore_seconds = now.restore_seconds - was.restore_seconds,
                    .read_bytes = now.restored_bytes - was.restored_bytes,
                    .written_bytes = now.spilled_bytes - was.spilled_bytes};
    // Set aside by a preemption: its wait is a pause (Rebalance reports it),
    // so only its own state's paging counts.
    const bool waits = frame.preempted_at.has_value();
    if (swap && swap_paging_.swap && !waits && !frame.cancelled && !frame.error) {
      // It waited for the whole swap unit: the swap's bytes, and its own.
      frame.exchange.Paged({.seconds = seconds,
                            .restore_seconds = swap_paging_.restore_seconds + own.restore_seconds,
                            .read_bytes = swap_paging_.read_bytes + own.read_bytes,
                            .written_bytes = swap_paging_.written_bytes + own.written_bytes,
                            .swap = swap_paging_.swap});
      continue;
    }
    if (own.seconds > 0 || own.read_bytes != 0 || own.written_bytes != 0) frame.exchange.Paged(own);
    if (frame.in_unit && !waits) frame.exchange.Computed(std::max(0.0, seconds - own.seconds));
  }
}

std::expected<api::CooperativeBackend::Unit, std::string> NodeBackend::LaneUnit(
    std::span<api::CooperativeBackend::Work* const> work) {
  if (auto valid = CheckCohort(work); !valid) {
    return std::unexpected(valid.error());
  }
  selected_prompt_ = nullptr;
  selected_prefill_count_ = 0;
  selected_decode_.clear();
  selected_output_.clear();
  selected_swap_ = false;
  selected_media_wait_ = false;
  // Members whose video fits finished begin their prompts (slice P5b).
  CollectFittedMedia();
  // The gate (cohort_schedule.h): draining accepted output is its own
  // host-only completed unit, first; a member that only needs its output
  // delivered never makes the cohort swap. Selection performs no callbacks;
  // Advance owns emission and any resulting pause/error.
  std::array<scheduler::GatedMember, Llm::kMaxBranches> gated{};
  // Its model runs, or its lane runs without an activation (Server::RunLane).
  const bool resident = server_.LaneReady(*lane_->model);
  for (std::size_t i = 0; i < work.size(); ++i) {
    const auto& frame = static_cast<const ChatWork&>(*work[i]);
    const bool generated = frame.generation_session && frame.generation_session->done();
    const bool paused = frame.exchange.Paused();
    // A continuing generation member whose previous step's token output was
    // deferred overlaps its Drain() with the next GPU decode step instead of
    // running a separate kOutput pass while the GPU sits idle.
    const bool overlap_output = resident && frame.stage == ChatWork::Stage::kGeneration &&
                                !generated && !paused && frame.output.deferred_drain();
    // A generating member whose client is behind waits at its completed
    // step (the schedule skips it): no device work until its client reads,
    // so it alone never swaps the model back in only to pause.
    gated[i] = {
        .output = frame.literal == nullptr && !overlap_output &&
                  (frame.stage == ChatWork::Stage::kOutput || frame.output.pending() || generated),
        .device = frame.stage == ChatWork::Stage::kPrompt ||
                  (frame.stage == ChatWork::Stage::kGeneration && !generated && !paused),
        .paused = paused};
  }
  switch (scheduler::GateCohortUnit(std::span(gated).first(work.size()), resident)) {
    case scheduler::CohortGate::kOutput:
      for (std::size_t i = 0; i < work.size(); ++i) {
        if (gated[i].output && !gated[i].paused)
          selected_output_.push_back(&static_cast<ChatWork&>(*work[i]));
      }
      return api::CooperativeBackend::Unit{
          .phase = Phase::kDecode, .expected_seconds = 0, .advances_request = false};
    case scheduler::CohortGate::kSwap:
      selected_swap_ = true;
      return api::CooperativeBackend::Unit{
          .phase = Phase::kSwap,
          .expected_seconds =
              static_cast<double>(SwapBytes(*lane_->model)) / kSwapFloorBytesPerSecond,
          .model = lane_->model->name()};
    case scheduler::CohortGate::kPaused:
      // A member whose video the media worker still fits: this unit waits
      // for it (briefly, in Advance), so a member that only waits for its
      // client to read is not taken for the whole cohort's pause.
      if (std::ranges::any_of(work, [](const auto* base) {
            const auto& frame = static_cast<const ChatWork&>(*base);
            return frame.stage == ChatWork::Stage::kMedia && !frame.terminal();
          })) {
        selected_media_wait_ = true;
        return api::CooperativeBackend::Unit{
            .phase = Phase::kStarting, .expected_seconds = 0, .advances_request = false};
      }
      // Every member only waits for its client to read its output: no
      // device work, so no residency either.
      return api::CooperativeBackend::Unit{.phase = Phase::kPaused, .expected_seconds = 0};
    case scheduler::CohortGate::kSchedule:
      break;
  }

  // BP-19: coordinate in-flight shared-prefix leaders/followers before
  // selecting prompt units so 2+ concurrent requests sharing an uncached
  // prefix prefill it once and fork zero-copy from the leader's entry.
  std::vector<bool> held_prefix(work.size(), false);
  CoordinatePrefixLeaders(work, held_prefix);

  // The schedule (cohort_schedule.h): the prompt with the fewest tokens
  // left goes next, a long one passed over for a bounded number of units,
  // and a generating member waits for at most one prompt unit.
  std::vector<scheduler::ScheduledMember> members;
  std::vector<ChatWork*> frames;
  bool paused = false;
  const bool restoring_generations = std::ranges::any_of(work, [](const auto* base) {
    const auto& frame = static_cast<const ChatWork&>(*base);
    return frame.switch_restore && frame.resume &&
           (frame.stage == ChatWork::Stage::kPrompt || frame.stage == ChatWork::Stage::kMedia) &&
           frame.wait == CapacityWait::kNone;
  });
  for (std::size_t wi = 0; wi < work.size(); ++wi) {
    auto* base = work[wi];
    auto& frame = static_cast<ChatWork&>(*base);
    if (frame.wait != CapacityWait::kNone) {
      continue;  // waits for state capacity (cohort_capacity.h)
    }
    if (held_prefix[wi]) {
      continue;  // waits in Phase::kReuse for its prefix leader (BP-19)
    }
    if (frame.stage == ChatWork::Stage::kOutput) {
      paused = paused || frame.exchange.Paused();
      continue;
    }
    if (frame.stage == ChatWork::Stage::kGeneration) {
      if (restoring_generations) {
        continue;  // restore the old wave before any member decodes at a narrower width
      }
      // A stream whose client is behind waits at its completed step
      // (backpressure, D-102); the others go on.
      if (frame.exchange.Paused()) {
        paused = true;
        continue;
      }
      selected_decode_.push_back(&frame);
      members.push_back({.stage = scheduler::ScheduledMember::Stage::kGeneration,
                         .admitted = frame.admitted,
                         .remaining = 0,
                         .passed = 0,
                         .waited = frame.waited,
                         .waited_seconds = frame.waited_seconds,
                         .finishing = false});
      frames.push_back(&frame);
    } else if (frame.stage == ChatWork::Stage::kPrompt) {
      if (restoring_generations && !(frame.switch_restore && frame.resume)) {
        continue;
      }
      const std::uint32_t remaining = frame.prompt_session->remaining_rows();
      members.push_back({.stage = scheduler::ScheduledMember::Stage::kPrompt,
                         .admitted = frame.admitted,
                         .remaining = remaining,
                         .passed = frame.passed,
                         .waited = 0,
                         .waited_seconds = frame.waited_seconds,
                         .finishing = frame.prompt_session->started() &&
                                      remaining <= scheduler::kPromptFinishRows});
      frames.push_back(&frame);
    }
  }
  const scheduler::ScheduleChoice choice =
      scheduler::NextCohortUnit(members, starvation_bound_seconds_);
  ChatWork* prompt = choice.prompt ? frames[*choice.prompt] : nullptr;
  if (selected_decode_.size() > 1 &&
      (choice.decode || (prompt != nullptr && lane_->model->supports_causal_waves()))) {
    std::vector<scheduler::BatchCandidate> candidates;
    candidates.reserve(selected_decode_.size());
    std::uint64_t max_single_bytes = 1;
    std::uint64_t total_resident_bytes = 0;
    for (std::size_t i = 0; i < selected_decode_.size(); ++i) {
      const ChatWork* frame = selected_decode_[i];
      const std::uint64_t mem_bytes =
          std::max<std::uint64_t>(frame->branch.state_snapshot_bytes(), 1ULL);
      max_single_bytes = std::max(max_single_bytes, mem_bytes);
      total_resident_bytes += mem_bytes;
      candidates.push_back(
          MakeCohortCandidate(*frame, static_cast<std::uint64_t>(i), 0x10U, mem_bytes));
    }
    std::uint64_t raw_budget = std::numeric_limits<std::uint64_t>::max();
    if (server_.dynamic_budget() > 0) {
      raw_budget = server_.dynamic_budget();
    } else if (memory_ != nullptr) {
      raw_budget = memory_->capacity();
    }
    // The budget only bounds sums of these candidates' resident bytes: when
    // all of them fit the raw budget, every group fits whatever the node's
    // free bytes (free + resident >= resident), so the free-byte read, a
    // round trip to the node's scheduler thread (~0.15 ms of a decode step's
    // host gap, StepGap), is skipped. (The read also folded released host
    // results into the node's host charge; every charge path folds them in
    // first, so only a report read between charges sees them later.)
    const bool all_fit = total_resident_bytes <= raw_budget;
    const std::uint64_t free_headroom =
        all_fit ? total_resident_bytes
                : server_.node().FreeBytes().value_or(raw_budget) + total_resident_bytes;
    const std::uint64_t mem_budget =
        std::max(std::min(raw_budget, free_headroom), max_single_bytes);
    const auto group =
        scheduler::SelectCompatibleCohortGroup(candidates, lane_->model->generation_wave_capacity(),
                                               mem_budget, starvation_bound_seconds_);
    if (!group.selected_indices.empty()) {
      std::vector<ChatWork*> filtered;
      filtered.reserve(group.selected_indices.size());
      for (const std::size_t idx : group.selected_indices) {
        if (idx < selected_decode_.size()) filtered.push_back(selected_decode_[idx]);
      }
      selected_decode_ = std::move(filtered);
    }
  }
  if (choice.decode) {
    double expected = 0;
    for (const ChatWork* frame : selected_decode_) {
      expected += ExpectedSeconds(Phase::kDecode, frame->model.drafted() ? 4 : 1, frame->floors);
    }
    return api::CooperativeBackend::Unit{.phase = Phase::kDecode, .expected_seconds = expected};
  }
  // If we did not select a decode wave (e.g. a prompt is next), drain any
  // deferred decode output before running that non-decode unit.
  for (auto* base : work) {
    auto& frame = static_cast<ChatWork&>(*base);
    if (frame.output.deferred_drain() && !frame.exchange.Paused()) {
      selected_output_.push_back(&frame);
    }
  }
  if (!selected_output_.empty()) {
    selected_prompt_ = nullptr;
    selected_prefill_count_ = 0;
    selected_decode_.clear();
    return api::CooperativeBackend::Unit{
        .phase = Phase::kDecode, .expected_seconds = 0, .advances_request = false};
  }
  if (prompt == nullptr || !lane_->model->supports_causal_waves()) selected_decode_.clear();
  if (prompt == nullptr && selected_decode_.empty() &&
      std::ranges::any_of(work, [](const auto* base) {
        const auto& frame = static_cast<const ChatWork&>(*base);
        return frame.stage == ChatWork::Stage::kMedia && !frame.terminal();
      })) {
    // Nothing runs but a member's media fit (its peers wait for capacity
    // or their readers): wait for the fit, which may let them go on.
    selected_media_wait_ = true;
    return api::CooperativeBackend::Unit{
        .phase = Phase::kStarting, .expected_seconds = 0, .advances_request = false};
  }
  if (prompt == nullptr && paused) {
    // Every runnable member waits for its client: the server waits for
    // one to read or leave.
    return api::CooperativeBackend::Unit{.phase = Phase::kPaused, .expected_seconds = 0};
  }
  if (prompt == nullptr) {
    return std::unexpected("an active chat cohort has no next completed unit");
  }
  std::array<Llm::PromptSession*, Llm::kMaxBranches> prompt_sessions{};
  for (std::size_t i = 0; i < frames.size(); ++i) {
    if (frames[i]->stage == ChatWork::Stage::kPrompt)
      prompt_sessions[i] = frames[i]->prompt_session.get();
  }
  const auto ready = Llm::PromptSession::SelectForWave(
      choice.decode, choice.prompt, std::span(prompt_sessions).first(frames.size()));
  if (!ready) {
    return std::unexpected("a selected prompt has no readiness unit");
  }
  prompt = frames[*ready];
  auto unit = prompt->prompt_session->NextUnit();
  if (!unit) {
    return std::unexpected(unit.error());
  }
  selected_prompt_ = prompt;
  selected_prefill_[0] = prompt;
  selected_prefill_count_ = 1;
  double expected = ExpectedSeconds(Phase::kPrefill, unit->rows, prompt->floors);
  // Keep the scheduler's shortest/aged choice first. Only an already
  // runnable compatible chunk may share this same completed prompt unit.
  std::vector<ChatWork*> joinable_peers;
  std::vector<std::uint32_t> joinable_rows;
  std::vector<scheduler::BatchCandidate> prefill_candidates;
  const auto prompt_stage_tag =
      static_cast<std::uint8_t>(0x20U | static_cast<std::uint8_t>(unit->phase));
  const std::uint64_t lead_mem =
      PromptStateToCome(prompt->model, prompt->branch, prompt->rendered.tokens().size())
          .value_or(prompt->branch.state_snapshot_bytes());
  auto lead_cand = MakeCohortCandidate(*prompt, 0, prompt_stage_tag, lead_mem);
  lead_cand.admitted = 0;  // keep selected prompt leader first
  prefill_candidates.push_back(lead_cand);
  joinable_peers.push_back(prompt);
  joinable_rows.push_back(unit->rows);

  std::uint64_t max_prefill_mem = lead_cand.memory_bytes;
  for (ChatWork* peer : frames) {
    if (peer == prompt || peer->stage != ChatWork::Stage::kPrompt ||
        !prompt->prompt_session->CanJoin(*peer->prompt_session))
      continue;
    const auto other = peer->prompt_session->NextUnit();
    base::Check(other.has_value(), "a compatible prompt has no declared unit");
    const auto peer_tag =
        static_cast<std::uint8_t>(0x20U | static_cast<std::uint8_t>(other->phase));
    const std::uint64_t peer_mem =
        PromptStateToCome(peer->model, peer->branch, peer->rendered.tokens().size())
            .value_or(peer->branch.state_snapshot_bytes());
    auto cand = MakeCohortCandidate(*peer, static_cast<std::uint64_t>(joinable_peers.size()),
                                    peer_tag, peer_mem);
    max_prefill_mem = std::max(max_prefill_mem, cand.memory_bytes);
    prefill_candidates.push_back(cand);
    joinable_peers.push_back(peer);
    joinable_rows.push_back(other->rows);
  }
  if (prefill_candidates.size() > 1) {
    std::uint64_t raw_budget = std::numeric_limits<std::uint64_t>::max();
    if (server_.dynamic_budget() > 0) {
      raw_budget = server_.dynamic_budget();
    } else if (memory_ != nullptr) {
      raw_budget = memory_->capacity();
    }
    const std::size_t max_join =
        std::min(prefill_candidates.size(), lane_->model->prefill_wave_capacity());
    std::uint64_t join_want_mem = 0;
    for (std::size_t i = 0; i < max_join; ++i) {
      join_want_mem += prefill_candidates[i].memory_bytes;
    }
    join_want_mem = std::min(raw_budget, join_want_mem);
    if (const auto free_now = server_.node().FreeBytes();
        free_now && *free_now < join_want_mem && join_want_mem > max_prefill_mem) {
      (void)server_.RoomFor(join_want_mem, "joined prefill");
    }
    const std::uint64_t free_headroom = server_.node().FreeBytes().value_or(raw_budget);
    const std::uint64_t mem_budget = std::max(std::min(raw_budget, free_headroom), max_prefill_mem);
    const auto p_group = scheduler::SelectCompatibleCohortGroup(
        prefill_candidates, lane_->model->prefill_wave_capacity(), mem_budget,
        starvation_bound_seconds_);
    if (!p_group.selected_indices.empty()) {
      selected_prefill_count_ = 0;
      expected = 0;
      for (const std::size_t idx : p_group.selected_indices) {
        if (idx >= joinable_peers.size()) continue;
        if (selected_prefill_count_ >= lane_->model->prefill_wave_capacity()) break;
        selected_prefill_[selected_prefill_count_++] = joinable_peers[idx];
        expected +=
            ExpectedSeconds(Phase::kPrefill, joinable_rows[idx], joinable_peers[idx]->floors);
      }
      if (selected_prefill_count_ > 0) {
        prompt = selected_prefill_[0];
        selected_prompt_ = prompt;
        auto leader_unit = prompt->prompt_session->NextUnit();
        if (!leader_unit) {
          return std::unexpected(leader_unit.error());
        }
        unit = *leader_unit;
      }
    }
  }
  if (unit->phase != Llm::PromptSession::Phase::kChunk) {
    selected_decode_.clear();
    expected +=
        static_cast<double>(prompt->branch.state_snapshot_bytes()) / kSwapFloorBytesPerSecond;
  }
  // The pair protocol admits homogeneous phases. A mixed causal step
  // needs per-segment authorizations that the follower cannot reconstruct.
  if (config_.dev_pair.enabled) selected_decode_.clear();
  const auto room = lane_->model->generation_wave_capacity() > selected_prefill_count_
                        ? lane_->model->generation_wave_capacity() - selected_prefill_count_
                        : 0;
  if (selected_decode_.size() > room) selected_decode_.resize(room);
  for (const auto* frame : selected_decode_)
    expected += ExpectedSeconds(Phase::kDecode, 1, frame->floors);
  return api::CooperativeBackend::Unit{.phase = Phase::kPrefill,
                                       .expected_seconds = expected,
                                       .advances_request = unit->advances_request()};
}

std::expected<void, std::string> NodeBackend::AdvanceLane(
    std::span<api::CooperativeBackend::Work* const> work) {
  const auto traced = TraceUnit();
  if (auto valid = CheckCohort(work); !valid) {
    return valid;
  }
  // Whether this unit's waits were cancelled for a hang (rung 1), asked
  // after it.
  (void)server_.node().TakeHangCancelled();
  if (selected_media_wait_) {
    // Nothing but a media fit to wait for: until one finishes, or a short
    // while, so new requests and readers are looked at between waits.
    selected_media_wait_ = false;
    constexpr std::chrono::milliseconds kMediaWait{50};
    if (media_worker_ != nullptr) {
      media_worker_->WaitAny(kMediaWait, [this] {
        return std::ranges::any_of(lane_->cohort, [](const ChatWork* f) {
          return f != nullptr && f->media_job != nullptr && f->media_job->done();
        });
      });
    }
    (void)base::Pulse();
    return {};
  }
  if (selected_swap_) {
    selected_swap_ = false;
    if (auto* service = server_.pair_service();
        service && (lane_->native_touched || lane_->pair_session != service->session()) &&
        PairLost())
      return {};
    bool needed = false;
    for (auto* base : work) {
      auto& frame = static_cast<ChatWork&>(*base);
      if (!frame.exchange.Next(Phase::kSwap, frame.swap_bytes)) {
        frame.Cancel();
      } else {
        needed = true;
      }
    }
    if (!needed) {
      return {};
    }
    if (auto refused = ActivateFor(*lane_->model, "the cooperative chat model"); refused) {
      if (!server_.NodeHealthy()) {
        return std::unexpected(refused->message);  // the service stops (ActivateFor failed it)
      }
      // Recovery first (D-102): a swap refused for room, or failed and
      // undone (or not: no model resident, the next activation loads one
      // whole), fails only these requests. The cohort posted no native
      // work, so its retirement has no references to fence.
      for (auto* base : work) {
        static_cast<ChatWork&>(*base).error = *refused;
      }
      return {};
    }
    if (auto* service = server_.pair_service()) lane_->pair_session = service->session();
    // With other lanes running, its request opens now: the next lane's unit
    // must not find this one swapped out again (Server::OpenLane).
    if (lanes_.size() > 1) {
      if (auto opened = server_.OpenLane(*lane_->model); !opened) {
        for (auto* base : work)
          static_cast<ChatWork&>(*base).error =
              Failure(503, std::format("{}'s lane: {}", lane_->model->name(), opened.error()));
        return {};
      }
    }
    // Resident: the cohort's native work begins, whose references its
    // retirement fences.
    lane_->native_touched = true;
    for (auto* base : work) {
      static_cast<ChatWork&>(*base).native_touched = true;
    }
    return {};
  }
  if (!selected_output_.empty()) {
    for (auto* frame : selected_output_) {
      bool go = frame->output.Drain();
      if (go && (frame->stage == ChatWork::Stage::kOutput ||
                 (frame->generation_session && frame->generation_session->done())))
        go = frame->output.Finish(frame->generation.stopped);
      if (frame->stage == ChatWork::Stage::kOutput && frame->output.done())
        frame->stage = ChatWork::Stage::kDone;
      if (frame->output.error())
        frame->error = *frame->output.error();
      else if (frame->exchange.Yielding())
        frame->yielding = true;
      else if (!go && !frame->exchange.Paused())
        frame->cancelled = true;
    }
    selected_output_.clear();
    return {};
  }
  if (selected_prompt_ == nullptr && selected_decode_.empty()) {
    return std::unexpected("advancing chat without its declared unit");
  }
  // Selection may itself change native ownership before it reports an
  // error. Retirement therefore needs the fence even after refusal here.
  lane_->native_touched = true;
  // A vision LLM's members' images, encoded before any of their prompt
  // units (one invocation an image, beneath the cohort's lease). A failed encoding fails its
  // members alone; this unit then runs nothing (the next is chosen without them).
  if (std::ranges::any_of(lane_->cohort, [](const ChatWork* f) {
        return f != nullptr && f->media_pending && !f->terminal();
      })) {
    if (auto encoded = EncodePendingMedia(); !encoded) {
      if (server_.node().TakeHangCancelled()) return HangCohort("an image encoding");
      selected_prompt_ = nullptr;
      selected_prefill_count_ = 0;
      selected_decode_.clear();
      Rebalance();
      return {};
    }
  }
  // All active states stay protected even while just one branch prefills.
  if (auto selected = SelectCohort(); !selected) {
    if (server_.node().TakeHangCancelled()) {
      return HangCohort("selecting the native chat cohort");
    }
    if (PairRefused(selected.error())) return {};
    Fail("selecting the native chat cohort: " + selected.error());
    return selected;
  }
  if (selected_prompt_ != nullptr && (selected_prefill_count_ > 1 || !selected_decode_.empty()))
    return AdvancePrefillWave();
  if (selected_prompt_ != nullptr) {
    selected_prefill_count_ = 0;
    ChatWork& frame = *std::exchange(selected_prompt_, nullptr);
    frame.native_touched = true;
    // The schedule's counters (cohort_schedule.h), as this unit runs; a
    // unit that prefills no rows (a reuse, a checkpoint) ages no one.
    const auto unit = frame.prompt_session->NextUnit();
    const bool ages = unit && unit->rows > 0;
    const double calibrated_unit_seconds =
        ages ? static_cast<double>(unit->rows) *
                   (frame.model.settings().recompute_ms_per_token.value / 1000.0)
             : 0.0;
    frame.passed = 0;
    frame.waited_seconds = 0.0;
    const PrefillGoOn go_on = [&frame](std::uint32_t rows) {
      return !frame.cancelled && frame.exchange.Next(Phase::kPrefill, rows);
    };
    const auto unit_start = Clock::now();
    // A scoring batch's room comes from idle state before it shrinks
    // (Llm::RoomReclaim, D3a-j), for this unit only.
    struct RoomScope {
      explicit RoomScope(Llm& m) : model(m) {}
      RoomScope(const RoomScope&) = delete;
      RoomScope& operator=(const RoomScope&) = delete;
      RoomScope(RoomScope&&) = delete;
      RoomScope& operator=(RoomScope&&) = delete;
      Llm& model;
      ~RoomScope() { model.set_room_reclaim({}); }
    };
    frame.model.set_room_reclaim(SerialRoom(frame.model));
    const RoomScope room{frame.model};
    const auto advanced = frame.prompt_session->Advance(go_on, true);
    const double measured_unit_seconds =
        ages ? std::chrono::duration<double>(Clock::now() - unit_start).count() : 0.0;
    const double unit_seconds = std::max(measured_unit_seconds, calibrated_unit_seconds);
    unit_aged_seconds_ = std::max(unit_aged_seconds_, unit_seconds);  // AgeLanes
    for (ChatWork* other : lane_->cohort) {
      if (other == nullptr || other == &frame) {
        continue;
      }
      if (other->stage == ChatWork::Stage::kGeneration) {
        ++other->waited;
        other->waited_seconds += unit_seconds;
      } else if (other->stage == ChatWork::Stage::kPrompt && ages) {
        ++other->passed;
        other->waited_seconds += unit_seconds;
      }
    }
    if (!advanced) {
      if (server_.node().TakeHangCancelled()) {
        return HangCohort("a prompt's unit");
      }
      if (PairLost()) return {};
      std::string error = "the prompt could not be processed: " + advanced.error();
      if (frame.prompt_session->refused()) {
        frame.refusal = std::move(error);
        const std::array<ChatWork*, 1> refused = {&frame};
        WaitForCapacity(refused);
      } else {
        frame.error = Failure(config_.dev_pair.enabled ? 503 : 500, std::move(error));
      }
      Rebalance();
      return {};  // own failure; Retire independently proves references
    }
    if (server_.node().TakeHangCancelled()) {
      return HangCohort("a prompt's unit");  // a step ended after its request was cancelled
    }
    if (frame.literal != nullptr && unit && unit->phase == Llm::PromptSession::Phase::kReuse) {
      frame.literal->PromptStarted();
    }
    if (frame.prompt_session->done()) {
      auto begun = BeginChatGeneration(frame);
      if (begun && frame.stage == ChatWork::Stage::kGeneration && server_.drafter_deferred()) {
        server_.AdvanceDeferredDrafter(frame.model);
      }
      Rebalance();
      return begun;
    }
    return {};
  }
  std::vector<Llm::GenerationSession*> sessions;
  std::vector<ChatWork*> stepped;
  sessions.reserve(selected_decode_.size());
  stepped.reserve(selected_decode_.size());
  for (ChatWork* frame : selected_decode_) {
    if (!frame->exchange.Next(Phase::kDecode, 0)) {
      frame->Cancel();
      frame->in_unit = false;  // gone before the unit: none of it is its compute
      continue;
    }
    frame->native_touched = true;
    sessions.push_back(frame->generation_session.get());
    stepped.push_back(frame);
  }
  selected_decode_.clear();
  if (sessions.empty()) {
    return {};
  }
  const bool can_overlap = server_.node().threaded() && server_.node().direct();
  std::vector<ChatWork*> deferred_drain;
  for (auto* base : work) {
    auto& frame = static_cast<ChatWork&>(*base);
    if (frame.output.deferred_drain() && !frame.exchange.Paused() && !frame.exchange.Yielding()) {
      deferred_drain.push_back(&frame);
    }
  }
  const auto finish_drain = [](ChatWork* frame) {
    const bool go = frame->output.Drain();
    if (frame->output.error()) {
      frame->error = *frame->output.error();
    } else if (frame->exchange.Yielding()) {
      frame->yielding = true;
    } else if (!go && !frame->exchange.Paused()) {
      frame->cancelled = true;
    }
  };
  bool overlap_ran = false;
  auto drain_all_deferred = [&]() {
    for (ChatWork* frame : deferred_drain) {
      if (frame->output.deferred_drain()) {
        finish_drain(frame);
      }
    }
  };
  std::optional<engine::PagedNode::ScopedStepOverlap> overlap;
  if (!deferred_drain.empty()) {
    if (can_overlap) {
      overlap.emplace(server_.node(), [&]() {
        overlap_ran = true;
        drain_all_deferred();
      });
    } else {
      drain_all_deferred();
    }
  }
  const bool cohort_blocks_pipeline = std::ranges::any_of(lane_->cohort, [](const ChatWork* other) {
    if (other == nullptr || other->terminal()) return false;
    return other->stage == ChatWork::Stage::kPrompt || other->stage == ChatWork::Stage::kMedia ||
           other->exchange.Paused() || other->wait != CapacityWait::kNone;
  });
  for (ChatWork* frame : stepped) {
    const bool defer = can_overlap && frame->literal == nullptr && frame->request.stop == nullptr &&
                       !frame->output.has_logprobs() &&
                       !(frame->rendered.tools && frame->rendered.tools->sampling) &&
                       !frame->rendered.grammar && !frame->exchange.Paused() &&
                       !frame->exchange.Yielding();
    frame->output.SetDeferDrain(defer);
    frame->generation_session->SetDisablePipeline(
        config_.dev_pair.enabled || frame->request.stop != nullptr || cohort_blocks_pipeline);
  }
  const auto wave_start = Clock::now();
  auto advanced = lane_->model->RunGenerationWave(sessions, true);
  overlap.reset();
  for (ChatWork* frame : stepped) {
    frame->output.SetDeferDrain(false);
  }
  if (!deferred_drain.empty() && !overlap_ran) {
    drain_all_deferred();
  }
  if (advanced && server_.drafter_deferred() && lane_->model != nullptr) {
    server_.AdvanceDeferredDrafter(*lane_->model);
  }
  if (!advanced) {
    for (ChatWork* frame : stepped) {
      if (frame->output.deferred_drain() && !frame->exchange.Paused() &&
          !frame->exchange.Yielding() && !frame->yielding) {
        finish_drain(frame);
      }
    }
    if (server_.node().TakeHangCancelled()) {
      return HangCohort("a generation wave");
    }
    if (PairRefused(advanced.error())) return {};
    Fail("the native chat generation wave failed: " + advanced.error());
    return advanced;
  }
  for (ChatWork* frame : stepped) {
    if (frame->output.deferred_drain() && !frame->exchange.Paused() &&
        !frame->exchange.Yielding() && !frame->yielding &&
        (frame->generation_session->done() || frame->generation_session->refused() ||
         frame->exchange.Stopped() || frame->terminal())) {
      finish_drain(frame);
    }
  }
  if (server_.node().TakeHangCancelled()) {
    return HangCohort("a generation wave");  // a step ended after its request was cancelled
  }
  const double measured_wave_seconds =
      std::chrono::duration<double>(Clock::now() - wave_start).count();
  const double calibrated_wave_seconds =
      static_cast<double>(lane_->model->drafted() ? 4 : 1) *
      (lane_->model->settings().recompute_ms_per_token.value / 1000.0);
  const double wave_seconds = std::max(measured_wave_seconds, calibrated_wave_seconds);
  unit_aged_seconds_ = std::max(unit_aged_seconds_, wave_seconds);  // AgeLanes
  for (ChatWork* frame : stepped) {
    frame->waited = 0;
    frame->waited_seconds = 0.0;
  }
  for (ChatWork* other : lane_->cohort) {
    if (other != nullptr && std::ranges::find(stepped, other) == stepped.end()) {
      if (other->stage == ChatWork::Stage::kPrompt ||
          other->stage == ChatWork::Stage::kGeneration) {
        other->waited_seconds += wave_seconds;
      }
    }
  }
  std::vector<ChatWork*> refused;
  for (ChatWork* frame : stepped) {
    if (frame->generation_session->refused()) {
      frame->refusal = "the generation failed: " + frame->generation_session->refusal();
      refused.push_back(frame);
    }
  }
  if (!refused.empty()) {
    WaitForCapacity(refused);
  }
  Rebalance();
  server_.TouchActivity();
  return {};
}

api::CooperativeBackend::Retirement NodeBackend::Retire(api::CooperativeBackend::Work& work) {
  server_.TouchActivity();
  auto& frame = static_cast<ChatWork&>(work);
  lane_ = &frame.owner == this ? FindLane(frame.model) : nullptr;
  if (lane_ == nullptr || frame.retired || frame.slot >= lane_->cohort.size() ||
      lane_->cohort[frame.slot] != &frame || !frame.terminal()) {
    return {.result = std::unexpected(Failure(500, "retiring an invalid chat owner")),
            .references_retired = false};
  }
  if (frame.preempted_at) {  // retired while preempted: its pause ends here (M6 S2)
    frame.exchange.Preempted(
        std::chrono::duration<double>(Clock::now() - *frame.preempted_at).count());
    frame.preempted_at.reset();
  }
  if (frame.media_job != nullptr) {
    // Its fit on the media worker writes the frame's storage until it
    // stops: cancelled (polled at every packet), then waited for.
    frame.media_job->Cancel();
    if (media_worker_ != nullptr) media_worker_->Wait(*frame.media_job);
    frame.media_job.reset();
    frame.media_decode.Reset();
  }
  if (frame.prompt_session != nullptr) {
    if (!frame.prompt_session->done()) {
      frame.prompt_session->Cancel();
    }
    if (!frame.resume && !frame.continued) {
      // A rebuild's reuse is not the turn's, nor a preempted prompt's restart's.
      frame.reused = frame.turn_reuse.value_or(frame.prompt_session->reused());
      if (!std::exchange(frame.reuse_counted, true)) {
        frame.model.CountTurnReuse(static_cast<std::uint32_t>(frame.rendered.tokens().size()),
                                   frame.reused);
      }
    }
    if (auto finished = frame.prompt_session->Finish(); !finished && !frame.error) {
      frame.error =
          Failure(config_.dev_pair.enabled ? 503 : 500, "the prompt failed: " + finished.error());
    }
  }
  if (frame.generation_session != nullptr) {
    if (!frame.generation_session->done()) {
      frame.generation_session->Cancel();
    }
    if (auto finished = frame.generation_session->Finish(); !finished && !frame.error) {
      if (frame.options.tool_sampling && frame.options.tool_sampling->refused()) {
        frame.error =
            Failure(500, "the generation was refused by its tool constraint: " + finished.error(),
                    "tool_output_invalid");
      } else if (frame.options.grammar_constraint && frame.options.grammar_constraint->refused()) {
        frame.error = Failure(
            500, "the generation was refused by its grammar constraint: " + finished.error(),
            "grammar_output_invalid");
      } else {
        frame.error = Failure(config_.dev_pair.enabled ? 503 : 500,
                              "the generation failed: " + finished.error());
      }
    }
  }
  const auto peers =
      std::ranges::count_if(lane_->cohort, [](const ChatWork* peer) { return peer != nullptr; });
  const bool lost = lane_->native_touched && PairLost();
  if (lost) frame.model.InvalidatePairHistory();
  // A connected selection refusal can precede BeginRequest. In that case
  // there is no request on which to queue the ordinary retirement job.
  const bool no_request = config_.dev_pair.enabled && lane_->native_touched &&
                          !server_.node().InRequest(frame.model.paged().stream());
  if (lane_->native_touched && (lane_->hang_reset || lost || no_request)) {
    // After pair loss or hang cancellation the cohort may be faulted. A
    // fence of the model's stream, not the cohort's retirement, proves
    // that nothing queued still borrows this owner's frame. A fence that
    // cannot be made, or a cancellation that never drained, leaves
    // nothing less than a restart (rung 3).
    if (!AwaitDrained()) {
      return {.result = std::unexpected(HungFailure()), .references_retired = false};
    }
    if (auto fenced = server_.FenceModel(frame.model); !fenced) {
      if (ladder_ != nullptr) {
        ladder_->Restart(
            std::format("the {} cohort's stream could not be fenced after its "
                        "hung work was cancelled: {}",
                        frame.model.name(), fenced.error()));
      }
      return {.result = std::unexpected(HungFailure()), .references_retired = false};
    }
  } else if (lane_->native_touched) {
    // The explicit fence hook, not a session status or StateUsable flag,
    // proves that native copies/jobs no longer borrow this owner's frame.
    const auto retired = server_.RetireRequestBranches(frame.model, peers == 1);
    if (!retired.references_retired) {
      return {.result = std::unexpected(Failure(500, "native chat references did not retire")),
              .references_retired = false};
    }
    if (!retired.result) {
      if (!config_.dev_pair.enabled)
        Fail("ending the native chat cohort: " + retired.result.error());
      if (!frame.error) {
        frame.error = Failure(config_.dev_pair.enabled ? 503 : 500,
                              "the native chat cohort failed during retirement");
      }
    }
  }
  // Yielding its place (D-102): its state stays as a finished turn's, and
  // it continues from its generation so far when taken up again. A complete
  // generation's output is finished here either way (FinishOrCarry): only a
  // finish the yield paused is carried, as an output-only continuation.
  const bool continues =
      !frame.generation.stopped && ((frame.model_paused && frame.generation.tokens.empty()) ||
                                    (!frame.generation.tokens.empty() &&
                                     frame.generation.tokens.size() < frame.options.max_tokens));
  bool yields = false;
  if (!frame.error && frame.literal != nullptr) {
    yields = frame.yielding && continues;
  } else if (!frame.error && (frame.yielding || !frame.generation.tokens.empty())) {
    yields = FinishOrCarry(frame.output, !continues, frame.generation.stopped, frame.yielding);
    if (frame.output.error()) {
      frame.error = *frame.output.error();
      yields = false;
    }
  }
  std::shared_ptr<api::Yielded> yielded;
  if (yields) {
    if (frame.model_paused) {
      Say(log_, std::format("{}'s request paused for a model switch: {} of {} prompt tokens "
                            "processed, {} generated",
                            frame.model.name(),
                            std::min(frame.branch.history().size(), frame.rendered.tokens().size()),
                            frame.rendered.tokens().size(), frame.generation.tokens.size()));
    }
    auto kept = KeepContinuation(frame.rendered, frame.generation, frame.options,
                                 frame.output.Save(), frame.reused, *memory_,
                                 frame.model_paused ? &frame.branch : nullptr, frame.literal);
    if (!kept) {
      frame.error = kept.error();
    } else {
      (*kept)->concurrent = frame.Concurrent();
      (*kept)->time_sliced = frame.time_sliced || frame.model_paused;
      yielded = std::move(*kept);
    }
  }
  api::LiteralResult literal_result;
  if (frame.literal != nullptr && !yields) {
    if (!frame.error) {
      (void)frame.literal->Finish(
          [&frame](std::string_view piece) { return frame.exchange.Content(piece); });
      if (frame.literal->error()) {
        frame.error = *frame.literal->error();
      }
    }
    literal_result = frame.literal->TakeResult();
  }
  if (!frame.error && ladder_ != nullptr) {
    ladder_->Served(frame.model.name());  // a later hang may reset it again
  }
  // Published only by a turn that completed (D-055: a cancelled request
  // may publish a confirmed prefix; R4 publishes none); a yield parks its
  // record for its resumption.
  RetireRetention(frame, !frame.error && !frame.cancelled && !yields, yielded);
  const std::uint32_t final_cached = frame.literal != nullptr ? 0 : frame.reused;
  const auto prompt_len = static_cast<std::uint32_t>(frame.rendered.tokens().size());
  const std::uint32_t cache_write =
      (frame.literal == nullptr && prompt_len > final_cached) ? (prompt_len - final_cached) : 0;
  api::Completion result{
      .prediction = frame.rendered.PredictionCounts(frame.generation.tokens),
      .completion_tokens = static_cast<std::uint32_t>(frame.generation.tokens.size()),
      .cached_tokens = final_cached,
      .cache_write_tokens = cache_write,
      .stopped = frame.rendered.max_tokens == 0 || frame.generation.stopped,
      .literal = std::move(literal_result),
      .yielded = std::move(yielded),
      .media_fit = ExecutionReport(frame.rendered.media_fit, frame.Concurrent(), frame.time_sliced),
      .remember_fits = frame.rendered.remember_fits};
  lane_->cohort[frame.slot] = nullptr;
  frame.retired = true;
  lane_->memory_wait.MemberRetired();  // its state is idle now, and reclaimable
  frame.generation_session.reset();
  frame.prompt_session.reset();
  if (peers == 1) {
    Llm& model = *lane_->model;
    const bool reset = lane_->hang_reset;
    DropEmptyLane(*lane_);
    selected_prompt_ = nullptr;
    selected_prefill_count_ = 0;
    selected_decode_.clear();
    if (!reset && config_.dev_pair.enabled && !model.generation_cohort_usable()) {
      // The stream is fenced and every session has released its branch.
      if (auto recovered = server_.RecoverModel(model); !recovered)
        Fail("recovering the paired cohort: " + recovered.error());
    }
    if (reset) {
      // The last member of a cohort whose work hung: the model is reset.
      (void)RecoverFromHang(model, std::format("the {} cohort's unit", model.name()));
    }
  } else {
    // Its state is no longer leased once the cohort is next selected:
    // members waiting for capacity retry (cohort_capacity.h).
    Cohort cohort = Snapshot();
    OnMemberRetired(cohort);
    Apply(cohort);
    Rebalance();
  }
  return {.result = frame.error
                        ? std::expected<api::Completion, api::Error>(std::unexpected(*frame.error))
                        : std::expected<api::Completion, api::Error>(std::move(result)),
          .references_retired = true};
}

Status NodeBackend::AdvancePrefillWave() {
  const auto selected = std::span(selected_prefill_).first(selected_prefill_count_);
  selected_prompt_ = nullptr;
  selected_prefill_count_ = 0;
  std::array<Llm::PromptSession*, Llm::kMaxBranches> sessions{};
  std::array<PrefillGoOn, Llm::kMaxBranches> callbacks{};
  std::array<std::uint32_t, Llm::kMaxBranches> before{};
  for (std::size_t i = 0; i < selected.size(); ++i) {
    ChatWork* frame = selected[i];
    frame->native_touched = true;
    sessions[i] = frame->prompt_session.get();
    before[i] = sessions[i]->run().end;
    callbacks[i] = [frame](std::uint32_t rows) {
      return !frame->cancelled && frame->exchange.Next(Phase::kPrefill, rows);
    };
  }
  const auto count = selected.size();
  std::array<Llm::GenerationSession*, Llm::kMaxBranches> generations{};
  std::array<ChatWork*, Llm::kMaxBranches> decoded{};
  std::size_t gcount = 0;
  for (auto* frame : selected_decode_) {
    if (!frame->exchange.Next(Phase::kDecode, 0)) {
      frame->Cancel();
      frame->in_unit = false;  // gone before the unit: none of it is its compute
      continue;
    }
    frame->native_touched = true;
    decoded[gcount] = frame;
    generations[gcount++] = frame->generation_session.get();
  }
  selected_decode_.clear();
  const auto wave_start = Clock::now();
  auto advanced = gcount ? lane_->model->RunCausalWave(std::span(sessions).first(count),
                                                       std::span(callbacks).first(count),
                                                       std::span(generations).first(gcount), true)
                         : lane_->model->RunPromptWave(std::span(sessions).first(count),
                                                       std::span(callbacks).first(count), true);
  if (!advanced) {
    if (server_.node().TakeHangCancelled()) return HangCohort("a prompt wave");
    if (PairRefused(advanced.error())) return {};
    Fail("the native chat prompt wave failed: " + advanced.error());
    return advanced;
  }
  if (server_.node().TakeHangCancelled()) return HangCohort("a prompt wave");
  const double measured_wave_seconds =
      std::chrono::duration<double>(Clock::now() - wave_start).count();
  // No session is prepared now: native completion and all peer history
  // publication precede cancellation, retirement or BeginChatGeneration.
  bool ages = false;
  double calibrated_wave_seconds = 0.0;
  std::array<bool, Llm::kMaxBranches> processed{};
  for (std::size_t i = 0; i < count; ++i) {
    if (sessions[i]->run().end > before[i]) {
      selected[i]->passed = 0;
      selected[i]->waited_seconds = 0.0;
      processed[selected[i]->slot] = true;
      ages = true;
      calibrated_wave_seconds =
          std::max(calibrated_wave_seconds,
                   static_cast<double>(sessions[i]->run().end - before[i]) *
                       (lane_->model->settings().recompute_ms_per_token.value / 1000.0));
    }
  }
  for (std::size_t i = 0; i < gcount; ++i) {
    if (!generations[i]->refused()) {
      decoded[i]->waited = 0;
      decoded[i]->waited_seconds = 0.0;
      processed[decoded[i]->slot] = true;
      ages = true;
      calibrated_wave_seconds =
          std::max(calibrated_wave_seconds,
                   static_cast<double>(lane_->model->drafted() ? 4 : 1) *
                       (lane_->model->settings().recompute_ms_per_token.value / 1000.0));
    }
  }
  const double wave_seconds = std::max(measured_wave_seconds, calibrated_wave_seconds);
  if (ages) {
    unit_aged_seconds_ = std::max(unit_aged_seconds_, wave_seconds);  // AgeLanes
    for (ChatWork* other : lane_->cohort) {
      if (!other || processed[other->slot]) continue;
      if (other->stage == ChatWork::Stage::kGeneration) {
        ++other->waited;
        other->waited_seconds += wave_seconds;
      } else if (other->stage == ChatWork::Stage::kPrompt) {
        ++other->passed;
        other->waited_seconds += wave_seconds;
      }
    }
  }
  std::array<ChatWork*, Llm::kMaxBranches> refused{};
  std::size_t refusals = 0;
  for (std::size_t i = 0; i < count; ++i) {
    ChatWork& frame = *selected[i];
    const auto& result = sessions[i]->last_unit_result();
    if (!result) {
      const auto error = "the prompt could not be processed: " + result.error();
      if (sessions[i]->refused()) {
        frame.refusal = error;
        refused[refusals++] = &frame;
      } else {
        frame.error = Failure(config_.dev_pair.enabled ? 503 : 500, error);
      }
    } else if (sessions[i]->done()) {
      if (auto begun = BeginChatGeneration(frame); !begun) return begun;
      if (frame.stage == ChatWork::Stage::kGeneration && server_.drafter_deferred()) {
        server_.AdvanceDeferredDrafter(frame.model);
      }
    }
  }
  for (std::size_t i = 0; i < gcount; ++i) {
    if (generations[i]->refused()) {
      decoded[i]->refusal = "the generation failed: " + generations[i]->refusal();
      refused[refusals++] = decoded[i];
    }
  }
  if (refusals != 0) WaitForCapacity(std::span(refused).first(refusals));
  Rebalance();
  return {};
}

std::uint64_t NodeBackend::SwapBytes(Llm& model) const {
  // Conservative for every model but the resident one: an active model's
  // weights the reclaim order took while another ran are read again by its
  // switch, and the catalog (what is still resident) is the scheduler
  // thread's, not this host-only admission's to walk.
  if (server_.resident() == &model) {
    return 0;
  }
  const auto used = [](Llm& llm) {
    std::uint64_t bytes = 0;
    // Branch wrappers and metadata are stable. Actual expiry, checkpoint
    // restoration and growth remain in their declared native prompt units.
    for (std::size_t i = 0; i < llm.branches(); ++i) {
      auto branch = llm.branch(i);
      if (branch) {
        bytes += (*branch)->state_snapshot_bytes();
      }
    }
    return bytes;
  };
  auto bytes = model.weight_read_bytes() + used(model);
  if (auto* outgoing = server_.resident(); outgoing != nullptr && outgoing->llm()) {
    bytes += used(static_cast<Llm&>(*outgoing));
  }
  return bytes;
}

void NodeBackend::CoordinatePrefixLeaders(std::span<api::CooperativeBackend::Work* const> work,
                                          std::vector<bool>& held) {
  held.assign(work.size(), false);
  ServingRetention* retention = server_.retention_entries();
  if (config_.dev_pair.enabled || retention == nullptr || lane_ == nullptr ||
      lane_->model == nullptr || !lane_->model->PrefixEntriesSupported() ||
      server_.RetainedCap() == 0) {
    for (auto* base : work) {
      auto& f = static_cast<ChatWork&>(*base);
      f.prefix_leader_admitted = 0;
      f.prefix_wait_tokens = 0;
    }
    return;
  }
  Llm& model = *lane_->model;
  const std::size_t min_tokens =
      std::max<std::size_t>(kMinInFlightPrefixTokens, retention->min_prefix_tokens());
  const PrefixDomain domain = model.PrefixDomainFor();
  const auto now = RetentionClock::now();

  const auto eligible = [](const ChatWork& f) {
    return f.stage == ChatWork::Stage::kPrompt && f.wait == CapacityWait::kNone && !f.terminal() &&
           f.prompt_session != nullptr && !f.prompt_session->done() &&
           !f.prompt_session->scoring() && f.literal == nullptr && f.media.empty() && !f.resume &&
           !f.continued;
  };
  const auto has_failed = [](const ChatWork& f, const base::Xxh3Digest& d) {
    return std::ranges::find(f.failed_prefix_digests, d) != f.failed_prefix_digests.end();
  };
  const auto raw_common_prefix = [](std::span<const std::int32_t> a,
                                    std::span<const std::int32_t> b) -> std::size_t {
    if (a.size() <= 1 || b.size() <= 1) return 0;
    return std::min({CommonPrefix(a, b), a.size() - 1, b.size() - 1});
  };
  const auto prefix_digest = [](std::span<const std::int32_t> tokens, std::size_t len) {
    return base::Xxh3_128(std::as_bytes(tokens.first(len)));
  };
  const auto effective_declared = [min_tokens](const ChatWork& w) -> std::size_t {
    const std::size_t d = ServingPrefixBoundary(w.rendered.prefix_boundary);
    if (d < min_tokens || d >= w.prompt_session->tokens().size()) return 0;
    const std::size_t sb = w.prompt_session->stable_boundary();
    if (sb != 0 && d > sb) return 0;
    return d;
  };

  // Pass 1: offer any newly published prefix entry to Phase::kReuse sessions,
  // keep/release followers bound to an existing leader, and track active
  // unstarted leaders so Pass 3 never overwrites their elected boundary.
  std::vector<bool> active_leader(work.size(), false);
  for (std::size_t i = 0; i < work.size(); ++i) {
    auto& f = static_cast<ChatWork&>(*work[i]);
    if (!eligible(f) || f.prompt_session->phase() != Llm::PromptSession::Phase::kReuse) {
      f.prefix_leader_admitted = 0;
      f.prefix_wait_tokens = 0;
      continue;
    }
    const auto f_tokens = f.prompt_session->tokens();
    if (auto hit = retention->FindPrefix(domain, f_tokens, now, model.has_entry_store())) {
      if (f.prompt_session->OfferEntry(hit->claim, hit->length, hit->count, hit->spilled,
                                       hit->stage_counts) &&
          f.retention.id) {
        (void)retention->RefreshPrefix(*f.retention.id, f_tokens.first(hit->length), now);
      }
      if (f.prefix_leader_admitted != 0 && hit->length >= f.prefix_wait_tokens) {
        f.prefix_leader_admitted = 0;
        f.prefix_wait_tokens = 0;
        continue;
      }
    }
    if (f.prefix_leader_admitted == 0) continue;
    std::size_t leader_idx = work.size();
    for (std::size_t li = 0; li < work.size(); ++li) {
      const auto& other = static_cast<const ChatWork&>(*work[li]);
      if (other.admitted == f.prefix_leader_admitted) {
        leader_idx = li;
        break;
      }
    }
    if (leader_idx == work.size() || !eligible(static_cast<const ChatWork&>(*work[leader_idx]))) {
      // Leader cancelled, failed, preempted, or retired before publishing:
      // clear without marking bypassed so a surviving peer can be promoted.
      f.prefix_leader_admitted = 0;
      f.prefix_wait_tokens = 0;
      continue;
    }
    const auto& ls = *static_cast<const ChatWork&>(*work[leader_idx]).prompt_session;
    // Only inspect ls.history_size() after kReuse settles; while still in
    // Phase::kReuse it holds the previous slot occupant's history.
    const bool past_boundary =
        ls.prefix_checkpoint_attempted() == f.prefix_wait_tokens ||
        (ls.phase() != Llm::PromptSession::Phase::kReuse &&
         (ls.history_size() > f.prefix_wait_tokens || !ls.prefix_entry_pending() ||
          ls.prefix_boundary() != f.prefix_wait_tokens));
    if (past_boundary) {
      if (!has_failed(f, f.prefix_wait_digest)) {
        f.failed_prefix_digests.push_back(f.prefix_wait_digest);
      }
      f.prefix_leader_admitted = 0;
      f.prefix_wait_tokens = 0;
      continue;
    }
    held[i] = true;
    if (ls.phase() == Llm::PromptSession::Phase::kReuse) {
      active_leader[leader_idx] = true;
    }
  }

  // Pass 2: attach newly arriving Phase::kReuse sessions to an already-active
  // leader (started or unstarted) heading toward a matching prefix_boundary_.
  for (std::size_t i = 0; i < work.size(); ++i) {
    if (held[i] || active_leader[i]) continue;
    auto& f = static_cast<ChatWork&>(*work[i]);
    if (!eligible(f) || f.prompt_session->phase() != Llm::PromptSession::Phase::kReuse ||
        f.prefix_leader_admitted != 0) {
      continue;
    }
    const auto f_tokens = f.prompt_session->tokens();
    const std::size_t f_reusable = f.prompt_session->reusable_rows();
    for (std::size_t li = 0; li < work.size(); ++li) {
      if (li == i) continue;
      const auto& leader = static_cast<const ChatWork&>(*work[li]);
      if (!eligible(leader) || leader.request.retain == RetainMode::kNoRetain) continue;
      const auto& ls = *leader.prompt_session;
      const bool started_leader = (ls.phase() == Llm::PromptSession::Phase::kChunk ||
                                   ls.phase() == Llm::PromptSession::Phase::kCheckpoint) &&
                                  ls.prefix_entry_pending() &&
                                  ls.history_size() <= ls.prefix_boundary();
      const bool unstarted_leader = active_leader[li] &&
                                    ls.phase() == Llm::PromptSession::Phase::kReuse &&
                                    ls.has_prefix_entry();
      if (!started_leader && !unstarted_leader) continue;
      const std::size_t boundary = ls.prefix_boundary();
      if (boundary < min_tokens) continue;
      // D-055: cross-scope coordination may only use the leader's declared
      // template boundary, never a dynamically synthesized user-text prefix.
      if (leader.request.principal_scope != f.request.principal_scope &&
          boundary != effective_declared(leader)) {
        continue;
      }
      if (raw_common_prefix(ls.tokens(), f_tokens) < boundary) continue;
      if (f.prompt_session->offered_reuse() >= boundary || f_reusable >= boundary) continue;
      const base::Xxh3Digest digest = prefix_digest(f_tokens, boundary);
      if (has_failed(f, digest)) continue;
      f.prefix_leader_admitted = leader.admitted;
      f.prefix_wait_tokens = static_cast<std::uint32_t>(boundary);
      f.prefix_wait_digest = digest;
      held[i] = true;
      break;
    }
  }

  // Pass 3: elect earliest-admitted leader among remaining unheld, unelected
  // Phase::kReuse sessions sharing an uncached common prefix >= min_tokens.
  std::vector<std::size_t> reuse_idx;
  for (std::size_t i = 0; i < work.size(); ++i) {
    if (held[i] || active_leader[i]) continue;
    const auto& f = static_cast<const ChatWork&>(*work[i]);
    if (!eligible(f) || f.prompt_session->phase() != Llm::PromptSession::Phase::kReuse ||
        f.prefix_leader_admitted != 0) {
      continue;
    }
    reuse_idx.push_back(i);
  }
  if (reuse_idx.size() < 2) return;
  std::ranges::sort(reuse_idx, [&](std::size_t a, std::size_t b) {
    return static_cast<const ChatWork&>(*work[a]).admitted <
           static_cast<const ChatWork&>(*work[b]).admitted;
  });
  std::vector<bool> claimed(work.size(), false);
  for (const std::size_t li : reuse_idx) {
    if (claimed[li] || held[li]) continue;
    auto& leader = static_cast<ChatWork&>(*work[li]);
    if (leader.request.retain == RetainMode::kNoRetain || !leader.retention.id ||
        !retention->CanPublishPrefix(*leader.retention.id) ||
        !leader.prompt_session->has_prefix_entry()) {
      continue;
    }
    const auto l_tokens = leader.prompt_session->tokens();
    const std::size_t l_reusable = leader.prompt_session->reusable_rows();
    const std::size_t l_offered = leader.prompt_session->offered_reuse();
    const std::size_t l_stable = leader.prompt_session->stable_boundary();
    const std::size_t l_cap = l_stable != 0 ? l_stable : l_tokens.size() - 1;
    const std::size_t l_declared = effective_declared(leader);

    const auto valid_for_leader = [&](std::size_t b) -> bool {
      if (b < min_tokens || b >= l_tokens.size() || b > l_cap) return false;
      if (l_reusable > b || l_offered > b) return false;
      return !has_failed(leader, prefix_digest(l_tokens, b));
    };
    const auto can_follow = [&](const ChatWork& follower, std::size_t b, bool is_declared) -> bool {
      const bool same_scope = leader.request.principal_scope == follower.request.principal_scope;
      if (!same_scope && !is_declared) return false;
      const auto f_tokens = follower.prompt_session->tokens();
      if (raw_common_prefix(l_tokens, f_tokens) < b) return false;
      if (follower.prompt_session->offered_reuse() >= b) return false;
      if (follower.prompt_session->reusable_rows() >= b) return false;
      return !has_failed(follower, prefix_digest(f_tokens, b));
    };

    std::size_t best_len = 0;
    // Coordinate strictly on the leader's declared template boundary (D-055:
    // never synthesize arbitrary mid-message kPrefix boundaries that could
    // leak private user text across scopes or overwrite a declared boundary).
    if (l_declared != 0 && valid_for_leader(l_declared)) {
      for (const std::size_t fi : reuse_idx) {
        if (fi == li || claimed[fi] || held[fi]) continue;
        const auto& follower = static_cast<const ChatWork&>(*work[fi]);
        if (can_follow(follower, l_declared, /*is_declared=*/true)) {
          best_len = l_declared;
          break;
        }
      }
    }
    if (best_len < min_tokens) continue;
    const std::uint32_t prev_boundary = leader.prompt_session->prefix_boundary();
    const std::uint32_t actual =
        leader.prompt_session->SetPrefixBoundary(static_cast<std::uint32_t>(best_len));
    if (actual < min_tokens || actual != best_len || !valid_for_leader(actual)) {
      leader.prompt_session->SetPrefixBoundary(prev_boundary);
      continue;
    }
    std::vector<std::size_t> followers;
    for (const std::size_t fi : reuse_idx) {
      if (fi == li || claimed[fi] || held[fi]) continue;
      const auto& follower = static_cast<const ChatWork&>(*work[fi]);
      if (can_follow(follower, actual, /*is_declared=*/true)) {
        followers.push_back(fi);
      }
    }
    if (followers.empty()) {
      leader.prompt_session->SetPrefixBoundary(prev_boundary);
      continue;
    }
    claimed[li] = true;
    active_leader[li] = true;
    for (const std::size_t fi : followers) {
      auto& follower = static_cast<ChatWork&>(*work[fi]);
      const auto f_tokens = follower.prompt_session->tokens();
      follower.prefix_leader_admitted = leader.admitted;
      follower.prefix_wait_tokens = actual;
      follower.prefix_wait_digest = prefix_digest(f_tokens, actual);
      held[fi] = true;
      claimed[fi] = true;
    }
  }
}

Status NodeBackend::CheckCohort(std::span<api::CooperativeBackend::Work* const> work) const {
  if (lane_ == nullptr || work.empty() || work.size() > lane_->cohort.size()) {
    return std::unexpected("the chat cohort has no active model or exceeds its bound");
  }
  std::array<bool, Llm::kMaxBranches> seen{};
  for (auto* base : work) {
    if (base == nullptr) {
      return std::unexpected("the chat cohort has a null owner");
    }
    // Only Start on this backend constructs the caller-owned descriptors.
    const auto& frame = static_cast<const ChatWork&>(*base);
    if (&frame.owner != this || &frame.model != lane_->model ||
        frame.slot >= lane_->cohort.size() || lane_->cohort[frame.slot] != &frame ||
        frame.retired || frame.terminal() || seen[frame.slot]) {
      return std::unexpected("the chat cohort contains an inactive, foreign or duplicate owner");
    }
    seen[frame.slot] = true;
  }
  if (std::ranges::count(seen, true) !=
      std::ranges::count_if(lane_->cohort,
                            [](const ChatWork* frame) { return frame != nullptr; })) {
    return std::unexpected("the chat unit omitted a claimed owner");
  }
  return {};
}

bool NodeBackend::PairRefused(const std::string& reason) {
  if (!config_.dev_pair.enabled) return false;
  if (!PairLost()) {
    for (auto* frame : lane_->cohort)
      if (frame && frame->in_unit && !frame->error && !frame->cancelled)
        frame->error = Failure(503, reason);
  }
  return true;
}

bool NodeBackend::PairLost() {
  if (!config_.dev_pair.enabled) return false;
  auto* service = server_.pair_service();
  const bool active = service && service->active() && server_.resident() == lane_->model &&
                      lane_->model->generation_cohort_usable();
  if (!pair::LoseCohort(lane_->pair_session, active ? service->session() : 0, lane_->cohort))
    return false;
  selected_prompt_ = nullptr;
  selected_prefill_count_ = 0;
  selected_decode_.clear();
  return true;
}

Status NodeBackend::SelectCohort() {
  std::array<Llm::Branch*, Llm::kMaxBranches> branches{};
  std::size_t count = 0;
  for (ChatWork* frame : lane_->cohort) {
    if (frame != nullptr) {
      branches[count++] = &frame->branch;
    }
  }
  return server_.SelectRequestBranches(*lane_->model, std::span(branches).first(count));
}

std::expected<std::unique_ptr<Llm::PromptSession>, std::string> NodeBackend::WorkPrompt(
    ChatWork& frame) {
  const auto budgeted = [&](std::expected<std::unique_ptr<Llm::PromptSession>, std::string> begun) {
    if (begun) {
      (*begun)->SetGenerationOutput(frame.options);
      // Fresh generation samples one token from prompt logits; resumed
      // generation already owns its anchor and samples nothing here.
      (*begun)->SetContinuationRows(
          PromptTargetRows(frame.options.max_tokens, frame.generation.tokens.size(), frame.resume),
          (frame.options.sampling && frame.options.sampling->temperature > 0) ||
              frame.options.tool_sampling != nullptr ||
              frame.options.grammar_constraint != nullptr || frame.options.modifiers != nullptr);
    }
    return begun;
  };
  if (frame.literal != nullptr && frame.literal->score_prompt() && !frame.resume) {
    auto begun = frame.branch.BeginScoringPrompt(
        frame.rendered.tokens(),
        [&frame](std::int32_t id, std::span<const float> row) {
          return frame.literal->PromptRow(frame.prompt_session->run().published, id, row) &&
                 frame.exchange.Continue();
        },
        frame.literal->prompt_started());
    // Its rows scored on the device where the model can (T6a-3); a
    // continuation chooses from the last row's logits.
    if (begun)
      (*begun)->ScoreOnDevice(
          [&frame](std::int32_t id, const execution::TokenScores& scores) {
            return frame.literal->PromptRow(frame.prompt_session->run().published, id, {}, false,
                                            false, &scores) &&
                   frame.exchange.Continue();
          },
          frame.literal->prompt_top(), frame.options.max_tokens != 0);
    return budgeted(std::move(begun));
  }
  const std::uint32_t prefix_boundary =
      service_detail::ServingPrefixBoundary(frame.rendered.prefix_boundary);
  if (!frame.media.empty()) {
    // A vision LLM's prompt: its images' rows injected (their storage the
    // frame's, filled before its first unit), keyed by their digests.
    return budgeted(frame.branch.BeginMediaPrompt(
        frame.resume ? frame.resume_tokens : frame.rendered.tokens(), frame.media,
        frame.rendered.stable_boundary, false, prefix_boundary));
  }
  const bool started = frame.literal != nullptr && frame.literal->prompt_started();
  return budgeted(frame.branch.BeginPrompt(
      frame.resume ? frame.resume_tokens : frame.rendered.tokens(), frame.rendered.stable_boundary,
      frame.literal != nullptr && !started, frame.resume || started, prefix_boundary));
}

Status NodeBackend::BeginChatGeneration(ChatWork& frame) {
  if (!frame.resume && !frame.continued) {
    frame.reused = frame.turn_reuse.value_or(frame.prompt_session->reused());
    if (!std::exchange(frame.reuse_counted, true)) {
      frame.model.CountTurnReuse(static_cast<std::uint32_t>(frame.rendered.tokens().size()),
                                 frame.reused);
    }
  }
  const bool stopped = frame.prompt_session->run().stopped;
  // A device token remains owned until the direct generation handoff. Full
  // rows (including scoring settlement) retain the ordinary Finish contract.
  if (!frame.prompt_session->has_device_token()) {
    if (auto finished = frame.prompt_session->Finish(); !finished) {
      frame.error = Failure(frame.owner.config_.dev_pair.enabled ? 503 : 500,
                            "the prompt failed: " + finished.error());
      return {};
    }
  }
  if (frame.literal != nullptr) {
    frame.literal->EndPrompt();
    if (frame.literal->error()) {
      [[maybe_unused]] const auto finished = frame.prompt_session->Finish();
      frame.error = *frame.literal->error();
      return {};
    }
  }
  if (frame.rendered.max_tokens == 0) {
    [[maybe_unused]] const auto finished = frame.prompt_session->Finish();
    frame.stage = ChatWork::Stage::kDone;
    return {};
  }
  if (stopped || frame.cancelled || !frame.exchange.Next(Phase::kDecode, 0)) {
    [[maybe_unused]] const auto finished = frame.prompt_session->Finish();
    frame.stage = ChatWork::Stage::kDone;
    return {};
  }
  // After a preemption the rebuilt state continues the generation from its
  // anchor; nothing is chosen or streamed again.
  // A fresh generation owes its turn's entry snapshot (R5b3), re-derived
  // from the record each time it begins (after a preemption too).
  frame.model.WantEntrySnapshot(frame.branch, frame.resume ? 0 : frame.retention.snapshot_room);
  auto generation = frame.resume
                        ? frame.branch.ResumeGeneration(frame.prompt_session->last(), frame.options,
                                                        frame.generation)
                        : frame.prompt_session->BeginGeneration(frame.options, frame.generation);
  if (!generation) {
    frame.error = Failure(frame.owner.config_.dev_pair.enabled ? 503 : 500,
                          "the generation could not start: " + generation.error());
    return {};
  }
  frame.resume = false;
  frame.switch_restore = false;
  frame.resume_tokens = {};
  frame.generation_session = std::move(*generation);
  frame.stage = ChatWork::Stage::kGeneration;
  frame.waited = 0;
  frame.waited_seconds = 0.0;
  // Last logits are no longer borrowed by generation: Begin already chose
  // the first token. The callback and options remain in this stable frame.
  frame.prompt_session.reset();
  return {};
}

Cohort NodeBackend::Snapshot() const {
  Cohort cohort{};
  for (std::size_t i = 0; i < lane_->cohort.size(); ++i) {
    if (const ChatWork* frame = lane_->cohort[i]; frame != nullptr) {
      cohort[i] = {.present = true,
                   .terminal = frame->terminal(),
                   .admitted = frame->admitted,
                   .wait = frame->wait};
    }
  }
  return cohort;
}

void NodeBackend::Apply(const Cohort& cohort) {
  for (std::size_t i = 0; i < lane_->cohort.size(); ++i) {
    if (lane_->cohort[i] != nullptr) {
      lane_->cohort[i]->wait = cohort[i].wait;
    }
  }
}

void NodeBackend::WaitForCapacity(std::span<ChatWork* const> refused) {
  std::vector<std::size_t> slots;
  for (const ChatWork* frame : refused) {
    slots.push_back(frame->slot);
  }
  Cohort cohort = Snapshot();
  // The node's reclaim order first (Server::RelieveRefusedState): plans and
  // graphs, idle conversations spilled, in the order's priority, then in
  // shared mode a shrunk budget lent back, for what each
  // refused member asked: all of it or nothing, member by member, so one
  // member's need that cannot be met does not keep another's from it
  // (those relieved run again; the rest are refused again and wait).
  bool reclaimed = false;
  for (const ChatWork* frame : refused) {
    const std::uint64_t needed =
        std::max<std::uint64_t>(frame->model.RefusedBytes(frame->branch), kExtentBytes);
    reclaimed = server_.RelieveRefusedState(needed) >= needed || reclaimed;
  }
  // (Every model's unpublished entry snapshots, R5b3, are among what
  // RelieveRefusedState drops before active work waits, is set aside or
  // is refused.)
  CapacityDecision decision = OnCapacityRefused(cohort, slots, reclaimed);
  Apply(cohort);
  if (decision.reclaim) {
    return;  // the refused members run again
  }
  for (const std::size_t slot : decision.refuse) {
    ChatWork& frame = *lane_->cohort[slot];
    const std::size_t gen_sum = frame.rendered.tokens().size() + frame.generation.tokens.size();
    const std::size_t held =
        frame.generation_session != nullptr
            ? (gen_sum > 0 ? gen_sum - 1 : 0)
            : std::max(frame.branch.history().size(), frame.rendered.tokens().size());
    const auto positions =
        static_cast<std::uint32_t>(std::min<std::size_t>(held + 1, frame.model.context()));
    const auto needed = frame.model.StateBytesThrough(positions);
    const std::uint64_t required = needed ? *needed : frame.model.ResidentStateBytes(frame.branch);
    const int status = SoloCapacityRefusalStatus(required, server_.state_room_for(frame.model),
                                                 server_.state_room_known());
    frame.error = Failure(status, frame.refusal, "capacity_refused");
  }
  // Positions and slots only (D-014).
  for (const ChatWork* frame : refused) {
    // The tokens its state holds: a generation publishes its history only
    // when it ends, and its anchor is not processed yet.
    const std::size_t gen_sum = frame->rendered.tokens().size() + frame->generation.tokens.size();
    const std::size_t held = frame->generation_session != nullptr ? (gen_sum > 0 ? gen_sum - 1 : 0)
                                                                  : frame->branch.history().size();
    if (frame->wait == CapacityWait::kBlocked) {
      Say(log_, std::format("{}'s request in slot {} waits for conversation-state capacity at "
                            "{} tokens",
                            frame->model.name(), frame->slot, held));
    } else if (frame->error) {
      Say(log_, std::format("{}'s request in slot {} does not fit the state's capacity alone at "
                            "{} tokens: refused",
                            frame->model.name(), frame->slot, held));
    }
  }
  if (decision.preempt) {
    Preempt(*lane_->cohort[*decision.preempt]);
  }
}

void NodeBackend::PreemptForTest(api::CooperativeBackend::Work& work) {
  auto& frame = static_cast<ChatWork&>(work);
  frame.wait = CapacityWait::kPreempted;
  Preempt(frame);
  Rebalance();  // as once its peers finish: a lone member restarts
}

void NodeBackend::Preempt(ChatWork& frame) {
  // Its entry snapshot (R5b3) is capacity to relieve: dropped with any
  // capture owed. Begun again before its generation, the turn wants it
  // again (BeginChatGeneration); past its input's end, it publishes none.
  frame.model.DropEntrySnapshot(frame.branch);
  Status finished;
  if (frame.prompt_session != nullptr) {
    // Begun again, its prompt would reuse the rows this turn ran: the
    // turn's reuse (its usage's cached tokens, /metrics' hits) stays its
    // first session's.
    if (!frame.resume && !frame.continued && !frame.turn_reuse && frame.prompt_session->began())
      frame.turn_reuse = frame.prompt_session->reused();
    frame.prompt_session->Cancel();
    finished = frame.prompt_session->Finish();
    frame.prompt_session.reset();
  } else if (frame.generation_session != nullptr) {
    if (!frame.generation_session->done()) {
      frame.generation_session->Cancel();
    }
    finished = frame.generation_session->Finish();
    frame.generation_session.reset();
    if (finished) {
      if (frame.generation.stopped || frame.generation.tokens.size() >= frame.options.max_tokens) {
        // Complete: only its output is left to deliver, host-only work
        // that waits for no capacity (and is never begun again: Rebalance).
        frame.resume = false;
        frame.stage = frame.literal == nullptr ? ChatWork::Stage::kOutput : ChatWork::Stage::kDone;
        frame.wait = CapacityWait::kNone;
      } else {
        // The prompt and the generated tokens the state holds; the anchor
        // stays in frame.generation, already streamed.
        frame.resume_tokens.assign(frame.rendered.tokens().begin(), frame.rendered.tokens().end());
        if (frame.generation.tokens.size() > 1) {
          frame.resume_tokens.insert(frame.resume_tokens.end(), frame.generation.tokens.begin(),
                                     frame.generation.tokens.end() - 1);
        }
        (void)frame.FundTokens(true);
        frame.resume = true;
        frame.stage = ChatWork::Stage::kPrompt;
      }
    }
  }
  if (!finished) {
    frame.error = Failure(500, "the request could not release its state: " + finished.error());
    return;
  }
  const std::size_t held = frame.branch.history().size();
  // Spill, not clear: its state written to its slot's spill file and
  // restored exactly when it begins again, so it continues as if never
  // set aside (Llm::SpillSetAside). A resume part rebuilt (its history a
  // prefix of what it rebuilds) spills too: its restart restores that
  // prefix and prefills only the rest (ReusePrompt's live prefix). Only a
  // state that cannot be spilled is cleared, and then rebuilt by prefill.
  // Waiting to begin again, it is paused (M6 S2) from here, once its state
  // is spilled or cleared, until Rebalance restarts it.
  const auto pause = [&frame] {
    if (frame.wait == CapacityWait::kPreempted) frame.preempted_at = Clock::now();
  };
  if (frame.model.SpillSetAside(frame.branch)) {
    pause();
    Say(log_, std::format("{}'s request in slot {} set aside for its peers: its state spilled "
                          "at {} tokens, restored when they finish",
                          frame.model.name(), frame.slot, held));
    return;
  }
  if (auto cleared = frame.branch.Clear(); !cleared) {
    frame.error = Failure(500, "the request could not release its state: " + cleared.error());
    return;
  }
  pause();
  Say(log_, std::format("{}'s request in slot {} released its state at {} tokens for its "
                        "peers; it is rebuilt when they finish",
                        frame.model.name(), frame.slot, held));
}

void NodeBackend::Rebalance() {
  Cohort cohort = Snapshot();
  const auto restart = NextRestart(cohort);
  Apply(cohort);
  if (!restart) {
    return;
  }
  ChatWork& frame = *lane_->cohort[*restart];
  if (frame.preempted_at) {  // its pause ends (M6 S2)
    frame.exchange.Preempted(
        std::chrono::duration<double>(Clock::now() - *frame.preempted_at).count());
    frame.preempted_at.reset();
  }
  if (frame.stage != ChatWork::Stage::kPrompt || frame.prompt_session != nullptr) {
    // Only output left to deliver (or nothing): never begun again, which
    // would generate a reply already sent. It is runnable as it is.
    return;
  }
  // A generation set aside resumes from its spilled state: its prompt
  // only restores it (BeginPrompt's `resume`).
  auto prompt = WorkPrompt(frame);
  if (!prompt) {
    frame.error = prompt.error() == kMediaMetadataRefusal
                      ? Failure(503, "the request could not begin again: " + prompt.error(),
                                "capacity_refused")
                      : Failure(500, "the request could not begin again: " + prompt.error());
    return;
  }
  frame.prompt_session = std::move(*prompt);
  frame.stage = ChatWork::Stage::kPrompt;
}

std::expected<void, std::string> NodeBackend::HangCohort(std::string_view what) {
  lane_->hang_reset = true;
  std::size_t members = 0;
  for (ChatWork* frame : lane_->cohort) {
    if (frame != nullptr && !frame->retired) {
      frame->error = HungFailure();
      ++members;
    }
  }
  selected_prompt_ = nullptr;
  selected_prefill_count_ = 0;
  selected_decode_.clear();
  Say(log_, std::format("hang recovery, rung 2 (reset the model in place): {} failed after its "
                        "hung work was cancelled; its {} requests fail, and {} is reset once "
                        "they retire and the cancellation drained",
                        what, members, lane_->model != nullptr ? lane_->model->name() : ""));
  return {};
}

std::optional<api::Error> NodeBackend::FitMedia(const VisionLlm& model, const ChatPrompt& rendered,
                                                std::vector<VisionImage>& images,
                                                std::vector<std::vector<float>>& rows,
                                                std::vector<Llm::PromptMedia>& media,
                                                MemoryCharge& charge,
                                                const std::function<bool()>& cancelled) {
  return FitChatImages(model, rendered, *memory_, images, rows, media, charge, cancelled);
}

std::optional<api::Error> NodeBackend::SubmitMedia(ChatWork& frame, const VisionLlm& model) {
  // Planned and charged here, on the driver (a charge may grow the grant
  // through the reclaim order): the fitted frames' pixels and rows for the
  // request's life, the largest decode's peak until the fit is done.
  auto plan = PlanChatImages(model, frame.rendered, *memory_);
  if (!plan) return std::move(plan.error());
  if (!frame.media_charge.Add(*memory_, plan->held))
    return api::MemoryRefusal(*memory_, plan->held, "the request's images");
  if (!frame.media_decode.Add(*memory_, plan->peak)) {
    frame.media_charge.Reset();
    return api::MemoryRefusal(*memory_, plan->peak, "decoding a video");
  }
  frame.media_plan = std::move(*plan);
  if (media_worker_ == nullptr) media_worker_ = std::make_unique<MediaWorker>(kCohortSlots);
  // The job reads the frame's rendering and plan and writes its media
  // storage, none of which the driver touches until the job is done; the
  // frame outlives it (Retire waits for it).
  ChatWork* member = &frame;
  auto job =
      std::make_shared<MediaWorker::Job>([&model, member](const std::function<bool()>& cancelled) {
        return FitPlannedImages(model, member->rendered, member->media_plan, member->media_images,
                                member->media_rows, member->media, cancelled);
      });
  if (!media_worker_->Submit(job)) {
    frame.media_charge.Reset();
    frame.media_decode.Reset();
    return Failure(503, "the media worker has no room for another video", "capacity_refused");
  }
  frame.media_job = std::move(job);
  return std::nullopt;
}

bool NodeBackend::DecodingMedia(const api::CooperativeBackend::Work& work) {
  const auto* frame = dynamic_cast<const ChatWork*>(&work);
  return frame != nullptr && frame->stage == ChatWork::Stage::kMedia &&
         frame->media_job != nullptr && !frame->media_job->done();
}

bool NodeBackend::AwaitingMedia(const api::CooperativeBackend::Work& work) {
  const auto* frame = dynamic_cast<const ChatWork*>(&work);
  return frame != nullptr && frame->stage == ChatWork::Stage::kMedia;
}

void NodeBackend::CollectFittedMedia() {
  for (ChatWork* frame : lane_->cohort) {
    if (frame == nullptr || frame->stage != ChatWork::Stage::kMedia || frame->media_job == nullptr)
      continue;
    if (!frame->media_job->done()) {
      // A member that ended stops its decode at the next packet.
      if (frame->terminal() || !frame->exchange.Continue()) frame->media_job->Cancel();
      continue;
    }
    const auto job = std::move(frame->media_job);
    frame->media_decode.Reset();
    if (frame->terminal()) continue;  // retired as it ended
    if (job->result()) {
      frame->error = *job->result();
      continue;
    }
    frame->media_pending = true;
    if (auto failed = BeginWork(*frame)) frame->error = std::move(*failed);
  }
}

std::optional<api::Error> NodeBackend::BeginWork(ChatWork& frame) {
  const bool output_only =
      frame.literal == nullptr &&
      (frame.generation.stopped || frame.generation.tokens.size() >= frame.options.max_tokens);
  if (output_only) {
    frame.stage = ChatWork::Stage::kOutput;
    frame.resume = false;
    frame.output_only = true;
    return std::nullopt;
  }
  auto prompt = WorkPrompt(frame);
  if (!prompt) {
    return prompt.error() == kMediaMetadataRefusal
               ? Failure(503, "the prompt could not be admitted: " + prompt.error(),
                         "capacity_refused")
               : Failure(500, "the prompt could not be admitted: " + prompt.error());
  }
  frame.prompt_session = std::move(*prompt);
  frame.stage = ChatWork::Stage::kPrompt;
  return std::nullopt;
}

Status NodeBackend::EncodePendingMedia() {
  auto* vision = dynamic_cast<VisionLlm*>(lane_->model);
  std::vector<ChatWork*> members;
  std::vector<const VisionImage*> images;
  for (ChatWork* frame : lane_->cohort) {
    if (frame == nullptr || !frame->media_pending || frame->terminal()) continue;
    members.push_back(frame);
    for (const auto& image : frame->media_images) images.push_back(&image);
  }
  if (members.empty()) return {};
  const auto fail = [&](std::string what, int status = 500) -> Status {
    for (ChatWork* frame : members) {
      frame->media_pending = false;
      frame->error = Failure(status, "the request's images could not be encoded: " + what,
                             status == 503 ? "capacity_refused" : "");
    }
    return std::unexpected(std::move(what));
  };
  if (vision == nullptr || !server_.LaneReady(*lane_->model))
    return fail("the vision model is not resident");
  // Under the cohort's lease (its peers' state and the LLM's weights kept
  // leased beside the encoder's stages; VisionLlm::Encode). A refusal for
  // room is clean: the node's reclaim order frees what the encoder fell
  // short and it runs again (below); still refused, these members alone
  // fail (503: a retry may fit), never their peers.
  const auto go_on = [&] {
    return base::Pulse() && std::ranges::any_of(members, [](const ChatWork* f) {
             return !f->cancelled && f->exchange.Continue();
           });
  };
  auto encoded = vision->Encode(images, go_on);
  if (!encoded && vision->geometry_refused()) {
    // A dynamic geometry's image of a size the installed graphs are not:
    // its graphs install only without a lease on the stream. The cohort's
    // lease ends at this completed unit (the fence proving its jobs
    // retired), the images encode under their own leases, and the next
    // selection leases the cohort again (SelectCohort), paging back what
    // the encoder's room took.
    auto retired = server_.RetireRequestBranches(*lane_->model, true);
    if (!retired.result) return fail(retired.result.error());
    encoded = vision->Encode(images, go_on);
  }
  // Refused for room: relieved and encoded again as on the serial path
  // (NodeBackend::Complete's media encoding).
  for (bool first = true;
       !encoded && vision->capacity_refused() && (first || vision->install_refused_for_room());
       first = false) {
    const std::uint64_t needed = vision->encoder_bytes();
    if (server_.RelieveRefusedState(needed, kEncoderRefused) < needed) break;
    encoded = vision->Encode(images, go_on);
  }
  if (!encoded) {
    if (vision->capacity_refused()) return fail(encoded.error(), 503);
    return fail(encoded.error());
  }
  std::size_t enc_at = 0;
  for (ChatWork* frame : members) {
    const std::size_t n_img = frame->media_images.size();
    if (enc_at + n_img > encoded->size()) return fail("the encoder returned another batch");
    if (auto err = service_detail::AssignEncodedMedia(std::span(*encoded).subspan(enc_at, n_img),
                                                      frame->media_images, frame->media_rows))
      return fail(*err);
    enc_at += n_img;
    frame->media_pending = false;
  }
  return {};
}

void NodeBackend::AdmitRetention(Llm& model, Llm::Branch& branch, const api::ChatRequest& request,
                                 const ChatPrompt& rendered, bool literal,
                                 const api::Yielded* resume, const api::Arrival* arrival,
                                 TurnRetention& record) {
  // An offer is this admission's alone (R5b2b): none left on the branch
  // by another request reaches this one's prompt.
  model.OfferEntry(branch, 0, {}, 0, 0);
  model.WantPrefixEntry(branch, 0, 0);
  model.WantScopedSnapshot(branch, 0, 0);
  model.WantEntrySnapshot(branch, 0);
  record.snapshot_room = 0;
  ServingRetention* retention = server_.retention_entries();
  if (retention == nullptr) return;
  // A snapshot contract's entry is its state at the input's end, taken
  // after the first token (R5b3) for a turn that publishes, within the
  // retained-state cap (one past it would be refused at publication).
  const auto snapshot_room = [&](RequestId id) -> std::uint64_t {
    return model.SnapshotEntries() && retention->Publishes(id) ? retention->retained_cap() : 0;
  };
  if (resume != nullptr) {
    // A resumption continues its one admission (its lookup counted once,
    // its record covered by any close or compaction since): the record its
    // yield parked, if it was tracked at all.
    if (auto parked = retention->Unpark(resume)) {
      record.id = parked->id;
      record.handle = std::move(parked->handle);
      record.snapshot_room = snapshot_room(parked->id);
      if (model.PrefixEntriesSupported() && retention->CanPublishPrefix(parked->id)) {
        model.WantPrefixEntry(branch, parked->id, retention->min_prefix_tokens());
      }
    }
    return;
  }
  // Literal prompts report no reuse, and a request with non-text input
  // neither creates nor uses entries (D-055 "Identity"); its arrival's
  // record (which applied any compaction signal it carried) ends.
  if (literal || !rendered.media_first.empty()) {
    if (arrival != nullptr) retention->Forget(arrival);
    return;
  }
  // No snapshot restore point outlives its turn checkpoint into a lookup.
  server_.VerifyRetentionEntries();
  std::optional<Affinity> affinity;
  if (!request.claude_session_id.empty()) {
    affinity = retention->HashAffinity(
        request.claude_session_id, request.claude_agent_id.empty()
                                       ? std::nullopt
                                       : std::optional<std::string_view>(request.claude_agent_id));
  }
  if (request.context_compacted && affinity && arrival == nullptr) {
    server_.ReleaseSpilledBranches(request.principal_scope, affinity, 0);
  }
  auto admitted = retention->Admit(TrackedRequest{.domain = model.PrefixDomainFor(),
                                                  .scope = request.principal_scope,
                                                  .tokens = rendered.tokens(),
                                                  .affinity = affinity,
                                                  .mode = request.retain,
                                                  .context_compacted = request.context_compacted},
                                   arrival, RetentionClock::now());
  if (!admitted) {
    Say(log_, std::format("{}: retention lookup: {}", model.name(), admitted.error()));
    return;
  }
  record.id = admitted->id;
  record.handle = std::move(admitted->handle);
  record.snapshot_room = snapshot_room(admitted->id);
  if (model.PrefixEntriesSupported() && retention->CanPublishPrefix(admitted->id)) {
    model.WantPrefixEntry(branch, admitted->id, retention->min_prefix_tokens());
  }
  if (model.ScopedSnapshotsSupported() && record.snapshot_room != 0 &&
      retention->CanPublishScopedSnapshot(admitted->id)) {
    model.WantScopedSnapshot(branch, admitted->id, retention->min_prefix_tokens());
  }
  // A hit whose claim holds the entry's whole state is offered to the
  // prompt's reuse as a fork (R5b2b); anything closer it finds wins.
  const auto& hit = admitted->lookup.hit;
  if (hit && admitted->own && hit->state != 0) {
    model.OfferEntry(branch, hit->state, rendered.tokens(), std::min(hit->reuse, admitted->count),
                     admitted->count, 0, admitted->stage_counts);
  } else if (hit && admitted->spilled != 0 && model.has_entry_store()) {
    // Its state on the entry store (R5b2c): restored into the branch.
    model.OfferEntry(branch, 0, rendered.tokens(), std::min(hit->reuse, admitted->count),
                     admitted->count, admitted->spilled, admitted->stage_counts);
  }
}

void NodeBackend::RetireRetention(Llm& model, Llm::Branch& branch, const ChatPrompt& rendered,
                                  bool output_only, TurnRetention& record, bool publishes,
                                  const std::shared_ptr<api::Yielded>& yielded) {
  if (!record.id) {
    model.DropEntrySnapshot(branch);
    return;
  }
  const RequestId id = *std::exchange(record.id, std::nullopt);
  ServingRetention* retention = server_.retention_entries();
  if (retention == nullptr) {
    model.DropEntrySnapshot(branch);
    return;
  }
  if (yielded != nullptr) {
    // Its entry snapshot (R5b3) goes (the yield makes room for another
    // model): a turn resumed past its input's end publishes none.
    model.DropEntrySnapshot(branch);
    // Not retired: tracked while its continuation waits to resume.
    retention->Park({.id = id, .handle = std::exchange(record.handle, std::nullopt)}, yielded);
    return;
  }
  // A turn that did not complete publishes nothing and releases nothing.
  if (!publishes) {
    model.DropEntrySnapshot(branch);
    retention->Drop(id);
    return;
  }
  // The entry's history is the branch's: it must begin with the request's
  // whole input, so the state published is this conversation's. An
  // output-only turn ran no native work: its branch (a cohort's: any free
  // one its history matched best; a serial turn's: the default branch, as
  // the last request left it) holds no state of its own, and publishes
  // nothing.
  const auto& history = branch.history();
  const std::vector<std::int32_t>& input = rendered.tokens();
  const std::size_t input_end = input.size();
  const bool own = !output_only && !input.empty() && history.size() >= input_end &&
                   std::ranges::equal(input, std::span(history).first(input_end));
  RestorePoints restore = model.RestorePointsFor(branch);
  // A snapshot contract's entry taken at the input's end (R5b3) holds its
  // whole state there, its one restore point, resting on no branch.
  // A one-token turn never stepped: its capture is taken here (the state
  // still at its input's end), as its first decode step would have.
  if (own) model.CaptureEntrySnapshot(branch);
  std::optional<PublishedBlocks> snapshot =
      own ? model.TakeEntrySnapshot(branch, std::span(input)) : std::nullopt;
  // On snapshot models, if the input_end snapshot was dropped or refused under
  // memory pressure, drop the earlier stable_boundary_ snapshot too instead of
  // pinning VRAM (R5b3).
  const bool keep_scoped =
      own && retention->Publishes(id) &&
      (!model.SnapshotEntries() || (record.snapshot_room != 0 && snapshot.has_value()));
  if (!own) model.DropEntrySnapshot(branch);
  if (own && !keep_scoped) model.DropScopedEntrySnapshot(branch);
  if (snapshot) {
    restore = RestorePoints{
        .rule = RestorePoints::Rule::kSnapshots, .lowest_resume = 0, .snapshots = {input_end}};
  }
  // A continuation resumes where its input ended: a state that can only
  // resume at snapshots and has none there publishes nothing. A completed
  // turn that publishes nothing (a final or non-retaining one, or one
  // closed meanwhile, too) still retires: a final turn releases the tip it
  // continued (D-148), and nothing is claimed for it.
  const EntrySource source = model.SourceOf(branch);
  if (!own || (branch.spilled() && !snapshot) || restore.Resume(input_end) != input_end ||
      !retention->Publishes(id)) {
    if (own) model.DropScopedEntrySnapshot(branch);
    if (own && !retention->Publishes(id)) branch.clear_release();
    // An unpublished snapshot's claim ends with it (Retire drops it).
    PublishedBlocks unpublished;
    if (snapshot) unpublished = std::move(*snapshot);
    if (auto retired = retention->Retire(id, std::nullopt, source, std::move(unpublished),
                                         RetentionClock::now());
        !retired) {
      Say(log_, std::format("{}: a turn not retired: {}", model.name(), retired.error()));
    }
    return;
  }
  std::optional<PublishedBlocks> scoped_snapshot =
      keep_scoped ? model.TakeScopedEntrySnapshot(branch, std::span(input)) : std::nullopt;
  // The state's whole blocks are claimed in place (no copy); the rest of
  // the entry's state stays its branch's (R3e and R5 move it).
  PublishedBlocks blocks;
  if (snapshot) {
    blocks = std::move(*snapshot);
  } else if (auto published = model.PublishBlocks(branch); published) {
    blocks = std::move(*published);
  } else {
    Say(log_, std::format("{}: an entry's blocks: {}", model.name(), published.error()));
  }
  // Snapshot restore points rest on the branch's turn checkpoints, the
  // endpoint on its live state unless a checkpoint is there too; each ends
  // the entry when it goes (ServingRetention::Verify).
  if (restore.rule == RestorePoints::Rule::kSnapshots && !blocks.own) {
    const std::vector<SnapshotBacking> backings = Llm::SnapshotBackings(branch);
    for (const std::size_t at : restore.snapshots) {
      auto backing = std::ranges::find_if(backings, [&](const SnapshotBacking& b) {
        return b.position == at && b.created != SnapshotBacking::kLive;
      });
      if (backing == backings.end()) {
        backing = std::ranges::find(backings, at, &SnapshotBacking::position);
      }
      if (backing != backings.end()) blocks.snapshots.push_back(*backing);
    }
  }
  const auto release_key = retention->ReleaseKeyOf(id);
  if (release_key) {
    branch.set_release(Llm::Branch::BranchRelease{.scope = release_key->scope,
                                                  .affinity = release_key->affinity,
                                                  .lineage = release_key->lineage});
  }
  const RetentionClock::time_point now = RetentionClock::now();
  retention->set_retained_cap(server_.RetainedCap(), now);
  if (scoped_snapshot) {
    const std::size_t count = scoped_snapshot->count;
    RestorePoints scoped_restore{
        .rule = RestorePoints::Rule::kSnapshots, .lowest_resume = 0, .snapshots = {count}};
    if (auto pub = retention->PublishScopedSnapshot(id, std::span(input).first(count),
                                                    std::move(scoped_restore), source,
                                                    std::move(*scoped_snapshot), now);
        !pub) {
      Say(log_, std::format("{}: a scoped snapshot not published: {}", model.name(), pub.error()));
    }
  }
  auto retired = retention->Retire(
      id,
      Continuation{.publication = {.tokens = history, .restore = std::move(restore), .state = 0},
                   .input_end = input_end},
      source, std::move(blocks), now);
  if (!retired) {
    Say(log_, std::format("{}: an entry not published: {}", model.name(), retired.error()));
  }
}

void NodeBackend::Arrived(const std::shared_ptr<const api::Arrival>& arrival) {
  ServingRetention* retention = server_.retention_entries();
  if (retention == nullptr) return;
  // Its model is not known before its body is parsed: a chat turn is
  // admitted from this record on either path (a cohort's Start, the serial
  // SerialChat, M6 B2c); a request neither admits (another model kind,
  // refused) leaves its record to its owner's end.
  std::optional<Affinity> affinity;
  if (!arrival->claude_session_id.empty()) {
    affinity =
        retention->HashAffinity(arrival->claude_session_id,
                                arrival->claude_agent_id.empty()
                                    ? std::nullopt
                                    : std::optional<std::string_view>(arrival->claude_agent_id));
  }
  if (arrival->context_compacted && affinity) {
    server_.ReleaseSpilledBranches(arrival->scope, affinity, 0);
  }
  retention->Track(ArrivingRequest{.scope = arrival->scope,
                                   .affinity = affinity,
                                   .mode = arrival->retain,
                                   .context_compacted = arrival->context_compacted},
                   arrival, RetentionClock::now());
}

void NodeBackend::CloseContinuation(std::string_view scope, std::string_view handle) {
  if (ServingRetention* retention = server_.retention_entries()) {
    const auto lineage = retention->OpenHandle(scope, handle);
    retention->Close(scope, handle, RetentionClock::now());
    if (lineage) server_.ReleaseSpilledBranches(scope, std::nullopt, *lineage);
  }
}

}  // namespace llmp::runtime::service_detail
