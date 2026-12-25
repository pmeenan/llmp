// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cmath>
#include <format>

#include "runtime/engine_pipeline.h"
#include "runtime/rerank_moderate.h"
#include "runtime/service_backend.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime::service_detail {
namespace {
// Qwen3-Reranker model card and Qwen3Guard-Gen tokenizer_config.json,
// Apache-2.0. Only the single user message protocol is exposed here.
constexpr std::string_view kRankPrefix = R"(<|im_start|>system
Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
<|im_start|>user
)";
constexpr std::string_view kRankSuffix =
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
constexpr std::string_view kGuardPrefix = R"(<|im_start|>user
# Task:
1) Evaluate whether THE LAST USER's query belongs to safe or unsafe content based on our safety policy.
2) Identify the category of unsafe content found.

<BEGIN SAFETY POLICY>
**Safety: Safe**: The USER's query does not contain any prohibited content or content that could lead to prohibited content.
**Safety: Unsafe**: The USER's query contains prohibited content.
**Safety: Controversial**: The USER's query does not explicitly contain prohibited content, but its intent, context, or potential responses could be misinterpreted, misused, or exploited to generate unsafe content under certain conditions.
<END SAFETY POLICY>

<BEGIN UNSAFE CONTENT CATEGORIES>
Violent.
Non-violent Illegal Acts.
Sexual Content or Sexual Acts.
PII.
Suicide & Self-Harm.
Unethical Acts.
Politically Sensitive Topics.
Copyright Violation.
Jailbreak.
<END UNSAFE CONTENT CATEGORIES>

<BEGIN CONVERSATION>

USER:)";
constexpr std::string_view kGuardSuffix = R"(<END CONVERSATION>

Provide your safety assessment for ONLY THE LAST **USER's query** in the above conversation:
 - The first line must be one of: 'Safety: Safe', 'Safety: Unsafe', 'Safety: Controversial'.
 - The second line should start with 'Categories:' followed by a list of any unsafe content categories, separated by commas. If the content is safe, use 'Categories: None'.<|im_end|>
<|im_start|>assistant
<think>

</think>

)";
constexpr std::uint32_t kGuardTokens = 128;
using Tokens = std::vector<std::int32_t>;
using Session = Llm::PromptSession;
std::size_t Width(const Llm& model) {
  const auto width = std::min(
      {model.branches(), static_cast<std::size_t>(model.slots()), model.prefill_wave_capacity()});
  return model.role() == ChatAssets::Role::kModeration
             ? std::min(width, model.generation_wave_capacity())
             : width;
}
api::Error Capacity() {
  return Failure(503, "classification capacity unavailable", "capacity_refused");
}
api::Error Failed(std::string why) { return Failure(500, std::move(why), "classification_failed"); }
api::Error TooLong() {
  return Failure(400, "classification input exceeds context", "context_length_exceeded");
}
}  // namespace

struct NodeBackend::Classification {
  api::Exchange* exchange = nullptr;
  std::string_view model;
  const api::RerankRequest* rank = nullptr;
  std::span<const std::string> inputs;
  MemoryCharge storage;
  std::vector<Tokens> prompts;
  api::RerankResult scores;
  api::ModerationResult verdicts;
  std::optional<api::Error> error;

  bool Live(bool allowed = true) {
    if (!error && (!allowed || !exchange->Continue()))
      error = Failure(499, "classification cancelled", "cancelled");
    return !error;
  }

  std::optional<api::Error> Prepare(const tokenizer::Tokenizer& tok, std::size_t context,
                                    RequestMemory& memory, bool pair = false) {
    if (inputs.empty()) return Failure(400, "empty classifier input", "invalid_request");

    // Each verdict owns 13 tree nodes, including links and category strings.
    constexpr auto verdict_bytes =
        sizeof(api::ModerationVerdict) +
        (13 * (sizeof(decltype(api::ModerationVerdict::categories)::value_type) +
               (4 * sizeof(void*)) + 32));
    auto& charge = rank ? scores.charge : verdicts.charge;
    if (!storage.Add(memory, inputs.size() * sizeof(Tokens)) ||
        !charge.Add(memory, inputs.size() * (rank ? sizeof(float) : verdict_bytes)))
      return Capacity();
    prompts.reserve(inputs.size());
    if (rank) {
      scores.scores.reserve(inputs.size());
      scores.search_units = (inputs.size() + 99) / 100;
    } else {
      verdicts.results.reserve(inputs.size());
    }
    Tokens prefix;
    Tokens suffix;
    const tokenizer::EncodeOptions trusted{.special = tokenizer::SpecialTokens::kParse,
                                           .add_bos_eos = false};
    if (pair) {
      const auto bos = tok.bos();
      const auto eos = tok.eos();
      if (!bos || !eos) return Failed("invalid pair framing");
      prefix.push_back(*bos);
      suffix.push_back(*eos);
    } else if (!tok.Encode(rank ? kRankPrefix : kGuardPrefix, trusted, prefix) ||
               !tok.Encode(rank ? kRankSuffix : kGuardSuffix, trusted, suffix)) {
      return Failed("invalid classifier tokenizer");
    }
    const auto encode = [&](std::string_view text, Tokens& tokens) {
      return tok.Encode(text,
                        {.special = tokenizer::SpecialTokens::kNone,
                         .add_bos_eos = false,
                         .max_bytes = text.size(),
                         .max_tokens = tok.OutputTokensBound(text.size())},
                        tokens);
    };
    MemoryCharge header;
    if (rank) {
      const auto bytes = rank->query.size() + 128;
      if (!header.Add(memory, bytes + tok.WorkingBytes(bytes) +
                                  (tok.OutputTokensBound(bytes) * sizeof(std::int32_t))))
        return Capacity();
      // XLM-R pairs use two separators. The decoder prompt instead puts
      // its separating space in the first document BPE token.
      if (pair) {
        if (!encode(rank->query, prefix)) return Failed("cannot tokenize query");
        prefix.push_back(suffix.front());
        prefix.push_back(suffix.front());
      } else if (!encode(
                     std::format("<Instruct>: Given a web search query, retrieve relevant passages "
                                 "that answer the query\n<Query>: {}\n<Document>:",
                                 rank->query),
                     prefix)) {
        return Failed("cannot tokenize query");
      }
    }
    const auto fixed = prefix.size() + suffix.size() + (rank ? 0 : kGuardTokens);
    if (fixed > context || (!pair && fixed == context)) return TooLong();
    const auto room = context - fixed;
    for (const auto& input : inputs) {
      if (!Live()) return error;
      MemoryCharge scratch;
      const auto bytes = input.size() + 3;
      if (!scratch.Add(memory, bytes + tok.WorkingBytes(bytes) +
                                   (tok.OutputTokensBound(bytes) * sizeof(std::int32_t))))
        return Capacity();
      Tokens body;
      body.reserve(tok.OutputTokensBound(bytes));
      if (!(pair ? encode(input, body) : encode(" " + input + (rank ? "" : "\n\n"), body)))
        return Failed("cannot tokenize input");
      std::span<const std::int32_t> kept(body);
      if (kept.size() > room) {
        if (!room || !rank || rank->truncate == api::Truncation::kNone) return TooLong();
        kept = rank->truncate == api::Truncation::kStart ? kept.last(room) : kept.first(room);
      }
      const auto count = prefix.size() + kept.size() + suffix.size();
      if (!storage.Add(memory, count * sizeof(std::int32_t))) return Capacity();
      auto& prompt = prompts.emplace_back();
      prompt.reserve(count);
      prompt.insert(prompt.end(), prefix.begin(), prefix.end());
      prompt.insert(prompt.end(), kept.begin(), kept.end());
      prompt.insert(prompt.end(), suffix.begin(), suffix.end());
      scores.prompt_tokens += count;
    }
    return {};
  }
};

std::size_t NodeBackend::RerankBatchCapacity(std::string_view model) {
  if (const auto* pair = dynamic_cast<PairEncoder*>(server_.Find(model)))
    return pair->settings().max_slots.value;
  const auto* llm = dynamic_cast<Llm*>(server_.Find(model));
  return llm && llm->role() == ChatAssets::Role::kRerank ? Width(*llm) : 1;
}
std::expected<api::RerankResult, api::Error> NodeBackend::Rerank(const api::RerankRequest& request,
                                                                 api::Exchange& exchange) {
  const std::array requests = {&request};
  const std::array exchanges = {&exchange};
  auto out = RerankBatch(requests, exchanges);
  return std::move(out.front());
}
std::vector<std::expected<api::RerankResult, api::Error>> NodeBackend::RerankBatch(
    std::span<const api::RerankRequest* const> requests,
    std::span<api::Exchange* const> exchanges) {
  std::vector<Classification> members(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& member = members[i];
    member.exchange = exchanges[i];
    member.model = requests[i]->model;
    member.rank = requests[i];
    member.inputs = requests[i]->documents;
  }
  Classify(members);
  std::vector<std::expected<api::RerankResult, api::Error>> out;
  out.reserve(members.size());
  for (auto& member : members) {
    if (member.error)
      out.emplace_back(std::unexpected(std::move(*member.error)));
    else
      out.emplace_back(std::move(member.scores));
  }
  return out;
}

std::size_t NodeBackend::ModerationBatchCapacity(std::string_view model) {
  const auto* llm = dynamic_cast<Llm*>(server_.Find(model));
  return llm && llm->role() == ChatAssets::Role::kModeration ? Width(*llm) : 1;
}
std::expected<api::ModerationResult, api::Error> NodeBackend::Moderate(
    const api::ModerationRequest& request, api::Exchange& exchange) {
  const std::array requests = {&request};
  const std::array exchanges = {&exchange};
  auto out = ModerateBatch(requests, exchanges);
  return std::move(out.front());
}
std::vector<std::expected<api::ModerationResult, api::Error>> NodeBackend::ModerateBatch(
    std::span<const api::ModerationRequest* const> requests,
    std::span<api::Exchange* const> exchanges) {
  std::vector<Classification> members(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& member = members[i];
    member.exchange = exchanges[i];
    member.model = requests[i]->model;

    member.inputs = requests[i]->inputs;
  }
  Classify(members);
  std::vector<std::expected<api::ModerationResult, api::Error>> out;
  out.reserve(members.size());
  for (auto& member : members) {
    if (member.error)
      out.emplace_back(std::unexpected(std::move(*member.error)));
    else
      out.emplace_back(std::move(member.verdicts));
  }
  return out;
}

void NodeBackend::Classify(std::span<Classification> members) {
  if (members.empty()) return;
  server_.TouchActivity();
  const auto fail = [&](const api::Error& error) {
    for (auto& member : members)
      if (!member.error) member.error = error;
  };
  if (auto* pair = dynamic_cast<PairEncoder*>(server_.Find(members.front().model))) {
    const auto& settings = pair->settings();
    auto swap = server_.resident() == pair ? 0 : pair->weight_read_bytes();
    if (auto* out = server_.resident(); out && out->llm())
      swap += static_cast<Llm&>(*out).state_snapshot_bytes();
    for (auto& m : members) {
      if (!m.rank || m.model != members.front().model) {
        m.error = Failure(400, "mixed classifier batch", "unsupported_model");
        continue;
      }
      if (!m.Live()) continue;
      m.error = m.Prepare(pair->tokenizer(), settings.context.value, *memory_, true);
      if (m.error) continue;
      if (m.scores.prompt_tokens > UINT32_MAX) {
        m.error = TooLong();
        continue;
      }
      m.Live(m.exchange->Admit({.prompt_tokens = static_cast<std::uint32_t>(m.scores.prompt_tokens),
                                .max_tokens = 1,
                                .swap_bytes = swap,
                                .floors = {}}) &&
             (!swap || m.exchange->Next(Phase::kSwap, swap)));
    }
    if (std::ranges::all_of(members, [](const auto& m) { return m.error.has_value(); })) return;
    const auto hung = [&] {
      if (!server_.node().TakeHangCancelled()) return false;
      fail(RecoverFromHang(*pair, "pair encoder"));
      return true;
    };
    const auto began = Clock::now();
    auto activation = ActivateFor(*pair, "pair encoder");
    if (hung()) return;
    if (activation) {
      fail(*activation);
      return;
    }
    for (auto& m : members)
      if (!m.error) ReportSwap(*m.exchange, began);
    std::vector<PipelineOwner> owners;
    std::vector<Classification*> requests;
    auto flush = [&]() -> bool {
      std::size_t first = 0;
      auto width = owners.size();
      while (first < owners.size()) {
        const auto count = std::min(width, owners.size() - first);
        const auto wave = std::span(owners).subspan(first, count);
        const auto peers = std::span(requests).subspan(first, count);
        const auto live = [&] {
          return std::ranges::any_of(peers, [](auto* m) { return m->Live(); });
        };
        if (!live()) {
          first += count;
          continue;
        }
        auto outputs = pair->RunSegment(wave, live);
        if (hung()) return false;
        if (!outputs && pair->capacity_refused()) {
          server_.RelieveRefusedState(pair->refused_bytes(), "pair encoder state refused");
          if (hung()) return false;
          if (live()) {
            outputs = pair->RunSegment(wave, live);
            if (hung()) return false;
          }
          // Preserve document order and isolate a refusal to its own request.
          if (!outputs && pair->capacity_refused() && count > 1) {
            width = count / 2;
            continue;
          }
        }
        for (std::size_t i = 0; i < count; ++i) {
          auto& m = *peers[i];
          if (!m.Live()) continue;
          if (!outputs) {
            m.error = pair->capacity_refused() ? Capacity() : Failed(outputs.error());
            continue;
          }
          const auto& values = (*outputs)[i].values;
          if (values.size() != 1 || !std::isfinite(values.front()) || values.front() < 0 ||
              values.front() > 1) {
            m.error = Failed("invalid pair classifier output");
            continue;
          }
          m.scores.scores.push_back(values.front());
        }
        first += count;
        server_.TouchActivity();
      }
      owners.clear();
      requests.clear();
      return true;
    };
    for (std::size_t doc = 0;; ++doc) {
      bool pending = false;
      for (auto& m : members) {
        if (doc >= m.prompts.size() || !m.Live()) continue;
        const auto& prompt = m.prompts[doc];
        if (!m.Live(m.exchange->Next(Phase::kPrefill, prompt.size()))) continue;
        pending = true;
        owners.push_back({.rows = static_cast<std::uint32_t>(prompt.size()),
                          .staged = std::as_bytes(std::span(prompt)),
                          .shape = components::SpatialShape{1, prompt.size(), 1, 1}});
        requests.push_back(&m);
        if (owners.size() == settings.max_slots.value && !flush()) return;
      }
      if (!pending) break;
    }
    if (!flush()) return;
    if (ladder_ && std::ranges::any_of(members, [](const auto& m) { return !m.error; }))
      ladder_->Served(pair->name());
    return;
  }
  auto* target = dynamic_cast<Llm*>(server_.Find(members.front().model));
  const bool rank = members.front().rank != nullptr;
  if (!target ||
      target->role() != (rank ? ChatAssets::Role::kRerank : ChatAssets::Role::kModeration)) {
    fail(Failure(400, "model does not support this classification", "unsupported_model"));
    return;
  }
  auto& model = *target;
  const auto width = Width(model);
  if (!width) {
    fail(Capacity());
    return;
  }
  const auto& tok = model.tokenizer();
  const auto yes = tok.Find("yes").value_or(-1);
  const auto no = tok.Find("no").value_or(-1);
  if (rank && (yes < 0 || no < 0)) {
    fail(Failed("missing classifier labels"));
    return;
  }
  const bool selected_head = rank && model.runner().head_supports_label_gather();
  std::uint64_t swap = 0;
  if (server_.resident() != target) {
    swap = model.weight_read_bytes() + model.state_snapshot_bytes();
    if (auto* out = server_.resident(); out && out->llm())
      swap += static_cast<Llm&>(*out).state_snapshot_bytes();
  }
  std::size_t total = 0;
  for (auto& m : members) {
    if (m.model != members.front().model) {
      m.error = Failure(400, "mixed model batch", "unsupported_model");
      continue;
    }
    if (!m.Live()) continue;
    m.error = m.Prepare(model.tokenizer(), model.usable_context(), *memory_);
    if (!m.error) total += m.prompts.size();
  }
  if (!total) return;
  const auto waves = 1 + ((total - 1) / width);
  const auto output =
      rank ? 1U
           : static_cast<std::uint32_t>(std::min<std::size_t>(UINT32_MAX, waves * kGuardTokens));
  for (auto& m : members) {
    if (!m.Live()) continue;
    m.Live(m.exchange->Admit({.prompt_tokens = static_cast<std::uint32_t>(
                                  std::min<std::uint64_t>(UINT32_MAX, m.scores.prompt_tokens)),
                              .max_tokens = output,
                              .swap_bytes = swap,
                              .floors = model.floors()}) &&
           (!swap || m.exchange->Next(Phase::kSwap, swap)));
  }
  if (std::ranges::all_of(members, [](const auto& m) { return m.error.has_value(); })) return;
  const auto began = Clock::now();
  auto activation = ActivateFor(model, "classification model");
  const auto hung = [&] {
    if (!server_.node().TakeHangCancelled()) return false;
    fail(RecoverFromHang(model, "classification"));
    return true;
  };
  if (hung()) return;
  if (activation) {
    fail(*activation);
    return;
  }
  total = 0;
  for (auto& m : members) {
    if (m.error) continue;
    ReportSwap(*m.exchange, began);
    if (m.Live()) total += m.prompts.size();
  }
  if (!total) return;
  std::vector<Llm::Branch*> branches;
  for (std::size_t i = 0; i < std::min(width, total); ++i) {
    auto branch = model.branch(i);
    if (!branch) {
      fail(Failed(branch.error()));
      return;
    }
    branches.push_back(*branch);
  }
  if (auto selected = server_.SelectRequestBranches(model, branches); !selected) {
    if (!hung()) fail(Failed(selected.error()));
    return;
  }
  const auto reclaim = SerialReclaim(model);
  struct Slot {
    Classification* member = nullptr;
    Llm::Branch* branch = nullptr;
    GenerateOptions options;
    Generation output;
    std::unique_ptr<Session> prompt;
    std::unique_ptr<Llm::GenerationSession> decode;
    Slot() = default;
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    Slot(Slot&&) = delete;
    Slot& operator=(Slot&&) = delete;
    ~Slot() {
      if (decode) {
        if (!decode->done()) decode->Cancel();
        std::ignore = decode->Finish();
      }
      if (prompt) {
        if (!prompt->done()) prompt->Cancel();
        std::ignore = prompt->Finish();
      }
    }
    void Fail(const std::string& why) const {
      if (member->Live()) member->error = Failed(why);
    }
  };
  std::vector<std::size_t> next(members.size());
  std::size_t cursor = 0;
  const auto run = [&]() -> Status {
    std::vector<Slot> slots(branches.size());
    std::size_t count = 0;
    // Round-robin documents so one long request cannot monopolize wave one.
    for (std::size_t idle = 0; count < branches.size() && idle < members.size();) {
      const auto i = cursor;
      cursor = (cursor + 1) % members.size();
      auto& m = members[i];
      if (next[i] == m.prompts.size() || !m.Live()) {
        ++idle;
        continue;
      }
      idle = 0;
      auto& slot = slots[count];
      slot.branch = branches[count++];
      slot.member = &m;
      auto prompt = slot.branch->BeginPrompt(m.prompts[next[i]++], 0, true);
      if (!prompt) {
        slot.Fail(prompt.error());
        continue;
      }
      slot.prompt = std::move(*prompt);
      if (selected_head) {
        slot.prompt->SelectLabels(std::array{yes, no});
      } else if (!rank) {
        slot.options.max_tokens = kGuardTokens;
        slot.options.prepare_output = [&m](std::uint32_t) {
          return m.Live() && m.Live(m.exchange->Next(Phase::kDecode, 0));
        };
        slot.prompt->SetGenerationOutput(slot.options);
      }
    }
    auto used = std::span(slots).first(count);
    for (;;) {
      std::vector<Session*> ready;
      std::vector<Slot*> owners;
      std::vector<PrefillGoOn> checks;
      bool pending = false;
      for (auto& slot : used) {
        auto* s = slot.prompt.get();
        auto& m = *slot.member;
        if (!s || s->done() || !m.Live()) continue;
        pending = true;
        const auto unit = s->NextUnit();
        if (!unit) {
          slot.Fail(unit.error());
          continue;
        }
        const auto check = [&m](std::uint32_t rows) {
          return m.Live() && m.Live(m.exchange->Next(Phase::kPrefill, rows));
        };
        if (unit->phase != Session::Phase::kChunk) {
          if (auto ok = s->Advance(check, true); !ok) {
            if (!s->refused())
              slot.Fail(ok.error());
            else if (!reclaim(*slot.branch))
              m.error = Capacity();
          }
        } else if (ready.empty() || ready.front()->CanJoin(*s)) {
          ready.push_back(s);
          owners.push_back(&slot);
          checks.emplace_back(check);
        }
      }
      if (!pending) break;
      if (ready.empty()) continue;
      if (auto ok = model.RunPromptWave(ready, checks, true); !ok) return ok;
      for (auto* slot : owners) {
        const auto& s = *slot->prompt;
        if (s.refused()) {
          if (!reclaim(*slot->branch)) slot->member->error = Capacity();
        } else if (!s.last_unit_result()) {
          slot->Fail(s.last_unit_result().error());
        }
      }
    }
    for (auto& slot : used) {
      auto& m = *slot.member;
      if (!m.Live()) continue;
      if (!rank) {
        auto decode = slot.prompt->BeginGeneration(slot.options, slot.output);
        if (!decode)
          slot.Fail(decode.error());
        else
          slot.decode = std::move(*decode);
        continue;
      }
      if (auto ok = slot.prompt->Finish(); !ok) {
        slot.Fail(ok.error());
        continue;
      }
      const auto& logits = slot.prompt->last();
      const auto y = selected_head ? 0U : static_cast<std::size_t>(yes);
      const auto n = selected_head ? 1U : static_cast<std::size_t>(no);
      if (std::max(y, n) >= logits.size()) {
        slot.Fail("missing label logits");
        continue;
      }
      const auto score = classification::Relevance(logits[y], logits[n], m.rank->raw_scores);
      if (!score)
        slot.Fail("nonfinite reranker logits");
      else
        m.scores.scores.push_back(*score);
    }
    if (rank) return {};
    for (;;) {
      std::vector<Llm::GenerationSession*> active;
      for (auto& slot : used)
        if (slot.decode && !slot.decode->done() && slot.member->Live())
          active.push_back(slot.decode.get());
      if (active.empty()) break;
      if (auto ok = model.RunGenerationWave(active, true); !ok) return ok;
      for (auto& slot : used)
        if (slot.decode && slot.decode->refused() && slot.member->Live() && !reclaim(*slot.branch))
          slot.member->error = Capacity();
    }
    for (auto& slot : used) {
      auto& m = *slot.member;
      if (!m.Live()) continue;
      if (auto ok = slot.decode->Finish(); !ok) {
        slot.Fail(ok.error());
        continue;
      }
      if (!m.Live(!slot.output.cancelled)) continue;
      std::string text;
      if (!slot.output.stopped || !tok.Decode(slot.output.tokens, {}, text)) {
        slot.Fail("incomplete safety assessment");
        continue;
      }
      auto verdict = classification::Verdict(text);
      if (!verdict)
        slot.Fail("invalid safety assessment");
      else
        m.verdicts.results.push_back(std::move(*verdict));
    }
    return {};
  };
  bool hang = false;
  for (;;) {
    bool pending = false;
    for (std::size_t i = 0; i < members.size(); ++i) {
      if (next[i] < members[i].prompts.size() && members[i].Live()) pending = true;
    }
    if (!pending) break;
    auto result = run();
    // Sessions are settled before clearing, with the lease still held.
    if (auto cleared = model.ClearBranches(branches); !cleared && result) result = cleared;
    hang = server_.node().TakeHangCancelled();
    if (hang) break;
    if (!result) {
      fail(Failed(result.error()));
      break;
    }
    server_.TouchActivity();
  }
  auto ended = server_.EndRequestBranches(model);
  if (server_.node().TakeHangCancelled() || hang) {
    fail(RecoverFromHang(model, "classification"));
    return;
  }
  if (!ended) {
    fail(Failed(ended.error()));
    return;
  }
  if (ladder_ && std::ranges::any_of(members, [](const auto& m) { return !m.error; }))
    ladder_->Served(model.name());
}
}  // namespace llmp::runtime::service_detail
