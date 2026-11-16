// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Dedicated long-prompt Qwen3.8 selected draft head speculative generation
// benchmark, manual, never CTest. Evaluates C1 (1536 prompt), C2 (1536/1280),
// and C4 (1536/1280/1280/1280) prompts across BF16 and Q4_1 draft heads.
// Usage: STORE TARGET DRAFTER|- NEW_SCRATCH ASSETS|- OWNERS PROMPT_FILE paid|control
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "runtime/serving.h"

namespace rt = llmp::runtime;

namespace {
constexpr std::uint32_t kContext = 2048, kChunk = 512, kGenerated = 32;
using Clock = std::chrono::steady_clock;

template <class T>
std::string Digest(const std::vector<T>& values) {
  return llmp::base::ToHex(llmp::base::Sha256{}.Update(std::as_bytes(std::span(values))).Finish());
}

std::expected<std::string, std::string> StateHash(rt::Server& server, rt::Llm& model,
                                                  std::uint32_t owner) {
  auto& node = server.node();
  auto& slots = model.runner().slots();
  constexpr std::uint64_t part_bytes = 1ULL << 20U;
  std::vector<llmp::catalog::ExtentId> staging;
  auto buffer = node.Pinned(part_bytes, 0, staging);
  if (!buffer) return std::unexpected(buffer.error());
  llmp::base::Sha256 hash;
  for (std::size_t stage = 0; stage < slots.stages(); ++stage) {
    for (const auto& range : slots.live(owner, stage).used_ranges()) {
      const std::array<std::uint64_t, 3> coordinates{stage, range.offset, range.bytes};
      hash.Update(std::as_bytes(std::span(coordinates)));
      for (std::uint64_t at = 0; at < range.bytes; at += part_bytes) {
        const llmp::engine::LiveState::Range part{.region = stage,
                                                  .offset = range.offset + at,
                                                  .bytes = std::min(part_bytes, range.bytes - at)};
        auto retired = llmp::engine::LiveState::CopyRetirement::kUnproven;
        const auto copied = slots.CopyState(owner, *buffer, std::span(&part, 1), true, &retired);
        if (retired == llmp::engine::LiveState::CopyRetirement::kUnproven) {
          node.KeepPinned(*buffer);
          return std::unexpected(copied ? "state copy did not retire" : copied.error());
        }
        if (!copied) {
          (void)node.FreePinned(*buffer);
          return std::unexpected(copied.error());
        }
        hash.Update(std::span(static_cast<const std::byte*>(*buffer), part.bytes));
      }
    }
  }
  if (auto freed = node.FreePinned(*buffer); !freed) return std::unexpected(freed.error());
  return llmp::base::ToHex(hash.Finish());
}

struct Owner {
  rt::Llm::Branch* branch = nullptr;
  std::vector<std::int32_t> input;
  rt::GenerateOptions options;
  rt::Generation output;
  std::unique_ptr<rt::Llm::PromptSession> prompt;
  std::unique_ptr<rt::Llm::GenerationSession> generation;
  ~Owner() {
    if (generation) {
      if (!generation->done()) generation->Cancel();
      (void)generation->Finish();
    }
    if (prompt) {
      prompt->Cancel();
      (void)prompt->Finish();
    }
  }
};

struct Observation {
  std::string tokens, history, head, prompt_state, generated_state, continued_state, continued_head;
  bool operator==(const Observation&) const = default;
};

struct Sample {
  double prefill = 0, decode = 0;
  std::vector<Observation> owners;
};

rt::Status Prefill(rt::Llm& model, std::span<Owner> owners, bool speculative) {
  for (;;) {
    bool pending = false;
    for (auto& owner : owners) {
      if (owner.prompt->done()) continue;
      pending = true;
      const auto next = owner.prompt->NextUnit();
      if (!next) return std::unexpected(next.error());
      if (speculative || next->phase != rt::Llm::PromptSession::Phase::kChunk) {
        if (auto step = owner.prompt->Advance(); !step) return step;
      }
    }
    if (!pending) return {};
    if (speculative) continue;
    std::array<rt::Llm::PromptSession*, 4> active{};
    std::array<rt::PrefillGoOn, 4> callbacks{};
    std::size_t count = 0;
    for (auto& owner : owners) {
      if (owner.prompt->done()) continue;
      const auto next = owner.prompt->NextUnit();
      if (!next) return std::unexpected(next.error());
      if (next->phase == rt::Llm::PromptSession::Phase::kChunk &&
          (count == 0 || active[0]->CanJoin(*owner.prompt)))
        active[count++] = owner.prompt.get();
    }
    if (count != 0) {
      if (auto step = model.RunPromptWave(std::span(active).first(count),
                                          std::span(callbacks).first(count));
          !step)
        return step;
      for (std::size_t i = 0; i < count; ++i)
        if (!active[i]->last_unit_result()) return active[i]->last_unit_result();
    }
  }
}

void Counts(std::string_view phase, const rt::Llm::Counts& a, const rt::Llm::Counts& b) {
  std::println(
      "counts phase={} joined_prefill_steps={} joined_prefill_rows={} joined_waves={} "
      "joined_units={} speculative_units={} drafted={} accepted={} discarded={} "
      "greedy_tokens={} head_rows={}",
      phase, b.joined_prefill_steps - a.joined_prefill_steps,
      b.joined_prefill_rows - a.joined_prefill_rows, b.joined_waves - a.joined_waves,
      b.joined_units - a.joined_units, b.speculative_units - a.speculative_units,
      b.drafted - a.drafted, b.accepted - a.accepted, b.discarded - a.discarded,
      b.greedy_tokens - a.greedy_tokens, b.head_rows - a.head_rows);
}

rt::Status Memory(rt::Server& server, rt::Llm& model, std::string_view phase) {
  auto stats = server.node().Stats();
  if (!stats) return std::unexpected(stats.error());
  std::uint64_t weight_bytes = 0, resident_weight_bytes = 0;
  auto weights = model.runner().weights();
  std::ranges::sort(weights);
  weights.erase(std::unique(weights.begin(), weights.end()), weights.end());
  const auto described = server.node().Call(
      [&]() -> rt::Status {
        for (const auto id : weights) {
          auto view = server.node().catalog().Describe(id);
          if (!view) return std::unexpected("cannot describe weight extent");
          weight_bytes += view->descriptor.size.value();
          if (view->state == llmp::catalog::ExtentState::kResident)
            resident_weight_bytes += view->descriptor.size.value();
        }
        return {};
      },
      "layout weight residency receipt");
  if (!described) return described;
  const auto& runner = model.runner();
  std::println(
      "memory phase={} required_activation={} required_pool={} rounded_activation={} "
      "rounded_pool={} weight_extent_bytes={} resident_weight_bytes={} "
      "catalog_boundary_bytes={}",
      phase, runner.activations_needed(), runner.pool_needed(), runner.activation_bytes(),
      runner.pool_bytes(), weight_bytes, resident_weight_bytes, stats->catalog_occupancy_bytes);
  return {};
}

std::expected<std::vector<std::vector<std::int32_t>>, std::string> LoadPrompts(
    const std::filesystem::path& path, unsigned width) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return std::unexpected("cannot open prompts file: " + path.string());
  std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  auto doc = llmp::base::json::Parse(content);
  if (!doc) return std::unexpected("invalid JSON in prompts file: " + doc.error().ToString());

  std::vector<std::vector<std::int32_t>> parsed_prompts;
  auto root = doc->root();
  if (root.is_object()) {
    if (auto dec = root.find("decode"); dec && dec->is_array()) {
      for (std::size_t i = 0; i < dec->size(); ++i) {
        auto item = dec->at(i);
        if (item.is_object()) {
          if (auto ids = item.find("prompt_token_ids"); ids && ids->is_array()) {
            std::vector<std::int32_t> cur;
            cur.reserve(ids->size());
            for (std::size_t j = 0; j < ids->size(); ++j) {
              if (auto val = ids->at(j).int64()) cur.push_back(static_cast<std::int32_t>(*val));
            }
            parsed_prompts.push_back(std::move(cur));
          }
        }
      }
    }
  } else if (root.is_array()) {
    std::vector<std::int32_t> cur;
    cur.reserve(root.size());
    for (std::size_t j = 0; j < root.size(); ++j) {
      if (auto val = root.at(j).int64()) cur.push_back(static_cast<std::int32_t>(*val));
    }
    parsed_prompts.push_back(std::move(cur));
  }
  if (parsed_prompts.empty()) return std::unexpected("no prompt token IDs found in file");

  std::vector<std::vector<std::int32_t>> prompts(width);
  for (unsigned i = 0; i < width; ++i) {
    if (i < parsed_prompts.size()) {
      prompts[i] = parsed_prompts[i];
    } else {
      prompts[i] = parsed_prompts[0];
    }
    // C1: 1536 prompt tokens.
    // C2/C4: Owner 0 is 1536, owners 1..width-1 are 1280 tokens.
    if (i == 0) {
      if (prompts[i].size() > 1536) prompts[i].resize(1536);
    } else {
      if (prompts[i].size() > 1280) prompts[i].resize(1280);
    }
  }
  return prompts;
}

std::expected<Sample, std::string> Run(rt::Server& server, rt::Llm& model, unsigned width,
                                       const std::vector<std::vector<std::int32_t>>& input_prompts,
                                       bool speculative, bool control, bool device) {
  std::array<Owner, 4> storage;
  auto owners = std::span(storage).first(width);
  Sample result;
  result.owners.resize(width);
  const auto finite = [&](const std::vector<float>& row) {
    return row.size() == model.logit_width() &&
           std::ranges::all_of(row, [](float x) { return std::isfinite(x); });
  };
  for (unsigned i = 0; i < width; ++i) {
    auto branch = model.branch(i);
    if (!branch) return std::unexpected(branch.error());
    auto& owner = owners[i];
    owner.branch = *branch;
    if (auto cleared = owner.branch->Clear(); !cleared) return std::unexpected(cleared.error());
    owner.input = input_prompts[i];
    owner.options.max_tokens = kGenerated;
    owner.options.stop = false;
  }
  server.memory().Reset();
  const auto prefill_memory_baseline = server.memory().low();
  const auto before = model.counts();
  const auto prefill_start = Clock::now();
  for (auto& owner : owners) {
    auto begun = owner.branch->BeginPrompt(owner.input);
    if (!begun) return std::unexpected(begun.error());
    owner.prompt = std::move(*begun);
    if (device) owner.prompt->SetGenerationOutput(owner.options);
    owner.prompt->SetContinuationRows(rt::PromptTargetRows(kGenerated, 0, false), false);
  }
  if (auto ran = Prefill(model, owners, speculative); !ran) return std::unexpected(ran.error());
  result.prefill = std::chrono::duration<double>(Clock::now() - prefill_start).count();
  const auto prefill_memory_low = server.memory().low();
  const auto prefills = model.counts();
  for (unsigned i = 0; i < width; ++i) {
    auto& owner = owners[i];
    if (owner.prompt->reused() != 0 || owner.branch->history() != owner.input ||
        owner.prompt->has_device_token() != device ||
        (device ? !owner.prompt->last().empty() : !finite(owner.prompt->last())))
      return std::unexpected("fresh prompt/publication contract differs");
    if (control) {
      if (!device) result.owners[i].head = Digest(owner.prompt->last());
      auto state = StateHash(server, model, i);
      if (!state) return std::unexpected(state.error());
      result.owners[i].prompt_state = *state;
    }
  }
  server.memory().Reset();
  const auto decode_memory_baseline = server.memory().low();
  const auto decode_start = Clock::now();
  for (auto& owner : owners) {
    auto begun = owner.prompt->BeginGeneration(owner.options, owner.output);
    if (!begun) return std::unexpected(begun.error());
    owner.generation = std::move(*begun);
  }
  for (;;) {
    std::array<rt::Llm::GenerationSession*, 4> active{};
    std::size_t count = 0;
    for (auto& owner : owners)
      if (!owner.generation->done()) active[count++] = owner.generation.get();
    if (count == 0) break;
    if (auto ran = model.RunGenerationWave(std::span(active).first(count)); !ran)
      return std::unexpected(ran.error());
  }
  rt::Status completed;
  for (auto& owner : owners) {
    auto finished = owner.generation->Finish();
    if (!finished && completed) completed = std::move(finished);
  }
  if (!completed) return std::unexpected(completed.error());
  result.decode = std::chrono::duration<double>(Clock::now() - decode_start).count();
  const auto decode_memory_low = server.memory().low();
  const auto decoded = model.counts();
  if (model.runner().coverage().violations != 0)
    return std::unexpected("runner reported residency coverage violations");
  Counts("prefill", before, prefills);
  Counts("decode", prefills, decoded);
  const auto availability_drop = [](std::uint64_t baseline, std::uint64_t low) {
    return baseline > low ? baseline - low : 0;
  };
  std::println(
      "phase_memory prefill_sampled_system_availability_drop_bytes={} "
      "prefill_memavailable_baseline={} prefill_memavailable_low={} prefill_sample_valid={} "
      "decode_sampled_system_availability_drop_bytes={} decode_memavailable_baseline={} "
      "decode_memavailable_low={} decode_sample_valid={}",
      availability_drop(prefill_memory_baseline, prefill_memory_low), prefill_memory_baseline,
      prefill_memory_low, prefill_memory_baseline != 0 && prefill_memory_low != 0,
      availability_drop(decode_memory_baseline, decode_memory_low), decode_memory_baseline,
      decode_memory_low, decode_memory_baseline != 0 && decode_memory_low != 0);
  if (auto memory = Memory(server, model, "completed_decode"); !memory)
    return std::unexpected(memory.error());
  for (unsigned i = 0; i < width; ++i) {
    auto& owner = owners[i];
    const auto& out = owner.output;
    if (out.tokens.size() != kGenerated || out.cancelled || out.stopped)
      return std::unexpected("an owner failed to emit exactly 32 tokens");
    auto history = owner.input;
    history.insert(history.end(), out.tokens.begin(), out.tokens.end() - 1);
    if (owner.branch->history() != history)
      return std::unexpected("an owner's completed history differs");
    auto& observed = result.owners[i];
    observed.tokens = Digest(out.tokens);
    observed.history = Digest(history);
    std::println("owner={} tokens={} history={} steps={} drafted={} accepted={}", i,
                 observed.tokens, observed.history, out.steps, out.drafted, out.accepted);
    if (!control) continue;
    auto state = StateHash(server, model, i);
    if (!state) return std::unexpected(state.error());
    observed.generated_state = *state;
    history.push_back(out.tokens.back());
    std::vector<float> head;
    std::uint32_t reused = 0;
    if (auto continued = owner.branch->PreparePrompt(history, 0, head, reused); !continued)
      return std::unexpected(continued.error());
    if (reused != history.size() - 1 || !finite(head))
      return std::unexpected(
          "continuation did not consume the pending anchor with a finite full head");
    observed.continued_head = Digest(head);
    auto continued = StateHash(server, model, i);
    if (!continued) return std::unexpected(continued.error());
    observed.continued_state = *continued;
  }
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  unsigned width = 0;
  if (argc == 9) {
    const std::string_view value(argv[6]);
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), width);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) width = 0;
  }
  if (argc != 9 || (width != 1 && width != 2 && width != 4) ||
      (std::string_view(argv[8]) != "paid" && std::string_view(argv[8]) != "control")) {
    std::println(
        stderr,
        "usage: {} STORE TARGET DRAFTER|- NEW_SCRATCH ASSETS|- C[1|2|4] PROMPT_FILE paid|control",
        argv[0]);
    return 2;
  }
  const bool control = std::string_view(argv[8]) == "control";
  const bool speculative = std::string_view(argv[3]) != "-";
  const std::filesystem::path prompt_file = argv[7];

  auto loaded_prompts = LoadPrompts(prompt_file, width);
  if (!loaded_prompts) {
    std::println(stderr, "failed to load prompts: {}", loaded_prompts.error());
    return 2;
  }

  std::println(
      "store={} target={} drafter={} scratch={} assets={} owners={} prompt_file={} mode={} "
      "context={} chunk={} generated={} stop=false sampling=greedy "
      "device_prompt=true speculative={}",
      argv[1], argv[2], argv[3], argv[4], argv[5], width, argv[7], argv[8], kContext, kChunk,
      kGenerated, speculative);
  for (unsigned i = 0; i < width; ++i) {
    std::println("owner={} prompt_len={}", i, (*loaded_prompts)[i].size());
  }

  struct Lifetime {
    llmp::config::NodeConfig config;
    llmp::config::RuntimeRoles roles;
    rt::ServingOptions options;
    std::unique_ptr<rt::Server> server;
  };
  auto life = std::make_unique<Lifetime>();
  life->roles.installed = argv[1];
  life->roles.spill = std::filesystem::path(argv[4]) / "spill";
  life->roles.state = std::filesystem::path(argv[4]) / "state";
  std::error_code error;
  if (std::filesystem::exists(argv[4], error) || error) {
    std::println(stderr, "scratch must be new so every arm starts without persisted calibration");
    return 2;
  }
  for (const auto& path : {life->roles.spill, life->roles.state}) {
    std::filesystem::create_directories(path, error);
    if (error || chmod(path.c_str(), 0700) != 0) return 2;
  }
  llmp::config::ModelEntry entry;
  entry.name = "factor";
  entry.artifact = argv[2];
  // ASSETS "-": the artifact's own tokenizer and template (self-contained
  // artifacts, D-137); a directory overrides them.
  if (std::string_view(argv[5]) != "-") {
    entry.tokenizer = std::filesystem::path(argv[5]) / "tokenizer.json";
    entry.chat_template = std::filesystem::path(argv[5]) / "chat_template.jinja";
  }
  if (speculative) entry.drafter = argv[3];
  entry.overrides["context"] = std::int64_t{kContext};
  entry.overrides["prefill_chunk"] = std::int64_t{kChunk};
  entry.overrides["max_slots"] = static_cast<std::int64_t>(width);
  life->config.models.push_back(std::move(entry));
  life->options.keep_conversations = false;
  life->server = std::make_unique<rt::Server>(life->config, life->roles, life->options, stderr);

  const auto run = [&]() -> rt::Status {
    if (auto started = life->server->Start(true); !started) return started;
    auto* model = dynamic_cast<rt::Llm*>(life->server->Find("factor"));
    if (!model) return std::unexpected("no LLM");
    std::println("settings={}", model->settings().Summary());
    if (model->settings().speculation.value != speculative)
      return std::unexpected("requested and resolved speculation differ");
    rt::SwapParts swap;
    if (auto activated = life->server->Activate(*model, swap); !activated) return activated;
    std::array<rt::Llm::Branch*, 4> branches{};
    for (unsigned i = 0; i < width; ++i) {
      auto branch = model->branch(i);
      if (!branch) return std::unexpected(branch.error());
      branches[i] = *branch;
    }
    if (auto active = life->server->SelectRequestBranches(*model, std::span(branches).first(width));
        !active)
      return active;
    std::uint64_t total_prompt_bytes = 0;
    for (const auto& p : *loaded_prompts) total_prompt_bytes += 4ULL * p.size();
    auto payment = life->server->node().PrepayHost(total_prompt_bytes + (32ULL << 20U));
    if (!payment) return std::unexpected(payment.error());

    constexpr bool kDevice = true;
    std::vector<Sample> samples;
    std::vector<double> prefill_samples, decode_samples, total_samples;
    for (int s = 0; s < 4; ++s) {
      const bool warm = (s == 0);
      std::println("begin sample={} warm={} control={} device={}", s, warm, control, kDevice);
      auto sample =
          Run(*life->server, *model, width, *loaded_prompts, speculative, control, kDevice);
      if (!sample) return std::unexpected(sample.error());
      const double total_s = sample->prefill + sample->decode;
      std::println(
          "sample={} warm={} owners={} prefill_seconds={:.9f} decode_seconds={:.9f} "
          "total_seconds={:.9f}",
          s, warm, width, sample->prefill, sample->decode, total_s);
      if (!warm) {
        samples.push_back(*sample);
        prefill_samples.push_back(sample->prefill);
        decode_samples.push_back(sample->decode);
        total_samples.push_back(total_s);
      }
    }
    std::ranges::sort(prefill_samples);
    std::ranges::sort(decode_samples);
    std::ranges::sort(total_samples);
    const auto mid = prefill_samples.size() / 2;
    std::println(
        "median owners={} prefill_seconds={:.9f} decode_seconds={:.9f} total_seconds={:.9f}", width,
        prefill_samples[mid], decode_samples[mid], total_samples[mid]);
    std::println("engine={}", model->extra());
    return life->server->EndRequestBranches(*model);
  }();

  if (!run) std::println(stderr, "long-prompt benchmark failed: {}", run.error());
  const auto retired = life->server->TearDown();
  if (!retired) {
    std::println(stderr, "retirement failed: {}", retired.error());
    (void)life.release();
    return 1;
  }
  return run ? 0 : 1;
}
