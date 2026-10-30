// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Same-runtime prompt first-token publication factor, manual, never CTest.
// Usage: STORE TARGET DRAFTER|- SCRATCH CONTEXT CHUNK PROMPT_ROWS REPEATS
// Warm both output shapes, then host/device/device/host; each sample includes
// Clear, prompt ownership, prefill, first-token choice and generation Finish.
#include <sys/stat.h>

#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "runtime/serving.h"

namespace rt = llmp::runtime;

int main(int argc, char** argv) {
  if (argc != 9) {
    std::println(stderr, "usage: {} STORE TARGET DRAFTER|- SCRATCH CONTEXT CHUNK ROWS REPEATS",
                 argv[0]);
    return 2;
  }
  std::array<std::uint32_t, 4> sizes{};
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    const std::string_view value(argv[5 + i]);
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), sizes[i]);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || sizes[i] == 0)
      return 2;
  }
  const auto [context, chunk, rows, repeats] = sizes;
  if (rows >= context || chunk > context) return 2;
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
  for (const auto& path : {life->roles.spill, life->roles.state}) {
    std::filesystem::create_directories(path, error);
    if (error || chmod(path.c_str(), 0700) != 0) return 2;
  }
  llmp::config::ModelEntry entry;
  entry.name = "factor";
  entry.artifact = argv[2];
  if (std::string_view(argv[3]) != "-") entry.drafter = argv[3];
  entry.overrides["context"] = std::int64_t{context};
  entry.overrides["prefill_chunk"] = std::int64_t{chunk};
  entry.overrides["max_slots"] = std::int64_t{1};
  life->config.models.push_back(std::move(entry));
  life->options.keep_conversations = false;
  life->server = std::make_unique<rt::Server>(life->config, life->roles, life->options, stderr);
  const auto run = [&]() -> rt::Status {
    if (auto started = life->server->Start(true); !started) return started;
    auto* model = dynamic_cast<rt::Llm*>(life->server->Find("factor"));
    if (!model) return std::unexpected("no LLM");
    rt::SwapParts swap;
    if (auto activated = life->server->Activate(*model, swap); !activated) return activated;
    auto& branch = **model->branch(0);
    const std::array<rt::Llm::Branch*, 1> selected{&branch};
    if (auto active = life->server->SelectRequestBranches(*model, selected); !active) return active;
    auto payment = life->server->node().PrepayHost(4ULL * rows + (16ULL << 20U));
    if (!payment) return std::unexpected(payment.error());
    std::vector<std::int32_t> prompt(rows);
    for (std::size_t i = 0; i < prompt.size(); ++i)
      prompt[i] = static_cast<std::int32_t>(100 + (i * 13) % 200);
    rt::GenerateOptions options;
    options.max_tokens = 1;
    options.stop = false;
    std::optional<std::int32_t> expected;
    const auto once = [&](bool device) -> rt::Status {
      if (auto cleared = branch.Clear(); !cleared) return cleared;
      auto opened = branch.BeginPrompt(prompt);
      if (!opened) return std::unexpected(opened.error());
      auto& session = **opened;
      if (device) session.SetGenerationOutput(options);
      while (!session.done()) {
        if (auto advanced = session.Advance(); !advanced) {
          session.Cancel();
          (void)session.Finish();
          return advanced;
        }
      }
      if (session.has_device_token() != device) {
        (void)session.Finish();
        return std::unexpected("requested publication was not selected");
      }
      rt::Generation out;
      auto generated = session.BeginGeneration(options, out);
      if (!generated) return std::unexpected(generated.error());
      if (auto finished = (*generated)->Finish(); !finished) return finished;
      if (out.tokens.size() != 1 || branch.history() != prompt)
        return std::unexpected("first-token work or pending history differs");
      if (expected && out.tokens.front() != *expected)
        return std::unexpected("first-token choice differs");
      expected = out.tokens.front();
      return {};
    };
    for (const bool device : {false, true})
      if (auto warmed = once(device); !warmed) return warmed;
    unsigned sample = 0;
    for (const bool device : {false, true, true, false}) {
      const auto before = model->counts().greedy_tokens;
      const auto start = std::chrono::steady_clock::now();
      for (std::uint32_t i = 0; i < repeats; ++i)
        if (auto completed = once(device); !completed) return completed;
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      const auto chosen = model->counts().greedy_tokens - before;
      if (chosen != (device ? repeats : 0U)) return std::unexpected("publication count differs");
      std::println(
          "sample={} device={} repeats={} context={} chunk={} rows={} seconds={:.9f} "
          "device_tokens={} token={}",
          sample++, device, repeats, context, chunk, rows, seconds, chosen, *expected);
    }
    return life->server->EndRequestBranches(*model);
  }();
  if (!run) std::println(stderr, "factor failed: {}", run.error());
  const auto retired = life->server->TearDown();
  if (!retired) {
    std::println(stderr, "retirement failed: {}", retired.error());
    (void)life.release();
    return 1;
  }
  return run ? 0 : 1;
}
