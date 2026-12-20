// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/commands.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <limits>
#include <string>
#include <system_error>

#include "planner/policy.h"

namespace llmp::runtime {
namespace {

std::unexpected<std::string> Error(std::string what) { return std::unexpected(std::move(what)); }

template <typename T>
bool Number(std::string_view text, T min, T max, T& into) {
  T value{};
  // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): bounded by its end
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc() || end != text.data() + text.size() || value < min || value > max) {
    return false;
  }
  into = value;
  return true;
}

bool OnOff(std::string_view text, bool& into) {
  if (text != "on" && text != "off") {
    return false;
  }
  into = text == "on";
  return true;
}

// A configured model's name as a request names it (config/node_config.h).
bool PlausibleName(std::string_view name) { return !name.empty() && name.size() <= 64; }

}  // namespace

std::expected<void, std::string> ApplyServiceDiagnostics(
    ServingOptions& options, std::optional<std::string_view> startup_bytes,
    std::optional<std::string_view> node_cap,
    std::optional<std::string_view> capture_first_verify) {
  if (!startup_bytes && !node_cap && !capture_first_verify) return {};
  std::uint64_t bytes = 0;
  std::uint64_t cap = 0;
  constexpr std::uint64_t extent = std::uint64_t{2} << 20U;
  const bool automatic = startup_bytes && *startup_bytes == "auto";
  if ((capture_first_verify && *capture_first_verify != "1") || !startup_bytes || !node_cap ||
      (!automatic && !Number(*startup_bytes, std::uint64_t{1}, UINT64_MAX, bytes)) ||
      !Number(*node_cap, std::uint64_t{1}, UINT64_MAX, cap) || bytes % extent || cap % extent ||
      bytes > cap)
    return Error("shared service diagnostic needs startup bytes (or auto) and an aligned node cap");
  options.diagnostic_capture_first_verify = capture_first_verify.has_value();
  options.diagnostic_startup_host_bytes = bytes;
  options.diagnostic_auto_startup = automatic;
  options.diagnostic_budget_cap_bytes = cap;
  return {};
}

std::expected<void, std::string> ApplyServiceDiagnosticEnvironment(ServingOptions& options) {
  const auto value = [](const char* name) -> std::optional<std::string_view> {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): before serving threads start
    const char* text = std::getenv(name);
    return text ? std::optional<std::string_view>(text) : std::nullopt;
  };
  const auto startup = value("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES");
  const auto cap = value("LLMP_DIAGNOSTIC_NODE_CAP_BYTES");
  const auto target = value("LLMP_DIAGNOSTIC_TARGET_POLICY");
  if (target) {
    if (!startup || !cap)
      return Error("a diagnostic target policy needs the complete paid startup tuple");
    auto parsed = planner::ParsePolicy(*target);
    if (!parsed) return Error(std::format("diagnostic target policy: {}", parsed.error()));
  }
  // The drafter stage's policy, as the target's above (a drafter's numerics
  // are measured apart from its target's, D-126).
  const auto drafter = value("LLMP_DIAGNOSTIC_DRAFTER_POLICY");
  if (drafter) {
    if (!startup || !cap)
      return Error("a diagnostic drafter policy needs the complete paid startup tuple");
    auto parsed = planner::ParsePolicy(*drafter);
    if (!parsed) return Error(std::format("diagnostic drafter policy: {}", parsed.error()));
  }
  auto applied =
      ApplyServiceDiagnostics(options, startup, cap, value("LLMP_DIAGNOSTIC_CAPTURE_FIRST_VERIFY"));
  if (!applied) return applied;
  if (target) options.diagnostic_target_policy = std::string(*target);
  if (drafter) options.diagnostic_drafter_policy = std::string(*drafter);
  if (const auto alone = value("LLMP_DIAGNOSTIC_PROMPTS_ALONE")) {
    if (*alone != "0" && *alone != "1") return Error("LLMP_DIAGNOSTIC_PROMPTS_ALONE is 0 or 1");
    options.diagnostic_prompts_alone = *alone == "1";
  }
  // Prefill chunks joined into the running decode wave (XM9): 1 every
  // concurrent prompt unit, 0 or absent never (main's schedule).
  if (const auto mixed = value("LLMP_DIAGNOSTIC_MIXED_CAUSAL")) {
    if (*mixed != "0" && *mixed != "1") return Error("LLMP_DIAGNOSTIC_MIXED_CAUSAL is 0 or 1");
    options.diagnostic_mixed_causal = *mixed == "1";
  }
  if (const auto rows = value("LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS")) {
    std::uint32_t parsed = 0;
    if (!Number(*rows, std::uint32_t{0}, UINT32_MAX, parsed))
      return Error("LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS is a row count (0: unbounded)");
    options.diagnostic_joined_prompt_rows = parsed;
  }
  // Read by the kernels themselves (kernels/ggml/ops_ext.h, which aborts on
  // a malformed value); refused here first so a mistyped A/B arm fails at
  // startup with a message instead of running the default tile order.
  if (const auto group = value("LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP")) {
    std::uint32_t parsed = 0;
    // 65535: kernels::ggml::kMaxMmqColumnGroup (ops_ext.h), which this CPU
    // build cannot include.
    if (!Number(*group, std::uint32_t{0}, std::uint32_t{65535}, parsed))
      return Error(
          "LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP is 0 (upstream's tile order) or a column group of "
          "1-65535 tiles");
  }
  // attention.mla's prompt form for a matched A/B (component_build.cc's
  // target policy):
  // absorbed, the measured table (the default) or expanded wherever eligible.
  if (const auto form = value("LLMP_DIAGNOSTIC_MLA_PREFILL")) {
    if (*form != "absorbed" && *form != "measured" && *form != "expanded")
      return Error("LLMP_DIAGNOSTIC_MLA_PREFILL is absorbed, measured (the default) or expanded");
    options.diagnostic_mla_prefill = std::string(*form);
  }
  // XM2's FA2-class prefill attention for a matched A/B (fa2_prefill.cu reads
  // it): never, the measured bands (the default) or wherever its check takes a
  // prompt node.
  if (const auto fa2 = value("LLMP_DIAGNOSTIC_FA2_PREFILL")) {
    if (*fa2 != "off" && *fa2 != "measured" && *fa2 != "on")
      return Error("LLMP_DIAGNOSTIC_FA2_PREFILL is off, measured (the default) or on");
  }
  // XM2d's D256 64 x 32 prompt tile for a matched A/B (fa2_prefill_kernels.cu reads
  // it): the measured rule (the default) or 64x64 everywhere (slice DSF-3's arm).
  if (const auto tile = value("LLMP_DIAGNOSTIC_FA2_TILE")) {
    if (*tile != "measured" && *tile != "64x64")
      return Error("LLMP_DIAGNOSTIC_FA2_TILE is measured (the default) or 64x64");
  }
  // XM2c's step-scoped buffers (one mask's FA2 tile classes shared by its
  // layers) for a matched A/B (executor.cc reads it): off or on (the default).
  if (const auto scoped = value("LLMP_DIAGNOSTIC_STEP_SCOPED")) {
    if (*scoped != "off" && *scoped != "on")
      return Error("LLMP_DIAGNOSTIC_STEP_SCOPED is off or on (the default)");
  }
  // M6 P5's matched arms: a swap's prewarm deferred to idle time (1, the
  // default since P5b2) or inside the swap (0); absent, the default
  // (ServingOptions).
  if (const auto deferred = value("LLMP_DIAGNOSTIC_DEFERRED_PREWARM")) {
    if (*deferred != "0" && *deferred != "1")
      return Error("LLMP_DIAGNOSTIC_DEFERRED_PREWARM is 0 or 1");
    options.deferred_prewarm = *deferred == "1";
  }
  // M6 P5c2's matched arm: per-layer swap overlap with early commit and
  // layer-sliced first prefill (off by default until ABBA gate decides).
  if (const auto overlap = value("LLMP_DIAGNOSTIC_PER_LAYER_SWAP_OVERLAP")) {
    if (*overlap != "0" && *overlap != "1")
      return Error("LLMP_DIAGNOSTIC_PER_LAYER_SWAP_OVERLAP is 0 or 1");
    options.per_layer_swap_overlap = *overlap == "1";
  }
  // M6 P5b4's matched arm: drafter-last loading and reclaim (off by default
  // until ABBA gate decides).
  if (const auto deferred_drafter = value("LLMP_DIAGNOSTIC_DEFERRED_DRAFTER")) {
    if (*deferred_drafter != "0" && *deferred_drafter != "1")
      return Error("LLMP_DIAGNOSTIC_DEFERRED_DRAFTER is 0 or 1");
    options.deferred_drafter = *deferred_drafter == "1";
  }
  // M6 D-036/D-055 whole-model eviction control (J-whole / J-whole-spill):
  // evicts all of every other model's resident weights on swap, off by default.
  if (const auto whole_model = value("LLMP_DIAGNOSTIC_WHOLE_MODEL_CONTROL")) {
    if (*whole_model != "0" && *whole_model != "1")
      return Error("LLMP_DIAGNOSTIC_WHOLE_MODEL_CONTROL is 0 or 1");
    options.whole_model_control = *whole_model == "1";
  }
  if (const auto tokens = value("LLMP_DIAGNOSTIC_MOE_GEMV_MAJOR_TOKENS")) {
    std::uint32_t parsed = 0;
    // 17: kernels::ggml::kMoeGemvWaveTokens + 1 (llmp_ops.h, ops_ext.h).
    if (!Number(*tokens, std::uint32_t{0}, std::uint32_t{17}, parsed))
      return Error(
          "LLMP_DIAGNOSTIC_MOE_GEMV_MAJOR_TOKENS is 0 (the measured default) or the first token "
          "count, 1-17, that takes llmp.moe.gemv's expert-major form");
  }
  return {};
}

const std::string_view kCommandUsage =
    "Serving commands (after the runtime's own options; local, in this process):\n"
    "  chat [--max-tokens N] [--ignore-stop] [--fresh] [SERVING] --turn MODEL TEXT...\n"
    "      each turn to its model, in order, swapping models as needed; a turn\n"
    "      continues its model's conversation unless --fresh\n"
    "  swap-table [--pairs A:B,...] [--context-text FILE] [--context-tokens N]\n"
    "      [--continue N] [--cycles N] [--zero-context on|off] [--handoff on|off]\n"
    "      [--short-prompt TEXT] [--image-expect SHA256] [SERVING]\n"
    "      M3's swap table: every ordered pair (or those named) A->B->A\n"
    "  SERVING: [--plain] [--debug-plans] [--image-prompt TEXT] [--image-noise FILE] [--report "
    "FILE]\n"
    "  settings [--json]\n"
    "      every configured model's settings, each with its source (derived,\n"
    "      calibrated, override, fallback); reads only, beside a running service\n";

std::expected<CommandOptions, std::string> ParseCommand(std::string_view name,
                                                        std::span<const std::string_view> args) {
  CommandOptions o;
  if (name == "chat") {
    o.command = Command::kChat;
  } else if (name == "swap-table") {
    o.command = Command::kSwapTable;
  } else if (name == "settings") {
    o.command = Command::kSettings;
    for (const std::string_view a : args) {
      if (a != "--json") {
        return Error(std::format("{} is not an option of settings", a));
      }
      o.json = true;
    }
    return o;
  } else {
    return Error(std::format("unknown command '{}'", name));
  }
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view a = args[i];
    // Flags without a value.
    if (a == "--debug-plans") {
      o.serving.debug_plans = true;
      continue;
    }
    if (a == "--autotune") {
      o.serving.autotune = true;
      continue;
    }
    if (a == "--no-autotune") {
      o.serving.autotune = false;
      continue;
    }
    if (a == "--plain") {
      o.serving.plain = true;
      continue;
    }
    if (o.command == Command::kChat && a == "--ignore-stop") {
      o.chat.ignore_stop = true;
      continue;
    }
    if (o.command == Command::kChat && a == "--fresh") {
      o.chat.fresh = true;
      continue;
    }
    if (o.command == Command::kChat && a == "--turn") {
      if (i + 2 >= args.size()) {
        return Error("--turn needs a model and a text");
      }
      const std::string_view model = args[++i];
      const std::string_view text = args[++i];
      if (!PlausibleName(model)) {
        return Error("--turn names no model");
      }
      if (text.empty()) {
        return Error("a turn's text must not be empty");
      }
      o.chat.turns.push_back({.model = std::string(model), .text = std::string(text)});
      continue;
    }
    if (i + 1 >= args.size()) {
      return Error(std::format("{} needs a value", a));
    }
    const std::string_view v = args[++i];
    bool ok = true;
    if (a == "--image-prompt") {
      ok = !v.empty() && v.size() <= kMaxImagePromptBytes;
      o.serving.image_prompt = v;
    } else if (a == "--image-noise") {
      ok = !v.empty();
      o.serving.image_noise = v;
    } else if (a == "--report") {
      ok = !v.empty();
      o.serving.report = v;
    } else if (o.command == Command::kChat && a == "--max-tokens") {
      // At most what the model's context has left, checked per turn.
      ok =
          Number<std::uint32_t>(v, 1, std::numeric_limits<std::uint32_t>::max(), o.chat.max_tokens);
    } else if (o.command == Command::kSwapTable && a == "--pairs") {
      std::string_view rest = v;
      while (ok && !rest.empty()) {
        const std::size_t comma = rest.find(',');
        const std::string_view pair = rest.substr(0, comma);
        rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
        const std::size_t colon = pair.find(':');
        ok = colon != std::string_view::npos && PlausibleName(pair.substr(0, colon)) &&
             PlausibleName(pair.substr(colon + 1)) &&
             pair.substr(0, colon) != pair.substr(colon + 1);
        if (ok) {
          o.table.pairs.emplace_back(pair.substr(0, colon), pair.substr(colon + 1));
        }
      }
      ok = ok && !o.table.pairs.empty();
    } else if (o.command == Command::kSwapTable && a == "--context-text") {
      ok = !v.empty();
      o.table.context_text = v;
    } else if (o.command == Command::kSwapTable && a == "--context-tokens") {
      // The selected model's usable context decides (Table::Context).
      ok = Number<std::uint32_t>(v, 32, std::numeric_limits<std::uint32_t>::max(),
                                 o.table.context_tokens);
    } else if (o.command == Command::kSwapTable && a == "--continue") {
      ok = Number<std::uint32_t>(v, 1, 1024, o.table.continue_tokens);
    } else if (o.command == Command::kSwapTable && a == "--cycles") {
      ok = Number<std::uint32_t>(v, 1, 8, o.table.cycles);  // 0 would measure nothing
    } else if (o.command == Command::kSwapTable && a == "--zero-context") {
      ok = OnOff(v, o.table.zero_context);
    } else if (o.command == Command::kSwapTable && a == "--handoff") {
      ok = OnOff(v, o.table.handoff);
    } else if (o.command == Command::kSwapTable && a == "--short-prompt") {
      ok = !v.empty();
      o.table.short_prompt = v;
    } else if (o.command == Command::kSwapTable && a == "--image-expect") {
      // A SHA-256 as the table prints it: 64 lowercase hex digits.
      ok = v.size() == 64 && std::ranges::all_of(v, [](char c) {
             return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
      o.table.image_expect = v;
    } else {
      return Error(std::format("{} is not an option of {}", a, name));
    }
    if (!ok) {
      return Error(std::format("{} does not take '{}'", a, v));
    }
  }
  if (o.command == Command::kChat && o.chat.turns.empty()) {
    return Error("chat needs at least one --turn");
  }
  return o;
}

}  // namespace llmp::runtime
