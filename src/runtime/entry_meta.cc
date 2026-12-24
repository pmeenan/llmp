// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/entry_meta.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

#include "base/json.h"
#include "runtime/durable_record.h"

namespace llmp::runtime {
namespace {

namespace json = base::json;
using durable::At;

constexpr std::size_t kMostMetaBytes = std::size_t{16} << 20U;

void AppendHex(const AffinityHash& hash, std::string& out) {
  constexpr std::string_view kDigits = "0123456789abcdef";
  out += '"';
  for (const std::uint8_t b : hash) {
    out += kDigits[b >> 4U];
    out += kDigits[b & 15U];
  }
  out += '"';
}

std::optional<AffinityHash> ParseHex(json::Value v) {
  if (!v.is_string() || v.string().size() != 32) return std::nullopt;
  AffinityHash out{};
  const auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  const std::string_view text = v.string();
  for (std::size_t i = 0; i < out.size(); ++i) {
    const int hi = nibble(text[2 * i]);
    const int lo = nibble(text[(2 * i) + 1]);
    if (hi < 0 || lo < 0) return std::nullopt;
    out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
  }
  return out;
}

void AppendList(std::string_view key, const std::vector<std::size_t>& values, std::string& out) {
  durable::AppendKey(key, out);
  out += '[';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out += ',';
    durable::AppendNumber(values[i], out);
  }
  out += ']';
}

std::optional<std::vector<std::uint64_t>> Numbers(json::Value v) {
  if (!v.is_array()) return std::nullopt;
  std::vector<std::uint64_t> out;
  out.reserve(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) {
    const auto n = durable::Unsigned(v.at(i));
    if (!n) return std::nullopt;
    out.push_back(*n);
  }
  return out;
}

std::unexpected<std::string> Bad(std::string_view why) {
  return std::unexpected(std::format("its entry description {}", why));
}

}  // namespace

std::string EncodeEntryMeta(const EntryMeta& meta) {
  std::string out = "{";
  durable::AppendKey("class", out);
  json::AppendQuoted(meta.entry_class == EntryClass::kPrefix ? "prefix" : "continuation", out);
  out += ',';
  durable::AppendKey("artifact", out);
  json::AppendQuoted(meta.domain.artifact_id, out);
  out += ',';
  durable::AppendKey("plan", out);
  json::AppendQuoted(meta.domain.plan_id, out);
  out += ',';
  durable::AppendKey("conditioning", out);
  out += '[';
  for (std::size_t i = 0; i < meta.domain.conditioning.size(); ++i) {
    if (i != 0) out += ',';
    out += '[';
    durable::AppendNumber(meta.domain.conditioning[i].position, out);
    out += ',';
    json::AppendQuoted(meta.domain.conditioning[i].digest, out);
    out += ']';
  }
  out += "],";
  durable::AppendKey("rule", out);
  json::AppendQuoted(meta.restore.rule == RestorePoints::Rule::kSnapshots ? "snapshots" : "any",
                     out);
  out += ',';
  durable::AppendKey("lowest", out);
  durable::AppendNumber(meta.restore.lowest_resume, out);
  out += ',';
  AppendList("snapshots", meta.restore.snapshots, out);
  out += ',';
  durable::AppendKey("input_end", out);
  durable::AppendNumber(meta.input_end, out);
  out += ',';
  durable::AppendKey("scope", out);
  json::AppendQuoted(meta.scope, out);
  out += ',';
  durable::AppendKey("session", out);
  if (meta.affinity) {
    AppendHex(meta.affinity->session, out);
  } else {
    out += "null";
  }
  out += ',';
  durable::AppendKey("agent", out);
  if (meta.affinity && meta.affinity->agent) {
    AppendHex(*meta.affinity->agent, out);
  } else {
    out += "null";
  }
  out += ',';
  durable::AppendKey("stages", out);
  out += '[';
  for (std::size_t s = 0; s < meta.stages.size(); ++s) {
    if (s != 0) out += ',';
    const EntryStageMeta& st = meta.stages[s];
    out += '{';
    durable::AppendKey("count", out);
    durable::AppendNumber(st.count, out);
    out += ',';
    durable::AppendKey("lag", out);
    durable::AppendNumber(st.lag, out);
    out += ',';
    durable::AppendKey("packed", out);
    out += st.packed ? "true" : "false";
    out += ',';
    durable::AppendKey("shared", out);
    durable::AppendNumber(st.shared_blocks, out);
    out += ',';
    durable::AppendKey("private", out);
    durable::AppendNumber(st.private_blocks, out);
    out += ',';
    durable::AppendKey("blocks", out);
    out += '[';
    for (std::size_t i = 0; i < st.blocks.size(); ++i) {
      if (i != 0) out += ',';
      durable::AppendNumber(st.blocks[i], out);
    }
    out += "],";
    AppendList("taps",
               {st.held.first, st.held.count, st.held.preceding, st.previous.first,
                st.previous.count, st.previous.preceding},
               out);
    out += '}';
  }
  out += "],";
  durable::AppendKey("conversation", out);
  out += meta.conversation ? "true" : "false";
  out += ',';
  durable::AppendKey("slot", out);
  durable::AppendNumber(meta.slot, out);
  out += ',';
  durable::AppendKey("decoding", out);
  out += '[';
  for (std::size_t i = 0; i < meta.decoding.size(); ++i) {
    if (i != 0) out += ',';
    durable::AppendNumber(meta.decoding[i], out);
  }
  out += ']';
  if (meta.pair) {
    const auto& p = *meta.pair;
    out += R"(,"pair_entry_id":)";
    durable::AppendNumber(p.pair_entry_id, out);
    out += R"(,"pair_digest":)";
    json::AppendQuoted(p.pair_digest, out);
    out += R"(,"rank":)";
    durable::AppendNumber(p.rank, out);
    out += R"(,"positions_hash":)";
    durable::AppendNumber(p.positions_hash, out);
  }
  out += '}';
  return out;
}

std::expected<EntryMeta, std::string> ParseEntryMeta(std::string_view text) {
  json::Limits limits;
  limits.max_bytes = kMostMetaBytes;
  limits.max_depth = 6;
  limits.max_values = kMostMetaBytes / 2;
  auto parsed = json::Parse(text, limits);
  if (!parsed) return Bad("is not JSON");
  const json::Value root = parsed->root();
  EntryMeta out;
  if (durable::HasExactly(
          root, {"class", "artifact", "plan", "conditioning", "rule", "lowest", "snapshots",
                 "input_end", "scope", "session", "agent", "stages", "conversation", "slot",
                 "decoding", "pair_entry_id", "pair_digest", "rank", "positions_hash"})) {
    auto id = durable::Unsigned(At(root, "pair_entry_id")),
         rank = durable::Unsigned(At(root, "rank")),
         positions = durable::Unsigned(At(root, "positions_hash"));
    auto digest = At(root, "pair_digest");
    if (!id || !*id || !rank || *rank > 1 || !positions || !digest.is_string() ||
        digest.string().empty())
      return Bad("invalid pair identity");
    out.pair =
        PairEntry{*id, std::string(digest.string()), static_cast<std::uint32_t>(*rank), *positions};
  } else if (!durable::HasExactly(root, {"class", "artifact", "plan", "conditioning", "rule",
                                         "lowest", "snapshots", "input_end", "scope", "session",
                                         "agent", "stages", "conversation", "slot", "decoding"})) {
    return Bad("is not an object of its fields");
  }
  const json::Value cls = At(root, "class");
  if (!cls.is_string() || (cls.string() != "prefix" && cls.string() != "continuation")) {
    return Bad("names no entry class");
  }
  out.entry_class = cls.string() == "prefix" ? EntryClass::kPrefix : EntryClass::kContinuation;
  if (!At(root, "artifact").is_string() || !At(root, "plan").is_string() ||
      !At(root, "scope").is_string() || !At(root, "rule").is_string()) {
    return Bad("is not of its fields' types");
  }
  out.domain.artifact_id = std::string(At(root, "artifact").string());
  out.domain.plan_id = std::string(At(root, "plan").string());
  out.scope = std::string(At(root, "scope").string());
  const json::Value conditioning = At(root, "conditioning");
  if (!conditioning.is_array()) return Bad("has no conditioning list");
  for (std::size_t i = 0; i < conditioning.size(); ++i) {
    const json::Value c = conditioning.at(i);
    if (!c.is_array() || c.size() != 2 || !c.at(1).is_string()) return Bad("has bad conditioning");
    const auto position = durable::Unsigned(c.at(0));
    if (!position || *position > std::numeric_limits<std::uint32_t>::max()) {
      return Bad("has bad conditioning");
    }
    out.domain.conditioning.push_back({.position = static_cast<std::uint32_t>(*position),
                                       .digest = std::string(c.at(1).string())});
  }
  const std::string_view rule = At(root, "rule").string();
  if (rule != "any" && rule != "snapshots") return Bad("names no restore rule");
  out.restore.rule =
      rule == "any" ? RestorePoints::Rule::kAnyPosition : RestorePoints::Rule::kSnapshots;
  const auto lowest = durable::Unsigned(At(root, "lowest"));
  const auto input_end = durable::Unsigned(At(root, "input_end"));
  const auto snapshots = Numbers(At(root, "snapshots"));
  if (!lowest || !input_end || !snapshots) {
    return Bad("has a bad number");
  }
  out.restore.lowest_resume = *lowest;
  out.restore.snapshots.assign(snapshots->begin(), snapshots->end());
  out.input_end = *input_end;
  const json::Value stages = At(root, "stages");
  if (!stages.is_array() || stages.size() == 0) return Bad("has no stages");
  for (std::size_t i = 0; i < stages.size(); ++i) {
    const json::Value s = stages.at(i);
    if (!durable::HasExactly(s,
                             {"count", "lag", "packed", "shared", "private", "blocks", "taps"})) {
      return Bad("has a bad stage object");
    }
    const auto scount = durable::Unsigned(At(s, "count"));
    const json::Value spacked = At(s, "packed");
    const auto sshared = durable::Unsigned(At(s, "shared"));
    const auto sprivate = durable::Unsigned(At(s, "private"));
    const auto sblocks = Numbers(At(s, "blocks"));
    if (!scount || *scount > std::numeric_limits<std::uint32_t>::max() || !spacked.is_bool() ||
        !sshared || *sshared > std::numeric_limits<std::uint32_t>::max() || !sprivate ||
        *sprivate > std::numeric_limits<std::uint32_t>::max() || !sblocks ||
        sblocks->size() != std::size_t{*sshared} + *sprivate) {
      return Bad("has a bad stage field");
    }
    const auto lag = durable::Unsigned(At(s, "lag"));
    if (!lag || *lag > *scount || (i == 0 && *lag != 0)) return Bad("has an invalid drafter lag");
    const auto taps = Numbers(At(s, "taps"));
    if (!taps || taps->size() != 6 || std::ranges::any_of(*taps, [](std::uint64_t v) {
          return v > std::numeric_limits<std::uint32_t>::max();
        }))
      return Bad("has bad tap rows");
    const auto rows = [&](std::size_t at) -> engine::TapRows {
      return {.first = static_cast<std::uint32_t>((*taps)[at]),
              .count = static_cast<std::uint32_t>((*taps)[at + 1]),
              .preceding = static_cast<std::uint32_t>((*taps)[at + 2])};
    };
    out.stages.push_back({.count = static_cast<std::uint32_t>(*scount),
                          .packed = spacked.boolean(),
                          .shared_blocks = static_cast<std::uint32_t>(*sshared),
                          .private_blocks = static_cast<std::uint32_t>(*sprivate),
                          .blocks = *sblocks,
                          .held = rows(0),
                          .previous = rows(3),
                          .lag = static_cast<std::uint32_t>(*lag)});
  }
  if (out.stages[0].count == 0) return Bad("has an empty stage 0");
  const json::Value conv = At(root, "conversation");
  const auto slot = durable::Unsigned(At(root, "slot"));
  const auto decoding = Numbers(At(root, "decoding"));
  if (!conv.is_bool() || !slot || *slot > std::numeric_limits<std::uint32_t>::max() || !decoding) {
    return Bad("has a bad conversation field");
  }
  out.conversation = conv.boolean();
  out.slot = static_cast<std::uint32_t>(*slot);
  out.decoding = *decoding;
  if (!out.conversation && (!out.decoding.empty() || out.slot != 0 ||
                            std::ranges::any_of(out.stages, [](const auto& st) {
                              return st.lag != 0 || st.held != engine::TapRows{} ||
                                     st.previous != engine::TapRows{};
                            }))) {
    return Bad("has conversation fields on a retention entry");
  }
  const json::Value session = At(root, "session");
  const json::Value agent = At(root, "agent");
  if (!session.is_null()) {
    const auto s = ParseHex(session);
    if (!s) return Bad("has a bad affinity");
    Affinity affinity{.session = *s, .agent = std::nullopt};
    if (!agent.is_null()) {
      const auto a = ParseHex(agent);
      if (!a) return Bad("has a bad affinity");
      affinity.agent = *a;
    }
    out.affinity = affinity;
  } else if (!agent.is_null()) {
    return Bad("has an agent without a session");
  }
  return out;
}

}  // namespace llmp::runtime
