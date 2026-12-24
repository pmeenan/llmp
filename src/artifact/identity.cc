// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "artifact/identity.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "artifact/schema.h"
#include "base/json.h"

namespace llmp::artifact {
namespace {

std::optional<std::string_view> Text(const std::optional<json::Value>& v) {
  if (!v || !v->is_string()) return std::nullopt;
  return v->string();
}
// An optional string member: absent reads as "".
std::optional<std::string_view> OptionalText(json::Value object, std::string_view key) {
  const auto v = object.find(key);
  if (!v) return std::string_view{};
  return Text(v);
}
void Member(std::string& out, std::string_view key, bool first = false) {
  if (!first) out += ',';
  base::json::AppendQuoted(key, out);
  out += ':';
}
void Quoted(std::string& out, std::string_view key, std::string_view value, bool first = false) {
  Member(out, key, first);
  base::json::AppendQuoted(value, out);
}

std::optional<std::string> ArtifactIdentity(json::Value m) {
  const auto model = m.find("model");
  const auto layout = m.find("layout");
  const auto importer = m.find("importer");
  const auto sources = m.find("source");
  if (!model || !model->is_object() || !layout || !layout->is_object() || !importer ||
      !importer->is_object() || !sources || !sources->is_array())
    return std::nullopt;
  const auto architecture = Text(model->find("architecture"));
  const auto container = Text(model->find("container"));
  const auto experts = model->find("expert_count");
  const auto profile = Text(layout->find("profile"));
  const auto profile_version = layout->find("profile_version");
  const auto options = Text(importer->find("options_sha256"));
  const auto mapping = OptionalText(*importer, "mapping_architecture");
  const auto variant = OptionalText(*importer, "variant");
  if (!architecture || !container || !experts || !experts->is_integer() || !profile ||
      !profile_version || !profile_version->is_integer() || !options || !mapping || !variant)
    return std::nullopt;
  std::vector<std::pair<std::string_view, std::string_view>> all;
  std::vector<std::pair<std::string_view, std::string_view>> weights;
  for (std::size_t i = 0; i < sources->size(); ++i) {
    const auto s = sources->at(i);
    if (!s.is_object()) return std::nullopt;
    const auto name = Text(s.find("name"));
    const auto sha = Text(s.find("sha256"));
    if (!name || !sha) return std::nullopt;
    all.emplace_back(*name, *sha);
    if (IsWeightSourceName(*name)) weights.emplace_back(*name, *sha);
  }
  // A source without a recognized weight file name (a test fixture, a new
  // container) is identified by all of its sources.
  auto& chosen = weights.empty() ? all : weights;
  std::ranges::sort(chosen);
  std::string out = "{";
  Quoted(out, "architecture", *architecture, true);
  Quoted(out, "container", *container);
  Member(out, "expert_count");
  out += experts->raw_integer();
  Quoted(out, "format", "llmp-identity");
  Member(out, "format_version");
  out += '1';
  Quoted(out, "kind", "artifact");
  Quoted(out, "mapping_architecture", *mapping);
  Quoted(out, "options_sha256", *options);
  Quoted(out, "profile", *profile);
  Member(out, "profile_version");
  out += profile_version->raw_integer();
  Quoted(out, "variant", *variant);
  Member(out, "weights");
  out += '[';
  for (std::size_t i = 0; i < chosen.size(); ++i) {
    if (i) out += ',';
    out += '{';
    Quoted(out, "name", chosen[i].first, true);
    Quoted(out, "sha256", chosen[i].second);
    out += '}';
  }
  out += "]}\n";
  return out;
}

std::optional<std::string> CompositionIdentity(json::Value m) {
  const auto model = m.find("model");
  const auto importer = m.find("importer");
  const auto components = m.find("components");
  if (!model || !model->is_object() || !importer || !importer->is_object() || !components ||
      !components->is_array())
    return std::nullopt;
  const auto architecture = Text(model->find("architecture"));
  const auto options = Text(importer->find("options_sha256"));
  const auto variant = OptionalText(*importer, "variant");
  if (!architecture || !options || !variant) return std::nullopt;
  std::vector<std::pair<std::string_view, std::string_view>> parts;
  for (std::size_t i = 0; i < components->size(); ++i) {
    const auto c = components->at(i);
    if (!c.is_object()) return std::nullopt;
    const auto role = Text(c.find("role"));
    const auto artifact = Text(c.find("artifact"));
    if (!role || !artifact) return std::nullopt;
    parts.emplace_back(*role, *artifact);
  }
  std::ranges::sort(parts);
  std::string out = "{";
  Quoted(out, "architecture", *architecture, true);
  Member(out, "components");
  out += '[';
  for (std::size_t i = 0; i < parts.size(); ++i) {
    if (i) out += ',';
    out += '{';
    Quoted(out, "artifact", parts[i].second, true);
    Quoted(out, "role", parts[i].first);
    out += '}';
  }
  out += ']';
  Quoted(out, "format", "llmp-identity");
  Member(out, "format_version");
  out += '1';
  Quoted(out, "kind", "composition");
  Quoted(out, "options_sha256", *options);
  Quoted(out, "variant", *variant);
  out += "}\n";
  return out;
}

}  // namespace

std::optional<IdentityPartition> ReadIdentityPartition(json::Value m) {
  auto p = m.find("partition");
  if (!p || !schema::Object(
                *p, {"assignment_sha256", "base_model_id", "rank", "world_size", "assignment"}, {},
                "partition"))
    return {};
  auto base_id = Text(p->find("base_model_id")), digest = Text(p->find("assignment_sha256"));
  auto rank = schema::Int(schema::Get(*p, "rank"), 0, UINT32_MAX, "rank");
  auto world = schema::Int(schema::Get(*p, "world_size"), 2, UINT32_MAX, "world_size");
  auto doc = ArtifactIdentity(m);
  std::string assignment;
  json::Serialize(schema::Get(*p, "assignment"), assignment);
  if (!doc || !base_id || !digest || !rank || !world || *rank >= *world ||
      *base_id != base::ToHex(base::Sha256().Update(*doc).Finish()) ||
      *digest != base::ToHex(base::Sha256().Update(assignment).Finish()))
    return {};
  return IdentityPartition{std::string(*base_id), std::string(*digest),
                           static_cast<std::uint32_t>(*rank), static_cast<std::uint32_t>(*world)};
}

bool IsWeightSourceName(std::string_view name) {
  constexpr std::array<std::string_view, 12> kExtensions = {
      ".safetensors", ".gguf", ".gguf_file", ".bin",  ".pt",    ".pth",
      ".ckpt",        ".npz",  ".exl3",      ".fitq", ".tffp6", ".tfq6"};
  return std::ranges::any_of(
      kExtensions, [name](std::string_view extension) { return name.ends_with(extension); });
}

std::optional<std::string> IdentityDocument(json::Value manifest) {
  if (!manifest.is_object()) return std::nullopt;
  const auto format = Text(manifest.find("format"));
  if (format == "llmp-artifact") {
    if (!manifest.find("partition")) return ArtifactIdentity(manifest);
    auto p = ReadIdentityPartition(manifest);
    if (!p) return {};
    std::string out = "{";
    Quoted(out, "assignment_sha256", p->assignment_sha256, true);
    Quoted(out, "base_model_id", p->base_model_id);
    Member(out, "rank");
    out += std::to_string(p->rank);
    Member(out, "world_size");
    out += std::to_string(p->world_size);
    return out + "}\n";
  }
  if (format == "llmp-composition") return CompositionIdentity(manifest);
  return std::nullopt;
}

std::optional<std::string> StableId(json::Value manifest) {
  auto document = IdentityDocument(manifest);
  if (!document) return std::nullopt;
  return base::ToHex(base::Sha256().Update(*document).Finish());
}

std::string ContentDigestHex(json::Value manifest) {
  return base::ToHex(schema::ContentDigest(manifest));
}

std::string ContentRecord(std::string_view content_hex) {
  std::string out(content_hex);
  out += '\n';
  return out;
}

}  // namespace llmp::artifact
