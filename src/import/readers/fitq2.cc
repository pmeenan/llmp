// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/readers/fitq2.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "format/encoding.h"
#include "format/fitq.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/error.h"
#include "import/files.h"
#include "import/readers/safetensors.h"

namespace llmp::import {
namespace {

namespace json = base::json;
using format::Encoding;
using format::FitqCode;
using format::Layout;
using format::PartRole;

constexpr std::string_view kManifestName = "fitq_manifest.json";
constexpr std::uint32_t kFitqVersion2 = 2;
constexpr std::size_t kHex64 = 64;
constexpr std::size_t kStreamChunkBytes = std::size_t{1} << 20U;

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::uint64_t file = 0) {
  return std::unexpected(Error{.rule = rule, .reason = reason, .file = file});
}

bool CheckedMul(std::uint64_t a, std::uint64_t b, std::uint64_t& out) {
  return !__builtin_mul_overflow(a, b, &out);
}

bool IsLowerHex64(std::string_view s) {
  if (s.size() != kHex64) return false;
  return std::ranges::all_of(
      s, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

bool IsPlainFileName(std::string_view name) {
  if (name.empty() || name == "." || name == "..") return false;
  return name.find('/') == std::string_view::npos && name.find('\\') == std::string_view::npos;
}

bool IsSafeTensorName(std::string_view name) {
  if (name.empty() || name.size() > kMaxNameBytes) return false;
  return std::ranges::all_of(name, [](unsigned char c) { return c >= 0x20U && c != 0x7FU; });
}

bool IsReplyRefFilename(std::string_view name) {
  if (name.size() < 22 || !name.ends_with(".safetensors")) return false;
  constexpr std::string_view kPrefix = "reply-ref-";
  if (name.size() < kPrefix.size()) return false;
  for (std::size_t i = 0; i < kPrefix.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(name[i])) != kPrefix[i]) return false;
  }
  return true;
}

// FITQ 2.0 alignment-padding tensor names inside shards:
// `__fitq_pad_<digits>` and `__fitq_shard_pad`.
bool IsFitq2PaddingName(std::string_view name) {
  if (name == "__fitq_shard_pad") return true;
  constexpr std::string_view kPrefix = "__fitq_pad_";
  if (!name.starts_with(kPrefix) || name.size() == kPrefix.size()) return false;
  return std::ranges::all_of(name.substr(kPrefix.size()),
                             [](unsigned char c) { return std::isdigit(c) != 0; });
}

bool VerifyFitq2Signature(std::string_view raw, std::string_view expected_hex) {
  if (!IsLowerHex64(expected_hex)) return false;
  std::size_t match_pos = std::string_view::npos;
  std::size_t match_len = 0;
  for (std::string_view needle :
       {std::string_view{"\"signature\":\""}, std::string_view{"\"signature\": \""}}) {
    std::size_t pos = raw.find(needle);
    while (pos != std::string_view::npos) {
      if (match_pos != std::string_view::npos) return false;
      match_pos = pos;
      match_len = needle.size();
      pos = raw.find(needle, pos + needle.size());
    }
  }
  if (match_pos == std::string_view::npos) return false;
  const std::size_t hex_off = match_pos + match_len;
  if (hex_off + kHex64 + 1 > raw.size()) return false;
  if (raw.substr(hex_off, kHex64) != expected_hex || raw[hex_off + kHex64] != '"') return false;
  const std::string zeros(kHex64, '0');
  base::Sha256 h;
  h.Update(raw.substr(0, hex_off));
  h.Update(zeros);
  h.Update(raw.substr(hex_off + kHex64));
  return base::ToHex(h.Finish()) == expected_hex;
}

void AppendCanonicalJson(json::Value v, std::string& out, bool drop_physical = false,
                         bool unit_to_hex = false, bool at_tensor_level = false) {
  switch (v.kind()) {
    case json::Kind::kNull:
      out += "null";
      return;
    case json::Kind::kFalse:
      out += "false";
      return;
    case json::Kind::kTrue:
      out += "true";
      return;
    case json::Kind::kNumber:
      out += v.number();
      return;
    case json::Kind::kString:
      base::json::AppendQuoted(v.string(), out);
      return;
    case json::Kind::kArray:
      out += '[';
      for (std::size_t i = 0; i < v.size(); ++i) {
        if (i != 0) out += ',';
        AppendCanonicalJson(v.at(i), out);
      }
      out += ']';
      return;
    case json::Kind::kObject: {
      std::vector<std::pair<std::string_view, json::Value>> members;
      members.reserve(v.size());
      for (std::size_t i = 0; i < v.size(); ++i) {
        const std::string_view k = v.key(i);
        if (drop_physical && (k == "parts" || k == "shard")) continue;
        members.emplace_back(k, v.member(i));
      }
      std::ranges::sort(members, [](const auto& a, const auto& b) { return a.first < b.first; });
      out += '{';
      for (std::size_t i = 0; i < members.size(); ++i) {
        if (i != 0) out += ',';
        base::json::AppendQuoted(members[i].first, out);
        out += ':';
        if (unit_to_hex && members[i].first == "unit" && members[i].second.is_number()) {
          const float f = static_cast<float>(members[i].second.float64().value_or(0.0));
          const std::uint32_t bits = std::bit_cast<std::uint32_t>(f);
          base::json::AppendQuoted(std::format("{:08x}", bits), out);
        } else {
          AppendCanonicalJson(members[i].second, out, /*drop_physical=*/at_tensor_level,
                              /*unit_to_hex=*/at_tensor_level, /*at_tensor_level=*/false);
        }
      }
      out += '}';
      return;
    }
  }
}

bool VerifyWeightsSha256(json::Value tsha_v, json::Value tensors_v, std::string_view expected_hex) {
  if (!IsLowerHex64(expected_hex) || !tsha_v.is_object() || !tensors_v.is_object()) return false;
  std::string canonical;
  canonical.reserve(1024);
  canonical += "{\"tensor_sha256\":";
  AppendCanonicalJson(tsha_v, canonical);
  canonical += ",\"tensors\":";
  AppendCanonicalJson(tensors_v, canonical, /*drop_physical=*/false, /*unit_to_hex=*/false,
                      /*at_tensor_level=*/true);
  canonical += '}';
  return base::ToHex(base::Sha256().Update(canonical).Finish()) == expected_hex;
}

std::expected<json::Document, Error> ParseAndCheckManifest(std::string_view text) {
  json::Limits limits;
  limits.max_bytes = static_cast<std::size_t>(kMaxFitq2ManifestBytes);
  limits.max_depth = 64;
  limits.max_values = std::size_t{1} << 23U;
  limits.max_string_bytes = static_cast<std::size_t>(kMaxFitq2ManifestBytes);
  auto doc = json::Parse(text, limits);
  if (!doc || !doc->root().is_object()) {
    return Fail(Rule::kContainer, "FITQ 2.0 manifest JSON parse error");
  }
  const json::Value root = doc->root();
  const auto fmt_v = root.find("format");
  const auto ver_v = root.find("version");
  const auto order_v = root.find("tile_order");
  const auto meta_v = root.find("meta");
  const auto tensors_v = root.find("tensors");
  if (!fmt_v || !fmt_v->is_string() || fmt_v->string() != "FITQ") {
    return Fail(Rule::kFileType, "FITQ 2.0 manifest format is not 'FITQ'");
  }
  if (!ver_v || !ver_v->is_integer() || ver_v->uint64() != kFitqVersion2) {
    return Fail(Rule::kUnsupported, "FITQ manifest version is not 2");
  }
  if (!order_v || !order_v->is_string() || order_v->string() != "input_major") {
    return Fail(Rule::kUnsupported, "FITQ 2.0 tile_order must be 'input_major'");
  }
  if (!meta_v || !meta_v->is_object() || !tensors_v || !tensors_v->is_object()) {
    return Fail(Rule::kContainer, "FITQ 2.0 manifest missing meta/tensors");
  }
  const json::Value meta = *meta_v;
  const auto snap_v = meta.find("snapshot");
  if (!snap_v || !snap_v->is_string() || snap_v->string() != "2.0-dev") {
    return Fail(Rule::kUnsupported, "FITQ 2.0 meta.snapshot is not '2.0-dev'");
  }
  if (const auto partial_v = meta.find("partial");
      partial_v && !partial_v->is_null() && partial_v->kind() != json::Kind::kFalse) {
    return Fail(Rule::kUnsupported, "FITQ 2.0 partial checkpoint refused");
  }
  const auto sig_v = meta.find("signature");
  const auto wsha_v = meta.find("weights_sha256");
  const auto tsha_v = meta.find("tensor_sha256");
  if (!sig_v || !sig_v->is_string() || !VerifyFitq2Signature(text, sig_v->string())) {
    return Fail(Rule::kContainer, "FITQ 2.0 manifest signature mismatch");
  }
  if (!wsha_v || !wsha_v->is_string() || !tsha_v ||
      !VerifyWeightsSha256(*tsha_v, *tensors_v, wsha_v->string())) {
    return Fail(Rule::kContainer, "FITQ 2.0 manifest weights_sha256 mismatch");
  }
  if (const auto model_v = meta.find("model"); model_v && model_v->is_object()) {
    if (const auto cs = model_v->find("config_sha256");
        cs && (!cs->is_string() || !IsLowerHex64(cs->string()))) {
      return Fail(Rule::kContainer, "FITQ 2.0 meta.model.config_sha256 is malformed");
    }
  }
  const auto shards_v = meta.find("shards");
  if (!shards_v || !shards_v->is_array() || shards_v->size() == 0 ||
      shards_v->size() > kMaxShards) {
    return Fail(Rule::kContainer, "FITQ 2.0 manifest shards list invalid");
  }
  return std::move(*doc);
}

struct ShardEntry {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  Extent extent{};
};

struct ShardHeaderResult {
  std::map<std::string, ShardEntry, std::less<>> entries;
  ParsedPrefix parsed{};
};

std::expected<ShardHeaderResult, Error> ReadSafetensorsHeader(int fd, std::uint32_t file_index,
                                                              std::uint64_t file_bytes,
                                                              std::uint64_t expected_data_offset) {
  if (file_bytes < 8) {
    return Fail(Rule::kContainer, "safetensors shard shorter than 8 bytes", file_index);
  }
  std::array<std::byte, 8> len_buf{};
  if (auto ok = ReadExactly(fd, 0, len_buf, file_index); !ok) return std::unexpected(ok.error());
  std::uint64_t hlen = 0;
  std::memcpy(&hlen, len_buf.data(), sizeof(hlen));
  if (hlen == 0 || hlen > kMaxHeaderBytes || 8 + hlen > file_bytes) {
    return Fail(Rule::kBounds, "safetensors shard header length invalid", file_index);
  }
  const std::uint64_t data_offset = 8 + hlen;
  if (data_offset != expected_data_offset || data_offset % kFitq2DataAlignment != 0) {
    return Fail(Rule::kBounds, "FITQ 2.0 shard data_offset mismatch or unaligned", file_index);
  }
  std::string hdr(static_cast<std::size_t>(hlen), '\0');
  if (auto ok = ReadExactly(fd, 8, std::as_writable_bytes(std::span(hdr)), file_index); !ok) {
    return std::unexpected(ok.error());
  }
  const ParsedPrefix receipt{data_offset, base::Sha256().Update(len_buf).Update(hdr).Finish()};
  auto doc =
      json::Parse(hdr, json::Limits{.max_bytes = static_cast<std::size_t>(kMaxHeaderBytes),
                                    .max_depth = 32,
                                    .max_values = std::size_t{1} << 22U,
                                    .max_string_bytes = static_cast<std::size_t>(kMaxHeaderBytes)});
  if (!doc || !doc->root().is_object()) {
    return Fail(Rule::kContainer, "safetensors shard header JSON invalid", file_index);
  }
  const std::uint64_t payload_bytes = file_bytes - data_offset;
  std::map<std::string, ShardEntry, std::less<>> entries;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
  for (std::size_t i = 0; i < doc->root().size(); ++i) {
    const std::string_view key = doc->root().key(i);
    if (key == "__metadata__") continue;
    const json::Value v = doc->root().member(i);
    if (!v.is_object()) {
      return Fail(Rule::kContainer, "safetensors entry not an object", file_index);
    }
    const auto dt_v = v.find("dtype");
    const auto sh_v = v.find("shape");
    const auto off_v = v.find("data_offsets");
    if (!dt_v || !dt_v->is_string() || !sh_v || !sh_v->is_array() || !off_v || !off_v->is_array() ||
        off_v->size() != 2) {
      return Fail(Rule::kContainer, "safetensors entry malformed", file_index);
    }
    const auto b_off = off_v->at(0).uint64();
    const auto e_off = off_v->at(1).uint64();
    if (!b_off || !e_off || *e_off < *b_off || *e_off > payload_bytes) {
      return Fail(Rule::kBounds, "safetensors entry offsets invalid", file_index);
    }
    const std::uint64_t nbytes = *e_off - *b_off;
    ranges.emplace_back(*b_off, *e_off);
    if (IsFitq2PaddingName(key)) {
      if (dt_v->string() != "U8" || nbytes >= kFitq2MaxPadBytes) {
        return Fail(Rule::kContainer, "FITQ 2.0 padding entry invalid dtype or size", file_index);
      }
      continue;
    }
    std::vector<std::uint64_t> dims;
    dims.reserve(sh_v->size());
    for (std::size_t d = 0; d < sh_v->size(); ++d) {
      const auto dv = sh_v->at(d).uint64();
      if (!dv) return Fail(Rule::kContainer, "safetensors shape dim invalid", file_index);
      dims.push_back(*dv);
    }
    entries.emplace(
        std::string(key),
        ShardEntry{
            .name = std::string(key),
            .dtype = std::string(dt_v->string()),
            .shape = std::move(dims),
            .extent = {.file = file_index, .offset = data_offset + *b_off, .bytes = nbytes},
        });
  }
  std::ranges::sort(ranges);
  for (std::size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].first < ranges[i - 1].second) {
      return Fail(Rule::kContainer, "safetensors shard tensor extents overlap", file_index);
    }
  }
  return ShardHeaderResult{.entries = std::move(entries), .parsed = receipt};
}

std::optional<format::Shape> ShapeFromDims(std::span<const std::uint64_t> dims) {
  format::Shape s;
  if (dims.empty()) {
    s.rank = 0;
    return s;
  }
  if (dims.size() > format::kMaxDims) {
    s.rank = format::kMaxDims;
    s.ne[0] = dims[dims.size() - 1];
    s.ne[1] = dims[dims.size() - 2];
    s.ne[2] = dims[dims.size() - 3];
    std::uint64_t folded = 1;
    for (std::size_t i = 0; i < dims.size() - 3; ++i) {
      if (__builtin_mul_overflow(folded, dims[i], &folded)) return std::nullopt;
    }
    s.ne[3] = folded;
    return s;
  }
  s.rank = static_cast<std::uint8_t>(dims.size());
  for (std::size_t i = 0; i < dims.size(); ++i) {
    s.ne[i] = dims[dims.size() - 1 - i];
  }
  return s;
}

bool ShapeMatchesJson(std::span<const std::uint64_t> shape, json::Value jarr) {
  if (!jarr.is_array() || jarr.size() != shape.size()) return false;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (jarr.at(i).uint64() != shape[i]) return false;
  }
  return true;
}

}  // namespace

bool ClaimsFitq2(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::is_directory(path, ec) || ec) return false;
  return std::filesystem::is_regular_file(path / kManifestName, ec) && !ec;
}

std::expected<void, Error> VerifyFitq2Manifest(std::string_view manifest_json) {
  auto doc = ParseAndCheckManifest(manifest_json);
  if (!doc) return std::unexpected(doc.error());
  return {};
}

std::expected<void, Error> VerifyFitq2Shards(const std::filesystem::path& directory) {
  auto dir_opt = CheckpointDirectory(directory);
  if (!dir_opt) return std::unexpected(dir_opt.error());
  const std::filesystem::path& dir = *dir_opt;
  auto manifest_file = OpenCheckpointFile(dir / kManifestName, 0);
  if (!manifest_file) return std::unexpected(manifest_file.error());
  auto manifest_text = ReadDocument(*manifest_file, kMaxFitq2ManifestBytes, 0);
  if (!manifest_text) return std::unexpected(manifest_text.error());
  auto doc = ParseAndCheckManifest(*manifest_text);
  if (!doc) return std::unexpected(doc.error());
  const json::Value shards_v = *doc->root().find("meta")->find("shards");
  std::vector<std::byte> scratch(kStreamChunkBytes);
  for (std::size_t si = 0; si < shards_v.size(); ++si) {
    const json::Value s = shards_v.at(si);
    if (!s.is_object()) return Fail(Rule::kContainer, "FITQ 2.0 shard entry not an object", si);
    const auto f_v = s.find("file");
    const auto b_v = s.find("bytes");
    const auto sha_v = s.find("sha256");
    if (!f_v || !f_v->is_string() || !IsPlainFileName(f_v->string()) ||
        IsReplyRefFilename(f_v->string()) || !b_v || !b_v->uint64() || !sha_v ||
        !sha_v->is_string() || !IsLowerHex64(sha_v->string())) {
      return Fail(Rule::kContainer, "FITQ 2.0 shard descriptor invalid", si);
    }
    auto opened = OpenCheckpointFile(dir / f_v->string(), si);
    if (!opened) return std::unexpected(opened.error());
    if (opened->bytes != *b_v->uint64()) {
      return Fail(Rule::kBounds, "FITQ 2.0 shard byte size mismatch", si);
    }
    base::Sha256 h;
    std::uint64_t done = 0;
    while (done < opened->bytes) {
      const auto chunk =
          static_cast<std::size_t>(std::min<std::uint64_t>(scratch.size(), opened->bytes - done));
      const auto span = std::span(scratch).first(chunk);
      if (auto ok = ReadExactly(opened->fd.get(), done, span, si); !ok) {
        return std::unexpected(ok.error());
      }
      h.Update(span);
      done += chunk;
    }
    if (base::ToHex(h.Finish()) != sha_v->string()) {
      return Fail(Rule::kContainer, "FITQ 2.0 shard SHA-256 mismatch", si);
    }
  }
  return {};
}

std::expected<Checkpoint, Error> ReadFitq2(const std::filesystem::path& directory) {
  auto dir_opt = CheckpointDirectory(directory);
  if (!dir_opt) return std::unexpected(dir_opt.error());
  const std::filesystem::path& dir = *dir_opt;

  auto manifest_file = OpenCheckpointFile(dir / kManifestName, 0);
  if (!manifest_file) return std::unexpected(manifest_file.error());
  auto manifest_text = ReadDocument(*manifest_file, kMaxFitq2ManifestBytes, 0);
  if (!manifest_text) return std::unexpected(manifest_text.error());
  auto doc = ParseAndCheckManifest(*manifest_text);
  if (!doc) return std::unexpected(doc.error());
  const json::Value meta = *doc->root().find("meta");
  const json::Value tensors_v = *doc->root().find("tensors");
  const json::Value shards_v = *meta.find("shards");

  Checkpoint ckpt;
  ckpt.container = "fitq";
  ckpt.quantization = "fitq2";

  std::set<std::string, std::less<>> seen_shards;
  std::vector<std::map<std::string, ShardEntry, std::less<>>> shard_maps(shards_v.size());
  for (std::size_t si = 0; si < shards_v.size(); ++si) {
    const json::Value s = shards_v.at(si);
    if (!s.is_object()) return Fail(Rule::kContainer, "FITQ 2.0 shard entry not an object", si);
    const auto f_v = s.find("file");
    const auto b_v = s.find("bytes");
    const auto off_v = s.find("data_offset");
    const auto sha_v = s.find("sha256");
    if (!f_v || !f_v->is_string() || !IsPlainFileName(f_v->string()) ||
        !f_v->string().ends_with(".safetensors") || IsReplyRefFilename(f_v->string()) || !b_v ||
        !b_v->uint64() || !off_v || !off_v->uint64() || !sha_v || !sha_v->is_string() ||
        !IsLowerHex64(sha_v->string())) {
      return Fail(Rule::kContainer, "FITQ 2.0 shard descriptor invalid", si);
    }
    if (!seen_shards.emplace(f_v->string()).second) {
      return Fail(Rule::kContainer, "FITQ 2.0 duplicate shard filename in manifest", si);
    }
    auto opened = OpenCheckpointFile(dir / f_v->string(), si);
    if (!opened) return std::unexpected(opened.error());
    if (opened->bytes != *b_v->uint64()) {
      return Fail(Rule::kBounds, "FITQ 2.0 shard byte size disagrees with manifest", si);
    }
    auto hdr = ReadSafetensorsHeader(opened->fd.get(), static_cast<std::uint32_t>(si),
                                     opened->bytes, *off_v->uint64());
    if (!hdr) return std::unexpected(hdr.error());
    shard_maps[si] = std::move(hdr->entries);
    ckpt.files.push_back(SourceFile{
        .name = std::string(f_v->string()),
        .path = opened->path,
        .bytes = opened->bytes,
        .device = opened->device,
        .inode = opened->inode,
        .parsed = hdr->parsed,
    });
  }

  ckpt.files.push_back(SourceFile{
      .name = std::string(kManifestName),
      .path = manifest_file->path,
      .bytes = manifest_file->bytes,
      .device = manifest_file->device,
      .inode = manifest_file->inode,
      .parsed = {manifest_file->bytes, base::Sha256().Update(*manifest_text).Finish()},
  });

  // Read config.json (if present) for model metadata and record its receipt.
  // Do NOT reject when its bytes differ from meta.model.config_sha256 (FITQ 2.0
  // injects quantization_config into config.json).
  auto cfg_opt = OpenCheckpointFileIfPresent(dir / "config.json", ckpt.files.size());
  if (!cfg_opt) return std::unexpected(cfg_opt.error());
  if (*cfg_opt) {
    auto cfg_text = ReadDocument(**cfg_opt, kMaxConfigBytes, ckpt.files.size());
    if (!cfg_text) return std::unexpected(cfg_text.error());
    auto cfg_doc = json::Parse(
        *cfg_text, json::Limits{.max_bytes = kMaxConfigBytes, .max_depth = kMaxConfigDepth});
    if (!cfg_doc || !cfg_doc->root().is_object()) {
      return Fail(Rule::kConfig, "invalid FITQ 2.0 config.json");
    }
    if (const auto mt = cfg_doc->root().find("model_type"); mt && mt->is_string()) {
      ckpt.architecture = std::string(mt->string());
    }
    constexpr std::array<std::string_view, 1> kSkip = {"quantization_config"};
    auto flat = FlattenMetadata(cfg_doc->root(), kSkip);
    if (!flat) return std::unexpected(flat.error());
    ckpt.metadata = std::move(*flat);
    ckpt.files.push_back(SourceFile{
        .name = "config.json",
        .path = (*cfg_opt)->path,
        .bytes = (*cfg_opt)->bytes,
        .device = (*cfg_opt)->device,
        .inode = (*cfg_opt)->inode,
        .parsed = {(*cfg_opt)->bytes, base::Sha256().Update(*cfg_text).Finish()},
    });
  }
  if (auto aux = CollectHfAuxiliaryDocuments(dir, ckpt.files, ckpt.skipped, ckpt.metadata); !aux) {
    return std::unexpected(aux.error());
  }
  if (const auto model_v = meta.find("model"); model_v && model_v->is_object()) {
    if (ckpt.architecture.empty()) {
      if (const auto mt = model_v->find("model_type"); mt && mt->is_string()) {
        ckpt.architecture = std::string(mt->string());
      }
    }
    if (const auto cs = model_v->find("config_sha256"); cs && cs->is_string()) {
      ckpt.metadata.push_back(
          MetaEntry{.key = "fitq.original_config_sha256", .value = std::string(cs->string())});
    }
  }
  ckpt.metadata.push_back(MetaEntry{.key = "fitq.version", .value = std::int64_t{2}});
  ckpt.metadata.push_back(MetaEntry{.key = "fitq.snapshot", .value = std::string("2.0-dev")});
  std::uint16_t a8_block_size = 0;
  if (const auto bs = meta.find("a8_block_size")) {
    const auto u = bs->uint64();
    if (!u) {
      return Fail(Rule::kUnsupported, "FITQ 2.0 a8_block_size must be an integer (0, 64, or 128)");
    }
    const auto v = *u;
    if (v != 0 && v != 64 && v != 128) {
      return Fail(Rule::kUnsupported, "FITQ 2.0 a8_block_size must be 0, 64, or 128");
    }
    a8_block_size = static_cast<std::uint16_t>(v);
    ckpt.metadata.push_back(
        MetaEntry{.key = "fitq.a8_block_size", .value = static_cast<std::int64_t>(v)});
  }
  ckpt.metadata.push_back(MetaEntry{.key = "fitq.weights_sha256",
                                    .value = std::string(meta.find("weights_sha256")->string())});

  std::vector<std::set<std::string, std::less<>>> claimed(shard_maps.size());
  auto lookup_part = [&](std::uint32_t shard_idx,
                         std::string_view st_name) -> std::optional<ShardEntry> {
    if (shard_idx >= shard_maps.size()) return std::nullopt;
    const auto it = shard_maps[shard_idx].find(st_name);
    if (it == shard_maps[shard_idx].end()) return std::nullopt;
    claimed[shard_idx].emplace(st_name);
    return it->second;
  };

  struct SignRec {
    std::uint64_t n = 0;
    std::uint64_t block = 0;
    Extent extent{};
  };
  std::map<std::string, SignRec, std::less<>> signs;
  std::map<std::string, ShardEntry, std::less<>> ple_scales;
  std::set<std::string, std::less<>> emitted_ple_scales;

  // Pass 1: validate names, bounds-check shard index before narrowing, collect signs & PLE scales.
  for (std::size_t ti = 0; ti < tensors_v.size(); ++ti) {
    const std::string_view tname = tensors_v.key(ti);
    if (!IsSafeTensorName(tname)) return Fail(Rule::kContainer, "unsafe FITQ 2.0 tensor name");
    const json::Value rec = tensors_v.member(ti);
    if (!rec.is_object()) return Fail(Rule::kContainer, "FITQ 2.0 tensor record not an object");
    const auto kind_v = rec.find("kind");
    const auto shard_v = rec.find("shard");
    const auto parts_v = rec.find("parts");
    if (!kind_v || !kind_v->is_string() || !shard_v || !shard_v->uint64() || !parts_v ||
        !parts_v->is_object()) {
      return Fail(Rule::kContainer, "FITQ 2.0 tensor record malformed");
    }
    const std::uint64_t si64 = *shard_v->uint64();
    if (si64 >= shard_maps.size()) {
      return Fail(Rule::kBounds, "FITQ 2.0 shard index out of range");
    }
    const auto si = static_cast<std::uint32_t>(si64);
    const std::string_view kind = kind_v->string();
    if (kind == "signs") {
      const auto n_v = rec.find("n");
      const auto b_v = rec.find("block");
      const auto bits_v = parts_v->find("bits");
      if (!n_v || !n_v->uint64() || !b_v || !b_v->uint64() || !bits_v || !bits_v->is_string()) {
        return Fail(Rule::kContainer, "FITQ 2.0 signs record malformed");
      }
      const std::uint64_t n = *n_v->uint64();
      const std::uint64_t block = *b_v->uint64();
      if (!format::IsFitqPowerOfTwo(block) || n == 0 || n % block != 0) {
        return Fail(Rule::kContainer, "FITQ 2.0 signs block invalid");
      }
      const auto ent = lookup_part(si, bits_v->string());
      if (!ent || ent->dtype != "U32" || format::FitqSignBytes(n) != ent->extent.bytes) {
        return Fail(Rule::kContainer, "FITQ 2.0 signs entry missing or wrong size", si);
      }
      signs.emplace(std::string(tname), SignRec{.n = n, .block = block, .extent = ent->extent});
    } else if (kind == "exact" && tname.ends_with(".ngram_embedding.weight_scale")) {
      const auto data_v = parts_v->find("data");
      if (!data_v || !data_v->is_string()) {
        return Fail(Rule::kContainer, "FITQ 2.0 PLE weight_scale missing data part", si);
      }
      const auto ent = lookup_part(si, data_v->string());
      if (!ent || (ent->dtype != "BF16" && ent->dtype != "F32" && ent->dtype != "F16")) {
        return Fail(Rule::kContainer, "FITQ 2.0 PLE weight_scale invalid dtype", si);
      }
      const std::uint64_t expect_bytes = ent->dtype == "F32" ? 4ULL : 2ULL;
      if (ent->shape.size() != 1 || ent->shape[0] != 1 || ent->extent.bytes != expect_bytes) {
        return Fail(Rule::kContainer, "FITQ 2.0 PLE weight_scale must be scalar [1]", si);
      }
      ple_scales.emplace(std::string(tname), *ent);
    }
  }

  // Pass 2: emit normalized Checkpoint tensors with unique physical part names.
  for (std::size_t ti = 0; ti < tensors_v.size(); ++ti) {
    const std::string_view tname = tensors_v.key(ti);
    const json::Value rec = tensors_v.member(ti);
    const std::string_view kind = rec.find("kind")->string();
    const auto si = static_cast<std::uint32_t>(*rec.find("shard")->uint64());
    const json::Value parts_v = *rec.find("parts");
    if (kind == "signs") continue;
    if (kind == "exact" && tname.ends_with(".ngram_embedding.weight_scale")) continue;

    if (kind == "exact") {
      const auto data_v = parts_v.find("data");
      if (!data_v || !data_v->is_string()) {
        return Fail(Rule::kContainer, "FITQ 2.0 exact record missing data part", si);
      }
      const auto ent = lookup_part(si, data_v->string());
      if (!ent) return Fail(Rule::kContainer, "FITQ 2.0 exact part not found in shard", si);
      if (const auto dt_v = rec.find("dtype");
          !dt_v || !dt_v->is_string() || dt_v->string() != ent->dtype) {
        return Fail(Rule::kContainer, "FITQ 2.0 exact dtype disagrees with manifest", si);
      }
      if (const auto sh_v = rec.find("shape"); !sh_v || !ShapeMatchesJson(ent->shape, *sh_v)) {
        return Fail(Rule::kContainer, "FITQ 2.0 exact shape disagrees with manifest", si);
      }
      const auto enc = format::EncodingOfDtype(ent->dtype);
      if (!enc) return Fail(Rule::kUnsupported, "FITQ 2.0 exact dtype unsupported", si);

      const std::size_t shard_pos = tname.find(".ngram_embedding.shard_");
      const std::size_t ple_shard_pos = tname.find(".ple.shard_");
      if (*enc == Encoding::kF8E4M3 && ent->shape.size() == 2 &&
          (shard_pos != std::string_view::npos || ple_shard_pos != std::string_view::npos)) {
        const std::string scale_key =
            shard_pos != std::string_view::npos
                ? std::string(tname.substr(0, shard_pos)) + ".ngram_embedding.weight_scale"
                : std::string(tname.substr(0, ple_shard_pos)) + ".ple.weight_scale";
        const auto sc_it = ple_scales.find(scale_key);
        if (sc_it == ple_scales.end()) {
          return Fail(Rule::kContainer, "FITQ 2.0 F8 PLE shard missing paired weight_scale", si);
        }
        const std::uint64_t rows = ent->shape[0];
        const std::uint64_t cols = ent->shape[1];
        std::uint64_t expected_bytes = 0;
        if (rows == 0 || cols == 0 || rows > std::numeric_limits<std::uint32_t>::max() ||
            cols > std::numeric_limits<std::uint32_t>::max() ||
            !CheckedMul(rows, cols, expected_bytes) || ent->extent.bytes != expected_bytes) {
          return Fail(Rule::kContainer, "FITQ 2.0 PLE shard geometry or size invalid", si);
        }
        format::TensorFormat tf{
            .encoding = Encoding::kFp8Scaled,
            .params = {.block_rows = static_cast<std::uint32_t>(rows),
                       .block_cols = static_cast<std::uint32_t>(cols)},
            .layout = Layout::kSplit,
            .shape = {.ne = {cols, rows, 1, 1}, .rank = 2},
        };
        if (!format::Validate(tf)) {
          return Fail(Rule::kContainer, "FITQ 2.0 PLE shard format invalid", si);
        }
        ckpt.tensors.push_back(Tensor{.name = std::string(tname),
                                      .format = tf,
                                      .part = PartRole::kCodes,
                                      .extent = ent->extent,
                                      .dtype = "F8_E4M3",
                                      .dims = ent->shape});
        // Emit the shared BF16 scalar scale ONCE (never duplicated per shard).
        if (emitted_ple_scales.emplace(scale_key).second) {
          const auto sc_enc = format::EncodingOfDtype(sc_it->second.dtype);
          ckpt.tensors.push_back(
              Tensor{.name = scale_key,
                     .format = tf,
                     .part = PartRole::kBlockScales,
                     .extent = sc_it->second.extent,
                     .dtype = format::DtypeOfEncoding(*sc_enc).value_or("BF16"),
                     .dims = sc_it->second.shape.size() == 1
                                 ? std::vector<std::uint64_t>{sc_it->second.shape[0], 1}
                                 : sc_it->second.shape,
                     .scalar_storage = sc_enc == Encoding::kF32 ? std::nullopt : sc_enc});
        }
        continue;
      }

      const auto shape = ShapeFromDims(ent->shape);
      if (!shape) return Fail(Rule::kContainer, "FITQ 2.0 exact shape overflow", si);
      format::TensorFormat tf{.encoding = *enc, .layout = Layout::kDense, .shape = *shape};
      const auto tf_parts = format::PartsOf(tf);
      if (!tf_parts || tf_parts->Find(PartRole::kData)->bytes != ent->extent.bytes) {
        return Fail(Rule::kContainer, "FITQ 2.0 exact byte size mismatch", si);
      }
      ckpt.tensors.push_back(Tensor{.name = std::string(tname),
                                    .format = tf,
                                    .part = PartRole::kData,
                                    .extent = ent->extent,
                                    .dtype = format::DtypeOfEncoding(*enc).value_or(""),
                                    .dims = ent->shape});
    } else if (kind == "packed" || kind == "plain8") {
      const auto sh_v = rec.find("shape");
      const auto rin_v = rec.find("rot_in");
      const auto rout_v = rec.find("rot_out");
      if (!sh_v || !sh_v->is_array() || sh_v->size() != 2 || !rin_v || !rout_v ||
          !rin_v->uint64() || !rout_v->uint64()) {
        return Fail(Rule::kContainer, "FITQ 2.0 matrix record malformed", si);
      }
      const std::uint64_t n = sh_v->at(0).uint64().value_or(0);
      const std::uint64_t k = sh_v->at(1).uint64().value_or(0);
      const std::uint64_t rot_in = *rin_v->uint64();
      const std::uint64_t rot_out = *rout_v->uint64();
      if (n == 0 || k == 0 || !format::IsFitqPowerOfTwo(rot_in) ||
          !format::IsFitqPowerOfTwo(rot_out) || rot_in > format::kFitqMaxRotIn ||
          rot_out > format::kFitqMaxRotOut || k % rot_in != 0 || n % rot_out != 0) {
        return Fail(Rule::kContainer, "FITQ 2.0 matrix shape/rotation invalid", si);
      }
      std::uint64_t srow_bytes = 0;
      if (!CheckedMul(n, 4ULL, srow_bytes)) {
        return Fail(Rule::kBounds, "FITQ 2.0 s_row size overflow", si);
      }
      const auto srow_v = parts_v.find("s_row");
      if (!srow_v || !srow_v->is_string()) {
        return Fail(Rule::kContainer, "FITQ 2.0 matrix missing s_row", si);
      }
      const auto srow_ent = lookup_part(si, srow_v->string());
      if (!srow_ent || srow_ent->dtype != "F32" || srow_ent->extent.bytes != srow_bytes) {
        return Fail(Rule::kContainer, "FITQ 2.0 s_row invalid or wrong size", si);
      }

      std::optional<Extent> in_sign_ext;
      if (rot_in > 1) {
        const auto sin_v = rec.find("sign_in");
        if (!sin_v || !sin_v->is_string()) {
          return Fail(Rule::kContainer, "FITQ 2.0 matrix missing sign_in", si);
        }
        const auto it = signs.find(sin_v->string());
        if (it == signs.end() || it->second.n != k || it->second.block != rot_in) {
          return Fail(Rule::kContainer, "FITQ 2.0 sign_in missing or mismatched", si);
        }
        in_sign_ext = it->second.extent;
      }
      std::optional<Extent> out_sign_ext;
      if (rot_out > 1) {
        const auto os_v = parts_v.find("out_signs");
        if (!os_v || !os_v->is_string()) {
          return Fail(Rule::kContainer, "FITQ 2.0 matrix missing out_signs", si);
        }
        const auto os_ent = lookup_part(si, os_v->string());
        if (!os_ent || os_ent->dtype != "U32" || format::FitqSignBytes(n) != os_ent->extent.bytes) {
          return Fail(Rule::kContainer, "FITQ 2.0 out_signs invalid or wrong size", si);
        }
        out_sign_ext = os_ent->extent;
      }

      FitqCode fcode = FitqCode::kPlain8;
      std::uint32_t unit_bits = 0;
      std::optional<ShardEntry> codes_ent;
      if (kind == "packed") {
        const auto code_v = rec.find("code");
        const auto unit_v = rec.find("unit");
        if (!code_v || !code_v->is_string() || !unit_v || !unit_v->is_number()) {
          return Fail(Rule::kContainer, "FITQ 2.0 packed record missing code/unit", si);
        }
        const auto parsed_code = format::FitqCodeByName(code_v->string());
        const auto* ci = parsed_code ? format::FitqCodeInfoOf(*parsed_code) : nullptr;
        if (!ci || !ci->v2_allowed) {
          return Fail(Rule::kUnsupported, "FITQ 2.0 packed code unsupported or illegal in v2", si);
        }
        const double unit_d = unit_v->float64().value_or(0.0);
        if (!format::IsValidFitqUnit(unit_d)) {
          return Fail(Rule::kContainer, "FITQ 2.0 unit must be positive finite exact binary32", si);
        }
        fcode = *parsed_code;
        unit_bits = std::bit_cast<std::uint32_t>(static_cast<float>(unit_d));
        const auto st_v = parts_v.find("streams");
        if (!st_v || !st_v->is_string()) {
          return Fail(Rule::kContainer, "FITQ 2.0 packed record missing streams", si);
        }
        codes_ent = lookup_part(si, st_v->string());
        if (!codes_ent || codes_ent->dtype != "U32" ||
            format::FitqTileStreamBytes(fcode, k, n) != codes_ent->extent.bytes) {
          return Fail(Rule::kContainer, "FITQ 2.0 streams invalid or wrong size", si);
        }
      } else {
        const auto u8_v = parts_v.find("u8");
        if (!u8_v || !u8_v->is_string()) {
          return Fail(Rule::kContainer, "FITQ 2.0 plain8 missing u8", si);
        }
        codes_ent = lookup_part(si, u8_v->string());
        if (!codes_ent || codes_ent->dtype != "U8" ||
            format::FitqPlain8Bytes(k, n) != codes_ent->extent.bytes) {
          return Fail(Rule::kContainer, "FITQ 2.0 plain8 u8 invalid or wrong size", si);
        }
      }

      format::TensorFormat tf{
          .encoding = Encoding::kFitqTrellis,
          .params = {.fitq_code = fcode,
                     .fitq_scale = format::AffineScale::kF32,
                     .rot_in = static_cast<std::uint16_t>(rot_in),
                     .rot_out = static_cast<std::uint16_t>(rot_out),
                     .fitq_a8_block_size = rot_in == 1 ? std::uint16_t{0} : a8_block_size,
                     .unit_bits = unit_bits,
                     .fitq_input_major = true,
                     .fitq_a16_only = (rot_in == 1)},
          .layout = Layout::kFitqTiles,
          .shape = {.ne = {k, n, 1, 1}, .rank = 2},
      };
      if (!format::Validate(tf)) {
        return Fail(Rule::kContainer, "FITQ 2.0 matrix format rejected", si);
      }
      const std::string base(tname);
      ckpt.tensors.push_back(Tensor{.name = base + ".streams",
                                    .format = tf,
                                    .part = PartRole::kCodes,
                                    .extent = codes_ent->extent,
                                    .dtype = kind == "packed" ? "U32" : "U8",
                                    .dims = {n, k}});
      ckpt.tensors.push_back(Tensor{.name = base + ".s_row",
                                    .format = tf,
                                    .part = PartRole::kBlockScales,
                                    .extent = srow_ent->extent,
                                    .dtype = "F32",
                                    .dims = {n}});
      if (in_sign_ext) {
        ckpt.tensors.push_back(Tensor{.name = base + ".in_signs",
                                      .format = tf,
                                      .part = PartRole::kInputSigns,
                                      .extent = *in_sign_ext,
                                      .dtype = "U32",
                                      .dims = {*format::FitqSignWords(k)}});
      }
      if (out_sign_ext) {
        ckpt.tensors.push_back(Tensor{.name = base + ".out_signs",
                                      .format = tf,
                                      .part = PartRole::kOutputSigns,
                                      .extent = *out_sign_ext,
                                      .dtype = "U32",
                                      .dims = {*format::FitqSignWords(n)}});
      }
    } else {
      return Fail(Rule::kUnsupported, "FITQ 2.0 unknown tensor storage kind", si);
    }
  }

  for (std::size_t si = 0; si < shard_maps.size(); ++si) {
    if (claimed[si].size() != shard_maps[si].size()) {
      return Fail(Rule::kContainer, "FITQ 2.0 shard contains unindexed non-padding tensor", si);
    }
  }
  if (emitted_ple_scales.size() != ple_scales.size()) {
    return Fail(Rule::kContainer, "FITQ 2.0 unmatched PLE weight_scale");
  }
  std::ranges::sort(ckpt.metadata, {}, &MetaEntry::key);
  for (std::size_t i = 1; i < ckpt.metadata.size(); ++i) {
    if (ckpt.metadata[i - 1].key == ckpt.metadata[i].key) {
      return Fail(Rule::kContainer, "FITQ 2.0 duplicate metadata key");
    }
  }
  return ckpt;
}

}  // namespace llmp::import
