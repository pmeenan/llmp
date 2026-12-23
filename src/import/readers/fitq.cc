// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/readers/fitq.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <unordered_map>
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

constexpr std::uint64_t kPrefixBytes = 16;
constexpr std::uint32_t kFitqVersion1 = 1;
constexpr std::size_t kHex64 = 64;
constexpr std::size_t kStreamChunkBytes = std::size_t{1} << 20U;

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::uint64_t file = 0) {
  return std::unexpected(Error{.rule = rule, .reason = reason, .file = file});
}

bool CheckedMul(std::uint64_t a, std::uint64_t b, std::uint64_t& out) {
  return !__builtin_mul_overflow(a, b, &out);
}

std::uint32_t ReadU32Le(const std::byte* p) {
  std::uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

std::uint64_t ReadU64Le(const std::byte* p) {
  std::uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

bool IsLowerHex64(std::string_view s) {
  if (s.size() != kHex64) return false;
  return std::ranges::all_of(
      s, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

bool IsPlainFileName(std::string_view name) {
  if (name.empty() || name == "." || name == "..") return false;
  if (name.find('/') != std::string_view::npos || name.find('\\') != std::string_view::npos) {
    return false;
  }
  return std::ranges::all_of(name, [](unsigned char c) { return c >= 0x20U && c != 0x7FU; });
}

bool IsSafeTensorName(std::string_view name) {
  if (name.empty() || name.size() > kMaxNameBytes) return false;
  return std::ranges::all_of(name, [](unsigned char c) { return c >= 0x20U && c != 0x7FU; });
}

bool VerifyFitq1Signature(std::string_view unpadded_json, std::string_view expected_hex) {
  if (!IsLowerHex64(expected_hex)) return false;
  constexpr std::string_view kNeedle = "\"signature\":\"";
  const std::size_t pos = unpadded_json.find(kNeedle);
  if (pos == std::string_view::npos) return false;
  if (unpadded_json.find(kNeedle, pos + kNeedle.size()) != std::string_view::npos) return false;
  const std::size_t hex_off = pos + kNeedle.size();
  if (hex_off + kHex64 + 1 > unpadded_json.size()) return false;
  if (unpadded_json.substr(hex_off, kHex64) != expected_hex) return false;
  if (unpadded_json[hex_off + kHex64] != '"') return false;
  const std::string zeros(kHex64, '0');
  base::Sha256 h;
  h.Update(unpadded_json.substr(0, hex_off));
  h.Update(zeros);
  h.Update(unpadded_json.substr(hex_off + kHex64));
  return base::ToHex(h.Finish()) == expected_hex;
}

// Locate the raw JSON substring of a member value inside a JSON object
// without re-serializing numbers. Non-recursive state machine.
std::optional<std::string_view> SkipJsonValue(std::string_view s, std::size_t& pos) {
  while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
    ++pos;
  }
  if (pos >= s.size()) return std::nullopt;
  const std::size_t start = pos;
  const char c = s[pos];
  if (c == '{' || c == '[') {
    std::vector<char> stack;
    stack.push_back(c == '{' ? '}' : ']');
    ++pos;
    bool in_str = false;
    while (pos < s.size() && !stack.empty()) {
      const char ch = s[pos++];
      if (in_str) {
        if (ch == '\\') {
          if (pos >= s.size()) return std::nullopt;
          ++pos;
        } else if (ch == '"') {
          in_str = false;
        }
      } else {
        if (ch == '"') {
          in_str = true;
        } else if (ch == '{') {
          stack.push_back('}');
        } else if (ch == '[') {
          stack.push_back(']');
        } else if (ch == '}' || ch == ']') {
          if (stack.back() != ch) return std::nullopt;
          stack.pop_back();
        }
      }
    }
    if (!stack.empty()) return std::nullopt;
    return s.substr(start, pos - start);
  }
  if (c == '"') {
    ++pos;
    while (pos < s.size()) {
      const char ch = s[pos++];
      if (ch == '\\') {
        if (pos >= s.size()) return std::nullopt;
        ++pos;
      } else if (ch == '"') {
        return s.substr(start, pos - start);
      }
    }
    return std::nullopt;
  }
  while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' && s[pos] != ' ' &&
         s[pos] != '\t' && s[pos] != '\n' && s[pos] != '\r') {
    ++pos;
  }
  if (pos == start) return std::nullopt;
  return s.substr(start, pos - start);
}

std::optional<std::string_view> FindRawObjectMember(std::string_view obj,
                                                    std::string_view wanted_key) {
  std::size_t pos = 0;
  while (pos < obj.size() && obj[pos] != '{') ++pos;
  if (pos >= obj.size()) return std::nullopt;
  ++pos;
  while (pos < obj.size()) {
    while (pos < obj.size() &&
           (obj[pos] == ' ' || obj[pos] == '\t' || obj[pos] == '\n' || obj[pos] == '\r')) {
      ++pos;
    }
    if (pos >= obj.size() || obj[pos] == '}') return std::nullopt;
    if (obj[pos] != '"') return std::nullopt;
    const std::size_t kstart = ++pos;
    while (pos < obj.size()) {
      const char ch = obj[pos++];
      if (ch == '\\') {
        if (pos >= obj.size()) return std::nullopt;
        ++pos;
      } else if (ch == '"') {
        break;
      }
    }
    const std::string_view key = obj.substr(kstart, pos - 1 - kstart);
    while (pos < obj.size() &&
           (obj[pos] == ' ' || obj[pos] == '\t' || obj[pos] == '\n' || obj[pos] == '\r')) {
      ++pos;
    }
    if (pos >= obj.size() || obj[pos] != ':') return std::nullopt;
    ++pos;
    const auto val = SkipJsonValue(obj, pos);
    if (!val) return std::nullopt;
    if (key == wanted_key) return *val;
    while (pos < obj.size() &&
           (obj[pos] == ' ' || obj[pos] == '\t' || obj[pos] == '\n' || obj[pos] == '\r')) {
      ++pos;
    }
    if (pos < obj.size() && obj[pos] == ',') {
      ++pos;
      continue;
    }
    break;
  }
  return std::nullopt;
}

bool VerifyFitq1WeightsSha256(std::string_view unpadded_json, std::string_view expected_hex) {
  if (!IsLowerHex64(expected_hex)) return false;
  const auto meta_raw = FindRawObjectMember(unpadded_json, "meta");
  const auto tensors_raw = FindRawObjectMember(unpadded_json, "tensors");
  if (!meta_raw || !tensors_raw) return false;
  const auto tsha_raw = FindRawObjectMember(*meta_raw, "tensor_sha256");
  if (!tsha_raw) return false;
  base::Sha256 h;
  h.Update("{\"tensor_sha256\":");
  h.Update(*tsha_raw);
  h.Update(",\"tensors\":");
  h.Update(*tensors_raw);
  h.Update("}");
  return base::ToHex(h.Finish()) == expected_hex;
}

struct RawPartSpan {
  std::string tensor_name;
  std::string part_name;
  std::uint64_t offset = 0;
  std::uint64_t nbytes = 0;
};

struct SignInfo {
  std::uint64_t n = 0;
  std::uint64_t block = 0;
  Extent extent{};
};

std::optional<format::Shape> ShapeFromSafetensorsDims(std::span<const std::uint64_t> dims) {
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

std::optional<std::uint64_t> ParsePartPair(json::Value v, std::uint64_t& out_offset,
                                           std::uint64_t& out_bytes) {
  if (!v.is_array() || v.size() != 2) return std::nullopt;
  const auto off = v.at(0).uint64();
  const auto len = v.at(1).uint64();
  if (!off || !len || *len == 0) return std::nullopt;
  out_offset = *off;
  out_bytes = *len;
  return *len;
}

std::expected<std::vector<std::uint64_t>, Error> ReadShape(json::Value v) {
  if (!v.is_array() || v.size() > kMaxRank) {
    return Fail(Rule::kContainer, "FITQ tensor shape must be an array of at most 8 dimensions");
  }
  std::vector<std::uint64_t> dims;
  dims.reserve(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) {
    const auto d = v.at(i).uint64();
    if (!d || *d == 0) {
      return Fail(Rule::kContainer, "FITQ tensor shape dimension must be positive");
    }
    dims.push_back(*d);
  }
  return dims;
}

bool CheckExactTopKeys(json::Value root) {
  if (!root.is_object() || root.size() != 4) return false;
  return root.find("format") && root.find("version") && root.find("meta") && root.find("tensors");
}

bool CheckNamesObject(json::Value meta) {
  const auto names = meta.find("names");
  if (!names || !names->is_object() || names->size() != 4) return false;
  for (std::string_view k : {"embedding", "experts", "head", "layers"}) {
    const auto v = names->find(k);
    if (!v || !v->is_string() || v->string().empty()) return false;
  }
  return true;
}

std::expected<std::uint64_t, Error> ValidatePrefix(std::span<const std::byte> header_prefix,
                                                   std::uint64_t file_bytes) {
  if (file_bytes < kPrefixBytes || header_prefix.size() < kPrefixBytes) {
    return Fail(Rule::kContainer, "FITQ file shorter than 16-byte prefix");
  }
  const auto* p = reinterpret_cast<const unsigned char*>(header_prefix.data());
  if (p[0] != 'F' || p[1] != 'I' || p[2] != 'T' || p[3] != 'Q') {
    return Fail(Rule::kFileType, "FITQ magic mismatch");
  }
  const std::uint32_t version = ReadU32Le(header_prefix.data() + 4);
  if (version != kFitqVersion1) {
    return Fail(Rule::kUnsupported, "FITQ container version is not 1");
  }
  const std::uint64_t hlen = ReadU64Le(header_prefix.data() + 8);
  if (hlen == 0 || hlen > kMaxFitqHeaderBytes) {
    return Fail(Rule::kBounds, "FITQ header length out of bounds");
  }
  if ((kPrefixBytes + hlen) % kFitqPartAlignment != 0) {
    return Fail(Rule::kBounds, "FITQ data offset (16 + H) is not 64-byte aligned");
  }
  if (kPrefixBytes + hlen > file_bytes) {
    return Fail(Rule::kContainer, "FITQ header extends past EOF");
  }
  return hlen;
}

std::expected<std::string_view, Error> StripAndCheckSpacePadding(std::string_view padded_header) {
  std::size_t end = padded_header.size();
  while (end > 0 && padded_header[end - 1] == ' ') --end;
  const std::size_t pad = padded_header.size() - end;
  if (pad >= kFitqPartAlignment) {
    return Fail(Rule::kBounds, "FITQ header padding is not minimal (>= 64 spaces)");
  }
  if (end == 0 || padded_header[end - 1] != '}') {
    return Fail(Rule::kContainer, "FITQ header JSON does not end with '}'");
  }
  return padded_header.substr(0, end);
}

std::expected<void, Error> StreamZeroGapCheck(int fd, std::uint64_t file_off, std::uint64_t gap) {
  if (gap == 0) return {};
  std::array<std::byte, kFitqPartAlignment> buf{};
  if (gap > buf.size()) return Fail(Rule::kBounds, "FITQ inter-part gap >= 64 bytes");
  const auto slice = std::span(buf).first(static_cast<std::size_t>(gap));
  if (auto ok = ReadExactly(fd, file_off, slice, 0); !ok) return std::unexpected(ok.error());
  for (std::byte b : slice) {
    if (b != std::byte{0}) {
      return Fail(Rule::kContainer, "FITQ inter-part alignment gap is non-zero");
    }
  }
  return {};
}

std::expected<void, Error> StreamHashRange(int fd, std::uint64_t offset, std::uint64_t len,
                                           base::Sha256& h, std::vector<std::byte>& scratch) {
  std::uint64_t done = 0;
  while (done < len) {
    const auto chunk =
        static_cast<std::size_t>(std::min<std::uint64_t>(scratch.size(), len - done));
    const auto span = std::span(scratch).first(chunk);
    if (auto ok = ReadExactly(fd, offset + done, span, 0); !ok) return std::unexpected(ok.error());
    h.Update(span);
    done += chunk;
  }
  return {};
}

std::expected<std::vector<std::filesystem::path>, Error> FindFitqFilesInDir(
    const std::filesystem::path& dir) {
  std::error_code ec;
  std::filesystem::directory_iterator it(dir, ec);
  if (ec) return Fail(Rule::kIo, "cannot list FITQ directory");
  std::vector<std::filesystem::path> found;
  for (; it != std::filesystem::directory_iterator(); it.increment(ec)) {
    if (ec) return Fail(Rule::kIo, "cannot advance FITQ directory iterator");
    std::error_code fec;
    if (it->is_regular_file(fec) && !fec && it->path().extension() == ".fitq") {
      found.push_back(it->path());
    }
  }
  return found;
}

std::expected<void, Error> SortAndDeduplicateMetadata(std::vector<MetaEntry>& metadata) {
  std::ranges::sort(metadata, {}, &MetaEntry::key);
  for (std::size_t i = 1; i < metadata.size(); ++i) {
    if (metadata[i - 1].key == metadata[i].key) {
      return Fail(Rule::kContainer, "FITQ duplicate metadata key");
    }
  }
  return {};
}

std::expected<Checkpoint, Error> ParseHeaderAndBuild(
    std::string_view unpadded_json, std::uint64_t data_base, std::uint64_t file_bytes,
    const ParsedPrefix& parsed_receipt, std::string_view file_name, std::string_view config_json,
    std::optional<std::span<const std::byte>> full_file_bytes,
    std::optional<std::filesystem::path> source_path, std::uint64_t dev, std::uint64_t ino) {
  json::Limits limits;
  limits.max_bytes = static_cast<std::size_t>(kMaxFitqHeaderBytes);
  limits.max_depth = 64;
  limits.max_values = std::size_t{1} << 23U;
  limits.max_string_bytes = static_cast<std::size_t>(kMaxFitqHeaderBytes);
  auto doc = json::Parse(unpadded_json, limits);
  if (!doc) return Fail(Rule::kContainer, "FITQ header JSON parse error");
  const json::Value root = doc->root();
  if (!CheckExactTopKeys(root)) {
    return Fail(Rule::kContainer,
                "FITQ header must have exact top keys format/meta/tensors/version");
  }
  const auto fmt_v = root.find("format");
  const auto ver_v = root.find("version");
  const auto meta_v = root.find("meta");
  const auto tensors_v = root.find("tensors");
  if (!fmt_v->is_string() || fmt_v->string() != "FITQ") {
    return Fail(Rule::kFileType, "FITQ header format is not 'FITQ'");
  }
  if (!ver_v->is_integer() || ver_v->uint64() != kFitqVersion1) {
    return Fail(Rule::kUnsupported, "FITQ header version is not 1");
  }
  if (!meta_v->is_object() || !tensors_v->is_object()) {
    return Fail(Rule::kContainer, "FITQ meta/tensors must be objects");
  }
  const json::Value meta = *meta_v;
  const auto snap_v = meta.find("snapshot");
  const std::string_view snapshot =
      (snap_v && snap_v->is_string()) ? snap_v->string() : std::string_view{"1.0"};
  if (snapshot == "1.0" && (meta.find("sizes") || meta.find("stats"))) {
    return Fail(Rule::kContainer, "FITQ 1.0 header must not contain meta.sizes or meta.stats");
  }
  // Refuse partial files per FORMAT.md §4.2.2.
  if (const auto partial_v = meta.find("partial");
      partial_v && !partial_v->is_null() && partial_v->kind() != json::Kind::kFalse) {
    return Fail(Rule::kUnsupported, "FITQ partial checkpoint refused");
  }
  if (!CheckNamesObject(meta)) {
    return Fail(Rule::kContainer,
                "FITQ meta.names must hold embedding/experts/head/layers strings");
  }
  const auto sig_v = meta.find("signature");
  const auto wsha_v = meta.find("weights_sha256");
  const auto tsha_v = meta.find("tensor_sha256");
  if (!sig_v || !sig_v->is_string() || !VerifyFitq1Signature(unpadded_json, sig_v->string())) {
    return Fail(Rule::kContainer, "FITQ meta.signature mismatch");
  }
  if (!wsha_v || !wsha_v->is_string() ||
      !VerifyFitq1WeightsSha256(unpadded_json, wsha_v->string())) {
    return Fail(Rule::kContainer, "FITQ meta.weights_sha256 mismatch");
  }
  if (!tsha_v || !tsha_v->is_object() || tsha_v->size() != tensors_v->size()) {
    return Fail(Rule::kContainer, "FITQ meta.tensor_sha256 keys do not match tensors");
  }
  if (const auto sf_v = meta.find("source_files")) {
    if (!sf_v->is_object()) {
      return Fail(Rule::kContainer, "FITQ meta.source_files must be an object");
    }
    for (std::size_t i = 0; i < sf_v->size(); ++i) {
      const std::string_view sf_name = sf_v->key(i);
      if (!IsPlainFileName(sf_name) || sf_name.ends_with(".fitq")) {
        return Fail(Rule::kContainer, "FITQ meta.source_files contains unsafe or .fitq name");
      }
      const json::Value entry = sf_v->member(i);
      const auto bytes_v = entry.is_object() ? entry.find("bytes") : std::nullopt;
      const auto sha_v = entry.is_object() ? entry.find("sha256") : std::nullopt;
      if (!bytes_v || !bytes_v->uint64() || !sha_v || !sha_v->is_string() ||
          !IsLowerHex64(sha_v->string())) {
        return Fail(Rule::kContainer, "FITQ meta.source_files entry is malformed");
      }
    }
  }

  Checkpoint ckpt;
  ckpt.container = "fitq";
  ckpt.quantization = "fitq";
  ckpt.files.push_back(SourceFile{
      .name = std::string(file_name),
      .path = source_path.value_or(std::filesystem::path{}),
      .bytes = file_bytes,
      .device = dev,
      .inode = ino,
      .parsed = parsed_receipt,
  });

  if (!config_json.empty()) {
    auto cfg_doc = json::Parse(
        config_json, json::Limits{.max_bytes = kMaxConfigBytes, .max_depth = kMaxConfigDepth});
    if (!cfg_doc || !cfg_doc->root().is_object()) {
      return Fail(Rule::kConfig, "invalid FITQ sidecar config.json");
    }
    const auto mt = cfg_doc->root().find("model_type");
    const auto archs = cfg_doc->root().find("architectures");
    if (mt && mt->is_string() && !mt->string().empty()) {
      ckpt.architecture = std::string(mt->string());
    } else if (archs && archs->is_array() && archs->size() > 0 && archs->at(0).is_string()) {
      ckpt.architecture = std::string(archs->at(0).string());
    }
    auto flat = FlattenMetadata(cfg_doc->root());
    if (!flat) return std::unexpected(flat.error());
    ckpt.metadata = std::move(*flat);
  }
  if (ckpt.architecture.empty()) {
    if (const auto model_v = meta.find("model"); model_v && model_v->is_object()) {
      if (const auto mt = model_v->find("model_type"); mt && mt->is_string()) {
        ckpt.architecture = std::string(mt->string());
      }
    } else if (const auto drafter_v = meta.find("drafter"); drafter_v && drafter_v->is_object()) {
      ckpt.architecture = "DFlash2DraftModel";
    }
  }
  ckpt.metadata.push_back(MetaEntry{.key = "fitq.version", .value = std::int64_t{1}});
  ckpt.metadata.push_back(MetaEntry{.key = "fitq.snapshot", .value = std::string(snapshot)});
  ckpt.metadata.push_back(
      MetaEntry{.key = "fitq.weights_sha256", .value = std::string(wsha_v->string())});
  std::uint16_t a8_block_size = 0;
  if (const auto bs = meta.find("a8_block_size")) {
    const auto u = bs->uint64();
    if (!u) {
      return Fail(Rule::kUnsupported, "FITQ a8_block_size must be an integer (0, 64, or 128)");
    }
    const auto v = *u;
    if (v != 0 && v != 64 && v != 128) {
      return Fail(Rule::kUnsupported, "FITQ a8_block_size must be 0, 64, or 128");
    }
    a8_block_size = static_cast<std::uint16_t>(v);
    ckpt.metadata.push_back(
        MetaEntry{.key = "fitq.a8_block_size", .value = static_cast<std::int64_t>(v)});
  }
  if (const auto ar = meta.find("activation_route"); ar && ar->is_string()) {
    ckpt.metadata.push_back(
        MetaEntry{.key = "fitq.activation_route", .value = std::string(ar->string())});
  }
  if (const auto dr = meta.find("drafter"); dr && dr->is_object()) {
    if (const auto tgt = dr->find("target"); tgt && tgt->is_object()) {
      if (const auto mt = tgt->find("model_type"); mt && mt->is_string()) {
        ckpt.metadata.push_back(
            MetaEntry{.key = "fitq.drafter.target.model_type", .value = std::string(mt->string())});
      }
      if (const auto cs = tgt->find("config_sha256"); cs && cs->is_string()) {
        ckpt.metadata.push_back(MetaEntry{.key = "fitq.drafter.target.config_sha256",
                                          .value = std::string(cs->string())});
      }
      if (const auto ws = tgt->find("weights_sha256"); ws && ws->is_string()) {
        ckpt.metadata.push_back(MetaEntry{.key = "fitq.drafter.target.weights_sha256",
                                          .value = std::string(ws->string())});
      }
    }
  }

  std::unordered_map<std::string_view, std::string_view> tsha_map;
  tsha_map.reserve(tsha_v->size());
  for (std::size_t i = 0; i < tsha_v->size(); ++i) {
    const json::Value mv = tsha_v->member(i);
    if (!mv.is_string() || !IsLowerHex64(mv.string())) {
      return Fail(Rule::kContainer, "FITQ tensor missing valid tensor_sha256");
    }
    if (!tsha_map.emplace(tsha_v->key(i), mv.string()).second) {
      return Fail(Rule::kContainer, "FITQ meta.tensor_sha256 duplicate key");
    }
  }

  const std::uint64_t payload_bytes = file_bytes - data_base;
  std::vector<RawPartSpan> spans;
  std::map<std::string, SignInfo, std::less<>> signs;
  spans.reserve(tensors_v->size() * 2);

  for (std::size_t ti = 0; ti < tensors_v->size(); ++ti) {
    const std::string_view tname = tensors_v->key(ti);
    if (!IsSafeTensorName(tname)) return Fail(Rule::kContainer, "unsafe FITQ tensor name");
    const json::Value rec = tensors_v->member(ti);
    if (!rec.is_object()) return Fail(Rule::kContainer, "FITQ tensor record must be an object");
    const auto tsha_it = tsha_map.find(tname);
    if (tsha_it == tsha_map.end()) {
      return Fail(Rule::kContainer, "FITQ tensor missing valid tensor_sha256");
    }
    const auto parts_v = rec.find("parts");
    if (!parts_v || !parts_v->is_object() || parts_v->size() == 0) {
      return Fail(Rule::kContainer, "FITQ tensor record missing parts");
    }
    std::vector<std::pair<std::string_view, Extent>> ordered_parts;
    for (std::size_t pi = 0; pi < parts_v->size(); ++pi) {
      const std::string_view pname = parts_v->key(pi);
      std::uint64_t off = 0, len = 0;
      if (!ParsePartPair(parts_v->member(pi), off, len)) {
        return Fail(Rule::kContainer, "FITQ part [offset, nbytes] is malformed");
      }
      if (off % kFitqPartAlignment != 0) {
        return Fail(Rule::kBounds, "FITQ part offset is not 64-byte aligned");
      }
      std::uint64_t end = 0;
      if (__builtin_add_overflow(off, len, &end) || end > payload_bytes) {
        return Fail(Rule::kBounds, "FITQ part extends past EOF");
      }
      spans.push_back(RawPartSpan{
          .tensor_name = std::string(tname),
          .part_name = std::string(pname),
          .offset = off,
          .nbytes = len,
      });
      ordered_parts.emplace_back(pname, Extent{.file = 0, .offset = data_base + off, .bytes = len});
    }
    if (full_file_bytes) {
      std::ranges::sort(ordered_parts,
                        [](const auto& a, const auto& b) { return a.first < b.first; });
      base::Sha256 h;
      for (const auto& [pname, ext] : ordered_parts) {
        (void)pname;
        h.Update(full_file_bytes->subspan(static_cast<std::size_t>(ext.offset),
                                          static_cast<std::size_t>(ext.bytes)));
      }
      if (base::ToHex(h.Finish()) != tsha_it->second) {
        return Fail(Rule::kContainer, "FITQ tensor_sha256 mismatch");
      }
    }
    const auto kind_v = rec.find("kind");
    if (!kind_v || !kind_v->is_string()) {
      return Fail(Rule::kContainer, "FITQ tensor missing kind");
    }
    if (kind_v->string() == "signs") {
      const auto n_v = rec.find("n");
      const auto b_v = rec.find("block");
      const auto bits_v = parts_v->find("bits");
      if (!n_v || !b_v || !bits_v || !n_v->uint64() || !b_v->uint64()) {
        return Fail(Rule::kContainer, "FITQ signs record malformed");
      }
      const std::uint64_t n = *n_v->uint64();
      const std::uint64_t block = *b_v->uint64();
      if (n == 0 || !format::IsFitqPowerOfTwo(block) || n % block != 0) {
        return Fail(Rule::kContainer, "FITQ signs block does not divide n");
      }
      std::uint64_t off = 0, len = 0;
      if (!ParsePartPair(*bits_v, off, len) || format::FitqSignBytes(n) != len) {
        return Fail(Rule::kContainer, "FITQ signs bits byte size mismatch");
      }
      signs.emplace(std::string(tname),
                    SignInfo{.n = n,
                             .block = block,
                             .extent = {.file = 0, .offset = data_base + off, .bytes = len}});
    }
  }

  // Verify strict code-point ordering, non-overlap, zero gaps, and exact EOF.
  std::ranges::sort(spans, [](const RawPartSpan& a, const RawPartSpan& b) {
    return std::tie(a.tensor_name, a.part_name) < std::tie(b.tensor_name, b.part_name);
  });
  std::uint64_t cursor = 0;
  for (const auto& s : spans) {
    if (s.offset < cursor) return Fail(Rule::kContainer, "FITQ payload parts overlap");
    const std::uint64_t gap = s.offset - cursor;
    if (gap >= kFitqPartAlignment) {
      return Fail(Rule::kBounds, "FITQ inter-part gap >= 64 bytes");
    }
    if (full_file_bytes && gap > 0) {
      for (std::uint64_t g = cursor; g < s.offset; ++g) {
        if ((*full_file_bytes)[static_cast<std::size_t>(data_base + g)] != std::byte{0}) {
          return Fail(Rule::kContainer, "FITQ inter-part alignment gap is non-zero");
        }
      }
    }
    cursor = s.offset + s.nbytes;
  }
  if (cursor != payload_bytes) {
    return Fail(Rule::kBounds, "FITQ payload does not end exactly at last part");
  }

  // This FITQ 1.0 writer's TP2 packed gate_up records declare the gate's
  // TP-safe rotation for the whole stack. The up half kept the original
  // output rotation. See the independent weight check in the C5 record.
  const auto converter = meta.find("converter");
  const auto rotation = meta.find("rotation");
  const auto commit =
      converter && converter->is_object() ? converter->find("commit") : std::nullopt;
  const auto tp = rotation && rotation->is_object() ? rotation->find("tp_safe") : std::nullopt;
  const auto hout =
      rotation && rotation->is_object() ? rotation->find("had_block_out") : std::nullopt;
  const bool split_tp2 = commit && commit->is_string() && commit->string() == "pkg-abbf4e7018b1" &&
                         tp && tp->uint64() == 2U && hout && hout->uint64() == 128U;

  const auto a8_route = meta.find("activation_route");
  const bool force_a16 = a8_route && a8_route->is_string() && a8_route->string() == "a16";

  for (std::size_t ti = 0; ti < tensors_v->size(); ++ti) {
    const std::string_view tname = tensors_v->key(ti);
    const json::Value rec = tensors_v->member(ti);
    const std::string_view kind = rec.find("kind")->string();
    const json::Value parts_v = *rec.find("parts");
    if (kind == "signs") continue;

    const auto shape_v = rec.find("shape");
    if (!shape_v || !shape_v->is_array()) {
      return Fail(Rule::kContainer, "FITQ tensor record missing shape array");
    }
    auto dims = ReadShape(*shape_v);
    if (!dims) return std::unexpected(dims.error());

    auto part_ext = [&](std::string_view pname) -> std::optional<Extent> {
      const auto pv = parts_v.find(pname);
      if (!pv) return std::nullopt;
      std::uint64_t off = 0, len = 0;
      if (!ParsePartPair(*pv, off, len)) return std::nullopt;
      return Extent{.file = 0, .offset = data_base + off, .bytes = len};
    };

    if (kind == "exact") {
      const auto dt_v = rec.find("dtype");
      const auto data_ext = part_ext("data");
      if (!dt_v || !dt_v->is_string() || !data_ext) {
        return Fail(Rule::kContainer, "FITQ exact record malformed");
      }
      const auto enc = format::EncodingOfDtype(dt_v->string());
      if (!enc) return Fail(Rule::kUnsupported, "FITQ exact dtype unsupported");
      const auto shape = ShapeFromSafetensorsDims(*dims);
      if (!shape) return Fail(Rule::kContainer, "FITQ exact shape overflow");
      format::TensorFormat tf{.encoding = *enc, .layout = Layout::kDense, .shape = *shape};
      const auto tf_parts = format::PartsOf(tf);
      if (!tf_parts || tf_parts->Find(PartRole::kData)->bytes != data_ext->bytes) {
        return Fail(Rule::kContainer, "FITQ exact data byte size mismatch");
      }
      ckpt.tensors.push_back(Tensor{
          .name = std::string(tname),
          .format = tf,
          .part = PartRole::kData,
          .extent = *data_ext,
          .dtype = format::DtypeOfEncoding(*enc).value_or(""),
          .dims = std::move(*dims),
      });
    } else if (kind == "packed" || kind == "plain8") {
      if (dims->size() != 2) return Fail(Rule::kContainer, "FITQ matrix must be 2D");
      const std::uint64_t n = (*dims)[0];
      const std::uint64_t k = (*dims)[1];
      const auto rin_v = rec.find("rot_in");
      const auto rout_v = rec.find("rot_out");
      if (!rin_v || !rout_v || !rin_v->uint64() || !rout_v->uint64()) {
        return Fail(Rule::kContainer, "FITQ matrix missing rot_in/rot_out");
      }
      const std::uint64_t rot_in = *rin_v->uint64();
      const std::uint64_t rot_out = *rout_v->uint64();
      if (!format::IsFitqPowerOfTwo(rot_in) || !format::IsFitqPowerOfTwo(rot_out) ||
          rot_in > format::kFitqMaxRotIn || rot_out > format::kFitqMaxRotOut || k % rot_in != 0 ||
          n % rot_out != 0) {
        return Fail(Rule::kContainer, "FITQ matrix rotation block invalid");
      }
      std::uint64_t srow_bytes = 0;
      if (!CheckedMul(n, 2ULL, srow_bytes)) {
        return Fail(Rule::kBounds, "FITQ s_row size overflow");
      }
      const auto srow_ext = part_ext("s_row");
      if (!srow_ext || srow_ext->bytes != srow_bytes) {
        return Fail(Rule::kContainer, "FITQ s_row byte size mismatch");
      }
      const auto sin_v = rec.find("sign_in");
      std::optional<Extent> in_sign_ext;
      if (rot_in > 1) {
        if (!sin_v || !sin_v->is_string()) {
          return Fail(Rule::kContainer, "FITQ matrix missing sign_in for rot_in > 1");
        }
        const auto it = signs.find(sin_v->string());
        if (it == signs.end() || it->second.n != k || it->second.block != rot_in) {
          return Fail(Rule::kContainer, "FITQ sign_in record missing or mismatched");
        }
        in_sign_ext = it->second.extent;
      } else if (sin_v && !sin_v->is_null()) {
        return Fail(Rule::kContainer, "FITQ sign_in must be null when rot_in == 1");
      }
      std::optional<Extent> out_sign_ext;
      if (rot_out > 1) {
        out_sign_ext = part_ext("out_signs");
        if (!out_sign_ext || format::FitqSignBytes(n) != out_sign_ext->bytes) {
          return Fail(Rule::kContainer, "FITQ out_signs missing or mismatched");
        }
      } else if (parts_v.find("out_signs")) {
        return Fail(Rule::kContainer, "FITQ out_signs forbidden when rot_out == 1");
      }

      FitqCode fcode = FitqCode::kPlain8;
      std::uint32_t unit_bits = 0;
      std::optional<Extent> codes_ext;
      if (kind == "packed") {
        const auto code_v = rec.find("code");
        const auto unit_v = rec.find("unit");
        const auto centre_v = rec.find("centre");
        const auto l_v = rec.find("L");
        const auto ks_v = rec.find("kS");
        const auto v_v = rec.find("V");
        if (!code_v || !code_v->is_string() || !unit_v || !unit_v->is_number() || !centre_v ||
            !centre_v->is_number() || !l_v || !ks_v || !v_v) {
          return Fail(Rule::kContainer, "FITQ packed record missing required fields");
        }
        const auto parsed_code = format::FitqCodeByName(code_v->string());
        const auto* ci = parsed_code ? format::FitqCodeInfoOf(*parsed_code) : nullptr;
        if (!ci || !ci->v1_allowed) {
          return Fail(Rule::kUnsupported, "FITQ 1.0 packed code is unsupported or illegal in v1");
        }
        const double unit_d = unit_v->float64().value_or(0.0);
        if (!format::IsValidFitqUnit(unit_d)) {
          return Fail(Rule::kContainer, "FITQ unit must be finite positive exact binary32");
        }
        const double expect_centre = static_cast<double>(ci->centre_256) / 256.0;
        if (centre_v->float64().value_or(-1.0) != expect_centre ||
            l_v->uint64() != ci->state_bits || ks_v->uint64() != ci->step_bits ||
            v_v->uint64() != 4ULL) {
          return Fail(Rule::kContainer, "FITQ packed constants disagree with code type");
        }
        fcode = *parsed_code;
        unit_bits = std::bit_cast<std::uint32_t>(static_cast<float>(unit_d));
        codes_ext = part_ext("streams");
        if (!codes_ext || format::FitqTileStreamBytes(fcode, k, n) != codes_ext->bytes) {
          return Fail(Rule::kContainer, "FITQ streams byte size mismatch");
        }
      } else {
        codes_ext = part_ext("u8");
        if (!codes_ext || format::FitqPlain8Bytes(k, n) != codes_ext->bytes) {
          return Fail(Rule::kContainer, "FITQ plain8 u8 byte size mismatch");
        }
      }

      format::TensorFormat tf{
          .encoding = Encoding::kFitqTrellis,
          .params = {.fitq_code = fcode,
                     .fitq_scale = format::AffineScale::kF16,
                     .rot_in = static_cast<std::uint16_t>(rot_in),
                     .rot_out = static_cast<std::uint16_t>(rot_out),
                     .fitq_a8_block_size =
                         (force_a16 || rot_in == 1) ? std::uint16_t{0} : a8_block_size,
                     .unit_bits = unit_bits,
                     .fitq_input_major = false,
                     .fitq_a16_only = force_a16 || (rot_in == 1)},
          .layout = Layout::kFitqTiles,
          .shape = {.ne = {k, n, 1, 1}, .rank = 2},
      };
      if (!format::Validate(tf)) return Fail(Rule::kContainer, "FITQ matrix format rejected");
      const auto append = [&](const std::string& base, const format::TensorFormat& matrix,
                              Extent codes, Extent scales, std::optional<Extent> signs) {
        const auto rows = matrix.shape.ne[1];
        ckpt.tensors.push_back(Tensor{.name = base + ".streams",
                                      .format = matrix,
                                      .part = PartRole::kCodes,
                                      .extent = codes,
                                      .dtype = kind == "packed" ? "U32" : "U8",
                                      .dims = {rows, k}});
        ckpt.tensors.push_back(Tensor{.name = base + ".s_row",
                                      .format = matrix,
                                      .part = PartRole::kBlockScales,
                                      .extent = scales,
                                      .dtype = "F16",
                                      .dims = {rows}});
        if (in_sign_ext) {
          ckpt.tensors.push_back(Tensor{.name = base + ".in_signs",
                                        .format = matrix,
                                        .part = PartRole::kInputSigns,
                                        .extent = *in_sign_ext,
                                        .dtype = "U32",
                                        .dims = {*format::FitqSignWords(k)}});
        }
        if (signs) {
          ckpt.tensors.push_back(Tensor{.name = base + ".out_signs",
                                        .format = matrix,
                                        .part = PartRole::kOutputSigns,
                                        .extent = *signs,
                                        .dtype = "U32",
                                        .dims = {*format::FitqSignWords(rows)}});
        }
      };
      constexpr std::string_view suffix = "gate_up";
      const auto role = rec.find("role");
      if (split_tp2 && kind == "packed" && role && role->is_string() &&
          role->string() == "experts" && tname.ends_with(".gate_up") && rot_out == 64U) {
        // All three per-row streams are contiguous, output-major and
        // word-aligned at the split. Both projections use the same input signs.
        if (n % 256U != 0 || !out_sign_ext)
          return Fail(Rule::kContainer, "FITQ TP2 gate_up has incomplete rotation blocks");
        const auto half = [](Extent e, bool second) {
          e.bytes /= 2U;
          if (second) e.offset += e.bytes;
          return e;
        };
        const std::string prefix(tname.substr(0, tname.size() - suffix.size()));
        tf.shape.ne[1] = n / 2U;
        append(prefix + "gate_proj.weight", tf, half(*codes_ext, false), half(*srow_ext, false),
               half(*out_sign_ext, false));
        tf.params.rot_out = 128U;
        append(prefix + "up_proj.weight", tf, half(*codes_ext, true), half(*srow_ext, true),
               half(*out_sign_ext, true));
      } else {
        append(std::string(tname), tf, *codes_ext, *srow_ext, out_sign_ext);
      }
    } else if (kind == "int8row") {
      if (dims->size() != 2) return Fail(Rule::kContainer, "FITQ int8row must be 2D");
      const std::uint64_t rows = (*dims)[0];
      const std::uint64_t d = (*dims)[1];
      if (d == 0 || d % 8 != 0 || d > std::numeric_limits<std::uint32_t>::max()) {
        return Fail(Rule::kUnsupported, "FITQ int8row width unsupported");
      }
      std::uint64_t u8_bytes = 0, sc_bytes = 0;
      if (!CheckedMul(rows, d, u8_bytes) || !CheckedMul(rows, 2ULL, sc_bytes)) {
        return Fail(Rule::kBounds, "FITQ int8row byte size overflow");
      }
      const auto u8_ext = part_ext("u8");
      const auto sc_ext = part_ext("scale");
      if (!u8_ext || !sc_ext || u8_ext->bytes != u8_bytes || sc_ext->bytes != sc_bytes) {
        return Fail(Rule::kContainer, "FITQ int8row part sizes mismatch");
      }
      format::TensorFormat tf{
          .encoding = Encoding::kAffine,
          .params = {.bits = 8,
                     .group = static_cast<std::uint32_t>(d),
                     .scale = format::AffineScale::kF16,
                     .zero_point = true,
                     .symmetric = true},
          .layout = Layout::kSplit,
          .shape = {.ne = {d, rows, 1, 1}, .rank = 2},
      };
      if (!format::Validate(tf)) return Fail(Rule::kContainer, "FITQ int8row format invalid");
      const std::string base(tname);
      ckpt.tensors.push_back(Tensor{.name = base,
                                    .format = tf,
                                    .part = PartRole::kCodes,
                                    .extent = *u8_ext,
                                    .dtype = "U8",
                                    .dims = *dims});
      ckpt.tensors.push_back(Tensor{.name = base + ".scale",
                                    .format = tf,
                                    .part = PartRole::kBlockScales,
                                    .extent = *sc_ext,
                                    .dtype = "F16",
                                    .dims = {rows, 1}});
    } else if (kind == "packedrow") {
      if (dims->size() != 2) return Fail(Rule::kContainer, "FITQ packedrow must be 2D");
      const std::uint64_t rows = (*dims)[0];
      const std::uint64_t d = (*dims)[1];
      if (d == 0 || d % 32 != 0) {
        return Fail(Rule::kContainer, "FITQ packedrow width must be a multiple of 32");
      }
      const auto code_v = rec.find("code");
      const auto unit_v = rec.find("unit");
      if (!code_v || !code_v->is_string() || !unit_v || !unit_v->is_number()) {
        return Fail(Rule::kContainer, "FITQ packedrow missing code/unit");
      }
      const auto parsed_code = format::FitqCodeByName(code_v->string());
      const auto* ci = parsed_code ? format::FitqCodeInfoOf(*parsed_code) : nullptr;
      if (!ci || !ci->v1_allowed) {
        return Fail(Rule::kUnsupported, "FITQ 1.0 packedrow code unsupported");
      }
      const double unit_d = unit_v->float64().value_or(0.0);
      if (!format::IsValidFitqUnit(unit_d)) {
        return Fail(Rule::kContainer, "FITQ packedrow unit invalid");
      }
      std::uint64_t sc_bytes = 0;
      if (!CheckedMul(rows, 2ULL, sc_bytes)) {
        return Fail(Rule::kBounds, "FITQ packedrow scale size overflow");
      }
      const auto st_ext = part_ext("streams");
      const auto sc_ext = part_ext("scale");
      if (!st_ext || !sc_ext ||
          format::FitqPackedRowStreamBytes(*parsed_code, d, rows) != st_ext->bytes ||
          sc_ext->bytes != sc_bytes) {
        return Fail(Rule::kContainer, "FITQ packedrow part sizes mismatch");
      }
      format::TensorFormat tf{
          .encoding = Encoding::kFitqTrellis,
          .params = {.fitq_code = *parsed_code,
                     .fitq_scale = format::AffineScale::kF16,
                     .unit_bits = std::bit_cast<std::uint32_t>(static_cast<float>(unit_d))},
          .layout = Layout::kSplit,
          .shape = {.ne = {d, rows, 1, 1}, .rank = 2},
      };
      if (!format::Validate(tf)) return Fail(Rule::kContainer, "FITQ packedrow format invalid");
      const std::string base(tname);
      ckpt.tensors.push_back(Tensor{.name = base,
                                    .format = tf,
                                    .part = PartRole::kCodes,
                                    .extent = *st_ext,
                                    .dtype = "U32",
                                    .dims = *dims});
      ckpt.tensors.push_back(Tensor{.name = base + ".scale",
                                    .format = tf,
                                    .part = PartRole::kBlockScales,
                                    .extent = *sc_ext,
                                    .dtype = "F16",
                                    .dims = {rows, 1}});
    } else {
      return Fail(Rule::kUnsupported, "unknown FITQ tensor storage kind");
    }
  }
  if (auto ok = SortAndDeduplicateMetadata(ckpt.metadata); !ok) {
    return std::unexpected(ok.error());
  }
  return ckpt;
}

}  // namespace

bool ClaimsFitq(const std::filesystem::path& path) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec) && !ec && path.extension() == ".fitq") return true;
  if (!std::filesystem::is_directory(path, ec) || ec) return false;
  auto found = FindFitqFilesInDir(path);
  return found && !found->empty();
}

std::expected<Checkpoint, Error> ParseFitq(std::span<const std::byte> file_bytes,
                                           std::string_view file_name,
                                           std::string_view config_json) {
  auto hlen = ValidatePrefix(file_bytes, file_bytes.size());
  if (!hlen) return std::unexpected(hlen.error());
  const std::string_view padded(reinterpret_cast<const char*>(file_bytes.data() + kPrefixBytes),
                                static_cast<std::size_t>(*hlen));
  auto unpadded = StripAndCheckSpacePadding(padded);
  if (!unpadded) return std::unexpected(unpadded.error());
  const std::uint64_t data_base = kPrefixBytes + *hlen;
  const ParsedPrefix receipt{
      data_base,
      base::Sha256().Update(file_bytes.first(static_cast<std::size_t>(data_base))).Finish()};
  return ParseHeaderAndBuild(*unpadded, data_base, file_bytes.size(), receipt, file_name,
                             config_json, file_bytes, std::nullopt, 0, 0);
}

std::expected<void, Error> VerifyFitqPayload(const std::filesystem::path& path) {
  auto opened = OpenCheckpointFile(path, 0);
  if (!opened) return std::unexpected(opened.error());
  std::array<std::byte, kPrefixBytes> prefix_buf{};
  if (auto ok = ReadExactly(opened->fd.get(), 0, prefix_buf, 0); !ok) {
    return std::unexpected(ok.error());
  }
  auto hlen = ValidatePrefix(prefix_buf, opened->bytes);
  if (!hlen) return std::unexpected(hlen.error());
  std::vector<std::byte> header_buf(static_cast<std::size_t>(*hlen));
  if (auto ok = ReadExactly(opened->fd.get(), kPrefixBytes, header_buf, 0); !ok) {
    return std::unexpected(ok.error());
  }
  const std::string_view padded(reinterpret_cast<const char*>(header_buf.data()),
                                header_buf.size());
  auto unpadded = StripAndCheckSpacePadding(padded);
  if (!unpadded) return std::unexpected(unpadded.error());

  json::Limits limits;
  limits.max_bytes = static_cast<std::size_t>(kMaxFitqHeaderBytes);
  limits.max_depth = 64;
  limits.max_values = std::size_t{1} << 23U;
  limits.max_string_bytes = static_cast<std::size_t>(kMaxFitqHeaderBytes);
  auto doc = json::Parse(*unpadded, limits);
  if (!doc) return Fail(Rule::kContainer, "FITQ header JSON parse error");
  const json::Value root = doc->root();
  if (!CheckExactTopKeys(root)) {
    return Fail(Rule::kContainer,
                "FITQ header must have exact top keys format/meta/tensors/version");
  }
  const auto meta_v = root.find("meta");
  const auto tensors_v = root.find("tensors");
  if (!meta_v || !meta_v->is_object() || !tensors_v || !tensors_v->is_object()) {
    return Fail(Rule::kContainer, "FITQ header missing meta/tensors");
  }
  const auto sig_v = meta_v->find("signature");
  const auto wsha_v = meta_v->find("weights_sha256");
  if (!sig_v || !sig_v->is_string() || !VerifyFitq1Signature(*unpadded, sig_v->string())) {
    return Fail(Rule::kContainer, "FITQ meta.signature mismatch");
  }
  if (!wsha_v || !wsha_v->is_string() || !VerifyFitq1WeightsSha256(*unpadded, wsha_v->string())) {
    return Fail(Rule::kContainer, "FITQ meta.weights_sha256 mismatch");
  }
  const auto tsha_v = meta_v->find("tensor_sha256");
  if (!tsha_v || !tsha_v->is_object() || tsha_v->size() != tensors_v->size()) {
    return Fail(Rule::kContainer, "FITQ tensor_sha256 mismatch");
  }
  std::unordered_map<std::string_view, std::string_view> tsha_map;
  tsha_map.reserve(tsha_v->size());
  for (std::size_t i = 0; i < tsha_v->size(); ++i) {
    const json::Value mv = tsha_v->member(i);
    if (!mv.is_string() || !IsLowerHex64(mv.string())) {
      return Fail(Rule::kContainer, "FITQ meta.tensor_sha256 entry invalid");
    }
    if (!tsha_map.emplace(tsha_v->key(i), mv.string()).second) {
      return Fail(Rule::kContainer, "FITQ meta.tensor_sha256 duplicate key");
    }
  }
  const std::uint64_t data_base = kPrefixBytes + *hlen;
  const std::uint64_t payload_bytes = opened->bytes - data_base;
  std::vector<RawPartSpan> spans;
  std::vector<std::byte> scratch(kStreamChunkBytes);
  for (std::size_t ti = 0; ti < tensors_v->size(); ++ti) {
    const std::string_view tname = tensors_v->key(ti);
    const auto tsha_it = tsha_map.find(tname);
    const auto parts_v = tensors_v->member(ti).find("parts");
    if (tsha_it == tsha_map.end() || !parts_v || !parts_v->is_object()) {
      return Fail(Rule::kContainer, "FITQ tensor record malformed");
    }
    std::vector<std::pair<std::string_view, std::pair<std::uint64_t, std::uint64_t>>> ordered;
    for (std::size_t pi = 0; pi < parts_v->size(); ++pi) {
      std::uint64_t off = 0, len = 0, end = 0;
      if (!ParsePartPair(parts_v->member(pi), off, len)) {
        return Fail(Rule::kBounds, "FITQ part out of bounds");
      }
      if (off % kFitqPartAlignment != 0) {
        return Fail(Rule::kBounds, "FITQ part offset is not 64-byte aligned");
      }
      if (__builtin_add_overflow(off, len, &end) || end > payload_bytes) {
        return Fail(Rule::kBounds, "FITQ part out of bounds");
      }
      ordered.emplace_back(parts_v->key(pi), std::pair{off, len});
      spans.push_back(RawPartSpan{.tensor_name = std::string(tname),
                                  .part_name = std::string(parts_v->key(pi)),
                                  .offset = off,
                                  .nbytes = len});
    }
    std::ranges::sort(ordered, [](const auto& a, const auto& b) { return a.first < b.first; });
    base::Sha256 h;
    for (const auto& [pname, range] : ordered) {
      (void)pname;
      if (auto ok =
              StreamHashRange(opened->fd.get(), data_base + range.first, range.second, h, scratch);
          !ok) {
        return std::unexpected(ok.error());
      }
    }
    if (base::ToHex(h.Finish()) != tsha_it->second) {
      return Fail(Rule::kContainer, "FITQ on-disk tensor_sha256 mismatch");
    }
  }
  std::ranges::sort(spans, [](const RawPartSpan& a, const RawPartSpan& b) {
    return std::tie(a.tensor_name, a.part_name) < std::tie(b.tensor_name, b.part_name);
  });
  std::uint64_t cursor = 0;
  for (const auto& s : spans) {
    if (s.offset < cursor) return Fail(Rule::kContainer, "FITQ payload parts overlap");
    if (auto ok = StreamZeroGapCheck(opened->fd.get(), data_base + cursor, s.offset - cursor);
        !ok) {
      return std::unexpected(ok.error());
    }
    cursor = s.offset + s.nbytes;
  }
  if (cursor != payload_bytes) return Fail(Rule::kBounds, "FITQ EOF mismatch");
  return {};
}

std::expected<Checkpoint, Error> ReadFitq(const std::filesystem::path& path) {
  std::error_code ec;
  std::filesystem::path fitq_file = path;
  std::filesystem::path dir = path.parent_path();
  if (dir.empty()) dir = ".";
  if (std::filesystem::is_directory(path, ec) && !ec) {
    auto resolved_dir = CheckpointDirectory(path);
    if (!resolved_dir) return std::unexpected(resolved_dir.error());
    dir = *resolved_dir;
    auto found = FindFitqFilesInDir(dir);
    if (!found) return std::unexpected(found.error());
    if (found->size() != 1) {
      return Fail(Rule::kFileType, found->empty()
                                       ? "no .fitq file in directory"
                                       : "multiple .fitq files in directory (ambiguous)");
    }
    fitq_file = (*found)[0];
  } else if (ec) {
    return Fail(Rule::kIo, "cannot stat FITQ path");
  }
  auto opened = OpenCheckpointFile(fitq_file, 0);
  if (!opened) return std::unexpected(opened.error());

  std::array<std::byte, kPrefixBytes> prefix_buf{};
  if (auto ok = ReadExactly(opened->fd.get(), 0, prefix_buf, 0); !ok) {
    return std::unexpected(ok.error());
  }
  auto hlen = ValidatePrefix(prefix_buf, opened->bytes);
  if (!hlen) return std::unexpected(hlen.error());
  std::vector<std::byte> header_buf(static_cast<std::size_t>(*hlen));
  if (auto ok = ReadExactly(opened->fd.get(), kPrefixBytes, header_buf, 0); !ok) {
    return std::unexpected(ok.error());
  }
  const std::string_view padded(reinterpret_cast<const char*>(header_buf.data()),
                                header_buf.size());
  auto unpadded = StripAndCheckSpacePadding(padded);
  if (!unpadded) return std::unexpected(unpadded.error());

  const std::uint64_t data_base = kPrefixBytes + *hlen;
  const ParsedPrefix receipt{data_base,
                             base::Sha256().Update(prefix_buf).Update(header_buf).Finish()};

  std::string config_json;
  std::optional<SourceFile> config_file;
  const std::filesystem::path cfg_path = dir / "config.json";
  auto cfg_opt = OpenCheckpointFileIfPresent(cfg_path, 1);
  if (!cfg_opt) return std::unexpected(cfg_opt.error());
  if (*cfg_opt) {
    auto text = ReadDocument(**cfg_opt, kMaxConfigBytes, 1);
    if (!text) return std::unexpected(text.error());
    config_file = SourceFile{
        .name = "config.json",
        .path = (*cfg_opt)->path,
        .bytes = (*cfg_opt)->bytes,
        .device = (*cfg_opt)->device,
        .inode = (*cfg_opt)->inode,
        .parsed = {(*cfg_opt)->bytes, base::Sha256().Update(*text).Finish()},
    };
    config_json = std::move(*text);
  }

  auto ckpt = ParseHeaderAndBuild(*unpadded, data_base, opened->bytes, receipt,
                                  fitq_file.filename().string(), config_json, std::nullopt,
                                  opened->path, opened->device, opened->inode);
  if (!ckpt) return std::unexpected(ckpt.error());
  if (config_file) ckpt->files.push_back(std::move(*config_file));
  if (std::filesystem::is_directory(dir, ec) && !ec) {
    if (auto aux = CollectHfAuxiliaryDocuments(dir, ckpt->files, ckpt->skipped, ckpt->metadata);
        !aux) {
      return std::unexpected(aux.error());
    }
  }
  if (auto ok = SortAndDeduplicateMetadata(ckpt->metadata); !ok) {
    return std::unexpected(ok.error());
  }
  return ckpt;
}

}  // namespace llmp::import
