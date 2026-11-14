// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "golden.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <system_error>
#include <utility>

#include "base/sha256.h"

#ifndef LLMP_GOLDEN_SOURCE_EXPERIMENTS
#error "LLMP_GOLDEN_SOURCE_EXPERIMENTS must name the source tree's docs/experiments"
#endif

namespace llmp::test_support::golden {
namespace {

namespace fs = std::filesystem;
namespace json = base::json;

constexpr std::uintmax_t kMaxGoldenBytes = std::uintmax_t{256} << 20U;    // goldens live in Git
constexpr std::uintmax_t kMaxSmallJsonBytes = std::uintmax_t{16} << 20U;  // provenance, manifest

std::unexpected<std::string> Fail(std::string what) { return std::unexpected(std::move(what)); }

std::expected<std::string, std::string> ReadFile(const fs::path& path, std::uintmax_t cap) {
  std::error_code ec;
  const auto size = fs::file_size(path, ec);
  if (ec) return Fail(std::format("{}: {}", path.string(), ec.message()));
  if (size > cap)
    return Fail(std::format("{}: {} bytes, over the {} cap", path.string(), size, cap));
  std::ifstream in(path, std::ios::binary);
  if (!in) return Fail(std::format("{}: cannot open", path.string()));
  std::string text(static_cast<std::size_t>(size), '\0');
  in.read(text.data(), static_cast<std::streamsize>(size));
  if (!in || std::cmp_not_equal(in.gcount(), size)) {
    return Fail(std::format("{}: short read", path.string()));
  }
  return text;
}

std::string HexDigest(std::string_view bytes) {
  base::Sha256 h;
  h.Update(bytes);
  return base::ToHex(h.Finish());
}

bool IsHex(std::string_view text, std::size_t length) {
  return text.size() == length && std::ranges::all_of(text, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

std::expected<json::Value, std::string> Member(const json::Value& object, std::string_view key,
                                               std::string_view where) {
  if (!object.is_object()) return Fail(std::format("{}: not an object", where));
  auto found = object.find(key);
  if (!found) return Fail(std::format("{}: no \"{}\"", where, key));
  return *found;
}

std::expected<std::string, std::string> String(const json::Value& object, std::string_view key,
                                               std::string_view where) {
  auto value = Member(object, key, where);
  if (!value) return std::unexpected(value.error());
  if (!value->is_string() || value->string().empty()) {
    return Fail(std::format("{}: \"{}\" is not a non-empty string", where, key));
  }
  return std::string(value->string());
}

std::expected<std::uint64_t, std::string> Count(const json::Value& object, std::string_view key,
                                                std::string_view where) {
  auto value = Member(object, key, where);
  if (!value) return std::unexpected(value.error());
  const auto n = value->int64();
  if (!value->is_integer() || !n || *n < 0) {
    return Fail(std::format("{}: \"{}\" is not a non-negative integer", where, key));
  }
  return static_cast<std::uint64_t>(*n);
}

std::expected<json::Document, std::string> ParseJson(const std::string& text,
                                                     std::string_view where) {
  json::Limits limits;
  limits.max_bytes = std::max<std::size_t>(limits.max_bytes, text.size());
  auto doc = json::Parse(text, limits);
  if (!doc) return Fail(std::format("{}: {}", where, doc.error().ToString()));
  return std::move(*doc);
}

// The archive's revision manifest agrees with the checkpoint the provenance
// names: same repository and commit, every recorded file present with the
// recorded size and SHA-256, and on disk at that size.
std::expected<void, std::string> VerifyCheckpoint(const fs::path& archive, Checkpoint& ckpt) {
  const fs::path dir = archive / "hf" / (ckpt.repo + "@" + ckpt.revision);
  const fs::path manifest_path = dir / "llmp-archive.json";
  auto text = ReadFile(manifest_path, kMaxSmallJsonBytes);
  if (!text) {
    return Fail(std::format("checkpoint {}@{} is not in the archive: {}", ckpt.repo, ckpt.revision,
                            text.error()));
  }
  const std::string where = manifest_path.string();
  auto doc = ParseJson(*text, where);
  if (!doc) return std::unexpected(doc.error());
  const auto root = doc->root();
  auto format = String(root, "format", where);
  if (!format) return std::unexpected(format.error());
  if (*format != "llmp-archive-checkpoint") return Fail(where + ": not a revision manifest");
  auto repo = String(root, "repo", where);
  auto commit = String(root, "commit", where);
  if (!repo) return std::unexpected(repo.error());
  if (!commit) return std::unexpected(commit.error());
  if (*repo != ckpt.repo || *commit != ckpt.revision) {
    return Fail(std::format("{}: manifest names {}@{}, the provenance {}@{}", where, *repo, *commit,
                            ckpt.repo, ckpt.revision));
  }
  auto files = Member(root, "files", where);
  if (!files) return std::unexpected(files.error());
  if (!files->is_array()) return Fail(where + ": \"files\" is not an array");
  for (const auto& want : ckpt.files) {
    std::optional<json::Value> entry;
    for (std::size_t i = 0; i < files->size(); ++i) {
      const auto f = files->at(i);
      const auto path = f.find("path");
      if (path && path->is_string() && path->string() == want.path) {
        entry = f;
        break;
      }
    }
    if (!entry) return Fail(std::format("{}: lists no {}", where, want.path));
    const auto present = entry->find("present");
    if (!present || !present->is_bool() || !present->boolean()) {
      return Fail(std::format("{}: {} is not present", where, want.path));
    }
    auto size = Count(*entry, "size", where);
    if (!size) return std::unexpected(size.error());
    const auto sha = entry->find("sha256");
    if (*size != want.size || !sha || !sha->is_string() || sha->string() != want.sha256) {
      return Fail(std::format("{}: {} differs from the provenance (size {} vs {}, sha256 {})",
                              where, want.path, *size, want.size,
                              sha && sha->is_string() ? sha->string() : "null"));
    }
    std::error_code ec;
    const auto on_disk = fs::file_size(dir / want.path, ec);
    if (ec || on_disk != want.size) {
      return Fail(std::format("{}: {} on disk is {} bytes, the manifest's {}", dir.string(),
                              want.path, ec ? 0 : on_disk, want.size));
    }
  }
  ckpt.dir = dir;
  return {};
}

// The generator is a file of the source tree and the image is one the
// registry (tools/reference/images/images.json) knows.
std::expected<void, std::string> CheckRegistered(const Provenance& p, const fs::path& source_root,
                                                 std::string_view where) {
  if (source_root.empty()) return Fail(std::format("{}: no source root to check against", where));
  if (p.generator.contains("..") || p.generator.starts_with('/')) {
    return Fail(std::format("{}: generator {} escapes the source tree", where, p.generator));
  }
  std::error_code ec;
  if (!fs::is_regular_file(source_root / p.generator, ec)) {
    return Fail(std::format("{}: generator {} is not a file of the source tree {}", where,
                            p.generator, source_root.string()));
  }
  const fs::path registry_path = source_root / "tools" / "reference" / "images" / "images.json";
  auto text = ReadFile(registry_path, kMaxSmallJsonBytes);
  if (!text) return std::unexpected(text.error());
  auto doc = ParseJson(*text, registry_path.string());
  if (!doc) return std::unexpected(doc.error());
  const auto at = p.image.find("@sha256:");
  const std::string digest = p.image.substr(at + 1);  // "sha256:<hex>"
  const json::Value root = doc->root();
  if (!root.is_object()) return Fail(registry_path.string() + ": not an object");
  for (std::size_t m = 0; m < root.size(); ++m) {
    const std::string_view name = root.key(m);
    const json::Value entry = root.member(m);
    if (name == "allowed_images") {
      if (!entry.is_array()) return Fail(registry_path.string() + ": allowed_images not an array");
      for (std::size_t i = 0; i < entry.size(); ++i) {
        auto image = String(entry.at(i), "image", registry_path.string());
        if (!image) continue;
        const auto image_at = image->find("@sha256:");
        if (image_at != std::string::npos && image->substr(image_at + 1) == digest) return {};
      }
    } else if (entry.is_object()) {
      auto id = String(entry, "image_id", registry_path.string());
      if (id && *id == digest) return {};
    }
  }
  return Fail(
      std::format("{}: image {} is not registered in {}", where, p.image, registry_path.string()));
}

std::expected<Provenance, std::string> ParseProvenance(const json::Value& root,
                                                       std::string_view where) {
  auto format = String(root, "format", where);
  if (!format) return std::unexpected(format.error());
  if (*format != kProvenanceFormat) {
    return Fail(std::format("{}: format {}, not {}", where, *format, kProvenanceFormat));
  }
  Provenance p;
  for (auto [key, out] : {std::pair{"generator", &p.generator}, std::pair{"command", &p.command},
                          std::pair{"image", &p.image}, std::pair{"source_pin", &p.source_pin},
                          std::pair{"host", &p.host}, std::pair{"date", &p.date}}) {
    auto value = String(root, key, where);
    if (!value) return std::unexpected(value.error());
    *out = std::move(*value);
  }
  if (!p.generator.starts_with("tools/reference/")) {
    return Fail(std::format("{}: generator {} is not under tools/reference/", where, p.generator));
  }
  const auto at = p.image.find("@sha256:");
  if (at == std::string::npos || !IsHex(std::string_view(p.image).substr(at + 8), 64)) {
    return Fail(std::format("{}: image {} is not pinned by digest", where, p.image));
  }
  auto checkpoints = Member(root, "checkpoints", where);
  if (!checkpoints) return std::unexpected(checkpoints.error());
  if (!checkpoints->is_array()) return Fail(std::format("{}: checkpoints is not an array", where));
  for (std::size_t i = 0; i < checkpoints->size(); ++i) {
    const auto c = checkpoints->at(i);
    Checkpoint ckpt;
    auto repo = String(c, "repo", where);
    auto revision = String(c, "revision", where);
    if (!repo) return std::unexpected(repo.error());
    if (!revision) return std::unexpected(revision.error());
    if (std::ranges::count(*repo, '/') != 1 || repo->contains("..")) {
      return Fail(std::format("{}: repository {} is not <org>/<name>", where, *repo));
    }
    if (!IsHex(*revision, 40)) {
      return Fail(std::format("{}: revision {} is not a 40-hex commit", where, *revision));
    }
    ckpt.repo = std::move(*repo);
    ckpt.revision = std::move(*revision);
    auto files = Member(c, "files", where);
    if (!files) return std::unexpected(files.error());
    if (!files->is_array() || files->size() == 0) {
      return Fail(std::format("{}: {} names no input files", where, ckpt.repo));
    }
    for (std::size_t j = 0; j < files->size(); ++j) {
      const auto f = files->at(j);
      CheckpointFile file;
      auto path = String(f, "path", where);
      auto sha = String(f, "sha256", where);
      auto size = Count(f, "size", where);
      if (!path) return std::unexpected(path.error());
      if (!sha) return std::unexpected(sha.error());
      if (!size) return std::unexpected(size.error());
      if (path->starts_with('/') || path->contains("..") || !IsHex(*sha, 64)) {
        return Fail(std::format("{}: bad file record {} for {}", where, *path, ckpt.repo));
      }
      file.path = std::move(*path);
      file.sha256 = std::move(*sha);
      file.size = *size;
      ckpt.files.push_back(std::move(file));
    }
    p.checkpoints.push_back(std::move(ckpt));
  }
  return p;
}

std::expected<const Checkpoint*, std::string> FindCheckpoint(const Provenance& p,
                                                             std::string_view repo) {
  for (const auto& c : p.checkpoints) {
    if (c.repo == repo) return &c;
  }
  return Fail(std::format("the provenance names no checkpoint {}", repo));
}

std::size_t DTypeBytes(DType t) {
  switch (t) {
    case DType::kF64:
    case DType::kI64:
      return 8;
    case DType::kF32:
    case DType::kI32:
      return 4;
    case DType::kF16:
    case DType::kBF16:
    case DType::kI16:
      return 2;
    case DType::kI8:
    case DType::kU8:
    case DType::kBool:
      return 1;
  }
  return 0;
}

std::optional<DType> ParseDType(std::string_view name) {
  static constexpr std::array<std::pair<std::string_view, DType>, 10> kNames{
      {{"F64", DType::kF64},
       {"F32", DType::kF32},
       {"F16", DType::kF16},
       {"BF16", DType::kBF16},
       {"I64", DType::kI64},
       {"I32", DType::kI32},
       {"I16", DType::kI16},
       {"I8", DType::kI8},
       {"U8", DType::kU8},
       {"BOOL", DType::kBool}}};
  for (const auto& [n, t] : kNames) {
    if (n == name) return t;
  }
  return std::nullopt;
}

template <typename T>
T LoadLe(const std::byte* p) {
  static_assert(std::endian::native == std::endian::little);
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

float HalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = (h >> 15U) & 1U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t mant = h & 0x3FFU;
  float magnitude = 0.0F;
  if (exp == 0) {
    magnitude = std::ldexp(static_cast<float>(mant), -24);
  } else if (exp == 31) {
    magnitude = mant == 0 ? std::numeric_limits<float>::infinity()
                          : std::numeric_limits<float>::quiet_NaN();
  } else {
    magnitude = std::ldexp(static_cast<float>(mant | 0x400U), static_cast<int>(exp) - 25);
  }
  return sign != 0 ? -magnitude : magnitude;
}

}  // namespace

Paths DefaultPaths() {
  Paths paths{.source_root = LLMP_GOLDEN_SOURCE_ROOT,
              .experiments = LLMP_GOLDEN_SOURCE_EXPERIMENTS,
              .archive = "/mnt/llm/checkpoints"};
  // NOLINTBEGIN(concurrency-mt-unsafe): read once, before any test thread.
  if (const char* src = std::getenv("LLMP_GOLDEN_SOURCE_ROOT"); src != nullptr && *src != '\0') {
    paths.source_root = src;
  }
  if (const char* root = std::getenv("LLMP_GOLDEN_ROOT"); root != nullptr && *root != '\0') {
    paths.experiments = root;
  }
  if (const char* archive = std::getenv("LLMP_CHECKPOINTS");
      archive != nullptr && *archive != '\0') {
    paths.archive = archive;
  }
  // NOLINTEND(concurrency-mt-unsafe)
  return paths;
}

namespace {
// The provenance, checked, and the golden's bytes, which it records.
std::expected<std::pair<std::string, Provenance>, std::string> LoadProvenanceAndBytes(
    const Paths& paths, std::string_view experiment, std::string_view output) {
  // An experiment, or one arm of it (experiment/arm, its own golden/: P1c).
  const auto slash = experiment.find('/');
  const bool nested_ok = slash == std::string_view::npos ||
                         (slash > 0 && slash + 1 < experiment.size() &&
                          experiment.find('/', slash + 1) == std::string_view::npos);
  if (experiment.empty() || !nested_ok || experiment.contains("..") || output.empty() ||
      output.contains('/') || output == "provenance.json") {
    return Fail(std::format("bad golden name {}/{}", experiment, output));
  }
  const fs::path path = paths.experiments / experiment / "golden" / "provenance.json";
  auto text = ReadFile(path, kMaxSmallJsonBytes);
  if (!text) return Fail(std::format("golden without provenance: {}", text.error()));
  const std::string where = path.string();
  auto doc = ParseJson(*text, where);
  if (!doc) return std::unexpected(doc.error());
  auto provenance = ParseProvenance(doc->root(), where);
  if (!provenance) return std::unexpected(provenance.error());
  if (auto registered = CheckRegistered(*provenance, paths.source_root, where); !registered) {
    return std::unexpected(registered.error());
  }

  auto outputs = Member(doc->root(), "outputs", where);
  if (!outputs) return std::unexpected(outputs.error());
  auto record = Member(*outputs, output, where + " outputs");
  if (!record) return std::unexpected(record.error());
  auto bytes = Count(*record, "bytes", where);
  auto sha = String(*record, "sha256", where);
  if (!bytes) return std::unexpected(bytes.error());
  if (!sha) return std::unexpected(sha.error());
  const fs::path golden_path = path.parent_path() / output;
  auto golden = ReadFile(golden_path, kMaxGoldenBytes);
  if (!golden) return std::unexpected(golden.error());
  if (golden->size() != *bytes || HexDigest(*golden) != *sha) {
    return Fail(std::format("{}: not the bytes its provenance records ({} bytes, sha256 {})",
                            golden_path.string(), *bytes, *sha));
  }

  for (auto& ckpt : provenance->checkpoints) {
    auto verified = VerifyCheckpoint(paths.archive, ckpt);
    if (!verified) return std::unexpected(verified.error());
  }
  return std::pair{std::move(*golden), std::move(*provenance)};
}
}  // namespace

std::expected<Provenance, std::string> LoadProvenance(const Paths& paths,
                                                      std::string_view experiment,
                                                      std::string_view output) {
  auto loaded = LoadProvenanceAndBytes(paths, experiment, output);
  if (!loaded) return std::unexpected(loaded.error());
  return std::move(loaded->second);
}

std::expected<const Checkpoint*, std::string> JsonGolden::checkpoint(std::string_view repo) const {
  return FindCheckpoint(provenance_, repo);
}

std::expected<JsonGolden, std::string> LoadJson(const Paths& paths, std::string_view experiment,
                                                std::string_view file) {
  if (!file.ends_with(".json")) return Fail(std::format("{} is not a .json golden", file));
  auto loaded = LoadProvenanceAndBytes(paths, experiment, file);
  if (!loaded) return std::unexpected(loaded.error());
  auto doc = ParseJson(loaded->first, file);
  if (!doc) return std::unexpected(doc.error());
  JsonGolden golden;
  golden.document_ = std::move(*doc);
  golden.provenance_ = std::move(loaded->second);
  return golden;
}

std::uint64_t Tensor::elements() const {
  std::uint64_t n = 1;
  for (const auto d : shape) n *= d;
  return n;
}

std::expected<std::vector<double>, std::string> Tensor::AsDoubles() const {
  const std::size_t width = DTypeBytes(dtype);
  const std::size_t n = bytes.size() / width;
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::byte* p = bytes.data() + (i * width);
    switch (dtype) {
      case DType::kF64:
        out[i] = LoadLe<double>(p);
        break;
      case DType::kF32:
        out[i] = LoadLe<float>(p);
        break;
      case DType::kF16:
        out[i] = HalfToFloat(LoadLe<std::uint16_t>(p));
        break;
      case DType::kBF16:
        out[i] = std::bit_cast<float>(std::uint32_t{LoadLe<std::uint16_t>(p)} << 16U);
        break;
      case DType::kI64: {
        const auto v = LoadLe<std::int64_t>(p);
        if (v > (std::int64_t{1} << 53) || v < -(std::int64_t{1} << 53)) {
          return Fail(std::format("{}[{}] = {} is not exact as a double", name, i, v));
        }
        out[i] = static_cast<double>(v);
        break;
      }
      case DType::kI32:
        out[i] = LoadLe<std::int32_t>(p);
        break;
      case DType::kI16:
        out[i] = LoadLe<std::int16_t>(p);
        break;
      case DType::kI8:
        out[i] = LoadLe<std::int8_t>(p);
        break;
      case DType::kU8:
      case DType::kBool:
        out[i] = LoadLe<std::uint8_t>(p);
        break;
    }
  }
  return out;
}

std::expected<std::vector<float>, std::string> Tensor::AsFloats() const {
  if (dtype != DType::kF32 && dtype != DType::kF16 && dtype != DType::kBF16) {
    return Fail(std::format("{} is not a float32-exact tensor", name));
  }
  auto wide = AsDoubles();
  if (!wide) return std::unexpected(wide.error());
  return std::vector<float>(wide->begin(), wide->end());
}

std::expected<std::vector<Tensor>, std::string> ParseSafetensors(
    std::span<const std::byte> bytes, std::vector<std::pair<std::string, std::string>>* metadata) {
  if (bytes.size() < 8) return Fail("safetensors: shorter than its header length");
  const auto header_bytes = LoadLe<std::uint64_t>(bytes.data());
  if (header_bytes > bytes.size() - 8) return Fail("safetensors: header past the end");
  const std::string header(reinterpret_cast<const char*>(bytes.data() + 8),
                           static_cast<std::size_t>(header_bytes));
  auto doc = ParseJson(header, "safetensors header");
  if (!doc) return std::unexpected(doc.error());
  const auto root = doc->root();
  if (!root.is_object()) return Fail("safetensors: header is not an object");
  const std::span<const std::byte> data = bytes.subspan(8 + header_bytes);
  std::vector<Tensor> tensors;
  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string name(root.key(i));
    const auto entry = root.member(i);
    if (name == "__metadata__") {
      if (!entry.is_object()) return Fail("safetensors: __metadata__ is not an object");
      for (std::size_t m = 0; m < entry.size(); ++m) {
        if (!entry.member(m).is_string()) return Fail("safetensors: metadata value not a string");
        if (metadata != nullptr) {
          metadata->emplace_back(std::string(entry.key(m)), std::string(entry.member(m).string()));
        }
      }
      continue;
    }
    auto dtype_name = String(entry, "dtype", name);
    if (!dtype_name) return std::unexpected(dtype_name.error());
    const auto dtype = ParseDType(*dtype_name);
    if (!dtype) return Fail(std::format("safetensors: {} has dtype {}", name, *dtype_name));
    auto shape = Member(entry, "shape", name);
    auto offsets = Member(entry, "data_offsets", name);
    if (!shape) return std::unexpected(shape.error());
    if (!offsets) return std::unexpected(offsets.error());
    if (!shape->is_array() || !offsets->is_array() || offsets->size() != 2) {
      return Fail(std::format("safetensors: {} has a malformed shape or offsets", name));
    }
    Tensor t{.name = name, .dtype = *dtype, .shape = {}, .bytes = {}};
    std::uint64_t elements = 1;
    for (std::size_t d = 0; d < shape->size(); ++d) {
      const auto dim = shape->at(d).int64();
      if (!dim || *dim < 0) return Fail(std::format("safetensors: {} has a bad dimension", name));
      t.shape.push_back(static_cast<std::uint64_t>(*dim));
      if (__builtin_mul_overflow(elements, t.shape.back(), &elements)) {
        return Fail(std::format("safetensors: {} overflows", name));
      }
    }
    const auto begin = offsets->at(0).int64();
    const auto end = offsets->at(1).int64();
    std::uint64_t want = 0;
    if (!begin || !end || *begin < 0 || *end < *begin || std::cmp_greater(*end, data.size()) ||
        __builtin_mul_overflow(elements, DTypeBytes(*dtype), &want) ||
        std::cmp_not_equal(want, *end - *begin)) {
      return Fail(std::format("safetensors: {} has inconsistent offsets", name));
    }
    const auto first =
        data.subspan(static_cast<std::size_t>(*begin), static_cast<std::size_t>(want));
    t.bytes.assign(first.begin(), first.end());
    tensors.push_back(std::move(t));
  }
  return tensors;
}

std::expected<const Tensor*, std::string> TensorGolden::find(std::string_view name) const {
  for (const auto& t : tensors_) {
    if (t.name == name) return &t;
  }
  return Fail(std::format("the golden holds no tensor {}", name));
}

std::expected<const Checkpoint*, std::string> TensorGolden::checkpoint(
    std::string_view repo) const {
  return FindCheckpoint(provenance_, repo);
}

std::expected<TensorGolden, std::string> LoadSafetensors(const Paths& paths,
                                                         std::string_view experiment,
                                                         std::string_view file) {
  if (!file.ends_with(".safetensors")) {
    return Fail(std::format("{} is not a .safetensors golden", file));
  }
  auto loaded = LoadProvenanceAndBytes(paths, experiment, file);
  if (!loaded) return std::unexpected(loaded.error());
  TensorGolden golden;
  auto tensors = ParseSafetensors(std::as_bytes(std::span(loaded->first)), &golden.metadata_);
  if (!tensors) return std::unexpected(std::format("{}: {}", file, tensors.error()));
  golden.tensors_ = std::move(*tensors);
  golden.provenance_ = std::move(loaded->second);
  return golden;
}

}  // namespace llmp::test_support::golden
