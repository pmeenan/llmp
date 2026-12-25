// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/api_openapi.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "base/json.h"

namespace llmp::runtime::api {
namespace {

namespace fs = std::filesystem;
namespace json = base::json;
using detail::Quoted;

constexpr std::uint64_t kMaxArtifactManifestBytes = std::uint64_t{1} << 20U;  // 1 MiB
constexpr std::uint64_t kMaxArchiveManifestBytes = std::uint64_t{16} << 20U;  // 16 MiB
constexpr std::size_t kMaxScannedEntries = 4096;

struct CatalogEntry {
  std::string_view short_name;
  std::string_view repo;
  std::string_view format;
  std::string_view modality;
  double approx_gib = 0.0;
  std::uint32_t context_length = 0;
  std::string_view recommended_drafter;
};

constexpr std::array<CatalogEntry, 27> kCatalogEntries = {{
    {.short_name = "qwen4-35b-a3b-q4_k_m",
     .repo = "unsloth/Qwen4-35B-A3B-GGUF",
     .format = "gguf-q4_k_m",
     .modality = "text+image->text",
     .approx_gib = 21.0,
     .context_length = 32768,
     .recommended_drafter = "RadixArk/Qwen4-35B-A3B-Dflash2"},
    {.short_name = "qwen4-35b-a3b-fp8",
     .repo = "Qwen/Qwen4-35B-A3B-FP8",
     .format = "fp8",
     .modality = "text+image->text",
     .approx_gib = 35.0,
     .context_length = 32768,
     .recommended_drafter = "RadixArk/Qwen4-35B-A3B-Dflash2"},
    {.short_name = "qwen4-35b-a3b-nvfp4",
     .repo = "RadixArk/Qwen4-35B-A3B-NVFP4",
     .format = "nvfp4",
     .modality = "text+image->text",
     .approx_gib = 20.0,
     .context_length = 32768,
     .recommended_drafter = "RadixArk/Qwen4-35B-A3B-Dflash2"},
    {.short_name = "qwen4-35b-a3b-mlx",
     .repo = "unsloth/Qwen4-35B-A3B-MLX-4bit",
     .format = "mlx-4bit",
     .modality = "text->text",
     .approx_gib = 20.0,
     .context_length = 32768,
     .recommended_drafter = ""},
    {.short_name = "deepseek-v4-flash-0731-q2_k_xl",
     .repo = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
     .format = "gguf-ud-q2_k_xl",
     .modality = "text->text",
     .approx_gib = 86.0,
     .context_length = 32768,
     .recommended_drafter = "dspark-q8_0"},
    {.short_name = "gemma-4-26b-a4b-it-q4_k_m",
     .repo = "unsloth/gemma-4-26B-A4B-it-GGUF",
     .format = "gguf-ud-q4_k_m",
     .modality = "text+image->text",
     .approx_gib = 16.5,
     .context_length = 8192,
     .recommended_drafter = "google/gemma-4-26B-A4B-it-assistant"},
    {.short_name = "gemma-4-26b-a4b-nvfp4",
     .repo = "nvidia/Gemma-4-26B-A4B-NVFP4",
     .format = "nvfp4",
     .modality = "text->text",
     .approx_gib = 15.0,
     .context_length = 8192,
     .recommended_drafter = ""},
    {.short_name = "gemma-4-31b-it-q4_k_xl",
     .repo = "unsloth/gemma-4-31B-it-GGUF",
     .format = "gguf-ud-q4_k_xl",
     .modality = "text+image->text",
     .approx_gib = 19.5,
     .context_length = 8192,
     .recommended_drafter = "google/gemma-4-31B-it"},
    {.short_name = "gemma-4-31b-it-nvfp4",
     .repo = "nvidia/Gemma-4-31B-IT-NVFP4",
     .format = "nvfp4",
     .modality = "text->text",
     .approx_gib = 18.0,
     .context_length = 8192,
     .recommended_drafter = ""},
    {.short_name = "gemma-4-12b-it-q4_k_m",
     .repo = "unsloth/gemma-4-12b-it-GGUF",
     .format = "gguf-q4_k_m",
     .modality = "text->text",
     .approx_gib = 7.5,
     .context_length = 8192,
     .recommended_drafter = ""},
    {.short_name = "gemma-4-e4b-it-q4_k_m",
     .repo = "unsloth/gemma-4-E4B-it-GGUF",
     .format = "gguf-q4_k_m",
     .modality = "text->text",
     .approx_gib = 5.0,
     .context_length = 8192,
     .recommended_drafter = ""},
    {.short_name = "qwen3.8-flash-next-mlx",
     .repo = "Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP",
     .format = "mlx-4bit",
     .modality = "text->text",
     .approx_gib = 24.0,
     .context_length = 32768,
     .recommended_drafter = "q4_1-mtp-bundled"},
    {.short_name = "qwen3.8-flash-next-gguf",
     .repo = "unsloth/Qwen3.8-Flash-Next-GGUF",
     .format = "gguf-ud-iq3_xxs",
     .modality = "text->text",
     .approx_gib = 18.0,
     .context_length = 32768,
     .recommended_drafter = ""},
    {.short_name = "qwen3.8-27b-nvfp4",
     .repo = "nvidia/Qwen3.8-27B-NVFP4",
     .format = "nvfp4",
     .modality = "text->text",
     .approx_gib = 16.5,
     .context_length = 32768,
     .recommended_drafter = ""},
    {.short_name = "nemotron-3.5-decision-8b-nvfp4",
     .repo = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
     .format = "nvfp4",
     .modality = "text->decision",
     .approx_gib = 5.5,
     .context_length = 8192,
     .recommended_drafter = ""},
    {.short_name = "nemotron-3.5-decision-8b-bf16",
     .repo = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
     .format = "bf16",
     .modality = "text->decision",
     .approx_gib = 16.0,
     .context_length = 8192,
     .recommended_drafter = ""},
    {.short_name = "clef-flash",
     .repo = "Cloudflare/clef-flash",
     .format = "bf16",
     .modality = "text->decision",
     .approx_gib = 17.8,
     .context_length = 4096,
     .recommended_drafter = ""},
    {.short_name = "clef-omni",
     .repo = "Cloudflare/clef-omni",
     .format = "bf16",
     .modality = "text+image+audio->decision",
     .approx_gib = 65.9,
     .context_length = 4096,
     .recommended_drafter = ""},
    {.short_name = "nemotron-3.5-lightning-30b-a3b-nvfp4",
     .repo = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
     .format = "nvfp4",
     .modality = "text->text",
     .approx_gib = 18.0,
     .context_length = 32768,
     .recommended_drafter = ""},
    {.short_name = "nemotron-3-super-120b-a12b-nvfp4",
     .repo = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
     .format = "nvfp4",
     .modality = "text->text",
     .approx_gib = 65.0,
     .context_length = 32768,
     .recommended_drafter = ""},
    {.short_name = "qwen-image-2.1",
     .repo = "Qwen/Qwen-Image-2.1",
     .format = "bf16",
     .modality = "text->image",
     .approx_gib = 40.0,
     .context_length = 0,
     .recommended_drafter = ""},
    {.short_name = "flux.2-klein-9b",
     .repo = "black-forest-labs/FLUX.2-klein-9B",
     .format = "bf16",
     .modality = "text->image",
     .approx_gib = 18.0,
     .context_length = 0,
     .recommended_drafter = ""},
    {.short_name = "ming-image-0.1-design",
     .repo = "inclusionAI/Ming-Image-0.1-Design",
     .format = "bf16",
     .modality = "text->image",
     .approx_gib = 24.0,
     .context_length = 0,
     .recommended_drafter = ""},
    {.short_name = "qwen3-tts-12hz-1.7b-base",
     .repo = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
     .format = "bf16",
     .modality = "text->audio",
     .approx_gib = 4.0,
     .context_length = 0,
     .recommended_drafter = ""},
    {.short_name = "qwen3-tts-12hz-0.6b-customvoice",
     .repo = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
     .format = "bf16",
     .modality = "text->audio",
     .approx_gib = 1.5,
     .context_length = 0,
     .recommended_drafter = ""},
    {.short_name = "whisper-large-v3-turbo",
     .repo = "openai/whisper-large-v3-turbo",
     .format = "bf16",
     .modality = "audio->text",
     .approx_gib = 1.6,
     .context_length = 0,
     .recommended_drafter = ""},
    {.short_name = "embeddinggemma-2",
     .repo = "google/embeddinggemma-2",
     .format = "bf16",
     .modality = "text->embeddings",
     .approx_gib = 0.6,
     .context_length = 2048,
     .recommended_drafter = ""},
}};

bool IsSafeSlugChar(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
         c == '_' || c == '.';
}

bool IsHex64(std::string_view s) {
  if (s.size() != 64) return false;
  return std::ranges::all_of(
      s, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

bool EqualIgnoreCase(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const char ca = (a[i] >= 'A' && a[i] <= 'Z') ? static_cast<char>(a[i] - 'A' + 'a') : a[i];
    const char cb = (b[i] >= 'A' && b[i] <= 'Z') ? static_cast<char>(b[i] - 'A' + 'a') : b[i];
    if (ca != cb) return false;
  }
  return true;
}

std::string_view TrimOws(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
  return sv;
}

std::string LowerAscii(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string JsonStringArray(std::span<const std::string> items) {
  std::string out = "[";
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i != 0) out += ',';
    json::AppendQuoted(items[i], out);
  }
  out += ']';
  return out;
}

std::optional<std::string_view> QueryFormatParam(std::string_view target) {
  const std::size_t q = target.find('?');
  if (q == std::string_view::npos) return std::nullopt;
  std::string_view query = target.substr(q + 1);
  while (!query.empty()) {
    const std::size_t amp = query.find('&');
    const std::string_view pair = amp == std::string_view::npos ? query : query.substr(0, amp);
    const std::size_t eq = pair.find('=');
    if (eq != std::string_view::npos && pair.substr(0, eq) == "format") {
      return pair.substr(eq + 1);
    }
    if (amp == std::string_view::npos) break;
    query.remove_prefix(amp + 1);
  }
  return std::nullopt;
}

double ParseQValue(std::string_view params) {
  while (!params.empty()) {
    const std::size_t semi = params.find(';');
    const std::string_view part =
        TrimOws(semi == std::string_view::npos ? params : params.substr(0, semi));
    if (part.size() > 2 && (part[0] == 'q' || part[0] == 'Q') && part[1] == '=') {
      const std::string_view val = TrimOws(part.substr(2));
      if (val.empty()) return 0.0;
      if (val == "1" || val == "1.0" || val == "1.00" || val == "1.000") return 1.0;
      if (val == "0" || val == "0.0" || val == "0.00" || val == "0.000") return 0.0;
      double q = 0.0;
      const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), q);
      if (ec == std::errc{} && ptr == val.data() + val.size() && q >= 0.0 && q <= 1.0) {
        return q;
      }
      return 0.0;
    }
    if (semi == std::string_view::npos) break;
    params.remove_prefix(semi + 1);
  }
  return 1.0;
}

std::string EscapeHtml(std::string_view in) {
  std::string out;
  out.reserve(in.size());
  for (const char c : in) {
    switch (c) {
      case '&':
        out += "&amp;";
        break;
      case '<':
        out += "&lt;";
        break;
      case '>':
        out += "&gt;";
        break;
      case '"':
        out += "&quot;";
        break;
      case '\'':
        out += "&#39;";
        break;
      default:
        out.push_back(c);
        break;
    }
  }
  return out;
}

std::optional<std::string> ReadBoundedRegularFile(const fs::path& path, std::uint64_t max_bytes) {
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(path, ec);
  if (ec || !fs::is_regular_file(st)) return std::nullopt;
  const std::uint64_t sz = fs::file_size(path, ec);
  if (ec || sz > max_bytes) return std::nullopt;
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::nullopt;
  std::string buf;
  buf.resize(static_cast<std::size_t>(sz));
  if (sz > 0) {
    in.read(buf.data(), static_cast<std::streamsize>(sz));
    if (!in) return std::nullopt;
  }
  return buf;
}

const CatalogEntry* FindCatalogEntry(std::string_view model_name) {
  if (model_name.empty()) return nullptr;
  for (const CatalogEntry& e : kCatalogEntries) {
    if (EqualIgnoreCase(model_name, e.short_name) || EqualIgnoreCase(model_name, e.repo)) {
      return &e;
    }
  }
  return nullptr;
}

bool IsValidRepoSlug(std::string_view repo) { return !HuggingFaceUrlForRepo(repo).empty(); }

bool IsValidCommitOrTag(std::string_view commit) {
  if (commit.empty() || commit.size() > 128) return false;
  if (commit == "." || commit == "..") return false;
  return std::ranges::all_of(commit, IsSafeSlugChar);
}

bool IsCatalogEntryInstalled(const CatalogEntry& entry,
                             std::span<const ModelInfo> installed_models) {
  for (const ModelInfo& m : installed_models) {
    if (EqualIgnoreCase(m.name, entry.short_name) ||
        (!m.source_repo.empty() && EqualIgnoreCase(m.source_repo, entry.repo)) ||
        (!m.hugging_face_id.empty() && EqualIgnoreCase(m.hugging_face_id, entry.repo))) {
      return true;
    }
  }
  return false;
}

std::string ModelCapabilitiesJson(const ModelInfo& m) {
  std::vector<std::string> inputs = {"text"};
  std::vector<std::string> outputs = {"text"};
  if (m.chat) {
    if (m.vision) inputs.emplace_back("image");
    if (m.audio) inputs.emplace_back("audio");
  } else if (m.speech) {
    outputs = {"audio"};
  } else if (m.transcription) {
    inputs = {"audio"};
  } else if (m.image) {
    outputs = {"image"};
  } else if (m.video) {
    outputs = {"video"};
  } else if (m.embedding) {
    if (m.vision) inputs.emplace_back("image");
    outputs = {"embeddings"};
  } else if (m.rerank || m.moderation) {
    outputs.clear();
    if (m.rerank) outputs.emplace_back("rerank");
    if (m.moderation) outputs.emplace_back("moderation");
  } else if (m.decision) {
    if (m.vision) inputs.emplace_back("image");
    if (m.audio) inputs.emplace_back("audio");
  }
  std::vector<std::string> endpoints;
  if (m.chat) {
    endpoints = {"/api/chat",    "/api/generate", "/v1/chat/completions",      "/v1/responses",
                 "/v1/realtime", "/v1/messages",  "/v1/messages/count_tokens", "/v1/completions",
                 "/tokenize",    "/detokenize"};
    if (m.vision) endpoints.emplace_back("/sdapi/v1/interrogate");
    if (m.fim) {
      endpoints.emplace_back("/v1/fim/completions");
      endpoints.emplace_back("/infill");
    }
    if (m.transcription) {
      endpoints.emplace_back("/v1/audio/transcriptions");
      if (m.translation) endpoints.emplace_back("/v1/audio/translations");
    }
  }
  if (m.embedding) {
    endpoints.emplace_back("/v1/embeddings");
    if (!m.token_embeddings)
      endpoints.insert(endpoints.end(), {"/api/embed", "/embed", "/v2/embed"});
  }
  if (m.rerank) endpoints.insert(endpoints.end(), {"/v1/rerank", "/v2/rerank", "/rerank"});
  if (m.moderation) endpoints.emplace_back("/v1/moderations");
  if (m.decision) endpoints.emplace_back("/v1/systemone");
  if (m.image) {
    endpoints.emplace_back("/v1/images/generations");
    endpoints.emplace_back("/v1/images/edits");
    endpoints.emplace_back("/sdapi/v1/txt2img");
    endpoints.emplace_back("/sdapi/v1/img2img");
    for (auto path : {"/sdapi/v1/samplers", "/sdapi/v1/schedulers", "/sdapi/v1/progress",
                      "/sdapi/v1/interrupt"})
      endpoints.emplace_back(path);
  }
  if (m.speech) endpoints.emplace_back("/v1/audio/speech");
  if (m.transcription && !m.chat) {
    endpoints.emplace_back("/v1/audio/transcriptions");
    if (m.translation) endpoints.emplace_back("/v1/audio/translations");
  }
  if (m.video) endpoints.emplace_back("/v1/videos");
  return std::format(
      R"({{"modalities":{{"input":{},"output":{}}},"streaming":{},"tools":{},"reasoning":{},)"
      R"("json_schema":{},"vision":{},"audio":{},"fim":{},"rerank":{},"moderation":{},"endpoints":{}}})",
      JsonStringArray(inputs), JsonStringArray(outputs),
      (m.chat || m.speech || m.transcription) ? "true" : "false",
      (m.chat && m.tools) ? "true" : "false", (m.chat && m.thinking) ? "true" : "false",
      m.chat ? "true" : "false", m.vision ? "true" : "false", m.audio ? "true" : "false",
      m.fim ? "true" : "false", m.rerank, m.moderation, JsonStringArray(endpoints));
}

std::string CatalogCapabilitiesJson(std::string_view modality) {
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  const std::size_t arrow = modality.find("->");
  const auto split_plus = [](std::string_view side, std::vector<std::string>& out) {
    while (!side.empty()) {
      const std::size_t plus = side.find('+');
      const std::string_view part = plus == std::string_view::npos ? side : side.substr(0, plus);
      if (!part.empty()) out.emplace_back(part);
      if (plus == std::string_view::npos) break;
      side.remove_prefix(plus + 1);
    }
  };
  if (arrow != std::string_view::npos) {
    split_plus(modality.substr(0, arrow), inputs);
    split_plus(modality.substr(arrow + 2), outputs);
  } else {
    inputs.emplace_back("text");
    outputs.emplace_back("text");
  }
  const bool is_chat = outputs.size() == 1 && outputs[0] == "text" &&
                       std::ranges::find(inputs, "text") != inputs.end();
  const bool has_vision = std::ranges::find(inputs, "image") != inputs.end();
  const bool has_audio = std::ranges::find(inputs, "audio") != inputs.end();
  return std::format(
      R"({{"modalities":{{"input":{},"output":{}}},"streaming":{},"vision":{},"audio":{}}})",
      JsonStringArray(inputs), JsonStringArray(outputs), is_chat ? "true" : "false",
      has_vision ? "true" : "false", has_audio ? "true" : "false");
}

// ---------------------------------------------------------------- imported store scan

constexpr std::string_view kEmptySha256 =
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

bool IsWeightFilename(std::string_view path) {
  const std::string low = LowerAscii(path);
  return low.ends_with(".gguf") || low.ends_with(".safetensors") || low.ends_with(".bin") ||
         low.ends_with(".pt") || low.ends_with(".pth") || low.ends_with(".onnx");
}

bool IsNonTrivialSourceFile(std::string_view path, std::uint64_t bytes, std::string_view low_sha) {
  if (bytes == 0 || !IsHex64(low_sha) || low_sha == kEmptySha256) return false;
  return IsWeightFilename(path) || bytes >= (std::uint64_t{1} << 20U);
}

struct SourceFileIdentity {
  std::uint64_t bytes = 0;
  std::string sha256;  // lowercase 64-hex
};

struct ImportedArtifact {
  std::string artifact_id;
  std::string architecture;
  std::string container;
  std::string format;
  std::string source_repo;
  std::string source_commit;
  std::uint64_t bytes = 0;
  std::vector<SourceFileIdentity> source_files;
};

std::vector<ImportedArtifact> ScanImportedStore(const fs::path& store_dir) {
  std::vector<ImportedArtifact> out;
  if (store_dir.empty()) return out;
  std::error_code ec;
  if (!fs::is_directory(store_dir, ec) || ec) return out;
  std::size_t scanned = 0;
  fs::directory_iterator it(store_dir, ec);
  for (; !ec && it != fs::directory_iterator{}; it.increment(ec)) {
    if (++scanned > kMaxScannedEntries) break;
    const fs::directory_entry& ent = *it;
    std::error_code entry_ec;
    if (ent.is_symlink(entry_ec) || entry_ec || !ent.is_directory(entry_ec) || entry_ec) {
      continue;
    }
    const std::string name = ent.path().filename().string();
    if (!IsHex64(name)) continue;
    const auto text =
        ReadBoundedRegularFile(ent.path() / "manifest.json", kMaxArtifactManifestBytes);
    if (!text) continue;
    const auto doc = json::Parse(*text, {.max_depth = 32});
    if (!doc || !doc->root().is_object()) continue;
    const json::Value& root = doc->root();
    ImportedArtifact item;
    item.artifact_id = name;
    if (const auto model = root.find("model"); model && model->is_object()) {
      if (const auto arch = model->find("architecture"); arch && arch->is_string()) {
        item.architecture = std::string(arch->string());
      }
      if (const auto cont = model->find("container"); cont && cont->is_string()) {
        item.container = std::string(cont->string());
        item.format = item.container;
      }
    }
    if (const auto files = root.find("files"); files && files->is_array()) {
      for (std::size_t i = 0; i < files->size(); ++i) {
        const json::Value f = files->at(i);
        if (!f.is_object()) continue;
        if (const auto b = f.find("bytes"); b && b->uint64()) {
          item.bytes += *b->uint64();
        } else if (const auto s = f.find("size"); s && s->uint64()) {
          item.bytes += *s->uint64();
        }
      }
    }
    const auto src_field = root.find("source");
    const auto src = (src_field && src_field->is_array()) ? src_field : root.find("sources");
    if (src && src->is_array()) {
      for (std::size_t i = 0; i < src->size(); ++i) {
        const json::Value s = src->at(i);
        if (!s.is_object()) continue;
        std::string_view src_name;
        if (const auto n = s.find("name"); n && n->is_string()) {
          src_name = n->string();
        } else if (const auto p = s.find("path"); p && p->is_string()) {
          src_name = p->string();
        }
        std::uint64_t src_bytes = 0;
        if (const auto b = s.find("bytes"); b && b->uint64()) {
          src_bytes = *b->uint64();
        } else if (const auto sz = s.find("size"); sz && sz->uint64()) {
          src_bytes = *sz->uint64();
        }
        std::string src_sha;
        if (const auto sh = s.find("sha256"); sh && sh->is_string()) {
          src_sha = LowerAscii(sh->string());
        }
        if (IsNonTrivialSourceFile(src_name, src_bytes, src_sha)) {
          item.source_files.push_back({.bytes = src_bytes, .sha256 = std::move(src_sha)});
        }
        if (item.source_repo.empty()) {
          if (const auto r = s.find("repo"); r && r->is_string() && IsValidRepoSlug(r->string())) {
            item.source_repo = std::string(r->string());
            if (const auto c = s.find("commit");
                c && c->is_string() && IsValidCommitOrTag(c->string())) {
              item.source_commit = std::string(c->string());
            }
          }
        }
      }
    }
    out.push_back(std::move(item));
  }
  std::ranges::sort(out, {}, &ImportedArtifact::artifact_id);
  return out;
}

// ---------------------------------------------------------------- archive scan

struct ArchiveFileEntry {
  std::string path;
  std::uint64_t size = 0;
  bool present = false;
  std::string sha256;
};

struct ArchiveVariantEntry {
  std::string id;
  std::string role;
  std::string container;
  std::string scheme;
  std::string present;
  std::uint64_t bytes = 0;
};

struct ArchiveItem {
  std::string id;    // <org>/<repo>@<commit>
  std::string repo;  // <org>/<repo>
  std::string commit;
  std::string updated;
  std::uint64_t total_bytes = 0;
  std::size_t files_count = 0;
  std::vector<std::string> formats;
  std::string hub_license;
  std::string hub_pipeline_tag;
  std::string hub_gated;
  std::vector<std::string> base_models;
  std::vector<ArchiveVariantEntry> variants;
  std::vector<ArchiveFileEntry> files;
  std::vector<std::string> artifact_ids;
  std::vector<std::string> active_aliases;
};

bool IsArchiveAvailable(const fs::path& archive_dir) {
  if (archive_dir.empty()) return false;
  std::error_code ec;
  if (!fs::is_directory(archive_dir, ec) || ec) return false;
  if (fs::is_regular_file(archive_dir / "llmp-archive-root.json", ec) && !ec) return true;
  ec.clear();
  if (fs::is_directory(archive_dir / "hf", ec) && !ec) return true;
  return false;
}

bool HasValidArchiveManifest(const fs::path& dir) {
  const auto text = ReadBoundedRegularFile(dir / "llmp-archive.json", kMaxArchiveManifestBytes);
  if (!text) return false;
  const auto doc = json::Parse(*text, {.max_depth = 32});
  return doc && doc->root().is_object();
}

bool ArchiveMatchesCatalogRepo(const fs::path& archive_dir, std::string_view repo) {
  if (!IsArchiveAvailable(archive_dir) || !IsValidRepoSlug(repo)) return false;
  const std::size_t slash = repo.find('/');
  const std::string_view org = repo.substr(0, slash);
  const std::string_view name = repo.substr(slash + 1);
  const fs::path org_dir = archive_dir / "hf" / org;
  std::error_code ec;
  const fs::file_status org_st = fs::symlink_status(org_dir, ec);
  if (ec || fs::is_symlink(org_st) || !fs::is_directory(org_st)) return false;
  const std::string prefix = std::string(name) + "@";
  fs::directory_iterator it(org_dir, ec);
  for (; !ec && it != fs::directory_iterator{}; it.increment(ec)) {
    const fs::directory_entry& ent = *it;
    std::error_code entry_ec;
    if (ent.is_symlink(entry_ec) || entry_ec || !ent.is_directory(entry_ec) || entry_ec) {
      continue;
    }
    const std::string fn = ent.path().filename().string();
    if (fn.size() > prefix.size() &&
        EqualIgnoreCase(std::string_view(fn).substr(0, prefix.size()), prefix) &&
        HasValidArchiveManifest(ent.path())) {
      return true;
    }
  }
  return false;
}

void CrossReferenceArchiveItem(ArchiveItem& item, std::span<const ModelInfo> active_models,
                               std::span<const ImportedArtifact> imported) {
  std::set<std::pair<std::uint64_t, std::string>> present_source_ids;
  for (const ArchiveFileEntry& f : item.files) {
    if (f.present && IsNonTrivialSourceFile(f.path, f.size, f.sha256)) {
      present_source_ids.emplace(f.size, f.sha256);
    }
  }
  for (const ModelInfo& m : active_models) {
    const std::string_view repo = !m.source_repo.empty() ? std::string_view(m.source_repo)
                                                         : std::string_view(m.hugging_face_id);
    if (!repo.empty() && EqualIgnoreCase(repo, item.repo)) {
      item.active_aliases.push_back(m.name);
      if (!m.artifact_id.empty() &&
          std::ranges::find(item.artifact_ids, m.artifact_id) == item.artifact_ids.end()) {
        item.artifact_ids.push_back(m.artifact_id);
      }
    }
  }
  for (const ImportedArtifact& art : imported) {
    bool matched = false;
    if (!art.source_repo.empty() && EqualIgnoreCase(art.source_repo, item.repo)) {
      if (art.source_commit.empty() || EqualIgnoreCase(art.source_commit, item.commit)) {
        matched = true;
      }
    }
    if (!matched && !art.source_files.empty() && !present_source_ids.empty()) {
      for (const SourceFileIdentity& sf : art.source_files) {
        if (present_source_ids.contains({sf.bytes, sf.sha256})) {
          matched = true;
          break;
        }
      }
    }
    if (matched &&
        std::ranges::find(item.artifact_ids, art.artifact_id) == item.artifact_ids.end()) {
      item.artifact_ids.push_back(art.artifact_id);
    }
  }
  std::ranges::sort(item.artifact_ids);
  std::ranges::sort(item.active_aliases);
}

std::optional<ArchiveItem> LoadArchiveDir(const fs::path& dir, std::string_view org,
                                          std::string_view repo_name, std::string_view commit,
                                          bool include_details) {
  const auto text = ReadBoundedRegularFile(dir / "llmp-archive.json", kMaxArchiveManifestBytes);
  if (!text) return std::nullopt;
  const auto doc = json::Parse(*text, {.max_depth = 32});
  if (!doc || !doc->root().is_object()) return std::nullopt;

  ArchiveItem item;
  item.repo = std::format("{}/{}", org, repo_name);
  item.commit = std::string(commit);
  item.id = std::format("{}@{}", item.repo, item.commit);
  std::set<std::string> fmt_set;

  const json::Value& root = doc->root();
  if (const auto r = root.find("repo"); r && r->is_string() && IsValidRepoSlug(r->string())) {
    item.repo = std::string(r->string());
  }
  if (const auto c = root.find("commit"); c && c->is_string() && IsValidCommitOrTag(c->string())) {
    item.commit = std::string(c->string());
  }
  item.id = std::format("{}@{}", item.repo, item.commit);
  if (const auto u = root.find("updated"); u && u->is_string()) {
    item.updated = std::string(u->string());
  }
  if (const auto hub = root.find("hub"); hub && hub->is_object()) {
    if (const auto lic = hub->find("license"); lic && lic->is_string()) {
      item.hub_license = std::string(lic->string());
    }
    if (const auto pt = hub->find("pipeline_tag"); pt && pt->is_string()) {
      item.hub_pipeline_tag = std::string(pt->string());
    }
    if (const auto g = hub->find("gated"); g) {
      if (g->is_bool()) {
        item.hub_gated = g->boolean() ? "true" : "false";
      } else if (g->is_string()) {
        item.hub_gated = std::string(g->string());
      }
    }
    if (const auto bms = hub->find("base_models"); bms && bms->is_array()) {
      for (std::size_t i = 0; i < bms->size(); ++i) {
        const json::Value bm = bms->at(i);
        if (bm.is_object()) {
          if (const auto br = bm.find("repo"); br && br->is_string()) {
            item.base_models.emplace_back(br->string());
          }
        } else if (bm.is_string()) {
          item.base_models.emplace_back(bm.string());
        }
      }
    }
  }
  if (const auto files = root.find("files"); files && files->is_array()) {
    item.files_count = files->size();
    for (std::size_t i = 0; i < files->size(); ++i) {
      const json::Value f = files->at(i);
      if (!f.is_object()) continue;
      ArchiveFileEntry fe;
      if (const auto p = f.find("path"); p && p->is_string()) fe.path = std::string(p->string());
      if (const auto s = f.find("size"); s && s->uint64()) {
        fe.size = *s->uint64();
        item.total_bytes += fe.size;
      }
      if (const auto pr = f.find("present"); pr && pr->is_bool()) fe.present = pr->boolean();
      if (const auto sh = f.find("sha256"); sh && sh->is_string()) {
        fe.sha256 = LowerAscii(sh->string());
      }
      const std::string low_path = LowerAscii(fe.path);
      if (low_path.ends_with(".gguf")) fmt_set.insert("gguf");
      if (low_path.ends_with(".safetensors")) fmt_set.insert("safetensors");
      if (include_details || (fe.present && IsNonTrivialSourceFile(fe.path, fe.size, fe.sha256))) {
        item.files.push_back(std::move(fe));
      }
    }
  }
  if (const auto variants = root.find("variants"); variants && variants->is_array()) {
    for (std::size_t i = 0; i < variants->size(); ++i) {
      const json::Value v = variants->at(i);
      if (!v.is_object()) continue;
      ArchiveVariantEntry ve;
      if (const auto id = v.find("id"); id && id->is_string()) ve.id = std::string(id->string());
      if (const auto role = v.find("role"); role && role->is_string()) {
        ve.role = std::string(role->string());
      }
      if (const auto b = v.find("bytes"); b && b->uint64()) {
        ve.bytes = *b->uint64();
      }
      if (const auto pr = v.find("present"); pr) {
        if (pr->is_bool())
          ve.present = pr->boolean() ? "true" : "false";
        else if (pr->is_string())
          ve.present = std::string(pr->string());
      }
      if (const auto det = v.find("detected"); det && det->is_object()) {
        if (const auto cont = det->find("container"); cont && cont->is_string()) {
          ve.container = std::string(cont->string());
          if (!ve.container.empty()) fmt_set.insert(ve.container);
        }
        if (const auto sch = det->find("scheme"); sch && sch->is_string()) {
          ve.scheme = std::string(sch->string());
        }
      }
      if (include_details) item.variants.push_back(std::move(ve));
    }
  }
  item.formats.assign(fmt_set.begin(), fmt_set.end());
  return item;
}

std::vector<ArchiveItem> ScanArchiveDir(const fs::path& archive_dir,
                                        std::span<const ModelInfo> active_models,
                                        std::span<const ImportedArtifact> imported,
                                        bool include_details) {
  std::vector<ArchiveItem> out;
  const fs::path hf_dir = archive_dir / "hf";
  std::error_code ec;
  if (!fs::is_directory(hf_dir, ec) || ec) return out;
  std::size_t scanned = 0;
  fs::directory_iterator org_it(hf_dir, ec);
  for (; !ec && org_it != fs::directory_iterator{} && scanned < kMaxScannedEntries;
       org_it.increment(ec)) {
    const fs::directory_entry& org_ent = *org_it;
    std::error_code org_entry_ec;
    if (org_ent.is_symlink(org_entry_ec) || org_entry_ec || !org_ent.is_directory(org_entry_ec) ||
        org_entry_ec) {
      continue;
    }
    const std::string org = org_ent.path().filename().string();
    if (org == "." || org == ".." || !std::ranges::all_of(org, IsSafeSlugChar)) continue;
    std::error_code repo_ec;
    fs::directory_iterator repo_it(org_ent.path(), repo_ec);
    for (; !repo_ec && repo_it != fs::directory_iterator{}; repo_it.increment(repo_ec)) {
      if (++scanned > kMaxScannedEntries) break;
      const fs::directory_entry& repo_ent = *repo_it;
      std::error_code repo_entry_ec;
      if (repo_ent.is_symlink(repo_entry_ec) || repo_entry_ec ||
          !repo_ent.is_directory(repo_entry_ec) || repo_entry_ec) {
        continue;
      }
      const std::string leaf = repo_ent.path().filename().string();
      const std::size_t at = leaf.rfind('@');
      if (at == std::string::npos || at == 0 || at + 1 >= leaf.size()) continue;
      const std::string_view repo_name = std::string_view(leaf).substr(0, at);
      const std::string_view commit = std::string_view(leaf).substr(at + 1);
      if (!IsValidCommitOrTag(repo_name) || !IsValidCommitOrTag(commit)) continue;
      if (auto item = LoadArchiveDir(repo_ent.path(), org, repo_name, commit, include_details)) {
        CrossReferenceArchiveItem(*item, active_models, imported);
        if (!include_details) item->files.clear();
        out.push_back(std::move(*item));
      }
    }
  }
  std::ranges::sort(out, {}, &ArchiveItem::id);
  return out;
}

std::optional<ArchiveItem> FindArchiveItemDirect(const fs::path& archive_dir,
                                                 std::string_view repo_part,
                                                 std::string_view commit_part,
                                                 std::span<const ModelInfo> active_models,
                                                 std::span<const ImportedArtifact> imported) {
  const std::size_t slash = repo_part.find('/');
  if (slash == std::string_view::npos) return std::nullopt;
  const std::string_view org = repo_part.substr(0, slash);
  const std::string_view repo_name = repo_part.substr(slash + 1);
  const fs::path org_dir = archive_dir / "hf" / org;
  std::error_code ec;
  const fs::file_status org_st = fs::symlink_status(org_dir, ec);
  if (ec || fs::is_symlink(org_st) || !fs::is_directory(org_st)) return std::nullopt;

  if (!commit_part.empty()) {
    const fs::path exact = org_dir / std::format("{}@{}", repo_name, commit_part);
    std::error_code exact_ec;
    const fs::file_status exact_st = fs::symlink_status(exact, exact_ec);
    if (!exact_ec && !fs::is_symlink(exact_st) && fs::is_directory(exact_st)) {
      if (auto item =
              LoadArchiveDir(exact, org, repo_name, commit_part, /*include_details=*/true)) {
        if (EqualIgnoreCase(item->repo, repo_part) && EqualIgnoreCase(item->commit, commit_part)) {
          CrossReferenceArchiveItem(*item, active_models, imported);
          return item;
        }
      }
    }
  }

  std::optional<ArchiveItem> best;
  const std::string prefix = std::string(repo_name) + "@";
  std::size_t scanned = 0;
  fs::directory_iterator it(org_dir, ec);
  for (; !ec && it != fs::directory_iterator{} && scanned < kMaxScannedEntries; it.increment(ec)) {
    ++scanned;
    const fs::directory_entry& ent = *it;
    std::error_code entry_ec;
    if (ent.is_symlink(entry_ec) || entry_ec || !ent.is_directory(entry_ec) || entry_ec) {
      continue;
    }
    const std::string leaf = ent.path().filename().string();
    if (leaf.size() <= prefix.size() ||
        !EqualIgnoreCase(std::string_view(leaf).substr(0, prefix.size()), prefix)) {
      continue;
    }
    const std::string_view leaf_repo = std::string_view(leaf).substr(0, repo_name.size());
    const std::string_view leaf_commit = std::string_view(leaf).substr(prefix.size());
    if (!IsValidCommitOrTag(leaf_repo) || !IsValidCommitOrTag(leaf_commit)) continue;
    if (!commit_part.empty() && !EqualIgnoreCase(leaf_commit, commit_part)) continue;
    auto item = LoadArchiveDir(ent.path(), org, leaf_repo, leaf_commit, /*include_details=*/true);
    if (!item) continue;
    if (!EqualIgnoreCase(item->repo, repo_part)) continue;
    if (!commit_part.empty() && !EqualIgnoreCase(item->commit, commit_part)) continue;
    if (!best || item->updated > best->updated ||
        (item->updated == best->updated && item->commit > best->commit)) {
      best = std::move(*item);
    }
  }
  if (best) {
    CrossReferenceArchiveItem(*best, active_models, imported);
  }
  return best;
}

std::string RenderArchiveItemJson(const ArchiveItem& item, bool include_details) {
  const std::string hf_url = HuggingFaceUrlForRepo(item.repo);
  std::string out = std::format(
      R"({{"id":{},"repo":{},"commit":{},"huggingface_url":{},"total_bytes":{},"files_count":{},)"
      R"("formats":{},"imported":{},"artifact_ids":{},"active_aliases":{})",
      Quoted(item.id), Quoted(item.repo), Quoted(item.commit), Quoted(hf_url), item.total_bytes,
      item.files_count, JsonStringArray(item.formats),
      !item.artifact_ids.empty() ? "true" : "false", JsonStringArray(item.artifact_ids),
      JsonStringArray(item.active_aliases));
  if (!item.updated.empty()) {
    out += ",\"updated\":" + Quoted(item.updated);
  }
  if (include_details) {
    out += std::format(
        R"(,"hub":{{"license":{},"pipeline_tag":{},"gated":{},"base_models":{}}})",
        item.hub_license.empty() ? std::string("null") : Quoted(item.hub_license),
        item.hub_pipeline_tag.empty() ? std::string("null") : Quoted(item.hub_pipeline_tag),
        item.hub_gated.empty() ? std::string("null") : Quoted(item.hub_gated),
        JsonStringArray(item.base_models));
    out += ",\"variants\":[";
    for (std::size_t i = 0; i < item.variants.size(); ++i) {
      if (i != 0) out += ',';
      const ArchiveVariantEntry& v = item.variants[i];
      out +=
          std::format(R"({{"id":{},"role":{},"container":{},"scheme":{},"present":{},"bytes":{}}})",
                      Quoted(v.id), Quoted(v.role), Quoted(v.container), Quoted(v.scheme),
                      Quoted(v.present), v.bytes);
    }
    out += "],\"files\":[";
    for (std::size_t i = 0; i < item.files.size(); ++i) {
      if (i != 0) out += ',';
      const ArchiveFileEntry& f = item.files[i];
      out += std::format(R"({{"path":{},"size":{},"present":{},"sha256":{}}})", Quoted(f.path),
                         f.size, f.present ? "true" : "false",
                         f.sha256.empty() ? std::string("null") : Quoted(f.sha256));
    }
    out += ']';
  }
  out += '}';
  return out;
}

std::string RenderLlmpModelEntryJson(const ModelInfo& m, bool is_active,
                                     std::uint64_t override_bytes = 0,
                                     bool include_capabilities = true) {
  const std::string_view repo = !m.source_repo.empty() ? std::string_view(m.source_repo)
                                                       : std::string_view(m.hugging_face_id);
  const std::string hf_url =
      !m.huggingface_url.empty() ? m.huggingface_url : HuggingFaceUrlForRepo(repo);
  const std::uint64_t bytes = override_bytes > 0 ? override_bytes : m.size_bytes;
  std::string out =
      std::format(R"({{"id":{},"alias":{},"artifact_id":{},"status":{},"configured":{},)"
                  R"("family":{},"format":{},"source_repo":{},"huggingface_url":{},"bytes":{},)"
                  R"("default":{},"aliases":{})",
                  Quoted(is_active ? m.name : m.artifact_id),
                  is_active ? Quoted(m.name) : std::string("null"), Quoted(m.artifact_id),
                  is_active ? R"("active")" : R"("imported")", is_active ? "true" : "false",
                  m.architecture.empty() ? std::string("null") : Quoted(m.architecture),
                  m.format.empty() ? std::string("null") : Quoted(m.format),
                  repo.empty() ? std::string("null") : Quoted(repo),
                  hf_url.empty() ? std::string("null") : Quoted(hf_url), bytes,
                  m.is_default ? "true" : "false", JsonStringArray(m.aliases));
  if (include_capabilities) {
    out += ",\"capabilities\":" + ModelCapabilitiesJson(m);
  }
  out += '}';
  return out;
}

struct CombinedModelEntry {
  std::string key;
  std::string artifact_id;
  std::vector<std::string> aliases;
  bool active = false;
  bool has_capabilities = false;
  ModelInfo info;
  std::uint64_t bytes = 0;
};

std::vector<CombinedModelEntry> CollectCombinedModels(std::span<const ModelInfo> active_models,
                                                      const fs::path& store_dir) {
  std::vector<CombinedModelEntry> out;
  std::set<std::string> seen_artifacts;
  for (const ModelInfo& m : active_models) {
    CombinedModelEntry e;
    e.key = m.name;
    e.artifact_id = m.artifact_id;
    e.aliases = m.aliases;
    e.active = true;
    e.has_capabilities = true;
    e.info = m;
    e.bytes = m.size_bytes;
    if (!m.artifact_id.empty()) seen_artifacts.insert(m.artifact_id);
    out.push_back(std::move(e));
  }
  for (const ImportedArtifact& art : ScanImportedStore(store_dir)) {
    if (seen_artifacts.contains(art.artifact_id)) continue;
    CombinedModelEntry e;
    e.key = art.artifact_id;
    e.artifact_id = art.artifact_id;
    e.active = false;
    e.has_capabilities = false;
    e.bytes = art.bytes;
    e.info.name = art.artifact_id;
    e.info.artifact_id = art.artifact_id;
    e.info.architecture = art.architecture;
    e.info.format = art.format;
    e.info.source_repo = art.source_repo;
    e.info.huggingface_url = HuggingFaceUrlForRepo(art.source_repo);
    e.info.size_bytes = art.bytes;
    e.info.chat = false;
    e.info.tools = false;
    out.push_back(std::move(e));
  }
  return out;
}

std::string RenderCatalogEntryJson(const CatalogEntry& e,
                                   std::span<const ModelInfo> installed_models,
                                   const fs::path& archive_dir, bool detailed) {
  const std::string hf_url = HuggingFaceUrlForRepo(e.repo);
  const bool installed = IsCatalogEntryInstalled(e, installed_models);
  const bool archived = ArchiveMatchesCatalogRepo(archive_dir, e.repo);
  std::string out = std::format(
      R"({{"short_name":{},"repo":{},"huggingface_url":{},"format":{},"modality":{},)"
      R"("approx_gib":{:.1f},"context_length":{},"recommended_drafter":{},"installed":{},"archived":{})",
      Quoted(e.short_name), Quoted(e.repo), Quoted(hf_url), Quoted(e.format), Quoted(e.modality),
      e.approx_gib, e.context_length,
      e.recommended_drafter.empty() ? std::string("null") : Quoted(e.recommended_drafter),
      installed ? "true" : "false", archived ? "true" : "false");
  if (detailed) {
    out += std::format(R"(,"capabilities":{},"variants":[{{"format":{},"approx_gib":{:.1f}}}])",
                       CatalogCapabilitiesJson(e.modality), Quoted(e.format), e.approx_gib);
  }
  out += '}';
  return out;
}

}  // namespace

std::string HuggingFaceUrlForRepo(std::string_view repo) {
  const std::size_t slash = repo.find('/');
  if (slash == std::string_view::npos || slash == 0 || slash + 1 >= repo.size()) {
    return {};
  }
  if (repo.find('/', slash + 1) != std::string_view::npos) {
    return {};
  }
  const std::string_view org = repo.substr(0, slash);
  const std::string_view name = repo.substr(slash + 1);
  if (org == "." || org == ".." || name == "." || name == "..") {
    return {};
  }
  const auto valid_part = [](std::string_view part) {
    return std::ranges::all_of(part, IsSafeSlugChar);
  };
  if (!valid_part(org) || !valid_part(name)) {
    return {};
  }
  return std::format("https://huggingface.co/{}/{}", org, name);
}

std::string_view LookupCatalogRepoForModel(std::string_view model_name) {
  if (const CatalogEntry* entry = FindCatalogEntry(model_name)) {
    return entry->repo;
  }
  return {};
}

std::string_view LookupCatalogFormatForModel(std::string_view model_name) {
  if (const CatalogEntry* entry = FindCatalogEntry(model_name)) {
    return entry->format;
  }
  return {};
}

RootFormat NegotiateRootFormat(std::string_view target, std::string_view accept_header) {
  if (const auto fmt = QueryFormatParam(target)) {
    const std::string low = LowerAscii(*fmt);
    if (low == "json") return RootFormat::kJson;
    if (low == "html") return RootFormat::kHtml;
    if (low == "markdown" || low == "md" || low == "text" || low == "plain") {
      return RootFormat::kMarkdown;
    }
  }
  if (accept_header.empty()) return RootFormat::kMarkdown;

  struct MediaPref {
    int spec = -1;  // 2 = exact media type, 1 = type/*
    double q = -1.0;
    void Update(int new_spec, double new_q) {
      if (new_spec > spec) {
        spec = new_spec;
        q = new_q;
      } else if (new_spec == spec) {
        q = std::max(q, new_q);
      }
    }
  };
  MediaPref pref_json;
  MediaPref pref_html;
  MediaPref pref_md;
  std::string_view rest = accept_header;
  while (!rest.empty()) {
    const std::size_t comma = rest.find(',');
    const std::string_view item =
        TrimOws(comma == std::string_view::npos ? rest : rest.substr(0, comma));
    const std::size_t semi = item.find(';');
    const std::string media =
        LowerAscii(TrimOws(semi == std::string_view::npos ? item : item.substr(0, semi)));
    const double q = semi == std::string_view::npos ? 1.0 : ParseQValue(item.substr(semi + 1));
    if (media == "application/json") {
      pref_json.Update(2, q);
    } else if (media == "application/*") {
      pref_json.Update(1, q);
    } else if (media == "text/html" || media == "application/xhtml+xml") {
      pref_html.Update(2, q);
    } else if (media == "text/markdown" || media == "text/plain") {
      pref_md.Update(2, q);
    } else if (media == "text/*") {
      pref_html.Update(1, q);
      pref_md.Update(1, q);
    }
    if (comma == std::string_view::npos) break;
    rest.remove_prefix(comma + 1);
  }
  const double q_json = pref_json.q;
  const double q_html = pref_html.q;
  const double q_md = pref_md.q;
  if (q_json > 0.0 && q_json > q_md && q_json > q_html) return RootFormat::kJson;
  if (q_html > 0.0 && q_html > q_md && q_html >= q_json) return RootFormat::kHtml;
  return RootFormat::kMarkdown;
}

std::string RootDiscoveryJson(std::string_view base_url, std::string_view version,
                              bool auth_required, std::string_view default_model,
                              std::size_t installed_models_count, bool translation) {
  std::string extra;
  if (!auth_required) {
    const std::string dm =
        default_model.empty() ? std::string("default") : std::string(default_model);
    extra = std::format(R"json("default_model":{},"installed_models_count":{},)json", Quoted(dm),
                        installed_models_count);
  }
  return std::format(
      R"json({{"name":"llmpalooza","version":{},"base_url":{},"auth_required":{},)json"
      R"json({}"endpoints":{{"llms_txt":"/llms.txt","openapi":"/llmp/v1/openapi.json",)json"
      R"json("skill":"/llmp/v1/skill.md","models":"/v1/models","llmp_models":"/llmp/v1/models",)json"
      R"json("catalog":"/llmp/v1/catalog","archive":"/llmp/v1/archive",)json"
      R"json("mcp_server_card":"/.well-known/mcp/server-card.json","mcp":"/mcp",)json"
      R"json("chat_completions":"/v1/chat/completions","responses":"/v1/responses","realtime":"/v1/realtime",)json"
      R"json("files":"/v1/files","batches":"/v1/batches","sd_progress":"/sdapi/v1/progress",)json"
      R"json("sd_interrupt":"/sdapi/v1/interrupt","sd_interrogate":"/sdapi/v1/interrogate",)json"
      R"json("sd_samplers":"/sdapi/v1/samplers","sd_schedulers":"/sdapi/v1/schedulers",)json"
      R"json("ollama_chat":"/api/chat","ollama_generate":"/api/generate",)json"
      R"json("ollama_embed":"/api/embed","ollama_ps":"/api/ps",)json"
      R"json("rerank":"/v1/rerank","moderations":"/v1/moderations","tei_embed":"/embed","tei_rerank":"/rerank","cohere_embed":"/v2/embed","cohere_rerank":"/v2/rerank",)json"
      R"json("messages":"/v1/messages","embeddings":"/v1/embeddings","systemone":"/v1/systemone",)json"
      R"json("images_generations":"/v1/images/generations","audio_speech":"/v1/audio/speech",)json"
      R"json("audio_transcriptions":"/v1/audio/transcriptions",{}"videos":"/v1/videos",)json"
      R"json("healthz":"/healthz","readyz":"/readyz","metrics":"/metrics"}}}})json",
      Quoted(version), Quoted(base_url), auth_required ? "true" : "false", extra,
      translation ? R"("audio_translations":"/v1/audio/translations",)" : "");
}

std::string RootDiscoveryHtml(std::string_view base_url, std::string_view version,
                              bool auth_required, std::string_view default_model,
                              std::size_t installed_models_count) {
  const std::string esc_base = EscapeHtml(base_url);
  const std::string esc_ver = EscapeHtml(version);
  std::string meta;
  if (auth_required) {
    meta = std::format("<p>Base URL: <code>{}</code> | Auth required: true</p>\n", esc_base);
  } else {
    const std::string esc_def = EscapeHtml(default_model.empty() ? "none" : default_model);
    meta = std::format(
        "<p>Base URL: <code>{}</code> | Installed models: {} | Default: <code>{}</code> | "
        "Auth required: false</p>\n",
        esc_base, installed_models_count, esc_def);
  }
  return std::format(
      "<!doctype html>\n"
      "<html lang=\"en\">\n"
      "<head><meta charset=\"utf-8\"><title>llmpalooza</title></head>\n"
      "<body>\n"
      "<h1>llmpalooza {}</h1>\n"
      "{}"
      "<ul>\n"
      "  <li><a href=\"/llms.txt\">/llms.txt</a> — Agent discovery index</li>\n"
      "  <li><a href=\"/llmp/v1/openapi.json\">/llmp/v1/openapi.json</a> — OpenAPI 3.1.0 "
      "schema</li>\n"
      "  <li><a href=\"/llmp/v1/skill.md\">/llmp/v1/skill.md</a> — Curl recipes &amp; skill "
      "guide</li>\n"
      "  <li><a href=\"/v1/models\">/v1/models</a> — Active models &amp; capabilities</li>\n"
      "  <li><a href=\"/llmp/v1/models\">/llmp/v1/models</a> — Active &amp; imported model "
      "inventory</li>\n"
      "  <li><a href=\"/llmp/v1/catalog\">/llmp/v1/catalog</a> — Curated model catalog</li>\n"
      "  <li><a href=\"/llmp/v1/archive\">/llmp/v1/archive</a> — Checkpoint archive "
      "discovery</li>\n"
      "  <li><a href=\"/.well-known/mcp/server-card.json\">/.well-known/mcp/server-card.json</a> "
      "— MCP server card</li>\n"
      "</ul>\n"
      "</body>\n"
      "</html>\n",
      esc_ver, meta);
}

std::string RootDiscoveryMarkdown(std::string_view base_url, std::string_view version,
                                  bool auth_required, std::string_view default_model,
                                  std::span<const ModelInfo> models) {
  std::string out = std::format("# llmpalooza {}\n\nLive server: `{}`\n\n", version, base_url);
  if (auth_required) {
    out +=
        "Authentication: Bearer token required — `export LLMP_API_KEY=<your-key>` and pass "
        "`-H \"Authorization: Bearer $LLMP_API_KEY\"`.\n";
  } else {
    out += "Authentication: optional (no API key required on this listener).\n\n";
    out += std::format("Installed models: {} | Default model: `{}`\n", models.size(),
                       default_model.empty() ? "default (first compatible model)" : default_model);
    if (!models.empty()) {
      out += "\nAvailable now:\n";
      for (const ModelInfo& m : models) {
        out += std::format("- `{}`", m.name);
        if (m.is_default || (!default_model.empty() && m.name == default_model)) {
          out += " (default)";
        }
        out += '\n';
      }
    }
  }
  out += std::format(
      "\n## Discovery\n\n"
      "1. [OpenAPI 3.1.0 schema]({}/llmp/v1/openapi.json) — complete route & schema spec\n"
      "2. [Active models]({}/v1/models) — served models, capabilities & Hugging Face links\n"
      "3. [All active & imported models]({}/llmp/v1/models) — configured aliases & store "
      "artifacts\n"
      "4. [Curated catalog]({}/llmp/v1/catalog) — available fleet & install/archive status\n"
      "5. [Checkpoint archive]({}/llmp/v1/archive) — archived checkpoints ready to import\n"
      "6. [Skill guide & curl recipes]({}/llmp/v1/skill.md) — copy-paste API examples\n"
      "7. [MCP server card]({}/.well-known/mcp/server-card.json) — Streamable HTTP MCP (`/mcp`)\n"
      "8. [llms.txt]({}/llms.txt) — concise agent index\n\n"
      "Tip: Pass `\"model\": \"default\"` on any inference route to use the configured default "
      "model (or automatically fall back to the first compatible installed model).\n",
      base_url, base_url, base_url, base_url, base_url, base_url, base_url, base_url);
  return out;
}

std::string LlmsTxtMarkdown(std::string_view base_url, std::string_view version, bool auth_required,
                            std::string_view default_model, std::span<const ModelInfo> models) {
  std::string out = std::format(
      "# llmpalooza\n\n"
      "> Local multi-model inference runtime ({}) serving OpenAI, Anthropic, Gemini, Ollama, "
      "SystemOne, Media, and MCP APIs at `{}`.\n\n",
      version, base_url);
  if (auth_required) {
    out += "Auth: Set `LLMP_API_KEY` and send `Authorization: Bearer $LLMP_API_KEY`.\n\n";
  } else {
    out += "Auth: Not required on this listener.\n\n";
    out += std::format("Models installed: {} | Default: `{}`\n\n", models.size(),
                       default_model.empty() ? "auto (first compatible)" : default_model);
  }
  out += std::format(
      "## Start Here\n\n"
      "- [Active Models]({}/v1/models): List served models, capabilities, supported parameters, "
      "`default` flag, and Hugging Face URLs.\n"
      "- [Active & Imported Inventory]({}/llmp/v1/models): List active models plus imported "
      "artifacts in the configured store.\n"
      "- [Curated Catalog]({}/llmp/v1/catalog): Browse the curated qualified fleet with "
      "`huggingface_url`, `installed`, and `archived` status.\n"
      "- [Checkpoint Archive]({}/llmp/v1/archive): Discover archived Hugging Face checkpoints "
      "available to import.\n"
      "- [OpenAPI 3.1.0 Schema]({}/llmp/v1/openapi.json): Full machine-readable specification "
      "for every HTTP route and payload.\n"
      "- [Skill Recipes]({}/llmp/v1/skill.md): Ready-to-run `curl` examples for chat, "
      "responses, images, speech, transcription, video, decisions, and embeddings.\n"
      "- [MCP Server Card]({}/.well-known/mcp/server-card.json): Discover the Streamable HTTP "
      "MCP endpoint at `{}/mcp`.\n\n"
      "## Conventions\n\n"
      "- Use `\"model\": \"default\"` (or omit `model`) to target the configured default model, "
      "or automatically select the first installed model compatible with the route.\n"
      "- Request `Accept: application/json` (or `?format=json`) on `GET /` for structured JSON.\n",
      base_url, base_url, base_url, base_url, base_url, base_url, base_url, base_url);
  return out;
}

std::string OpenApiJson(std::string_view base_url, std::string_view version, bool auth_required,
                        bool translation) {
  std::string out;
  out.reserve(20480);
  const std::string sec_clause = auth_required ? R"json(,"security":[{"bearerAuth":[]}])json" : "";
  out += std::format(
      R"json({{"openapi":"3.1.0","info":{{"title":"llmpalooza API","version":{},)json"
      R"json("description":"Native multi-model local inference and control API. Pass \"model\": \"default\" (or omit \"model\") where optional to use client.default_model or a compatible installed model. Rerank and moderation require an unambiguous fallback."}},)json"
      R"json("servers":[{{"url":{}}}],)json"
      R"json("components":{{"securitySchemes":{{"bearerAuth":{{"type":"http","scheme":"bearer"}}}},)json"
      R"json("schemas":{{)json"
      R"json("ErrorResponse":{{"type":"object","properties":{{"error":{{"type":"object","properties":{{"message":{{"type":"string"}},"type":{{"type":"string"}},"param":{{"type":["string","null"]}},"code":{{"type":["string","null"]}}}}}}}}}},)json"
      R"json("ModelRef":{{"type":"string","default":"default","description":"Model ID, configured alias, or \"default\" (resolves to client.default_model or the first compatible installed model)."}},)json"
      R"json("ModelInfo":{{"type":"object","properties":{{"id":{{"type":"string"}},"object":{{"type":"string"}},"default":{{"type":"boolean"}},"aliases":{{"type":"array","items":{{"type":"string"}}}},"source_repo":{{"type":"string"}},"huggingface_url":{{"type":"string","format":"uri"}},"format":{{"type":"string"}},"max_slots":{{"type":"integer"}},"context_length":{{"type":["integer","null"]}},"capabilities":{{"type":"object"}},"supported_parameters":{{"type":"array","items":{{"type":"string"}}}}}}}},)json"
      R"json("GenerationControls":{{"type":"object","properties":{{"presence_penalty":{{"type":"number","minimum":-2,"maximum":2}},"frequency_penalty":{{"type":"number","minimum":-2,"maximum":2}},"repetition_penalty":{{"type":"number","exclusiveMinimum":0}},"typical_p":{{"type":"number","exclusiveMinimum":0,"maximum":1}},"dry_multiplier":{{"type":"number","minimum":0}},"dry_base":{{"type":"number","minimum":1}},"dry_allowed_length":{{"type":"integer","minimum":1}},"dry_penalty_last_n":{{"type":"integer","minimum":0}},"logit_bias":{{"type":"object","maxProperties":65536,"propertyNames":{{"pattern":"^[0-9]+$"}},"additionalProperties":{{"type":"number","minimum":-100,"maximum":100}}}},"structured_outputs":{{"type":"object","properties":{{"regex":{{"type":"string"}},"choice":{{"type":"array","minItems":1,"items":{{"type":"string"}}}},"grammar":{{"type":"string"}}}}}}}}}},)json"
      R"json("ChatCompletionRequest":{{"description":"User file parts accept file.file_id for documents and image_url.file_id for images and video_url.file_id for videos. Image and video detail accepts auto, low or high.","allOf":[{{"$ref":"#/components/schemas/GenerationControls"}}],"type":"object","required":["messages"],"properties":{{"service_tier":{{"enum":["auto","default","flex","scale","priority",null]}},"n":{{"type":"integer","minimum":1,"maximum":16}},"prediction":{{"type":"object","required":["type","content"],"properties":{{"type":{{"enum":["content"]}},"content":{{"oneOf":[{{"type":"string"}},{{"type":"array","minItems":1,"items":{{"type":"object","required":["type","text"],"properties":{{"type":{{"enum":["text"]}},"text":{{"type":"string"}}}}}}}}]}}}}}},"model":{{"$ref":"#/components/schemas/ModelRef"}},"messages":{{"type":"array","items":{{"type":"object"}}}},"stream":{{"type":"boolean"}},"max_tokens":{{"type":"integer"}},"temperature":{{"type":"number"}},"top_p":{{"type":"number"}},"tools":{{"type":"array","items":{{"type":"object"}}}},"response_format":{{"type":"object"}}}}}},)json"
      R"json("FunctionCallOutput":{{"type":"object","properties":{{"type":{{"const":"function_call_output"}},"call_id":{{"type":"string"}},"output":{{"oneOf":[{{"type":"string"}},{{"type":"array","items":{{"oneOf":[{{"type":"object","properties":{{"text":{{"type":"string"}},"type":{{"enum":["input_text","text","output_text"]}}}},"required":["text"]}},{{"type":"object","properties":{{"type":{{"const":"input_image"}},"file_id":{{"type":"string"}},"image_url":{{"oneOf":[{{"type":"string"}},{{"type":"object","properties":{{"url":{{"type":"string"}},"file_id":{{"type":"string"}},"detail":{{"enum":["auto","low","high",null]}}}},"oneOf":[{{"required":["url"]}},{{"required":["file_id"]}}]}}]}},"detail":{{"enum":["auto","low","high",null]}}}},"required":["type"],"oneOf":[{{"required":["image_url"]}},{{"required":["file_id"]}}]}}]}}}}]}}}},"required":["type","call_id","output"]}},)json"
      R"json("TokenizeRequest":{{"type":"object","properties":{{"model":{{"$ref":"#/components/schemas/ModelRef"}},"messages":{{"type":"array","items":{{"type":"object"}}}},"prompt":{{"type":"string"}},"add_special_tokens":{{"type":"boolean"}}}},"required":[],"oneOf":[{{"required":["messages"]}},{{"required":["prompt"]}}]}},)json"
      R"json("DetokenizeRequest":{{"type":"object","properties":{{"model":{{"$ref":"#/components/schemas/ModelRef"}},"tokens":{{"type":"array","items":{{"type":"integer","minimum":0}}}}}},"required":["tokens"]}},)json"
      R"json("TokenizeResult":{{"type":"object","properties":{{"tokens":{{"type":"array","items":{{"type":"integer","minimum":0}}}},"count":{{"type":"integer"}},"max_model_len":{{"type":"integer"}},"prompt":{{"type":"string"}},"tokenizer":{{"type":"object"}}}},"required":["tokens","count","max_model_len","prompt","tokenizer"]}},)json"
      R"json("DetokenizeResult":{{"type":"object","properties":{{"prompt":{{"type":"string"}}}},"required":["prompt"]}},)json"
      R"json("ResponsesRequest":{{"description":"User input_image, input_video and input_file parts accept file_id. Image and video detail accepts auto, low or high.","allOf":[{{"$ref":"#/components/schemas/GenerationControls"}}],"type":"object","required":["input"],"properties":{{"service_tier":{{"enum":["auto","default","flex","scale","priority",null]}},"model":{{"$ref":"#/components/schemas/ModelRef"}},"input":{{"oneOf":[{{"type":"string"}},{{"type":"array","items":{{"type":"object","if":{{"type":"object","properties":{{"type":{{"const":"function_call_output"}}}},"required":["type"]}},"then":{{"$ref":"#/components/schemas/FunctionCallOutput"}}}}}}]}},"stream":{{"type":"boolean"}},"max_output_tokens":{{"type":"integer"}}}}}},)json"
      R"json("MessagesRequest":{{"description":"Image and document blocks accept source.type file with source.file_id.","type":"object","required":["messages"],"properties":{{"model":{{"$ref":"#/components/schemas/ModelRef"}},"messages":{{"type":"array","items":{{"type":"object"}}}},"max_tokens":{{"type":"integer"}},"stream":{{"type":"boolean"}}}}}},)json"
      R"json("CompletionRequest":{{"type":"object","properties":{{"model":{{"$ref":"#/components/schemas/ModelRef"}},"prompt":{{"type":["string","array"]}},"suffix":{{"type":"string"}},"max_tokens":{{"type":"integer"}},"stream":{{"type":"boolean"}},"logprobs":{{"type":"integer"}}}}}},)json"
      R"json("EmbeddingRequest":{{"type":"object","required":["input"],"properties":{{"model":{{"$ref":"#/components/schemas/ModelRef"}},"input":{{"type":["string","object","array"],"description":"String or single-key object (text, image_url or file_id), or an array of these. Image references require a vision embedding model."}},"encoding_format":{{"type":"string","enum":["float","base64"]}},"dimensions":{{"type":"integer"}}}}}},)json"
      R"json("SystemOneRequest":{{"type":"object","required":["state","questions"],"properties":{{"model":{{"$ref":"#/components/schemas/ModelRef"}},"state":{{"type":["string","object","array"]}},"questions":{{"oneOf":[{{"type":"array","items":{{"type":"object"}}}},{{"type":"object"}}]}},"decision_attention_layout":{{"type":"string","enum":["state_sees_own_question","state_sees_no_questions","state_sees_all_questions"]}}}}}},)json"
      R"json("ImageGenerationRequest":{{"type":"object","required":["prompt"],"properties":{{"model":{{"$ref":"#/components/schemas/ModelRef"}},"prompt":{{"type":"string"}},"size":{{"type":"string"}},"n":{{"type":"integer"}},"response_format":{{"type":"string"}}}}}},)json"
      R"json("AudioSpeechRequest":{{"description":"Streaming PCM delivers audio sentence by sentence, as do MP3, chained Ogg Opus and ADTS AAC when available. WAV, FLAC and M4A stream after synthesis completes.","type":"object","required":["input"],"properties":{{"model":{{"$ref":"#/components/schemas/ModelRef"}},"input":{{"type":"string"}},"voice":{{"type":"string"}},"response_format":{{"enum":{}}},"speed":{{"type":["number","null"],"minimum":0.25,"maximum":4,"default":1}},"stream":{{"type":["boolean","null"]}},"stream_format":{{"enum":["audio",null]}}}}}},)json"
      R"json("VideoJobRequest":{{"type":"object","required":["prompt"],"properties":{{"model":{{"$ref":"#/components/schemas/ModelRef"}},"prompt":{{"type":"string"}},"size":{{"type":"string"}},"seconds":{{"type":"integer"}}}}}},)json"
      R"json("CatalogEntry":{{"type":"object","properties":{{"short_name":{{"type":"string"}},"repo":{{"type":"string"}},"huggingface_url":{{"type":"string","format":"uri"}},"format":{{"type":"string"}},"modality":{{"type":"string"}},"approx_gib":{{"type":"number"}},"context_length":{{"type":"integer"}},"recommended_drafter":{{"type":"string"}},"installed":{{"type":"boolean"}},"archived":{{"type":"boolean"}}}}}})json"
      R"json(}}}},)json"
      R"json("paths":{{)json",
      Quoted(version), Quoted(base_url), SpeechFormatsJson());

  const auto add_op = [&](bool& first_path, std::string_view path, std::string_view body) {
    if (!first_path) out += ',';
    first_path = false;
    out += Quoted(path);
    out += ':';
    out += body;
  };
  bool first = true;

  // Public discovery & probes
  add_op(
      first, "/",
      R"json({"get":{"summary":"Root discovery (Markdown, JSON, or HTML via Accept/?format=)","parameters":[{"name":"format","in":"query","schema":{"type":"string","enum":["markdown","json","html"]}}],"responses":{"200":{"description":"Discovery document"}}},"head":{"summary":"Root discovery headers","responses":{"200":{"description":"OK"}}}})json");
  add_op(
      first, "/llms.txt",
      R"json({"get":{"summary":"Agent llms.txt discovery index","responses":{"200":{"description":"Markdown index"}}},"head":{"summary":"llms.txt headers","responses":{"200":{"description":"OK"}}}})json");
  add_op(
      first, "/llmp/v1/openapi.json",
      R"json({"get":{"summary":"OpenAPI 3.1.0 schema","responses":{"200":{"description":"OpenAPI JSON"}}}})json");
  add_op(
      first, "/llmp/v1/skill.md",
      R"json({"get":{"summary":"Live curl recipes and skill guide","responses":{"200":{"description":"Markdown guide"}}}})json");
  add_op(
      first, "/.well-known/mcp/server-card.json",
      R"json({"get":{"summary":"MCP server discovery card","responses":{"200":{"description":"Server card JSON"}}}})json");
  add_op(
      first, "/.well-known/llmp-ca.pem",
      R"json({"get":{"summary":"Public local CA certificate (PEM)","responses":{"200":{"description":"PEM certificate"},"404":{"description":"Not active"}}},"head":{"summary":"CA cert headers","responses":{"200":{"description":"OK"}}}})json");
  add_op(
      first, "/healthz",
      R"json({"get":{"summary":"Liveness probe","responses":{"200":{"description":"OK"}}},"head":{"summary":"Liveness headers","responses":{"200":{"description":"OK"}}}})json");
  add_op(
      first, "/readyz",
      R"json({"get":{"summary":"Readiness probe","responses":{"200":{"description":"Ready"},"503":{"description":"Not ready"}}},"head":{"summary":"Readiness headers","responses":{"200":{"description":"Ready"}}}})json");
  add_op(
      first, "/metrics",
      std::format(
          R"json({{"get":{{"summary":"Prometheus metrics"{},"responses":{{"200":{{"description":"Metrics text"}}}}}}}})json",
          sec_clause));

  const auto operation = [&](std::string_view method, std::string_view summary,
                             std::string_view extra = "") {
    return Quoted(method) + R"(:{"summary":)" + Quoted(summary) + sec_clause + std::string(extra) +
           R"(,"responses":{"200":{"description":"Success"}}})";
  };
  constexpr std::string_view id_param =
      R"(,"parameters":[{"name":"id","in":"path","required":true,"schema":{"type":"string"}}])";
  add_op(
      first, "/v1/files",
      "{" +
          operation(
              "get", "List files",
              R"(,"parameters":[{"name":"purpose","in":"query","schema":{"type":"string"}},{"name":"after","in":"query","schema":{"type":"string"}},{"name":"limit","in":"query","schema":{"type":"integer","minimum":1,"maximum":10000}},{"name":"order","in":"query","schema":{"enum":["asc","desc"]}}])") +
          "," +
          operation(
              "post", "Upload a private file",
              R"(,"requestBody":{"required":true,"content":{"multipart/form-data":{"schema":{"type":"object","required":["file","purpose"],"properties":{"file":{"type":"string","format":"binary"},"purpose":{"type":"string"}}}}}})") +
          "}");
  add_op(first, "/v1/files/{id}",
         "{" + operation("get", "Retrieve file metadata", id_param) + "," +
             operation("delete", "Delete file", id_param) + "}");
  add_op(first, "/v1/files/{id}/content",
         "{" + operation("get", "Download file bytes", id_param) + "}");
  add_op(
      first, "/v1/batches",
      "{" +
          operation(
              "get", "List batches",
              R"(,"parameters":[{"name":"after","in":"query","schema":{"type":"string"}},{"name":"limit","in":"query","schema":{"type":"integer","minimum":1,"maximum":10000}},{"name":"order","in":"query","schema":{"enum":["asc","desc"]}}])") +
          "," +
          operation(
              "post", "Submit background JSONL requests",
              R"(,"requestBody":{"required":true,"content":{"application/json":{"schema":{"type":"object","required":["input_file_id","endpoint","completion_window"],"properties":{"input_file_id":{"type":"string"},"endpoint":{"enum":["/v1/chat/completions","/v1/responses","/v1/embeddings"]},"completion_window":{"const":"24h"},"metadata":{"type":"object"}}}}}})") +
          "}");
  add_op(first, "/v1/batches/{id}", "{" + operation("get", "Retrieve batch", id_param) + "}");
  add_op(first, "/v1/batches/{id}/cancel", "{" + operation("post", "Cancel batch", id_param) + "}");
  for (auto path :
       {"/sdapi/v1/samplers", "/sdapi/v1/schedulers", "/sdapi/v1/progress", "/sdapi/v1/sd-models"})
    add_op(first, path, "{" + operation("get", path) + "}");
  add_op(first, "/sdapi/v1/interrupt", "{" + operation("post", "Interrupt image generation") + "}");
  add_op(
      first, "/sdapi/v1/interrogate",
      "{" +
          operation(
              "post", "Caption an image with a vision chat model",
              R"(,"requestBody":{"required":true,"content":{"application/json":{"schema":{"type":"object","required":["image"],"properties":{"image":{"type":"string"}}}}}})") +
          "}");
  // Models, inventory, catalog & archive
  add_op(
      first, "/v1/models",
      std::format(
          R"json({{"get":{{"summary":"List active served models with capabilities"{},"parameters":[{{"name":"limit","in":"query","schema":{{"type":"integer","minimum":1,"maximum":1000}}}},{{"name":"filter","in":"query","schema":{{"type":"string","enum":["chat"]}}}}],"responses":{{"200":{{"description":"Model list","content":{{"application/json":{{"schema":{{"type":"object","properties":{{"object":{{"type":"string"}},"data":{{"type":"array","items":{{"$ref":"#/components/schemas/ModelInfo"}}}}}}}}}}}}}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/models/{id}",
      std::format(
          R"json({{"get":{{"summary":"Get active model metadata (supports id=default)"{},"parameters":[{{"name":"id","in":"path","required":true,"schema":{{"type":"string"}}}}],"responses":{{"200":{{"description":"Model metadata","content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/ModelInfo"}}}}}}}},"404":{{"description":"Not found"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/models",
      std::format(
          R"json({{"get":{{"summary":"List all active and imported models"{},"responses":{{"200":{{"description":"Active and imported model inventory"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/models/{id}",
      std::format(
          R"json({{"get":{{"summary":"Get active or imported model by alias or artifact ID/prefix"{},"parameters":[{{"name":"id","in":"path","required":true,"schema":{{"type":"string"}}}}],"responses":{{"200":{{"description":"Model details"}},"404":{{"description":"Not found"}},"409":{{"description":"Ambiguous prefix"}}}}}},"delete":{{"summary":"Delete installed artifact (admin key required)","security":[{{"bearerAuth":[]}}],"parameters":[{{"name":"id","in":"path","required":true,"schema":{{"type":"string"}}}}],"responses":{{"200":{{"description":"Deleted"}},"403":{{"description":"Admin key required"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/catalog",
      std::format(
          R"json({{"get":{{"summary":"Curated model catalog with live installed/archived status"{},"responses":{{"200":{{"description":"Catalog","content":{{"application/json":{{"schema":{{"type":"object","properties":{{"object":{{"type":"string"}},"data":{{"type":"array","items":{{"$ref":"#/components/schemas/CatalogEntry"}}}}}}}}}}}}}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/catalog/{id}",
      std::format(
          R"json({{"get":{{"summary":"Get curated catalog entry details"{},"parameters":[{{"name":"id","in":"path","required":true,"schema":{{"type":"string"}}}}],"responses":{{"200":{{"description":"Catalog entry"}},"404":{{"description":"Not found"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/archive",
      std::format(
          R"json({{"get":{{"summary":"List archived Hugging Face checkpoints available to import"{},"parameters":[{{"name":"repo","in":"query","schema":{{"type":"string"}},"description":"Optional <org>/<repo> or <org>/<repo>@<commit> selector for detailed view"}}],"responses":{{"200":{{"description":"Archive listing or detail"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/archive/{repo}",
      std::format(
          R"json({{"get":{{"summary":"Get archived checkpoint details, variants, and files"{},"parameters":[{{"name":"repo","in":"path","required":true,"schema":{{"type":"string"}},"description":"<org>/<repo> or <org>/<repo>@<commit>"}}],"responses":{{"200":{{"description":"Archive entry details"}},"404":{{"description":"Not found"}}}}}}}})json",
          sec_clause));

  // Inference routes
  add_op(
      first, "/tokenize",
      std::format(
          R"json({{"post":{{"summary":"Tokenize a prompt"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/TokenizeRequest"}}}}}}}},"responses":{{"200":{{"description":"Tokenize result","content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/TokenizeResult"}}}}}}}},"400":{{"description":"Invalid input"}},"404":{{"description":"Unknown model"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/detokenize",
      std::format(
          R"json({{"post":{{"summary":"Detokenize a prompt"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/DetokenizeRequest"}}}}}}}},"responses":{{"200":{{"description":"Detokenize result","content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/DetokenizeResult"}}}}}}}},"400":{{"description":"Invalid input"}},"404":{{"description":"Unknown model"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/chat/completions",
      std::format(
          R"json({{"post":{{"summary":"OpenAI Chat Completions"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/ChatCompletionRequest"}}}}}}}},"responses":{{"200":{{"description":"Completion or SSE stream"}},"404":{{"description":"Model not found"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/realtime",
      std::format(
          R"json({{"get":{{"summary":"Realtime WebSocket session"{},"parameters":[{{"name":"model","in":"query","required":true,"schema":{{"type":"string"}}}}],"responses":{{"101":{{"description":"Realtime JSON events as text frames"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/responses",
      std::format(
          R"json({{"get":{{"summary":"WebSocket response.create"{},"responses":{{"101":{{"description":"Responses events as text frames"}}}}}},"post":{{"summary":"OpenAI Responses API"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/ResponsesRequest"}}}}}}}},"responses":{{"200":{{"description":"Response or SSE stream"}}}}}}}})json",
          sec_clause, sec_clause));
  add_op(
      first, "/v1/messages",
      std::format(
          R"json({{"post":{{"summary":"Anthropic Messages API"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/MessagesRequest"}}}}}}}},"responses":{{"200":{{"description":"Message or SSE stream"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/messages/count_tokens",
      std::format(
          R"json({{"post":{{"summary":"Count prompt tokens for Anthropic Messages"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/MessagesRequest"}}}}}}}},"responses":{{"200":{{"description":"Token count"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/completions",
      std::format(
          R"json({{"post":{{"summary":"Literal text completions"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/CompletionRequest"}}}}}}}},"responses":{{"200":{{"description":"Completion"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/fim/completions",
      std::format(
          R"json({{"post":{{"summary":"Fill-in-the-middle code completions"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/CompletionRequest"}}}}}}}},"responses":{{"200":{{"description":"FIM completion"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/infill",
      std::format(
          R"json({{"post":{{"summary":"llama.cpp-compatible infill endpoint"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/CompletionRequest"}}}}}}}},"responses":{{"200":{{"description":"Infill completion"}}}}}}}})json",
          sec_clause));
  const auto text_op = [&](std::string_view path, std::string_view summary,
                           std::string_view schema) {
    add_op(
        first, path,
        std::format(
            R"json({{"post":{{"summary":{}{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{}}}}}}},"responses":{{"200":{{"description":{}}},"400":{{"description":"Invalid input or incompatible model"}}}}}}}})json",
            Quoted(summary), sec_clause, schema, Quoted(summary)));
  };
  text_op(
      "/v1/rerank", "Rank documents",
      R"json({"type":"object","required":["model","query","documents"],"properties":{"model":{"$ref":"#/components/schemas/ModelRef"},"query":{"type":"string","minLength":1},"documents":{"oneOf":[{"type":"string","minLength":1},{"type":"array","items":{"oneOf":[{"type":"string","minLength":1},{"type":"object","required":["text"],"properties":{"text":{"type":"string","minLength":1}},"additionalProperties":false}]},"minItems":1}]},"top_n":{"anyOf":[{"type":"integer","minimum":0,"description":"Zero returns all results."},{"type":"null"}]},"return_documents":{"anyOf":[{"type":"boolean"},{"type":"null"}]},"user":{"anyOf":[{"type":"string"},{"type":"null"}]}},"additionalProperties":false})json");
  text_op(
      "/v2/rerank", "Cohere rerank",
      R"json({"type":"object","required":["model","query","documents"],"properties":{"model":{"$ref":"#/components/schemas/ModelRef"},"query":{"type":"string","minLength":1},"documents":{"type":"array","items":{"type":"string","minLength":1},"minItems":1},"top_n":{"anyOf":[{"type":"integer","minimum":1},{"type":"null"}]},"return_documents":{"anyOf":[{"type":"boolean"},{"type":"null"}]}},"additionalProperties":false})json");
  text_op(
      "/rerank", "TEI rerank",
      R"json({"type":"object","required":["query","texts"],"properties":{"model":{"anyOf":[{"$ref":"#/components/schemas/ModelRef"},{"type":"null"}]},"query":{"type":"string","minLength":1},"texts":{"type":"array","items":{"type":"string","minLength":1},"minItems":1},"return_text":{"anyOf":[{"type":"boolean"},{"type":"null"}]},"raw_scores":{"anyOf":[{"type":"boolean"},{"type":"null"}]},"truncate":{"anyOf":[{"type":"boolean","default":true},{"type":"null"}]},"truncation_direction":{"anyOf":[{"enum":["Left","left","Right","right"],"default":"Right"},{"type":"null"}]}},"additionalProperties":false})json");
  text_op(
      "/v1/moderations", "Moderate text",
      R"json({"type":"object","required":["input"],"properties":{"model":{"anyOf":[{"$ref":"#/components/schemas/ModelRef"},{"type":"null"}]},"input":{"oneOf":[{"type":"string","minLength":1},{"type":"array","items":{"type":"string","minLength":1},"minItems":1}]}},"additionalProperties":false})json");
  text_op(
      "/embed", "TEI embeddings",
      R"json({"type":"object","required":["inputs"],"properties":{"model":{"anyOf":[{"$ref":"#/components/schemas/ModelRef"},{"type":"null"}]},"inputs":{"oneOf":[{"type":"string","minLength":1},{"type":"object"},{"type":"array","items":{"type":["string","object"],"minLength":1},"minItems":1}]},"normalize":{"anyOf":[{"type":"boolean"},{"type":"null"}]},"truncate":{"anyOf":[{"type":"boolean","default":true},{"type":"null"}]},"truncation_direction":{"anyOf":[{"enum":["Left","left","Right","right"],"default":"Right"},{"type":"null"}]},"dimensions":{"anyOf":[{"type":"integer","minimum":1},{"type":"null"}]},"prompt_name":{"type":"null"}},"additionalProperties":false})json");
  text_op(
      "/v2/embed", "Cohere embeddings",
      R"json({"type":"object","required":["model"],"oneOf":[{"required":["texts"]},{"required":["images"]},{"required":["inputs"]}],"properties":{"model":{"$ref":"#/components/schemas/ModelRef"},"inputs":{"type":"array","minItems":1,"items":{"type":["string","object"]}},"images":{"type":"array","minItems":1,"items":{"type":"string","minLength":1}},"texts":{"type":"array","items":{"type":"string","minLength":1},"minItems":1},"input_type":{"anyOf":[{"enum":["search_query","search_document","classification","clustering","image"],"description":"Validated and reported as ignored. No task prefix is applied."},{"type":"null"}]},"embedding_types":{"anyOf":[{"const":["float"]},{"type":"null"}]},"truncate":{"anyOf":[{"enum":["NONE","START","END"],"default":"END"},{"type":"null"}]},"output_dimension":{"anyOf":[{"type":"integer","minimum":1},{"type":"null"}]}},"additionalProperties":false})json");
  add_op(
      first, "/v1/embeddings",
      std::format(
          R"json({{"post":{{"summary":"Text embeddings"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/EmbeddingRequest"}}}}}}}},"responses":{{"200":{{"description":"Each data[].embedding is a vector or base64 string. Late-interaction models return a nested array of normalized float rows per input, one row per token, full width only."}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/systemone",
      std::format(
          R"json({{"post":{{"summary":"SystemOne schema decision API"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/SystemOneRequest"}}}}}}}},"responses":{{"200":{{"description":"Decision answers"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/images/generations",
      std::format(
          R"json({{"post":{{"summary":"Generate images"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/ImageGenerationRequest"}}}}}}}},"responses":{{"200":{{"description":"Generated images"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/images/edits",
      std::format(
          R"json({{"post":{{"summary":"Edit images"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/ImageGenerationRequest"}}}}}}}},"responses":{{"200":{{"description":"Edited images"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/sdapi/v1/txt2img",
      std::format(
          R"json({{"post":{{"summary":"Automatic1111-compatible text-to-image generation"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"type":"object"}}}}}}}},"responses":{{"200":{{"description":"Generated images"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/sdapi/v1/img2img",
      std::format(
          R"json({{"post":{{"summary":"Automatic1111-compatible image-to-image generation"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"type":"object"}}}}}}}},"responses":{{"200":{{"description":"Edited images"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/audio/speech",
      std::format(
          R"json({{"post":{{"summary":"Text-to-speech synthesis"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/AudioSpeechRequest"}}}}}}}},"responses":{{"200":{{"description":"Audio waveform"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/audio/transcriptions",
      std::format(
          R"json({{"post":{{"summary":"Speech-to-text transcription","description":"Set stream=true for transcript.text.delta and transcript.text.done SSE with JSON output. For verbose_json, timestamp_granularities accepts word and segment as an array or repeated multipart fields."{},"requestBody":{{"required":true,"content":{{"multipart/form-data":{{"schema":{{"type":"object"}}}},"application/json":{{"schema":{{"type":"object"}}}}}}}},"responses":{{"200":{{"description":"Transcript"}}}}}}}})json",
          sec_clause));
  if (translation)
    add_op(
        first, "/v1/audio/translations",
        std::format(
            R"json({{"post":{{"summary":"Translate speech to English"{},"requestBody":{{"required":true,"content":{{"multipart/form-data":{{"schema":{{"type":"object","required":["file"],"properties":{{"file":{{"type":"string","format":"binary"}},"model":{{"type":"string"}},"prompt":{{"type":"string"}},"temperature":{{"type":"number","minimum":0,"maximum":2}},"stream":{{"type":["boolean","null"]}},"timestamp_granularities":{{"type":"array","items":{{"enum":["word","segment"]}}}},"response_format":{{"enum":["json","text","srt","vtt","verbose_json"]}}}}}}}}}}}},"responses":{{"200":{{"description":"Translation"}}}}}}}})json",
            sec_clause));
  add_op(
      first, "/v1/videos",
      std::format(
          R"json({{"post":{{"summary":"Submit asynchronous video generation job"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"$ref":"#/components/schemas/VideoJobRequest"}}}}}}}},"responses":{{"200":{{"description":"Video job status"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1/videos/{id}",
      std::format(
          R"json({{"get":{{"summary":"Get video job status"{},"parameters":[{{"name":"id","in":"path","required":true,"schema":{{"type":"string"}}}}],"responses":{{"200":{{"description":"Status"}},"404":{{"description":"Not found"}}}}}},"delete":{{"summary":"Delete or cancel video job"{},"parameters":[{{"name":"id","in":"path","required":true,"schema":{{"type":"string"}}}}],"responses":{{"200":{{"description":"Deleted"}},"404":{{"description":"Not found"}}}}}}}})json",
          sec_clause, sec_clause));
  add_op(
      first, "/v1/videos/{id}/content",
      std::format(
          R"json({{"get":{{"summary":"Download completed video MP4"{},"parameters":[{{"name":"id","in":"path","required":true,"schema":{{"type":"string"}}}}],"responses":{{"200":{{"description":"video/mp4"}},"404":{{"description":"Not found"}}}}}}}})json",
          sec_clause));

  // Gemini & Ollama compatibility
  add_op(
      first, "/v1beta/models",
      std::format(
          R"json({{"get":{{"summary":"Gemini-compatible model list"{},"responses":{{"200":{{"description":"Models"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1beta/models/{model}:generateContent",
      std::format(
          R"json({{"post":{{"summary":"Gemini-compatible content generation"{},"parameters":[{{"name":"model","in":"path","required":true,"schema":{{"type":"string"}}}}],"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"type":"object"}}}}}}}},"responses":{{"200":{{"description":"Generated content"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/v1beta/models/{model}:countTokens",
      std::format(
          R"json({{"post":{{"summary":"Gemini-compatible token counting"{},"parameters":[{{"name":"model","in":"path","required":true,"schema":{{"type":"string"}}}}],"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"type":"object"}}}}}}}},"responses":{{"200":{{"description":"Token count"}}}}}}}})json",
          sec_clause));
  for (auto path : {"/api/chat", "/api/generate", "/api/embed"}) {
    add_op(
        first, path,
        std::format(
            R"json({{"post":{{"summary":"Ollama inference"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"type":"object"}}}}}}}},"responses":{{"200":{{"description":"JSON or streaming NDJSON for chat and generate"}}}}}}}})json",
            sec_clause));
  }
  add_op(
      first, "/api/ps",
      std::format(
          R"json({{"get":{{"summary":"Ollama active models"{},"responses":{{"200":{{"description":"Resident models"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/api/tags",
      std::format(
          R"json({{"get":{{"summary":"Ollama-compatible installed tags"{},"responses":{{"200":{{"description":"Tags"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/api/show",
      std::format(
          R"json({{"post":{{"summary":"Ollama-compatible model details"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"type":"object"}}}}}}}},"responses":{{"200":{{"description":"Model details"}},"404":{{"description":"Not found"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/api/version",
      R"json({"get":{"summary":"Ollama-compatible version","responses":{"200":{"description":"Version"}}}})json");

  // Control & jobs
  add_op(
      first, "/llmp/v1/discovery",
      R"json({"get":{"summary":"Machine-readable runtime limits and capabilities","responses":{"200":{"description":"Discovery JSON"}}}})json");
  add_op(
      first, "/llmp/v1/status",
      std::format(
          R"json({{"get":{{"summary":"Live node memory and residency status"{},"responses":{{"200":{{"description":"Status"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/warm",
      std::format(
          R"json({{"post":{{"summary":"Warm model weights and optional state"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"type":"object"}}}}}}}},"responses":{{"202":{{"description":"Warm queued"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/release",
      std::format(
          R"json({{"post":{{"summary":"Release model, continuation handle, or whole node"{},"requestBody":{{"required":false,"content":{{"application/json":{{"schema":{{"type":"object"}}}}}}}},"responses":{{"200":{{"description":"Released"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/continuations/close",
      std::format(
          R"json({{"post":{{"summary":"Close and release a conversation continuation handle"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"type":"object","required":["handle"],"properties":{{"handle":{{"type":"string"}}}}}}}}}}}},"responses":{{"200":{{"description":"Closed"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/memory/release",
      std::format(
          R"json({{"post":{{"summary":"Release working set memory (loopback only)"{},"responses":{{"200":{{"description":"Released"}},"409":{{"description":"Node busy"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/models/install",
      std::format(
          R"json({{"post":{{"summary":"Submit async model install job"{},"requestBody":{{"required":true,"content":{{"application/json":{{"schema":{{"type":"object","required":["repo"],"properties":{{"repo":{{"type":"string"}},"quant":{{"type":"string"}},"conflict_key":{{"type":"string"}}}}}}}}}}}},"responses":{{"202":{{"description":"Job queued"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/jobs",
      std::format(
          R"json({{"get":{{"summary":"List background jobs"{},"responses":{{"200":{{"description":"Job list"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/jobs/{id}",
      std::format(
          R"json({{"get":{{"summary":"Get background job status"{},"parameters":[{{"name":"id","in":"path","required":true,"schema":{{"type":"string"}}}}],"responses":{{"200":{{"description":"Job status"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/llmp/v1/client-config",
      std::format(
          R"json({{"get":{{"summary":"Generate client setup snippet"{},"parameters":[{{"name":"client","in":"query","required":true,"schema":{{"type":"string","enum":["opencode","claude-code","codex","gemini","antigravity","cursor","openai","ollama","env","pi","hermes"]}}}}],"responses":{{"200":{{"description":"Config snippet"}}}}}}}})json",
          sec_clause));
  add_op(
      first, "/mcp",
      std::format(
          R"json({{"get":{{"summary":"Streamable HTTP MCP SSE stream"{},"responses":{{"200":{{"description":"SSE stream"}},"503":{{"description":"MCP unavailable"}}}}}},"post":{{"summary":"Streamable HTTP MCP JSON-RPC"{},"responses":{{"200":{{"description":"JSON-RPC response"}},"503":{{"description":"MCP unavailable"}}}}}},"delete":{{"summary":"Close MCP session"{},"responses":{{"200":{{"description":"Closed"}},"503":{{"description":"MCP unavailable"}}}}}}}})json",
          sec_clause, sec_clause, sec_clause));

  out += "}}";
  return out;
}

std::string CatalogJson(std::span<const ModelInfo> installed_models, const fs::path& archive_dir) {
  std::string out = R"({"object":"list","data":[)";
  for (std::size_t i = 0; i < kCatalogEntries.size(); ++i) {
    if (i != 0) out += ',';
    out += RenderCatalogEntryJson(kCatalogEntries[i], installed_models, archive_dir, false);
  }
  out += "]}";
  return out;
}

std::expected<std::string, Error> CatalogByIdJson(std::string_view id,
                                                  std::span<const ModelInfo> installed_models,
                                                  const fs::path& archive_dir) {
  const CatalogEntry* entry = FindCatalogEntry(id);
  if (entry == nullptr) {
    return std::unexpected(Error{.status = 404,
                                 .type = "not_found_error",
                                 .message = "catalog entry not found",
                                 .param = "id",
                                 .code = "catalog_not_found"});
  }
  return RenderCatalogEntryJson(*entry, installed_models, archive_dir, true);
}

std::string LlmpModelsJson(std::span<const ModelInfo> active_models, const fs::path& store_dir) {
  const std::vector<CombinedModelEntry> items = CollectCombinedModels(active_models, store_dir);
  std::string out = R"({"object":"list","data":[)";
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i != 0) out += ',';
    out += RenderLlmpModelEntryJson(items[i].info, items[i].active, items[i].bytes,
                                    items[i].has_capabilities);
  }
  out += "]}";
  return out;
}

std::expected<std::string, Error> LlmpModelByIdJson(std::string_view id,
                                                    std::span<const ModelInfo> active_models,
                                                    const fs::path& store_dir) {
  if (id.empty()) {
    return std::unexpected(Error{.status = 400,
                                 .type = "invalid_request_error",
                                 .message = "model id must not be empty",
                                 .param = "id",
                                 .code = "invalid_model_id"});
  }
  const std::vector<CombinedModelEntry> items = CollectCombinedModels(active_models, store_dir);
  // 1. Exact match on active model name or configured alias.
  for (const CombinedModelEntry& e : items) {
    if (e.active && e.info.name == id) {
      return RenderLlmpModelEntryJson(e.info, true, e.bytes, e.has_capabilities);
    }
    if (std::ranges::find(e.aliases, id) != e.aliases.end()) {
      return RenderLlmpModelEntryJson(e.info, e.active, e.bytes, e.has_capabilities);
    }
  }
  // 2. Special "default" selector resolves to configured default or first active model.
  if (id == "default") {
    const CombinedModelEntry* first_active = nullptr;
    for (const CombinedModelEntry& e : items) {
      if (!e.active) continue;
      if (e.info.is_default) {
        return RenderLlmpModelEntryJson(e.info, true, e.bytes, e.has_capabilities);
      }
      if (first_active == nullptr) first_active = &e;
    }
    if (first_active != nullptr) {
      return RenderLlmpModelEntryJson(first_active->info, true, first_active->bytes,
                                      first_active->has_capabilities);
    }
    return std::unexpected(Error{.status = 404,
                                 .type = "not_found_error",
                                 .message = "The model does not exist",
                                 .param = "id",
                                 .code = "model_not_found"});
  }
  // 3. Exact match on artifact_id.
  for (const CombinedModelEntry& e : items) {
    if (!e.artifact_id.empty() && e.artifact_id == id) {
      return RenderLlmpModelEntryJson(e.info, e.active, e.bytes, e.has_capabilities);
    }
  }
  // 4. Unique prefix match on artifact_id.
  const CombinedModelEntry* prefix_hit = nullptr;
  for (const CombinedModelEntry& e : items) {
    if (!e.artifact_id.empty() && e.artifact_id.starts_with(id)) {
      if (prefix_hit != nullptr) {
        return std::unexpected(Error{.status = 409,
                                     .type = "conflict_error",
                                     .message = "model artifact ID prefix is ambiguous",
                                     .param = "id",
                                     .code = "ambiguous_model_id"});
      }
      prefix_hit = &e;
    }
  }
  if (prefix_hit != nullptr) {
    return RenderLlmpModelEntryJson(prefix_hit->info, prefix_hit->active, prefix_hit->bytes,
                                    prefix_hit->has_capabilities);
  }
  return std::unexpected(Error{.status = 404,
                               .type = "not_found_error",
                               .message = "The model does not exist",
                               .param = "id",
                               .code = "model_not_found"});
}

std::string ArchiveListJson(const fs::path& archive_dir, std::span<const ModelInfo> active_models,
                            const fs::path& store_dir) {
  if (!IsArchiveAvailable(archive_dir)) {
    return R"({"object":"list","available":false,"data":[]})";
  }
  const std::vector<ImportedArtifact> imported = ScanImportedStore(store_dir);
  const std::vector<ArchiveItem> items =
      ScanArchiveDir(archive_dir, active_models, imported, /*include_details=*/false);
  std::string out = R"({"object":"list","available":true,"data":[)";
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i != 0) out += ',';
    out += RenderArchiveItemJson(items[i], false);
  }
  out += "]}";
  return out;
}

std::expected<std::string, Error> ArchiveEntryJson(std::string_view target,
                                                   const fs::path& archive_dir,
                                                   std::span<const ModelInfo> active_models,
                                                   const fs::path& store_dir) {
  if (target.empty() || target.find('\\') != std::string_view::npos ||
      target.find("..") != std::string_view::npos) {
    return std::unexpected(Error{.status = 400,
                                 .type = "invalid_request_error",
                                 .message = "invalid archive repository selector",
                                 .param = "repo",
                                 .code = "invalid_archive_repo"});
  }
  std::string_view repo_part = target;
  std::string_view commit_part;
  if (const std::size_t at = target.rfind('@'); at != std::string_view::npos) {
    repo_part = target.substr(0, at);
    commit_part = target.substr(at + 1);
    if (!IsValidCommitOrTag(commit_part)) {
      return std::unexpected(Error{.status = 400,
                                   .type = "invalid_request_error",
                                   .message = "invalid archive commit selector",
                                   .param = "repo",
                                   .code = "invalid_archive_repo"});
    }
  }
  if (!IsValidRepoSlug(repo_part)) {
    return std::unexpected(Error{.status = 400,
                                 .type = "invalid_request_error",
                                 .message = "archive repository must be <org>/<repo>",
                                 .param = "repo",
                                 .code = "invalid_archive_repo"});
  }
  if (!IsArchiveAvailable(archive_dir)) {
    return std::unexpected(Error{.status = 404,
                                 .type = "not_found_error",
                                 .message = "checkpoint archive is not configured or unavailable",
                                 .param = "repo",
                                 .code = "archive_unavailable"});
  }
  const std::vector<ImportedArtifact> imported = ScanImportedStore(store_dir);
  const std::optional<ArchiveItem> best =
      FindArchiveItemDirect(archive_dir, repo_part, commit_part, active_models, imported);
  if (!best) {
    return std::unexpected(Error{.status = 404,
                                 .type = "not_found_error",
                                 .message = "archived checkpoint not found",
                                 .param = "repo",
                                 .code = "archive_not_found"});
  }
  return RenderArchiveItemJson(*best, true);
}

}  // namespace llmp::runtime::api
