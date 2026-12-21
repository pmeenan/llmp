// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/mcp_media.h"

#include <curl/curl.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "base/build_info.h"
#include "base/json.h"
#include "base/media.h"
#include "cli/cli.h"

namespace llmp::cli {
namespace {

constexpr std::size_t kMaxLocalFileBytes = std::size_t{64} << 20U;  // 64 MiB
constexpr std::size_t kMaxHttpResponseBytes = std::size_t{64} << 20U;

constexpr std::string_view kMcpMediaHelp =
    "Usage: llmp mcp-media [--endpoint URL] [--api-key KEY] [--ca-cert PATH] [--timeout SECONDS]\n"
    "\n"
    "Run an MCP (Model Context Protocol) JSON-RPC 2.0 media server over stdio.\n"
    "Supports both http:// and https:// endpoints, local file-path I/O, list_media_models,\n"
    "and cancel_video.\n"
    "\n"
    "Options:\n"
    "  --endpoint URL       llmp HTTP/HTTPS endpoint (default $LLMP_ENDPOINT or http://127.0.0.1:8114)\n"
    "  --api-key KEY        optional API key for bearer authorization (default $LLMP_API_KEY)\n"
    "  --ca-cert PATH       optional PEM CA bundle for https:// verification\n"
    "  --timeout SECONDS    request timeout in seconds (0 for unlimited, default 0)\n"
    "  --help, -h           print this help\n";

class CurlGlobalInit {
 public:
  CurlGlobalInit() { (void)curl_global_init(CURL_GLOBAL_DEFAULT); }
};

void EnsureCurlInit() {
  static CurlGlobalInit init;
  (void)init;
}

struct CurlDeleter {
  void operator()(CURL* h) const noexcept {
    if (h != nullptr) curl_easy_cleanup(h);
  }
};
struct SlistDeleter {
  void operator()(curl_slist* l) const noexcept {
    if (l != nullptr) curl_slist_free_all(l);
  }
};
using CurlHandle = std::unique_ptr<CURL, CurlDeleter>;
using CurlSlist = std::unique_ptr<curl_slist, SlistDeleter>;

struct CurlBuffer {
  std::string body;
  bool overflow = false;
};

std::size_t CurlWriteCallback(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  auto* buf = static_cast<CurlBuffer*>(userdata);
  const std::size_t bytes = size * nmemb;
  if (buf->body.size() + bytes > kMaxHttpResponseBytes) {
    buf->overflow = true;
    return 0;
  }
  buf->body.append(ptr, bytes);
  return bytes;
}

std::string MakeJsonRpcError(std::string_view id_raw, int code, std::string_view message) {
  std::string out = R"({"jsonrpc":"2.0","id":)";
  out.append(id_raw.empty() ? "null" : id_raw);
  out.append(R"(,"error":{"code":)");
  out.append(std::to_string(code));
  out.append(",\"message\":");
  base::json::AppendQuoted(message, out);
  out.append("}}");
  return out;
}

std::string MakeJsonRpcResult(std::string_view id_raw, std::string_view result_json) {
  std::string out = R"({"jsonrpc":"2.0","id":)";
  out.append(id_raw.empty() ? "null" : id_raw);
  out.append(",\"result\":");
  out.append(result_json);
  out.append("}");
  return out;
}

std::string MakeMcpToolResult(std::string_view id_raw, std::string_view content_json,
                              bool is_error) {
  std::string out = R"({"jsonrpc":"2.0","id":)";
  out.append(id_raw.empty() ? "null" : id_raw);
  out.append(R"(,"result":{"content":)");
  out.append(content_json);
  out.append(",\"isError\":");
  out.append(is_error ? "true" : "false");
  out.append("}}");
  return out;
}

std::string MakeMcpTextError(std::string_view id_raw, std::string_view message) {
  std::string content = R"([{"type":"text","text":)";
  base::json::AppendQuoted(message, content);
  content.append("}]");
  return MakeMcpToolResult(id_raw, content, true);
}

std::string LowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char ch : s) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return out;
}

std::string ExtractUpstreamErrorMessage(std::string_view body) {
  auto doc = base::json::Parse(body);
  if (doc && doc->root().is_object()) {
    if (auto err = doc->root().find("error")) {
      if (err->is_string() && !err->string().empty()) {
        return std::string(err->string());
      }
      if (err->is_object()) {
        if (auto msg = err->find("message"); msg && msg->is_string() && !msg->string().empty()) {
          if (auto code = err->find("code"); code && code->is_string() && !code->string().empty()) {
            return std::format("{} ({})", msg->string(), code->string());
          }
          return std::string(msg->string());
        }
      }
    }
    if (auto msg = doc->root().find("message"); msg && msg->is_string() && !msg->string().empty()) {
      return std::string(msg->string());
    }
  }
  return std::string(body);
}

std::string ResponseError(std::string_view id_raw, int status, std::string_view body) {
  return MakeMcpTextError(id_raw,
                          std::format("HTTP {}: {}", status, ExtractUpstreamErrorMessage(body)));
}

bool IsValidVideoJobId(std::string_view raw_job_id) {
  if (raw_job_id.empty() || raw_job_id.size() > 128) return false;
  for (const char ch : raw_job_id) {
    const auto c = static_cast<unsigned char>(ch);
    const bool valid = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                       c == '_' || c == '-' || c == '.';
    if (!valid) return false;
  }
  return raw_job_id != "." && raw_job_id != "..";
}

// Validates a local file path for stdio input/output (rejects empty paths,
// NUL bytes, and parent-directory traversal segments).
std::expected<std::filesystem::path, std::string> ValidateLocalPath(std::string_view raw) {
  if (raw.empty()) return std::unexpected("file path must not be empty");
  if (raw.find('\0') != std::string_view::npos) {
    return std::unexpected("file path contains NUL byte");
  }
  std::filesystem::path p(raw);
  for (const auto& part : p) {
    if (part == "..") {
      return std::unexpected("parent traversal ('..') is not allowed in local file paths");
    }
  }
  return p;
}

std::expected<std::string, std::string> ReadLocalFileAsBase64(std::string_view raw_path) {
  auto p = ValidateLocalPath(raw_path);
  if (!p) return std::unexpected(p.error());
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(*p, ec);
  if (ec || std::filesystem::is_symlink(st) || !std::filesystem::is_regular_file(st)) {
    return std::unexpected(std::format("input file '{}' is not a readable regular file", raw_path));
  }
  const auto sz = std::filesystem::file_size(*p, ec);
  if (ec || sz > kMaxLocalFileBytes) {
    return std::unexpected(std::format("input file '{}' exceeds max size ({} bytes)", raw_path,
                                       kMaxLocalFileBytes));
  }
  std::ifstream in(*p, std::ios::binary);
  if (!in) {
    return std::unexpected(std::format("failed to open input file '{}'", raw_path));
  }
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
  if (sz > 0) {
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(sz));
    if (!in) {
      return std::unexpected(std::format("failed to read input file '{}'", raw_path));
    }
  }
  return base::Base64Encode(bytes);
}

std::expected<void, std::string> WriteLocalFileBytes(std::string_view raw_path,
                                                     std::span<const std::uint8_t> bytes) {
  auto p = ValidateLocalPath(raw_path);
  if (!p) return std::unexpected(p.error());
  if (bytes.size() > kMaxLocalFileBytes) {
    return std::unexpected("output file exceeds maximum allowed size");
  }
  std::error_code ec;
  const auto existing_st = std::filesystem::symlink_status(*p, ec);
  if (!ec && std::filesystem::is_symlink(existing_st)) {
    return std::unexpected(std::format("refusing symlink output path '{}'", raw_path));
  }
  if (!ec && !std::filesystem::is_regular_file(existing_st)) {
    return std::unexpected(std::format("output path '{}' is not a regular file", raw_path));
  }
  if (ec && ec != std::errc::no_such_file_or_directory) {
    return std::unexpected(
        std::format("cannot inspect output path '{}': {}", raw_path, ec.message()));
  }
  ec.clear();
  if (p->has_parent_path()) {
    std::filesystem::create_directories(p->parent_path(), ec);
    if (ec) {
      return std::unexpected(std::format("failed to create output directory: {}", ec.message()));
    }
  }
  std::ofstream out(*p, std::ios::binary | std::ios::trunc);
  if (!out) {
    return std::unexpected(std::format("failed to open output file '{}'", raw_path));
  }
  if (!bytes.empty()) {
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    if (!out) {
      return std::unexpected(std::format("failed to write output file '{}'", raw_path));
    }
  }
  return {};
}

// Resolves a media argument from either inline value or optional `*_path`.
std::expected<std::string, std::string> ResolveInputMedia(const base::json::Value& args,
                                                          std::string_view inline_key,
                                                          std::string_view path_key,
                                                          bool required) {
  if (auto p = args.find(path_key); p && p->is_string() && !p->string().empty()) {
    return ReadLocalFileAsBase64(p->string());
  }
  if (auto v = args.find(inline_key); v && v->is_string() && !v->string().empty()) {
    return std::string(v->string());
  }
  if (required) {
    return std::unexpected(std::format("{} (or {}) is required", inline_key, path_key));
  }
  return std::string{};
}

constexpr std::string_view kToolsListJson =
    R"({"tools":[)"
    R"({"name":"list_media_models","description":"List installed image, video, speech (TTS), and transcription (STT) models and voices.","inputSchema":{"type":"object","properties":{}},"annotations":{"title":"List Media Models","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true}},)"
    R"({"name":"generate_image","description":"Generate an image using the llmp image generation pipeline.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"Text description of the desired image."},"model":{"type":"string","description":"Image model name (default: 'image')."},"negative_prompt":{"type":"string","description":"Negative prompt to guide generation."},"size":{"type":"string","description":"Image dimensions in WxH (e.g. '1024x1024')."},"n":{"type":"integer","description":"Number of images to generate (1-16, default: 1)."},"num_inference_steps":{"type":"integer","description":"Denoising steps (1-200)."},"guidance_scale":{"type":"number","description":"CFG guidance scale."},"seed":{"type":"integer","description":"RNG seed for reproducibility."},"output_path":{"type":"string","description":"Optional local file path to save the generated PNG."}},"required":["prompt"]},"annotations":{"title":"Generate Image","readOnlyHint":false,"destructiveHint":false,"idempotentHint":false}},)"
    R"({"name":"edit_image","description":"Edit an existing image using prompt guidance and an optional mask.","inputSchema":{"type":"object","properties":{"image":{"type":"string","description":"Base64 or data-URI encoded input image."},"image_path":{"type":"string","description":"Optional local file path to the input image."},"prompt":{"type":"string","description":"Description of the desired modification."},"model":{"type":"string","description":"Image model name (default: 'image')."},"mask":{"type":"string","description":"Optional base64 or data-URI encoded mask image."},"mask_path":{"type":"string","description":"Optional local file path to the mask image."},"negative_prompt":{"type":"string","description":"Negative prompt."},"size":{"type":"string","description":"Target dimensions WxH."},"num_inference_steps":{"type":"integer","description":"Denoising steps."},"guidance_scale":{"type":"number","description":"CFG guidance scale."},"seed":{"type":"integer","description":"RNG seed."},"output_path":{"type":"string","description":"Optional local file path to save the edited PNG."}},"required":["prompt"]},"annotations":{"title":"Edit Image","readOnlyHint":false,"destructiveHint":false,"idempotentHint":false}},)"
    R"({"name":"generate_speech","description":"Synthesize speech audio from text using the speech pipeline.","inputSchema":{"type":"object","properties":{"input":{"type":"string","description":"Text to speak."},"model":{"type":"string","description":"Speech model name (default: 'alpha')."},"voice":{"type":"string","description":"Voice identifier (e.g. 'alloy')."},"speed":{"type":"number","description":"Speaking speed rate (default: 1.0)."},"reference_audio":{"type":"string","description":"Optional base64 or data-URI WAV reference audio for voice cloning; refused unless the model binds a speaker encoder."},"reference_audio_path":{"type":"string","description":"Optional local file path to WAV reference audio."},"reference_text":{"type":"string","description":"Optional transcript of the reference audio (in-context cloning; needs reference_audio and a bound reference codec)."},"output_path":{"type":"string","description":"Optional local file path to save the synthesized WAV."}},"required":["input"]},"annotations":{"title":"Generate Speech","readOnlyHint":false,"destructiveHint":false,"idempotentHint":false}},)"
    R"({"name":"transcribe_audio","description":"Transcribe speech audio into text.","inputSchema":{"type":"object","properties":{"file":{"type":"string","description":"Base64 or data-URI encoded WAV audio."},"file_path":{"type":"string","description":"Optional local file path to the WAV audio."},"model":{"type":"string","description":"Audio model name (default: 'whisper')."},"language":{"type":"string","description":"Language code (e.g. 'en')."},"prompt":{"type":"string","description":"Optional guide text for transcription."},"response_format":{"type":"string","description":"Format: 'json', 'verbose_json', 'text', 'srt', 'vtt' (default: 'json')."}},"required":[]},"annotations":{"title":"Transcribe Audio","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true}},)"
    R"({"name":"generate_video","description":"Submit an asynchronous video generation job.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"Text description of the desired video."},"model":{"type":"string","description":"Video model name (default: 'image')."},"size":{"type":"string","description":"Video resolution WxH (e.g. '832x480')."},"seconds":{"type":"number","description":"Video duration in seconds."},"duration_seconds":{"type":"number","description":"Video duration in seconds."},"fps":{"type":"integer","description":"Frames per second."},"num_inference_steps":{"type":"integer","description":"Denoising steps."},"guidance_scale":{"type":"number","description":"CFG scale."},"seed":{"type":"integer","description":"RNG seed."},"image":{"type":"string","description":"Optional base64 or data-URI initial frame for image-to-video."},"image_path":{"type":"string","description":"Optional local file path to initial frame."}},"required":["prompt"]},"annotations":{"title":"Generate Video","readOnlyHint":false,"destructiveHint":false,"idempotentHint":false}},)"
    R"({"name":"get_video_status","description":"Check the status of a video generation job and optionally retrieve or save video content.","inputSchema":{"type":"object","properties":{"id":{"type":"string","description":"Video job identifier (e.g. 'video_...')."},"include_content":{"type":"boolean","description":"Fetch video MP4 content if completed (default: true)."},"output_path":{"type":"string","description":"Optional local file path to save the completed MP4."}},"required":["id"]},"annotations":{"title":"Get Video Status","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true}},)"
    R"({"name":"cancel_video","description":"Cancel and delete a queued or running video generation job.","inputSchema":{"type":"object","properties":{"id":{"type":"string","description":"Video job identifier (e.g. 'video_...')."}},"required":["id"]},"annotations":{"title":"Cancel Video","readOnlyHint":false,"destructiveHint":false,"idempotentHint":true}})"
    R"(]})";

std::string HandleListMediaModels(std::string_view id_raw, const McpMediaOptions& options,
                                  const HttpPostFn& http) {
  auto resp = http ? http("GET", "/v1/models", "", "")
                   : DefaultHttpTransport(options, "GET", "/v1/models", "", "");
  if (!resp) {
    return MakeMcpTextError(id_raw, "HTTP request failed: " + resp.error());
  }
  if (resp->first != 200) {
    return ResponseError(id_raw, resp->first, resp->second);
  }
  auto doc = base::json::Parse(resp->second);
  if (!doc || !doc->root().is_object()) {
    return MakeMcpTextError(id_raw, "invalid JSON from /v1/models");
  }
  auto data = doc->root().find("data");
  std::string out = R"({"models":[)";
  bool first = true;
  if (data && data->is_array()) {
    for (std::size_t i = 0; i < data->size(); ++i) {
      const auto item = data->at(i);
      if (!item.is_object()) continue;
      bool is_media = false;
      if (auto kind = item.find("kind"); kind && kind->is_string()) {
        const std::string k = LowerAscii(kind->string());
        if (k.find("image") != std::string::npos || k.find("video") != std::string::npos ||
            k.find("speech") != std::string::npos || k.find("tts") != std::string::npos ||
            k.find("stt") != std::string::npos || k.find("transcription") != std::string::npos ||
            k.find("audio") != std::string::npos) {
          is_media = true;
        }
      }
      if (!is_media) {
        if (auto arch = item.find("architecture"); arch && arch->is_object()) {
          if (auto out_m = arch->find("output_modalities"); out_m && out_m->is_array()) {
            for (std::size_t j = 0; j < out_m->size(); ++j) {
              if (!out_m->at(j).is_string()) continue;
              const std::string om = LowerAscii(out_m->at(j).string());
              if (om == "image" || om == "video" || om == "audio") is_media = true;
            }
          }
        }
      }
      if (!is_media) {
        if (auto mods = item.find("modalities"); mods && mods->is_array()) {
          for (std::size_t j = 0; j < mods->size(); ++j) {
            if (!mods->at(j).is_string()) continue;
            const std::string m = LowerAscii(mods->at(j).string());
            if (m == "image_gen" || m == "video_gen" || m == "tts" || m == "stt" ||
                m == "speech" || m == "transcription" || m == "image_generation" ||
                m == "video_generation") {
              is_media = true;
            }
          }
        }
      }
      if (!is_media) continue;
      if (!first) out += ",";
      first = false;
      base::json::AppendValue(item, out);
    }
  }
  out += "]}";
  std::string content = R"([{"type":"text","text":)";
  base::json::AppendQuoted(out, content);
  content += "}]";
  return MakeMcpToolResult(id_raw, content, false);
}

std::string HandleGenerateImage(std::string_view id_raw, const base::json::Value& args,
                                const McpMediaOptions& options, const HttpPostFn& http) {
  auto prompt_val = args.find("prompt");
  if (!prompt_val || !prompt_val->is_string() || prompt_val->string().empty()) {
    return MakeMcpTextError(id_raw, "prompt is required");
  }

  std::string body = "{\"prompt\":";
  base::json::AppendQuoted(prompt_val->string(), body);

  std::string model = "image";
  if (auto m = args.find("model"); m && m->is_string() && !m->string().empty()) {
    model = std::string(m->string());
  }
  body += ",\"model\":";
  base::json::AppendQuoted(model, body);
  body += R"(,"response_format":"b64_json")";

  if (auto np = args.find("negative_prompt"); np && np->is_string()) {
    body += ",\"negative_prompt\":";
    base::json::AppendQuoted(np->string(), body);
  }
  if (auto sz = args.find("size"); sz && sz->is_string()) {
    body += ",\"size\":";
    base::json::AppendQuoted(sz->string(), body);
  }
  if (auto n = args.find("n"); n && n->is_integer()) {
    body += ",\"n\":" + std::to_string(n->int64().value_or(1));
  }
  if (auto steps = args.find("num_inference_steps"); steps && steps->is_integer()) {
    body += ",\"num_inference_steps\":" + std::to_string(steps->int64().value_or(20));
  }
  if (auto gs = args.find("guidance_scale"); gs && gs->is_number()) {
    body += std::format(",\"guidance_scale\":{:.3f}", gs->float64().value_or(4.0));
  }
  if (auto seed = args.find("seed"); seed && !seed->is_null()) {
    auto u = seed->uint64();
    if (!u) {
      return MakeMcpTextError(id_raw, "seed must be an unsigned 64-bit integer");
    }
    body += ",\"seed\":" + std::to_string(*u);
  }
  body += "}";

  auto resp = http ? http("POST", "/v1/images/generations", "application/json", body)
                   : DefaultHttpTransport(options, "POST", "/v1/images/generations",
                                          "application/json", body);
  if (!resp) {
    return MakeMcpTextError(id_raw, "HTTP request failed: " + resp.error());
  }
  if (resp->first != 200) {
    return ResponseError(id_raw, resp->first, resp->second);
  }

  auto doc = base::json::Parse(resp->second);
  if (!doc) {
    return MakeMcpTextError(id_raw, "invalid JSON from /v1/images/generations: " + resp->second);
  }

  auto data_val = doc->root().find("data");
  if (!data_val || !data_val->is_array()) {
    return MakeMcpTextError(id_raw, "missing data array in response: " + resp->second);
  }

  std::string saved_note;
  if (auto out_path = args.find("output_path"); out_path && out_path->is_string() &&
      !out_path->string().empty() && data_val->size() > 0) {
    if (auto b64 = data_val->at(0).find("b64_json"); b64 && b64->is_string()) {
      auto decoded = base::Base64Decode(b64->string(), kMaxLocalFileBytes);
      if (!decoded) {
        return MakeMcpTextError(id_raw, "failed to decode generated image: " + decoded.error());
      }
      auto wrote = WriteLocalFileBytes(out_path->string(), *decoded);
      if (!wrote) {
        return MakeMcpTextError(id_raw, wrote.error());
      }
      saved_note = std::format(" Saved to {}.", out_path->string());
    }
  }

  std::string summary = "Generated " + std::to_string(data_val->size()) + " image(s)." + saved_note;
  if (auto adj = doc->root().find("size_adjustment_log");
      adj && adj->is_string() && !adj->string().empty()) {
    summary += " Note: " + std::string(adj->string());
  }

  std::string content = R"([{"type":"text","text":)";
  base::json::AppendQuoted(summary, content);
  content += "}";

  for (std::size_t i = 0; i < data_val->size(); ++i) {
    auto item = data_val->at(i);
    auto b64 = item.find("b64_json");
    if (b64 && b64->is_string()) {
      content += R"(,{"type":"image","data":)";
      base::json::AppendQuoted(b64->string(), content);
      content += R"(,"mimeType":"image/png"})";
    }
  }
  content += "]";
  return MakeMcpToolResult(id_raw, content, false);
}

std::string HandleEditImage(std::string_view id_raw, const base::json::Value& args,
                            const McpMediaOptions& options, const HttpPostFn& http) {
  auto img_res = ResolveInputMedia(args, "image", "image_path", true);
  if (!img_res) {
    return MakeMcpTextError(id_raw, img_res.error());
  }
  auto prompt_val = args.find("prompt");
  if (!prompt_val || !prompt_val->is_string() || prompt_val->string().empty()) {
    return MakeMcpTextError(id_raw, "prompt is required");
  }

  std::string body = "{\"image\":";
  base::json::AppendQuoted(*img_res, body);
  body += ",\"prompt\":";
  base::json::AppendQuoted(prompt_val->string(), body);

  std::string model = "image";
  if (auto m = args.find("model"); m && m->is_string() && !m->string().empty()) {
    model = std::string(m->string());
  }
  body += ",\"model\":";
  base::json::AppendQuoted(model, body);
  body += R"(,"response_format":"b64_json")";

  auto mask_res = ResolveInputMedia(args, "mask", "mask_path", false);
  if (!mask_res) {
    return MakeMcpTextError(id_raw, mask_res.error());
  }
  if (!mask_res->empty()) {
    body += ",\"mask\":";
    base::json::AppendQuoted(*mask_res, body);
  }
  if (auto np = args.find("negative_prompt"); np && np->is_string()) {
    body += ",\"negative_prompt\":";
    base::json::AppendQuoted(np->string(), body);
  }
  if (auto sz = args.find("size"); sz && sz->is_string()) {
    body += ",\"size\":";
    base::json::AppendQuoted(sz->string(), body);
  }
  if (auto steps = args.find("num_inference_steps"); steps && steps->is_integer()) {
    body += ",\"num_inference_steps\":" + std::to_string(steps->int64().value_or(20));
  }
  if (auto gs = args.find("guidance_scale"); gs && gs->is_number()) {
    body += std::format(",\"guidance_scale\":{:.3f}", gs->float64().value_or(4.0));
  }
  if (auto seed = args.find("seed"); seed && !seed->is_null()) {
    auto u = seed->uint64();
    if (!u) {
      return MakeMcpTextError(id_raw, "seed must be an unsigned 64-bit integer");
    }
    body += ",\"seed\":" + std::to_string(*u);
  }
  body += "}";

  auto resp =
      http ? http("POST", "/v1/images/edits", "application/json", body)
           : DefaultHttpTransport(options, "POST", "/v1/images/edits", "application/json", body);
  if (!resp) {
    return MakeMcpTextError(id_raw, "HTTP request failed: " + resp.error());
  }
  if (resp->first != 200) {
    return ResponseError(id_raw, resp->first, resp->second);
  }

  auto doc = base::json::Parse(resp->second);
  if (!doc) {
    return MakeMcpTextError(id_raw, "invalid JSON from /v1/images/edits: " + resp->second);
  }

  auto data_val = doc->root().find("data");
  if (!data_val || !data_val->is_array()) {
    return MakeMcpTextError(id_raw, "missing data array in response: " + resp->second);
  }

  std::string saved_note;
  if (auto out_path = args.find("output_path"); out_path && out_path->is_string() &&
      !out_path->string().empty() && data_val->size() > 0) {
    if (auto b64 = data_val->at(0).find("b64_json"); b64 && b64->is_string()) {
      auto decoded = base::Base64Decode(b64->string(), kMaxLocalFileBytes);
      if (!decoded) {
        return MakeMcpTextError(id_raw, "failed to decode edited image: " + decoded.error());
      }
      auto wrote = WriteLocalFileBytes(out_path->string(), *decoded);
      if (!wrote) {
        return MakeMcpTextError(id_raw, wrote.error());
      }
      saved_note = std::format(" Saved to {}.", out_path->string());
    }
  }

  std::string summary =
      "Edited image (" + std::to_string(data_val->size()) + " result(s))." + saved_note;
  std::string content = R"([{"type":"text","text":)";
  base::json::AppendQuoted(summary, content);
  content += "}";

  for (std::size_t i = 0; i < data_val->size(); ++i) {
    auto item = data_val->at(i);
    auto b64 = item.find("b64_json");
    if (b64 && b64->is_string()) {
      content += R"(,{"type":"image","data":)";
      base::json::AppendQuoted(b64->string(), content);
      content += R"(,"mimeType":"image/png"})";
    }
  }
  content += "]";
  return MakeMcpToolResult(id_raw, content, false);
}

std::string HandleGenerateSpeech(std::string_view id_raw, const base::json::Value& args,
                                 const McpMediaOptions& options, const HttpPostFn& http) {
  auto input_val = args.find("input");
  if (!input_val || !input_val->is_string() || input_val->string().empty()) {
    return MakeMcpTextError(id_raw, "input is required");
  }

  std::string body = "{\"input\":";
  base::json::AppendQuoted(input_val->string(), body);

  std::string model = "alpha";
  if (auto m = args.find("model"); m && m->is_string() && !m->string().empty()) {
    model = std::string(m->string());
  }
  body += ",\"model\":";
  base::json::AppendQuoted(model, body);
  body += R"(,"response_format":"wav")";

  if (auto voice = args.find("voice"); voice && voice->is_string()) {
    body += ",\"voice\":";
    base::json::AppendQuoted(voice->string(), body);
  }
  if (auto speed = args.find("speed"); speed && speed->is_number()) {
    body += std::format(",\"speed\":{:.3f}", speed->float64().value_or(1.0));
  }
  // A voice-cloning reference is forwarded or refused, never dropped: the
  // route then refuses what the model cannot clone (C7).
  for (const std::string_view field : {"reference_audio", "reference_text"}) {
    auto ref = args.find(field);
    if (!ref || ref->is_null()) continue;
    if (!ref->is_string())
      return MakeMcpTextError(id_raw, std::format("{} must be a string", field));
    body += std::format(",\"{}\":", field);
    base::json::AppendQuoted(ref->string(), body);
  }
  if (!args.find("reference_audio")) {
    if (auto ref_p = args.find("reference_audio_path");
        ref_p && ref_p->is_string() && !ref_p->string().empty()) {
      auto b64 = ReadLocalFileAsBase64(ref_p->string());
      if (!b64) return MakeMcpTextError(id_raw, b64.error());
      body += ",\"reference_audio\":";
      base::json::AppendQuoted(*b64, body);
    }
  }
  body += "}";

  auto resp =
      http ? http("POST", "/v1/audio/speech", "application/json", body)
           : DefaultHttpTransport(options, "POST", "/v1/audio/speech", "application/json", body);
  if (!resp) {
    return MakeMcpTextError(id_raw, "HTTP request failed: " + resp.error());
  }
  if (resp->first != 200) {
    return ResponseError(id_raw, resp->first, resp->second);
  }

  const std::span<const std::uint8_t> audio_bytes(
      reinterpret_cast<const std::uint8_t*>(resp->second.data()), resp->second.size());
  std::string saved_note;
  if (auto out_path = args.find("output_path"); out_path && out_path->is_string() &&
      !out_path->string().empty()) {
    auto wrote = WriteLocalFileBytes(out_path->string(), audio_bytes);
    if (!wrote) return MakeMcpTextError(id_raw, wrote.error());
    saved_note = std::format(" Saved to {}.", out_path->string());
  }

  std::string b64 = base::Base64Encode(audio_bytes);
  std::string summary =
      std::format("Synthesized audio ({} bytes).{}", resp->second.size(), saved_note);

  std::string content = R"([{"type":"text","text":)";
  base::json::AppendQuoted(summary, content);
  content += R"(},{"type":"audio","data":)";
  base::json::AppendQuoted(b64, content);
  content += R"(,"mimeType":"audio/wav"}])";
  return MakeMcpToolResult(id_raw, content, false);
}

std::string HandleTranscribeAudio(std::string_view id_raw, const base::json::Value& args,
                                  const McpMediaOptions& options, const HttpPostFn& http) {
  auto file_res = ResolveInputMedia(args, "file", "file_path", true);
  if (!file_res) {
    return MakeMcpTextError(id_raw, file_res.error());
  }

  std::string body = "{\"file\":";
  base::json::AppendQuoted(*file_res, body);

  std::string model = "whisper";
  if (auto m = args.find("model"); m && m->is_string() && !m->string().empty()) {
    model = std::string(m->string());
  }
  body += ",\"model\":";
  base::json::AppendQuoted(model, body);

  if (auto lang = args.find("language"); lang && lang->is_string()) {
    body += ",\"language\":";
    base::json::AppendQuoted(lang->string(), body);
  }
  if (auto prompt = args.find("prompt"); prompt && prompt->is_string()) {
    body += ",\"prompt\":";
    base::json::AppendQuoted(prompt->string(), body);
  }
  if (auto fmt = args.find("response_format"); fmt && fmt->is_string()) {
    body += ",\"response_format\":";
    base::json::AppendQuoted(fmt->string(), body);
  }
  body += "}";

  auto resp = http ? http("POST", "/v1/audio/transcriptions", "application/json", body)
                   : DefaultHttpTransport(options, "POST", "/v1/audio/transcriptions",
                                          "application/json", body);
  if (!resp) {
    return MakeMcpTextError(id_raw, "HTTP request failed: " + resp.error());
  }
  if (resp->first != 200) {
    return ResponseError(id_raw, resp->first, resp->second);
  }

  std::string content = R"([{"type":"text","text":)";
  base::json::AppendQuoted(resp->second, content);
  content += "}]";
  return MakeMcpToolResult(id_raw, content, false);
}

std::string HandleGenerateVideo(std::string_view id_raw, const base::json::Value& args,
                                const McpMediaOptions& options, const HttpPostFn& http) {
  auto prompt_val = args.find("prompt");
  if (!prompt_val || !prompt_val->is_string() || prompt_val->string().empty()) {
    return MakeMcpTextError(id_raw, "prompt is required");
  }

  std::string body = "{\"prompt\":";
  base::json::AppendQuoted(prompt_val->string(), body);

  std::string model = "image";
  if (auto m = args.find("model"); m && m->is_string() && !m->string().empty()) {
    model = std::string(m->string());
  }
  body += ",\"model\":";
  base::json::AppendQuoted(model, body);

  if (auto sz = args.find("size"); sz && sz->is_string()) {
    body += ",\"size\":";
    base::json::AppendQuoted(sz->string(), body);
  }
  if (auto sec = args.find("seconds"); sec && sec->is_number()) {
    body += std::format(",\"seconds\":{:.3f}", sec->float64().value_or(2.0));
  } else if (auto dur = args.find("duration_seconds"); dur && dur->is_number()) {
    body += std::format(",\"seconds\":{:.3f}", dur->float64().value_or(2.0));
  }
  if (auto fps = args.find("fps"); fps && fps->is_integer()) {
    body += ",\"fps\":" + std::to_string(fps->int64().value_or(16));
  }
  if (auto steps = args.find("num_inference_steps"); steps && steps->is_integer()) {
    body += ",\"num_inference_steps\":" + std::to_string(steps->int64().value_or(30));
  }
  if (auto gs = args.find("guidance_scale"); gs && gs->is_number()) {
    body += std::format(",\"guidance_scale\":{:.3f}", gs->float64().value_or(5.0));
  }
  if (auto seed = args.find("seed"); seed && !seed->is_null()) {
    auto u = seed->uint64();
    if (!u) {
      return MakeMcpTextError(id_raw, "seed must be an unsigned 64-bit integer");
    }
    body += ",\"seed\":" + std::to_string(*u);
  }
  auto img_res = ResolveInputMedia(args, "image", "image_path", false);
  if (!img_res) return MakeMcpTextError(id_raw, img_res.error());
  if (!img_res->empty()) {
    body += ",\"image\":";
    base::json::AppendQuoted(*img_res, body);
  }
  body += "}";

  auto resp = http ? http("POST", "/v1/videos", "application/json", body)
                   : DefaultHttpTransport(options, "POST", "/v1/videos", "application/json", body);
  if (!resp) {
    return MakeMcpTextError(id_raw, "HTTP request failed: " + resp.error());
  }
  if (resp->first != 200) {
    return ResponseError(id_raw, resp->first, resp->second);
  }

  std::string content = R"([{"type":"text","text":)";
  base::json::AppendQuoted(resp->second, content);
  content += "}]";
  return MakeMcpToolResult(id_raw, content, false);
}

std::string HandleGetVideoStatus(std::string_view id_raw, const base::json::Value& args,
                                 const McpMediaOptions& options, const HttpPostFn& http) {
  auto job_id_val = args.find("id");
  if (!job_id_val || !job_id_val->is_string() || !IsValidVideoJobId(job_id_val->string())) {
    return MakeMcpTextError(id_raw, "invalid video job id");
  }
  std::string job_id(job_id_val->string());

  bool include_content = true;
  if (auto inc = args.find("include_content"); inc && inc->is_bool()) {
    include_content = inc->boolean();
  }

  std::string path = "/v1/videos/" + job_id;
  auto resp = http ? http("GET", path, "", "") : DefaultHttpTransport(options, "GET", path, "", "");
  if (!resp) {
    return MakeMcpTextError(id_raw, "HTTP request failed: " + resp.error());
  }
  if (resp->first != 200) {
    return ResponseError(id_raw, resp->first, resp->second);
  }

  auto doc = base::json::Parse(resp->second);
  bool is_completed = false;
  bool content_available = false;
  if (doc) {
    if (auto st = doc->root().find("status");
        st && st->is_string() && st->string() == "completed") {
      is_completed = true;
    }
    if (auto ca = doc->root().find("content_available"); ca && ca->is_bool()) {
      content_available = ca->boolean();
    }
  }

  if (include_content && is_completed && content_available) {
    std::string content_path = "/v1/videos/" + job_id + "/content";
    auto content_resp = http ? http("GET", content_path, "", "")
                             : DefaultHttpTransport(options, "GET", content_path, "", "");
    if (content_resp && content_resp->first == 200) {
      const std::span<const std::uint8_t> vbytes(
          reinterpret_cast<const std::uint8_t*>(content_resp->second.data()),
          content_resp->second.size());
      if (auto out_path = args.find("output_path"); out_path && out_path->is_string() &&
          !out_path->string().empty()) {
        auto wrote = WriteLocalFileBytes(out_path->string(), vbytes);
        if (!wrote) return MakeMcpTextError(id_raw, wrote.error());
      }
      std::string b64 = base::Base64Encode(vbytes);
      std::string content = R"([{"type":"text","text":)";
      base::json::AppendQuoted(resp->second, content);
      content += R"(},{"type":"resource","resource":{"uri":)";
      base::json::AppendQuoted("video://" + job_id, content);
      content += R"(,"mimeType":"video/mp4","blob":)";
      base::json::AppendQuoted(b64, content);
      content += "}}]";
      return MakeMcpToolResult(id_raw, content, false);
    }
  }

  std::string content = R"([{"type":"text","text":)";
  base::json::AppendQuoted(resp->second, content);
  content += "}]";
  return MakeMcpToolResult(id_raw, content, false);
}

std::string HandleCancelVideo(std::string_view id_raw, const base::json::Value& args,
                              const McpMediaOptions& options, const HttpPostFn& http) {
  auto job_id_val = args.find("id");
  if (!job_id_val || !job_id_val->is_string() || !IsValidVideoJobId(job_id_val->string())) {
    return MakeMcpTextError(id_raw, "invalid video job id");
  }
  const std::string path = "/v1/videos/" + std::string(job_id_val->string());
  auto resp =
      http ? http("DELETE", path, "", "") : DefaultHttpTransport(options, "DELETE", path, "", "");
  if (!resp) {
    return MakeMcpTextError(id_raw, "HTTP request failed: " + resp.error());
  }
  if (resp->first != 200 && resp->first != 204) {
    return ResponseError(id_raw, resp->first, resp->second);
  }
  const std::string out = resp->second.empty() ? R"({"status":"cancelled"})" : resp->second;
  std::string content = R"([{"type":"text","text":)";
  base::json::AppendQuoted(out, content);
  content += "}]";
  return MakeMcpToolResult(id_raw, content, false);
}

}  // namespace

std::expected<std::pair<int, std::string>, std::string> DefaultHttpTransport(
    const McpMediaOptions& options, std::string_view method, std::string_view path,
    std::string_view content_type, std::string_view body) {
  const auto has_ctl_or_space = [](std::string_view s, bool allow_space) {
    return std::ranges::any_of(s, [allow_space](char ch) {
      const auto c = static_cast<unsigned char>(ch);
      return c < 0x20 || c == 0x7F || (!allow_space && c == ' ');
    });
  };
  if (has_ctl_or_space(method, false) || has_ctl_or_space(path, false) ||
      has_ctl_or_space(options.endpoint, false) || has_ctl_or_space(content_type, true) ||
      has_ctl_or_space(options.api_key, false)) {
    return std::unexpected("HTTP request header or target contains control characters");
  }
  if (!options.endpoint.starts_with("http://") && !options.endpoint.starts_with("https://")) {
    return std::unexpected("endpoint must start with http:// or https://");
  }

  EnsureCurlInit();
  CurlHandle curl(curl_easy_init());
  if (!curl) {
    return std::unexpected("curl_easy_init failed");
  }

  std::string url = options.endpoint;
  while (url.size() > 1 && url.ends_with('/')) {
    url.pop_back();
  }
  if (!path.starts_with('/')) {
    url.push_back('/');
  }
  url.append(path);

  CurlSlist headers;
  if (!content_type.empty()) {
    const std::string h = std::format("Content-Type: {}", content_type);
    headers.reset(curl_slist_append(headers.release(), h.c_str()));
  }
  if (!options.api_key.empty()) {
    const std::string h = std::format("Authorization: Bearer {}", options.api_key);
    headers.reset(curl_slist_append(headers.release(), h.c_str()));
  }

  CurlBuffer buf;
  std::array<char, CURL_ERROR_SIZE> errbuf{};

  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "http,https");
  curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
  curl_easy_setopt(curl.get(), CURLOPT_CUSTOMREQUEST, std::string(method).c_str());
  if (!body.empty() || method == "POST" || method == "PUT") {
    curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, body.data());
    curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE_LARGE,
                     static_cast<curl_off_t>(body.size()));
  }
  if (headers) {
    curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
  }
  curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, "llmp-mcp-media");
  curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 30L);
  if (options.timeout_seconds > 0) {
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, static_cast<long>(options.timeout_seconds));
  }
  if (!options.ca_cert_path.empty()) {
    curl_easy_setopt(curl.get(), CURLOPT_CAINFO, options.ca_cert_path.c_str());
  }
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, CurlWriteCallback);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &buf);
  curl_easy_setopt(curl.get(), CURLOPT_ERRORBUFFER, errbuf.data());

  const CURLcode rc = curl_easy_perform(curl.get());
  if (buf.overflow) {
    return std::unexpected("HTTP response exceeded maximum allowed size");
  }
  if (rc != CURLE_OK) {
    const std::string msg =
        errbuf[0] != '\0' ? std::string(errbuf.data()) : std::string(curl_easy_strerror(rc));
    return std::unexpected(msg);
  }
  long http_code = 0;
  curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http_code);
  return std::pair<int, std::string>{static_cast<int>(http_code), std::move(buf.body)};
}

std::optional<std::string> HandleMcpMediaMessage(std::string_view line,
                                                 const McpMediaOptions& options,
                                                 const HttpPostFn& transport) {
  auto doc = base::json::Parse(line);
  if (!doc || !doc->root().is_object()) {
    return MakeJsonRpcError("", -32700, "Parse error");
  }

  const auto& root = doc->root();
  auto id_val = root.find("id");
  std::string id_raw = "null";
  bool is_notification = !id_val.has_value();

  if (id_val) {
    if (id_val->is_number()) {
      id_raw = std::string(id_val->number());
    } else if (id_val->is_string()) {
      id_raw.clear();
      base::json::AppendQuoted(id_val->string(), id_raw);
    } else if (id_val->is_null()) {
      id_raw = "null";
    }
  }

  auto method_val = root.find("method");
  if (!method_val || !method_val->is_string()) {
    if (is_notification) return std::nullopt;
    return MakeJsonRpcError(id_raw, -32600, "Invalid Request: missing method");
  }
  std::string_view method = method_val->string();

  // Notification: notifications/initialized
  if (method == "notifications/initialized" ||
      (is_notification && method.starts_with("notifications/"))) {
    return std::nullopt;
  }

  // initialize
  if (method == "initialize") {
    std::string proto = "2024-11-05";
    if (auto params = root.find("params"); params && params->is_object()) {
      if (auto pv = params->find("protocolVersion");
          pv && pv->is_string() && !pv->string().empty()) {
        proto = std::string(pv->string());
      }
    }
    const auto& build_info = base::GetBuildInfo();
    std::string ver = build_info.version.empty() ? "0.1.0" : std::string(build_info.version);
    std::string res = R"({"protocolVersion":)";
    base::json::AppendQuoted(proto, res);
    res.append(
        R"(,"capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"llmp-mcp-media","version":)");
    base::json::AppendQuoted(ver, res);
    res.append("}}");
    return MakeJsonRpcResult(id_raw, res);
  }

  // ping
  if (method == "ping") {
    return MakeJsonRpcResult(id_raw, "{}");
  }

  // tools/list
  if (method == "tools/list") {
    return MakeJsonRpcResult(id_raw, kToolsListJson);
  }

  // tools/call
  if (method == "tools/call") {
    auto params = root.find("params");
    if (!params || !params->is_object()) {
      return MakeJsonRpcError(id_raw, -32602, "Invalid params: params must be an object");
    }
    auto name_val = params->find("name");
    if (!name_val || !name_val->is_string()) {
      return MakeJsonRpcError(id_raw, -32602, "Invalid params: name is required");
    }
    std::string_view name = name_val->string();

    base::json::Value args = *params;
    if (auto a = params->find("arguments"); a && a->is_object()) {
      args = *a;
    }

    if (name == "list_media_models") {
      return HandleListMediaModels(id_raw, options, transport);
    }
    if (name == "generate_image") {
      return HandleGenerateImage(id_raw, args, options, transport);
    }
    if (name == "edit_image") {
      return HandleEditImage(id_raw, args, options, transport);
    }
    if (name == "generate_speech") {
      return HandleGenerateSpeech(id_raw, args, options, transport);
    }
    if (name == "transcribe_audio") {
      return HandleTranscribeAudio(id_raw, args, options, transport);
    }
    if (name == "generate_video") {
      return HandleGenerateVideo(id_raw, args, options, transport);
    }
    if (name == "get_video_status") {
      return HandleGetVideoStatus(id_raw, args, options, transport);
    }
    if (name == "cancel_video") {
      return HandleCancelVideo(id_raw, args, options, transport);
    }

    return MakeMcpTextError(id_raw, std::format("unknown tool: {}", name));
  }

  // If request was a notification, don't answer unknown methods
  if (is_notification) {
    return std::nullopt;
  }
  return MakeJsonRpcError(id_raw, -32601, std::format("Method not found: {}", method));
}

int RunMcpMedia(std::span<const std::string_view> args, std::FILE* in, std::FILE* out,
                std::FILE* err) {
  McpMediaOptions options;
  // getenv runs at startup, before any thread exists.
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env_ep = std::getenv("LLMP_ENDPOINT"); env_ep && *env_ep) {
    options.endpoint = env_ep;
  }
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env_key = std::getenv("LLMP_API_KEY"); env_key && *env_key) {
    options.api_key = env_key;
  }
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env_ca = std::getenv("LLMP_CA_CERT"); env_ca && *env_ca) {
    options.ca_cert_path = env_ca;
  }

  for (std::size_t i = 0; i < args.size(); ++i) {
    if (args[i] == "--help" || args[i] == "-h") {
      (void)std::fwrite(kMcpMediaHelp.data(), 1, kMcpMediaHelp.size(), out);
      (void)std::fflush(out);
      return kExitOk;
    }
    if (args[i] == "--endpoint") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        (void)std::fwrite("llmp: --endpoint needs a URL\n", 1, 30, err);
        return kExitUsage;
      }
      options.endpoint = std::string(args[++i]);
    } else if (args[i] == "--api-key") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        (void)std::fwrite("llmp: --api-key needs a KEY\n", 1, 29, err);
        return kExitUsage;
      }
      options.api_key = std::string(args[++i]);
    } else if (args[i] == "--ca-cert") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        (void)std::fwrite("llmp: --ca-cert needs a PATH\n", 1, 30, err);
        return kExitUsage;
      }
      options.ca_cert_path = std::string(args[++i]);
    } else if (args[i] == "--timeout") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        (void)std::fwrite(
            "llmp: --timeout needs a non-negative integer in seconds (0 for unlimited)\n", 1, 74,
            err);
        return kExitUsage;
      }
      int timeout = -1;
      auto sv = args[++i];
      auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), timeout);
      if (ec != std::errc() || ptr != sv.data() + sv.size() || timeout < 0) {
        (void)std::fwrite(
            "llmp: --timeout needs a non-negative integer in seconds (0 for unlimited)\n", 1, 74,
            err);
        return kExitUsage;
      }
      options.timeout_seconds = timeout;
    } else {
      std::string msg = std::format("llmp: unexpected argument '{}' after mcp-media\n", args[i]);
      (void)std::fwrite(msg.data(), 1, msg.size(), err);
      return kExitUsage;
    }
  }

  char* line_buf = nullptr;
  std::size_t line_cap = 0;
  while (true) {
    ssize_t read_bytes = ::getline(&line_buf, &line_cap, in);
    if (read_bytes < 0) {
      break;
    }
    std::string_view line(line_buf, static_cast<std::size_t>(read_bytes));
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
      line.remove_suffix(1);
    }
    if (line.empty()) continue;

    auto resp = HandleMcpMediaMessage(line, options);
    if (resp.has_value()) {
      (void)std::fwrite(resp->data(), 1, resp->size(), out);
      (void)std::fputc('\n', out);
      (void)std::fflush(out);
    }
  }
  std::free(line_buf);

  return kExitOk;
}

}  // namespace llmp::cli
