// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/mcp_media.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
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
#include "platform/sockets.h"

namespace llmp::cli {
namespace {

constexpr std::string_view kMcpMediaHelp =
    "Usage: llmp mcp-media [--endpoint URL] [--api-key KEY] [--timeout SECONDS]\n"
    "\n"
    "Run an MCP (Model Context Protocol) JSON-RPC 2.0 media server over stdio.\n"
    "\n"
    "Options:\n"
    "  --endpoint URL       llmp HTTP endpoint (default $LLMP_ENDPOINT or http://127.0.0.1:8114)\n"
    "  --api-key KEY        optional API key for bearer authorization (default $LLMP_API_KEY)\n"
    "  --timeout SECONDS    request timeout in seconds (0 for unlimited, default 0)\n"
    "  --help, -h           print this help\n";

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

std::expected<std::string, std::string> DecodeChunkedBody(std::string_view raw_body) {
  std::string out;
  std::size_t pos = 0;
  while (pos < raw_body.size()) {
    auto line_end = raw_body.find("\r\n", pos);
    std::size_t sep_len = 2;
    if (line_end == std::string_view::npos) {
      line_end = raw_body.find('\n', pos);
      sep_len = 1;
    }
    if (line_end == std::string_view::npos) {
      return std::unexpected("malformed chunked response: missing chunk size line terminator");
    }
    std::string_view size_line = raw_body.substr(pos, line_end - pos);
    if (auto semi = size_line.find(';'); semi != std::string_view::npos) {
      size_line = size_line.substr(0, semi);
    }
    while (!size_line.empty() && (size_line.front() == ' ' || size_line.front() == '\t')) {
      size_line.remove_prefix(1);
    }
    while (!size_line.empty() && (size_line.back() == ' ' || size_line.back() == '\t')) {
      size_line.remove_suffix(1);
    }
    if (size_line.empty()) {
      return std::unexpected("malformed chunked response: empty chunk size");
    }
    std::size_t chunk_size = 0;
    auto [ptr, ec] =
        std::from_chars(size_line.data(), size_line.data() + size_line.size(), chunk_size, 16);
    if (ec != std::errc{} || ptr != size_line.data() + size_line.size()) {
      return std::unexpected("malformed chunked response: invalid hex chunk size");
    }
    pos = line_end + sep_len;
    if (chunk_size == 0) {
      return out;
    }
    if (chunk_size > raw_body.size() - pos) {
      return std::unexpected("malformed chunked response: truncated chunk payload");
    }
    out.append(raw_body.substr(pos, chunk_size));
    pos += chunk_size;
    if (pos + 2 <= raw_body.size() && raw_body.substr(pos, 2) == "\r\n") {
      pos += 2;
    } else if (pos + 1 <= raw_body.size() && raw_body[pos] == '\n') {
      pos += 1;
    } else {
      return std::unexpected("malformed chunked response: missing trailing CRLF after chunk");
    }
  }
  return std::unexpected("malformed chunked response: missing terminal zero chunk");
}

constexpr std::string_view kToolsListJson =
    R"({"tools":[)"
    R"({"name":"generate_image","description":"Generate an image using the llmp image generation pipeline.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"Text description of the desired image."},"model":{"type":"string","description":"Image model name (default: 'image')."},"negative_prompt":{"type":"string","description":"Negative prompt to guide generation."},"size":{"type":"string","description":"Image dimensions in WxH (e.g. '1024x1024')."},"n":{"type":"integer","description":"Number of images to generate (1-16, default: 1)."},"num_inference_steps":{"type":"integer","description":"Denoising steps (1-200)."},"guidance_scale":{"type":"number","description":"CFG guidance scale."},"seed":{"type":"integer","description":"RNG seed for reproducibility."}},"required":["prompt"]}},)"
    R"({"name":"edit_image","description":"Edit an existing image using prompt guidance and an optional mask.","inputSchema":{"type":"object","properties":{"image":{"type":"string","description":"Base64 or data-URI encoded input image."},"prompt":{"type":"string","description":"Description of the desired modification."},"model":{"type":"string","description":"Image model name (default: 'image')."},"mask":{"type":"string","description":"Optional base64 or data-URI encoded mask image."},"negative_prompt":{"type":"string","description":"Negative prompt."},"size":{"type":"string","description":"Target dimensions WxH."},"num_inference_steps":{"type":"integer","description":"Denoising steps."},"guidance_scale":{"type":"number","description":"CFG guidance scale."},"seed":{"type":"integer","description":"RNG seed."}},"required":["image","prompt"]}},)"
    R"({"name":"generate_speech","description":"Synthesize speech audio from text using the speech pipeline.","inputSchema":{"type":"object","properties":{"input":{"type":"string","description":"Text to speak."},"model":{"type":"string","description":"Speech model name (default: 'alpha')."},"voice":{"type":"string","description":"Voice identifier (e.g. 'alloy')."},"speed":{"type":"number","description":"Speaking speed rate (default: 1.0)."},"reference_audio":{"type":"string","description":"Optional base64 or data-URI WAV reference audio for voice cloning; refused unless the model binds a speaker encoder."},"reference_text":{"type":"string","description":"Optional transcript of the reference audio (in-context cloning; needs reference_audio and a bound reference codec)."}},"required":["input"]}},)"
    R"({"name":"transcribe_audio","description":"Transcribe speech audio into text.","inputSchema":{"type":"object","properties":{"file":{"type":"string","description":"Base64 or data-URI encoded WAV audio."},"model":{"type":"string","description":"Audio model name (default: 'whisper')."},"language":{"type":"string","description":"Language code (e.g. 'en')."},"prompt":{"type":"string","description":"Optional guide text for transcription."},"response_format":{"type":"string","description":"Format: 'json', 'verbose_json', 'text', 'srt', 'vtt' (default: 'json')."}},"required":["file"]}},)"
    R"({"name":"generate_video","description":"Submit an asynchronous video generation job.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"Text description of the desired video."},"model":{"type":"string","description":"Video model name (default: 'image')."},"size":{"type":"string","description":"Video resolution WxH (e.g. '832x480')."},"seconds":{"type":"number","description":"Video duration in seconds."},"duration_seconds":{"type":"number","description":"Video duration in seconds."},"fps":{"type":"integer","description":"Frames per second."},"num_inference_steps":{"type":"integer","description":"Denoising steps."},"guidance_scale":{"type":"number","description":"CFG scale."},"seed":{"type":"integer","description":"RNG seed."},"image":{"type":"string","description":"Optional base64 or data-URI initial frame for image-to-video."}},"required":["prompt"]}},)"
    R"({"name":"get_video_status","description":"Check the status of a video generation job and optionally retrieve video content.","inputSchema":{"type":"object","properties":{"id":{"type":"string","description":"Video job identifier (e.g. 'video_...')."},"include_content":{"type":"boolean","description":"Fetch video MP4 content if completed (default: true)."}},"required":["id"]}})"
    R"(]})";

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

  std::string summary = "Generated " + std::to_string(data_val->size()) + " image(s).";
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
  auto img_val = args.find("image");
  if (!img_val || !img_val->is_string() || img_val->string().empty()) {
    return MakeMcpTextError(id_raw, "image is required");
  }
  auto prompt_val = args.find("prompt");
  if (!prompt_val || !prompt_val->is_string() || prompt_val->string().empty()) {
    return MakeMcpTextError(id_raw, "prompt is required");
  }

  std::string body = "{\"image\":";
  base::json::AppendQuoted(img_val->string(), body);
  body += ",\"prompt\":";
  base::json::AppendQuoted(prompt_val->string(), body);

  std::string model = "image";
  if (auto m = args.find("model"); m && m->is_string() && !m->string().empty()) {
    model = std::string(m->string());
  }
  body += ",\"model\":";
  base::json::AppendQuoted(model, body);
  body += R"(,"response_format":"b64_json")";

  if (auto mask = args.find("mask"); mask && mask->is_string()) {
    body += ",\"mask\":";
    base::json::AppendQuoted(mask->string(), body);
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

  std::string summary = "Edited image (" + std::to_string(data_val->size()) + " result(s)).";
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

  std::string b64 = base::Base64Encode(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(resp->second.data()), resp->second.size()));
  std::string summary = std::format("Synthesized audio ({} bytes).", resp->second.size());

  std::string content = R"([{"type":"text","text":)";
  base::json::AppendQuoted(summary, content);
  content += R"(},{"type":"audio","data":)";
  base::json::AppendQuoted(b64, content);
  content += R"(,"mimeType":"audio/wav"}])";
  return MakeMcpToolResult(id_raw, content, false);
}

std::string HandleTranscribeAudio(std::string_view id_raw, const base::json::Value& args,
                                  const McpMediaOptions& options, const HttpPostFn& http) {
  auto file_val = args.find("file");
  if (!file_val || !file_val->is_string() || file_val->string().empty()) {
    return MakeMcpTextError(id_raw, "file is required");
  }

  std::string body = "{\"file\":";
  base::json::AppendQuoted(file_val->string(), body);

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
  if (auto img = args.find("image"); img && img->is_string()) {
    body += ",\"image\":";
    base::json::AppendQuoted(img->string(), body);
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
  if (!job_id_val || !job_id_val->is_string() || job_id_val->string().empty()) {
    return MakeMcpTextError(id_raw, "id is required");
  }
  const std::string_view raw_job_id = job_id_val->string();
  if (raw_job_id.size() > 128) {
    return MakeMcpTextError(id_raw, "invalid video job id");
  }
  for (const char ch : raw_job_id) {
    const auto c = static_cast<unsigned char>(ch);
    const bool valid = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                       c == '_' || c == '-' || c == '.';
    if (!valid) {
      return MakeMcpTextError(id_raw, "invalid video job id");
    }
  }
  std::string job_id(raw_job_id);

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
      std::string b64 = base::Base64Encode(std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t*>(content_resp->second.data()),
          content_resp->second.size()));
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

// ASCII case-insensitive prefix test (strncasecmp over a sized view).
bool HasPrefixNoCase(std::string_view text, std::string_view prefix) {
  return text.size() >= prefix.size() &&
         std::ranges::equal(text.substr(0, prefix.size()), prefix, [](char a, char b) {
           return std::tolower(static_cast<unsigned char>(a)) ==
                  std::tolower(static_cast<unsigned char>(b));
         });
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
  std::string_view ep = options.endpoint;
  if (ep.starts_with("http://")) {
    ep.remove_prefix(7);
  } else if (ep.starts_with("https://")) {
    return std::unexpected("https endpoints are not supported by the local mcp transport");
  }
  std::string_view host_port = ep;
  std::string_view base_path;
  if (auto slash = ep.find('/'); slash != std::string_view::npos) {
    host_port = ep.substr(0, slash);
    base_path = ep.substr(slash);
    while (base_path.ends_with('/')) {
      base_path.remove_suffix(1);
    }
  }

  std::string host;
  std::string port = "80";
  if (host_port.starts_with('[')) {
    auto close_bracket = host_port.find(']');
    if (close_bracket == std::string_view::npos) {
      return std::unexpected("malformed ipv6 address in endpoint");
    }
    host = std::string(host_port.substr(1, close_bracket - 1));
    if (close_bracket + 1 < host_port.size() && host_port[close_bracket + 1] == ':') {
      port = std::string(host_port.substr(close_bracket + 2));
    }
  } else {
    auto colon = host_port.rfind(':');
    if (colon != std::string_view::npos) {
      host = std::string(host_port.substr(0, colon));
      port = std::string(host_port.substr(colon + 1));
    } else {
      host = std::string(host_port);
    }
  }

  std::string req_path;
  if (!base_path.empty()) {
    req_path.append(base_path);
  }
  if (!path.starts_with('/')) {
    req_path.push_back('/');
  }
  req_path.append(path);

  struct addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;

  struct addrinfo* res = nullptr;
  int gai = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
  if (gai != 0 || res == nullptr) {
    return std::unexpected(
        std::format("failed to resolve endpoint host {}: {}", host, ::gai_strerror(gai)));
  }

  int fd = -1;
  for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
    fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (fd < 0) continue;

    if (options.timeout_seconds > 0) {
      struct timeval tv{};
      tv.tv_sec = options.timeout_seconds;
      tv.tv_usec = 0;
      (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }

    if (::connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
      break;
    }
    ::close(fd);
    fd = -1;
  }
  ::freeaddrinfo(res);

  if (fd < 0) {
    return std::unexpected(std::format("failed to connect to {}:{}", host, port));
  }

  const std::string host_header = host.find(':') != std::string::npos
                                      ? std::format("[{}]:{}", host, port)
                                      : std::format("{}:{}", host, port);
  std::string req = std::format(
      "{} {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: llmp-mcp-media\r\nConnection: close\r\n", method,
      req_path, host_header);
  if (!content_type.empty()) {
    req.append(std::format("Content-Type: {}\r\n", content_type));
  }
  req.append(std::format("Content-Length: {}\r\n", body.size()));
  if (!options.api_key.empty()) {
    req.append(std::format("Authorization: Bearer {}\r\n", options.api_key));
  }
  req.append("\r\n");
  req.append(body);

  std::size_t total_sent = 0;
  while (total_sent < req.size()) {
    ssize_t n = platform::SendNoSignal(fd, req.data() + total_sent, req.size() - total_sent,
                                       /*wait=*/true);
    if (n < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(fd);
      return std::unexpected("socket send error: " +
                             std::error_code(err, std::generic_category()).message());
    }
    if (n == 0) {
      ::close(fd);
      return std::unexpected("socket send error: connection closed");
    }
    total_sent += static_cast<std::size_t>(n);
  }

  std::string raw;
  std::array<char, 8192> buf{};
  while (true) {
    ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(fd);
      return std::unexpected("socket recv error: " +
                             std::error_code(err, std::generic_category()).message());
    }
    if (n == 0) break;
    raw.append(buf.data(), static_cast<std::size_t>(n));
  }
  ::close(fd);

  auto head_end = raw.find("\r\n\r\n");
  std::size_t body_start = head_end != std::string::npos ? head_end + 4 : std::string::npos;
  if (head_end == std::string::npos) {
    head_end = raw.find("\n\n");
    if (head_end != std::string::npos) {
      body_start = head_end + 2;
    }
  }
  if (head_end == std::string::npos) {
    return std::unexpected("malformed HTTP response (no header terminator)");
  }

  std::string_view headers = std::string_view(raw).substr(0, head_end);
  std::string_view resp_body = std::string_view(raw).substr(body_start);

  auto first_line_end = headers.find("\r\n");
  if (first_line_end == std::string_view::npos) first_line_end = headers.find('\n');
  std::string_view first_line = headers.substr(0, first_line_end);
  auto space1 = first_line.find(' ');
  if (space1 == std::string_view::npos) {
    return std::unexpected("malformed status line in HTTP response");
  }
  std::string_view status_part = first_line.substr(space1 + 1);
  int status_code = 0;
  auto [p, ec] =
      std::from_chars(status_part.data(), status_part.data() + status_part.size(), status_code);
  if (ec != std::errc() || status_code < 100 || status_code > 599) {
    return std::unexpected("invalid status code in HTTP response");
  }

  bool is_chunked = false;
  for (std::size_t i = 0; i + 18 <= headers.size(); ++i) {
    if ((i == 0 && HasPrefixNoCase(headers, "transfer-encoding:")) ||
        (headers[i] == '\n' && i + 19 <= headers.size() &&
         HasPrefixNoCase(headers.substr(i + 1), "transfer-encoding:"))) {
      std::size_t val_start = i + (i == 0 ? 18 : 19);
      auto line_end = headers.find('\n', val_start);
      std::string_view val =
          headers.substr(val_start, line_end == std::string_view::npos ? std::string_view::npos
                                                                       : line_end - val_start);
      for (std::size_t j = 0; j + 7 <= val.size(); ++j) {
        if (HasPrefixNoCase(val.substr(j), "chunked")) {
          is_chunked = true;
          break;
        }
      }
      if (is_chunked) break;
    }
  }
  if (is_chunked) {
    auto decoded = DecodeChunkedBody(resp_body);
    if (!decoded) {
      return std::unexpected(decoded.error());
    }
    return std::pair<int, std::string>{status_code, std::move(*decoded)};
  }

  for (std::size_t i = 0; i + 15 < headers.size(); ++i) {
    if (HasPrefixNoCase(headers.substr(i), "\ncontent-length:") ||
        (i == 0 && HasPrefixNoCase(headers, "content-length:"))) {
      std::size_t val_start = i + (headers[i] == '\n' ? 16 : 15);
      auto line_end = headers.find('\n', val_start);
      std::size_t val_end = line_end == std::string_view::npos ? headers.size() : line_end;
      while (val_start < val_end && (headers[val_start] == ' ' || headers[val_start] == '\t')) {
        ++val_start;
      }
      while (val_end > val_start && (headers[val_end - 1] == '\r' || headers[val_end - 1] == ' ' ||
                                     headers[val_end - 1] == '\t')) {
        --val_end;
      }
      std::size_t length = 0;
      auto [ptr, err] =
          std::from_chars(headers.data() + val_start, headers.data() + val_end, length);
      if (err != std::errc() || ptr != headers.data() + val_end) {
        return std::unexpected("invalid Content-Length in HTTP response");
      }
      if (method != "HEAD" && status_code != 204 && status_code != 304) {
        if (resp_body.size() < length) {
          return std::unexpected(std::format(
              "truncated HTTP response body: received {} of {} bytes", resp_body.size(), length));
        }
        if (resp_body.size() > length) {
          resp_body = resp_body.substr(0, length);
        }
      }
      break;
    }
  }

  return std::pair<int, std::string>{status_code, std::string(resp_body)};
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

    base::json::Value args = params->member(0);  // placeholder
    if (auto a = params->find("arguments"); a && a->is_object()) {
      args = *a;
    } else {
      args = *params;  // empty fallback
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
