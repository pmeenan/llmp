// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "chat/audio.h"
#include "chat/media_decode.h"
#include "chat/media_intake.h"
#include "chat/pyjson.h"
#include "model/image_pipeline.h"
#include "runtime/api.h"
#include "tokenizer/unicode.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;
using detail::Bad;
using detail::ChargeParser;
using detail::Ignored;

std::string FormatSrtTimestamp(double seconds) {
  if (!std::isfinite(seconds) || seconds < 0 ||
      seconds > static_cast<double>(std::numeric_limits<int>::max()) * 3600)
    seconds = 0;
  const auto total_ms =
      std::max<std::int64_t>(static_cast<std::int64_t>(std::round(seconds * 1000.0)), 0);
  int ms = static_cast<int>(total_ms % 1000);
  std::int64_t total_s = total_ms / 1000;
  int s = static_cast<int>(total_s % 60);
  std::int64_t total_m = total_s / 60;
  int m = static_cast<int>(total_m % 60);
  int h = static_cast<int>(total_m / 60);
  return std::format("{:02d}:{:02d}:{:02d},{:03d}", h, m, s, ms);
}

std::string FormatVttTimestamp(double seconds) {
  if (!std::isfinite(seconds) || seconds < 0 ||
      seconds > static_cast<double>(std::numeric_limits<int>::max()) * 3600)
    seconds = 0;
  const auto total_ms =
      std::max<std::int64_t>(static_cast<std::int64_t>(std::round(seconds * 1000.0)), 0);
  int ms = static_cast<int>(total_ms % 1000);
  std::int64_t total_s = total_ms / 1000;
  int s = static_cast<int>(total_s % 60);
  std::int64_t total_m = total_s / 60;
  int m = static_cast<int>(total_m % 60);
  int h = static_cast<int>(total_m / 60);
  return std::format("{:02d}:{:02d}:{:02d}.{:03d}", h, m, s, ms);
}

// A base64 or data-URI media field's bytes, decoded once into what the
// request keeps (MediaAPI). They are charged to `charge` before decoding as
// exactly the bytes they decode to (an invalid payload's bound, which the
// decode then refuses), and only by memory (D-102). Only a header is read
// at parse: decoding the media itself is the consumer's work, whose peak is
// charged where it runs. `invalid` (at `param`) answers what is not
// base64 or a base64 data URI; remote URLs are refused.
std::expected<std::vector<std::uint8_t>, Error> DecodeMediaField(
    std::string_view value, RequestMemory* memory, MemoryCharge& charge, std::string_view what,
    std::string_view invalid, std::string_view param, std::string_view fallback_type) {
  // Base64 holds no comma: a payload that decodes is after the first one.
  const auto comma = value.find(',');
  const std::string_view payload =
      comma == std::string_view::npos ? value : value.substr(comma + 1);
  if (auto err = ChargeParser(memory, charge, base::Base64DecodedByteBound(payload), what)) {
    return std::unexpected(*err);
  }
  auto parsed = chat::ParseMediaSource(value, fallback_type, 0, false);
  if (!parsed || parsed->bytes.empty()) {
    return Bad(parsed ? std::string(invalid) : std::format("{}: {}", invalid, parsed.error()),
               std::string(param));
  }
  return std::move(parsed->bytes);
}
}  // namespace

std::expected<ImageGenerationRequest, Error> ParseImageGenerationRequest(
    std::string_view body, RequestMemory* memory, bool is_edit, std::uint32_t granule,
    std::uint32_t max_side, std::uint32_t max_pixels) {
  MemoryCharge req_charge;
  const std::uint64_t parse_bytes = json::ParseWorkingBytes(body);
  if (auto err = ChargeParser(memory, req_charge, parse_bytes, "the request body")) {
    return std::unexpected(*err);
  }

  const std::size_t bytes = std::min<std::size_t>(body.size(), config::kMaxBodyCeiling);
  const json::Limits limits{.max_bytes = static_cast<std::size_t>(config::kMaxBodyCeiling),
                            .max_depth = kMaxJsonDepth,
                            .max_values = bytes + 1,
                            .max_string_bytes = bytes + 1};
  auto document = json::Parse(body, limits);
  if (!document) {
    return Bad(std::format("the body is not valid JSON: {}", document.error().ToString()));
  }
  const json::Value root = document->root();
  if (!root.is_object()) {
    return Bad("the body must be a JSON object");
  }

  if (auto err =
          ChargeParser(memory, req_charge, sizeof(ImageGenerationRequest), "the parsed request")) {
    return std::unexpected(*err);
  }
  ImageGenerationRequest request;
  request.is_edit = is_edit;
  Ignored ignored(request.ignored);
  bool has_model = false;
  bool has_prompt = false;
  std::optional<json::Value> image_node;
  std::optional<json::Value> mask_node;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "model")) {
        return std::unexpected(*err);
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (key == "prompt") {
      if (!v.is_string() || v.string().empty()) {
        return Bad("prompt must be a non-empty string", "prompt");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "prompt")) {
        return std::unexpected(*err);
      }
      request.prompt = std::string(v.string());
      has_prompt = true;
    } else if (key == "negative_prompt") {
      if (v.is_string()) {
        if (auto err = ChargeParser(memory, req_charge, v.string().size(), "negative_prompt")) {
          return std::unexpected(*err);
        }
        request.negative_prompt = std::string(v.string());
      }
    } else if (key == "size") {
      if (!v.is_string()) {
        return Bad("size must be a string", "size");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "size")) {
        return std::unexpected(*err);
      }
      request.size = std::string(v.string());
    } else if (key == "n") {
      if (!v.is_integer()) {
        return Bad("n must be an integer", "n");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 16) {
        return Bad("n must be between 1 and 16", "n");
      }
      request.n = static_cast<std::uint32_t>(*val);
    } else if (key == "num_inference_steps" || key == "steps") {
      if (!v.is_integer()) {
        return Bad("num_inference_steps must be an integer", "num_inference_steps");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 200) {
        return Bad("num_inference_steps must be between 1 and 200", "num_inference_steps");
      }
      request.num_inference_steps = static_cast<std::uint32_t>(*val);
    } else if (key == "guidance_scale" || key == "true_cfg_scale" || key == "cfg_scale") {
      auto val = v.float64();
      if (!val || *val < 0.0) {
        return Bad("guidance_scale must be a non-negative number", "guidance_scale");
      }
      request.guidance_scale = static_cast<float>(*val);
      request.has_guidance_scale = true;
    } else if (key == "seed") {
      if (v.is_integer()) {
        if (auto val = v.uint64()) {
          request.seed = val;
        }
      }
    } else if (key == "response_format") {
      if (!v.is_string()) {
        return Bad("response_format must be a string", "response_format");
      }
      if (v.string() == "url" || v.string() == "png") {
        return Bad(std::format("{} response_format is not supported; use b64_json", v.string()),
                   "response_format", "unsupported_parameter");
      }
      if (v.string() != "b64_json") {
        return Bad("response_format must be 'b64_json'", "response_format");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "response_format")) {
        return std::unexpected(*err);
      }
      request.response_format = std::string(v.string());
    } else if (key == "background") {
      if (!v.is_string()) {
        return Bad("background must be a string", "background");
      }
      if (v.string() == "transparent") {
        return Bad("background 'transparent' is not supported; use 'auto' or 'opaque'",
                   "background", "unsupported_parameter");
      }
      if (v.string() != "auto" && v.string() != "opaque") {
        return Bad("background must be 'auto' or 'opaque'", "background");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "background")) {
        return std::unexpected(*err);
      }
      request.background = std::string(v.string());
    } else if (key == "image") {
      image_node = v;
    } else if (key == "mask") {
      mask_node = v;
    } else {
      if (auto err =
              ChargeParser(memory, req_charge, sizeof(std::string) + key.size(), "ignored field")) {
        return std::unexpected(*err);
      }
      ignored.Add("", key);
    }
  }

  if (!has_model) {
    const std::string_view fallback = DefaultModelScope::Current();
    if (!fallback.empty()) {
      request.model = std::string(fallback);
    } else {
      return Bad("model is required", "model");
    }
  }
  if (!has_prompt) {
    return Bad("prompt is required", "prompt");
  }

  model::ImageSizeLimits size_limits{.granule = granule,
                                     .max_side = max_side,
                                     .max_pixels = max_pixels,
                                     .default_width = 1024,
                                     .default_height = 1024};
  auto adjusted = model::ParseAndAdjustImageSize(request.size, size_limits);
  if (!adjusted) {
    return Bad(std::format("invalid size '{}': {}", request.size, adjusted.error()), "size");
  }
  request.adjusted_width = adjusted->width;
  request.adjusted_height = adjusted->height;
  request.size_adjusted = adjusted->adjusted;
  request.size_adjustment_log = adjusted->log_message;

  if (is_edit) {
    if (!image_node.has_value()) {
      return Bad("image is required for image edit", "image");
    }
    const auto process_image =
        [&](std::string_view b64_str) -> std::expected<std::vector<std::uint8_t>, Error> {
      auto decoded = DecodeMediaField(b64_str, memory, req_charge, "reference image",
                                      "image must be valid non-empty base64 or data-URI", "image",
                                      "image/png");
      if (!decoded) return std::unexpected(decoded.error());
      auto info = model::InspectImageHeader(*decoded, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid image: {}", info.error()), "image");
      }
      return decoded;
    };

    if (image_node->is_string()) {
      auto res = process_image(image_node->string());
      if (!res) return std::unexpected(res.error());
      request.reference_images.push_back(std::move(*res));
    } else if (image_node->is_array()) {
      if (image_node->size() == 0) {
        return Bad("image array must not be empty", "image");
      }
      for (std::size_t i = 0; i < image_node->size(); ++i) {
        auto item = image_node->at(i);
        if (!item.is_string()) {
          return Bad("image array element must be a string", "image");
        }
        auto res = process_image(item.string());
        if (!res) return std::unexpected(res.error());
        request.reference_images.push_back(std::move(*res));
      }
    } else {
      return Bad("image must be a string or array of strings", "image");
    }

    if (mask_node.has_value() && !mask_node->is_null()) {
      if (!mask_node->is_string()) {
        return Bad("mask must be a string", "mask");
      }
      auto decoded =
          DecodeMediaField(mask_node->string(), memory, req_charge, "mask image",
                           "mask must be valid non-empty base64 or data-URI", "mask", "image/png");
      if (!decoded) return std::unexpected(decoded.error());
      auto info = model::InspectImageHeader(*decoded, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid mask: {}", info.error()), "mask");
      }
      request.mask_image = std::move(*decoded);
    }
  }

  if (const std::uint64_t total_bytes = parse_bytes + RequestBytes(request);
      total_bytes > req_charge.bytes()) {
    if (auto err = ChargeParser(memory, req_charge, total_bytes - req_charge.bytes(),
                                "the parsed request")) {
      return std::unexpected(*err);
    }
  }
  return request;
}

std::expected<std::string, Error> EncodeImageAsBase64Png(std::span<const std::uint8_t> pixels,
                                                         std::uint32_t width, std::uint32_t height,
                                                         std::uint32_t channels) {
  auto encoded = model::EncodePng(pixels, channels, height, width);
  if (!encoded) {
    return std::unexpected(
        Error{.status = 500,
              .type = "server_error",
              .message = std::format("failed to encode PNG: {}", encoded.error()),
              .param = {},
              .code = "png_encode_failed"});
  }
  return Base64Encode(*encoded);
}

std::string FormatImageGenerationResponse(const ImageGenerationResult& result) {
  std::string out;
  out.reserve(256 + (result.b64_images.size() * 1024));
  out += "{\"created\":";
  out += std::to_string(result.created);
  out += ",\"data\":[";
  for (std::size_t i = 0; i < result.b64_images.size(); ++i) {
    if (i > 0) out += ",";
    out += "{\"b64_json\":";
    json::AppendQuoted(result.b64_images[i], out);
    out += "}";
  }
  out += "]}";
  return out;
}

std::expected<ImageGenerationRequest, Error> ParseSdWebUiRequest(
    std::string_view body, RequestMemory* memory, bool is_img2img, std::string_view default_model,
    std::uint32_t granule, std::uint32_t max_side, std::uint32_t max_pixels) {
  MemoryCharge req_charge;
  const std::uint64_t parse_bytes = json::ParseWorkingBytes(body);
  if (auto err = ChargeParser(memory, req_charge, parse_bytes, "the request body")) {
    return std::unexpected(*err);
  }

  const std::size_t bytes = std::min<std::size_t>(body.size(), config::kMaxBodyCeiling);
  const json::Limits limits{.max_bytes = static_cast<std::size_t>(config::kMaxBodyCeiling),
                            .max_depth = kMaxJsonDepth,
                            .max_values = bytes + 1,
                            .max_string_bytes = bytes + 1};
  auto document = json::Parse(body, limits);
  if (!document) {
    return Bad(std::format("the body is not valid JSON: {}", document.error().ToString()));
  }
  const json::Value root = document->root();
  if (!root.is_object()) {
    return Bad("the body must be a JSON object");
  }

  if (auto err =
          ChargeParser(memory, req_charge, sizeof(ImageGenerationRequest), "the parsed request")) {
    return std::unexpected(*err);
  }
  ImageGenerationRequest request;
  request.is_edit = is_img2img;
  Ignored ignored(request.ignored);

  std::uint32_t width = 1024;
  std::uint32_t height = 1024;
  std::int64_t batch_size = 1;
  std::int64_t n_iter = 1;
  bool has_prompt = false;
  std::optional<json::Value> init_images_node;
  std::optional<json::Value> mask_node;
  std::string override_checkpoint;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (key == "prompt") {
      if (!v.is_string() || v.string().empty()) {
        return Bad("prompt must be a non-empty string", "prompt");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "prompt")) {
        return std::unexpected(*err);
      }
      request.prompt = std::string(v.string());
      has_prompt = true;
    } else if (key == "negative_prompt") {
      if (v.is_string()) {
        if (auto err = ChargeParser(memory, req_charge, v.string().size(), "negative_prompt")) {
          return std::unexpected(*err);
        }
        request.negative_prompt = std::string(v.string());
      }
    } else if (key == "width") {
      if (!v.is_integer()) {
        return Bad("width must be an integer", "width");
      }
      auto val = v.int64();
      if (!val || *val <= 0 || std::cmp_greater(*val, UINT32_MAX)) {
        return Bad("width must be a positive integer", "width");
      }
      width = static_cast<std::uint32_t>(*val);
    } else if (key == "height") {
      if (!v.is_integer()) {
        return Bad("height must be an integer", "height");
      }
      auto val = v.int64();
      if (!val || *val <= 0 || std::cmp_greater(*val, UINT32_MAX)) {
        return Bad("height must be a positive integer", "height");
      }
      height = static_cast<std::uint32_t>(*val);
    } else if (key == "steps") {
      if (!v.is_integer()) {
        return Bad("steps must be an integer", "steps");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 200) {
        return Bad("steps must be between 1 and 200", "steps");
      }
      request.num_inference_steps = static_cast<std::uint32_t>(*val);
    } else if (key == "cfg_scale") {
      const auto val = v.is_number() ? v.float64() : std::nullopt;
      if (!val || !std::isfinite(*val) || *val < 0.0) {
        return Bad("cfg_scale must be a finite non-negative number", "cfg_scale");
      }
      request.guidance_scale = static_cast<float>(*val);
      request.has_guidance_scale = (*val == 1.0);
      if (*val != 1.0) {
        if (auto err =
                ChargeParser(memory, req_charge, sizeof(std::string) + key.size(), "ignored")) {
          return std::unexpected(*err);
        }
        ignored.Add("", "cfg_scale");
      }
    } else if (key == "seed") {
      if (v.is_integer()) {
        if (auto uval = v.uint64()) {
          request.seed = uval;
        } else if (auto ival = v.int64(); ival && *ival == -1) {
          request.seed = std::nullopt;
        }
      }
    } else if (key == "batch_size") {
      if (!v.is_integer()) {
        return Bad("batch_size must be an integer", "batch_size");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 16) {
        return Bad("batch_size must be between 1 and 16", "batch_size");
      }
      batch_size = *val;
    } else if (key == "n_iter") {
      if (!v.is_integer()) {
        return Bad("n_iter must be an integer", "n_iter");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 16) {
        return Bad("n_iter must be between 1 and 16", "n_iter");
      }
      n_iter = *val;
    } else if (key == "model") {
      if (v.is_string() && !v.string().empty()) {
        if (auto err = ChargeParser(memory, req_charge, v.string().size(), "model")) {
          return std::unexpected(*err);
        }
        request.model = std::string(v.string());
      }
    } else if (key == "override_settings") {
      if (v.is_object()) {
        for (std::size_t j = 0; j < v.size(); ++j) {
          if (v.key(j) == "sd_model_checkpoint") {
            const json::Value val = v.member(j);
            if (val.is_string() && !val.string().empty()) {
              if (auto err = ChargeParser(memory, req_charge, val.string().size(),
                                          "sd_model_checkpoint")) {
                return std::unexpected(*err);
              }
              override_checkpoint = std::string(val.string());
            }
          }
        }
      }
    } else if (key == "init_images") {
      init_images_node = v;
    } else if (key == "mask") {
      mask_node = v;
    } else if (key == "denoising_strength") {
      auto val = v.float64();
      if (val) {
        if (*val < 0.0 || *val > 1.0) {
          return Bad("denoising_strength must be between 0.0 and 1.0", "denoising_strength");
        }
        request.denoising_strength = static_cast<float>(*val);
        if (*val != 1.0) {
          if (auto err =
                  ChargeParser(memory, req_charge, sizeof(std::string) + key.size(), "ignored")) {
            return std::unexpected(*err);
          }
          ignored.Add("", "denoising_strength");
        }
      }
    } else {
      if (auto err =
              ChargeParser(memory, req_charge, sizeof(std::string) + key.size(), "ignored field")) {
        return std::unexpected(*err);
      }
      ignored.Add("", key);
    }
  }

  if (!has_prompt) {
    return Bad("prompt is required", "prompt");
  }

  if (request.model.empty()) {
    if (!override_checkpoint.empty()) {
      request.model = override_checkpoint;
    } else if (!default_model.empty()) {
      if (auto err = ChargeParser(memory, req_charge, default_model.size(), "model")) {
        return std::unexpected(*err);
      }
      request.model = std::string(default_model);
    }
  }
  if (request.model.empty()) {
    return Bad("model is required", "model");
  }

  if (batch_size * n_iter > 16) {
    return Bad("batch_size * n_iter must be at most 16", "batch_size");
  }
  request.n = static_cast<std::uint32_t>(batch_size * n_iter);

  const std::string size_str = std::format("{}x{}", width, height);
  model::ImageSizeLimits size_limits{.granule = granule,
                                     .max_side = max_side,
                                     .max_pixels = max_pixels,
                                     .default_width = 1024,
                                     .default_height = 1024};
  auto adjusted = model::ParseAndAdjustImageSize(size_str, size_limits);
  if (!adjusted) {
    return Bad(std::format("invalid size '{}': {}", size_str, adjusted.error()), "size");
  }
  request.size = size_str;
  request.adjusted_width = adjusted->width;
  request.adjusted_height = adjusted->height;
  request.size_adjusted = adjusted->adjusted;
  request.size_adjustment_log = adjusted->log_message;

  if (is_img2img) {
    if (!init_images_node.has_value() || !init_images_node->is_array() ||
        init_images_node->size() == 0) {
      return Bad("init_images must be a non-empty array", "init_images");
    }
    const auto process_image =
        [&](std::string_view b64_str) -> std::expected<std::vector<std::uint8_t>, Error> {
      auto decoded = DecodeMediaField(b64_str, memory, req_charge, "init_images",
                                      "invalid image media source", "init_images", "image/png");
      if (!decoded) return std::unexpected(decoded.error());
      auto info = model::InspectImageHeader(*decoded, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid image header: {}", info.error()), "init_images");
      }
      return decoded;
    };

    for (std::size_t i = 0; i < init_images_node->size(); ++i) {
      auto item = init_images_node->at(i);
      if (!item.is_string() || item.string().empty()) {
        return Bad("init_images element must be a non-empty string", "init_images");
      }
      auto res = process_image(item.string());
      if (!res) return std::unexpected(res.error());
      request.reference_images.push_back(std::move(*res));
    }

    if (mask_node.has_value() && !mask_node->is_null()) {
      if (!mask_node->is_string() || mask_node->string().empty()) {
        return Bad("mask must be a non-empty string", "mask");
      }
      auto decoded = DecodeMediaField(mask_node->string(), memory, req_charge, "mask image",
                                      "invalid mask media source", "mask", "image/png");
      if (!decoded) return std::unexpected(decoded.error());
      auto info = model::InspectImageHeader(*decoded, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid mask header: {}", info.error()), "mask");
      }
      request.mask_image = std::move(*decoded);
    }
  }

  if (const std::uint64_t total_bytes = parse_bytes + RequestBytes(request);
      total_bytes > req_charge.bytes()) {
    if (auto err = ChargeParser(memory, req_charge, total_bytes - req_charge.bytes(),
                                "the parsed request")) {
      return std::unexpected(*err);
    }
  }
  return request;
}

std::string FormatSdWebUiResponse(const ImageGenerationRequest& req,
                                  const ImageGenerationResult& res) {
  std::string params = "{\"prompt\":";
  json::AppendQuoted(req.prompt, params);
  params += ",\"negative_prompt\":";
  if (req.negative_prompt) {
    json::AppendQuoted(*req.negative_prompt, params);
  } else {
    params += "\"\"";
  }
  const auto actual_seed = res.seed ? res.seed : req.seed;
  // Z-Image / FLUX pipelines run at fixed guidance scale 1.0; report the
  // effective scale rather than echoing an unapplied cfg_scale.
  constexpr float kEffectiveCfgScale = 1.0f;
  params += std::format(
      R"(,"width":{},"height":{},"steps":{},"cfg_scale":{:.1f},"seed":{},"batch_size":{})",
      res.width != 0 ? res.width : req.adjusted_width,
      res.height != 0 ? res.height : req.adjusted_height, req.num_inference_steps,
      kEffectiveCfgScale, actual_seed ? std::to_string(*actual_seed) : std::string("-1"), req.n);
  if (res.seeds.size() > 1) {
    params += ",\"all_seeds\":[";
    for (std::size_t i = 0; i < res.seeds.size(); ++i) {
      if (i > 0) params += ",";
      params += std::to_string(res.seeds[i]);
    }
    params += "]";
  }
  if (!req.ignored.empty()) {
    params += ",\"ignored\":[";
    for (std::size_t i = 0; i < req.ignored.size(); ++i) {
      if (i > 0) params += ",";
      json::AppendQuoted(req.ignored[i], params);
    }
    params += "]";
  }
  params += "}";

  std::string out = "{\"images\":[";
  for (std::size_t i = 0; i < res.b64_images.size(); ++i) {
    if (i > 0) out += ",";
    json::AppendQuoted(res.b64_images[i], out);
  }
  out += "],\"parameters\":";
  out += params;
  out += ",\"info\":";
  json::AppendQuoted(params, out);
  out += "}";
  return out;
}

std::string FormatSdModelsJson(std::span<const ModelInfo> models) {
  std::vector<const ModelInfo*> image_models;
  for (const auto& m : models) {
    if (m.image) {
      image_models.push_back(&m);
    }
  }
  if (image_models.empty()) {
    for (const auto& m : models) {
      if (!m.chat && !m.audio && !m.speech && !m.transcription && !m.video) {
        image_models.push_back(&m);
      }
    }
  }
  if (image_models.empty()) {
    for (const auto& m : models) {
      image_models.push_back(&m);
    }
  }
  std::string out = "[";
  for (std::size_t i = 0; i < image_models.size(); ++i) {
    if (i != 0) out += ',';
    const auto& m = *image_models[i];
    out += "{\"title\":";
    json::AppendQuoted(m.name, out);
    out += ",\"model_name\":";
    json::AppendQuoted(m.name, out);
    out += R"(,"hash":null,"sha256":null,"filename":)";
    json::AppendQuoted(m.name, out);
    out += ",\"config\":null}";
  }
  out += ']';
  return out;
}

std::expected<std::optional<std::string>, Error> ParseSdOptionsRequest(
    std::string_view body, std::span<const ModelInfo> models, RequestMemory* memory) {
  MemoryCharge req_charge;
  const std::uint64_t parse_bytes = json::ParseWorkingBytes(body);
  if (auto err = ChargeParser(memory, req_charge, parse_bytes, "the request body")) {
    return std::unexpected(*err);
  }
  const std::size_t bytes = std::min<std::size_t>(body.size(), config::kMaxBodyCeiling);
  const json::Limits limits{.max_bytes = static_cast<std::size_t>(config::kMaxBodyCeiling),
                            .max_depth = kMaxJsonDepth,
                            .max_values = bytes + 1,
                            .max_string_bytes = bytes + 1};
  auto document = json::Parse(body, limits);
  if (!document) {
    return Bad(std::format("the body is not valid JSON: {}", document.error().ToString()));
  }
  const json::Value root = document->root();
  if (!root.is_object()) {
    return Bad("the body must be a JSON object");
  }
  auto ckpt = root.find("sd_model_checkpoint");
  if (!ckpt || ckpt->is_null()) {
    return std::optional<std::string>{};
  }
  if (!ckpt->is_string() || ckpt->string().empty()) {
    return Bad("sd_model_checkpoint must be a non-empty string", "sd_model_checkpoint");
  }
  const std::string_view requested = ckpt->string();
  for (const auto& m : models) {
    if (!m.image && (m.chat || m.audio || m.speech || m.transcription || m.video)) {
      continue;
    }
    if (m.name == requested || (requested.size() > m.name.size() && requested.starts_with(m.name) &&
                                requested[m.name.size()] == ' ')) {
      return std::optional<std::string>(m.name);
    }
  }
  return std::unexpected(
      Error{.status = 404,
            .type = "invalid_request_error",
            .message = std::format("unknown image model checkpoint '{}'", requested),
            .param = "sd_model_checkpoint",
            .code = "model_not_found"});
}

std::string FormatSdOptionsJson(std::string_view current_checkpoint) {
  std::string out = "{\"sd_model_checkpoint\":";
  json::AppendQuoted(current_checkpoint, out);
  out += "}";
  return out;
}

std::expected<AudioSpeechRequest, Error> ParseAudioSpeechRequest(std::string_view body,
                                                                 RequestMemory* memory) {
  MemoryCharge req_charge;
  const std::uint64_t parse_bytes = json::ParseWorkingBytes(body);
  if (auto err = ChargeParser(memory, req_charge, parse_bytes, "the request body")) {
    return std::unexpected(*err);
  }

  const std::size_t bytes = std::min<std::size_t>(body.size(), config::kMaxBodyCeiling);
  const json::Limits limits{.max_bytes = static_cast<std::size_t>(config::kMaxBodyCeiling),
                            .max_depth = kMaxJsonDepth,
                            .max_values = bytes + 1,
                            .max_string_bytes = bytes + 1};
  auto document = json::Parse(body, limits);
  if (!document) {
    return Bad(std::format("the body is not valid JSON: {}", document.error().ToString()));
  }
  const json::Value root = document->root();
  if (!root.is_object()) {
    return Bad("the body must be a JSON object");
  }

  AudioSpeechRequest request;
  Ignored ignored(request.ignored);
  bool has_model = false;
  bool has_input = false;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "model")) {
        return std::unexpected(*err);
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (key == "input") {
      if (!v.is_string() || v.string().empty()) {
        return Bad("input must be a non-empty string", "input");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "input")) {
        return std::unexpected(*err);
      }
      request.input = std::string(v.string());
      has_input = true;
    } else if (key == "voice") {
      if (!v.is_string() || v.string().empty()) {
        return Bad("voice must be a non-empty string", "voice");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "voice")) {
        return std::unexpected(*err);
      }
      request.voice = std::string(v.string());
    } else if (key == "instructions") {
      if (v.is_string()) {
        if (auto err = ChargeParser(memory, req_charge, v.string().size(), "instructions")) {
          return std::unexpected(*err);
        }
        request.instructions = std::string(v.string());
      }
    } else if (key == "reference_audio") {
      if (!v.is_null() && !v.is_string()) {
        return Bad("reference_audio must be a base64 string", "reference_audio");
      }
      if (v.is_string() && !v.string().empty()) {
        // Its samples are the cloning encoders' to decode (P6a).
        auto decoded = DecodeMediaField(v.string(), memory, req_charge, "reference audio",
                                        "reference_audio must be valid base64 or data-URI",
                                        "reference_audio", "audio/wav");
        if (!decoded) return std::unexpected(decoded.error());
        auto info = base::InspectWavHeader(*decoded, std::numeric_limits<std::size_t>::max(), 0.0);
        if (!info) {
          return Bad(std::format("invalid reference_audio: {}", info.error()), "reference_audio");
        }
        request.reference_audio = std::move(*decoded);
      }
    } else if (key == "reference_text") {
      if (v.is_null()) continue;
      if (!v.is_string()) {
        return Bad("reference_text must be a string", "reference_text");
      }
      if (!v.string().empty()) {
        if (auto err = ChargeParser(memory, req_charge, v.string().size(), "reference_text")) {
          return std::unexpected(*err);
        }
        request.reference_text = std::string(v.string());
      }
    } else if (key == "response_format") {
      if (!v.is_string()) {
        return Bad("response_format must be a string", "response_format");
      }
      if (SpeechMime(v.string()).empty()) {
        return Bad("unsupported speech response_format for this build", "response_format");
      }
      request.response_format = std::string(v.string());
    } else if (key == "speed") {
      if (v.is_null()) continue;
      auto val = v.float64();
      if (!v.is_number() || !val || !std::isfinite(*val) || *val < 0.25 || *val > 4.0) {
        return Bad("speed must be between 0.25 and 4.0", "speed");
      }
      request.speed = static_cast<float>(*val);
    } else if (key == "stream") {
      if (v.is_null()) continue;
      if (!v.is_bool()) return Bad("stream must be a boolean", "stream");
      request.stream = v.boolean();
    } else if (key == "stream_format") {
      if (v.is_null()) continue;
      if (!v.is_string() || v.string() != "audio")
        return Bad("only audio streaming is supported", "stream_format", "unsupported_parameter");
    } else if (key == "language") {
      if (v.is_null()) continue;
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("language must be a string of 1 to {} bytes", kMaxModelBytes),
                   "language");
      }
      request.language = std::string(v.string());
    } else if (key == "seed") {
      if (v.is_null()) continue;
      auto val = v.uint64();
      if (!val) {
        return Bad("seed must be a non-negative integer", "seed");
      }
      request.seed = val;
    } else if (key == "temperature" || key == "top_p" || key == "repetition_penalty") {
      if (v.is_null()) continue;
      auto val = v.float64();
      const bool in_range = [&] {
        if (!val || !std::isfinite(*val)) return false;
        if (key == "temperature") return *val >= 0.0 && *val <= 2.0;
        if (key == "top_p") return *val > 0.0 && *val <= 1.0;
        return *val > 0.0 && *val <= 10.0;
      }();
      if (!in_range) {
        return Bad(std::format("{} is out of range (temperature [0, 2], top_p (0, 1], "
                               "repetition_penalty (0, 10])",
                               key),
                   std::string(key));
      }
      auto& target = [&]() -> std::optional<float>& {
        if (key == "temperature") return request.temperature;
        if (key == "top_p") return request.top_p;
        return request.repetition_penalty;
      }();
      target = static_cast<float>(*val);
    } else if (key == "top_k") {
      if (v.is_null()) continue;
      auto val = v.int64();
      if (!val || *val < 0 || std::cmp_greater(*val, std::numeric_limits<std::uint32_t>::max())) {
        return Bad("top_k must be a non-negative integer", "top_k");
      }
      request.top_k = static_cast<std::uint32_t>(*val);
    } else {
      ignored.Add("", key);
    }
  }

  if (!has_model) {
    const std::string_view fallback = DefaultModelScope::Current();
    if (!fallback.empty()) {
      request.model = std::string(fallback);
    } else {
      return Bad("model is required", "model");
    }
  }
  if (!has_input) {
    return Bad("input is required", "input");
  }
  if (request.reference_text && !request.reference_audio) {
    return Bad("reference_text needs reference_audio", "reference_text");
  }
  if (const std::uint64_t total_bytes = parse_bytes + RequestBytes(request);
      total_bytes > req_charge.bytes()) {
    if (auto err = ChargeParser(memory, req_charge, total_bytes - req_charge.bytes(),
                                "the parsed request")) {
      return std::unexpected(*err);
    }
  }
  return request;
}

std::expected<std::vector<float>, Error> StretchSpeech(std::span<const float> samples,
                                                       std::uint32_t rate, float speed,
                                                       const std::function<bool()>& live) {
  if (samples.empty()) return std::vector<float>{};
  if (!rate || !std::isfinite(speed) || speed < 0.25F || speed > 4.F ||
      !std::ranges::all_of(samples, [](float x) { return std::isfinite(x); }))
    return std::unexpected(Error{.status = 500,
                                 .type = "server_error",
                                 .message = "invalid speech waveform",
                                 .param = {},
                                 .code = "invalid_audio"});
  const auto cancelled = [] {
    return std::unexpected(Error{.status = 499,
                                 .type = "cancelled",
                                 .message = "speech cancelled during stretching",
                                 .param = {},
                                 .code = "cancelled"});
  };
  const auto count = std::max<std::size_t>(
      1, static_cast<std::size_t>(std::llround(static_cast<double>(samples.size()) / speed)));
  std::vector<float> output(count);
  // A clip shorter than a grain has no alignment search. Interpolate
  // between its endpoints so that the final partial grain is preserved.
  if (samples.size() < std::max<std::size_t>(2, rate * 30ULL / 1000)) {
    if (live && !live()) return cancelled();
    for (std::size_t i = 0; i < count; ++i) {
      const double x = static_cast<double>(i) * static_cast<double>(samples.size() - 1) /
                       static_cast<double>(std::max<std::size_t>(1, count - 1));
      const auto j = static_cast<std::size_t>(x);
      output[i] = std::lerp(samples[j], samples[std::min(j + 1, samples.size() - 1)],
                            static_cast<float>(x - static_cast<double>(j)));
    }
    return output;
  }
  // Two 15 ms halves per grain. Search near the absolute analysis position
  // (never accumulate alignment drift), matching the already copied tail.
  const std::size_t hop =
      std::max<std::size_t>(1, std::min<std::size_t>(samples.size() / 2, rate * 15ULL / 1000));
  const auto last = samples.size() > 2 * hop ? samples.size() - (2 * hop) : 0;
  for (std::size_t pos = 0; pos < count; pos += hop) {
    if (live && !live()) return cancelled();
    const auto target = std::min(last, static_cast<std::size_t>(static_cast<double>(pos) * speed));
    auto best = target;
    if (pos && last) {
      double score = std::numeric_limits<double>::infinity();
      const auto radius = hop / 2;
      for (auto j = target > radius ? target - radius : 0; j <= std::min(last, target + radius);
           ++j) {
        double error = 0;
        for (std::size_t k = 0; k < std::min(hop, count - pos); k += 4) {
          const double d = samples[j + k] - output[pos + k];
          error += d * d;
        }
        if (error < score) {
          best = j;
          score = error;
        }
      }
    }
    for (std::size_t k = 0; k < std::min(2 * hop, count - pos); ++k) {
      const float mix = pos && k < hop ? static_cast<float>(k) / static_cast<float>(hop) : 1.F;
      output[pos + k] =
          std::lerp(output[pos + k], samples[std::min(best + k, samples.size() - 1)], mix);
    }
  }
  return output;
}

namespace {
bool SpeechAbbreviation(std::string_view prefix) {
  const auto start =
      prefix.find_last_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.");
  const auto word = prefix.substr(start == std::string_view::npos ? 0 : start + 1);
  if (word.empty()) return false;
  if (word.size() == 1 || word.find_first_not_of("0123456789") == std::string_view::npos)
    return true;
  for (std::string_view abbreviation :
       {"dr", "mr", "mrs", "ms", "prof", "st", "vs", "e.g", "i.e", "a.m", "p.m"}) {
    if (std::ranges::equal(word, abbreviation, [](char a, char b) {
          return (a >= 'A' && a <= 'Z' ? a + ('a' - 'A') : a) == b;
        }))
      return true;
  }
  return false;
}
}  // namespace

void AudioSpeechRequest::NextSentence() {
  if (!stream ||
      (response_format != "pcm" && response_format != "mp3" && response_format != "aac" &&
       response_format != "opus" && response_format != "ogg"))
    return;
  constexpr std::string_view spaces = " \t\r\n";
  const std::string_view text(input);
  if (MoreSpeech()) sentence_begin = text.find_first_not_of(spaces, sentence_end);
  sentence_end = text.size();
  const auto first = text.find_first_not_of(spaces, sentence_begin);
  if (first == std::string_view::npos) return;
  // Defer committing a boundary until both sides have speech. Symbols
  // between boundaries travel with the next sentence, trailing ones with
  // the last. Never drop bytes from a punctuation-only input.
  bool spoken = false;
  std::size_t boundary = std::string_view::npos;
  constexpr std::u32string_view wide = U"。！？…";
  constexpr std::u32string_view stops = U".!?。！？…";
  constexpr std::u32string_view closing = U"」』）”’\"')]";
  for (auto i = first; i < text.size();) {
    std::size_t length = 0;
    const auto cp = chat::DecodeUtf8At(text, i, length);
    const auto at = i;
    i += length;
    if (tokenizer::unicode::IsLetter(cp) || tokenizer::unicode::IsNumber(cp)) {
      if (boundary != std::string_view::npos) {
        sentence_end = boundary;
        // Choose once for the whole utterance, even across driver requeues.
        if (!seed) seed = std::random_device{}();
        return;
      }
      spoken = true;
    }
    if (!spoken || boundary != std::string_view::npos) continue;
    if (cp == '\n') {
      const auto next = text.find_first_not_of(" \t\r", i);
      if (next < text.size() && text[next] == '\n')
        boundary = text.find_last_not_of(spaces, at) + 1;
      continue;
    }
    if (!stops.contains(cp)) continue;
    bool unspaced = wide.contains(cp);
    while (i < text.size()) {
      const auto next = chat::DecodeUtf8At(text, i, length);
      if (!stops.contains(next) && !closing.contains(next)) break;
      unspaced |= wide.contains(next);
      i += length;
    }
    if (!unspaced && i < text.size() && !spaces.contains(text[i])) continue;
    if (cp == '.' && i == at + 1 && SpeechAbbreviation(text.substr(first, at - first))) continue;
    boundary = i;
  }
}

std::string_view SpeechFormatsJson() {
  return chat::media::Available() ? R"(["pcm","wav","mp3","flac","opus","ogg","aac","m4a"])"
                                  : R"(["pcm","wav"])";
}

std::string_view SpeechMime(std::string_view format) {
  if (format == "pcm") return "audio/pcm";
  if (format == "wav") return "audio/wav";
  if (chat::media::Available()) {
    if (format == "mp3") return "audio/mpeg";
    if (format == "flac") return "audio/flac";
    if (format == "ogg" || format == "opus") return "audio/ogg";
    if (format == "aac") return "audio/aac";
    if (format == "m4a") return "audio/mp4";
  }
  return {};
}

std::expected<std::vector<std::uint8_t>, Error> EncodeAudioSpeechWav(
    std::span<const float> samples_24khz, std::uint32_t sample_rate) {
  auto encoded = base::EncodeWavPcm16(samples_24khz, sample_rate, 1);
  if (!encoded) {
    return std::unexpected(
        Error{.status = 500,
              .type = "server_error",
              .message = std::format("failed to encode WAV: {}", encoded.error()),
              .param = {},
              .code = "wav_encode_failed"});
  }
  return *encoded;
}

ChatRequest TranscriptionChat(const AudioTranscriptionRequest& request) {
  ChatRequest chat;
  chat.model = request.model;
  chat.tier = request.tier;
  // OpenAI's transcription temperature defaults to 0 (greedy).
  chat.temperature = request.temperature;
  chat.sent = ChatRequest::kSentTemperature;
  chat.enable_thinking = false;
  chat.transcribe = !request.translate;
  chat.principal_scope = request.principal_scope;
  std::vector<chat::MessagePart> parts;
  // The client's prompt (a vocabulary or style hint) as its own text,
  // before the clip; no phrasing of ours around it.
  if (request.prompt && !request.prompt->empty())
    parts.emplace_back(chat::TextPart{.text = *request.prompt});
  auto container = request.audio ? chat::media::SniffAudio(*request.audio) : std::string_view{};
  if (container.empty()) container = "wav";
  parts.emplace_back(chat::AudioPart{
      .media_type = container == "mp3" ? "audio/mpeg" : std::format("audio/{}", container),
      .source = {},
      .format = std::string(container),
      .bytes = request.audio});
  if (request.translate)
    parts.emplace_back(
        chat::TextPart{.text = "Translate the speech into English. Return only the translation."});
  chat.messages.push_back(
      {.role = Role::kUser, .content = chat::Content(std::move(parts)), .reasoning = {}});
  return chat;
}

std::string TranscriptText(std::string_view completion) {
  const auto first = completion.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  const auto last = completion.find_last_not_of(" \t\r\n");
  return std::string(completion.substr(first, last - first + 1));
}

std::pair<std::string, std::string> FormatAudioTranscriptionResponse(
    const AudioTranscriptionRequest& req, const AudioTranscriptionResult& res) {
  if (req.response_format == "text") {
    std::string text = res.text;
    if (!text.empty() && !text.ends_with('\n')) {
      text += '\n';
    }
    return {"text/plain", text};
  }
  if (req.response_format == "srt") {
    std::string srt;
    std::size_t cue = 0;
    for (const auto& seg : res.segments) {
      auto text = TranscriptText(seg.text);
      if (text.empty()) continue;
      srt += std::format("{}\n{} --> {}\n{}\n\n", ++cue, FormatSrtTimestamp(seg.start),
                         FormatSrtTimestamp(seg.end), text);
    }
    if (!cue && !TranscriptText(res.text).empty()) {
      const double duration = res.duration > 0.0 ? res.duration : req.duration_seconds;
      srt = std::format("1\n00:00:00,000 --> {}\n{}\n\n", FormatSrtTimestamp(duration), res.text);
    }
    return {"text/plain", srt};
  }
  if (req.response_format == "vtt") {
    std::string vtt = "WEBVTT\n\n";
    for (const auto& seg : res.segments) {
      auto text = TranscriptText(seg.text);
      if (text.empty()) continue;
      vtt += std::format("{} --> {}\n{}\n\n", FormatVttTimestamp(seg.start),
                         FormatVttTimestamp(seg.end), text);
    }
    if (vtt == "WEBVTT\n\n" && !TranscriptText(res.text).empty()) {
      const double duration = res.duration > 0.0 ? res.duration : req.duration_seconds;
      vtt += std::format("00:00:00.000 --> {}\n{}\n\n", FormatVttTimestamp(duration), res.text);
    }
    return {"text/vtt", vtt};
  }
  if (req.response_format == "verbose_json") {
    std::string body = req.translate ? R"({"task":"translate","language":)"
                                     : R"({"task":"transcribe","language":)";
    if (res.language.empty()) {
      body += "null";
    } else {
      json::AppendQuoted(res.language, body);
    }
    const double duration = res.duration > 0.0 ? res.duration : req.duration_seconds;
    body += std::format(R"(,"duration":{},"text":)", duration);
    json::AppendQuoted(res.text, body);
    if (req.segment_times || !req.word_times) {
      body += R"(,"segments":[)";
      for (std::size_t i = 0; i < res.segments.size(); ++i) {
        if (i != 0) body += ',';
        const auto& seg = res.segments[i];
        body += std::format(R"({{"id":{},"start":{},"end":{},"text":)", seg.id, seg.start, seg.end);
        json::AppendQuoted(seg.text, body);
        body += R"(,"tokens":[)";
        for (std::size_t j = 0; j < seg.tokens.size(); ++j) {
          if (j) body += ',';
          body += std::to_string(seg.tokens[j]);
        }
        body += std::format(R"(],"temperature":{}}})", seg.temperature);
      }
      body += "]";
    }
    if (req.word_times) {
      body += R"(,"words":[)";
      for (std::size_t i = 0; i < res.words.size(); ++i) {
        const auto& w = res.words[i];
        if (i) body += ',';
        body += R"({"word":)";
        json::AppendQuoted(w.word, body);
        body += std::format(R"(,"start":{},"end":{}}})", w.start, w.end);
      }
      body += ']';
    }
    if (!res.llmp.empty()) body += ",\"llmp\":{" + res.llmp + "}";
    body += "}";
    return {"application/json", body};
  }
  // Default: "json"
  std::string body = "{\"text\":";
  json::AppendQuoted(res.text, body);
  if (!res.llmp.empty()) body += ",\"llmp\":{" + res.llmp + "}";
  body += "}";
  return {"application/json", body};
}

std::expected<AudioTranscriptionRequest, Error> ParseAudioTranscriptionRequest(
    std::string_view body, RequestMemory* memory, std::string_view content_type,
    const std::function<bool()>* cancelled) {
  MemoryCharge req_charge;
  if (auto err = ChargeParser(memory, req_charge, sizeof(AudioTranscriptionRequest),
                              "the parsed request")) {
    return std::unexpected(*err);
  }
  std::string model;
  std::vector<std::uint8_t> audio_bytes;
  std::optional<std::string> language;
  std::optional<std::string> prompt;
  std::string response_format = "json";
  double temperature = 0.0;
  bool stream = false;
  bool words = false;
  bool segments = false;
  auto granularity = [&](std::string_view value) {
    if (value == "word")
      words = true;
    else if (value == "segment")
      segments = true;
    else
      return false;
    return true;
  };
  std::vector<std::string> ignored_fields;

  const auto trim = [](std::string_view s) -> std::string_view {
    while (!s.empty() &&
           (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
      s.remove_prefix(1);
    }
    while (!s.empty() &&
           (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
      s.remove_suffix(1);
    }
    return s;
  };

  const auto first_semi = content_type.find(';');
  const std::string_view raw_media_type = trim(
      first_semi == std::string_view::npos ? content_type : content_type.substr(0, first_semi));
  std::string media_type;
  media_type.reserve(raw_media_type.size());
  for (const char c : raw_media_type) {
    media_type.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
  }

  if (media_type == "multipart/form-data") {
    std::string boundary_storage;
    std::string_view boundary;
    if (first_semi != std::string_view::npos) {
      std::size_t pos = first_semi + 1;
      while (pos < content_type.size()) {
        while (pos < content_type.size() &&
               (content_type[pos] == ' ' || content_type[pos] == '\t' ||
                content_type[pos] == '\r' || content_type[pos] == '\n' ||
                content_type[pos] == ';')) {
          ++pos;
        }
        if (pos >= content_type.size()) break;
        const std::size_t key_start = pos;
        while (pos < content_type.size() && content_type[pos] != '=' && content_type[pos] != ';') {
          ++pos;
        }
        const std::string_view pkey = trim(content_type.substr(key_start, pos - key_start));
        if (pos >= content_type.size() || content_type[pos] != '=') {
          if (pos < content_type.size()) ++pos;
          continue;
        }
        ++pos;  // skip '='
        while (pos < content_type.size() &&
               (content_type[pos] == ' ' || content_type[pos] == '\t' ||
                content_type[pos] == '\r' || content_type[pos] == '\n')) {
          ++pos;
        }
        constexpr std::string_view kBoundary = "boundary";
        bool match = (pkey.size() == kBoundary.size());
        for (std::size_t i = 0; match && i < kBoundary.size(); ++i) {
          const char c = pkey[i];
          const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
          if (lower != kBoundary[i]) {
            match = false;
          }
        }
        if (pos < content_type.size() && content_type[pos] == '"') {
          ++pos;  // skip opening '"'
          std::string unquoted;
          bool closed = false;
          while (pos < content_type.size()) {
            if (content_type[pos] == '\\' && pos + 1 < content_type.size()) {
              unquoted.push_back(content_type[pos + 1]);
              pos += 2;
              continue;
            }
            if (content_type[pos] == '"') {
              closed = true;
              ++pos;
              break;
            }
            unquoted.push_back(content_type[pos]);
            ++pos;
          }
          if (!closed) {
            return Bad(match ? "unterminated quoted boundary in multipart/form-data"
                             : "unterminated quoted parameter in multipart/form-data",
                       "content-type");
          }
          if (match) {
            boundary_storage = std::move(unquoted);
            boundary = boundary_storage;
            break;
          }
          const auto next_semi = content_type.find(';', pos);
          if (next_semi == std::string_view::npos) break;
          pos = next_semi + 1;
        } else {
          const std::size_t val_start = pos;
          const auto next_semi = content_type.find(';', pos);
          const std::size_t val_end =
              next_semi == std::string_view::npos ? content_type.size() : next_semi;
          const std::string_view val = trim(content_type.substr(val_start, val_end - val_start));
          if (match) {
            boundary = val;
            break;
          }
          if (next_semi == std::string_view::npos) break;
          pos = next_semi + 1;
        }
      }
    }
    if (boundary.empty()) {
      return Bad("missing boundary in multipart/form-data", "content-type");
    }

    const auto extract_disposition_name = [&](std::string_view headers) -> std::string {
      std::size_t line_start = 0;
      while (line_start < headers.size()) {
        std::size_t line_end = headers.find('\n', line_start);
        std::string_view line = line_end == std::string_view::npos
                                    ? headers.substr(line_start)
                                    : headers.substr(line_start, line_end - line_start);
        line_start = line_end == std::string_view::npos ? headers.size() : line_end + 1;
        line = trim(line);
        constexpr std::string_view kPrefix = "content-disposition:";
        if (line.size() < kPrefix.size()) continue;
        bool match = true;
        for (std::size_t i = 0; i < kPrefix.size(); ++i) {
          const char c = line[i];
          const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
          if (lower != kPrefix[i]) {
            match = false;
            break;
          }
        }
        if (!match) continue;
        std::string_view params = line.substr(kPrefix.size());
        std::size_t p = 0;
        while (p < params.size()) {
          bool in_quotes = false;
          std::size_t semi = p;
          for (; semi < params.size(); ++semi) {
            if (params[semi] == '"' && (semi == p || params[semi - 1] != '\\')) {
              in_quotes = !in_quotes;
            } else if (params[semi] == ';' && !in_quotes) {
              break;
            }
          }
          std::string_view param = trim(params.substr(p, semi - p));
          p = semi + 1;
          auto eq = param.find('=');
          if (eq == std::string_view::npos) continue;
          std::string_view pkey = trim(param.substr(0, eq));
          bool is_name = pkey.size() == 4;
          if (is_name) {
            constexpr std::string_view kName = "name";
            for (std::size_t i = 0; i < 4; ++i) {
              const char c = pkey[i];
              const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
              if (lower != kName[i]) {
                is_name = false;
                break;
              }
            }
          }
          if (!is_name) continue;
          std::string_view pval = trim(param.substr(eq + 1));
          if (pval.size() >= 2 && pval.front() == '"' && pval.back() == '"') {
            pval = pval.substr(1, pval.size() - 2);
          }
          return std::string(pval);
        }
      }
      return {};
    };

    const std::string delim = "--" + std::string(boundary);
    // Match RFC 2046 section 5.1.1 delimiter lines: `--boundary` followed by
    // either `--` (close-delimiter, optional linear whitespace, then CRLF/EOF)
    // or optional linear whitespace then CRLF. Never match raw boundary bytes
    // embedded mid-payload.
    const auto match_boundary_tail = [&](std::size_t idx, bool& is_close,
                                         std::size_t& after_line) -> bool {
      std::size_t p = idx + delim.size();
      if (p + 2 <= body.size() && body[p] == '-' && body[p + 1] == '-') {
        p += 2;
        while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
        if (p == body.size()) {
          is_close = true;
          after_line = p;
          return true;
        }
        if (p + 2 <= body.size() && body[p] == '\r' && body[p + 1] == '\n') {
          is_close = true;
          after_line = p + 2;
          return true;
        }
        return false;
      }
      while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
      if (p + 2 <= body.size() && body[p] == '\r' && body[p + 1] == '\n') {
        is_close = false;
        after_line = p + 2;
        return true;
      }
      return false;
    };

    const auto find_next_crlf_boundary = [&](std::size_t from, bool& is_close,
                                             std::size_t& after_line) -> std::size_t {
      std::size_t search = from;
      while (search < body.size()) {
        const auto cand = body.find(delim, search);
        if (cand == std::string_view::npos) return std::string_view::npos;
        if (cand >= from + 2 && body[cand - 2] == '\r' && body[cand - 1] == '\n' &&
            match_boundary_tail(cand, is_close, after_line)) {
          return cand - 2;  // start of the delimiter's preceding CRLF
        }
        search = cand + 1;
      }
      return std::string_view::npos;
    };

    bool is_close = false;
    std::size_t part_start = std::string_view::npos;
    if (body.starts_with(delim) && match_boundary_tail(0, is_close, part_start)) {
      if (is_close) part_start = std::string_view::npos;
    } else {
      std::size_t after = 0;
      const auto first = find_next_crlf_boundary(0, is_close, after);
      if (first != std::string_view::npos && !is_close) {
        part_start = after;
      }
    }

    while (part_start != std::string_view::npos) {
      bool next_is_close = false;
      std::size_t next_part_start = std::string_view::npos;
      const auto next_delim_crlf =
          find_next_crlf_boundary(part_start, next_is_close, next_part_start);
      if (next_delim_crlf == std::string_view::npos) break;

      std::string_view part = body.substr(part_start, next_delim_crlf - part_start);
      part_start = next_is_close ? std::string_view::npos : next_part_start;

      std::string_view headers_part;
      std::string_view payload_part;
      if (auto sep = part.find("\r\n\r\n"); sep != std::string_view::npos) {
        headers_part = part.substr(0, sep);
        payload_part = part.substr(sep + 4);
      } else if (auto sep2 = part.find("\n\n"); sep2 != std::string_view::npos) {
        headers_part = part.substr(0, sep2);
        payload_part = part.substr(sep2 + 2);
      } else if (!trim(part).empty()) {
        return Bad("malformed multipart part: missing header terminator", "file");
      } else {
        continue;
      }

      std::string name = extract_disposition_name(headers_part);

      if (name == "file") {
        if (auto err = ChargeParser(memory, req_charge, payload_part.size() + 64, "audio file")) {
          return std::unexpected(*err);
        }
        audio_bytes.assign(
            reinterpret_cast<const std::uint8_t*>(payload_part.data()),
            reinterpret_cast<const std::uint8_t*>(payload_part.data() + payload_part.size()));
      } else if (name == "model") {
        const auto s = trim(payload_part);
        if (auto err = ChargeParser(memory, req_charge, s.size(), "model")) {
          return std::unexpected(*err);
        }
        model = std::string(s);
      } else if (name == "language") {
        const auto s = trim(payload_part);
        if (auto err = ChargeParser(memory, req_charge, s.size(), "language")) {
          return std::unexpected(*err);
        }
        language = std::string(s);
      } else if (name == "prompt") {
        const auto s = trim(payload_part);
        if (auto err = ChargeParser(memory, req_charge, s.size(), "prompt")) {
          return std::unexpected(*err);
        }
        prompt = std::string(s);
      } else if (name == "response_format") {
        response_format = std::string(trim(payload_part));
      } else if (name == "temperature") {
        auto trimmed = trim(payload_part);
        double val = 0.0;
        auto [ptr, ec] = std::from_chars(trimmed.data(), trimmed.data() + trimmed.size(), val);
        if (ec != std::errc() || ptr != trimmed.data() + trimmed.size() || !std::isfinite(val) ||
            val < 0.0 || val > kMaxTemperature) {
          return Bad(
              std::format("temperature must be a finite number from 0 to {}", kMaxTemperature),
              "temperature");
        }
        temperature = val;
      } else if (name == "stream") {
        auto val = trim(payload_part);
        if (val == "null") continue;
        if (val != "true" && val != "false" && val != "1" && val != "0")
          return Bad("invalid boolean", "stream");
        stream = (val == "true" || val == "1");
      } else if (name == "stream_format" && trim(payload_part) == "null") {
        continue;
      } else if (name == "timestamp_granularities[]" || name == "timestamp_granularities") {
        if (!granularity(trim(payload_part)))
          return Bad("expected word or segment", "timestamp_granularities");
      } else if (!name.empty()) {
        ignored_fields.push_back(std::move(name));
      }
    }
  } else {
    // application/json
    if (auto err =
            ChargeParser(memory, req_charge, json::ParseWorkingBytes(body), "the request body")) {
      return std::unexpected(*err);
    }
    const std::size_t bytes = std::min<std::size_t>(body.size(), config::kMaxBodyCeiling);
    const json::Limits limits{.max_bytes = static_cast<std::size_t>(config::kMaxBodyCeiling),
                              .max_depth = kMaxJsonDepth,
                              .max_values = bytes + 1,
                              .max_string_bytes = bytes + 1};
    auto document = json::Parse(body, limits);
    if (!document) {
      return Bad(std::format("the body is not valid JSON: {}", document.error().ToString()));
    }
    const json::Value root = document->root();
    if (!root.is_object()) {
      return Bad("the body must be a JSON object");
    }

    Ignored ignored(ignored_fields);
    std::optional<json::Value> file_node;

    for (std::size_t k = 0; k < root.size(); ++k) {
      const std::string_view key = root.key(k);
      const json::Value v = root.member(k);
      if (key == "model") {
        if (!v.is_string() || v.string().empty()) {
          return Bad("model must be a non-empty string", "model");
        }
        if (auto err = ChargeParser(memory, req_charge, v.string().size(), "model")) {
          return std::unexpected(*err);
        }
        model = std::string(v.string());
      } else if (key == "file" || key == "audio") {
        file_node = v;
      } else if (key == "language") {
        if (v.is_string()) {
          if (auto err = ChargeParser(memory, req_charge, v.string().size(), "language")) {
            return std::unexpected(*err);
          }
          language = std::string(v.string());
        }
      } else if (key == "prompt") {
        if (v.is_string()) {
          if (auto err = ChargeParser(memory, req_charge, v.string().size(), "prompt")) {
            return std::unexpected(*err);
          }
          prompt = std::string(v.string());
        }
      } else if (key == "response_format") {
        if (v.is_string()) {
          if (auto err = ChargeParser(memory, req_charge, v.string().size(), "response_format")) {
            return std::unexpected(*err);
          }
          response_format = std::string(v.string());
        }
      } else if (key == "temperature") {
        if (!v.is_null()) {
          const auto val = v.is_number() ? v.float64() : std::nullopt;
          if (!val || !std::isfinite(*val) || *val < 0.0 || *val > kMaxTemperature) {
            return Bad(
                std::format("temperature must be a finite number from 0 to {}", kMaxTemperature),
                "temperature");
          }
          temperature = *val;
        }
      } else if (key == "stream") {
        if (v.is_null()) continue;
        if (!v.is_bool()) return Bad("invalid boolean", "stream");
        stream = v.boolean();
      } else if (key == "stream_format" && v.is_null()) {
        continue;
      } else if (key == "timestamp_granularities") {
        if (!v.is_array() || !v.size())
          return Bad("expected a nonempty array", "timestamp_granularities");
        for (std::size_t j = 0; j < v.size(); ++j)
          if (!v.at(j).is_string() || !granularity(v.at(j).string()))
            return Bad("expected word or segment", "timestamp_granularities");
      } else {
        if (auto err =
                ChargeParser(memory, req_charge, sizeof(std::string) + key.size(), "ignored")) {
          return std::unexpected(*err);
        }
        ignored.Add("", key);
      }
    }

    if (file_node.has_value() && !file_node->is_null()) {
      if (!file_node->is_string() || file_node->string().empty()) {
        return Bad("file must be a non-empty string", "file");
      }
      const std::uint64_t b64_upper_bound = ((file_node->string().size() * 3) / 4) + 64;
      if (auto err = ChargeParser(memory, req_charge, b64_upper_bound, "audio file")) {
        return std::unexpected(*err);
      }
      auto parsed_media = chat::ParseMediaSource(file_node->string(), "audio/wav",
                                                 std::numeric_limits<std::size_t>::max(), false);
      if (!parsed_media) {
        return Bad(std::format("invalid audio media source: {}", parsed_media.error()), "file");
      }
      audio_bytes = std::move(parsed_media->bytes);
    }
  }

  if (model.empty()) {
    const std::string_view fallback = DefaultModelScope::Current();
    if (!fallback.empty()) {
      model = std::string(fallback);
    } else {
      return Bad("model is required", "model");
    }
  }
  if (audio_bytes.empty()) {
    return Bad("audio file payload is missing or empty", "file");
  }

  if (stream && response_format != "json")
    return Bad("stream requires json", "stream", "unsupported_parameter");
  if ((words || segments) && response_format != "verbose_json")
    return Bad("timestamps require verbose_json", "timestamp_granularities",
               "unsupported_parameter");
  if (response_format != "json" && response_format != "text" && response_format != "srt" &&
      response_format != "verbose_json" && response_format != "vtt") {
    return Bad("response_format must be one of: json, text, srt, verbose_json, vtt",
               "response_format");
  }

  const auto used = memory ? memory->used() : 0;
  const auto frames =
      memory ? (memory->capacity() - std::min(used, memory->capacity())) / sizeof(float) : 0;
  const bool compressed = !chat::media::SniffAudio(audio_bytes).empty();
  if (compressed && memory && frames == 0)
    return std::unexpected(MemoryRefusal(*memory, sizeof(float), "decoded audio"));
  bool limited = false;
  auto inspect_res = chat::InspectAudio(audio_bytes, 0, frames, cancelled, &limited);
  if (!inspect_res) {
    if (cancelled && *cancelled && (*cancelled)())
      return std::unexpected(Error{.status = 499,
                                   .type = "server_error",
                                   .message = "audio inspection cancelled",
                                   .param = {},
                                   .code = "cancelled"});
    if (limited && memory)
      return std::unexpected(MemoryRefusal(*memory, (frames + 1) * sizeof(float), "decoded audio"));
    return std::unexpected(
        Error{.status = 400,
              .type = "invalid_request_error",
              .message = std::format("invalid audio header: {}", inspect_res.error()),
              .param = "file",
              .code = !compressed ? "invalid_wav_header" : "invalid_audio_header"});
  }
  // Inspection counts compressed frames without retaining samples. The chat turn
  // shares these bytes and charges the decode peak in FitMedia.
  AudioTranscriptionRequest req;
  req.model = std::move(model);
  req.audio = std::make_shared<const std::vector<std::uint8_t>>(std::move(audio_bytes));
  req.language = std::move(language);
  req.prompt = std::move(prompt);
  req.response_format = std::move(response_format);
  req.temperature = temperature;
  req.stream = stream;
  req.word_times = words;
  req.segment_times = segments;
  req.duration_seconds = static_cast<double>(inspect_res->frames) / inspect_res->rate;
  req.ignored = std::move(ignored_fields);

  const std::uint64_t json_parse_bytes = content_type.contains("multipart/form-data")
                                             ? 0
                                             : std::uint64_t{json::ParseWorkingBytes(body)};
  if (const std::uint64_t total_bytes = json_parse_bytes + RequestBytes(req);
      total_bytes > req_charge.bytes()) {
    if (auto err = ChargeParser(memory, req_charge, total_bytes - req_charge.bytes(),
                                "the parsed request")) {
      return std::unexpected(*err);
    }
  }
  return req;
}

std::expected<VideoJobRequest, Error> ParseVideoJobRequest(std::string_view body,
                                                           RequestMemory* memory) {
  MemoryCharge req_charge;
  const std::uint64_t parse_bytes = json::ParseWorkingBytes(body);
  if (auto err = ChargeParser(memory, req_charge, parse_bytes, "the request body")) {
    return std::unexpected(*err);
  }

  const std::size_t bytes = std::min<std::size_t>(body.size(), config::kMaxBodyCeiling);
  const json::Limits limits{.max_bytes = static_cast<std::size_t>(config::kMaxBodyCeiling),
                            .max_depth = kMaxJsonDepth,
                            .max_values = bytes + 1,
                            .max_string_bytes = bytes + 1};
  auto document = json::Parse(body, limits);
  if (!document) {
    return Bad(std::format("the body is not valid JSON: {}", document.error().ToString()));
  }
  const json::Value root = document->root();
  if (!root.is_object()) {
    return Bad("the body must be a JSON object");
  }

  VideoJobRequest request;
  Ignored ignored(request.ignored);
  bool has_model = false;
  bool has_prompt = false;
  bool has_explicit_num_frames = false;
  std::optional<double> seconds_val;

  for (std::size_t k = 0; k < root.size(); ++k) {
    const std::string_view key = root.key(k);
    const json::Value v = root.member(k);
    if (key == "model") {
      if (!v.is_string() || v.string().empty() || v.string().size() > kMaxModelBytes) {
        return Bad(std::format("model must be a string of 1 to {} bytes", kMaxModelBytes), "model");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "model")) {
        return std::unexpected(*err);
      }
      request.model = std::string(v.string());
      has_model = true;
    } else if (key == "prompt") {
      if (!v.is_string() || v.string().empty()) {
        return Bad("prompt must be a non-empty string", "prompt");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "prompt")) {
        return std::unexpected(*err);
      }
      request.prompt = std::string(v.string());
      has_prompt = true;
    } else if (key == "image") {
      if (v.is_string() && !v.string().empty()) {
        auto decoded =
            DecodeMediaField(v.string(), memory, req_charge, "reference image",
                             "image must be valid base64 or data-URI", "image", "image/png");
        if (!decoded) return std::unexpected(decoded.error());
        auto info = model::InspectImageHeader(*decoded, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
        if (!info) {
          return Bad(std::format("invalid image: {}", info.error()), "image");
        }
        request.image = std::move(*decoded);
      }
    } else if (key == "size") {
      if (!v.is_string()) {
        return Bad("size must be a string", "size");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "size")) {
        return std::unexpected(*err);
      }
      request.size = std::string(v.string());
    } else if (key == "num_frames") {
      if (!v.is_integer()) {
        return Bad("num_frames must be an integer", "num_frames");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 241) {
        return Bad("num_frames must be between 1 and 241", "num_frames");
      }
      request.num_frames = static_cast<std::uint32_t>(*val);
      has_explicit_num_frames = true;
    } else if (key == "seconds" || key == "duration_seconds") {
      auto val = v.float64();
      if (!val || *val <= 0.0 || *val > 60.0) {
        return Bad("seconds must be a positive number up to 60.0", "seconds");
      }
      seconds_val = val;
    } else if (key == "fps") {
      if (!v.is_integer()) {
        return Bad("fps must be an integer", "fps");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 60) {
        return Bad("fps must be between 1 and 60", "fps");
      }
      request.fps = static_cast<std::uint32_t>(*val);
    } else if (key == "num_inference_steps") {
      if (!v.is_integer()) {
        return Bad("num_inference_steps must be an integer", "num_inference_steps");
      }
      auto val = v.int64();
      if (!val || *val < 1 || *val > 200) {
        return Bad("num_inference_steps must be between 1 and 200", "num_inference_steps");
      }
      request.num_inference_steps = static_cast<std::uint32_t>(*val);
      request.num_inference_steps_set = true;
    } else if (key == "guidance_scale") {
      auto val = v.float64();
      if (!val || !std::isfinite(*val) || *val < 0.0) {
        return Bad("guidance_scale must be a non-negative number", "guidance_scale");
      }
      if (*val != 1.0) {
        return Bad(
            "guidance_scale is not supported by the unguided/distilled video generation pipelines",
            "guidance_scale");
      }
      request.guidance_scale = static_cast<float>(*val);
    } else if (key == "seed") {
      if (v.is_integer()) {
        if (auto val = v.uint64()) {
          request.seed = val;
        }
      }
    } else {
      ignored.Add("", key);
    }
  }

  if (!has_model) {
    const std::string_view fallback = DefaultModelScope::Current();
    if (!fallback.empty()) {
      request.model = std::string(fallback);
    } else {
      return Bad("model is required", "model");
    }
  }
  if (!has_prompt) {
    return Bad("prompt is required", "prompt");
  }

  if (!has_explicit_num_frames && seconds_val.has_value()) {
    const double raw_frames = std::rint(*seconds_val * static_cast<double>(request.fps)) + 1.0;
    if (!std::isfinite(raw_frames) || raw_frames < 1.0 || raw_frames > 241.0) {
      return Bad("seconds * fps + 1 must be between 1 and 241 frames", "seconds");
    }
    request.num_frames = static_cast<std::uint32_t>(std::llround(raw_frames));
  }

  model::ImageSizeLimits size_limits{.granule = 16,
                                     .max_side = 2048,
                                     .max_pixels = 2048ULL * 2048ULL,
                                     .default_width = 832,
                                     .default_height = 480};
  auto adjusted = model::ParseAndAdjustImageSize(request.size, size_limits);
  if (!adjusted) {
    return Bad(std::format("invalid size '{}': {}", request.size, adjusted.error()), "size");
  }
  request.adjusted_width = adjusted->width;
  request.adjusted_height = adjusted->height;
  request.size_adjusted = adjusted->adjusted;

  if (const std::uint64_t total_bytes = parse_bytes + RequestBytes(request);
      total_bytes > req_charge.bytes()) {
    if (auto err = ChargeParser(memory, req_charge, total_bytes - req_charge.bytes(),
                                "the parsed request")) {
      return std::unexpected(*err);
    }
  }
  return request;
}

}  // namespace llmp::runtime::api
