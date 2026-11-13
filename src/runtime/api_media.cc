// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "chat/media_intake.h"
#include "model/image_pipeline.h"
#include "runtime/api.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;
using detail::Bad;
using detail::ChargeParser;
using detail::Ignored;

std::string FormatSrtTimestamp(double seconds) {
  auto total_ms = static_cast<std::int64_t>(std::round(seconds * 1000.0));
  if (total_ms < 0) total_ms = 0;
  int ms = static_cast<int>(total_ms % 1000);
  std::int64_t total_s = total_ms / 1000;
  int s = static_cast<int>(total_s % 60);
  std::int64_t total_m = total_s / 60;
  int m = static_cast<int>(total_m % 60);
  int h = static_cast<int>(total_m / 60);
  return std::format("{:02d}:{:02d}:{:02d},{:03d}", h, m, s, ms);
}

std::string FormatVttTimestamp(double seconds) {
  auto total_ms = static_cast<std::int64_t>(std::round(seconds * 1000.0));
  if (total_ms < 0) total_ms = 0;
  int ms = static_cast<int>(total_ms % 1000);
  std::int64_t total_s = total_ms / 1000;
  int s = static_cast<int>(total_s % 60);
  std::int64_t total_m = total_s / 60;
  int m = static_cast<int>(total_m % 60);
  int h = static_cast<int>(total_m / 60);
  return std::format("{:02d}:{:02d}:{:02d}.{:03d}", h, m, s, ms);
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
        auto val = v.int64();
        if (val && *val >= 0) {
          request.seed = static_cast<std::uint64_t>(*val);
        }
      }
    } else if (key == "response_format") {
      if (!v.is_string()) {
        return Bad("response_format must be a string", "response_format");
      }
      if (v.string() == "url") {
        return Bad("url response_format is not supported; use b64_json", "response_format");
      }
      if (v.string() != "b64_json" && v.string() != "png") {
        return Bad("response_format must be 'b64_json' or 'png'", "response_format");
      }
      if (auto err = ChargeParser(memory, req_charge, v.string().size(), "response_format")) {
        return std::unexpected(*err);
      }
      request.response_format = std::string(v.string());
    } else if (key == "background") {
      if (!v.is_string()) {
        return Bad("background must be a string", "background");
      }
      if (v.string() != "auto" && v.string() != "transparent" && v.string() != "opaque") {
        return Bad("background must be 'auto', 'transparent', or 'opaque'", "background");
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
    return Bad("model is required", "model");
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
        [&](std::string_view b64_str) -> std::expected<std::vector<std::byte>, Error> {
      MemoryCharge decode_charge;
      const std::uint64_t b64_upper_bound = (b64_str.size() * 3) / 4 + 64;
      if (auto err = ChargeParser(memory, decode_charge, b64_upper_bound, "reference image",
                                  req_charge.bytes())) {
        return std::unexpected(*err);
      }
      auto decoded = Base64Decode(b64_str);
      if (!decoded || decoded->empty()) {
        return Bad("image must be valid non-empty base64 or data-URI", "image");
      }
      auto info = model::InspectImageHeader(*decoded, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid image: {}", info.error()), "image");
      }
      auto peak_bytes = base::EstimatePngDecodePeakBytes(*info);
      if (!peak_bytes) {
        return Bad("image decode peak memory overflows", "image");
      }
      if (auto err = ChargeParser(memory, decode_charge, *peak_bytes, "reference image decode",
                                  req_charge.bytes())) {
        return std::unexpected(*err);
      }
      if (auto err =
              ChargeParser(memory, req_charge, sizeof(std::vector<std::byte>) + decoded->size(),
                           "reference image", decode_charge.bytes())) {
        return std::unexpected(*err);
      }
      std::vector<std::byte> result(decoded->size());
      std::memcpy(result.data(), decoded->data(), decoded->size());
      return result;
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
      MemoryCharge decode_charge;
      const std::uint64_t b64_upper_bound = (mask_node->string().size() * 3) / 4 + 64;
      if (auto err = ChargeParser(memory, decode_charge, b64_upper_bound, "mask image",
                                  req_charge.bytes())) {
        return std::unexpected(*err);
      }
      auto decoded = Base64Decode(mask_node->string());
      if (!decoded || decoded->empty()) {
        return Bad("mask must be valid non-empty base64 or data-URI", "mask");
      }
      auto info = model::InspectImageHeader(*decoded, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid mask: {}", info.error()), "mask");
      }
      auto peak_bytes = base::EstimatePngDecodePeakBytes(*info);
      if (!peak_bytes) {
        return Bad("mask decode peak memory overflows", "mask");
      }
      if (auto err = ChargeParser(memory, decode_charge, *peak_bytes, "mask image decode",
                                  req_charge.bytes())) {
        return std::unexpected(*err);
      }
      if (auto err = ChargeParser(memory, req_charge, decoded->size(), "mask image",
                                  decode_charge.bytes())) {
        return std::unexpected(*err);
      }
      std::vector<std::byte> result(decoded->size());
      std::memcpy(result.data(), decoded->data(), decoded->size());
      request.mask_image = std::move(result);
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
  out.reserve(256 + result.b64_images.size() * 1024);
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
      if (!val || *val <= 0 || *val > static_cast<std::int64_t>(UINT32_MAX)) {
        return Bad("width must be a positive integer", "width");
      }
      width = static_cast<std::uint32_t>(*val);
    } else if (key == "height") {
      if (!v.is_integer()) {
        return Bad("height must be an integer", "height");
      }
      auto val = v.int64();
      if (!val || *val <= 0 || *val > static_cast<std::int64_t>(UINT32_MAX)) {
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
        auto val = v.int64();
        if (val) {
          if (*val == -1) {
            request.seed = std::nullopt;
          } else if (*val >= 0) {
            request.seed = static_cast<std::uint64_t>(*val);
          }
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
        [&](std::string_view b64_str) -> std::expected<std::vector<std::byte>, Error> {
      MemoryCharge decode_charge;
      const std::uint64_t b64_upper_bound = (b64_str.size() * 3) / 4 + 64;
      if (auto err = ChargeParser(memory, decode_charge, b64_upper_bound, "init_images",
                                  req_charge.bytes())) {
        return std::unexpected(*err);
      }
      auto parsed_media = chat::ParseMediaSource(b64_str, "image/png", 64ULL * 1024 * 1024, false);
      if (!parsed_media) {
        return Bad(std::format("invalid image media source: {}", parsed_media.error()),
                   "init_images");
      }
      auto info =
          model::InspectImageHeader(parsed_media->bytes, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid image header: {}", info.error()), "init_images");
      }
      auto peak_bytes = base::EstimatePngDecodePeakBytes(*info);
      if (!peak_bytes) {
        return Bad("init_images decode peak memory overflows", "init_images");
      }
      if (auto err = ChargeParser(memory, decode_charge, *peak_bytes, "init_images decode",
                                  req_charge.bytes())) {
        return std::unexpected(*err);
      }
      if (auto err = ChargeParser(memory, req_charge,
                                  sizeof(std::vector<std::byte>) + parsed_media->bytes.size(),
                                  "init_images", decode_charge.bytes())) {
        return std::unexpected(*err);
      }
      std::vector<std::byte> result(parsed_media->bytes.size());
      std::memcpy(result.data(), parsed_media->bytes.data(), parsed_media->bytes.size());
      return result;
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
      MemoryCharge decode_charge;
      const std::uint64_t b64_upper_bound = (mask_node->string().size() * 3) / 4 + 64;
      if (auto err = ChargeParser(memory, decode_charge, b64_upper_bound, "mask image",
                                  req_charge.bytes())) {
        return std::unexpected(*err);
      }
      auto parsed_media =
          chat::ParseMediaSource(mask_node->string(), "image/png", 64ULL * 1024 * 1024, false);
      if (!parsed_media) {
        return Bad(std::format("invalid mask media source: {}", parsed_media.error()), "mask");
      }
      auto info =
          model::InspectImageHeader(parsed_media->bytes, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
      if (!info) {
        return Bad(std::format("invalid mask header: {}", info.error()), "mask");
      }
      auto peak_bytes = base::EstimatePngDecodePeakBytes(*info);
      if (!peak_bytes) {
        return Bad("mask decode peak memory overflows", "mask");
      }
      if (auto err = ChargeParser(memory, decode_charge, *peak_bytes, "mask image decode",
                                  req_charge.bytes())) {
        return std::unexpected(*err);
      }
      if (auto err = ChargeParser(memory, req_charge, parsed_media->bytes.size(), "mask image",
                                  decode_charge.bytes())) {
        return std::unexpected(*err);
      }
      std::vector<std::byte> result(parsed_media->bytes.size());
      std::memcpy(result.data(), parsed_media->bytes.data(), parsed_media->bytes.size());
      request.mask_image = std::move(result);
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
  const auto actual_seed = res.seed ? *res.seed : req.seed;
  // Z-Image / FLUX pipelines run at fixed guidance scale 1.0; report the
  // effective scale rather than echoing an unapplied cfg_scale.
  constexpr float kEffectiveCfgScale = 1.0f;
  params += std::format(
      ",\"width\":{},\"height\":{},\"steps\":{},\"cfg_scale\":{:.1f},\"seed\":{},\"batch_size\":{}",
      res.width != 0 ? res.width : req.adjusted_width,
      res.height != 0 ? res.height : req.adjusted_height, req.num_inference_steps,
      kEffectiveCfgScale, actual_seed ? static_cast<std::int64_t>(*actual_seed) : -1, req.n);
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
    out += ",\"hash\":null,\"sha256\":null,\"filename\":";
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
        const std::uint64_t b64_upper_bound = (v.string().size() * 3) / 4 + 64;
        MemoryCharge decode_charge;
        if (auto err = ChargeParser(memory, decode_charge, b64_upper_bound, "reference audio",
                                    req_charge.bytes())) {
          return std::unexpected(*err);
        }
        auto decoded = Base64Decode(v.string());
        if (!decoded || decoded->empty()) {
          return Bad("reference_audio must be valid base64 or data-URI", "reference_audio");
        }
        auto info = base::InspectWavHeader(*decoded, std::numeric_limits<std::size_t>::max(), 0.0);
        if (!info) {
          return Bad(std::format("invalid reference_audio: {}", info.error()), "reference_audio");
        }
        auto peak_bytes = base::EstimateWavDecodePeakBytes(*info);
        if (!peak_bytes) {
          return Bad("reference_audio decode peak memory overflows", "reference_audio");
        }
        if (auto err = ChargeParser(memory, decode_charge, *peak_bytes, "reference audio decode",
                                    req_charge.bytes())) {
          return std::unexpected(*err);
        }
        if (auto err = ChargeParser(memory, req_charge, decoded->size(), "reference audio",
                                    decode_charge.bytes())) {
          return std::unexpected(*err);
        }
        std::vector<std::byte> result(decoded->size());
        std::memcpy(result.data(), decoded->data(), decoded->size());
        request.reference_audio = std::move(result);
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
      if (v.string() != "wav" && v.string() != "pcm") {
        return Bad("response_format must be 'wav' or 'pcm'", "response_format");
      }
      request.response_format = std::string(v.string());
    } else if (key == "speed") {
      auto val = v.float64();
      if (!val || *val < 0.25 || *val > 4.0) {
        return Bad("speed must be between 0.25 and 4.0", "speed");
      }
      request.speed = static_cast<float>(*val);
    } else if (key == "stream") {
      if (v.is_bool()) {
        request.stream = v.boolean();
      }
    } else {
      ignored.Add("", key);
    }
  }

  if (!has_model) {
    return Bad("model is required", "model");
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
  // OpenAI's transcription temperature defaults to 0 (greedy).
  chat.temperature = request.temperature;
  chat.sent = ChatRequest::kSentTemperature;
  chat.enable_thinking = false;
  chat.transcribe = true;
  std::vector<chat::MessagePart> parts;
  // The client's prompt (a vocabulary or style hint) as its own text,
  // before the clip; no phrasing of ours around it.
  if (request.prompt && !request.prompt->empty())
    parts.push_back(chat::TextPart{.text = *request.prompt});
  parts.push_back(chat::AudioPart{
      .media_type = "audio/wav", .source = {}, .format = "wav", .bytes = request.audio});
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
    if (!res.segments.empty()) {
      for (std::size_t i = 0; i < res.segments.size(); ++i) {
        const auto& seg = res.segments[i];
        srt += std::format("{}\n{} --> {}\n{}\n\n", i + 1, FormatSrtTimestamp(seg.start),
                           FormatSrtTimestamp(seg.end), seg.text);
      }
    } else if (!res.text.empty()) {
      const double duration = res.duration > 0.0 ? res.duration : req.duration_seconds;
      srt = std::format("1\n00:00:00,000 --> {}\n{}\n\n", FormatSrtTimestamp(duration), res.text);
    }
    return {"text/plain", srt};
  }
  if (req.response_format == "vtt") {
    std::string vtt = "WEBVTT\n\n";
    if (!res.segments.empty()) {
      for (const auto& seg : res.segments) {
        vtt += std::format("{} --> {}\n{}\n\n", FormatVttTimestamp(seg.start),
                           FormatVttTimestamp(seg.end), seg.text);
      }
    } else if (!res.text.empty()) {
      const double duration = res.duration > 0.0 ? res.duration : req.duration_seconds;
      vtt += std::format("00:00:00.000 --> {}\n{}\n\n", FormatVttTimestamp(duration), res.text);
    }
    return {"text/vtt", vtt};
  }
  if (req.response_format == "verbose_json") {
    // The language only as the client stated it: the model reports none.
    std::string body = "{\"task\":\"transcribe\",\"language\":";
    if (res.language.empty()) {
      body += "null";
    } else {
      json::AppendQuoted(res.language, body);
    }
    const double duration = res.duration > 0.0 ? res.duration : req.duration_seconds;
    body += std::format(",\"duration\":{:.2f},\"text\":", duration);
    json::AppendQuoted(res.text, body);
    body += ",\"segments\":[";
    for (std::size_t i = 0; i < res.segments.size(); ++i) {
      if (i != 0) body += ',';
      const auto& seg = res.segments[i];
      body +=
          std::format("{{\"id\":{},\"seek\":{},\"start\":{:.2f},\"end\":{:.2f},\"text\":", seg.id,
                      seg.seek, seg.start, seg.end);
      json::AppendQuoted(seg.text, body);
      body += std::format(
          ",\"tokens\":[],\"temperature\":{:.1f},\"avg_logprob\":{:.4f},\"compression_ratio\":{:."
          "2f},\"no_speech_prob\":{:.4f}}}",
          seg.temperature, seg.avg_logprob, seg.compression_ratio, seg.no_speech_prob);
    }
    body += "]";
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
    std::string_view body, RequestMemory* memory, std::string_view content_type) {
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

  if (content_type.find("multipart/form-data") != std::string_view::npos) {
    std::string_view boundary;
    {
      auto semi = content_type.find(';');
      while (semi != std::string_view::npos) {
        std::string_view rest = content_type.substr(semi + 1);
        auto next_semi = rest.find(';');
        std::string_view param =
            trim(next_semi == std::string_view::npos ? rest : rest.substr(0, next_semi));
        auto eq = param.find('=');
        if (eq != std::string_view::npos) {
          std::string_view pkey = trim(param.substr(0, eq));
          constexpr std::string_view kBoundary = "boundary";
          bool match = (pkey.size() == kBoundary.size());
          for (std::size_t i = 0; match && i < kBoundary.size(); ++i) {
            const char c = pkey[i];
            const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            if (lower != kBoundary[i]) {
              match = false;
            }
          }
          if (match) {
            boundary = trim(param.substr(eq + 1));
            break;
          }
        }
        if (next_semi == std::string_view::npos) {
          break;
        }
        semi += 1 + next_semi;
      }
    }
    if (boundary.empty()) {
      return Bad("missing boundary in multipart/form-data", "content-type");
    }
    if (boundary.starts_with('"')) {
      const auto qend = boundary.find('"', 1);
      if (qend == std::string_view::npos) {
        return Bad("unterminated quoted boundary in multipart/form-data", "content-type");
      }
      boundary = boundary.substr(1, qend - 1);
    }
    if (boundary.empty()) {
      return Bad("empty boundary in multipart/form-data", "content-type");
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
    auto pos = body.find(delim);
    while (pos != std::string_view::npos) {
      pos += delim.size();
      if (pos >= body.size()) break;
      if (body.substr(pos, 2) == "--") break;  // end boundary
      if (body.substr(pos, 2) == "\r\n")
        pos += 2;
      else if (body[pos] == '\n')
        pos += 1;

      auto next_delim = body.find(delim, pos);
      if (next_delim == std::string_view::npos) break;

      std::string_view part = body.substr(pos, next_delim - pos);
      if (part.ends_with("\r\n"))
        part.remove_suffix(2);
      else if (part.ends_with("\n"))
        part.remove_suffix(1);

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
        pos = next_delim;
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
        stream = (val == "true" || val == "1");
      } else if (name == "timestamp_granularities[]" || name == "timestamp_granularities") {
        return Bad(
            "timestamp_granularities is not supported: the transcription has no word or "
            "segment timings",
            "timestamp_granularities", "unsupported_parameter");
      } else if (!name.empty()) {
        ignored_fields.push_back(std::move(name));
      }

      pos = next_delim;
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
        if (v.is_bool()) {
          stream = v.boolean();
        }
      } else if (key == "timestamp_granularities") {
        return Bad(
            "timestamp_granularities is not supported: the transcription has no word or "
            "segment timings",
            "timestamp_granularities", "unsupported_parameter");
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
      const std::uint64_t b64_upper_bound = (file_node->string().size() * 3) / 4 + 64;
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
    return Bad("model is required", "model");
  }
  if (audio_bytes.empty()) {
    return Bad("audio file payload is missing or empty", "file");
  }

  if (stream)
    return Bad("stream is not supported for transcriptions: the text is returned whole", "stream",
               "unsupported_parameter");
  if (response_format != "json" && response_format != "text" && response_format != "srt" &&
      response_format != "verbose_json" && response_format != "vtt") {
    return Bad("response_format must be one of: json, text, srt, verbose_json, vtt",
               "response_format");
  }

  auto inspect_res =
      base::InspectWavHeader(audio_bytes, std::numeric_limits<std::size_t>::max(), 0.0);
  if (!inspect_res) {
    return std::unexpected(
        Error{.status = 400,
              .type = "invalid_request_error",
              .message = std::format("invalid WAV audio header: {}", inspect_res.error()),
              .param = "file",
              .code = "invalid_wav_header"});
  }
  auto wav_peak_bytes = base::EstimateWavDecodePeakBytes(*inspect_res);
  if (!wav_peak_bytes) {
    return Bad("audio WAV decode peak memory overflows", "file");
  }

  AudioTranscriptionRequest req;
  req.model = std::move(model);
  req.audio = std::make_shared<const std::vector<std::uint8_t>>(std::move(audio_bytes));
  req.language = std::move(language);
  req.prompt = std::move(prompt);
  req.response_format = std::move(response_format);
  req.temperature = temperature;
  req.stream = stream;
  req.duration_seconds = inspect_res->duration_seconds();
  req.ignored = std::move(ignored_fields);

  const std::uint64_t json_parse_bytes =
      content_type.find("multipart/form-data") != std::string_view::npos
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
        const std::uint64_t b64_upper_bound = (v.string().size() * 3) / 4 + 64;
        MemoryCharge decode_charge;
        if (auto err = ChargeParser(memory, decode_charge, b64_upper_bound, "reference image",
                                    req_charge.bytes())) {
          return std::unexpected(*err);
        }
        auto decoded = Base64Decode(v.string());
        if (!decoded || decoded->empty()) {
          return Bad("image must be valid base64 or data-URI", "image");
        }
        auto info = model::InspectImageHeader(*decoded, 32ULL * 1024 * 1024, 4096ULL * 4096ULL);
        if (!info) {
          return Bad(std::format("invalid image: {}", info.error()), "image");
        }
        auto peak_bytes = base::EstimatePngDecodePeakBytes(*info);
        if (!peak_bytes) {
          return Bad("image decode peak memory overflows", "image");
        }
        if (auto err = ChargeParser(memory, decode_charge, *peak_bytes, "reference image decode",
                                    req_charge.bytes())) {
          return std::unexpected(*err);
        }
        if (auto err = ChargeParser(memory, req_charge, decoded->size(), "reference image",
                                    decode_charge.bytes())) {
          return std::unexpected(*err);
        }
        std::vector<std::byte> result(decoded->size());
        std::memcpy(result.data(), decoded->data(), decoded->size());
        request.image = std::move(result);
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
      seconds_val = *val;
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
    } else if (key == "guidance_scale") {
      auto val = v.float64();
      if (!val || *val < 0.0) {
        return Bad("guidance_scale must be a non-negative number", "guidance_scale");
      }
      request.guidance_scale = static_cast<float>(*val);
    } else if (key == "seed") {
      if (v.is_integer()) {
        auto val = v.int64();
        if (val && *val >= 0) {
          request.seed = static_cast<std::uint64_t>(*val);
        }
      }
    } else {
      ignored.Add("", key);
    }
  }

  if (!has_model) {
    return Bad("model is required", "model");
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
