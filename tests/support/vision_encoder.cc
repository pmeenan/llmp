// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/vision_encoder.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/verify.h"
#include "kernels/reference/exec.h"

namespace llmp::model {
namespace {

std::optional<std::uint32_t> GetUint32(const base::json::Value& obj, std::string_view key) {
  if (auto val = obj.find(key); val && val->is_number() && val->int64()) {
    if (*val->int64() >= 0) {
      return static_cast<std::uint32_t>(*val->int64());
    }
  }
  return std::nullopt;
}

std::optional<float> GetFloat(const base::json::Value& obj, std::string_view key) {
  if (auto val = obj.find(key); val && val->is_number() && val->float64()) {
    return static_cast<float>(*val->float64());
  }
  return std::nullopt;
}

std::optional<std::string_view> GetString(const base::json::Value& obj, std::string_view key) {
  if (auto val = obj.find(key); val && val->is_string()) {
    return val->string();
  }
  return std::nullopt;
}

float Bf16ToF32(std::uint16_t u) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(u) << 16U;
  float f = 0.0F;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

float F16ToF32(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
  const std::uint32_t exponent = (bits >> 10U) & 0x1FU;
  const std::uint32_t fraction = bits & 0x03FFU;
  std::uint32_t encoded = sign;
  if (exponent == 31) {
    encoded |= 0x7F800000U;
    if (fraction != 0) {
      encoded |= (fraction << 13U) | (1U << 22U);
    }
  } else if (exponent != 0) {
    encoded |= ((exponent + 112U) << 23U) | (fraction << 13U);
  } else if (fraction != 0) {
    const auto high = static_cast<unsigned>(31 - std::countl_zero(fraction));
    encoded |= (static_cast<std::uint32_t>(high + 103U) << 23U) |
               ((fraction ^ (1U << high)) << (23U - high));
  }
  float f = 0.0F;
  std::memcpy(&f, &encoded, sizeof(float));
  return f;
}

std::expected<void, std::string> ReadSafetensorsTensorF32(
    std::ifstream& ifs, std::uint64_t data_base, const base::json::Value& root,
    std::string_view name, std::span<const std::uint64_t> expected_shape, std::vector<float>& out) {
  const auto t_val = root.find(name);
  if (!t_val || !t_val->is_object()) {
    return std::unexpected(std::format("missing tensor '{}' in safetensors header", name));
  }
  const auto dtype_val = t_val->find("dtype");
  if (!dtype_val || !dtype_val->is_string()) {
    return std::unexpected(std::format("missing dtype for tensor '{}'", name));
  }
  const std::string_view dtype = dtype_val->string();

  const auto shape_val = t_val->find("shape");
  if (!shape_val || !shape_val->is_array() || shape_val->size() != expected_shape.size()) {
    return std::unexpected(std::format("unexpected rank for tensor '{}'", name));
  }
  std::size_t elem_count = 1;
  for (std::size_t d = 0; d < expected_shape.size(); ++d) {
    const auto dim_i = shape_val->at(d).int64();
    if (!dim_i || static_cast<std::uint64_t>(*dim_i) != expected_shape[d]) {
      return std::unexpected(std::format("shape mismatch on dim {} for tensor '{}'", d, name));
    }
    elem_count *= static_cast<std::size_t>(*dim_i);
  }

  const auto offsets_val = t_val->find("data_offsets");
  if (!offsets_val || !offsets_val->is_array() || offsets_val->size() != 2) {
    return std::unexpected(std::format("missing data_offsets for tensor '{}'", name));
  }
  const auto start_opt = offsets_val->at(0).int64();
  const auto end_opt = offsets_val->at(1).int64();
  if (!start_opt || !end_opt || *start_opt < 0 || *end_opt < *start_opt) {
    return std::unexpected(std::format("invalid data_offsets for tensor '{}'", name));
  }
  const auto byte_len = static_cast<std::size_t>(*end_opt - *start_opt);
  const std::size_t elem_bytes = (dtype == "F32") ? 4 : (dtype == "BF16" || dtype == "F16") ? 2 : 0;
  if (elem_bytes == 0 || byte_len != elem_count * elem_bytes) {
    return std::unexpected(
        std::format("unsupported dtype '{}' or byte length mismatch for '{}'", dtype, name));
  }

  ifs.seekg(static_cast<std::streamoff>(data_base + static_cast<std::uint64_t>(*start_opt)),
            std::ios::beg);
  out.resize(elem_count);
  if (dtype == "F32") {
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(byte_len));
    if (!ifs) {
      return std::unexpected(std::format("failed reading data for tensor '{}'", name));
    }
  } else {
    std::vector<std::uint16_t> raw(elem_count);
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(byte_len));
    if (!ifs) {
      return std::unexpected(std::format("failed reading data for tensor '{}'", name));
    }
    if (dtype == "BF16") {
      for (std::size_t i = 0; i < elem_count; ++i) {
        out[i] = Bf16ToF32(raw[i]);
      }
    } else {
      for (std::size_t i = 0; i < elem_count; ++i) {
        out[i] = F16ToF32(raw[i]);
      }
    }
  }
  return {};
}

}  // namespace

std::expected<VisionEncoderConfig, std::string> ParseVisionEncoderConfig(
    std::string_view config_json) {
  auto doc = base::json::Parse(config_json);
  if (!doc) {
    return std::unexpected("invalid JSON in config.json");
  }
  const auto root = doc->root();
  if (!root.is_object()) {
    return std::unexpected("root of config.json is not an object");
  }

  std::optional<base::json::Value> vobj;
  if (auto vc = root.find("vision_config"); vc && vc->is_object()) {
    vobj = *vc;
  } else if (auto tc = root.find("thinker_config"); tc && tc->is_object()) {
    if (auto tvc = tc->find("vision_config"); tvc && tvc->is_object()) {
      vobj = *tvc;
    }
  } else if (auto sc = root.find("siglip_vision_model"); sc && sc->is_object()) {
    vobj = *sc;
  } else if (auto lc = root.find("llama4_vision_model"); lc && lc->is_object()) {
    vobj = *lc;
  } else if (root.find("patch_size").has_value() || root.find("spatial_patch_size").has_value()) {
    vobj = root;
  }

  if (!vobj.has_value()) {
    return std::unexpected("no vision configuration found in JSON");
  }

  VisionEncoderConfig cfg;

  // Determine model type string
  std::string_view mt;
  if (auto vmt = GetString(*vobj, "model_type"); vmt.has_value()) {
    mt = *vmt;
  } else if (auto rmt = GetString(root, "model_type"); rmt.has_value()) {
    mt = *rmt;
  }
  cfg.model_type = std::string(mt);

  // Determine family
  if (mt.contains("qwen") || mt.contains("qwen3") || mt.contains("qwen2_5_vl") ||
      mt.contains("clef") || mt == "qwen3_5_vision" || mt == "qwen3_omni_moe_vision_encoder") {
    cfg.family = VisionFamily::kQwen3Vl;
    cfg.spatial_merge_size = 2;
    cfg.temporal_patch_size = 2;
    cfg.mrope_sections = {24, 20, 20};
  } else if (mt == "gemma4_vision" || mt.contains("gemma4") ||
             GetUint32(*vobj, "pooling_kernel_size").value_or(0) > 0) {
    cfg.family = VisionFamily::kGemma4Vision;
    cfg.spatial_merge_size = 1;
    cfg.temporal_patch_size = 1;
  } else if (mt == "siglip_vision_model" || mt.contains("siglip") || mt.contains("gemma3")) {
    cfg.family = VisionFamily::kSigLip;
    cfg.spatial_merge_size = 1;
    cfg.temporal_patch_size = 1;
  } else if (mt == "llama4_vision_model" || mt.contains("llama4") ||
             GetFloat(*vobj, "pixel_shuffle_ratio").has_value()) {
    cfg.family = VisionFamily::kLlama4Vision;
    cfg.spatial_merge_size = 1;
    cfg.temporal_patch_size = 1;
  } else if (mt == "pixtral" || mt.contains("pixtral") || mt.contains("mistral3")) {
    cfg.family = VisionFamily::kPixtral;
    cfg.spatial_merge_size = 1;
    cfg.temporal_patch_size = 1;
  } else if (mt == "glm4v" || mt == "glm5_next_vision" || mt.contains("glm") ||
             mt.contains("mimo") || mt.contains("muse")) {
    cfg.family = VisionFamily::kGlm4vVision;
    cfg.spatial_merge_size = 2;
    cfg.temporal_patch_size = 2;
  } else if (mt.contains("deepseek") || mt.contains("sam_vit") || mt.contains("clip_vit") ||
             GetUint32(*vobj, "downsample_ratio").value_or(0) > 1) {
    cfg.family = VisionFamily::kDeepSeekOcr2;
    cfg.spatial_merge_size = 1;
    cfg.downsample_ratio = 3;
  }

  // Parse attributes
  if (auto d = GetUint32(*vobj, "depth"); d) {
    cfg.depth = *d;
  } else if (auto nl = GetUint32(*vobj, "num_hidden_layers"); nl) {
    cfg.depth = *nl;
  }

  if (auto hs = GetUint32(*vobj, "hidden_size"); hs) cfg.hidden_size = *hs;
  if (auto is = GetUint32(*vobj, "intermediate_size"); is) cfg.intermediate_size = *is;

  if (auto nh = GetUint32(*vobj, "num_heads"); nh) {
    cfg.num_heads = *nh;
  } else if (auto nah = GetUint32(*vobj, "num_attention_heads"); nah) {
    cfg.num_heads = *nah;
  }

  if (auto hd = GetUint32(*vobj, "head_dim"); hd) {
    cfg.head_dim = *hd;
  } else if (auto ghd = GetUint32(*vobj, "global_head_dim"); ghd) {
    cfg.head_dim = *ghd;
  } else if (cfg.num_heads > 0 && cfg.hidden_size > 0) {
    cfg.head_dim = cfg.hidden_size / cfg.num_heads;
  }

  if (auto ps = GetUint32(*vobj, "patch_size"); ps) {
    cfg.patch_size = *ps;
  } else if (auto sps = GetUint32(*vobj, "spatial_patch_size"); sps) {
    cfg.patch_size = *sps;
  }

  if (auto ic = GetUint32(*vobj, "in_channels"); ic) {
    cfg.in_channels = *ic;
  } else if (auto ich = GetUint32(*vobj, "in_chans"); ich) {
    cfg.in_channels = *ich;
  } else if (auto nc = GetUint32(*vobj, "num_channels"); nc) {
    cfg.in_channels = *nc;
  }

  if (auto ohs = GetUint32(*vobj, "out_hidden_size"); ohs) {
    cfg.out_hidden_size = *ohs;
  } else if (auto pd = GetUint32(*vobj, "projection_dim"); pd) {
    cfg.out_hidden_size = *pd;
  } else if (auto vod = GetUint32(*vobj, "vision_output_dim"); vod) {
    cfg.out_hidden_size = *vod;
  } else if (auto pod = GetUint32(*vobj, "projector_output_dim"); pod) {
    cfg.out_hidden_size = *pod;
  }

  if (auto sms = GetUint32(*vobj, "spatial_merge_size"); sms) cfg.spatial_merge_size = *sms;
  if (auto tps = GetUint32(*vobj, "temporal_patch_size"); tps) cfg.temporal_patch_size = *tps;
  if (auto isz = GetUint32(*vobj, "image_size"); isz) cfg.image_size = *isz;

  if (auto pks = GetUint32(*vobj, "pooling_kernel_size"); pks) cfg.pooling_kernel_size = *pks;
  if (auto dol = GetUint32(*vobj, "default_output_length"); dol) cfg.default_output_length = *dol;

  if (auto psr = GetFloat(*vobj, "pixel_shuffle_ratio"); psr) cfg.pixel_shuffle_ratio = *psr;
  if (auto ds = GetUint32(*vobj, "downsample_ratio"); ds) cfg.downsample_ratio = *ds;

  if (auto mxt = GetUint32(*vobj, "max_tokens"); mxt) {
    cfg.max_tokens = *mxt;
  } else if (auto mit = GetUint32(*vobj, "max_image_tokens"); mit) {
    cfg.max_tokens = *mit;
  }

  if (auto sl = GetFloat(*vobj, "swiglu_limit"); sl) cfg.swiglu_limit = *sl;

  if (auto dsvi = vobj->find("deepstack_visual_indexes"); dsvi && dsvi->is_array()) {
    cfg.deepstack_visual_indexes.clear();
    for (std::size_t i = 0; i < dsvi->size(); ++i) {
      if (auto idx = dsvi->at(i).int64(); idx && *idx >= 0) {
        cfg.deepstack_visual_indexes.push_back(static_cast<std::uint32_t>(*idx));
      }
    }
  }

  if (auto mrs = vobj->find("mrope_section"); mrs && mrs->is_array()) {
    cfg.mrope_sections.clear();
    for (std::size_t i = 0; i < mrs->size(); ++i) {
      if (auto s = mrs->at(i).int64(); s && *s >= 0) {
        cfg.mrope_sections.push_back(static_cast<std::uint32_t>(*s));
      }
    }
  }

  return cfg;
}

ImagePatchGrid ComputeVisionPatchGrid(const VisionEncoderConfig& cfg, std::uint32_t width,
                                      std::uint32_t height) {
  ImagePatchGrid grid;
  grid.orig_width = width;
  grid.orig_height = height;

  const std::uint32_t patch_size = cfg.patch_size > 0 ? cfg.patch_size : 14U;
  std::uint32_t pw = (width + patch_size - 1) / patch_size;
  std::uint32_t ph = (height + patch_size - 1) / patch_size;
  if (pw == 0) pw = 1;
  if (ph == 0) ph = 1;

  const std::uint32_t merge_size = cfg.spatial_merge_size > 0 ? cfg.spatial_merge_size : 1U;
  if (merge_size > 1) {
    if (pw % merge_size != 0) pw += merge_size - (pw % merge_size);
    if (ph % merge_size != 0) ph += merge_size - (ph % merge_size);
  }

  grid.patch_width = pw;
  grid.patch_height = ph;
  grid.raw_patches = pw * ph;
  grid.merged_width = pw / merge_size;
  grid.merged_height = ph / merge_size;
  grid.token_count = grid.merged_width * grid.merged_height;

  if (cfg.family == VisionFamily::kGemma4Vision) {
    if (cfg.default_output_length > 0) {
      grid.token_count = cfg.default_output_length;
    } else if (cfg.pooling_kernel_size > 0) {
      grid.token_count = (grid.raw_patches + cfg.pooling_kernel_size - 1) / cfg.pooling_kernel_size;
    }
  } else if (cfg.family == VisionFamily::kDeepSeekOcr2) {
    const std::uint32_t ds = cfg.downsample_ratio > 0 ? cfg.downsample_ratio : 1U;
    grid.merged_width = (pw + ds - 1) / ds;
    grid.merged_height = (ph + ds - 1) / ds;
    grid.token_count = grid.merged_width * grid.merged_height;
    if (cfg.max_tokens > 0 && grid.token_count > cfg.max_tokens) {
      grid.token_count = cfg.max_tokens;
    }
  } else if (cfg.family == VisionFamily::kLlama4Vision) {
    if (cfg.pixel_shuffle_ratio > 0.0f && cfg.pixel_shuffle_ratio < 1.0f) {
      grid.merged_width =
          static_cast<std::uint32_t>(std::ceil(static_cast<float>(pw) * cfg.pixel_shuffle_ratio));
      grid.merged_height =
          static_cast<std::uint32_t>(std::ceil(static_cast<float>(ph) * cfg.pixel_shuffle_ratio));
      grid.token_count = grid.merged_width * grid.merged_height;
    }
  } else if (cfg.family == VisionFamily::kPixtral) {
    grid.row_break_tokens = grid.merged_height > 0 ? (grid.merged_height - 1U) : 0U;
    grid.image_end_tokens = 1U;
    grid.token_count =
        grid.merged_width * grid.merged_height + grid.row_break_tokens + grid.image_end_tokens;
  }

  return grid;
}

VideoTimestampedGrid ComputeVideoTimestampedGrid(const VisionEncoderConfig& cfg,
                                                 std::uint32_t width, std::uint32_t height,
                                                 double duration_s, double sample_fps) {
  VideoTimestampedGrid vgrid;
  vgrid.duration_s = duration_s;
  vgrid.sample_fps = sample_fps > 0.0 ? sample_fps : 2.0;
  vgrid.frame_count =
      duration_s <= 0.0
          ? 1U
          : std::max(1U, static_cast<std::uint32_t>(std::round(duration_s * vgrid.sample_fps)));

  vgrid.frame_grid = ComputeVisionPatchGrid(cfg, width, height);

  const std::uint32_t temp_patch = cfg.temporal_patch_size > 0 ? cfg.temporal_patch_size : 1U;
  const std::uint32_t temporal_frames = (vgrid.frame_count + temp_patch - 1) / temp_patch;
  vgrid.total_visual_tokens = temporal_frames * vgrid.frame_grid.token_count;

  vgrid.frame_timestamps_s.resize(vgrid.frame_count);
  for (std::uint32_t i = 0; i < vgrid.frame_count; ++i) {
    vgrid.frame_timestamps_s[i] = static_cast<double>(i) / vgrid.sample_fps;
  }

  return vgrid;
}

std::vector<float> ExtractImagePatches2x2(std::span<const float> image_chw, std::uint32_t channels,
                                          std::uint32_t width, std::uint32_t height,
                                          std::uint32_t patch_size) {
  if (patch_size == 0 || width == 0 || height == 0 || channels == 0) return {};
  const std::uint32_t pw = width / patch_size;
  const std::uint32_t ph = height / patch_size;
  const std::size_t patch_pixels = channels * patch_size * patch_size;
  const std::size_t total_patches = static_cast<std::size_t>(pw) * ph;

  std::vector<float> out(total_patches * patch_pixels, 0.0f);

  for (std::uint32_t py = 0; py < ph; ++py) {
    for (std::uint32_t px = 0; px < pw; ++px) {
      const std::size_t patch_idx = static_cast<std::size_t>(py) * pw + px;
      float* dst = out.data() + patch_idx * patch_pixels;

      std::size_t dst_offset = 0;
      for (std::uint32_t c = 0; c < channels; ++c) {
        const float* plane = image_chw.data() + c * width * height;
        for (std::uint32_t dy = 0; dy < patch_size; ++dy) {
          const std::uint32_t y = py * patch_size + dy;
          for (std::uint32_t dx = 0; dx < patch_size; ++dx) {
            const std::uint32_t x = px * patch_size + dx;
            dst[dst_offset++] = plane[y * width + x];
          }
        }
      }
    }
  }
  return out;
}

std::vector<float> SpatialMerge2x2(std::span<const float> raw_patch_tokens, std::uint32_t patch_w,
                                   std::uint32_t patch_h, std::uint32_t hidden_size) {
  const std::uint32_t mw = patch_w / 2U;
  const std::uint32_t mh = patch_h / 2U;
  const std::size_t total_merged = static_cast<std::size_t>(mw) * mh;
  const std::size_t merged_hidden = 4 * static_cast<std::size_t>(hidden_size);

  std::vector<float> out(total_merged * merged_hidden, 0.0f);

  for (std::uint32_t my = 0; my < mh; ++my) {
    for (std::uint32_t mx = 0; mx < mw; ++mx) {
      const std::size_t merged_idx = static_cast<std::size_t>(my) * mw + mx;
      float* dst = out.data() + merged_idx * merged_hidden;

      const std::uint32_t r0 = 2U * my;
      const std::uint32_t r1 = r0 + 1U;
      const std::uint32_t c0 = 2U * mx;
      const std::uint32_t c1 = c0 + 1U;

      const std::size_t idx00 = (static_cast<std::size_t>(r0) * patch_w + c0) * hidden_size;
      const std::size_t idx01 = (static_cast<std::size_t>(r0) * patch_w + c1) * hidden_size;
      const std::size_t idx10 = (static_cast<std::size_t>(r1) * patch_w + c0) * hidden_size;
      const std::size_t idx11 = (static_cast<std::size_t>(r1) * patch_w + c1) * hidden_size;

      std::memcpy(dst, raw_patch_tokens.data() + idx00, hidden_size * sizeof(float));
      std::memcpy(dst + hidden_size, raw_patch_tokens.data() + idx01, hidden_size * sizeof(float));
      std::memcpy(dst + 2 * hidden_size, raw_patch_tokens.data() + idx10,
                  hidden_size * sizeof(float));
      std::memcpy(dst + 3 * hidden_size, raw_patch_tokens.data() + idx11,
                  hidden_size * sizeof(float));
    }
  }
  return out;
}

std::vector<std::uint32_t> BuildInterleavedMRoPE3D(const ImagePatchGrid& grid,
                                                   std::span<const std::uint32_t> mrope_sections,
                                                   std::uint32_t temporal_id,
                                                   std::uint32_t start_position) {
  std::array<std::uint32_t, 3> secs = {24, 20, 20};
  if (mrope_sections.size() >= 3) {
    secs[0] = mrope_sections[0];
    secs[1] = mrope_sections[1];
    secs[2] = mrope_sections[2];
  }
  const std::size_t rot_dim = secs[0] + secs[1] + secs[2];
  const std::size_t token_count = grid.token_count;
  std::vector<std::uint32_t> out(token_count * rot_dim);

  const std::uint32_t mw = grid.merged_width > 0 ? grid.merged_width : 1U;

  for (std::size_t i = 0; i < token_count; ++i) {
    const auto t_pos = start_position + temporal_id;
    const auto h_pos = start_position + static_cast<std::uint32_t>(i / mw);
    const auto w_pos = start_position + static_cast<std::uint32_t>(i % mw);
    std::uint32_t* dst = out.data() + i * rot_dim;

    for (std::uint32_t d = 0; d < rot_dim; ++d) {
      if ((d % 3U) == 1U && d < 3U * secs[1]) {
        dst[d] = h_pos;
      } else if ((d % 3U) == 2U && d < 3U * secs[2]) {
        dst[d] = w_pos;
      } else {
        dst[d] = t_pos;
      }
    }
  }
  return out;
}

std::vector<std::uint32_t> BuildSectionedMRoPE3D(const ImagePatchGrid& grid,
                                                 std::span<const std::uint32_t> mrope_sections,
                                                 std::uint32_t temporal_id,
                                                 std::uint32_t start_position) {
  std::array<std::uint32_t, 3> secs = {24, 20, 20};
  if (mrope_sections.size() >= 3) {
    secs[0] = mrope_sections[0];
    secs[1] = mrope_sections[1];
    secs[2] = mrope_sections[2];
  }
  const std::size_t rot_dim = secs[0] + secs[1] + secs[2];
  const std::size_t token_count = grid.token_count;
  std::vector<std::uint32_t> out(token_count * rot_dim);

  const std::uint32_t mw = grid.merged_width > 0 ? grid.merged_width : 1U;

  for (std::size_t i = 0; i < token_count; ++i) {
    const auto t_pos = start_position + temporal_id;
    const auto h_pos = start_position + static_cast<std::uint32_t>(i / mw);
    const auto w_pos = start_position + static_cast<std::uint32_t>(i % mw);
    std::uint32_t* dst = out.data() + i * rot_dim;

    std::size_t offset = 0;
    for (std::uint32_t d = 0; d < secs[0]; ++d) dst[offset++] = t_pos;
    for (std::uint32_t d = 0; d < secs[1]; ++d) dst[offset++] = h_pos;
    for (std::uint32_t d = 0; d < secs[2]; ++d) dst[offset++] = w_pos;
  }
  return out;
}

std::vector<std::uint32_t> BuildQwenMRopePositions(const ImagePatchGrid& grid,
                                                   std::uint32_t temporal_id,
                                                   std::uint32_t start_position) {
  const std::size_t token_count = grid.token_count;
  std::vector<std::uint32_t> out(3 * token_count);
  const std::uint32_t mw = grid.merged_width > 0 ? grid.merged_width : 1U;

  for (std::size_t i = 0; i < token_count; ++i) {
    out[0 * token_count + i] = start_position + temporal_id;
    out[1 * token_count + i] = start_position + static_cast<std::uint32_t>(i / mw);
    out[2 * token_count + i] = start_position + static_cast<std::uint32_t>(i % mw);
  }
  return out;
}

std::vector<std::uint8_t> BuildGemmaBidirectionalSpanMask(
    std::size_t total_seq_len, std::span<const std::pair<std::size_t, std::size_t>> image_spans,
    std::size_t sliding_window) {
  std::vector<std::uint8_t> mask(total_seq_len * total_seq_len, 0);

  constexpr std::size_t kNoSpan = static_cast<std::size_t>(-1);
  std::vector<std::size_t> token_span(total_seq_len, kNoSpan);
  for (std::size_t s = 0; s < image_spans.size(); ++s) {
    const std::size_t begin = std::min(image_spans[s].first, total_seq_len);
    const std::size_t end = std::min(image_spans[s].second, total_seq_len);
    for (std::size_t idx = begin; idx < end; ++idx) {
      token_span[idx] = s;
    }
  }

  for (std::size_t i = 0; i < total_seq_len; ++i) {
    const std::size_t span_i = token_span[i];
    for (std::size_t j = 0; j < total_seq_len; ++j) {
      const std::size_t span_j = token_span[j];

      if (span_i != kNoSpan && span_i == span_j) {
        const std::size_t dist = (i >= j) ? (i - j) : (j - i);
        if (sliding_window == 0 || dist < sliding_window) {
          mask[i * total_seq_len + j] = 1;
        }
      } else if (j <= i) {
        if (sliding_window == 0 || (i - j) < sliding_window) {
          mask[i * total_seq_len + j] = 1;
        }
      }
    }
  }
  return mask;
}

std::vector<std::size_t> PackDeepSeekNLayoutRowPairs(std::uint32_t patch_w, std::uint32_t patch_h) {
  const std::size_t total = static_cast<std::size_t>(patch_w) * patch_h;
  std::vector<std::size_t> indices;
  indices.reserve(total);

  const std::uint32_t num_pairs = patch_h / 2U;
  for (std::uint32_t p = 0; p < num_pairs; ++p) {
    const std::uint32_t r0 = 2U * p;
    const std::uint32_t r1 = r0 + 1U;
    for (std::uint32_t c = 0; c < patch_w; ++c) {
      indices.push_back(static_cast<std::size_t>(r0) * patch_w + c);
      indices.push_back(static_cast<std::size_t>(r1) * patch_w + c);
    }
  }
  if (patch_h % 2U != 0) {
    const std::uint32_t r_last = patch_h - 1U;
    for (std::uint32_t c = 0; c < patch_w; ++c) {
      indices.push_back(static_cast<std::size_t>(r_last) * patch_w + c);
    }
  }
  return indices;
}

std::expected<bool, std::string> InspectVisionCheckpoint(const std::filesystem::path& dir) {
  std::error_code ec;
  if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
    return std::unexpected(std::format("path '{}' is not an existing directory", dir.string()));
  }

  bool has_vision_config = false;
  const auto cfg_path = dir / "config.json";
  if (std::filesystem::exists(cfg_path, ec)) {
    std::ifstream file(cfg_path);
    if (file.is_open()) {
      std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
      if (auto cfg = ParseVisionEncoderConfig(content); cfg.has_value()) {
        has_vision_config = true;
      }
    }
  }

  // Check model.safetensors.index.json
  const auto index_path = dir / "model.safetensors.index.json";
  if (std::filesystem::exists(index_path, ec)) {
    std::ifstream file(index_path);
    if (file.is_open()) {
      std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
      if (auto doc = base::json::Parse(content); doc.has_value()) {
        if (auto wm = doc->root().find("weight_map"); wm && wm->is_object()) {
          for (std::size_t i = 0; i < wm->size(); ++i) {
            const auto key = wm->key(i);
            if (key.contains("visual") || key.contains("vision") || key.contains("embed_vision")) {
              return true;
            }
          }
        }
      }
    }
  }

  // Check *.safetensors headers
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (entry.is_regular_file(ec) && entry.path().extension() == ".safetensors") {
      if (auto st = base::ReadSafetensorsFileHeader(entry.path().string()); st.has_value()) {
        for (const auto& th : st->tensors) {
          if (th.name.contains("visual") || th.name.contains("vision") ||
              th.name.contains("embed_vision")) {
            return true;
          }
        }
      }
    } else if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf") {
      const auto fname = entry.path().filename().string();
      if (fname.contains("mmproj") || fname.contains("vision")) {
        return true;
      }
    }
  }

  return has_vision_config;
}

// ----------------------------------------- gemma-4 vision tower & adapter IR

std::expected<Gemma4VisionLayerWeights, std::string> LoadGemma4VisionSafetensors(
    std::string_view path, std::uint32_t layer_index) {
  std::ifstream ifs{std::string(path), std::ios::binary};
  if (!ifs.is_open()) {
    return std::unexpected(std::format("failed to open safetensors file: {}", path));
  }

  std::uint64_t header_len = 0;
  ifs.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
  if (!ifs || header_len == 0 || header_len > 64ULL * 1024ULL * 1024ULL) {
    return std::unexpected("invalid safetensors header length");
  }

  std::string header_json(header_len, '\0');
  ifs.read(header_json.data(), static_cast<std::streamsize>(header_len));
  if (!ifs) {
    return std::unexpected("failed to read safetensors header JSON");
  }

  auto doc = base::json::Parse(header_json);
  if (!doc || !doc->root().is_object()) {
    return std::unexpected("failed to parse safetensors header JSON");
  }

  const std::uint64_t data_base = sizeof(header_len) + header_len;
  const auto root = doc->root();

  Gemma4VisionLayerWeights w;
  const std::string prefix = std::format("model.vision_tower.encoder.layers.{}.", layer_index);

  const std::uint64_t patch_proj_shape[2] = {w.hidden_size, w.patch_dim};
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root,
                                        "model.vision_tower.patch_embedder.input_proj.weight",
                                        patch_proj_shape, w.input_proj_weight);
      !r) {
    return std::unexpected(r.error());
  }

  const std::uint64_t pos_tab_shape[3] = {2, w.max_position_buckets, w.hidden_size};
  if (auto r = ReadSafetensorsTensorF32(
          ifs, data_base, root, "model.vision_tower.patch_embedder.position_embedding_table",
          pos_tab_shape, w.position_embedding_table);
      !r) {
    return std::unexpected(r.error());
  }

  const std::uint64_t hidden_1d[1] = {w.hidden_size};
  const std::uint64_t head_1d[1] = {w.head_dim};
  const std::uint64_t attn_2d[2] = {w.hidden_size, w.hidden_size};
  const std::uint64_t mlp_up_2d[2] = {w.intermediate_size, w.hidden_size};
  const std::uint64_t mlp_down_2d[2] = {w.hidden_size, w.intermediate_size};
  const std::uint64_t adapter_2d[2] = {w.out_hidden_size, w.hidden_size};

  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, prefix + "input_layernorm.weight",
                                        hidden_1d, w.input_layernorm_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, prefix + "self_attn.q_proj.linear.weight",
                                   attn_2d, w.q_proj_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, prefix + "self_attn.k_proj.linear.weight",
                                   attn_2d, w.k_proj_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, prefix + "self_attn.v_proj.linear.weight",
                                   attn_2d, w.v_proj_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, prefix + "self_attn.o_proj.linear.weight",
                                   attn_2d, w.o_proj_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, prefix + "self_attn.q_norm.weight",
                                        head_1d, w.q_norm_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, prefix + "self_attn.k_norm.weight",
                                        head_1d, w.k_norm_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, prefix + "post_attention_layernorm.weight",
                                   hidden_1d, w.post_attention_layernorm_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root,
                                        prefix + "pre_feedforward_layernorm.weight", hidden_1d,
                                        w.pre_feedforward_layernorm_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, prefix + "mlp.gate_proj.linear.weight",
                                   mlp_up_2d, w.gate_proj_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, prefix + "mlp.up_proj.linear.weight",
                                        mlp_up_2d, w.up_proj_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, prefix + "mlp.down_proj.linear.weight",
                                   mlp_down_2d, w.down_proj_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root,
                                        prefix + "post_feedforward_layernorm.weight", hidden_1d,
                                        w.post_feedforward_layernorm_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root,
                                        "model.embed_vision.embedding_projection.weight",
                                        adapter_2d, w.embedding_projection_weight);
      !r) {
    return std::unexpected(r.error());
  }

  return w;
}

}  // namespace llmp::model
