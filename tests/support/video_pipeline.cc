// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/video_pipeline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "base/json.h"
#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/verify.h"
#include "kernels/reference/exec.h"

namespace llmp::model {

namespace {

std::expected<std::string, std::string> ReadFile(const std::filesystem::path& p) {
  std::ifstream file(p);
  if (!file.is_open()) {
    return std::unexpected("failed to open file: " + p.string());
  }
  std::stringstream ss;
  ss << file.rdbuf();
  return ss.str();
}

inline std::uint64_t SplitMix64(std::uint64_t& state) {
  std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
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

// ---------------------------------------------------------------- ming-image

std::expected<MingImageCompositionInfo, std::string> InspectMingImageDirectory(
    const std::filesystem::path& root) {
  if (!std::filesystem::exists(root) || !std::filesystem::is_directory(root)) {
    return std::unexpected("Ming-Image root directory does not exist: " + root.string());
  }

  MingImageCompositionInfo info;

  // 1. Transformer config
  const auto tf_path = root / "transformer" / "config.json";
  auto tf_text = ReadFile(tf_path);
  if (!tf_text) {
    return std::unexpected("missing transformer config: " + tf_text.error());
  }
  auto tf_doc = base::json::Parse(*tf_text);
  if (!tf_doc) {
    return std::unexpected("error parsing transformer config: " + tf_doc.error().ToString());
  }
  auto tf_root = tf_doc->root();
  if (!tf_root.is_object()) {
    return std::unexpected("transformer config root must be object");
  }
  if (auto v = tf_root.find("dim"); v && v->int64()) {
    info.dit_dim = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("n_layers"); v && v->int64()) {
    info.dit_layers = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("n_refiner_layers"); v && v->int64()) {
    info.dit_refiner_layers = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("n_heads"); v && v->int64()) {
    info.dit_heads = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("patch_size"); v && v->int64()) {
    info.patch_size = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("in_channels"); v && v->int64()) {
    info.latent_channels = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("cap_feat_dim"); v && v->int64()) {
    info.cap_feat_dim = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("rope_theta"); v && v->float64()) {
    info.rope_theta = *v->float64();
  }
  if (auto arr = tf_root.find("axes_dims"); arr && arr->is_array()) {
    for (std::size_t i = 0; i < std::min<std::size_t>(3, arr->size()); ++i) {
      if (auto item = arr->at(i).int64()) {
        info.axes_dims[i] = static_cast<std::uint32_t>(*item);
      }
    }
  }
  if (auto arr = tf_root.find("axes_lens"); arr && arr->is_array()) {
    for (std::size_t i = 0; i < std::min<std::size_t>(3, arr->size()); ++i) {
      if (auto item = arr->at(i).int64()) {
        info.axes_lens[i] = static_cast<std::uint32_t>(*item);
      }
    }
  }

  // 2. MLLM config
  const auto mllm_path = root / "mllm" / "config.json";
  auto mllm_text = ReadFile(mllm_path);
  if (!mllm_text) {
    return std::unexpected("missing mllm config: " + mllm_text.error());
  }
  auto mllm_doc = base::json::Parse(*mllm_text);
  if (!mllm_doc) {
    return std::unexpected("error parsing mllm config: " + mllm_doc.error().ToString());
  }
  auto mllm_root = mllm_doc->root();
  if (auto mt = mllm_root.find("model_type"); mt && mt->is_string()) {
    if (mt->string() != "bailingmm_moe_v2_lite") {
      return std::unexpected("unexpected mllm model_type: " + std::string(mt->string()));
    }
  }
  if (auto arr = mllm_root.find("selected_hidden_state_layers"); arr && arr->is_array()) {
    info.selected_mllm_layers.clear();
    for (std::size_t i = 0; i < arr->size(); ++i) {
      if (auto item = arr->at(i).int64()) {
        info.selected_mllm_layers.push_back(static_cast<std::uint32_t>(*item));
      }
    }
  } else if (auto arr2 = mllm_root.find("selected_mllm_layers"); arr2 && arr2->is_array()) {
    info.selected_mllm_layers.clear();
    for (std::size_t i = 0; i < arr2->size(); ++i) {
      if (auto item = arr2->at(i).int64()) {
        info.selected_mllm_layers.push_back(static_cast<std::uint32_t>(*item));
      }
    }
  }

  // 3. Connector config
  const auto conn_path = root / "connector" / "config.json";
  auto conn_text = ReadFile(conn_path);
  if (!conn_text) {
    return std::unexpected("missing connector config: " + conn_text.error());
  }
  auto conn_doc = base::json::Parse(*conn_text);
  if (!conn_doc) {
    return std::unexpected("error parsing connector config: " + conn_doc.error().ToString());
  }
  auto conn_root = conn_doc->root();
  if (auto v = conn_root.find("num_hidden_layers"); v && v->int64()) {
    info.connector_layers = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = conn_root.find("hidden_size"); v && v->int64()) {
    info.connector_hidden = static_cast<std::uint32_t>(*v->int64());
  }

  // 4. MLP config
  const auto mlp_path = root / "mlp" / "config.json";
  auto mlp_text = ReadFile(mlp_path);
  if (!mlp_text) {
    return std::unexpected("missing mlp config: " + mlp_text.error());
  }

  // 5. VAE config
  const auto vae_path = root / "vae" / "config.json";
  auto vae_text = ReadFile(vae_path);
  if (!vae_text) {
    return std::unexpected("missing vae config: " + vae_text.error());
  }
  auto vae_doc = base::json::Parse(*vae_text);
  if (!vae_doc) {
    return std::unexpected("error parsing vae config: " + vae_doc.error().ToString());
  }
  auto vae_root = vae_doc->root();
  if (auto v = vae_root.find("input_channels"); v && v->int64()) {
    info.vae_input_channels = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = vae_root.find("z_dim"); v && v->int64()) {
    info.vae_z_dim = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = vae_root.find("scaling_factor"); v && v->float64()) {
    info.vae_scaling_factor = *v->float64();
  }

  // 6. Scheduler config
  const auto sched_path = root / "scheduler" / "scheduler_config.json";
  auto sched_text = ReadFile(sched_path);
  if (!sched_text) {
    return std::unexpected("missing scheduler config: " + sched_text.error());
  }
  auto sched_doc = base::json::Parse(*sched_text);
  if (!sched_doc) {
    return std::unexpected("error parsing scheduler config: " + sched_doc.error().ToString());
  }
  auto sched_root = sched_doc->root();
  if (auto v = sched_root.find("shift"); v && v->float64()) {
    info.scheduler_shift = *v->float64();
  }

  return info;
}

std::expected<std::vector<double>, std::string> ComputeMingFlowMatchSchedule(std::uint32_t steps,
                                                                             double shift) {
  if (steps == 0) {
    return std::unexpected("steps must be > 0");
  }
  if (shift <= 0.0 || !std::isfinite(shift)) {
    return std::unexpected("shift must be positive and finite");
  }

  std::vector<double> sigmas(steps + 1);
  for (std::uint32_t i = 0; i <= steps; ++i) {
    const double t = 1.0 - (static_cast<double>(i) / static_cast<double>(steps));
    const double denom = 1.0 + (shift - 1.0) * t;
    sigmas[i] = (shift * t) / denom;
  }
  return sigmas;
}

// ----------------------------------------------------------------- minimax-h3

std::expected<MiniMaxH3ConfigInfo, std::string> InspectMiniMaxH3Directory(
    const std::filesystem::path& root) {
  if (!std::filesystem::exists(root) || !std::filesystem::is_directory(root)) {
    return std::unexpected("MiniMax-H3 root directory does not exist: " + root.string());
  }

  MiniMaxH3ConfigInfo info;

  // 1. Transformer config
  std::filesystem::path tf_path = root / "FL2VA" / "transformer" / "config.json";
  if (!std::filesystem::exists(tf_path)) {
    tf_path = root / "transformer" / "config.json";
  }
  auto tf_text = ReadFile(tf_path);
  if (!tf_text) {
    return std::unexpected("missing MiniMax-H3 transformer config: " + tf_text.error());
  }
  auto tf_doc = base::json::Parse(*tf_text);
  if (!tf_doc) {
    return std::unexpected("error parsing transformer config: " + tf_doc.error().ToString());
  }
  auto tf_root = tf_doc->root();
  if (auto v = tf_root.find("hidden_size"); v && v->int64()) {
    info.hidden_size = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("num_layers"); v && v->int64()) {
    info.num_layers = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("token_refiner_num_layers"); v && v->int64()) {
    info.refiner_layers = static_cast<std::uint32_t>(*v->int64());
  } else if (auto v2 = tf_root.find("refiner_layers"); v2 && v2->int64()) {
    info.refiner_layers = static_cast<std::uint32_t>(*v2->int64());
  }
  if (auto v = tf_root.find("num_attention_heads"); v && v->int64()) {
    info.num_heads = static_cast<std::uint32_t>(*v->int64());
  } else if (auto v2 = tf_root.find("num_heads"); v2 && v2->int64()) {
    info.num_heads = static_cast<std::uint32_t>(*v2->int64());
  }
  if (auto v = tf_root.find("attention_head_dim"); v && v->int64()) {
    info.head_dim = static_cast<std::uint32_t>(*v->int64());
  } else if (auto v2 = tf_root.find("head_dim"); v2 && v2->int64()) {
    info.head_dim = static_cast<std::uint32_t>(*v2->int64());
  }
  if (auto v = tf_root.find("ffn_hidden_size"); v && v->int64()) {
    info.ffn_hidden_size = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("latents_dim"); v && v->int64()) {
    info.video_latent_channels = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("audio_latents_dim"); v && v->int64()) {
    info.audio_latent_channels = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("text_dim"); v && v->int64()) {
    info.text_dim = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = tf_root.find("adaln_out_features"); v && v->int64()) {
    info.adaln_out_features = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto arr = tf_root.find("patch_size"); arr && arr->is_array()) {
    for (std::size_t i = 0; i < std::min<std::size_t>(3, arr->size()); ++i) {
      if (auto item = arr->at(i).int64()) {
        info.patch_size[i] = static_cast<std::uint32_t>(*item);
      }
    }
  }

  // 2. Video VAE config
  std::filesystem::path vvae_path = root / "FL2VA" / "video_vae" / "config.json";
  if (!std::filesystem::exists(vvae_path)) {
    vvae_path = root / "video_vae" / "config.json";
  }
  if (!std::filesystem::exists(vvae_path)) {
    vvae_path = root / "vae" / "config.json";
  }
  auto vvae_text = ReadFile(vvae_path);
  if (!vvae_text) {
    return std::unexpected("missing MiniMax-H3 video VAE config: " + vvae_text.error());
  }
  auto vvae_doc = base::json::Parse(*vvae_text);
  if (!vvae_doc) {
    return std::unexpected("error parsing video VAE config: " + vvae_doc.error().ToString());
  }
  auto vvae_root = vvae_doc->root();
  if (auto v = vvae_root.find("latent_channels"); v && v->int64()) {
    info.video_latent_channels = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = vvae_root.find("vae_clip_length"); v && v->int64()) {
    info.vae_clip_length = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = vvae_root.find("vae_token_drop"); v && v->int64()) {
    info.vae_token_drop = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto arr = vvae_root.find("latents_mean"); arr && arr->is_array()) {
    info.video_latents_mean.clear();
    for (std::size_t i = 0; i < arr->size(); ++i) {
      if (auto item = arr->at(i).float64()) {
        info.video_latents_mean.push_back(static_cast<float>(*item));
      }
    }
  }
  if (auto arr = vvae_root.find("latents_std"); arr && arr->is_array()) {
    info.video_latents_std.clear();
    for (std::size_t i = 0; i < arr->size(); ++i) {
      if (auto item = arr->at(i).float64()) {
        info.video_latents_std.push_back(static_cast<float>(*item));
      }
    }
  }

  // 3. Audio VAE config
  std::filesystem::path avae_path = root / "FL2VA" / "audio_vae" / "config.json";
  if (!std::filesystem::exists(avae_path)) {
    avae_path = root / "audio_vae" / "config.json";
  }
  auto avae_text = ReadFile(avae_path);
  if (!avae_text) {
    return std::unexpected("missing MiniMax-H3 audio VAE config: " + avae_text.error());
  }
  auto avae_doc = base::json::Parse(*avae_text);
  if (!avae_doc) {
    return std::unexpected("error parsing audio VAE config: " + avae_doc.error().ToString());
  }
  auto avae_root = avae_doc->root();
  if (auto v = avae_root.find("latent_channels"); v && v->int64()) {
    info.audio_latent_channels = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = avae_root.find("output_channel"); v && v->int64()) {
    info.audio_output_channels = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto v = avae_root.find("sample_rate"); v && v->int64()) {
    info.audio_sample_rate = static_cast<std::uint32_t>(*v->int64());
  }
  if (auto arr = avae_root.find("latents_mean"); arr && arr->is_array()) {
    info.audio_latents_mean.clear();
    for (std::size_t i = 0; i < arr->size(); ++i) {
      if (auto item = arr->at(i).float64()) {
        info.audio_latents_mean.push_back(static_cast<float>(*item));
      }
    }
  }
  if (auto arr = avae_root.find("latents_std"); arr && arr->is_array()) {
    info.audio_latents_std.clear();
    for (std::size_t i = 0; i < arr->size(); ++i) {
      if (auto item = arr->at(i).float64()) {
        info.audio_latents_std.push_back(static_cast<float>(*item));
      }
    }
  }

  // 4. Text encoder config
  std::filesystem::path te_path = root / "FL2VA" / "text_encoder" / "config.json";
  if (!std::filesystem::exists(te_path)) {
    te_path = root / "text_encoder" / "config.json";
  }
  auto te_text = ReadFile(te_path);
  if (!te_text) {
    return std::unexpected("missing MiniMax-H3 text encoder config: " + te_text.error());
  }

  return info;
}

std::expected<VideoLatentGrid, std::string> ComputeMiniMaxH3LatentGrid(std::uint32_t width,
                                                                       std::uint32_t height,
                                                                       std::uint32_t num_frames,
                                                                       std::uint32_t fps,
                                                                       bool include_audio) {
  if (num_frames < 1) {
    return std::unexpected("num_frames must be >= 1");
  }
  if (width == 0 || height == 0) {
    return std::unexpected("width and height must be > 0");
  }
  if (width % 32 != 0 || height % 32 != 0) {
    return std::unexpected("width and height must be divisible by 32");
  }
  if (include_audio && fps == 0) {
    return std::unexpected("fps must be > 0 when audio is included");
  }

  VideoLatentGrid grid;
  grid.frames = num_frames;
  grid.width = width;
  grid.height = height;

  // Temporal downsampling: 1 + (num_frames - 1) / 4
  grid.latent_t = 1 + (num_frames - 1) / 4;

  // Spatial VAE downsampling: 16x (H3-VisualVAE f16t4d24)
  grid.latent_h = height / 16;
  grid.latent_w = width / 16;

  // Effective token spatial downsampling: 32x (16x VAE * 1x2x2 patchify)
  grid.video_tokens = grid.latent_t * (height / 32) * (width / 32);

  if (include_audio) {
    const double duration_seconds = static_cast<double>(num_frames) / static_cast<double>(fps);
    grid.audio_tokens = static_cast<std::uint32_t>(std::ceil(duration_seconds * 40.0));
  } else {
    grid.audio_tokens = 0;
  }

  grid.total_stream_tokens = grid.video_tokens + grid.audio_tokens;
  return grid;
}

// ---------------------------------------------------- phase cohort & batching

std::vector<float> InitializeRequestLatents(std::uint64_t seed, std::size_t count) {
  std::vector<float> latents;
  latents.reserve(count);
  std::uint64_t rng_state = seed;
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kInv = 1.0 / 9007199254740992.0;

  while (latents.size() < count) {
    const std::uint64_t r1 = SplitMix64(rng_state);
    const std::uint64_t r2 = SplitMix64(rng_state);
    const double u1 = ((r1 >> 11) + 0.5) * kInv;
    const double u2 = ((r2 >> 11) + 0.5) * kInv;

    const double radius = std::sqrt(-2.0 * std::log(u1));
    const double theta = 2.0 * kPi * u2;
    const double z0 = radius * std::cos(theta);
    const double z1 = radius * std::sin(theta);

    latents.push_back(static_cast<float>(z0));
    if (latents.size() < count) {
      latents.push_back(static_cast<float>(z1));
    }
  }
  return latents;
}

void DiffusionPhaseCohort::AddRequest(DiffusionPhaseRequest request) {
  requests_.push_back(std::move(request));
}

const DiffusionPhaseRequest* DiffusionPhaseCohort::FindRequest(std::uint64_t request_id) const {
  for (const auto& req : requests_) {
    if (req.request_id == request_id) {
      return &req;
    }
  }
  return nullptr;
}

DiffusionPhaseRequest* DiffusionPhaseCohort::FindRequest(std::uint64_t request_id) {
  for (auto& req : requests_) {
    if (req.request_id == request_id) {
      return &req;
    }
  }
  return nullptr;
}

bool DiffusionPhaseCohort::CancelRequest(std::uint64_t request_id) {
  for (auto it = requests_.begin(); it != requests_.end(); ++it) {
    if (it->request_id == request_id) {
      requests_.erase(it);
      ++cancelled_count_;
      return true;
    }
  }
  return false;
}

std::vector<DiffusionPhaseRequest> DiffusionPhaseCohort::ActiveRequests() const {
  std::vector<DiffusionPhaseRequest> active;
  for (const auto& req : requests_) {
    if (!req.cancelled) {
      active.push_back(req);
    }
  }
  return active;
}

std::vector<std::vector<std::uint64_t>> DiffusionPhaseCohort::GroupCompatiblePhaseRequests() const {
  using GroupKey =
      std::tuple<std::string, std::uint32_t, std::uint32_t, std::uint32_t, std::uint64_t, bool>;

  std::vector<std::pair<GroupKey, std::vector<std::uint64_t>>> groups;

  for (const auto& req : requests_) {
    if (req.cancelled) continue;

    const std::uint64_t guidance_bits = std::bit_cast<std::uint64_t>(req.guidance_scale);
    GroupKey key{req.model_id, req.width, req.height, req.steps, guidance_bits, req.is_edit};

    bool found = false;
    for (auto& [gkey, ids] : groups) {
      if (gkey == key) {
        ids.push_back(req.request_id);
        found = true;
        break;
      }
    }
    if (!found) {
      groups.push_back({key, {req.request_id}});
    }
  }

  std::vector<std::vector<std::uint64_t>> result;
  result.reserve(groups.size());
  for (auto& [gkey, ids] : groups) {
    result.push_back(std::move(ids));
  }
  return result;
}

std::expected<std::size_t, std::string> DiffusionPhaseCohort::StepEuler(
    const std::vector<std::uint64_t>& group_request_ids, double sigma_curr, double sigma_next,
    VelocityFn velocity_fn) {
  if (!velocity_fn) {
    return std::unexpected("StepEuler requires a non-null velocity_fn");
  }
  const double d_sigma = sigma_next - sigma_curr;
  std::size_t stepped = 0;
  for (std::uint64_t id : group_request_ids) {
    auto* req = FindRequest(id);
    if (!req || req->cancelled || req->latents.empty()) {
      continue;
    }

    std::vector<float> v = velocity_fn(*req, sigma_curr);
    if (v.size() != req->latents.size()) {
      return std::unexpected("velocity_fn output size (" + std::to_string(v.size()) +
                             ") does not match request latents size (" +
                             std::to_string(req->latents.size()) + ")");
    }
    for (std::size_t i = 0; i < req->latents.size(); ++i) {
      req->latents[i] += static_cast<float>(d_sigma * static_cast<double>(v[i]));
    }
    ++stepped;
  }
  return stepped;
}

std::size_t DiffusionPhaseCohort::Size() const { return requests_.size(); }

std::size_t DiffusionPhaseCohort::ActiveCount() const {
  std::size_t count = 0;
  for (const auto& req : requests_) {
    if (!req.cancelled) ++count;
  }
  return count;
}

std::size_t DiffusionPhaseCohort::CancelledCount() const { return cancelled_count_; }

// ------------------------------------------------ ltx-2.5 video vae stage IR

std::expected<Ltx25VideoVaeStageWeights, std::string> LoadLtx25VideoVaeStageSafetensors(
    std::string_view path) {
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

  Ltx25VideoVaeStageWeights w;
  const std::uint64_t conv_in_w_shape[2] = {w.hidden_size, w.latent_channels};
  const std::uint64_t hidden_1d[1] = {w.hidden_size};
  const std::uint64_t qkv_w_shape[2] = {3ULL * w.hidden_size, w.hidden_size};
  const std::uint64_t qkv_b_shape[1] = {3ULL * w.hidden_size};
  const std::uint64_t head_1d[1] = {w.head_dim};
  const std::uint64_t proj_w_shape[2] = {w.hidden_size, w.hidden_size};
  const std::uint64_t mlp_up_shape[2] = {w.intermediate_size, w.hidden_size};
  const std::uint64_t mlp_down_shape[2] = {w.hidden_size, w.intermediate_size};

  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.conv_in.weight",
                                        conv_in_w_shape, w.conv_in_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.conv_in.bias", hidden_1d,
                                        w.conv_in_bias);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.det_stages.0.0.norm1.weight",
                                        hidden_1d, w.norm1_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.det_stages.0.0.attn.qkv.weight",
                                   qkv_w_shape, w.qkv_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(
          ifs, data_base, root, "decoder.det_stages.0.0.attn.qkv.bias", qkv_b_shape, w.qkv_bias);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root,
                                        "decoder.det_stages.0.0.attn.q_norm.weight", head_1d,
                                        w.q_norm_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root,
                                        "decoder.det_stages.0.0.attn.k_norm.weight", head_1d,
                                        w.k_norm_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.det_stages.0.0.attn.proj.weight",
                                   proj_w_shape, w.proj_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(
          ifs, data_base, root, "decoder.det_stages.0.0.attn.proj.bias", hidden_1d, w.proj_bias);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.det_stages.0.0.norm2.weight",
                                        hidden_1d, w.norm2_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.det_stages.0.0.mlp.w_gate.weight",
                                   mlp_up_shape, w.w_gate_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.det_stages.0.0.mlp.w_up.weight",
                                   mlp_up_shape, w.w_up_weight);
      !r) {
    return std::unexpected(r.error());
  }
  if (auto r =
          ReadSafetensorsTensorF32(ifs, data_base, root, "decoder.det_stages.0.0.mlp.w_down.weight",
                                   mlp_down_shape, w.w_down_weight);
      !r) {
    return std::unexpected(r.error());
  }

  return w;
}

}  // namespace llmp::model
