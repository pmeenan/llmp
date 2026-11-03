// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Test-only video and image diffusion config inspectors, latent/schedule/cohort
// reference helpers, and raw safetensors loader for unit tests (D-009, D-107, D-128).

#ifndef LLMP_TESTS_SUPPORT_VIDEO_PIPELINE_H_
#define LLMP_TESTS_SUPPORT_VIDEO_PIPELINE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/video_pipeline.h"

namespace llmp::model {

// ---------------------------------------------------------------- ming-image

struct MingImageCompositionInfo {
  std::uint32_t dit_dim = 3840;
  std::uint32_t dit_layers = 30;
  std::uint32_t dit_refiner_layers = 2;
  std::uint32_t dit_heads = 30;
  std::uint32_t patch_size = 2;
  std::uint32_t latent_channels = 16;
  std::uint32_t cap_feat_dim = 2560;
  std::array<std::uint32_t, 3> axes_dims{32, 48, 48};
  std::array<std::uint32_t, 3> axes_lens{20480, 512, 512};
  double rope_theta = 256.0;
  std::vector<std::uint32_t> selected_mllm_layers{5, 12, 20};
  std::uint32_t connector_layers = 28;
  std::uint32_t connector_hidden = 1536;
  std::uint32_t vae_input_channels = 4;
  std::uint32_t vae_z_dim = 16;
  double vae_scaling_factor = 8.0064;
  double scheduler_shift = 6.0;
  std::uint32_t default_steps = 12;
  double default_cfg = 1.0;
};

std::expected<MingImageCompositionInfo, std::string> InspectMingImageDirectory(
    const std::filesystem::path& root);

std::expected<std::vector<double>, std::string> ComputeMingFlowMatchSchedule(std::uint32_t steps,
                                                                             double shift = 6.0);

// ----------------------------------------------------------------- minimax-h3

struct MiniMaxH3ConfigInfo {
  std::uint32_t hidden_size = 5376;
  std::uint32_t num_layers = 50;
  std::uint32_t refiner_layers = 2;
  std::uint32_t num_heads = 56;
  std::uint32_t head_dim = 128;
  std::uint32_t ffn_hidden_size = 14336;
  std::uint32_t video_latent_channels = 24;
  std::uint32_t audio_latent_channels = 32;
  std::array<std::uint32_t, 3> patch_size{1, 2, 2};
  std::uint32_t text_dim = 5120;
  std::uint32_t adaln_out_features = 96768;
  std::uint32_t vae_clip_length = 17;
  std::uint32_t vae_token_drop = 3;
  std::uint32_t audio_sample_rate = 32000;
  std::uint32_t audio_output_channels = 2;
  std::vector<float> video_latents_mean;
  std::vector<float> video_latents_std;
  std::vector<float> audio_latents_mean;
  std::vector<float> audio_latents_std;
};

std::expected<MiniMaxH3ConfigInfo, std::string> InspectMiniMaxH3Directory(
    const std::filesystem::path& root);

struct VideoLatentGrid {
  std::uint32_t frames = 0;
  std::uint32_t height = 0;
  std::uint32_t width = 0;
  std::uint32_t latent_t = 0;
  std::uint32_t latent_h = 0;
  std::uint32_t latent_w = 0;
  std::uint32_t video_tokens = 0;
  std::uint32_t audio_tokens = 0;
  std::uint32_t total_stream_tokens = 0;
};

std::expected<VideoLatentGrid, std::string> ComputeMiniMaxH3LatentGrid(std::uint32_t width,
                                                                       std::uint32_t height,
                                                                       std::uint32_t num_frames,
                                                                       std::uint32_t fps = 24,
                                                                       bool include_audio = true);

// ---------------------------------------------------- phase cohort & batching

struct DiffusionPhaseRequest {
  std::uint64_t request_id = 0;
  std::string model_id;
  std::uint32_t width = 1024;
  std::uint32_t height = 1024;
  std::uint32_t steps = 12;
  double guidance_scale = 1.0;
  std::uint64_t seed = 0;
  bool is_edit = false;
  bool cancelled = false;
  std::vector<float> latents;
};

std::vector<float> InitializeRequestLatents(std::uint64_t seed, std::size_t count);

class DiffusionPhaseCohort {
 public:
  DiffusionPhaseCohort() = default;

  void AddRequest(DiffusionPhaseRequest request);
  const DiffusionPhaseRequest* FindRequest(std::uint64_t request_id) const;
  DiffusionPhaseRequest* FindRequest(std::uint64_t request_id);

  bool CancelRequest(std::uint64_t request_id);

  std::vector<DiffusionPhaseRequest> ActiveRequests() const;
  std::vector<std::vector<std::uint64_t>> GroupCompatiblePhaseRequests() const;

  using VelocityFn =
      std::function<std::vector<float>(const DiffusionPhaseRequest& req, double sigma)>;
  std::expected<std::size_t, std::string> StepEuler(
      const std::vector<std::uint64_t>& group_request_ids, double sigma_curr, double sigma_next,
      VelocityFn velocity_fn);

  std::size_t Size() const;
  std::size_t ActiveCount() const;
  std::size_t CancelledCount() const;

 private:
  std::vector<DiffusionPhaseRequest> requests_;
  std::size_t cancelled_count_ = 0;
};

// ------------------------------------------------ ltx-2.5 safetensors loader

std::expected<Ltx25VideoVaeStageWeights, std::string> LoadLtx25VideoVaeStageSafetensors(
    std::string_view path);

}  // namespace llmp::model

#endif  // LLMP_TESTS_SUPPORT_VIDEO_PIPELINE_H_
