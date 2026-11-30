// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Video pipeline adapter over shared staged spatial execution (D-107).
// Stages text encoder, dual-modality flow denoiser and ViT3D VAE decoder
// sequentially through engine::StagedExecution so only one component's
// weights and activations are resident at a time.

#ifndef LLMP_RUNTIME_ENGINE_VIDEO_H_
#define LLMP_RUNTIME_ENGINE_VIDEO_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "config/node_config.h"
#include "engine/paged_node.h"
#include "engine/staged_execution.h"
#include "kernels/common/lower.h"
#include "runtime/serving.h"

namespace llmp::runtime {

// One video generation request for EngineVideo::Generate.
struct VideoGenerationInput {
  std::string_view prompt;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t num_frames = 0;
  std::uint32_t fps = 24;
  std::uint32_t num_inference_steps = 30;
  std::optional<std::uint64_t> seed = std::nullopt;  // NOLINT(readability-redundant-member-init)
  // Optional reference image for I2V: raw encoded PNG/JPEG bytes (decoded,
  // resized to target WxH, ImageNet-normalized, and encoded through
  // MiniMaxH3VideoEncoder3d when condition_video_latents is empty).
  bool has_reference_image = false;
  std::span<const std::uint8_t> reference_image{};  // NOLINT(readability-redundant-member-init)
  std::uint64_t keyframe_encode_seed = 42ULL;
  // Optional pre-encoded normalized first-frame keyframe latent for FL2VA I2V
  // conditioning: CTHW [24, 1, H_lat, W_lat] F32 from AutoencoderKLMiniMaxH3.encode.
  std::span<const float> condition_video_latents{};  // NOLINT(readability-redundant-member-init)
  // Optional noise for FL2VA keyframe conditioning augmentation (same size as
  // condition_video_latents); drawn from seed when empty.
  std::span<const float> condition_video_noise{};  // NOLINT(readability-redundant-member-init)
  float keyframe_noise_aug = 0.999f;
  // Optional deterministic noise overrides for matched-noise verification:
  // init_video_noise: CTHW [24, T_lat, H_lat, W_lat] F32.
  // init_audio_noise: [N_audio, 32] row-major F32.
  std::span<const float> init_video_noise{};  // NOLINT(readability-redundant-member-init)
  std::span<const float> init_audio_noise{};  // NOLINT(readability-redundant-member-init)
  // Optional diagnostic output sinks (non-null only in verification tests).
  std::vector<std::uint8_t>* out_rgb24 = nullptr;
  std::vector<float>* out_prompt_embeds = nullptr;
  std::vector<float>* out_denoised_video_latents = nullptr;
  std::vector<float>* out_condition_video_latents = nullptr;
};

struct VideoGenerationOutput {
  std::vector<std::byte> mp4_bytes;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t num_frames = 0;
  std::uint32_t fps = 24;
};

class StagedVideo final : public Served {
 public:
  StagedVideo(engine::PagedNode& node, const config::ModelEntry& entry,
              const ModelSettings& settings, int index, std::filesystem::path store,
              std::string composition_id, std::uint64_t startup_cap);
  StagedVideo(const StagedVideo&) = delete;
  StagedVideo& operator=(const StagedVideo&) = delete;
  StagedVideo(StagedVideo&&) = delete;
  StagedVideo& operator=(StagedVideo&&) = delete;
  ~StagedVideo() override;

  bool llm() const override { return false; }
  engine::PagedModel& paged() override;
  bool has_paged() const override { return execution_ && execution_->has_state(); }
  Status Setup() override;
  void set_log(std::function<void(std::string_view)> log);
  Status Register() override;
  Status Bind() override;
  std::uint64_t activations_needed() const override;
  std::uint64_t pool_needed() const override;
  std::uint64_t host_input_bytes() const override;
  std::uint64_t startup_host_bytes() const override;
  std::uint64_t plan_floor_bytes() const override;
  std::string plan_report() const override;
  void set_plan_report_sink(kernels::PlanRecordSink sink) override;
  void ReportPlans(const kernels::PlanRecordSink& sink) const override;
  void ReclaimCandidates(std::uint32_t owner, bool running,
                         std::vector<memory::ReclaimCandidate>& out) override;
  std::uint64_t Reclaim(memory::ReclaimKind kind, std::uint64_t id) override;
  std::vector<catalog::ExtentId> weights() const override;
  std::vector<catalog::ExtentId> state() const override;
  const catalog::Closure& everything() const override;
  std::uint64_t weight_read_bytes() const override;
  Status AfterLoad() override;
  Status CheckPlaces() override;
  void DropPlans() override;
  std::string extra() const override;
  const catalog::Closure& request_closure() const override;

  // Executes text -> denoiser -> ViT3D VAE -> MP4 encoding sequentially.
  // Returns error prefixed with "400:" for client-invalid/unsupported inputs.
  std::expected<VideoGenerationOutput, std::string> Generate(
      const VideoGenerationInput& input, const std::function<bool()>& should_continue = {});

 private:
  struct Impl;
  engine::PagedNode& node_;
  int index_ = -1;
  std::filesystem::path store_;
  std::string composition_id_;
  std::uint64_t startup_cap_ = 0;
  std::function<void(std::string_view)> log_;
  kernels::PlanRecordSink plan_report_sink_;
  engine::StagedExecutionOwner execution_;
  std::shared_ptr<Impl> impl_;
};

// Returns true when `store / composition_id` is a video pipeline composition
// (currently MiniMaxH3ModularPipeline).
bool IsVideoComposition(const std::filesystem::path& store, std::string_view composition_id);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_ENGINE_VIDEO_H_
