// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Video pipeline adapter over shared staged spatial execution (D-107).
// Stages text encoder, dual-modality flow denoiser and ViT3D VAE decoder
// sequentially through engine::StagedExecution so only one component's
// weights and activations are resident at a time.

#ifndef LLMP_RUNTIME_ENGINE_VIDEO_H_
#define LLMP_RUNTIME_ENGINE_VIDEO_H_

#include <algorithm>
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
#include "model/minimax_h3.h"
#include "runtime/serving.h"

namespace llmp::runtime {

// Temporal decode chunk plan for AutoencoderKLMiniMaxH3 ViT3D VAE.
struct VideoVaeDecodePlan {
  std::uint32_t temporal_ratio = 0;
  std::uint32_t spatial_ratio = 0;
  std::uint32_t clip_length = 0;
  std::uint32_t token_drop = 0;
  std::uint32_t frame_pre_padding = 0;
  std::uint32_t tokens_chunk_size = 0;
  std::uint32_t token_overlap = 0;
  std::uint32_t frame_overlap = 0;
  std::uint32_t chunk_num_frames = 0;
  std::uint32_t clip_lat_frames = 0;
  std::uint32_t clip_pix_frames = 0;
  std::uint32_t pad_tokens = 0;
  std::uint32_t t_lat_padded = 0;
  std::uint32_t num_chunks = 0;
  std::uint32_t total_frames = 0;
};

// Computes a valid non-empty temporal decode plan for any `t_lat >= 1`.
inline VideoVaeDecodePlan PlanMiniMaxH3VaeDecode(std::uint32_t t_lat,
                                                 std::uint32_t temporal_ratio = 4,
                                                 std::uint32_t spatial_ratio = 16,
                                                 std::uint32_t clip_length = 17,
                                                 std::uint32_t token_drop = 3) {
  VideoVaeDecodePlan plan;
  plan.temporal_ratio = temporal_ratio;
  plan.spatial_ratio = spatial_ratio;
  plan.clip_length = clip_length;
  plan.token_drop = token_drop;
  plan.frame_pre_padding = (temporal_ratio - (clip_length % temporal_ratio)) % temporal_ratio;
  plan.tokens_chunk_size = (clip_length + temporal_ratio - 1) / temporal_ratio;
  plan.token_overlap =
      (plan.tokens_chunk_size - (token_drop % plan.tokens_chunk_size)) % plan.tokens_chunk_size;
  plan.frame_overlap = ((plan.token_overlap * temporal_ratio) > plan.frame_pre_padding)
                           ? ((plan.token_overlap * temporal_ratio) - plan.frame_pre_padding)
                           : 0U;
  plan.chunk_num_frames = plan.tokens_chunk_size * temporal_ratio;
  plan.clip_lat_frames = plan.tokens_chunk_size + plan.token_overlap;
  plan.clip_pix_frames = plan.clip_lat_frames * temporal_ratio;

  const std::uint32_t num_tokens = t_lat + token_drop;
  std::uint32_t pad_tokens =
      (plan.tokens_chunk_size - (num_tokens % plan.tokens_chunk_size)) % plan.tokens_chunk_size;
  const std::uint32_t drop_chunks = token_drop > 0 ? 1U : 0U;
  while (((num_tokens + pad_tokens) / plan.tokens_chunk_size) <= drop_chunks ||
         (t_lat + pad_tokens) < plan.clip_lat_frames) {
    pad_tokens += plan.tokens_chunk_size;
  }
  plan.pad_tokens = pad_tokens;
  plan.t_lat_padded = t_lat + pad_tokens;
  plan.num_chunks = ((num_tokens + pad_tokens) / plan.tokens_chunk_size) - drop_chunks;

  const std::uint32_t sub_count = token_drop > 0 ? 2U : 1U;
  std::uint32_t raw_frames = 0;
  std::uint32_t overlap_frames = 0;
  for (std::uint32_t ci = 0; ci < plan.num_chunks; ++ci) {
    for (std::uint32_t j = 0; j < sub_count; ++j) {
      const std::uint32_t f_start = j * plan.chunk_num_frames;
      const std::uint32_t f_end = std::min(f_start + plan.chunk_num_frames, plan.clip_pix_frames);
      if (f_end <= f_start + plan.frame_pre_padding) continue;
      const std::uint32_t keep_f = f_end - f_start - plan.frame_pre_padding;
      if (j == 0) {
        raw_frames += keep_f;
      } else {
        overlap_frames = keep_f;
      }
    }
  }
  raw_frames += overlap_frames;
  std::uint32_t total_frames = raw_frames;
  if (pad_tokens > 0) {
    const std::uint32_t intra_tail = clip_length % temporal_ratio;
    std::uint32_t pad_frames = 0;
    for (std::uint32_t k = 0; k < pad_tokens; ++k) {
      pad_frames += (intra_tail != 0 && ((t_lat + k) % plan.tokens_chunk_size) == 0)
                        ? intra_tail
                        : temporal_ratio;
    }
    if (pad_frames < total_frames) total_frames -= pad_frames;
  }
  plan.total_frames = total_frames;
  return plan;
}

// Peak host-memory bytes required for incremental VAE tile stitching into RGB24.
inline std::uint64_t ComputeMiniMaxH3VaeHostBufferBytes(const VideoVaeDecodePlan& plan,
                                                        const model::MiniMaxH3TilePlan& y_plan,
                                                        const model::MiniMaxH3TilePlan& x_plan,
                                                        std::uint32_t out_channels,
                                                        std::uint32_t height, std::uint32_t width) {
  const std::uint64_t hw_pix = std::uint64_t{height} * width;
  const std::uint64_t rgb24_bytes = std::uint64_t{plan.total_frames} * hw_pix * 3U;
  std::uint64_t chunk_tiles_bytes = 0;
  for (const std::uint32_t th : y_plan.lengths) {
    for (const std::uint32_t tw : x_plan.lengths) {
      chunk_tiles_bytes +=
          std::uint64_t{out_channels} * plan.clip_pix_frames * th * tw * sizeof(float);
    }
  }
  const std::uint64_t clip_bytes =
      std::uint64_t{out_channels} * plan.clip_pix_frames * hw_pix * sizeof(float);
  const std::uint64_t overlap_bytes =
      std::uint64_t{out_channels} * plan.frame_overlap * hw_pix * sizeof(float);
  return rgb24_bytes + chunk_tiles_bytes + clip_bytes + overlap_bytes;
}

// RAII lease over an ExecutionMetadataAllowance debit (releases on destruction).
class VideoCompilerAllowanceLease {
 public:
  VideoCompilerAllowanceLease() = default;
  VideoCompilerAllowanceLease(std::shared_ptr<engine::ExecutionMetadataAllowance> allowance,
                              std::uint64_t bytes)
      : allowance_(std::move(allowance)), bytes_(bytes) {}
  VideoCompilerAllowanceLease(const VideoCompilerAllowanceLease&) = delete;
  VideoCompilerAllowanceLease& operator=(const VideoCompilerAllowanceLease&) = delete;
  VideoCompilerAllowanceLease(VideoCompilerAllowanceLease&& other) noexcept
      : allowance_(std::move(other.allowance_)), bytes_(other.bytes_) {
    other.bytes_ = 0;
  }
  VideoCompilerAllowanceLease& operator=(VideoCompilerAllowanceLease&& other) noexcept {
    if (this != &other) {
      Release();
      allowance_ = std::move(other.allowance_);
      bytes_ = other.bytes_;
      other.bytes_ = 0;
    }
    return *this;
  }
  ~VideoCompilerAllowanceLease() { Release(); }

  void Release() noexcept {
    if (allowance_ && bytes_ > 0) {
      allowance_->Release(bytes_);
    }
    allowance_.reset();
    bytes_ = 0;
  }
  std::uint64_t bytes() const noexcept { return bytes_; }
  explicit operator bool() const noexcept { return allowance_ != nullptr && bytes_ > 0; }

 private:
  std::shared_ptr<engine::ExecutionMetadataAllowance> allowance_;
  std::uint64_t bytes_ = 0;
};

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
  std::uint64_t host_plan_floor_bytes() const override;
  std::uint64_t device_plan_floor_bytes() const override;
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
