// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/video_pipeline.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace llmp::model {
namespace {

// ============================================================================
// 1. Ming-Image-0.1-Design Composition Inspection
// ============================================================================

TEST(VideoPipelineTest, InspectMingImageRealCheckpoint) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/inclusionAI/"
      "Ming-Image-0.1-Design@208087ada1486931692c1896f38d4cd16ff3df82";
  ASSERT_TRUE(std::filesystem::exists(path)) << "Checkpoint not found on /mnt/llm: " << path;

  const auto res = InspectMingImageDirectory(path);
  ASSERT_TRUE(res.has_value()) << res.error();

  EXPECT_EQ(res->dit_dim, 3840U);
  EXPECT_EQ(res->dit_layers, 30U);
  EXPECT_EQ(res->dit_refiner_layers, 2U);
  EXPECT_EQ(res->dit_heads, 30U);
  EXPECT_EQ(res->patch_size, 2U);
  EXPECT_EQ(res->latent_channels, 16U);
  EXPECT_EQ(res->cap_feat_dim, 2560U);

  const std::array<std::uint32_t, 3> expected_dims{32, 48, 48};
  EXPECT_EQ(res->axes_dims, expected_dims);
  const std::array<std::uint32_t, 3> expected_lens{20480, 512, 512};
  EXPECT_EQ(res->axes_lens, expected_lens);
  EXPECT_DOUBLE_EQ(res->rope_theta, 256.0);

  const std::vector<std::uint32_t> expected_mllm{5, 12, 20};
  EXPECT_EQ(res->selected_mllm_layers, expected_mllm);

  EXPECT_EQ(res->connector_layers, 28U);
  EXPECT_EQ(res->connector_hidden, 1536U);

  EXPECT_EQ(res->vae_input_channels, 4U);
  EXPECT_EQ(res->vae_z_dim, 16U);
  EXPECT_DOUBLE_EQ(res->vae_scaling_factor, 8.0064);

  EXPECT_DOUBLE_EQ(res->scheduler_shift, 6.0);
  EXPECT_EQ(res->default_steps, 12U);
  EXPECT_DOUBLE_EQ(res->default_cfg, 1.0);
}

TEST(VideoPipelineTest, InspectMingImageNonExistentDirectory) {
  const auto res = InspectMingImageDirectory("/tmp/does_not_exist_ming_image_12345");
  EXPECT_FALSE(res.has_value());
}

// ============================================================================
// 2. Ming Flow-Matching Schedule Tests
// ============================================================================

TEST(VideoPipelineTest, ComputeMingFlowMatchSchedule12Steps) {
  constexpr std::uint32_t kSteps = 12;
  constexpr double kShift = 6.0;

  const auto res = ComputeMingFlowMatchSchedule(kSteps, kShift);
  ASSERT_TRUE(res.has_value()) << res.error();

  // steps + 1 sigma points
  ASSERT_EQ(res->size(), kSteps + 1);

  // Starts at 1.0, ends at 0.0
  EXPECT_DOUBLE_EQ((*res)[0], 1.0);
  EXPECT_DOUBLE_EQ((*res)[kSteps], 0.0);

  // Strictly monotonically decreasing
  for (std::size_t i = 1; i < res->size(); ++i) {
    EXPECT_LT((*res)[i], (*res)[i - 1]);
    EXPECT_GE((*res)[i], 0.0);
  }

  // Exact formula validation: sigma = (s * t) / (1 + (s - 1) * t)
  for (std::uint32_t i = 0; i <= kSteps; ++i) {
    const double t = 1.0 - (static_cast<double>(i) / static_cast<double>(kSteps));
    const double expected = (kShift * t) / (1.0 + (kShift - 1.0) * t);
    EXPECT_NEAR((*res)[i], expected, 1e-12);
  }
}

TEST(VideoPipelineTest, ComputeMingFlowMatchScheduleInvalidParams) {
  EXPECT_FALSE(ComputeMingFlowMatchSchedule(0, 6.0).has_value());
  EXPECT_FALSE(ComputeMingFlowMatchSchedule(12, 0.0).has_value());
  EXPECT_FALSE(ComputeMingFlowMatchSchedule(12, -1.0).has_value());
}

// ============================================================================
// 3. MiniMax-H3 Configuration Inspection
// ============================================================================

TEST(VideoPipelineTest, InspectMiniMaxH3RealCheckpoint) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/MiniMaxAI/MiniMax-H3@42ed227ee7df40d41602854ae760620d6eb651fe";
  ASSERT_TRUE(std::filesystem::exists(path)) << "Checkpoint not found on /mnt/llm: " << path;

  const auto res = InspectMiniMaxH3Directory(path);
  ASSERT_TRUE(res.has_value()) << res.error();

  EXPECT_EQ(res->hidden_size, 5376U);
  EXPECT_EQ(res->num_layers, 50U);
  EXPECT_EQ(res->refiner_layers, 2U);
  EXPECT_EQ(res->num_heads, 56U);
  EXPECT_EQ(res->head_dim, 128U);
  EXPECT_EQ(res->ffn_hidden_size, 14336U);
  EXPECT_EQ(res->video_latent_channels, 24U);
  EXPECT_EQ(res->audio_latent_channels, 32U);
  const std::array<std::uint32_t, 3> expected_patch{1, 2, 2};
  EXPECT_EQ(res->patch_size, expected_patch);
  EXPECT_EQ(res->text_dim, 5120U);
  EXPECT_EQ(res->adaln_out_features, 96768U);

  EXPECT_EQ(res->vae_clip_length, 17U);
  EXPECT_EQ(res->vae_token_drop, 3U);
  EXPECT_EQ(res->audio_sample_rate, 32000U);
  EXPECT_EQ(res->audio_output_channels, 2U);

  EXPECT_EQ(res->video_latents_mean.size(), 24U);
  EXPECT_EQ(res->video_latents_std.size(), 24U);
  EXPECT_EQ(res->audio_latents_mean.size(), 32U);
  EXPECT_EQ(res->audio_latents_std.size(), 32U);
}

// ============================================================================
// 4. MiniMax-H3 Latent Grid & Spatio-Temporal Token Arithmetic
// ============================================================================

TEST(VideoPipelineTest, ComputeMiniMaxH3LatentGrid5sAnd15s) {
  // 5s at 24 fps (120 frames), 512x512 -> 30 * (512/32) * (512/32) = 7,680 tokens
  const auto grid_5s = ComputeMiniMaxH3LatentGrid(512, 512, 120, 24, true);
  ASSERT_TRUE(grid_5s.has_value()) << grid_5s.error();
  EXPECT_EQ(grid_5s->frames, 120U);
  EXPECT_EQ(grid_5s->latent_t, 30U);        // 1 + 119 / 4 = 30
  EXPECT_EQ(grid_5s->latent_h, 32U);        // 512 / 16 = 32
  EXPECT_EQ(grid_5s->latent_w, 32U);        // 512 / 16 = 32
  EXPECT_EQ(grid_5s->video_tokens, 7680U);  // 30 * 16 * 16 = 7,680 tokens (16x VAE + 2x patch)
  EXPECT_EQ(grid_5s->audio_tokens, 200U);   // 120 / 24 * 40 = 200
  EXPECT_EQ(grid_5s->total_stream_tokens, 7880U);

  // 15s at 24 fps (360 frames), 512x512 -> 90 * 16 * 16 = 23,040 tokens
  const auto grid_15s = ComputeMiniMaxH3LatentGrid(512, 512, 360, 24, true);
  ASSERT_TRUE(grid_15s.has_value()) << grid_15s.error();
  EXPECT_EQ(grid_15s->frames, 360U);
  EXPECT_EQ(grid_15s->latent_t, 90U);  // 1 + 359 / 4 = 90
  EXPECT_EQ(grid_15s->latent_h, 32U);
  EXPECT_EQ(grid_15s->latent_w, 32U);
  EXPECT_EQ(grid_15s->video_tokens, 23040U);  // 90 * 16 * 16 = 23,040 tokens
  EXPECT_EQ(grid_15s->audio_tokens, 600U);    // 360 / 24 * 40 = 600
  EXPECT_EQ(grid_15s->total_stream_tokens, 23640U);

  // 5s at 24 fps (120 frames), 768x448
  const auto grid_768 = ComputeMiniMaxH3LatentGrid(768, 448, 120, 24, true);
  ASSERT_TRUE(grid_768.has_value()) << grid_768.error();
  EXPECT_EQ(grid_768->latent_t, 30U);
  EXPECT_EQ(grid_768->latent_h, 28U);         // 448 / 16 = 28
  EXPECT_EQ(grid_768->latent_w, 48U);         // 768 / 16 = 48
  EXPECT_EQ(grid_768->video_tokens, 10080U);  // 30 * (448/32) * (768/32) = 30 * 14 * 24 = 10,080
  EXPECT_EQ(grid_768->audio_tokens, 200U);
  EXPECT_EQ(grid_768->total_stream_tokens, 10280U);

  // Video only without audio
  const auto grid_no_audio = ComputeMiniMaxH3LatentGrid(512, 512, 120, 24, false);
  ASSERT_TRUE(grid_no_audio.has_value());
  EXPECT_EQ(grid_no_audio->audio_tokens, 0U);
  EXPECT_EQ(grid_no_audio->total_stream_tokens, 7680U);
}

TEST(VideoPipelineTest, ComputeMiniMaxH3LatentGridValidation) {
  EXPECT_FALSE(ComputeMiniMaxH3LatentGrid(512, 512, 0, 24, true).has_value());
  EXPECT_FALSE(ComputeMiniMaxH3LatentGrid(0, 512, 120, 24, true).has_value());
  EXPECT_FALSE(ComputeMiniMaxH3LatentGrid(500, 512, 120, 24, true).has_value());  // not % 32
  EXPECT_FALSE(
      ComputeMiniMaxH3LatentGrid(528, 512, 120, 24, true).has_value());  // % 16 but not % 32
  EXPECT_FALSE(ComputeMiniMaxH3LatentGrid(512, 512, 120, 0, true).has_value());  // fps=0
}

// ============================================================================
// 5. Latent Initialization RNG Determinism & Distribution
// ============================================================================

TEST(VideoPipelineTest, LatentInitializationDeterminism) {
  constexpr std::uint64_t kSeed1 = 12345;
  constexpr std::uint64_t kSeed2 = 67890;
  constexpr std::size_t kCount = 1000;

  const auto v1 = InitializeRequestLatents(kSeed1, kCount);
  const auto v1_repeat = InitializeRequestLatents(kSeed1, kCount);
  const auto v2 = InitializeRequestLatents(kSeed2, kCount);

  ASSERT_EQ(v1.size(), kCount);
  ASSERT_EQ(v1_repeat.size(), kCount);
  ASSERT_EQ(v2.size(), kCount);

  // Exact determinism
  EXPECT_EQ(v1, v1_repeat);

  // Distinct seeds produce distinct sequences
  EXPECT_NE(v1, v2);

  // Basic Gaussian sanity checks
  double sum = 0.0;
  for (float val : v1) sum += val;
  const double mean = sum / kCount;
  EXPECT_NEAR(mean, 0.0, 0.1);

  double var_sum = 0.0;
  for (float val : v1) var_sum += (val - mean) * (val - mean);
  const double stddev = std::sqrt(var_sum / kCount);
  EXPECT_NEAR(stddev, 1.0, 0.1);
}

// ============================================================================
// 6. Multi-Request Phase Batching, Compatibility & Non-Disruptive Cancellation
// ============================================================================

TEST(VideoPipelineTest, MultiRequestBatchingAndNonDisruptiveCancellation) {
  // Plan Ming flow-matching schedule
  constexpr std::uint32_t kSteps = 12;
  const auto schedule = ComputeMingFlowMatchSchedule(kSteps, 6.0);
  ASSERT_TRUE(schedule.has_value());

  // Set up requests
  DiffusionPhaseRequest reqA;
  reqA.request_id = 101;
  reqA.model_id = "ming-image-0.1-design";
  reqA.width = 1024;
  reqA.height = 1024;
  reqA.steps = kSteps;
  reqA.guidance_scale = 1.0;
  reqA.seed = 42;
  reqA.is_edit = false;
  reqA.latents = InitializeRequestLatents(reqA.seed, 64);

  DiffusionPhaseRequest reqB;
  reqB.request_id = 102;
  reqB.model_id = "ming-image-0.1-design";
  reqB.width = 1024;
  reqB.height = 1024;
  reqB.steps = kSteps;
  reqB.guidance_scale = 1.0;
  reqB.seed = 99;
  reqB.is_edit = false;
  reqB.latents = InitializeRequestLatents(reqB.seed, 64);

  DiffusionPhaseRequest reqC;
  reqC.request_id = 103;
  reqC.model_id = "ming-image-0.1-design";
  reqC.width = 1024;
  reqC.height = 1024;
  reqC.steps = kSteps;
  reqC.guidance_scale = 2.0;  // incompatible scale
  reqC.seed = 777;
  reqC.is_edit = false;
  reqC.latents = InitializeRequestLatents(reqC.seed, 64);

  const auto velocity_fn = [](const DiffusionPhaseRequest& req, double sigma) {
    std::vector<float> v(req.latents.size());
    for (std::size_t i = 0; i < req.latents.size(); ++i) {
      v[i] = static_cast<float>(-0.5 * sigma) * req.latents[i];
    }
    return v;
  };

  // 1. First run reqB completely solo to establish reference ground truth
  DiffusionPhaseCohort solo_cohort;
  solo_cohort.AddRequest(reqB);
  const auto solo_group = solo_cohort.GroupCompatiblePhaseRequests();
  ASSERT_EQ(solo_group.size(), 1U);

  // Null velocity_fn and mismatched velocity size must be refused (C-7)
  EXPECT_FALSE(
      solo_cohort.StepEuler(solo_group[0], (*schedule)[0], (*schedule)[1], nullptr).has_value());
  EXPECT_FALSE(
      solo_cohort
          .StepEuler(solo_group[0], (*schedule)[0], (*schedule)[1],
                     [](const DiffusionPhaseRequest&, double) { return std::vector<float>{1.0F}; })
          .has_value());

  for (std::uint32_t step = 0; step < kSteps; ++step) {
    auto step_res =
        solo_cohort.StepEuler(solo_group[0], (*schedule)[step], (*schedule)[step + 1], velocity_fn);
    ASSERT_TRUE(step_res.has_value()) << step_res.error();
    EXPECT_EQ(*step_res, 1U);
  }
  const auto* solo_final_b = solo_cohort.FindRequest(reqB.request_id);
  ASSERT_NE(solo_final_b, nullptr);
  const std::vector<float> reference_latents_b = solo_final_b->latents;

  // 2. Set up multi-request batched cohort containing reqA, reqB, and reqC
  DiffusionPhaseCohort batched_cohort;
  batched_cohort.AddRequest(reqA);
  batched_cohort.AddRequest(reqB);
  batched_cohort.AddRequest(reqC);

  EXPECT_EQ(batched_cohort.Size(), 3U);
  EXPECT_EQ(batched_cohort.ActiveCount(), 3U);

  // Grouping verification: reqA and reqB compatible; reqC in separate group
  const auto groups = batched_cohort.GroupCompatiblePhaseRequests();
  ASSERT_EQ(groups.size(), 2U);
  EXPECT_EQ(groups[0].size(), 2U);  // reqA, reqB
  EXPECT_EQ(groups[1].size(), 1U);  // reqC

  // 3. Step Euler for 4 steps across both groups
  for (std::uint32_t step = 0; step < 4; ++step) {
    ASSERT_TRUE(
        batched_cohort.StepEuler(groups[0], (*schedule)[step], (*schedule)[step + 1], velocity_fn)
            .has_value());
    ASSERT_TRUE(
        batched_cohort.StepEuler(groups[1], (*schedule)[step], (*schedule)[step + 1], velocity_fn)
            .has_value());
  }

  // 4. Cancel reqA mid-flight at step 4: erases reqA from requests_ (C-7)
  EXPECT_TRUE(batched_cohort.CancelRequest(reqA.request_id));
  EXPECT_FALSE(batched_cohort.CancelRequest(reqA.request_id));  // already erased

  EXPECT_EQ(batched_cohort.FindRequest(reqA.request_id), nullptr);
  EXPECT_EQ(batched_cohort.Size(), 2U);
  EXPECT_EQ(batched_cohort.ActiveCount(), 2U);
  EXPECT_EQ(batched_cohort.CancelledCount(), 1U);

  // Verify group re-computation now only includes reqB in the first group
  const auto active_groups = batched_cohort.GroupCompatiblePhaseRequests();
  ASSERT_EQ(active_groups.size(), 2U);
  EXPECT_EQ(active_groups[0].size(), 1U);
  EXPECT_EQ(active_groups[0][0], reqB.request_id);
  EXPECT_EQ(active_groups[1].size(), 1U);
  EXPECT_EQ(active_groups[1][0], reqC.request_id);

  // 5. Complete remaining Euler steps 4..12 for reqB and reqC
  for (std::uint32_t step = 4; step < kSteps; ++step) {
    ASSERT_TRUE(
        batched_cohort.StepEuler(groups[0], (*schedule)[step], (*schedule)[step + 1], velocity_fn)
            .has_value());
    ASSERT_TRUE(
        batched_cohort.StepEuler(groups[1], (*schedule)[step], (*schedule)[step + 1], velocity_fn)
            .has_value());
  }

  // 6. Verify reqB produced BIT-FOR-BIT IDENTICAL latents to the solo run!
  const auto* batched_final_b = batched_cohort.FindRequest(reqB.request_id);
  ASSERT_NE(batched_final_b, nullptr);
  EXPECT_FALSE(batched_final_b->cancelled);
  EXPECT_EQ(batched_final_b->latents, reference_latents_b);
}

TEST(VideoPipelineTest, RealCheckpointLtx25VideoVaeStageGraphMatchesPyTorchReference) {
  const std::string safetensors_path =
      "/mnt/llm/checkpoints/hf/Lightricks/"
      "LTX-2.5@5e6e71018ee1756ed329b697a7b4aedc934dfce9/vae/ltx-2.5-video-vae-bf16.safetensors";
  ASSERT_TRUE(std::filesystem::exists(safetensors_path))
      << "Missing checkpoint: " << safetensors_path;

  auto weights = LoadLtx25VideoVaeStageSafetensors(safetensors_path);
  ASSERT_TRUE(weights.has_value()) << weights.error();

  constexpr std::uint32_t kNumTokens = 4;
  constexpr std::uint32_t kLatentChannels = 128;
  std::vector<float> latents(kNumTokens * kLatentChannels, 0.0f);
  for (std::uint32_t t = 0; t < kNumTokens; ++t) {
    for (std::uint32_t d = 0; d < kLatentChannels; ++d) {
      latents[t * kLatentChannels + d] = static_cast<float>(
          0.05 * std::sin(0.02 * static_cast<double>(t * kLatentChannels + d) + 0.1));
    }
  }

  auto exec_res = ExecuteLtx25VideoVaeStageGraph(*weights, latents, kNumTokens);
  ASSERT_TRUE(exec_res.has_value()) << exec_res.error();
  ASSERT_EQ(exec_res->conv_in_output.size(), kNumTokens * 2048U);
  ASSERT_EQ(exec_res->stage_output.size(), kNumTokens * 2048U);

  // Golden reference values computed from the real LTX-2.5 video VAE BF16 safetensors weights.
  constexpr float kExpectedConvIn0[8] = {
      -0.0458241f, 0.0013738f,  0.0146651f,  0.0054251f,
      0.0011991f,  -0.0117991f, -0.0138715f, 0.0146367f,
  };
  constexpr float kExpectedStageOut0[8] = {
      0.0069139f, -0.0343858f, 0.0018565f,  -0.0185275f,
      0.0098245f, -0.0358623f, -0.0029992f, -0.0401252f,
  };
  constexpr float kExpectedStageOut3[8] = {
      0.0498656f,  0.0146032f, -0.0281410f, -0.0780354f,
      -0.0050558f, 0.0292603f, 0.0055379f,  -0.0479296f,
  };

  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_NEAR(exec_res->conv_in_output[i], kExpectedConvIn0[i], 1e-4f)
        << "conv_in_output[0][" << i << "]";
    EXPECT_NEAR(exec_res->stage_output[i], kExpectedStageOut0[i], 1e-4f)
        << "stage_output[0][" << i << "]";
    EXPECT_NEAR(exec_res->stage_output[3 * 2048 + i], kExpectedStageOut3[i], 1e-4f)
        << "stage_output[3][" << i << "]";
  }
}

}  // namespace
}  // namespace llmp::model
