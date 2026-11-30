// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/minimax_h3.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "base/media.h"
#include "chat/chat.h"
#include "chat/media_decode.h"
#include "chat/mp4_encode.h"
#include "runtime/api.h"
#include "spec/image_family.h"
#include "spec/mappings/minimax_h3.h"

namespace llmp {
namespace {

TEST(MiniMaxH3Test, MappingValidatesCleanly) {
  const auto& mapping = spec::mappings::MiniMaxH3Mapping();
  auto valid = spec::ValidateImageMapping(mapping);
  ASSERT_TRUE(valid.has_value()) << valid.error();
  EXPECT_EQ(mapping.architecture, "MiniMaxH3ModularPipeline");
  auto renderer = chat::FindImagePromptRenderer(mapping.prompt);
  ASSERT_NE(renderer, nullptr);
  auto rendered = renderer("A small red cube spinning slowly on a white table");
  ASSERT_TRUE(rendered.has_value()) << rendered.error().ToString();
  EXPECT_EQ(rendered->rendered.text, "A small red cube spinning slowly on a white table");
  EXPECT_EQ(mapping.components.size(), 3U);
  EXPECT_EQ(mapping.ignored_components.size(), 2U);
  EXPECT_EQ(spec::FindImageMapping("MiniMaxH3ModularPipeline"), &mapping);
}

TEST(MiniMaxH3Test, FrameGeometryAndSchedulesMatchDiffusers) {
  EXPECT_EQ(model::MiniMaxH3AlignNumFrames(1), 5U);
  EXPECT_EQ(model::MiniMaxH3AlignNumFrames(5), 5U);
  EXPECT_EQ(model::MiniMaxH3AlignNumFrames(6), 22U);
  EXPECT_EQ(model::MiniMaxH3AlignNumFrames(22), 22U);
  EXPECT_EQ(model::MiniMaxH3AlignNumFrames(124), 124U);

  EXPECT_EQ(model::MiniMaxH3VideoLatentFrames(5), 2U);
  EXPECT_EQ(model::MiniMaxH3VideoLatentFrames(22), 7U);
  EXPECT_EQ(model::MiniMaxH3VideoLatentFrames(124), 37U);

  EXPECT_EQ(model::MiniMaxH3AudioLatentFrames(22), 37U);
  EXPECT_EQ(model::MiniMaxH3AudioLatentFrames(124), 207U);

  const auto vid_sched = model::BuildMiniMaxH3Schedule(5, 12.0f);
  ASSERT_EQ(vid_sched.sigmas.size(), 5U);
  ASSERT_EQ(vid_sched.timesteps.size(), 4U);
  EXPECT_FLOAT_EQ(vid_sched.sigmas.front(), 1.0f);
  EXPECT_FLOAT_EQ(vid_sched.sigmas.back(), 0.0f);
  EXPECT_NEAR(vid_sched.sigmas[1], (12.0f * 0.75f) / (1.0f + 11.0f * 0.75f), 1e-6f);
  EXPECT_NEAR(vid_sched.timesteps[0], 0.0f, 1e-6f);

  std::vector<float> sample{1.0f, -0.5f, 0.25f};
  const std::vector<float> vel{0.2f, 0.4f, -0.8f};
  model::MiniMaxH3EulerStep(sample, vel, vid_sched.timesteps[0], vid_sched.sigmas[0],
                            vid_sched.sigmas[1]);
  // At step 0: t=0, sigma=1, denoised = x + 1 * v, ratio = sigma_1
  const float r = vid_sched.sigmas[1];
  EXPECT_NEAR(sample[0], r * 1.0f + (1.0f - r) * 1.2f, 1e-6f);
  EXPECT_NEAR(sample[1], r * (-0.5f) + (1.0f - r) * (-0.1f), 1e-6f);
  EXPECT_NEAR(sample[2], r * 0.25f + (1.0f - r) * (-0.55f), 1e-6f);
}

TEST(MiniMaxH3Test, PatchifyUnpatchifyAndTileSplitRoundTrip) {
  const std::uint32_t c = 24, t = 2, h = 4, w = 6;
  std::vector<float> latents(c * t * h * w);
  for (std::size_t i = 0; i < latents.size(); ++i) latents[i] = static_cast<float>(i) * 0.01f;
  const auto packed = model::MiniMaxH3PatchifyVideoLatents(latents, c, t, h, w);
  EXPECT_EQ(packed.size(), latents.size());
  const auto unpacked = model::MiniMaxH3UnpatchifyVideoLatents(packed, c, t, h, w);
  ASSERT_EQ(unpacked.size(), latents.size());
  for (std::size_t i = 0; i < latents.size(); ++i) EXPECT_FLOAT_EQ(unpacked[i], latents[i]);

  // 384 px with 256 tile and 64 min overlap -> 2 tiles at [0, 128], overlap 128.
  const auto tiles = model::MiniMaxH3SplitTiles(384, 256, 64, 16);
  ASSERT_EQ(tiles.starts.size(), 2U);
  EXPECT_EQ(tiles.starts[0], 0U);
  EXPECT_EQ(tiles.starts[1], 128U);
  EXPECT_EQ(tiles.lengths[0], 256U);
  EXPECT_EQ(tiles.lengths[1], 256U);
  ASSERT_EQ(tiles.overlaps.size(), 1U);
  EXPECT_EQ(tiles.overlaps[0], 128U);

  // 256 px fits in a single tile.
  const auto single = model::MiniMaxH3SplitTiles(256, 256, 64, 16);
  ASSERT_EQ(single.starts.size(), 1U);
  EXPECT_EQ(single.starts[0], 0U);
  EXPECT_EQ(single.lengths[0], 256U);
  EXPECT_TRUE(single.overlaps.empty());
}

TEST(MiniMaxH3Test, RopeTablesHaveExpectedShapesAndFiniteValues) {
  const auto dit_rope = model::MiniMaxH3DitRopeCosSin(/*num_text=*/10, /*num_latent_frames=*/2,
                                                      /*latent_h=*/4, /*latent_w=*/4,
                                                      /*num_audio_latents=*/8);
  // seq_len = 10 + 16 + 2 * 4 = 34; channels = 2 * 96 = 192
  EXPECT_EQ(dit_rope.size(), 34U * 192U);
  for (float v : dit_rope) {
    ASSERT_TRUE(std::isfinite(v));
    EXPECT_GE(v, -1.0001f);
    EXPECT_LE(v, 1.0001f);
  }

  const auto vae_rope = model::MiniMaxH3VaeRopeCosSin(/*num_frames=*/2, /*height=*/4, /*width=*/4);
  // seq_len = 32 + 5 = 37; channels = 2 * 48 = 96
  EXPECT_EQ(vae_rope.size(), 37U * 96U);
  // Suffix rows have angle 0 -> cos = 1, sin = 0
  for (std::uint32_t d = 0; d < 48; ++d) {
    EXPECT_FLOAT_EQ(vae_rope[32 + (37 * d)], 1.0f);
    EXPECT_FLOAT_EQ(vae_rope[32 + (37 * (48 + d))], 0.0f);
  }
}

TEST(MiniMaxH3Test, EncodeMp4MjpegParsesAndDecodesCleanly) {
  const std::uint32_t w = 64, h = 48, n_frames = 6, fps = 24;
  std::vector<std::uint8_t> rgb(n_frames * w * h * 3);
  for (std::uint32_t f = 0; f < n_frames; ++f) {
    for (std::uint32_t y = 0; y < h; ++y) {
      for (std::uint32_t x = 0; x < w; ++x) {
        const std::size_t idx = ((f * h + y) * w + x) * 3;
        rgb[idx + 0] = static_cast<std::uint8_t>((x * 4 + f * 30) & 0xFFU);
        rgb[idx + 1] = static_cast<std::uint8_t>((y * 5) & 0xFFU);
        rgb[idx + 2] = static_cast<std::uint8_t>(200 - f * 20);
      }
    }
  }
  auto mp4 = chat::EncodeMp4Rgb8(rgb, w, h, n_frames, fps, 95);
  ASSERT_TRUE(mp4.has_value()) << mp4.error();
  ASSERT_GT(mp4->size(), 256U);

  const std::span<const std::uint8_t> mp4_u8(reinterpret_cast<const std::uint8_t*>(mp4->data()),
                                             mp4->size());
  auto header = base::InspectMp4Header(mp4_u8);
  ASSERT_TRUE(header.has_value()) << header.error();
  EXPECT_EQ(header->width, w);
  EXPECT_EQ(header->height, h);
  EXPECT_NEAR(header->duration_seconds, static_cast<double>(n_frames) / fps, 0.01);

  auto info = chat::media::InspectVideo(mp4_u8, {.max_pixels = 128 * 128, .max_frames = 32});
  if (info.has_value()) {
    EXPECT_EQ(info->width, w);
    EXPECT_EQ(info->height, h);
    EXPECT_EQ(info->frames, n_frames);

    std::vector<std::uint64_t> want_frames{0, 2, 5};
    auto decoded =
        chat::media::DecodeVideoFrames(mp4_u8, {.indices = want_frames, .width = w, .height = h});
    ASSERT_TRUE(decoded.has_value()) << decoded.error();
    ASSERT_EQ(decoded->size(), 3U);
    for (std::size_t k = 0; k < want_frames.size(); ++k) {
      EXPECT_EQ((*decoded)[k].width, w);
      EXPECT_EQ((*decoded)[k].height, h);
      ASSERT_EQ((*decoded)[k].rgb.size(), w * h * 3);
      double mse = 0.0;
      const std::size_t base_off = want_frames[k] * w * h * 3;
      for (std::size_t i = 0; i < w * h * 3; ++i) {
        const double d =
            static_cast<double>((*decoded)[k].rgb[i]) - static_cast<double>(rgb[base_off + i]);
        mse += d * d;
      }
      mse /= static_cast<double>(w * h * 3);
      const double psnr = mse > 0.0 ? 10.0 * std::log10((255.0 * 255.0) / mse) : 99.0;
      EXPECT_GT(psnr, 35.0) << "frame " << want_frames[k];
    }
  }
}

TEST(MiniMaxH3Test, VideoJobStoreSpillsMp4ToDiskWithoutPinningRam) {
  const auto spill_dir = std::filesystem::temp_directory_path() / "llmp_p8_video_spill_unit_test";
  std::error_code ec;
  std::filesystem::remove_all(spill_dir, ec);

  // RequestMemory has 64 KiB capacity; CompleteJob must spill the 32 KiB MP4
  // to disk and leave mem.used() == 0 (never pinning RAM), while GetContent
  // charges mem temporarily and releases it when the response ends.
  runtime::RequestMemory mem(65536, 65536);
  runtime::api::VideoJobStore store(/*max_stored_jobs=*/0, /*retention_seconds=*/60);
  store.set_spill_dir(spill_dir);
  store.set_spill_budget_bytes(48 * 1024);

  runtime::api::VideoJobRequest req;
  req.model = "minimax-h3";
  req.prompt = "test";
  req.adjusted_width = 64;
  req.adjusted_height = 48;
  req.num_frames = 5;
  req.fps = 24;

  auto created1 = store.CreateJob(req, /*now_epoch_s=*/1000);
  ASSERT_TRUE(created1.has_value());
  ASSERT_TRUE(store.StartJob(created1->id, 1001));

  std::vector<std::byte> mp4_1(32 * 1024);
  for (std::size_t i = 0; i < mp4_1.size(); ++i) {
    mp4_1[i] = static_cast<std::byte>(i & 0xFFU);
  }
  const auto expected_1 = mp4_1;
  ASSERT_TRUE(store.CompleteJob(created1->id, std::move(mp4_1), 1002, &mem));
  // RAM is NOT pinned by the retained MP4!
  EXPECT_EQ(mem.used(), 0U);
  EXPECT_EQ(store.spilled_bytes(), expected_1.size());
  EXPECT_TRUE(std::filesystem::exists(spill_dir / (created1->id + ".mp4")));

  // Duplicate CompleteJob on an already-completed job is rejected without corrupting spill
  // accounting.
  EXPECT_FALSE(store.CompleteJob(created1->id, expected_1, 1002, &mem));
  EXPECT_EQ(store.spilled_bytes(), expected_1.size());

  // Transient RequestMemory exhaustion on GetContentResult returns 503 (not 404).
  {
    runtime::RequestMemory tiny_mem(1024, 1024);
    auto busy = store.GetContentResult(created1->id, 1003, &tiny_mem);
    ASSERT_FALSE(busy.has_value());
    EXPECT_EQ(busy.error().status, 503);
    EXPECT_EQ(busy.error().code, "request_memory_busy");
  }

  // Reload from disk on GetContent; memory charge is released when content drops.
  {
    auto content = store.GetContent(created1->id, 1003, &mem);
    ASSERT_TRUE(content.has_value());
    EXPECT_EQ(content->size(), expected_1.size());
    EXPECT_GT(mem.used(), 0U);
    EXPECT_EQ(std::memcmp(content->data(), expected_1.data(), expected_1.size()), 0);
  }
  EXPECT_EQ(mem.used(), 0U);

  // Second 32 KiB MP4 exceeds 48 KiB budget -> evicts job 1's spill file!
  auto created2 = store.CreateJob(req, 1010);
  ASSERT_TRUE(created2.has_value());
  ASSERT_TRUE(store.StartJob(created2->id, 1011));
  std::vector<std::byte> mp4_2(32 * 1024, std::byte{0x5A});
  ASSERT_TRUE(store.CompleteJob(created2->id, std::move(mp4_2), 1012, &mem));
  EXPECT_FALSE(std::filesystem::exists(spill_dir / (created1->id + ".mp4")));
  EXPECT_TRUE(std::filesystem::exists(spill_dir / (created2->id + ".mp4")));
  EXPECT_EQ(store.spilled_bytes(), 32U * 1024U);

  // Expiration removes job 2's spill file cleanly.
  EXPECT_GE(store.PruneExpired(1012 + 61), 1U);
  EXPECT_FALSE(std::filesystem::exists(spill_dir / (created2->id + ".mp4")));
  EXPECT_EQ(store.spilled_bytes(), 0U);

  std::filesystem::remove_all(spill_dir, ec);
}

TEST(MiniMaxH3Test, Fl2vaScaleNoiseAndKeyframeAnchorRopeMatchDiffusers) {
  const std::vector<float> clean{1.0f, -2.0f, 0.5f, 4.0f};
  const std::vector<float> noise{-0.5f, 1.5f, 2.0f, -1.0f};
  const auto noised = model::MiniMaxH3ScaleNoise(clean, noise, 0.999f);
  ASSERT_EQ(noised.size(), clean.size());
  for (std::size_t i = 0; i < clean.size(); ++i) {
    EXPECT_NEAR(noised[i], (0.999f * clean[i]) + (0.001f * noise[i]), 1e-6f);
  }
  const auto exact_clean = model::MiniMaxH3ScaleNoise(clean, noise, 1.0f);
  for (std::size_t i = 0; i < clean.size(); ++i) EXPECT_FLOAT_EQ(exact_clean[i], clean[i]);

  // First-frame keyframe anchor: seq = 10 text + 16 audio + 4 cond + 8 video = 38.
  const std::array<model::MiniMaxH3KeyframeAnchor, 1> first_only{
      model::MiniMaxH3KeyframeAnchor::kFirst};
  const auto rope_fl =
      model::MiniMaxH3DitRopeCosSin(/*num_text=*/10, /*num_latent_frames=*/2, /*latent_h=*/4,
                                    /*latent_w=*/4, /*num_audio_latents=*/8, /*audio_channels=*/2,
                                    /*patch_h=*/2, /*patch_w=*/2, /*rope_freq_dim=*/16,
                                    /*rope_theta=*/10000.0f, first_only);
  EXPECT_EQ(rope_fl.size(), 38U * 192U);
  // First-frame conditioning rows (rows 26..29) must match generated frame 0 rows (rows 30..33)
  // across all 192 cos/sin channels since both sit at temporal coordinate `num_text = 10`.
  for (std::uint32_t r = 0; r < 4; ++r) {
    for (std::uint32_t ch = 0; ch < 192; ++ch) {
      EXPECT_FLOAT_EQ(rope_fl[(26 + r) + (38U * ch)], rope_fl[(30 + r) + (38U * ch)]);
    }
  }

  // First + last keyframe anchors: seq = 10 + 16 + 8 + 8 = 42.
  const std::array<model::MiniMaxH3KeyframeAnchor, 2> both{model::MiniMaxH3KeyframeAnchor::kFirst,
                                                           model::MiniMaxH3KeyframeAnchor::kLast};
  const auto rope_both =
      model::MiniMaxH3DitRopeCosSin(/*num_text=*/10, /*num_latent_frames=*/2, /*latent_h=*/4,
                                    /*latent_w=*/4, /*num_audio_latents=*/8, /*audio_channels=*/2,
                                    /*patch_h=*/2, /*patch_w=*/2, /*rope_freq_dim=*/16,
                                    /*rope_theta=*/10000.0f, both);
  EXPECT_EQ(rope_both.size(), 42U * 192U);
  for (float v : rope_both) {
    ASSERT_TRUE(std::isfinite(v));
  }
}

TEST(MiniMaxH3Test, EncodeMp4MjpegWithPcm16AudioMuxesCleanly) {
  const std::uint32_t w = 64, h = 48, n_frames = 6, fps = 24;
  std::vector<std::uint8_t> rgb(n_frames * w * h * 3, 128U);
  // 0.25 s of 32 kHz stereo PCM16 (8000 sample frames * 2 channels).
  const std::uint32_t sample_rate = 32000;
  const std::uint16_t channels = 2;
  const std::uint32_t audio_frames = sample_rate / 4;
  std::vector<std::int16_t> pcm(audio_frames * channels);
  for (std::uint32_t i = 0; i < audio_frames; ++i) {
    const double t = static_cast<double>(i) / static_cast<double>(sample_rate);
    const auto s =
        static_cast<std::int16_t>(std::sin(2.0 * 3.14159265358979323846 * 440.0 * t) * 16000.0);
    pcm[(i * 2) + 0] = s;
    pcm[(i * 2) + 1] = static_cast<std::int16_t>(-s);
  }
  auto mp4 = chat::EncodeMp4Rgb8WithPcm16(
      rgb, w, h, n_frames, fps,
      chat::Mp4AudioPcm16{.samples = pcm, .sample_rate = sample_rate, .channels = channels}, 95);
  ASSERT_TRUE(mp4.has_value()) << mp4.error();
  const std::string_view sv(reinterpret_cast<const char*>(mp4->data()), mp4->size());
  EXPECT_NE(sv.find("soun"), std::string_view::npos);
  EXPECT_NE(sv.find("sowt"), std::string_view::npos);
  EXPECT_NE(sv.find("smhd"), std::string_view::npos);

  const std::span<const std::uint8_t> mp4_u8(reinterpret_cast<const std::uint8_t*>(mp4->data()),
                                             mp4->size());
  auto header = base::InspectMp4Header(mp4_u8);
  ASSERT_TRUE(header.has_value()) << header.error();
  EXPECT_EQ(header->width, w);
  EXPECT_EQ(header->height, h);
  EXPECT_NEAR(header->duration_seconds, 0.25, 0.01);

  auto info = chat::media::InspectVideo(mp4_u8, {.max_pixels = 128 * 128, .max_frames = 32});
  if (info.has_value()) {
    EXPECT_EQ(info->width, w);
    EXPECT_EQ(info->height, h);
    EXPECT_EQ(info->frames, n_frames);
  }

  // Invalid audio channel count / misaligned samples are refused cleanly.
  auto bad_ch = chat::EncodeMp4Rgb8WithPcm16(
      rgb, w, h, n_frames, fps,
      chat::Mp4AudioPcm16{.samples = pcm, .sample_rate = sample_rate, .channels = 0}, 95);
  EXPECT_FALSE(bad_ch.has_value());
  std::vector<std::int16_t> odd_pcm{1, 2, 3};
  auto bad_len = chat::EncodeMp4Rgb8WithPcm16(
      rgb, w, h, n_frames, fps,
      chat::Mp4AudioPcm16{.samples = odd_pcm, .sample_rate = sample_rate, .channels = 2}, 95);
  EXPECT_FALSE(bad_len.has_value());
}

TEST(MiniMaxH3Test, PreprocessRgb24AndSamplePosteriorMatchDiffusers) {
  const std::vector<std::uint8_t> rgb{0, 128, 255, 64, 192, 32};  // 1x2 RGB24
  const auto chw = model::MiniMaxH3PreprocessRgb24(rgb, /*height=*/1, /*width=*/2);
  ASSERT_EQ(chw.size(), 6U);
  EXPECT_NEAR(chw[0], (0.0f / 255.0f - 0.485f) / 0.229f, 1e-5f);
  EXPECT_NEAR(chw[2], (128.0f / 255.0f - 0.456f) / 0.224f, 1e-5f);
  EXPECT_NEAR(chw[4], (255.0f / 255.0f - 0.406f) / 0.225f, 1e-5f);
  const auto roundtrip = model::MiniMaxH3PostprocessRgb24(chw, /*num_frames=*/1, 1, 2);
  EXPECT_EQ(roundtrip, rgb);

  // DiagonalGaussian posterior mode & sampled + FP16 round + normalize.
  const std::vector<float> moments{1.0f, -0.5f, 2.0f, 0.25f, 0.0f, 0.0f, -2.0f, 2.0f};
  const std::vector<float> mean{0.5f, -0.25f};
  const std::vector<float> stdv{2.0f, 0.5f};
  const auto mode = model::MiniMaxH3SamplePosterior(moments, /*z_dim=*/2, 1, 2, mean, stdv, {},
                                                    /*round_fp16=*/false);
  ASSERT_EQ(mode.size(), 4U);
  EXPECT_NEAR(mode[0], (1.0f - 0.5f) / 2.0f, 1e-6f);
  EXPECT_NEAR(mode[1], (-0.5f - 0.5f) / 2.0f, 1e-6f);
  EXPECT_NEAR(mode[2], (2.0f - (-0.25f)) / 0.5f, 1e-6f);
  EXPECT_NEAR(mode[3], (0.25f - (-0.25f)) / 0.5f, 1e-6f);

  const std::vector<float> noise{1.0f, -1.0f, 0.5f, 0.5f};
  const auto sampled = model::MiniMaxH3SamplePosterior(moments, /*z_dim=*/2, 1, 2, mean, stdv,
                                                       noise, /*round_fp16=*/true);
  ASSERT_EQ(sampled.size(), 4U);
  const float z0 = static_cast<float>(static_cast<_Float16>(1.0f + (1.0f * 1.0f)));
  EXPECT_NEAR(sampled[0], (z0 - 0.5f) / 2.0f, 1e-6f);
}

TEST(MiniMaxH3Test, VaeEncoderMappingIsValid) {
  const auto& mapping = spec::mappings::MiniMaxH3VaeEncoderMapping();
  EXPECT_EQ(mapping.architecture, "minimax_h3_vae_encoder");
  ASSERT_NE(mapping.stage_recipe, nullptr);
  EXPECT_EQ(mapping.stage_recipe->name, "vae_encoder");
}

}  // namespace
}  // namespace llmp
