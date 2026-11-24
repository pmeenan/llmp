// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <sys/stat.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "artifact/composition.h"
#include "base/media.h"
#include "chat/media_decode.h"
#include "config/node_config.h"
#include "runtime/engine_video.h"
#include "runtime/serving.h"

namespace llmp {
namespace {

namespace fs = std::filesystem;

std::vector<float> ReadFloatBin(const fs::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  const auto sz = static_cast<std::size_t>(f.tellg());
  f.seekg(0);
  std::vector<float> out(sz / sizeof(float));
  f.read(reinterpret_cast<char*>(out.data()),
         static_cast<std::streamsize>(out.size() * sizeof(float)));
  return out;
}

std::vector<std::uint8_t> ReadBytesBin(const fs::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  const auto sz = static_cast<std::size_t>(f.tellg());
  f.seekg(0);
  std::vector<std::uint8_t> out(sz);
  f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz));
  return out;
}

double CosineSim(std::span<const float> a, std::span<const float> b) {
  if (a.size() != b.size() || a.empty()) return 0.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

struct FrameMetrics {
  double psnr = 0.0;
  double ssim = 0.0;
  double cosine = 0.0;
};

FrameMetrics ComputeFrameMetrics(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b) {
  const std::size_t n = a.size();
  double mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
  double mean_a = 0.0, mean_b = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    const double d = va - vb;
    mse += d * d;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
    mean_a += va;
    mean_b += vb;
  }
  mean_a /= static_cast<double>(n);
  mean_b /= static_cast<double>(n);
  double var_a = 0.0, var_b = 0.0, cov = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double da = static_cast<double>(a[i]) - mean_a;
    const double db = static_cast<double>(b[i]) - mean_b;
    var_a += da * da;
    var_b += db * db;
    cov += da * db;
  }
  var_a /= static_cast<double>(n);
  var_b /= static_cast<double>(n);
  cov /= static_cast<double>(n);
  mse /= static_cast<double>(n);
  constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
  constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);
  const double ssim = ((2.0 * mean_a * mean_b + kC1) * (2.0 * cov + kC2)) /
                      ((mean_a * mean_a + mean_b * mean_b + kC1) * (var_a + var_b + kC2));
  const double psnr = mse > 0.0 ? 10.0 * std::log10((255.0 * 255.0) / mse) : 99.0;
  const double cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
  return {.psnr = psnr, .ssim = ssim, .cosine = cosine};
}

std::string FindMiniMaxComposition(const fs::path& store) {
  std::error_code ec;
  if (!fs::is_directory(store, ec)) return {};
  for (const auto& entry : fs::directory_iterator(store, ec)) {
    if (!entry.is_directory()) continue;
    auto comp = artifact::OpenComposition(entry.path());
    if (comp && comp->architecture() == "MiniMaxH3ModularPipeline") {
      return entry.path().filename().string();
    }
  }
  return {};
}

TEST(MiniMaxH3GpuTest, RealWeightsT2VMatchesDiffusersReferenceAndEncodesValidMp4) {
  const char* env_store = std::getenv("LLMP_MINIMAX_H3_STORE");
  const fs::path store =
      env_store ? fs::path(env_store) : fs::path("/mnt/llm/.llmp-m35-p8-minimax-h3-store");
  const std::string comp_id = FindMiniMaxComposition(store);
  if (comp_id.empty()) {
    GTEST_SKIP() << "no imported MiniMaxH3ModularPipeline composition in " << store;
  }

  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = (base != nullptr && base[0] != '\0') ? fs::path(base) : fs::path("/tmp");
  std::error_code ec;
  fs::create_directories(root, ec);
  std::string tmpl = (root / "minimax-h3-XXXXXX").string();
  ASSERT_NE(mkdtemp(tmpl.data()), nullptr);
  const fs::path scratch = tmpl;
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code e;
      fs::remove_all(dir, e);
    }
  } cleanup{scratch};

  config::RuntimeRoles roles;
  roles.installed = store;
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  for (const auto& path : {roles.spill, roles.state}) {
    ASSERT_TRUE(fs::create_directory(path));
    ASSERT_EQ(chmod(path.c_str(), 0700), 0);
  }
  config::NodeConfig config;
  config.storage.spill = roles.spill;
  config::ModelEntry entry;
  entry.name = "minimax-h3";
  entry.composition = comp_id;
  config.models.push_back(entry);

  runtime::ServingOptions options;
  auto server = std::make_unique<runtime::Server>(config, roles, options, stderr);
  const auto started = server->Start(true);
  ASSERT_TRUE(started) << (started ? "" : started.error());
  auto* video_ptr = dynamic_cast<runtime::StagedVideo*>(server->Find("minimax-h3"));
  ASSERT_NE(video_ptr, nullptr);
  runtime::SwapParts swap_parts;
  const auto activated = server->Activate(*video_ptr, swap_parts);
  ASSERT_TRUE(activated) << (activated ? "" : activated.error());
  runtime::StagedVideo& video = *video_ptr;

  // Verify honest 400 refusals (D-128).
  {
    auto bad_i2v = video.Generate({.prompt = "test",
                                   .width = 384,
                                   .height = 256,
                                   .num_frames = 22,
                                   .has_reference_image = true});
    ASSERT_FALSE(bad_i2v.has_value());
    EXPECT_TRUE(bad_i2v.error().starts_with("400:")) << bad_i2v.error();

    auto bad_dim =
        video.Generate({.prompt = "test", .width = 333, .height = 256, .num_frames = 22});
    ASSERT_FALSE(bad_dim.has_value());
    EXPECT_TRUE(bad_dim.error().starts_with("400:")) << bad_dim.error();
  }

  const fs::path ref_dir = store / "ref";
  const auto init_vid = ReadFloatBin(ref_dir / "t2va_init_video_noise_f32.bin");
  const auto init_aud = ReadFloatBin(ref_dir / "t2va_init_audio_noise_f32.bin");
  const auto ref_prompt = ReadFloatBin(ref_dir / "t2va_prompt_embeds_f32.bin");
  const auto ref_latents = ReadFloatBin(ref_dir / "t2va_denoised_video_latents_f32.bin");
  const auto ref_rgb = ReadBytesBin(ref_dir / "t2va_ref_frames_rgb8.bin");

  std::vector<std::uint8_t> got_rgb;
  std::vector<float> got_prompt;
  std::vector<float> got_latents;
  runtime::VideoGenerationInput req{
      .prompt = "A small red cube spinning slowly on a white table",
      .width = 384,
      .height = 256,
      .num_frames = 22,
      .fps = 24,
      .num_inference_steps = 5,
      .seed = 42,
      .init_video_noise = init_vid,
      .init_audio_noise = init_aud,
      .out_rgb24 = &got_rgb,
      .out_prompt_embeds = &got_prompt,
      .out_denoised_video_latents = &got_latents,
  };
  auto out = video.Generate(req);
  ASSERT_TRUE(out.has_value()) << out.error();
  EXPECT_EQ(out->width, 384U);
  EXPECT_EQ(out->height, 256U);
  EXPECT_EQ(out->num_frames, 22U);
  EXPECT_EQ(out->fps, 24U);

  // Save generated MP4 for external ffprobe/ffmpeg inspection.
  if (fs::is_directory(ref_dir)) {
    std::ofstream mp4_out(ref_dir / "llmp_generated.mp4", std::ios::binary | std::ios::trunc);
    mp4_out.write(reinterpret_cast<const char*>(out->mp4_bytes.data()),
                  static_cast<std::streamsize>(out->mp4_bytes.size()));
  }

  // Verify MP4 header and FFmpeg decode through llmp's own MP4/FFmpeg stack.
  const std::span<const std::uint8_t> mp4_u8(
      reinterpret_cast<const std::uint8_t*>(out->mp4_bytes.data()), out->mp4_bytes.size());
  auto hdr = base::InspectMp4Header(mp4_u8);
  ASSERT_TRUE(hdr.has_value()) << hdr.error();
  EXPECT_EQ(hdr->width, 384U);
  EXPECT_EQ(hdr->height, 256U);
  auto info = chat::media::InspectVideo(mp4_u8, {.max_pixels = 1024 * 1024, .max_frames = 64});
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->frames, 22U);

  if (!ref_prompt.empty() && got_prompt.size() == ref_prompt.size()) {
    // Transpose got_prompt [1, N_text, 5120, 1] channel-planar to row-major for cosine comparison.
    const std::size_t width_t = 5120;
    const std::size_t n_text = got_prompt.size() / width_t;
    std::vector<float> got_row(got_prompt.size());
    for (std::size_t r = 0; r < n_text; ++r)
      for (std::size_t c = 0; c < width_t; ++c)
        got_row[(r * width_t) + c] = got_prompt[r + (n_text * c)];
    const double cos_p = CosineSim(got_row, ref_prompt);
    std::cout << "[MiniMax-H3] Stage 0 prompt_embeds cosine = " << cos_p << "\n";
    EXPECT_GT(cos_p, 0.999);
  }
  if (!ref_latents.empty() && got_latents.size() == ref_latents.size()) {
    const double cos_l = CosineSim(got_latents, ref_latents);
    std::cout << "[MiniMax-H3] Stage 1 denoised_video_latents cosine = " << cos_l << "\n";
    EXPECT_GT(cos_l, 0.98);
  }
  if (!ref_rgb.empty() && got_rgb.size() == ref_rgb.size()) {
    const std::size_t frame_bytes = 384ULL * 256ULL * 3ULL;
    double min_psnr = 999.0, min_ssim = 1.0, min_cos = 1.0;
    double sum_psnr = 0.0, sum_ssim = 0.0, sum_cos = 0.0;
    for (std::size_t f = 0; f < 22; ++f) {
      const auto m = ComputeFrameMetrics(std::span(got_rgb).subspan(f * frame_bytes, frame_bytes),
                                         std::span(ref_rgb).subspan(f * frame_bytes, frame_bytes));
      std::cout << "[MiniMax-H3] Frame " << f << ": PSNR=" << m.psnr << " dB, SSIM=" << m.ssim
                << ", cosine=" << m.cosine << "\n";
      min_psnr = std::min(min_psnr, m.psnr);
      min_ssim = std::min(min_ssim, m.ssim);
      min_cos = std::min(min_cos, m.cosine);
      sum_psnr += m.psnr;
      sum_ssim += m.ssim;
      sum_cos += m.cosine;
    }
    std::cout << "[MiniMax-H3] Summary (22 frames): mean PSNR=" << (sum_psnr / 22.0) << " dB (min "
              << min_psnr << "), mean SSIM=" << (sum_ssim / 22.0) << " (min " << min_ssim
              << "), mean cosine=" << (sum_cos / 22.0) << " (min " << min_cos << ")\n";
    EXPECT_GT(min_psnr, 20.0);
    EXPECT_GT(min_ssim, 0.90);
    EXPECT_GT(min_cos, 0.99);
  }
}

}  // namespace
}  // namespace llmp
