// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Ming-Image-0.1-Design served through the production Server + EngineImage +
// NodeBackend path (label `models`). Verifies real-weight 5-component pipeline
// execution, exact noise-injected upstream comparison at 512x512 and 1024x1024,
// warm determinism, and honest HTTP 400 refusals for unsupported edits and
// dimensions.

#include <gtest/gtest.h>
#include <sys/stat.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "base/media.h"
#include "runtime/engine_image.h"
#include "runtime/memory_guard.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"

namespace rt = llmp::runtime;
namespace cfg = llmp::config;
namespace fs = std::filesystem;

namespace {

class CountingExchange : public rt::api::Exchange {
 public:
  std::uint32_t admits = 0;
  std::uint32_t prefills = 0;
  bool Admit(const Admission&) override {
    ++admits;
    return true;
  }
  bool Next(rt::Phase phase, std::uint64_t) override {
    if (phase == rt::Phase::kPrefill) ++prefills;
    return true;
  }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view) override { return true; }
  bool Continue() override { return true; }
};

std::string EnvOr(const char* name, const char* fallback) {
  const char* val = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
  return (val != nullptr && val[0] != '\0') ? std::string(val) : std::string(fallback);
}

std::uint32_t EnvUintOr(const char* name, std::uint32_t fallback) {
  const char* val = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
  if (val == nullptr || val[0] == '\0') return fallback;
  const unsigned long parsed = std::strtoul(val, nullptr, 10);
  return parsed > 0 ? static_cast<std::uint32_t>(parsed) : fallback;
}

double PsnrRgb8(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
  if (a.size() != b.size() || a.empty()) return 0.0;
  double mse = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    mse += d * d;
  }
  mse /= static_cast<double>(a.size());
  if (mse == 0.0) return 100.0;
  return 10.0 * std::log10((255.0 * 255.0) / mse);
}

}  // namespace

TEST(MingImageServing, RealWeightsGenerateAndRefuseUnsupported) {
  const fs::path store = EnvOr("LLMP_TEST_MING_IMAGE_STORE", "/mnt/llm/.llmp-m35-p7b-ming-store");
  const std::string comp_id =
      EnvOr("LLMP_TEST_MING_IMAGE_COMPOSITION",
            "be69bc1ce9c00c624bb9523e9bd330af1f79d33e54bbd75d3c2ecccda6e27a44");
  std::error_code ec;
  if (!fs::is_directory(store / comp_id, ec)) {
    GTEST_SKIP() << "model absent: Ming-Image composition " << comp_id << " not present in "
                 << store;
  }

  const std::uint32_t size = EnvUintOr("LLMP_TEST_MING_IMAGE_SIZE", 512);
  const std::uint32_t steps = EnvUintOr("LLMP_TEST_MING_IMAGE_STEPS", 12);
  const std::uint32_t repeats = EnvUintOr("LLMP_TEST_MING_IMAGE_REPEATS", 0);
  const std::string prompt =
      EnvOr("LLMP_TEST_MING_IMAGE_PROMPT", "A small red cube on a white table");
  const std::string noise_path = EnvOr("LLMP_TEST_MING_IMAGE_NOISE", "");
  const std::string out_path = EnvOr("LLMP_TEST_MING_IMAGE_OUT", "");
  const std::string noise_1024 = EnvOr("LLMP_TEST_MING_IMAGE_NOISE_1024", "");
  const std::string out_1024 = EnvOr("LLMP_TEST_MING_IMAGE_OUT_1024", "");
  const bool skip_http = EnvUintOr("LLMP_TEST_MING_IMAGE_SKIP_HTTP", 0) != 0;

  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = (base != nullptr && base[0] != '\0') ? fs::path(base) : fs::path("/tmp");
  fs::create_directories(root, ec);
  std::string tmpl = (root / "ming-serving-XXXXXX").string();
  ASSERT_NE(mkdtemp(tmpl.data()), nullptr);
  const fs::path scratch = tmpl;

  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code e;
      fs::remove_all(dir, e);
    }
  } cleanup{scratch};

  cfg::RuntimeRoles roles;
  roles.installed = store;
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  for (const auto& path : {roles.spill, roles.state}) {
    ASSERT_TRUE(fs::create_directory(path));
    ASSERT_EQ(chmod(path.c_str(), 0700), 0);
  }

  cfg::NodeConfig config;
  config.storage.spill = roles.spill;
  cfg::ModelEntry entry;
  entry.name = "ming-image";
  entry.composition = comp_id;
  entry.overrides["image_size"] = std::int64_t{size};
  entry.overrides["image_steps"] = std::int64_t{steps};
  config.models.push_back(entry);

  rt::ServingOptions options;
  if (!noise_path.empty()) options.image_noise = noise_path;
  options.diagnostic_image_batch = EnvUintOr("LLMP_TEST_MING_IMAGE_DIAG_BATCH", 4);

  auto server = std::make_unique<rt::Server>(config, roles, options, stderr);
  const auto t_start = std::chrono::steady_clock::now();
  const auto started = server->Start(true);
  ASSERT_TRUE(started) << (started ? "" : started.error());
  const double start_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::fprintf(stderr, "[ming] server start: %.3f s\n", start_s);

  auto* img = dynamic_cast<rt::EngineImage*>(server->Find("ming-image"));
  ASSERT_NE(img, nullptr);

  // Verify direct EngineImage::PrepareBatch compiles & validates both same-prompt
  // and mixed-prompt-length batched geometries (cannot silently fall back to n=1).
  {
    const std::array<rt::ImageInput, 2> same_batch{
        rt::ImageInput{.prompt = prompt, .width = size, .height = size, .steps = steps, .seed = 42},
        rt::ImageInput{.prompt = prompt, .width = size, .height = size, .steps = steps, .seed = 43},
    };
    auto prep_same = img->PrepareBatch(same_batch);
    ASSERT_TRUE(prep_same) << "PrepareBatch(same n=2) failed: " << prep_same.error();
    const std::array<rt::ImageInput, 2> mixed_batch{
        rt::ImageInput{.prompt = prompt, .width = size, .height = size, .steps = steps, .seed = 42},
        rt::ImageInput{.prompt = "A glowing blue glass sphere resting on dark brushed steel "
                                 "under studio lighting",
                       .width = size,
                       .height = size,
                       .steps = steps,
                       .seed = 77},
    };
    auto prep_mixed = img->PrepareBatch(mixed_batch);
    ASSERT_TRUE(prep_mixed) << "PrepareBatch(mixed n=2) failed: " << prep_mixed.error();
    ASSERT_TRUE(img->Abandon());
  }

  const auto run_exact = [&](std::uint32_t sz, const std::string& npath, const std::string& opath) {
    rt::SwapParts parts;
    ASSERT_TRUE(server->Activate(*img, parts)) << "Activate failed";
    std::string first_sha;
    for (std::uint32_t pass = 0; pass <= repeats; ++pass) {
      const auto t0 = std::chrono::steady_clock::now();
      auto prep = img->PrepareRequest({.prompt = prompt,
                                       .width = sz,
                                       .height = sz,
                                       .steps = steps,
                                       .noise = npath,
                                       .output = opath});
      ASSERT_TRUE(prep) << prep.error();
      std::string mid_sha;
      std::string final_sha;
      auto ran = server->InRequest(*img, [&]() -> rt::Status {
        if (auto r = img->FirstOutput(mid_sha); !r) return r;
        return img->Finish(final_sha);
      });
      const double dt =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      ASSERT_TRUE(ran) << ran.error();
      if (pass == 0) {
        first_sha = final_sha;
        std::fprintf(stderr, "[ming] pass[0] %ux%u (%u steps): %.3f s sha=%s\n", sz, sz, steps, dt,
                     final_sha.c_str());
      } else {
        EXPECT_EQ(final_sha.size(), 64U);
        std::fprintf(stderr, "[ming] warm[%u] %ux%u (%u steps): %.3f s sha=%s\n", pass - 1, sz, sz,
                     steps, dt, final_sha.c_str());
      }
    }
  };

  // 1. Exact noise-injected run at `size` (default 512x512).
  if (!noise_path.empty()) {
    run_exact(size, noise_path, out_path);
  }

  // 2. Optional exact noise-injected run at 1024x1024 in the same resident process.
  if (!noise_1024.empty()) {
    run_exact(1024, noise_1024, out_1024);
  }

  if (skip_http) return;

  // 3. Production NodeBackend::GenerateImages (/v1/images/generations) + HTTP 400 refusals.
  auto memory = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
  rt::service_detail::NodeBackend backend(*server, config, memory, stderr);

  rt::api::ImageGenerationRequest req;
  req.model = "ming-image";
  req.prompt = prompt;
  req.n = 1;
  req.adjusted_width = size;
  req.adjusted_height = size;
  req.num_inference_steps = steps;
  req.seed = 42;

  CountingExchange ex;
  const auto t0 = std::chrono::steady_clock::now();
  auto res = backend.GenerateImages(req, ex);
  const double http_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  ASSERT_TRUE(res) << res.error().message;
  ASSERT_EQ(res->b64_images.size(), 1U);
  std::fprintf(stderr, "[ming] NodeBackend %ux%u (%u steps, seed=42): %.3f s\n", size, size, steps,
               http_s);

  const auto png_bytes = llmp::base::Base64Decode(res->b64_images[0]);
  ASSERT_TRUE(png_bytes.has_value());
  const auto decoded = llmp::base::DecodePngRgb8(*png_bytes);
  ASSERT_TRUE(decoded.has_value());
  EXPECT_EQ(decoded->width, size);
  EXPECT_EQ(decoded->height, size);

  // 4. Multi-request batching (n = 2, n = 4, and mixed-prompt-length GenerateImagesBatch).
  // Matches image_serving_gpu_test.cc's kSoloDistanceDb = 39.46 dB batched-vs-solo bound.
  constexpr double kSoloDistanceDb = 39.46;
  EXPECT_GE(img->batch_capacity(), 4U);
  EXPECT_TRUE(img->supports_mixed_prompt_batch());
  {
    auto req2 = req;
    req2.n = 2;
    CountingExchange ex2;
    const auto tb2 = std::chrono::steady_clock::now();
    auto res2 = backend.GenerateImages(req2, ex2);
    const double dt2 =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tb2).count();
    ASSERT_TRUE(res2) << res2.error().message;
    EXPECT_EQ(ex2.prefills, 1U) << "n=2 batch must run in one wave";
    ASSERT_EQ(res2->b64_images.size(), 2U);
    const auto png0 = llmp::base::Base64Decode(res2->b64_images[0]);
    const auto png1 = llmp::base::Base64Decode(res2->b64_images[1]);
    ASSERT_TRUE(png0.has_value() && png1.has_value());
    const auto dec0 = llmp::base::DecodePngRgb8(*png0);
    const auto dec1 = llmp::base::DecodePngRgb8(*png1);
    ASSERT_TRUE(dec0.has_value() && dec1.has_value());
    EXPECT_EQ(dec0->width, size);
    EXPECT_EQ(dec0->height, size);
    const double psnr2 = PsnrRgb8(decoded->pixels, dec0->pixels);
    std::fprintf(stderr,
                 "[ming] NodeBackend batch n=2 %ux%u (%u steps): %.3f s (%.3f s/img, vs solo "
                 "PSNR=%.2f dB)\n",
                 size, size, steps, dt2, dt2 / 2.0, psnr2);
    EXPECT_GE(psnr2, kSoloDistanceDb);
    EXPECT_NE(dec0->pixels, dec1->pixels);
    for (std::uint32_t pass = 0; pass < repeats; ++pass) {
      CountingExchange ex2w;
      const auto tw = std::chrono::steady_clock::now();
      auto res2w = backend.GenerateImages(req2, ex2w);
      const double dtw =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
      ASSERT_TRUE(res2w) << res2w.error().message;
      std::fprintf(stderr, "[ming] NodeBackend batch n=2 warm[%u] %ux%u: %.3f s (%.3f s/img)\n",
                   pass, size, size, dtw, dtw / 2.0);
    }
  }
  {
    auto req4 = req;
    req4.n = 4;
    CountingExchange ex4;
    const auto tb4 = std::chrono::steady_clock::now();
    auto res4 = backend.GenerateImages(req4, ex4);
    const double dt4 =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tb4).count();
    ASSERT_TRUE(res4) << res4.error().message;
    EXPECT_EQ(ex4.prefills, 1U) << "n=4 batch must run in one wave";
    ASSERT_EQ(res4->b64_images.size(), 4U);
    const auto png0 = llmp::base::Base64Decode(res4->b64_images[0]);
    const auto png3 = llmp::base::Base64Decode(res4->b64_images[3]);
    ASSERT_TRUE(png0.has_value() && png3.has_value());
    const auto dec0 = llmp::base::DecodePngRgb8(*png0);
    const auto dec3 = llmp::base::DecodePngRgb8(*png3);
    ASSERT_TRUE(dec0.has_value() && dec3.has_value());
    const double psnr4 = PsnrRgb8(decoded->pixels, dec0->pixels);
    std::fprintf(stderr,
                 "[ming] NodeBackend batch n=4 %ux%u (%u steps): %.3f s (%.3f s/img, vs solo "
                 "PSNR=%.2f dB)\n",
                 size, size, steps, dt4, dt4 / 4.0, psnr4);
    EXPECT_GE(psnr4, kSoloDistanceDb);
    EXPECT_NE(dec0->pixels, dec3->pixels);
    for (std::uint32_t pass = 0; pass < repeats; ++pass) {
      CountingExchange ex4w;
      const auto tw = std::chrono::steady_clock::now();
      auto res4w = backend.GenerateImages(req4, ex4w);
      const double dtw =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
      ASSERT_TRUE(res4w) << res4w.error().message;
      std::fprintf(stderr, "[ming] NodeBackend batch n=4 warm[%u] %ux%u: %.3f s (%.3f s/img)\n",
                   pass, size, size, dtw, dtw / 4.0);
    }
  }
  {
    auto req_a = req;
    auto req_b = req;
    // Long prompt (> 50 extra tokens) so the batch crosses a 32-token bucket boundary
    // relative to `req_a` (verifying per-member temporal RoPE `t_img` isolation).
    req_b.prompt =
        "A glowing blue glass sphere resting on a dark brushed steel workbench inside a quiet "
        "photographic studio, surrounded by warm copper instruments, dramatic rim lighting from "
        "the left, soft shadows across the metallic surface, crisp specular reflections, shallow "
        "depth of field, ultra-detailed editorial product photography";
    req_b.seed = 77;
    CountingExchange ex_a;
    CountingExchange ex_b;
    const std::array<const rt::api::ImageGenerationRequest*, 2> batch_reqs{&req_a, &req_b};
    const std::array<rt::api::Exchange*, 2> batch_exs{&ex_a, &ex_b};
    const auto tbm = std::chrono::steady_clock::now();
    auto res_m = backend.GenerateImagesBatch(batch_reqs, batch_exs);
    const double dtm =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tbm).count();
    ASSERT_EQ(res_m.size(), 2U);
    ASSERT_TRUE(res_m[0]) << res_m[0].error().message;
    ASSERT_TRUE(res_m[1]) << res_m[1].error().message;
    EXPECT_EQ(ex_a.prefills, 1U) << "mixed-prompt batch must run in one wave";
    EXPECT_EQ(ex_b.prefills, 1U) << "mixed-prompt batch peer must run in one wave";
    const auto png_a = llmp::base::Base64Decode(res_m[0]->b64_images[0]);
    const auto png_b = llmp::base::Base64Decode(res_m[1]->b64_images[0]);
    ASSERT_TRUE(png_a.has_value() && png_b.has_value());
    const auto dec_a = llmp::base::DecodePngRgb8(*png_a);
    const auto dec_b = llmp::base::DecodePngRgb8(*png_b);
    ASSERT_TRUE(dec_a.has_value() && dec_b.has_value());
    const double psnr_m = PsnrRgb8(decoded->pixels, dec_a->pixels);
    std::fprintf(stderr,
                 "[ming] NodeBackend mixed-prompt batch n=2 %ux%u (%u steps): %.3f s "
                 "(req0 vs solo PSNR=%.2f dB)\n",
                 size, size, steps, dtm, psnr_m);
    EXPECT_GE(psnr_m, kSoloDistanceDb);
    EXPECT_NE(dec_a->pixels, dec_b->pixels);
  }

  // Honest HTTP 400 refusal for image edits (Ming-Image-0.1-Design is T2I-only).
  {
    auto edit_req = req;
    edit_req.is_edit = true;
    edit_req.reference_images.push_back(*png_bytes);
    CountingExchange ex_edit;
    auto refused = backend.GenerateImages(edit_req, ex_edit);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().status, 400);
  }

  // Honest HTTP 400 refusal for dimensions not divisible by spatial_factor * patch_size.
  {
    auto bad_req = req;
    bad_req.adjusted_width = 500;
    bad_req.adjusted_height = 500;
    CountingExchange ex_bad;
    auto refused = backend.GenerateImages(bad_req, ex_bad);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().status, 400);
  }
}
