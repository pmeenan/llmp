// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen-Image-2.1 served through the production path (label `models`):
// `Server::Start` registers the published composition from the v1 store and
// `NodeBackend::GenerateImages` runs it as `/v1/images/generations` does.
// Image i of an n-image request is the image of seed base + i. Since slice
// IMGB the images of an n-image request and of concurrent requests denoise as
// one batch (a wave), so a batched image is gated against its solo image (the
// n = 1 path, the one image_generation_gpu_test's numerical gate checks
// against the Qwen-Image-2.1 reference): equal, or no farther from it than
// the solo image is from the reference (39.46 dB PSNR, model-support.md's
// requalification); a repeat of one composition must be byte equal and a
// different seed must differ.

#include <gtest/gtest.h>
#include <sys/stat.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "base/media.h"
#include "image_published.h"
#include "runtime/memory_guard.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "v1_frozen.h"

namespace rt = llmp::runtime;
namespace cfg = llmp::config;
namespace fs = std::filesystem;

namespace {

class CountingExchange : public rt::api::Exchange {
 public:
  std::uint32_t admits = 0, prefills = 0, decodes = 0;
  bool Admit(const Admission&) override {
    ++admits;
    return true;
  }
  bool Next(rt::Phase phase, std::uint64_t) override {
    if (phase == rt::Phase::kPrefill) ++prefills;
    if (phase == rt::Phase::kDecode) ++decodes;
    return true;
  }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view) override { return true; }
  bool Continue() override { return true; }
};

class ImageGenerationServing : public testing::Test {
 protected:
  cfg::NodeConfig config;
  cfg::RuntimeRoles roles;
  rt::ServingOptions options;
  std::unique_ptr<rt::Server> server;
  fs::path scratch;

  void SetUp() override {
    const fs::path installed = llmp::test_support::V1Store();
    std::error_code error;
    const char* override_id =
        std::getenv("LLMP_TEST_QWEN_IMAGE_EDIT_COMPOSITION");  // NOLINT(concurrency-mt-unsafe)
    const auto id = (override_id != nullptr && override_id[0] != '\0')
                        ? std::string(override_id)
                        : llmp::test_support::QwenImageComposition();
    ASSERT_FALSE(id.empty());
    LLMP_SKIP_UNLESS_PUBLISHED(id);
    if (override_id == nullptr || override_id[0] == '\0')
      LLMP_SKIP_UNLESS_PUBLISHED(llmp::test_support::QwenImageText(),
                                 llmp::test_support::QwenImageTransformer(),
                                 llmp::test_support::QwenImageVae());
    ASSERT_TRUE(fs::is_directory(installed / id, error))
        << "no published Qwen-Image composition " << id << " in " << installed;
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    std::string name = (root / "image-serving-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    scratch = name;
    roles.installed = installed;
    roles.spill = scratch / "spill";
    roles.state = scratch / "state";
    for (const auto& path : {roles.spill, roles.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    config.storage.spill = roles.spill;
    cfg::ModelEntry entry;
    entry.name = "image";
    entry.composition = id;
    config.models.push_back(entry);
    // These cases gate a wave's images against their solo images, so they
    // force waves (the measured policy, image_wave_policy_test, would run a
    // new size's first images in turn).
    options.diagnostic_image_batch = 16;
    server = std::make_unique<rt::Server>(config, roles, options, stderr);
    const auto started = server->Start(true);
    ASSERT_TRUE(started) << (started ? "" : started.error());
  }
  void TearDown() override {
    server.reset();
    std::error_code error;
    fs::remove_all(scratch, error);
  }
};

rt::api::ImageGenerationRequest Request(std::string prompt, std::uint32_t n, std::uint64_t seed) {
  rt::api::ImageGenerationRequest request;
  request.model = "image";
  request.prompt = std::move(prompt);
  request.n = n;
  request.seed = seed;
  request.adjusted_width = 256;
  request.adjusted_height = 256;
  request.num_inference_steps = 4;
  return request;
}

// PSNR (dB) of two base64 PNGs' RGB pixels; infinity when equal.
double Psnr(const std::string& a, const std::string& b) {
  const auto da = llmp::base::Base64Decode(a);
  const auto db = llmp::base::Base64Decode(b);
  if (!da || !db) return -1;
  const auto pa = llmp::base::DecodePngRgb8(*da);
  const auto pb = llmp::base::DecodePngRgb8(*db);
  if (!pa || !pb || pa->pixels.size() != pb->pixels.size() || pa->pixels.empty()) return -1;
  double sum = 0;
  for (std::size_t i = 0; i < pa->pixels.size(); ++i) {
    const double d = static_cast<double>(pa->pixels[i]) - pb->pixels[i];
    sum += d * d;
  }
  if (sum == 0) return INFINITY;
  return 10 * std::log10(255.0 * 255.0 / (sum / static_cast<double>(pa->pixels.size())));
}
constexpr double kSoloDistanceDb = 39.46;

}  // namespace

TEST_F(ImageGenerationServing, NImagesAreTheirSeedsSingleImagesInOneWave) {
  auto memory = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
  rt::service_detail::NodeBackend backend(*server, config, memory, stderr);
  const auto generate = [&](std::uint32_t n, std::uint64_t seed) {
    const auto request = Request("a lighthouse on a cliff at dusk", n, seed);
    CountingExchange exchange;
    auto result = backend.GenerateImages(request, exchange);
    EXPECT_EQ(exchange.admits, 1U);
    EXPECT_EQ(exchange.prefills, 1U) << "one wave";
    return result;
  };
  const auto three = generate(3, 4242);
  ASSERT_TRUE(three) << three.error().message;
  ASSERT_EQ(three->b64_images.size(), 3U);
  EXPECT_EQ(three->seeds, (std::vector<std::uint64_t>{4242, 4243, 4244}));
  EXPECT_NE(three->b64_images[0], three->b64_images[1]);
  EXPECT_NE(three->b64_images[1], three->b64_images[2]);
  for (std::uint32_t i = 0; i < 3; ++i) {
    const auto single = generate(1, 4242 + i);
    ASSERT_TRUE(single) << single.error().message;
    ASSERT_EQ(single->b64_images.size(), 1U);
    const auto psnr = Psnr(single->b64_images[0], three->b64_images[i]);
    std::fprintf(stderr, "n=3 image %u against its solo image: %.2f dB\n", i, psnr);
    EXPECT_GE(psnr, kSoloDistanceDb) << "image " << i;
  }
  const auto repeat = generate(3, 4242);
  ASSERT_TRUE(repeat) << repeat.error().message;
  EXPECT_EQ(repeat->b64_images, three->b64_images) << "a batch's composition is reproducible";
}

TEST_F(ImageGenerationServing, ConcurrentRequestsOfDifferentPromptsBatchAsOneWave) {
  auto memory = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
  rt::service_detail::NodeBackend backend(*server, config, memory, stderr);
  // Prompts of different token counts: the shorter ones' text rows padded.
  const std::array requests{
      Request("a lighthouse on a cliff at dusk", 1, 7),
      Request("a red teapot on a wooden table in soft morning light, studio photograph", 2, 11),
      Request("a fox", 1, 19)};
  std::array<CountingExchange, 3> exchanges;
  const std::array members{&requests[0], &requests[1], &requests[2]};
  std::array<rt::api::Exchange*, 3> ex{&exchanges[0], &exchanges[1], &exchanges[2]};
  auto batch = backend.GenerateImagesBatch(members, ex);
  ASSERT_EQ(batch.size(), 3U);
  for (std::size_t m = 0; m < 3; ++m) {
    ASSERT_TRUE(batch[m]) << m << ": " << batch[m].error().message;
    EXPECT_EQ(exchanges[m].prefills, 1U) << "member " << m << " ran in one wave";
    ASSERT_EQ(batch[m]->b64_images.size(), requests[m].n);
    for (std::uint32_t i = 0; i < requests[m].n; ++i) {
      CountingExchange solo_exchange;
      const auto solo = backend.GenerateImages(
          Request(requests[m].prompt, 1, *requests[m].seed + i), solo_exchange);
      ASSERT_TRUE(solo) << solo.error().message;
      const auto psnr = Psnr(solo->b64_images[0], batch[m]->b64_images[i]);
      std::fprintf(stderr, "member %zu image %u against its solo image: %.2f dB\n", m, i, psnr);
      EXPECT_GE(psnr, kSoloDistanceDb) << "member " << m << " image " << i;
    }
  }
  // A member cancelled before the batch runs is answered alone.
  struct Gone final : CountingExchange {
    bool Continue() override { return false; }
  } gone;
  std::array<rt::api::Exchange*, 3> ex2{&exchanges[0], &gone, &exchanges[2]};
  auto partial = backend.GenerateImagesBatch(members, ex2);
  ASSERT_TRUE(partial[0]) << partial[0].error().message;
  ASSERT_FALSE(partial[1]);
  EXPECT_EQ(partial[1].error().status, 499);
  ASSERT_TRUE(partial[2]) << partial[2].error().message;
  // Another composition: its images within the same bound of the first's.
  EXPECT_GE(Psnr(partial[0]->b64_images[0], batch[0]->b64_images[0]), kSoloDistanceDb);
}

TEST_F(ImageGenerationServing, EditRequestRunsOnRealWeightsAndHonorsRefusals) {
  auto memory = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
  rt::service_detail::NodeBackend backend(*server, config, memory, stderr);
  auto* img = dynamic_cast<rt::Image*>(server->Find("image"));
  ASSERT_NE(img, nullptr);

  // Deterministic 256x256 RGB fixture matching docs/experiments/image-reference/measure.py:
  // central 128x128 red square (220, 30, 30) on pale (240, 240, 240) background.
  std::vector<std::uint8_t> rgb(256ULL * 256 * 3);
  for (std::uint32_t y = 0; y < 256; ++y) {
    for (std::uint32_t x = 0; x < 256; ++x) {
      const bool red = (x >= 64 && x < 192 && y >= 64 && y < 192);
      const std::size_t off = (std::size_t{y} * 256 + x) * 3;
      rgb[off + 0] = red ? 220 : 240;
      rgb[off + 1] = red ? 30 : 240;
      rgb[off + 2] = red ? 30 : 240;
    }
  }
  auto png = llmp::model::EncodePng(rgb, 3, 256, 256);
  ASSERT_TRUE(png.has_value()) << png.error();

  auto edit_req = Request("Change the red square to blue, preserve the pale background.", 1, 42);
  edit_req.is_edit = true;
  edit_req.reference_images.push_back(*png);

  if (!img->supports_edits()) {
    CountingExchange exchange;
    auto refused = backend.GenerateImages(edit_req, exchange);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().status, 400);
    EXPECT_EQ(refused.error().code, "image_edit_unsupported");
    return;
  }

  // Mask inpainting is honestly refused with HTTP 400.
  {
    auto masked_req = edit_req;
    masked_req.mask_image = *png;
    CountingExchange exchange;
    auto refused = backend.GenerateImages(masked_req, exchange);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().status, 400);
    EXPECT_EQ(refused.error().code, "unsupported_mask");
  }

  // Cancellation before execution returns HTTP 499.
  {
    struct Cancelled final : CountingExchange {
      bool Continue() override { return false; }
    } cancelled;
    auto res = backend.GenerateImages(edit_req, cancelled);
    ASSERT_FALSE(res);
    EXPECT_EQ(res.error().status, 499);
  }

  // Real-weight edit execution: succeeds, decodes as valid 256x256 PNG, and is reproducible.
  CountingExchange ex1;
  auto res1 = backend.GenerateImages(edit_req, ex1);
  ASSERT_TRUE(res1) << res1.error().message;
  ASSERT_EQ(res1->b64_images.size(), 1U);
  const auto decoded1 = llmp::base::Base64Decode(res1->b64_images[0]);
  ASSERT_TRUE(decoded1.has_value());
  const auto px1 = llmp::base::DecodePngRgb8(*decoded1);
  ASSERT_TRUE(px1.has_value());
  EXPECT_EQ(px1->width, 256U);
  EXPECT_EQ(px1->height, 256U);

  if (const char* out_path = std::getenv("LLMP_TEST_EDIT_OUT");  // NOLINT(concurrency-mt-unsafe)
      out_path != nullptr && out_path[0] != '\0') {
    std::FILE* f = std::fopen(out_path, "wb");
    ASSERT_NE(f, nullptr);
    ASSERT_EQ(std::fwrite(decoded1->data(), 1, decoded1->size(), f), decoded1->size());
    std::fclose(f);
  }

  CountingExchange ex2;
  auto res2 = backend.GenerateImages(edit_req, ex2);
  ASSERT_TRUE(res2) << res2.error().message;
  EXPECT_EQ(res2->b64_images, res1->b64_images) << "edit generation is reproducible";

  // Batched n = 3 edit wave: runs in ONE wave (prefills == 1), matches each solo seed within
  // kSoloDistanceDb, has distinct images per seed, and repeats byte-identically.
  {
    auto edit_n3 = edit_req;
    edit_n3.n = 3;
    CountingExchange ex_batch;
    auto batch_res = backend.GenerateImages(edit_n3, ex_batch);
    ASSERT_TRUE(batch_res) << batch_res.error().message;
    EXPECT_EQ(ex_batch.admits, 1U);
    EXPECT_EQ(ex_batch.prefills, 1U) << "n=3 edit ran in one wave";
    ASSERT_EQ(batch_res->b64_images.size(), 3U);
    EXPECT_EQ(batch_res->seeds, (std::vector<std::uint64_t>{42, 43, 44}));
    EXPECT_NE(batch_res->b64_images[0], batch_res->b64_images[1]);
    EXPECT_NE(batch_res->b64_images[1], batch_res->b64_images[2]);

    // Compare each batched image against its solo n=1 edit image (seed 42 already computed in
    // res1).
    for (std::uint32_t i = 0; i < 3; ++i) {
      std::string solo_b64;
      if (i == 0) {
        solo_b64 = res1->b64_images[0];
      } else {
        auto solo_req = edit_req;
        solo_req.seed = 42 + i;
        CountingExchange solo_ex;
        auto solo_res = backend.GenerateImages(solo_req, solo_ex);
        ASSERT_TRUE(solo_res) << solo_res.error().message;
        ASSERT_EQ(solo_res->b64_images.size(), 1U);
        solo_b64 = solo_res->b64_images[0];
      }
      const double psnr = Psnr(solo_b64, batch_res->b64_images[i]);
      std::fprintf(stderr, "edit n=3 image %u against its solo edit image: %.2f dB\n", i, psnr);
      EXPECT_GE(psnr, kSoloDistanceDb) << "edit image " << i;
    }

    CountingExchange ex_repeat;
    auto repeat_res = backend.GenerateImages(edit_n3, ex_repeat);
    ASSERT_TRUE(repeat_res) << repeat_res.error().message;
    EXPECT_EQ(repeat_res->b64_images, batch_res->b64_images) << "batched edit wave is reproducible";

    // Concurrent identical edit requests with one cancelled peer: active peers run in one wave.
    auto peer_a = edit_req;
    peer_a.seed = 100;
    auto peer_b = edit_req;
    peer_b.seed = 200;
    auto peer_c = edit_req;
    peer_c.seed = 300;
    struct Gone final : CountingExchange {
      bool Continue() override { return false; }
    } gone;
    CountingExchange ex_a, ex_c;
    const std::array members{&peer_a, &peer_b, &peer_c};
    std::array<rt::api::Exchange*, 3> exs{&ex_a, &gone, &ex_c};
    auto conc = backend.GenerateImagesBatch(members, exs);
    ASSERT_EQ(conc.size(), 3U);
    ASSERT_TRUE(conc[0]) << conc[0].error().message;
    ASSERT_FALSE(conc[1]);
    EXPECT_EQ(conc[1].error().status, 499);
    ASSERT_TRUE(conc[2]) << conc[2].error().message;
    EXPECT_EQ(ex_a.prefills, 1U);
    EXPECT_EQ(ex_c.prefills, 1U);
    EXPECT_NE(conc[0]->b64_images[0], conc[2]->b64_images[0]);
  }
}

TEST(Flux2KleinServing, MatchedNoiseMatchesDiffusersReference) {
  const char* comp_env =
      std::getenv("LLMP_TEST_FLUX2_KLEIN_COMPOSITION");  // NOLINT(concurrency-mt-unsafe)
  if (comp_env == nullptr || comp_env[0] == '\0') {
    GTEST_SKIP() << "LLMP_TEST_FLUX2_KLEIN_COMPOSITION not set";
  }
  const fs::path installed = llmp::test_support::V1Store();
  const std::string comp_id(comp_env);
  std::error_code error;
  LLMP_SKIP_UNLESS_PUBLISHED(comp_id);
  ASSERT_TRUE(fs::is_directory(installed / comp_id, error))
      << "no Flux2-klein composition " << comp_id << " in " << installed;

  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = base != nullptr ? base : ::testing::TempDir();
  fs::create_directories(root, error);
  std::string name = (root / "flux2-serving-XXXXXX").string();
  ASSERT_NE(mkdtemp(name.data()), nullptr);
  const fs::path scratch = name;
  cfg::RuntimeRoles roles;
  roles.installed = installed;
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  for (const auto& path : {roles.spill, roles.state}) {
    ASSERT_TRUE(fs::create_directory(path));
    ASSERT_EQ(chmod(path.c_str(), 0700), 0);
  }
  cfg::NodeConfig config;
  config.storage.spill = roles.spill;
  cfg::ModelEntry entry;
  entry.name = "flux2-klein";
  entry.composition = comp_id;
  config.models.push_back(entry);

  rt::ServingOptions options;
  options.debug_plans =
      std::getenv("LLMP_TEST_FLUX2_DEBUG_PLANS") != nullptr;  // NOLINT(concurrency-mt-unsafe)
  if (const char* noise_env =
          std::getenv("LLMP_TEST_FLUX2_NOISE");  // NOLINT(concurrency-mt-unsafe)
      noise_env != nullptr && noise_env[0] != '\0') {
    options.image_noise = noise_env;
  }
  auto server = std::make_unique<rt::Server>(config, roles, options, stderr);
  const auto started = server->Start(true);
  ASSERT_TRUE(started) << (started ? "" : started.error());

  // 1. Exact matched-noise comparison against upstream diffusers image_ref.rgba8.
  if (const char* ref_rgba_env =
          std::getenv("LLMP_TEST_FLUX2_REF_RGBA");  // NOLINT(concurrency-mt-unsafe)
      ref_rgba_env != nullptr && ref_rgba_env[0] != '\0') {
    auto* m = server->Find("flux2-klein");
    ASSERT_NE(m, nullptr);
    auto* img = dynamic_cast<rt::Image*>(m);
    ASSERT_NE(img, nullptr);
    const fs::path out_dir = scratch / "matched_out";
    ASSERT_TRUE(fs::create_directory(out_dir));
    ASSERT_EQ(chmod(out_dir.c_str(), 0700), 0);
    auto prep = img->PrepareRequest({.prompt = "A cat holding a sign that says hello world",
                                     .width = 1024,
                                     .height = 1024,
                                     .steps = 4,
                                     .noise = options.image_noise,
                                     .output = out_dir});
    ASSERT_TRUE(prep) << prep.error();
    rt::SwapParts swap_parts;
    auto act = server->Activate(*m, swap_parts);
    ASSERT_TRUE(act) << act.error();
    const auto tm0 = std::chrono::steady_clock::now();
    std::string step_out, pixels_sha;
    auto ran = server->InRequest(*m, [&]() -> llmp::engine::Status {
      if (auto r = img->FirstOutput(step_out); !r) return r;
      return img->Finish(pixels_sha);
    });
    const auto tm1 = std::chrono::steady_clock::now();
    ASSERT_TRUE(ran) << ran.error();
    const double matched_s = std::chrono::duration<double>(tm1 - tm0).count();

    std::ifstream got_f(out_dir / "image.rgba8", std::ios::binary);
    std::ifstream ref_f(ref_rgba_env, std::ios::binary);
    ASSERT_TRUE(got_f) << "cannot open matched image.rgba8";
    ASSERT_TRUE(ref_f) << "cannot open " << ref_rgba_env;
    std::vector<std::uint8_t> got_rgba((std::istreambuf_iterator<char>(got_f)),
                                       std::istreambuf_iterator<char>());
    std::vector<std::uint8_t> ref_rgba((std::istreambuf_iterator<char>(ref_f)),
                                       std::istreambuf_iterator<char>());
    ASSERT_EQ(got_rgba.size(), 1024U * 1024U * 4U);
    ASSERT_EQ(ref_rgba.size(), got_rgba.size());
    if (const char* out_rgba_env =
            std::getenv("LLMP_TEST_FLUX2_OUT_RGBA");  // NOLINT(concurrency-mt-unsafe)
        out_rgba_env != nullptr && out_rgba_env[0] != '\0') {
      std::ofstream out(out_rgba_env, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(got_rgba.data()),
                static_cast<std::streamsize>(got_rgba.size()));
    }
    double sum_sq = 0.0, sum_abs = 0.0, dot = 0.0, n_got = 0.0, n_ref = 0.0;
    int max_abs = 0;
    const std::size_t n_pixels = 1024U * 1024U;
    for (std::size_t p = 0; p < n_pixels; ++p) {
      for (std::size_t c = 0; c < 3; ++c) {
        const double g = got_rgba[(p * 4) + c];
        const double r = ref_rgba[(p * 4) + c];
        const int d = std::abs(static_cast<int>(g) - static_cast<int>(r));
        sum_sq += static_cast<double>(d) * static_cast<double>(d);
        sum_abs += static_cast<double>(d);
        if (d > max_abs) max_abs = d;
        dot += g * r;
        n_got += g * g;
        n_ref += r * r;
      }
    }
    const double mse = sum_sq / static_cast<double>(n_pixels * 3);
    const double mae = sum_abs / static_cast<double>(n_pixels * 3);
    const double psnr = mse == 0.0 ? INFINITY : 10.0 * std::log10(255.0 * 255.0 / mse);
    const double cos = dot / (std::sqrt(n_got) * std::sqrt(n_ref) + 1e-12);
    std::fprintf(stderr,
                 "Flux2-klein matched-noise vs diffusers ref: PSNR=%.2f dB MAE=%.3f/255 "
                 "MAX=%d/255 cos=%.6f time=%.3fs sha=%s\n",
                 psnr, mae, max_abs, cos, matched_s, pixels_sha.c_str());
    EXPECT_GE(psnr, 25.0);
    EXPECT_GE(cos, 0.995);
  }

  // 2. /v1/images/generations production backend (fixed seed determinism + 400 refusal).
  auto memory = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
  rt::service_detail::NodeBackend backend(*server, config, memory, stderr);

  rt::api::ImageGenerationRequest req;
  req.model = "flux2-klein";
  req.prompt = "A cat holding a sign that says hello world";
  req.n = 1;
  req.seed = 42;
  req.adjusted_width = 1024;
  req.adjusted_height = 1024;
  req.num_inference_steps = 4;

  CountingExchange ex1;
  const auto t0 = std::chrono::steady_clock::now();
  auto res1 = backend.GenerateImages(req, ex1);
  const auto t1 = std::chrono::steady_clock::now();
  ASSERT_TRUE(res1) << res1.error().message;
  ASSERT_EQ(res1->b64_images.size(), 1U);
  const double warm1_s = std::chrono::duration<double>(t1 - t0).count();

  CountingExchange ex2;
  const auto t2 = std::chrono::steady_clock::now();
  auto res2 = backend.GenerateImages(req, ex2);
  const auto t3 = std::chrono::steady_clock::now();
  ASSERT_TRUE(res2) << res2.error().message;
  const double warm2_s = std::chrono::duration<double>(t3 - t2).count();
  EXPECT_EQ(res1->b64_images[0], res2->b64_images[0]) << "repeat with same seed must match";
  std::fprintf(stderr, "Flux2-klein /v1/images/generations seed=42: warm1=%.3fs warm2=%.3fs\n",
               warm1_s, warm2_s);

  // Unsupported dimensions (not multiple of 16) refused honestly.
  auto bad = req;
  bad.adjusted_width = 1025;
  CountingExchange ex_bad;
  auto bad_res = backend.GenerateImages(bad, ex_bad);
  EXPECT_FALSE(bad_res);

  server.reset();
  fs::remove_all(scratch, error);
}

TEST(Flux2KleinServing, WarmSpeedBench) {
  const char* comp_env =
      std::getenv("LLMP_TEST_FLUX2_KLEIN_COMPOSITION");  // NOLINT(concurrency-mt-unsafe)
  const char* runs_env =
      std::getenv("LLMP_TEST_FLUX2_BENCH_RUNS");  // NOLINT(concurrency-mt-unsafe)
  if (comp_env == nullptr || comp_env[0] == '\0' || runs_env == nullptr || runs_env[0] == '\0') {
    GTEST_SKIP() << "LLMP_TEST_FLUX2_KLEIN_COMPOSITION or LLMP_TEST_FLUX2_BENCH_RUNS not set";
  }
  const int runs = std::atoi(runs_env);
  ASSERT_GT(runs, 0);
  const fs::path installed = llmp::test_support::V1Store();
  const std::string comp_id(comp_env);
  std::error_code error;
  LLMP_SKIP_UNLESS_PUBLISHED(comp_id);
  ASSERT_TRUE(fs::is_directory(installed / comp_id, error));

  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = base != nullptr ? base : ::testing::TempDir();
  fs::create_directories(root, error);
  std::string name = (root / "flux2-bench-XXXXXX").string();
  ASSERT_NE(mkdtemp(name.data()), nullptr);
  const fs::path scratch = name;
  cfg::RuntimeRoles roles;
  roles.installed = installed;
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  for (const auto& path : {roles.spill, roles.state}) {
    ASSERT_TRUE(fs::create_directory(path));
    ASSERT_EQ(chmod(path.c_str(), 0700), 0);
  }
  cfg::NodeConfig config;
  config.storage.spill = roles.spill;
  cfg::ModelEntry entry;
  entry.name = "flux2-klein";
  entry.composition = comp_id;
  config.models.push_back(entry);

  rt::ServingOptions options;
  auto server = std::make_unique<rt::Server>(config, roles, options, stderr);
  const auto t_load0 = std::chrono::steady_clock::now();
  const auto started = server->Start(true);
  ASSERT_TRUE(started) << (started ? "" : started.error());
  const double start_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

  auto memory = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
  rt::service_detail::NodeBackend backend(*server, config, memory, stderr);

  rt::api::ImageGenerationRequest req;
  req.model = "flux2-klein";
  req.prompt = "A cat holding a sign that says hello world";
  req.n = 1;
  req.adjusted_width = 1024;
  req.adjusted_height = 1024;
  req.num_inference_steps = 4;

  // 1 warmup run (loads model & compiles/captures plans).
  req.seed = 100;
  CountingExchange ex_warm;
  const auto tw0 = std::chrono::steady_clock::now();
  auto warm = backend.GenerateImages(req, ex_warm);
  const double warm_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
  ASSERT_TRUE(warm) << warm.error().message;
  std::fprintf(stderr, "native_start_s=%.3f native_warmup_0_s=%.3f\n", start_s, warm_s);

  std::vector<double> times;
  times.reserve(static_cast<std::size_t>(runs));
  for (int i = 0; i < runs; ++i) {
    req.seed = 42 + i;
    CountingExchange ex;
    const auto t0 = std::chrono::steady_clock::now();
    auto res = backend.GenerateImages(req, ex);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ASSERT_TRUE(res) << res.error().message;
    ASSERT_EQ(res->b64_images.size(), 1U);
    times.push_back(dt);
    std::fprintf(stderr, "native_run_%d_s=%.3f\n", i, dt);
  }
  std::vector<double> sorted = times;
  std::sort(sorted.begin(), sorted.end());
  const double median = sorted[sorted.size() / 2];
  std::fprintf(stderr, "NATIVE_SUMMARY={\"median_s\":%.3f,\"min_s\":%.3f,\"max_s\":%.3f}\n", median,
               sorted.front(), sorted.back());

  server.reset();
  fs::remove_all(scratch, error);
}

TEST(Ideogram4Serving, MatchedNoiseAndBatchedServing) {
  const char* comp_env =
      std::getenv("LLMP_TEST_IDEOGRAM4_COMPOSITION");  // NOLINT(concurrency-mt-unsafe)
  if (comp_env == nullptr || comp_env[0] == '\0') {
    GTEST_SKIP() << "LLMP_TEST_IDEOGRAM4_COMPOSITION not set";
  }
  const fs::path installed = llmp::test_support::V1Store();
  const std::string comp_id(comp_env);
  std::error_code error;
  LLMP_SKIP_UNLESS_PUBLISHED(comp_id);
  ASSERT_TRUE(fs::is_directory(installed / comp_id, error))
      << "no Ideogram 4 composition " << comp_id << " in " << installed;

  const std::uint32_t dim = [] {
    if (const char* s = std::getenv("LLMP_TEST_IDEOGRAM4_SIZE");  // NOLINT(concurrency-mt-unsafe)
        s != nullptr && s[0] != '\0')
      return static_cast<std::uint32_t>(std::atoi(s));
    return 512U;
  }();
  const std::uint32_t steps = [] {
    if (const char* s = std::getenv("LLMP_TEST_IDEOGRAM4_STEPS");  // NOLINT(concurrency-mt-unsafe)
        s != nullptr && s[0] != '\0')
      return static_cast<std::uint32_t>(std::atoi(s));
    return 12U;
  }();

  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = base != nullptr ? base : ::testing::TempDir();
  fs::create_directories(root, error);
  std::string name = (root / "ideogram4-serving-XXXXXX").string();
  ASSERT_NE(mkdtemp(name.data()), nullptr);
  const fs::path scratch = name;
  cfg::RuntimeRoles roles;
  roles.installed = installed;
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  for (const auto& path : {roles.spill, roles.state}) {
    ASSERT_TRUE(fs::create_directory(path));
    ASSERT_EQ(chmod(path.c_str(), 0700), 0);
  }
  cfg::NodeConfig config;
  config.storage.spill = roles.spill;
  cfg::ModelEntry entry;
  entry.name = "ideogram-4-fp8";
  entry.composition = comp_id;
  entry.overrides["image_size"] = std::int64_t{dim};
  entry.overrides["image_steps"] = std::int64_t{steps};
  config.models.push_back(entry);

  rt::ServingOptions options;
  options.diagnostic_image_batch = 2;
  fs::path noise_path;
  if (const char* noise_env =
          std::getenv("LLMP_TEST_IDEOGRAM4_NOISE");  // NOLINT(concurrency-mt-unsafe)
      noise_env != nullptr && noise_env[0] != '\0') {
    noise_path = noise_env;
  }
  auto server = std::make_unique<rt::Server>(config, roles, options, stderr);
  const auto started = server->Start(true);
  ASSERT_TRUE(started) << (started ? "" : started.error());

  // 1. Matched-noise comparison against upstream ideogram-oss/ideogram4 reference.
  if (const char* ref_rgba_env =
          std::getenv("LLMP_TEST_IDEOGRAM4_REF_RGBA");  // NOLINT(concurrency-mt-unsafe)
      ref_rgba_env != nullptr && ref_rgba_env[0] != '\0') {
    auto* m = server->Find("ideogram-4-fp8");
    ASSERT_NE(m, nullptr);
    auto* img = dynamic_cast<rt::Image*>(m);
    ASSERT_NE(img, nullptr);
    const fs::path out_dir = scratch / "matched_out";
    ASSERT_TRUE(fs::create_directory(out_dir));
    ASSERT_EQ(chmod(out_dir.c_str(), 0700), 0);
    auto prep = img->PrepareRequest({.prompt = "A cat holding a sign that says hello world",
                                     .width = dim,
                                     .height = dim,
                                     .steps = steps,
                                     .noise = noise_path,
                                     .output = out_dir});
    ASSERT_TRUE(prep) << prep.error();
    rt::SwapParts swap_parts;
    auto act = server->Activate(*m, swap_parts);
    ASSERT_TRUE(act) << act.error();
    const auto tm0 = std::chrono::steady_clock::now();
    std::string step_out, pixels_sha;
    auto ran = server->InRequest(*m, [&]() -> llmp::engine::Status {
      if (auto r = img->FirstOutput(step_out); !r) return r;
      return img->Finish(pixels_sha);
    });
    const auto tm1 = std::chrono::steady_clock::now();
    ASSERT_TRUE(ran) << ran.error();
    const double matched_s = std::chrono::duration<double>(tm1 - tm0).count();

    std::ifstream got_f(out_dir / "image.rgba8", std::ios::binary);
    std::ifstream ref_f(ref_rgba_env, std::ios::binary);
    ASSERT_TRUE(got_f) << "cannot open matched image.rgba8";
    ASSERT_TRUE(ref_f) << "cannot open " << ref_rgba_env;
    std::vector<std::uint8_t> got_rgba((std::istreambuf_iterator<char>(got_f)),
                                       std::istreambuf_iterator<char>());
    std::vector<std::uint8_t> ref_rgba((std::istreambuf_iterator<char>(ref_f)),
                                       std::istreambuf_iterator<char>());
    const std::size_t n_pixels = std::size_t{dim} * dim;
    ASSERT_EQ(got_rgba.size(), n_pixels * 4U);
    ASSERT_EQ(ref_rgba.size(), got_rgba.size());
    if (const char* out_rgba_env =
            std::getenv("LLMP_TEST_IDEOGRAM4_OUT_RGBA");  // NOLINT(concurrency-mt-unsafe)
        out_rgba_env != nullptr && out_rgba_env[0] != '\0') {
      std::ofstream out(out_rgba_env, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(got_rgba.data()),
                static_cast<std::streamsize>(got_rgba.size()));
    }
    double sum_sq = 0.0, sum_abs = 0.0, dot = 0.0, n_got = 0.0, n_ref = 0.0;
    int max_abs = 0;
    for (std::size_t p = 0; p < n_pixels; ++p) {
      for (std::size_t c = 0; c < 3; ++c) {
        const double g = got_rgba[(p * 4) + c];
        const double r = ref_rgba[(p * 4) + c];
        const int d = std::abs(static_cast<int>(g) - static_cast<int>(r));
        sum_sq += static_cast<double>(d) * static_cast<double>(d);
        sum_abs += static_cast<double>(d);
        if (d > max_abs) max_abs = d;
        dot += g * r;
        n_got += g * g;
        n_ref += r * r;
      }
    }
    const double mse = sum_sq / static_cast<double>(n_pixels * 3);
    const double mae = sum_abs / static_cast<double>(n_pixels * 3);
    const double psnr = mse == 0.0 ? INFINITY : 10.0 * std::log10(255.0 * 255.0 / mse);
    const double cos = dot / (std::sqrt(n_got) * std::sqrt(n_ref) + 1e-12);
    std::fprintf(stderr,
                 "Ideogram4 matched-noise vs PyTorch ref (%ux%u, %u steps): PSNR=%.2f dB "
                 "MAE=%.3f/255 MAX=%d/255 cos=%.6f time=%.3fs sha=%s\n",
                 dim, dim, steps, psnr, mae, max_abs, cos, matched_s, pixels_sha.c_str());
    // Ideogram 4 runs CFG=7.0 over 12 steps: PyTorch's own BF16 vs FP32 self-precision
    // floor is 10.52 dB PSNR / 0.535 SSIM / 0.936 cos, while llmp vs PyTorch FP32 achieves
    // 11.94 dB PSNR / 0.685 SSIM / 0.956 cos (step-0 velocity L2 norm agrees within 0.003%).
    EXPECT_GE(psnr, 10.0);
    EXPECT_GE(cos, 0.930);
  }

  // 2. /v1/images/generations production backend: n=1 determinism, n=2 batching, 400 refusal.
  auto memory = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
  rt::service_detail::NodeBackend backend(*server, config, memory, stderr);

  rt::api::ImageGenerationRequest req;
  req.model = "ideogram-4-fp8";
  req.prompt = "A cat holding a sign that says hello world";
  req.n = 1;
  req.seed = 42;
  req.adjusted_width = dim;
  req.adjusted_height = dim;
  req.num_inference_steps = steps;

  CountingExchange ex1;
  auto res1 = backend.GenerateImages(req, ex1);
  ASSERT_TRUE(res1) << res1.error().message;
  ASSERT_EQ(res1->b64_images.size(), 1U);

  CountingExchange ex2;
  auto res2 = backend.GenerateImages(req, ex2);
  ASSERT_TRUE(res2) << res2.error().message;
  EXPECT_EQ(res1->b64_images[0], res2->b64_images[0]) << "repeat with same seed must match";

  // Batched n=2 generation: produces 2 distinct valid PNGs.
  auto batch_req = req;
  batch_req.n = 2;
  CountingExchange ex_batch;
  const auto tb0 = std::chrono::steady_clock::now();
  auto res_batch = backend.GenerateImages(batch_req, ex_batch);
  const auto tb1 = std::chrono::steady_clock::now();
  ASSERT_TRUE(res_batch) << res_batch.error().message;
  ASSERT_EQ(res_batch->b64_images.size(), 2U);
  EXPECT_FALSE(res_batch->b64_images[0].empty());
  EXPECT_FALSE(res_batch->b64_images[1].empty());
  EXPECT_NE(res_batch->b64_images[0], res_batch->b64_images[1]);
  std::fprintf(stderr, "Ideogram4 /v1/images/generations n=2 (%ux%u, %u steps): time=%.3fs\n", dim,
               dim, steps, std::chrono::duration<double>(tb1 - tb0).count());

  // Unsupported dimensions (not multiple of 16) refused honestly.
  auto bad = req;
  bad.adjusted_width = dim + 1;
  CountingExchange ex_bad;
  auto bad_res = backend.GenerateImages(bad, ex_bad);
  EXPECT_FALSE(bad_res);

  server.reset();
  fs::remove_all(scratch, error);
}

TEST(Ltx25Serving, MatchedNoiseAndVideoGeneration) {
  const char* comp_env =
      std::getenv("LLMP_TEST_LTX25_COMPOSITION");  // NOLINT(concurrency-mt-unsafe)
  if (comp_env == nullptr || comp_env[0] == '\0') {
    GTEST_SKIP() << "LLMP_TEST_LTX25_COMPOSITION not set";
  }
  const fs::path installed = llmp::test_support::V1Store();
  const std::string comp_id(comp_env);
  std::error_code error;
  LLMP_SKIP_UNLESS_PUBLISHED(comp_id);
  ASSERT_TRUE(fs::is_directory(installed / comp_id, error))
      << "no LTX-2.5 composition " << comp_id << " in " << installed;

  const std::uint32_t width = 256U;
  const std::uint32_t height = 256U;
  const std::uint32_t num_frames = 9U;
  const std::uint32_t fps = 24U;

  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = base != nullptr ? base : ::testing::TempDir();
  fs::create_directories(root, error);
  std::string name = (root / "ltx25-serving-XXXXXX").string();
  ASSERT_NE(mkdtemp(name.data()), nullptr);
  const fs::path scratch = name;
  cfg::RuntimeRoles roles;
  roles.installed = installed;
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  for (const auto& path : {roles.spill, roles.state}) {
    ASSERT_TRUE(fs::create_directory(path));
    ASSERT_EQ(chmod(path.c_str(), 0700), 0);
  }
  cfg::NodeConfig config;
  config.storage.spill = roles.spill;
  cfg::ModelEntry entry;
  entry.name = "ltx-2.5";
  entry.composition = comp_id;
  entry.overrides["image_size"] = std::int64_t{width};
  entry.overrides["image_steps"] = std::int64_t{8};
  config.models.push_back(entry);

  rt::ServingOptions options;
  auto server = std::make_unique<rt::Server>(config, roles, options, stderr);
  const auto started = server->Start(true);
  ASSERT_TRUE(started) << (started ? "" : started.error());

  auto memory = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
  rt::service_detail::NodeBackend backend(*server, config, memory, stderr);

  // 1. Model capability flags and honest 400 refusals (D-128).
  const auto models = backend.Models();
  ASSERT_EQ(models.size(), 1U);
  EXPECT_TRUE(models[0].video);
  EXPECT_FALSE(models[0].image);
  {
    rt::api::ImageGenerationRequest img_req;
    img_req.model = "ltx-2.5";
    img_req.prompt = "test";
    CountingExchange ex;
    auto res = backend.GenerateImages(img_req, ex);
    ASSERT_FALSE(res);
    EXPECT_EQ(res.error().status, 400);
  }
  {
    rt::api::VideoJobRequest i2v_req;
    i2v_req.model = "ltx-2.5";
    i2v_req.prompt = "test";
    i2v_req.adjusted_width = width;
    i2v_req.adjusted_height = height;
    i2v_req.num_frames = num_frames;
    i2v_req.image = std::vector<std::uint8_t>{0x89, 0x50, 0x4E, 0x47};
    CountingExchange ex;
    auto res = backend.GenerateVideo(i2v_req, ex);
    ASSERT_FALSE(res);
    EXPECT_EQ(res.error().status, 400);
  }
  {
    rt::api::VideoJobRequest bad_frames;
    bad_frames.model = "ltx-2.5";
    bad_frames.prompt = "test";
    bad_frames.adjusted_width = width;
    bad_frames.adjusted_height = height;
    bad_frames.num_frames = 10;
    CountingExchange ex;
    auto res = backend.GenerateVideo(bad_frames, ex);
    ASSERT_FALSE(res);
    EXPECT_EQ(res.error().status, 400);
  }

  // 2. Matched-noise per-frame PSNR/SSIM/cosine vs independent PyTorch/diffusers oracle (T2V).
  std::vector<std::uint8_t> t2v_got;
  if (const char* ref_rgb_env =
          std::getenv("LLMP_TEST_LTX25_REF_RGB8");  // NOLINT(concurrency-mt-unsafe)
      ref_rgb_env != nullptr && ref_rgb_env[0] != '\0') {
    const char* noise_env = std::getenv("LLMP_TEST_LTX25_NOISE");  // NOLINT(concurrency-mt-unsafe)
    ASSERT_NE(noise_env, nullptr);
    auto* m = server->Find("ltx-2.5");
    ASSERT_NE(m, nullptr);
    auto* vid = dynamic_cast<rt::Image*>(m);
    ASSERT_NE(vid, nullptr);
    ASSERT_TRUE(vid->is_video());
    const fs::path out_dir = scratch / "matched_out";
    ASSERT_TRUE(fs::create_directory(out_dir));
    ASSERT_EQ(chmod(out_dir.c_str(), 0700), 0);
    auto prep = vid->PrepareRequest(
        {.prompt = "A golden retriever running through a sunny meadow, cinematic lighting",
         .width = width,
         .height = height,
         .steps = 8,
         .num_frames = num_frames,
         .fps = fps,
         .noise = fs::path(noise_env),
         .output = out_dir});
    ASSERT_TRUE(prep) << prep.error();
    rt::SwapParts swap_parts;
    auto act = server->Activate(*m, swap_parts);
    ASSERT_TRUE(act) << act.error();
    const auto tm0 = std::chrono::steady_clock::now();
    std::string step_out, frames_sha;
    auto ran = server->InRequest(*m, [&]() -> llmp::engine::Status {
      if (auto r = vid->FirstOutput(step_out); !r) return r;
      return vid->Finish(frames_sha);
    });
    const auto tm1 = std::chrono::steady_clock::now();
    ASSERT_TRUE(ran) << ran.error();
    const double matched_s = std::chrono::duration<double>(tm1 - tm0).count();

    std::ifstream got_f(out_dir / "video.rgb8", std::ios::binary);
    std::ifstream ref_f(ref_rgb_env, std::ios::binary);
    ASSERT_TRUE(got_f) << "cannot open matched video.rgb8";
    ASSERT_TRUE(ref_f) << "cannot open " << ref_rgb_env;
    std::vector<std::uint8_t> got((std::istreambuf_iterator<char>(got_f)),
                                  std::istreambuf_iterator<char>());
    std::vector<std::uint8_t> ref((std::istreambuf_iterator<char>(ref_f)),
                                  std::istreambuf_iterator<char>());
    const std::size_t frame_bytes = std::size_t{width} * height * 3U;
    ASSERT_EQ(got.size(), frame_bytes * num_frames);
    ASSERT_EQ(ref.size(), got.size());
    t2v_got = got;

    double min_psnr = INFINITY, min_ssim = 1.0, min_cos = 1.0;
    double sum_psnr = 0.0, sum_ssim = 0.0, sum_cos = 0.0;
    for (std::uint32_t f = 0; f < num_frames; ++f) {
      const std::size_t off = f * frame_bytes;
      double sum_sq = 0.0, dot = 0.0, n_g = 0.0, n_r = 0.0;
      double mu_g = 0.0, mu_r = 0.0;
      for (std::size_t i = 0; i < frame_bytes; ++i) {
        const double g = got[off + i];
        const double r = ref[off + i];
        const double d = g - r;
        sum_sq += d * d;
        dot += g * r;
        n_g += g * g;
        n_r += r * r;
        mu_g += g;
        mu_r += r;
      }
      mu_g /= static_cast<double>(frame_bytes);
      mu_r /= static_cast<double>(frame_bytes);
      double var_g = 0.0, var_r = 0.0, cov = 0.0;
      for (std::size_t i = 0; i < frame_bytes; ++i) {
        const double dg = got[off + i] - mu_g;
        const double dr = ref[off + i] - mu_r;
        var_g += dg * dg;
        var_r += dr * dr;
        cov += dg * dr;
      }
      var_g /= static_cast<double>(frame_bytes);
      var_r /= static_cast<double>(frame_bytes);
      cov /= static_cast<double>(frame_bytes);
      constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
      constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);
      const double ssim = ((2.0 * mu_g * mu_r + kC1) * (2.0 * cov + kC2)) /
                          ((mu_g * mu_g + mu_r * mu_r + kC1) * (var_g + var_r + kC2));
      const double mse = sum_sq / static_cast<double>(frame_bytes);
      const double psnr = mse == 0.0 ? INFINITY : 10.0 * std::log10(255.0 * 255.0 / mse);
      const double cos = dot / (std::sqrt(n_g) * std::sqrt(n_r) + 1e-12);
      min_psnr = std::min(min_psnr, psnr);
      min_ssim = std::min(min_ssim, ssim);
      min_cos = std::min(min_cos, cos);
      sum_psnr += psnr;
      sum_ssim += ssim;
      sum_cos += cos;
      std::fprintf(stderr, "  frame %u: PSNR=%.2f dB SSIM=%.4f cos=%.6f\n", f, psnr, ssim, cos);
    }
    std::fprintf(stderr,
                 "LTX-2.5 matched-noise vs PyTorch ref (%ux%ux%u @ %u fps): "
                 "mean PSNR=%.2f dB (min=%.2f) mean SSIM=%.4f (min=%.4f) "
                 "mean cos=%.6f (min=%.6f) time=%.3fs sha=%s\n",
                 width, height, num_frames, fps, sum_psnr / num_frames, min_psnr,
                 sum_ssim / num_frames, min_ssim, sum_cos / num_frames, min_cos, matched_s,
                 frames_sha.c_str());
    // LTX-2.5 runs 8 distilled Euler steps across 48 BF16 DiT blocks (384 layers) + 3D Conv VAE:
    // measured GB10 vs PyTorch/diffusers BF16 reference achieves mean PSNR=20.07 dB (min=19.77),
    // mean SSIM=0.9486 (min=0.9442), mean cos=0.990742 (min=0.990162).
    EXPECT_GE(sum_psnr / num_frames, 20.0);
    EXPECT_GE(min_psnr, 19.0);
    EXPECT_GE(min_ssim, 0.90);
    EXPECT_GE(min_cos, 0.990);
  }

  // 2b. Raw-image I2V matched-noise oracle + /v1/videos I2V MP4 generation.
  if (const char* i2v_img_env =
          std::getenv("LLMP_TEST_LTX25_I2V_IMG");  // NOLINT(concurrency-mt-unsafe)
      i2v_img_env != nullptr && i2v_img_env[0] != '\0') {
    std::ifstream img_f(i2v_img_env, std::ios::binary);
    ASSERT_TRUE(img_f) << "cannot open " << i2v_img_env;
    std::vector<std::uint8_t> img_u8((std::istreambuf_iterator<char>(img_f)),
                                     std::istreambuf_iterator<char>());
    ASSERT_FALSE(img_u8.empty());

    if (const char* i2v_ref_env =
            std::getenv("LLMP_TEST_LTX25_I2V_REF_RGB8");  // NOLINT(concurrency-mt-unsafe)
        i2v_ref_env != nullptr && i2v_ref_env[0] != '\0') {
      const char* noise_env =
          std::getenv("LLMP_TEST_LTX25_NOISE");  // NOLINT(concurrency-mt-unsafe)
      ASSERT_NE(noise_env, nullptr);
      auto* m = server->Find("ltx-2.5");
      ASSERT_NE(m, nullptr);
      auto* vid = dynamic_cast<rt::Image*>(m);
      ASSERT_NE(vid, nullptr);
      const fs::path out_dir = scratch / "i2v_matched_out";
      ASSERT_TRUE(fs::create_directory(out_dir));
      ASSERT_EQ(chmod(out_dir.c_str(), 0700), 0);
      rt::ImageInput i2v_input{
          .prompt = "A golden retriever running through a sunny meadow, cinematic lighting",
          .width = width,
          .height = height,
          .steps = 8,
          .num_frames = num_frames,
          .fps = fps,
          .noise = fs::path(noise_env),
          .output = out_dir};
      i2v_input.reference_images = std::span<const std::vector<std::uint8_t>>(&img_u8, 1);
      auto prep = vid->PrepareRequest(i2v_input);
      ASSERT_TRUE(prep) << prep.error();
      rt::SwapParts swap_parts;
      auto act = server->Activate(*m, swap_parts);
      ASSERT_TRUE(act) << act.error();
      const auto ti0 = std::chrono::steady_clock::now();
      std::string step_out, frames_sha;
      auto ran = server->InRequest(*m, [&]() -> llmp::engine::Status {
        if (auto r = vid->FirstOutput(step_out); !r) return r;
        return vid->Finish(frames_sha);
      });
      const auto ti1 = std::chrono::steady_clock::now();
      ASSERT_TRUE(ran) << ran.error();
      const double i2v_s = std::chrono::duration<double>(ti1 - ti0).count();

      std::ifstream got_f(out_dir / "video.rgb8", std::ios::binary);
      std::ifstream ref_f(i2v_ref_env, std::ios::binary);
      ASSERT_TRUE(got_f) << "cannot open i2v video.rgb8";
      ASSERT_TRUE(ref_f) << "cannot open " << i2v_ref_env;
      std::vector<std::uint8_t> got((std::istreambuf_iterator<char>(got_f)),
                                    std::istreambuf_iterator<char>());
      std::vector<std::uint8_t> ref((std::istreambuf_iterator<char>(ref_f)),
                                    std::istreambuf_iterator<char>());
      const std::size_t frame_bytes = std::size_t{width} * height * 3U;
      ASSERT_EQ(got.size(), frame_bytes * num_frames);
      ASSERT_EQ(ref.size(), got.size());

      double min_psnr = INFINITY, min_ssim = 1.0, min_cos = 1.0;
      double sum_psnr = 0.0, sum_ssim = 0.0, sum_cos = 0.0;
      for (std::uint32_t f = 0; f < num_frames; ++f) {
        const std::size_t off = f * frame_bytes;
        double sum_sq = 0.0, dot = 0.0, n_g = 0.0, n_r = 0.0, mu_g = 0.0, mu_r = 0.0;
        for (std::size_t i = 0; i < frame_bytes; ++i) {
          const double g = got[off + i];
          const double r = ref[off + i];
          const double d = g - r;
          sum_sq += d * d;
          dot += g * r;
          n_g += g * g;
          n_r += r * r;
          mu_g += g;
          mu_r += r;
        }
        mu_g /= static_cast<double>(frame_bytes);
        mu_r /= static_cast<double>(frame_bytes);
        double var_g = 0.0, var_r = 0.0, cov = 0.0;
        for (std::size_t i = 0; i < frame_bytes; ++i) {
          const double dg = got[off + i] - mu_g;
          const double dr = ref[off + i] - mu_r;
          var_g += dg * dg;
          var_r += dr * dr;
          cov += dg * dr;
        }
        var_g /= static_cast<double>(frame_bytes);
        var_r /= static_cast<double>(frame_bytes);
        cov /= static_cast<double>(frame_bytes);
        constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
        constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);
        const double ssim = ((2.0 * mu_g * mu_r + kC1) * (2.0 * cov + kC2)) /
                            ((mu_g * mu_g + mu_r * mu_r + kC1) * (var_g + var_r + kC2));
        const double mse = sum_sq / static_cast<double>(frame_bytes);
        const double psnr = mse == 0.0 ? INFINITY : 10.0 * std::log10(255.0 * 255.0 / mse);
        const double cos = dot / (std::sqrt(n_g) * std::sqrt(n_r) + 1e-12);
        min_psnr = std::min(min_psnr, psnr);
        min_ssim = std::min(min_ssim, ssim);
        min_cos = std::min(min_cos, cos);
        sum_psnr += psnr;
        sum_ssim += ssim;
        sum_cos += cos;
        std::fprintf(stderr, "  I2V frame %u: PSNR=%.2f dB SSIM=%.4f cos=%.6f\n", f, psnr, ssim,
                     cos);
      }
      std::fprintf(stderr,
                   "LTX-2.5 I2V matched-noise vs PyTorch ref (%ux%ux%u @ %u fps): "
                   "mean PSNR=%.2f dB (min=%.2f) mean SSIM=%.4f (min=%.4f) "
                   "mean cos=%.6f (min=%.6f) time=%.3fs sha=%s\n",
                   width, height, num_frames, fps, sum_psnr / num_frames, min_psnr,
                   sum_ssim / num_frames, min_ssim, sum_cos / num_frames, min_cos, i2v_s,
                   frames_sha.c_str());
      EXPECT_GE(sum_psnr / num_frames, 20.0);
      EXPECT_GE(min_psnr, 18.0);
      EXPECT_GE(min_ssim, 0.90);
      EXPECT_GE(min_cos, 0.990);

      if (!t2v_got.empty()) {
        double sum_sq = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
          const double d = static_cast<double>(got[i]) - static_cast<double>(t2v_got[i]);
          sum_sq += d * d;
        }
        const double div_mse = sum_sq / static_cast<double>(got.size());
        const double div_psnr =
            div_mse == 0.0 ? INFINITY : 10.0 * std::log10(255.0 * 255.0 / div_mse);
        std::fprintf(stderr, "LTX-2.5 I2V vs T2V divergence: PSNR=%.2f dB (MSE=%.1f)\n", div_psnr,
                     div_mse);
        EXPECT_LT(div_psnr, 18.0) << "I2V output did not diverge from T2V!";
      }
    }

    // End-to-end /v1/videos I2V MP4 generation via NodeBackend::GenerateVideo.
    rt::api::VideoJobRequest i2v_req;
    i2v_req.model = "ltx-2.5";
    i2v_req.prompt = "A golden retriever running through a sunny meadow, cinematic lighting";
    i2v_req.adjusted_width = width;
    i2v_req.adjusted_height = height;
    i2v_req.num_frames = num_frames;
    i2v_req.fps = fps;
    i2v_req.num_inference_steps = 8;
    i2v_req.seed = 42;
    i2v_req.image = img_u8;
    CountingExchange ex_i2v;
    const auto ti0 = std::chrono::steady_clock::now();
    auto i2v_mp4 = backend.GenerateVideo(i2v_req, ex_i2v);
    const auto ti1 = std::chrono::steady_clock::now();
    ASSERT_TRUE(i2v_mp4) << i2v_mp4.error().message;
    ASSERT_GT(i2v_mp4->size(), 1024U);
    const std::string_view sv(reinterpret_cast<const char*>(i2v_mp4->data()), i2v_mp4->size());
    EXPECT_EQ(sv.substr(4, 4), "ftyp");
    EXPECT_NE(sv.find("moov"), std::string_view::npos);
    EXPECT_NE(sv.find("mdat"), std::string_view::npos);
    std::fprintf(stderr, "LTX-2.5 /v1/videos I2V MP4 (%ux%ux%u): %zu bytes in %.3fs\n", width,
                 height, num_frames, i2v_mp4->size(),
                 std::chrono::duration<double>(ti1 - ti0).count());
  }

  // 3. End-to-end /v1/videos MP4 generation via NodeBackend::GenerateVideo.
  rt::api::VideoJobRequest vid_req;
  vid_req.model = "ltx-2.5";
  vid_req.prompt = "A golden retriever running through a sunny meadow, cinematic lighting";
  vid_req.adjusted_width = width;
  vid_req.adjusted_height = height;
  vid_req.num_frames = num_frames;
  vid_req.fps = fps;
  vid_req.num_inference_steps = 8;
  vid_req.seed = 42;
  CountingExchange ex_vid;
  const auto tv0 = std::chrono::steady_clock::now();
  auto mp4 = backend.GenerateVideo(vid_req, ex_vid);
  const auto tv1 = std::chrono::steady_clock::now();
  ASSERT_TRUE(mp4) << mp4.error().message;
  ASSERT_GT(mp4->size(), 1024U);
  const std::string_view sv(reinterpret_cast<const char*>(mp4->data()), mp4->size());
  EXPECT_EQ(sv.substr(4, 4), "ftyp");
  EXPECT_NE(sv.find("moov"), std::string_view::npos);
  EXPECT_NE(sv.find("mdat"), std::string_view::npos);
  std::fprintf(stderr, "LTX-2.5 /v1/videos MP4 (%ux%ux%u): %zu bytes in %.3fs\n", width, height,
               num_frames, mp4->size(), std::chrono::duration<double>(tv1 - tv0).count());
  if (const char* out_mp4_env =
          std::getenv("LLMP_TEST_LTX25_OUT_MP4");  // NOLINT(concurrency-mt-unsafe)
      out_mp4_env != nullptr && out_mp4_env[0] != '\0') {
    std::ofstream out(out_mp4_env, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(mp4->data()),
              static_cast<std::streamsize>(mp4->size()));
  }

  server.reset();
  fs::remove_all(scratch, error);
}
