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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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
    const auto id = llmp::test_support::QwenImageComposition();
    ASSERT_FALSE(id.empty());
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
