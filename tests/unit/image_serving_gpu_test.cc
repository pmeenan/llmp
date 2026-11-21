// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen-Image-2.1 served through the production path (label `models`):
// `Server::Start` registers the published composition from the v1 store and
// `NodeBackend::GenerateImages` runs it as `/v1/images/generations` does.
// An n-image request is n full denoising runs with seeds base + i, so image
// i must equal the single image of an n = 1 request with that seed (the n = 1
// path is the one the numerical gate of image_generation_gpu_test checks
// against the Qwen-Image-2.1 reference), a repeat of one seed must be byte
// equal, and a different seed must differ.

#include <gtest/gtest.h>
#include <sys/stat.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "image_published.h"
#include "runtime/memory_guard.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "v1_frozen.h"

namespace rt = llmp::runtime;
namespace cfg = llmp::config;
namespace fs = std::filesystem;

namespace {

class CountingExchange final : public rt::api::Exchange {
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

}  // namespace

TEST_F(ImageGenerationServing, NImagesAreTheSingleImagesOfConsecutiveSeeds) {
  auto memory = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
  rt::service_detail::NodeBackend backend(*server, config, memory, stderr);
  const auto generate = [&](std::uint32_t n, std::uint64_t seed) {
    rt::api::ImageGenerationRequest request;
    request.model = "image";
    request.prompt = "a lighthouse on a cliff at dusk";
    request.n = n;
    request.seed = seed;
    request.adjusted_width = 256;
    request.adjusted_height = 256;
    request.num_inference_steps = 4;
    CountingExchange exchange;
    auto result = backend.GenerateImages(request, exchange);
    EXPECT_EQ(exchange.admits, 1U);
    EXPECT_EQ(exchange.prefills, n) << "one prompt pass per image";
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
    EXPECT_EQ(single->b64_images[0], three->b64_images[i]) << "image " << i;
  }
  const auto repeat = generate(1, 4242);
  ASSERT_TRUE(repeat) << repeat.error().message;
  EXPECT_EQ(repeat->b64_images[0], three->b64_images[0]) << "a seed is reproducible";
}
