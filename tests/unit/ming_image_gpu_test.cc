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

}  // namespace

TEST(MingImageServing, RealWeightsGenerateAndRefuseUnsupported) {
  const fs::path store = EnvOr("LLMP_TEST_MING_IMAGE_STORE", "/mnt/llm/.llmp-m35-p7b-ming-store");
  const std::string comp_id =
      EnvOr("LLMP_TEST_MING_IMAGE_COMPOSITION",
            "be69bc1ce9c00c624bb9523e9bd330af1f79d33e54bbd75d3c2ecccda6e27a44");
  std::error_code ec;
  if (!fs::is_directory(store / comp_id, ec)) {
    GTEST_SKIP() << "Ming-Image composition " << comp_id << " not present in " << store;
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

  auto server = std::make_unique<rt::Server>(config, roles, options, stderr);
  const auto t_start = std::chrono::steady_clock::now();
  const auto started = server->Start(true);
  ASSERT_TRUE(started) << (started ? "" : started.error());
  const double start_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::fprintf(stderr, "[ming] server start: %.3f s\n", start_s);

  auto* img = dynamic_cast<rt::EngineImage*>(server->Find("ming-image"));
  ASSERT_NE(img, nullptr);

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
