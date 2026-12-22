// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Real-weight Muse Glimmer 1.5 ViT-G/14 vision tower (`--component vision`)
// GPU feature-parity verification against an independent PyTorch/transformers
// reference on a non-square 560x840 (40x60 patch -> 20x30 merged = 600x6656)
// image, covering BF16, QAD NVFP4, Packed INT4, and GGUF mmproj artifacts.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact_writer.h"
#include "runtime/component_admission.h"
#include "runtime/engine_pipeline.h"
#include "runtime/serving.h"
#include "spec/spec.h"
#include "spec/stored.h"
#include "v1_frozen.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace sp = llmp::spec;

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 1ULL << 30U;
constexpr std::uint64_t kTowerCap = 12ULL << 30U;
constexpr std::uint32_t kWidth = 560;
constexpr std::uint32_t kHeight = 840;
constexpr std::uint64_t kMergedW = 20;
constexpr std::uint64_t kMergedH = 30;
constexpr std::uint64_t kRows = kMergedW * kMergedH;
constexpr std::uint64_t kChannels = 6656;

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};

std::string ReadBytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<float> ReadF32(const fs::path& path) {
  const std::string raw = ReadBytes(path);
  std::vector<float> out(raw.size() / sizeof(float));
  if (!out.empty()) std::memcpy(out.data(), raw.data(), out.size() * sizeof(float));
  return out;
}

struct Spread {
  double max_abs = 0.0;
  double rel_rms = 0.0;
  double min_cosine = 1.0;
  double mean_cosine = 1.0;
};

// Compare native WHCN planes [w, h, channels, 1] against reference row-major [rows, channels].
Spread ComparePlanesToRows(std::span<const float> native, std::span<const float> ref,
                           std::uint64_t rows, std::uint64_t width) {
  Spread s;
  double diff2 = 0.0;
  double ref2 = 0.0;
  double cos_sum = 0.0;
  std::uint64_t cos_n = 0;
  for (std::uint64_t r = 0; r < rows; ++r) {
    double dot = 0.0;
    double nn = 0.0;
    double nr = 0.0;
    for (std::uint64_t c = 0; c < width; ++c) {
      const double a = native[r + (rows * c)];
      const double b = ref[(r * width) + c];
      const double d = a - b;
      if (!std::isfinite(d)) {
        s.max_abs = std::nan("");
      } else if (std::isfinite(s.max_abs)) {
        s.max_abs = std::max(s.max_abs, std::abs(d));
      }
      diff2 += d * d;
      ref2 += b * b;
      dot += a * b;
      nn += a * a;
      nr += b * b;
    }
    double cos = 1.0;
    if (!std::isfinite(dot) || !std::isfinite(nn) || !std::isfinite(nr)) {
      cos = std::nan("");
    } else if (nn > 0.0 && nr > 0.0) {
      cos = dot / std::sqrt(nn * nr);
    } else if (nn > 0.0 || nr > 0.0) {
      cos = std::nan("");
    }
    if (!std::isfinite(cos)) {
      s.min_cosine = std::nan("");
      cos_sum = std::nan("");
    } else {
      if (std::isfinite(s.min_cosine)) s.min_cosine = std::min(s.min_cosine, cos);
      if (std::isfinite(cos_sum)) cos_sum += cos;
    }
    ++cos_n;
  }
  s.rel_rms = (!std::isfinite(diff2) || !std::isfinite(ref2))
                  ? std::nan("")
                  : (ref2 > 0.0 ? std::sqrt(diff2 / ref2) : (diff2 == 0.0 ? 0.0 : std::nan("")));
  s.mean_cosine = cos_n > 0 ? cos_sum / static_cast<double>(cos_n) : std::nan("");
  return s;
}

struct TowerHarness {
  fs::path scratch, store;
  sp::Stage stage;
  cfg::NodeConfig config;
  cfg::RuntimeRoles roles;
  rt::ServingOptions options;
  std::unique_ptr<std::FILE, CloseFile> log;
  std::unique_ptr<rt::Server> server;

  std::expected<void, std::string> Init(const fs::path& published, std::string_view artifact_id) {
    std::error_code ec;
    if (!fs::is_directory(published / artifact_id, ec))
      return std::unexpected(
          std::format("artifact {} missing in {}", artifact_id, published.string()));
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, ec);
    std::string tmpl = (root / "muse15-vision-XXXXXX").string();
    if (mkdtemp(tmpl.data()) == nullptr) return std::unexpected("mkdtemp failed");
    scratch = tmpl;
    store = scratch / "store";
    roles.installed = store;
    roles.spill = scratch / "spill";
    roles.state = scratch / "state";
    for (const auto& p : {store, roles.spill, roles.state}) {
      fs::create_directory(p);
      chmod(p.c_str(), 0700);
    }
    fs::create_directory_symlink(published / artifact_id, store / artifact_id, ec);
    if (ec) return std::unexpected(ec.message());
    auto vision = rt::OpenInstalled(store, std::string(artifact_id));
    if (!vision) return std::unexpected(vision.error());
    auto stored = sp::StoredSpec(*vision);
    if (!stored) return std::unexpected(stored.error());
    stage = stored->stages.front();
    sp::ModelSpec spec{.pipeline = sp::PipelineKind::kVideo, .stages = {stage}};
    spec.stages.front().artifact = 0;
    sp::Canonicalize(spec);
    if (auto v = sp::Validate(spec); !v) return std::unexpected(v.error());
    llmp::test::CompositionPlan comp;
    comp.architecture = "VisionEncoderFixture";
    comp.components = {{"vision", std::string(artifact_id), vision->model().architecture}};
    comp.spec = sp::ToJson(spec);
    cfg::ModelEntry entry;
    entry.name = "vision";
    entry.composition = llmp::test::Publish(store, llmp::test::Render(comp)).filename().string();
    config.models = {entry};
    options.diagnostic_budget_cap_bytes = kTowerCap;
    options.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
    log.reset(std::tmpfile());
    server = std::make_unique<rt::Server>(config, roles, options, log.get());
    if (auto s = server->Start(true); !s) return std::unexpected(s.error());
    return {};
  }

  ~TowerHarness() {
    if (server) {
      if (!server->TearDown()) std::ignore = server.release();
      server.reset();
    }
    if (!scratch.empty()) {
      std::error_code ec;
      fs::remove_all(scratch, ec);
    }
  }
};

TEST(Muse15VisionTowerGpu, NonSquare560x840MatchesHfReference) {
  const char* env_id = std::getenv("LLMP_TEST_MUSE15_VISION_ARTIFACT");
  const char* env_input = std::getenv("LLMP_TEST_MUSE15_INPUT_F32");
  const char* env_ref = std::getenv("LLMP_TEST_MUSE15_REF_F32");
  if (env_id == nullptr || *env_id == '\0' || env_input == nullptr || env_ref == nullptr) {
    GTEST_SKIP() << "set LLMP_TEST_MUSE15_VISION_ARTIFACT, LLMP_TEST_MUSE15_INPUT_F32, "
                    "LLMP_TEST_MUSE15_REF_F32";
  }
  const fs::path store = [] {
    if (const char* s = std::getenv("LLMP_TEST_MUSE15_STORE"); s != nullptr && *s != '\0')
      return fs::path(s);
    return fs::path(llmp::test_support::V1Store());
  }();
  const auto planes = ReadF32(env_input);
  ASSERT_EQ(planes.size(), std::size_t{3} * kWidth * kHeight);
  const auto ref = ReadF32(env_ref);
  ASSERT_EQ(ref.size(), kRows * kChannels);

  TowerHarness h;
  auto init = h.Init(store, env_id);
  ASSERT_TRUE(init) << init.error();
  auto* pipeline = dynamic_cast<rt::EnginePipeline*>(h.server->Find("vision"));
  ASSERT_NE(pipeline, nullptr);
  rt::SwapParts parts;
  ASSERT_TRUE(h.server->Activate(*pipeline, parts));

  rt::PipelineInput in;
  const auto bytes = std::as_bytes(std::span(planes));
  in.input.assign(bytes.begin(), bytes.end());
  in.input_rows = kWidth * kHeight;
  in.input_shape = llmp::components::SpatialShape{kWidth, kHeight, 3, 1};
  const std::array one{in};
  auto ran = pipeline->Run(std::span(one));
  ASSERT_TRUE(ran) << ran.error();
  ASSERT_EQ(ran->size(), 1U);
  const auto& out = (*ran)[0];
  EXPECT_EQ(out.shape.width, kMergedW);
  EXPECT_EQ(out.shape.height, kMergedH);
  EXPECT_EQ(out.shape.channels, kChannels);
  ASSERT_EQ(out.values.size(), kRows * kChannels);

  const Spread spread = ComparePlanesToRows(out.values, ref, kRows, kChannels);
  const char* label = std::getenv("LLMP_TEST_MUSE15_LABEL");
  if (std::getenv("LLMP_TEST_MUSE15_HEATMAP") != nullptr) {
    for (std::uint64_t y = 0; y < kMergedH; ++y) {
      std::printf("y=%2lu:", static_cast<unsigned long>(y));
      for (std::uint64_t x = 0; x < kMergedW; ++x) {
        const std::uint64_t r = (y * kMergedW) + x;
        double dot = 0.0, nn = 0.0, nr = 0.0;
        for (std::uint64_t c = 0; c < kChannels; ++c) {
          const double a = out.values[r + (kRows * c)];
          const double b = ref[(r * kChannels) + c];
          dot += a * b;
          nn += a * a;
          nr += b * b;
        }
        const double cos = (nn > 0 && nr > 0) ? dot / std::sqrt(nn * nr) : 0.0;
        std::printf(" %3d", static_cast<int>(std::round(cos * 100.0)));
      }
      std::printf("\n");
    }
  }
  std::printf(
      "muse15_vision %-6s (560x840 -> %lux%lu): rel_rms=%.6f min_cos=%.6f mean_cos=%.6f "
      "max_abs=%.6f\n",
      label != nullptr ? label : env_id, static_cast<unsigned long>(kRows),
      static_cast<unsigned long>(kChannels), spread.rel_rms, spread.min_cosine, spread.mean_cosine,
      spread.max_abs);
  std::fflush(stdout);

  EXPECT_TRUE(std::isfinite(spread.rel_rms));
  EXPECT_GE(spread.mean_cosine, 0.995);
  EXPECT_GT(spread.min_cosine, 0.3);
}

}  // namespace
