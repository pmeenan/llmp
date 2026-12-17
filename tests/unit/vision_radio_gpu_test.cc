// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Real-weight C-RADIO vision tower (NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4,
// `--component vision`, architecture `radio_vision`) GPU verification against
// an independent PyTorch reference (`tools/reference/f13_radio_vision_ref.py`)
// across 5 real images of varying aspect ratios and dynamic resolutions
// (M3.5 slice F13-Nemotron-VL).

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
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "runtime/engine_pipeline.h"
#include "runtime/engine_vision.h"
#include "runtime/serving.h"
#include "runtime/vision_input.h"
#include "spec/spec.h"
#include "spec/stored.h"
#include "support/golden.h"
#include "v1_frozen.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace sp = llmp::spec;
namespace gd = llmp::test_support::golden;
namespace chat = llmp::chat;

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
constexpr std::uint64_t kTowerCap = 32ULL << 30U;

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

// Compare native WHCN planes [w, h, width, 1] against reference row-major [rows, width].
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

fs::path RefDir() {
  if (const char* env = std::getenv("LLMP_TEST_F13_REF_DIR"); env != nullptr && *env != '\0')
    return fs::path(env);
  if (const char* home = std::getenv("HOME"); home != nullptr)
    return fs::path(home) / ".local/share/llmp/m35-f13-ref";
  return {};
}

struct TowerHarness {
  fs::path scratch, store;
  sp::Stage stage;
  cfg::NodeConfig config;
  cfg::RuntimeRoles roles;
  rt::ServingOptions options;
  std::unique_ptr<std::FILE, CloseFile> log;
  std::unique_ptr<rt::Server> server;

  std::expected<void, std::string> Init(std::string_view artifact_id) {
    const fs::path published = llmp::test_support::V1Store();
    std::error_code ec;
    if (!fs::is_directory(published / artifact_id, ec))
      return std::unexpected(
          std::format("artifact {} missing in {}", artifact_id, published.string()));
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, ec);
    std::string tmpl = (root / "f13-radio-XXXXXX").string();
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

struct ImageCase {
  std::string_view stem;
  std::uint32_t width;
  std::uint32_t height;
};

TEST(RadioVisionTowerGpu, MatchesHfPyTorchReferenceAcrossAspectRatios) {
  const char* env_id = std::getenv("LLMP_TEST_RADIO_VISION_ARTIFACT");
  if (env_id == nullptr || *env_id == '\0') {
    GTEST_SKIP() << "LLMP_TEST_RADIO_VISION_ARTIFACT not set";
  }
  const fs::path ref_dir = RefDir();
  if (!fs::is_directory(ref_dir)) {
    GTEST_SKIP() << "missing reference dir " << ref_dir;
  }

  TowerHarness h;
  LLMP_SKIP_UNLESS_PUBLISHED(env_id);
  auto init = h.Init(env_id);
  ASSERT_TRUE(init) << init.error();
  auto* pipeline = dynamic_cast<rt::EnginePipeline*>(h.server->Find("vision"));
  ASSERT_NE(pipeline, nullptr);
  rt::SwapParts parts;
  ASSERT_TRUE(h.server->Activate(*pipeline, parts));

  const std::array<ImageCase, 5> cases{{
      {"shapes", 512, 512},
      {"photo", 640, 480},
      {"tall", 384, 768},
      {"wide", 768, 448},
      {"small", 512, 512},
  }};

  for (const auto& c : cases) {
    SCOPED_TRACE(c.stem);
    const auto planes = ReadF32(ref_dir / std::format("{}_input.f32", c.stem));
    ASSERT_EQ(planes.size(), std::size_t{3} * c.width * c.height) << c.stem;

    rt::PipelineInput in;
    const auto bytes = std::as_bytes(std::span(planes));
    in.input.assign(bytes.begin(), bytes.end());
    in.input_rows = static_cast<std::uint32_t>(std::uint64_t{c.width} * c.height);
    in.input_shape = llmp::components::SpatialShape{c.width, c.height, 3, 1};
    const std::array one{in};
    auto ran = pipeline->Run(std::span(one));
    ASSERT_TRUE(ran) << ran.error();
    ASSERT_EQ(ran->size(), 1U);
    const auto& out = (*ran)[0];
    const std::uint64_t expected_w = c.width / 32;
    const std::uint64_t expected_h = c.height / 32;
    const std::uint64_t rows = expected_w * expected_h;
    EXPECT_EQ(out.shape.width, expected_w);
    EXPECT_EQ(out.shape.height, expected_h);
    EXPECT_EQ(out.shape.channels, 4096U);

    const auto ref_eager = ReadF32(ref_dir / std::format("{}_eager.f32", c.stem));
    const auto ref_sdpa = ReadF32(ref_dir / std::format("{}_sdpa.f32", c.stem));
    ASSERT_EQ(ref_eager.size(), rows * 4096U);
    ASSERT_EQ(ref_sdpa.size(), rows * 4096U);

    ASSERT_EQ(out.values.size(), rows * 4096U);

    const Spread vs_eager = ComparePlanesToRows(out.values, ref_eager, rows, 4096U);
    const Spread vs_sdpa = ComparePlanesToRows(out.values, ref_sdpa, rows, 4096U);
    std::printf(
        "radio_vision %-6s (%ux%u -> %lux4096): vs_eager rel_rms=%.6f min_cos=%.6f "
        "mean_cos=%.6f max_abs=%.6f | vs_sdpa rel_rms=%.6f min_cos=%.6f mean_cos=%.6f "
        "max_abs=%.6f\n",
        std::string(c.stem).c_str(), c.width, c.height, static_cast<unsigned long>(rows),
        vs_eager.rel_rms, vs_eager.min_cosine, vs_eager.mean_cosine, vs_eager.max_abs,
        vs_sdpa.rel_rms, vs_sdpa.min_cosine, vs_sdpa.mean_cosine, vs_sdpa.max_abs);
    std::fflush(stdout);

    // Bounds derived from 2x PyTorch BF16 SDPA-vs-eager self-variance on the same 5 images
    // (worst rel_rms = 0.037986 -> 0.076, worst min_cos = 0.995119 -> 0.990).
    EXPECT_LT(vs_eager.rel_rms, 0.076) << c.stem;
    EXPECT_GT(vs_eager.min_cosine, 0.990) << c.stem;
    EXPECT_GT(vs_eager.mean_cosine, 0.999) << c.stem;
  }
}

}  // namespace
