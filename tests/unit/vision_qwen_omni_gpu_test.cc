// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Real-weight Qwen3-Omni DeepStack vision tower (Cloudflare/clef-omni,
// `--component vision`, architecture `qwen3_omni_vision`, 351 tensors) and
// end-to-end thinker + mid-layer DeepStack residual injection GPU verification
// against upstream PyTorch (`llmp-hf-reference:20261103`, Qwen3OmniMoe).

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
#include "base/sha256.h"
#include "runtime/engine_pipeline.h"
#include "runtime/engine_vision.h"
#include "runtime/serving.h"
#include "spec/spec.h"
#include "spec/stored.h"
#include "v1_frozen.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace sp = llmp::spec;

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

std::vector<std::int32_t> ReadI32(const fs::path& path) {
  const std::string raw = ReadBytes(path);
  std::vector<std::int32_t> out(raw.size() / sizeof(std::int32_t));
  if (!out.empty()) std::memcpy(out.data(), raw.data(), out.size() * sizeof(std::int32_t));
  return out;
}

struct Spread {
  double max_abs = 0.0;
  double rel_rms = 0.0;
  double min_cosine = 1.0;
  double mean_cosine = 1.0;
};

// Compare slice `slice_idx` of WHCN planes [w, h, 4*width, 1] against row-major [rows, width].
Spread CompareSlicePlanesToRows(std::span<const float> native, std::span<const float> ref,
                                std::uint64_t rows, std::uint64_t width, std::uint64_t slice_idx) {
  Spread s;
  double diff2 = 0.0;
  double ref2 = 0.0;
  double cos_sum = 0.0;
  std::uint64_t cos_n = 0;
  const std::uint64_t chan_base = slice_idx * width;
  for (std::uint64_t r = 0; r < rows; ++r) {
    double dot = 0.0;
    double nn = 0.0;
    double nr = 0.0;
    for (std::uint64_t c = 0; c < width; ++c) {
      const double a = native[r + (rows * (chan_base + c))];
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

fs::path StoreDir() {
  if (const char* env = std::getenv("LLMP_TEST_CLEF_OMNI_STORE"); env != nullptr && *env != '\0')
    return fs::path(env);
  return llmp::test_support::V1Store();
}

fs::path RefDir() {
  if (const char* env = std::getenv("LLMP_TEST_CLEF_OMNI_REF_DIR"); env != nullptr && *env != '\0')
    return fs::path(env);
  return {};
}

struct TowerHarness {
  fs::path scratch, store;
  cfg::NodeConfig config;
  cfg::RuntimeRoles roles;
  rt::ServingOptions options;
  std::unique_ptr<std::FILE, CloseFile> log;
  std::unique_ptr<rt::Server> server;

  std::expected<void, std::string> Init(std::string_view artifact_id) {
    const fs::path published = StoreDir();
    std::error_code ec;
    if (!fs::is_directory(published / artifact_id, ec))
      return std::unexpected(
          std::format("artifact {} missing in {}", artifact_id, published.string()));
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, ec);
    std::string tmpl = (root / "c8j-omni-vis-XXXXXX").string();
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
    sp::ModelSpec spec{.pipeline = sp::PipelineKind::kVideo, .stages = {stored->stages.front()}};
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
    if (const char* cap = std::getenv("LLMP_TEST_CLEF_OMNI_BUDGET_GIB");
        cap != nullptr && *cap != '\0') {
      options.diagnostic_budget_cap_bytes = std::stoull(cap) << 30U;
    }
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

TEST(Qwen3OmniVisionTowerGpu, MatchesHfPyTorchReferenceWithDeepStack) {
  const char* env_id = std::getenv("LLMP_TEST_CLEF_OMNI_VISION_ARTIFACT");
  if (env_id == nullptr || *env_id == '\0') {
    GTEST_SKIP() << "LLMP_TEST_CLEF_OMNI_VISION_ARTIFACT not set";
  }
  const fs::path ref_dir = RefDir();
  if (ref_dir.empty() || !fs::is_directory(ref_dir)) {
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

  const std::array<ImageCase, 3> cases{{
      {"photo", 448, 320},
      {"source", 384, 384},
      {"photo_odd", 320, 448},
  }};
  constexpr std::array<std::string_view, 4> kSliceNames{"main", "ds0", "ds1", "ds2"};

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
    EXPECT_EQ(out.shape.channels, 8192U);
    ASSERT_EQ(out.values.size(), rows * 8192U);

    for (std::uint64_t s = 0; s < 4; ++s) {
      const auto ref = ReadF32(ref_dir / std::format("{}_{}.f32", c.stem, kSliceNames[s]));
      ASSERT_EQ(ref.size(), rows * 2048U) << c.stem << " " << kSliceNames[s];
      const Spread sp_res = CompareSlicePlanesToRows(out.values, ref, rows, 2048U, s);
      std::printf(
          "qwen3_omni_vision %-9s (%ux%u -> %lux2048) %-4s: rel_rms=%.6f min_cos=%.6f "
          "mean_cos=%.6f max_abs=%.6f\n",
          std::string(c.stem).c_str(), c.width, c.height, static_cast<unsigned long>(rows),
          std::string(kSliceNames[s]).c_str(), sp_res.rel_rms, sp_res.min_cosine,
          sp_res.mean_cosine, sp_res.max_abs);
      std::fflush(stdout);
      EXPECT_GE(sp_res.mean_cosine, 0.9985) << c.stem << " " << kSliceNames[s];
      EXPECT_GE(sp_res.min_cosine, 0.98) << c.stem << " " << kSliceNames[s];
      EXPECT_LE(sp_res.rel_rms, 0.05) << c.stem << " " << kSliceNames[s];
    }
  }
}

TEST(Qwen3OmniVisionTowerGpu, EndToEndThinkerWithDeepStackMatchesPyTorch) {
  const char* vis_id = std::getenv("LLMP_TEST_CLEF_OMNI_VISION_ARTIFACT");
  const char* llm_id = std::getenv("LLMP_TEST_CLEF_OMNI_THINKER_ARTIFACT");
  const fs::path ref_dir = RefDir();
  if (vis_id == nullptr || *vis_id == '\0' || llm_id == nullptr || *llm_id == '\0' ||
      ref_dir.empty() || !fs::is_directory(ref_dir)) {
    GTEST_SKIP() << "LLMP_TEST_CLEF_OMNI_{VISION,THINKER}_ARTIFACT or REF_DIR not set";
  }
  const fs::path published = StoreDir();
  std::error_code ec;
  LLMP_SKIP_UNLESS_PUBLISHED(vis_id, llm_id);
  ASSERT_TRUE(fs::is_directory(published / vis_id, ec));
  ASSERT_TRUE(fs::is_directory(published / llm_id, ec));

  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = base != nullptr ? base : ::testing::TempDir();
  fs::create_directories(root, ec);
  std::string tmpl = (root / "c8j-omni-e2e-XXXXXX").string();
  ASSERT_NE(mkdtemp(tmpl.data()), nullptr);
  const fs::path scratch = tmpl;
  const fs::path store = scratch / "store";
  cfg::RuntimeRoles roles;
  roles.installed = store;
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  for (const auto& p : {store, roles.spill, roles.state}) {
    fs::create_directory(p);
    chmod(p.c_str(), 0700);
  }
  fs::create_directory_symlink(published / vis_id, store / vis_id, ec);
  ASSERT_FALSE(ec) << ec.message();
  fs::create_directory_symlink(published / llm_id, store / llm_id, ec);
  ASSERT_FALSE(ec) << ec.message();

  cfg::ModelEntry entry;
  entry.name = "clef-omni";
  entry.artifact = llm_id;
  entry.encoders = {vis_id};
  cfg::NodeConfig config;
  config.models = {entry};
  rt::ServingOptions options;
  if (const char* cap = std::getenv("LLMP_TEST_CLEF_OMNI_BUDGET_GIB");
      cap != nullptr && *cap != '\0') {
    options.diagnostic_budget_cap_bytes = std::stoull(cap) << 30U;
  }
  std::unique_ptr<std::FILE, CloseFile> log(std::tmpfile());
  auto server = std::make_unique<rt::Server>(config, roles, options, log.get());
  auto started = server->Start(true);
  ASSERT_TRUE(started) << started.error();
  auto* vision = dynamic_cast<rt::VisionLlm*>(server->Find("clef-omni"));
  ASSERT_NE(vision, nullptr);
  rt::SwapParts parts;
  ASSERT_TRUE(server->Activate(*vision, parts));
  EXPECT_EQ(vision->image()->deepstack_layers, (std::vector<std::uint32_t>{0, 1, 2}));
  EXPECT_EQ(vision->image()->width, 2048U);

  const auto tokens = ReadI32(ref_dir / "e2e_tokens.i32");
  const auto meta = ReadI32(ref_dir / "e2e_meta.i32");  // [media_first, width, height]
  const auto planes = ReadF32(ref_dir / "e2e_input.f32");
  const auto ref_logits = ReadF32(ref_dir / "e2e_logits.f32");
  ASSERT_EQ(meta.size(), 3U);
  const auto media_first = static_cast<std::uint32_t>(meta[0]);
  const auto w = static_cast<std::uint32_t>(meta[1]);
  const auto h = static_cast<std::uint32_t>(meta[2]);
  const auto gw = w / 32;
  const auto gh = h / 32;
  const auto rows = gw * gh;
  ASSERT_EQ(planes.size(), std::size_t{3} * w * h);

  rt::VisionImage img{
      .planes = planes,
      .pixels = w * h,
      .channels = 3,
      .frames = 1,
      .width = w,
      .height = h,
      .rows = rows,
      .grid_w = gw,
      .grid_h = gh,
      .digest = llmp::base::Sha256{}.Update("c8j-e2e-photo").Finish(),
      .encoder = 0,
  };
  const std::array<const rt::VisionImage*, 1> batch{&img};
  auto encoded = vision->Encode(batch, {});
  ASSERT_TRUE(encoded) << encoded.error();
  ASSERT_EQ(encoded->size(), 1U);
  ASSERT_EQ((*encoded)[0].size(), std::size_t{rows} * 2048U * 4U);

  const std::array<rt::Llm::PromptMedia, 1> media{rt::Llm::PromptMedia{
      .first = media_first,
      .rows = rows,
      .values = (*encoded)[0],
      .digest = img.digest,
      .bidirectional = false,
      .grid_w = gw,
      .grid_h = gh,
  }};
  std::vector<float> got_logits;
  std::uint32_t reused = 0;
  auto prep = vision->PrepareMediaPrompt(tokens, media, 0, got_logits, reused, {});
  ASSERT_TRUE(prep) << prep.error();
  ASSERT_EQ(got_logits.size(), ref_logits.size());

  // Compare logits cosine + softmax probabilities + top-1 match.
  double dot = 0.0, nn = 0.0, nr = 0.0;
  std::size_t top_got = 0, top_ref = 0;
  float max_got = got_logits[0], max_ref = ref_logits[0];
  for (std::size_t i = 0; i < got_logits.size(); ++i) {
    dot += double{got_logits[i]} * ref_logits[i];
    nn += double{got_logits[i]} * got_logits[i];
    nr += double{ref_logits[i]} * ref_logits[i];
    if (got_logits[i] > max_got) {
      max_got = got_logits[i];
      top_got = i;
    }
    if (ref_logits[i] > max_ref) {
      max_ref = ref_logits[i];
      top_ref = i;
    }
  }
  const double cos = dot / std::sqrt(nn * nr);
  double sum_got = 0.0, sum_ref = 0.0;
  for (std::size_t i = 0; i < got_logits.size(); ++i) {
    sum_got += std::exp(double{got_logits[i]} - max_got);
    sum_ref += std::exp(double{ref_logits[i]} - max_ref);
  }
  double tv = 0.0, max_pdiff = 0.0;
  for (std::size_t i = 0; i < got_logits.size(); ++i) {
    const double pg = std::exp(double{got_logits[i]} - max_got) / sum_got;
    const double pr = std::exp(double{ref_logits[i]} - max_ref) / sum_ref;
    ASSERT_TRUE(std::isfinite(pg) && std::isfinite(pr)) << "non-finite prob at i=" << i;
    tv += 0.5 * std::abs(pg - pr);
    max_pdiff = std::max(max_pdiff, std::abs(pg - pr));
  }
  std::printf(
      "clef-omni e2e (with DeepStack): logit_cos=%.6f top1 got=%zu(%.4f) ref=%zu(%.4f) "
      "tv=%.6f max_pdiff=%.6f\n",
      cos, top_got, std::exp(double{got_logits[top_got]} - max_got) / sum_got, top_ref,
      std::exp(double{ref_logits[top_ref]} - max_ref) / sum_ref, tv, max_pdiff);
  std::fflush(stdout);
  EXPECT_GE(cos, 0.999);
  EXPECT_EQ(top_got, top_ref);
  EXPECT_LE(max_pdiff, 0.05);

  ASSERT_TRUE(server->TearDown());
  server.reset();
  fs::remove_all(scratch, ec);
}

}  // namespace
