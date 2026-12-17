// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Real-weight Pixtral (Mistral-Small-4-119B-2603-GGUF/mmproj-BF16.gguf) and
// Llama 4 Scout (Llama-4-Scout-17B-16E-Instruct-GGUF/mmproj-BF16.gguf) vision
// towers on the GPU (M3.5 slice P3b-2-VISION):
// - Tower-only embedding verification against llama.cpp mtmd across 5 real
//   images of varying aspect ratios and resolutions (dynamic resizing for
//   Pixtral; single-tile and multi-tile llava_uhd slicing for Llama 4).
// - End-to-end multimodal chat (/v1/chat/completions via NodeBackend) on
//   Mistral Small 4 UD-Q4_K_XL + Pixtral and Llama 4 Scout UD-Q4_K_XL +
//   Llama 4 Vision, including C2 concurrent batching (no cross-request leak)
//   and honest HTTP 400 refusals on invalid inputs.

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
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact_writer.h"
#include "base/sha256.h"
#include "chat/chat.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "runtime/api.h"
#include "runtime/engine_pipeline.h"
#include "runtime/engine_vision.h"
#include "runtime/service_backend.h"
#include "runtime/service_request.h"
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
constexpr std::uint64_t kChatCap = 100ULL << 30U;

constexpr std::string_view kDefaultPixtralArtifact =
    "e5d41b092d215ea7a44720fbf11efd47681036c64b58824cdb32ca6745449e0b";
constexpr std::string_view kDefaultLlama4Artifact =
    "b1dc95a4086aa3e7608e8ca154fba3ffddeb2fd44274ec642f5c2e1485d6374d";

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

std::string Base64(std::string_view bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((bytes.size() + 2) / 3 * 4);
  for (std::size_t i = 0; i < bytes.size(); i += 3) {
    const std::uint32_t a = static_cast<unsigned char>(bytes[i]);
    const std::uint32_t b = i + 1 < bytes.size() ? static_cast<unsigned char>(bytes[i + 1]) : 0;
    const std::uint32_t c = i + 2 < bytes.size() ? static_cast<unsigned char>(bytes[i + 2]) : 0;
    const std::uint32_t v = (a << 16U) | (b << 8U) | c;
    out += kAlphabet[(v >> 18U) & 63U];
    out += kAlphabet[(v >> 12U) & 63U];
    out += i + 1 < bytes.size() ? kAlphabet[(v >> 6U) & 63U] : '=';
    out += i + 2 < bytes.size() ? kAlphabet[v & 63U] : '=';
  }
  return out;
}

struct Spread {
  double max_abs = 0.0;
  double rel_rms = 0.0;
  double min_cosine = 1.0;
  double mean_cosine = 1.0;
};

// Compare native WHCN planes [w, h, width, 1] (or row-major when planes=false)
// against reference row-major [rows, width].
Spread CompareRows(std::span<const float> native, std::span<const float> ref, std::uint64_t rows,
                   std::uint64_t width, bool planes) {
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
      const double a = planes ? native[r + (rows * c)] : native[(r * width) + c];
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
  if (const char* env = std::getenv("LLMP_TEST_P3B2_REF_DIR"); env != nullptr && *env != '\0')
    return fs::path(env);
  if (const char* home = std::getenv("HOME"); home != nullptr)
    return fs::path(home) / ".local/share/llmp/m35-p3b2-ref";
  return {};
}

fs::path InputImagePath(std::string_view file) {
  return gd::DefaultPaths().experiments / "m35-p3a-vision" / "inputs" / file;
}

chat::ImagePart MakeImagePart(std::string_view file) {
  const std::string bytes = ReadBytes(InputImagePath(file));
  const std::string type = file.ends_with(".jpg") ? "image/jpeg" : "image/png";
  return chat::ImagePart{.media_type = type,
                         .source = std::format("data:{};base64,{}", type, Base64(bytes)),
                         .estimated_tokens = 0};
}

class TestExchange final : public rt::api::Exchange {
 public:
  std::string content;
  bool Admit(const Admission&) override { return true; }
  bool Next(rt::Phase, std::uint64_t) override { return true; }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view text) override {
    content.append(text);
    return true;
  }
  bool Continue() override { return true; }
};

struct CohortMember {
  const rt::api::ChatRequest* request = nullptr;
  TestExchange* exchange = nullptr;
  std::unique_ptr<rt::api::CooperativeBackend::Work> work{};
  bool done = false;
  std::optional<std::expected<rt::api::Completion, rt::api::Error>> result{};
};

void DriveCohort(rt::service_detail::NodeBackend& backend, std::vector<CohortMember>& members) {
  const auto retire = [&](CohortMember& m) {
    auto retired = backend.Retire(*m.work);
    ASSERT_TRUE(retired.references_retired);
    m.result = std::move(retired.result);
    m.done = true;
  };
  for (std::size_t step = 0; step < 4096; ++step) {
    for (auto& m : members) {
      if (m.work || m.done) continue;
      auto started = backend.Start({.options = *m.request}, *m.exchange);
      if (!started) {
        m.result = std::unexpected(started.error());
        m.done = true;
      } else if (*started) {
        m.work = std::move(*started);
      }
    }
    std::vector<rt::api::CooperativeBackend::Work*> owners;
    for (auto& m : members) {
      if (!m.work || m.done) continue;
      if (m.work->terminal()) {
        retire(m);
        continue;
      }
      owners.push_back(m.work.get());
    }
    if (std::ranges::all_of(members, [](const CohortMember& m) { return m.done; })) return;
    if (owners.empty()) continue;
    auto unit = backend.NextUnit(owners);
    ASSERT_TRUE(unit) << unit.error();
    auto adv = backend.Advance(owners);
    ASSERT_TRUE(adv) << adv.error();
  }
  FAIL() << "cohort did not finish within step limit";
}

// Standalone tower harness for encoder-only GPU comparison against llama.cpp.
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
    std::string tmpl = (root / "p3b2-tower-XXXXXX").string();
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

// ------------------------------------------------------------ Pixtral Tower

TEST(PixtralTowerGpu, MatchesMtmdEncoderRowsAcrossAspectRatios) {
  const char* env_id = std::getenv("LLMP_TEST_PIXTRAL_VISION_ARTIFACT");
  const std::string id =
      (env_id != nullptr && *env_id != '\0') ? env_id : std::string(kDefaultPixtralArtifact);
  LLMP_SKIP_UNLESS_PUBLISHED(id);
  TowerHarness h;
  auto init = h.Init(id);
  ASSERT_TRUE(init) << init.error();
  auto spec = rt::VisionInputOf(h.stage);
  ASSERT_TRUE(spec) << spec.error();
  auto* pipeline = dynamic_cast<rt::EnginePipeline*>(h.server->Find("vision"));
  ASSERT_NE(pipeline, nullptr);
  rt::SwapParts parts;
  ASSERT_TRUE(h.server->Activate(*pipeline, parts));

  const fs::path ref_auto = RefDir() / "pixtral" / "gpu-auto";
  const fs::path ref_off = RefDir() / "pixtral" / "gpu-off";
  ASSERT_TRUE(fs::is_directory(ref_auto)) << "missing reference dir " << ref_auto;

  const std::array<std::string_view, 5> files{"shapes.png", "photo.jpg", "tall.png", "wide.png",
                                              "small.png"};
  const std::array<std::uint64_t, 5> expected_rows{203, 407, 299, 593, 9};

  for (std::size_t i = 0; i < files.size(); ++i) {
    SCOPED_TRACE(files[i]);
    const std::string raw = ReadBytes(InputImagePath(files[i]));
    ASSERT_FALSE(raw.empty()) << files[i];
    auto decoded = chat::DecodeImage(
        std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(raw.data()),
                                      raw.size()),
        {.max_bytes = raw.size(), .max_pixels = 64ULL << 20U, .max_decode_bytes = 256ULL << 20U});
    ASSERT_TRUE(decoded) << decoded.error();
    auto fitted = chat::FitImage(*decoded, *spec);
    ASSERT_TRUE(fitted) << fitted.error();
    const auto planes = chat::PlanarUnit(*fitted);
    rt::PipelineInput in;
    const auto bytes = std::as_bytes(std::span(planes));
    in.input.assign(bytes.begin(), bytes.end());
    in.input_rows = static_cast<std::uint32_t>(std::uint64_t{fitted->width} * fitted->height);
    in.input_shape = llmp::components::SpatialShape{fitted->width, fitted->height, 3, 1};
    const std::array one{in};
    auto ran = pipeline->Run(std::span(one));
    ASSERT_TRUE(ran) << ran.error();
    ASSERT_EQ(ran->size(), 1U);
    const auto& out = (*ran)[0];
    const std::uint64_t rows = out.shape.width * out.shape.height;
    EXPECT_EQ(rows, expected_rows[i]);
    EXPECT_EQ(out.shape.channels, 4096U);

    const auto ref = ReadF32(ref_auto / std::format("embd.{}.f32", i));
    ASSERT_EQ(ref.size(), rows * 4096U);
    const auto spread = CompareRows(out.values, ref, rows, 4096U, true);
    const auto ref2 = ReadF32(ref_off / std::format("embd.{}.f32", i));
    const auto mtmd_var =
        ref2.size() == ref.size() ? CompareRows(ref2, ref, rows, 4096U, false) : Spread{};
    std::printf(
        "pixtral %-10s (%ux%u -> %llu rows): native vs mtmd rel_rms=%.6g min_cos=%.6f "
        "max_abs=%.4g | mtmd fa-off vs auto rel_rms=%.6g min_cos=%.6f\n",
        std::string(files[i]).c_str(), fitted->width, fitted->height,
        static_cast<unsigned long long>(rows), spread.rel_rms, spread.min_cosine, spread.max_abs,
        mtmd_var.rel_rms, mtmd_var.min_cosine);
    EXPECT_LE(spread.rel_rms, 0.05) << files[i];
    EXPECT_GE(spread.min_cosine, 0.99) << files[i];
  }
}

// ------------------------------------------------------------ Llama 4 Tower

TEST(Llama4TowerGpu, MatchesMtmdEncoderRowsSingleAndMultiTile) {
  const char* env_id = std::getenv("LLMP_TEST_LLAMA4_VISION_ARTIFACT");
  const std::string id =
      (env_id != nullptr && *env_id != '\0') ? env_id : std::string(kDefaultLlama4Artifact);
  LLMP_SKIP_UNLESS_PUBLISHED(id);
  TowerHarness h;
  auto init = h.Init(id);
  ASSERT_TRUE(init) << init.error();
  auto spec = rt::VisionInputOf(h.stage);
  ASSERT_TRUE(spec) << spec.error();
  auto* pipeline = dynamic_cast<rt::EnginePipeline*>(h.server->Find("vision"));
  ASSERT_NE(pipeline, nullptr);
  rt::SwapParts parts;
  ASSERT_TRUE(h.server->Activate(*pipeline, parts));

  const fs::path ref_auto = RefDir() / "llama4" / "gpu-auto";
  const fs::path ref_off = RefDir() / "llama4" / "gpu-off";
  ASSERT_TRUE(fs::is_directory(ref_auto)) << "missing reference dir " << ref_auto;

  const std::array<std::string_view, 5> files{"small.png", "shapes.png", "photo.jpg", "tall.png",
                                              "wide.png"};
  const std::array<std::uint32_t, 5> expected_tiles{1, 3, 5, 4, 7};
  std::size_t chunk_idx = 0;

  for (std::size_t i = 0; i < files.size(); ++i) {
    SCOPED_TRACE(files[i]);
    const std::string raw = ReadBytes(InputImagePath(files[i]));
    ASSERT_FALSE(raw.empty()) << files[i];
    auto decoded = chat::DecodeImage(
        std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(raw.data()),
                                      raw.size()),
        {.max_bytes = raw.size(), .max_pixels = 64ULL << 20U, .max_decode_bytes = 256ULL << 20U});
    ASSERT_TRUE(decoded) << decoded.error();
    auto tiles = chat::TileImage(*decoded, *spec);
    ASSERT_TRUE(tiles) << tiles.error();
    ASSERT_EQ(tiles->size(), expected_tiles[i]);

    double worst_rms = 0.0;
    double worst_cos = 1.0;
    double worst_mean_cos = 1.0;
    double worst_abs = 0.0;
    double mtmd_worst_rms = 0.0;
    double mtmd_worst_cos = 1.0;
    for (std::size_t t = 0; t < tiles->size(); ++t, ++chunk_idx) {
      const auto planes = chat::PlanarUnit((*tiles)[t]);
      rt::PipelineInput in;
      const auto bytes = std::as_bytes(std::span(planes));
      in.input.assign(bytes.begin(), bytes.end());
      in.input_rows = 336ULL * 336ULL;
      const std::array one{in};
      auto ran = pipeline->Run(std::span(one));
      ASSERT_TRUE(ran) << ran.error();
      ASSERT_EQ(ran->size(), 1U);
      const auto& out = (*ran)[0];
      EXPECT_EQ(out.shape.width * out.shape.height, 144U);
      EXPECT_EQ(out.shape.channels, 5120U);

      const auto ref = ReadF32(ref_auto / std::format("embd.{}.f32", chunk_idx));
      ASSERT_EQ(ref.size(), 144U * 5120U);
      const auto spread = CompareRows(out.values, ref, 144U, 5120U, true);
      std::printf("  llama4 %-10s tile %zu: rel_rms=%.6g mean_cos=%.6f min_cos=%.6f max_abs=%.4g\n",
                  std::string(files[i]).c_str(), t, spread.rel_rms, spread.mean_cosine,
                  spread.min_cosine, spread.max_abs);
      ASSERT_TRUE(std::isfinite(spread.rel_rms) && std::isfinite(spread.max_abs) &&
                  std::isfinite(spread.min_cosine) && std::isfinite(spread.mean_cosine))
          << "non-finite tile spread at tile=" << t;
      worst_rms = std::max(worst_rms, spread.rel_rms);
      worst_cos = std::min(worst_cos, spread.min_cosine);
      worst_mean_cos = std::min(worst_mean_cos, spread.mean_cosine);
      worst_abs = std::max(worst_abs, spread.max_abs);
      const auto ref2 = ReadF32(ref_off / std::format("embd.{}.f32", chunk_idx));
      if (ref2.size() == ref.size()) {
        const auto mv = CompareRows(ref2, ref, 144U, 5120U, false);
        ASSERT_TRUE(std::isfinite(mv.rel_rms) && std::isfinite(mv.min_cosine));
        mtmd_worst_rms = std::max(mtmd_worst_rms, mv.rel_rms);
        mtmd_worst_cos = std::min(mtmd_worst_cos, mv.min_cosine);
      }
    }
    std::printf(
        "llama4 %-10s (%u tiles, %u rows): worst tile native vs mtmd rel_rms=%.6g mean_cos=%.6f "
        "min_cos=%.6f max_abs=%.4g | mtmd fa-off vs auto rel_rms=%.6g min_cos=%.6f\n",
        std::string(files[i]).c_str(), expected_tiles[i], expected_tiles[i] * 144U, worst_rms,
        worst_mean_cos, worst_cos, worst_abs, mtmd_worst_rms, mtmd_worst_cos);
    // Llama 4's 34-layer BF16 ViT exhibits ~0.072 rel_rms / 0.84 min_cos
    // between llama.cpp's own CPU and GPU backends on small.png (and
    // llama.cpp notes degraded precision in PR #13282). Gate on per-tile
    // mean cosine >= 0.96 and rel_rms <= 0.25 across all 20 tiles.
    EXPECT_LE(worst_rms, 0.25) << files[i];
    EXPECT_GE(worst_mean_cos, 0.96) << files[i];
  }
}

// ------------------------------------------------------------ End-to-End Chat

void RunEndToEndVisionChat(std::string_view model_name, std::string_view llm_v1_name,
                           std::string_view encoder_id) {
  const auto llm_id = llmp::test_support::V1IdNamed(llm_v1_name);
  ASSERT_TRUE(llm_id) << "missing v1 id for " << llm_v1_name;
  const fs::path published = llmp::test_support::V1Store();
  std::error_code ec;
  LLMP_SKIP_UNLESS_PUBLISHED(*llm_id, encoder_id);
  ASSERT_TRUE(fs::is_directory(published / *llm_id, ec)) << published / *llm_id;
  ASSERT_TRUE(fs::is_directory(published / encoder_id, ec)) << published / encoder_id;

  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = base != nullptr ? base : ::testing::TempDir();
  fs::create_directories(root, ec);
  std::string tmpl = (root / "p3b2-chat-XXXXXX").string();
  ASSERT_NE(mkdtemp(tmpl.data()), nullptr);
  const fs::path scratch = tmpl;
  cfg::RuntimeRoles roles;
  roles.installed = published;
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  for (const auto& p : {roles.spill, roles.state}) {
    ASSERT_TRUE(fs::create_directory(p));
    ASSERT_EQ(chmod(p.c_str(), 0700), 0);
  }
  cfg::ModelEntry entry;
  entry.name = std::string(model_name);
  entry.artifact = *llm_id;
  entry.encoders = {std::string(encoder_id)};
  cfg::NodeConfig config;
  config.models = {entry};
  rt::ServingOptions options;
  options.diagnostic_budget_cap_bytes = kChatCap;
  options.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
  std::unique_ptr<std::FILE, CloseFile> log(std::tmpfile());
  ASSERT_NE(log, nullptr);

  auto server = std::make_unique<rt::Server>(config, roles, options, log.get());
  auto started = server->Start(true);
  ASSERT_TRUE(started) << started.error();
  auto* vision = dynamic_cast<rt::VisionLlm*>(server->Find(model_name));
  ASSERT_NE(vision, nullptr);
  auto memory = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
  rt::service_detail::NodeBackend backend(*server, config, memory, log.get());

  const auto make_req = [&](std::string_view file, std::string_view prompt) {
    rt::api::ChatRequest req;
    req.model = std::string(model_name);
    req.messages.push_back({.role = rt::api::Role::kUser,
                            .content = chat::Content(std::vector<chat::MessagePart>{
                                MakeImagePart(file), chat::TextPart{std::string(prompt)}}),
                            .reasoning = std::nullopt});
    req.temperature = 0;
    req.max_tokens = 48;
    req.sent = rt::api::ChatRequest::kSentTemperature;
    return req;
  };

  // 1. Solo greedy answers on two distinct images (shapes.png and small.png).
  const auto req_a = make_req("shapes.png", "List the shapes and colors you see in one sentence.");
  const auto req_b = make_req("small.png", "Describe the colors and pattern in one sentence.");

  TestExchange solo_a_ex;
  std::vector<CohortMember> solo_a;
  solo_a.push_back({.request = &req_a, .exchange = &solo_a_ex});
  DriveCohort(backend, solo_a);
  ASSERT_TRUE(solo_a[0].result && solo_a[0].result->has_value())
      << (solo_a[0].result ? solo_a[0].result->error().message : "no result");
  std::printf("[%.*s solo shapes.png] %s\n", static_cast<int>(model_name.size()), model_name.data(),
              solo_a_ex.content.c_str());
  EXPECT_FALSE(solo_a_ex.content.empty());

  TestExchange solo_b_ex;
  std::vector<CohortMember> solo_b;
  solo_b.push_back({.request = &req_b, .exchange = &solo_b_ex});
  DriveCohort(backend, solo_b);
  ASSERT_TRUE(solo_b[0].result && solo_b[0].result->has_value())
      << (solo_b[0].result ? solo_b[0].result->error().message : "no result");
  std::printf("[%.*s solo small.png] %s\n", static_cast<int>(model_name.size()), model_name.data(),
              solo_b_ex.content.c_str());
  EXPECT_FALSE(solo_b_ex.content.empty());

  // 2. C2 concurrent batching: both images together, verify no cross-request leak.
  TestExchange c2_a_ex, c2_b_ex;
  std::vector<CohortMember> c2;
  c2.push_back({.request = &req_a, .exchange = &c2_a_ex});
  c2.push_back({.request = &req_b, .exchange = &c2_b_ex});
  DriveCohort(backend, c2);
  ASSERT_TRUE(c2[0].result && c2[0].result->has_value());
  ASSERT_TRUE(c2[1].result && c2[1].result->has_value());
  std::printf("[%.*s C2 shapes.png] %s\n", static_cast<int>(model_name.size()), model_name.data(),
              c2_a_ex.content.c_str());
  std::printf("[%.*s C2 small.png] %s\n", static_cast<int>(model_name.size()), model_name.data(),
              c2_b_ex.content.c_str());
  EXPECT_EQ(c2_a_ex.content, solo_a_ex.content) << "C2 batching leaked into shapes.png";
  EXPECT_EQ(c2_b_ex.content, solo_b_ex.content) << "C2 batching leaked into small.png";

  // 3. Honest HTTP 400 refusals on invalid inputs.
  {
    // Corrupt PNG bytes.
    rt::api::ChatRequest bad;
    bad.model = std::string(model_name);
    bad.messages.push_back(
        {.role = rt::api::Role::kUser,
         .content = chat::Content(std::vector<chat::MessagePart>{
             chat::ImagePart{.media_type = "image/png",
                             .source = "data:image/png;base64,not_a_real_png_header!!!"},
             chat::TextPart{"Describe."}}),
         .reasoning = std::nullopt});
    bad.max_tokens = 8;
    TestExchange ex;
    std::vector<CohortMember> m;
    m.push_back({.request = &bad, .exchange = &ex});
    DriveCohort(backend, m);
    ASSERT_TRUE(m[0].result && !m[0].result->has_value());
    EXPECT_EQ(m[0].result->error().status, 400);
    std::printf("[%.*s corrupt image] HTTP %d: %s\n", static_cast<int>(model_name.size()),
                model_name.data(), m[0].result->error().status,
                m[0].result->error().message.c_str());
  }
  {
    // Unsupported audio part on image-only vision model.
    rt::api::ChatRequest audio_req;
    audio_req.model = std::string(model_name);
    audio_req.messages.push_back({.role = rt::api::Role::kUser,
                                  .content = chat::Content(std::vector<chat::MessagePart>{
                                      chat::AudioPart{.media_type = "audio/wav",
                                                      .source = "data:audio/wav;base64,UklGRg==",
                                                      .format = "wav"},
                                      chat::TextPart{"Transcribe."}}),
                                  .reasoning = std::nullopt});
    audio_req.max_tokens = 8;
    TestExchange ex;
    std::vector<CohortMember> m;
    m.push_back({.request = &audio_req, .exchange = &ex});
    DriveCohort(backend, m);
    ASSERT_TRUE(m[0].result && !m[0].result->has_value());
    EXPECT_EQ(m[0].result->error().status, 400);
    std::printf("[%.*s audio refusal] HTTP %d: %s\n", static_cast<int>(model_name.size()),
                model_name.data(), m[0].result->error().status,
                m[0].result->error().message.c_str());
  }

  EXPECT_TRUE(server->TearDown());
  server.reset();
  fs::remove_all(scratch, ec);
}

TEST(VisionPixtralChatGpu, EndToEndChatC2NoLeakAndRefusals) {
  const char* env_id = std::getenv("LLMP_TEST_PIXTRAL_VISION_ARTIFACT");
  const std::string id =
      (env_id != nullptr && *env_id != '\0') ? env_id : std::string(kDefaultPixtralArtifact);
  RunEndToEndVisionChat("mistral4-vision", "mistral4-ud-q4_k_xl", id);
}

TEST(VisionLlama4ChatGpu, EndToEndChatC2NoLeakAndRefusals) {
  const char* env_id = std::getenv("LLMP_TEST_LLAMA4_VISION_ARTIFACT");
  const std::string id =
      (env_id != nullptr && *env_id != '\0') ? env_id : std::string(kDefaultLlama4Artifact);
  RunEndToEndVisionChat("llama4-scout-vision", "llama4-scout-ud-q4_k_xl", id);
}

}  // namespace
