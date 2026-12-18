// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3-VL's vision tower on the GPU (slice P3b-1b): Qwen3.8-27B's archived
// mmproj-Qwen3.8-27B-BF16.gguf (projector qwen3vl_merger) imported by the
// clip mapping (spec/mappings/vision_siglip.cc: the paired patch
// convolution, the 48 x 48 position table resized bilinearly with aligned
// corners, 27 blocks rotating by GGML's VISION sections, the 2 x 2 merge
// and the merger's two products), its stored encoder stage run by the
// engine's typed executor, then served with the text model as one model
// (VisionLlm) through the chat route's own path.
//
// The independent reference is llama.cpp mtmd on the same mmproj
// (tools/reference/qwen_mrope_golden.sh, llamacpp_mtmd_mrope.cc). Gates,
// registered before the first native run
// (docs/experiments/m35-p3b1-tower/bounds.json, prereg.json; this test
// prints both SHA-256s):
//
// - The tower: its rows of four committed images cut to the 32-pixel cell
//   (qwen_tower_inputs.py: mtmd's fit leaves them as they are, so both
//   towers encode the same pixels) within twice mtmd's own spread over its
//   encoder geometries (flash attention on, off and auto, the GPU and the
//   CPU) on each image. The discriminating control, a wrong-but-plausible
//   tower rotating by Gemma 4's 2D layout (rope.spatial layout halves) in
//   place of the VISION sections, must fall outside those bounds on every
//   image. Each image's merged grid (EncoderGridOf) is its fitted size in
//   cells. Reported, not gating: the table resized with half-pixel corners
//   and the merge's block order transposed. The largest images the
//   contract takes (2,304 cells, the GB10's measured fit) encode.
// - The chat route: the two-image prompt of P3b-1a (mtmd's tokenization of
//   it is the golden), its images decoded, fitted and encoded by serving's
//   own path (service_detail::FitChatImages, VisionLlm::Encode), each
//   span's grid the encoder's (mtmd's 14 x 11 and 20 x 15), its rows after
//   the images teacher-forced through decode steps and scored against
//   mtmd's. First registered under P3b-1a's logits bounds (m35-p3b1-mrope/
//   bounds.json: mtmd's spread over its text geometries, its encoder rows
//   held fixed), which the arm failed on one statistic; re-gated on quality
//   (prereg-chat-v2.json, disclosed not blind) under bounds-chat-v2.json:
//   mtmd's spread with its own encoder geometries varied too, which it
//   failed the same way; then, by the orchestrator's amendment (2026-11-13,
//   not blind), with the top-32 statistic floored at -20 nats on both sides
//   and its bounds rebuilt from mtmd's floored spread
//   (bounds-chat-floor.json), which governs. v1's and v2's verdicts are
//   printed; a diagnostic arm injects mtmd's own rows through the same
//   path; the placeholder-token control must exceed the mean bound.
//
// The tower: LLMP_TEST_QWEN_VISION_STORE and LLMP_TEST_QWEN_VISION_ARTIFACT
// when set, else the published v1 qwen38-vision.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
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
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "artifact_writer.h"
#include "base/json.h"
#include "base/sha256.h"
#include "chat/chat.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "runtime/api.h"
#include "runtime/component_admission_internal.h"
#include "runtime/engine_pipeline.h"
#include "runtime/engine_vision.h"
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
namespace json = llmp::base::json;
namespace chat = llmp::chat;

// At most this budget, and within the node's measured one (D-102).
constexpr std::uint64_t kExecutionCap = 60ULL << 30U;
// The tower fixtures' cap: the GB10's 60 GiB, or, for a run on a discrete
// device's smaller memory (VEncFA's RTX 3080 Ti arm), LLMP_TEST_TOWER_CAP_GIB.
std::uint64_t TowerCapGiB() {
  const char* gib = std::getenv("LLMP_TEST_TOWER_CAP_GIB");  // NOLINT(concurrency-mt-unsafe)
  return gib == nullptr ? 0 : std::strtoull(gib, nullptr, 10);
}
std::uint64_t TowerExecutionCap() {
  const auto value = TowerCapGiB();
  return value == 0 ? kExecutionCap : value << 30U;
}
// A discrete arm's cap (8 GiB on the RTX 3080 Ti) is below the automatic
// startup's parser loan (about 9 GB, RE-112), so that arm prepays a fixed
// startup instead; the GB10 default takes the automatic payment, whose cap
// follows the dynamic budget (RE-126).
constexpr std::uint64_t kTowerStartupBytes = (64ULL << 20U) + (4ULL << 30U);
constexpr std::string_view kTower = "m35-p3b1-tower";
constexpr std::string_view kMrope = "m35-p3b1-mrope";
constexpr std::uint32_t kWidth = 5120;  // the merger's rows (the text model's width)
// The chat arm's prompt: through the second image and this many text rows
// (P3b-1a's split); the rest are teacher-forced decode steps.
constexpr std::uint32_t kTextAfter = 8;

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};

std::string ReadText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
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

// A registered file, its SHA-256 printed first.
std::expected<json::Document, std::string> Registered(std::string_view experiment,
                                                      std::string_view file) {
  const fs::path path = gd::DefaultPaths().experiments / experiment / file;
  const std::string text = ReadText(path);
  if (text.empty()) return std::unexpected(std::format("{} is empty or absent", path.string()));
  std::printf("registered %s sha256 %s\n", path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(text).Finish()).c_str());
  auto parsed = json::Parse(text);
  if (!parsed) return std::unexpected(std::format("{} is not JSON", path.string()));
  return std::move(*parsed);
}

// ------------------------------------------------------------ the rows

// mtmd's rows of an image, F32 [rows, width].
struct Rows {
  std::uint64_t rows = 0, width = 0;
  std::vector<float> values;
};

// A committed golden's tensor (`standing`: a large golden kept on the
// Sparks beside its committed provenance, LLMP_TEST_MODELS/references/
// m35-p3b1b; the provenance must be the committed one).
// A tensor of any rank, F32, and its shape.
struct Tensor {
  std::vector<std::uint64_t> shape;
  std::vector<float> values;
};
std::expected<Tensor, std::string> GoldenTensor(std::string_view experiment, std::string_view file,
                                                std::string_view tensor,
                                                std::string_view standing = "m35-p3b1b") {
  auto paths = gd::DefaultPaths();
  if (!standing.empty()) {
    const fs::path committed = paths.experiments / experiment / "golden" / "provenance.json";
    paths.experiments = fs::path(llmp::test_support::StandingModelsDir()) / "references" / standing;
    const fs::path held = paths.experiments / experiment / "golden" / "provenance.json";
    const std::string want = ReadText(committed), have = ReadText(held);
    if (want.empty() || want != have)
      return std::unexpected(
          std::format("{} is not the committed {}", held.string(), committed.string()));
  }
  auto g = gd::LoadSafetensors(paths, experiment, file);
  if (!g) return std::unexpected(g.error());
  auto t = g->find(tensor);
  if (!t) return std::unexpected(t.error());
  auto values = (*t)->AsFloats();
  if (!values) return std::unexpected("not F32");
  Tensor out{.shape = {}, .values = std::move(*values)};
  for (const auto d : (*t)->shape) out.shape.push_back(static_cast<std::uint64_t>(d));
  return out;
}
std::expected<Rows, std::string> GoldenRows(std::string_view experiment, std::string_view file,
                                            std::string_view tensor, bool standing,
                                            std::string_view root = "m35-p3b1b") {
  auto t = GoldenTensor(experiment, file, tensor, standing ? root : std::string_view{});
  if (!t) return std::unexpected(t.error());
  if (t->shape.size() != 2) return std::unexpected("not F32 [rows, width]");
  return Rows{.rows = t->shape[0], .width = t->shape[1], .values = std::move(t->values)};
}

struct Spread {
  double max_abs = 0, rel_rms = 0, min_cosine = 1;
};

// Rows [rows, width] (`planes`: WHCN [w, h, width, 1], row t = x + w y,
// channel c at t + rows c) against the reference's [rows, width].
Spread Compare(std::span<const float> native, const Rows& reference, bool planes) {
  Spread s;
  double diff2 = 0, ref2 = 0;
  for (std::uint64_t r = 0; r < reference.rows; ++r) {
    double dot = 0, nn = 0, nr = 0;
    for (std::uint64_t c = 0; c < reference.width; ++c) {
      const double a = planes ? native[r + reference.rows * c] : native[r * reference.width + c];
      const double b = reference.values[r * reference.width + c];
      const double diff = std::abs(a - b);
      if (!std::isfinite(diff)) {
        s.max_abs = std::nan("");
      } else if (std::isfinite(s.max_abs)) {
        s.max_abs = std::max(s.max_abs, diff);
      }
      diff2 += (a - b) * (a - b);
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
    } else if (std::isfinite(s.min_cosine)) {
      s.min_cosine = std::min(s.min_cosine, cos);
    }
  }
  s.rel_rms = std::sqrt(diff2 / ref2);
  return s;
}

// ------------------------------------------------------------ the tower

class QwenTowerGpu : public ::testing::Test {
 protected:
  // The published tower (an override: LLMP_TEST_QWEN_VISION_STORE/ARTIFACT).
  virtual const char* Named() const { return "qwen38-vision"; }
  void SetUp() override {
    const char* store =
        std::getenv("LLMP_TEST_QWEN_VISION_STORE");  // NOLINT(concurrency-mt-unsafe)
    const char* artifact =
        std::getenv("LLMP_TEST_QWEN_VISION_ARTIFACT");  // NOLINT(concurrency-mt-unsafe)
    fs::path published;
    if (store != nullptr && artifact != nullptr) {
      published = store;
      id_ = artifact;
    } else {
      const auto id = llmp::test_support::V1IdNamed(Named());
      if (!id)
        GTEST_FAIL() << "no published v1 " << Named() << " in " << llmp::test_support::V1IdsPath();
      LLMP_SKIP_UNLESS_PUBLISHED(*id);
      published = llmp::test_support::V1Store();
      id_ = *id;
    }
    std::error_code error;
    ASSERT_TRUE(fs::is_directory(published / id_, error)) << published / id_;
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    std::string name = (root / "qwen-tower-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    scratch_ = name;
    store_ = scratch_ / "store";
    roles_.installed = store_;
    roles_.spill = scratch_ / "spill";
    roles_.state = scratch_ / "state";
    for (const auto& path : {store_, roles_.spill, roles_.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    fs::create_directory_symlink(published / id_, store_ / id_, error);
    ASSERT_FALSE(error) << error.message();
    auto vision = rt::OpenInstalled(store_, id_);
    ASSERT_TRUE(vision) << vision.error();
    auto stored = sp::StoredSpec(*vision);
    ASSERT_TRUE(stored) << stored.error();
    ASSERT_EQ(stored->stages.size(), 1U);
    // The approval's pins of this artifact, printed (runtime/approvals.cc).
    std::printf("stored spec digest %s\n", llmp::base::ToHex(stored->Digest()).c_str());
    auto source = sp::SourceOf(*vision);
    ASSERT_TRUE(source) << source.error();
    std::printf("source tensors %zu\n", source->tensors.size());
    const rt::Approval none{};
    auto inventory = rt::internal::CheckInventory(*source, none);
    std::printf("inventory: %s\n", inventory ? "(matches none)" : inventory.error().c_str());
    stage_ = stored->stages.front();
    sp::ModelSpec spec{.pipeline = sp::PipelineKind::kVideo, .stages = {stage_}};
    spec.stages.front().artifact = 0;
    sp::Canonicalize(spec);
    ASSERT_TRUE(sp::Validate(spec)) << sp::Validate(spec).error();
    alone_ = spec;
    llmp::test::CompositionPlan composition;
    composition.architecture = "VisionEncoderFixture";
    architecture_ = vision->model().architecture;
    composition.components = {{"vision", id_, architecture_}};
    composition.spec = sp::ToJson(spec);
    cfg::ModelEntry entry;
    entry.name = "vision";
    entry.composition =
        llmp::test::Publish(store_, llmp::test::Render(composition)).filename().string();
    // The discriminating control (prereg.json): the same tower rotating by
    // Gemma 4's 2D layout (each head's halves by column and row) in place
    // of GGML's VISION sections.
    sp::ModelSpec halves = spec;
    std::size_t switched = 0;
    for (auto& layer : halves.stages.front().layers)
      for (auto& c : layer.components)
        if (c.kind == "rope.spatial")
          for (auto& param : c.params)
            if (param.name == "layout") {
              param.value = std::string("halves");
              ++switched;
            }
    ASSERT_EQ(switched, 27U);
    sp::Canonicalize(halves);
    composition.spec = sp::ToJson(halves);
    composition.architecture = "VisionEncoderHalvesFixture";
    cfg::ModelEntry control;
    control.name = "vision-halves";
    control.composition =
        llmp::test::Publish(store_, llmp::test::Render(composition)).filename().string();
    // A reported control (not gating; the orchestrator's, after the gate):
    // the position table resized with half-pixel corners in place of
    // aligned ones, a subtler wrong arm.
    sp::ModelSpec half = spec;
    std::size_t tables = 0;
    for (auto& layer : half.stages.front().layers)
      for (auto& c : layer.components)
        if (c.kind == "embedding.position") {
          c.params.push_back({.name = "corners", .value = std::string("half_pixel")});
          ++tables;
        }
    ASSERT_EQ(tables, 1U);
    sp::Canonicalize(half);
    ASSERT_TRUE(sp::Validate(half)) << sp::Validate(half).error();
    composition.spec = sp::ToJson(half);
    composition.architecture = "VisionEncoderHalfPixelFixture";
    cfg::ModelEntry half_pixel;
    half_pixel.name = "vision-half-pixel";
    half_pixel.composition =
        llmp::test::Publish(store_, llmp::test::Render(composition)).filename().string();
    // A second reported control: the merge's block order transposed
    // ((dx k + dy) in place of (dy k + dx)).
    sp::ModelSpec column = spec;
    std::size_t merges = 0;
    for (auto& layer : column.stages.front().layers)
      for (auto& c : layer.components)
        if (c.kind == "merge.spatial") {
          c.params.push_back({.name = "order", .value = std::string("column")});
          ++merges;
        }
    ASSERT_EQ(merges, 1U);
    sp::Canonicalize(column);
    ASSERT_TRUE(sp::Validate(column)) << sp::Validate(column).error();
    composition.spec = sp::ToJson(column);
    composition.architecture = "VisionEncoderColumnMergeFixture";
    cfg::ModelEntry column_merge;
    column_merge.name = "vision-column-merge";
    column_merge.composition =
        llmp::test::Publish(store_, llmp::test::Render(composition)).filename().string();
    config_.models = {entry, control, half_pixel, column_merge};
    options_.diagnostic_budget_cap_bytes = TowerExecutionCap();
    if (TowerCapGiB() != 0) options_.diagnostic_startup_host_bytes = kTowerStartupBytes;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
  }
  void TearDown() override {
    if (server_) {
      const auto retired = server_->TearDown();
      EXPECT_TRUE(retired) << (retired ? "" : retired.error());
      if (!retired) {
        std::ignore = server_.release();
        return;
      }
      server_.reset();
    }
    if (!scratch_.empty()) fs::remove_all(scratch_);
  }
  std::string Log() const {
    std::string text;
    std::rewind(log_.get());
    std::array<char, 4096> buffer{};
    while (const auto n = std::fread(buffer.data(), 1, buffer.size(), log_.get()))
      text.append(buffer.data(), n);
    return text;
  }

  fs::path scratch_, store_;
  std::string id_, architecture_;
  sp::Stage stage_;
  sp::ModelSpec alone_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
};

TEST_F(QwenTowerGpu, TowerMatchesMtmdsEncoderRows) {
  auto bounds = Registered(kTower, "bounds.json");
  ASSERT_TRUE(bounds.has_value()) << bounds.error();
  auto prereg = Registered(kTower, "prereg.json");
  ASSERT_TRUE(prereg.has_value()) << prereg.error();
  ASSERT_EQ(bounds->root().find("format")->string(), "llmp-p3b1b-bounds/1");
  const auto per_image = *bounds->root().find("images");

  auto spec = rt::VisionInputOf(stage_);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  ASSERT_EQ(spec->align, 32U);
  auto contract = rt::VisionContractOf(stage_, "fixture", 2304, kWidth);
  ASSERT_TRUE(contract) << contract.error();
  contract->stage = std::make_shared<const sp::ModelSpec>(alone_);
  EXPECT_EQ(contract->spans, rt::VisionSpans::kNone) << "mtmd decodes qwen3vl's rows causally";

  const std::vector<std::pair<std::string, std::string>> cases{{"shapes-a.png", "shapes"},
                                                               {"photo-a.png", "photo"},
                                                               {"tall-a.png", "tall"},
                                                               {"wide-a.png", "wide"}};
  std::vector<rt::PipelineInput> fed(cases.size());
  std::vector<chat::FittedSize> sizes;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(cases[i].first);
    const std::string bytes =
        ReadText(gd::DefaultPaths().experiments / kTower / "inputs" / cases[i].first);
    ASSERT_FALSE(bytes.empty());
    auto decoded = chat::DecodeImage(
        std::span(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()),
        {.max_bytes = 64ULL << 20U, .max_pixels = 1ULL << 26U, .max_decode_bytes = 4ULL << 30U});
    ASSERT_TRUE(decoded.has_value()) << decoded.error();
    // Cut to the cell: the fit leaves it as it is (as mtmd's does).
    auto size = chat::FitSizeOf(decoded->width, decoded->height, *spec);
    ASSERT_TRUE(size.has_value()) << size.error();
    ASSERT_EQ(size->width, decoded->width);
    ASSERT_EQ(size->height, decoded->height);
    sizes.push_back(*size);
    auto fitted = chat::FitImage(*decoded, *spec);
    ASSERT_TRUE(fitted.has_value()) << fitted.error();
    ASSERT_EQ(fitted->rgb, decoded->rgb) << "an aligned image's fit is not the identity";
    const auto planes = chat::PlanarUnit(*fitted);
    const auto raw = std::as_bytes(std::span(planes));
    fed[i].input.assign(raw.begin(), raw.end());
    fed[i].input_rows = fitted->width * fitted->height;
    fed[i].input_shape = llmp::components::SpatialShape{fitted->width, fitted->height, 3, 1};
    // The serving adapter's grid and rows of it.
    auto grid = rt::EncoderGridOf(*contract, decoded->width, decoded->height);
    ASSERT_TRUE(grid) << grid.error();
    EXPECT_EQ(grid->width, size->width / 32);
    EXPECT_EQ(grid->height, size->height / 32);
    auto rows = rt::EncoderRowsOf(*contract, decoded->width, decoded->height);
    ASSERT_TRUE(rows) << rows.error();
    EXPECT_EQ(*rows, grid->width * grid->height);
  }

  server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
  const auto started = server_->Start(true);
  ASSERT_TRUE(started) << started.error() << "\n" << Log();
  const auto run_all = [&](std::string_view model) {
    std::vector<std::vector<float>> out(cases.size());
    auto* pipeline = dynamic_cast<rt::EnginePipeline*>(server_->Find(model));
    EXPECT_NE(pipeline, nullptr);
    if (pipeline == nullptr) return out;
    rt::SwapParts in;
    auto active = server_->Activate(*pipeline, in);
    EXPECT_TRUE(active) << (active ? "" : active.error());
    if (!active) return out;
    for (std::size_t i = 0; i < cases.size(); ++i) {
      // One image an invocation, each its own geometry.
      auto ran = pipeline->Run(std::span(fed).subspan(i, 1));
      EXPECT_TRUE(ran) << (ran ? "" : ran.error()) << "\n" << Log();
      if (!ran || ran->size() != 1) continue;
      const auto& o = (*ran)[0];
      EXPECT_EQ(o.shape, (llmp::components::SpatialShape{sizes[i].width / 32, sizes[i].height / 32,
                                                         kWidth, 1}));
      out[i] = o.values;
    }
    return out;
  };
  const auto native = run_all("vision");
  const auto halves = run_all("vision-halves");
  const auto half_pixel = run_all("vision-half-pixel");
  const auto column_merge = run_all("vision-column-merge");
  for (std::size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(cases[i].first);
    auto theirs = GoldenRows(kTower, "qwen38_tower.safetensors", "embd." + cases[i].second, true);
    ASSERT_TRUE(theirs.has_value()) << theirs.error();
    ASSERT_EQ(theirs->width, kWidth);
    ASSERT_EQ(theirs->rows, std::uint64_t{sizes[i].width / 32} * (sizes[i].height / 32));
    ASSERT_EQ(native[i].size(), theirs->rows * theirs->width);
    ASSERT_EQ(halves[i].size(), theirs->rows * theirs->width);
    const auto image = *per_image.find(cases[i].second);
    const double bound_rms = *image.find("max_rel_rms")->float64();
    const double bound_cos = *image.find("min_row_cosine")->float64();
    const auto ours = Compare(native[i], *theirs, true);
    const auto wrong = Compare(halves[i], *theirs, true);
    std::printf(
        "qwen38 tower %s (%u x %u, %llu rows) vs mtmd: max_abs %.6g rel_rms %.6g "
        "min_row_cosine %.9f (bounds %.6g, %.9f)\n"
        "  control (rope halves): max_abs %.6g rel_rms %.6g min_row_cosine %.9f: %s\n",
        cases[i].first.c_str(), sizes[i].width, sizes[i].height,
        static_cast<unsigned long long>(theirs->rows), ours.max_abs, ours.rel_rms, ours.min_cosine,
        bound_rms, bound_cos, wrong.max_abs, wrong.rel_rms, wrong.min_cosine,
        wrong.rel_rms > bound_rms || wrong.min_cosine < bound_cos ? "outside the bounds"
                                                                  : "WITHIN the bounds");
    EXPECT_LE(ours.rel_rms, bound_rms);
    EXPECT_GE(ours.min_cosine, bound_cos);
    EXPECT_TRUE(wrong.rel_rms > bound_rms || wrong.min_cosine < bound_cos)
        << "the control passes the gate: it does not discriminate";
    ASSERT_EQ(half_pixel[i].size(), theirs->rows * theirs->width);
    const auto subtle = Compare(half_pixel[i], *theirs, true);
    std::printf(
        "  reported control (half-pixel table resize): max_abs %.6g rel_rms %.6g "
        "min_row_cosine %.9f: %s\n",
        subtle.max_abs, subtle.rel_rms, subtle.min_cosine,
        subtle.rel_rms > bound_rms || subtle.min_cosine < bound_cos ? "outside the bounds"
                                                                    : "WITHIN the bounds");
    ASSERT_EQ(column_merge[i].size(), theirs->rows * theirs->width);
    const auto order = Compare(column_merge[i], *theirs, true);
    std::printf(
        "  reported control (merge order transposed): max_abs %.6g rel_rms %.6g "
        "min_row_cosine %.9f: %s\n",
        order.max_abs, order.rel_rms, order.min_cosine,
        order.rel_rms > bound_rms || order.min_cosine < bound_cos ? "outside the bounds"
                                                                  : "WITHIN the bounds");
  }
}

// ------------------------------------------- the tower against transformers

// Slice P1c's tower check (tower/prereg.json): Clef's tower, fed the
// pixels transformers' processor made (so preprocessing is identical),
// against Qwen3_5VisionModel in float32 stage by stage
// (tools/reference/qwen_tower_hf_golden.sh; the golden held on the Sparks
// at LLMP_TEST_MODELS/references/m35-p1c), bounded by twice transformers'
// own BF16-against-float32 spread.
constexpr std::string_view kClefTower = "m35-p1c-clef-images/tower";

class ClefTowerGpu : public QwenTowerGpu {
 protected:
  const char* Named() const override { return "clef-vision"; }
};

// The stage cut after its first `keep` components (value IDs are 1-based
// across layers, so the kept components' links refer to kept values only).
sp::ModelSpec CutAfter(const sp::ModelSpec& spec, std::size_t keep) {
  sp::ModelSpec out = spec;
  auto& stage = out.stages.front();
  std::vector<sp::Layer> layers;
  std::size_t n = 0;
  for (const auto& layer : stage.layers) {
    sp::Layer kept;
    for (const auto& c : layer.components) {
      if (n == keep) break;
      kept.components.push_back(c);
      ++n;
    }
    if (!kept.components.empty()) layers.push_back(std::move(kept));
    if (n == keep) break;
  }
  stage.layers = std::move(layers);
  if (stage.links.size() > keep) stage.links.resize(keep);
  stage.exports.clear();
  stage.taps.clear();
  sp::Canonicalize(out);
  return out;
}

TEST_F(ClefTowerGpu, TowerStagesMatchTransformersFp32) {
  auto prereg = Registered(kClefTower, "prereg.json");
  ASSERT_TRUE(prereg.has_value()) << prereg.error();
  ASSERT_EQ(prereg->root().find("format")->string(), "llmp-p1c-tower-prereg/1");
  auto spread = Registered(kClefTower, "golden/qwen_tower_hf.json");
  ASSERT_TRUE(spread.has_value()) << spread.error();
  const auto images = *spread->root().find("images");
  constexpr double kFactor = 2;  // prereg.json bounds.rule

  // Where to cut: after the patch convolution, the position table, and
  // block 0 (its second residual).
  std::size_t patch = 0, embed = 0, block0 = 0, residuals = 0, n = 0;
  for (const auto& layer : alone_.stages.front().layers)
    for (const auto& c : layer.components) {
      ++n;
      if (c.kind == "conv.spatial" && patch == 0) patch = n;
      if (c.kind == "embedding.position" && embed == 0) embed = n;
      if (c.kind == "residual.spatial" && ++residuals == 2) block0 = n;
    }
  ASSERT_GT(patch, 0U);
  ASSERT_EQ(embed, patch + 1);
  ASSERT_GT(block0, embed);
  const std::vector<std::pair<std::string, std::size_t>> cuts{
      {"patch", patch}, {"embed", embed}, {"block0", block0}};
  for (const auto& [name, keep] : cuts) {
    const auto cut = CutAfter(alone_, keep);
    ASSERT_TRUE(sp::Validate(cut)) << name << ": " << sp::Validate(cut).error();
    llmp::test::CompositionPlan composition;
    composition.architecture = "VisionEncoderCut" + name;
    composition.components = {{"vision", id_, architecture_}};
    composition.spec = sp::ToJson(cut);
    cfg::ModelEntry entry;
    entry.name = "tower-" + name;
    entry.composition =
        llmp::test::Publish(store_, llmp::test::Render(composition)).filename().string();
    config_.models.push_back(entry);
  }

  const std::vector<std::string> names{"wide", "tall", "square"};
  std::vector<rt::PipelineInput> fed(names.size());
  std::vector<std::pair<std::uint32_t, std::uint32_t>> patches;  // (columns, rows)
  for (std::size_t i = 0; i < names.size(); ++i) {
    auto pixels =
        GoldenTensor(kClefTower, "qwen_tower_hf.safetensors", "pixels." + names[i], "m35-p1c");
    ASSERT_TRUE(pixels) << pixels.error();
    ASSERT_EQ(pixels->shape.size(), 3U);
    ASSERT_EQ(pixels->shape[0], 3U);
    const auto h = static_cast<std::uint32_t>(pixels->shape[1]);
    const auto w = static_cast<std::uint32_t>(pixels->shape[2]);
    const auto raw = std::as_bytes(std::span(pixels->values));
    fed[i].input.assign(raw.begin(), raw.end());
    fed[i].input_rows = w * h;
    fed[i].input_shape = llmp::components::SpatialShape{w, h, 3, 1};
    patches.emplace_back(w / 16, h / 16);
  }

  server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
  const auto started = server_->Start(true);
  ASSERT_TRUE(started) << started.error() << "\n" << Log();
  const auto run_all = [&](std::string_view model) {
    std::vector<std::vector<float>> out(names.size());
    auto* pipeline = dynamic_cast<rt::EnginePipeline*>(server_->Find(model));
    EXPECT_NE(pipeline, nullptr) << model;
    if (pipeline == nullptr) return out;
    rt::SwapParts in;
    auto active = server_->Activate(*pipeline, in);
    EXPECT_TRUE(active) << (active ? "" : active.error());
    if (!active) return out;
    for (std::size_t i = 0; i < names.size(); ++i) {
      auto ran = pipeline->Run(std::span(fed).subspan(i, 1));
      EXPECT_TRUE(ran) << model << ": " << (ran ? "" : ran.error()) << "\n" << Log();
      if (ran && ran->size() == 1) out[i] = (*ran)[0].values;
    }
    return out;
  };
  std::map<std::string, std::vector<std::vector<float>>> native;
  native["patch"] = run_all("tower-patch");
  native["embed"] = run_all("tower-embed");
  native["block0"] = run_all("tower-block0");
  native["merged"] = run_all("vision");
  native["table"] = native["embed"];
  for (std::size_t i = 0; i < names.size(); ++i) {
    ASSERT_EQ(native["table"][i].size(), native["patch"][i].size());
    for (std::size_t k = 0; k < native["table"][i].size(); ++k)
      native["table"][i][k] -= native["patch"][i][k];
  }

  for (std::size_t i = 0; i < names.size(); ++i) {
    SCOPED_TRACE(names[i]);
    const auto image = *images.find(names[i]);
    const auto ref_spread = *image.find("bf16_vs_fp32");
    for (const std::string stage : {"patch", "table", "embed", "block0", "merged"}) {
      auto theirs = GoldenRows(kClefTower, "qwen_tower_hf.safetensors", stage + "." + names[i],
                               true, "m35-p1c");
      ASSERT_TRUE(theirs) << theirs.error();
      const std::uint64_t rows = stage == "merged"
                                     ? std::uint64_t{patches[i].first / 2} * (patches[i].second / 2)
                                     : std::uint64_t{patches[i].first} * patches[i].second;
      ASSERT_EQ(theirs->rows, rows) << stage;
      ASSERT_EQ(native[stage][i].size(), theirs->rows * theirs->width) << stage;
      const auto s = *ref_spread.find(stage);
      const double bound_rms = kFactor * *s.find("rel_rms")->float64();
      const double bound_cos = 1 - (kFactor * (1 - *s.find("min_row_cosine")->float64()));
      const auto ours = Compare(native[stage][i], *theirs, true);
      std::printf(
          "clef tower %s %-6s (%llu rows) vs transformers fp32: rel_rms %.6g min_row_cosine "
          "%.9f max_abs %.6g (bounds %.6g, %.9f; bf16's own %.6g, %.9f): %s\n",
          names[i].c_str(), stage.c_str(), static_cast<unsigned long long>(rows), ours.rel_rms,
          ours.min_cosine, ours.max_abs, bound_rms, bound_cos, *s.find("rel_rms")->float64(),
          *s.find("min_row_cosine")->float64(),
          ours.rel_rms <= bound_rms && ours.min_cosine >= bound_cos ? "within" : "OUTSIDE");
      EXPECT_LE(ours.rel_rms, bound_rms) << stage;
      EXPECT_GE(ours.min_cosine, bound_cos) << stage;
    }
    // Reported: mtmd's P3b-1b rows (it encoded the committed PNG) against
    // the same truth, and against native.
    if (names[i] == "square") continue;
    auto mtmd = GoldenRows(kTower, "qwen38_tower.safetensors", "embd." + names[i], true);
    ASSERT_TRUE(mtmd) << mtmd.error();
    auto truth =
        GoldenRows(kClefTower, "qwen_tower_hf.safetensors", "merged." + names[i], true, "m35-p1c");
    ASSERT_TRUE(truth) << truth.error();
    const auto theirs = Compare(mtmd->values, *truth, false);
    const auto against = Compare(native["merged"][i], *mtmd, true);
    std::printf(
        "  reported: mtmd vs transformers fp32: rel_rms %.6g min_row_cosine %.9f; native vs "
        "mtmd: rel_rms %.6g min_row_cosine %.9f\n",
        theirs.rel_rms, theirs.min_cosine, against.rel_rms, against.min_cosine);
  }
}

// The largest images the contract takes, encoded on the GB10: square
// images from the contract's most cells down, each printed (whether its
// geometry is taken, and its time: the first run installs the geometry,
// the second is timed alone); the contract's largest must encode.
TEST_F(QwenTowerGpu, TheLargestImagesEncode) {
  auto spec = rt::VisionInputOf(stage_);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  config_.models.resize(1);
  server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
  const auto started = server_->Start(true);
  ASSERT_TRUE(started) << started.error() << "\n" << Log();
  auto* pipeline = dynamic_cast<rt::EnginePipeline*>(server_->Find("vision"));
  ASSERT_NE(pipeline, nullptr);
  rt::SwapParts parts;
  auto active = server_->Activate(*pipeline, parts);
  ASSERT_TRUE(active) << active.error();
  const auto most = static_cast<std::uint32_t>(std::sqrt(static_cast<double>(spec->max_pixels)));
  std::uint32_t largest_fit = 0;
  for (const std::uint32_t side : {2048U, 1792U, 1536U, 1408U, 1280U, 1152U, 1024U}) {
    chat::RgbImage image{.width = side, .height = side};
    image.rgb.resize(std::size_t{side} * side * 3);
    for (std::size_t i = 0; i < image.rgb.size(); ++i)
      image.rgb[i] = static_cast<std::uint8_t>((i * 7 + (i / 6144) * 13) % 251);
    auto size = chat::FitSizeOf(image.width, image.height, *spec);
    if (!size || size->width != side || size->height != side) {
      std::printf("%u x %u: outside the contract's fit\n", side, side);
      continue;
    }
    rt::PipelineInput in;
    const auto planes = chat::PlanarUnit(image);
    const auto raw = std::as_bytes(std::span(planes));
    in.input.assign(raw.begin(), raw.end());
    in.input_rows = side * side;
    in.input_shape = llmp::components::SpatialShape{side, side, 3, 1};
    const std::array one{in};
    bool ok = true;
    for (int run = 0; run < 2 && ok; ++run) {
      const auto start = std::chrono::steady_clock::now();
      auto ran = pipeline->Run(std::span(one));
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::printf("%u x %u (%u cells, %u patches) run %d: %s in %.3f s\n", side, side,
                  (side / 32) * (side / 32), (side / 16) * (side / 16), run,
                  ran ? "encoded" : ran.error().c_str(), seconds);
      ok = ran && ran->size() == 1;
      if (ok) {
        double norm = 0;
        for (const float v : (*ran)[0].values) norm += double{v} * v;
        ok = std::isfinite(norm) && norm > 0;
      }
    }
    if (ok) largest_fit = std::max(largest_fit, side);
  }
  std::printf(
      "the contract's most: %llu pixels (a %u-pixel square); the largest square that "
      "encodes here: %u\n",
      static_cast<unsigned long long>(spec->max_pixels), most, largest_fit);
  EXPECT_GE(largest_fit, most) << "the contract admits images its tower cannot encode";
}

// ------------------------------------------------------------ the chat route

struct Golden {
  std::vector<std::int32_t> ids;
  struct Image {
    std::uint32_t first = 0, rows = 0, nx = 0, ny = 0;
  };
  std::vector<Image> images;
  struct Row {
    std::uint32_t position = 0;
    std::int32_t target = 0;
    double target_logprob = 0;
    std::vector<std::int32_t> top_ids;
    std::vector<double> top_logprob;
  };
  std::vector<Row> rows;
};

std::expected<Golden, std::string> LoadLogits() {
  auto logits = gd::LoadSafetensors(kMrope, "qwen38_logits.safetensors");
  if (!logits) return std::unexpected(logits.error());
  const auto get = [&](std::string_view name) -> std::expected<std::vector<double>, std::string> {
    auto t = logits->find(name);
    if (!t) return std::unexpected(t.error());
    return (*t)->AsDoubles();
  };
  auto ids = get("ids"), positions = get("positions"), target = get("target"),
       target_logprob = get("target_logprob"), top_ids = get("top_ids"),
       top_logprob = get("top_logprob");
  if (!ids || !positions || !target || !target_logprob || !top_ids || !top_logprob)
    return std::unexpected("the logits golden lacks a tensor");
  Golden out;
  for (const double v : *ids) out.ids.push_back(static_cast<std::int32_t>(v));
  std::string settings;
  for (const auto& [key, value] : logits->metadata())
    if (key == "settings") settings = value;
  auto parsed = json::Parse(settings);
  if (!parsed) return std::unexpected("the golden's settings are not JSON");
  const auto chunks = parsed->root().find("chunks");
  if (!chunks) return std::unexpected("the golden's settings name no chunks");
  for (std::size_t c = 0; c < chunks->size(); ++c) {
    const auto chunk = chunks->at(c);
    if (chunk.find("type")->string() != "image") continue;
    const auto u = [&](std::string_view key) {
      return static_cast<std::uint32_t>(*chunk.find(key)->int64());
    };
    out.images.push_back({.first = u("first"), .rows = u("rows"), .nx = u("nx"), .ny = u("ny")});
  }
  const std::size_t k = top_ids->size() / positions->size();
  for (std::size_t i = 0; i < positions->size(); ++i) {
    Golden::Row row{.position = static_cast<std::uint32_t>((*positions)[i]),
                    .target = static_cast<std::int32_t>((*target)[i]),
                    .target_logprob = (*target_logprob)[i],
                    .top_ids = {},
                    .top_logprob = {}};
    for (std::size_t j = 0; j < k; ++j) {
      row.top_ids.push_back(static_cast<std::int32_t>((*top_ids)[(i * k) + j]));
      row.top_logprob.push_back((*top_logprob)[(i * k) + j]);
    }
    out.rows.push_back(std::move(row));
  }
  return out;
}

double Quantile(std::vector<double> values, double q) {
  std::ranges::sort(values);
  const auto i = static_cast<std::size_t>(std::llround(q * static_cast<double>(values.size() - 1)));
  return values[std::min(i, values.size() - 1)];
}

struct Scored {
  double mean_nll = 0, p99_nll = 0, mean_topk = 0, p99_topk = 0;
  std::uint32_t hard = 0, ties = 0, agree = 0, rows = 0;
};

// Rows whose top-32 difference exceeds `print_above` are printed (the
// token, both log-probabilities).
Scored Score(const Golden& g, const std::vector<std::vector<float>>& logits, double near_tie,
             double print_above = INFINITY) {
  Scored c;
  std::vector<double> nll, topk;
  for (std::size_t i = 0; i < g.rows.size(); ++i) {
    const auto& want = g.rows[i];
    const auto& row = logits[i];
    if (row.empty()) continue;
    double top = -INFINITY;
    std::int32_t argmax = 0;
    for (std::size_t v = 0; v < row.size(); ++v)
      if (row[v] > top) {
        top = row[v];
        argmax = static_cast<std::int32_t>(v);
      }
    double total = 0;
    for (const float l : row) total += std::exp(double{l} - top);
    const double shift = top + std::log(total);
    const auto lp = [&](std::int32_t t) {
      return double{row[static_cast<std::size_t>(t)]} - shift;
    };
    nll.push_back(std::abs(lp(want.target) - want.target_logprob));
    // The top-32 statistic floors both sides at -20 nats (protocol
    // amendment, orchestrator, 2026-11-13; docs/workflow.md): a tail
    // token's difference below it is agreement, not quality.
    constexpr double kFloor = -20.0;
    double worst = 0;
    std::size_t at_worst = 0;
    for (std::size_t j = 0; j < want.top_ids.size(); ++j)
      if (const double d = std::abs(std::max(lp(want.top_ids[j]), kFloor) -
                                    std::max(want.top_logprob[j], kFloor));
          d > worst) {
        worst = d;
        at_worst = j;
      }
    topk.push_back(worst);
    if (worst > print_above)
      std::printf(
          "  row %u (target %d: native %.4f, mtmd %.4f): top-32 rank %zu token %d native "
          "%.4f mtmd %.4f\n",
          want.position, want.target, lp(want.target), want.target_logprob, at_worst,
          want.top_ids[at_worst], lp(want.top_ids[at_worst]), want.top_logprob[at_worst]);
    const std::int32_t ref = want.top_ids.front();
    if (argmax == ref) {
      ++c.agree;
    } else {
      const auto at = std::ranges::find(want.top_ids, argmax);
      const bool tie =
          at != want.top_ids.end() &&
          want.top_logprob.front() -
                  want.top_logprob[static_cast<std::size_t>(at - want.top_ids.begin())] <=
              near_tie &&
          lp(argmax) - lp(ref) <= near_tie;
      (tie ? c.ties : c.hard) += 1;
    }
  }
  c.rows = static_cast<std::uint32_t>(nll.size());
  if (nll.empty()) return c;
  for (const double v : nll) c.mean_nll += v / static_cast<double>(nll.size());
  for (const double v : topk) c.mean_topk += v / static_cast<double>(topk.size());
  c.p99_nll = Quantile(nll, 0.99);
  c.p99_topk = Quantile(topk, 0.99);
  return c;
}

// Admits everything.
class TestExchange final : public rt::api::Exchange {
 public:
  bool Admit(const Admission&) override { return true; }
  bool Next(rt::Phase, std::uint64_t) override { return true; }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view) override { return true; }
  bool Continue() override { return true; }
};

class QwenVisionLlmGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto target = llmp::test_support::V1IdNamed("qwen38-27b-q4_k_m");
    const auto vision = llmp::test_support::V1IdNamed("qwen38-vision");
    if (!target || !vision)
      GTEST_FAIL() << "no published v1 qwen38-27b-q4_k_m or qwen38-vision in "
                   << llmp::test_support::V1IdsPath();
    LLMP_SKIP_UNLESS_PUBLISHED(*target, *vision);
    const fs::path published = llmp::test_support::V1Store();
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "qwen-vision-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    scratch_ = name;
    const fs::path store = scratch_ / "store";
    roles_.installed = store;
    roles_.spill = scratch_ / "spill";
    roles_.state = scratch_ / "state";
    for (const auto& path : {store, roles_.spill, roles_.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    for (const auto& id : {*target, *vision}) {
      ASSERT_TRUE(fs::is_directory(published / id, error)) << published / id;
      fs::create_directory_symlink(published / id, store / id, error);
      ASSERT_FALSE(error) << error.message();
    }
    cfg::ModelEntry llm;
    llm.name = "qwenv";
    llm.artifact = *target;
    llm.encoders = {*vision};
    config_.models = {llm};
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    ASSERT_TRUE(started) << started.error() << "\n" << Log();
    vision_ = dynamic_cast<rt::VisionLlm*>(server_->Find("qwenv"));
    ASSERT_NE(vision_, nullptr);
    memory_ = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
  }
  void TearDown() override {
    if (server_) {
      const auto retired = server_->TearDown();
      EXPECT_TRUE(retired) << (retired ? "" : retired.error());
      if (!retired) {
        std::ignore = server_.release();
        return;
      }
      server_.reset();
    }
    if (!scratch_.empty()) fs::remove_all(scratch_);
  }
  std::string Log() const {
    std::string text;
    std::rewind(log_.get());
    std::array<char, 4096> buffer{};
    while (const auto n = std::fread(buffer.data(), 1, buffer.size(), log_.get()))
      text.append(buffer.data(), n);
    return text;
  }
  static chat::ImagePart Image(std::string_view file) {
    const std::string bytes =
        ReadText(gd::DefaultPaths().experiments / "m35-p3a-vision" / "inputs" / file);
    const std::string type = file.ends_with(".jpg") ? "image/jpeg" : "image/png";
    return chat::ImagePart{.media_type = type,
                           .source = std::format("data:{};base64,{}", type, Base64(bytes)),
                           .estimated_tokens = 0};
  }

  fs::path scratch_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
  rt::VisionLlm* vision_ = nullptr;
  std::shared_ptr<rt::RequestMemory> memory_;
};

TEST_F(QwenVisionLlmGpu, ChatImagePromptScoresMatchMtmd) {
  // v1 (prereg.json: P3b-1a's bounds, mtmd's text geometries alone) is
  // reported; v2 (prereg-chat-v2.json, disclosed not blind: mtmd's spread
  // with its own encoder geometries too) governs.
  auto bounds_v1 = Registered(kMrope, "bounds.json");
  ASSERT_TRUE(bounds_v1.has_value()) << bounds_v1.error();
  ASSERT_TRUE(Registered(kTower, "prereg.json").has_value());
  ASSERT_TRUE(Registered(kTower, "prereg-chat-v2.json").has_value());
  // v2's bounds (unfloored), reported; the floored ones (the top-32
  // statistic floored at -20 nats, its bounds from mtmd's floored spread:
  // the amendment) govern.
  auto bounds_v2 = Registered(kTower, "bounds-chat-v2.json");
  ASSERT_TRUE(bounds_v2.has_value()) << bounds_v2.error();
  auto bounds = Registered(kTower, "bounds-chat-floor.json");
  ASSERT_TRUE(bounds.has_value()) << bounds.error();
  ASSERT_EQ(*bounds->root().find("topk_floor")->float64(), -20.0);
  const auto lb = *bounds->root().find("logits");
  const auto num = [&](std::string_view key) { return *lb.find(key)->float64(); };
  const auto lb1 = *bounds_v1->root().find("logits");
  const auto num1 = [&](std::string_view key) { return *lb1.find(key)->float64(); };
  const auto lb2 = *bounds_v2->root().find("logits");
  const auto num2 = [&](std::string_view key) { return *lb2.find(key)->float64(); };
  auto golden = LoadLogits();
  ASSERT_TRUE(golden.has_value()) << golden.error();
  const auto& g = *golden;
  ASSERT_EQ(g.images.size(), 2U);
  EXPECT_EQ(vision_->vision().begin, "<|vision_start|>");
  EXPECT_EQ(vision_->vision().end, "<|vision_end|>");
  EXPECT_FALSE(vision_->drafted());

  // mtmd's two-image prompt (m35-p3b1-mrope/inputs/two-images-qwen.txt) as
  // an OpenAI client sends it, rendered by the chat route.
  rt::api::ChatRequest request;
  request.model = "qwenv";
  request.messages.push_back(
      {.role = rt::api::Role::kUser,
       .content = chat::Content(std::vector<chat::MessagePart>{
           chat::TextPart{"Here are two pictures.\n"}, Image("shapes.png"), chat::TextPart{"\n"},
           Image("photo.jpg"), chat::TextPart{"\nDescribe each one briefly."}}),
       .reasoning = std::nullopt});
  request.messages.push_back(
      {.role = rt::api::Role::kAssistant,
       .content = chat::Content(std::string(
           "The first picture shows a red circle, a blue square and a green triangle on a white "
           "background. The second picture is an abstract pattern of colored rings and stripes "
           "over a smooth gradient.")),
       .reasoning = std::nullopt});
  request.temperature = 0;
  request.sent = rt::api::ChatRequest::kSentTemperature;
  TestExchange exchange;
  auto prompt = rt::service_detail::PrepareChat(*vision_, request, exchange, *memory_);
  ASSERT_TRUE(prompt) << prompt.error().message;
  const auto& rendered = prompt->tokens();
  ASSERT_EQ(prompt->media_first.size(), 2U);
  // The chat template's rendering opens with its own preamble (the default
  // system turn), which mtmd's raw prompt lacks: mtmd's tokens are the
  // rendering's from the first image's offset back to its turn.
  ASSERT_GE(prompt->media_first[0], g.images[0].first);
  const std::uint32_t offset = prompt->media_first[0] - g.images[0].first;
  for (std::size_t m = 0; m < 2; ++m)
    EXPECT_EQ(prompt->media_first[m] - offset, g.images[m].first) << "image " << m;
  ASSERT_GE(rendered.size(), offset + g.ids.size());
  std::size_t differ = 0;
  for (std::size_t i = 0; i < g.ids.size(); ++i) {
    const bool image = std::ranges::any_of(
        g.images, [&](const auto& span) { return i >= span.first && i < span.first + span.rows; });
    if (!image && rendered[offset + i] != g.ids[i] && differ++ < 8)
      std::printf("token %zu: native %d, mtmd %d\n", i, rendered[offset + i], g.ids[i]);
  }
  std::printf(
      "rendering: %zu tokens, mtmd's %zu from its row %u on (the template's preamble "
      "before), %zu text tokens differ\n",
      rendered.size(), g.ids.size(), offset, differ);
  EXPECT_EQ(differ, 0U) << "the rendering differs from mtmd's tokenization";

  // Serving's host fit and spans (each span's grid the encoder's), then
  // its encoder.
  rt::MemoryCharge charge;
  std::vector<rt::VisionImage> images;
  std::vector<std::vector<float>> rows;
  std::vector<rt::Llm::PromptMedia> spans;
  {
    rt::SwapParts parts;
    auto active = server_->Activate(*vision_, parts);
    ASSERT_TRUE(active) << active.error() << "\n" << Log();
  }
  auto refused =
      rt::service_detail::FitChatImages(*vision_, *prompt, *memory_, images, rows, spans, charge);
  ASSERT_FALSE(refused) << refused->message;
  ASSERT_EQ(spans.size(), 2U);
  for (std::size_t m = 0; m < 2; ++m) {
    std::printf("image %zu: fitted %u x %u, %u rows, grid %u x %u (mtmd's %u x %u)\n", m,
                images[m].width, images[m].height, spans[m].rows, spans[m].grid_w, spans[m].grid_h,
                g.images[m].nx, g.images[m].ny);
    EXPECT_EQ(spans[m].first - offset, g.images[m].first);
    // Scored on mtmd's prompt (no preamble): each span at mtmd's row.
    spans[m].first = g.images[m].first;
    EXPECT_EQ(spans[m].rows, g.images[m].rows);
    EXPECT_EQ(spans[m].grid_w, g.images[m].nx);
    EXPECT_EQ(spans[m].grid_h, g.images[m].ny);
    EXPECT_FALSE(spans[m].bidirectional) << "mtmd decodes qwen3vl's rows causally";
  }
  std::vector<const rt::VisionImage*> views;
  for (const auto& image : images) views.push_back(&image);
  auto encoded = vision_->Encode(views);
  ASSERT_TRUE(encoded) << encoded.error();
  ASSERT_EQ(encoded->size(), 2U);
  constexpr std::array<std::string_view, 2> kNames{"embd.shapes", "embd.photo"};
  for (std::size_t m = 0; m < 2; ++m) {
    ASSERT_EQ((*encoded)[m].size(), rows[m].size());
    std::ranges::copy((*encoded)[m], rows[m].begin());
    // Reported: serving's decode, fit and tower against mtmd's (stb_image's
    // decode and its own fit) from the prompt's golden run.
    auto theirs =
        GoldenRows("m35-p3b1-mrope-encoder", "qwen38_encoder.safetensors", kNames[m], false);
    ASSERT_TRUE(theirs) << theirs.error();
    const auto s = Compare(rows[m], *theirs, false);
    std::printf(
        "image %zu rows (serving's decode and fit) vs mtmd's: max_abs %.6g rel_rms %.6g "
        "min_row_cosine %.9f\n",
        m, s.max_abs, s.rel_rms, s.min_cosine);
  }

  // The prompt through the second image and kTextAfter text rows; the rest
  // of mtmd's rows teacher-forced through decode steps.
  const std::uint32_t start = g.images.back().first + g.images.back().rows + kTextAfter;
  std::size_t tail = 0;
  while (tail < g.rows.size() && g.rows[tail].position <= start) ++tail;
  ASSERT_GT(tail, 0U);
  ASSERT_EQ(g.rows[tail - 1].position, start);
  --tail;
  const std::size_t n = g.rows.size() - tail;
  ASSERT_EQ(start + n, g.ids.size());
  const auto head = std::span(g.ids).first(start);
  const std::vector<std::int32_t> teacher(g.ids.begin() + start, g.ids.end());
  const auto arm = [&](bool inject, std::span<const rt::Llm::PromptMedia> media) {
    std::vector<std::vector<float>> scored(g.rows.size());
    auto branch = vision_->branch(0);
    EXPECT_TRUE(branch) << (branch ? "" : branch.error());
    if (!branch) return scored;
    const std::array branches{*branch};
    EXPECT_TRUE(server_->SelectRequestBranches(*vision_, branches));
    EXPECT_TRUE((*branch)->Clear());
    auto begun = inject ? (*branch)->BeginMediaPrompt(head, media, 0, true)
                        : (*branch)->BeginPrompt(head, 0, true);
    EXPECT_TRUE(begun) << (begun ? "" : begun.error());
    std::vector<float> last;
    if (begun) {
      auto& session = **begun;
      while (!session.done()) {
        auto advanced = session.Advance();
        EXPECT_TRUE(advanced) << (advanced ? "" : advanced.error());
        if (!advanced) break;
      }
      last = session.last();
      EXPECT_TRUE(session.Finish());
    }
    rt::GenerateOptions options;
    options.max_tokens = static_cast<std::uint32_t>(n);
    options.stop = false;
    options.keep_logits = true;
    options.teacher = teacher;
    rt::Generation out;
    auto began = (*branch)->BeginGeneration(last, options, out);
    EXPECT_TRUE(began) << (began ? "" : began.error());
    if (began) {
      auto& generation = **began;
      while (!generation.done()) {
        std::vector<rt::Llm::GenerationSession*> wave{&generation};
        auto ran = vision_->RunGenerationWave(wave);
        EXPECT_TRUE(ran) << (ran ? "" : ran.error());
        if (!ran) break;
      }
      EXPECT_TRUE(generation.Finish());
    }
    EXPECT_TRUE(server_->EndRequestBranches(*vision_));
    EXPECT_EQ(out.tokens, teacher);
    for (std::size_t k = 0; k < std::min(n, out.logits.size()); ++k)
      scored[tail + k] = std::move(out.logits[k]);
    return scored;
  };
  const auto report = [&](std::string_view what, const Scored& s) {
    std::printf(
        "qwen38 %.*s: %u rows, agree %u, near ties %u, hard %u; |nll| mean %.6g p99 %.6g; "
        "top-32 mean %.6g p99 %.6g\n",
        static_cast<int>(what.size()), what.data(), s.rows, s.agree, s.ties, s.hard, s.mean_nll,
        s.p99_nll, s.mean_topk, s.p99_topk);
    EXPECT_EQ(s.rows, n) << what;
  };
  const double near_tie = num("near_tie");
  const auto within = [&](const Scored& sc, const auto& at) {
    return sc.mean_nll <= at("mean_abs_nll_diff") && sc.p99_nll <= at("p99_abs_nll_diff") &&
           sc.mean_topk <= at("mean_topk_diff") && sc.p99_topk <= at("p99_topk_diff") &&
           sc.hard <= static_cast<std::uint32_t>(at("max_hard_mismatches"));
  };
  // Every row printed (its floored top-32 worst and target): the
  // statistics can be recomputed from the log.
  const auto ours = Score(g, arm(true, spans), near_tie, -1.0);
  report("the tower's rows at their grids", ours);
  std::printf("  floored statistic against v1 bounds: %s; v2: %s; floored bounds: %s\n",
              within(ours, num1) ? "within" : "OUTSIDE", within(ours, num2) ? "within" : "OUTSIDE",
              within(ours, num) ? "within" : "OUTSIDE");
  EXPECT_LE(ours.mean_nll, num("mean_abs_nll_diff"));
  EXPECT_LE(ours.p99_nll, num("p99_abs_nll_diff"));
  EXPECT_LE(ours.mean_topk, num("mean_topk_diff"));
  EXPECT_LE(ours.p99_topk, num("p99_topk_diff"));
  EXPECT_LE(ours.hard, static_cast<std::uint32_t>(num("max_hard_mismatches")));
  // Diagnostic: mtmd's own rows of the prompt run through the same path.
  std::vector<std::vector<float>> theirs(2);
  std::vector<rt::Llm::PromptMedia> mtmd_spans = spans;
  for (std::size_t m = 0; m < 2; ++m) {
    auto golden_rows =
        GoldenRows("m35-p3b1-mrope-encoder", "qwen38_encoder.safetensors", kNames[m], false);
    ASSERT_TRUE(golden_rows) << golden_rows.error();
    theirs[m] = std::move(golden_rows->values);
    mtmd_spans[m].values = theirs[m];
    mtmd_spans[m].digest = llmp::base::Sha256()
                               .Update(std::as_bytes(std::span(theirs[m])))
                               .Update("mtmd's rows")
                               .Finish();
  }
  const auto reference = Score(g, arm(true, mtmd_spans), near_tie, num("p99_topk_diff"));
  report("diagnostic: mtmd's rows through the same path", reference);
  std::printf("  v1 bounds: %s; v2: %s; floored bounds: %s\n",
              within(reference, num1) ? "within" : "OUTSIDE",
              within(reference, num2) ? "within" : "OUTSIDE",
              within(reference, num) ? "within" : "OUTSIDE");
  // Reported: the second image's rows from the tower on photo-a.png (the
  // tower gate's PNG of the same photo: Pillow's decode, no fit), so the
  // tower's error is seen apart from serving's JPEG decode.
  {
    const std::string png =
        ReadText(gd::DefaultPaths().experiments / kTower / "inputs" / "photo-a.png");
    const auto bytes = std::span(reinterpret_cast<const std::uint8_t*>(png.data()), png.size());
    auto fitted = vision_->Fit(
        bytes,
        {.max_bytes = bytes.size(), .max_pixels = 1ULL << 26U, .max_decode_bytes = 4ULL << 30U}, 0);
    ASSERT_TRUE(fitted) << fitted.error();
    ASSERT_EQ(fitted->rows, spans[1].rows);
    const std::array<const rt::VisionImage*, 1> one{&*fitted};
    auto rows_png = vision_->Encode(one);
    ASSERT_TRUE(rows_png) << rows_png.error();
    std::vector<float> values = std::move((*rows_png)[0]);
    std::vector<rt::Llm::PromptMedia> png_spans = spans;
    png_spans[1].values = values;
    png_spans[1].digest = fitted->digest;
    const auto png_scored = Score(g, arm(true, png_spans), near_tie, num("p99_topk_diff"));
    report("reported: the photo's rows from photo-a.png", png_scored);
    std::printf("  floored bounds: %s\n", within(png_scored, num) ? "within" : "OUTSIDE");
  }
  const auto control = Score(g, arm(false, {}), near_tie);
  report("control: the placeholder's token rows", control);
  EXPECT_GT(control.mean_nll, num("mean_abs_nll_diff"));
}

// Slice P5c (G3): Qwen3-VL video_url rendering matches Qwen3VLProcessor
// (2 fps sampling, temporal_patch=2, <t.t seconds> timestamps, outer wrap,
// M-RoPE per temporal pair), respects context budget frame capping, and
// refuses video_url with 400 until qualified.
TEST_F(QwenVisionLlmGpu, AVideoPromptRendersAsTheProcessors) {
  const fs::path refs =
      fs::path(llmp::test_support::StandingModelsDir()) / "references" / "m35-p5c";
  const std::string index_text = ReadText(refs / "golden" / "index.json");
  if (index_text.empty()) GTEST_SKIP() << "no Qwen3-VL video references at " << refs;
  auto index = json::Parse(index_text);
  ASSERT_TRUE(index.has_value());
  const auto files = *index->root().find("files");
  ASSERT_GT(files.size(), 0U);

  // Before qualification, video_url is refused with 400.
  const bool was_qualified = vision_->vision().video.qualified;
  if (!was_qualified) {
    const auto first_entry = files.at(0);
    const std::string name(first_entry.find("file")->string());
    const std::string body =
        std::format(R"({{"model":"qwenv","temperature":0,"messages":[{{"role":"user","content":[)"
                    R"({{"type":"video_url","video_url":{{"url":"data:video/mp4;base64,{}"}}}},)"
                    R"({{"type":"text","text":"Describe this."}}]}}]}})",
                    Base64(ReadText(refs / "inputs" / "video" / name)));
    auto parsed = rt::api::ParseChatRequest(body, memory_.get());
    ASSERT_TRUE(parsed) << parsed.error().message;
    TestExchange exchange;
    auto refused = rt::service_detail::PrepareChat(*vision_, *parsed, exchange, *memory_);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().status, 400);
  }

  vision_->SetVideoQualifiedForGate(true);
  const auto video_token = vision_->tokenizer().Find("<|video_pad|>");
  for (std::size_t f = 0; f < files.size(); ++f) {
    const auto e = files.at(f);
    const std::string name(e.find("file")->string());
    const std::string prompt_text(e.find("prompt")->string());
    SCOPED_TRACE(name);
    const std::string ids_bytes = ReadText(refs / "golden" / (name + ".ids.i32"));
    ASSERT_EQ(ids_bytes.size() % 4, 0U);
    std::vector<std::int32_t> want(ids_bytes.size() / 4);
    std::memcpy(want.data(), ids_bytes.data(), ids_bytes.size());
    const auto grid = *e.find("grid_thw");
    const auto spans = static_cast<std::size_t>(*grid.at(0).int64());
    const auto rows =
        static_cast<std::uint32_t>((*grid.at(1).int64() / 2) * (*grid.at(2).int64() / 2));
    std::string prompt_json;
    json::AppendQuoted(prompt_text, prompt_json);
    const std::string body =
        std::format(R"({{"model":"qwenv","temperature":0,"messages":[{{"role":"user","content":[)"
                    R"({{"type":"video_url","video_url":{{"url":"data:video/mp4;base64,{}"}}}},)"
                    R"({{"type":"text","text":{}}}]}}]}})",
                    Base64(ReadText(refs / "inputs" / "video" / name)), prompt_json);
    auto parsed = rt::api::ParseChatRequest(body, memory_.get());
    ASSERT_TRUE(parsed) << parsed.error().message;
    parsed->enable_thinking = false;
    TestExchange exchange;
    auto prompt = rt::service_detail::PrepareChat(*vision_, *parsed, exchange, *memory_);
    ASSERT_TRUE(prompt) << prompt.error().message;
    const auto& tokens = prompt->tokens();
    ASSERT_EQ(prompt->media_first.size(), spans);
    ASSERT_EQ(tokens.size(), want.size());
    std::size_t differ = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      const bool frame = std::ranges::any_of(
          prompt->media_first, [&](std::uint32_t first) { return i >= first && i < first + rows; });
      if (!frame && tokens[i] != want[i] && differ++ < 8)
        std::printf("token %zu: native %d, processor %d\n", i, tokens[i], want[i]);
    }
    EXPECT_EQ(differ, 0U) << "the rendering differs from Qwen3VLProcessor";
    if (video_token) {
      for (const std::uint32_t first : prompt->media_first)
        for (std::uint32_t r = 0; r < rows; ++r) EXPECT_EQ(want[first + r], *video_token) << first;
    }
    if (f == 0) {
      // Context budget cap drops frames to fit room, and refuses when no room.
      const std::uint32_t usable = vision_->usable_context();
      const std::uint32_t room = 1000;
      ASSERT_GT(usable, room);
      auto request = *parsed;
      request.max_tokens = usable - room;
      auto capped = rt::service_detail::PrepareChat(*vision_, request, exchange, *memory_);
      ASSERT_TRUE(capped) << capped.error().message;
      EXPECT_GT(capped->media_first.size(), 0U);
      EXPECT_LT(capped->media_first.size(), spans);
      EXPECT_LE(capped->tokens().size(), room);
      request.max_tokens = usable - 20;
      auto no_room = rt::service_detail::PrepareChat(*vision_, request, exchange, *memory_);
      EXPECT_FALSE(no_room);
    }
  }
}

// Slice P5c (G4): Qwen3.8-27B + qwen38-vision video reply scores against HF
// F32 truth on frame-order and frame-count clips (bounds-p5c-qwen3vl.json).
TEST_F(QwenVisionLlmGpu, AVideoPromptScoresWithinTheBounds) {
  const fs::path refs =
      fs::path(llmp::test_support::StandingModelsDir()) / "references" / "m35-p5c";
  if (!fs::exists(refs / "golden" / "index.json"))
    GTEST_SKIP() << "no Qwen3-VL video references at " << refs;
  if (std::getenv("LLMP_VIDEO_G4") == nullptr) GTEST_SKIP() << "G4 runs with LLMP_VIDEO_G4=1";
  const bool qualified = vision_->vision().video.qualified;
  vision_->SetVideoQualifiedForGate(true);
  std::vector<std::string> failed;
  const auto check = [&failed](bool ok, std::string what) {
    if (!ok) failed.push_back(std::move(what));
  };
  const fs::path experiment = gd::DefaultPaths().experiments / "m35-p5-video";
  const std::string bounds_text = ReadText(experiment / "bounds-p5c-qwen3vl.json");
  ASSERT_FALSE(bounds_text.empty());
  std::printf("bounds-p5c-qwen3vl.json sha256 %s\n",
              llmp::base::ToHex(llmp::base::Sha256().Update(bounds_text).Finish()).c_str());
  {
    rt::SwapParts parts;
    auto active = server_->Activate(*vision_, parts);
    ASSERT_TRUE(active) << active.error() << "\n" << Log();
  }
  struct Clip {
    std::string name;
    bool reversed_required;
  };
  const std::array<Clip, 2> clips{{{"p5c-order.mp4", true}, {"p5c-count.mp4", false}}};
  for (const Clip& c : clips) {
    const std::string& clip = c.name;
    SCOPED_TRACE(clip);
    const std::string truth_text = ReadText(refs / "golden" / (clip + ".float32.json"));
    ASSERT_FALSE(truth_text.empty()) << "missing HF F32 truth for " << clip;
    auto truth = json::Parse(truth_text);
    ASSERT_TRUE(truth.has_value());
    const auto root = truth->root();
    Golden golden;
    const auto ids = *root.find("ids");
    for (std::size_t i = 0; i < ids.size(); ++i)
      golden.ids.push_back(static_cast<std::int32_t>(*ids.at(i).int64()));
    const auto frames = *root.find("frames");
    for (std::size_t i = 0; i < frames.size(); ++i)
      golden.images.push_back({.first = static_cast<std::uint32_t>(*frames.at(i).at(0).int64()),
                               .rows = static_cast<std::uint32_t>(*frames.at(i).at(1).int64()),
                               .nx = 0,
                               .ny = 0});
    const auto rows_json = *root.find("rows");
    for (std::size_t i = 0; i < rows_json.size(); ++i) {
      const auto r = rows_json.at(i);
      Golden::Row row{.position = static_cast<std::uint32_t>(*r.find("position")->int64()),
                      .target = static_cast<std::int32_t>(*r.find("target")->int64()),
                      .target_logprob = *r.find("target_logprob")->float64(),
                      .top_ids = {},
                      .top_logprob = {}};
      const auto top = *r.find("top");
      for (std::size_t t = 0; t < top.size(); ++t) {
        row.top_ids.push_back(static_cast<std::int32_t>(*top.at(t).at(0).int64()));
        row.top_logprob.push_back(*top.at(t).at(1).float64());
      }
      golden.rows.push_back(std::move(row));
    }
    const auto spread = *root.find("spread_bf16_vs_f32");
    const auto sp = [&](std::string_view key) { return *spread.find(key)->float64(); };
    const auto prompt_len = static_cast<std::size_t>(*root.find("prompt_len")->int64());
    const std::string prompt_text(root.find("prompt")->string());
    const std::string clip_bytes = ReadText(refs / "inputs" / "video" / clip);
    ASSERT_FALSE(clip_bytes.empty());

    std::string prompt_json;
    json::AppendQuoted(prompt_text, prompt_json);
    const std::string body =
        std::format(R"({{"model":"qwenv","temperature":0,"messages":[{{"role":"user","content":[)"
                    R"({{"type":"video_url","video_url":{{"url":"data:video/mp4;base64,{}"}}}},)"
                    R"({{"type":"text","text":{}}}]}}]}})",
                    Base64(clip_bytes), prompt_json);
    auto parsed = rt::api::ParseChatRequest(body, memory_.get());
    ASSERT_TRUE(parsed) << parsed.error().message;
    parsed->enable_thinking = false;
    TestExchange exchange;
    auto prompt = rt::service_detail::PrepareChat(*vision_, *parsed, exchange, *memory_);
    ASSERT_TRUE(prompt) << prompt.error().message;
    ASSERT_EQ(prompt->tokens().size(), prompt_len);
    ASSERT_EQ(prompt->media_first.size(), golden.images.size());
    for (std::size_t m = 0; m < golden.images.size(); ++m)
      ASSERT_EQ(prompt->media_first[m], golden.images[m].first) << m;

    rt::MemoryCharge charge;
    std::vector<rt::VisionImage> ours_images;
    std::vector<std::vector<float>> ours_rows;
    std::vector<rt::Llm::PromptMedia> ours_spans;
    auto refused = rt::service_detail::FitChatImages(*vision_, *prompt, *memory_, ours_images,
                                                     ours_rows, ours_spans, charge);
    ASSERT_FALSE(refused) << refused->message;
    ASSERT_EQ(ours_images.size(), golden.images.size());
    {
      std::vector<const rt::VisionImage*> views;
      for (const auto& img : ours_images) views.push_back(&img);
      auto encoded = vision_->Encode(views);
      ASSERT_TRUE(encoded) << encoded.error();
      for (std::size_t m = 0; m < ours_spans.size(); ++m) {
        ours_rows[m] = std::move((*encoded)[m]);
        ours_spans[m].values = ours_rows[m];
      }
    }

    const auto head = std::span(prompt->tokens());
    const std::vector<std::int32_t> teacher(
        golden.ids.begin() + static_cast<std::ptrdiff_t>(prompt_len), golden.ids.end());
    const auto run_arm = [&](std::span<const rt::Llm::PromptMedia> media) {
      std::vector<std::vector<float>> scored(golden.rows.size());
      auto branch = vision_->branch(0);
      EXPECT_TRUE(branch) << (branch ? "" : branch.error());
      if (!branch) return scored;
      const std::array branches{*branch};
      EXPECT_TRUE(server_->SelectRequestBranches(*vision_, branches));
      EXPECT_TRUE((*branch)->Clear());
      auto begun = (*branch)->BeginMediaPrompt(head, media, 0, true);
      EXPECT_TRUE(begun) << (begun ? "" : begun.error());
      std::vector<float> last;
      if (begun) {
        auto& session = **begun;
        while (!session.done()) {
          auto advanced = session.Advance();
          EXPECT_TRUE(advanced) << (advanced ? "" : advanced.error());
          if (!advanced) break;
        }
        last = session.last();
        EXPECT_TRUE(session.Finish());
      }
      rt::GenerateOptions options;
      options.max_tokens = static_cast<std::uint32_t>(teacher.size());
      options.stop = false;
      options.keep_logits = true;
      options.teacher = teacher;
      rt::Generation out;
      auto began = (*branch)->BeginGeneration(last, options, out);
      EXPECT_TRUE(began) << (began ? "" : began.error());
      if (began) {
        auto& generation = **began;
        while (!generation.done()) {
          std::vector<rt::Llm::GenerationSession*> wave{&generation};
          auto ran = vision_->RunGenerationWave(wave);
          EXPECT_TRUE(ran) << (ran ? "" : ran.error());
          if (!ran) break;
        }
        EXPECT_TRUE(generation.Finish());
      }
      EXPECT_TRUE(server_->EndRequestBranches(*vision_));
      EXPECT_EQ(out.tokens, teacher);
      for (std::size_t k = 0; k < std::min(golden.rows.size(), out.logits.size()); ++k)
        scored[k] = std::move(out.logits[k]);
      return scored;
    };

    const auto encode_variant = [&](std::string_view label,
                                    std::vector<std::vector<float>> planes) {
      std::vector<rt::VisionImage> imgs = ours_images;
      for (std::size_t m = 0; m < imgs.size(); ++m) {
        imgs[m].planes = std::move(planes[m]);
        imgs[m].digest = llmp::base::Sha256()
                             .Update(label)
                             .Update(std::as_bytes(std::span(ours_images[m].digest)))
                             .Finish();
      }
      std::vector<const rt::VisionImage*> views;
      for (const auto& img : imgs) views.push_back(&img);
      auto encoded = vision_->Encode(views);
      EXPECT_TRUE(encoded) << (encoded ? "" : encoded.error());
      std::vector<std::vector<float>> r =
          encoded ? std::move(*encoded) : std::vector<std::vector<float>>{};
      std::vector<rt::Llm::PromptMedia> sp_out = ours_spans;
      for (std::size_t m = 0; m < sp_out.size() && m < r.size(); ++m) {
        sp_out[m].values = r[m];
        sp_out[m].digest = imgs[m].digest;
      }
      return std::pair{std::move(r), std::move(sp_out)};
    };

    // Build reference (HF ref.png paired), grey, dropped (frame0 duplicated), and reversed pairs.
    const std::size_t n_spans = ours_images.size();
    const std::uint32_t fw = ours_images[0].width, fh = ours_images[0].height;
    const std::size_t frame_floats = std::size_t{fw} * fh * 3;
    const std::size_t frame_bytes = frame_floats;
    auto png = chat::DecodeImage(
        [&] {
          const std::string text = ReadText(refs / "golden" / (clip + ".ref.png"));
          return std::vector<std::uint8_t>(text.begin(), text.end());
        }(),
        {.max_bytes = std::uint64_t{1} << 30,
         .max_pixels = std::uint64_t{1} << 30,
         .max_decode_bytes = std::uint64_t{1} << 32});
    ASSERT_TRUE(png) << png.error();
    ASSERT_EQ(png->width, fw);
    ASSERT_EQ(png->height, std::uint64_t{fh} * n_spans * 2);

    std::vector<std::vector<float>> ref_planes, grey_planes, dropped_planes, reversed_planes;
    for (std::size_t s = 0; s < n_spans; ++s) {
      std::vector<float> pair_ref;
      pair_ref.reserve(frame_floats * 2);
      for (std::size_t f = 0; f < 2; ++f) {
        const std::size_t idx = (s * 2) + f;
        chat::RgbImage frame{.width = fw, .height = fh};
        frame.rgb.assign(png->rgb.begin() + static_cast<std::ptrdiff_t>(idx * frame_bytes),
                         png->rgb.begin() + static_cast<std::ptrdiff_t>((idx + 1) * frame_bytes));
        auto pl = chat::PlanarUnit(frame);
        pair_ref.insert(pair_ref.end(), pl.begin(), pl.end());
      }
      ref_planes.push_back(std::move(pair_ref));
      // Grey control.
      grey_planes.emplace_back(frame_floats * 2, 128.0F / 255.0F);
      // Dropped control: replace odd frame (second half) with even frame (first half).
      std::vector<float> drop(frame_floats * 2);
      std::copy_n(ours_images[s].planes.begin(), frame_floats, drop.begin());
      std::copy_n(ours_images[s].planes.begin(), frame_floats,
                  drop.begin() + static_cast<std::ptrdiff_t>(frame_floats));
      dropped_planes.push_back(std::move(drop));
    }
    for (std::size_t s = 0; s < n_spans; ++s)
      reversed_planes.push_back(ours_images[n_spans - 1 - s].planes);

    auto [ref_r, ref_sp] = encode_variant("ref", std::move(ref_planes));
    auto [grey_r, grey_sp] = encode_variant("grey", std::move(grey_planes));
    auto [drop_r, drop_sp] = encode_variant("dropped", std::move(dropped_planes));
    auto [rev_r, rev_sp] = encode_variant("reversed", std::move(reversed_planes));

    constexpr double kNearTie = 0.05;
    const auto s_ours = Score(golden, run_arm(ours_spans), kNearTie);
    const auto s_ref = Score(golden, run_arm(ref_sp), kNearTie);
    const auto s_grey = Score(golden, run_arm(grey_sp), kNearTie);
    const auto s_drop = Score(golden, run_arm(drop_sp), kNearTie);
    const auto s_rev = Score(golden, run_arm(rev_sp), kNearTie);

    const double b_mean = 2.0 * sp("mean_abs_nll_diff");
    const double b_p99 = 2.0 * sp("p99_abs_nll_diff");
    const double b_tmean = 2.0 * sp("mean_topk_diff");
    const double b_tp99 = 2.0 * sp("p99_topk_diff");
    const auto b_hard = static_cast<std::uint32_t>(2.0 * sp("hard_mismatches"));

    std::printf(
        "[ P5c G4 ] %s (%u rows): ours-ref mean=%.4f (<=%.4f) p99=%.4f (<=%.4f) "
        "top32 mean=%.4f (<=%.4f) p99=%.4f (<=%.4f) hard=%u vs %u (+%u)\n"
        "           controls (minus ref, >%.4f): grey=%.4f dropped=%.4f reversed=%.4f\n",
        clip.c_str(), s_ours.rows, s_ours.mean_nll - s_ref.mean_nll, b_mean,
        s_ours.p99_nll - s_ref.p99_nll, b_p99, s_ours.mean_topk - s_ref.mean_topk, b_tmean,
        s_ours.p99_topk - s_ref.p99_topk, b_tp99, s_ours.hard, s_ref.hard, b_hard, b_mean,
        s_grey.mean_nll - s_ref.mean_nll, s_drop.mean_nll - s_ref.mean_nll,
        s_rev.mean_nll - s_ref.mean_nll);

    check(s_ours.mean_nll - s_ref.mean_nll <= b_mean, clip + " mean_nll");
    check(s_ours.p99_nll - s_ref.p99_nll <= b_p99, clip + " p99_nll");
    check(s_ours.mean_topk - s_ref.mean_topk <= b_tmean, clip + " mean_topk");
    check(s_ours.p99_topk - s_ref.p99_topk <= b_tp99, clip + " p99_topk");
    check(s_ours.hard <= s_ref.hard + b_hard, clip + " hard");
    check(s_grey.mean_nll - s_ref.mean_nll > b_mean, clip + " grey control");
    check(s_drop.mean_nll - s_ref.mean_nll > b_mean, clip + " dropped control");
    if (c.reversed_required)
      check(s_rev.mean_nll - s_ref.mean_nll > b_mean, clip + " reversed control");
  }
  for (const auto& f : failed) std::printf("[ P5c G4 ] FAILED: %s\n", f.c_str());
  EXPECT_EQ(failed.empty(), qualified) << "G4 verdict (" << (failed.empty() ? "PASS" : "FAIL")
                                       << ") disagrees with kVideoQualifiedWidths ("
                                       << (qualified ? "qualified" : "unqualified") << ")";
}

}  // namespace
