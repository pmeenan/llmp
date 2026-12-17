// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Gemma 3's SigLIP vision tower on the GPU (slice P3a): the archived
// mmproj-model-f16-4B.gguf imported by the clip mapping
// (spec/mappings/vision_siglip.cc) into the published v1 store
// ("gemma3-vision"), its stored encoder stage run by the engine's typed
// executor through the composite runner (runtime/engine_pipeline.h), the
// committed images decoded and fitted as serving does (chat/image_decode.h,
// chat/image_preprocess.h, the resize the stage's image.input states).
//
// The gate is v2 (bounds-gemma3-v2.json): v1 governed against mtmd's
// encoder with flash attention on, which compare.py showed is mtmd's own
// outlier, and failed narrowly (recorded in the report). v2 governs
// against mtmd's median geometries (encoder flash attention off; scores
// with it off and text decodes of 16), twice mtmd's worst spread over all
// its geometries.
//
// The independent reference is llama.cpp mtmd on the same mmproj
// (tools/reference/vision_mtmd_golden.py, llamacpp_mtmd_vision.cc): its
// encoder rows of photo.jpg and tall.png
// (docs/experiments/m35-p3a-gemma3-encoder/golden/gemma3_encoder.safetensors) and of
// shapes.png (slice I3's golden). Bounds: docs/experiments/m35-p3a-vision/
// bounds-gemma3.json, written from mtmd's own spread across its encoder
// settings before the first native run; the test prints its SHA-256.
//
// The second test injects the tower's own rows into the served Gemma 3 4B
// QAT's prompt (Llm::Branch::BeginMediaPrompt, slice I3) and scores a
// two-image prompt teacher-forced against mtmd's scores of the same prompt
// (m35-p3a-gemma3-logits/golden/gemma3_logits.safetensors), under the same
// bounds file's logits bounds;
// a control without the rows (the placeholders' token rows) must exceed
// them.
//
// The typed stage runs in a typed-only composition of the generic runner
// (the video kind's shape: a request edge into the first typed stage). That
// is the runner's fixture for this check, not a video model.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "artifact_writer.h"
#include "base/json.h"
#include "base/sha256.h"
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
namespace json = llmp::base::json;

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
constexpr std::uint64_t kExecutionCap = 32ULL << 30U;
constexpr std::string_view kExperiment = "m35-p3a-vision";

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};

std::string ReadText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// mtmd's rows of an image, F32 [rows, width].
struct Rows {
  std::uint64_t rows = 0, width = 0;
  std::vector<float> values;
};

std::expected<Rows, std::string> GoldenRows(std::string_view experiment, std::string_view file,
                                            std::string_view tensor) {
  auto g = gd::LoadSafetensors(experiment, file);
  if (!g) return std::unexpected(g.error());
  auto t = g->find(tensor);
  if (!t) return std::unexpected(t.error());
  auto values = (*t)->AsFloats();
  if (!values || (*t)->shape.size() != 2) return std::unexpected("not F32 [rows, width]");
  return Rows{.rows = (*t)->shape[0], .width = (*t)->shape[1], .values = std::move(*values)};
}

struct Spread {
  double max_abs = 0, rel_rms = 0, min_cosine = 1;
};

// Native rows (WHCN [w, h, width, 1]: row t = x + w y, channel c at t +
// rows c) against the reference's [rows, width].
Spread Compare(std::span<const float> native, const Rows& reference) {
  Spread s;
  double diff2 = 0, ref2 = 0;
  for (std::uint64_t r = 0; r < reference.rows; ++r) {
    double dot = 0, nn = 0, nr = 0;
    for (std::uint64_t c = 0; c < reference.width; ++c) {
      const double a = native[r + reference.rows * c];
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

// A diagnostic: with LLMP_TEST_VISION_DUMP set, the native rows and scores
// are written there (embd.<name>.f32, F32 [rows, width]; rows.jsonl as the
// reference tool writes it) for comparison with every reference run
// (docs/experiments/m35-p3a-vision/compare.py). Off by default.
const char* DumpDir() {
  return std::getenv("LLMP_TEST_VISION_DUMP");  // NOLINT(concurrency-mt-unsafe)
}
void DumpFloats(const std::string& name, std::span<const float> values) {
  if (DumpDir() == nullptr) return;
  std::ofstream out(fs::path(DumpDir()) / name, std::ios::binary);
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size_bytes()));
}

class VisionEncoderGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto id = llmp::test_support::V1IdNamed("gemma3-vision");
    if (!id) GTEST_FAIL() << "no published v1 gemma3-vision in " << llmp::test_support::V1Store();
    LLMP_SKIP_UNLESS_PUBLISHED("gemma3-vision", "gemma3");
    vision_ = *id;
    const fs::path published = llmp::test_support::V1Store();
    std::error_code error;
    ASSERT_TRUE(fs::is_directory(published / vision_, error)) << published / vision_;
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    std::string name = (root / "vision-encoder-XXXXXX").string();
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
    fs::create_directory_symlink(published / vision_, store_ / vision_, error);
    ASSERT_FALSE(error) << error.message();
    auto vision = rt::OpenInstalled(store_, vision_);
    ASSERT_TRUE(vision) << vision.error();
    auto stored = sp::StoredSpec(*vision);
    ASSERT_TRUE(stored) << stored.error();
    ASSERT_EQ(stored->stages.size(), 1U);
    stage_ = stored->stages.front();
    ASSERT_EQ(stage_.role, sp::StageRole::kEncoder);
    // The typed-only composition: the stored encoder stage, its input the
    // request's (a request edge).
    sp::ModelSpec spec{.pipeline = sp::PipelineKind::kVideo, .stages = {stage_}};
    spec.stages.front().artifact = 0;
    sp::Canonicalize(spec);
    ASSERT_TRUE(sp::Validate(spec)) << sp::Validate(spec).error();
    llmp::test::CompositionPlan composition;
    composition.architecture = "VisionEncoderFixture";
    composition.components = {{"vision", vision_, vision->model().architecture}};
    composition.spec = sp::ToJson(spec);
    composition_ = llmp::test::Publish(store_, llmp::test::Render(composition)).filename().string();
    cfg::ModelEntry entry;
    entry.name = "vision";
    entry.composition = composition_;
    config_.models = {entry};
    // The served Gemma 3 4B QAT (the published v1 artifact), set up for
    // injected rows (the diagnostic: the chat route does not read it).
    const auto gemma = llmp::test_support::V1IdNamed("gemma3");
    if (!gemma) GTEST_FAIL() << "no published v1 gemma3";
    fs::create_directory_symlink(published / *gemma, store_ / *gemma, error);
    ASSERT_FALSE(error) << error.message();
    cfg::ModelEntry llm;
    llm.name = "gemma3";
    llm.artifact = *gemma;
    // Prompt chunks of 512 rows: an image's 256 bidirectional rows are never
    // split, so a chunk must hold them (the bounded default is 128).
    llm.overrides["prefill_chunk"] = std::int64_t{512};
    config_.models.push_back(llm);
    options_.diagnostic_injected_prompts = true;
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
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
  std::string vision_, composition_;
  sp::Stage stage_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
};

TEST_F(VisionEncoderGpu, Gemma3TowerMatchesMtmdsEncoderRows) {
  const fs::path experiment = gd::DefaultPaths().experiments / kExperiment;
  const fs::path bounds_path = experiment / "bounds-gemma3-v2.json";
  const std::string bounds_text = ReadText(bounds_path);
  ASSERT_FALSE(bounds_text.empty()) << bounds_path;
  std::printf("bounds %s sha256 %s\n", bounds_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(bounds_text).Finish()).c_str());
  auto bounds = json::Parse(bounds_text);
  ASSERT_TRUE(bounds.has_value());
  const auto encoder = *bounds->root().find("encoder");
  const double max_rel_rms = *encoder.find("max_rel_rms")->float64();
  const double min_cosine = *encoder.find("min_row_cosine")->float64();
  const double max_abs = *encoder.find("max_abs")->float64();
  // The strict check beside v2: twice mtmd's F32-only spread.
  const fs::path strict_path = experiment / "bounds-gemma3-f32.json";
  const std::string strict_text = ReadText(strict_path);
  ASSERT_FALSE(strict_text.empty()) << strict_path;
  std::printf("bounds %s sha256 %s\n", strict_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(strict_text).Finish()).c_str());
  auto strict = json::Parse(strict_text);
  ASSERT_TRUE(strict.has_value());
  const auto strict_encoder = *strict->root().find("encoder");
  const double strict_rel_rms = *strict_encoder.find("max_rel_rms")->float64();
  const double strict_cosine = *strict_encoder.find("min_row_cosine")->float64();

  auto spec = rt::VisionInputOf(stage_);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  struct Case {
    std::string image;
    std::string experiment, file, tensor;
  };
  const std::vector<Case> cases{
      {"photo.jpg", "m35-p3a-gemma3-encoder-v2", "gemma3_encoder.safetensors", "embd.photo"},
      {"tall.png", "m35-p3a-gemma3-encoder-v2", "gemma3_encoder.safetensors", "embd.tall"},
      {"shapes.png", "m35-p3a-gemma3-encoder-v2", "gemma3_encoder.safetensors", "embd.shapes"}};
  std::vector<rt::PipelineInput> inputs(cases.size());
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const std::string bytes = ReadText(experiment / "inputs" / cases[i].image);
    auto decoded = llmp::chat::DecodeImage(
        std::span(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()),
        {.max_bytes = 64ULL << 20U, .max_pixels = 1ULL << 26U, .max_decode_bytes = 4ULL << 30U});
    ASSERT_TRUE(decoded.has_value()) << decoded.error();
    auto planes = llmp::chat::PreprocessImage(*decoded, *spec);
    ASSERT_TRUE(planes.has_value()) << planes.error();
    const auto raw = std::as_bytes(std::span(*planes));
    inputs[i].input.assign(raw.begin(), raw.end());
    inputs[i].input_rows = spec->width * spec->height;
  }

  server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
  const auto started = server_->Start(true);
  ASSERT_TRUE(started) << started.error() << "\n" << Log();
  auto* pipeline = dynamic_cast<rt::EnginePipeline*>(server_->Find("vision"));
  ASSERT_NE(pipeline, nullptr);
  ASSERT_GE(pipeline->batch_capacity(), cases.size());
  rt::SwapParts in;
  auto active = server_->Activate(*pipeline, in);
  ASSERT_TRUE(active) << active.error();

  // All three images as one batch (three owners of one typed invocation),
  // then each alone: a batch's rows are each image's alone.
  auto batched = pipeline->Run(inputs);
  ASSERT_TRUE(batched) << batched.error() << "\n" << Log();
  ASSERT_EQ(batched->size(), cases.size());
  for (std::size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(cases[i].image);
    const auto& out = (*batched)[i];
    auto reference = GoldenRows(cases[i].experiment, cases[i].file, cases[i].tensor);
    ASSERT_TRUE(reference.has_value()) << reference.error();
    ASSERT_EQ(out.shape, (llmp::components::SpatialShape{16, 16, reference->width, 1}));
    ASSERT_EQ(out.values.size(), reference->rows * reference->width);
    const auto spread = Compare(out.values, *reference);
    if (DumpDir() != nullptr) {
      std::vector<float> rows(out.values.size());
      for (std::uint64_t r = 0; r < reference->rows; ++r)
        for (std::uint64_t c = 0; c < reference->width; ++c)
          rows[r * reference->width + c] = out.values[r + reference->rows * c];
      DumpFloats("embd." + cases[i].image + ".f32", rows);
    }
    std::printf("%s: max_abs %.6g rel_rms %.6g min_row_cosine %.9f\n", cases[i].image.c_str(),
                spread.max_abs, spread.rel_rms, spread.min_cosine);
    EXPECT_LE(spread.rel_rms, max_rel_rms);
    EXPECT_GE(spread.min_cosine, min_cosine);
    EXPECT_LE(spread.max_abs, max_abs);
    EXPECT_LE(spread.rel_rms, strict_rel_rms) << "the F32-only bound";
    EXPECT_GE(spread.min_cosine, strict_cosine) << "the F32-only bound";

    auto alone = pipeline->Run(std::span(inputs).subspan(i, 1));
    ASSERT_TRUE(alone) << alone.error();
    ASSERT_EQ(alone->size(), 1U);
    const auto joined = Compare(
        (*alone)[0].values, Rows{.rows = reference->rows, .width = reference->width, .values = [&] {
                                   std::vector<float> rows(out.values.size());
                                   for (std::uint64_t r = 0; r < reference->rows; ++r)
                                     for (std::uint64_t c = 0; c < reference->width; ++c)
                                       rows[r * reference->width + c] =
                                           out.values[r + reference->rows * c];
                                   return rows;
                                 }()});
    std::printf("%s alone vs batched: max_abs %.6g rel_rms %.6g\n", cases[i].image.c_str(),
                joined.max_abs, joined.rel_rms);
    EXPECT_LE(joined.rel_rms, max_rel_rms);
  }
}

// ------------------------------------------------------------ Gemma 4

// Gemma 4's encoder goldens are 28 to 53 MB each (seven images of up to
// 1,064 rows of 5,376): their provenance is committed (docs/experiments/
// <experiment>/golden/provenance.json, the files' SHA-256 among its
// outputs), the files kept beside the published store on the Sparks
// (<models>/references/m35-p3a3/<experiment>/golden/), and loaded there only
// if the provenance there is the committed one byte for byte (the loader
// then checks the file against it).
std::expected<Rows, std::string> StandingRows(std::string_view experiment, std::string_view file,
                                              std::string_view tensor) {
  auto paths = gd::DefaultPaths();
  const fs::path committed = paths.experiments / experiment / "golden" / "provenance.json";
  paths.experiments = fs::path(llmp::test_support::StandingModelsDir()) / "references" / "m35-p3a3";
  const fs::path standing = paths.experiments / experiment / "golden" / "provenance.json";
  const std::string want = ReadText(committed), have = ReadText(standing);
  if (want.empty() || want != have)
    return std::unexpected(
        std::format("{} is not the committed {}", standing.string(), committed.string()));
  auto g = gd::LoadSafetensors(paths, experiment, file);
  if (!g) return std::unexpected(g.error());
  auto t = g->find(tensor);
  if (!t) return std::unexpected(t.error());
  auto values = (*t)->AsFloats();
  if (!values || (*t)->shape.size() != 2) return std::unexpected("not F32 [rows, width]");
  return Rows{.rows = (*t)->shape[0], .width = (*t)->shape[1], .values = std::move(*values)};
}

// Gemma 4's gemma4v towers (slice P3a-3): each archived mmproj imported by
// the clip mapping (a dynamic geometry: each image its own grid of 48-pixel
// cells), its stored stage run alone as above. The gate (v2, P3a-3b,
// bounds-gemma4-26-v2.json, bounds-gemma4-31-v2.json, bounds_gemma4_v2.py):
// HF transformers' Gemma4VisionModel in F32 (vision_hf_gemma4_golden.py) on
// the release's weights (the unsloth mmproj's) or the QAT release's (the QAT
// and Google mmprojs'), fed the same fitted pixels as the tower here (the
// golden's: the tower's rows move with a pixel's last bit on the largest
// images, so the input is held fixed), within that truth's own precision
// spread on each image (its BF16 forward against its F32 one). The fit
// itself is checked exactly (chat::FitSizeOf, the golden's fitted size).
// Serving's own decode path (P3a-3c: libjpeg-turbo for a JPEG, as Pillow
// decodes it) is held to the same bounds: its fitted pixels equal the
// truth's byte for byte, and its rows are within the truth's spread. A
// reduced-scale JPEG decode (chat::ImageDecodeOptions) is measured under
// the same bounds and its verdict printed (pre-registered:
// prereg-p3a3c-reduced-decode.json; it decides the option's default).
// Printed beside: serving's rows against llama.cpp mtmd's (diagnostic:
// mtmd decodes with stb_image and runs GELU-quick where the checkpoint
// states GELU-tanh).
// A diagnostic copy of the release tower with GELU-quick is held to
// transformers with quick_gelu under the same per-image bound.
std::expected<llmp::chat::RgbImage, std::string> StandingPixels(std::string_view experiment,
                                                                std::string_view file,
                                                                std::string_view tensor) {
  auto paths = gd::DefaultPaths();
  const fs::path committed = paths.experiments / experiment / "golden" / "provenance.json";
  paths.experiments = fs::path(llmp::test_support::StandingModelsDir()) / "references" / "m35-p3a3";
  const fs::path standing = paths.experiments / experiment / "golden" / "provenance.json";
  const std::string want = ReadText(committed), have = ReadText(standing);
  if (want.empty() || want != have)
    return std::unexpected(
        std::format("{} is not the committed {}", standing.string(), committed.string()));
  auto g = gd::LoadSafetensors(paths, experiment, file);
  if (!g) return std::unexpected(g.error());
  auto t = g->find(tensor);
  if (!t) return std::unexpected(t.error());
  const auto& shape = (*t)->shape;
  if ((*t)->dtype != gd::DType::kU8 || shape.size() != 3 || shape[2] != 3 ||
      (*t)->bytes.size() != shape[0] * shape[1] * 3)
    return std::unexpected("not U8 [height, width, 3]");
  llmp::chat::RgbImage image{.width = static_cast<std::uint32_t>(shape[1]),
                             .height = static_cast<std::uint32_t>(shape[0])};
  image.rgb.resize((*t)->bytes.size());
  std::memcpy(image.rgb.data(), (*t)->bytes.data(), image.rgb.size());
  return image;
}
struct Gemma4Tower {
  std::string artifact;          // the published v1 name (v1-ids.json)
  std::string experiment, file;  // mtmd's golden of this file (diagnostic)
  std::string bounds;            // v2: the truth and its per-image bounds
  std::string truth = "hf";      // its block: "hf" (the release), "hf_qat"
  std::string quick_bounds;      // v1's file, naming transformers' quick_gelu golden ("": none)
};

class VisionEncoderGpuGemma4 : public ::testing::TestWithParam<Gemma4Tower> {
 protected:
  void SetUp() override {
    const auto id = llmp::test_support::V1IdNamed(GetParam().artifact);
    if (!id)
      GTEST_FAIL() << "no published v1 " << GetParam().artifact << " in "
                   << llmp::test_support::V1IdsPath();
    LLMP_SKIP_UNLESS_PUBLISHED(*id);
    const fs::path published = llmp::test_support::V1Store();
    std::error_code error;
    ASSERT_TRUE(fs::is_directory(published / *id, error)) << published / *id;
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    std::string name = (root / "vision-encoder4-XXXXXX").string();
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
    fs::create_directory_symlink(published / *id, store_ / *id, error);
    ASSERT_FALSE(error) << error.message();
    auto vision = rt::OpenInstalled(store_, *id);
    ASSERT_TRUE(vision) << vision.error();
    auto stored = sp::StoredSpec(*vision);
    ASSERT_TRUE(stored) << stored.error();
    ASSERT_EQ(stored->stages.size(), 1U);
    stage_ = stored->stages.front();
    sp::ModelSpec spec{.pipeline = sp::PipelineKind::kVideo, .stages = {stage_}};
    spec.stages.front().artifact = 0;
    sp::Canonicalize(spec);
    ASSERT_TRUE(sp::Validate(spec)) << sp::Validate(spec).error();
    alone_ = spec;
    llmp::test::CompositionPlan composition;
    composition.architecture = "VisionEncoderFixture";
    composition.components = {{"vision", *id, vision->model().architecture}};
    composition.spec = sp::ToJson(spec);
    const auto composed =
        llmp::test::Publish(store_, llmp::test::Render(composition)).filename().string();
    cfg::ModelEntry entry;
    entry.name = "vision";
    entry.composition = composed;
    // The diagnostic copy: the same tower with its MLP's GELU-quick
    // (llama.cpp's gemma4v ffn_op, which differs from the checkpoint's
    // GELU-tanh), to check the rest of the graph against mtmd strictly.
    sp::ModelSpec quick = spec;
    std::size_t switched = 0;
    for (auto& layer : quick.stages.front().layers)
      for (auto& c : layer.components)
        if (c.kind == "glu.spatial")
          for (auto& param : c.params)
            if (param.name == "activation") {
              param.value = std::string("gelu_quick");
              ++switched;
            }
    ASSERT_EQ(switched, 27U);
    composition.spec = sp::ToJson(quick);
    composition.architecture = "VisionEncoderQuickFixture";
    const auto quick_composed =
        llmp::test::Publish(store_, llmp::test::Render(composition)).filename().string();
    cfg::ModelEntry quick_entry;
    quick_entry.name = "vision-quick";
    quick_entry.composition = quick_composed;
    config_.models = {entry, quick_entry};
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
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
  sp::Stage stage_;
  sp::ModelSpec alone_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
};

TEST_P(VisionEncoderGpuGemma4, TowerMatchesTransformersRows) {
  const fs::path experiment = gd::DefaultPaths().experiments / kExperiment;
  const auto load = [&](const std::string& name) {
    const fs::path path = experiment / name;
    const std::string text = ReadText(path);
    EXPECT_FALSE(text.empty()) << path;
    std::printf("bounds %s sha256 %s\n", path.c_str(),
                llmp::base::ToHex(llmp::base::Sha256().Update(text).Finish()).c_str());
    return json::Parse(text);
  };
  auto bounds = load(GetParam().bounds);
  ASSERT_TRUE(bounds.has_value());
  ASSERT_TRUE(load("prereg-p3a3c-reduced-decode.json").has_value());
  ASSERT_EQ(bounds->root().find("format")->string(), "llmp-p3a3-bounds/2");
  const auto truth = *bounds->root().find(GetParam().truth);
  const auto per_image = *truth.find("images");
  const std::string truth_experiment(truth.find("experiment")->string());
  const std::string truth_file(truth.find("file")->string());

  auto spec = rt::VisionInputOf(stage_);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  ASSERT_EQ(spec->align, 48U);
  const std::vector<std::pair<std::string, std::string>> cases{
      {"photo.jpg", "photo"},   {"tall.png", "tall"},   {"wide.png", "wide"},
      {"shapes.png", "shapes"}, {"small.png", "small"}, {"screen1.png", "screen1"},
      {"large.jpg", "large"}};
  // Each image twice: the truth's fitted pixels (the gate's input) and
  // serving's own decode and fit (printed).
  std::vector<rt::PipelineInput> fed(cases.size()), served(cases.size()), reduced(cases.size());
  std::vector<std::uint32_t> denominators(cases.size(), 1);
  std::vector<llmp::chat::FittedSize> sizes, sources;
  const auto input_of = [](const llmp::chat::RgbImage& image) {
    rt::PipelineInput in;
    const auto planes = llmp::chat::PlanarUnit(image);
    const auto raw = std::as_bytes(std::span(planes));
    in.input.assign(raw.begin(), raw.end());
    in.input_rows = image.width * image.height;
    in.input_shape = llmp::components::SpatialShape{image.width, image.height, 3, 1};
    return in;
  };
  for (std::size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(cases[i].first);
    const std::string bytes = ReadText(experiment / "inputs" / cases[i].first);
    auto decoded = llmp::chat::DecodeImage(
        std::span(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()),
        {.max_bytes = 64ULL << 20U, .max_pixels = 1ULL << 26U, .max_decode_bytes = 4ULL << 30U});
    ASSERT_TRUE(decoded.has_value()) << decoded.error();
    auto size = llmp::chat::FitSizeOf(decoded->width, decoded->height, *spec);
    ASSERT_TRUE(size.has_value()) << size.error();
    sizes.push_back(*size);
    sources.push_back({decoded->width, decoded->height});
    auto pixels = StandingPixels(truth_experiment, truth_file, "pixels." + cases[i].second);
    ASSERT_TRUE(pixels.has_value()) << pixels.error();
    EXPECT_EQ(pixels->width, size->width) << "the fit differs from the truth's";
    EXPECT_EQ(pixels->height, size->height) << "the fit differs from the truth's";
    fed[i] = input_of(*pixels);
    auto fitted = llmp::chat::FitImage(*decoded, *spec);
    ASSERT_TRUE(fitted.has_value()) << fitted.error();
    std::uint64_t differ = 0;
    std::uint8_t worst = 0;
    for (std::size_t b = 0; b < std::min(fitted->rgb.size(), pixels->rgb.size()); ++b) {
      const auto d = static_cast<std::uint8_t>(std::abs(int{fitted->rgb[b]} - int{pixels->rgb[b]}));
      differ += d != 0;
      worst = std::max(worst, d);
    }
    std::printf("%s: serving's fitted bytes differ from the truth's in %llu of %zu (worst %u)\n",
                cases[i].first.c_str(), static_cast<unsigned long long>(differ), pixels->rgb.size(),
                unsigned{worst});
    // Serving decodes as the truth's Pillow does: the same pixels.
    EXPECT_EQ(differ, 0U) << "serving's decode and fit differ from the truth's pixels";
    served[i] = input_of(*fitted);
    // The reduced-scale decode, fitted from the source's size.
    auto plan = llmp::chat::PlanFit(decoded->width, decoded->height, *spec);
    ASSERT_TRUE(plan.has_value()) << plan.error();
    const llmp::chat::ImageDecodeOptions options{.least_width = plan->resized.width,
                                                 .least_height = plan->resized.height};
    auto small = llmp::chat::DecodeImage(
        std::span(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()),
        {.max_bytes = 64ULL << 20U, .max_pixels = 1ULL << 26U, .max_decode_bytes = 4ULL << 30U},
        options);
    ASSERT_TRUE(small.has_value()) << small.error();
    if (small->width != decoded->width) {
      denominators[i] = decoded->width / small->width;
      auto refit = llmp::chat::FitImage(*small, *spec, decoded->width, decoded->height);
      ASSERT_TRUE(refit.has_value()) << refit.error();
      ASSERT_EQ(refit->width, size->width);
      ASSERT_EQ(refit->height, size->height);
      reduced[i] = input_of(*refit);
    }
  }

  server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
  const auto started = server_->Start(true);
  ASSERT_TRUE(started) << started.error() << "\n" << Log();
  auto* pipeline = dynamic_cast<rt::EnginePipeline*>(server_->Find("vision"));
  ASSERT_NE(pipeline, nullptr);
  rt::SwapParts in;
  auto active = server_->Activate(*pipeline, in);
  ASSERT_TRUE(active) << active.error();

  for (std::size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(cases[i].first);
    // One image an invocation, each its own geometry.
    auto ran = pipeline->Run(std::span(fed).subspan(i, 1));
    ASSERT_TRUE(ran) << ran.error() << "\n" << Log();
    ASSERT_EQ(ran->size(), 1U);
    const auto& out = (*ran)[0];
    auto theirs = StandingRows(truth_experiment, truth_file, "embd." + cases[i].second);
    ASSERT_TRUE(theirs.has_value()) << theirs.error();
    ASSERT_EQ(out.shape, (llmp::components::SpatialShape{sizes[i].width / 48, sizes[i].height / 48,
                                                         theirs->width, 1}));
    ASSERT_EQ(out.values.size(), theirs->rows * theirs->width);
    // The serving adapter's rows an image agree (EncoderRowsOf).
    auto contract =
        rt::VisionContractOf(stage_, "fixture", 1120, static_cast<std::uint32_t>(theirs->width));
    ASSERT_TRUE(contract) << contract.error();
    contract->stage = std::make_shared<const sp::ModelSpec>(alone_);
    auto rows = rt::EncoderRowsOf(*contract, sources[i].width, sources[i].height);
    ASSERT_TRUE(rows) << rows.error();
    EXPECT_EQ(*rows, theirs->rows);
    const auto against = Compare(out.values, *theirs);
    if (DumpDir() != nullptr) {
      std::vector<float> dumped(out.values.size());
      for (std::uint64_t r = 0; r < theirs->rows; ++r)
        for (std::uint64_t c = 0; c < theirs->width; ++c)
          dumped[r * theirs->width + c] = out.values[r + theirs->rows * c];
      DumpFloats(std::format("{}.embd.{}.f32", GetParam().artifact, i), dumped);
    }
    const auto image = *per_image.find(cases[i].second);
    const double bound_rms = *image.find("max_rel_rms")->float64();
    const double bound_cos = *image.find("min_row_cosine")->float64();
    std::printf(
        "%s %s (%u x %u, %llu rows) vs transformers F32: max_abs %.6g rel_rms %.6g "
        "min_row_cosine %.9f (bounds %.6g, %.6g)\n",
        GetParam().artifact.c_str(), cases[i].first.c_str(), sizes[i].width, sizes[i].height,
        static_cast<unsigned long long>(theirs->rows), against.max_abs, against.rel_rms,
        against.min_cosine, bound_rms, bound_cos);
    EXPECT_LE(against.rel_rms, bound_rms) << "against transformers";
    EXPECT_GE(against.min_cosine, bound_cos) << "against transformers";
    // Printed: serving's own decode and fit through the tower, against the
    // truth and against mtmd (its decoder's pixels, GELU-quick).
    auto own = pipeline->Run(std::span(served).subspan(i, 1));
    ASSERT_TRUE(own) << own.error();
    const auto decoders = Compare((*own)[0].values, *theirs);
    auto mtmd = StandingRows(GetParam().experiment, GetParam().file, "embd." + cases[i].second);
    ASSERT_TRUE(mtmd.has_value()) << mtmd.error();
    const auto with_mtmd = Compare((*own)[0].values, *mtmd);
    std::printf(
        "  serving's decode: vs transformers rel_rms %.6g min_row_cosine %.6f; vs mtmd rel_rms "
        "%.6g min_row_cosine %.6f\n",
        decoders.rel_rms, decoders.min_cosine, with_mtmd.rel_rms, with_mtmd.min_cosine);
    EXPECT_LE(decoders.rel_rms, bound_rms) << "serving's decode against transformers";
    EXPECT_GE(decoders.min_cosine, bound_cos) << "serving's decode against transformers";
    if (denominators[i] != 1) {
      auto scaled = pipeline->Run(std::span(reduced).subspan(i, 1));
      ASSERT_TRUE(scaled) << scaled.error();
      const auto r = Compare((*scaled)[0].values, *theirs);
      const bool within = r.rel_rms <= bound_rms && r.min_cosine >= bound_cos;
      std::printf(
          "  reduced decode 1/%u: vs transformers rel_rms %.6g min_row_cosine %.6f: %s the "
          "bound\n",
          denominators[i], r.rel_rms, r.min_cosine, within ? "within" : "OUTSIDE");
    }
  }

  // The diagnostic tower (GELU-quick, llama.cpp's activation) against
  // transformers with quick_gelu (the same fitted pixels), under the same
  // per-image bound.
  if (GetParam().quick_bounds.empty()) return;
  auto quick_bounds = load(GetParam().quick_bounds);
  ASSERT_TRUE(quick_bounds.has_value());
  const auto hf_quick = *quick_bounds->root().find("hf_quick");
  const std::string quick_experiment(hf_quick.find("experiment")->string());
  const std::string quick_file(hf_quick.find("file")->string());
  auto* quick = dynamic_cast<rt::EnginePipeline*>(server_->Find("vision-quick"));
  ASSERT_NE(quick, nullptr);
  rt::SwapParts to_quick;
  active = server_->Activate(*quick, to_quick);
  ASSERT_TRUE(active) << active.error();
  for (std::size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(cases[i].first);
    auto ran = quick->Run(std::span(fed).subspan(i, 1));
    ASSERT_TRUE(ran) << ran.error() << "\n" << Log();
    auto theirs = StandingRows(quick_experiment, quick_file, "embd." + cases[i].second);
    ASSERT_TRUE(theirs.has_value()) << theirs.error();
    const auto against = Compare((*ran)[0].values, *theirs);
    const auto image = *per_image.find(cases[i].second);
    std::printf("%s %s GELU-quick vs transformers quick_gelu: rel_rms %.6g min_row_cosine %.9f\n",
                GetParam().artifact.c_str(), cases[i].first.c_str(), against.rel_rms,
                against.min_cosine);
    EXPECT_LE(against.rel_rms, *image.find("max_rel_rms")->float64()) << "GELU-quick";
    EXPECT_GE(against.min_cosine, *image.find("min_row_cosine")->float64()) << "GELU-quick";
  }
}

INSTANTIATE_TEST_SUITE_P(
    Archived, VisionEncoderGpuGemma4,
    ::testing::Values(
        Gemma4Tower{"gemma26-vision", "m35-p3a3-gemma4-26-encoder", "gemma4-26_encoder.safetensors",
                    "bounds-gemma4-26-v2.json", "hf", "bounds-gemma4-26.json"},
        Gemma4Tower{"gemma26-vision-qat", "m35-p3a3-gemma4-26-qat-encoder",
                    "gemma4-26-qat_encoder.safetensors", "bounds-gemma4-26-v2.json", "hf_qat", ""},
        Gemma4Tower{"gemma26-vision-google", "m35-p3a3-gemma4-26-google-encoder",
                    "gemma4-26-google_encoder.safetensors", "bounds-gemma4-26-v2.json", "hf_qat",
                    ""},
        Gemma4Tower{"gemma31-vision", "m35-p3a3-gemma4-31-encoder", "gemma4-31_encoder.safetensors",
                    "bounds-gemma4-31-v2.json", "hf", "bounds-gemma4-31.json"},
        Gemma4Tower{"gemma31-vision-qat", "m35-p3a3-gemma4-31-qat-encoder",
                    "gemma4-31-qat_encoder.safetensors", "bounds-gemma4-31-v2.json", "hf_qat", ""},
        Gemma4Tower{"gemma31-vision-google", "m35-p3a3-gemma4-31-google-encoder",
                    "gemma4-31-google_encoder.safetensors", "bounds-gemma4-31-v2.json", "hf_qat",
                    ""}),
    [](const auto& info) {
      std::string name = info.param.artifact;
      std::ranges::replace(name, '-', '_');
      return name;
    });

// ------------------------------------------------------------ the logits

struct LogitsGolden {
  std::vector<std::int32_t> ids;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> images;  // first, rows
  struct Row {
    std::uint32_t position = 0;
    std::int32_t target = 0;
    double target_logprob = 0;
    std::vector<std::int32_t> top_ids;
    std::vector<double> top_logprob;
  };
  std::vector<Row> rows;
};

std::expected<LogitsGolden, std::string> LoadLogits() {
  auto g = gd::LoadSafetensors("m35-p3a-gemma3-logits-v2", "gemma3_logits.safetensors");
  if (!g) return std::unexpected(g.error());
  const auto get = [&](std::string_view name) -> std::expected<std::vector<double>, std::string> {
    auto t = g->find(name);
    if (!t) return std::unexpected(t.error());
    return (*t)->AsDoubles();
  };
  auto ids = get("ids"), images = get("images"), positions = get("positions"),
       target = get("target"), target_logprob = get("target_logprob"), top_ids = get("top_ids"),
       top_logprob = get("top_logprob");
  if (!ids || !images || !positions || !target || !target_logprob || !top_ids || !top_logprob)
    return std::unexpected("the logits golden lacks a tensor");
  LogitsGolden out;
  for (const double v : *ids) out.ids.push_back(static_cast<std::int32_t>(v));
  for (std::size_t i = 0; i + 1 < images->size(); i += 2)
    out.images.emplace_back(static_cast<std::uint32_t>((*images)[i]),
                            static_cast<std::uint32_t>((*images)[i + 1]));
  const std::size_t k = top_ids->size() / positions->size();
  for (std::size_t i = 0; i < positions->size(); ++i) {
    LogitsGolden::Row row{.position = static_cast<std::uint32_t>((*positions)[i]),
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

// Each scored row's native float64 log-softmax against the golden's.
Scored Score(const LogitsGolden& g, const std::vector<std::vector<float>>& logits,
             double near_tie) {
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
    double worst = 0;
    for (std::size_t j = 0; j < want.top_ids.size(); ++j) {
      const double d = std::abs(lp(want.top_ids[j]) - want.top_logprob[j]);
      if (!std::isfinite(d)) {
        worst = std::nan("");
        break;
      }
      worst = std::max(worst, d);
    }
    topk.push_back(worst);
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

TEST_F(VisionEncoderGpu, Gemma3ImagePromptScoresMatchMtmd) {
  const fs::path experiment = gd::DefaultPaths().experiments / kExperiment;
  const fs::path bounds_path = experiment / "bounds-gemma3-v2.json";
  const std::string bounds_text = ReadText(bounds_path);
  ASSERT_FALSE(bounds_text.empty()) << bounds_path;
  std::printf("bounds %s sha256 %s\n", bounds_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(bounds_text).Finish()).c_str());
  auto bounds = json::Parse(bounds_text);
  ASSERT_TRUE(bounds.has_value());
  const auto lb = *bounds->root().find("logits");
  const auto num = [&](std::string_view key) { return *lb.find(key)->float64(); };
  const double near_tie = num("near_tie");

  auto golden = LoadLogits();
  ASSERT_TRUE(golden.has_value()) << golden.error();
  ASSERT_EQ(golden->images.size(), 2U);
  auto spec = rt::VisionInputOf(stage_);
  ASSERT_TRUE(spec.has_value()) << spec.error();

  server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
  const auto started = server_->Start(true);
  ASSERT_TRUE(started) << started.error() << "\n" << Log();
  auto* pipeline = dynamic_cast<rt::EnginePipeline*>(server_->Find("vision"));
  auto* llm = dynamic_cast<rt::Llm*>(server_->Find("gemma3"));
  ASSERT_NE(pipeline, nullptr);
  ASSERT_NE(llm, nullptr);

  // The tower's rows of the prompt's two images (one batch), [rows, width].
  const std::array<std::string, 2> files{"shapes.png", "photo.jpg"};
  std::vector<rt::PipelineInput> inputs(files.size());
  std::vector<llmp::base::Sha256Digest> digests;
  for (std::size_t i = 0; i < files.size(); ++i) {
    const std::string bytes = ReadText(experiment / "inputs" / files[i]);
    digests.push_back(llmp::base::Sha256().Update(bytes).Finish());
    auto decoded = llmp::chat::DecodeImage(
        std::span(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()),
        {.max_bytes = 64ULL << 20U, .max_pixels = 1ULL << 26U, .max_decode_bytes = 4ULL << 30U});
    ASSERT_TRUE(decoded.has_value()) << decoded.error();
    auto planes = llmp::chat::PreprocessImage(*decoded, *spec);
    ASSERT_TRUE(planes.has_value()) << planes.error();
    const auto raw = std::as_bytes(std::span(*planes));
    inputs[i].input.assign(raw.begin(), raw.end());
    inputs[i].input_rows = spec->width * spec->height;
  }
  rt::SwapParts to_vision;
  auto active = server_->Activate(*pipeline, to_vision);
  ASSERT_TRUE(active) << active.error();
  auto encoded = pipeline->Run(inputs);
  ASSERT_TRUE(encoded) << encoded.error() << "\n" << Log();
  std::vector<std::vector<float>> rows(files.size());
  for (std::size_t i = 0; i < files.size(); ++i) {
    const auto& out = (*encoded)[i];
    const std::uint64_t n = out.shape.width * out.shape.height, width = out.shape.channels;
    ASSERT_EQ(n, golden->images[i].second);
    rows[i].resize(n * width);
    for (std::uint64_t r = 0; r < n; ++r)
      for (std::uint64_t c = 0; c < width; ++c) rows[i][r * width + c] = out.values[r + n * c];
  }

  rt::SwapParts to_llm;
  active = server_->Activate(*llm, to_llm);
  ASSERT_TRUE(active) << active.error();
  auto branch = llm->branch(0);
  ASSERT_TRUE(branch) << branch.error();
  const std::array branches{*branch};
  // Teacher forced through the runtime's own entry: each scored position's
  // prompt is the one before it (its prefix reused from the last, keyed by
  // the media), its last row's logits scoring it.
  const auto run = [&](bool inject) -> std::vector<std::vector<float>> {
    std::vector<std::vector<float>> out(golden->rows.size());
    EXPECT_TRUE(server_->SelectRequestBranches(*llm, branches));
    EXPECT_TRUE((*branch)->Clear());
    for (std::size_t i = 0; i < golden->rows.size(); ++i) {
      const std::uint32_t p = golden->rows[i].position;
      const auto prompt = std::span(golden->ids).first(p);
      std::vector<rt::Llm::PromptMedia> media;
      bool cut = false;
      for (std::size_t m = 0; m < golden->images.size(); ++m) {
        const auto [first, count] = golden->images[m];
        if (first >= p) continue;
        if (first + count > p) cut = true;
        media.push_back({.first = first,
                         .rows = count,
                         .values = rows[m],
                         .digest = digests[m],
                         .bidirectional = true});
      }
      if (cut) continue;
      std::unique_ptr<rt::Llm::PromptSession> session;
      if (inject && !media.empty()) {
        auto begun = (*branch)->BeginMediaPrompt(prompt, media);
        EXPECT_TRUE(begun) << (begun ? "" : begun.error());
        if (!begun) break;
        session = std::move(*begun);
      } else {
        auto begun = (*branch)->BeginPrompt(prompt);
        EXPECT_TRUE(begun) << (begun ? "" : begun.error());
        if (!begun) break;
        session = std::move(*begun);
      }
      while (!session->done()) {
        auto advanced = session->Advance();
        EXPECT_TRUE(advanced) << (advanced ? "" : advanced.error());
        if (!advanced) break;
      }
      out[i] = session->last();
      EXPECT_TRUE(session->Finish());
    }
    EXPECT_TRUE(server_->EndRequestBranches(*llm));
    return out;
  };
  const auto native = run(true);
  if (DumpDir() != nullptr) {
    std::ofstream out(fs::path(DumpDir()) / "rows.jsonl");
    for (std::size_t i = 0; i < golden->rows.size(); ++i) {
      const auto& row = native[i];
      if (row.empty()) continue;
      double top = -INFINITY;
      for (const float l : row) top = std::max(top, double{l});
      double total = 0;
      for (const float l : row) total += std::exp(double{l} - top);
      const double shift = top + std::log(total);
      std::vector<std::int32_t> order(row.size());
      for (std::size_t v = 0; v < order.size(); ++v) order[v] = static_cast<std::int32_t>(v);
      std::partial_sort(order.begin(), order.begin() + 32, order.end(), [&](auto a, auto b) {
        return row[static_cast<std::size_t>(a)] > row[static_cast<std::size_t>(b)] ||
               (row[static_cast<std::size_t>(a)] == row[static_cast<std::size_t>(b)] && a < b);
      });
      const auto& want = golden->rows[i];
      out << std::format("{{\"position\":{},\"target\":{},\"target_logprob\":{:.17g},\"top\":[",
                         want.position, want.target,
                         double{row[static_cast<std::size_t>(want.target)]} - shift);
      for (std::size_t t = 0; t < 32; ++t)
        out << std::format("{}[{},{:.17g}]", t ? "," : "", order[t],
                           double{row[static_cast<std::size_t>(order[t])]} - shift);
      out << "]}\n";
    }
  }
  const auto scored = Score(*golden, native, near_tie);
  std::printf(
      "injected: %u rows, agree %u, near ties %u, hard %u; |nll| mean %.6g p99 %.6g; top-32 mean "
      "%.6g p99 %.6g\n",
      scored.rows, scored.agree, scored.ties, scored.hard, scored.mean_nll, scored.p99_nll,
      scored.mean_topk, scored.p99_topk);
  EXPECT_EQ(scored.rows, golden->rows.size());
  EXPECT_LE(scored.mean_nll, num("mean_abs_nll_diff"));
  EXPECT_LE(scored.p99_nll, num("p99_abs_nll_diff"));
  EXPECT_LE(scored.mean_topk, num("mean_topk_diff"));
  EXPECT_LE(scored.p99_topk, num("p99_topk_diff"));
  EXPECT_LE(scored.hard, static_cast<std::uint32_t>(num("max_hard_mismatches")));
  // The control: the placeholders' own token rows in place of the tower's.
  const auto control = Score(*golden, run(false), near_tie);
  std::printf("control (no rows): |nll| mean %.6g p99 %.6g, hard %u\n", control.mean_nll,
              control.p99_nll, control.hard);
  EXPECT_GT(control.mean_nll, num("mean_abs_nll_diff"));
}

}  // namespace
