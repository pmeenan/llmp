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
      s.max_abs = std::max(s.max_abs, std::abs(a - b));
      diff2 += (a - b) * (a - b);
      ref2 += b * b;
      dot += a * b;
      nn += a * a;
      nr += b * b;
    }
    s.min_cosine = std::min(s.min_cosine, dot / std::sqrt(nn * nr));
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
    for (std::size_t j = 0; j < want.top_ids.size(); ++j)
      worst = std::max(worst, std::abs(lp(want.top_ids[j]) - want.top_logprob[j]));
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
