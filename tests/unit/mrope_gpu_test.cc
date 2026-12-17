// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Multi-section rotary positions (M-RoPE) on a served Qwen3.5-family model
// (slice P3b-1a): Qwen3.8-27B Q4_K_M, whose full-attention layers rotate by
// llama.cpp's interleaved multi-section rule (attention.dense
// rope_sections), set up for injected rows (the diagnostic: no tower
// here), takes llama.cpp mtmd's own encoder rows for the two images of
// mtmd's chat prompt (tools/reference/qwen_mrope_golden.sh) through the
// runtime's entry, Llm::Branch::BeginMediaPrompt, each image placed by its
// merged grid (PromptMedia::grid_w, grid_h; the branch's rotary map). The
// rows after the images are teacher-forced through decode steps, so each
// decode step's positions carry the images' shift; they are scored against
// mtmd's teacher-forced scores of the same prompt under bounds registered
// from mtmd's own spread before the first native run
// (docs/experiments/m35-p3b1-mrope/bounds.json; this test prints its
// SHA-256):
//
// - prompt chunks of the model's default and of 64 rows (the images split
//   across chunks), alone and joined with a decoding text peer (whose map
//   is empty) in one wave; a joined arm answers the same at one composition;
// - controls: the placeholder's token rows in place of the injected rows
//   must exceed the solo mean bound; transposed grids are reported;
// - the placement gate (prereg-placement.json): each placed arm's top-32
//   mean within its threshold, the cell-positions controls (the branch's
//   map dropped, LlmTestAccess::DropRotary) and flat grids beyond it;
// - a media span without a grid is refused (the model rotates by grids).
//
// The artifact: LLMP_TEST_MROPE_STORE and LLMP_TEST_MROPE_ARTIFACT when
// set (another store), else the published v1 qwen38-27b-q4_k_m (re-imported
// with rope_sections in this slice).

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "llm_test_access.h"
#include "runtime/serving.h"
#include "support/golden.h"
#include "v1_frozen.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace gd = llmp::test_support::golden;
namespace json = llmp::base::json;

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
constexpr std::uint64_t kExecutionCap = 60ULL << 30U;
constexpr std::string_view kExperiment = "m35-p3b1-mrope";
// The prompt's rows taken as a prompt: through the second image and this
// many text rows after it; the rest are teacher-forced decode steps.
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

// ------------------------------------------------------------ the golden

struct Golden {
  std::vector<std::int32_t> ids;
  struct Image {
    std::uint32_t first = 0, rows = 0, nx = 0, ny = 0;
    std::vector<float> values;  // F32 [rows, width]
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

std::expected<Golden, std::string> Load() {
  auto logits = gd::LoadSafetensors(kExperiment, "qwen38_logits.safetensors");
  if (!logits) return std::unexpected(logits.error());
  auto encoder = gd::LoadSafetensors("m35-p3b1-mrope-encoder", "qwen38_encoder.safetensors");
  if (!encoder) return std::unexpected(encoder.error());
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
  // Each image's chunk and grid from the run's settings (the chunk layout
  // llamacpp_mtmd_mrope checked against the raster rule).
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
    out.images.push_back(
        {.first = u("first"), .rows = u("rows"), .nx = u("nx"), .ny = u("ny"), .values = {}});
  }
  constexpr std::array<std::string_view, 2> kNames{"embd.shapes", "embd.photo"};
  if (out.images.size() != kNames.size()) return std::unexpected("not the golden's two images");
  for (std::size_t i = 0; i < kNames.size(); ++i) {
    auto t = encoder->find(kNames[i]);
    if (!t) return std::unexpected(t.error());
    auto values = (*t)->AsFloats();
    if (!values || (*t)->shape.size() != 2 || (*t)->shape[0] != out.images[i].rows)
      return std::unexpected("an image's encoder rows are not [rows, width]");
    out.images[i].values = std::move(*values);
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

// slice I3's comparison (tools/reference/gemma3_mtmd_golden.py compare).
Scored Score(const Golden& g, const std::vector<std::vector<float>>& logits, double near_tie) {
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

// ------------------------------------------------------------ the fixture

class MropeGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* store = std::getenv("LLMP_TEST_MROPE_STORE");  // NOLINT(concurrency-mt-unsafe)
    const char* artifact =
        std::getenv("LLMP_TEST_MROPE_ARTIFACT");  // NOLINT(concurrency-mt-unsafe)
    fs::path published;
    if (store != nullptr && artifact != nullptr) {
      published = store;
      artifact_ = artifact;
    } else {
      const auto id = llmp::test_support::V1IdNamed("qwen38-27b-q4_k_m");
      if (!id) GTEST_FAIL() << "no published v1 qwen38-27b-q4_k_m";
      LLMP_SKIP_UNLESS_PUBLISHED(*id);
      published = llmp::test_support::V1Store();
      artifact_ = *id;
    }
    published_ = published;
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "mrope-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    scratch_ = name;
    const fs::path installed = scratch_ / "store";
    roles_.installed = installed;
    roles_.spill = scratch_ / "spill";
    roles_.state = scratch_ / "state";
    for (const auto& path : {installed, roles_.spill, roles_.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    ASSERT_TRUE(fs::is_directory(published_ / artifact_, error)) << published_ / artifact_;
    fs::create_directory_symlink(published_ / artifact_, installed / artifact_, error);
    ASSERT_FALSE(error) << error.message();
    options_.diagnostic_injected_prompts = true;
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
  }
  void TearDown() override {
    Stop();
    if (!scratch_.empty()) fs::remove_all(scratch_);
  }
  void Stop() {
    if (!server_) return;
    const auto retired = server_->TearDown();
    EXPECT_TRUE(retired) << (retired ? "" : retired.error());
    if (!retired) {
      std::ignore = server_.release();
      return;
    }
    server_.reset();
    llm_ = nullptr;
  }
  // The model served, its prompt chunks `chunk` rows when given.
  void Start(std::optional<std::int64_t> chunk) {
    Stop();
    cfg::ModelEntry entry;
    entry.name = "qwen";
    entry.artifact = artifact_;
    if (chunk) entry.overrides["prefill_chunk"] = *chunk;
    config_.models = {entry};
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    ASSERT_TRUE(started) << started.error() << "\n" << Log();
    llm_ = dynamic_cast<rt::Llm*>(server_->Find("qwen"));
    ASSERT_NE(llm_, nullptr);
    rt::SwapParts in;
    auto active = server_->Activate(*llm_, in);
    ASSERT_TRUE(active) << active.error();
  }
  std::string Log() const {
    std::string text;
    std::rewind(log_.get());
    std::array<char, 4096> buffer{};
    while (const auto n = std::fread(buffer.data(), 1, buffer.size(), log_.get()))
      text.append(buffer.data(), n);
    return text;
  }

  fs::path scratch_, published_;
  std::string artifact_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
  rt::Llm* llm_ = nullptr;
};

TEST_F(MropeGpu, Qwen38ImageRowsAtTheirGridsMatchMtmd) {
  const fs::path experiment = gd::DefaultPaths().experiments / kExperiment;
  const fs::path bounds_path = experiment / "bounds.json";
  const std::string bounds_text = ReadText(bounds_path);
  ASSERT_FALSE(bounds_text.empty()) << bounds_path;
  std::printf("bounds %s sha256 %s\n", bounds_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(bounds_text).Finish()).c_str());
  auto bounds = json::Parse(bounds_text);
  ASSERT_TRUE(bounds.has_value());
  const auto lb = *bounds->root().find("logits");
  const auto num = [&](std::string_view key) { return *lb.find(key)->float64(); };
  auto golden = Load();
  ASSERT_TRUE(golden.has_value()) << golden.error();
  const auto& g = *golden;
  for (const auto& image : g.images) {
    std::printf("image at row %u: %u rows, grid %u x %u\n", image.first, image.rows, image.nx,
                image.ny);
    ASSERT_EQ(std::uint64_t{image.nx} * image.ny, image.rows);
  }
  // The prompt: through the second image and kTextAfter text rows; the
  // golden's scored rows from its last row on are teacher-forced decodes.
  const std::uint32_t start = g.images.back().first + g.images.back().rows + kTextAfter;
  std::size_t tail = 0;
  while (tail < g.rows.size() && g.rows[tail].position <= start) ++tail;
  ASSERT_LT(tail, g.rows.size());
  // Row `start - 1`'s logits (the prompt's head) score position `start`.
  ASSERT_GT(tail, 0U);
  ASSERT_EQ(g.rows[tail - 1].position, start);
  --tail;
  const std::size_t n = g.rows.size() - tail;
  for (std::size_t k = 0; k < n; ++k) ASSERT_EQ(g.rows[tail + k].position, start + k);
  ASSERT_EQ(start + n, g.ids.size());
  const auto prompt = std::span(g.ids).first(start);
  const std::vector<std::int32_t> teacher(g.ids.begin() + start, g.ids.end());
  std::printf("prompt %u rows, %zu rows teacher-forced\n", start, n);

  const auto media_of = [&](int layout) {  // 0 the grid, 1 transposed, 2 flat
    std::vector<rt::Llm::PromptMedia> media;
    for (std::size_t i = 0; i < g.images.size(); ++i) {
      const auto& image = g.images[i];
      rt::Llm::PromptMedia m{.first = image.first,
                             .rows = image.rows,
                             .values = image.values,
                             // The caller's digest covers the rows and the grid (PromptMedia's
                             // contract): a transposed grid is other media.
                             .digest = llmp::base::Sha256()
                                           .Update(std::as_bytes(std::span(image.values)))
                                           .Update(std::format("layout {}", layout))
                                           .Finish(),
                             .bidirectional = false,
                             .device = 0,
                             .device_bytes = 0,
                             .owner = 0,
                             .grid_w = layout == 0   ? image.nx
                                       : layout == 1 ? image.ny
                                                     : image.rows,
                             .grid_h = layout == 0   ? image.ny
                                       : layout == 1 ? image.nx
                                                     : 1U};
      media.push_back(m);
    }
    return media;
  };
  // A decoding text peer's prompt and its fixed continuation.
  std::vector<std::int32_t> peer_tokens(g.ids.begin(), g.ids.begin() + g.images.front().first);
  std::vector<std::int32_t> peer_teacher;
  while (peer_teacher.size() < n + 8)
    peer_teacher.insert(peer_teacher.end(), peer_tokens.begin(), peer_tokens.end());
  peer_teacher.resize(n + 8);

  // One arm: the media prompt, then its rows teacher-forced through decode
  // steps, beside the decoding peer when `joined`; `tokens_only`: the
  // placeholder's token rows in place of the injected rows (the control);
  // `cells`: the grids' map dropped once the prompt opens (every row at its
  // cell in every section, the behaviour before rotary maps; the control).
  const auto arm = [&](bool joined, int layout = 0, bool tokens_only = false,
                       bool cells = false) -> std::vector<std::vector<float>> {
    std::vector<std::vector<float>> scored(g.rows.size());
    auto b0 = llm_->branch(0);
    auto b1 = llm_->branch(1);
    EXPECT_TRUE(b0 && b1);
    if (!b0 || !b1) return scored;
    const std::array branches{*b0, *b1};
    EXPECT_TRUE(server_->SelectRequestBranches(*llm_, branches));
    EXPECT_TRUE((*b0)->Clear());
    EXPECT_TRUE((*b1)->Clear());
    const auto prefill = [&](rt::Llm::Branch& branch, std::span<const std::int32_t> tokens,
                             std::span<const rt::Llm::PromptMedia> media) {
      auto begun =
          // Fresh: each arm prefills its whole prompt (no reuse across arms).
          media.empty() ? branch.BeginPrompt(tokens, 0, true)
                        : branch.BeginMediaPrompt(tokens, media, 0, true);
      EXPECT_TRUE(begun) << (begun ? "" : begun.error());
      if (!begun) return std::vector<float>{};
      if (cells && !media.empty()) rt::LlmTestAccess::DropRotary(branch);
      auto& session = **begun;
      while (!session.done()) {
        auto advanced = session.Advance();
        EXPECT_TRUE(advanced) << (advanced ? "" : advanced.error());
        if (!advanced) break;
      }
      std::vector<float> last = session.last();
      EXPECT_TRUE(session.Finish());
      return last;
    };
    rt::GenerateOptions peer_options;
    peer_options.max_tokens = static_cast<std::uint32_t>(peer_teacher.size());
    peer_options.stop = false;
    peer_options.teacher = peer_teacher;
    rt::Generation peer_out;
    std::unique_ptr<rt::Llm::GenerationSession> peer;
    if (joined) {
      const auto last = prefill(**b1, peer_tokens, {});
      auto began = (*b1)->BeginGeneration(last, peer_options, peer_out);
      EXPECT_TRUE(began) << (began ? "" : began.error());
      if (began) peer = std::move(*began);
      for (int step = 0; peer && step < 4; ++step) {
        const std::array one{peer.get()};
        EXPECT_TRUE(llm_->RunGenerationWave(one));
      }
    }
    const auto media = media_of(layout);
    const auto last =
        prefill(**b0, prompt, tokens_only ? std::span<const rt::Llm::PromptMedia>{} : media);
    rt::GenerateOptions options;
    options.max_tokens = static_cast<std::uint32_t>(n);
    options.stop = false;
    options.keep_logits = true;
    options.teacher = teacher;
    rt::Generation out;
    auto began = (*b0)->BeginGeneration(last, options, out);
    EXPECT_TRUE(began) << (began ? "" : began.error());
    if (began) {
      auto& image = **began;
      while (!image.done()) {
        std::vector<rt::Llm::GenerationSession*> wave{&image};
        if (peer && !peer->done()) wave.push_back(peer.get());
        auto ran = llm_->RunGenerationWave(wave);
        EXPECT_TRUE(ran) << (ran ? "" : ran.error());
        if (!ran) break;
      }
      EXPECT_TRUE(image.Finish());
    }
    if (peer) {
      peer->Cancel();
      EXPECT_TRUE(peer->Finish());
    }
    EXPECT_TRUE(server_->EndRequestBranches(*llm_));
    EXPECT_EQ(out.tokens, teacher);
    EXPECT_EQ(out.logits.size(), n);
    for (std::size_t k = 0; k < std::min(n, out.logits.size()); ++k)
      scored[tail + k] = std::move(out.logits[k]);
    return scored;
  };
  const auto report = [&](std::string_view what, const Scored& s, bool bounded = true) {
    std::printf(
        "qwen38 %.*s: %u rows, agree %u, near ties %u, hard %u; |nll| mean %.6g p99 %.6g; "
        "top-32 mean %.6g p99 %.6g\n",
        static_cast<int>(what.size()), what.data(), s.rows, s.agree, s.ties, s.hard, s.mean_nll,
        s.p99_nll, s.mean_topk, s.p99_topk);
    EXPECT_EQ(s.rows, n) << what;
    if (!bounded) return;
    EXPECT_LE(s.mean_nll, num("mean_abs_nll_diff")) << what;
    EXPECT_LE(s.p99_nll, num("p99_abs_nll_diff")) << what;
    EXPECT_LE(s.mean_topk, num("mean_topk_diff")) << what;
    EXPECT_LE(s.p99_topk, num("p99_topk_diff")) << what;
    EXPECT_LE(s.hard, static_cast<std::uint32_t>(num("max_hard_mismatches"))) << what;
  };
  const double near_tie = num("near_tie");
  // The placement gate (prereg-placement.json, registered after the bounds
  // were seen not to separate placement from sequential positions): the
  // top-32 mean against mtmd within its threshold for every placed arm,
  // beyond it for the cell-positions and flat-grid controls.
  const fs::path placement_path = experiment / "prereg-placement.json";
  const std::string placement_text = ReadText(placement_path);
  ASSERT_FALSE(placement_text.empty()) << placement_path;
  std::printf("placement gate %s sha256 %s\n", placement_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(placement_text).Finish()).c_str());
  auto placement = json::Parse(placement_text);
  ASSERT_TRUE(placement.has_value());
  const double placed_max = *placement->root().find("mean_topk_diff_max")->float64();
  const auto placed = [&](std::string_view what, const Scored& s) {
    report(what, s);
    EXPECT_LE(s.mean_topk, placed_max) << what << ": the placement gate";
  };
  const auto misplaced = [&](std::string_view what, const Scored& s) {
    report(what, s, false);
    EXPECT_GT(s.mean_topk, placed_max) << what << ": the placement gate must fail it";
  };

  // The model's default prompt chunk.
  Start(std::nullopt);
  if (HasFatalFailure()) return;
  {
    // A model rotating by grids refuses a media span without one.
    auto b0 = llm_->branch(0);
    ASSERT_TRUE(b0);
    const std::array branches{*b0};
    ASSERT_TRUE(server_->SelectRequestBranches(*llm_, branches));
    auto media = media_of(0);
    media.back().grid_w = media.back().grid_h = 0;
    auto refused = (*b0)->BeginMediaPrompt(prompt, media);
    ASSERT_FALSE(refused) << "a media span without a grid was taken";
    std::printf("no grid: refused (%s)\n", refused.error().c_str());
    ASSERT_TRUE(server_->EndRequestBranches(*llm_));
  }
  placed("default chunk, decode alone", Score(g, arm(false), near_tie));
  const auto joined = arm(true);
  placed("default chunk, decode joined", Score(g, joined, near_tie));
  EXPECT_EQ(arm(true), joined) << "the joined arm answered two ways at one composition";
  const auto control = Score(g, arm(false, 0, true), near_tie);
  report("control: the placeholder's token rows (must exceed the solo mean bound)", control, false);
  EXPECT_GT(control.mean_nll, num("mean_abs_nll_diff"));
  report("control: transposed grids (reported)", Score(g, arm(false, 1), near_tie), false);
  misplaced("control: flat grids, one row of each image's rows", Score(g, arm(false, 2), near_tie));
  misplaced("control: cell positions (the map dropped)",
            Score(g, arm(false, 0, false, true), near_tie));
  misplaced("control: cell positions, joined", Score(g, arm(true, 0, false, true), near_tie));

  // Prompt chunks of 64 rows: the images split across chunks.
  Start(64);
  if (HasFatalFailure()) return;
  placed("64-row chunks, decode alone", Score(g, arm(false), near_tie));
  placed("64-row chunks, decode joined", Score(g, arm(true), near_tie));
  misplaced("64-row chunks, control: cell positions",
            Score(g, arm(false, 0, false, true), near_tie));
}

}  // namespace
