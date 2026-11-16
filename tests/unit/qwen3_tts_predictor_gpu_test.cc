// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Qwen3-TTS code predictor (slice P6a-2d) on the GPU against qwen-tts:
// prereg-talker.json's teacher-forced code gate for codebooks 1..15
// (docs/experiments/m35-p6a-qwen3-tts; its SHA-256 printed first).
//
// The archived 0.6B CustomVoice checkpoint is imported twice: its talker
// (the qwen3_tts mapping) and its code predictor (`--component predictor`,
// the qwen3_tts_predictor typed stage). A speech-kind composition runs the
// talker as its token stage, whose post-final-norm rows of each frame (the
// row upstream hands its predictor as past_hidden) a tap edge exports into
// the predictor's typed stage beside the frame's codes (host port 0). The
// standing truth (tools/reference/qwen3_tts_talker_golden.sh forced) holds
// upstream F32's free-running greedy frames of the four clips, the talker
// rows' IDs, and the F32 and BF16 predictors' logits of codes 1..15 of
// every frame given the frame's earlier codes (teacher forcing, each
// predictor fed its own talker's hidden rows, as here). Each frame's code
// choices must agree with F32's at least as often as BF16's do, or else
// their KL(F32 || ours) be at most BF16's (the prereg's bound), per clip
// over codebooks 1..15. Exact invariant: the same request scores bit for
// bit again.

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
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact_writer.h"
#include "base/json.h"
#include "base/sha256.h"
#include "chat/speech_prompt.h"
#include "cli/import.h"
#include "runtime/engine_pipeline.h"
#include "runtime/serving.h"
#include "spec/spec.h"
#include "spec/stored.h"
#include "support/golden.h"
#include "v1_frozen.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace sp = llmp::spec;
namespace golden = llmp::test_support::golden;

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
constexpr std::uint64_t kExecutionCap = 8ULL << 30U;
constexpr std::string_view kExperiment = "m35-p6a-qwen3-tts";
constexpr std::string_view kTalker =
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5";
constexpr std::uint32_t kGroups = 16;
constexpr std::uint32_t kHeads = kGroups + 1;  // side IDs a talker row
constexpr std::uint32_t kPredicted = kGroups - 1;
constexpr std::uint32_t kVocab = 2048;      // each predictor head
constexpr std::uint32_t kCodecRows = 3072;  // the talker's head
const std::array<std::string, 4> kClips{"tiny", "short", "medium", "long"};

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};
std::string ReadBytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
template <class T>
std::vector<T> ReadArray(const fs::path& path) {
  const std::string bytes = ReadBytes(path);
  std::vector<T> out(bytes.size() / sizeof(T));
  std::memcpy(out.data(), bytes.data(), out.size() * sizeof(T));
  return out;
}
std::string Read(std::FILE* f) {
  std::string text;
  std::rewind(f);
  std::array<char, 4096> buffer{};
  while (const auto n = std::fread(buffer.data(), 1, buffer.size(), f))
    text.append(buffer.data(), n);
  return text;
}
fs::path Experiment() { return golden::DefaultPaths().experiments / kExperiment; }
fs::path Standing() {
  return fs::path(llmp::test_support::StandingModelsDir()) / "references" / "m35-p6a" / "runs" /
         "forced1";
}

struct Clip {
  std::string name;
  std::vector<std::int32_t> rows, tokens, frames;  // [rows, 17], [rows], [frames, 16]
  std::uint32_t count = 0, prompt_rows = 0;
  std::vector<float> f32, bf16;  // [frames, 15, 2048]
  // The talker's code-0 logits on the same forcing, [frames + 1, 3072] (the
  // last row the one that chose EOS).
  std::vector<float> code0_f32, code0_bf16;
};

// The standing truth, checked against the committed provenance.
std::expected<std::vector<Clip>, std::string> LoadClips() {
  const auto prereg = Experiment() / "prereg-talker.json";
  const std::string prereg_text = ReadBytes(prereg);
  if (prereg_text.empty()) return std::unexpected("no " + prereg.string());
  std::printf("prereg %s sha256 %s\n", prereg.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(prereg_text).Finish()).c_str());
  const auto committed = Experiment() / "golden" / "talker-forced" / "provenance.json";
  const std::string want = ReadBytes(committed);
  if (want.empty() || want != ReadBytes(Standing() / "provenance.json"))
    return std::unexpected(std::format("{} is not the committed {}",
                                       (Standing() / "provenance.json").string(),
                                       committed.string()));
  auto provenance = llmp::base::json::Parse(want);
  if (!provenance) return std::unexpected("the truth's provenance does not parse");
  const auto outputs = provenance->root().find("outputs");
  if (!outputs) return std::unexpected("the provenance lists no outputs");
  const auto checked = [&](const std::string& file) -> std::expected<fs::path, std::string> {
    const auto output = outputs->find(file);
    const fs::path path = Standing() / file;
    if (!output || llmp::base::ToHex(llmp::base::Sha256().Update(ReadBytes(path)).Finish()) !=
                       output->find("sha256")->string())
      return std::unexpected(file + " is not the provenance's");
    return path;
  };
  std::vector<Clip> out;
  for (const auto& name : kClips) {
    Clip clip;
    clip.name = name;
    for (const auto& [file, into] :
         std::array<std::pair<std::string, std::vector<std::int32_t>*>, 3>{
             {{name + ".rows.i32", &clip.rows},
              {name + ".tokens.i32", &clip.tokens},
              {name + ".frames.i32", &clip.frames}}}) {
      auto path = checked(file);
      if (!path) return std::unexpected(path.error());
      *into = ReadArray<std::int32_t>(*path);
    }
    clip.count = static_cast<std::uint32_t>(clip.frames.size() / kGroups);
    if (clip.rows.size() != clip.tokens.size() * kHeads || clip.tokens.size() <= clip.count)
      return std::unexpected("the rows of " + name);
    clip.prompt_rows = static_cast<std::uint32_t>(clip.tokens.size()) - clip.count;
    for (const auto& [dtype, into] : std::array<std::pair<std::string, std::vector<float>*>, 2>{
             {{"float32", &clip.f32}, {"bfloat16", &clip.bf16}}}) {
      auto path = checked(std::format("{}.{}.cp.f32", name, dtype));
      if (!path) return std::unexpected(path.error());
      *into = ReadArray<float>(*path);
      if (into->size() != std::size_t{clip.count} * kPredicted * kVocab)
        return std::unexpected("the predictor logits of " + name);
    }
    for (const auto& [dtype, into] : std::array<std::pair<std::string, std::vector<float>*>, 2>{
             {{"float32", &clip.code0_f32}, {"bfloat16", &clip.code0_bf16}}}) {
      auto path = checked(std::format("{}.{}.code0.f32", name, dtype));
      if (!path) return std::unexpected(path.error());
      *into = ReadArray<float>(*path);
      if (into->size() != std::size_t{clip.count + 1} * kCodecRows)
        return std::unexpected("the talker logits of " + name);
    }
    out.push_back(std::move(clip));
  }
  return out;
}

std::size_t Argmax(std::span<const float> x) {
  return static_cast<std::size_t>(std::ranges::max_element(x) - x.begin());
}
// KL(p || q) at temperature 1.
double Kl(std::span<const float> p, std::span<const float> q) {
  const auto lse = [](std::span<const float> x) {
    const double m = *std::ranges::max_element(x);
    double s = 0;
    for (const float v : x) s += std::exp(double{v} - m);
    return m + std::log(s);
  };
  const double lp = lse(p), lq = lse(q);
  double kl = 0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    const double a = double{p[i]} - lp;
    kl += std::exp(a) * (a - (double{q[i]} - lq));
  }
  return kl;
}

std::string ImportOne(const fs::path& store, std::string_view component) {
  const fs::path checkpoint = golden::DefaultPaths().archive / "hf" / std::string(kTalker);
  const std::string source = checkpoint.string(), store_text = store.string();
  std::vector<std::string_view> args{source, "--store", store_text};
  if (!component.empty()) {
    args.emplace_back("--component");
    args.push_back(component);
  }
  std::unique_ptr<std::FILE, CloseFile> out(std::tmpfile()), err(std::tmpfile());
  if (!out || !err) return {};
  const int imported = llmp::cli::Import(args, out.get(), err.get());
  const std::string printed = Read(out.get());
  std::printf("imported %s %s: %s%s", source.c_str(), std::string(component).c_str(),
              printed.c_str(), Read(err.get()).c_str());
  const auto space = printed.find(' ');
  if (imported != 0 || space == std::string::npos) return {};
  return printed.substr(space + 1, 64);
}

class Qwen3TtsPredictorGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    auto clips = LoadClips();
    ASSERT_TRUE(clips) << clips.error();
    clips_ = std::move(*clips);
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "qwen3-tts-predictor-XXXXXX").string();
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
    const std::string talker = ImportOne(store, ""), predictor = ImportOne(store, "predictor");
    ASSERT_FALSE(talker.empty());
    ASSERT_FALSE(predictor.empty());
    auto talker_artifact = rt::OpenInstalled(store, talker);
    ASSERT_TRUE(talker_artifact) << talker_artifact.error();
    auto predictor_artifact = rt::OpenInstalled(store, predictor);
    ASSERT_TRUE(predictor_artifact) << predictor_artifact.error();
    auto talker_spec = sp::StoredSpec(*talker_artifact);
    ASSERT_TRUE(talker_spec) << talker_spec.error();
    auto predictor_spec = sp::StoredSpec(*predictor_artifact);
    ASSERT_TRUE(predictor_spec) << predictor_spec.error();
    ASSERT_EQ(talker_spec->stages.size(), 1U);
    ASSERT_EQ(predictor_spec->stages.size(), 1U);
    // Components in role order: predictor (0), talker (1).
    sp::ModelSpec spec{.pipeline = sp::PipelineKind::kSpeech, .stages = {}};
    auto token = talker_spec->stages.front();
    token.name = "talker";
    token.artifact = 1;
    token.taps.push_back(
        sp::FeatureTap{.name = "hidden", .layer = 0, .point = sp::TapPoint::kPostFinalNorm});
    auto typed = predictor_spec->stages.front();
    typed.name = "predictor";
    typed.artifact = 0;
    typed.reads = {{.stage = "talker", .kind = sp::ReadKind::kTap, .name = "hidden"}};
    spec.stages = {std::move(token), std::move(typed)};
    sp::Canonicalize(spec);
    ASSERT_TRUE(sp::Validate(spec)) << sp::Validate(spec).error();
    llmp::test::CompositionPlan composition;
    composition.architecture = "Qwen3TtsPredictorFixture";
    composition.components = {{"predictor", predictor, predictor_artifact->model().architecture},
                              {"talker", talker, talker_artifact->model().architecture}};
    composition.spec = sp::ToJson(spec);
    const auto composed =
        llmp::test::Publish(store, llmp::test::Render(composition)).filename().string();
    cfg::ModelEntry entry;
    entry.name = "speech";
    entry.composition = composed;
    entry.overrides["context"] = std::int64_t{2048};
    config_.models = {entry};
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    ASSERT_TRUE(started) << (started ? "" : started.error()) << "\n" << Read(log_.get());
    pipeline_ = dynamic_cast<rt::EnginePipeline*>(server_->Find("speech"));
    ASSERT_NE(pipeline_, nullptr);
    ASSERT_EQ(pipeline_->stages().edges.front().kind, sp::PipelineEdgeKind::kTap);
    rt::SwapParts activation;
    const auto active = server_->Activate(*pipeline_, activation);
    ASSERT_TRUE(active) << (active ? "" : active.error()) << "\n" << Read(log_.get());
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

  // Each frame's predicted rows' logits from the talker's rows (the prompt's
  // last row on: frame f's hidden row predicts its code 0) and the frames'
  // codes, as [frames, 15, 2048]: code 0 on port 0, codes 1..15 forced in
  // their sampling rows (port 1), so the stage's choices are upstream's
  // codes (teacher forcing) and each step's logits score them.
  static rt::PipelineInput Input(const Clip& clip) {
    rt::PipelineInput in;
    in.tokens = clip.tokens;
    in.side = clip.rows;
    in.rows = {{.first = clip.prompt_rows - 1, .rows = clip.count}};
    in.typed_ports = {
        llmp::components::SpatialInput{.owner = 0,
                                       .slot = 0,
                                       .shape = {1, clip.count, 1, 1},
                                       .encoding = llmp::format::Encoding::kI32},
        llmp::components::SpatialInput{.owner = 0,
                                       .slot = 1,
                                       .shape = {llmp::execution::kSampleRowWords,
                                                 std::uint64_t{kPredicted} * clip.count, 1, 1},
                                       .encoding = llmp::format::Encoding::kI32}};
    std::vector<std::int32_t> code0(clip.count), rows;
    for (std::uint32_t f = 0; f < clip.count; ++f) code0[f] = clip.frames[std::size_t{f} * kGroups];
    for (std::uint32_t g = 0; g < kPredicted; ++g)
      for (std::uint32_t f = 0; f < clip.count; ++f) {
        const auto row =
            rt::FrameCodeRow({}, f, g + 1, clip.frames[(std::size_t{f} * kGroups) + g + 1]);
        rows.insert(rows.end(), row.begin(), row.end());
      }
    const auto zero = std::as_bytes(std::span(code0));
    const auto sampled = std::as_bytes(std::span(rows));
    in.typed_port_bytes = {std::vector<std::byte>(zero.begin(), zero.end()),
                           std::vector<std::byte>(sampled.begin(), sampled.end())};
    return in;
  }
  std::expected<std::vector<std::vector<float>>, std::string> Score(
      const std::vector<const Clip*>& clips) {
    std::vector<rt::PipelineInput> in;
    for (const Clip* clip : clips) in.push_back(Input(*clip));
    auto ran = pipeline_->Run(in);
    if (!ran) return std::unexpected(ran.error() + "\n" + Read(log_.get()));
    std::vector<std::vector<float>> out;
    for (std::size_t i = 0; i < clips.size(); ++i) {
      const auto& got = (*ran)[i];
      const std::uint32_t n = clips[i]->count;
      const std::size_t h = std::size_t{kPredicted} * n;
      if (got.values.size() != h * (kVocab + 2))
        return std::unexpected(std::format("{}: {} values, shape {}x{}x{}", clips[i]->name,
                                           got.values.size(), got.shape.width, got.shape.height,
                                           got.shape.channels));
      // [1, 15 F, 2048 + 2] (block g every frame's code g + 1), WHCN:
      // value (g F + f) + 15 F c; the chosen code, then its status.
      std::vector<float> frames(h * kVocab);
      for (std::uint32_t f = 0; f < n; ++f)
        for (std::uint32_t g = 0; g < kPredicted; ++g) {
          const std::size_t row = (std::size_t{g} * n) + f;
          const float code = got.values[row + (h * kVocab)];
          const float status = got.values[row + (h * (kVocab + 1))];
          if (status != 0.0F)
            return std::unexpected(std::format("{}: frame {} code {}: forced code outside its row",
                                               clips[i]->name, f, g + 1));
          if (code != static_cast<float>(clips[i]->frames[(std::size_t{f} * kGroups) + g + 1]))
            return std::unexpected(
                std::format("{}: frame {} code {}: not the forced code", clips[i]->name, f, g + 1));
          for (std::uint32_t c = 0; c < kVocab; ++c)
            frames[((std::size_t{f} * kPredicted + g) * kVocab) + c] = got.values[row + (h * c)];
        }
      out.push_back(std::move(frames));
    }
    return out;
  }

  std::vector<Clip> clips_;
  fs::path scratch_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
  rt::EnginePipeline* pipeline_ = nullptr;
};

TEST_F(Qwen3TtsPredictorGpu, TeacherForcedCodesAgreeWithF32AtLeastAsBf16Does) {
  const char* dir = std::getenv("LLMP_P6A_OUT");  // NOLINT(concurrency-mt-unsafe)
  for (const Clip& clip : clips_) {
    SCOPED_TRACE(clip.name);
    auto ours = Score({&clip});
    ASSERT_TRUE(ours) << ours.error();
    const auto& mine = ours->front();
    std::uint32_t agree_ours = 0, agree_bf16 = 0;
    double kl_ours = 0, kl_bf16 = 0;
    const std::size_t n = std::size_t{clip.count} * kPredicted;
    for (std::size_t r = 0; r < n; ++r) {
      const auto at = [&](const std::vector<float>& x) {
        return std::span(x).subspan(r * kVocab, kVocab);
      };
      const auto truth = Argmax(at(clip.f32));
      agree_ours += Argmax(at(mine)) == truth ? 1 : 0;
      agree_bf16 += Argmax(at(clip.bf16)) == truth ? 1 : 0;
      kl_ours += Kl(at(clip.f32), at(mine));
      kl_bf16 += Kl(at(clip.f32), at(clip.bf16));
    }
    const double count = static_cast<double>(n);
    std::printf(
        "%s: %u frames, codes 1..15 agreement with F32 ours %.4f bf16 %.4f, mean KL ours %.3e "
        "bf16 %.3e\n",
        clip.name.c_str(), clip.count, agree_ours / count, agree_bf16 / count, kl_ours / count,
        kl_bf16 / count);
    EXPECT_TRUE(agree_ours >= agree_bf16 || kl_ours <= kl_bf16)
        << "agreement below BF16's and KL above it";
    if (dir != nullptr && dir[0] != '\0') {
      std::ofstream file(fs::path(dir) / (clip.name + ".llmp.cp.f32"), std::ios::binary);
      file.write(reinterpret_cast<const char*>(mine.data()),
                 static_cast<std::streamsize>(mine.size() * sizeof(float)));
    }
  }
}

// The per-clip gate of `mine` (frames x 15 x 2048) against the truth.
void ExpectGate(const Clip& clip, const std::vector<float>& mine, std::string_view what) {
  std::uint32_t agree_ours = 0, agree_bf16 = 0;
  double kl_ours = 0, kl_bf16 = 0;
  const std::size_t n = std::size_t{clip.count} * kPredicted;
  for (std::size_t r = 0; r < n; ++r) {
    const auto at = [&](const std::vector<float>& x) {
      return std::span(x).subspan(r * kVocab, kVocab);
    };
    const auto truth = Argmax(at(clip.f32));
    agree_ours += Argmax(at(mine)) == truth ? 1 : 0;
    agree_bf16 += Argmax(at(clip.bf16)) == truth ? 1 : 0;
    kl_ours += Kl(at(clip.f32), at(mine));
    kl_bf16 += Kl(at(clip.f32), at(clip.bf16));
  }
  const double count = static_cast<double>(n);
  std::printf(
      "%s %.*s: %u frames, codes 1..15 agreement with F32 ours %.4f bf16 %.4f, mean KL ours "
      "%.3e bf16 %.3e\n",
      clip.name.c_str(), static_cast<int>(what.size()), what.data(), clip.count, agree_ours / count,
      agree_bf16 / count, kl_ours / count, kl_bf16 / count);
  EXPECT_TRUE(agree_ours >= agree_bf16 || kl_ours <= kl_bf16)
      << clip.name << " " << what << ": agreement below BF16's and KL above it";
}

// A causal row ignores the rows after it: changing every frame's code k
// leaves the logits of codes 1..k (heads 0..k-1, which read codes 0..k-1)
// bit for bit, and changes a later head's.
TEST_F(Qwen3TtsPredictorGpu, LaterCodesChangeNoEarlierLogits) {
  const Clip& clip = clips_.at(1);
  auto base = Score({&clip});
  ASSERT_TRUE(base) << base.error();
  for (const std::uint32_t k : {1U, 8U, 14U}) {
    SCOPED_TRACE(k);
    Clip changed = clip;
    for (std::uint32_t f = 0; f < clip.count; ++f) {
      auto& code = changed.frames[(std::size_t{f} * kGroups) + k];
      code = (code + 1) % static_cast<std::int32_t>(kVocab);
    }
    auto ours = Score({&changed});
    ASSERT_TRUE(ours) << ours.error();
    bool later_differs = false;
    for (std::uint32_t f = 0; f < clip.count; ++f)
      for (std::uint32_t g = 0; g < kPredicted; ++g) {
        const std::size_t at = (std::size_t{f} * kPredicted + g) * kVocab;
        const bool same = std::memcmp(base->front().data() + at, ours->front().data() + at,
                                      kVocab * sizeof(float)) == 0;
        if (g < k) {
          EXPECT_TRUE(same) << "frame " << f << " head " << g;
        } else if (!same) {
          later_differs = true;
        }
      }
    EXPECT_TRUE(later_differs) << "no head at or past the changed code moved";
  }
}

// Frames attend only within themselves: changing frame 0's codes changes
// no other frame's logits, bit for bit.
TEST_F(Qwen3TtsPredictorGpu, AFramesCodesChangeNoOtherFrame) {
  const Clip& clip = clips_.at(1);
  auto base = Score({&clip});
  ASSERT_TRUE(base) << base.error();
  Clip changed = clip;
  for (std::uint32_t g = 0; g < kGroups; ++g)
    changed.frames[g] = (changed.frames[g] + 5) % static_cast<std::int32_t>(kVocab);
  auto ours = Score({&changed});
  ASSERT_TRUE(ours) << ours.error();
  const std::size_t frame = std::size_t{kPredicted} * kVocab;
  EXPECT_NE(std::memcmp(base->front().data(), ours->front().data(), frame * sizeof(float)), 0);
  EXPECT_EQ(std::memcmp(base->front().data() + frame, ours->front().data() + frame,
                        (base->front().size() - frame) * sizeof(float)),
            0);
}

// Two clips in one batch: each passes the gate, and a peer's codes change
// none of a request's logits at that composition (no cross-request leak).
TEST_F(Qwen3TtsPredictorGpu, ATwoClipBatchPassesAndLeaksNothing) {
  const Clip& a = clips_.at(0);
  const Clip& b = clips_.at(2);
  auto batch = Score({&a, &b});
  ASSERT_TRUE(batch) << batch.error();
  ExpectGate(a, batch->at(0), "batched");
  ExpectGate(b, batch->at(1), "batched");
  Clip peer = b;
  for (auto& code : peer.frames) code = (code + 7) % static_cast<std::int32_t>(kVocab);
  auto again = Score({&a, &peer});
  ASSERT_TRUE(again) << again.error();
  EXPECT_EQ(
      std::memcmp(batch->at(0).data(), again->at(0).data(), batch->at(0).size() * sizeof(float)),
      0);
}

// Code 0 past the talker's codec table (3072 rows) is refused before the
// graph; a code 1..15 is the stage's own choice from its 2048 logits, so
// none reads past its table, and a forced one outside them is refused by
// its sample (its row's status).
TEST_F(Qwen3TtsPredictorGpu, CodesPastTheirCodebookAreRefused) {
  const Clip& clip = clips_.front();
  // The layout installed first, so each refusal below is the reused
  // layout's path (batch_request), not a new geometry's compile.
  ASSERT_TRUE(Score({&clip}));
  for (const std::int32_t code : {3072, -1}) {
    Clip bad = clip;
    bad.frames[0] = code;
    const auto ours = Score({&bad});
    ASSERT_FALSE(ours) << code;
    EXPECT_TRUE(ours.error().contains("outside its")) << ours.error();
  }
  for (const std::uint32_t index : {3U, 15U}) {
    Clip bad = clip;
    bad.frames[index] = 2048;
    const auto ours = Score({&bad});
    ASSERT_FALSE(ours) << index;
    EXPECT_TRUE(ours.error().contains("forced code outside its row")) << ours.error();
  }
  // In range: code 0 at a control code (3071), code 15 at its last.
  Clip fine = clip;
  fine.frames[0] = 3071;
  fine.frames[15] = 2047;
  EXPECT_TRUE(Score({&fine}));
}

TEST_F(Qwen3TtsPredictorGpu, TheSameRequestScoresBitForBit) {
  const Clip& clip = clips_.front();
  auto first = Score({&clip});
  ASSERT_TRUE(first) << first.error();
  auto again = Score({&clip});
  ASSERT_TRUE(again) << again.error();
  EXPECT_EQ(std::memcmp(first->front().data(), again->front().data(),
                        first->front().size() * sizeof(float)),
            0);
}

// The free-running generation (slice P6a-2f; prereg-talker.json's
// free_running_codes): EnginePipeline::RunFrames' greedy frames against
// upstream F32's, equal to the first difference, and that one a choice the
// reference's own precision makes on the same history.
class Qwen3TtsFramesGpu : public Qwen3TtsPredictorGpu {
 protected:
  void SetUp() override {
    Qwen3TtsPredictorGpu::SetUp();
    if (HasFatalFailure()) return;
    const fs::path config =
        golden::DefaultPaths().archive / "hf" / std::string(kTalker) / "config.json";
    auto controls = llmp::chat::ReadQwen3TtsControls(ReadBytes(config));
    ASSERT_TRUE(controls) << controls.error();
    controls_ = std::move(*controls);
    rules_.groups = controls_.groups;
    rules_.eos = controls_.codec_eos;
    rules_.min_frames = 2;  // upstream's min_new_tokens
    rules_.suppress_first = static_cast<std::int32_t>(controls_.codec_rows) - 1024;
    rules_.suppress_end = static_cast<std::int32_t>(controls_.codec_rows);
    rules_.row = [this](std::span<const std::int32_t> codes, std::span<const std::int32_t> trailing,
                        std::size_t frame) {
      return llmp::chat::Qwen3TtsFrameRow(controls_, codes, trailing, frame);
    };
  }
  // The clip's prompt and its trailing text (its frame rows' text IDs
  // through tts_eos, as upstream's rows hold them).
  rt::FrameInput Input(const Clip& clip) const {
    rt::FrameInput in;
    in.tokens.assign(clip.tokens.begin(),
                     clip.tokens.begin() + static_cast<std::ptrdiff_t>(clip.prompt_rows));
    in.side.assign(
        clip.rows.begin(),
        clip.rows.begin() + static_cast<std::ptrdiff_t>(std::size_t{clip.prompt_rows} * kHeads));
    for (std::uint32_t f = 0; f < clip.count; ++f) {
      const std::int32_t text = clip.rows[((std::size_t{clip.prompt_rows} + f) * kHeads) + kGroups];
      if (text == controls_.tts_pad) break;
      in.trailing.push_back(text);
      if (text == controls_.tts_eos) break;
    }
    in.max_frames = clip.count + 64;
    return in;
  }
  // The allowed code-0 logits of truth row `frame` (EOS only from frame 2).
  std::vector<float> Code0(const std::vector<float>& all, std::uint32_t frame) const {
    std::vector<float> row(
        all.begin() + static_cast<std::ptrdiff_t>(std::size_t{frame} * kCodecRows),
        all.begin() + static_cast<std::ptrdiff_t>(std::size_t{frame + 1} * kCodecRows));
    for (std::size_t c = 0; c < row.size(); ++c) {
      const auto code = static_cast<std::int32_t>(c);
      if (code == rules_.eos ? frame < rules_.min_frames
                             : code >= rules_.suppress_first && code < rules_.suppress_end)
        row[c] = -std::numeric_limits<float>::infinity();
    }
    return row;
  }
  // The gate on one clip's frames; a line of its numbers.
  void ExpectFreeRunning(const Clip& clip, const rt::FrameOutput& ours, std::string_view what) {
    const std::uint32_t common = std::min(ours.frames, clip.count);
    std::optional<std::pair<std::uint32_t, std::uint32_t>> diff;  // (frame, codebook)
    for (std::uint32_t f = 0; f < common && !diff; ++f)
      for (std::uint32_t g = 0; g < kGroups && !diff; ++g)
        if (ours.codes[(std::size_t{f} * kGroups) + g] !=
            clip.frames[(std::size_t{f} * kGroups) + g])
          diff = std::pair(f, g);
    if (!diff && ours.frames != clip.count) diff = std::pair(common, 0U);
    if (!diff) {
      EXPECT_TRUE(ours.ended) << clip.name << " " << what;
      std::printf("%s %s: free-running frames equal F32's (%u frames, EOS)\n", clip.name.c_str(),
                  std::string(what).c_str(), ours.frames);
      return;
    }
    const auto [f, g] = *diff;
    std::vector<float> truth, bf16;
    std::size_t mine = 0;
    if (g == 0) {
      truth = Code0(clip.code0_f32, f);
      bf16 = Code0(clip.code0_bf16, f);
      mine = f < ours.frames ? static_cast<std::size_t>(ours.codes[std::size_t{f} * kGroups])
                             : static_cast<std::size_t>(rules_.eos);
    } else {
      const auto at =
          static_cast<std::ptrdiff_t>(((std::size_t{f} * kPredicted) + (g - 1)) * kVocab);
      truth.assign(clip.f32.begin() + at, clip.f32.begin() + at + std::ptrdiff_t{kVocab});
      bf16.assign(clip.bf16.begin() + at, clip.bf16.begin() + at + std::ptrdiff_t{kVocab});
      mine = static_cast<std::size_t>(ours.codes[(std::size_t{f} * kGroups) + g]);
    }
    ASSERT_LT(mine, truth.size());
    const float best = *std::ranges::max_element(truth);
    const double gap = double{best} - truth[mine];
    double spread = 0;
    for (std::size_t c = 0; c < truth.size(); ++c)
      if (std::isfinite(truth[c])) spread = std::max(spread, std::abs(double{bf16[c]} - truth[c]));
    const bool bf16_ours = Argmax(bf16) == mine;
    std::printf(
        "%s %s: %u of F32's %u frames (EOS %d), first difference at frame %u codebook %u: F32 "
        "gap %.4g, BF16's error %.4g on that row, BF16's choice ours %d\n",
        clip.name.c_str(), std::string(what).c_str(), ours.frames, clip.count, ours.ended ? 1 : 0,
        f, g, gap, spread, bf16_ours ? 1 : 0);
    EXPECT_TRUE(gap <= spread || bf16_ours) << clip.name << " " << what;
  }
  std::expected<std::vector<rt::FrameOutput>, std::string> Generate(
      const std::vector<const Clip*>& clips) {
    std::vector<rt::FrameInput> in;
    for (const Clip* clip : clips) in.push_back(Input(*clip));
    const auto start = std::chrono::steady_clock::now();
    const auto before = pipeline_->frame_counters();
    auto ran = pipeline_->RunFrames(in, rules_);
    if (!ran) return std::unexpected(ran.error() + "\n" + Read(log_.get()));
    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto& after = pipeline_->frame_counters();
    std::printf(
        "%zu requests: %llu frames in %.3f s (token steps %.3f s, %llu; typed runs %.3f s, "
        "%llu)\n",
        clips.size(), static_cast<unsigned long long>(after.frames - before.frames), wall,
        after.token_seconds - before.token_seconds,
        static_cast<unsigned long long>(after.token_steps - before.token_steps),
        after.typed_seconds - before.typed_seconds,
        static_cast<unsigned long long>(after.typed_runs - before.typed_runs));
    return ran;
  }
  llmp::chat::Qwen3TtsControls controls_;
  rt::FrameRules rules_;
};

TEST_F(Qwen3TtsFramesGpu, FreeRunningFramesFollowF32ToAReferenceChoice) {
  for (const Clip& clip : clips_) {
    auto ours = Generate({&clip});
    ASSERT_TRUE(ours) << ours.error();
    ExpectFreeRunning(clip, ours->front(), "alone");
  }
}

// Exact invariants: the same batch generates bit for bit again, and a
// request's frames in a batch pass the same gate (no peer leaks into them).
TEST_F(Qwen3TtsFramesGpu, ABatchPassesAndRepeatsBitForBit) {
  const Clip& a = clips_.at(0);
  const Clip& b = clips_.at(1);
  auto batch = Generate({&a, &b});
  ASSERT_TRUE(batch) << batch.error();
  ExpectFreeRunning(a, batch->at(0), "batched");
  ExpectFreeRunning(b, batch->at(1), "batched");
  auto again = Generate({&a, &b});
  ASSERT_TRUE(again) << again.error();
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(batch->at(i).codes, again->at(i).codes) << i;
    EXPECT_EQ(batch->at(i).ended, again->at(i).ended) << i;
  }
}

// A side step continues only the history its own steps built: a
// continuation of an emptied branch is refused, never restarted from its
// one row (a lost talker state is an error, not a new prompt).
TEST_F(Qwen3TtsFramesGpu, AContinuationOfALostHistoryIsRefused) {
  auto* token = pipeline_->token();
  ASSERT_NE(token, nullptr);
  auto branch = token->branch(0);
  ASSERT_TRUE(branch) << branch.error();
  ASSERT_TRUE((*branch)->Clear());
  ASSERT_TRUE((*branch)->history().empty());
  auto port = pipeline_->external_port(0);
  ASSERT_TRUE(port) << port.error();
  const std::vector<std::int32_t> tokens{0};
  const std::vector<std::int32_t> side(kHeads, 0);
  auto begun = (*branch)->BeginSideStep(tokens, side, *port, false);
  ASSERT_FALSE(begun);
  EXPECT_TRUE(begun.error().contains("history is gone")) << begun.error();
}

}  // namespace
