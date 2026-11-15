// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Qwen3-TTS talker (slice P6a-2c) on the GPU against qwen-tts:
// prereg-talker.json's teacher-forced code gate for the first codebook
// (docs/experiments/m35-p6a-qwen3-tts; its SHA-256 printed first).
//
// The archived 0.6B CustomVoice checkpoint is imported here (the qwen3_tts
// talker mapping) and served as an ordinary Llm whose rows are embedding.
// sum's: each row's side IDs (the codec table's, the code predictor's 15
// tables', the text table's) are the caller's (Llm::Branch::
// BeginSidePrompt). The standing truth (tools/reference/
// qwen3_tts_talker_golden.sh forced) holds upstream F32's free-running
// greedy frames of the four clips, every talker row's IDs as upstream's
// generate sums them, and the F32 and BF16 talkers' logits of those rows
// fed back (teacher forcing). This test scores the same rows and compares
// each frame's first-code choice (upstream's suppressed control range
// masked, as its generate masks it) with F32's: its agreement must be at
// least BF16's, or else its KL(F32 || ours) at most BF16's (the prereg's
// bound). Exact invariants: the same rows score bit for bit again, a plain
// prompt is refused, and an ID past its table is refused before the step.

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

#include "base/json.h"
#include "base/sha256.h"
#include "cli/import.h"
#include "runtime/serving.h"
#include "support/golden.h"
#include "tokenizer/tokenizer.h"
#include "v1_frozen.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace golden = llmp::test_support::golden;

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
constexpr std::uint64_t kExecutionCap = 32ULL << 30U;
constexpr std::string_view kExperiment = "m35-p6a-qwen3-tts";
constexpr std::string_view kTalker =
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5";
constexpr std::uint32_t kGroups = 16;
constexpr std::uint32_t kHeads = kGroups + 1;  // the codec table, 15 stacked, the text table
constexpr std::uint32_t kVocab = 3072;         // the codec head
constexpr std::uint32_t kControl = 2048;       // codes 2048..3071 are control codes
constexpr std::int32_t kEos = 2150;
constexpr std::int32_t kTtsEos = 151673;  // the text table's end of the trailing text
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
fs::path Experiment() { return golden::DefaultPaths().experiments / kExperiment; }
fs::path Standing() {
  return fs::path(llmp::test_support::StandingModelsDir()) / "references" / "m35-p6a" / "runs" /
         "forced1";
}

struct Clip {
  std::string name;
  std::vector<std::int32_t> rows, tokens;  // [rows, 17], [rows]
  std::uint32_t frames = 0, prompt_rows = 0;
  std::vector<float> f32, bf16;  // [frames + 1, 3072]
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
         std::array<std::pair<std::string, std::vector<std::int32_t>*>, 2>{
             {{name + ".rows.i32", &clip.rows}, {name + ".tokens.i32", &clip.tokens}}}) {
      auto path = checked(file);
      if (!path) return std::unexpected(path.error());
      *into = ReadArray<std::int32_t>(*path);
    }
    auto frames = checked(name + ".frames.i32");
    if (!frames) return std::unexpected(frames.error());
    clip.frames = static_cast<std::uint32_t>(ReadBytes(*frames).size() / (kGroups * 4));
    if (clip.rows.size() != clip.tokens.size() * kHeads || clip.tokens.size() <= clip.frames)
      return std::unexpected("the rows of " + name);
    clip.prompt_rows = static_cast<std::uint32_t>(clip.tokens.size()) - clip.frames;
    for (const auto& [dtype, into] : std::array<std::pair<std::string, std::vector<float>*>, 2>{
             {{"float32", &clip.f32}, {"bfloat16", &clip.bf16}}}) {
      auto path = checked(std::format("{}.{}.code0.f32", name, dtype));
      if (!path) return std::unexpected(path.error());
      *into = ReadArray<float>(*path);
      if (into->size() != std::size_t{clip.frames + 1} * kVocab)
        return std::unexpected("the logits of " + name);
    }
    out.push_back(std::move(clip));
  }
  return out;
}

// Upstream generate's choice of a frame's first code: the control codes
// (2048..3071) suppressed but the end, which min_new_tokens (2) also
// suppresses for the first two frames.
std::vector<double> Masked(std::span<const float> row, std::uint32_t frame) {
  std::vector<double> out(row.begin(), row.end());
  for (std::uint32_t c = kControl; c < kVocab; ++c)
    if (c != static_cast<std::uint32_t>(kEos) || frame < 2) out[c] = -INFINITY;
  return out;
}
std::size_t Argmax(const std::vector<double>& x) {
  return static_cast<std::size_t>(std::ranges::max_element(x) - x.begin());
}
// KL(p || q) at temperature 1 over the unmasked codes.
double Kl(const std::vector<double>& p, const std::vector<double>& q) {
  const auto lse = [](const std::vector<double>& x) {
    const double m = *std::ranges::max_element(x);
    double s = 0;
    for (const double v : x)
      if (std::isfinite(v)) s += std::exp(v - m);
    return m + std::log(s);
  };
  const double lp = lse(p), lq = lse(q);
  double kl = 0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    if (!std::isfinite(p[i])) continue;
    const double a = p[i] - lp;
    kl += std::exp(a) * (a - (q[i] - lq));
  }
  return kl;
}

class Qwen3TtsTalkerGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    auto clips = LoadClips();
    ASSERT_TRUE(clips) << clips.error();
    clips_ = std::move(*clips);
    const fs::path checkpoint = golden::DefaultPaths().archive / "hf" / std::string(kTalker);
    ASSERT_TRUE(fs::exists(checkpoint / "model.safetensors")) << checkpoint;
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "qwen3-tts-talker-XXXXXX").string();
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
    const std::string source = checkpoint.string(), store_text = store.string();
    const std::array<std::string_view, 3> args{source, "--store", store_text};
    std::unique_ptr<std::FILE, CloseFile> out(std::tmpfile()), err(std::tmpfile());
    ASSERT_TRUE(out && err);
    const int imported = llmp::cli::Import(args, out.get(), err.get());
    const std::string printed = Read(out.get());
    ASSERT_EQ(imported, 0) << Read(err.get());
    const auto space = printed.find(' ');
    ASSERT_NE(space, std::string::npos) << printed;
    std::printf("imported %s: %s", source.c_str(), printed.c_str());
    cfg::ModelEntry entry;
    entry.name = "talker";
    entry.artifact = printed.substr(space + 1, 64);
    entry.overrides["context"] = std::int64_t{2048};
    entry.overrides["max_slots"] = std::int64_t{2};
    config_.models = {entry};
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    ASSERT_TRUE(started) << (started ? "" : started.error()) << "\n" << Read(log_.get());
    model_ = dynamic_cast<rt::Llm*>(server_->Find("talker"));
    ASSERT_NE(model_, nullptr);
    ASSERT_EQ(model_->logit_width(), kVocab);
    rt::SwapParts activation;
    const auto active = server_->Activate(*model_, activation);
    ASSERT_TRUE(active) << (active ? "" : active.error());
    std::array<rt::Llm::Branch*, 2> branches{};
    for (std::uint32_t i = 0; i < branches.size(); ++i) {
      auto branch = model_->branch(i);
      ASSERT_TRUE(branch) << branch.error();
      branches[i] = *branch;
    }
    const auto selected = server_->SelectRequestBranches(*model_, branches);
    ASSERT_TRUE(selected) << (selected ? "" : selected.error());
  }
  void TearDown() override {
    if (server_) {
      std::ignore = server_->EndRequestBranches(*model_);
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
  static std::string Read(std::FILE* f) {
    std::string text;
    std::rewind(f);
    std::array<char, 4096> buffer{};
    while (const auto n = std::fread(buffer.data(), 1, buffer.size(), f))
      text.append(buffer.data(), n);
    return text;
  }
  rt::Llm::Branch& Branch(std::uint32_t i) { return **model_->branch(i); }

  // The logits of the clip's rows from the prompt's last on (frames + 1
  // rows), teacher-forced through one scoring side prompt.
  std::expected<std::vector<float>, std::string> Score(const Clip& clip, std::uint32_t owner) {
    if (auto cleared = Branch(owner).Clear(); !cleared) return std::unexpected(cleared.error());
    std::vector<float> out;
    std::uint32_t row = 0;
    auto begun = Branch(owner).BeginSidePrompt(
        clip.tokens, clip.rows, [&](std::int32_t, std::span<const float> logits) {
          // Row `row` predicts token row + 1.
          if (row++ + 1 >= clip.prompt_rows) out.insert(out.end(), logits.begin(), logits.end());
          return logits.size() == kVocab;
        });
    if (!begun) return std::unexpected(begun.error());
    auto session = std::move(*begun);
    while (!session->done()) {
      if (auto advanced = session->Advance(); !advanced) {
        std::ignore = session->Finish();
        return std::unexpected(advanced.error());
      }
    }
    const auto& last = session->last();
    out.insert(out.end(), last.begin(), last.end());
    if (auto finished = session->Finish(); !finished) return std::unexpected(finished.error());
    if (out.size() != std::size_t{clip.frames + 1} * kVocab)
      return std::unexpected(std::format("{}: {} rows scored", clip.name, out.size() / kVocab));
    return out;
  }

  std::vector<Clip> clips_;
  fs::path scratch_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
  rt::Llm* model_ = nullptr;
};

TEST_F(Qwen3TtsTalkerGpu, TeacherForcedFirstCodesAgreeWithF32AtLeastAsBf16Does) {
  const char* dir = std::getenv("LLMP_P6A_OUT");  // NOLINT(concurrency-mt-unsafe)
  for (const Clip& clip : clips_) {
    SCOPED_TRACE(clip.name);
    auto ours = Score(clip, 0);
    ASSERT_TRUE(ours) << ours.error();
    std::uint32_t agree_ours = 0, agree_bf16 = 0;
    double kl_ours = 0, kl_bf16 = 0;
    for (std::uint32_t f = 0; f <= clip.frames; ++f) {
      const auto at = [&](const std::vector<float>& x) {
        return Masked(std::span(x).subspan(std::size_t{f} * kVocab, kVocab), f);
      };
      const auto truth = at(clip.f32), bf16 = at(clip.bf16), mine = at(*ours);
      agree_ours += Argmax(mine) == Argmax(truth) ? 1 : 0;
      agree_bf16 += Argmax(bf16) == Argmax(truth) ? 1 : 0;
      kl_ours += Kl(truth, mine);
      kl_bf16 += Kl(truth, bf16);
    }
    const double n = clip.frames + 1;
    std::printf(
        "%s: %u frames, first-code agreement with F32 ours %.4f bf16 %.4f, mean KL ours %.3e "
        "bf16 %.3e\n",
        clip.name.c_str(), clip.frames, agree_ours / n, agree_bf16 / n, kl_ours / n, kl_bf16 / n);
    EXPECT_TRUE(agree_ours >= agree_bf16 || kl_ours <= kl_bf16)
        << "agreement below BF16's and KL above it";
    if (dir != nullptr && dir[0] != '\0') {
      std::ofstream file(fs::path(dir) / (clip.name + ".llmp.code0.f32"), std::ios::binary);
      file.write(reinterpret_cast<const char*>(ours->data()),
                 static_cast<std::streamsize>(ours->size() * sizeof(float)));
    }
  }
}

TEST_F(Qwen3TtsTalkerGpu, TheSameRowsScoreBitForBitOnEitherOwner) {
  const Clip& clip = clips_.front();
  auto first = Score(clip, 0);
  ASSERT_TRUE(first) << first.error();
  auto again = Score(clip, 1);
  ASSERT_TRUE(again) << again.error();
  EXPECT_EQ(std::memcmp(first->data(), again->data(), first->size() * sizeof(float)), 0);
}

TEST_F(Qwen3TtsTalkerGpu, RefusesAPlainPromptAndAnIdPastItsTable) {
  const Clip& clip = clips_.front();
  const std::vector<std::int32_t> tokens(clip.tokens.begin(), clip.tokens.begin() + 4);
  EXPECT_FALSE(Branch(0).BeginPrompt(tokens, 0, true));
  EXPECT_FALSE(Branch(0).BeginScoringPrompt(
      tokens, [](std::int32_t, std::span<const float>) { return true; }));
  EXPECT_FALSE(Branch(0).BeginSidePrompt(tokens, std::span(clip.rows).first(4 * kHeads - 1)));
  // Each table's first row past its end: the codec table (3072), a stacked
  // predictor table (2048: it would read the next table's row), the text.
  for (const auto& [head, id] : std::array<std::pair<std::uint32_t, std::int32_t>, 3>{
           {{0, 3072}, {5, 2048}, {kHeads - 1, 151936}}}) {
    std::vector<std::int32_t> rows(clip.rows.begin(), clip.rows.begin() + 4 * kHeads);
    rows[(3 * kHeads) + head] = id;
    ASSERT_TRUE(Branch(0).Clear());
    auto begun = Branch(0).BeginSidePrompt(tokens, rows);
    ASSERT_TRUE(begun) << begun.error();
    auto session = std::move(*begun);
    rt::Status advanced;
    while (!session->done() && advanced) advanced = session->Advance();
    EXPECT_FALSE(advanced) << "an id past table " << head << " was not refused";
    std::ignore = session->Finish();
  }
}

// The model's tokenizer (its kept vocab.json and merges.txt, read as
// Qwen2's fast layout) encodes upstream's assistant text as qwen-tts did:
// the text IDs of the truth's rows (the role's three, the first text token,
// the trailing text before tts_eos).
TEST_F(Qwen3TtsTalkerGpu, ItsTokenizerEncodesTheTextAsUpstreamDid) {
  for (const Clip& clip : clips_) {
    SCOPED_TRACE(clip.name);
    auto meta = llmp::base::json::Parse(ReadBytes(Experiment() / "inputs" / (clip.name + ".json")));
    ASSERT_TRUE(meta);
    const std::string text =
        std::format("<|im_start|>assistant\n{}<|im_end|>\n<|im_start|>assistant\n",
                    meta->root().find("text")->string());
    std::vector<llmp::tokenizer::TokenId> ids;
    ASSERT_TRUE(
        model_->tokenizer().Encode(text, {.special = llmp::tokenizer::SpecialTokens::kParse}, ids));
    std::vector<std::int32_t> want;
    const auto text_of = [&](std::size_t row) { return clip.rows[(row * kHeads) + kHeads - 1]; };
    for (std::size_t r = 0; r < 3; ++r) want.push_back(text_of(r));
    want.push_back(text_of(clip.prompt_rows - 1));
    for (std::size_t r = clip.prompt_rows; r < clip.tokens.size() && text_of(r) != kTtsEos; ++r)
      want.push_back(text_of(r));
    ASSERT_GE(ids.size(), want.size() + 5);
    EXPECT_TRUE(std::equal(want.begin(), want.end(), ids.begin()));
    EXPECT_EQ(ids.size(), want.size() + 5) << "the trailing <|im_end|>\n<|im_start|>assistant\n";
  }
}

// Two requests sharing every token (the first codebook) but one predictor
// code share no KV: the changed request's rows from that frame on score
// as a fresh score of its own rows, not as its peer's.
TEST_F(Qwen3TtsTalkerGpu, ASharedFirstCodebookHistorySharesNoState) {
  const Clip& clip = clips_.front();
  Clip changed = clip;
  const std::size_t frame_row = clip.prompt_rows;  // frame 0's row
  auto& code = changed.rows[(frame_row * kHeads) + 3];
  code = (code + 1) % 2048;
  auto first = Score(clip, 0);
  ASSERT_TRUE(first) << first.error();
  auto peer = Score(changed, 1);
  ASSERT_TRUE(peer) << peer.error();
  ASSERT_TRUE(Branch(1).Clear());
  auto fresh = Score(changed, 0);
  ASSERT_TRUE(fresh) << fresh.error();
  EXPECT_EQ(std::memcmp(peer->data(), fresh->data(), peer->size() * sizeof(float)), 0);
  // Row 0 of the scored rows predicts frame 0 from the prompt alone; row 1
  // reads frame 0's changed code.
  EXPECT_EQ(std::memcmp(first->data(), peer->data(), kVocab * sizeof(float)), 0);
  EXPECT_NE(std::memcmp(first->data() + kVocab, peer->data() + kVocab, kVocab * sizeof(float)), 0);
}

}  // namespace
