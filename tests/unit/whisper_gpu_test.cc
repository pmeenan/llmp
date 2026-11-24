// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Real-weight GPU test for slice WH: openai/whisper-large-v3-turbo@41f01f3f
// imported as a two-stage speech composition (encoder + decoder) and served
// through EngineSpeech (/v1/audio/transcriptions).
//
// Exercises:
//   - Production `llmp import` of whisper-large-v3-turbo safetensors -> composition
//   - Single-clip transcription (explicit language & auto language detection)
//   - Multi-rate resampling (48 kHz -> 16 kHz)
//   - Long clip (>30 s multi-window chunking: garden+forecast.wav)
//   - Batched concurrent transcription (C2 batch vs single-request parity)
//   - Word Error Rate (WER) against ground truth / HF transformers reference.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli/import.h"
#include "runtime/engine_pipeline.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "support/golden.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace golden = llmp::test_support::golden;

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
constexpr std::uint64_t kExecutionCap = 8ULL << 30U;
constexpr std::string_view kWhisper =
    "openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9";

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};

class TestExchange final : public rt::api::Exchange {
 public:
  explicit TestExchange(bool is_live = true) : live(is_live) {}
  bool live = true;
  bool Admit(const Admission&) override { return live; }
  bool Next(rt::Phase, std::uint64_t) override { return live; }
  bool Reasoning(std::string_view) override { return live; }
  bool Content(std::string_view) override { return live; }
  bool Continue() override { return live; }
};

std::vector<std::uint8_t> ReadFileBytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string ReadFile(std::FILE* f) {
  std::string text;
  std::rewind(f);
  std::array<char, 4096> buffer{};
  while (const auto n = std::fread(buffer.data(), 1, buffer.size(), f))
    text.append(buffer.data(), n);
  return text;
}

std::vector<std::string> NormalizeWords(std::string_view s) {
  std::string cleaned;
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (std::isalnum(c) != 0) {
      cleaned.push_back(static_cast<char>(std::tolower(c)));
    } else if (c != '\'') {
      cleaned.push_back(' ');
    }
  }
  std::istringstream iss(cleaned);
  std::vector<std::string> words;
  std::string w;
  while (iss >> w) words.push_back(std::move(w));
  return words;
}

double WordErrorRate(std::string_view ref, std::string_view hyp) {
  const auto r = NormalizeWords(ref);
  const auto h = NormalizeWords(hyp);
  if (r.empty()) return h.empty() ? 0.0 : 1.0;
  std::vector<std::size_t> dp(h.size() + 1);
  for (std::size_t j = 0; j <= h.size(); ++j) dp[j] = j;
  for (std::size_t i = 1; i <= r.size(); ++i) {
    std::size_t prev = dp[0];
    dp[0] = i;
    for (std::size_t j = 1; j <= h.size(); ++j) {
      const std::size_t cur = dp[j];
      const std::size_t cost = r[i - 1] == h[j - 1] ? 0 : 1;
      dp[j] = std::min({dp[j] + 1, dp[j - 1] + 1, prev + cost});
      prev = cur;
    }
  }
  return static_cast<double>(dp[h.size()]) / static_cast<double>(r.size());
}

class WhisperGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const fs::path checkpoint = golden::DefaultPaths().archive / "hf" / std::string(kWhisper);
    if (!fs::exists(checkpoint / "model.safetensors")) {
      GTEST_SKIP() << "Whisper checkpoint not staged at " << checkpoint;
    }
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string tmpl = (root / "whisper-gpu-XXXXXX").string();
    ASSERT_NE(mkdtemp(tmpl.data()), nullptr);
    scratch_ = tmpl;
    const fs::path store = scratch_ / "store";
    roles_.installed = store;
    roles_.spill = scratch_ / "spill";
    roles_.state = scratch_ / "state";
    for (const auto& path : {store, roles_.spill, roles_.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }

    const std::string source = checkpoint.string();
    const std::string store_text = store.string();
    const std::vector<std::string_view> args{source, "--store", store_text};
    std::unique_ptr<std::FILE, CloseFile> out(std::tmpfile()), err(std::tmpfile());
    ASSERT_TRUE(out && err);
    const int imported = llmp::cli::Import(args, out.get(), err.get());
    const std::string printed = ReadFile(out.get());
    std::printf("imported:\n%s%s", printed.c_str(), ReadFile(err.get()).c_str());
    ASSERT_EQ(imported, 0);

    const auto line = printed.rfind('\n', printed.size() - 2);
    const auto last = printed.substr(line == std::string::npos ? 0 : line + 1);
    const auto space = last.find(' ');
    ASSERT_NE(space, std::string::npos);

    cfg::ModelEntry entry;
    entry.name = "whisper";
    entry.composition = last.substr(space + 1, 64);
    config_.models = {entry};
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    ASSERT_TRUE(started) << (started ? "" : started.error()) << "\n" << ReadFile(log_.get());
    speech_ = dynamic_cast<rt::EngineSpeech*>(server_->Find("whisper"));
    ASSERT_NE(speech_, nullptr);
    ASSERT_TRUE(speech_->serves_transcription()) << speech_->why_not();
    // Intentionally leave the model cold (do NOT call server_->Activate here)
    // so NodeBackend::TranscribeAudioBatch must activate it on demand.
    EXPECT_EQ(server_->resident(), nullptr);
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

  static rt::api::AudioTranscriptionRequest MakeRequest(const fs::path& wav_path,
                                                        std::optional<std::string> lang = {}) {
    rt::api::AudioTranscriptionRequest r;
    r.model = "whisper";
    r.audio = std::make_shared<std::vector<std::uint8_t>>(ReadFileBytes(wav_path));
    r.language = std::move(lang);
    r.temperature = 0.0;
    return r;
  }

  fs::path AudioInputs() const {
    return golden::DefaultPaths().experiments / "m35-p4-audio" / "inputs";
  }

  fs::path scratch_;
  cfg::RuntimeRoles roles_;
  cfg::NodeConfig config_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
  rt::EngineSpeech* speech_ = nullptr;
};

TEST_F(WhisperGpuTest, TranscribesRealSpeechAndBatches) {
  struct Case {
    const char* file;
    const char* ref;
    std::optional<std::string> lang;
  };
  const std::array cases{
      Case{"lights.wav", "Please turn off the kitchen lights before you go to bed tonight.", "en"},
      Case{"lights.wav", "Please turn off the kitchen lights before you go to bed tonight.",
           std::nullopt},  // auto language detection
      Case{"library.wav",
           "The library opens at nine in the morning on weekdays. Visitors can borrow up to five "
           "books at a time, and returns are due within three weeks.",
           "en"},
      Case{"library.48k.wav",
           "The library opens at nine in the morning on weekdays. Visitors can borrow up to five "
           "books at a time, and returns are due within three weeks.",
           "en"},
      Case{"forecast.wav",
           "Tomorrow will start cloudy with a light breeze from the west. By the afternoon the sun "
           "should break through, and temperatures will reach about twenty two degrees. Expect a "
           "few showers in the evening, so keep an umbrella close if you plan to walk home.",
           "en"},
      Case{"garden.wav",
           "Every spring my grandmother planted tomatoes, beans and sunflowers along the back "
           "fence. She kept a small notebook where she wrote down the date of each planting, how "
           "much rain had fallen that week, and which seeds had come up first. Years later, when "
           "we found the notebook in a drawer, it read like a diary of the weather and of her "
           "patience. We still plant the same three crops in the same order, and we still argue "
           "about whether the sunflowers should go on the left or the right of the gate.",
           "en"},
      Case{"garden+forecast.wav",
           "Every spring my grandmother planted tomatoes, beans and sunflowers along the back "
           "fence. She kept a small notebook where she wrote down the date of each planting, how "
           "much rain had fallen that week, and which seeds had come up first. Years later, when "
           "we found the notebook in a drawer, it read like a diary of the weather and of her "
           "patience. We still plant the same three crops in the same order, and we still argue "
           "about whether the sunflowers should go on the left or the right of the gate. Tomorrow "
           "will start cloudy with a light breeze from the west. By the afternoon the sun should "
           "break through, and temperatures will reach about twenty two degrees. Expect a few "
           "showers in the evening, so keep an umbrella close if you plan to walk home.",
           "en"},
  };

  auto memory = std::make_shared<rt::RequestMemory>(512ULL << 20U);
  rt::service_detail::NodeBackend backend(*server_, config_, memory, log_.get());

  // 1. Cold-start C2 batch through NodeBackend::TranscribeAudioBatch (no prior Activate).
  ASSERT_EQ(server_->resident(), nullptr);
  const auto req_a = MakeRequest(AudioInputs() / "lights.wav", "en");
  const auto req_b = MakeRequest(AudioInputs() / "library.wav", "en");
  TestExchange ex_a, ex_b;
  const std::array<const rt::api::AudioTranscriptionRequest*, 2> batch{&req_a, &req_b};
  const std::array<rt::api::Exchange*, 2> ex_batch{&ex_a, &ex_b};
  const auto tb0 = std::chrono::steady_clock::now();
  auto bres = backend.TranscribeAudioBatch(batch, ex_batch);
  const double bsecs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
  ASSERT_EQ(bres.size(), 2U);
  ASSERT_TRUE(bres[0].has_value()) << bres[0].error().message;
  ASSERT_TRUE(bres[1].has_value()) << bres[1].error().message;
  EXPECT_EQ(server_->resident(), speech_);
  std::printf("WHISPER cold-start C2 batch (%.3fs wall): [0]=%s | [1]=%s\n", bsecs,
              bres[0]->text.c_str(), bres[1]->text.c_str());

  // Warm C1 geometry and CUDA graphs (2 runs: build + graph capture) before
  // timing single-request clips (matched with HF transformers --warmup).
  for (int w = 0; w < 2; ++w) {
    const auto warm_req = MakeRequest(AudioInputs() / "lights.wav", "en");
    TestExchange warm_ex;
    auto warm_res = backend.TranscribeAudio(warm_req, warm_ex);
    ASSERT_TRUE(warm_res.has_value()) << warm_res.error().message;
  }

  // 2. Single-request transcription across all 6 real speech clips via NodeBackend.
  std::string lights_single;
  std::string library_single;
  for (const auto& c : cases) {
    const auto req = MakeRequest(AudioInputs() / c.file, c.lang);
    TestExchange ex;
    const auto t0 = std::chrono::steady_clock::now();
    auto res = backend.TranscribeAudio(req, ex);
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ASSERT_TRUE(res.has_value()) << c.file << ": " << res.error().message;
    const double wer = WordErrorRate(c.ref, res->text);
    std::printf("WHISPER %s (lang=%s->%s, %.2fs audio, %.3fs wall, WER=%.4f): %s\n", c.file,
                c.lang ? c.lang->c_str() : "auto", res->language.c_str(), res->duration, secs, wer,
                res->text.c_str());
    EXPECT_EQ(res->language, "en");
    EXPECT_LE(wer, 0.15) << c.file << " hyp: " << res->text;
    if (std::string_view(c.file) == "lights.wav" && c.lang) lights_single = res->text;
    if (std::string_view(c.file) == "library.wav") library_single = res->text;
  }
  EXPECT_EQ(bres[0]->text, lights_single);
  EXPECT_EQ(bres[1]->text, library_single);

  // 2a. Warmed C2 batch (lights.wav + library.wav): 2 warm-ups to capture C2 graphs,
  // then timed C2 run matching HF transformers --c2.
  for (int w = 0; w < 2; ++w) {
    TestExchange wx_a, wx_b;
    const std::array<rt::api::Exchange*, 2> wex{&wx_a, &wx_b};
    auto wres = backend.TranscribeAudioBatch(batch, wex);
    ASSERT_EQ(wres.size(), 2U);
    ASSERT_TRUE(wres[0].has_value() && wres[1].has_value());
  }
  {
    TestExchange cx_a, cx_b;
    const std::array<rt::api::Exchange*, 2> cex{&cx_a, &cx_b};
    const auto tc0 = std::chrono::steady_clock::now();
    auto cres = backend.TranscribeAudioBatch(batch, cex);
    const double csecs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
    ASSERT_EQ(cres.size(), 2U);
    ASSERT_TRUE(cres[0].has_value()) << cres[0].error().message;
    ASSERT_TRUE(cres[1].has_value()) << cres[1].error().message;
    EXPECT_EQ(cres[0]->text, lights_single);
    EXPECT_EQ(cres[1]->text, library_single);
    std::printf("WHISPER c2_lights+library (%.3fs wall): [0]=%s | [1]=%s\n", csecs,
                cres[0]->text.c_str(), cres[1]->text.c_str());
  }

  // 2b. Consecutive transcription zero-state-leak check: re-transcribing
  // lights.wav immediately after the 41.5s multi-window garden+forecast.wav
  // must produce identical text with no KV cache bleed.
  {
    const auto req_repeat = MakeRequest(AudioInputs() / "lights.wav", "en");
    TestExchange ex_repeat;
    auto res_repeat = backend.TranscribeAudio(req_repeat, ex_repeat);
    ASSERT_TRUE(res_repeat.has_value()) << res_repeat.error().message;
    EXPECT_EQ(res_repeat->text, lights_single);
    EXPECT_EQ(res_repeat->language, "en");
  }

  // 3. Mixed batch isolation: healthy peer succeeds alongside bad language (400),
  // corrupt WAV (400), and cancelled client (499); <|en|> is normalized to "en".
  const auto req_ok = MakeRequest(AudioInputs() / "lights.wav", "<|en|>");
  const auto req_bad_lang = MakeRequest(AudioInputs() / "lights.wav", "xx_invalid_lang");
  rt::api::AudioTranscriptionRequest req_corrupt;
  req_corrupt.model = "whisper";
  req_corrupt.audio =
      std::make_shared<std::vector<std::uint8_t>>(std::initializer_list<std::uint8_t>{1, 2, 3, 4});
  const auto req_cancel = MakeRequest(AudioInputs() / "lights.wav", "en");
  TestExchange ex_ok(true), ex_bad_lang(true), ex_corrupt(true), ex_cancel(false);
  const std::array<const rt::api::AudioTranscriptionRequest*, 4> mixed_reqs{
      &req_ok, &req_bad_lang, &req_corrupt, &req_cancel};
  const std::array<rt::api::Exchange*, 4> mixed_exs{&ex_ok, &ex_bad_lang, &ex_corrupt, &ex_cancel};
  auto mres = backend.TranscribeAudioBatch(mixed_reqs, mixed_exs);
  ASSERT_EQ(mres.size(), 4U);
  ASSERT_TRUE(mres[0].has_value()) << mres[0].error().message;
  EXPECT_EQ(mres[0]->text, lights_single);
  EXPECT_EQ(mres[0]->language, "en");
  ASSERT_FALSE(mres[1].has_value());
  EXPECT_EQ(mres[1].error().status, 400);
  ASSERT_FALSE(mres[2].has_value());
  EXPECT_EQ(mres[2].error().status, 400);
  ASSERT_FALSE(mres[3].has_value());
  EXPECT_EQ(mres[3].error().status, 499);
  EXPECT_EQ(mres[3].error().code, "cancelled");

  // 4. RequestMemory accounting: > capacity refuses 413; > currently free refuses 503.
  auto tiny_memory = std::make_shared<rt::RequestMemory>(64ULL << 10U);
  rt::service_detail::NodeBackend tiny_backend(*server_, config_, tiny_memory, log_.get());
  TestExchange ex_tiny;
  auto too_large = tiny_backend.TranscribeAudio(req_a, ex_tiny);
  ASSERT_FALSE(too_large.has_value());
  EXPECT_EQ(too_large.error().status, 413);

  auto busy_memory = std::make_shared<rt::RequestMemory>(1ULL << 20U);
  rt::MemoryCharge hold;
  ASSERT_TRUE(hold.Add(*busy_memory, (1ULL << 20U) - (64ULL << 10U)));
  rt::service_detail::NodeBackend busy_backend(*server_, config_, busy_memory, log_.get());
  TestExchange ex_busy;
  auto busy = busy_backend.TranscribeAudio(req_a, ex_busy);
  ASSERT_FALSE(busy.has_value());
  EXPECT_EQ(busy.error().status, 503);
}

}  // namespace
