// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Real-weight GPU test for slice P6c: hexgrad/Kokoro-82M@f3ff3571
// imported as a four-stage speech composition (predictor + acoustic + source +
// generator) and served through EngineSpeech (/v1/audio/speech).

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
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat/audio.h"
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
constexpr std::string_view kKokoro = "hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987";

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

std::string ReadFile(std::FILE* f) {
  std::string text;
  std::rewind(f);
  std::array<char, 4096> buffer{};
  while (const auto n = std::fread(buffer.data(), 1, buffer.size(), f))
    text.append(buffer.data(), n);
  return text;
}

class KokoroGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const fs::path checkpoint = golden::DefaultPaths().archive / "hf" / std::string(kKokoro);
    if (!fs::exists(checkpoint / "kokoro-v1_0.pth")) {
      GTEST_SKIP() << "Kokoro-82M checkpoint not staged at " << checkpoint;
    }
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string tmpl = (root / "kokoro-gpu-XXXXXX").string();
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
    entry.name = "kokoro";
    entry.composition = last.substr(space + 1, 64);
    config_.models = {entry};
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    ASSERT_TRUE(started) << (started ? "" : started.error()) << "\n" << ReadFile(log_.get());
    speech_ = dynamic_cast<rt::EngineSpeech*>(server_->Find("kokoro"));
    ASSERT_NE(speech_, nullptr);
    ASSERT_TRUE(speech_->serves()) << speech_->why_not();
    // Leave model cold so SynthesizeSpeech must activate on demand.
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
    if (!scratch_.empty()) {
      std::error_code ec;
      fs::remove_all(scratch_, ec);
    }
  }

  fs::path scratch_;
  cfg::RuntimeRoles roles_;
  cfg::NodeConfig config_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
  rt::EngineSpeech* speech_ = nullptr;
};

TEST_F(KokoroGpuTest, ColdStartSynthesisVoiceSpeedAndErrorIsolation) {
  EXPECT_EQ(speech_->sample_rate(), 24000U);
  const auto voices = speech_->speakers();
  EXPECT_GE(voices.size(), 50U);
  EXPECT_NE(std::ranges::find(voices, "af_heart"), voices.end());

  auto memory = std::make_shared<rt::RequestMemory>(512ULL << 20U);
  rt::service_detail::NodeBackend backend(*server_, config_, memory, log_.get());

  // 1. Cold-start synthesis at speed 1.0 with af_heart.
  rt::api::AudioSpeechRequest req1;
  req1.model = "kokoro";
  req1.input = "The quick brown fox jumps over the lazy dog.";
  req1.voice = "af_heart";
  req1.speed = 1.0F;
  req1.response_format = "wav";
  req1.seed = 12345;
  TestExchange ex1(true);
  const auto t0 = std::chrono::steady_clock::now();
  auto wav1 = backend.SynthesizeSpeech(req1, ex1);
  const auto t1 = std::chrono::steady_clock::now();
  ASSERT_TRUE(wav1.has_value()) << wav1.error().message;
  ASSERT_GT(wav1->size(), 44U);
  auto dec1 = llmp::chat::DecodeAudio(*wav1, 24000 * 30);
  ASSERT_TRUE(dec1.has_value()) << dec1.error();
  EXPECT_EQ(dec1->header.rate, 24000U);
  EXPECT_GT(dec1->mono.size(), 24000U);

  double rms1 = 0.0;
  for (float s : dec1->mono) {
    ASSERT_TRUE(std::isfinite(s));
    rms1 += static_cast<double>(s) * static_cast<double>(s);
  }
  rms1 = std::sqrt(rms1 / static_cast<double>(dec1->mono.size()));
  const double cold_s = std::chrono::duration<double>(t1 - t0).count();
  std::printf("kokoro af_heart speed=1.0: samples=%zu duration=%.3fs rms=%.5f wall=%.3fs\n",
              dec1->mono.size(), static_cast<double>(dec1->mono.size()) / 24000.0, rms1, cold_s);
  EXPECT_GT(rms1, 0.01) << "synthesized audio is near-silent";

  if (const char* dump = std::getenv("LLMP_KOKORO_DUMP_WAV");  // NOLINT(concurrency-mt-unsafe)
      dump != nullptr && dump[0] != '\0') {
    std::ofstream out(dump, std::ios::binary);
    out.write(reinterpret_cast<const char*>(wav1->data()),
              static_cast<std::streamsize>(wav1->size()));
  }

  // 2. Warm synthesis at speed 1.5 should be noticeably shorter.
  rt::api::AudioSpeechRequest req_fast = req1;
  req_fast.speed = 1.5F;
  TestExchange ex_fast(true);
  const auto t2 = std::chrono::steady_clock::now();
  auto wav_fast = backend.SynthesizeSpeech(req_fast, ex_fast);
  const auto t3 = std::chrono::steady_clock::now();
  ASSERT_TRUE(wav_fast.has_value()) << wav_fast.error().message;
  auto dec_fast = llmp::chat::DecodeAudio(*wav_fast, 24000 * 30);
  ASSERT_TRUE(dec_fast.has_value()) << dec_fast.error();
  std::printf("kokoro af_heart speed=1.5: samples=%zu duration=%.3fs wall=%.3fs\n",
              dec_fast->mono.size(), static_cast<double>(dec_fast->mono.size()) / 24000.0,
              std::chrono::duration<double>(t3 - t2).count());
  EXPECT_LT(dec_fast->mono.size(), dec1->mono.size());

  // 3. Batch with per-request error & mid-execution 499 cancellation isolation.
  // MidCancelExchange stays live during admission/prefill, then cancels once
  // synthesis starts calling Continue() inside SynthesizeKokoroBatch.
  class MidCancelExchange final : public rt::api::Exchange {
   public:
    explicit MidCancelExchange(int cancel_after) : cancel_after_(cancel_after) {}
    bool Admit(const Admission&) override { return true; }
    bool Next(rt::Phase, std::uint64_t) override { return true; }
    bool Reasoning(std::string_view) override { return true; }
    bool Content(std::string_view) override { return true; }
    bool Continue() override { return ++calls_ <= cancel_after_; }

   private:
    int cancel_after_ = 0;
    int calls_ = 0;
  };

  rt::api::AudioSpeechRequest req_gb;
  req_gb.model = "kokoro";
  req_gb.input = "Hello world, welcome to the runtime.";
  req_gb.voice = "bm_george";
  req_gb.response_format = "wav";
  req_gb.seed = 99;

  rt::api::AudioSpeechRequest req_bad_lang = req1;
  req_bad_lang.language = "fr";

  rt::api::AudioSpeechRequest req_bad_voice = req1;
  req_bad_voice.voice = "nonexistent_voice";

  rt::api::AudioSpeechRequest req_bad_speed = req1;
  req_bad_speed.speed = 5.0F;

  rt::api::AudioSpeechRequest req_mid_cancel = req1;

  TestExchange ex_gb(true), ex_bad_lang(true), ex_bad_voice(true), ex_bad_speed(true);
  // Allow pre-batch admission/drop_cancelled checks to pass, then cancel mid-synthesis.
  MidCancelExchange ex_mid_cancel(4);
  const std::array<const rt::api::AudioSpeechRequest*, 5> batch{
      &req_gb, &req_bad_lang, &req_bad_voice, &req_bad_speed, &req_mid_cancel};
  const std::array<rt::api::Exchange*, 5> exs{&ex_gb, &ex_bad_lang, &ex_bad_voice, &ex_bad_speed,
                                              &ex_mid_cancel};
  auto results = backend.SynthesizeSpeechBatch(batch, exs);
  ASSERT_EQ(results.size(), 5U);
  ASSERT_TRUE(results[0].has_value()) << results[0].error().message;
  EXPECT_GT(results[0]->size(), 44U);
  ASSERT_FALSE(results[1].has_value());
  EXPECT_EQ(results[1].error().status, 400);
  ASSERT_FALSE(results[2].has_value());
  EXPECT_EQ(results[2].error().status, 400);
  ASSERT_FALSE(results[3].has_value());
  EXPECT_EQ(results[3].error().status, 400);
  ASSERT_FALSE(results[4].has_value());
  EXPECT_EQ(results[4].error().status, 499);
}

}  // namespace
