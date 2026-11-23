// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Real-weight GPU test for slice P6b:
// BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4
// imported as a four-stage speech composition (talker + predictor + codec +
// text_encoder) and served through EngineSpeech (/v1/audio/speech).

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
constexpr std::uint64_t kExecutionCap = 24ULL << 30U;
constexpr std::string_view kBreeze =
    "BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4";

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

class BreezeTtsGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const fs::path checkpoint = golden::DefaultPaths().archive / "hf" / std::string(kBreeze);
    if (!fs::exists(checkpoint / "config.json") ||
        !fs::exists(checkpoint / "audio_tokenizer" / "model.safetensors")) {
      GTEST_SKIP() << "Breeze-TTS-2 checkpoint not staged at " << checkpoint;
    }
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string tmpl = (root / "breeze-gpu-XXXXXX").string();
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
    entry.name = "breeze";
    entry.composition = last.substr(space + 1, 64);
    config_.models = {entry};
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    ASSERT_TRUE(started) << (started ? "" : started.error()) << "\n" << ReadFile(log_.get());
    speech_ = dynamic_cast<rt::EngineSpeech*>(server_->Find("breeze"));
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

TEST_F(BreezeTtsGpuTest, ColdStartSynthesisInstructionsRefusalsAndBatchIsolation) {
  EXPECT_EQ(speech_->sample_rate(), 24000U);
  const auto voices = speech_->speakers();
  EXPECT_EQ(voices.size(), 10U);
  EXPECT_NE(std::ranges::find(voices, "s0"), voices.end());
  EXPECT_NE(std::ranges::find(voices, "s9"), voices.end());

  auto memory = std::make_shared<rt::RequestMemory>(512ULL << 20U);
  rt::service_detail::NodeBackend backend(*server_, config_, memory, log_.get());

  // 1. Cold-start synthesis with default speaker s0.
  rt::api::AudioSpeechRequest req1;
  req1.model = "breeze";
  req1.input = "The quick brown fox jumps over the lazy dog.";
  req1.voice = "s0";
  req1.response_format = "wav";
  req1.temperature = 0.0F;
  req1.seed = 42;
  TestExchange ex1(true);
  const auto t0 = std::chrono::steady_clock::now();
  auto wav1 = backend.SynthesizeSpeech(req1, ex1);
  const auto t1 = std::chrono::steady_clock::now();
  ASSERT_TRUE(wav1.has_value()) << wav1.error().message;
  ASSERT_GT(wav1->size(), 44U);
  auto dec1 = llmp::chat::DecodeAudio(*wav1, 24000 * 60);
  ASSERT_TRUE(dec1.has_value()) << dec1.error();
  EXPECT_EQ(dec1->header.rate, 24000U);
  EXPECT_GT(dec1->mono.size(), 1920U * 5);
  EXPECT_EQ(dec1->mono.size() % 1920U, 0U);
  double sq = 0.0;
  float peak = 0.0F;
  for (float s : dec1->mono) {
    ASSERT_TRUE(std::isfinite(s));
    sq += static_cast<double>(s) * static_cast<double>(s);
    peak = std::max(peak, std::fabs(s));
  }
  const double rms = std::sqrt(sq / static_cast<double>(dec1->mono.size()));
  EXPECT_GT(rms, 0.005);
  EXPECT_LE(peak, 1.01F);
  const double sec1 = std::chrono::duration<double>(t1 - t0).count();
  std::printf("breeze s0 greedy: %zu samples (%.3fs audio) rms=%.5f peak=%.5f wall=%.3fs\n",
              dec1->mono.size(), static_cast<double>(dec1->mono.size()) / 24000.0, rms, peak, sec1);

  if (const char* dump = std::getenv("LLMP_BREEZE_DUMP_WAV");  // NOLINT(concurrency-mt-unsafe)
      dump != nullptr && *dump != '\0') {
    std::ofstream out(dump, std::ios::binary);
    out.write(reinterpret_cast<const char*>(wav1->data()),
              static_cast<std::streamsize>(wav1->size()));
  }

  // 2. Style instructions synthesis.
  rt::api::AudioSpeechRequest req_ins;
  req_ins.model = "breeze";
  req_ins.input = "Good morning.";
  req_ins.voice = "s0";
  req_ins.instructions = "Speak warmly and calmly.";
  req_ins.temperature = 0.0F;
  req_ins.response_format = "wav";
  TestExchange ex_ins(true);
  auto wav_ins = backend.SynthesizeSpeech(req_ins, ex_ins);
  ASSERT_TRUE(wav_ins.has_value()) << wav_ins.error().message;
  auto dec_ins = llmp::chat::DecodeAudio(*wav_ins, 24000 * 60);
  ASSERT_TRUE(dec_ins.has_value()) << dec_ins.error();
  EXPECT_GT(dec_ins->mono.size(), 1920U * 3);

  // 3. Honest 400 refusals.
  {
    rt::api::AudioSpeechRequest bad = req1;
    bad.voice = "nonexistent_voice";
    TestExchange ex(true);
    auto r = backend.SynthesizeSpeech(bad, ex);
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().status, 400);
  }
  {
    rt::api::AudioSpeechRequest bad = req1;
    bad.speed = 1.5F;
    TestExchange ex(true);
    auto r = backend.SynthesizeSpeech(bad, ex);
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().status, 400);
  }
  {
    rt::api::AudioSpeechRequest bad = req1;
    bad.stream = true;
    TestExchange ex(true);
    auto r = backend.SynthesizeSpeech(bad, ex);
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().status, 400);
  }
  {
    rt::api::AudioSpeechRequest bad = req1;
    bad.language = "fr";
    TestExchange ex(true);
    auto r = backend.SynthesizeSpeech(bad, ex);
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().status, 400);
  }

  // 4. RequestMemory 413 refusal during text encoding.
  {
    rt::RequestMemory tiny_mem(1024);
    auto prep = speech_->Prepare(req_ins, &tiny_mem);
    ASSERT_TRUE(prep.has_value()) << prep.error().message;
    auto resolved = speech_->ResolveVoice(*prep, [] { return true; }, &tiny_mem);
    ASSERT_FALSE(resolved.has_value());
    EXPECT_EQ(resolved.error().status, 413);
  }

  // 5. Mixed batch isolation: healthy + bad voice (400) + cancelled (499) + healthy (C2).
  rt::api::AudioSpeechRequest ok_a = req_ins;
  ok_a.input = "Hello world.";
  ok_a.instructions.reset();
  rt::api::AudioSpeechRequest bad_voice = ok_a;
  bad_voice.voice = "unknown_spk";
  rt::api::AudioSpeechRequest ok_b = ok_a;
  ok_b.input = "Testing two.";
  TestExchange ex_a(true), ex_bad(true), ex_cancel(false), ex_b(true);
  const std::array<const rt::api::AudioSpeechRequest*, 4> batch_reqs{&ok_a, &bad_voice, &ok_a,
                                                                     &ok_b};
  const std::array<rt::api::Exchange*, 4> batch_ex{&ex_a, &ex_bad, &ex_cancel, &ex_b};
  auto results = backend.SynthesizeSpeechBatch(batch_reqs, batch_ex);
  ASSERT_EQ(results.size(), 4U);
  ASSERT_TRUE(results[0].has_value()) << results[0].error().message;
  EXPECT_GT(results[0]->size(), 44U);
  ASSERT_FALSE(results[1].has_value());
  EXPECT_EQ(results[1].error().status, 400);
  ASSERT_FALSE(results[2].has_value());
  EXPECT_EQ(results[2].error().status, 499);
  ASSERT_TRUE(results[3].has_value()) << results[3].error().message;
  EXPECT_GT(results[3]->size(), 44U);
}

}  // namespace
