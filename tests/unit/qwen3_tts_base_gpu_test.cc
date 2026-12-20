// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3-TTS Base speaker encoder, voice cloning, and 1.7B variants end to end
// (slice P6a-Base):
//   - Qwen3-TTS-12Hz-0.6B-Base: ECAPA-TDNN speaker encoder, cold-start voice
//     cloning, voice-cache reuse, C2 batched cloning, RequestMemory refusal,
//     and missing-reference refusal.
//   - Qwen3-TTS-12Hz-1.7B-Base: 2048-dim speaker encoder + 2048->1024 code
//     predictor projection + end-to-end voice cloning.
//   - Qwen3-TTS-12Hz-1.7B-CustomVoice: predefined speaker + instructions.
//   - Qwen3-TTS-12Hz-1.7B-VoiceDesign: no predefined speaker + instructions.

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
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/media.h"
#include "cli/import.h"
#include "runtime/engine_pipeline.h"
#include "runtime/intake_limits.h"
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
constexpr std::uint64_t kExecutionCap = 12ULL << 30U;
constexpr std::size_t kSamplesPerFrame = 1920;
constexpr std::uint32_t kRate = 24000;

constexpr std::string_view kBase06B =
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base@5d83992436eae1d760afd27aff78a71d676296fc";
constexpr std::string_view kBase17B =
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base@fd4b254389122332181a7c3db7f27e918eec64e3";
constexpr std::string_view kCustom17B =
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice@0c0e3051f131929182e2c023b9537f8b1c68adfe";
constexpr std::string_view kDesign17B =
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign@5ecdb67327fd37bb2e042aab12ff7391903235d3";

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};

class WaitingExchange final : public rt::api::Exchange {
 public:
  explicit WaitingExchange(int calls = -1) : calls_(calls) {}
  bool Admit(const Admission&) override { return Continue(); }
  bool Next(rt::Phase, std::uint64_t) override { return Continue(); }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view) override { return true; }
  bool Continue() override {
    if (calls_ < 0) return true;
    if (calls_ == 0) return false;
    --calls_;
    return true;
  }

 private:
  int calls_;
};
std::string Read(std::FILE* f) {
  std::string text;
  std::rewind(f);
  std::array<char, 4096> buffer{};
  while (const auto n = std::fread(buffer.data(), 1, buffer.size(), f))
    text.append(buffer.data(), n);
  return text;
}
void WriteF32(const fs::path& path, std::span<const float> values) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));
}
std::vector<std::uint8_t> ReadFileBytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<std::uint8_t> out((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  return out;
}

// Deterministic 1.5-second 24 kHz harmonic reference WAV when no external
// reference WAV is supplied via LLMP_P6A_REF_WAV.
std::vector<std::uint8_t> MakeReferenceWav() {
  if (const char* env = std::getenv("LLMP_P6A_REF_WAV");  // NOLINT(concurrency-mt-unsafe)
      env != nullptr && *env != '\0' && fs::is_regular_file(env)) {
    return ReadFileBytes(env);
  }
  const std::size_t n = kRate * 3 / 2;  // 1.5 s
  std::vector<float> pcm(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / static_cast<double>(kRate);
    const double env = 0.5 * (1.0 - std::cos(2.0 * std::numbers::pi * t / 1.5));
    pcm[i] = static_cast<float>(env * (0.35 * std::sin(2.0 * std::numbers::pi * 180.0 * t) +
                                       0.20 * std::sin(2.0 * std::numbers::pi * 360.0 * t) +
                                       0.10 * std::sin(2.0 * std::numbers::pi * 720.0 * t)));
  }
  auto wav = llmp::base::EncodeWavPcm16(pcm, kRate, 1);
  EXPECT_TRUE(wav.has_value());
  return wav ? std::move(*wav) : std::vector<std::uint8_t>{};
}

struct SpeechHarness {
  fs::path scratch;
  cfg::RuntimeRoles roles;
  cfg::NodeConfig config;
  rt::ServingOptions options;
  std::unique_ptr<std::FILE, CloseFile> log;
  std::unique_ptr<rt::Server> server;
  rt::EngineSpeech* speech = nullptr;

  ~SpeechHarness() {
    server.reset();
    if (!scratch.empty()) {
      std::error_code ec;
      fs::remove_all(scratch, ec);
    }
  }
};

std::expected<std::unique_ptr<SpeechHarness>, std::string> LoadSpeechModel(
    std::string_view checkpoint_rel) {
  const fs::path checkpoint = golden::DefaultPaths().archive / "hf" / std::string(checkpoint_rel);
  if (!fs::is_directory(checkpoint))
    return std::unexpected("checkpoint not found: " + checkpoint.string());
  auto h = std::make_unique<SpeechHarness>();
  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = base != nullptr ? base : ::testing::TempDir();
  std::error_code ec;
  fs::create_directories(root, ec);
  std::string tmpl = (root / "qwen3-tts-base-XXXXXX").string();
  if (mkdtemp(tmpl.data()) == nullptr) return std::unexpected("mkdtemp failed");
  h->scratch = tmpl;
  const fs::path store = h->scratch / "store";
  h->roles.installed = store;
  h->roles.spill = h->scratch / "spill";
  h->roles.state = h->scratch / "state";
  for (const auto& p : {store, h->roles.spill, h->roles.state}) {
    if (!fs::create_directory(p) || chmod(p.c_str(), 0700) != 0)
      return std::unexpected("failed to create scratch dir: " + p.string());
  }
  const std::string source = checkpoint.string();
  const std::string store_text = store.string();
  const std::string codec = (checkpoint / "speech_tokenizer").string();
  const std::vector<std::string_view> args{source, "--store", store_text, "--speech-codec", codec};
  std::unique_ptr<std::FILE, CloseFile> out(std::tmpfile()), err(std::tmpfile());
  if (!out || !err) return std::unexpected("tmpfile failed");
  const int imported = llmp::cli::Import(args, out.get(), err.get());
  const std::string printed = Read(out.get());
  const std::string err_text = Read(err.get());
  if (imported != 0) return std::unexpected("import failed: " + printed + err_text);
  const auto line = printed.rfind('\n', printed.size() - 2);
  const auto last = printed.substr(line == std::string::npos ? 0 : line + 1);
  const auto space = last.find(' ');
  if (space == std::string::npos || last.size() < space + 65)
    return std::unexpected("import printed no composition id: " + printed);

  cfg::ModelEntry entry;
  entry.name = "speech";
  entry.composition = last.substr(space + 1, 64);
  entry.overrides["context"] = std::int64_t{2048};
  h->config.models = {entry};
  h->options.diagnostic_budget_cap_bytes = kExecutionCap;
  h->options.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
  h->log.reset(std::tmpfile());
  h->server = std::make_unique<rt::Server>(h->config, h->roles, h->options, h->log.get());
  if (auto started = h->server->Start(true); !started)
    return std::unexpected("Start failed: " + started.error() + "\n" + Read(h->log.get()));
  h->speech = dynamic_cast<rt::EngineSpeech*>(h->server->Find("speech"));
  if (h->speech == nullptr || !h->speech->serves())
    return std::unexpected("EngineSpeech does not serve: " +
                           (h->speech ? h->speech->why_not() : "null"));
  rt::SwapParts activation;
  if (auto active = h->server->Activate(*h->speech, activation); !active)
    return std::unexpected("Activate failed: " + active.error() + "\n" + Read(h->log.get()));
  return h;
}

void CheckWaveform(std::span<const float> wav) {
  ASSERT_FALSE(wav.empty());
  EXPECT_EQ(wav.size() % kSamplesPerFrame, 0U);
  for (const float v : wav) {
    ASSERT_TRUE(std::isfinite(v));
    ASSERT_GE(v, -1.0F);
    ASSERT_LE(v, 1.0F);
  }
}

TEST(Qwen3TtsBaseGpu, Base06BSpeakerEncoderAndVoiceCloning) {
  auto loaded = LoadSpeechModel(kBase06B);
  ASSERT_TRUE(loaded.has_value()) << loaded.error();
  auto& speech = *(*loaded)->speech;

  EXPECT_TRUE(speech.voices().CanClone(false));
  EXPECT_FALSE(speech.voices().CanClone(true));  // no reference codec bound yet
  EXPECT_TRUE(speech.speakers().empty());

  // 1. Missing reference_audio on Base is refused cleanly (400).
  {
    rt::api::AudioSpeechRequest req;
    req.model = "speech";
    req.input = "Hello world.";
    auto prep = speech.Prepare(req);
    ASSERT_FALSE(prep.has_value());
    EXPECT_EQ(prep.error().status, 400);
    EXPECT_EQ(prep.error().param, "reference_audio");
  }

  const auto ref_wav = MakeReferenceWav();
  ASSERT_FALSE(ref_wav.empty());

  // 2. RequestMemory refusal when budget is too small for decoded PCM.
  {
    rt::RequestMemory tiny_mem(64);
    rt::api::AudioSpeechRequest req;
    req.model = "speech";
    req.input = "Hello world.";
    req.reference_audio = ref_wav;
    auto prep = speech.Prepare(req, &tiny_mem);
    ASSERT_FALSE(prep.has_value());
    EXPECT_EQ(prep.error().status, 413);
  }

  // 3. Cold-start voice cloning + voice-cache population + bit-exact cache hit.
  rt::RequestMemory mem(128ULL << 20U);
  rt::api::AudioSpeechRequest req;
  req.model = "speech";
  req.input = "Good morning.";
  req.language = "english";
  req.temperature = 0.0F;  // greedy for deterministic comparison
  req.reference_audio = ref_wav;

  EXPECT_EQ(speech.voices().size(), 0U);
  auto prep1 = speech.Prepare(req, &mem);
  ASSERT_TRUE(prep1.has_value()) << prep1.error().message;
  ASSERT_TRUE(prep1->speaker_row.has_value());
  EXPECT_FALSE(prep1->reference_pcm.empty());

  const std::array<const rt::FrameInput*, 1> one{&*prep1};
  auto wav1 = speech.Synthesize(one, {}, &mem);
  ASSERT_TRUE(wav1.has_value()) << wav1.error();
  ASSERT_EQ(wav1->size(), 1U);
  CheckWaveform((*wav1)[0]);
  EXPECT_EQ(speech.voices().size(), 1U);
  EXPECT_GT(speech.voices().bytes(), 0U);

  // Extract the cached speaker embedding directly via Resolve (cache hit, no
  // extra GPU encode) and optionally dump for upstream comparison.
  auto decoded_ref = llmp::chat::DecodeAudio(ref_wav);
  ASSERT_TRUE(decoded_ref.has_value());
  auto cached_voice = speech.voices().Resolve(
      {.pcm = decoded_ref->mono, .sample_rate = decoded_ref->header.rate, .text = {}});
  ASSERT_TRUE(cached_voice.has_value()) << cached_voice.error().message;
  ASSERT_EQ((*cached_voice)->embedding.size(), 1024U);
  double norm_sq = 0.0;
  for (const float v : (*cached_voice)->embedding) {
    ASSERT_TRUE(std::isfinite(v));
    norm_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  EXPECT_GT(norm_sq, 0.01);

  if (const char* out_dir = std::getenv("LLMP_P6A_BASE_OUT");  // NOLINT(concurrency-mt-unsafe)
      out_dir != nullptr && *out_dir != '\0') {
    WriteF32(fs::path(out_dir) / "spk_0b6.f32", (*cached_voice)->embedding);
    WriteF32(fs::path(out_dir) / "clone_0b6.wav.f32", (*wav1)[0]);
  }

  // Second synthesis reuses the cached voice and reproduces bit-identically.
  auto prep2 = speech.Prepare(req, &mem);
  ASSERT_TRUE(prep2.has_value()) << prep2.error().message;
  const std::array<const rt::FrameInput*, 1> two{&*prep2};
  auto wav2 = speech.Synthesize(two, {}, &mem);
  ASSERT_TRUE(wav2.has_value()) << wav2.error();
  EXPECT_EQ(speech.voices().size(), 1U);
  EXPECT_EQ((*wav1)[0], (*wav2)[0]);

  // 4. Batched C2 cloning with the same reference audio.
  rt::api::AudioSpeechRequest req_b = req;
  req_b.input = "The weather is clear today.";
  auto prep_a = speech.Prepare(req, &mem);
  auto prep_b = speech.Prepare(req_b, &mem);
  ASSERT_TRUE(prep_a.has_value());
  ASSERT_TRUE(prep_b.has_value());
  const std::array<const rt::FrameInput*, 2> pair{&*prep_a, &*prep_b};
  auto wav_pair = speech.Synthesize(pair, {}, &mem);
  ASSERT_TRUE(wav_pair.has_value()) << wav_pair.error();
  ASSERT_EQ(wav_pair->size(), 2U);
  CheckWaveform((*wav_pair)[0]);
  CheckWaveform((*wav_pair)[1]);

  // 5. Per-request ResolveVoice error isolation & status fidelity:
  //    - cancelled request -> HTTP 499
  //    - over-budget mel/resample request -> HTTP 413
  //    - valid peer in the same batch still resolves cleanly.
  {
    auto p_cancel = speech.Prepare(req, &mem);
    auto p_oom = speech.Prepare(req, &mem);
    auto p_ok = speech.Prepare(req, &mem);
    ASSERT_TRUE(p_cancel.has_value() && p_oom.has_value() && p_ok.has_value());

    auto r_cancel = speech.ResolveVoice(*p_cancel, [] { return false; }, &mem);
    ASSERT_FALSE(r_cancel.has_value());
    EXPECT_EQ(r_cancel.error().status, 499);

    rt::RequestMemory tight(128);
    auto r_oom = speech.ResolveVoice(*p_oom, [] { return true; }, &tight);
    ASSERT_FALSE(r_oom.has_value());
    EXPECT_EQ(r_oom.error().status, 413);

    auto r_ok = speech.ResolveVoice(*p_ok, [] { return true; }, &mem);
    ASSERT_TRUE(r_ok.has_value()) << r_ok.error().message;
    EXPECT_EQ(p_ok->speaker_embedding.size(), 1024U);
  }
}

TEST(Qwen3TtsBaseGpu, Base17BSpeakerEncoderAndVoiceCloning) {
  auto loaded = LoadSpeechModel(kBase17B);
  ASSERT_TRUE(loaded.has_value()) << loaded.error();
  auto& speech = *(*loaded)->speech;

  EXPECT_TRUE(speech.voices().CanClone(false));
  const auto ref_wav = MakeReferenceWav();
  rt::RequestMemory mem(128ULL << 20U);
  rt::api::AudioSpeechRequest req;
  req.model = "speech";
  req.input = "Good morning.";
  req.language = "english";
  req.temperature = 0.0F;
  req.reference_audio = ref_wav;

  auto prep = speech.Prepare(req, &mem);
  ASSERT_TRUE(prep.has_value()) << prep.error().message;
  const std::array<const rt::FrameInput*, 1> batch{&*prep};
  auto wav = speech.Synthesize(batch, {}, &mem);
  ASSERT_TRUE(wav.has_value()) << wav.error();
  ASSERT_EQ(wav->size(), 1U);
  CheckWaveform((*wav)[0]);

  auto decoded_ref = llmp::chat::DecodeAudio(ref_wav);
  ASSERT_TRUE(decoded_ref.has_value());
  auto cached = speech.voices().Resolve(
      {.pcm = decoded_ref->mono, .sample_rate = decoded_ref->header.rate, .text = {}});
  ASSERT_TRUE(cached.has_value());
  ASSERT_EQ((*cached)->embedding.size(), 2048U);
  if (const char* out_dir = std::getenv("LLMP_P6A_BASE_OUT");  // NOLINT(concurrency-mt-unsafe)
      out_dir != nullptr && *out_dir != '\0') {
    WriteF32(fs::path(out_dir) / "spk_1b7.f32", (*cached)->embedding);
    WriteF32(fs::path(out_dir) / "clone_1b7.wav.f32", (*wav)[0]);
  }

  // Mixed-batch NodeBackend::SynthesizeSpeechBatch isolation test:
  //   0: valid cloning request -> 200 WAV
  //   1: missing reference_audio -> 400
  //   2: cancelled at ResolveVoice -> 499
  {
    auto backend_mem = std::make_shared<rt::RequestMemory>(128ULL << 20U, 128ULL << 20U);
    rt::service_detail::NodeBackend backend(*(*loaded)->server, (*loaded)->config, backend_mem,
                                            (*loaded)->log.get());
    rt::api::AudioSpeechRequest req_missing = req;
    req_missing.reference_audio.reset();
    WaitingExchange ex_ok, ex_missing, ex_cancel(2);
    const std::array<const rt::api::AudioSpeechRequest*, 3> reqs{&req, &req_missing, &req};
    const std::array<rt::api::Exchange*, 3> exs{&ex_ok, &ex_missing, &ex_cancel};
    auto res = backend.SynthesizeSpeechBatch(reqs, exs);
    ASSERT_EQ(res.size(), 3U);
    ASSERT_TRUE(res[0].has_value()) << res[0].error().message;
    EXPECT_FALSE(res[0]->empty());
    ASSERT_FALSE(res[1].has_value());
    EXPECT_EQ(res[1].error().status, 400);
    ASSERT_FALSE(res[2].has_value());
    EXPECT_EQ(res[2].error().status, 499);
  }
}

TEST(Qwen3TtsBaseGpu, CustomVoice17BWithInstructions) {
  auto loaded = LoadSpeechModel(kCustom17B);
  ASSERT_TRUE(loaded.has_value()) << loaded.error();
  auto& speech = *(*loaded)->speech;

  EXPECT_FALSE(speech.voices().CanClone(false));
  EXPECT_FALSE(speech.speakers().empty());

  rt::api::AudioSpeechRequest req;
  req.model = "speech";
  req.voice = "ryan";
  req.input = "Good morning.";
  req.language = "english";
  req.instructions = "Speak warmly and clearly.";
  req.temperature = 0.0F;

  auto prep = speech.Prepare(req);
  ASSERT_TRUE(prep.has_value()) << prep.error().message;
  const std::array<const rt::FrameInput*, 1> batch{&*prep};
  auto wav = speech.Synthesize(batch);
  ASSERT_TRUE(wav.has_value()) << wav.error();
  ASSERT_EQ(wav->size(), 1U);
  CheckWaveform((*wav)[0]);
}

TEST(Qwen3TtsBaseGpu, VoiceDesign17BWithInstructions) {
  auto loaded = LoadSpeechModel(kDesign17B);
  ASSERT_TRUE(loaded.has_value()) << loaded.error();
  auto& speech = *(*loaded)->speech;

  EXPECT_FALSE(speech.voices().CanClone(false));
  EXPECT_TRUE(speech.speakers().empty());

  rt::api::AudioSpeechRequest req;
  req.model = "speech";
  req.input = "Good morning.";
  req.language = "english";
  req.instructions = "A calm, warm male narrator voice.";
  req.temperature = 0.0F;

  auto prep = speech.Prepare(req);
  ASSERT_TRUE(prep.has_value()) << prep.error().message;
  const std::array<const rt::FrameInput*, 1> batch{&*prep};
  auto wav = speech.Synthesize(batch);
  ASSERT_TRUE(wav.has_value()) << wav.error();
  ASSERT_EQ(wav->size(), 1U);
  CheckWaveform((*wav)[0]);
}

}  // namespace
