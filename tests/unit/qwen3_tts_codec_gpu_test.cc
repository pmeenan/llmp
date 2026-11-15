// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Qwen3-TTS 12 Hz codec decoder (code2wav, slice P6a-1) on the GPU
// against qwen-tts (docs/experiments/m35-p6a-qwen3-tts, prereg.json, written
// before any native run, its SHA-256 printed first).
//
// The archived tokenizer checkpoint (Qwen/Qwen3-TTS-Tokenizer-12Hz) is
// imported here with `--component codec` (the qwen3_tts_codec mapping:
// spec/mappings/qwen3_tts_codec.cc) and its stored stage run alone over a
// request edge, the committed code clips (I32 [T, 16], a frame's codes
// contiguous) its input. The truth is qwen-tts 0.1.1's
// Qwen3TTSTokenizerV2Decoder.forward in F32 on CUDA (TF32 off) on the same
// weights; each clip's waveform is held to that truth within the
// reference's own reduced-precision spread there (its BF16 forward against
// its F32 one: the waveform SNR), alone and in a batch of the four clips.
// The log-mel distance is the generator's spread mode on the waveforms this
// test writes to $LLMP_P6A_OUT (README.md).
//
// Exact invariants: a clip decoded twice gives the same bytes, and a clip's
// bytes do not depend on its batch peer. Printed beside (not gating): each
// decode's time, warm, the median of 5, alone and as one batch of four.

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
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "artifact_writer.h"
#include "base/json.h"
#include "base/sha256.h"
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
constexpr std::uint64_t kExecutionCap = 32ULL << 30U;
constexpr std::string_view kExperiment = "m35-p6a-qwen3-tts";
constexpr std::string_view kTokenizer =
    "Qwen/Qwen3-TTS-Tokenizer-12Hz@7dd38ad4e9bad454aae9cd937d0cd577604fe229";
constexpr std::uint32_t kCodebooks = 16;
constexpr std::uint64_t kSamplesPerFrame = 1920;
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
fs::path Experiment() { return golden::DefaultPaths().experiments / kExperiment; }
// The standing truth on the Spark.
fs::path Standing() {
  return fs::path(llmp::test_support::StandingModelsDir()) / "references" / "m35-p6a" / "runs" /
         "f32cuda";
}

struct Clip {
  std::string name;
  std::vector<std::int32_t> codes;  // [T, 16]
  std::vector<float> truth;
  std::uint64_t frames = 0;
  double min_snr_db = 0;
};

// The pre-registered bounds (their SHA-256 printed first), the committed
// codes and the standing truth, checked to be the committed provenance's.
std::expected<std::vector<Clip>, std::string> LoadClips() {
  const auto prereg_path = Experiment() / "prereg.json";
  const std::string prereg_text = ReadBytes(prereg_path);
  if (prereg_text.empty()) return std::unexpected("no " + prereg_path.string());
  std::printf("prereg %s sha256 %s\n", prereg_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(prereg_text).Finish()).c_str());
  auto prereg = llmp::base::json::Parse(prereg_text);
  if (!prereg) return std::unexpected("prereg.json does not parse");
  const auto committed = Experiment() / "golden" / "decode-f32-cuda" / "provenance.json";
  const std::string want = ReadBytes(committed);
  if (want.empty() || want != ReadBytes(Standing() / "provenance.json"))
    return std::unexpected(std::format("{} is not the committed {}",
                                       (Standing() / "provenance.json").string(),
                                       committed.string()));
  auto provenance = llmp::base::json::Parse(want);
  if (!provenance) return std::unexpected("the truth's provenance does not parse");
  const auto outputs = provenance->root().find("outputs");
  const auto bounds = prereg->root().find("bounds");
  const auto clips = bounds ? bounds->find("clips") : std::nullopt;
  if (!outputs || !clips) return std::unexpected("provenance or prereg lacks its clips");
  std::vector<Clip> out;
  for (const auto& name : kClips) {
    Clip clip;
    clip.name = name;
    const auto bound = clips->find(name);
    const auto output = outputs->find(name + ".wav.f32");
    if (!bound || !output) return std::unexpected("no bound or truth for " + name);
    clip.frames = static_cast<std::uint64_t>(*bound->find("frames")->int64());
    clip.min_snr_db = *bound->find("min_snr_db")->float64();
    const std::string codes = ReadBytes(Experiment() / "inputs" / (name + ".codes.i32"));
    if (codes.size() != clip.frames * kCodebooks * 4) return std::unexpected("codes of " + name);
    clip.codes.resize(codes.size() / 4);
    std::memcpy(clip.codes.data(), codes.data(), codes.size());
    const std::string truth = ReadBytes(Standing() / (name + ".wav.f32"));
    if (llmp::base::ToHex(llmp::base::Sha256().Update(truth).Finish()) !=
            output->find("sha256")->string() ||
        truth.size() != clip.frames * kSamplesPerFrame * 4)
      return std::unexpected("the standing truth of " + name + " is not the provenance's");
    clip.truth.resize(truth.size() / 4);
    std::memcpy(clip.truth.data(), truth.data(), truth.size());
    out.push_back(std::move(clip));
  }
  return out;
}

rt::PipelineInput CodesInput(const Clip& clip) {
  rt::PipelineInput in;
  const auto raw = std::as_bytes(std::span(clip.codes));
  in.input.assign(raw.begin(), raw.end());
  in.input_rows = static_cast<std::uint32_t>(clip.codes.size());
  in.input_shape = llmp::components::SpatialShape{kCodebooks, clip.frames, 1, 1};
  return in;
}

double SnrDb(std::span<const float> ours, std::span<const float> truth) {
  double signal = 0, error = 0;
  for (std::size_t i = 0; i < truth.size(); ++i) {
    signal += double{truth[i]} * truth[i];
    const double d = double{ours[i]} - truth[i];
    error += d * d;
  }
  return error == 0 ? INFINITY : 10 * std::log10(signal / error);
}

class Qwen3TtsCodecGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    auto clips = LoadClips();
    ASSERT_TRUE(clips) << clips.error();
    clips_ = std::move(*clips);
    const fs::path checkpoint = golden::DefaultPaths().archive / "hf" / std::string(kTokenizer);
    ASSERT_TRUE(fs::exists(checkpoint / "model.safetensors")) << checkpoint;
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "qwen3-tts-codec-XXXXXX").string();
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
    const std::string source = checkpoint.string(), store = store_.string();
    const std::array<std::string_view, 5> args{source, "--store", store, "--component", "codec"};
    std::unique_ptr<std::FILE, CloseFile> out(std::tmpfile()), err(std::tmpfile());
    ASSERT_TRUE(out && err);
    const int imported = llmp::cli::Import(args, out.get(), err.get());
    const auto read = [](std::FILE* f) {
      std::string text;
      std::rewind(f);
      std::array<char, 4096> buffer{};
      while (const auto n = std::fread(buffer.data(), 1, buffer.size(), f))
        text.append(buffer.data(), n);
      return text;
    };
    const std::string printed = read(out.get());
    ASSERT_EQ(imported, 0) << read(err.get());
    const auto space = printed.find(' ');
    ASSERT_NE(space, std::string::npos) << printed;
    id_ = printed.substr(space + 1, 64);
    std::printf("imported %s: %s", source.c_str(), printed.c_str());
    auto artifact = rt::OpenInstalled(store_, id_);
    ASSERT_TRUE(artifact) << artifact.error();
    auto stored = sp::StoredSpec(*artifact);
    ASSERT_TRUE(stored) << stored.error();
    ASSERT_EQ(stored->stages.size(), 1U);
    auto stage = stored->stages.front();
    ASSERT_EQ(stage.role, sp::StageRole::kEncoder);
    sp::ModelSpec spec{.pipeline = sp::PipelineKind::kVideo, .stages = {stage}};
    spec.stages.front().artifact = 0;
    sp::Canonicalize(spec);
    ASSERT_TRUE(sp::Validate(spec)) << sp::Validate(spec).error();
    llmp::test::CompositionPlan composition;
    composition.architecture = "CodecDecoderFixture";
    composition.components = {{"codec", id_, artifact->model().architecture}};
    composition.spec = sp::ToJson(spec);
    const auto composed =
        llmp::test::Publish(store_, llmp::test::Render(composition)).filename().string();
    cfg::ModelEntry entry;
    entry.name = "codec";
    entry.composition = composed;
    config_.models = {entry};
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
  rt::EnginePipeline* Start() {
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    EXPECT_TRUE(started) << (started ? "" : started.error()) << "\n" << Log();
    if (!started) return nullptr;
    auto* pipeline = dynamic_cast<rt::EnginePipeline*>(server_->Find("codec"));
    EXPECT_NE(pipeline, nullptr);
    if (pipeline == nullptr) return nullptr;
    rt::SwapParts in;
    auto active = server_->Activate(*pipeline, in);
    EXPECT_TRUE(active) << (active ? "" : active.error());
    return active ? pipeline : nullptr;
  }
  std::expected<std::vector<std::vector<float>>, std::string> Decode(
      rt::EnginePipeline& pipeline, const std::vector<const Clip*>& clips) {
    std::vector<rt::PipelineInput> in;
    for (const auto* clip : clips) in.push_back(CodesInput(*clip));
    auto ran = pipeline.Run(in);
    if (!ran) return std::unexpected(ran.error() + "\n" + Log());
    if (ran->size() != clips.size()) return std::unexpected("not one waveform a clip");
    std::vector<std::vector<float>> out;
    for (auto& result : *ran) out.push_back(std::move(result.values));
    return out;
  }
  // The median of 5 timed decodes after 2 warm-up ones, in milliseconds.
  double Time(rt::EnginePipeline& pipeline, const std::vector<const Clip*>& clips) {
    std::vector<double> ms;
    for (int i = 0; i < 7; ++i) {
      const auto start = std::chrono::steady_clock::now();
      auto ran = Decode(pipeline, clips);
      const auto stop = std::chrono::steady_clock::now();
      EXPECT_TRUE(ran) << (ran ? "" : ran.error());
      if (i >= 2) ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    std::ranges::sort(ms);
    return ms[ms.size() / 2];
  }
  // Each waveform held to the pre-registered bounds; written to
  // $LLMP_P6A_OUT/<run>/<clip>.wav.f32 when set (the spread's input).
  void Check(const std::vector<const Clip*>& clips, const std::vector<std::vector<float>>& wavs,
             std::string_view run) {
    const char* dir = std::getenv("LLMP_P6A_OUT");  // NOLINT(concurrency-mt-unsafe)
    for (std::size_t i = 0; i < clips.size(); ++i) {
      const auto& clip = *clips[i];
      const auto& wav = wavs[i];
      SCOPED_TRACE(clip.name);
      ASSERT_EQ(wav.size(), clip.frames * kSamplesPerFrame);
      EXPECT_TRUE(std::ranges::all_of(wav, [](float x) { return x >= -1.0F && x <= 1.0F; }))
          << "a sample is not finite within [-1, 1]";
      double max_abs = 0;
      for (std::size_t s = 0; s < wav.size(); ++s)
        max_abs = std::max(max_abs, std::abs(double{wav[s]} - clip.truth[s]));
      const double snr = SnrDb(wav, clip.truth);
      std::printf("%s %s: %zu samples, snr %.2f dB (bound %.3f), max abs %.3e\n",
                  std::string(run).c_str(), clip.name.c_str(), wav.size(), snr, clip.min_snr_db,
                  max_abs);
      EXPECT_GE(snr, clip.min_snr_db);
      if (dir != nullptr && dir[0] != '\0') {
        const fs::path out = fs::path(dir) / run;
        std::error_code error;
        fs::create_directories(out, error);
        std::ofstream file(out / (clip.name + ".wav.f32"), std::ios::binary);
        file.write(reinterpret_cast<const char*>(wav.data()),
                   static_cast<std::streamsize>(wav.size() * sizeof(float)));
      }
    }
  }
  std::vector<Clip> clips_;
  fs::path scratch_, store_;
  std::string id_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
};

TEST_F(Qwen3TtsCodecGpu, DecodesTheClipsWithinTheReferencesPrecisionSpread) {
  auto* pipeline = Start();
  ASSERT_NE(pipeline, nullptr);
  std::vector<const Clip*> all;
  for (const auto& clip : clips_) {
    auto once = Decode(*pipeline, {&clip});
    ASSERT_TRUE(once) << once.error();
    Check({&clip}, *once, "llmp");
    auto twice = Decode(*pipeline, {&clip});
    ASSERT_TRUE(twice) << twice.error();
    ASSERT_EQ((*twice)[0].size(), (*once)[0].size());
    EXPECT_EQ(std::memcmp((*twice)[0].data(), (*once)[0].data(), (*once)[0].size() * 4), 0)
        << clip.name << " decoded twice differs";
    all.push_back(&clip);
  }
  auto batch = Decode(*pipeline, all);
  ASSERT_TRUE(batch) << batch.error();
  Check(all, *batch, "llmp-batch");
}

TEST_F(Qwen3TtsCodecGpu, AClipDoesNotDependOnItsBatchPeer) {
  auto* pipeline = Start();
  ASSERT_NE(pipeline, nullptr);
  // The tiny clip beside two peers of other content and length.
  std::vector<std::vector<float>> outputs;
  for (const auto* peer : {&clips_[1], &clips_[3]}) {
    auto ran = Decode(*pipeline, {&clips_[0], peer});
    ASSERT_TRUE(ran) << ran.error();
    outputs.push_back((*ran)[0]);
  }
  ASSERT_EQ(outputs[0].size(), outputs[1].size());
  EXPECT_EQ(std::memcmp(outputs[0].data(), outputs[1].data(), outputs[0].size() * 4), 0)
      << "a clip's waveform moved with its batch peer";
}

// The mapping refuses a decoder it does not implement: another hidden_act,
// attention_bias (no bias tensors are mapped) and a codebook count the
// source's tensors do not have. Each is the archived checkpoint with its
// decoder_config edited (the weights linked, never copied); the import fails
// and stores nothing.
TEST(Qwen3TtsCodecMapping, RefusesAnotherActivationBiasOrCodebookCount) {
  const fs::path checkpoint = golden::DefaultPaths().archive / "hf" / std::string(kTokenizer);
  ASSERT_TRUE(fs::exists(checkpoint / "model.safetensors")) << checkpoint;
  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = base != nullptr ? base : ::testing::TempDir();
  std::error_code error;
  fs::create_directories(root, error);
  std::string name = (root / "qwen3-tts-mapping-XXXXXX").string();
  ASSERT_NE(mkdtemp(name.data()), nullptr);
  const fs::path scratch = name;
  struct Edit {
    std::string_view from, to;
  };
  // The decoder_config precedes the encoder's, so the first match is its.
  const std::array<Edit, 4> edits{Edit{"\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\""},
                                  Edit{"\"attention_bias\": false", "\"attention_bias\": true"},
                                  Edit{"\"num_quantizers\": 16", "\"num_quantizers\": 15"},
                                  Edit{"\"num_quantizers\": 16", "\"num_quantizers\": 17"}};
  const std::string config = ReadBytes(checkpoint / "config.json");
  ASSERT_FALSE(config.empty());
  for (std::size_t i = 0; i < edits.size(); ++i) {
    SCOPED_TRACE(std::string(edits[i].to));
    const fs::path dir = scratch / std::format("source{}", i);
    ASSERT_TRUE(fs::create_directory(dir));
    for (const char* file : {"model.safetensors", "preprocessor_config.json"})
      fs::create_symlink(checkpoint / file, dir / file, error);
    std::string edited = config;
    const auto at = edited.find(edits[i].from);
    ASSERT_NE(at, std::string::npos);
    edited.replace(at, edits[i].from.size(), edits[i].to);
    {
      std::ofstream out(dir / "config.json", std::ios::binary);
      out << edited;
    }
    const fs::path store = scratch / std::format("store{}", i);
    ASSERT_TRUE(fs::create_directory(store));
    ASSERT_EQ(chmod(store.c_str(), 0700), 0);
    const std::string source = dir.string(), store_text = store.string();
    const std::array<std::string_view, 5> args{source, "--store", store_text, "--component",
                                               "codec"};
    std::unique_ptr<std::FILE, CloseFile> out(std::tmpfile()), err(std::tmpfile());
    ASSERT_TRUE(out && err);
    EXPECT_NE(llmp::cli::Import(args, out.get(), err.get()), 0)
        << "an unsupported decoder imported";
    EXPECT_GT(std::ftell(err.get()), 0) << "no reason printed";
  }
  fs::remove_all(scratch);
}

TEST_F(Qwen3TtsCodecGpu, ACodeOutsideItsCodebookIsRefused) {
  auto* pipeline = Start();
  ASSERT_NE(pipeline, nullptr);
  for (const std::int32_t bad : {2048, -1}) {
    Clip clip = clips_[0];
    clip.codes[5] = bad;
    auto ran = Decode(*pipeline, {&clip});
    ASSERT_FALSE(ran) << bad;
    EXPECT_NE(ran.error().find("outside its codebook"), std::string::npos) << ran.error();
  }
  auto good = Decode(*pipeline, {&clips_[0]});
  EXPECT_TRUE(good) << (good ? "" : good.error());
}

// A request whose codes are not [16, T] with T >= 1 is refused with an
// error, not decoded: a wrong codebook count (15 and 17 codebooks of the same
// frames) and no frames.
TEST_F(Qwen3TtsCodecGpu, ACodebookCountOrAnEmptyClipIsRefused) {
  auto* pipeline = Start();
  ASSERT_NE(pipeline, nullptr);
  const auto run = [&](std::uint64_t codebooks, std::uint64_t frames) {
    rt::PipelineInput in;
    const std::vector<std::int32_t> codes(codebooks * frames, 1);
    const auto raw = std::as_bytes(std::span(codes));
    in.input.assign(raw.begin(), raw.end());
    in.input_rows = static_cast<std::uint32_t>(codes.size());
    in.input_shape = llmp::components::SpatialShape{codebooks, frames, 1, 1};
    return pipeline->Run(std::span(&in, 1));
  };
  for (const auto& [codebooks, frames] :
       {std::pair<std::uint64_t, std::uint64_t>{15, 4}, {17, 4}, {kCodebooks, 0}}) {
    auto ran = run(codebooks, frames);
    ASSERT_FALSE(ran) << codebooks << " codebooks, " << frames << " frames";
    EXPECT_FALSE(ran.error().empty());
    std::printf("refused %llu x %llu: %s\n", static_cast<unsigned long long>(codebooks),
                static_cast<unsigned long long>(frames), ran.error().c_str());
  }
  auto good = Decode(*pipeline, {&clips_[0]});
  EXPECT_TRUE(good) << (good ? "" : good.error());
}

TEST_F(Qwen3TtsCodecGpu, DecodeTimes) {
  auto* pipeline = Start();
  ASSERT_NE(pipeline, nullptr);
  std::vector<const Clip*> all;
  for (const auto& clip : clips_) {
    std::printf("time c1 %s (%llu frames): %.3f ms\n", clip.name.c_str(),
                static_cast<unsigned long long>(clip.frames), Time(*pipeline, {&clip}));
    all.push_back(&clip);
  }
  std::printf("time batch of 4: %.3f ms\n", Time(*pipeline, all));
}

}  // namespace
