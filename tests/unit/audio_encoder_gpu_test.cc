// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Gemma 4 E4B's audio tower (gemma4a, slice P4) on the GPU against HF
// transformers (docs/experiments/m35-p4-audio, bounds-p4.json, written from
// the references before any native run, its SHA-256 printed first).
//
// The archived unsloth mmproj-BF16.gguf is imported here with `--component
// audio` (the clip_audio mapping: spec/mappings/audio_conformer.cc) and its
// stored stage run alone, one 30 s window an invocation, each window its own
// geometry. The truth is transformers' Gemma4AudioModel and audio
// Gemma4MultimodalEmbedder in F32 on the release's weights; each window's
// rows are held to that truth's own precision spread there (its BF16 forward
// against its F32 one: relative RMS and least row cosine, once):
//
// - the tower alone: fed the golden's own features;
// - the host path: our WAV decode and log-mel features of the same clip
//   (for the 24 kHz clips, our resampler to 16 kHz first; the truth's
//   16 kHz clip is soxr's of the same file), held to the same bound.
//
// Exact invariants: a window run twice gives the same bytes (bit-reproducible
// at a fixed composition), and a window's rows do not depend on what its
// batch peer holds (no cross-request leak). Printed beside (not gating):
// llama.cpp mtmd's rows against ours.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "artifact_writer.h"
#include "chat/audio.h"
#include "cli/import.h"
#include "runtime/audio_input.h"
#include "runtime/component_admission.h"
#include "runtime/engine_pipeline.h"
#include "runtime/serving.h"
#include "spec/spec.h"
#include "spec/stored.h"
#include "support/audio_golden.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace sp = llmp::spec;
namespace au = llmp::test_support::audio;
namespace chat = llmp::chat;

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
constexpr std::uint64_t kExecutionCap = 32ULL << 30U;
constexpr std::string_view kMmproj = "mmproj-BF16.gguf";
constexpr std::string_view kGgufRepo = "unsloth/gemma-4-E4B-it-GGUF";

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};

// Rows (WHCN [rows, 1, width, 1]: row t's channel c at t + rows c) as
// [rows, width].
std::vector<float> RowMajor(const std::vector<float>& planes, std::size_t width) {
  const std::size_t rows = planes.size() / width;
  std::vector<float> out(planes.size());
  for (std::size_t t = 0; t < rows; ++t)
    for (std::size_t c = 0; c < width; ++c) out[t * width + c] = planes[t + rows * c];
  return out;
}

rt::PipelineInput FeaturesInput(const std::vector<float>& features, std::uint32_t bins) {
  rt::PipelineInput in;
  const auto raw = std::as_bytes(std::span(features));
  in.input.assign(raw.begin(), raw.end());
  in.input_rows = static_cast<std::uint32_t>(features.size());
  in.input_shape = llmp::components::SpatialShape{bins, features.size() / bins, 1, 1};
  return in;
}

class AudioEncoderGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    auto mtmd = au::Standing("m35-p4-audio-mtmd", "audio_mtmd.safetensors");
    ASSERT_TRUE(mtmd) << mtmd.error();
    auto checkpoint = mtmd->checkpoint(kGgufRepo);
    ASSERT_TRUE(checkpoint) << checkpoint.error();
    auto tower = au::TowerSource((*checkpoint)->dir / kMmproj);
    ASSERT_TRUE(tower) << tower.error();
    mmproj_ = *tower;
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "audio-encoder-XXXXXX").string();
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
    // The importer: the clip_audio mapping, clamps read as parameters.
    const std::string source = mmproj_.string(), store = store_.string();
    const std::array<std::string_view, 5> args{source, "--store", store, "--component", "audio"};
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
    stage_ = stored->stages.front();
    ASSERT_EQ(stage_.role, sp::StageRole::kEncoder);
    sp::ModelSpec spec{.pipeline = sp::PipelineKind::kVideo, .stages = {stage_}};
    spec.stages.front().artifact = 0;
    sp::Canonicalize(spec);
    ASSERT_TRUE(sp::Validate(spec)) << sp::Validate(spec).error();
    llmp::test::CompositionPlan composition;
    composition.architecture = "AudioEncoderFixture";
    composition.components = {{"audio", id_, artifact->model().architecture}};
    composition.spec = sp::ToJson(spec);
    const auto composed =
        llmp::test::Publish(store_, llmp::test::Render(composition)).filename().string();
    cfg::ModelEntry entry;
    entry.name = "audio";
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
    auto* pipeline = dynamic_cast<rt::EnginePipeline*>(server_->Find("audio"));
    EXPECT_NE(pipeline, nullptr);
    if (pipeline == nullptr) return nullptr;
    rt::SwapParts in;
    auto active = server_->Activate(*pipeline, in);
    EXPECT_TRUE(active) << (active ? "" : active.error());
    return active ? pipeline : nullptr;
  }
  fs::path mmproj_, scratch_, store_;
  std::string id_;
  sp::Stage stage_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
};

TEST_F(AudioEncoderGpu, TowerMatchesTransformersWithinItsPrecisionSpread) {
  auto bounds = au::Bounds();
  ASSERT_TRUE(bounds) << bounds.error();
  ASSERT_EQ(bounds->root().find("format")->string(), "llmp-p4-bounds/1");
  const auto windows = *bounds->root().find("encoder")->find("windows");
  auto golden = au::Standing("m35-p4-audio-hf", "audio_hf.safetensors");
  ASSERT_TRUE(golden) << golden.error();
  auto mtmd = au::Standing("m35-p4-audio-mtmd", "audio_mtmd.safetensors");
  ASSERT_TRUE(mtmd) << mtmd.error();
  auto contract = rt::AudioInputOf(stage_);
  ASSERT_TRUE(contract) << contract.error();
  EXPECT_EQ(contract->mel.rate, 16000U);
  EXPECT_EQ(contract->mel.bins, 128U);
  EXPECT_EQ(contract->max_frames, 2999U);
  EXPECT_EQ(contract->media_begin, "<|audio>");
  EXPECT_EQ(contract->media_end, "<audio|>");
  auto* pipeline = Start();
  ASSERT_NE(pipeline, nullptr);
  const std::uint32_t bins = contract->mel.bins;
  const std::size_t width = 2560;
  const auto run_one =
      [&](const std::vector<float>& features) -> std::expected<std::vector<float>, std::string> {
    std::vector<rt::PipelineInput> in{FeaturesInput(features, bins)};
    auto ran = pipeline->Run(in);
    if (!ran) return std::unexpected(ran.error() + "\n" + Log());
    if (ran->size() != 1) return std::unexpected("not one output");
    return RowMajor((*ran)[0].values, width);
  };
  const auto& names = au::ClipNames();
  std::size_t mtmd_chunk = 0;
  for (std::size_t i = 0; i < names.size(); ++i) {
    auto samples = au::ClipSamples(names[i]);
    ASSERT_TRUE(samples) << samples.error();
    const auto parts = chat::AudioWindows(samples->size(), contract->mel);
    for (std::size_t w = 0; w < parts.size(); ++w) {
      const std::string key = std::format("{}#{}", names[i], w);
      SCOPED_TRACE(key);
      const auto bound = *windows.find(key);
      const double max_rel = *bound.find("rel_rms")->float64();
      const double min_cos = *bound.find("min_row_cosine")->float64();
      auto features = au::Floats(*golden, std::format("f32.features.{}.{}", i, w));
      auto truth = au::Floats(*golden, std::format("f32.embd.{}.{}", i, w));
      ASSERT_TRUE(features && truth);
      // The tower alone, on the golden's features.
      auto rows = run_one(*features);
      ASSERT_TRUE(rows) << rows.error();
      ASSERT_EQ(rows->size(), truth->size()) << "other rows";
      const auto alone = au::Compare(*rows, *truth, width);
      // The host path: our features of our decode.
      auto ours = chat::LogMelFeatures(
          std::span(*samples).subspan(parts[w].start, parts[w].end - parts[w].start),
          contract->mel);
      ASSERT_TRUE(ours) << ours.error();
      auto served = run_one(*ours);
      ASSERT_TRUE(served) << served.error();
      ASSERT_EQ(served->size(), truth->size());
      const auto path = au::Compare(*served, *truth, width);
      std::printf(
          "%s: %zu rows; tower vs transformers rel RMS %.4f, least cosine %.4f; host path "
          "%.4f, %.4f (bound %.4f, %.4f)\n",
          key.c_str(), truth->size() / width, alone.rel_rms, alone.min_cosine, path.rel_rms,
          path.min_cosine, max_rel, min_cos);
      EXPECT_LE(alone.rel_rms, max_rel);
      EXPECT_GE(alone.min_cosine, min_cos);
      EXPECT_LE(path.rel_rms, max_rel);
      EXPECT_GE(path.min_cosine, min_cos);
      // Bit-reproducible at a fixed composition.
      auto again = run_one(*features);
      ASSERT_TRUE(again) << again.error();
      EXPECT_EQ(std::memcmp(again->data(), rows->data(), rows->size() * sizeof(float)), 0)
          << "a window's second run differs";
      // Beside: llama.cpp mtmd's rows of the single-window clips.
      if (names[i].find('+') == std::string::npos) {
        if (auto theirs = au::Floats(*mtmd, std::format("auto.embd.{}", mtmd_chunk++));
            theirs && theirs->size() == rows->size()) {
          const auto s = au::Compare(*rows, *theirs, width);
          std::printf("%s: ours vs mtmd rel RMS %.4f, least cosine %.4f (beside)\n", key.c_str(),
                      s.rel_rms, s.min_cosine);
        }
      }
    }
  }
  // The 24 kHz clips through our resampler, against the truth of soxr's
  // 16 kHz clips of the same files, within the truth's own spread on the
  // resampling axis (v2, bounds-p4-resampled-v2.json: transformers' rows of
  // the clip resampled by soxr VHQ and HQ against the truth's; v1 held this
  // to the encoder's precision bound and failed, docs/experiments/
  // m35-p4-audio, "The resampled path").
  const auto v2_path = au::Experiment() / "bounds-p4-resampled-v2.json";
  const std::string v2_text = au::ReadBytes(v2_path);
  ASSERT_FALSE(v2_text.empty());
  std::printf("bounds %s sha256 %s\n", v2_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(v2_text).Finish()).c_str());
  auto v2 = llmp::base::json::Parse(v2_text);
  ASSERT_TRUE(v2.has_value());
  ASSERT_EQ(v2->root().find("format")->string(), "llmp-p4-resampled-bounds/2");
  const auto clips = *v2->root().find("clips");
  for (const auto& [source, index] : {std::pair{std::string("lights.24k.wav"), 0},
                                      std::pair{std::string("library.24k.wav"), 1}}) {
    SCOPED_TRACE(source);
    const auto bound = *clips.find(source)->find("bound");
    const double max_rel = *bound.find("rel_rms")->float64();
    const double min_cos = *bound.find("min_row_cosine")->float64();
    auto clip = au::Clip(source);
    ASSERT_TRUE(clip) << clip.error();
    auto resampled = chat::Resample(clip->mono, clip->header.rate, contract->mel.rate);
    ASSERT_TRUE(resampled) << resampled.error();
    auto features = chat::LogMelFeatures(*resampled, contract->mel);
    ASSERT_TRUE(features) << features.error();
    auto truth = au::Floats(*golden, std::format("f32.embd.{}.0", index));
    ASSERT_TRUE(truth);
    auto rows = run_one(*features);
    ASSERT_TRUE(rows) << rows.error();
    ASSERT_EQ(rows->size(), truth->size());
    const auto s = au::Compare(*rows, *truth, width);
    std::printf("%s resampled: rel RMS %.4f, least cosine %.4f (bound v2 %.4f, %.4f)\n",
                source.c_str(), s.rel_rms, s.min_cosine, max_rel, min_cos);
    EXPECT_LE(s.rel_rms, max_rel);
    EXPECT_GE(s.min_cosine, min_cos);
  }
}

// The imported tower is the approved one (runtime/approvals.cc
// "gemma-4-e4b-it-audio-bf16"): its sources, tensors, inventory and stored
// spec, which serving's encoder admission checks.
TEST_F(AudioEncoderGpu, TheImportedTowerIsTheApprovedOne) {
  auto artifact = rt::OpenInstalled(store_, id_);
  ASSERT_TRUE(artifact) << artifact.error();
  auto stored = sp::StoredSpec(*artifact);
  ASSERT_TRUE(stored) << stored.error();
  auto source = sp::SourceOf(*artifact);
  ASSERT_TRUE(source) << source.error();
  std::printf("architecture %s, tensors %zu, spec %s\n", artifact->model().architecture.c_str(),
              source->tensors.size(), llmp::base::ToHex(stored->Digest()).c_str());
  auto admitted = rt::ReadEncoderAdmission(*artifact);
  ASSERT_TRUE(admitted) << admitted.error();
}

TEST_F(AudioEncoderGpu, AWindowDoesNotDependOnItsBatchPeer) {
  auto golden = au::Standing("m35-p4-audio-hf", "audio_hf.safetensors");
  ASSERT_TRUE(golden) << golden.error();
  auto contract = rt::AudioInputOf(stage_);
  ASSERT_TRUE(contract) << contract.error();
  auto* pipeline = Start();
  ASSERT_NE(pipeline, nullptr);
  auto a = au::Floats(*golden, "f32.features.0.0");
  ASSERT_TRUE(a);
  // Two peers of the same geometry and other content: the lights clip's
  // features reversed in time, and silence's (log of the floor).
  std::vector<float> reversed(a->size()), quiet(a->size(), static_cast<float>(std::log(1e-3)));
  const std::size_t bins = contract->mel.bins, frames = a->size() / bins;
  for (std::size_t t = 0; t < frames; ++t)
    for (std::size_t b = 0; b < bins; ++b)
      reversed[t * bins + b] = (*a)[(frames - 1 - t) * bins + b];
  std::vector<std::vector<float>> outputs;
  for (const auto* peer : {&reversed, &quiet}) {
    std::vector<rt::PipelineInput> in{FeaturesInput(*a, contract->mel.bins),
                                      FeaturesInput(*peer, contract->mel.bins)};
    auto ran = pipeline->Run(in);
    ASSERT_TRUE(ran) << ran.error() << "\n" << Log();
    ASSERT_EQ(ran->size(), 2U);
    outputs.push_back((*ran)[0].values);
  }
  ASSERT_EQ(outputs[0].size(), outputs[1].size());
  EXPECT_EQ(std::memcmp(outputs[0].data(), outputs[1].data(), outputs[0].size() * sizeof(float)), 0)
      << "a window's rows moved with its batch peer";
}

// Qwen3-Omni AuT audio encoder (`qwen3_omni_audio`, Clef-Omni) GPU Q-gate
// against upstream PyTorch (`Qwen3OmniMoeAudioEncoder`), driven by env vars:
//   LLMP_QWEN3_OMNI_AUDIO_STORE: artifact store holding the imported tower
//   LLMP_QWEN3_OMNI_AUDIO_ID:    64-hex artifact ID of the audio tower
//   LLMP_QWEN3_OMNI_AUDIO_WAV:   path to a real WAV clip
//   LLMP_QWEN3_OMNI_AUDIO_REF:   optional path to raw F32 [rows, 2048] PyTorch ref
TEST(Qwen3OmniAudioGpu, MatchesUpstreamPyTorchAudioTower) {
  const char* store_env = std::getenv("LLMP_QWEN3_OMNI_AUDIO_STORE");
  const char* id_env = std::getenv("LLMP_QWEN3_OMNI_AUDIO_ID");
  const char* wav_env = std::getenv("LLMP_QWEN3_OMNI_AUDIO_WAV");
  if (store_env == nullptr || id_env == nullptr || wav_env == nullptr) {
    GTEST_SKIP() << "set LLMP_QWEN3_OMNI_AUDIO_{STORE,ID,WAV} to run Qwen3-Omni AuT GPU Q-gate";
  }
  const fs::path store(store_env);
  const std::string id(id_env);
  auto artifact = rt::OpenInstalled(store, id);
  ASSERT_TRUE(artifact) << artifact.error();
  auto stored = sp::StoredSpec(*artifact);
  ASSERT_TRUE(stored) << stored.error();
  ASSERT_EQ(stored->stages.size(), 1U);
  const sp::Stage stage = stored->stages.front();
  ASSERT_EQ(stage.role, sp::StageRole::kEncoder);
  auto contract = rt::AudioInputOf(stage);
  ASSERT_TRUE(contract) << contract.error();
  EXPECT_EQ(contract->mel.style, chat::MelStyle::kWhisperUnpadded);
  EXPECT_EQ(contract->media_begin, "<|audio_start|>");
  EXPECT_EQ(contract->media_end, "<|audio_end|>");

  // Read WAV bytes, decode, resample to 16 kHz, compute unpadded Whisper log-mel.
  std::unique_ptr<std::FILE, CloseFile> wf(std::fopen(wav_env, "rb"));
  ASSERT_NE(wf, nullptr) << "cannot open " << wav_env;
  std::vector<std::uint8_t> wav_bytes;
  std::array<std::uint8_t, 65536> buf{};
  while (const auto n = std::fread(buf.data(), 1, buf.size(), wf.get()))
    wav_bytes.insert(wav_bytes.end(), buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(n));
  auto decoded = chat::DecodeAudio(wav_bytes);
  ASSERT_TRUE(decoded) << decoded.error();
  auto resampled = chat::Resample(decoded->mono, decoded->header.rate, contract->mel.rate);
  ASSERT_TRUE(resampled) << resampled.error();
  auto features = chat::LogMelFeatures(*resampled, contract->mel);
  ASSERT_TRUE(features) << features.error();
  const std::size_t frames = features->size() / contract->mel.bins;
  std::printf("qwen3_omni_audio: wav=%s rate=%u->%u samples=%zu frames=%zu\n", wav_env,
              decoded->header.rate, contract->mel.rate, resampled->size(), frames);

  // Compose the standalone encoder stage in a temporary scratch store.
  const char* base = std::getenv("LLMP_TEST_SCRATCH");
  const fs::path root = base != nullptr ? base : ::testing::TempDir();
  std::error_code ec;
  fs::create_directories(root, ec);
  std::string tmp_name = (root / "qwen3-omni-aut-XXXXXX").string();
  ASSERT_NE(mkdtemp(tmp_name.data()), nullptr);
  const fs::path scratch(tmp_name);
  const fs::path run_store = scratch / "store";
  const fs::path spill = scratch / "spill";
  const fs::path state = scratch / "state";
  for (const auto& p : {run_store, spill, state}) {
    ASSERT_TRUE(fs::create_directory(p));
    ASSERT_EQ(chmod(p.c_str(), 0700), 0);
  }
  fs::create_directory_symlink(store / id, run_store / id);

  sp::ModelSpec spec{.pipeline = sp::PipelineKind::kVideo, .stages = {stage}};
  spec.stages.front().artifact = 0;
  sp::Canonicalize(spec);
  ASSERT_TRUE(sp::Validate(spec)) << sp::Validate(spec).error();
  llmp::test::CompositionPlan comp;
  comp.architecture = "Qwen3OmniAudioFixture";
  comp.components = {{"audio", id, artifact->model().architecture}};
  comp.spec = sp::ToJson(spec);
  const auto composed =
      llmp::test::Publish(run_store, llmp::test::Render(comp)).filename().string();

  cfg::NodeConfig config;
  cfg::ModelEntry entry;
  entry.name = "audio";
  entry.composition = composed;
  config.models = {entry};
  cfg::RuntimeRoles roles{};
  roles.installed = run_store;
  roles.spill = spill;
  roles.state = state;
  rt::ServingOptions opts;
  opts.diagnostic_budget_cap_bytes = kExecutionCap;
  opts.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
  std::unique_ptr<std::FILE, CloseFile> log_file(std::tmpfile());
  auto server = std::make_unique<rt::Server>(config, roles, opts, log_file.get());
  auto started = server->Start(true);
  ASSERT_TRUE(started) << started.error();
  auto* pipeline = dynamic_cast<rt::EnginePipeline*>(server->Find("audio"));
  ASSERT_NE(pipeline, nullptr);
  rt::SwapParts swap_in;
  auto activated = server->Activate(*pipeline, swap_in);
  ASSERT_TRUE(activated) << activated.error();

  std::vector<float> feats_to_run = *features;
  if (const char* fe_env = std::getenv("LLMP_QWEN3_OMNI_AUDIO_FEATS"); fe_env != nullptr) {
    std::unique_ptr<std::FILE, CloseFile> ff(std::fopen(fe_env, "rb"));
    ASSERT_NE(ff, nullptr) << "cannot open feats " << fe_env;
    std::vector<float> ref_f(features->size());
    const std::size_t got = std::fread(ref_f.data(), sizeof(float), ref_f.size(), ff.get());
    ASSERT_EQ(got, ref_f.size());
    const auto fstats = au::Compare(*features, ref_f, contract->mel.bins);
    std::printf("qwen3_omni_audio mel vs PyTorch: rel_rms=%.6f min_cos=%.6f\n", fstats.rel_rms,
                fstats.min_cosine);
    if (std::getenv("LLMP_QWEN3_OMNI_USE_REF_FEATS") != nullptr) feats_to_run = std::move(ref_f);
  }
  std::vector<rt::PipelineInput> in{FeaturesInput(feats_to_run, contract->mel.bins)};
  auto ran1 = pipeline->Run(in);
  ASSERT_TRUE(ran1) << ran1.error();
  ASSERT_EQ(ran1->size(), 1U);
  const std::uint64_t width = (*ran1)[0].shape.channels;
  const std::uint64_t rows = (*ran1)[0].shape.width;
  ASSERT_EQ(width, 2048U);
  ASSERT_GT(rows, 0U);
  const auto row_major = RowMajor((*ran1)[0].values, width);

  // Bit-reproducibility check.
  auto ran2 = pipeline->Run(in);
  ASSERT_TRUE(ran2) << ran2.error();
  EXPECT_EQ(std::memcmp((*ran1)[0].values.data(), (*ran2)[0].values.data(),
                        (*ran1)[0].values.size() * sizeof(float)),
            0)
      << "qwen3_omni_audio is not bit-reproducible";

  if (const char* ref_env = std::getenv("LLMP_QWEN3_OMNI_AUDIO_REF"); ref_env != nullptr) {
    std::unique_ptr<std::FILE, CloseFile> rf(std::fopen(ref_env, "rb"));
    ASSERT_NE(rf, nullptr) << "cannot open ref " << ref_env;
    std::vector<float> ref(row_major.size());
    const std::size_t got = std::fread(ref.data(), sizeof(float), ref.size(), rf.get());
    ASSERT_EQ(got, ref.size()) << "ref float count differs from native rows=" << rows
                               << " width=" << width;
    const auto stats = au::Compare(row_major, ref, width);
    std::printf("qwen3_omni_audio vs PyTorch (%s): rows=%llu width=%llu rel_rms=%.6f min_cos=%.6f\n",
                wav_env, static_cast<unsigned long long>(rows),
                static_cast<unsigned long long>(width), stats.rel_rms, stats.min_cosine);
    for (std::size_t r = 0; r < rows && stats.min_cosine < 0.999; ++r) {
      double dot = 0, na = 0, nb = 0;
      for (std::size_t c = 0; c < width; ++c) {
        const double a = row_major[r * width + c], b = ref[r * width + c];
        dot += a * b;
        na += a * a;
        nb += b * b;
      }
      const double cos = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
      if (r < 6 || r >= rows - 6 || cos < 0.99)
        std::printf("  row %2zu: cos=%.6f norm_llmp=%.4f norm_ref=%.4f\n", r, cos, std::sqrt(na),
                    std::sqrt(nb));
    }
    EXPECT_GE(stats.min_cosine, 0.999);
    EXPECT_LE(stats.rel_rms, 0.05);
  }

  ASSERT_TRUE(server->TearDown());
  fs::remove_all(scratch, ec);
}

}  // namespace
