// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Gemma 4 E4B served with its audio tower as one model (slice P4b; D-129's
// vision LLM with an audio encoder): chat `input_audio` and
// `/v1/audio/transcriptions` through the route's own path, and audio
// prompts batched beside text ones.
//
// The archived unsloth Q8_0 GGUF (the text decoder, slice F16e) and its
// mmproj-BF16.gguf (`--component audio`, slice P4a) are imported once into
// the suite's store. Every check here is functional or an exact invariant:
//
// - the model takes audio (and transcribes), and refuses images;
// - a clip renders as one span a 30 s window (<|audio>, its rows, <audio|>
//   each), its rows the encoder's for that window's frames, and the
//   response's `llmp.audio` reports the decode, the resample and the split;
// - a clip is decoded and answered on the serial path and in a cohort;
// - an audio prompt's answer does not depend on the text prompt batched
//   beside it (no cross-request leak; the same composition, other content);
// - a clip that cannot be decoded (FLAC) is refused with 400.
//
// The quality gates (teacher-forced scores and transcription WER against
// transformers, also on resampled input) are separate, pre-registered and
// wait on the E4B decoder's approval (docs/experiments/m35-p4-audio,
// "P4b").

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "base/media.h"
#include "chat/audio.h"
#include "chat/chat.h"
#include "cli/import.h"
#include "runtime/api.h"
#include "runtime/engine_vision.h"
#include "runtime/service_backend.h"
#include "runtime/service_request.h"
#include "runtime/serving.h"
#include "support/audio_golden.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace au = llmp::test_support::audio;
namespace chat = llmp::chat;

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
constexpr std::uint64_t kExecutionCap = 40ULL << 30U;
constexpr std::string_view kRepo = "unsloth/gemma-4-E4B-it-GGUF";

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};

class TestExchange final : public rt::api::Exchange {
 public:
  std::string content;
  bool Admit(const Admission&) override { return true; }
  bool Next(rt::Phase, std::uint64_t) override { return true; }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view text) override {
    content.append(text);
    return true;
  }
  bool Continue() override { return true; }
};

// A 16-bit mono WAV of `samples` at `rate`.
std::string Wav(const std::vector<float>& samples, std::uint32_t rate) {
  std::string out = "RIFF";
  const auto put = [&](std::uint32_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFFU));
  };
  const auto data = static_cast<std::uint32_t>(samples.size() * 2);
  put(36 + data, 4);
  out += "WAVEfmt ";
  put(16, 4);
  put(1, 2);
  put(1, 2);
  put(rate, 4);
  put(rate * 2, 4);
  put(2, 2);
  put(16, 2);
  out += "data";
  put(data, 4);
  for (const float s : samples) {
    const float c = std::clamp(s, -1.0F, 32767.0F / 32768.0F);
    put(static_cast<std::uint16_t>(static_cast<std::int16_t>(std::lround(c * 32768.0F))), 2);
  }
  return out;
}
chat::AudioPart Audio(std::string_view bytes) {
  const auto* data = reinterpret_cast<const std::uint8_t*>(bytes.data());
  return chat::AudioPart{
      .media_type = "audio/wav",
      .source = "data:audio/wav;base64," + llmp::base::Base64Encode(std::span(data, bytes.size()))};
}

// The suite's store: the two imports, once.
fs::path g_scratch, g_store;
std::string g_llm, g_encoder;
std::string g_unavailable;  // why the suite's inputs are missing, if they are

std::expected<std::string, std::string> Import(const fs::path& source, bool audio) {
  const std::string from = source.string(), store = g_store.string();
  std::vector<std::string_view> args{from, "--store", store};
  if (audio) {
    args.push_back("--component");
    args.push_back("audio");
  }
  std::unique_ptr<std::FILE, CloseFile> out(std::tmpfile()), err(std::tmpfile());
  const int rc = llmp::cli::Import(args, out.get(), err.get());
  const auto read = [](std::FILE* f) {
    std::string text;
    std::rewind(f);
    std::array<char, 4096> buffer{};
    while (const auto n = std::fread(buffer.data(), 1, buffer.size(), f))
      text.append(buffer.data(), n);
    return text;
  };
  if (rc != 0) return std::unexpected(read(err.get()));
  const std::string printed = read(out.get());
  const auto space = printed.find(' ');
  if (space == std::string::npos) return std::unexpected(printed);
  return printed.substr(space + 1, 64);
}

class AudioServingGpu : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "audio-serving-XXXXXX").string();
    if (mkdtemp(name.data()) == nullptr) {
      g_unavailable = "cannot create the suite's scratch under " + root.string();
      return;
    }
    g_scratch = name;
    g_store = g_scratch / "store";
    fs::create_directory(g_store);
    chmod(g_store.c_str(), 0700);
    auto mtmd = au::Standing("m35-p4-audio-mtmd", "audio_mtmd.safetensors");
    if (!mtmd) {
      g_unavailable = "no standing m35-p4-audio-mtmd reference: " + mtmd.error();
      return;
    }
    auto checkpoint = mtmd->checkpoint(kRepo);
    if (!checkpoint) {
      g_unavailable = "no staged checkpoint " + std::string(kRepo) + ": " + checkpoint.error();
      return;
    }
    auto tower = au::TowerSource((*checkpoint)->dir / "mmproj-BF16.gguf");
    if (!tower) return;
    auto encoder = Import(*tower, true);
    auto llm = Import((*checkpoint)->dir / "gemma-4-E4B-it-Q8_0.gguf", false);
    if (!encoder || !llm) {
      std::fprintf(stderr, "import failed: %s %s\n", encoder ? "" : encoder.error().c_str(),
                   llm ? "" : llm.error().c_str());
      return;
    }
    g_encoder = *encoder;
    g_llm = *llm;
    std::printf("imported encoder %s, llm %s\n", g_encoder.c_str(), g_llm.c_str());
  }
  static void TearDownTestSuite() {
    if (!g_scratch.empty()) fs::remove_all(g_scratch);
  }

  void SetUp() override {
    if (!g_unavailable.empty()) GTEST_SKIP() << g_unavailable;
    ASSERT_FALSE(g_llm.empty() || g_encoder.empty()) << "the suite's imports failed";
    std::string name = (g_scratch / "run-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    run_ = name;
    roles_.installed = g_store;
    roles_.spill = run_ / "spill";
    roles_.state = run_ / "state";
    for (const auto& path : {roles_.spill, roles_.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    cfg::ModelEntry llm;
    llm.name = "e4b";
    llm.artifact = g_llm;
    llm.encoders = {g_encoder};
    llm.overrides["context"] = std::int64_t{8192};
    config_.models = {llm};
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    ASSERT_TRUE(started) << started.error() << "\n" << Log();
    model_ = dynamic_cast<rt::VisionLlm*>(server_->Find("e4b"));
    ASSERT_NE(model_, nullptr);
    memory_ = std::make_shared<rt::RequestMemory>(4ULL << 30U, 4ULL << 30U);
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
    if (!run_.empty()) fs::remove_all(run_);
  }
  std::string Log() const {
    std::string text;
    std::rewind(log_.get());
    std::array<char, 4096> buffer{};
    while (const auto n = std::fread(buffer.data(), 1, buffer.size(), log_.get()))
      text.append(buffer.data(), n);
    return text;
  }
  static rt::api::ChatRequest Ask(std::vector<chat::MessagePart> parts, std::uint32_t max_tokens) {
    rt::api::ChatRequest request;
    request.model = "e4b";
    request.messages.push_back({.role = rt::api::Role::kUser,
                                .content = chat::Content(std::move(parts)),
                                .reasoning = std::nullopt});
    request.max_tokens = max_tokens;
    request.temperature = 0;
    request.sent = rt::api::ChatRequest::kSentTemperature;
    request.enable_thinking = false;
    return request;
  }
  static std::string ClipBytes(std::string_view name) {
    return au::ReadBytes(au::Experiment() / "inputs" / name);
  }

  // The cohort as the server drives it (vision_serving_gemma4_gpu_test's).
  struct Member {
    const rt::api::ChatRequest* request = nullptr;
    TestExchange* exchange = nullptr;
    std::unique_ptr<rt::api::CooperativeBackend::Work> work{};
    bool done = false;
    std::optional<std::expected<rt::api::Completion, rt::api::Error>> result{};
  };
  static void Drive(rt::service_detail::NodeBackend& backend, std::vector<Member>& members) {
    const auto retire = [&](Member& m) {
      auto retired = backend.Retire(*m.work);
      if (!retired.references_retired) std::abort();
      m.result = std::move(retired.result);
      m.done = true;
    };
    for (std::size_t step = 0; step < 8192; ++step) {
      for (auto& m : members) {
        if (m.work || m.done) continue;
        auto started = backend.Start({.options = *m.request}, *m.exchange);
        if (!started) {
          m.result = std::unexpected(started.error());
          m.done = true;
        } else if (*started) {
          m.work = std::move(*started);
        }
      }
      std::vector<rt::api::CooperativeBackend::Work*> owners;
      for (auto& m : members) {
        if (!m.work || m.done) continue;
        if (m.work->terminal()) {
          retire(m);
          continue;
        }
        owners.push_back(m.work.get());
      }
      if (std::ranges::all_of(members, [](const Member& m) { return m.done; })) return;
      if (owners.empty()) continue;
      const auto unit = backend.NextUnit(owners);
      const auto advanced = unit ? backend.Advance(owners)
                                 : std::expected<void, std::string>(std::unexpected(unit.error()));
      if (!advanced) {
        ADD_FAILURE() << advanced.error();
        for (auto& m : members)
          if (m.work && !m.done) {
            m.work->Cancel();
            retire(m);
          }
        return;
      }
    }
    ADD_FAILURE() << "the cohort did not finish";
  }

  // Two peers that each decode their whole bound (counting to twenty takes
  // more than 8 tokens) from prompts of one token length: the same
  // composition, other content.
  static constexpr const char* kPeerA = "Count from one to twenty in words.";
  static constexpr const char* kPeerB = "Count from one to twenty in French.";
  static constexpr const char* kRepeat = "Repeat the following passage word for word.\n\n";
  static constexpr const char* kPassage =
      "The harbor town wakes before the sun. Fishing boats leave the north pier at four, and "
      "the market hall opens its doors at six, when the first crates of mackerel and crab "
      "arrive on carts pulled by hand. By seven the bakery on Water Street has sold most of its "
      "rye loaves, and the ferry to the island makes its first crossing of the day. Children "
      "walk to the school on the hill along a path lined with stone walls and wild roses. In "
      "the afternoon the wind usually turns, and the sailing club launches its small boats "
      "from the slipway beside the lifeboat station. Visitors who stay the night can watch the "
      "lighthouse beam sweep across the bay, and on clear evenings the lights of the mainland "
      "glitter along the far shore. The town council meets on the first Tuesday of every "
      "month in the old customs house, where a museum on the ground floor tells the story of "
      "the herring trade that built the harbor two hundred years ago. Each summer a festival "
      "fills the quay with music, food stalls and boats decorated with flags, and thousands of "
      "visitors arrive on the morning trains. When autumn storms close the harbor, the fishermen "
      "mend their nets in the long sheds behind the fish market and wait for calmer seas.";
  void PeersOfOneLength(const rt::api::ChatRequest& a, const rt::api::ChatRequest& b) {
    TestExchange ea, eb;
    auto pa = rt::service_detail::PrepareChat(*model_, a, ea, *memory_);
    auto pb = rt::service_detail::PrepareChat(*model_, b, eb, *memory_);
    ASSERT_TRUE(pa && pb);
    ASSERT_EQ(pa->tokens().size(), pb->tokens().size()) << "the peers' prompts differ in length";
    ASSERT_NE(pa->tokens(), pb->tokens());
  }
  // The log's lines since `from` that say which reuse each prompt took
  // ("keeps N of M prompt tokens (kind)").
  void PrintReuses(std::size_t& from) const {
    const std::string log = Log();
    for (std::size_t at = from; at < log.size();) {
      std::size_t end = log.find('\n', at);
      if (end == std::string::npos) end = log.size();
      const std::string_view line(log.data() + at, end - at);
      if (line.find(" prompt tokens (") != std::string_view::npos)
        std::printf("  reuse: %.*s\n", static_cast<int>(line.size()), line.data());
      at = end + 1;
    }
    from = log.size();
  }
  // Cleared branches and no shared-prefix checkpoint: one fixed
  // composition (vision_serving_gpu_test's). Nothing to clear before the
  // model's first request (it is not resident yet).
  void ClearState() {
    while (model_->shared_prefix_checkpoints() > 0)
      (void)model_->DropOldestSharedPrefixCheckpoint();
    auto c0 = model_->branch(0);
    auto c1 = model_->branch(1);
    ASSERT_TRUE(c0 && c1);
    const std::array both{*c0, *c1};
    ASSERT_TRUE(server_->SelectRequestBranches(*model_, both));
    EXPECT_TRUE((*c0)->Clear());
    EXPECT_TRUE((*c1)->Clear());
    EXPECT_TRUE(server_->EndRequestBranches(*model_));
  }
  // `main` (and `peer`, if any) driven as one cohort: main's answer, both
  // printed with each prompt's reuse.
  std::string Cohort(rt::service_detail::NodeBackend& backend, const rt::api::ChatRequest& main,
                     const rt::api::ChatRequest* peer, const char* label, std::size_t& from) {
    TestExchange em, ep;
    std::vector<Member> members(peer != nullptr ? 2 : 1);
    members[0] = {.request = &main, .exchange = &em};
    if (peer != nullptr) members[1] = {.request = peer, .exchange = &ep};
    Drive(backend, members);
    for (const auto& m : members) {
      EXPECT_TRUE(m.result.has_value());
      if (m.result.has_value()) {
        EXPECT_TRUE(*m.result) << m.result->error().message << "\n" << Log();
      }
    }
    EXPECT_FALSE(em.content.empty());
    if (peer != nullptr) EXPECT_FALSE(ep.content.empty());
    std::printf("cohort %s: [%s]%s%s%s\n", label, em.content.c_str(),
                peer != nullptr ? " beside [" : "", peer != nullptr ? ep.content.c_str() : "",
                peer != nullptr ? "]" : "");
    PrintReuses(from);
    return em.content;
  }

  fs::path run_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
  rt::VisionLlm* model_ = nullptr;
  std::shared_ptr<rt::RequestMemory> memory_;
};

// One model with its audio encoder: audio windows of at most 750 rows of
// the LLM's width, <|audio> and <audio|> around each, causal as text.
TEST_F(AudioServingGpu, ServedAsOneModelWithItsAudioEncoder) {
  const auto& contract = model_->vision();
  EXPECT_TRUE(contract.audio);
  EXPECT_EQ(contract.rows, 750U);
  EXPECT_EQ(contract.width, 2560U);
  EXPECT_EQ(contract.begin, "<|audio>");
  EXPECT_EQ(contract.end, "<audio|>");
  EXPECT_EQ(contract.spans, rt::VisionSpans::kNone);
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto models = backend.Models();
  ASSERT_EQ(models.size(), 1U);
  EXPECT_FALSE(models[0].vision);  // it takes audio, and refuses images
  EXPECT_TRUE(models[0].audio);
  EXPECT_TRUE(models[0].transcription);
  // The wire (/v1/models): its modalities, and that it transcribes.
  const std::string listed = rt::api::ModelJson(models[0], 0);
  EXPECT_NE(listed.find(R"("input_modalities":["text","audio"])"), std::string::npos) << listed;
  // The `llmp` extension object leads with it (its artifact_id follows).
  EXPECT_NE(listed.find(R"("llmp":{"transcription":true,)"), std::string::npos) << listed;
  // Its instruction is the model's (its encoder's audio.input), the card's.
  EXPECT_TRUE(contract.audio_input.transcribe.starts_with("Transcribe the following speech"));
  EXPECT_TRUE(contract.audio_input.transcribe_before);
}

// N3: a request with one clip plans its windows once, however many
// consumers (the render, the fit, the media keys) read the plan.
TEST_F(AudioServingGpu, AClipIsPlannedOncePerRequest) {
  TestExchange exchange;
  const auto before = rt::AudioPlansMade();
  auto prompt = rt::service_detail::PrepareChat(
      *model_,
      Ask({Audio(ClipBytes("lights.wav")), chat::TextPart{.text = "Transcribe this audio."}}, 8),
      exchange, *memory_);
  ASSERT_TRUE(prompt) << prompt.error().message;
  ASSERT_EQ(prompt->audio_plans.size(), 1U);
  std::vector<rt::VisionImage> images;
  std::vector<std::vector<float>> rows;
  std::vector<rt::Llm::PromptMedia> media;
  rt::MemoryCharge charge;
  EXPECT_FALSE(
      rt::service_detail::FitChatImages(*model_, *prompt, *memory_, images, rows, media, charge));
  EXPECT_EQ(images.size(), prompt->audio_plans[0]->spans.size());
  const auto keyed = rt::service_detail::KeyedPromptTokens(*model_, *prompt, prompt->tokens());
  EXPECT_EQ(keyed.size(), prompt->tokens().size());
  EXPECT_EQ(rt::AudioPlansMade() - before, 1U);
}

// N3: two clips in one request are each planned once, their windows in
// order, and the media keys follow each window's digest.
TEST_F(AudioServingGpu, TwoClipsArePlannedOnceEachWithTheirOwnKeys) {
  TestExchange exchange;
  auto garden = au::ClipSamples("garden.wav+forecast.wav");
  ASSERT_TRUE(garden) << garden.error();
  const auto before = rt::AudioPlansMade();
  auto prompt = rt::service_detail::PrepareChat(
      *model_,
      Ask({Audio(ClipBytes("lights.wav")), Audio(Wav(*garden, 16000)),
           chat::TextPart{.text = "Transcribe."}},
          8),
      exchange, *memory_);
  ASSERT_TRUE(prompt) << prompt.error().message;
  ASSERT_EQ(prompt->audio_plans.size(), 2U);
  ASSERT_EQ(prompt->audio_plans[0]->spans.size(), 1U);
  ASSERT_EQ(prompt->audio_plans[1]->spans.size(), 2U);
  EXPECT_EQ(prompt->audio_plans[0]->spans[0].rows, 95U);
  EXPECT_EQ(prompt->audio_plans[1]->spans[0].rows, 750U);
  EXPECT_EQ(prompt->audio_plans[1]->spans[1].rows, 288U);
  ASSERT_EQ(prompt->media_first.size(), 3U);
  std::vector<rt::VisionImage> images;
  std::vector<std::vector<float>> rows;
  std::vector<rt::Llm::PromptMedia> media;
  rt::MemoryCharge charge;
  EXPECT_FALSE(
      rt::service_detail::FitChatImages(*model_, *prompt, *memory_, images, rows, media, charge));
  ASSERT_EQ(images.size(), 3U);
  const auto keyed = rt::service_detail::KeyedPromptTokens(*model_, *prompt, prompt->tokens());
  std::size_t window = 0;
  for (const auto& plan : prompt->audio_plans) {
    for (const auto& span : plan->spans) {
      EXPECT_EQ(images[window].digest, span.digest);
      for (std::uint32_t r = 0; r < span.rows; ++r)
        ASSERT_EQ(keyed[prompt->media_first[window] + r],
                  rt::Llm::MediaKey(span.digest, span.rows, r));
      ++window;
    }
  }
  EXPECT_EQ(rt::AudioPlansMade() - before, 2U);
}

// A clip's windows render as spans of their encoder rows; the report says
// what was decoded, resampled and split.
TEST_F(AudioServingGpu, AClipRendersOneSpanAWindowAndReportsItsFit) {
  TestExchange exchange;
  // Lights (3.8 s at 16 kHz): one window of 379 frames, 95 rows.
  auto one = rt::service_detail::PrepareChat(
      *model_,
      Ask({Audio(ClipBytes("lights.wav")), chat::TextPart{.text = "Transcribe this audio."}}, 8),
      exchange, *memory_);
  ASSERT_TRUE(one) << one.error().message;
  ASSERT_EQ(one->media_first.size(), 1U);
  std::printf("lights: %s\n", one->media_fit.c_str());
  EXPECT_NE(one->media_fit.find(R"("windows":1,"rows":[95])"), std::string::npos) << one->media_fit;
  EXPECT_NE(one->media_fit.find(R"("resampled":null)"), std::string::npos) << one->media_fit;
  // Its 24 kHz original: resampled to 16 kHz first, the same rows.
  auto resampled = rt::service_detail::PrepareChat(
      *model_, Ask({Audio(ClipBytes("lights.24k.wav")), chat::TextPart{.text = "Transcribe."}}, 8),
      exchange, *memory_);
  ASSERT_TRUE(resampled) << resampled.error().message;
  std::printf("lights.24k: %s\n", resampled->media_fit.c_str());
  EXPECT_NE(resampled->media_fit.find(R"("from":24000,"to":16000)"), std::string::npos)
      << resampled->media_fit;
  // Garden, silence and forecast (41.5 s): two windows, 750 and 288 rows,
  // each wrapped on its own or both in one, as the encoder states.
  auto garden = au::ClipSamples("garden.wav+forecast.wav");
  ASSERT_TRUE(garden) << garden.error();
  auto two = rt::service_detail::PrepareChat(
      *model_, Ask({Audio(Wav(*garden, 16000)), chat::TextPart{.text = "Transcribe."}}, 8),
      exchange, *memory_);
  ASSERT_TRUE(two) << two.error().message;
  ASSERT_EQ(two->media_first.size(), 2U);
  EXPECT_NE(two->media_fit.find(R"("windows":2,"rows":[750,288])"), std::string::npos)
      << two->media_fit;
  const auto begin = model_->tokenizer().Find("<|audio>");
  const auto end = model_->tokenizer().Find("<audio|>");
  ASSERT_TRUE(begin && end);
  const auto tokens = two->tokens();
  EXPECT_EQ(tokens[two->media_first[0] - 1], *begin);
  EXPECT_EQ(tokens[two->media_first[1] + 288], *end);
  if (model_->vision().audio_input.wrap_clip) {
    EXPECT_EQ(two->media_first[1], two->media_first[0] + 750);  // back to back
  } else {
    EXPECT_EQ(tokens[two->media_first[0] + 750], *end);
    EXPECT_EQ(tokens[two->media_first[1] - 1], *begin);
  }
}

TEST_F(AudioServingGpu, RefusesImagesAndAudioItCannotDecode) {
  TestExchange exchange;
  auto image = rt::service_detail::PrepareChat(
      *model_,
      Ask({chat::ImagePart{.media_type = "image/png", .source = "data:image/png;base64,iVBORw0K"},
           chat::TextPart{.text = "What is this?"}},
          8),
      exchange, *memory_);
  ASSERT_FALSE(image);
  EXPECT_EQ(image.error().status, 400);
  // A FLAC header with no frames: refused (by FFmpeg, which finds no samples,
  // in the media module; by name in the copyleft-disabled build).
  std::string flac = "fLaC";
  flac += std::string("\x00\x00\x00\x22", 4);
  flac.append(34, '\x00');
  flac[18] = '\x0F';  // a nonzero rate
  flac[20] = '\x40';
  flac[23] = '\x10';
  flac.append(64, '\x00');
  const auto* data = reinterpret_cast<const std::uint8_t*>(flac.data());
  auto refused = rt::service_detail::PrepareChat(
      *model_,
      Ask({chat::AudioPart{.media_type = "audio/flac",
                           .source = "data:audio/flac;base64," +
                                     llmp::base::Base64Encode(std::span(data, flac.size()))},
           chat::TextPart{.text = "Transcribe."}},
          8),
      exchange, *memory_);
  ASSERT_FALSE(refused);
  EXPECT_EQ(refused.error().status, 400) << refused.error().message;
}

// The serial route and /v1/audio/transcriptions answer a clip (functional:
// the answer's quality is the pre-registered WER gate's).
TEST_F(AudioServingGpu, ChatAndTranscriptionAnswerAClip) {
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  TestExchange exchange;
  auto done = backend.Complete(
      Ask({Audio(ClipBytes("lights.wav")), chat::TextPart{.text = "Transcribe this audio."}}, 48),
      exchange);
  ASSERT_TRUE(done) << done.error().message << "\n" << Log();
  EXPECT_GT(done->completion_tokens, 0U);
  EXPECT_NE(done->media_fit.find("\"audio\":["), std::string::npos);
  std::printf("chat: %s\n", exchange.content.c_str());
  rt::api::AudioTranscriptionRequest request;
  request.model = "e4b";
  const std::string bytes = ClipBytes("library.24k.wav");
  request.audio = std::make_shared<const std::vector<std::uint8_t>>(bytes.begin(), bytes.end());
  TestExchange route;
  auto text = backend.TranscribeAudio(request, route);
  ASSERT_TRUE(text) << text.error().message << "\n" << Log();
  EXPECT_FALSE(text->text.empty());
  EXPECT_NEAR(text->duration, 9.175, 1e-3);
  const auto [type, body] = rt::api::FormatAudioTranscriptionResponse(request, *text);
  EXPECT_EQ(type, "application/json");
  EXPECT_NE(body.find(R"("llmp":{"audio":[)"), std::string::npos) << body;
  std::printf("transcription: %s\n", body.c_str());
  // Not an audio model's route: refused before decoding.
  request.model = "nope";
  EXPECT_FALSE(backend.TranscribeAudio(request, route));
}

// An audio prompt batched beside a text prompt: both answered, and, at one
// fixed composition (cleared branches, no shared-prefix checkpoint), the
// audio prompt's answer bit-equal on a repeat and beside a text peer of
// the same length but other content (no cross-request leak). The run in
// between re-sends the audio prompt unchanged (a regenerate): it restores
// its own branch's turn checkpoint (243 of its 246 tokens) and prefills
// only the 3-row tail, joined with the peer's prefill; the peer restores
// the shared `<bos>` checkpoint. That run is printed with each prompt's
// reuse, not gated here: its answer's quality is the pre-registered gates'
// (bounds-p4b2.json's regenerate case). Review B1's runs
// (TheRestoreIsDiagnosed) found its truncated answer on fresh prefills
// too: it follows the step composition, not the restore.
TEST_F(AudioServingGpu, AudioPromptsBatchWithTextPromptsWithoutLeaking) {
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto audio =
      Ask({Audio(ClipBytes("library.wav")), chat::TextPart{.text = "Transcribe this audio."}}, 32);
  const auto peer_a = Ask({chat::TextPart{.text = kPeerA}}, 8);
  const auto peer_b = Ask({chat::TextPart{.text = kPeerB}}, 8);
  ASSERT_NO_FATAL_FAILURE(PeersOfOneLength(peer_a, peer_b));
  std::size_t from = 0;
  const std::string first = Cohort(backend, audio, &peer_a, "fresh", from);
  const std::string regenerated = Cohort(backend, audio, &peer_b, "regenerated", from);
  std::printf("regenerated run: answer %s\n", regenerated == first ? "equal" : "differs");
  ClearState();
  EXPECT_EQ(Cohort(backend, audio, &peer_a, "fixed", from), first)
      << "one cohort composition answered two ways";
  ClearState();
  EXPECT_EQ(Cohort(backend, audio, &peer_b, "fixed", from), first)
      << "the audio prompt's answer moved with its peer's content";
  EXPECT_TRUE(backend.healthy()) << backend.failure();
}

// Review B1's discriminating runs (printed: the gate on a restored turn is
// the pre-registered score/WER gates' regenerate case). A regenerate of the
// audio prompt alone (serially, and in a cohort of one: a turn-checkpoint
// restore without a joined step), and the same joined regenerate with a
// text-only prompt of about 250 tokens in place of the clip. If the text
// prompt also loses its answer's opening, the restore is generic.
TEST_F(AudioServingGpu, TheRestoreIsDiagnosed) {
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto audio =
      Ask({Audio(ClipBytes("library.wav")), chat::TextPart{.text = "Transcribe this audio."}}, 32);
  const auto text = Ask({chat::TextPart{.text = std::string(kRepeat) + kPassage}}, 32);
  const auto peer_a = Ask({chat::TextPart{.text = kPeerA}}, 8);
  const auto peer_b = Ask({chat::TextPart{.text = kPeerB}}, 8);
  ASSERT_NO_FATAL_FAILURE(PeersOfOneLength(peer_a, peer_b));
  {
    TestExchange e;
    auto prepared = rt::service_detail::PrepareChat(*model_, text, e, *memory_);
    ASSERT_TRUE(prepared) << prepared.error().message;
    std::printf("text prompt: %zu tokens\n", prepared->tokens().size());
  }
  std::size_t from = 0;
  const auto report = [](const char* what, const std::string& a, const std::string& b) {
    std::printf("%s: regenerated answer %s\n", what, a == b ? "equal" : "differs");
  };
  // 1. Serially (SerialChat), audio alone, twice.
  {
    const auto serial = [&](const char* label) {
      TestExchange e;
      auto done = backend.Complete(audio, e);
      EXPECT_TRUE(done) << (done ? "" : done.error().message);
      std::printf("serial %s: [%s]\n", label, e.content.c_str());
      PrintReuses(from);
      return e.content;
    };
    const std::string a = serial("fresh");
    report("serial audio alone", a, serial("regenerated"));
  }
  // 2. A cohort of one, audio alone, twice.
  ClearState();
  {
    const std::string a = Cohort(backend, audio, nullptr, "fresh", from);
    report("cohort audio alone", a, Cohort(backend, audio, nullptr, "regenerated", from));
  }
  // 3. The text prompt, joined with a peer, as the batching test's audio.
  ClearState();
  {
    const std::string a = Cohort(backend, text, &peer_a, "fresh", from);
    report("joined text", a, Cohort(backend, text, &peer_b, "regenerated", from));
  }
  // 4. The batching test's audio case again, for its reuse lines.
  ClearState();
  {
    const std::string a = Cohort(backend, audio, &peer_a, "fresh", from);
    report("joined audio", a, Cohort(backend, audio, &peer_b, "regenerated", from));
  }
  // 5. Nothing reused, alone and then joined: the first B1 runs found the
  // audio prompt's fresh answer to part between these compositions.
  for (const auto* prompt : {&audio, &text}) {
    const char* what = prompt == &audio ? "audio" : "text";
    ClearState();
    const std::string alone = Cohort(backend, *prompt, nullptr, "fresh alone", from);
    ClearState();
    const std::string joined = Cohort(backend, *prompt, &peer_a, "fresh joined", from);
    std::printf("%s fresh: alone and joined %s\n", what, alone == joined ? "equal" : "differ");
  }
  EXPECT_TRUE(backend.healthy()) << backend.failure();
}

}  // namespace
