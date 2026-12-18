// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Slice P4b's quality gates for Gemma 4 E4B with its audio tower, against
// HF transformers' whole model (docs/experiments/m35-p4-audio, "P4b";
// bounds-p4b.json, written from the references before any native run, its
// SHA-256 printed first):
//
// - scores: each clip's ground-truth transcript teacher-forced as the
//   assistant's answer, through the chat route's own path (PrepareChat,
//   FitChatImages, VisionLlm::Encode, an injected-rows prompt of each
//   answer position's prefix), with the BF16 GGUF decoder (the release's
//   own weights), against transformers in F32, within transformers' own
//   BF16-vs-F32 spread on that input: mean |Δnll| and top-1 agreement;
// - transcription: the greedy transcript of that prompt with the Q8_0
//   decoder through the cohort, its WER against the clip's ground truth
//   within the worse of transformers' F32 and BF16 WERs plus their own
//   WER apart;
// - both on the four 16 kHz clips and, the deciding gate for resampled
//   input, on lights and library at 24, 44.1 and 48 kHz (our resampler;
//   transformers on the reference pipeline's soxr HQ of the same file).
//
// bounds-p4b2.json (review S1/S2, pre-registered the same way): the route's
// own prompt (the model card's ASR prompt, before the clip), its scores
// fresh and from a restored turn, the route's transcript fresh, regenerated
// (alone and joined) and batched, a follow-up turn, and the 41.5 s clip's
// wrap chosen by WER against llama.cpp mtmd's.
//
// They count on a tree with X3's GGML patch 0017 (E4B approved).

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "base/sha256.h"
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
namespace json = llmp::base::json;

// At most this budget, and within the node's measured one (D-102).
constexpr std::uint64_t kExecutionCap = 64ULL << 30U;
constexpr std::string_view kRepo = "unsloth/gemma-4-E4B-it-GGUF";
constexpr std::string_view kInstruction = "Transcribe this audio.";
// Transformers' audio soft token (config.json audio_token_id), at each
// audio row of its rendering.
constexpr std::int32_t kAudioSoftToken = 258881;
// `<|turn>model\n`: the generation prompt the chat route renders after the
// conversation's last turn.
constexpr std::array<std::int32_t, 3> kGenerationPrompt{105, 4368, 107};
// The model card's ASR prompt (the clip_audio mapping's `transcribe`, and
// tools/reference/audio_gemma4_golden.py's CARD_ASR).
constexpr std::string_view kCard =
    "Transcribe the following speech segment in its original language. Follow these specific "
    "instructions for formatting the answer:\n* Only output the transcription, with no "
    "newlines.\n* When transcribing numbers, write the digits, i.e. write 1.7 and not one point "
    "seven, and write 3 instead of three.";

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

// Words for WER: lower case, letters, digits and apostrophes kept.
std::vector<std::string> Words(std::string_view text) {
  std::vector<std::string> out;
  std::string word;
  for (const char ch : text) {
    const auto c = static_cast<unsigned char>(ch);
    if (std::isalnum(c) || ch == '\'') {
      word.push_back(static_cast<char>(std::tolower(c)));
    } else if (!word.empty()) {
      out.push_back(std::move(word));
      word.clear();
    }
  }
  if (!word.empty()) out.push_back(std::move(word));
  return out;
}
// Word error rate of `hypothesis` against `reference`.
double Wer(std::string_view hypothesis, std::string_view reference) {
  const auto h = Words(hypothesis), r = Words(reference);
  if (r.empty()) return h.empty() ? 0.0 : 1.0;
  std::vector<std::size_t> prev(h.size() + 1), cur(h.size() + 1);
  for (std::size_t j = 0; j <= h.size(); ++j) prev[j] = j;
  for (std::size_t i = 1; i <= r.size(); ++i) {
    cur[0] = i;
    for (std::size_t j = 1; j <= h.size(); ++j)
      cur[j] =
          std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] == h[j - 1] ? 0 : 1)});
    std::swap(prev, cur);
  }
  return static_cast<double>(prev[h.size()]) / static_cast<double>(r.size());
}

chat::AudioPart Audio(std::string_view bytes) {
  const auto* data = reinterpret_cast<const std::uint8_t*>(bytes.data());
  return chat::AudioPart{
      .media_type = "audio/wav",
      .source = "data:audio/wav;base64," + llmp::base::Base64Encode(std::span(data, bytes.size()))};
}

fs::path g_scratch, g_store;
std::string g_encoder, g_bf16, g_q8;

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

// One gated input: the clip as the native side reads it (a committed WAV)
// and its reference run's index (the HF runs' input order).
struct Input {
  std::string file;   // inputs/<file>
  std::string truth;  // transcripts.json's name
  std::size_t index;  // the hf-transcribe runs' input index
};
const std::vector<Input>& Inputs() {
  static const std::vector<Input> inputs{
      {"lights.wav", "lights", 0},       {"library.wav", "library", 1},
      {"forecast.wav", "forecast", 2},   {"garden.wav", "garden", 3},
      {"lights.24k.wav", "lights", 4},   {"lights.44k.wav", "lights", 5},
      {"lights.48k.wav", "lights", 6},   {"library.24k.wav", "library", 7},
      {"library.44k.wav", "library", 8}, {"library.48k.wav", "library", 9}};
  return inputs;
}
// A resampled input (24, 44.1 or 48 kHz): its scores are gated by
// bounds-p4b3.json alone (the re-gate on quality), which superseded the
// first two pre-registrations' score bounds there (their bound held no
// resampler variance); those tests print their numbers.
bool Resampled(const Input& input) { return input.file.find("k.wav") != std::string::npos; }
std::string Truth(std::string_view name, std::string_view dir = "") {
  auto doc = json::Parse(au::ReadBytes(au::Experiment() / "inputs" / dir / "transcripts.json"));
  if (!doc) return {};
  const auto clips = *doc->root().find("clips");
  for (std::size_t i = 0; i < clips.size(); ++i)
    if (clips.at(i).find("name")->string() == name)
      return std::string(clips.at(i).find("text")->string());
  return {};
}

class AudioQualityGpu : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "audio-quality-XXXXXX").string();
    if (mkdtemp(name.data()) == nullptr) return;
    g_scratch = name;
    g_store = g_scratch / "store";
    fs::create_directory(g_store);
    chmod(g_store.c_str(), 0700);
    auto mtmd = au::Standing("m35-p4-audio-mtmd", "audio_mtmd.safetensors");
    if (!mtmd) return;
    auto checkpoint = mtmd->checkpoint(kRepo);
    if (!checkpoint) return;
    const fs::path dir = (*checkpoint)->dir;
    auto tower = au::TowerSource(dir / "mmproj-BF16.gguf");
    if (!tower) return;
    auto encoder = Import(*tower, true);
    auto bf16 = Import(dir / "gemma-4-E4B-it-BF16.gguf", false);
    auto q8 = Import(dir / "gemma-4-E4B-it-Q8_0.gguf", false);
    if (!encoder || !bf16 || !q8) return;
    g_encoder = *encoder;
    g_bf16 = *bf16;
    g_q8 = *q8;
    std::printf("imported encoder %s, bf16 %s, q8_0 %s\n", g_encoder.c_str(), g_bf16.c_str(),
                g_q8.c_str());
  }
  static void TearDownTestSuite() {
    if (!g_scratch.empty()) fs::remove_all(g_scratch);
  }
  void Start(const std::string& llm, std::optional<bool> wrap_clip = std::nullopt) {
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
    cfg::ModelEntry entry;
    entry.name = "e4b";
    entry.artifact = llm;
    entry.encoders = {g_encoder};
    entry.overrides["context"] = std::int64_t{4096};
    config_.models = {entry};
    // The ordinary (automatic) startup payment, under which the server
    // lowers the cap to its dynamic budget when the host has less free;
    // a prepaid startup takes the cap as given and refuses one above that
    // budget, which a busy host made this suite fail at Start (RE-126).
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_audio_wrap_clip = wrap_clip;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    ASSERT_TRUE(started) << started.error();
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
  static std::expected<json::Document, std::string> Bounds(std::string_view file) {
    const auto path = au::Experiment() / file;
    const std::string text = au::ReadBytes(path);
    if (text.empty()) return std::unexpected("no " + path.string());
    std::printf("bounds %s sha256 %s\n", path.c_str(),
                llmp::base::ToHex(llmp::base::Sha256().Update(text).Finish()).c_str());
    auto doc = json::Parse(text);
    if (!doc) return std::unexpected("bounds do not parse");
    return std::move(*doc);
  }
  static double Number(const json::Value& node, std::string_view name) {
    return *node.find(name)->float64();
  }

  // One user turn: the clip and the instruction, in the card's order (its
  // ASR prompt before the clip) or P4b's first (the short one after it).
  static std::vector<chat::MessagePart> Turn(std::string_view bytes, bool card) {
    std::vector<chat::MessagePart> parts;
    if (card) parts.push_back(chat::TextPart{.text = std::string(Card())});
    parts.push_back(Audio(bytes));
    if (!card) parts.push_back(chat::TextPart{.text = std::string(kInstruction)});
    return parts;
  }
  // The model's own instruction (its encoder's audio.input `transcribe`):
  // the card's prompt the gates were written from.
  static std::string_view Card() { return kCard; }

  // The teacher-forced score of `messages` (its last the assistant's
  // ground truth) against a golden's run `label`, index `index`: each
  // scored position's prefix, its last logits log-softmaxed in F64. Fresh,
  // each prefix prefilled whole; restored, the whole prompt first and then
  // each prefix from the longest down, every one restoring the prompt's
  // turn checkpoint and prefilling its tail (a regenerate's path).
  struct Scored {
    std::uint32_t n = 0, agree = 0;
    double mean = 0;
    std::size_t differ = 0;
  };
  std::expected<Scored, std::string> Score(const std::vector<rt::api::Message>& messages,
                                           const llmp::test_support::golden::TensorGolden& golden,
                                           std::string_view label, std::size_t index,
                                           bool restored) {
    auto ids = au::Floats(golden, std::format("{}.ids.{}", label, index));
    auto rows = au::Floats(golden, std::format("{}.score.{}", label, index));
    if (!ids || !rows) return std::unexpected("the golden lacks the input");
    rt::api::ChatRequest request;
    request.model = "e4b";
    request.enable_thinking = false;
    request.messages = messages;
    TestExchange exchange;
    auto prompt = rt::service_detail::PrepareChat(*model_, request, exchange, *memory_);
    if (!prompt) return std::unexpected(prompt.error().message);
    const auto tokens = prompt->tokens();
    Scored out;
    std::vector<rt::VisionImage> images;
    std::vector<std::vector<float>> encoded_rows;
    std::vector<rt::Llm::PromptMedia> media;
    rt::MemoryCharge charge;
    if (auto refused = rt::service_detail::FitChatImages(*model_, *prompt, *memory_, images,
                                                         encoded_rows, media, charge))
      return std::unexpected(refused->message);
    std::vector<const rt::VisionImage*> views;
    for (const auto& image : images) views.push_back(&image);
    auto encoded = model_->Encode(views);
    if (!encoded) return std::unexpected(encoded.error());
    for (std::size_t i = 0; i < encoded_rows.size(); ++i)
      std::ranges::copy((*encoded)[i], encoded_rows[i].begin());
    // The rendering against transformers' over its length: at our media
    // rows (our placeholder) transformers' audio soft token, every other
    // token equal. Ours goes on past its end with the generation prompt the
    // chat route adds after the last turn (`<|turn>model\n`), which no
    // scored position reads; anything else there is a difference.
    const auto in_media = [&](std::size_t i) {
      return std::ranges::any_of(media, [&](const rt::Llm::PromptMedia& m) {
        return i >= m.first && i < std::size_t{m.first} + m.rows;
      });
    };
    const auto differs = [&](std::size_t i, std::int32_t want) {
      if (out.differ++ < 4)
        std::printf("  token %zu: ours %d, expected %d\n", i, i < tokens.size() ? tokens[i] : -1,
                    want);
    };
    if (tokens.size() < ids->size()) out.differ += ids->size() - tokens.size();
    for (std::size_t i = 0; i < ids->size() && i < tokens.size(); ++i) {
      const auto theirs = static_cast<std::int32_t>((*ids)[i]);
      if (in_media(i) ? theirs != kAudioSoftToken : theirs != tokens[i]) differs(i, theirs);
    }
    if (tokens.size() > ids->size()) {
      const std::span<const std::int32_t> tail(
          tokens.begin() + static_cast<std::ptrdiff_t>(ids->size()), tokens.end());
      if (!std::ranges::equal(tail, kGenerationPrompt))
        for (std::size_t k = 0; k < tail.size(); ++k)
          differs(ids->size() + k, k < kGenerationPrompt.size() ? kGenerationPrompt[k] : -1);
    }
    auto branch = model_->branch(0);
    if (!branch) return std::unexpected(branch.error());
    const std::array branches{*branch};
    const auto run = [&](std::size_t p,
                         bool fresh) -> std::expected<std::vector<float>, std::string> {
      if (!server_->SelectRequestBranches(*model_, branches)) return std::unexpected("no branch");
      if (fresh && !(*branch)->Clear()) return std::unexpected("no clear");
      auto begun = (*branch)->BeginMediaPrompt(std::span(tokens).first(p), media, 0, fresh);
      if (!begun) return std::unexpected(begun.error());
      auto& session = **begun;
      while (!session.done())
        if (auto step = session.Advance(); !step) return std::unexpected(step.error());
      std::vector<float> last(session.last().begin(), session.last().end());
      if (auto done = session.Finish(); !done) return std::unexpected(done.error());
      return last;
    };
    std::vector<std::size_t> order;
    for (std::size_t r = 0; r + 2 < rows->size(); r += 3) {
      const auto p = static_cast<std::size_t>((*rows)[r]);
      if (p != 0 && p <= tokens.size()) order.push_back(r);
    }
    if (order.empty()) return std::unexpected("no scored positions");
    if (restored) {
      // The whole prompt once (its turn checkpoints captured), then the
      // prefixes from the longest down: each shorter than the history.
      if (auto whole = run(tokens.size(), true); !whole) return std::unexpected(whole.error());
      std::ranges::reverse(order);
    }
    double sum = 0;
    for (const std::size_t r : order) {
      const auto p = static_cast<std::size_t>((*rows)[r]);
      const auto target = static_cast<std::int32_t>((*rows)[r + 1]);
      const double want = (*rows)[r + 2];
      auto last = run(p, !restored);
      if (!last) return std::unexpected(last.error());
      double most = -INFINITY;
      for (const float v : *last) most = std::max(most, double{v});
      double total = 0;
      for (const float v : *last) total += std::exp(double{v} - most);
      const double got = double{(*last)[static_cast<std::size_t>(target)]} - most - std::log(total);
      const auto argmax = std::ranges::max_element(*last) - last->begin();
      out.agree += argmax == target ? 1 : 0;
      sum += std::abs(got - want);
      ++out.n;
    }
    out.mean = sum / out.n;
    // The lease ends with the input: the next one's encoder geometry
    // installs outside it.
    if (auto ended = server_->EndRequestBranches(*model_); !ended)
      return std::unexpected(ended.error());
    return out;
  }

  // The cohort as the server drives it (audio_serving_gpu_test's).
  struct Member {
    const rt::api::ChatRequest* request = nullptr;
    TestExchange* exchange = nullptr;
    std::unique_ptr<rt::api::CooperativeBackend::Work> work = nullptr;
    std::optional<std::expected<rt::api::Completion, rt::api::Error>> result = std::nullopt;
    bool done = false;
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
  // `requests` as one cohort: each one's answer, as the transcription route
  // returns it (api::TranscriptText).
  std::vector<std::string> Cohort(rt::service_detail::NodeBackend& backend,
                                  const std::vector<const rt::api::ChatRequest*>& requests) {
    std::vector<TestExchange> exchanges(requests.size());
    std::vector<Member> members(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i)
      members[i] = {.request = requests[i], .exchange = &exchanges[i]};
    Drive(backend, members);
    std::vector<std::string> out;
    for (std::size_t i = 0; i < members.size(); ++i) {
      EXPECT_TRUE(members[i].result && *members[i].result)
          << (members[i].result && !*members[i].result ? members[i].result->error().message : "");
      out.push_back(rt::api::TranscriptText(exchanges[i].content));
    }
    return out;
  }
  // The route's chat turn for a committed input (api::TranscriptionChat).
  static rt::api::ChatRequest Transcription(std::string_view file) {
    rt::api::AudioTranscriptionRequest request;
    request.model = "e4b";
    request.temperature = 0;
    const std::string bytes = au::ReadBytes(au::Experiment() / "inputs" / file);
    request.audio = std::make_shared<const std::vector<std::uint8_t>>(bytes.begin(), bytes.end());
    return rt::api::TranscriptionChat(request);
  }
  static rt::api::ChatRequest TextAsk(std::string text, std::uint32_t max_tokens) {
    rt::api::ChatRequest request;
    request.model = "e4b";
    request.temperature = 0;
    request.sent = rt::api::ChatRequest::kSentTemperature;
    request.enable_thinking = false;
    request.max_tokens = max_tokens;
    request.messages.push_back({.role = rt::api::Role::kUser,
                                .content = chat::Content(std::move(text)),
                                .reasoning = std::nullopt});
    return request;
  }
  // Cleared branches and no shared-prefix checkpoint (one fixed start).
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

  fs::path run_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
  rt::VisionLlm* model_ = nullptr;
  std::shared_ptr<rt::RequestMemory> memory_;
};

std::vector<rt::api::Message> Answered(std::vector<chat::MessagePart> turn, std::string truth) {
  std::vector<rt::api::Message> m;
  m.push_back({.role = rt::api::Role::kUser,
               .content = chat::Content(std::move(turn)),
               .reasoning = std::nullopt});
  m.push_back({.role = rt::api::Role::kAssistant,
               .content = chat::Content(std::move(truth)),
               .reasoning = std::nullopt});
  return m;
}

// bounds-p4b.json's scores: P4b's first prompt ("Transcribe this audio."
// after the clip), each prefix fresh.
TEST_F(AudioQualityGpu, TeacherForcedScoresWithinTransformersOwnSpread) {
  ASSERT_FALSE(g_bf16.empty()) << "the suite's imports failed";
  auto bounds = Bounds("bounds-p4b.json");
  ASSERT_TRUE(bounds) << bounds.error();
  const auto scores = *bounds->root().find("scores");
  auto golden = au::Standing("m35-p4-audio-hft", "audio_hft.safetensors");
  ASSERT_TRUE(golden) << golden.error();
  ASSERT_NO_FATAL_FAILURE(Start(g_bf16));
  rt::SwapParts parts;
  ASSERT_TRUE(server_->Activate(*model_, parts));
  for (const auto& input : Inputs()) {
    SCOPED_TRACE(input.file);
    const auto bound = *scores.find(input.file);
    const std::string bytes = au::ReadBytes(au::Experiment() / "inputs" / input.file);
    auto scored =
        Score(Answered(Turn(bytes, false), Truth(input.truth)), *golden, "f32", input.index, false);
    ASSERT_TRUE(scored) << scored.error();
    std::printf(
        "%s: %u scored, mean |dnll| %.5f (bound %.5f), top-1 agree %u (bound %.0f), "
        "%zu tokens differ\n",
        input.file.c_str(), scored->n, scored->mean, Number(bound, "mean_abs_nll"), scored->agree,
        Number(bound, "min_agree"), scored->differ);
    EXPECT_EQ(scored->differ, 0U) << "the rendering differs from transformers'";
    if (Resampled(input)) {
      std::printf("  %s: superseded by bounds-p4b3.json (printed, not gated here)\n",
                  input.file.c_str());
      continue;
    }
    EXPECT_LE(scored->mean, Number(bound, "mean_abs_nll"));
    EXPECT_GE(scored->agree, Number(bound, "min_agree"));
  }
}

// bounds-p4b.json's WER: P4b's first prompt as a chat completion (the
// route now asks the model's own instruction: bounds-p4b2.json's card.wer).
TEST_F(AudioQualityGpu, TranscriptsWerWithinTransformersOwn) {
  ASSERT_FALSE(g_q8.empty()) << "the suite's imports failed";
  auto bounds = Bounds("bounds-p4b.json");
  ASSERT_TRUE(bounds) << bounds.error();
  const auto wer = *bounds->root().find("wer");
  ASSERT_NO_FATAL_FAILURE(Start(g_q8));
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  for (const auto& input : Inputs()) {
    SCOPED_TRACE(input.file);
    const std::string bytes = au::ReadBytes(au::Experiment() / "inputs" / input.file);
    rt::api::ChatRequest request;
    request.model = "e4b";
    request.temperature = 0;
    request.sent = rt::api::ChatRequest::kSentTemperature;
    request.enable_thinking = false;
    request.messages.push_back({.role = rt::api::Role::kUser,
                                .content = chat::Content(Turn(bytes, false)),
                                .reasoning = std::nullopt});
    const auto text = Cohort(backend, {&request});
    const double native = Wer(text[0], Truth(input.truth));
    const auto bound = *wer.find(input.file);
    std::printf("%s: WER %.4f (bound %.4f); vs transformers F32 %.4f: [%s]\n", input.file.c_str(),
                native, Number(bound, "max_wer"),
                Wer(text[0], std::string(bound.find("hf_f32")->string())), text[0].c_str());
    EXPECT_LE(native, Number(bound, "max_wer"));
  }
}

// bounds-p4b2.json (review S1/S2) ----------------------------------------

// card.scores: the model card's prompt, each prefix fresh; and the
// regenerate inputs' from a restored turn.
TEST_F(AudioQualityGpu, CardPromptScoresFreshAndRestoredWithinTransformersOwnSpread) {
  ASSERT_FALSE(g_bf16.empty()) << "the suite's imports failed";
  auto bounds = Bounds("bounds-p4b2.json");
  ASSERT_TRUE(bounds) << bounds.error();
  const auto scores = *bounds->root().find("card")->find("scores");
  const auto regenerate = *bounds->root().find("regenerate")->find("inputs");
  auto golden = au::Standing("m35-p4-audio-hft2", "audio_hft2.safetensors");
  ASSERT_TRUE(golden) << golden.error();
  ASSERT_NO_FATAL_FAILURE(Start(g_bf16));
  rt::SwapParts parts;
  ASSERT_TRUE(server_->Activate(*model_, parts));
  for (const auto& input : Inputs()) {
    bool restore = false;
    for (std::size_t i = 0; i < regenerate.size(); ++i)
      restore = restore || regenerate.at(i).string() == input.file;
    for (const bool restored : {false, true}) {
      if (restored && !restore) continue;
      SCOPED_TRACE(input.file + (restored ? " (restored)" : ""));
      const auto bound = *scores.find(input.file);
      const std::string bytes = au::ReadBytes(au::Experiment() / "inputs" / input.file);
      auto scored = Score(Answered(Turn(bytes, true), Truth(input.truth)), *golden, "card",
                          input.index, restored);
      ASSERT_TRUE(scored) << scored.error();
      std::printf(
          "%s%s: %u scored, mean |dnll| %.5f (bound %.5f), top-1 agree %u (bound %.0f), "
          "%zu tokens differ\n",
          input.file.c_str(), restored ? " restored" : "", scored->n, scored->mean,
          Number(bound, "mean_abs_nll"), scored->agree, Number(bound, "min_agree"), scored->differ);
      EXPECT_EQ(scored->differ, 0U) << "the rendering differs from transformers'";
      if (Resampled(input)) {
        std::printf("  %s: superseded by bounds-p4b3.json (printed, not gated here)\n",
                    input.file.c_str());
        continue;
      }
      EXPECT_LE(scored->mean, Number(bound, "mean_abs_nll"));
      EXPECT_GE(scored->agree, Number(bound, "min_agree"));
    }
  }
}

// card.wer through the route's cohort path; the regenerate inputs re-sent
// unchanged, alone and joined with a text peer; two clips in one cohort,
// and a clip beside a text prompt.
TEST_F(AudioQualityGpu, RouteTranscriptsFreshRegeneratedAndBatchedWithinTransformersOwn) {
  ASSERT_FALSE(g_q8.empty()) << "the suite's imports failed";
  auto bounds = Bounds("bounds-p4b2.json");
  ASSERT_TRUE(bounds) << bounds.error();
  const auto wer = *bounds->root().find("card")->find("wer");
  ASSERT_NO_FATAL_FAILURE(Start(g_q8));
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto check = [&](const std::string& file, const std::string& truth, const std::string& text,
                         const char* how) {
    const double native = Wer(text, Truth(truth));
    const auto bound = *wer.find(file);
    std::printf("%s %s: WER %.4f (bound %.4f): [%s]\n", file.c_str(), how, native,
                Number(bound, "max_wer"), text.c_str());
    EXPECT_LE(native, Number(bound, "max_wer")) << file << " " << how;
  };
  for (const auto& input : Inputs()) {
    const auto request = Transcription(input.file);
    check(input.file, input.truth, Cohort(backend, {&request})[0], "fresh");
  }
  const auto peer_a = TextAsk("Count from one to twenty in words.", 8);
  const auto peer_b = TextAsk("Count from one to twenty in French.", 8);
  for (const std::string file : {"lights.wav", "library.wav"}) {
    const std::string truth = file.substr(0, file.find('.'));
    const auto request = Transcription(file);
    ClearState();
    check(file, truth, Cohort(backend, {&request})[0], "alone");
    check(file, truth, Cohort(backend, {&request})[0], "regenerated alone");
    ClearState();
    check(file, truth, Cohort(backend, {&request, &peer_a})[0], "beside a text prompt");
    check(file, truth, Cohort(backend, {&request, &peer_b})[0], "regenerated beside a text prompt");
  }
  ClearState();
  const auto lights = Transcription("lights.wav");
  const auto library = Transcription("library.wav");
  const auto both = Cohort(backend, {&lights, &library});
  check("lights.wav", "lights", both[0], "beside library");
  check("library.wav", "library", both[1], "beside lights");
}

// follow.scores and follow.wer: library asked after an earlier turn
// (lights, its ground truth the answer), a continued conversation.
TEST_F(AudioQualityGpu, FollowUpTurnWithinTransformersOwn) {
  ASSERT_FALSE(g_bf16.empty() || g_q8.empty()) << "the suite's imports failed";
  auto bounds = Bounds("bounds-p4b2.json");
  ASSERT_TRUE(bounds) << bounds.error();
  const auto follow = *bounds->root().find("follow");
  auto golden = au::Standing("m35-p4-audio-hft2", "audio_hft2.safetensors");
  ASSERT_TRUE(golden) << golden.error();
  const std::string lights = au::ReadBytes(au::Experiment() / "inputs" / "lights.wav");
  const std::string library = au::ReadBytes(au::Experiment() / "inputs" / "library.wav");
  auto conversation = Answered(Turn(lights, true), Truth("lights"));
  {
    ASSERT_NO_FATAL_FAILURE(Start(g_bf16));
    rt::SwapParts parts;
    ASSERT_TRUE(server_->Activate(*model_, parts));
    auto scored_turns = conversation;
    for (auto& m : Answered(Turn(library, true), Truth("library"))) scored_turns.push_back(m);
    auto scored = Score(scored_turns, *golden, "follow", 0, false);
    ASSERT_TRUE(scored) << scored.error();
    const auto bound = *follow.find("scores")->find("library.wav");
    std::printf(
        "follow-up library: %u scored, mean |dnll| %.5f (bound %.5f), top-1 agree %u "
        "(bound %.0f), %zu tokens differ\n",
        scored->n, scored->mean, Number(bound, "mean_abs_nll"), scored->agree,
        Number(bound, "min_agree"), scored->differ);
    EXPECT_EQ(scored->differ, 0U) << "the rendering differs from transformers'";
    EXPECT_LE(scored->mean, Number(bound, "mean_abs_nll"));
    EXPECT_GE(scored->agree, Number(bound, "min_agree"));
    TearDown();
  }
  ASSERT_NO_FATAL_FAILURE(Start(g_q8));
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  // The first turn as a client sends it, then the second with the first's
  // ground truth as its answer: the second continues the first's state.
  rt::api::ChatRequest first;
  first.model = "e4b";
  first.temperature = 0;
  first.sent = rt::api::ChatRequest::kSentTemperature;
  first.enable_thinking = false;
  first.messages.push_back(conversation.front());
  std::printf("follow-up first turn: [%s]\n", Cohort(backend, {&first})[0].c_str());
  rt::api::ChatRequest second = first;
  second.messages = conversation;
  second.messages.push_back({.role = rt::api::Role::kUser,
                             .content = chat::Content(Turn(library, true)),
                             .reasoning = std::nullopt});
  const auto text = Cohort(backend, {&second})[0];
  const double native = Wer(text, Truth("library"));
  const auto bound = *follow.find("wer")->find("library.wav");
  std::printf("follow-up library: WER %.4f (bound %.4f): [%s]\n", native, Number(bound, "max_wer"),
              text.c_str());
  EXPECT_LE(native, Number(bound, "max_wer"));
}

// The resampled-score re-gate (bounds-p4b3.json, its measured
// bounds-p4b3-measured.json; part (a)): on the six resampled inputs and both
// prompts, the native score against transformers fed our resampler's own
// 16 kHz, within transformers' BF16-vs-F32 spread on that same input. Part
// (b), our resampler against the reference resamplers' spread, is
// transformers' alone (bounds_p4b3.py measure).
TEST_F(AudioQualityGpu, ResampledScoresWithinTransformersOwnSpreadOnOurResampling) {
  ASSERT_FALSE(g_bf16.empty()) << "the suite's imports failed";
  auto pre = Bounds("bounds-p4b3.json");
  ASSERT_TRUE(pre) << pre.error();
  auto measured = Bounds("bounds-p4b3-measured.json");
  ASSERT_TRUE(measured) << measured.error();
  const auto a = *measured->root().find("a");
  const auto b = *measured->root().find("b");
  auto golden = au::Standing("m35-p4-audio-hft3", "audio_hft3.safetensors");
  ASSERT_TRUE(golden) << golden.error();
  // The accepted case's soxr HQ truth (bounds-p4b2.json's card scores).
  auto p4b2 = Bounds("bounds-p4b2.json");
  ASSERT_TRUE(p4b2) << p4b2.error();
  const auto card_bounds = *p4b2->root().find("card")->find("scores");
  auto card_golden = au::Standing("m35-p4-audio-hft2", "audio_hft2.safetensors");
  ASSERT_TRUE(card_golden) << card_golden.error();
  // The card runs' indices of the resampled inputs (Inputs()).
  const std::map<std::string_view, std::size_t> kCardIndex{
      {"lights.24k.wav", 4},  {"lights.44k.wav", 5},  {"lights.48k.wav", 6},
      {"library.24k.wav", 7}, {"library.44k.wav", 8}, {"library.48k.wav", 9}};
  // The one accepted exception, by prompt and input.
  const auto Accepted = [](std::string_view prompt, std::string_view file) {
    return prompt == "card" && file == "library.44k.wav";
  };
  ASSERT_NO_FATAL_FAILURE(Start(g_bf16));
  rt::SwapParts parts;
  ASSERT_TRUE(server_->Activate(*model_, parts));
  const std::array<std::pair<const char*, const char*>, 6> inputs{{{"lights.24k.wav", "lights"},
                                                                   {"lights.44k.wav", "lights"},
                                                                   {"lights.48k.wav", "lights"},
                                                                   {"library.24k.wav", "library"},
                                                                   {"library.44k.wav", "library"},
                                                                   {"library.48k.wav", "library"}}};
  for (const char* prompt : {"short", "card"}) {
    for (std::size_t j = 0; j < inputs.size(); ++j) {
      const auto [file, truth] = inputs[j];
      SCOPED_TRACE(std::format("{} {}", prompt, file));
      const auto bound = *a.find(prompt)->find(file);
      const auto resampler = *b.find(prompt)->find(file);
      const std::string bytes = au::ReadBytes(au::Experiment() / "inputs" / file);
      auto scored = Score(Answered(Turn(bytes, std::string_view(prompt) == "card"), Truth(truth)),
                          *golden, prompt, j, false);
      ASSERT_TRUE(scored) << scored.error();
      std::printf(
          "%s %s: %u scored, mean |dnll| %.5f (bound %.5f), top-1 agree %u (bound %.0f), "
          "%zu tokens differ; resampler to soxr HQ %.5f (spread %.5f)\n",
          prompt, file, scored->n, scored->mean, Number(bound, "mean_abs_nll"), scored->agree,
          Number(bound, "min_agree"), scored->differ, Number(resampler, "to_soxr_hq"),
          Number(resampler, "spread"));
      EXPECT_EQ(scored->differ, 0U) << "the rendering differs from transformers'";
      EXPECT_TRUE(resampler.find("pass")->boolean()) << "(b): the resampler is off the spread";
      EXPECT_GE(scored->agree, Number(bound, "min_agree"));
      if (Accepted(prompt, file)) {
        // The accepted exception (orchestrator, 2026-11-07; docs/m35-record.md
        // P4b): over this bound, which is one BF16 run's spread. It is held
        // to the truths it passes: the same input's short prompt (this loop's
        // other prompt, asserted there) and bounds-p4b2's soxr HQ card truth.
        std::printf("  accepted exception: %.5f over the bound %.5f\n", scored->mean,
                    Number(bound, "mean_abs_nll"));
        const auto soxr = *card_bounds.find(file);
        auto against = Score(Answered(Turn(bytes, true), Truth(truth)), *card_golden, "card",
                             kCardIndex.at(file), false);
        ASSERT_TRUE(against) << against.error();
        std::printf("  against soxr HQ's truth: %.5f (bound %.5f)\n", against->mean,
                    Number(soxr, "mean_abs_nll"));
        EXPECT_LE(against->mean, Number(soxr, "mean_abs_nll"));
        EXPECT_GE(against->agree, Number(soxr, "min_agree"));
        // And the pooled spread (bounds-p4b4.json): the largest of the other 21
        // samples (this input left out of its own pool).
        auto pooled = Bounds("bounds-p4b4.json");
        ASSERT_TRUE(pooled) << pooled.error();
        const auto samples =
            *pooled->root().find("prompts")->find(prompt)->find("pool")->find("samples");
        double largest = -1;
        for (std::size_t k = 0; k < samples.size(); ++k)
          if (samples.at(k).find("input")->string() == file)
            largest = Number(samples.at(k), "loo_max");
        ASSERT_GE(largest, 0) << "the pool lacks the input";
        std::printf("  pooled spread, the other samples' largest: %.5f\n", largest);
        EXPECT_LE(scored->mean, std::max(largest, Number(bound, "mean_abs_nll")));
        continue;
      }
      EXPECT_LE(scored->mean, Number(bound, "mean_abs_nll"));
    }
  }
}

// bounds-p4b4.json (the plan's "Audio gates": multi-sample precision spreads)
// -------------------------------------------------------------------------
// Twelve more clips (inputs/spread/, twelve Kokoro voices), both prompts. A
// clip's bound is the larger of its own BF16-vs-F32 spread and the pool's
// largest over 22 samples (these twelve, the four 16 kHz clips and the six
// resampled inputs); top-1 agreement at least the smaller of its own BF16
// count and the pool's lowest fraction; WER as a corpus. See the file's rule.
const std::array<const char*, 12> kSpreadClips{"sp01", "sp02", "sp03", "sp04", "sp05", "sp06",
                                               "sp07", "sp08", "sp09", "sp10", "sp11", "sp12"};

TEST_F(AudioQualityGpu, SpreadClipScoresWithinThePooledSpread) {
  ASSERT_FALSE(g_bf16.empty()) << "the suite's imports failed";
  auto bounds = Bounds("bounds-p4b4.json");
  ASSERT_TRUE(bounds) << bounds.error();
  auto golden = au::Standing("m35-p4-audio-hft4", "audio_hft4.safetensors");
  ASSERT_TRUE(golden) << golden.error();
  ASSERT_NO_FATAL_FAILURE(Start(g_bf16));
  rt::SwapParts parts;
  ASSERT_TRUE(server_->Activate(*model_, parts));
  for (const char* prompt : {"short", "card"}) {
    const auto per = *bounds->root().find("prompts")->find(prompt);
    const auto pool = *per.find("pool");
    std::printf("%s prompt: pool of %.0f samples, mean %.5f, sd %.5f, largest %.5f\n", prompt,
                Number(pool, "n"), Number(pool, "mean"), Number(pool, "sd"), Number(pool, "max"));
    double sum = 0;
    for (std::size_t i = 0; i < kSpreadClips.size(); ++i) {
      const std::string name = kSpreadClips[i];
      SCOPED_TRACE(std::format("{} {}", prompt, name));
      const auto bound = *per.find("bounds")->find(name);
      const auto own = *per.find("clips")->find(name);
      const std::string bytes =
          au::ReadBytes(au::Experiment() / "inputs" / "spread" / (name + ".wav"));
      auto scored =
          Score(Answered(Turn(bytes, std::string_view(prompt) == "card"), Truth(name, "spread")),
                *golden, prompt, i, false);
      ASSERT_TRUE(scored) << scored.error();
      sum += scored->mean;
      std::printf(
          "%s %s: %u scored, mean |dnll| %.5f (own spread %.5f, bound %.5f), top-1 agree %u "
          "(bound %.0f), %zu tokens differ\n",
          prompt, name.c_str(), scored->n, scored->mean, Number(own, "spread"),
          Number(bound, "mean_abs_nll"), scored->agree, Number(bound, "min_agree"), scored->differ);
      EXPECT_EQ(scored->differ, 0U) << "the rendering differs from transformers'";
      EXPECT_LE(scored->mean, Number(bound, "mean_abs_nll"));
      EXPECT_GE(scored->agree, Number(bound, "min_agree"));
    }
    std::printf("%s prompt: mean over the clips %.5f (pool mean %.5f)\n", prompt,
                sum / kSpreadClips.size(), Number(pool, "mean"));
  }
}

// The same clips' transcripts through the cohort (the Q8_0 decoder served),
// as one corpus WER per prompt against transformers' arms' largest.
TEST_F(AudioQualityGpu, SpreadClipTranscriptsCorpusWerWithinTransformersArms) {
  ASSERT_FALSE(g_q8.empty()) << "the suite's imports failed";
  auto bounds = Bounds("bounds-p4b4.json");
  ASSERT_TRUE(bounds) << bounds.error();
  ASSERT_NO_FATAL_FAILURE(Start(g_q8));
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  for (const char* prompt : {"short", "card"}) {
    const bool card = std::string_view(prompt) == "card";
    const auto wer = *bounds->root().find("prompts")->find(prompt)->find("wer");
    std::size_t errors = 0, total = 0;
    for (const char* name : kSpreadClips) {
      SCOPED_TRACE(std::format("{} {}", prompt, name));
      const std::string file = std::format("spread/{}.wav", name);
      std::string text;
      if (card) {
        const auto request = Transcription(file);
        text = Cohort(backend, {&request})[0];
      } else {
        const std::string bytes = au::ReadBytes(au::Experiment() / "inputs" / file);
        rt::api::ChatRequest request;
        request.model = "e4b";
        request.temperature = 0;
        request.sent = rt::api::ChatRequest::kSentTemperature;
        request.enable_thinking = false;
        request.messages.push_back({.role = rt::api::Role::kUser,
                                    .content = chat::Content(Turn(bytes, false)),
                                    .reasoning = std::nullopt});
        text = Cohort(backend, {&request})[0];
      }
      const std::string truth = Truth(name, "spread");
      const auto reference = Words(truth).size();
      const auto clip_wer = Wer(text, truth);
      errors += static_cast<std::size_t>(std::lround(clip_wer * static_cast<double>(reference)));
      total += reference;
      std::printf("%s %s: WER %.4f: [%s]\n", prompt, name, clip_wer, text.c_str());
    }
    const double corpus = static_cast<double>(errors) / static_cast<double>(total);
    std::printf("%s prompt: corpus WER %.4f (%zu of %zu words; bound %.4f)\n", prompt, corpus,
                errors, total, Number(wer, "bound_corpus_wer"));
    EXPECT_LE(corpus, Number(wer, "bound_corpus_wer"));
  }
}

// long (review S2): the 41.5 s clip both ways, each window in its own wrap
// and the clip in one (mtmd's); the lower WER chooses, a tie mtmd's.
TEST_F(AudioQualityGpu, TheLongClipsWrapIsChosenByWer) {
  ASSERT_FALSE(g_q8.empty()) << "the suite's imports failed";
  auto bounds = Bounds("bounds-p4b2.json");
  ASSERT_TRUE(bounds) << bounds.error();
  const auto long_clip = *bounds->root().find("long");
  const std::string truth(long_clip.find("truth")->string());
  std::array<double, 2> wers{};
  for (const bool wrap_clip : {false, true}) {
    ASSERT_NO_FATAL_FAILURE(Start(g_q8, wrap_clip));
    std::string text;
    {
      rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
      const auto request = Transcription("garden+forecast.wav");
      text = Cohort(backend, {&request})[0];
    }
    wers[wrap_clip ? 1 : 0] = Wer(text, truth);
    std::printf("long clip, %s: WER %.4f (mtmd %.4f, bound %.4f): [%s]\n",
                wrap_clip ? "one wrap" : "a wrap a window", wers[wrap_clip ? 1 : 0],
                Number(long_clip, "mtmd_wer"), Number(long_clip, "max_wer"), text.c_str());
    TearDown();
  }
  const bool clip = wers[1] <= wers[0];
  std::printf("chosen: %s\n", clip ? "one wrap (clip)" : "a wrap a window (window)");
  EXPECT_LE(wers[clip ? 1 : 0], Number(long_clip, "max_wer"));
  // The mapping states the chosen wrap (the encoder's audio.input `wrap`).
  ASSERT_NO_FATAL_FAILURE(Start(g_q8));
  EXPECT_EQ(model_->vision().audio_input.wrap_clip, clip)
      << "the clip_audio mapping's wrap is not the one the A/B chose";
}

}  // namespace
