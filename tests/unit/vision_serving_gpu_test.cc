// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// D-129's vision LLM on the GPU (slice P3a-2): the published v1 Gemma 3 4B
// QAT with its SigLIP tower (`encoder =`, the clip mapping's import of the
// archived mmproj-model-f16-4B.gguf) served as ONE model (VisionLlm,
// runtime/engine_vision.h), its images taken through the chat route's own
// path: the request's parts validated and bounded (service_detail::
// PrepareChat), rendered with the encoder's wrap tokens around each image's
// rows, decoded and fitted (VisionLlm::Fit), encoded by the typed stage and
// injected (Llm::Branch::BeginMediaPrompt; the cooperative cohort and the
// serial path, NodeBackend).
//
// - The rendering equals llama.cpp mtmd's tokenization of the same
//   two-image prompt (its golden ids), and its teacher-forced scores match
//   mtmd's under the P3a v2 bounds (docs/experiments/m35-p3a-vision/
//   bounds-gemma3-v2.json, registered from mtmd's own spread before P3a's
//   first native run; this test prints its SHA-256), on both routes' own
//   parsers (OpenAI chat, Anthropic messages), with the no-rows
//   control beyond them. The independent reference is mtmd
//   (tools/reference/vision_mtmd_golden.py).
// - Exact contamination gates: an image prompt's logits joined in one
//   prompt wave with two different image prompts of its layout are
//   bit-equal, and so are its logits beside two different text prompts of
//   its length (which join it only where the model's joined prefill takes
//   unequal chunks; the waves are reported); an image's rows do not depend
//   on another encoded beside it.
// - The cooperative route batches an image request with a text request
//   (their generation waves joined), each answering what it answers alone
//   (greedy).
// - A swap away and back with the vision model resident gives bit-equal
//   scores; a cancelled encoding or prompt leaves the next one exact; a
//   hung encoding is recovered by the hang ladder (serial and cohort).
// - Client-sized images (a phone JPEG, three 1080p screenshots) are taken
//   at context 4,096; an image joining a cohort whose peer decodes leaves
//   both answers exact; a follow-up turn reuses the image's prefix.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "chat/chat.h"
#include "chat/document_intake.h"
#include "chat/media_decode.h"
#include "runtime/api.h"
#include "runtime/engine_vision.h"
#include "runtime/intake_limits.h"
#include "runtime/pdf_extract.h"
#include "runtime/service_backend.h"
#include "runtime/service_request.h"
#include "runtime/serving.h"
#include "support/golden.h"
#include "v1_frozen.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace gd = llmp::test_support::golden;
namespace json = llmp::base::json;
namespace chat = llmp::chat;

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
constexpr std::uint64_t kExecutionCap = 40ULL << 30U;
constexpr std::string_view kExperiment = "m35-p3a-vision";

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};

std::string ReadText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string Base64(std::string_view bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((bytes.size() + 2) / 3 * 4);
  for (std::size_t i = 0; i < bytes.size(); i += 3) {
    const std::uint32_t a = static_cast<unsigned char>(bytes[i]);
    const std::uint32_t b = i + 1 < bytes.size() ? static_cast<unsigned char>(bytes[i + 1]) : 0;
    const std::uint32_t c = i + 2 < bytes.size() ? static_cast<unsigned char>(bytes[i + 2]) : 0;
    const std::uint32_t v = (a << 16U) | (b << 8U) | c;
    out += kAlphabet[(v >> 18U) & 63U];
    out += kAlphabet[(v >> 12U) & 63U];
    out += i + 1 < bytes.size() ? kAlphabet[(v >> 6U) & 63U] : '=';
    out += i + 2 < bytes.size() ? kAlphabet[v & 63U] : '=';
  }
  return out;
}

// ------------------------------------------------------------ the golden

struct LogitsGolden {
  std::vector<std::int32_t> ids;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> images;  // first, rows
  struct Row {
    std::uint32_t position = 0;
    std::int32_t target = 0;
    double target_logprob = 0;
    std::vector<std::int32_t> top_ids;
    std::vector<double> top_logprob;
  };
  std::vector<Row> rows;
};

std::expected<LogitsGolden, std::string> LoadLogits() {
  auto g = gd::LoadSafetensors("m35-p3a-gemma3-logits-v2", "gemma3_logits.safetensors");
  if (!g) return std::unexpected(g.error());
  const auto get = [&](std::string_view name) -> std::expected<std::vector<double>, std::string> {
    auto t = g->find(name);
    if (!t) return std::unexpected(t.error());
    return (*t)->AsDoubles();
  };
  auto ids = get("ids"), images = get("images"), positions = get("positions"),
       target = get("target"), target_logprob = get("target_logprob"), top_ids = get("top_ids"),
       top_logprob = get("top_logprob");
  if (!ids || !images || !positions || !target || !target_logprob || !top_ids || !top_logprob)
    return std::unexpected("the logits golden lacks a tensor");
  LogitsGolden out;
  for (const double v : *ids) out.ids.push_back(static_cast<std::int32_t>(v));
  for (std::size_t i = 0; i + 1 < images->size(); i += 2)
    out.images.emplace_back(static_cast<std::uint32_t>((*images)[i]),
                            static_cast<std::uint32_t>((*images)[i + 1]));
  const std::size_t k = top_ids->size() / positions->size();
  for (std::size_t i = 0; i < positions->size(); ++i) {
    LogitsGolden::Row row{.position = static_cast<std::uint32_t>((*positions)[i]),
                          .target = static_cast<std::int32_t>((*target)[i]),
                          .target_logprob = (*target_logprob)[i],
                          .top_ids = {},
                          .top_logprob = {}};
    for (std::size_t j = 0; j < k; ++j) {
      row.top_ids.push_back(static_cast<std::int32_t>((*top_ids)[(i * k) + j]));
      row.top_logprob.push_back((*top_logprob)[(i * k) + j]);
    }
    out.rows.push_back(std::move(row));
  }
  return out;
}

double Quantile(std::vector<double> values, double q) {
  std::ranges::sort(values);
  const auto i = static_cast<std::size_t>(std::llround(q * static_cast<double>(values.size() - 1)));
  return values[std::min(i, values.size() - 1)];
}

struct Scored {
  double mean_nll = 0, p99_nll = 0, mean_topk = 0, p99_topk = 0;
  std::uint32_t hard = 0, ties = 0, agree = 0, rows = 0;
};

Scored Score(const LogitsGolden& g, const std::vector<std::vector<float>>& logits,
             double near_tie) {
  Scored c;
  std::vector<double> nll, topk;
  for (std::size_t i = 0; i < g.rows.size(); ++i) {
    const auto& want = g.rows[i];
    const auto& row = logits[i];
    if (row.empty()) continue;
    double top = -INFINITY;
    std::int32_t argmax = 0;
    for (std::size_t v = 0; v < row.size(); ++v)
      if (row[v] > top) {
        top = row[v];
        argmax = static_cast<std::int32_t>(v);
      }
    double total = 0;
    for (const float l : row) total += std::exp(double{l} - top);
    const double shift = top + std::log(total);
    const auto lp = [&](std::int32_t t) {
      return double{row[static_cast<std::size_t>(t)]} - shift;
    };
    nll.push_back(std::abs(lp(want.target) - want.target_logprob));
    double worst = 0;
    for (std::size_t j = 0; j < want.top_ids.size(); ++j) {
      const double d = std::abs(lp(want.top_ids[j]) - want.top_logprob[j]);
      if (!std::isfinite(d)) {
        worst = std::nan("");
        break;
      }
      worst = std::max(worst, d);
    }
    topk.push_back(worst);
    const std::int32_t ref = want.top_ids.front();
    if (argmax == ref) {
      ++c.agree;
    } else {
      const auto at = std::ranges::find(want.top_ids, argmax);
      const bool tie =
          at != want.top_ids.end() &&
          want.top_logprob.front() -
                  want.top_logprob[static_cast<std::size_t>(at - want.top_ids.begin())] <=
              near_tie &&
          lp(argmax) - lp(ref) <= near_tie;
      (tie ? c.ties : c.hard) += 1;
    }
  }
  c.rows = static_cast<std::uint32_t>(nll.size());
  if (nll.empty()) return c;
  for (const double v : nll) c.mean_nll += v / static_cast<double>(nll.size());
  for (const double v : topk) c.mean_topk += v / static_cast<double>(topk.size());
  c.p99_nll = Quantile(nll, 0.99);
  c.p99_topk = Quantile(topk, 0.99);
  return c;
}

// ------------------------------------------------------------ exchanges

// Admits everything; records the content; may cancel at a prefill beat.
class TestExchange final : public rt::api::Exchange {
 public:
  std::string content;
  int cancel_after_prefill = -1;  // cancel once this many prefill beats passed
  int prefills = 0;
  bool cancelled = false;
  bool Admit(const Admission&) override { return true; }
  bool Next(rt::Phase phase, std::uint64_t) override {
    if (phase == rt::Phase::kPrefill && cancel_after_prefill >= 0 &&
        prefills++ >= cancel_after_prefill)
      cancelled = true;
    return !cancelled;
  }
  bool Reasoning(std::string_view) override { return !cancelled; }
  bool Content(std::string_view text) override {
    content.append(text);
    return !cancelled;
  }
  bool Continue() override { return !cancelled; }
};

// ------------------------------------------------------------ the fixture

class VisionServingGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto vision = llmp::test_support::V1IdNamed("gemma3-vision");
    const auto gemma = llmp::test_support::V1IdNamed("gemma3");
    const auto other = llmp::test_support::V1IdNamed("llama32-1b-q4_k_m");
    if (!vision || !gemma || !other)
      GTEST_FAIL() << "no published v1 gemma3-vision, gemma3 or llama32-1b-q4_k_m in "
                   << llmp::test_support::V1IdsPath();
    LLMP_SKIP_UNLESS_PUBLISHED(*vision, *gemma, *other);
    const fs::path published = llmp::test_support::V1Store();
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "vision-serving-XXXXXX").string();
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
    for (const auto& id : {*vision, *gemma, *other}) {
      ASSERT_TRUE(fs::is_directory(published / id, error)) << published / id;
      fs::create_directory_symlink(published / id, store / id, error);
      ASSERT_FALSE(error) << error.message();
    }
    // The vision LLM at its default prefill chunk (its media chunk raised
    // for its images: Llm::media_rows), and a second LLM to swap to.
    cfg::ModelEntry llm;
    llm.name = "gemma3v";
    llm.artifact = *gemma;
    llm.encoders = {*vision};
    // These tests compare requests bit for bit at one composition: plain
    // decode throughout. History-copy drafts (on by default for GGUF Gemma 3)
    // propose from earlier requests' histories too (the cross-history pool,
    // which clearing branches keeps), so a repeated prompt may verify
    // multi-row steps where its first run decoded plain, which differ in
    // bits without exact_verify (RE-105).
    llm.overrides["history_rows"] = std::int64_t{0};
    // A checkpoint of a short shared prefix (Gemma 3's BOS row) is worth
    // writing (the spill write budget's value gate, D-055 as amended
    // 2026-12-17): these tests follow its reuse, not the gate.
    llm.overrides["recompute_ms_per_token"] = 1000.0;
    cfg::ModelEntry away;
    away.name = "llama";
    away.artifact = *other;
    config_.models = {llm, away};
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_hold_reads = &hold_;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    ASSERT_TRUE(started) << started.error() << "\n" << Log();
    vision_ = dynamic_cast<rt::VisionLlm*>(server_->Find("gemma3v"));
    ASSERT_NE(vision_, nullptr);
    away_ = dynamic_cast<rt::Llm*>(server_->Find("llama"));
    ASSERT_NE(away_, nullptr);
    memory_ = std::make_shared<rt::RequestMemory>(1ULL << 30U, 1ULL << 30U);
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
  static fs::path Input(std::string_view file) {
    return gd::DefaultPaths().experiments / kExperiment / "inputs" / file;
  }
  static chat::ImagePart Image(std::string_view file) {
    const std::string bytes = ReadText(Input(file));
    const std::string type = file.ends_with(".jpg") ? "image/jpeg" : "image/png";
    return chat::ImagePart{.media_type = type,
                           .source = std::format("data:{};base64,{}", type, Base64(bytes)),
                           .estimated_tokens = 0};
  }
  // mtmd's two-image prompt (inputs/two-images.txt) as an OpenAI client
  // sends it: the user's text and images as parts, the answer a turn.
  static rt::api::ChatRequest TwoImageRequest(std::string_view first, std::string_view second) {
    rt::api::ChatRequest request;
    request.model = "gemma3v";
    request.messages.push_back(
        {.role = rt::api::Role::kUser,
         .content = chat::Content(std::vector<chat::MessagePart>{
             chat::TextPart{"Here are two pictures.\n"}, Image(first), chat::TextPart{"\n"},
             Image(second), chat::TextPart{"\nDescribe each one briefly."}}),
         .reasoning = std::nullopt});
    request.messages.push_back(
        {.role = rt::api::Role::kAssistant,
         .content = chat::Content(std::string(
             "The first picture shows a red circle, a blue square and a green triangle on a "
             "white background. The second picture is an abstract pattern of colored rings and "
             "stripes over a smooth gradient.")),
         .reasoning = std::nullopt});
    request.temperature = 0;
    request.sent = rt::api::ChatRequest::kSentTemperature;
    return request;
  }
  static rt::api::ChatRequest Ask(std::vector<chat::MessagePart> parts, std::uint32_t max_tokens) {
    rt::api::ChatRequest request;
    request.model = "gemma3v";
    request.messages.push_back({.role = rt::api::Role::kUser,
                                .content = chat::Content(std::move(parts)),
                                .reasoning = std::nullopt});
    request.max_tokens = max_tokens;
    request.temperature = 0;
    request.sent = rt::api::ChatRequest::kSentTemperature;
    return request;
  }
  std::expected<rt::service_detail::ChatPrompt, std::string> Prepare(
      const rt::api::ChatRequest& request) {
    TestExchange exchange;
    auto prepared = rt::service_detail::PrepareChat(*vision_, request, exchange, *memory_);
    if (!prepared) return std::unexpected(prepared.error().message);
    return std::move(*prepared);
  }
  // The request's images fitted and encoded (the production calls), and
  // its media spans over them.
  struct Media {
    std::vector<rt::VisionImage> images;
    std::vector<std::vector<float>> rows;
    std::vector<rt::Llm::PromptMedia> spans;
  };
  // The production host fit (service_detail::FitChatImages: decode and
  // fit within the request memory, rows' storage, media spans), then the
  // encoder (VisionLlm::Encode), as the serial route runs them.
  std::expected<Media, std::string> Encode(const rt::service_detail::ChatPrompt& prompt) {
    Media out;
    rt::MemoryCharge charge;
    if (auto refused = rt::service_detail::FitChatImages(*vision_, prompt, *memory_, out.images,
                                                         out.rows, out.spans, charge))
      return std::unexpected(refused->message);
    std::vector<const rt::VisionImage*> views;
    for (const auto& image : out.images) views.push_back(&image);
    auto encoded = vision_->Encode(views);
    if (!encoded) return std::unexpected(encoded.error());
    for (std::size_t i = 0; i < out.rows.size(); ++i) {
      if ((*encoded)[i].size() != out.rows[i].size()) return std::unexpected("rows differ");
      std::ranges::copy((*encoded)[i], out.rows[i].begin());
    }
    return out;
  }
  // The two-image prompt as each route's client sends it, parsed by the
  // route's own parser: OpenAI's chat (image_url data URLs) and Anthropic's
  // messages (base64 image sources). A route takes a conversation ending
  // with the user's turn: mtmd's teacher-forced prompt (the images, the
  // answer) is its rendering's prefix.
  static std::string OpenAiBody(std::string_view first, std::string_view second) {
    const auto url = [](std::string_view file) {
      const std::string type = file.ends_with(".jpg") ? "image/jpeg" : "image/png";
      return std::format(R"({{"type":"image_url","image_url":{{"url":"data:{};base64,{}"}}}})",
                         type, Base64(ReadText(Input(file))));
    };
    return std::format(
        R"({{"model":"gemma3v","temperature":0,"messages":[{{"role":"user","content":[)"
        R"({{"type":"text","text":"Here are two pictures.\n"}},{},{{"type":"text","text":"\n"}},{},)"
        R"({{"type":"text","text":"\nDescribe each one briefly."}}]}},{{"role":"assistant","content":"{}"}},{{"role":"user","content":"Thanks."}}]}})",
        url(first), url(second), kAnswer);
  }
  static std::string AnthropicBody(std::string_view first, std::string_view second) {
    const auto block = [](std::string_view file) {
      const std::string type = file.ends_with(".jpg") ? "image/jpeg" : "image/png";
      return std::format(
          R"({{"type":"image","source":{{"type":"base64","media_type":"{}","data":"{}"}}}})", type,
          Base64(ReadText(Input(file))));
    };
    return std::format(
        R"({{"model":"gemma3v","max_tokens":16,"temperature":0,"messages":[{{"role":"user","content":[)"
        R"({{"type":"text","text":"Here are two pictures.\n"}},{},{{"type":"text","text":"\n"}},{},)"
        R"({{"type":"text","text":"\nDescribe each one briefly."}}]}},{{"role":"assistant","content":"{}"}},{{"role":"user","content":"Thanks."}}]}})",
        block(first), block(second), kAnswer);
  }
  static constexpr std::string_view kAnswer =
      "The first picture shows a red circle, a blue square and a green triangle on a white "
      "background. The second picture is an abstract pattern of colored rings and stripes over a "
      "smooth gradient.";
  void Activate(rt::Served& model) {
    rt::SwapParts parts;
    auto active = server_->Activate(model, parts);
    ASSERT_TRUE(active) << active.error() << "\n" << Log();
  }
  // One prompt's last logits on `branch`, fresh (cleared first).
  std::expected<std::vector<float>, std::string> Last(rt::Llm::Branch& branch,
                                                      std::span<const std::int32_t> tokens,
                                                      std::span<const rt::Llm::PromptMedia> media) {
    if (auto cleared = branch.Clear(); !cleared) return std::unexpected(cleared.error());
    auto begun = media.empty() ? branch.BeginPrompt(tokens, 0, true)
                               : branch.BeginMediaPrompt(tokens, media, 0, true);
    if (!begun) return std::unexpected(begun.error());
    auto& session = **begun;
    while (!session.done())
      if (auto advanced = session.Advance(); !advanced) {
        session.Cancel();
        (void)session.Finish();
        return std::unexpected(advanced.error());
      }
    auto last = session.last();
    if (auto finished = session.Finish(); !finished) return std::unexpected(finished.error());
    return last;
  }

  // The cooperative cohort as the server drives it: each member started
  // once `start` says so (a deferred Start is tried again), every live
  // owner in each unit, a terminal one retired at once.
  struct Member {
    const rt::api::ChatRequest* request = nullptr;
    TestExchange* exchange = nullptr;
    std::function<bool()> start = [] { return true; };
    std::unique_ptr<rt::api::CooperativeBackend::Work> work{};
    bool done = false;
    std::optional<std::expected<rt::api::Completion, rt::api::Error>> result{};
  };
  // Returns the longest unit (NextUnit and Advance), in seconds.
  static double Drive(rt::service_detail::NodeBackend& backend, std::vector<Member>& members) {
    double longest = 0;
    const auto retire = [&](Member& m) {
      auto retired = backend.Retire(*m.work);
      if (!retired.references_retired) std::abort();
      m.result = std::move(retired.result);
      m.done = true;
    };
    for (std::size_t step = 0; step < 8192; ++step) {
      for (auto& m : members) {
        if (m.work || m.done || !m.start()) continue;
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
      if (std::ranges::all_of(members, [](const Member& m) { return m.done; })) return longest;
      if (owners.empty()) continue;
      const auto unit_start = std::chrono::steady_clock::now();
      const auto unit = backend.NextUnit(owners);
      const auto advanced = unit ? backend.Advance(owners)
                                 : std::expected<void, std::string>(std::unexpected(unit.error()));
      longest = std::max(
          longest,
          std::chrono::duration<double>(std::chrono::steady_clock::now() - unit_start).count());
      if (!advanced) {
        ADD_FAILURE() << advanced.error();
        for (auto& m : members)
          if (m.work && !m.done) {
            m.work->Cancel();
            retire(m);
          }
        return longest;
      }
    }
    ADD_FAILURE() << "the cohort did not finish";
    for (auto& m : members)
      if (m.work && !m.done) {
        m.work->Cancel();
        retire(m);
      }
    return longest;
  }

  fs::path scratch_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
  rt::VisionLlm* vision_ = nullptr;
  rt::Llm* away_ = nullptr;
  std::atomic<bool> hold_{false};
  std::shared_ptr<rt::RequestMemory> memory_;
};

// One model, its encoder with it; the route lists it as taking images.
TEST_F(VisionServingGpu, ServedAsOneModelWithItsEncoder) {
  EXPECT_EQ(vision_->vision().rows, 256U);
  EXPECT_EQ(vision_->vision().begin, "<start_of_image>");
  EXPECT_EQ(vision_->vision().end, "<end_of_image>");
  // The media chunk holds an image whole; the ordinary chunk stays the
  // configured one.
  std::printf("prefill chunk %u, media chunk %u\n", vision_->max_rows(), vision_->media_rows());
  EXPECT_GE(vision_->media_rows(), 256U);
  EXPECT_FALSE(vision_->drafted());
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto models = backend.Models();
  ASSERT_EQ(models.size(), 2U);
  EXPECT_TRUE(models[0].vision);
  EXPECT_TRUE(models[0].chat);
  EXPECT_FALSE(models[1].vision);
  // Both halves' weights are the model's (paged and swapped as one).
  EXPECT_GT(vision_->weights().size(), away_->weights().size() / 4);
  EXPECT_NE(vision_->extra().find("\"vision\""), std::string::npos) << vision_->extra();
}

// The chat route's rendering is mtmd's tokenization of the same prompt;
// its teacher-forced scores, the tower's rows injected, are mtmd's within
// the pre-registered bounds.
TEST_F(VisionServingGpu, ChatImagePromptScoresMatchMtmd) {
  const fs::path experiment = gd::DefaultPaths().experiments / kExperiment;
  const fs::path bounds_path = experiment / "bounds-gemma3-v2.json";
  const std::string bounds_text = ReadText(bounds_path);
  ASSERT_FALSE(bounds_text.empty()) << bounds_path;
  std::printf("bounds %s sha256 %s\n", bounds_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(bounds_text).Finish()).c_str());
  auto bounds = json::Parse(bounds_text);
  ASSERT_TRUE(bounds.has_value());
  const auto lb = *bounds->root().find("logits");
  const auto num = [&](std::string_view key) { return *lb.find(key)->float64(); };
  auto golden = LoadLogits();
  ASSERT_TRUE(golden.has_value()) << golden.error();
  ASSERT_EQ(golden->images.size(), 2U);

  // Each route's request, parsed by its own parser (OpenAI chat; Anthropic
  // messages): the same rendering, rows and scores.
  for (const std::string route : {"openai", "anthropic"}) {
    SCOPED_TRACE(route);
    const std::string body = route == "openai" ? OpenAiBody("shapes.png", "photo.jpg")
                                               : AnthropicBody("shapes.png", "photo.jpg");
    auto parsed = route == "openai" ? rt::api::ParseChatRequest(body, memory_.get())
                                    : rt::api::ParseMessagesRequest(body, memory_.get());
    ASSERT_TRUE(parsed) << parsed.error().message;
    auto prompt = Prepare(*parsed);
    ASSERT_TRUE(prompt) << prompt.error();
    const auto& tokens = prompt->tokens();
    // mtmd's prompt is the conversation's rendering up to its end (ours adds
    // the generation prompt after it); its images' rows where mtmd put them.
    ASSERT_GE(tokens.size(), golden->ids.size());
    ASSERT_EQ(prompt->media_first.size(), 2U);
    for (std::size_t m = 0; m < 2; ++m) {
      EXPECT_EQ(prompt->media_first[m], golden->images[m].first) << m;
      EXPECT_EQ(golden->images[m].second, 256U);
    }
    std::size_t differ = 0;
    for (std::size_t i = 0; i < golden->ids.size(); ++i) {
      const bool image = std::ranges::any_of(golden->images, [&](const auto& span) {
        return i >= span.first && i < span.first + span.second;
      });
      if (!image && tokens[i] != golden->ids[i]) {
        if (differ++ < 8)
          std::printf("token %zu: native %d, mtmd %d\n", i, tokens[i], golden->ids[i]);
      }
    }
    EXPECT_EQ(differ, 0U) << "the rendering differs from mtmd's tokenization";

    // The turn boundaries moved past the images' rows: each at a turn's
    // start (Gemma's <start_of_turn>), after both images.
    const auto start_of_turn = vision_->tokenizer().Find("<start_of_turn>");
    ASSERT_TRUE(start_of_turn);
    for (const std::uint32_t boundary : {prompt->stable_boundary, prompt->prefix_boundary}) {
      if (boundary == 0) continue;
      ASSERT_LT(boundary, tokens.size());
      EXPECT_EQ(tokens[boundary], *start_of_turn) << boundary;
      for (const auto& [first, rows] : golden->images)
        EXPECT_FALSE(boundary > first && boundary < first + rows) << boundary;
    }
    EXPECT_GT(prompt->stable_boundary, golden->images[1].first + golden->images[1].second);
    std::printf("%s: stable boundary %u, prefix boundary %u\n", route.c_str(),
                prompt->stable_boundary, prompt->prefix_boundary);
    Activate(*vision_);
    auto media = Encode(*prompt);
    ASSERT_TRUE(media) << media.error();
    auto branch = vision_->branch(0);
    ASSERT_TRUE(branch) << branch.error();
    const std::array branches{*branch};
    // Teacher forced: each scored position's prompt is the one before it
    // (its prefix reused from the last, keyed by the media).
    const auto run = [&](bool inject) -> std::vector<std::vector<float>> {
      std::vector<std::vector<float>> out(golden->rows.size());
      EXPECT_TRUE(server_->SelectRequestBranches(*vision_, branches));
      EXPECT_TRUE((*branch)->Clear());
      for (std::size_t i = 0; i < golden->rows.size(); ++i) {
        const std::uint32_t p = golden->rows[i].position;
        const auto prefix = std::span(tokens).first(p);
        std::vector<rt::Llm::PromptMedia> spans;
        bool cut = false;
        for (const auto& span : media->spans) {
          if (span.first >= p) continue;
          if (span.first + span.rows > p) cut = true;
          spans.push_back(span);
        }
        if (cut) continue;
        auto begun = inject && !spans.empty() ? (*branch)->BeginMediaPrompt(prefix, spans)
                                              : (*branch)->BeginPrompt(prefix);
        EXPECT_TRUE(begun) << (begun ? "" : begun.error());
        if (!begun) break;
        auto& session = **begun;
        while (!session.done()) {
          auto advanced = session.Advance();
          EXPECT_TRUE(advanced) << (advanced ? "" : advanced.error());
          if (!advanced) break;
        }
        out[i] = session.last();
        EXPECT_TRUE(session.Finish());
      }
      EXPECT_TRUE(server_->EndRequestBranches(*vision_));
      return out;
    };
    const auto scored = Score(*golden, run(true), num("near_tie"));
    std::printf(
        "%s: %u rows, agree %u, near ties %u, hard %u; |nll| mean %.6g p99 %.6g; top-32 "
        "mean %.6g p99 %.6g\n",
        route.c_str(), scored.rows, scored.agree, scored.ties, scored.hard, scored.mean_nll,
        scored.p99_nll, scored.mean_topk, scored.p99_topk);
    EXPECT_EQ(scored.rows, golden->rows.size());
    EXPECT_LE(scored.mean_nll, num("mean_abs_nll_diff"));
    EXPECT_LE(scored.p99_nll, num("p99_abs_nll_diff"));
    EXPECT_LE(scored.mean_topk, num("mean_topk_diff"));
    EXPECT_LE(scored.p99_topk, num("p99_topk_diff"));
    EXPECT_LE(scored.hard, static_cast<std::uint32_t>(num("max_hard_mismatches")));
    const auto control = Score(*golden, run(false), num("near_tie"));
    std::printf("control (no rows): |nll| mean %.6g p99 %.6g, hard %u\n", control.mean_nll,
                control.p99_nll, control.hard);
    EXPECT_GT(control.mean_nll, num("mean_abs_nll_diff"));
  }
}

// Exact contamination gates over the batch paths: an image prompt joined
// in one prompt wave with two different text prompts of one length, and a
// text prompt beside two different images, are bit-equal; batched images'
// rows are each bit-equal to their own. The chat cohort (an image request
// beside a text request) run twice at one composition answers bit-equally;
// its answers beside the solo ones are printed, not gated (G1c's rule-11
// re-gate, docs/experiments/m35-gpt-oss-120b/prereg-g1c-gemma3-joined.json).
TEST_F(VisionServingGpu, ImagePromptsBatchWithTextPromptsExactly) {
  Activate(*vision_);
  auto shapes = Prepare(Ask(
      {chat::TextPart{"What is this?\n"}, Image("shapes.png"), chat::TextPart{"\nAnswer briefly."}},
      8));
  ASSERT_TRUE(shapes) << shapes.error();
  auto photo = Prepare(Ask(
      {chat::TextPart{"What is this?\n"}, Image("photo.jpg"), chat::TextPart{"\nAnswer briefly."}},
      8));
  ASSERT_TRUE(photo) << photo.error();
  ASSERT_EQ(shapes->tokens().size(), photo->tokens().size());
  auto shapes_media = Encode(*shapes);
  auto photo_media = Encode(*photo);
  ASSERT_TRUE(shapes_media && photo_media);
  // Two images in one encoding (one invocation each), against each alone.
  {
    const std::array views{&shapes_media->images[0], &photo_media->images[0]};
    auto batched = vision_->Encode(views);
    ASSERT_TRUE(batched) << batched.error();
    ASSERT_EQ(batched->size(), 2U);
    EXPECT_EQ((*batched)[0], shapes_media->rows[0]) << "an image's rows depend on its neighbour";
    EXPECT_EQ((*batched)[1], photo_media->rows[0]) << "an image's rows depend on its neighbour";
  }
  // Two text prompts of the image prompt's length, other content.
  const auto& ids = shapes->tokens();
  std::vector<std::int32_t> text_a(ids.size()), text_b(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    text_a[i] = 1000 + static_cast<std::int32_t>((i * 37) % 20000);
    text_b[i] = 1000 + static_cast<std::int32_t>((i * 53 + 11) % 20000);
  }
  auto tall = Prepare(Ask(
      {chat::TextPart{"What is this?\n"}, Image("tall.png"), chat::TextPart{"\nAnswer briefly."}},
      8));
  ASSERT_TRUE(tall) << tall.error();
  ASSERT_EQ(tall->tokens().size(), shapes->tokens().size());
  auto tall_media = Encode(*tall);
  ASSERT_TRUE(tall_media) << tall_media.error();
  std::size_t last_waves = 0;
  auto b0 = vision_->branch(0), b1 = vision_->branch(1);
  ASSERT_TRUE(b0 && b1);
  const std::array branches{*b0, *b1};
  ASSERT_TRUE(server_->SelectRequestBranches(*vision_, branches));
  // One joined wave: slot 0 the image prompt (or a text one), slot 1 its peer.
  const auto joined =
      [&](std::span<const std::int32_t> first, std::span<const rt::Llm::PromptMedia> first_media,
          std::span<const std::int32_t> second, std::span<const rt::Llm::PromptMedia> second_media)
      -> std::pair<std::vector<float>, std::vector<float>> {
    EXPECT_TRUE((*b0)->Clear());
    EXPECT_TRUE((*b1)->Clear());
    auto a = first_media.empty() ? (*b0)->BeginPrompt(first, 0, true)
                                 : (*b0)->BeginMediaPrompt(first, first_media, 0, true);
    auto b = second_media.empty() ? (*b1)->BeginPrompt(second, 0, true)
                                  : (*b1)->BeginMediaPrompt(second, second_media, 0, true);
    EXPECT_TRUE(a && b) << (a ? "" : a.error()) << (b ? "" : b.error());
    if (!a || !b) return {};
    std::array sessions{a->get(), b->get()};
    std::size_t waves = 0;
    while (!sessions[0]->done() || !sessions[1]->done()) {
      std::vector<rt::Llm::PromptSession*> active;
      for (auto* s : sessions)
        if (!s->done()) active.push_back(s);
      const bool together = active.size() == 2 && active[0]->CanJoin(*active[1]);
      if (!together) {
        // Reuse and checkpoint units first (each alone), so both reach
        // their chunks; then a chunk that cannot join runs alone.
        auto* next = active[0];
        for (auto* s : active)
          if (auto unit = s->NextUnit();
              unit && unit->phase != rt::Llm::PromptSession::Phase::kChunk) {
            next = s;
            break;
          }
        auto advanced = next->Advance();
        EXPECT_TRUE(advanced) << (advanced ? "" : advanced.error());
        if (!advanced) break;
        continue;
      }
      std::vector<rt::PrefillGoOn> go_on(2);
      auto ran = vision_->RunPromptWave(active, go_on);
      EXPECT_TRUE(ran) << (ran ? "" : ran.error());
      if (!ran) break;
      ++waves;
    }
    last_waves = waves;
    std::pair<std::vector<float>, std::vector<float>> out{sessions[0]->last(), sessions[1]->last()};
    EXPECT_TRUE(sessions[0]->Finish());
    EXPECT_TRUE(sessions[1]->Finish());
    return out;
  };
  std::printf("prefill wave capacity %zu\n", vision_->prefill_wave_capacity());
  // Two image prompts of one layout join one prompt wave (their chunks
  // are equal): the first's logits are bit-equal beside either image.
  const auto beside_photo = joined(ids, shapes_media->spans, photo->tokens(), photo_media->spans);
  EXPECT_GT(last_waves, 0U) << "two image prompts of one layout never joined";
  const auto beside_tall = joined(ids, shapes_media->spans, tall->tokens(), tall_media->spans);
  EXPECT_GT(last_waves, 0U) << "two image prompts of one layout never joined";
  ASSERT_FALSE(beside_photo.first.empty());
  EXPECT_EQ(beside_photo.first, beside_tall.first)
      << "an image prompt's logits depend on its image peer";
  EXPECT_NE(beside_photo.second, beside_tall.second) << "the peers' own logits should differ";
  // Beside text prompts of its length: a model whose joined prefill takes
  // equal chunks only (Batching::equal_prefill, Gemma 3's) runs an image
  // prompt's span-aligned chunks apart from a text prompt's, so the waves
  // joined are reported, and the logits are bit-equal either way.
  const auto with_a = joined(ids, shapes_media->spans, text_a, {});
  const std::size_t text_waves = last_waves;
  const auto with_b = joined(ids, shapes_media->spans, text_b, {});
  std::printf("image and text prompts joined in %zu prompt waves\n", text_waves);
  ASSERT_FALSE(with_a.first.empty());
  EXPECT_EQ(with_a.first, with_b.first) << "an image prompt's logits depend on its text peer";
  ASSERT_TRUE(server_->EndRequestBranches(*vision_));

  // The cooperative route: an image request and a text request in one
  // cohort answer what each answers alone (greedy). Both share a system
  // prompt longer than the serving floor of a shared prefix
  // (kMinServingSharedPrefixTokens, 64 tokens): under memory pressure the
  // alone runs leave one shared-prefix checkpoint, its rows up to the prefix
  // boundary.
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto with_system = [](rt::api::ChatRequest request) {
    request.messages.insert(
        request.messages.begin(),
        {.role = rt::api::Role::kSystem,
         .content = chat::Content(std::string(
             "You are a careful assistant who answers questions about pictures and about the "
             "world. Keep each answer short and concrete, name the things you see or know "
             "plainly, prefer common words over rare ones, never invent details that are not "
             "there, and say so when you are unsure. Write in complete sentences, use no "
             "markdown headings, and do not repeat the question back before you answer it.")),
         .reasoning = std::nullopt});
    return request;
  };
  const auto image_request = with_system(
      Ask({chat::TextPart{"Describe this picture in one sentence.\n"}, Image("shapes.png")}, 24));
  const auto text_request = with_system(Ask({chat::TextPart{"Name three primary colors."}}, 24));
  const auto alone = [&](const rt::api::ChatRequest& request) {
    TestExchange exchange;
    auto done = backend.Complete(request, exchange);
    EXPECT_TRUE(done) << (done ? "" : done.error().message);
    return exchange.content;
  };
  const std::string image_alone = alone(image_request);
  // A shared-prefix checkpoint is a reuse cache, written only under memory
  // pressure (D-055 as amended 2026-12-17): a reclaim of the image request's
  // idle conversation puts this residency under it before the text request.
  ASSERT_GT(server_->Reclaim(1, true, "shared-prefix test pressure", nullptr, std::nullopt, false,
                             nullptr, 0, {}, nullptr, /*allow_weights=*/false),
            0U)
      << Log();
  ASSERT_TRUE(vision_->residency().pressure);
  const std::string text_alone = alone(text_request);
  std::printf("image alone: %s\ntext alone: %s\n", image_alone.c_str(), text_alone.c_str());
  EXPECT_FALSE(image_alone.empty());
  // The cohort twice at one composition: bit-equal (reproducible). Its
  // answers beside the solo ones are printed, not gated: batch shapes
  // change bits (G1c, prereg-g1c-gemma3-joined.json; quality is
  // AJoinedImagePromptScoresWithinTheBounds').
  // A run's composition includes what its prompts reuse: a shared-prefix
  // checkpoint (Llm::shared_prefix_checkpoints_) captured earlier under
  // another batch composition restores those rows with that composition's
  // bits, so a cohort that restores one answers otherwise than one that
  // computes the rows in its joined wave (G1c: g1c-jM). Starting from all
  // branches cleared, every cohort deterministically reuses the retained
  // shared-prefix checkpoint; without clearing branches, a subsequent cohort
  // deterministically prefers the retained branches' longer turn checkpoints.
  // The repeat check below therefore clears every branch and drops shared-prefix
  // checkpoints for a fixed uncached composition, and also verifies repeated
  // restored cohorts are deterministic.
  const auto drop_checkpoints = [&] {
    while (vision_->shared_prefix_checkpoints() > 0)
      (void)vision_->DropOldestSharedPrefixCheckpoint();
  };
  const auto clear = [&] {
    std::vector<rt::Llm::Branch*> all;
    all.reserve(vision_->branches());
    for (std::size_t i = 0; i < vision_->branches(); ++i) {
      auto b = vision_->branch(i);
      EXPECT_TRUE(b) << (b ? "" : b.error());
      if (!b) return;
      all.push_back(*b);
    }
    EXPECT_TRUE(server_->SelectRequestBranches(*vision_, all));
    for (auto* b : all) EXPECT_TRUE(b->Clear());
    EXPECT_TRUE(server_->EndRequestBranches(*vision_));
  };
  const auto cohort = [&](bool clear_branches = true) {
    if (clear_branches) clear();
    std::array<TestExchange, 2> exchanges;
    std::vector<std::unique_ptr<rt::api::CooperativeBackend::Work>> works;
    for (std::size_t i = 0; i < 2; ++i) {
      const auto& request = i == 0 ? image_request : text_request;
      auto started = backend.Start({.options = request}, exchanges[i]);
      EXPECT_TRUE(started) << (started ? "" : started.error().message);
      if (!started) break;
      EXPECT_TRUE(*started) << "the cooperative request was deferred";
      if (!*started) break;
      works.push_back(std::move(*started));
    }
    // Every live owner in each unit; a terminal one is retired at once (the
    // server's contract), the rest go on.
    std::vector<rt::api::CooperativeBackend::Work*> owners;
    for (auto& w : works) owners.push_back(w.get());
    const auto retire = [&](rt::api::CooperativeBackend::Work* w) {
      const auto retired = backend.Retire(*w);
      if (!retired.references_retired) std::abort();
      EXPECT_TRUE(retired.result) << (retired.result ? "" : retired.result.error().message);
    };
    for (std::size_t step = 0; step < 4096 && !owners.empty(); ++step) {
      std::erase_if(owners, [&](auto* w) {
        if (!w->terminal()) return false;
        retire(w);
        return true;
      });
      if (owners.empty()) break;
      const auto unit = backend.NextUnit(owners);
      const auto advanced = unit ? backend.Advance(owners)
                                 : std::expected<void, std::string>(std::unexpected(unit.error()));
      if (!advanced) {
        ADD_FAILURE() << advanced.error();
        for (auto* w : owners) {
          w->Cancel();
          retire(w);
        }
        owners.clear();
      }
    }
    for (auto* w : owners) {
      w->Cancel();
      retire(w);
    }
    return std::pair{exchanges[0].content, exchanges[1].content};
  };
  // With what the earlier requests left: cleared cohorts deterministically
  // reuse the shared-prefix checkpoint on every run; an uncleared cohort
  // deterministically prefers the retained branches' longer turn checkpoints.
  ASSERT_EQ(vision_->shared_prefix_checkpoints(), 1U) << Log();
  const std::uint64_t reuses_before_1 = vision_->shared_prefix_reuses();
  const auto restored_1 = cohort(/*clear_branches=*/true);
  const std::uint64_t reused_1 = vision_->shared_prefix_reuses() - reuses_before_1;
  EXPECT_EQ(reused_1, 2U);
  const std::uint64_t reuses_before_2 = vision_->shared_prefix_reuses();
  const auto restored_2 = cohort(/*clear_branches=*/true);
  const std::uint64_t reused_2 = vision_->shared_prefix_reuses() - reuses_before_2;
  EXPECT_EQ(reused_2, 2U);
  EXPECT_EQ(restored_2, restored_1) << "two cleared restored cohorts answered two ways";
  const std::uint64_t reuses_before_3 = vision_->shared_prefix_reuses();
  const auto retained_3 = cohort(/*clear_branches=*/false);
  const std::uint64_t reused_3 = vision_->shared_prefix_reuses() - reuses_before_3;
  EXPECT_EQ(reused_3, 0U) << "longer retained turn checkpoints should beat the shared prefix";
  std::printf(
      "cohorts with 1 shared-prefix checkpoint: cleared reuse %llu/%llu, retained reuse %llu; "
      "image: %s\ntext: %s\n",
      static_cast<unsigned long long>(reused_1), static_cast<unsigned long long>(reused_2),
      static_cast<unsigned long long>(reused_3), restored_1.first.c_str(),
      restored_1.second.c_str());
  (void)retained_3;
  // The repeat check at one fixed composition.
  drop_checkpoints();
  const auto first = cohort();
  drop_checkpoints();
  const auto again = cohort();
  std::printf("cohort image: %s (solo %s)\ncohort text: %s (solo %s)\n", first.first.c_str(),
              first.first == image_alone ? "equal" : "differs", first.second.c_str(),
              first.second == text_alone ? "equal" : "differs");
  EXPECT_FALSE(first.first.empty());
  EXPECT_EQ(again, first) << "one cohort composition answered two ways";
  const auto extra = vision_->extra();
  std::printf("vision: %s\n", extra.c_str());
}

// The quality of a joined image prompt (G1c, as P3a-3b's Gemma 4 test):
// mtmd's two-image prompt, its answer teacher-forced
// (GenerateOptions::teacher) through decode steps joined with a decoding
// text peer, scored at every golden row after the images (positions 527 to
// 576: the answer) against mtmd's golden under bounds-gemma3-v2.json (the
// registered whole-prompt bounds; Gemma 3 has no answer-only registration);
// the same decode alone is scored too. The joined-vs-solo difference is
// printed, not gated. Exact: the joined arm run twice at its composition is
// bit-equal (docs/experiments/m35-gpt-oss-120b/prereg-g1c-gemma3-joined.json).
// Last, the joined arm with the prompt's rows up to its prefix boundary
// restored from a shared-prefix checkpoint a solo prefill captured is held
// to the same bounds (the orchestrator's addition, 2026-11-06).
TEST_F(VisionServingGpu, AJoinedImagePromptScoresWithinTheBounds) {
  const fs::path bounds_path =
      gd::DefaultPaths().experiments / kExperiment / "bounds-gemma3-v2.json";
  const std::string bounds_text = ReadText(bounds_path);
  ASSERT_FALSE(bounds_text.empty()) << bounds_path;
  std::printf("bounds %s sha256 %s\n", bounds_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(bounds_text).Finish()).c_str());
  auto bounds = json::Parse(bounds_text);
  ASSERT_TRUE(bounds.has_value());
  const auto lb = *bounds->root().find("logits");
  const auto num = [&](std::string_view key) { return *lb.find(key)->float64(); };
  auto golden = LoadLogits();
  ASSERT_TRUE(golden.has_value()) << golden.error();
  auto parsed = rt::api::ParseChatRequest(OpenAiBody("shapes.png", "photo.jpg"), memory_.get());
  ASSERT_TRUE(parsed) << parsed.error().message;
  auto prompt = Prepare(*parsed);
  ASSERT_TRUE(prompt) << prompt.error();
  const auto& tokens = prompt->tokens();
  std::uint32_t images_end = 0;
  for (const auto& [first, rows] : golden->images) images_end = std::max(images_end, first + rows);
  std::size_t tail = 0;
  while (tail < golden->rows.size() && golden->rows[tail].position <= images_end) ++tail;
  ASSERT_LT(tail, golden->rows.size());
  const std::uint32_t start = golden->rows[tail].position;
  const std::size_t n = golden->rows.size() - tail;
  for (std::size_t k = 0; k < n; ++k) ASSERT_EQ(golden->rows[tail + k].position, start + k);
  // The registered subset (prereg-g1c-gemma3-joined.json): positions 527-576.
  ASSERT_EQ(start, 527U);
  ASSERT_EQ(n, 50U);
  ASSERT_GE(tokens.size(), start + n);
  for (std::size_t k = 0; k < n; ++k) ASSERT_EQ(tokens[start + k], golden->ids[start + k]) << k;
  const auto teacher_span = std::span(tokens).subspan(start, n);
  const std::vector<std::int32_t> teacher(teacher_span.begin(), teacher_span.end());

  Activate(*vision_);
  auto media = Encode(*prompt);
  ASSERT_TRUE(media) << media.error();
  auto peer_prompt = Prepare(Ask({chat::TextPart{"Count from one to twenty in words."}}, 8));
  ASSERT_TRUE(peer_prompt) << peer_prompt.error();
  const auto& peer_tokens = peer_prompt->tokens();
  // The peer decodes a fixed continuation (its own prompt again), so every
  // arm's composition is the same.
  std::vector<std::int32_t> peer_teacher;
  while (peer_teacher.size() < n + 8)
    peer_teacher.insert(peer_teacher.end(), peer_tokens.begin(), peer_tokens.end());
  peer_teacher.resize(n + 8);
  auto b0 = vision_->branch(0);
  auto b1 = vision_->branch(1);
  ASSERT_TRUE(b0 && b1);
  const std::array branches{*b0, *b1};

  // One arm: the image prompt's rows after its images, teacher-forced
  // through decode steps, beside the decoding peer when `joined`.
  const auto arm = [&](bool joined,
                       std::uint32_t prefix_boundary = 0) -> std::vector<std::vector<float>> {
    std::vector<std::vector<float>> scored(golden->rows.size());
    EXPECT_TRUE(server_->SelectRequestBranches(*vision_, branches));
    EXPECT_TRUE((*b0)->Clear());
    EXPECT_TRUE((*b1)->Clear());
    const auto prefill = [&](rt::Llm::Branch& branch, std::span<const std::int32_t> prefix,
                             std::span<const rt::Llm::PromptMedia> spans, std::uint32_t boundary) {
      auto begun = spans.empty() ? branch.BeginPrompt(prefix)
                                 : branch.BeginMediaPrompt(prefix, spans, 0, false, boundary);
      EXPECT_TRUE(begun) << (begun ? "" : begun.error());
      if (!begun) return std::vector<float>{};
      auto& session = **begun;
      while (!session.done()) {
        auto advanced = session.Advance();
        EXPECT_TRUE(advanced) << (advanced ? "" : advanced.error());
        if (!advanced) break;
      }
      std::vector<float> last = session.last();
      EXPECT_TRUE(session.Finish());
      return last;
    };
    rt::GenerateOptions peer_options;
    peer_options.max_tokens = static_cast<std::uint32_t>(peer_teacher.size());
    peer_options.stop = false;
    peer_options.teacher = peer_teacher;
    rt::Generation peer_out;
    std::unique_ptr<rt::Llm::GenerationSession> peer;
    if (joined) {
      const auto last = prefill(**b1, peer_tokens, {}, 0);
      auto began = (*b1)->BeginGeneration(last, peer_options, peer_out);
      EXPECT_TRUE(began) << (began ? "" : began.error());
      if (began) peer = std::move(*began);
      // The peer is decoding when the image request joins.
      for (int step = 0; peer && step < 4; ++step) {
        const std::array one{peer.get()};
        EXPECT_TRUE(vision_->RunGenerationWave(one));
      }
    }
    const auto last = prefill(**b0, std::span(tokens).first(start), media->spans, prefix_boundary);
    rt::GenerateOptions options;
    options.max_tokens = static_cast<std::uint32_t>(n);
    options.stop = false;
    options.keep_logits = true;
    options.teacher = teacher;
    rt::Generation out;
    auto began = (*b0)->BeginGeneration(last, options, out);
    EXPECT_TRUE(began) << (began ? "" : began.error());
    if (began) {
      auto& image = **began;
      while (!image.done()) {
        std::vector<rt::Llm::GenerationSession*> wave{&image};
        if (peer && !peer->done()) wave.push_back(peer.get());
        auto ran = vision_->RunGenerationWave(wave);
        EXPECT_TRUE(ran) << (ran ? "" : ran.error());
        if (!ran) break;
      }
      EXPECT_TRUE(image.Finish());
    }
    if (peer) {
      peer->Cancel();
      EXPECT_TRUE(peer->Finish());
    }
    EXPECT_TRUE(server_->EndRequestBranches(*vision_));
    EXPECT_EQ(out.tokens, teacher);
    EXPECT_EQ(out.logits.size(), n);
    for (std::size_t k = 0; k < std::min(n, out.logits.size()); ++k)
      scored[tail + k] = std::move(out.logits[k]);
    return scored;
  };
  const auto report = [&](std::string_view what, const Scored& s) {
    std::printf(
        "gemma3 %.*s: %u rows, agree %u, near ties %u, hard %u; |nll| mean %.6g p99 %.6g; "
        "top-32 mean %.6g p99 %.6g\n",
        static_cast<int>(what.size()), what.data(), s.rows, s.agree, s.ties, s.hard, s.mean_nll,
        s.p99_nll, s.mean_topk, s.p99_topk);
    EXPECT_EQ(s.rows, n) << what;
    EXPECT_LE(s.mean_nll, num("mean_abs_nll_diff")) << what;
    EXPECT_LE(s.p99_nll, num("p99_abs_nll_diff")) << what;
    EXPECT_LE(s.mean_topk, num("mean_topk_diff")) << what;
    EXPECT_LE(s.p99_topk, num("p99_topk_diff")) << what;
    EXPECT_LE(s.hard, static_cast<std::uint32_t>(num("max_hard_mismatches"))) << what;
  };
  const auto solo = arm(false);
  report("decode alone", Score(*golden, solo, num("near_tie")));
  const auto joined = arm(true);
  report("decode joined", Score(*golden, joined, num("near_tie")));
  double worst = 0;
  for (std::size_t i = tail; i < golden->rows.size(); ++i)
    for (std::size_t v = 0; v < std::min(solo[i].size(), joined[i].size()); ++v)
      worst = std::max(worst, std::abs(double{solo[i][v]} - double{joined[i][v]}));
  std::printf("joined vs alone (printed, not gated): worst logit difference %.6g\n", worst);
  EXPECT_EQ(arm(true), joined) << "the joined arm answered two ways at one composition";

  // The same joined decode after the prompt's rows up to its prefix
  // boundary were restored from a shared-prefix checkpoint captured by a
  // solo prefill (another composition): it may change the bits, not the
  // quality (G1c; ImagePromptsBatchWithTextPromptsExactly's first cohort).
  // Gemma 3's prefix boundary here is 1 (the BOS row the requests share),
  // the same checkpoint the chat cohort restores.
  const std::uint32_t boundary = prompt->prefix_boundary;
  ASSERT_GE(boundary, 1U) << "the prompt declares no shared prefix";
  ASSERT_LE(boundary, start);
  // A shared-prefix checkpoint is a reuse cache, written only under memory
  // pressure (D-055 as amended 2026-12-17): a reclaim of the arms' idle
  // conversations puts this residency under it.
  ASSERT_GT(server_->Reclaim(1, true, "shared-prefix test pressure", nullptr, std::nullopt, false,
                             nullptr, 0, {}, nullptr, /*allow_weights=*/false),
            0U);
  ASSERT_TRUE(vision_->residency().pressure);
  while (vision_->shared_prefix_checkpoints() > 0)
    (void)vision_->DropOldestSharedPrefixCheckpoint();
  (void)arm(false, boundary);  // captures the checkpoint at the boundary
  ASSERT_EQ(vision_->shared_prefix_checkpoints(), 1U) << "no shared-prefix checkpoint was captured";
  const std::uint64_t reuses = vision_->shared_prefix_reuses();
  const auto restored = arm(true, boundary);
  const std::uint64_t reused = vision_->shared_prefix_reuses() - reuses;
  std::printf("restored prefix: %llu shared-prefix reuse(s) of %u rows\n",
              static_cast<unsigned long long>(reused), boundary);
  EXPECT_GE(reused, 1U) << "the joined arm did not restore the checkpoint";
  report("decode joined, prefix restored", Score(*golden, restored, num("near_tie")));
}

// A swap away and back with the vision model resident: both halves page
// out and back in, and the image prompt's logits are bit-equal.
TEST_F(VisionServingGpu, SwapsAwayAndBackExactly) {
  Activate(*vision_);
  auto prompt = Prepare(Ask({chat::TextPart{"What is this?\n"}, Image("photo.jpg")}, 8));
  ASSERT_TRUE(prompt) << prompt.error();
  auto media = Encode(*prompt);
  ASSERT_TRUE(media) << media.error();
  auto branch = vision_->branch(0);
  ASSERT_TRUE(branch);
  const std::array branches{*branch};
  ASSERT_TRUE(server_->SelectRequestBranches(*vision_, branches));
  auto before = Last(**branch, prompt->tokens(), media->spans);
  ASSERT_TRUE(before) << before.error();
  ASSERT_TRUE(server_->EndRequestBranches(*vision_));
  ASSERT_TRUE((*branch)->Clear());
  Activate(*away_);
  EXPECT_EQ(server_->resident(), away_);
  Activate(*vision_);
  auto again = Encode(*prompt);
  ASSERT_TRUE(again) << again.error();
  EXPECT_EQ(again->rows, media->rows) << "the encoder's rows changed across a swap";
  ASSERT_TRUE(server_->SelectRequestBranches(*vision_, branches));
  auto after = Last(**branch, prompt->tokens(), again->spans);
  ASSERT_TRUE(after) << after.error();
  ASSERT_TRUE(server_->EndRequestBranches(*vision_));
  EXPECT_EQ(*after, *before) << "an image prompt's logits changed across a swap";
}

// A cancelled encoding, and an image prompt cancelled between its units
// (the serial route, its client gone after its first chunk), leave the
// next request exact.
TEST_F(VisionServingGpu, CancelledImageRequestLeavesTheNextExact) {
  Activate(*vision_);
  auto prompt = Prepare(Ask({chat::TextPart{"What is this?\n"}, Image("tall.png")}, 8));
  ASSERT_TRUE(prompt) << prompt.error();
  auto media = Encode(*prompt);
  ASSERT_TRUE(media) << media.error();
  // Cancelled after the first image's invocation ran on the device: the
  // second is never encoded, and the next encoding of all three is exact.
  const std::array views{&media->images[0], &media->images[0], &media->images[0]};
  const auto before = vision_->images_encoded();
  int asked = 0;
  auto cancelled = vision_->Encode(views, [&] { return asked++ < 2; });
  ASSERT_FALSE(cancelled);
  EXPECT_EQ(cancelled.error(), "cancelled");
  EXPECT_EQ(vision_->images_encoded(), before + 1) << "the first image's GPU work ran";
  auto again = vision_->Encode(views);
  ASSERT_TRUE(again) << again.error();
  for (const auto& rows : *again) EXPECT_EQ(rows, media->rows[0]);

  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto request = Ask({chat::TextPart{"Describe this picture in one sentence.\n"},
                            Image("tall.png"), chat::TextPart{std::string(400, 'x')}},
                           16);
  TestExchange first;
  auto done = backend.Complete(request, first);
  ASSERT_TRUE(done) << done.error().message;
  TestExchange gone;
  gone.cancel_after_prefill = 1;
  (void)backend.Complete(request, gone);
  EXPECT_TRUE(gone.cancelled);
  TestExchange next;
  auto exact = backend.Complete(request, next);
  ASSERT_TRUE(exact) << exact.error().message;
  EXPECT_EQ(next.content, first.content);
  EXPECT_TRUE(backend.healthy()) << backend.failure();
}

// B1: client-sized images. A 4032x3024 phone JPEG and three 1920x1080
// screenshots at the model's default context (4,096) are taken: each image
// costs the encoder's 256 rows (not a patch-grid estimate), its pixels
// bounded by the memory its decode needs.
// MediaIn: WebP and HEIC inputs end to end through FFmpeg (the media
// module), refused with 400 by the copyleft-disabled build. The lossless
// WebP holds source.png's pixels exactly (media_decode_test), so its greedy
// answer must equal the PNG's: same pixels, same rows, same tokens. Exact
// at one composition: both start from no retained rows (what an earlier
// request left would be restored with its own composition's bits).
TEST_F(VisionServingGpu, WebpAndHeicInputsAreTakenEndToEnd) {
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  auto media = [](std::string_view file, std::string_view type) {
    const std::string bytes = ReadText(fs::path(LLMP_MEDIA_IMAGES) / file);
    return chat::ImagePart{.media_type = std::string(type),
                           .source = std::format("data:{};base64,{}", type, Base64(bytes)),
                           .estimated_tokens = 0};
  };
  auto answer = [&](chat::ImagePart image) -> std::expected<std::string, rt::api::Error> {
    const auto request =
        Ask({chat::TextPart{"Describe this picture in one sentence.\n"}, std::move(image)}, 16);
    TestExchange exchange;
    auto done = backend.Complete(request, exchange);
    if (!done) return std::unexpected(done.error());
    return exchange.content;
  };
  if (!chat::media::Available()) {
    for (const char* file : {"webp-lossless.webp", "photo.heic"}) {
      auto refused = answer(media(file, "image/webp"));
      ASSERT_FALSE(refused.has_value()) << file;
      EXPECT_EQ(refused.error().status, 400) << refused.error().message;
    }
    return;
  }
  const auto forget = [&] {
    std::vector<rt::Llm::Branch*> all;
    for (std::size_t i = 0; i < vision_->branches(); ++i) {
      auto b = vision_->branch(i);
      ASSERT_TRUE(b) << b.error();
      all.push_back(*b);
    }
    auto selected = server_->SelectRequestBranches(*vision_, all);
    ASSERT_TRUE(selected) << selected.error();
    for (auto* b : all) EXPECT_TRUE(b->Clear());
    auto ended = server_->EndRequestBranches(*vision_);
    ASSERT_TRUE(ended) << ended.error();
    while (vision_->shared_prefix_checkpoints() > 0)
      (void)vision_->DropOldestSharedPrefixCheckpoint();
  };
  // Branches are selected on the resident model: an earlier case may have
  // left the other one resident, so a first request brings this one back.
  auto resident = answer(media("source.png", "image/png"));
  ASSERT_TRUE(resident) << resident.error().message;
  ASSERT_NO_FATAL_FAILURE(forget());
  auto png = answer(media("source.png", "image/png"));
  ASSERT_TRUE(png) << png.error().message;
  ASSERT_NO_FATAL_FAILURE(forget());
  auto webp = answer(media("webp-lossless.webp", "image/webp"));
  ASSERT_TRUE(webp) << webp.error().message;
  EXPECT_EQ(*webp, *png);
  for (const char* file : {"webp-lossy.webp", "photo.heic", "heic-orient6.heic", "photo.avif"}) {
    auto done = answer(media(file, file[0] == 'w' ? "image/webp" : "image/heic"));
    ASSERT_TRUE(done) << file << ": " << done.error().message;
    EXPECT_FALSE(done->empty()) << file;
    std::printf("%s: %s\n", file, done->c_str());
  }
  std::printf("source.png: %s\n", png->c_str());
  EXPECT_TRUE(backend.healthy()) << backend.failure();
}

TEST_F(VisionServingGpu, PhonePhotosAndScreenshotsAreTaken) {
  ASSERT_EQ(vision_->usable_context() >= 4096 - 64, true) << vision_->usable_context();
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  {
    const auto request =
        Ask({chat::TextPart{"Describe this photo in one sentence.\n"}, Image("large.jpg")}, 24);
    auto prompt = Prepare(request);
    ASSERT_TRUE(prompt) << prompt.error();
    EXPECT_EQ(prompt->media_first.size(), 1U);
    TestExchange exchange;
    auto done = backend.Complete(request, exchange);
    ASSERT_TRUE(done) << done.error().message;
    std::printf("large.jpg: %s\n", exchange.content.c_str());
    EXPECT_FALSE(exchange.content.empty());
  }
  {
    const auto request = Ask({chat::TextPart{"What do these screenshots show?\n"},
                              Image("screen1.png"), Image("screen2.png"), Image("screen3.png")},
                             24);
    auto prompt = Prepare(request);
    ASSERT_TRUE(prompt) << prompt.error();
    ASSERT_EQ(prompt->media_first.size(), 3U);
    EXPECT_LT(prompt->tokens().size(), 3U * 256U + 64U);
    TestExchange exchange;
    auto done = backend.Complete(request, exchange);
    ASSERT_TRUE(done) << done.error().message;
    std::printf("screenshots: %s\n", exchange.content.c_str());
    EXPECT_FALSE(exchange.content.empty());
  }
  EXPECT_TRUE(backend.healthy()) << backend.failure();
}

// S1: an image request joins a cohort whose peer is already decoding. Its
// encoding runs beneath the cohort's lease (the peer's state kept leased);
// the text peer answers exactly what it answers alone. The joining image
// request's answer is held exact at its composition (the cohort run twice
// answers bit-equal), and its solo answer is printed, not required: a
// joined decode beside a peer may change bits (rule 11, gates measure
// quality; the joined image answer's quality is
// AJoinedImagePromptScoresWithinTheBounds'). Re-registered in P3a-3c, where
// the libjpeg-turbo decode of photo.jpg moved its solo answer a word.
// Without drafts (this fixture's history_rows = 0) the peer decodes plain,
// its next step queued ahead on the stream: the encoder drains it before
// replacing the cohort's lease (VisionLlm::Encode; M6 F27a).
TEST_F(VisionServingGpu, AnImageJoinsACohortWhosePeerIsDecoding) {
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto text_request = Ask({chat::TextPart{"Count from one to twenty in words."}}, 48);
  // Three images pending at once beside the decoding peer (one invocation
  // each, the peer's decode waiting for them: the longest unit is timed).
  const auto image_request = Ask({chat::TextPart{"Describe these pictures in one sentence.\n"},
                                  Image("shapes.png"), Image("photo.jpg"), Image("tall.png")},
                                 24);
  const auto alone = [&](const rt::api::ChatRequest& request) {
    std::vector<Member> one(1);
    TestExchange exchange;
    one[0].request = &request;
    one[0].exchange = &exchange;
    Drive(backend, one);
    EXPECT_TRUE(one[0].result && *one[0].result)
        << (one[0].result && !*one[0].result ? one[0].result->error().message : "");
    return exchange.content;
  };
  const std::string text_alone = alone(text_request);
  const std::string image_alone = alone(image_request);
  std::array<std::string, 2> joined_image;
  for (std::size_t run = 0; run < 2; ++run) {
    std::array<TestExchange, 2> exchanges;
    std::vector<Member> members(2);
    members[0].request = &text_request;
    members[0].exchange = &exchanges[0];
    members[1].request = &image_request;
    members[1].exchange = &exchanges[1];
    // The image request starts once the peer has decoded a few tokens.
    members[1].start = [&] { return exchanges[0].content.size() >= 8; };
    const double longest = Drive(backend, members);
    std::printf("3 images pending beside a decoding peer: longest unit %.3f s\n", longest);
    for (const auto& m : members)
      EXPECT_TRUE(m.result && *m.result)
          << (m.result && !*m.result ? m.result->error().message : "");
    EXPECT_EQ(exchanges[0].content, text_alone) << "the decoding peer's answer changed";
    joined_image[run] = exchanges[1].content;
  }
  std::printf("image alone: %s\nimage joined: %s\n", image_alone.c_str(), joined_image[0].c_str());
  EXPECT_EQ(joined_image[0], joined_image[1])
      << "the joined cohort is not exact at its composition";
  const auto extra = vision_->extra();
  std::printf("vision: %s\n", extra.c_str());
  EXPECT_NE(extra.find("\"under_cohort_lease\":6"), std::string::npos)
      << "the joining images were not encoded beneath the cohort's lease";
  EXPECT_TRUE(backend.healthy()) << backend.failure();
}

// S6: a follow-up turn of an image conversation reuses the whole first
// turn (its image's rows included): branch choice and reuse compare the
// image's media keys.
TEST_F(VisionServingGpu, AFollowUpTurnReusesTheImagePrefix) {
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  auto first = Ask({chat::TextPart{"What shapes are in this picture?\n"}, Image("shapes.png")}, 24);
  TestExchange one;
  std::vector<Member> turn(1);
  turn[0].request = &first;
  turn[0].exchange = &one;
  Drive(backend, turn);
  ASSERT_TRUE(turn[0].result && *turn[0].result);
  auto prompt = Prepare(first);
  ASSERT_TRUE(prompt) << prompt.error();
  const std::size_t first_prompt = prompt->tokens().size();
  // Turn 2: the same conversation, the answer, and a new question.
  auto second = first;
  second.messages.push_back({.role = rt::api::Role::kAssistant,
                             .content = chat::Content(one.content),
                             .reasoning = std::nullopt});
  second.messages.push_back({.role = rt::api::Role::kUser,
                             .content = chat::Content(std::string("Which one is blue?")),
                             .reasoning = std::nullopt});
  TestExchange two;
  turn.clear();
  turn.emplace_back();
  turn[0].request = &second;
  turn[0].exchange = &two;
  Drive(backend, turn);
  ASSERT_TRUE(turn[0].result && *turn[0].result)
      << (turn[0].result && !*turn[0].result ? turn[0].result->error().message : "");
  const auto cached = (*turn[0].result)->cached_tokens;
  std::printf("turn 1 prompt %zu tokens; turn 2 reused %u: %s\n", first_prompt, cached,
              two.content.c_str());
  EXPECT_GE(cached, first_prompt) << "the follow-up did not reuse the first turn's image prefix";
  // The same follow-up with another image in the first turn reuses nothing
  // of the first image: at most the text before it.
  auto other = second;
  other.messages[0] =
      Ask({chat::TextPart{"What shapes are in this picture?\n"}, Image("photo.jpg")}, 24)
          .messages[0];
  TestExchange three;
  turn.clear();
  turn.emplace_back();
  turn[0].request = &other;
  turn[0].exchange = &three;
  Drive(backend, turn);
  ASSERT_TRUE(turn[0].result && *turn[0].result);
  ASSERT_FALSE(prompt->media_first.empty());
  std::printf("another image: reused %u (its image starts at %u)\n",
              (*turn[0].result)->cached_tokens, prompt->media_first[0]);
  EXPECT_LE((*turn[0].result)->cached_tokens, prompt->media_first[0])
      << "a different image reused the first image's rows";
}

// S4: a hung encoding (its encoder's weight reads held, the node's
// patience cancelling it: rung 1) is recovered through the hang ladder's
// rung 2 on the serial path and in a cohort; the next request is exact.
TEST_F(VisionServingGpu, AHungEncodingIsRecoveredOnBothPaths) {
  class Patience final : public llmp::engine::Patience {
   public:
    void Begin() override {}
    void End() override {}
    llmp::engine::WaitVerdict Check(const llmp::engine::WaitState& wait,
                                    std::uint64_t /*progress*/) override {
      if (!wait.cancelled &&
          std::chrono::steady_clock::now() - wait.progressed >= std::chrono::seconds(5))
        return llmp::engine::WaitVerdict::kCancel;
      return llmp::engine::WaitVerdict::kWait;
    }
  } patience;
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto request =
      Ask({chat::TextPart{"Describe this picture in one sentence.\n"}, Image("photo.jpg")}, 16);
  TestExchange first;
  ASSERT_TRUE(backend.Complete(request, first));
  // The encoder's weights evicted, so its next encoding reads them.
  const auto evict = [&] {
    ASSERT_EQ(server_->resident(), vision_);
    auto evicted = server_->node().Evict(vision_->encoder_weights());
    ASSERT_TRUE(evicted) << evicted.error();
  };
  server_->SetPatience(&patience);
  for (const bool cohort : {false, true}) {
    SCOPED_TRACE(cohort ? "cohort" : "serial");
    if (server_->resident() != vision_) Activate(*vision_);
    evict();
    hold_.store(true);
    TestExchange hung;
    std::optional<std::expected<rt::api::Completion, rt::api::Error>> result;
    if (cohort) {
      std::vector<Member> one(1);
      one[0].request = &request;
      one[0].exchange = &hung;
      Drive(backend, one);
      result = std::move(one[0].result);
    } else {
      result = backend.Complete(request, hung);
    }
    hold_.store(false);
    ASSERT_TRUE(result);
    ASSERT_FALSE(*result) << "a hung encoding answered";
    EXPECT_EQ(result->error().status, 503) << result->error().message;
    EXPECT_TRUE(backend.healthy()) << backend.failure();
    TestExchange next;
    auto exact = backend.Complete(request, next);
    ASSERT_TRUE(exact) << exact.error().message << "\n" << Log();
    EXPECT_EQ(next.content, first.content);
  }
  server_->SetPatience(nullptr);
  EXPECT_NE(Log().find("rung 2"), std::string::npos) << Log();
}

// DocIn-2c: a PDF's pages reach a vision model as images. Each question needs
// the page image (the fixtures have no text layer). The same model answers it
// twice, greedy: from the PDF as an OpenAI `file` part through the route's own
// parser and the real llmp-pdf (ours), and from the pages pdftoppm drew at the
// same pixel size, given as image parts (the reference arm: the pages
// tools/reference/pdf_render_golden.sh wrote to <models dir>/references/m35-docin2c/reference, or
// LLMP_DOCPAGE_REFERENCE_DIR).
// Bounds and decision tree: docs/experiments/m35-docin2c/prereg.json.
TEST_F(VisionServingGpu, PdfPagesReachTheModelAsImages) {
#ifndef LLMP_DOCPAGE_PDFS
  GTEST_FAIL() << "built without LLMP_DOCPAGE_PDFS";
#else
  const char* program = std::getenv("LLMP_PDF_PROGRAM");  // NOLINT(concurrency-mt-unsafe)
  if (program == nullptr || program[0] == '\0') {
    // Environment skip, like CoreProfile's: this profile was built without the
    // pdf module (D-080), so there is no llmp-pdf to run.
    GTEST_SKIP() << "llmp-pdf is not built in this profile (the pdf module is off), so there is "
                    "no PDF extractor to serve pages with";
  }
  // The reference arm's pages: LLMP_DOCPAGE_REFERENCE_DIR, else the standing
  // store <models dir>/references/m35-docin2c/reference. Absent pages fail
  // (the gate never silently skips).
  const char* reference_env =
      std::getenv("LLMP_DOCPAGE_REFERENCE_DIR");  // NOLINT(concurrency-mt-unsafe)
  const std::string reference_dir = reference_env != nullptr && reference_env[0] != '\0'
                                        ? std::string(reference_env)
                                        : (fs::path(llmp::test_support::StandingModelsDir()) /
                                           "references" / "m35-docin2c" / "reference")
                                              .string();
  const char* reference = reference_dir.c_str();
  const char* out_path = std::getenv("LLMP_DOCPAGE_OUT");  // NOLINT(concurrency-mt-unsafe)
  if (!fs::is_directory(reference_dir)) {
    GTEST_FAIL() << "the reference pages " << reference_dir
                 << " are missing (pdftoppm's pages; on a Spark: spark-job --shared -- "
                    "tools/reference/pdf_render_golden.sh <build>/src/pdf/llmp-pdf "
                    "~/.local/share/llmp/references/m35-docin2c, see "
                    "docs/experiments/m35-docin2c/README.md; or set LLMP_DOCPAGE_REFERENCE_DIR)";
  }
  (void)std::signal(SIGPIPE, SIG_IGN);
  chat::RegisterPdfExtractor(rt::MakeProcessPdfExtractor(program));
  struct Unregister {
    ~Unregister() { chat::RegisterPdfExtractor(nullptr); }
  } unregister;
  const std::function<bool(std::string_view)> takes = [](std::string_view m) {
    return m == "gemma3v";
  };
  const chat::PdfImageScope image_scope(&takes);
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());

  struct Question {
    std::string fixture;
    std::string text;
    std::vector<std::string> must_contain;
  };
  const std::vector<Question> questions = {
      {"figures",
       "What word and number are written on the first page? Answer with only the word and the "
       "number.",
       {"orchid", "4821"}},
      {"figures", "On the second page, what colour is the circle? Answer with one word.", {"red"}},
      {"figures", "On the second page, what colour is the square? Answer with one word.", {"blue"}},
      {"figures",
       "On the third page, which bar is the tallest: A, B or C? Answer with one letter.",
       {"b"}},
      {"notext",
       "What does the text on this page say? Answer with only the text.",
       {"hello", "pdf"}},
  };
  const auto lowered = [](std::string text) {
    for (char& c : text) {
      c = std::isalnum(static_cast<unsigned char>(c)) != 0
              ? static_cast<char>(std::tolower(static_cast<unsigned char>(c)))
              : ' ';
    }
    return " " + text + " ";
  };
  const auto correct = [&](const std::string& answer, const Question& q) {
    const std::string text = lowered(answer);
    return std::ranges::all_of(q.must_contain, [&](const std::string& want) {
      return want.size() == 1 ? text.find(" " + want + " ") != std::string::npos
                              : text.find(want) != std::string::npos;
    });
  };
  const auto ask = [&](rt::api::ChatRequest request) {
    TestExchange exchange;
    auto done = backend.Complete(request, exchange);
    EXPECT_TRUE(done) << (done ? "" : done.error().message) << "\n" << Log();
    return exchange.content;
  };
  int ours_correct = 0;
  int reference_correct = 0;
  std::string json_rows;
  for (const Question& q : questions) {
    const std::string pdf = ReadText(fs::path(LLMP_DOCPAGE_PDFS) / (q.fixture + ".pdf"));
    // Ours: the route's own parser reads the PDF.
    const std::string body = std::format(
        R"({{"model":"gemma3v","temperature":0,"max_tokens":24,"messages":[{{"role":"user","content":[)"
        R"({{"type":"file","file":{{"filename":"{}.pdf","file_data":"data:application/pdf;base64,{}"}}}},)"
        R"({{"type":"text","text":"{}"}}]}}]}})",
        q.fixture, Base64(pdf), q.text);
    auto parsed = rt::api::ParseChatRequest(body, memory_.get());
    ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
    std::size_t images = 0;
    for (const auto& part : *parsed->messages.front().content.parts()) {
      images += std::holds_alternative<chat::ImagePart>(part) ? 1 : 0;
    }
    ASSERT_GT(images, 0U) << q.fixture << ": the PDF's pages did not become images";
    const std::string ours = ask(*parsed);
    // Reference: the pages pdftoppm drew, as image parts in the same order.
    std::vector<chat::MessagePart> parts;
    for (std::size_t page = 1; page <= images; ++page) {
      const std::string png =
          ReadText(fs::path(reference) / std::format("{}-{}.png", q.fixture, page));
      ASSERT_FALSE(png.empty()) << "no reference page " << q.fixture << "-" << page;
      parts.emplace_back(
          chat::ImagePart{.media_type = "image/png", .source = Base64(png), .estimated_tokens = 0});
    }
    parts.emplace_back(chat::TextPart{q.text});
    const std::string theirs = ask(Ask(std::move(parts), 24));
    const bool ours_ok = correct(ours, q);
    const bool theirs_ok = correct(theirs, q);
    ours_correct += ours_ok ? 1 : 0;
    reference_correct += theirs_ok ? 1 : 0;
    std::printf("[docpage] %s | %s\n  ours (%zu images): %s -> %s\n  reference: %s -> %s\n",
                q.fixture.c_str(), q.text.c_str(), images, ours.c_str(),
                ours_ok ? "correct" : "wrong", theirs.c_str(), theirs_ok ? "correct" : "wrong");
    std::string ours_json;
    std::string theirs_json;
    json::AppendQuoted(ours, ours_json);
    json::AppendQuoted(theirs, theirs_json);
    json_rows += std::format(
        R"({}{{"fixture":"{}","images":{},"ours":{},"ours_correct":{},"reference":{},"reference_correct":{}}})",
        json_rows.empty() ? "" : ",", q.fixture, images, ours_json, ours_ok, theirs_json,
        theirs_ok);
  }
  std::printf("[docpage] ours %d / %zu correct, reference %d / %zu\n", ours_correct,
              questions.size(), reference_correct, questions.size());
  if (out_path != nullptr) {
    std::ofstream(out_path)
        << std::format(R"({{"ours_correct":{},"reference_correct":{},"questions":{},"rows":[{}]}})",
                       ours_correct, reference_correct, questions.size(), json_rows)
        << "\n";
  }
  EXPECT_GE(ours_correct, reference_correct)
      << "ours answered fewer than the reference renderer's pages";
  EXPECT_GE(ours_correct, 4) << "ours is below 4 of 5 against the truth";
#endif
}

}  // namespace
