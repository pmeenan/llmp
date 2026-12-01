// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// D-129's vision LLM for Gemma 4 (slice P3a-3): the published v1 Gemma 4
// 26B-A4B (UD-Q4_K_M) and 31B (UD-Q4_K_XL) each served with its gemma4v
// tower (`encoder =`, the clip mapping's import of the archived
// mmproj-BF16.gguf) as ONE model (VisionLlm), images taken through the chat
// route's own path: validated and bounded (service_detail::PrepareChat),
// rendered with <|image> and <image|> around each image's own rows (a
// dynamic geometry: 80, 130 and 190 rows for the gate's three images),
// decoded and fitted (VisionLlm::Fit), encoded by the typed stage and
// injected (Llm::Branch::BeginMediaPrompt) with each image's rows
// bidirectional on the sliding layers only (ComponentBuildOptions::
// windowed_spans; llama.cpp gemma4's LLAMA_NON_CAUSAL_TYPE_SWA_ONLY).
//
// - The rendering equals llama.cpp mtmd's tokenization of the same
//   three-image prompt (its golden ids), and its teacher-forced scores match
//   mtmd's under the bounds registered from mtmd's own spread before the
//   first native run (docs/experiments/m35-p3a-vision/bounds-gemma4-26.json,
//   bounds-gemma4-31.json; this test prints their SHA-256), on both routes'
//   parsers (OpenAI chat, Anthropic messages); the control without the
//   tower's rows exceeds them. The independent reference is mtmd
//   (tools/reference/vision_mtmd_golden.py).
// - Exact contamination gates: batched images' rows are each their own; a
//   cohort of an image and a text request answers one way at one
//   composition; an image of a new size joining a decoding peer (its
//   geometry installed once the cohort's lease ended) leaves both answers
//   exact. Image prompts join other prompts in prefill waves (slice J2):
//   joined, they repeat bit for bit at one composition, their rows do not
//   depend on their peers' content, and the scored prompt's rows meet mtmd's
//   bounds beside a text peer.
// - A new geometry refused for room is relieved by what its install fell
//   short and answers as alone; with nothing to reclaim it answers 503.
// - A swap away and back is bit-equal; a cancelled encoding or prompt
//   leaves the next exact, as does a client gone during its image's JPEG
//   decode (which stops at that poll); client-sized images (a phone JPEG,
//   three 1080p screenshots) are taken, each costing its own rows. An
//   image's fit, each image's own, is kept across its conversation's turns.
// - With its assistant as drafter, the vision model is refused (a media
//   prompt's drafter would read the placeholders, VisionLlm::Setup).

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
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
#include <string>
#include <thread>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "chat/chat.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "chat/media_intake.h"
#include "runtime/api.h"
#include "runtime/engine_vision.h"
#include "runtime/intake_limits.h"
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
constexpr std::uint64_t kExecutionCap = 56ULL << 30U;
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

std::expected<LogitsGolden, std::string> LoadLogits(std::string_view experiment,
                                                    std::string_view file) {
  auto g = gd::LoadSafetensors(experiment, file);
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
  bool Continue() override {
    if (on_continue) on_continue();
    return !cancelled;
  }
  std::function<void()> on_continue;  // a test's hook at each Continue
};

// One served pair: the LLM, its tower, its golden and bounds.
struct Tower {
  std::string name;          // the test's label and model name
  std::string llm, encoder;  // the published v1 names (v1-ids.json)
  std::string logits_experiment, logits_file, bounds;
  std::string answer_bounds;  // the answer rows' (bounds_gemma4_answer.py)
  // P3a-3c: the large-image prompt's mtmd golden and its rows' bounds.
  std::string large_experiment, large_file, large_bounds;
};
const Tower& TowerNamed(std::string_view name) {
  static const std::array kTowers{
      Tower{"gemma26v", "gemma26", "gemma26-vision", "m35-p3a3-gemma4-26-logits",
            "gemma4-26_logits.safetensors", "bounds-gemma4-26.json", "bounds-gemma4-26-answer.json",
            "m35-p3a3c-gemma4-26-logits", "gemma4-26_logits.safetensors",
            "bounds-gemma4-26-large.json"},
      Tower{"gemma31v", "gemma31", "gemma31-vision", "m35-p3a3-gemma4-31-logits",
            "gemma4-31_logits.safetensors", "bounds-gemma4-31.json", "bounds-gemma4-31-answer.json",
            "m35-p3a3c-gemma4-31-logits", "gemma4-31_logits.safetensors",
            "bounds-gemma4-31-large.json"}};
  for (const auto& t : kTowers)
    if (t.name == name) return t;
  std::abort();
}

// ------------------------------------------------------------ the fixture

class VisionServingGpuGemma4 : public ::testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
    tower_ = &TowerNamed(GetParam());
    const auto vision = llmp::test_support::V1IdNamed(tower_->encoder);
    const auto gemma = llmp::test_support::V1IdNamed(tower_->llm);
    const auto other = llmp::test_support::V1IdNamed("llama32-1b-q4_k_m");
    if (!vision || !gemma || !other)
      GTEST_FAIL() << "no published v1 " << tower_->encoder << ", " << tower_->llm
                   << " or llama32-1b-q4_k_m in " << llmp::test_support::V1IdsPath();
    vision_id_ = *vision;
    llm_id_ = *gemma;
    const fs::path published = llmp::test_support::V1Store();
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "vision-serving4-XXXXXX").string();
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
    // to the most rows an image takes: Llm::media_rows), and a second LLM
    // to swap to.
    cfg::ModelEntry llm;
    llm.name = tower_->name;
    llm.artifact = *gemma;
    llm.encoders = {*vision};
    // A diagnostic chunk (RingW: a chunk past a window ring's slack attends
    // in sub-segments, each image's span whole in one).
    if (const char* chunk =
            std::getenv("LLMP_TEST_PREFILL_CHUNK"))  // NOLINT(concurrency-mt-unsafe)
      llm.overrides["prefill_chunk"] = std::int64_t{std::strtoll(chunk, nullptr, 10)};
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
    vision_ = dynamic_cast<rt::VisionLlm*>(server_->Find(tower_->name));
    ASSERT_NE(vision_, nullptr);
    away_ = dynamic_cast<rt::Llm*>(server_->Find("llama"));
    ASSERT_NE(away_, nullptr);
    memory_ = std::make_shared<rt::RequestMemory>(2ULL << 30U, 2ULL << 30U);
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
  rt::api::ChatRequest Ask(std::vector<chat::MessagePart> parts, std::uint32_t max_tokens) const {
    rt::api::ChatRequest request;
    request.model = tower_->name;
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
  struct Media {
    std::vector<rt::VisionImage> images;
    std::vector<std::vector<float>> rows;
    std::vector<rt::Llm::PromptMedia> spans;
  };
  // The production host fit (service_detail::FitChatImages), then the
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
  // mtmd's three-image prompt (inputs/three-images-gemma4.txt) as each
  // route's client sends it, ending with a user turn after it.
  std::string OpenAiBody() const {
    const auto url = [](std::string_view file) {
      const std::string type = file.ends_with(".jpg") ? "image/jpeg" : "image/png";
      return std::format(R"({{"type":"image_url","image_url":{{"url":"data:{};base64,{}"}}}})",
                         type, Base64(ReadText(Input(file))));
    };
    return std::format(
        R"({{"model":"{}","temperature":0,"messages":[{{"role":"user","content":[)"
        R"({{"type":"text","text":"Here are three pictures.\n"}},{},{{"type":"text","text":"\n"}},{},{{"type":"text","text":"\n"}},{},)"
        R"({{"type":"text","text":"\nDescribe each one briefly."}}]}},{{"role":"assistant","content":"{}"}},{{"role":"user","content":"Thanks."}}]}})",
        tower_->name, url("shapes.png"), url("photo.jpg"), url("wide.png"), kAnswer);
  }
  std::string AnthropicBody() const {
    const auto block = [](std::string_view file) {
      const std::string type = file.ends_with(".jpg") ? "image/jpeg" : "image/png";
      return std::format(
          R"({{"type":"image","source":{{"type":"base64","media_type":"{}","data":"{}"}}}})", type,
          Base64(ReadText(Input(file))));
    };
    return std::format(
        R"({{"model":"{}","max_tokens":16,"temperature":0,"messages":[{{"role":"user","content":[)"
        R"({{"type":"text","text":"Here are three pictures.\n"}},{},{{"type":"text","text":"\n"}},{},{{"type":"text","text":"\n"}},{},)"
        R"({{"type":"text","text":"\nDescribe each one briefly."}}]}},{{"role":"assistant","content":"{}"}},{{"role":"user","content":"Thanks."}}]}})",
        tower_->name, block("shapes.png"), block("photo.jpg"), block("wide.png"), kAnswer);
  }
  // inputs/large-image-gemma4.txt's answer.
  static constexpr std::string_view kLargeAnswer =
      "A red circle and a blue square sit on a soft, blurry rainbow background of red, green, "
      "yellow, purple and blue patches.";
  static constexpr std::string_view kAnswer =
      "The first picture shows a red circle, a blue square and a green triangle on a white "
      "background. The second picture is an abstract pattern of colored rings and stripes over a "
      "smooth gradient. The third is a wide band of colorful stripes and noise.";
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

  const Tower* tower_ = nullptr;
  std::string vision_id_, llm_id_;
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

// One model, its encoder with it: a dynamic geometry (up to 1,120 rows an
// image), <|image> and <image|> around each image's rows, spans on the
// sliding layers only, no drafter.
TEST_P(VisionServingGpuGemma4, ServedAsOneModelWithItsEncoder) {
  const auto& contract = vision_->vision();
  EXPECT_EQ(contract.rows, 1120U);
  EXPECT_EQ(contract.input.align, 48U);
  EXPECT_EQ(contract.begin, "<|image>");
  EXPECT_EQ(contract.end, "<image|>");
  EXPECT_EQ(contract.spans, rt::VisionSpans::kWindowed);
  // Each image's own rows: mtmd's grids for the gate's images.
  for (const auto& [file, w, h, rows] : std::array{
           std::tuple{"shapes.png", 448U, 336U, 80U}, std::tuple{"photo.jpg", 640U, 480U, 130U},
           std::tuple{"wide.png", 900U, 500U, 190U}, std::tuple{"small.png", 100U, 60U, 77U},
           std::tuple{"large.jpg", 4032U, 3024U, 1064U}}) {
    auto got = vision_->RowsOf(w, h);
    ASSERT_TRUE(got) << got.error();
    EXPECT_EQ(*got, rows) << file;
  }
  std::printf("prefill chunk %u, media chunk %u\n", vision_->max_rows(), vision_->media_rows());
  EXPECT_GE(vision_->media_rows(), 1120U);
  EXPECT_FALSE(vision_->drafted());
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto models = backend.Models();
  ASSERT_EQ(models.size(), 2U);
  EXPECT_TRUE(models[0].vision);
  EXPECT_TRUE(models[0].chat);
  EXPECT_FALSE(models[1].vision);
  EXPECT_NE(vision_->extra().find("\"vision\""), std::string::npos) << vision_->extra();
}

// The chat route's rendering is mtmd's tokenization of the same prompt;
// its teacher-forced scores, the tower's rows injected (bidirectional on
// the sliding layers), are mtmd's within the pre-registered bounds.
TEST_P(VisionServingGpuGemma4, ChatImagePromptScoresMatchMtmd) {
  const fs::path experiment = gd::DefaultPaths().experiments / kExperiment;
  const fs::path bounds_path = experiment / tower_->bounds;
  const std::string bounds_text = ReadText(bounds_path);
  ASSERT_FALSE(bounds_text.empty()) << bounds_path;
  std::printf("bounds %s sha256 %s\n", bounds_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(bounds_text).Finish()).c_str());
  auto bounds = json::Parse(bounds_text);
  ASSERT_TRUE(bounds.has_value());
  const auto lb = *bounds->root().find("logits");
  const auto num = [&](std::string_view key) { return *lb.find(key)->float64(); };
  auto golden = LoadLogits(tower_->logits_experiment, tower_->logits_file);
  ASSERT_TRUE(golden.has_value()) << golden.error();
  ASSERT_EQ(golden->images.size(), 3U);
  const std::array<std::uint32_t, 3> image_rows{80, 130, 190};

  for (const std::string route : {"openai", "anthropic"}) {
    SCOPED_TRACE(route);
    const std::string body = route == "openai" ? OpenAiBody() : AnthropicBody();
    auto parsed = route == "openai" ? rt::api::ParseChatRequest(body, memory_.get())
                                    : rt::api::ParseMessagesRequest(body, memory_.get());
    ASSERT_TRUE(parsed) << parsed.error().message;
    auto prompt = Prepare(*parsed);
    ASSERT_TRUE(prompt) << prompt.error();
    const auto& tokens = prompt->tokens();
    ASSERT_GE(tokens.size(), golden->ids.size());
    ASSERT_EQ(prompt->media_first.size(), 3U);
    for (std::size_t m = 0; m < 3; ++m) {
      EXPECT_EQ(prompt->media_first[m], golden->images[m].first) << m;
      EXPECT_EQ(golden->images[m].second, image_rows[m]) << m;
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
    // The turn boundaries at turn starts (Gemma 4's <|turn>), after the images.
    const auto start_of_turn = vision_->tokenizer().Find("<|turn>");
    ASSERT_TRUE(start_of_turn);
    for (const std::uint32_t boundary : {prompt->stable_boundary, prompt->prefix_boundary}) {
      if (boundary == 0) continue;
      ASSERT_LT(boundary, tokens.size());
      EXPECT_EQ(tokens[boundary], *start_of_turn) << boundary;
      for (const auto& [first, rows] : golden->images)
        EXPECT_FALSE(boundary > first && boundary < first + rows) << boundary;
    }
    Activate(*vision_);
    auto media = Encode(*prompt);
    ASSERT_TRUE(media) << media.error();
    ASSERT_EQ(media->spans.size(), 3U);
    for (std::size_t m = 0; m < 3; ++m) {
      EXPECT_EQ(media->spans[m].rows, image_rows[m]);
      EXPECT_TRUE(media->spans[m].bidirectional);
    }
    auto branch = vision_->branch(0);
    ASSERT_TRUE(branch) << branch.error();
    const std::array branches{*branch};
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
    const auto native = run(true);
    if (const char* dump = std::getenv("LLMP_TEST_VISION_DUMP"); dump != nullptr) {
      // A diagnostic (off by default): the native scores as the reference
      // tool writes them (compare.py), and the rows of the three images.
      std::ofstream out(fs::path(dump) / std::format("{}-{}-rows.jsonl", tower_->name, route));
      for (std::size_t i = 0; i < golden->rows.size(); ++i) {
        const auto& row = native[i];
        if (row.empty()) continue;
        double top = -INFINITY;
        for (const float l : row) top = std::max(top, double{l});
        double total = 0;
        for (const float l : row) total += std::exp(double{l} - top);
        const double shift = top + std::log(total);
        std::vector<std::int32_t> order(row.size());
        for (std::size_t v = 0; v < order.size(); ++v) order[v] = static_cast<std::int32_t>(v);
        std::partial_sort(order.begin(), order.begin() + 32, order.end(), [&](auto a, auto b) {
          return row[static_cast<std::size_t>(a)] > row[static_cast<std::size_t>(b)] ||
                 (row[static_cast<std::size_t>(a)] == row[static_cast<std::size_t>(b)] && a < b);
        });
        const auto& want = golden->rows[i];
        out << std::format("{{\"position\":{},\"target\":{},\"target_logprob\":{:.17g},\"top\":[",
                           want.position, want.target,
                           double{row[static_cast<std::size_t>(want.target)]} - shift);
        for (std::size_t t = 0; t < 32; ++t)
          out << std::format("{}[{},{:.17g}]", t ? "," : "", order[t],
                             double{row[static_cast<std::size_t>(order[t])]} - shift);
        out << "]}\n";
      }
    }
    const auto scored = Score(*golden, native, num("near_tie"));
    std::printf(
        "%s %s: %u rows, agree %u, near ties %u, hard %u; |nll| mean %.6g p99 %.6g; top-32 "
        "mean %.6g p99 %.6g\n",
        tower_->name.c_str(), route.c_str(), scored.rows, scored.agree, scored.ties, scored.hard,
        scored.mean_nll, scored.p99_nll, scored.mean_topk, scored.p99_topk);
    EXPECT_EQ(scored.rows, golden->rows.size());
    EXPECT_LE(scored.mean_nll, num("mean_abs_nll_diff"));
    EXPECT_LE(scored.p99_nll, num("p99_abs_nll_diff"));
    EXPECT_LE(scored.mean_topk, num("mean_topk_diff"));
    EXPECT_LE(scored.p99_topk, num("p99_topk_diff"));
    EXPECT_LE(scored.hard, static_cast<std::uint32_t>(num("max_hard_mismatches")));
    if (route == "openai") {
      const auto control = Score(*golden, run(false), num("near_tie"));
      std::printf("control (no rows): |nll| mean %.6g p99 %.6g, hard %u\n", control.mean_nll,
                  control.p99_nll, control.hard);
      EXPECT_GT(control.mean_nll, num("mean_abs_nll_diff"));
    }
  }
}

// Video (slice P5, G3; docs/experiments/m35-p5-video/bounds.json): a
// video_url part through the chat route's parse and Prepare renders the
// tokens transformers' Gemma4Processor gives the same conversation (its
// timestamps, wraps and text), every sampled frame's rows at their places.
// The clips and the processor's ids are the standing references
// (tools/reference/video_gemma4_golden.sh) on the Sparks.
// Video is refused until G4 qualifies it (slice P5, rule 11): a 400 naming
// the reason, before any decode.
// Slice P5b: G4 passed on 26B-A4B, so its video is served; 31B's stays
// refused (its count clip's controls fall inside the gate).
TEST_P(VisionServingGpuGemma4, AVideoRequestIsRefusedUntilQualified) {
  if (tower_->name == "gemma26v") {
    ASSERT_TRUE(vision_->vision().video.qualified);
    const std::string body = std::format(
        R"({{"model":"{}","temperature":0,"messages":[{{"role":"user","content":[)"
        R"({{"type":"video_url","video_url":{{"url":"data:video/mp4;base64,AAAAAAAA"}}}},)"
        R"({{"type":"text","text":"What happens?"}}]}}]}})",
        tower_->name);
    auto parsed = rt::api::ParseChatRequest(body, memory_.get());
    ASSERT_TRUE(parsed) << parsed.error().message;
    TestExchange exchange;
    // Past the qualification: refused only as the bad video it is.
    auto prepared = rt::service_detail::PrepareChat(*vision_, *parsed, exchange, *memory_);
    ASSERT_FALSE(prepared);
    EXPECT_EQ(prepared.error().status, 400);
    EXPECT_EQ(prepared.error().message.find("video not yet qualified"), std::string::npos)
        << prepared.error().message;
    return;
  }
  ASSERT_FALSE(vision_->vision().video.qualified);
  const std::string body = std::format(
      R"({{"model":"{}","temperature":0,"messages":[{{"role":"user","content":[)"
      R"({{"type":"video_url","video_url":{{"url":"data:video/mp4;base64,AAAAAAAA"}}}},)"
      R"({{"type":"text","text":"What happens?"}}]}}]}})",
      tower_->name);
  auto parsed = rt::api::ParseChatRequest(body, memory_.get());
  ASSERT_TRUE(parsed) << parsed.error().message;
  TestExchange exchange;
  auto prepared = rt::service_detail::PrepareChat(*vision_, *parsed, exchange, *memory_);
  ASSERT_FALSE(prepared);
  EXPECT_EQ(prepared.error().status, 400);
  EXPECT_NE(prepared.error().message.find("video not yet qualified"), std::string::npos)
      << prepared.error().message;
}

TEST_P(VisionServingGpuGemma4, AVideoPromptRendersAsTheProcessors) {
  const fs::path refs = fs::path(llmp::test_support::StandingModelsDir()) / "references" / "m35-p5";
  const std::string index_text = ReadText(refs / "golden" / "index.json");
  if (index_text.empty()) GTEST_SKIP() << "no video references at " << refs;
  vision_->SetVideoQualifiedForGate(true);  // G3 exercises the rendering itself
  auto index = json::Parse(index_text);
  ASSERT_TRUE(index.has_value());
  const auto files = *index->root().find("files");
  const std::string prompt_text(index->root().find("prompt")->string());
  int checked = 0;
  for (std::size_t f = 0; f < files.size(); ++f) {
    const auto e = files.at(f);
    const std::string name(e.find("name")->string());
    if (name != "h264-320x240.mp4" && name != "h264-1080p.mp4" && name != "vp9-321x241.webm" &&
        name != "h264-75s.mp4" && name != "h264.mp4" && name != "av1-320x240.mkv")
      continue;
    SCOPED_TRACE(name);
    const std::string ids_bytes = ReadText(refs / "golden" / (name + ".ids.i32"));
    ASSERT_EQ(ids_bytes.size() % 4, 0U);
    std::vector<std::int32_t> want(ids_bytes.size() / 4);
    std::memcpy(want.data(), ids_bytes.data(), ids_bytes.size());
    ASSERT_EQ(want.size(), static_cast<std::size_t>(*e.find("ids")->int64()));
    const auto frames = static_cast<std::size_t>(*e.find("num_frames")->int64());
    const auto rows = static_cast<std::uint32_t>(*e.find("rows")->int64());
    const std::string type = name.ends_with(".mp4")    ? "video/mp4"
                             : name.ends_with(".webm") ? "video/webm"
                                                       : "video/x-matroska";
    const std::string body = std::format(
        R"({{"model":"{}","temperature":0,"messages":[{{"role":"user","content":[)"
        R"({{"type":"video_url","video_url":{{"url":"data:{};base64,{}"}}}},)"
        R"({{"type":"text","text":"{}"}}]}}]}})",
        tower_->name, type, Base64(ReadText(refs / "inputs" / "video" / name)), prompt_text);
    auto parsed = rt::api::ParseChatRequest(body, memory_.get());
    ASSERT_TRUE(parsed) << parsed.error().message;
    auto prompt = Prepare(*parsed);
    ASSERT_TRUE(prompt) << prompt.error();
    const auto& tokens = prompt->tokens();
    ASSERT_EQ(prompt->media_first.size(), frames);
    ASSERT_EQ(tokens.size(), want.size());
    std::size_t differ = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      const bool frame = std::ranges::any_of(
          prompt->media_first, [&](std::uint32_t first) { return i >= first && i < first + rows; });
      if (!frame && tokens[i] != want[i] && differ++ < 8)
        std::printf("token %zu: native %d, processor %d\n", i, tokens[i], want[i]);
    }
    EXPECT_EQ(differ, 0U) << "the rendering differs from the processor's";
    // Each frame's rows sit where the processor put its video tokens.
    const auto video_token = vision_->tokenizer().Find("<|video|>");
    if (video_token) {
      for (const std::uint32_t first : prompt->media_first)
        for (std::uint32_t r = 0; r < rows; ++r) EXPECT_EQ(want[first + r], *video_token) << first;
    }
    if (name == "h264-320x240.mp4") {
      // Past the context's room the frames are fewer, spread over the same
      // stream (the most that leave max_tokens room), each at its size.
      const std::uint32_t usable = vision_->usable_context();
      const std::uint32_t room = 1200;
      ASSERT_GT(usable, room);
      auto request = *parsed;
      request.max_tokens = usable - room;
      auto capped = Prepare(request);
      ASSERT_TRUE(capped) << capped.error();
      const std::size_t kept = capped->media_first.size();
      std::printf("[ video ] %u tokens of room: %zu frames of %zu, %zu tokens\n", room, kept,
                  frames, capped->tokens().size());
      EXPECT_GT(kept, 0U);
      EXPECT_LT(kept, frames);
      EXPECT_LE(capped->tokens().size(), room);
      // One more frame (its rows and its "MM:SS " text) would not fit.
      EXPECT_GT(capped->tokens().size() + rows + 4, room);
      // The first frame is still the stream's first.
      EXPECT_EQ(capped->tokens()[0], tokens[0]);
      // No room for a frame: the context overflows as any prompt does.
      request.max_tokens = usable - 20;
      auto refused = Prepare(request);
      EXPECT_FALSE(refused);
    }
    ++checked;
  }
  EXPECT_EQ(checked, 6);
}

// Video (slices P5 and P5b, G4; docs/experiments/m35-p5-video/bounds-g4b.json):
// teacher-forced reply scores against HF's F32 forward of the same model on
// the processor's frames (the truth). Ours (the chat route: decode,
// SampleVideo, FitVideo, the tower) against the reference (our LLM and tower
// fed the processor's own fitted frames, ref.png): ours - reference within
// 2x HF's BF16-vs-F32 spread on each statistic, on P5b's clips (single-frame
// events on odd frames, answers that depend on frame order and count). The
// dropped-frames and grey controls must exceed the gate on mean |delta
// target logprob| on both, the reversed-frames control on the order clip.
// P5's clips are scored and printed only (their controls showed that gate
// blind).
TEST_P(VisionServingGpuGemma4, AVideoPromptScoresWithinTheBounds) {
  const fs::path refs = fs::path(llmp::test_support::StandingModelsDir()) / "references" / "m35-p5";
  if (!fs::exists(refs / "golden" / "index.json"))
    GTEST_SKIP() << "no video references at " << refs;
  // The gate (heavy: four scored arms of two models' 32 frames): it runs
  // when LLMP_VIDEO_G4=1, so the standing suites stay quick.
  if (std::getenv("LLMP_VIDEO_G4") == nullptr) GTEST_SKIP() << "G4 runs with LLMP_VIDEO_G4=1";
  // The verdict must agree with the served qualification (engine_vision.cc
  // kVideoQualifiedWidths): a qualified model passes every check, an
  // unqualified one fails at least one (else qualify it).
  const bool qualified = vision_->vision().video.qualified;
  vision_->SetVideoQualifiedForGate(true);  // G4 is the gate that qualifies it
  std::vector<std::string> failed;
  const auto check = [&failed](bool ok, std::string what) {
    if (!ok) failed.push_back(std::move(what));
  };
  const fs::path experiment = gd::DefaultPaths().experiments / "m35-p5-video";
  const fs::path golden_dir = experiment / "golden";
  const std::string bounds_text = ReadText(experiment / "bounds-g4b.json");
  ASSERT_FALSE(bounds_text.empty());
  std::printf("bounds-g4b.json sha256 %s\n",
              llmp::base::ToHex(llmp::base::Sha256().Update(bounds_text).Finish()).c_str());
  // Each model's own HF truth (26B: g4-<clip>; 31B: g4-31b-<clip>).
  const std::string truth_prefix = tower_->name == "gemma26v" ? "g4-" : "g4-31b-";
  Activate(*vision_);
  struct Clip {
    std::string name;
    fs::path bytes;
    bool gated;     // P5b's clips; P5's are printed only
    bool reversed;  // the reversed-frames control must fall outside
  };
  const std::array<Clip, 4> clips{{
      {"g4b-order.mp4", experiment / "clips" / "g4b-order.mp4", true, true},
      {"g4b-count.mp4", experiment / "clips" / "g4b-count.mp4", true, false},
      {"h264-320x240.mp4", refs / "inputs" / "video" / "h264-320x240.mp4", false, false},
      {"h264-1080p.mp4", refs / "inputs" / "video" / "h264-1080p.mp4", false, false},
  }};
  int gated_clips = 0;
  for (const Clip& c : clips) {
    const std::string& clip = c.name;
    SCOPED_TRACE(clip);
    const std::string truth_text = ReadText(golden_dir / (truth_prefix + clip + ".float32.json"));
    if (truth_text.empty() && !c.gated) {
      std::printf("[ G4 ] %s %s: no truth, not scored\n", tower_->name.c_str(), clip.c_str());
      continue;
    }
    // A model without its own HF truth on a gated clip (31B's runs with a
    // disk offload) is not scored, and its video stays
    // refused: AVideoRequestIsRefusedUntilQualified holds it.
    if (truth_text.empty())
      GTEST_SKIP() << "[ G4 ] " << tower_->name << ": no HF truth for " << clip << " ("
                   << truth_prefix << clip << ".float32.json); not scored, its video stays refused";
    auto truth = json::Parse(truth_text);
    ASSERT_TRUE(truth.has_value());
    const auto root = truth->root();
    LogitsGolden golden;
    const auto ids = *root.find("ids");
    for (std::size_t i = 0; i < ids.size(); ++i)
      golden.ids.push_back(static_cast<std::int32_t>(*ids.at(i).int64()));
    const auto frames = *root.find("frames");
    for (std::size_t i = 0; i < frames.size(); ++i)
      golden.images.emplace_back(static_cast<std::uint32_t>(*frames.at(i).at(0).int64()),
                                 static_cast<std::uint32_t>(*frames.at(i).at(1).int64()));
    const auto rows_json = *root.find("rows");
    for (std::size_t i = 0; i < rows_json.size(); ++i) {
      const auto r = rows_json.at(i);
      LogitsGolden::Row row{.position = static_cast<std::uint32_t>(*r.find("position")->int64()),
                            .target = static_cast<std::int32_t>(*r.find("target")->int64()),
                            .target_logprob = *r.find("target_logprob")->float64(),
                            .top_ids = {},
                            .top_logprob = {}};
      const auto top = *r.find("top");
      for (std::size_t t = 0; t < top.size(); ++t) {
        row.top_ids.push_back(static_cast<std::int32_t>(*top.at(t).at(0).int64()));
        row.top_logprob.push_back(*top.at(t).at(1).float64());
      }
      golden.rows.push_back(std::move(row));
    }
    const auto spread = *root.find("spread_bf16_vs_f32");
    const auto sp = [&](std::string_view key) { return *spread.find(key)->float64(); };
    const auto prompt_len = static_cast<std::size_t>(*root.find("prompt_len")->int64());
    const auto prompt_field = root.find("prompt");
    const std::string prompt_text = prompt_field
                                        ? std::string(prompt_field->string())
                                        : std::string("Describe what moves in this video.");
    const std::string clip_bytes = ReadText(c.bytes);
    ASSERT_FALSE(clip_bytes.empty()) << c.bytes;

    // Ours: the chat route's rendering and fit.
    std::string prompt_json;
    json::AppendQuoted(prompt_text, prompt_json);
    const std::string body =
        std::format(R"({{"model":"{}","temperature":0,"messages":[{{"role":"user","content":[)"
                    R"({{"type":"video_url","video_url":{{"url":"data:video/mp4;base64,{}"}}}},)"
                    R"({{"type":"text","text":{}}}]}}]}})",
                    tower_->name, Base64(clip_bytes), prompt_json);
    auto parsed = rt::api::ParseChatRequest(body, memory_.get());
    ASSERT_TRUE(parsed) << parsed.error().message;
    auto prompt = Prepare(*parsed);
    ASSERT_TRUE(prompt) << prompt.error();
    ASSERT_EQ(prompt->tokens().size(), prompt_len);
    ASSERT_EQ(prompt->media_first.size(), golden.images.size());
    for (std::size_t m = 0; m < golden.images.size(); ++m)
      ASSERT_EQ(prompt->media_first[m], golden.images[m].first) << m;
    std::vector<std::int32_t> tokens(prompt->tokens().begin(), prompt->tokens().end());
    for (std::size_t i = prompt_len; i < golden.ids.size(); ++i) tokens.push_back(golden.ids[i]);
    auto ours = Encode(*prompt);
    ASSERT_TRUE(ours) << ours.error();
    ASSERT_EQ(ours->spans.size(), golden.images.size());

    // An arm's frames encoded under their own media keys.
    const auto arm = [&](std::string_view label, std::vector<std::vector<float>> planes) {
      Media out;
      out.images = ours->images;
      for (std::size_t m = 0; m < out.images.size(); ++m) {
        out.images[m].planes = std::move(planes[m]);
        out.images[m].digest = llmp::base::Sha256()
                                   .Update(label)
                                   .Update(std::as_bytes(std::span(ours->images[m].digest)))
                                   .Finish();
      }
      std::vector<const rt::VisionImage*> views;
      for (const auto& image : out.images) views.push_back(&image);
      auto encoded = vision_->Encode(views);
      EXPECT_TRUE(encoded) << (encoded ? "" : encoded.error());
      if (!encoded) return out;
      out.rows = std::move(*encoded);
      out.spans = ours->spans;
      for (std::size_t m = 0; m < out.spans.size(); ++m) {
        out.spans[m].values = out.rows[m];
        out.spans[m].digest = out.images[m].digest;
      }
      return out;
    };
    // The reference: the processor's fitted frames (ref.png, stacked).
    const std::size_t n = ours->images.size();
    const std::uint32_t fw = ours->images[0].width, fh = ours->images[0].height;
    auto png = chat::DecodeImage(
        [&] {
          const std::string text = ReadText(refs / "golden" / (clip + ".ref.png"));
          return std::vector<std::uint8_t>(text.begin(), text.end());
        }(),
        {.max_bytes = std::uint64_t{1} << 30,
         .max_pixels = std::uint64_t{1} << 30,
         .max_decode_bytes = std::uint64_t{1} << 32});
    ASSERT_TRUE(png) << png.error();
    ASSERT_EQ(png->width, fw);
    ASSERT_EQ(png->height, std::uint64_t{fh} * n);
    std::vector<std::vector<float>> ref_planes, grey_planes, dropped_planes, reversed_planes;
    const std::size_t frame_bytes = std::size_t{fw} * fh * 3;
    for (std::size_t m = 0; m < n; ++m) {
      chat::RgbImage frame{.width = fw, .height = fh};
      frame.rgb.assign(png->rgb.begin() + static_cast<std::ptrdiff_t>(m * frame_bytes),
                       png->rgb.begin() + static_cast<std::ptrdiff_t>((m + 1) * frame_bytes));
      ref_planes.push_back(chat::PlanarUnit(frame));
      std::ranges::fill(frame.rgb, std::uint8_t{128});
      grey_planes.push_back(chat::PlanarUnit(frame));
      dropped_planes.push_back(ours->images[m % 2 == 1 ? m - 1 : m].planes);
      reversed_planes.push_back(ours->images[n - 1 - m].planes);
    }
    const Media reference = arm("reference", std::move(ref_planes));
    const Media grey = arm("grey", std::move(grey_planes));
    const Media dropped = arm("dropped", std::move(dropped_planes));
    const Media reversed = arm("reversed", std::move(reversed_planes));

    auto branch = vision_->branch(0);
    ASSERT_TRUE(branch) << branch.error();
    const std::array branches{*branch};
    const auto run = [&](const Media& media) {
      std::vector<std::vector<float>> out(golden.rows.size());
      EXPECT_TRUE(server_->SelectRequestBranches(*vision_, branches));
      EXPECT_TRUE((*branch)->Clear());
      for (std::size_t i = 0; i < golden.rows.size(); ++i) {
        const auto prefix = std::span(tokens).first(golden.rows[i].position);
        auto begun = (*branch)->BeginMediaPrompt(prefix, media.spans);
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
    const double near_tie = 0.05;
    const auto s_ours = Score(golden, run(*ours), near_tie);
    const auto s_ref = Score(golden, run(reference), near_tie);
    const auto s_grey = Score(golden, run(grey), near_tie);
    const auto s_drop = Score(golden, run(dropped), near_tie);
    const auto s_rev = Score(golden, run(reversed), near_tie);
    const auto print = [&](const char* what, const Scored& c) {
      std::printf(
          "[ G4 ] %s %s %s: %u rows, hard %u, ties %u; |nll| mean %.6g p99 %.6g; top-32 mean %.6g "
          "p99 %.6g\n",
          tower_->name.c_str(), clip.c_str(), what, c.rows, c.hard, c.ties, c.mean_nll, c.p99_nll,
          c.mean_topk, c.p99_topk);
    };
    print("ours", s_ours);
    print("reference", s_ref);
    print("grey", s_grey);
    print("dropped", s_drop);
    print("reversed", s_rev);
    std::printf(
        "[ G4 ] spread (HF BF16 vs F32): |nll| mean %.6g p99 %.6g; top-32 mean %.6g p99 %.6g; "
        "hard %g\n",
        sp("mean_abs_nll_diff"), sp("p99_abs_nll_diff"), sp("mean_topk_diff"), sp("p99_topk_diff"),
        sp("hard_mismatches"));
    EXPECT_EQ(s_ours.rows, golden.rows.size());
    if (!c.gated) continue;
    ++gated_clips;
    check(s_ours.mean_nll - s_ref.mean_nll <= 2 * sp("mean_abs_nll_diff"), clip + ": mean |nll|");
    check(s_ours.p99_nll - s_ref.p99_nll <= 2 * sp("p99_abs_nll_diff"), clip + ": p99 |nll|");
    check(s_ours.mean_topk - s_ref.mean_topk <= 2 * sp("mean_topk_diff"), clip + ": mean top-32");
    check(s_ours.p99_topk - s_ref.p99_topk <= 2 * sp("p99_topk_diff"), clip + ": p99 top-32");
    check(double(s_ours.hard) <= double(s_ref.hard) + 2 * sp("hard_mismatches"),
          clip + ": hard mismatches");
    check(s_grey.mean_nll - s_ref.mean_nll > 2 * sp("mean_abs_nll_diff"),
          clip + ": the grey control is inside the gate");
    check(s_drop.mean_nll - s_ref.mean_nll > 2 * sp("mean_abs_nll_diff"),
          clip + ": the dropped-frames control is inside the gate");
    if (c.reversed)
      check(s_rev.mean_nll - s_ref.mean_nll > 2 * sp("mean_abs_nll_diff"),
            clip + ": the reversed-frames control is inside the gate");
  }
  EXPECT_EQ(gated_clips, 2);
  for (const auto& f : failed) std::printf("[ G4 ] %s: %s\n", tower_->name.c_str(), f.c_str());
  std::printf("[ G4 ] %s: %s (served: %s)\n", tower_->name.c_str(),
              failed.empty() ? "passes" : "does not pass", qualified ? "yes" : "no");
  if (qualified) {
    EXPECT_TRUE(failed.empty()) << "a qualified model's video fails G4";
  } else {
    EXPECT_FALSE(failed.empty()) << "G4 passes: qualify this model's video (kVideoQualifiedWidths)";
  }
}

// Image prompts joined in prefill waves (slice J2,
// docs/experiments/m35-j2-gemma4-joined/prereg-j2.json; gemma4.cc kPolicies
// joins prompt chunks on the envelope rules). Exact: batched images' rows
// are each bit-equal to their own; every joined composition's waves are
// asserted to have joined; an image prompt beside a text prompt of its
// length answers bit for bit again at that composition, and its logits do
// not depend on a peer's content at the peer's shape (beside either of two
// text prompts of its length, and beside either of two image prompts of its
// layout, alpha.png's and its own shapes.png's, 480 x 384: bit-equal). An
// image peer and a text peer make two different step graphs (the image
// peer injects rows), so that difference is printed only; a cohort of an image and a text request
// answers one way at one composition. Quality, not agreement with the solo prefill (AGENTS.md rule
// 11): mtmd's three-image prompt, each golden row's prefix prefilled beside a text prompt of its
// length, scored against mtmd under the tower's registered whole-prompt bounds
// (ChatImagePromptScoresMatchMtmd's).
TEST_P(VisionServingGpuGemma4, ImagePromptsBatchWithOtherPromptsExactly) {
  Activate(*vision_);
  const auto ask = [&](std::string_view file) {
    return Prepare(Ask(
        {chat::TextPart{"What is this?\n"}, Image(file), chat::TextPart{"\nAnswer briefly."}}, 8));
  };
  auto shapes = ask("shapes.png");
  auto alpha = ask("alpha.png");
  auto gray = ask("gray.png");
  ASSERT_TRUE(shapes && alpha && gray);
  auto shapes_media = Encode(*shapes);
  auto alpha_media = Encode(*alpha);
  auto gray_media = Encode(*gray);
  ASSERT_TRUE(shapes_media && alpha_media && gray_media);
  // mtmd's three-image prompt for the joined quality score below, encoded
  // before the branches' lease (an encoding of a new geometry needs none).
  auto parsed = rt::api::ParseChatRequest(OpenAiBody(), memory_.get());
  ASSERT_TRUE(parsed) << parsed.error().message;
  auto scored_prompt = Prepare(*parsed);
  ASSERT_TRUE(scored_prompt) << scored_prompt.error();
  auto scored_media = Encode(*scored_prompt);
  ASSERT_TRUE(scored_media) << scored_media.error();
  ASSERT_EQ(shapes->tokens().size(), alpha->tokens().size());
  {
    // Images of two sizes in one encoding (one invocation each, the second
    // installing its own geometry), each against its own alone.
    const std::array views{&shapes_media->images[0], &gray_media->images[0],
                           &alpha_media->images[0]};
    auto batched = vision_->Encode(views);
    ASSERT_TRUE(batched) << batched.error();
    ASSERT_EQ(batched->size(), 3U);
    EXPECT_EQ((*batched)[0], shapes_media->rows[0]) << "an image's rows depend on its neighbour";
    EXPECT_EQ((*batched)[1], gray_media->rows[0]) << "an image's rows depend on its neighbour";
    EXPECT_EQ((*batched)[2], alpha_media->rows[0]) << "an image's rows depend on its neighbour";
  }
  const auto& ids = shapes->tokens();
  std::vector<std::int32_t> text_a(ids.size()), text_b(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    text_a[i] = 1000 + static_cast<std::int32_t>((i * 37) % 20000);
    text_b[i] = 1000 + static_cast<std::int32_t>((i * 53 + 11) % 20000);
  }
  std::size_t last_waves = 0;
  auto b0 = vision_->branch(0), b1 = vision_->branch(1);
  ASSERT_TRUE(b0 && b1);
  const std::array branches{*b0, *b1};
  ASSERT_TRUE(server_->SelectRequestBranches(*vision_, branches));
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
  const std::size_t capacity = vision_->prefill_wave_capacity();
  std::printf("prefill wave capacity %zu\n", capacity);
  ASSERT_GT(capacity, 1U) << "Gemma 4's serving rule prefills prompts alone";
  {
    // Beside another image prompt of its layout (alpha.png's), and beside a
    // text prompt of its length (twice): the first's logits are bit-equal
    // to the same prompt beside the other text prompt, the waves having
    // joined.
    const auto beside_alpha = joined(ids, shapes_media->spans, alpha->tokens(), alpha_media->spans);
    const std::size_t image_waves = last_waves;
    const auto with_a = joined(ids, shapes_media->spans, text_a, {});
    const std::size_t text_waves = last_waves;
    const auto with_a_again = joined(ids, shapes_media->spans, text_a, {});
    const auto with_b = joined(ids, shapes_media->spans, text_b, {});
    // Beside an image prompt of its layout with other content (its own),
    // against beside alpha.png's: no image peer's content reaches it. An
    // image peer and a text peer are two step graphs (the image peer injects
    // rows), not one composition with other content, so that difference is
    // printed, not gated (prereg-j2-v2.json image_exact_v2).
    const auto beside_self = joined(ids, shapes_media->spans, ids, shapes_media->spans);
    double image_kind = 0, image_content = 0;
    for (std::size_t v = 0; v < with_a.first.size(); ++v) {
      image_kind = std::max(image_kind, std::abs(double{beside_alpha.first[v]} - with_a.first[v]));
      image_content =
          std::max(image_content, std::abs(double{beside_alpha.first[v]} - beside_self.first[v]));
    }
    std::printf(
        "image prompt's worst logit difference: beside an image vs a text peer %.6g; beside two "
        "image peers of other content %.6g\n",
        image_kind, image_content);
    EXPECT_EQ(beside_self.first, beside_alpha.first)
        << "an image prompt's logits depend on its image peer's content";
    std::printf("image beside image: %zu prompt waves; beside text: %zu\n", image_waves,
                text_waves);
    EXPECT_GT(image_waves, 0U) << "the image prompts never joined a prefill wave";
    EXPECT_GT(text_waves, 0U) << "the image and text prompts never joined a prefill wave";
    ASSERT_FALSE(with_a.first.empty());
    EXPECT_EQ(with_a_again, with_a) << "one joined composition answered two ways";
    EXPECT_EQ(with_a.first, with_b.first) << "an image prompt's logits depend on its text peer";
  }
  {
    // Quality: mtmd's three-image prompt, each golden row's prefix beside a
    // text prompt of its length, under the tower's whole-prompt bounds.
    const fs::path bounds_path = gd::DefaultPaths().experiments / kExperiment / tower_->bounds;
    const std::string bounds_text = ReadText(bounds_path);
    ASSERT_FALSE(bounds_text.empty()) << bounds_path;
    std::printf("bounds %s sha256 %s\n", bounds_path.c_str(),
                llmp::base::ToHex(llmp::base::Sha256().Update(bounds_text).Finish()).c_str());
    auto bounds = json::Parse(bounds_text);
    ASSERT_TRUE(bounds.has_value());
    const auto lb = *bounds->root().find("logits");
    const auto num = [&](std::string_view key) { return *lb.find(key)->float64(); };
    auto golden = LoadLogits(tower_->logits_experiment, tower_->logits_file);
    ASSERT_TRUE(golden.has_value()) << golden.error();
    const auto& tokens = scored_prompt->tokens();
    const auto& media = scored_media;
    std::vector<std::int32_t> peer(tokens.size());
    for (std::size_t i = 0; i < peer.size(); ++i)
      peer[i] = 1000 + static_cast<std::int32_t>((i * 41 + 7) % 20000);
    std::vector<std::vector<float>> rows(golden->rows.size());
    std::size_t unjoined = 0;
    for (std::size_t i = 0; i < golden->rows.size(); ++i) {
      const std::uint32_t p = golden->rows[i].position;
      std::vector<rt::Llm::PromptMedia> spans;
      bool cut = false;
      for (const auto& span : media->spans) {
        if (span.first >= p) continue;
        if (span.first + span.rows > p) cut = true;
        spans.push_back(span);
      }
      if (cut) continue;
      rows[i] = joined(std::span(tokens).first(p), spans, std::span(peer).first(p), {}).first;
      if (HasFailure()) return;
      unjoined += last_waves == 0 ? 1 : 0;
    }
    const auto scored = Score(*golden, rows, num("near_tie"));
    std::printf(
        "%s joined beside text: %u rows (%zu unjoined), agree %u, near ties %u, hard %u; |nll| "
        "mean %.6g p99 %.6g; top-32 mean %.6g p99 %.6g\n",
        tower_->name.c_str(), scored.rows, unjoined, scored.agree, scored.ties, scored.hard,
        scored.mean_nll, scored.p99_nll, scored.mean_topk, scored.p99_topk);
    EXPECT_EQ(unjoined, 0U) << "a scored prefix never joined its peer in a prefill wave";
    EXPECT_GT(scored.rows, 0U);
    EXPECT_LE(scored.mean_nll, num("mean_abs_nll_diff"));
    EXPECT_LE(scored.p99_nll, num("p99_abs_nll_diff"));
    EXPECT_LE(scored.mean_topk, num("mean_topk_diff"));
    EXPECT_LE(scored.p99_topk, num("p99_topk_diff"));
    EXPECT_LE(scored.hard, static_cast<std::uint32_t>(num("max_hard_mismatches")));
  }
  ASSERT_TRUE(server_->EndRequestBranches(*vision_));

  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto image_request =
      Ask({chat::TextPart{"Describe this picture in one sentence.\n"}, Image("shapes.png")}, 24);
  const auto text_request = Ask({chat::TextPart{"Name three primary colors."}}, 24);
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
  const std::string image_alone = alone(image_request);
  const std::string text_alone = alone(text_request);
  std::printf("image alone: %s\ntext alone: %s\n", image_alone.c_str(), text_alone.c_str());
  EXPECT_FALSE(image_alone.empty());
  // The cohort twice at one composition: bit-equal (reproducible). Its
  // answers beside the solo ones are printed, not gated (a mixture of
  // experts' batch shapes change bits; quality is
  // AJoinedImagePromptScoresWithinTheBounds').
  const auto cohort = [&] {
    std::array<TestExchange, 2> exchanges;
    std::vector<Member> members(2);
    members[0].request = &image_request;
    members[0].exchange = &exchanges[0];
    members[1].request = &text_request;
    members[1].exchange = &exchanges[1];
    Drive(backend, members);
    for (const auto& m : members)
      EXPECT_TRUE(m.result && *m.result)
          << (m.result && !*m.result ? m.result->error().message : "");
    return std::pair{exchanges[0].content, exchanges[1].content};
  };
  const auto first = cohort();
  const auto again = cohort();
  std::printf("cohort image: %s (solo %s)\ncohort text: %s (solo %s)\n", first.first.c_str(),
              first.first == image_alone ? "equal" : "differs", first.second.c_str(),
              first.second == text_alone ? "equal" : "differs");
  EXPECT_FALSE(first.first.empty());
  EXPECT_EQ(again, first) << "one cohort composition answered two ways";
  EXPECT_TRUE(backend.healthy()) << backend.failure();
}

// An image joining a cohort whose peer is decoding, twice at one
// composition: once of the installed geometry's size (encoded under the
// cohort's lease) and once of a new size (its graphs install only without a
// lease, so the cohort's lease ends at the completed unit and is taken
// again, NodeBackend::EncodePendingMedia). Only the lease path differs, so
// both members' answers are bit-equal across the two runs. Their solo
// answers are printed, not gated (AJoinedImagePromptScoresWithinTheBounds
// judges a joined image prompt's quality).
std::uint64_t VisionCounter(std::string_view extra, std::string_view name) {
  const std::string key = std::format("\"{}\":", name);
  const auto at = extra.find(key);
  if (at == std::string_view::npos) return UINT64_MAX;
  return std::strtoull(std::string(extra.substr(at + key.size(), 20)).c_str(), nullptr, 10);
}
std::uint64_t GeometriesRefused(std::string_view extra) {
  return VisionCounter(extra, "geometry_refused");
}
std::uint64_t EncodedUnderLease(std::string_view extra) {
  return VisionCounter(extra, "under_cohort_lease");
}
TEST_P(VisionServingGpuGemma4, AnImageOfANewSizeJoinsADecodingPeer) {
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto text_request = Ask({chat::TextPart{"Count from one to twenty in words."}}, 48);
  const auto first_image =
      Ask({chat::TextPart{"Describe this picture in one sentence.\n"}, Image("photo.jpg")}, 16);
  const auto image_request =
      Ask({chat::TextPart{"Describe this picture in one sentence.\n"}, Image("tall.png")}, 24);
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
  const std::string image_alone = alone(image_request);  // tall.png's geometry installed
  const auto cohort = [&](double& longest) {
    std::array<TestExchange, 2> exchanges;
    std::vector<Member> members(2);
    members[0].request = &text_request;
    members[0].exchange = &exchanges[0];
    members[1].request = &image_request;
    members[1].exchange = &exchanges[1];
    members[1].start = [&] { return exchanges[0].content.size() >= 8; };
    longest = Drive(backend, members);
    for (const auto& m : members)
      EXPECT_TRUE(m.result && *m.result)
          << (m.result && !*m.result ? m.result->error().message : "");
    return std::pair{exchanges[0].content, exchanges[1].content};
  };
  double longest = 0;
  const auto before = GeometriesRefused(vision_->extra());
  const auto leased_before = EncodedUnderLease(vision_->extra());
  const auto installed = cohort(longest);
  const auto between = GeometriesRefused(vision_->extra());
  // The installed size's image was encoded beneath the cohort's lease (not
  // before the join, which would leave this arm nothing to show).
  EXPECT_EQ(EncodedUnderLease(vision_->extra()), leased_before + 1)
      << "the installed size's image was not encoded under the cohort's lease";
  std::printf("an image of the installed size beside a decoding peer: longest unit %.3f s\n",
              longest);
  // photo.jpg's geometry installed last: the joining image is of another.
  (void)alone(first_image);
  const auto renewed = cohort(longest);
  const auto after = GeometriesRefused(vision_->extra());
  std::printf("an image of a new size beside a decoding peer: longest unit %.3f s\n", longest);
  std::printf("geometries refused under the lease: %llu, %llu, %llu\n",
              static_cast<unsigned long long>(before), static_cast<unsigned long long>(between),
              static_cast<unsigned long long>(after));
  EXPECT_EQ(between, before) << "the installed size's image needed a new geometry";
  EXPECT_GT(after, between) << "the new size's image did not retire the cohort's lease";
  std::printf("peer: %s (solo %s)\nimage: %s (solo %s)\n", installed.first.c_str(),
              installed.first == text_alone ? "equal" : "differs", installed.second.c_str(),
              installed.second == image_alone ? "equal" : "differs");
  EXPECT_FALSE(installed.second.empty());
  EXPECT_EQ(renewed.first, installed.first) << "the lease's retirement changed the peer's answer";
  EXPECT_EQ(renewed.second, installed.second)
      << "the lease's retirement changed the joining image request's answer";
  std::printf("vision: %s\n", vision_->extra().c_str());
  EXPECT_TRUE(backend.healthy()) << backend.failure();
}

// The quality of a joined image prompt: mtmd's three-image prompt, its
// answer teacher-forced (GenerateOptions::teacher) through decode steps
// joined with a decoding text peer, scored at every golden row after the
// images (positions 418 to 479: the answer) against mtmd's golden under the
// answer rows' own registered bounds (bounds-gemma4-*-answer.json: mtmd's
// spread over those rows); the same decode alone is scored too. The
// joined-vs-solo difference is printed, not gated. Exact: the joined arm run
// twice at its composition is bit-equal.
TEST_P(VisionServingGpuGemma4, AJoinedImagePromptScoresWithinTheBounds) {
  const fs::path experiment = gd::DefaultPaths().experiments / kExperiment;
  // The answer rows' own bounds (bounds_gemma4_answer.py: P3a's v2 rule
  // over those rows alone), not the whole prompt's.
  const fs::path bounds_path = experiment / tower_->answer_bounds;
  const std::string bounds_text = ReadText(bounds_path);
  ASSERT_FALSE(bounds_text.empty()) << bounds_path;
  std::printf("bounds %s sha256 %s\n", bounds_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(bounds_text).Finish()).c_str());
  auto bounds = json::Parse(bounds_text);
  ASSERT_TRUE(bounds.has_value());
  const auto lb = *bounds->root().find("logits");
  const auto num = [&](std::string_view key) { return *lb.find(key)->float64(); };
  const auto subset = *bounds->root().find("rows");
  auto golden = LoadLogits(tower_->logits_experiment, tower_->logits_file);
  ASSERT_TRUE(golden.has_value()) << golden.error();
  auto parsed = rt::api::ParseChatRequest(OpenAiBody(), memory_.get());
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
  // The bounds were registered for exactly these rows.
  ASSERT_EQ(*subset.find("first")->float64(), static_cast<double>(start));
  ASSERT_EQ(*subset.find("count")->float64(), static_cast<double>(n));
  ASSERT_GE(tokens.size(), start + n);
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
  const auto arm = [&](bool joined) -> std::vector<std::vector<float>> {
    std::vector<std::vector<float>> scored(golden->rows.size());
    EXPECT_TRUE(server_->SelectRequestBranches(*vision_, branches));
    EXPECT_TRUE((*b0)->Clear());
    EXPECT_TRUE((*b1)->Clear());
    const auto prefill = [&](rt::Llm::Branch& branch, std::span<const std::int32_t> prefix,
                             std::span<const rt::Llm::PromptMedia> spans) {
      auto begun =
          spans.empty() ? branch.BeginPrompt(prefix) : branch.BeginMediaPrompt(prefix, spans);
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
      const auto last = prefill(**b1, peer_tokens, {});
      auto began = (*b1)->BeginGeneration(last, peer_options, peer_out);
      EXPECT_TRUE(began) << (began ? "" : began.error());
      if (began) peer = std::move(*began);
      // The peer is decoding when the image request joins.
      for (int step = 0; peer && step < 4; ++step) {
        const std::array one{peer.get()};
        EXPECT_TRUE(vision_->RunGenerationWave(one));
      }
    }
    const auto last = prefill(**b0, std::span(tokens).first(start), media->spans);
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
        "%s %.*s: %u rows, agree %u, near ties %u, hard %u; |nll| mean %.6g p99 %.6g; top-32 "
        "mean %.6g p99 %.6g\n",
        tower_->name.c_str(), static_cast<int>(what.size()), what.data(), s.rows, s.agree, s.ties,
        s.hard, s.mean_nll, s.p99_nll, s.mean_topk, s.p99_topk);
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
}

// A hung encoding (its encoder's weight reads held, the node's patience
// cancelling it: rung 1) is recovered through the hang ladder's rung 2 on
// the serial path and in a cohort (503); the next request is exact. As
// Gemma 3's (VisionServingGpu.AHungEncodingIsRecoveredOnBothPaths).
TEST_P(VisionServingGpuGemma4, AHungEncodingIsRecoveredOnBothPaths) {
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

// A swap away and back with the vision model resident: both halves page
// out and back in, and the image prompt's logits are bit-equal.
TEST_P(VisionServingGpuGemma4, SwapsAwayAndBackExactly) {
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

// A cancelled encoding, and an image prompt cancelled between its units,
// leave the next request exact.
TEST_P(VisionServingGpuGemma4, CancelledImageRequestLeavesTheNextExact) {
  Activate(*vision_);
  auto prompt = Prepare(Ask({chat::TextPart{"What is this?\n"}, Image("tall.png")}, 8));
  ASSERT_TRUE(prompt) << prompt.error();
  auto media = Encode(*prompt);
  ASSERT_TRUE(media) << media.error();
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
                            Image("tall.png"), chat::TextPart{std::string(1200, 'x')}},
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

// A new image geometry whose install cannot have its room (the node's free
// budget held by pinned staging the server does not account for), on both
// routes: the serial one (NodeBackend::Complete) and the cohort's
// (EncodePendingMedia). The staging is taken and given back at the
// encoder's own checkpoints (its go_on, asked before each image and each
// typed stage, through the exchange's Continue), so it presses on the
// install alone and not on the conversation state the request needs
// besides: taken exactly (no reclaim) just before the install, given back
// once the install is through. With reclaimable memory beside it (idle
// conversations), the encoder's relief frees what the install fell short
// and the request answers as it does alone; the idle conversation then
// answers again exactly. With nothing left to reclaim (staging taken until
// nothing more could be), the request is answered 503 capacity_refused, not
// 500, and the previous geometry still serves.
TEST_P(VisionServingGpuGemma4, AGeometryRefusedForRoomIsRelievedOrAnswered503OnBothPaths) {
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  auto& node = server_->node();
  const auto photo =
      Ask({chat::TextPart{"Describe this picture in one sentence.\n"}, Image("photo.jpg")}, 16);
  const auto tall =
      Ask({chat::TextPart{"Describe this picture in one sentence.\n"}, Image("tall.png")}, 16);
  const auto wide =
      Ask({chat::TextPart{"Describe this picture in one sentence.\n"}, Image("wide.png")}, 16);
  const auto shapes =
      Ask({chat::TextPart{"Describe this picture in one sentence.\n"}, Image("shapes.png")}, 16);
  const auto small_img =
      Ask({chat::TextPart{"Describe this picture in one sentence.\n"}, Image("small.png")}, 16);
  const auto text = Ask({chat::TextPart{"Name three colors."}}, 12);
  const auto serial = [&](const rt::api::ChatRequest& request, TestExchange& exchange) {
    return backend.Complete(request, exchange);
  };
  const auto cohort = [&](const rt::api::ChatRequest& request, TestExchange& exchange) {
    std::vector<Member> one(1);
    one[0].request = &request;
    one[0].exchange = &exchange;
    Drive(backend, one);
    if (!one[0].result) {
      rt::api::Error none;
      none.status = 0;
      none.message = "no result";
      return std::expected<rt::api::Completion, rt::api::Error>(std::unexpected(std::move(none)));
    }
    return std::move(*one[0].result);
  };
  const auto answer = [&](const rt::api::ChatRequest& request) {
    TestExchange exchange;
    auto done = backend.Complete(request, exchange);
    EXPECT_TRUE(done) << (done ? "" : done.error().message);
    return exchange.content;
  };
  const std::string photo_alone = answer(photo);  // photo.jpg's geometry installed
  const std::string text_alone = answer(text);    // an idle conversation kept
  std::vector<void*> pins;
  std::vector<llmp::catalog::ExtentId> staging;
  const auto release = [&] {
    for (void* pin : pins) EXPECT_TRUE(node.FreePinned(pin));
    pins.clear();
  };
  struct Release {
    std::function<void()> run;
    ~Release() { run(); }
  } released{release};
  // Exactly what is free (no reclaim), or everything (each refused pin has
  // the reclaim order free what it can first, so nothing reclaimable is
  // left but what a request holds).
  const auto hold_free = [&] {
    auto free = node.FreeBytes();
    EXPECT_TRUE(free) << (free ? "" : free.error());
    if (!free || *free < 256) return;
    auto pin = node.Pinned(*free, llmp::engine::kShared, staging);
    EXPECT_TRUE(pin) << (pin ? "" : pin.error());
    if (pin) pins.push_back(*pin);
  };
  const auto hold_everything = [&] {
    for (std::uint64_t chunk = 1ULL << 30U; chunk >= (2ULL << 20U); chunk /= 2)
      for (auto pin = node.Pinned(chunk, llmp::engine::kShared, staging); pin;
           pin = node.Pinned(chunk, llmp::engine::kShared, staging))
        pins.push_back(*pin);
    hold_free();
  };
  constexpr std::string_view kRelief = " MiB needed for an image encoder's room refused";
  const auto reliefs = [&] {
    std::size_t count = 0;
    const std::string log = Log();
    for (auto at = log.find(kRelief); at != std::string::npos; at = log.find(kRelief, at + 1))
      ++count;
    return count;
  };
  // `take` at the request's first checkpoint (before its image's install:
  // both routes encode a lone request's images before its state is leased,
  // the cohort's in its first unit; `leased` waits for a lease instead),
  // `give` at the second after a relief (the retry's first typed stage: its
  // install through).
  const auto squeeze = [&](TestExchange& exchange, std::function<void()> take, bool give,
                           bool leased) {
    const std::size_t before = reliefs();
    const auto stream = vision_->paged().stream();
    exchange.on_continue = [&, take = std::move(take), give, leased, stream, before, taken = false,
                            after = 0]() mutable {
      if (!taken && (!leased || node.InRequest(stream))) {
        taken = true;
        take();
      }
      if (give && taken && !pins.empty() && reliefs() > before && ++after == 2) release();
    };
  };
  struct Case {
    const char* route;
    std::function<std::expected<rt::api::Completion, rt::api::Error>(const rt::api::ChatRequest&,
                                                                     TestExchange&)>
        run;
    const rt::api::ChatRequest* relieved;  // of a size not installed yet
    const rt::api::ChatRequest* refused;   // of a size not installed yet
    bool leased;
  };
  // With pressure-based geometry retention (kRetainAllGeometries), each
  // squeezed case uses a distinct unseen image geometry so the encoder must
  // actually install a new geometry rather than hitting a retained entry.
  // Flush any cached plans/graphs from the baseline warmup so both the serial
  // and cohort routes start with only the idle conversation reclaimable.
  hold_everything();
  release();
  std::vector<std::pair<const rt::api::ChatRequest*, std::string>> relieved_answers;
  for (const Case& c : {Case{"serial", serial, &tall, &wide, false},
                        Case{"cohort", cohort, &shapes, &small_img, false}}) {
    SCOPED_TRACE(c.route);
    // An idle conversation resident to be reclaimed (the last refusal's
    // staging spilled every one; this answer restores it, exactly).
    EXPECT_EQ(answer(text), text_alone) << "the idle conversation did not answer again exactly";
    const std::size_t before = reliefs();
    {
      TestExchange exchange;
      squeeze(exchange, hold_free, true, c.leased);
      auto done = c.run(*c.relieved, exchange);
      release();
      ASSERT_TRUE(done) << done.error().status << " " << done.error().message << "\n" << Log();
      EXPECT_FALSE(exchange.content.empty()) << "relieved, the image produced no content";
      relieved_answers.emplace_back(c.relieved, exchange.content);
    }
    EXPECT_GT(reliefs(), before) << "the encoder's install was not refused and relieved";
    EXPECT_EQ(answer(text), text_alone) << "the idle conversation did not answer again exactly";
    {
      TestExchange exchange;
      squeeze(exchange, hold_everything, false, c.leased);
      auto done = c.run(*c.refused, exchange);
      release();
      ASSERT_FALSE(done) << "an image whose install has no room answered";
      EXPECT_EQ(done.error().status, 503) << done.error().message << "\n" << Log();
      EXPECT_EQ(done.error().code, "capacity_refused") << done.error().message;
      EXPECT_NE(done.error().message.find("images could not be encoded"), std::string::npos)
          << done.error().message;
    }
    EXPECT_TRUE(backend.healthy()) << backend.failure();
  }
  // The refusals left the previous geometry (photo.jpg's) serving, and each
  // relieved image matches an unsqueezed answer exactly.
  EXPECT_EQ(answer(photo), photo_alone);
  for (const auto& [req, content] : relieved_answers) {
    EXPECT_EQ(content, answer(*req)) << "relieved, the image answered otherwise";
  }
  // Each relief asked for what the install fell short, less than the
  // encoder's weights alone (which a relief sized by the encoder's whole
  // room would have added).
  const double weight_mib =
      static_cast<double>(vision_->encoder_weights().size() * (2ULL << 20U)) / (1U << 20U);
  const std::string log = Log();
  for (auto at = log.find(kRelief); at != std::string::npos; at = log.find(kRelief, at + 1)) {
    const auto line = log.rfind('\n', at) + 1;
    std::printf("%s\n", log.substr(line, log.find('\n', at) - line).c_str());
    const auto of = log.rfind(" of ", at);
    ASSERT_NE(of, std::string::npos);
    const double needed = std::strtod(log.substr(of + 4, at - of - 4).c_str(), nullptr);
    EXPECT_GT(needed, 0.0);
    EXPECT_LT(needed, weight_mib) << "a relief asked for more than the encoder's weights";
  }
}

// Client-sized images: a 4032x3024 phone JPEG (1,064 rows) and three
// 1920x1080 screenshots (920 rows each) are taken, each costing its own
// rows exactly.
TEST_P(VisionServingGpuGemma4, PhonePhotosAndScreenshotsAreTaken) {
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  {
    const auto request =
        Ask({chat::TextPart{"Describe this photo in one sentence.\n"}, Image("large.jpg")}, 24);
    auto prompt = Prepare(request);
    ASSERT_TRUE(prompt) << prompt.error();
    ASSERT_EQ(prompt->media_first.size(), 1U);
    EXPECT_LT(prompt->tokens().size(), 1064U + 64U);
    EXPECT_GT(prompt->tokens().size(), 1064U);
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
    EXPECT_LT(prompt->tokens().size(), 3U * 920U + 64U);
    EXPECT_GT(prompt->tokens().size(), 3U * 920U);
    TestExchange exchange;
    auto done = backend.Complete(request, exchange);
    ASSERT_TRUE(done) << done.error().message;
    std::printf("screenshots: %s\n", exchange.content.c_str());
    EXPECT_FALSE(exchange.content.empty());
  }
  EXPECT_TRUE(backend.healthy()) << backend.failure();
}

// P3a-3c's downstream score of a large image: large.jpg (4032 x 3024,
// 1,064 rows), decoded and fitted by serving (libjpeg-turbo, as Pillow
// decodes it), its prompt's rows after the image teacher-forced and scored
// against llama.cpp mtmd's (inputs/large-image-gemma4.txt) within bounds
// registered from mtmd's own eight scoring geometries before this ran
// (bounds_gemma4_answer.py, P3a's v2 rule over those rows).
TEST_P(VisionServingGpuGemma4, ALargeImagePromptScoresWithinTheBounds) {
  const fs::path experiment = gd::DefaultPaths().experiments / kExperiment;
  const fs::path bounds_path = experiment / tower_->large_bounds;
  const std::string bounds_text = ReadText(bounds_path);
  ASSERT_FALSE(bounds_text.empty()) << bounds_path;
  std::printf("bounds %s sha256 %s\n", bounds_path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(bounds_text).Finish()).c_str());
  auto bounds = json::Parse(bounds_text);
  ASSERT_TRUE(bounds.has_value());
  const auto lb = *bounds->root().find("logits");
  const auto num = [&](std::string_view key) { return *lb.find(key)->float64(); };
  const auto subset = *bounds->root().find("rows");
  auto golden = LoadLogits(tower_->large_experiment, tower_->large_file);
  ASSERT_TRUE(golden.has_value()) << golden.error();
  ASSERT_EQ(golden->images.size(), 1U);
  ASSERT_EQ(golden->images[0].second, 1064U);
  const std::string body = std::format(
      R"({{"model":"{}","temperature":0,"messages":[{{"role":"user","content":[)"
      R"({{"type":"image_url","image_url":{{"url":"data:image/jpeg;base64,{}"}}}},)"
      R"({{"type":"text","text":"\nWhat is in this picture?"}}]}},)"
      R"({{"role":"assistant","content":"{}"}},{{"role":"user","content":"Thanks."}}]}})",
      tower_->name, Base64(ReadText(Input("large.jpg"))), kLargeAnswer);
  auto parsed = rt::api::ParseChatRequest(body, memory_.get());
  ASSERT_TRUE(parsed) << parsed.error().message;
  auto prompt = Prepare(*parsed);
  ASSERT_TRUE(prompt) << prompt.error();
  const auto& tokens = prompt->tokens();
  ASSERT_EQ(prompt->media_first.size(), 1U);
  EXPECT_EQ(prompt->media_first[0], golden->images[0].first);
  ASSERT_GE(tokens.size(), golden->ids.size());
  const std::uint32_t images_end = golden->images[0].first + golden->images[0].second;
  std::size_t differ = 0;
  for (std::size_t i = 0; i < golden->ids.size(); ++i)
    if ((i < golden->images[0].first || i >= images_end) && tokens[i] != golden->ids[i]) ++differ;
  EXPECT_EQ(differ, 0U) << "the rendering differs from mtmd's tokenization";
  EXPECT_NE(prompt->media_fit.find(R"("rows":1064)"), std::string::npos) << prompt->media_fit;
  std::size_t tail = 0;
  while (tail < golden->rows.size() && golden->rows[tail].position <= images_end) ++tail;
  ASSERT_LT(tail, golden->rows.size());
  const std::uint32_t start = golden->rows[tail].position;
  const std::size_t n = golden->rows.size() - tail;
  ASSERT_EQ(*subset.find("first")->float64(), static_cast<double>(start));
  ASSERT_EQ(*subset.find("count")->float64(), static_cast<double>(n));
  Activate(*vision_);
  auto media = Encode(*prompt);
  ASSERT_TRUE(media) << media.error();
  ASSERT_EQ(media->spans.size(), 1U);
  EXPECT_EQ(media->spans[0].rows, 1064U);
  auto branch = vision_->branch(0);
  ASSERT_TRUE(branch) << branch.error();
  const std::array branches{*branch};
  LogitsGolden answer = *golden;
  answer.rows.erase(answer.rows.begin(), answer.rows.begin() + static_cast<std::ptrdiff_t>(tail));
  const auto run = [&](bool inject) {
    std::vector<std::vector<float>> out(answer.rows.size());
    EXPECT_TRUE(server_->SelectRequestBranches(*vision_, branches));
    for (std::size_t i = 0; i < answer.rows.size(); ++i) {
      EXPECT_TRUE((*branch)->Clear());
      const auto prefix = std::span(tokens).first(answer.rows[i].position);
      auto begun = inject ? (*branch)->BeginMediaPrompt(prefix, media->spans)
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
  const auto scored = Score(answer, run(true), num("near_tie"));
  std::printf(
      "%s large.jpg: %u rows, agree %u, near ties %u, hard %u; |nll| mean %.6g p99 %.6g; top-32 "
      "mean %.6g p99 %.6g\n",
      tower_->name.c_str(), scored.rows, scored.agree, scored.ties, scored.hard, scored.mean_nll,
      scored.p99_nll, scored.mean_topk, scored.p99_topk);
  EXPECT_EQ(scored.rows, n);
  EXPECT_LE(scored.mean_nll, num("mean_abs_nll_diff"));
  EXPECT_LE(scored.p99_nll, num("p99_abs_nll_diff"));
  EXPECT_LE(scored.mean_topk, num("mean_topk_diff"));
  EXPECT_LE(scored.p99_topk, num("p99_topk_diff"));
  EXPECT_LE(scored.hard, static_cast<std::uint32_t>(num("max_hard_mismatches")));
  // The control: without the image's rows the answer scores far off.
  const auto control = Score(answer, run(false), num("near_tie"));
  std::printf("control (no rows): |nll| mean %.6g p99 %.6g, hard %u\n", control.mean_nll,
              control.p99_nll, control.hard);
  EXPECT_GT(control.mean_nll, num("mean_abs_nll_diff"));
}

// P3a-3c's fit: an image whose rows leave the completion no room is scaled
// down (its aspect kept) to the rows the context leaves, reported in the
// response's `llmp` object, and encoded at that size; refused only below
// the encoder's least size. OpenAI's detail low fits to the least budget.
TEST_P(VisionServingGpuGemma4, ImagesFitTheContextAndTheirDetail) {
  const auto ask = [&](chat::ImagePart image, std::uint32_t max_tokens) {
    return Prepare(Ask({image, chat::TextPart{"\nWhat is in this picture?"}}, max_tokens));
  };
  auto whole = ask(Image("large.jpg"), 8);
  ASSERT_TRUE(whole) << whole.error();
  ASSERT_EQ(whole->media_first.size(), 1U);
  const std::uint64_t text = whole->tokens().size() - 1064;
  EXPECT_NE(whole->media_fit.find(R"("fitted":[1824,1344],"rows":1064,"detail":"auto","scale":1)"),
            std::string::npos)
      << whole->media_fit;
  const std::uint32_t usable = vision_->usable_context();
  ASSERT_GT(usable, text + 600);
  // 500 rows left for the image: it is fitted to them.
  auto fitted = ask(Image("large.jpg"), static_cast<std::uint32_t>(usable - text - 500));
  ASSERT_TRUE(fitted) << fitted.error();
  const std::uint64_t rows = fitted->tokens().size() - text;
  std::printf("fitted to the context: %llu rows; %s\n", static_cast<unsigned long long>(rows),
              fitted->media_fit.c_str());
  EXPECT_LE(rows, 500U);
  EXPECT_GE(rows, 400U);
  EXPECT_EQ(fitted->media_fit.find(R"("scale":1})"), std::string::npos) << fitted->media_fit;
  ASSERT_EQ(fitted->validated_media.size(), 1U);
  const auto& item = fitted->validated_media[0];
  EXPECT_LT(item.fit_scale, 1.0);
  auto size =
      chat::FitSizeOf(4032, 3024, chat::WithMostPixels(vision_->vision().input, item.fit_pixels));
  ASSERT_TRUE(size.has_value());
  EXPECT_NEAR(static_cast<double>(size->width) / size->height, 4.0 / 3.0, 0.1);
  Activate(*vision_);
  auto media = Encode(*fitted);
  ASSERT_TRUE(media) << media.error();
  EXPECT_EQ(media->spans[0].rows, rows);
  EXPECT_EQ(media->images[0].width, size->width);
  // Below the encoder's least size (63 rows for this image): refused.
  auto refused = ask(Image("large.jpg"), static_cast<std::uint32_t>(usable - text - 50));
  ASSERT_FALSE(refused);
  EXPECT_NE(refused.error().find("least size"), std::string::npos) << refused.error();
  // detail low: the processor's least budget, 70 cells at most.
  chat::ImagePart low = Image("large.jpg");
  low.detail = chat::ImageDetail::kLow;
  auto small = ask(low, 8);
  ASSERT_TRUE(small) << small.error();
  EXPECT_EQ(small->tokens().size() - text, 63U);
  EXPECT_NE(small->media_fit.find(R"("detail":"low")"), std::string::npos) << small->media_fit;
  auto low_media = Encode(*small);
  ASSERT_TRUE(low_media) << low_media.error();
  EXPECT_EQ(low_media->spans[0].rows, 63U);
}

// An image's fit is fixed the first time its conversation sends it
// (docs/runtime-serving.md, "Images fitted to the context keep their fit
// across a conversation"): a later turn keeps it, with its rows and media
// keys, even when the context would now hold it whole or would want it
// smaller, so the turn's history keys equal the first turn's and its state
// stays reusable. Only the latest turn's images are fitted afresh.
TEST_P(VisionServingGpuGemma4, AnImagesFitIsKeptAcrossTurns) {
  const std::vector<chat::MessagePart> first{Image("large.jpg"),
                                             chat::TextPart{"\nWhat is in this picture?"}};
  auto whole = Prepare(Ask(first, 8));
  ASSERT_TRUE(whole) << whole.error();
  const std::uint64_t text = whole->tokens().size() - 1064;
  const std::uint32_t usable = vision_->usable_context();
  ASSERT_GT(usable, text + 600);
  // Turn 1, near the context's end: fitted down (its latest turn, so a
  // retry with another budget is fitted afresh, as here).
  auto turn1 = Prepare(Ask(first, static_cast<std::uint32_t>(usable - text - 500)));
  ASSERT_TRUE(turn1) << turn1.error();
  ASSERT_EQ(turn1->validated_media.size(), 1U);
  const auto& fitted = turn1->validated_media[0];
  ASSERT_LT(fitted.fit_scale, 1.0);
  EXPECT_NE(turn1->media_fit.find(R"("kept":false)"), std::string::npos) << turn1->media_fit;
  const std::uint32_t rows = static_cast<std::uint32_t>(turn1->tokens().size() - text);
  std::printf("turn 1: %s\n", turn1->media_fit.c_str());
  // Its fit is remembered once its reply is known (the route calls this
  // with the digest of the reply it delivered), under that reply.
  ASSERT_TRUE(turn1->remember_fits);
  const auto reply = [](std::string_view text) { return chat::ReplyDigest{}.Text(text).Finish(); };
  // Turn 2: the image is history; a small completion would let it fit
  // whole, but it keeps turn 1's fit.
  const auto turn = [&](std::uint32_t max_tokens, std::string_view answer = "A test pattern.") {
    auto request = Ask(first, max_tokens);
    request.messages.push_back({.role = rt::api::Role::kAssistant,
                                .content = chat::Content(std::string(answer)),
                                .reasoning = std::nullopt});
    request.messages.push_back({.role = rt::api::Role::kUser,
                                .content = chat::Content("Which colors does it use?"),
                                .reasoning = std::nullopt});
    return Prepare(request);
  };
  // Before the completion nothing is remembered: its next turn refits it.
  {
    auto early = turn(8);
    ASSERT_TRUE(early) << early.error();
    EXPECT_NE(early->media_fit.find(R"("kept":false)"), std::string::npos) << early->media_fit;
  }
  turn1->remember_fits(reply("A test pattern."), nullptr);
  auto turn2 = turn(8);
  ASSERT_TRUE(turn2) << turn2.error();
  std::printf("turn 2: %s\n", turn2->media_fit.c_str());
  ASSERT_EQ(turn2->validated_media.size(), 1U);
  EXPECT_EQ(turn2->validated_media[0].fit_pixels, fitted.fit_pixels);
  EXPECT_NE(turn2->media_fit.find(R"("kept":true)"), std::string::npos) << turn2->media_fit;
  ASSERT_EQ(turn2->media_first.size(), 1U);
  EXPECT_EQ(turn2->media_first[0], turn1->media_first[0]);
  // The history's keys through the image are turn 1's: its state is reused.
  const std::size_t through = turn1->media_first[0] + rows;
  const auto keys1 = rt::service_detail::KeyedPromptTokens(*vision_, *turn1, turn1->tokens());
  const auto keys2 = rt::service_detail::KeyedPromptTokens(*vision_, *turn2, turn2->tokens());
  ASSERT_GE(keys2.size(), through);
  EXPECT_TRUE(std::equal(keys1.begin(), keys1.begin() + static_cast<std::ptrdiff_t>(through),
                         keys2.begin()));
  // Turn 2 with a completion past what the context leaves: the old image
  // is not shrunk again (the prompt is what it was; the context's limit
  // applies as for any prompt).
  auto turn2_long = turn(static_cast<std::uint32_t>(usable));
  if (turn2_long) {
    EXPECT_EQ(turn2_long->validated_media[0].fit_pixels, fitted.fit_pixels);
    EXPECT_NE(turn2_long->media_fit.find(R"("kept":true)"), std::string::npos);
  } else {
    EXPECT_EQ(turn2_long.error().find("least size"), std::string::npos) << turn2_long.error();
  }
  // A regenerate of turn 1 (its latest turn again) is fitted as new; with
  // room it takes the whole image, and its other reply is its own branch:
  // remembered under that reply, it neither shares nor overwrites turn 1's.
  auto regenerated = Prepare(Ask(first, 8));
  ASSERT_TRUE(regenerated) << regenerated.error();
  ASSERT_EQ(regenerated->validated_media.size(), 1U);
  EXPECT_NE(regenerated->media_fit.find(R"("rows":1064)"), std::string::npos)
      << regenerated->media_fit;
  EXPECT_NE(regenerated->media_fit.find(R"("kept":false)"), std::string::npos);
  {
    auto diverged = turn(8, "Colored bars.");  // its branch before its completion
    ASSERT_TRUE(diverged) << diverged.error();
    EXPECT_NE(diverged->media_fit.find(R"("kept":false)"), std::string::npos);
  }
  ASSERT_TRUE(regenerated->remember_fits);
  regenerated->remember_fits(reply("Colored bars."), nullptr);
  auto branch = turn(8, "Colored bars.");
  ASSERT_TRUE(branch) << branch.error();
  EXPECT_NE(branch->media_fit.find(R"("rows":1064)"), std::string::npos) << branch->media_fit;
  EXPECT_NE(branch->media_fit.find(R"("kept":true)"), std::string::npos);
  auto again = turn(8);  // turn 1's conversation still has its own fit
  ASSERT_TRUE(again) << again.error();
  EXPECT_EQ(again->validated_media[0].fit_pixels, fitted.fit_pixels);
  EXPECT_NE(again->media_fit.find(R"("kept":true)"), std::string::npos) << again->media_fit;
  // A different conversation (other text before the image) is its own:
  // the same image as history there is not this conversation's entry.
  auto other = Ask({chat::TextPart{"Look:\n"}, Image("large.jpg")}, 8);
  other.messages.push_back({.role = rt::api::Role::kAssistant,
                            .content = chat::Content("A test pattern."),
                            .reasoning = std::nullopt});
  other.messages.push_back({.role = rt::api::Role::kUser,
                            .content = chat::Content("Which colors does it use?"),
                            .reasoning = std::nullopt});
  auto elsewhere = Prepare(other);
  ASSERT_TRUE(elsewhere) << elsewhere.error();
  EXPECT_NE(elsewhere->media_fit.find(R"("rows":1064)"), std::string::npos) << elsewhere->media_fit;
  EXPECT_NE(elsewhere->media_fit.find(R"("kept":false)"), std::string::npos);

  // Two images in one message with different details (the same bytes, so
  // only each one's position tells them apart): each keeps its own fit on
  // turn 2, the high one its detail's most pixels and the low one its least.
  auto high = Image("large.jpg");
  high.detail = chat::ImageDetail::kHigh;
  auto low = Image("large.jpg");
  low.detail = chat::ImageDetail::kLow;
  const std::vector<chat::MessagePart> pair{high, low, chat::TextPart{"\nAre these the same?"}};
  auto pair1 = Prepare(Ask(pair, 8));
  ASSERT_TRUE(pair1) << pair1.error();
  ASSERT_EQ(pair1->validated_media.size(), 2U);
  std::printf("pair turn 1: %s\n", pair1->media_fit.c_str());
  const auto high_fit = pair1->validated_media[0].fit_pixels;
  const auto low_fit = pair1->validated_media[1].fit_pixels;
  ASSERT_GT(high_fit, low_fit);
  ASSERT_TRUE(pair1->remember_fits);
  pair1->remember_fits(reply("The same picture twice."), nullptr);
  auto pair_request = Ask(pair, 8);
  pair_request.messages.push_back({.role = rt::api::Role::kAssistant,
                                   .content = chat::Content("The same picture twice."),
                                   .reasoning = std::nullopt});
  pair_request.messages.push_back({.role = rt::api::Role::kUser,
                                   .content = chat::Content("Which is sharper?"),
                                   .reasoning = std::nullopt});
  auto pair2 = Prepare(pair_request);
  ASSERT_TRUE(pair2) << pair2.error();
  std::printf("pair turn 2: %s\n", pair2->media_fit.c_str());
  ASSERT_EQ(pair2->validated_media.size(), 2U);
  EXPECT_EQ(pair2->validated_media[0].fit_pixels, high_fit);
  EXPECT_EQ(pair2->validated_media[1].fit_pixels, low_fit);
  EXPECT_EQ(pair2->media_fit.find(R"("kept":false)"), std::string::npos) << pair2->media_fit;
  ASSERT_EQ(pair2->media_first.size(), 2U);
  EXPECT_EQ(pair2->media_first, pair1->media_first);
}

// A client gone while its image decodes stops the decode (D-102: the
// request's cancellation is the only bound on a progressive JPEG's scans):
// the backend's fit polls the request's exchange (Continue, as a
// disconnect makes it answer false) between rows of every scan.
TEST_P(VisionServingGpuGemma4, AClientGoneStopsItsImagesDecode) {
  Activate(*vision_);
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  const auto request =
      Ask({Image("appscanp.jpg"), chat::TextPart{"\nDescribe this picture in a word."}}, 2);
  // Uncancelled: how often the request polls its exchange.
  TestExchange whole;
  std::uint64_t polls = 0;
  whole.on_continue = [&] { ++polls; };
  auto done = backend.Complete(request, whole);
  ASSERT_TRUE(done) << done.error().message;
  std::printf("polls: %llu\n", static_cast<unsigned long long>(polls));
  ASSERT_GT(polls, 0U);
  // Gone at every 8th of those polls: one that lands in the decode stops it
  // at that very poll (nothing polls after it), and one before it (the
  // rendering's) ends the request before any output.
  std::uint64_t decode_stops = 0;
  for (std::uint64_t at = 1; at <= polls; at += 8) {
    TestExchange gone;
    std::uint64_t seen = 0;
    gone.on_continue = [&] {
      if (++seen >= at) gone.cancelled = true;
    };
    auto stopped = backend.Complete(request, gone);
    EXPECT_TRUE(gone.content.empty()) << "gone at poll " << at;
    if (stopped) continue;
    EXPECT_NE(stopped.error().message.find("decode was cancelled"), std::string::npos)
        << "gone at poll " << at << ": " << stopped.error().message;
    EXPECT_EQ(seen, at) << "the decode polled on after the client was gone";
    ++decode_stops;
  }
  std::printf("decode stopped by %llu of the disconnects\n",
              static_cast<unsigned long long>(decode_stops));
  EXPECT_GT(decode_stops, 0U) << "no disconnect reached the image's decode";
  TestExchange next;
  auto again = backend.Complete(request, next);
  ASSERT_TRUE(again) << again.error().message;
  EXPECT_EQ(next.content, whole.content);
  EXPECT_TRUE(backend.healthy()) << backend.failure();
}

// Slice P5b: a cohort member's video is decoded and fitted by the media
// worker, off the driver. Its Start returns before the decode (well within
// the fit's own time), a text peer goes on generating meanwhile, and the
// video's answer is the serial path's (which fits on the driver) token for
// token. A member cancelled while its video decodes retires promptly (the
// decode stops at its next packet) and the next request answers exactly.
TEST_P(VisionServingGpuGemma4, AVideoIsFittedOffTheDriver) {
  const fs::path refs = fs::path(llmp::test_support::StandingModelsDir()) / "references" / "m35-p5";
  const std::string clip = ReadText(refs / "inputs" / "video" / "h264-1080p.mp4");
  if (clip.empty()) GTEST_SKIP() << "no video references at " << refs;
  vision_->SetVideoQualifiedForGate(true);  // the path itself, whatever the gate says
  Activate(*vision_);
  const std::string body = std::format(
      R"({{"model":"{}","temperature":0,"max_tokens":12,"messages":[{{"role":"user","content":[)"
      R"({{"type":"video_url","video_url":{{"url":"data:video/mp4;base64,{}"}}}},)"
      R"({{"type":"text","text":"Describe what moves in this video."}}]}}]}})",
      tower_->name, Base64(clip));
  auto parsed = rt::api::ParseChatRequest(body, memory_.get());
  ASSERT_TRUE(parsed) << parsed.error().message;
  const rt::api::ChatRequest video = *parsed;
  const auto text = Ask({chat::TextPart{"Count from one to twenty in words."}}, 24);
  rt::service_detail::NodeBackend backend(*server_, config_, memory_, log_.get());
  TestExchange serial;
  auto answered = backend.Complete(video, serial);
  ASSERT_TRUE(answered) << answered.error().message;
  ASSERT_FALSE(serial.content.empty());
  // The fit alone (decode, sample, resize), as the serial path made it.
  auto prompt = Prepare(video);
  ASSERT_TRUE(prompt) << prompt.error();
  const auto fit_start = std::chrono::steady_clock::now();
  ASSERT_TRUE(Encode(*prompt));
  const double fit_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - fit_start).count();
  // The cohort, the video alone: its Start returns before its fit, and its
  // answer is the serial one (the same composition).
  {
    TestExchange alone;
    std::vector<Member> members(1);
    members[0].request = &video;
    members[0].exchange = &alone;
    const auto t0 = std::chrono::steady_clock::now();
    auto started = backend.Start({.options = video}, alone);
    const double start_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ASSERT_TRUE(started) << started.error().message;
    ASSERT_TRUE(*started);
    members[0].work = std::move(*started);
    (void)Drive(backend, members);
    std::printf("[ video ] fit %.3f s alone; its cohort Start %.3f s\n", fit_seconds,
                start_seconds);
    EXPECT_LT(start_seconds, fit_seconds) << "the video's Start waited for its decode";
    ASSERT_TRUE(members[0].result && *members[0].result)
        << (members[0].result ? members[0].result->error().message : "no result");
    EXPECT_EQ(alone.content, serial.content);
  }
  // Beside a generating text peer: the peer goes on while the video decodes
  // (its units are not held by the decode), and both answer.
  {
    TestExchange video_exchange, text_exchange;
    std::vector<Member> members(2);
    members[0].request = &text;
    members[0].exchange = &text_exchange;
    members[1].request = &video;
    members[1].exchange = &video_exchange;
    auto first = backend.Start({.options = text}, text_exchange);
    ASSERT_TRUE(first && *first);
    members[0].work = std::move(*first);
    for (int i = 0; i < 4096 && text_exchange.content.empty(); ++i) {
      std::array owners{members[0].work.get()};
      ASSERT_TRUE(backend.NextUnit(owners));
      ASSERT_TRUE(backend.Advance(owners));
    }
    ASSERT_FALSE(text_exchange.content.empty());
    auto second = backend.Start({.options = video}, video_exchange);
    ASSERT_TRUE(second) << second.error().message;
    ASSERT_TRUE(*second);
    members[1].work = std::move(*second);
    // While the video is on the media worker, the peer's reply grows.
    const std::size_t peer_before = text_exchange.content.size();
    std::size_t peer_units = 0;
    for (int i = 0;
         i < 4096 && backend.DecodingMedia(*members[1].work) && !members[0].work->terminal(); ++i) {
      std::array<rt::api::CooperativeBackend::Work*, 2> owners{members[0].work.get(),
                                                               members[1].work.get()};
      ASSERT_TRUE(backend.NextUnit(owners));
      ASSERT_TRUE(backend.Advance(owners));
      ++peer_units;
    }
    const std::size_t peer_grew = text_exchange.content.size() - peer_before;
    std::printf("[ video ] %zu units while the video decoded, the peer's reply %zu bytes longer\n",
                peer_units, peer_grew);
    EXPECT_GT(peer_grew, 0u) << "the peer made no progress while the video decoded";
    const double longest = Drive(backend, members);
    std::printf("[ video ] beside a generating peer: longest unit %.3f s\n", longest);
    ASSERT_TRUE(members[0].result && *members[0].result);
    ASSERT_TRUE(members[1].result && *members[1].result)
        << (members[1].result ? members[1].result->error().message : "no result");
    EXPECT_FALSE(video_exchange.content.empty());
  }
  // Cancelled while it decodes: retired promptly, the next exact.
  {
    TestExchange gone;
    auto started = backend.Start({.options = video}, gone);
    ASSERT_TRUE(started && *started);
    // Mid-decode: the worker is idle, so the job runs at once; 10 ms later
    // it is still decoding (32 of the 1080p clip's frames, far longer).
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    EXPECT_TRUE(backend.DecodingMedia(**started)) << "the decode ended before its cancel";
    gone.cancelled = true;
    (*started)->Cancel();
    const auto t0 = std::chrono::steady_clock::now();
    auto retired = backend.Retire(**started);
    const double retire_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ASSERT_TRUE(retired.references_retired);
    std::printf("[ video ] cancelled while decoding: retired in %.3f s\n", retire_seconds);
    EXPECT_LT(retire_seconds, fit_seconds);
  }
  TestExchange next;
  auto again = backend.Complete(video, next);
  ASSERT_TRUE(again) << again.error().message;
  EXPECT_EQ(next.content, serial.content);
  EXPECT_TRUE(backend.healthy()) << backend.failure();
}

INSTANTIATE_TEST_SUITE_P(Towers, VisionServingGpuGemma4, ::testing::Values("gemma26v", "gemma31v"),
                         [](const auto& info) { return info.param; });

// With its assistant as drafter the vision model is refused at setup: a
// media prompt's drafter would read the placeholders' tokens, not the
// image's rows (VisionLlm::Setup).
TEST(VisionServingGpuGemma4Drafter, AVisionModelWithItsAssistantIsRefused) {
  const auto vision = llmp::test_support::V1IdNamed("gemma26-vision");
  const auto gemma = llmp::test_support::V1IdNamed("gemma26");
  const auto assistant = llmp::test_support::V1IdNamed("gemma26-assistant");
  if (!vision || !gemma || !assistant)
    GTEST_FAIL() << "no published v1 gemma26-vision, gemma26 or gemma26-assistant";
  const fs::path published = llmp::test_support::V1Store();
  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = base != nullptr ? base : ::testing::TempDir();
  std::error_code error;
  fs::create_directories(root, error);
  std::string name = (root / "vision-drafter-XXXXXX").string();
  ASSERT_NE(mkdtemp(name.data()), nullptr);
  const fs::path scratch = name;
  cfg::RuntimeRoles roles;
  roles.installed = scratch / "store";
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  for (const auto& path : {roles.installed, roles.spill, roles.state}) {
    ASSERT_TRUE(fs::create_directory(path));
    ASSERT_EQ(chmod(path.c_str(), 0700), 0);
  }
  for (const auto& id : {*vision, *gemma, *assistant}) {
    fs::create_directory_symlink(published / id, roles.installed / id, error);
    ASSERT_FALSE(error) << error.message();
  }
  cfg::ModelEntry llm;
  llm.name = "gemma26v";
  llm.artifact = *gemma;
  llm.encoders = {*vision};
  llm.drafter = *assistant;
  cfg::NodeConfig config;
  config.models = {llm};
  rt::ServingOptions options;
  options.diagnostic_budget_cap_bytes = kExecutionCap;
  options.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
  std::unique_ptr<std::FILE, CloseFile> log(std::tmpfile());
  {
    rt::Server server(config, roles, options, log.get());
    const auto started = server.Start(true);
    ASSERT_FALSE(started) << "a vision model with a drafter was served";
    std::printf("refused: %s\n", started.error().c_str());
    EXPECT_NE(started.error().find("without a drafter"), std::string::npos) << started.error();
    (void)server.TearDown();
  }
  fs::remove_all(scratch);
}

}  // namespace
