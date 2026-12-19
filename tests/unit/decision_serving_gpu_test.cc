// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Clef decisions served (slice P1): the published decision composition (the
// Clef-Flash backbone artifact and its joint head, `llmp import
// --decision-backbone`, in the v1 store) registered by Server::Make as
// EngineDecision, answering real Jev/SystemOne requests on the GB10, against
// upstream PyTorch: the revision's own joint_schema_model.py over
// transformers (tools/reference/clef_decision_golden.py, its golden in
// docs/experiments/m35-p1-clef-decision/golden/).
//
// - The request goes through the route's own parser; the native record
//   (runtime/decision_record.h) equals upstream's encode_record token for
//   token, spans included.
// - Per-option probabilities of each request alone against the golden's
//   truth, within bounds.json (written from the reference's own variance
//   before the first native run; this test prints its SHA-256 first).
// - Ragged batches of 2 and 4 against each request alone, each batch run
//   twice in different orders (a replayed step writing stale ports or rows
//   would show): every member within its own quality bound against the
//   reference truth (|batched - solo| printed, not gated), the bound it meets
//   alone (slice J1b; a request the reference does not answer: no farther
//   from upstream's answer than alone by more than the pooled bound), or an
//   accepted exception (owner, slice J1c; orchestrator, slice G4). The prompts join (qwen35's
//   policy since J1c); LLMP_DIAGNOSTIC_PROMPTS_ALONE=1 runs them alone (the A/B arm,
//   docs/experiments/m35-j1c-qwen35-joined-adopt). One request beside peers of two other lengths:
//   within its bound against the reference beside each. Exact: each composition again is bit-equal
//   where its head geometry is the first run's (and twice in a row always); one request's answers
//   in one geometry and position are bit-equal beside a peer of the same length and spans but other
//   content (no cross-owner state; slice J1).
// - No state outlives a request (the token stage's branches empty, live
//   state back to its value before); the typed ports are exactly the
//   geometry's rows; a cancelled request (between units) answers nothing
//   and the next one is exact; solo timing beside the reference's.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "artifact/composition.h"
#include "base/json.h"
#include "base/media.h"
#include "base/sha256.h"
#include "catalog/catalog.h"
#include "engine/paged_node.h"
#include "runtime/api.h"
#include "runtime/decision_record.h"
#include "runtime/engine_pipeline.h"
#include "runtime/intake_limits.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "spec/decision.h"
#include "spec/mappings/clef.h"
#include "support/golden.h"
#include "tokenizer/tokenizer.h"
#include "v1_frozen.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace json = llmp::base::json;
namespace gd = llmp::test_support::golden;

constexpr std::string_view kExperiment = "m35-p1-clef-decision";
// The published backbones (P1c's re-imports with the qwen35 mapping's
// rope_sections, P3b-1a; the text tests take them too).
constexpr std::string_view kP1cFlashBf16 =
    "538d5b315a533491d11f07f177135f7be3ea6eff3833cb5271dd054aa0877587";
constexpr std::string_view kP1cFlashQ4 =
    "7b636085a5d949ffa4a14a8db422613f4bd0c545c96200db8899ff9908f5c889";
constexpr std::string_view kP1cFlashQ8 =
    "d422a65f19ee14e11efa7f037ff8a67ffc4b980fee4fe8fc365c33f348d26337";
constexpr std::string_view kP1cClefBf16 =
    "39375ccf036d4a2a3209b4e26a8d861beba39fe45c29462019859cf42d4b6b7b";
constexpr std::string_view kP1cClefQ4 =
    "cd29582981925f32ce866f4ff51e059208428108106e2f508a7df3387efbc389";
constexpr std::string_view kP1cClefQ8 =
    "aaef6d71e7befb22b64fcbc965e968411a9cdd46d5566908c3304311e7f7966e";
// The requests llama.cpp's record matches upstream's on (by token count),
// for Clef-Flash and Clef alike,
// written from the reference runs (p1-ref4-*), before the native ones.
const std::vector<std::size_t> kGgufCompared{0, 1, 2, 3, 5};
// At most this budget, and within the node's measured one (D-102).
constexpr std::uint64_t kExecutionCap = 64ULL << 30U;

// An exchange that admits, or refuses, and cancels at a swap or once its
// batch runs (the route's real batch path, NodeBackend::DecideBatch).
class DecisionExchange final : public rt::api::Exchange {
 public:
  bool admit = true;
  bool cancel_at_swap = false;
  bool cancel_mid_run = false;
  Admission admitted{};
  std::uint64_t prefill_beat = 0;
  bool swapped = false;
  bool prefilled = false;
  bool cancelled = false;
  int continues = 0;

  bool Admit(const Admission& admission) override {
    admitted = admission;
    return admit;
  }
  bool Next(rt::Phase phase, std::uint64_t size) override {
    if (phase == rt::Phase::kSwap) {
      swapped = true;
      if (cancel_at_swap) cancelled = true;
    }
    if (phase == rt::Phase::kPrefill) {
      prefill_beat = size;
      prefilled = true;
    }
    return !cancelled;
  }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view) override { return true; }
  // After its prefill beat: the first check passes (the batch starts with
  // this member in it), every later one is a cancel.
  bool Continue() override {
    if (cancel_mid_run && prefilled && ++continues > 1) cancelled = true;
    return !cancelled;
  }
};

struct Bounds {
  double probability = 0;  // solo vs the reference truth, any option
  double batched = 0;      // batched vs solo, any option
  // Per case (bounds-v4): a case's own bound for both, where given.
  std::map<std::size_t, double> per_case;
  double ProbabilityOf(std::size_t c) const {
    const auto at = per_case.find(c);
    return at != per_case.end() ? at->second : probability;
  }
  double BatchedOf(std::size_t c) const {
    const auto at = per_case.find(c);
    return at != per_case.end() ? at->second : batched;
  }
};
std::expected<Bounds, std::string> LoadBounds(std::string_view experiment, std::string_view key,
                                              std::string_view file) {
  const auto path = gd::DefaultPaths().experiments / experiment / file;
  std::ifstream in(path);
  if (!in) return std::unexpected("no bounds file " + path.string());
  std::stringstream text;
  text << in.rdbuf();
  const std::string bytes = text.str();
  llmp::base::Sha256 hash;
  hash.Update(std::as_bytes(std::span(bytes)));
  std::printf("bounds %s sha256 %s\n", path.c_str(), llmp::base::ToHex(hash.Finish()).c_str());
  auto doc = json::Parse(bytes);
  if (!doc) return std::unexpected("bounds do not parse");
  const auto entry = doc->root().find(key);
  if (!entry) return std::unexpected("no bounds for " + std::string(key));
  const auto num = [&](std::string_view name) {
    const auto v = entry->find(name);
    return v ? v->float64().value_or(0) : 0.0;
  };
  Bounds out{.probability = num("probability_abs"), .batched = num("batched_abs"), .per_case = {}};
  if (const auto cases = entry->find("per_case_abs"))
    for (std::size_t m = 0; m < cases->size(); ++m)
      out.per_case[static_cast<std::size_t>(std::stoul(std::string(cases->key(m))))] =
          cases->member(m).float64().value_or(0);
  return out;
}

// The store's decision composition over `backbone`.
std::optional<std::string> FindComposition(const fs::path& store, std::string_view backbone) {
  std::error_code error;
  for (const auto& entry : fs::directory_iterator(store, error)) {
    const auto id = entry.path().filename().string();
    if (id.size() != 64) continue;
    auto opened = llmp::artifact::OpenComposition(entry.path(), id);
    if (!opened || (opened->architecture() != llmp::spec::mappings::kClefDecisionArchitecture &&
                    opened->architecture() != llmp::spec::mappings::kClefOmniDecisionArchitecture))
      continue;
    for (const auto& component : opened->components())
      if (component.role == "backbone" && component.artifact == backbone) return id;
  }
  return std::nullopt;
}

struct Case {
  std::string body;  // the request as sent
  std::vector<std::int32_t> ids;
  std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> option_spans;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> question_spans;
  std::vector<std::vector<std::string>> option_ids;
  std::vector<std::vector<double>> truth;  // each question's probabilities
  // Upstream's own answers (the golden's truth mode) where `truth` is
  // llama.cpp's: the reference for a request llama.cpp does not answer.
  std::vector<std::vector<double>> upstream;
  // Slice G4's F32-accumulating truth on the GGUF's own weights (llama.cpp
  // with flash attention off and an F32 K/V cache; the arm's f32/golden),
  // where recorded: the truth a GGUF answer outside its llama.cpp bound is
  // judged against (prereg-verify.json amendment 8).
  std::vector<std::vector<double>> f32;
  // llama.cpp's answers (a GGUF case it references): its response fields.
  std::optional<json::Value> reference{};
  // A record with images (slice P1c): where upstream's media tokens start
  // (its first image's begin token) and each image's grid in patches (h, w).
  std::optional<std::uint32_t> media_offset{};
  std::vector<std::pair<std::uint32_t, std::uint32_t>> grids{};
};

// The images' directory (slice P1c's inputs: P3b-1b's crops to the cell).
fs::path ImageInputs() { return gd::DefaultPaths().experiments / "m35-p3b1-tower" / "inputs"; }

class DecisionServingGpu : public ::testing::Test {
 protected:
  // A request as sent: `request`'s members, its questions in the order of
  // the golden's `questions` (upstream's).
  static std::string Body(json::Value request, json::Value qs) {
    const auto asked = *request.find("questions");
    std::string body = "{";
    bool first = true;
    for (std::size_t m = 0; m < request.size(); ++m) {
      if (request.key(m) == "questions") continue;
      if (!first) body += ',';
      first = false;
      json::AppendQuoted(request.key(m), body);
      body += ':';
      if (request.key(m) == "images") {
        // The golden names its images' files (P1c); sent as Jev's data URLs.
        const auto names = request.member(m);
        body += '[';
        for (std::size_t i = 0; i < names.size(); ++i) {
          std::ifstream in(ImageInputs() / std::string(names.at(i).string()), std::ios::binary);
          const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                                std::istreambuf_iterator<char>());
          if (i > 0) body += ',';
          body += "\"data:image/png;base64," + llmp::runtime::api::Base64Encode(bytes) + '"';
        }
        body += ']';
        continue;
      }
      json::AppendValue(request.member(m), body);
    }
    body += ",\"questions\":{";
    for (std::size_t q = 0; q < qs.size(); ++q) {
      const auto question = qs.at(q).find("question_id")->string();
      if (q > 0) body += ',';
      json::AppendQuoted(question, body);
      body += ':';
      json::AppendValue(*asked.find(question), body);
    }
    return body + "}}";
  }

  // The composition over `backbone`, the requests and their records from
  // the upstream golden, and the truth: the golden's `truth_mode`, or with
  // `gguf` llama.cpp's own answers on that GGUF (its golden experiment).
  void Open(std::string_view backbone, std::string_view golden_dir, std::string_view truth_mode,
            std::string_view gguf = {}, std::vector<std::size_t> compared = {}) {
    const fs::path published = llmp::test_support::V1Store();
    LLMP_SKIP_UNLESS_PUBLISHED(backbone);
    if (!encoder_.empty()) LLMP_SKIP_UNLESS_PUBLISHED(encoder_);
    auto id = FindComposition(published, backbone);
    if (!id)
      GTEST_SKIP() << "model absent: published v1 decision composition over " << backbone
                   << " is not in " << published.string()
                   << ". Import it: llmp import <checkpoint> --store " << published.string()
                   << " --decision-backbone " << backbone;
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "decision-serving-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    scratch_ = name;
    roles_.installed = published;
    roles_.spill = scratch_ / "spill";
    roles_.state = scratch_ / "state";
    for (const auto& path : {roles_.spill, roles_.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    cfg::ModelEntry entry;
    entry.name = "clef";
    entry.composition = *id;
    if (!encoder_.empty()) {
      // Slice P1c: the token stage's vision encoder (the composition's
      // images), its published v1 artifact by name.
      const auto vision = llmp::test_support::V1IdNamed(encoder_);
      ASSERT_TRUE(vision) << "no published v1 " << encoder_ << " in "
                          << llmp::test_support::V1IdsPath();
      entry.encoders = {*vision};
    }
    // Default: no context override (a decision composition's token stage
    // defaults to twice its record's max_length). An explicit `context_`
    // override exercises configured contexts up to the backbone's trained
    // 262,144.
    if (context_) entry.overrides["context"] = *context_;
    config_.models = {entry};
    if (twin_) {
      // A second model over the same composition, to make the first
      // non-resident (the route's swap path).
      auto twin = entry;
      twin.name = "clef-twin";
      config_.models.push_back(twin);
    }
    options_.diagnostic_budget_cap_bytes = execution_cap_;
    // The matched A/B arm (slice J1b): prompts alone where set to 1.
    if (const char* alone = std::getenv("LLMP_DIAGNOSTIC_PROMPTS_ALONE");  // NOLINT
        alone != nullptr) {
      options_.diagnostic_prompts_alone = std::string_view(alone) == "1";
      std::printf("arm: prompts %s\n", *options_.diagnostic_prompts_alone ? "alone" : "joined");
    }
    log_ = std::tmpfile();
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_);
    const auto started = server_->Start(true);
    ASSERT_TRUE(started) << started.error();
    decision_ = dynamic_cast<rt::EngineDecision*>(server_->Find("clef"));
    ASSERT_NE(decision_, nullptr) << "not registered as EngineDecision";
    rt::SwapParts in;
    auto active = server_->Activate(*decision_, in);
    ASSERT_TRUE(active) << active.error();

    if (!fresh_.set.empty()) {
      LoadFresh();
      return;
    }
    auto doc = gd::LoadJson(golden_dir, "clef_decision_golden.json");
    ASSERT_TRUE(doc) << doc.error();
    const auto cases = doc->root().find("cases");
    ASSERT_TRUE(cases);
    for (std::size_t c = 0; c < cases->size(); ++c) {
      const auto jc = cases->at(c);
      Case k;
      // The golden JSON is written with sorted keys; the request as sent
      // lists its questions in upstream's order (the golden's questions'),
      // the only order the record depends on (state and criteria are
      // rendered sorted, choice options by key).
      k.body = Body(*jc.find("request"), *jc.find("questions"));
      if (const auto offset = jc.find("media_offset")) {
        k.media_offset = static_cast<std::uint32_t>(offset->int64().value());
        const auto grids = *jc.find("image_grid_thw");
        for (std::size_t g = 0; g < grids.size(); ++g)
          k.grids.push_back({static_cast<std::uint32_t>(grids.at(g).at(1).int64().value()),
                             static_cast<std::uint32_t>(grids.at(g).at(2).int64().value())});
      }
      const auto ids = *jc.find("input_ids");
      for (std::size_t i = 0; i < ids.size(); ++i)
        k.ids.push_back(static_cast<std::int32_t>(ids.at(i).int64().value()));
      const auto qs = *jc.find("questions");
      for (std::size_t q = 0; q < qs.size(); ++q) {
        const auto jq = qs.at(q);
        const auto span = [](json::Value v) {
          return std::pair{static_cast<std::uint32_t>(v.at(0).int64().value()),
                           static_cast<std::uint32_t>(v.at(1).int64().value())};
        };
        k.question_spans.push_back(span(*jq.find("question_span")));
        auto& spans = k.option_spans.emplace_back();
        const auto os = *jq.find("option_spans");
        for (std::size_t o = 0; o < os.size(); ++o) spans.push_back(span(os.at(o)));
        auto& oids = k.option_ids.emplace_back();
        const auto jo = *jq.find("option_ids");
        for (std::size_t o = 0; o < jo.size(); ++o) oids.emplace_back(jo.at(o).string());
        auto& truth = k.truth.emplace_back();
        const auto p = *jq.find("probabilities_" + std::string(truth_mode));
        for (std::size_t o = 0; o < p.size(); ++o) truth.push_back(p.at(o).float64().value());
      }
      cases_.push_back(std::move(k));
    }
    if (!gguf.empty()) {
      // llama.cpp's answers to the same upstream records (its requests:
      // gguf_requests in clef_gguf_golden.py), each compared only where its
      // record has upstream's token count (the only identity llama.cpp's
      // response states); `compared` is the set that must be.
      ll_ = gd::LoadJson(gguf, "clef_gguf_golden.json");
      ASSERT_TRUE(ll_) << ll_.error();
      const auto answered = *ll_->root().find("fa_on")->find("cases");
      ASSERT_EQ(answered.size(), cases_.size());
      const auto upstream = *doc->root().find("cases");
      std::vector<std::size_t> matched;
      for (std::size_t c = 0; c < cases_.size(); ++c) {
        auto& k = cases_[c];
        k.upstream = std::move(k.truth);
        k.truth.clear();
        const auto row = answered.at(c);
        k.body = Body(*row.find("request"), *upstream.at(c).find("questions"));
        const auto used = row.find("response")->find("usage")->find("input_tokens");
        if (static_cast<std::size_t>(used->int64().value_or(0)) != k.ids.size()) {
          std::printf("case %zu: llama.cpp's record has %lld tokens, upstream's %zu\n", c,
                      static_cast<long long>(used->int64().value_or(0)), k.ids.size());
          continue;
        }
        matched.push_back(c);
        const auto probs = *row.find("probabilities");
        for (std::size_t q = 0; q < probs.size(); ++q) {
          auto& t = k.truth.emplace_back();
          for (std::size_t o = 0; o < probs.at(q).size(); ++o)
            t.push_back(probs.at(q).at(o).float64().value());
        }
        k.reference = *row.find("response")->find("answers");
      }
      EXPECT_EQ(matched, compared) << "the cases llama.cpp references";
      // An arm with an f32/ golden must load it: a missing or broken truth
      // fails rather than falling back to a looser rule.
      // The text arms keep it in their own f32/ golden; an image arm (already
      // experiment/arm) in the sibling arm `<arm>-f32` (a golden name nests
      // one level).
      const std::string f32_arm = std::string(gguf) + (gguf.contains('/') ? "-f32" : "/f32");
      if (fs::exists(gd::DefaultPaths().experiments / f32_arm)) {
        auto f32 = gd::LoadJson(f32_arm, "f32-truth.json");
        ASSERT_TRUE(f32) << f32.error();
        const auto probabilities = *f32->root().find("probabilities");
        for (const std::size_t c : matched) {
          const auto rows = probabilities.find(std::to_string(c));
          ASSERT_TRUE(rows) << "the F32 truth lacks case " << c;
          ASSERT_EQ(rows->size(), cases_[c].truth.size()) << "case " << c << " questions";
          for (std::size_t q = 0; q < rows->size(); ++q) {
            ASSERT_EQ(rows->at(q).size(), cases_[c].truth[q].size()) << c << "/" << q;
            auto& t = cases_[c].f32.emplace_back();
            for (std::size_t o = 0; o < rows->at(q).size(); ++o)
              t.push_back(rows->at(q).at(o).float64().value());
          }
        }
        std::printf("the F32 truth (f32-truth.json) answers %zu cases\n", matched.size());
      }
    }
    for (const auto& k : cases_) {
      auto parsed = rt::api::ParseSystemOneRequest(k.body);
      ASSERT_TRUE(parsed) << parsed.error().message;
      requests_.push_back(std::move(*parsed));
    }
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
    if (log_ != nullptr) (void)std::fclose(log_);
    if (!scratch_.empty()) fs::remove_all(scratch_);
  }
  // Live (non-discarded) state bytes: cleared slots keep zeroed backing in
  // kept_state() as discarded, unheld, priority-0 reclaimable cache, never as
  // live conversation state.
  std::uint64_t Live() {
    auto& node = server_->node();
    const auto state = decision_->state();
    const auto kept = decision_->kept_state();
    std::uint64_t live_bytes = 0;
    const auto checked = node.Call(
        [&]() -> llmp::engine::Status {
          const auto total =
              node.catalog()
                  .OccupancyOf(node.domain())
                  .by_class[static_cast<std::size_t>(llmp::catalog::MemoryClass::kLiveState)]
                  .value();
          std::uint64_t verified_kept = 0;
          std::vector<llmp::catalog::ExtentId> seen;
          seen.reserve(kept.size());
          for (const auto id : kept) {
            if (std::ranges::find(seen, id) != seen.end()) continue;
            seen.push_back(id);
            const auto view = node.catalog().Describe(id);
            if (view && view->state == llmp::catalog::ExtentState::kResident && view->discarded &&
                view->leases == 0 && view->registrations == 0) {
              verified_kept += view->descriptor.size.value();
            }
          }
          live_bytes = total > verified_kept ? total - verified_kept : 0;
          return {};
        },
        "checking live decision state");
    EXPECT_TRUE(checked) << (checked ? "" : checked.error());
    EXPECT_TRUE(state.empty()) << "decision request left live state extents";
    return live_bytes;
  }
  std::expected<std::vector<rt::api::SystemOneResult>, std::string> Decide(
      std::span<const std::size_t> which, const std::function<bool()>& go_on = {}) {
    std::vector<const rt::api::SystemOneRequest*> batch;
    for (const auto c : which) batch.push_back(&requests_[c]);
    auto out = decision_->Decide(batch, go_on);
    if (!out) return std::unexpected(out.error().message);
    return std::move(*out);
  }
  // The largest probability difference between two answers' options.
  static double Worst(const rt::api::SystemOneResult& a, const rt::api::SystemOneResult& b) {
    double worst = 0;
    for (std::size_t q = 0; q < a.answers.size(); ++q)
      for (std::size_t o = 0; o < a.answers[q].probabilities.size(); ++o) {
        const double d = std::abs(a.answers[q].probabilities[o] - b.answers[q].probabilities[o]);
        if (!std::isfinite(d)) return std::nan("");
        worst = std::max(worst, d);
      }
    return worst;
  }

  // The largest difference of an answer's options from a reference's
  // probabilities (one row a question).
  static double WorstOf(const rt::api::SystemOneResult& a,
                        const std::vector<std::vector<double>>& truth) {
    double worst = 0;
    for (std::size_t q = 0; q < a.answers.size() && q < truth.size(); ++q)
      for (std::size_t o = 0; o < a.answers[q].probabilities.size() && o < truth[q].size(); ++o) {
        const double d = std::abs(a.answers[q].probabilities[o] - truth[q][o]);
        if (!std::isfinite(d)) return std::nan("");
        worst = std::max(worst, d);
      }
    return worst;
  }

  // The largest option difference between two references' answers.
  static double WorstBetween(const std::vector<std::vector<double>>& a,
                             const std::vector<std::vector<double>>& b) {
    double worst = 0;
    for (std::size_t q = 0; q < a.size() && q < b.size(); ++q)
      for (std::size_t o = 0; o < a[q].size() && o < b[q].size(); ++o) {
        const double d = std::abs(a[q][o] - b[q][o]);
        if (!std::isfinite(d)) return std::nan("");
        worst = std::max(worst, d);
      }
    return worst;
  }
  // Slice DSF-3 (RE-090): one cell's answers in full, for the implementation-spread
  // bounds (tools/reference/clef_spread_bounds.py reads these lines from a job's log):
  // `arm` names the native implementation arm (LLMP_DSF3_ARM; the default tile when
  // unset), `cell` the composition.
  void PrintCell(std::string_view set, std::string_view cell, std::size_t c,
                 const rt::api::SystemOneResult& got) const {
    const char* arm = std::getenv("LLMP_DSF3_ARM");  // NOLINT(concurrency-mt-unsafe)
    std::printf("DSF3-CELL set=%s arm=%s cell=%s case=%zu dT=%.9g p=", std::string(set).c_str(),
                arm != nullptr ? arm : "default", std::string(cell).c_str(), c,
                WorstOf(got, cases_[c].f32));
    for (const auto& answer : got.answers) {
      for (const double p : answer.probabilities) std::printf("%.17g,", p);
      std::printf(";");
    }
    std::printf("\n");
  }
  static std::string CellName(std::span<const std::size_t> batch) {
    std::string name = batch.size() == 1 ? "solo" : "batch";
    if (batch.size() > 1) {
      name += '{';
      for (std::size_t i = 0; i < batch.size(); ++i)
        name += (i > 0 ? "," : "") + std::to_string(batch[i]);
      name += '}';
    }
    return name;
  }

  // The owner's rule (2026-11-13, AGENTS.md rule 11): an answer outside the
  // reference's bound still passes when it is at least as close to the truth
  // arm (upstream's own answers, where the reference is another engine) as
  // the reference is. Prints which way a case passed.
  bool PassesQuality(std::size_t c, const rt::api::SystemOneResult& got, double bound,
                     std::string_view what) {
    const double d = WorstOf(got, cases_[c].truth);
    if (d <= bound) return true;
    if (!cases_[c].f32.empty()) {
      // Slice DSF-2 (RE-090; the text path's rule, slice G4's prereg-verify.json
      // amendment 8): an answer outside its llama.cpp bound is judged against
      // the F32-accumulating truth on the same weights (llama.cpp, flash
      // attention off, an F32 K/V cache), within the per-case bound written
      // from the native path's implementation spread (slice DSF-3, owner
      // ruling 2026-11-21: bounds-f32.json, the distance from the truth plus
      // the spread of the old 64 x 64 tile's and GGML's kernels, m35-dsf3-fresh/
      // prereg.json). llama.cpp's distance is the diagnostic printed here.
      const auto f32_bounds = LoadBounds(f32_experiment_, f32_key_, "bounds-f32.json");
      if (!f32_bounds) {
        ADD_FAILURE() << f32_bounds.error();
        return false;
      }
      const double mine = WorstOf(got, cases_[c].f32);
      std::printf(
          "%s case %zu: outside llama.cpp's bound (%.6g > %.6g); against the F32 truth %.6g "
          "(bound %.6g): %s\n",
          std::string(what).c_str(), c, d, bound, mine, f32_bounds->ProbabilityOf(c),
          mine <= f32_bounds->ProbabilityOf(c) ? "within, passes" : "outside, fails");
      return mine <= f32_bounds->ProbabilityOf(c);
    }
    if (cases_[c].upstream.empty()) return false;
    if (upstream_is_reference_) {
      // The truth is the better-founded run (P1c's float32-tower truth);
      // `upstream` is the reference it replaced (upstream's BF16 tower).
      const double theirs = WorstBetween(cases_[c].truth, cases_[c].upstream);
      std::printf(
          "%s case %zu: outside the truth's bound (%.6g > %.6g); the replaced reference's "
          "distance from the truth %.6g: %s\n",
          std::string(what).c_str(), c, d, bound, theirs,
          d <= theirs ? "closer, passes" : "farther, fails");
      return d <= theirs;
    }
    const double mine = WorstOf(got, cases_[c].upstream);
    const double theirs = WorstBetween(cases_[c].truth, cases_[c].upstream);
    std::printf(
        "%s case %zu: outside the reference's bound (%.6g > %.6g); against upstream's truth "
        "native %.6g, reference %.6g: %s\n",
        std::string(what).c_str(), c, d, bound, mine, theirs,
        mine <= theirs ? "closer, passes" : "farther, fails");
    return mine <= theirs;
  }

  // Another upstream golden's `mode` answers as the reference a better
  // truth replaced (PassesQuality's closer-to-truth arm).
  void LoadReplaced(std::string_view golden_dir, std::string_view mode) {
    auto doc = gd::LoadJson(golden_dir, "clef_decision_golden.json");
    ASSERT_TRUE(doc) << doc.error();
    const auto cases = *doc->root().find("cases");
    ASSERT_EQ(cases.size(), cases_.size());
    for (std::size_t c = 0; c < cases_.size(); ++c) {
      const auto ids = *cases.at(c).find("input_ids");
      ASSERT_EQ(ids.size(), cases_[c].ids.size()) << "case " << c;
      for (std::size_t i = 0; i < ids.size(); ++i)
        ASSERT_EQ(ids.at(i).int64().value(), cases_[c].ids[i]) << "case " << c << " token " << i;
      const auto qs = *cases.at(c).find("questions");
      cases_[c].upstream.clear();
      for (std::size_t q = 0; q < qs.size(); ++q) {
        auto& row = cases_[c].upstream.emplace_back();
        const auto p = *qs.at(q).find("probabilities_" + std::string(mode));
        for (std::size_t o = 0; o < p.size(); ++o) row.push_back(p.at(o).float64().value());
      }
    }
    upstream_is_reference_ = true;
  }

  // `requests[i]` decided from `prepared[i]` (a record the test altered).
  std::expected<std::vector<rt::api::SystemOneResult>, std::string> DecidePrepared(
      std::span<const std::size_t> which, std::span<const rt::EngineDecision::Prepared> prepared) {
    std::vector<const rt::api::SystemOneRequest*> batch;
    std::vector<const rt::EngineDecision::Prepared*> views;
    for (std::size_t i = 0; i < which.size(); ++i) {
      batch.push_back(&requests_[which[i]]);
      views.push_back(&prepared[i]);
    }
    auto out = decision_->Decide(batch, views);
    if (!out) return std::unexpected(out.error().message);
    return std::move(*out);
  }
  static bool BitEqual(const rt::api::SystemOneResult& a, const rt::api::SystemOneResult& b) {
    if (a.answers.size() != b.answers.size()) return false;
    for (std::size_t q = 0; q < a.answers.size(); ++q)
      if (a.answers[q].probabilities != b.answers[q].probabilities) return false;
    return true;
  }

  // `accepted`: a case's accepted quality bound (owner or orchestrator) against the
  // reference in a batch, in place of the one it meets alone (slice J1c's
  // recorded exceptions, docs/experiments/m35-j1c-qwen35-joined-adopt).
  void RunAll(std::string_view experiment, std::string_view bounds_key,
              std::string_view bounds_file = "bounds.json",
              const std::map<std::size_t, double>& accepted = {}) {
    auto bounds = LoadBounds(experiment, bounds_key, bounds_file);
    ASSERT_TRUE(bounds) << bounds.error();
    ASSERT_GT(bounds->probability, 0);
    ASSERT_GT(bounds->batched, 0);
    // The record: upstream's encode_record exactly.
    const auto* form = llmp::spec::DecisionTemplateOf(decision_->architecture());
    ASSERT_NE(form, nullptr);
    for (std::size_t c = 0; c < cases_.size(); ++c) {
      auto record =
          rt::EncodeDecisionRecord(decision_->token()->tokenizer(), *form, requests_[c], 1U << 20U);
      ASSERT_TRUE(record) << record.error().message;
      EXPECT_EQ(record->tokens, cases_[c].ids) << "case " << c;
      records_.push_back(*record);
      ASSERT_EQ(record->spans.size(), cases_[c].question_spans.size());
      for (std::size_t q = 0; q < record->spans.size(); ++q) {
        EXPECT_EQ(record->spans[q].span, cases_[c].question_spans[q]) << c << "/" << q;
        EXPECT_EQ(record->spans[q].options, cases_[c].option_spans[q]) << c << "/" << q;
        EXPECT_EQ(record->option_ids[q], cases_[c].option_ids[q]) << c << "/" << q;
      }
    }
    // Solo against the reference, live state unchanged after each.
    std::vector<rt::api::SystemOneResult> solo;
    double worst = 0;
    std::vector<double> seconds;
    for (std::size_t c = 0; c < cases_.size(); ++c) {
      const auto live = Live();
      const std::array one{c};
      (void)Decide(one);  // warm: the geometry and its plans
      // The median of five timed runs (the last one's answers checked).
      std::vector<double> timed;
      std::expected<std::vector<rt::api::SystemOneResult>, std::string> out =
          std::unexpected("not run");
      for (int r = 0; r < 5; ++r) {
        const auto start = std::chrono::steady_clock::now();
        out = Decide(one);
        timed.push_back(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        ASSERT_TRUE(out) << out.error();
      }
      std::ranges::sort(timed);
      seconds.push_back(timed[timed.size() / 2]);
      ASSERT_TRUE(out) << out.error();
      EXPECT_EQ(Live(), live) << "case " << c << " left live state";
      for (std::size_t i = 0; i < decision_->batch_capacity(); ++i) {
        auto branch = decision_->token()->branch(i);
        if (branch) EXPECT_TRUE((*branch)->history().empty());
      }
      // The typed port: exactly the geometry's rows of the tap's width.
      const auto& geometry = decision_->head_geometry();
      ASSERT_EQ(geometry.size(), 1U);
      auto port = decision_->external_port(0);
      ASSERT_TRUE(port) << port.error();
      EXPECT_EQ(port->bytes, std::uint64_t{geometry[0].rows} *
                                 decision_->stages().edges.front().width * sizeof(float));
      const auto& answers = out->front().answers;
      if (cases_[c].truth.empty()) {
        std::printf("case %zu: the reference answers no such request\n", c);
        solo.push_back(std::move(out->front()));
        continue;
      }
      ASSERT_EQ(answers.size(), cases_[c].truth.size());
      double case_worst = 0;
      for (std::size_t q = 0; q < answers.size(); ++q) {
        ASSERT_EQ(answers[q].probabilities.size(), cases_[c].truth[q].size());
        for (std::size_t o = 0; o < answers[q].probabilities.size(); ++o) {
          const double d = std::abs(answers[q].probabilities[o] - cases_[c].truth[q][o]);
          worst = std::max(worst, d);
          case_worst = std::max(case_worst, d);
          EXPECT_LE(d, bounds->ProbabilityOf(c)) << "case " << c << " q" << q << " o" << o;
        }
        // The answer's fields follow its probabilities as the reference's
        // do: the argmax choice wherever the reference's top two options
        // are more than twice the bound apart.
        auto truth = cases_[c].truth[q];
        std::ranges::sort(truth, std::greater<>());
        if (answers[q].choice_answer && truth.size() > 1 &&
            truth[0] - truth[1] > 2 * bounds->ProbabilityOf(c)) {
          const auto best =
              std::ranges::max_element(cases_[c].truth[q]) - cases_[c].truth[q].begin();
          EXPECT_EQ(*answers[q].choice_answer,
                    records_[c].option_ids[q][static_cast<std::size_t>(best)]);
        }
      }
      // llama.cpp's response fields from its own probabilities, by the
      // runtime's formulas (TypeSafe's confidence): equal to its report.
      if (cases_[c].reference) {
        std::vector<double> logits;
        for (const auto& t : cases_[c].truth)
          for (const double p : t) logits.push_back(std::log(std::max(p, 1e-300)));
        const auto mine = rt::DecisionAnswers(requests_[c], records_[c], logits);
        for (std::size_t q = 0; q < mine.answers.size(); ++q) {
          const auto& a = mine.answers[q];
          const auto ref = *cases_[c].reference->find(a.question_id);
          const auto num = [&](std::string_view key) { return ref.find(key)->float64().value(); };
          switch (a.type) {
            case rt::api::SystemOneQuestionType::kNoul:
              EXPECT_NEAR(*a.noul_probability, num("noul"), 1e-6) << c << "/" << q;
              break;
            case rt::api::SystemOneQuestionType::kChoice:
              EXPECT_EQ(*a.choice_answer, ref.find("choice")->string()) << c << "/" << q;
              EXPECT_NEAR(a.confidence, num("confidence"), 1e-6) << c << "/" << q;
              break;
            case rt::api::SystemOneQuestionType::kScore:
              EXPECT_NEAR(*a.score_value, num("score"), 1e-6) << c << "/" << q;
              EXPECT_NEAR(a.confidence, num("confidence"), 1e-6) << c << "/" << q;
              break;
          }
        }
      }
      std::printf("case %zu: worst |p - truth| %.6g (bound %.6g)\n", c, case_worst,
                  bounds->ProbabilityOf(c));
      if (!cases_[c].upstream.empty() && !cases_[c].truth.empty())
        std::printf("case %zu solo: |p - upstream| %.6g, llama.cpp's %.6g\n", c,
                    WorstOf(out->front(), cases_[c].upstream),
                    WorstBetween(cases_[c].truth, cases_[c].upstream));
      if (!cases_[c].f32.empty()) {
        std::printf("case %zu solo: |p - f32 truth| %.6g\n", c,
                    WorstOf(out->front(), cases_[c].f32));
        PrintCell(experiment, "solo", c, out->front());
      }
      solo.push_back(std::move(out->front()));
    }
    std::printf("solo worst |p - truth| %.6g (bound %.6g)\n", worst, bounds->probability);
    for (std::size_t c = 0; c < seconds.size(); ++c)
      std::printf("case %zu: %zu tokens, %.4f s native (median of 5)\n", c, cases_[c].ids.size(),
                  seconds[c]);

    // Ragged batches, each twice in different orders, and every request
    // beside a peer: each member within its own quality bound against the
    // reference truth (the bound
    // it meets alone; J1b's prereg-j1b.json). A request the reference does
    // not answer (llama.cpp's record differs): no farther from upstream's
    // answer than alone, by at most the pooled bound.
    const std::vector<std::vector<std::size_t>> batches{
        {0, 1}, {1, 0}, {1, 2, 3, 4}, {4, 3, 2, 1}, {2, 4, 1, 3}, {0, 4}, {0, 5}, {5, 1, 2, 3}};
    double batch_worst = 0;
    std::vector<double> case_batched(cases_.size(), 0.0), case_quality(cases_.size(), 0.0);
    std::map<std::vector<std::size_t>, std::vector<rt::api::SystemOneResult>> first_runs;
    std::map<std::vector<std::size_t>, std::vector<llmp::components::DecisionGeometry>> first_heads;
    for (const auto& batch : batches) {
      if (batch.size() > decision_->batch_capacity()) continue;
      auto out = Decide(batch);
      ASSERT_TRUE(out) << out.error();
      for (std::size_t i = 0; i < batch.size(); ++i) {
        const std::size_t c = batch[i];
        const double d = Worst((*out)[i], solo[c]);
        batch_worst = std::max(batch_worst, d);
        case_batched[c] = std::max(case_batched[c], d);
        // |batched - solo| is agreement with this engine's own solo answer,
        // printed below, not gated (AGENTS.md rule 11; prereg-j1b.json's
        // joined_vs_solo): a joined step's rows change a product's numerics.
        // Quality against the reference is the gate.
        if (!cases_[c].truth.empty()) {
          const double q = WorstOf((*out)[i], cases_[c].truth);
          case_quality[c] = std::max(case_quality[c], q);
          const auto exception = accepted.find(c);
          const double bound =
              exception != accepted.end() ? exception->second : bounds->ProbabilityOf(c);
          if (!cases_[c].upstream.empty())
            std::printf("case %zu in a batch of %zu: |p - upstream| %.6g, llama.cpp's %.6g\n", c,
                        batch.size(), WorstOf((*out)[i], cases_[c].upstream),
                        WorstBetween(cases_[c].truth, cases_[c].upstream));
          if (!cases_[c].f32.empty()) {
            std::printf("case %zu in a batch of %zu: |p - f32 truth| %.6g\n", c, batch.size(),
                        WorstOf((*out)[i], cases_[c].f32));
            PrintCell(experiment, CellName(batch), c, (*out)[i]);
          }
          if (q > bound && !cases_[c].f32.empty()) {
            // Closer to truth passes (AGENTS.md rule 11; slice G4,
            // prereg-verify.json amendment 8, made after the run): an answer
            // outside its bound against llama.cpp (whose flash attention
            // accumulates P.V in F16) is judged against the F32-accumulating
            // truth on the same weights, within the per-case bound of the
            // native path's implementation spread (slice DSF-3, owner ruling
            // 2026-11-21; bounds-f32.json, m35-dsf3-fresh/prereg.json).
            const auto f32_bounds = LoadBounds(experiment, "clef-gguf-f32", "bounds-f32.json");
            ASSERT_TRUE(f32_bounds) << f32_bounds.error();
            EXPECT_LE(WorstOf((*out)[i], cases_[c].f32), f32_bounds->ProbabilityOf(c))
                << "case " << c << " in a batch of " << batch.size() << " against the F32 truth";
          } else if (q > bound && !cases_[c].upstream.empty()) {
            // Closer to truth passes (AGENTS.md rule 11; slice G4, an
            // amendment made after the run, docs/experiments/
            // m35-g4-fa-accumulation section 11): llama.cpp accumulates
            // attention's P.V in F16, so where an answer leaves its bound
            // against llama.cpp it is judged against upstream's BF16
            // decision of the same record, and passes when it is no
            // farther from that truth than llama.cpp's own answer.
            const double native_up = WorstOf((*out)[i], cases_[c].upstream);
            const double reference_up = WorstBetween(cases_[c].truth, cases_[c].upstream);
            std::printf(
                "case %zu in a batch of %zu: |p - llama.cpp| %.6g above its bound %.6g; against "
                "upstream: native %.6g, llama.cpp %.6g (closer to truth passes)\n",
                c, batch.size(), q, bound, native_up, reference_up);
            EXPECT_LE(native_up, reference_up) << "case " << c << " in a batch of " << batch.size()
                                               << ": farther from upstream than llama.cpp";
          } else {
            EXPECT_LE(q, bound) << "case " << c << " in a batch of " << batch.size()
                                << " against the reference";
          }
        } else if (!cases_[c].upstream.empty()) {
          const double alone = WorstOf(solo[c], cases_[c].upstream);
          const double q = WorstOf((*out)[i], cases_[c].upstream);
          case_quality[c] = std::max(case_quality[c], q);
          EXPECT_LE(q, alone + bounds->probability)
              << "case " << c << " in a batch of " << batch.size() << " against upstream";
        } else {
          ADD_FAILURE() << "case " << c << " has no reference";
        }
      }
      first_runs.emplace(batch, std::move(*out));
      first_heads.emplace(batch, decision_->head_geometry());
    }
    for (std::size_t c = 0; c < cases_.size(); ++c) {
      if (!cases_[c].truth.empty() && accepted.contains(c))
        std::printf(
            "case %zu: batched worst |p - truth| %.6g (accepted exception %.6g; alone bound "
            "%.6g); |p - solo| %.6g\n",
            c, case_quality[c], accepted.at(c), bounds->ProbabilityOf(c), case_batched[c]);
      else if (!cases_[c].truth.empty())
        std::printf("case %zu: batched worst |p - truth| %.6g (bound %.6g); |p - solo| %.6g\n", c,
                    case_quality[c], bounds->ProbabilityOf(c), case_batched[c]);
      else
        std::printf(
            "case %zu: batched worst |p - upstream| %.6g (alone %.6g, bound %.6g); |p - solo| "
            "%.6g\n",
            c, case_quality[c], WorstOf(solo[c], cases_[c].upstream),
            WorstOf(solo[c], cases_[c].upstream) + bounds->probability, case_batched[c]);
    }
    std::printf("batched worst |p - solo| %.6g\n", batch_worst);

    // Reproducible: each composition again (after the others ran, in
    // another order) is bit-equal where its head geometry is the first
    // run's; and twice in a row (the same geometry) always.
    for (const auto& [batch, first] : first_runs) {
      auto again = Decide(batch);
      ASSERT_TRUE(again) << again.error();
      const bool same_head = decision_->head_geometry() == first_heads.at(batch);
      auto twice = Decide(batch);
      ASSERT_TRUE(twice) << twice.error();
      for (std::size_t i = 0; i < batch.size(); ++i) {
        const double d = Worst((*again)[i], first[i]);
        std::printf("composition %s case %zu: rerun head geometry %s, |p - first| %.6g\n",
                    testing::PrintToString(batch).c_str(), batch[i], same_head ? "same" : "other",
                    d);
        if (same_head)
          EXPECT_TRUE(BitEqual((*again)[i], first[i]))
              << "case " << batch[i] << " not reproducible in its composition";
        EXPECT_TRUE(BitEqual((*twice)[i], (*again)[i]))
            << "case " << batch[i] << " not reproducible twice in a row";
      }
    }

    // Whether batching gains (measured, not asserted): cases 0-3 alone in
    // turn, as one batch of 4, as the HTTP route's {1,3} (the first
    // dispatched before the rest queue), and one record of about their
    // total length (case 4) for the prefill rate. Each the best of 3.
    if (decision_->batch_capacity() >= 4) {
      const auto best = [&](auto&& run) {
        double fastest = 1e30;
        for (int r = 0; r < 3; ++r) {
          const auto start = std::chrono::steady_clock::now();
          run();
          fastest = std::min(
              fastest,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
        return fastest;
      };
      const std::array four{std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3}};
      const std::array three{std::size_t{1}, std::size_t{2}, std::size_t{3}};
      const std::array long_one{std::size_t{4}};
      std::size_t tokens = 0;
      for (const auto c : four) tokens += cases_[c].ids.size();
      const double serial = best([&] {
        for (const auto c : four) EXPECT_TRUE(Decide(std::array{c}));
      });
      const double batch = best([&] { EXPECT_TRUE(Decide(four)); });
      const double split = best([&] {
        EXPECT_TRUE(Decide(std::array{std::size_t{0}}));
        EXPECT_TRUE(Decide(three));
      });
      const double one = best([&] { EXPECT_TRUE(Decide(long_one)); });
      std::printf(
          "batching: cases 0-3 (%zu tokens) alone in turn %.4f s (%.0f tok/s), one batch of 4 "
          "%.4f s (%.0f tok/s), 1 then 3 %.4f s; case 4 alone (%zu tokens) %.4f s (%.0f tok/s)\n",
          tokens, serial, static_cast<double>(tokens) / serial, batch,
          static_cast<double>(tokens) / batch, split, cases_[4].ids.size(), one,
          static_cast<double>(cases_[4].ids.size()) / one);
    }

    // Case 0 at position 0 of one geometry beside peers of two other
    // lengths: within its quality bound against the reference beside each
    // (slice J1c). Not bit-equal: a joined prompt step's rows are its
    // owners' together, and a product's numerics follow the step's rows
    // (J1b). Cross-owner state is the exact check below (same lengths,
    // other content).
    {
      const std::array first{std::size_t{0}, std::size_t{4}};
      const std::array second{std::size_t{0}, std::size_t{5}};
      auto a = Decide(first);
      const auto geometry = decision_->head_geometry();
      auto b = Decide(second);  // the geometry holds case 5: the same graphs
      EXPECT_EQ(decision_->head_geometry(), geometry);
      ASSERT_TRUE(a && b);
      ASSERT_FALSE(cases_[0].truth.empty());
      const double qa = WorstOf((*a)[0], cases_[0].truth), qb = WorstOf((*b)[0], cases_[0].truth);
      const auto exception = accepted.find(0);
      const double bound0 =
          exception != accepted.end() ? exception->second : bounds->ProbabilityOf(0);
      EXPECT_LE(qa, bound0) << "case 0 beside case 4 against the reference";
      EXPECT_LE(qb, bound0) << "case 0 beside case 5 against the reference";
      std::printf(
          "peer lengths: case 0 beside 4 |p - truth| %.6g, beside 5 %.6g (bound %.6g); "
          "|beside 4 - beside 5| %.6g\n",
          qa, qb, bound0, Worst((*a)[0], (*b)[0]));
    }
    // And case 0 at position 0 beside case 4, and beside case
    // 4's record with other content at the same length and spans (tokens
    // before its first span swapped pairwise): case 0's answers bit-equal,
    // the altered peer's own answers not. Either way round (the altered
    // peer first) as well.
    {
      auto p0 = decision_->Prepare(requests_[0]);
      auto p4 = decision_->Prepare(requests_[4]);
      ASSERT_TRUE(p0 && p4);
      rt::EngineDecision::Prepared altered = *p4;
      auto& tokens = altered.record.tokens;
      std::uint32_t first_span = static_cast<std::uint32_t>(tokens.size());
      for (const auto& q : altered.record.spans) {
        first_span = std::min(first_span, q.span.first);
        for (const auto& o : q.options) first_span = std::min(first_span, o.first);
      }
      std::size_t swapped = 0;
      for (std::size_t i = 16; i + 1 < first_span; i += 2) {
        if (tokens[i] == tokens[i + 1]) continue;
        std::swap(tokens[i], tokens[i + 1]);
        ++swapped;
      }
      std::printf("contamination peer: case 4, %zu token pairs swapped before position %u\n",
                  swapped, first_span);
      ASSERT_GT(swapped, 16U);
      ASSERT_EQ(altered.need, p4->need);
      const std::array pair{std::size_t{0}, std::size_t{4}};
      const std::array reversed{std::size_t{4}, std::size_t{0}};
      const std::array plain{*p0, *p4};
      const std::array other{*p0, altered};
      auto a = DecidePrepared(pair, plain);
      const auto geometry = decision_->head_geometry();
      auto b = DecidePrepared(pair, other);
      EXPECT_EQ(decision_->head_geometry(), geometry);
      auto again = DecidePrepared(pair, plain);
      ASSERT_TRUE(a && b && again);
      EXPECT_TRUE(BitEqual((*a)[0], (*b)[0])) << "case 0 depends on its peer's content";
      EXPECT_TRUE(BitEqual((*a)[0], (*again)[0])) << "case 0 not reproducible";
      EXPECT_TRUE(BitEqual((*a)[1], (*again)[1])) << "case 4 not reproducible";
      EXPECT_FALSE(BitEqual((*a)[1], (*b)[1])) << "the altered peer's answers did not change";
      std::printf("contamination: altered peer moved its own answers by %.6g\n",
                  Worst((*a)[1], (*b)[1]));
      const std::array plain_r{*p4, *p0};
      const std::array other_r{altered, *p0};
      auto c = DecidePrepared(reversed, plain_r);
      auto d = DecidePrepared(reversed, other_r);
      ASSERT_TRUE(c && d);
      EXPECT_TRUE(BitEqual((*c)[1], (*d)[1])) << "case 0 (second) depends on its peer's content";
    }

    // Cancelled between units: nothing answers, then the next is exact.
    int calls = 0;
    const std::array cancelled{std::size_t{4}};
    auto stopped = Decide(cancelled, [&calls] { return ++calls < 2; });
    EXPECT_FALSE(stopped);
    auto after = Decide(cancelled);
    ASSERT_TRUE(after) << after.error();
    EXPECT_LE(Worst(after->front(), solo[4]), bounds->BatchedOf(4));
  }

  // Slice P1c: the records with images. Each record equals upstream's
  // encode_record (its image rows after the STATE line, each image's rows
  // and grid its processor's; the native placeholder at those rows is the
  // begin token, upstream's the image pad); each request alone, then all of
  // them in one batch and reversed, within the bound against the
  // reference; the record without its image (the last case, the first
  // one's text alone) outside the bound against the first case's truth on
  // some option (the registered control: the image's rows matter). No
  // state outlives a request; solo timing printed.
  void RunImages(std::string_view experiment, std::string_view bounds_key,
                 std::string_view bounds_file) {
    f32_experiment_ = std::string(experiment);
    f32_key_ = std::string(bounds_key);
    auto bounds = LoadBounds(experiment, bounds_key, bounds_file);
    ASSERT_TRUE(bounds) << bounds.error();
    ASSERT_GT(bounds->probability, 0);
    const auto* form = llmp::spec::DecisionTemplateOf(decision_->architecture());
    ASSERT_NE(form, nullptr);
    std::int32_t image_pad = -1;
    {
      std::vector<std::int32_t> pad;
      ASSERT_TRUE(decision_->token()->tokenizer().Encode(
          "<|image_pad|>",
          {.special = llmp::tokenizer::SpecialTokens::kParse, .max_bytes = 64, .max_tokens = 64},
          pad));
      ASSERT_EQ(pad.size(), 1U);
      image_pad = pad.front();
    }
    for (std::size_t c = 0; c < cases_.size(); ++c) {
      auto prepared = decision_->Prepare(requests_[c]);
      ASSERT_TRUE(prepared) << "case " << c << ": " << prepared.error().message;
      auto tokens = prepared->record.tokens;
      ASSERT_EQ(prepared->images.size(), cases_[c].grids.size()) << "case " << c;
      for (std::size_t i = 0; i < prepared->images.size(); ++i) {
        const auto first = prepared->record.media_first[i];
        const auto rows = prepared->record.media_rows[i];
        // upstream's grid in patches, merged 2 x 2: the native fit's.
        const auto [h, w] = cases_[c].grids[i];
        EXPECT_EQ(prepared->images[i]->grid_h * 2, h) << "case " << c << " image " << i;
        EXPECT_EQ(prepared->images[i]->grid_w * 2, w) << "case " << c << " image " << i;
        EXPECT_EQ(rows, h * w / 4) << "case " << c << " image " << i;
        if (i == 0 && cases_[c].media_offset) EXPECT_EQ(first, *cases_[c].media_offset + 1);
        for (std::uint32_t r = 0; r < rows && first + r < tokens.size(); ++r)
          tokens[first + r] = image_pad;
        std::printf("case %zu image %zu: rows [%u, +%u), grid %u x %u\n", c, i, first, rows,
                    prepared->images[i]->grid_w, prepared->images[i]->grid_h);
      }
      EXPECT_EQ(tokens, cases_[c].ids) << "case " << c << ": the record differs from upstream's";
      records_.push_back(prepared->record);
      ASSERT_EQ(prepared->record.spans.size(), cases_[c].question_spans.size());
      for (std::size_t q = 0; q < prepared->record.spans.size(); ++q) {
        EXPECT_EQ(prepared->record.spans[q].span, cases_[c].question_spans[q]) << c << "/" << q;
        EXPECT_EQ(prepared->record.spans[q].options, cases_[c].option_spans[q]) << c << "/" << q;
      }
    }
    std::vector<rt::api::SystemOneResult> solo;
    for (std::size_t c = 0; c < cases_.size(); ++c) {
      const auto live = Live();
      const std::array one{c};
      (void)Decide(one);  // warm: the encoder's geometry, the head's plans
      std::vector<double> timed, encode, token;
      std::expected<std::vector<rt::api::SystemOneResult>, std::string> out =
          std::unexpected("not run");
      for (int r = 0; r < 5; ++r) {
        const auto start = std::chrono::steady_clock::now();
        out = Decide(one);
        timed.push_back(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        ASSERT_TRUE(out) << "case " << c << ": " << out.error();
        encode.push_back(decision_->last_encode_seconds());
        token.push_back(decision_->last_token_seconds());
      }
      std::ranges::sort(timed);
      std::ranges::sort(encode);
      std::ranges::sort(token);
      // The breakdown (medians of the same five runs): the images' encode,
      // the token stage (prefill and heads), and the rest (prepare: decode
      // and fit; the decision head's softmax and results).
      std::printf("case %zu breakdown: encode %.4f s, token stage %.4f s, rest %.4f s\n", c,
                  encode[2], token[2], timed[2] - encode[2] - token[2]);
      EXPECT_EQ(Live(), live) << "case " << c << " left live state";
      for (std::size_t i = 0; i < decision_->batch_capacity(); ++i) {
        auto branch = decision_->token()->branch(i);
        if (branch) EXPECT_TRUE((*branch)->history().empty());
      }
      const double worst = WorstOf(out->front(), cases_[c].truth);
      std::printf(
          "case %zu: %zu tokens, worst |p - truth| %.6g (bound %.6g), %.4f s (median of 5)\n", c,
          cases_[c].ids.size(), worst, bounds->ProbabilityOf(c), timed[2]);
      for (std::size_t q = 0; q < out->front().answers.size(); ++q) {
        std::printf("  q%zu native", q);
        for (const double p : out->front().answers[q].probabilities) std::printf(" %.5f", p);
        std::printf(" | truth");
        for (const double p : cases_[c].truth[q]) std::printf(" %.5f", p);
        std::printf("\n");
      }
      if (!cases_[c].f32.empty()) {
        std::printf("case %zu solo: |p - f32 truth| %.6g (llama.cpp's %.6g)\n", c,
                    WorstOf(out->front(), cases_[c].f32),
                    WorstBetween(cases_[c].truth, cases_[c].f32));
        PrintCell(bounds_key, "solo", c, out->front());
      }
      if (cases_[c].truth.empty()) {
        ADD_FAILURE() << "case " << c << " has no reference";
      } else if (c + 1 == cases_.size()) {
        // The text-only control record (P1c amendment, after gate8): P1c
        // leaves it unchanged (bit-equal with and without the encoder), so
        // its own score is P1's text tests' to gate; here it is printed.
        std::printf("case %zu (text only, diagnostic): %s\n", c,
                    PassesQuality(c, out->front(), bounds->ProbabilityOf(c), "solo")
                        ? "within"
                        : "outside (a text-path finding, gated by P1)");
      } else {
        EXPECT_TRUE(PassesQuality(c, out->front(), bounds->ProbabilityOf(c), "solo"))
            << "case " << c << " against the reference";
      }
      solo.push_back(std::move(out->front()));
    }
    // The control: the first case's text without its image, against the
    // first case's truth (the same questions and options).
    const std::size_t control = cases_.size() - 1;
    const double moved = WorstOf(solo[control], cases_[0].truth);
    std::printf("control: case %zu (no image) against case 0's truth %.6g (bound %.6g)\n", control,
                moved, bounds->ProbabilityOf(0));
    EXPECT_GT(moved, bounds->ProbabilityOf(0)) << "the image's rows did not move the answers";
    // Every request batched, within the bound against the reference (|p -
    // solo| printed): batches of at most the model's capacity (4, so the
    // prereg's one batch of all five is these four; README), image records
    // alone and with the text-only record, each in both orders.
    const std::vector<std::vector<std::size_t>> batches{
        {0, 1, 2, 3}, {3, 2, 1, 0}, {4, 0, 1, 2}, {2, 1, 0, 4}};
    for (const auto& batch : batches) {
      ASSERT_LE(batch.size(), decision_->batch_capacity());
      const auto live = Live();
      auto out = Decide(batch);
      ASSERT_TRUE(out) << out.error();
      EXPECT_EQ(Live(), live) << "the batch left live state";
      for (std::size_t i = 0; i < batch.size(); ++i) {
        const auto c = batch[i];
        const double q = WorstOf((*out)[i], cases_[c].truth);
        std::printf(
            "batch {%zu,%zu,%zu,%zu} case %zu: |p - truth| %.6g (bound %.6g), |p - solo| %.6g\n",
            batch[0], batch[1], batch[2], batch[3], c, q, bounds->ProbabilityOf(c),
            Worst((*out)[i], solo[c]));
        if (!cases_[c].f32.empty()) {
          std::printf("batch {%zu,%zu,%zu,%zu} case %zu: |p - f32 truth| %.6g\n", batch[0],
                      batch[1], batch[2], batch[3], c, WorstOf((*out)[i], cases_[c].f32));
          PrintCell(bounds_key, CellName(batch), c, (*out)[i]);
        }
        const bool passes = PassesQuality(c, (*out)[i], bounds->ProbabilityOf(c), "batched");
        if (c + 1 != cases_.size())  // the text-only control: a diagnostic (above)
          EXPECT_TRUE(passes) << "case " << c << " in a batch";
      }
    }
    // Reproducible: case 0 twice in a row, bit-equal.
    auto a = Decide(std::array{std::size_t{0}});
    auto b = Decide(std::array{std::size_t{0}});
    ASSERT_TRUE(a && b);
    EXPECT_TRUE(BitEqual(a->front(), b->front())) << "case 0 not reproducible";
  }

  // Slice DSF-3 (RE-090): the fresh records (tools/reference/clef_gguf_golden.py's
  // FRESH_REQUESTS / FRESH_IMAGE_REQUESTS, none used by DSFAIL or DSF-2), their requests as
  // sent (`requests`), llama.cpp's answers (`set`/golden) and the same-weights F32 truth
  // (`set`-f32/golden). The record has no upstream golden: the identity checked is llama.cpp's
  // token count (its response's usage), as the other GGUF arms' compared cases.
  struct FreshSet {
    std::string set;       // m35-dsf3-fresh/<arm>
    std::string requests;  // the requests file beside it
  };
  void LoadFresh() {
    const auto root = gd::DefaultPaths().experiments / "m35-dsf3-fresh";
    std::ifstream in(root / fresh_.requests);
    ASSERT_TRUE(in) << "no fresh requests " << (root / fresh_.requests);
    std::stringstream text;
    text << in.rdbuf();
    const std::string bytes = text.str();
    auto requests = json::Parse(bytes);
    ASSERT_TRUE(requests);
    ll_ = gd::LoadJson(fresh_.set, "clef_gguf_golden.json");
    ASSERT_TRUE(ll_) << ll_.error();
    auto f32 = gd::LoadJson(fresh_.set + "-f32", "f32-truth.json");
    ASSERT_TRUE(f32) << f32.error();
    const auto answered = *ll_->root().find("fa_on")->find("cases");
    const auto truth = *f32->root().find("probabilities");
    ASSERT_EQ(answered.size(), requests->root().size());
    for (std::size_t c = 0; c < requests->root().size(); ++c) {
      Case k;
      const auto request = requests->root().at(c);
      k.body = FreshBody(request);
      fresh_tokens_.push_back(static_cast<std::size_t>(
          answered.at(c).find("response")->find("usage")->find("input_tokens")->int64().value()));
      const auto llama = *answered.at(c).find("probabilities");
      for (std::size_t q = 0; q < llama.size(); ++q) {
        auto& t = k.truth.emplace_back();
        for (std::size_t o = 0; o < llama.at(q).size(); ++o)
          t.push_back(llama.at(q).at(o).float64().value());
      }
      const auto rows = truth.find(std::to_string(c));
      ASSERT_TRUE(rows) << "the F32 truth lacks case " << c;
      ASSERT_EQ(rows->size(), k.truth.size()) << "case " << c;
      for (std::size_t q = 0; q < rows->size(); ++q) {
        auto& t = k.f32.emplace_back();
        for (std::size_t o = 0; o < rows->at(q).size(); ++o)
          t.push_back(rows->at(q).at(o).float64().value());
      }
      cases_.push_back(std::move(k));
    }
    for (const auto& k : cases_) {
      auto parsed = rt::api::ParseSystemOneRequest(k.body);
      ASSERT_TRUE(parsed) << parsed.error().message;
      requests_.push_back(std::move(*parsed));
    }
  }
  // A fresh request as sent: its members in file order (questions in the order asked),
  // each image a data URL of its file.
  static std::string FreshBody(json::Value request) {
    std::string body = "{";
    for (std::size_t m = 0; m < request.size(); ++m) {
      if (m > 0) body += ',';
      json::AppendQuoted(request.key(m), body);
      body += ':';
      if (request.key(m) == "images") {
        const auto names = request.member(m);
        body += '[';
        for (std::size_t i = 0; i < names.size(); ++i) {
          std::ifstream in(ImageInputs() / std::string(names.at(i).string()), std::ios::binary);
          const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                                std::istreambuf_iterator<char>());
          if (i > 0) body += ',';
          body += "\"data:image/png;base64," + llmp::runtime::api::Base64Encode(bytes) + '"';
        }
        body += ']';
        continue;
      }
      json::AppendValue(request.member(m), body);
    }
    return body + "}";
  }

  // Each fresh record alone and in the compositions the arm's own test runs, against the
  // same-weights F32 truth: every cell within bounds-spread.json's per-case bound (written
  // from the comparison arms' implementation spread before the default's run; the DSF-3
  // prereg) or, outside it, no farther from the truth than llama.cpp's answers on that
  // record (owner ruling F74b); with LLMP_DSF3_ARM set (an arm run that writes those
  // bounds) printed only. Each cell prints which way it passed.
  void RunFresh(std::string_view key, const std::vector<std::vector<std::size_t>>& batches) {
    const bool arm_run = std::getenv("LLMP_DSF3_ARM") != nullptr;  // NOLINT(concurrency-mt-unsafe)
    std::expected<Bounds, std::string> bounds = std::unexpected("arm run");
    if (!arm_run) {
      bounds = LoadBounds("m35-dsf3-fresh", key, "bounds-spread.json");
      ASSERT_TRUE(bounds) << bounds.error();
    }
    const bool images = !requests_.empty() && !requests_.front().images.empty();
    for (std::size_t c = 0; c < cases_.size(); ++c) {
      std::size_t tokens = 0;
      if (images) {
        auto prepared = decision_->Prepare(requests_[c]);
        ASSERT_TRUE(prepared) << "case " << c << ": " << prepared.error().message;
        tokens = prepared->record.tokens.size();
      } else {
        const auto* form = llmp::spec::DecisionTemplateOf(decision_->architecture());
        ASSERT_NE(form, nullptr);
        auto record = rt::EncodeDecisionRecord(decision_->token()->tokenizer(), *form, requests_[c],
                                               1U << 20U);
        ASSERT_TRUE(record) << record.error().message;
        tokens = record->tokens.size();
      }
      EXPECT_EQ(tokens, fresh_tokens_[c]) << "case " << c
                                          << ": the record's token count differs "
                                             "from llama.cpp's";
      std::printf("DSF3-RECORD set=%s case=%zu tokens=%zu llama_dL=%.9g\n",
                  std::string(key).c_str(), c, tokens,
                  WorstBetween(cases_[c].truth, cases_[c].f32));
    }
    std::vector<std::vector<std::size_t>> cells;
    for (std::size_t c = 0; c < cases_.size(); ++c) cells.push_back({c});
    for (const auto& batch : batches) cells.push_back(batch);
    for (const auto& cell : cells) {
      if (cell.size() > decision_->batch_capacity()) continue;
      (void)Decide(cell);  // warm: the geometry and its plans
      auto out = Decide(cell);
      ASSERT_TRUE(out) << out.error();
      for (std::size_t i = 0; i < cell.size(); ++i) {
        const std::size_t c = cell[i];
        PrintCell(key, CellName(cell), c, (*out)[i]);
        if (arm_run) continue;
        // The DSF-3 bound first; outside it, the owner's ruling (F74b, 2026-12-19; AGENTS.md
        // rule 11, "closer to truth than the reference passes", as PassesQuality's arms): a
        // cell no farther from the F32 truth than llama.cpp's own answers on that record
        // (its `llama_dL`) passes. The bound is unchanged; this is a second way to pass.
        const double d = WorstOf((*out)[i], cases_[c].f32);
        const double bound = bounds->ProbabilityOf(c);
        const double llama = WorstBetween(cases_[c].truth, cases_[c].f32);
        const char* verdict = d <= bound ? "within the DSF-3 bound, passes"
                              : d <= llama
                                  ? "outside the DSF-3 bound, no farther than llama.cpp, passes"
                                  : "outside the DSF-3 bound, farther than llama.cpp, fails";
        std::printf("DSF3-PASS set=%s cell=%s case=%zu dT=%.6g bound=%.6g llama_dL=%.6g: %s\n",
                    std::string(key).c_str(), CellName(cell).c_str(), c, d, bound, llama, verdict);
        EXPECT_TRUE(d <= bound || d <= llama)
            << "case " << c << " in " << CellName(cell) << " against the F32 truth: " << d
            << " outside the DSF-3 bound " << bound << " and farther than llama.cpp's " << llama;
      }
    }
  }

  FreshSet fresh_;
  std::vector<std::size_t> fresh_tokens_;
  bool twin_ = false;
  // RunImages's bounds-f32.json (PassesQuality's F32-truth arm).
  std::string f32_experiment_, f32_key_;
  std::string encoder_;                  // P1c: the token stage's encoder (a v1 name)
  std::optional<std::int64_t> context_;  // explicit context override when set
  std::uint64_t execution_cap_ = kExecutionCap;
  fs::path scratch_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::FILE* log_ = nullptr;
  std::unique_ptr<rt::Server> server_;
  rt::EngineDecision* decision_ = nullptr;
  std::vector<Case> cases_;
  bool upstream_is_reference_ = false;  // LoadReplaced
  std::vector<rt::DecisionRecord> records_;
  std::expected<gd::JsonGolden, std::string> ll_ = std::unexpected("none");
  std::vector<rt::api::SystemOneRequest> requests_;
};

TEST_F(DecisionServingGpu, ClefFlashBf16AgainstUpstream) {
  Open(kP1cFlashBf16, kExperiment, "fp32");
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunAll(kExperiment, "clef-flash-bf16");
}

// The GGUF quants (their backbones and heads llama.cpp's conversion), each
// against llama.cpp's own /v1/systemone on the same file, over the same
// upstream records (bounds-v4: per request, llama.cpp's variance over more of its own
// axes, registered after v2 failed on Q8_0; README).
TEST_F(DecisionServingGpu, ClefFlashQ4KmAgainstLlamaCpp) {
  Open(kP1cFlashQ4, kExperiment, "fp32", "m35-p1-clef-decision-gguf-q4-k-m", kGgufCompared);
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  // Request 2 joined: 0.00207 and 0.00215 from llama.cpp in two batches of
  // 4 against its alone bound of 0.00205 (twice llama.cpp's own spread for
  // it); accepted at 0.00215 (owner, 2026-11-05; slice J1c's README).
  RunAll("m35-p1-clef-decision-gguf-q4-k-m", "clef-flash-gguf", "bounds-v4.json",
         {{std::size_t{2}, 0.00215}});
}
TEST_F(DecisionServingGpu, ClefFlashQ80AgainstLlamaCpp) {
  Open(kP1cFlashQ8, kExperiment, "fp32", "m35-p1-clef-decision-gguf-q8-0", kGgufCompared);
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunAll("m35-p1-clef-decision-gguf-q8-0", "clef-flash-gguf", "bounds-v4.json");
}

// The route's batch path (NodeBackend::DecideBatch, P1 review round 2):
// each member's record prepared alone, so one bad member is answered its
// own 400 and its peers theirs, with no other member's question IDs; a
// member refused at admission, cancelled at the swap or while the batch
// runs is answered 499 alone; every member is admitted and beats with the
// batch's whole work.
TEST_F(DecisionServingGpu, BackendBatchAnswersEachMemberAlone) {
  twin_ = true;
  Open(kP1cFlashBf16, kExperiment, "fp32");
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  ASSERT_GE(decision_->batch_capacity(), 4U);
  for (auto& request : requests_) request.model = "clef";
  auto memory = std::make_shared<rt::RequestMemory>(64ULL << 20U, 64ULL << 20U);
  rt::service_detail::NodeBackend backend(*server_, config_, memory, log_);
  auto bounds = LoadBounds(kExperiment, "clef-flash-bf16", "bounds.json");
  ASSERT_TRUE(bounds) << bounds.error();
  // Each request's own answers, alone.
  std::vector<rt::api::SystemOneResult> solo;
  for (std::size_t c = 0; c < 4; ++c) {
    auto one = Decide(std::array{c});
    ASSERT_TRUE(one) << one.error();
    solo.push_back(std::move(one->front()));
  }
  // A score with levels only: its record refuses (criteria must not be empty).
  rt::api::SystemOneRequest bad = requests_[3];
  rt::api::SystemOneQuestion levels;
  levels.id = "only_levels_here";
  levels.type = rt::api::SystemOneQuestionType::kScore;
  levels.prompt = "How much?";
  levels.levels = 5;
  bad.questions.push_back(levels);
  const auto ids_of = [](const rt::api::SystemOneRequest& r) {
    std::vector<std::string> ids;
    for (const auto& q : r.questions) ids.push_back(q.id);
    return ids;
  };
  const auto expect_own = [&](const std::expected<rt::api::SystemOneResult, rt::api::Error>& got,
                              std::size_t c, std::string_view what) {
    ASSERT_TRUE(got) << what << ": " << got.error().message;
    ASSERT_EQ(got->answers.size(), requests_[c].questions.size()) << what;
    for (std::size_t q = 0; q < got->answers.size(); ++q)
      EXPECT_EQ(got->answers[q].question_id, requests_[c].questions[q].id) << what;
    // Within the batched bound of solo, and quality against the reference
    // truth within the bound each meets alone.
    EXPECT_LE(Worst(*got, solo[c]), bounds->batched) << what << " case " << c;
    EXPECT_LE(WorstOf(*got, cases_[c].truth), bounds->ProbabilityOf(c)) << what << " case " << c;
    std::printf("%s case %zu: |p - truth| %.6g, |p - solo| %.6g\n", std::string(what).c_str(), c,
                WorstOf(*got, cases_[c].truth), Worst(*got, solo[c]));
  };
  const auto run = [&](std::vector<const rt::api::SystemOneRequest*> members,
                       std::array<DecisionExchange, 4>& exchanges) {
    std::vector<rt::api::Exchange*> views;
    for (std::size_t i = 0; i < members.size(); ++i) views.push_back(&exchanges[i]);
    return backend.DecideBatch(members, views);
  };
  std::uint32_t total = 0;
  for (std::size_t c = 0; c < 3; ++c) total += static_cast<std::uint32_t>(cases_[c].ids.size());
  {
    // One bad member among four.
    std::array<DecisionExchange, 4> ex;
    auto out = run({&requests_[0], &bad, &requests_[1], &requests_[2]}, ex);
    ASSERT_EQ(out.size(), 4U);
    ASSERT_FALSE(out[1]);
    EXPECT_EQ(out[1].error().status, 400);
    EXPECT_NE(out[1].error().message.find("only_levels_here"), std::string::npos)
        << out[1].error().message;
    for (const std::size_t c : {0U, 1U, 2U})
      for (const auto& id : ids_of(requests_[c]))
        EXPECT_EQ(out[1].error().message.find(id), std::string::npos) << id;
    expect_own(out[0], 0, "bad peer");
    expect_own(out[2], 1, "bad peer");
    expect_own(out[3], 2, "bad peer");
    // Admitted and beaten with the batch's whole work (the three records).
    for (const std::size_t i : {0U, 2U, 3U}) {
      EXPECT_EQ(ex[i].admitted.prompt_tokens, total) << i;
      EXPECT_EQ(ex[i].prefill_beat, total) << i;
    }
    EXPECT_FALSE(ex[1].prefilled);
  }
  {
    // One refused at admission; one cancelled while the batch runs.
    std::array<DecisionExchange, 4> ex;
    ex[1].admit = false;
    ex[2].cancel_mid_run = true;
    auto out = run({&requests_[0], &requests_[1], &requests_[2], &requests_[3]}, ex);
    ASSERT_FALSE(out[1]);
    EXPECT_EQ(out[1].error().status, 499);
    ASSERT_FALSE(out[2]);
    EXPECT_EQ(out[2].error().status, 499);
    EXPECT_NE(out[2].error().message.find("during execution"), std::string::npos)
        << out[2].error().message;
    expect_own(out[0], 0, "mixed");
    expect_own(out[3], 3, "mixed");
  }
  {
    // The model not resident: one member cancelled at the swap.
    std::array<DecisionExchange, 4> twin_ex;
    rt::api::SystemOneRequest other = requests_[0];
    other.model = "clef-twin";
    auto away = run({&other}, twin_ex);
    ASSERT_TRUE(away[0]) << away[0].error().message;
    std::array<DecisionExchange, 4> ex;
    ex[0].cancel_at_swap = true;
    auto out = run({&requests_[0], &requests_[1], &requests_[2]}, ex);
    EXPECT_TRUE(ex[1].swapped);
    ASSERT_FALSE(out[0]);
    EXPECT_EQ(out[0].error().status, 499);
    EXPECT_NE(out[0].error().message.find("before model swap"), std::string::npos)
        << out[0].error().message;
    expect_own(out[1], 1, "swap");
    expect_own(out[2], 2, "swap");
  }
}

// Clef (27B): the BF16 release against upstream over transformers BF16 (its
// float32 copy does not fit a Spark; the truth is BF16 as upstream loads
// it), and its GGUF quants against llama.cpp on the same files.
constexpr std::string_view kClefExperiment = "m35-p1-clef-decision-clef";
TEST_F(DecisionServingGpu, ClefBf16AgainstUpstream) {
  Open(kP1cClefBf16, kClefExperiment, "bf16");
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunAll(kClefExperiment, "clef-bf16");
}
TEST_F(DecisionServingGpu, ClefQ4KmAgainstLlamaCpp) {
  Open(kP1cClefQ4, kClefExperiment, "bf16", "m35-p1-clef-decision-clef-gguf-q4-k-m", kGgufCompared);
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  // Request 1 joined (patch 0022's F32 attention): 0.01496 from llama.cpp in
  // batch {1,0} against its alone bound of 0.0141, and 0.0220 from the F32
  // truth against main's 0.0153; accepted at 0.0150 (orchestrator, not owner,
  // 2026-11-13; G4 README section 11, D-134). On Clef's exact attention calls
  // 0022 is at 1.05-1.18x the F16-operand floor against FP64 and main 1.3-9.1x
  // farther, batched bit-identical to solo; the decision truth (llama.cpp
  // fa-off) computes at about F16-operand precision and cannot rank the two;
  // both engines swing about 0.01 on this case across compositions.
  RunAll("m35-p1-clef-decision-clef-gguf-q4-k-m", "clef-gguf", "bounds.json",
         {{std::size_t{1}, 0.0150}});
}

TEST_F(DecisionServingGpu, ClefQ80AgainstLlamaCpp) {
  Open(kP1cClefQ8, kClefExperiment, "bf16", "m35-p1-clef-decision-clef-gguf-q8-0", kGgufCompared);
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunAll("m35-p1-clef-decision-clef-gguf-q8-0", "clef-gguf");
}

// Slice P1c: the records with images (docs/experiments/m35-p1c-clef-images),
// each composition's token stage with its mmproj's tower (`encoder`), its
// backbone re-imported with the qwen35 mapping's rope_sections (P3b-1a).
// Against upstream (BF16) or llama.cpp's /v1/systemone with the same mmproj
// (GGUF; a case outside llama.cpp's bound passes when it is at least as close
// to upstream's truth as llama.cpp is: the owner's rule, 2026-11-13).
constexpr std::string_view kImages = "m35-p1c-clef-images";
const std::vector<std::size_t> kImagesCompared{0, 1, 2, 3, 4};
constexpr std::string_view kImagesFlash = "m35-p1c-clef-images/flash-bf16";
constexpr std::string_view kImagesClef = "m35-p1c-clef-images/clef-bf16";
TEST_F(DecisionServingGpu, ClefFlashImagesBf16AgainstUpstream) {
  encoder_ = "clef-flash-vision";
  Open(kP1cFlashBf16, kImagesFlash, "fp32");
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunImages(kImages, "flash-bf16", "bounds.json");
}
TEST_F(DecisionServingGpu, ClefFlashImagesQ4KmAgainstLlamaCpp) {
  encoder_ = "clef-flash-vision";
  Open(kP1cFlashQ4, kImagesFlash, "fp32", "m35-p1c-clef-images/flash-q4_k_m", kImagesCompared);
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunImages(kImages, "flash-q4_k_m", "bounds.json");
}
TEST_F(DecisionServingGpu, ClefFlashImagesQ80AgainstLlamaCpp) {
  encoder_ = "clef-flash-vision";
  Open(kP1cFlashQ8, kImagesFlash, "fp32", "m35-p1c-clef-images/flash-q8_0", kImagesCompared);
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunImages(kImages, "flash-q8_0", "bounds.json");
}
// Clef BF16 with images, re-gated by the tower check (tower/prereg.json
// amendments 1 and 2): the truth is upstream's decision with its visual
// tower in float32 and TF32 off (clef-bf16-t32); the reference it replaced
// is the same with the tower BF16 (clef-bf16-nt). Upstream's BF16-tower,
// TF32-on golden (clef-bf16) is no longer gated against: its tower alone
// moves case 3 by more than the bound (README).
TEST_F(DecisionServingGpu, ClefImagesBf16AgainstUpstreamFp32Tower) {
  encoder_ = "clef-vision";
  Open(kP1cClefBf16, "m35-p1c-clef-images/clef-bf16-t32", "bf16");
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  LoadReplaced("m35-p1c-clef-images/clef-bf16-nt", "bf16");
  if (HasFatalFailure()) return;
  RunImages(kImages, "clef-bf16-t32", "bounds-t32.json");
}
TEST_F(DecisionServingGpu, ClefImagesQ4KmAgainstLlamaCpp) {
  encoder_ = "clef-vision";
  Open(kP1cClefQ4, kImagesClef, "bf16", "m35-p1c-clef-images/clef-q4_k_m", kImagesCompared);
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunImages(kImages, "clef-q4_k_m", "bounds.json");
}
TEST_F(DecisionServingGpu, ClefImagesQ80AgainstLlamaCpp) {
  encoder_ = "clef-vision";
  Open(kP1cClefQ8, kImagesClef, "bf16", "m35-p1c-clef-images/clef-q8_0", kImagesCompared);
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunImages(kImages, "clef-q8_0", "bounds.json");
}

// Slice DSF-3 (RE-090; owner ruling 2026-11-21): the two arms DSF-2's F32 truths left
// outside their bounds, gated on the native path's implementation spread over fresh records
// (docs/experiments/m35-dsf3-fresh/README.md): every cell of the default arm within the
// per-case bound written from the old tile's and GGML's kernels' distances and spread
// before it ran. Slice F35 (prereg amendment 2): the text set's truth is the Q8_0 weights
// dequantized exactly to F32 (F32 activations), no longer llama.cpp's q8_1-activation run.
TEST_F(DecisionServingGpu, ClefFlashQ80FreshRecordsAgainstF32Truth) {
  fresh_ = {"m35-dsf3-fresh/flash-q8_0", "fresh-text-requests.json"};
  Open(kP1cFlashQ8, "", "");
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunFresh(
      "flash-q8_0",
      {{0, 1}, {1, 0}, {1, 2, 3, 4}, {4, 3, 2, 1}, {2, 4, 1, 3}, {0, 4}, {0, 5}, {5, 1, 2, 3}});
}
TEST_F(DecisionServingGpu, ClefImagesQ4KmFreshRecordsAgainstF32Truth) {
  encoder_ = "clef-vision";
  fresh_ = {"m35-dsf3-fresh/clef-q4_k_m", "fresh-image-requests.json"};
  Open(kP1cClefQ4, "", "");
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunFresh("clef-q4_k_m", {{0, 1, 2, 3}, {3, 2, 1, 0}, {4, 0, 1, 2}, {2, 1, 0, 4}});
}

// P1c's owed check: Clef-Flash Q8_0's text-only record (the images
// golden's case 4) decided without an encoder and with one (the vision
// token stage, its injected setup shapes) is bit-equal, so its distance
// from llama.cpp is the text path's, not the encoder wiring's.
TEST_F(DecisionServingGpu, ClefFlashQ80TextRecordEqualWithAndWithoutEncoder) {
  std::vector<rt::api::SystemOneResult> runs;
  for (const bool with : {false, true}) {
    encoder_ = with ? "clef-flash-vision" : "";
    Open(kP1cFlashQ8, kImagesFlash, "fp32", "m35-p1c-clef-images/flash-q8_0", kImagesCompared);
    if (IsSkipped()) return;
    if (HasFatalFailure()) return;
    auto out = Decide(std::array{std::size_t{4}});
    ASSERT_TRUE(out) << out.error();
    std::printf("%s encoder:", with ? "with" : "without");
    for (const auto& answer : out->front().answers)
      for (const double p : answer.probabilities) std::printf(" %.17g", p);
    std::printf("\n");
    runs.push_back(std::move(out->front()));
    TearDown();
    scratch_.clear();
    log_ = nullptr;
    cases_.clear();
    records_.clear();
    requests_.clear();
    ll_ = std::unexpected("none");
  }
  EXPECT_TRUE(BitEqual(runs[0], runs[1])) << "the encoder's token stage changes text numerics";
}

// Explicit 262,144 context (the backbone's trained length) sets up cleanly and
// serves decisions within bounds with zero retained live state.
TEST_F(DecisionServingGpu, ClefFlashQ4KmExplicit262144Context) {
  context_ = 262144;
  Open(kP1cFlashQ4, kExperiment, "fp32", "m35-p1-clef-decision-gguf-q4-k-m", kGgufCompared);
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  auto bounds = LoadBounds("m35-p1-clef-decision-gguf-q4-k-m", "clef-flash-gguf", "bounds-v4.json");
  ASSERT_TRUE(bounds) << bounds.error();
  for (const std::size_t c : {std::size_t{0}, std::size_t{5}}) {
    const auto live = Live();
    auto out = Decide(std::array{c});
    ASSERT_TRUE(out) << "case " << c << ": " << out.error();
    EXPECT_EQ(Live(), live) << "case " << c << " left live state";
    const double d = WorstOf(out->front(), cases_[c].truth);
    EXPECT_LE(d, bounds->ProbabilityOf(c)) << "case " << c << " diff " << d;
  }
}

// Slice P1b: Clef-Omni (Qwen3-Omni MoE thinker + joint schema head) BF16
// against upstream joint_schema_model.py over transformers on the 6 Jev
// text requests (solo, ragged batches, contamination, zero retained live state).
TEST_F(DecisionServingGpu, ClefOmniBf16AgainstUpstream) {
  const char* env_id = std::getenv("LLMP_TEST_CLEF_OMNI_BACKBONE");  // NOLINT
  if (env_id == nullptr || std::string_view(env_id).empty()) {
    GTEST_SKIP() << "LLMP_TEST_CLEF_OMNI_BACKBONE not set";
  }
  // Clef-Omni's BF16 MoE backbone is ~60 GiB of weights; give it 88 GiB of
  // execution budget and 16,384 context so all weights and 4 batch slots stay
  // resident without paging during the test.
  execution_cap_ = 88ULL << 30U;
  context_ = 16384;
  Open(env_id, "m35-p1b-clef-omni", "bf16");
  if (IsSkipped()) return;
  if (HasFatalFailure()) return;
  RunAll("m35-p1b-clef-omni", "clef-omni-bf16", "bounds.json");
}

}  // namespace
