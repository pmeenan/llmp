// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Explicit warm jobs' state machine (D-041, M6 W2; runtime/warm_jobs.h) on
// a fake node: a model's weights as extents in a budget, each step reading
// a prefix of the absent ones into the free room. Submission, idempotent
// re-requests and retries, progress, the reasons a job stops (resident, no
// free room, the step's failure, cancelled), waiting for room in flight,
// the queue's order, yields to serving and the management routes' answers.

#include "runtime/warm_jobs.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "runtime/api.h"

namespace {

namespace rt = llmp::runtime;
namespace api = llmp::runtime::api;
namespace json = llmp::base::json;
using Outcome = rt::WarmStepReport::Outcome;

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;

// A node with a budget and models of extents, which Server::Warm's plan
// (PlanWarmStep) sizes and reads: in order, a prefix of the absent ones
// within the chunk (the first alone when larger) and the free room; never
// evicting.
class FakeNode final : public rt::WarmNode {
 public:
  struct Model {
    std::vector<std::uint64_t> extents;  // sizes
    std::vector<bool> resident;
    std::vector<bool> in_flight;  // another reader's load under way
  };
  std::uint64_t budget = 1024 * kMiB;
  std::uint64_t other = 0;     // what else the budget holds
  std::uint64_t evicting = 0;  // releases in flight
  std::map<std::string, Model, std::less<>> models;
  std::map<std::string, api::Error, std::less<>> refusals;
  std::optional<std::string> fail;    // the next read fails with this
  std::vector<std::uint64_t> chunks;  // each Step's chunk, in order
  std::vector<std::string> stepped;   // each Step's model, in order

  void Add(const std::string& name, std::vector<std::uint64_t> sizes) {
    Model m{.extents = std::move(sizes), .resident = {}, .in_flight = {}};
    m.resident.assign(m.extents.size(), false);
    m.in_flight.assign(m.extents.size(), false);
    models[name] = std::move(m);
  }
  std::uint64_t Used() const {
    std::uint64_t used = other + evicting;
    for (const auto& [name, m] : models)
      for (std::size_t i = 0; i < m.extents.size(); ++i)
        used += m.resident[i] || m.in_flight[i] ? m.extents[i] : 0;
    return used;
  }
  std::optional<api::Error> Refusal(std::string_view model) override {
    if (auto r = refusals.find(model); r != refusals.end()) return r->second;
    if (!models.contains(model))
      return api::Error{
          .status = 404, .type = {}, .message = "no such model", .param = {}, .code = {}};
    return std::nullopt;
  }
  rt::WarmPlan Plan(const Model& m, std::uint64_t chunk) const {
    std::vector<rt::WarmExtent> extents;
    for (std::size_t i = 0; i < m.extents.size(); ++i) {
      using State = rt::WarmExtent::State;
      extents.push_back({.bytes = m.extents[i],
                         .state = m.resident[i]    ? State::kResident
                                  : m.in_flight[i] ? State::kInFlight
                                                   : State::kAbsent});
    }
    return rt::PlanWarmStep(extents, Used() < budget ? budget - Used() : 0, evicting, chunk);
  }
  std::expected<rt::WarmStepReport, std::string> Step(std::string_view name,
                                                      std::uint64_t chunk) override {
    stepped.emplace_back(name);
    chunks.push_back(chunk);
    Model& m = models.find(name)->second;
    const rt::WarmPlan plan = Plan(m, chunk);
    if (plan.batch.empty()) return plan.report;
    if (fail) return std::unexpected(*std::exchange(fail, std::nullopt));
    for (const std::size_t i : plan.batch) m.resident[i] = true;
    rt::WarmStepReport r = Plan(m, 0).report;
    r.loaded_bytes = r.resident_bytes - plan.report.resident_bytes;
    r.seconds = 0.001;
    r.read = true;
    return r;
  }
};

class WarmJobsTest : public ::testing::Test {
 protected:
  FakeNode node_;
  rt::WarmJobs jobs_{64 * kMiB};
  rt::WarmJobs::Clock::time_point now_ = rt::WarmJobs::Clock::now();

  // Steps the head job until none is ready (at most `most` steps).
  int Drain(int most = 100) {
    int n = 0;
    while (jobs_.Ready(now_) && n < most) {
      jobs_.Step(node_, now_);
      ++n;
    }
    return n;
  }
  rt::WarmJob Job(std::string_view id) {
    auto job = jobs_.Get(id);
    EXPECT_TRUE(job.has_value()) << id;
    return job.value_or(rt::WarmJob{});
  }
};

// A model's absent weights come in, a chunk a step, in order, until every
// extent is resident: the job is then done, its progress whole.
TEST_F(WarmJobsTest, AJobReadsTheWeightsInChunksUntilResident) {
  node_.Add("a", {32 * kMiB, 32 * kMiB, 32 * kMiB, 100 * kMiB, 16 * kMiB});
  auto submitted = jobs_.Submit("a", node_);
  ASSERT_TRUE(submitted) << submitted.error().message;
  EXPECT_EQ(submitted->id, "warm-1");
  EXPECT_EQ(submitted->status, rt::WarmStatus::kQueued);
  EXPECT_EQ(submitted->attempts, 1U);
  // Sized at submission, nothing read.
  EXPECT_EQ(submitted->weight_bytes, 212 * kMiB);
  EXPECT_EQ(submitted->resident_bytes, 0U);
  EXPECT_EQ(submitted->weight_extents, 5U);
  EXPECT_EQ(node_.chunks, (std::vector<std::uint64_t>{0}));
  ASSERT_TRUE(jobs_.Pending());

  jobs_.Step(node_, now_);
  rt::WarmJob job = Job("warm-1");
  EXPECT_EQ(job.status, rt::WarmStatus::kRunning);
  EXPECT_EQ(job.resident_bytes, 64 * kMiB);  // two extents: the chunk's
  EXPECT_EQ(job.resident_extents, 2U);
  EXPECT_EQ(job.warmed_bytes, 64 * kMiB);
  jobs_.Step(node_, now_);
  EXPECT_EQ(Job("warm-1").resident_bytes, 96 * kMiB);  // the next is larger: alone after
  jobs_.Step(node_, now_);
  EXPECT_EQ(Job("warm-1").resident_bytes, 196 * kMiB);  // larger than a chunk: alone
  EXPECT_EQ(Drain(), 1);
  job = Job("warm-1");
  EXPECT_EQ(job.status, rt::WarmStatus::kDone);
  EXPECT_EQ(job.reason, "resident: every weight extent is in");
  EXPECT_EQ(job.resident_bytes, job.weight_bytes);
  EXPECT_EQ(job.warmed_bytes, 212 * kMiB);
  EXPECT_EQ(job.steps, 4U);
  EXPECT_FALSE(jobs_.Pending());
  EXPECT_FALSE(jobs_.Ready(now_));
}

// Only free room is used: when the next absent extent does not fit, the
// job stops (failed, "no free room") with what it read resident; nothing
// was evicted for it. A retry once there is room goes on from there.
TEST_F(WarmJobsTest, ItStopsAtTheFreeRoomAndARetryGoesOn) {
  node_.budget = 200 * kMiB;
  node_.other = 100 * kMiB;  // useful cache it never touches
  node_.Add("a", {40 * kMiB, 40 * kMiB, 40 * kMiB});
  ASSERT_TRUE(jobs_.Submit("a", node_));
  EXPECT_EQ(Drain(), 3);  // two read, the third finds no room
  rt::WarmJob job = Job("warm-1");
  EXPECT_EQ(job.status, rt::WarmStatus::kFailed);
  EXPECT_EQ(job.reason, std::format("no free room: the next weight extent needs {} bytes, {} are "
                                    "free",
                                    40 * kMiB, 20 * kMiB));
  EXPECT_EQ(job.resident_bytes, 80 * kMiB);
  EXPECT_EQ(job.free_bytes, 20 * kMiB);
  EXPECT_EQ(node_.other, 100 * kMiB);
  EXPECT_FALSE(jobs_.Pending());

  node_.other = 0;  // the cache went for its own reasons
  auto retried = jobs_.Retry("warm-1", node_);
  ASSERT_TRUE(retried) << retried.error().message;
  EXPECT_EQ(retried->status, rt::WarmStatus::kQueued);
  EXPECT_EQ(retried->attempts, 2U);
  EXPECT_EQ(retried->warmed_bytes, 0U);  // this attempt's own
  EXPECT_TRUE(retried->reason.empty());
  EXPECT_EQ(Drain(), 1);
  job = Job("warm-1");
  EXPECT_EQ(job.status, rt::WarmStatus::kDone);
  EXPECT_EQ(job.warmed_bytes, 40 * kMiB);
}

// The room is short only for releases in flight: the job waits (not ready
// until its retry time), then goes on once they land.
TEST_F(WarmJobsTest, ItWaitsForRoomBeingReleased) {
  node_.budget = 100 * kMiB;
  node_.other = 50 * kMiB;
  node_.evicting = 20 * kMiB;  // 30 MiB free, 50 once they land
  node_.Add("a", {40 * kMiB});
  ASSERT_TRUE(jobs_.Submit("a", node_));
  jobs_.Step(node_, now_);
  EXPECT_EQ(Job("warm-1").status, rt::WarmStatus::kRunning);
  EXPECT_TRUE(jobs_.Pending());
  EXPECT_FALSE(jobs_.Ready(now_));
  EXPECT_TRUE(jobs_.Ready(now_ + rt::WarmJobs::kWaitRetry));
  // Due at its retry time, the idle poll's bound; a step before it does
  // nothing.
  EXPECT_EQ(jobs_.Due(now_), rt::WarmJobs::kWaitRetry);
  EXPECT_EQ(jobs_.Due(now_ + std::chrono::microseconds(49500)), std::chrono::milliseconds(1));
  jobs_.Step(node_, now_);
  EXPECT_EQ(node_.chunks.size(), 2U);  // the sizing and the one step
  node_.evicting = 0;                  // landed
  now_ += rt::WarmJobs::kWaitRetry;
  EXPECT_EQ(jobs_.Due(now_), std::chrono::milliseconds(0));
  EXPECT_EQ(Drain(), 1);
  const rt::WarmJob job = Job("warm-1");
  EXPECT_EQ(job.status, rt::WarmStatus::kDone);
  EXPECT_EQ(job.steps, 1U) << "a step that waited counts as none";
  EXPECT_EQ(jobs_.Due(now_), std::nullopt);
}

// Its next extent already loading (another reader's, a turn's page-in):
// the job waits for it, though the free room alone would not take it,
// rather than failing for no room; it goes on once the load lands.
TEST_F(WarmJobsTest, ItWaitsForAnExtentAlreadyLoading) {
  node_.budget = 100 * kMiB;
  node_.Add("a", {40 * kMiB, 40 * kMiB});
  node_.other = 30 * kMiB;
  node_.models["a"].in_flight[0] = true;  // 30 MiB free besides it
  ASSERT_TRUE(jobs_.Submit("a", node_));
  jobs_.Step(node_, now_);
  rt::WarmJob job = Job("warm-1");
  EXPECT_EQ(job.status, rt::WarmStatus::kRunning) << job.reason;
  EXPECT_FALSE(jobs_.Ready(now_));
  EXPECT_EQ(job.steps, 0U);
  node_.models["a"].in_flight[0] = false;  // landed
  node_.models["a"].resident[0] = true;
  node_.other = 0;
  now_ += rt::WarmJobs::kWaitRetry;
  EXPECT_EQ(Drain(), 1);
  job = Job("warm-1");
  EXPECT_EQ(job.status, rt::WarmStatus::kDone);
  EXPECT_EQ(job.warmed_bytes, 40 * kMiB);  // its own read only
  EXPECT_EQ(job.steps, 1U);
}

// The plan itself: a prefix of the absent extents within the room and the
// chunk, ending at one in flight; without a batch, waiting when the next is
// in flight or its room is being released, no room otherwise.
TEST(PlanWarmStep, BatchesAPrefixAndTellsWaitingFromNoRoom) {
  using State = rt::WarmExtent::State;
  const std::vector<rt::WarmExtent> extents{{.bytes = 10, .state = State::kResident},
                                            {.bytes = 20, .state = State::kAbsent},
                                            {.bytes = 30, .state = State::kAbsent},
                                            {.bytes = 40, .state = State::kInFlight},
                                            {.bytes = 5, .state = State::kAbsent}};
  rt::WarmPlan plan = rt::PlanWarmStep(extents, 1000, 0, 1000);
  EXPECT_EQ(plan.batch, (std::vector<std::size_t>{1, 2}));  // ends at the one in flight
  EXPECT_EQ(plan.batch_bytes, 50U);
  EXPECT_EQ(plan.report.outcome, Outcome::kProgress);
  EXPECT_EQ(plan.report.weight_bytes, 105U);
  EXPECT_EQ(plan.report.resident_bytes, 10U);
  EXPECT_EQ(plan.report.weight_extents, 5U);
  EXPECT_EQ(plan.report.resident_extents, 1U);
  // The chunk: the first alone when larger.
  EXPECT_EQ(rt::PlanWarmStep(extents, 1000, 0, 10).batch, (std::vector<std::size_t>{1}));
  EXPECT_EQ(rt::PlanWarmStep(extents, 1000, 0, 25).batch, (std::vector<std::size_t>{1}));
  // Sizing only.
  plan = rt::PlanWarmStep(extents, 1000, 0, 0);
  EXPECT_TRUE(plan.batch.empty());
  EXPECT_EQ(plan.report.outcome, Outcome::kProgress);
  // Room: none for the next, some being released, or the next in flight.
  plan = rt::PlanWarmStep(extents, 15, 0, 1000);
  EXPECT_EQ(plan.report.outcome, Outcome::kNoRoom);
  EXPECT_EQ(plan.report.next_bytes, 20U);
  EXPECT_EQ(rt::PlanWarmStep(extents, 15, 5, 1000).report.outcome, Outcome::kWaiting);
  const std::vector<rt::WarmExtent> loading{{.bytes = 10, .state = State::kResident},
                                            {.bytes = 40, .state = State::kInFlight},
                                            {.bytes = 5, .state = State::kAbsent}};
  plan = rt::PlanWarmStep(loading, 0, 0, 1000);
  EXPECT_EQ(plan.report.outcome, Outcome::kWaiting);
  EXPECT_EQ(plan.report.next_bytes, 40U);
  // Every one resident.
  const std::vector<rt::WarmExtent> resident{{.bytes = 10, .state = State::kResident}};
  EXPECT_EQ(rt::PlanWarmStep(resident, 0, 0, 1000).report.outcome, Outcome::kResident);
}

// Re-requesting a model's warm is idempotent: the job under way comes back
// as it is (no second job, no restart); once it has ended a re-request
// starts it again under the same id. A model already resident is done at
// once.
TEST_F(WarmJobsTest, ReRequestsAreIdempotentAndOneJobPerModel) {
  node_.Add("a", {64 * kMiB, 64 * kMiB});
  ASSERT_TRUE(jobs_.Submit("a", node_));
  jobs_.Step(node_, now_);
  auto again = jobs_.Submit("a", node_);
  ASSERT_TRUE(again);
  EXPECT_EQ(again->id, "warm-1");
  EXPECT_EQ(again->status, rt::WarmStatus::kRunning);
  EXPECT_EQ(again->attempts, 1U);
  EXPECT_EQ(again->warmed_bytes, 64 * kMiB);
  auto retried = jobs_.Retry("warm-1", node_);  // active: as it is
  ASSERT_TRUE(retried);
  EXPECT_EQ(retried->attempts, 1U);
  EXPECT_EQ(jobs_.List().size(), 1U);
  EXPECT_EQ(Drain(), 1);
  EXPECT_EQ(Job("warm-1").status, rt::WarmStatus::kDone);
  // Resident already: done at submission, nothing queued or read.
  auto resident = jobs_.Submit("a", node_);
  ASSERT_TRUE(resident);
  EXPECT_EQ(resident->id, "warm-1");
  EXPECT_EQ(resident->attempts, 2U);
  EXPECT_EQ(resident->status, rt::WarmStatus::kDone);
  EXPECT_EQ(resident->warmed_bytes, 0U);
  EXPECT_FALSE(jobs_.Pending());
  // Another model: another job.
  node_.Add("b", {8 * kMiB});
  auto b = jobs_.Submit("b", node_);
  ASSERT_TRUE(b);
  EXPECT_EQ(b->id, "warm-2");
}

// Refusals come from the node and start no job: an unknown model (404),
// one still registering (503), one whose artifact is absent (never
// downloaded, D-041).
TEST_F(WarmJobsTest, RefusalsStartNothing) {
  node_.Add("a", {8 * kMiB});
  node_.refusals["pending"] =
      api::Error{.status = 503, .type = {}, .message = "registering", .param = {}, .code = {}};
  node_.refusals["absent"] =
      api::Error{.status = 503, .type = {}, .message = "artifact missing", .param = {}, .code = {}};
  auto unknown = jobs_.Submit("nobody", node_);
  ASSERT_FALSE(unknown);
  EXPECT_EQ(unknown.error().status, 404);
  auto pending = jobs_.Submit("pending", node_);
  ASSERT_FALSE(pending);
  EXPECT_EQ(pending.error().status, 503);
  auto absent = jobs_.Submit("absent", node_);
  ASSERT_FALSE(absent);
  EXPECT_EQ(absent.error().message, "artifact missing");
  EXPECT_TRUE(jobs_.List().empty());
  EXPECT_FALSE(jobs_.Pending());
  EXPECT_TRUE(node_.stepped.empty());
  // A retry re-checks: a model refused since its job ended is refused.
  ASSERT_TRUE(jobs_.Submit("a", node_));
  EXPECT_EQ(Drain(), 1);
  node_.refusals["a"] =
      api::Error{.status = 503, .type = {}, .message = "gone", .param = {}, .code = {}};
  auto retried = jobs_.Retry("warm-1", node_);
  ASSERT_FALSE(retried);
  EXPECT_EQ(retried.error().message, "gone");
  EXPECT_FALSE(jobs_.Retry("warm-9", node_));
}

// A step's failure fails the job with its reason; a cancellation stops a
// queued or running job at once (what it read stays) and is idempotent; an
// ended job cannot be cancelled.
TEST_F(WarmJobsTest, FailuresAndCancellations) {
  node_.Add("a", {64 * kMiB, 64 * kMiB});
  node_.Add("b", {64 * kMiB, 64 * kMiB});
  ASSERT_TRUE(jobs_.Submit("a", node_));
  node_.fail = "the drive refused a read";
  jobs_.Step(node_, now_);
  rt::WarmJob a = Job("warm-1");
  EXPECT_EQ(a.status, rt::WarmStatus::kFailed);
  EXPECT_EQ(a.reason, "the drive refused a read");
  auto ended = jobs_.Cancel("warm-1");
  ASSERT_FALSE(ended);
  EXPECT_EQ(ended.error().status, 409);

  ASSERT_TRUE(jobs_.Submit("b", node_));
  jobs_.Step(node_, now_);
  auto cancelled = jobs_.Cancel("warm-2");
  ASSERT_TRUE(cancelled);
  EXPECT_EQ(cancelled->status, rt::WarmStatus::kCancelled);
  EXPECT_EQ(cancelled->reason, "cancelled");
  EXPECT_EQ(cancelled->resident_bytes, 64 * kMiB);
  EXPECT_TRUE(node_.models["b"].resident[0]);  // release is not eviction
  EXPECT_FALSE(jobs_.Pending());
  EXPECT_EQ(Drain(), 0);
  auto twice = jobs_.Cancel("warm-2");
  ASSERT_TRUE(twice);
  EXPECT_EQ(twice->status, rt::WarmStatus::kCancelled);
  EXPECT_FALSE(jobs_.Cancel("warm-3"));
}

// Jobs run one at a time, in submission order; cancelling a queued one
// takes it out of the queue; the head job counts the requests it yielded
// to.
TEST_F(WarmJobsTest, OneAtATimeInOrderAndYieldsCounted) {
  node_.Add("a", {64 * kMiB, 64 * kMiB});
  node_.Add("b", {64 * kMiB});
  node_.Add("c", {64 * kMiB});
  ASSERT_TRUE(jobs_.Submit("a", node_));
  ASSERT_TRUE(jobs_.Submit("b", node_));
  ASSERT_TRUE(jobs_.Submit("c", node_));
  ASSERT_TRUE(jobs_.Cancel("warm-2"));
  jobs_.Step(node_, now_);
  jobs_.Yielded();
  jobs_.Yielded();
  EXPECT_EQ(Job("warm-1").yields, 2U);
  EXPECT_EQ(Job("warm-3").yields, 0U);
  EXPECT_EQ(Drain(), 2);
  node_.stepped.erase(node_.stepped.begin(), node_.stepped.begin() + 3);  // the sizings
  EXPECT_EQ(node_.stepped, (std::vector<std::string>{"a", "a", "c"}));
  EXPECT_EQ(Job("warm-2").status, rt::WarmStatus::kCancelled);
  EXPECT_EQ(Job("warm-3").status, rt::WarmStatus::kDone);
  jobs_.Yielded();  // nothing pending: nothing counted
  EXPECT_EQ(Job("warm-3").yields, 0U);
}

// The routes as the management API asks them: bodies, ids, actions and
// refusals, and the JSON each answer carries.
TEST_F(WarmJobsTest, TheRoutesAnswerJson) {
  node_.Add("a", {64 * kMiB, 32 * kMiB});
  EXPECT_TRUE(rt::WarmJobs::Handles("warm"));
  EXPECT_TRUE(rt::WarmJobs::Handles("warm-jobs"));
  EXPECT_TRUE(rt::WarmJobs::Handles("warm-jobs/warm-1/cancel"));
  EXPECT_FALSE(rt::WarmJobs::Handles("warm-jobsx"));
  EXPECT_FALSE(rt::WarmJobs::Handles("status"));
  const auto status = [&](std::string_view query, std::string_view body) {
    auto r = jobs_.Answer(query, body, node_);
    return r ? 200 : r.error().status;
  };
  EXPECT_EQ(status("warm", "[]"), 400);
  EXPECT_EQ(status("warm", "{}"), 400);
  EXPECT_EQ(status("warm", R"({"model":""})"), 400);
  EXPECT_EQ(status("warm", R"({"model":"a","conversation":"x"})"), 400);
  EXPECT_EQ(status("warm", R"({"model":"nobody"})"), 404);
  EXPECT_EQ(status("warm-jobs/warm-1", ""), 404);
  auto submitted = jobs_.Answer("warm", R"({"model":"a"})", node_);
  ASSERT_TRUE(submitted) << submitted.error().message;
  ASSERT_TRUE(submitted->ends_with("}\n"));
  auto doc = json::Parse(*submitted);
  ASSERT_TRUE(doc) << *submitted;
  const json::Value root = doc->root();
  EXPECT_EQ(root.find("id")->string(), "warm-1");
  EXPECT_EQ(root.find("model")->string(), "a");
  EXPECT_EQ(root.find("status")->string(), "queued");
  EXPECT_TRUE(root.find("reason")->is_null());
  EXPECT_EQ(root.find("weight_bytes")->uint64(), 96 * kMiB);
  EXPECT_EQ(root.find("needed_bytes")->uint64(), 96 * kMiB);
  EXPECT_EQ(root.find("weight_extents")->uint64(), 2U);
  EXPECT_EQ(Drain(), 2);
  auto one = jobs_.Answer("warm-jobs/warm-1", "", node_);
  ASSERT_TRUE(one);
  doc = json::Parse(*one);
  ASSERT_TRUE(doc) << *one;
  EXPECT_EQ(doc->root().find("status")->string(), "done");
  EXPECT_EQ(doc->root().find("needed_bytes")->uint64(), 0U);
  EXPECT_EQ(doc->root().find("resident_extents")->uint64(), 2U);
  EXPECT_EQ(doc->root().find("warmed_bytes")->uint64(), 96 * kMiB);
  EXPECT_EQ(status("warm-jobs/warm-1/cancel", ""), 409);
  EXPECT_EQ(status("warm-jobs/warm-1/retry", ""), 200);
  EXPECT_EQ(status("warm-jobs/warm-1/pause", ""), 404);
  auto list = jobs_.Answer("warm-jobs", "", node_);
  ASSERT_TRUE(list);
  doc = json::Parse(*list);
  ASSERT_TRUE(doc) << *list;
  ASSERT_EQ(doc->root().find("jobs")->size(), 1U);
  EXPECT_EQ(doc->root().find("jobs")->at(0).find("attempts")->uint64(), 2U);
}

}  // namespace
