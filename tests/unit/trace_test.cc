// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The trace recorder and its Chrome JSON export (base/trace.h, D-147).

#include "base/trace.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"

namespace {

namespace trace = llmp::base::trace;
using trace::Track;

trace::Event Span(Track track, std::string_view name, std::string_view model,
                  std::uint64_t start_ns, std::uint64_t duration_ns) {
  trace::Event e{};
  e.track = track;
  e.name = name;
  e.SetModel(model);
  e.start_ns = start_ns;
  e.duration_ns = duration_ns;
  return e;
}

// A capture always ends, so one test's capture never leaks into another's.
class TraceTest : public ::testing::Test {
 protected:
  void TearDown() override { (void)trace::Process().Stop(); }
};

TEST_F(TraceTest, OffRecordsNothing) {
  ASSERT_FALSE(trace::Enabled());
  trace::Process().Record(Span(Track::kUnit, "decode", "a", 1, 1));
  {
    const trace::Scope scope(Track::kUnit, "decode", "a");
    EXPECT_FALSE(scope.active());
  }
  EXPECT_FALSE(trace::Process().Stop().has_value());
  const auto status = trace::Process().status();
  EXPECT_FALSE(status.recording);
  EXPECT_EQ(status.events, 0U);
}

TEST_F(TraceTest, OneCaptureAtATime) {
  ASSERT_TRUE(trace::Process().Start(8));
  EXPECT_TRUE(trace::Enabled());
  EXPECT_FALSE(trace::Process().Start(8));
  const auto capture = trace::Process().Stop();
  ASSERT_TRUE(capture.has_value());
  EXPECT_FALSE(trace::Enabled());
  EXPECT_LE(capture->start_ns, capture->stop_ns);
  EXPECT_FALSE(trace::Process().Stop().has_value());
}

TEST_F(TraceTest, FullRingDropsTheOldestInOrder) {
  trace::Recorder recorder;
  ASSERT_TRUE(recorder.Start(3));
  const std::uint64_t base = trace::Now();  // after the start: these are the capture's
  for (std::uint64_t i = 0; i < 5; ++i) {
    recorder.Record(Span(Track::kPageIn, "page-in", {}, base + 100 + i, 1));
  }
  const auto status = recorder.status();
  EXPECT_EQ(status.events, 3U);
  EXPECT_EQ(status.dropped, 2U);
  EXPECT_EQ(status.max_events, 3U);
  const auto capture = recorder.Stop();
  ASSERT_TRUE(capture.has_value());
  ASSERT_EQ(capture->events.size(), 3U);
  EXPECT_EQ(capture->dropped, 2U);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(capture->events[i].start_ns, base + 102 + i);  // oldest kept first
  }
  // A new capture starts empty.
  ASSERT_TRUE(recorder.Start(2));
  EXPECT_EQ(recorder.status().events, 0U);
  EXPECT_EQ(recorder.status().dropped, 0U);
}

TEST_F(TraceTest, ScopeAndSpanRecordWhileOn) {
  ASSERT_TRUE(trace::Process().Start(16));
  const std::uint64_t before = trace::Now();
  {
    const trace::Scope scope(Track::kUnit, "prefill", "model-a", {{.key = "rows", .value = 512}});
    EXPECT_TRUE(scope.active());
  }
  trace::RecordSpan(Track::kState, "spill", "model-a", before, before + 5,
                    {{.key = "bytes", .value = 4096}});
  const auto capture = trace::Process().Stop();
  ASSERT_TRUE(capture.has_value());
  ASSERT_EQ(capture->events.size(), 2U);
  const trace::Event& unit = capture->events[0];
  EXPECT_EQ(unit.name, "prefill");
  EXPECT_EQ(unit.model_text(), "model-a");
  EXPECT_GE(unit.start_ns, before);
  ASSERT_EQ(unit.arg_count, 1U);
  EXPECT_EQ(unit.args[0].key, "rows");
  EXPECT_EQ(unit.args[0].value, 512U);
  EXPECT_EQ(capture->events[1].duration_ns, 5U);
  // A scope begun while off records nothing even if a capture starts.
  {
    const trace::Scope scope(Track::kUnit, "decode", "model-a");
    ASSERT_TRUE(trace::Process().Start(4));
  }
  EXPECT_EQ(trace::Process().status().events, 0U);
}

// A capture holds only what began within it: a scope begun in an earlier
// capture and ended in this one, or a span that started before it, is not
// recorded.
TEST_F(TraceTest, ACaptureHoldsOnlyWhatBeganWithinIt) {
  ASSERT_TRUE(trace::Process().Start(8));
  const std::uint64_t first = trace::Now();
  {
    const trace::Scope scope(Track::kUnit, "decode", "model-a");
    ASSERT_TRUE(scope.active());
    ASSERT_TRUE(trace::Process().Stop().has_value());
    ASSERT_TRUE(trace::Process().Start(8));
  }
  trace::RecordSpan(Track::kPageIn, "page-in", {}, first, trace::Now());
  EXPECT_EQ(trace::Process().status().events, 0U);
  trace::RecordSpan(Track::kPageIn, "page-in", {}, trace::Now(), trace::Now());
  EXPECT_EQ(trace::Process().status().events, 1U);
}

TEST_F(TraceTest, TextIsBoundedPrintableAscii) {
  trace::Event e{};
  e.SetModel("a\"b\\c\nd\x01\xc3\xa9");
  EXPECT_EQ(e.model_text(), "a\"b\\c?d???");
  e.SetDetail(std::string(200, 'x'));
  EXPECT_EQ(e.detail_text().size(), trace::kTextBytes);
  for (std::size_t i = 0; i < trace::kMaxArgs + 3; ++i) e.Add("n", i);
  EXPECT_EQ(e.arg_count, trace::kMaxArgs);
}

// Off, a guarded call site takes the branch past its hook and a Scope
// builds nothing. (Its cost is not timed here: no timing in unit tests.)
TEST_F(TraceTest, OffPathIsABranch) {
  ASSERT_FALSE(trace::Enabled());
  std::uint64_t taken = 0;
  for (std::uint64_t i = 0; i < 1'000; ++i) {
    if (trace::Enabled()) {
      trace::RecordSpan(Track::kPageIn, "page-in", {}, i, i + 1, {{.key = "extent", .value = i}});
      ++taken;
    }
    const trace::Scope scope(Track::kUnit, "decode", "a");
    EXPECT_FALSE(scope.active());
  }
  EXPECT_EQ(taken, 0U);
  EXPECT_EQ(trace::Process().status().events, 0U);
}

struct Parsed {
  std::vector<std::map<std::string, std::string>> slices;  // X events' fields, as text
  std::map<std::uint64_t, std::string> rows;               // tid -> thread_name
};

// Parses the export with the strict RFC 8259 parser and keeps what the
// tests look at.
Parsed ParseExport(const std::string& json) {
  Parsed out;
  auto doc = llmp::base::json::Parse(json);
  EXPECT_TRUE(doc.has_value());
  if (!doc) return out;
  const auto root = doc->root();
  EXPECT_TRUE(root.find("otherData").has_value());
  const auto events = root.find("traceEvents");
  EXPECT_TRUE(events && events->is_array());
  if (!events) return out;
  for (std::size_t i = 0; i < events->size(); ++i) {
    const auto e = events->at(i);
    const std::string ph(e.find("ph")->string());
    if (ph == "M") {
      if (e.find("name")->string() == "thread_name") {
        out.rows[*e.find("tid")->uint64()] = std::string(e.find("args")->find("name")->string());
      }
      continue;
    }
    EXPECT_EQ(ph, "X");
    std::map<std::string, std::string> fields;
    const std::set<std::string_view> allowed = {"ph",  "pid", "tid",  "ts",
                                                "dur", "cat", "name", "args"};
    for (std::size_t k = 0; k < e.size(); ++k) {
      const std::string_view key = e.key(k);
      const auto value = e.member(k);
      EXPECT_TRUE(allowed.contains(key)) << key;
      if (key == "args") {
        for (std::size_t a = 0; a < value.size(); ++a) {
          const std::string_view akey = value.key(a);
          const auto avalue = value.member(a);
          fields["args." + std::string(akey)] =
              avalue.is_string() ? std::string(avalue.string()) : std::string(avalue.number());
        }
      } else {
        fields[std::string(key)] =
            value.is_string() ? std::string(value.string()) : std::string(value.number());
      }
    }
    out.slices.push_back(std::move(fields));
  }
  return out;
}

TEST_F(TraceTest, ExportIsChromeJsonWithNestedAndOverlappingRows) {
  trace::Capture capture;
  capture.start_ns = 1'000;
  capture.stop_ns = 900'000;
  // A swap with two parts nested in it, on one row.
  capture.events.push_back(Span(Track::kSwap, "swap", "b", 10'000, 50'000));
  capture.events.push_back(Span(Track::kSwap, "evict", "b", 10'000, 20'000));
  capture.events.push_back(Span(Track::kSwap, "page-in", "b", 30'000, 30'000));
  // Two page-ins that overlap (two rows), and a third after both (the first row).
  capture.events.push_back(Span(Track::kPageIn, "page-in", {}, 12'000, 10'000));
  capture.events.push_back(Span(Track::kPageIn, "page-in", {}, 15'000, 10'000));
  capture.events.push_back(Span(Track::kPageIn, "page-in", {}, 40'000, 1'000));
  // Units: a row per model.
  trace::Event decode = Span(Track::kUnit, "decode", "a", 70'123, 4'567);
  decode.Add("members", 2);
  capture.events.push_back(decode);
  capture.events.push_back(Span(Track::kUnit, "prefill", "b", 80'000, 1'000));
  trace::Event reclaim = Span(Track::kReclaim, "reclaim", {}, 11'000, 100);
  reclaim.SetDetail("a swap's \"incoming\" model");
  capture.events.push_back(reclaim);
  capture.dropped = 3;

  const std::string json = trace::ExportChromeJson(capture, "llmp-runtime");
  const Parsed parsed = ParseExport(json);
  ASSERT_EQ(parsed.slices.size(), capture.events.size());
  EXPECT_NE(json.find("\"dropped\":3"), std::string::npos);

  std::map<std::string, std::string> tid_of;  // "track/name/start" -> tid
  for (const auto& s : parsed.slices) {
    tid_of[s.at("cat") + "/" + s.at("name") + "/" + s.at("ts")] = s.at("tid");
  }
  const auto row = [&](const std::string& tid) { return parsed.rows.at(std::stoull(tid)); };
  // Nested parts share their swap's row.
  EXPECT_EQ(tid_of.at("swap/swap/10.000"), tid_of.at("swap/evict/10.000"));
  EXPECT_EQ(tid_of.at("swap/swap/10.000"), tid_of.at("swap/page-in/30.000"));
  EXPECT_EQ(row(tid_of.at("swap/swap/10.000")), "swaps");
  // Overlapping page-ins take two rows; the later one reuses the first.
  EXPECT_NE(tid_of.at("page-in/page-in/12.000"), tid_of.at("page-in/page-in/15.000"));
  EXPECT_EQ(tid_of.at("page-in/page-in/12.000"), tid_of.at("page-in/page-in/40.000"));
  EXPECT_EQ(row(tid_of.at("page-in/page-in/12.000")), "page-ins");
  EXPECT_EQ(row(tid_of.at("page-in/page-in/15.000")), "page-ins (2)");
  // A row per model's units, microseconds with nanosecond decimals.
  EXPECT_EQ(row(tid_of.at("unit/decode/70.123")), "units: a");
  EXPECT_EQ(row(tid_of.at("unit/prefill/80.000")), "units: b");
  for (const auto& s : parsed.slices) {
    if (s.at("name") == "decode") {
      EXPECT_EQ(s.at("dur"), "4.567");
      EXPECT_EQ(s.at("args.model"), "a");
      EXPECT_EQ(s.at("args.members"), "2");
    }
    if (s.at("cat") == "reclaim") {
      EXPECT_EQ(s.at("args.detail"), "a swap's \"incoming\" model");
    }
  }
}

TEST_F(TraceTest, EmptyCaptureExportsValidJson) {
  const trace::Capture capture;
  const Parsed parsed = ParseExport(trace::ExportChromeJson(capture, "llmp-runtime"));
  EXPECT_TRUE(parsed.slices.empty());
}

}  // namespace
