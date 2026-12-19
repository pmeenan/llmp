// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "base/trace.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace llmp::base::trace {

namespace trace_internal {
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): the process's one recorder
constinit Recorder process_recorder;
}  // namespace trace_internal

namespace {

void CopyText(std::string_view text, std::array<char, kTextBytes>& to) {
  to.fill('\0');
  const std::size_t n = std::min(text.size(), to.size());
  for (std::size_t i = 0; i < n; ++i) {
    const char c = text[i];
    to[i] = c >= 0x20 && c <= 0x7e ? c : '?';  // printable ASCII only
  }
}

std::string_view TextOf(const std::array<char, kTextBytes>& text) {
  const auto end = std::ranges::find(text, '\0');
  return {text.data(), static_cast<std::size_t>(end - text.begin())};
}

// Event text is printable ASCII (CopyText) and names are literals: only
// the quote and the backslash need escaping; anything else is replaced.
void AppendQuoted(std::string_view text, std::string& out) {
  out.push_back('"');
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else {
      out.push_back(c >= 0x20 && c <= 0x7e ? c : '?');
    }
  }
  out.push_back('"');
}

// Microseconds with nanosecond decimals: Chrome's `ts` and `dur` unit.
void AppendMicros(std::uint64_t ns, std::string& out) {
  std::format_to(std::back_inserter(out), "{}.{:03}", ns / 1000U, ns % 1000U);
}

std::string_view TrackName(Track track) {
  switch (track) {
    case Track::kUnit:
      return "units";
    case Track::kSwap:
      return "swaps";
    case Track::kPageIn:
      return "page-ins";
    case Track::kPageOut:
      return "page-outs";
    case Track::kReclaim:
      return "reclaim";
    case Track::kState:
      return "state spill/restore";
    case Track::kRequest:
      return "requests";
    case Track::kPlan:
      return "plans";
  }
  return "other";
}

std::string_view Category(Track track) {
  switch (track) {
    case Track::kUnit:
      return "unit";
    case Track::kSwap:
      return "swap";
    case Track::kPageIn:
      return "page-in";
    case Track::kPageOut:
      return "page-out";
    case Track::kReclaim:
      return "reclaim";
    case Track::kState:
      return "state";
    case Track::kRequest:
      return "request";
    case Track::kPlan:
      return "plan";
  }
  return "other";
}

std::uint64_t End(const Event& e) { return e.start_ns + e.duration_ns; }

}  // namespace

void Event::SetModel(std::string_view text) { CopyText(text, model); }
void Event::SetDetail(std::string_view text) { CopyText(text, detail); }
void Event::Add(std::string_view key, std::uint64_t value) {
  if (arg_count < args.size()) {
    args.at(arg_count++) = {.key = key, .value = value};
  }
}
std::string_view Event::model_text() const { return TextOf(model); }
std::string_view Event::detail_text() const { return TextOf(detail); }

std::uint64_t Ns(std::chrono::steady_clock::time_point at) {
  const auto ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(at.time_since_epoch()).count();
  return ns > 0 ? static_cast<std::uint64_t>(ns) : 0;
}

bool Recorder::Start(std::size_t max_events) {
  const std::scoped_lock lock(mutex_);
  if (recording_) {
    return false;
  }
  max_events_ = std::max<std::size_t>(max_events, 1);
  ring_.clear();
  ring_.shrink_to_fit();
  // Address space only: the pages are touched as events arrive.
  ring_.reserve(max_events_);
  next_ = 0;
  dropped_ = 0;
  start_ns_ = Now();
  recording_ = true;
  enabled_.store(true, std::memory_order_relaxed);
  return true;
}

std::optional<Capture> Recorder::Stop() {
  Capture capture;
  std::size_t oldest = 0;
  {
    const std::scoped_lock lock(mutex_);
    if (!recording_) {
      return std::nullopt;
    }
    enabled_.store(false, std::memory_order_relaxed);
    recording_ = false;
    capture = {
        .events = std::move(ring_), .dropped = dropped_, .start_ns = start_ns_, .stop_ns = Now()};
    ring_ = {};
    oldest = next_;
    next_ = 0;
  }
  // Oldest first: a full ring's oldest is the next to be overwritten.
  // Outside the lock: a lane recording meanwhile never waits for the move.
  std::rotate(capture.events.begin(), capture.events.begin() + static_cast<std::ptrdiff_t>(oldest),
              capture.events.end());
  return capture;
}

Recorder::Status Recorder::status() const {
  const std::scoped_lock lock(mutex_);
  return {.recording = recording_,
          .events = ring_.size(),
          .dropped = dropped_,
          .max_events = recording_ ? max_events_ : 0,
          .start_ns = recording_ ? start_ns_ : 0};
}

void Recorder::Record(const Event& event) {
  const std::scoped_lock lock(mutex_);
  if (!recording_ || event.start_ns < start_ns_) {
    return;  // stopped since the caller looked, or begun before this capture
  }
  if (ring_.size() < max_events_) {
    ring_.push_back(event);  // within the reservation: never reallocates
    return;
  }
  ring_[next_] = event;
  next_ = (next_ + 1) % max_events_;
  ++dropped_;
}

void RecordSpan(Track track, std::string_view name, std::string_view model, std::uint64_t start_ns,
                std::uint64_t end_ns, std::initializer_list<Arg> args) {
  Event event{};
  event.track = track;
  event.name = name;
  event.start_ns = start_ns;
  event.duration_ns = end_ns > start_ns ? end_ns - start_ns : 0;
  event.SetModel(model);
  for (const Arg& arg : args) {
    event.Add(arg.key, arg.value);
  }
  Process().Record(event);
}

void Scope::Begin(Track track, std::string_view name, std::string_view model,
                  std::initializer_list<Arg> args) {
  Event& event = event_.emplace();
  event.track = track;
  event.name = name;
  event.SetModel(model);
  for (const Arg& arg : args) {
    event.Add(arg.key, arg.value);
  }
  event.start_ns = Now();
}

void Scope::End() {
  const std::uint64_t end = Now();
  event_->duration_ns = end > event_->start_ns ? end - event_->start_ns : 0;
  Process().Record(*event_);
}

std::string ExportChromeJson(const Capture& capture, std::string_view process_name) {
  std::string whole;
  (void)WriteChromeJson(capture, process_name, [&whole](std::string_view piece) {
    whole += piece;
    return true;
  });
  return whole;
}

bool WriteChromeJson(const Capture& capture, std::string_view process_name,
                     const std::function<bool(std::string_view)>& write) {
  // Rows: a track's events (a unit's by model), each placed on the first
  // of the track's rows where it starts after everything open there has
  // ended or lies wholly inside the innermost open event (nested, as a
  // swap's parts in the swap): Chrome's complete events must nest per row.
  using Key = std::pair<Track, std::string_view>;
  const auto key_of = [](const Event& e) {
    return Key{e.track, e.track == Track::kUnit ? e.model_text() : std::string_view{}};
  };
  std::vector<std::size_t> order(capture.events.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) {
    const Event& x = capture.events[a];
    const Event& y = capture.events[b];
    // Same start: the longer first, so a parent precedes its parts.
    return std::tuple(key_of(x), x.start_ns, End(y)) < std::tuple(key_of(y), y.start_ns, End(x));
  });

  struct Row {
    std::string name;
    std::vector<std::uint64_t> open;  // ends of the open events, innermost last
  };
  std::vector<Row> rows;  // tid = index + 1
  std::vector<std::size_t> row_of(capture.events.size(), 0);
  std::size_t group_first = 0;  // the current key's first row
  std::optional<Key> group;
  for (const std::size_t i : order) {
    const Event& e = capture.events[i];
    if (!group || *group != key_of(e)) {
      group = key_of(e);
      group_first = rows.size();
    }
    std::size_t r = group_first;
    for (; r < rows.size(); ++r) {
      auto& open = rows[r].open;
      while (!open.empty() && open.back() <= e.start_ns) open.pop_back();
      if (open.empty() || End(e) <= open.back()) break;
    }
    if (r == rows.size()) {
      std::string name(TrackName(e.track));
      if (e.track == Track::kUnit) {
        name += ": ";
        name += e.model_text();
      }
      if (r > group_first) {
        name += std::format(" ({})", r - group_first + 1);
      }
      rows.push_back({.name = std::move(name), .open = {}});
    }
    rows[r].open.push_back(End(e));
    row_of[i] = r;
  }

  std::string out;
  out.reserve(kExportPiece + 4096);
  // Hands `out` on once it holds a piece's worth (or at the end).
  const auto flush = [&](bool last) {
    if (out.size() < kExportPiece && !last) return true;
    const bool taken = write(out);
    out.clear();
    return taken;
  };
  std::format_to(std::back_inserter(out),
                 "{{\"displayTimeUnit\":\"ms\",\"otherData\":{{\"format\":\"llmp-trace\","
                 "\"version\":1,\"events\":{},\"dropped\":{},\"capture_start_us\":",
                 capture.events.size(), capture.dropped);
  AppendMicros(capture.start_ns, out);
  out += ",\"capture_stop_us\":";
  AppendMicros(capture.stop_ns, out);
  out +=
      "},\"traceEvents\":[\n{\"ph\":\"M\",\"pid\":1,\"tid\":0,\"name\":\"process_name\","
      "\"args\":{\"name\":";
  AppendQuoted(process_name, out);
  out += "}}";
  for (std::size_t r = 0; r < rows.size(); ++r) {
    std::format_to(std::back_inserter(out),
                   ",\n{{\"ph\":\"M\",\"pid\":1,\"tid\":{},\"name\":\"thread_name\",\"args\":"
                   "{{\"name\":",
                   r + 1);
    AppendQuoted(rows[r].name, out);
    std::format_to(std::back_inserter(out),
                   "}}}},\n{{\"ph\":\"M\",\"pid\":1,\"tid\":{0},\"name\":\"thread_sort_index\","
                   "\"args\":{{\"sort_index\":{0}}}}}",
                   r + 1);
    if (!flush(false)) return false;
  }
  for (const std::size_t i : order) {
    const Event& e = capture.events[i];
    std::format_to(std::back_inserter(out),
                   ",\n{{\"ph\":\"X\",\"pid\":1,\"tid\":{},\"ts\":", row_of[i] + 1);
    AppendMicros(e.start_ns, out);
    out += ",\"dur\":";
    AppendMicros(e.duration_ns, out);
    out += ",\"cat\":";
    AppendQuoted(Category(e.track), out);
    out += ",\"name\":";
    AppendQuoted(e.name, out);
    out += ",\"args\":{";
    bool first = true;
    const auto key = [&](std::string_view k) {
      if (!first) out.push_back(',');
      first = false;
      AppendQuoted(k, out);
      out.push_back(':');
    };
    if (!e.model_text().empty()) {
      key("model");
      AppendQuoted(e.model_text(), out);
    }
    if (!e.detail_text().empty()) {
      key("detail");
      AppendQuoted(e.detail_text(), out);
    }
    for (std::size_t a = 0; a < e.arg_count; ++a) {
      key(e.args.at(a).key);
      std::format_to(std::back_inserter(out), "{}", e.args.at(a).value);
    }
    out += "}}";
    if (!flush(false)) return false;
  }
  out += "\n]}\n";
  return flush(true);
}

}  // namespace llmp::base::trace
