// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Trace capture (D-044, D-147; docs/runtime-serving.md#trace-capture): a
// window of the node's timeline, recorded only while the management API
// asked for it and exported in Chrome's JSON trace-event format, which
// Perfetto and chrome://tracing read.
//
// One recorder serves the process (Process()): the driver's units, swaps,
// page-ins and page-outs, reclaim decisions, spills and restores and the
// request lifecycle are recorded by whichever thread decides or observes
// them. Off, a call site costs one relaxed load and a branch (Enabled());
// nothing else is evaluated. On, an event is a fixed-size record copied
// into a ring under a mutex, allocated when the capture starts; a full
// ring drops its oldest event and counts the drop (architecture.md,
// "Observability and privacy").
//
// Privacy (D-014): an event holds static names, a model's alias, a reason
// the code gives and integers (bytes, counts, IDs the node assigns). Never
// prompt or output text and never token IDs: the record has no field that
// could carry them, and its two short text fields keep printable ASCII only.

#ifndef LLMP_BASE_TRACE_H_
#define LLMP_BASE_TRACE_H_

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::base::trace {

// Where an event is drawn: one row of the timeline per track (a model's
// own row for units), more where its events overlap (Export).
enum class Track : std::uint8_t {
  kUnit,     // a driver unit of one model: prefill, decode, verify, swap, output
  kSwap,     // a model switch, with its parts nested in it
  kPageIn,   // an extent's page-in, queued to resident (or failed)
  kPageOut,  // an extent's eviction, asked to settled
  kReclaim,  // a reclaim decision: what it needed and what it freed, by kind
  kState,    // a conversation's state spilled or restored
  kRequest,  // a chat request: queued, then served
  kPlan,     // a step plan lowered (built, not found cached); an idle-time prewarm call
};

inline constexpr std::size_t kMaxArgs = 8;
inline constexpr std::size_t kTextBytes = 48;

// A named count. The key is a string literal.
struct Arg {
  std::string_view key;
  std::uint64_t value = 0;
};

// One recorded span (an instant has no duration).
struct Event {
  std::uint64_t start_ns = 0;  // the steady clock (Ns)
  std::uint64_t duration_ns = 0;
  std::string_view name;  // a string literal
  Track track = Track::kUnit;
  std::uint8_t arg_count = 0;
  // NUL-padded printable ASCII, truncated: a model's alias, and a second
  // name the code gives (a swap's outgoing model, a reclaim's purpose).
  // Never request text.
  std::array<char, kTextBytes> model{};
  std::array<char, kTextBytes> detail{};
  std::array<Arg, kMaxArgs> args{};

  void SetModel(std::string_view text);
  void SetDetail(std::string_view text);
  // Past kMaxArgs the argument is dropped (a call site's bug, kept cheap).
  void Add(std::string_view key, std::uint64_t value);
  std::string_view model_text() const;
  std::string_view detail_text() const;
};

std::uint64_t Ns(std::chrono::steady_clock::time_point at);
inline std::uint64_t Now() { return Ns(std::chrono::steady_clock::now()); }

// A capture taken out of the recorder: its events, oldest recorded first.
struct Capture {
  std::vector<Event> events;
  std::uint64_t dropped = 0;  // the oldest, dropped for the bound
  std::uint64_t start_ns = 0;
  std::uint64_t stop_ns = 0;
};

class Recorder {
 public:
  struct Status {
    bool recording = false;
    std::uint64_t events = 0;  // held now
    std::uint64_t dropped = 0;
    std::uint64_t max_events = 0;
    std::uint64_t start_ns = 0;
  };

  constexpr Recorder() = default;
  Recorder(const Recorder&) = delete;
  Recorder& operator=(const Recorder&) = delete;
  Recorder(Recorder&&) = delete;
  Recorder& operator=(Recorder&&) = delete;
  ~Recorder() = default;

  // Any thread: whether a capture is recording.
  bool enabled() const { return enabled_.load(std::memory_order_relaxed); }
  // Begins a capture holding at most `max_events` (at least one); false if
  // one is already recording. The ring's memory is reserved here and
  // touched only as events arrive.
  bool Start(std::size_t max_events);
  // Ends the capture under way and hands it over; nullopt if none.
  std::optional<Capture> Stop();
  Status status() const;
  // Any thread. Kept only while a capture records and only if it began
  // since the capture started: a span begun before (in an earlier capture,
  // or while off) is not this capture's.
  void Record(const Event& event);

 private:
  std::atomic<bool> enabled_{false};
  mutable std::mutex mutex_;
  bool recording_ = false;
  std::vector<Event> ring_;
  std::size_t max_events_ = 0;
  std::size_t next_ = 0;  // once full, the oldest (overwritten next)
  std::uint64_t dropped_ = 0;
  std::uint64_t start_ns_ = 0;
};

// The process's recorder: what the management API starts and stops and
// every hook below records into. Constant-initialized: no static
// initialization order, no thread and no allocation before a capture.
namespace trace_internal {
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): the process's one recorder
extern constinit Recorder process_recorder;
}  // namespace trace_internal
inline Recorder& Process() { return trace_internal::process_recorder; }
inline bool Enabled() { return Process().enabled(); }

// Records a span that has ended, its start known. Call only under
// Enabled(), so arguments are never built while tracing is off.
void RecordSpan(Track track, std::string_view name, std::string_view model, std::uint64_t start_ns,
                std::uint64_t end_ns, std::initializer_list<Arg> args = {});

// A span from construction to destruction, recorded only if tracing was
// on when it began. Not movable: returned only as a prvalue.
class Scope {
 public:
  Scope() = default;
  // Inline, so that off a scope costs one relaxed load and a branch.
  Scope(Track track, std::string_view name, std::string_view model = {},
        std::initializer_list<Arg> args = {}) {
    if (Enabled()) Begin(track, name, model, args);
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  Scope(Scope&&) = delete;
  Scope& operator=(Scope&&) = delete;
  ~Scope() {
    if (event_) End();
  }
  bool active() const { return event_.has_value(); }

 private:
  void Begin(Track track, std::string_view name, std::string_view model,
             std::initializer_list<Arg> args);
  void End();

  std::optional<Event> event_;  // engaged only while tracing: off, nothing is built
};

// The capture as a Chrome JSON trace-event document (the object form, with
// `traceEvents` and `otherData`): every event a complete ("X") slice on a
// named row, rows from the event's track (and a unit's model), a track's
// overlapping events spread over as many rows as they need while nested
// ones share their parent's. Timestamps are the steady clock's, in µs.
// WriteChromeJson hands it to `write` in pieces of about kExportPiece
// bytes, so the document is never whole in memory, and stops at the first
// piece `write` refuses (false then). ExportChromeJson returns it whole.
inline constexpr std::size_t kExportPiece = std::size_t{1} << 20U;
bool WriteChromeJson(const Capture& capture, std::string_view process_name,
                     const std::function<bool(std::string_view)>& write);
std::string ExportChromeJson(const Capture& capture, std::string_view process_name);

}  // namespace llmp::base::trace

#endif  // LLMP_BASE_TRACE_H_
