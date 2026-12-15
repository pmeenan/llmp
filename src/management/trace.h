// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The management API's trace capture (D-147; docs/runtime-serving.md#trace-capture):
// the process recorder (base/trace.h) started and stopped on request, each
// capture written as a Chrome JSON trace (Perfetto reads it) into the
// runtime's state directory, `traces/`, mode 0600 beneath a 0700 directory
// (D-073), and read back by name. Each function's reply is the JSON body
// of a 200, or the status and message of a refusal.

#ifndef LLMP_MANAGEMENT_TRACE_H_
#define LLMP_MANAGEMENT_TRACE_H_

#include <expected>
#include <filesystem>
#include <string>
#include <string_view>

namespace llmp::management {

struct TraceRefusal {
  int status = 500;
  std::string message;
};
using TraceReply = std::expected<std::string, TraceRefusal>;

// GET /llmp/v1/trace: whether a capture records, what it holds and its
// bound, and the captures written to `dir` (name, bytes, mtime in Unix
// seconds), oldest first by mtime. 500 if the directory cannot be read.
TraceReply TraceStatus(const std::filesystem::path& dir);

// POST /llmp/v1/trace/start: `{}` or `{"max_bytes": N}`, the memory the
// capture's events may hold (the oldest dropped past it, and counted). By
// default 1/64 of the host memory available now; never more than 1/4 of
// it, since a fetch reads the file (up to about twice that) whole and
// copies it (D-102). 409 while one records.
TraceReply StartTrace(std::string_view body);

// POST /llmp/v1/trace/stop: ends the capture and writes it to `dir` as
// trace-<UTC time>.json (`-2` on if that name is taken, never overwriting
// one), streamed in pieces through `name`.tmp, synced and renamed; 507
// (the capture discarded, nothing left behind) when its filesystem fills.
// 409 when none records.
TraceReply StopTrace(const std::filesystem::path& dir);

// GET /llmp/v1/trace/files/{name}: a written capture's bytes, at most half
// the memory available (507 past it, 503 when unknown). Neither this nor
// DeleteTrace creates the directory: 404 without it.
TraceReply ReadTrace(const std::filesystem::path& dir, std::string_view name);

// DELETE /llmp/v1/trace/files/{name}: removes a written capture (404 if
// absent). Nothing else removes them: they are the owner's (D-102).
TraceReply DeleteTrace(const std::filesystem::path& dir, std::string_view name);

}  // namespace llmp::management

#endif  // LLMP_MANAGEMENT_TRACE_H_
