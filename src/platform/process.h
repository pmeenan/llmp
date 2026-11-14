// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// One short-lived helper process run to completion with its input and
// output on pipes (M3.5 DocIn-2: the PDF text extractor, docs/plan.md,
// "DocIn"). The caller can cancel it: the process is then killed and
// reaped before RunCapturing returns, so none outlives its request.

#ifndef LLMP_PLATFORM_PROCESS_H_
#define LLMP_PLATFORM_PROCESS_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace llmp::platform {

struct CapturedProcess {
  int exit_code = -1;       // the exit status, when it exited
  int signal = 0;           // the signal that ended it, else 0
  bool cancelled = false;   // killed because `cancelled` said so
  bool overflowed = false;  // killed because its output passed `max_output`
  std::string out;          // standard output (at most max_output bytes)
  std::string err;          // the first bytes of standard error
};

// Runs `program` (an absolute path) with `args` (after argv[0]), writes
// `input` to its standard input, and collects its standard output (up to
// `max_output` bytes; more kills it) and the start of its standard error,
// until it ends. `cancelled`, polled about every 50 ms and whenever the
// process makes progress, kills it when it returns true. The process starts
// with no descriptor but the three pipes, the default signal mask and
// dispositions, and the runtime's environment. Fails only when the process
// cannot be started or its pipes cannot be set up. Writing to a process that
// has stopped reading needs SIGPIPE ignored, as the runtime does.
std::expected<CapturedProcess, std::string> RunCapturing(const std::filesystem::path& program,
                                                         std::span<const std::string> args,
                                                         std::string_view input,
                                                         std::uint64_t max_output,
                                                         const std::function<bool()>& cancelled);

}  // namespace llmp::platform

#endif  // LLMP_PLATFORM_PROCESS_H_
