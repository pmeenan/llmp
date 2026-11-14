// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/pdf_extract.h"

#include <algorithm>
#include <array>
#include <string>
#include <utility>

#include "platform/files.h"
#include "platform/host_probe.h"
#include "platform/process.h"
#include "runtime/intake_limits.h"

namespace llmp::runtime {
namespace {

constexpr std::uint64_t kMinMemory = std::uint64_t{768} << 20U;
constexpr std::uint64_t kFixedRoom = std::uint64_t{1} << 30U;
// The protocol's header and end line, outside the extractor's own budget.
constexpr std::uint64_t kFramingSlack = 4096;
constexpr std::uint64_t kMinOutput = std::uint64_t{1} << 20U;

class ProcessPdfExtractor final : public chat::PdfExtractor {
 public:
  explicit ProcessPdfExtractor(std::filesystem::path program) : program_(std::move(program)) {}

  std::expected<chat::PdfPages, chat::PdfFailure> Extract(
      std::span<const std::uint8_t> pdf, const chat::PdfLimits& limits) const override {
    using Kind = chat::PdfFailure::Kind;
    const std::array<std::string, 8> args = {
        "--max-input",  std::to_string(std::max<std::uint64_t>(limits.max_input, 1)),
        "--max-pages",  std::to_string(std::max<std::uint64_t>(limits.max_pages, 1)),
        "--max-output", std::to_string(std::max<std::uint64_t>(limits.max_output, 1)),
        "--max-memory", std::to_string(std::max<std::uint64_t>(limits.max_memory, 1))};
    const std::function<bool()> cancelled = [] { return chat::PdfCancelRequested(); };
    auto ran = platform::RunCapturing(
        program_, args, std::string_view(reinterpret_cast<const char*>(pdf.data()), pdf.size()),
        limits.max_output + kFramingSlack, cancelled);
    if (!ran) return std::unexpected(chat::PdfFailure{Kind::kFailed, ran.error()});
    if (ran->cancelled) return std::unexpected(chat::PdfFailure{Kind::kCancelled, "cancelled"});
    if (ran->overflowed) {
      return std::unexpected(chat::PdfFailure{
          Kind::kLimit, "the PDF's text is larger than the memory this request may hold"});
    }
    if (ran->signal != 0 || ran->exit_code != 0) {
      return std::unexpected(chat::PdfExitFailure(ran->exit_code, ran->signal, ran->err));
    }
    auto pages = chat::ParsePdfOutput(ran->out);
    if (!pages) {
      return std::unexpected(
          chat::PdfFailure{Kind::kFailed, "the PDF extractor's output: " + pages.error()});
    }
    return std::move(*pages);
  }

 private:
  std::filesystem::path program_;
};

}  // namespace

std::shared_ptr<const chat::PdfExtractor> MakeProcessPdfExtractor(std::filesystem::path program) {
  return std::make_shared<ProcessPdfExtractor>(std::move(program));
}

std::optional<std::filesystem::path> LocatePdfProgram() {
  const auto self = platform::RunningExecutablePath();
  if (!self) return std::nullopt;
  const std::filesystem::path dir = self->parent_path();
  std::error_code ec;
  for (const auto& candidate : {dir / "llmp-pdf", dir.parent_path() / "pdf" / "llmp-pdf"}) {
    if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
  }
  return std::nullopt;
}

void InstallPdfExtractor() {
  if (const auto program = LocatePdfProgram()) {
    chat::RegisterPdfExtractor(MakeProcessPdfExtractor(*program));
  }
}

chat::PdfLimits DerivePdfLimits(const RequestMemory* memory, std::uint64_t input_bytes) {
  std::uint64_t room = kFixedRoom;
  if (memory != nullptr) {
    const std::uint64_t used = memory->used();
    room = memory->capacity() > used ? memory->capacity() - used : 0;
  }
  chat::PdfLimits limits;
  limits.max_input = std::max<std::uint64_t>(input_bytes, 1);
  // Held at once: the extractor's output, the pages and the framed text (about
  // 130 bytes of tags a page beyond the text). A sixth of the room for the
  // output and a page a 150 bytes of it keep the three together under it.
  limits.max_output = std::max(room / 6, kMinOutput);
  limits.max_pages = std::max<std::uint64_t>(limits.max_output / 150, 1);
  const std::uint64_t available = platform::AvailableMemoryBytes().value_or(kFixedRoom * 4);
  limits.max_memory = std::max(available / 2, kMinMemory);
  return limits;
}

}  // namespace llmp::runtime
