// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/checkpoint_file.h"

#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <format>
#include <limits>
#include <system_error>
#include <utility>

#include "engine/support.h"
#include "platform/direct_io.h"

namespace llmp::engine {
namespace {

using Range = LiveState::Range;
constexpr std::uint64_t kAlignment = platform::kDirectIoAlignment;

auto Failure(std::string detail, bool invalid = false, bool cancelled = false) {
  return std::unexpected(CheckpointFailure{
      .detail = std::move(detail), .invalid_state = invalid, .cancelled = cancelled});
}

// Allocate enough for an aligned view even if a future provider's pinned
// allocation has less alignment than direct I/O. Keep/free the original base.
class Staging {
 public:
  explicit Staging(PagedNode& node) : node_(node) {}
  Staging(const Staging&) = delete;
  Staging& operator=(const Staging&) = delete;
  Staging(Staging&&) = delete;
  Staging& operator=(Staging&&) = delete;
  ~Staging() {
    if (base_ != nullptr) {
      // Unknown: the copier quarantined it on its stream already, and then
      // these do nothing more; otherwise the node keeps it to its teardown.
      if (reserved_) {
        node_.ReturnStaging(base_, !unknown_);
      } else if (unknown_) {
        node_.KeepPinned(base_);
      } else {
        if (auto freed = node_.FreePinned(base_); !freed) {
          node_.KeepPinned(base_);
        }
      }
    }
  }
  // The node's reserved staging when it is free (PagedNode::ReserveStaging:
  // a full budget never starves a checkpoint), else an allocation of its
  // own, for which the node reclaims room first.
  Status Open() {
    const std::uint64_t kBytes = CheckpointStagingBytes();
    if (void* reserved = node_.TakeStaging(kBytes); reserved != nullptr) {
      base_ = reserved;
      reserved_ = true;
    } else {
      std::vector<catalog::ExtentId> extents;
      auto pinned = node_.Pinned(kBytes, kShared, extents);
      if (!pinned) {
        return std::unexpected(pinned.error());
      }
      base_ = *pinned;
    }
    memory_ = static_cast<std::byte*>(
        support::Pointer(support::Round(reinterpret_cast<std::uintptr_t>(base_), kAlignment)));
    return {};
  }
  std::byte* memory() const { return memory_; }
  void Unknown() { unknown_ = true; }

 private:
  PagedNode& node_;
  void* base_ = nullptr;
  std::byte* memory_ = nullptr;
  bool unknown_ = false;
  bool reserved_ = false;
};

Status Validate(std::span<const Range> ranges) {
  std::uint64_t file_bytes = 0;
  for (const Range& range : ranges) {
    if (range.bytes == 0 || range.bytes > kPagedExtent ||
        range.offset > std::numeric_limits<std::uint64_t>::max() - range.bytes) {
      return support::Error("invalid checkpoint page range");
    }
    const std::uint64_t transfer = support::Round(range.bytes, kAlignment);
    if (transfer > std::numeric_limits<std::int64_t>::max() - file_bytes) {
      return support::Error("checkpoint file offsets overflow");
    }
    file_bytes += transfer;
  }
  return {};
}

}  // namespace

std::uint64_t CheckpointStagingBytes() { return kPagedExtent + kAlignment; }

std::expected<std::vector<Range>, std::string> CheckpointPages(std::span<const Range> used,
                                                               std::span<const Range> writes) {
  if (auto valid = Validate(used); !valid) {
    return std::unexpected(valid.error());
  }
  for (const Range& range : writes) {
    if (range.offset > std::numeric_limits<std::uint64_t>::max() - range.bytes) {
      return support::Error("checkpoint writes overflow their region");
    }
  }
  std::vector<Range> out;
  for (const Range& range : used) {
    if (range.offset % kPagedExtent != 0) {
      return support::Error("checkpoint used ranges are not physical pages");
    }
    const bool mutable_page = std::ranges::any_of(writes, [&](const Range& write) {
      return write.region == range.region && write.bytes != 0 &&
             write.offset < range.offset + range.bytes && range.offset < write.offset + write.bytes;
    });
    if (mutable_page) {
      out.push_back(range);
    }
  }
  return out;
}

std::expected<std::vector<Range>, std::string> CheckpointMutableRanges(
    std::span<const Range> used, std::span<const Range> writes) {
  if (auto valid = Validate(used); !valid) {
    return std::unexpected(valid.error());
  }
  for (const Range& range : writes) {
    if (range.offset > std::numeric_limits<std::uint64_t>::max() - range.bytes) {
      return support::Error("checkpoint writes overflow their region");
    }
  }
  std::vector<Range> out;
  std::uint64_t file_bytes = 0;
  for (const Range& range : used) {
    if (range.offset % kPagedExtent != 0) {
      return support::Error("checkpoint used ranges are not physical pages");
    }
    std::vector<Range> intersected;
    for (const Range& write : writes) {
      if (write.region == range.region && write.bytes != 0 &&
          write.offset < range.offset + range.bytes && range.offset < write.offset + write.bytes) {
        const std::uint64_t start = std::max(range.offset, write.offset);
        const std::uint64_t end = std::min(range.offset + range.bytes, write.offset + write.bytes);
        intersected.push_back(Range{
            .region = range.region,
            .offset = start,
            .bytes = end - start,
        });
      }
    }
    if (intersected.empty()) {
      continue;
    }
    std::ranges::sort(intersected,
                      [](const Range& a, const Range& b) { return a.offset < b.offset; });
    std::vector<Range> merged;
    for (const Range& r : intersected) {
      if (merged.empty()) {
        merged.push_back(r);
      } else {
        Range& prev = merged.back();
        if (r.offset <= prev.offset + prev.bytes) {
          prev.bytes = std::max(prev.offset + prev.bytes, r.offset + r.bytes) - prev.offset;
        } else {
          merged.push_back(r);
        }
      }
    }
    for (const Range& m : merged) {
      const std::uint64_t transfer = support::Round(m.bytes, kAlignment);
      if (transfer > std::numeric_limits<std::int64_t>::max() - file_bytes) {
        return support::Error("checkpoint file offsets overflow");
      }
      file_bytes += transfer;
      out.push_back(m);
    }
  }
  return out;
}

std::expected<CheckpointByteComparison, std::string> MeasureMutableVsWholePageBytes(
    std::span<const LiveState::Range> used, std::span<const LiveState::Range> writes) {
  auto whole = CheckpointPages(used, writes);
  if (!whole) {
    return std::unexpected(whole.error());
  }
  auto mut = CheckpointMutableRanges(used, writes);
  if (!mut) {
    return std::unexpected(mut.error());
  }
  CheckpointByteComparison comp;
  comp.whole_page_count = whole->size();
  for (const auto& r : *whole) {
    comp.whole_page_logical_bytes += r.bytes;
    comp.whole_page_file_bytes += support::Round(r.bytes, kAlignment);
  }
  comp.mutable_range_count = mut->size();
  for (const auto& r : *mut) {
    comp.mutable_logical_bytes += r.bytes;
    comp.mutable_file_bytes += support::Round(r.bytes, kAlignment);
  }
  return comp;
}

CheckpointFile::CheckpointFile(CheckpointFile&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)),
      bytes_(other.bytes_),
      ranges_(std::move(other.ranges_)),
      digests_(std::move(other.digests_)),
      dir_(std::exchange(other.dir_, -1)),
      name_(std::move(other.name_)),
      identity_(other.identity_),
      preserve_(other.preserve_) {
  other.name_.clear();
}

CheckpointFile& CheckpointFile::operator=(CheckpointFile&& other) noexcept {
  if (this != &other) {
    Close();
    fd_ = std::exchange(other.fd_, -1);
    bytes_ = other.bytes_;
    ranges_ = std::move(other.ranges_);
    digests_ = std::move(other.digests_);
    dir_ = std::exchange(other.dir_, -1);
    name_ = std::move(other.name_);
    other.name_.clear();
    identity_ = other.identity_;
    preserve_ = other.preserve_;
  }
  return *this;
}

CheckpointFile::~CheckpointFile() { Close(); }

void CheckpointFile::Close() {
  if (fd_ >= 0) {
    (void)::close(fd_);
    fd_ = -1;
  }
  // A named file goes with its checkpoint, unless the process is ending
  // with it kept for the next (Preserve).
  if (dir_ >= 0 && !name_.empty() && !preserve_) {
    (void)::unlinkat(dir_, name_.c_str(), 0);
  }
  dir_ = -1;
  name_.clear();
  digests_.clear();
}

std::uint64_t CheckpointFile::file_bytes() const {
  std::uint64_t total = 0;
  for (const Range& range : ranges_) {
    total += support::Round(range.bytes, kAlignment);
  }
  return total;
}

std::expected<CheckpointFile, std::string> CheckpointFile::Adopt(
    int dir, std::string name, std::vector<Range> ranges, const platform::FileIdentity& expected,
    std::vector<base::Xxh3Digest> digests) {
  if (auto valid = Validate(ranges); !valid) {
    return std::unexpected(valid.error());
  }
  if (!digests.empty() && digests.size() != ranges.size()) {
    return support::Error("the turn checkpoint file's digests do not match its pages");
  }
  auto opened = platform::OpenPrivateFile(
      dir, name.c_str(), {.write = false, .create = false, .truncate = false, .direct = true});
  if (!opened) {
    return std::unexpected(std::format("the kept checkpoint {}: {}", name,
                                       std::system_category().message(opened.error())));
  }
  CheckpointFile checkpoint;
  checkpoint.fd_ = opened->fd;
  checkpoint.dir_ = dir;
  checkpoint.name_ = std::move(name);
  checkpoint.identity_ = opened->identity;
  checkpoint.ranges_ = std::move(ranges);
  checkpoint.digests_ = std::move(digests);
  for (const Range& range : checkpoint.ranges_) {
    checkpoint.bytes_ += range.bytes;
  }
  if (opened->identity != expected) {
    // Refused, and its name removed with it (a link there goes, never what
    // it leads to).
    return std::unexpected(
        std::format("the kept checkpoint {} is not the file its record names", checkpoint.name_));
  }
  if (opened->bytes != checkpoint.file_bytes()) {
    // Refused, and removed with it: a record naming it drops it next time.
    return std::unexpected(
        std::format("the kept checkpoint {} is not the size of its pages", checkpoint.name_));
  }
  return checkpoint;
}

std::expected<CheckpointFile, CheckpointFailure> CheckpointFile::Capture(
    PagedNode& node, const std::filesystem::path& directory, std::span<const Range> ranges,
    const Copy& copy, const Continue& go_on) {
  return Capture(node, Place{.directory = directory, .dir = -1, .name = {}}, ranges, copy, go_on);
}

std::expected<CheckpointFile, CheckpointFailure> CheckpointFile::Capture(
    PagedNode& node, const Place& place, std::span<const Range> ranges, const Copy& copy,
    const Continue& go_on) {
  if (auto valid = Validate(ranges); !valid) {
    return Failure(valid.error());
  }
  if (go_on && !go_on()) {
    return Failure("checkpoint capture cancelled", false, true);
  }
  CheckpointFile checkpoint;
  if (place.dir >= 0) {
    // Named, owner-only (D-105): a failed capture removes it (the
    // destructor), so only a whole one stays.
    auto opened = platform::OpenPrivateFile(
        place.dir, place.name.c_str(),
        {.write = true, .create = true, .truncate = true, .direct = true});
    if (!opened) {
      return Failure("opening checkpoint file: " + std::system_category().message(opened.error()));
    }
    checkpoint.fd_ = opened->fd;
    checkpoint.dir_ = place.dir;
    checkpoint.name_ = place.name;
    checkpoint.identity_ = opened->identity;
  } else {
    auto opened = platform::OpenUnnamedDirectFile(place.directory);
    if (!opened) {
      return Failure("opening checkpoint file: " + std::system_category().message(opened.error()));
    }
    checkpoint.fd_ = *opened;
  }
  Staging staging(node);
  if (auto allocated = staging.Open(); !allocated) {
    return Failure(allocated.error());
  }
  checkpoint.digests_.reserve(ranges.size());
  std::uint64_t at = 0;
  for (const Range& range : ranges) {
    if (go_on && !go_on()) {
      return Failure("checkpoint capture cancelled", false, true);
    }
    LiveState::CopyRetirement retirement = LiveState::CopyRetirement::kProven;
    if (auto copied = copy(staging.memory(), std::span(&range, 1), &retirement, {}); !copied) {
      if (retirement == LiveState::CopyRetirement::kUnproven) staging.Unknown();
      return Failure(copied.error(), true);
    }
    const std::uint64_t transfer = support::Round(range.bytes, kAlignment);
    std::memset(staging.memory() + range.bytes, 0, transfer - range.bytes);
    const auto page_bytes = std::span(staging.memory(), static_cast<std::size_t>(transfer));
    const base::Xxh3Digest page_digest = base::Xxh3_128(std::as_bytes(page_bytes));
    auto written = platform::TransferDirectFile(checkpoint.fd_, at, page_bytes, true);
    if (!written) {
      return Failure("writing checkpoint: " + std::system_category().message(written.error()));
    }
    checkpoint.digests_.push_back(page_digest);
    at += transfer;
    checkpoint.bytes_ += range.bytes;
  }
  if (go_on && !go_on()) {
    return Failure("checkpoint capture cancelled", false, true);
  }
  checkpoint.ranges_.assign(ranges.begin(), ranges.end());
  return checkpoint;
}

std::expected<CheckpointFile, CheckpointFailure> CheckpointFile::CaptureWriteBehind(
    PagedNode& node, const std::filesystem::path& directory, std::span<const Range> ranges,
    const Copy& copy, const Continue& go_on, std::size_t* active_windows_out) {
  return CaptureWriteBehind(node, Place{.directory = directory, .dir = -1, .name = {}}, ranges,
                            copy, go_on, active_windows_out);
}

std::expected<CheckpointFile, CheckpointFailure> CheckpointFile::CaptureWriteBehind(
    PagedNode& node, const Place& place, std::span<const Range> ranges, const Copy& copy,
    const Continue& go_on, std::size_t* active_windows_out) {
  if (auto valid = Validate(ranges); !valid) {
    return Failure(valid.error());
  }
  if (go_on && !go_on()) {
    return Failure("checkpoint capture cancelled", false, true);
  }
  CheckpointFile checkpoint;
  if (place.dir >= 0) {
    auto opened = platform::OpenPrivateFile(
        place.dir, place.name.c_str(),
        {.write = true, .create = true, .truncate = true, .direct = true});
    if (!opened) {
      return Failure("opening checkpoint file: " + std::system_category().message(opened.error()));
    }
    checkpoint.fd_ = opened->fd;
    checkpoint.dir_ = place.dir;
    checkpoint.name_ = place.name;
    checkpoint.identity_ = opened->identity;
  } else {
    auto opened = platform::OpenUnnamedDirectFile(place.directory);
    if (!opened) {
      return Failure("opening checkpoint file: " + std::system_category().message(opened.error()));
    }
    checkpoint.fd_ = *opened;
  }

  Staging window_0(node);
  if (auto allocated = window_0.Open(); !allocated) {
    return Failure(allocated.error());
  }
  std::optional<Staging> window_1;
  bool has_two = false;
  if (ranges.size() > 1) {
    window_1.emplace(node);
    if (auto extra = window_1->Open(); extra.has_value()) {
      has_two = true;
    } else {
      window_1.reset();
    }
  }
  if (active_windows_out != nullptr) {
    *active_windows_out = has_two ? 2 : 1;
  }
  std::array<Staging*, 2> windows = {&window_0, has_two ? &*window_1 : &window_0};

  checkpoint.digests_.reserve(ranges.size());
  std::uint64_t at = 0;
  auto flush_window =
      [&](std::size_t idx,
          std::uint64_t file_offset) -> std::expected<std::uint64_t, CheckpointFailure> {
    const Range& r = ranges[idx];
    Staging& win = *windows[idx % (has_two ? 2 : 1)];
    const std::uint64_t transfer = support::Round(r.bytes, kAlignment);
    std::memset(win.memory() + r.bytes, 0, transfer - r.bytes);
    const auto page_bytes = std::span(win.memory(), static_cast<std::size_t>(transfer));
    const base::Xxh3Digest page_digest = base::Xxh3_128(std::as_bytes(page_bytes));
    auto written = platform::TransferDirectFile(checkpoint.fd_, file_offset, page_bytes, true);
    if (!written) {
      return Failure("writing checkpoint: " + std::system_category().message(written.error()));
    }
    checkpoint.digests_.push_back(page_digest);
    checkpoint.bytes_ += r.bytes;
    return transfer;
  };

  for (std::size_t i = 0; i < ranges.size(); ++i) {
    const Range& range = ranges[i];
    if (go_on && !go_on()) {
      return Failure("checkpoint capture cancelled", false, true);
    }
    Staging& cur = *windows[i % (has_two ? 2 : 1)];
    bool prev_flushed = false;
    std::expected<std::uint64_t, CheckpointFailure> prev_result = std::uint64_t{0};
    auto flush_previous = [&]() {
      if (prev_flushed || !has_two || i == 0) return;
      prev_flushed = true;
      prev_result = flush_window(i - 1, at);
    };
    const std::function<void()> meanwhile =
        (has_two && i > 0) ? std::function<void()>(flush_previous) : std::function<void()>{};

    LiveState::CopyRetirement retirement = LiveState::CopyRetirement::kProven;
    if (auto copied = copy(cur.memory(), std::span(&range, 1), &retirement, meanwhile); !copied) {
      if (retirement == LiveState::CopyRetirement::kUnproven) {
        cur.Unknown();
      }
      return Failure(copied.error(), true);
    }
    if (has_two) {
      if (i > 0) {
        if (!prev_flushed) {
          flush_previous();
        }
        if (!prev_result) {
          return std::unexpected(prev_result.error());
        }
        at += *prev_result;
      }
    } else {
      auto cur_result = flush_window(i, at);
      if (!cur_result) {
        return std::unexpected(cur_result.error());
      }
      at += *cur_result;
    }
  }
  if (has_two && !ranges.empty()) {
    auto last_result = flush_window(ranges.size() - 1, at);
    if (!last_result) {
      return std::unexpected(last_result.error());
    }
    at += *last_result;
  }
  if (go_on && !go_on()) {
    return Failure("checkpoint capture cancelled", false, true);
  }
  checkpoint.ranges_.assign(ranges.begin(), ranges.end());
  return checkpoint;
}

std::expected<void, CheckpointFailure> CheckpointFile::Restore(
    PagedNode& node, const Prepare& prepare, const Copy& copy, const Continue& go_on,
    std::size_t* active_staging_windows) const {
  if (fd_ < 0) {
    return Failure("no completed checkpoint file");
  }
  if (go_on && !go_on()) {
    return Failure("checkpoint restore cancelled", false, true);
  }
  Staging window_0(node);
  if (auto allocated = window_0.Open(); !allocated) {
    return Failure(allocated.error());
  }
  std::optional<Staging> window_1;
  bool has_two = false;
  if (ranges_.size() > 1) {
    window_1.emplace(node);
    if (auto extra = window_1->Open(); extra.has_value()) {
      has_two = true;
    } else {
      window_1.reset();
    }
  }
  if (active_staging_windows != nullptr) {
    *active_staging_windows = has_two ? 2 : 1;
  }
  std::array<Staging*, 2> windows = {&window_0, has_two ? &*window_1 : &window_0};

  bool mutated = false;
  if (ranges_.empty()) {
    if (auto prepared = prepare(); !prepared) {
      return Failure(prepared.error(), true);
    }
    return {};
  }

  // Pre-read and verify integrity of range 0 BEFORE calling prepare().
  // This ensures that if range 0 is corrupt, prepare() has not mutated the branch.
  std::uint64_t at = 0;
  const std::uint64_t transfer_0 = support::Round(ranges_[0].bytes, kAlignment);
  const auto page_0_bytes = std::span(windows[0]->memory(), static_cast<std::size_t>(transfer_0));
  auto read_0 = platform::TransferDirectFile(fd_, at, page_0_bytes, false);
  if (!read_0) {
    return Failure("reading checkpoint: " + std::system_category().message(read_0.error()), false);
  }
  if (!digests_.empty() && base::Xxh3_128(std::as_bytes(page_0_bytes)) != digests_[0]) {
    return Failure("a turn checkpoint page's integrity digest does not match", false);
  }

  for (std::size_t i = 0; i < ranges_.size(); ++i) {
    const Range& range = ranges_[i];
    if (go_on && !go_on()) {
      return Failure("checkpoint restore cancelled", mutated, true);
    }
    if (i == 0) {
      if (auto prepared = prepare(); !prepared) {
        return Failure(prepared.error(), true);
      }
      mutated = true;
    }
    Staging& cur = *windows[i % (has_two ? 2 : 1)];
    const std::uint64_t transfer = support::Round(range.bytes, kAlignment);

    bool next_read_done = false;
    std::expected<void, CheckpointFailure> prefetch_error = {};
    auto prefetch_next = [&]() {
      if (next_read_done || i + 1 >= ranges_.size()) return;
      next_read_done = true;
      Staging& next_window = *windows[(i + 1) % (has_two ? 2 : 1)];
      const Range& next_range = ranges_[i + 1];
      const std::uint64_t next_transfer = support::Round(next_range.bytes, kAlignment);
      const auto next_bytes =
          std::span(next_window.memory(), static_cast<std::size_t>(next_transfer));
      auto read_next = platform::TransferDirectFile(fd_, at + transfer, next_bytes, false);
      if (!read_next) {
        prefetch_error = Failure(
            "reading checkpoint: " + std::system_category().message(read_next.error()), mutated);
        return;
      }
      if (!digests_.empty() && (i + 1 >= digests_.size() ||
                                base::Xxh3_128(std::as_bytes(next_bytes)) != digests_[i + 1])) {
        prefetch_error =
            Failure("a turn checkpoint page's integrity digest does not match", mutated);
        return;
      }
    };

    LiveState::CopyRetirement retirement = LiveState::CopyRetirement::kProven;
    const std::function<void()> meanwhile =
        has_two ? std::function<void()>(prefetch_next) : std::function<void()>{};

    if (auto copied = copy(cur.memory(), std::span(&range, 1), &retirement, meanwhile); !copied) {
      if (retirement == LiveState::CopyRetirement::kUnproven) {
        cur.Unknown();
      }
      return Failure(copied.error(), true);
    }

    if (i + 1 < ranges_.size()) {
      if (!next_read_done) {
        prefetch_next();
      }
      if (!prefetch_error) {
        return prefetch_error;
      }
    }

    at += transfer;
  }
  if (go_on && !go_on()) {
    return Failure("checkpoint restore cancelled", mutated, true);
  }
  return {};
}

}  // namespace llmp::engine
