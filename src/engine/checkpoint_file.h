// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_ENGINE_CHECKPOINT_FILE_H_
#define LLMP_ENGINE_CHECKPOINT_FILE_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "base/xxh3.h"
#include "engine/live_state.h"
#include "platform/kept_files.h"

namespace llmp::engine {

// A mutable byte anywhere in a retained extent makes that whole extent a
// checkpoint range. Bytes beyond the last padded read may be overwritten by
// later turns, too. Used ranges come from LiveState::used_ranges().
std::expected<std::vector<LiveState::Range>, std::string> CheckpointPages(
    std::span<const LiveState::Range> used, std::span<const LiveState::Range> writes);

// Intersects each used physical extent with the state contract's writes,
// sorting and merging overlapping intervals within each extent. Returns only
// the mutable byte ranges (0 < bytes <= kPagedExtent) rather than whole pages.
std::expected<std::vector<LiveState::Range>, std::string> CheckpointMutableRanges(
    std::span<const LiveState::Range> used, std::span<const LiveState::Range> writes);

struct CheckpointByteComparison {
  std::size_t whole_page_count = 0;
  std::uint64_t whole_page_logical_bytes = 0;
  std::uint64_t whole_page_file_bytes = 0;
  std::size_t mutable_range_count = 0;
  std::uint64_t mutable_logical_bytes = 0;
  std::uint64_t mutable_file_bytes = 0;
};

// Compares captured logical and 4 KiB file-padded bytes between CheckpointPages
// (whole 2 MiB extents) and CheckpointMutableRanges (contract mutable ranges only).
std::expected<CheckpointByteComparison, std::string> MeasureMutableVsWholePageBytes(
    std::span<const LiveState::Range> used, std::span<const LiveState::Range> writes);

// The pinned staging one capture or restore uses at a time: one extent
// and room to align it for direct I/O. The runtime sets it apart at start
// (PagedNode::ReserveStaging) so a full budget never starves a checkpoint.
std::uint64_t CheckpointStagingBytes();

// The pinned staging one capture or restore uses at a time
// (CheckpointStagingBytes, aligned for direct I/O): the node's reserved
// staging when it is free (PagedNode::ReserveStaging: a full budget never
// starves a checkpoint), else an allocation of its own, for which the node
// reclaims room first. Given back when it goes, or kept by the node until
// its stream proves the copy ended (Unknown: a copy's end is unproven).
class CheckpointStaging {
 public:
  explicit CheckpointStaging(PagedNode& node) : node_(node) {}
  CheckpointStaging(const CheckpointStaging&) = delete;
  CheckpointStaging& operator=(const CheckpointStaging&) = delete;
  CheckpointStaging(CheckpointStaging&&) = delete;
  CheckpointStaging& operator=(CheckpointStaging&&) = delete;
  ~CheckpointStaging();
  Status Open();
  std::byte* memory() const { return memory_; }
  // What `memory()` holds once opened: the allocation past its alignment
  // (at least one paged extent).
  std::uint64_t bytes() const { return bytes_; }
  void Unknown() { unknown_ = true; }

 private:
  PagedNode& node_;
  void* base_ = nullptr;
  std::byte* memory_ = nullptr;
  std::uint64_t bytes_ = 0;
  bool unknown_ = false;
  bool reserved_ = false;
};

struct CheckpointFailure {
  std::string detail;
  // Capture: a device copy has uncertain effects. Restore: the old branch
  // may already have been trimmed or overwritten. Clear before reuse.
  bool invalid_state = false;
  bool cancelled = false;
};

// Two bounded runtime entries own these direct-I/O files: unnamed (a
// process-lifetime cache), or named owner-only files kept across a restart
// with the conversation's record (D-105), removed when the checkpoint is
// dropped in the process and kept when the process ends (Preserve). Each
// page's place in the file is its bytes rounded up to 4 KiB, in order. No
// host payload buffer stays resident between transfers; one cataloged
// extent of staging serves every page.
class CheckpointFile {
 public:
  using Range = LiveState::Range;
  // A page's copy between the state and the staging. A copy whose end is
  // unproven sets *retirement (as LiveState::Copy does, which has handed the
  // staging to the node's quarantine on its stream): the staging is then
  // never reused or freed here. Any other failure leaves it the file's.
  using Copy =
      std::function<Status(void*, std::span<const Range>, LiveState::CopyRetirement* retirement,
                           const std::function<void()>& meanwhile)>;
  using SimpleCopy =
      std::function<Status(void*, std::span<const Range>, LiveState::CopyRetirement* retirement)>;

  static Copy AdaptCopy(SimpleCopy simple) {
    if (!simple) return {};
    return [s = std::move(simple)](
               void* ptr, std::span<const Range> ranges, LiveState::CopyRetirement* retirement,
               const std::function<void()>&) { return s(ptr, ranges, retirement); };
  }
  using Prepare = std::function<Status()>;
  using Continue = std::function<bool()>;

  // Where its file lives: unnamed in `directory`, or with `dir` (an open
  // private directory) the named file `name` beneath it.
  struct Place {
    std::filesystem::path directory;
    int dir = -1;
    std::string name;
  };

  CheckpointFile() = default;
  CheckpointFile(const CheckpointFile&) = delete;
  CheckpointFile& operator=(const CheckpointFile&) = delete;
  CheckpointFile(CheckpointFile&& other) noexcept;
  CheckpointFile& operator=(CheckpointFile&& other) noexcept;
  ~CheckpointFile();

  static std::expected<CheckpointFile, CheckpointFailure> Capture(
      PagedNode& node, const std::filesystem::path& directory, std::span<const Range> ranges,
      const Copy& copy, const Continue& go_on = {});
  static std::expected<CheckpointFile, CheckpointFailure> Capture(PagedNode& node,
                                                                  const Place& place,
                                                                  std::span<const Range> ranges,
                                                                  const Copy& copy,
                                                                  const Continue& go_on = {});
  static std::expected<CheckpointFile, CheckpointFailure> Capture(
      PagedNode& node, const std::filesystem::path& directory, std::span<const Range> ranges,
      const SimpleCopy& copy, const Continue& go_on = {}) {
    return Capture(node, directory, ranges, AdaptCopy(copy), go_on);
  }
  static std::expected<CheckpointFile, CheckpointFailure> Capture(PagedNode& node,
                                                                  const Place& place,
                                                                  std::span<const Range> ranges,
                                                                  const SimpleCopy& copy,
                                                                  const Continue& go_on = {}) {
    return Capture(node, place, ranges, AdaptCopy(copy), go_on);
  }
  // Multi-window write-behind capture: allocates up to 2 staging windows
  // (falling back cleanly to 1 under low capacity), copying range i into
  // window i % W, padding to 4 KiB, hashing with Xxh3_128, and writing to
  // the direct-I/O file.
  static std::expected<CheckpointFile, CheckpointFailure> CaptureWriteBehind(
      PagedNode& node, const std::filesystem::path& directory, std::span<const Range> ranges,
      const Copy& copy, const Continue& go_on = {}, std::size_t* active_windows_out = nullptr);
  static std::expected<CheckpointFile, CheckpointFailure> CaptureWriteBehind(
      PagedNode& node, const Place& place, std::span<const Range> ranges, const Copy& copy,
      const Continue& go_on = {}, std::size_t* active_windows_out = nullptr);
  static std::expected<CheckpointFile, CheckpointFailure> CaptureWriteBehind(
      PagedNode& node, const std::filesystem::path& directory, std::span<const Range> ranges,
      const SimpleCopy& copy, const Continue& go_on = {},
      std::size_t* active_windows_out = nullptr) {
    return CaptureWriteBehind(node, directory, ranges, AdaptCopy(copy), go_on, active_windows_out);
  }
  static std::expected<CheckpointFile, CheckpointFailure> CaptureWriteBehind(
      PagedNode& node, const Place& place, std::span<const Range> ranges, const SimpleCopy& copy,
      const Continue& go_on = {}, std::size_t* active_windows_out = nullptr) {
    return CaptureWriteBehind(node, place, ranges, AdaptCopy(copy), go_on, active_windows_out);
  }
  // A kept checkpoint adopted from the process before (D-105): its named
  // file beneath `dir`, which its record validated, holding `ranges`. It
  // must still be `expected` (the file the record names): another put in
  // the name's place since is refused.
  static std::expected<CheckpointFile, std::string> Adopt(
      int dir, std::string name, std::vector<Range> ranges, const platform::FileIdentity& expected,
      std::vector<base::Xxh3Digest> digests = {});
  // The named file's name and identity (none while unnamed), and its size.
  const std::string& name() const { return name_; }
  const std::optional<platform::FileIdentity>& identity() const { return identity_; }
  std::uint64_t file_bytes() const;
  // Its named file stays when this goes: the process is ending and keeps
  // it for the next (a record may name it).
  void Preserve() { preserve_ = true; }
  // Staging allocation happens before prepare mutates the branch. Copy is
  // H2D only: the caller trims/restores the complete footprint once in prepare.
  // Supports pipelined double-buffered restore across alternating staging
  // windows (slots[i % 2]) when ranges > 1 and budget permits, falling back
  // to single-buffer without failing when low capacity allows only one buffer.
  std::expected<void, CheckpointFailure> Restore(
      PagedNode& node, const Prepare& prepare, const Copy& copy, const Continue& go_on = {},
      std::size_t* active_staging_windows = nullptr) const;
  std::expected<void, CheckpointFailure> Restore(
      PagedNode& node, const Prepare& prepare, const SimpleCopy& copy, const Continue& go_on = {},
      std::size_t* active_staging_windows = nullptr) const {
    return Restore(node, prepare, AdaptCopy(copy), go_on, active_staging_windows);
  }
  std::expected<void, CheckpointFailure> RestorePipelined(
      PagedNode& node, const Prepare& prepare, const Copy& copy, const Continue& go_on = {},
      std::size_t* active_staging_windows = nullptr) const {
    return Restore(node, prepare, copy, go_on, active_staging_windows);
  }
  std::expected<void, CheckpointFailure> RestorePipelined(
      PagedNode& node, const Prepare& prepare, const SimpleCopy& copy, const Continue& go_on = {},
      std::size_t* active_staging_windows = nullptr) const {
    return Restore(node, prepare, AdaptCopy(copy), go_on, active_staging_windows);
  }
  std::uint64_t bytes() const { return bytes_; }
  const std::vector<Range>& ranges() const { return ranges_; }
  std::span<const base::Xxh3Digest> digests() const { return digests_; }

 private:
  // Closes the file, and removes a named one unless preserved.
  void Close();

  int fd_ = -1;
  std::uint64_t bytes_ = 0;  // logical payload, excluding file alignment padding
  std::vector<Range> ranges_;
  std::vector<base::Xxh3Digest> digests_;
  int dir_ = -1;  // a named file's directory (not owned)
  std::string name_;
  std::optional<platform::FileIdentity> identity_;
  bool preserve_ = false;
};

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_CHECKPOINT_FILE_H_
